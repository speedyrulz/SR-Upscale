#include "ImageDecode.h"

#include <windows.h>
#include <wincodec.h>
#include <propvarutil.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <system_error>
#include <thread>

namespace srup_app
{
    namespace
    {
        template <typename T>
        struct Com
        {
            T* p = nullptr;
            Com() = default;
            Com(Com const&) = delete;
            Com& operator=(Com const&) = delete;
            ~Com()
            {
                if (p) p->Release();
            }
            T** put()
            {
                if (p) p->Release();
                p = nullptr;
                return &p;
            }
            T* operator->() const { return p; }
            explicit operator bool() const { return p != nullptr; }
        };

        // Worker threads may have no COM apartment yet; join the multithreaded one for the call (WIC is free-threaded).
        struct ComScope
        {
            bool initialized = SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
            ~ComScope()
            {
                if (initialized) CoUninitialize();
            }
        };

        // EXIF orientation as a WIC transform (WIC flips first, then turns clockwise; checked by decode_test).
        WICBitmapTransformOptions OrientationTransform(USHORT orientation)
        {
            switch (orientation)
            {
            case 2: return WICBitmapTransformFlipHorizontal;
            case 3: return WICBitmapTransformRotate180;
            case 4: return WICBitmapTransformFlipVertical;
            case 5: return static_cast<WICBitmapTransformOptions>(WICBitmapTransformRotate270 | WICBitmapTransformFlipHorizontal);
            case 6: return WICBitmapTransformRotate90;
            case 7: return static_cast<WICBitmapTransformOptions>(WICBitmapTransformRotate90 | WICBitmapTransformFlipHorizontal);
            case 8: return WICBitmapTransformRotate270;
            default: return WICBitmapTransformRotate0;
            }
        }

        // Tag 274 of an EXIF block, 1 to 8; 0 when it has none.
        uint16_t OrientationOf(std::vector<uint8_t> const& exif)
        {
            size_t const n = exif.size();
            if (n < 8) return 0;
            bool const little = exif[0] == 'I' && exif[1] == 'I' && exif[2] == 42 && exif[3] == 0;
            if (!little && !(exif[0] == 'M' && exif[1] == 'M' && exif[2] == 0 && exif[3] == 42)) return 0;
            auto const two = [&](size_t at) { return little ? uint32_t(exif[at] | exif[at + 1] << 8) : uint32_t(exif[at] << 8 | exif[at + 1]); };
            auto const four = [&](size_t at) { return little ? two(at) | two(at + 2) << 16 : two(at) << 16 | two(at + 2); };
            size_t const tags = four(4);
            if (tags < 8 || tags > n - 2) return 0;
            size_t const count = two(tags);
            if (count > (n - tags - 2) / 12) return 0; // cut off: the engine takes nothing of such a block
            for (size_t i = 0; i < count; ++i)
            {
                size_t const at = tags + 2 + 12 * i;
                uint32_t const type = two(at + 2);
                if (two(at) != 0x0112 || (type != 3 && type != 4)) continue;
                uint32_t const o = type == 3 ? two(at + 8) : four(at + 8);
                return uint16_t(o >= 1 && o <= 8 ? o : 0);
            }
            return 0;
        }

        // What a PNG file has in its eXIf chunk, of which Windows says nothing. 0: no such file, or it has none.
        uint16_t PngOrientation(std::wstring const& path)
        {
            HANDLE const file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE) return 0;
            auto const read = [&](void* to, DWORD n) {
                DWORD got = 0;
                return ReadFile(file, to, n, &got, nullptr) && got == n;
            };
            uint16_t o = 0;
            uint8_t head[8];
            if (read(head, 8) && std::memcmp(head, "\x89PNG\r\n\x1a\n", 8) == 0)
                while (read(head, 8) && std::memcmp(head + 4, "IEND", 4) != 0)
                {
                    uint32_t const size = uint32_t(head[0]) << 24 | uint32_t(head[1]) << 16 | uint32_t(head[2]) << 8 | head[3];
                    if (std::memcmp(head + 4, "eXIf", 4) == 0)
                    {
                        std::vector<uint8_t> exif(size <= 1u << 24 ? size : 0);
                        if (!exif.empty() && read(exif.data(), size)) o = OrientationOf(exif);
                        break;
                    }
                    LARGE_INTEGER const over{.QuadPart = int64_t(size) + 4}; // and its checksum
                    if (!SetFilePointerEx(file, over, nullptr, FILE_CURRENT)) break;
                }
            CloseHandle(file);
            return o;
        }

        // A source converted to sRGB through the file's embedded profile, or nullptr when there is none (or Windows
        // cannot use it, in which case the colours are shown as stored).
        bool ColourTransform(IWICImagingFactory* factory, IWICBitmapFrameDecode* frame, Com<IWICColorTransform>& out)
        {
            UINT count = 0;
            if (FAILED(frame->GetColorContexts(0, nullptr, &count)) || count == 0) return false;
            std::vector<IWICColorContext*> contexts(count, nullptr);
            for (auto& c : contexts)
                if (FAILED(factory->CreateColorContext(&c))) c = nullptr;
            bool ok = false;
            if (SUCCEEDED(frame->GetColorContexts(count, contexts.data(), &count)))
            {
                for (UINT i = 0; i < count && !ok; ++i)
                {
                    WICColorContextType type{};
                    if (!contexts[i] || FAILED(contexts[i]->GetType(&type))) continue;
                    if (type == WICColorContextExifColorSpace)
                    {
                        UINT space = 0;
                        if (SUCCEEDED(contexts[i]->GetExifColorSpace(&space)) && space == 1) break; // already sRGB
                        continue;
                    }
                    Com<IWICColorContext> srgb;
                    if (FAILED(factory->CreateColorContext(srgb.put())) || FAILED(srgb->InitializeFromExifColorSpace(1))) continue;
                    Com<IWICColorTransform> transform;
                    if (FAILED(factory->CreateColorTransformer(transform.put()))) continue;
                    if (FAILED(transform->Initialize(frame, contexts[i], srgb.p, GUID_WICPixelFormat32bppBGRA))) continue;
                    out.p = transform.p;
                    transform.p = nullptr;
                    ok = true;
                }
            }
            for (auto* c : contexts)
                if (c) c->Release();
            return ok;
        }

        void Downsample(HostImage const& src, HostImage& dst, uint32_t y0, uint32_t y1, uint32_t x0 = 0, uint32_t x1 = UINT32_MAX)
        {
            x1 = std::min(x1, dst.w);
            for (uint32_t y = y0; y < y1; ++y)
            {
                uint8_t const* r0 = src.Row(std::min(2 * y, src.h - 1));
                uint8_t const* r1 = src.Row(std::min(2 * y + 1, src.h - 1));
                uint8_t* d = dst.Row(y);
                for (uint32_t x = x0; x < x1; ++x)
                {
                    uint32_t const a = 2 * x * 4, b = std::min(2 * x + 1, src.w - 1) * 4;
                    for (int c = 0; c < 4; ++c)
                        d[x * 4 + c] = static_cast<uint8_t>((r0[a + c] + r0[b + c] + r1[a + c] + r1[b + c] + 2) / 4);
                }
            }
        }
    }

    uint16_t ReadOrientation(IWICBitmapFrameDecode* frame, std::wstring const& path)
    {
        USHORT o = 0;
        Com<IWICMetadataQueryReader> query;
        if (SUCCEEDED(frame->GetMetadataQueryReader(query.put())))
        {
            PROPVARIANT v;
            PropVariantInit(&v);
            USHORT read = 0;
            if (SUCCEEDED(query->GetMetadataByName(L"System.Photo.Orientation", &v)) && SUCCEEDED(PropVariantToUInt16(v, &read)) && read >= 1 && read <= 8) o = read;
            PropVariantClear(&v);
        }
        if (!o) o = PngOrientation(path);
        return o ? o : 1;
    }

    bool HostImage::Allocate(uint32_t width, uint32_t height)
    {
        w = width;
        h = height;
        stride = static_cast<size_t>(width) * 4;
        px.reset(new (std::nothrow) uint8_t[stride * height]);
        return px != nullptr;
    }

    bool HostImage::AllocateClear(uint32_t width, uint32_t height)
    {
        if (!Allocate(width, height)) return false;
        std::memset(px.get(), 0, stride * height);
        return true;
    }

    bool CopyPyramid(ImagePyramid const& from, ImagePyramid& to)
    {
        to.levels.clear();
        for (HostImage const& level : from.levels)
        {
            HostImage copy;
            if (!copy.Allocate(level.w, level.h)) return false;
            for (uint32_t y = 0; y < level.h; ++y) std::memcpy(copy.Row(y), level.Row(y), size_t(level.w) * 4);
            to.levels.push_back(std::move(copy));
        }
        return true;
    }

    bool AllocatePyramid(ImagePyramid& pyramid, uint32_t width, uint32_t height, uint32_t smallest)
    {
        pyramid.levels.clear();
        for (;;)
        {
            HostImage level;
            if (!level.AllocateClear(width, height)) return false;
            pyramid.levels.push_back(std::move(level));
            if (std::max(width, height) <= smallest) return true;
            width = (width + 1) / 2;
            height = (height + 1) / 2;
        }
    }

    void UpdatePyramid(ImagePyramid& pyramid, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
    {
        for (size_t l = 1; l < pyramid.levels.size(); ++l)
        {
            x0 /= 2;
            y0 /= 2;
            x1 = (x1 + 1) / 2;
            y1 = (y1 + 1) / 2;
            HostImage& dst = pyramid.levels[l];
            Downsample(pyramid.levels[l - 1], dst, y0, std::min(y1, dst.h), x0, x1);
        }
    }

    DecodeResult DecodeImage(std::wstring const& path, std::function<bool()> const& cancelled, HostImage& out)
    {
        ComScope com;
        Com<IWICImagingFactory> factory;
        if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.put()))))
            return DecodeResult::Unreadable;
        Com<IWICBitmapDecoder> decoder;
        if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.put())))
            return DecodeResult::Unreadable;
        Com<IWICBitmapFrameDecode> frame;
        if (FAILED(decoder->GetFrame(0, frame.put()))) return DecodeResult::Unreadable;

        IWICBitmapSource* source = frame.p;
        Com<IWICColorTransform> colour;
        if (ColourTransform(factory.p, frame.p, colour)) source = colour.p;

        Com<IWICBitmap> decoded;
        Com<IWICBitmapFlipRotator> rotator;
        WICBitmapTransformOptions const transform = OrientationTransform(ReadOrientation(frame.p, path));
        // The whole picture first: turned straight from the file, it would be decoded again for every band read below.
        if (transform != WICBitmapTransformRotate0 && SUCCEEDED(factory->CreateBitmapFromSource(source, WICBitmapCacheOnLoad, decoded.put())))
            source = decoded.p;
        if (transform != WICBitmapTransformRotate0 && SUCCEEDED(factory->CreateBitmapFlipRotator(rotator.put())) &&
            SUCCEEDED(rotator->Initialize(source, transform)))
            source = rotator.p;

        Com<IWICFormatConverter> converter;
        if (FAILED(factory->CreateFormatConverter(converter.put())) ||
            FAILED(converter->Initialize(source, GUID_WICPixelFormat32bppPBGRA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)))
            return DecodeResult::Unreadable;

        UINT w = 0, h = 0;
        if (FAILED(converter->GetSize(&w, &h)) || w == 0 || h == 0) return DecodeResult::Unreadable;
        if (!out.Allocate(w, h)) return DecodeResult::OutOfMemory;
        UINT const band = 256;
        for (UINT y = 0; y < h; y += band)
        {
            if (cancelled && cancelled()) return DecodeResult::Cancelled;
            UINT const rows = std::min(band, h - y);
            WICRect rect{0, static_cast<INT>(y), static_cast<INT>(w), static_cast<INT>(rows)};
            HRESULT hr = converter->CopyPixels(&rect, static_cast<UINT>(out.stride), static_cast<UINT>(out.stride * rows), out.Row(y));
            if (hr == E_OUTOFMEMORY) return DecodeResult::OutOfMemory;
            if (FAILED(hr)) return DecodeResult::Unreadable;
        }
        return DecodeResult::Ok;
    }

    bool ReadAlpha(std::wstring const& path, uint32_t& width, uint32_t& height, std::vector<uint8_t>& alpha)
    {
        ComScope com;
        Com<IWICImagingFactory> factory;
        if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.put())))) return false;
        Com<IWICBitmapDecoder> decoder;
        if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.put()))) return false;
        Com<IWICBitmapFrameDecode> frame;
        if (FAILED(decoder->GetFrame(0, frame.put()))) return false;
        // Formats without transparency are answered from the pixel format alone, with no pixels read.
        WICPixelFormatGUID native{};
        if (FAILED(frame->GetPixelFormat(&native))) return false;
        Com<IWICComponentInfo> info;
        Com<IWICPixelFormatInfo2> format;
        BOOL transparency = FALSE;
        if (FAILED(factory->CreateComponentInfo(native, info.put())) || FAILED(info->QueryInterface(IID_PPV_ARGS(format.put()))) ||
            FAILED(format->SupportsTransparency(&transparency)) || !transparency)
            return false;

        IWICBitmapSource* source = frame.p;
        Com<IWICBitmap> decoded; // as in DecodeImage
        Com<IWICBitmapFlipRotator> rotator;
        WICBitmapTransformOptions const transform = OrientationTransform(ReadOrientation(frame.p, path));
        if (transform != WICBitmapTransformRotate0 && SUCCEEDED(factory->CreateBitmapFromSource(source, WICBitmapCacheOnLoad, decoded.put())))
            source = decoded.p;
        if (transform != WICBitmapTransformRotate0 && SUCCEEDED(factory->CreateBitmapFlipRotator(rotator.put())) &&
            SUCCEEDED(rotator->Initialize(source, transform)))
            source = rotator.p;
        Com<IWICFormatConverter> converter;
        if (FAILED(factory->CreateFormatConverter(converter.put())) ||
            FAILED(converter->Initialize(source, GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)))
            return false;
        UINT w = 0, h = 0;
        if (FAILED(converter->GetSize(&w, &h)) || w == 0 || h == 0) return false;
        std::vector<uint8_t> row(size_t(w) * 4);
        try
        {
            alpha.assign(size_t(w) * h, 255);
        }
        catch (std::bad_alloc const&)
        {
            return false;
        }
        bool any = false;
        for (UINT y = 0; y < h; ++y)
        {
            WICRect rect{0, static_cast<INT>(y), static_cast<INT>(w), 1};
            if (FAILED(converter->CopyPixels(&rect, w * 4, w * 4, row.data()))) return false;
            uint8_t* a = alpha.data() + size_t(y) * w;
            for (UINT x = 0; x < w; ++x)
            {
                a[x] = row[size_t(x) * 4 + 3];
                any |= a[x] != 255;
            }
        }
        width = w;
        height = h;
        if (!any) alpha.clear();
        return any;
    }

    bool BuildPyramid(ImagePyramid& pyramid, uint32_t smallest, std::function<bool()> const& cancelled)
    {
        if (pyramid.levels.empty()) return false;
        unsigned const threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        while (std::max(pyramid.levels.back().w, pyramid.levels.back().h) > smallest)
        {
            if (cancelled && cancelled()) return false;
            HostImage next;
            HostImage const& src = pyramid.levels.back();
            if (!next.Allocate((src.w + 1) / 2, (src.h + 1) / 2)) return false;
            std::vector<std::thread> workers;
            workers.reserve(threads);
            uint32_t const per = (next.h + threads - 1) / threads;
            for (unsigned t = 0; t < threads; ++t)
            {
                uint32_t const y0 = t * per, y1 = std::min(next.h, y0 + per);
                if (y0 >= y1) break;
                try
                {
                    workers.emplace_back([&src, &next, y0, y1] { Downsample(src, next, y0, y1); });
                }
                catch (std::system_error const&) // no more threads: this part here
                {
                    Downsample(src, next, y0, y1);
                }
            }
            for (auto& w : workers) w.join();
            pyramid.levels.push_back(std::move(next));
        }
        return true;
    }
}
