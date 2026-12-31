#include "image_io.h"

#include <windows.h>
#include <icm.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <bit>
#include <new>
#include <stdexcept>
#include <string>

#include "common.h"
#include "image_color.h"
#include "image_write.h"
#include "metadata.h"

using Microsoft::WRL::ComPtr;

namespace srup {

namespace {

void hr_check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[64];
        std::snprintf(buf, sizeof buf, " (HRESULT 0x%08lX)", static_cast<unsigned long>(hr));
        throw std::runtime_error(std::string("image: ") + what + buf);
    }
}

// The WIC factory of the current call on this thread (see WicScope).
thread_local IWICImagingFactory* t_factory = nullptr;

IWICImagingFactory* factory() {
    SRUP_REQUIRE(t_factory, "image: WIC used outside a WicScope");
    return t_factory;
}

}  // namespace

IWICImagingFactory* wic_factory() { return factory(); }

// COM for one call, without changing the caller's apartment: CoInitializeEx(MTA) is balanced by CoUninitialize when
// it succeeded (a thread without COM has none again afterwards, an MTA thread stays MTA); on an STA thread
// (RPC_E_CHANGED_MODE) the existing apartment is used. The factory is created for this call and released with it.
WicScope::WicScope() {
    const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) hr_check(hr, "CoInitializeEx");
    uninit_ = SUCCEEDED(hr);
    prev_ = t_factory;
    IWICImagingFactory* f = nullptr;
    const HRESULT hf = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f));
    if (FAILED(hf)) {
        if (uninit_) CoUninitialize();
        hr_check(hf, "WIC factory");
    }
    factory_ = f;
    t_factory = f;
}

WicScope::~WicScope() {
    t_factory = static_cast<IWICImagingFactory*>(prev_);
    if (factory_) static_cast<IWICImagingFactory*>(factory_)->Release();
    if (uninit_) CoUninitialize();
}

namespace {

int exif_orientation(IWICBitmapFrameDecode* frame) {
    ComPtr<IWICMetadataQueryReader> q;
    if (FAILED(frame->GetMetadataQueryReader(&q))) return 1;
    for (const wchar_t* path : {L"/app1/ifd/{ushort=274}", L"/ifd/{ushort=274}"}) {
        PROPVARIANT v;
        PropVariantInit(&v);
        if (SUCCEEDED(q->GetMetadataByName(path, &v))) {
            int o = 1;
            if (v.vt == VT_UI2) o = v.uiVal;
            else if (v.vt == VT_UI4) o = static_cast<int>(v.ulVal);
            PropVariantClear(&v);
            if (o >= 1 && o <= 8) return o;
        }
    }
    return 0;  // none that WIC exposes
}

// Any profile -> sRGB through the Windows colour system (relative colorimetric): fn(transform) with the transform, true if it did
// its work. False if Windows refuses the profile or the transform.
template <class Fn>
bool with_mscms(const std::vector<uint8_t>& icc, Fn&& fn) {
    PROFILE sp{PROFILE_MEMBUFFER, const_cast<uint8_t*>(icc.data()), static_cast<DWORD>(icc.size())};
    HPROFILE src = OpenColorProfileW(&sp, PROFILE_READ, FILE_SHARE_READ, OPEN_EXISTING);
    if (!src) return false;
    wchar_t name[] = L"sRGB Color Space Profile.icm";
    PROFILE dp{PROFILE_FILENAME, name, static_cast<DWORD>(sizeof(name))};
    HPROFILE dst = OpenColorProfileW(&dp, PROFILE_READ, FILE_SHARE_READ, OPEN_EXISTING);
    bool ok = false;
    if (dst) {
        HPROFILE prof[2] = {src, dst};
        DWORD intent[1] = {INTENT_RELATIVE_COLORIMETRIC};
        HTRANSFORM xf = CreateMultiProfileTransform(prof, 2, intent, 1, BEST_MODE, INDEX_DONT_CARE);
        if (xf) {
            ok = fn(xf);
            DeleteColorTransform(xf);
        }
        CloseColorProfile(dst);
    }
    CloseColorProfile(src);
    return ok;
}

}  // namespace

const char* const kColorEngine = "the Windows colour system";
const char* const kColorEngineCmyk = " (the reference uses LittleCMS; the two interpolate the profile's tables differently, usually within a few levels)";

bool tables_to_srgb(const std::vector<uint8_t>& icc, const uint8_t* in, bool cmyk, int w, int h, std::vector<uint8_t>& out) {
    const BMFORMAT in_fmt = cmyk ? BM_KYMCQUADS : BM_BGRTRIPLETS;  // C, M, Y, K in memory, or R, G, B
    const int in_bpp = cmyk ? 4 : 3;
    return with_mscms(icc, [&](HTRANSFORM xf) {
        out.assign(static_cast<size_t>(w) * h * 3, 0);
        return TranslateBitmapBits(xf, const_cast<uint8_t*>(in), in_fmt, w, h, static_cast<DWORD>(w) * in_bpp,
                                   out.data(), BM_BGRTRIPLETS, static_cast<DWORD>(w) * 3, nullptr, 0) != FALSE;
    });  // BM_BGRTRIPLETS: R, G, B in memory
}

// The same with 16 bits, in place, some rows at a time. BM_16b_RGB is B, G, R in memory, the other way round than the format above.
bool tables_to_srgb(const std::vector<uint8_t>& icc, RgbImage16& img) {
    return with_mscms(icc, [&](HTRANSFORM xf) {
        const size_t row = static_cast<size_t>(img.width) * 3;
        const int rows = static_cast<int>(std::clamp<size_t>((size_t{8} << 20) / row, 1, static_cast<size_t>(img.height)));
        std::vector<uint16_t> in(row * rows), out(row * rows);
        for (int y = 0; y < img.height; y += rows) {
            const int n = std::min(rows, img.height - y);
            uint16_t* const px = img.rgb.data() + row * y;
            for (size_t i = 0; i < row * n; i += 3) in[i] = px[i + 2], in[i + 1] = px[i + 1], in[i + 2] = px[i];
            const DWORD stride = static_cast<DWORD>(row * 2);
            if (!TranslateBitmapBits(xf, in.data(), BM_16b_RGB, img.width, n, stride, out.data(), BM_16b_RGB, stride, nullptr, 0)) return false;
            for (size_t i = 0; i < row * n; i += 3) px[i] = out[i + 2], px[i + 1] = out[i + 1], px[i + 2] = out[i];
        }
        return true;
    });
}

namespace {

bool is_gray_format(const WICPixelFormatGUID& f) {
    for (const GUID* g : {&GUID_WICPixelFormatBlackWhite, &GUID_WICPixelFormat2bppGray, &GUID_WICPixelFormat4bppGray,
                          &GUID_WICPixelFormat8bppGray, &GUID_WICPixelFormat16bppGray,
                          &GUID_WICPixelFormat16bppGrayFixedPoint, &GUID_WICPixelFormat16bppGrayHalf,
                          &GUID_WICPixelFormat32bppGrayFloat, &GUID_WICPixelFormat32bppGrayFixedPoint})
        if (IsEqualGUID(f, *g)) return true;
    return false;
}

bool is_cmyk_format(const WICPixelFormatGUID& f) {
    for (const GUID* g : {&GUID_WICPixelFormat32bppCMYK, &GUID_WICPixelFormat64bppCMYK,
                          &GUID_WICPixelFormat40bppCMYKAlpha, &GUID_WICPixelFormat80bppCMYKAlpha})
        if (IsEqualGUID(f, *g)) return true;
    return false;
}

// The frame as 32-bit C, M, Y, K (0 = no ink), as PIL reads CMYK files.
void read_cmyk32(IWICBitmapSource* src, RawImage& raw) {
    ComPtr<IWICFormatConverter> conv;
    hr_check(factory()->CreateFormatConverter(&conv), "format converter");
    hr_check(conv->Initialize(src, GUID_WICPixelFormat32bppCMYK, WICBitmapDitherTypeNone, nullptr, 0.0,
                              WICBitmapPaletteTypeCustom),
             "convert to 32-bit CMYK");
    UINT w = 0, h = 0;
    hr_check(conv->GetSize(&w, &h), "size");
    raw.width = static_cast<int>(w);
    raw.height = static_cast<int>(h);
    raw.px.resize(static_cast<size_t>(w) * h * 4);
    hr_check(conv->CopyPixels(nullptr, w * 4, static_cast<UINT>(raw.px.size()), raw.px.data()), "read pixels");
}

void read_rgb24(IWICBitmapSource* src, RawImage& raw) {
    ComPtr<IWICFormatConverter> conv;
    hr_check(factory()->CreateFormatConverter(&conv), "format converter");
    hr_check(conv->Initialize(src, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0,
                              WICBitmapPaletteTypeCustom),
             "convert to 24-bit RGB");
    UINT w = 0, h = 0;
    hr_check(conv->GetSize(&w, &h), "size");
    raw.width = static_cast<int>(w);
    raw.height = static_cast<int>(h);
    raw.px.resize(static_cast<size_t>(w) * h * 3);
    hr_check(conv->CopyPixels(nullptr, w * 3, static_cast<UINT>(raw.px.size()), raw.px.data()), "read pixels");
}

// In parts of 1 GB at most, for Windows takes the size as a 32-bit number. Too little memory is not a fault of the file: bad_alloc.
RgbImage16 read_rgb48(IWICBitmapSource* src) {
    ComPtr<IWICFormatConverter> conv;
    hr_check(factory()->CreateFormatConverter(&conv), "format converter");
    hr_check(conv->Initialize(src, GUID_WICPixelFormat48bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0,
                              WICBitmapPaletteTypeCustom),
             "convert to 48-bit RGB");
    RgbImage16 img;
    UINT w = 0, h = 0;
    hr_check(conv->GetSize(&w, &h), "size");
    img.width = static_cast<int>(w);
    img.height = static_cast<int>(h);
    const size_t row = static_cast<size_t>(w) * 3;
    img.rgb.resize(row * h);
    const UINT rows = static_cast<UINT>(std::max<size_t>((size_t{1} << 30) / (row * 2), 1));
    for (UINT y = 0; y < h; y += rows) {
        const UINT n = std::min(rows, h - y);
        const WICRect part{0, static_cast<INT>(y), static_cast<INT>(w), static_cast<INT>(n)};
        const HRESULT hr = conv->CopyPixels(&part, static_cast<UINT>(row * 2), static_cast<UINT>(row * 2 * n), reinterpret_cast<BYTE*>(img.rgb.data() + row * y));
        if (hr == E_OUTOFMEMORY) throw std::bad_alloc();
        hr_check(hr, "read pixels");
    }
    return img;
}

// Whether a pixel format has more than 8 bits for its first channel. One that Windows says nothing of counts as not.
bool more_than_8_bits(const WICPixelFormatGUID& f) {
    ComPtr<IWICComponentInfo> info;
    ComPtr<IWICPixelFormatInfo> format;
    if (FAILED(factory()->CreateComponentInfo(f, &info)) || FAILED(info.As(&format))) return false;
    UINT n = 0;
    if (FAILED(format->GetChannelMask(0, 0, nullptr, &n)) || n == 0 || n > 64) return false;
    BYTE mask[64] = {};
    if (FAILED(format->GetChannelMask(0, n, mask, &n))) return false;
    int bits = 0;
    for (UINT i = 0; i < n; ++i) bits += std::popcount(static_cast<unsigned>(mask[i]));
    return bits > 8;
}

// The first frame of a file in memory, which has to stay there, with its orientation (1..8) and its color profile.
struct OpenFrame {
    ComPtr<IWICStream> bytes;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    int orientation = 1;
    std::vector<uint8_t> icc;
};
OpenFrame open_frame(const uint8_t* data, size_t size, const std::string& name);

}  // namespace

std::vector<uint8_t> read_file_bytes(const std::filesystem::path& path, uint64_t max_bytes) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        throw FileError(e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND, "cannot open " + utf8_from_wide(path.wstring()) + why_failed(e));
    }
    LARGE_INTEGER size{};
    std::vector<uint8_t> data;
    bool ok = GetFileSizeEx(h, &size) != 0 && size.QuadPart >= 0 && size.QuadPart < (1ll << 40);
    if (ok && static_cast<uint64_t>(size.QuadPart) > max_bytes) {
        CloseHandle(h);
        throw FileTooLarge(utf8_from_wide(path.filename().wstring()) + ": file larger than " +
                           std::to_string((max_bytes + 1) >> 30) + " GiB");
    }
    if (ok) {
        data.resize(static_cast<size_t>(size.QuadPart));
        size_t done = 0;
        while (ok && done < data.size()) {
            DWORD got = 0;
            const DWORD want = static_cast<DWORD>(std::min<size_t>(data.size() - done, 1u << 30));
            ok = ReadFile(h, data.data() + done, want, &got, nullptr) != 0;
            if (ok && got == 0) ok = false, SetLastError(ERROR_HANDLE_EOF);  // it has become shorter
            done += got;
        }
    }
    const DWORD err = GetLastError();
    CloseHandle(h);
    if (!ok) throw FileError(false, "cannot read " + utf8_from_wide(path.wstring()) + why_failed(err));
    return data;
}

RgbImage load_image_srgb(const std::filesystem::path& path) {
    const std::vector<uint8_t> bytes = read_file_bytes(path, kMaxImageFileBytes);
    return load_image_srgb_memory(bytes.data(), bytes.size(), utf8_from_wide(path.filename().wstring()));
}

namespace {

OpenFrame open_frame(const uint8_t* data, size_t size, const std::string& name) {
    IWICImagingFactory* f = factory();
    OpenFrame o;
    ComPtr<IWICStream>& mem = o.bytes;
    hr_check(f->CreateStream(&mem), "stream");
    SRUP_REQUIRE(size <= kMaxImageFileBytes, "image: file larger than 4 GiB");
    if (size == 0) throw ImageDecodeError(name + ": the file is empty (0 bytes)");
    hr_check(mem->InitializeFromMemory(const_cast<BYTE*>(data), static_cast<DWORD>(size)), "memory stream");
    ComPtr<IWICBitmapDecoder>& dec = o.decoder;
    {
        const HRESULT hr = f->CreateDecoderFromStream(mem.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &dec);
        if (FAILED(hr)) {
            char buf[32];
            std::snprintf(buf, sizeof buf, " (HRESULT 0x%08lX)", static_cast<unsigned long>(hr));
            throw ImageDecodeError(name + ": not an image Windows can decode" + buf);
        }
    }
    ComPtr<IWICBitmapFrameDecode>& frame = o.frame;
    hr_check(dec->GetFrame(0, &frame), "first frame");
    // WIC exposes the EXIF orientation of JPEG and TIFF files; a PNG eXIf chunk (and a WebP EXIF chunk where WIC
    // does not expose it) is read from the bytes, as PIL's exif_transpose in the reference does
    o.orientation = exif_orientation(frame.Get());
    if (!o.orientation) o.orientation = exif_block_orientation(extract_metadata(data, size).exif);
    if (!o.orientation) o.orientation = 1;

    // embedded ICC profile -> sRGB (sRGB profiles and missing profiles: plain conversion, as the reference)
    std::vector<uint8_t>& icc = o.icc;
    UINT count = 0;
    if (SUCCEEDED(frame->GetColorContexts(0, nullptr, &count)) && count > 0) {
        std::vector<ComPtr<IWICColorContext>> ctx(count);
        std::vector<IWICColorContext*> raw(count);
        for (UINT i = 0; i < count; ++i) {
            hr_check(f->CreateColorContext(&ctx[i]), "color context");
            raw[i] = ctx[i].Get();
        }
        UINT got = 0;
        if (SUCCEEDED(frame->GetColorContexts(count, raw.data(), &got))) {
            for (UINT i = 0; i < got; ++i) {
                WICColorContextType type{};
                if (FAILED(raw[i]->GetType(&type)) || type != WICColorContextProfile) continue;
                UINT n = 0;
                if (FAILED(raw[i]->GetProfileBytes(0, nullptr, &n)) || n == 0) break;
                icc.resize(n);
                if (FAILED(raw[i]->GetProfileBytes(n, icc.data(), &n))) icc.clear();
                break;
            }
        }
    }
    return o;
}

}  // namespace

RgbImage load_image_srgb_memory(const uint8_t* data, size_t size, const std::string& name) {
    WicScope com;
    OpenFrame open = open_frame(data, size, name);
    WICPixelFormatGUID native{};
    hr_check(open.frame->GetPixelFormat(&native), "pixel format");
    RawImage raw;
    raw.icc = std::move(open.icc);
    raw.orientation = open.orientation;
    raw.gray = is_gray_format(native), raw.cmyk = is_cmyk_format(native);
    if (raw.cmyk) read_cmyk32(open.frame.Get(), raw);
    else {
        read_rgb24(open.frame.Get(), raw);
        raw.deep = more_than_8_bits(native);
    }
    return raw_to_srgb(std::move(raw), name);
}

RgbImage16 load_image_srgb16_memory(const uint8_t* data, size_t size, const std::string& name, ColorWay way) {
    WicScope com;
    const OpenFrame open = open_frame(data, size, name);
    RgbImage16 img = read_rgb48(open.frame.Get());
    raw_to_srgb16(img, open.icc, open.orientation, name, way);
    return img;
}

void save_png(const std::filesystem::path& path, const RgbImage& image) {
    WicScope com;
    IWICImagingFactory* f = factory();
    ComPtr<IWICStream> stream;
    hr_check(f->CreateStream(&stream), "stream");
    hr_check(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE),
             ("cannot write " + utf8_from_wide(path.wstring())).c_str());
    ComPtr<IWICBitmapEncoder> enc;
    hr_check(f->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc), "PNG encoder");
    hr_check(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache), "encoder init");
    ComPtr<IWICBitmapFrameEncode> frame;
    hr_check(enc->CreateNewFrame(&frame, nullptr), "frame");
    hr_check(frame->Initialize(nullptr), "frame init");
    hr_check(frame->SetSize(static_cast<UINT>(image.width), static_cast<UINT>(image.height)), "frame size");
    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    hr_check(frame->SetPixelFormat(&fmt), "pixel format");
    SRUP_REQUIRE(IsEqualGUID(fmt, GUID_WICPixelFormat24bppBGR), "PNG encoder does not take 24-bit BGR");
    std::vector<uint8_t> bgr(image.rgb.size());
    for (size_t i = 0; i < bgr.size(); i += 3) {
        bgr[i] = image.rgb[i + 2];
        bgr[i + 1] = image.rgb[i + 1];
        bgr[i + 2] = image.rgb[i];
    }
    const UINT stride = static_cast<UINT>(image.width) * 3;
    hr_check(frame->WritePixels(static_cast<UINT>(image.height), stride, static_cast<UINT>(bgr.size()), bgr.data()),
             "write pixels");
    hr_check(frame->Commit(), "frame commit");
    hr_check(enc->Commit(), "encoder commit");
}

}  // namespace srup
