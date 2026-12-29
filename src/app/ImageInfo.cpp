#include "pch.h"
#include "ImageInfo.h"

#include <wincodec.h>

#include "ImageDecode.h"

namespace srup_app
{
    namespace
    {
        // Worker threads may have no COM apartment yet; join the multithreaded one for the call (WIC is free-threaded).
        struct ComScope
        {
            bool initialized = SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
            ~ComScope()
            {
                if (initialized) CoUninitialize();
            }
        };
    }

    ExtensionSet DecodableExtensions()
    {
        ComScope com;
        ExtensionSet set;
        winrt::com_ptr<IWICImagingFactory> factory;
        if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.put())))) return set;
        winrt::com_ptr<IEnumUnknown> en;
        if (FAILED(factory->CreateComponentEnumerator(WICDecoder, WICComponentEnumerateDefault, en.put()))) return set;
        winrt::com_ptr<IUnknown> unk;
        ULONG got = 0;
        while (en->Next(1, unk.put(), &got) == S_OK && got == 1)
        {
            auto info = unk.try_as<IWICBitmapCodecInfo>();
            unk = nullptr;
            if (!info) continue;
            UINT len = 0;
            if (FAILED(info->GetFileExtensions(0, nullptr, &len)) || len == 0) continue;
            std::wstring list(len, L'\0');
            if (FAILED(info->GetFileExtensions(len, list.data(), &len))) continue;
            list.resize(wcsnlen(list.c_str(), list.size()));
            size_t start = 0;
            while (start < list.size())
            {
                size_t comma = list.find(L',', start);
                std::wstring e = list.substr(start, comma == std::wstring::npos ? std::wstring::npos : comma - start);
                start = comma == std::wstring::npos ? list.size() : comma + 1;
                if (e.empty()) continue;
                if (e[0] != L'.') e.insert(e.begin(), L'.');
                CharLowerBuffW(e.data(), static_cast<DWORD>(e.size()));
                set.insert(e);
            }
        }
        return set;
    }

    std::wstring ExtensionPattern(ExtensionSet const& extensions)
    {
        std::wstring p;
        for (auto const& e : extensions)
        {
            if (!p.empty()) p += L';';
            p += L'*' + e;
        }
        return p;
    }

    PixelSize ReadImageSize(std::wstring const& path)
    {
        ComScope com;
        winrt::com_ptr<IWICImagingFactory> factory;
        if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.put())))) return {};
        winrt::com_ptr<IWICBitmapDecoder> decoder;
        if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.put())))
            return {};
        winrt::com_ptr<IWICBitmapFrameDecode> frame;
        if (FAILED(decoder->GetFrame(0, frame.put()))) return {};
        UINT w = 0, h = 0;
        if (FAILED(frame->GetSize(&w, &h))) return {};
        // EXIF orientations 5 to 8 turn the picture by a quarter: the displayed size is swapped.
        if (ReadOrientation(frame.get(), path) >= 5) std::swap(w, h);
        return {w, h};
    }
}
