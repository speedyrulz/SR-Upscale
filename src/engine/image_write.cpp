// Windows: see image_write.h.
#include "image_write.h"

#include <windows.h>
#include <objidl.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

#include "api_internal.h"
#include "image_io.h"

using Microsoft::WRL::ComPtr;

namespace srup {

namespace {

void hr_ok(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "JPEG: %s (HRESULT 0x%08lX)", what, static_cast<unsigned long>(hr));
        throw ApiError(hr == E_OUTOFMEMORY ? SRUP_E_HOST_OUT_OF_MEMORY : SRUP_E_IO, buf);
    }
}

// One row of the caller's pixels as B, G, R (WIC's 24-bit BGR), or as they are for GRAY8 (WIC's 8-bit grey).
void row_to_bgr(const EncodePixels& px, int y, uint8_t* d) {
    const uint8_t* s = px.data + static_cast<size_t>(y) * px.stride;
    if (px.format == SRUP_FORMAT_GRAY8) {
        std::memcpy(d, s, static_cast<size_t>(px.width));
    } else if (px.format == SRUP_FORMAT_BGRA8) {
        for (int x = 0; x < px.width; ++x) d[3 * x] = s[4 * x], d[3 * x + 1] = s[4 * x + 1], d[3 * x + 2] = s[4 * x + 2];
    } else {
        for (int x = 0; x < px.width; ++x) d[3 * x] = s[3 * x + 2], d[3 * x + 1] = s[3 * x + 1], d[3 * x + 2] = s[3 * x];
    }
}

}  // namespace

std::wstring temp_name_beside(const std::filesystem::path& target) {
    std::random_device rd;
    wchar_t buf[40];
    std::swprintf(buf, 40, L".%08x%08x.srup-tmp", rd(), rd());
    return (target.parent_path() / buf).wstring();  // not the target's name with an ending: that can pass 255 characters
}

void gone_with_the_program(void* file, bool gone) {
    FILE_DISPOSITION_INFO info{static_cast<BOOLEAN>(gone)};
    SetFileInformationByHandle(file, FileDispositionInfo, &info, sizeof info);
}

std::string why_failed(unsigned long win32_error) {
    if (win32_error == ERROR_DISK_FULL || win32_error == ERROR_HANDLE_DISK_FULL) return ": the disk is full";
    wchar_t buf[256];
    DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, win32_error, 0, buf, 256, nullptr);
    while (n > 0 && (buf[n - 1] == L'\r' || buf[n - 1] == L'\n' || buf[n - 1] == L' ' || buf[n - 1] == L'.')) --n;
    return n ? ": " + utf8_from_wide(std::wstring(buf, n)) : ": Windows error " + std::to_string(win32_error);
}

void check_target_free(const std::filesystem::path& target, bool overwrite) {
    if (!overwrite && GetFileAttributesW(target.c_str()) != INVALID_FILE_ATTRIBUTES)
        throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
}

void write_file_via_temp(const std::filesystem::path& target, bool overwrite, const std::vector<uint8_t>& bytes) {
    check_target_free(target, overwrite);
    const std::wstring tmp = temp_name_beside(target);
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        throw ApiError(e == ERROR_PATH_NOT_FOUND ? SRUP_E_NOT_FOUND : SRUP_E_IO,
                       "cannot create a file in the folder of " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
    gone_with_the_program(h, true);
    bool ok = true;
    for (size_t done = 0; ok && done < bytes.size();) {
        const DWORD n = static_cast<DWORD>(std::min<size_t>(bytes.size() - done, 1u << 30));
        DWORD w = 0;
        ok = WriteFile(h, bytes.data() + done, n, &w, nullptr) != 0;
        if (ok && w != n) ok = false, SetLastError(ERROR_DISK_FULL);
        done += n;
    }
    ok = ok && FlushFileBuffers(h);
    const DWORD err = GetLastError();
    if (ok) gone_with_the_program(h, false);
    CloseHandle(h);
    if (!ok) {
        DeleteFileW(tmp.c_str());
        throw ApiError(SRUP_E_IO, "cannot write " + utf8_from_wide(target.wstring()) + why_failed(err));
    }
    if (!MoveFileExW(tmp.c_str(), target.c_str(), (overwrite ? MOVEFILE_REPLACE_EXISTING : 0) | MOVEFILE_WRITE_THROUGH)) {
        const DWORD e = GetLastError();
        DeleteFileW(tmp.c_str());
        if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS)
            throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
        throw ApiError(SRUP_E_IO, "cannot rename the written file to " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
}

// Windows' JPEG encoder: 24-bit BGR in, baseline Huffman, the quality as its ImageQuality option (quality / 100) and
// no chroma subsampling; 8-bit grey in for GRAY8, which gives a one-component file (the subsampling option does not
// apply to it).
std::vector<uint8_t> encode_jpeg(const EncodePixels& px, int quality, const ResultMetadata* meta) {
    if (px.width > kJpegMaxDimension || px.height > kJpegMaxDimension)
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "JPEG holds at most 65535 x 65535 pixels");
    WicScope com;
    IWICImagingFactory* f = wic_factory();
    ComPtr<IStream> mem;
    hr_ok(CreateStreamOnHGlobal(nullptr, TRUE, &mem), "memory stream");
    ComPtr<IWICBitmapEncoder> enc;
    hr_ok(f->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &enc), "encoder");
    hr_ok(enc->Initialize(mem.Get(), WICBitmapEncoderNoCache), "encoder init");
    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> props;
    hr_ok(enc->CreateNewFrame(&frame, &props), "frame");
    const bool grey = px.format == SRUP_FORMAT_GRAY8;
    PROPBAG2 opt[2] = {};
    VARIANT val[2];
    opt[0].pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    VariantInit(&val[0]);
    val[0].vt = VT_R4;
    val[0].fltVal = static_cast<float>(quality) / 100.0f;
    opt[1].pstrName = const_cast<LPOLESTR>(L"JpegYCrCbSubsampling");
    VariantInit(&val[1]);
    val[1].vt = VT_UI1;
    val[1].bVal = static_cast<BYTE>(WICJpegYCrCbSubsampling444);
    hr_ok(props->Write(grey ? 1 : 2, opt, val), "encoder options");
    hr_ok(frame->Initialize(props.Get()), "frame init");
    hr_ok(frame->SetSize(static_cast<UINT>(px.width), static_cast<UINT>(px.height)), "frame size");
    const WICPixelFormatGUID want = grey ? GUID_WICPixelFormat8bppGray : GUID_WICPixelFormat24bppBGR;
    WICPixelFormatGUID fmt = want;
    hr_ok(frame->SetPixelFormat(&fmt), "pixel format");
    if (!IsEqualGUID(fmt, want))
        throw ApiError(SRUP_E_INTERNAL, grey ? "JPEG encoder does not take 8-bit grey" : "JPEG encoder does not take 24-bit BGR");
    // in bands of rows, so that no second copy of a large image is made
    const size_t row = static_cast<size_t>(px.width) * (grey ? 1 : 3);
    const int band = static_cast<int>(std::max<size_t>(1, std::min<size_t>(256, (16u << 20) / row)));
    std::vector<uint8_t> bgr(row * static_cast<size_t>(std::min(band, px.height)));
    for (int y0 = 0; y0 < px.height; y0 += band) {
        const int n = std::min(band, px.height - y0);
        for (int y = 0; y < n; ++y) row_to_bgr(px, y0 + y, bgr.data() + row * y);
        hr_ok(frame->WritePixels(static_cast<UINT>(n), static_cast<UINT>(row), static_cast<UINT>(row * n), bgr.data()),
              "write pixels");
    }
    hr_ok(frame->Commit(), "frame commit");
    hr_ok(enc->Commit(), "encoder commit");
    STATSTG st{};
    hr_ok(mem->Stat(&st, STATFLAG_NONAME), "stream size");
    HGLOBAL hg = nullptr;
    hr_ok(GetHGlobalFromStream(mem.Get(), &hg), "stream memory");
    const size_t size = static_cast<size_t>(st.cbSize.QuadPart);
    const uint8_t* p = static_cast<const uint8_t*>(GlobalLock(hg));
    if (!p) throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY, "JPEG: cannot read the encoded data");
    std::vector<uint8_t> out;
    try {
        out = jpeg_with_metadata(p, size, meta);
    } catch (...) {
        GlobalUnlock(hg);
        throw;
    }
    GlobalUnlock(hg);
    return out;
}

}  // namespace srup
