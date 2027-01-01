// Windows: write_png (image_write.h), through the Windows Imaging Component.
#include <windows.h>
#include <objidl.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "api_internal.h"
#include "image_io.h"
#include "image_write.h"

using Microsoft::WRL::ComPtr;

namespace srup {

namespace {

// A write-only IStream over a file that inserts `insert` after the first 33 bytes (signature and IHDR): the encoder
// sees a plain PNG stream, the file gets the record chunks directly after IHDR. Positions at or past 33 are shifted.
class InsertingFileStream : public IStream {
public:
    InsertingFileStream(HANDLE h, std::vector<uint8_t> insert) : h_(h), ins_(std::move(insert)) {}

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IStream) || riid == __uuidof(ISequentialStream)) {
            *ppv = static_cast<IStream*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG r = --refs_;
        if (r == 0) delete this;
        return r;
    }

    // ISequentialStream
    HRESULT STDMETHODCALLTYPE Read(void*, ULONG, ULONG*) override { return STG_E_ACCESSDENIED; }
    HRESULT STDMETHODCALLTYPE Write(const void* pv, ULONG cb, ULONG* written) override {
        const uint8_t* p = static_cast<const uint8_t*>(pv);
        ULONG done = 0;
        while (done < cb) {
            ULONG n = cb - done;
            if (pos_ < kHead) n = static_cast<ULONG>(std::min<uint64_t>(n, kHead - pos_));
            if (!write_at(physical(pos_), p + done, n)) {
                if (written) *written = done;
                return STG_E_WRITEFAULT;
            }
            pos_ += n;
            done += n;
            if (pos_ == kHead && !inserted_) {
                if (!write_at(kHead, ins_.data(), static_cast<ULONG>(ins_.size()))) return STG_E_WRITEFAULT;
                inserted_ = true;
            }
            size_ = std::max(size_, pos_);
        }
        if (written) *written = done;
        return S_OK;
    }

    // IStream
    HRESULT STDMETHODCALLTYPE Seek(LARGE_INTEGER move, DWORD origin, ULARGE_INTEGER* newpos) override {
        int64_t base = 0;
        if (origin == STREAM_SEEK_CUR) base = static_cast<int64_t>(pos_);
        else if (origin == STREAM_SEEK_END) base = static_cast<int64_t>(size_);
        else if (origin != STREAM_SEEK_SET) return STG_E_INVALIDFUNCTION;
        const int64_t np = base + move.QuadPart;
        if (np < 0) return STG_E_INVALIDFUNCTION;
        pos_ = static_cast<uint64_t>(np);
        if (newpos) newpos->QuadPart = pos_;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE SetSize(ULARGE_INTEGER sz) override {
        size_ = sz.QuadPart;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE CopyTo(IStream*, ULARGE_INTEGER, ULARGE_INTEGER*, ULARGE_INTEGER*) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE Commit(DWORD) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE Revert() override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE LockRegion(ULARGE_INTEGER, ULARGE_INTEGER, DWORD) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE UnlockRegion(ULARGE_INTEGER, ULARGE_INTEGER, DWORD) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE Stat(STATSTG* st, DWORD) override {
        if (!st) return STG_E_INVALIDPOINTER;
        std::memset(st, 0, sizeof *st);
        st->type = STGTY_STREAM;
        st->cbSize.QuadPart = size_;
        st->grfMode = STGM_WRITE;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Clone(IStream**) override { return E_NOTIMPL; }

    bool complete() const { return inserted_ || ins_.empty(); }
    uint64_t physical_size() const { return size_ + (size_ >= kHead ? ins_.size() : 0); }
    DWORD error() const { return error_; }  // why a write failed; 0: none did

private:
    static constexpr uint64_t kHead = 33;  // PNG signature (8) + IHDR chunk (4 + 4 + 13 + 4)
    uint64_t physical(uint64_t logical) const { return logical < kHead ? logical : logical + ins_.size(); }
    bool write_at(uint64_t off, const uint8_t* p, ULONG n) {
        if (n == 0) return true;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD w = 0;
        const bool ok = WriteFile(h_, p, n, &w, &ov) != 0;
        if (ok && w == n) return true;
        error_ = ok ? ERROR_DISK_FULL : GetLastError();
        return false;
    }

    std::atomic<ULONG> refs_{1};
    HANDLE h_;
    std::vector<uint8_t> ins_;
    uint64_t pos_ = 0, size_ = 0;
    bool inserted_ = false;
    DWORD error_ = 0;
};

void hr_ok(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "PNG: %s (HRESULT 0x%08lX)", what, static_cast<unsigned long>(hr));
        throw ApiError(hr == E_OUTOFMEMORY ? SRUP_E_HOST_OUT_OF_MEMORY : SRUP_E_IO, buf);
    }
}

}  // namespace

void write_png(const std::filesystem::path& target, bool overwrite, const EncodePixels& o, std::vector<uint8_t>&& chunks) {
    check_target_free(target, overwrite);
    const std::wstring tmp = temp_name_beside(target);
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        throw ApiError(e == ERROR_PATH_NOT_FOUND ? SRUP_E_NOT_FOUND : SRUP_E_IO,
                       "cannot create a file in the folder of " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
    gone_with_the_program(h, true);
    ComPtr<InsertingFileStream> stream;
    try {
        WicScope com;
        IWICImagingFactory* f = wic_factory();
        stream.Attach(new InsertingFileStream(h, std::move(chunks)));
        ComPtr<IWICBitmapEncoder> enc;
        hr_ok(f->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc), "encoder");
        hr_ok(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache), "encoder init");
        ComPtr<IWICBitmapFrameEncode> frame;
        hr_ok(enc->CreateNewFrame(&frame, nullptr), "frame");
        hr_ok(frame->Initialize(nullptr), "frame init");
        hr_ok(frame->SetSize(static_cast<UINT>(o.width), static_cast<UINT>(o.height)), "frame size");
        // GRAY8 (srup_image_write only) is written as PNG colour type 0, 8 bits
        const bool grey = o.format == SRUP_FORMAT_GRAY8;
        const WICPixelFormatGUID want = grey ? GUID_WICPixelFormat8bppGray : GUID_WICPixelFormat24bppBGR;
        WICPixelFormatGUID fmt = want;
        hr_ok(frame->SetPixelFormat(&fmt), "pixel format");
        if (!IsEqualGUID(fmt, want))
            throw ApiError(SRUP_E_INTERNAL, grey ? "PNG encoder does not take 8-bit grey" : "PNG encoder does not take 24-bit BGR");
        // The whole image in one WritePixels call, as the CLI always did (the encoded bytes depend on it). One call takes less
        // than 4 GiB: a larger image goes in bands of rows of up to 256 MiB, without a second copy of it all.
        const size_t row = static_cast<size_t>(o.width) * (grey ? 1 : 3);
        const int band = row * o.height <= 0xffffffffu
                             ? o.height
                             : static_cast<int>(std::max<size_t>(1, std::min<size_t>(o.height, (size_t{256} << 20) / row)));
        std::vector<uint8_t> bgr(row * band);
        const int src_px = o.format == SRUP_FORMAT_BGRA8 ? 4 : 3;
        for (int y0 = 0; y0 < o.height; y0 += band) {
            const int n = std::min(band, o.height - y0);
            for (int y = 0; y < n; ++y) {
                const uint8_t* s = o.data + static_cast<size_t>(y0 + y) * o.stride;
                uint8_t* d = bgr.data() + row * y;
                if (grey) {
                    std::memcpy(d, s, row);
                    continue;
                }
                for (int x = 0; x < o.width; ++x) {
                    const uint8_t* px = s + static_cast<size_t>(x) * src_px;
                    if (src_px == 3) d[3 * x] = px[2], d[3 * x + 1] = px[1], d[3 * x + 2] = px[0];
                    else d[3 * x] = px[0], d[3 * x + 1] = px[1], d[3 * x + 2] = px[2];
                }
            }
            hr_ok(frame->WritePixels(static_cast<UINT>(n), static_cast<UINT>(row), static_cast<UINT>(row * n), bgr.data()),
                  "write pixels");
        }
        hr_ok(frame->Commit(), "frame commit");
        hr_ok(enc->Commit(), "encoder commit");
        if (!stream->complete()) throw ApiError(SRUP_E_INTERNAL, "PNG: no IHDR was written");
        LARGE_INTEGER end;
        end.QuadPart = static_cast<LONGLONG>(stream->physical_size());
        if (!SetFilePointerEx(h, end, nullptr, FILE_BEGIN) || !SetEndOfFile(h) || !FlushFileBuffers(h)) {
            const DWORD e = GetLastError();
            throw ApiError(SRUP_E_IO, "cannot write " + utf8_from_wide(target.wstring()) + why_failed(e));
        }
        gone_with_the_program(h, false);
    } catch (...) {
        CloseHandle(h);
        DeleteFileW(tmp.c_str());
        if (stream && stream->error())  // the encoder only says that a write failed
            throw ApiError(SRUP_E_IO, "cannot write " + utf8_from_wide(target.wstring()) + why_failed(stream->error()));
        throw;
    }
    CloseHandle(h);
    if (!MoveFileExW(tmp.c_str(), target.c_str(), (overwrite ? MOVEFILE_REPLACE_EXISTING : 0) | MOVEFILE_WRITE_THROUGH)) {
        const DWORD e = GetLastError();
        DeleteFileW(tmp.c_str());
        if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS)
            throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
        throw ApiError(SRUP_E_IO, "cannot rename the written file to " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
}

}  // namespace srup
