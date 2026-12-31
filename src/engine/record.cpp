// C interface: the parameter record, the PNG writer that stores it, and the reader.
#include <windows.h>
#include <objidl.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "api_internal.h"
#include "api_objects.h"
#include "hash.h"
#include "image_io.h"
#include "image_write.h"
#include "record_json.h"
#include "ai_mark.h"
#include "record_xmp.h"

using Microsoft::WRL::ComPtr;

struct srup_record {
    std::string json;
    int major = 1, minor = 0;
    std::string software;
};

namespace srup {

namespace {

constexpr const char* kRecordKeyword = "SR-Upscale-Record";
constexpr const char* kRecordTitle = "SR Upscale parameters";
constexpr const char* kSoftwareName = "SR Upscale";
// 1.1: "upscale.tiling" (a record without it is from the 1024 grid) and "model.variant"
// 1.2: "vae.precision" ("fp16", "bf16"; a record without it is from the BF16 VAE)
// 1.3: "upscale.adapter" (the tiles ran with it) and "upscale.hold_colors"; only where there is one
// 1.4: "upscale.even_tones" (tile_tones.h; without it every tile kept its own broad brightness)
constexpr int kMajor = 1, kMinor = 4;
// A longer record is not written, and not read from a file (a touch-up can have some megabytes); nor an XMP packet, or a JPEG's extension, that is
// longer than the second one.
constexpr uint64_t kMaxRecordBytes = 16u << 20, kMaxXmpBytes = 32u << 20;

uint32_t crc32(const uint8_t* p, size_t n, uint32_t c = 0) {
    static const auto table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t v = i;
            for (int k = 0; k < 8; ++k) v = (v & 1) ? 0xEDB88320u ^ (v >> 1) : v >> 1;
            t[i] = v;
        }
        return t;
    }();
    c = ~c;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

void put_be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x >> 24));
    v.push_back(static_cast<uint8_t>(x >> 16));
    v.push_back(static_cast<uint8_t>(x >> 8));
    v.push_back(static_cast<uint8_t>(x));
}
uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

void append_chunk(std::vector<uint8_t>& out, const char type[4], const std::string& data) {
    put_be32(out, static_cast<uint32_t>(data.size()));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    put_be32(out, crc32(out.data() + start, out.size() - start));
}

void check_record_size(const srup_record& r) {
    if (r.json.size() > kMaxRecordBytes) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the record is too large");
}

// iTXt: keyword, NUL, compression flag 0, method 0, empty language tag, NUL, empty translated keyword, NUL, text
std::vector<uint8_t> record_chunks(const srup_record& r) {
    std::vector<uint8_t> out;
    std::string itxt = kRecordKeyword;
    itxt += '\0';
    itxt += '\0';
    itxt += '\0';
    itxt += '\0';
    itxt += '\0';
    itxt += r.json;
    append_chunk(out, "iTXt", itxt);
    if (!r.software.empty()) append_chunk(out, "tEXt", std::string("Software") + '\0' + r.software);
    return out;
}

std::string num(double v) {
    char buf[32];
    auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
}
std::string numf(float v) {
    char buf[32];
    auto r = std::to_chars(buf, buf + sizeof buf, v);  // shortest text that reads back as the same float
    return std::string(buf, r.ptr);
}
std::string q(const std::string& s) { return rjson::quote(s); }

const char* precision_name(int p) {
    switch (p) {
        case SRUP_PRECISION_BF16: return "bf16";
        case SRUP_PRECISION_INT8_CONVROT: return "int8-convrot";
    }
    return "unknown";
}
const char* layout_name(int l) {
    switch (l) {
        case SRUP_VAE_DIFFUSERS: return "diffusers";
        case SRUP_VAE_BFL: return "bfl";
        case SRUP_VAE_TAEF1: return "taef1";
    }
    return "unknown";
}

// Validates a parsed record; returns the state.
srup_record_state check_record(const rjson::Value& v, int* major, int* minor, std::string* why) {
    auto bad = [&](const char* w) {
        *why = w;
        return SRUP_RECORD_DAMAGED;
    };
    if (v.kind != rjson::Value::Object) return bad("not a JSON object");
    const rjson::Value* rec = v.get("record");
    const rjson::Value* ver = v.get("version");
    if (!rec || rec->kind != rjson::Value::String || rec->str != kRecordTitle) return bad("\"record\" missing or wrong");
    if (!ver || ver->kind != rjson::Value::String) return bad("\"version\" missing or not a string");
    const std::string& vs = ver->str;
    const size_t dot = vs.find('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= vs.size() ||
        vs.find_first_not_of("0123456789", 0) != dot || vs.find_first_not_of("0123456789", dot + 1) != std::string::npos ||
        vs.size() > 12)
        return bad("\"version\" is not major.minor");
    // up to ten digits can exceed an int: such a version is a damaged record, not an error of ours
    const char* const vb = vs.data();
    const auto rmaj = std::from_chars(vb, vb + dot, *major);
    const auto rmin = std::from_chars(vb + dot + 1, vb + vs.size(), *minor);
    if (rmaj.ec != std::errc() || rmaj.ptr != vb + dot || rmin.ec != std::errc() || rmin.ptr != vb + vs.size())
        return bad("\"version\" number is too large");
    if (*major > kMajor) return SRUP_RECORD_NEWER;
    if (*major < 1) return bad("\"version\" major below 1");
    const rjson::Value* sw = v.get("software");
    const rjson::Value* swn = sw ? sw->get("name") : nullptr;
    if (!swn || swn->kind != rjson::Value::String) return bad("\"software.name\" missing or not a string");
    const rjson::Value* up = v.get("upscale");
    const rjson::Value* sc = up ? up->get("scale") : nullptr;
    if (!sc || sc->kind != rjson::Value::Number) return bad("\"upscale.scale\" missing or not a number");
    const rjson::Value* out = v.get("output");
    if (!out || out->kind != rjson::Value::Object) return bad("\"output\" missing or not an object");
    for (const char* k : {"width", "height"}) {
        const rjson::Value* d = out->get(k);
        if (d && d->kind != rjson::Value::Number) return bad("\"output\" size is not a number");
    }
    return SRUP_RECORD_VALID;
}

// ---- PNG writing --------------------------------------------------------------------------------------------------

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

void write_png_file(const srup_png_write_options& o, const srup_record* rec, const std::string& source_type = {}) {
    if (rec) check_record_size(*rec);
    const std::filesystem::path target(o.path);
    const bool overwrite = (o.flags & SRUP_WRITE_OVERWRITE) != 0;
    if (!overwrite && GetFileAttributesW(target.c_str()) != INVALID_FILE_ATTRIBUTES)
        throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
    const std::wstring tmp = temp_name_beside(target);
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        throw ApiError(e == ERROR_PATH_NOT_FOUND ? SRUP_E_NOT_FOUND : SRUP_E_IO,
                       "cannot create a file in the folder of " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
    bool ok = false;
    ComPtr<InsertingFileStream> stream;
    try {
        WicScope com;
        IWICImagingFactory* f = wic_factory();
        // source metadata first, then the record and Software
        std::vector<uint8_t> ins;
        if (o.metadata_source || !source_type.empty())
            ins = metadata_chunks(o.metadata_source ? o.metadata_source->meta : SourceMetadata{}, o.width, o.height, source_type);
        if (rec) {
            const std::vector<uint8_t> r = record_chunks(*rec);
            ins.insert(ins.end(), r.begin(), r.end());
        }
        stream.Attach(new InsertingFileStream(h, std::move(ins)));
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
                const uint8_t* s = static_cast<const uint8_t*>(o.pixels) + static_cast<size_t>(y0 + y) * o.stride;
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
        ok = true;
    } catch (...) {
        CloseHandle(h);
        DeleteFileW(tmp.c_str());
        if (stream && stream->error())  // the encoder only says that a write failed
            throw ApiError(SRUP_E_IO, "cannot write " + utf8_from_wide(target.wstring()) + why_failed(stream->error()));
        throw;
    }
    CloseHandle(h);
    (void)ok;
    if (!MoveFileExW(tmp.c_str(), target.c_str(), (overwrite ? MOVEFILE_REPLACE_EXISTING : 0) | MOVEFILE_WRITE_THROUGH)) {
        const DWORD e = GetLastError();
        DeleteFileW(tmp.c_str());
        if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS)
            throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
        throw ApiError(SRUP_E_IO, "cannot rename the written file to " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
}

// ---- reading ------------------------------------------------------------------------------------------------------

// The record in the result's XMP packet (JPEG and WebP): merged into the source's packet, or a minimal packet. A JPEG
// keeps its packet in one APP1 segment; when the merged packet does not fit, the source's padding goes, and when it
// still does not fit, the record goes into segments of its own beside the source's packet (record_xmp.h), or beside a
// minimal one when it is too long for a segment alone. A packet without the source's still has the source type.
void add_record_xmp(ResultMetadata& meta, const srup_record& r, bool jpeg) {
    if (!xml_can_carry(r.json) || !xml_can_carry(r.software))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "the record holds a control character that XMP cannot carry");
    const size_t most = jpeg ? kJpegMaxXmpBytes : static_cast<size_t>(kMaxXmpBytes);
    std::string x = xmp_with_record(meta.xmp, r.json, r.software, meta.xmp_least);
    bool fits = x.size() <= most;
    const auto beside = [&](const std::string& source) {
        if (meta.xmp_extension.empty()) {
            meta.xmp_extension = xmp_extension_record(r.json);
            meta.xmp_extension_name = md5_name(meta.xmp_extension.data(), meta.xmp_extension.size());
        }
        x = xmp_with_extension(source, r.software, meta.xmp_extension_name, meta.xmp_least);
        return x.size() <= most;
    };
    if (!fits && !meta.xmp.empty()) {
        const std::string tight = xmp_without_padding(meta.xmp);
        x = xmp_with_record(tight, r.json, r.software, meta.xmp_least);
        fits = x.size() <= most || (jpeg && (beside(meta.xmp) || beside(tight)));
        if (!fits) {  // the record wins
            meta.xmp_extension.clear(), meta.xmp_extension_name.clear();
            x = xmp_with_record({}, r.json, r.software, meta.xmp_least);
            fits = x.size() <= most;
        }
    }
    if (!fits && jpeg) fits = beside({});
    if (!fits || meta.xmp_extension.size() > kMaxXmpBytes) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the record is too large");
    meta.xmp = std::move(x);
}

// The same without a record: a JPEG's segment that the packet does not fit gets it without its padding, or the source type alone.
void fit_xmp(ResultMetadata& meta) {
    if (meta.xmp_least.empty() || meta.xmp.size() <= kJpegMaxXmpBytes) return;
    meta.xmp = xmp_without_padding(meta.xmp);
    if (meta.xmp.size() > kJpegMaxXmpBytes) meta.xmp = meta.xmp_least;
}

struct FileHandle {
    HANDLE h = INVALID_HANDLE_VALUE;
    FileHandle() = default;
    FileHandle(FileHandle&& o) noexcept : h(o.h) { o.h = INVALID_HANDLE_VALUE; }
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;
    ~FileHandle() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    bool read(void* p, DWORD n) {
        DWORD got = 0;
        return ReadFile(h, p, n, &got, nullptr) && got == n;
    }
    bool skip(int64_t n) {
        LARGE_INTEGER d;
        d.QuadPart = n;
        return SetFilePointerEx(h, d, nullptr, FILE_CURRENT) != 0;
    }
    bool seek(int64_t at) {
        LARGE_INTEGER d;
        d.QuadPart = at;
        return SetFilePointerEx(h, d, nullptr, FILE_BEGIN) != 0;
    }
    uint64_t size() const {
        LARGE_INTEGER n;
        return GetFileSizeEx(h, &n) ? static_cast<uint64_t>(n.QuadPart) : 0;
    }
    uint64_t left() const {  // before anything is allocated for what a file says of itself
        LARGE_INTEGER none{}, at;
        const uint64_t all = size();
        return SetFilePointerEx(h, none, &at, FILE_CURRENT) && static_cast<uint64_t>(at.QuadPart) < all ? all - static_cast<uint64_t>(at.QuadPart) : 0;
    }
};

// What a reader found of the record, before the JSON is checked.
struct RecordText {
    bool found = false, damaged = false;
    std::string text, software, why;
};

// PNG, after the signature: chunk headers up to the first IDAT; the record's iTXt and the first "Software" tEXt.
void png_record_text(FileHandle& f, RecordText& t) {
    for (;;) {
        uint8_t ch[8];
        if (!f.read(ch, 8)) break;  // truncated file: whatever was found so far
        const uint32_t len = be32(ch);
        const std::string type(reinterpret_cast<char*>(ch + 4), 4);
        if (type == "IDAT" || type == "IEND") break;
        const bool want = (type == "iTXt" && !t.found) || (type == "tEXt" && t.software.empty());
        if (!want || len > kMaxRecordBytes + 64) {  // a text chunk this large is not a record (64: what stands before its text)
            if (!f.skip(static_cast<int64_t>(len) + 4)) break;
            continue;
        }
        std::vector<uint8_t> data(f.left() >= len + 4ull ? len + 4ull : 0);
        if (data.empty() || !f.read(data.data(), len + 4)) {
            if (type == "iTXt") t.damaged = true, t.why = "file ends inside a text chunk";
            break;
        }
        uint32_t c = crc32(ch + 4, 4);
        c = crc32(data.data(), len, c);
        const bool crc_ok = c == be32(data.data() + len);
        const std::string body(reinterpret_cast<char*>(data.data()), len);
        const size_t nul = body.find('\0');
        const std::string key = body.substr(0, nul);
        if (type == "tEXt") {
            if (key == "Software" && crc_ok && nul != std::string::npos) t.software = body.substr(nul + 1);
            continue;
        }
        if (key != kRecordKeyword) continue;
        t.found = true;
        if (!crc_ok) {
            t.damaged = true, t.why = "CRC mismatch";
            continue;
        }
        // compression flag, method, language tag NUL, translated keyword NUL, text
        size_t p = nul + 1;
        if (p + 2 > body.size()) {
            t.damaged = true, t.why = "iTXt header cut";
            continue;
        }
        const uint8_t flag = static_cast<uint8_t>(body[p]);
        p += 2;
        const size_t lang_end = body.find('\0', p);
        const size_t tk_end = lang_end == std::string::npos ? lang_end : body.find('\0', lang_end + 1);
        if (tk_end == std::string::npos) {
            t.damaged = true, t.why = "iTXt header cut";
            continue;
        }
        if (flag != 0) {
            t.damaged = true, t.why = "compressed text";
            continue;
        }
        t.text = body.substr(tk_end + 1);
    }
}

// The record in an XMP packet. `cut`: the packet ends early (the file was truncated inside it).
void xmp_record_text(const std::string& xmp, bool cut, RecordText& t) {
    if (cut) {
        if (xmp.find(kRecordXmpNamespace) != std::string::npos)
            t.found = true, t.damaged = true, t.why = "file ends inside the XMP packet";
        return;
    }
    switch (xmp_find_record(xmp, &t.text, &t.software, &t.why)) {
        case XmpRecord::None: return;
        case XmpRecord::Damaged: t.found = true, t.damaged = true; return;
        case XmpRecord::Found:
            t.found = true;
            if (t.text.size() > kMaxRecordBytes) t.damaged = true, t.why = "record too large";
            return;
    }
}

// JPEG, after SOI: segment headers up to the first SOS; the first APP1 that holds an XMP packet, and the segments of the extension
// that it names, when the packet has no record: ours has it there, and a program that divides the metadata anew may move it.
void jpeg_record_text(FileHandle& f, RecordText& t) {
    static const char kXmpNs[] = "http://ns.adobe.com/xap/1.0/";              // with its NUL: 29 bytes
    static const char kExtensionNs[] = "http://ns.adobe.com/xmp/extension/";  // 35
    std::string name, extension;                                              // which one, and what is there of it
    std::set<uint32_t> parts;
    size_t there = 0;
    bool ours = false, before = false;  // the first packet says that the record is there; an extension came before that packet
    for (;;) {
        uint8_t b;
        if (!f.read(&b, 1)) return;
        if (b != 0xFF) return;  // not a marker: the structure ends here
        uint8_t m;
        do {
            if (!f.read(&m, 1)) return;
        } while (m == 0xFF);  // fill bytes
        if (m == 0xDA || m == 0xD9) return;                    // SOS, EOI: no more metadata
        if (m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;   // markers without a length
        uint8_t l[2];
        if (!f.read(l, 2)) return;
        const uint32_t len = (uint32_t(l[0]) << 8) | l[1];
        if (len < 2) return;
        uint32_t rest = len - 2;
        if (m == 0xE1 && !name.empty() && rest > sizeof kExtensionNs + 40) {
            char head[sizeof kExtensionNs + 40];
            if (!f.read(head, sizeof head)) return;
            rest -= sizeof head;
            if (std::memcmp(head, kExtensionNs, sizeof kExtensionNs) == 0 && std::memcmp(head + sizeof kExtensionNs, name.data(), 32) == 0) {
                const uint8_t* const numbers = reinterpret_cast<const uint8_t*>(head) + sizeof kExtensionNs + 32;
                const uint32_t all = be32(numbers), at = be32(numbers + 4);
                if (all > kMaxXmpBytes || all > f.size() || at > all || rest > all - at || (!extension.empty() && extension.size() != all)) return;
                extension.resize(all);
                if (!f.read(extension.data() + at, rest)) return;
                if (parts.insert(at).second) there += rest;
                if (there < all) continue;
                RecordText inside;
                if (md5_name(extension.data(), extension.size()) != name) inside.why = "the record is not as it was written";
                else xmp_record_text(extension, false, inside);
                if (inside.found) {
                    if (!t.software.empty()) inside.software = t.software;
                    t = std::move(inside);
                } else if (ours) {
                    t.why = inside.why.empty() ? "no record where there should be one" : inside.why;
                }
                return;
            }
        } else if (m == 0xE1 && name.empty() && rest >= sizeof kXmpNs) {
            char ns[sizeof kXmpNs];
            if (!f.read(ns, sizeof ns)) return;
            rest -= sizeof ns;
            before = before || std::memcmp(ns, kExtensionNs, sizeof ns) == 0;
            if (std::memcmp(ns, kXmpNs, sizeof ns) == 0) {
                std::string xmp(rest, '\0');
                DWORD got = 0;
                ReadFile(f.h, xmp.data(), rest, &got, nullptr);
                const bool cut = got != rest;
                xmp.resize(got);
                xmp_record_text(xmp, cut, t);
                if (t.found || cut || (name = xmp_extension_of(xmp, &ours, &t.software)).empty()) return;
                if (ours) t.found = true, t.damaged = true, t.why = "a part of the record is missing";  // until all of it is there
                if (before && !f.seek(2)) return;  // once more from the start, now that the name is known
                continue;
            }
        }
        if (!f.skip(rest)) return;
    }
}

// WebP, after "RIFF", size and "WEBP": chunk headers; the first "XMP " chunk.
void webp_record_text(FileHandle& f, RecordText& t) {
    for (;;) {
        uint8_t ch[8];
        if (!f.read(ch, 8)) return;
        const uint32_t len = uint32_t(ch[4]) | (uint32_t(ch[5]) << 8) | (uint32_t(ch[6]) << 16) | (uint32_t(ch[7]) << 24);
        if (std::memcmp(ch, "XMP ", 4) == 0 && len <= kMaxXmpBytes) {
            std::string xmp(static_cast<size_t>(std::min<uint64_t>(len, f.left())), '\0');
            DWORD got = 0;
            ReadFile(f.h, xmp.data(), static_cast<DWORD>(xmp.size()), &got, nullptr);
            const bool cut = got != len;
            xmp.resize(got);
            xmp_record_text(xmp, cut, t);
            return;
        }
        if (!f.skip(static_cast<int64_t>(len) + (len & 1))) return;
    }
}

// The record from what a reader found: NONE, DAMAGED (with the reason as the message), VALID or NEWER.
void finish_record(RecordText& t, srup_record_state* state, srup_record** out) {
    if (!t.found) return;
    int major = 0, minor = 0;
    srup_record_state st = SRUP_RECORD_DAMAGED;
    if (!t.damaged) {
        rjson::Value v;
        if (!rjson::parse(t.text, &v, &t.why)) t.why = "not JSON: " + t.why;
        else st = check_record(v, &major, &minor, &t.why);
    }
    *state = st;
    if (st == SRUP_RECORD_DAMAGED) {
        api_set_message("damaged record: " + t.why);
        return;
    }
    auto r = std::make_unique<srup_record>();
    r->json = std::move(t.text);
    r->major = major, r->minor = minor;
    r->software = std::move(t.software);
    *out = r.release();
}

FileHandle open_for_record(const wchar_t* path) {
    FileHandle f;
    f.h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                      OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f.h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        const bool nf = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND;
        throw ApiError(nf ? SRUP_E_NOT_FOUND : SRUP_E_IO, "cannot open " + utf8_from_wide(path));
    }
    return f;
}

const uint8_t kPngSignature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

}  // namespace

}  // namespace srup

using namespace srup;

extern "C" {

void srup_record_extra_init(srup_record_extra* x) {
    if (!x) return;
    std::memset(x, 0, sizeof *x);
    x->size = sizeof *x;
}

srup_status srup_job_record(const srup_job* job, const srup_record_extra* xin, srup_record** out) {
    return api_guard([&] {
        if (!job || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or out is null");
        *out = nullptr;
        srup_record_extra d;
        srup_record_extra_init(&d);
        const srup_record_extra x = xin ? read_struct(xin, d) : d;
        const Job& J = *job->job;
        ModelBinding b;
        {
            std::lock_guard lk(J.binding_mutex);
            b = J.binding;
        }
        if (!b.bound) throw ApiError(SRUP_E_TILES_MISSING, "the job has no computed tile, so no model to record");
        if (x.options_json) {
            rjson::Value v;
            std::string why;
            if (!rjson::parse(x.options_json, &v, &why)) throw ApiError(SRUP_E_RECORD, "options are not JSON: " + why);
            if (v.kind != rjson::Value::Object) throw ApiError(SRUP_E_RECORD, "options are not a JSON object");
        }
        for (const char* s : {x.app_version, x.source_name, x.source_sha256})
            if (s && !rjson::valid_utf8(s)) throw ApiError(SRUP_E_RECORD, "a text field is not UTF-8");
        const Grid& g = J.grid();
        const srup_job_settings& s = J.settings();
        const std::string app = x.app_version && *x.app_version ? x.app_version : srup_engine_version();
        const int sw = x.source_width > 0 ? x.source_width : g.W, sh = x.source_height > 0 ? x.source_height : g.H;
        std::string j = "{\n";
        j += "  \"record\": " + q(kRecordTitle) + ",\n";
        j += "  \"version\": \"" + std::to_string(kMajor) + "." + std::to_string(kMinor) + "\",\n";
        j += "  \"software\": {\"name\": " + q(kSoftwareName) + ", \"version\": " + q(app) +
             ", \"engine\": " + q(b.engine_version.empty() ? srup_engine_version() : b.engine_version) + "},\n";
        j += "  \"source\": {";
        const std::string sname = file_name_only(x.source_name ? x.source_name : "");
        if (!sname.empty()) j += "\"name\": " + q(sname) + ", ";
        j += "\"width\": " + std::to_string(sw) + ", \"height\": " + std::to_string(sh);
        if (x.source_sha256 && *x.source_sha256) j += ", \"sha256\": " + q(x.source_sha256);
        j += "},\n";
        const int iw = J.finer() ? J.finer()->from().width : g.W, ih = J.finer() ? J.finer()->from().height : g.H;
        j += "  \"input\": {\"width\": " + std::to_string(iw) + ", \"height\": " + std::to_string(ih) + "},\n";
        j += "  \"output\": {\"width\": " + std::to_string(g.outW) + ", \"height\": " + std::to_string(g.outH) + "},\n";
        j += "  \"upscale\": {\"scale\": " + std::to_string(s.scale);
        if (s.timestep <= 0.0f) j += ", \"creativity\": " + std::to_string(s.creativity) + (s.gentle ? ", \"gentle\": true" : "");
        j += ", \"timestep\": " + numf(b.timestep) + ", \"seed\": " + std::to_string(s.seed) +
             ", \"overlap\": " + num(s.overlap) + ", \"tiling\": " + q(tiling_name(g));
        if (!b.upscale_adapter.empty())
            j += ", \"adapter\": {\"model\": " + q(b.upscale_adapter) + ", \"name\": " + q(b.upscale_adapter_name) + ", \"recipe\": " +
                 q(b.upscale_recipe) + ", \"recipe_version\": " + std::to_string(b.upscale_recipe_version) + ", \"sha256\": " +
                 q(b.upscale_adapter_sha256) + "}";
        if (const ColorHold* h = J.held())
            j += ", \"hold_colors\": {\"sigma\": " + num(h->sigma()) + ", \"gain\": " + numf(h->gain()) + "}";
        if (J.finer()) j += ", \"worked_at\": {\"width\": " + std::to_string(J.work().outW) + ", \"height\": " + std::to_string(J.work().outH) + "}";
        if (J.evens_tones()) j += ", \"even_tones\": {\"sigma\": " + num(kToneSigma) + "}";
        j += "},\n";
        j += "  \"model\": {\"name\": " + q(b.transformer_name) + ", \"kind\": \"transformer\", \"generation\": \"" +
             (b.transformer.generation == SRUP_GEN_A ? "A" : "B") + "\", \"variant\": \"" +
             (b.transformer.variant == SRUP_VARIANT_FLASH ? "Flash"
              : b.transformer.variant == SRUP_VARIANT_4B  ? "4B"
                                                          : "other") +
             "\", \"precision\": \"" +
             precision_name(b.transformer.precision) + "\", \"bytes\": " + std::to_string(b.transformer.file_bytes) +
             ", \"fingerprint\": " + q(b.transformer.fingerprint) + "},\n";
        j += "  \"vae\": {\"name\": " + q(b.vae_name) + ", \"kind\": \"vae\", \"layout\": \"" +
             layout_name(b.vae.vae_layout) + "\", \"precision\": \"" + srup_vae_precision_name(b.vae_precision) +
             "\", \"bytes\": " + std::to_string(b.vae.file_bytes) +
             ", \"fingerprint\": " + q(b.vae.fingerprint) + "},\n";
        j += "  \"engine\": {\"attention\": " + q(b.attention) + ", \"int8_path\": \"" +
             (b.int8_path == 1 ? "fused" : b.int8_path == 2 ? "dequant" : "none") +
             "\", \"exact_input\": " + (s.exact_input ? "true" : "false") + "}";
        if (x.options_json) j += ",\n  \"options\": " + std::string(x.options_json);
        j += "\n}\n";
        auto r = std::make_unique<srup_record>();
        r->json = std::move(j);
        r->major = kMajor, r->minor = kMinor;
        r->software = std::string(kSoftwareName) + " " + app;
        *out = r.release();
        return SRUP_OK;
    });
}

const char* srup_record_json(const srup_record* r) { return r ? r->json.c_str() : ""; }
int32_t srup_record_version_major(const srup_record* r) { return r ? r->major : 0; }
int32_t srup_record_version_minor(const srup_record* r) { return r ? r->minor : 0; }
const char* srup_record_software(const srup_record* r) { return r ? r->software.c_str() : ""; }
void srup_record_destroy(srup_record* r) { delete r; }

void srup_png_write_options_init(srup_png_write_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->format = SRUP_FORMAT_RGB8;
}

srup_status srup_png_write(const srup_png_write_options* oin) {
    return api_guard([&] {
        if (!size_ok(oin)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "options are null");
        srup_png_write_options d;
        srup_png_write_options_init(&d);
        const srup_png_write_options o = read_struct(oin, d);
        if (!o.path || !o.pixels || o.width < 1 || o.height < 1)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "path, pixels or size missing");
        if (o.format != SRUP_FORMAT_RGB8 && o.format != SRUP_FORMAT_BGRA8)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "format must be RGB8 or BGRA8");
        if (o.stride < static_cast<size_t>(o.width) * (o.format == SRUP_FORMAT_BGRA8 ? 4 : 3))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "stride too small");
        write_png_file(o, o.record);
        return SRUP_OK;
    });
}

void srup_image_write_options_init(srup_image_write_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->file_type = SRUP_FILE_TYPE_PNG;
    o->format = SRUP_FORMAT_RGB8;
    o->jpeg_quality = SRUP_JPEG_QUALITY_DEFAULT;
}

srup_status srup_image_write(const srup_image_write_options* oin) {
    return api_guard([&] {
        if (!size_ok(oin)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "options are null");
        srup_image_write_options d;
        srup_image_write_options_init(&d);
        const srup_image_write_options o = read_struct(oin, d);
        if (!o.path || !o.pixels || o.width < 1 || o.height < 1)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "path, pixels or size missing");
        if (o.format != SRUP_FORMAT_RGB8 && o.format != SRUP_FORMAT_BGRA8 && o.format != SRUP_FORMAT_GRAY8)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "format must be RGB8, BGRA8 or GRAY8");
        const int bytes_per_pixel = o.format == SRUP_FORMAT_BGRA8 ? 4 : o.format == SRUP_FORMAT_GRAY8 ? 1 : 3;
        if (o.stride < static_cast<size_t>(o.width) * bytes_per_pixel)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "stride too small");
        const bool overwrite = (o.flags & SRUP_WRITE_OVERWRITE) != 0;
        if (o.ai_use < SRUP_AI_USE_UNSAID || o.ai_use > SRUP_AI_USE_COMPOSITE) throw ApiError(SRUP_E_INVALID_ARGUMENT, "ai_use is out of range");
        const srup_image* const photo = o.ai_use_source ? o.ai_use_source : o.metadata_source;
        const std::string source_type = o.ai_use == SRUP_AI_USE_UNSAID ? std::string() : source_type_of(o.ai_use, !photo ? std::string() : photo->meta.xmp.empty() ? photo->meta.xmp_said : photo->meta.xmp);
        switch (o.file_type) {
            case SRUP_FILE_TYPE_PNG: {
                // the same writer as srup_png_write, byte for byte but for the source type
                srup_png_write_options p;
                srup_png_write_options_init(&p);
                p.path = o.path;
                p.width = o.width;
                p.height = o.height;
                p.format = o.format;
                p.pixels = o.pixels;
                p.stride = o.stride;
                p.record = o.record;
                p.flags = o.flags;
                p.metadata_source = o.metadata_source;
                write_png_file(p, p.record, source_type);
                return SRUP_OK;
            }
            case SRUP_FILE_TYPE_JPEG:
            case SRUP_FILE_TYPE_WEBP: {
                const int quality = o.jpeg_quality == 0 ? SRUP_JPEG_QUALITY_DEFAULT : o.jpeg_quality;
                if (o.file_type == SRUP_FILE_TYPE_JPEG && (quality < 1 || quality > 100))
                    throw ApiError(SRUP_E_INVALID_ARGUMENT, "JPEG quality must be 1..100");
                const std::filesystem::path target(o.path);
                check_target_free(target, overwrite);  // before encoding, which can take seconds
                EncodePixels px;
                px.width = o.width, px.height = o.height, px.format = o.format;
                px.data = static_cast<const uint8_t*>(o.pixels);
                px.stride = o.stride;
                if (o.record) check_record_size(*o.record);
                ResultMetadata meta;
                if (o.metadata_source) meta = result_metadata(o.metadata_source->meta, o.width, o.height);
                add_source_type(meta, source_type);
                if (o.record) add_record_xmp(meta, *o.record, o.file_type == SRUP_FILE_TYPE_JPEG);
                else if (o.file_type == SRUP_FILE_TYPE_JPEG) fit_xmp(meta);
                const ResultMetadata* m = o.metadata_source || o.record || !source_type.empty() ? &meta : nullptr;
                const std::vector<uint8_t> bytes = o.file_type == SRUP_FILE_TYPE_JPEG ? encode_jpeg(px, quality, m)
                                                                                      : encode_webp_lossless(px, m);
                write_file_via_temp(target, overwrite, bytes);
                return SRUP_OK;
            }
        }
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "file type must be PNG, JPEG or WebP");
    });
}

srup_status srup_png_read_record(const wchar_t* path, srup_record_state* state, srup_record** out) {
    return api_guard([&] {
        if (!path || !state || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path, state or out is null");
        *state = SRUP_RECORD_NONE;
        *out = nullptr;
        FileHandle f = open_for_record(path);
        uint8_t head[8];
        if (!f.read(head, 8) || std::memcmp(head, kPngSignature, 8) != 0)
            throw ApiError(SRUP_E_UNSUPPORTED_FILE, utf8_from_wide(path) + " is not a PNG file");
        RecordText t;
        png_record_text(f, t);
        finish_record(t, state, out);
        return SRUP_OK;
    });
}

srup_status srup_image_read_record(const wchar_t* path, srup_record_state* state, srup_record** out) {
    return api_guard([&] {
        if (!path || !state || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path, state or out is null");
        *state = SRUP_RECORD_NONE;
        *out = nullptr;
        FileHandle f = open_for_record(path);
        uint8_t head[12] = {};
        DWORD got = 0;
        if (!ReadFile(f.h, head, sizeof head, &got, nullptr)) got = 0;
        RecordText t;
        if (got >= 8 && std::memcmp(head, kPngSignature, 8) == 0) {
            f.skip(8 - static_cast<int64_t>(got));
            png_record_text(f, t);
        } else if (got >= 3 && head[0] == 0xFF && head[1] == 0xD8 && head[2] == 0xFF) {
            f.skip(2 - static_cast<int64_t>(got));
            jpeg_record_text(f, t);
        } else if (got == 12 && std::memcmp(head, "RIFF", 4) == 0 && std::memcmp(head + 8, "WEBP", 4) == 0) {
            webp_record_text(f, t);
        } else {
            throw ApiError(SRUP_E_UNSUPPORTED_FILE, utf8_from_wide(path) + " is not a PNG, JPEG or WebP file");
        }
        finish_record(t, state, out);
        return SRUP_OK;
    });
}

}  // extern "C"
