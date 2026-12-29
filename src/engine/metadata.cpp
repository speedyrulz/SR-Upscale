#include "metadata.h"

#include "ai_mark.h"
#include "record_xmp.h"

#include <algorithm>
#include <cstring>
#include <string_view>

namespace srup {

namespace {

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

uint32_t rd_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
uint32_t rd_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

bool starts_with(const uint8_t* p, size_t n, std::string_view s) {
    return n >= s.size() && std::memcmp(p, s.data(), s.size()) == 0;
}

bool valid_utf8(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n;) {
        const uint8_t c = p[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!len || i + len > n) return false;
        for (int k = 1; k < len; ++k)
            if ((p[i + k] & 0xC0) != 0x80) return false;
        i += len;
    }
    return true;
}

// ---- EXIF (TIFF layout) ----

struct Region {
    size_t begin, end;
};

class Exif {
public:
    Exif(std::vector<uint8_t>& b, bool converted) : b_(b), converted_(converted) {}

    // Orientation 1, pixel dimensions of the result, thumbnail IFD unlinked and its data removed. False: the
    // block cannot be read and is to be dropped.
    bool clean(int width, int height) {
        if (b_.size() < 8) return false;
        if (b_[0] == 'I' && b_[1] == 'I' && b_[2] == 42 && b_[3] == 0)
            le_ = true;
        else if (b_[0] == 'M' && b_[1] == 'M' && b_[2] == 0 && b_[3] == 42)
            le_ = false;
        else
            return false;
        keep_.push_back({0, 8});
        const size_t ifd0 = u32(4);
        size_t next_at = 0;
        if (!walk(ifd0, keep_, &next_at)) return false;
        for (const Entry& e : entries_of(ifd0)) {
            if (e.tag == 0x0112 && e.type == 3 && e.count == 1) w16(e.at + 8, 1);
            if (e.tag == 0x0112 && e.type == 4 && e.count == 1) w32(e.at + 8, 1);
            if (e.tag == 0x0100 || e.tag == 0x0101) set_size(e, e.tag == 0x0100 ? width : height);  // some phones write them
            if ((e.tag == 0x8769 || e.tag == 0x8825) && e.count == 1) sub_ifd(u32(e.at + 8), width, height, 0);
        }
        const size_t ifd1 = u32(next_at);
        if (ifd1 == 0) return true;
        w32(next_at, 0);  // IFD0 is the last IFD now
        std::vector<Region> thumb;
        if (!walk(ifd1, thumb, nullptr)) return true;  // unreadable: unlinked, left as it is
        size_t t_off = 0, t_len = 0;
        for (const Entry& e : entries_of(ifd1)) {
            if (e.tag == 0x0201 && e.count == 1) t_off = value(e);
            if (e.tag == 0x0202 && e.count == 1) t_len = value(e);
        }
        if (t_len && t_off <= b_.size() && t_len <= b_.size() - t_off) thumb.push_back({t_off, t_off + t_len});
        if (!sub_ok_) return true;  // not every block is known: remove nothing
        for (const Region& r : thumb)
            for (const Region& k : keep_)
                if (r.begin < k.end && k.begin < r.end) return true;  // overlaps kept data: remove nothing
        size_t first = b_.size(), kept_end = 0;
        for (const Region& r : thumb) first = std::min(first, r.begin);
        for (const Region& k : keep_) kept_end = std::max(kept_end, k.end);
        for (const Region& r : thumb) std::fill(b_.begin() + r.begin, b_.begin() + r.end, uint8_t{0});
        if (kept_end <= first) b_.resize(std::max(first, kept_end));
        return true;
    }

private:
    struct Entry {
        uint16_t tag, type;
        uint32_t count;
        size_t at;  // offset of the 12-byte entry
    };
    std::vector<uint8_t>& b_;
    bool converted_;
    bool le_ = true;
    bool sub_ok_ = true;
    int sub_ifds_ = 0;
    std::vector<Region> keep_;

    bool in(size_t off, size_t n) const { return off <= b_.size() && n <= b_.size() - off; }
    uint16_t u16(size_t o) const {
        return le_ ? uint16_t(b_[o] | (b_[o + 1] << 8)) : uint16_t((b_[o] << 8) | b_[o + 1]);
    }
    uint32_t u32(size_t o) const {
        return le_ ? rd_le32(&b_[o]) : rd_be32(&b_[o]);
    }
    void w16(size_t o, uint16_t v) {
        b_[o + (le_ ? 0 : 1)] = uint8_t(v & 0xFF);
        b_[o + (le_ ? 1 : 0)] = uint8_t(v >> 8);
    }
    void w32(size_t o, uint32_t v) {
        for (int k = 0; k < 4; ++k) b_[o + (le_ ? k : 3 - k)] = uint8_t(v >> (8 * k));
    }
    static size_t type_size(uint16_t t) {
        static const size_t s[] = {0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4};
        return t < sizeof s / sizeof s[0] ? s[t] : 0;
    }
    size_t value(const Entry& e) const {
        return e.type == 3 ? u16(e.at + 8) : e.type == 4 ? u32(e.at + 8) : 0;
    }
    std::vector<Entry> entries_of(size_t ifd) const {
        std::vector<Entry> v;
        const size_t n = u16(ifd);
        for (size_t i = 0; i < n; ++i) {
            const size_t at = ifd + 2 + 12 * i;
            v.push_back({u16(at), u16(at + 2), u32(at + 4), at});
        }
        return v;
    }
    // the IFD's table and its out-of-line values, checked to lie inside the block
    bool walk(size_t ifd, std::vector<Region>& regions, size_t* next_at) {
        if (ifd < 8 || !in(ifd, 2)) return false;
        const size_t n = u16(ifd);
        if (!in(ifd, 2 + 12 * n + 4)) return false;
        regions.push_back({ifd, ifd + 2 + 12 * n + 4});
        for (const Entry& e : entries_of(ifd)) {
            const size_t ts = type_size(e.type);
            if (!ts) continue;  // unknown type: its value cannot be located
            if (e.count > b_.size() / ts) return false;
            const size_t size = ts * e.count;
            if (size <= 4) continue;
            const size_t off = u32(e.at + 8);
            if (!in(off, size)) return false;
            regions.push_back({off, off + size});
        }
        if (next_at) *next_at = ifd + 2 + 12 * n;
        return true;
    }
    void set_size(const Entry& e, int size) {
        const uint32_t v = static_cast<uint32_t>(size);
        if (e.count != 1) return;
        if (e.type == 4) w32(e.at + 8, v);
        if (e.type == 3 && v <= 0xFFFF) w16(e.at + 8, static_cast<uint16_t>(v));
    }
    void sub_ifd(size_t ifd, int width, int height, int depth) {
        // a file has three (EXIF, GPS, interoperability); a crafted one can have thousands of entries that lead back here
        if (depth > 2 || ++sub_ifds_ > 8 || !walk(ifd, keep_, nullptr)) {
            sub_ok_ = false;
            return;
        }
        for (const Entry& e : entries_of(ifd)) {
            if (e.count != 1) continue;
            if (e.tag == 0xA002 || e.tag == 0xA003) set_size(e, e.tag == 0xA002 ? width : height);  // PixelXDimension, PixelYDimension
            if (converted_ && e.tag == 0xA001 && e.type == 3) w16(e.at + 8, 1);  // ColorSpace: sRGB
            if (e.tag == 0xA005) sub_ifd(u32(e.at + 8), width, height, depth + 1);  // interoperability IFD
        }
    }
};

// ---- XMP ----

// name="v", name='v' and <name>v</name> set to value. One pass that copies the packet with the values replaced: a
// packet made of many matches (an XMP can be megabytes) is linear, not quadratic, in its size.
void xmp_set(std::string& x, const std::string& name, const std::string& value) {
    std::string out;
    size_t copied = 0;  // x[0, copied) is in out
    bool no_gt = false, no_close = false;  // no '>' (no end tag) after an earlier match: none after a later one either
    const std::string close_tag = "</" + name + ">";
    for (size_t p = 0; (p = x.find(name, p)) != std::string::npos; p += name.size()) {
        if (p < copied) continue;  // inside a value already replaced
        const char after = p + name.size() < x.size() ? x[p + name.size()] : '\0';
        if (p > 0 && x[p - 1] == '<') {  // element
            if (after != '>' && after != ' ' && after != '\t' && after != '\r' && after != '\n') continue;
            if (no_gt || no_close) continue;
            const size_t gt = x.find('>', p);
            if (gt == std::string::npos) {
                no_gt = true;
                continue;
            }
            if (x[gt - 1] == '/') continue;  // empty element
            const size_t close = x.find(close_tag, gt);
            if (close == std::string::npos) {
                no_close = true;
                continue;
            }
            out.append(x, copied, gt + 1 - copied);
            out += value;
            copied = close;
            continue;
        }
        size_t q = p + name.size();
        while (q < x.size() && (x[q] == ' ' || x[q] == '\t' || x[q] == '\r' || x[q] == '\n')) ++q;
        if (q >= x.size() || x[q] != '=') continue;
        ++q;
        while (q < x.size() && (x[q] == ' ' || x[q] == '\t' || x[q] == '\r' || x[q] == '\n')) ++q;
        if (q >= x.size() || (x[q] != '"' && x[q] != '\'')) continue;
        const size_t end = x.find(x[q], q + 1);
        if (end == std::string::npos) continue;
        out.append(x, copied, q + 1 - copied);
        out += value;
        copied = end;
    }
    if (copied == 0) return;  // nothing set
    out.append(x, copied, std::string::npos);
    x = std::move(out);
}

// ---- containers ----

bool excluded_keyword(std::string_view k) {
    return k == "Software" || k == "SR-Upscale-Record" || k == "XML:com.adobe.xmp" ||
           k.substr(0, 16) == "Raw profile type";  // ImageMagick's copies of EXIF, XMP and ICC blocks
}

void from_png(const uint8_t* d, size_t n, SourceMetadata& m) {
    size_t p = 8;
    while (p + 12 <= n) {
        const size_t len = rd_be32(d + p);
        if (len > n - p - 12) break;
        const uint8_t* type = d + p + 4;
        const uint8_t* data = d + p + 8;
        if (!std::memcmp(type, "IEND", 4)) break;
        if (!std::memcmp(type, "eXIf", 4) && m.exif.empty()) m.exif.assign(data, data + len);
        const bool text = !std::memcmp(type, "tEXt", 4) || !std::memcmp(type, "zTXt", 4) || !std::memcmp(type, "iTXt", 4);
        if (text) {
            const uint8_t* nul = static_cast<const uint8_t*>(std::memchr(data, 0, std::min<size_t>(len, 80)));
            if (nul) {
                const std::string_view key(reinterpret_cast<const char*>(data), nul - data);
                if (key == "XML:com.adobe.xmp" && !std::memcmp(type, "iTXt", 4) && m.xmp.empty()) {
                    // keyword NUL, compression flag, method, language NUL, translated keyword NUL, text
                    const size_t k = nul - data;
                    if (k + 3 <= len && data[k + 1] == 0) {
                        const uint8_t* lang_end = static_cast<const uint8_t*>(std::memchr(data + k + 3, 0, len - k - 3));
                        const uint8_t* tr_end = lang_end ? static_cast<const uint8_t*>(
                                                               std::memchr(lang_end + 1, 0, data + len - lang_end - 1))
                                                         : nullptr;
                        if (tr_end) m.xmp.assign(reinterpret_cast<const char*>(tr_end + 1), data + len - tr_end - 1);
                    }
                } else if (!excluded_keyword(key)) {
                    SourceMetadata::Chunk c;
                    std::memcpy(c.type, type, 4);
                    c.data.assign(data, data + len);
                    m.text.push_back(std::move(c));
                }
            }
        }
        p += 12 + len;
    }
}

void from_jpeg(const uint8_t* d, size_t n, SourceMetadata& m) {
    size_t p = 2;
    while (p + 4 <= n) {
        if (d[p] != 0xFF) break;
        const uint8_t marker = d[p + 1];
        if (marker == 0xFF) {  // fill byte
            ++p;
            continue;
        }
        if (marker == 0xD9 || marker == 0xDA) break;  // end, or start of scan: no metadata after
        if ((marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) {
            p += 2;
            continue;
        }
        const size_t len = (size_t(d[p + 2]) << 8) | d[p + 3];
        if (len < 2 || len > n - p - 2) break;
        const uint8_t* s = d + p + 4;
        const size_t sn = len - 2;
        if (marker == 0xE1 && starts_with(s, sn, std::string_view("Exif\0\0", 6)) && m.exif.empty())
            m.exif.assign(s + 6, s + sn);
        const std::string_view xmp_ns("http://ns.adobe.com/xap/1.0/\0", 29);
        if (marker == 0xE1 && starts_with(s, sn, xmp_ns) && m.xmp.empty())
            m.xmp.assign(reinterpret_cast<const char*>(s) + xmp_ns.size(), sn - xmp_ns.size());
        if (marker == 0xFE && sn > 0) {  // comment: tEXt when it has no NUL and is ASCII or not UTF-8, else iTXt
            size_t end = sn;
            while (end > 0 && s[end - 1] == 0) --end;  // trailing NULs some writers add
            if (end > 0 && !std::memchr(s, 0, end)) {
                bool ascii = true;
                for (size_t i = 0; i < end; ++i) ascii = ascii && s[i] < 0x80;
                SourceMetadata::Chunk c;
                const std::string_view key("Comment");
                c.data.assign(key.begin(), key.end());
                c.data.push_back(0);
                if (!ascii && valid_utf8(s, end)) {
                    std::memcpy(c.type, "iTXt", 4);
                    c.data.insert(c.data.end(), {0, 0, 0, 0});
                } else {
                    std::memcpy(c.type, "tEXt", 4);
                }
                c.data.insert(c.data.end(), s, s + end);
                m.text.push_back(std::move(c));
            }
        }
        p += 2 + len;
    }
}

void from_webp(const uint8_t* d, size_t n, SourceMetadata& m) {
    size_t p = 12;
    while (p + 8 <= n) {
        const size_t len = rd_le32(d + p + 4);
        if (len > n - p - 8) break;
        const uint8_t* s = d + p + 8;
        if (!std::memcmp(d + p, "EXIF", 4) && m.exif.empty()) m.exif.assign(s, s + len);
        if (!std::memcmp(d + p, "XMP ", 4) && m.xmp.empty()) m.xmp.assign(reinterpret_cast<const char*>(s), len);
        p += 8 + len + (len & 1);
    }
}

}  // namespace

void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t size) {
    for (int k = 3; k >= 0; --k) out.push_back(static_cast<uint8_t>(size >> (8 * k)));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data, data + size);
    const uint32_t c = crc32(out.data() + start, out.size() - start);
    for (int k = 3; k >= 0; --k) out.push_back(static_cast<uint8_t>(c >> (8 * k)));
}

int exif_block_orientation(const std::vector<uint8_t>& b) {
    if (b.size() < 8) return 0;
    const bool le = b[0] == 'I' && b[1] == 'I' && b[2] == 42 && b[3] == 0;
    if (!le && !(b[0] == 'M' && b[1] == 'M' && b[2] == 0 && b[3] == 42)) return 0;
    auto u16 = [&](size_t o) { return le ? uint32_t(b[o] | (b[o + 1] << 8)) : uint32_t((b[o] << 8) | b[o + 1]); };
    const size_t ifd = le ? rd_le32(&b[4]) : rd_be32(&b[4]);
    if (ifd < 8 || ifd > b.size() - 2) return 0;
    const size_t n = u16(ifd);
    if (n > (b.size() - ifd - 2) / 12) return 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t at = ifd + 2 + 12 * i;
        if (u16(at) == 0x0112 && (u16(at + 2) == 3 || u16(at + 2) == 4)) {  // SHORT, or LONG as WIC takes it too
            const uint32_t v = u16(at + 2) == 3 ? u16(at + 8) : le ? rd_le32(&b[at + 8]) : rd_be32(&b[at + 8]);
            return v >= 1 && v <= 8 ? static_cast<int>(v) : 0;
        }
    }
    return 0;
}

SourceMetadata extract_metadata(const uint8_t* d, size_t n) {
    SourceMetadata m;
    if (n >= 8 && !std::memcmp(d, "\x89PNG\r\n\x1a\n", 8))
        from_png(d, n, m);
    else if (n >= 4 && d[0] == 0xFF && d[1] == 0xD8)
        from_jpeg(d, n, m);
    else if (n >= 12 && !std::memcmp(d, "RIFF", 4) && !std::memcmp(d + 8, "WEBP", 4))
        from_webp(d, n, m);
    else {  // TIFF, HEIC and AVIF have the packet as it is
        const std::string_view file(reinterpret_cast<const char*>(d), n);
        constexpr std::string_view kEnd = "</x:xmpmeta>";
        const size_t from = file.find("<x:xmpmeta"), to = from == file.npos ? from : file.find(kEnd, from);
        if (to != file.npos) m.xmp_said = file.substr(from, to + kEnd.size() - from);
    }
    if (m.exif.size() >= 6 && !std::memcmp(m.exif.data(), "Exif\0\0", 6))  // some writers keep the JPEG prefix
        m.exif.erase(m.exif.begin(), m.exif.begin() + 6);
    if (!valid_utf8(reinterpret_cast<const uint8_t*>(m.xmp.data()), m.xmp.size())) m.xmp_said = std::move(m.xmp), m.xmp.clear();
    return m;
}

ResultMetadata result_metadata(const SourceMetadata& src, int width, int height) {
    ResultMetadata r;
    if (!src.exif.empty()) {
        r.exif = src.exif;
        if (!Exif(r.exif, src.converted).clean(width, height)) r.exif.clear();
    }
    if (!src.xmp.empty()) {
        r.xmp = xmp_without_extension(xmp_without_record(src.xmp));  // a record from an earlier upscale does not describe this result
    }
    if (!r.xmp.empty()) {
        xmp_set(r.xmp, "tiff:Orientation", "1");
        xmp_set(r.xmp, "exif:PixelXDimension", std::to_string(width));
        xmp_set(r.xmp, "exif:PixelYDimension", std::to_string(height));
        xmp_set(r.xmp, "tiff:ImageWidth", std::to_string(width));
        xmp_set(r.xmp, "tiff:ImageLength", std::to_string(height));
        if (src.converted) xmp_set(r.xmp, "exif:ColorSpace", "1");
    }
    return r;
}

void add_source_type(ResultMetadata& r, const std::string& source_type) {
    if (source_type.empty()) return;
    r.xmp_least = xmp_of_source_type(source_type);
    r.xmp = xmp_with_source_type(r.xmp, source_type);
}

std::vector<uint8_t> metadata_chunks(const SourceMetadata& src, int width, int height, const std::string& source_type) {
    std::vector<uint8_t> out;
    ResultMetadata r = result_metadata(src, width, height);
    add_source_type(r, source_type);
    if (!r.exif.empty()) append_png_chunk(out, "eXIf", r.exif.data(), r.exif.size());
    if (!r.xmp.empty()) {
        std::string itxt("XML:com.adobe.xmp");
        itxt.append(4, '\0');  // keyword NUL, uncompressed, method 0, empty language NUL
        itxt += '\0';          // empty translated keyword NUL
        itxt += r.xmp;
        append_png_chunk(out, "iTXt", reinterpret_cast<const uint8_t*>(itxt.data()), itxt.size());
    }
    for (const auto& c : src.text) append_png_chunk(out, c.type, c.data.data(), c.data.size());
    return out;
}

}  // namespace srup
