#include "record_xmp.h"

#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace srup {

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
bool is_name_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
           c == '.' || static_cast<unsigned char>(c) >= 0x80;
}

// More prefixes bound to the record's namespace, or more of its properties and Descriptions to remove, than any writer
// makes: each costs a pass over the packet, so a packet made of thousands of them took minutes. Such a packet is read
// as damaged, and dropped when a source's metadata is copied.
constexpr size_t kMaxRecordPrefixes = 16;
constexpr size_t kMaxPrefixLength = 100;  // a long one is searched for at every place of a packet of up to 32 MB
constexpr int kMaxRecordEdits = 64;

constexpr const char* kNoteNamespace = "http://ns.adobe.com/xmp/note/";

// The prefixes bound to a namespace (the record's) anywhere in the packet (xmlns:p="uri" or xmlns:p='uri'); *too_many
// set (and the list cut short) when there are more than kMaxRecordPrefixes, or one is too long.
std::vector<std::string> prefixes_of(const std::string& x, bool* too_many, std::string_view ns = kRecordXmpNamespace) {
    *too_many = false;
    std::vector<std::string> out;
    for (size_t p = 0; (p = x.find("xmlns:", p)) != std::string::npos; p += 6) {
        size_t q = p + 6;
        const size_t name_start = q;
        while (q < x.size() && is_name_char(x[q])) ++q;
        if (q == name_start) continue;
        const std::string name = x.substr(name_start, q - name_start);
        while (q < x.size() && is_space(x[q])) ++q;
        if (q >= x.size() || x[q] != '=') continue;
        ++q;
        while (q < x.size() && is_space(x[q])) ++q;
        if (q >= x.size() || (x[q] != '"' && x[q] != '\'')) continue;
        const size_t end = x.find(x[q], q + 1);
        if (end == std::string::npos) continue;
        if (std::string_view(x).substr(q + 1, end - q - 1) == ns) {
            if (name.size() > kMaxPrefixLength) return *too_many = true, out;
            bool seen = false;
            for (const auto& o : out) seen = seen || o == name;
            if (!seen) {
                if (out.size() == kMaxRecordPrefixes) return *too_many = true, out;
                out.push_back(name);
            }
        }
    }
    return out;
}

std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + s.size() / 8);
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '\r': out += "&#13;"; break;  // a literal CR would be read back as LF
            default: out += c;
        }
    }
    return out;
}

void put_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) out += static_cast<char>(c);
    else if (c < 0x800) out += static_cast<char>(0xC0 | (c >> 6)), out += static_cast<char>(0x80 | (c & 0x3F));
    else if (c < 0x10000)
        out += static_cast<char>(0xE0 | (c >> 12)), out += static_cast<char>(0x80 | ((c >> 6) & 0x3F)),
            out += static_cast<char>(0x80 | (c & 0x3F));
    else
        out += static_cast<char>(0xF0 | (c >> 18)), out += static_cast<char>(0x80 | ((c >> 12) & 0x3F)),
            out += static_cast<char>(0x80 | ((c >> 6) & 0x3F)), out += static_cast<char>(0x80 | (c & 0x3F));
}

// XML character data to text: the five entities, character references and CDATA sections. False on anything else
// that is not text (a nested element, an unknown entity, a bad reference).
bool unescape(std::string_view s, std::string* out, std::string* why) {
    out->clear();
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '<') {
            if (s.substr(i, 9) == "<![CDATA[") {
                const size_t end = s.find("]]>", i + 9);
                if (end == std::string_view::npos) return *why = "unclosed CDATA section", false;
                out->append(s.substr(i + 9, end - i - 9));
                i = end + 3;
                continue;
            }
            return *why = "the record is not plain text", false;
        }
        if (c != '&') {
            *out += c;
            ++i;
            continue;
        }
        const size_t semi = s.find(';', i);
        if (semi == std::string_view::npos || semi - i > 12) return *why = "bad character reference", false;
        const std::string_view ent = s.substr(i + 1, semi - i - 1);
        if (ent == "amp") *out += '&';
        else if (ent == "lt") *out += '<';
        else if (ent == "gt") *out += '>';
        else if (ent == "quot") *out += '"';
        else if (ent == "apos") *out += '\'';
        else if (ent.size() > 1 && ent[0] == '#') {
            uint32_t v = 0;
            const bool hex = ent[1] == 'x' || ent[1] == 'X';
            const size_t from = hex ? 2 : 1;
            if (from >= ent.size()) return *why = "bad character reference", false;
            for (size_t k = from; k < ent.size(); ++k) {
                const char d = ent[k];
                uint32_t digit;
                if (d >= '0' && d <= '9') digit = uint32_t(d - '0');
                else if (hex && d >= 'a' && d <= 'f') digit = uint32_t(d - 'a' + 10);
                else if (hex && d >= 'A' && d <= 'F') digit = uint32_t(d - 'A' + 10);
                else return *why = "bad character reference", false;
                v = v * (hex ? 16 : 10) + digit;
                if (v > 0x10FFFF) return *why = "bad character reference", false;
            }
            if (v == 0 || (v >= 0xD800 && v <= 0xDFFF)) return *why = "bad character reference", false;
            put_utf8(*out, v);
        } else {
            return *why = "unknown entity &" + std::string(ent) + ";", false;
        }
        i = semi + 1;
    }
    return true;
}

// One property, as an element <p:name>text</p:name> (or <p:name/>) or as an attribute p:name="text".
struct Found {
    bool found = false;
    size_t begin = 0, end = 0;  // the whole element or attribute, for removal
    bool closed = true;         // an element without its end tag
    std::string_view raw;       // the escaped text
};

Found find_property(const std::string& x, const std::string& prefix, const char* name, size_t from = 0) {
    Found f;
    const std::string qn = prefix + ":" + name;
    for (size_t p = from; (p = x.find(qn, p)) != std::string::npos; p += qn.size()) {
        const size_t after = p + qn.size();
        const char a = after < x.size() ? x[after] : '\0';
        if (p > 0 && x[p - 1] == '<') {  // an element
            if (!is_space(a) && a != '>' && a != '/') continue;
            const size_t gt = x.find('>', after);
            if (gt == std::string::npos) return f.found = true, f.closed = false, f.begin = p - 1, f.end = x.size(), f;
            f.found = true;
            f.begin = p - 1;
            if (x[gt - 1] == '/') {  // empty element
                f.end = gt + 1;
                f.raw = {};
                return f;
            }
            const std::string close = "</" + qn;
            size_t c = x.find(close, gt + 1);
            while (c != std::string::npos) {
                size_t q = c + close.size();
                while (q < x.size() && is_space(x[q])) ++q;
                if (q < x.size() && x[q] == '>') {
                    f.raw = std::string_view(x).substr(gt + 1, c - gt - 1);
                    f.end = q + 1;
                    return f;
                }
                c = x.find(close, c + 1);
            }
            f.closed = false;
            f.end = x.size();
            return f;
        }
        if (p > 0 && is_space(x[p - 1])) {  // an attribute
            size_t q = after;
            while (q < x.size() && is_space(x[q])) ++q;
            if (q >= x.size() || x[q] != '=') continue;
            ++q;
            while (q < x.size() && is_space(x[q])) ++q;
            if (q >= x.size() || (x[q] != '"' && x[q] != '\'')) continue;
            const size_t e = x.find(x[q], q + 1);
            f.found = true;
            f.begin = p;
            while (f.begin > 0 && is_space(x[f.begin - 1])) --f.begin;
            if (e == std::string::npos) return f.closed = false, f.end = x.size(), f;
            f.raw = std::string_view(x).substr(q + 1, e - q - 1);
            f.end = e + 1;
            return f;
        }
    }
    return f;
}

// Removes [begin, end) and the white space before it back to the previous '>' (an element on a line of its own).
void erase_with_indent(std::string& x, size_t begin, size_t end) {
    size_t b = begin;
    while (b > 0 && is_space(x[b - 1])) --b;
    if (b == 0 || x[b - 1] != '>') b = begin;
    x.erase(b, end - b);
}

// The prefix of the last closing RDF tag ("rdf" for </rdf:RDF>), and its position; npos when there is none.
size_t closing_rdf(const std::string& x, std::string* prefix) {
    for (size_t p = x.rfind(":RDF>"); p != std::string::npos && p > 0; p = x.rfind(":RDF>", p - 1)) {
        size_t s = p;
        while (s > 0 && is_name_char(x[s - 1])) --s;
        if (s >= 2 && s < p && x[s - 1] == '/' && x[s - 2] == '<') {
            *prefix = x.substr(s, p - s);
            return s - 2;
        }
        if (p == 0) break;
    }
    return std::string::npos;
}

// The record's Description, starting with a line break and ending at its closing tag: inserted right after a '>', it
// is removed again by erase_with_indent with nothing of the packet around it changed. `extension`: the name of the
// packet that has the record instead.
std::string description(const std::string& rdf, const std::string& json, const std::string& software, const char* indent,
                        const std::string& extension = {}) {
    const std::string in = std::string("\n") + indent;
    std::string d = in + "<" + rdf + ":Description " + rdf + ":about=\"\" xmlns:srup=\"" + kRecordXmpNamespace + "\"";
    if (!extension.empty()) d += std::string(" xmlns:xmpNote=\"") + kNoteNamespace + "\"";
    d += ">";
    if (extension.empty()) d += in + " <srup:Record>" + escape(json) + "</srup:Record>";
    else d += in + " <xmpNote:HasExtendedXMP>" + escape(extension) + "</xmpNote:HasExtendedXMP>";
    if (!software.empty() || !extension.empty()) d += in + " <srup:Software>" + escape(software) + "</srup:Software>";
    d += in + "</" + rdf + ":Description>";
    return d;
}

// Removes these properties of a namespace; false when there are too many of them.
bool remove_properties(std::string& x, const std::vector<std::string>& prefixes, std::initializer_list<const char*> names, int& edits) {
    for (const auto& p : prefixes)
        for (const char* name : names)
            for (Found f = find_property(x, p, name); f.found; f = find_property(x, p, name, f.begin)) {
                if (++edits > kMaxRecordEdits) return false;
                if (x[f.begin] == '<') erase_with_indent(x, f.begin, f.end);
                else x.erase(f.begin, f.end - f.begin);
            }
    return true;
}

// Whether the record is in an extension: its Software is here without it.
bool record_elsewhere(const std::string& x, const std::vector<std::string>& prefixes) {
    bool software = false;
    for (const auto& p : prefixes) {
        if (find_property(x, p, "Record").found) return false;
        software = software || find_property(x, p, "Software").found;
    }
    return software;
}

std::string software_of(const std::string& x, const std::vector<std::string>& prefixes) {
    std::string software, ignored;
    for (const auto& p : prefixes) {
        const Found s = find_property(x, p, "Software");
        if (s.found && s.closed && unescape(s.raw, &software, &ignored)) return software;
    }
    return {};
}

// The packet with a Description added before its closing RDF tag; "" when it has none.
std::string with_description(const std::string& source_xmp, const std::string& json, const std::string& software, const std::string& extension) {
    std::string rdf;
    const size_t at = closing_rdf(source_xmp, &rdf);
    if (at == std::string::npos) return {};
    // after the last '>' before the closing tag, so that the white space in front of the tag stays where it is
    size_t b = at;
    while (b > 0 && is_space(source_xmp[b - 1])) --b;
    if (b == 0 || source_xmp[b - 1] != '>') b = at;
    std::string x = source_xmp;
    x.insert(b, description(rdf, json, software, "  ", extension));
    return x;
}

std::string minimal_packet(const std::string& description_text, bool wrapped) {
    std::string x = wrapped ? "<?xpacket begin=\"\xEF\xBB\xBF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n" : "";
    x += "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n";
    x += " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">";
    x += description_text;
    x += "\n </rdf:RDF>\n";
    x += "</x:xmpmeta>";
    if (wrapped) x += "\n<?xpacket end=\"w\"?>";
    return x;
}

}  // namespace

std::string xmp_without_record(const std::string& xmp) {
    bool too_many = false;
    const std::vector<std::string> prefixes = prefixes_of(xmp, &too_many);
    if (too_many) return {};
    if (prefixes.empty()) return xmp;
    std::string x = xmp;
    int edits = 0;
    if (record_elsewhere(x, prefixes)) {
        const std::vector<std::string> notes = prefixes_of(x, &too_many, kNoteNamespace);
        if (too_many || !remove_properties(x, notes, {"HasExtendedXMP"}, edits)) return {};
    }
    if (!remove_properties(x, prefixes, {"Record", "Software"}, edits)) return {};
    // A Description that declares the namespace and holds nothing else now goes too.
    const std::string ns = std::string("\"") + kRecordXmpNamespace + "\"";
    for (size_t p = 0; (p = x.find(":Description", p)) != std::string::npos;) {
        size_t s = p;
        while (s > 0 && is_name_char(x[s - 1])) --s;
        if (s == 0 || x[s - 1] != '<') {
            p += 12;
            continue;
        }
        const std::string rdf = x.substr(s, p - s);
        const size_t gt = x.find('>', p);
        if (gt == std::string::npos) break;
        const std::string tag = x.substr(s - 1, gt - s + 2);
        bool only_ours = tag.find(ns) != std::string::npos || tag.find(std::string("'") + kRecordXmpNamespace + "'") != std::string::npos;
        if (only_ours && ++edits > kMaxRecordEdits) return {};
        // its attributes: only xmlns:..., rdf:about and about
        for (size_t a = s + rdf.size() + 12; only_ours && a < gt;) {
            while (a < gt && is_space(x[a])) ++a;
            if (a >= gt || x[a] == '/') break;
            size_t n = a;
            while (n < gt && x[n] != '=' && !is_space(x[n])) ++n;
            const std::string attr = x.substr(a, n - a);
            if (attr.rfind("xmlns:", 0) != 0 && attr != rdf + ":about" && attr != "about") only_ours = false;
            size_t qs = x.find_first_of("\"'", n);
            if (qs == std::string::npos || qs > gt) break;
            const size_t qe = x.find(x[qs], qs + 1);
            if (qe == std::string::npos) break;
            a = qe + 1;
        }
        size_t end = std::string::npos;
        if (only_ours) {
            if (x[gt - 1] == '/') end = gt + 1;
            else {
                const std::string close = "</" + rdf + ":Description>";
                const size_t c = x.find(close, gt + 1);
                if (c != std::string::npos) {
                    bool blank = true;
                    for (size_t i = gt + 1; i < c && blank; ++i) blank = is_space(x[i]);
                    if (blank) end = c + close.size();
                }
            }
        }
        if (end != std::string::npos) {
            erase_with_indent(x, s - 1, end);
            p = s > 1 ? s - 1 : 0;
        } else {
            p = gt;
        }
    }
    if (x.find(":Description") == std::string::npos) return {};
    return x;
}

std::string xmp_without_extension(const std::string& xmp) {
    bool too_many = false;
    int edits = 0;
    std::string x = xmp;
    const std::vector<std::string> notes = prefixes_of(x, &too_many, kNoteNamespace);
    if (too_many || !remove_properties(x, notes, {"HasExtendedXMP"}, edits)) return {};
    return x;
}

std::string xmp_minimal_record(const std::string& json, const std::string& software) {
    return minimal_packet(description("rdf", json, software, "  "), true);
}

std::string xmp_packet_of(const std::string& description) { return minimal_packet(description, true); }

std::string xmp_with_record(const std::string& source_xmp, const std::string& json, const std::string& software, const std::string& least) {
    std::string x = with_description(source_xmp, json, software, {});
    if (x.empty()) x = with_description(least, json, software, {});
    return x.empty() ? xmp_minimal_record(json, software) : x;
}

std::string xmp_extension_record(const std::string& json) { return minimal_packet(description("rdf", json, {}, "  "), false); }

std::string xmp_with_extension(const std::string& source_xmp, const std::string& software, const std::string& name, const std::string& least) {
    std::string x = with_description(xmp_without_extension(source_xmp), {}, software, name);
    if (x.empty()) x = with_description(least, {}, software, name);
    return x.empty() ? minimal_packet(description("rdf", {}, software, "  ", name), true) : x;
}

std::string xmp_extension_of(const std::string& xmp, bool* ours, std::string* software) {
    bool too_many = false;
    const std::vector<std::string> prefixes = prefixes_of(xmp, &too_many);
    *ours = !too_many && !prefixes.empty() && record_elsewhere(xmp, prefixes);
    const std::vector<std::string> notes = prefixes_of(xmp, &too_many, kNoteNamespace);
    for (const auto& p : notes) {
        const Found f = find_property(xmp, p, "HasExtendedXMP");
        std::string name, why;
        if (!f.found || !f.closed || !unescape(f.raw, &name, &why) || name.size() != 32) continue;
        if (*ours) *software = software_of(xmp, prefixes);
        return name;
    }
    return {};
}

std::string xmp_without_padding(const std::string& xmp) {
    const size_t end = xmp.rfind("<?xpacket end=");
    if (end == std::string::npos) return xmp;
    size_t b = end;
    while (b > 0 && is_space(xmp[b - 1])) --b;
    if (end - b < 2) return xmp;
    return xmp.substr(0, b) + "\n" + xmp.substr(end);
}

bool xml_can_carry(const std::string& s) {
    for (unsigned char c : s)
        if (c < 0x20 && c != '\t' && c != '\n' && c != '\r') return false;
    return true;
}

XmpRecord xmp_find_record(const std::string& xmp, std::string* json, std::string* software, std::string* why) {
    json->clear();
    software->clear();
    bool too_many = false;
    const std::vector<std::string> prefixes = prefixes_of(xmp, &too_many);
    if (too_many) return *why = "the record's namespace is bound to too many prefixes", XmpRecord::Damaged;
    for (const auto& p : prefixes) {
        const Found r = find_property(xmp, p, "Record");
        if (!r.found) continue;
        if (!r.closed) return *why = "srup:Record is not closed", XmpRecord::Damaged;
        if (!unescape(r.raw, json, why)) return XmpRecord::Damaged;
        *software = software_of(xmp, prefixes);
        return XmpRecord::Found;
    }
    return XmpRecord::None;
}

}  // namespace srup
