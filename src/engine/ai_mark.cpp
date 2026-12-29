#include "ai_mark.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "record_xmp.h"

namespace srup {

namespace {

using View = std::string_view;
constexpr View kRdf = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
constexpr View kPrefix = "Iptc4xmpExt", kProperty = "DigitalSourceType";
// No writer comes near these; they keep a made-up packet from taking long.
constexpr size_t kMostBindings = 512, kMostDepth = 512;

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

struct Attribute {
    View name, value;
    size_t begin = 0, end = 0;  // with the white space before it
    size_t value_at = 0;
};
struct Tag {
    View name;
    size_t begin = 0, end = 0;
    bool closing = false, empty = false;
    bool after_text = false;  // something but white space lies between it and the tag before
    std::vector<Attribute> attributes;
};

// What is wrong by these makes other programs refuse the whole packet.
// Characters that XML has. (The packet is UTF-8, looked at before.)
bool good_characters(View s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (static_cast<unsigned char>(s[i]) < 0x20 && !is_space(s[i])) return false;
        if (s[i] == '\xEF' && (s.substr(i, 3) == "\xEF\xBF\xBE" || s.substr(i, 3) == "\xEF\xBF\xBF")) return false;
    }
    return true;
}
// And every '&' the start of a reference.
bool good_text(View s) {
    if (!good_characters(s)) return false;
    for (size_t i = 0; (i = s.find('&', i)) != View::npos; ++i) {
        const size_t e = s.substr(i, 14).find(';');
        if (e == View::npos) return false;
        const View r = s.substr(i + 1, e - 1);
        if (r == "amp" || r == "lt" || r == "gt" || r == "quot" || r == "apos") continue;
        const bool hex = r.starts_with("#x");
        if (!r.starts_with("#")) return false;
        const View digits = r.substr(hex ? 2 : 1);
        uint32_t c = 0;
        const auto read = std::from_chars(digits.data(), digits.data() + digits.size(), c, hex ? 16 : 10);
        if (digits.empty() || read.ec != std::errc() || read.ptr != digits.data() + digits.size()) return false;
        if (!(c == 9 || c == 10 || c == 13 || (c >= 0x20 && c < 0xD800) || (c >= 0xE000 && c < 0xFFFE) || (c >= 0x10000 && c < 0x110000))) return false;
    }
    return true;
}
// A name with one prefix at most. (Of characters beyond ASCII all are taken.)
bool good_name(View name) {
    size_t colons = 0;
    bool first = true;
    for (const char c : name) {
        const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || static_cast<unsigned char>(c) >= 0x80;
        if (c == ':') {
            if (first || ++colons > 1) return false;
            first = true;
            continue;
        }
        if (!letter && (first || !((c >= '0' && c <= '9') || c == '-' || c == '.'))) return false;
        first = false;
    }
    return !first;
}

// The tags of a packet one after another; comments, CDATA sections and instructions are passed over.
class Tags {
public:
    explicit Tags(View x) : x_(x) {}
    bool damaged() const { return damaged_; }
    bool after_text() const { return text_; }  // at the end, when next() has said no

    bool next(Tag& t) {
        text_ = false;
        if (at_ == 0 && x_.starts_with("\xEF\xBB\xBF")) at_ = 3;
        for (;;) {
            const size_t p = std::min(x_.find('<', at_), x_.size());
            const View text = x_.substr(at_, p - at_);
            if (!good_text(text) || text.find("]]>") != View::npos) return fail();
            text_ = text_ || !std::all_of(text.begin(), text.end(), is_space);
            if (p == x_.size()) return false;
            const View rest = x_.substr(p);
            if (rest.starts_with("<!--")) {
                if (!skip("--", p + 4) || !x_.substr(at_).starts_with(">")) return fail();
                ++at_;
            } else if (rest.starts_with("<![CDATA[")) {
                if (!skip("]]>", p + 9)) return false;
                text_ = true;
            } else if (rest.starts_with("<?")) {
                const View name = rest.substr(2, name_end(p + 2) - p - 2);
                if (!skip("?>", p + 2)) return false;
                const View target = name.substr(0, name.find('?'));
                if (!good_name(target) || target.find(':') != View::npos) return fail();
                const bool declaration = target.size() == 3 && (target[0] | 32) == 'x' && (target[1] | 32) == 'm' && (target[2] | 32) == 'l';
                if (declaration && !(p == (x_.starts_with("\xEF\xBB\xBF") ? 3 : 0) && rest.starts_with("<?xml version=\"1.0\""))) return fail();  // only at the start
                const View behind = rest.substr(2 + target.size());
                if (!is_space(behind[0]) && !behind.starts_with("?>")) return fail();
            } else if (rest.starts_with("<!")) {
                return fail();  // a DOCTYPE: XMP has none
            } else {
                return tag(p, t) && (t.after_text = text_, true);
            }
        }
    }

private:
    View x_;
    size_t at_ = 0;
    bool damaged_ = false, text_ = false;

    bool fail() { return damaged_ = true, false; }
    bool skip(View end, size_t from) {
        const size_t e = x_.find(end, from);
        if (e == View::npos || !good_characters(x_.substr(from, e - from))) return fail();
        at_ = e + end.size();
        return true;
    }
    size_t name_end(size_t p) const {
        while (p < x_.size() && !is_space(x_[p]) && x_[p] != '=' && x_[p] != '/' && x_[p] != '>' && x_[p] != '<' && x_[p] != '"' && x_[p] != '\'') ++p;
        return p;
    }
    size_t blank_end(size_t p) const {
        while (p < x_.size() && is_space(x_[p])) ++p;
        return p;
    }
    bool tag(size_t p, Tag& t) {
        t = {};
        t.begin = p++;
        if (p < x_.size() && x_[p] == '/') t.closing = true, ++p;
        size_t e = name_end(p);
        if (e == p) return fail();
        t.name = x_.substr(p, e - p);
        if (!good_name(t.name)) return fail();
        for (;;) {
            const size_t before = e;
            p = blank_end(e);
            if (p >= x_.size()) return fail();
            if (x_[p] == '>') break;
            if (x_[p] == '/' && !t.closing && p + 1 < x_.size() && x_[p + 1] == '>') {
                t.empty = true, ++p;
                break;
            }
            if (p == before || t.closing) return fail();
            Attribute a;
            a.begin = before;
            e = name_end(p);
            if (e == p) return fail();
            a.name = x_.substr(p, e - p);
            if (!good_name(a.name)) return fail();
            p = blank_end(e);
            if (p >= x_.size() || x_[p] != '=') return fail();
            p = blank_end(p + 1);
            if (p >= x_.size() || (x_[p] != '"' && x_[p] != '\'')) return fail();
            e = x_.find(x_[p], p + 1);
            if (e == View::npos) return fail();
            a.value_at = p + 1;
            a.value = x_.substr(p + 1, e - p - 1);
            a.end = ++e;
            if (a.value.find('<') != View::npos || !good_text(a.value)) return fail();
            t.attributes.push_back(a);
        }
        if (t.attributes.size() > 1) {  // none twice
            std::vector<View> names;
            for (const Attribute& a : t.attributes) names.push_back(a.name);
            std::sort(names.begin(), names.end());
            if (std::adjacent_find(names.begin(), names.end()) != names.end()) return fail();
        }
        at_ = t.end = p + 1;
        return true;
    }
};

struct Place {  // of the property
    size_t begin = 0, end = 0;  // all of it, for removal
    bool attribute = false;
    bool own = false;           // the picture's own, not one of something inside another property
    bool plain = false;         // its value is a text alone, ...
    size_t value = 0, value_end = 0;  // ... which is here
};
struct Packet {
    bool whole = false;           // XML that a parser takes, and an RDF part with a prefix
    size_t rdf_end = 0;           // its closing tag
    std::string rdf;              // and prefix
    std::vector<Place> places;    // in their order, none inside another
};

std::pair<View, View> split(View name) {
    const size_t c = name.find(':');
    return c == View::npos ? std::pair<View, View>{View(), name} : std::pair<View, View>{name.substr(0, c), name.substr(c + 1)};
}

Packet read_packet(View x) {
    Packet out;
    struct Element {
        View name;
        size_t bindings;
    };
    std::vector<Element> open;
    std::vector<std::pair<View, View>> bindings;  // prefix, namespace; the last of a prefix counts
    const auto bound = [&](View prefix) -> View {
        for (size_t i = bindings.size(); i-- > 0;)
            if (bindings[i].first == prefix) return bindings[i].second;
        return {};
    };
    const auto is_property = [&](View name, bool attribute) {
        const auto [prefix, local] = split(name);
        if (local != kProperty || (attribute && prefix.empty())) return false;
        return bound(prefix) == kIptcExtNamespace;
    };
    const auto declared = [&](View name) {
        const View prefix = split(name).first;
        return prefix.empty() || prefix == "xml" || prefix == "xmlns" || !bound(prefix).empty();
    };
    constexpr size_t kNone = SIZE_MAX;
    size_t rdf = kNone, inside = kNone;  // depth of the RDF element, and of a property that is open
    bool closed = false;                 // the RDF element has ended
    bool root = false;
    const auto own = [&](size_t depth) { return rdf != kNone && !closed && depth == rdf + 1; };  // a Description of the picture

    Tags tags(x);
    Tag t;
    while (tags.next(t)) {
        if (t.after_text && open.empty()) return {};  // outside the root
        if (t.closing) {
            if (open.empty() || open.back().name != t.name) return {};
            const size_t depth = open.size() - 1;
            if (depth == inside) {
                Place& p = out.places.back();
                p.end = t.end;
                p.value_end = t.begin;
                p.plain = p.plain && x.substr(p.value, p.value_end - p.value).find('<') == View::npos;
                inside = kNone;
            }
            if (depth == rdf && !closed) {
                closed = true;
                out.rdf_end = t.begin;
                out.rdf = std::string(split(t.name).first);
            }
            bindings.resize(open.back().bindings);
            open.pop_back();
            continue;
        }
        const size_t before = bindings.size(), depth = open.size();
        for (const Attribute& a : t.attributes) {
            if (a.name == "xmlns") bindings.push_back({View(), a.value});
            else if (a.name.starts_with("xmlns:")) {
                if (a.value.empty() || a.name == "xmlns:xml" || a.name == "xmlns:xmlns") return {};
                bindings.push_back({a.name.substr(6), a.value});
            }
        }
        if (bindings.size() > kMostBindings || depth >= kMostDepth) return {};
        if (depth == 0 && std::exchange(root, true)) return {};  // a second root
        if (!declared(t.name) || !std::all_of(t.attributes.begin(), t.attributes.end(), [&](const Attribute& a) { return declared(a.name); })) return {};
        if (inside == kNone) {
            if (is_property(t.name, false)) {
                Place p;
                p.begin = t.begin, p.end = p.value = p.value_end = t.end;
                p.own = depth > 0 && own(depth - 1);
                p.plain = !t.empty && std::all_of(t.attributes.begin(), t.attributes.end(), [](const Attribute& a) { return a.name.starts_with("xmlns"); });
                out.places.push_back(p);
                if (!t.empty) inside = depth;
            } else {
                for (const Attribute& a : t.attributes)
                    if (is_property(a.name, true)) out.places.push_back({a.begin, a.end, true, own(depth), true, a.value_at, a.value_at + a.value.size()});
            }
        }
        if (rdf == kNone && inside == kNone && !t.empty)  // (one inside the property goes with it)
            if (const auto [prefix, local] = split(t.name); local == "RDF" && bound(prefix) == kRdf) rdf = depth;
        if (t.empty) bindings.resize(before);
        else open.push_back({t.name, before});
    }
    if (tags.damaged() || !open.empty() || tags.after_text()) return {};
    out.whole = closed && !out.rdf.empty();
    return out;
}

// Some writers end the packet with one.
View less_zeros(View x) {
    while (!x.empty() && x.back() == '\0') x.remove_suffix(1);
    return x;
}

constexpr const char* kValues[] = {"algorithmicallyEnhanced", "compositeWithTrainedAlgorithmicMedia", "compositeSynthetic", "trainedAlgorithmicMedia"};

// How much of a picture is AI's by this text, as an index of kValues; 0 for any other. An address, a short form with a colon, or the bare word: what
// counts is the last part. The text can also be all of an element, with the value in an attribute.
int rank_of(View text) {
    const auto is_word = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); };
    int rank = 0;
    for (size_t i = 0; i < text.size();) {
        if (!is_word(text[i])) {
            ++i;
            continue;
        }
        size_t e = i;
        while (e < text.size() && is_word(text[e])) ++e;
        for (int k = 1; k < 4; ++k)
            if (text.substr(i, e - i) == kValues[k]) rank = std::max(rank, k);
        i = e;
    }
    return rank;
}

std::string escaped(View s) {
    std::string out;
    for (const char c : s) c == '&' ? out += "&amp;" : c == '<' ? out += "&lt;" : c == '"' ? out += "&quot;" : c == '\'' ? out += "&apos;" : out += c;
    return out;
}

std::string description(const std::string& rdf, const std::string& value) {
    const std::string p(kPrefix), name = p + ":" + std::string(kProperty);
    return "\n  <" + rdf + ":Description " + rdf + ":about=\"\" xmlns:" + p + "=\"" + kIptcExtNamespace + "\">\n   <" + name + ">" + escaped(value) +
           "</" + name + ">\n  </" + rdf + ":Description>";
}

}  // namespace

std::string source_type_of(srup_ai_use use, const std::string& source_xmp) {
    int rank = use == SRUP_AI_USE_COMPOSITE ? 1 : 0;
    if (source_xmp.find(kProperty) != std::string::npos) {
        const Packet p = read_packet(less_zeros(source_xmp));
        if (p.whole) {
            for (const Place& at : p.places)
                if (at.own) rank = std::max(rank, rank_of(View(source_xmp).substr(at.begin, at.end - at.begin)));
        } else {
            // Nobody can read this packet for certain. Where one of the values is an address in it, that is taken for the picture's.
            for (int k = 1; k < 4; ++k) {
                const std::string address = std::string("digitalsourcetype/") + kValues[k];
                if (source_xmp.find(address) != std::string::npos) rank = std::max(rank, k);
            }
        }
    }
    return std::string(kSourceTypes) + kValues[rank];
}

std::string xmp_of_source_type(const std::string& value) { return xmp_packet_of(description("rdf", value)); }

std::string xmp_with_source_type(const std::string& source_xmp, const std::string& value) {
    const std::string xmp(less_zeros(source_xmp));
    const Packet p = read_packet(xmp);
    if (!p.whole) return xmp_of_source_type(value);
    const auto keeps = std::find_if(p.places.begin(), p.places.end(), [](const Place& at) { return at.own && at.plain; });
    // `at`, less the white space before it back to a tag
    const auto after_tag = [&](size_t at) {
        size_t b = at;
        while (b > 0 && is_space(xmp[b - 1])) --b;
        return b > 0 && xmp[b - 1] == '>' ? b : at;
    };
    struct Edit {
        size_t begin, end;
        std::string text;
    };
    std::vector<Edit> edits;
    const auto add_own = [&] {  // the white space before the closing tag stays there
        const size_t b = after_tag(p.rdf_end);
        edits.push_back({b, b, description(p.rdf, value)});
    };
    bool there = keeps != p.places.end();
    for (auto at = p.places.begin(); at != p.places.end(); ++at) {
        if (!there && at->begin >= p.rdf_end) add_own(), there = true;
        if (at == keeps) edits.push_back({at->value, at->value_end, escaped(value)});
        else edits.push_back({at->attribute ? at->begin : after_tag(at->begin), at->end, {}});
    }
    if (!there) add_own();
    std::string out;
    out.reserve(xmp.size() + 400);
    size_t copied = 0;
    for (const Edit& e : edits) {
        out.append(xmp, copied, e.begin - copied);
        out += e.text;
        copied = e.end;
    }
    out.append(xmp, copied, std::string::npos);
    return out;
}

}  // namespace srup
