#include "wire_json.h"

#include <charconv>
#include <cmath>

namespace srup::wire {

namespace {

// The length of the well-formed UTF-8 character at s[i], or 0.
size_t utf8_length(std::string_view s, size_t i) {
    const auto at = [&](size_t k) { return k < s.size() ? static_cast<unsigned char>(s[k]) : 0u; };
    const unsigned a = at(i), b = at(i + 1);
    const auto tail = [](unsigned c) { return (c & 0xc0) == 0x80; };
    if (a < 0x80) return 1;
    if (a >= 0xc2 && a <= 0xdf) return tail(b) ? 2 : 0;
    if (a >= 0xe0 && a <= 0xef) {
        if (!tail(b) || !tail(at(i + 2)) || (a == 0xe0 && b < 0xa0) || (a == 0xed && b > 0x9f)) return 0;
        return 3;
    }
    if (a >= 0xf0 && a <= 0xf4) {
        if (!tail(b) || !tail(at(i + 2)) || !tail(at(i + 3)) || (a == 0xf0 && b < 0x90) || (a == 0xf4 && b > 0x8f))
            return 0;
        return 4;
    }
    return 0;
}

void append_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
    } else if (c < 0x800) {
        out += static_cast<char>(0xc0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3f));
    } else if (c < 0x10000) {
        out += static_cast<char>(0xe0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (c & 0x3f));
    } else {
        out += static_cast<char>(0xf0 | (c >> 18));
        out += static_cast<char>(0x80 | ((c >> 12) & 0x3f));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (c & 0x3f));
    }
}

void write_string(std::string& out, std::string_view s) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        const size_t n = utf8_length(s, i);
        if (n == 0) {
            out += "\xef\xbf\xbd";
            ++i;
        } else if (n > 1) {
            out.append(s.substr(i, n));
            i += n;
        } else {
            if (c == '"' || c == '\\') {
                out += '\\', out += c;
            } else if (static_cast<unsigned char>(c) < 0x20) {
                static const char* k = "0123456789abcdef";
                out += "\\u00", out += k[c >> 4], out += k[c & 15];
            } else {
                out += c;
            }
            ++i;
        }
    }
    out += '"';
}

}  // namespace

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    bool document(Json& v) {
        if (!value(v, 0)) return false;
        skip_space();
        return pos_ == s_.size() || fail("something after the value");
    }
    std::string why() const { return std::string(why_) + " at byte " + std::to_string(pos_); }

private:
    std::string_view s_;
    size_t pos_ = 0, values_ = 0;
    const char* why_ = "";

    bool fail(const char* why) {
        why_ = why;
        return false;
    }
    void skip_space() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
            ++pos_;
    }
    bool take(char c) {
        if (pos_ >= s_.size() || s_[pos_] != c) return false;
        ++pos_;
        return true;
    }
    bool word(std::string_view w) {
        if (s_.substr(pos_, w.size()) != w) return fail("not a value");
        pos_ += w.size();
        return true;
    }

    bool hex4(uint32_t& v) {
        v = 0;
        for (int i = 0; i < 4; ++i, ++pos_) {
            const char c = pos_ < s_.size() ? s_[pos_] : '\0';
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }

    bool string(std::string& out) {
        if (!take('"')) return fail("a string is missing");
        for (;;) {
            if (pos_ >= s_.size()) return fail("unterminated string");
            const char c = s_[pos_];
            if (c == '"') return ++pos_, true;
            if (static_cast<unsigned char>(c) < 0x20) return fail("control character in a string");
            if (c != '\\') {
                const size_t n = utf8_length(s_, pos_);
                if (n == 0) return fail("invalid UTF-8");
                out.append(s_.substr(pos_, n));
                pos_ += n;
                continue;
            }
            ++pos_;
            const char e = pos_ < s_.size() ? s_[pos_++] : '\0';
            switch (e) {
                case '"': case '\\': case '/': out += e; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t c1 = 0, c2 = 0;
                    if (!hex4(c1)) return false;
                    if (c1 >= 0xd800 && c1 <= 0xdfff) {
                        if (c1 >= 0xdc00 || !take('\\') || !take('u')) return fail("lone surrogate");
                        if (!hex4(c2)) return false;
                        if (c2 < 0xdc00 || c2 > 0xdfff) return fail("lone surrogate");
                        c1 = 0x10000 + ((c1 - 0xd800) << 10) + (c2 - 0xdc00);
                    }
                    append_utf8(out, c1);
                    break;
                }
                default: return fail("bad escape");
            }
        }
    }

    bool digits() {
        const size_t start = pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        return pos_ > start || fail("bad number");
    }

    bool number(Json& v) {
        const size_t start = pos_;
        bool whole = true;
        take('-');
        if (!take('0') && !digits()) return false;
        if (take('.')) {
            whole = false;
            if (!digits()) return false;
        }
        if (take('e') || take('E')) {
            whole = false;
            if (!take('+')) take('-');
            if (!digits()) return false;
        }
        const char *a = s_.data() + start, *b = s_.data() + pos_;
        if (whole && std::from_chars(a, b, v.int_).ec == std::errc()) {
            v.type_ = Json::Type::Int;
            return true;
        }
        v.int_ = 0;
        v.type_ = Json::Type::Double;
        return std::from_chars(a, b, v.double_).ec == std::errc() || fail("number out of range");
    }

    bool value(Json& v, int depth) {
        if (depth >= Json::kMaxDepth) return fail("nested too deep");
        if (++values_ > Json::kMaxValues) return fail("too many values");
        skip_space();
        if (pos_ >= s_.size()) return fail("a value is missing");
        switch (s_[pos_]) {
            case '{': {
                ++pos_;
                v.type_ = Json::Type::Object;
                skip_space();
                if (take('}')) return true;
                for (;;) {
                    std::string key;
                    skip_space();
                    if (!string(key)) return false;
                    skip_space();
                    if (!take(':')) return fail("':' is missing");
                    const auto [it, added] = v.object_.try_emplace(std::move(key));
                    if (!added) return fail("a key twice");
                    if (!value(it->second, depth + 1)) return false;
                    skip_space();
                    if (take('}')) return true;
                    if (!take(',')) return fail("',' or '}' is missing");
                }
            }
            case '[':
                ++pos_;
                v.type_ = Json::Type::Array;
                skip_space();
                if (take(']')) return true;
                for (;;) {
                    if (!value(v.array_.emplace_back(), depth + 1)) return false;
                    skip_space();
                    if (take(']')) return true;
                    if (!take(',')) return fail("',' or ']' is missing");
                }
            case '"': v.type_ = Json::Type::String; return string(v.string_);
            case 't': v.type_ = Json::Type::Bool, v.int_ = 1; return word("true");
            case 'f': v.type_ = Json::Type::Bool; return word("false");
            case 'n': return word("null");
            default: return number(v);
        }
    }
};

Json::Json(uint64_t v) {
    if (v <= static_cast<uint64_t>(INT64_MAX)) type_ = Type::Int, int_ = static_cast<int64_t>(v);
    else type_ = Type::Double, double_ = static_cast<double>(v);
}

Json Json::array() {
    Json v;
    v.type_ = Type::Array;
    return v;
}

Json Json::object() {
    Json v;
    v.type_ = Type::Object;
    return v;
}

std::optional<Json> Json::parse(std::string_view text, std::string* why) {
    JsonParser p(text);
    std::optional<Json> v(std::in_place);
    if (!p.document(*v)) {
        if (why) *why = p.why();
        v.reset();
    }
    return v;
}

std::string Json::dump() const {
    std::string out;
    write(out);
    return out;
}

void Json::write(std::string& out) const {
    char buf[32];
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += int_ ? "true" : "false"; break;
        case Type::Int: out.append(buf, std::to_chars(buf, buf + sizeof buf, int_).ptr); break;
        case Type::Double:
            if (std::isfinite(double_)) out.append(buf, std::to_chars(buf, buf + sizeof buf, double_).ptr);
            else out += "null";
            break;
        case Type::String: write_string(out, string_); break;
        case Type::Array: {
            out += '[';
            const char* sep = "";
            for (const Json& v : array_) out += sep, v.write(out), sep = ",";
            out += ']';
            break;
        }
        case Type::Object: {
            out += '{';
            const char* sep = "";
            for (const auto& [k, v] : object_) out += sep, write_string(out, k), out += ':', v.write(out), sep = ",";
            out += '}';
            break;
        }
    }
}

std::optional<bool> Json::as_bool() const {
    if (type_ != Type::Bool) return std::nullopt;
    return int_ != 0;
}

std::optional<int64_t> Json::as_int() const {
    if (type_ == Type::Int) return int_;
    if (type_ == Type::Double && std::fabs(double_) <= 9007199254740992.0 && double_ == std::floor(double_))
        return static_cast<int64_t>(double_);
    return std::nullopt;
}

std::optional<double> Json::as_number() const {
    if (type_ == Type::Int) return static_cast<double>(int_);
    if (type_ == Type::Double) return double_;
    return std::nullopt;
}

const Json* Json::find(std::string_view key) const {
    const auto it = object_.find(key);
    return it == object_.end() ? nullptr : &it->second;
}

namespace {

template <typename T>
T field(std::optional<T> v, const char* key, std::string& bad) {
    if (!v && bad.empty()) bad = key;
    return v.value_or(T{});
}

}  // namespace

std::string Fields::str(const char* key) {
    const Json* v = o_.find(key);
    const std::string* s = v ? v->as_string() : nullptr;
    return field(s ? std::optional(*s) : std::nullopt, key, bad_);
}
int64_t Fields::integer(const char* key) {
    const Json* v = o_.find(key);
    return field(v ? v->as_int() : std::nullopt, key, bad_);
}
double Fields::number(const char* key) {
    const Json* v = o_.find(key);
    return field(v ? v->as_number() : std::nullopt, key, bad_);
}
bool Fields::boolean(const char* key) {
    const Json* v = o_.find(key);
    return field(v ? v->as_bool() : std::nullopt, key, bad_);
}
std::vector<int64_t> Fields::integers(const char* key) {
    const Json* v = o_.find(key);
    const std::vector<Json>* a = v ? v->as_array() : nullptr;
    std::vector<int64_t> r;
    bool ok = a != nullptr;
    if (a)
        for (const Json& e : *a) {
            const std::optional<int64_t> n = e.as_int();
            ok = ok && n;
            r.push_back(n.value_or(0));
        }
    if (!ok && bad_.empty()) bad_ = key;
    return r;
}

}  // namespace srup::wire
