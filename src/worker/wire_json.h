// The JSON of the worker protocol: a strict reader with limits, and a writer. Portable C++ (the application uses it
// too).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace srup::wire {

class Json {
public:
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    static constexpr int kMaxDepth = 16;
    static constexpr size_t kMaxValues = 65536;  // values in one text, so that a small text cannot take much memory

    Json() = default;
    Json(bool v) : type_(Type::Bool), int_(v) {}
    Json(int v) : type_(Type::Int), int_(v) {}
    Json(int64_t v) : type_(Type::Int), int_(v) {}
    Json(uint64_t v);  // above INT64_MAX: a double
    Json(double v) : type_(Type::Double), double_(v) {}
    Json(const char* v) : type_(Type::String), string_(v) {}
    Json(std::string v) : type_(Type::String), string_(std::move(v)) {}
    static Json array();
    static Json object();

    // RFC 8259, and more: UTF-8 must be well formed, no key twice in an object, no number a double cannot hold, no lone
    // surrogate, at most kMaxDepth levels and kMaxValues values. Nothing on an error, with the reason in *why.
    static std::optional<Json> parse(std::string_view text, std::string* why = nullptr);
    // Invalid UTF-8 in a string becomes U+FFFD, a number that is not finite becomes null.
    std::string dump() const;

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_object() const { return type_ == Type::Object; }

    // The value, or nothing (null) when it is of another type.
    std::optional<bool> as_bool() const;
    std::optional<int64_t> as_int() const;  // also 2.0 and 1e3: a whole number up to 2^53
    std::optional<double> as_number() const;
    const std::string* as_string() const { return type_ == Type::String ? &string_ : nullptr; }
    const std::vector<Json>* as_array() const { return type_ == Type::Array ? &array_ : nullptr; }

    const Json* find(std::string_view key) const;  // null when missing, or not an object
    void set(std::string key, Json v) { object_.insert_or_assign(std::move(key), std::move(v)); }  // objects
    void add(Json v) { array_.push_back(std::move(v)); }                                          // arrays

    bool operator==(const Json&) const = default;

private:
    void write(std::string& out) const;

    Type type_ = Type::Null;
    int64_t int_ = 0;  // Bool, Int
    double double_ = 0;
    std::string string_;
    std::vector<Json> array_;
    std::map<std::string, Json, std::less<>> object_;

    friend class JsonParser;
};

// Reads the fields of an object, remembering the first that is missing or of the wrong type.
class Fields {
public:
    explicit Fields(const Json& o) : o_(o) {}

    std::string str(const char* key);
    int64_t integer(const char* key);
    double number(const char* key);
    bool boolean(const char* key);
    std::vector<int64_t> integers(const char* key);

    bool ok() const { return bad_.empty(); }
    const std::string& bad() const { return bad_; }  // the field's name

private:
    const Json& o_;
    std::string bad_;
};

}  // namespace srup::wire
