// JSON for the parameter record: a strict reader that keeps member order, and string quoting.
// (json.h is the lenient reader of safetensors headers.)
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace srup::rjson {

struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0;
    bool integer = false;  // the number was written without fraction or exponent
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;  // in document order

    const Value* get(const std::string& key) const;  // object member or null
};

// Parses a whole document (RFC 8259; UTF-8 checked; depth limited to 64). Returns false with a reason on error.
bool parse(const std::string& text, Value* out, std::string* error);  // false too with more values than a record can have
// True if s is well-formed UTF-8.
bool valid_utf8(const std::string& s);
// A JSON string literal (quotes included) for UTF-8 text.
std::string quote(const std::string& s);

}  // namespace srup::rjson
