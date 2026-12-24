// The protocol's JSON (wire_json.h).
#include <cmath>
#include <string>

#include "test.h"
#include "wire_json.h"

using srup::wire::Fields;
using srup::wire::Json;

namespace {

bool good(const std::string& s) { return Json::parse(s).has_value(); }
std::string again(const std::string& s) {
    const auto v = Json::parse(s);
    return v ? v->dump() : "error";
}

}  // namespace

TEST(json_values) {
    CHECK(again(" { \"b\" : [ 1 , -2.5 , true , false , null , \"x\" ] , \"a\" : { } } ") ==
          "{\"a\":{},\"b\":[1,-2.5,true,false,null,\"x\"]}");
    CHECK(again("[]") == "[]" && again("0") == "0" && again("-0") == "0" && again("\"\"") == "\"\"");
    CHECK(again("9223372036854775807") == "9223372036854775807" &&
          again("-9223372036854775808") == "-9223372036854775808");
    CHECK(Json::parse("9223372036854775808") && !Json::parse("9223372036854775808")->as_int());
    CHECK(Json::parse("2.0")->as_int() == 2 && Json::parse("1e3")->as_int() == 1000 && !Json::parse("2.5")->as_int());
    CHECK(Json::parse("0.1")->as_number() == 0.1 && Json::parse("7")->as_number() == 7.0);
    CHECK(!Json::parse("1")->as_bool() && !Json::parse("true")->as_int() && !Json::parse("\"1\"")->as_int());
    CHECK(Json(0.1).dump() == "0.1" && Json(uint64_t(1) << 63).dump() == "9223372036854775808");
    CHECK(Json(std::nan("")).dump() == "null" && Json(HUGE_VAL).dump() == "null");
}

TEST(json_malformed) {
    for (const char* s :
         {"",         " ",         "{",         "}",           "[",        "]",        "[1",
          "[1,",      "[1,]",      "[,1]",      "[1 2]",       "{\"a\"}",  "{\"a\":}", "{\"a\":1,}",
          "{a:1}",    "{'a':1}",   "{1:1}",     "{\"a\" 1}",   "tru",      "True",     "nul",
          "nullx",    "1 1",       "{} {}",     "//",          "[1]/**/",  "NaN",      "nan",
          "Infinity", "-Infinity", "-",         "+1",          "01",       "-01",      "1.",
          ".5",       "1e",        "1e+",       "0x10",        "1_0",      "\"",       "\"a",
          "\"\\",     "\"\\x\"",   "\"\\u12\"", "\"\\u12g4\"", "\"a\nb\"", "\"a\tb\"", "\xef\xbb\xbf{}"})
        CHECK(!good(s));
    CHECK(!good(std::string("\"a\0b\"", 5)) && !good(std::string("{}\0", 3)));
    std::string why;
    CHECK(!Json::parse("[1,", &why) && why == "a value is missing at byte 3");
}

TEST(json_numbers_out_of_range) {
    CHECK(!good("1e999") && !good("-1e999") && !good(std::string(5000, '9')));
    CHECK(good("1e308") && good(std::string(300, '9')) && !Json::parse(std::string(300, '9'))->as_int());
    CHECK(!Json::parse("1e300")->as_int());
}

TEST(json_duplicate_keys) {
    CHECK(!good("{\"a\":1,\"a\":1}") && !good("{\"a\":1,\"\\u0061\":2}") && !good("{\"x\":{\"a\":1,\"b\":2,\"a\":3}}"));
    CHECK(good("{\"a\":{\"a\":1},\"b\":{\"a\":1}}"));
}

TEST(json_utf8) {
    CHECK(again("\"\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\"") == "\"\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\"");
    CHECK(again("\"\\u00e9\\u20AC\\ud83d\\ude00\\n\\/\"") == "\"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\\u000a/\"");
    for (const char* s : {"\x80", "\xff", "\xc3", "\xc0\xaf", "\xc1\x81", "\xe0\x9f\xbf", "\xe2\x82", "\xed\xa0\x80",
                          "\xf0\x8f\xbf\xbf", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xf0\x9f\x98", "\\ud83d",
                          "\\ud83dx", "\\ude00", "\\ud83d\\u0041"}) {
        CHECK(!good("\"" + std::string(s) + "\""));
        CHECK(!good("{\"" + std::string(s) + "\":1}"));
    }
    CHECK(Json("a\xff\x62").dump() == "\"a\xef\xbf\xbd\x62\"" &&
          Json("\xe2\x82").dump() == "\"\xef\xbf\xbd\xef\xbf\xbd\"");
}

TEST(json_limits) {
    const auto nested = [](int n) {
        return std::string(static_cast<size_t>(n), '[') + std::string(static_cast<size_t>(n), ']');
    };
    CHECK(good(nested(Json::kMaxDepth)) && !good(nested(Json::kMaxDepth + 1)) && !good(std::string(1000000, '[')));
    std::string many = "[0";
    for (size_t i = 0; i < Json::kMaxValues - 2; ++i) many += ",0";
    CHECK(good(many + "]") && !good(many + ",0]"));
}

TEST(json_fields) {
    const Json o = *Json::parse("{\"s\":\"x\",\"i\":3,\"b\":true,\"d\":0.5,\"l\":[1,2],\"m\":[1,\"2\"]}");
    Fields f(o);
    CHECK(f.str("s") == "x" && f.integer("i") == 3 && f.boolean("b") && f.number("d") == 0.5 && f.number("i") == 3 &&
          f.integers("l").size() == 2 && f.ok());
    CHECK(f.integer("s") == 0 && !f.ok() && f.bad() == "s");
    f.str("none");
    CHECK(f.bad() == "s");  // the first one
    Fields g(o), h(o);
    g.integers("m"), h.integer("none");
    CHECK(g.bad() == "m" && h.bad() == "none");
}
