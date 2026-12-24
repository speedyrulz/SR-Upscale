// The protocol's bytes (wire_frame.h).
#include <string>
#include <vector>

#include "test.h"
#include "wire_frame.h"

using namespace srup::wire;
using Status = FrameReader::Status;

namespace {

std::string lengths(uint32_t h, uint32_t d) {
    std::string s;
    for (uint32_t v : {h, d})
        for (int i = 0; i < 4; ++i) s += static_cast<char>(v >> (8 * i));
    return s;
}

std::span<const uint8_t> bytes(const std::string& s) { return {reinterpret_cast<const uint8_t*>(s.data()), s.size()}; }

// All frames of the pieces, as "type:data" texts; the last one is "error" when the reader refused them.
std::vector<std::string> read(const std::vector<std::string>& pieces, size_t skip = 0) {
    FrameReader r(skip);
    std::vector<std::string> out;
    for (const std::string& p : pieces) {
        std::span<const uint8_t> in = bytes(p);
        for (;;) {
            const Status s = r.feed(in);
            if (s == Status::More) {
                CHECK(in.empty());
                break;
            }
            if (s == Status::Error) {
                CHECK(!r.error().empty() && r.feed(in) == Status::Error);
                out.push_back("error");
                return out;
            }
            out.push_back(r.frame().type + ":" + std::string(r.frame().data.begin(), r.frame().data.end()));
        }
    }
    return out;
}

Json typed(const char* t) {
    Json j = Json::object();
    j.set("type", t);
    return j;
}

}  // namespace

TEST(frames_at_every_split) {
    const std::string s = std::string(kGreeting) + frame_head(typed("a")) + frame_head(typed("b"), 5) + "12345" +
                          frame_head(typed("c"), 1) + "x";
    const std::vector<std::string> want{"a:", "b:12345", "c:x"};
    CHECK(read({s}) == want);
    for (size_t i = 0; i <= s.size(); ++i)
        for (size_t j = i; j <= s.size(); ++j) CHECK(read({s.substr(0, i), s.substr(i, j - i), s.substr(j)}) == want);
    std::vector<std::string> single;
    for (char c : s) single.emplace_back(1, c);
    CHECK(read(single) == want);
}

TEST(frame_bytes) { CHECK(frame_head(typed("a"), 258) == lengths(12, 258) + "{\"type\":\"a\"}"); }

TEST(frame_limits) {
    const std::string g(kGreeting);
    const auto one = std::vector<std::string>{"error"};
    CHECK(read({g + lengths(1, 0)}) == one && read({g + lengths(0, 0)}) == one);
    CHECK(read({g + lengths(kMaxHeader + 1, 0)}) == one && read({g + lengths(0xffffffffu, 0)}) == one);
    CHECK(read({g + lengths(2, kMaxData + 1)}) == one && read({g + lengths(2, 0xffffffffu)}) == one);
    CHECK(read({g + lengths(kMaxHeader, kMaxData)}).empty());
    // the largest frame
    std::string h = "{\"type\":\"big\"";
    h += std::string(kMaxHeader - h.size() - 1, ' ') + "}";
    const std::vector<std::string> big = read({g + lengths(kMaxHeader, kMaxData), h, std::string(kMaxData, 'z')});
    CHECK(big.size() == 1 && big[0].size() == 4 + kMaxData);
}

TEST(frame_headers) {
    const std::string g(kGreeting);
    for (const std::string h : {"{}", "[]", "12", "{\"type\":1}", "{\"type\":null}", "{\"type\":\"a\"",
                                "{\"type\":\"a\",\"type\":\"a\"}", "\xff\xff"})
        CHECK(read({g + lengths(static_cast<uint32_t>(h.size()), 0) + h}) == std::vector<std::string>{"error"});
}

TEST(frame_greeting) {
    const std::string f = frame_head(typed("a"));
    const std::vector<std::string> want{"a:"}, error{"error"};
    CHECK(read({"SRUPWK2\n" + f}) == error && read({"x" + std::string(kGreeting) + f}) == error);
    // the client's side: a login message comes first, which may look like the greeting's start
    const std::string motd = "Welcome to SRUPWK1!\nSRUPSRUPWK1";
    CHECK(read({motd + std::string(kGreeting) + f}, kMaxGreetingSkip) == want);
    CHECK(read({std::string(kMaxGreetingSkip, 'm') + std::string(kGreeting) + f}, kMaxGreetingSkip) == want);
    CHECK(read({std::string(kMaxGreetingSkip + 1, 'm') + std::string(kGreeting) + f}, kMaxGreetingSkip) == error);
}
