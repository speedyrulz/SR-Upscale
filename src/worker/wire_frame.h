// The bytes of the worker protocol (PROTOCOL.md): the greeting and the frames. Portable C++, no input or output of its
// own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "wire_json.h"

namespace srup::wire {

constexpr int kProtocol = 1;
constexpr std::string_view kGreeting = "SRUPWK1\n";  // what each side sends first
constexpr size_t kMaxGreetingSkip = 64 * 1024;        // what the client skips before the greeting (a login message)
constexpr uint32_t kMinHeader = 2, kMaxHeader = 1u << 20;
constexpr uint32_t kMaxData = 32u << 20;

struct Frame {
    std::string type;
    Json header;
    std::vector<uint8_t> data;
};

// The lengths and the header of a frame; its data_bytes bytes of data follow.
std::string frame_head(const Json& header, size_t data_bytes = 0);

// Takes the other side's bytes in pieces of any size.
class FrameReader {
public:
    // skip: how many bytes may come before the greeting
    explicit FrameReader(size_t skip = 0) : skip_(skip) {}

    enum class Status { More, Frame, Error };
    // Uses up bytes from the front of `in` until a frame is complete (Frame: it is in frame()), `in` is empty (More),
    // or the bytes break the protocol (Error: every later call too).
    Status feed(std::span<const uint8_t>& in);
    Frame& frame() { return frame_; }
    const std::string& error() const { return error_; }
    bool greeted() const { return state_ != State::Greeting; }

private:
    enum class State { Greeting, Lengths, Header, Data, Failed };
    Status fail(std::string why);

    State state_ = State::Greeting;
    size_t skip_;
    std::string buf_;  // the greeting, the lengths or the header so far
    uint32_t header_bytes_ = 0, data_bytes_ = 0;
    Frame frame_;
    std::string error_;
};

}  // namespace srup::wire
