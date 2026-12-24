#include "wire_frame.h"

#include <algorithm>
#include <utility>

namespace srup::wire {

namespace {

void put_u32(std::string& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out += static_cast<char>(v >> (8 * i));
}

uint32_t get_u32(const char* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(static_cast<unsigned char>(p[i])) << (8 * i);
    return v;
}

}  // namespace

std::string frame_head(const Json& header, size_t data_bytes) {
    const std::string h = header.dump();
    std::string out;
    out.reserve(8 + h.size());
    put_u32(out, static_cast<uint32_t>(h.size()));
    put_u32(out, static_cast<uint32_t>(data_bytes));
    return out += h;
}

FrameReader::Status FrameReader::fail(std::string why) {
    state_ = State::Failed;
    error_ = std::move(why);
    buf_ = {}, frame_ = {};
    return Status::Error;
}

FrameReader::Status FrameReader::feed(std::span<const uint8_t>& in) {
    // Moves up to `want` bytes in all into buf_; true when they are there.
    const auto fill = [&](size_t want) {
        const size_t n = std::min(want - buf_.size(), in.size());
        buf_.append(reinterpret_cast<const char*>(in.data()), n);
        in = in.subspan(n);
        return buf_.size() == want;
    };
    for (;;) {
        switch (state_) {
            case State::Greeting:
                if (!fill(kGreeting.size())) return Status::More;
                if (buf_ == kGreeting) {
                    state_ = State::Lengths;
                    buf_.clear();
                } else if (skip_ == 0) {
                    return fail("the greeting is missing");
                } else {
                    --skip_;
                    buf_.erase(0, 1);
                }
                break;
            case State::Lengths:
                if (!fill(8)) return Status::More;
                header_bytes_ = get_u32(buf_.data());
                data_bytes_ = get_u32(buf_.data() + 4);
                buf_.clear();
                if (header_bytes_ < kMinHeader || header_bytes_ > kMaxHeader) return fail("header length out of range");
                if (data_bytes_ > kMaxData) return fail("data length out of range");
                state_ = State::Header;
                break;
            case State::Header: {
                if (!fill(header_bytes_)) return Status::More;
                std::string why;
                std::optional<Json> h = Json::parse(buf_, &why);
                if (!h) return fail("bad JSON: " + why);
                if (!h->is_object()) return fail("the header is not an object");
                const Json* type = h->find("type");
                if (!type || !type->as_string()) return fail("'type' is missing or not a string");
                frame_.type = *type->as_string();
                frame_.header = std::move(*h);
                frame_.data = {};
                buf_.clear();
                state_ = State::Data;
                break;
            }
            case State::Data: {
                const size_t n = std::min<size_t>(data_bytes_ - frame_.data.size(), in.size());
                if (n > 0 && frame_.data.empty()) frame_.data.reserve(data_bytes_);
                frame_.data.insert(frame_.data.end(), in.begin(), in.begin() + static_cast<ptrdiff_t>(n));
                in = in.subspan(n);
                if (frame_.data.size() < data_bytes_) return Status::More;
                state_ = State::Lengths;
                return Status::Frame;
            }
            case State::Failed: return Status::Error;
        }
    }
}

}  // namespace srup::wire
