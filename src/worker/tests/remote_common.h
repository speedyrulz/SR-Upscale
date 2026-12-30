// What the tests of the application's RemoteSession share: tests/unit/test_cpu_remotesession.cpp (every system, a made-up
// worker) and remote_test.cpp (Linux, the real worker with the fake engine).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../../app/RemoteSession.h"
#include "../wire_parts.h"
#include "test.h"

namespace remote_test {

using namespace srup_app;
using Kind = RemoteEvent::Kind;

constexpr int kPatienceMs = 60000;  // real time; sanitizers are slow

// Time that passes faster, so that the session's minutes take no time.
class FastClock : public VastClock {
public:
    explicit FastClock(int speed) : speed_(speed) {}
    int64_t NowMs() override {
        return slept_ + std::chrono::duration_cast<std::chrono::milliseconds>((Real::now() - start_) * speed_).count();
    }
    void Jump(int64_t ms) { slept_ += ms; }  // the PC slept: the system's clock counts that
    int64_t UnixSeconds() override { return NowMs() / 1000; }
    void Sleep(int64_t ms) override { std::this_thread::sleep_for(std::chrono::milliseconds(ms) / speed_); }

private:
    using Real = std::chrono::steady_clock;
    const Real::time_point start_ = Real::now();
    const int speed_;
    std::atomic<int64_t> slept_{0};
};

// A picture whose pixels follow from its size and number; parts of it compress well, parts do not.
struct Sample {
    int w = 0, h = 0, scale = 1, low_bits = 4, number = 0;
    bool webp = true;
    int jpeg = 0;           // the quality asked for; 0: without loss
    bool gets_jpeg = true;  // else the machine does not know it

    std::vector<uint8_t> rgb() const {
        std::vector<uint8_t> v(static_cast<size_t>(3) * static_cast<size_t>(w) * static_cast<size_t>(h));
        std::mt19937 noise(static_cast<unsigned>(number));
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = static_cast<uint8_t>(i % 1500 < 300 ? noise() : i / 30 + static_cast<size_t>(number));
        return v;
    }
    std::string sha() const {
        const std::vector<uint8_t> v = rgb();
        return srup::wire::sha256_hex(v.data(), v.size());
    }
    RemotePicture picture(std::atomic<int>* fetched = nullptr) const {
        RemotePicture p;
        p.width = w, p.height = h, p.scale = scale, p.lowBits = low_bits;
        p.timestep = 0.25, p.webpInput = p.webpResult = webp, p.jpegQuality = jpeg;
        p.pixels = [s = *this, fetched] {
            if (fetched) ++*fetched;
            const std::vector<uint8_t> v = s.rgb();
            std::shared_ptr<uint8_t[]> out(new uint8_t[v.size()]);
            std::memcpy(out.get(), v.data(), v.size());
            return RemotePixels(out);
        };
        return p;
    }
    // Whether it is, bit for bit, what the fake engine makes of the picture (fake_backend.cpp), as the import takes it.
    bool right(const RemoteResult& r) const {
        if (!r.pixels || r.width != w * scale || r.height != h * scale || r.lowBits != low_bits) return false;
        if (r.binding.timestep != 0.25f || r.binding.attention != "flash2") return false;
        uint16_t value[256];
        for (int b = 0; b < 256; ++b) {
            const float v = (static_cast<float>(b) + 0.25f) / 255.0f;
            uint8_t hi = 0, lo = 0;
            srup::wire::to_fixed(&v, 1, low_bits, &hi, &lo);
            value[b] = static_cast<uint16_t>(hi << 8 | (low_bits == 4 ? lo << 4 : lo));
        }
        const std::vector<uint8_t> in = rgb();
        if (jpeg && gets_jpeg) return right_jpeg(r, value, in);
        const uint16_t* p = r.pixels.get();
        for (int y = 0; y < r.height; ++y)
            for (int x = 0; x < r.width; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t at = static_cast<size_t>(3) * (static_cast<size_t>(y / scale) * static_cast<size_t>(w) +
                                                               static_cast<size_t>(x / scale)) + static_cast<size_t>(c);
                    if (*p++ != value[in[at]]) return false;
                }
        return true;
    }
    // The same through a JPEG of each part, made here.
    bool right_jpeg(const RemoteResult& r, const uint16_t* value, const std::vector<uint8_t>& in) const {
        const srup::wire::PartGrid grid{r.width, r.height};
        for (int i = 0; i < grid.count(); ++i) {
            const srup::wire::PartRect part = grid.rect(i);
            std::vector<uint8_t> v;
            for (int y = part.y; y < part.y + part.h; ++y)
                for (int x = part.x; x < part.x + part.w; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const size_t at = static_cast<size_t>(3 * (y / scale * w + x / scale) + c);
                        v.push_back(static_cast<uint8_t>(value[in[at]] >> 8));
                    }
            const size_t row = static_cast<size_t>(3 * part.w);
            const std::vector<uint8_t> packed = *srup::wire::encode_jpeg(v.data(), part.w, part.h, jpeg);
            if (!srup::wire::decode_part(srup::wire::Codec::Jpeg, packed.data(), packed.size(), part.w, part.h,
                                         v.data(), row))
                return false;
            const uint8_t* want = v.data();
            for (int y = part.y; y < part.y + part.h; ++y) {
                const uint16_t* got = r.pixels.get() + static_cast<size_t>(3) * (static_cast<size_t>(y) *
                                      static_cast<size_t>(r.width) + static_cast<size_t>(part.x));
                for (size_t i = 0; i < row; ++i)
                    if (*got++ != *want++ << 8) return false;
            }
        }
        return true;
    }
};

// Drives a session as its owner does: one thread, Next, Stored.
struct Owner {
    RemoteSession& session;
    std::map<uint64_t, Sample> samples;
    std::set<uint64_t> done;
    std::map<uint64_t, RemoteFailure> failed;
    std::vector<Kind> seen;  // without the progress of pictures
    int wrong = 0, late = 0, lost = 0, connected = 0;
    RemoteEvent ended, last;
    bool store = true;

    explicit Owner(RemoteSession& s) : session(s) {}

    uint64_t add(const Sample& s, std::atomic<int>* fetched = nullptr) {
        const uint64_t id = session.Add(s.picture(fetched));
        samples[id] = s;
        return id;
    }
    void forget(uint64_t id) { samples.erase(id); }  // after Cancel
    // Takes one event. False: none came.
    bool step(int ms = 20) {
        RemoteEvent e;
        if (!session.Next(e, ms)) return false;
        if (ended.kind == Kind::Ended) ++late;
        if (e.picture != 0 && !samples.count(e.picture)) ++late;
        if (e.picture != 0 && (done.count(e.picture) || failed.count(e.picture))) ++late;
        if (e.kind == Kind::Connected) ++connected;
        if (e.kind == Kind::Lost) ++lost;
        if (e.kind == Kind::Failed) failed[e.picture] = e.failure;
        if (e.kind == Kind::Done) {
            if (!samples.count(e.picture) || !samples[e.picture].right(e.result)) ++wrong;
            done.insert(e.picture);
            if (store) session.Stored(e.picture);
        }
        if (e.kind == Kind::Ended) ended = std::move(e), last = {}, last.kind = Kind::Ended;
        else last = std::move(e);
        if (last.kind < Kind::Uploading || last.kind > Kind::Downloading) seen.push_back(last.kind);
        return true;
    }
    bool settled() const { return ended.kind == Kind::Ended || done.size() + failed.size() >= samples.size(); }
    template <typename F>
    bool until(F&& enough, int ms = kPatienceMs) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (!enough()) {
            step();
            if (std::chrono::steady_clock::now() > end) return false;
        }
        return true;
    }
    // Until every picture is done or failed, or the session has ended.
    bool run(int ms = kPatienceMs) {
        return until([&] { return settled(); }, ms);
    }
    bool all_done() const { return done.size() == samples.size() && failed.empty() && wrong == 0 && late == 0; }
    void say(const char* what) const {
        std::printf("  %s: %zu of %zu done, %zu failed, %d wrong, %d late, %d lost, end %d '%s' '%s'\n", what, done.size(),
                    samples.size(), failed.size(), wrong, late, lost, static_cast<int>(ended.end), ended.code.c_str(),
                    ended.text.c_str());
    }
};

}  // namespace remote_test
