// Whole sessions over a Unix socket: the server in this process with a backend that tests can hold up, and the program
// itself with --fake.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include "server.h"
#include "temp_dir.h"
#include "test.h"

extern char** environ;

using namespace srup;
using wire::Json;
using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

namespace {

constexpr int kPatience = 20000;  // ms; sanitizers are slow
const auto kNoSignal = std::signal(SIGPIPE, SIG_IGN);  // writing to a closed connection fails instead

// The fake engine, held up at a stage until the test lets it go.
class HeldBackend : public Backend {
public:
    Json gpu() override { return fake_->gpu(); }
    Status check(const PictureSettings& s, int* tiles) override { return fake_->check(s, tiles); }
    Status load(const LoadSettings& s, Cancel& c, const LoadProgress& p, Json* b) override {
        ++loads;
        const bool cancelled = pass("load", c);
        if (const Status f = failure("load"); !f.ok()) return f;
        if (cancelled) return {kCancelled, ""};
        return fake_->load(s, c, p, b);
    }
    void unload(bool lost) override {
        if (lost) lost_unloads = loads.load();
    }
    Status run(const PictureSettings& s, std::shared_ptr<const uint8_t[]> rgb, Cancel& c,
               const std::function<void(int)>& on_tile, std::unique_ptr<Rendered>* out) override {
        ++runs;
        if (pass("run", c)) return {kCancelled, ""};
        if (const Status f = failure("run"); !f.ok()) return f;
        std::unique_ptr<Rendered> r;
        if (const Status st = fake_->run(s, std::move(rgb), c, on_tile, &r); !st.ok()) return st;
        *out = std::make_unique<HeldRendered>(*this, std::move(r));
        return {};
    }

    void hold(const std::string& stage) {
        std::lock_guard lk(m_);
        held_.insert(stage);
    }
    void release(const std::string& stage) {
        std::lock_guard lk(m_);
        held_.erase(stage);
        cv_.notify_all();
    }
    // Waits until something is held at the stage.
    bool reached(const std::string& stage) {
        std::unique_lock lk(m_);
        return cv_.wait_for(lk, milliseconds(kPatience), [&] { return at_ == stage; });
    }
    void fail_next(const std::string& stage, Status s) {
        std::lock_guard lk(m_);
        fail_stage_ = stage, fail_ = std::move(s);
    }

    std::atomic<int> loads{0}, runs{0};
    std::atomic<int> lost_unloads{0};  // the loads there had been when the device was last given up
    std::atomic<bool> stuck{false};    // what is held does not hear a cancel

private:
    struct HeldRendered : Rendered {
        HeldRendered(HeldBackend& b, std::unique_ptr<Rendered> r) : b_(b), r_(std::move(r)) { binding = r_->binding; }
        Status blend(const wire::PartRect& rect, float* rgb, Cancel& c) override {
            if (b_.pass("blend", c)) return {kCancelled, ""};
            if (const Status f = b_.failure("blend"); !f.ok()) return f;
            return r_->blend(rect, rgb, c);
        }
        HeldBackend& b_;
        std::unique_ptr<Rendered> r_;
    };
    // True when cancelled.
    bool pass(const std::string& stage, Cancel& c) {
        std::unique_lock lk(m_);
        if (!held_.count(stage)) return c.requested();
        at_ = stage;
        cv_.notify_all();
        while (held_.count(stage) && (stuck || !c.requested())) cv_.wait_for(lk, milliseconds(2));
        at_.clear();
        return c.requested();
    }
    Status failure(const std::string& stage) {
        std::lock_guard lk(m_);
        if (fail_stage_ != stage) return {};
        fail_stage_.clear();
        return fail_;
    }

    std::unique_ptr<Backend> fake_ = make_fake_backend(0);
    std::mutex m_;
    std::condition_variable cv_;
    std::set<std::string> held_;
    std::string at_, fail_stage_;
    Status fail_;
};

struct TestServer {
    TempDir dir;
    HeldBackend backend;
    std::string path = (dir.path / "s").string(), contact = (dir.path / "contact").string();
    std::string watchdog = (dir.path / "watchdog").string();
    Server server;
    std::thread thread;
    explicit TestServer(const WorkerLimits& l = {})
        : server(path, contact, backend, l, watchdog), thread([this] { server.run(); }) {}
    ~TestServer() {
        server.stop();
        thread.join();
    }
};

int open_socket(const std::string& path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::strncpy(a.sun_path, path.c_str(), sizeof a.sun_path - 1);
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
        close(fd);
        throw std::runtime_error("cannot connect to " + path);
    }
    return fd;
}

Json obj(std::initializer_list<std::pair<const char*, Json>> fields) {
    Json j = Json::object();
    for (const auto& [k, v] : fields) j.set(k, v);
    return j;
}
std::string text(const Json& j, const char* key) {
    const Json* v = j.find(key);
    const std::string* s = v ? v->as_string() : nullptr;
    return s ? *s : std::string();
}
int64_t number(const Json& j, const char* key) {
    const Json* v = j.find(key);
    return v ? v->as_int().value_or(-1) : -1;
}
size_t length(const Json& j, const char* key) {
    const Json* v = j.find(key);
    return v && v->as_array() ? v->as_array()->size() : 9999;
}

class Client {
public:
    Client(int in, int out) : in_(in), out_(out) { raw(std::string(wire::kGreeting)); }
    explicit Client(const std::string& path) : Client(open_socket(path)) {}
    explicit Client(int fd) : Client(fd, fd) {}
    ~Client() { hang_up(); }
    void hang_up() {
        if (in_ >= 0) close(in_);
        if (out_ != in_ && out_ >= 0) close(out_);
        in_ = out_ = -1;
    }

    // False when the other side has closed.
    bool raw(const std::string& s) {
        for (size_t at = 0; at < s.size();) {
            const ssize_t n = write(out_, s.data() + at, s.size() - at);
            if (n <= 0) return false;
            at += static_cast<size_t>(n);
        }
        return true;
    }
    bool send(const Json& h, const std::vector<uint8_t>& data = {}) {
        return raw(wire::frame_head(h, data.size())) && raw(std::string(data.begin(), data.end()));
    }

    // The next frame; an empty type when the connection has ended or nothing came in time.
    wire::Frame next(int ms = kPatience) {
        const auto until = Clock::now() + milliseconds(ms);
        for (;;) {
            const auto s = reader_.feed(in_bytes_);
            if (s == wire::FrameReader::Status::Frame) return std::move(reader_.frame());
            if (s == wire::FrameReader::Status::Error) return {};
            pollfd p{in_, POLLIN, 0};
            const auto left = std::chrono::duration_cast<milliseconds>(until - Clock::now()).count();
            if (left < 0 || poll(&p, 1, static_cast<int>(left)) <= 0) return {};
            const ssize_t n = read(in_, buf_.data(), buf_.size());
            if (n <= 0) {
                ended = true;
                return {};
            }
            in_bytes_ = {buf_.data(), static_cast<size_t>(n)};
        }
    }
    // Skips to the next frame of a type (and state, or error code).
    wire::Frame until(const std::string& type, const std::string& what = {}) {
        for (;;) {
            wire::Frame f = next();
            if (f.type.empty()) {
                std::printf("  no '%s' %s came\n", type.c_str(), what.c_str());
                ++srup_test::failures;
                return f;
            }
            if (f.type == type && (what.empty() || text(f.header, "state") == what || text(f.header, "code") == what))
                return f;
            passed.push_back(f.type + (f.type == "state"   ? ":" + text(f.header, "state")
                                       : f.type == "error" ? ":" + text(f.header, "code")
                                                           : ""));
        }
    }
    bool ends() {
        while (!next().type.empty()) {}
        return ended;
    }
    // Frames so far, in order: those that come before a ping's answer (result parts may still follow it).
    std::vector<wire::Frame> settled() {
        const int64_t n = ++pings_;
        send(obj({{"type", "ping"}, {"n", n}}));
        std::vector<wire::Frame> v;
        for (;;) {
            wire::Frame f = next();
            if (f.type.empty() || (f.type == "pong" && number(f.header, "n") == n)) return v;
            v.push_back(std::move(f));
        }
    }

    Json hello() {
        send(obj({{"type", "hello"}, {"protocol", 1}, {"app", "test"}}));
        return until("welcome").header;
    }

    bool ended = false;
    std::vector<std::string> passed;  // what until() skipped

private:
    int in_, out_;
    wire::FrameReader reader_{wire::kMaxGreetingSkip};
    std::vector<uint8_t> buf_ = std::vector<uint8_t>(1 << 20);
    std::span<const uint8_t> in_bytes_;
    int64_t pings_ = 1000;
};

Json load_json(const char* model = "int8", const char* path = "auto") {
    return obj({{"type", "load"}, {"model", model}, {"vae", "vae"}, {"vae_precision", "fp16"}, {"int8_path", path}});
}

struct TestPicture {
    std::string id;
    int w, h, scale, low_bits;
    std::string codec = "raw";
    int quality = 0;  // with `jpeg`
    std::vector<uint8_t> rgb = {};
    TestPicture(std::string id_, int w_, int h_, int scale_ = 1, int low = 0)
        : id(std::move(id_)), w(w_), h(h_), scale(scale_), low_bits(low) {
        rgb.resize(static_cast<size_t>(3 * w * h));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                uint8_t* p = &rgb[static_cast<size_t>(3 * (y * w + x))];
                p[0] = static_cast<uint8_t>(x), p[1] = static_cast<uint8_t>(y),
                p[2] = static_cast<uint8_t>((x / 16 + y / 16) % 2 * 200);
            }
    }

    wire::PartGrid grid() const { return {w, h}; }
    Json header() const {
        Json j = obj({{"type", "picture"},
                      {"id", id},
                      {"width", w},
                      {"height", h},
                      {"sha256", wire::sha256_hex(rgb.data(), rgb.size())},
                      {"scale", scale},
                      {"creativity", 4},
                      {"timestep", 0},
                      {"overlap", 0.25},
                      {"attention", "default"},
                      {"exact_input", false},
                      {"seed", 1},
                      {"tiling", "fitted"},
                      {"tile_pipeline", true},
                      {"low_bits", low_bits},
                    {"codec", codec}});
        if (quality) j.set("quality", quality);
        return j;
    }
    std::vector<uint8_t> part(int i) const {
        const wire::PartRect r = grid().rect(i);
        std::vector<uint8_t> v;
        for (int y = r.y; y < r.y + r.h; ++y) {
            const auto a = rgb.begin() + 3 * (static_cast<ptrdiff_t>(y) * w + r.x);
            v.insert(v.end(), a, a + 3 * r.w);
        }
        return v;
    }
    bool send_part(Client& c, int i, bool webp = false) const {
        std::vector<uint8_t> d = part(i);
        if (webp) d = *wire::encode_webp(d.data(), grid().rect(i).w, grid().rect(i).h);
        return c.send(obj({{"type", "picture_part"}, {"id", id}, {"index", i}, {"codec", webp ? "webp" : "raw"},
                           {"sha256", wire::sha256_hex(d.data(), d.size())}}), d);
    }
    void send(Client& c) const {
        c.send(header());
        for (int i = 0; i < grid().count(); ++i) send_part(c, i, i % 2 == 1);
    }

    // Whether a result part is exactly what the fake engine makes of this picture.
    bool right(const wire::Frame& f) const {
        const wire::PartGrid g{w * scale, h * scale};
        const int64_t index = number(f.header, "index");
        if (f.type != "result_part" || text(f.header, "id") != id || index < 0 || index >= g.count()) return false;
        if (wire::sha256_hex(f.data.data(), f.data.size()) != text(f.header, "sha256")) return false;
        const wire::PartRect r = g.rect(static_cast<int>(index));
        const size_t n = 3 * r.pixels(), hi_bytes = static_cast<size_t>(number(f.header, "hi_bytes"));
        if (hi_bytes + wire::low_bytes(n, low_bits) != f.data.size()) return false;
        std::vector<uint8_t> hi(n), want_hi(n), want_lo(wire::low_bytes(n, low_bits));
        const auto used = wire::codec_from_name(text(f.header, "codec"));
        if (!used || used != wire::codec_from_name(codec) ||
            !wire::decode_part(*used, f.data.data(), hi_bytes, r.w, r.h, hi.data(), static_cast<size_t>(3 * r.w)))
            return false;
        std::vector<float> v;
        v.reserve(n);
        for (int y = r.y; y < r.y + r.h; ++y)
            for (int x = r.x; x < r.x + r.w; ++x)
                for (int c = 0; c < 3; ++c)
                    v.push_back(
                        (static_cast<float>(rgb[static_cast<size_t>(3 * (y / scale * w + x / scale) + c)]) + 0.25f) /
                        255.0f);
        wire::to_fixed(v.data(), n, low_bits, want_hi.data(), want_lo.data());
        if (used == wire::Codec::Jpeg) {  // the same JPEG, made here
            const std::vector<uint8_t> packed = *wire::encode_jpeg(want_hi.data(), r.w, r.h, quality);
            if (!wire::decode_part(*used, packed.data(), packed.size(), r.w, r.h, want_hi.data(),
                                   static_cast<size_t>(3 * r.w)))
                return false;
        }
        return hi == want_hi &&
               std::equal(want_lo.begin(), want_lo.end(), f.data.begin() + static_cast<ptrdiff_t>(hi_bytes));
    }
    // The result's parts, all of them right, each once.
    bool receive(Client& c) const {
        const int count = wire::PartGrid{w * scale, h * scale}.count();
        std::set<int64_t> seen;
        for (int i = 0; i < count; ++i) {
            const wire::Frame f = c.until("result_part");
            if (!right(f) || !seen.insert(number(f.header, "index")).second) return false;
        }
        return true;
    }
};

Json about(const char* type, const std::string& id) { return obj({{"type", type}, {"id", id}}); }
Json get(const std::string& id, std::vector<int> parts) {
    Json j = about("get", id), l = Json::array();
    for (int i : parts) l.add(i);
    j.set("parts", l);
    return j;
}

// A client with its hello said and a model loaded.
struct Ready : Client {
    explicit Ready(const std::string& path) : Client(path) {
        hello();
        send(load_json());
        until("loaded");
    }
};

}  // namespace

TEST(session_happy_path) {
    TestServer s;
    Client c(s.path);
    const Json w = c.hello();
    CHECK(number(w, "protocol") == 1 && text(w, "worker") == SRUP_WORKER_VERSION && number(w, "api") > 0 &&
          w.find("gpu")->is_null() && w.find("loaded")->is_null() && length(w, "pictures") == 0 &&
          number(*w.find("limits"), "pictures") == 8);
    c.send(load_json());
    const Json l = c.until("loaded").header;
    CHECK(text(l, "model") == "int8" && text(l, "int8_path") == "auto" && l.find("binding")->is_object());
    CHECK(std::filesystem::exists(s.contact));

    for (int low : {0, 4, 8})
        for (const char* codec : {"raw", "webp"}) {
            // two parts in, one wide; results of one and of several parts, odd sizes
            TestPicture p("p-" + std::to_string(low) + "_" + codec, low == 4 ? 2051 : 301, 77, low == 8 ? 4 : 1, low);
            p.codec = codec;
            c.passed.clear();
            p.send(c);
            const Json r = c.until("result").header;
            CHECK(number(r, "width") == p.w * p.scale && number(r, "height") == p.h * p.scale &&
                  number(r, "low_bits") == low &&
                  number(r, "parts") == (wire::PartGrid{p.w * p.scale, p.h * p.scale}.count()) &&
                  r.find("seconds")->as_number() >= 0.0);
            CHECK(text(*r.find("binding"), "attention") == "flash2" && r.find("binding")->find("transformer"));
            CHECK(p.receive(c));
            std::vector<std::string> want{"state:receiving", "state:queued", "state:running"};
            const int tiles = ((p.w * p.scale - 1) / 1024 + 1) * ((p.h * p.scale - 1) / 1024 + 1);
            for (int i = 0; i < tiles; ++i) want.push_back("state:running");
            want.push_back("state:done");
            CHECK(c.passed == want);
            c.send(about("ack", p.id));
        }
    CHECK(c.settled().empty());
    Client again(s.path);
    CHECK(length(again.hello(), "pictures") == 0);
}

TEST(session_jpeg_results) {
    TestServer s;
    Client c(s.path);
    // what a client looks at before it asks for one
    CHECK(c.hello().find("codecs")->dump() == "[\"raw\",\"webp\",\"jpeg\"]");
    c.send(load_json());
    c.until("loaded");
    int64_t bytes[2] = {};
    for (const int quality : {60, 98}) {
        TestPicture p("p-" + std::to_string(quality), 1100, 77, 2);
        p.codec = "jpeg", p.quality = quality;
        p.send(c);
        const Json r = c.until("result").header;
        CHECK(number(r, "low_bits") == 0 && number(r, "parts") == 2);
        CHECK(p.receive(c));
        c.send(get(p.id, {0}));
        const wire::Frame again = c.until("result_part");
        CHECK(p.right(again) && number(again.header, "hi_bytes") == static_cast<int64_t>(again.data.size()));
        bytes[quality == 98] = static_cast<int64_t>(again.data.size());
        // the same picture: nothing changes; in another quality it is another one
        c.send(p.header());
        CHECK(text(c.until("state").header, "state") == "done");
        p.quality = 97;
        c.send(p.header());
        CHECK(text(c.until("error").header, "code") == "id_in_use");
        c.send(about("ack", p.id));
    }
    CHECK(bytes[0] > 0 && bytes[0] < bytes[1]);

    // what does not go together
    TestPicture bad("bad", 8, 8);
    bad.codec = "jpeg";
    for (const auto& [quality, low] : {std::pair{95, 4}, {95, 8}, {-1, 0}, {101, 0}}) {
        bad.quality = quality, bad.low_bits = low;
        c.send(bad.header());
        CHECK(text(c.until("error").header, "code") == "invalid");
    }
    // a picture goes there without loss
    const TestPicture in("in", 64, 64);
    c.send(in.header());
    c.until("state");
    const std::vector<uint8_t> packed = *wire::encode_jpeg(in.rgb.data(), 64, 64, 100);
    c.send(obj({{"type", "picture_part"}, {"id", "in"}, {"index", 0}, {"codec", "jpeg"},
                {"sha256", wire::sha256_hex(packed.data(), packed.size())}}), packed);
    CHECK(text(c.until("error").header, "code") == "bad_part");
    in.send_part(c, 0);
    CHECK(c.until("result").type == "result" && in.receive(c));
    // the quality is no field to leave out
    bad.quality = 0, bad.low_bits = 0;
    c.send(bad.header());
    CHECK(text(c.until("error").header, "code") == "protocol" && c.ends());
}

TEST(session_pictures_run_in_the_order_completed) {
    TestServer s;
    Ready c(s.path);
    s.backend.hold("run");
    const TestPicture a("a", 2050, 4), b("b", 10, 10), d("d", 10, 10);
    c.send(a.header());
    a.send_part(c, 0);
    b.send(c), d.send(c);
    a.send_part(c, 1);
    CHECK(s.backend.reached("run"));
    CHECK(!c.settled().empty());
    s.backend.release("run");
    CHECK(text(c.until("result").header, "id") == "b" && text(c.until("result").header, "id") == "d" &&
          text(c.until("result").header, "id") == "a");
}

TEST(session_reconnect_during_upload) {
    TestServer s;
    const TestPicture p("p", 5000, 30);
    {
        Ready c(s.path);
        c.send(p.header());
        p.send_part(c, 1);
        c.settled();
        // half a part, then gone
        const std::vector<uint8_t> d = p.part(0);
        c.raw(wire::frame_head(
                  obj({{"type", "picture_part"}, {"id", "p"}, {"index", 0}, {"codec", "raw"}, {"sha256", ""}}),
                  d.size()) +
              std::string(d.begin(), d.begin() + 1000));
    }
    Client c(s.path);
    const Json w = c.hello();
    CHECK(text(*w.find("loaded"), "model") == "int8" && length(w, "pictures") == 1);
    const Json& st = w.find("pictures")->as_array()->at(0);
    CHECK(text(st, "state") == "receiving" && st.find("missing")->dump() == "[0,2]");
    p.send_part(c, 1);  // it has this one: ignored
    p.send_part(c, 0), p.send_part(c, 2);
    c.until("result");
    CHECK(p.receive(c));
}

TEST(session_reconnect_during_run) {
    TestServer s;
    const TestPicture p("p", 40, 30, 2, 8);
    s.backend.hold("run");
    {
        Ready c(s.path);
        p.send(c);
        CHECK(s.backend.reached("run"));
    }
    Client c(s.path);
    CHECK(text(c.hello().find("pictures")->as_array()->at(0), "state") == "running");
    s.backend.release("run");
    c.until("result");
    CHECK(p.receive(c) && s.backend.runs == 1);
}

TEST(session_reconnect_after_result) {
    TestServer s;
    const TestPicture p("p", 1500, 1500, 2, 4);  // four parts
    {
        Ready c(s.path);
        p.send(c);
        c.until("result_part");  // the first of four, then gone
    }
    Client c(s.path);
    const Json w = c.hello();
    const Json& st = w.find("pictures")->as_array()->at(0);
    CHECK(text(st, "state") == "done" && number(st, "parts") == 4 && number(st, "low_bits") == 4 && st.find("binding"));
    CHECK(c.settled().empty());  // nothing comes unasked
    c.send(p.header());
    CHECK(text(c.until("state").header, "state") == "done");
    c.send(get("p", {2, 0, 2}));
    const std::vector<wire::Frame> got = [&] {
        std::vector<wire::Frame> v{c.next(), c.next()};
        return v;
    }();
    CHECK(p.right(got[0]) && p.right(got[1]) && number(got[0].header, "index") == 2 &&
          number(got[1].header, "index") == 0);
    c.send(get("p", {4}));
    CHECK(text(c.until("error").header, "code") == "invalid");
    c.send(get("p", {-1}));
    CHECK(text(c.until("error").header, "code") == "invalid");
    c.send(about("ack", "p"));
    c.send(get("p", {0}));
    CHECK(text(c.until("error").header, "code") == "unknown_id" && s.backend.runs == 1);
}

// The old connection is still open and does not read; nothing meant for it reaches the new one.
TEST(session_replaced_while_sending) {
    TestServer s;
    const TestPicture big("big", 2048, 2048, 2, 8), small("small", 20, 20);
    Ready old(s.path);
    big.send(old);
    old.until("result");  // 50 MB follow; not read
    std::this_thread::sleep_for(milliseconds(50));
    Client c(s.path);
    const auto start = Clock::now();
    CHECK(length(c.hello(), "pictures") == 1);
    CHECK(Clock::now() - start < milliseconds(5000));
    CHECK(c.settled().empty());
    small.send(c);
    c.until("result");
    CHECK(small.receive(c));
    c.send(get("big", {0, 1, 2, 3}));
    CHECK(big.receive(c));
    CHECK(old.ends());
    old.send(about("cancel", "big"));  // too late
    CHECK(c.settled().empty());
    c.send(get("big", {0}));
    CHECK(big.right(c.next()));
}

// A client that does not read slows down neither the GPU nor the reading of its own frames.
TEST(session_slow_reader) {
    TestServer s;
    Ready c(s.path);
    std::vector<TestPicture> p;
    for (int i = 0; i < 4; ++i) p.emplace_back("p" + std::to_string(i), 1024, 1024, 2, 8);
    for (const TestPicture& x : p) x.send(c);
    const auto until = Clock::now() + milliseconds(kPatience);
    while (s.backend.runs < 4 && Clock::now() < until) std::this_thread::sleep_for(milliseconds(5));
    CHECK(s.backend.runs == 4);
    int results = 0, parts = 0;
    while (parts < 4) {
        const wire::Frame f = c.next();
        if (f.type.empty()) break;
        results += f.type == "result";
        if (f.type == "result_part") parts += p[static_cast<size_t>(text(f.header, "id")[1] - '0')].right(f);
    }
    CHECK(results == 4 && parts == 4);
}

// Answers nobody reads do not pile up without end.
TEST(session_flood_without_reading) {
    TestServer s;
    Client c(s.path);
    c.hello();
    const std::string ping = wire::frame_head(obj({{"type", "ping"}, {"n", 1}}));
    std::string many;
    for (int i = 0; i < 1000; ++i) many += ping;
    bool open = true;
    for (int i = 0; i < 1000 && open; ++i) open = c.raw(many);
    CHECK(!open);
    Client again(s.path);
    CHECK(number(again.hello(), "protocol") == 1);
}

TEST(session_id_reuse) {
    TestServer s;
    Ready c(s.path);
    TestPicture p("p", 2100, 10);
    c.send(p.header());
    CHECK(length(c.until("state").header, "missing") == 2);
    p.send_part(c, 0);
    c.send(p.header());  // the same: its state
    CHECK(c.until("state").header.find("missing")->dump() == "[1]");
    TestPicture other("p", 2100, 10, 2);
    c.send(other.header());
    const Json e = c.until("error").header;
    CHECK(text(e, "code") == "id_in_use" && text(e, "id") == "p");
    p.send_part(c, 1);
    c.until("result");
    CHECK(p.receive(c));
    c.send(other.header());
    CHECK(text(c.until("error").header, "code") == "id_in_use");
    c.send(about("ack", "p"));
    other.send(c);
    c.until("result");
    CHECK(other.receive(c));
}

TEST(session_bad_parts) {
    TestServer s;
    Ready c(s.path);
    const TestPicture p("p", 2100, 10);
    c.send(p.header());
    std::vector<uint8_t> d = p.part(0);
    const std::string sha = wire::sha256_hex(d.data(), d.size());
    const auto part = [&](const char* codec, const std::string& hash, int index = 0) {
        return obj({{"type", "picture_part"}, {"id", "p"}, {"index", index}, {"codec", codec}, {"sha256", hash}});
    };
    const auto refused = [&](const Json& h, const std::vector<uint8_t>& data) {
        c.send(h, data);
        const Json e = c.until("error").header;
        CHECK(number(e, "index") == 0 && text(e, "id") == "p");
        return text(e, "code") == "bad_part";
    };
    CHECK(refused(part("webp", sha), d) && refused(part("png", sha), d));
    std::vector<uint8_t> cut(d.begin(), d.end() - 1);
    CHECK(refused(part("raw", wire::sha256_hex(cut.data(), cut.size())), cut));
    d[100] ^= 1;
    CHECK(refused(part("raw", sha), d));
    c.send(part("raw", sha, 2), d);
    CHECK(text(c.until("error").header, "code") == "invalid");
    c.send(about("cancel", "q"));
    Json lost = part("raw", sha);
    lost.set("id", "q");
    c.send(lost, d);
    CHECK(text(c.until("error").header, "code") == "unknown_id");
    p.send_part(c, 0), p.send_part(c, 1);
    c.until("result");
    CHECK(p.receive(c));
}

TEST(session_bad_picture) {
    TestServer s;
    Ready c(s.path);
    const TestPicture p("p", 2100, 10);
    TestPicture wrong = p;
    wrong.rgb[5] ^= 1;
    c.send(p.header());
    wrong.send_part(c, 0), wrong.send_part(c, 1);
    CHECK(text(c.until("error").header, "code") == "bad_picture");
    const Json st = c.next().header;
    CHECK(text(st, "state") == "receiving" && st.find("missing")->dump() == "[0,1]");
    p.send_part(c, 1), p.send_part(c, 0);
    c.until("result");
    CHECK(p.receive(c) && s.backend.runs == 1);
}

TEST(session_limits) {
    WorkerLimits l;
    l.pictures = 2, l.pixels_in = 10000, l.pixels_out = 40000, l.result_bytes = 1;
    TestServer s(l);
    Client c(s.path);
    const Json w = c.hello();
    CHECK(w.find("limits")->dump() == "{\"pictures\":2,\"pixels_in\":10000,\"pixels_out\":40000,\"result_bytes\":1}");
    c.send(load_json());
    c.until("loaded");
    const auto refused = [&](const TestPicture& p) {
        c.send(p.header());
        const Json e = c.until("error").header;
        CHECK(text(e, "id") == p.id);
        return text(e, "code");
    };
    CHECK(refused({"x", 101, 100}) == "too_large" && refused({"x", 101, 99, 4}) == "too_large");
    TestPicture a("a", 100, 100, 2), b("b", 10, 10);
    s.backend.hold("run");
    a.send(c), b.send(c);
    CHECK(refused({"x", 1, 1}) == "limit");
    s.backend.release("run");
    CHECK(text(c.until("result").header, "id") == "a" && a.receive(c));
    std::this_thread::sleep_for(milliseconds(50));
    CHECK(s.backend.runs == 1);  // a's result fills the store
    c.send(about("ack", "a"));
    CHECK(text(c.until("result").header, "id") == "b" && b.receive(c));

    // sides whose product would not fit anywhere
    for (const auto& [width, height] :
         {std::pair<int64_t, int64_t>{INT64_MAX, INT64_MAX}, {int64_t(1) << 32, int64_t(1) << 32}, {65537, 1}}) {
        Json h = TestPicture("x", 1, 1).header();
        h.set("width", width), h.set("height", height);
        c.send(h);
        CHECK(text(c.until("error").header, "code") == "too_large");
    }
}

TEST(session_picture_fields) {
    TestServer s;
    Ready c(s.path);
    const Json good = TestPicture("x", 8, 8).header();
    const auto answer = [&](Client& to, const char* key, const Json& v) {
        Json h = good;
        h.set(key, v);
        to.send(h);
        return text(to.until("error").header, "code");
    };
    for (const auto& [key, v] : std::initializer_list<std::pair<const char*, Json>>{{"width", 0},
                                                                                    {"height", -5},
                                                                                    {"scale", 3},
                                                                                    {"scale", 0},
                                                                                    {"creativity", 9},
                                                                                    {"creativity", -1},
                                                                                    {"timestep", -0.5},
                                                                                    {"overlap", 0},
                                                                                    {"overlap", 1},
                                                                                    {"attention", "naive"},
                                                                                    {"tiling", ""},
                                                                                    {"low_bits", 5},
                                                                                    {"low_bits", int64_t(1) << 40},
                                                                                    {"codec", "png"},
                                                                                    {"sha256", "00"},
                                                                                    {"id", ""},
                                                                                    {"id", "a/b"},
                                                                                    {"id", std::string(65, 'a')},
                                                                                    {"id", "\xc3\xa9"}})
        CHECK(answer(c, key, v) == "invalid");
    for (const auto& [key, v] : std::initializer_list<std::pair<const char*, Json>>{{"width", "8"},
                                                                                    {"width", 8.5},
                                                                                    {"id", 3},
                                                                                    {"exact_input", 0},
                                                                                    {"seed", Json()},
                                                                                    {"seed", 1e19},
                                                                                    {"overlap", "0.25"}}) {
        Client bad(s.path);
        bad.hello();
        CHECK(answer(bad, key, v) == "protocol" && bad.ends());
    }
    Client more(s.path);
    CHECK(length(more.hello(), "pictures") == 0);
    Json h = good;
    h.set("new_field", Json::array());
    more.send(h);
    CHECK(text(more.until("state").header, "state") == "receiving");
    for (const char* tiling : {"area", "grid1024", "whole"}) {
        h = good;
        h.set("id", tiling), h.set("tiling", tiling), h.set("overlap", 0.001);
        more.send(h);
        const Json state = more.until("state").header;
        CHECK(text(state, "id") == tiling && text(state, "state") == "receiving");
    }
}

TEST(session_cancel_in_every_state) {
    TestServer s;
    Ready c(s.path);
    const TestPicture p("p", 2100, 40, 2, 4);
    const auto gone = [&](Client& on) {
        on.settled();
        on.send(get("p", {0}));
        return text(on.until("error").header, "code") == "unknown_id";
    };
    // receiving
    c.send(p.header());
    p.send_part(c, 0);
    c.send(about("cancel", "p"));
    CHECK(gone(c) && s.backend.runs == 0);
    // while the model loads
    s.backend.hold("load");
    c.send(load_json("bf16"));
    p.send(c);
    CHECK(s.backend.reached("load"));
    c.send(about("cancel", "p"));
    CHECK(gone(c));
    s.backend.release("load");
    c.until("loaded");
    // running, and queued behind it (`cancel` without an id: both)
    for (const char* stage : {"run", "blend"}) {
        const int before = s.backend.runs;
        s.backend.hold(stage);
        TestPicture q = p;
        q.id = "q";
        p.send(c), q.send(c);
        CHECK(s.backend.reached(stage));
        c.send(obj({{"type", "cancel"}}));
        CHECK(gone(c));
        s.backend.release(stage);
        CHECK(s.backend.runs - before <= 2);
        // the same id at once, with nothing left of the old one
        TestPicture r("p", 50, 50, 1);
        r.send(c);
        CHECK(text(c.until("state").header, "state") == "receiving");
        const Json done = c.until("result").header;
        CHECK(number(done, "width") == 50 && r.receive(c));
        c.send(about("ack", "p"));
    }
    // done: the result goes too, and what is left of it to send
    const TestPicture big("p", 1500, 1500, 4, 8);
    big.send(c);
    c.until("result");
    c.send(about("cancel", "p"));
    size_t parts = 0;
    for (const wire::Frame& f : c.settled()) parts += f.type == "result_part";
    CHECK(parts < 9 && gone(c));
    c.send(about("cancel", "nobody"));
    c.send(obj({{"type", "cancel"}}));
    CHECK(c.settled().empty());
}

TEST(session_ack_of_unknown_id) {
    TestServer s;
    Client c(s.path);
    c.hello();
    c.send(about("ack", "nobody"));
    c.send(about("ack", "?"));
    CHECK(c.settled().empty());
}

TEST(session_load) {
    TestServer s;
    Client c(s.path);
    c.hello();
    const TestPicture p("p", 20, 20);
    c.send(p.header());
    CHECK(text(c.until("error").header, "code") == "not_loaded");
    c.send(load_json("int9"));
    CHECK(text(c.until("error").header, "code") == "invalid");
    // `picture` before the load is done; the same load again changes nothing, another is refused
    s.backend.hold("load");
    c.send(load_json());
    CHECK(s.backend.reached("load"));
    c.send(load_json());
    p.send(c);
    c.send(load_json("bf16"));
    CHECK(text(c.until("error").header, "code") == "busy");
    s.backend.release("load");
    c.until("loaded");
    c.until("result");
    CHECK(p.receive(c));
    c.send(load_json());
    CHECK(c.next().type == "loaded" && s.backend.loads == 1);
    // another load takes the place of one in progress
    s.backend.hold("load");
    c.send(load_json("bf16"));
    CHECK(s.backend.reached("load"));
    c.send(load_json("flash-int8"));
    c.settled();  // the worker has read it
    s.backend.release("load");
    CHECK(text(c.until("loaded").header, "model") == "flash-int8");
    CHECK(c.settled().empty() && s.backend.loads <= 3);
}

TEST(session_load_fails) {
    TestServer s;
    Client c(s.path);
    c.hello();
    s.backend.fail_next("load", {"download", "no network"});
    s.backend.hold("load");
    c.send(load_json());
    const TestPicture p("p", 2100, 20), q("q", 20, 20);
    q.send(c);
    c.send(p.header());
    c.settled();
    s.backend.release("load");
    CHECK(text(c.until("error").header, "code") == "download");
    const Json f = c.until("state", "failed").header;
    CHECK(text(f, "id") == "q" && text(f, "code") == "not_loaded" && !text(f, "message").empty());
    c.send(load_json());  // p was not complete: it goes on
    c.until("loaded");
    p.send_part(c, 0), p.send_part(c, 1);
    c.until("result");
    CHECK(p.receive(c));
}

TEST(session_picture_fails) {
    TestServer s;
    Ready c(s.path);
    const TestPicture p("p", 20, 20), q("q", 20, 20);
    for (const char* stage : {"run", "blend"}) {
        s.backend.fail_next(stage, {"out_of_memory", "needs more"});
        p.send(c);
        const Json f = c.until("state", "failed").header;
        CHECK(text(f, "code") == "out_of_memory" && text(f, "message") == "needs more");
        c.send(p.header());
        CHECK(text(c.until("state").header, "state") == "failed");  // still held
        c.send(about("ack", "p"));
        q.send(c);
        c.until("result");
        CHECK(q.receive(c));
        c.send(about("ack", "q"));
    }
}

TEST(session_device_lost) {
    TestServer s;
    Ready c(s.path);
    const TestPicture done("done", 20, 20), a("a", 20, 20), b("b", 20, 20), d("d", 2100, 20);
    done.send(c);
    c.until("result");
    CHECK(done.receive(c));
    s.backend.hold("run");
    s.backend.fail_next("run", {"device_lost", "gone"});
    a.send(c), b.send(c);
    c.send(d.header());
    d.send_part(c, 0);
    CHECK(s.backend.reached("run"));
    c.settled();
    s.backend.release("run");
    std::set<std::string> failed;
    for (int i = 0; i < 3; ++i) {
        const Json f = c.until("state", "failed").header;
        CHECK(text(f, "code") == "device_lost");
        failed.insert(text(f, "id"));
    }
    CHECK(failed == std::set<std::string>({"a", "b", "d"}));
    const Json e = c.until("error").header;
    CHECK(text(e, "code") == "device_lost" && !e.find("id"));
    c.send(TestPicture("e", 20, 20).header());
    CHECK(text(c.until("error").header, "code") == "not_loaded");
    c.send(get("done", {0}));
    CHECK(done.right(c.until("result_part")));
    c.send(load_json());
    c.until("loaded");
    CHECK(s.backend.lost_unloads == 1);
    c.send(about("cancel", "a"));
    a.send(c);
    c.until("result");
    CHECK(a.receive(c));
}

TEST(session_device_lost_in_a_replaced_load) {
    TestServer s;
    Client c(s.path);
    c.hello();
    s.backend.stuck = true;
    s.backend.hold("load");
    s.backend.fail_next("load", {"device_lost", "gone"});
    c.send(load_json());
    CHECK(s.backend.reached("load"));
    c.send(load_json("bf16"));
    const TestPicture p("p", 20, 20);
    p.send(c);
    c.settled();
    s.backend.release("load");
    CHECK(text(c.until("loaded").header, "model") == "bf16");
    CHECK(s.backend.lost_unloads == 1 && s.backend.loads == 2);  // given up between the two
    c.until("result");  // the picture waited for the load that counts
    CHECK(p.receive(c));
}

namespace {

void set_age(const std::string& path, int seconds) {
    const timespec t{std::time(nullptr) - seconds, 0}, both[2] = {t, t};
    CHECK(utimensat(AT_FDCWD, path.c_str(), both, 0) == 0);
}
// Whether a frame from the client is noted in the contact file.
bool noted(Client& c, const std::string& contact) {
    set_age(contact, 100000);
    c.settled();
    struct stat st {};
    return stat(contact.c_str(), &st) == 0 && std::time(nullptr) - st.st_mtime < 50000;
}

}  // namespace

TEST(session_stalled_work_is_no_contact) {
    WorkerLimits l;
    l.stall = milliseconds(200);
    TestServer s(l);
    Client c(s.path);
    c.hello();
    s.backend.stuck = true;
    const auto stalls = [&](const char* stage) {
        CHECK(s.backend.reached(stage));
        std::this_thread::sleep_for(milliseconds(300));
        const bool stalled = !noted(c, s.contact);
        s.backend.release(stage);
        return stalled;
    };
    s.backend.hold("load");
    c.send(load_json());
    CHECK(stalls("load"));
    c.until("loaded");
    std::this_thread::sleep_for(milliseconds(300));
    CHECK(noted(c, s.contact));  // idle, for longer than the limit
    // cancelled, but it does not come back: nothing is listed, and still it is a stall
    for (const char* stage : {"run", "blend"}) {
        s.backend.hold(stage);
        const TestPicture p("p", 20, 20), q("q", 20, 20);
        p.send(c);
        CHECK(s.backend.reached(stage));
        c.send(obj({{"type", "cancel"}}));
        CHECK(stalls(stage));
        q.send(c);
        c.until("result");
        CHECK(q.receive(c));
        c.send(about("ack", "q"));
        c.settled();
        CHECK(noted(c, s.contact));
    }
}

TEST(session_boot_and_watchdog) {
    TestServer s, other;
    const auto welcome = [&] { return Client(s.path).hello(); };
    const auto watchdog = [&](const std::string& content, int age = 0) {
        std::ofstream(s.watchdog) << content;
        set_age(s.watchdog, age);
        const Json w = welcome();
        return w.find("watchdog")->dump();
    };
    const std::string boot = text(welcome(), "boot");
    CHECK(boot.size() == 32 && text(welcome(), "boot") == boot && text(Client(other.path).hello(), "boot") != boot);
    CHECK(welcome().find("watchdog")->is_null());  // no file
    for (const char* word : {"ok", "no_key", "failing"}) {
        CHECK(watchdog(word) == '"' + std::string(word) + '"' && watchdog(std::string(word) + "\n", 40) != "null");
        CHECK(watchdog(word, 100) == "null" && watchdog(word, -100) == "null");
        CHECK(watchdog(std::string(word) + " ") == "null");
    }
    for (const std::string& bad : {std::string(), std::string("\n"), std::string("ok\nok"), std::string("OK"),
                                   std::string("no_key\n") + std::string(1000, 'x'), std::string("ok\0", 3)})
        CHECK(watchdog(bad) == "null");
    std::filesystem::remove(s.watchdog);
    CHECK(mkfifo(s.watchdog.c_str(), 0600) == 0 && welcome().find("watchdog")->is_null());
}

TEST(session_garbage) {
    TestServer s;
    const TestPicture p("p", 20, 20);
    {
        Ready c(s.path);
        c.send(p.header());
        c.settled();
        c.raw(std::string(100, '\xff'));
        CHECK(text(c.until("error").header, "code") == "protocol" && c.ends());
    }
    for (const std::string& bytes :
         {std::string("GET / HTTP/1.1\r\n\r\n"), std::string(wire::kGreeting) + std::string(8, '\0'),
          std::string(wire::kGreeting) + wire::frame_head(obj({{"type", "ping"}, {"n", 1}})),
          std::string(wire::kGreeting) + wire::frame_head(obj({{"type", "hello"}, {"protocol", "1"}, {"app", ""}})),
          std::string(wire::kGreeting) + wire::frame_head(obj({{"type", "hello"}, {"protocol", 1}}))}) {
        const int fd = open_socket(s.path);
        CHECK(::send(fd, bytes.data(), bytes.size(), 0) == static_cast<ssize_t>(bytes.size()));
        std::string in(100000, '\0');
        size_t n = 0;
        for (ssize_t r; (r = read(fd, in.data() + n, in.size() - n)) > 0;) n += static_cast<size_t>(r);
        CHECK(in.substr(0, 8) == wire::kGreeting && in.find("\"code\":\"protocol\"") != std::string::npos);
        close(fd);
    }
    {
        Client c(s.path);
        c.send(obj({{"type", "hello"}, {"protocol", 2}}));
        CHECK(text(c.until("error").header, "code") == "version" && c.ends());
    }
    {
        Client c(s.path);
        c.hello();
        c.send(obj({{"type", "dance"}}));
        CHECK(text(c.until("error").header, "code") == "unknown_type" && c.settled().empty());
        c.send(obj({{"type", "hello"}, {"protocol", 1}, {"app", ""}}));
        CHECK(text(c.until("error").header, "code") == "protocol" && c.ends());
    }
    Client c(s.path);
    CHECK(length(c.hello(), "pictures") == 1);  // it stayed
    p.send_part(c, 0);
    c.until("result");
    CHECK(p.receive(c));
}

TEST(session_many_connections) {
    TestServer s;
    const TestPicture p("p", 700, 700, 4, 8);
    {
        Ready c(s.path);
        p.send(c);
        c.until("state", "queued");
    }
    for (int i = 0; i < 100; ++i) {
        Client c(s.path);
        if (i % 3 == 0) continue;
        c.hello();
        c.send(get("p", {0, 1, 2, 3}));
        if (i % 3 == 1) c.next();
    }
    const auto until = Clock::now() + milliseconds(kPatience);
    for (bool done = false; !done && Clock::now() < until; std::this_thread::sleep_for(milliseconds(5)))
        done = text(Client(s.path).hello().find("pictures")->as_array()->at(0), "state") == "done";
    Client c(s.path);
    c.hello();
    c.send(get("p", {0, 1, 2, 3}));
    CHECK(p.receive(c) && s.backend.runs == 1);
}

TEST(server_started_twice) {
    TestServer s;
    Client c(s.path);
    c.hello();
    HeldBackend b;
    bool refused = false;
    try {
        Server second(s.path, "", b, {});
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CHECK(refused && c.settled().empty() && !c.ended);  // the client of the first has not noticed
    c.send(load_json());
    c.until("loaded");
    CHECK(c.settled().empty());
}

TEST(server_socket) {
    TempDir dir;
    HeldBackend b;
    const std::string path = (dir.path / "run/s").string();
    const auto refused = [&](const std::string& p) {
        try {
            Server s(p, "", b, {});
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    struct stat st {};
    {
        Server s(path, "", b, {});
        CHECK(lstat(path.c_str(), &st) == 0 && S_ISSOCK(st.st_mode) && (st.st_mode & 0777) == 0600);
        CHECK(lstat((dir.path / "run").c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
        CHECK(refused(path));  // it is alive
    }
    CHECK(lstat(path.c_str(), &st) != 0);
    // a socket file left by a worker that was killed
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::strncpy(a.sun_path, path.c_str(), sizeof a.sun_path - 1);
    CHECK(bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0);
    close(fd);
    CHECK(!refused(path));
    // a file of someone's stays
    std::ofstream(path) << "keep";
    CHECK(refused(path) && std::filesystem::file_size(path) == 4);
    std::filesystem::remove(path);
    chmod((dir.path / "run").c_str(), 0755);
    CHECK(refused(path));
    CHECK(refused("") && refused((dir.path / std::string(200, 'x')).string()));
}

/* ---- the program itself ---- */

namespace {

struct Program {
    pid_t pid = 0;
    int in = -1, out = -1;  // its standard input and output, when asked for
    explicit Program(std::vector<std::string> args, bool pipes = false) {
        int i[2] = {-1, -1}, o[2] = {-1, -1};
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        if (pipes) {
            if (pipe2(i, O_CLOEXEC) != 0 || pipe2(o, O_CLOEXEC) != 0) throw std::runtime_error("pipe");
            posix_spawn_file_actions_adddup2(&fa, i[0], 0);
            posix_spawn_file_actions_adddup2(&fa, o[1], 1);
        }
        args.insert(args.begin(), SRUP_WORKER_PROGRAM);
        std::vector<char*> argv;
        for (std::string& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        if (posix_spawn(&pid, SRUP_WORKER_PROGRAM, &fa, nullptr, argv.data(), environ) != 0)
            throw std::runtime_error("spawn");
        posix_spawn_file_actions_destroy(&fa);
        if (pipes) close(i[0]), close(o[1]);
        in = i[1], out = o[0];
    }
    int wait() {
        int st = 0;
        waitpid(pid, &st, 0);
        pid = 0;
        return WIFEXITED(st) ? WEXITSTATUS(st) : 1000 + WTERMSIG(st);
    }
    ~Program() {
        if (pid) kill(pid, SIGKILL), wait();
    }
};

}  // namespace

TEST(program_serve_and_connect) {
    TempDir dir;
    const std::string path = (dir.path / "s").string();
    Program first({"connect", "--socket", path}, true);  // waits for the server
    std::this_thread::sleep_for(milliseconds(200));
    Program serve({"serve", "--socket", path, "--models", dir.path.string(), "--fake", "--fake-tile-ms", "1",
                   "--max-pictures", "3"});
    const TestPicture p("p", 2100, 900, 2, 8);
    {
        Client c(first.out, first.in);
        CHECK(number(*c.hello().find("limits"), "pictures") == 3);
        c.send(load_json());
        c.until("loaded");
        p.send(c);
        c.until("result");
        CHECK(p.receive(c));
        Program second({"connect", "--socket", path}, true);
        Client d(second.out, second.in);
        CHECK(length(d.hello(), "pictures") == 1);
        CHECK(c.ends() && first.wait() == 0);  // replaced
        d.hang_up();
        CHECK(second.wait() == 0);
    }
    kill(serve.pid, SIGTERM);
    CHECK(serve.wait() == 0 && !std::filesystem::exists(path));
}

TEST(program_stops_while_busy) {
    TempDir dir;
    const std::string path = (dir.path / "s").string();
    Program serve({"serve", "--socket", path, "--fake", "--fake-tile-ms", "600"});
    Program bridge({"connect", "--socket", path}, true);
    Client c(bridge.out, bridge.in);
    c.hello();
    c.send(load_json());
    c.until("loading");
    const TestPicture p("p", 2000, 2000, 4);
    p.send(c);
    c.until("state", "running");
    const auto start = Clock::now();
    kill(serve.pid, SIGTERM);
    CHECK(serve.wait() == 0 && Clock::now() - start < milliseconds(3000));
    CHECK(c.ends() && bridge.wait() == 0);
}

// Tiles keep a picture that takes longer than the limit from counting as stalled.
TEST(program_contact_and_watchdog_files) {
    TempDir dir;
    const std::string path = (dir.path / "s").string(), contact = (dir.path / "contact").string();
    std::ofstream(dir.path / "watchdog") << "no_key\n";
    Program serve({"serve", "--socket", path, "--fake", "--fake-tile-ms", "150", "--stall-seconds", "1",
                   "--contact-file", contact, "--watchdog-file", (dir.path / "watchdog").string()});
    Program bridge({"connect", "--socket", path}, true);
    Client c(bridge.out, bridge.in);
    CHECK(text(c.hello(), "watchdog") == "no_key");
    c.send(load_json());
    TestPicture(  // 16 tiles, 2.4 s
        "p", 1024, 1024, 4)
        .send(c);
    Json st;
    do st = c.until("state").header;
    while (number(st, "tiles_done") < 11);
    CHECK(text(st, "state") == "running" && noted(c, contact));
    c.until("result");
}

TEST(program_arguments) {
    CHECK(Program({"--version"}, true).wait() == 0);
    for (const std::vector<std::string>& a :
         std::vector<std::vector<std::string>>{{},
                                               {"serve"},
                                               {"connect"},
                                               {"serve", "--socket"},
                                               {"serve", "--socket", "x", "--fake", "--max-pictures", "0"},
                                               {"serve", "--socket", "x", "--fake", "--fake-tile-ms", "5x"},
                                               {"serve", "--socket", "x", "--fake", "--stall-seconds", "0"},
                                               {"connect", "--socket", "x", "--fake"},
                                               {"dance"}})
        CHECK(Program(a).wait() == 2);
}
