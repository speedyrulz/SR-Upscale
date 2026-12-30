// The application's RemoteSession against this worker's own code, with the fake engine, over a Unix socket that fails.
#include <algorithm>
#include <condition_variable>
#include <csignal>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "remote_common.h"
#include "server.h"
#include "temp_dir.h"

using namespace remote_test;
using srup::wire::Json;

namespace {

// The fake engine with a binding that is one, counting what it computes.
class CountingBackend : public srup::Backend {
public:
    Json gpu() override { return fake_->gpu(); }
    srup::Status check(const srup::PictureSettings& s, int* tiles) override { return fake_->check(s, tiles); }
    srup::Status load(const srup::LoadSettings& s, srup::Cancel& c, const srup::LoadProgress& p, Json* b) override {
        ++loads;
        const srup::Status st = fake_->load(s, c, p, b);
        *b = real(*b);
        return st;
    }
    void unload(bool lost) override { fake_->unload(lost); }
    srup::Status run(const srup::PictureSettings& s, std::shared_ptr<const uint8_t[]> rgb, srup::Cancel& c,
                     const std::function<void(int)>& on_tile, std::unique_ptr<srup::Rendered>* out) override {
        {
            std::unique_lock lk(m_);
            ++begun;
            told_.wait(lk, [&] { return !hold_ || c.requested(); });
            if (const auto it = fail_.find(s.sha256); it != fail_.end()) {
                const std::string code = it->second;
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));  // the one before is packed by then
                return {code, "as the test wants"};
            }
        }
        const srup::Status st = fake_->run(s, std::move(rgb), c, on_tile, out);
        if (!st.ok()) return st;
        (*out)->binding = real((*out)->binding);
        std::lock_guard lk(m_);
        ++runs_[s.sha256];
        return st;
    }
    int runs(const std::string& sha) {
        std::lock_guard lk(m_);
        return runs_[sha];
    }
    void fail(const std::string& sha, const std::string& code) {
        std::lock_guard lk(m_);
        fail_[sha] = code;
    }
    void hold(bool on) {
        std::lock_guard lk(m_);
        hold_ = on;
        told_.notify_all();
    }
    std::atomic<int> loads{0}, begun{0};

private:
    static Json real(Json b) {
        for (const char* part : {"transformer", "vae"})
            if (const Json* p = b.find(part)) {
                Json with = *p;
                with.set("bytes", 7);
                b.set(part, with);
            }
        return b;
    }
    std::unique_ptr<srup::Backend> fake_ = srup::make_fake_backend(1);
    std::mutex m_;
    std::map<std::string, int> runs_;
    std::map<std::string, std::string> fail_;  // by the pixels' hash: the error's code
    bool hold_ = false;
    std::condition_variable told_;
};

struct Fault {
    int64_t cut_up = -1, cut_down = -1;    // the connection ends after so many bytes
    int64_t flip_up = -1, flip_down = -1;  // a bit of this byte changes
};

class SocketPipe : public RemotePipe {
public:
    SocketPipe(int fd, const Fault& f) : fd_(fd), fault_(f) {}
    ~SocketPipe() override { ::close(fd_); }
    size_t Read(std::span<uint8_t> into) override {
        size_t want = std::min<size_t>(into.size(), 50000);
        if (fault_.cut_down >= 0) want = static_cast<size_t>(std::min<int64_t>(static_cast<int64_t>(want), fault_.cut_down - down_));
        const ssize_t n = want == 0 ? 0 : ::recv(fd_, into.data(), want, 0);
        if (n <= 0) {
            Close();
            return 0;
        }
        flip(into.data(), n, down_, fault_.flip_down);
        down_ += n;
        return static_cast<size_t>(n);
    }
    bool Write(std::span<const uint8_t> bytes) override {
        size_t n = bytes.size();
        if (fault_.cut_up >= 0) n = static_cast<size_t>(std::min<int64_t>(static_cast<int64_t>(n), fault_.cut_up - up_));
        std::vector<uint8_t> v(bytes.begin(), bytes.begin() + static_cast<ptrdiff_t>(n));
        flip(v.data(), static_cast<int64_t>(n), up_, fault_.flip_up);
        up_ += static_cast<int64_t>(n);
        for (size_t at = 0; at < n;) {
            const ssize_t put = ::send(fd_, v.data() + at, n - at, MSG_NOSIGNAL);
            if (put <= 0) return false;
            at += static_cast<size_t>(put);
        }
        if (n == bytes.size()) return true;
        Close();
        return false;
    }
    void Close() override { ::shutdown(fd_, SHUT_RDWR); }
    std::string Problem() override { return "the socket ended"; }

private:
    static void flip(uint8_t* p, int64_t n, int64_t at, int64_t where) {
        if (where >= at && where < at + n) p[where - at] ^= 4;
    }
    const int fd_;
    const Fault fault_;
    int64_t up_ = 0, down_ = 0;  // each used by one thread
};

// The worker, which can end and start again, and the way to it.
class Machine : public RemoteLink {
public:
    Machine() { start(); }
    ~Machine() override {
        stop();
        if (line_ >= 0) ::close(line_);
    }
    void start() {
        std::lock_guard lk(m_);
        server_ = std::make_unique<srup::Server>(path_, (dir_.path / "contact").string(), backend, srup::WorkerLimits{});
        thread_ = std::thread([s = server_.get()] { s->run(); });
    }
    void stop() {
        std::lock_guard lk(m_);
        server_->stop();
        thread_.join();
        server_.reset();
    }
    std::unique_ptr<RemotePipe> Connect(const VastStop&) override {
        ++connections;
        if (away) return nullptr;
        const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        sockaddr_un a{};
        a.sun_family = AF_UNIX;
        std::strncpy(a.sun_path, path_.c_str(), sizeof a.sun_path - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
            ::close(fd);
            return nullptr;
        }
        std::lock_guard lk(faults_m_);
        if (line_ >= 0) ::close(line_);
        line_ = ::dup(fd);
        return std::make_unique<SocketPipe>(fd, fault ? fault(connections) : Fault{});
    }
    Failure LastFailure() override { return Failure::NotReady; }
    std::string LastProblem() override { return "no worker"; }
    void drop() {
        std::lock_guard lk(faults_m_);
        ::shutdown(line_, SHUT_RDWR);
    }
    void set_fault(std::function<Fault(int)> f) {
        std::lock_guard lk(faults_m_);
        fault = std::move(f);
        connections = 0;
    }

    CountingBackend backend;
    std::atomic<int> connections{0};
    std::atomic<bool> away{false};  // nobody answers

private:
    std::function<Fault(int)> fault;
    int line_ = -1;  // of the latest connection, for `drop`
    TempDir dir_;
    const std::string path_ = (dir_.path / "s").string();
    std::mutex m_, faults_m_;
    std::unique_ptr<srup::Server> server_;
    std::thread thread_;
};

std::vector<Sample> batch(int number) {
    return {{70, 50, 1, 4, number}, {64, 90, 2, 8, number + 1, false}, {90, 40, 4, 0, number + 2}, {61, 33, 2, 4, number + 3}};
}

}  // namespace

TEST(remote_batch) {
    Machine machine;
    FastClock clock(5);
    RemoteSession session(machine, {}, {}, &clock);
    Owner o(session);
    std::vector<Sample> all = batch(100);
    all.push_back({2100, 2060, 1, 4, 200});
    all.push_back({2050, 1100, 2, 8, 201, false});
    all.push_back({2100, 60, 2, 0, 202, true, 98});
    for (const Sample& s : all) o.add(s);
    CHECK(o.run() && o.all_done() && o.lost == 0);
    for (const Sample& s : all) CHECK(machine.backend.runs(s.sha()) == 1);
    CHECK(machine.backend.loads == 1);
}

// Two pictures fail and the third succeeds while the connection is lost: that one is not lost with them.
TEST(remote_failures_while_away) {
    for (const char* code : {"out_of_memory", "device_lost"}) {
        const bool lost = std::string(code) == "device_lost";
        Machine machine;
        FastClock clock(20);
        RemoteSession session(machine, {}, {}, &clock);
        Owner o(session);
        const std::vector<Sample> all = batch(1);
        // The card is lost after the good one: before it, that one would be lost too.
        const size_t good = lost ? 0 : 2;
        for (size_t i = 0; i < 3; ++i)
            if (i != good) machine.backend.fail(all[i].sha(), code);
        machine.backend.hold(true);
        for (size_t i = 0; i < 3; ++i) o.add(all[i]);
        // the first runs, the others wait for it
        std::set<uint64_t> queued;
        CHECK(o.until([&] {
            if (o.last.kind == Kind::Queued || o.last.kind == Kind::Running) queued.insert(o.last.picture);
            return queued.size() == 3 && machine.backend.begun == 1;
        }));
        machine.away = true;
        machine.drop();
        CHECK(o.until([&] { return o.lost == 1; }));
        machine.backend.hold(false);
        CHECK(o.until([&] { return machine.backend.runs(all[good].sha()) == 1 && machine.backend.begun >= (lost ? 2 : 3); }));
        o.until([] { return false; }, 400);  // all is over there
        machine.away = false;
        const bool right = o.run() && o.done == std::set<uint64_t>{good + 1} && o.wrong == 0 && o.late == 0;
        if (!right) o.say(code);
        CHECK(right);
        if (lost) CHECK(o.ended.end == RemoteEnd::DeviceLost);
        else CHECK(o.failed.size() == 2 && !o.until([&] { return o.ended.kind == Kind::Ended; }, 200));
    }
}

// One worker all the time, so each session also finds what the one before has left.
TEST(remote_cut) {
    Machine machine;
    int number = 1000;
    for (const bool up : {true, false}) {
        int64_t whole = 0;
        int runs = 0;
        for (int64_t cut = -1; cut < whole; cut += cut < 0 ? 1 : cut < 1500 ? 83 : 997) {
            machine.set_fault([&](int connection) {
                Fault f;
                if (connection == 1) (up ? f.cut_up : f.cut_down) = cut;
                return f;
            });
            FastClock clock(400);
            RemoteOptions options;
            options.inFlight = 1 + runs % 5;
            RemoteSession session(machine, {}, options, &clock);
            Owner o(session);
            o.store = runs % 3 != 0;  // sometimes everything is left there
            const std::vector<Sample> all = batch(number += 10);
            for (const Sample& s : all) {
                const uint64_t id = o.add(s);
                if (!o.store) {
                    CHECK(o.until([&] { return o.done.count(id) != 0; }));
                    if (id < 4) session.Stored(id);
                }
            }
            const bool good = o.run() && o.all_done();
            if (cut < 0) whole = static_cast<int64_t>(up ? session.Traffic().sent : session.Traffic().received);
            bool once = true;
            for (const Sample& s : all) once = once && machine.backend.runs(s.sha()) == 1;
            if (!good || !once) std::printf("  cut %s after %lld\n", up ? "up" : "down", static_cast<long long>(cut)), o.say("cut");
            CHECK(good && once);
            ++runs;
        }
        CHECK(runs > 30);
    }
}

// The worker ends at any moment. What it had finished and not handed over is computed again, the rest once.
TEST(remote_worker_restarts) {
    for (int wait = 0; wait < 60; wait += 3) {
        Machine machine;
        FastClock clock(200);
        RemoteSession session(machine, {}, {}, &clock);
        Owner o(session);
        const std::vector<Sample> all = batch(1);
        for (const Sample& s : all) o.add(s);
        o.until([] { return false; }, wait);
        machine.stop();
        o.until([] { return false; }, 5);
        machine.start();
        const bool good = o.run() && o.all_done();
        if (!good) o.say("restart");
        CHECK(good);
        for (const Sample& s : all) CHECK(machine.backend.runs(s.sha()) <= 2);
    }
}

// Everything at once, at random: lines that end or damage a bit, a worker that starts again now and then, pictures added,
// cancelled, stored late. Whatever ends as done is right; without damage and restarts nothing is computed twice.
TEST(remote_random_faults) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(12);
    int rounds = 0, pictures = 0, ended = 0;
    for (unsigned seed = 1; std::chrono::steady_clock::now() < end; ++seed) {
        ++rounds;
        std::mt19937 rng(seed);
        const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
        const bool damage = pick(3) == 0, restarts = pick(3) == 0;
        Machine machine;
        std::mt19937 line(seed * 7);
        machine.set_fault([&](int connection) {
            Fault f;
            if (connection > 12) return f;
            const auto bytes = [&] { return static_cast<int64_t>(line() % (line() % 2 ? 60000 : 800)); };
            if (line() % 2) f.cut_down = bytes();
            if (line() % 2) f.cut_up = bytes();
            if (damage && line() % 3 == 0) f.flip_down = 8 + bytes();
            if (damage && line() % 3 == 0) f.flip_up = 8 + bytes();
            return f;
        });
        FastClock clock(400);
        RemoteOptions options;
        options.inFlight = 1 + pick(6);
        RemoteSession session(machine, {}, options, &clock);
        Owner o(session);
        o.store = false;
        std::vector<Sample> all;
        std::set<uint64_t> waiting;
        const int count = 4 + pick(8);
        int restarted = 0;
        bool good = true;
        const auto patience = std::chrono::steady_clock::now() + std::chrono::milliseconds(kPatienceMs);
        while (static_cast<int>(all.size()) < count || !o.settled() || !waiting.empty()) {
            if (static_cast<int>(all.size()) < count && pick(3) == 0) {
                Sample s{1 + pick(150), 1 + pick(150), 1 << pick(3), 4 * pick(3), static_cast<int>(rng() % 100000), pick(2) == 0};
                o.add(s);
                all.push_back(s);
            }
            const size_t before = o.done.size();
            const bool more = o.step(5);
            if (o.done.size() > before) waiting.insert(o.last.picture);
            if (!waiting.empty() && pick(3) == 0) {
                session.Stored(*waiting.begin());
                waiting.erase(waiting.begin());
            }
            if (!o.samples.empty() && pick(60) == 0) {
                const uint64_t id = o.samples.begin()->first;
                session.Cancel(id);
                o.forget(id), o.done.erase(id), o.failed.erase(id), waiting.erase(id);
            }
            if (restarts && restarted < 2 && pick(40) == 0) {
                machine.stop(), machine.start();
                ++restarted;
            }
            if (o.ended.kind == Kind::Ended && !more) break;
            if (std::chrono::steady_clock::now() > patience) {
                good = false;
                break;
            }
        }
        good = good && o.wrong == 0 && o.late == 0;
        if (!damage && !restarts) {
            good = good && o.ended.kind == Kind::None && o.failed.empty();
            for (const Sample& s : all) good = good && machine.backend.runs(s.sha()) <= 1;
        }
        if (!good) std::printf("  seed %u, damage %d, restarts %d\n", seed, damage, restarted), o.say("random");
        CHECK(good);
        pictures += static_cast<int>(o.done.size());
        ended += o.ended.kind == Kind::Ended;
    }
    std::printf("  %d rounds, %d pictures, %d ended early\n", rounds, pictures, ended);
    CHECK(pictures > rounds);
}
