// The run controller (src/app/RemoteRun.h) with the real vast.ai client and the real session, against a made-up vast.ai
// (vast_fake.h) whose machines have a made-up worker in memory. Time passes some hundred times faster.
#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "../../src/app/RemotePlan.h"
#include "../../src/app/RemoteRun.h"
#include "../../src/worker/tests/remote_common.h"
#include "../../src/worker/wire_frame.h"
#include "vast_fake.h"

using namespace srup_app;
using remote_test::FastClock;
using remote_test::Sample;
using vast_fake::Fault;
namespace fs = std::filesystem;
namespace wire = srup::wire;
using wire::Json;
using Kind = RunEvent::Kind;
using Failure = RemoteLink::Failure;

namespace
{
    constexpr double kModelBytes = 4e9;
    constexpr double kImage = 0.22e9;

    void RealSleep(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

    // ---- the machine's worker

    struct Wire // one connection
    {
        std::mutex m;
        std::condition_variable cv;
        std::string up, down;
        bool closed = false;

        void Close()
        {
            std::lock_guard lock(m);
            closed = true;
            cv.notify_all();
        }
        bool Put(std::string& to, char const* data, size_t n)
        {
            std::lock_guard lock(m);
            if (closed) return false;
            to.append(data, n);
            cv.notify_all();
            return true;
        }
        size_t Take(std::string& from, uint8_t* into, size_t most)
        {
            std::unique_lock lock(m);
            cv.wait(lock, [&] { return closed || !from.empty(); });
            if (closed) return 0;
            size_t const n = std::min(most, from.size());
            std::copy_n(from.begin(), n, into);
            from.erase(0, n);
            return n;
        }
    };

    class WirePipe : public RemotePipe
    {
    public:
        explicit WirePipe(std::shared_ptr<Wire> w) : m_wire(std::move(w)) {}
        ~WirePipe() override { m_wire->Close(); }
        size_t Read(std::span<uint8_t> into) override { return m_wire->Take(m_wire->down, into.data(), into.size()); }
        bool Write(std::span<uint8_t const> b) override { return m_wire->Put(m_wire->up, reinterpret_cast<char const*>(b.data()), b.size()); }
        void Close() override { m_wire->Close(); }
        std::string Problem() override { return "the line ended"; }

    private:
        std::shared_ptr<Wire> m_wire;
    };

    Json Object(std::initializer_list<std::pair<char const*, Json>> fields)
    {
        Json j = Json::object();
        for (auto const& [k, v] : fields) j.set(k, v);
        return j;
    }
    std::string Text(Json const& j, char const* key)
    {
        Json const* v = j.find(key);
        return v && v->as_string() ? *v->as_string() : std::string();
    }
    int Number(Json const& j, char const* key)
    {
        Json const* v = j.find(key);
        return v ? static_cast<int>(v->as_int().value_or(-1)) : -1;
    }

    class Worker
    {
    public:
        // What the tests change, before the machine is reached or with `m` held.
        Failure failure = Failure::None; // instead of a connection
        std::string problem = "nobody there"; // with it
        std::string loadError, watchdog = "ok";
        int protocol = 1;
        bool holdLoad = false, holdWork = false, holdParts = false;
        int64_t tileMs = 2000;
        int tiles = 2;
        std::function<std::string(int nth)> error; // of the nth picture computed
        bool cut = false;                // no new connection for now
        int64_t warmMs = 0;              // the first picture takes longer by this
        double secondsFactor = 1;        // of what it says a picture took, as pictures overlap
        int64_t trickleMs = 0;           // between each 8 KiB of a result
        std::atomic<bool> flood{false};  // reports without end instead of computing

        std::mutex m;
        std::condition_variable cv;
        std::map<std::string, int> computed; // by the pixels' hash
        int begun = 0, acks = 0;
        double bytesIn = 0, bytesOut = 0; // what vast.ai would count
        bool dead = false;

        explicit Worker(FastClock& clock) : m_clock(clock), m_computer([this] { Compute(); }) {}
        ~Worker()
        {
            Die();
            m_computer.join();
            for (std::thread& t : m_threads) t.join();
        }
        void Die()
        {
            m_dying = true;
            std::lock_guard lock(m);
            dead = true;
            Drop();
            cv.notify_all();
        }
        void Drop() // m held
        {
            if (m_now) m_now->Close();
        }
        void Restart() // m held
        {
            m_boot += "x";
            m_pictures.clear(), m_queue.clear();
            m_loaded = false;
            Drop();
            cv.notify_all();
        }
        std::unique_ptr<RemotePipe> Connect()
        {
            std::lock_guard lock(m);
            if (dead || cut || failure != Failure::None) return nullptr;
            Drop();
            auto w = m_now = std::make_shared<Wire>();
            m_greeted = false;
            m_threads.emplace_back([this, w] { Serve(w); });
            return std::make_unique<WirePipe>(w);
        }

    private:
        struct Picture
        {
            Json header;
            int w = 0, h = 0, scale = 0, low = 0, tiles = 0;
            std::vector<uint8_t> rgb;
            std::string state = "receiving", code;
            std::vector<uint8_t> result;
            int64_t hiBytes = 0;
            double seconds = 0;
        };

        static Json Binding()
        {
            std::string const print = "sha256:" + std::string(64, 'a');
            return Object({{"engine", "1.2.3"},
                           {"transformer", Object({{"name", "t"}, {"fingerprint", print}, {"bytes", 5}, {"generation", "B"}, {"variant", "4B"}, {"precision", "int8-convrot"}})},
                           {"vae", Object({{"name", "v"}, {"fingerprint", print}, {"bytes", 6}, {"layout", "bfl"}, {"precision", "fp16"}})},
                           {"int8_path", "fused"}, {"timestep", 0.25}, {"attention", "flash2"}});
        }
        // Nothing before the answer to `hello`, as the real worker: a picture's state would come before `welcome`, which tells it.
        void Say(Json const& header, std::vector<uint8_t> const& data = {})
        {
            if (!m_greeted) return;
            std::string bytes = wire::frame_head(header, data.size());
            bytes.append(data.begin(), data.end());
            size_t const step = trickleMs > 0 && bytes.size() > 8192 ? 8192 : bytes.size();
            for (size_t at = 0; at < bytes.size() && !m_dying && m_now; at += step)
            {
                size_t const n = std::min(step, bytes.size() - at);
                if (!m_now->Put(m_now->down, bytes.data() + at, n)) return;
                bytesOut += static_cast<double>(n);
                if (step < bytes.size()) m_clock.Sleep(trickleMs);
            }
        }
        Json State(std::string const& id, Picture const& p, char const* type = "state")
        {
            Json j = Object({{"type", type}, {"id", id}, {"state", p.state}, {"tiles", tiles}, {"tiles_done", p.tiles}});
            if (p.state == "receiving")
            {
                Json missing = Json::array();
                missing.add(0);
                j.set("missing", missing);
            }
            if (p.state == "failed") j.set("code", p.code), j.set("message", "because");
            if (p.state == "done")
            {
                j.set("width", p.w * p.scale), j.set("height", p.h * p.scale), j.set("parts", 1), j.set("low_bits", p.low);
                j.set("seconds", p.seconds), j.set("binding", Binding());
            }
            return j;
        }
        void SayPart(std::string const& id, Picture const& p)
        {
            if (holdParts) return;
            Say(Object({{"type", "result_part"}, {"id", id}, {"index", 0}, {"codec", "raw"}, {"hi_bytes", p.hiBytes},
                        {"sha256", wire::sha256_hex(p.result.data(), p.result.size())}}), p.result);
        }
        void Compute()
        {
            std::unique_lock lock(m);
            for (;;)
            {
                cv.wait(lock, [&] { return dead || (!m_queue.empty() && m_loaded && !holdWork); });
                if (dead) return;
                std::string const id = m_queue.front();
                m_queue.pop_front();
                if (!m_pictures.count(id)) continue;
                for (int n = 1; flood && !dead; ++n)
                {
                    for (auto const& [name, p] : m_pictures)
                        Say(Object({{"type", "state"}, {"id", name}, {"state", "running"}, {"tiles", 1000000}, {"tiles_done", n}}));
                    lock.unlock();
                    RealSleep(1);
                    lock.lock();
                }
                int const nth = ++begun;
                std::string const boot = m_boot;
                bool there = true;
                int64_t const begin = m_clock.NowMs();
                for (int tile = 0; there && tile <= tiles; ++tile)
                {
                    Picture& p = m_pictures[id];
                    p.state = "running", p.tiles = tile;
                    Say(State(id, p));
                    if (tile == tiles) break;
                    // In steps, so that a slow test ends soon.
                    for (int64_t const end = m_clock.NowMs() + tileMs + (nth == 1 && tile == 0 ? warmMs : 0); there && m_clock.NowMs() < end;)
                    {
                        lock.unlock();
                        m_clock.Sleep(std::min<int64_t>(end - m_clock.NowMs(), 2000));
                        lock.lock();
                        there = !dead && m_boot == boot && m_pictures.count(id);
                    }
                }
                if (!there) continue;
                Picture& p = m_pictures[id];
                if (std::string const code = error ? error(nth) : std::string(); !code.empty())
                {
                    p.state = "failed", p.code = code;
                    Say(State(id, p));
                    continue;
                }
                ++computed[Text(p.header, "sha256")];
                std::vector<float> v;
                for (int y = 0; y < p.h * p.scale; ++y)
                    for (int x = 0; x < p.w * p.scale; ++x)
                        for (int c = 0; c < 3; ++c)
                            v.push_back((static_cast<float>(p.rgb[static_cast<size_t>(3 * (y / p.scale * p.w + x / p.scale) + c)]) + 0.25f) / 255.0f);
                std::vector<uint8_t> low(wire::low_bytes(v.size(), p.low));
                p.result.resize(v.size());
                wire::to_fixed(v.data(), v.size(), p.low, p.result.data(), low.data());
                p.hiBytes = static_cast<int64_t>(p.result.size());
                p.result.insert(p.result.end(), low.begin(), low.end());
                p.state = "done", p.seconds = secondsFactor * static_cast<double>(m_clock.NowMs() - begin) / 1000;
                Say(State(id, p));
                Say(State(id, p, "result"));
                SayPart(id, p);
            }
        }
        void Serve(std::shared_ptr<Wire> const& w)
        {
            std::string const greeting(wire::kGreeting);
            w->Put(w->down, greeting.data(), greeting.size());
            wire::FrameReader reader;
            std::vector<uint8_t> buffer(100000);
            while (size_t const n = w->Take(w->up, buffer.data(), buffer.size()))
            {
                {
                    std::lock_guard lock(m);
                    bytesIn += static_cast<double>(n);
                }
                std::span<uint8_t const> in(buffer.data(), n);
                while (reader.feed(in) == wire::FrameReader::Status::Frame)
                {
                    std::unique_lock lock(m);
                    if (m_now != w || dead) return;
                    Take(reader.frame(), lock);
                }
            }
        }
        void Take(wire::Frame& f, std::unique_lock<std::mutex>& lock)
        {
            Json const& h = f.header;
            std::string const id = Text(h, "id");
            if (f.type == "hello")
            {
                m_greeted = true;
                Json list = Json::array();
                for (auto const& [name, p] : m_pictures) list.add(State(name, p));
                Say(Object({{"type", "welcome"}, {"protocol", protocol}, {"worker", "0"}, {"api", 8}, {"boot", m_boot}, {"watchdog", watchdog}, {"gpu", Json()},
                            {"limits", Object({{"pictures", 8}, {"pixels_in", 100000000}, {"pixels_out", 400000000}})}, {"loaded", m_loaded ? m_settings : Json()}, {"pictures", list}}));
            }
            else if (f.type == "load")
            {
                auto const settings = [&](Json j) {
                    for (char const* key : {"model", "vae", "vae_precision", "int8_path"}) j.set(key, Text(h, key));
                    return j;
                };
                if (!m_loaded)
                {
                    Say(Object({{"type", "loading"}, {"stage", "download"}, {"file", "t"}, {"done", 0}, {"total", static_cast<int64_t>(kModelBytes)}}));
                    if (!m_downloaded) bytesIn += kModelBytes;
                    m_downloaded = true;
                    if (!loadError.empty()) return Say(Object({{"type", "error"}, {"code", loadError}, {"message", "because"}}));
                    auto const mine = m_now;
                    while (holdLoad && !dead && m_now == mine) cv.wait_for(lock, std::chrono::milliseconds(5));
                    if (dead || m_now != mine) return;
                    m_loaded = true;
                    m_settings = settings(Json::object());
                    cv.notify_all();
                }
                Say(settings(Object({{"type", "loaded"}, {"binding", Binding()}})));
            }
            else if (f.type == "picture")
            {
                Picture& p = m_pictures[id];
                if (p.w == 0)
                {
                    p.header = h;
                    p.w = Number(h, "width"), p.h = Number(h, "height"), p.scale = Number(h, "scale"), p.low = Number(h, "low_bits");
                }
                Say(State(id, p));
            }
            else if (f.type == "picture_part")
            {
                auto const it = m_pictures.find(id);
                if (it == m_pictures.end() || it->second.state != "receiving") return;
                it->second.rgb = f.data;
                it->second.state = "queued";
                Say(State(id, it->second));
                m_queue.push_back(id);
                cv.notify_all();
            }
            else if (f.type == "get" && m_pictures.count(id)) SayPart(id, m_pictures[id]);
            else if (f.type == "ack" || (f.type == "cancel" && !id.empty())) acks += f.type == "ack", m_pictures.erase(id);
            else if (f.type == "cancel") m_pictures.clear();
            else if (f.type == "ping") Say(Object({{"type", "pong"}, {"n", Number(h, "n")}}));
        }

        FastClock& m_clock;
        std::shared_ptr<Wire> m_now;
        std::map<std::string, Picture> m_pictures;
        std::deque<std::string> m_queue;
        std::string m_boot = "b";
        bool m_greeted = false; // on this line
        bool m_loaded = false, m_downloaded = false;
        Json m_settings;
        std::atomic<bool> m_dying{false};
        std::vector<std::thread> m_threads;
        std::thread m_computer;
    };

    class WorkerLink : public RemoteLink
    {
    public:
        explicit WorkerLink(std::shared_ptr<Worker> w) : m_worker(std::move(w)) {}
        std::unique_ptr<RemotePipe> Connect(VastStop const&) override { return m_worker->Connect(); }
        Failure LastFailure() override
        {
            std::lock_guard lock(m_worker->m);
            return m_worker->failure == Failure::None ? Failure::NotReady : m_worker->failure;
        }
        std::string LastProblem() override
        {
            std::lock_guard lock(m_worker->m);
            return m_worker->problem;
        }

    private:
        std::shared_ptr<Worker> m_worker;
    };

    // ---- vast.ai, and all that was rented there

    struct World
    {
        struct Rental
        {
            std::string label;
            int64_t id, machine, from, to = 0; // to: gone
            double price;
            std::shared_ptr<Worker> worker;
        };

        explicit World(int faster = 400) : speed(faster), clock(faster)
        {
            vast.runDelay = 0;
            for (int i = 0; i < 4; ++i)
            {
                VastOffer o;
                o.id = 10 + i, o.machine = 100 + i, o.perHour = 0.10 + 0.01 * i, o.diskGb = 30;
                o.downPerGb = 0.005, o.upPerGb = 0.01;
                o.estimate.cost = 0.05, o.estimate.seconds = 600, o.estimate.tileSeconds = 2;
                vast.asks[o.id] = {o.machine, o.perHour};
                offers.push_back(o);
            }
        }

        int const speed;
        FastClock clock;
        std::vector<VastOffer> offers;
        std::mutex m; // of all that follows
        vast_fake::FakeClock fake;
        vast_fake::FakeVast vast{fake};
        vast_fake::FakeVast stranger{fake}; // another account
        bool strangersKey = false;          // the key is that one's
        std::map<std::string, VastEntry> stored;
        std::vector<Rental> rentals;
        std::function<void(Worker&, int nth)> onRent;
        std::function<void(std::string const& method, std::string const& path)> onCall; // may throw
        double credit = 12.5;
        bool secret = false;  // the key may not read the account
        bool offline = false; // no request leaves
        std::atomic<bool> hang{false}; // every request waits until it is told to stop, or for half a minute
        std::atomic<bool> busy{false};
        std::atomic<int> atOnce{0}, keys{0}, calls{0};

        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop)
        {
            if (busy.exchange(true)) ++atOnce;
            struct Free
            {
                std::atomic<bool>& b;
                ~Free() { b = false; }
            } const free{busy};
            ++calls;
            for (int64_t const end = clock.NowMs() + 30000; hang && !stop && clock.NowMs() < end;) RealSleep(1);
            if (hang) return {VastReply::State::Unknown, 0, {}, "timeout"};
            RealSleep(1);
            std::lock_guard lock(m);
            fake.ms = clock.NowMs();
            if (onCall) onCall(method, path);
            if (offline) return {VastReply::State::NotSent, 0, {}, "no route"};
            if (secret && path.find("/users/") != std::string::npos) return {VastReply::State::Answered, 403, R"({"success":false,"error":"forbidden"})", {}};
            if (path.find("/users/") != std::string::npos) return {VastReply::State::Answered, 200, "{\"credit\":" + std::to_string(credit) + "}", {}};
            VastReply r = (strangersKey ? stranger : vast).Call(method, path, body, stop);
            Note();
            return r;
        }
        std::string Mark()
        {
            std::lock_guard lock(m);
            return (strangersKey ? stranger : vast).mark;
        }
        void Note() // m held
        {
            for (auto const& [id, machine] : vast.machines)
                if (id != vast_fake::kForeignId && std::none_of(rentals.begin(), rentals.end(), [&](Rental const& r) { return r.id == id; }))
                {
                    rentals.push_back({machine.label, id, machine.machine, clock.NowMs(), 0, machine.price, std::make_shared<Worker>(clock)});
                    if (onRent) onRent(*rentals.back().worker, static_cast<int>(rentals.size()));
                }
            for (Rental& r : rentals)
            {
                auto const it = vast.machines.find(r.id);
                if (r.to == 0 && (it == vast.machines.end() || it->second.goneAt <= fake.ms)) r.to = clock.NowMs(), r.worker->Die();
            }
        }
        // The host takes the machine away.
        void TakeAway()
        {
            std::lock_guard lock(m);
            fake.ms = clock.NowMs();
            for (Rental& r : rentals) vast.machines.erase(r.id);
            Note();
        }
        std::shared_ptr<Worker> Last()
        {
            std::lock_guard lock(m);
            return rentals.empty() ? nullptr : rentals.back().worker;
        }
        size_t Rented()
        {
            std::lock_guard lock(m);
            return rentals.size();
        }
        int Running()
        {
            std::lock_guard lock(m);
            fake.ms = clock.NowMs();
            return vast.Ours();
        }
        double RealCost()
        {
            std::lock_guard lock(m);
            double cost = 0;
            for (Rental const& r : rentals)
            {
                std::lock_guard other(r.worker->m);
                cost += static_cast<double>((r.to ? r.to : clock.NowMs()) - r.from) / 3600000 * r.price + 0.005 * (kImage + r.worker->bytesIn) / 1e9 +
                        0.01 * r.worker->bytesOut / 1e9;
            }
            return cost;
        }
        std::map<std::string, VastEntry> Stored()
        {
            std::lock_guard lock(m);
            return stored;
        }
    };

    struct Transport : VastTransport
    {
        explicit Transport(World& w) : world(w) {}
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override
        {
            return world.Call(method, path, body, stop);
        }
        std::string KeyMark() const override { return world.Mark(); }
        World& world;
    };

    struct Journal : vast_fake::MemoryJournal
    {
        explicit Journal(World& w) : MemoryJournal(w.stored), world(w) {}
        VastError Open() override
        {
            VastError e;
            if (inUse) e.kind = VastError::Kind::InUse;
            return e;
        }
        std::atomic<bool> inUse{false}; // by another copy of the application
        bool Entries(std::vector<VastEntry>& out) override
        {
            std::lock_guard lock(world.m);
            return MemoryJournal::Entries(out);
        }
        bool Save(VastEntry const& e) override
        {
            std::lock_guard lock(world.m);
            return MemoryJournal::Save(e);
        }
        bool Close(std::string const& label) override
        {
            std::lock_guard lock(world.m);
            return MemoryJournal::Close(label);
        }
        World& world;
    };

    RunHost Host(World& w)
    {
        RunHost h;
        h.transport = [&w] { return std::make_unique<Transport>(w); };
        h.ssh = [&w](std::string&) {
            ++w.keys;
            return RunSsh{vast_fake::kSshKey, [&w](std::vector<VastSsh> const& to) -> std::unique_ptr<RemoteLink> {
                              if (to.empty()) return nullptr;
                              return std::make_unique<WorkerLink>(w.Last());
                          }};
        };
        h.journal = std::make_shared<Journal>(w);
        h.clock = &w.clock;
        // What only a dead line should reach is half a second of real time at least: a wait of Windows is late by up to 16 ms,
        // and a busy computer by far more.
        int64_t const real = 500 * w.speed;
        h.session.deadMs = std::max(h.session.deadMs, real), h.session.pingMs = h.session.deadMs / 4;
        h.session.firstMs = h.session.reconnectMs = std::max(h.session.firstMs, real * 3 / 5);
        h.session.salvageMs = std::max(h.session.salvageMs, real), h.session.noProgressMs = std::max(h.session.noProgressMs, 2 * real);
        return h;
    }

    // ---- the owner: what the user interface will do

    struct Owner
    {
        World& world;
        RemoteRun run;
        std::map<uint64_t, Sample> samples;
        std::map<uint64_t, std::vector<Kind>> last; // the last events of each picture: there must be one
        std::map<uint64_t, RunProblem> problems;
        std::map<Kind, int> seen;
        std::vector<RunEvent> others, ended, interrupted;
        int wrong = 0;
        std::function<void(uint64_t)> save = [this](uint64_t id) { Saved(id); };

        std::map<uint64_t, RunTicket> tickets;
        void Saved(uint64_t id) { run.Saved(tickets[id]); }
        void SaveFailed(uint64_t id) { run.SaveFailed(tickets[id]); }

        explicit Owner(World& w, RunHost h) : world(w), run(std::move(h)) {}
        explicit Owner(World& w) : Owner(w, Host(w)) {}

        RunPicture Picture(uint64_t id)
        {
            Sample const s{20 + static_cast<int>(id % 7), 15 + static_cast<int>(id % 5), 1 + static_cast<int>(id % 2), 4, static_cast<int>(id), false};
            samples[id] = s;
            RunPicture p;
            p.id = id, p.tiles = 2, p.picture = s.picture();
            return p;
        }
        RunRequest Request(int pictures)
        {
            RunRequest r;
            r.offers = world.offers;
            r.confirmedPerHour = 0.2, r.confirmedTotal = 1;
            r.image = vast_fake::kImage;
            r.modelBytes = kModelBytes;
            for (int i = 1; i <= pictures; ++i) r.pictures.push_back(Picture(static_cast<uint64_t>(i)));
            return r;
        }
        bool Step(int ms = 5)
        {
            RunEvent e;
            if (!run.Next(e, ms)) return false;
            ++seen[e.kind];
            if (e.kind == Kind::Done || e.kind == Kind::Failed || e.kind == Kind::NotDone) last[e.picture].push_back(e.kind), problems[e.picture] = e.problem;
            if (e.kind == Kind::Done)
            {
                if (!samples[e.picture].right(e.result)) ++wrong;
                tickets[e.picture] = e.ticket;
                save(e.picture);
            }
            else if (e.kind == Kind::Ended) ended.push_back(std::move(e));
            else if (e.kind >= Kind::KeyTested && e.kind <= Kind::Destroyed) others.push_back(std::move(e));
            else if (e.kind == Kind::Watchdog) others.push_back(std::move(e));
            else if (e.kind == Kind::Interrupted) interrupted.push_back(std::move(e));
            return true;
        }
        template <typename F>
        bool Until(F&& enough, int ms = remote_test::kPatienceMs)
        {
            auto const end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
            while (!enough())
            {
                Step();
                if (std::chrono::steady_clock::now() > end) return false;
            }
            return true;
        }
        bool UntilPhase(RunPhase p)
        {
            return Until([&] { return run.State().phase == p || !ended.empty(); }) && ended.empty();
        }
        bool Finish(size_t times = 1)
        {
            bool const good = Until([&] { return ended.size() >= times; });
            while (Step(0)) {}
            return good;
        }
        size_t Count(Kind k) const
        {
            return static_cast<size_t>(std::count_if(last.begin(), last.end(), [&](auto const& l) { return l.second.front() == k; }));
        }
        RunError End() const { return ended.empty() ? RunError::Internal : ended.back().problem.kind; }
        // What must hold after every run, however it went.
        bool Sound(double slackSeconds = 90)
        {
            RunState const s = run.State();
            bool good = wrong == 0 && last.size() == samples.size() && world.atOnce == 0 && ended.size() == 1;
            for (auto const& [id, kinds] : last) good = good && kinds.size() == 1 && samples.count(id);
            bool const some = world.Running() > 0;
            {
                std::lock_guard lock(world.m);
                good = good && world.vast.second == 0 && world.vast.maxOurs <= 1 && world.vast.foreignDeletes == 0;
                for (auto const& [id, machine] : world.vast.machines)
                    if (id != vast_fake::kForeignId) good = good && world.stored.count(machine.label);
            }
            good = good && !(some && s.unsettled.empty() && !ended.empty() && ended[0].confirmed);
            double const real = world.RealCost();
            if (!some) good = good && s.cost >= real - 1e-9 && s.cost <= real + slackSeconds * 0.2 / 3600 * std::max<double>(1, s.machines) + 0.021;
            if (!good)
                std::printf("  unsound: wrong %d, pictures %zu of %zu, at once %d, ended %zu (%d '%s' confirmed %d), running %d, second %d, unsettled %zu, cost %.5f real %.5f\n",
                            wrong, last.size(), samples.size(), world.atOnce.load(), ended.size(), static_cast<int>(End()),
                            ended.empty() ? "" : ended[0].problem.text.c_str(), !ended.empty() && ended[0].confirmed, some, world.vast.second, s.unsettled.size(), s.cost, real);
            return good;
        }
    };
}

TEST(run_everything_goes_well)
{
    World w;
    RunHost h = Host(w);
    std::atomic<int> notified{0};
    h.notify = [&] { ++notified; };
    Owner o(w, h);
    RunRequest r = o.Request(12);
    CHECK(o.run.Start(std::move(r)) == RunStart::Ok && r.pictures.empty());
    // What is not taken stays with the caller.
    RunRequest second = o.Request(2);
    CHECK(o.run.Start(std::move(second)) == RunStart::Busy && second.pictures.size() == 2 && second.offers.size() == 4 && second.image == vast_fake::kImage);
    CHECK(second.pictures[1].id == 2 && second.pictures[1].tiles == 2 && second.pictures[1].picture.width == o.samples[2].w && second.pictures[1].picture.pixels());
    CHECK(o.run.TestKey() == 0 && o.run.FindLeftovers() == 0 && o.run.Search({}, {}) == 0);
    std::set<RunPhase> phases;
    double before = 0;
    bool rises = true;
    CHECK(o.Until([&] {
        RunState const s = o.run.State();
        phases.insert(s.phase);
        rises = rises && s.cost >= before;
        before = s.cost;
        return !o.ended.empty();
    }));
    RunState const s = o.run.State();
    CHECK(o.Sound() && o.Count(Kind::Done) == 12 && o.End() == RunError::None && o.ended[0].confirmed && w.Running() == 0 && w.Stored().empty());
    CHECK(rises && notified > 0 && phases.count(RunPhase::Working) && phases.count(RunPhase::Destroying));
    CHECK(!s.running && !s.taking && s.phase == RunPhase::Idle && s.finished == 12 && s.waiting + s.working + s.unsaved + s.failed + s.notDone == 0);
    CHECK(s.machines == 1 && s.offer.machine == 100 && s.limit == 1 && s.cost > 0.02 && w.keys == 1);
    bool limits = false;
    for (auto const& c : w.vast.calls) limits = limits || c.body.find("SRUP_MAX_MINUTES=80 ") != std::string::npos;
    CHECK(limits && RunMinutes(600) == 80 && RunMinutes(0) == 60 && RunMinutes(1e9) == 240);
    RunPicture late = o.Picture(50);
    CHECK(o.run.Add(std::move(late)) == RunAdd::NotTaken && late.id == 50 && late.picture.width == o.samples[50].w && late.picture.pixels && late.picture.pixels());
    CHECK(!o.run.Cancel(1));

    // Another one with the same controller.
    o.last.clear(), o.samples.clear();
    w.vast.asks[10].taken = false;
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish(2) && o.Count(Kind::Done) == 2 && w.Running() == 0);
}

TEST(run_refuses_nonsense)
{
    World w;
    Owner o(w);
    RunRequest r = o.Request(2);
    r.offers.clear();
    CHECK(o.run.Start(std::move(r)) == RunStart::BadRequest);
    r = o.Request(2);
    r.pictures[1].id = 1;
    CHECK(o.run.Start(std::move(r)) == RunStart::BadRequest);
    r.pictures.clear();
    CHECK(o.run.Start(std::move(r)) == RunStart::BadRequest);
    r = o.Request(1);
    r.confirmedTotal = 0;
    CHECK(o.run.Start(std::move(r)) == RunStart::BadRequest);
    CHECK(w.calls == 0);
    o.samples.clear();
    r = o.Request(1);
    r.image = "x";
    CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.End() == RunError::BadRequest && w.Rented() == 0 && o.Sound());
}

// A picture is taken and gets its last event, or it is not taken and never heard of.
TEST(run_add_at_the_last_moment)
{
    int taken = 0, refused = 0;
    double moment = 3000; // microseconds after which about every other one is taken
    // On a busy computer the other thread is late again and again: until both have been seen.
    for (int round = 0; round < 20 || (round < 1000 && (taken <= 2 || refused <= 2)); ++round)
    {
        World w(1000);
        Owner o(w);
        RunPicture more = o.Picture(2);
        std::atomic<bool> go{false};
        std::atomic<int> answer{-1};
        auto const spin = [](unsigned us) {
            for (auto const end = std::chrono::steady_clock::now() + std::chrono::microseconds(us); std::chrono::steady_clock::now() < end;) {}
        };
        unsigned const after = static_cast<unsigned>(moment);
        o.save = [&](uint64_t id) {
            if (id == 1) go = true, spin(100);
            o.Saved(id);
        };
        std::thread other([&] {
            while (!go) std::this_thread::yield();
            spin(after);
            answer = static_cast<int>(o.run.Add(std::move(more)));
        });
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok);
        bool const ended = o.Finish();
        other.join();
        while (o.Step(0)) {}
        if (static_cast<RunAdd>(answer.load()) == RunAdd::Taken) ++taken, moment = std::min(moment * 1.4 + 1, 100000.0);
        else ++refused, moment /= 1.4, o.samples.erase(2);
        CHECK(ended && o.Sound(500) && o.Count(Kind::Done) == o.samples.size());
    }
    std::printf("  %d taken, %d refused\n", taken, refused);
    CHECK(taken > 2 && refused > 2);
}

TEST(run_add_and_cancel)
{
    World w;
    w.onRent = [](Worker& x, int) { x.holdWork = true; };
    Owner o(w);
    CHECK(o.run.Start(o.Request(8)) == RunStart::Ok);
    CHECK(o.run.Add(o.Picture(9)) == RunAdd::Taken && o.run.Add(o.Picture(9)) == RunAdd::Duplicate && o.run.Add(RunPicture{}) == RunAdd::Duplicate);
    CHECK(o.run.Cancel(9) && !o.run.Cancel(9)); // it waits
    CHECK(o.UntilPhase(RunPhase::Working));
    CHECK(o.Until([&] { return w.Last()->begun == 0 && o.run.State().working == 5; }));
    CHECK(o.run.Add(o.Picture(10)) == RunAdd::Taken);
    CHECK(o.run.Cancel(1)); // the session has it
    std::vector<uint64_t> done;
    o.save = [&](uint64_t id) {
        done.push_back(id);
        CHECK(!o.run.Cancel(id)); // too late: it is here
        o.Saved(id);
        o.Saved(id);
    };
    {
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        worker->holdWork = false;
        worker->cv.notify_all();
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::None);
    CHECK(o.Count(Kind::Done) == 8 && o.Count(Kind::NotDone) == 2 && o.problems[1].kind == RunError::Cancelled);
    CHECK((done == std::vector<uint64_t>{2, 3, 4, 5, 6, 7, 8, 10}));

    // All of them, while the machine starts: nothing is left to do.
    World slow;
    slow.vast.runDelay = 400000;
    Owner p(slow);
    CHECK(p.run.Start(p.Request(2)) == RunStart::Ok && p.UntilPhase(RunPhase::Starting));
    CHECK(p.run.Cancel(1) && p.run.Cancel(2) && p.Finish() && p.Sound() && p.End() == RunError::Cancelled && slow.Running() == 0);
    CHECK(p.run.State().end.kind == RunError::Cancelled);
}

namespace
{
    // Makes the run stay in a phase. `release` lets go what waits outside vast.ai.
    void HoldIn(World& w, RunHost& h, RunPhase phase, std::shared_ptr<std::atomic<bool>> release)
    {
        if (phase == RunPhase::Preparing)
            h.ssh = [ssh = h.ssh, release](std::string& problem) {
                while (!*release) RealSleep(1);
                return ssh(problem);
            };
        if (phase == RunPhase::Renting) w.vast.fault = [n = 0](std::string const& method, std::string const&) mutable { return method == "PUT" && ++n < 3 ? Fault::TooMany : Fault::None; };
        if (phase == RunPhase::Starting) w.vast.runDelay = 100 * 60000;
        w.onRent = [phase](Worker& x, int) {
            if (phase == RunPhase::Connecting) x.failure = Failure::NotReady;
            x.holdLoad = phase == RunPhase::Loading;
            x.holdWork = phase == RunPhase::Working;
            x.holdParts = phase == RunPhase::Fetching;
        };
    }
    RunPhase const kPhases[] = {RunPhase::Preparing, RunPhase::Renting, RunPhase::Starting, RunPhase::Connecting, RunPhase::Loading, RunPhase::Working, RunPhase::Fetching};
}

TEST(run_stop_in_every_phase)
{
    for (RunPhase const phase : kPhases)
        for (bool const atOnce : {false, true})
        {
            World w;
            RunHost h = Host(w);
            auto release = std::make_shared<std::atomic<bool>>(false);
            HoldIn(w, h, phase, release);
            Owner o(w, h);
            CHECK(o.run.Start(o.Request(3)) == RunStart::Ok);
            bool there = false;
            if (phase == RunPhase::Fetching)
                there = o.Until([&] { return o.seen[Kind::Downloading] > 0; });
            else there = o.UntilPhase(phase);
            CHECK(there);
            int64_t const asked = w.clock.NowMs();
            o.run.Stop(atOnce);
            CHECK(o.run.State().phase != RunPhase::Idle);
            *release = true;
            o.run.Stop(false);
            if (phase == RunPhase::Fetching && !atOnce) CHECK(o.UntilPhase(RunPhase::Fetching) && !o.run.State().taking);
            bool const good = o.Finish() && o.Sound() && o.End() == RunError::Stopped && o.ended[0].confirmed && w.Running() == 0 && o.Count(Kind::NotDone) == 3;
            int64_t const took = w.clock.NowMs() - asked;
            if (!good) std::printf("  phase %d, at once %d, end %d\n", static_cast<int>(phase), atOnce, static_cast<int>(o.End()));
            CHECK(good && took < 150000);
            if (phase == RunPhase::Preparing) CHECK(w.Rented() == 0);
        }
}

// What is on its way when the run is stopped still comes.
TEST(run_stop_fetches_what_is_computed)
{
    World w(100);
    w.onRent = [](Worker& x, int) { x.holdParts = true; };
    RunHost h = Host(w);
    h.stopFetchMs = 600000;
    Owner o(w, h);
    CHECK(o.run.Start(o.Request(8)) == RunStart::Ok);
    auto const count = [&] {
        auto const worker = w.Last();
        if (!worker) return size_t{0};
        std::lock_guard lock(worker->m);
        return worker->computed.size();
    };
    CHECK(o.Until([&] { return count() >= 2; }));
    o.Until([] { return false; }, 50); // the controller has heard of them
    o.run.Stop();
    CHECK(o.UntilPhase(RunPhase::Fetching));
    {
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        worker->holdParts = false;
        worker->Drop(); // a new connection asks for them
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped && o.Count(Kind::Done) >= 2 && o.Count(Kind::NotDone) >= 1);
}

TEST(run_stop_at_any_moment)
{
    int done = 0, not_ = 0;
    for (unsigned seed = 0; seed < 20; ++seed)
    {
        std::mt19937 rng(seed);
        World w(500);
        w.vast.runDelay = rng() % 3 ? 0 : 20000;
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        if (size_t const n = rng() % 8; n > 2) o.Until([&] { return o.Count(Kind::Done) >= n - 2 || !o.ended.empty(); });
        o.Until([] { return false; }, static_cast<int>(rng() % 25));
        for (unsigned i = 0; i <= rng() % 3; ++i) o.run.Stop(rng() % 2);
        bool const good = o.Finish() && o.Sound(500) && w.Running() == 0 && (o.End() == RunError::Stopped || o.Count(Kind::Done) == 6);
        if (!good) std::printf("  seed %u\n", seed);
        CHECK(good);
        done += static_cast<int>(o.Count(Kind::Done)), not_ += static_cast<int>(o.Count(Kind::NotDone));
    }
    std::printf("  %d done, %d not\n", done, not_);
    CHECK(done > 0 && not_ > 0);
}

namespace
{
    // Pictures of 40 seconds until a limit. How many were begun and not finished: none, but a busy computer may upset the
    // forecast, so the best of three counts.
    int BegunInVain(int pictures, std::function<void(RunRequest&)> const& limit, std::function<void(World&, Owner&)> const& check)
    {
        int vain = 1;
        for (int i = 0; i < 3 && vain != 0; ++i)
        {
            World w(400);
            w.onRent = [](Worker& x, int) { x.tileMs = 20000; };
            Owner o(w);
            RunRequest r = o.Request(pictures);
            limit(r);
            CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.Sound());
            check(w, o);
            vain = w.Last()->begun - static_cast<int>(o.Count(Kind::Done));
        }
        return vain;
    }
}

TEST(run_cost_limit)
{
    // $0.10 an hour; the total is enough for some of them.
    CHECK(BegunInVain(200, [](RunRequest& r) { r.confirmedTotal = 0.05; }, [](World& w, Owner& o) {
        double const real = w.RealCost();
        std::printf("  %zu done for $%.4f\n", o.Count(Kind::Done), real);
        CHECK(o.End() == RunError::CostLimit && o.ended[0].confirmed && real <= 0.05 && real > 0.04);
        CHECK(o.Count(Kind::Done) >= 5 && o.Count(Kind::Done) + o.Count(Kind::NotDone) == 200);
    }) == 0);

    // It never starts: the limit counts there too.
    World slow(300);
    slow.vast.runDelay = 100 * 60000;
    slow.offers[0].estimate.cost = 0.01;
    Owner p(slow);
    RunRequest r = p.Request(1);
    r.confirmedTotal = 0.01;
    CHECK(p.run.Start(std::move(r)) == RunStart::Ok && p.Finish() && p.Sound(200) && p.End() == RunError::CostLimit && slow.RealCost() <= 0.01 && slow.Running() == 0);
}

TEST(run_time_limit)
{
    CHECK(BegunInVain(100, [](RunRequest& r) { r.maxMinutes = 10; }, [](World& w, Owner& o) {
        CHECK(o.End() == RunError::TimeLimit && o.Count(Kind::Done) >= 4);
        CHECK(w.rentals[0].to - w.rentals[0].from < 10 * 60000);
    }) == 0);

    // Far slower than foreseen: what is begun is not waited for beyond the limit.
    World slow(300);
    slow.onRent = [](Worker& x, int) { x.tileMs = 30 * 60000; };
    Owner p(slow);
    RunRequest r = p.Request(3);
    r.maxMinutes = 5;
    CHECK(p.run.Start(std::move(r)) == RunStart::Ok && p.Finish() && p.Sound(200) && p.End() == RunError::TimeLimit && p.Count(Kind::NotDone) == 3);
    CHECK(slow.rentals[0].to - slow.rentals[0].from < 5 * 60000);
}

TEST(run_ends_with_the_session)
{
    struct
    {
        char const* name;
        std::function<void(Worker&)> break_;
        RunError end;
        size_t machines;
    } const cases[] = {
        {"host key", [](Worker& x) { x.failure = Failure::HostKey; }, RunError::HostKey, 2},
        {"rejected", [](Worker& x) { x.failure = Failure::Rejected; }, RunError::SshRejected, 2},
        {"no program", [](Worker& x) { x.failure = Failure::NoProgram; }, RunError::NoSshProgram, 1},
        {"no answer", [](Worker& x) { x.failure = Failure::NotReady; }, RunError::NoConnection, 2},
        {"download", [](Worker& x) { x.loadError = "download"; }, RunError::ModelDownload, 2},
        {"load", [](Worker& x) { x.loadError = "engine"; }, RunError::ModelLoad, 2},
        {"lost in the load", [](Worker& x) { x.loadError = "device_lost"; }, RunError::DeviceLost, 2},
        {"memory for the load", [](Worker& x) { x.loadError = "out_of_memory"; }, RunError::ModelLoad, 2},
        {"version", [](Worker& x) { x.protocol = 2; }, RunError::WorkerVersion, 1},
        {"engine", [](Worker& x) { x.error = [](int) { return "engine"; }; }, RunError::EngineFailing, 1},
        {"memory", [](Worker& x) { x.error = [](int) { return "out_of_memory"; }; }, RunError::MachineOutOfMemory, 1},
        {"lost", [](Worker& x) { x.error = [](int n) { return n == 3 ? "device_lost" : ""; }; }, RunError::DeviceLost, 1},
    };
    for (auto const& c : cases)
    {
        World w(1000);
        w.onRent = [&](Worker& x, int) { c.break_(x); };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        bool const good = o.Finish() && o.Sound(400) && o.End() == c.end && w.Rented() == c.machines && w.Running() == 0 && w.keys == static_cast<int>(c.machines);
        if (!good) std::printf("  %s: end %d, %zu machines\n", c.name, static_cast<int>(o.End()), w.Rented());
        CHECK(good);
        if (c.machines == 2) CHECK(w.rentals[0].machine != w.rentals[1].machine);
        RunState const s = o.run.State();
        CHECK(s.firstFault.kind == (c.machines == 2 ? c.end : RunError::None) && s.firstOffer.machine == (c.machines == 2 ? 100 : 0));
        if (std::string(c.name) == "lost") CHECK(o.Count(Kind::Done) == 2);
        if (std::string(c.name) == "engine") CHECK(o.Count(Kind::Failed) == 3 && o.problems[1].kind == RunError::PictureEngine);
    }
}

TEST(run_second_machine)
{
    {
        World w;
        w.onRent = [](Worker& x, int n) { x.loadError = n == 1 ? "download" : ""; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        CHECK(o.UntilPhase(RunPhase::Destroying));
        CHECK(o.run.Add(o.Picture(7)) == RunAdd::Taken); // between the machines
        std::vector<uint64_t> done;
        o.save = [&](uint64_t id) { done.push_back(id), o.Saved(id); };
        CHECK(o.Finish() && o.Sound() && o.End() == RunError::None && o.Count(Kind::Done) == 7 && w.Rented() == 2 && w.keys == 2);
        CHECK(std::is_sorted(done.begin(), done.end()));
        CHECK(o.run.State().machines == 2 && w.rentals[0].to <= w.rentals[1].from);
    }
    // One that vast.ai says does not run.
    {
        World w;
        w.vast.rented = [n = 0](vast_fake::Machine& m) mutable { if (n++ == 0) m.status = "exited"; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::None && w.Rented() == 2);
    }
    // Not when that is more than was confirmed, not on the same machine, and not while the first may still be there.
    for (int why = 0; why < 3; ++why)
    {
        World w(1000);
        w.onRent = [](Worker& x, int) { x.loadError = "download"; };
        if (why == 1)
            for (VastOffer& f : w.offers) f.machine = 100;
        if (why == 2) w.vast.fault = [](std::string const& method, std::string const&) { return method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
        Owner o(w);
        RunRequest r = o.Request(2);
        if (why == 0) r.confirmedTotal = 0.06; // the first one took 0.02 of it
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::ModelDownload && w.Rented() == 1);
        CHECK(o.ended[0].confirmed == (why != 2));
    }
    // Not when vast.ai never showed the first: it may still turn up.
    {
        World w(1000);
        w.vast.rented = [&](vast_fake::Machine& m) { m.shownAt = m.goneAt = 0; }; // a contract without a machine
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::StartFailed && w.keys == 1 && w.Rented() <= 1);
    }
    // Not when something was computed.
    {
        World w;
        w.onRent = [](Worker& x, int) { x.error = [](int n) { return n == 2 ? "device_lost" : ""; }; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(4)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::DeviceLost && w.Rented() == 1 && o.Count(Kind::Done) == 1);
    }
}

TEST(run_machine_goes_away)
{
    for (int why = 0; why < 4; ++why)
    {
        World w(200);
        w.secret = why == 3; // the balance is not known, then
        w.onRent = [](Worker& x, int) { x.error = [&x](int n) { x.holdWork = n == 2; return ""; }; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok && o.Until([&] { return o.Count(Kind::Done) == 2; }));
        int64_t const at = w.clock.NowMs();
        if (why == 0) w.TakeAway();
        else
        {
            std::lock_guard lock(w.m);
            for (auto& [id, m] : w.vast.machines)
                if (id != vast_fake::kForeignId) m.status = "exited", m.message = "stopped";
            if (why >= 2) w.credit = -0.01;
            w.rentals[0].worker->Die();
        }
        CHECK(o.Finish() && o.Sound(400) && o.Count(Kind::Done) == 2 && o.Count(Kind::NotDone) == 4 && w.Running() == 0);
        CHECK(o.End() == (why == 0 ? RunError::MachineGone : why == 2 ? RunError::NoCredit : RunError::MachineStopped));
        CHECK(w.clock.NowMs() - at < 200000); // the session alone would wait 5 minutes
    }
}

// Neither machine ever runs: each has its ten minutes.
TEST(run_machines_that_never_run)
{
    World w(1000); // any faster, and the looks at a machine are minutes apart on Windows, as when the PC slept
    w.vast.runDelay = 100 * 60000;
    Owner o(w);
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.Sound(2000) && o.End() == RunError::StartTimeout && o.ended[0].confirmed);
    CHECK(w.Rented() == 2 && w.Running() == 0 && w.Stored().empty() && o.Count(Kind::NotDone) == 2);
    if (w.Rented() != 2) return;
    CHECK(w.rentals[0].machine != w.rentals[1].machine && w.rentals[0].to <= w.rentals[1].from);
    for (World::Rental const& r : w.rentals) CHECK(r.to - r.from >= 9 * 60000 && r.to - r.from < 16 * 60000);
    CHECK(o.run.State().firstFault.kind == RunError::StartTimeout && o.run.State().firstOffer.machine == w.rentals[0].machine);
}

// The connection is lost and never comes back, though vast.ai says that the machine runs.
TEST(run_connection_is_lost_for_good)
{
    for (size_t const done : {size_t{2}, size_t{0}})
    {
        World w(1000);
        w.onRent = [&](Worker& x, int n) {
            if (n > 1) return;
            x.holdWork = done == 0;
            x.error = [&x](int k) { x.holdWork = k == 2; return ""; };
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok && o.UntilPhase(RunPhase::Working));
        CHECK(o.Until([&] { return o.Count(Kind::Done) == done; }));
        {
            auto const worker = w.Last();
            std::lock_guard lock(worker->m);
            worker->cut = true;
            worker->Drop();
        }
        CHECK(o.Until([&] { return !o.run.State().connected; }));
        CHECK(o.Finish() && o.Sound(1000) && w.Running() == 0 && o.ended[0].confirmed);
        RunState const s = o.run.State();
        if (done > 0) CHECK(o.End() == RunError::NoConnection && w.Rented() == 1 && o.Count(Kind::Done) == 2 && o.Count(Kind::NotDone) == 4 && !s.firstFault);
        else CHECK(o.End() == RunError::None && w.Rented() == 2 && o.Count(Kind::Done) == 6 && s.firstFault.kind == RunError::NoConnection && s.firstOffer.machine == 100);
    }
}

// Why the first machine was given up stays to be seen, whatever becomes of the second one.
TEST(run_first_fault)
{
    for (int second = 0; second < 3; ++second)
    {
        World w;
        w.onRent = [&](Worker& x, int n) {
            if (n == 1) x.loadError = "download";
            if (n == 2 && second == 1) x.holdWork = true;
            if (n == 2 && second == 2) x.failure = Failure::HostKey;
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(3)) == RunStart::Ok && !o.run.State().firstFault);
        CHECK(o.Until([&] { return w.Rented() == 2 || !o.ended.empty(); }));
        RunState s = o.run.State();
        CHECK(s.running && s.firstFault.kind == RunError::ModelDownload && s.firstFault.code == "download" && s.firstFault.text == "because" && s.firstOffer.machine == 100);
        if (second == 1)
        {
            CHECK(o.UntilPhase(RunPhase::Working));
            o.run.Stop(true);
        }
        CHECK(o.Finish() && o.Sound() && o.End() == (second == 0 ? RunError::None : second == 1 ? RunError::Stopped : RunError::HostKey));
        s = o.run.State();
        CHECK(s.firstFault.kind == RunError::ModelDownload && s.firstFault.text == "because" && s.firstOffer.machine == 100 && s.offer.machine == 101);
        CHECK(s.end.kind == o.End());
        // Not of the next run.
        {
            std::lock_guard lock(w.m);
            w.onRent = {};
        }
        o.last.clear(), o.samples.clear();
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && !o.run.State().firstFault && o.run.State().firstOffer.machine == 0 && o.Finish(2));
        CHECK(o.ended.back().problem.kind == RunError::None && !o.run.State().firstFault);
    }
}

// What is wrong with the connection is there to be seen, and gone when it works.
TEST(run_tells_why_there_is_no_connection)
{
    World w(100);
    w.onRent = [](Worker& x, int) { x.failure = Failure::NotReady, x.holdWork = true; };
    Owner o(w);
    auto const shows = [&](char const* text) {
        return o.Until([&] { return o.run.State().detail == text || !o.ended.empty(); }) && o.ended.empty();
    };
    auto const with = [&](auto const& change) {
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        change(*worker);
    };
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.UntilPhase(RunPhase::Connecting));
    CHECK(shows("nobody there") && o.run.State().phase == RunPhase::Connecting && !o.run.State().connected);
    with([](Worker& x) { x.problem = "Connection refused"; });
    CHECK(shows("Connection refused"));
    with([](Worker& x) { x.failure = Failure::None; });
    CHECK(o.UntilPhase(RunPhase::Working) && o.run.State().detail.empty());
    with([](Worker& x) { x.cut = true, x.problem = "Connection timed out", x.Drop(); });
    CHECK(shows("Connection timed out") && o.run.State().phase == RunPhase::Working);
    with([](Worker& x) { x.cut = false; });
    CHECK(o.Until([&] { return o.run.State().connected; }) && o.run.State().detail.empty());
    // It stays while the end waits for results.
    CHECK(o.Until([&] { return o.seen[Kind::Queued] >= 2; }));
    with([](Worker& x) { x.cut = true, x.Drop(); });
    CHECK(shows("Connection timed out"));
    o.run.Stop();
    CHECK(o.UntilPhase(RunPhase::Fetching));
    RealSleep(60);
    RunState const s = o.run.State();
    CHECK(s.phase != RunPhase::Fetching || s.detail == "Connection timed out");
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
}

namespace
{
    struct Records
    {
        fs::path path = fs::temp_directory_path() / ("srup_run_records_" + std::to_string(std::random_device{}()));
        Records() = default;
        Records(Records const&) = delete;
        Records& operator=(Records const&) = delete;
        ~Records()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
        RunHost In(RunHost h) const
        {
            h.records = path, h.version = "9.8.7";
            return h;
        }
        std::vector<fs::path> Files() const
        {
            std::vector<fs::path> files;
            std::error_code ec;
            for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec))
                if (it->path() != Mark()) files.push_back(it->path());
            return files;
        }
        fs::path Mark() const { return path / "open-run.json"; } // beside them, while a run is under way
        std::string MarkText() const
        {
            std::ifstream in(Mark(), std::ios::binary);
            return {std::istreambuf_iterator<char>(in), {}};
        }
        void PutMark(std::string const& text) const
        {
            std::error_code ec;
            fs::create_directories(path, ec);
            std::ofstream(Mark(), std::ios::binary) << text;
        }
        std::string Text() const // of the only one
        {
            std::vector<fs::path> const files = Files();
            if (files.size() != 1) return {};
            std::ifstream in(files[0], std::ios::binary);
            return {std::istreambuf_iterator<char>(in), {}};
        }
    };
    // Whether the lines are there, in this order.
    bool InOrder(std::string const& text, std::vector<char const*> const& lines)
    {
        size_t at = 0;
        for (char const* line : lines)
        {
            at = text.find(line, at);
            if (at == std::string::npos)
            {
                std::printf("  no '%s' in\n%s", line, text.c_str());
                return false;
            }
            at += std::strlen(line);
        }
        return true;
    }
}

TEST(run_record_of_a_run)
{
    World w(200);
    w.offers[0].gpuName = "RTX 4090", w.offers[1].gpuName = "RTX 5090";
    w.onRent = [](Worker& x, int n) {
        if (n == 1)
        {
            x.failure = Failure::NotReady;
            x.problem = "ssh: connect to host 203.0.113.7 port 40022: Connection refused";
            x.loadError = "download";
            return;
        }
        x.watchdog = "no_key";
        x.error = [&x](int k) { x.holdWork = k == 2; return k == 1 ? "engine" : ""; };
    };
    Records records;
    {
        Owner o(w, records.In(Host(w)));
        CHECK(o.run.Start(o.Request(4)) == RunStart::Ok && o.UntilPhase(RunPhase::Connecting));
        CHECK(o.Until([&] { return !o.run.State().detail.empty(); }));
        {
            auto const worker = w.Last();
            std::lock_guard lock(worker->m);
            worker->failure = Failure::None;
        }
        CHECK(o.Until([&] { return o.Count(Kind::Done) == 1 || !o.ended.empty(); }));
        // It is written while the run goes on.
        CHECK(o.Until([&] { return records.Text().find("A picture failed") != std::string::npos; }));
        {
            auto const worker = w.Last();
            std::lock_guard lock(worker->m);
            worker->cut = true, worker->problem = "Load key \"C:\\Users\\Some Name\\AppData\\key\": bad permissions";
            worker->Drop();
        }
        CHECK(o.Until([&] { return o.run.State().detail.starts_with("Load key"); }));
        o.run.Stop();
        o.run.Stop(true);
        CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
    }
    std::string const text = records.Text();
    CHECK(InOrder(text, {"SR Upscale 9.8.7: a run on a rented machine\n", "4 pictures, at most $1.0000 and 80 minutes, 4 offers\n",
                         "Asking for vast.ai machine 100: RTX 4090, $0.1000 per hour\n", "Rented: instance 1000, $0.1000 per hour\n", "The machine is starting\n",
                         "direct address\n", "Connecting\n", "No connection: ssh: connect to host <address> port 40022: Connection refused\n", "Connected\n",
                         "Loading the model\n", "Destroying the machine\n", "The machine is destroyed, and vast.ai confirms it\n",
                         "This machine is given up for another one: ModelDownload, the worker's code download: because\n", "Preparing another machine\n",
                         "Asking for vast.ai machine 101: RTX 5090", "Rented: instance 1001", "The machine cannot destroy itself: its watchdog has no key\n",
                         "Connected\n", "Working\n", "A picture failed: PictureEngine, the worker's code engine\n", "The connection was lost: the line ended\n",
                         "No connection: Load key \"<path>\": bad permissions\n", "Stop was asked for: only results on their way are waited for\n",
                         "Stop was asked for, at once: no result is waited for\n", "The machine is destroyed, and vast.ai confirms it\n", "The run has ended: Stopped\n",
                         "Pictures: 1 saved, 0 received and not saved yet, 1 failed, 2 not done\n", "2 machines, ", " seconds, about $0.0", "No machine of this run is left\n"}));
    CHECK(text.ends_with("No machine of this run is left\n") && text.find("never connected") == std::string::npos);
    for (char const* secret : {"203.0", "Some", "Name", "ssh-", "AAAA", "vast.ai/", "srup-", "ssh5", ".vast.ai"}) CHECK(text.find(secret) == std::string::npos);
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) CHECK(line.size() > 21 && line[4] == '-' && line[13] == ':' && line.substr(19, 2) == "  ");
}

// Stopped before there ever was a connection: what was wrong with it is not lost.
TEST(run_record_of_a_connection_that_never_was)
{
    World w(200);
    w.onRent = [](Worker& x, int) { x.failure = Failure::NotReady, x.problem = "Connection timed out"; };
    Records records;
    RunHost h = records.In(Host(w));
    h.test = true;
    {
        Owner o(w, h);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Until([&] { return o.run.State().detail == "Connection timed out"; }));
        o.run.Stop();
        CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
    }
    CHECK(InOrder(records.Text(), {"9.8.7: a TEST run, nothing is really rented\n", "No connection: Connection timed out\n", "Stop was asked for", "The run has ended: Stopped\n",
                                   "The last machine was never connected. The last problem: Connection timed out\n", "0 saved, 0 received and not saved yet, 0 failed, 2 not done"}));
}

TEST(run_record_only_with_a_machine)
{
    Records records;
    {
        World w;
        Owner o(w, records.In(Host(w)));
        RunRequest r = o.Request(1);
        r.image = "x";
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.End() == RunError::BadRequest);
        CHECK(o.run.FindLeftovers() != 0 && o.Until([&] { return !o.others.empty(); }));
    }
    CHECK(!fs::exists(records.path));
    // Refused each time: a machine was asked for, and none was there.
    {
        World w;
        for (auto& [id, ask] : w.vast.asks) ask.taken = true;
        Owner o(w, records.In(Host(w)));
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.End() == RunError::OffersTaken);
    }
    CHECK(InOrder(records.Text(), {"Asking for vast.ai machine 100", "It was not rented\n", "Asking for vast.ai machine 101", "It was not rented\n", "The run has ended: OffersTaken",
                                   "0 machines, about $0.0000\n", "No machine of this run is left\n"}));
}

TEST(run_record_of_a_late_confirmation)
{
    World w(1000);
    std::atomic<bool> broken{true};
    w.vast.fault = [&](std::string const& method, std::string const&) { return broken && method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
    Records records;
    {
        Owner o(w, records.In(Host(w)));
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && !o.ended[0].confirmed);
        broken = false;
        CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0);
    }
    std::string const text = records.Text();
    CHECK(InOrder(text, {"The machine is NOT confirmed destroyed, and it is tried again: VastServer, HTTP 5", "The run has ended: everything is done\n",
                         "A MACHINE MAY STILL BE RUNNING", "The machine is destroyed, and vast.ai confirms it\n"}));
}

// It cannot be written: nobody notices.
TEST(run_record_that_cannot_be_written)
{
    Records records;
    std::ofstream(records.path) << "a file where the folder should be";
    World w;
    Owner o(w, records.In(Host(w)));
    CHECK(o.run.Start(o.Request(3)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::None && o.Count(Kind::Done) == 3);
    CHECK(fs::is_regular_file(records.path));
}

TEST(run_connection_comes_back)
{
    World w(200);
    Owner o(w);
    CHECK(o.run.Start(o.Request(12)) == RunStart::Ok);
    for (size_t n = 1; n < 10; n += 2)
    {
        CHECK(o.Until([&] { return o.Count(Kind::Done) >= n; }));
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        if (n == 5) worker->Restart();
        else worker->Drop();
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::None && o.Count(Kind::Done) == 12 && w.Rented() == 1);
}

// The PC sleeps while the machine starts, loads or works, while a result is saved, and without a connection. That time says
// nothing about the machine or the owner.
TEST(run_pc_sleeps)
{
    enum When { Starts, Loads, Works, Saves, Lost };
    for (When const when : {Starts, Loads, Works, Saves, Lost})
    {
        World w(when == Lost ? 100 : 200);
        if (when == Starts) w.vast.runDelay = 60000;
        w.onRent = [&](Worker& x, int) { x.holdLoad = when == Loads, x.tileMs = 10000; };
        Owner o(w);
        std::vector<uint64_t> unsaved;
        if (when == Saves) o.save = [&](uint64_t id) { unsaved.push_back(id); };
        CHECK(o.run.Start(o.Request(4)) == RunStart::Ok);
        CHECK(when == Starts || when == Loads ? o.UntilPhase(when == Starts ? RunPhase::Starting : RunPhase::Loading) : o.Until([&] { return !o.last.empty(); }));
        auto const worker = w.Last();
        if (when == Lost)
        {
            {
                std::lock_guard lock(worker->m);
                worker->cut = true, worker->Drop();
            }
            CHECK(o.Until([&] { return !o.run.State().connected; }));
        }
        RealSleep(40);
        {
            std::lock_guard lock(worker->m); // after it wakes, nothing arrives for a while
            w.clock.Jump((when == Lost ? 6 : 12) * 60000);
            RealSleep(60);
            worker->holdLoad = worker->cut = false, worker->Drop();
        }
        o.save = [&](uint64_t id) { o.Saved(id); };
        for (uint64_t id : unsaved) o.Saved(id);
        bool const good = o.Finish() && o.Sound() && o.End() == RunError::None && o.Count(Kind::Done) == 4 && w.Rented() == 1 && !o.run.State().firstFault;
        if (!good) std::printf("  when %d: %zu done, %zu machines, end %s, first %s\n", when, o.Count(Kind::Done), w.Rented(), RunErrorName(o.End()), RunErrorName(o.run.State().firstFault.kind));
        CHECK(good);
    }
    // The machine is not there any more: that it cannot be reached is why the run ends, and no time without progress.
    World w(400);
    w.onRent = [](Worker& x, int) { x.tileMs = 120000; };
    Owner o(w);
    CHECK(o.run.Start(o.Request(4)) == RunStart::Ok && o.Until([&] { return !o.last.empty(); }));
    RealSleep(40);
    {
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        w.clock.Jump(60 * 60000);
        worker->cut = true, worker->Drop();
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::NoConnection);
}

TEST(run_not_confirmed_and_tried_again)
{
    for (bool const ask : {false, true})
    {
        World w(1000);
        std::atomic<bool> broken{true};
        w.vast.fault = [&](std::string const& method, std::string const&) { return broken && method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish());
        CHECK(o.Sound() && o.End() == RunError::None && !o.ended[0].confirmed && w.Running() == 1);
        RunState s = o.run.State();
        CHECK(s.unsettled.size() == 1 && s.unsettled[0].id == w.rentals[0].id && s.unsettled[0].label == w.rentals[0].label && s.unsettled[0].last.kind == RunError::VastServer);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Unsettled);
        CHECK(o.run.State().cost >= s.cost);
        if (ask)
        {
            CHECK(o.run.DestroyAgain() && o.Until([&] { return !o.others.empty(); }));
            CHECK(o.others[0].kind == Kind::Destroyed && o.others[0].problem.kind == RunError::VastServer && o.run.State().unsettled.size() == 1);
            o.others.clear();
        }
        // Other work goes on meanwhile.
        CHECK(o.run.TestKey() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].kind == Kind::KeyTested && !o.others[0].problem);
        o.others.clear();
        if (ask) CHECK(o.run.DestroyAgain()); // before the retry can be faster
        broken = false;
        CHECK(o.Until([&] { return !o.others.empty(); }) && o.others[0].kind == Kind::Destroyed && !o.others[0].problem && o.others[0].machine.id == w.rentals[0].id);
        CHECK(o.run.State().unsettled.empty() && w.Running() == 0 && w.Stored().empty() && !o.run.DestroyAgain());
        double const cost = o.run.State().cost;
        RealSleep(20);
        CHECK(o.run.State().cost == cost && cost >= w.RealCost());
        o.last.clear(), o.samples.clear();
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish(2) && o.End() == RunError::None);
    }
}

// The rental's answer is lost, and the list cannot be read: nobody knows whether there is a machine.
TEST(run_rental_unclear)
{
    for (bool const rented : {true, false})
    {
        World w(rented ? 1000 : 5000);
        std::atomic<bool> broken{true};
        w.vast.fault = [&](std::string const& method, std::string const& path) {
            if (method == "PUT") return rented ? Fault::LostAfter : Fault::LostBefore;
            return broken && path.starts_with("/api/v1/") ? Fault::ErrorBefore : Fault::None;
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::RentUnclear && !o.ended[0].confirmed && o.Sound(2000));
        CHECK(o.run.State().unsettled.size() == 1 && !o.run.State().unsettled[0].label.empty() && o.run.State().unsettled[0].id == 0);
        broken = false;
        // With a machine at once, without one after an hour of looking.
        CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0 && w.Stored().empty());
        CHECK(o.run.State().machines == 1);
    }
}

TEST(run_exit_in_every_phase)
{
    for (RunPhase const phase : kPhases)
        for (bool const online : {true, false})
        {
            if (phase == RunPhase::Fetching) continue;
            World w(online ? 200 : 20); // what is not given up would take 15 seconds
            RunHost h = Host(w);
            auto release = std::make_shared<std::atomic<bool>>(phase != RunPhase::Preparing);
            HoldIn(w, h, phase, release);
            size_t rented = 0;
            {
                Owner o(w, h);
                CHECK(o.run.Start(o.Request(3)) == RunStart::Ok && o.UntilPhase(phase));
                w.hang = !online;
                *release = true;
                auto const begin = std::chrono::steady_clock::now();
                bool const clean = o.run.Shutdown(online ? 20000 : 100);
                CHECK(o.run.Start(o.Request(1)) == RunStart::Closing && o.run.TestKey() == 0);
                if (online) CHECK(clean && w.Running() == 0 && w.Stored().empty());
                CHECK(o.Finish() && o.Sound(400) && o.Count(Kind::NotDone) == 3);
                CHECK(std::chrono::steady_clock::now() - begin < std::chrono::seconds(online ? 20 : 4));
                rented = w.Rented();
            }
            if (online) continue;
            if (rented > 0 && phase != RunPhase::Renting) CHECK(w.Running() == 1 && w.Stored().size() == 1);
            // The next start finds it.
            w.hang = false;
            Owner next(w);
            CHECK(next.run.FindLeftovers() != 0 && next.Until([&] { return !next.others.empty(); }));
            RunEvent const found = std::move(next.others[0]);
            CHECK(found.kind == Kind::Leftovers && !found.problem && found.leftovers.running.size() == static_cast<size_t>(w.Running()));
            if (found.leftovers.running.empty()) continue;
            next.others.clear();
            CHECK(next.run.Destroy(found.leftovers.running) != 0 && next.Until([&] { return !next.others.empty(); }));
            CHECK(next.others[0].kind == Kind::Destroyed && !next.others[0].problem && w.Running() == 0 && w.Stored().empty());
        }
}

TEST(run_owner_is_slow_or_fails)
{
    World w(200);
    Owner o(w);
    std::vector<uint64_t> told;
    o.save = [&](uint64_t id) { told.push_back(id); };
    CHECK(o.run.Start(o.Request(4)) == RunStart::Ok && o.Until([&] { return told.size() == 4; }));
    o.Until([] { return false; }, 300); // a minute
    CHECK(w.Running() == 1 && o.ended.empty() && o.run.State().unsaved == 4 && o.run.State().taking);
    o.SaveFailed(told[0]);
    for (size_t i = 1; i < 4; ++i) o.Saved(told[i]);
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::None && w.Running() == 0);
    CHECK(o.run.State().failed == 1 && o.run.State().finished == 3 && o.run.State().unsaved == 0);
}

TEST(run_nothing_can_be_saved)
{
    World w;
    Owner o(w);
    o.save = [&](uint64_t id) { o.SaveFailed(id); };
    CHECK(o.run.Start(o.Request(12)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::None && o.run.State().failed == 12);
}

// A callback that does not return keeps the run from ending, but not the machine from being destroyed.
TEST(run_pixels_that_hang)
{
    World w;
    Owner o(w);
    std::atomic<bool> called{false}, go{false};
    RunRequest r = o.Request(2);
    r.pictures[1].picture.pixels = [&, pixels = r.pictures[1].picture.pixels] {
        called = true;
        while (!go) RealSleep(1);
        return pixels();
    };
    CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Until([&] { return called.load(); }));
    o.run.Stop();
    CHECK(o.Until([&] { return w.Running() == 0; }, 5000) && o.ended.empty());
    go = true;
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
}

TEST(run_owner_never_answers)
{
    World w;
    RunHost h = Host(w);
    h.saveMs = 5 * 60000;
    Owner o(w, h);
    std::vector<uint64_t> told;
    o.save = [&](uint64_t id) { told.push_back(id); };
    CHECK(o.run.Start(o.Request(9)) == RunStart::Ok && o.Finish() && o.Sound(200) && w.Running() == 0);
    if (o.End() != RunError::NotSaved && !o.ended.empty())
        std::printf("  end %d '%s' '%s'\n", static_cast<int>(o.End()), o.ended[0].problem.code.c_str(), o.ended[0].problem.text.c_str());
    CHECK(o.End() == RunError::NotSaved);
    CHECK(told.size() == 5 && o.Count(Kind::Done) == 5 && o.Count(Kind::NotDone) == 4);
    CHECK(w.rentals[0].to - w.rentals[0].from < 9 * 60000 && o.run.State().unsaved == 5);
    o.Saved(told[0]); // late is not lost
    CHECK(o.run.State().finished == 1 && o.run.State().unsaved == 4);

    // But it does not answer for a picture of the next run with the same number.
    std::map<uint64_t, RunTicket> const before = o.tickets;
    o.last.clear(), o.samples.clear(), told.clear();
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Until([&] { return told.size() == 1; }));
    for (auto const& [id, ticket] : before) o.run.Saved(ticket), o.run.SaveFailed(ticket);
    o.run.Saved({});
    CHECK(o.run.State().unsaved == 1 && o.run.State().finished == 0 && o.run.State().failed == 0);
    o.Saved(1);
    CHECK(o.Finish(2) && o.End() == RunError::None && o.run.State().finished == 1);
}

TEST(run_leftovers_block_a_run)
{
    World w;
    {
        std::lock_guard lock(w.m);
        std::string const label = "srup-0123456789abcdef-0000000000000001";
        w.vast.machines[700] = {label, false, 55, 0.1};
        w.vast.maxOurs = 1;
        w.stored[label] = {label, 5, 55, 0.1, 1800000000, 700, 1800000000, true};
    }
    Owner o(w);
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::OpenRental && o.Count(Kind::NotDone) == 2 && w.Running() == 1);
    CHECK(o.ended[0].confirmed && o.run.State().cost == 0 && o.run.State().unsettled.empty());
    CHECK(o.run.FindLeftovers() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].leftovers.running.size() == 1);
    std::vector<VastRental> const found = o.others[0].leftovers.running;
    o.others.clear();
    // A search that hangs: the destroying behind it shows at once, or the window would close as if nothing were left to do.
    w.hang = true;
    int const calls = w.calls;
    CHECK(o.run.TestKey() != 0 && o.Until([&] { return w.calls > calls; }));
    uint64_t const request = o.run.Destroy(found);
    CHECK(request != 0 && o.run.Start(o.Request(2)) == RunStart::Busy);
    CHECK(o.run.State().phase == RunPhase::Destroying);
    w.hang = false;
    CHECK(o.Until([&] { return !o.others.empty(); }) && !o.others[0].problem);
    o.others.clear();
    CHECK(o.Until([&] { return !o.others.empty(); }) && o.others[0].request == request && o.others[0].machine.id == 700 && !o.others[0].problem);
    CHECK(w.Running() == 0);
    o.last.clear(), o.samples.clear();
    CHECK(o.Until([&] { return o.run.Start(o.Request(2)) == RunStart::Ok; }) && o.Finish(2) && o.End() == RunError::None);
}

TEST(run_looks)
{
    World w;
    RunHost h = Host(w);
    std::atomic<bool> key{true};
    h.transport = [&]() -> std::unique_ptr<VastTransport> { return key ? std::make_unique<Transport>(w) : nullptr; };
    Owner o(w, h);
    VastNeeds needs;
    needs.gpuRamMiB = 12000;
    VastLimits limits;
    limits.ignoredByHand = {38778, 1, 2};
    // The second search takes the place of the first; the others are answered in order.
    w.hang = true;
    uint64_t const a = o.run.TestKey();
    CHECK(o.Until([&] { return w.calls > 0; }));
    uint64_t const b = o.run.Search(needs, limits), c = o.run.FindLeftovers(), d = o.run.Search(needs, limits);
    w.hang = false;
    CHECK(o.Until([&] { return o.others.size() == 4; }));
    CHECK(o.others[0].request == a && o.others[1].request == b && o.others[2].request == c && o.others[3].request == d);
    CHECK(o.others[1].problem.kind == RunError::Cancelled && o.others[1].offers.empty());
    CHECK(!o.others[2].problem && !o.others[3].problem && o.others[3].offers.size() == 3 && o.others[3].ignored == 3);
    o.others.clear();
    CHECK(o.run.TestKey() != 0 && o.Until([&] { return !o.others.empty(); }) && !o.others[0].problem && o.others[0].account.credit == 12.5);
    limits.ignoredFile = "there/is/no/such/file.txt";
    CHECK(o.run.Search(needs, limits) != 0 && o.Until([&] { return o.others.size() == 2; }) && o.others[1].problem.kind == RunError::IgnoredList);
    key = false;
    o.others.clear();
    CHECK(o.run.TestKey() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].problem.kind == RunError::NoKey);
    CHECK(o.run.TestKey(std::make_shared<Transport>(w)) != 0 && o.Until([&] { return o.others.size() == 2; }) && !o.others[1].problem);
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.End() == RunError::NoKey && o.Sound());
}

TEST(run_keys_first)
{
    World w;
    RunHost h = Host(w);
    h.ssh = [](std::string& problem) -> std::optional<RunSsh> {
        problem = "no ssh-keygen";
        return {};
    };
    Owner o(w, h);
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::SshKeys && o.ended[0].problem.text == "no ssh-keygen");
    CHECK(w.calls == 0 && o.run.State().cost == 0);
}

TEST(run_watchdog_is_told)
{
    for (char const* state : {"no_key", "failing", "ok"})
    {
        World w;
        w.onRent = [&](Worker& x, int) { x.watchdog = state; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.Sound());
        bool const bad = std::string(state) != "ok";
        CHECK(o.others.size() == (bad ? 1u : 0u));
        if (bad) CHECK(o.others[0].kind == Kind::Watchdog && o.others[0].watchdog == o.run.State().watchdog);
    }
}

// Each machine is warned about.
TEST(run_watchdog_of_each_machine)
{
    World w;
    w.onRent = [](Worker& x, int n) { x.watchdog = "no_key", x.loadError = n == 1 ? "download" : ""; };
    Owner o(w);
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.Sound() && w.Rented() == 2);
    CHECK(o.others.size() == 2 && o.others[0].kind == Kind::Watchdog && o.others[1].kind == Kind::Watchdog);
}

// One that says nothing cannot be relied on. It is no news before there was a connection.
TEST(run_watchdog_that_says_nothing)
{
    World w(100);
    Records records;
    w.onRent = [](Worker& x, int n) {
        x.watchdog = "";
        if (n == 1) x.loadError = "download";
        if (n == 2) x.failure = Failure::NotReady;
    };
    {
        Owner o(w, records.In(Host(w)));
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok);
        CHECK(o.Until([&] { return o.others.size() == 1 || !o.ended.empty(); }) && o.others.size() == 1 && o.others[0].kind == Kind::Watchdog);
        // The second machine has said nothing yet, and what the first one did not say is not its fault. The first one's trouble is a
        // detail too, for as long as it is destroyed.
        RunState s;
        CHECK(o.Until([&] {
            s = o.run.State();
            return (w.Rented() == 2 && s.machines == 2 && s.phase == RunPhase::Connecting && !s.detail.empty()) || !o.ended.empty();
        }) && o.ended.empty());
        CHECK(s.rented && !s.connected && !s.welcomed && !CannotDestroyItself(s) && o.others.size() == 1);
        auto const worker = w.Last();
        {
            std::lock_guard lock(worker->m);
            worker->holdWork = true, worker->failure = Failure::None;
        }
        CHECK(o.UntilPhase(RunPhase::Working) && o.others.size() == 2 && o.others[1].watchdog == RemoteMachine::Watchdog::Unknown);
        s = o.run.State();
        CHECK(s.connected && s.welcomed && s.watchdog == RemoteMachine::Watchdog::Unknown && CannotDestroyItself(s));
        {
            std::lock_guard lock(worker->m);
            worker->cut = true;
            worker->Drop();
        }
        CHECK(o.Until([&] { return !o.run.State().connected; }));
        s = o.run.State();
        CHECK(s.rented && s.welcomed && CannotDestroyItself(s)); // now it matters
        {
            std::lock_guard lock(worker->m);
            worker->cut = false, worker->holdWork = false;
            worker->cv.notify_all();
        }
        CHECK(o.Finish() && o.Sound() && o.Count(Kind::Done) == 2 && o.others.size() == 2); // the same is not said twice
        CHECK(!CannotDestroyItself(o.run.State()));
    }
    std::string const text = records.Text();
    char const said[] = "The machine does not say whether it can destroy itself\n";
    CHECK(InOrder(text, {"Asking for vast.ai machine 100", said, "Asking for vast.ai machine 101", said}));
    CHECK(text.find(said, text.find(said, text.find(said) + 1) + 1) == std::string::npos);
}

namespace
{
    // A machine of an earlier start that was rented with the key "a", while the key now is another account's.
    void OtherKeysMachine(World& w)
    {
        std::lock_guard lock(w.m);
        std::string const label = "srup-0123456789abcdef-0000000000000001";
        w.vast.mark = "a", w.stranger.mark = "b", w.strangersKey = true;
        w.stranger.asks = w.vast.asks;
        w.vast.machines[700] = {label, false, 55, 0.1};
        VastEntry e{label, 5, 55, 0.1, 1, 700, 1, true};
        e.key = "a";
        w.stored[label] = e;
    }
    RunEvent Answer(Owner& o, uint64_t request)
    {
        RunEvent e;
        CHECK(request != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].request == request);
        if (!o.others.empty()) e = std::move(o.others[0]);
        o.others.clear();
        return e;
    }
}

TEST(run_machine_of_another_key)
{
    World w(2000);
    OtherKeysMachine(w);
    Owner o(w);
    RunEvent const left = Answer(o, o.run.FindLeftovers());
    CHECK(!left.problem && left.leftovers.running.empty() && left.leftovers.possible.size() == 1 && left.leftovers.possible[0].OtherKey());
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.End() == RunError::OpenRental);
    RunEvent const kept = Answer(o, o.run.Destroy(left.leftovers.possible));
    CHECK(kept.kind == Kind::Destroyed && kept.problem.kind == RunError::OtherKey);
    CHECK(o.Until([&] { return o.run.State().phase == RunPhase::Idle; }));
    RunState s = o.run.State();
    CHECK(s.unsettled.size() == 1 && s.unsettled[0].last.kind == RunError::OtherKey && !KeepAwake(s) && !LookAgain(kept.problem.kind, {}));
    // More than an hour: vast.ai is not asked, and the window hears nothing.
    while (o.Step(0)) {}
    int const calls = w.calls;
    size_t events = 0;
    for (int64_t const end = w.clock.NowMs() + 4000000; w.clock.NowMs() < end;)
    {
        events += o.Step(1);
        CHECK(o.run.State().phase == RunPhase::Idle);
    }
    CHECK(w.calls == calls && events == 0 && w.Stored().size() == 1 && w.stranger.Count("DELETE") == 0);
    // Asked for, it is looked for again.
    CHECK(o.run.DestroyAgain() && o.Until([&] { return !o.others.empty(); }) && o.others[0].problem.kind == RunError::OtherKey && w.calls > calls);
    o.others.clear();
    // The key that rented it is back: nobody has to ask.
    {
        std::lock_guard lock(w.m);
        w.strangersKey = false;
    }
    CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0 && w.Stored().empty());
    CHECK(o.Until([&] { return !o.others.empty(); }) && o.others[0].kind == Kind::Destroyed && !o.others[0].problem);
}

// While vast.ai cannot be reached it is not known whether the key shows the machine: that is found out later.
TEST(run_other_key_that_could_not_look)
{
    World w(2000);
    OtherKeysMachine(w);
    Owner o(w);
    std::vector<VastRental> const found = Answer(o, o.run.FindLeftovers()).leftovers.possible;
    {
        std::lock_guard lock(w.m);
        w.offline = true;
    }
    CHECK(Answer(o, o.run.Destroy(found)).problem.kind == RunError::OtherKey);
    int const calls = w.calls;
    CHECK(o.Until([&] { return w.calls > calls + 3; }));
    {
        std::lock_guard lock(w.m);
        w.offline = false;
        w.stranger.machines[700] = w.vast.machines[700]; // the same account after all
        w.vast.machines.erase(700);
    }
    CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Stored().empty());
    std::lock_guard lock(w.m);
    CHECK(w.stranger.Ours() == 0 && w.stranger.Count("DELETE") == 1 && w.stranger.foreignDeletes == 0);
}

TEST(run_forget)
{
    World w(2000);
    OtherKeysMachine(w);
    std::string const label = w.stored.begin()->first;
    std::atomic<bool> key{true};
    RunHost h = Host(w);
    h.transport = [&]() -> std::unique_ptr<VastTransport> { return key ? std::make_unique<Transport>(w) : nullptr; };
    Owner o(w, h);
    std::vector<VastRental> const found = Answer(o, o.run.FindLeftovers()).leftovers.possible;
    CHECK(Answer(o, o.run.Destroy(found)).problem.kind == RunError::OtherKey && o.run.State().unsettled.size() == 1);
    int const calls = w.calls;
    // Without a key, and with the one that can tell: nothing is forgotten.
    key = false;
    RunEvent e = Answer(o, o.run.Forget(label));
    CHECK(e.kind == Kind::Forgotten && e.problem.kind == RunError::NoKey && e.machine.label == label && w.Stored().size() == 1 && o.run.State().unsettled.size() == 1);
    key = true;
    {
        std::lock_guard lock(w.m);
        w.stranger.mark = "a";
    }
    e = Answer(o, o.run.Forget(label));
    CHECK(e.problem.kind == RunError::OpenRental && w.Stored().size() == 1 && o.run.State().unsettled.size() == 1);
    {
        std::lock_guard lock(w.m);
        w.stranger.mark = "b";
    }
    // Nothing else goes with it, and a Destroy that waits behind it has its event.
    uint64_t const forget = o.run.Forget(label);
    e = Answer(o, forget);
    CHECK(!e.problem && e.machine.label == label && e.machine.machine == 55 && w.Stored().empty() && o.run.State().unsettled.empty());
    CHECK(w.stranger.Count("DELETE") == 0 && w.Running() == 1);
    CHECK(w.calls >= calls);
    CHECK(!Answer(o, o.run.Forget(label)).problem); // twice
    // Now there may be a run, and none is given up during it.
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.run.Forget(label) == 0 && o.Finish() && o.End() != RunError::OpenRental);
}

// Without a debt: only a note, which the window knows from a search.
TEST(run_forget_a_note)
{
    World w;
    OtherKeysMachine(w);
    std::string const label = w.stored.begin()->first;
    Owner o(w);
    CHECK(!Answer(o, o.run.Forget(label)).problem && w.Stored().empty() && w.calls == 0);
    CHECK(o.run.State().unsettled.empty() && Answer(o, o.run.FindLeftovers()).leftovers.possible.empty());
}

TEST(run_forget_and_destroy)
{
    World w;
    OtherKeysMachine(w);
    std::string const label = w.stored.begin()->first;
    Owner o(w);
    std::vector<VastRental> const found = Answer(o, o.run.FindLeftovers()).leftovers.possible;
    CHECK(Answer(o, o.run.Destroy(found)).problem.kind == RunError::OtherKey);
    w.hang = true;
    int const calls = w.calls;
    CHECK(o.run.TestKey() != 0 && o.Until([&] { return w.calls > calls; }));
    uint64_t const forget = o.run.Forget(label), destroy = o.run.Destroy(found);
    w.hang = false;
    CHECK(o.Until([&] { return o.others.size() == 3; }) && o.others[0].kind == Kind::KeyTested);
    CHECK(o.others[1].request == destroy && o.others[1].problem.kind == RunError::OtherKey && o.others[2].request == forget && !o.others[2].problem);
    CHECK(o.Until([&] { return o.run.State().phase == RunPhase::Idle; }) && o.run.State().unsettled.empty() && w.Stored().empty());
}

// The machine of a run whose key was exchanged before it was gone.
TEST(run_machine_whose_key_was_exchanged)
{
    World w(1000);
    w.vast.mark = "a", w.stranger.mark = "b";
    std::atomic<bool> broken{true};
    w.vast.fault = [&](std::string const& method, std::string const&) { return broken && method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
    Records records;
    {
        Owner o(w, records.In(Host(w)));
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && !o.ended[0].confirmed);
        {
            std::lock_guard lock(w.m);
            w.strangersKey = true;
        }
        CHECK(o.Until([&] { return o.run.State().unsettled.at(0).last.kind == RunError::OtherKey; }));
        CHECK(o.run.State().rented && w.Stored().size() == 1 && w.stranger.Count("DELETE") == 0);
        std::string const label = o.run.State().unsettled.at(0).label;
        while (o.Step(0)) {}
        o.others.clear();
        CHECK(!Answer(o, o.run.Forget(label)).problem);
        RunState const s = o.run.State();
        CHECK(s.unsettled.empty() && !s.rented && w.Stored().empty() && w.Running() == 1);
    }
    CHECK(InOrder(records.Text(), {"A MACHINE MAY STILL BE RUNNING", "The machine is given up: the user says that it is gone, and vast.ai has not confirmed it\n"}));
}

TEST(run_mark_goes_at_every_end)
{
    for (int way = 0; way < 7; ++way)
    {
        World w(way == 4 ? 1000 : 400);
        Records records;
        if (way == 2) w.onRent = [](Worker& x, int) { x.loadError = "download"; };
        if (way == 3) for (auto& [id, ask] : w.vast.asks) ask.taken = true;
        if (way == 4) w.vast.fault = [](std::string const& method, std::string const&) { return method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
        if (way == 1 || way == 5 || way == 6) w.onRent = [](Worker& x, int) { x.holdWork = true; };
        {
            Owner o(w, records.In(Host(w)));
            CHECK(o.run.Start(o.Request(2)) == RunStart::Ok);
            if (way != 3) CHECK(o.Until([&] { return !records.MarkText().empty() || !o.ended.empty(); }));
            if (way == 1 || way == 5 || way == 6) CHECK(o.UntilPhase(RunPhase::Working));
            if (way == 1) o.run.Stop(true);
            if (way == 5) w.TakeAway();
            if (way == 6) CHECK(o.run.Shutdown()); // the application is closed or updated
            else
            {
                CHECK(o.Finish());
                CHECK(o.Until([&] { return !fs::exists(records.Mark()); })); // and not only when the application ends
            }
            CHECK(o.interrupted.empty());
        }
        CHECK(!fs::exists(records.Mark()) && records.Files().size() == 1);
        World next; // the application starts again
        Owner o(next, records.In(Host(next)));
        CHECK(!Answer(o, o.run.FindLeftovers()).problem && o.interrupted.empty());
    }
    // A run that never came to a machine has none, and takes none away.
    World w;
    Records records;
    RunHost h = records.In(Host(w));
    auto const journal = std::make_shared<Journal>(w);
    h.journal = journal;
    journal->inUse = true;
    records.PutMark("{\"time\": 1798230114, \"saved\": 2}\n");
    Owner o(w, h);
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.End() == RunError::JournalInUse && o.interrupted.empty() && fs::exists(records.Mark()));
}

TEST(run_that_was_cut_off)
{
    World w;
    Records records, crashed;
    // It holds after the second one: with a third the mark would say 2 for a moment only, which a busy computer does not see.
    w.onRent = [](Worker& x, int) { x.error = [&x](int nth) { x.holdWork = nth == 2; return ""; }; };
    {
        Owner o(w, records.In(Host(w)));
        o.save = [&](uint64_t id) { o.run.Saved(o.tickets[id], true); };
        w.clock.Sleep(5000); // this clock begins at 0, which is no time in the mark
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        std::string text;
        CHECK(o.Until([&] { return (text = records.MarkText()).find("\"saved\": 2") != std::string::npos || !o.ended.empty(); }) && o.ended.empty());
        CHECK(o.run.State().finished >= 2);
        crashed.PutMark(text); // what a crash would leave
        o.run.Stop(true);
        CHECK(o.Finish());
    }
    World next;
    Owner o(next, crashed.In(Host(next)));
    CHECK(Answer(o, o.run.TestKey()).kind == Kind::KeyTested && o.interrupted.empty() && fs::exists(crashed.Mark())); // that does not look
    CHECK(!Answer(o, o.run.FindLeftovers()).problem);
    CHECK(o.interrupted.size() == 1 && o.interrupted[0].interrupted.since > 0 && o.interrupted[0].interrupted.saved == 2 && !fs::exists(crashed.Mark()));
    // Once, whatever turns up there later.
    crashed.PutMark("{\"time\": 1798230114, \"saved\": 2}\n");
    CHECK(!Answer(o, o.run.FindLeftovers()).problem && o.interrupted.size() == 1 && fs::exists(crashed.Mark()));
    // And its own run makes its own.
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.Until([&] { return !fs::exists(crashed.Mark()); }) && o.interrupted.size() == 1);
}

// Nobody has looked before the next run begins.
TEST(run_cut_off_before_the_next_one)
{
    World w;
    Records records;
    records.PutMark("{\"time\": 1798230114, \"saved\": 7}\n");
    {
        Owner o(w, records.In(Host(w)));
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.End() == RunError::None);
        CHECK(o.interrupted.size() == 1 && o.interrupted[0].interrupted.since == 1798230114 && o.interrupted[0].interrupted.saved == 7);
    }
    CHECK(!fs::exists(records.Mark()));
}

TEST(run_mark_of_another_copy)
{
    World w;
    Records records;
    std::string const text = "{\"time\": 1798230114, \"saved\": 7}\n";
    records.PutMark(text);
    RunHost h = records.In(Host(w));
    auto const journal = std::make_shared<Journal>(w);
    h.journal = journal;
    journal->inUse = true;
    Owner o(w, h);
    for (int i = 0; i < 3; ++i) CHECK(Answer(o, o.run.FindLeftovers()).problem.kind == RunError::JournalInUse);
    CHECK(o.interrupted.empty() && records.MarkText() == text);
    // That one was cut off, and this one comes after it.
    journal->inUse = false;
    CHECK(!Answer(o, o.run.FindLeftovers()).problem && o.interrupted.size() == 1 && !fs::exists(records.Mark()));
}

TEST(run_mark_without_a_number)
{
    {
        World w;
        Records records;
        records.PutMark("{\"time\": 17982");
        Owner o(w, records.In(Host(w)));
        CHECK(!Answer(o, o.run.FindLeftovers()).problem && o.interrupted.size() == 1 && o.interrupted[0].interrupted.since == 0 && !o.interrupted[0].interrupted.saved);
        CHECK(!fs::exists(records.Mark()));
    }
    for (std::optional<bool> const where : {std::optional<bool>{}, std::optional<bool>{false}}) // not said, or only in memory
    {
        World w;
        Records records;
        w.onRent = [](Worker& x, int) { x.error = [&x](int nth) { x.holdWork = nth == 2; return ""; }; };
        Owner o(w, records.In(Host(w)));
        o.save = [&](uint64_t id) { o.run.Saved(o.tickets[id], where); };
        CHECK(o.run.Start(o.Request(4)) == RunStart::Ok);
        CHECK(o.Until([&] {
            std::string const text = records.MarkText();
            return o.run.State().finished > 0 && !text.empty() && text.find("saved") == std::string::npos;
        }));
        o.run.Stop(true);
        CHECK(o.Finish());
    }
}

// Whatever is thrown, wherever: the machine goes away.
TEST(run_exceptions)
{
    int threw = 0;
    for (int at = 1; at < 14; ++at)
    {
        World w(at == 1 ? 5000 : 1000);
        int n = 0;
        w.onCall = [&](std::string const&, std::string const&) {
            if (++n == at) throw std::runtime_error("thrown by the test");
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok);
        // With the first call it stays unclear for an hour whether there is a machine.
        bool const good = o.Finish() && o.Sound(400) && o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0 && w.Stored().empty();
        if (!good) std::printf("  call %d, end %d\n", at, static_cast<int>(o.End()));
        CHECK(good);
        threw += o.End() == RunError::Internal;
    }
    CHECK(threw >= 3);
    for (int where = 0; where < 3; ++where)
    {
        World w;
        RunHost h = Host(w);
        if (where == 0) h.ssh = [](std::string&) -> std::optional<RunSsh> { throw std::runtime_error("x"); };
        if (where == 1)
            h.ssh = [](std::string&) {
                return RunSsh{vast_fake::kSshKey, [](std::vector<VastSsh> const&) -> std::unique_ptr<RemoteLink> { throw 1; }};
            };
        if (where == 2) h.notify = [] { throw 2; };
        Owner o(w, h);
        RunRequest r = o.Request(2);
        r.pictures[0].picture.pixels = []() -> RemotePixels { throw std::runtime_error("no picture"); };
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.Sound() && w.Running() == 0);
        CHECK(o.End() == (where == 2 ? RunError::None : RunError::Internal));
        if (where == 2) CHECK(o.problems[1].kind == RunError::NoPixels && o.Count(Kind::Done) == 1);
    }
}

// ---- what two reviews found

// vast.ai's price of the running machine is nonsense: the limit still counts with the offer's.
TEST(run_price_that_is_no_price)
{
    for (double const price : {0.0, -5.0})
    {
        World w(800);
        for (VastOffer& f : w.offers) f.estimate.cost = 0.01;
        w.vast.rented = [&](vast_fake::Machine& m) { m.price = price; };
        w.onRent = [](Worker& x, int) { x.tileMs = 20000; };
        Owner o(w);
        RunRequest r = o.Request(60);
        r.confirmedTotal = 0.04;
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.End() == RunError::CostLimit && w.Running() == 0);
        CHECK(o.run.State().cost > 0.025 && o.run.State().cost <= 0.04 && w.rentals[0].to - w.rentals[0].from < 0.04 / 0.1 * 3600000);
    }
}

// The answer to the rental is lost by an exception, vast.ai does not show the machine yet, and something in the journal misleads.
TEST(run_rental_is_known_by_its_label)
{
    for (int const why : {0, 1})
    {
        World w(1000);
        w.vast.showDelay = 60000;
        std::string const orphan = "srup-0123456789abcdef-0000000000000001";
        if (why == 1) w.vast.machines[700] = {orphan, false, 100, 0.1}; // an older one on the same physical machine, without an entry
        w.vast.after = [&](std::string const& method) {
            if (method != "PUT") return;
            if (why == 0)
                for (auto& [label, e] : w.stored) e = VastEntry{label}; // what is left of a damaged one
            throw std::runtime_error("thrown by the test");
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::Internal);
        CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }));
        std::lock_guard lock(w.m);
        w.vast.clock.ms = w.clock.NowMs();
        CHECK(w.vast.Ours() == why && w.vast.Count("DELETE") >= 1);
        if (why == 1) CHECK(w.vast.machines.count(700) && w.stored.count(orphan)); // only the user may decide about it
    }
}

// The owner's code for the connection hangs: the machine goes away all the same.
TEST(run_link_that_hangs)
{
    for (int const how : {0, 1, 2})
    {
        World w;
        RunHost h = Host(w);
        std::atomic<bool> called{false}, go{false};
        h.ssh = [&, ssh = h.ssh](std::string& problem) {
            auto r = ssh(problem);
            r->link = [&, link = r->link](std::vector<VastSsh> const& to) {
                called = true;
                while (!go) RealSleep(1);
                return link(to);
            };
            return r;
        };
        Owner o(w, h);
        RunRequest r = o.Request(2);
        if (how == 1) r.maxMinutes = 5;
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Until([&] { return called.load(); }) && w.Running() == 1);
        if (how == 0) o.run.Stop();
        if (how == 2) CHECK(!o.run.Shutdown(300));
        CHECK(o.Until([&] { return w.Running() == 0 && o.Count(Kind::NotDone) == 2; }, 5000) && o.ended.empty());
        go = true;
        CHECK(o.Finish() && o.Sound() && o.End() == (how == 1 ? RunError::TimeLimit : RunError::Stopped) && o.ended[0].confirmed);
    }
}

// It still hangs when the machine could not be destroyed at first: that is tried again all the same.
TEST(run_hanging_owner_and_a_machine_that_stays)
{
    for (bool const pixels : {false, true})
        for (bool const ask : {false, true})
        {
            World w(1000);
            std::atomic<bool> broken{true}, called{false}, go{false};
            std::atomic<int> calls{0};
            w.vast.fault = [&](std::string const& method, std::string const&) { return broken && method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
            RunHost h = Host(w);
            auto const hang = [&] {
                called = true, ++calls;
                while (!go) RealSleep(1);
            };
            if (!pixels)
                h.ssh = [&, ssh = h.ssh](std::string& problem) {
                    auto r = ssh(problem);
                    r->link = [&, link = r->link](std::vector<VastSsh> const& to) { return hang(), link(to); };
                    return r;
                };
            Owner o(w, h);
            RunRequest r = o.Request(2);
            if (pixels) r.pictures[1].picture.pixels = [&, give = r.pictures[1].picture.pixels] { return hang(), give(); };
            CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Until([&] { return called.load(); }));
            CHECK(!o.run.DestroyAgain() && o.run.State().rented);
            o.run.Stop();
            CHECK(o.Until([&] { return !o.run.State().unsettled.empty(); }, 5000) && o.ended.empty() && w.Running() == 1 && o.run.State().rented);
            if (ask)
            {
                CHECK(o.run.DestroyAgain() && o.Until([&] { return !o.others.empty(); }, 5000));
                CHECK(o.others.size() == 1 && o.others[0].kind == Kind::Destroyed && o.others[0].request != 0 && o.others[0].problem.kind == RunError::VastServer);
                o.others.clear();
            }
            if (ask) CHECK(o.run.DestroyAgain()); // before the retry can be faster
            broken = false;
            CHECK(o.Until([&] { return !o.others.empty(); }, 5000) && w.Running() == 0 && o.ended.empty());
            CHECK(o.others.size() == 1 && o.others[0].kind == Kind::Destroyed && !o.others[0].problem);
            RunState const s = o.run.State();
            CHECK(!s.rented && s.unsettled.empty() && s.running && !o.run.DestroyAgain() && o.run.Start(o.Request(2)) == RunStart::Busy);
            double const cost = s.cost;
            RealSleep(20);
            CHECK(o.run.State().cost == cost);
            go = true;
            CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped && o.ended[0].confirmed && w.Stored().empty());
            int const before = calls;
            RealSleep(20);
            CHECK(calls == before);
            o.last.clear(), o.samples.clear();
            CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish(2) && o.End() == RunError::None);
        }
}

// A machine asked for twice while it is being destroyed has one event, for the later number.
TEST(run_destroy_asked_twice)
{
    World w;
    {
        std::lock_guard lock(w.m);
        w.vast.machines[700] = {"srup-0123456789abcdef-0000000000000001", false, 55, 0.1};
    }
    Owner o(w);
    CHECK(o.run.FindLeftovers() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].leftovers.running.size() == 1);
    std::vector<VastRental> const found = o.others[0].leftovers.running;
    o.others.clear();
    int const before = w.calls;
    w.hang = true;
    uint64_t const first = o.run.Destroy(found);
    CHECK(first != 0 && o.Until([&] { return w.calls > before; }));
    uint64_t const second = o.run.Destroy(found);
    w.hang = false;
    CHECK(second > first && o.Until([&] { return w.Running() == 0 && o.run.State().phase == RunPhase::Idle; }));
    while (o.Step(20)) {}
    CHECK(o.others.size() == 1 && o.others[0].request == second && !o.others[0].problem);
}

// All pictures are cancelled while the first machine, which did not work, goes away: that is why the run ends.
TEST(run_cancelled_between_the_machines)
{
    World w(100);
    w.vast.goneDelay = 10000;
    w.onRent = [](Worker& x, int) { x.loadError = "download"; };
    Owner o(w);
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.UntilPhase(RunPhase::Destroying));
    CHECK(o.run.Cancel(1) && o.run.Cancel(2) && o.Finish() && o.Sound() && w.Rented() == 1);
    CHECK(o.End() == RunError::Cancelled && o.run.State().end.kind == RunError::Cancelled && o.ended[0].confirmed);
}

// "Try again" while leftovers are being destroyed is for the others too.
TEST(run_destroy_again_beside_another)
{
    World w(1000);
    w.vast.fault = [&](std::string const& method, std::string const&) { return method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
    Owner o(w);
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && !o.ended[0].confirmed);
    {
        std::lock_guard lock(w.m);
        w.vast.machines[700] = {"srup-0123456789abcdef-0000000000000001", false, 55, 0.1};
    }
    CHECK(o.run.FindLeftovers() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].leftovers.running.size() == 2);
    std::vector<VastRental> found = o.others[0].leftovers.running;
    std::erase_if(found, [](VastRental const& r) { return r.Id() != 700; });
    o.others.clear();
    uint64_t const request = o.run.Destroy(found);
    CHECK(request != 0 && o.run.DestroyAgain() && o.run.DestroyAgain());
    CHECK(o.Until([&] { return o.others.size() == 2; }, 10000));
    if (o.others.size() != 2) return;
    CHECK(o.others[0].request == request && o.others[0].machine.id == 700 && o.others[0].problem);
    CHECK(o.others[1].request > request && o.others[1].machine.id == w.rentals[0].id && o.others[1].problem);
    CHECK(o.run.State().unsettled.size() == 2);
    {
        std::lock_guard lock(w.m);
        w.vast.fault = {};
    }
    o.others.clear();
    CHECK(o.run.DestroyAgain() && o.Until([&] { return o.others.size() == 2; }) && !o.others[0].problem && !o.others[1].problem);
    CHECK(o.others[0].request == o.others[1].request && o.run.State().unsettled.empty() && w.Running() == 0);
}

// Events that come faster than they are dealt with do not keep Stop from being seen.
TEST(run_stop_in_a_flood)
{
    World w(100);
    w.onRent = [](Worker& x, int) { x.flood = true; };
    RunHost h = Host(w);
    h.notify = [] { RealSleep(2); };
    Owner o(w, h);
    CHECK(o.run.Start(o.Request(5)) == RunStart::Ok && o.UntilPhase(RunPhase::Working));
    o.Until([] { return false; }, 200);
    o.run.Stop();
    CHECK(o.Until([&] { return w.Running() == 0; }, 5000));
    if (auto const worker = w.Last()) worker->flood = false;
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
}

namespace
{
    // The owner's pixels, which count their copies, and whose end calls the controller.
    struct Pixels
    {
        std::function<RemotePixels()> give;
        std::atomic<int>* copies;
        std::shared_ptr<void> end;
        Pixels(std::function<RemotePixels()> g, std::atomic<int>& c, std::function<void()> atEnd) : give(std::move(g)), copies(&c), end(nullptr, [atEnd = std::move(atEnd)](void*) { atEnd(); }) {}
        Pixels(Pixels const& o) : give(o.give), copies(o.copies), end(o.end) { ++*copies; }
        Pixels(Pixels&&) = default;
        RemotePixels operator()() const { return give(); }
    };
    struct Ending : Transport
    {
        Ending(World& w, std::function<void()> f) : Transport(w), atEnd(std::move(f)) {}
        ~Ending() override { atEnd(); }
        std::function<void()> atEnd;
    };
}

// No object of the owner's is copied, or freed under a lock: its end may call the controller (which then would never return).
TEST(run_owners_objects_are_let_go_outside)
{
    World w;
    std::atomic<int> copies{0}, freed{0};
    Owner o(w);
    auto const atEnd = [&] { (void)o.run.State(), ++freed; };
    auto const picture = [&](uint64_t id) {
        RunPicture p = o.Picture(id);
        p.picture.pixels = Pixels(std::move(p.picture.pixels), copies, atEnd);
        return p;
    };
    CHECK(o.run.TestKey(std::make_shared<Ending>(w, atEnd)) != 0 && o.Until([&] { return freed == 1; }));
    RunRequest r = o.Request(3);
    for (RunPicture& p : r.pictures) p = picture(p.id);
    r.pictures.push_back(picture(4)), r.pictures.push_back(picture(5));
    int const before = copies;
    CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.run.Add(picture(6)) == RunAdd::Taken && o.run.Add(picture(7)) == RunAdd::Taken);
    CHECK(o.run.Cancel(7) && freed == 2);
    RunPicture again = picture(6);
    CHECK(o.run.Add(std::move(again)) == RunAdd::Duplicate && again.picture.pixels && freed == 2);
    again = {};
    CHECK(o.Finish() && o.Sound() && o.Count(Kind::Done) == 6 && copies == before);
    CHECK(o.Until([&] { return freed == 9; }, 5000));
}

// A result on a slow line is worth waiting for as long as it comes, but not for ever.
TEST(run_stop_waits_for_a_slow_result)
{
    for (int const how : {0, 1, 2, 3})
    {
        World w(200);
        w.onRent = [&](Worker& x, int) { x.trickleMs = how == 0 ? 3000 : how == 2 ? 6000 : 4000; }; // 8 KiB each
        Owner o(w);
        RunRequest r = o.Request(1);
        Sample& s = o.samples[1];
        s.w = how == 0 ? 90 : 110, s.h = 90, s.scale = how == 0 ? 2 : 4; // about 150 or 700 KB
        r.pictures[0].picture = s.picture();
        if (how == 2) r.maxMinutes = 6;
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok);
        CHECK(o.Until([&] { return o.seen[Kind::Downloading] > 0; }));
        int64_t const asked = w.clock.NowMs();
        if (how != 2) o.run.Stop();
        CHECK(o.UntilPhase(RunPhase::Fetching));
        if (how == 3) o.run.Stop(true);
        CHECK(o.Finish() && o.End() == (how == 2 ? RunError::TimeLimit : RunError::Stopped));
        int64_t const took = w.rentals[0].to - asked, all = w.rentals[0].to - w.rentals[0].from;
        bool good = o.Count(Kind::Done) == (how == 0 ? 1u : 0u);
        if (how == 0) good = good && took > 35000 && took < 180000;
        if (how == 1) good = good && took > 175000 && took < 240000;
        if (how == 2) good = good && all > 5 * 60000 && all < 6 * 60000;
        if (how == 3) good = good && took < 60000;
        if (!good) std::printf("  %d: %zu done, %lld ms\n", how, o.Count(Kind::Done), static_cast<long long>(took));
        CHECK(good);
    }
}

// What the machine has computed while there was no connection is asked for before it goes.
TEST(run_stop_without_a_connection)
{
    for (bool const back : {true, false})
    {
        World w(100);
        w.onRent = [](Worker& x, int) {
            x.holdWork = true;
            x.error = [&x](int n) { x.holdWork = n == 2; return ""; };
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(3)) == RunStart::Ok && o.Until([&] { return o.run.State().working == 3; }));
        CHECK(o.Until([&] { return o.seen[Kind::Queued] == 3; }));
        auto const worker = w.Last();
        {
            std::lock_guard lock(worker->m);
            worker->cut = true, worker->holdWork = false;
            worker->Drop();
            worker->cv.notify_all();
        }
        CHECK(o.Until([&] {
            std::lock_guard lock(worker->m);
            return worker->computed.size() == 2;
        }));
        CHECK(!o.run.State().connected && o.ended.empty());
        int64_t const asked = w.clock.NowMs();
        o.run.Stop();
        CHECK(o.UntilPhase(RunPhase::Fetching));
        if (back)
        {
            std::lock_guard lock(worker->m);
            worker->cut = false;
        }
        CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
        CHECK(o.Count(Kind::Done) == (back ? 2u : 0u) && o.Count(Kind::NotDone) == (back ? 1u : 3u) && w.clock.NowMs() - asked < 90000);
    }
}

// The worker's times overlap and the first one has the warm-up: that does not make a run end before its time.
TEST(run_forecast_is_by_throughput)
{
    size_t best = 0;
    for (int i = 0; i < 3 && best < 11; ++i) // a busy computer may upset it
    {
        World w(200);
        w.onRent = [](Worker& x, int) { x.tileMs = 15000, x.secondsFactor = 5, x.warmMs = 60000; };
        Owner o(w);
        RunRequest r = o.Request(11); // 60 seconds, and 30 for each: 390 of 600, with 90 kept for the end
        r.maxMinutes = 10;
        CHECK(o.run.Start(std::move(r)) == RunStart::Ok && o.Finish() && o.Sound());
        best = std::max(best, o.Count(Kind::Done));
        if (o.Count(Kind::Done) == 11) CHECK(o.End() == RunError::None);
    }
    std::printf("  %zu of 11\n", best);
    CHECK(best == 11);
}

TEST(run_last_answers_reach_the_machine)
{
    int acks = 0;
    for (int i = 0; i < 10; ++i)
    {
        World w;
        Owner o(w);
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.Sound());
        std::lock_guard lock(w.rentals[0].worker->m);
        acks += w.rentals[0].worker->acks;
    }
    std::printf("  %d of 10\n", acks);
    CHECK(acks >= 8);
}

#if !defined(_WIN32)
// Memory that runs out on the controller's thread, now and then, for this test.
namespace
{
    thread_local bool t_controller = false;
    std::atomic<unsigned> g_failing{0}; // every so many allocations on average; 0: none
    std::atomic<int> g_failed{0};
    thread_local std::minstd_rand t_dice;

    struct Spared
    {
        bool const before = std::exchange(t_controller, false);
        ~Spared() { t_controller = before; }
    };
}
#define SRUP_NOT_INLINE __attribute__((noinline)) // or GCC sees one of a pair without the other, and warns
SRUP_NOT_INLINE void* operator new(size_t n)
{
    unsigned const every = g_failing;
    if (every != 0 && t_controller && t_dice() % every == 0)
    {
        ++g_failed;
        throw std::bad_alloc();
    }
    if (void* const p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
SRUP_NOT_INLINE void operator delete(void* p) noexcept { std::free(p); }
SRUP_NOT_INLINE void operator delete(void* p, size_t) noexcept { std::free(p); }

TEST(run_out_of_memory)
{
    int failed = 0, done = 0, notDone = 0;
    Records records;
    for (unsigned seed = 1; seed <= 28; ++seed)
    {
        World w(1000);
        w.vast.runDelay = 0;
        RunHost h = Host(w);
        h.transport = [&w, seed]() -> std::unique_ptr<VastTransport> {
            t_controller = true; // called on that thread
            t_dice.seed(seed);
            struct Quiet : Transport
            {
                using Transport::Transport;
                VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override
                {
                    Spared const s;
                    return Transport::Call(method, path, body, stop);
                }
            };
            Spared const s;
            return std::make_unique<Quiet>(w);
        };
        h.ssh = [ssh = h.ssh](std::string& problem) {
            Spared const s;
            return ssh(problem);
        };
        struct QuietJournal : Journal
        {
            using Journal::Journal;
            bool Entries(std::vector<VastEntry>& out) override { Spared const s; return Journal::Entries(out); }
            bool Save(VastEntry const& e) override { Spared const s; return Journal::Save(e); }
            bool Close(std::string const& label) override { Spared const s; return Journal::Close(label); }
        };
        h.journal = std::make_shared<QuietJournal>(w);
        if (seed % 8 < 4) h = records.In(std::move(h)); // it may lack lines, and must not do more harm
        Owner o(w, h);
        int const before = g_failed;
        g_failing = seed % 4 == 0 ? 10 : seed % 4 == 1 ? 40 : seed % 4 == 2 ? 200 : 1000;
        bool good = o.run.Start(o.Request(6)) == RunStart::Ok && o.Finish();
        g_failing = 0;
        good = good && o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0;
        good = good && o.Sound(5000) && w.Stored().empty();
        if (!good) std::printf("  seed %u, end %d '%s'\n", seed, static_cast<int>(o.End()), o.ended.empty() ? "" : o.ended[0].problem.text.c_str());
        CHECK(good);
        failed += g_failed - before, done += static_cast<int>(o.Count(Kind::Done)), notDone += static_cast<int>(o.Count(Kind::NotDone));
    }
    std::printf("  %d failures, %d done, %d not\n", failed, done, notDone);
    CHECK(failed > 20 && done > 0 && notDone > 0);
}
#endif

TEST(run_random_faults)
{
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    std::atomic<int> rounds{0}, done{0}, notDone{0}, two{0}, open{0}, bad{0};
    std::mutex m;
    std::map<RunError, int> ends;
    std::atomic<unsigned> last{0};
    Records records; // several controllers write there at a time
    auto const round = [&] {
        unsigned const seed = ++last;
        ++rounds;
        std::mt19937 rng(seed), net(seed + 1000);
        auto const pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
        World w(1000);
        w.vast.runDelay = pick(3) * 10000;
        w.vast.showDelay = pick(3) ? 0 : 8000;
        int const badness = pick(4) * 8; // of 100 requests
        std::atomic<bool> quiet{false};
        w.vast.fault = [&](std::string const&, std::string const&) {
            if (quiet || static_cast<int>(net() % 100) >= badness) return Fault::None;
            return static_cast<Fault>(1 + net() % 8);
        };
        int const breaks = pick(6);
        w.onRent = [&](Worker& x, int n) {
            if (breaks == 0 && n == 1) x.loadError = "download";
            if (breaks == 1 && n == 1) x.failure = Failure::HostKey;
            if (breaks == 2) x.error = [](int k) { return k % 3 == 0 ? "engine" : ""; };
            x.tileMs = 1000;
        };
        Owner o(w, records.In(Host(w)));
        std::set<uint64_t> unsaved;
        o.save = [&](uint64_t id) { unsaved.insert(id); };
        RunRequest r = o.Request(1 + pick(8));
        if (pick(4) == 0) r.confirmedTotal = 0.05 + 0.01 * pick(4);
        bool good = o.run.Start(std::move(r)) == RunStart::Ok;
        uint64_t next = 100;
        good = good && o.Until([&] {
            if (!unsaved.empty() && pick(2) == 0)
            {
                pick(8) ? o.Saved(*unsaved.begin()) : o.SaveFailed(*unsaved.begin());
                unsaved.erase(unsaved.begin());
            }
            if (pick(12) == 0)
            {
                if (o.run.Add(o.Picture(next)) != RunAdd::Taken) o.samples.erase(next);
                ++next;
            }
            if (pick(40) == 0) o.run.Cancel(static_cast<uint64_t>(1 + pick(8)));
            if (pick(600) == 0) o.run.Stop(pick(2) == 0);
            if (auto const worker = pick(15) == 0 ? w.Last() : nullptr)
            {
                std::lock_guard lock(worker->m);
                pick(5) ? worker->Drop() : worker->Restart();
            }
            if (pick(1500) == 0) w.TakeAway();
            return !o.ended.empty() || next > 140;
        });
        good = good && o.Finish() && o.Sound(2000);
        two += w.Rented() > 1;
        done += static_cast<int>(o.Count(Kind::Done)), notDone += static_cast<int>(o.Count(Kind::NotDone));
        // Once vast.ai answers again, nothing stays.
        quiet = true;
        open += !o.run.State().unsettled.empty();
        good = good && o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0;
        if (!good) std::printf("  seed %u, end %d, breaks %d, badness %d\n", seed, static_cast<int>(o.End()), breaks, badness);
        bad += !good;
        std::lock_guard lock(m);
        ++ends[o.End()];
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < 3; ++i)
        threads.emplace_back([&] { while (std::chrono::steady_clock::now() < until) round(); });
    for (std::thread& t : threads) t.join();
    std::printf("  %d rounds, %d done, %d not, %d with two machines, %d not confirmed at first, %zu kinds of end\n", rounds.load(), done.load(), notDone.load(),
                two.load(), open.load(), ends.size());
    CHECK(bad == 0 && done > 0 && ends.size() > 1);
    CHECK(!records.Files().empty() && records.Files().size() < 30);
}
