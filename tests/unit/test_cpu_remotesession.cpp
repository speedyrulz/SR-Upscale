// The application's side of the worker protocol (src/app/RemoteSession.h) against a made-up worker in memory, on every
// system: what a real worker does not do is here (nonsense, damage, floods, silence, restarts at a chosen moment). The real
// worker's code is on the other end in src/worker/tests/remote_test.cpp (Linux), which also compiles this file.
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include "../../src/worker/tests/remote_common.h"
#include "../../src/worker/wire_frame.h"

using namespace remote_test;
namespace wire = srup::wire;
using wire::Json;
using Failure = RemoteLink::Failure;

namespace
{
    // ---- a connection in memory

    // One direction: at most `room` bytes under way. `cut`: the connection ends when so many bytes have gone through.
    struct Channel
    {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::vector<uint8_t>> bytes;
        size_t held = 0, begin = 0, room = 1 << 20;
        int64_t cut = -1;
        size_t perMs = 0; // bytes on a slow line; 0: at once
        double credit = 0; // of them, not yet used
        std::chrono::steady_clock::time_point counted{};
        bool closed = false;

        void Close()
        {
            std::lock_guard lock(m);
            closed = true;
            cv.notify_all();
        }
        bool Write(std::span<uint8_t const> in)
        {
            std::unique_lock lock(m);
            cv.wait(lock, [&] { return closed || held < room; });
            if (closed) return false;
            size_t n = in.size();
            if (cut >= 0) n = static_cast<size_t>(std::min<int64_t>(cut, static_cast<int64_t>(n)));
            if (n > 0) bytes.emplace_back(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(n));
            held += n;
            if (cut >= 0) cut -= static_cast<int64_t>(n);
            cv.notify_all();
            return n == in.size();
        }
        size_t Read(std::span<uint8_t> into)
        {
            std::unique_lock lock(m);
            cv.wait(lock, [&] { return closed || held > 0; });
            if (held == 0 || closed) return 0;
            std::vector<uint8_t>& first = bytes.front();
            size_t n = std::min(into.size(), first.size() - begin);
            if (perMs > 0)
            {
                // By the time that really passed: a sleep of 2 ms may take 16 on Windows. An idle line saves nothing up.
                for (;;)
                {
                    auto const now = std::chrono::steady_clock::now();
                    double const ms = std::chrono::duration<double, std::milli>(now - counted).count();
                    counted = now;
                    credit = std::min(credit + ms * static_cast<double>(perMs), 50.0 * static_cast<double>(perMs));
                    if (credit >= 1) break;
                    lock.unlock(); // only the reader takes from the front
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    lock.lock();
                    if (closed) return 0;
                }
                n = std::min(n, static_cast<size_t>(credit));
                credit -= static_cast<double>(n);
            }
            std::copy_n(first.begin() + static_cast<std::ptrdiff_t>(begin), n, into.begin());
            begin += n, held -= n;
            if (begin == first.size()) bytes.pop_front(), begin = 0;
            cv.notify_all();
            return n;
        }
        bool Spent() // cut, and everything before that was read
        {
            std::lock_guard lock(m);
            return cut == 0 && held == 0;
        }
    };
    struct Wires
    {
        Channel up, down;
        void Close() { up.Close(), down.Close(); }
    };

    class MemoryPipe : public RemotePipe
    {
    public:
        explicit MemoryPipe(std::shared_ptr<Wires> w) : m_wires(std::move(w)) {}
        ~MemoryPipe() override { m_wires->Close(); }
        size_t Read(std::span<uint8_t> into) override
        {
            size_t const n = m_wires->down.Read(into);
            if (m_wires->down.Spent()) m_wires->Close();
            return n;
        }
        bool Write(std::span<uint8_t const> bytes) override
        {
            if (m_wires->up.Write(bytes)) return true;
            m_wires->Close();
            return false;
        }
        void Close() override { m_wires->Close(); }
        std::string Problem() override { return "the test's pipe ended"; }

    private:
        std::shared_ptr<Wires> m_wires;
    };

    // ---- the made-up worker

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
    Json Binding(double timestep = 0.25)
    {
        std::string const print = "sha256:" + std::string(64, 'a');
        return Object({{"engine", "1.2.3"},
                       {"transformer", Object({{"name", "t.safetensors"}, {"fingerprint", print}, {"bytes", 5}, {"generation", "B"}, {"variant", "4B"},
                                               {"precision", "int8-convrot"}})},
                       {"vae", Object({{"name", "v.safetensors"}, {"fingerprint", print}, {"bytes", 6}, {"layout", "bfl"}, {"precision", "fp16"}})},
                       {"int8_path", "fused"},
                       {"timestep", timestep},
                       {"attention", "flash2"}});
    }

    class StandIn : public RemoteLink
    {
    public:
        struct Picture
        {
            Json header;
            int w = 0, h = 0, scale = 0, low = 0;
            std::vector<uint8_t> rgb;
            std::vector<bool> have;
            std::string state = "receiving", code;
            int tiles = 0; // done, of 2
            std::vector<std::pair<Json, std::vector<uint8_t>>> parts;
        };

        ~StandIn() override
        {
            {
                std::lock_guard lock(m);
                if (now) now->Close();
            }
            for (std::thread& t : threads) t.join();
        }

        // What the tests change. The functions are called with `m` held.
        std::function<bool(std::string const& type, Json const& header)> onFrame;     // true: it is dealt with
        std::function<void(Json& header, std::vector<uint8_t>& data)> onSend;         // before a frame goes out
        std::function<void(Json& state)> onState;                                     // before a picture's state goes out, also in `welcome`
        std::function<std::string(Picture const&)> onRun;                             // "", an error code, "hold" or "die"
        std::function<std::vector<uint8_t>(int connection)> instead;                  // bytes in place of everything
        std::function<void(Wires&, int connection)> onConnect;
        std::deque<Failure> failures; // of the next connections; the last one stays when `keepFailing`
        bool keepFailing = false;
        int limit = 8;
        bool loads = true, quiet = false; // quiet: takes everything and says nothing
        std::string loadError;
        bool jpeg = true; // else it does not know that codec, and does not say which it knows, as the workers up to 0.6.0
        Json binding = Binding(), loadedBinding = Binding();

        // What they look at.
        std::map<std::string, int> computed; // by the hash of the pixels
        std::map<std::string, Picture> pictures;
        std::vector<std::string> types, cancelled;
        int connections = 0, twice = 0, mostHeld = 0;
        std::string boot = "boot-0";
        Json loaded; // the frame, or null
        std::mutex m;

        void Restart() // m held
        {
            boot = "boot-" + std::to_string(++m_boots);
            pictures.clear();
            loaded = {};
            Drop();
        }
        void Drop() // m held
        {
            if (now) now->Close();
        }
        void Say(Json header, std::vector<uint8_t> data = {}) // m held; to the current connection
        {
            if (onSend) onSend(header, data);
            std::string const head = wire::frame_head(header, data.size());
            if (!now) return;
            now->down.Write({reinterpret_cast<uint8_t const*>(head.data()), head.size()});
            if (!data.empty()) now->down.Write(data);
        }
        Json State(std::string const& id, Picture const& p, char const* type = "state")
        {
            Json j = Object({{"type", type}, {"id", id}, {"state", p.state}, {"tiles", 2}, {"tiles_done", p.state == "done" ? 2 : p.tiles}});
            if (p.state == "receiving")
            {
                Json missing = Json::array();
                for (size_t i = 0; i < p.have.size(); ++i)
                    if (!p.have[i]) missing.add(static_cast<int64_t>(i));
                j.set("missing", missing);
            }
            if (p.state == "failed") j.set("code", p.code), j.set("message", "no\nreason");
            if (p.state == "done")
            {
                j.set("width", p.w * p.scale), j.set("height", p.h * p.scale), j.set("parts", static_cast<int64_t>(p.parts.size()));
                j.set("low_bits", p.low), j.set("seconds", 0.5), j.set("binding", binding);
            }
            if (onState) onState(j);
            return j;
        }
        void Finish(std::string const& id, Picture& p) // m held
        {
            wire::PartGrid const grid{p.w * p.scale, p.h * p.scale};
            wire::Codec const codec = *wire::codec_from_name(Text(p.header, "codec"));
            for (int i = 0; i < grid.count(); ++i)
            {
                wire::PartRect const r = grid.rect(i);
                std::vector<float> v;
                for (int y = r.y; y < r.y + r.h; ++y)
                    for (int x = r.x; x < r.x + r.w; ++x)
                        for (int c = 0; c < 3; ++c)
                            v.push_back((static_cast<float>(p.rgb[static_cast<size_t>(3 * (y / p.scale * p.w + x / p.scale) + c)]) + 0.25f) / 255.0f);
                std::vector<uint8_t> hi(v.size()), lo(wire::low_bytes(v.size(), p.low));
                wire::to_fixed(v.data(), v.size(), p.low, hi.data(), lo.data());
                if (codec == wire::Codec::Webp) hi = *wire::encode_webp(hi.data(), r.w, r.h);
                if (codec == wire::Codec::Jpeg) hi = *wire::encode_jpeg(hi.data(), r.w, r.h, static_cast<int>(p.header.find("quality")->as_int().value_or(0)));
                int64_t const hiBytes = static_cast<int64_t>(hi.size());
                hi.insert(hi.end(), lo.begin(), lo.end());
                p.parts.emplace_back(Object({{"type", "result_part"}, {"id", id}, {"index", i}, {"codec", wire::codec_name(codec)}, {"hi_bytes", hiBytes},
                                             {"sha256", wire::sha256_hex(hi.data(), hi.size())}}),
                                     hi);
            }
            p.state = "done";
            Say(State(id, p));
            Say(State(id, p, "result"));
            auto const parts = p.parts;
            for (auto const& [header, data] : parts) Say(header, data);
        }
        void Fail(std::string const& id, Picture& p, std::string const& code)
        {
            p.state = "failed", p.code = code;
            Say(State(id, p));
        }
        void Error(char const* code, std::string const& id = {}, int index = -1)
        {
            Json j = Object({{"type", "error"}, {"code", code}, {"message", "because"}});
            if (!id.empty()) j.set("id", id);
            if (index >= 0) j.set("index", index);
            Say(j);
        }

        // ---- RemoteLink

        std::unique_ptr<RemotePipe> Connect(VastStop const&) override
        {
            std::lock_guard lock(m);
            ++connections;
            if (!failures.empty())
            {
                m_failure = failures.front();
                if (!keepFailing || failures.size() > 1) failures.pop_front();
                return nullptr;
            }
            m_failure = Failure::None;
            auto wires = std::make_shared<Wires>();
            if (now) now->Close();
            now = wires;
            if (onConnect) onConnect(*wires, connections);
            threads.emplace_back([this, wires, n = connections] { Serve(wires, n); });
            return std::make_unique<MemoryPipe>(wires);
        }
        Failure LastFailure() override { return m_failure; }
        std::string LastProblem() override { return m_failure == Failure::Rejected ? "Permission denied" : "nobody there"; }

    private:
        void Serve(std::shared_ptr<Wires> const& wires, int connection)
        {
            std::vector<uint8_t> other;
            {
                std::lock_guard lock(m);
                if (instead) other = instead(connection);
            }
            std::string const greeting(wire::kGreeting);
            wires->down.Write({reinterpret_cast<uint8_t const*>(greeting.data()), greeting.size()});
            if (!other.empty())
            {
                wires->down.Write(other);
                std::vector<uint8_t> sink(4096);
                while (wires->up.Read(sink) > 0) {}
                return;
            }
            wire::FrameReader reader;
            std::vector<uint8_t> buffer(100000);
            for (;;)
            {
                size_t const n = wires->up.Read(buffer);
                if (n == 0) return;
                std::span<uint8_t const> in(buffer.data(), n);
                while (reader.feed(in) == wire::FrameReader::Status::Frame)
                {
                    std::lock_guard lock(m);
                    if (now != wires) return;
                    On(reader.frame());
                }
                CHECK(reader.error().empty());
            }
        }

        void On(wire::Frame& f) // m held
        {
            Json const& h = f.header;
            types.push_back(f.type);
            if (quiet && f.type != "hello") return;
            if (onFrame && onFrame(f.type, h)) return;
            std::string const id = Text(h, "id");
            auto const it = pictures.find(id);
            if (f.type == "hello")
            {
                Json list = Json::array();
                for (auto const& [name, p] : pictures) list.add(State(name, p));
                Json hello = Object({{"type", "welcome"}, {"protocol", 1}, {"worker", "stand-in"}, {"api", 8}, {"boot", boot}, {"watchdog", "ok"}, {"gpu", Json()},
                            {"limits", Object({{"pictures", limit}, {"pixels_in", 1 << 26}, {"pixels_out", 1 << 28}, {"result_bytes", 1 << 30}})},
                            {"loaded", loaded}, {"pictures", list}});
                if (jpeg) hello.set("codecs", *Json::parse(R"(["raw","webp","jpeg"])"));
                Say(hello);
            }
            else if (f.type == "ping") Say(Object({{"type", "pong"}, {"n", *h.find("n")}}));
            else if (f.type == "load")
            {
                if (!loadError.empty()) return Error(loadError.c_str());
                if (loaded.is_null())
                    for (int i = 0; i < 3; ++i) Say(Object({{"type", "loading"}, {"stage", "load"}, {"file", "t"}, {"done", i}, {"total", 3}}));
                if (!loads) return;
                loaded = h;
                loaded.set("type", "loaded"), loaded.set("binding", loadedBinding);
                Say(loaded);
            }
            else if (f.type == "picture")
            {
                if (it != pictures.end()) return Say(State(id, it->second));
                if (static_cast<int>(pictures.size()) >= limit) return Error("limit", id);
                Picture p;
                p.header = h;
                p.w = Number(h, "width"), p.h = Number(h, "height"), p.scale = Number(h, "scale"), p.low = Number(h, "low_bits");
                p.rgb.resize(static_cast<size_t>(3) * static_cast<size_t>(p.w) * static_cast<size_t>(p.h));
                p.have.assign(static_cast<size_t>(wire::PartGrid{p.w, p.h}.count()), false);
                Say(State(id, p));
                pictures[id] = std::move(p);
                mostHeld = std::max(mostHeld, static_cast<int>(pictures.size()));
            }
            else if (f.type == "picture_part")
            {
                if (it == pictures.end()) return Error("unknown_id", id);
                Picture& p = it->second;
                size_t const i = static_cast<size_t>(Number(h, "index"));
                if (p.state != "receiving" || p.have[i])
                {
                    ++twice;
                    return;
                }
                wire::PartRect const r = wire::PartGrid{p.w, p.h}.rect(static_cast<int>(i));
                CHECK(wire::sha256_hex(f.data.data(), f.data.size()) == Text(h, "sha256"));
                CHECK(wire::decode_part(*wire::codec_from_name(Text(h, "codec")), f.data.data(), f.data.size(), r.w, r.h,
                                        &p.rgb[static_cast<size_t>(3 * (r.y * p.w + r.x))],
                                        static_cast<size_t>(3 * p.w)));
                p.have[i] = true;
                if (std::find(p.have.begin(), p.have.end(), false) != p.have.end()) return;
                std::string const sha = wire::sha256_hex(p.rgb.data(), p.rgb.size());
                CHECK(sha == Text(p.header, "sha256"));
                p.state = "queued";
                Say(State(id, p));
                p.state = "running";
                Say(State(id, p));
                std::string const how = onRun ? onRun(p) : std::string();
                if (how == "hold") return;
                if (how == "die") return Restart();
                if (!how.empty()) return Fail(id, p, how);
                ++computed[sha];
                Finish(id, p);
            }
            else if (f.type == "get")
            {
                if (it == pictures.end()) return Error("unknown_id", id);
                auto const parts = it->second.parts;
                for (Json const& i : *h.find("parts")->as_array())
                {
                    auto const& [header, data] = parts.at(static_cast<size_t>(i.as_int().value_or(-1)));
                    Say(header, data);
                }
            }
            else if (f.type == "cancel" || f.type == "ack")
            {
                if (f.type == "cancel") cancelled.push_back(id);
                if (id.empty()) pictures.clear();
                else pictures.erase(id);
            }
            else CHECK(!"a frame no client sends");
        }

        std::shared_ptr<Wires> now;
        std::vector<std::thread> threads;
        int m_boots = 0;
        std::atomic<Failure> m_failure{Failure::None};
    };

    // ---- a session with it

    struct Test
    {
        FastClock clock;
        StandIn worker; // set it up before Start
        RemoteOptions options;
        std::optional<RemoteSession> session;
        std::optional<Owner> owner;
        explicit Test(int speed = 100) : clock(speed) {}
        Owner& Start()
        {
            session.emplace(worker, RemoteLoad{}, options, &clock);
            return owner.emplace(*session);
        }
        // Also ends the worker's part, so that what it saw can be looked at.
        void Stop()
        {
            session->Close();
            RemoteEvent e;
            CHECK(!session->Next(e, 1000));
            owner.reset();
            session.reset();
        }
        // Until the owner has heard that so many pictures run; for workers that hold them.
        bool Running(size_t number)
        {
            std::set<uint64_t> running;
            return owner->until([&] {
                if (owner->last.kind == Kind::Running) running.insert(owner->last.picture);
                return running.size() >= number;
            });
        }
        // The worker's picture of that width. worker.m held.
        std::pair<std::string const, StandIn::Picture>& There(int width)
        {
            for (auto& p : worker.pictures)
                if (p.second.w == width) return p;
            throw std::runtime_error("the worker does not have this picture");
        }
        void Finish(int width) // these: worker.m held
        {
            auto& [id, p] = There(width);
            worker.Finish(id, p);
        }
        void Fail(int width, char const* code)
        {
            auto& [id, p] = There(width);
            worker.Fail(id, p, code);
        }
        // All its tiles are done, and it is being packed.
        void Pack(int width)
        {
            auto& [id, p] = There(width);
            p.tiles = 2;
            worker.Say(worker.State(id, p));
        }
        int ComputedMost()
        {
            std::lock_guard lock(worker.m);
            int most = 0;
            for (auto const& [sha, n] : worker.computed) most = std::max(most, n);
            return most;
        }
    };

    std::vector<Sample> const kFew = {{40, 30, 1, 4, 1}, {33, 47, 2, 8, 2, false}, {50, 20, 4, 0, 3}};

    std::vector<uint8_t> FrameBytes(Json const& header)
    {
        std::string const s = wire::frame_head(header);
        return {s.begin(), s.end()};
    }
}

TEST(session_batch)
{
    Test t(5); // it may be slow: sanitizers
    std::atomic<int> fetched{0};
    Owner& o = t.Start();
    for (Sample const& s : kFew) o.add(s, &fetched);
    o.add({2100, 40, 1, 4, 4}, &fetched);          // two parts each way
    o.add({1500, 1030, 2, 8, 5}, &fetched);        // one in, four out
    o.add({3, 1, 1, 4, 6}, &fetched);              // an odd number of values
    o.add({2049, 2049, 1, 4, 7, false}, &fetched); // four each way
    CHECK(o.run() && o.all_done());
    CHECK(o.seen.size() >= 9 && o.seen[0] == Kind::Connected && o.connected == 1 && o.lost == 0);
    RemoteTraffic const traffic = t.session->Traffic();
    CHECK(traffic.sent > 12u << 20 && traffic.received > 18u << 20);
    CHECK(fetched == 7 && t.ComputedMost() == 1);
    t.Stop();
    CHECK(t.worker.twice == 0 && t.worker.connections == 1);
}

// A machine that knows it makes the JPEG; of an older one the same pictures come without loss.
TEST(session_jpeg)
{
    for (bool const knows : {true, false})
    {
        Test t(5);
        t.worker.jpeg = knows;
        std::map<std::string, int> codecs; // of the results
        t.worker.onFrame = [&](std::string const& type, Json const& h) {
            if (type != "picture") return false;
            ++codecs[Text(h, "codec")];
            CHECK((h.find("quality") != nullptr) == (Text(h, "codec") == "jpeg"));
            return false;
        };
        Owner& o = t.Start();
        for (Sample s : {Sample{40, 30, 1, 0, 1, true, 98}, Sample{1500, 1030, 2, 0, 2, true, 75}, Sample{40, 31, 1, 0, 3, false, 100}, Sample{40, 32, 1, 8, 4}})
        {
            s.gets_jpeg = knows;
            o.add(s);
        }
        CHECK(o.run() && o.all_done() && o.lost == 0);
        t.Stop();
        CHECK(codecs == (knows ? std::map<std::string, int>{{"jpeg", 3}, {"webp", 1}} : std::map<std::string, int>{{"webp", 3}, {"raw", 1}}));
    }
    // damaged, it is asked for again; and one of the other kind is not taken for it
    for (bool const webp : {false, true})
    {
        Test t(200);
        int bad = 2;
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>& data) {
            if (Text(h, "type") != "result_part" || bad-- <= 0) return;
            if (webp) h.set("codec", "webp");
            else data.resize(data.size() - 2), h.set("hi_bytes", static_cast<int64_t>(data.size())), h.set("sha256", wire::sha256_hex(data.data(), data.size()));
        };
        Owner& o = t.Start();
        o.add({40, 30, 1, 0, 1, true, 98});
        CHECK(o.run() && o.all_done() && t.ComputedMost() == 1);
    }
    // what is no quality, or asks for low bits as well
    Test t(200);
    std::atomic<int> fetched{0};
    Owner& o = t.Start();
    o.add({5, 5, 1, 0, 1, true, 101}, &fetched);
    o.add({5, 5, 1, 0, 1, true, -1}, &fetched);
    o.add({5, 5, 1, 8, 1, true, 95}, &fetched);
    CHECK(o.run() && o.failed.size() == 3 && fetched == 0 && o.failed[3] == RemoteFailure::BadRequest);
}

// What the owner is told, in order.
TEST(session_events)
{
    Test t;
    Owner& o = t.Start();
    uint64_t const id = t.session->Add(Sample{2100, 40, 1, 4, 1}.picture());
    o.samples[id] = {2100, 40, 1, 4, 1};
    std::vector<Kind> kinds;
    RemoteEvent e;
    while (t.session->Next(e, 20000))
    {
        if (kinds.empty() || kinds.back() != e.kind) kinds.push_back(e.kind);
        CHECK((e.picture == id) == (e.kind >= Kind::Uploading));
        if (e.kind == Kind::Connected) CHECK(e.machine.worker == "stand-in" && e.machine.api == 8 && e.machine.watchdog == RemoteMachine::Watchdog::Ok);
        if (e.kind == Kind::Loading) CHECK(e.stage == "load" && e.file == "t" && e.total == 3);
        if (e.kind == Kind::Loaded) CHECK(e.binding.transformerName == "t.safetensors" && e.binding.timestep == 0 && e.binding.attention.empty());
        if (e.kind == Kind::Uploading) CHECK(e.total == 2 && e.done <= 2 && (e.done == 0) == (e.bytes == 0));
        if (e.kind == Kind::Running) CHECK(e.total == 2);
        if (e.kind == Kind::Downloading) CHECK(e.total == 2 && e.done <= 1);
        if (e.kind != Kind::Done) continue;
        CHECK(o.samples[id].right(e.result) && e.result.seconds == 0.5 && e.bytes > 0);
        RemoteBinding const& b = e.result.binding;
        CHECK(b.engine == "1.2.3" && b.transformerBytes == 5 && b.vaeBytes == 6 && b.generation == SRUP_GEN_B && b.variant == SRUP_VARIANT_4B);
        CHECK(b.precision == SRUP_PRECISION_INT8_CONVROT && b.int8Path == 1 && b.vaeLayout == SRUP_VAE_BFL && b.vaePrecision == SRUP_VAE_FP16);
        srup_file_info transformer, vae;
        srup_layer_source source;
        FillLayerSource(b, transformer, vae, source);
        CHECK(source.size == sizeof source && transformer.size == sizeof transformer && vae.size == sizeof vae);
        CHECK(source.transformer == &transformer && source.vae == &vae && source.int8_path == 1 && source.timestep == 0.25f);
        CHECK(std::string(transformer.fingerprint) == b.transformerFingerprint && std::string(vae.fingerprint) == b.vaeFingerprint);
        CHECK(std::string(source.transformer_name) == "t.safetensors" && std::string(source.attention) == "flash2");
        CHECK(transformer.kind == SRUP_FILE_TRANSFORMER && vae.kind == SRUP_FILE_VAE && transformer.file_bytes == 5 && vae.file_bytes == 6);
        break;
    }
    // progress that was not taken in time is left out, so only the order is certain
    std::vector<Kind> const order = {Kind::Connected, Kind::Loading, Kind::Loaded, Kind::Uploading, Kind::Queued, Kind::Running, Kind::Downloading, Kind::Done};
    std::vector<Kind> mine;
    for (Kind k : kinds)
        if (k >= Kind::Uploading) mine.push_back(k);
    CHECK(mine == std::vector<Kind>(order.begin() + 3, order.end()));
    CHECK(kinds.front() == Kind::Connected && kinds.back() == Kind::Done);
}

// The connection ends after every so many bytes, in either direction: everything still arrives, computed once.
TEST(session_cut)
{
    for (bool const up : {true, false})
    {
        int64_t whole = 0;
        int runs = 0, reconnected = 0;
        for (int64_t cut = -1; cut < whole; cut += cut < 0 ? 1 : cut < 400 ? 29 : 397)
        {
            Test t(400);
            t.worker.onConnect = [&](Wires& w, int connection) {
                if (connection == 1) (up ? w.up : w.down).cut = cut;
            };
            Owner& o = t.Start();
            for (Sample const& s : kFew) o.add(s);
            bool const good = o.run() && o.all_done();
            if (cut < 0) whole = static_cast<int64_t>(up ? t.session->Traffic().sent : t.session->Traffic().received);
            if (!good || t.ComputedMost() != 1) std::printf("  cut %s after %lld bytes\n", up ? "up" : "down", static_cast<long long>(cut)), o.say("cut");
            CHECK(good);
            CHECK(t.ComputedMost() == 1);
            reconnected += t.worker.connections > 1;
            ++runs;
            t.Stop();
            CHECK(t.worker.twice == 0);
        }
        CHECK(whole > 5000 && runs > 20 && reconnected > runs / 2);
    }
}

// What arrives while the session's thread is busy waits, within a limit. Busy, here: with freeing the pixels.
TEST(session_inbox)
{
    Test t(5);
    t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
    std::atomic<bool> busy{false}, go{false};
    Owner& o = t.Start();
    Sample const s = {40, 30, 1, 4, 1};
    RemotePicture picture = s.picture();
    picture.pixels = [&, s] {
        std::vector<uint8_t> const rgb = s.rgb();
        uint8_t* const copy = new uint8_t[rgb.size()];
        std::copy(rgb.begin(), rgb.end(), copy);
        return RemotePixels(copy, [&](uint8_t const* p) {
            busy = true;
            while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            delete[] p;
        });
    };
    t.session->Add(std::move(picture));
    auto const start = std::chrono::steady_clock::now();
    while (!busy && std::chrono::steady_clock::now() - start < std::chrono::seconds(20)) o.step(1);
    CHECK(busy);
    std::thread flood([&] {
        for (int i = 0; i < 150; ++i)
        {
            std::lock_guard lock(t.worker.m);
            t.worker.Say(Object({{"type", "something new"}}), std::vector<uint8_t>(1 << 20));
        }
    });
    uint64_t received = 0;
    for (uint64_t now; (now = t.session->Traffic().received) > received || now < (32u << 20); std::this_thread::sleep_for(std::chrono::milliseconds(300)))
        received = now;
    CHECK(received < (70u << 20));
    go = true;
    flood.join();
    CHECK(o.until([&] { return t.session->Traffic().received > (150u << 20); }) && o.lost == 0);
}

// The owner's callbacks and pixels are not freed while the session's lock is held: freeing them may use the session.
TEST(session_frees_without_the_lock)
{
    std::atomic<bool> stuck{false};
    std::atomic<int> freed{0};
    std::deque<std::future<void>> others; // each would wait at its end, under the lock if it is held
    auto const free = [&](RemoteSession& session) {
        others.push_back(std::async(std::launch::async, [&] { session.Cancel(999); }));
        if (others.back().wait_for(std::chrono::seconds(5)) != std::future_status::ready) stuck = true;
        ++freed;
    };
    // a callback that the session's thread has not taken yet
    {
        Test t(5);
        t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
        std::atomic<bool> busy{false}, go{false};
        Owner& o = t.Start();
        RemotePicture first = kFew[0].picture();
        first.pixels = [&] {
            RemotePixels const rgb = kFew[0].picture().pixels();
            return RemotePixels(rgb.get(), [&, rgb](uint8_t const*) {
                busy = true;
                while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            });
        };
        t.session->Add(std::move(first));
        CHECK(o.until([&] { return busy.load(); }, 20000) || busy);
        {
            RemotePicture second = kFew[1].picture();
            std::shared_ptr<int> const held(new int(0), [&](int* p) { free(*t.session), delete p; });
            second.pixels = [held] { return RemotePixels(); };
            t.session->Add(std::move(second));
        }
        t.session->CancelAll();
        CHECK(freed == 1 && !stuck);
        others.clear();
        go = true;
    }
    stuck = false;
    // the last pixels, of a part that waits to be sent, when the worker says that it has them all
    {
        Test t(5);
        t.worker.onConnect = [&](Wires& w, int) { w.up.perMs = 500; };
        Owner& o = t.Start();
        Sample const s = {6000, 300, 1, 0, 1, false}; // three parts
        RemotePicture picture = s.picture();
        picture.pixels = [&] {
            RemotePixels const rgb = s.picture().pixels();
            return RemotePixels(rgb.get(), [&, rgb](uint8_t const*) { free(*t.session); });
        };
        uint64_t const id = t.session->Add(std::move(picture));
        o.samples[id] = s;
        CHECK(o.until([&] { return o.last.kind == Kind::Uploading; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(300)); // the first part is on its way
        {
            std::lock_guard lock(t.worker.m);
            auto& [name, p] = t.There(6000);
            p.state = "queued";
            t.worker.Say(t.worker.State(name, p));
        }
        CHECK(o.until([&] { return freed == 2; }, 20000) && !stuck);
        others.clear();
    }
}

// Of a picture in three parts only what had not arrived goes over the line again.
TEST(session_cut_large)
{
    for (bool const up : {true, false})
    {
        Test t(20);
        t.worker.onConnect = [&](Wires& w, int connection) {
            if (connection == 1) (up ? w.up : w.down).cut = 4 << 20;
        };
        Owner& o = t.Start();
        o.add({6000, 300, 1, 0, 1, false}); // 1.8 MB, 1.8 MB and 1.7 MB, each way
        CHECK(o.run() && o.all_done() && o.lost == 1 && t.ComputedMost() == 1);
        RemoteTraffic const traffic = t.session->Traffic();
        CHECK((up ? traffic.sent : traffic.received) < 7'000'000 && traffic.sent > 5'000'000 && traffic.received > 5'000'000);
    }
}

// A line that never lasts: parts that have arrived are not sent again, so it ends all the same.
TEST(session_cut_again_and_again)
{
    Test t(400);
    t.worker.onConnect = [&](Wires& w, int connection) {
        w.down.cut = 30000 + 4000 * connection; // the largest part has 76 KB
        w.up.cut = 30000 + 4000 * connection;
    };
    t.options.inFlight = 3;
    Owner& o = t.Start();
    for (int i = 0; i < 6; ++i) o.add({60, 70, i % 2 + 1, 4, i, false});
    bool const good = o.run() && o.all_done();
    if (!good) o.say("again and again");
    CHECK(good);
    CHECK(o.lost > 3 && t.ComputedMost() == 1);
    t.Stop();
    CHECK(t.worker.twice == 0);
}

TEST(session_worker_restarts)
{
    // once while it runs a picture: that one gets another attempt, and its pixels are fetched again
    {
        Test t(60);
        bool died = false;
        t.worker.onRun = [&](StandIn::Picture const& p) {
            if (p.w != 33 || std::exchange(died, true)) return "";
            std::this_thread::sleep_for(std::chrono::milliseconds(50)); // so that it is heard that it runs
            return "die";
        };
        std::atomic<int> fetched{0};
        Owner& o = t.Start();
        for (Sample const& s : kFew) o.add(s, &fetched);
        CHECK(o.run() && o.all_done() && o.lost == 1 && fetched >= 4);
        CHECK(std::count(o.seen.begin(), o.seen.end(), Kind::Loaded) == 2);
    }
    // always with the same picture: two attempts, and the others are not blamed
    {
        Test t(60);
        t.worker.onRun = [&](StandIn::Picture const& p) {
            if (p.w != 33) return "";
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return "die";
        };
        Owner& o = t.Start();
        for (Sample const& s : kFew) o.add(s);
        CHECK(o.run() && o.done.size() == 2 && o.failed.size() == 1 && o.failed.count(2) && o.failed[2] == RemoteFailure::WorkerRestarted);
        CHECK(o.lost == 2 && o.ended.kind == Kind::None && o.wrong == 0);
    }
    // while it loads: no picture is blamed, and it is not tried for ever
    {
        Test t(60);
        t.worker.onFrame = [&](std::string const& type, Json const&) {
            if (type != "load") return false;
            t.worker.Restart();
            return true;
        };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.ended.end == RemoteEnd::Restarts && o.failed.empty());
        CHECK(!t.session->Next(o.last, 1000)); // nothing comes after Ended
    }
}

TEST(session_damaged_result)
{
    for (int const times : {1, 3, 1000})
    {
        Test t(200);
        int damaged = 0;
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>& data) {
            if (Text(h, "type") != "result_part" || data.size() < 5000 || damaged >= times) return;
            if (damaged % 3 == 0) data[100] ^= 1;
            else if (damaged % 3 == 1) data.pop_back();
            else h.set("hi_bytes", damaged % 2 ? int64_t{1} << 40 : int64_t{0}), h.set("sha256", wire::sha256_hex(data.data(), data.size()));
            ++damaged;
        };
        Owner& o = t.Start();
        o.add(kFew[0]);
        o.add({200, 300, 1, 4, 9}); // the only one so large
        o.add(kFew[2]);
        CHECK(o.run() && o.wrong == 0 && o.lost == 0);
        if (times < 4) CHECK(o.all_done());
        else CHECK(o.done.size() == 2 && o.failed.count(2) && o.failed[2] == RemoteFailure::Damaged && damaged == 4);
        CHECK(t.ComputedMost() == 1);
    }
}

TEST(session_damaged_input)
{
    for (char const* const code : {"bad_part", "bad_picture"})
        for (int const times : {1, 1000})
        {
            Test t(200);
            int said = 0;
            t.worker.onFrame = [&](std::string const& type, Json const& h) {
                auto const it = t.worker.pictures.find(Text(h, "id"));
                if (type != "picture_part" || it == t.worker.pictures.end() || it->second.w != 2100 || said >= times) return false;
                if (std::string(code) == "bad_picture" && Number(h, "index") == 0) return false;
                ++said;
                t.worker.Error(code, it->first, std::string(code) == "bad_part" ? Number(h, "index") : -1);
                if (std::string(code) == "bad_part") return true;
                it->second.have.assign(it->second.have.size(), false);
                t.worker.Say(t.worker.State(it->first, it->second));
                return true;
            };
            Owner& o = t.Start();
            o.add(kFew[0]);
            o.add({2100, 40, 1, 4, 9});
            CHECK(o.run() && o.wrong == 0 && o.lost == 0);
            if (times == 1) CHECK(o.all_done());
            else CHECK(o.done.size() == 1 && o.failed.count(2) && o.failed[2] == RemoteFailure::Damaged && said <= 5);
        }
}

// Whatever a broken machine says: no result is taken, nothing hangs, and it ends after a few tries.
TEST(session_nonsense)
{
    auto const set = [](char const* type, char const* key, Json value) {
        return [=](Json& h) {
            if (Text(h, "type") == type || (std::string(type) == "result" && Text(h, "state") == "done")) h.set(key, value);
        };
    };
    auto const changed = [](char const* part, char const* key, Json value) {
        Json b = Binding();
        if (!*part)
        {
            b.set(key, value);
            return b;
        }
        Json inner = *b.find(part);
        inner.set(key, value);
        b.set(part, inner);
        return b;
    };
    struct Case
    {
        char const* what;
        std::function<void(Json&)> change;
        Json binding = Binding();
    };
    std::vector<Case> cases = {
        {"width", set("result", "width", 41)},
        {"height", set("result", "height", 1 << 30)},
        {"parts", set("result", "parts", 2)},
        {"parts missing", set("result", "parts", Json())},
        {"low bits", set("result", "low_bits", 8)},
        {"seconds", set("result", "seconds", -1)},
        {"index", set("result_part", "index", 1)},
        {"negative index", set("result_part", "index", -1)},
        {"index is a text", set("result_part", "index", "0")},
        {"watchdog list", set("welcome", "pictures", 7)},
        {"no boot", set("welcome", "boot", "")},
        {"limits", set("welcome", "limits", Json::object())},
        {"other model", set("loaded", "model", "bf16")},
        {"tiles", set("state", "tiles_done", 3)},
        {"state", set("state", "state", "sleeping")},
        {"missing parts", set("state", "missing", Json(3))},
        {"error without a code", set("loaded", "type", "error")},
        {"no welcome", set("welcome", "type", "loading")},
        {"welcome twice", set("loaded", "type", "welcome")},
        {"no timestep", {}, changed("", "timestep", Json())},
        {"other timestep", {}, changed("", "timestep", 0.5)},
        {"attention", {}, changed("", "attention", "none")},
        {"int8 path", {}, changed("", "int8_path", "none")},
        {"engine", {}, changed("", "engine", std::string(1000, 'x'))},
        {"no transformer", {}, changed("", "transformer", Json())},
        {"fingerprint", {}, changed("transformer", "fingerprint", "sha256:" + std::string(64, 'G'))},
        {"long fingerprint", {}, changed("vae", "fingerprint", "sha256:" + std::string(65, 'a'))},
        {"name", {}, changed("transformer", "name", "../t")},
        {"no name", {}, changed("vae", "name", "")},
        {"bytes", {}, changed("vae", "bytes", 0)},
        {"variant", {}, changed("transformer", "variant", "5B")},
        {"layout", {}, changed("vae", "layout", "taef1")},
    };
    for (Case const& c : cases)
    {
        Test t(1000);
        t.worker.onState = c.change;
        if (c.change) t.worker.onSend = [&](Json& h, std::vector<uint8_t>&) { c.change(h); };
        t.worker.binding = c.binding;
        Owner& o = t.Start();
        o.add(kFew[0]);
        bool const good = o.run() && o.done.empty() && o.ended.end == RemoteEnd::Protocol && !o.ended.text.empty();
        if (!good) std::printf("  %s\n", c.what), o.say("nonsense");
        CHECK(good);
        CHECK(t.worker.connections == 3);
    }
    // bytes that are no frames
    std::vector<std::vector<uint8_t>> const bytes = {
        std::vector<uint8_t>(100, 0xFF), std::vector<uint8_t>(100, 0), {2, 0, 0, 0, 0, 0, 0, 0, '[', ']'}, {2, 0, 0, 0, 0, 0, 0, 4, '{', '}'},
        FrameBytes(Object({{"type", "error"}, {"code", "protocol"}, {"message", "no"}}))};
    for (auto const& b : bytes)
    {
        Test t(1000);
        t.worker.instead = [&](int) { return b; };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.ended.end == RemoteEnd::Protocol && t.worker.connections == 3);
    }
    // once only: a new connection puts it right
    {
        Test t(200);
        t.worker.instead = [&](int connection) { return connection == 1 ? std::vector<uint8_t>(100, 7) : std::vector<uint8_t>(); };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.all_done());
    }
    {
        Test t(200);
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>&) {
            if (Text(h, "type") == "loading") h.set("done", "x");
        };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.all_done() && o.lost == 1);
    }
}

TEST(session_other_version)
{
    for (bool const refuses : {true, false})
    {
        Test t(200);
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>&) {
            if (refuses) h = Object({{"type", "error"}, {"code", "version"}, {"message", "this worker speaks protocol 2"}});
            else h.set("protocol", 2);
        };
        Owner& o = t.Start();
        CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }) && o.ended.end == RemoteEnd::Version && t.worker.connections == 1);
    }
}

// Frames without end: they are not progress, and pictures still come through among them.
TEST(session_flood)
{
    for (bool const works : {true, false})
    {
        Test t(50);
        t.options.noProgressMs = 100000;
        std::atomic<bool> stop{false};
        t.worker.onRun = [&](StandIn::Picture const&) { return works ? "" : "hold"; };
        Owner& o = t.Start();
        o.add(kFew[0]);
        std::thread flood([&] {
            for (int i = 0; !stop; ++i)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                std::lock_guard lock(t.worker.m);
                if (std::count(t.worker.types.begin(), t.worker.types.end(), "hello") < t.worker.connections) continue; // `welcome` is first
                if (i % 5 == 0) t.worker.Say(Object({{"type", "something new"}}), std::vector<uint8_t>(1 << 20));
                else if (i % 5 == 1) t.worker.Say(Object({{"type", "result_part"}, {"id", "nobody"}, {"index", 0}}), std::vector<uint8_t>(1 << 18));
                else t.worker.Say(Object({{"type", "pong"}, {"n", i}}));
            }
        });
        bool const ran = o.run();
        if (works) CHECK(ran && o.all_done());
        else CHECK(ran && o.ended.end == RemoteEnd::NoProgress && o.done.empty());
        t.session->Close();
        stop = true;
        flood.join();
    }
}

TEST(session_no_connection)
{
    struct Case
    {
        Failure failure;
        RemoteEnd end;
        bool atOnce;
    };
    for (Case const c : {Case{Failure::NotReady, RemoteEnd::NoConnection, false}, Case{Failure::Rejected, RemoteEnd::KeyRejected, false},
                         Case{Failure::HostKey, RemoteEnd::HostKey, true}, Case{Failure::NoProgram, RemoteEnd::NoProgram, true}})
    {
        Test t(1500);
        t.worker.failures = {c.failure}, t.worker.keepFailing = true;
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.ended.end == c.end && o.connected == 0 && o.lost == 0);
        CHECK(o.ended.text == (c.failure == Failure::Rejected ? "Permission denied" : "nobody there"));
        CHECK(c.atOnce ? t.worker.connections == 1 : t.worker.connections > 2 && t.clock.NowMs() >= t.options.firstMs);
    }
    // two addresses in turn, of which only one is that of the machine
    {
        Test t(1500);
        for (int i = 0; i < 500; ++i) t.worker.failures.push_back(i % 2 ? Failure::NotReady : Failure::Rejected);
        t.worker.failures.push_back(Failure::NotReady), t.worker.keepFailing = true;
        Owner& o = t.Start();
        CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }) && o.ended.end == RemoteEnd::KeyRejected && o.ended.text == "Permission denied");
    }
    // one that says something all the time, but never the whole answer in time
    {
        Test t(100);
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>&) {
            if (Text(h, "type") == "welcome") h.set("worker", std::string(3000, 'x'));
        };
        t.worker.onConnect = [&](Wires& w, int connection) { w.down.perMs = connection == 1 ? 1 : 0; };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.all_done() && t.worker.connections == 2 && t.clock.NowMs() < 3 * t.options.deadMs);
    }
    // Why it does not work is told each time that changes, and only then.
    {
        Test t(200);
        for (int i = 0; i < 6; ++i) t.worker.failures.push_back(i / 2 % 2 ? Failure::Rejected : Failure::NotReady);
        t.Start();
        std::vector<std::string> told;
        RemoteEvent e;
        while (t.session->Next(e, 20000) && e.kind == Kind::Trying) told.push_back(e.text);
        CHECK(e.kind == Kind::Connected && (told == std::vector<std::string>{"nobody there", "Permission denied", "nobody there"}));
    }
    // too early: both are tried again
    Test t(200);
    t.worker.failures = {Failure::NotReady, Failure::Rejected, Failure::NotReady};
    Owner& o = t.Start();
    o.add(kFew[0]);
    CHECK(o.run() && o.all_done() && t.worker.connections == 4 && o.lost == 0);
}

// A connection that ends before a byte: the link says why. And one that is lost for good.
TEST(session_lost_for_good)
{
    Test t(1500);
    t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
    Owner& o = t.Start();
    o.add(kFew[0]);
    CHECK(o.until([&] { return o.last.kind == Kind::Running; }));
    int64_t const before = t.clock.NowMs();
    {
        std::lock_guard lock(t.worker.m);
        t.worker.failures = {Failure::NotReady}, t.worker.keepFailing = true;
        t.worker.Restart();
    }
    CHECK(o.run() && o.ended.end == RemoteEnd::NoConnection && o.lost == 1 && o.failed.empty());
    CHECK(t.clock.NowMs() - before >= t.options.reconnectMs);
}

// Not a byte any more: a dead connection is noticed and made again. A worker that answers but does nothing: given up.
TEST(session_stall)
{
    {
        Test t(100);
        t.worker.onRun = [&](StandIn::Picture const&) {
            t.worker.quiet = t.worker.connections == 1;
            return "";
        };
        t.worker.onConnect = [&](Wires&, int) { t.worker.quiet = false; };
        // the first connection goes silent before the result's parts
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>& data) {
            if (t.worker.connections == 1 && Text(h, "type") == "result_part") h = Object({{"type", "pong"}, {"n", 0}}), data.clear();
        };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.all_done() && o.lost == 1 && t.ComputedMost() == 1);
        CHECK(t.clock.NowMs() < 3 * t.options.deadMs); // by the silence, although pings can still be written
    }
    {
        Test t(200);
        t.worker.onRun = [&](StandIn::Picture const& p) { return p.w == 40 ? "" : "hold"; };
        // the parts of the first are lost: they are fetched before it gives up
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>& data) {
            if (t.worker.connections == 1 && Text(h, "type") == "result_part") h = Object({{"type", "pong"}, {"n", 0}}), data.clear();
        };
        Owner& o = t.Start();
        for (Sample const& s : kFew) o.add(s);
        int64_t const before = t.clock.NowMs();
        CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }));
        CHECK(o.ended.end == RemoteEnd::NoProgress && o.done.size() == 1 && o.wrong == 0 && t.worker.connections == 2);
        CHECK(t.clock.NowMs() - before >= t.options.noProgressMs);
    }
    // a model that does not load
    {
        Test t(200);
        t.worker.loads = false;
        Owner& o = t.Start();
        CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }) && o.ended.end == RemoteEnd::NoProgress);
    }
}

// A part that takes longer than the time after which a silent connection is dead, in either direction. On the way up its
// last 3 MiB leave the pipe's buffer long after the last write. The line is a little faster than the slowest one that is allowed for.
TEST(session_slow_line)
{
    struct Line
    {
        bool up;
        int speed;       // of the clock
        size_t kbPerSec; // by the clock
        size_t room;
        int height;
    };
    // The last one is far slower, but little waits in its buffer: that it still takes bytes shows that it lives.
    for (Line const& l : {Line{true, 75, 40, 3 << 20, 1900}, Line{false, 75, 40, 1 << 20, 1900}, Line{true, 150, 10, 64 << 10, 1024}})
    {
        Test t(l.speed);
        t.options.inFlight = 1;
        t.worker.onConnect = [&](Wires& w, int) { (l.up ? w.up : w.down).perMs = l.kbPerSec * static_cast<size_t>(l.speed), w.up.room = l.room; };
        Owner& o = t.Start();
        o.add({1024, l.height, 1, 0, 1, false}); // about 2 s
        int64_t const before = t.clock.NowMs();
        CHECK(o.run() && o.all_done() && o.lost == 0);
        CHECK(t.clock.NowMs() - before > 2 * t.options.deadMs);
        CHECK(t.worker.connections == 1);
    }
}

// A line that lets nothing large through: the same part again and again is no progress.
TEST(session_part_never_arrives)
{
    Test t(100); // a slow computer needs many connections within the time without progress
    t.worker.onConnect = [&](Wires& w, int) { w.up.cut = (1 << 20) + 200000; }; // over the 1 MiB that count as progress
    Owner& o = t.Start();
    o.add({1500, 400, 1, 0, 1, false}); // 1.8 MB
    CHECK(o.run() && o.ended.end == RemoteEnd::NoProgress && o.lost > 10);
    // Twice the time without progress at the most: the first 1 MiB counts once, and the session may see it late, for it looks only now and
    // then and each connection is short. Counted in connections, one in 10 s: when the computer of the test stands still for a while, the
    // session rightly leaves that time out, and the clock does not.
    CHECK(o.lost < 5 * t.options.noProgressMs / 20000);
}

// Nothing to do is no stall, and pings keep the connection.
TEST(session_idle)
{
    Test t(200);
    Owner& o = t.Start();
    CHECK(o.until([&] { return o.last.kind == Kind::Loaded; }));
    CHECK(!o.until([&] { return o.ended.kind == Kind::Ended || o.lost > 0; }, 3500)); // 11 minutes
    o.add(kFew[0]);
    CHECK(o.run() && o.all_done());
    std::lock_guard lock(t.worker.m);
    CHECK(std::count(t.worker.types.begin(), t.worker.types.end(), "ping") > 5);
}

TEST(session_ends)
{
    struct Case
    {
        char const* code;
        int fails; // the first so many
        RemoteEnd end;
        size_t done, failed;
    };
    for (Case const& c : {Case{"out_of_memory", 1, RemoteEnd::None, 3, 1}, Case{"out_of_memory", 2, RemoteEnd::OutOfMemory, 0, 2},
                          Case{"engine", 2, RemoteEnd::None, 2, 2}, Case{"engine", 3, RemoteEnd::EngineFailing, 0, 3},
                          Case{"device_lost", 1, RemoteEnd::DeviceLost, 0, 0}, Case{"invalid", 4, RemoteEnd::None, 0, 4},
                          Case{"too_large", 4, RemoteEnd::None, 0, 4}, Case{"not_loaded", 1, RemoteEnd::None, 4, 0},
                          Case{"not_loaded", 9, RemoteEnd::LoadFailed, 0, 0}, Case{"something", 1, RemoteEnd::None, 3, 1}})
    {
        Test t(200);
        t.options.inFlight = 1;
        int runs = 0;
        t.worker.onRun = [&](StandIn::Picture const&) { return ++runs <= c.fails ? c.code : ""; };
        Owner& o = t.Start();
        for (int i = 0; i < 4; ++i) o.add({40 + i, 30, 1, 4, i});
        bool const good = o.run() && o.ended.end == c.end && o.done.size() == c.done && o.failed.size() == c.failed && o.wrong == 0;
        if (!good) std::printf("  %s, %d times\n", c.code, c.fails), o.say("ends");
        CHECK(good);
        CHECK(c.end == RemoteEnd::None || o.ended.code == c.code);
    }
    for (auto const& [code, end] : {std::pair{"download", RemoteEnd::Download}, std::pair{"out_of_memory", RemoteEnd::LoadFailed},
                                    std::pair{"device_lost", RemoteEnd::DeviceLost}})
    {
        Test t(200);
        t.worker.loadError = code;
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.ended.end == end && o.ended.code == code && o.ended.text == "because");
    }
}

// The card is lost while a result is on its way: that one is still fetched.
TEST(session_end_fetches_what_is_done)
{
    Test t(200);
    t.worker.onRun = [&](StandIn::Picture const& p) { return p.w == 40 ? "" : "device_lost"; };
    t.worker.onSend = [&](Json& h, std::vector<uint8_t>& data) {
        if (t.worker.connections == 1 && Text(h, "type") == "result_part") h = Object({{"type", "pong"}, {"n", 0}}), data.clear();
    };
    Owner& o = t.Start();
    for (Sample const& s : kFew) o.add(s);
    // the parts come by a new connection only, during the last minute
    CHECK(o.until([&] { return o.last.kind == Kind::Downloading; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    {
        std::lock_guard lock(t.worker.m);
        t.worker.onConnect = {};
        for (auto& [id, p] : t.worker.pictures)
            if (p.state == "done")
                for (auto const& [h, data] : p.parts)
                {
                    auto const keep = std::exchange(t.worker.onSend, {});
                    t.worker.Say(h, data);
                    t.worker.onSend = keep;
                }
    }
    CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }));
    CHECK(o.ended.end == RemoteEnd::DeviceLost && o.done.size() == 1 && o.wrong == 0 && o.failed.empty());
}

// What became of the pictures while the connection was lost comes all at once: a failure must not cost what is done.
TEST(session_failures_while_away)
{
    struct Case
    {
        std::vector<char const*> fate; // of pictures 1, 2, ...: an error's code, or "" for done
        RemoteEnd end;
        size_t failed;
    };
    for (Case const& c : {Case{{"out_of_memory", "out_of_memory", ""}, RemoteEnd::None, 2}, Case{{"out_of_memory", "", "out_of_memory"}, RemoteEnd::None, 2},
                          Case{{"", "out_of_memory", "out_of_memory"}, RemoteEnd::OutOfMemory, 2},
                          Case{{"engine", "engine", "engine", ""}, RemoteEnd::None, 3}, Case{{"engine", "", "engine", "engine"}, RemoteEnd::None, 3},
                          Case{{"", "engine", "engine", "engine"}, RemoteEnd::EngineFailing, 3},
                          Case{{"device_lost", "device_lost", ""}, RemoteEnd::DeviceLost, 0}, Case{{"", "device_lost"}, RemoteEnd::DeviceLost, 0}})
    {
        Test t(100);
        t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
        Owner& o = t.Start();
        int const n = static_cast<int>(c.fate.size());
        for (int i = 0; i < n; ++i) o.add({40 + i, 30, 1, 4, i});
        CHECK(t.Running(c.fate.size()));
        {
            std::lock_guard lock(t.worker.m);
            t.worker.Drop();
            for (int i = 0; i < n; ++i)
                if (*c.fate[static_cast<size_t>(i)]) t.Fail(40 + i, c.fate[static_cast<size_t>(i)]);
                else t.Finish(40 + i);
        }
        bool const good = o.until([&] { return o.done.size() == 1 && (o.ended.kind == Kind::Ended || o.failed.size() == c.failed); }, 20000) &&
                          o.until([&] { return o.ended.kind == Kind::Ended; }, c.end == RemoteEnd::None ? 200 : 20000) == (c.end != RemoteEnd::None) &&
                          o.ended.end == c.end &&
                          o.failed.size() == c.failed && o.wrong == 0 && o.late == 0;
        if (!good) std::printf("  %s, %s, %s\n", c.fate[0], c.fate[1], c.fate.back()), o.say("away");
        CHECK(good);
    }
}

// A result that was on its way before the connection was lost does not end a row of failures that came after it.
TEST(session_failures_after_a_result)
{
    Test t(100);
    t.worker.onRun = [&](StandIn::Picture const& p) { return p.w == 40 ? "" : "hold"; };
    t.worker.onSend = [&](Json& h, std::vector<uint8_t>& data) { // its parts are lost with the first connection
        if (t.worker.connections == 1 && Text(h, "type") == "result_part") h = Object({{"type", "pong"}, {"n", 0}}), data.clear();
    };
    Owner& o = t.Start();
    for (int i = 0; i < 4; ++i) o.add({40 + i, 30, 1, 4, i});
    CHECK(t.Running(3));
    {
        std::lock_guard lock(t.worker.m);
        t.Fail(41, "out_of_memory");
    }
    CHECK(o.until([&] { return o.failed.size() == 1; }, 20000));
    {
        std::lock_guard lock(t.worker.m);
        t.worker.Drop();
        t.Fail(42, "out_of_memory");
    }
    CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }, 20000));
    CHECK(o.ended.end == RemoteEnd::OutOfMemory && o.done.size() == 1 && o.failed.size() == 2 && o.wrong == 0);
}

// The run ends while one picture is only being packed there: its result still comes. What the owner has not stored stays on
// the machine, also over a new connection, and what is added now does not hold up the end.
TEST(session_end_waits_for_the_packed)
{
    for (bool const reconnect : {false, true})
        for (bool const lost : {false, true}) // the card, which takes the packed one, too
        {
            Test t(10);
            t.worker.onRun = [&](StandIn::Picture const& p) { return p.w == 40 ? "" : "hold"; };
            Owner& o = t.Start();
            o.store = false;
            for (int i = 0; i < 5; ++i) o.add({40 + i, 30, 1, 4, i}); // done, packed, two that fail, one that only runs
            CHECK(t.Running(4) && o.until([&] { return o.done.size() == 1; }));
            {
                std::lock_guard lock(t.worker.m);
                t.Pack(41);
                if (lost) t.Fail(42, "device_lost");
                else t.Fail(42, "out_of_memory"), t.Fail(43, "out_of_memory");
            }
            auto const gone = [&](int width) {
                std::lock_guard lock(t.worker.m);
                return std::none_of(t.worker.pictures.begin(), t.worker.pictures.end(), [&](auto const& p) { return p.second.w == width; });
            };
            CHECK(o.until([&] { return gone(44); }, 20000)); // so the end has begun
            int64_t const begun = t.clock.NowMs();
            CHECK(o.ended.kind == Kind::None && !gone(40) && !gone(41));
            o.add({50, 50, 1, 4, 1});
            if (reconnect)
            {
                {
                    std::lock_guard lock(t.worker.m);
                    t.worker.Drop();
                }
                CHECK(o.until([&] { return o.connected == 2; }, 20000));
                o.until([] { return false; }, 100);
                CHECK(o.ended.kind == Kind::None && !gone(40) && !gone(41));
            }
            t.session->Stored(1);
            CHECK(o.until([&] { return gone(40); }, 20000));
            {
                std::lock_guard lock(t.worker.m);
                if (lost) t.Fail(41, "device_lost");
                else t.Finish(41);
                CHECK(std::count(t.worker.types.begin(), t.worker.types.end(), "ack") == 1);
            }
            CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }, 20000));
            CHECK(o.ended.end == (lost ? RemoteEnd::DeviceLost : RemoteEnd::OutOfMemory) && o.done.size() == (lost ? 1 : 2) && o.wrong == 0);
            CHECK(t.clock.NowMs() - begun < t.options.salvageMs / 2);
        }
}

// A worker that never keeps what it has: each time there is news, and it must end all the same.
TEST(session_forgetful_worker)
{
    for (bool const whole : {true, false}) // the picture, or only its parts
    {
        Test t(200);
        t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
        Owner& o = t.Start();
        o.add(kFew[0]);
        int runs = 0;
        CHECK(o.until(
            [&] {
                if (std::exchange(o.last.kind, Kind::None) == Kind::Running)
                {
                    ++runs;
                    std::lock_guard lock(t.worker.m);
                    StandIn::Picture& p = t.There(40).second;
                    p.state = "receiving", p.have.assign(p.have.size(), false);
                    if (whole) t.worker.pictures.clear();
                    t.worker.Drop();
                }
                return !o.failed.empty() || runs > 20;
            },
            30000));
        CHECK(runs == 4 && o.failed[1] == RemoteFailure::Refused && o.ended.kind == Kind::None);
    }
}

// The model is loaded a second time, slowly: that is progress. Loaded and lost again and again is not.
TEST(session_loads_again)
{
    {
        Test t(100);
        t.options.noProgressMs = 100000; // a second
        t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(t.Running(1));
        {
            std::lock_guard lock(t.worker.m);
            t.worker.loaded = {}, t.worker.loads = false;
            t.worker.Drop();
        }
        CHECK(o.until([&] { return o.connected == 2; }));
        for (int i = 3; i < 60; ++i) // three seconds
        {
            o.until([] { return false; }, 50);
            std::lock_guard lock(t.worker.m);
            t.worker.Say(Object({{"type", "loading"}, {"stage", "load"}, {"file", "t"}, {"done", 100 * i}, {"total", 10000}}));
        }
        CHECK(o.ended.kind == Kind::None && o.lost == 1);
        std::lock_guard lock(t.worker.m);
        t.Finish(40);
    }
    Test t(200);
    t.worker.onRun = [&](StandIn::Picture const&) { return "hold"; };
    Owner& o = t.Start();
    o.add(kFew[0]);
    int loads = 0;
    CHECK(o.until(
        [&] {
            if (std::exchange(o.last.kind, Kind::None) == Kind::Loaded)
            {
                ++loads;
                std::lock_guard lock(t.worker.m);
                t.worker.loaded = {};
                t.worker.Drop();
            }
            return o.ended.kind == Kind::Ended || loads > 20;
        },
        30000));
    CHECK(loads == 2 && o.ended.end == RemoteEnd::Restarts);
}

// Loading that creeps, or goes on after all of it, is no progress. A slow one is, also when it had to begin again.
TEST(session_loading)
{
    struct Case
    {
        char const* what;
        std::function<int64_t(int)> done; // of a million, every 10 ms
        bool good;
    };
    for (Case const& c : {Case{"creeps", [](int i) { return i; }, false}, Case{"beyond the end", [](int i) { return 1000000 + 5000 * i; }, false},
                          Case{"up and down", [](int i) { return 500000 * (i % 2); }, false},
                          Case{"slow", [](int i) { return 1500 * i; }, true}, Case{"again", [](int i) { return 5000 * (i % 100); }, true}})
    {
        Test t(200);
        t.options.noProgressMs = 100000; // half a second
        t.worker.loads = false;
        Owner& o = t.Start();
        CHECK(o.until([&] { return o.last.kind == Kind::Loading; }));
        bool within = true;
        auto const start = std::chrono::steady_clock::now();
        for (int i = 0; o.ended.kind == Kind::None && std::chrono::steady_clock::now() - start < std::chrono::milliseconds(c.good ? 2500 : 8000); ++i)
        {
            {
                std::lock_guard lock(t.worker.m);
                t.worker.Say(Object({{"type", "loading"}, {"stage", "download"}, {"file", "m"}, {"done", c.done(i)}, {"total", 1000000}}));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            while (o.step(0)) within = within && o.last.done <= o.last.total;
        }
        bool const good = o.lost == 0 && within && (c.good ? o.ended.kind == Kind::None : o.ended.end == RemoteEnd::NoProgress);
        if (!good) std::printf("  %s\n", c.what), o.say("loading");
        CHECK(good);
    }
}

TEST(session_limits)
{
    // the worker takes fewer than it says
    {
        Test t(200);
        t.options.inFlight = 6;
        t.worker.onSend = [&](Json& h, std::vector<uint8_t>&) {
            if (Text(h, "type") != "welcome") return;
            Json limits = *h.find("limits");
            limits.set("pictures", 8);
            h.set("limits", limits);
        };
        t.worker.limit = 2;
        std::atomic<int> fetched{0};
        Owner& o = t.Start();
        for (int i = 0; i < 9; ++i) o.add({200 + i, 100, 1, 4, i}, &fetched);
        CHECK(o.run() && o.all_done() && t.ComputedMost() == 1 && fetched == 9);
        std::lock_guard lock(t.worker.m); // refused once or a few times, not at every turn
        CHECK(std::count(t.worker.types.begin(), t.worker.types.end(), "picture") < 9 + 6);
    }
    // a refusal that arrives when what filled the machine is gone again does not end the run
    {
        Test t(200);
        bool refused = false;
        t.worker.onFrame = [&](std::string const& type, Json const& h) {
            if (type != "picture" || std::exchange(refused, true)) return false;
            t.worker.Error("limit", Text(h, "id"));
            return true;
        };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.all_done());
    }
    // and none at all
    {
        Test t(200);
        t.worker.onFrame = [&](std::string const& type, Json const& h) {
            if (type != "picture") return false;
            t.worker.Error("limit", Text(h, "id"));
            return true;
        };
        Owner& o = t.Start();
        o.add(kFew[0]);
        CHECK(o.run() && o.ended.end == RemoteEnd::Refused);
    }
    // larger than it takes, or senseless: not even fetched
    {
        Test t(200);
        std::atomic<int> fetched{0};
        Owner& o = t.Start();
        o.add({20000, 20000, 1, 4, 1}, &fetched);
        o.add({5000, 5000, 4, 4, 1}, &fetched);
        o.add({0, 5, 1, 4, 1}, &fetched);
        o.add({5, -5, 1, 4, 1}, &fetched);
        o.add({5, 5, 3, 4, 1}, &fetched);
        o.add({5, 5, 1, 5, 1}, &fetched);
        o.add(kFew[0]);
        CHECK(o.run() && o.done.size() == 1 && o.failed.size() == 6 && fetched == 0);
        CHECK(o.failed[1] == RemoteFailure::TooLarge && o.failed[2] == RemoteFailure::TooLarge && o.failed[3] == RemoteFailure::BadRequest);
    }
    // an id that is taken, or not known: a few new ones, then the picture fails
    for (char const* const code : {"id_in_use", "unknown_id"})
        for (int const times : {1, 1000})
        {
            Test t(200);
            std::set<std::string> ids;
            t.worker.onFrame = [&](std::string const& type, Json const& h) {
                if (type != "picture" || static_cast<int>(ids.size()) >= times) return false;
                ids.insert(Text(h, "id"));
                t.worker.Error(code, Text(h, "id"));
                return true;
            };
            Owner& o = t.Start();
            o.add(kFew[0]);
            CHECK(o.run() && o.ended.kind == Kind::None);
            if (times == 1) CHECK(o.all_done());
            else CHECK(o.failed[1] == RemoteFailure::Refused && ids.size() == 4);
        }
}

// Results that the owner has not stored are not without limit, in number and in bytes.
TEST(session_results_wait)
{
    for (bool const byBytes : {false, true})
    {
        Test t(200);
        t.options.inFlight = byBytes ? 8 : 3;
        if (byBytes) t.options.resultBytes = 6 * 200 * 100 * 4 + 5; // four of them
        std::atomic<int> fetched{0};
        Owner& o = t.Start();
        o.store = false;
        for (int i = 0; i < 12; ++i) o.add({200, 100, 1, 4, i}, &fetched);
        size_t const most = byBytes ? 4 : 3;
        CHECK(o.until([&] { return o.done.size() == most; }));
        CHECK(!o.until([&] { return o.done.size() > most || o.ended.kind == Kind::Ended; }, 300)); // a minute
        CHECK(fetched == static_cast<int>(most));
        for (uint64_t id = 1; id <= 12; ++id)
        {
            CHECK(o.until([&] { return o.done.count(id) != 0; }));
            CHECK(o.done.size() <= most + id - 1);
            t.session->Stored(id);
        }
        CHECK(o.all_done());
        std::lock_guard lock(t.worker.m);
        CHECK(t.worker.mostHeld <= static_cast<int>(most));
    }
    // The worker may have no room before these are stored, so it owes nothing meanwhile, and it keeps them until then.
    {
        Test t(300);
        t.worker.onRun = [&](StandIn::Picture const& p) { return p.w == 40 ? "" : "hold"; };
        Owner& o = t.Start();
        o.store = false;
        o.add(kFew[0]), o.add(kFew[1]);
        CHECK(o.until([&] { return o.done.size() == 1; }));
        CHECK(!o.until([&] { return o.ended.kind == Kind::Ended; }, 2500)); // 12 minutes
        {
            std::lock_guard lock(t.worker.m);
            CHECK(std::count(t.worker.types.begin(), t.worker.types.end(), "ack") == 0);
        }
        t.session->Stored(1);
        CHECK(o.until([&] { return o.ended.kind == Kind::Ended; }) && o.ended.end == RemoteEnd::NoProgress);
        std::lock_guard lock(t.worker.m);
        CHECK(std::count(t.worker.types.begin(), t.worker.types.end(), "ack") == 1);
    }
    // one that is larger than the limit still goes, alone
    Test t(200);
    t.options.resultBytes = 1000;
    Owner& o = t.Start();
    for (Sample const& s : kFew) o.add(s);
    CHECK(o.run() && o.all_done() && t.worker.mostHeld == 1);
}

TEST(session_leftovers)
{
    Test t(200);
    t.worker.limit = 3;
    for (char const* const id : {"old-1", "old-2", "old-3"})
    {
        StandIn::Picture p;
        p.w = p.h = p.scale = 1, p.state = "running";
        t.worker.pictures[id] = p;
    }
    Owner& o = t.Start();
    for (Sample const& s : kFew) o.add(s);
    CHECK(o.run() && o.all_done());
    std::lock_guard lock(t.worker.m);
    CHECK(t.worker.cancelled == (std::vector<std::string>{"old-1", "old-2", "old-3"}));
    auto const at = [&](char const* type) { return std::find(t.worker.types.begin(), t.worker.types.end(), type) - t.worker.types.begin(); };
    CHECK(at("cancel") < at("load"));
}

TEST(session_cancel)
{
    // one that has failed, which the owner has not heard yet
    for (bool const all : {false, true})
    {
        Test t(20);
        t.worker.onRun = [&](StandIn::Picture const&) { return "invalid"; };
        t.Start();
        t.session->Add(kFew[0].picture());
        auto const start = std::chrono::steady_clock::now();
        for (bool failed = false; !failed && std::chrono::steady_clock::now() - start < std::chrono::seconds(20);)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            std::lock_guard lock(t.worker.m);
            failed = !t.worker.cancelled.empty(); // it says so after the event
        }
        t.session->Cancel(0);
        all ? t.session->CancelAll() : t.session->Cancel(1);
        RemoteEvent e;
        std::vector<Kind> kinds;
        while (t.session->Next(e, 100)) kinds.push_back(e.kind);
        CHECK(kinds == (std::vector<Kind>{Kind::Connected, Kind::Loading, Kind::Loaded}));
    }
    // a picture that runs, one that waits, one that is done and not stored
    {
        Test t(200);
        t.options.inFlight = 3;
        t.worker.onRun = [&](StandIn::Picture const& p) { return p.w == 41 ? "hold" : ""; };
        Owner& o = t.Start();
        o.store = false;
        for (int i = 0; i < 6; ++i) o.add({40 + i, 30, 1, 4, i});
        CHECK(o.until([&] { return o.done.count(1) && o.done.count(3) && o.last.kind == Kind::Done; }));
        for (uint64_t const id : {1, 2, 5})
        {
            t.session->Cancel(id);
            o.forget(id), o.done.erase(id);
        }
        t.session->Cancel(2), t.session->Cancel(0), t.session->Cancel(99);
        t.session->Stored(3);
        o.store = true;
        CHECK(o.run() && o.all_done() && o.done == (std::set<uint64_t>{3, 4, 6}));
        CHECK(o.until([&] {
            std::lock_guard lock(t.worker.m);
            return t.worker.pictures.empty();
        }));
        t.session->CancelAll();
        o.samples.clear(), o.done.clear();
        o.add({50, 50, 1, 4, 1}); // and it goes on
        CHECK(o.run() && o.all_done());
    }
    // all, at any moment
    for (int wait = 0; wait < 40; ++wait)
    {
        Test t(200);
        Owner& o = t.Start();
        for (int i = 0; i < 5; ++i) o.add({300 + i, 200, 2, 4, i});
        o.until([] { return false; }, wait);
        t.session->CancelAll();
        o.samples.clear(), o.done.clear();
        o.add({50, 50, 1, 4, 1});
        CHECK(o.run() && o.all_done());
    }
}

TEST(session_close)
{
    for (int wait = 0; wait < 40; ++wait)
    {
        Test t(200);
        Owner& o = t.Start();
        for (int i = 0; i < 5; ++i) o.add({300 + i, 200, 2, 4, i});
        std::thread other([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(wait));
            t.session->Close();
        });
        RemoteEvent e;
        while (t.session->Next(e, 20000)) {}
        other.join();
        auto const before = std::chrono::steady_clock::now();
        t.session->Add(kFew[0].picture());
        t.session->Close();
        t.owner.reset();
        t.session.reset();
        CHECK(std::chrono::steady_clock::now() - before < std::chrono::seconds(5));
    }
    // while there is no connection
    Test t(1);
    t.worker.failures = {Failure::NotReady}, t.worker.keepFailing = true;
    t.Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    auto const before = std::chrono::steady_clock::now();
    t.Stop();
    CHECK(std::chrono::steady_clock::now() - before < std::chrono::seconds(2));
}

TEST(session_pixels)
{
    Test t(200);
    Owner& o = t.Start();
    auto const with = [&](std::function<RemotePixels()> f) {
        RemotePicture p = kFew[0].picture();
        p.pixels = std::move(f);
        uint64_t const id = t.session->Add(std::move(p));
        o.samples[id] = kFew[0];
    };
    with([] { return RemotePixels(); });
    with([]() -> RemotePixels { throw std::runtime_error("cannot read it"); });
    with([]() -> RemotePixels { throw 1; });
    with({});
    o.add(kFew[0]);
    CHECK(o.run() && o.done.size() == 1 && o.failed.size() == 4 && o.failed[2] == RemoteFailure::NoPixels);

    // other pixels when they are asked for again
    Test u(200);
    bool died = false;
    u.worker.onRun = [&](StandIn::Picture const&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return std::exchange(died, true) ? "" : "die";
    };
    Owner& changing = u.Start();
    std::atomic<int> calls{0};
    RemotePicture p = kFew[0].picture();
    p.pixels = [&] {
        Sample s = kFew[0];
        s.number += calls++;
        return s.picture().pixels();
    };
    changing.samples[u.session->Add(std::move(p))] = kFew[0];
    CHECK(changing.run() && changing.failed.size() == 1 && changing.failed[1] == RemoteFailure::NoPixels && calls == 2);
}
