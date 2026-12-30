#include "RemoteFake.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "../engine/area_plan.h"
#include "../worker/wire_frame.h"
#include "../worker/wire_json.h"
#include "../worker/wire_parts.h"

namespace wire = srup::wire;
using wire::Fields;
using wire::Json;

namespace srup_app
{
    namespace
    {
        constexpr int64_t kStartMs = 5000;           // from renting until a machine runs
        constexpr int64_t kNoDestroyMs = 7 * 60000;  // longer than a run tries at its end
        constexpr int64_t kAwayMs = 5000;            // after `cut`
        constexpr int64_t kCallMs = 100;             // of vast.ai
        constexpr int kSlowTileMs = 3000;
        constexpr int64_t kSlowLineMs = 8000;        // for all parts of a result
        constexpr int kLoadSteps = 20;               // of 100 ms, for the download of the model
        constexpr size_t kWireBytes = 1 << 20;       // that wait on the line, each way
        constexpr size_t kPiece = 64 << 10;
        constexpr double kUpPerMs = 5000, kDownPerMs = 25000; // bytes: a line on which the progress can be seen
        constexpr int64_t kPixelsIn = int64_t{1} << 26, kPixelsOut = int64_t{1} << 28; // the real worker's limits
        constexpr float kStripeColor[3] = {255, 0, 160};

        struct Card
        {
            int64_t offer, machine; // numbers that no list of real machines has
            char const* name;
            double perHour;
            int ram, cap;
            double score;
        };
        constexpr Card kCards[] = {{990000000001, 990000000101, "TEST RTX 4090", 0.31, 24564, 890, 102.0},
                                   {990000000002, 990000000102, "TEST RTX 5090", 0.45, 32607, 1200, 198.8},
                                   {990000000003, 990000000103, "TEST RTX 3090", 0.18, 24576, 860, 41.0}};
        constexpr int64_t kEarlierMachine = 990000000104;
        constexpr int64_t kOtherKeysMachine = 990000000105, kOtherKeysId = 990;
        constexpr char kKeyMark[] = "7e57000000000001", kOtherKeyMark[] = "7e57000000000002";

        Json Object(std::initializer_list<std::pair<char const*, Json>> fields)
        {
            Json j = Json::object();
            for (auto const& [key, value] : fields) j.set(key, value);
            return j;
        }

        std::string TextOf(Json const& j, char const* key)
        {
            Json const* v = j.find(key);
            std::string const* s = v ? v->as_string() : nullptr;
            return s ? *s : std::string();
        }

        // ---- one connection

        struct Wire
        {
            std::mutex m;
            std::condition_variable cv;
            std::string up, down; // to the machine and from it
            bool closed = false;

            void Close()
            {
                std::lock_guard lock(m);
                closed = true;
                cv.notify_all();
            }
            // Waits until there is room for all of it. False: closed.
            bool Put(std::string& to, std::span<uint8_t const> bytes)
            {
                std::unique_lock lock(m);
                while (!bytes.empty())
                {
                    cv.wait(lock, [&] { return closed || to.size() < kWireBytes; });
                    if (closed) return false;
                    size_t const n = std::min(bytes.size(), kWireBytes - to.size());
                    to.append(reinterpret_cast<char const*>(bytes.data()), n);
                    bytes = bytes.subspan(n);
                    cv.notify_all();
                }
                return !closed;
            }
            // Waits for at least one byte. 0: closed.
            size_t Take(std::string& from, std::span<uint8_t> into)
            {
                std::unique_lock lock(m);
                cv.wait(lock, [&] { return closed || !from.empty(); });
                if (closed) return 0;
                size_t const n = std::min(into.size(), from.size());
                std::copy_n(from.data(), n, reinterpret_cast<char*>(into.data()));
                from.erase(0, n);
                cv.notify_all();
                return n;
            }
        };

        class WirePipe : public RemotePipe
        {
        public:
            explicit WirePipe(std::shared_ptr<Wire> line) : m_wire(std::move(line)) {}
            ~WirePipe() override { m_wire->Close(); }
            size_t Read(std::span<uint8_t> into) override { return m_wire->Take(m_wire->down, into); }
            bool Write(std::span<uint8_t const> bytes) override { return m_wire->Put(m_wire->up, bytes); }
            void Close() override { m_wire->Close(); }
            std::string Problem() override { return "TEST: the connection has ended"; }

        private:
            std::shared_ptr<Wire> m_wire;
        };

        // Makes a transfer take its time.
        class Pace
        {
        public:
            Pace(VastClock& clock, double bytesPerMs) : m_clock(clock), m_perMs(bytesPerMs) {}
            void Moved(size_t bytes)
            {
                m_owed += static_cast<double>(bytes) / m_perMs;
                if (m_owed < 10) return;
                m_clock.Sleep(static_cast<int64_t>(m_owed));
                m_owed = 0;
            }

        private:
            VastClock& m_clock;
            double const m_perMs;
            double m_owed = 0;
        };

        // ---- what the engine would do

        // The preset's timestep, exactly as src/engine/model_info.cpp has it: the import of a result asks for it. 0: no such one.
        float PresetTimestep(int64_t scale, int64_t creativity)
        {
            static constexpr float table[3][9] = {{0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.10f, 0.118f},
                                                  {0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.30f},
                                                  {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f}};
            if ((scale != 1 && scale != 2 && scale != 4) || creativity < 0 || creativity > 8) return 0;
            return table[scale == 4 ? 2 : scale - 1][creativity];
        }

        // The number of tiles along one side, as src/engine/tiling.cpp counts them.
        int64_t TilesAlong(int64_t length, int64_t scale, double overlap, bool fitted)
        {
            int64_t const tile = (fitted ? 1152 : 1024) / scale;
            if (length <= tile) return 1;
            int64_t step = std::max<int64_t>(1, static_cast<int64_t>(static_cast<double>(tile) * (1 - overlap)));
            if (fitted)
            {
                int64_t const shared = std::max<int64_t>(1, static_cast<int64_t>(overlap * 1024 + 0.5));
                step = std::max<int64_t>(1, tile - (shared + scale - 1) / scale);
            }
            return 1 + (length - tile + step - 1) / step;
        }

        // The tiles of a picture, by their name in the protocol; `overlap` as it came. 0: the engine makes no such plan.
        int64_t TilesOf(std::string const& tiling, int64_t width, int64_t height, int64_t scale, double overlap)
        {
            if (tiling == "whole") return 1;
            if (tiling != "area") return TilesAlong(width, scale, overlap, tiling == "fitted") * TilesAlong(height, scale, overlap, tiling == "fitted");
            try
            {
                int64_t count = 0;
                for (srup::AreaStrip const& s : srup::plan_area(width * scale, height * scale, std::max(overlap, srup::kAreaMinOverlap)).strips) count += s.count;
                return count;
            }
            catch (std::invalid_argument const&)
            {
                return 0;
            }
        }

        bool OneOf(std::string const& name, std::initializer_list<char const*> names)
        {
            return std::any_of(names.begin(), names.end(), [&](char const* n) { return name == n; });
        }

        // Whether a picture is asked for with nothing but the fields of the worker 0.6.0.
        bool KnownToPublished(Json const& asked)
        {
            Json known = Json::object();
            for (char const* key : {"type", "id", "width", "height", "sha256", "scale", "creativity", "timestep", "overlap", "attention", "exact_input", "seed",
                                    "tiling", "tile_pipeline", "low_bits", "codec"})
                if (Json const* const value = asked.find(key)) known.set(key, *value);
            return known == asked;
        }

        // ---- the machine's worker

        class Worker
        {
        public:
            struct Plan
            {
                int64_t tileMs = 150;
                bool cut = false, failSecond = false, noModel = false, noKey = false, silent = false, dead = false, published = false, slowLine = false;
                std::string gpu;
                int64_t memory = 0;
            };

            Worker(std::shared_ptr<VastClock> clock, Plan plan) : m_clock(std::move(clock)), m_plan(std::move(plan))
            {
                m_engine = std::thread([this] {
                    Guard([this] { Engine(); });
                });
            }
            ~Worker()
            {
                Die();
                m_engine.join();
                m_line.reset();
            }
            Worker(Worker const&) = delete;
            Worker& operator=(Worker const&) = delete;

            // The machine is gone.
            void Die()
            {
                std::lock_guard lock(m_mutex);
                m_dead = true;
                Drop();
                m_work.notify_all();
            }

            // Null: it does not answer. One connection at a time: a new one takes the place of the old one.
            std::unique_ptr<RemotePipe> Connect()
            {
                std::unique_ptr<Line> old; // its threads need the lock to end
                {
                    std::lock_guard lock(m_mutex);
                    if (m_dead || m_clock->NowMs() < m_awayUntil) return nullptr;
                    Drop();
                    old.swap(m_line);
                }
                old.reset();
                auto line = std::make_unique<Line>();
                line->frames.emplace_back(wire::kGreeting);
                std::lock_guard lock(m_mutex);
                if (m_dead) return nullptr;
                m_line = std::move(line);
                Line& now = *m_line;
                auto pipe = std::make_unique<WirePipe>(now.wire);
                now.reader = std::thread([this, &now] {
                    Guard([&] { Read(now); });
                });
                now.writer = std::thread([this, &now] {
                    Guard([&] { Write(now); });
                });
                return pipe;
            }

        private:
            struct Picture
            {
                Json asked; // as it was announced
                std::string id, attention, sha;
                wire::PartGrid in, out;
                int scale = 1, low = 0;
                wire::Codec codec = wire::Codec::Webp;
                int quality = 0; // with Jpeg
                float timestep = 0;
                int64_t tiles = 1, done = 0;
                std::vector<uint8_t> rgb; // whole, and fixed, from `queued` on
                std::vector<bool> have;
                std::string state = "receiving", code, message;
                double seconds = 0;
                bool ownTones = false; // Script::published
            };
            struct Line
            {
                std::shared_ptr<Wire> wire = std::make_shared<Wire>();
                std::condition_variable more;
                std::deque<std::string> frames; // they go before the parts
                std::deque<std::pair<std::shared_ptr<Picture>, int>> parts;
                bool over = false;
                std::thread reader, writer;

                ~Line() // `over` is set
                {
                    if (reader.joinable()) reader.join();
                    if (writer.joinable()) writer.join();
                }
            };
            using Lock = std::unique_lock<std::mutex>;

            // Nothing thrown on a thread of the worker may end the application: the machine is gone then.
            template <typename F>
            void Guard(F const& f) noexcept
            {
                try
                {
                    f();
                }
                catch (std::exception const&)
                {
                    Die();
                }
            }

            // ---- with the lock held

            void Drop()
            {
                if (!m_line) return;
                m_line->over = true;
                m_line->wire->Close();
                m_line->more.notify_all();
            }

            void Say(Json const& header)
            {
                if (!m_line || m_line->over) return;
                m_line->frames.push_back(wire::frame_head(header));
                m_line->more.notify_all();
            }

            void Refuse(char const* code, std::string const& id = {}, int64_t index = -1)
            {
                Json j = Object({{"type", "error"}, {"code", code}, {"message", "TEST: the stand-in refuses this"}});
                if (!id.empty()) j.set("id", id);
                if (index >= 0) j.set("index", index);
                Say(j);
            }

            // `p`: null for the one of `loaded`.
            Json Binding(Picture const* p) const
            {
                std::string const model = TextOf(m_load, "model"), vae = TextOf(m_load, "vae");
                bool const bf16 = model == "bf16", flash = model == "flash-int8", taef1 = vae == "taef1";
                // Of nothing: two digits that repeat, one for the model's fingerprint and one for the VAE's.
                auto const print = [](char digit) { return "sha256:" + std::string(64, digit); };
                int64_t const bytes = bf16 ? 7929931224 : flash ? 2077009336 : 4002479920;
                return Object({{"engine", "TEST"},
                               {"transformer", Object({{"name", "TEST-" + model}, {"fingerprint", print(bf16 ? 'b' : flash ? 'f' : 'a')}, {"bytes", bytes},
                                                       {"generation", "B"}, {"variant", flash ? "Flash" : "4B"}, {"precision", bf16 ? "bf16" : "int8-convrot"}})},
                               {"vae", Object({{"name", "TEST-" + vae}, {"fingerprint", print(taef1 ? 'd' : 'c')}, {"bytes", int64_t{taef1 ? 9848636 : 167666902}},
                                               {"layout", taef1 ? "taef1" : "bfl"}, {"precision", TextOf(m_load, "vae_precision")}})},
                               {"int8_path", bf16 ? "none" : TextOf(m_load, "int8_path") == "dequant" ? "dequant" : "fused"},
                               {"timestep", p ? Json(static_cast<double>(p->timestep)) : Json()},
                               {"attention", p ? Json(p->attention) : Json()}});
            }

            Json StateOf(Picture const& p, char const* type = "state") const
            {
                Json j = Object({{"type", type}, {"id", p.id}, {"state", p.state}, {"tiles", p.tiles}, {"tiles_done", p.done}});
                if (p.state == "receiving")
                {
                    Json missing = Json::array();
                    for (size_t i = 0; i < p.have.size(); ++i)
                        if (!p.have[i]) missing.add(static_cast<int64_t>(i));
                    j.set("missing", std::move(missing));
                }
                if (p.state == "failed") j.set("code", p.code), j.set("message", p.message);
                if (p.state == "done")
                {
                    j.set("width", p.out.width), j.set("height", p.out.height), j.set("parts", p.out.count()), j.set("low_bits", p.low);
                    j.set("seconds", p.seconds), j.set("binding", Binding(&p));
                }
                return j;
            }

            void SendPart(std::shared_ptr<Picture> const& p, int index)
            {
                if (!m_line || m_line->over) return;
                m_line->parts.emplace_back(p, index);
                m_line->more.notify_all();
            }

            bool Has(std::shared_ptr<Picture> const& p) const
            {
                auto const it = m_pictures.find(p->id);
                return it != m_pictures.end() && it->second == p;
            }

            // Whether it went on: false when the machine is gone, or `wanted` says so. The lock is let go meanwhile.
            template <typename F>
            bool Pause(Lock& lock, int64_t ms, F const& wanted)
            {
                for (int64_t const end = m_clock->NowMs() + ms; !m_dead && wanted();)
                {
                    int64_t const left = end - m_clock->NowMs();
                    if (left <= 0) return true;
                    lock.unlock();
                    m_clock->Sleep(std::min<int64_t>(left, 50));
                    lock.lock();
                }
                return false;
            }

            // ---- the engine's thread

            void Engine()
            {
                for (Lock lock(m_mutex);;)
                {
                    m_work.wait(lock, [&] { return m_dead || m_loading || (m_loaded && !m_queue.empty()); });
                    if (m_dead) return;
                    if (m_loading) Load(lock);
                    else Compute(lock);
                }
            }

            void Load(Lock& lock)
            {
                auto const always = [] { return true; };
                auto const tell = [&](char const* stage, int64_t step, int64_t steps) {
                    Json const transformer = *Binding(nullptr).find("transformer");
                    int64_t const bytes = transformer.find("bytes")->as_int().value_or(1);
                    Say(Object({{"type", "loading"}, {"stage", stage}, {"file", TextOf(transformer, "name")}, {"done", bytes * step / steps}, {"total", bytes}}));
                };
                for (int i = 0; i <= kLoadSteps; ++i)
                {
                    tell("download", i, kLoadSteps);
                    if (!Pause(lock, 100, always)) return;
                }
                for (int i = 0; i <= 2; ++i)
                {
                    tell("load", i, 2);
                    if (!Pause(lock, 150, always)) return;
                }
                m_loading = false;
                if (m_plan.noModel) return Refuse("engine");
                m_loaded = true;
                SayLoaded();
            }
            void SayLoaded()
            {
                Json j = m_load;
                j.set("type", "loaded"), j.set("binding", Binding(nullptr));
                Say(j);
            }

            void Compute(Lock& lock)
            {
                auto const known = m_pictures.find(m_queue.front());
                m_queue.pop_front();
                if (known == m_pictures.end()) return; // cancelled
                std::shared_ptr<Picture> const p = known->second;
                bool const second = ++m_begun == 2;
                int64_t const begin = m_clock->NowMs();
                p->state = "running";
                for (Say(StateOf(*p)); p->done < p->tiles; Say(StateOf(*p)))
                {
                    auto const wanted = [&] { return Has(p); };
                    if (!Pause(lock, m_plan.tileMs / 2, wanted)) return;
                    if (std::exchange(m_plan.cut, false)) // amid the picture
                    {
                        m_awayUntil = m_clock->NowMs() + kAwayMs;
                        Drop();
                    }
                    if (!Pause(lock, m_plan.tileMs - m_plan.tileMs / 2, wanted)) return;
                    ++p->done;
                    if (!second || !m_plan.failSecond) continue;
                    p->state = "failed", p->code = "engine", p->message = "TEST: this picture was to fail";
                    Say(StateOf(*p));
                    return;
                }
                p->state = "done", p->seconds = static_cast<double>(m_clock->NowMs() - begin) / 1000;
                Say(StateOf(*p));
                Say(StateOf(*p, "result"));
                for (int i = 0; i < p->out.count(); ++i) SendPart(p, i);
            }

            // ---- the threads of a connection

            void Read(Line& line)
            {
                wire::FrameReader reader;
                Pace pace(*m_clock, kUpPerMs);
                std::vector<uint8_t> buffer(kPiece);
                while (size_t const n = line.wire->Take(line.wire->up, buffer))
                {
                    pace.Moved(n);
                    std::span<uint8_t const> in(buffer.data(), n);
                    for (auto status = reader.feed(in); status != wire::FrameReader::Status::More; status = reader.feed(in))
                    {
                        std::lock_guard lock(m_mutex);
                        if (line.over) return;
                        if (status == wire::FrameReader::Status::Error) return Drop();
                        Handle(reader.frame());
                    }
                }
                std::lock_guard lock(m_mutex); // the other side has ended it
                line.over = true;
                line.more.notify_all();
            }

            void Write(Line& line)
            {
                Pace pace(*m_clock, kDownPerMs);
                auto const put = [&](uint8_t const* data, size_t size) {
                    for (std::span<uint8_t const> rest(data, size); !rest.empty();)
                    {
                        auto const piece = rest.first(std::min(rest.size(), kPiece));
                        if (!line.wire->Put(line.wire->down, piece)) return false;
                        pace.Moved(piece.size());
                        rest = rest.subspan(piece.size());
                    }
                    return true;
                };
                for (;;)
                {
                    std::string frame;
                    std::vector<uint8_t> data;
                    std::shared_ptr<Picture> picture;
                    int index = 0;
                    {
                        Lock lock(m_mutex);
                        line.more.wait(lock, [&] { return line.over || !line.frames.empty() || !line.parts.empty(); });
                        if (line.over) return;
                        if (!line.frames.empty())
                        {
                            frame = std::move(line.frames.front());
                            line.frames.pop_front();
                        }
                        else
                        {
                            std::tie(picture, index) = std::move(line.parts.front());
                            line.parts.pop_front();
                            if (!Has(picture)) continue; // cancelled meanwhile
                            if (m_plan.slowLine && !Pause(lock, kSlowLineMs / picture->out.count(), [&] { return !line.over && Has(picture); })) continue;
                        }
                    }
                    if (picture) frame = PartOf(*picture, index, data);
                    if (!put(reinterpret_cast<uint8_t const*>(frame.data()), frame.size()) || !put(data.data(), data.size())) return;
                }
            }

            // One part of the result, made only when it is sent: its frame's head, and its data. Without the lock: what it reads
            // of the picture does not change any more.
            static std::string PartOf(Picture const& p, int index, std::vector<uint8_t>& data)
            {
                wire::PartRect const r = p.out.rect(index);
                size_t const samples = 3 * r.pixels();
                std::vector<float> values(samples);
                float* v = values.data();
                for (int y = r.y; y < r.y + r.h; ++y)
                {
                    uint8_t const* const row = p.rgb.data() + size_t{3} * static_cast<size_t>(y / p.scale) * static_cast<size_t>(p.in.width);
                    for (int x = r.x; x < r.x + r.w; ++x)
                    {
                        bool const stripe = RemoteFake::OnStripe(x, y, p.out.width, p.out.height);
                        uint8_t const* const pixel = row + size_t{3} * static_cast<size_t>(x / p.scale);
                        float const tone = p.ownTones ? RemoteFake::OwnTone(x, y) : 1.0f;
                        for (int c = 0; c < 3; ++c)
                        {
                            float const from = static_cast<float>(pixel[c]);
                            *v++ = ((stripe ? (from + kStripeColor[c]) / 2 : from) * tone + 0.25f) / 255.0f;
                        }
                    }
                }
                std::vector<uint8_t> low(wire::low_bytes(samples, p.low));
                data.resize(samples);
                wire::to_fixed(values.data(), samples, p.low, data.data(), low.data());
                if (p.codec == wire::Codec::Webp)
                {
                    std::optional<std::vector<uint8_t>> packed = wire::encode_webp(data.data(), r.w, r.h);
                    if (!packed) throw std::bad_alloc();
                    data = std::move(*packed);
                }
                if (p.codec == wire::Codec::Jpeg)
                {
                    std::optional<std::vector<uint8_t>> packed = wire::encode_jpeg(data.data(), r.w, r.h, p.quality);
                    if (!packed) throw std::bad_alloc();
                    data = std::move(*packed);
                }
                int64_t const hiBytes = static_cast<int64_t>(data.size());
                data.insert(data.end(), low.begin(), low.end());
                return wire::frame_head(Object({{"type", "result_part"}, {"id", p.id}, {"index", index}, {"codec", wire::codec_name(p.codec)},
                                                {"hi_bytes", hiBytes}, {"sha256", wire::sha256_hex(data.data(), data.size())}}),
                                        data.size());
            }

            // ---- what the application says; with the lock held

            void Handle(wire::Frame const& f)
            {
                Json const& h = f.header;
                std::string const id = TextOf(h, "id");
                auto const known = m_pictures.find(id);
                bool const there = known != m_pictures.end();
                if (f.type == "hello") Welcome();
                else if (f.type == "load") OnLoad(h);
                else if (f.type == "picture") OnPicture(h, id);
                else if (f.type == "ping") Say(Object({{"type", "pong"}, {"n", Fields(h).integer("n")}}));
                else if (f.type == "cancel" && !h.find("id")) m_pictures.clear();
                else if (f.type == "ack" || f.type == "cancel")
                {
                    if (there) m_pictures.erase(known);
                    if (f.type != "ack" || !m_plan.dead) return;
                    m_awayUntil = INT64_MAX;
                    Drop();
                }
                else if (f.type != "picture_part" && f.type != "get") Refuse("unknown_type");
                else if (!there) Refuse("unknown_id", id);
                else if (f.type == "picture_part") OnPart(known->second, f);
                else
                {
                    std::shared_ptr<Picture> const p = known->second;
                    for (int64_t const index : Fields(h).integers("parts"))
                    {
                        if (p->state != "done" || index < 0 || index >= p->out.count()) return Refuse("invalid", id);
                        SendPart(p, static_cast<int>(index));
                    }
                }
            }

            void Welcome()
            {
                Json pictures = Json::array();
                for (auto const& [id, p] : m_pictures) pictures.add(StateOf(*p));
                int const api = m_plan.published ? RemoteFake::kPublishedApi : SRUP_API_VERSION;
                Json hello = Object({{"type", "welcome"}, {"protocol", wire::kProtocol}, {"worker", "TEST"}, {"api", api},
                            {"boot", "TEST"}, {"watchdog", m_plan.silent ? Json() : Json(m_plan.noKey ? "no_key" : "ok")},
                            {"gpu", Object({{"name", m_plan.gpu}, {"memory", m_plan.memory}, {"compute", "TEST"}, {"driver", "TEST"}})},
                            {"limits", Object({{"pictures", 8}, {"pixels_in", kPixelsIn}, {"pixels_out", kPixelsOut}, {"result_bytes", int64_t{4} << 30}})},
                            {"loaded", m_loaded ? m_load : Json()}, {"pictures", std::move(pictures)}});
                if (!m_plan.published)
                {
                    Json codecs = Json::array();
                    for (wire::Codec known : {wire::Codec::Raw, wire::Codec::Webp, wire::Codec::Jpeg}) codecs.add(wire::codec_name(known));
                    hello.set("codecs", std::move(codecs));
                }
                Say(hello);
            }

            void OnLoad(Json const& h)
            {
                Json load = Json::object();
                for (char const* key : {"model", "vae", "vae_precision", "int8_path"}) load.set(key, TextOf(h, key));
                if (!OneOf(TextOf(load, "model"), {"int8", "flash-int8", "bf16"}) || !OneOf(TextOf(load, "vae"), {"vae", "taef1"}) ||
                    !OneOf(TextOf(load, "vae_precision"), {"fp16", "bf16"}) || !OneOf(TextOf(load, "int8_path"), {"auto", "fused", "dequant"}) ||
                    (TextOf(load, "vae") == "taef1" && TextOf(load, "vae_precision") != "bf16"))
                    return Refuse("invalid");
                if (m_loaded && load == m_load) return SayLoaded();
                if (m_loading && load == m_load) return; // it is told when that is done
                if (m_loading || m_loaded) return Refuse("busy"); // the application never changes the model of a machine
                m_load = std::move(load);
                m_loading = true;
                m_work.notify_all();
            }

            void OnPicture(Json const& h, std::string const& id)
            {
                if (auto const known = m_pictures.find(id); known != m_pictures.end())
                    return known->second->asked == h ? Say(StateOf(*known->second)) : Refuse("id_in_use", id);
                Fields in(h);
                int64_t const width = in.integer("width"), height = in.integer("height"), scale = in.integer("scale"), creativity = in.integer("creativity");
                int64_t const low = in.integer("low_bits");
                double const timestep = in.number("timestep"), overlap = in.number("overlap");
                std::string const attention = in.str("attention"), tiling = in.str("tiling"), sha = in.str("sha256");
                std::optional<wire::Codec> const codec = wire::codec_from_name(in.str("codec"));
                in.boolean("exact_input"), in.boolean("tile_pipeline"), in.integer("seed");
                bool const jpeg = codec == wire::Codec::Jpeg;
                int64_t const quality = jpeg ? in.integer("quality") : 0;
                // The real one would overlook a field that it does not know, and make something else than was asked for.
                if (m_plan.published && !KnownToPublished(h)) return Refuse("invalid", id);
                float const preset = PresetTimestep(scale, creativity);
                if (!in.ok() || id.empty() || width < 1 || height < 1 || preset <= 0 || !wire::valid_low_bits(low) || !(timestep >= 0) || !(overlap > 0 && overlap < 1) ||
                    !OneOf(attention, {"default", "flash2", "mea", "int8"}) || !OneOf(tiling, {"area", "fitted", "grid1024", "whole"}) || !codec ||
                    (jpeg && (low != 0 || !wire::valid_quality(quality))) || !wire::is_sha256_hex(sha))
                    return Refuse("invalid", id);
                if (width > 65536 || height > 65536 || width * height > kPixelsIn || width * height * scale * scale > kPixelsOut) return Refuse("too_large", id);
                int64_t const tiles = TilesOf(tiling, width, height, scale, overlap);
                if (tiles < 1) return Refuse("invalid", id);
                auto const p = std::make_shared<Picture>();
                p->asked = h, p->id = id, p->sha = sha, p->codec = *codec, p->quality = static_cast<int>(quality);
                p->attention = attention == "default" ? "flash2" : attention;
                p->in = {static_cast<int>(width), static_cast<int>(height)};
                p->out = {static_cast<int>(width * scale), static_cast<int>(height * scale)};
                p->scale = static_cast<int>(scale), p->low = static_cast<int>(low);
                p->timestep = timestep > 0 ? static_cast<float>(timestep) : preset;
                p->tiles = tiles;
                p->ownTones = m_plan.published;
                p->have.assign(static_cast<size_t>(p->in.count()), false);
                p->rgb.resize(size_t{3} * static_cast<size_t>(width) * static_cast<size_t>(height));
                m_pictures[id] = p;
                Say(StateOf(*p));
            }

            void OnPart(std::shared_ptr<Picture> const& p, wire::Frame const& f)
            {
                Fields in(f.header);
                int64_t const index = in.integer("index");
                std::optional<wire::Codec> const codec = wire::codec_from_name(in.str("codec"));
                std::string const sha = in.str("sha256");
                if (!in.ok() || index < 0 || index >= p->in.count()) return Refuse("invalid", p->id);
                size_t const at = static_cast<size_t>(index);
                if (p->have[at]) return;
                wire::PartRect const r = p->in.rect(static_cast<int>(index));
                size_t const stride = size_t{3} * static_cast<size_t>(p->in.width);
                uint8_t* const place = p->rgb.data() + static_cast<size_t>(r.y) * stride + size_t{3} * static_cast<size_t>(r.x);
                if (!codec || *codec == wire::Codec::Jpeg || wire::sha256_hex(f.data.data(), f.data.size()) != sha ||
                    !wire::decode_part(*codec, f.data.data(), f.data.size(), r.w, r.h, place, stride))
                    return Refuse("bad_part", p->id, index);
                p->have[at] = true;
                if (std::find(p->have.begin(), p->have.end(), false) != p->have.end()) return;
                if (wire::sha256_hex(p->rgb.data(), p->rgb.size()) != p->sha)
                {
                    p->have.assign(p->have.size(), false);
                    Refuse("bad_picture", p->id);
                }
                else
                {
                    p->state = "queued";
                    m_queue.push_back(p->id);
                    m_work.notify_all();
                }
                Say(StateOf(*p));
            }

            std::shared_ptr<VastClock> const m_clock;
            std::mutex m_mutex; // of all that follows
            Plan m_plan;
            std::condition_variable m_work;
            std::unique_ptr<Line> m_line;
            std::map<std::string, std::shared_ptr<Picture>> m_pictures;
            std::deque<std::string> m_queue;
            Json m_load;
            bool m_dead = false, m_loading = false, m_loaded = false;
            int m_begun = 0;
            int64_t m_awayUntil = 0;
            std::thread m_engine;
        };

        class WorkerLink : public RemoteLink
        {
        public:
            explicit WorkerLink(std::shared_ptr<Worker> worker) : m_worker(std::move(worker)) {}
            std::unique_ptr<RemotePipe> Connect(VastStop const&) override { return m_worker ? m_worker->Connect() : nullptr; }
            Failure LastFailure() override { return Failure::NotReady; }
            std::string LastProblem() override { return "TEST: the machine does not answer"; }

        private:
            std::shared_ptr<Worker> const m_worker;
        };
    }

    // ---- vast.ai ---------------------------------------------------------------------------------------------------

    class RemoteFake::Account
    {
    public:
        Account(Script script, int tileMs, VastClock* given) : m_script(script), m_tileMs(script.slow ? kSlowTileMs : tileMs)
        {
            if (given) m_clock = std::shared_ptr<VastClock>(given, [](VastClock*) {});
            else m_clock = std::make_shared<VastSystemClock>();
        }

        VastReply Call(std::string_view method, std::string_view path, std::string const& body, VastStop const& stop)
        {
            if (stop) return {VastReply::State::NotSent, 0, {}, "cancelled"};
            m_clock->Sleep(kCallMs);
            std::shared_ptr<Worker> gone; // its end waits for its threads: without the lock
            std::lock_guard lock(m_mutex);
            constexpr std::string_view kAsks = "/api/v0/asks/", kInstances = "/api/v0/instances/";
            if (path == "/api/v0/users/current/") return Answer(200, Object({{"credit", 12.34}, {"can_pay", true}}));
            if (path == "/api/v0/bundles/") return Answer(200, Object({{"offers", Offers(body)}}));
            if (path.starts_with("/api/v1/instances/"))
            {
                Json list = Json::array();
                for (auto const& [id, m] : m_machines) list.add(Show(id, m));
                return Answer(200, Object({{"success", true}, {"instances", std::move(list)}, {"next_token", Json()}}));
            }
            if (path.starts_with(kAsks) && method == "PUT") return Rent(NumberIn(path.substr(kAsks.size())), body);
            if (!path.starts_with(kInstances)) return Answer(404, No("no_such_path"));
            auto const it = m_machines.find(NumberIn(path.substr(kInstances.size())));
            if (it == m_machines.end()) return Answer(404, No("no_such_instance"));
            if (method == "GET") return Answer(200, Object({{"instances", Show(it->first, it->second)}}));
            if (method == "POST") return Answer(200, Object({{"success", true}}));
            if (method != "DELETE") return Answer(400, No("no_such_method"));
            int64_t const now = m_clock->NowMs();
            if (!it->second.firstTry) it->second.firstTry = now;
            if (m_script.nodestroy && now - *it->second.firstTry < kNoDestroyMs) return Answer(503, No("TEST: it cannot be destroyed yet"));
            gone = std::move(it->second.worker);
            m_machines.erase(it);
            if (gone) gone->Die();
            return Answer(200, Object({{"success", true}}));
        }

        std::unique_ptr<RemoteLink> Link(std::vector<VastSsh> const& to)
        {
            std::lock_guard lock(m_mutex);
            for (auto const& [id, m] : m_machines)
                if (std::any_of(to.begin(), to.end(), [&, port = PortOf(id)](VastSsh const& a) { return a.port == port; }))
                    return std::make_unique<WorkerLink>(m.worker);
            return std::make_unique<WorkerLink>(nullptr);
        }

        // A machine of an earlier start. `id` 0: a new one.
        void Restore(int64_t id, std::string const& label, int64_t machine, double perHour)
        {
            std::lock_guard lock(m_mutex);
            if (id == 0) id = m_nextId;
            m_nextId = std::max(m_nextId, id + 1);
            Machine m;
            m.label = label, m.machine = machine, m.perHour = perHour, m.runsAt = m_clock->NowMs();
            m_machines.emplace(id, std::move(m));
        }

        Script const m_script;

        int Rented() const
        {
            std::lock_guard lock(m_mutex);
            return m_rented;
        }
        int Running() const
        {
            std::lock_guard lock(m_mutex);
            return static_cast<int>(m_machines.size());
        }

    private:
        struct Machine
        {
            std::string label;
            int64_t machine = 0;
            double perHour = 0;
            int64_t runsAt = 0;
            bool exited = false;
            std::optional<int64_t> firstTry; // to destroy it
            std::shared_ptr<Worker> worker;  // none: of an earlier start
        };

        static VastReply Answer(int status, Json const& body) { return {VastReply::State::Answered, status, body.dump(), {}}; }
        static Json No(char const* error) { return Object({{"success", false}, {"error", error}}); }
        static int PortOf(int64_t id) { return static_cast<int>(20000 + id % 40000); }
        static int64_t NumberIn(std::string_view text) // that it begins with; 0: none
        {
            int64_t v = 0;
            std::from_chars(text.data(), text.data() + text.size(), v);
            return v;
        }

        // With the lock held, all of them.

        bool Free(Card const& c) const
        {
            return !(m_firstTaken && *m_firstTaken == c.offer) &&
                   std::none_of(m_machines.begin(), m_machines.end(), [&](auto const& m) { return m.second.machine == c.machine; });
        }

        // Those that the search asks for; the client looks at every condition itself.
        Json Offers(std::string const& body) const
        {
            std::optional<Json> const asked = Json::parse(body);
            auto const limit = [&](char const* key, char const* what, double none) {
                Json const* const c = asked ? asked->find(key) : nullptr;
                Json const* const v = c ? c->find(what) : nullptr;
                return v ? v->as_number().value_or(none) : none;
            };
            Json list = Json::array();
            for (Card const& c : kCards)
            {
                if (!Free(c) || c.ram < limit("gpu_ram", "gte", 0) || c.perHour > limit("dph_total", "lte", 1e9)) continue;
                list.add(Object({{"id", c.offer}, {"machine_id", c.machine}, {"verification", "verified"}, {"rentable", true}, {"rented", false}, {"is_bid", false},
                                 {"num_gpus", 1}, {"gpu_arch", "nvidia"}, {"cpu_arch", "amd64"}, {"compute_cap", c.cap}, {"cuda_max_good", 13.2}, {"gpu_ram", c.ram},
                                 {"reliability", 0.999}, {"direct_port_count", 10}, {"disk_space", 500}, {"dph_total", c.perHour}, {"duration", 30 * 86400},
                                 {"hosting_type", 0}, {"dlperf", c.score}, {"inet_down", 800}, {"inet_up", 400}, {"inet_down_cost", 0.004}, {"inet_up_cost", 0.004},
                                 {"gpu_name", c.name}, {"geolocation", "TEST"}}));
            }
            return list;
        }

        VastReply Rent(int64_t offer, std::string const& body)
        {
            if (m_script.nocredit) return Answer(400, No("TEST: insufficient credit"));
            if (m_script.unclear && !std::exchange(m_lost, true)) return {VastReply::State::Unknown, 0, {}, "TEST: the reply is lost"};
            if (m_script.taken && !m_firstTaken) m_firstTaken = offer;
            auto const c = std::find_if(std::begin(kCards), std::end(kCards), [&](Card const& x) { return x.offer == offer; });
            if (c == std::end(kCards) || !Free(*c))
                return Answer(404, Object({{"success", false}, {"error", "invalid_args"}, {"msg", "error 404/3603: no_such_ask TEST: the offer is taken"}}));
            std::optional<Json> const asked = Json::parse(body);
            Machine m;
            m.label = asked ? TextOf(*asked, "label") : std::string();
            if (m.label.empty()) return Answer(400, No("no_label"));
            m.machine = c->machine, m.perHour = c->perHour, m.runsAt = m_clock->NowMs() + kStartMs;
            Worker::Plan plan;
            plan.tileMs = m_tileMs, plan.cut = m_script.cut, plan.failSecond = m_script.failpicture;
            bool const first = m_rented == 0;
            m.exited = m_script.nostart && first;
            plan.noModel = m_script.nomodel && first, plan.dead = m_script.dead && first, plan.noKey = m_script.nowatchdog;
            plan.silent = m_script.mutewatchdog, plan.published = m_script.published, plan.slowLine = m_script.slowline;
            plan.gpu = c->name, plan.memory = int64_t{c->ram} << 20;
            m.worker = std::make_shared<Worker>(m_clock, std::move(plan));
            int64_t const id = m_nextId++;
            m_machines.emplace(id, std::move(m));
            ++m_rented;
            return Answer(200, Object({{"success", true}, {"new_contract", id}}));
        }

        // Addresses that lead nowhere (RFC 5737, RFC 2606).
        Json Show(int64_t id, Machine const& m) const
        {
            bool const runs = !m.exited && m_clock->NowMs() >= m.runsAt;
            char const* const says = runs ? "TEST: it runs" : m.exited ? "TEST: it has exited" : "TEST: it starts";
            Json ports;
            if (runs)
            {
                Json bound = Json::array();
                bound.add(Object({{"HostIp", "0.0.0.0"}, {"HostPort", std::to_string(PortOf(id))}}));
                ports = Object({{"22/tcp", std::move(bound)}});
            }
            return Object({{"id", id}, {"label", m.label}, {"machine_id", m.machine},
                           {"actual_status", runs ? "running" : m.exited ? "exited" : "loading"},
                           {"status_msg", says}, {"dph_total", m.perHour}, {"public_ipaddr", "192.0.2.1"},
                           {"ssh_host", "ssh.invalid"}, {"ssh_port", PortOf(id)}, {"ports", std::move(ports)}});
        }

        int const m_tileMs;
        std::shared_ptr<VastClock> m_clock; // the workers have it too
        mutable std::mutex m_mutex;         // of all that follows
        std::map<int64_t, Machine> m_machines;
        int64_t m_nextId = 1001;
        int m_rented = 0;
        std::optional<int64_t> m_firstTaken;
        bool m_lost = false; // the reply to a rental
    };

    class RemoteFake::AccountTransport : public VastTransport
    {
    public:
        explicit AccountTransport(std::shared_ptr<Account> account) : m_account(std::move(account)) {}
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override
        {
            return m_account->Call(method, path, body, stop);
        }
        std::string KeyMark() const override { return kKeyMark; }

    private:
        std::shared_ptr<Account> const m_account;
    };

    class RemoteFake::NotedJournal : public VastJournal
    {
    public:
        NotedJournal(std::shared_ptr<Account> account, std::filesystem::path folder) : VastJournal(std::move(folder)), m_account(std::move(account)) {}
        VastError Open() override
        {
            VastError const error = VastJournal::Open();
            if (error || m_opened) return error;
            m_opened = true;
            std::vector<VastEntry> noted;
            Entries(noted);
            bool others = false; // those of another key are in no account that this one shows
            for (VastEntry const& e : noted)
                if (e.key == kOtherKeyMark) others = true;
                else if (e.id != 0) m_account->Restore(e.id, e.label, e.machine, e.perHour);
            if (m_account->m_script.leftover) m_account->Restore(0, NewLabel(), kEarlierMachine, 0.25);
            if (m_account->m_script.otherkey && !others)
            {
                int64_t const now = VastSystemClock().UnixSeconds();
                VastEntry e{NewLabel(), 0, kOtherKeysMachine, 0.25, now, kOtherKeysId, now, true};
                e.key = kOtherKeyMark;
                Save(e);
            }
            return error;
        }

    private:
        std::shared_ptr<Account> const m_account;
        bool m_opened = false;
    };

    // ---- the whole of it -------------------------------------------------------------------------------------------

    RemoteFake::Script RemoteFake::ReadScript(std::string_view words)
    {
        Script s;
        while (!words.empty())
        {
            size_t const end = std::min(words.find(','), words.size());
            std::string_view word = words.substr(0, end);
            words.remove_prefix(std::min(end + 1, words.size()));
            while (word.starts_with(' ')) word.remove_prefix(1);
            while (word.ends_with(' ')) word.remove_suffix(1);
            s.taken = s.taken || word == "taken";
            s.cut = s.cut || word == "cut";
            s.nodestroy = s.nodestroy || word == "nodestroy";
            s.leftover = s.leftover || word == "leftover";
            s.slow = s.slow || word == "slow";
            s.failpicture = s.failpicture || word == "failpicture";
            s.nostart = s.nostart || word == "nostart";
            s.nomodel = s.nomodel || word == "nomodel";
            s.nowatchdog = s.nowatchdog || word == "nowatchdog";
            s.nocredit = s.nocredit || word == "nocredit";
            s.unclear = s.unclear || word == "unclear";
            s.dead = s.dead || word == "dead";
            s.otherkey = s.otherkey || word == "otherkey";
            s.mutewatchdog = s.mutewatchdog || word == "mutewatchdog";
            s.nomemory = s.nomemory || word == "nomemory";
            s.published = s.published || word == "published";
            s.slowline = s.slowline || word == "slowline";
        }
        return s;
    }

    RemoteFake::RemoteFake(Script script, int tileMs, VastClock* clock) : m_account(std::make_shared<Account>(script, tileMs, clock)) {}
    RemoteFake::~RemoteFake() = default;

    std::unique_ptr<VastTransport> RemoteFake::Transport() { return std::make_unique<AccountTransport>(m_account); }

    RunSsh RemoteFake::Ssh()
    {
        RunSsh ssh;
        ssh.publicKey = "ssh-ed25519 TEST";
        ssh.link = [account = m_account](std::vector<VastSsh> const& to) { return account->Link(to); };
        return ssh;
    }

    std::shared_ptr<VastJournal> RemoteFake::Journal(std::filesystem::path folder) { return std::make_shared<NotedJournal>(m_account, std::move(folder)); }

    int RemoteFake::Rented() const { return m_account->Rented(); }
    int RemoteFake::Running() const { return m_account->Running(); }

    bool RemoteFake::OnStripe(int x, int y, int width, int height)
    {
        int const broad = std::clamp(std::min(width, height) / 12, 4, 64);
        return (x + y) / broad % 4 == 0;
    }

    float RemoteFake::OwnTone(int x, int y) { return 1.0f - 0.04f * static_cast<float>((x / 256 + 2 * (y / 256)) % 3); }
}
