#include "RemoteSession.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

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
        using Kind = RemoteEvent::Kind;

        constexpr int64_t kWaitMs = 50;           // the session's thread looks at the clock at least this often
        constexpr int64_t kPauseFirstMs = 1000;   // before connecting again; doubled up to the most until something advances
        constexpr int64_t kPauseMostMs = 10000;
        constexpr size_t kWriteAtOnce = 16 * 1024;  // each piece that is taken shows that the connection lives
        constexpr int64_t kUnseenMost = 4 << 20;    // bytes written that may still wait in the buffers on the way,
        constexpr int64_t kUnseenPerMs = 32;        // and leave them this fast on a slow line: only then can an answer come
        constexpr size_t kReadAtOnce = 256 * 1024;
        constexpr size_t kReceivedMost = 64u << 20; // of frames not yet looked at; the reader then waits
        constexpr size_t kHeaderWeight = 64;        // a parsed header takes up to this many times its bytes
        constexpr int kPixelsMost = 2;              // pictures whose pixels are held
        constexpr int64_t kSideMost = 65536;
        constexpr int64_t kResultPixelsMost = int64_t{1} << 28; // 16384 x 16384
        constexpr int64_t kCredit = 1 << 20;        // so many bytes of parts under way count as progress on a slow line,
        constexpr int kCreditsMost = 48;            // but no more than one part has, and not again by another connection
        constexpr int kRetries = 3;                 // of a damaged part, or of a picture the worker does not know
        constexpr int kPictureRestarts = 2;         // attempts at a picture during which the worker ended
        constexpr int kBlankRestarts = 2;           // ends of the worker without a picture to blame, since the last result
        constexpr int kNonsense = 3;                // breaches of the protocol in one session
        constexpr int kOutOfMemory = 2;             // pictures in a row
        constexpr int kEngineErrors = 3;            // the same
        constexpr size_t kLoadKeysMost = 16;        // stages and files of a load that count as progress,
        constexpr int64_t kLoadSteps = 1000;        // each in so many steps of its size: 25 MB of a model of 25 GB
        constexpr int kLoadAgain = 5;               // and as often from the start again: the worker may have to repeat a download

        // The other side broke the protocol.
        struct Nonsense
        {
            std::string text;
        };

        // For a detail line: no control characters, at most 300 bytes, cut between characters.
        std::string CleanText(std::string_view text)
        {
            std::string out;
            for (char c : text)
            {
                if (out.size() >= 300 && (static_cast<unsigned char>(c) & 0xC0) != 0x80) break;
                out += static_cast<unsigned char>(c) < 0x20 || c == 0x7F ? ' ' : c;
            }
            return out;
        }

        Json Message(char const* type)
        {
            Json j = Json::object();
            j.set("type", type);
            return j;
        }

        std::string TextOf(Json const& o, char const* key)
        {
            Json const* v = o.find(key);
            std::string const* s = v ? v->as_string() : nullptr;
            return s ? *s : std::string();
        }

        std::string RandomText()
        {
            std::random_device random;
            std::string text;
            for (int i = 0; i < 12; ++i) text += "0123456789abcdef"[random() & 15];
            return text;
        }

        uint64_t ResultBytes(RemotePicture const& p)
        {
            return uint64_t{6} * static_cast<uint64_t>(p.width) * static_cast<uint64_t>(p.height) * static_cast<uint64_t>(p.scale) *
                   static_cast<uint64_t>(p.scale);
        }

        wire::PartGrid ResultGrid(RemotePicture const& p) { return {p.width * p.scale, p.height * p.scale}; }

        // ---- the binding

        std::string FileName(Fields& in, char const* what)
        {
            std::string name = in.str("name");
            bool const good = !name.empty() && name.size() <= 255 &&
                              std::none_of(name.begin(), name.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == '/' || c == '\\'; });
            if (in.ok() && !good) throw Nonsense{std::string("the binding: the name of the ") + what};
            return name;
        }

        std::string Fingerprint(Fields& in, char const* what)
        {
            std::string print = in.str("fingerprint");
            if (in.ok() && (!print.starts_with("sha256:") || !wire::is_sha256_hex(std::string_view(print).substr(7))))
                throw Nonsense{std::string("the binding: the fingerprint of the ") + what};
            return print;
        }

        uint64_t FileBytes(Fields& in, char const* what)
        {
            int64_t const bytes = in.integer("bytes");
            if (in.ok() && bytes <= 0) throw Nonsense{std::string("the binding: the size of the ") + what};
            return static_cast<uint64_t>(bytes);
        }

        // One of `names`, as the value beside it.
        template <typename T>
        T Named(Fields& in, char const* key, std::initializer_list<std::pair<char const*, T>> names)
        {
            std::string const name = in.str(key);
            for (auto const& [known, value] : names)
                if (name == known) return value;
            if (in.ok()) throw Nonsense{std::string("the binding: unknown ") + key + " '" + CleanText(name) + "'"};
            return names.begin()->second;
        }

        // Everything srup_job_import_layer would refuse is refused here, before a result is waited for. `asked`: the explicit
        // timestep of the picture (0: none), or null for the binding of `loaded`, which has no timestep and attention.
        RemoteBinding ReadBinding(Json const* binding, double const* asked)
        {
            static Json const nothing;
            auto const part = [&](char const* key) -> Json const& {
                Json const* v = binding ? binding->find(key) : nullptr;
                return v ? *v : nothing;
            };
            Fields all(binding ? *binding : nothing), t(part("transformer")), v(part("vae"));
            RemoteBinding b;
            b.engine = all.str("engine");
            b.transformerName = FileName(t, "transformer"), b.vaeName = FileName(v, "VAE");
            b.transformerFingerprint = Fingerprint(t, "transformer"), b.vaeFingerprint = Fingerprint(v, "VAE");
            b.transformerBytes = FileBytes(t, "transformer"), b.vaeBytes = FileBytes(v, "VAE");
            b.generation = Named<srup_generation>(t, "generation", {{"A", SRUP_GEN_A}, {"B", SRUP_GEN_B}});
            b.variant = Named<srup_variant>(
                t, "variant", {{"4B", SRUP_VARIANT_4B}, {"Flash", SRUP_VARIANT_FLASH}, {"other", SRUP_VARIANT_OTHER}});
            b.precision = Named<srup_precision>(t, "precision", {{"bf16", SRUP_PRECISION_BF16}, {"int8-convrot", SRUP_PRECISION_INT8_CONVROT}});
            b.vaeLayout = Named<srup_vae_layout>(
                v, "layout", {{"bfl", SRUP_VAE_BFL}, {"diffusers", SRUP_VAE_DIFFUSERS}, {"taef1", SRUP_VAE_TAEF1}});
            b.vaePrecision = Named<srup_vae_precision>(v, "precision", {{"fp16", SRUP_VAE_FP16}, {"bf16", SRUP_VAE_BF16}});
            b.int8Path = Named<int32_t>(all, "int8_path", {{"none", 0}, {"fused", 1}, {"dequant", 2}});
            if (asked)
            {
                b.timestep = static_cast<float>(all.number("timestep"));
                b.attention = all.str("attention");
            }
            for (Fields const* f : {&all, &t, &v})
                if (!f->ok()) throw Nonsense{"the binding: '" + f->bad() + "' is missing or of the wrong type"};
            if (b.engine.size() > 100 || CleanText(b.engine) != b.engine) throw Nonsense{"the binding: the engine's version"};
            if ((b.precision == SRUP_PRECISION_BF16) != (b.int8Path == 0)) throw Nonsense{"the binding: the INT8 path and the precision"};
            if (b.vaeLayout == SRUP_VAE_TAEF1 && b.vaePrecision != SRUP_VAE_BF16) throw Nonsense{"the binding: the VAE's precision"};
            if (!asked) return b;
            if (!std::isfinite(b.timestep) || b.timestep <= 0 || (*asked > 0 && static_cast<float>(*asked) != b.timestep))
                throw Nonsense{"the binding: the timestep"};
            if (b.attention != "flash2" && b.attention != "mea" && b.attention != "int8" && b.attention != "naive")
                throw Nonsense{"the binding: the attention"};
            return b;
        }

        // ---- pixels

        // Input part `r` of the picture, encoded, and the name of its codec.
        std::vector<uint8_t> EncodePart(uint8_t const* rgb, int width, wire::PartRect const& r, bool webp, wire::Codec& codec)
        {
            size_t const row = size_t{3} * static_cast<size_t>(r.w), stride = size_t{3} * static_cast<size_t>(width);
            std::vector<uint8_t> raw(row * static_cast<size_t>(r.h));
            uint8_t const* from = rgb + static_cast<size_t>(r.y) * stride + size_t{3} * static_cast<size_t>(r.x);
            for (int y = 0; y < r.h; ++y) std::memcpy(raw.data() + static_cast<size_t>(y) * row, from + static_cast<size_t>(y) * stride, row);
            codec = wire::Codec::Raw;
            if (!webp) return raw;
            std::optional<std::vector<uint8_t>> packed = wire::encode_webp(raw.data(), r.w, r.h);
            if (!packed || packed->size() >= raw.size()) return raw; // noise
            codec = wire::Codec::Webp;
            return std::move(*packed);
        }

        // A result part's bytes into its place in the layer. False when they are not exactly such a part.
        bool DecodePart(std::vector<uint8_t> const& data, size_t hiBytes, wire::Codec codec, int lowBits, wire::PartRect const& r,
                        uint16_t* layer, int width)
        {
            size_t const row = size_t{3} * static_cast<size_t>(r.w), samples = size_t{3} * r.pixels();
            size_t const low = wire::low_bytes(samples, lowBits);
            if (hiBytes > data.size() || data.size() - hiBytes != low) return false;
            uint8_t const* hi = data.data();
            uint8_t const* const lo = data.data() + hiBytes;
            std::unique_ptr<uint8_t[]> decoded;
            if (codec == wire::Codec::Raw)
            {
                if (hiBytes != samples) return false;
            }
            else
            {
                decoded = std::make_unique_for_overwrite<uint8_t[]>(samples);
                if (!wire::decode_part(codec, hi, hiBytes, r.w, r.h, decoded.get(), row)) return false;
                hi = decoded.get();
            }
            for (int y = 0; y < r.h; ++y)
            {
                uint16_t* out = layer + size_t{3} * (static_cast<size_t>(r.y + y) * static_cast<size_t>(width) + static_cast<size_t>(r.x));
                size_t i = static_cast<size_t>(y) * row;
                size_t const end = i + row;
                if (lowBits == 8)
                    for (; i < end; ++i) *out++ = static_cast<uint16_t>(hi[i] << 8 | lo[i]);
                else if (lowBits == 4)
                    for (; i < end; ++i) *out++ = static_cast<uint16_t>(hi[i] << 8 | (lo[i / 2] >> (i % 2 * 4) & 15) << 4);
                else
                    for (; i < end; ++i) *out++ = static_cast<uint16_t>(hi[i] << 8);
            }
            return true;
        }
    }

    void FillLayerSource(RemoteBinding const& b, srup_file_info& transformer, srup_file_info& vae, srup_layer_source& source)
    {
        transformer = {}, vae = {}, source = {};
        transformer.size = sizeof transformer, vae.size = sizeof vae, source.size = sizeof source;
        auto const print = [](srup_file_info& info, std::string const& text) {
            std::memcpy(info.fingerprint, text.data(), std::min(text.size(), sizeof info.fingerprint - 1));
        };
        transformer.kind = SRUP_FILE_TRANSFORMER, vae.kind = SRUP_FILE_VAE;
        transformer.generation = b.generation, transformer.variant = b.variant, transformer.precision = b.precision;
        transformer.file_bytes = b.transformerBytes, vae.file_bytes = b.vaeBytes;
        vae.vae_layout = b.vaeLayout;
        print(transformer, b.transformerFingerprint), print(vae, b.vaeFingerprint);
        source.transformer = &transformer, source.vae = &vae;
        source.transformer_name = b.transformerName.c_str(), source.vae_name = b.vaeName.c_str();
        source.vae_precision = b.vaePrecision, source.int8_path = b.int8Path, source.timestep = b.timestep;
        source.attention = b.attention.c_str(), source.engine_version = b.engine.c_str();
    }

    // One thread, Loop, owns the pictures and decides everything. The others only carry: a reader and a writer for each
    // connection, and one that fetches pixels. What they and the public functions exchange is under m_mutex.
    class RemoteSession::Impl
    {
    public:
        Impl(RemoteLink& link, RemoteLoad load, RemoteOptions options, VastClock* clock)
            : m_link(link), m_load(std::move(load)), m_options(std::move(options)), m_clock(clock ? *clock : m_systemClock), m_prefix(RandomText())
        {
            m_fetcher = std::thread([this] { FetchLoop(); });
            try
            {
                m_thread = std::thread([this] { Loop(); });
            }
            catch (...)
            {
                Close();
                m_fetcher.join();
                throw;
            }
        }

        ~Impl()
        {
            Close();
            m_thread.join();
            m_fetcher.join();
        }

        uint64_t Add(RemotePicture picture)
        {
            std::lock_guard lock(m_mutex);
            uint64_t const id = ++m_lastId;
            if (m_over || m_closing) return id;
            m_live.insert(id);
            m_commands.push_back({Command::What::Add, id, std::move(picture)});
            m_wake.notify_all();
            return id;
        }

        void Cancel(uint64_t id)
        {
            if (id == 0) return;
            std::deque<RemoteEvent> dropped; // freed without the lock
            std::lock_guard lock(m_mutex);
            for (size_t i = 0; i < m_events.size();)
            {
                if (m_events[i].picture != id)
                {
                    ++i;
                    continue;
                }
                dropped.push_back(std::move(m_events[i]));
                m_events.erase(m_events.begin() + static_cast<std::ptrdiff_t>(i));
            }
            if (m_live.erase(id) == 0 || m_over) return; // failed, or stored: the session has forgotten it
            m_commands.push_back({Command::What::Cancel, id, {}});
            m_wake.notify_all();
        }

        void CancelAll()
        {
            std::deque<RemoteEvent> dropped;
            std::vector<Command> before; // with callbacks of the owner's, which must not be freed under the lock
            std::lock_guard lock(m_mutex);
            m_live.clear();
            for (size_t i = 0; i < m_events.size();)
            {
                if (m_events[i].picture == 0)
                {
                    ++i;
                    continue;
                }
                dropped.push_back(std::move(m_events[i]));
                m_events.erase(m_events.begin() + static_cast<std::ptrdiff_t>(i));
            }
            if (m_over) return;
            before.swap(m_commands); // nothing before this matters any more
            m_commands.push_back({Command::What::CancelAll, 0, {}});
            m_wake.notify_all();
        }

        void Stored(uint64_t id)
        {
            std::lock_guard lock(m_mutex);
            if (m_live.erase(id) == 0 || m_over) return;
            m_commands.push_back({Command::What::Stored, id, {}});
            m_wake.notify_all();
        }

        bool Next(RemoteEvent& event, int64_t waitMs)
        {
            RemoteEvent const old = std::exchange(event, {}); // freed without the lock: a result may be large
            std::unique_lock lock(m_mutex);
            m_told.wait_for(lock, std::chrono::milliseconds(waitMs), [&] { return m_closing || m_over || !m_events.empty(); });
            if (m_closing || m_events.empty()) return false;
            event = std::move(m_events.front());
            m_events.pop_front();
            return true;
        }

        RemoteTraffic Traffic() const { return {m_sent, m_received}; }

        void Close()
        {
            std::lock_guard lock(m_mutex);
            m_closing = true;
            m_wake.notify_all();
            m_told.notify_all();
            m_fetch.notify_all();
        }

    private:
        struct Command
        {
            enum class What
            {
                Add,
                Cancel,
                CancelAll,
                Stored
            };
            What what;
            uint64_t id;
            RemotePicture picture;
        };

        // One connection.
        struct PartOut
        {
            uint64_t id;
            std::string name;
            int index;
            RemotePixels rgb;
            wire::PartGrid grid;
            bool webp;
        };
        struct PartSent
        {
            uint64_t id;
            std::string name;
            int index;
            size_t bytes;
            bool surely; // false: the connection ended meanwhile, and it may have arrived or not
        };
        struct Received
        {
            wire::Frame frame;
            size_t weight;
        };
        struct Line
        {
            std::unique_ptr<RemotePipe> pipe;
            std::thread reader, writer;
            int64_t opened = 0, pinged = 0;
            std::atomic<int64_t> lastByte{0}, lastWrite{0}, written{0}, writtenAtByte{0}; // lastWrite: of a part
            std::atomic<bool> closed{false}; // written under m_mutex
            std::atomic<bool> anyByte{false};
            // under m_mutex:
            std::condition_variable room, work;
            std::deque<Received> in;
            size_t inWeight = 0;
            bool readerWaits = false, ended = false, writeFailed = false;
            std::string nonsense, problem;
            std::deque<std::string> frames; // whole ones without data; they go before the parts
            std::deque<PartOut> parts;
            std::vector<PartSent> sent;
        };

        enum class Stage
        {
            Waiting,     // its pixels are not here
            Fetching,
            Ready,
            Announced,   // `picture` was sent: its parts wait for the `state` reply
            Uploading,   // the worker has it, from here on
            Queued,
            Running,
            Downloading, // done there
            Delivered    // told to the owner, until Stored
        };
        struct Picture
        {
            RemotePicture want;
            Stage stage = Stage::Waiting;
            std::string name; // its id at the worker: a new one for a new attempt, so that nothing late is taken for that one's
            RemotePixels rgb;
            std::string sha;                      // of the pixels, from the first time on
            std::vector<bool> there, everWritten; // input parts: the worker may have it, for this attempt; written once at least
            int64_t bytesUp = 0, bytesDown = 0;
            int tilesDone = 0, tiles = 0;
            int restarts = 0, badParts = 0, badPictures = 0, badResults = 0, refused = 0, unknown = 0, renewals = 0;
            wire::Codec codec = wire::Codec::Raw; // that its result was asked for in
            RemoteResult result; // with its pixels from Downloading on
            std::vector<bool> have;
            int lacking = 0;
        };
        using Pictures = std::map<uint64_t, Picture>; // in the order they were added

        struct FetchJob
        {
            uint64_t id = 0;
            std::function<RemotePixels()> pixels;
            size_t bytes = 0;
        };
        struct Fetched
        {
            uint64_t id = 0;
            RemotePixels rgb;
            std::string sha, problem;
        };

        int64_t Now() { return m_clock.NowMs(); }

        // ---- events

        void Push(RemoteEvent event)
        {
            std::lock_guard lock(m_mutex);
            if (m_closing || m_over) return;
            uint64_t const id = event.picture;
            if (id != 0 && !m_live.count(id)) return;
            event.text = CleanText(event.text), event.code = CleanText(event.code), event.file = CleanText(event.file);
            bool const progress = event.kind == Kind::Uploading || event.kind == Kind::Running || event.kind == Kind::Downloading ||
                                  event.kind == Kind::Loading;
            if (progress)
            {
                auto const last = std::find_if(m_events.rbegin(), m_events.rend(), [&](RemoteEvent const& e) { return e.picture == id; });
                if (last != m_events.rend() && last->kind == event.kind)
                {
                    *last = std::move(event);
                    return;
                }
            }
            if (event.kind == Kind::Failed) m_live.erase(id);
            m_events.push_back(std::move(event));
            m_told.notify_all();
        }

        void Tell(Kind kind, uint64_t id, int64_t done = 0, int64_t total = 0, int64_t bytes = 0)
        {
            RemoteEvent e;
            e.kind = kind, e.picture = id, e.done = done, e.total = total, e.bytes = bytes;
            Push(std::move(e));
        }

        // ---- the threads that carry

        void Read(Line& line)
        {
            std::string nonsense, problem;
            try
            {
                wire::FrameReader reader(wire::kMaxGreetingSkip);
                std::vector<uint8_t> buffer(kReadAtOnce);
                size_t used = 0; // bytes of the frame under way
                while (!line.closed && nonsense.empty())
                {
                    size_t const n = std::min(line.pipe->Read(buffer), buffer.size());
                    if (n == 0) break;
                    m_received += n;
                    line.anyByte = true;
                    line.lastByte = Now();
                    line.writtenAtByte = line.written.load();
                    std::span<uint8_t const> in(buffer.data(), n);
                    for (;;)
                    {
                        size_t const before = in.size();
                        auto const status = reader.feed(in);
                        used += before - in.size();
                        if (status == wire::FrameReader::Status::More) break;
                        if (status == wire::FrameReader::Status::Error)
                        {
                            nonsense = reader.error();
                            break;
                        }
                        Received r{std::move(reader.frame()), 0};
                        r.weight = r.frame.data.size() + kHeaderWeight * (used - r.frame.data.size());
                        used = 0;
                        std::unique_lock lock(m_mutex);
                        line.readerWaits = true;
                        line.room.wait(lock, [&] { return line.closed || line.in.empty() || line.inWeight + r.weight <= kReceivedMost; });
                        line.readerWaits = false;
                        line.lastByte = Now(); // the wait was ours
                        if (line.closed) return;
                        line.inWeight += r.weight;
                        line.in.push_back(std::move(r));
                        m_wake.notify_all();
                    }
                }
            }
            catch (std::exception const& e)
            {
                problem = e.what(); // out of memory: worth another connection
            }
            std::lock_guard lock(m_mutex);
            line.ended = true;
            line.nonsense = std::move(nonsense), line.problem = std::move(problem);
            m_wake.notify_all();
        }

        bool Put(Line& line, std::span<uint8_t const> bytes, bool part)
        {
            while (!bytes.empty())
            {
                if (line.closed) return false;
                auto const now = bytes.first(std::min(bytes.size(), kWriteAtOnce));
                bool const good = line.pipe->Write(now);
                m_sent += now.size(); // also when it failed: any part may have gone
                if (!good) return false;
                line.written += static_cast<int64_t>(now.size());
                // Not for a small frame: pings vanish into the buffers of a dead connection for a long time.
                if (part) line.lastWrite = Now();
                bytes = bytes.subspan(now.size());
            }
            return true;
        }
        bool Put(Line& line, std::string const& bytes) { return Put(line, {reinterpret_cast<uint8_t const*>(bytes.data()), bytes.size()}, false); }

        void Write(Line& line)
        {
            try
            {
                for (;;)
                {
                    std::unique_lock lock(m_mutex);
                    line.work.wait(lock, [&] { return line.closed || !line.frames.empty() || !line.parts.empty(); });
                    if (line.closed) return;
                    if (!line.frames.empty())
                    {
                        std::string const frame = std::move(line.frames.front());
                        line.frames.pop_front();
                        lock.unlock();
                        if (!Put(line, frame)) break;
                        continue;
                    }
                    PartOut part = std::move(line.parts.front());
                    line.parts.pop_front();
                    lock.unlock();
                    wire::Codec codec = wire::Codec::Raw;
                    std::vector<uint8_t> const data = EncodePart(part.rgb.get(), part.grid.width, part.grid.rect(part.index), part.webp, codec);
                    part.rgb.reset();
                    Json h = Message("picture_part");
                    h.set("id", part.name), h.set("index", part.index), h.set("codec", wire::codec_name(codec));
                    h.set("sha256", wire::sha256_hex(data.data(), data.size()));
                    bool const good = Put(line, wire::frame_head(h, data.size())) && Put(line, data, true);
                    lock.lock();
                    line.sent.push_back({part.id, std::move(part.name), part.index, data.size(), good});
                    m_wake.notify_all();
                    if (!good) break;
                }
            }
            catch (std::exception const&)
            {
            }
            std::lock_guard lock(m_mutex);
            line.writeFailed = true;
            m_wake.notify_all();
        }

        void FetchLoop()
        {
            for (;;)
            {
                std::optional<FetchJob> job; // the owner's callback: copied, called and freed without the lock
                {
                    std::unique_lock lock(m_mutex);
                    m_fetch.wait(lock, [&] { return m_closing || m_fetchJob; });
                    if (m_closing) return;
                    job.swap(m_fetchJob);
                }
                Fetched f;
                f.id = job->id;
                try
                {
                    if (job->pixels) f.rgb = job->pixels();
                    if (f.rgb) f.sha = wire::sha256_hex(f.rgb.get(), job->bytes);
                }
                catch (std::exception const& e)
                {
                    f.problem = e.what();
                    f.rgb.reset();
                }
                catch (...)
                {
                    f.rgb.reset();
                }
                job.reset();
                std::lock_guard lock(m_mutex);
                m_fetched = std::move(f);
                m_wake.notify_all();
            }
        }

        // ---- the loop

        void Loop()
        {
            try
            {
                m_lostAt = m_progressAt = m_nextTry = m_tickAt = Now();
                while (!m_closing && !m_over) Step();
            }
            catch (std::exception const& e)
            {
                try
                {
                    m_ending.reset();
                    EndNow(RemoteEnd::Internal, {}, e.what());
                }
                catch (std::exception const&)
                {
                }
            }
            CloseLine();
            m_pictures.clear();
            std::lock_guard lock(m_mutex);
            m_over = true;
            m_told.notify_all();
        }

        void Step()
        {
            if (!m_line && Now() >= m_nextTry) Connect();
            std::vector<Command> commands;
            std::vector<PartSent> sent;
            std::optional<Fetched> fetched;
            std::optional<Received> received;
            bool over = false;
            std::string nonsense, problem;
            {
                std::unique_lock lock(m_mutex);
                m_wake.wait_for(lock, std::chrono::milliseconds(kWaitMs), [&] {
                    return m_closing || !m_commands.empty() || m_fetched || (m_line && (!m_line->in.empty() || !m_line->sent.empty() || m_line->ended));
                });
                if (m_closing) return;
                commands.swap(m_commands);
                fetched.swap(m_fetched);
                if (m_line)
                {
                    sent.swap(m_line->sent);
                    if (!m_line->in.empty())
                    {
                        received = std::move(m_line->in.front());
                        m_line->in.pop_front();
                        m_line->inWeight -= received->weight;
                        m_line->room.notify_all();
                    }
                    else if (m_line->ended)
                    {
                        over = true, nonsense = m_line->nonsense, problem = m_line->problem;
                    }
                }
            }
            for (Command& c : commands) Do(c);
            for (PartSent const& p : sent) OnSent(p);
            if (fetched) OnFetched(*fetched);
            if (received)
            {
                try
                {
                    Handle(received->frame);
                    if (!m_over) EndIfInARow();
                }
                catch (Nonsense const& e)
                {
                    OnNonsense(e.text);
                }
            }
            else if (over)
            {
                if (nonsense.empty()) LineEnded(problem);
                else OnNonsense(nonsense);
            }
            if (!m_over) Tick();
            if (!m_over) Pump();
        }

        void Do(Command& c)
        {
            if (c.what == Command::What::Add)
            {
                if (!m_ending) m_pictures[c.id].want = std::move(c.picture); // too late otherwise
                return;
            }
            if (c.what == Command::What::CancelAll)
            {
                for (auto& [id, p] : m_pictures) DropParts(p);
                m_pictures.clear();
                m_byName.clear();
                Send(Message("cancel"));
                EndIfFetched();
                return;
            }
            auto const it = m_pictures.find(c.id);
            if (it == m_pictures.end()) return;
            if (c.what == Command::What::Stored && it->second.stage == Stage::Delivered) SendAbout("ack", it->second);
            else DropThere(it->second);
            Erase(it);
            EndIfFetched();
        }

        void Tick()
        {
            int64_t const now = Now();
            // The PC slept: that time says nothing about the machine or the line. What came since it woke has set them anew.
            if (int64_t const away = now - std::exchange(m_tickAt, now); away > 3 * m_options.deadMs)
            {
                m_progressAt = std::min(m_progressAt + away, now);
                m_lostAt = std::min(m_lostAt + away, now);
                m_endBy = std::min(m_endBy + away, now + m_options.salvageMs);
            }
            if (m_ending && now > m_endBy)
            {
                Finish();
                return;
            }
            if (m_line)
            {
                Line& line = *m_line;
                bool waits = false, writeFailed = false, idle = false;
                {
                    std::lock_guard lock(m_mutex);
                    waits = line.readerWaits || !line.in.empty();
                    writeFailed = line.writeFailed;
                    idle = line.frames.empty();
                }
                if (writeFailed && !m_writeFailedAt) m_writeFailedAt = now;
                // Bytes that move, not frames: one part can take minutes, and the ping behind it waits as long.
                int64_t const last = std::max({line.opened, line.lastByte.load(), line.lastWrite.load()});
                int64_t const unseen = std::clamp<int64_t>(line.written - line.writtenAtByte, 0, kUnseenMost);
                if (!waits && now - last > m_options.deadMs + unseen / kUnseenPerMs) LineEnded("silent for too long");
                else if (!m_welcomed && now - line.opened > m_options.deadMs) LineEnded("the worker does not answer");
                // the reader sees the end too, after what the worker still had to say
                else if (m_writeFailedAt && now - *m_writeFailedAt > 2000) LineEnded("cannot send");
                else if (m_welcomed && idle && now - line.pinged >= m_options.pingMs)
                {
                    line.pinged = now;
                    Json j = Message("ping");
                    j.set("n", ++m_pings);
                    Send(j);
                }
                if (m_over) return;
            }
            if (!m_welcomed && now - m_lostAt > (m_connectedOnce ? m_options.reconnectMs : m_options.firstMs))
            {
                if (m_rejected) EndNow(RemoteEnd::KeyRejected, {}, *m_rejected);
                else EndNow(RemoteEnd::NoConnection, {}, m_problem);
                return;
            }
            // Bytes of a part under way are progress on a slow line, within a limit.
            int64_t const bytes = static_cast<int64_t>(m_sent + m_received);
            bool moving = false, owed = !m_loaded, delivered = false;
            for (auto const& [id, p] : m_pictures)
            {
                moving = moving || p.stage == Stage::Uploading || p.stage == Stage::Downloading;
                owed = owed || (p.stage >= Stage::Announced && p.stage <= Stage::Downloading);
                delivered = delivered || p.stage == Stage::Delivered;
            }
            if (!moving)
            {
                m_creditFrom = bytes;
            }
            else if (bytes - m_creditFrom >= kCredit)
            {
                m_creditFrom = bytes;
                if (++m_credits > m_creditsBest && m_credits <= kCreditsMost)
                {
                    m_creditsBest = m_credits;
                    m_progressAt = now;
                    m_endBy = std::max(m_endBy, now + m_options.salvageMs);
                }
            }
            // Results that wait here for the owner may be what the worker waits for: then it owes nothing.
            if (!m_connectedOnce || !owed || delivered) m_progressAt = now;
            else if (!m_ending && now - m_progressAt > m_options.noProgressMs) BeginEnd(RemoteEnd::NoProgress, {}, "nothing advances", true);
        }

        void Progress()
        {
            m_progressAt = Now();
            m_credits = m_creditsBest = 0;
            m_pause = kPauseFirstMs;
            if (m_ending) m_endBy = m_progressAt + m_options.salvageMs;
        }

        // ---- the connection

        void Connect()
        {
            std::unique_ptr<RemotePipe> pipe = m_link.Connect(VastStop(m_closing));
            if (m_closing) return;
            if (!pipe)
            {
                NotConnected();
                return;
            }
            m_line = std::make_unique<Line>();
            Line& line = *m_line;
            line.pipe = std::move(pipe);
            line.opened = line.pinged = Now();
            m_writeFailedAt.reset();
            Json hello = Message("hello");
            hello.set("protocol", wire::kProtocol), hello.set("app", m_options.app);
            line.frames.push_back(std::string(wire::kGreeting) + wire::frame_head(hello));
            line.reader = std::thread([this, &line] { Read(line); });
            line.writer = std::thread([this, &line] { Write(line); });
        }

        // Tells why there is still no connection, if that is news.
        void TellTrying()
        {
            if (m_over || m_problem.empty() || m_problem == m_toldProblem) return;
            m_toldProblem = m_problem;
            RemoteEvent e;
            e.kind = Kind::Trying, e.text = m_problem;
            Push(std::move(e));
        }

        // No connection, or one that ended before a byte: the link knows why.
        void NotConnected()
        {
            RemoteLink::Failure const why = m_link.LastFailure();
            if (std::string const text = m_link.LastProblem(); !text.empty()) m_problem = text;
            // Remembered until a connection works: the link may try another address next, which fails in another way.
            if (why == RemoteLink::Failure::Rejected) m_rejected = m_problem;
            if (why == RemoteLink::Failure::HostKey) EndNow(RemoteEnd::HostKey, {}, m_problem);
            else if (why == RemoteLink::Failure::NoProgram) EndNow(RemoteEnd::NoProgram, {}, m_problem);
            else TellTrying();
            m_nextTry = Now() + m_pause;
            m_pause = std::min(2 * m_pause, kPauseMostMs);
        }

        // Its problem, if it had one.
        std::string CloseLine()
        {
            if (!m_line) return {};
            {
                std::lock_guard lock(m_mutex);
                m_line->closed = true;
                m_line->room.notify_all();
                m_line->work.notify_all();
            }
            m_line->pipe->Close();
            if (m_line->reader.joinable()) m_line->reader.join();
            if (m_line->writer.joinable()) m_line->writer.join();
            for (PartSent const& p : std::exchange(m_line->sent, {})) OnSent(p); // which picture the worker had is of use
            std::string problem = m_line->pipe->Problem();
            m_line.reset();
            m_writeFailedAt.reset();
            m_credits = 0;
            m_creditFrom = static_cast<int64_t>(m_sent + m_received);
            return problem;
        }

        void LineEnded(std::string const& why)
        {
            bool const silent = !m_line->anyByte;
            std::string const problem = CloseLine();
            m_problem = why.empty() ? problem : problem.empty() ? why : why + ": " + problem;
            if (m_welcomed)
            {
                m_welcomed = false;
                m_lostAt = Now();
                m_toldProblem = m_problem;
                RemoteEvent e;
                e.kind = Kind::Lost, e.text = m_problem;
                Push(std::move(e));
            }
            else if (silent)
            {
                NotConnected();
                return;
            }
            else TellTrying();
            m_nextTry = Now() + m_pause;
            m_pause = std::min(2 * m_pause, kPauseMostMs);
        }

        void OnNonsense(std::string const& text)
        {
            LineEnded("the worker broke the protocol: " + text);
            if (++m_nonsense >= kNonsense && !m_over) EndNow(RemoteEnd::Protocol, {}, text);
        }

        void Send(Json const& header)
        {
            if (!m_line || !m_welcomed) return; // the next `welcome` puts everything right
            std::string frame = wire::frame_head(header);
            std::lock_guard lock(m_mutex);
            m_line->frames.push_back(std::move(frame));
            m_line->work.notify_all();
        }

        void SendAbout(char const* type, Picture const& p)
        {
            if (p.name.empty()) return;
            Json j = Message(type);
            j.set("id", p.name);
            Send(j);
        }

        void SendParts(uint64_t id, Picture const& p, std::vector<int> const& indices)
        {
            std::lock_guard lock(m_mutex);
            for (int const i : indices) m_line->parts.push_back({id, p.name, i, p.rgb, {p.want.width, p.want.height}, p.want.webpInput});
            m_line->work.notify_all();
        }

        void DropParts(Picture const& p)
        {
            if (!m_line) return;
            std::vector<RemotePixels> dropped; // perhaps the last of them, whose deleter is the owner's: freed without the lock
            std::lock_guard lock(m_mutex);
            dropped.reserve(m_line->parts.size()); // first, so that none can be left without its pixels
            for (PartOut& part : m_line->parts)
                if (part.name == p.name) dropped.push_back(std::move(part.rgb));
            std::erase_if(m_line->parts, [&](PartOut const& part) { return part.name == p.name; });
        }

        void Ask(Picture const& p, std::vector<int> const& indices)
        {
            Json list = Json::array();
            for (int const i : indices) list.add(i);
            Json j = Message("get");
            j.set("id", p.name), j.set("parts", std::move(list));
            Send(j);
        }

        // ---- the end

        // At once: nothing can be fetched any more.
        void EndNow(RemoteEnd end, std::string const& code, std::string const& text)
        {
            if (m_over) return;
            if (!m_ending) m_ending = Ending{end, code, text};
            Finish();
        }

        void Finish()
        {
            RemoteEvent e;
            e.kind = Kind::Ended, e.end = m_ending->end, e.code = m_ending->code, e.text = m_ending->text;
            Push(std::move(e));
            m_over = true;
        }

        // Computed, and being packed there: its result is about to come.
        static bool Finishing(Picture const& p) { return p.stage == Stage::Running && p.tiles > 0 && p.tilesDone >= p.tiles; }

        // The results that are done, or as good as done, are fetched first; those the owner has not stored stay on the machine
        // until it says so. `lookAgain`: by a new connection, whose `welcome` tells which those are.
        void BeginEnd(RemoteEnd end, std::string const& code, std::string const& text, bool lookAgain = false)
        {
            if (m_ending) return;
            m_ending = Ending{end, code, text};
            m_endBy = Now() + m_options.salvageMs;
            for (auto it = m_pictures.begin(); it != m_pictures.end();)
            {
                Stage const stage = it->second.stage;
                if (stage >= Stage::Downloading || Finishing(it->second) || (lookAgain && stage >= Stage::Uploading))
                {
                    ++it;
                    continue;
                }
                DropThere(it->second);
                it = Erase(it);
            }
            EndIfFetched();
            if (m_over || !lookAgain) return;
            if (m_line) LineEnded(text);
            m_nextTry = Now();
        }

        // One picture may be too large for the card, or odd. Several in a row: the machine is. Asked after a whole frame, because
        // a `welcome` may tell of many pictures.
        void EndIfInARow()
        {
            if (m_outOfMemory >= kOutOfMemory) BeginEnd(RemoteEnd::OutOfMemory, "out_of_memory", m_failure);
            else if (m_engineErrors >= kEngineErrors) BeginEnd(RemoteEnd::EngineFailing, "engine", m_failure);
        }

        void EndIfFetched()
        {
            bool const waiting = std::any_of(m_pictures.begin(), m_pictures.end(), [](auto const& p) { return p.second.stage != Stage::Delivered; });
            if (m_ending && !waiting && !m_over) Finish();
        }

        // ---- the pictures

        Pictures::iterator Erase(Pictures::iterator it)
        {
            m_byName.erase(it->second.name);
            return m_pictures.erase(it);
        }

        // The worker is to stop and forget it.
        void DropThere(Picture const& p)
        {
            DropParts(p);
            if (p.stage >= Stage::Announced) SendAbout("cancel", p);
        }

        void Fail(Pictures::iterator it, RemoteFailure failure, std::string const& code, std::string const& text)
        {
            RemoteEvent e;
            e.kind = Kind::Failed, e.picture = it->first, e.failure = failure, e.code = code, e.text = text;
            Push(std::move(e));
            DropThere(it->second);
            Erase(it);
            EndIfFetched();
        }

        // From the start, once its turn comes again. `renew`: as a new picture to the worker, which knows the old one.
        void Again(Picture& p, bool renew)
        {
            if (renew)
            {
                DropThere(p);
                m_byName.erase(p.name);
                p.name.clear();
                ++p.renewals;
            }
            p.stage = p.rgb ? Stage::Ready : Stage::Waiting;
            p.tilesDone = p.tiles = 0;
            p.result = {};
            p.have.clear();
        }

        // The worker does not have what it had. It does not do that; one that does would go on for ever.
        void Forgotten(Pictures::iterator it)
        {
            if (++it->second.unknown > kRetries) Fail(it, RemoteFailure::Refused, {}, "the worker forgets the picture again and again");
            else Again(it->second, false); // `picture` again asks which parts it lacks
        }

        void OnFetched(Fetched& f)
        {
            m_fetching = false;
            auto const it = m_pictures.find(f.id);
            if (it == m_pictures.end()) return;
            Picture& p = it->second;
            if (!f.rgb) Fail(it, RemoteFailure::NoPixels, {}, f.problem);
            else if (!p.sha.empty() && p.sha != f.sha) Fail(it, RemoteFailure::NoPixels, {}, "the picture has changed");
            else p.rgb = std::move(f.rgb), p.sha = std::move(f.sha), p.stage = Stage::Ready;
        }

        void OnSent(PartSent const& s)
        {
            auto const it = m_pictures.find(s.id);
            if (it == m_pictures.end() || it->second.name != s.name) return;
            Picture& p = it->second;
            size_t const i = static_cast<size_t>(s.index);
            if (s.surely)
            {
                p.bytesUp += static_cast<int64_t>(s.bytes);
                if (!p.everWritten[i]) Progress();
                p.everWritten[i] = true;
            }
            if (p.stage != Stage::Uploading) return;
            p.there[i] = true;
            TellUploading(it->first, p);
        }

        void TellUploading(uint64_t id, Picture const& p)
        {
            Tell(Kind::Uploading, id, std::count(p.there.begin(), p.there.end(), true), static_cast<int64_t>(p.there.size()), p.bytesUp);
        }

        // Gives the worker and the fetcher their next picture.
        void Pump()
        {
            if (!m_welcomed || m_ending) return;
            int there = 0, taken = 0, holding = 0;
            uint64_t bytes = 0;
            for (auto const& [id, p] : m_pictures)
            {
                there += p.stage >= Stage::Announced;
                holding += p.rgb || p.stage == Stage::Fetching;
                if (p.stage == Stage::Waiting) continue;
                ++taken;
                bytes += ResultBytes(p.want);
            }
            for (auto& [id, p] : m_pictures)
            {
                if (p.stage != Stage::Ready) continue;
                if (there >= std::min(m_picturesMost, m_capacity)) break;
                Announce(id, p);
                ++there;
            }
            if (m_fetching || holding >= kPixelsMost || taken >= std::min(std::max(1, m_options.inFlight), m_picturesMost)) return;
            auto const next = std::find_if(m_pictures.begin(), m_pictures.end(), [](auto const& p) { return p.second.stage == Stage::Waiting; });
            if (next == m_pictures.end()) return;
            RemotePicture const& want = next->second.want;
            if (want.width < 1 || want.height < 1 || (want.scale != 1 && want.scale != 2 && want.scale != 4) || !wire::valid_low_bits(want.lowBits) ||
                (want.jpegQuality != 0 && (!wire::valid_quality(want.jpegQuality) || want.lowBits != 0)))
            {
                Fail(next, RemoteFailure::BadRequest, {}, "the size, the scale, the low bits or the quality");
                return;
            }
            int64_t const pixels = int64_t{want.width} * want.height;
            if (want.width > kSideMost || want.height > kSideMost || pixels > m_pixelsIn ||
                pixels * want.scale * want.scale > std::min(m_pixelsOut, kResultPixelsMost))
            {
                Fail(next, RemoteFailure::TooLarge, {}, "larger than the worker takes");
                return;
            }
            if (taken > 0 && bytes + ResultBytes(want) > m_options.resultBytes) return;
            next->second.stage = Stage::Fetching;
            m_fetching = true;
            std::optional<FetchJob> job = FetchJob{next->first, want.pixels, size_t{3} * static_cast<size_t>(pixels)};
            std::lock_guard lock(m_mutex);
            m_fetchJob.swap(job);
            m_fetch.notify_all();
        }

        void Announce(uint64_t id, Picture& p)
        {
            if (p.name.empty())
            {
                p.name = m_prefix + "-" + std::to_string(id) + "-" + std::to_string(p.renewals);
                m_byName[p.name] = id;
            }
            size_t const parts = static_cast<size_t>(wire::PartGrid{p.want.width, p.want.height}.count());
            p.there.assign(parts, false);
            p.everWritten.resize(parts, false);
            p.stage = Stage::Announced;
            RemotePicture const& w = p.want;
            Json j = Message("picture");
            j.set("id", p.name), j.set("width", w.width), j.set("height", w.height), j.set("sha256", p.sha);
            j.set("scale", w.scale), j.set("creativity", w.creativity), j.set("timestep", w.timestep), j.set("overlap", w.overlap);
            j.set("attention", w.attention), j.set("exact_input", w.exactInput), j.set("seed", w.seed), j.set("tiling", w.tiling);
            j.set("tile_pipeline", w.tilePipeline), j.set("low_bits", w.lowBits);
            p.codec = w.jpegQuality != 0 && m_knowsJpeg ? wire::Codec::Jpeg : w.webpResult ? wire::Codec::Webp : wire::Codec::Raw;
            j.set("codec", wire::codec_name(p.codec));
            if (p.codec == wire::Codec::Jpeg) j.set("quality", w.jpegQuality);
            Send(j);
        }

        // ---- what the worker says

        void Handle(wire::Frame& f)
        {
            Json const& h = f.header;
            if (!m_welcomed)
            {
                if (f.type == "welcome") return OnWelcome(h);
                if (f.type != "error") throw Nonsense{"the first frame is not 'welcome'"};
                if (TextOf(h, "code") == "version") return EndNow(RemoteEnd::Version, "version", TextOf(h, "message"));
                throw Nonsense{TextOf(h, "code") + ": " + TextOf(h, "message")};
            }
            if (f.type == "welcome") throw Nonsense{"a second 'welcome'"};
            if (f.type == "loading") return OnLoading(h);
            if (f.type == "loaded") return OnLoaded(h);
            if (f.type == "error") return OnError(h);
            bool const part = f.type == "result_part";
            if (!part && f.type != "state" && f.type != "result") return; // `pong`, and what a later version may add
            auto const known = m_byName.find(TextOf(h, "id"));
            if (known == m_byName.end()) return; // cancelled meanwhile
            auto const it = m_pictures.find(known->second);
            if (part) OnResultPart(it, f);
            else if (f.type == "state") OnState(it, h, it->second.stage == Stage::Announced);
            else OnDone(it, h, false);
        }

        void OnWelcome(Json const& h)
        {
            Fields in(h);
            int64_t const protocol = in.integer("protocol");
            if (in.ok() && protocol != wire::kProtocol) return EndNow(RemoteEnd::Version, {}, "protocol " + std::to_string(protocol));
            RemoteEvent e;
            e.kind = Kind::Connected;
            RemoteMachine& m = e.machine;
            m.worker = CleanText(in.str("worker")), m.api = in.integer("api");
            std::string const boot = in.str("boot");
            static Json const nothing;
            Json const *limits = h.find("limits"), *pictures = h.find("pictures"), *gpu = h.find("gpu");
            Fields most(limits ? *limits : nothing);
            int64_t const count = most.integer("pictures");
            m.pixelsIn = most.integer("pixels_in"), m.pixelsOut = most.integer("pixels_out");
            if (!in.ok() || !most.ok() || boot.empty() || boot.size() > 200 || count < 1 || m.pixelsIn < 1 || m.pixelsOut < 1)
                throw Nonsense{"'welcome' lacks a field: " + in.bad() + most.bad()};
            if (gpu && gpu->is_object())
            {
                Fields g(*gpu);
                m.gpuName = CleanText(g.str("name")), m.gpuCompute = CleanText(g.str("compute")), m.gpuDriver = CleanText(g.str("driver"));
                m.gpuMemory = static_cast<uint64_t>(std::max<int64_t>(0, g.integer("memory")));
            }
            std::string const watchdog = TextOf(h, "watchdog");
            m.watchdog = watchdog == "ok"        ? RemoteMachine::Watchdog::Ok
                         : watchdog == "no_key"  ? RemoteMachine::Watchdog::NoKey
                         : watchdog == "failing" ? RemoteMachine::Watchdog::Failing
                                                 : RemoteMachine::Watchdog::Unknown;
            std::map<std::string, Json const*> held;
            if (!pictures || !pictures->as_array()) throw Nonsense{"'welcome' has no list of pictures"};
            for (Json const& p : *pictures->as_array())
            {
                std::string const id = TextOf(p, "id");
                if (id.empty() || id.size() > 64 || !held.emplace(id, &p).second) throw Nonsense{"a picture's id in 'welcome'"};
            }

            m_welcomed = true;
            m_rejected.reset();
            m_picturesMost = static_cast<int>(std::min<int64_t>(count, 1000));
            m_pixelsIn = m.pixelsIn, m_pixelsOut = m.pixelsOut;
            m_knowsJpeg = false; // the workers up to 0.6.0 do not say what they know
            if (Json const* const codecs = h.find("codecs"); codecs && codecs->as_array())
                for (Json const& c : *codecs->as_array())
                    if (std::string const* const name = c.as_string(); name && *name == wire::codec_name(wire::Codec::Jpeg)) m_knowsJpeg = true;
            if (!m_connectedOnce) m_progressAt = Now();
            m_connectedOnce = true;
            Push(std::move(e));
            bool const restarted = !m_boot.empty() && boot != m_boot;
            m_boot = boot;
            if (restarted) OnRestart();
            if (m_over) return;

            for (auto const& [id, state] : held) // before `load`: they would count against the limits
                if (!m_byName.count(id))
                {
                    Json j = Message("cancel");
                    j.set("id", id);
                    Send(j);
                }
            // Loaded for us before, but no more: what comes of the new load is news. Again and again it is like a restart.
            bool const unloaded = m_loaded && !IsOurs(h.find("loaded"));
            if (unloaded) m_loaded = false, m_loading.clear();
            if (!m_ending) SendLoad(); // also when it is loaded: the answer tells

            std::vector<uint64_t> mine;
            for (auto const& [id, p] : m_pictures)
                if (p.stage >= Stage::Announced && p.stage != Stage::Delivered) mine.push_back(id);
            auto const isDone = [&](std::string const& name) {
                auto const there = held.find(name);
                return there != held.end() && TextOf(*there->second, "state") == "done";
            };
            // First the results that can be fetched: a failure may be the end of the run, which keeps only these. The failures
            // in a row are counted below, in the order the pictures were computed.
            std::set<uint64_t> fresh; // done while there was no connection
            for (uint64_t const id : mine)
                if (m_pictures.at(id).stage < Stage::Downloading) fresh.insert(id);
            int const outOfMemory = m_outOfMemory, engineErrors = m_engineErrors;
            for (uint64_t const id : mine)
                if (auto const it = m_pictures.find(id); it != m_pictures.end() && isDone(it->second.name)) OnState(it, *held.at(it->second.name), true);
            m_outOfMemory = outOfMemory, m_engineErrors = engineErrors;
            for (uint64_t const id : mine)
            {
                if (m_over) return;
                auto const it = m_pictures.find(id);
                if (it == m_pictures.end()) continue; // gone with one before
                Picture& p = it->second;
                auto const there = held.find(p.name);
                if (isDone(p.name))
                {
                    if (fresh.count(id)) m_outOfMemory = m_engineErrors = 0; // the row ends here
                }
                else if (m_ending && (there == held.end() || TextOf(*there->second, "state") == "receiving")) DropThere(p), Erase(it);
                else if (there != held.end()) OnState(it, *there->second, true);
                else if (p.stage >= Stage::Uploading) Forgotten(it);
                else Again(p, false); // `picture` has not arrived
            }
            if (m_over) return;
            if (m_ending) // also what a restart has lost
            {
                for (auto it = m_pictures.begin(); it != m_pictures.end();)
                {
                    bool const keep = it->second.stage >= Stage::Downloading || Finishing(it->second);
                    if (!keep) DropThere(it->second);
                    it = keep ? std::next(it) : Erase(it);
                }
                return EndIfFetched();
            }
            if (unloaded && ++m_blankRestarts >= kBlankRestarts) BeginEnd(RemoteEnd::Restarts, {}, "the worker lost the model again");
        }

        bool IsOurs(Json const* loaded) const
        {
            return loaded && TextOf(*loaded, "model") == m_load.model && TextOf(*loaded, "vae") == m_load.vae &&
                   TextOf(*loaded, "vae_precision") == m_load.vaePrecision && TextOf(*loaded, "int8_path") == m_load.int8Path;
        }

        // The worker is another process now, which has nothing. What it was doing when it ended may be why.
        void OnRestart()
        {
            auto suspect = m_pictures.end();
            auto const first = [&](auto const& could) {
                if (suspect == m_pictures.end()) suspect = std::find_if(m_pictures.begin(), m_pictures.end(), [&](auto const& p) { return could(p.second); });
            };
            if (m_loaded)
            {
                first([](Picture const& p) { return p.stage == Stage::Running; });
                first([](Picture const& p) { return p.stage == Stage::Queued; });
                first([](Picture const& p) { return p.stage == Stage::Uploading && std::find(p.there.begin(), p.there.end(), false) == p.there.end(); });
            }
            m_loaded = false;
            m_loading.clear();
            for (auto& [id, p] : m_pictures)
                if (p.stage >= Stage::Announced && p.stage != Stage::Delivered) Again(p, false);
            if (suspect == m_pictures.end())
            {
                if (++m_blankRestarts >= kBlankRestarts) EndNow(RemoteEnd::Restarts, {}, "the worker ended again");
            }
            else if (++suspect->second.restarts >= kPictureRestarts)
            {
                Fail(suspect, RemoteFailure::WorkerRestarted, {}, "the worker ended twice while it had this picture");
            }
        }

        void SendLoad()
        {
            Json j = Message("load");
            j.set("model", m_load.model), j.set("vae", m_load.vae), j.set("vae_precision", m_load.vaePrecision), j.set("int8_path", m_load.int8Path);
            Send(j);
        }

        void OnLoading(Json const& h)
        {
            Fields in(h);
            RemoteEvent e;
            e.kind = Kind::Loading;
            e.stage = in.str("stage"), e.file = in.str("file"), e.done = in.integer("done"), e.total = in.integer("total");
            bool const known = e.stage == "download" || e.stage == "verify" || e.stage == "load";
            if (!in.ok() || !known || e.done < 0 || e.total < 0 || e.file.size() > 1000) throw Nonsense{"a bad 'loading'"};
            if (m_loaded || m_ending) return;
            auto const seen = m_loading.find({e.stage, e.file});
            if (seen != m_loading.end())
            {
                Load& l = seen->second;
                if ((e.done < l.done || e.total != l.total) && l.again < kLoadAgain) l = {std::min(e.done, e.total), e.total, l.again + 1};
                // More than all is possible: a server that sends too much. It is no progress, and the worker ends it.
                if (e.total == l.total && e.done <= l.total && (e.done == l.total ? e.done > l.done : e.done - l.done > l.total / kLoadSteps))
                {
                    l.done = e.done;
                    Progress();
                }
            }
            else if (m_loading.size() < kLoadKeysMost)
            {
                m_loading[{e.stage, e.file}] = {std::min(e.done, e.total), e.total, 0};
                Progress();
            }
            e.done = std::min(e.done, e.total);
            Push(std::move(e));
        }

        void OnLoaded(Json const& h)
        {
            Fields in(h);
            bool const same = in.str("model") == m_load.model && in.str("vae") == m_load.vae && in.str("vae_precision") == m_load.vaePrecision &&
                              in.str("int8_path") == m_load.int8Path;
            if (!in.ok() || !same) throw Nonsense{"'loaded' with other settings"};
            RemoteEvent e;
            e.kind = Kind::Loaded, e.binding = ReadBinding(h.find("binding"), nullptr);
            if (m_loaded) return; // every connection is told again
            m_loaded = true;
            m_loading.clear();
            Progress();
            Push(std::move(e));
        }

        // `reply`: the answer to `picture`, or of `welcome`. Only then are parts sent and results asked for.
        void OnState(Pictures::iterator it, Json const& h, bool reply)
        {
            Picture& p = it->second;
            Fields in(h);
            std::string const state = in.str("state");
            int64_t const done = in.integer("tiles_done"), tiles = in.integer("tiles");
            if (!in.ok() || done < 0 || tiles < done || tiles > 100000000) throw Nonsense{"a bad 'state'"};
            if (state == "done") return OnDone(it, h, reply);
            if (state == "failed")
            {
                std::string const code = in.str("code"), message = in.str("message");
                if (!in.ok()) throw Nonsense{"a bad 'state'"};
                return OnPictureError(it, code, message, h);
            }
            if (state == "receiving")
            {
                if (!reply) return;
                std::vector<int64_t> const missing = in.integers("missing");
                size_t const count = p.there.size();
                std::vector<int> indices;
                p.there.assign(count, true);
                for (int64_t const i : missing)
                {
                    if (i < 0 || i >= static_cast<int64_t>(count) || !p.there[static_cast<size_t>(i)]) throw Nonsense{"the missing parts"};
                    p.there[static_cast<size_t>(i)] = false;
                    indices.push_back(static_cast<int>(i));
                }
                if (!in.ok() || indices.empty()) throw Nonsense{"the missing parts"};
                if (!p.rgb) return Forgotten(it); // it said before that it had them all
                p.stage = Stage::Uploading;
                SendParts(it->first, p, indices);
                TellUploading(it->first, p);
                return;
            }
            bool const running = state == "running";
            if (!running && state != "queued") throw Nonsense{"unknown state '" + state + "'"};
            Stage const stage = running ? Stage::Running : Stage::Queued;
            if (p.stage > stage) return;
            bool const news = p.stage < stage;
            p.stage = stage;
            p.rgb.reset(); // it has them all
            DropParts(p);
            if (!news && done <= p.tilesDone) return;
            p.tilesDone = static_cast<int>(std::max<int64_t>(p.tilesDone, done)), p.tiles = static_cast<int>(tiles);
            if (!m_ending) Progress();
            if (running) Tell(Kind::Running, it->first, p.tilesDone, tiles);
            else Tell(Kind::Queued, it->first);
        }

        // `result`, or the state `done`, which has the same fields. The parts come by themselves only to the connection that
        // was there when it was done: `ask` for them otherwise.
        void OnDone(Pictures::iterator it, Json const& h, bool ask)
        {
            Picture& p = it->second;
            if (p.stage == Stage::Delivered) return;
            RemoteResult& r = p.result;
            if (!r.pixels)
            {
                wire::PartGrid const grid = ResultGrid(p.want);
                Fields in(h);
                bool const right = in.integer("width") == grid.width && in.integer("height") == grid.height && in.integer("parts") == grid.count() &&
                                   in.integer("low_bits") == p.want.lowBits;
                double const seconds = in.number("seconds");
                if (!in.ok() || !right || !(seconds >= 0)) throw Nonsense{"a result that is not of this picture"};
                RemoteBinding binding = ReadBinding(h.find("binding"), &p.want.timestep);
                r.pixels.reset(new (std::nothrow) uint16_t[size_t{3} * static_cast<size_t>(grid.width) * static_cast<size_t>(grid.height)]);
                if (!r.pixels) return Fail(it, RemoteFailure::HostMemory, {}, "no memory for the result");
                r.width = grid.width, r.height = grid.height, r.lowBits = p.want.lowBits, r.seconds = seconds, r.binding = std::move(binding);
                p.lacking = grid.count();
                p.have.assign(static_cast<size_t>(p.lacking), false);
                p.bytesDown = 0;
                p.stage = Stage::Downloading;
                m_outOfMemory = m_engineErrors = 0;
                p.rgb.reset();
                DropParts(p);
                Progress();
                Tell(Kind::Downloading, it->first, 0, p.lacking);
            }
            if (!ask) return;
            std::vector<int> lacking;
            for (size_t i = 0; i < p.have.size(); ++i)
                if (!p.have[i]) lacking.push_back(static_cast<int>(i));
            Ask(p, lacking);
        }

        void OnResultPart(Pictures::iterator it, wire::Frame& f)
        {
            Picture& p = it->second;
            if (p.stage == Stage::Delivered) return;
            Fields in(f.header);
            int64_t const index = in.integer("index"), hiBytes = in.integer("hi_bytes");
            std::string const codec = in.str("codec"), sha = in.str("sha256");
            if (!in.ok() || p.stage != Stage::Downloading || index < 0 || index >= static_cast<int64_t>(p.have.size()))
                throw Nonsense{"a result part that was not to come"};
            size_t const i = static_cast<size_t>(index);
            if (p.have[i]) return;
            p.bytesDown += static_cast<int64_t>(f.data.size());
            wire::Codec const wanted = p.codec;
            RemoteResult& r = p.result;
            bool const good = codec == wire::codec_name(wanted) && hiBytes >= 0 && wire::sha256_hex(f.data.data(), f.data.size()) == sha &&
                              DecodePart(f.data, static_cast<size_t>(hiBytes), wanted, r.lowBits, ResultGrid(p.want).rect(static_cast<int>(index)),
                                         r.pixels.get(), r.width);
            if (!good)
            {
                if (++p.badResults > kRetries) return Fail(it, RemoteFailure::Damaged, {}, "a part of the result arrives damaged");
                return Ask(p, {static_cast<int>(index)});
            }
            p.have[i] = true;
            --p.lacking;
            Progress();
            int64_t const count = static_cast<int64_t>(p.have.size());
            if (p.lacking > 0) return Tell(Kind::Downloading, it->first, count - p.lacking, count, p.bytesDown);
            RemoteEvent e;
            e.kind = Kind::Done, e.picture = it->first, e.bytes = p.bytesDown, e.result = std::move(r);
            p.stage = Stage::Delivered;
            m_blankRestarts = 0;
            Push(std::move(e));
            EndIfFetched();
        }

        void OnError(Json const& h)
        {
            Fields in(h);
            std::string const code = in.str("code"), message = in.str("message");
            if (!in.ok()) throw Nonsense{"a bad 'error'"};
            if (h.find("id"))
            {
                auto const known = m_byName.find(TextOf(h, "id"));
                if (known != m_byName.end()) OnPictureError(m_pictures.find(known->second), code, message, h);
                return;
            }
            if (code == "unknown_type") return;
            if (code == "protocol" || code == "version") throw Nonsense{code + ": " + message};
            // the rest is about the model
            RemoteEnd const end = code == "device_lost"  ? RemoteEnd::DeviceLost
                                  : code == "download"   ? RemoteEnd::Download
                                  : code == "limit"      ? RemoteEnd::Refused
                                                         : RemoteEnd::LoadFailed;
            BeginEnd(end, code, message);
        }

        // An `error` about a picture, or its state `failed`.
        void OnPictureError(Pictures::iterator it, std::string const& code, std::string const& message, Json const& h)
        {
            Picture& p = it->second;
            if (p.stage == Stage::Delivered) return;
            if (m_ending && (code == "device_lost" || code == "bad_part" || code == "bad_picture" || code == "limit" || code == "id_in_use" ||
                             code == "unknown_id" || code == "not_loaded"))
            {
                DropThere(p); // nothing of it can be had any more, and nothing is begun again
                Erase(it);
                return EndIfFetched();
            }
            if (code == "bad_part")
            {
                Fields in(h);
                int64_t const index = in.integer("index");
                if (!in.ok() || index < 0 || index >= static_cast<int64_t>(p.there.size())) throw Nonsense{"a bad 'bad_part'"};
                if (p.stage != Stage::Uploading) return;
                if (++p.badParts > kRetries) return Fail(it, RemoteFailure::Damaged, code, message);
                p.there[static_cast<size_t>(index)] = false;
                return SendParts(it->first, p, {static_cast<int>(index)});
            }
            if (code == "bad_picture")
            {
                if (p.stage != Stage::Uploading) return;
                if (++p.badPictures > kRetries) return Fail(it, RemoteFailure::Damaged, code, message);
                p.stage = Stage::Announced; // its state follows, with every part missing
                return;
            }
            if (code == "limit")
            {
                int held = 0;
                for (auto const& [id, other] : m_pictures) held += id != it->first && other.stage >= Stage::Uploading;
                // Nothing of ours can make room. Once is no proof: what filled the machine can have been stored and let go while
                // this answer was on its way.
                if (held == 0 && ++p.refused > kRetries) return BeginEnd(RemoteEnd::Refused, code, message);
                if (held > 0) m_capacity = std::min(m_capacity, held);
                return Again(p, true);
            }
            if (code == "id_in_use" || code == "unknown_id" || code == "not_loaded")
            {
                if (++p.unknown <= kRetries)
                {
                    Again(p, true);
                    if (code == "not_loaded") SendLoad(); // the error of a load went with a connection that was lost
                    return;
                }
                if (code == "not_loaded") return BeginEnd(RemoteEnd::LoadFailed, code, message);
            }
            if (code == "device_lost") return BeginEnd(RemoteEnd::DeviceLost, code, message);
            RemoteFailure const failure = code == "out_of_memory" ? RemoteFailure::OutOfMemory
                                          : code == "engine"      ? RemoteFailure::Engine
                                          : code == "invalid"     ? RemoteFailure::BadRequest
                                          : code == "too_large"   ? RemoteFailure::TooLarge
                                                                  : RemoteFailure::Refused;
            Fail(it, failure, code, message);
            if (failure != RemoteFailure::OutOfMemory && failure != RemoteFailure::Engine) return;
            ++(failure == RemoteFailure::Engine ? m_engineErrors : m_outOfMemory);
            m_failure = message;
        }

        RemoteLink& m_link;
        RemoteLoad const m_load;
        RemoteOptions const m_options;
        VastSystemClock m_systemClock;
        VastClock& m_clock;
        std::string const m_prefix; // of every id at the worker: another run's pictures are leftovers

        std::atomic<bool> m_closing{false}, m_over{false};
        std::atomic<uint64_t> m_sent{0}, m_received{0};

        std::mutex m_mutex;
        std::condition_variable m_wake, m_told, m_fetch; // the loop, Next, the fetcher
        std::vector<Command> m_commands;
        std::deque<RemoteEvent> m_events;
        std::set<uint64_t> m_live; // pictures the owner still hears of
        uint64_t m_lastId = 0;
        std::optional<FetchJob> m_fetchJob;
        std::optional<Fetched> m_fetched;

        // The rest belongs to Loop.
        std::unique_ptr<Line> m_line;
        bool m_welcomed = false; // the line works
        bool m_connectedOnce = false;
        std::string m_problem;                 // of the latest connection
        std::string m_toldProblem;             // the last one that the owner was told
        std::optional<std::string> m_rejected; // the text, when our key was refused since a connection last worked
        int64_t m_lostAt = 0, m_nextTry = 0, m_pause = kPauseFirstMs;
        std::optional<int64_t> m_writeFailedAt;
        int64_t m_pings = 0;
        int m_nonsense = 0;

        std::string m_boot;
        int m_picturesMost = 1;
        int64_t m_pixelsIn = 0, m_pixelsOut = 0;
        bool m_knowsJpeg = false; // results as JPEG, by its `welcome`
        int m_capacity = 1000; // lower once the worker has refused a picture

        bool m_loaded = false;
        struct Load
        {
            int64_t done = 0, total = 0; // up to where it counted
            int again = 0;               // so often it began again
        };
        std::map<std::pair<std::string, std::string>, Load> m_loading; // each stage and file

        Pictures m_pictures;
        std::map<std::string, uint64_t> m_byName;
        bool m_fetching = false;
        int m_outOfMemory = 0, m_engineErrors = 0; // pictures in a row,
        std::string m_failure;                     // and the text of the last one
        int m_blankRestarts = 0;

        int64_t m_progressAt = 0, m_creditFrom = 0, m_tickAt = 0;
        int m_credits = 0, m_creditsBest = 0; // on this connection; on any since the last real step

        struct Ending
        {
            RemoteEnd end;
            std::string code, text;
        };
        std::optional<Ending> m_ending;
        int64_t m_endBy = 0;

        std::thread m_thread, m_fetcher;
    };

    RemoteSession::RemoteSession(RemoteLink& link, RemoteLoad load, RemoteOptions options, VastClock* clock)
        : m_impl(std::make_unique<Impl>(link, std::move(load), std::move(options), clock))
    {
    }
    RemoteSession::~RemoteSession() = default;
    uint64_t RemoteSession::Add(RemotePicture picture) { return m_impl->Add(std::move(picture)); }
    void RemoteSession::Cancel(uint64_t picture) { m_impl->Cancel(picture); }
    void RemoteSession::CancelAll() { m_impl->CancelAll(); }
    void RemoteSession::Stored(uint64_t picture) { m_impl->Stored(picture); }
    bool RemoteSession::Next(RemoteEvent& event, int64_t waitMs) { return m_impl->Next(event, waitMs); }
    RemoteTraffic RemoteSession::Traffic() const { return m_impl->Traffic(); }
    void RemoteSession::Close() { m_impl->Close(); }
}
