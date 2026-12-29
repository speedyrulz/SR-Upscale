#include "ModuleVideo.h"

#if SRUP_HAVE_VIDEO_MODULE

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>

#include "video/F0Processor.h"
#include "video/FFmpegRuntime.h"
#include "video/Job.h"
#include "video/Modes.h"
#include "video/Reader.h"
#include "video/Resample.h"
#include "video/Writer.h"

namespace srup_app
{
    namespace sv = srup_video;

    namespace
    {
        std::atomic<bool> g_tilePipeline{true}; // SetVideoTilePipeline

        ReadResult ResultOf(sv::Code c)
        {
            switch (c)
            {
            case sv::Code::Ok: return ReadResult::Ok;
            case sv::Code::EndOfStream: return ReadResult::EndOfStream;
            case sv::Code::NotYet: return ReadResult::NotYet;
            default: return ReadResult::Error;
            }
        }

        // A Bgra32 frame (A = 255) as the viewer's picture, turned upright for a source shown turned.
        std::shared_ptr<HostImage const> ImageOf(sv::Frame const& f, int32_t rotation)
        {
            if (f.Empty() || f.format != sv::PixelFormat::Bgra32 || f.width <= 0 || f.height <= 0) return nullptr;
            auto image = std::make_shared<HostImage>();
            bool const quarter = QuarterTurn(rotation);
            if (!image->Allocate(uint32_t(quarter ? f.height : f.width), uint32_t(quarter ? f.width : f.height))) return nullptr;
            TurnPixels(f.data[0], f.width, f.height, size_t(f.stride[0]), 4, rotation, image->Row(0), image->stride);
            return image;
        }

        // The app works with a turned source as shown: its sizes, those of its output, its frames and stills.
        void Upright(int32_t rotation, int32_t& width, int32_t& height)
        {
            if (QuarterTurn(rotation)) std::swap(width, height);
        }

        sv::OutputMode ModeOf(VideoMode m)
        {
            switch (m)
            {
            case VideoMode::Hd: return sv::OutputMode::Hd;
            case VideoMode::X2: return sv::OutputMode::X2;
            case VideoMode::X4: return sv::OutputMode::X4;
            default: return sv::OutputMode::FullHd;
            }
        }

        VideoMode ModeOf(sv::OutputMode m)
        {
            switch (m)
            {
            case sv::OutputMode::Hd: return VideoMode::Hd;
            case sv::OutputMode::X2: return VideoMode::X2;
            case sv::OutputMode::X4: return VideoMode::X4;
            default: return VideoMode::FullHd;
            }
        }

        // A test aid: SRUP_NO_H265_SWITCH set refuses a size the chosen H.264 encoder cannot hold instead of
        // switching to H.265 (the module's SizePolicy, as the CLI's --no-h265-switch), so the refusal can be seen.
        bool NoH265Switch()
        {
            static bool const off = [] {
                char* v = nullptr;
                size_t n = 0;
                bool const set = _dupenv_s(&v, &n, "SRUP_NO_H265_SWITCH") == 0 && v;
                std::free(v);
                return set;
            }();
            return off;
        }

        sv::EncodeSettings EncodeOf(ResolvedVideo const& r)
        {
            sv::EncodeSettings e;
            e.codec = r.codec == VideoCodec::H265 ? sv::Codec::H265 : sv::Codec::H264;
            e.bitDepth = r.bitDepth;
            e.encoder = r.encoder == VideoEncoder::Windows ? sv::Encoder::Windows : r.encoder == VideoEncoder::Nvidia ? sv::Encoder::Nvidia : sv::Encoder::Auto;
            e.container = r.container == VideoContainer::Mkv ? sv::Container::Mkv : sv::Container::Mp4;
            switch (r.quality)
            {
            case VideoQuality::Small: e.quality = sv::Quality::Compact; break;
            case VideoQuality::Balanced: e.quality = sv::Quality::Standard; break;
            case VideoQuality::Highest: e.quality = sv::Quality::Maximum; break;
            default: e.quality = sv::Quality::High; break;
            }
            return e;
        }

        VideoQuality QualityOf(sv::Quality q)
        {
            switch (q)
            {
            case sv::Quality::Compact: return VideoQuality::Small;
            case sv::Quality::Standard: return VideoQuality::Balanced;
            case sv::Quality::Maximum: return VideoQuality::Highest;
            default: return VideoQuality::High;
            }
        }

        // Where a job's output starts on the source's time line: the writer rounds the file's start to the video's time unit
        // (Writer.cpp, originVideo_), which can be a whole frame.
        int64_t OriginOf(sv::SourceInfo const& s)
        {
            if (!s.timeBase.Valid()) return s.startMicroseconds;
            double const unit = 1e6 * s.timeBase.num / s.timeBase.den;
            return std::llround(double(std::llround(double(s.startMicroseconds) / unit)) * unit);
        }

        VideoFacts FactsOf(sv::SourceInfo const& s)
        {
            VideoFacts f;
            f.path = s.path;
            f.width = s.width;
            f.height = s.height;
            f.rotation = s.rotation;
            Upright(s.rotation, f.width, f.height);
            f.displayAspect = s.displayAspect.Valid() ? s.displayAspect.Value() : 0.0;
            if (QuarterTurn(s.rotation) && f.displayAspect > 0) f.displayAspect = 1.0 / f.displayAspect;
            f.frameRate = s.frameRate.Value();
            f.variableFrameRate = s.variableFrameRate;
            f.durationSeconds = s.durationSeconds;
            f.frameCount = s.frameCountEstimate;
            f.startMicroseconds = OriginOf(s);
            for (sv::StreamSummary const& st : s.streams)
            {
                if (st.kind == sv::StreamKind::Audio)
                {
                    f.hasAudio = true;
                    if (!st.copiesToMp4) f.streams.mp4CannotHoldAudio = true;
                }
                if (st.kind == sv::StreamKind::Subtitle && !st.copiesToMp4) f.streams.mp4CannotHoldSubtitles = true;
            }
            return f;
        }

        VideoJobInfo InfoOf(sv::JobDescription const& d)
        {
            VideoJobInfo info;
            info.jobFile = d.jobFile;
            info.partialPath = d.partialPath;
            info.spec.source = d.spec.source;
            info.spec.output = d.spec.output;
            info.spec.mode = ModeOf(d.spec.mode);
            info.spec.copyAudio = d.spec.copyAudio;
            info.spec.overwrite = d.spec.overwrite;
            info.spec.encode.ok = true;
            info.spec.encode.codec = d.spec.encode.codec == sv::Codec::H265 ? VideoCodec::H265 : VideoCodec::H264;
            info.spec.encode.bitDepth = d.spec.encode.bitDepth;
            info.spec.encode.encoder = d.spec.encode.encoder == sv::Encoder::Windows ? VideoEncoder::Windows : VideoEncoder::Nvidia;
            info.spec.encode.container = d.spec.encode.container == sv::Container::Mkv ? VideoContainer::Mkv : VideoContainer::Mp4;
            info.spec.encode.quality = QualityOf(d.spec.encode.quality);
            info.source = FactsOf(d.source);
            info.outWidth = d.plan.width;
            info.outHeight = d.plan.height;
            Upright(d.source.rotation, info.outWidth, info.outHeight);
            info.framesDone = d.framesDone;
            info.resumedBefore = d.resumedBefore;
            info.frameFunction = d.processorIdentity;
            info.h265ForSize = d.h265ForSize;
            info.windowsForSize = d.windowsForSize;
            info.encodingNote = d.encodingNote;
            return info;
        }

        // ---- the frame source ------------------------------------------------------------------------------------

        class ModuleSource : public FrameSource
        {
        public:
            ModuleSource(std::unique_ptr<sv::Reader> reader, ModuleSourceOptions options)
                : m_reader(std::move(reader)), m_options(std::move(options))
            {
                sv::SourceInfo const& s = m_reader->Info();
                // An output carries its source's turn, so both sides of the player are turned alike.
                m_rotation = s.rotation;
                m_info.width = s.width;
                m_info.height = s.height;
                Upright(m_rotation, m_info.width, m_info.height);
                m_info.displayAspect = s.displayAspect.Valid() ? s.displayAspect.Value() : 0.0;
                if (QuarterTurn(m_rotation) && m_info.displayAspect > 0) m_info.displayAspect = 1.0 / m_info.displayAspect;
                m_info.timeBase = {s.timeBase.num, s.timeBase.den};
                m_info.frameRate = s.frameRate.Value();
                m_info.variableFrameRate = s.variableFrameRate;
                // The origin on this file's time base: added to every timestamp handed out, taken off every seek.
                if (m_options.originMicroseconds != 0 && s.timeBase.Valid())
                    m_offset = std::llround(double(m_options.originMicroseconds) * s.timeBase.den / (1e6 * s.timeBase.num));
                m_info.startPts = (s.startPts == sv::kNoTimestamp ? 0 : s.startPts) + m_offset;
                m_info.durationPts = s.durationPts;
                m_info.frameCount = s.frameCountEstimate;
            }

            FrameSourceInfo const& Info() const override { return m_info; }

            ReadResult Next(VideoFrame& out) override
            {
                sv::Frame f;
                sv::Status s;
                if (FollowRename(f, s)) {}
                else s = m_reader->Next(f);
                return Hand(s, f, out);
            }

            ReadResult Seek(int64_t pts, VideoFrame& out) override
            {
                sv::Frame f, unused;
                sv::Status s;
                FollowRename(unused, s);
                m_pendingEnd = false;
                m_pending = {};
                s = m_reader->Seek(pts - m_offset, sv::SeekMode::Shown, f);
                return Hand(s, f, out);
            }

            int64_t ReadableUntil() const override
            {
                if (!m_options.readableUntilSeconds) return INT64_MAX;
                bool growing = false;
                double const seconds = m_options.readableUntilSeconds(growing);
                if (!std::isfinite(seconds)) return INT64_MAX;
                if (seconds < 0) return kNoPts;
                // The time was rounded down to the source's unit; the same frame's here may be rounded up (an MKV counts in
                // milliseconds). A little is added, far less than a frame, so that the last frame made counts.
                return m_info.timeBase.FromSeconds(seconds + 0.002 + std::min(0.001, m_info.timeBase.Seconds(1)));
            }

            bool Growing() const override
            {
                if (!m_options.readableUntilSeconds) return false;
                bool growing = false;
                m_options.readableUntilSeconds(growing);
                return growing;
            }

        private:
            // A job's output is renamed when the job finishes, and its partial file is finalised: from then on the
            // final file is read, after the last frame handed out (that next frame is kept for the Next that asked).
            // True when it answered the Next itself (`f` and `s` set).
            bool FollowRename(sv::Frame& f, sv::Status& s)
            {
                if (!m_switched && m_options.finished && m_options.finished())
                {
                    sv::ReaderOptions ro;
                    ro.format = sv::PixelFormat::Bgra32;
                    std::unique_ptr<sv::Reader> reader;
                    if (sv::Reader::Open(m_options.finalPath, ro, reader))
                    {
                        m_switched = true;
                        m_reader = std::move(reader);
                        if (m_lastPts != sv::kNoTimestamp)
                        {
                            sv::Frame next;
                            sv::Status const r = m_reader->Seek(m_lastPts + 1, sv::SeekMode::AtOrAfter, next);
                            if (r) m_pending = std::move(next);
                            else if (r.code == sv::Code::EndOfStream) m_pendingEnd = true;
                        }
                    }
                }
                if (!m_pending.Empty())
                {
                    f = std::move(m_pending);
                    m_pending = {};
                    s = sv::Status::Success();
                    return true;
                }
                if (m_pendingEnd)
                {
                    m_pendingEnd = false;
                    s = sv::Status::Error(sv::Code::EndOfStream, "");
                    return true;
                }
                return false;
            }

            ReadResult Hand(sv::Status const& s, sv::Frame const& f, VideoFrame& out)
            {
                ReadResult const r = ResultOf(s.code);
                if (r != ReadResult::Ok) return r;
                out.image = ImageOf(f, m_rotation);
                if (!out.image) return ReadResult::Error;
                m_lastPts = f.pts;
                out.pts = f.pts + m_offset;
                out.duration = f.duration;
                return ReadResult::Ok;
            }

            std::unique_ptr<sv::Reader> m_reader;
            ModuleSourceOptions m_options;
            FrameSourceInfo m_info;
            int32_t m_rotation = 0;
            int64_t m_offset = 0;
            int64_t m_lastPts = sv::kNoTimestamp; // the file's own, of the last frame handed out
            bool m_switched = false;
            sv::Frame m_pending;
            bool m_pendingEnd = false;
        };

        // ---- the frame functions -------------------------------------------------------------------------------

        // Until the engine gives the model's timesteps (the route of HD, Full HD and non-square sources): each frame
        // resampled to the output size.
        class BicubicStandIn final : public sv::FrameProcessor
        {
        public:
            sv::Status Begin(sv::SourceInfo const&, sv::OutputPlan const& plan, std::string& identity) override
            {
                m_plan = plan;
                identity = "bicubic stand-in";
                return sv::Status::Success();
            }
            sv::Status Process(sv::Frame const& in, sv::Frame& out, std::atomic<bool> const&) override
            {
                sv::Status const s = sv::ResampleBicubic(in, m_plan.width, m_plan.height, out);
                if (s) out.color = in.color;
                return s;
            }

        private:
            sv::OutputPlan m_plan;
        };

        bool ReadList(wchar_t const* path, int32_t list, std::vector<float>& out)
        {
            int32_t count = 0;
            if (srup_get_timesteps(path, list, nullptr, 0, &count) != SRUP_OK || count <= 0) return false;
            out.resize(size_t(count));
            if (srup_get_timesteps(path, list, out.data(), count, &count) != SRUP_OK) return false;
            out.resize(size_t(count));
            return true;
        }

        // The Creativity presets and the timesteps baked into the transformer file (srup_get_timesteps); t is left
        // as it is when they cannot be read.
        bool ReadTimesteps(wchar_t const* transformer, sv::TimestepTable& t)
        {
            sv::TimestepTable read;
            if (!transformer || !*transformer || !ReadList(transformer, SRUP_TIMESTEPS_BAKED, read.baked) || !ReadList(nullptr, 1, read.x1) ||
                !ReadList(nullptr, 2, read.x2) || !ReadList(nullptr, 4, read.x4))
                return false;
            t = std::move(read);
            return true;
        }

        // F0, the model's frames, run on the app's engine: Begin and each frame's run go to the engine's thread in turn
        // with the pictures' runs and the viewer's stills; the rest of a frame (resample, blend) stays on the job's
        // thread, and the next frame's run is queued while this one is blended (F0Processor's look-ahead). A run whose
        // engine is not the one Begin saw (another model was loaded, or the model was ejected) fails, so that a file
        // never mixes models.
        class EngineF0 final : public sv::FrameProcessor
        {
        public:
            EngineF0(VideoEngineCall call, sv::F0Settings settings) : m_call(std::move(call)), m_settings(std::move(settings)) {}

            sv::Status Begin(sv::SourceInfo const& source, sv::OutputPlan const& plan, std::string& identity) override
            {
                sv::Status status = sv::Status::Error(sv::Code::Engine, "The engine is not available.");
                m_problem = VideoJobProblem::NoModel;
                bool const ran = m_call && m_call([&](srup_engine* engine, uint64_t load, wchar_t const* transformer) {
                    if (!engine)
                    {
                        status = sv::Status::Error(sv::Code::Engine, "No model is loaded.");
                        return true;
                    }
                    m_problem = VideoJobProblem::None;
                    // The scale-1 route (HD, Full HD, non-square sources) sets the timestep itself: the Creativity
                    // presets and the values baked into this transformer. Without them F0 runs exact 2x and 4x only
                    // and says so for the rest.
                    sv::F0Settings settings = m_settings;
                    settings.tilePipeline = g_tilePipeline.load();
                    ReadTimesteps(transformer, settings.timesteps);
                    m_f0 = std::make_unique<sv::F0Processor>(engine, std::move(settings), EngineRuns());
                    m_load = load;
                    status = m_f0->Begin(source, plan, identity);
                    return true; // nothing runs on the graphics card here
                });
                if (!ran) m_problem = VideoJobProblem::NoModel;
                return status;
            }

            sv::Status Process(sv::Frame const& in, sv::Frame& out, std::atomic<bool> const& cancel) override
            {
                return Process(in, nullptr, out, cancel);
            }

            bool WantsNextFrame() const override { return true; }

            sv::Status Process(sv::Frame const& in, sv::Frame const* next, sv::Frame& out, std::atomic<bool> const& cancel) override
            {
                if (!m_f0) return sv::Status::Error(sv::Code::Engine, "The engine is not available.");
                return m_f0->Process(in, next, out, cancel);
            }

            void End() override { m_f0.reset(); } // joins the look-ahead

            VideoJobProblem Problem() const { return m_problem; }

        private:
            // A frame's run on the engine's thread, refused when the engine is not the one Begin saw. From the job's
            // thread or the look-ahead's worker, one at a time.
            sv::F0Processor::EngineCall EngineRuns()
            {
                return [this](std::function<sv::Status(srup_engine*)> const& run) {
                    sv::Status status = sv::Status::Error(sv::Code::Engine, "The engine is not available.");
                    bool const ran = m_call([&](srup_engine* engine, uint64_t load, wchar_t const*) {
                        if (!engine || load != m_load)
                        {
                            m_problem = VideoJobProblem::ModelChanged;
                            status = sv::Status::Error(sv::Code::Engine, "The model was changed or ejected while the video was made.");
                            return true;
                        }
                        status = run(engine);
                        return bool(status);
                    });
                    if (!ran) m_problem = VideoJobProblem::ModelChanged;
                    return status;
                };
            }

            VideoEngineCall m_call;
            sv::F0Settings m_settings;
            std::unique_ptr<sv::F0Processor> m_f0; // created on the engine's thread (Begin), then used on the job's
            uint64_t m_load = 0;
            std::atomic<VideoJobProblem> m_problem{VideoJobProblem::None};
        };

        // The number after `key` in an identity text ("Creativity 4"), or false.
        bool NumberAfter(std::string const& text, char const* key, double& out)
        {
            size_t const at = text.find(key);
            if (at == std::string::npos) return false;
            return sscanf_s(text.c_str() + at + std::strlen(key), "%lf", &out) == 1;
        }

        // A new job's frame function: the model's (F0) for every mode, on the app's engine; the bicubic stand-in only
        // for a backend without an engine (tests, and the player's checks without a model).
        std::unique_ptr<sv::FrameProcessor> MakeProcessor(VideoEngineCall const& engine, sv::F0Settings s)
        {
            if (!engine) return std::make_unique<BicubicStandIn>();
            s.creativity = std::clamp(s.creativity, 0, 8);
            return std::make_unique<EngineF0>(engine, std::move(s));
        }

        // A job continues with the frame function it was started with, with its Creativity and its tiles; the model
        // must be the same (the module checks the identity's fingerprints).
        std::unique_ptr<sv::FrameProcessor> ProcessorFor(std::string const& identity, VideoEngineCall const& engine)
        {
            if (identity.rfind("F0", 0) != 0) return std::make_unique<BicubicStandIn>();
            double creativity = 4;
            NumberAfter(identity, "Creativity ", creativity);
            sv::F0Settings s;
            s.creativity = int32_t(std::lround(creativity));
            sv::TilesOfIdentity(identity, s);
            return MakeProcessor(engine, std::move(s));
        }

        VideoJobProblem ProblemOf(sv::Status const& s, sv::FrameProcessor const& processor)
        {
            if (s.code == sv::Code::CannotResume) return VideoJobProblem::OtherModel;
            auto const* f0 = dynamic_cast<EngineF0 const*>(&processor);
            if (f0 && f0->Problem() != VideoJobProblem::None) return f0->Problem();
            return VideoJobProblem::Other;
        }

        // ---- the job ---------------------------------------------------------------------------------------------

        // Frames per second measured this session, per model (SpeedKeyOf; the two models differ) and output size. A
        // size not measured with the model yet is estimated from the last one that was, by output pixels (the larger
        // frames take a little longer per pixel: about 1.4 frames/s at Full HD and 2.3 at HD with the 4B model).
        class SpeedBook
        {
        public:
            void Note(std::string const& key, int32_t width, int32_t height, double framesPerSecond)
            {
                std::lock_guard lock(m_mutex);
                m_exact[{key, width, height}] = framesPerSecond;
                m_pixels[key] = framesPerSecond * double(width) * height;
            }
            double FramesPerSecond(std::string const& key, int32_t width, int32_t height) const
            {
                if (width <= 0 || height <= 0) return 0.0;
                std::lock_guard lock(m_mutex);
                if (auto it = m_exact.find({key, width, height}); it != m_exact.end()) return it->second;
                auto it = m_pixels.find(key);
                return it == m_pixels.end() ? 0.0 : it->second / (double(width) * height);
            }

        private:
            mutable std::mutex m_mutex;
            std::map<std::tuple<std::string, int32_t, int32_t>, double> m_exact;
            std::map<std::string, double> m_pixels;
        };

        // What the output's readers share with the job (they may outlive it).
        struct OutputState
        {
            std::atomic<uint64_t> committedBytes{0};
            std::atomic<double> committedSeconds{-1.0}; // on the source's time line; negative: nothing yet
            std::atomic<bool> finished{false};
        };

        class ModuleJob final : public VideoJob
        {
        public:
            ModuleJob(std::unique_ptr<sv::FrameProcessor> processor, std::unique_ptr<sv::Job> job, std::shared_ptr<SpeedBook> speeds)
                : m_processor(std::move(processor)), m_job(std::move(job)), m_speeds(std::move(speeds))
            {
                m_info = InfoOf(m_job->Description());
                m_speedKey = SpeedKeyOf(m_info.frameFunction);
                m_timeBase = m_job->Description().source.timeBase;
                Note(m_job->Progress());
            }

            ~ModuleJob() override
            {
                Stop();
                if (m_thread.joinable()) m_thread.join();
            }

            void Start() override
            {
                std::lock_guard lock(m_mutex);
                if (m_state == VideoJobState::Ready)
                {
                    m_state = VideoJobState::Running;
                    m_thread = std::thread([this] { Work(); });
                }
                else if (m_state == VideoJobState::Paused)
                {
                    m_state = VideoJobState::Running;
                    m_resume = true;
                    m_changed.notify_all();
                }
            }

            void Pause() override
            {
                std::lock_guard lock(m_mutex);
                if (m_state == VideoJobState::Running && !m_wantStop) m_job->RequestPause();
            }

            void Stop() override
            {
                std::lock_guard lock(m_mutex);
                if (m_state == VideoJobState::Ready)
                {
                    m_state = VideoJobState::Stopped; // never ran: the job file stays, to be continued
                    m_changed.notify_all();
                    return;
                }
                if (m_state != VideoJobState::Running && m_state != VideoJobState::Paused) return;
                m_wantStop = true;
                m_job->RequestStop();
                m_changed.notify_all();
            }

            bool Wait(double seconds) override
            {
                std::unique_lock lock(m_mutex);
                return m_changed.wait_for(lock, std::chrono::duration<double>(std::max(0.0, seconds)), [this] { return Idle(); });
            }

            VideoJobState State() const override
            {
                std::lock_guard lock(m_mutex);
                return m_state;
            }

            VideoJobProgress Progress() const override
            {
                sv::JobProgress const p = m_job->Progress();
                VideoJobProgress r;
                r.framesDone = p.framesDone;
                r.framesTotal = p.framesTotal;
                r.secondsDone = p.secondsDone;
                r.secondsTotal = p.secondsTotal;
                r.framesPerSecond = p.framesPerSecond;
                r.outputPath = p.outputPath;
                r.interrupted = p.interrupted;
                r.finished = p.finished;
                return r;
            }

            VideoJobInfo const& Info() const override { return m_info; }

            std::string Error() const override
            {
                std::lock_guard lock(m_mutex);
                return m_error;
            }

            VideoJobProblem Problem() const override
            {
                std::lock_guard lock(m_mutex);
                return m_problem;
            }

            std::shared_ptr<FrameSource> OpenOutput() override
            {
                std::shared_ptr<OutputState> const out = m_out;
                std::string error;
                ModuleSourceOptions o;
                o.originMicroseconds = m_info.source.startMicroseconds;
                if (out->finished.load()) return OpenModuleSource(m_info.spec.output, o, error);
                if (out->committedBytes.load() == 0) return nullptr; // nothing readable yet: ask again later
                o.readableLength = [out] { return out->committedBytes.load(); };
                o.readableUntilSeconds = [out](bool& growing) {
                    bool const done = out->finished.load();
                    growing = !done;
                    return done ? std::numeric_limits<double>::infinity() : out->committedSeconds.load();
                };
                o.finalPath = m_info.spec.output;
                o.finished = [out] { return out->finished.load(); };
                return OpenModuleSource(m_info.partialPath, o, error);
            }

        private:
            bool Idle() const
            {
                bool const ended = m_state == VideoJobState::Stopped || m_state == VideoJobState::Finished || m_state == VideoJobState::Failed;
                return m_wantStop ? ended : (ended || m_state == VideoJobState::Paused || m_state == VideoJobState::Ready);
            }

            void Note(sv::JobProgress const& p)
            {
                m_out->committedBytes.store(p.committedBytes);
                if (p.committedPts != sv::kNoTimestamp) m_out->committedSeconds.store(sv::ToSeconds(p.committedPts, m_timeBase));
                if (p.framesPerSecond > 0 && m_info.outWidth > 0 && m_info.outHeight > 0)
                    m_speeds->Note(m_speedKey, m_info.outWidth, m_info.outHeight, p.framesPerSecond);
            }

            void Work()
            {
                SetThreadDescription(GetCurrentThread(), L"SR Upscale video job");
                auto const onFrame = [this](sv::Frame const&, sv::Frame const&, sv::JobProgress const& p) { Note(p); };
                for (;;)
                {
                    sv::Status const s = m_job->Run(onFrame);
                    Note(m_job->Progress());
                    std::unique_lock lock(m_mutex);
                    if (s.code == sv::Code::Paused)
                    {
                        if (!m_wantStop)
                        {
                            m_state = VideoJobState::Paused;
                            m_changed.notify_all();
                            m_changed.wait(lock, [this] { return m_resume || m_wantStop; });
                            m_resume = false;
                        }
                        continue; // goes on, or ends with Stopped (the stop was asked for)
                    }
                    if (s)
                    {
                        m_out->finished.store(true);
                        m_state = VideoJobState::Finished;
                    }
                    else if (s.code == sv::Code::Stopped)
                        m_state = VideoJobState::Stopped;
                    else
                    {
                        m_state = VideoJobState::Failed;
                        m_error = s.message.empty() ? std::string(sv::CodeName(s.code)) : s.message;
                        m_problem = ProblemOf(s, *m_processor);
                    }
                    m_changed.notify_all();
                    return;
                }
            }

            std::unique_ptr<sv::FrameProcessor> m_processor; // outlives m_job (declared first, destroyed last)
            std::unique_ptr<sv::Job> m_job;
            std::shared_ptr<SpeedBook> m_speeds;
            std::string m_speedKey;
            VideoJobInfo m_info;
            sv::Rational m_timeBase;
            std::shared_ptr<OutputState> m_out = std::make_shared<OutputState>();

            mutable std::mutex m_mutex;
            std::condition_variable m_changed;
            VideoJobState m_state = VideoJobState::Ready;
            bool m_wantStop = false;
            bool m_resume = false;
            std::string m_error;
            VideoJobProblem m_problem = VideoJobProblem::None;
            std::thread m_thread; // last
        };

        // ---- the backend ---------------------------------------------------------------------------------------------

        class ModuleBackend : public VideoBackend
        {
        public:
            ModuleBackend(std::wstring listFolder, VideoEngineCall engine) : m_listFolder(std::move(listFolder)), m_engine(std::move(engine)) {}

            bool NeedsModel() const override { return bool(m_engine); }

            EncoderSupport Encoders() override
            {
                std::call_once(m_encodersOnce, [this] {
                    char* fake = nullptr;
                    size_t size = 0;
                    if (_dupenv_s(&fake, &size, "SRUP_FAKE_ENCODERS") == 0 && fake)
                    {
                        std::free(fake);
                        m_encoders = ProbeVideoEncoders(); // a test aid: the encoders it names
                        return;
                    }
                    sv::EncoderAvailability a;
                    if (sv::ProbeEncoders(a))
                    {
                        m_encoders = {a.nvidiaH264, a.nvidiaH265, a.nvidiaH265Main10, a.windowsH264};
                        std::lock_guard lock(m_mutex);
                        m_availability = a;
                        m_availabilityKnown = true;
                    }
                });
                return m_encoders;
            }

            bool Probe(std::wstring const& path, VideoFacts& out, std::string& error) override
            {
                sv::SourceInfo info;
                sv::Status const s = sv::Probe(path, info);
                if (!s)
                {
                    error = s.message;
                    return false;
                }
                {
                    std::lock_guard lock(m_mutex);
                    m_sources[path] = info;
                }
                out = FactsOf(info);
                Encoders(); // here, on the thread pool, so that the window finds them known
                return true;
            }

            bool PlanSize(VideoFacts const& source, VideoMode mode, int32_t& width, int32_t& height, std::string* why = nullptr) override
            {
                sv::SourceInfo info;
                std::string error;
                if (!SourceOf(source.path, info, error)) return false;
                sv::OutputPlan plan;
                if (sv::Status const s = sv::PlanOutput(info, ModeOf(mode), plan); !s)
                {
                    if (why) *why = s.message;
                    return false;
                }
                width = plan.width;
                height = plan.height;
                Upright(info.rotation, width, height);
                return true;
            }

            VideoSizeCheck CheckSize(VideoFacts const& source, VideoMode mode, ResolvedVideo const& encode) override
            {
                VideoSizeCheck c;
                c.encode = encode;
                sv::SourceInfo info;
                std::string error;
                sv::OutputPlan plan;
                if (!encode.ok || !SourceOf(source.path, info, error) || !sv::PlanOutput(info, ModeOf(mode), plan)) return c;
                sv::SizePolicy policy;
                policy.askEncoders = false; // the table: no GPU while the user is choosing
                policy.h265WhenH264TooLarge = !NoH265Switch();
                {
                    std::lock_guard lock(m_mutex);
                    if (m_availabilityKnown) policy.availability = &m_availability; // set once, by Encoders()
                }
                sv::SizedEncoding r;
                sv::Status const s = sv::CheckOutputSize(plan, EncodeOf(encode), policy, r);
                if (!s)
                {
                    c.ok = false;
                    c.refusal = s.message;
                    return c;
                }
                c.h265ForSize = r.h265ForSize;
                c.windowsForSize = r.windowsForSize;
                c.note = r.note;
                c.encode.codec = r.encode.codec == sv::Codec::H265 ? VideoCodec::H265 : VideoCodec::H264;
                c.encode.bitDepth = r.encode.bitDepth;
                c.encode.encoder = r.encode.encoder == sv::Encoder::Windows ? VideoEncoder::Windows : VideoEncoder::Nvidia;
                return c;
            }

            bool PrepareStill(VideoFacts const& source, VideoMode mode, int32_t creativity, std::wstring const& transformer, uint8_t const* bgra,
                              int32_t width, int32_t height, size_t stride, VideoStillPlan& out, std::string& error) override
            {
                sv::SourceInfo info;
                if (!SourceOf(source.path, info, error)) return false;
                sv::OutputPlan plan;
                sv::Status s = sv::PlanOutput(info, ModeOf(mode), plan);
                if (!s)
                {
                    error = s.message;
                    return false;
                }
                // As F0 makes the frame: scale 2 or 4 on the frame as it is, else the frame resampled to the output
                // and scale 1 at the timestep for the ratio, snapped to the transformer's.
                out = {};
                out.scale = plan.engineScale == 2 || plan.engineScale == 4 ? plan.engineScale : 1;
                if (out.scale == 1)
                {
                    sv::TimestepTable table;
                    if (!ReadTimesteps(transformer.c_str(), table))
                    {
                        error = "The model's timesteps could not be read.";
                        return false;
                    }
                    out.timestep = sv::SnapToBaked(sv::TimestepForRatio(plan.ratio, std::clamp(creativity, 0, 8), table), table.baked);
                }
                sv::Frame frame;
                frame.Allocate(width, height, sv::PixelFormat::Rgb24);
                for (int32_t y = 0; y < height; ++y)
                {
                    uint8_t const* in = bgra + size_t(y) * stride;
                    uint8_t* o = frame.data[0] + frame.stride[0] * y;
                    for (int32_t x = 0; x < width; ++x, in += 4, o += 3)
                    {
                        o[0] = in[2];
                        o[1] = in[1];
                        o[2] = in[0];
                    }
                }
                sv::Frame const* use = &frame;
                sv::Frame resampled;
                if (plan.resample)
                {
                    // The frame comes from the player, upright: so is the size it is resampled to.
                    int32_t rw = plan.resampleWidth, rh = plan.resampleHeight;
                    Upright(info.rotation, rw, rh);
                    s = sv::ResampleBicubic(frame, rw, rh, resampled);
                    if (!s)
                    {
                        error = s.message;
                        return false;
                    }
                    use = &resampled;
                }
                out.width = use->width;
                out.height = use->height;
                out.rgb.resize(size_t(out.width) * out.height * 3);
                for (int32_t y = 0; y < out.height; ++y)
                    std::memcpy(out.rgb.data() + size_t(y) * out.width * 3, use->data[0] + use->stride[0] * y, size_t(out.width) * 3);
                return true;
            }

            double EstimatedFramesPerSecond(VideoFacts const&, int32_t outWidth, int32_t outHeight, std::string const& model) override
            {
                // Output pixels per second measured by this session's jobs with that model (none yet: no estimate).
                return m_speeds->FramesPerSecond(m_engine ? model : std::string("stand-in"), outWidth, outHeight);
            }

            std::shared_ptr<FrameSource> OpenSource(std::wstring const& path, std::string& error) override
            {
                return OpenModuleSource(path, {}, error);
            }

            std::shared_ptr<FrameSource> OpenFinished(std::wstring const& path, int64_t originMicroseconds, std::string& error) override
            {
                ModuleSourceOptions o;
                o.originMicroseconds = originMicroseconds;
                return OpenModuleSource(path, o, error);
            }

            std::shared_ptr<FrameSource> OpenUnfinished(VideoJobInfo const& job, std::string& error) override
            {
                sv::JobDescription d;
                sv::Status const s = sv::InspectJob(job.jobFile, d);
                if (!s)
                {
                    error = s.message;
                    return nullptr;
                }
                // Read as far as the last whole piece; the job can continue, so the part made can still grow.
                double const until = d.lastPts == sv::kNoTimestamp ? -1.0 : sv::ToSeconds(d.lastPts, d.source.timeBase);
                ModuleSourceOptions o;
                o.originMicroseconds = OriginOf(d.source);
                o.readableUntilSeconds = [until](bool& growing) {
                    growing = true;
                    return until;
                };
                return OpenModuleSource(d.partialPath, o, error);
            }

            std::unique_ptr<VideoJob> Create(VideoJobSpec const& spec, std::string& error, VideoJobProblem* problem = nullptr) override
            {
                sv::SourceInfo info;
                if (!SourceOf(spec.source, info, error)) return nullptr;
                sv::OutputPlan plan;
                sv::Status s = sv::PlanOutput(info, ModeOf(spec.mode), plan);
                if (!s)
                {
                    error = s.message;
                    return nullptr;
                }
                sv::F0Settings fs;
                fs.creativity = spec.creativity;
                fs.overlap = spec.overlap;
                fs.tiling = SRUP_TILING_AREA; // whatever Tiles says for pictures, and never a frame in one pass
                std::unique_ptr<sv::FrameProcessor> processor = MakeProcessor(m_engine, std::move(fs));
                sv::JobSpec js;
                js.source = spec.source;
                js.output = spec.output;
                js.mode = ModeOf(spec.mode);
                js.encode = EncodeOf(spec.encode);
                js.copyAudio = spec.copyAudio;
                js.unfinishedListFolder = m_listFolder;
                js.overwrite = spec.overwrite;
                if (m_engine) js.note = sv::kAiNote; // (else the stand-in, which is no model)
                js.sizePolicy.h265WhenH264TooLarge = !NoH265Switch();
                std::unique_ptr<sv::Job> job;
                s = sv::Job::Create(js, *processor, job); // starts the frame function (Begin), for its identity
                if (!s)
                {
                    error = s.message;
                    if (problem) *problem = ProblemOf(s, *processor);
                    return nullptr;
                }
                return std::make_unique<ModuleJob>(std::move(processor), std::move(job), m_speeds);
            }

            std::unique_ptr<VideoJob> Resume(std::wstring const& jobFile, std::string& error, VideoJobProblem* problem = nullptr) override
            {
                sv::JobDescription d;
                sv::Status s = sv::InspectJob(jobFile, d);
                if (!s)
                {
                    error = s.message;
                    return nullptr;
                }
                std::unique_ptr<sv::FrameProcessor> processor = ProcessorFor(d.processorIdentity, m_engine);
                std::unique_ptr<sv::Job> job;
                s = sv::Job::Resume(jobFile, *processor, job);
                if (!s)
                {
                    error = s.message;
                    if (problem) *problem = ProblemOf(s, *processor);
                    return nullptr;
                }
                return std::make_unique<ModuleJob>(std::move(processor), std::move(job), m_speeds);
            }

            bool Inspect(std::wstring const& jobFile, VideoJobInfo& out, std::string& error) override
            {
                sv::JobDescription d;
                sv::Status const s = sv::InspectJob(jobFile, d);
                if (!s)
                {
                    error = s.message;
                    return false;
                }
                out = InfoOf(d);
                std::lock_guard lock(m_mutex);
                m_sources[d.source.path] = d.source;
                return true;
            }

            std::vector<std::wstring> ListUnfinished() override { return sv::ListUnfinishedJobs(m_listFolder); }

            bool Discard(std::wstring const& jobFile, bool deleteOutput, std::string& error) override
            {
                sv::Status const s = sv::DiscardJob(jobFile, deleteOutput, m_listFolder);
                if (!s) error = s.message;
                return bool(s);
            }

            bool RewriteAsStandardMp4(std::wstring const& path, std::function<bool(double)> const& progress, std::string& error) override
            {
                sv::Status const s = sv::RewriteAsStandardMp4(path, progress);
                if (!s) error = s.message;
                return bool(s);
            }

        private:
            bool SourceOf(std::wstring const& path, sv::SourceInfo& out, std::string& error)
            {
                {
                    std::lock_guard lock(m_mutex);
                    if (auto it = m_sources.find(path); it != m_sources.end())
                    {
                        out = it->second;
                        return true;
                    }
                }
                VideoFacts facts;
                if (!Probe(path, facts, error)) return false;
                std::lock_guard lock(m_mutex);
                out = m_sources[path];
                return true;
            }

            std::wstring m_listFolder;
            VideoEngineCall m_engine;
            std::mutex m_mutex;
            std::map<std::wstring, sv::SourceInfo> m_sources; // what Probe found, by path (for PlanOutput)
            std::shared_ptr<SpeedBook> m_speeds = std::make_shared<SpeedBook>();
            std::once_flag m_encodersOnce;
            EncoderSupport m_encoders;
            sv::EncoderAvailability m_availability; // ProbeEncoders' answer, for the size check (under m_mutex)
            bool m_availabilityKnown = false;
        };
    }

    bool VideoModuleBuiltIn() { return true; }

    void SetVideoTilePipeline(bool on) { g_tilePipeline.store(on); }

    std::unique_ptr<VideoBackend> MakeModuleVideoBackend(std::wstring const& listFolder, VideoEngineCall engine)
    {
        return std::make_unique<ModuleBackend>(listFolder, std::move(engine));
    }

    std::shared_ptr<FrameSource> OpenModuleSource(std::wstring const& path, ModuleSourceOptions const& options, std::string& error)
    {
        sv::ReaderOptions ro;
        ro.format = sv::PixelFormat::Bgra32;
        ro.readableLength = options.readableLength;
        std::unique_ptr<sv::Reader> reader;
        sv::Status const s = sv::Reader::Open(path, ro, reader);
        if (!s)
        {
            error = s.message;
            return nullptr;
        }
        return std::make_shared<ModuleSource>(std::move(reader), options);
    }
}

#else // no video module in this build

namespace srup_app
{
    bool VideoModuleBuiltIn() { return false; }
    void SetVideoTilePipeline(bool) {}
    std::unique_ptr<VideoBackend> MakeModuleVideoBackend(std::wstring const&, VideoEngineCall) { return nullptr; }
    std::shared_ptr<FrameSource> OpenModuleSource(std::wstring const&, ModuleSourceOptions const&, std::string& error)
    {
        error = "This build has no video module.";
        return nullptr;
    }
}

#endif
