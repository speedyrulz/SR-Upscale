#include "video/F0Processor.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "video/Resample.h"

namespace srup_video
{
    namespace
    {
        constexpr char kEvenTones[] = ", even tones"; // in the identity: the tiles have the frame's broad brightness

        Status EngineError(srup_status s, char const* what)
        {
            std::string m = std::string(what) + ": " + srup_status_name(s);
            char const* detail = srup_last_error_message();
            if (detail && *detail) m += " (" + std::string(detail) + ")";
            Code c = s == SRUP_CANCELLED ? Code::Cancelled : s == SRUP_E_NOT_FOUND ? Code::NotFound : Code::Engine;
            return Status::Error(c, m);
        }

        struct RunPull
        {
            std::atomic<bool> const* cancel;
            int32_t next = 0, count = 0;
        };
    }

    F0Processor::F0Processor(srup_engine* engine, F0Settings settings, EngineCall call)
        : engine_(engine), settings_(std::move(settings)), call_(std::move(call))
    {
    }

    void TilesOfIdentity(std::string const& identity, F0Settings& settings)
    {
        // Every version has written them; "fitted" and 0.25 are those from before there was a choice.
        settings.tiling = identity.find(", centred area tiles") != std::string::npos ? SRUP_TILING_AREA
                          : identity.find(", grid1024 tiles") != std::string::npos   ? SRUP_TILING_GRID1024
                                                                                     : SRUP_TILING_FITTED;
        settings.ownTones = identity.find(kEvenTones) == std::string::npos;
        settings.overlap = 0.25;
        if (size_t const at = identity.find("overlap "); at != std::string::npos)
            if (double const v = std::strtod(identity.c_str() + at + 8, nullptr); v > 0 && v < 1) settings.overlap = v;
    }

    Status F0Processor::Begin(SourceInfo const&, OutputPlan const& plan, std::string& identity)
    {
        if (!engine_) return Status::Error(Code::InvalidArgument, "The models are not loaded.");
        srup_file_info t, v;
        srup_file_info_init(&t);
        srup_file_info_init(&v);
        srup_status st = srup_engine_get_file_info(engine_, &t, &v);
        if (st != SRUP_OK) return EngineError(st, "file info");
        srup_vae_precision vp = SRUP_VAE_FP16;
        st = srup_engine_get_vae_precision(engine_, &vp);
        if (st != SRUP_OK) return EngineError(st, "VAE precision");
        plan_ = plan;
        srup_job_settings_init(&js_);
        js_.tiling = settings_.tiling;
        js_.overlap = settings_.overlap;
        js_.own_tones = settings_.ownTones;
        js_.creativity = settings_.creativity;
        char what[200];
        if (plan.engineScale == 2 || plan.engineScale == 4)
        {
            js_.scale = plan.engineScale;
            std::snprintf(what, sizeof what, "scale %d, Creativity %d", js_.scale, js_.creativity);
        }
        else
        {
            if (settings_.timesteps.baked.empty() || settings_.timesteps.x1.size() != 9 || settings_.timesteps.x2.size() != 9 ||
                settings_.timesteps.x4.size() != 9)
                return Status::Error(Code::Unsupported, "This output size needs the model's timesteps (srup_get_timesteps); "
                                                        "exact 2x and 4x work without them.");
            js_.scale = 1;
            float const raw = TimestepForRatio(plan.ratio, settings_.creativity, settings_.timesteps);
            js_.timestep = SnapToBaked(raw, settings_.timesteps.baked);
            std::snprintf(what, sizeof what, "resample %dx%d, scale 1, timestep %.4f (ratio %.4f, Creativity %d, %.4f before snapping)",
                          plan.resampleWidth, plan.resampleHeight, js_.timestep, plan.ratio, js_.creativity, raw);
        }
        char rest[64];
        std::snprintf(rest, sizeof rest, ", %s tiles, overlap %.3f",
                      js_.tiling == SRUP_TILING_AREA     ? "centred area"
                      : js_.tiling == SRUP_TILING_FITTED ? "fitted"
                                                         : "grid1024",
                      js_.overlap);
        std::string const model = std::string(t.variant == SRUP_VARIANT_FLASH ? "the Flash model"
                                              : t.variant == SRUP_VARIANT_4B  ? "the 4B model"
                                                                              : "a transformer of another shape") +
                                  " (" + (t.precision == SRUP_PRECISION_BF16 ? "BF16" : "INT8 ConvRot") + ")";
        // The headline (up to ": ") names the model: a resume with another one says which the job was started with.
        // The VAE's precision is named when it is not BF16, the only one before the FP16 VAE: a job started under one
        // is not continued under the other, and a BF16 job from before still continues under BF16.
        std::string const vae_precision = vp == SRUP_VAE_BF16 ? "" : std::string(" (") + srup_vae_precision_name(vp) + " VAE)";
        identity = "F0 with " + model + ": transformer " + t.fingerprint + ", vae " + v.fingerprint + vae_precision +
                   "; one picture job per frame, " +
                   what + rest + (js_.tiling == SRUP_TILING_AREA && !js_.own_tones && t.variant != SRUP_VARIANT_FLASH ? kEvenTones : "") + (settings_.engineNote.empty() ? "" : ", " + settings_.engineNote);
        describe_ = model + "; " + what;
        times_ = {};
        return Status::Success();
    }

    F0Processor::~F0Processor() { DropLookAhead(); }

    void F0Processor::End() { DropLookAhead(); }

    void F0Processor::DropLookAhead()
    {
        if (worker_.joinable()) worker_.join();
        lookAhead_ = false;
        ahead_ = Model{};
    }

    F0Processor::Model F0Processor::RunModel(Frame const& in, std::atomic<bool> const& cancel)
    {
        using Clock = std::chrono::steady_clock;
        auto const t0 = Clock::now();
        Model m;
        Frame const* src = &in;
        Frame resampled;
        if (plan_.resample)
        {
            m.status = ResampleBicubic(in, plan_.resampleWidth, plan_.resampleHeight, resampled);
            if (!m.status) return m;
            src = &resampled;
        }
        auto const t1 = Clock::now();
        m.resample = std::chrono::duration<double>(t1 - t0).count();
        srup_image* img = nullptr;
        srup_status s = srup_image_from_pixels(src->width, src->height, SRUP_FORMAT_RGB8, src->data[0], static_cast<size_t>(src->stride[0]), &img);
        if (s != SRUP_OK) return m.Fail(EngineError(s, "frame"));
        srup_job* job = nullptr;
        s = srup_job_create(img, &js_, &job);
        srup_image_destroy(img);
        if (s != SRUP_OK) return m.Fail(EngineError(s, "job"));
        m.job.reset(job);
        srup_grid g{};
        g.size = sizeof g;
        s = srup_job_get_grid(job, &g);
        if (s != SRUP_OK) return m.Fail(EngineError(s, "grid"));

        // Tiles in grid order, pulled one at a time so that a stop ends the frame after the tiles in progress.
        RunPull pull{&cancel, 0, g.tile_count};
        srup_run_options ro;
        srup_run_options_init(&ro);
        ro.tile_pipeline = settings_.tilePipeline ? 1 : 0;
        ro.user = &pull;
        ro.next_tile = [](void* user, srup_job*) -> int32_t {
            auto* p = static_cast<RunPull*>(user);
            if (p->cancel->load() || p->next >= p->count) return -1;
            return p->next++;
        };
        auto run = [&](srup_engine* engine) {
            srup_status const r = srup_engine_run(engine, job, &ro, nullptr);
            return r == SRUP_OK ? Status::Success() : EngineError(r, "run"); // the message is the running thread's
        };
        Status const ran = call_ ? call_(run) : run(engine_);
        if (!ran) return m.Fail(ran);
        if (srup_job_tiles_done(job) < g.tile_count) return m.Fail(Status::Error(Code::Cancelled, ""));
        m.width = g.output_width;
        m.height = g.output_height;
        m.model = std::chrono::duration<double>(Clock::now() - t1).count();
        return m;
    }

    Status F0Processor::Process(Frame const& in, Frame& out, std::atomic<bool> const& cancel)
    {
        return Process(in, nullptr, out, cancel);
    }

    Status F0Processor::Process(Frame const& in, Frame const* next, Frame& out, std::atomic<bool> const& cancel)
    {
        using Clock = std::chrono::steady_clock;
        auto const t0 = Clock::now();
        // The model's part of this frame: started by the previous call (the look-ahead), or run now. A look-ahead
        // that is not this frame, or did not finish (stopped, an error), is dropped and the frame run again here.
        if (worker_.joinable()) worker_.join();
        Model m;
        if (lookAhead_ && aheadPts_ == in.pts && aheadData_ == in.data[0] && ahead_.status && !cancel.load())
            m = std::move(ahead_);
        lookAhead_ = false;
        ahead_ = Model{};
        double waited = std::chrono::duration<double>(Clock::now() - t0).count();
        if (!m.job)
        {
            m = RunModel(in, cancel);
            if (!m.status) return m.status;
            waited = m.model;
        }

        // The next frame's model part on the GPU, while this one is blended on the CPU. The engine is called from the
        // worker only; this thread uses the finished job, the worker a new one (the C API allows both at once).
        if (next)
        {
            aheadPts_ = next->pts;
            aheadData_ = next->data[0];
            try
            {
                worker_ = std::thread([this, f = *next, &cancel] {
                    try
                    {
                        ahead_ = RunModel(f, cancel);
                    }
                    catch (...) // out of memory, say: the next call runs the frame itself
                    {
                        ahead_ = Model{}.Fail(Status::Error(Code::Engine, "look-ahead"));
                    }
                });
                lookAhead_ = true;
            }
            catch (...) // no thread: no look-ahead
            {
            }
        }

        auto const t2 = Clock::now();
        Frame made;
        made.Allocate(m.width, m.height, PixelFormat::Rgb24);
        srup_blend_options bo;
        srup_blend_options_init(&bo);
        bo.mode = SRUP_BLEND_FINAL;
        bo.layer = SRUP_LAYER_MODEL;
        bo.format = SRUP_FORMAT_RGB8;
        bo.pixels = made.data[0];
        bo.stride = static_cast<size_t>(made.stride[0]);
        const JoinCall join = g_join;
        srup_status s = (join ? join : srup_job_blend)(m.job.get(), &bo, nullptr);
        if (s != SRUP_OK) return EngineError(s, "blend");
        auto const t3 = Clock::now();
        if (made.width != plan_.width || made.height != plan_.height) // not expected: the plan gives the engine's size
        {
            Frame fitted;
            Status r = ResampleBicubic(made, plan_.width, plan_.height, fitted);
            if (!r) return r;
            made = std::move(fitted);
        }
        made.color = in.color;
        out = std::move(made);
        auto const t4 = Clock::now();
        auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        lastSeconds_ = sec(t0, t4);
        ++times_.frames;
        times_.resample += m.resample + sec(t3, t4);
        times_.model += waited; // the time this frame waited for the model (none of a look-ahead's hidden part)
        times_.blend += sec(t2, t3);
        return Status::Success();
    }
}
