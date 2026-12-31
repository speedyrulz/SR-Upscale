// F0: the frame function of video mode through the engine's C API (include/srup.h), one frame at a time as one
// picture job. Exact 2x and 4x run the engine at scale 2 or 4 with a Creativity preset; every other ratio (HD, Full
// HD, a source with non-square pixels) is resampled on the CPU to the output size and run at scale 1 with the
// timestep the ratio calls for (Modes.h), snapped to the nearest value baked into the model file.
//
// Not part of the srup_video library, which does not depend on the engine: the CMake target srup_video_f0 compiles
// this file into each program that uses it, with that program's way of linking the engine (the static library or
// srupengine.dll); a project outside CMake adds F0Processor.cpp itself.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>

#include "srup.h"
#include "video/Job.h"
#include "video/Modes.h"

namespace srup_video
{
// Joins the tiles of a frame: srup_job_blend, or what the application and the command line put here (src/app/TileJoin.h).
using JoinCall = srup_status (*)(const srup_job*, const srup_blend_options*, srup_cancel*);
inline std::atomic<JoinCall> g_join{nullptr};

    struct F0Settings
    {
        int32_t creativity = 4; // 0..8
        // The tiles of a frame: always tiles, with Flash too (SRUP_TILING_AREA, or a plan of earlier versions).
        srup_tiling tiling = SRUP_TILING_AREA;
        double overlap = 0.10;
        bool ownTones = false; // srup_job_settings.own_tones: for a job from before the tiles were given the frame's brightness
        // The Creativity presets at x1, x2 and x4 and the values baked into the transformer file (srup_get_timesteps).
        // The scale-1 route (HD, Full HD, anamorphic sources) needs them; without them only exact 2x and 4x run.
        TimestepTable timesteps;
        // What else shapes the pixels and the job's identity should name (for example "INT8 path fused").
        std::string engineNote;
        // srup_run_options.tile_pipeline: the same pixels either way (not part of the identity)
        bool tilePipeline = true;
    };

    // The tiles a job was started with, read from its identity (F0Processor::Begin), so that it goes on with them.
    void TilesOfIdentity(std::string const& identity, F0Settings& settings);

    // Seconds spent, summed over the frames made since Begin.
    struct F0Times
    {
        int64_t frames = 0;
        double resample = 0; // the CPU resample to the engine's input size (scale-1 route), and back if needed
        double model = 0;    // the picture job (the copy into the engine, encoder, transformer and decoder per tile), as
                             // long as the frame waited for it: a look-ahead's GPU work during the previous blend is not counted
        double blend = 0;    // the tiles blended into the frame
    };

    class F0Processor final : public FrameProcessor
    {
    public:
        // How a frame's run reaches the engine: `run` called with it, its status returned. Empty: directly, on the
        // calling thread. The app passes its own, which runs `run` on its engine thread in turn with its other work.
        using EngineCall = std::function<Status(std::function<Status(srup_engine*)> const& run)>;

        // The engine stays the caller's: loaded before, destroyed after. Begin calls it on the calling thread; the frames'
        // runs go through `call`, from the thread that runs the job or, for the look-ahead, from one worker thread of
        // this processor, one run at a time. The rest of a frame (resample, picture job, blend) needs no engine.
        F0Processor(srup_engine* engine, F0Settings settings, EngineCall call = {});
        ~F0Processor() override;

        Status Begin(SourceInfo const& source, OutputPlan const& plan, std::string& identity) override;
        Status Process(Frame const& in, Frame& out, std::atomic<bool> const& cancel) override;
        // With the next frame: its model part (resample, picture job, run on the GPU) starts on a worker thread while
        // this frame is blended on the CPU, and the next call takes it over. The bits are those of Process(in, out).
        bool WantsNextFrame() const override { return true; }
        Status Process(Frame const& in, Frame const* next, Frame& out, std::atomic<bool> const& cancel) override;
        void End() override;

        // The route chosen by the last Begin, in words.
        std::string Describe() const { return describe_; }
        // Seconds the last frame took (resample, job, run, blend).
        double LastFrameSeconds() const { return lastSeconds_; }
        F0Times Times() const { return times_; }

    private:
        struct Model
        {
            Status status = Status::Success();
            std::unique_ptr<srup_job, srup_status (*)(srup_job*)> job{nullptr, srup_job_destroy};
            int32_t width = 0, height = 0; // the job's output size
            double resample = 0, model = 0;
            Model&& Fail(Status s)
            {
                status = std::move(s);
                job.reset();
                return std::move(*this);
            }
        };
        Model RunModel(Frame const& in, std::atomic<bool> const& cancel);
        void DropLookAhead();

        srup_engine* engine_;
        F0Settings settings_;
        EngineCall call_;
        OutputPlan plan_;
        srup_job_settings js_{};
        std::string describe_;
        double lastSeconds_ = 0;
        F0Times times_;
        // the look-ahead: the next frame's model part, on worker_ until joined
        std::thread worker_;
        bool lookAhead_ = false;
        int64_t aheadPts_ = 0;
        uint8_t const* aheadData_ = nullptr; // the frame's pixels (the worker's copy of the frame keeps them alive)
        Model ahead_;
    };
}
