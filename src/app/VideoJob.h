// What the queue needs of a video job (video plan, work package A1): read a source's facts, plan the output size of a
// mode, create or resume a job, run it with Pause, Continue and Stop, read its progress, list the unfinished jobs at
// start, give one up, and rewrite a finished fragmented MP4. Plain C++ with no WinRT or FFmpeg header.
//
// Shaped after the video module's Job.h: a job is a job file "<out>.srjob" plus the output being made,
// "<stem>.partial<ext>", renamed to "<out>" at the end; nothing else is kept on disk. Pause keeps everything in
// memory; Stop writes what is in hand as whole pieces and leaves the job resumable from its job file, as a crash does
// with the last whole piece. The adapter to the module (a later step) wraps srup_video::Job on a thread of its own;
// FakeVideo.h is the test implementation.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "FrameSource.h"
#include "Settings.h"
#include "VideoOptions.h"

namespace srup_app
{
    // The facts about a source the app uses (the module's SourceInfo, in part).
    struct VideoFacts
    {
        std::wstring path;
        int32_t width = 0;  // size as shown: the stored size, turned for a source shown turned (`rotation`)
        int32_t height = 0;
        int32_t rotation = 0; // clockwise turn the container asks for: 0, 90, 180, 270 (QuarterTurn)
        double displayAspect = 0; // 0: width / height
        double frameRate = 0;
        bool variableFrameRate = false;
        double durationSeconds = 0;
        int64_t frameCount = 0; // estimate
        bool hasAudio = false;
        int64_t startMicroseconds = 0; // the source's time origin: a job's output starts there on the source's time line
        SourceStreams streams;  // what an MP4 cannot hold (VideoOptions.h: ResolveVideo)
    };

    struct VideoJobSpec
    {
        std::wstring source;
        std::wstring output; // final path, with the container's extension
        VideoMode mode = VideoMode::FullHd;
        ResolvedVideo encode;
        bool copyAudio = true;
        bool overwrite = false;
        // The model's settings for the frames (as for pictures); a job continued later keeps those it was started with.
        int32_t creativity = 4;
        double overlap = 0.10;
    };

    // What a job file says, and how far its output has got (for the queue at start).
    struct VideoJobInfo
    {
        std::wstring jobFile;
        std::wstring partialPath;
        VideoJobSpec spec;
        VideoFacts source;
        int32_t outWidth = 0;
        int32_t outHeight = 0;
        int64_t framesDone = 0;     // whole pieces' frames in the output
        bool resumedBefore = false; // the output already holds a join: it ends fragmented
        std::string frameFunction;  // what makes the frames, as the job file names it (model fingerprints, route)
        // The encoding was changed for the output's size when the job was made (spec.encode holds what it uses):
        // H.265, or the Windows encoder, because the chosen H.264 encoder cannot hold the size. The module's line.
        bool h265ForSize = false;
        bool windowsForSize = false;
        std::string encodingNote;
    };

    // How a job started now at a size would be written (the video module's CheckOutputSize, from its table of encoder
    // limits: no GPU): the settings as resolved; H.265 (or, on Automatic, the Windows encoder) when the chosen H.264
    // encoder cannot hold the size (the owner's decision, 2026-12-21: for that video only, the setting unchanged);
    // refused when nothing can.
    struct VideoSizeCheck
    {
        bool ok = true;           // false: refused; `refusal` says the size, the limits and what to choose
        ResolvedVideo encode;     // what the job will use
        bool h265ForSize = false;
        bool windowsForSize = false;
        std::string note;         // UTF-8, the module's line when the encoding is changed, else empty
        std::string refusal;      // UTF-8, the module's message when refused
    };

    // The model a frame function's identity names. F0's reads "F0 with the Flash model (INT8 ConvRot): transformer
    // sha256:..., vae sha256:...; ...": fingerprint "sha256:...", headline "the Flash model (INT8 ConvRot)" (empty
    // for an identity written before the headline existed). Neither for a frame function without a model.
    struct FrameFunctionModel
    {
        std::string fingerprint; // the transformer file's, as srup_file_info::fingerprint gives it
        std::string headline;
        int32_t creativity = -1; // "Creativity N" in the identity; -1 when it does not say
        // The VAE's precision, "fp16" or "bf16": the identity names it after the VAE's fingerprint ("(fp16 VAE)") when
        // it is not BF16, the only one before the FP16 VAE. Empty when the model is not known.
        std::string vaePrecision;
        bool ownTones = false; // begun before the tiles got the frame's broad brightness (srup_job_settings.own_tones)
        bool Known() const { return !fingerprint.empty(); }
    };
    FrameFunctionModel ModelOfFrameFunction(std::string const& identity);
    // A still of a video upscaled as the video's job would make that frame (plan F0): the engine's input (the frame,
    // resampled where the route needs it), the engine's scale, and at scale 1 the timestep (0: the scale's preset).
    struct VideoStillPlan
    {
        int32_t scale = 2;
        float timestep = 0;
        int32_t width = 0, height = 0;
        std::vector<uint8_t> rgb; // width x height, RGB8, rows packed
    };

    // The key the measured speed is kept under: the transformer's fingerprint, or "stand-in" without a model.
    std::string SpeedKeyOf(std::string const& identity);

    // A source shown turned (a phone video held upright: the container asks for a clockwise turn of 90, 180 or 270
    // degrees) is shown, sized and stilled upright in the app; the files keep their stored pixels and the turn.
    inline bool QuarterTurn(int32_t rotation) { return rotation == 90 || rotation == 270; }
    // Turns `width` x `height` pixels of `bytesPerPixel` clockwise by `rotation` (0, 90, 180, 270; anything else is
    // taken as 0) into `dst`, which holds the turned size (height x width for a quarter turn).
    void TurnPixels(uint8_t const* src, int32_t width, int32_t height, size_t srcStride, int32_t bytesPerPixel, int32_t rotation,
                    uint8_t* dst, size_t dstStride);

    // Why a job failed, where the window words it itself; Other: Error() as the video module put it.
    enum class VideoJobProblem
    {
        None,
        NoModel,      // the frames need the model and none is loaded
        ModelChanged, // the model was changed or ejected while the job ran
        OtherModel,   // the job was started with another model (or other settings) than the one loaded
        Other,
    };

    enum class VideoJobState
    {
        Ready,    // created or resumed, not started
        Running,
        Paused,   // in memory: Start continues with nothing lost
        Stopped,  // written as whole pieces and closed: resumable from the job file only (this object is done)
        Finished, // the output has its final name, the job file is gone
        Failed,   // Error() says why; the output keeps its last whole piece and the job is resumable
    };

    struct VideoJobProgress
    {
        int64_t framesDone = 0;  // made, written or in hand
        int64_t framesTotal = 0; // estimate until the source's end is reached
        double secondsDone = 0;
        double secondsTotal = 0;
        double framesPerSecond = 0; // over the last frames of this session (0 at first)
        std::wstring outputPath;    // the .partial file, the final name once Finished
        bool interrupted = false;   // resumed at least once
        bool finished = false;
    };

    // The seconds still to go at the measured speed; negative when there is no speed yet.
    double VideoSecondsLeft(VideoJobProgress const& p);

    class VideoJob
    {
    public:
        virtual ~VideoJob() = default;
        // Makes frames on the job's own thread: begins, or continues after Pause. Returns at once.
        virtual void Start() = 0;
        // Pauses after the frame in hand; everything stays in memory.
        virtual void Pause() = 0;
        // Writes what is in hand as whole pieces and closes the output (State becomes Stopped): the job goes on later
        // from its job file (VideoBackend::Resume). Returns at once; Wait for it.
        virtual void Stop() = 0;
        // Waits up to `seconds` for the job's thread to be idle (Paused, Stopped, Finished, Failed). True when it is.
        virtual bool Wait(double seconds) = 0;

        virtual VideoJobState State() const = 0;
        virtual VideoJobProgress Progress() const = 0;
        virtual VideoJobInfo const& Info() const = 0;
        virtual std::string Error() const = 0; // UTF-8, when Failed
        virtual VideoJobProblem Problem() const = 0;

        // The output as far as it may be read now (for the player's "after" side); grows while the job runs.
        virtual std::shared_ptr<FrameSource> OpenOutput() = 0;
    };

    class VideoBackend
    {
    public:
        virtual ~VideoBackend() = default;

        // Jobs need the model loaded (the real frame function); the fake does not.
        virtual bool NeedsModel() const = 0;

        // Reads a file's facts. False (and `error`, UTF-8) when it is not a video the reader opens.
        virtual bool Probe(std::wstring const& path, VideoFacts& out, std::string& error) = 0;
        // The output size of `mode` for a source (the module's PlanOutput). False when the mode cannot make it, with the
        // reason in `why` (UTF-8) when given.
        virtual bool PlanSize(VideoFacts const& source, VideoMode mode, int32_t& width, int32_t& height, std::string* why = nullptr) = 0;
        // How a job of `mode` would be written with `encode` (ResolveVideo's answer for the settings). No GPU.
        virtual VideoSizeCheck CheckSize(VideoFacts const& source, VideoMode mode, ResolvedVideo const& encode) = 0;
        // The encoders that work here; probed once, by the first call (it loads the encoders: not at start).
        virtual EncoderSupport Encoders() = 0;
        // Frames per second expected for such a job before it runs, from the frames this session has measured with
        // `model` (the chosen transformer's fingerprint; the backends without a model ignore it). 0: no estimate.
        virtual double EstimatedFramesPerSecond(VideoFacts const& source, int32_t outWidth, int32_t outHeight, std::string const& model) = 0;

        // The engine's job for a still of the video (`bgra`, the source frame shown) at `mode`, with the timesteps of
        // `transformer`. False where the backend has no plan of its own (the still is then a picture job). Any thread.
        virtual bool PrepareStill(VideoFacts const& source, VideoMode mode, int32_t creativity, std::wstring const& transformer,
                                  uint8_t const* bgra, int32_t width, int32_t height, size_t stride, VideoStillPlan& out, std::string& error) = 0;

        // The source's frames, for the player.
        virtual std::shared_ptr<FrameSource> OpenSource(std::wstring const& path, std::string& error) = 0;
        // A finished output, for the player.
        virtual std::shared_ptr<FrameSource> OpenFinished(std::wstring const& path, int64_t originMicroseconds, std::string& error) = 0;
        // The output of an unfinished job that is not running (as far as InspectJob found it whole).
        virtual std::shared_ptr<FrameSource> OpenUnfinished(VideoJobInfo const& job, std::string& error) = 0;

        // Creating a job starts its frame function (the model's needs the engine's thread): call them off the UI thread.
        // On failure `problem`, when given, says what the window can word itself (VideoJobProblem).
        virtual std::unique_ptr<VideoJob> Create(VideoJobSpec const& spec, std::string& error, VideoJobProblem* problem = nullptr) = 0;
        virtual std::unique_ptr<VideoJob> Resume(std::wstring const& jobFile, std::string& error, VideoJobProblem* problem = nullptr) = 0;
        // Reads a job file and looks at its output without changing either.
        virtual bool Inspect(std::wstring const& jobFile, VideoJobInfo& out, std::string& error) = 0;
        // The unfinished jobs' files, oldest first.
        virtual std::vector<std::wstring> ListUnfinished() = 0;
        // Gives up an unfinished job: its job file goes, and its output too when `deleteOutput`.
        virtual bool Discard(std::wstring const& jobFile, bool deleteOutput, std::string& error) = 0;
        // Rewrites a fragmented MP4 as an ordinary one (packets copied, no re-encoding). `progress` gets 0..1 and may
        // return false to cancel.
        virtual bool RewriteAsStandardMp4(std::wstring const& path, std::function<bool(double)> const& progress, std::string& error) = 0;
    };

    // "<out>.srjob" and "<dir>\<stem>.partial<ext>", as the video module names them.
    std::wstring VideoJobFileFor(std::wstring const& output);
    std::wstring VideoPartialPathFor(std::wstring const& output);
    // "hd", "fullhd", "2x", "4x" and back (the module's ModeName).
    char const* VideoModeName(VideoMode mode);
    bool ParseVideoMode(std::string const& name, VideoMode& out);
}
