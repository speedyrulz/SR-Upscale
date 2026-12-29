// A video job: read the source, make every frame through a frame function, encode and write, resumable after Pause,
// after Stop and after a crash. What a queue needs: create or resume a job, Run it on a worker thread, Pause, Stop and
// Progress from any thread, the list of unfinished jobs at start, and the one-time rewrite of a finished fragmented MP4.
//
// On disk during a job, beside the final output path `<out>` (for example D:\films\clip.mp4):
// - `<out>.srjob`: written once when the job is created (source identity, output plan, frame function identity, encode
//   settings), never rewritten during the run, deleted when the job is finished. The position is read from the output.
// - `<name>.partial.<ext>` (clip.partial.mp4): the output while it is being made, renamed to `<out>` at the end.
// - the list of unfinished jobs, a small text file in a folder the caller names (UnfinishedListFolder), holding the
//   paths of the .srjob files; written when a job is created and when it ends.
// Nothing else: no frames, no temporary files.
//
// Resume: check the source is the same file and the frame function gives the same identity, find the last whole
// fragment (MP4) or cluster (MKV) in the partial output, truncate after it, read the last video timestamp and the last
// timestamp of each copied stream, seek the source to the frame after it, open a new encoder (its first frame is a
// keyframe) and append. From the first resume on, an MP4 stays plain fragmented; when such a job is 100 % finished the
// app may offer RewriteAsStandardMp4.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "Modes.h"
#include "Writer.h"

namespace srup_video
{
    // The "make this frame" function. The job owns the reading, writing and timing; this makes one output frame from
    // one source frame, and depends on nothing but that frame and what Begin was given (no state from frame to frame:
    // that is what makes a resumed frame identical to the frame an uninterrupted run makes).
    class FrameProcessor
    {
    public:
        virtual ~FrameProcessor() = default;

        // Once per Run session (a new job or a resume), before the first frame. `identity` receives one or more lines of
        // text naming everything that shapes the pixels (model fingerprints, timestep, creativity, route); the job file
        // stores it at creation and a resume refuses to go on if it differs.
        virtual Status Begin(SourceInfo const& source, OutputPlan const& plan, std::string& identity) = 0;

        // The format the source frames are to come in (the reader converts to it).
        virtual PixelFormat InputFormat() const { return PixelFormat::Rgb24; }

        // One frame: `out` is plan.width x plan.height in any PixelFormat (Rgb24 for today's engine). Timing fields
        // of `out` are ignored; the job gives it `in`'s timestamp. Poll `cancel` in long work and return
        // Code::Cancelled when it is set.
        virtual Status Process(Frame const& in, Frame& out, std::atomic<bool> const& cancel) = 0;

        // Look-ahead: a processor that answers true is given, with each frame, the frame the next call will bring (null
        // at the end of the source), to start on it while it finishes this one. The result for `in` must be what
        // Process(in, out, cancel) gives. `next` is valid during the call; a frame's pixels are shared, so a copy of
        // the Frame keeps them. The next call may bring another frame (after an error, say): the work is then dropped.
        virtual bool WantsNextFrame() const { return false; }
        virtual Status Process(Frame const& in, Frame const* next, Frame& out, std::atomic<bool> const& cancel)
        {
            (void)next;
            return Process(in, out, cancel);
        }

        virtual void End() {}
    };

    // JobSpec::note of a job whose frames F0 makes (F0Processor.h): other programs show it as the file's comment.
    inline constexpr char kAiNote[] = "Upscaled with AI by SR Upscale";

    struct JobSpec
    {
        std::wstring source;
        std::wstring output;   // final path, with the extension of the container (ExtensionFor); the folder must exist
        OutputMode mode = OutputMode::Hd;
        EncodeSettings encode; // encode.container Auto is resolved at creation and stored resolved
        bool copyAudio = true; // audio, subtitles, attachments and chapters, as StreamsToCopy allows
        std::wstring unfinishedListFolder; // where the list of unfinished jobs is kept; empty = no list
        bool overwrite = false; // replace an existing output file at the end (else creation fails if it exists)
        std::string encoderNameOverride; // test aid (WriterOptions::encoderNameOverride); stored in the job file
        std::string note;       // WriterOptions::note; stored in the job file: a job of an earlier version has none, and goes on without if some of its file is there
        // What to do when the encoder cannot take the output's size (ResolveEncodingForSize); not checked with an
        // encoderNameOverride. The settings as resolved are stored in the job file.
        SizePolicy sizePolicy;
    };

    // What a job file says, plus how far the output has got: for the queue to show a paused job at start.
    struct JobDescription
    {
        std::wstring jobFile;     // <out>.srjob
        JobSpec spec;             // as created (container resolved)
        std::wstring partialPath; // <name>.partial.<ext>
        SourceInfo source;        // as recorded at creation (path, size, stream facts)
        OutputPlan plan;
        std::string processorIdentity;
        std::string encoderName;  // FFmpeg's name of the encoder the job was started with
        bool h265ForSize = false;    // the encoding was changed at creation because of the size (SizedEncoding);
        bool windowsForSize = false; // spec.encode holds what it was changed to, so a resume keeps it
        std::string encodingNote;    // SizedEncoding::note and a sound track left out, for the job's details; empty when nothing was changed
        // From the partial output, without changing it (InspectJob): the last whole piece's end
        int64_t lastPts = kNoTimestamp; // last video timestamp in a whole piece, in source.timeBase
        double secondsDone = 0.0;
        int64_t framesDone = 0;   // whole pieces' frames
        bool resumedBefore = false; // the output already holds a join: it will end plain fragmented
    };

    // Where the time of this session went, summed over the frames made (wall clock on the running thread).
    struct JobTimes
    {
        int64_t frames = 0;
        double read = 0;    // the reader: demux, decode, conversion to the processor's format (copied packets included)
        double process = 0; // the frame function
        double write = 0;   // the writer: handing the frame to the encoder, muxing, the piece's write and flush
    };

    struct JobProgress
    {
        int64_t framesDone = 0;       // frames written into whole pieces of the file and those in hand
        int64_t framesTotal = 0;      // estimate until the source's end is reached
        double secondsDone = 0.0;     // video time reached (last frame's pts - start)
        double secondsTotal = 0.0;
        double framesPerSecond = 0.0; // over the last 30 frames of this session
        int64_t lastPts = kNoTimestamp; // last frame made, in the source's time base
        uint64_t committedBytes = 0;  // the output may be read up to here (ReaderOptions::readableLength)
        int64_t committedPts = kNoTimestamp; // source time base: the last frame that part holds (kNoTimestamp: none)
        std::wstring outputPath;      // the file being written (the .partial name; the final name once Finished)
        bool interrupted = false;     // resumed at least once: ends plain fragmented (offer the rewrite at 100 %)
        bool finished = false;
        WriterIoStats io;
        std::string encoderName;
        JobTimes times;
    };

    // Called on the running thread after each frame is made, with the source frame and the made frame (for a live
    // preview); both stay valid as long as a copy is kept. Keep it short: the next frame waits for it.
    using FrameMadeFn = std::function<void(Frame const& source, Frame const& made, JobProgress const& progress)>;

    class Job
    {
    public:
        virtual ~Job() = default;

        // A new job: opens the source, plans the output, resolves container and encoder, writes the job file and adds
        // it to the unfinished list. Nothing is encoded yet. The processor must outlive the job.
        static Status Create(JobSpec const& spec, FrameProcessor& processor, std::unique_ptr<Job>& out);
        // An unfinished job from its job file: checks the source (Code::SourceChanged), repairs the output's tail
        // (truncation after the last whole piece) and positions everything at the next frame; the processor's
        // identity is checked by the first Run (Code::CannotResume on a difference).
        static Status Resume(std::wstring const& jobFile, FrameProcessor& processor, std::unique_ptr<Job>& out);

        // Makes frames until the end (Code::Ok: the output is renamed to its final name, the job file deleted and
        // the job removed from the list), until Pause (Code::Paused: everything kept in memory; Run again continues
        // with nothing lost), until Stop (Code::Stopped: the encoder is drained, everything written as whole pieces,
        // the file closed; the job is resumable from its job file and this object can only be destroyed) or until an
        // error (the file keeps its last whole piece; the job is resumable). Blocks; call from one worker thread.
        virtual Status Run(FrameMadeFn const& onFrame = {}) = 0;

        virtual void RequestPause() = 0; // any thread; takes effect after the frame in hand
        virtual void RequestStop() = 0;  // any thread; also cancels the frame in hand through the processor's flag
        virtual JobProgress Progress() const = 0; // any thread

        virtual JobDescription const& Description() const = 0;
    };

    // The job file of an output path: output + L".srjob".
    // A plan against the encoder the settings name: ResolveEncodingForSize at the plan's size, the smaller sizes to
    // offer named after the plan's mode (4x: "2x or Full HD"; 2x: "Full HD or HD"). For the app when a size is chosen
    // (with policy.askEncoders false to stay off the GPU) and for Job::Create.
    Status CheckOutputSize(OutputPlan const& plan, EncodeSettings const& asked, SizePolicy policy, SizedEncoding& out);

    std::wstring JobFileFor(std::wstring const& output);
    // The message of a resume refused because the frame function's identity differs (exposed for tests).
    std::string IdentityDifference(std::string const& started, std::string const& now);
    // The working name: "<dir>\<stem>.partial<ext>".
    std::wstring PartialPathFor(std::wstring const& output);

    // Reads a job file and inspects the partial output without changing either (for the queue at start).
    Status InspectJob(std::wstring const& jobFile, JobDescription& out);
    // Gives up an unfinished job: deletes its job file, removes it from the list, and deletes the partial output when
    // deleteOutput is set (else it is left as it is: a playable fragmented file).
    Status DiscardJob(std::wstring const& jobFile, bool deleteOutput, std::wstring const& unfinishedListFolder);

    // The job files listed as unfinished in that folder, in the order they were created; entries whose job file no
    // longer exists are left out (and dropped from the list).
    std::vector<std::wstring> ListUnfinishedJobs(std::wstring const& unfinishedListFolder);

    // Rewrites a fragmented MP4 (a finished job that was interrupted along the way) as an ordinary MP4 by copying
    // the packets, no re-encoding: written to "<path>.rewrite.mp4" beside it, which then replaces `path`. One extra
    // write of the file's size. `progress` gets 0..1 and may return false to cancel (the copy is deleted).
    Status RewriteAsStandardMp4(std::wstring const& path, std::function<bool(double)> const& progress = {});
}
