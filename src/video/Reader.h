// Reads a video file frame by frame on the CPU (libavformat, libavcodec, libavfilter's bwdif, libswscale): every
// frame once, in presentation order, with its timestamp in the source's own time base; variable frame rate kept.
// Seeking is exact: to the keyframe before the wanted time, then decoding forward, so a frame reached by a seek has the
// same pixels as the same frame reached by decoding from the start.
//
// What the GUI player uses: Open (with readableLength for the output file that is still being written), Info, Next,
// Seek (SeekMode::Shown for "the frame on screen at this time"), frames as host buffers (Bgra32 for a Direct3D
// texture). One Reader is used by one thread at a time; several Readers on the same or different files are independent.
// The FFmpeg DLLs are loaded by the first Open (FFmpegRuntime.h).
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "VideoTypes.h"

struct AVPacket; // FFmpeg's; only the writer's packet copy (PacketFn) sees it

namespace srup_video
{
    enum class Deinterlace
    {
        Auto,   // when the container's field order or the first decoded frame says the source is interlaced
        Off,    // never; interlaced frames are handed out woven, as decoded
        Always, // every frame, whatever the flags say
    };

    enum class SeekMode
    {
        Shown,     // the frame on screen at the wanted time: the last frame whose pts <= target (the first frame if the
                   // target is earlier than it); what the player's seek and frame step use
        AtOrAfter, // the first frame whose pts >= target; what resume uses (target = last written pts + 1)
        Exact,     // the frame whose pts == target; Code::NotFound if there is none
    };

    // Called for each packet of a stream listed in ReaderOptions::copyStreams, in file order, while Next or Seek read
    // the file; the packet is valid during the call only. Used by the job to copy audio, subtitles and attachments
    // into the output; the player does not need it. After a Seek, packets resume from the seek point (the keyframe
    // before the target), so earlier ones are given again: the receiver drops what it already has, by timestamp.
    using PacketFn = std::function<void(AVPacket const* packet, int32_t sourceStream)>;

    struct ReaderOptions
    {
        // The format of the frames handed out. Converted from the decoder's format with the source's colour matrix
        // and range (BT.601 below 720 lines when the file does not say; BT.709 from 720 lines); RGB formats come out
        // full range. Yuv420p, Yuv420p10, Nv12 and P010 keep the source's matrix and range (Frame::color says which).
        PixelFormat format = PixelFormat::Rgb24;
        Deinterlace deinterlace = Deinterlace::Auto;
        int32_t threads = 0; // decoder threads; 0 = as many as FFmpeg chooses

        // For a job, which must not lose frames: AV1 is decoded one frame at a time. With several at once, a damaged
        // packet also costs intact frames long after it. It is about a third as fast, so the player leaves it off.
        bool oneFrameAtATime = false;

        // For a file that is still being written (the job's output, for the player): returns how many bytes from the
        // start may be read now (Job::Progress().committedBytes). Reads never go past it; when the readable part is
        // used up, Next returns Code::NotYet and can be called again later, when the length has grown. Every frame of
        // the readable part is handed out before NotYet (with deinterlacing, all but the last, which needs the next
        // one); a file being written therefore never ends with EndOfStream: the caller knows from the job when it is
        // finished. Null = the file is complete. Called from the reading thread only; it must be cheap and
        // thread-safe on the caller's side.
        std::function<uint64_t()> readableLength;

        std::vector<int32_t> copyStreams; // source stream indexes whose packets go to onPacket
        PacketFn onPacket;
    };

    class Reader
    {
    public:
        virtual ~Reader() = default;

        // Opens the file, picks the video stream (the default, else the first), reads the stream facts and, with
        // Deinterlace::Auto, decodes the first frame to decide on deinterlacing. Code::Unsupported for a file with
        // no video stream, a video codec the build cannot decode, or a picture larger than 8192 x 8192.
        static Status Open(std::wstring const& path, ReaderOptions const& options, std::unique_ptr<Reader>& out);

        virtual SourceInfo const& Info() const = 0;

        // The next frame in presentation order. Code::EndOfStream after the last one; Code::NotYet when a file still
        // being written has no more readable data yet (call again later). A decode error inside the stream skips the
        // damaged frames as FFmpeg does and is logged; it is returned only when nothing more can be decoded.
        // Code::Unsupported when the timestamps start again partway (files joined end to end), instead of a silent end.
        virtual Status Next(Frame& out) = 0;

        // Moves to a frame by timestamp (in Info().timeBase) and returns it in `out`; the following Next returns the
        // frame after it. The frame returned is identical, pixel for pixel, to the one decoding from the start gives
        // (for a deinterlaced source too: the frames the filter needs before the target are decoded as well).
        virtual Status Seek(int64_t pts, SeekMode mode, Frame& out) = 0;
        Status SeekSeconds(double seconds, SeekMode mode, Frame& out); // seconds from the start of the time line (pts 0)

        // Timestamp of the last frame handed out by Next or Seek; kNoTimestamp before the first.
        virtual int64_t LastPts() const = 0;
    };

    // Quick look at a file without decoding a frame (for the queue and the Open dialog): the stream facts as the
    // container gives them. deinterlaced is not decided here; frameCountEstimate is an estimate.
    Status Probe(std::wstring const& path, SourceInfo& out);

    // Whether a file name has an extension the reader is meant for (".mp4", ".mkv", ".avi", ".mov", ".m2ts", ".ts",
    // ".mpg", ".mpeg", ".vob", ".wmv", ".webm", ".m4v", ".flv", ".dv", ".3gp"), case ignored. A hint for the Open
    // filter only: whether a file is a video is decided by Probe.
    bool HasVideoExtension(std::wstring const& path);
}
