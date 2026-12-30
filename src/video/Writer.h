// Encodes frames and writes the output file: the encoder through libavcodec (NVIDIA's h264_nvenc and hevc_nvenc,
// Windows' h264_mf as the CPU fallback), the muxer (MP4 or MKV) writing into memory through custom I/O, and one append
// to the file plus one flush to the device per second of video. Audio, subtitle and attachment packets of the source
// are copied unchanged, in step with the video. Keyframe every two seconds, stream parameters repeated at every
// keyframe, the source's timestamps kept. No temporary file, no two-pass statistics, no frame on disk.
//
// The job (Job.h) drives the writer; the app needs only the encoder settings, ProbeEncoders and ResolveContainer from
// here. The writer is used by one thread; CommittedBytes and Stats may be read from any thread.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "VideoTypes.h"

struct AVPacket;

namespace srup_video
{
    enum class Codec
    {
        H264,
        H265, // NVIDIA encoder only
    };

    enum class Encoder
    {
        Auto,    // NVIDIA when it can be opened, else Windows (H.264 only)
        Nvidia,  // NVENC on the graphics card
        Windows, // Media Foundation's H.264 encoder on the CPU (or a hardware one Windows picks)
    };

    enum class Container
    {
        Auto, // MP4, or MKV when a stream to be copied cannot go into MP4 (ResolveContainer)
        Mp4,
        Mkv,
    };

    // Named quality levels, mapped per encoder and codec to its constant-quality scale so that a level looks alike on
    // each (calibration: plan V6). High matches what the owner judged on the clip test (x264 CRF 18; NVENC H.264
    // cq 20 to 21, H.265 cq 21 at preset P7).
    enum class Quality
    {
        Compact,
        Standard,
        High,
        Maximum,
    };

    struct EncodeSettings
    {
        Codec codec = Codec::H264;
        int32_t bitDepth = 8; // 8, or 10 with H.265 on the NVIDIA encoder (the default when H.265 is chosen)
        Encoder encoder = Encoder::Auto;
        Container container = Container::Auto;
        Quality quality = Quality::High;

        bool operator==(EncodeSettings const& o) const = default;
    };

    // Which encoders open on this machine, found by opening each once on a small picture (about half a second in
    // all; the NVIDIA ones create a short-lived encoder session on the graphics card).
    struct EncoderAvailability
    {
        bool nvidiaH264 = false;
        bool nvidiaH265 = false;
        bool nvidiaH265Main10 = false;
        bool windowsH264 = false;
        std::string detail; // why an encoder is missing, one line each (for the log)
    };
    Status ProbeEncoders(EncoderAvailability& out);

    // ---- What frame sizes the encoders take --------------------------------------------------------------------

    // The largest frame an encoder takes. On this machine (RTX 5090, 2026-12-21): NVENC H.264 at most 4096 x 4096,
    // NVENC H.265 8192 x 8192 (8 and 10 bits alike); the Windows H.264 encoder frames of up to 139,264 macroblocks of
    // 16 x 16 pixels (the H.264 level 6.2 frame size: 8192 x 4352 or 4352 x 8192), with no limit of its own on a side.
    struct FrameSizeLimit
    {
        int32_t maxWidth = 0;       // 0: none of its own
        int32_t maxHeight = 0;
        int64_t maxMacroblocks = 0; // 16 x 16 blocks per frame, each side rounded up; 0: none of its own
        bool asked = false;         // read from the encoder on this machine; false: the table of known limits

        bool Fits(int32_t width, int32_t height) const;
        std::string Text() const; // "4096 x 4096", "139,264 macroblocks of 16 x 16, such as 8192 x 4352"
    };

    // The table: what each encoder is known to take, without asking (no file, no GPU). Auto means NVIDIA.
    FrameSizeLimit KnownFrameSizeLimit(Codec codec, Encoder encoder);
    // Asks the encoder for its limit: NVENC reports its largest width and height (a short encoder session on the
    // graphics card, about 0.1 s, the first time for each codec and bit depth in a process; later calls return the
    // remembered answer). The Windows encoder cannot be asked; its answer is the table (measured as above).
    // Code::EncoderMissing when NVENC cannot be opened at all; `out` then holds the table.
    Status QueryFrameSizeLimit(Codec codec, int32_t bitDepth, Encoder encoder, FrameSizeLimit& out);

    struct SizePolicy
    {
        // H.264 that the chosen encoder cannot hold at this size is encoded with H.265 on the NVIDIA encoder instead
        // (owner, 2026-12-21: "Switch to H.265"), when that can hold it; the user's setting is not changed. This is the
        // one place where the choice is made; false refuses instead (Code::FrameSizeUnsupported).
        bool h265WhenH264TooLarge = true;
        bool askEncoders = true; // false: the table only (no GPU), for showing a size's encoding before a job
        // Which encoders work, when the caller knows (ProbeEncoders, or the app's own probe); null: NVENC is asked
        // (askEncoders) or taken as present, and the Windows encoder as present.
        EncoderAvailability const* availability = nullptr;
        std::string smallerSize = "a smaller size"; // the size way out in the message, such as "2x or Full HD"
    };

    struct SizedEncoding
    {
        EncodeSettings encode;       // what the writer is to use: as asked unless a flag below says otherwise
        bool h265ForSize = false;    // H.265 because the chosen H.264 encoder cannot hold this size
        bool windowsForSize = false; // Auto without H.265 to switch to: the Windows encoder holds what NVIDIA's H.264 cannot
        FrameSizeLimit limit;        // of the encoder that will be used (refused: of the one asked for)
        FrameSizeLimit askedLimit;   // of the encoder the settings chose (the one that could not hold the size)
        std::string note;            // one line when the encoding was changed for the size, empty otherwise:
                                     // "H.265 instead of H.264: the output is 4800 x 2880, the NVIDIA H.264 encoder takes at most 4096 x 4096."
    };

    // Checks a frame size against the encoder the settings name, and decides what to do:
    //  - fits: the settings as asked;
    //  - H.264 (NVIDIA or Auto) that does not fit: H.265 on NVIDIA, 8-bit, container kept, when the policy is on and
    //    NVIDIA's H.265 holds the size; else, on Auto, the Windows encoder when it holds it (Auto's usual fallback);
    //  - else Code::FrameSizeUnsupported, with a message naming the size, the limits that were tried and what remains
    //    (H.265 when it could hold the size but is off, the Windows encoder when the user chose NVIDIA and it fits, a
    //    smaller size).
    // A Windows encoder or H.265 asked explicitly is never switched.
    Status ResolveEncodingForSize(EncodeSettings const& asked, int32_t width, int32_t height, SizePolicy const& policy, SizedEncoding& out);

    // MP4 unless a stream that would be copied (audio, subtitles) cannot be held by MP4; Mp4 and Mkv are kept as asked.
    Container ResolveContainer(Container asked, SourceInfo const& source);
    // ".mp4" or ".mkv"
    wchar_t const* ExtensionFor(Container c);
    // The source streams the writer copies into this container: audio and subtitles it can hold as they are, plus
    // attachments in MKV. Streams it cannot hold are left out (and named in `left`, for a message).
    std::vector<int32_t> StreamsToCopy(SourceInfo const& source, Container c, std::vector<int32_t>* left = nullptr);

    // What the writer did to the disk, counted by its own I/O layer: every write and flush goes through it.
    struct WriterIoStats
    {
        uint64_t writes = 0;       // appends to the file (one per piece, plus the header and the trailer)
        uint64_t flushes = 0;      // flushes to the device (FlushFileBuffers)
        uint64_t bytesWritten = 0; // all bytes handed to the file system, rewrites at the end included
        uint64_t seeks = 0;        // writes not at the end of the file (MP4 finalisation, MKV cues and header)
        uint64_t pieces = 0;       // whole pieces (MP4 fragments or MKV clusters) written
    };

    struct WriterOptions
    {
        std::wstring path;                  // the file written (the job gives the .partial name)
        Container container = Container::Mp4; // resolved: Mp4 or Mkv
        EncodeSettings encode;

        int32_t width = 0;                  // of the frames given to WriteVideo, even
        int32_t height = 0;
        Rational sampleAspect{1, 1};
        ColorInfo color;                    // tags written into the stream (and the conversion's target matrix)
        int32_t rotation = 0;               // display rotation copied from the source (0, 90, 180, 270)
        Rational timeBase;                  // of the frames' timestamps: the source's video time base
        Rational frameRate;                 // average rate, for the encoder's rate control and the keyframe interval

        // Streams to copy and where they come from: the source as the Reader opened it (Info()), with copyStreams
        // as StreamsToCopy gives them. Chapters and the file's metadata are copied from the same file.
        SourceInfo const* source = nullptr;
        std::vector<int32_t> copyStreams;
        std::string note; // goes into the file's comment, after the source's own; "": that alone. The same for a resume (MKV: as long a header)

        double pieceSeconds = 1.0;    // one append and one flush per this much video
        double keyframeSeconds = 2.0; // largest distance between keyframes

        // Resume (Job.h does this): the file exists, ends with its last whole piece and is appended to. MP4 pieces
        // are then plain fragments with frag_discont and the next fragment number; the file stays fragmented.
        bool append = false;
        int32_t nextFragmentIndex = 1;
        // Also for a resume: what the file already holds, as timestamps in the file's own stream time bases (the
        // job reads them from the file's last pieces). Frames for which AlreadyWritten is true are not to be made
        // again; copied packets at or before copiedUpTo[i] (aligned with copyStreams; kNoTimestamp = none) are dropped.
        int64_t videoUpTo = kNoTimestamp;
        std::vector<int64_t> copiedUpTo;
        // MP4 append: each track's edit-list shift as the file's header gives it (PieceScan::trackShift; stream order:
        // the video, then the copies). The muxer starts every track of a discontinuous fragment at the first packet's
        // dts - pts, while the kept header's edit lists were made for the first session's start; the writer offsets
        // each track's timestamps so that the file reads back with the source's timestamps.
        std::vector<int64_t> trackShift;
        // Uninterrupted MP4: written as fragments while running (hybrid_fragmented) and turned into an ordinary MP4
        // by Finish. False after a resume, so the file stays plain fragmented MP4.
        bool finalizeStandard = true;

        // Test aid: force this encoder by FFmpeg's name ("h264_nvenc", "h264_mf", "libx264"...) instead of
        // encode.encoder; empty = by the settings.
        std::string encoderNameOverride;
    };

    class Writer
    {
    public:
        virtual ~Writer() = default;

        // Opens the encoder and the muxer and writes the file's header (MP4: delayed until the first piece, as AC-3
        // and some other codecs require). Code::EncoderMissing when the asked encoder cannot be opened (Encoder::Auto
        // falls back to Windows first).
        static Status Open(WriterOptions const& options, std::unique_ptr<Writer>& out);

        // One frame, in any PixelFormat (converted to the encoder's format here), at the size given in the options,
        // pts in options.timeBase and strictly increasing.
        virtual Status WriteVideo(Frame const& frame) = 0;
        // One packet of a stream listed in copyStreams, as the Reader's PacketFn hands it; held back until the video
        // has reached its time, so the file stays interleaved.
        virtual Status CopyPacket(AVPacket const* packet, int32_t sourceStream) = 0;

        // Drains the encoder, writes everything as whole pieces, finalises the file (MP4 with finalizeStandard: an
        // ordinary MP4; MKV: cues and duration) and closes it.
        virtual Status Finish() = 0;
        // Pause or quit: drains the encoder, writes everything held as whole pieces and closes the file without
        // finalising it, so that a resume can append. The frames given so far are all in the file afterwards.
        virtual Status Suspend() = 0;

        // Bytes from the start of the file that are on disk and flushed, ending with a whole piece: what a reader of the
        // growing file may read. Any thread.
        virtual uint64_t CommittedBytes() const = 0;
        virtual WriterIoStats Stats() const = 0; // any thread
        virtual std::string EncoderName() const = 0; // FFmpeg's name of the encoder opened ("h264_nvenc")
        // The streams of copyStreams that are in the file. In MP4 an (E-)AC-3 track without any sound is left out.
        virtual std::vector<int32_t> CopiedStreams() const = 0;
        virtual int64_t LastVideoPts() const = 0; // of the last frame in a written piece; kNoTimestamp before
        // Resume: whether the file already holds the frame with this source timestamp (options.videoUpTo).
        virtual bool AlreadyWritten(int64_t sourcePts) const = 0;
        // Resume: whether this stream was given a packet again that the file already holds: then none after it is missing.
        virtual bool Joined(int32_t sourceStream) const = 0;
    };
}
