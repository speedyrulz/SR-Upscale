// The reader in three stages:
//   decoded  - packets from the demuxer into the decoder; frames out in presentation order with their pts (the
//              frame's pts, else FFmpeg's best-effort timestamp); a frame whose timestamp does not move forward is
//              dropped, so every timestamp is handed out once and in order. After a seek this stage also checks that
//              decoding started early enough for the frame asked for to be exact (the gate, below).
//   output   - the decoded frames, or the frames out of bwdif (send_frame mode: one frame out per frame in, same pts).
//   frame    - swscale into the asked-for format, as a Frame.
//
// Exact seeking. A frame reached by a seek must have the pixels the same frame has when decoding from the start. The
// demuxer is moved to the keyframe at or before a timestamp somewhat earlier than the target; decoded frames are
// dropped until the first one the decoder marks as a keyframe (frames shown before it, such as the leading B-frames of
// an open GOP, may refer to pictures before the seek point). The seek is good when enough frames are decoded before
// the target: none when the target itself is a frame, one when the target falls between frames (the frame shown at it
// is the one before), two when deinterlacing (bwdif reads the frame before and after the one it makes). When not, the
// seek is made again further back, doubling the distance; after a few tries, or before the first frame, the file is
// opened again and decoded from the start, which is exact by definition.
#include "Reader.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cwctype>
#include <deque>

#include "FFmpegRuntime.h"
#include "Internal.h"

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/display.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace srup_video
{
    using detail::AvErrorText;
    using detail::Demuxer;
    using detail::FileNameUtf8;
    using detail::Utf8;

    namespace
    {
        constexpr int32_t kMaxSide = 8192;
        constexpr int kSeekTries = 8;
        constexpr int kDamagedMost = 1000; // decoding errors with no frame between them: give up (a keyframe should have come)
        constexpr int kBehindMost = 25; // this many frames in a row behind the ones before: no longer a few bad timestamps

        Rational ToRational(AVRational r) { return {r.num, r.den}; }
        bool ValidQ(AVRational r) { return r.num > 0 && r.den > 0; }

        AVPixelFormat AvFormatOf(PixelFormat f)
        {
            switch (f)
            {
            case PixelFormat::Rgb24: return AV_PIX_FMT_RGB24;
            case PixelFormat::Bgra32: return AV_PIX_FMT_BGRA;
            case PixelFormat::Yuv420p: return AV_PIX_FMT_YUV420P;
            case PixelFormat::Yuv420p10: return AV_PIX_FMT_YUV420P10LE;
            case PixelFormat::Nv12: return AV_PIX_FMT_NV12;
            case PixelFormat::P010: return AV_PIX_FMT_P010LE;
            case PixelFormat::None: break;
            }
            return AV_PIX_FMT_NONE;
        }

        bool IsJpegFormat(int f)
        {
            return f == AV_PIX_FMT_YUVJ420P || f == AV_PIX_FMT_YUVJ422P || f == AV_PIX_FMT_YUVJ444P ||
                   f == AV_PIX_FMT_YUVJ440P || f == AV_PIX_FMT_YUVJ411P;
        }

        StreamKind KindOf(AVMediaType t)
        {
            switch (t)
            {
            case AVMEDIA_TYPE_VIDEO: return StreamKind::Video;
            case AVMEDIA_TYPE_AUDIO: return StreamKind::Audio;
            case AVMEDIA_TYPE_SUBTITLE: return StreamKind::Subtitle;
            case AVMEDIA_TYPE_ATTACHMENT: return StreamKind::Attachment;
            default: return StreamKind::Data;
            }
        }

        FieldOrder FieldOrderOf(AVFieldOrder o)
        {
            switch (o)
            {
            case AV_FIELD_PROGRESSIVE: return FieldOrder::Progressive;
            // TB is top field first, whatever its description says: FFmpeg writes it so to MKV and MOV, and its raw video and
            // v210 decoders read it so.
            case AV_FIELD_TT:
            case AV_FIELD_TB: return FieldOrder::TopFirst;
            case AV_FIELD_BB:
            case AV_FIELD_BT: return FieldOrder::BottomFirst;
            default: return FieldOrder::Unknown;
            }
        }

        // Clockwise turn from the display matrix (FFmpeg's angle is counter-clockwise).
        int32_t RotationOf(AVStream const* st)
        {
            AVPacketSideData const* sd = av_packet_side_data_get(st->codecpar->coded_side_data, st->codecpar->nb_coded_side_data,
                                                                 AV_PKT_DATA_DISPLAYMATRIX);
            if (!sd || sd->size < 9 * sizeof(int32_t)) return 0;
            double a = -av_display_rotation_get(reinterpret_cast<int32_t const*>(sd->data));
            if (std::isnan(a)) return 0;
            int r = int(std::lround(a / 90.0)) * 90 % 360;
            return r < 0 ? r + 360 : r;
        }

        std::string Tag(AVDictionary* d, char const* key)
        {
            AVDictionaryEntry* e = av_dict_get(d, key, nullptr, 0);
            return e && e->value ? e->value : "";
        }

        bool MuxerTakes(char const* muxer, AVCodecID id)
        {
            AVOutputFormat const* of = av_guess_format(muxer, nullptr, nullptr);
            // FFmpeg's MP4 muxer has a tag for TrueHD but refuses to start with it unless experimental features are allowed.
            if (id == AV_CODEC_ID_TRUEHD && std::strcmp(muxer, "mp4") == 0) return false;
            if (of && avformat_query_codec(of, id, FF_COMPLIANCE_NORMAL) == 1) return true;
            // The Matroska muxer also writes any sound that has a WAV tag (WMA, ADPCM...), which the query does not say.
            AVCodecTag const* const wav[] = {avformat_get_riff_audio_tags(), nullptr};
            return std::strcmp(muxer, "matroska") == 0 && avcodec_get_type(id) == AVMEDIA_TYPE_AUDIO && av_codec_get_tag(wav, id) != 0;
        }

        int PickVideoStream(AVFormatContext* fmt)
        {
            int first = -1;
            for (unsigned i = 0; i < fmt->nb_streams; ++i)
            {
                AVStream* st = fmt->streams[i];
                if (st->codecpar->codec_type != AVMEDIA_TYPE_VIDEO || (st->disposition & AV_DISPOSITION_ATTACHED_PIC)) continue;
                if (st->disposition & AV_DISPOSITION_DEFAULT) return int(i);
                if (first < 0) first = int(i);
            }
            return first;
        }

        void SetSize(SourceInfo& info, int32_t w, int32_t h, AVRational sar)
        {
            if (!ValidQ(sar)) sar = {1, 1};
            info.width = w;
            info.height = h;
            info.sampleAspect = ToRational(sar);
            AVRational dar{1, 1};
            if (w > 0 && h > 0) av_reduce(&dar.num, &dar.den, int64_t(w) * sar.num, int64_t(h) * sar.den, INT_MAX);
            info.displayAspect = ToRational(dar);
            info.displayWidth = int32_t(std::llround(double(w) * sar.num / sar.den / 2.0) * 2);
        }

        // The stream facts the container and the stream parameters give (no frame decoded).
        void FillFacts(AVFormatContext* fmt, int vs, std::wstring const& path, uint64_t fileSize, SourceInfo& info)
        {
            info = {};
            info.path = path;
            info.fileSize = fileSize;
            info.container = fmt->iformat && fmt->iformat->name ? fmt->iformat->name : "";
            info.chapterCount = int32_t(fmt->nb_chapters);
            info.startMicroseconds = fmt->start_time != AV_NOPTS_VALUE ? fmt->start_time : 0;
            for (unsigned i = 0; i < fmt->nb_streams; ++i)
            {
                AVStream* st = fmt->streams[i];
                StreamSummary s;
                s.index = int32_t(i);
                s.kind = KindOf(st->codecpar->codec_type);
                if (st->disposition & AV_DISPOSITION_ATTACHED_PIC) s.kind = StreamKind::Attachment;
                s.codec = avcodec_get_name(st->codecpar->codec_id);
                s.language = Tag(st->metadata, "language");
                s.title = Tag(st->metadata, "title");
                s.defaultStream = (st->disposition & AV_DISPOSITION_DEFAULT) != 0;
                if (s.kind == StreamKind::Attachment)
                    s.copiesToMkv = st->codecpar->codec_type == AVMEDIA_TYPE_ATTACHMENT;
                else if (s.kind == StreamKind::Audio || s.kind == StreamKind::Subtitle || s.kind == StreamKind::Video)
                {
                    s.copiesToMp4 = MuxerTakes("mp4", st->codecpar->codec_id);
                    s.copiesToMkv = MuxerTakes("matroska", st->codecpar->codec_id);
                }
                info.streams.push_back(std::move(s));
            }
            info.videoStream = vs;
            if (vs < 0) return;

            AVStream* st = fmt->streams[vs];
            AVCodecParameters const* cp = st->codecpar;
            info.videoCodec = avcodec_get_name(cp->codec_id);
            SetSize(info, cp->width, cp->height, av_guess_sample_aspect_ratio(fmt, st, nullptr));
            info.rotation = RotationOf(st);
            AVPixFmtDescriptor const* desc = av_pix_fmt_desc_get(AVPixelFormat(cp->format));
            info.bitDepth = desc ? desc->comp[0].depth : 8;
            info.color = {int32_t(cp->color_primaries), int32_t(cp->color_trc), int32_t(cp->color_space),
                          cp->color_range == AVCOL_RANGE_JPEG || IsJpegFormat(cp->format)};
            info.fieldOrder = FieldOrderOf(cp->field_order);
            info.timeBase = ToRational(st->time_base);
            AVRational rate = ValidQ(st->avg_frame_rate) ? st->avg_frame_rate : st->r_frame_rate;
            // Raw DV: the average is the clock's rate (60000), not the frames'.
            if (ValidQ(st->r_frame_rate) && av_cmp_q(rate, av_inv_q(st->time_base)) == 0 && av_cmp_q(rate, st->r_frame_rate) > 0)
                rate = st->r_frame_rate;
            info.frameRate = ValidQ(rate) ? ToRational(rate) : Rational{};
            info.variableFrameRate = ValidQ(st->avg_frame_rate) && ValidQ(st->r_frame_rate) &&
                                     av_cmp_q(st->avg_frame_rate, st->r_frame_rate) != 0;
            info.startPts = st->start_time != AV_NOPTS_VALUE ? st->start_time : kNoTimestamp;
            if (st->duration != AV_NOPTS_VALUE && st->duration > 0)
                info.durationPts = st->duration;
            else if (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0)
                info.durationPts = av_rescale_q(fmt->duration, AVRational{1, AV_TIME_BASE}, st->time_base);
            info.durationSeconds = double(info.durationPts) * info.timeBase.Value();
            info.frameCountEstimate = st->nb_frames > 0 ? st->nb_frames
                                                         : int64_t(std::llround(info.durationSeconds * info.frameRate.Value()));
        }

        struct FrameDeleter
        {
            void operator()(AVFrame* f) const { av_frame_free(&f); }
        };
        using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;
        FramePtr NewFrame() { return FramePtr(av_frame_alloc()); }

        class ReaderImpl final : public Reader
        {
        public:
            ~ReaderImpl() override { CloseStreams(); }

            Status OpenFirst(std::wstring const& path, ReaderOptions const& options);
            SourceInfo const& Info() const override { return info_; }
            Status Next(Frame& out) override;
            Status Seek(int64_t pts, SeekMode mode, Frame& out) override;
            int64_t LastPts() const override { return lastPts_; }

        private:
            enum class Pull
            {
                Frame,
                End,
                NotYet,
                Retry, // the seek did not start early enough; error_ unused
                Error, // error_ says what
            };

            struct Gate
            {
                bool active = false;
                bool waitKey = false;
                bool decided = false;
                int64_t target = 0;
                int64_t keyPts = kNoTimestamp;
                int before = 0; // decoded frames from the key frame on, before the target
                bool fresh = true;     // no video packet has come yet
                bool cutStart = false; // the first one was no keyframe: the rest of the picture before the seek point
                bool untimed = false;  // one had no timestamp
                bool skipped = false;  // the first group of pictures was left out (NextDecoded)
            };

            Status OpenStreams();
            void CloseStreams();
            void ResetPipeline();
            Status Restart();
            Status PositionAt(int64_t ts);
            Status BuildGraph(AVFrame const* f);
            Pull DecodedRaw(AVFrame* f);
            Pull NextDecoded(AVFrame* f);
            Pull NextOutput(AVFrame* f);
            Status Convert(AVFrame const* f, Frame& out);
            Status SeekImpl(int64_t target, SeekMode mode, Frame& out);
            Status ErrorOf(Pull p);
            int64_t FrameDuration() const;

            std::wstring path_;
            ReaderOptions opt_;
            SourceInfo info_;

            Demuxer demux_;
            AVStream* st_ = nullptr;
            AVCodecContext* dec_ = nullptr;
            AVPacket* pkt_ = nullptr;
            FramePtr scratch_ = NewFrame();
            FramePtr firstDecoded_; // decoded by OpenFirst; handed out first

            bool deinterlace_ = false;
            char const* bwdifArgs_ = "mode=send_frame:parity=auto:deint=all";
            AVFilterGraph* graph_ = nullptr;
            AVFilterContext* src_ = nullptr;
            AVFilterContext* sink_ = nullptr;
            int graphW_ = 0, graphH_ = 0, graphFormat_ = -1;
            AVRational sinkTimeBase_{1, 1};
            bool filterFlushed_ = false;

            SwsContext* sws_ = nullptr;
            int swsSource_ = -1; // the viewer's: the format of the frames it was made for

            std::vector<bool> copy_;
            bool demuxEof_ = false;
            bool limitHit_ = false;     // a file being written: the demuxer reached the end of its readable part
            bool reachedLimit_ = false; // ... and every frame decodable from it was handed out
            bool atStart_ = true;       // decoding started at the beginning of the file (no seek since the open)
            bool marksKeys_ = true;     // the decoder marks keyframes
            Gate gate_;
            int damaged_ = 0;          // decoding errors since the last frame
            int64_t lastDecodedPts_ = kNoTimestamp;
            int64_t forward_ = 0;      // frames handed on since the open or the last seek
            int behind_ = 0;           // frames in a row left out because their timestamps do not move forward
            bool startsAgain_ = false; // ... from the start of the file's time line on: another recording follows
            std::deque<FramePtr> pending_; // output-stage frames read ahead (by a seek) and still to hand out
            int64_t lastPts_ = kNoTimestamp;
            Status error_;
        };

        int64_t PtsOf(AVFrame const* f) { return f->pts != AV_NOPTS_VALUE ? f->pts : f->best_effort_timestamp; }

        int64_t ReaderImpl::FrameDuration() const
        {
            AVRational rate = ValidQ(AVRational{info_.frameRate.num, info_.frameRate.den}) ? AVRational{info_.frameRate.num, info_.frameRate.den}
                                                                                          : AVRational{25, 1};
            return std::max<int64_t>(1, av_rescale_q(1, av_inv_q(rate), st_->time_base));
        }

        Status ReaderImpl::ErrorOf(Pull p)
        {
            switch (p)
            {
            case Pull::End: return Status::Error(Code::EndOfStream, "");
            case Pull::NotYet: return Status::Error(Code::NotYet, "");
            case Pull::Retry: return Status::Error(Code::Internal, "Seeking did not settle.");
            case Pull::Error: return error_.Ok() ? Status::Error(Code::Decode, "The video cannot be decoded.") : error_;
            case Pull::Frame: break;
            }
            return Status::Success();
        }

        void ReaderImpl::CloseStreams()
        {
            ResetPipeline();
            if (dec_) avcodec_free_context(&dec_);
            if (pkt_) av_packet_free(&pkt_);
            if (sws_)
            {
                sws_freeContext(sws_);
                sws_ = nullptr;
            }
            demux_.Close();
            st_ = nullptr;
        }

        // Forgets everything between the demuxer and the output: decoder buffers, the filter, frames read ahead.
        void ReaderImpl::ResetPipeline()
        {
            if (dec_ && avcodec_is_open(dec_)) avcodec_flush_buffers(dec_); // not open: OpenStreams failed
            if (graph_) avfilter_graph_free(&graph_);
            src_ = sink_ = nullptr;
            graphW_ = graphH_ = 0;
            graphFormat_ = -1;
            filterFlushed_ = false;
            demuxEof_ = false;
            limitHit_ = false;
            reachedLimit_ = false;
            firstDecoded_.reset();
            pending_.clear();
            lastDecodedPts_ = kNoTimestamp;
            damaged_ = 0;
            behind_ = 0;
            forward_ = 0;
            startsAgain_ = false;
            gate_ = {};
        }

        Status ReaderImpl::OpenStreams()
        {
            Status s = demux_.Open(path_, opt_.readableLength);
            if (!s) return s;
            AVFormatContext* fmt = demux_.fmt;
            int vs = PickVideoStream(fmt);
            if (vs < 0) return Status::Error(Code::Unsupported, FileNameUtf8(path_) + " has no video stream.");
            st_ = fmt->streams[vs];
            copy_.assign(fmt->nb_streams, false);
            for (int32_t i : opt_.copyStreams)
                if (i >= 0 && unsigned(i) < fmt->nb_streams && i != vs) copy_[size_t(i)] = true;
            for (unsigned i = 0; i < fmt->nb_streams; ++i)
                if (int(i) != vs && !copy_[i]) fmt->streams[i]->discard = AVDISCARD_ALL;

            AVCodec const* codec = avcodec_find_decoder(st_->codecpar->codec_id);
            if (!codec)
                return Status::Error(Code::Unsupported, std::string("This build cannot decode ") + avcodec_get_name(st_->codecpar->codec_id) + " video.");
            dec_ = avcodec_alloc_context3(codec);
            pkt_ = av_packet_alloc();
            if (!dec_ || !pkt_) return Status::Error(Code::Internal, "Out of memory.");
            int r = avcodec_parameters_to_context(dec_, st_->codecpar);
            if (r < 0) return Status::Error(Code::Unsupported, "The video stream's parameters are not usable (" + AvErrorText(r) + ").");
            dec_->pkt_timebase = st_->time_base;
            dec_->thread_count = opt_.threads;
            dec_->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
            AVDictionary* options = nullptr;
            if (opt_.oneFrameAtATime && st_->codecpar->codec_id == AV_CODEC_ID_AV1)
                av_dict_set_int(&options, "max_frame_delay", 1, 0); // dav1d's own option; another decoder leaves it unused
            r = avcodec_open2(dec_, codec, &options);
            av_dict_free(&options);
            if (r < 0) return Status::Error(Code::Unsupported, std::string("The ") + codec->name + " decoder cannot be opened (" + AvErrorText(r) + ").");
            return Status::Success();
        }

        // Opens the file again (with the readable length as it is now) and decodes from the start.
        Status ReaderImpl::Restart()
        {
            CloseStreams();
            Status s = OpenStreams();
            if (!s)
            {
                CloseStreams(); // st_ says whether the file is open
                return s;
            }
            atStart_ = true;
            return Status::Success();
        }

        // Moves the demuxer to the keyframe at or before ts (in the stream's time base), with the gate armed.
        Status ReaderImpl::PositionAt(int64_t ts)
        {
            if (opt_.readableLength && opt_.readableLength() > demux_.file.Limit())
            {
                // The file grew: open it again so the demuxer sees the new part (an MP4's fragments are indexed at open).
                Status s = Restart();
                if (!s) return s;
            }
            ResetPipeline();
            int r = av_seek_frame(demux_.fmt, st_->index, ts, AVSEEK_FLAG_BACKWARD);
            if (r < 0) return Restart();
            avcodec_flush_buffers(dec_);
            atStart_ = false;
            return Status::Success();
        }

        Status ReaderImpl::OpenFirst(std::wstring const& path, ReaderOptions const& options)
        {
            path_ = path;
            opt_ = options;
            if (AvFormatOf(opt_.format) == AV_PIX_FMT_NONE) return Status::Error(Code::InvalidArgument, "No output pixel format given.");
            Status s = OpenStreams();
            if (!s) return s;
            FillFacts(demux_.fmt, st_->index, path_, demux_.file.Size(), info_);
            if (info_.width > kMaxSide || info_.height > kMaxSide)
                return Status::Error(Code::Unsupported, "The picture is " + std::to_string(info_.width) + " x " + std::to_string(info_.height) +
                                                            "; the largest this version reads is 8192 x 8192.");

            // The first frame: the exact picture size and format, and whether it is interlaced.
            FramePtr first = NewFrame();
            Pull p = DecodedRaw(first.get());
            if (p == Pull::End) return Status::Error(Code::Decode, "No frame of " + FileNameUtf8(path_) + " can be decoded.");
            if (p != Pull::Frame) return ErrorOf(p);
            if (first->width > kMaxSide || first->height > kMaxSide)
                return Status::Error(Code::Unsupported, "The picture is larger than 8192 x 8192.");
            AVRational sar = ValidQ(first->sample_aspect_ratio) ? first->sample_aspect_ratio
                                                                : AVRational{info_.sampleAspect.num, info_.sampleAspect.den};
            if (ValidQ(st_->sample_aspect_ratio)) sar = st_->sample_aspect_ratio; // the container's word wins, as in ffmpeg
            SetSize(info_, first->width, first->height, sar);
            AVPixFmtDescriptor const* desc = av_pix_fmt_desc_get(AVPixelFormat(first->format));
            if (desc) info_.bitDepth = desc->comp[0].depth;
            if (first->color_primaries != AVCOL_PRI_UNSPECIFIED) info_.color.primaries = int32_t(first->color_primaries);
            if (first->color_trc != AVCOL_TRC_UNSPECIFIED) info_.color.transfer = int32_t(first->color_trc);
            if (first->colorspace != AVCOL_SPC_UNSPECIFIED) info_.color.matrix = int32_t(first->colorspace);
            if (first->color_range != AVCOL_RANGE_UNSPECIFIED || IsJpegFormat(first->format))
                info_.color.fullRange = first->color_range == AVCOL_RANGE_JPEG || IsJpegFormat(first->format);

            bool frameSaysInterlaced = (first->flags & AV_FRAME_FLAG_INTERLACED) != 0;
            bool containerSays = info_.fieldOrder == FieldOrder::TopFirst || info_.fieldOrder == FieldOrder::BottomFirst;
            if (info_.fieldOrder == FieldOrder::Unknown && frameSaysInterlaced)
                info_.fieldOrder = (first->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) ? FieldOrder::TopFirst : FieldOrder::BottomFirst;
            char const* parity = info_.fieldOrder == FieldOrder::TopFirst ? "tff" : info_.fieldOrder == FieldOrder::BottomFirst ? "bff" : "auto";
            switch (opt_.deinterlace)
            {
            case Deinterlace::Off: deinterlace_ = false; break;
            case Deinterlace::Always:
                deinterlace_ = true;
                bwdifArgs_ = parity[0] == 't' ? "mode=send_frame:parity=tff:deint=all"
                           : parity[0] == 'b' ? "mode=send_frame:parity=bff:deint=all"
                                              : "mode=send_frame:parity=auto:deint=all";
                break;
            case Deinterlace::Auto:
                deinterlace_ = frameSaysInterlaced || containerSays;
                if (frameSaysInterlaced) // the frames carry their own flags: follow them (mixed content stays as it is)
                    bwdifArgs_ = "mode=send_frame:parity=auto:deint=interlaced";
                else
                    bwdifArgs_ = parity[0] == 'b' ? "mode=send_frame:parity=bff:deint=all" : "mode=send_frame:parity=tff:deint=all";
                break;
            }
            info_.deinterlaced = deinterlace_;
            marksKeys_ = (first->flags & AV_FRAME_FLAG_KEY) != 0;
            firstDecoded_ = std::move(first);
            atStart_ = true;
            return Status::Success();
        }

        // The next frame out of the decoder, reading packets as needed; no timestamp handling.
        ReaderImpl::Pull ReaderImpl::DecodedRaw(AVFrame* f)
        {
            if (firstDecoded_)
            {
                av_frame_unref(f);
                av_frame_move_ref(f, firstDecoded_.get());
                firstDecoded_.reset();
                return Pull::Frame;
            }
            for (;;)
            {
                int r = avcodec_receive_frame(dec_, f);
                if (r == 0)
                {
                    damaged_ = 0;
                    return Pull::Frame;
                }
                if (r != AVERROR_EOF && r != AVERROR(EAGAIN))
                {
                    // Some decoders (AV1) report a damaged packet here, not when it is sent: it is skipped too, unless it goes
                    // on and on.
                    if (r != AVERROR(ENOMEM) && ++damaged_ < kDamagedMost) continue;
                    error_ = Status::Error(Code::Decode, "Decoding the video failed (" + AvErrorText(r) + ").");
                    return Pull::Error;
                }
                if (r == AVERROR_EOF || demuxEof_) // the decoder is drained
                {
                    if (!limitHit_) return Pull::End;
                    reachedLimit_ = true;
                    return Pull::NotYet;
                }
                r = av_read_frame(demux_.fmt, pkt_);
                if (r == AVERROR(EAGAIN)) continue;
                if (r < 0)
                {
                    if (demux_.file.Failed())
                    {
                        error_ = Status::Error(Code::Io, "Reading " + FileNameUtf8(path_) + " failed.");
                        return Pull::Error;
                    }
                    // The end of the file (or damage the demuxer cannot get past), or of the readable part of a file
                    // still being written: drain the decoder. In the second case the frames of the readable part are
                    // all handed out (no decoder delay held back) and NotYet follows; reading on after the file has
                    // grown seeks again, so the drained decoder is not used further. The deinterlacer is not drained:
                    // its last frame waits for the next one, which keeps it exact.
                    limitHit_ = opt_.readableLength != nullptr;
                    demuxEof_ = true;
                    avcodec_send_packet(dec_, nullptr);
                    continue;
                }
                int si = pkt_->stream_index;
                if (si == st_->index)
                {
                    if (gate_.fresh) gate_.cutStart = (pkt_->flags & AV_PKT_FLAG_KEY) == 0;
                    gate_.fresh = false;
                    if (pkt_->pts == AV_NOPTS_VALUE) gate_.untimed = true;
                    r = avcodec_send_packet(dec_, pkt_);
                    // A damaged packet is skipped (FFmpeg logs it); decoding goes on with the next one.
                    (void)r;
                }
                else if (si >= 0 && size_t(si) < copy_.size() && copy_[size_t(si)] && opt_.onPacket)
                    opt_.onPacket(pkt_, si);
                av_packet_unref(pkt_);
            }
        }

        ReaderImpl::Pull ReaderImpl::NextDecoded(AVFrame* f)
        {
            for (;;)
            {
                Pull p = DecodedRaw(f);
                if (p != Pull::Frame)
                {
                    // The end before the seek could be judged: good if it started early enough (or at the start).
                    if (p == Pull::End && gate_.active && !gate_.decided && !atStart_)
                    {
                        int need = deinterlace_ ? 2 : 1;
                        if (gate_.waitKey || gate_.before < need) return Pull::Retry;
                        gate_.decided = true;
                    }
                    return p;
                }
                int64_t pts = PtsOf(f);
                if (pts == AV_NOPTS_VALUE)
                {
                    // No timestamp at all (the last frame of some AVI files): one frame after the previous one. Right
                    // after a seek the previous one is not known, so such a frame cannot be placed: it is skipped and,
                    // when it is the one asked for, the gate seeks further back.
                    if (lastDecodedPts_ == kNoTimestamp && !atStart_)
                    {
                        av_frame_unref(f);
                        continue;
                    }
                    pts = lastDecodedPts_ == kNoTimestamp ? 0 : lastDecodedPts_ + (f->duration > 0 ? f->duration : FrameDuration());
                }
                if (lastDecodedPts_ != kNoTimestamp && pts <= lastDecodedPts_)
                {
                    av_frame_unref(f); // a timestamp that does not move forward: the frame is not handed out
                    ++behind_;
                    if (behind_ >= kBehindMost && (forward_ >= kBehindMost || !atStart_) && info_.startPts != kNoTimestamp &&
                        pts <= info_.startPts + 2 * kBehindMost * FrameDuration())
                    {
                        startsAgain_ = true;
                        return Pull::End;
                    }
                    continue;
                }
                behind_ = 0;
                f->pts = pts;

                if (gate_.active && !gate_.decided)
                {
                    if (gate_.waitKey)
                    {
                        // A decoder that marks none (CineForm, QuickTime Animation): the container says it for the first packet.
                        if (!(f->flags & AV_FRAME_FLAG_KEY) && (marksKeys_ || gate_.cutStart))
                        {
                            av_frame_unref(f);
                            if (pts >= gate_.target) return Pull::Retry;
                            continue; // shown before the keyframe: may refer to pictures before the seek point
                        }
                        // A DVD can have timestamps on its keyframes only. The rest of a cut picture before the keyframe then
                        // takes the keyframe's, and the group's times are wrong: decoding starts at the next one.
                        if (gate_.cutStart && gate_.untimed && !gate_.skipped && std::strcmp(demux_.fmt->iformat->name, "mpeg") == 0)
                        {
                            gate_.skipped = true;
                            av_frame_unref(f);
                            if (pts >= gate_.target) return Pull::Retry;
                            continue;
                        }
                        gate_.waitKey = false;
                        gate_.keyPts = pts;
                    }
                    if (pts < gate_.target)
                    {
                        if (++gate_.before >= (deinterlace_ ? 2 : 1)) gate_.decided = true;
                    }
                    else
                    {
                        int need = deinterlace_ ? 2 : (pts == gate_.target ? 0 : 1);
                        if (gate_.before < need)
                        {
                            av_frame_unref(f);
                            return Pull::Retry;
                        }
                        gate_.decided = true;
                    }
                }
                lastDecodedPts_ = pts;
                ++forward_;
                return Pull::Frame;
            }
        }

        Status ReaderImpl::BuildGraph(AVFrame const* f)
        {
            if (graph_) avfilter_graph_free(&graph_);
            src_ = sink_ = nullptr;
            graph_ = avfilter_graph_alloc();
            if (!graph_) return Status::Error(Code::Internal, "Out of memory.");
            auto fail = [&](char const* what, int r) {
                return Status::Error(Code::Internal, std::string("The deinterlacer cannot be set up (") + what + ": " + AvErrorText(r) + ").");
            };
            src_ = avfilter_graph_alloc_filter(graph_, avfilter_get_by_name("buffer"), "in");
            if (!src_) return fail("buffer", AVERROR(ENOMEM));
            AVBufferSrcParameters* par = av_buffersrc_parameters_alloc();
            if (!par) return fail("buffer", AVERROR(ENOMEM));
            par->format = f->format;
            par->width = f->width;
            par->height = f->height;
            par->time_base = st_->time_base;
            par->sample_aspect_ratio = ValidQ(f->sample_aspect_ratio) ? f->sample_aspect_ratio : AVRational{1, 1};
            par->color_space = f->colorspace;
            par->color_range = f->color_range;
            int r = av_buffersrc_parameters_set(src_, par);
            av_free(par);
            if (r < 0) return fail("buffer", r);
            if ((r = avfilter_init_str(src_, nullptr)) < 0) return fail("buffer", r);
            AVFilterContext* bw = nullptr;
            if ((r = avfilter_graph_create_filter(&bw, avfilter_get_by_name("bwdif"), "deint", bwdifArgs_, nullptr, graph_)) < 0) return fail("bwdif", r);
            if ((r = avfilter_graph_create_filter(&sink_, avfilter_get_by_name("buffersink"), "out", nullptr, nullptr, graph_)) < 0) return fail("buffersink", r);
            if ((r = avfilter_link(src_, 0, bw, 0)) < 0 || (r = avfilter_link(bw, 0, sink_, 0)) < 0) return fail("link", r);
            if ((r = avfilter_graph_config(graph_, nullptr)) < 0) return fail("config", r);
            graphW_ = f->width;
            graphH_ = f->height;
            graphFormat_ = f->format;
            sinkTimeBase_ = av_buffersink_get_time_base(sink_);
            filterFlushed_ = false;
            return Status::Success();
        }

        ReaderImpl::Pull ReaderImpl::NextOutput(AVFrame* f)
        {
            if (!pending_.empty())
            {
                av_frame_unref(f);
                av_frame_move_ref(f, pending_.front().get());
                pending_.pop_front();
                return Pull::Frame;
            }
            if (!deinterlace_) return NextDecoded(f);
            for (;;)
            {
                if (graph_)
                {
                    int r = av_buffersink_get_frame(sink_, f);
                    if (r >= 0)
                    {
                        f->pts = av_rescale_q(f->pts, sinkTimeBase_, st_->time_base);
                        if (f->duration > 0) f->duration = av_rescale_q(f->duration, sinkTimeBase_, st_->time_base);
                        return Pull::Frame;
                    }
                    if (r == AVERROR_EOF) return Pull::End;
                    if (r != AVERROR(EAGAIN))
                    {
                        error_ = Status::Error(Code::Decode, "Deinterlacing failed (" + AvErrorText(r) + ").");
                        return Pull::Error;
                    }
                    if (filterFlushed_) return Pull::End;
                }
                AVFrame* in = scratch_.get();
                Pull p = NextDecoded(in);
                if (p == Pull::End)
                {
                    if (!graph_) return Pull::End;
                    av_buffersrc_add_frame_flags(src_, nullptr, 0);
                    filterFlushed_ = true;
                    continue;
                }
                if (p != Pull::Frame) return p;
                if (graph_ && (in->width != graphW_ || in->height != graphH_ || in->format != graphFormat_))
                {
                    // The picture changed size or format: finish the old filter, keep its frames, start a new one.
                    av_buffersrc_add_frame_flags(src_, nullptr, 0);
                    for (;;)
                    {
                        FramePtr o = NewFrame();
                        if (av_buffersink_get_frame(sink_, o.get()) < 0) break;
                        o->pts = av_rescale_q(o->pts, sinkTimeBase_, st_->time_base);
                        pending_.push_back(std::move(o));
                    }
                    avfilter_graph_free(&graph_);
                }
                if (!graph_)
                {
                    Status s = BuildGraph(in);
                    if (!s)
                    {
                        error_ = s;
                        return Pull::Error;
                    }
                }
                int r = av_buffersrc_add_frame_flags(src_, in, 0);
                av_frame_unref(in);
                if (r < 0)
                {
                    error_ = Status::Error(Code::Decode, "Deinterlacing failed (" + AvErrorText(r) + ").");
                    return Pull::Error;
                }
                if (!pending_.empty()) return NextOutput(f);
            }
        }

        Status ReaderImpl::Convert(AVFrame const* f, Frame& out)
        {
            AVPixelFormat dst = AvFormatOf(opt_.format);
            int const flags = SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP;
            bool const viewer = opt_.format == PixelFormat::Bgra32; // it must keep the video's speed: all cores make the same pixels
            if (!viewer)
                sws_ = sws_getCachedContext(sws_, f->width, f->height, AVPixelFormat(f->format), info_.width, info_.height, dst, flags,
                                            nullptr, nullptr, nullptr);
            else if (!sws_ || sws_->src_w != f->width || sws_->src_h != f->height || swsSource_ != f->format)
            {
                sws_freeContext(sws_);
                sws_ = sws_alloc_context();
                if (sws_)
                {
                    sws_->flags = unsigned(flags);
                    sws_->threads = 0; // by the number of cores
                    sws_->src_w = f->width;
                    sws_->src_h = f->height;
                    sws_->src_format = swsSource_ = f->format; // noted here: the call below changes a full-range (yuvj) one
                    sws_->dst_w = info_.width;
                    sws_->dst_h = info_.height;
                    sws_->dst_format = dst;
                    if (sws_init_context(sws_, nullptr, nullptr) < 0)
                    {
                        sws_freeContext(sws_);
                        sws_ = nullptr;
                    }
                }
            }
            if (!sws_) return Status::Error(Code::Internal, "The picture cannot be converted.");
            // When the file does not say: BT.601 below 720 lines, BT.709 from 720 lines; limited range.
            int matrix = f->colorspace != AVCOL_SPC_UNSPECIFIED ? int(f->colorspace) : info_.color.matrix; // the container's
            if (matrix == AVCOL_SPC_UNSPECIFIED || matrix == AVCOL_SPC_RESERVED || matrix <= 0 || matrix >= AVCOL_SPC_NB)
                matrix = f->height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
            int coefficients = matrix == AVCOL_SPC_BT2020_CL ? AVCOL_SPC_BT2020_NCL : matrix;
            int srcRange = (f->color_range == AVCOL_RANGE_JPEG || IsJpegFormat(f->format)) ? 1 : 0;
            bool rgbOut = opt_.format == PixelFormat::Rgb24 || opt_.format == PixelFormat::Bgra32;
            int dstRange = rgbOut ? 1 : srcRange;
            // For every frame: the call above gives a new converter, set to BT.601, when the picture's size or format changed,
            // and every time for the full-range (yuvj) formats. It costs nothing when all is set already.
            int const* table = sws_getCoefficients(coefficients);
            sws_setColorspaceDetails(sws_, table, srcRange, table, dstRange, 0, 1 << 16, 1 << 16);
            out = Frame{};
            out.Allocate(info_.width, info_.height, opt_.format);
            uint8_t* planes[4] = {out.data[0], out.data[1], out.data[2], nullptr};
            int strides[4] = {int(out.stride[0]), int(out.stride[1]), int(out.stride[2]), 0};
            if (viewer)
            {
                FramePtr to = NewFrame(); // around out's memory; swscale asks for a buffer, which owns nothing here
                to->width = out.width;
                to->height = out.height;
                to->format = dst;
                to->data[0] = planes[0];
                to->linesize[0] = strides[0];
                to->buf[0] = av_buffer_create(planes[0], size_t(out.stride[0]) * size_t(out.height), [](void*, uint8_t*) {}, nullptr, 0);
                int r = to->buf[0] ? sws_scale_frame(sws_, to.get(), f) : AVERROR(ENOMEM);
                if (r < 0) return Status::Error(Code::Internal, "The picture cannot be converted (" + AvErrorText(r) + ").");
            }
            else
                sws_scale(sws_, f->data, f->linesize, 0, f->height, planes, strides);
            // A = 255: the video's own transparency is not shown, as a job does not read it either.
            AVPixFmtDescriptor const* desc = av_pix_fmt_desc_get(AVPixelFormat(f->format));
            if (opt_.format == PixelFormat::Bgra32 && desc && (desc->flags & AV_PIX_FMT_FLAG_ALPHA))
                for (int32_t y = 0; y < out.height; ++y)
                    for (int32_t x = 0; x < out.width; ++x) out.data[0][y * out.stride[0] + 4 * x + 3] = 255;
            out.pts = f->pts;
            out.duration = f->duration > 0 ? f->duration : 0;
            out.timeBase = info_.timeBase;
            out.keyFrame = (f->flags & AV_FRAME_FLAG_KEY) != 0;
            out.sampleAspect = info_.sampleAspect;
            if (rgbOut)
                out.color = {info_.color.primaries, info_.color.transfer, 0 /* RGB */, true};
            else
                out.color = {info_.color.primaries, info_.color.transfer, matrix, srcRange == 1};
            return Status::Success();
        }

        Status ReaderImpl::Next(Frame& out)
        {
            if (!st_) // a seek could not open the file again (renamed, its drive gone): try once more
            {
                Status s = Restart();
                if (!s) return s;
                if (lastPts_ != kNoTimestamp) return SeekImpl(lastPts_ + 1, SeekMode::AtOrAfter, out);
            }
            if (reachedLimit_)
            {
                if (!opt_.readableLength || opt_.readableLength() <= demux_.file.Limit()) return Status::Error(Code::NotYet, "");
                // More of the file is written now: continue after the last frame handed out.
                if (lastPts_ == kNoTimestamp)
                {
                    Status s = Restart();
                    if (!s) return s;
                }
                else
                    return SeekImpl(lastPts_ + 1, SeekMode::AtOrAfter, out);
            }
            FramePtr f = NewFrame();
            Pull p = NextOutput(f.get());
            // Files joined end to end (cat, copy /b): the timestamps start again, and what follows would be left out silently.
            if (startsAgain_ || (p == Pull::End && behind_ >= kBehindMost))
                return Status::Error(Code::Unsupported, "The timestamps of " + FileNameUtf8(path_) +
                                                            " start again partway (files joined end to end?); the video from there on cannot be "
                                                            "read. Split the file there, or join the parts anew with a video tool.");
            if (p != Pull::Frame) return ErrorOf(p);
            Status s = Convert(f.get(), out);
            if (s) lastPts_ = out.pts;
            return s;
        }

        Status ReaderImpl::Seek(int64_t pts, SeekMode mode, Frame& out)
        {
            if (pts == kNoTimestamp) return Status::Error(Code::InvalidArgument, "No timestamp to seek to.");
            Status s = SeekImpl(pts, mode, out);
            gate_.active = false;
            return s;
        }

        Status ReaderImpl::SeekImpl(int64_t target, SeekMode mode, Frame& out)
        {
            if (!st_) // as in Next
                if (Status s = Restart(); !s) return s;
            int64_t const lead = deinterlace_ ? 3 * FrameDuration() : 0;
            int64_t const second = std::max<int64_t>(1, av_rescale_q(1, AVRational{1, 1}, st_->time_base));
            int64_t seekTs = target - lead;
            int64_t back = second;
            for (int attempt = 0;; ++attempt)
            {
                bool fromStart = attempt >= kSeekTries || (info_.startPts != kNoTimestamp && seekTs <= info_.startPts);
                Status s = fromStart ? Restart() : PositionAt(seekTs);
                if (!s) return s;
                if (!atStart_)
                {
                    gate_.active = true;
                    gate_.waitKey = true;
                    gate_.target = target;
                }

                FramePtr candidate; // Shown: the last frame before the target so far
                FramePtr f = NewFrame();
                for (;;)
                {
                    Pull p = NextOutput(f.get());
                    if (p == Pull::Retry) break;
                    if (p == Pull::End || p == Pull::NotYet)
                    {
                        if (mode == SeekMode::Shown && candidate)
                        {
                            Status c = Convert(candidate.get(), out);
                            if (c) lastPts_ = out.pts;
                            return c;
                        }
                        if (p == Pull::NotYet) return ErrorOf(p);
                        return mode == SeekMode::Exact ? Status::Error(Code::NotFound, "No frame has that timestamp.") : ErrorOf(p);
                    }
                    if (p != Pull::Frame) return ErrorOf(p);

                    if (f->pts < target && mode == SeekMode::Shown)
                    {
                        candidate = std::move(f);
                        f = NewFrame();
                        continue;
                    }
                    if (f->pts < target) continue;

                    FramePtr chosen;
                    if (f->pts == target || mode == SeekMode::AtOrAfter || (mode == SeekMode::Shown && !candidate))
                        chosen = std::move(f);
                    else if (mode == SeekMode::Shown)
                    {
                        chosen = std::move(candidate);
                        pending_.push_front(std::move(f));
                    }
                    else // Exact, and the target falls between frames
                    {
                        pending_.push_front(std::move(f));
                        return Status::Error(Code::NotFound, "No frame has that timestamp.");
                    }
                    Status c = Convert(chosen.get(), out);
                    if (c) lastPts_ = out.pts;
                    return c;
                }
                // Not early enough: go further back, before the keyframe found this time.
                int64_t base = gate_.keyPts != kNoTimestamp ? std::min(seekTs, gate_.keyPts - 1) : seekTs;
                seekTs = base - back;
                back *= 2;
            }
        }
    }

    Status Reader::Open(std::wstring const& path, ReaderOptions const& options, std::unique_ptr<Reader>& out)
    {
        out.reset();
        Status s = LoadFFmpeg();
        if (!s) return s;
        auto r = std::make_unique<ReaderImpl>();
        s = r->OpenFirst(path, options);
        if (!s) return s;
        out = std::move(r);
        return Status::Success();
    }

    Status Reader::SeekSeconds(double seconds, SeekMode mode, Frame& out)
    {
        Rational tb = Info().timeBase;
        if (!tb.Valid()) return Status::Error(Code::InvalidArgument, "The stream has no time base.");
        return Seek(int64_t(std::llround(seconds * tb.den / tb.num)), mode, out);
    }

    Status Probe(std::wstring const& path, SourceInfo& out)
    {
        out = {};
        Status s = LoadFFmpeg();
        if (!s) return s;
        Demuxer d;
        s = d.Open(path, nullptr);
        if (!s) return s;
        int vs = PickVideoStream(d.fmt);
        FillFacts(d.fmt, vs, path, d.file.Size(), out);
        if (vs < 0) return Status::Error(Code::Unsupported, FileNameUtf8(path) + " has no video stream.");
        return Status::Success();
    }

    bool HasVideoExtension(std::wstring const& path)
    {
        static wchar_t const* const kExtensions[] = {L".mp4", L".mkv", L".avi", L".mov", L".m2ts", L".ts", L".mpg", L".mpeg",
                                                     L".vob", L".wmv", L".webm", L".m4v", L".flv", L".dv", L".3gp"};
        size_t dot = path.find_last_of(L'.');
        if (dot == std::wstring::npos || path.find_first_of(detail::kSeparators, dot) != std::wstring::npos) return false;
        std::wstring ext = path.substr(dot);
        for (auto& c : ext) c = wchar_t(std::towlower(c));
        for (auto const* e : kExtensions)
            if (ext == e) return true;
        return false;
    }
}
