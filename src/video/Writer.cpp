// The writer: encoder (libavcodec) -> dump_extra (stream parameters before every keyframe) -> muxer (libavformat)
// writing into memory through custom I/O -> the file, one append and one flush per piece.
//
// Pieces. A piece is cut (MP4: av_write_frame(NULL) with frag_custom ends a fragment; MKV: the same ends a cluster)
// once at least pieceSeconds of video are in it and the video written so far is a whole prefix in presentation order:
// every frame up to the latest timestamp written has been written (with B-frames the encoder hands frames out in
// decode order, so this holds only between mini-GOPs). The file then always ends, after any crash and truncation to
// its last whole piece, with every frame up to its last timestamp and none after, which is what resuming needs.
//
// Time line. Output timestamps are the source's minus the source file's start time (the "origin"), the same for every
// stream and every run of a job, so that pieces written by a resumed run continue the time line exactly.
//
// Appending (resume): a second muxer is set up the same way, its header is dropped and its pieces are appended. MP4:
// plain fragments (frag_discont, the next fragment number, default_base_moof so that no fragment refers to absolute
// file offsets, no trailer); MKV: clusters, from a muxer that is told its output cannot seek.
#include "Writer.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <deque>
#include <mutex>
#include <set>

#include "FFmpegRuntime.h"
#include "Internal.h"
#include "Pieces.h"

extern "C"
{
#include <libavcodec/ac3_parser.h>
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace srup_video
{
    using detail::AvErrorText;
    using detail::FileNameUtf8;
    using detail::Utf8;

    // ---- containers and streams ---------------------------------------------------------------------------------

    Container ResolveContainer(Container asked, SourceInfo const& source)
    {
        if (asked != Container::Auto) return asked;
        for (auto const& s : source.streams)
            if ((s.kind == StreamKind::Audio || s.kind == StreamKind::Subtitle) && !s.copiesToMp4 && s.copiesToMkv) return Container::Mkv;
        return Container::Mp4;
    }

    wchar_t const* ExtensionFor(Container c) { return c == Container::Mkv ? L".mkv" : L".mp4"; }

    std::vector<int32_t> StreamsToCopy(SourceInfo const& source, Container c, std::vector<int32_t>* left)
    {
        std::vector<int32_t> r;
        if (left) left->clear();
        for (auto const& s : source.streams)
        {
            if (s.index == source.videoStream) continue;
            bool wanted = s.kind == StreamKind::Audio || s.kind == StreamKind::Subtitle || s.kind == StreamKind::Attachment;
            if (!wanted) continue;
            bool fits = s.kind == StreamKind::Attachment ? c == Container::Mkv && s.copiesToMkv
                                                         : (c == Container::Mkv ? s.copiesToMkv : s.copiesToMp4);
            if (fits)
                r.push_back(s.index);
            else if (left)
                left->push_back(s.index);
        }
        return r;
    }

    namespace
    {
        // ---- encoders -------------------------------------------------------------------------------------------

        // Whether there is a second encoder for H.264 beside NVIDIA's: the one of Windows.
#ifdef _WIN32
        constexpr bool kWindowsEncoder = true;
#else
        constexpr bool kWindowsEncoder = false;
#endif

        bool IsNvenc(std::string const& n) { return n.find("_nvenc") != std::string::npos; }
        bool IsMf(std::string const& n) { return n.find("_mf") != std::string::npos; }

        // The constant-quality value of each level, per encoder family (calibration: plan V6).
        // Quality levels (Compact, Standard, High, Maximum). Matched by VMAF against a lossless reference (a 20 s
        // 720x432 clip at 2x, 2026-12-20): NVENC H.264 cq 26/23/20/17 scored 98.3/99.0/99.4/99.6 at 2.7/3.9/5.8/
        // 8.7 Mbit/s; NVENC H.265 10-bit cq 27/24/21/17 the same at about 20 % less; Media Foundation H.264 needs
        // quality 82/91/98/100 for 98.3/99.0/99.3/99.4 at 4.9/7.0/8.4/10.3 Mbit/s (it cannot reach NVENC's
        // Maximum).
        int QualityValue(std::string const& encoder, Codec codec, Quality q)
        {
            int i = int(q);
            if (IsNvenc(encoder))
            {
                static int const h264[] = {26, 23, 20, 17};
                static int const h265[] = {27, 24, 21, 17};
                return codec == Codec::H265 ? h265[i] : h264[i];
            }
            if (IsMf(encoder))
            {
                static int const mf[] = {82, 91, 98, 100};
                return mf[i];
            }
            static int const qscale[] = {8, 5, 3, 2}; // test encoders (mpeg4)
            return qscale[i];
        }

        std::vector<std::string> EncoderCandidates(EncodeSettings const& e, std::string const& override_, std::string& why)
        {
            if (!override_.empty()) return {override_};
            if (e.codec == Codec::H265)
            {
                if (e.encoder == Encoder::Windows)
                {
                    why = "Windows has no H.265 encoder this program can use; choose H.264 or the NVIDIA encoder.";
                    return {};
                }
                return {"hevc_nvenc"};
            }
            switch (e.encoder)
            {
            case Encoder::Nvidia: return {"h264_nvenc"};
            case Encoder::Windows: return {"h264_mf"};
            case Encoder::Auto: break;
            }
            if constexpr (kWindowsEncoder) return {"h264_nvenc", "h264_mf"};
            else return {"h264_nvenc"};
        }

        AVPixelFormat EncoderPixelFormat(AVCodec const* codec, AVCodecContext* ctx, int bitDepth)
        {
            std::string n = codec->name;
            if (IsNvenc(n)) return bitDepth == 10 ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
            if (IsMf(n)) return AV_PIX_FMT_NV12;
            void const* cfg = nullptr;
            int count = 0;
            if (avcodec_get_supported_config(ctx, codec, AV_CODEC_CONFIG_PIX_FORMAT, 0, &cfg, &count) >= 0 && cfg && count > 0)
            {
                auto const* list = static_cast<AVPixelFormat const*>(cfg);
                for (int i = 0; i < count; ++i)
                    if (list[i] == AV_PIX_FMT_YUV420P) return AV_PIX_FMT_YUV420P;
                return list[0];
            }
            return AV_PIX_FMT_YUV420P;
        }

        struct EncoderSetup
        {
            int32_t width = 0, height = 0;
            Rational sampleAspect{1, 1};
            ColorInfo color;
            Rational timeBase, frameRate;
            double keyframeSeconds = 2.0;
            bool globalHeader = true;
            EncodeSettings encode;
        };

        // Opens one encoder by FFmpeg's name; null with a reason when it cannot be opened.
        AVCodecContext* OpenEncoder(std::string const& name, EncoderSetup const& s, std::string& why)
        {
            AVCodec const* codec = avcodec_find_encoder_by_name(name.c_str());
            if (!codec)
            {
                why = name + ": not in this FFmpeg build";
                return nullptr;
            }
            AVCodecContext* c = avcodec_alloc_context3(codec);
            if (!c)
            {
                why = name + ": out of memory";
                return nullptr;
            }
            c->width = s.width;
            c->height = s.height;
            c->sample_aspect_ratio = AVRational{s.sampleAspect.num, s.sampleAspect.den};
            c->time_base = AVRational{s.timeBase.num, s.timeBase.den};
            if (s.frameRate.Valid()) c->framerate = AVRational{s.frameRate.num, s.frameRate.den};
            int bitDepth = s.encode.codec == Codec::H265 ? s.encode.bitDepth : 8;
            c->pix_fmt = EncoderPixelFormat(codec, c, bitDepth);
            double fps = s.frameRate.Valid() ? s.frameRate.Value() : 25.0;
            c->gop_size = std::max(1, int(std::lround(s.keyframeSeconds * fps)));
            c->color_primaries = AVColorPrimaries(s.color.primaries);
            c->color_trc = AVColorTransferCharacteristic(s.color.transfer);
            c->colorspace = AVColorSpace(s.color.matrix);
            c->color_range = AVCOL_RANGE_MPEG;
            if (s.globalHeader) c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            int q = QualityValue(name, s.encode.codec, s.encode.quality);
            if (IsNvenc(name))
            {
                av_opt_set(c->priv_data, "preset", "p7", 0);
                av_opt_set(c->priv_data, "tune", "hq", 0);
                av_opt_set(c->priv_data, "rc", "vbr", 0);
                av_opt_set_int(c->priv_data, "cq", q, 0);
                av_opt_set_int(c->priv_data, "rc-lookahead", 32, 0);
                av_opt_set(c->priv_data, "b_ref_mode", "middle", 0);
                av_opt_set_int(c->priv_data, "forced-idr", 1, 0);
                c->bit_rate = 0;
                c->max_b_frames = 3;
                // NVENC takes the profile from its own option (AVCodecContext::profile alone left H.264 at Main).
                if (s.encode.codec == Codec::H265)
                {
                    c->profile = bitDepth == 10 ? AV_PROFILE_HEVC_MAIN_10 : AV_PROFILE_HEVC_MAIN;
                    av_opt_set(c->priv_data, "profile", bitDepth == 10 ? "main10" : "main", 0);
                }
                else
                {
                    c->profile = AV_PROFILE_H264_HIGH;
                    av_opt_set(c->priv_data, "profile", "high", 0);
                }
            }
            else if (IsMf(name))
            {
                av_opt_set(c->priv_data, "rate_control", "quality", 0);
                av_opt_set_int(c->priv_data, "quality", q, 0);
                c->profile = AV_PROFILE_H264_HIGH;
            }
            else
            {
                c->flags |= AV_CODEC_FLAG_QSCALE;
                c->global_quality = FF_QP2LAMBDA * q;
                c->max_b_frames = 2;
            }
            int r = avcodec_open2(c, codec, nullptr);
            if (r < 0)
            {
                // FFmpeg's error for a library it cannot open reads "Operation not permitted".
                std::string const missing = IsNvenc(name) ? detail::MissingDriverLibrary() : std::string();
                why = name + ": " + (missing.empty() ? AvErrorText(r) : missing + " is missing, a part of the NVIDIA driver");
                avcodec_free_context(&c);
                return nullptr;
            }
            return c;
        }

        // ---- the file and the I/O layer -------------------------------------------------------------------------

        // The muxer's output as the file sees it. Writes at or after the file's committed end go into memory until
        // Commit appends them in one write and flushes; writes before it (MP4 finalisation, MKV header updates) follow
        // after that: they call the file finished, which it is not when the disk fills up before the end is on it. In
        // append mode the muxer's header is dropped: bytes before its first piece never reach the file.
        class FileSink
        {
        public:
            Status Open(std::wstring const& path, bool append, Container container)
            {
                path_ = path;
                append_ = append;
                container_ = container;
                if (detail::FileError const e = file_.Open(path, append ? detail::FileAccess::Modify : detail::FileAccess::Create); !e.Ok())
                    return Status::Error(Code::Io, "The file " + FileNameUtf8(path) + " cannot be written (" + e.Text() + ").");
                fileSize_ = append ? file_.Size() : 0;
                committed_ = fileSize_;
                return Status::Success();
            }

            void Close() { file_.Close(); }

            // AVIO callbacks.
            int Write(uint8_t const* buf, int size)
            {
                if (!error_.Ok()) return AVERROR(EIO);
                uint64_t pos = logical_;
                logical_ += uint64_t(size);
                if (append_)
                {
                    pending_.insert(pending_.end(), buf, buf + size);
                    return size;
                }
                uint64_t end = pos + uint64_t(size);
                if (pos < fileSize_)
                {
                    uint64_t inFile = std::min(end, fileSize_) - pos;
                    patches_.push_back({pos, std::vector<uint8_t>(buf, buf + inFile)});
                    buf += inFile;
                    pos += inFile;
                }
                if (pos < end)
                {
                    size_t at = size_t(pos - fileSize_);
                    if (pending_.size() < at + (end - pos)) pending_.resize(at + size_t(end - pos));
                    std::copy(buf, buf + (end - pos), pending_.begin() + ptrdiff_t(at));
                }
                return size;
            }

            int64_t Seek(int64_t offset, int whence)
            {
                if (whence & AVSEEK_SIZE) return int64_t(fileSize_ + pending_.size());
                whence &= ~AVSEEK_FORCE;
                int64_t base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? int64_t(logical_) : int64_t(fileSize_ + pending_.size());
                if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END) return AVERROR(EINVAL);
                if (base + offset < 0) return AVERROR(EINVAL);
                logical_ = uint64_t(base + offset);
                return int64_t(logical_);
            }

            // Appends what is in memory and flushes it to the device. In append mode the muxer's header is dropped
            // first (everything before its first piece).
            Status Commit()
            {
                if (!error_.Ok()) return error_;
                if (append_ && !headerDropped_)
                {
                    size_t first = detail::FindFirstPiece(pending_.data(), pending_.size(), container_);
                    if (first == SIZE_MAX) return Status::Success(); // not there yet (cannot happen after a cut)
                    pending_.erase(pending_.begin(), pending_.begin() + ptrdiff_t(first));
                    headerDropped_ = true;
                }
                if (!pending_.empty())
                {
                    if (!WriteAt(fileSize_, pending_.data(), pending_.size())) return error_;
                    fileSize_ += pending_.size();
                    pending_.clear();
                    if (detail::FileError const e = file_.Flush(); !e.Ok()) return Fail(e);
                    ++stats_.flushes;
                    committed_ = fileSize_;
                }
                if (patches_.empty()) return Status::Success();
                for (auto const& p : patches_)
                {
                    if (!WriteAt(p.first, p.second.data(), p.second.size())) return error_;
                    ++stats_.seeks;
                }
                patches_.clear();
                if (detail::FileError const e = file_.Flush(); !e.Ok()) return Fail(e);
                ++stats_.flushes;
                return Status::Success();
            }

            uint64_t Committed() const { return committed_.load(); }
            bool HasPieces() const { return !append_ || headerDropped_; } // append mode: a piece has come after the header
            // Whether a piece is in the file or complete in memory.
            bool PieceReady() const
            {
                return (append_ ? headerDropped_ : fileSize_ > 0) ||
                       detail::FindFirstPiece(pending_.data(), pending_.size(), container_) != SIZE_MAX;
            }
            WriterIoStats Stats() const
            {
                std::lock_guard<std::mutex> lock(statsMutex_);
                return stats_;
            }
            void CountPiece()
            {
                std::lock_guard<std::mutex> lock(statsMutex_);
                ++stats_.pieces;
            }
            Status Error() const { return error_; }
            void OutOfMemory() { error_ = Status::Error(Code::Internal, "Out of memory."); }

        private:
            bool WriteAt(uint64_t pos, uint8_t const* data, uint64_t size)
            {
                while (size > 0)
                {
                    uint32_t const chunk = uint32_t(std::min<uint64_t>(size, 1u << 30));
                    if (detail::FileError const e = file_.WriteAt(pos, data, chunk); !e.Ok())
                    {
                        Fail(e);
                        if (pos >= fileSize_) file_.Cut(fileSize_); // keep the file ending with its last whole piece
                        return false;
                    }
                    {
                        std::lock_guard<std::mutex> lock(statsMutex_);
                        ++stats_.writes;
                        stats_.bytesWritten += chunk;
                    }
                    pos += chunk;
                    data += chunk;
                    size -= chunk;
                }
                return true;
            }

            Status Fail(detail::FileError const& e)
            {
                bool const full = e.DiskFull();
                error_ = Status::Error(full ? Code::DiskFull : Code::Io,
                                       full ? "The disk is full; the output keeps its last whole piece."
                                            : "Writing " + FileNameUtf8(path_) + " failed (" + e.Text() + ").");
                return error_;
            }

            std::wstring path_;
            detail::File file_;
            bool append_ = false;
            Container container_ = Container::Mp4;
            bool headerDropped_ = false;
            uint64_t fileSize_ = 0; // bytes in the file
            uint64_t logical_ = 0;  // the muxer's position
            std::vector<uint8_t> pending_;
            std::vector<std::pair<uint64_t, std::vector<uint8_t>>> patches_; // for before fileSize_: position and bytes
            std::atomic<uint64_t> committed_{0};
            mutable std::mutex statsMutex_;
            WriterIoStats stats_;
            Status error_;
        };

        int WritePacketCb(void* opaque, uint8_t const* buf, int size)
        {
            auto* sink = static_cast<FileSink*>(opaque);
            try
            {
                return sink->Write(buf, size);
            }
            catch (std::bad_alloc const&) // not through FFmpeg; and nothing with a hole in it may get into the file
            {
                sink->OutOfMemory();
                return AVERROR(ENOMEM);
            }
        }
        int64_t SeekCb(void* opaque, int64_t offset, int whence) { return static_cast<FileSink*>(opaque)->Seek(offset, whence); }

        struct PacketDeleter
        {
            void operator()(AVPacket* p) const { av_packet_free(&p); }
        };
        using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;

        // AAC from MPEG-TS has no configuration of its own: each packet says in its ADTS header what it is. The muxers take
        // it from the first packet written, which can come after the file's header. So the header gets it from the source's
        // first packets (and not from the stream's parameters, which for HE-AAC give the rate and channels after decoding).
        // Reads on in `in`, no further than FFmpeg does to find the streams.
        // With `dolby` also the first good packet of each (E-)AC-3 stream, which the MP4 muxer cannot write its header
        // without. It is looked for up to the end of the source: one that has none cannot go into the file.
        struct StreamStart
        {
            std::vector<uint8_t> config; // AAC
            PacketPtr packet;            // the one the configuration is from, or the first (E-)AC-3 one, as in the source
        };
        bool IsDolby(AVCodecParameters const* p) { return p->codec_id == AV_CODEC_ID_AC3 || p->codec_id == AV_CODEC_ID_EAC3; }
        std::map<int32_t, StreamStart> StreamStarts(AVFormatContext* in, std::vector<int32_t> const& streams, bool dolby)
        {
            std::map<int32_t, StreamStart> found;
            std::set<int32_t> wanted, wantedDolby;
            for (int32_t i : streams)
                if (dolby && i >= 0 && unsigned(i) < in->nb_streams && IsDolby(in->streams[i]->codecpar)) wantedDolby.insert(i);
            for (int32_t i : streams)
                if (i >= 0 && unsigned(i) < in->nb_streams && in->streams[i]->codecpar->codec_id == AV_CODEC_ID_AAC &&
                    in->streams[i]->codecpar->extradata_size == 0)
                    wanted.insert(i);
            AVBitStreamFilter const* f = av_bsf_get_by_name("aac_adtstoasc");
            PacketPtr p(av_packet_alloc());
            int64_t bytes = 0;
            bool aac = true;
            while (f && p)
            {
                if (aac && (wanted.empty() || bytes >= in->probesize))
                {
                    aac = false;
                    wanted.clear();
                    for (unsigned k = 0; k < in->nb_streams; ++k) // a long search reads no more than it must
                        if (!wantedDolby.count(int32_t(k))) in->streams[k]->discard = AVDISCARD_ALL;
                }
                if (!aac && wantedDolby.empty()) break;
                if (av_read_frame(in, p.get()) < 0) break;
                int32_t i = p->stream_index;
                bytes += p->size;
                uint8_t bsid = 0;
                uint16_t frameSize = 0;
                if (wantedDolby.count(i) && (p->pts != AV_NOPTS_VALUE || p->dts != AV_NOPTS_VALUE) &&
                    av_ac3_parse_header(p->data, size_t(p->size), &bsid, &frameSize) >= 0)
                {
                    found[i].packet.reset(av_packet_clone(p.get()));
                    wantedDolby.erase(i);
                }
                AVBSFContext* bsf = nullptr;
                PacketPtr whole(wanted.count(i) ? av_packet_clone(p.get()) : nullptr);
                if (whole && av_bsf_alloc(f, &bsf) >= 0 && avcodec_parameters_copy(bsf->par_in, in->streams[i]->codecpar) >= 0 &&
                    av_bsf_init(bsf) >= 0 && av_bsf_send_packet(bsf, p.get()) >= 0 && av_bsf_receive_packet(bsf, p.get()) >= 0)
                {
                    size_t size = 0;
                    uint8_t const* d = av_packet_get_side_data(p.get(), AV_PKT_DATA_NEW_EXTRADATA, &size);
                    if (d && size > 0)
                    {
                        found[i].config.assign(d, d + size);
                        found[i].packet = std::move(whole);
                        wanted.erase(i);
                    }
                }
                av_bsf_free(&bsf);
                av_packet_unref(p.get());
            }
            return found;
        }

        // ---- the writer -----------------------------------------------------------------------------------------

        class WriterImpl final : public Writer
        {
        public:
            ~WriterImpl() override { Release(); }

            Status Init(WriterOptions const& o);
            Status WriteVideo(Frame const& frame) override;
            Status CopyPacket(AVPacket const* packet, int32_t sourceStream) override;
            Status Finish() override;
            Status Suspend() override;
            uint64_t CommittedBytes() const override { return sink_.Committed(); }
            WriterIoStats Stats() const override { return sink_.Stats(); }
            std::string EncoderName() const override { return encoderName_; }
            std::vector<int32_t> CopiedStreams() const override
            {
                std::vector<int32_t> r;
                for (auto const& c : copies_) r.push_back(c.source);
                return r;
            }
            int64_t LastVideoPts() const override { return lastPieceVideoPts_.load(); }
            bool Joined(int32_t sourceStream) const override
            {
                return std::none_of(copies_.begin(), copies_.end(), [&](Copy const& c) { return c.source == sourceStream && !c.joined; });
            }
            bool AlreadyWritten(int64_t sourcePts) const override
            {
                if (opt_.videoUpTo == kNoTimestamp) return false;
                int64_t out = av_rescale_q(sourcePts - originVideo_, encTimeBase_, vst_->time_base);
                return out <= opt_.videoUpTo;
            }

        private:
            struct Copy
            {
                int32_t source = -1;
                AVStream* out = nullptr;
                AVRational sourceTimeBase{1, 1};
                int64_t origin = 0;               // the origin in the source stream's time base
                int64_t upTo = kNoTimestamp;      // resume: already in the file up to here (out time base)
                int64_t lastDts = kNoTimestamp;   // last queued, out time base
                AVBSFContext* bsf = nullptr;      // AAC with ADTS headers: takes them off
                PacketPtr first;                  // for bsf: the source's first packet, until one has been written
                size_t queued = 0;                // packets of it in queued_
                bool joined = false;              // resume: a packet the file holds was given again
                PacketPtr opening;                // MP4, not a resume: the first (E-)AC-3 packet (out time base), until written
            };

            Status Fail(Status s)
            {
                if (failed_.Ok()) failed_ = s;
                return failed_;
            }
            Status Drain(bool flush);       // encoder -> bsf -> muxer
            Status QueueVideoPacket(AVPacket* pkt); // null: no more come
            Status WriteVideoPacket(AVPacket* pkt);
            Status WriteCopiesUpTo(int64_t ts, AVRational tb, bool all);
            Status WriteOpenings();
            Status Cut();
            PacketPtr OutPacket(Copy const& c, AVPacket const* packet) const; // with the output's times and stream
            void Release();
            void Align(AVPacket* p); // notes the stream as written; MP4 append: see WriterOptions::trackShift
            bool FirstPieceReady() const;

            WriterOptions opt_;
            FileSink sink_;
            AVFormatContext* oc_ = nullptr;
            AVIOContext* avio_ = nullptr;
            AVCodecContext* enc_ = nullptr;
            AVBSFContext* bsf_ = nullptr;
            AVStream* vst_ = nullptr;
            SwsContext* sws_ = nullptr;
            AVRational encTimeBase_{1, 1};
            std::string encoderName_;

            PacketPtr held_;               // MP4: the last video packet, until the next one tells its duration
            std::vector<Copy> copies_;
            std::deque<PacketPtr> queued_; // copied packets waiting for the video to reach them (out time base)
            int64_t originVideo_ = 0;      // origin in the video time base

            int64_t lastFedPts_ = kNoTimestamp;
            std::deque<int64_t> fed_;      // encoder pts fed and not yet part of the written prefix
            std::set<int64_t> ahead_;      // written, but frames before them are not yet
            int64_t prefixPts_ = kNoTimestamp; // encoder pts up to which every frame is written
            int64_t lastCutPts_ = kNoTimestamp;
            int64_t pieceTicks_ = 1;
            int64_t lastVideoDts_ = kNoTimestamp; // encoder time base
            std::atomic<int64_t> lastPieceVideoPts_{kNoTimestamp};
            bool closed_ = false;
            Status failed_;
            std::vector<int64_t> align_; // per output stream; kNoTimestamp until its first packet
            std::vector<bool> wrote_;    // per output stream: a packet was written this session
            bool headerOut_ = false;     // MP4: the muxer's moov is out (the first flush writes only the moov)
        };

        // MP4: the moov is written with the first piece, and its edit lists come from each track's first packet; a
        // track with no packet by then would read back as starting at 0. So the first piece waits for a packet of
        // every audio track, for up to a minute of video. Subtitle tracks need no wait (the muxer starts a mov_text
        // track with an empty sample at 0 by itself).
        bool WriterImpl::FirstPieceReady() const
        {
            if (opt_.container != Container::Mp4 || headerOut_ || opt_.append) return true;
            if (prefixPts_ != kNoTimestamp && av_compare_ts(prefixPts_, encTimeBase_, 60, AVRational{1, 1}) >= 0) return true;
            for (auto const& c : copies_)
                if (c.out->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
                    (size_t(c.out->index) >= wrote_.size() || !wrote_[size_t(c.out->index)]))
                    return false;
            return true;
        }

        void WriterImpl::Align(AVPacket* p)
        {
            size_t s = size_t(p->stream_index);
            if (wrote_.size() <= s) wrote_.resize(s + 1, false);
            wrote_[s] = true;
            if (!opt_.append || opt_.container != Container::Mp4) return;
            if (align_.size() <= s) align_.resize(s + 1, kNoTimestamp);
            if (align_[s] == kNoTimestamp)
            {
                int64_t shift = s < opt_.trackShift.size() ? opt_.trackShift[s] : 0;
                int64_t pts = p->pts != AV_NOPTS_VALUE ? p->pts : p->dts;
                int64_t dts = p->dts != AV_NOPTS_VALUE ? p->dts : pts;
                align_[s] = (dts - pts) - shift;
            }
            if (p->pts != AV_NOPTS_VALUE) p->pts += align_[s];
            if (p->dts != AV_NOPTS_VALUE) p->dts += align_[s];
        }

        void WriterImpl::Release()
        {
            if (oc_)
            {
                avformat_free_context(oc_);
                oc_ = nullptr;
            }
            if (avio_)
            {
                av_freep(&avio_->buffer);
                avio_context_free(&avio_);
            }
            if (enc_) avcodec_free_context(&enc_);
            if (bsf_) av_bsf_free(&bsf_);
            for (auto& c : copies_)
                if (c.bsf) av_bsf_free(&c.bsf);
            if (sws_)
            {
                sws_freeContext(sws_);
                sws_ = nullptr;
            }
            queued_.clear();
            held_.reset();
            sink_.Close();
        }

        Status WriterImpl::Init(WriterOptions const& o)
        {
            opt_ = o;
            if (opt_.container == Container::Auto) opt_.container = Container::Mp4;
            if (opt_.width <= 0 || opt_.height <= 0 || (opt_.width & 1) || (opt_.height & 1))
                return Status::Error(Code::InvalidArgument, "The output size must be positive and even.");
            if (!opt_.timeBase.Valid()) return Status::Error(Code::InvalidArgument, "No time base given.");
            if (opt_.color.matrix == 2 || opt_.color.matrix == 0)
                opt_.color.matrix = opt_.height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
            opt_.color.fullRange = false;

            // The source: time origin, the copied streams' parameters, chapters and metadata.
            detail::Demuxer src;
            if (opt_.source)
            {
                Status s = src.Open(opt_.source->path, nullptr);
                if (!s) return s;
            }
            int64_t originUs = src.fmt && src.fmt->start_time != AV_NOPTS_VALUE ? src.fmt->start_time : 0;
            encTimeBase_ = AVRational{opt_.timeBase.num, opt_.timeBase.den};
            originVideo_ = av_rescale_q(originUs, AVRational{1, AV_TIME_BASE}, encTimeBase_);

            char const* muxer = opt_.container == Container::Mkv ? "matroska" : "mp4";
            int r = avformat_alloc_output_context2(&oc_, nullptr, muxer, nullptr);
            if (r < 0 || !oc_) return Status::Error(Code::Mux, std::string("The ") + muxer + " muxer is missing.");

            // The encoder: the asked one, else (Auto) the next.
            EncoderSetup es;
            es.width = opt_.width;
            es.height = opt_.height;
            es.sampleAspect = opt_.sampleAspect.Valid() ? opt_.sampleAspect : Rational{1, 1};
            es.color = opt_.color;
            es.timeBase = opt_.timeBase;
            es.frameRate = opt_.frameRate;
            es.keyframeSeconds = opt_.keyframeSeconds;
            es.globalHeader = (oc_->oformat->flags & AVFMT_GLOBALHEADER) != 0;
            es.encode = opt_.encode;
            std::string why;
            std::vector<std::string> candidates = EncoderCandidates(opt_.encode, opt_.encoderNameOverride, why);
            for (auto const& name : candidates)
            {
                std::string w;
                enc_ = OpenEncoder(name, es, w);
                if (enc_)
                {
                    encoderName_ = name;
                    break;
                }
                why += (why.empty() ? "" : "; ") + w;
            }
            if (!enc_ && opt_.encoderNameOverride.empty())
            {
                // A size the encoder cannot take: say so, with the ways out (FFmpeg's reason is only in its log).
                SizedEncoding sized;
                SizePolicy refuse;
                refuse.h265WhenH264TooLarge = false; // the encoding is already decided here: only the message is wanted
                Status st = ResolveEncodingForSize(opt_.encode, opt_.width, opt_.height, refuse, sized);
                if (st.code == Code::FrameSizeUnsupported) return st;
            }
            if (!enc_)
            {
                std::string m;
                if (candidates.empty())
                    m = why;
                else if (!opt_.encoderNameOverride.empty())
                    m = "The encoder " + opt_.encoderNameOverride + " cannot be opened (" + why + ").";
                else if (opt_.encode.codec == Codec::H265)
                    m = "H.265 needs the NVIDIA video encoder, which cannot be opened on this computer (" + why +
                        (kWindowsEncoder ? "); choose H.264, which can also use the Windows encoder." : ").");
                else if constexpr (!kWindowsEncoder)
                    m = "The NVIDIA video encoder cannot be opened on this computer (" + why + ").";
                else if (opt_.encode.encoder == Encoder::Nvidia)
                    m = "The NVIDIA video encoder cannot be opened on this computer (" + why + "); choose Auto or Windows.";
                else if (opt_.encode.encoder == Encoder::Windows)
                    m = "The Windows H.264 encoder cannot be opened (" + why + ").";
                else
                    m = "Neither the NVIDIA nor the Windows H.264 encoder can be opened (" + why + ").";
                return Status::Error(Code::EncoderMissing, m);
            }

            // Stream parameters before every keyframe, so a resumed part (a new encoder) carries its own. Only for the
            // codecs whose parameters are in-band units (another codec's extradata is no packet prefix).
            bool inBand = enc_->codec_id == AV_CODEC_ID_H264 || enc_->codec_id == AV_CODEC_ID_HEVC || enc_->codec_id == AV_CODEC_ID_MPEG4;
            if (AVBitStreamFilter const* f = inBand ? av_bsf_get_by_name("dump_extra") : nullptr)
            {
                if (av_bsf_alloc(f, &bsf_) >= 0)
                {
                    avcodec_parameters_from_context(bsf_->par_in, enc_);
                    bsf_->time_base_in = enc_->time_base;
                    av_opt_set(bsf_->priv_data, "freq", "keyframe", 0);
                    if (av_bsf_init(bsf_) < 0) av_bsf_free(&bsf_);
                }
            }

            vst_ = avformat_new_stream(oc_, nullptr);
            if (!vst_) return Status::Error(Code::Internal, "Out of memory.");
            avcodec_parameters_from_context(vst_->codecpar, enc_);
            vst_->time_base = enc_->time_base;
            vst_->avg_frame_rate = enc_->framerate;
            vst_->sample_aspect_ratio = enc_->sample_aspect_ratio;
            if (opt_.rotation % 360 != 0)
            {
                AVPacketSideData* sd = av_packet_side_data_new(&vst_->codecpar->coded_side_data, &vst_->codecpar->nb_coded_side_data,
                                                               AV_PKT_DATA_DISPLAYMATRIX, 9 * sizeof(int32_t), 0);
                // av_display_rotation_get of this matrix gives -rotation, the counter-clockwise angle the reader turns
                // back into a clockwise turn (Reader.cpp RotationOf).
                if (sd) av_display_rotation_set(reinterpret_cast<int32_t*>(sd->data), double(opt_.rotation));
            }
            if (src.fmt && opt_.source && opt_.source->videoStream >= 0)
            {
                AVStream* sv = src.fmt->streams[opt_.source->videoStream];
                if (auto* e = av_dict_get(sv->metadata, "language", nullptr, 0)) av_dict_set(&vst_->metadata, "language", e->value, 0);
            }

            // Copied streams.
            std::map<int32_t, StreamStart> starts;
            bool const firstMp4 = opt_.container == Container::Mp4 && !opt_.append;
            if (src.fmt) starts = StreamStarts(src.fmt, opt_.copyStreams, firstMp4);
            if (src.file.Failed()) return Status::Error(Code::Io, "Reading " + FileNameUtf8(opt_.source->path) + " failed.");
            for (size_t i = 0; i < opt_.copyStreams.size(); ++i)
            {
                int32_t si = opt_.copyStreams[i];
                if (!src.fmt || si < 0 || unsigned(si) >= src.fmt->nb_streams) continue;
                AVStream* in = src.fmt->streams[si];
                bool const dolby = IsDolby(in->codecpar);
                if (firstMp4 && dolby && !starts.count(si)) continue; // a track without sound (CopiedStreams tells)
                AVStream* out = avformat_new_stream(oc_, nullptr);
                if (!out) return Status::Error(Code::Internal, "Out of memory.");
                avcodec_parameters_copy(out->codecpar, in->codecpar);
                out->codecpar->codec_tag = 0;
                // MP4 append: the muxer starts a mov_text track it has seen no sample of with an empty sample at 0,
                // which in an appended session would put a blank cue at the start of the timeline. The session's own
                // moov is dropped (the file keeps its first header), so the track is declared as another subtitle
                // codec that the muxer passes through as it is; the samples are copied unchanged either way.
                if (opt_.append && opt_.container == Container::Mp4 && out->codecpar->codec_id == AV_CODEC_ID_MOV_TEXT)
                    out->codecpar->codec_id = AV_CODEC_ID_DVD_SUBTITLE;
                // The same for (E-)AC-3: the muxer cannot write its moov, and so no piece, before the first such packet, which
                // can be far off after a resume in a gap. (Short E-AC-3 frames are then not joined to samples of 1536.)
                if (opt_.append && opt_.container == Container::Mp4 && dolby)
                {
                    out->codecpar->codec_id = AV_CODEC_ID_DTS;
                    // Unknown when the sound of a TS starts late, and the muxer asks for one. This header is dropped: any does.
                    if (out->codecpar->sample_rate <= 0) out->codecpar->sample_rate = 48000;
                }
                std::vector<uint8_t> config = starts.count(si) ? starts[si].config : std::vector<uint8_t>{};
                // MKV append: the muxer does not start without a configuration. This header is dropped, so when none was found
                // any does (AAC-LC, 48 kHz, stereo).
                if (opt_.append && opt_.container == Container::Mkv && out->codecpar->codec_id == AV_CODEC_ID_AAC &&
                    out->codecpar->extradata_size == 0 && config.empty())
                    config = {0x11, 0x90};
                if (!config.empty())
                {
                    out->codecpar->extradata = static_cast<uint8_t*>(av_mallocz(config.size() + AV_INPUT_BUFFER_PADDING_SIZE));
                    if (!out->codecpar->extradata) return Status::Error(Code::Internal, "Out of memory.");
                    std::memcpy(out->codecpar->extradata, config.data(), config.size());
                    out->codecpar->extradata_size = int(config.size());
                }
                out->time_base = in->time_base;
                out->disposition = in->disposition;
                av_dict_copy(&out->metadata, in->metadata, 0);
                Copy c;
                c.source = si;
                c.out = out;
                c.sourceTimeBase = in->time_base;
                c.origin = av_rescale_q(originUs, AVRational{1, AV_TIME_BASE}, in->time_base);
                // AAC without extradata has ADTS headers (MPEG-TS), which MP4 does not take; the muxer takes them off by
                // itself only when it does not write fragments. The Matroska muxer always does, but then it also writes the
                // configuration again, over what follows it in a header that had it from the start.
                if (in->codecpar->codec_id == AV_CODEC_ID_AAC && in->codecpar->extradata_size == 0 &&
                    (opt_.container == Container::Mp4 || starts.count(si)))
                {
                    AVBitStreamFilter const* f = av_bsf_get_by_name("aac_adtstoasc");
                    r = f ? av_bsf_alloc(f, &c.bsf) : AVERROR_BSF_NOT_FOUND;
                    if (r >= 0) r = avcodec_parameters_copy(c.bsf->par_in, in->codecpar);
                    if (r >= 0) c.bsf->time_base_in = in->time_base;
                    if (r >= 0) r = av_bsf_init(c.bsf);
                    if (r < 0)
                    {
                        av_bsf_free(&c.bsf);
                        return Status::Error(Code::Mux, "The AAC sound cannot be prepared (" + AvErrorText(r) + ").");
                    }
                    if (starts.count(si)) c.first = std::move(starts[si].packet);
                }
                if (firstMp4 && dolby) c.opening = std::move(starts[si].packet);
                copies_.push_back(std::move(c));
            }
            // Chapters and the file's own metadata (not the old muxer's).
            if (src.fmt)
            {
                av_dict_copy(&oc_->metadata, src.fmt->metadata, 0);
                for (char const* k : {"encoder", "major_brand", "minor_version", "compatible_brands", "creation_time"})
                    av_dict_set(&oc_->metadata, k, nullptr, 0);
                // MP4 append: the file has its chapters already, and the muxer would write them again as samples of its
                // chapter track.
                bool chapters = !opt_.append || opt_.container != Container::Mp4;
                for (unsigned i = 0; chapters && i < src.fmt->nb_chapters; ++i)
                {
                    AVChapter const* ch = src.fmt->chapters[i];
                    int64_t origin = av_rescale_q(originUs, AVRational{1, AV_TIME_BASE}, ch->time_base);
                    char const* title = nullptr;
                    if (auto* e = av_dict_get(ch->metadata, "title", nullptr, 0)) title = e->value;
                    // As ffmpeg itself copies chapters: libavformat has no public constructor for them.
                    auto* chapter = static_cast<AVChapter*>(av_mallocz(sizeof(AVChapter)));
                    if (!chapter) break;
                    chapter->id = ch->id;
                    chapter->time_base = ch->time_base;
                    chapter->start = std::max<int64_t>(0, ch->start - origin);
                    chapter->end = std::max<int64_t>(chapter->start, ch->end - origin);
                    if (title) av_dict_set(&chapter->metadata, "title", title, 0);
                    if (av_dynarray_add_nofree(&oc_->chapters, reinterpret_cast<int*>(&oc_->nb_chapters), chapter) < 0)
                    {
                        av_dict_free(&chapter->metadata);
                        av_free(chapter);
                        break;
                    }
                }
            }
            if (!opt_.note.empty())
            {
                auto const* had = av_dict_get(oc_->metadata, "comment", nullptr, 0);
                std::string comment = had && had->value ? had->value : "";
                if (comment.find(opt_.note) == std::string::npos) comment += (comment.empty() ? "" : "; ") + opt_.note; // (a result as the source has it)
                av_dict_set(&oc_->metadata, "comment", comment.c_str(), 0);
            }
            src.Close();

            // Resume thresholds.
            opt_.copiedUpTo.resize(opt_.copyStreams.size(), kNoTimestamp);
            for (size_t i = 0, k = 0; i < opt_.copyStreams.size() && k < copies_.size(); ++i)
                if (copies_[k].source == opt_.copyStreams[i]) copies_[k++].upTo = opt_.copiedUpTo[i];

            // The file and the muxer's I/O.
            Status s = sink_.Open(opt_.path, opt_.append, opt_.container);
            if (!s) return s;
            constexpr int kAvioBuffer = 1 << 16;
            auto* buffer = static_cast<uint8_t*>(av_malloc(kAvioBuffer));
            if (buffer) avio_ = avio_alloc_context(buffer, kAvioBuffer, 1, &sink_, nullptr, &WritePacketCb, opt_.append ? nullptr : &SeekCb);
            if (!avio_)
            {
                av_free(buffer);
                return Status::Error(Code::Internal, "Out of memory.");
            }
            avio_->seekable = opt_.append ? 0 : AVIO_SEEKABLE_NORMAL;
            oc_->pb = avio_;
            oc_->flags |= AVFMT_FLAG_CUSTOM_IO;
            oc_->flags |= AVFMT_FLAG_BITEXACT; // no encoder version strings: both parts of a resumed file alike

            AVDictionary* mo = nullptr;
            if (opt_.container == Container::Mp4)
            {
                std::string flags = "+frag_custom+delay_moov+default_base_moof";
                if (opt_.append)
                    flags += "+frag_discont+skip_trailer";
                else if (opt_.finalizeStandard)
                    flags += "+hybrid_fragmented";
                else
                    flags += "+skip_trailer";
                av_dict_set(&mo, "movflags", flags.c_str(), 0);
                if (opt_.append)
                {
                    av_dict_set_int(&mo, "fragment_index", std::max(1, opt_.nextFragmentIndex), 0);
                    // The file has its timecode track already; made again it would take the number of the chapter track left out here.
                    av_dict_set_int(&mo, "write_tmcd", 0, 0);
                }
            }
            else
            {
                // Clusters end only where the writer cuts a piece; timestamps are written as they are.
                av_dict_set_int(&mo, "cluster_size_limit", INT_MAX, 0);
                av_dict_set_int(&mo, "cluster_time_limit", INT64_MAX / 2, 0);
                oc_->avoid_negative_ts = AVFMT_AVOID_NEG_TS_DISABLED;
            }
            r = avformat_write_header(oc_, &mo);
            av_dict_free(&mo);
            if (r < 0) return Status::Error(Code::Mux, "The output file cannot be started (" + AvErrorText(r) + ").");
            if (opt_.container == Container::Mp4)
            {
                // MP4 keeps a track's start in milliseconds (edit list), so what a resume reads back can be up to 1 ms early.
                auto ms = [](AVRational tb) { return av_rescale_q(1, AVRational{1, 1000}, tb); };
                if (opt_.videoUpTo != kNoTimestamp) opt_.videoUpTo += ms(vst_->time_base);
                for (auto& c : copies_)
                    if (c.upTo != kNoTimestamp) c.upTo += ms(c.out->time_base);
            }
            for (auto& c : copies_)
            {
                if (c.upTo != kNoTimestamp) c.lastDts = c.upTo;
                if (!c.opening) continue;
                c.opening = OutPacket(c, c.opening.get());
                if (!c.opening) return Status::Error(Code::Internal, "Out of memory.");
            }

            pieceTicks_ = std::max<int64_t>(1, av_rescale_q(int64_t(std::llround(opt_.pieceSeconds * 1000.0)), AVRational{1, 1000}, encTimeBase_));
            return Status::Success();
        }

        Status WriterImpl::WriteVideo(Frame const& frame)
        {
            if (!failed_.Ok()) return failed_;
            if (closed_) return Status::Error(Code::InvalidArgument, "The writer is closed.");
            if (frame.Empty() || frame.width != opt_.width || frame.height != opt_.height)
                return Status::Error(Code::InvalidArgument, "A frame of the wrong size was given to the writer.");
            int64_t pts = frame.pts - originVideo_;
            if (frame.pts == kNoTimestamp || (lastFedPts_ != kNoTimestamp && pts <= lastFedPts_))
                return Status::Error(Code::InvalidArgument, "Frame timestamps must increase.");

            AVPixelFormat srcFormat = AV_PIX_FMT_NONE;
            switch (frame.format)
            {
            case PixelFormat::Rgb24: srcFormat = AV_PIX_FMT_RGB24; break;
            case PixelFormat::Bgra32: srcFormat = AV_PIX_FMT_BGRA; break;
            case PixelFormat::Yuv420p: srcFormat = AV_PIX_FMT_YUV420P; break;
            case PixelFormat::Yuv420p10: srcFormat = AV_PIX_FMT_YUV420P10LE; break;
            case PixelFormat::Nv12: srcFormat = AV_PIX_FMT_NV12; break;
            case PixelFormat::P010: srcFormat = AV_PIX_FMT_P010LE; break;
            case PixelFormat::None: break;
            }
            if (srcFormat == AV_PIX_FMT_NONE) return Status::Error(Code::InvalidArgument, "The frame has no pixel format.");
            bool rgbIn = frame.format == PixelFormat::Rgb24 || frame.format == PixelFormat::Bgra32;
            if (!sws_)
            {
                sws_ = sws_getContext(frame.width, frame.height, srcFormat, enc_->width, enc_->height, enc_->pix_fmt,
                                      SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INP, nullptr, nullptr, nullptr);
                if (!sws_) return Fail(Status::Error(Code::Internal, "The frame cannot be converted for the encoder."));
                int const* table = sws_getCoefficients(opt_.color.matrix == AVCOL_SPC_BT2020_CL ? AVCOL_SPC_BT2020_NCL : opt_.color.matrix);
                sws_setColorspaceDetails(sws_, table, rgbIn ? 1 : (frame.color.fullRange ? 1 : 0), table, 0, 0, 1 << 16, 1 << 16);
            }
            AVFrame* f = av_frame_alloc();
            if (!f) return Fail(Status::Error(Code::Internal, "Out of memory."));
            f->format = enc_->pix_fmt;
            f->width = enc_->width;
            f->height = enc_->height;
            if (av_frame_get_buffer(f, 0) < 0)
            {
                av_frame_free(&f);
                return Fail(Status::Error(Code::Internal, "Out of memory."));
            }
            uint8_t const* planes[4] = {frame.data[0], frame.data[1], frame.data[2], nullptr};
            int strides[4] = {int(frame.stride[0]), int(frame.stride[1]), int(frame.stride[2]), 0};
            sws_scale(sws_, planes, strides, 0, frame.height, f->data, f->linesize);
            f->pts = pts;
            f->sample_aspect_ratio = enc_->sample_aspect_ratio;
            f->color_primaries = enc_->color_primaries;
            f->color_trc = enc_->color_trc;
            f->colorspace = enc_->colorspace;
            f->color_range = AVCOL_RANGE_MPEG;
            fed_.push_back(pts);
            lastFedPts_ = pts;
            if (lastCutPts_ == kNoTimestamp) lastCutPts_ = pts;
            int r = avcodec_send_frame(enc_, f);
            av_frame_free(&f);
            if (r < 0) return Fail(Status::Error(Code::Encode, "The encoder refused a frame (" + AvErrorText(r) + ")."));
            return Drain(false);
        }

        Status WriterImpl::Drain(bool flush)
        {
            if (flush)
            {
                int r = avcodec_send_frame(enc_, nullptr);
                if (r < 0 && r != AVERROR_EOF) return Fail(Status::Error(Code::Encode, "The encoder cannot be drained (" + AvErrorText(r) + ")."));
            }
            AVPacket* pkt = av_packet_alloc();
            if (!pkt) return Fail(Status::Error(Code::Internal, "Out of memory."));
            Status result;
            for (;;)
            {
                int r = avcodec_receive_packet(enc_, pkt);
                if (r == AVERROR(EAGAIN) || r == AVERROR_EOF)
                {
                    if (r == AVERROR_EOF && bsf_)
                    {
                        // Drain the bitstream filter too.
                        av_bsf_send_packet(bsf_, nullptr);
                        while (av_bsf_receive_packet(bsf_, pkt) >= 0)
                        {
                            result = QueueVideoPacket(pkt);
                            av_packet_unref(pkt);
                            if (!result) break;
                        }
                    }
                    break;
                }
                if (r < 0)
                {
                    result = Fail(Status::Error(Code::Encode, "Encoding failed (" + AvErrorText(r) + ")."));
                    break;
                }
                if (bsf_)
                {
                    if (av_bsf_send_packet(bsf_, pkt) < 0)
                    {
                        av_packet_unref(pkt);
                        continue;
                    }
                    while (av_bsf_receive_packet(bsf_, pkt) >= 0)
                    {
                        result = QueueVideoPacket(pkt);
                        av_packet_unref(pkt);
                        if (!result) break;
                    }
                }
                else
                {
                    result = QueueVideoPacket(pkt);
                    av_packet_unref(pkt);
                }
                if (!result) break;
            }
            av_packet_free(&pkt);
            if (flush && result) result = QueueVideoPacket(nullptr);
            return result;
        }

        // MP4: the muxer starts each fragment where the last frame of the one before ends. The encoders give no durations
        // and the muxer would take the average one, which with a variable frame rate puts the first frame of a piece at a
        // wrong time. So each packet is written when the next one has come, with the true distance as its duration.
        Status WriterImpl::QueueVideoPacket(AVPacket* pkt)
        {
            if (opt_.container != Container::Mp4) return pkt ? WriteVideoPacket(pkt) : Status::Success();
            PacketPtr last = std::move(held_);
            if (pkt)
            {
                held_.reset(av_packet_alloc());
                if (!held_) return Fail(Status::Error(Code::Internal, "Out of memory."));
                av_packet_move_ref(held_.get(), pkt);
                if (last && held_->dts != AV_NOPTS_VALUE && last->dts != AV_NOPTS_VALUE && held_->dts > last->dts)
                    last->duration = held_->dts - last->dts;
            }
            return last ? WriteVideoPacket(last.get()) : Status::Success();
        }

        Status WriterImpl::WriteVideoPacket(AVPacket* pkt)
        {
            int64_t pts = pkt->pts;
            int64_t dts = pkt->dts != AV_NOPTS_VALUE ? pkt->dts : pts;
            // Copies due before this packet's decode time.
            Status s = WriteCopiesUpTo(dts, encTimeBase_, false);
            if (!s) return s;
            pkt->stream_index = vst_->index;
            av_packet_rescale_ts(pkt, encTimeBase_, vst_->time_base);
            Align(pkt);
            int r = av_write_frame(oc_, pkt);
            if (r < 0)
            {
                Status e = sink_.Error();
                return Fail(!e.Ok() ? e : Status::Error(Code::Mux, "Writing a video packet failed (" + AvErrorText(r) + ")."));
            }
            lastVideoDts_ = dts;
            // The written prefix in presentation order.
            ahead_.insert(pts);
            while (!fed_.empty() && ahead_.count(fed_.front()))
            {
                ahead_.erase(fed_.front());
                prefixPts_ = fed_.front();
                fed_.pop_front();
            }
            if (ahead_.empty() && prefixPts_ != kNoTimestamp && prefixPts_ - lastCutPts_ >= pieceTicks_ && FirstPieceReady())
                return Cut();
            return Status::Success();
        }

        // Writes the queued copies whose decode time is at or before ts (tb), or all of them.
        Status WriterImpl::WriteCopiesUpTo(int64_t ts, AVRational tb, bool all)
        {
            while (!queued_.empty())
            {
                // The earliest queued packet first. Each stream's are queued in time order: only its first one can be it.
                auto best = queued_.begin();
                std::vector<bool> seen(oc_->nb_streams, false);
                auto left = std::count_if(copies_.begin(), copies_.end(), [](Copy const& c) { return c.queued > 0; });
                for (auto it = queued_.begin(); it != queued_.end() && left > 0; ++it)
                {
                    if (seen[size_t((*it)->stream_index)]) continue;
                    seen[size_t((*it)->stream_index)] = true;
                    --left;
                    AVStream const* a = oc_->streams[(*it)->stream_index];
                    AVStream const* b = oc_->streams[(*best)->stream_index];
                    if (av_compare_ts((*it)->dts, a->time_base, (*best)->dts, b->time_base) < 0) best = it;
                }
                AVStream const* st = oc_->streams[(*best)->stream_index];
                if (!all && av_compare_ts((*best)->dts, st->time_base, ts, tb) > 0) break;
                PacketPtr p = std::move(*best);
                queued_.erase(best);
                bool damaged = false;
                for (auto& c : copies_)
                    if (c.out->index == p->stream_index) --c.queued;
                for (auto& c : copies_)
                    if (c.bsf && c.out->index == p->stream_index)
                    {
                        // After a resume the stream goes on without its first packet. With a channel table, which often only
                        // that one has, the filter takes no other before it has seen it.
                        if (c.first && (c.first->size != p->size || std::memcmp(c.first->data, p->data, size_t(p->size)) != 0) &&
                            av_bsf_send_packet(c.bsf, c.first.get()) >= 0)
                            av_bsf_receive_packet(c.bsf, c.first.get());
                        c.first.reset();
                        // One packet in, one out; a damaged header: the packet is dropped.
                        damaged = av_bsf_send_packet(c.bsf, p.get()) < 0 || av_bsf_receive_packet(c.bsf, p.get()) < 0;
                        if (c.out->codecpar->extradata_size > 0) // the header has the configuration already
                            av_packet_side_data_remove(p->side_data, &p->side_data_elems, AV_PKT_DATA_NEW_EXTRADATA);
                    }
                if (damaged) continue;
                for (auto& c : copies_)
                    if (c.opening && c.out->index == p->stream_index && p->dts >= c.opening->dts) c.opening.reset();
                Align(p.get());
                int r = av_write_frame(oc_, p.get());
                if (r < 0)
                {
                    Status e = sink_.Error();
                    return Fail(!e.Ok() ? e : Status::Error(Code::Mux, "Copying a packet failed (" + AvErrorText(r) + ")."));
                }
            }
            return Status::Success();
        }

        // The MP4 muxer cannot write its header before it has seen a packet of each (E-)AC-3 track. Where that sound starts
        // later than the first piece ends, its first packet goes into this piece, at its own time.
        Status WriterImpl::WriteOpenings()
        {
            for (auto& c : copies_)
            {
                if (!c.opening) continue;
                PacketPtr p = std::move(c.opening);
                c.upTo = p->pts;
                c.queued -= std::erase_if(queued_, [&](PacketPtr const& q) { return q->stream_index == p->stream_index && q->dts <= p->dts; });
                Align(p.get());
                int r = av_write_frame(oc_, p.get());
                if (r < 0) return Fail(Status::Error(Code::Mux, "Copying a packet failed (" + AvErrorText(r) + ")."));
            }
            return Status::Success();
        }

        Status WriterImpl::Cut()
        {
            Status s = WriteCopiesUpTo(prefixPts_, encTimeBase_, false);
            if (!s) return s;
            int r = 0;
            if (opt_.container == Container::Mp4 && !headerOut_)
            {
                s = WriteOpenings();
                if (!s) return s;
                r = av_write_frame(oc_, nullptr); // delay_moov: the first flush writes only the moov
                headerOut_ = true;
            }
            if (r >= 0) r = av_write_frame(oc_, nullptr); // ends the fragment or cluster
            if (r < 0)
            {
                Status e = sink_.Error();
                return Fail(!e.Ok() ? e : Status::Error(Code::Mux, "Ending a piece failed (" + AvErrorText(r) + ")."));
            }
            // The muxer would start each track's next fragment where the last one ended. After a gap in the sound that is too
            // early: with frag_discont, which holds for one fragment, it starts at its first packet's own time.
            if (opt_.container == Container::Mp4) av_opt_set(oc_->priv_data, "movflags", "+frag_discont", 0);
            avio_flush(oc_->pb);
            // The MP4 muxer does not report that it could not write its header. Without one no piece can be read.
            if (!sink_.PieceReady())
            {
                Status e = sink_.Error();
                bool const sound = std::any_of(copies_.begin(), copies_.end(), [](Copy const& c) { return c.out->codecpar->codec_type == AVMEDIA_TYPE_AUDIO; });
                return Fail(!e.Ok() ? e : Status::Error(Code::Mux, sound ? "The output file cannot be started: a sound track does not fit into an MP4. Choose MKV."
                                                                         : "The output file cannot be started as an MP4. Choose MKV."));
            }
            s = sink_.Commit();
            if (!s) return Fail(s);
            sink_.CountPiece();
            lastCutPts_ = prefixPts_;
            lastPieceVideoPts_ = prefixPts_ + originVideo_;
            return Status::Success();
        }

        PacketPtr WriterImpl::OutPacket(Copy const& c, AVPacket const* packet) const
        {
            PacketPtr p(av_packet_clone(packet));
            if (!p) return p;
            if (p->dts == AV_NOPTS_VALUE) p->dts = p->pts;
            if (p->pts == AV_NOPTS_VALUE) p->pts = p->dts;
            p->pts -= c.origin;
            p->dts -= c.origin;
            av_packet_rescale_ts(p.get(), c.sourceTimeBase, c.out->time_base);
            p->stream_index = c.out->index;
            p->pos = -1;
            return p;
        }

        Status WriterImpl::CopyPacket(AVPacket const* packet, int32_t sourceStream)
        {
            if (!failed_.Ok()) return failed_;
            if (closed_ || !packet) return Status::Success();
            Copy* c = nullptr;
            for (auto& x : copies_)
                if (x.source == sourceStream) c = &x;
            if (!c) return Status::Success();
            if (packet->pts == AV_NOPTS_VALUE && packet->dts == AV_NOPTS_VALUE) return Status::Success();
            PacketPtr p = OutPacket(*c, packet);
            if (!p) return Fail(Status::Error(Code::Internal, "Out of memory."));
            if (c->upTo != kNoTimestamp && p->pts <= c->upTo) c->joined = true;
            // A resume's seek can start over from further back, before any frame has come: what it gives now takes the place of
            // what is queued, which can begin with a cut packet (sound in a TS or VOB is put together from the seek point on).
            if (opt_.append && lastFedPts_ == kNoTimestamp && c->lastDts != kNoTimestamp && p->dts < c->lastDts)
            {
                c->queued -= std::erase_if(queued_, [&](PacketPtr const& q) { return q->stream_index == p->stream_index && q->dts >= p->dts; });
                c->lastDts = c->upTo;
            }
            // Given again after a seek, already in the file (resume), or not moving forward: dropped.
            if (c->lastDts != kNoTimestamp && p->dts < c->lastDts) return Status::Success();
            if (p->dts == c->lastDts)
            {
                // MKV may hold several packets with one timestamp (TrueHD has 1200 a second, MKV's clock is 1 ms): only the
                // same one again is dropped. A seek comes before any frame, so what it gives again is still queued.
                if (!(oc_->oformat->flags & AVFMT_TS_NONSTRICT)) return Status::Success();
                for (auto const& q : queued_)
                    if (q->stream_index == p->stream_index && q->dts == p->dts && q->size == p->size &&
                        std::memcmp(q->data, p->data, size_t(p->size)) == 0)
                        return Status::Success();
            }
            if (c->upTo != kNoTimestamp && p->pts <= c->upTo) return Status::Success();
            c->lastDts = p->dts;
            queued_.push_back(std::move(p));
            ++c->queued;
            return Status::Success();
        }

        Status WriterImpl::Finish()
        {
            if (!failed_.Ok()) return failed_;
            if (closed_) return Status::Error(Code::InvalidArgument, "The writer is closed.");
            Status s = Drain(true);
            if (!s) return s;
            s = WriteCopiesUpTo(0, AVRational{1, 1}, true);
            if (!s) return s;
            int r = av_write_trailer(oc_);
            if (r < 0)
            {
                Status e = sink_.Error();
                return Fail(!e.Ok() ? e : Status::Error(Code::Mux, "The output file cannot be finished (" + AvErrorText(r) + ")."));
            }
            avio_flush(oc_->pb);
            s = sink_.Commit();
            if (!s) return Fail(s);
            if (prefixPts_ != kNoTimestamp && !sink_.HasPieces())
                return Fail(Status::Error(Code::Mux, "The resumed part of the video could not be written."));
            if (prefixPts_ != kNoTimestamp) lastPieceVideoPts_ = prefixPts_ + originVideo_;
            closed_ = true;
            sink_.Close();
            return Status::Success();
        }

        Status WriterImpl::Suspend()
        {
            if (!failed_.Ok()) return failed_;
            if (closed_) return Status::Success();
            Status s = Drain(true);
            if (!s) return s;
            if (prefixPts_ != kNoTimestamp && prefixPts_ + originVideo_ != lastPieceVideoPts_)
            {
                s = Cut();
                if (!s) return s;
            }
            closed_ = true;
            sink_.Close(); // no trailer: the file ends with its last whole piece and can be appended to
            return Status::Success();
        }
    }

    Status Writer::Open(WriterOptions const& options, std::unique_ptr<Writer>& out)
    {
        out.reset();
        Status s = LoadFFmpeg();
        if (!s) return s;
        auto w = std::make_unique<WriterImpl>();
        s = w->Init(options);
        if (!s) return s;
        out = std::move(w);
        return Status::Success();
    }

    Status ProbeEncoders(EncoderAvailability& out)
    {
        out = {};
        Status s = LoadFFmpeg();
        if (!s) return s;
        EncoderSetup es;
        es.width = 256;
        es.height = 144;
        es.timeBase = {1, 25};
        es.frameRate = {25, 1};
        es.color = {1, 1, 1, false};
        auto tryOpen = [&](char const* name, Codec codec, int depth) {
            es.encode.codec = codec;
            es.encode.bitDepth = depth;
            std::string why;
            AVCodecContext* c = OpenEncoder(name, es, why);
            if (c)
            {
                avcodec_free_context(&c);
                return true;
            }
            out.detail += why + "\n";
            return false;
        };
        out.nvidiaH264 = tryOpen("h264_nvenc", Codec::H264, 8);
        out.nvidiaH265 = tryOpen("hevc_nvenc", Codec::H265, 8);
        out.nvidiaH265Main10 = out.nvidiaH265 && tryOpen("hevc_nvenc", Codec::H265, 10);
        out.windowsH264 = kWindowsEncoder && tryOpen("h264_mf", Codec::H264, 8);
        return Status::Success();
    }

    // ---- frame-size limits ----------------------------------------------------------------------------------------

    namespace
    {
        int64_t Macroblocks(int32_t w, int32_t h) { return int64_t((w + 15) / 16) * ((h + 15) / 16); }

        std::string Thousands(int64_t v)
        {
            std::string s = std::to_string(v);
            for (int i = int(s.size()) - 3; i > 0; i -= 3) s.insert(size_t(i), ",");
            return s;
        }

        std::string SizeText(int32_t w, int32_t h) { return std::to_string(w) + " x " + std::to_string(h); }

        std::string EncoderText(Codec c, Encoder e)
        {
            std::string const codec = c == Codec::H265 ? "H.265" : "H.264";
            return (e == Encoder::Windows ? "the Windows " : "the NVIDIA ") + codec + " encoder";
        }

        // FFmpeg's log, caught while an encoder is opened to learn its limits (NVENC says "Width 4800 exceeds 4096").
        std::mutex g_limitMutex;
        thread_local std::string* g_caught = nullptr; // the asking thread's: decoders on other threads log meanwhile
        void CatchLog(void*, int, char const* fmt, va_list vl)
        {
            if (!g_caught) return;
            char line[512];
            std::vsnprintf(line, sizeof line, fmt, vl);
            *g_caught += line;
        }

        // The number after "<what> <n> exceeds " in the caught log; 0 when the message is not there.
        int32_t Exceeds(std::string const& log, char const* what)
        {
            size_t p = log.find(what);
            if (p == std::string::npos) return 0;
            p = log.find("exceeds ", p);
            if (p == std::string::npos) return 0;
            return std::atoi(log.c_str() + p + 8);
        }

        // Opens NVENC at w x h; true when it opened. `log` gets what FFmpeg logged meanwhile.
        bool OpenNvencAt(Codec codec, int32_t bitDepth, int32_t w, int32_t h, std::string& log, std::string& why)
        {
            EncoderSetup es;
            es.width = w;
            es.height = h;
            es.timeBase = {1, 25};
            es.frameRate = {25, 1};
            es.color = {1, 1, 1, false};
            es.encode.codec = codec;
            es.encode.bitDepth = bitDepth;
            log.clear();
            g_caught = &log;
            av_log_set_callback(CatchLog);
            AVCodecContext* c = OpenEncoder(codec == Codec::H265 ? "hevc_nvenc" : "h264_nvenc", es, why);
            av_log_set_callback(av_log_default_callback);
            g_caught = nullptr;
            if (!c) return false;
            avcodec_free_context(&c);
            return true;
        }
    }

    bool FrameSizeLimit::Fits(int32_t width, int32_t height) const
    {
        if (maxWidth > 0 && width > maxWidth) return false;
        if (maxHeight > 0 && height > maxHeight) return false;
        if (maxMacroblocks > 0 && Macroblocks(width, height) > maxMacroblocks) return false;
        return true;
    }

    std::string FrameSizeLimit::Text() const
    {
        if (maxMacroblocks > 0 && maxWidth == 0 && maxHeight == 0)
            return Thousands(maxMacroblocks) + " macroblocks of 16 x 16, such as 8192 x 4352";
        std::string t = maxWidth > 0 || maxHeight > 0 ? SizeText(maxWidth, maxHeight) : "any size";
        if (maxMacroblocks > 0) t += ", at most " + Thousands(maxMacroblocks) + " macroblocks of 16 x 16";
        return t;
    }

    FrameSizeLimit KnownFrameSizeLimit(Codec codec, Encoder encoder)
    {
        FrameSizeLimit l;
        if (encoder == Encoder::Windows) l.maxMacroblocks = 139264; // H.264 level 6.2 (MaxFS)
        else if (codec == Codec::H265) l.maxWidth = l.maxHeight = 8192;
        else l.maxWidth = l.maxHeight = 4096;
        return l;
    }

    Status QueryFrameSizeLimit(Codec codec, int32_t bitDepth, Encoder encoder, FrameSizeLimit& out)
    {
        out = KnownFrameSizeLimit(codec, encoder);
        if (encoder == Encoder::Windows) return Status::Success();
        int32_t const depth = codec == Codec::H265 && bitDepth == 10 ? 10 : 8;
        Status s = LoadFFmpeg();
        if (!s) return s;
        std::lock_guard<std::mutex> lock(g_limitMutex);
        static std::map<int, std::pair<Status, FrameSizeLimit>> remembered;
        int const key = (codec == Codec::H265 ? 100 : 0) + depth;
        if (auto it = remembered.find(key); it != remembered.end())
        {
            out = it->second.second;
            return it->second.first;
        }
        // A frame wider (then taller) than any card takes: FFmpeg's NVENC wrapper checks the card's limits before it
        // starts a session and logs the one that is exceeded. 16384 is beyond every NVENC limit known.
        std::string log, why;
        FrameSizeLimit l;
        l.asked = true;
        bool opened = OpenNvencAt(codec, depth, 16384, 256, log, why);
        l.maxWidth = opened ? 16384 : Exceeds(log, "Width");
        if (l.maxWidth > 0)
        {
            opened = OpenNvencAt(codec, depth, 256, 16384, log, why);
            l.maxHeight = opened ? 16384 : Exceeds(log, "Height");
        }
        Status r = Status::Success();
        if (l.maxWidth > 0 && l.maxHeight > 0)
            out = l;
        else
            r = Status::Error(Code::EncoderMissing, "The NVIDIA encoder cannot be opened on this computer (" + why + ").");
        remembered[key] = {r, out};
        return r;
    }

    Status ResolveEncodingForSize(EncodeSettings const& asked, int32_t width, int32_t height, SizePolicy const& policy, SizedEncoding& out)
    {
        out = {};
        out.encode = asked;
        EncoderAvailability const* av = policy.availability;
        // limit and availability of one encoder: from the caller's list, by asking NVENC, or from the table
        auto limitOf = [&](Codec c, int32_t depth, Encoder e, bool& available) {
            FrameSizeLimit l = KnownFrameSizeLimit(c, e);
            if (e == Encoder::Windows)
                available = kWindowsEncoder && (!av || (c == Codec::H264 && av->windowsH264));
            else if (av)
                available = c == Codec::H264 ? av->nvidiaH264 : depth == 10 ? av->nvidiaH265Main10 : av->nvidiaH265;
            else
                available = true;
            if (available && policy.askEncoders && e != Encoder::Windows)
                available = QueryFrameSizeLimit(c, depth, e, l).Ok();
            return l;
        };
        int32_t const depth = asked.codec == Codec::H265 ? asked.bitDepth : 8;
        bool nvAvailable = true, mfAvailable = true;
        Encoder used = asked.encoder == Encoder::Windows ? Encoder::Windows : Encoder::Nvidia;
        FrameSizeLimit own = limitOf(asked.codec, depth, used, used == Encoder::Windows ? mfAvailable : nvAvailable);
        // NVENC missing on Auto: the writer falls back to Windows as before, so Windows' limit is the one that counts.
        if (kWindowsEncoder && asked.encoder == Encoder::Auto && asked.codec == Codec::H264 && !nvAvailable)
        {
            used = Encoder::Windows;
            own = limitOf(Codec::H264, 8, Encoder::Windows, mfAvailable);
        }
        out.limit = out.askedLimit = own;
        if (own.Fits(width, height)) return Status::Success();
        // Without Windows' encoder a smaller size is no way out when NVIDIA's cannot be opened.
        if (!kWindowsEncoder && !nvAvailable && policy.askEncoders)
            if (Status const missing = QueryFrameSizeLimit(asked.codec, depth, used, own); !missing.Ok()) return missing;

        std::string const size = SizeText(width, height);
        bool h265Available = false;
        FrameSizeLimit const h265 = limitOf(Codec::H265, 8, Encoder::Nvidia, h265Available);
        bool const h265Fits = h265Available && h265.Fits(width, height);
        bool mfOk = true;
        FrameSizeLimit const mf = limitOf(Codec::H264, 8, Encoder::Windows, mfOk);
        bool const mfFits = mfOk && mf.Fits(width, height);
        bool const switchable = asked.codec == Codec::H264 && used == Encoder::Nvidia;
        if (switchable && policy.h265WhenH264TooLarge && h265Fits)
        {
            out.encode.codec = Codec::H265;
            out.encode.bitDepth = 8;
            out.encode.encoder = Encoder::Nvidia;
            out.h265ForSize = true;
            out.limit = h265;
            out.note = "H.265 instead of H.264: the output is " + size + ", " + EncoderText(Codec::H264, Encoder::Nvidia) +
                       " takes at most " + own.Text() + ".";
            return Status::Success();
        }
        if (switchable && asked.encoder == Encoder::Auto && mfFits)
        {
            out.encode.encoder = Encoder::Windows;
            out.windowsForSize = true;
            out.limit = mf;
            out.note = "The Windows H.264 encoder: the output is " + size + ", " + EncoderText(Codec::H264, Encoder::Nvidia) +
                       " takes at most " + own.Text() + ".";
            return Status::Success();
        }

        // Refused: the size, the limits tried, what remains.
        std::string m = "The output would be " + size + ", larger than " + EncoderText(asked.codec, used) + " takes (" + own.Text() + ")";
        if (switchable && policy.h265WhenH264TooLarge)
            m += h265Available ? " and larger than H.265 takes (" + h265.Text() + ")"
                               : "; H.265, which would take it, needs the NVIDIA encoder, which cannot be opened on this computer";
        m += ". ";
        std::vector<std::string> ways;
        if (asked.codec == Codec::H264 && h265Fits && !(switchable && policy.h265WhenH264TooLarge))
            ways.push_back("H.265 in Settings > Video (" + std::string(h265.asked ? "here it takes up to " : "it takes up to ") +
                           SizeText(h265.maxWidth, h265.maxHeight) + ")");
        if (switchable && asked.encoder == Encoder::Nvidia && mfFits)
            ways.push_back("the Windows encoder in Settings > Video (slower, larger files)");
        ways.push_back(policy.smallerSize);
        m += "Choose ";
        for (size_t k = 0; k < ways.size(); ++k)
            m += (k == 0 ? "" : k + 1 == ways.size() ? ", or " : ", ") + ways[k];
        m += ".";
        return Status::Error(Code::FrameSizeUnsupported, m);
    }
}
