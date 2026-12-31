#include "Pieces.h"

#include <algorithm>
#include <cstring>

#include "Internal.h"

extern "C"
{
#include <libavformat/avformat.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
}

namespace srup_video::detail
{
    namespace
    {
        // ---- byte helpers ---------------------------------------------------------------------------------------

        uint32_t Be32(uint8_t const* p) { return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3]; }
        uint64_t Be64(uint8_t const* p) { return (uint64_t(Be32(p)) << 32) | Be32(p + 4); }
        struct Box
        {
            uint64_t size = 0;   // whole box; 0 = to the end
            uint32_t header = 8;
            char type[5]{};
        };

        // An MP4 box header at p (n bytes available); false when the header itself is not all there.
        bool ParseBox(uint8_t const* p, uint64_t n, Box& b)
        {
            if (n < 8) return false;
            b.size = Be32(p);
            std::memcpy(b.type, p + 4, 4);
            b.header = 8;
            if (b.size == 1)
            {
                if (n < 16) return false;
                b.size = Be64(p + 8);
                b.header = 16;
            }
            return true;
        }

        constexpr uint32_t kEbmlId = 0x1A45DFA3, kSegmentId = 0x18538067, kClusterId = 0x1F43B675, kTracksId = 0x1654AE6B;
        constexpr uint32_t kTrackEntryId = 0xAE, kTrackNumberId = 0xD7, kTrackTypeId = 0x83;
        constexpr uint64_t kUnknownSize = UINT64_MAX;

        // An EBML element ID (kept with its marker bits, as the IDs above are written); 0 when not all there.
        int ReadEbmlId(uint8_t const* p, uint64_t n, uint32_t& id)
        {
            if (n < 1 || p[0] == 0) return 0;
            int len = 1;
            while (len <= 4 && !(p[0] & (0x80 >> (len - 1)))) ++len;
            if (len > 4 || uint64_t(len) > n) return 0;
            id = 0;
            for (int i = 0; i < len; ++i) id = (id << 8) | p[i];
            return len;
        }

        // An EBML size; kUnknownSize for the all-ones value.
        int ReadEbmlSize(uint8_t const* p, uint64_t n, uint64_t& size)
        {
            if (n < 1 || p[0] == 0) return 0;
            int len = 1;
            while (len <= 8 && !(p[0] & (0x80 >> (len - 1)))) ++len;
            if (len > 8 || uint64_t(len) > n) return 0;
            uint64_t v = p[0] & (0xFF >> len);
            bool ones = v == uint64_t(0xFF >> len);
            for (int i = 1; i < len; ++i)
            {
                v = (v << 8) | p[i];
                ones = ones && p[i] == 0xFF;
            }
            size = ones ? kUnknownSize : v;
            return len;
        }

        // ---- reading the file -----------------------------------------------------------------------------------

        class FileReader
        {
        public:
            Status Open(std::wstring const& path)
            {
                if (FileError const e = file_.Open(path, FileAccess::Read); !e.Ok())
                    return Status::Error(e.NotFound() ? Code::NotFound : Code::Io, "The file " + FileNameUtf8(path) + " cannot be read.");
                size_ = file_.Size();
                return Status::Success();
            }
            uint64_t Size() const { return size_; }
            // Reads up to n bytes at pos; returns how many were read.
            uint64_t ReadAt(uint64_t pos, void* buf, uint64_t n) const
            {
                if (pos >= size_) return 0;
                n = std::min(n, size_ - pos);
                uint64_t done = 0;
                while (done < n)
                {
                    uint32_t got = 0;
                    uint32_t const want = uint32_t(std::min<uint64_t>(n - done, 1u << 30));
                    if (!file_.ReadAt(pos + done, static_cast<uint8_t*>(buf) + done, want, got).Ok() || got == 0) break;
                    done += got;
                }
                return done;
            }
            std::vector<uint8_t> Read(uint64_t pos, uint64_t n) const
            {
                std::vector<uint8_t> b(size_t(std::min<uint64_t>(n, pos < size_ ? size_ - pos : 0)));
                b.resize(size_t(ReadAt(pos, b.data(), b.size())));
                return b;
            }

        private:
            File file_;
            uint64_t size_ = 0;
        };

        // ---- MP4 ------------------------------------------------------------------------------------------------

        // The children of a box's payload [p, p + n), as (offset of the child, box).
        template <class F>
        void ForChildren(uint8_t const* p, uint64_t n, F&& f)
        {
            uint64_t at = 0;
            Box b;
            while (at + 8 <= n && ParseBox(p + at, n - at, b))
            {
                uint64_t size = b.size == 0 ? n - at : b.size;
                if (size < b.header || at + size > n) break;
                f(p + at, b, size);
                at += size;
            }
        }

        uint32_t VideoTrackId(std::vector<uint8_t> const& moov, uint32_t header)
        {
            uint32_t found = 0;
            ForChildren(moov.data() + header, moov.size() - header, [&](uint8_t const* trak, Box const& b, uint64_t size) {
                if (std::strcmp(b.type, "trak") != 0 || found) return;
                uint32_t id = 0;
                bool video = false;
                ForChildren(trak + b.header, size - b.header, [&](uint8_t const* c, Box const& cb, uint64_t cs) {
                    if (std::strcmp(cb.type, "tkhd") == 0 && cs >= cb.header + 24)
                    {
                        uint8_t version = c[cb.header];
                        id = Be32(c + cb.header + (version == 1 ? 20 : 12));
                    }
                    else if (std::strcmp(cb.type, "mdia") == 0)
                        ForChildren(c + cb.header, cs - cb.header, [&](uint8_t const* m, Box const& mb, uint64_t ms) {
                            if (std::strcmp(mb.type, "hdlr") == 0 && ms >= mb.header + 12 && std::memcmp(m + mb.header + 8, "vide", 4) == 0)
                                video = true;
                        });
                });
                if (video) found = id;
            });
            return found;
        }


        // Per trak, in order: empty edits (movie time scale, turned into the track's) less the first media time.
        std::vector<int64_t> TrackShifts(std::vector<uint8_t> const& moov, uint32_t header)
        {
            std::vector<int64_t> shifts;
            uint32_t movieScale = 0;
            ForChildren(moov.data() + header, moov.size() - header, [&](uint8_t const* c, Box const& b, uint64_t size) {
                if (std::strcmp(b.type, "mvhd") == 0 && size >= b.header + 24)
                    movieScale = Be32(c + b.header + (c[b.header] == 1 ? 20 : 12));
            });
            ForChildren(moov.data() + header, moov.size() - header, [&](uint8_t const* trak, Box const& b, uint64_t size) {
                if (std::strcmp(b.type, "trak") != 0) return;
                uint32_t trackScale = 0;
                int64_t empty = 0, mediaStart = 0;
                bool haveMedia = false;
                ForChildren(trak + b.header, size - b.header, [&](uint8_t const* c, Box const& cb, uint64_t cs) {
                    if (std::strcmp(cb.type, "mdia") == 0)
                        ForChildren(c + cb.header, cs - cb.header, [&](uint8_t const* m, Box const& mb, uint64_t ms) {
                            if (std::strcmp(mb.type, "mdhd") == 0 && ms >= mb.header + 24)
                                trackScale = Be32(m + mb.header + (m[mb.header] == 1 ? 20 : 12));
                        });
                    else if (std::strcmp(cb.type, "edts") == 0)
                        ForChildren(c + cb.header, cs - cb.header, [&](uint8_t const* e, Box const& eb, uint64_t es) {
                            if (std::strcmp(eb.type, "elst") != 0 || es < eb.header + 8) return;
                            uint8_t const* p = e + eb.header;
                            bool v1 = p[0] == 1;
                            uint32_t n = Be32(p + 4);
                            size_t entry = v1 ? 20 : 12;
                            for (uint32_t i = 0; i < n && eb.header + 8 + (i + 1) * entry <= es && !haveMedia; ++i)
                            {
                                uint8_t const* q = p + 8 + i * entry;
                                int64_t duration = v1 ? int64_t(Be64(q)) : int64_t(Be32(q));
                                int64_t media = v1 ? int64_t(Be64(q + 8)) : int64_t(int32_t(Be32(q + 4)));
                                if (media == -1)
                                    empty += duration;
                                else
                                {
                                    mediaStart = media;
                                    haveMedia = true;
                                }
                            }
                        });
                });
                int64_t e = movieScale && trackScale ? av_rescale(empty, trackScale, movieScale) : 0;
                shifts.push_back(e - (haveMedia ? mediaStart : 0));
            });
            return shifts;
        }

        // Sequence number, the video samples and the tracks of a moof (the last piece in `out`).
        void ReadMoof(std::vector<uint8_t> const& moof, uint32_t header, uint32_t videoTrack, PieceScan& out)
        {
            ForChildren(moof.data() + header, moof.size() - header, [&](uint8_t const* c, Box const& b, uint64_t size) {
                if (std::strcmp(b.type, "mfhd") == 0 && size >= b.header + 8)
                    out.lastFragmentSequence = Be32(c + b.header + 4);
                else if (std::strcmp(b.type, "traf") == 0)
                {
                    uint32_t track = 0;
                    int64_t count = 0;
                    ForChildren(c + b.header, size - b.header, [&](uint8_t const* t, Box const& tb, uint64_t ts) {
                        if (std::strcmp(tb.type, "tfhd") == 0 && ts >= tb.header + 8) track = Be32(t + tb.header + 4);
                        if (std::strcmp(tb.type, "trun") == 0 && ts >= tb.header + 8) count += Be32(t + tb.header + 4);
                    });
                    if (track == videoTrack) out.videoFrames += count;
                    if (count > 0) out.lastPieceOf[track] = out.pieceStarts.size() - 1;
                }
            });
        }

        Status ScanMp4(FileReader const& f, PieceScan& out)
        {
            uint64_t pos = 0;
            uint32_t videoTrack = 0;
            bool haveMoov = false;
            bool sawMdatWithoutMoof = false;
            while (pos < out.fileSize)
            {
                uint8_t h[16];
                uint64_t got = f.ReadAt(pos, h, sizeof h);
                Box b;
                if (!ParseBox(h, got, b)) break;
                uint64_t size = b.size == 0 ? out.fileSize - pos : b.size;
                if (size < b.header || pos + size > out.fileSize) break; // cut inside this box
                if (std::strcmp(b.type, "moov") == 0)
                {
                    auto moov = f.Read(pos, size);
                    videoTrack = VideoTrackId(moov, b.header);
                    out.trackShift = TrackShifts(moov, b.header);
                    haveMoov = true;
                }
                else if (std::strcmp(b.type, "moof") == 0)
                {
                    // A piece: this moof and the mdat right after it, both whole.
                    uint8_t h2[16];
                    uint64_t got2 = f.ReadAt(pos + size, h2, sizeof h2);
                    Box m;
                    if (!ParseBox(h2, got2, m) || std::strcmp(m.type, "mdat") != 0) break;
                    uint64_t msize = m.size == 0 ? out.fileSize - (pos + size) : m.size;
                    if (msize < m.header || pos + size + msize > out.fileSize) break;
                    if (out.pieceStarts.empty()) out.headerEnd = pos;
                    out.pieceStarts.push_back(pos);
                    auto moof = f.Read(pos, size);
                    ReadMoof(moof, b.header, videoTrack, out);
                    pos += size + msize;
                    out.validEnd = pos;
                    continue;
                }
                else if (std::strcmp(b.type, "mdat") == 0 && out.pieceStarts.empty())
                    sawMdatWithoutMoof = true;
                pos += size;
            }
            if (!haveMoov) out.pieceStarts.clear(); // no header (a run stopped before its first write): nothing whole
            if (out.pieceStarts.empty() && sawMdatWithoutMoof && haveMoov) out.finished = true;
            if (out.pieceStarts.empty()) out.headerEnd = out.validEnd = 0;
            return Status::Success();
        }

        // ---- MKV ------------------------------------------------------------------------------------------------

        Status ScanMkv(FileReader const& f, PieceScan& out)
        {
            uint8_t h[16];
            uint32_t id = 0;
            uint64_t size = 0;
            uint64_t got = f.ReadAt(0, h, sizeof h);
            int il = ReadEbmlId(h, got, id);
            int sl = il ? ReadEbmlSize(h + il, got - il, size) : 0;
            // No header or no segment (a run stopped before its first write, or the file cut inside the header): nothing
            // whole.
            if (!il || !sl || id != kEbmlId || size == kUnknownSize) return Status::Success();
            uint64_t pos = uint64_t(il + sl) + size;
            got = f.ReadAt(pos, h, sizeof h);
            il = ReadEbmlId(h, got, id);
            sl = il ? ReadEbmlSize(h + il, got - il, size) : 0;
            if (!il || !sl || id != kSegmentId) return Status::Success();
            pos += uint64_t(il + sl);
            out.finished = size != kUnknownSize; // the muxer writes the size only when it finishes the file
            uint64_t end = size == kUnknownSize ? out.fileSize : std::min(out.fileSize, pos + size);
            out.videoFrames = -1; // not counted for MKV (it would mean reading every block header)
            while (pos < end)
            {
                got = f.ReadAt(pos, h, sizeof h);
                il = ReadEbmlId(h, got, id);
                sl = il ? ReadEbmlSize(h + il, got - il, size) : 0;
                if (!il || !sl || size == kUnknownSize) break;
                uint64_t next = pos + uint64_t(il + sl) + size;
                if (next > out.fileSize) break;
                if (id == kClusterId)
                {
                    if (out.pieceStarts.empty()) out.headerEnd = pos;
                    out.pieceStarts.push_back(pos);
                    out.validEnd = next;
                }
                pos = next;
            }
            if (out.pieceStarts.empty()) out.headerEnd = out.validEnd = 0;
            return Status::Success();
        }

        // ---- reading the header plus the last pieces through libavformat ----------------------------------------

        struct Splice
        {
            FileReader const* file = nullptr;
            std::vector<std::pair<uint64_t, uint64_t>> ranges; // (file offset, length)
            uint64_t total = 0;
            uint64_t pos = 0;

            static int Read(void* opaque, uint8_t* buf, int n)
            {
                auto* s = static_cast<Splice*>(opaque);
                if (s->pos >= s->total) return AVERROR_EOF;
                uint64_t at = s->pos;
                for (auto const& r : s->ranges)
                {
                    if (at < r.second)
                    {
                        uint64_t want = std::min<uint64_t>(uint64_t(n), r.second - at);
                        uint64_t got = s->file->ReadAt(r.first + at, buf, want);
                        if (got == 0) return AVERROR_EOF;
                        s->pos += got;
                        return int(got);
                    }
                    at -= r.second;
                }
                return AVERROR_EOF;
            }
            static int64_t Seek(void* opaque, int64_t offset, int whence)
            {
                auto* s = static_cast<Splice*>(opaque);
                if (whence & AVSEEK_SIZE) return int64_t(s->total);
                whence &= ~AVSEEK_FORCE;
                int64_t base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? int64_t(s->pos) : int64_t(s->total);
                if (base + offset < 0) return AVERROR(EINVAL);
                s->pos = uint64_t(base + offset);
                return int64_t(s->pos);
            }
        };
    }

    size_t FindFirstPiece(uint8_t const* data, size_t size, Container c)
    {
        if (c == Container::Mp4)
        {
            size_t at = 0;
            Box b;
            while (at + 8 <= size && ParseBox(data + at, size - at, b))
            {
                if (std::strcmp(b.type, "moof") == 0) return at;
                if (b.size < b.header) return SIZE_MAX;
                at += size_t(b.size);
            }
            return SIZE_MAX;
        }
        uint32_t id = 0;
        uint64_t s = 0;
        int il = ReadEbmlId(data, size, id);
        int sl = il ? ReadEbmlSize(data + il, size - il, s) : 0;
        if (!il || !sl || id != kEbmlId || s == kUnknownSize) return SIZE_MAX;
        uint64_t at = uint64_t(il + sl) + s;
        if (at >= size) return SIZE_MAX;
        il = ReadEbmlId(data + at, size - at, id);
        sl = il ? ReadEbmlSize(data + at + il, size - at - il, s) : 0;
        if (!il || !sl || id != kSegmentId) return SIZE_MAX;
        at += uint64_t(il + sl);
        while (at < size)
        {
            il = ReadEbmlId(data + at, size - at, id);
            sl = il ? ReadEbmlSize(data + at + il, size - at - il, s) : 0;
            if (!il || !sl) return SIZE_MAX;
            if (id == kClusterId) return size_t(at);
            if (s == kUnknownSize) return SIZE_MAX;
            at += uint64_t(il + sl) + s;
        }
        return SIZE_MAX;
    }

    Status ScanPieces(std::wstring const& path, Container c, PieceScan& out)
    {
        out = {};
        FileReader f;
        Status s = f.Open(path);
        if (!s) return s;
        out.fileSize = f.Size();
        return c == Container::Mkv ? ScanMkv(f, out) : ScanMp4(f, out);
    }

    Status ReadTail(std::wstring const& path, Container c, PieceScan const& scan, size_t first, size_t end, TailFacts& out)
    {
        out = {};
        end = std::min(end, scan.pieceStarts.size());
        if (first >= end) return Status::Success();
        FileReader f;
        Status s = f.Open(path);
        if (!s) return s;
        uint64_t length = (end < scan.pieceStarts.size() ? scan.pieceStarts[end] : scan.validEnd) - scan.pieceStarts[first];
        Splice sp;
        sp.file = &f;
        sp.ranges.push_back({0, scan.headerEnd});
        sp.ranges.push_back({scan.pieceStarts[first], length});
        sp.total = scan.headerEnd + length;

        constexpr int kBuf = 1 << 16;
        auto* buffer = static_cast<uint8_t*>(av_malloc(kBuf));
        AVIOContext* io = buffer ? avio_alloc_context(buffer, kBuf, 0, &sp, &Splice::Read, nullptr, &Splice::Seek) : nullptr;
        if (!io)
        {
            av_free(buffer);
            return Status::Error(Code::Internal, "Out of memory.");
        }
        AVFormatContext* fmt = avformat_alloc_context();
        auto cleanup = [&] {
            if (fmt) avformat_close_input(&fmt);
            av_freep(&io->buffer);
            avio_context_free(&io);
        };
        if (!fmt)
        {
            cleanup();
            return Status::Error(Code::Internal, "Out of memory.");
        }
        fmt->pb = io;
        fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
        int r = avformat_open_input(&fmt, nullptr, av_find_input_format(c == Container::Mkv ? "matroska" : "mov"), nullptr);
        if (r < 0)
        {
            fmt = nullptr;
            cleanup();
            return Status::Error(Code::CannotResume, "The end of the output cannot be read (" + AvErrorText(r) + ").");
        }
        for (unsigned i = 0; i < fmt->nb_streams; ++i)
        {
            TailFacts::Stream st;
            st.index = int(i);
            st.id = fmt->streams[i]->id;
            st.video = fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
            st.attachment = fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_ATTACHMENT;
            st.timeBase = {fmt->streams[i]->time_base.num, fmt->streams[i]->time_base.den};
            if (st.video && !out.videoTimeBase.Valid()) out.videoTimeBase = st.timeBase;
            out.streams.push_back(st);
        }
        AVPacket* pkt = av_packet_alloc();
        while (pkt && av_read_frame(fmt, pkt) >= 0)
        {
            auto& st = out.streams[size_t(pkt->stream_index)];
            int64_t pts = pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts;
            if (pts != AV_NOPTS_VALUE && (st.lastPts == kNoTimestamp || pts > st.lastPts)) st.lastPts = pts;
            if (st.video && pts != AV_NOPTS_VALUE && (out.firstVideoPts == kNoTimestamp || pts < out.firstVideoPts)) out.firstVideoPts = pts;
            av_packet_unref(pkt);
        }
        av_packet_free(&pkt);
        cleanup();
        return Status::Success();
    }

    Status CopiedUpTo(std::wstring const& path, Container c, PieceScan const& scan, TailFacts const& tail, size_t first, size_t copies,
                      std::vector<int64_t>& out)
    {
        out.assign(copies, kNoTimestamp);
        std::vector<size_t> missing;
        for (size_t i = 0; i < copies; ++i)
        {
            out[i] = tail.streams[i + 1].lastPts;
            if (out[i] == kNoTimestamp && !tail.streams[i + 1].attachment) missing.push_back(i);
        }
        TailFacts part;
        if (c == Container::Mp4)
        {
            // The scan has seen every fragment's header and knows the piece.
            for (size_t i : missing)
            {
                auto it = scan.lastPieceOf.find(uint32_t(tail.streams[i + 1].id));
                if (it == scan.lastPieceOf.end()) continue;
                Status s = ReadTail(path, c, scan, it->second, it->second + 1, part);
                if (!s) return s;
                if (part.streams.size() > i + 1) out[i] = part.streams[i + 1].lastPts;
            }
            return Status::Success();
        }
        // MKV: back in steps, up to a limit (a subtitle track can be empty for the whole of a long file).
        constexpr uint64_t kStep = 16ull << 20, kLimit = 256ull << 20;
        uint64_t const from = scan.pieceStarts[first];
        int64_t videoPts = tail.firstVideoPts;
        while (!missing.empty() && first > 0 && from - scan.pieceStarts[first] < kLimit)
        {
            size_t const end = first;
            while (first > 0 && scan.pieceStarts[end] - scan.pieceStarts[first] < kStep) --first;
            Status s = ReadTail(path, c, scan, first, end, part);
            if (!s) return s;
            if (part.firstVideoPts != kNoTimestamp) videoPts = part.firstVideoPts;
            std::erase_if(missing, [&](size_t i) {
                if (part.streams.size() > i + 1) out[i] = part.streams[i + 1].lastPts;
                return out[i] != kNoTimestamp;
            });
        }
        // Not found within the limit: copies are written in step with the video, so what the file holds is from before the
        // first picture read.
        if (first > 0 && videoPts != kNoTimestamp)
            for (size_t i : missing)
            {
                Rational const tb = tail.streams[i + 1].timeBase;
                out[i] = av_rescale_q_rnd(videoPts, AVRational{tail.videoTimeBase.num, tail.videoTimeBase.den}, AVRational{tb.num, tb.den}, AV_ROUND_DOWN) - 1;
            }
        return Status::Success();
    }

    Status TruncateFile(std::wstring const& path, uint64_t size)
    {
        File f;
        if (!f.Open(path, FileAccess::Modify).Ok())
            return Status::Error(Code::Io, "The output " + FileNameUtf8(path) + " cannot be opened to repair it.");
        bool const ok = f.Cut(size).Ok() && f.Flush().Ok();
        return ok ? Status::Success() : Status::Error(Code::Io, "The output " + FileNameUtf8(path) + " cannot be cut to its last whole piece.");
    }
}
