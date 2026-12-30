// Jobs: the reader, the frame function and the writer in one loop, and everything around a resume.
//
// The job file is a small UTF-8 text file of key=value lines, written once (to a temporary name, then renamed over),
// never during the run. Resume reads the position from the output itself: the last whole piece (Pieces.h), the last
// timestamp of each stream in the last pieces, and from that the source frame to go on from.
#include "Job.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>

#include "FFmpegRuntime.h"
#include "Internal.h"
#include "Pieces.h"
#include "Reader.h"

extern "C"
{
#include <libavformat/avformat.h>
#include <libavutil/mathematics.h>
}

namespace srup_video
{
    using detail::FileNameUtf8;
    using detail::Utf8;
    using detail::Wide;

    namespace
    {
        constexpr char const* kJobMagic = "srupscale-video-job 1";
        constexpr wchar_t const* kListName = L"unfinished-video-jobs.txt";
        constexpr size_t kTailPieces = 3;
        constexpr int64_t kSoundBackSeconds = 30; // resume: sound that ended longer than this before the last frame is over

        bool Exists(std::wstring const& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

        // True when a job with these files would replace or empty its own source, however the paths are spelled.
        bool OverwritesSource(std::wstring const& source, std::wstring const& output, std::wstring const& partial)
        {
            std::error_code ec; // both files must exist to be the same one: an error (one is missing) counts as no
            return std::filesystem::equivalent(source, output, ec) || std::filesystem::equivalent(source, partial, ec);
        }

        std::wstring Lower(std::wstring s)
        {
            for (auto& c : s) c = wchar_t(towlower(c));
            return s;
        }

        // ---- names ------------------------------------------------------------------------------------------------

        char const* CodecName(Codec c) { return c == Codec::H265 ? "h265" : "h264"; }
        char const* EncoderChoiceName(Encoder e) { return e == Encoder::Nvidia ? "nvidia" : e == Encoder::Windows ? "windows" : "auto"; }
        char const* ContainerName(Container c) { return c == Container::Mkv ? "mkv" : "mp4"; }
        char const* QualityName(Quality q)
        {
            switch (q)
            {
            case Quality::Compact: return "compact";
            case Quality::Standard: return "standard";
            case Quality::High: return "high";
            case Quality::Maximum: return "maximum";
            }
            return "high";
        }

        // ---- the job file -----------------------------------------------------------------------------------------

        std::string Escape(std::string const& s)
        {
            std::string r;
            for (char c : s)
            {
                if (c == '\\') r += "\\\\";
                else if (c == '\n') r += "\\n";
                else if (c == '\r') r += "\\r";
                else r += c;
            }
            return r;
        }

        std::string Unescape(std::string const& s)
        {
            std::string r;
            for (size_t i = 0; i < s.size(); ++i)
            {
                if (s[i] == '\\' && i + 1 < s.size())
                {
                    char n = s[++i];
                    r += n == 'n' ? '\n' : n == 'r' ? '\r' : n;
                }
                else
                    r += s[i];
            }
            return r;
        }

        using Record = std::map<std::string, std::string>;

        Status WriteWholeFile(std::wstring const& path, std::string const& text)
        {
            std::wstring tmp = path + L".tmp";
            HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) return Status::Error(Code::Io, "The file " + FileNameUtf8(path) + " cannot be written.");
            DWORD done = 0;
            bool ok = WriteFile(h, text.data(), DWORD(text.size()), &done, nullptr) && done == text.size() && FlushFileBuffers(h);
            CloseHandle(h);
            if (!ok || !MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            {
                DeleteFileW(tmp.c_str());
                return Status::Error(Code::Io, "The file " + FileNameUtf8(path) + " cannot be written.");
            }
            return Status::Success();
        }

        bool ReadWholeFile(std::wstring const& path, std::string& out)
        {
            HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
            LARGE_INTEGER size{};
            GetFileSizeEx(h, &size);
            out.assign(size_t(std::min<LONGLONG>(size.QuadPart, 16 << 20)), '\0');
            DWORD got = 0;
            bool ok = out.empty() || ReadFile(h, out.data(), DWORD(out.size()), &got, nullptr);
            CloseHandle(h);
            out.resize(got);
            return ok;
        }

        Status ReadRecord(std::wstring const& jobFile, Record& r)
        {
            std::string text;
            if (!ReadWholeFile(jobFile, text)) return Status::Error(Code::NotFound, "The job file " + FileNameUtf8(jobFile) + " does not exist.");
            std::istringstream in(text);
            std::string line;
            if (!std::getline(in, line) || line.rfind(kJobMagic, 0) != 0)
                return Status::Error(Code::CannotResume, FileNameUtf8(jobFile) + " is not a job file of this version.");
            while (std::getline(in, line))
            {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                size_t eq = line.find('=');
                if (eq != std::string::npos) r[line.substr(0, eq)] = Unescape(line.substr(eq + 1));
            }
            return Status::Success();
        }

        int64_t ToInt(Record const& r, char const* k, int64_t def = 0)
        {
            auto it = r.find(k);
            return it == r.end() || it->second.empty() ? def : std::strtoll(it->second.c_str(), nullptr, 10);
        }
        std::string Get(Record const& r, char const* k)
        {
            auto it = r.find(k);
            return it == r.end() ? std::string() : it->second;
        }
        Rational ToRational(std::string const& s)
        {
            Rational q;
            size_t slash = s.find('/');
            if (slash == std::string::npos) return q;
            q.num = int32_t(std::strtol(s.c_str(), nullptr, 10));
            q.den = int32_t(std::strtol(s.c_str() + slash + 1, nullptr, 10));
            return q;
        }
        std::string RationalText(Rational q) { return std::to_string(q.num) + "/" + std::to_string(q.den); }

        // A fingerprint of the source: its size and the first and last MiB.
        std::string Fingerprint(std::wstring const& path)
        {
            HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) return {};
            LARGE_INTEGER size{};
            GetFileSizeEx(h, &size);
            uint64_t n = uint64_t(size.QuadPart);
            uint64_t hash = 1469598103934665603ull ^ n;
            std::vector<uint8_t> buf(1 << 20);
            for (uint64_t at : {uint64_t(0), n > buf.size() ? n - buf.size() : uint64_t(0)})
            {
                OVERLAPPED o{};
                o.Offset = DWORD(at & 0xFFFFFFFFu);
                o.OffsetHigh = DWORD(at >> 32);
                DWORD got = 0;
                ReadFile(h, buf.data(), DWORD(buf.size()), &got, &o);
                for (DWORD i = 0; i < got; ++i) hash = (hash ^ buf[i]) * 1099511628211ull;
            }
            CloseHandle(h);
            char text[40];
            std::snprintf(text, sizeof text, "%llu:%016llx", (unsigned long long)n, (unsigned long long)hash);
            return text;
        }

        // ---- the list of unfinished jobs ----------------------------------------------------------------------------

        // Changes the list under an exclusive open of the file (another process waits for it).
        Status EditList(std::wstring const& folder, std::wstring const& jobFile, bool add)
        {
            if (folder.empty()) return Status::Success();
            CreateDirectoryW(folder.c_str(), nullptr);
            std::wstring path = folder + L"\\" + kListName;
            HANDLE h = INVALID_HANDLE_VALUE;
            for (int i = 0; i < 100 && h == INVALID_HANDLE_VALUE; ++i)
            {
                h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) Sleep(20);
            }
            if (h == INVALID_HANDLE_VALUE) return Status::Error(Code::Io, "The list of unfinished jobs cannot be opened.");
            LARGE_INTEGER size{};
            GetFileSizeEx(h, &size);
            std::string text(size_t(std::min<LONGLONG>(size.QuadPart, 4 << 20)), '\0');
            DWORD got = 0;
            if (!text.empty()) ReadFile(h, text.data(), DWORD(text.size()), &got, nullptr);
            text.resize(got);
            std::string want = Utf8(jobFile);
            std::vector<std::string> lines;
            std::istringstream in(text);
            for (std::string l; std::getline(in, l);)
            {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (!l.empty() && Lower(Wide(l)) != Lower(jobFile)) lines.push_back(l);
            }
            if (add) lines.push_back(want);
            std::string out;
            for (auto const& l : lines) out += l + "\r\n";
            SetFilePointer(h, 0, nullptr, FILE_BEGIN);
            DWORD done = 0;
            bool ok = (out.empty() || WriteFile(h, out.data(), DWORD(out.size()), &done, nullptr)) && SetEndOfFile(h);
            CloseHandle(h);
            return ok ? Status::Success() : Status::Error(Code::Io, "The list of unfinished jobs cannot be written.");
        }

        // ---- the job ------------------------------------------------------------------------------------------------

        class JobImpl final : public Job
        {
        public:
            explicit JobImpl(FrameProcessor& p) : proc_(p) {}
            ~JobImpl() override
            {
                if (begun_ && !ended_) proc_.End();
            }

            Status Create(JobSpec const& spec);
            Status ResumeFrom(std::wstring const& jobFile);

            Status Run(FrameMadeFn const& onFrame) override;
            void RequestPause() override { pause_ = true; }
            void RequestStop() override
            {
                stop_ = true;
                cancel_ = true;
            }
            JobProgress Progress() const override
            {
                std::lock_guard<std::mutex> lock(mutex_);
                JobProgress p = progress_;
                if (writer_)
                {
                    p.committedBytes = writer_->CommittedBytes();
                    p.io = writer_->Stats();
                    p.committedPts = writer_->LastVideoPts();
                    if (p.committedPts == kNoTimestamp && desc_.resumedBefore) p.committedPts = desc_.lastPts;
                }
                return p;
            }
            JobDescription const& Description() const override { return desc_; }

        private:
            Status OpenReader();
            WriterOptions MakeWriterOptions(bool append) const;
            Status StartFresh();       // a new output file, from the first frame
            Status Complete();         // Finish, rename, forget the job
            Status Fail(Status s);     // keep what is written, end the session
            Status WriteRecord() const;
            void Account(Frame const& f, bool made);
            Status MakeFrames(FrameMadeFn const& onFrame);

            FrameProcessor& proc_;
            JobDescription desc_;
            std::string fingerprint_;
            std::vector<int32_t> copyStreams_;
            std::unique_ptr<Reader> reader_;
            std::unique_ptr<Writer> writer_;
            Frame pending_; // read but not yet made
            bool begun_ = false;
            bool ended_ = false;
            bool alreadyComplete_ = false;
            std::atomic<bool> pause_{false}, stop_{false}, cancel_{false};
            Frame ahead_;           // read ahead for the processor (WantsNextFrame), made next
            bool aheadEnd_ = false; // the reader has reached the end of the source
            mutable std::mutex mutex_;
            JobProgress progress_;
            std::deque<std::chrono::steady_clock::time_point> times_;
        };

        Status JobImpl::OpenReader()
        {
            ReaderOptions ro;
            ro.format = proc_.InputFormat();
            ro.oneFrameAtATime = true;
            ro.copyStreams = copyStreams_;
            ro.onPacket = [this](AVPacket const* p, int32_t si) {
                if (writer_) writer_->CopyPacket(p, si);
            };
            reader_.reset();
            return Reader::Open(desc_.spec.source, ro, reader_);
        }

        WriterOptions JobImpl::MakeWriterOptions(bool append) const
        {
            SourceInfo const& info = reader_->Info();
            OutputPlan const& plan = desc_.plan;
            WriterOptions wo;
            wo.path = desc_.partialPath;
            wo.container = desc_.spec.encode.container;
            wo.encode = desc_.spec.encode;
            wo.width = plan.width;
            wo.height = plan.height;
            wo.sampleAspect = plan.sampleAspect;
            int32_t fallback = plan.height >= 720 ? 1 : 6; // BT.709, or BT.601 (SMPTE 170M) below 720 lines
            wo.color.primaries = info.color.primaries != 2 ? info.color.primaries : fallback;
            wo.color.transfer = info.color.transfer != 2 ? info.color.transfer : fallback;
            wo.color.matrix = fallback; // the writer converts the made RGB frames with this matrix
            wo.rotation = info.rotation;
            wo.timeBase = info.timeBase;
            wo.frameRate = info.frameRate;
            wo.source = &reader_->Info();
            wo.copyStreams = copyStreams_;
            wo.append = append;
            wo.finalizeStandard = !append;
            wo.note = desc_.spec.note;
            wo.encoderNameOverride = !desc_.encoderName.empty() ? desc_.encoderName : desc_.spec.encoderNameOverride;
            return wo;
        }

        Status JobImpl::WriteRecord() const
        {
            auto const& s = desc_.spec;
            auto const& info = desc_.source;
            auto const& p = desc_.plan;
            std::ostringstream o;
            o << kJobMagic << "\r\n";
            auto put = [&](char const* k, std::string const& v) { o << k << "=" << Escape(v) << "\r\n"; };
            put("source", Utf8(s.source));
            put("source_fingerprint", fingerprint_);
            put("source_time_base", RationalText(info.timeBase));
            put("source_frame_rate", RationalText(info.frameRate));
            put("source_start_us", std::to_string(info.startMicroseconds));
            put("source_start_pts", std::to_string(info.startPts));
            put("source_duration", std::to_string(info.durationSeconds));
            put("source_frames", std::to_string(info.frameCountEstimate));
            put("source_size", std::to_string(info.width) + "x" + std::to_string(info.height));
            put("output", Utf8(s.output));
            put("partial", Utf8(desc_.partialPath));
            put("mode", ModeName(s.mode));
            put("codec", CodecName(s.encode.codec));
            put("bit_depth", std::to_string(s.encode.bitDepth));
            put("encoder", EncoderChoiceName(s.encode.encoder));
            put("container", ContainerName(s.encode.container));
            put("quality", QualityName(s.encode.quality));
            put("copy_audio", s.copyAudio ? "1" : "0");
            std::string copies;
            for (int32_t i : copyStreams_) copies += (copies.empty() ? "" : ",") + std::to_string(i);
            put("copy_streams", copies);
            put("list_folder", Utf8(s.unfinishedListFolder));
            put("overwrite", s.overwrite ? "1" : "0");
            put("note", s.note);
            put("output_size", std::to_string(p.width) + "x" + std::to_string(p.height));
            put("encoder_name", desc_.encoderName);
            put("identity", desc_.processorIdentity);
            put("encoding_for_size", desc_.h265ForSize ? "h265" : desc_.windowsForSize ? "windows" : "");
            put("encoding_note", desc_.encodingNote);
            return WriteWholeFile(desc_.jobFile, o.str());
        }

        Status JobImpl::StartFresh()
        try
        {
            writer_.reset();
            std::unique_ptr<Writer> w;
            Status s = Writer::Open(MakeWriterOptions(false), w);
            if (!s) return s;
            writer_ = std::move(w);
            if (writer_->CopiedStreams().size() < copyStreams_.size())
            {
                copyStreams_ = writer_->CopiedStreams();
                desc_.encodingNote += std::string(desc_.encodingNote.empty() ? "" : " ") + "A sound track that is empty in the source was left out.";
            }
            // Back to the first frame now that the writer takes the copied packets (opening the reader read some).
            s = reader_->Seek(INT64_MIN / 2, SeekMode::AtOrAfter, pending_);
            if (!s) return s;
            return Status::Success();
        }
        catch (std::bad_alloc const&) // the first frame's buffer
        {
            return Status::Error(Code::Internal, "Out of memory.");
        }

        Status JobImpl::Create(JobSpec const& spec)
        {
            desc_ = {};
            desc_.spec = spec;
            if (!Exists(spec.source)) return Status::Error(Code::NotFound, "The source " + FileNameUtf8(spec.source) + " does not exist.");
            SourceInfo probe;
            Status s = Probe(spec.source, probe);
            if (!s) return s;
            Container c = ResolveContainer(spec.encode.container, probe);
            desc_.spec.encode.container = c;
            if (spec.encode.codec == Codec::H265 && spec.encode.bitDepth != 8 && spec.encode.bitDepth != 10)
                return Status::Error(Code::InvalidArgument, "H.265 is 8 or 10 bits.");
            if (spec.encode.codec == Codec::H264) desc_.spec.encode.bitDepth = 8;
            std::wstring ext = Lower(spec.output.substr(std::min(spec.output.size(), spec.output.find_last_of(L'.'))));
            if (ext != ExtensionFor(c))
                return Status::Error(Code::InvalidArgument, "The output name must end in " + Utf8(ExtensionFor(c)) + " for this job" +
                                                                (c == Container::Mkv ? " (the source has streams an MP4 cannot hold)." : "."));
            if (Exists(spec.output) && !spec.overwrite)
                return Status::Error(Code::InvalidArgument, "The output " + FileNameUtf8(spec.output) + " exists already.");
            desc_.jobFile = JobFileFor(spec.output);
            desc_.partialPath = PartialPathFor(spec.output);
            if (OverwritesSource(spec.source, spec.output, desc_.partialPath))
                return Status::Error(Code::InvalidArgument, "The output would overwrite the source " + FileNameUtf8(spec.source) + "; choose another output name.");
            if (Exists(desc_.jobFile))
                return Status::Error(Code::InvalidArgument, "An unfinished job for " + FileNameUtf8(spec.output) + " exists; resume it or discard it.");

            copyStreams_ = spec.copyAudio ? StreamsToCopy(probe, c) : std::vector<int32_t>{};
            s = OpenReader();
            if (!s) return s;
            SourceInfo const& info = reader_->Info();
            if (info.color.IsHdr())
                return Status::Error(Code::Unsupported, "HDR video (PQ or HLG) is not supported yet: the result would have wrong colours.");
            desc_.source = info;
            fingerprint_ = Fingerprint(spec.source);
            s = PlanOutput(info, spec.mode, desc_.plan);
            if (!s) return s;
            if (spec.encoderNameOverride.empty())
            {
                // The encoder's frame-size limit, before any frame is made (and before the frame function begins).
                SizedEncoding sized;
                s = CheckOutputSize(desc_.plan, desc_.spec.encode, spec.sizePolicy, sized);
                if (!s) return s;
                sized.encode.container = desc_.spec.encode.container;
                desc_.spec.encode = sized.encode;
                desc_.h265ForSize = sized.h265ForSize;
                desc_.windowsForSize = sized.windowsForSize;
                desc_.encodingNote = sized.note;
            }
            s = proc_.Begin(info, desc_.plan, desc_.processorIdentity);
            if (!s) return s;
            begun_ = true;

            s = StartFresh();
            if (s) desc_.encoderName = writer_->EncoderName();
            if (s) s = WriteRecord();
            if (s) s = EditList(spec.unfinishedListFolder, desc_.jobFile, true);
            if (!s)
            {
                writer_.reset();
                DeleteFileW(desc_.partialPath.c_str());
                DeleteFileW(desc_.jobFile.c_str());
                return s;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            progress_.framesTotal = info.frameCountEstimate;
            progress_.secondsTotal = info.durationSeconds;
            progress_.outputPath = desc_.partialPath;
            progress_.encoderName = desc_.encoderName;
            return Status::Success();
        }

        Status RecordToDescription(Record const& r, std::wstring const& jobFile, JobDescription& d, std::vector<int32_t>& copies, std::string& fingerprint)
        {
            d = {};
            d.jobFile = jobFile;
            d.spec.source = Wide(Get(r, "source"));
            d.spec.output = Wide(Get(r, "output"));
            d.partialPath = Wide(Get(r, "partial"));
            if (d.spec.source.empty() || d.spec.output.empty() || d.partialPath.empty())
                return Status::Error(Code::CannotResume, FileNameUtf8(jobFile) + " is incomplete.");
            if (!ParseMode(Get(r, "mode"), d.spec.mode)) return Status::Error(Code::CannotResume, FileNameUtf8(jobFile) + " names an unknown mode.");
            d.spec.encode.codec = Get(r, "codec") == "h265" ? Codec::H265 : Codec::H264;
            d.spec.encode.bitDepth = int32_t(ToInt(r, "bit_depth", 8));
            std::string e = Get(r, "encoder");
            d.spec.encode.encoder = e == "nvidia" ? Encoder::Nvidia : e == "windows" ? Encoder::Windows : Encoder::Auto;
            d.spec.encode.container = Get(r, "container") == "mkv" ? Container::Mkv : Container::Mp4;
            std::string q = Get(r, "quality");
            d.spec.encode.quality = q == "compact" ? Quality::Compact : q == "standard" ? Quality::Standard : q == "maximum" ? Quality::Maximum : Quality::High;
            d.spec.copyAudio = Get(r, "copy_audio") != "0";
            d.spec.unfinishedListFolder = Wide(Get(r, "list_folder"));
            d.spec.overwrite = Get(r, "overwrite") == "1";
            d.spec.note = Get(r, "note");
            d.encoderName = Get(r, "encoder_name");
            d.spec.encoderNameOverride = d.encoderName;
            d.processorIdentity = Get(r, "identity");
            d.h265ForSize = Get(r, "encoding_for_size") == "h265";
            d.windowsForSize = Get(r, "encoding_for_size") == "windows";
            d.encodingNote = Get(r, "encoding_note");
            d.source.path = d.spec.source;
            d.source.timeBase = ToRational(Get(r, "source_time_base"));
            d.source.frameRate = ToRational(Get(r, "source_frame_rate"));
            d.source.startMicroseconds = ToInt(r, "source_start_us");
            d.source.startPts = ToInt(r, "source_start_pts", kNoTimestamp);
            d.source.durationSeconds = std::strtod(Get(r, "source_duration").c_str(), nullptr);
            d.source.frameCountEstimate = ToInt(r, "source_frames");
            sscanf_s(Get(r, "source_size").c_str(), "%dx%d", &d.source.width, &d.source.height);
            sscanf_s(Get(r, "output_size").c_str(), "%dx%d", &d.plan.width, &d.plan.height);
            copies.clear();
            std::istringstream in(Get(r, "copy_streams"));
            for (std::string t; std::getline(in, t, ',');)
                if (!t.empty()) copies.push_back(int32_t(std::strtol(t.c_str(), nullptr, 10)));
            fingerprint = Get(r, "source_fingerprint");
            return Status::Success();
        }

        // What the partial output holds: the video's last timestamp (file time base), from its last pieces, and (with
        // copied) how far each copied stream got.
        struct OutputPosition
        {
            detail::PieceScan scan;
            detail::TailFacts tail;
            int64_t videoUpTo = kNoTimestamp;
            std::vector<int64_t> copiedUpTo;
        };

        Status ReadPosition(std::wstring const& partial, Container c, size_t copies, bool copied, OutputPosition& pos)
        {
            Status s = detail::ScanPieces(partial, c, pos.scan);
            if (!s || pos.scan.pieceStarts.empty()) return s;
            size_t const pieces = pos.scan.pieceStarts.size();
            size_t first = pieces > kTailPieces ? pieces - kTailPieces : 0;
            s = detail::ReadTail(partial, c, pos.scan, first, pieces, pos.tail);
            // MKV: sound over a long gap between two frames fills clusters of its own; the video is further back.
            while (s && first > 0 && !pos.tail.streams.empty() && pos.tail.firstVideoPts == kNoTimestamp)
            {
                first -= std::min(first, pieces - first);
                s = detail::ReadTail(partial, c, pos.scan, first, pieces, pos.tail);
            }
            if (!s) return s;
            // An MP4 with chapters ends with one stream more: the muxer writes the chapters as a text track too.
            if (pos.tail.streams.size() < copies + 1 || !pos.tail.streams[0].video)
                return Status::Error(Code::CannotResume, "The output's streams do not match the job.");
            pos.videoUpTo = pos.tail.streams[0].lastPts;
            if (pos.videoUpTo == kNoTimestamp) return Status::Error(Code::CannotResume, "The output's last pieces hold no video.");
            return copied ? detail::CopiedUpTo(partial, c, pos.scan, pos.tail, first, copies, pos.copiedUpTo) : Status::Success();
        }

        // The source timestamp of a video timestamp of the output (file time base), rounded down.
        int64_t SourcePtsOf(int64_t filePts, Rational fileTb, SourceInfo const& info)
        {
            AVRational src{info.timeBase.num, info.timeBase.den};
            return av_rescale_q_rnd(filePts, AVRational{fileTb.num, fileTb.den}, src, AV_ROUND_DOWN) +
                   av_rescale_q(info.startMicroseconds, AVRational{1, AV_TIME_BASE}, src);
        }

        Status JobImpl::ResumeFrom(std::wstring const& jobFile)
        {
            Record r;
            Status s = ReadRecord(jobFile, r);
            if (!s) return s;
            std::string fingerprint;
            s = RecordToDescription(r, jobFile, desc_, copyStreams_, fingerprint);
            if (!s) return s;
            if (!Exists(desc_.spec.source)) return Status::Error(Code::SourceChanged, "The source " + FileNameUtf8(desc_.spec.source) + " is not there any more.");
            if (Fingerprint(desc_.spec.source) != fingerprint)
                return Status::Error(Code::SourceChanged, "The source " + FileNameUtf8(desc_.spec.source) + " is not the file the job was started on.");
            // Create refuses such a job; one started by version 0.3.4 or older can still be there.
            if (OverwritesSource(desc_.spec.source, desc_.spec.output, desc_.partialPath))
                return Status::Error(Code::InvalidArgument, "The job would overwrite its own source " + FileNameUtf8(desc_.spec.source) +
                                                                " and is not continued; start it again with another output name.");
            fingerprint_ = fingerprint;
            int32_t width = desc_.plan.width, height = desc_.plan.height;
            s = OpenReader();
            if (!s) return s;
            SourceInfo const& info = reader_->Info();
            desc_.source = info;
            s = PlanOutput(info, desc_.spec.mode, desc_.plan);
            if (!s) return s;
            if (desc_.plan.width != width || desc_.plan.height != height)
                return Status::Error(Code::CannotResume, "This version plans a different output size for the job; it cannot be continued.");
            {
                std::lock_guard<std::mutex> lock(mutex_);
                progress_.framesTotal = info.frameCountEstimate;
                progress_.secondsTotal = info.durationSeconds;
                progress_.outputPath = desc_.partialPath;
                progress_.encoderName = desc_.encoderName;
            }

            Container c = desc_.spec.encode.container;
            OutputPosition pos;
            if (Exists(desc_.partialPath))
            {
                s = ReadPosition(desc_.partialPath, c, copyStreams_.size(), true, pos);
                if (!s) return s;
            }
            if (!Exists(desc_.partialPath) && Exists(desc_.spec.output))
            {
                alreadyComplete_ = true; // finished and renamed; only the job file was left
                return Status::Success();
            }
            if (pos.scan.finished)
            {
                alreadyComplete_ = true; // finished, but the rename did not happen
                return Status::Success();
            }
            if (pos.scan.pieceStarts.empty()) // nothing whole was written: start again
            {
                if (!r.count("note") && desc_.processorIdentity.starts_with("F0 with ")) desc_.spec.note = kAiNote; // a job of an earlier version
                s = StartFresh();
                return s ? WriteRecord() : s; // the streams copied can be fewer than an older version wrote down
            }

            if (pos.scan.validEnd < pos.scan.fileSize)
            {
                s = detail::TruncateFile(desc_.partialPath, pos.scan.validEnd);
                if (!s) return s;
            }
            WriterOptions wo = MakeWriterOptions(true);
            wo.nextFragmentIndex = int32_t(pos.scan.lastFragmentSequence) + 1;
            wo.videoUpTo = pos.videoUpTo;
            wo.copiedUpTo = pos.copiedUpTo;
            wo.trackShift = pos.scan.trackShift;
            std::unique_ptr<Writer> w;
            s = Writer::Open(wo, w);
            if (s.code == Code::EncoderMissing)
                return Status::Error(Code::CannotResume, "The job was started with the encoder " + desc_.encoderName + ", which cannot be opened now (" + s.message + ").");
            if (!s) return s;
            writer_ = std::move(w);

            int64_t lastSource = SourcePtsOf(pos.videoUpTo, pos.tail.videoTimeBase, info);
            desc_.lastPts = lastSource;
            desc_.resumedBefore = true;
            desc_.secondsDone = ToSeconds(lastSource - (info.startPts == kNoTimestamp ? 0 : info.startPts), info.timeBase);
            desc_.framesDone = pos.scan.videoFrames >= 0 ? pos.scan.videoFrames
                                                         : int64_t(std::llround(desc_.secondsDone * info.frameRate.Value())) + 1;
            // Onto the first frame the output does not hold. The seek aims a little early (a container's rounding of
            // timestamps), and frames the output holds are skipped.
            int64_t margin = std::max<int64_t>(1, av_rescale_q(1, AVRational{1, 1000}, AVRational{info.timeBase.num, info.timeBase.den}));
            // Sound that stopped shortly before the end is read on from its last packet: a source can hold the end of such
            // sound back until more of it comes, and in MPEG-TS a packet of it can begin before the seek point.
            int64_t from = lastSource;
            std::vector<int32_t> goesOn; // the sound tracks that do
            int64_t const most = av_rescale_q(kSoundBackSeconds, AVRational{1, 1}, AVRational{info.timeBase.num, info.timeBase.den});
            for (size_t i = 0; i < copyStreams_.size(); ++i)
            {
                if (pos.copiedUpTo[i] == kNoTimestamp) continue;
                bool const sound = std::any_of(info.streams.begin(), info.streams.end(), [&](auto const& st) {
                    return st.index == copyStreams_[i] && st.kind == StreamKind::Audio;
                });
                int64_t const last = SourcePtsOf(pos.copiedUpTo[i], pos.tail.streams[i + 1].timeBase, info);
                if (!sound || last < lastSource - most) continue;
                from = std::min(from, last);
                goesOn.push_back(copyStreams_[i]);
            }
            // A file can hold the sound far ahead of the picture (a low frame rate): what follows the sound written is then
            // before the keyframe sought, and it is read from further back.
            int64_t const start = info.startPts == kNoTimestamp ? 0 : info.startPts;
            int64_t back = av_rescale_q(10, AVRational{1, 1}, AVRational{info.timeBase.num, info.timeBase.den});
            for (;; from -= back, back *= 2)
            {
                s = reader_->Seek(from - margin, SeekMode::AtOrAfter, pending_);
                while (s && writer_->AlreadyWritten(pending_.pts)) s = reader_->Next(pending_);
                if ((!s && s.code != Code::EndOfStream) || from <= start ||
                    std::all_of(goesOn.begin(), goesOn.end(), [&](int32_t i) { return writer_->Joined(i); }))
                    break;
            }
            if (s.code == Code::EndOfStream)
            {
                pending_ = Frame{};
                s = Status::Success();
            }
            if (!s) return s;
            std::lock_guard<std::mutex> lock(mutex_);
            progress_.framesDone = desc_.framesDone;
            progress_.secondsDone = desc_.secondsDone;
            progress_.lastPts = desc_.lastPts;
            progress_.interrupted = true;
            return Status::Success();
        }

        Status JobImpl::Fail(Status s)
        {
            try
            {
                if (writer_) writer_->Suspend(); // keeps every whole piece; its own error, if any, is the same one
            }
            catch (std::bad_alloc const&)
            {
            }
            if (begun_ && !ended_) proc_.End();
            ended_ = true;
            return s;
        }

        Status JobImpl::Complete()
        {
            if (writer_)
            {
                Status s = writer_->Finish();
                if (!s) return Fail(s);
            }
            JobProgress last = Progress();
            reader_.reset();
            writer_.reset();
            DWORD flags = MOVEFILE_WRITE_THROUGH | (desc_.spec.overwrite ? MOVEFILE_REPLACE_EXISTING : 0);
            bool renamed = !Exists(desc_.partialPath) && Exists(desc_.spec.output);
            if (!renamed && !MoveFileExW(desc_.partialPath.c_str(), desc_.spec.output.c_str(), flags))
                return Fail(Status::Error(Code::Io, "The finished output cannot be renamed to " + FileNameUtf8(desc_.spec.output) +
                                                        " (Windows error " + std::to_string(GetLastError()) + "); it is " +
                                                        FileNameUtf8(desc_.partialPath) + "."));
            DeleteFileW(desc_.jobFile.c_str());
            EditList(desc_.spec.unfinishedListFolder, desc_.jobFile, false);
            if (begun_) proc_.End();
            ended_ = true;
            std::lock_guard<std::mutex> lock(mutex_);
            progress_ = last;
            progress_.finished = true;
            progress_.outputPath = desc_.spec.output;
            return Status::Success();
        }

        void JobImpl::Account(Frame const& f, bool made)
        {
            auto now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lock(mutex_);
            if (made)
            {
                ++progress_.framesDone;
                times_.push_back(now);
                while (times_.size() > 31) times_.pop_front();
                if (times_.size() > 1)
                    progress_.framesPerSecond = double(times_.size() - 1) /
                                                std::max(1e-6, std::chrono::duration<double>(times_.back() - times_.front()).count());
            }
            progress_.lastPts = f.pts;
            SourceInfo const& info = reader_->Info();
            progress_.secondsDone = ToSeconds(f.pts - (info.startPts == kNoTimestamp ? 0 : info.startPts), info.timeBase);
        }

        Status JobImpl::Run(FrameMadeFn const& onFrame)
        {
            try
            {
                return MakeFrames(onFrame);
            }
            catch (std::bad_alloc const&) // the app runs a job on a thread of its own, where this would end the app
            {
                return Fail(Status::Error(Code::Internal, "Out of memory."));
            }
        }

        Status JobImpl::MakeFrames(FrameMadeFn const& onFrame)
        {
            if (ended_) return Status::Error(Code::InvalidArgument, "The job has ended; resume it from its job file.");
            if (!begun_)
            {
                std::string identity;
                Status s = proc_.Begin(reader_ ? reader_->Info() : desc_.source, desc_.plan, identity);
                if (!s) return s;
                begun_ = true;
                if (identity != desc_.processorIdentity)
                {
                    proc_.End();
                    ended_ = true;
                    return Status::Error(Code::CannotResume, IdentityDifference(desc_.processorIdentity, identity));
                }
            }
            if (alreadyComplete_) return Complete();
            for (;;)
            {
                if (stop_)
                {
                    Status s = writer_ ? writer_->Suspend() : Status::Success();
                    if (begun_ && !ended_) proc_.End();
                    ended_ = true;
                    return s ? Status::Error(Code::Stopped, "") : s;
                }
                if (pause_)
                {
                    pause_ = false;
                    return Status::Error(Code::Paused, "");
                }
                Frame src;
                Status s;
                using Clock = std::chrono::steady_clock;
                auto const t0 = Clock::now();
                if (!pending_.Empty())
                {
                    src = std::move(pending_);
                    pending_ = Frame{};
                }
                else if (!ahead_.Empty())
                {
                    src = std::move(ahead_);
                    ahead_ = Frame{};
                }
                else
                {
                    s = aheadEnd_ ? Status::Error(Code::EndOfStream, "") : reader_->Next(src);
                    if (s.code == Code::EndOfStream) return Complete();
                    if (!s) return Fail(s);
                }
                if (writer_->AlreadyWritten(src.pts)) continue;
                // the frame after this one, for a processor that starts on it early; a read error waits until that
                // frame's turn (this one is made first)
                Frame const* next = nullptr;
                if (proc_.WantsNextFrame())
                {
                    while (ahead_.Empty() && !aheadEnd_)
                    {
                        Status r = reader_->Next(ahead_);
                        if (r.code == Code::EndOfStream || !r)
                        {
                            ahead_ = Frame{};
                            aheadEnd_ = r.code == Code::EndOfStream;
                            break;
                        }
                        if (writer_->AlreadyWritten(ahead_.pts)) ahead_ = Frame{};
                    }
                    if (!ahead_.Empty()) next = &ahead_;
                }
                auto const t1 = Clock::now();
                Frame made;
                s = proc_.Process(src, next, made, cancel_);
                if (s.code == Code::Cancelled && stop_)
                {
                    pending_ = std::move(src);
                    continue; // the top of the loop stops
                }
                if (!s) return Fail(s);
                made.pts = src.pts;
                made.duration = src.duration;
                made.timeBase = src.timeBase;
                auto const t2 = Clock::now();
                s = writer_->WriteVideo(made);
                if (!s) return Fail(s);
                auto const t3 = Clock::now();
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    JobTimes& t = progress_.times;
                    ++t.frames;
                    t.read += std::chrono::duration<double>(t1 - t0).count();
                    t.process += std::chrono::duration<double>(t2 - t1).count();
                    t.write += std::chrono::duration<double>(t3 - t2).count();
                }
                Account(src, true);
                if (onFrame) onFrame(src, made, Progress());
            }
        }
    }

    // The headline of an identity is its text up to the first ": " (F0: "F0 with the Flash model (INT8 ConvRot)").
    std::string IdentityDifference(std::string const& started, std::string const& now)
    {
        auto headline = [](std::string const& s) {
            size_t c = s.find(": ");
            return c == std::string::npos ? s : s.substr(0, c);
        };
        std::string const a = headline(started), b = headline(now);
        if (a != b)
            return "This job was started with " + a + "; now it is " + b + ". The frames would not match: load what the job was started with, "
                   "or start the job again.";
        return "This job was started with other settings or model files (" + started + "; now: " + now +
               "). The frames would not match: use the same, or start the job again.";
    }

    Status Job::Create(JobSpec const& spec, FrameProcessor& processor, std::unique_ptr<Job>& out)
    {
        out.reset();
        Status s = LoadFFmpeg();
        if (!s) return s;
        auto j = std::make_unique<JobImpl>(processor);
        s = j->Create(spec);
        if (!s) return s;
        out = std::move(j);
        return Status::Success();
    }

    Status Job::Resume(std::wstring const& jobFile, FrameProcessor& processor, std::unique_ptr<Job>& out)
    try
    {
        out.reset();
        Status s = LoadFFmpeg();
        if (!s) return s;
        auto j = std::make_unique<JobImpl>(processor);
        s = j->ResumeFrom(jobFile);
        if (!s) return s;
        out = std::move(j);
        return Status::Success();
    }
    catch (std::bad_alloc const&) // the buffer of the frame to go on from: the job can be continued later
    {
        return Status::Error(Code::Internal, "Out of memory.");
    }

    std::wstring JobFileFor(std::wstring const& output) { return output + L".srjob"; }

    Status CheckOutputSize(OutputPlan const& plan, EncodeSettings const& asked, SizePolicy policy, SizedEncoding& out)
    {
        if (policy.smallerSize == SizePolicy{}.smallerSize)
            policy.smallerSize = plan.mode == OutputMode::X4  ? "a smaller size (2x or Full HD)"
                                 : plan.mode == OutputMode::X2 ? "a smaller size (Full HD or HD)"
                                                               : "a smaller size";
        return ResolveEncodingForSize(asked, plan.width, plan.height, policy, out);
    }

    std::wstring PartialPathFor(std::wstring const& output)
    {
        size_t slash = output.find_last_of(L"\\/");
        size_t dot = output.find_last_of(L'.');
        if (dot == std::wstring::npos || (slash != std::wstring::npos && dot < slash)) return output + L".partial";
        return output.substr(0, dot) + L".partial" + output.substr(dot);
    }

    Status InspectJob(std::wstring const& jobFile, JobDescription& out)
    {
        out = {};
        Status s = LoadFFmpeg();
        if (!s) return s;
        Record r;
        s = ReadRecord(jobFile, r);
        if (!s) return s;
        std::vector<int32_t> copies;
        std::string fingerprint;
        s = RecordToDescription(r, jobFile, out, copies, fingerprint);
        if (!s) return s;
        if (!Exists(out.partialPath)) return Status::Success();
        OutputPosition pos;
        s = ReadPosition(out.partialPath, out.spec.encode.container, copies.size(), false, pos);
        if (!s) return s;
        if (pos.videoUpTo == kNoTimestamp) return Status::Success();
        out.lastPts = SourcePtsOf(pos.videoUpTo, pos.tail.videoTimeBase, out.source);
        out.secondsDone = ToSeconds(out.lastPts - (out.source.startPts == kNoTimestamp ? 0 : out.source.startPts), out.source.timeBase);
        out.framesDone = pos.scan.videoFrames >= 0 ? pos.scan.videoFrames : int64_t(std::llround(out.secondsDone * out.source.frameRate.Value())) + 1;
        out.resumedBefore = true;
        return Status::Success();
    }

    Status DiscardJob(std::wstring const& jobFile, bool deleteOutput, std::wstring const& unfinishedListFolder)
    {
        Record r;
        if (ReadRecord(jobFile, r).Ok() && deleteOutput)
        {
            std::wstring partial = Wide(Get(r, "partial"));
            if (!partial.empty() && Exists(partial) && !DeleteFileW(partial.c_str()))
                return Status::Error(Code::Io, "The partial output " + FileNameUtf8(partial) + " cannot be deleted.");
        }
        if (Exists(jobFile) && !DeleteFileW(jobFile.c_str())) return Status::Error(Code::Io, "The job file cannot be deleted.");
        return EditList(unfinishedListFolder, jobFile, false);
    }

    std::vector<std::wstring> ListUnfinishedJobs(std::wstring const& unfinishedListFolder)
    {
        std::vector<std::wstring> r;
        if (unfinishedListFolder.empty()) return r;
        std::string text;
        if (!ReadWholeFile(unfinishedListFolder + L"\\" + kListName, text)) return r;
        std::istringstream in(text);
        std::vector<std::wstring> gone;
        for (std::string l; std::getline(in, l);)
        {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l.empty()) continue;
            std::wstring p = Wide(l);
            if (Exists(p))
                r.push_back(p);
            else
                gone.push_back(p);
        }
        for (auto const& g : gone) EditList(unfinishedListFolder, g, false);
        return r;
    }

    Status RewriteAsStandardMp4(std::wstring const& path, std::function<bool(double)> const& progress)
    {
        Status s = LoadFFmpeg();
        if (!s) return s;
        detail::Demuxer in;
        s = in.Open(path, nullptr);
        if (!s) return s;
        std::wstring tmp = path + L".rewrite.mp4";
        AVFormatContext* oc = nullptr;
        if (avformat_alloc_output_context2(&oc, nullptr, "mp4", nullptr) < 0 || !oc) return Status::Error(Code::Mux, "The mp4 muxer is missing.");
        auto fail = [&](Status e) {
            if (oc)
            {
                if (oc->pb) avio_closep(&oc->pb);
                avformat_free_context(oc);
                oc = nullptr;
            }
            DeleteFileW(tmp.c_str());
            return e;
        };
        std::vector<int> map(in.fmt->nb_streams, -1);
        for (unsigned i = 0; i < in.fmt->nb_streams; ++i)
        {
            AVStream* ist = in.fmt->streams[i];
            // The chapter and timecode tracks: the muxer makes them again from the chapters and the metadata.
            if (ist->codecpar->codec_type == AVMEDIA_TYPE_DATA) continue;
            AVStream* ost = avformat_new_stream(oc, nullptr);
            if (!ost) return fail(Status::Error(Code::Internal, "Out of memory."));
            avcodec_parameters_copy(ost->codecpar, ist->codecpar);
            ost->codecpar->codec_tag = 0;
            ost->time_base = ist->time_base;
            ost->disposition = ist->disposition;
            ost->sample_aspect_ratio = ist->sample_aspect_ratio;
            ost->avg_frame_rate = ist->avg_frame_rate;
            av_dict_copy(&ost->metadata, ist->metadata, 0);
            map[i] = ost->index;
        }
        av_dict_copy(&oc->metadata, in.fmt->metadata, 0);
        for (unsigned i = 0; i < in.fmt->nb_chapters; ++i)
        {
            AVChapter const* ch = in.fmt->chapters[i];
            auto* c = static_cast<AVChapter*>(av_mallocz(sizeof(AVChapter)));
            if (!c) break;
            c->id = ch->id;
            c->time_base = ch->time_base;
            c->start = ch->start;
            c->end = ch->end;
            av_dict_copy(&c->metadata, ch->metadata, 0);
            av_dynarray_add_nofree(&oc->chapters, reinterpret_cast<int*>(&oc->nb_chapters), c);
        }
        int r = avio_open(&oc->pb, Utf8(tmp).c_str(), AVIO_FLAG_WRITE);
        if (r < 0) return fail(Status::Error(Code::Io, "The file " + FileNameUtf8(tmp) + " cannot be written."));
        oc->flags |= AVFMT_FLAG_BITEXACT;
        r = avformat_write_header(oc, nullptr);
        if (r < 0) return fail(Status::Error(Code::Mux, "The rewrite cannot start (" + detail::AvErrorText(r) + ")."));
        double total = in.fmt->duration > 0 ? double(in.fmt->duration) / AV_TIME_BASE : 0.0;
        AVPacket* pkt = av_packet_alloc();
        while (pkt && (r = av_read_frame(in.fmt, pkt)) >= 0)
        {
            AVStream* ist = in.fmt->streams[pkt->stream_index];
            int o = map[size_t(pkt->stream_index)];
            if (o < 0)
            {
                av_packet_unref(pkt);
                continue;
            }
            if (progress && total > 0 && pkt->dts != AV_NOPTS_VALUE)
                if (!progress(std::clamp(double(pkt->dts) * av_q2d(ist->time_base) / total, 0.0, 1.0)))
                {
                    av_packet_free(&pkt);
                    return fail(Status::Error(Code::Cancelled, ""));
                }
            pkt->stream_index = o;
            av_packet_rescale_ts(pkt, ist->time_base, oc->streams[o]->time_base);
            pkt->pos = -1;
            r = av_interleaved_write_frame(oc, pkt);
            if (r < 0)
            {
                av_packet_free(&pkt);
                return fail(Status::Error(Code::Mux, "The rewrite failed (" + detail::AvErrorText(r) + ")."));
            }
        }
        if (!pkt) return fail(Status::Error(Code::Internal, "Out of memory."));
        av_packet_free(&pkt);
        // Not the end but a read error: the copy is cut short and must not replace the file.
        if (r != AVERROR_EOF || in.file.Failed())
            return fail(Status::Error(Code::Io, "Reading " + FileNameUtf8(path) + " failed; the file is left as it was."));
        r = av_write_trailer(oc);
        if (r < 0) return fail(Status::Error(Code::Mux, "The rewrite cannot be finished (" + detail::AvErrorText(r) + ")."));
        avio_closep(&oc->pb);
        avformat_free_context(oc);
        oc = nullptr;
        in.Close();
        if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            return fail(Status::Error(Code::Io, "The rewritten file cannot replace " + FileNameUtf8(path) + "."));
        if (progress) progress(1.0);
        return Status::Success();
    }
}
