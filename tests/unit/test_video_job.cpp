// The video module on the processor: its file calls (src/video/Files_*.cpp), and whole jobs with bicubic frames and FFmpeg's
// MPEG-4 encoder in the place of the model and NVIDIA's. The clips are made here: each frame has a brightness of its own, so
// that a result shows which frame of the source each of its frames is.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "test.h"
#include "test_os.h"
#include "video/FFmpegRuntime.h"
#include "video/Files.h"
#include "video/Internal.h"
#include "video/Job.h"
#include "video/Reader.h"
#include "video/Resample.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavformat/avformat.h>
}

namespace fs = std::filesystem;
using namespace srup_video;
using detail::File;
using detail::FileAccess;

namespace {

// Emptied at the start, gone at the end. Its name is not ASCII, as users' names are.
struct Folder {
    fs::path path;
    explicit Folder(const char* name)
        : path(fs::temp_directory_path() / ("srup_unit_" + std::string(name) + "_" + std::to_string(srup_test::process_id())) / L"gr\u00fcn \u4e2d") {
        fs::remove_all(path.parent_path());
        fs::create_directories(path);
    }
    ~Folder() {
        std::error_code ec;
        fs::remove_all(path.parent_path(), ec);
    }
    std::wstring operator/(const wchar_t* name) const { return (path / name).wstring(); }
};

bool ok(const Status& s) {
    if (!s) std::printf("  %s\n", s.message.c_str());
    return s.Ok();
}

constexpr int kW = 160, kH = 90, kRate = 25;
int level(int64_t frame) { return static_cast<int>(40 + 3 * frame); }  // of up to 60 frames

// Encodes a frame, or the end (null), into the file.
bool encode(AVFormatContext* f, AVCodecContext* c, AVStream* s, AVFrame* frame) {
    if (avcodec_send_frame(c, frame) < 0) return false;
    AVPacket* p = av_packet_alloc();
    int r = 0;
    while ((r = avcodec_receive_packet(c, p)) >= 0) {
        av_packet_rescale_ts(p, c->time_base, s->time_base);
        p->stream_index = s->index;
        if ((r = av_interleaved_write_frame(f, p)) < 0) break;
    }
    av_packet_free(&p);
    return r == AVERROR(EAGAIN) || r == AVERROR_EOF;
}

AVCodecContext* encoder(AVFormatContext* f, AVCodecID id, AVStream** stream, const std::function<void(AVCodecContext&)>& set) {
    const AVCodec* codec = avcodec_find_encoder(id);
    AVCodecContext* c = codec ? avcodec_alloc_context3(codec) : nullptr;
    if (!c) return nullptr;
    set(*c);
    if (f->oformat->flags & AVFMT_GLOBALHEADER) c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    *stream = avformat_new_stream(f, nullptr);
    if (!*stream || avcodec_open2(c, codec, nullptr) < 0 || avcodec_parameters_from_context((*stream)->codecpar, c) < 0) avcodec_free_context(&c);
    if (c) (*stream)->time_base = c->time_base;
    return c;
}

// A clip of MPEG-4 (interlaced: MPEG-2) with a tone in AAC beside it.
bool make_clip(const std::wstring& path, int frames, bool interlaced = false) {
    if (!ok(LoadFFmpeg())) return false;
    AVFormatContext* f = nullptr;
    const std::string name = detail::Utf8(path);
    if (avformat_alloc_output_context2(&f, nullptr, nullptr, name.c_str()) < 0) return false;
    AVStream *vs = nullptr, *as = nullptr;
    AVCodecContext* v = encoder(f, interlaced ? AV_CODEC_ID_MPEG2VIDEO : AV_CODEC_ID_MPEG4, &vs, [&](AVCodecContext& c) {
        c.width = kW, c.height = kH;
        c.pix_fmt = AV_PIX_FMT_YUV420P;
        c.time_base = AVRational{1, kRate}, c.framerate = AVRational{kRate, 1};
        c.gop_size = 12;
        c.bit_rate = 2000000;
        c.flags |= AV_CODEC_FLAG_FRAME_DURATION;  // else the last frame has none, and the MP4 ends before it
        if (interlaced) c.flags |= AV_CODEC_FLAG_INTERLACED_DCT | AV_CODEC_FLAG_INTERLACED_ME, c.field_order = AV_FIELD_TT;
    });
    AVCodecContext* a = encoder(f, AV_CODEC_ID_AAC, &as, [](AVCodecContext& c) {
        c.sample_rate = 48000, c.sample_fmt = AV_SAMPLE_FMT_FLTP, c.time_base = AVRational{1, 48000}, c.bit_rate = 64000;
        av_channel_layout_default(&c.ch_layout, 1);
    });
    bool good = v && a && avio_open(&f->pb, name.c_str(), AVIO_FLAG_WRITE) >= 0 && avformat_write_header(f, nullptr) >= 0;
    AVFrame* p = av_frame_alloc();
    AVFrame* t = av_frame_alloc();
    if (good) {
        p->width = kW, p->height = kH, p->format = AV_PIX_FMT_YUV420P;
        t->nb_samples = a->frame_size, t->format = a->sample_fmt, t->sample_rate = a->sample_rate;
        av_channel_layout_copy(&t->ch_layout, &a->ch_layout);
        good = av_frame_get_buffer(p, 0) >= 0 && av_frame_get_buffer(t, 0) >= 0;
    }
    int64_t samples = 0;
    for (int i = 0; good && i < frames; ++i) {
        good = av_frame_make_writable(p) >= 0;
        if (!good) break;
        for (int y = 0; y < kH; ++y) std::fill_n(p->data[0] + y * p->linesize[0], kW, static_cast<uint8_t>(level(i)));
        for (int k = 1; k < 3; ++k)
            for (int y = 0; y < kH / 2; ++y) std::fill_n(p->data[k] + y * p->linesize[k], kW / 2, static_cast<uint8_t>(128));
        p->pts = i, p->duration = 1;
        if (interlaced) p->flags |= AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST;
        good = encode(f, v, vs, p);
        for (; good && samples * kRate < static_cast<int64_t>(i + 1) * 48000; samples += t->nb_samples) {
            good = av_frame_make_writable(t) >= 0;
            if (!good) break;
            for (int n = 0; n < t->nb_samples; ++n)
                reinterpret_cast<float*>(t->data[0])[n] = 0.2f * static_cast<float>(std::sin(static_cast<double>(samples + n) * 0.0576));
            t->pts = samples;
            good = encode(f, a, as, t);
        }
    }
    good = good && encode(f, v, vs, nullptr) && encode(f, a, as, nullptr) && av_write_trailer(f) >= 0;
    av_frame_free(&p);
    av_frame_free(&t);
    avcodec_free_context(&v);
    avcodec_free_context(&a);
    if (f->pb) avio_closep(&f->pb);
    avformat_free_context(f);
    return good;
}

class Bicubic : public FrameProcessor {
public:
    Status Begin(const SourceInfo&, const OutputPlan& plan, std::string& identity) override {
        w_ = plan.width, h_ = plan.height;
        identity = "bicubic";
        return Status::Success();
    }
    Status Process(const Frame& in, Frame& out, const std::atomic<bool>&) override { return ResampleBicubic(in, w_, h_, out); }

private:
    int32_t w_ = 0, h_ = 0;
};

// Whether the video is `frames` frames of the source, each once and in order, at twice its size, with its sound.
void check_result(const std::wstring& path, int frames, const char* what) {
    std::unique_ptr<Reader> r;
    if (!ok(Reader::Open(path, {}, r))) {
        CHECK(!"the result opens");
        return;
    }
    CHECK(r->Info().width == 2 * kW && r->Info().height == 2 * kH);
    CHECK(std::any_of(r->Info().streams.begin(), r->Info().streams.end(), [](const StreamSummary& s) { return s.kind == StreamKind::Audio && s.codec == "aac"; }));
    int n = 0, wrong = 0;
    double worst = 0;
    Frame f;
    Status s;
    for (; (s = r->Next(f)); ++n) {
        const double seen = f.data[0][kH * f.stride[0] + kW * 3 + 1], off = std::abs(seen - (level(n) - 16) * 255.0 / 219.0);  // RGB of a gray
        worst = std::max(worst, off);
        if (off > 1.7) ++wrong;  // half way to the next frame's
        if (std::abs(f.Seconds() - static_cast<double>(n) / kRate) > 0.002) ++wrong;
    }
    if (n != frames || wrong) std::printf("  %s: %d frames, %d wrong, at most %.2f off\n", what, n, wrong, worst);
    CHECK(s.code == Code::EndOfStream);
    CHECK(n == frames && wrong == 0);
}

JobSpec spec_for(const std::wstring& in, const std::wstring& out) {
    JobSpec s;
    s.source = in, s.output = out;
    s.mode = OutputMode::X2;
    s.encode.container = out.ends_with(L".mkv") ? Container::Mkv : Container::Mp4;
    s.encoderNameOverride = "mpeg4";
    return s;
}

// Runs the job until `stop` more frames are made (-1: to its end).
Code run(std::unique_ptr<Job>& job, int stop = -1) {
    int made = 0;
    const Status s = job->Run([&](const Frame&, const Frame&, const JobProgress&) {
        if (++made == stop) job->RequestStop();
    });
    if (!s && s.code != Code::Stopped) ok(s);
    return s.code;
}

}  // namespace

TEST(video_text_of_paths) {
    for (const std::wstring& w : {std::wstring(L"abc"), std::wstring(L"gr\u00fcn \u4e2d \U0001f600 \u07ff\u0800\uffff"), std::wstring()})
        CHECK(detail::Wide(detail::Utf8(w)) == w);
    CHECK(detail::Utf8(L"\u00e4\u4e2d\U0001f600") == "\xc3\xa4\xe4\xb8\xad\xf0\x9f\x98\x80");
    for (const char* bad : {"\xff", "a\xc3", "\xe4\xb8", "\xc0\xaf", "\xed\xa0\x80"}) CHECK(detail::Wide(bad).find(L'\ufffd') != std::wstring::npos);
    const std::wstring sep(1, detail::kSeparator);
    CHECK(detail::FileNameUtf8(sep + L"a" + sep + L"b.mp4") == "b.mp4");
    CHECK(PartialPathFor(sep + L"a.b" + sep + L"c.mp4") == sep + L"a.b" + sep + L"c.partial.mp4");
    CHECK(PartialPathFor(sep + L"a.b" + sep + L"c") == sep + L"a.b" + sep + L"c.partial");
#ifndef _WIN32
    CHECK(detail::FileNameUtf8(L"/a/b\\c.mp4") == "b\\c.mp4");  // a stroke like any other there
#endif
}

TEST(video_files) {
    const Folder dir("video_files");
    const std::wstring p = dir / L"a.bin", q = dir / L"b.bin";
    char buf[16] = {};
    uint32_t got = 99;
    {
        File f;
        const detail::FileError e = f.Open(p, FileAccess::Read);
        CHECK(!e.Ok() && e.NotFound() && !e.Text().empty() && !f.IsOpen());
        CHECK(f.Open(p, FileAccess::Modify).NotFound());
        CHECK(!detail::Exists(p));
        CHECK(f.Open(p, FileAccess::Create).Ok() && f.IsOpen());
        CHECK(f.WriteAt(0, "0123456789", 10).Ok() && f.WriteAt(4, "xy", 2).Ok() && f.WriteAt(12, "z", 1).Ok());
        CHECK(f.Flush().Ok() && f.Size() == 13);
        CHECK(f.Cut(8).Ok() && f.Size() == 8);

        // while it is written: others read it, nobody else writes it
        File r, w;
        CHECK(r.Open(p, FileAccess::Read).Ok() && r.ReadAt(3, buf, sizeof buf, got).Ok() && got == 5 && std::string(buf, 5) == "3xy67");
        CHECK(r.ReadAt(8, buf, sizeof buf, got).Ok() && got == 0);
        CHECK(!w.Open(p, FileAccess::Modify).Ok() && !w.Open(p, FileAccess::Create).Ok() && !w.Open(p, FileAccess::Alone).Ok());
        CHECK(f.Size() == 8);  // Create has not emptied it
    }
    {
        File f;
        CHECK(f.Open(p, FileAccess::Modify).Ok() && f.Size() == 8);
        f.Close();
        CHECK(f.Open(p, FileAccess::Alone).Ok() && f.Size() == 8);
        CHECK(f.Open(q, FileAccess::Alone).Ok() && f.Size() == 0);  // (made; the one before is closed)
    }
    CHECK(!detail::Rename(p, q, false).Ok() && detail::Exists(p) && fs::file_size(q) == 0);
    CHECK(detail::Rename(p, q, true).Ok() && !detail::Exists(p) && fs::file_size(q) == 8);
    CHECK(detail::Rename(q, p, false).Ok() && !detail::Exists(q) && fs::file_size(p) == 8);
    CHECK(detail::Remove(p) && !detail::Exists(p) && !detail::Remove(p));
    detail::MakeFolder(dir / L"made");
    CHECK(detail::Exists(dir / L"made"));
    detail::MakeFolder(dir / L"made");
    File f;
    CHECK(!f.Open(dir / L"made", FileAccess::Read).Ok() && !f.Open(dir / L"made", FileAccess::Create).Ok());
#ifdef _WIN32
    CHECK(detail::SamePath(L"C:\\A\\b.MP4", L"c:\\a\\B.mp4"));
#else
    CHECK(!detail::SamePath(L"/A", L"/a") && detail::SamePath(L"/a", L"/a"));
#endif
}

TEST(video_job_from_start_to_end) {
    const Folder dir("video_whole");
    const std::wstring in = dir / L"clip.mp4";
    CHECK(make_clip(in, 60));
    for (const wchar_t* name : {L"out.mp4", L"out.mkv"}) {
        const std::wstring out = dir / name;
        Bicubic frames;
        std::unique_ptr<Job> job;
        CHECK(ok(Job::Create(spec_for(in, out), frames, job)));
        if (!job) return;
        CHECK(detail::Exists(JobFileFor(out)) && detail::Exists(PartialPathFor(out)));
        CHECK(run(job) == Code::Ok);
        CHECK(job->Progress().finished && job->Progress().outputPath == out);
        job.reset();
        CHECK(!detail::Exists(JobFileFor(out)) && !detail::Exists(PartialPathFor(out)));
        check_result(out, 60, "whole");
        CHECK(!Job::Create(spec_for(in, out), frames, job).Ok());  // the name is taken
    }
    // over an earlier result, and never over the source
    Bicubic frames;
    std::unique_ptr<Job> job;
    JobSpec s = spec_for(in, dir / L"out.mp4");
    std::ofstream(fs::path(s.output), std::ios::binary | std::ios::trunc) << "old";
    s.overwrite = true;
    CHECK(ok(Job::Create(s, frames, job)));
    if (job) CHECK(run(job) == Code::Ok);
    job.reset();
    check_result(s.output, 60, "over an old one");
    s.output = in;
    CHECK(!Job::Create(s, frames, job).Ok());
    s = spec_for(dir / L"none.mp4", dir / L"new.mp4");
    CHECK(Job::Create(s, frames, job).code == Code::NotFound);
}

TEST(video_job_stopped_and_continued) {
    const Folder dir("video_resume");
    const std::wstring in = dir / L"clip.mp4", lists = dir / L"lists";
    CHECK(make_clip(in, 60));
    for (const wchar_t* name : {L"out.mp4", L"out.mkv"}) {
        const std::wstring out = dir / name, file = JobFileFor(out);
        Bicubic frames;
        std::unique_ptr<Job> job;
        JobSpec s = spec_for(in, out);
        s.unfinishedListFolder = lists;
        CHECK(ok(Job::Create(s, frames, job)));
        if (!job) return;
        CHECK(run(job, 20) == Code::Stopped);
        job.reset();
        CHECK(ListUnfinishedJobs(lists) == std::vector<std::wstring>{file});
        JobDescription d;
        CHECK(ok(InspectJob(file, d)) && d.framesDone > 0 && d.framesDone <= 20 && d.spec.source == in && d.spec.output == out);
        CHECK(d.source.width == kW && d.source.height == kH && d.plan.width == 2 * kW && d.plan.height == 2 * kH);
        CHECK(!Job::Create(s, frames, job).Ok());  // the unfinished job is in the way
        // what a crash leaves: a piece that is not whole
        std::ofstream(fs::path(PartialPathFor(out)), std::ios::binary | std::ios::app) << std::string(1000, 'x');
        CHECK(ok(Job::Resume(file, frames, job)));
        if (!job) return;
        CHECK(run(job, 15) == Code::Stopped);
        job.reset();
        CHECK(ok(Job::Resume(file, frames, job)));
        if (!job) return;
        CHECK(run(job) == Code::Ok && job->Progress().interrupted);
        job.reset();
        CHECK(ListUnfinishedJobs(lists).empty() && !detail::Exists(file) && !detail::Exists(PartialPathFor(out)));
        check_result(out, 60, "continued twice");
        if (s.encode.container == Container::Mp4) {
            CHECK(ok(RewriteAsStandardMp4(out)));
            check_result(out, 60, "rewritten");
        }
    }
}

TEST(video_job_of_a_changed_source) {
    const Folder dir("video_changed");
    const std::wstring in = dir / L"clip.mp4", out = dir / L"out.mp4", file = JobFileFor(out);
    CHECK(make_clip(in, 40));
    Bicubic frames;
    std::unique_ptr<Job> job;
    CHECK(ok(Job::Create(spec_for(in, out), frames, job)));
    if (!job) return;
    CHECK(run(job, 10) == Code::Stopped);
    job.reset();
    CHECK(make_clip(in, 41));
    CHECK(Job::Resume(file, frames, job).code == Code::SourceChanged);
    job.reset();
    CHECK(ok(DiscardJob(file, true, {})) && !detail::Exists(file) && !detail::Exists(PartialPathFor(out)));
}

TEST(video_reader_deinterlaces) {
    const Folder dir("video_fields");
    const std::wstring in = dir / L"fields.ts";
    CHECK(make_clip(in, 30, true));
    CHECK(avfilter_get_by_name("bwdif") != nullptr);
    std::unique_ptr<Reader> r;
    CHECK(ok(Reader::Open(in, {}, r)));
    if (!r) return;
    CHECK(r->Info().deinterlaced);
    int n = 0;
    Frame f;
    while (r->Next(f)) ++n;
    CHECK(n == 30);
}

TEST(video_encoder_for_a_large_picture) {
    EncodeSettings asked;
    asked.codec = Codec::H264;
    asked.encoder = Encoder::Auto;
    SizePolicy policy;
    policy.askEncoders = false;
    SizedEncoding out;
    CHECK(ResolveEncodingForSize(asked, 4096, 2160, policy, out).Ok() && !out.h265ForSize && !out.windowsForSize);
    CHECK(ResolveEncodingForSize(asked, 5760, 3240, policy, out).Ok() && out.h265ForSize && out.encode.codec == Codec::H265);
    policy.h265WhenH264TooLarge = false;
    const Status s = ResolveEncodingForSize(asked, 5760, 3240, policy, out);
#ifdef _WIN32
    CHECK(s.Ok() && out.windowsForSize && out.encode.encoder == Encoder::Windows);
#else
    CHECK(s.code == Code::FrameSizeUnsupported && !out.windowsForSize && s.message.find("Windows") == std::string::npos);
#endif
}

#ifndef _WIN32
// Without the driver's encoder the message names what is missing. With it there is nothing to see, and the card stays alone.
TEST(video_encoder_without_the_driver) {
    const std::string missing = detail::MissingDriverLibrary();
    if (missing.empty()) return;
    const Folder dir("video_no_encoder");
    const std::wstring in = dir / L"clip.mp4", out = dir / L"out.mp4";
    CHECK(make_clip(in, 5));
    JobSpec spec = spec_for(in, out);
    spec.encoderNameOverride.clear();
    Bicubic frames;
    std::unique_ptr<Job> job;
    const Status s = Job::Create(spec, frames, job);
    CHECK(s.code == Code::EncoderMissing);
    CHECK(s.message.find(missing + " is missing") != std::string::npos && s.message.find("permitted") == std::string::npos);
    CHECK(!detail::Exists(out));
    // nor is a smaller picture advised
    SizedEncoding sized;
    const Status large = ResolveEncodingForSize(spec.encode, 5120, 2880, SizePolicy{}, sized);
    CHECK(large.code == Code::EncoderMissing && large.message.find(missing) != std::string::npos);
}
#endif
