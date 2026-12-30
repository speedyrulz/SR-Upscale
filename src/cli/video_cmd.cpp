// srupscale-cli video: makes a video in one of the four output modes through the video module (src/video): reads the
// source, makes every frame, encodes and writes the output with the audio copied, resumable after Ctrl+C or a crash.
#include <windows.h>

#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "video/FFmpegRuntime.h"
#include "video/Job.h"
#include "video/Reader.h"
#include "video/Resample.h"
#include "video/F0Processor.h"
#include "video_models.h"

using namespace srup_video;

namespace {

std::wstring wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring r(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), r.data(), n);
    return r;
}

std::string narrow(const std::wstring& s) {
    if (s.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0, nullptr, nullptr);
    std::string r(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), r.data(), n, nullptr, nullptr);
    return r;
}

// A path as typed, made absolute: the job file keeps it, and a resume may come from another folder.
std::wstring absolute(const std::wstring& p) {
    std::error_code ec;
    const std::filesystem::path a = p.empty() ? std::filesystem::path() : std::filesystem::absolute(p, ec);
    return ec ? p : a.wstring();
}

// The stand-in for the model: bicubic resampling to the output size (no model, no GPU).
class BicubicStandIn : public FrameProcessor {
public:
    Status Begin(const SourceInfo&, const OutputPlan& plan, std::string& identity) override {
        w_ = plan.width;
        h_ = plan.height;
        identity = "bicubic stand-in (swscale bicubic), " + std::to_string(w_) + "x" + std::to_string(h_);
        return Status::Success();
    }
    Status Process(const Frame& in, Frame& out, const std::atomic<bool>&) override { return ResampleBicubic(in, w_, h_, out); }

private:
    int32_t w_ = 0, h_ = 0;
};

std::atomic<Job*> g_job{nullptr};

BOOL WINAPI on_ctrl(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT || type == CTRL_CLOSE_EVENT) {
        if (Job* j = g_job.load()) {
            j->RequestStop();
            return TRUE;
        }
    }
    return FALSE;
}

struct VideoArgs {
    std::string in, out;
    std::string mode, codec = "h264", encoder = "auto", quality = "high", encoder_name, list_folder;
    std::string transformer, vae, int8 = "fused", vae_precision = "fp16", tile_pipeline = "on";
    int bits = 0, creativity = 4, gpu = 0;
    bool resume = false, overwrite = false, no_audio = false, bicubic = false, rewrite = false, quiet = false;
    bool no_h265_switch = false; // refuse H.264 that the encoder cannot hold instead of switching to H.265 (for tests)
    long long stop_after = -1;
};

// A number option taken whole and in range (as int_opt in main.cpp); false when it is not.
template <class T>
bool whole_number(const std::string& s, T lo, T hi, T& out) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc() && r.ptr == s.data() + s.size() && out >= lo && out <= hi;
}

int usage_error(const std::string& m) {
    std::fprintf(stderr, "error: %s\n", m.c_str());
    std::fprintf(stderr,
                 "usage: srupscale-cli video <in> <out.mp4|.mkv> --mode hd|fullhd|2x|4x [--codec h264|h265] [--bits 8|10]\n"
                 "                    [--encoder auto|nvidia|windows] [--quality compact|standard|high|maximum] [--resume]\n"
                 "                    [--overwrite] [--no-audio] [--bicubic] [--rewrite] [--list-folder <dir>] [--quiet]\n"
                 "                    [--no-h265-switch]\n"
                 "                    [--stop-after <frames>] [--encoder-name <FFmpeg encoder>]\n"
                 "                    --transformer <file> --vae <file> [--creativity 0..8] [--gpu N] [--int8 fused|dequant]\n"
                 "                    [--vae-precision fp16|bf16] [--tile-pipeline on|off]\n"
                 "                    (or --bicubic: a bicubic stand-in for the model, no GPU)\n");
    return 2;
}

void print_progress(const JobProgress& p, bool final_line) {
    std::printf("\r%lld / %lld frames, %.1f / %.1f s, %.1f frames/s, %.1f MB written%s", static_cast<long long>(p.framesDone),
                static_cast<long long>(p.framesTotal), p.secondsDone, p.secondsTotal, p.framesPerSecond,
                static_cast<double>(p.committedBytes) / 1e6, final_line ? "\n" : "   ");
    std::fflush(stdout);
}

}  // namespace

int cmd_video(const std::vector<std::string>& args) {
    VideoArgs a;
    std::vector<std::string> pos;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& k = args[i];
        auto value = [&](std::string& dst) {
            if (i + 1 >= args.size()) return false;
            dst = args[++i];
            return true;
        };
        std::string v;
        if (k == "--mode") { if (!value(a.mode)) return usage_error("--mode needs a value"); }
        else if (k == "--codec") { if (!value(a.codec)) return usage_error("--codec needs a value"); }
        else if (k == "--encoder") { if (!value(a.encoder)) return usage_error("--encoder needs a value"); }
        else if (k == "--quality") { if (!value(a.quality)) return usage_error("--quality needs a value"); }
        else if (k == "--encoder-name") { if (!value(a.encoder_name)) return usage_error("--encoder-name needs a value"); }
        else if (k == "--list-folder") { if (!value(a.list_folder)) return usage_error("--list-folder needs a value"); }
        else if (k == "--transformer") { if (!value(a.transformer)) return usage_error("--transformer needs a value"); }
        else if (k == "--vae") { if (!value(a.vae)) return usage_error("--vae needs a value"); }
        else if (k == "--int8") { if (!value(a.int8)) return usage_error("--int8 needs a value"); }
        else if (k == "--vae-precision") { if (!value(a.vae_precision)) return usage_error("--vae-precision needs a value"); }
        else if (k == "--tile-pipeline") { if (!value(a.tile_pipeline)) return usage_error("--tile-pipeline needs a value"); }
        else if (k == "--creativity") { if (!value(v)) return usage_error("--creativity needs a value"); if (!whole_number(v, 0, 8, a.creativity)) return usage_error("--creativity is 0 to 8"); }
        else if (k == "--gpu") { if (!value(v)) return usage_error("--gpu needs a value"); if (!whole_number(v, 0, INT_MAX, a.gpu)) return usage_error("--gpu is the number of one device"); }
        else if (k == "--bits") { if (!value(v)) return usage_error("--bits needs a value"); if (!whole_number(v, 8, 10, a.bits)) return usage_error("--bits is 8 or 10"); }
        else if (k == "--stop-after") { if (!value(v)) return usage_error("--stop-after needs a value"); if (!whole_number(v, 0LL, LLONG_MAX, a.stop_after)) return usage_error("--stop-after is a number of frames"); }
        else if (k == "--resume") a.resume = true;
        else if (k == "--overwrite") a.overwrite = true;
        else if (k == "--no-audio") a.no_audio = true;
        else if (k == "--no-h265-switch") a.no_h265_switch = true;
        else if (k == "--bicubic") a.bicubic = true;
        else if (k == "--rewrite") a.rewrite = true;
        else if (k == "--quiet") a.quiet = true;
        else if (k == "--small-faces") return usage_error("--small-faces is for photos, not for videos");
        else if (k.rfind("--", 0) == 0) return usage_error("unknown option " + k + " for video");
        else pos.push_back(k);
    }
    if (pos.size() != 2) return usage_error("video needs <in> and <out>");
    a.in = pos[0];
    a.out = pos[1];

    JobSpec spec;
    spec.source = absolute(wide(a.in));
    spec.output = absolute(wide(a.out));
    if (!a.bicubic) spec.note = kAiNote;
    if (a.mode.empty()) return usage_error("--mode is needed: hd, fullhd, 2x or 4x");
    if (!ParseMode(a.mode, spec.mode)) return usage_error("--mode is hd, fullhd, 2x or 4x");
    if (a.codec == "h264") spec.encode.codec = Codec::H264;
    else if (a.codec == "h265") spec.encode.codec = Codec::H265;
    else return usage_error("--codec is h264 or h265");
    spec.encode.bitDepth = a.bits ? a.bits : (spec.encode.codec == Codec::H265 ? 10 : 8);
    if (spec.encode.bitDepth != 8 && spec.encode.bitDepth != 10) return usage_error("--bits is 8 or 10");
    if (spec.encode.bitDepth == 10 && spec.encode.codec == Codec::H264) return usage_error("10 bits needs --codec h265");
    if (a.encoder == "auto") spec.encode.encoder = Encoder::Auto;
    else if (a.encoder == "nvidia") spec.encode.encoder = Encoder::Nvidia;
    else if (a.encoder == "windows") spec.encode.encoder = Encoder::Windows;
    else return usage_error("--encoder is auto, nvidia or windows");
    if (a.quality == "compact") spec.encode.quality = Quality::Compact;
    else if (a.quality == "standard") spec.encode.quality = Quality::Standard;
    else if (a.quality == "high") spec.encode.quality = Quality::High;
    else if (a.quality == "maximum") spec.encode.quality = Quality::Maximum;
    else return usage_error("--quality is compact, standard, high or maximum");
    // The output's extension chooses the container; MKV is also chosen when the source needs it (then the name must say so).
    std::wstring ext = spec.output.size() >= 4 ? spec.output.substr(spec.output.size() - 4) : L"";
    for (auto& c : ext) c = wchar_t(towlower(c));
    if (ext == L".mkv") spec.encode.container = Container::Mkv;
    else if (ext == L".mp4") spec.encode.container = Container::Mp4;
    else return usage_error("the output must end in .mp4 or .mkv (it sets the container)");
    spec.copyAudio = !a.no_audio;
    spec.sizePolicy.h265WhenH264TooLarge = !a.no_h265_switch;
    spec.overwrite = a.overwrite;
    spec.unfinishedListFolder = absolute(wide(a.list_folder));
    spec.encoderNameOverride = a.encoder_name;

    Status s = LoadFFmpeg();
    if (!s) {
        std::fprintf(stderr, "error: %s\n", s.message.c_str());
        return 1;
    }

    if (!a.bicubic && (a.transformer.empty() || a.vae.empty()))
        return usage_error("--transformer and --vae are needed (or --bicubic for the stand-in)");
    if (a.int8 != "fused" && a.int8 != "dequant") return usage_error("--int8 is fused or dequant");
    if (a.vae_precision != "fp16" && a.vae_precision != "bf16") return usage_error("--vae-precision is fp16 or bf16");
    if (a.tile_pipeline != "on" && a.tile_pipeline != "off") return usage_error("--tile-pipeline is on or off");
    std::wstring jobFile = JobFileFor(spec.output);
    bool exists = GetFileAttributesW(jobFile.c_str()) != INVALID_FILE_ATTRIBUTES;
    if (exists && !a.resume) {
        std::fprintf(stderr, "error: an unfinished job for %s exists (%s); add --resume to continue it, or delete that file to start again\n",
                     a.out.c_str(), narrow(jobFile).c_str());
        return 1;
    }
    if (!exists && a.resume && !a.overwrite && GetFileAttributesW(spec.output.c_str()) != INVALID_FILE_ATTRIBUTES) {
        if (!a.quiet) std::printf("%s is finished already (there is no unfinished job for it)\n", a.out.c_str());
        std::error_code ec;
        if (!a.rewrite || spec.encode.container != Container::Mp4 || std::filesystem::equivalent(spec.output, spec.source, ec)) return 0;
        s = RewriteAsStandardMp4(spec.output);
        if (!s) {
            std::fprintf(stderr, "error: %s\n", s.message.c_str());
            return 1;
        }
        if (!a.quiet) std::printf("rewritten as a standard MP4\n");
        return 0;
    }
    if (!exists) {  // Job::Create checks both too; here it is before the models load, which takes seconds
        const bool source = GetFileAttributesW(spec.source.c_str()) != INVALID_FILE_ATTRIBUTES;
        if (!source || (!a.overwrite && GetFileAttributesW(spec.output.c_str()) != INVALID_FILE_ATTRIBUTES)) {
            std::fprintf(stderr, source ? "error: %s exists already; --overwrite replaces it\n" : "error: %s does not exist\n",
                         source ? a.out.c_str() : a.in.c_str());
            return 1;
        }
    }
    // A job continues with its own source and mode, whatever is typed: another input is refused, not left out unsaid.
    std::string started;  // what the job was started with: it goes on with the same tiles
    if (JobDescription was; exists && InspectJob(jobFile, was)) {
        started = was.processorIdentity;
        std::error_code ec;
        if (GetFileAttributesW(was.spec.source.c_str()) != INVALID_FILE_ATTRIBUTES &&
            !std::filesystem::equivalent(was.spec.source, spec.source, ec)) {
            std::fprintf(stderr, "error: the unfinished job for %s was started on %s, not on %s\n", a.out.c_str(),
                         narrow(was.spec.source).c_str(), a.in.c_str());
            return 1;
        }
    }

    // The frame function: the model through the engine (F0), or the bicubic stand-in. The models load before the job
    // is created or resumed, so that a load that fails leaves no files behind.
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);  // the PC stays awake until the command ends
    BicubicStandIn standIn;
    std::unique_ptr<F0Processor> f0;
    std::unique_ptr<srup_engine, srup_status (*)(srup_engine*)> engine(nullptr, srup_engine_destroy);
    FrameProcessor* processor = &standIn;
    if (!a.bicubic) {
        VideoModelOptions mo;
        mo.transformer = wide(a.transformer);
        mo.vae = wide(a.vae);
        mo.device = a.gpu;
        mo.int8 = a.int8 == "dequant" ? SRUP_INT8_DEQUANT : SRUP_INT8_FUSED;
        mo.vae_precision = a.vae_precision == "bf16" ? SRUP_VAE_BF16 : SRUP_VAE_FP16;
        F0Settings fs;
        fs.creativity = a.creativity;
        if (!started.empty()) TilesOfIdentity(started, fs);
        fs.tilePipeline = a.tile_pipeline == "on";
        fs.engineNote = "INT8 path " + a.int8 + ", attention default";
        std::string loaded;
        srup_engine* e = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        s = LoadVideoModels(mo, &e, fs.timesteps, loaded);
        if (!s) {
            std::fprintf(stderr, "error: %s\n", s.message.c_str());
            return 1;
        }
        engine.reset(e);
        if (!a.quiet)
            std::printf("models loaded in %.1f s: %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        loaded.c_str());
        f0 = std::make_unique<F0Processor>(e, fs);
        processor = f0.get();
    }
    std::unique_ptr<Job> job; // after the frame function and the engine: destroyed before them
    s = exists ? Job::Resume(jobFile, *processor, job) : Job::Create(spec, *processor, job);
    if (!s) {
        std::fprintf(stderr, "error: %s\n", s.message.c_str());
        if (s.code == Code::FrameSizeUnsupported)
            std::fprintf(stderr, "(on the command line: --mode, --codec and --encoder)\n");
        return 1;
    }
    const JobDescription& d = job->Description();
    if (!a.quiet) {
        std::printf("%s\n", FFmpegDescription().c_str());
        std::printf("%s %s: %dx%d -> %dx%d (%s), encoder %s\nframes: %s\n", exists ? "resuming" : "starting", a.out.c_str(),
                    d.source.width, d.source.height, d.plan.width, d.plan.height, ModeName(d.spec.mode), d.encoderName.c_str(),
                    d.processorIdentity.c_str());
        if (exists) std::printf("the output holds %.2f s (%lld frames)\n", d.secondsDone, static_cast<long long>(d.framesDone));
        if (!d.encodingNote.empty()) std::printf("note: %s\n", d.encodingNote.c_str());
    }

    g_job = job.get();
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    auto last = std::chrono::steady_clock::now();
    long long made = 0;
    s = job->Run([&](const Frame&, const Frame&, const JobProgress& p) {
        ++made;
        if (a.stop_after >= 0 && made >= a.stop_after) job->RequestStop();
        auto now = std::chrono::steady_clock::now();
        if (!a.quiet && now - last > std::chrono::seconds(1)) {
            last = now;
            print_progress(p, false);
        }
    });
    SetConsoleCtrlHandler(on_ctrl, FALSE);
    g_job = nullptr;
    JobProgress p = job->Progress();
    if (!a.quiet) print_progress(p, true);
    if (!a.quiet && p.times.frames > 0) {
        const double n = static_cast<double>(p.times.frames);
        std::printf("seconds per frame over %lld frames: read %.3f, frame function %.3f, write %.3f", static_cast<long long>(p.times.frames),
                    p.times.read / n, p.times.process / n, p.times.write / n);
        if (f0 && f0->Times().frames > 0) {
            const F0Times t = f0->Times();
            const double m = static_cast<double>(t.frames);
            std::printf(" (frame function: resample %.3f, model %.3f, blend %.3f)", t.resample / m, t.model / m, t.blend / m);
        }
        std::printf("\n");
    }
    if (s.code == Code::Stopped) {
        std::printf("stopped; to continue the job, give the same command again with --resume\n");
        return 3;
    }
    if (!s) {
        std::fprintf(stderr, "error: %s\n", s.message.c_str());
        return 1;
    }
    if (!a.quiet)
        std::printf("done: %s (encoder %s; %llu writes, %llu flushes, %llu pieces this run)\n", narrow(p.outputPath).c_str(),
                    p.encoderName.c_str(), static_cast<unsigned long long>(p.io.writes), static_cast<unsigned long long>(p.io.flushes),
                    static_cast<unsigned long long>(p.io.pieces));
    if (p.interrupted && d.spec.encode.container == Container::Mp4) {
        if (a.rewrite) {
            s = RewriteAsStandardMp4(p.outputPath);
            if (!s) {
                std::fprintf(stderr, "error: %s\n", s.message.c_str());
                return 1;
            }
            if (!a.quiet) std::printf("rewritten as a standard MP4\n");
        } else if (!a.quiet) {
            std::printf("note: the run was interrupted, so the MP4 is fragmented (it plays everywhere common); the same command with "
                        "--resume --rewrite%s makes it a standard MP4\n",
                        a.overwrite ? ", and without --overwrite," : "");
        }
    }
    return 0;
}
