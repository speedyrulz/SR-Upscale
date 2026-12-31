// srupscale-cli: command-line front end of the SR Upscale engine.
#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <windows.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <functional>
#include <future>
#include <map>
#include <set>

#include <objbase.h>
#include <shlwapi.h>
#include <wincodec.h>

#include "adapter.h"
#include "adapter_fields.h"
#include "adapter_pass.h"
#include "colorize_apply.h"
#include "common.h"
#include "job.h"
#include "srup.h"
#include "upscale_kernels.h"
#include "device.h"
#include "dit.h"
#include "dit_kernels.h"
#include "hash.h"
#include "image_io.h"
#include "json.h"
#include "linear_backend.h"
#include "upscaler.h"
#include "w8a8.h"
#include "model_info.h"
#include "safetensors.h"
#include "vae.h"
#include "wavelet.h"
#include "flash_kernels.h"
#include "old_color.h"
#if SRUP_OLD_COLOR
#include "adapter_colorize.h"
#include "colorize.h"
#endif

#include "../app/FacesAt.h"
#include "../app/Grey.h"
#include "../app/ResultNames.h"
#include "small_faces.h"
#include "../app/AiUse.h"
#include "../app/Blur.h"
#include "../app/SoftCard.h"
#include "../app/ImageOps.h"
#include "../app/OutputSize.h"
#include "../app/TrueSize.h"
#include "../app/Ultra.h"

namespace fs = std::filesystem;
using namespace srup;

int cmd_video(const std::vector<std::string>& args); // video_cmd.cpp

namespace {

// A mistake in the command line (exit code 2): the message, and the usage text unless show_usage is false.
struct UsageError : std::runtime_error {
    bool show_usage;
    explicit UsageError(const std::string& what, bool usage = true) : std::runtime_error(what), show_usage(usage) {}
};

void print_gpu() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("No CUDA device found.\n");
        return;
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        SRUP_CUDA(cudaGetDeviceProperties(&p, i));
        srup_device_info di{};
        di.size = sizeof di;
        const bool supported = srup_device_get_info(i, &di) == SRUP_OK && di.supported;
        std::printf("GPU %d: %s, compute capability %d.%d, %.1f GiB%s\n", i, p.name, p.major, p.minor,
                    p.totalGlobalMem / 1073741824.0, supported ? "" : ", not supported (compute capability below 8.6)");
    }
}

// --gpu: CUDA indices as `srupscale-cli gpu` lists them, "0", "1", "0,1", or "all" (every supported device).
std::vector<int> parse_gpu_list(const std::string& s) {
    std::vector<int> v;
    if (s == "all") {
        int32_t n = 0;
        if (srup_device_count(&n) != SRUP_OK) throw std::runtime_error(srup_last_error_message());
        for (int32_t i = 0; i < n; ++i) {
            srup_device_info di{};
            di.size = sizeof di;
            if (srup_device_get_info(i, &di) == SRUP_OK && di.supported) v.push_back(i);
        }
        if (v.empty()) throw std::runtime_error("--gpu all: no supported CUDA device (compute capability 8.6 or newer)");
        return v;
    }
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        const std::string item = s.substr(p, q - p);
        if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos || item.size() > 3)
            throw UsageError("--gpu takes CUDA device indices separated by commas (0, 1, 0,1) or all, not \"" + s + "\"");
        const int d = std::stoi(item);
        if (std::find(v.begin(), v.end(), d) != v.end()) throw UsageError("--gpu lists device " + item + " twice");
        v.push_back(d);
        p = q + 1;
    }
    return v;
}

// JSON for reading: a string that fills the screen (the strokes of a touch-up) is given by its length.
std::string without_long_strings(const std::string& json) {
    std::string out;
    for (size_t i = 0; i < json.size();) {
        size_t e = i + 1;
        if (json[i] == '"') {
            while (e < json.size() && json[e] != '"') e += json[e] == '\\' ? 2 : 1;
            e = std::min(e + 1, json.size());
        }
        if (e - i > 1002) out += "\"(" + std::to_string(e - i - 2) + " characters; --full shows them)\"";
        else out.append(json, i, e - i);
        i = e;
    }
    return out;
}

int cmd_info(std::vector<std::string> args) {
    std::string expect;
    bool full = false;
    while (!args.empty() && args[0].rfind("--", 0) == 0) {
        const size_t used = args[0] == "--full" ? 1 : args[0] == "--expect" && args.size() >= 2 ? 2 : 0;
        if (used == 1) full = true;
        else if (used == 2) expect = args[1];
        else break;
        args.erase(args.begin(), args.begin() + static_cast<ptrdiff_t>(used));
    }
    for (const auto& a : args)
        if (a.rfind("--", 0) == 0) throw UsageError("unknown option " + a + " for info");
    if (args.empty()) {
        std::fprintf(stderr, "usage: srupscale-cli info [--expect transformer|vae] [--full] <file.safetensors | result.png|.jpg|.jpeg|.webp> [...]\n");
        return 2;
    }
    int rc = 0;
    for (const auto& a : args) {
        fs::path p(wide_from_utf8(a));
        std::printf("== %s\n", a.c_str());
        std::wstring ext = p.extension().wstring();
        for (auto& ch : ext) ch = static_cast<wchar_t>(towlower(ch));
        if (ext == L".png" || ext == L".jpg" || ext == L".jpeg" || ext == L".webp") {  // the parameter record of a result
            srup_record_state st = SRUP_RECORD_NONE;
            srup_record* r = nullptr;
            const srup_status s = srup_image_read_record(p.c_str(), &st, &r);
            if (s != SRUP_OK) {
                std::printf("error: %s %s\n", srup_status_name(s), srup_last_error_message());
                rc = 1;
                continue;
            }
            static const char* names[] = {"none", "valid", "damaged", "newer version (shown, not applied)"};
            std::printf("record:      %s", names[st]);
            if (st == SRUP_RECORD_DAMAGED) std::printf(" (%s)", srup_last_error_message());
            std::printf("\n");
            if (r) {
                std::printf("version:     %d.%d\nsoftware:    %s\n%s\n", srup_record_version_major(r),
                            srup_record_version_minor(r), srup_record_software(r),
                            full ? srup_record_json(r) : without_long_strings(srup_record_json(r)).c_str());
                srup_record_destroy(r);
            }
            continue;
        }
        try {
            SafeTensors st(p);
            std::printf("file:        %.2f GB, %zu tensors\n", st.file_size() / 1e9, st.tensors().size());
            if (expect == "vae") {
                require_vae(st);
                std::printf("accepted as VAE\n");
            } else if (expect == "transformer") {
                require_transformer(st);
                std::printf("accepted as transformer\n");
            }
            ModelInfo info = identify(st);
            std::printf("%s", describe(info).c_str());
            if (info.kind == FileKind::Unknown) rc = 1;
            if (info.kind == FileKind::Vae && info.vae.latent_channels != 16) rc = 1;
        } catch (const std::exception& e) {
            std::printf("error:       %s\n", e.what());
            rc = 1;
        }
    }
    return rc;
}

// --name value option parsing
struct Opts {
    std::vector<std::string> positional;
    std::map<std::string, std::string> named;
    bool has(const std::string& k) const { return named.count(k) != 0; }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = named.find(k);
        return it == named.end() ? def : it->second;
    }
    std::string need(const std::string& k) const {
        auto it = named.find(k);
        if (it == named.end()) throw UsageError("missing option --" + k);
        return it->second;
    }
};

// `flags` are the options of `cmd` that take no value, `values` the ones that do; any other --name is an error (a typo
// such as --sacle would otherwise be taken for an option and ignored).
Opts parse_opts(const std::string& cmd, const std::vector<std::string>& args, const std::vector<std::string>& flags,
                const std::vector<std::string>& values) {
    Opts o;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a.rfind("--", 0) == 0) {
            std::string k = a.substr(2);
            bool is_flag = std::find(flags.begin(), flags.end(), k) != flags.end();
            if (!is_flag && std::find(values.begin(), values.end(), k) == values.end())
                throw UsageError("unknown option " + a + " for " + cmd);
            if (is_flag) {
                o.named[k] = "1";
            } else {
                if (i + 1 >= args.size()) throw UsageError("option " + a + " needs a value");
                o.named[k] = args[++i];
            }
        } else {
            o.positional.push_back(a);
        }
    }
    return o;
}

// A number option taken whole and in range: "--scale 2.5", "--overlap 0.3abc" or "--seed x" is refused with the
// option's name, where std::stoi and std::stod took what they could read (2, 0.3) or failed with "invalid stoi argument".
long long int_opt(const Opts& o, const char* name, long long def, long long lo, long long hi) {
    if (!o.has(name)) return def;
    const std::string s = o.get(name);
    long long v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size() || v < lo || v > hi)
        throw UsageError("--" + std::string(name) + " takes a whole number from " + std::to_string(lo) + " to " +
                             std::to_string(hi) + ", not \"" + s + "\"",
                         false);
    return v;
}
double real_opt(const Opts& o, const char* name, double def, double lo, double hi) {
    if (!o.has(name)) return def;
    const std::string s = o.get(name);
    double v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size() || !(v >= lo && v <= hi)) {
        char range[64];
        std::snprintf(range, sizeof range, "a number from %g to %g", lo, hi);
        throw UsageError("--" + std::string(name) + " takes " + range + ", not \"" + s + "\"", false);
    }
    return v;
}

// --overlap: the share of a tile shared with its neighbour, more than 0 and less than 1
double overlap_opt(const Opts& o, double usual = 0.10) {
    const double v = real_opt(o, "overlap", usual, 0.0, 1.0);
    if (!(v > 0.0 && v < 1.0)) throw UsageError("--overlap takes a number more than 0 and less than 1", false);
    return v;
}

fs::path upath(const std::string& s) { return fs::path(wide_from_utf8(s)); }

// Reads "file.safetensors" tensor `key` as float32 into a new device buffer.
DeviceBuffer load_f32(const std::string& file, const std::string& key, std::vector<int64_t>* shape = nullptr) {
    SafeTensors st(upath(file));
    if (shape) *shape = st.info(key).shape;
    auto v = st.read_f32(key);
    return upload_vec(v);
}

// Best and median of the timed repetitions (the first one includes kernel set-up), the engine's peak, and the
// VAE's own activation peak: what the runs allocated on top of what was resident before them (weights, I/O).
void print_vae_timing(const char* what, int W, int H, std::vector<double> t, size_t resident) {
    std::vector<double> s(t.begin() + (t.size() > 1 ? 1 : 0), t.end());
    std::sort(s.begin(), s.end());
    const double best = *std::min_element(t.begin(), t.end());
    const double med = s.size() % 2 ? s[s.size() / 2] : 0.5 * (s[s.size() / 2 - 1] + s[s.size() / 2]);
    std::printf("%s %dx%d: %.1f ms (best of %zu), median %.1f ms (repetitions 2..%zu), engine peak %.0f MiB, "
                "activation peak %.0f MiB (resident before %.0f MiB)\n",
                what, W, H, best * 1e3, t.size(), med * 1e3, t.size(), mem_stats().peak / 1048576.0,
                (mem_stats().peak - resident) / 1048576.0, resident / 1048576.0);
}

// --profile: every operation (CUDA events; the median over repetitions 2..N), then totals per category.
void print_vae_profile(const std::vector<std::vector<Vae::ProfileEntry>>& runs) {
    std::vector<Vae::ProfileEntry> p = runs.back();
    const size_t first = runs.size() > 1 ? 1 : 0;
    for (size_t i = 0; i < p.size(); ++i) {
        std::vector<double> v;
        for (size_t r = first; r < runs.size(); ++r) v.push_back(runs[r][i].ms);
        std::sort(v.begin(), v.end());
        p[i].ms = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    }
    std::map<std::string, std::pair<double, double>> cat;
    double total = 0;
    std::printf("profile:\tms\tTFLOP/s\tcategory\toperation\n");
    for (const auto& e : p) {
        std::printf("op\t%.3f\t%s\t%s\t%s\n", e.ms, e.flop > 0 ? std::to_string(e.flop / e.ms / 1e9).c_str() : "",
                    e.cat.c_str(), e.name.c_str());
        cat[e.cat].first += e.ms;
        cat[e.cat].second += e.flop;
        total += e.ms;
    }
    for (const auto& [k, v] : cat)
        std::printf("category\t%.3f\t%s\t%s\t%.1f %%\n", v.first, v.second > 0 ? std::to_string(v.second / v.first / 1e9).c_str() : "",
                    k.c_str(), 100.0 * v.first / total);
    std::printf("total\t%.3f\n", total);
}

// --vae-precision fp16|bf16 (default fp16)
VaePrecision vae_precision_opt(const Opts& o) {
    const std::string p = o.get("vae-precision", "fp16");
    if (p == "fp16") return VaePrecision::Fp16;
    if (p == "bf16") return VaePrecision::Bf16;
    throw UsageError("--vae-precision takes fp16 or bf16", false);
}

// --tile-pipeline on|off (default on): srup_run_options.tile_pipeline
int32_t tile_pipeline_opt(const Opts& o) {
    const std::string p = o.get("tile-pipeline", "on");
    if (p == "on") return 1;
    if (p == "off") return 0;
    throw UsageError("--tile-pipeline takes on or off", false);
}

// --check-finite: the count of values that are not finite in the VAE's tensors of the last pass
void report_finite(Vae& vae, bool on) {
    if (on) std::printf("non-finite values in the VAE's tensors (%s): %llu\n", vae_precision_name(vae.precision()),
                        vae.nonfinite());
}

int cmd_vae_encode(const std::vector<std::string>& args) {
    Opts o = parse_opts("vae-encode", args, {"exact-input", "profile", "check-finite"},
                        {"in", "key", "vae", "dump", "reps", "out", "vae-precision"});
    std::vector<int64_t> shape;
    DeviceBuffer rgb = load_f32(o.need("in"), o.get("key", "bicubic"), &shape);
    const int H = static_cast<int>(shape[shape.size() - 2]), W = static_cast<int>(shape.back());
    Vae vae(upath(o.need("vae")), vae_precision_opt(o));
    vae.set_exact_input(o.has("exact-input"));
    vae.set_profile(o.has("profile"));
    vae.set_check_finite(o.has("check-finite"));
    SafeTensorsWriter dbg;
    if (o.has("dump")) vae.set_debug_dump(&dbg);
    DeviceBuffer mode(static_cast<size_t>(16) * (H / 8) * (W / 8) * 2), lq(static_cast<size_t>(16) * (H / 8) * (W / 8) * 4);
    const int reps = static_cast<int>(int_opt(o, "reps", 1, 1, 100000));
    const size_t resident = mem_stats().current;
    reset_peak();
    std::vector<double> times;
    std::vector<std::vector<Vae::ProfileEntry>> prof;
    for (int r = 0; r < reps; ++r) {
        SRUP_CUDA(cudaDeviceSynchronize());
        Stopwatch sw;
        vae.encode(rgb.as<float>(), H, W, mode.as<bf16>(), lq.as<float>(), nullptr);
        SRUP_CUDA(cudaDeviceSynchronize());
        times.push_back(sw.seconds());
        if (o.has("profile")) prof.push_back(vae.take_profile());
    }
    print_vae_timing("encode", W, H, times, resident);
    if (o.has("profile")) print_vae_profile(prof);
    report_finite(vae, o.has("check-finite"));
    SafeTensorsWriter w;
    auto m = download_bf16(mode.as<bf16>(), mode.bytes() / 2);
    w.add("latent_mode", DType::BF16, {1, 16, H / 8, W / 8}, m.data(), m.size() * 2);
    w.add_f32("lq", {1, 16, H / 8, W / 8}, download_f32(lq.as<float>(), lq.bytes() / 4));
    w.write(upath(o.need("out")));
    if (o.has("dump")) dbg.write(upath(o.get("dump")));
    return 0;
}

int cmd_vae_decode(const std::vector<std::string>& args) {
    Opts o = parse_opts("vae-decode", args, {"profile", "check-finite"}, {"in", "key", "vae", "reps", "out", "vae-precision"});
    std::vector<int64_t> shape;
    DeviceBuffer z = load_f32(o.need("in"), o.get("key", "corrected"), &shape);
    const int h = static_cast<int>(shape[shape.size() - 2]), w = static_cast<int>(shape.back());
    Vae vae(upath(o.need("vae")), vae_precision_opt(o));
    vae.set_profile(o.has("profile"));
    vae.set_check_finite(o.has("check-finite"));
    DeviceBuffer rgb(static_cast<size_t>(3) * 64 * h * w * 4);
    const int reps = static_cast<int>(int_opt(o, "reps", 1, 1, 100000));
    const size_t resident = mem_stats().current;
    reset_peak();
    std::vector<double> times;
    std::vector<std::vector<Vae::ProfileEntry>> prof;
    for (int r = 0; r < reps; ++r) {
        SRUP_CUDA(cudaDeviceSynchronize());
        Stopwatch sw;
        vae.decode(z.as<float>(), h, w, rgb.as<float>(), nullptr);
        SRUP_CUDA(cudaDeviceSynchronize());
        times.push_back(sw.seconds());
        if (o.has("profile")) prof.push_back(vae.take_profile());
    }
    print_vae_timing("decode", 8 * w, 8 * h, times, resident);
    if (o.has("profile")) print_vae_profile(prof);
    report_finite(vae, o.has("check-finite"));
    SafeTensorsWriter wr;
    wr.add_f32("decoded", {1, 3, 8 * h, 8 * w}, download_f32(rgb.as<float>(), rgb.bytes() / 4));
    wr.write(upath(o.need("out")));
    return 0;
}

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) v.push_back(std::stoi(s.substr(p, q - p)));
        p = q + 1;
    }
    return v;
}

// INT8 ConvRot files: fused (W8A8, INT8 weights resident) unless --int8 dequant or a build without the kernels
Int8Path int8_path(const Opts& o) {
    return parse_int8_path(o.get("int8", have_w8a8() ? "fused" : "dequant"));
}

// --gemm: the CUTLASS kernels of the transformer's per-tile BF16 linears (test switch; data-parallel unless given)
void apply_gemm_option(const Opts& o) {
    const std::string g = o.get("gemm", "cutlass");
    set_linear_backend(parse_linear_backend(g));
    if (g != "cutlass") std::printf("gemm: %s for the transformer's linear layers\n", g.c_str());
}

// --attention default: FlashAttention-2 when built (owner's decision, 2026-12-16), else the reference's kernel
const char* default_attention() {
#ifdef SRUP_HAVE_FLASH2
    return "flash2";
#else
    return "mea";
#endif
}

const char* precision_label(const Transformer& tr) {
    if (tr.info().precision != Precision::Int8ConvRot) return "BF16";
    return tr.w8a8() ? "INT8 ConvRot, W8A8 (INT8 weights resident)" : "INT8 ConvRot, dequantized to BF16 at load";
}

// Puts an adapter file beside the transformer's weights; refuses rather than let the driver place it in system memory.
AdapterInfo load_adapter(Transformer& tr, const std::string& path) {
    Stopwatch sw;
    const SafeTensors st(upath(path));
    const AdapterInfo info = read_adapter_info(st);
    require_dedicated(st.file_size() + (size_t(110) << 20), size_t(256) << 20);  // its weights and a pass's extra scratch
    SpillGuard guard;
    if (info.recipe.whole_photo()) tr.set_adapter(st, info);
    else tr.set_tile_adapter(st, info);
    if (info.form == AdapterForm::Signal)
        std::printf("adapter: %s (%s), recipe %s version %d, a signal, load %.2f s\n", info.name.c_str(), info.id.c_str(),
                    info.recipe.name.c_str(), info.recipe.version, sw.seconds());
    else
        std::printf("adapter: %s (%s), recipe %s version %d, %zu layers, weights %.0f MiB, load %.1f s\n", info.name.c_str(),
                    info.id.c_str(), info.recipe.name.c_str(), info.recipe.version, info.alphas.size(),
                    tr.adapter_bytes() / 1048576.0, sw.seconds());
    return info;
}

// predict on a dumped tile: lq -> prediction, corrected latent, optionally the decoded tile
int cmd_predict(const std::vector<std::string>& args) {
    Opts o = parse_opts("predict", args, {"graph", "no-graphs"},
                        {"in", "key", "t", "gemm", "transformer", "int8", "attention", "dump", "dump-blocks", "reps", "vae",
                         "adapter",
                         "vae-precision",
                         "out"});
    const std::string in = o.need("in");
    std::vector<int64_t> shape;
    DeviceBuffer lq = load_f32(in, o.get("key", "lq"), &shape);
    SRUP_REQUIRE(shape.size() == 4 && shape[0] == 1 && shape[1] == 16 && shape[2] <= Transformer::kMaxLatent &&
                     shape[3] <= Transformer::kMaxLatent && Transformer::fits(static_cast<int>(shape[2]), static_cast<int>(shape[3])),
                 "predict: input latent must be [1, 16, h, w], h and w even and at most " +
                     std::to_string(Transformer::kMaxLatent) + ", " + std::to_string(4 * Transformer::kMaxTokens) + " values each");
    const int lh = static_cast<int>(shape[2]), lw = static_cast<int>(shape[3]);
    float t = 0.f;
    if (o.has("t")) {
        t = static_cast<float>(real_opt(o, "t", 0.0, 0.0, 1e9));
    } else {
        SafeTensors st(upath(in));
        auto it = st.metadata().find("timestep");
        SRUP_REQUIRE(it != st.metadata().end(), "predict: give --t (input has no timestep metadata)");
        t = std::stof(it->second);
    }
    apply_gemm_option(o);
    Stopwatch load_sw;
    Transformer tr(upath(o.need("transformer")), int8_path(o));
    std::printf("transformer: generation %c, %zu timesteps, %s, weights %.2f GiB, load %.1f s\n", tr.info().generation,
                tr.info().timesteps.size(), precision_label(tr), tr.weight_bytes() / 1073741824.0, load_sw.seconds());
    tr.set_attention(parse_attention(o.get("attention", default_attention())));
    // --no-graphs: every pass launched kernel by kernel; the --graph trial compares against exactly that
    tr.set_graphs(!o.has("no-graphs") && !o.has("graph"));
    AdapterUse adapted = AdapterUse::None;
    if (o.has("adapter"))
        adapted = load_adapter(tr, o.get("adapter")).recipe.whole_photo() ? AdapterUse::Photo : AdapterUse::Tiles;
    SafeTensorsWriter dbg;
    if (o.has("dump")) tr.set_debug_dump(&dbg, parse_int_list(o.get("dump-blocks", "0,1,24,49")));
    const size_t n = static_cast<size_t>(16) * lh * lw;
    DeviceBuffer pred(n * 4), corr(n * 4);
    const int reps = static_cast<int>(int_opt(o, "reps", 1, 1, 100000));
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        if (r == 1) tr.set_debug_dump(nullptr, {});
        SRUP_CUDA(cudaDeviceSynchronize());
        Stopwatch sw;
        tr.predict(lq.as<float>(), lh, lw, t, pred.as<float>(), nullptr, adapted);
        SRUP_CUDA(cudaDeviceSynchronize());
        best = std::min(best, sw.seconds());
    }
    dit_correct(lq.as<float>(), pred.as<float>(), t, corr.as<float>(), n, nullptr);
    std::printf("predict t=%g: %.1f ms (best of %d), engine peak %.2f GiB, device in use %.2f GiB\n", t, best * 1e3,
                reps, mem_stats().peak / 1073741824.0, device_used_bytes() / 1073741824.0);
    if (o.has("graph")) {
        // CUDA Graph trial: capture one transformer pass (all buffers already allocated by the passes above) and
        // replay it; timed against the same pass launched normally on the same stream, output compared bit for bit
        SRUP_REQUIRE(!o.has("dump"), "predict: --graph and --dump exclude each other");
        cudaStream_t cs = nullptr;
        SRUP_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
        DeviceBuffer gp(n * 4);
        double eager = 1e9, replay = 1e9;
        for (int r = 0; r < std::max(reps, 3); ++r) {
            SRUP_CUDA(cudaDeviceSynchronize());
            Stopwatch sw;
            tr.predict(lq.as<float>(), lh, lw, t, gp.as<float>(), cs, adapted);
            SRUP_CUDA(cudaStreamSynchronize(cs));
            eager = std::min(eager, sw.seconds());
        }
        Stopwatch cap_sw;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        SRUP_CUDA(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        tr.predict(lq.as<float>(), lh, lw, t, gp.as<float>(), cs, adapted);
        SRUP_CUDA(cudaStreamEndCapture(cs, &graph));
        SRUP_CUDA(cudaGraphInstantiate(&exec, graph, 0));
        const double cap_ms = cap_sw.seconds() * 1e3;
        size_t nodes = 0;
        SRUP_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
        SRUP_CUDA(cudaMemsetAsync(gp.get(), 0xFF, gp.bytes(), cs));
        for (int r = 0; r < std::max(reps, 3); ++r) {
            SRUP_CUDA(cudaDeviceSynchronize());
            Stopwatch sw;
            SRUP_CUDA(cudaGraphLaunch(exec, cs));
            SRUP_CUDA(cudaStreamSynchronize(cs));
            replay = std::min(replay, sw.seconds());
        }
        const std::vector<float> a = download_f32(pred.as<float>(), n), b = download_f32(gp.as<float>(), n);
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
        std::printf("graph: %zu nodes, capture + instantiate %.1f ms; replay %.1f ms vs %.1f ms launched normally on the "
                    "same stream (best of %d); output %s\n",
                    nodes, cap_ms, replay * 1e3, eager * 1e3, std::max(reps, 3),
                    diff == 0 ? "bit-identical" : (std::to_string(diff) + " values differ").c_str());
        SRUP_CUDA(cudaGraphExecDestroy(exec));
        SRUP_CUDA(cudaGraphDestroy(graph));
        SRUP_CUDA(cudaStreamDestroy(cs));
    }
    SafeTensorsWriter w;
    const std::vector<int64_t> lshape = {1, 16, lh, lw};
    w.add_f32("prediction", lshape, download_f32(pred.as<float>(), n));
    w.add_f32("corrected", lshape, download_f32(corr.as<float>(), n));
    if (o.has("vae")) {
        tr.release_scratch();
        Vae vae(upath(o.get("vae")), vae_precision_opt(o));
        const int H = 8 * lh, W = 8 * lw;
        DeviceBuffer rgb(static_cast<size_t>(3) * H * W * 4);
        vae.decode(corr.as<float>(), lh, lw, rgb.as<float>(), nullptr);
        SRUP_CUDA(cudaDeviceSynchronize());
        w.add_f32("decoded", {1, 3, H, W}, download_f32(rgb.as<float>(), static_cast<size_t>(3) * H * W));
    }
    w.write(upath(o.need("out")));
    if (o.has("dump")) dbg.write(upath(o.get("dump")));
    return 0;
}

// The options of `upscale` (the identity switch included; it reads fewer of them and ignores the rest).
const std::vector<std::string> kUpscaleFlags = {"identity", "exact-input", "no-record", "metadata", "colorize-after-run",
                                                "colorize-keep-loaded", "recursive", "overwrite", "small-faces", "red-eye", "true-size", "ultra"};
const std::vector<std::string> kUpscaleValues = {"scale",       "creativity", "t",    "overlap",    "attention", "seed",
                                                 "transformer", "vae",        "int8", "gemm",       "out-tensor", "gpu",
                                                 "quality",     "colorize",   "colorize-strength", "colorize-tone", "colorize-local",
                                                 "colorize-local-batch", "tiling", "out-dir", "suffix", "type",
                                                 "vae-precision", "tile-pipeline", "colorize-vae", "tone", "tone-highlights", "tone-shadows",
                                                 "grey", "restore", "restore-weight", "keep-tint", "adapter-vae", "contrast", "film-grain", "upscale-adapter",
                                                 "small-faces-test", "output-size", "output-by", "true-size-keep", "true-size-blur", "true-size-t", "true-size-second", "sharpen-test", "twice", "twice-save"};

// The options and commands of the earlier colour methods (old_color.h), which a build without them refuses. The options stay
// in the lists above, so that the answer is not "unknown option".
constexpr const char* kNoOldColor = " belongs to the earlier color methods, which this version does not have";
void refuse_old_options(const Opts& o) {
    if (kOldColor) return;
    for (const char* k : {"restore", "restore-weight", "keep-tint", "colorize-tone", "colorize-local", "colorize-local-batch", "colorize-after-run",
                          "colorize-keep-loaded"})
        if (o.has(k)) throw UsageError(std::string("--") + k + kNoOldColor, false);
}

// The output file type, from the output path's extension.
struct OutputType {
    srup_file_type type = SRUP_FILE_TYPE_PNG;
    int quality = SRUP_JPEG_QUALITY_DEFAULT;  // JPEG
};
OutputType output_type(const std::string& path, const Opts& o) {
    std::wstring ext = fs::path(wide_from_utf8(path)).extension().wstring();
    for (auto& ch : ext) ch = static_cast<wchar_t>(towlower(ch));
    OutputType t;
    if (ext == L".png") t.type = SRUP_FILE_TYPE_PNG;
    else if (ext == L".jpg" || ext == L".jpeg") t.type = SRUP_FILE_TYPE_JPEG;
    else if (ext == L".webp") t.type = SRUP_FILE_TYPE_WEBP;
    else throw UsageError("the output must end in .png, .jpg, .jpeg or .webp (it sets the file type)");
    if (o.has("quality")) {
        if (t.type != SRUP_FILE_TYPE_JPEG) throw UsageError("--quality applies to JPEG output (.jpg, .jpeg) only");
        const std::string q = o.get("quality");
        int v = 0;
        const auto r = std::from_chars(q.data(), q.data() + q.size(), v);
        if (r.ec != std::errc() || r.ptr != q.data() + q.size() || v < 1 || v > 100)
            throw UsageError("--quality takes a whole number from 1 to 100", false);
        t.quality = v;
    }
    return t;
}

// color and colorize write a PNG: another extension would name a file that is not what it says.
void require_png_output(const std::string& path) {
    std::wstring ext = fs::path(wide_from_utf8(path)).extension().wstring();
    for (auto& ch : ext) ch = static_cast<wchar_t>(towlower(ch));
    if (ext != L".png") throw UsageError("the output must end in .png (this command writes PNG)", false);
}

// True when both paths name the same file: the same file on disk when both exist, else the same normalised path
// (compared without regard to case, as Windows does).
bool same_file(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::exists(a, ec) && fs::exists(b, ec)) {
        const bool eq = fs::equivalent(a, b, ec);
        if (!ec) return eq;
    }
    ec.clear();
    fs::path ca = fs::weakly_canonical(a, ec);
    fs::path cb = ec ? fs::path() : fs::weakly_canonical(b, ec);
    if (ec) return false;
    ca.make_preferred();
    cb.make_preferred();
    return _wcsicmp(ca.c_str(), cb.c_str()) == 0;
}

// The result is written over an existing file, so an output path that names the input picture would destroy it.
void refuse_to_overwrite_input(const std::string& in, const std::string& out) {
    if (same_file(upath(in), upath(out)))
        throw UsageError("the output would overwrite the input picture; choose another output path", false);
}

// upscale --identity: the test switch of phase 4a (a tile's output is its bicubic input), on the engine's own
// GPU pipeline; not part of the C interface
int cmd_upscale_identity(const std::vector<std::string>& args) {
    Opts o = parse_opts("upscale", args, kUpscaleFlags, kUpscaleValues);
    SRUP_REQUIRE(o.positional.size() == 2, "upscale: give <input image> <output.png>");
    refuse_to_overwrite_input(o.positional[0], o.positional[1]);
    if (o.has("gpu")) {  // this test path runs the internal pipeline on one device
        const std::vector<int> gpus = parse_gpu_list(o.get("gpu"));
        if (gpus.size() != 1)
            throw UsageError("--identity runs on one GPU only (the internal test pipeline); give --gpu with one index",
                             false);
        SRUP_CUDA(cudaSetDevice(gpus[0]));
    }
    UpscaleOptions uo;
    uo.scale = static_cast<int>(int_opt(o, "scale", 4, 1, 4));
    uo.creativity = static_cast<int>(int_opt(o, "creativity", 4, 0, 8));
    if (o.has("t")) uo.t = static_cast<float>(real_opt(o, "t", 0.0, 0.0, 1e9));
    uo.overlap = overlap_opt(o);
    uo.identity = o.has("identity");
    Stopwatch sw_all;
    Stopwatch sw;
    RgbImage in = load_image_srgb(upath(o.positional[0]));
    for (const std::string& note : in.notes) std::fprintf(stderr, "note: %s\n", note.c_str());
    const double t_load_img = sw.seconds();
    apply_gemm_option(o);
    sw = Stopwatch();
    Upscaler up(uo.identity ? fs::path() : upath(o.need("transformer")), uo.identity ? fs::path() : upath(o.need("vae")),
                int8_path(o));
    if (up.vae()) up.vae()->set_exact_input(o.has("exact-input"));
    if (up.transformer()) {
        up.transformer()->set_attention(parse_attention(o.get("attention", default_attention())));
        std::printf("transformer: %s, weights %.2f GiB\n", precision_label(*up.transformer()),
                    up.transformer()->weight_bytes() / 1073741824.0);
    }
    const double t_load_models = sw.seconds();
    StageTimes st;
    std::vector<float> out = up.run(to_planar_f32(in), in.height, in.width, uo, &st);
    const int H = in.height * uo.scale, W = in.width * uo.scale;
    sw = Stopwatch();
    RgbImage res;
    res.width = W;
    res.height = H;
    res.rgb.resize(static_cast<size_t>(3) * H * W);
    const size_t n = static_cast<size_t>(H) * W;
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) {
            // reference: tensor.mul(255).clamp(0, 255).to(uint8) (truncation)
            const float v = std::min(std::max(out[c * n + i] * 255.0f, 0.0f), 255.0f);
            res.rgb[i * 3 + c] = static_cast<uint8_t>(v);
        }
    save_png(upath(o.positional[1]), res);
    if (o.has("out-tensor")) {
        SafeTensorsWriter w;
        w.add_f32("image", {1, 3, H, W}, out);
        w.write(upath(o.get("out-tensor")));
    }
    const double t_save = sw.seconds();
    std::printf("%dx%d -> %dx%d, x%d, %s, %d tiles\n", in.width, in.height, W, H, uo.scale,
                uo.identity ? "identity (no model)" : ("t=" + std::to_string(up.resolve_timestep(uo))).c_str(), st.tiles);
    std::printf("time: read %.2f s, load models %.2f s, tiles %.2f s (bicubic %.2f, encode %.2f, predict %.2f, decode %.2f, "
                "blend %.2f), write %.2f s, total %.2f s\n",
                t_load_img, t_load_models, st.total, st.bicubic, st.encode, st.predict, st.decode, st.blend, t_save,
                sw_all.seconds());
    if (st.tiles > 0 && !uo.identity)
        std::printf("per tile: %.3f s (encode %.0f ms, predict %.0f ms, decode %.0f ms)\n", st.total / st.tiles,
                    1e3 * st.encode / st.tiles, 1e3 * st.predict / st.tiles, 1e3 * st.decode / st.tiles);
    const double gib = 1073741824.0;
    const size_t act = st.mem_peak - std::min(st.mem_peak, st.mem_resident + st.mem_blend + st.mem_tile_io);
    std::printf("VRAM: engine peak %.2f GiB = weights %.2f + activation slots and scratch %.2f + blend buffers %.2f + "
                "tile I/O %.2f; device in use %.2f GiB (all processes, CUDA context included)\n",
                st.mem_peak / gib, st.mem_resident / gib, act / gib, st.mem_blend / gib, st.mem_tile_io / gib,
                device_used_bytes() / gib);
    return 0;
}

// An engine call that did not return SRUP_OK: its message, and its status for those that must tell them apart.
struct ApiFailure : std::runtime_error {
    srup_status status;
    ApiFailure(const std::string& what, srup_status s) : std::runtime_error(what), status(s) {}
};

// Throws with the engine's message unless s is SRUP_OK.
void api_check(srup_status s, const char* what) {
    if (s != SRUP_OK)
        throw ApiFailure(std::string(srup_last_error_message()[0] ? srup_last_error_message() : what) + " (" +
                             srup_status_name(s) + ")",
                         s);
}

srup_attention attention_enum(const std::string& a) {
    if (a == "flash2") return SRUP_ATTENTION_FLASH2;
    if (a == "mea") return SRUP_ATTENTION_MEA;
    if (a == "int8") return SRUP_ATTENTION_INT8;
    if (a == "naive") return SRUP_ATTENTION_NAIVE;
    throw std::runtime_error("unknown attention backend " + a + " (naive|mea|flash2|int8)");
}

srup_cancel* g_ctrl_c = nullptr;
BOOL WINAPI on_ctrl_c(DWORD type) {
    if ((type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) && g_ctrl_c) {
        srup_cancel_request(g_ctrl_c);
        return TRUE;
    }
    return FALSE;
}

struct TileTotals {
    double bicubic = 0, encode = 0, predict = 0, decode = 0;
    int tiles = 0;
    std::map<int, std::pair<int, double>> per_device;  // CUDA index -> tiles, milliseconds computing them
};

// upscale --colorize: the chroma predicted once from the source (2 x S x S a*b*, S = SRUP_COLORIZE_INPUT), before
// the upscaler loads, so that the colour model's memory is free again for the tiles. It is put on the upscaled
// result's lightness afterwards (the upscaler sees the picture as it is): docs/COLORIZE.md, "Where it goes".
struct SourceChroma {
    std::vector<float> ab;  // planar a*, b*, aw x ah each
    int aw = 0, ah = 0;
    bool local = false;
    srup_colorize_last last{};  // what the prediction did (the local pass's batch, the memory it found)
    std::shared_ptr<srup_colorize_model> kept;  // --colorize-keep-loaded: the model, still loaded
    std::string model_id;
    float strength = 1.0f, tone = SRUP_COLORIZE_TONE;
    double load_s = 0, predict_s = 0;
    // The colour model is an adapter of the upscaler: it colours the result instead, at the result's size.
    bool adapter = false;
    srup_adapter_info info{};
    int tiles = 0;
    // a guided colouriser: what its first pass made of the photo in colour (run_guided_first)
    std::vector<float> first_ab;
    int first_w = 0, first_h = 0;
    srup_restore_curve curve{};
    float contrast = 0;  // how much of the curve
    std::vector<int8_t> grain;  // --film-grain: what the drawing took away, at the photo's size
    int32_t gentle = 0;         // srup_job_settings.gentle, as the drawing said
    int grain_w = 0, grain_h = 0;
    float film_grain = 0;
    bool draws() const { return info.kind == SRUP_ADAPTER_PAINT && info.numbers[1] > 0; }  // the photo is drawn anew
    bool guided() const { return adapter && !painted && info.kind == SRUP_ADAPTER_GUIDED; }
    // Or the photo is painted before its upscale, and no step comes after it: an adapter that only paints, or any colouring
    // adapter with --upscale-adapter, of which only the first pass runs then (paint_prepared).
    bool painted = false;
};

// Whether the file given as a colour model is an adapter of the upscaler (another file is left to the colour model's
// own loader to judge); an adapter this version cannot run, or one of another kind, is an error. A guided colouriser colours too,
// and so does an adapter that paints a photo before its upscale.
bool is_adapter(const std::string& file, srup_adapter_info& info, srup_adapter_kind kind = SRUP_ADAPTER_COLORIZE) {
    srup_adapter_info_init(&info);
    const srup_status s = srup_adapter_identify(upath(file).wstring().c_str(), &info);
    if (s != SRUP_OK && s != SRUP_E_UNSUPPORTED_SETTING) return false;
    api_check(s, "read the adapter");
    static const char* const use[] = {"colours black-and-white photos (colorize, upscale --colorize)",
                                      "recovers tones (tone, upscale --tone)", "restores faded photos (color, upscale --restore)",
                                      "colours photos by what is left of their colours (colorize, upscale --colorize)",
                                      "paints photos before their upscale (upscale --colorize)",
                                      "runs in the tiles of the upscale of a painted photo (upscale --upscale-adapter)",
                                      "gives things the color of the strokes on them (the application's Touch-up)"};
    static_assert(std::size(use) == SRUP_ADAPTER_STROKES + 1);
    const bool colours = info.kind == SRUP_ADAPTER_GUIDED || info.kind == SRUP_ADAPTER_PAINT;
    if (info.kind != kind && !(kind == SRUP_ADAPTER_COLORIZE && colours)) throw UsageError(file + " is an adapter that " + use[info.kind], false);
    return true;
}

// --grey auto|yes|no: whether the photo is a black-and-white or toned one (auto: the application's own measure).
// signals: they are shown a faded photo as it is, also one that is hardly told from a toned print.
bool grey_option(const Opts& o, const std::vector<uint8_t>& rgb, int W, int H, bool signals = false) {
    const std::string g = o.get("grey", "auto");
    if (g == "yes" || g == "no") return g == "yes";
    if (g != "auto") throw UsageError("--grey is auto, yes or no", false);
    const srup_app::BwMeasure m = srup_app::MeasureBlackAndWhite(rgb.data(), W, H, static_cast<size_t>(W) * 3);
    return signals ? m.colourless : m.blackAndWhite;
}
bool grey_option(const Opts& o, const srup_image* img, bool signals = false) {
    const int W = srup_image_width(img), H = srup_image_height(img);
    const uint8_t* p = srup_image_rgb8(img);
    return grey_option(o, std::vector<uint8_t>(p, p + static_cast<size_t>(3) * W * H), W, H, signals);
}

// Whether the pass over a photo that an adapter paints sees it without its colours. --grey auto: a black-and-white or toned
// photo; one with the recipe of the color signals, a signal or a style, is shown a faded photo as it is, also one that is hardly
// told from a toned print. A style that was taught with black-and-white photos only sees every photo without its colours; a
// signal that was taught with toned prints as they are sees every photo so, unless --grey yes is given; but one that makes
// photos black-and-white sees a color photo without its colours.
bool paint_grey(const Opts& o, const srup_image* img, const srup_adapter_info& info) {
    if (info.kind == SRUP_ADAPTER_PAINT && info.numbers[3] > 0 && o.get("grey", "auto") == "auto") return !grey_option(o, img, true);
    if (info.pass_input == SRUP_PASS_INPUT_OWN && o.get("grey", "auto") == "auto") return false;
    if (info.pass_input != SRUP_PASS_INPUT_GREY) return grey_option(o, img, info.kind == SRUP_ADAPTER_PAINT);
    if (o.get("grey", "auto") == "no")
        throw UsageError(std::string(info.id) + " was taught with black-and-white photos only: it cannot be shown the colors of a photo (--grey no)", false);
    return true;
}

std::string json_escape(const std::string& s) {
    std::string r;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') r += '\\';
        if (static_cast<unsigned char>(ch) >= 0x20) r += ch;
    }
    return r;
}

std::string file_sha256(const std::string& file) {
    std::ifstream f(upath(file), std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + file);
    Sha256 h;
    std::vector<char> buf(size_t(4) << 20);
    while (f.read(buf.data(), static_cast<std::streamsize>(buf.size())) || f.gcount() > 0)
        h.update(buf.data(), static_cast<size_t>(f.gcount()));
    return h.hex();
}

// Colours the picture `rgb` (interleaved float, W x H) with the adapter `file` beside the engine's model: c.ab at the
// picture's own size. official_vae: for an engine that runs TAEF1.
void predict_adapter_chroma(SourceChroma& c, srup_engine* eng, const std::string& file, const std::string& official_vae,
                            srup_tiling tiling, const std::vector<float>& rgb, int W, int H) {
    Stopwatch sw;
    if (!c.load_s) {
        const std::wstring vae = upath(official_vae).wstring();
        api_check(srup_engine_set_adapter(eng, upath(file).wstring().c_str(), official_vae.empty() ? nullptr : vae.c_str(), g_ctrl_c),
                  "load the adapter");
        c.load_s = sw.seconds();
    }
    c.model_id = c.info.id;
    c.aw = W, c.ah = H;
    c.ab.resize(2 * static_cast<size_t>(W) * H);
    srup_adapter_run_options ao;
    srup_adapter_run_options_init(&ao);
    ao.tiling = tiling == SRUP_TILING_GRID1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
    if (c.guided()) ao.first_ab = c.first_ab.data(), ao.first_width = c.first_w, ao.first_height = c.first_h;
    ao.user = &c.tiles;
    ao.on_step = [](void* user, int32_t, int32_t total) { *static_cast<int*>(user) = total - 1; };
    sw = Stopwatch();
    api_check(srup_engine_colorize(eng, rgb.data(), W, H, &ao, c.ab.data(), c.ab.size(), g_ctrl_c), "colorize");
    c.predict_s = sw.seconds();
    srup_engine_memory m{};
    m.size = sizeof m;
    api_check(srup_engine_get_memory(eng, &m), "memory");
    std::printf("colorize: adapter %s (%s), %d x %d in %d tiles, %.2f s (load %.2f s); engine peak %.2f GiB\n", c.info.name,
                c.info.id, W, H, c.tiles, c.predict_s, c.load_s, m.peak / 1073741824.0);
    std::fflush(stdout);
}

// ---- tone and restoration adapters, and the first pass of a guided colouriser ----

// --contrast 0..1, of a guided colouriser: how much of the contrast its first pass proposes the picture takes. The
// application's default.
float contrast_option(const Opts& o) { return static_cast<float>(real_opt(o, "contrast", 0.5, 0.0, 1.0)); }

// Every pixel the mean of its red, green and blue: what is upscaled, and coloured, with a guided colouriser.
void take_colours_away(std::vector<float>& rgb) {
    for (size_t i = 0; i < rgb.size(); i += 3) rgb[i] = rgb[i + 1] = rgb[i + 2] = (rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3.0f;
}

// The steps on the colors go on past black and white (srup_color_apply): cut to what a picture can show, for a network or a file.
void cut_colors(std::vector<float>& rgb) {
    for (float& v : rgb) v = std::min(std::max(v, 0.0f), 1.0f);
}

std::vector<float> float_rgb(const srup_image* img) {
    const uint8_t* src = srup_image_rgb8(img);
    std::vector<float> f(static_cast<size_t>(3) * srup_image_width(img) * srup_image_height(img));
    for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(src[i]) / 255.0f;
    return f;
}

// What a tone or restoration adapter, or a guided colouriser's first pass, made of one photo, and how it is laid on.
struct PhotoAdapter {
    std::string file;
    srup_adapter_info info{};
    bool grey = false;  // tone, paint: a black-and-white or toned photo, which is shown without its colours
    int w = 0, h = 0, fw = 0, fh = 0, planes = 0;
    std::vector<float> seen, made, fields;
    srup_restore_curve curve{};
    srup_tone_tint tint{};
    float highlights = 1, shadows = 1;   // tone
    float weight = 1, keep_tint = 0;     // restoration
    float contrast = 0;                  // guided
    double load_s = 0, pass_s = 0, fields_s = 0;
    bool given() const { return !file.empty(); }
    bool tone() const { return info.kind == SRUP_ADAPTER_TONE; }
    bool guided() const { return info.kind == SRUP_ADAPTER_GUIDED || info.kind == SRUP_ADAPTER_PAINT; }
    const char* use() const { return tone() ? "tone" : guided() ? "colorize, first pass" : "restore"; }
    bool changes() const { return given() && (tone() ? highlights != 0 || shadows != 0 : weight != 0); }
};

// Reads the adapter's header; it must be of this kind.
void read_photo_adapter(PhotoAdapter& a, srup_adapter_kind kind) {
    if (!is_adapter(a.file, a.info, kind)) throw std::runtime_error(a.file + " cannot be used: " + srup_last_error_message());
}

// The official VAE for an engine that runs TAEF1.
std::string adapter_vae_option(const Opts& o) {
    for (const char* k : {"adapter-vae", "colorize-vae", "official-vae"})
        if (o.has(k)) return o.get(k);
    return {};
}

std::vector<uint8_t> to_bytes(const std::vector<float>& f) {
    std::vector<uint8_t> b(f.size());
    for (size_t i = 0; i < f.size(); ++i) b[i] = static_cast<uint8_t>(std::min(std::max(f[i] * 255.0f + 0.5f, 0.0f), 255.0f));
    return b;
}

// The pass's size and buffers for a photo of W x H.
void size_adapter(PhotoAdapter& a, int W, int H) {
    int32_t w = 0, h = 0, fw = 0, fh = 0, planes = 0;
    api_check(srup_adapter_first_size(&a.info, W, H, &w, &h), "size of the pass");
    api_check(srup_adapter_fields_size(&a.info, w, h, &fw, &fh, &planes), "size of the fields");
    a.w = w, a.h = h, a.fw = fw, a.fh = fh, a.planes = planes;
    a.seen.resize(static_cast<size_t>(3) * w * h), a.made.resize(a.seen.size());
    a.fields.resize(static_cast<size_t>(planes) * fw * fh);
}

// The fields from the two pictures of the pass, and the tint of a photo that keeps its own (rgb: the photo, W x H).
void make_adapter_fields(PhotoAdapter& a, const std::vector<float>& rgb, int W, int H) {
    Stopwatch sw;
    srup_restore_curve_init(&a.curve);
    srup_tone_tint_init(&a.tint);
    api_check(srup_adapter_make_fields(&a.info, a.seen.data(), a.made.data(), a.w, a.h, a.fields.data(), a.fields.size(),
                                       a.tone() ? nullptr : &a.curve),
              "fields");
    if (a.grey && a.tone()) api_check(srup_tone_measure_tint(&a.info, rgb.data(), W, H, &a.tint), "tint");
    a.fields_s = sw.seconds();
}

// The adapter beside the engine's model, its one step on the photo `rgb` (W x H), and the fields.
void run_photo_adapter(PhotoAdapter& a, srup_engine* eng, const std::string& official_vae, const std::vector<float>& rgb, int W,
                       int H, SafeTensorsWriter* dump = nullptr) {
    Stopwatch sw;
    if (!a.load_s) {
        const std::wstring vae = upath(official_vae).wstring();
        api_check(srup_engine_set_adapter(eng, upath(a.file).wstring().c_str(), official_vae.empty() ? nullptr : vae.c_str(), g_ctrl_c),
                  "load the adapter");
        a.load_s = sw.seconds();
    }
    size_adapter(a, W, H);
    sw = Stopwatch();
    adapter_pass_dump = dump;
    const srup_status s = srup_engine_adapter_pass(eng, rgb.data(), W, H, a.grey ? 1 : 0, a.seen.data(), a.made.data(), a.seen.size(), g_ctrl_c);
    adapter_pass_dump = nullptr;
    api_check(s, "the adapter's pass");
    a.pass_s = sw.seconds();
    make_adapter_fields(a, rgb, W, H);
    srup_engine_memory m{};
    m.size = sizeof m;
    api_check(srup_engine_get_memory(eng, &m), "memory");
    std::printf("%s: adapter %s (%s), %d x %d seen at %d x %d%s; load %.2f s, pass %.3f s, fields %.3f s; engine peak %.2f GiB\n",
                a.use(), a.info.name, a.info.id, W, H, a.w, a.h, a.grey ? ", without its colours" : "",
                a.load_s, a.pass_s, a.fields_s, m.peak / 1073741824.0);
    std::fflush(stdout);
}

// Lays the fields on a picture of any size that shows the same photo.
void lay_photo_adapter(const PhotoAdapter& a, float highlights, float shadows, std::vector<float>& rgb, int W, int H) {
    if (a.tone()) {
        srup_tone_apply_options o;
        srup_tone_apply_options_init(&o);
        o.highlights = highlights, o.shadows = shadows;
        o.tint = a.grey ? &a.tint : nullptr;
        o.color_from = a.info.numbers[4], o.color_to = a.info.numbers[5];
        api_check(srup_tone_apply(a.fields.data(), a.fw, a.fh, &o, rgb.data(), W, H), "tone");
    } else if (a.guided()) {  // as it is before the tiles: over the borders of things
        srup_colorize_apply_options o;
        srup_colorize_apply_options_init(&o);
        o.curve = &a.curve, o.contrast = a.contrast;
        api_check(srup_colorize_apply(a.fields.data(), a.fw, a.fh, &o, rgb.data(), W, H), "colorize apply");
    } else {
        srup_restore_apply_options o;
        srup_restore_apply_options_init(&o);
        o.weight = a.weight, o.keep_tint = a.keep_tint;
        api_check(srup_restore_apply(a.fields.data(), a.fw, a.fh, &a.curve, &o, rgb.data(), W, H), "restore");
    }
}
void lay_photo_adapter(const PhotoAdapter& a, std::vector<float>& rgb, int W, int H) {
    lay_photo_adapter(a, a.highlights, a.shadows, rgb, W, H);
}

// A guided colouriser's first pass, on the photo `rgb` (W x H) in its own colours.
void run_guided_first(SourceChroma& c, srup_engine* eng, const std::string& file, const std::string& official_vae,
                      const std::vector<float>& rgb, int W, int H) {
    PhotoAdapter a;
    a.file = file, a.info = c.info;
    run_photo_adapter(a, eng, official_vae, rgb, W, H);
    c.load_s = a.load_s;
    c.first_ab = std::move(a.fields), c.first_w = a.fw, c.first_h = a.fh, c.curve = a.curve;
}

// The colours a photo gets before its upscale, from the photo `rgb` (W x H): c.first_ab, and the curve of the contrast that
// goes with them where the adapter gives one. grey: a black-and-white or toned photo.
void run_paint(SourceChroma& c, srup_engine* eng, const std::string& file, const std::string& official_vae,
               const std::vector<float>& rgb, int W, int H, bool grey) {
    if (c.info.kind != SRUP_ADAPTER_COLORIZE) {
        PhotoAdapter a;
        a.file = file, a.info = c.info;
        a.grey = grey && c.info.kind == SRUP_ADAPTER_PAINT;
        run_photo_adapter(a, eng, official_vae, rgb, W, H);
        c.load_s = a.load_s, c.predict_s = a.pass_s;
        c.first_ab = std::move(a.fields), c.first_w = a.fw, c.first_h = a.fh, c.curve = a.curve;
        return;
    }
    Stopwatch sw;
    const std::wstring vae = upath(official_vae).wstring();
    api_check(srup_engine_set_adapter(eng, upath(file).wstring().c_str(), official_vae.empty() ? nullptr : vae.c_str(), g_ctrl_c),
              "load the adapter");
    c.load_s = sw.seconds();
    int32_t w = 0, h = 0;
    api_check(srup_adapter_first_size(&c.info, W, H, &w, &h), "size of the pass");
    c.first_w = w, c.first_h = h;
    c.first_ab.resize(static_cast<size_t>(2) * w * h);
    sw = Stopwatch();
    api_check(srup_engine_colorize_first(eng, rgb.data(), W, H, c.first_ab.data(), c.first_ab.size(), g_ctrl_c), "the adapter's pass");
    c.predict_s = sw.seconds();
    std::printf("colorize, first pass: adapter %s (%s), %d x %d seen at %d x %d; load %.2f s, pass %.3f s\n", c.info.name, c.info.id, W, H,
                w, h, c.load_s, c.predict_s);
    std::fflush(stdout);
}

// The adapter's entry in the parameter record: "tone": {...} or "color_restore": {...}. after_tone: made of the photo with
// its tones recovered. "before_upscale": the upscale was made of the healed photo (earlier builds healed the upscale).
std::string photo_adapter_json(const PhotoAdapter& a, bool after_tone = false) {
    char buf[256];
    if (a.tone())
        std::snprintf(buf, sizeof buf, "\"highlights\": %.3g, \"shadows\": %.3g", a.highlights, a.shadows);
    else
        std::snprintf(buf, sizeof buf, "\"mode\": \"always\", \"weight\": %.3g, \"keep_tint\": %.3g", a.weight, a.keep_tint);
    return std::string(a.tone() ? "\"tone\"" : "\"color_restore\"") + ": {\"model\": \"" + json_escape(a.info.id) + "\", " + buf +
           ", \"recipe\": \"" + a.info.recipe + "\", \"recipe_version\": " + std::to_string(a.info.recipe_version) +
           ", \"sha256\": \"" + file_sha256(a.file) + "\"" + (a.tone() ? ", \"before_upscale\": true" : "") +
           (after_tone ? ", \"after_tone\": true}" : "}");
}

// --dump: everything between the photo and the result, planar: "seen" and "made" (3 x h x w), "fields", "curve"
// (2 x n: x and y) or "tint" (3 x n: L*, a*, b*), "out" (3 x H x W), beside what the pass wrote (rgb_in, z, z_out, rgb_out).
void add_photo_adapter(SafeTensorsWriter& w, const PhotoAdapter& a, const std::vector<float>& out, int W, int H) {
    auto planar = [&w](const char* name, const std::vector<float>& v, int pw, int ph) {
        std::vector<float> p(v.size());
        const size_t n = v.size() / 3;
        for (size_t i = 0; i < n; ++i)
            for (size_t c = 0; c < 3; ++c) p[c * n + i] = v[i * 3 + c];
        w.add_f32(name, {3, ph, pw}, p);
    };
    planar("seen", a.seen, a.w, a.h);
    planar("made", a.made, a.w, a.h);
    w.add_f32("fields", {a.planes, a.fh, a.fw}, a.fields);
    if (!a.tone()) {
        std::vector<float> c(a.curve.x, a.curve.x + a.curve.points);
        c.insert(c.end(), a.curve.y, a.curve.y + a.curve.points);
        w.add_f32("curve", {2, a.curve.points}, c);
    }
    if (a.grey && a.tint.points) {
        std::vector<float> t;
        for (const float* p : {a.tint.x, a.tint.a, a.tint.b}) t.insert(t.end(), p, p + a.tint.points);
        w.add_f32("tint", {3, a.tint.points}, t);
    }
    if (!out.empty()) planar("out", out, W, H);
}

// The line about the local pass's batch and memory (srup_colorize_get_last).
std::string local_pass_text(const srup_colorize_last& l) {
    char buf[200];
    const double G = 1073741824.0;
    if (l.local)
        std::snprintf(buf, sizeof buf, "local pass, batch %d; dedicated memory free %.2f GiB before, %.2f GiB at the "
                      "low point; working memory %.2f GiB", l.local_batch, l.free_before / G, l.free_low / G,
                      l.working_bytes / G);
    else if (l.local_fallback)
        std::snprintf(buf, sizeof buf, "local pass skipped: not enough free GPU memory (%.2f GiB free); the global "
                      "pass alone, resized", l.free_before / G);
    else
        std::snprintf(buf, sizeof buf, "global pass; working memory %.2f GiB", l.working_bytes / G);
    return buf;
}

int32_t local_batch_option(const Opts& o, const char* name) {
    return static_cast<int32_t>(int_opt(o, name, 0, 0, 9));  // 0: chosen from free GPU memory
}

// --local / --colorize-local: "auto" (-1, the default: when the model was trained for it), 0 or 1
int32_t local_option(const Opts& o, const char* name) {
    const std::string v = o.get(name, "auto");
    if (v == "auto") return -1;
    if (v == "0" || v == "1") return v == "1" ? 1 : 0;
    throw UsageError(std::string("--") + name + " is 0, 1 or auto");
}
// whether the prediction will run the local pass (as srup_colorize_chroma_size decides it)
bool local_runs(int32_t local, const srup_colorize_model_info& info, int W, int H) {
    return local == 1 || (local == -1 && info.local_pass && W >= 16 && H >= 16);
}

SourceChroma predict_source_chroma(const Opts& o, const srup_image* img, int device) {
    SourceChroma c;
    c.strength = static_cast<float>(real_opt(o, "colorize-strength", 1.0, 0.0, 2.0));
    c.tone = static_cast<float>(real_opt(o, "colorize-tone", 0.5, 0.0, 1.0));
    Stopwatch sw;
    srup_colorize_model* m = nullptr;
    api_check(srup_colorize_model_load(upath(o.get("colorize")).wstring().c_str(), device, &m), "load the colour model");
    std::unique_ptr<srup_colorize_model, void (*)(srup_colorize_model*)> m_owner(m, srup_colorize_model_destroy);
    srup_colorize_model_info info;
    srup_colorize_model_info_init(&info);
    api_check(srup_colorize_model_get_info(m, &info), "colour model info");
    c.model_id = info.id;
    c.load_s = sw.seconds();
    sw = Stopwatch();
    srup_colorize_options co;
    srup_colorize_options_init(&co);
    co.tone = c.tone;
    co.local = local_option(o, "colorize-local");
    co.local_batch = local_batch_option(o, "colorize-local-batch");
    int32_t aw = 0, ah = 0;
    api_check(srup_colorize_chroma_size(m, img, &co, &aw, &ah), "colorize");
    c.aw = aw, c.ah = ah;
    c.ab.resize(2 * static_cast<size_t>(aw) * ah);
    api_check(srup_colorize_predict(m, img, &co, c.ab.data(), c.ab.size()), "colorize");
    c.predict_s = sw.seconds();
    c.last.size = sizeof c.last;
    api_check(srup_colorize_get_last(m, &c.last), "colorize");
    c.local = c.last.local != 0;
    if (o.has("colorize-keep-loaded")) c.kept.reset(m_owner.release(), srup_colorize_model_destroy);
    return c;
}

// What `upscale` sets once for any number of pictures: the job settings and the devices.
struct UpscaleSetup {
    srup_job_settings js{};
    bool auto_tiling = true;  // --tiling auto: fitted tiles, or the whole picture when the engine chooses it
    std::vector<int> gpus;
    std::string int8;
    srup_vae_precision vae_precision = SRUP_VAE_FP16;
    srup_app::OutputSettings output;  // --output-size, --output-by
    bool scale_auto = false;          // --scale auto: js.scale is each picture's own then
    int32_t scales = 7;               // which of 1x, 2x and 4x the model has, as bits 1, 2 and 4
};

// --output-size and --scale auto, by the application's rules (src/app/OutputSize.h).
void read_output_size(const Opts& o, UpscaleSetup& s) {
    const std::string size = o.get("output-size"), by = o.get("output-by", "longest");
    if (o.has("output-by") && (size.empty() || size == "original")) throw UsageError("--output-by needs --output-size <pixels>", false);
    if (size == "original") s.output.mode = srup_app::OutputMode::Original;
    else if (o.has("output-size")) {
        const int32_t n = static_cast<int32_t>(int_opt(o, "output-size", 1920, 16, 65536));
        if (by == "longest") s.output.mode = srup_app::OutputMode::LongestSide;
        else if (by == "shortest") s.output.mode = srup_app::OutputMode::ShortestSide;
        else if (by == "width") s.output.mode = srup_app::OutputMode::Width;
        else if (by == "height") s.output.mode = srup_app::OutputMode::Height;
        else if (by == "area") s.output.mode = srup_app::OutputMode::Area;
        else throw UsageError("--output-by takes longest, shortest, width, height or area", false);
        s.output.pixels = s.output.area = n;
    }
    s.scale_auto = o.get("scale") == "auto";
    if (!s.scale_auto) return;
    if (!s.output.Numbered()) throw UsageError("--scale auto needs --output-size <pixels>", false);
    srup_file_info info;
    srup_file_info_init(&info);
    api_check(srup_identify_file(upath(o.need("transformer")).wstring().c_str(), &info), "transformer");
    if (info.scales) s.scales = (info.scales & SRUP_SCALE_X1 ? 1 : 0) | (info.scales & SRUP_SCALE_X2 ? 2 : 0) | (info.scales & SRUP_SCALE_X4 ? 4 : 0);
}

std::string int8_option(const Opts& o) {
    const std::string v = o.get("int8", have_w8a8() ? "fused" : "dequant");
    if (v != "fused" && v != "dequant") throw UsageError("unknown INT8 path " + v + " (fused|dequant)", false);
    return v;
}

UpscaleSetup upscale_setup(const Opts& o) {
    UpscaleSetup s;
    srup_job_settings_init(&s.js);
    read_output_size(o, s);
    s.js.scale = s.scale_auto ? 4 : static_cast<int32_t>(int_opt(o, "scale", 4, 1, 4));
    if (s.js.scale == 3) throw UsageError("--scale is 1, 2, 4 or auto", false);
    s.js.creativity = static_cast<int32_t>(int_opt(o, "creativity", 4, 0, 8));
    if (o.has("t")) s.js.timestep = static_cast<float>(real_opt(o, "t", 0.0, 0.0, 1e9));
    s.js.overlap = overlap_opt(o);
    s.js.attention = attention_enum(o.get("attention", default_attention()));
    s.js.exact_input = o.has("exact-input") ? 1 : 0;
    s.js.seed = int_opt(o, "seed", 0, INT64_MIN, INT64_MAX);
    {
        const std::string tl = o.get("tiling", "auto");
        s.auto_tiling = tl == "auto";
        if (tl == "auto" || tl == "area") s.js.tiling = SRUP_TILING_AREA;
        else if (tl == "fitted") s.js.tiling = SRUP_TILING_FITTED;
        else if (tl == "grid1024") s.js.tiling = SRUP_TILING_GRID1024;
        else if (tl == "whole") s.js.tiling = SRUP_TILING_WHOLE;
        else throw UsageError("--tiling takes auto, area, fitted, grid1024 or whole", false);
    }
    s.int8 = int8_option(o);
    s.vae_precision = vae_precision_opt(o) == VaePrecision::Bf16 ? SRUP_VAE_BF16 : SRUP_VAE_FP16;
    tile_pipeline_opt(o);  // read for each picture's run; a wrong value is refused here, before the models load
    return s;
}

// --small-faces: where it does not work it is refused before any work, not left out. --small-faces-test (not in the help): whole lays all of each
// redrawn window back, flash lets the Flash model draw them; photo draws them from the photo, as 0.5.0 did; no-grain leaves the grain out, no-match also
// what makes the heads softer; no-rows leaves in lines that only the drawing has, no-ground lays the background of the heads on as well; shares changes nothing,
// but as each of these prints how fine every window is; soft-fails and soft-lay-fails let the soft parts fail at their first 2x tiles or as they are laid on.
// Those of no-... may be several, with commas.
bool small_faces_test(const Opts& o, const char* name) {
    const std::string all = "," + o.get("small-faces-test") + ",";
    return all.find("," + std::string(name) + ",") != std::string::npos;
}
void check_small_faces(const Opts& o, const UpscaleSetup& s) {
    const std::string test = o.get("small-faces-test");
    bool known = test.rfind("no-", 0) == 0;
    for (size_t at = 0; known && at <= test.size();) {
        const size_t end = std::min(test.find(',', at), test.size());
        const std::string one = test.substr(at, end - at);
        known = one == "no-grain" || one == "no-match" || one == "no-rows" || one == "no-ground";
        at = end + 1;
    }
    for (const char* one : {"whole", "flash", "photo", "shares", "soft-fails", "soft-lay-fails"}) known |= test == one;
    if (!test.empty() && (!o.has("small-faces") || !known))
        throw UsageError("--small-faces-test takes whole, flash, photo, no-grain, no-match, no-rows, no-ground, shares, soft-fails or soft-lay-fails and needs --small-faces", false);
    if (!o.has("small-faces")) return;
    if (!srup_app::FacesAt(s.js.scale) && !o.has("true-size") && !o.has("true-size-keep"))  // (which goes through at 4x where it makes the photo smaller)
        throw UsageError("--small-faces works at 2x and 4x, not at 1x", false);
    srup_file_info info;
    srup_file_info_init(&info);
    api_check(srup_identify_file(upath(o.need("transformer")).wstring().c_str(), &info), "transformer");
    if (info.variant != SRUP_VARIANT_4B && info.variant != SRUP_VARIANT_NONE && test != "flash")  // (what is no model at all is refused at the load)
        throw UsageError("--small-faces works with the 4B model only, as in the application, not with Flash", false);
    load_face_finder();
}

// --ultra: a last pass over the finished result, which goes through at 4x whatever --scale says (src/app/Ultra.h).
struct SharpenEntry {
    std::string name;  // "bilateral-0.6", in the file's name
    srup_app::PostOptions post;
    std::string json;  // for the record
};

// --sharpen-test bilateral:0,unsharp:1 (not in the help): one file for each entry, all of one run of --ultra, sharpened as the application does it.
std::vector<SharpenEntry> sharpen_entries(const Opts& o) {
    std::vector<SharpenEntry> all;
    if (!o.has("sharpen-test")) return all;
    const std::string list = o.get("sharpen-test");
    static constexpr struct { const char *name, *key; srup_app::SharpenMethod method; } kMethods[] = {
        {"bilateral", "bilateral", srup_app::SharpenMethod::Bilateral}, {"unsharp", "unsharp_mask", srup_app::SharpenMethod::Unsharp},
        {"deconvolution", "deconvolution", srup_app::SharpenMethod::Deconvolution}, {"highpass", "high_pass", srup_app::SharpenMethod::HighPass},
        {"wavelet", "wavelet", srup_app::SharpenMethod::Wavelet}};
    for (size_t at = 0; at <= list.size();) {
        const size_t end = std::min(list.find(',', at), list.size());
        const std::string one = list.substr(at, end - at), name = one.substr(0, one.find(':')), number = name.size() < one.size() ? one.substr(name.size() + 1) : "";
        double amount = -1;
        const auto read = std::from_chars(number.data(), number.data() + number.size(), amount);
        SharpenEntry e;
        for (const auto& m : kMethods)
            if (name == m.name) e.name = name + "-" + number, e.post.sharpenMethod = m.method, e.json = std::string("\", \"method\": \"") + m.key;
        if (e.name.empty() || read.ec != std::errc() || read.ptr != number.data() + number.size() || !(amount >= 0 && amount <= 2))
            throw UsageError("--sharpen-test takes entries such as bilateral:0.6 with commas between: bilateral, unsharp, deconvolution, highpass or wavelet, and 0 to 2", false);
        e.post.sharpen = amount;
        e.json = "\"sharpen\": {\"amount\": " + number + e.json.substr(1) + "\"}";
        all.push_back(std::move(e));
        at = end + 1;
    }
    return all;
}

void check_ultra(const Opts& o) {
    sharpen_entries(o);
    if (o.has("sharpen-test") && (!o.has("ultra") || o.has("film-grain"))) throw UsageError("--sharpen-test needs --ultra and goes without --film-grain", false);
    if (!o.has("ultra")) return;
    if (o.get("tiling") == "whole") throw UsageError("--ultra works in tiles, not with --tiling whole", false);
    if (!o.has("transformer")) return;
    srup_file_info info;
    srup_file_info_init(&info);
    api_check(srup_identify_file(upath(o.get("transformer")).wstring().c_str(), &info), "transformer");
    if (info.variant != SRUP_VARIANT_4B && info.variant != SRUP_VARIANT_NONE) throw UsageError("--ultra works with the 4B model only, not with Flash", false);
}

// --true-size: a soft scan is reduced to the size its detail needs and upscaled from there, by the application's rule (src/app/TrueSize.h).
struct TrueSizeRun {
    std::unique_ptr<srup_image, void (*)(srup_image*)> photo{nullptr, srup_image_destroy};  // as it was read
    int W = 0, H = 0, scale = 0;  // the one asked for
    double read_s = 0;
    double by_hand = 0;  // the share of --true-size-keep; 0: it is measured
    srup_app::TrueSizeMeasure measure;
    srup_app::TrueSizePlan plan;
};

bool true_size_asked(const Opts& o) { return o.has("true-size") || o.has("true-size-keep"); }

std::string short_number(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

// The timesteps the model's file has.
std::vector<float> baked_timesteps(const Opts& o) {
    const std::wstring file = upath(o.need("transformer")).wstring();
    int32_t n = 0;
    srup_get_timesteps(file.c_str(), SRUP_TIMESTEPS_BAKED, nullptr, 0, &n);
    std::vector<float> baked(static_cast<size_t>(std::max(0, n)));
    if (!baked.empty() && srup_get_timesteps(file.c_str(), SRUP_TIMESTEPS_BAKED, baked.data(), n, &n) != SRUP_OK) baked.clear();
    return baked;
}

// --true-size-blur, --true-size-t and --true-size-second (not in the help) are for tuning: the blur before the second pass, its timestep, and its
// scale (0: no second pass), whatever the rule says.
void check_true_size(const Opts& o) {
    for (const char* k : {"true-size-blur", "true-size-t", "true-size-second"})
        if (o.has(k) && !true_size_asked(o)) throw UsageError(std::string("--") + k + " needs --true-size or --true-size-keep", false);
    if (!true_size_asked(o)) return;
    real_opt(o, "true-size-keep", 50, 5, 100), real_opt(o, "true-size-blur", 1, 0, 8), real_opt(o, "true-size-t", 0.1, 0.001, 1);
    if (const long long n = int_opt(o, "true-size-second", 2, 0, 4); n == 1 || n == 3) throw UsageError("--true-size-second is 0, 2 or 4", false);
    if (o.has("transformer")) {
        srup_file_info info;
        srup_file_info_init(&info);
        api_check(srup_identify_file(upath(o.get("transformer")).wstring().c_str(), &info), "transformer");
        if (info.variant != SRUP_VARIANT_4B && info.variant != SRUP_VARIANT_NONE) throw UsageError("--true-size works with the 4B model only, not with Flash", false);
        // (the INT8 file has a list, and the engine would refuse another one only after the whole first pass)
        const float t = static_cast<float>(real_opt(o, "true-size-t", 0, 0.001, 1));
        const std::vector<float> baked = baked_timesteps(o);
        if (o.has("true-size-t") && info.precision != SRUP_PRECISION_BF16 && !baked.empty() &&
            std::none_of(baked.begin(), baked.end(), [t](float b) { return std::abs(b - t) < 1e-5f; })) {
            std::string all;
            for (float b : baked) all += (all.empty() ? "" : ", ") + short_number(b);
            throw UsageError("--true-size-t " + o.get("true-size-t") + " is not in the model's file; it has " + all, false);
        }
    }
}

// The timestep, if the model's file has it, else 0: that of Creativity 0.
float baked_or_none(const Opts& o, float t) {
    for (float b : baked_timesteps(o))
        if (std::abs(b - t) < 1e-5f) return b;
    return 0;
}

std::shared_ptr<TrueSizeRun> read_picture(const std::string& in) {
    auto ts = std::make_shared<TrueSizeRun>();
    srup_image* img = nullptr;
    Stopwatch read;
    api_check(srup_image_load(upath(in).c_str(), &img), "image");
    ts->read_s = read.seconds();
    ts->photo.reset(img);
    ts->W = srup_image_width(img), ts->H = srup_image_height(img);
    return ts;
}

// Reads `in`, measures it and says what is to be done at this scale; prints one line about it, after `name`. `read`: it is read already.
std::shared_ptr<TrueSizeRun> size_picture(const Opts& o, const std::string& in, int scale, const std::string& name, const srup_app::OutputSettings& output = {},
                                          std::shared_ptr<TrueSizeRun> read = nullptr) {
    auto ts = read ? std::move(read) : read_picture(in);
    ts->scale = scale;
    const srup_image* img = ts->photo.get();
    Stopwatch sw;
    ts->by_hand = o.has("true-size-keep") ? real_opt(o, "true-size-keep", 100, 5, 100) / 100 : 0;
    ts->measure = srup_app::MeasureTrueSize(srup_image_rgb8(img), ts->W, ts->H, static_cast<size_t>(ts->W) * 3);
    const double ms = sw.seconds() * 1e3;
    srup_app::TrueSizeTuning tuning;
    if (o.has("true-size-blur")) tuning.blur2 = tuning.blur4 = real_opt(o, "true-size-blur", 1, 0, 8);
    if (o.has("true-size-t")) tuning.timestep2 = tuning.timestep4 = static_cast<float>(real_opt(o, "true-size-t", 0.1, 0.001, 1));
    if (o.has("true-size-second")) tuning.second = static_cast<int32_t>(int_opt(o, "true-size-second", 2, 0, 4));
    const srup_app::PixelSize photo{static_cast<uint32_t>(ts->W), static_cast<uint32_t>(ts->H)};
    const srup_app::PixelSize aim = srup_app::TrueSizeAim(photo, scale, output);
    if (o.has("ultra")) {  // the passes before the last one are those of 4x, whatever is asked for (BeforeUltra)
        ts->plan = srup_app::PlanTrueSize(photo, 4, ts->measure, ts->by_hand, tuning, {});
        if (ts->plan.Active()) {
            const srup_app::PixelSize drawn = srup_app::PlanUltra(photo, scale, ts->plan).result;
            ts->plan.aim = aim;
            ts->plan.result = srup_app::Least(aim.w ? aim : srup_app::Upscaled(photo, scale), drawn);
        }
    } else ts->plan = srup_app::PlanTrueSize(photo, scale, ts->measure, ts->by_hand, tuning, aim);
    const auto& p = ts->plan;
    std::printf("true size: %s%dx%d, %d edges, holds %.1f %% of its side length (measured in %.0f ms)", name.c_str(), ts->W, ts->H, ts->measure.edges,
                ts->measure.share * 100, ms);
    if (p.why == srup_app::TrueSizeWhy::Unknown) std::printf("; too few edges to tell: nothing is reduced\n");
    else if (!p.Active()) std::printf("; nothing is reduced\n");
    else {
        std::printf("; %s%.1f %%%s: %ux%u, x4", ts->by_hand > 0 ? "kept by hand " : "kept ", p.share * 100, p.raised ? " (the least for this size)" : "", p.input.w, p.input.h);
        if (p.second) std::printf(", blur %.3g, x%d at t=%.3g", p.blur, p.second, p.timestep);
        std::printf(" -> %ux%u, saved at %ux%u\n", p.made.w, p.made.h, p.result.w, p.result.h);
    }
    std::fflush(stdout);
    return ts;
}

// What is to be known of a picture before its job: with --scale auto its scale (into js.scale), with --true-size what that does. Prints a line about each.
std::shared_ptr<TrueSizeRun> look_at_picture(const Opts& o, const UpscaleSetup& s, srup_job_settings& js, const std::string& in, const std::string& name) {
    std::shared_ptr<TrueSizeRun> read;
    if (s.scale_auto) {
        read = read_picture(in);
        js.scale = srup_app::PickScale({static_cast<uint32_t>(read->W), static_cast<uint32_t>(read->H)}, s.output, s.scales);
        std::printf("scale: %s%dx\n", name.c_str(), js.scale);
    }
    return true_size_asked(o) ? size_picture(o, in, js.scale, name, s.output, std::move(read)) : read;
}

// A picture read and its job made, before any model work.
struct Prepared {
    std::unique_ptr<srup_image, void (*)(srup_image*)> img{nullptr, srup_image_destroy};
    std::unique_ptr<srup_image, void (*)(srup_image*)> healed{nullptr, srup_image_destroy};  // --red-eye, --tone: what is upscaled instead
    std::vector<float> edited;  // the same before it was cut and rounded, for the next step on the photo; empty: nothing has changed it
    std::unique_ptr<srup_job, srup_status (*)(srup_job*)> job{nullptr, srup_job_destroy};
    std::vector<srup_app::RedEye> eyes;  // --red-eye: those that were taken out of `healed`
    bool remade = false;  // `healed` is of a step on the photo (remake_job), not of --red-eye alone, which is no edit in the application either
    int W0 = 0, H0 = 0;
    std::shared_ptr<TrueSizeRun> sized;  // --true-size, where it does something: `img` is the photo reduced
    std::string twice;  // --twice: "photo", or "even" for the blur of before
    int ultra = 0;  // --ultra: the scale asked for; the job is of a first pass at 4x then
    srup_app::OutputSettings output;
    srup_app::PixelSize saved;  // --output-size: the size of the file; 0: that of the result
    bool smaller = false;       // ... which is smaller than asked for
    const srup_image* file() const { return sized ? sized->photo.get() : img.get(); }
    bool gentle = false;  // srup_job_settings.gentle of the job
    double t_load = 0;
};

// Reads `in` (its notes to stderr, after `note_prefix`) and makes its job; a result larger than the output type holds
// is refused here, before the tiles are computed. `sized`: what --true-size has read and found; `js` is for its first pass then.
Prepared prepare_picture(const std::string& in, const srup_job_settings& js, const OutputType& out_type,
                         const std::string& note_prefix, bool red_eye, std::shared_ptr<TrueSizeRun> sized, bool ultra, int scale,
                         const srup_app::OutputSettings& output) {
    Prepared p;  // (scale: the one asked for)
    p.ultra = ultra ? scale : 0;
    p.output = output;
    const double read_s = sized ? sized->read_s : 0;
    Stopwatch sw;
    srup_image* img = nullptr;
    if (sized) p.img = std::move(sized->photo);
    else {
        api_check(srup_image_load(upath(in).c_str(), &img), "image");
        p.img.reset(img);
    }
    img = p.img.get();
    for (int i = 0; i < srup_image_note_count(img); ++i)
        std::fprintf(stderr, "note: %s%s\n", note_prefix.c_str(), srup_image_note(img, i));
    const double load_s = sw.seconds();
    std::unique_ptr<srup_image, void (*)(srup_image*)> fixed(nullptr, srup_image_destroy);  // --red-eye: the photo without them
    if (red_eye) {  // before all else: the photo without them is what is reduced, edited and upscaled
        const int w = srup_image_width(img), h = srup_image_height(img);
        p.eyes = find_red_eyes(img);
        std::printf("%sred eyes: %zu fixed\n", note_prefix.c_str(), p.eyes.size());
        if (!p.eyes.empty()) {
            const uint8_t* rgb = srup_image_rgb8(img);
            std::vector<uint8_t> px(rgb, rgb + static_cast<size_t>(w) * h * 3);
            srup_app::FixRedEyes(px.data(), w, h, p.eyes);
            srup_image* without = nullptr;
            api_check(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &without), "the photo without red eyes");
            fixed.reset(without);
        }
    }
    if (sized && sized->plan.Active()) {
        const srup_app::SourceRect all{0, 0, static_cast<double>(sized->W), static_cast<double>(sized->H)};
        const int w = static_cast<int>(sized->plan.input.w), h = static_cast<int>(sized->plan.input.h);
        const uint8_t* photo = srup_image_rgb8(fixed ? fixed.get() : img);
        const std::vector<uint8_t> px = srup_app::ResizeRgb8(photo, sized->W, sized->H, all, w, h);
        const uint16_t* deep = nullptr;
        if (!fixed) api_check(srup_image_rgb16(img, &deep), "the photo with 16 bits");  // (without red eyes there are 8, as in the application)
        p.edited = (deep ? srup_app::ResizeRgbF(deep, sized->W, sized->H, all, w, h) : srup_app::ResizeRgbF(photo, sized->W, sized->H, all, w, h)).px;
        cut_colors(p.edited);
        sized->photo = std::move(p.img);
        srup_image* reduced = nullptr;
        api_check(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &reduced), "the photo reduced");
        p.img.reset(img = reduced);
        p.sized = std::move(sized);
    }
    p.W0 = srup_image_width(img), p.H0 = srup_image_height(img);
    p.t_load = load_s + read_s;
    if (fixed && !p.sized) p.healed = std::move(fixed);
    srup_job* job = nullptr;
    api_check(srup_job_create(p.healed ? p.healed.get() : img, &js, &job), "job");
    p.job.reset(job);
    srup_grid grid{};
    grid.size = sizeof grid;
    api_check(srup_job_get_grid(job, &grid), "grid");
    const int32_t most = out_type.type == SRUP_FILE_TYPE_WEBP ? 16383 : out_type.type == SRUP_FILE_TYPE_JPEG ? 65535 : INT32_MAX;
    if (p.ultra && !p.sized) grid.output_width = p.W0 * p.ultra, grid.output_height = p.H0 * p.ultra;
    if (p.sized) grid.output_width = static_cast<int32_t>(p.sized->plan.result.w), grid.output_height = static_cast<int32_t>(p.sized->plan.result.h);
    if (output.mode != srup_app::OutputMode::Upscaled) {
        const srup_app::PixelSize photo = p.sized ? p.sized->plan.photo : srup_app::PixelSize{static_cast<uint32_t>(p.W0), static_cast<uint32_t>(p.H0)};
        const srup_app::PixelSize to = srup_app::OutputTarget(photo, {}, output);
        p.saved = p.sized ? srup_app::Least(srup_app::TrueSizeResult(p.sized->plan, scale, output), p.ultra ? srup_app::PlanUltra(photo, scale, p.sized->plan).result : p.sized->plan.made) : output.Numbered() ? srup_app::OutputOf(photo, {}, output, photo, scale) : photo;
        p.smaller = output.Numbered() && (p.sized ? p.saved.w < to.w || p.saved.h < to.h : !srup_app::Reaches(photo, scale, output));
        grid.output_width = static_cast<int32_t>(p.saved.w), grid.output_height = static_cast<int32_t>(p.saved.h);
    }
    if (grid.output_width > most || grid.output_height > most)
        throw UsageError("the result would be " + std::to_string(grid.output_width) + " x " +
                             std::to_string(grid.output_height) + " pixels; a " +
                             (out_type.type == SRUP_FILE_TYPE_WEBP ? "WebP" : "JPEG") + " file holds at most " +
                             std::to_string(most) + " on a side (choose a smaller --scale or PNG output)",
                         false);
    return p;
}

std::unique_ptr<srup_image, void (*)(srup_image*)> image_of(const std::vector<float>& rgb, int W, int H) {
    const std::vector<uint8_t> px = to_bytes(rgb);
    srup_image* img = nullptr;
    api_check(srup_image_from_pixels(W, H, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(W) * 3, &img), "the healed photo");
    return {img, srup_image_destroy};
}

// What the steps so far have made of the photo, for the next one: float all the way, rounded once for each job (remake_job). The first one
// starts from the 16 bits of a file that has them.
std::vector<float> edited_photo(Prepared& p) {
    if (!p.edited.empty()) return std::move(p.edited);
    const uint16_t* deep = nullptr;
    api_check(srup_image_rgb16(p.img.get(), &deep), "the photo with 16 bits");
    std::vector<float> rgb;
    if (!deep) rgb = float_rgb(p.img.get());
    else {
        rgb.resize(static_cast<size_t>(p.W0) * p.H0 * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = deep[i] / 65535.0f;
    }
    srup_app::FixRedEyes(rgb.data(), p.W0, p.H0, p.eyes);
    return rgb;
}

// The picture's job made anew, of `rgb` in place of the photo.
void remake_job(Prepared& p, std::vector<float> rgb, bool gentle = false) {
    p.healed = image_of(rgb, p.W0, p.H0);
    p.remade = true;
    p.edited = std::move(rgb);
    srup_job_settings js{};
    js.size = sizeof js;
    api_check(srup_job_get_settings(p.job.get(), &js), "settings");
    js.gentle = p.gentle = gentle;
    srup_job* job = nullptr;
    api_check(srup_job_create(p.healed.get(), &js, &job), "job");
    p.job.reset(job);
}

// --tone comes before the upscale: the job is made of the photo `rgb` with its tones recovered as far as asked for, so that the
// upscaler draws the detail of what was too dark or too bright to show any.
void heal_prepared(Prepared& p, const PhotoAdapter& tone, std::vector<float> rgb) {
    Stopwatch sw;
    lay_photo_adapter(tone, rgb, p.W0, p.H0);
    remake_job(p, std::move(rgb));
    std::printf("tone: laid on the photo before the upscale in %.1f ms\n", sw.seconds() * 1e3);
}

// The photo with its paint on it (srup_paint_apply), drawn anew by the signal in `file`, as freely as `creativity` says.
void draw_photo(SourceChroma& c, srup_engine* eng, const std::string& file, int creativity, std::vector<float>& rgb, int W, int H) {
    Stopwatch sw;
    api_check(srup_engine_set_upscale_adapter(eng, upath(file).wstring().c_str(), g_ctrl_c), "load the signal for the tiles");
    int tiles = 0;
    cut_colors(rgb);
    const std::vector<float> photo = c.film_grain > 0 ? rgb : std::vector<float>();
    api_check(srup_engine_draw_photo(eng, &c.info, rgb.data(), W, H, creativity, &c.gentle,
                                     [](void* n, int32_t, int32_t total) { *static_cast<int*>(n) = total; }, &tiles, g_ctrl_c),
              "draw the photo");
    if (!photo.empty()) {
        c.grain.resize(static_cast<size_t>(W) * H), c.grain_w = W, c.grain_h = H;
        api_check(srup_make_grain(photo.data(), W, H, rgb.data(), W, H, c.grain.data()), "film grain");
    }
    std::printf("redraw: %s, creativity %d, %d x %d in %s%s; %.2f s\n", c.info.name, creativity, W, H,
                (std::to_string(tiles) + (tiles == 1 ? " tile" : " tiles")).c_str(), c.gentle ? ", a blurred print" : "", sw.seconds());
    std::fflush(stdout);
}

// The photo with the colours of run_paint on it, and nothing left of its own; its job made anew of that. The colours of the
// upscale are held at them (`tiles`: the upscale adapter, whose numbers these are; without one, the usual).
// draw: for an adapter that draws the photo anew (draw_photo).
template <typename Draw>
void paint_prepared(Prepared& p, const SourceChroma& c, const srup_adapter_info* tiles, Draw&& draw) {
    Stopwatch sw;
    std::vector<float> rgb = edited_photo(p);
    if (c.info.kind == SRUP_ADAPTER_PAINT) {
        api_check(srup_paint_apply(&c.info, c.first_ab.data(), c.first_w, c.first_h, c.curve.points ? &c.curve : nullptr, rgb.data(), p.W0, p.H0),
                  "lay the paint");
        if (c.draws()) draw(rgb);
    } else {
        take_colours_away(rgb);
        srup_colorize_apply_options ao;
        srup_colorize_apply_options_init(&ao);
        api_check(srup_colorize_apply(c.first_ab.data(), c.first_w, c.first_h, &ao, rgb.data(), p.W0, p.H0), "colorize apply");
    }
    remake_job(p, std::move(rgb), c.gentle != 0);
    srup_color_hold h;
    srup_color_hold_init(&h);
    h.ab = c.first_ab.data(), h.width = c.first_w, h.height = c.first_h;
    if (tiles) h.sigma = tiles->numbers[0], h.gain = tiles->numbers[1];
    api_check(srup_job_hold_colors(p.job.get(), &h), "hold the colours");
    std::printf("colorize: laid on the photo before the upscale in %.1f ms\n", sw.seconds() * 1e3);
}

struct LoadedEngine {
    std::unique_ptr<srup_engine, srup_status (*)(srup_engine*)> eng{nullptr, srup_engine_destroy};
    double t_load = 0;
};

// Loads both models on the devices of `s` and prints the "transformer:" line.
LoadedEngine load_engine(const Opts& o, const UpscaleSetup& s) {
    LoadedEngine le;
    Stopwatch sw;
    apply_gemm_option(o);
    srup_engine_options eo;
    srup_engine_options_init(&eo);
    const std::wstring tpath = upath(o.need("transformer")).wstring(), vpath = upath(o.need("vae")).wstring();
    eo.transformer_path = tpath.c_str();
    eo.vae_path = vpath.c_str();
    eo.int8 = s.int8 == "dequant" ? SRUP_INT8_DEQUANT : SRUP_INT8_FUSED;
    eo.vae_precision = s.vae_precision;
    eo.device = s.gpus[0];
    if (s.gpus.size() > 1) {
        eo.devices = s.gpus.data();
        eo.device_count = static_cast<int32_t>(s.gpus.size());
    }
    srup_engine* eng = nullptr;
    api_check(srup_engine_load(&eo, g_ctrl_c, &eng), "engine");
    le.eng.reset(eng);
    srup_file_info tinfo;
    srup_file_info_init(&tinfo);
    api_check(srup_engine_get_file_info(eng, &tinfo, nullptr), "file info");
    srup_engine_memory mem0{};
    mem0.size = sizeof mem0;
    api_check(srup_engine_get_memory(eng, &mem0), "memory");
    const char* label = tinfo.precision == SRUP_PRECISION_BF16 ? "BF16"
                        : s.int8 == "dequant" ? "INT8 ConvRot, dequantized to BF16 at load"
                                              : "INT8 ConvRot, W8A8 (INT8 weights resident)";
    if (s.gpus.size() == 1) {
        std::printf("transformer: %s, engine weights and tables %.2f GiB\n", label, mem0.weights / 1073741824.0);
    } else {  // the figures are sums over the devices: say so, and give each device's share
        std::string each;
        for (int32_t slot = 0; slot < static_cast<int32_t>(s.gpus.size()); ++slot) {
            int32_t dev = -1;
            srup_engine_memory dm{};
            dm.size = sizeof dm;
            api_check(srup_engine_get_device_memory(eng, slot, &dev, &dm), "device memory");
            char buf[64];
            std::snprintf(buf, sizeof buf, "%sGPU %d %.2f", slot ? ", " : "", dev, dm.weights / 1073741824.0);
            each += buf;
        }
        std::printf("transformer: %s, engine weights and tables %.2f GiB on %zu GPUs (%s GiB)\n", label,
                    mem0.weights / 1073741824.0, s.gpus.size(), each.c_str());
    }
    {
        srup_vae_precision vp = SRUP_VAE_FP16;
        api_check(srup_engine_get_vae_precision(eng, &vp), "VAE precision");
        std::printf("vae: %s\n", srup_vae_precision_name(vp));
    }
    std::fflush(stdout);  // the models are loaded: visible at once also when the output goes to a file or pipe
    le.t_load = sw.seconds();
    return le;
}

using JobOwner = std::unique_ptr<srup_job, srup_status (*)(srup_job*)>;

struct UpscaleResult {
    JobOwner second{nullptr, srup_job_destroy};  // --true-size, --twice: the job of the second pass
    JobOwner ultra{nullptr, srup_job_destroy};   // --ultra: that of its last pass
    // The one whose result is the picture's.
    srup_job* last(const Prepared& p) const { return ultra ? ultra.get() : second ? second.get() : p.job.get(); }
    std::string small_faces;  // for the record
    size_t faces_rebuilt = 0;
    int W = 0, H = 0;
    int made_W = 0, made_H = 0;  // before --output-size
    float second_t = 0;  // --true-size: the timestep of the second pass
    bool whole = false;  // the whole picture at once (Flash), not tiles
    TileTotals tt;
    double t_tiles = 0, t_blend = 0, t_save = 0, t_colorize_apply = 0, t_restore_apply = 0, t_small_faces = 0;
    srup_engine_memory mem{};
};

srup_app::UltraPlan ultra_plan(const Prepared& p) {
    return srup_app::PlanUltra({static_cast<uint32_t>(p.W0), static_cast<uint32_t>(p.H0)}, p.ultra, p.sized ? p.sized->plan : srup_app::TrueSizePlan{});
}

// What --small-faces is to do with a finished pass.
SmallFacesJob small_faces_job(const Opts& o, srup_engine* eng, srup_job* job, const Prepared& p, int32_t tile_pipeline, srup_cancel* cancel) {
    srup_grid g{};
    g.size = sizeof g;
    api_check(srup_job_get_grid(job, &g), "grid");
    SmallFacesJob f;
    f.engine = eng, f.job = job, f.photo = p.img.get(), f.input = p.healed ? p.healed.get() : p.img.get();
    f.tile_pipeline = tile_pipeline, f.cancel = cancel;
    const std::string test = o.get("small-faces-test");
    f.whole = test == "whole", f.shares = !test.empty();
    f.upscaled = test != "photo" && test != "flash";  // (Flash has not the timestep of the drawings)
    f.softness = !small_faces_test(o, "no-match"), f.grain = f.softness && !small_faces_test(o, "no-grain");
    f.rows = !small_faces_test(o, "no-rows"), f.ground = !small_faces_test(o, "no-ground");
    f.soft = g.scale == 4 && test != "flash";
    f.soft_fails = test == "soft-fails" ? SmallFacesJob::Fails::Tiles : test == "soft-lay-fails" ? SmallFacesJob::Fails::Lay : SmallFacesJob::Fails::Never;
    srup_adapter_info with{};  // (the job has this adapter by now, so it can be read)
    if (f.soft && !o.get("upscale-adapter").empty() && is_adapter(o.get("upscale-adapter"), with, SRUP_ADAPTER_UPSCALE)) f.adapter_scales = with.scales;
    srup_engine_memory dm{};
    dm.size = sizeof dm;
    if (srup_engine_get_device_memory(eng, 0, &f.device, &dm) != SRUP_OK) f.device = 0;
    return f;
}

// --twice (not in the help): 16x as the application makes it, "photo", or "even" as it did before its blur followed the photo. --twice-save <path without an ending>:
// the picture between the passes as .png, and the blur as .safetensors, one value for 8 x 8 pixels.
void check_twice(const Opts& o) {
    if (!o.has("twice")) {
        if (o.has("twice-save")) throw UsageError("--twice-save needs --twice", false);
        return;
    }
    if (o.get("twice") != "photo" && o.get("twice") != "even") throw UsageError("--twice is photo or even", false);
    if (true_size_asked(o) || o.has("ultra") || o.has("scale") || o.has("output-size")) throw UsageError("--twice goes with no other size", false);
}

// The blur before the second pass of 16x. `rgb`: the first result, and then the picture for the second pass; `floats`, where there are any: the same before it was rounded.
void blur_between(const Opts& o, srup_engine* eng, const Prepared& p, std::vector<uint8_t>& rgb, const std::vector<float>& floats, int W, int H) {
    const srup_image* photo = p.healed ? p.healed.get() : p.img.get();
    const int w = srup_image_width(photo), h = srup_image_height(photo);
    std::vector<float> map(static_cast<size_t>((w + 1) / 2) * ((h + 1) / 2));
    std::vector<uint8_t> out(rgb.size());
    srup_between b;
    srup_between_init(&b);
    b.photo = srup_image_rgb8(photo), b.width = w, b.height = h;
    b.first = rgb.data(), b.rows = H, b.count = H, b.out = out.data(), b.map = map.data();
    if (!floats.empty()) b.first = floats.data(), b.format = SRUP_FORMAT_RGB_F32;
    int32_t device = 0;
    srup_engine_memory dm{};
    dm.size = sizeof dm;
    if (srup_engine_get_device_memory(eng, 0, &device, &dm) != SRUP_OK) device = 0;
    srup_app::SoftCard card;
    Stopwatch sw;
    (void)card.Open(device, card.Releases());
    const double opened = sw.seconds();
    bool by_processor = false;
    if (const srup_app::EngineError e = card.Between(b, g_ctrl_c, by_processor); !e.Ok()) throw ApiFailure("the blur between the passes: " + e.message, e.status);
    std::printf("blur between the passes: %.0f ms%s, and %.0f ms to open the card\n", (sw.seconds() - opened) * 1e3, by_processor ? " on the processor" : "", opened * 1e3);
    rgb.swap(out);
    if (!o.has("twice-save")) return;
    SafeTensorsWriter st;
    st.add_f32("blur", {(h + 1) / 2, (w + 1) / 2}, map);
    st.write(upath(o.get("twice-save") + ".safetensors"));
    const std::wstring path = upath(o.get("twice-save") + ".png").wstring();
    srup_image_write_options po;
    srup_image_write_options_init(&po);
    po.path = path.c_str(), po.width = W, po.height = H, po.format = SRUP_FORMAT_RGB8, po.pixels = rgb.data(), po.stride = static_cast<size_t>(W) * 3, po.flags = SRUP_WRITE_OVERWRITE;
    api_check(srup_image_write(&po), "write");
}

// --true-size: the job of the second pass, made of the first one's finished result, as 16x is in the application (src/app/TwoPasses.cpp), with values of
// its own; and --twice, 16x itself. Small faces are rebuilt in the first result, which the second pass is to see.
JobOwner second_pass(const Opts& o, srup_engine* eng, const Prepared& p, int32_t tile_pipeline, std::string& small_faces, size_t& faces_rebuilt, double& faces_s) {
    srup_app::TrueSizePlan plan;
    if (p.sized) plan = p.sized->plan;
    else plan.second = 4, plan.blur = 1.0, plan.timestep = 0.134f;  // src/app/TwoPasses.h
    const bool follows = p.twice == "photo";
    Stopwatch whole;
    srup_job* first = p.job.get();
    srup_grid g{};
    g.size = sizeof g;
    api_check(srup_job_get_grid(first, &g), "grid");
    const int W = g.output_width, H = g.output_height;
    std::vector<uint8_t> rgb(static_cast<size_t>(3) * H * W);
    srup_blend_options bo;
    srup_blend_options_init(&bo);
    bo.mode = SRUP_BLEND_FINAL;
    if (p.remade || o.has("small-faces")) {
        srup_app::FloatImage f{W, H, std::vector<float>(rgb.size())};
        bo.format = SRUP_FORMAT_RGB_F32, bo.pixels = f.px.data(), bo.stride = static_cast<size_t>(W) * 12;
        api_check(srup_job_blend(first, &bo, g_ctrl_c), "blend of the first pass");
        if (o.has("small-faces")) {
            Stopwatch sf;
            api_check(rebuild_small_faces(small_faces_job(o, eng, first, p, tile_pipeline, g_ctrl_c), f.px, W, H, small_faces, faces_rebuilt), "small faces");
            faces_s = sf.seconds();
        }
        if (!p.sized && !p.remade)  // (the application goes on in floats with an edited photo only)
            for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = to_u8(f.px[i]);
        if (follows) blur_between(o, eng, p, rgb, p.remade ? f.px : std::vector<float>{}, W, H);
        else if (!p.sized && !p.remade) rgb = srup_app::BlurRgb8(rgb, W, H, plan.blur);
        else if (plan.blur > 0) srup_app::BlurRows(f, 0, H, 0, H, plan.blur, rgb);
        else
            for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = to_u8(f.px[i]);
    } else {
        bo.format = SRUP_FORMAT_RGB8, bo.pixels = rgb.data(), bo.stride = static_cast<size_t>(W) * 3;
        api_check(srup_job_blend(first, &bo, g_ctrl_c), "blend of the first pass");
        if (follows) blur_between(o, eng, p, rgb, {}, W, H);
        else if (plan.blur > 0) rgb = srup_app::BlurRgb8(rgb, W, H, plan.blur);
    }
    srup_image* img = nullptr;
    api_check(srup_image_from_pixels(W, H, SRUP_FORMAT_RGB8, rgb.data(), static_cast<size_t>(W) * 3, &img), "the first result");
    const std::unique_ptr<srup_image, void (*)(srup_image*)> owner(img, srup_image_destroy);
    srup_job_settings js{};
    js.size = sizeof js;
    api_check(srup_job_get_settings(first, &js), "settings");
    js.scale = plan.second;
    js.creativity = 0;
    js.upscale_adapter[0] = 0;  // a painted photo has its colors by now
    js.timestep = o.has("true-size-t") ? plan.timestep : baked_or_none(o, plan.timestep);
    srup_job* job = nullptr;
    api_check(srup_job_create(img, &js, &job), "job of the second pass");
    if (!p.sized) std::printf("between the passes: %.0f ms\n", (whole.seconds() - faces_s) * 1e3), std::fflush(stdout);
    return {job, srup_job_destroy};
}

// --ultra: the job of its last pass (src/app/Ultra.h), made of what the passes before have finished: `last`.
JobOwner ultra_pass(const Prepared& p, srup_job* last) {
    srup_grid g{};
    g.size = sizeof g;
    api_check(srup_job_get_grid(last, &g), "grid");
    const int W = g.output_width, H = g.output_height;
    std::vector<uint8_t> rgb(static_cast<size_t>(3) * H * W);
    srup_blend_options bo;
    srup_blend_options_init(&bo);
    bo.mode = SRUP_BLEND_FINAL;
    bo.format = SRUP_FORMAT_RGB8, bo.pixels = rgb.data(), bo.stride = static_cast<size_t>(W) * 3;
    api_check(srup_job_blend(last, &bo, g_ctrl_c), "blend before the last pass");
    srup_image* img = nullptr;
    api_check(srup_image_from_pixels(W, H, SRUP_FORMAT_RGB8, rgb.data(), static_cast<size_t>(W) * 3, &img), "the result before the last pass");
    std::vector<uint8_t>().swap(rgb);
    const std::unique_ptr<srup_image, void (*)(srup_image*)> owner(img, srup_image_destroy);
    srup_job_settings js{};
    js.size = sizeof js;
    api_check(srup_job_get_settings(last, &js), "settings");
    js.scale = 1, js.creativity = 0, js.gentle = 0, js.upscale_adapter[0] = 0, js.tiling = SRUP_TILING_AREA;
    js.timestep = srup_app::UltraTimestep(&srup_get_timesteps);
    const srup_app::UltraPlan plan = ultra_plan(p);
    srup_job* job = nullptr;
    api_check(srup_job_create_finer(img, &js, static_cast<int32_t>(plan.result.w), static_cast<int32_t>(plan.result.h), plan.shrink, &job), "job of the last pass");
    return {job, srup_job_destroy};
}

// The result of --true-size made smaller, in float all the way.
void reduce_result(std::vector<float>& rgb, int& W, int& H, srup_app::PixelSize to) {
    std::vector<uint16_t> deep(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) deep[i] = static_cast<uint16_t>(std::min(std::max(rgb[i], 0.0f), 1.0f) * 65535.0f + 0.5f);
    rgb = srup_app::ResizeRgbF(deep.data(), W, H, {0, 0, static_cast<double>(W), static_cast<double>(H)}, static_cast<int32_t>(to.w), static_cast<int32_t>(to.h)).px;
    W = static_cast<int>(to.w), H = static_cast<int>(to.h);
}

// For the record: how much of the photo was kept, who said so, and the chain, so that the result can be made again.
std::string true_size_json(const TrueSizeRun& t, const srup_job* first, const srup_job* last) {
    srup_job_settings a{}, b{};
    a.size = b.size = sizeof a;
    api_check(srup_job_get_settings(first, &a), "settings"), api_check(srup_job_get_settings(last, &b), "settings");
    return srup_app::TrueSizeJson(t.plan, t.measure, t.scale, t.by_hand > 0, {a.timestep, a.creativity, a.tiling, a.upscale_adapter}, b.timestep);
}

// The tiles of one prepared picture; finish_picture makes the file of them. With --colorize,
// `chroma` holds the colour predicted before the engine loaded, or `colorize_now` predicts it after the run.
UpscaleResult upscale_picture(const Opts& o, srup_engine* eng, bool auto_tiling, Prepared& p, SourceChroma& chroma,
                              const std::function<void()>& colorize_now) {
    UpscaleResult r;
    srup_image* img = p.img.get();
    {  // fitted tiles: the engine may take the whole picture at once instead (Flash, by the card's total memory)
        srup_job_settings js{};
        js.size = sizeof js;
        api_check(srup_job_get_settings(p.job.get(), &js), "settings");
        srup_grid g0{};
        g0.size = sizeof g0;
        api_check(srup_job_get_grid(p.job.get(), &g0), "grid");
        srup_tiling plan = js.tiling;
        if (auto_tiling)
            api_check(srup_engine_choose_tiling(eng, g0.width, g0.height, g0.scale, js.tiling, &plan), "tiling");
        if (plan != js.tiling) {
            js.tiling = plan;
            srup_job* whole = nullptr;
            api_check(srup_job_create(p.healed ? p.healed.get() : img, &js, &whole), "job");
            p.job.reset(whole);
        }
        r.whole = plan == SRUP_TILING_WHOLE;
    }
    srup_job* job = p.job.get();
    Stopwatch sw;
    api_check(srup_engine_reset_peak(eng), "reset peak");
    srup_run_options ro;
    srup_run_options_init(&ro);
    ro.tile_pipeline = tile_pipeline_opt(o);
    ro.user = &r.tt;
    ro.on_tile = [](void* user, srup_job*, const srup_tile_result* t) {
        auto* tt = static_cast<TileTotals*>(user);
        tt->bicubic += t->bicubic_ms, tt->encode += t->encode_ms, tt->predict += t->predict_ms, tt->decode += t->decode_ms;
        ++tt->tiles;
        auto& d = tt->per_device[t->device];
        ++d.first;
        d.second += t->bicubic_ms + t->encode_ms + t->predict_ms + t->decode_ms;
    };
    api_check(srup_engine_run(eng, job, &ro, g_ctrl_c), "run");
    r.t_tiles = sw.seconds();
    if (o.has("colorize") && o.has("colorize-after-run")) colorize_now();
    if (chroma.kept) {  // the application's other order: predicted before the upscaler loaded, the model kept loaded
        srup_colorize_options co;
        srup_colorize_options_init(&co);
        co.tone = chroma.tone;
        co.local = local_option(o, "colorize-local");
        co.local_batch = local_batch_option(o, "colorize-local-batch");
        std::vector<float> again(chroma.ab.size());
        Stopwatch sk;
        api_check(srup_colorize_predict(chroma.kept.get(), img, &co, again.data(), again.size()), "colorize");
        srup_colorize_last l{};
        l.size = sizeof l;
        api_check(srup_colorize_get_last(chroma.kept.get(), &l), "colorize");
        std::printf("colorize again, the model kept loaded, after the upscale: %.1f ms; %s\n", sk.seconds() * 1e3,
                    local_pass_text(l).c_str());
    }
    if (!p.twice.empty() || (p.sized && p.sized->plan.second)) {
        r.second = second_pass(o, eng, p, ro.tile_pipeline, r.small_faces, r.faces_rebuilt, r.t_small_faces);
        sw = Stopwatch();
        api_check(srup_engine_run(eng, r.second.get(), &ro, g_ctrl_c), "run of the second pass");
        r.t_tiles += sw.seconds();
        srup_job_settings js{};
        js.size = sizeof js;
        api_check(srup_job_get_settings(r.second.get(), &js), "settings");
        r.second_t = js.timestep > 0 ? js.timestep : creativity_timesteps(js.scale).at(js.creativity);
    }
    if (p.ultra) {
        r.ultra = ultra_pass(p, r.last(p));
        sw = Stopwatch();
        api_check(srup_engine_run(eng, r.ultra.get(), &ro, g_ctrl_c), "run of the last pass");
        r.t_tiles += sw.seconds();
    }
    r.mem.size = sizeof r.mem;
    api_check(srup_engine_get_memory(eng, &r.mem), "memory");
    return r;
}

// What comes after the tiles of upscale_picture: the blend, the parameter record and the file `out`.
// `tone`: the adapter the picture was healed with (heal_prepared), for the record; `restore`: the fields that are laid on the
// result. Empty without --tone, --restore.
void finish_picture(const Opts& o, srup_engine* eng, Prepared& p, UpscaleResult& r, const std::string& in, const std::string& out,
                    const OutputType& out_type, SourceChroma& chroma, const PhotoAdapter& tone, const PhotoAdapter& restore,
                    srup_cancel* cancel) {
    srup_job* const job = r.last(p);
    const bool ultra = r.ultra != nullptr;
    srup_grid g{};
    g.size = sizeof g;
    api_check(srup_job_get_grid(job, &g), "grid");
    int H = g.output_height, W = g.output_width;
    Stopwatch sw;
    RgbImage res;
    res.rgb.resize(static_cast<size_t>(3) * H * W);
    srup_blend_options bo;
    srup_blend_options_init(&bo);
    bo.mode = SRUP_BLEND_FINAL;
    std::vector<float> fres;  // with --restore, --colorize or --small-faces: the result in float, then rounded to 8 bits
    const bool colors = o.has("colorize") || restore.changes();  // with 0 asked for: the plain upscale, byte for byte
    const bool reduced = p.sized && p.sized->plan.result != srup_app::PixelSize{static_cast<uint32_t>(W), static_cast<uint32_t>(H)};
    const bool last = p.saved.w && p.saved != (reduced ? p.sized->plan.result : srup_app::PixelSize{static_cast<uint32_t>(W), static_cast<uint32_t>(H)});  // --output-size
    const bool in_float = colors || o.has("small-faces") || reduced || last || ultra;
    if (in_float) {
        fres.resize(static_cast<size_t>(3) * H * W);
        bo.format = SRUP_FORMAT_RGB_F32;
        bo.pixels = fres.data();
        bo.stride = static_cast<size_t>(W) * 12;
        api_check(srup_job_blend(job, &bo, cancel), "blend");
        if (o.has("small-faces") && !r.second && !srup_app::FacesAt(g.scale)) std::printf("small faces: not at 1x\n");  // (True size leaves this photo as it is)
        else if (o.has("small-faces") && !r.second) {  // before all that is done to the upscale
            Stopwatch sf;
            api_check(rebuild_small_faces(small_faces_job(o, eng, job, p, tile_pipeline_opt(o), cancel), fres, W, H, r.small_faces, r.faces_rebuilt), "small faces");
            r.t_small_faces = sf.seconds();
        }
        if (reduced && !last && !ultra) reduce_result(fres, W, H, p.sized->plan.result), res.rgb.resize(fres.size());
        if (chroma.adapter && !chroma.painted) predict_adapter_chroma(chroma, eng, o.get("colorize"), adapter_vae_option(o), g.tiling, fres, W, H);
        if (restore.given()) {
            Stopwatch sa;
            lay_photo_adapter(restore, fres, W, H);
            r.t_restore_apply = sa.seconds();
        }
        if (chroma.painted) {  // the colours are there: the contrast that goes with them, and how strong they are
            Stopwatch sa;
            const srup_restore_curve* curve = chroma.curve.points ? &chroma.curve : nullptr;
            if (chroma.draws()) {
                srup_paint_tones_options po;
                srup_paint_tones_options_init(&po);
                po.contrast = chroma.contrast, po.painted = 1;
                api_check(srup_paint_tones(&chroma.info, chroma.first_ab.data(), chroma.first_w, chroma.first_h, curve, &po, fres.data(), W, H), "contrast");
                curve = nullptr;
            }
            api_check(srup_contrast_apply(curve, curve ? chroma.contrast : 0.0f, chroma.strength, fres.data(), W, H), "colour strength");
            if (!chroma.grain.empty()) {
                srup_grain_options go;
                srup_grain_options_init(&go);
                go.amount = chroma.film_grain;
                api_check(srup_grain_apply(chroma.grain.data(), chroma.grain_w, chroma.grain_h, &go, fres.data(), W, H), "film grain");
            }
            r.t_colorize_apply = sa.seconds();
        } else if (o.has("colorize")) {
            Stopwatch sa;
            srup_colorize_apply_options ao;
            srup_colorize_apply_options_init(&ao);
            ao.strength = chroma.strength;
            if (chroma.guided()) ao.curve = &chroma.curve, ao.contrast = chroma.contrast;
            api_check(srup_colorize_apply(chroma.ab.data(), chroma.aw, chroma.ah, &ao, fres.data(), W, H),
                      "colorize apply");
            r.t_colorize_apply = sa.seconds();
        }
        r.made_W = W, r.made_H = H;
        if (!ultra) {
        const bool plain = last && !colors && !p.sized;  // made smaller from 8 bits, as the app does it
        if (last && !plain) reduce_result(fres, W, H, p.saved), res.rgb.resize(fres.size());  // after all that is done to the upscale
        if ((colors || reduced || last) && !plain)
            for (size_t i = 0; i < fres.size(); ++i)
                res.rgb[i] = static_cast<uint8_t>(std::min(std::max(fres[i] * 255.0f + 0.5f, 0.0f), 255.0f));
        else  // as the engine makes them, so that every pixel beside the rebuilt faces is what it is without them
            for (size_t i = 0; i < fres.size(); ++i) res.rgb[i] = to_u8(fres[i]);
        if (plain) {
            res.rgb = srup_app::ResizeRgb8(res.rgb.data(), W, H, {0, 0, static_cast<double>(W), static_cast<double>(H)}, static_cast<int32_t>(p.saved.w), static_cast<int32_t>(p.saved.h));
            W = static_cast<int>(p.saved.w), H = static_cast<int>(p.saved.h);
        }
        }
    } else {
        bo.format = SRUP_FORMAT_RGB8;
        bo.pixels = res.rgb.data();
        bo.stride = static_cast<size_t>(W) * 3;
        api_check(srup_job_blend(job, &bo, cancel), "blend");
    }
    std::vector<float> grain;  // of --ultra
    const auto sharpened = [&](const srup_app::PostOptions& post) {  // the last steps, in the application's order: Sharpen, the grain, the size, from 8 bits
        srup_app::FloatImage picture{g.output_width, g.output_height, fres};
        srup_app::ApplyOperations(post, picture, {});
        srup_app::LayGrain(picture, grain);
        res.rgb.resize(picture.px.size());
        for (size_t i = 0; i < picture.px.size(); ++i)
            res.rgb[i] = colors ? static_cast<uint8_t>(std::min(std::max(picture.px[i] * 255.0f + 0.5f, 0.0f), 255.0f)) : to_u8(picture.px[i]);
        const srup_app::PixelSize to = last ? p.saved : reduced ? p.sized->plan.result : srup_app::PixelSize{static_cast<uint32_t>(picture.w), static_cast<uint32_t>(picture.h)};
        W = static_cast<int>(to.w), H = static_cast<int>(to.h);
        if (W != picture.w || H != picture.h)
            res.rgb = srup_app::ResizeRgb8(res.rgb.data(), picture.w, picture.h, {0, 0, static_cast<double>(picture.w), static_cast<double>(picture.h)}, W, H);
    };
    if (ultra) {
        grain.resize(fres.size());
        bo.layer = SRUP_LAYER_GRAIN, bo.pixels = grain.data();
        api_check(srup_job_blend(job, &bo, cancel), "grain");
        sharpened({});
    }
    r.t_blend = sw.seconds() - (r.second || ultra ? 0 : r.t_small_faces);  // (they have a line of their own)
    r.W = res.width = W, r.H = res.height = H;
    if (!last) r.made_W = W, r.made_H = H;
    sw = Stopwatch();
    const auto write_file = [&](const std::string& to, const std::string& sharpen) {  // with the parameter record unless --no-record
        srup_record* rec = nullptr;
        if (!o.has("no-record")) {
            srup_record_extra x;
            srup_record_extra_init(&x);
            x.app_version = srup_engine_version();
            x.source_name = in.c_str();  // the engine keeps the file name only
            x.source_sha256 = srup_image_sha256(p.file());
            if (p.sized) x.source_width = p.sized->W, x.source_height = p.sized->H;
            std::string options;  // these are not part of the upscale: the record names them as options
            const char* healed = tone.given() ? ", \"after_tone\": true" : "";
            if (chroma.painted) {
                char buf[256], grain[48] = "";
                std::snprintf(buf, sizeof buf, "\"strength\": %.3g, \"recipe\": \"%s\", \"recipe_version\": %d, \"before_upscale\": true, \"contrast\": %.3g",
                              chroma.strength, chroma.info.recipe, chroma.info.recipe_version, chroma.curve.points ? chroma.contrast : 0.0f);
                if (!chroma.grain.empty()) std::snprintf(grain, sizeof grain, ", \"film_grain\": %.3g", chroma.film_grain);
                options = "\"colorize\": {\"model\": \"" + json_escape(chroma.info.id) + "\", " + buf + grain + healed + ", \"sha256\": \"" +
                          file_sha256(o.get("colorize")) + "\"}";
            } else if (chroma.adapter) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "\"strength\": %.3g, \"recipe\": \"%s\", \"recipe_version\": %d, \"tiles\": %d",
                              chroma.strength, chroma.info.recipe, chroma.info.recipe_version, chroma.tiles);
                char contrast[48] = "";
                if (chroma.guided()) std::snprintf(contrast, sizeof contrast, ", \"contrast\": %.3g", chroma.contrast);
                options = "\"colorize\": {\"model\": \"" + json_escape(chroma.model_id) + "\", " + buf + contrast + healed + ", \"sha256\": \"" +
                          file_sha256(o.get("colorize")) + "\"}";
            } else if (o.has("colorize")) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "\"strength\": %.3g, \"tone\": %.3g, \"local\": %d", chroma.strength,
                              chroma.tone, chroma.local ? 1 : 0);
                std::string local;
                if (chroma.local) local = ", \"local_batch\": " + std::to_string(chroma.last.local_batch);
                if (chroma.last.local_fallback) local = ", \"local_skipped\": \"memory\"";
                options = "\"colorize\": {\"model\": \"" + json_escape(chroma.model_id) + "\", " + buf + local + healed + "}";
            }
            if (restore.given()) options = photo_adapter_json(restore, tone.given());
            if (tone.given()) options = photo_adapter_json(tone) + (options.empty() ? "" : ", ") + options;
            if (o.has("red-eye")) options = "\"red_eye\": " + srup_app::RedEyeJson(p.eyes.size()) + (options.empty() ? "" : ", ") + options;
            if (!r.small_faces.empty()) options = "\"small_faces\": " + r.small_faces + (options.empty() ? "" : ", ") + options;
            if (p.ultra) {
                srup_job_settings a{};
                a.size = sizeof a;
                api_check(srup_job_get_settings(p.job.get(), &a), "settings");
                options = srup_app::UltraJson(ultra_plan(p), p.ultra, p.sized ? p.sized->plan : srup_app::TrueSizePlan{}, {a.timestep, a.creativity, a.tiling, a.upscale_adapter}) +
                          (options.empty() ? "" : ", ") + options;
            }
            if (!p.twice.empty()) {
                srup_job_settings a{};
                a.size = sizeof a;
                api_check(srup_job_get_settings(p.job.get(), &a), "settings");
                options = "\"first_pass\": {\"scale\": 4, \"creativity\": " + std::to_string(a.creativity) + ", \"blur\": 1" + (p.twice == "photo" ? ", \"blur_follows_photo\": true" : "") + "}" +
                          (options.empty() ? "" : ", ") + options;
            }
            if (p.sized) options = true_size_json(*p.sized, p.job.get(), r.second ? r.second.get() : p.job.get()) + (options.empty() ? "" : ", ") + options;
            std::string size = srup_app::OutputSizeJson(p.output, {static_cast<uint32_t>(W), static_cast<uint32_t>(H)});
            if (p.output.mode == srup_app::OutputMode::Original) size = "\"resize_back\": {\"width\": " + std::to_string(W) + ", \"height\": " + std::to_string(H) + "}";
            if (!size.empty()) options += (options.empty() ? "" : ", ") + size;
            if (!sharpen.empty()) options += (options.empty() ? "" : ", ") + sharpen;
            if (!options.empty()) {
                options = "{" + options + "}";
                x.options_json = options.c_str();
            }
            api_check(srup_job_record(job, &x, &rec), "record");
        }
        std::unique_ptr<srup_record, void (*)(srup_record*)> rec_owner(rec, srup_record_destroy);
        const std::wstring out_path = upath(to).wstring();
        srup_image_write_options po;
        srup_image_write_options_init(&po);
        po.path = out_path.c_str();
        po.file_type = out_type.type;
        po.jpeg_quality = out_type.quality;
        po.width = W;
        po.height = H;
        po.format = SRUP_FORMAT_RGB8;
        po.pixels = res.rgb.data();
        po.stride = static_cast<size_t>(W) * 3;
        po.record = rec;
        po.flags = SRUP_WRITE_OVERWRITE;
        if (o.has("metadata")) po.metadata_source = p.file();  // the source's EXIF and XMP (and a PNG's text)
        // What AI did to it, as the application says it: in every file, also in one that is to have no record and no metadata. The photo's own word is
        // asked for even when nothing of it is copied.
        srup_app::AiParts ai;
        ai.faces = r.faces_rebuilt;
        ai.drawnAnew = chroma.painted && chroma.draws();
        po.ai_use = srup_app::AiUseOf(ai);
        po.ai_use_source = p.file();
        api_check(srup_image_write(&po), "write");
    };
    const std::vector<SharpenEntry> entries = sharpen_entries(o);
    if (entries.empty()) write_file(out, "");
    for (const SharpenEntry& e : entries) {
        const size_t dot = out.find_last_of('.');
        const std::string to = out.substr(0, dot) + "_" + e.name + out.substr(dot);
        Stopwatch ss;
        sharpened(e.post);
        std::printf("sharpen %s: %.2f s -> %s\n", e.name.c_str(), ss.seconds(), to.c_str());
        write_file(to, e.json);
    }
    if (o.has("out-tensor")) {
        std::vector<float> f(static_cast<size_t>(3) * H * W);
        if (in_float) {
            if (ultra)  // (before Sharpen and the size of the file)
                for (size_t i = 0; i < fres.size(); ++i) fres[i] += grain[i];
            if (ultra) W = g.output_width, H = g.output_height;
            f = fres;
            cut_colors(f);
        } else {
            bo.format = SRUP_FORMAT_RGB_F32;
            bo.pixels = f.data();
            bo.stride = static_cast<size_t>(W) * 12;
            api_check(srup_job_blend(job, &bo, nullptr), "blend");
        }
        std::vector<float> planar(f.size());
        const size_t n = static_cast<size_t>(H) * W;
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) planar[c * n + i] = f[i * 3 + c];
        SafeTensorsWriter w;
        w.add_f32("image", {1, 3, H, W}, planar);
        w.write(upath(o.get("out-tensor")));
    }
    r.t_save = sw.seconds();
}

// The single-picture report: sizes, the time of each step, per tile, and GPU memory.
void print_upscale_report(const Opts& o, const UpscaleSetup& s, const Prepared& p, const LoadedEngine& le,
                          const UpscaleResult& r, const SourceChroma& chroma, double total_s) {
    const srup_job_settings& js = s.js;
    const TileTotals& tt = r.tt;
    const float t = js.timestep > 0 ? js.timestep : (p.gentle ? gentle_timesteps(js.scale) : creativity_timesteps(js.scale)).at(js.creativity);
    if (p.sized) {
        std::string second;
        if (const auto& plan = p.sized->plan; plan.second) second = ", then x" + std::to_string(plan.second) + " (blur " + short_number(plan.blur) + ", t=" + short_number(r.second_t) + ")";
        std::printf("%dx%d reduced to %dx%d, x4 at t=%f%s%s -> %dx%d, %d tiles\n", p.sized->W, p.sized->H, p.W0, p.H0, t, second.c_str(), p.ultra ? ", Ultra" : "", r.made_W, r.made_H, tt.tiles);
    } else if (p.ultra)
        std::printf("%dx%d -> %dx%d, x4 at t=%f, Ultra, %d tiles\n", p.W0, p.H0, r.made_W, r.made_H, t, tt.tiles);
    else if (r.whole)
        std::printf("%dx%d -> %dx%d, x%d, t=%f, the whole picture at once\n", p.W0, p.H0, r.made_W, r.made_H, js.scale, t);
    else
        std::printf("%dx%d -> %dx%d, x%d, t=%f, %d tiles\n", p.W0, p.H0, r.made_W, r.made_H, js.scale, t, tt.tiles);
    if (p.saved.w) std::printf("saved at %dx%d%s\n", r.W, r.H, p.smaller ? ": smaller than asked for, a result is never enlarged" : "");
    std::printf("time: read %.2f s, load models %.2f s, tiles %.2f s (bicubic %.2f, encode %.2f, predict %.2f, decode %.2f), "
                "blend %.2f s, write %.2f s, total %.2f s\n",
                p.t_load, le.t_load, r.t_tiles, tt.bicubic / 1e3, tt.encode / 1e3, tt.predict / 1e3,
                tt.decode / 1e3, r.t_blend, r.t_save, total_s);
    if (o.has("colorize") && !chroma.adapter)
        std::printf("colorize: prediction %.1f ms, apply to %dx%d %.1f ms (in the blend time), strength %.2f, tone %.2f\n",
                    chroma.predict_s * 1e3, r.W, r.H, r.t_colorize_apply * 1e3, chroma.strength, chroma.tone);
    if (o.has("restore")) std::printf("restore: laid on %dx%d in %.1f ms (in the blend time)\n", r.W, r.H, r.t_restore_apply * 1e3);
    if (tt.tiles > 0)
        std::printf("per tile: %.3f s (encode %.0f ms, predict %.0f ms, decode %.0f ms)\n", r.t_tiles / tt.tiles,
                    tt.encode / tt.tiles, tt.predict / tt.tiles, tt.decode / tt.tiles);
    const double gib = 1073741824.0;
    const srup_engine_memory& mem = r.mem;
    if (s.gpus.size() > 1) {  // each device: its tiles and its own time per tile; the tiles' wall time
        srup_engine* eng = le.eng.get();
        int32_t slots = 0;
        api_check(srup_engine_get_device_count(eng, &slots), "device count");
        for (int32_t slot = 0; slot < slots; ++slot) {
            int32_t dev = -1;
            srup_engine_memory dm{};
            dm.size = sizeof dm;
            api_check(srup_engine_get_device_memory(eng, slot, &dev, &dm), "device memory");
            const auto it = tt.per_device.find(dev);
            const int n = it == tt.per_device.end() ? 0 : it->second.first;
            const double ms = it == tt.per_device.end() ? 0.0 : it->second.second;
            std::printf("GPU %d: %d tiles, %.3f s per tile, engine peak %.2f GiB = weights and tables %.2f + scratch "
                        "%.2f; device in use %.2f GiB\n",
                        dev, n, n ? ms / 1e3 / n : 0.0, dm.peak / gib, dm.weights / gib,
                        (dm.peak - std::min(dm.peak, dm.weights)) / gib, (dm.device_total - dm.device_free) / gib);
        }
        std::printf("tiles wall time %.2f s on %zu GPUs\n", r.t_tiles, s.gpus.size());
        std::printf("VRAM, summed over the %zu GPUs: engine peaks %.2f GiB = weights and tables %.2f + scratch %.2f; "
                    "devices in use %.2f GiB (all processes, CUDA contexts included)\n",
                    s.gpus.size(), mem.peak / gib, mem.weights / gib, (mem.peak - std::min(mem.peak, mem.weights)) / gib,
                    (mem.device_total - mem.device_free) / gib);
    } else {
        std::printf("VRAM: engine peak %.2f GiB = weights and tables %.2f + scratch %.2f; device in use %.2f GiB "
                    "(all processes, CUDA context included)\n",
                    mem.peak / gib, mem.weights / gib, (mem.peak - std::min(mem.peak, mem.weights)) / gib,
                    (mem.device_total - mem.device_free) / gib);
    }
}

// ---- upscale --out-dir: several pictures with the models loaded once ----

// The lower-case extensions (".jpg") of every image decoder installed in Windows Imaging Component: the types a folder
// is scanned for, as the application does (ImageInfo.cpp).
std::set<std::wstring> decodable_extensions() {
    std::set<std::wstring> set;
    const HRESULT ci = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    {
        IWICImagingFactory* factory = nullptr;
        IEnumUnknown* en = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) &&
            SUCCEEDED(factory->CreateComponentEnumerator(WICDecoder, WICComponentEnumerateDefault, &en))) {
            IUnknown* unk = nullptr;
            ULONG got = 0;
            while (en->Next(1, &unk, &got) == S_OK && got == 1) {
                IWICBitmapCodecInfo* info = nullptr;
                UINT len = 0;
                if (SUCCEEDED(unk->QueryInterface(IID_PPV_ARGS(&info))) &&
                    SUCCEEDED(info->GetFileExtensions(0, nullptr, &len)) && len > 0) {
                    std::wstring list(len, L'\0');
                    if (SUCCEEDED(info->GetFileExtensions(len, list.data(), &len))) {
                        list.resize(wcsnlen(list.c_str(), list.size()));
                        size_t start = 0;
                        while (start < list.size()) {
                            const size_t comma = list.find(L',', start);
                            std::wstring e = list.substr(start, comma == std::wstring::npos ? std::wstring::npos : comma - start);
                            start = comma == std::wstring::npos ? list.size() : comma + 1;
                            if (e.empty()) continue;
                            if (e[0] != L'.') e.insert(e.begin(), L'.');
                            set.insert(srup_app::LowerInvariant(e));
                        }
                    }
                }
                if (info) info->Release();
                unk->Release();
            }
        }
        if (en) en->Release();
        if (factory) factory->Release();
    }
    if (SUCCEEDED(ci)) CoUninitialize();
    return set;
}

// A path as a key for comparing paths: absolute, normalised, lower case.
std::wstring path_key(const fs::path& p) {
    std::error_code ec;
    fs::path a = fs::absolute(p, ec);
    if (ec) a = p;
    a = a.lexically_normal();
    a.make_preferred();
    std::wstring s = a.wstring();
    while (s.size() > 3 && (s.back() == L'\\' || s.back() == L'/')) s.pop_back();
    return srup_app::LowerInvariant(s);
}

struct BatchItem {
    fs::path in;
    fs::path rel;  // the subfolder of a scanned folder it was found in ("" at the top)
    fs::path out;
};

struct BatchPlan {
    std::vector<BatchItem> items;
    int earlier_results = 0;    // files named like a result, found in folders: not sources
    int unscanned_folders = 0;  // subfolders left out without --recursive
};

// Files of a folder first, then its subfolders (with --recursive), each in natural (Explorer) order, as the
// application scans; reparse points (junctions, links) are not followed, and neither the output folder nor a tree
// copy beside its source ("photos_upscaled" next to "photos") is scanned.
void scan_folder(const fs::path& dir, const fs::path& rel, bool recursive, const std::set<std::wstring>& extensions,
                 const std::wstring& suffix, const std::wstring& out_key, BatchPlan& plan) {
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileExW((dir / L"*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr,
                                FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) {
        const std::string why = "cannot read the folder " + utf8_from_wide(dir.wstring());
        if (rel.empty()) throw std::runtime_error(why);  // a folder given on the command line
        std::fprintf(stderr, "note: %s; it is left out\n", why.c_str());
        return;
    }
    std::vector<std::wstring> files, dirs;
    do {
        std::wstring name = fd.cFileName;
        if (name == L"." || name == L"..") continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) dirs.push_back(std::move(name));
        } else {
            files.push_back(std::move(name));
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    const auto natural = [](const std::wstring& a, const std::wstring& b) { return StrCmpLogicalW(a.c_str(), b.c_str()) < 0; };
    std::sort(files.begin(), files.end(), natural);
    std::sort(dirs.begin(), dirs.end(), natural);
    for (const auto& name : files) {
        const size_t dot = name.find_last_of(L'.');
        if (dot == std::wstring::npos || dot == 0 || !extensions.count(srup_app::LowerInvariant(name.substr(dot)))) continue;
        if (srup_app::IsEarlierResultName(name, suffix)) {
            ++plan.earlier_results;
            continue;
        }
        plan.items.push_back({dir / name, rel, {}});
    }
    for (const auto& name : dirs) {
        if (srup_app::IsTreeCopyBeside(name, dirs, suffix) || path_key(dir / name) == out_key) continue;
        if (!recursive) {
            ++plan.unscanned_folders;
            continue;
        }
        scan_folder(dir / name, rel / name, recursive, extensions, suffix, out_key, plan);
    }
}

// True when `out` carries a record of another source file than `in`: a result of a picture with the same stem (photo.png
// beside photo.jpg), or with the same name in another folder, not of this one. A file without a readable record tells
// nothing. in_sha: of the file `in`, read when it is first needed.
bool result_of_another(const fs::path& out, const fs::path& in, std::string& in_sha) {
    srup_record_state st = SRUP_RECORD_NONE;
    srup_record* r = nullptr;
    if (srup_image_read_record(out.c_str(), &st, &r) != SRUP_OK || !r) return false;
    const std::string json = srup_record_json(r);
    srup_record_destroy(r);
    try {
        const Json j = Json::parse(json);
        const Json* source = j.find("source");
        const Json* name = source ? source->find("name") : nullptr;
        if (!name) return false;
        if (_wcsicmp(wide_from_utf8(name->str()).c_str(), in.filename().c_str()) != 0) return true;
        const Json* sha = source->find("sha256");
        if (!sha) return false;
        if (in_sha.empty()) in_sha = file_sha256(utf8_from_wide(in.wstring()));
        return sha->str() != in_sha;
    } catch (const std::exception&) {
        return false;
    }
}

// "1 picture", "3 pictures"
std::string count_text(size_t n, const char* one, const char* many) { return std::to_string(n) + " " + (n == 1 ? one : many); }

std::string duration_text(double s) {
    char buf[48];
    if (s < 60) std::snprintf(buf, sizeof buf, "%.1f s", s);
    else if (s < 3600) std::snprintf(buf, sizeof buf, "%d min %02d s", static_cast<int>(s) / 60, static_cast<int>(s) % 60);
    else std::snprintf(buf, sizeof buf, "%d h %02d min", static_cast<int>(s) / 3600, static_cast<int>(s) / 60 % 60);
    return buf;
}

// Refuses an output that cannot be made (its name or path too long, its folder read-only or gone) before the picture is
// computed: makes the file and removes it again. A file that exists is left as it is; it must be one that can be replaced.
void probe_output(const fs::path& out) {
    const HANDLE h = CreateFileW(out.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    const DWORD e = GetLastError();
    if (h != INVALID_HANDLE_VALUE) {
        CloseHandle(h);
        return;
    }
    if (e != ERROR_FILE_EXISTS && e != ERROR_ALREADY_EXISTS)
        throw std::runtime_error("cannot write " + utf8_from_wide(out.wstring()) + ": " +
                                 std::system_category().message(static_cast<int>(e)));
    const HANDLE old = CreateFileW(out.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    const DWORD why = GetLastError();
    if (old != INVALID_HANDLE_VALUE) CloseHandle(old);
    const DWORD attributes = GetFileAttributesW(out.c_str());
    const bool read_only = attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_READONLY);
    if (old == INVALID_HANDLE_VALUE || read_only)
        throw std::runtime_error("cannot replace " + utf8_from_wide(out.wstring()) + ": " +
                                 (read_only ? "it is read-only" : std::system_category().message(static_cast<int>(why))));
}

// upscale <file or folder> [...] --out-dir <folder>: every picture into the output folder, the models loaded once.
// An existing result is left alone (so a stopped batch continues where it ended) unless --overwrite; a picture that
// fails is reported and the batch goes on; Ctrl+C, a lost GPU or a full disk stops it.
int cmd_upscale_batch(const Opts& o) {
    for (const char* k : {"colorize", "tone", "restore", "out-tensor", "colorize-after-run", "colorize-keep-loaded", "upscale-adapter",
                          "contrast", "grey"})
        if (o.has(k)) throw UsageError(std::string("--") + k + " does not go with --out-dir (it is for one picture)", false);
    if (o.positional.empty()) throw UsageError("upscale --out-dir: give the pictures or folders to upscale");
    std::string type = o.get("type", "png");
    for (auto& ch : type) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    const std::wstring ext = type == "png" ? L".png" : type == "jpg" || type == "jpeg" ? L".jpg" : type == "webp" ? L".webp" : L"";
    if (ext.empty()) throw UsageError("--type takes png, jpg or webp, not \"" + o.get("type") + "\"", false);
    const OutputType out_type = output_type(utf8_from_wide(L"x" + ext), o);  // checks --quality against the type
    const std::wstring given_suffix = wide_from_utf8(o.get("suffix", "upscaled"));
    const std::wstring suffix = srup_app::CleanSuffix(given_suffix);
    if (suffix != given_suffix)
        throw UsageError("--suffix \"" + o.get("suffix") + "\" cannot be part of a file name as it is; \"" +
                             utf8_from_wide(suffix) + "\" can",
                         false);
    const bool recursive = o.has("recursive"), overwrite = o.has("overwrite");
    const fs::path out_dir = upath(o.get("out-dir"));
    const std::wstring out_key = path_key(out_dir);

    // the plan: every picture and its output name, before anything is loaded
    const std::set<std::wstring> extensions = decodable_extensions();
    BatchPlan plan;
    for (const auto& a : o.positional) {
        const fs::path p = upath(a);
        std::error_code ec;
        const auto st = fs::status(p, ec);
        if (fs::is_directory(st)) scan_folder(p, {}, recursive, extensions, suffix, out_key, plan);
        else if (fs::is_regular_file(st)) plan.items.push_back({p, {}, {}});
        else throw UsageError(a + " was not found", false);
    }
    std::set<std::wstring> reserved;  // the inputs, and each output name once
    std::erase_if(plan.items, [&](const BatchItem& it) { return !reserved.insert(path_key(it.in)).second; });  // given twice
    std::vector<BatchItem*> todo;
    int already = 0;
    for (auto& it : plan.items) {
        const fs::path dir = out_dir / it.rel;
        const std::wstring stem = srup_app::ResultStem(it.in.filename().wstring(), suffix);
        std::string in_sha;
        for (int n = 1;; ++n) {
            fs::path out = dir / srup_app::NumberedResultName(stem, n, ext);
            std::error_code ec;
            // the input itself, reached by another path (a junction, a mapped drive), is neither its result nor replaced
            if (fs::exists(out, ec) && (same_file(out, it.in) || (!overwrite && result_of_another(out, it.in, in_sha)))) continue;
            if (reserved.insert(path_key(out)).second) {
                it.out = std::move(out);
                break;
            }
        }
        std::error_code ec;
        if (!overwrite && fs::exists(it.out, ec)) ++already;
        else todo.push_back(&it);
    }
    std::printf("%s: %zu to upscale, %d already there%s", count_text(plan.items.size(), "picture", "pictures").c_str(),
                todo.size(), already, already && !overwrite ? " (--overwrite replaces them)" : "");
    if (plan.earlier_results)
        std::printf("; %s left out", count_text(plan.earlier_results, "earlier result", "earlier results").c_str());
    if (plan.unscanned_folders)
        std::printf("; %s not scanned (--recursive)", count_text(plan.unscanned_folders, "subfolder", "subfolders").c_str());
    std::printf("\n");
    std::fflush(stdout);
    if (plan.items.empty()) throw std::runtime_error("no pictures found");
    if (todo.empty()) return 0;

    api_check(srup_cancel_create(&g_ctrl_c), "cancel token");
    SetConsoleCtrlHandler(on_ctrl_c, TRUE);
    UpscaleSetup s = upscale_setup(o);
    check_small_faces(o, s);
    check_true_size(o);
    check_twice(o);
    check_ultra(o);
    s.gpus = o.has("gpu") ? parse_gpu_list(o.get("gpu")) : std::vector<int>{0};
    {
        std::error_code ec;
        fs::create_directories(out_dir, ec);
        if (!fs::is_directory(out_dir, ec)) throw UsageError("the output folder " + o.get("out-dir") + " cannot be made", false);
    }
    Stopwatch sw_all;
    const LoadedEngine le = load_engine(o, s);
    int done = 0, failed = 0, tiles = 0;
    double tile_s = 0;
    bool stopped = false;
    int unsaved = 0;  // results in a row that were computed and could not be written
    SourceChroma none;
    const PhotoAdapter no_adapter;
    const std::function<void()> no_colorize;
    // Each result is blended and written on another thread while the tiles of the next picture are computed, one at a time.
    // That thread alone counts and reports; `stopped` and the counts are read here only after `saved`.
    std::future<void> saving;
    const auto saved = [&] {
        if (saving.valid()) saving.get();
        return !stopped;
    };
    for (size_t i = 0; i < todo.size(); ++i) {
        const BatchItem& it = *todo[i];
        const std::string in = utf8_from_wide(it.in.wstring()), out = utf8_from_wide(it.out.wstring());
        const std::string name = utf8_from_wide(it.in.filename().wstring());
        char head[48];
        std::snprintf(head, sizeof head, "[%zu/%zu] ", i + 1, todo.size());
        Stopwatch sw;
        const auto p = std::make_shared<Prepared>();
        const auto r = std::make_shared<UpscaleResult>();
        std::exception_ptr error;
        bool large = false;
        try {
            std::error_code ec;
            fs::create_directories(it.out.parent_path(), ec);
            probe_output(it.out);
            srup_job_settings js = s.js;
            std::shared_ptr<TrueSizeRun> sized = look_at_picture(o, s, js, in, name + ": ");
            const int asked = js.scale;
            if ((sized && sized->plan.Active()) || o.has("ultra") || o.has("twice")) js.scale = 4;
            *p = prepare_picture(in, js, out_type, name + ": ", o.has("red-eye"), std::move(sized), o.has("ultra"), asked, s.output);
            p->twice = o.get("twice");
            *r = upscale_picture(o, le.eng.get(), s.auto_tiling, *p, none, no_colorize);
            srup_grid g{};  // of the job that is blended
            g.size = sizeof g;
            api_check(srup_job_get_grid(r->last(*p), &g), "grid");
            // (--ultra blends in float, with its grain beside it: some three times the memory)
            large = static_cast<int64_t>(g.output_width) * g.output_height * (r->ultra ? 3 : 1) > (int64_t{100} << 20);
        } catch (...) {
            error = std::current_exception();
        }
        if (!saved()) break;
        saving = std::async(std::launch::async, [&, in, out, name, head, sw, p, r, error] {
            try {
                if (error) std::rethrow_exception(error);
                // without the token of Ctrl+C: what is computed is saved; but --small-faces has tiles of its own to compute
                finish_picture(o, le.eng.get(), *p, *r, in, out, out_type, none, no_adapter, no_adapter,
                               o.has("small-faces") ? g_ctrl_c : nullptr);
                ++done;
                unsaved = 0;
                tiles += r->tt.tiles;
                tile_s += r->t_tiles;
                std::printf("%s%s -> %s: %dx%d -> %dx%d%s, %s, %.1f s\n", head, name.c_str(), out.c_str(), p->W0, p->H0, r->W,
                            r->H, p->smaller ? " (smaller than asked for)" : "", r->whole ? "whole picture" : count_text(r->tt.tiles, "tile", "tiles").c_str(), sw.seconds());
            } catch (const ApiFailure& e) {
                stopped = e.status == SRUP_CANCELLED || e.status == SRUP_E_DEVICE_LOST;
                if (!stopped) ++failed;
                std::fprintf(stderr, "%s%s: %s: %s\n", head, name.c_str(), stopped ? "stopped" : "failed", e.what());
                if (!error && e.status == SRUP_E_IO && ++unsaved == 2) {
                    stopped = true;
                    std::fprintf(stderr, "two results in a row could not be saved in %s: is the disk full? %s\n",
                                 o.get("out-dir").c_str(),
                                 overwrite ? "The same command starts again from the first picture; without --overwrite it makes only the results that are missing"
                                           : "Run the same command again to go on");
                }
            } catch (const std::exception& e) {
                ++failed;
                std::fprintf(stderr, "%s%s: failed: %s\n", head, name.c_str(), e.what());
            }
            std::fflush(stdout);
        });
        // a failure, which may end the batch, a large result, of which two would need too much memory, and --small-faces, whose
        // tiles need the engine: not side by side
        if ((error || large || o.has("small-faces")) && !saved()) break;
    }
    saved();
    const int not_done = static_cast<int>(todo.size()) - done - failed;
    std::printf("%s: %d upscaled, %d already there, %d failed", stopped ? "stopped" : "done", done, already, failed);
    if (not_done) std::printf(", %d not done", not_done);
    std::printf("; models loaded once in %.1f s; total %s", le.t_load, duration_text(sw_all.seconds()).c_str());
    if (tiles) std::printf("; %.3f s per tile", tile_s / tiles);
    std::printf("\n");
    return failed || stopped ? 1 : 0;
}

// true-size <picture> [...]: how much detail the pictures hold, and what upscale --true-size would do. No graphics card.
int cmd_true_size(const std::vector<std::string>& args) {
    const Opts o = parse_opts("true-size", args, {}, {"scale", "true-size-keep"});
    if (o.positional.empty()) throw UsageError("true-size: give the pictures to measure");
    const int scale = static_cast<int>(int_opt(o, "scale", 4, 1, 4));
    if (scale == 3) throw UsageError("--scale is 1, 2 or 4", false);
    int failed = 0;
    for (const auto& a : o.positional) {
        try {
            size_picture(o, a, scale, utf8_from_wide(upath(a).filename().wstring()) + ": ");
        } catch (const std::exception& e) {
            ++failed;
            std::fprintf(stderr, "%s: %s\n", a.c_str(), e.what());
        }
    }
    return failed ? 1 : 0;
}

// upscale <in> <out.png|.jpg|.webp>: the whole pipeline, through the engine's C interface (as the application uses it)
int cmd_upscale(const std::vector<std::string>& args) {
    Opts o = parse_opts("upscale", args, kUpscaleFlags, kUpscaleValues);
    if (o.has("identity")) {
        for (const char* k : {"colorize", "tone", "restore", "upscale-adapter", "small-faces", "red-eye", "true-size", "true-size-keep", "ultra", "output-size", "output-by"})
            if (o.has(k)) throw UsageError(std::string("--") + k + " does not go with --identity");
        if (o.has("out-dir")) throw UsageError("--out-dir does not go with --identity");
        return cmd_upscale_identity(args);
    }
    refuse_old_options(o);
    if (o.has("ultra") && o.has("small-faces")) {
        std::printf("--ultra redraws small faces itself: --small-faces is left out\n");
        o.named.erase("small-faces");
    }
    if ((o.has("colorize-strength") || o.has("colorize-tone") || o.has("colorize-local")) && !o.has("colorize"))
        throw UsageError("--colorize-strength, --colorize-tone and --colorize-local need --colorize");
    if ((o.has("tone-highlights") || o.has("tone-shadows")) && !o.has("tone"))
        throw UsageError("--tone-highlights and --tone-shadows need --tone");
    if ((o.has("restore-weight") || o.has("keep-tint")) && !o.has("restore"))
        throw UsageError("--restore-weight and --keep-tint need --restore");
    if (o.has("restore") && o.has("colorize")) throw UsageError("--colorize does not go with --restore", false);
    if (o.has("out-dir")) return cmd_upscale_batch(o);
    for (const char* k : {"suffix", "type", "recursive", "overwrite"})
        if (o.has(k)) throw UsageError(std::string("--") + k + " goes with --out-dir (several pictures)");
    if (o.positional.size() != 2)
        throw UsageError("upscale: give <input image> <output image>, or pictures and folders with --out-dir <folder>");
    refuse_to_overwrite_input(o.positional[0], o.positional[1]);
    const OutputType out_type = output_type(o.positional[1], o);  // before any work, so that a wrong name fails at once
    if (const fs::path dir = upath(o.positional[1]).parent_path(); !dir.empty() && !fs::is_directory(dir))
        throw UsageError("the output folder " + o.positional[1].substr(0, o.positional[1].find_last_of("\\/")) +
                             " does not exist",
                         false);
    probe_output(upath(o.positional[1]));
    api_check(srup_cancel_create(&g_ctrl_c), "cancel token");
    SetConsoleCtrlHandler(on_ctrl_c, TRUE);
    UpscaleSetup s = upscale_setup(o);
    check_small_faces(o, s);
    check_true_size(o);
    check_twice(o);
    check_ultra(o);
    Stopwatch sw_all;
    std::shared_ptr<TrueSizeRun> sized = look_at_picture(o, s, s.js, o.positional[0], "");
    const int asked = s.js.scale;
    if ((sized && sized->plan.Active()) || o.has("ultra") || o.has("twice")) s.js.scale = 4;  // of the first pass
    SourceChroma chroma;
    srup_adapter_info tiles;  // --upscale-adapter
    srup_adapter_info_init(&tiles);
    if (o.has("upscale-adapter")) {
        if (!is_adapter(o.get("upscale-adapter"), tiles, SRUP_ADAPTER_UPSCALE))
            throw std::runtime_error(o.get("upscale-adapter") + " cannot be used: " + srup_last_error_message());
        const uint32_t bit = s.js.scale == 1 ? SRUP_SCALE_X1 : s.js.scale == 2 ? SRUP_SCALE_X2 : SRUP_SCALE_X4;
        if (tiles.scales & bit) std::memcpy(s.js.upscale_adapter, tiles.id, sizeof tiles.id);
        else std::printf("note: %s is not made for x%d; the tiles run without it\n", tiles.id, s.js.scale);
    }
    Prepared p = prepare_picture(o.positional[0], s.js, out_type, "", o.has("red-eye"), std::move(sized), o.has("ultra"), asked, s.output);
    p.twice = o.get("twice");
    // --gpu: one device as before (the single `device`), or several (a copy of the models on each)
    s.gpus = o.has("gpu") ? parse_gpu_list(o.get("gpu")) : std::vector<int>{0};
    if (!kOldColor && o.has("colorize") && !is_adapter(o.get("colorize"), chroma.info))
        throw UsageError(o.get("colorize") + " cannot be used: " + srup_last_error_message(), false);
    if (o.has("colorize") && is_adapter(o.get("colorize"), chroma.info)) {
        for (const char* k : {"colorize-tone", "colorize-local", "colorize-local-batch", "colorize-after-run", "colorize-keep-loaded"})
            if (o.has(k)) throw UsageError(std::string("--") + k + " is not for an adapter of the upscaler", false);
        chroma.adapter = true;
        chroma.painted = o.has("upscale-adapter") || chroma.info.kind == SRUP_ADAPTER_PAINT;
        chroma.strength = static_cast<float>(real_opt(o, "colorize-strength", 1.0, 0.0, 2.0));
        chroma.contrast = contrast_option(o);
        chroma.film_grain = static_cast<float>(real_opt(o, "film-grain", 0.0, 0.0, 1.0));
    }
    if (true_size_asked(o) && chroma.draws())
        throw UsageError("--true-size does not go with a signal that draws the photo again (--colorize): they spoil each other", false);
    if (o.has("film-grain") && !(chroma.draws() && chroma.info.numbers[3] > 0))
        throw UsageError("--film-grain needs a signal that makes a photo black-and-white (--colorize)", false);
    if (o.has("upscale-adapter") && !chroma.painted)
        throw UsageError("--upscale-adapter needs an adapter that colours the photo (--colorize)", false);
    if (o.has("contrast") && !(chroma.guided() || (chroma.painted && chroma.info.kind != SRUP_ADAPTER_COLORIZE)))
        throw UsageError("--contrast needs a guided colouriser, or an adapter that paints (--colorize)", false);
    if (o.has("grey") && !o.has("tone") && !(chroma.painted && chroma.info.kind == SRUP_ADAPTER_PAINT))
        throw UsageError("--grey needs --tone, or an adapter that paints (--colorize)");
    PhotoAdapter tone, restore;
    if (o.has("tone")) {
        tone.file = o.get("tone");
        read_photo_adapter(tone, SRUP_ADAPTER_TONE);
        tone.highlights = static_cast<float>(real_opt(o, "tone-highlights", 1.0, 0.0, 2.0));
        tone.shadows = static_cast<float>(real_opt(o, "tone-shadows", 1.0, 0.0, 2.0));
        tone.grey = grey_option(o, p.img.get(), tone.info.form == SRUP_ADAPTER_SIGNAL);
        if (!tone.changes()) tone = PhotoAdapter();  // 0 and 0: as without --tone
    }
    if (o.has("restore")) {
        restore.file = o.get("restore");
        read_photo_adapter(restore, SRUP_ADAPTER_RESTORE);
        restore.weight = static_cast<float>(real_opt(o, "restore-weight", 1.0, 0.0, 1.0));
        restore.keep_tint = static_cast<float>(real_opt(o, "keep-tint", 0.0, 0.0, 1.0));
    }
    // --colorize-after-run (a test of the application's order): the chroma predicted after the upscale, with the
    // upscaler and its working memory still on the card
    std::unique_ptr<srup_image, void (*)(srup_image*)> healed(nullptr, srup_image_destroy);  // --tone: what the colour model sees
    const std::function<void()> colorize_now = [&] {
        chroma = predict_source_chroma(o, healed ? healed.get() : !p.eyes.empty() && p.healed ? p.healed.get() : p.img.get(), s.gpus[0]);
        std::printf("colorize: colour model %s, chroma %dx%d from the source in %.1f ms (load %.2f s); %s\n",
                    chroma.model_id.c_str(), chroma.aw, chroma.ah, chroma.predict_s * 1e3, chroma.load_s,
                    local_pass_text(chroma.last).c_str());
        std::fflush(stdout);
    };
    const bool colorize_source = o.has("colorize") && !chroma.adapter && !o.has("colorize-after-run");
    if (colorize_source && !tone.given()) colorize_now();
    const LoadedEngine le = load_engine(o, s);
    if (s.js.upscale_adapter[0]) {
        Stopwatch sw;
        api_check(srup_engine_set_upscale_adapter(le.eng.get(), upath(o.get("upscale-adapter")).wstring().c_str(), g_ctrl_c), "load the upscale adapter");
        std::printf("upscale adapter: %s (%s), load %.3f s\n", tiles.name, tiles.id, sw.seconds());
    }
    if (tone.given() || restore.given() || chroma.guided() || chroma.painted) {
        std::vector<float> f = float_rgb(p.healed ? p.healed.get() : p.img.get());
        if (tone.given()) {  // what comes after it is made of the photo with its tones recovered in full
            run_photo_adapter(tone, le.eng.get(), adapter_vae_option(o), f, p.W0, p.H0);
            heal_prepared(p, tone, edited_photo(p));
            lay_photo_adapter(tone, 1.0f, 1.0f, f, p.W0, p.H0);
            cut_colors(f);
        }
        if (restore.given()) run_photo_adapter(restore, le.eng.get(), adapter_vae_option(o), f, p.W0, p.H0);
        if (chroma.guided()) {  // told by the photo's colours, then on its upscale without them
            run_guided_first(chroma, le.eng.get(), o.get("colorize"), adapter_vae_option(o), f, p.W0, p.H0);
            std::vector<float> grey = edited_photo(p);
            take_colours_away(grey);
            remake_job(p, std::move(grey));
        }
        if (chroma.painted) {
            const bool grey = paint_grey(o, p.img.get(), chroma.info);
            run_paint(chroma, le.eng.get(), o.get("colorize"), adapter_vae_option(o), f, p.W0, p.H0, grey);
            if (grey && !chroma.draws() && !o.has("contrast")) chroma.contrast = 0.0f;  // its contrast is its own
            if (chroma.info.kind == SRUP_ADAPTER_PAINT && chroma.info.numbers[3] > 0) chroma.strength = 0.0f;  // it stays black-and-white
            paint_prepared(p, chroma, o.has("upscale-adapter") ? &tiles : nullptr, [&](std::vector<float>& rgb) {
                draw_photo(chroma, le.eng.get(), o.get("colorize"), s.js.creativity, rgb, p.W0, p.H0);
                if (s.js.upscale_adapter[0])
                    api_check(srup_engine_set_upscale_adapter(le.eng.get(), upath(o.get("upscale-adapter")).wstring().c_str(), g_ctrl_c),
                              "load the upscale adapter");
            });
        }
        std::vector<float>().swap(p.edited);  // no more steps before the upscale
        if (o.has("colorize") && !chroma.adapter) healed = image_of(f, p.W0, p.H0);
        if (colorize_source) colorize_now();
    }
    UpscaleResult r = upscale_picture(o, le.eng.get(), s.auto_tiling, p, chroma, colorize_now);
    finish_picture(o, le.eng.get(), p, r, o.positional[0], o.positional[1], out_type, chroma, tone, restore, g_ctrl_c);
    print_upscale_report(o, s, p, le, r, chroma, sw_all.seconds());
    return 0;
}

// window-table [--check]: the blend window as the GPU computes it (C source), or a comparison with the CPU table
int cmd_window_table(const std::vector<std::string>& args) {
    const Opts o = parse_opts("window-table", args, {"check"}, {});
    if (!o.positional.empty()) throw UsageError("window-table takes no arguments, only --check");
    if (o.has("check")) {
        const int bad = window_table_mismatches();
        std::printf("window table: %d of 1024 entries differ from the GPU kernel\n", bad);
        return bad == 0 ? 0 : 1;
    }
    std::vector<float> v(1024);
    blend_window_table(v.data(), 1024);
    std::printf("// The blend window hann(i, 1024) = 0.5 - 0.5 cos(2 pi i / 1024) as the GPU blend kernel computes it\n"
                "// (float32 bits), generated by `srupscale-cli window-table`; checked by `srupscale-cli window-table --check`.\n"
                "const uint32_t kWindowBits[1024] = {");
    for (int i = 0; i < 1024; ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        std::printf("%s0x%08x", i % 8 == 0 ? "\n    " : " ", u);
        if (i + 1 < 1024) std::printf(",");
    }
    std::printf("\n};\n");
    return 0;
}

// wavelet: Flash's wavelet step on the CPU (test aid). With --in, --scale and --blend: the whole-picture bicubic of
// the input and the step applied to the tensor `blend` (float [1, 3, H*scale, W*scale]) of --blend, written to --out
// as `bicubic` and `result`. With --size N: the time of the bicubic (N/4 to N, x4) and the step on an N x N picture.
int cmd_wavelet(const std::vector<std::string>& args) {
    Opts o = parse_opts("wavelet", args, {}, {"in", "scale", "blend", "out", "size", "reps"});
    if (o.has("size")) {
        const int N = static_cast<int>(int_opt(o, "size", 0, 4, 32768)), n = N / 4,
                  reps = static_cast<int>(int_opt(o, "reps", 3, 1, 100000));
        std::vector<float> img(static_cast<size_t>(3) * n * n), sr(static_cast<size_t>(3) * N * N), ref(sr.size());
        uint32_t s = 12345;
        auto rnd = [&] { return (s = s * 1664525u + 1013904223u) / 4294967296.0f; };
        for (float& v : img) v = rnd();
        double tb = 1e9, tw = 1e9;
        for (int r = 0; r < reps; ++r) {
            for (float& v : sr) v = rnd();
            Stopwatch sw;
            bicubic_region(img.data(), n, n, n, n, 4, 0, 0, N, N, ref.data());
            tb = std::min(tb, sw.seconds());
            Stopwatch sw2;
            wavelet_correct(sr.data(), ref.data(), N, N);
            tw = std::min(tw, sw2.seconds());
        }
        std::printf("%d x %d: bicubic %.0f ms, wavelet step %.0f ms, together %.0f ms (best of %d)\n", N, N, tb * 1e3,
                    tw * 1e3, (tb + tw) * 1e3, reps);
        return 0;
    }
    RgbImage in = load_image_srgb(upath(o.need("in")));
    if (!o.has("scale")) throw UsageError("missing option --scale");
    const int scale = static_cast<int>(int_opt(o, "scale", 0, 1, 4));
    const int H = in.height, W = in.width, OH = H * scale, OW = W * scale;
    std::vector<float> planar = to_planar_f32(in);
    SafeTensors st(upath(o.need("blend")));
    SRUP_REQUIRE(st.info("blend").numel() == static_cast<int64_t>(3) * OH * OW, "wavelet: blend is not 3 x H*scale x W*scale");
    std::vector<float> sr = st.read_f32("blend"), ref(static_cast<size_t>(3) * OH * OW);
    Stopwatch sw;
    bicubic_region(planar.data(), H, W, H, W, scale, 0, 0, OW, OH, ref.data());
    const double tb = sw.seconds();
    SafeTensorsWriter w;
    w.add_f32("bicubic", {1, 3, OH, OW}, ref);
    Stopwatch sw2;
    wavelet_correct(sr.data(), ref.data(), OW, OH);
    std::printf("%d x %d: bicubic %.0f ms, wavelet step %.0f ms\n", OW, OH, tb * 1e3, sw2.seconds() * 1e3);
    w.add_f32("result", {1, 3, OH, OW}, sr);
    w.write(upath(o.need("out")));
    return 0;
}

// w8a8-check: every block linear of an INT8 ConvRot file (test aid): the fused W8A8 linear against the BF16 product
// with the weights dequantized as the engine loads them, on random activations of --tokens rows (relative L2), and
// the W8A8 linear's time and rate. Per distinct shape: the worst relative error and the rate.
int cmd_w8a8_check(const std::vector<std::string>& args) {
    Opts o = parse_opts("w8a8-check", args, {"sweep"}, {"transformer", "tokens", "reps", "out"});
    SRUP_REQUIRE(have_w8a8(), "w8a8-check: this build has no INT8 kernels");
    SafeTensors st(upath(o.need("transformer")));
    const TransformerInfo ti = require_transformer(st);
    SRUP_REQUIRE(ti.precision == Precision::Int8ConvRot, "w8a8-check: not an INT8 ConvRot file");
    const int M = static_cast<int>(int_opt(o, "tokens", 4096, 1, 1 << 20)), reps = static_cast<int>(int_opt(o, "reps", 5, 1, 100000));
    const int D = ti.model_dim;
    std::FILE* out = o.has("out") ? _wfopen(upath(o.get("out")).c_str(), L"w") : nullptr;
    if (out) std::fprintf(out, "layer\tN\tK\trel_l2\tms\tTOPS\n");
    Gemm gemm;
    struct Agg { double worst = 0, ms = 0; int n = 0; };
    std::map<std::pair<int, int>, Agg> shapes;
    DeviceBuffer X, Y1, Y2, Wq, Wd, ws, xq, xs;
    uint32_t seed = 99;
    int layers = 0;
    for (int b = 0; b < ti.blocks; ++b) {
        const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
        std::vector<std::string> names;
        if (ti.flash) names = {p + "self_attention.qkv", p + "self_attention.out_layer"};
        else names = {p + "self_attention.to_query", p + "self_attention.to_key", p + "self_attention.to_value",
                      p + "self_attention.out_layer"};
        names.push_back(p + "feed_forward.in_layer");
        names.push_back(p + "feed_forward.out_layer");
        for (const std::string& name : names) {
            const TensorInfo& wt = st.info(name + ".weight");
            const int N = static_cast<int>(wt.shape[0]), K = static_cast<int>(wt.shape[1]);
            std::vector<float> hx(static_cast<size_t>(M) * K);
            for (float& v : hx) v = ((seed = seed * 1664525u + 1013904223u) / 4294967296.0f - 0.5f) * 2.0f;
            X = upload_vec(to_bf16_host(hx));
            Wq = upload(st.data(wt), wt.bytes());
            ws = upload(st.data(name + ".weight_scale"), static_cast<size_t>(N) * 4);
            Wd.ensure(static_cast<size_t>(N) * K * 2);
            dit_dequant_convrot(Wq.as<int8_t>(), ws.as<float>(), N, K, ti.convrot_group, Wd.as<bf16>(), nullptr);
            Y1.ensure(static_cast<size_t>(M) * N * 2);
            Y2.ensure(Y1.bytes());
            xq.ensure(static_cast<size_t>(M) * K);
            xs.ensure(static_cast<size_t>(M) * 4);
            gemm.linear(X.as<bf16>(), Wd.as<bf16>(), nullptr, Y2.as<bf16>(), M, N, K, nullptr);
            // timed as the transformer runs them: back to back on the stream, no host synchronisation between
            // calls (the stream-K configurations take their workspace from the stream-ordered pool)
            auto run = [&] {
                w8a8_linear(X.as<bf16>(), Wq.as<int8_t>(), ws.as<float>(), nullptr, Y1.as<bf16>(), xq.as<int8_t>(),
                            xs.as<float>(), M, N, K, ti.convrot_group, nullptr);
            };
            // the best of five trials of --reps calls each (single trials vary by up to 2x under WDDM)
            run();
            double best = 1e9;
            for (int trial = 0; trial < 5; ++trial) {
                SRUP_CUDA(cudaDeviceSynchronize());
                Stopwatch sw;
                for (int r = 0; r < reps; ++r) run();
                SRUP_CUDA(cudaDeviceSynchronize());
                best = std::min(best, sw.seconds() / reps);
            }
            const auto a = download_bf16_as_f32(Y1.as<bf16>(), static_cast<size_t>(M) * N);
            const auto c = download_bf16_as_f32(Y2.as<bf16>(), a.size());
            // the tile configuration must not change the output: every configuration that takes the shape
            for (int cfg = 0; cfg < 14 && o.has("sweep"); ++cfg) {
                if (!w8a8_linear_config(X.as<bf16>(), Wq.as<int8_t>(), ws.as<float>(), Y2.as<bf16>(), xq.as<int8_t>(),
                                        xs.as<float>(), M, N, K, ti.convrot_group, cfg, nullptr))
                    continue;
                const auto e = download_bf16_as_f32(Y2.as<bf16>(), a.size());
                SRUP_REQUIRE(std::memcmp(e.data(), a.data(), a.size() * sizeof(float)) == 0,
                             "w8a8-check: configuration " + std::to_string(cfg) + " differs on " + name);
            }
            double d2 = 0, r2 = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = static_cast<double>(a[i]) - c[i];
                d2 += d * d, r2 += static_cast<double>(c[i]) * c[i];
            }
            const double rel = std::sqrt(d2 / r2), tops = 2.0 * M * N * K / best * 1e-12;
            // --sweep: every CUTLASS configuration on each distinct shape, once
            if (o.has("sweep") && shapes.find({N, K}) == shapes.end()) {
                std::printf("  sweep N %d K %d:", N, K);
                for (int cfg = 0; cfg < 14; ++cfg) {
                    if (!w8a8_linear_config(X.as<bf16>(), Wq.as<int8_t>(), ws.as<float>(), Y1.as<bf16>(),
                                            xq.as<int8_t>(), xs.as<float>(), M, N, K, ti.convrot_group, cfg, nullptr)) {
                        std::printf(" %d:-", cfg);
                        continue;
                    }
                    SRUP_CUDA(cudaDeviceSynchronize());
                    Stopwatch sc;
                    for (int r = 0; r < reps; ++r)
                        w8a8_linear_config(X.as<bf16>(), Wq.as<int8_t>(), ws.as<float>(), Y1.as<bf16>(),
                                           xq.as<int8_t>(), xs.as<float>(), M, N, K, ti.convrot_group, cfg, nullptr);
                    SRUP_CUDA(cudaDeviceSynchronize());
                    std::printf(" %d:%.3f", cfg, sc.seconds() / reps * 1e3);
                }
                std::printf(" ms (heuristic %.3f)\n", best * 1e3);
            }
            Agg& g = shapes[{N, K}];
            g.worst = std::max(g.worst, rel), g.ms += best * 1e3, ++g.n;
            if (out) std::fprintf(out, "%s\t%d\t%d\t%.6f\t%.4f\t%.1f\n", name.c_str(), N, K, rel, best * 1e3, tops);
            ++layers;
        }
    }
    if (out) std::fclose(out);
    double total = 0;
    std::printf("%d linears at %d tokens (width %d):\n  N\tK\tlayers\tworst rel L2\tms each\tTOPS\n", layers, M, D);
    for (const auto& [nk, g] : shapes) {
        const double ms = g.ms / g.n;
        total += g.ms;
        std::printf("  %d\t%d\t%d\t%.5f\t%.3f\t%.0f\n", nk.first, nk.second, g.n, g.worst, ms,
                    2.0 * M * nk.first * nk.second / (ms * 1e-3) * 1e-12);
    }
    std::printf("all linears: %.1f ms\n", total);
    return 0;
}

// na-bench: Flash's neighbourhood attention on random Q, K, V (test aid): the fast kernel against the naive one
// (relative L2 and the share of outputs within 4 BF16 steps) and the time of each.
int cmd_na_bench(const std::vector<std::string>& args) {
    Opts o = parse_opts("na-bench", args, {}, {"h", "w", "heads", "window", "reps"});
    const int h = static_cast<int>(int_opt(o, "h", 56, 1, 1024)), w = static_cast<int>(int_opt(o, "w", 56, 1, 1024));
    const int heads = static_cast<int>(int_opt(o, "heads", 20, 1, 64));
    const int win = static_cast<int>(int_opt(o, "window", 31, 1, 255)), reps = static_cast<int>(int_opt(o, "reps", 20, 1, 100000));
    const int L = h * w, I = heads * 128;
    const size_t n = static_cast<size_t>(L) * 3 * I;
    std::vector<float> hq(n);
    uint32_t s = 7;
    for (float& v : hq) v = ((s = s * 1664525u + 1013904223u) / 4294967296.0f - 0.5f) * 4.0f;  // scores of a few units
    auto hb = to_bf16_host(hq);
    DeviceBuffer qkv = upload_vec(hb), o1(static_cast<size_t>(L) * I * 2), o2(o1.bytes());
    const bf16* p = qkv.as<bf16>();
    const float scale = static_cast<float>(1.0 / std::sqrt(128.0));
    double t[2] = {1e9, 1e9};
    for (int k = 0; k < 2; ++k)
        for (int r = 0; r < reps; ++r) {
            SRUP_CUDA(cudaDeviceSynchronize());
            Stopwatch sw;
            (k == 0 ? na2d_naive_bf16 : na2d_fast_bf16)(p, p + I, p + 2 * I, 3 * static_cast<int64_t>(I),
                                                         (k == 0 ? o1 : o2).as<bf16>(), I, h, w, heads, win, scale,
                                                         nullptr);
            SRUP_CUDA(cudaDeviceSynchronize());
            t[k] = std::min(t[k], sw.seconds());
        }
    const auto a = download_bf16_as_f32(o1.as<bf16>(), static_cast<size_t>(L) * I);
    const auto b = download_bf16_as_f32(o2.as<bf16>(), a.size());
    double d2 = 0, r2 = 0;
    size_t within = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(b[i]) - a[i];
        d2 += d * d, r2 += static_cast<double>(a[i]) * a[i];
        within += std::fabs(d) <= 4.0 * std::max(std::fabs(a[i]) * 0.0078125, 1e-6);
    }
    const double flop = 4.0 * L * heads * 128.0 * win * win;
    std::printf("%d x %d tokens, %d heads, window %d: naive %.2f ms, fast %.2f ms (%.1f useful TFLOPS); fast vs naive "
                "rel L2 %.2e, %.4f%% within 4 BF16 steps\n",
                h, w, heads, win, t[0] * 1e3, t[1] * 1e3, flop / t[1] * 1e-12, std::sqrt(d2 / r2),
                100.0 * within / a.size());
    return 0;
}

// bicubic-tile: the pipeline's bicubic tile (row, col) of an image, for comparison with the reference dump
int cmd_bicubic_tile(const std::vector<std::string>& args) {
    Opts o = parse_opts("bicubic-tile", args, {}, {"in", "scale", "overlap", "row", "col", "out"});
    RgbImage in = load_image_srgb(upath(o.need("in")));
    for (const std::string& note : in.notes) std::fprintf(stderr, "note: %s\n", note.c_str());
    const int scale = static_cast<int>(int_opt(o, "scale", 4, 1, 4));
    if (scale == 3) throw UsageError("--scale is 1, 2 or 4", false);
    const int lq = 1024 / scale;
    const int stride = std::max(1, static_cast<int>(lq * (1.0 - overlap_opt(o, 0.25))));
    int Hp = 0, Wp = 0;
    auto padded = pad_to_min_tile(to_planar_f32(in), in.height, in.width, lq, Hp, Wp);
    auto tops = tile_positions(Hp, lq, stride), lefts = tile_positions(Wp, lq, stride);
    const int r = static_cast<int>(int_opt(o, "row", 0, 0, 100000)), c = static_cast<int>(int_opt(o, "col", 0, 0, 100000));
    SRUP_REQUIRE(r < static_cast<int>(tops.size()) && c < static_cast<int>(lefts.size()), "tile index out of range");
    std::vector<float> tile(static_cast<size_t>(3) * 1024 * 1024);
    bicubic_tile(padded.data(), Hp, Wp, tops[r], lefts[c], lq, 1024, tile.data());
    SafeTensorsWriter w;
    w.add_f32("bicubic", {1, 3, 1024, 1024}, tile);
    w.write(upath(o.need("out")));
    std::printf("tile (%d, %d) at top %d left %d\n", r, c, tops[r], lefts[c]);
    return 0;
}

// convrot-check: every INT8 ConvRot layer dequantized as the engine loads it, cosine against the BF16 file
int cmd_convrot_check(const std::vector<std::string>& args) {
    Opts o = parse_opts("convrot-check", args, {}, {"int8", "bf16", "bar", "out"});
    SafeTensors qf(upath(o.need("int8"))), bf(upath(o.need("bf16")));
    TransformerInfo qi = require_transformer(qf), bi = require_transformer(bf);
    SRUP_REQUIRE(qi.precision == Precision::Int8ConvRot, "--int8 must be an INT8 ConvRot transformer file");
    SRUP_REQUIRE(bi.precision == Precision::BF16, "--bf16 must be a BF16 transformer file");
    SRUP_REQUIRE(qi.generation == bi.generation, "the two files are of different generations");
    const double bar = real_opt(o, "bar", 0.999, 0.0, 1.0);
    std::FILE* out = nullptr;
    if (o.has("out") && _wfopen_s(&out, upath(o.get("out")).c_str(), L"w") != 0) out = nullptr;
    SRUP_REQUIRE(!o.has("out") || out, "convrot-check: cannot open the --out file");
    int n = 0, below = 0;
    double worst = 2.0;
    std::string worst_name;
    for (const auto& [name, ti] : qf.tensors()) {
        if (ti.dtype != DType::I8) continue;
        const TensorInfo& si = qf.info(name.substr(0, name.size() - 7) + ".weight_scale");
        SRUP_REQUIRE(ti.shape.size() == 2 && si.dtype == DType::F32 && si.numel() == ti.shape[0],
                     name + "_scale must be float32 with one value per row");
        const int N = static_cast<int>(ti.shape[0]), K = static_cast<int>(ti.shape[1]);
        const TensorInfo& wi = bf.info(name);
        SRUP_REQUIRE(wi.dtype == DType::BF16 && wi.numel() == ti.numel(), "BF16 file lacks a matching " + name);
        DeviceBuffer q(ti.bytes()), s(si.bytes()), w(wi.bytes()), d(static_cast<size_t>(N) * K * 2);
        SRUP_CUDA(cudaMemcpy(q.get(), qf.data(ti), ti.bytes(), cudaMemcpyHostToDevice));
        SRUP_CUDA(cudaMemcpy(s.get(), qf.data(si), si.bytes(), cudaMemcpyHostToDevice));
        SRUP_CUDA(cudaMemcpy(w.get(), bf.data(wi), wi.bytes(), cudaMemcpyHostToDevice));
        dit_dequant_convrot(static_cast<const int8_t*>(q.get()), s.as<float>(), N, K, qi.convrot_group, d.as<bf16>(),
                            nullptr);
        const double c = dit_cosine_bf16(d.as<bf16>(), w.as<bf16>(), static_cast<size_t>(N) * K, nullptr);
        ++n;
        if (!(c >= bar)) ++below;  // also a NaN: damaged scales
        if (!std::isnan(worst) && !(c >= worst)) worst = c, worst_name = name;
        if (out) std::fprintf(out, "%s\t%.8f\n", name.c_str(), c);
    }
    if (out) std::fclose(out);
    std::printf("%d INT8 layers (generation %c): lowest cosine %.6f (%s); %d below %.4f\n", n, qi.generation, worst,
                worst_name.c_str(), below, bar);
    return below == 0 ? 0 : 1;
}

// Writes an 8-bit PNG of interleaved float RGB (rounded to nearest). `photo`: what an adapter changed, for a result that says so (ai_use).
void write_rgb_png(const std::string& path, const std::vector<float>& f, int W, int H, const srup_image* photo = nullptr) {
    const std::vector<uint8_t> rgb = to_bytes(f);
    const std::wstring out_path = upath(path).wstring();
    srup_image_write_options po;
    srup_image_write_options_init(&po);
    if (photo) po.ai_use = SRUP_AI_USE_ENHANCED, po.ai_use_source = photo;
    po.path = out_path.c_str();
    po.width = W;
    po.height = H;
    po.format = SRUP_FORMAT_RGB8;
    po.pixels = rgb.data();
    po.stride = static_cast<size_t>(W) * 3;
    po.flags = SRUP_WRITE_OVERWRITE;
    api_check(srup_image_write(&po), "write");
}

// The strengths of either adapter, as the commands for one picture name them.
void read_strengths(const Opts& o, PhotoAdapter& a) {
    a.highlights = static_cast<float>(real_opt(o, "highlights", 1.0, 0.0, 2.0));
    a.shadows = static_cast<float>(real_opt(o, "shadows", 1.0, 0.0, 2.0));
    a.weight = static_cast<float>(real_opt(o, "weight", 1.0, 0.0, 1.0));
    a.keep_tint = static_cast<float>(real_opt(o, "keep-tint", 0.0, 0.0, 1.0));
}

// tone, and color with an adapter: one picture at its own size (no upscaling). a: with its info read.
int heal_picture(const Opts& o, PhotoAdapter& a) {
    a.file = o.need("model");
    for (const char* k : {"mode", "json"})
        if (o.has(k)) throw UsageError(std::string("--") + k + " is for a colour model, not for an adapter of the upscaler", false);
    read_strengths(o, a);
    srup_image* img = nullptr;
    api_check(srup_image_load(upath(o.positional[0]).wstring().c_str(), &img), "load the picture");
    const std::unique_ptr<srup_image, void (*)(srup_image*)> img_owner(img, srup_image_destroy);
    const int W = srup_image_width(img), H = srup_image_height(img), reps = static_cast<int>(int_opt(o, "reps", 1, 1, 1000));
    a.grey = a.tone() && grey_option(o, img, a.info.form == SRUP_ADAPTER_SIGNAL);
    std::vector<float> f = float_rgb(img);
    api_check(srup_cancel_create(&g_ctrl_c), "cancel token");
    SetConsoleCtrlHandler(on_ctrl_c, TRUE);
    UpscaleSetup s = upscale_setup(Opts{});
    s.int8 = int8_option(o);
    s.gpus = {static_cast<int>(int_opt(o, "gpu", 0, 0, 63))};
    const LoadedEngine le = load_engine(o, s);
    SafeTensorsWriter dump;
    for (int r = 0; r < reps; ++r)
        run_photo_adapter(a, le.eng.get(), adapter_vae_option(o), f, W, H, o.has("dump") && r == 0 ? &dump : nullptr);
    Stopwatch sw;
    lay_photo_adapter(a, f, W, H);
    cut_colors(f);
    std::printf("laid on %d x %d in %.1f ms\n", W, H, sw.seconds() * 1e3);
    write_rgb_png(o.positional[1], f, W, H, img);
    if (o.has("dump")) {
        add_photo_adapter(dump, a, f, W, H);
        dump.write(upath(o.get("dump")));
    }
    return 0;
}

// tone: generative recovery of blown-out highlights and clipped shadows in one picture with a tone adapter.
int cmd_tone(const std::vector<std::string>& args) {
    const Opts o = parse_opts("tone", args, {}, {"model", "transformer", "vae", "adapter-vae", "int8", "gpu", "grey", "highlights", "shadows",
                                                 "dump", "reps"});
    if (o.positional.size() != 2) throw UsageError("tone needs <in> <out.png>");
    require_png_output(o.positional[1]);
    refuse_to_overwrite_input(o.positional[0], o.positional[1]);
    PhotoAdapter a;
    a.file = o.need("model");
    read_photo_adapter(a, SRUP_ADAPTER_TONE);
    return heal_picture(o, a);
}

#if SRUP_OLD_COLOR
// Colour restoration of one picture (no upscaling): the model's transform, applied in float, saved as an 8-bit PNG
// (rounded to nearest). --json writes the transform and the engine's measures.
int cmd_color(const std::vector<std::string>& args) {
    const Opts o = parse_opts("color", args, {}, {"model", "gpu", "mode", "weight", "keep-tint", "json", "transformer", "vae", "adapter-vae",
                                                  "int8", "dump", "reps"});
    if (o.positional.size() != 2) throw UsageError("color needs <in> <out.png>");
    require_png_output(o.positional[1]);
    refuse_to_overwrite_input(o.positional[0], o.positional[1]);
    if (PhotoAdapter a; is_adapter(o.need("model"), a.info, SRUP_ADAPTER_RESTORE)) return heal_picture(o, a);
    for (const char* k : {"transformer", "vae", "adapter-vae", "int8", "dump", "reps"})
        if (o.has(k)) throw UsageError(std::string("--") + k + " is for an adapter of the upscaler only", false);
    const std::string gpu = o.get("gpu", "0");
    const int device = gpu == "cpu" ? -1 : static_cast<int>(int_opt(o, "gpu", 0, 0, 63));
    const std::string mode = o.get("mode", "auto");
    if (mode != "auto" && mode != "always") throw UsageError("--mode is auto or always");

    srup_image* img = nullptr;
    api_check(srup_image_load(upath(o.positional[0]).wstring().c_str(), &img), "load the picture");
    std::unique_ptr<srup_image, void (*)(srup_image*)> img_owner(img, srup_image_destroy);
    Stopwatch sw;
    srup_color_model* m = nullptr;
    api_check(srup_color_model_load(upath(o.need("model")).wstring().c_str(), device, &m), "load the colour model");
    std::unique_ptr<srup_color_model, void (*)(srup_color_model*)> m_owner(m, srup_color_model_destroy);
    const double t_load = sw.seconds();
    srup_color_model_info info;
    srup_color_model_info_init(&info);
    api_check(srup_color_model_get_info(m, &info), "model info");

    srup_color_transform t;
    srup_color_transform_init(&t);
    sw = Stopwatch();
    api_check(srup_color_predict(m, img, &t), "predict");
    const double t_first = sw.seconds();
    sw = Stopwatch();
    api_check(srup_color_predict(m, img, &t), "predict");
    const double t_pred = sw.seconds();

    srup_color_apply_options ao;
    srup_color_apply_options_init(&ao);
    ao.weight = o.has("weight") ? static_cast<float>(real_opt(o, "weight", 1.0, 0.0, 1.0)) : mode == "auto" ? t.auto_weight : 1.0f;
    ao.keep_tint = static_cast<float>(real_opt(o, "keep-tint", 0.0, 0.0, 1.0));
    const int W = srup_image_width(img), H = srup_image_height(img);
    const uint8_t* src = srup_image_rgb8(img);
    std::vector<float> f(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(src[i]) / 255.0f;
    sw = Stopwatch();
    api_check(srup_color_apply(&t, &ao, f.data(), static_cast<size_t>(W) * H), "apply");
    const double t_apply = sw.seconds();
    std::vector<uint8_t> rgb(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        rgb[i] = static_cast<uint8_t>(std::min(std::max(f[i] * 255.0f + 0.5f, 0.0f), 255.0f));

    const std::wstring out_path = upath(o.positional[1]).wstring();
    srup_image_write_options po;
    srup_image_write_options_init(&po);
    po.ai_use = SRUP_AI_USE_ENHANCED, po.ai_use_source = img;
    po.path = out_path.c_str();
    po.width = W;
    po.height = H;
    po.format = SRUP_FORMAT_RGB8;
    po.pixels = rgb.data();
    po.stride = static_cast<size_t>(W) * 3;
    po.flags = SRUP_WRITE_OVERWRITE;
    api_check(srup_image_write(&po), "write");

    std::printf("model %s (%s) on %s; change %.2f, residual %.2f, chroma out %.2f, white %.2f, tone shift %.2f; "
                "auto score %.3f, weight %.3f; applied weight %.3f, keep tint %.2f\n",
                info.name, info.id, device < 0 ? "CPU" : ("GPU " + std::to_string(device)).c_str(), t.change, t.residual,
                t.chroma_out, t.white, t.tone_shift, t.auto_score, t.auto_weight, ao.weight, ao.keep_tint);
    std::printf("time: load %.1f ms, first prediction %.1f ms, prediction %.1f ms, apply %.1f ms (%dx%d)\n", t_load * 1e3,
                t_first * 1e3, t_pred * 1e3, t_apply * 1e3, W, H);
    if (o.has("json")) {
        std::FILE* js = nullptr;
        if (_wfopen_s(&js, upath(o.get("json")).wstring().c_str(), L"w") != 0 || !js) throw std::runtime_error("cannot write " + o.get("json"));
        std::fprintf(js, "{\"curves\": [");
        for (int c = 0; c < 3; ++c) {
            std::fprintf(js, c ? ", [" : "[");
            for (int k = 0; k < SRUP_COLOR_KNOTS; ++k) std::fprintf(js, k ? ", %.9g" : "%.9g", t.curve[c][k]);
            std::fprintf(js, "]");
        }
        std::fprintf(js, "], \"matrix\": [");
        for (int i = 0; i < 9; ++i) std::fprintf(js, i ? ", %.9g" : "%.9g", t.matrix[i]);
        std::fprintf(js, "], \"offset\": [%.9g, %.9g, %.9g], \"change\": %.9g, \"residual\": %.9g, \"auto_weight\": %.9g, "
                         "\"chroma_out\": %.9g, \"white\": %.9g, \"tone_shift\": %.9g, \"auto_score\": %.9g}\n",
                     t.offset[0], t.offset[1], t.offset[2], t.change, t.residual, t.auto_weight, t.chroma_out, t.white,
                     t.tone_shift, t.auto_score);
        std::fclose(js);
    }
    return 0;
}

// colorize --ab-in: puts a saved chroma (tensor "ab" or "ab512", 2 x h x w, from --dump or the reference) on the
// picture, with no model and no GPU: the chroma of the source put on an upscaled result, for instance.
int colorize_with_saved_chroma(const Opts& o, const srup_image* img) {
    SafeTensors st(upath(o.get("ab-in")));
    const std::string key = st.has("ab") ? "ab" : "ab512";
    const TensorInfo& ti = st.info(key);
    SRUP_REQUIRE(ti.shape.size() == 3 && ti.shape[0] == 2, "--ab-in: " + key + " must be 2 x h x w");
    const int aw = static_cast<int>(ti.shape[2]), ah = static_cast<int>(ti.shape[1]);
    const std::vector<float> ab = st.read_f32(key);
    const int W = srup_image_width(img), H = srup_image_height(img);
    const uint8_t* src = srup_image_rgb8(img);
    std::vector<float> f(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(src[i]) / 255.0f;
    srup_colorize_apply_options ao;
    srup_colorize_apply_options_init(&ao);
    ao.strength = static_cast<float>(real_opt(o, "strength", 1.0, 0.0, 2.0));
    Stopwatch sw;
    api_check(srup_colorize_apply(ab.data(), aw, ah, &ao, f.data(), W, H), "apply");
    const double t_apply = sw.seconds();
    cut_colors(f);
    write_rgb_png(o.positional[1], f, W, H, img);
    if (o.has("dump")) {
        SafeTensorsWriter w;
        w.add_f32("ab", {2, ah, aw}, ab);
        w.add_f32("out", {H, W, 3}, f);
        w.write(upath(o.get("dump")));
    }
    std::printf("saved chroma %d x %d put on %d x %d in %.1f ms\n", aw, ah, W, H, t_apply * 1e3);
    return 0;
}

// colorize --model <adapter>: the picture coloured at its own size by an adapter of the upscaler.
int colorize_with_adapter(const Opts& o, SourceChroma& c, const srup_image* img) {
    for (const char* k : {"input-size", "tone", "local", "local-batch", "profile", "dump-features"})
        if (o.has(k)) throw UsageError(std::string("--") + k + " is not for an adapter of the upscaler", false);
    const std::string tl = o.get("tiling", "fitted");
    if (tl != "fitted" && tl != "grid1024") throw UsageError("--tiling takes fitted or grid1024 here", false);
    const int W = srup_image_width(img), H = srup_image_height(img), reps = static_cast<int>(int_opt(o, "reps", 1, 1, 1000));
    api_check(srup_cancel_create(&g_ctrl_c), "cancel token");
    SetConsoleCtrlHandler(on_ctrl_c, TRUE);
    UpscaleSetup s = upscale_setup(Opts{});
    s.int8 = int8_option(o);
    s.gpus = {static_cast<int>(int_opt(o, "gpu", 0, 0, 63))};
    const LoadedEngine le = load_engine(o, s);
    const uint8_t* src = srup_image_rgb8(img);
    std::vector<float> f(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(src[i]) / 255.0f;
    c.adapter = true;
    c.contrast = contrast_option(o);
    if (c.info.kind == SRUP_ADAPTER_PAINT)
        throw UsageError("this adapter paints photos before their upscale (upscale --colorize)", false);
    if (o.has("contrast") && !c.guided()) throw UsageError("--contrast needs a guided colouriser", false);
    if (c.guided()) {
        run_guided_first(c, le.eng.get(), o.get("model"), o.get("official-vae"), f, W, H);
        take_colours_away(f);
    }
    for (int r = 0; r < reps; ++r)
        predict_adapter_chroma(c, le.eng.get(), o.get("model"), o.get("official-vae"),
                               tl == "grid1024" ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED, f, W, H);
    srup_colorize_apply_options ao;
    srup_colorize_apply_options_init(&ao);
    ao.strength = static_cast<float>(real_opt(o, "strength", 1.0, 0.0, 2.0));
    if (c.guided()) ao.curve = &c.curve, ao.contrast = c.contrast;
    api_check(srup_colorize_apply(c.ab.data(), W, H, &ao, f.data(), W, H), "apply");
    write_rgb_png(o.positional[1], f, W, H, img);
    if (o.has("dump")) {
        SafeTensorsWriter w;
        w.add_f32("ab", {2, H, W}, c.ab);
        w.write(upath(o.get("dump")));
    }
    return 0;
}

// Colourisation of one black-and-white picture (no upscaling): the model's chroma at the input size, put on the
// picture's own lightness, saved as an 8-bit PNG (rounded to nearest). --dump writes the chroma (ab, 2 x S x S) and
// the colourised picture in float (out, H x W x 3) for the comparison with the reference; --reps times the
// prediction; --profile adds the time of each part (with a synchronisation after each).
int cmd_colorize(const std::vector<std::string>& args) {
    const Opts o = parse_opts("colorize", args, {"profile"}, {"model", "gpu", "input-size", "strength", "tone", "local", "local-batch", "dump", "reps", "dump-features",
                                                          "ab-in", "transformer", "vae", "official-vae", "int8", "tiling", "contrast"});
    if (o.positional.size() != 2) throw UsageError("colorize needs <in> <out.png>");
    require_png_output(o.positional[1]);
    refuse_to_overwrite_input(o.positional[0], o.positional[1]);
    const int device = static_cast<int>(int_opt(o, "gpu", 0, 0, 63));
    const int S = static_cast<int>(int_opt(o, "input-size", 512, 1, 65535));
    const int reps = static_cast<int>(int_opt(o, "reps", 1, 1, 100000));
    const float tone = static_cast<float>(real_opt(o, "tone", 0.5, 0.0, 1.0));

    srup_image* img = nullptr;
    api_check(srup_image_load(upath(o.positional[0]).wstring().c_str(), &img), "load the picture");
    std::unique_ptr<srup_image, void (*)(srup_image*)> img_owner(img, srup_image_destroy);
    const int W = srup_image_width(img), H = srup_image_height(img);
    Stopwatch sw;
    if (o.has("ab-in")) return colorize_with_saved_chroma(o, img);
    if (SourceChroma c; is_adapter(o.need("model"), c.info)) return colorize_with_adapter(o, c, img);
    for (const char* k : {"transformer", "vae", "official-vae", "int8", "tiling", "contrast"})
        if (o.has(k)) throw UsageError(std::string("--") + k + " is for an adapter of the upscaler only", false);
    srup_colorize_model* m = nullptr;
    api_check(srup_colorize_model_load(upath(o.need("model")).wstring().c_str(), device, &m), "load the colour model");
    std::unique_ptr<srup_colorize_model, void (*)(srup_colorize_model*)> m_owner(m, srup_colorize_model_destroy);
    const double t_load = sw.seconds();
    srup_colorize_model_info info;
    srup_colorize_model_info_init(&info);
    api_check(srup_colorize_model_get_info(m, &info), "model info");

    srup_colorize_options co;
    srup_colorize_options_init(&co);
    co.input_size = S;
    co.tone = tone;
    co.local = local_option(o, "local");
    co.local_batch = local_batch_option(o, "local-batch");
    const bool local = local_runs(co.local, info, W, H);
    int32_t aw = 0, ah = 0;
    api_check(srup_colorize_chroma_size(m, img, &co, &aw, &ah), "chroma size");
    std::vector<float> ab(2 * static_cast<size_t>(aw) * ah);
    sw = Stopwatch();
    api_check(srup_colorize_predict(m, img, &co, ab.data(), ab.size()), "predict");
    const double t_first = sw.seconds();
    double best = 1e30, total = 0;
    for (int r = 0; r < reps; ++r) {
        sw = Stopwatch();
        api_check(srup_colorize_predict(m, img, &co, ab.data(), ab.size()), "predict");
        const double t = sw.seconds();
        best = std::min(best, t);
        total += t;
    }

    srup_colorize_apply_options ao;
    srup_colorize_apply_options_init(&ao);
    ao.strength = static_cast<float>(real_opt(o, "strength", 1.0, 0.0, 2.0));
    const uint8_t* src = srup_image_rgb8(img);
    std::vector<float> f(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(src[i]) / 255.0f;
    sw = Stopwatch();
    api_check(srup_colorize_apply(ab.data(), aw, ah, &ao, f.data(), W, H), "apply");
    const double t_apply = sw.seconds();
    cut_colors(f);
    write_rgb_png(o.positional[1], f, W, H, img);
    if (o.has("dump")) {
        SafeTensorsWriter w;
        w.add_f32("ab", {2, ah, aw}, ab);
        w.add_f32("out", {H, W, 3}, f);
        w.write(upath(o.get("dump")));
    }
    std::printf("model %s (%s) on GPU %d, input %d x %d, tone %.2f, strength %.2f, local pass %s; weights %.0f MiB\n",
                info.name, info.id, device, S, S, tone, ao.strength, local ? "on" : "off",
                static_cast<double>(info.weight_bytes) / 1048576.0);
    srup_colorize_last last{};
    last.size = sizeof last;
    api_check(srup_colorize_get_last(m, &last), "last");
    std::printf("%s\n", local_pass_text(last).c_str());
    std::printf("time: load %.1f ms, first prediction %.1f ms, prediction %.2f ms (best of %d; mean %.2f), apply %.1f ms "
                "(%dx%d)\n",
                t_load * 1e3, t_first * 1e3, best * 1e3, reps, total / reps * 1e3, t_apply * 1e3, W, H);
    if (o.has("profile") || o.has("dump-features")) {
        m_owner.reset();
        SRUP_CUDA(cudaSetDevice(device));
        Colorizer cz(upath(o.need("model")), device);
        if (o.has("dump-features")) {
            std::map<std::string, std::vector<float>> feats;
            cz.set_feature_dump(&feats);
            cz.predict(src, W, H, S, tone, local, ab.data());
            cz.set_feature_dump(nullptr);
            SafeTensorsWriter w;
            for (const auto& [k, v] : feats) w.add_f32(k, {static_cast<int64_t>(v.size())}, v);
            w.write(upath(o.get("dump-features")));
        }
        if (!o.has("profile")) return 0;
        float t[4] = {}, sum[4] = {};
        cz.predict(src, W, H, S, tone, local, ab.data(), t);
        for (int r = 0; r < reps; ++r) {
            cz.predict(src, W, H, S, tone, local, ab.data(), t);
            for (int k = 0; k < 4; ++k) sum[k] += t[k];
        }
        if (!local)  // the local pass times only its steps (below)
            std::printf("profile (mean of %d, synchronised): input %.2f ms, encoder %.2f ms, pixel decoder %.2f ms, colour "
                    "decoder and output %.2f ms; scratch %.0f MiB\n",
                    reps, sum[0] / reps, sum[1] / reps, sum[2] / reps, sum[3] / reps,
                    static_cast<double>(cz.scratch_bytes()) / 1048576.0);
        std::map<std::string, double> fine;
        cz.set_fine_timing(&fine);
        for (int r = 0; r < reps; ++r) cz.predict(src, W, H, S, tone, local, ab.data());
        cz.set_fine_timing(nullptr);
        double all = 0;
        for (const auto& [k, v] : fine) all += v;
        for (const auto& [k, v] : fine) std::printf("  %-22s %7.3f ms\n", k.c_str(), v / reps);
        std::printf("  %-22s %7.3f ms (device time between steps)\n", "total", all / reps);
        double quiet = 1e30;
        for (int r = 0; r < reps; ++r) {
            Stopwatch sw2;
            cz.predict(src, W, H, S, tone, local, ab.data());
            quiet = std::min(quiet, sw2.seconds());
        }
        std::printf("no timing: prediction %.2f ms (best of %d), %s; scratch %.0f MiB\n", quiet * 1e3, reps,
                    cz.used_graph() ? "as CUDA graphs" : "eager (the graph is off or its capture failed)",
                    static_cast<double>(cz.scratch_bytes()) / 1048576.0);
    }
    return 0;
}

#endif  // SRUP_OLD_COLOR

// adapter-fields: everything after the pass of a tone or restoration adapter (and what follows a guided colouriser's first
// pass, but for the tiles), with no graphics card: the fields from two
// pictures, "seen" (what the model was shown) and "made" (what it painted), PNG or the tensors of a --dump file, laid on
// --apply. --photo gives "seen" from a photo instead, as the pass makes it.
int cmd_adapter_fields(const std::vector<std::string>& args) {
    const Opts o = parse_opts("adapter-fields", args, {},
                              {"model", "seen", "made", "photo", "seen-out", "dump", "apply", "grey", "highlights", "shadows", "weight", "keep-tint", "contrast"});
    PhotoAdapter a;
    a.contrast = contrast_option(o);
    a.file = o.need("model");
    api_check(srup_adapter_identify(upath(a.file).wstring().c_str(), (srup_adapter_info_init(&a.info), &a.info)), "read the adapter");
    if (a.info.kind == SRUP_ADAPTER_COLORIZE) throw UsageError(a.file + " is an adapter that sees no colours: it has no fields", false);
    read_strengths(o, a);
    if (o.has("apply") != (o.positional.size() == 1)) throw UsageError("adapter-fields: --apply <picture> goes with <out.png>");
    if (o.has("apply")) {
        require_png_output(o.positional[0]);
        refuse_to_overwrite_input(o.get("apply"), o.positional[0]);
    }
    // a picture as interleaved RGB: a tensor `key` of 3 x h x w, or an image file
    auto read = [](const std::string& file, const char* key, int& w, int& h) {
        if (upath(file).extension() == L".safetensors") {
            const SafeTensors st(upath(file));
            const TensorInfo& ti = st.info(key);
            SRUP_REQUIRE(ti.shape.size() == 3 && ti.shape[0] == 3, file + ": " + key + " must be 3 x h x w");
            h = static_cast<int>(ti.shape[1]), w = static_cast<int>(ti.shape[2]);
            const std::vector<float> p = st.read_f32(key);
            std::vector<float> f(p.size());
            const size_t n = p.size() / 3;
            for (size_t i = 0; i < n; ++i)
                for (size_t c = 0; c < 3; ++c) f[i * 3 + c] = p[c * n + i];
            return f;
        }
        const RgbImage in = load_image_srgb(upath(file));
        w = in.width, h = in.height;
        std::vector<float> f(in.rgb.size());
        for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(in.rgb[i]) / 255.0f;
        return f;
    };
    std::vector<float> photo;  // --photo, or the picture --apply names: whose tint is measured
    int W = 0, H = 0;
    if (o.has("photo") || o.has("apply")) {
        photo = read(o.get(o.has("photo") ? "photo" : "apply"), "photo", W, H);
        a.grey = a.tone() && grey_option(o, to_bytes(photo), W, H, a.info.form == SRUP_ADAPTER_SIGNAL);
    }
    if (o.has("photo")) {
        size_adapter(a, W, H);
        api_check(srup_adapter_pass_input(&a.info, photo.data(), W, H, a.grey ? 1 : 0, a.seen.data(), a.seen.size()), "the pass's input");
        if (o.has("seen-out")) write_rgb_png(o.get("seen-out"), a.seen, a.w, a.h);
        if (!o.has("made")) return 0;
    }
    int w = 0, h = 0, mw = 0, mh = 0;
    const std::vector<float> seen = o.has("photo") ? a.seen : read(o.need("seen"), "seen", w, h), made = read(o.need("made"), "made", mw, mh);
    if (o.has("photo")) w = a.w, h = a.h;
    if (w != mw || h != mh) throw UsageError("--seen and --made must have the same size", false);
    size_adapter(a, w, h);  // for the sizes of the fields; the pictures keep theirs
    int32_t fw = 0, fh = 0, planes = 0;
    api_check(srup_adapter_fields_size(&a.info, w, h, &fw, &fh, &planes), "size of the fields");
    a.w = w, a.h = h, a.fw = fw, a.fh = fh, a.planes = planes;
    a.seen = seen, a.made = made;
    a.fields.assign(static_cast<size_t>(planes) * fw * fh, 0.0f);
    make_adapter_fields(a, photo, W, H);
    std::printf("%s (%s), kind %s: %d x %d, fields %d x %d x %d in %.3f s%s\n", a.info.name, a.info.id, a.use(), w, h,
                planes, fw, fh, a.fields_s, a.grey ? ", with the photo's own tint" : "");
    std::vector<float> out;
    int oW = 0, oH = 0;
    if (o.has("apply")) {
        out = read(o.get("apply"), "apply", oW, oH);
        Stopwatch sw;
        lay_photo_adapter(a, out, oW, oH);
        cut_colors(out);
        std::printf("laid on %d x %d in %.1f ms\n", oW, oH, sw.seconds() * 1e3);
        write_rgb_png(o.positional[0], out, oW, oH);
    }
    if (o.has("dump")) {
        SafeTensorsWriter w2;
        add_photo_adapter(w2, a, out, oW, oH);
        w2.write(upath(o.get("dump")));
    }
    return 0;
}

#if SRUP_OLD_COLOR
// adapter-colorize --check-upscale: the upscale must not change with an adapter loaded, nor after a colour run. The
// passes of one transformer with and without the adapter, at the same sizes, timesteps and buffers, are recorded as
// graphs and replayed in turn; `check` compares each with what the first call kept.
class UpscaleCheck {
public:
    UpscaleCheck(Upscaler& up, const std::string& picture, const AdapterRecipe& r) : up_(up) {
        const RgbImage in = load_image_srgb(upath(picture));
        W_ = std::min(in.width, 700), H_ = std::min(in.height, 600);
        const std::vector<float> all = to_planar_f32(in);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < H_; ++y)
                for (int x = 0; x < W_; ++x) img_.push_back(all[(static_cast<size_t>(c) * in.height + y) * in.width + x]);
        steps_ = {r.first_t};
        if (r.two_passes()) steps_.push_back(r.tile_t);
        const size_t n = static_cast<size_t>(16) * Transformer::kMaxLatent * Transformer::kMaxLatent;
        z_.alloc(n * 4), v_.alloc(n * 4);
        std::vector<float> z(n);
        uint32_t s = 1;
        for (float& v : z) s = s * 1664525u + 1013904223u, v = static_cast<float>(s >> 8) / 8388608.0f - 1.0f;
        SRUP_CUDA(cudaMemcpy(z_.get(), z.data(), n * 4, cudaMemcpyHostToDevice));
        SRUP_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
    }
    ~UpscaleCheck() { cudaStreamDestroy(s_); }
    // whole upscales: the preset at x2 and scale 1 at the adapter's timesteps; then single passes
    void check(const char* when, bool adapter) {
        size_t bad = 0, runs = 0;
        UpscaleOptions u;
        u.scale = 2;
        bad += differs("x2", up_.run(img_, H_, W_, u, nullptr)), ++runs;
        u.scale = 1;
        for (float t : steps_) {
            u.t = t;
            bad += differs("x1 t" + std::to_string(t), up_.run(img_, H_, W_, u, nullptr)), ++runs;
        }
        // alternating with adapted passes on the same buffers, so that a pass recorded for one could be replayed for the other
        for (int round = 0; round < 2; ++round)
            for (const auto& [lh, lw] : {std::pair{128, 128}, std::pair{112, 144}})
                for (float t : steps_)
                    for (bool on : {false, true, false}) {
                        if (on && !adapter) continue;
                        up_.transformer()->predict(z_.as<float>(), lh, lw, t, v_.as<float>(), s_, on ? AdapterUse::Photo : AdapterUse::None);
                        SRUP_CUDA(cudaStreamSynchronize(s_));
                        const std::string key = std::to_string(lh) + "x" + std::to_string(lw) + " t" + std::to_string(t);
                        bad += differs(key + (on ? " adapter" : ""), download_f32(v_.as<float>(), static_cast<size_t>(16) * lh * lw));
                        ++runs;
                    }
        // the adapter does something: a switch that never went on would pass everything above
        if (adapter)
            for (const auto& [k, v] : kept_)
                if (kept_.count(k + " adapter") && kept_[k + " adapter"] == v) ++bad, std::printf("  %s: the adapter changes nothing\n", k.c_str());
        std::printf("upscale check, %s: %zu runs, %s\n", when, runs, bad ? "DIFFERENT" : "byte for byte the same");
        failed = failed || bad;
    }
    bool failed = false;

private:
    size_t differs(const std::string& key, std::vector<float> v) {
        const auto [it, first] = kept_.try_emplace(key, std::move(v));
        if (first) return 0;
        // `v` was only moved from when the entry is new
        const std::vector<float>& a = it->second;
        if (a.size() == v.size() && std::memcmp(a.data(), v.data(), a.size() * 4) == 0) return 0;
        std::printf("  %s differs\n", key.c_str());
        return 1;
    }
    Upscaler& up_;
    std::vector<float> steps_;
    int W_ = 0, H_ = 0;
    std::vector<float> img_;
    DeviceBuffer z_, v_;
    cudaStream_t s_ = nullptr;
    std::map<std::string, std::vector<float>> kept_;
};

// The rest of the check, once the adapter has run.
void check_after(UpscaleCheck* check, Transformer& tr, const std::string& file) {
    if (!check) return;
    check->check("after a run of the adapter", true);
    load_adapter(tr, file);
    check->check("adapter loaded again", true);
    tr.clear_adapter();
    check->check("adapter taken away", false);
}

// adapter-colorize (a test command; `colorize --model <adapter>` is the same through the C interface): colours a
// black-and-white picture at its own size by an adapter's recipe. --dump-passes writes each pass's input, latents, output and a*b*.
// An adapter with one pass (tone, restoration) runs that: <out.png> is what the model painted, "pass" its values.
int cmd_adapter_colorize(const std::vector<std::string>& args) {
    const Opts o = parse_opts("adapter-colorize", args, {"fixed-tiles", "no-graphs", "grey"},
                              {"adapter", "transformer", "vae", "int8", "attention", "vae-precision", "gpu", "dump", "dump-passes",
                               "check-upscale", "reps", "tones"});
    if (o.positional.size() != 2) throw UsageError("adapter-colorize needs <in> <out.png>");
    require_png_output(o.positional[1]);
    refuse_to_overwrite_input(o.positional[0], o.positional[1]);
    SRUP_CUDA(cudaSetDevice(static_cast<int>(int_opt(o, "gpu", 0, 0, 63))));
    const RgbImage in = load_image_srgb(upath(o.positional[0]));
    const int W = in.width, H = in.height;
    std::vector<float> f(in.rgb.size());
    for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(in.rgb[i]) / 255.0f;

    Upscaler up(upath(o.need("transformer")), upath(o.need("vae")), int8_path(o), vae_precision_opt(o));
    Transformer& tr = *up.transformer();
    tr.set_attention(parse_attention(o.get("attention", default_attention())));
    tr.set_graphs(!o.has("no-graphs"));
    std::printf("transformer: %s, weights %.2f GiB\n", precision_label(tr), tr.weight_bytes() / 1073741824.0);
    const std::string file = o.need("adapter");
    AdapterInfo info;
    std::unique_ptr<UpscaleCheck> check;
    if (o.has("check-upscale")) {
        const SafeTensors st(upath(file));
        info = read_adapter_info(st);
        check = std::make_unique<UpscaleCheck>(up, o.get("check-upscale"), info.recipe);
        check->check("no adapter", false);
    }
    info = load_adapter(tr, file);
    if (check) check->check("adapter loaded", true);

    if (!info.recipe.two_passes()) {
        int w = 0, h = 0;
        adapter_first_size(info.recipe, W, H, w, h);
        std::vector<float> seen(static_cast<size_t>(3) * w * h), made(seen.size());
        SafeTensorsWriter d;
        for (int i = 0, n = static_cast<int>(int_opt(o, "reps", 1, 1, 1000)); i < n; ++i) {
            reset_peak();
            Stopwatch sw;
            adapter_pass(tr, *up.vae(), info.recipe, f.data(), W, H, o.has("grey"), seen.data(), made.data(), !i && o.has("dump-passes") ? &d : nullptr);
            std::printf("%d x %d seen at %d x %d: %.3f s; engine peak %.2f GiB, device in use %.2f GiB\n", W, H, w, h, sw.seconds(),
                        mem_stats().peak / 1073741824.0, device_used_bytes() / 1073741824.0);
        }
        check_after(check.get(), tr, file);
        write_rgb_png(o.positional[1], made, w, h);
        if (o.has("dump-passes")) d.write(upath(o.get("dump-passes")) / "pass.safetensors");
        return check && check->failed ? 1 : 0;
    }
    std::vector<float> ab(static_cast<size_t>(W) * H * 2);
    AdapterColorizeOptions co;
    co.fixed_tiles = o.has("fixed-tiles");
    std::map<std::string, SafeTensorsWriter> dump;
    if (o.has("dump-passes")) co.dump = &dump;
    std::vector<float> first;
    RestoreCurve curve;
    if (info.recipe.kind == AdapterKind::Guided) {
        adapter_first_size(info.recipe, W, H, co.first_w, co.first_h);
        std::vector<float> seen(static_cast<size_t>(3) * co.first_w * co.first_h), made(seen.size());
        adapter_pass(tr, *up.vae(), info.recipe, f.data(), W, H, false, seen.data(), made.data(), co.dump ? &dump["pass1"] : nullptr);
        first.resize(static_cast<size_t>(kGuidedFields) * co.first_w * co.first_h);
        guided_fields(info.recipe.curve_steps, seen.data(), made.data(), co.first_w, co.first_h, first.data(), curve);
        co.first_ab = first.data();
        // --tones curve: on the curve in full before the tiles too, as the training's reference pictures
        const std::string tones = o.get("tones", "own");
        if (tones != "own" && tones != "curve") throw UsageError("--tones is own or curve", false);
        if (tones == "curve") co.curve = &curve;
        take_colours_away(f);
    }
    const int reps = static_cast<int>(int_opt(o, "reps", 1, 1, 1000));
    AdapterColorizeStats st;
    for (int i = 0; i < reps; ++i) {
        reset_peak();
        adapter_colorize(tr, *up.vae(), info.recipe, f.data(), W, H, co, ab.data(), &st);
        co.dump = nullptr;
        std::printf("%d x %d: %d tiles of %d x %d; first pass %.2f s, tiles %.2f s, of these in the model %.2f s (%.3f s a pass); "
                    "neighbouring tiles differ by %.2f, worst tenth %.2f; engine peak %.2f GiB, device in use %.2f GiB\n",
                    W, H, st.tiles, st.tile_w, st.tile_h, st.first_s, st.tiles_s, st.model_s, st.model_s / (st.tiles + 1),
                    st.gap_mean, st.gap_p90, mem_stats().peak / 1073741824.0, device_used_bytes() / 1073741824.0);
    }
    check_after(check.get(), tr, file);
    colorize_apply(ab.data(), W, H, 1.0f, f.data(), W, H, 0, 0, W, H, co.curve);
    write_rgb_png(o.positional[1], f, W, H);
    if (o.has("dump")) {
        SafeTensorsWriter w;
        w.add_f32("ab", {2, H, W}, ab);
        w.write(upath(o.get("dump")));
    }
    for (const auto& [name, w] : dump) w.write(upath(o.get("dump-passes")) / (name + ".safetensors"));
    return check && check->failed ? 1 : 0;
}
#endif  // SRUP_OLD_COLOR

void usage() {
    std::printf("SR Upscale %s\n", srup_engine_version());
    std::printf(
        "usage:\n"
        "  srupscale-cli gpu\n"
        "  srupscale-cli info [--expect transformer|vae] [--full] <file.safetensors | result.png|.jpg|.jpeg|.webp> [...]\n"
        "  srupscale-cli vae-encode --vae <file> --in <tensors.safetensors> [--key bicubic] --out <out.safetensors> [--dump <stages.safetensors>] [--exact-input] [--reps N] [--profile]\n"
        "                    [--vae-precision fp16|bf16] [--check-finite]\n"
        "  srupscale-cli upscale <in> <out.png|.jpg|.jpeg|.webp> --transformer <file> --vae <file> [--scale 1|2|4|auto] [--creativity 4]\n"
        "  srupscale-cli true-size <picture> [...] [--scale 4]      (only measures, as --true-size does)\n"
        "  srupscale-cli upscale <file or folder> [...] --out-dir <folder> --transformer <file> --vae <file> [--suffix upscaled]\n"
        "                    [--type png|jpg|webp] [--recursive] [--overwrite] [the options below, except those of --colorize,\n"
#if SRUP_OLD_COLOR
        "                    --tone and --restore, --identity and --out-tensor]\n"
#else
        "                    --tone and --upscale-adapter, --identity and --out-tensor]\n"
#endif
        "                    [--t <t>] [--seed N] [--overlap 0.1] [--tiling auto|area|fitted|grid1024|whole]\n"
        "                    [--attention flash2|mea|int8|naive] [--int8 fused|dequant]\n"
        "                    [--identity] [--out-tensor <file.safetensors>] [--exact-input] [--no-record] [--metadata]\n"
        "                    [--quality 95] [--gemm cutlass|cutlass-sk] [--gpu <list>] [--vae-precision fp16|bf16]\n"
        "                    [--tile-pipeline on|off] [--small-faces] [--red-eye]\n"
        "                    [--true-size | --true-size-keep <percent>] [--ultra]\n"
        "                    [--output-size <pixels>|original [--output-by longest|shortest|width|height|area]]\n"
#if SRUP_OLD_COLOR
        "                    [--colorize <colour model.safetensors> [--colorize-strength 0..2] [--colorize-tone 0..1]\n"
        "                    [--colorize-local auto|0|1] [--colorize-local-batch 0|1..9] [--colorize-after-run]\n"
        "                    [--colorize-keep-loaded]]\n"
        "                    [--colorize <adapter.safetensors> [--colorize-strength 0..2] [--contrast 0..1]\n"
        "                    [--adapter-vae <official VAE>]] [--upscale-adapter <adapter.safetensors>]\n"
        "                    [--tone <adapter.safetensors> [--tone-highlights 0..2] [--tone-shadows 0..2] [--grey auto|yes|no]\n"
        "                    [--adapter-vae <official VAE>]] [--restore <adapter.safetensors> [--restore-weight 0..1]\n"
        "                    [--keep-tint 0..1] [--adapter-vae <official VAE>]]\n"
#else
        "                    [--colorize <signal or style> [--colorize-strength 0..2] [--contrast 0..1] [--film-grain 0..1]\n"
        "                     [--grey auto|yes|no]]\n"
        "                    [--tone <signal> [--tone-highlights 0..2] [--tone-shadows 0..2] [--grey auto|yes|no]]\n"
        "                    [--upscale-adapter <signal>] [--adapter-vae <official VAE>]\n"
#endif
        "                    --gpu: CUDA device indices as `gpu` lists them: 0 (the default), 1, 0,1, or all (every\n"
        "                    supported device); with several, each holds a copy of the models and takes tiles in turn\n"
        "      The output's extension sets the file type: PNG, JPEG (4:4:4, --quality 1-100, default 95) or lossless WebP\n"
        "      (at most 16383 x 16383 pixels). Each carries the parameter record (PNG in a text chunk, JPEG and WebP in\n"
        "      the XMP packet) unless --no-record. Each also says in its XMP that AI was used on it (IPTC Digital Source Type):\n"
        "      this one field stays with --no-record, and without --metadata, too.\n"
        "      --tile-pipeline: on (the default) runs the transformer on one tile while the VAE decodes the tile before\n"
        "      and encodes the tile after it: the same result, faster, for about 0.2 GiB more GPU memory (one stage at a\n"
        "      time where that memory is not free); off runs one stage at a time.\n"
        "      --tiling: area cuts the picture into the tiles that suit its shape best (--overlap 0.10 or more); auto (the\n"
        "      default) does too, but with the Flash model a picture that needs two tiles or more is upscaled whole, at\n"
        "      once, when the card is large enough (by its total memory) and the picture within Flash's limits (input\n"
        "      sides up to 2048, result sides up to 8192). whole asks for that at any size (Flash only); fitted is the\n"
        "      tile plan of versions up to 0.4.0, whose default overlap was 0.25 (name both to repeat an old result);\n"
        "      grid1024 is the reference's grid of 1024-pixel tiles.\n"
        "      --small-faces: finds faces too small to come out well and draws them again, larger, as Small face fix in\n"
        "      the app; everything around the heads stays as it is. A rebuilt face is a guess. With the 4B model,\n"
        "      at 2x and 4x. At 4x, blurred faces and the blurred background around them stay soft.\n"
        "      --red-eye: makes pupils that the flash has turned red dark again, before the upscale, as Red eye removal in\n"
        "      the app. Only in faces. Works at every scale and with every model.\n"
        "      --true-size: for soft scans. Measures how much detail the photo really holds, reduces it to that size and\n"
        "      upscales it from there, with a second pass where one does not reach --scale times the file; a sharp photo is\n"
        "      upscaled as always. --true-size-keep: the share of the side length to keep, by hand. With the 4B model.\n"
        "      --output-size: the size of the saved picture, by default its longest side; area 1024 is as many pixels as\n"
        "      1024 x 1024; original is the size of the input. The result is never enlarged beyond the upscale. --scale auto\n"
        "      picks the smallest scale that reaches the size, for each picture.\n"
        "      --out-dir: several pictures, with the models loaded once. Folders are scanned for every type Windows can\n"
        "      open (--recursive: their subfolders too, mirrored in the output folder), earlier results left out. Each\n"
        "      result is <name>_<suffix>.<type> in the output folder (made if needed); one that is already there is\n"
        "      left alone unless --overwrite, so a stopped batch continues where it ended. A picture that fails is\n"
        "      reported and the batch goes on; the exit code is then 1.\n"
#if SRUP_OLD_COLOR
        "      --colorize: colours a black-and-white picture. The colour model predicts the colour once from the source\n"
        "      (on the first --gpu, before the upscaler loads); the upscaler works on the picture as it is, and the\n"
        "      colour goes on the result's lightness. --colorize-tone (default 0.5) moves the colour model's input\n"
        "      half way to the tone of ordinary photographs (the result's tone never changes). --colorize-local: the\n"
        "      hinted local pass (3 x 3 tiles after the whole picture), by default when the colour model was trained\n"
        "      for it; its tiles run 9, 3 or 1 at a time, as free GPU memory allows (--colorize-local-batch: at most\n"
        "      that many). --colorize-after-run (a test of the application's order): the colour is predicted after the\n"
        "      upscale, with the upscaler still loaded; --colorize-keep-loaded keeps the colour model loaded through the\n"
        "      upscale and predicts once more after it (tests). The record names the colour model, strength, tone and local\n"
        "      pass (with its batch).\n"
        "      --colorize with an adapter of the 4B model: the upscaler itself colours the finished result, at its full\n"
        "      size, in about as many steps as the upscale has tiles; --adapter-vae (or --colorize-vae, its older name)\n"
        "      is needed when --vae is TAEF1. A guided colouriser is for photos in colour, faded or tinted: it looks at the\n"
        "      photo's own colours first, then the photo is upscaled without them and coloured. --contrast (default 0.5):\n"
        "      0 keeps the photo's tones, 1 gives it all of the contrast the first look proposes.\n"
        "      --upscale-adapter: colours and upscales in one go, with no steps after the upscale. The adapter of --colorize\n"
        "      paints the photo first, seen small and as a whole; the tiles of the upscale, which run with this adapter,\n"
        "      fit the paint to the borders of things. An adapter that only paints does so without this option too. The\n"
        "      files are LoRA adapters or signals. --grey as below; --contrast as above, but 0 by default\n"
        "      for a black-and-white or toned photo\n"
        "      --tone: generative recovery of blown-out highlights and clipped shadows with a tone adapter of the 4B model:\n"
        "      one step on the source, whose changes are laid on it before the upscale, so that the upscaler draws the\n"
        "      detail there; --tone-highlights and --tone-shadows set the strength (default 1; 0 is off). --grey: whether\n"
        "      the photo is a black-and-white or toned one, which keeps its own tint (auto measures it). With --colorize or\n"
        "      --restore the colours are chosen on the photo with its tones recovered.\n"
        "      --restore: gives a faded photo its colours back with a restoration adapter: one step on the source, whose\n"
        "      changes are laid on the result;\n"
        "      --keep-tint returns that share of the photo's own tint. Not together with --colorize.\n"
        "  srupscale-cli color <in> <out.png> --model <colour model.safetensors> [--gpu <index>|cpu] [--mode auto|always]\n"
        "                    [--weight 0..1] [--keep-tint 0..1] [--json <transform.json>]\n"
        "                    restores the colours of a faded print (no upscaling)\n"
        "  srupscale-cli color <in> <out.png> --model <adapter.safetensors> --transformer <4B file> --vae <file>\n"
        "                    [--weight 0..1] [--keep-tint 0..1] [the options of tone below, except --grey]\n"
        "                    the same with a restoration adapter of the 4B model\n"
#else
        "      --colorize: a signal or a style of the 4B model paints the photo in one step, seen small and as a whole, before\n"
        "      the upscale, whose tiles fit the paint to the borders of things. --colorize-strength: how strong the colors\n"
        "      are (default 1). --contrast: how much of the contrast the first look proposes the photo takes (default 0.5; 0\n"
        "      for a black-and-white or toned photo). --grey: whether the photo is a black-and-white or toned one (auto\n"
        "      measures it), whose tint is not shown to the model. A style that was taught with black-and-white photos only is\n"
        "      never shown a photo's colors. A signal that redraws the photo (blurry prints, black and white) replaces its\n"
        "      lightness too; a black-and-white one takes no --colorize-strength. --film-grain: how much of the photo's own grain\n"
        "      goes on the black-and-white result (default 0).\n"
        "      --upscale-adapter: the tiles of the upscale run with this signal, which keeps the paint inside the borders of\n"
        "      things; it needs --colorize.\n"
        "      --tone: recovers blown-out highlights and clipped shadows with a tone signal of the 4B model: one step on the\n"
        "      photo, whose changes are laid on it before the upscale, so that the upscaler draws the detail there;\n"
        "      --tone-highlights and --tone-shadows set the strength (default 1; 0 is off). A black-and-white or toned photo\n"
        "      (--grey) keeps its own tint. With --colorize the colors are chosen on the photo with its tones recovered.\n"
        "      --adapter-vae: the official VAE, for these when --vae is TAEF1.\n"
#endif
        "  srupscale-cli tone <in> <out.png> --model <adapter.safetensors> --transformer <4B file> --vae <file>\n"
        "                    [--highlights 0..2] [--shadows 0..2] [--grey auto|yes|no] [--adapter-vae <official VAE>]\n"
        "                    [--int8 fused|dequant] [--gpu <index>] [--dump <f.safetensors>] [--reps N]\n"
        "                    generative recovery of blown-out highlights and clipped shadows with a tone adapter of the 4B\n"
        "                    model (no upscaling)\n"
        "  srupscale-cli adapter-fields --model <adapter> --seen <a.png> --made <b.png> [--dump <f.safetensors>]\n"
        "                    [--apply <photo or upscale> <out.png>] [--photo <in.png>] [--seen-out <a.png>] [--grey auto|yes|no]\n"
        "                    [--highlights 0..2] [--shadows 0..2] [--weight 0..1] [--keep-tint 0..1] [--contrast 0..1]\n"
        "                    a test: what follows the pass of either adapter, on the CPU, from what the model saw and painted\n"
        "                    (pictures, or a --dump file with both); --photo makes what it is shown\n"
#if SRUP_OLD_COLOR
        "  srupscale-cli colorize <in> <out.png> --model <colour model.safetensors> [--gpu <index>] [--input-size 512]\n"
        "                    [--tone 0.5] [--local auto|0|1] [--strength 1] [--dump <ab.safetensors>] [--reps N] [--profile]\n"
        "                    [--dump-features <f.safetensors>]\n"
        "                    colours a black-and-white picture (no upscaling)\n"
        "  srupscale-cli colorize <in> <out.png> --model <adapter.safetensors> --transformer <4B file> --vae <file>\n"
        "                    [--official-vae <file>] [--int8 fused|dequant] [--tiling fitted|grid1024] [--gpu <index>]\n"
        "                    [--strength 1] [--contrast 0.5] [--dump <ab.safetensors>] [--reps N]\n"
        "                    the same with an adapter of the 4B model, at the picture's own size\n"
        "  srupscale-cli colorize <in> <out.png> --ab-in <ab.safetensors> [--strength 1] [--dump <f.safetensors>]\n"
        "                    puts a saved chroma (from --dump) on a picture, such as the upscaled result (CPU only)\n"
#endif
        "  srupscale-cli convrot-check --int8 <INT8 ConvRot file> --bf16 <BF16 file> [--bar 0.999] [--out <list.tsv>]\n"
        "  srupscale-cli bicubic-tile --in <image> --scale <s> --row <r> --col <c> --out <file.safetensors>\n"
        "  srupscale-cli wavelet --in <image> --scale <s> --blend <file.safetensors> --out <file.safetensors> | --size <N>\n"
        "  srupscale-cli na-bench [--h 56] [--w 56] [--heads 20] [--window 31] [--reps 20]\n"
        "  srupscale-cli w8a8-check --transformer <INT8 ConvRot file> [--tokens 4096] [--reps 5] [--out <list.tsv>] [--sweep]\n"
        "  srupscale-cli predict --transformer <file> --in <tile.safetensors> [--key lq] [--t <t>] --out <out.safetensors>\n"
        "                    [--vae <file>] [--attention flash2|mea|int8|naive] [--int8 fused|dequant] [--dump <stages.safetensors> [--dump-blocks 0,1,24,49]] [--reps N] [--graph] [--no-graphs]\n"
        "                    [--gemm cutlass|cutlass-sk] [--adapter <file>]\n"
#if SRUP_OLD_COLOR
        "  srupscale-cli adapter-colorize <in> <out.png> --adapter <file> --transformer <file> --vae <file> [--int8 fused|dequant]\n"
        "                    [--fixed-tiles] [--dump <ab.safetensors>] [--dump-passes <folder>] [--check-upscale <picture>]\n"
        "                    [--vae-precision fp16|bf16] [--attention ...] [--gpu <index>] [--reps N] [--no-graphs]\n"
        "                    a test: the same past the C interface, with each pass's values and checks of the upscale\n"
#endif
        "  srupscale-cli vae-decode --vae <file> --in <tensors.safetensors> [--key corrected] --out <out.safetensors> [--reps N] [--profile]\n"
        "                    [--vae-precision fp16|bf16] [--check-finite]\n"
        "  srupscale-cli video <in> <out.mp4|.mkv> --mode hd|fullhd|2x|4x [--codec h264|h265] [--bits 8|10]\n"
        "                    [--encoder auto|nvidia|windows] [--quality compact|standard|high|maximum] [--resume] [--overwrite]\n"
        "                    [--no-audio] [--bicubic] [--rewrite] [--list-folder <dir>] [--quiet] [--stop-after <frames>]\n"
        "                    makes a video in one of the four output modes, audio and subtitles copied; the output is written\n"
        "                    about once a second and named <name>.partial.<ext> until it is finished; after Ctrl+C or a crash\n"
        "                    --resume continues where it stopped (an MP4 then ends fragmented; --rewrite makes it standard).\n"
        "                    --transformer <file> --vae <file> [--creativity 0..8] [--gpu N] [--int8 fused|dequant]: the model makes\n"
        "                    each frame as one picture (exact 2x and 4x at that scale; other sizes resampled, then scale 1);\n"
        "                    --bicubic: a bicubic stand-in, no GPU.\n");
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.push_back(utf8_from_wide(argv[i]));
    if (args.empty()) {
        usage();
        try {
            print_gpu();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
        }
        return 0;
    }
    std::string cmd = args[0];
    args.erase(args.begin());
    // Test aid (a smaller card): SRUP_TEST_HOLD_GIB=x holds x GiB of device 0 in this process, written, for the whole
    // command, outside the engine's accounting, as another program's memory would be (in this process, so that
    // Windows counts it in this process's budget: another process's idle memory would be evicted instead).
    void* test_hold = nullptr;
    if (char h[32]; GetEnvironmentVariableA("SRUP_TEST_HOLD_GIB", h, sizeof h) > 0) {
        const size_t bytes = static_cast<size_t>(std::atof(h) * 1073741824.0);
        if (bytes && cudaMalloc(&test_hold, bytes) == cudaSuccess) {
            cudaMemset(test_hold, 1, bytes);
            cudaDeviceSynchronize();
            size_t f = 0, t = 0;
            cudaMemGetInfo(&f, &t);
            std::printf("test: holding %.2f GiB of GPU 0; %.2f GiB free\n", bytes / 1073741824.0, f / 1073741824.0);
        }
    }
    try {
        if (cmd == "gpu") {
            print_gpu();
            return 0;
        }
        if (cmd == "info") return cmd_info(args);
        if (cmd == "vae-encode") return cmd_vae_encode(args);
        if (cmd == "vae-decode") return cmd_vae_decode(args);
        if (cmd == "predict") return cmd_predict(args);
        if (cmd == "upscale") return cmd_upscale(args);
        if (cmd == "true-size") return cmd_true_size(args);
        if (cmd == "tone") return cmd_tone(args);
        if (cmd == "adapter-fields") return cmd_adapter_fields(args);
#if SRUP_OLD_COLOR
        if (cmd == "color") return cmd_color(args);
        if (cmd == "colorize") return cmd_colorize(args);
        if (cmd == "adapter-colorize") return cmd_adapter_colorize(args);
#else
        if (cmd == "color" || cmd == "colorize" || cmd == "adapter-colorize")
            throw UsageError(cmd + kNoOldColor + "; upscale --colorize colors a photo with a signal or a style", false);
#endif
        if (cmd == "convrot-check") return cmd_convrot_check(args);
        if (cmd == "bicubic-tile") return cmd_bicubic_tile(args);
        if (cmd == "window-table") return cmd_window_table(args);
        if (cmd == "video") return cmd_video(args);
        if (cmd == "wavelet") return cmd_wavelet(args);
        if (cmd == "na-bench") return cmd_na_bench(args);
        if (cmd == "w8a8-check") return cmd_w8a8_check(args);
        if (cmd == "help" || cmd == "--help" || cmd == "-h" || cmd == "/?") {
            usage();
            return 0;
        }
        throw UsageError("unknown command " + cmd);
    } catch (const UsageError& e) {
        if (e.show_usage) usage();  // first, so that the error is the last thing on the screen
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
