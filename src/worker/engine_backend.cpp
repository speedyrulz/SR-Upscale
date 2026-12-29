// The backend on the SR Upscale engine (srup.h).
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "api_objects.h"  // srup_job's ModelBinding: the C interface shows it only as a finished record
#include "backend.h"
#include "models.h"
#include "srup.h"

namespace srup {

namespace {

// Host memory for the computed tiles of one picture (6 bytes a pixel); an overlap near 1 would take any amount.
constexpr uint64_t kMaxTileBytes = uint64_t(8) << 30;

Status engine_status(srup_status s) {
    if (s == SRUP_OK) return {};
    const std::string text = std::string(srup_status_name(s)) + ": " + srup_last_error_message();
    switch (s) {
        case SRUP_CANCELLED: return {kCancelled, ""};
        case SRUP_E_INVALID_ARGUMENT:
        case SRUP_E_UNSUPPORTED_SETTING: return {"invalid", text};
        case SRUP_E_DEVICE_OUT_OF_MEMORY:
        case SRUP_E_HOST_OUT_OF_MEMORY: return {"out_of_memory", text};
        case SRUP_E_DEVICE_LOST: return {"device_lost", text};
        default: return {"engine", text};
    }
}

// Passes a Cancel on to the engine's own token while it lives.
class EngineCancel {
public:
    explicit EngineCancel(Cancel& c) : c_(c) {
        srup_cancel_create(&token_);
        c_.set_hook([this] { srup_cancel_request(token_); });
    }
    ~EngineCancel() {
        c_.set_hook(nullptr);
        srup_cancel_destroy(token_);
    }
    EngineCancel(const EngineCancel&) = delete;
    EngineCancel& operator=(const EngineCancel&) = delete;
    srup_cancel* token() const { return token_; }

private:
    Cancel& c_;
    srup_cancel* token_ = nullptr;
};

// The names are those of the result's record (record.cpp).
wire::Json binding_json(const ModelBinding& b) {
    wire::Json t = wire::Json::object(), v = wire::Json::object(), j = wire::Json::object();
    t.set("name", b.transformer_name), t.set("fingerprint", b.transformer.fingerprint);
    t.set("bytes", static_cast<uint64_t>(b.transformer.file_bytes));
    t.set("generation", b.transformer.generation == SRUP_GEN_A ? "A" : "B");
    t.set("variant", b.transformer.variant == SRUP_VARIANT_FLASH ? "Flash"
                     : b.transformer.variant == SRUP_VARIANT_4B  ? "4B"
                                                                 : "other");
    t.set("precision", b.transformer.precision == SRUP_PRECISION_BF16 ? "bf16" : "int8-convrot");
    v.set("name", b.vae_name), v.set("fingerprint", b.vae.fingerprint);
    v.set("bytes", static_cast<uint64_t>(b.vae.file_bytes));
    v.set("layout", b.vae.vae_layout == SRUP_VAE_TAEF1 ? "taef1"
                    : b.vae.vae_layout == SRUP_VAE_BFL ? "bfl"
                                                       : "diffusers");
    v.set("precision", srup_vae_precision_name(b.vae_precision));
    j.set("engine", srup_engine_version()), j.set("transformer", std::move(t)), j.set("vae", std::move(v));
    j.set("int8_path", b.int8_path == 1 ? "fused" : b.int8_path == 2 ? "dequant" : "none");
    // of a picture; null when only a model is loaded
    j.set("timestep", b.bound ? wire::Json(static_cast<double>(b.timestep)) : wire::Json());
    j.set("attention", b.bound ? wire::Json(b.attention) : wire::Json());
    return j;
}

srup_tiling tiling_of(const std::string& s) {
    return s == "area"       ? SRUP_TILING_AREA
           : s == "grid1024" ? SRUP_TILING_GRID1024
           : s == "whole"    ? SRUP_TILING_WHOLE
                             : SRUP_TILING_FITTED;
}

struct JobDeleter {
    void operator()(srup_job* j) const { srup_job_destroy(j); }
};
using JobPtr = std::unique_ptr<srup_job, JobDeleter>;

class EngineRendered : public Rendered {
public:
    explicit EngineRendered(JobPtr job) : job_(std::move(job)) { binding = binding_json(job_->job->binding); }

    Status blend(const wire::PartRect& r, float* rgb, Cancel& cancel) override {
        const EngineCancel c(cancel);
        srup_blend_options o;
        srup_blend_options_init(&o);
        o.region = {r.x, r.y, r.w, r.h};
        o.format = SRUP_FORMAT_RGB_F32;
        o.pixels = rgb;
        o.stride = static_cast<size_t>(r.w) * 3 * sizeof(float);
        return engine_status(srup_job_blend(job_.get(), &o, c.token()));
    }

private:
    JobPtr job_;
};

class EngineBackend : public Backend {
public:
    EngineBackend(const std::string& dir, int device) : dir_(dir), store_(dir, base_url()), device_(device) {}
    ~EngineBackend() override { unload(false); }

    wire::Json gpu() override {
        srup_device_info d{};
        d.size = sizeof d;
        if (srup_device_get_info(device_, &d) != SRUP_OK) return {};
        std::string driver;
        std::ifstream("/sys/module/nvidia/version") >> driver;
        wire::Json j = wire::Json::object();
        j.set("name", d.name), j.set("memory", static_cast<uint64_t>(d.total_bytes));
        j.set("compute", std::to_string(d.cc_major) + "." + std::to_string(d.cc_minor));
        j.set("driver", driver);
        return j;
    }

    Status check(const PictureSettings& s, int* tiles) override {
        srup_grid g{};
        g.size = sizeof g;
        const srup_status st = srup_grid_compute_ex(s.width, s.height, s.scale, s.overlap, tiling_of(s.tiling), &g);
        if (st != SRUP_OK) return engine_status(st);
        if (static_cast<uint64_t>(g.tile_pixels) * 6 > kMaxTileBytes)
            return {"too_large", "too many tiles; lower the overlap"};
        *tiles = g.tile_count;
        return {};
    }

    Status load(const LoadSettings& s, Cancel& cancel, const LoadProgress& progress, wire::Json* binding) override {
        unload(false);
        const ModelFile *t = find_model(s.model), *v = find_model(s.vae);
        std::string t_path, v_path;
        if (const Status st = store_.get(*t, cancel, progress, &t_path); !st.ok()) return st;
        if (const Status st = store_.get(*v, cancel, progress, &v_path); !st.ok()) return st;

        const std::wstring tw = std::filesystem::path(t_path).wstring(), vw = std::filesystem::path(v_path).wstring();
        struct Loading {
            const LoadProgress& progress;
            const ModelFile& file;
            uint64_t bytes;
        } loading{progress, *t, t->bytes + v->bytes};
        const EngineCancel c(cancel);
        srup_engine_options o;
        srup_engine_options_init(&o);
        o.transformer_path = tw.c_str(), o.vae_path = vw.c_str();
        o.device = device_;
        o.int8 = s.int8_path == "fused"     ? SRUP_INT8_FUSED
                 : s.int8_path == "dequant" ? SRUP_INT8_DEQUANT
                                            : SRUP_INT8_DEFAULT;
        o.vae_precision = s.vae_precision == "bf16" ? SRUP_VAE_BF16 : SRUP_VAE_FP16;
        o.progress_user = &loading;
        o.progress = [](void* user, double fraction) {
            const Loading& l = *static_cast<Loading*>(user);
            l.progress("load", l.file.name, static_cast<uint64_t>(fraction * static_cast<double>(l.bytes)), l.bytes);
        };
        if (const Status st = engine_status(srup_engine_load(&o, c.token(), &engine_)); !st.ok()) return st;

        ModelBinding b;
        srup_file_info_init(&b.transformer);
        srup_file_info_init(&b.vae);
        srup_engine_get_file_info(engine_, &b.transformer, &b.vae);
        srup_engine_get_vae_precision(engine_, &b.vae_precision);
        b.transformer_name = t->name, b.vae_name = v->name;
        b.int8_path = b.transformer.precision == SRUP_PRECISION_BF16 ? 0 : o.int8 == SRUP_INT8_DEQUANT ? 2 : 1;
        *binding = binding_json(b);
        return {};
    }

    void unload(bool device_lost) override {
        if (engine_) srup_engine_destroy(engine_);
        engine_ = nullptr;
        if (device_lost) srup_device_release(device_);  // without it the next load would meet the same dead context
    }

    Status run(const PictureSettings& s, std::shared_ptr<const uint8_t[]> rgb, Cancel& cancel,
               const std::function<void(int)>& on_tile, std::unique_ptr<Rendered>* out) override {
        srup_job_settings set;
        srup_job_settings_init(&set);
        set.scale = s.scale, set.creativity = s.creativity;
        set.timestep = static_cast<float>(s.timestep), set.overlap = s.overlap;
        set.attention = s.attention == "flash2" ? SRUP_ATTENTION_FLASH2
                        : s.attention == "mea"  ? SRUP_ATTENTION_MEA
                        : s.attention == "int8" ? SRUP_ATTENTION_INT8
                                                : SRUP_ATTENTION_DEFAULT;
        set.exact_input = s.exact_input, set.seed = s.seed;
        set.tiling = tiling_of(s.tiling);
        // What the protocol does not name, as every worker so far has it, whatever this engine's defaults are: the timestep of the
        // usual creativity scale, and each tile with the brightness that the model gave it.
        set.gentle = 0, set.own_tones = 1;

        srup_image* image = nullptr;
        srup_status st = srup_image_from_pixels(s.width, s.height, SRUP_FORMAT_RGB8, rgb.get(),
                                                static_cast<size_t>(s.width) * 3, &image);
        if (st != SRUP_OK) return engine_status(st);
        rgb.reset();
        srup_job* made = nullptr;
        st = srup_job_create(image, &set, &made);
        const Status created = engine_status(st);  // before the next call into the engine clears the message
        srup_image_destroy(image);
        if (!created.ok()) return created;
        JobPtr job(made);

        const EngineCancel c(cancel);
        srup_run_options o;
        srup_run_options_init(&o);
        o.tile_pipeline = s.tile_pipeline;
        o.user = const_cast<std::function<void(int)>*>(&on_tile);
        o.on_tile = [](void* user, srup_job* j, const srup_tile_result*) {
            (*static_cast<const std::function<void(int)>*>(user))(srup_job_tiles_done(j));
        };
        if (const Status run = engine_status(srup_engine_run(engine_, job.get(), &o, c.token())); !run.ok()) return run;
        *out = std::make_unique<EngineRendered>(std::move(job));
        return {};
    }

private:
    // For tests: where the model files come from instead of their own addresses. The hashes must match all the same.
    static std::string base_url() {
        const char* v = std::getenv("SRUP_WORKER_BASE_URL");
        return v ? v : "";
    }

    std::string dir_;
    ModelStore store_;
    const int device_;
    srup_engine* engine_ = nullptr;
};

}  // namespace

std::unique_ptr<Backend> make_engine_backend(const std::string& models_dir, int device) {
    return std::make_unique<EngineBackend>(models_dir, device);
}

}  // namespace srup
