// C interface of the colouriser (srup.h, "colourisation"; colorize.h).
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

#include "adapter_fields.h"
#include "api_internal.h"
#include "api_objects.h"
#include "colorize.h"

struct srup_colorize_model {
    std::unique_ptr<srup::Colorizer> model;
    std::mutex busy;  // one prediction at a time (the scratch buffers are the model's own)
};

using namespace srup;

namespace {

void copy_text(char* dst, size_t n, const std::string& s) {
    const size_t k = std::min(n - 1, s.size());
    std::memcpy(dst, s.data(), k);
    dst[k] = 0;
}

srup_colorize_model_info default_info() {
    srup_colorize_model_info i{};
    i.size = sizeof i;
    i.device = -1;
    i.input_size = SRUP_COLORIZE_INPUT;
    return i;
}

srup_colorize_options default_options() {
    srup_colorize_options o{};
    o.size = sizeof o;
    o.tone = SRUP_COLORIZE_TONE;
    o.local = -1;
    o.local_batch = 0;
    return o;
}

srup_colorize_apply_options default_apply() {
    srup_colorize_apply_options o{};
    o.size = sizeof o;
    o.strength = 1.0f;
    o.contrast = 1.0f;
    return o;
}

// Selects `device` for the current thread for the lifetime of the guard, then restores the previous one (as in
// api_color.cpp).
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || device >= count) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device " + std::to_string(device));
        }
        cudaGetDevice(&prev_);
        const cudaError_t e = cudaSetDevice(device);
        if (e != cudaSuccess) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, std::string("cannot use CUDA device ") + std::to_string(device) + ": " +
                                                 cudaGetErrorString(e));
        }
    }
    ~DeviceScope() { cudaSetDevice(prev_); }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int prev_ = 0;
};

}  // namespace

extern "C" {

srup_status srup_colorize_model_load(const wchar_t* path, int32_t device, srup_colorize_model** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!path || !out || device < -1) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_model_load: bad argument");
        if (device < 0) return api_fail(SRUP_E_UNSUPPORTED_SETTING, "the colouriser needs a CUDA device");
        const std::filesystem::path p(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec))
            return api_fail(SRUP_E_NOT_FOUND, "colour model not found: " + utf8_from_wide(p.wstring()));
        DeviceScope scope(device);
        auto h = std::make_unique<srup_colorize_model>();
        try {
            h->model = std::make_unique<Colorizer>(p, device);
        } catch (const CudaError&) {
            throw;
        } catch (const DeviceOutOfMemory&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& e) {
            return api_fail(SRUP_E_UNSUPPORTED_FILE, std::string("colour model: ") + e.what());
        }
        *out = h.release();
        return SRUP_OK;
    });
}

void srup_colorize_model_destroy(srup_colorize_model* m) {
    if (!m) return;
    if (m->model) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(m->model->device());
        m->model.reset();
        cudaSetDevice(prev);
    }
    delete m;
}

void srup_colorize_model_info_init(srup_colorize_model_info* info) {
    if (info) *info = default_info();
}

srup_status srup_colorize_model_get_info(const srup_colorize_model* m, srup_colorize_model_info* out) {
    return api_guard([&] {
        if (!m || !m->model || !size_ok(out)) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_model_get_info: bad argument");
        srup_colorize_model_info i = default_info();
        copy_text(i.id, sizeof i.id, m->model->id());
        copy_text(i.name, sizeof i.name, m->model->name());
        copy_text(i.description, sizeof i.description, m->model->description());
        i.device = m->model->device();
        i.weight_bytes = m->model->weight_bytes();
        i.local_pass = m->model->local_pass() ? 1 : 0;
        write_struct(out, i);
        return SRUP_OK;
    });
}

void srup_colorize_options_init(srup_colorize_options* o) {
    if (o) *o = default_options();
}

namespace {
// The options checked against the model and the picture: the input size and whether the local pass runs.
srup_status resolve(const char* fn, const srup_colorize_model* m, const srup_image* img, const srup_colorize_options& opt,
                    int* S, bool* local) {
    const std::string f(fn);
    if (!m || !m->model || !img) return api_fail(SRUP_E_INVALID_ARGUMENT, f + ": bad argument");
    if (img->img.width <= 0 || img->img.height <= 0) return api_fail(SRUP_E_INVALID_ARGUMENT, f + ": empty image");
    *S = opt.input_size == 0 ? SRUP_COLORIZE_INPUT : opt.input_size;
    if (*S < 64 || *S > SRUP_COLORIZE_MAX_INPUT || *S % 32 != 0)
        return api_fail(SRUP_E_INVALID_ARGUMENT, f + ": input_size must be a multiple of 32 from 64 to 1024");
    if (!(opt.tone >= 0.0f && opt.tone <= 1.0f)) return api_fail(SRUP_E_INVALID_ARGUMENT, f + ": tone must be 0 to 1");
    if (opt.local < -1 || opt.local > 1) return api_fail(SRUP_E_INVALID_ARGUMENT, f + ": local must be -1, 0 or 1");
    const bool big = img->img.width >= kColorizeLocalMin && img->img.height >= kColorizeLocalMin;
    if (opt.local == 1 && !m->model->local_pass())
        return api_fail(SRUP_E_UNSUPPORTED_SETTING, f + ": this colour model was not trained for the local pass");
    if (opt.local == 1 && !big)
        return api_fail(SRUP_E_INVALID_ARGUMENT, f + ": the local pass needs a picture of at least 16 pixels each way");
    *local = opt.local == 1 || (opt.local == -1 && m->model->local_pass() && big);
    return SRUP_OK;
}
}  // namespace

srup_status srup_colorize_chroma_size(const srup_colorize_model* m, const srup_image* img,
                                      const srup_colorize_options* o, int32_t* width, int32_t* height) {
    return api_guard([&] {
        if (!width || !height) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_chroma_size: bad argument");
        const srup_colorize_options opt = read_struct(o, default_options());
        int S = 0;
        bool local = false;
        const srup_status st = resolve("srup_colorize_chroma_size", m, img, opt, &S, &local);
        if (st != SRUP_OK) return st;
        int w = 0, h = 0;
        Colorizer::chroma_size(img->img.width, img->img.height, S, local, &w, &h);
        *width = w;
        *height = h;
        return SRUP_OK;
    });
}

srup_status srup_colorize_predict(srup_colorize_model* m, const srup_image* img, const srup_colorize_options* o,
                                  float* ab, size_t ab_count) {
    return api_guard([&] {
        if (!ab) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_predict: bad argument");
        const srup_colorize_options opt = read_struct(o, default_options());
        int S = 0;
        bool local = false;
        const srup_status st = resolve("srup_colorize_predict", m, img, opt, &S, &local);
        if (st != SRUP_OK) return st;
        int w = 0, h = 0;
        Colorizer::chroma_size(img->img.width, img->img.height, S, local, &w, &h);
        if (ab_count < 2 * static_cast<size_t>(w) * h)
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_predict: ab needs 2 x the chroma size floats "
                                                     "(srup_colorize_chroma_size)");
        std::unique_lock<std::mutex> lk(m->busy, std::try_to_lock);
        if (!lk.owns_lock()) return api_fail(SRUP_E_BUSY, "srup_colorize_predict: the model is busy");
        DeviceScope scope(m->model->device());
        if (opt.local_batch < 0 || opt.local_batch > 9)
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_predict: local_batch must be 0 to 9");
        m->model->predict(img->img.rgb.data(), img->img.width, img->img.height, S, opt.tone, local, ab, nullptr,
                          opt.local_batch == 0 ? 9 : opt.local_batch);
        return SRUP_OK;
    });
}

srup_status srup_colorize_get_last(srup_colorize_model* m, srup_colorize_last* out) {
    return api_guard([&] {
        if (!m || !m->model || !size_ok(out)) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_get_last: bad argument");
        std::lock_guard<std::mutex> lk(m->busy);
        const Colorizer::LastRun& r = m->model->last();
        srup_colorize_last l{};
        l.size = sizeof l;
        l.local = r.local ? 1 : 0;
        l.local_batch = r.local ? r.batch : 0;
        l.local_fallback = r.fallback ? 1 : 0;
        l.free_before = r.free_before;
        l.free_low = r.free_low;
        l.working_bytes = r.working;
        write_struct(out, l);
        return SRUP_OK;
    });
}

void srup_colorize_apply_options_init(srup_colorize_apply_options* o) {
    if (o) *o = default_apply();
}

srup_status srup_colorize_apply(const float* ab, int32_t ab_width, int32_t ab_height,
                                const srup_colorize_apply_options* o, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        if (!ab || ab_width <= 0 || ab_height <= 0 || width < 0 || height < 0 || (width && height && !rgb))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: bad argument");
        const srup_colorize_apply_options opt = read_struct(o, default_apply());
        const int fw = opt.full_width ? opt.full_width : width, fh = opt.full_height ? opt.full_height : height;
        if (opt.x < 0 || opt.y < 0 || static_cast<int64_t>(opt.x) + width > fw || static_cast<int64_t>(opt.y) + height > fh)
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: the rectangle is outside the picture");
        if (!(opt.strength >= 0.0f && opt.strength <= 2.0f))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: strength must be 0..2");
        if (!(opt.contrast >= 0.0f && opt.contrast <= 1.0f))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: contrast must be 0..1");
        const bool curved = opt.curve && opt.contrast > 0.0f;
        RestoreCurve curve;
        if (curved) {
            curve = read_curve(opt.curve, "srup_colorize_apply");
            // between the knots both are straight, so this is the same share everywhere
            if (opt.contrast < 1.0f)
                for (int i = 0; i < curve.points; ++i) curve.y[i] = curve.x[i] + opt.contrast * (curve.y[i] - curve.x[i]);
        }
        colorize_apply(ab, ab_width, ab_height, opt.strength, rgb, width, height, opt.x, opt.y, fw, fh, curved ? &curve : nullptr);
        return SRUP_OK;
    });
}

}  // extern "C"
