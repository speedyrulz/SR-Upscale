// C interface of the colour restoration (srup.h, "colour restoration"; color_restore.h).
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

#include "api_internal.h"
#include "api_objects.h"
#include "color_restore.h"

struct srup_color_model {
    std::unique_ptr<srup::ColorModel> model;
    std::mutex busy;  // one prediction at a time (the device buffers are the model's own)
};

using namespace srup;

namespace {

void copy_text(char* dst, size_t n, const std::string& s) {
    const size_t k = std::min(n - 1, s.size());
    std::memcpy(dst, s.data(), k);
    dst[k] = 0;
}

srup_color_model_info default_info() {
    srup_color_model_info i{};
    i.size = sizeof i;
    i.device = -1;
    return i;
}

srup_color_transform identity_transform() {
    srup_color_transform t{};
    t.size = sizeof t;
    t.dmax = 4.0f;
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < SRUP_COLOR_KNOTS; ++k) t.curve[c][k] = t.dmax * static_cast<float>(k) / (SRUP_COLOR_KNOTS - 1);
    t.matrix[0] = t.matrix[4] = t.matrix[8] = 1.0f;
    return t;
}

srup_color_apply_options default_apply() {
    srup_color_apply_options o{};
    o.size = sizeof o;
    o.weight = 1.0f;
    return o;
}

ColorTransform to_internal(const srup_color_transform& t) {
    ColorTransform r;
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < kColorKnots; ++k) r.curves[c][k] = t.curve[c][k];
    r.dmax = t.dmax;
    for (int i = 0; i < 9; ++i) r.matrix[i] = t.matrix[i];
    for (int i = 0; i < 3; ++i) r.offset[i] = t.offset[i];
    r.change = t.change;
    r.residual = t.residual;
    r.chroma_out = t.chroma_out;
    r.white = t.white;
    r.tone_shift = t.tone_shift;
    r.auto_score = t.auto_score;
    r.auto_weight = t.auto_weight;
    return r;
}

srup_color_transform to_public(const ColorTransform& t) {
    srup_color_transform r = identity_transform();
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < kColorKnots; ++k) r.curve[c][k] = t.curves[c][k];
    r.dmax = t.dmax;
    for (int i = 0; i < 9; ++i) r.matrix[i] = t.matrix[i];
    for (int i = 0; i < 3; ++i) r.offset[i] = t.offset[i];
    r.change = t.change;
    r.residual = t.residual;
    r.chroma_out = t.chroma_out;
    r.white = t.white;
    r.tone_shift = t.tone_shift;
    r.auto_score = t.auto_score;
    r.auto_weight = t.auto_weight;
    return r;
}

// Selects `device` for the current thread for the lifetime of the guard, then restores the previous one.
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        if (device < 0) return;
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
        active_ = true;
    }
    ~DeviceScope() {
        if (active_) cudaSetDevice(prev_);
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int prev_ = 0;
    bool active_ = false;
};

}  // namespace

extern "C" {

srup_status srup_color_model_load(const wchar_t* path, int32_t device, srup_color_model** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!path || !out || device < -1) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_color_model_load: bad argument");
        const std::filesystem::path p(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return api_fail(SRUP_E_NOT_FOUND, "colour model not found: " + utf8_from_wide(p.wstring()));
        DeviceScope scope(device);
        auto h = std::make_unique<srup_color_model>();
        try {
            h->model = std::make_unique<ColorModel>(p, device);
        } catch (const CudaError&) {
            throw;
        } catch (const DeviceOutOfMemory&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const HostOutOfMemory&) {
            throw;
        } catch (const std::exception& e) {
            return api_fail(SRUP_E_UNSUPPORTED_FILE, std::string("colour model: ") + e.what());
        }
        *out = h.release();
        return SRUP_OK;
    });
}

void srup_color_model_destroy(srup_color_model* m) { delete m; }

void srup_color_model_info_init(srup_color_model_info* info) {
    if (info) *info = default_info();
}

srup_status srup_color_model_get_info(const srup_color_model* m, srup_color_model_info* out) {
    return api_guard([&] {
        if (!m || !m->model || !size_ok(out)) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_color_model_get_info: bad argument");
        srup_color_model_info i = default_info();
        copy_text(i.id, sizeof i.id, m->model->id());
        copy_text(i.name, sizeof i.name, m->model->name());
        i.kept_tint = m->model->kept_tint();
        i.device = m->model->device();
        write_struct(out, i);
        return SRUP_OK;
    });
}

void srup_color_transform_init(srup_color_transform* t) {
    if (t) *t = identity_transform();
}

srup_status srup_color_predict(srup_color_model* m, const srup_image* img, srup_color_transform* out) {
    return api_guard([&] {
        if (!m || !m->model || !img || !size_ok(out))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_color_predict: bad argument");
        if (img->img.width <= 0 || img->img.height <= 0) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_color_predict: empty image");
        std::lock_guard<std::mutex> lk(m->busy);
        const ColorTransform t = m->model->predict(img->img.rgb.data(), img->img.width, img->img.height);
        write_struct(out, to_public(t));
        return SRUP_OK;
    });
}

void srup_color_apply_options_init(srup_color_apply_options* o) {
    if (o) *o = default_apply();
}

srup_status srup_color_apply(const srup_color_transform* t, const srup_color_apply_options* o, float* rgb, size_t pixels) {
    return api_guard([&] {
        if (!size_ok(t) || t->size < offsetof(srup_color_transform, change) || (pixels && !rgb))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_color_apply: bad argument");
        const srup_color_apply_options opt = read_struct(o, default_apply());
        srup_color_transform full;
        srup_color_transform_init(&full);
        full = read_struct(t, full);  // a caller's older, shorter struct is not read past its end
        if (!(full.dmax > 0.0f)) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_color_apply: dmax must be positive");
        color_apply(to_internal(full), opt.weight, opt.keep_tint, rgb, pixels);
        return SRUP_OK;
    });
}

}  // extern "C"
