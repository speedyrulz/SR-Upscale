// C interface of the colourisers' models (srup.h, "colourisation"; colorize.h). With SRUP_OLD_COLOR only: without it
// api_old_color_off.cpp has these functions.
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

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

srup_colorize_options default_options() {
    srup_colorize_options o;
    srup_colorize_options_init(&o);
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
        } catch (const HostOutOfMemory&) {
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

srup_status srup_colorize_model_get_info(const srup_colorize_model* m, srup_colorize_model_info* out) {
    return api_guard([&] {
        if (!m || !m->model || !size_ok(out)) return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_model_get_info: bad argument");
        srup_colorize_model_info i;
        srup_colorize_model_info_init(&i);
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

}  // extern "C"
