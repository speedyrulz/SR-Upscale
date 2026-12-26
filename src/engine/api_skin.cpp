// C interface of the skin tones (srup.h, "skin tones"; skin_tones.h, skin_finder.h).
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

#include "api_internal.h"
#include "api_objects.h"
#include "device.h"
#include "skin_finder.h"
#include "skin_tones.h"

struct srup_skin_model {
    std::unique_ptr<srup::SkinFinder> finder;
    std::mutex busy;  // one picture at a time
};
struct srup_skin_map {
    srup::SkinMap map;
    srup_skin_map_info info{};
};

using namespace srup;

namespace {

[[noreturn]] void bad(const char* msg) { throw ApiError(SRUP_E_INVALID_ARGUMENT, msg); }

// Selects `device` for the current thread for the lifetime of the guard, then restores the previous one.
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || device >= count) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device " + std::to_string(device));
        }
        cudaGetDevice(&prev_);
        if (const cudaError_t e = cudaSetDevice(device); e != cudaSuccess) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "cannot use CUDA device " + std::to_string(device) + ": " + cudaGetErrorString(e));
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

bool good_level(int32_t level) { return level >= SRUP_SKIN_OFF && level <= SRUP_SKIN_HIGH; }

}  // namespace

extern "C" {

srup_status srup_skin_model_load(const wchar_t* path, int32_t device, srup_skin_model** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!path || !out || device < -1) bad("srup_skin_model_load: bad argument");
        if (device == -1) return api_fail(SRUP_E_UNSUPPORTED_SETTING, "the skin finder needs a CUDA device");
        const std::filesystem::path p(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return api_fail(SRUP_E_NOT_FOUND, "skin finder not found: " + utf8_from_wide(p.wstring()));
        DeviceScope scope(device);
        auto h = std::make_unique<srup_skin_model>();
        try {
            h->finder = std::make_unique<SkinFinder>(p, device);
        } catch (const CudaError&) {
            throw;
        } catch (const DeviceOutOfMemory&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const HostOutOfMemory&) {
            throw;
        } catch (const std::exception& e) {
            return api_fail(SRUP_E_UNSUPPORTED_FILE, std::string("skin finder: ") + e.what());
        }
        *out = h.release();
        return SRUP_OK;
    });
}

void srup_skin_model_destroy(srup_skin_model* m) {
    if (!m) return;
    api_guard([&] {
        {
            std::lock_guard<std::mutex> lock(m->busy);
            DeviceScope scope(m->finder->device());
            m->finder.reset();
        }
        delete m;
        return SRUP_OK;
    });
}

void srup_skin_map_info_init(srup_skin_map_info* info) {
    if (!info) return;
    std::memset(info, 0, sizeof *info);
    info->size = sizeof *info;
}

srup_status srup_skin_find(srup_skin_model* m, const float* rgb, int32_t width, int32_t height, srup_skin_map** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!m || !rgb || !out || width < 1 || height < 1) bad("srup_skin_find: bad argument");
        std::lock_guard<std::mutex> lock(m->busy);
        DeviceScope scope(m->finder->device());
        auto r = std::make_unique<srup_skin_map>();
        r->map = m->finder->find(rgb, width, height);
        const SkinFinder::LastRun& last = m->finder->last();
        srup_skin_map_info_init(&r->info);
        r->info.width = r->map.w, r->info.height = r->map.h;
        r->info.surest_face = r->map.surest_face, r->info.agreement = r->map.agreement;
        r->info.windows = last.windows, r->info.batch = last.batch;
        r->info.working_bytes = last.working, r->info.milliseconds = static_cast<float>(last.milliseconds);
        *out = r.release();
        return SRUP_OK;
    });
}

void srup_skin_map_destroy(srup_skin_map* map) { delete map; }

srup_status srup_skin_map_get_info(const srup_skin_map* map, srup_skin_map_info* out) {
    return api_guard([&] {
        if (!map || !size_ok(out)) bad("srup_skin_map_get_info: bad argument");
        write_struct(out, map->info);
        return SRUP_OK;
    });
}

srup_status srup_skin_map_get_pixels(const srup_skin_map* map, uint8_t* pixels, size_t count) {
    return api_guard([&] {
        if (!map || !pixels || count != map->map.skin.size()) bad("srup_skin_map_get_pixels: bad argument");
        std::copy(map->map.skin.begin(), map->map.skin.end(), pixels);
        return SRUP_OK;
    });
}

void srup_skin_correction_init(srup_skin_correction* c) {
    if (!c) return;
    std::memset(c, 0, sizeof *c);
    c->size = sizeof *c;
    c->factor = 1.0f;
}

srup_status srup_skin_measure(const srup_skin_map* map, const float* rgb, int32_t width, int32_t height, int32_t level,
                              srup_skin_correction* out) {
    return api_guard([&] {
        if (!map || !rgb || !size_ok(out) || width < 1 || height < 1 || !good_level(level)) bad("srup_skin_measure: bad argument");
        const SkinCorrection c = skin_measure(map->map, rgb, width, height, static_cast<SkinLevel>(level));
        srup_skin_correction r;
        srup_skin_correction_init(&r);
        r.level = level, r.state = static_cast<int32_t>(c.state), r.pixels = c.pixels;
        r.lightness = c.lightness, r.hue = c.hue, r.chroma = c.chroma, r.factor = c.factor;
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_skin_apply(const srup_skin_map* map, const srup_skin_correction* c, float* rgb, int32_t width, int32_t height,
                            int32_t x, int32_t y, int32_t full_width, int32_t full_height) {
    return api_guard([&] {
        if (!map || !size_ok(c) || width < 0 || height < 0 || (width && height && !rgb)) bad("srup_skin_apply: bad argument");
        srup_skin_correction d;
        srup_skin_correction_init(&d);
        const srup_skin_correction in = read_struct(c, d);
        if (!good_level(in.level) || !(in.factor >= 0.0f && in.factor <= 1.0f)) bad("srup_skin_apply: the correction is not from srup_skin_measure");
        const int fw = full_width ? full_width : width, fh = full_height ? full_height : height;
        if (x < 0 || y < 0 || static_cast<int64_t>(x) + width > fw || static_cast<int64_t>(y) + height > fh)
            bad("srup_skin_apply: the rectangle is outside the picture");
        SkinCorrection r;
        r.level = static_cast<SkinLevel>(in.level), r.state = static_cast<SkinState>(in.state);
        r.pixels = in.pixels, r.lightness = in.lightness, r.hue = in.hue, r.chroma = in.chroma, r.factor = in.factor;
        skin_apply(map->map, r, rgb, width, height, x, y, fw, fh);
        return SRUP_OK;
    });
}

}  // extern "C"
