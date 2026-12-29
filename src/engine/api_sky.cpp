// C interface of the sky model (srup.h, "selection"; sky_net.h).
#include <filesystem>
#include <memory>
#include <mutex>

#include "api_internal.h"
#include "api_objects.h"
#include "device.h"
#include "sky_net.h"

struct srup_sky_model {
    std::unique_ptr<srup::SkyNet> net;
    std::mutex busy;  // one call at a time
};

using namespace srup;

static_assert(SRUP_SELECTION_SIDE == SkyNet::kSide);

namespace {

[[noreturn]] void bad(const char* msg) { throw ApiError(SRUP_E_INVALID_ARGUMENT, msg); }

}  // namespace

// Each call makes its device the thread's current one and leaves it so, as those of the selection network do.

extern "C" {

srup_status srup_sky_model_load(const wchar_t* path, int32_t device, srup_sky_model** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!path || !out || device < -1) bad("srup_sky_model_load: bad argument");
        if (device == -1) return api_fail(SRUP_E_UNSUPPORTED_SETTING, "the sky model needs a CUDA device");
        const std::filesystem::path p(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return api_fail(SRUP_E_NOT_FOUND, "sky model not found: " + utf8_from_wide(p.wstring()));
        require_system_commit();
        select_device(device);
        auto h = std::make_unique<srup_sky_model>();
        try {
            h->net = std::make_unique<SkyNet>(p, device);
        } catch (const CudaError&) {
            throw;
        } catch (const DeviceOutOfMemory&) {
            throw;
        } catch (const HostOutOfMemory&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& e) {
            return api_fail(SRUP_E_UNSUPPORTED_FILE, std::string("sky model: ") + e.what());
        }
        *out = h.release();
        return SRUP_OK;
    });
}

void srup_sky_model_destroy(srup_sky_model* m) {
    if (!m) return;
    api_guard([&] {
        {
            std::lock_guard<std::mutex> lock(m->busy);
            // Whatever they say: on a lost card too the memory must be let go of, and leave the figures.
            cudaSetDevice(m->net->device());
            cudaGetLastError();
            m->net.reset();
            cudaGetLastError();
        }
        delete m;
        return SRUP_OK;
    });
}

srup_status srup_sky_find(srup_sky_model* m, const uint8_t* rgb, int32_t width, int32_t height, int64_t stride, float* map, size_t count) {
    return api_guard([&] {
        const int64_t row = static_cast<int64_t>(width) * 3;
        if (!m || !rgb || !map || count != static_cast<size_t>(SkyNet::kSide) * SkyNet::kSide || width < 1 || height < 1 || (stride && stride < row))
            bad("srup_sky_find: bad argument");
        std::lock_guard<std::mutex> lock(m->busy);
        select_device(m->net->device());
        m->net->find(rgb, width, height, static_cast<size_t>(stride ? stride : row), map);
        return SRUP_OK;
    });
}

}  // extern "C"
