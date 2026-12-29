// C interface of the selection network (srup.h, "selection"; selection_net.h).
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

#include "api_internal.h"
#include "api_objects.h"
#include "device.h"
#include "selection_net.h"

struct srup_selection_model {
    std::unique_ptr<srup::SelectionNet> net;
    std::mutex busy;  // one call at a time
};
struct srup_selection_photo {
    srup::SelectionNet::Photo photo;
};

using namespace srup;

static_assert(SRUP_SELECTION_SIDE == SelectionNet::kSide && SRUP_SELECTION_AREAS == SelectionNet::kAreas);

namespace {

[[noreturn]] void bad(const char* msg) { throw ApiError(SRUP_E_INVALID_ARGUMENT, msg); }

}  // namespace

// Each call makes its device the thread's current one and leaves it so: to go back to the one before would open a context on a card that
// this thread has never used.

extern "C" {

srup_status srup_selection_model_load(const wchar_t* path, int32_t device, srup_selection_model** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!path || !out || device < -1) bad("srup_selection_model_load: bad argument");
        if (device == -1) return api_fail(SRUP_E_UNSUPPORTED_SETTING, "the selection model needs a CUDA device");
        const std::filesystem::path p(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return api_fail(SRUP_E_NOT_FOUND, "selection model not found: " + utf8_from_wide(p.wstring()));
        require_system_commit();
        select_device(device);
        auto h = std::make_unique<srup_selection_model>();
        try {
            h->net = std::make_unique<SelectionNet>(p, device);
        } catch (const CudaError&) {
            throw;
        } catch (const DeviceOutOfMemory&) {
            throw;
        } catch (const HostOutOfMemory&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& e) {
            return api_fail(SRUP_E_UNSUPPORTED_FILE, std::string("selection model: ") + e.what());
        }
        *out = h.release();
        return SRUP_OK;
    });
}

void srup_selection_model_destroy(srup_selection_model* m) {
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

srup_status srup_selection_prepare(srup_selection_model* m, const uint8_t* rgb, int32_t width, int32_t height, int64_t stride,
                                   int32_t gray, srup_selection_photo** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        const int64_t row = static_cast<int64_t>(width) * 3;
        if (!m || !rgb || !out || width < 1 || height < 1 || (stride && stride < row)) bad("srup_selection_prepare: bad argument");
        std::lock_guard<std::mutex> lock(m->busy);
        select_device(m->net->device());
        auto p = std::make_unique<srup_selection_photo>();
        p->photo = m->net->prepare(rgb, width, height, static_cast<size_t>(stride ? stride : row), gray != 0);
        *out = p.release();
        return SRUP_OK;
    });
}

void srup_selection_photo_destroy(srup_selection_photo* photo) { delete photo; }

void srup_selection_init(srup_selection* s) {
    if (!s) return;
    std::memset(s, 0, sizeof *s);
    s->size = sizeof *s;
}

srup_status srup_selection_click(srup_selection_model* m, const srup_selection_photo* photo, float x, float y, srup_selection* out,
                                 float* maps, size_t count) {
    return api_guard([&] {
        constexpr size_t all = static_cast<size_t>(SelectionNet::kAreas) * SelectionNet::kSide * SelectionNet::kSide;
        if (!m || !photo || !size_ok(out) || !maps || count != all || !(x >= 0 && x <= 1) || !(y >= 0 && y <= 1))
            bad("srup_selection_click: bad argument");
        std::lock_guard<std::mutex> lock(m->busy);
        select_device(m->net->device());
        const SelectionNet::Click c = m->net->click(photo->photo, x, y, maps);
        srup_selection r;
        srup_selection_init(&r);
        for (int i = 0; i < SelectionNet::kAreas; ++i) r.share[i] = c.share[i], r.score[i] = c.score[i];
        r.milliseconds = static_cast<float>(c.milliseconds);
        write_struct(out, r);
        return SRUP_OK;
    });
}

}  // extern "C"
