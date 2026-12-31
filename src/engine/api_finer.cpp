// C interface: a picture worked on finer than it is wanted (srup.h, srup_job_create_finer).
#include <memory>
#include <string>

#include "api_internal.h"
#include "api_objects.h"
#include "job.h"

using namespace srup;

namespace {

void check(int32_t width, int32_t height, int32_t shrink, const char* who) {
    if (width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, std::string(who) + ": the result's size is missing");
    if (shrink != 2 && shrink != 4 && shrink != 8) throw ApiError(SRUP_E_INVALID_ARGUMENT, std::string(who) + ": shrink must be 2, 4 or 8");
}

}  // namespace

extern "C" {

srup_status srup_grid_compute_finer(int32_t width, int32_t height, int32_t shrink, double overlap, srup_grid* out) {
    return api_guard([&] {
        if (!size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "out is null");
        check(width, height, shrink, "srup_grid_compute_finer");
        write_struct(out, grid_struct(*shared_grid(width, height, 1, overlap, Tiling::Area, shrink)));
        return SRUP_OK;
    });
}

srup_status srup_job_create_finer(const srup_image* image, const srup_job_settings* settings, int32_t width, int32_t height, int32_t shrink, srup_job** out) {
    return api_guard([&] {
        if (!image || !size_ok(settings) || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "image, settings or out is null");
        *out = nullptr;
        check(width, height, shrink, "srup_job_create_finer");
        if (image->own->width != static_cast<int64_t>(width) * (shrink / 2) || image->own->height != static_cast<int64_t>(height) * (shrink / 2))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_create_finer: the picture is not shrink / 2 times the result");
        srup_job_settings s;
        srup_job_settings_init(&s);
        s = read_struct(settings, s);
        validate_settings(s);
        if (s.scale != 1 || s.tiling != SRUP_TILING_AREA || s.upscale_adapter[0])
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_create_finer: scale 1, SRUP_TILING_AREA and no adapter only");
        auto j = std::make_unique<srup_job>();
        j->job = std::make_shared<Job>(image->own, width, height, shrink, s);
        *out = j.release();
        return SRUP_OK;
    });
}

}  // extern "C"
