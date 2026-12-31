// A Linux engine without SRUP_CLI, as in the rented worker, reads no image files; pixels come through srup_image_from_pixels.
#include "api_internal.h"
#include "api_objects.h"
#include "srup.h"

extern "C" srup_status srup_image_load(const wchar_t*, srup_image** out) {
    return srup::api_guard([&]() -> srup_status {
        if (out) *out = nullptr;
        throw srup::ApiError(SRUP_E_UNSUPPORTED_SETTING,
                             "srup_image_load is not supported in this build; use srup_image_from_pixels");
    });
}

// Pixels of memory have 8 bits: there is nothing better than those.
extern "C" srup_status srup_image_rgb16(const srup_image* img, const uint16_t** rgb) {
    return srup::api_guard([&]() -> srup_status {
        if (!img || !rgb) throw srup::ApiError(SRUP_E_INVALID_ARGUMENT, "img or rgb is null");
        *rgb = nullptr;
        return SRUP_OK;
    });
}
