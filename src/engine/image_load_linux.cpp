// Linux: the engine reads no image files; pixels come through srup_image_from_pixels.
#include "api_internal.h"
#include "srup.h"

extern "C" srup_status srup_image_load(const wchar_t*, srup_image** out) {
    return srup::api_guard([&]() -> srup_status {
        if (out) *out = nullptr;
        throw srup::ApiError(SRUP_E_UNSUPPORTED_SETTING,
                             "srup_image_load is not supported in the Linux build; use srup_image_from_pixels");
    });
}
