// C interface: the functions of the earlier colour methods in a build without them (old_color.h). They are there, so that
// the application starts with either build of the DLL, and refuse.
#include "adapter_colorize.h"
#include "api_internal.h"
#include "old_color.h"

static_assert(!srup::kOldColor, "SRUP_OLD_COLOR: adapter_colorize.cpp, colorize.cpp and api_colorize_model.cpp have these functions");

using namespace srup;

namespace {

srup_status refuse(const char* fn) {
    api_clear_error();
    return api_fail(SRUP_E_UNSUPPORTED_SETTING, std::string(fn) + ": this version does not have the earlier color methods");
}

}  // namespace

// Only for srup_adapter_step_count, and no file that needs it can be read here.
AdapterPlan srup::adapter_plan(const AdapterRecipe&, int, int, bool) {
    throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this version does not have the earlier color methods");
}

extern "C" {

srup_status srup_adapter_progress_create(srup_adapter_progress** out) {
    if (out) *out = nullptr;
    return refuse("srup_adapter_progress_create");
}
void srup_adapter_progress_destroy(srup_adapter_progress*) {}

srup_status srup_engine_colorize(srup_engine*, const float*, int32_t, int32_t, const srup_adapter_run_options*, float*, size_t, srup_cancel*) {
    return refuse("srup_engine_colorize");
}
srup_status srup_engine_colorize_first(srup_engine*, const float*, int32_t, int32_t, float*, size_t, srup_cancel*) {
    return refuse("srup_engine_colorize_first");
}

srup_status srup_colorize_model_load(const wchar_t*, int32_t, srup_colorize_model** out) {
    if (out) *out = nullptr;
    return refuse("srup_colorize_model_load");
}
void srup_colorize_model_destroy(srup_colorize_model*) {}
srup_status srup_colorize_model_get_info(const srup_colorize_model*, srup_colorize_model_info*) { return refuse("srup_colorize_model_get_info"); }
srup_status srup_colorize_chroma_size(const srup_colorize_model*, const srup_image*, const srup_colorize_options*, int32_t*, int32_t*) {
    return refuse("srup_colorize_chroma_size");
}
srup_status srup_colorize_predict(srup_colorize_model*, const srup_image*, const srup_colorize_options*, float*, size_t) {
    return refuse("srup_colorize_predict");
}
srup_status srup_colorize_get_last(srup_colorize_model*, srup_colorize_last*) { return refuse("srup_colorize_get_last"); }

}  // extern "C"
