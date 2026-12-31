// The engine functions that the video module's frame function (src/video/F0Processor.cpp) and the soft parts (SoftSteps.h,
// SoftCard.h, SoftLayer.h: the command line has them too) call by name, forwarded to the
// table the application filled from srupengine.dll (EngineApi.h): the application does not link the engine's import
// library. This file and those are compiled with SRUP_STATIC, so that srup.h declares plain functions.
#include "EngineBridge.h"

#include <atomic>

namespace
{
    std::atomic<srup_app::EngineApi const*> g_api{nullptr};

    srup_app::EngineApi const& Api() { return *g_api.load(); }
}

namespace srup_app
{
    void SetEngineBridge(EngineApi const& api) { g_api.store(&api); }
    bool EngineBridgeReady() { return g_api.load() != nullptr; }
}

extern "C"
{
    void srup_blend_options_init(srup_blend_options* o) { Api().srup_blend_options_init(o); }
    srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* transformer, srup_file_info* vae)
    {
        return Api().srup_engine_get_file_info(e, transformer, vae);
    }
    srup_status srup_engine_get_vae_precision(const srup_engine* e, srup_vae_precision* out) { return Api().srup_engine_get_vae_precision(e, out); }
    const char* srup_vae_precision_name(srup_vae_precision p) { return Api().srup_vae_precision_name(p); }
    srup_status srup_engine_run(srup_engine* e, srup_job* job, const srup_run_options* o, srup_cancel* cancel)
    {
        return Api().srup_engine_run(e, job, o, cancel);
    }
    void srup_file_info_init(srup_file_info* info) { Api().srup_file_info_init(info); }
    srup_status srup_get_timesteps(const wchar_t* path, int32_t list, float* out, int32_t capacity, int32_t* count)
    {
        return Api().srup_get_timesteps(path, list, out, capacity, count);
    }
    void srup_image_destroy(srup_image* img) { Api().srup_image_destroy(img); }
    srup_status srup_image_from_pixels(int32_t width, int32_t height, srup_pixel_format format, const void* pixels, size_t stride,
                                       srup_image** out)
    {
        return Api().srup_image_from_pixels(width, height, format, pixels, stride, out);
    }
    srup_status srup_job_blend(const srup_job* job, const srup_blend_options* o, srup_cancel* cancel) { return Api().srup_job_blend(job, o, cancel); }
    srup_status srup_job_create(const srup_image* image, const srup_job_settings* settings, srup_job** out)
    {
        return Api().srup_job_create(image, settings, out);
    }
    srup_status srup_job_destroy(srup_job* job) { return Api().srup_job_destroy(job); }
    srup_status srup_job_get_grid(const srup_job* job, srup_grid* out) { return Api().srup_job_get_grid(job, out); }
    void srup_job_settings_init(srup_job_settings* s) { Api().srup_job_settings_init(s); }
    int32_t srup_job_tiles_done(const srup_job* job) { return Api().srup_job_tiles_done(job); }
    const char* srup_last_error_message(void) { return Api().srup_last_error_message(); }
    void srup_run_options_init(srup_run_options* o) { Api().srup_run_options_init(o); }
    const char* srup_status_name(srup_status s) { return Api().srup_status_name(s); }

    // the soft parts
    int32_t srup_cancel_requested(const srup_cancel* c) { return Api().srup_cancel_requested(c); }
    srup_status srup_grid_compute_ex(int32_t width, int32_t height, int32_t scale, double overlap, srup_tiling tiling, srup_grid* out)
    {
        return Api().srup_grid_compute_ex(width, height, scale, overlap, tiling, out);
    }
    srup_status srup_grid_tile(const srup_grid* grid, int32_t index, int64_t job_seed, srup_tile_info* out)
    {
        return Api().srup_grid_tile(grid, index, job_seed, out);
    }
    int32_t srup_image_width(const srup_image* img) { return Api().srup_image_width(img); }
    int32_t srup_image_height(const srup_image* img) { return Api().srup_image_height(img); }
    const uint8_t* srup_image_rgb8(const srup_image* img) { return Api().srup_image_rgb8(img); }
    srup_status srup_job_get_settings(const srup_job* job, srup_job_settings* out) { return Api().srup_job_get_settings(job, out); }
    int32_t srup_job_tile_done(const srup_job* job, int32_t index) { return Api().srup_job_tile_done(job, index); }
    srup_status srup_job_tile_pixels(const srup_job* job, int32_t index, srup_pixel_format format, void* pixels, size_t stride)
    {
        return Api().srup_job_tile_pixels(job, index, format, pixels, stride);
    }
    srup_status srup_job_share_tile(const srup_job* job, int32_t index, srup_tile** out) { return Api().srup_job_share_tile(job, index, out); }
    srup_status srup_job_take_tile(srup_job* job, int32_t index, const srup_tile* tile) { return Api().srup_job_take_tile(job, index, tile); }
    srup_status srup_tile_destroy(srup_tile* tile) { return Api().srup_tile_destroy(tile); }
    void srup_last_error_memory(uint64_t* needed_bytes, uint64_t* free_bytes) { Api().srup_last_error_memory(needed_bytes, free_bytes); }
    srup_status srup_card_create(int32_t device, srup_card** out) { return Api().srup_card_create(device, out); }
    void srup_card_destroy(srup_card* c) { Api().srup_card_destroy(c); }
    srup_status srup_soft_blur(srup_card* c, const float* rgb, int32_t width, int32_t height, int64_t stride, int32_t unit, float* blur, size_t count)
    {
        return Api().srup_soft_blur(c, rgb, width, height, stride, unit, blur, count);
    }
    void srup_soft_seen_init(srup_soft_seen* s) { Api().srup_soft_seen_init(s); }
    srup_status srup_soft_compare(srup_card* c, const float* twice, int64_t twice_stride, const float* large, int64_t large_stride, int32_t width,
                                  int32_t height, srup_soft_seen* out)
    {
        return Api().srup_soft_compare(c, twice, twice_stride, large, large_stride, width, height, out);
    }
    void srup_soft_layer_init(srup_soft_layer* l) { Api().srup_soft_layer_init(l); }
    srup_status srup_soft_apply(srup_card* c, const srup_soft_layer* layer, float* rgb, int32_t width, int32_t height, int64_t stride, int32_t x, int32_t y)
    {
        return Api().srup_soft_apply(c, layer, rgb, width, height, stride, x, y);
    }
    srup_status srup_color_match(srup_card* c, const float* rgb, const float* before, const float* after, int32_t width, int32_t height, const srup_match_layer* layers,
                                 int32_t layer_count, srup_match_piece* pieces, int32_t piece_count, float* planes, float* covered, float* gray, srup_lighter** lighter)
    {
        return Api().srup_color_match(c, rgb, before, after, width, height, layers, layer_count, pieces, piece_count, planes, covered, gray, lighter);
    }
    void srup_lighter_destroy(srup_lighter* l) { Api().srup_lighter_destroy(l); }
    srup_status srup_lighter_apply(srup_card* c, const srup_lighter* l, float* rgb, int32_t width, int32_t height, int64_t stride, int32_t x, int32_t y, int32_t full_width,
                                   int32_t full_height)
    {
        return Api().srup_lighter_apply(c, l, rgb, width, height, stride, x, y, full_width, full_height);
    }
    void srup_between_init(srup_between* b) { Api().srup_between_init(b); }
    srup_status srup_between_blur(srup_card* c, const srup_between* b, srup_cancel* cancel) { return Api().srup_between_blur(c, b, cancel); }
    srup_status srup_resize8(srup_card* c, const uint8_t* pixels, int32_t width, int32_t height, int64_t stride, int32_t channels, const srup_resize_side* across, const srup_resize_side* down,
                             uint8_t* out, uint64_t most_bytes)
    {
        return Api().srup_resize8(c, pixels, width, height, stride, channels, across, down, out, most_bytes);
    }
    void srup_finish_init(srup_finish* f) { Api().srup_finish_init(f); }
    srup_status srup_mask_do(srup_card* c, srup_mask_step* step) { return Api().srup_mask_do(c, step); }
    void srup_photo_paint_init(srup_photo_paint* p) { Api().srup_photo_paint_init(p); }
    srup_status srup_photo_paint_make(srup_card* c, const srup_photo_paint* p, int32_t w, int32_t h, srup_image** out) { return Api().srup_photo_paint_make(c, p, w, h, out); }
    void srup_finish_colors_init(srup_finish_colors* c) { Api().srup_finish_colors_init(c); }
    srup_status srup_finish_apply(srup_card* c, const srup_finish* finish, float* rgb, int32_t width, int32_t height) { return Api().srup_finish_apply(c, finish, rgb, width, height); }
}
