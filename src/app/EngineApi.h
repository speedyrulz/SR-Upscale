// The engine's C functions (include/srup.h) as a table filled from srupengine.dll at run time.
//
// The application does not link the engine's import library: it loads srupengine.dll from its own folder when it
// starts, so that a missing or unusable engine is something the window can explain rather than a failure to start,
// and the API version is checked before any other call. Tests replace single entries (the GPU calls) with fakes.
#pragma once

#include <srup.h>

#include <string>

// Every engine function the application calls.
#define SRUP_APP_FUNCTIONS(X)                                                                                          \
    X(srup_api_version)                                                                                                \
    X(srup_engine_version)                                                                                             \
    X(srup_status_name)                                                                                                \
    X(srup_last_error_message)                                                                                         \
    X(srup_last_error_memory)                                                                                          \
    X(srup_cancel_create)                                                                                              \
    X(srup_cancel_request)                                                                                             \
    X(srup_cancel_reset)                                                                                               \
    X(srup_cancel_requested)                                                                                           \
    X(srup_cancel_destroy)                                                                                             \
    X(srup_file_info_init)                                                                                             \
    X(srup_identify_file)                                                                                              \
    X(srup_grid_compute)                                                                                               \
    X(srup_grid_compute_ex)                                                                                            \
    X(srup_grid_compute_finer)                                                                                         \
    X(srup_get_timesteps)                                                                                              \
    X(srup_grid_tile)                                                                                                  \
    X(srup_grid_order_nearest)                                                                                         \
    X(srup_estimate_memory)                                                                                            \
    X(srup_device_count)                                                                                               \
    X(srup_device_get_info)                                                                                            \
    X(srup_image_load)                                                                                                 \
    X(srup_image_from_pixels)                                                                                          \
    X(srup_image_width)                                                                                                \
    X(srup_image_height)                                                                                               \
    X(srup_image_rgb8)                                                                                                 \
    X(srup_image_deep)                                                                                                 \
    X(srup_image_rgb16)                                                                                                \
    X(srup_image_sha256)                                                                                               \
    X(srup_image_note_count)                                                                                           \
    X(srup_image_note)                                                                                                 \
    X(srup_image_destroy)                                                                                              \
    X(srup_job_settings_init)                                                                                          \
    X(srup_job_create)                                                                                                 \
    X(srup_job_create_finer)                                                                                           \
    X(srup_job_destroy)                                                                                                \
    X(srup_job_get_grid)                                                                                               \
    X(srup_job_get_settings)                                                                                           \
    X(srup_job_tile_done)                                                                                              \
    X(srup_job_tiles_done)                                                                                             \
    X(srup_job_tile_pixels)                                                                                            \
    X(srup_blend_options_init)                                                                                         \
    X(srup_job_blend)                                                                                                  \
    X(srup_engine_options_init)                                                                                        \
    X(srup_engine_load)                                                                                                \
    X(srup_engine_destroy)                                                                                             \
    X(srup_device_release)                                                                                             \
    X(srup_engine_trim)                                                                                                \
    X(srup_engine_get_file_info)                                                                                       \
    X(srup_engine_get_vae_precision)                                                                                   \
    X(srup_vae_precision_name)                                                                                         \
    X(srup_engine_get_memory)                                                                                          \
    X(srup_engine_get_device_count)                                                                                    \
    X(srup_engine_get_device_memory)                                                                                   \
    X(srup_engine_reset_peak)                                                                                          \
    X(srup_engine_choose_tiling)                                                                                       \
    X(srup_engine_whole_fits_now)                                                                                      \
    X(srup_run_options_init)                                                                                           \
    X(srup_engine_run)                                                                                                 \
    X(srup_layer_source_init)                                                                                          \
    X(srup_job_import_layer)                                                                                           \
    X(srup_record_extra_init)                                                                                          \
    X(srup_job_record)                                                                                                 \
    X(srup_record_json)                                                                                                \
    X(srup_record_version_major)                                                                                       \
    X(srup_record_version_minor)                                                                                       \
    X(srup_record_software)                                                                                            \
    X(srup_record_destroy)                                                                                             \
    X(srup_image_write_options_init)                                                                                   \
    X(srup_image_write)                                                                                                \
    X(srup_image_read_record)                                                                                          \
    X(srup_color_model_load)                                                                                           \
    X(srup_color_model_destroy)                                                                                        \
    X(srup_color_model_info_init)                                                                                      \
    X(srup_color_model_get_info)                                                                                       \
    X(srup_color_transform_init)                                                                                       \
    X(srup_color_predict)                                                                                              \
    X(srup_color_apply_options_init)                                                                                   \
    X(srup_color_apply)                                                                                                \
    X(srup_colorize_model_load)                                                                                        \
    X(srup_colorize_model_destroy)                                                                                     \
    X(srup_colorize_model_info_init)                                                                                   \
    X(srup_colorize_model_get_info)                                                                                    \
    X(srup_colorize_options_init)                                                                                      \
    X(srup_colorize_chroma_size)                                                                                       \
    X(srup_colorize_predict)                                                                                           \
    X(srup_colorize_get_last)                                                                                          \
    X(srup_colorize_apply)                                                                                             \
    X(srup_adapter_info_init)                                                                                          \
    X(srup_adapter_identify)                                                                                           \
    X(srup_adapter_step_count)                                                                                         \
    X(srup_estimate_adapter_memory)                                                                                    \
    X(srup_engine_set_adapter)                                                                                         \
    X(srup_adapter_run_options_init)                                                                                   \
    X(srup_adapter_first_size)                                                                                         \
    X(srup_adapter_progress_create)                                                                                    \
    X(srup_adapter_progress_destroy)                                                                                   \
    X(srup_engine_colorize)                                                                                            \
    X(srup_engine_colorize_first)                                                                                      \
    X(srup_engine_adapter_pass)                                                                                        \
    X(srup_restore_curve_init)                                                                                         \
    X(srup_adapter_fields_size)                                                                                        \
    X(srup_adapter_make_fields)                                                                                        \
    X(srup_tone_tint_init)                                                                                             \
    X(srup_tone_measure_tint)                                                                                          \
    X(srup_tone_apply_options_init)                                                                                    \
    X(srup_tone_apply)                                                                                                 \
    X(srup_restore_apply_options_init)                                                                                 \
    X(srup_restore_apply)                                                                                              \
    X(srup_engine_set_upscale_adapter)                                                                                 \
    X(srup_color_hold_init)                                                                                            \
    X(srup_job_hold_colors)                                                                                            \
    X(srup_hint_hold_init)                                                                                             \
    X(srup_job_hold_hints)                                                                                             \
    X(srup_paint_apply)                                                                                                \
    X(srup_paint_tones_options_init)                                                                                   \
    X(srup_paint_tones)                                                                                                \
    X(srup_engine_draw_toned_photo)                                                                                    \
    X(srup_engine_draw_touched_photo)                                                                                  \
    X(srup_drawing_destroy)                                                                                            \
    X(srup_make_grain)                                                                                                 \
    X(srup_grain_options_init)                                                                                         \
    X(srup_grain_apply)                                                                                                \
    X(srup_contrast_apply)                                                                                             \
    X(srup_contrast_apply_kept)                                                                                        \
    X(srup_lab_from_rgb)                                                                                               \
    X(srup_job_share_tile)                                                                                             \
    X(srup_job_take_tile)                                                                                              \
    X(srup_job_keep_outside)                                                                                           \
    X(srup_job_go_on)                                                                                                  \
    X(srup_job_tile_share)                                                                                             \
    X(srup_tile_destroy)                                                                                               \
    X(srup_touch_measure_create)                                                                                       \
    X(srup_touch_measure_destroy)                                                                                      \
    X(srup_touch_position_create)                                                                                      \
    X(srup_touch_position_destroy)                                                                                     \
    X(srup_touch_move_options_init)                                                                                    \
    X(srup_touch_move)                                                                                                 \
    X(srup_touch_move_numbers)                                                                                         \
    X(srup_touch_tones_init)                                                                                           \
    X(srup_touch_tones_apply)                                                                                          \
    X(srup_touch_colors_init)                                                                                          \
    X(srup_touch_colors_apply)                                                                                         \
    X(srup_stroke_wish_init)                                                                                           \
    X(srup_engine_color_strokes)                                                                                       \
    X(srup_engine_paint_strokes)                                                                                       \
    X(srup_adapter_palette)                                                                                            \
    X(srup_skin_model_load)                                                                                            \
    X(srup_skin_model_destroy)                                                                                         \
    X(srup_skin_find)                                                                                                  \
    X(srup_skin_map_destroy)                                                                                           \
    X(srup_skin_measure)                                                                                               \
    X(srup_skin_apply)                                                                                                 \
    X(srup_selection_model_load)                                                                                       \
    X(srup_selection_model_destroy)                                                                                    \
    X(srup_selection_prepare)                                                                                          \
    X(srup_selection_photo_destroy)                                                                                    \
    X(srup_selection_init)                                                                                             \
    X(srup_selection_click)                                                                                            \
    X(srup_sky_model_load)                                                                                             \
    X(srup_sky_model_destroy)                                                                                          \
    X(srup_sky_find)                                                                                                   \
    X(srup_card_create)                                                                                                \
    X(srup_card_destroy)                                                                                               \
    X(srup_soft_blur)                                                                                                  \
    X(srup_soft_seen_init)                                                                                             \
    X(srup_soft_compare)                                                                                               \
    X(srup_soft_layer_init)                                                                                            \
    X(srup_soft_apply)                                                                                           \
    X(srup_color_match)                                                                                          \
    X(srup_lighter_destroy)                                                                                      \
    X(srup_lighter_apply)                                                                                        \
    X(srup_between_init)                                                                                         \
    X(srup_between_blur)                                                                                         \
    X(srup_resize8)                                                                                              \
    X(srup_finish_init)                                                                                          \
    X(srup_mask_do)                                                                                              \
    X(srup_photo_paint_init)                                                                                     \
    X(srup_photo_paint_make)                                                                                     \
    X(srup_finish_colors_init)                                                                                   \
    X(srup_finish_apply)

namespace srup_app
{
    struct EngineApi
    {
#define SRUP_APP_DECLARE(name) decltype(&::name) name = nullptr;
        SRUP_APP_FUNCTIONS(SRUP_APP_DECLARE)
#undef SRUP_APP_DECLARE
    };

    enum class ApiLoad
    {
        Ok,
        Missing,      // no srupengine.dll in the folder
        Unusable,     // it does not load, or a function is missing; detail says which
        WrongVersion, // another API version; detail gives it
    };

    // Loads srupengine.dll from `folder` (with a trailing backslash). The library stays loaded for the life of the
    // process.
    ApiLoad LoadEngineApi(std::wstring const& folder, EngineApi& api, std::wstring& detail);

    // The outcome of an engine call as the application keeps it. Taken on the thread that made the call, because the
    // engine's message and memory figures are per thread.
    struct EngineError
    {
        srup_status status = SRUP_OK;
        std::string message;      // UTF-8, from the engine; empty on success
        uint64_t neededBytes = 0; // after SRUP_E_DEVICE_OUT_OF_MEMORY: "needs X MiB, Y MiB free"
        uint64_t freeBytes = 0;
        bool noModel = false;     // the request needed a loaded model and none was loaded (status SRUP_E_BUSY)
        bool pass = false;        // of a tone or restoration adapter's pass (Engine::MakeFields), for the message
        bool touchUp = false;     // of the touch-up laid on a photo, for the message too
        bool soft = false;        // of the soft parts, laid on (RedrawLayer): without them the picture can be composed all the same

        bool Ok() const { return status == SRUP_OK; }
        bool Cancelled() const { return status == SRUP_CANCELLED; }
    };

    EngineError CaptureError(EngineApi const& api, srup_status status);
}
