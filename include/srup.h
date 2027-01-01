/* srup.h - SR Upscale engine, C interface (its version: SRUP_API_VERSION).

   Conventions: every function returns srup_status unless it is a plain getter; nothing throws. Paths are UTF-16
   (wchar_t), every other string is UTF-8. Structs passed in or out start with `uint32_t size` (sizeof the struct;
   fill it with the matching _init function). Objects are opaque handles created and destroyed by the engine.

   Threading (the full contract is in the engine's API description):
   - Long operations are synchronous; call them from worker threads. Callbacks run on the calling thread.
   - One call at a time per engine and per job run; a call on a busy object returns SRUP_E_BUSY at once. The
     exception is srup_engine_destroy (Eject), which cancels the engine's running call and waits for it.
   - srup_cancel_request may be called from any thread at any time.
   - Image, PNG, record and query functions are thread-safe, need no engine, and work on STA, MTA and
     COM-less threads without changing the caller's COM apartment. */
#ifndef SRUP_H
#define SRUP_H

#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(SRUP_STATIC) || !defined(_WIN32)
#define SRUP_API
#elif defined(SRUP_BUILDING_DLL)
#define SRUP_API __declspec(dllexport)
#else
#define SRUP_API __declspec(dllimport)
#endif

#define SRUP_API_VERSION 16 /* 2: engines on several devices, colour restoration, image writing (PNG, JPEG, WebP);
                              3: whole pictures through Flash (SRUP_TILING_WHOLE, srup_engine_choose_tiling);
                              4: the tile pipeline (srup_run_options.tile_pipeline);
                              5: colour adapters (srup_adapter_identify, srup_engine_colorize);
                              6: tone and restoration adapters (srup_engine_adapter_pass);
                              7: a colour run that goes on (srup_adapter_progress);
                              8: guided colourisers (SRUP_ADAPTER_GUIDED);
                              9: signals; photos painted before their upscale (SRUP_ADAPTER_PAINT, SRUP_ADAPTER_UPSCALE,
                                 srup_engine_set_upscale_adapter, srup_job_hold_colors, srup_contrast_apply);
                              10: tiles fitted by area (SRUP_TILING_AREA), the default of srup_job_settings_init together with
                                 an overlap of 0.10: a caller that needs an older plan names it, and the overlap with it;
                                 LoRA adapters that paint (srup_adapter_info.variant, .pass_input);
                              11: skin tones (srup_skin_model_load, srup_skin_find, srup_skin_measure, srup_skin_apply);
                              12: adapters that draw a photo anew before its upscale (srup_engine_draw_photo, srup_paint_tones);
                                 srup_paint_apply takes the curve;
                              13: finished tiles in other jobs (srup_job_share_tile, srup_job_take_tile);
                                 touch-ups of a photo before its upscale (srup_touch_tones_apply, srup_touch_colors_apply,
                                 srup_contrast_apply_kept, srup_lab_from_rgb, srup_job_hold_hints), and what their sliders do as they
                                 move (srup_touch_position_create, srup_touch_move), also with a shader (srup_touch_move_numbers);
                                 the object at a point of a photo (srup_selection_model_load, srup_selection_click), and its sky
                                 (srup_sky_model_load, srup_sky_find);
                                 colors asked for by strokes, given by the model (SRUP_ADAPTER_STROKES, srup_engine_color_strokes),
                                 or a photo colored once with the strokes on it (srup_engine_paint_strokes, strokes_shown);
                                 the colors that an adapter's file proposes for them (srup_adapter_palette);
                                 the 16 bits of a file that has them (srup_image_deep, srup_image_rgb16);
                                 photos with other tones drawn anew (srup_engine_draw_toned_photo);
                                 a change that stays inside a mask (srup_job_keep_outside, srup_engine_draw_touched_photo);
                                 what a result says of the part that AI had in it (srup_image_write_options.ai_use);
                                 the steps on finished colors no longer cut their results to 0..1 (srup_color_apply);
                              14: soft parts, on finished pictures and without a model (srup_card_create): how blurred a picture is
                                 (srup_soft_blur), where a 4x result is much sharper than the 2x one (srup_soft_compare), and the 2x pixels
                                 laid over it there (srup_soft_apply);
                              15: pictures worked on finer than they are wanted (srup_job_create_finer, srup_grid.shrink);
                                 a painted color closer to the picked one (srup_color_match, srup_lighter_apply);
                                 a blur between two passes that follows the photo (srup_between_blur);
                              16: tiles joined on a card (srup_blend_options.card);
                                 how much of a tile a run computes (srup_job_go_on, srup_job_tile_share);
                                 a pale painted color, asked for stronger (srup_match_piece.raise), and where it ends (srup_match_layer.grow, feather);
                                 8-bit pictures resized on a card (srup_resize8), and the application's final adjustments (srup_finish_apply) */
/* 1000 to 1999 are reserved for the fork speedyrulz/SR-Upscale (1000 + the number of the interface here that it is built
   on) and never used here. The fork sets its own number below this check. */
#if SRUP_API_VERSION >= 1000 && SRUP_API_VERSION <= 1999
#error "SRUP_API_VERSION: 1000 to 1999 are reserved for the fork speedyrulz/SR-Upscale; go on with 2000"
#endif
/* The number this engine reports: 1000 + upstream's, for upstream's interface plus srup_job_import_layer (a model layer
   computed on another machine). So 1016 is upstream's 16. Upstream keeps 1000 to 1999 free for this fork, so no build of
   upstream's is ever taken for this one. (Earlier numbers of this fork: 9, up to its version 0.5.0, was upstream's 8 and the
   import; 1011 was upstream's 11.) */
enum { SRUP_UPSTREAM_API_VERSION = SRUP_API_VERSION };
#undef SRUP_API_VERSION
#define SRUP_API_VERSION 1016 /* a plain number, for #if; a unit test compares it with the one above */

/* Most devices one engine can use (srup_engine_options.devices). */
#define SRUP_MAX_DEVICES 8

/* ---- status ---------------------------------------------------------------------------------------------------- */

typedef enum srup_status {
    SRUP_OK = 0,
    SRUP_CANCELLED = 1,
    SRUP_E_INVALID_ARGUMENT = 2,
    SRUP_E_BUSY = 3,
    SRUP_E_NOT_FOUND = 4,
    SRUP_E_IO = 5,
    SRUP_E_EXISTS = 6,
    SRUP_E_UNSUPPORTED_FILE = 7,
    SRUP_E_UNSUPPORTED_SETTING = 8,
    SRUP_E_MISMATCH = 9,
    SRUP_E_TILES_MISSING = 10,
    SRUP_E_IMAGE_DECODE = 11,
    SRUP_E_NO_DEVICE = 12,
    SRUP_E_DEVICE_UNSUPPORTED = 13,
    SRUP_E_DEVICE_OUT_OF_MEMORY = 14,
    SRUP_E_HOST_OUT_OF_MEMORY = 15,
    SRUP_E_DEVICE_LOST = 16,
    SRUP_E_RECORD = 17,
    SRUP_E_INTERNAL = 99
} srup_status;

SRUP_API uint32_t srup_api_version(void);             /* SRUP_API_VERSION of the library */
SRUP_API const char* srup_engine_version(void);       /* "major.minor.patch", such as "0.1.1"; static */
SRUP_API const char* srup_status_name(srup_status s); /* "SRUP_E_BUSY"; static */
/* Message of the last failed call on this thread (UTF-8); valid until this thread's next call into the engine. */
SRUP_API const char* srup_last_error_message(void);
/* After SRUP_E_DEVICE_OUT_OF_MEMORY on this thread, for "needs X MiB, Y MiB free": needed = the dedicated VRAM the
   call required free, that is what it still had to allocate plus the 256 MiB reserve described at
   srup_estimate_memory; free = what it measured, below needed (the free figure; with its test memory written, what
   was available once Windows had lowered the budget; when the test memory could not be allocated in full, what
   could, in pieces of 256 MiB). Both 0 after any other result. Either pointer may be NULL. */
SRUP_API void srup_last_error_memory(uint64_t* needed_bytes, uint64_t* free_bytes);

/* ---- common types ---------------------------------------------------------------------------------------------- */

typedef struct srup_rect {
    int32_t x, y, width, height;
} srup_rect;

typedef enum srup_attention {
    SRUP_ATTENTION_DEFAULT = 0, /* flash2 when built, else mea */
    SRUP_ATTENTION_FLASH2 = 1,
    SRUP_ATTENTION_MEA = 2,  /* the reference's kernel */
    SRUP_ATTENTION_INT8 = 3, /* SageAttention, approximate */
    SRUP_ATTENTION_NAIVE = 4 /* test baseline */
} srup_attention;

typedef enum srup_int8_path {
    SRUP_INT8_DEFAULT = 0, /* fused */
    SRUP_INT8_FUSED = 1,   /* W8A8, INT8 weights resident */
    SRUP_INT8_DEQUANT = 2  /* dequantized to BF16 at load */
} srup_int8_path;

typedef enum srup_pixel_format {
    SRUP_FORMAT_RGB8 = 1,   /* 3 bytes per pixel; v -> uint8(min(max(v * 255, 0), 255)), truncating like the reference */
    SRUP_FORMAT_BGRA8 = 2,  /* 4 bytes per pixel, same conversion, alpha 255 */
    SRUP_FORMAT_RGB_F32 = 3, /* 12 bytes per pixel, float32 in [0, 1] */
    SRUP_FORMAT_GRAY8 = 4    /* 1 byte per pixel, grey (sRGB tone curve); srup_image_write only */
} srup_pixel_format;

/* ---- cancellation ---------------------------------------------------------------------------------------------- */

typedef struct srup_cancel srup_cancel;
typedef struct srup_card srup_card; /* srup_card_create */
SRUP_API srup_status srup_cancel_create(srup_cancel** out);
SRUP_API void srup_cancel_request(srup_cancel* c); /* any thread, any time */
SRUP_API void srup_cancel_reset(srup_cancel* c);   /* only while no call uses it */
SRUP_API int32_t srup_cancel_requested(const srup_cancel* c);
SRUP_API void srup_cancel_destroy(srup_cancel* c);

/* ---- queries without GPU or weights ---------------------------------------------------------------------------- */

typedef enum srup_file_kind { SRUP_FILE_UNKNOWN = 0, SRUP_FILE_TRANSFORMER = 1, SRUP_FILE_VAE = 2 } srup_file_kind;
typedef enum srup_generation {
    SRUP_GEN_NONE = 0,
    SRUP_GEN_A = 1, /* art0123 repack */
    SRUP_GEN_B = 2  /* official */
} srup_generation;
typedef enum srup_precision { SRUP_PRECISION_BF16 = 0, SRUP_PRECISION_INT8_CONVROT = 1 } srup_precision;
typedef enum srup_vae_layout {
    SRUP_VAE_NONE = 0,
    SRUP_VAE_BFL = 1,
    SRUP_VAE_DIFFUSERS = 2,
    SRUP_VAE_TAEF1 = 3 /* the tiny autoencoder TAEF1 (madebyollin/taef1): faster, less faithful; runs in BF16 */
} srup_vae_layout;
/* Which model a transformer file holds (by its tensor names and shapes). */
typedef enum srup_variant {
    SRUP_VARIANT_NONE = 0,  /* not a usable transformer (VAEs, unknown files) */
    SRUP_VARIANT_4B = 1,    /* Kandinsky ImageSR 2.0 (4B): 50 blocks of full width; generation tells official or repack */
    SRUP_VARIANT_FLASH = 2, /* Kandinsky ImageSR 2.0 Flash (2B): 47 blocks of varying width, neighbourhood attention */
    SRUP_VARIANT_OTHER = 3  /* another uniform shape the engine runs like the 4B model (such as a pruned 2.7B) */
} srup_variant;

#define SRUP_SCALE_X1 0x1u
#define SRUP_SCALE_X2 0x2u
#define SRUP_SCALE_X4 0x4u

typedef struct srup_file_info {
    uint32_t size;
    srup_file_kind kind;
    srup_generation generation; /* transformers */
    srup_precision precision;   /* transformers */
    srup_vae_layout vae_layout; /* VAEs */
    uint32_t scales;            /* SRUP_SCALE_* bits; transformers */
    uint64_t file_bytes;
    uint64_t device_bytes;         /* weights as held on the GPU (INT8 files: fused path) */
    uint64_t device_bytes_dequant; /* INT8 files: weights with SRUP_INT8_DEQUANT; otherwise equal to device_bytes */
    char fingerprint[72];          /* "sha256:" + 64 hex digits of size, header and three 1 MiB data samples */
    char reason[256];              /* UTF-8: why the file is unknown or unusable */
    srup_variant variant;          /* transformers; SRUP_VARIANT_NONE otherwise */
} srup_file_info;
SRUP_API void srup_file_info_init(srup_file_info* info);
/* Reads the safetensors header and about 3 MiB of data; loads no weights. SRUP_OK also for an unrecognised file
   (kind SRUP_FILE_UNKNOWN, reason filled); errors only when the file cannot be read. */
SRUP_API srup_status srup_identify_file(const wchar_t* path, srup_file_info* out);

/* Timesteps, for a caller that sets srup_job_settings.timestep itself (such as video mode's sizes between the
   scales). list SRUP_TIMESTEPS_BAKED: the values baked into the transformer file at `path`, in the file's order, found
   as srup_engine_load finds them (header metadata, then a config.json beside the file, then the built-in lists);
   reads the header and about 3 MiB of data, loads no weights; SRUP_E_UNSUPPORTED_FILE if the file is not a usable
   transformer. list 1, 2 or 4: the nine Creativity presets (creativity 0 to 8) at that scale, the same for every
   model; path is not read and may be NULL. *count gets how many values there are; out may be NULL with capacity 0 to
   ask for the count only; otherwise capacity must be at least *count (SRUP_E_INVALID_ARGUMENT, *count still set). */
#define SRUP_TIMESTEPS_BAKED 0
SRUP_API srup_status srup_get_timesteps(const wchar_t* path, int32_t list, float* out, int32_t capacity,
                                        int32_t* count);

/* How a picture is cut into tiles. */
typedef enum srup_tiling {
    /* The fitted tiles of version 0.4.0 and earlier, to make their results again byte for byte (with their overlap, 0.25
       unless it was changed). One tile size per job, width and height chosen separately from 896 to 1152 output pixels in
       steps of 32; the fewest tiles that cover the picture with neighbours overlapping by at least overlap * 1024 output
       pixels; the last tile of a row or column flush with the picture's edge; a picture smaller than 896 pixels on a side
       padded (replicate) up to 896 on that side. */
    SRUP_TILING_FITTED = 0,
    /* The reference's grid of 1024 x 1024 tiles with the overlap a fraction of the tile, as earlier versions (to
       reproduce their results bit for bit). */
    SRUP_TILING_GRID1024 = 1,
    /* One tile, the whole picture, through the Flash model as its authors run it (fast.run_flash: the VAE in tiles of
       at most 1024 pixels blended in latent and pixel space, one transformer pass over the whole latent, the colour
       fix on the whole picture). Flash only, within its published limits: input sides up to 2048 pixels, result
       sides up to 8192. Faster than tiles and closer to the reference, but its working memory grows with the
       picture (about 15 GiB for an 8192 x 8192 result). srup_engine_choose_tiling picks it for fitted tiles
       when the card is large enough; asked for directly, srup_engine_run refuses it for the 4B model
       (SRUP_E_UNSUPPORTED_SETTING) and for a picture beyond the limits. The grid has one tile: input the picture,
       output the result, no padding. The record names the plan ("whole"). */
    SRUP_TILING_WHOLE = 2,
    /* The default: tiles fitted to the picture by their area, 896 x 896 to 1152 x 1152 output pixels in any shape with
       sides that are multiples of 16 and at most 1456. The picture is cut into strips, rows or columns; the tiles of a
       strip are equal, and strips may differ in thickness, tile length and number of tiles. The cheapest such plan whose
       neighbours overlap by at least overlap * 1024 output pixels, to the nearest 16 (96 at the default 0.10, and at any
       smaller overlap). The plan is centred: two or more tiles in a row reach up to 16 output pixels past each edge of the
       picture, and what they are longer still goes into wider overlaps; a single one reaches past both edges alike. What
       lies there is the picture mirrored, for the first 16 output pixels; from there on the last of them is repeated. Two
       neighbours are blended over 64 pixels in the middle of their overlap, and the fine detail there is given the
       strength it has in the tiles, which a plain blend softens. */
    SRUP_TILING_AREA = 3
} srup_tiling;

typedef struct srup_grid {
    uint32_t size;
    int32_t width, height;               /* input size (after any pre-resize) */
    int32_t scale;                       /* 1, 2 or 4 */
    double overlap;                      /* (0, 1) */
    int32_t tile;                        /* the larger of tile_width and tile_height */
    int32_t input_tile;                  /* tile / scale */
    int32_t stride;                      /* input pixels between tile origins (grid1024; fitted: the largest step
                                            across or down) */
    int32_t padded_width, padded_height; /* input after padding to hold every tile (SRUP_TILING_AREA: on all sides) */
    int32_t output_width, output_height; /* width * scale, height * scale: the result */
    /* Tile index = row * cols + col, except with SRUP_TILING_AREA: there rows is the number of strips and cols the
       most tiles of one, tiles are numbered strip by strip, and tile_count is less than rows * cols when strips differ. */
    int32_t rows, cols, tile_count;
    /* Added with fitted tiles (a caller with an older, shorter struct gets them cut off and fitted tiling): */
    int32_t tile_width, tile_height; /* output size of the tile with the largest area (every tile's, but for
                                        SRUP_TILING_AREA: srup_grid_tile); 1024 x 1024 with grid1024 */
    srup_tiling tiling;              /* the plan; srup_grid_tile and srup_grid_order_nearest recompute it from here */
    int64_t tile_pixels;             /* output pixels of all tiles together: the work (API version 10) */
    int32_t shrink; /* 1; or that of srup_grid_compute_finer (API version 15): the model has every tile so many times larger, and tile_pixels
                       counts them so */
} srup_grid;

#define SRUP_BORDER_TOP 0x1u
#define SRUP_BORDER_BOTTOM 0x2u
#define SRUP_BORDER_LEFT 0x4u
#define SRUP_BORDER_RIGHT 0x8u

typedef struct srup_tile_info {
    uint32_t size;
    int32_t index, row, col; /* SRUP_TILING_AREA: row is the strip, which may stand, and col the place in it */
    srup_rect input;   /* crop of the padded input */
    srup_rect output;  /* the tile in output pixels (may reach into the padding; SRUP_TILING_AREA: x and y may be negative) */
    srup_rect visible; /* output clipped to the result */
    uint32_t border;   /* SRUP_BORDER_*: sides on the image edge, where the blend weight is flat */
    uint64_t seed;     /* derived from the job seed and (row, col); reserved for per-tile noise */
} srup_tile_info;

/* The tile plan of a job with these settings. srup_grid_compute is srup_grid_compute_ex with SRUP_TILING_FITTED. */
SRUP_API srup_status srup_grid_compute(int32_t width, int32_t height, int32_t scale, double overlap, srup_grid* out);
SRUP_API srup_status srup_grid_compute_ex(int32_t width, int32_t height, int32_t scale, double overlap,
                                          srup_tiling tiling, srup_grid* out);
SRUP_API srup_status srup_grid_tile(const srup_grid* grid, int32_t index, int64_t job_seed, srup_tile_info* out);
/* All tile indices (count must be tile_count), nearest first to the output pixel (x, y): distance to the centre of
   the tile's visible rectangle, ties by index. */
SRUP_API srup_status srup_grid_order_nearest(const srup_grid* grid, int32_t x, int32_t y, int32_t* indices,
                                             int32_t count);

typedef struct srup_memory_estimate {
    uint32_t size;
    uint64_t device_weights; /* transformer + VAE as held on the GPU */
    uint64_t device_scratch; /* shared arena, per-tile buffers, workspaces: for the grid's largest tile, or for the
                                largest of any plan (1152 x 1152) without a grid; one stage at a time (the tile
                                pipeline, srup_run_options.tile_pipeline, takes more where it is free) */
    uint64_t device_runtime; /* CUDA context and kernels (measured constant, approximate) */
    uint64_t device_total;   /* the three above plus the 256 MiB margin the engine keeps free (see below) */
    uint64_t host_job; /* the job's input copy and full tile cache for this grid (0 without a grid) */
} srup_memory_estimate;
/* Device and host memory a configuration needs. The engine never lets the driver place its memory in system RAM
   (Windows' "sysmem fallback", hundreds of times slower): srup_engine_load, and srup_engine_run when the scratch
   arena is not held, first check that what they still have to allocate fits in the GPU's free dedicated memory
   with a margin of 256 MiB to spare (the free figure moves by up to about 150 MiB under memory pressure; the
   estimates are within +10 MiB), allocating and writing that much in pieces of 256 MiB so that Windows settles the
   process's budget (memory committed but not yet used, by this or other programs, is not in the free figure; a piece
   that goes over the budget stops the test; a cancel is seen between pieces), and return
   SRUP_E_DEVICE_OUT_OF_MEMORY otherwise
   (srup_last_error_memory gives the figures). Measured on one card: 0.02-0.12 s with the CUDA context already
   created, about 0.5 s for the first load of a process (creating the context); the bound is 1 s. With the system's
   memory commit nearly used up (under 1 GiB left), load and run return SRUP_E_HOST_OUT_OF_MEMORY before calling
   CUDA, whose library can fail badly in that state.
   Each engine allocation during a load or run is checked again, so memory another program took in between is
   also refused. Not covered: another program taking memory during a run, after which the driver may move the
   engine's memory out.
   Comparing this estimate with the free VRAM before a load is advisory only: Windows lowers a process's budget as
   its usage approaches it (by about 1.1 GB on one 32 GB card), so the free figure at rest promises more than a load
   can get, and memory other programs hold can also be given back. Only srup_engine_load and srup_engine_run decide;
   an application must not block a load on this comparison. */
SRUP_API srup_status srup_estimate_memory(const srup_file_info* transformer, const srup_file_info* vae,
                                          srup_int8_path int8, srup_attention attention,
                                          const srup_grid* grid /* may be NULL */, srup_memory_estimate* out);

typedef struct srup_device_info {
    uint32_t size;
    int32_t index;
    char name[256];
    int32_t cc_major, cc_minor;
    uint64_t total_bytes;
    uint8_t luid[8];   /* adapter LUID, to match a DXGI adapter */
    int32_t supported; /* compute capability 8.6 or newer */
    uint8_t uuid[16];  /* the device's UUID: stays the same across restarts and device order (to remember a choice) */
} srup_device_info;
/* Device queries create no CUDA context. Indices are CUDA's (CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES apply). */
SRUP_API srup_status srup_device_count(int32_t* count);
SRUP_API srup_status srup_device_get_info(int32_t index, srup_device_info* out);

/* ---- images ---------------------------------------------------------------------------------------------------- */

typedef struct srup_image srup_image;
/* WIC decode with EXIF orientation applied and ICC profiles converted to sRGB; the SHA-256 of the file's bytes is
   taken from the bytes read. */
SRUP_API srup_status srup_image_load(const wchar_t* path, srup_image** out);
/* Copies 8-bit pixels (SRUP_FORMAT_RGB8 or SRUP_FORMAT_BGRA8, alpha ignored), taken as sRGB. No hash. */
SRUP_API srup_status srup_image_from_pixels(int32_t width, int32_t height, srup_pixel_format format,
                                            const void* pixels, size_t stride, srup_image** out);
SRUP_API int32_t srup_image_width(const srup_image* img);
SRUP_API int32_t srup_image_height(const srup_image* img);
SRUP_API const uint8_t* srup_image_rgb8(const srup_image* img); /* interleaved RGB, stride 3 * width */
/* 1 for a gray or RGB file with more than 8 bits for a channel; 0 for any other, for CMYK and for an image made of pixels. */
SRUP_API int32_t srup_image_deep(const srup_image* img);
/* The same picture with 16 bits for each channel (interleaved RGB, 65535 = white), for edits, which would show the steps of 8 bits. Of
   an image that is deep the file is read again at the first call, and the pixels are kept with the image (6 bytes for each). *rgb is
   NULL when it is not deep, and when its file is gone, is locked or has changed: srup_image_rgb8 is all there is then. The two differ
   by up to one step of 8 bits, for srup_image_rgb8 is cut, not rounded. Jobs are made of srup_image_rgb8 in any case. Any thread;
   SRUP_E_HOST_OUT_OF_MEMORY when there is too little memory, and the next call tries again. */
SRUP_API srup_status srup_image_rgb16(const srup_image* img, const uint16_t** rgb);
SRUP_API const char* srup_image_sha256(const srup_image* img);  /* 64 hex digits, or "" */
SRUP_API int32_t srup_image_note_count(const srup_image* img);  /* colour notes (profile not applied, ...) */
SRUP_API const char* srup_image_note(const srup_image* img, int32_t i);
SRUP_API void srup_image_destroy(srup_image* img);

/* ---- jobs (host memory only) ----------------------------------------------------------------------------------- */

typedef struct srup_job_settings {
    uint32_t size;
    int32_t scale;            /* 1, 2 or 4; default 2 */
    int32_t creativity;       /* 0..8, the reference's presets; default 4 */
    float timestep;           /* > 0: explicit timestep (must be baked in the file; test aid); default 0 */
    double overlap;           /* (0, 1), above 0 so that tiles overlap; default 0.10, which is also the least that
                                 SRUP_TILING_AREA takes (a smaller one counts as 0.10, in the grid and in the record too) */
    srup_attention attention; /* default SRUP_ATTENTION_DEFAULT */
    int32_t exact_input;      /* "exact input" encoder; default 0 */
    int64_t seed;             /* recorded; per-tile seeds derive from it; no effect on pixels today */
    srup_tiling tiling;       /* default SRUP_TILING_AREA; a caller with an older, shorter struct gets SRUP_TILING_FITTED */
    /* The id of the adapter the tiles run with (API version 9): the engine must hold it then
       (srup_engine_set_upscale_adapter). Default "": without, whatever the engine holds. */
    char upscale_adapter[64];
    /* 1: creativity goes over a gentler range (API version 12), for a picture that srup_engine_draw_photo said it of: its
       detail was drawn already, and the presets would sharpen that. No effect at scale 1, or with a timestep. Default 0. */
    int32_t gentle;
    /* The model gives every tile a broad brightness of its own, a few levels off the picture's, which shows in an even sky as steps
       from tile to tile. 0: each tile gets the picture's before the tiles are joined (SRUP_TILING_AREA with two tiles or more, not Flash,
       whose results have it already). 1: it keeps its own, as before API version 13, and as for a caller with an older, shorter struct;
       to go on with a video that was begun so. The other tilings always keep them. Default 0. */
    int32_t own_tones;
} srup_job_settings;
SRUP_API void srup_job_settings_init(srup_job_settings* s);

typedef struct srup_job srup_job;
/* Copies the image (planar float32, padded). The grid follows from the image size, scale, overlap and tiling. */
SRUP_API srup_status srup_job_create(const srup_image* image, const srup_job_settings* settings, srup_job** out);
/* A finished picture drawn once more (API version 15): the model has `image` at twice its size (bicubic), and each of its tiles is at once reduced to
   the picture's own size (Lanczos), matched to the picture there, in its broad tones, its softness and its grain, and reduced to its part of
   width x height. The picture is shrink / 2 times that; shrink: 2, 4 or 8. The job is then one of a result of width x height at scale 1: its grid and
   its tiles, 7 bytes for a pixel, have that size. The grain is kept beside the tiles, to be added after whatever is done to the picture:
   SRUP_LAYER_GRAIN. Neither the enlarged picture nor its tiles are ever in memory as a whole; the job shares the image, which may be destroyed. settings:
   scale 1, a timestep of the model's, SRUP_TILING_AREA, no adapter, and without SRUP_LAYER_BICUBIC and srup_job_import_layer. srup_grid_compute_finer: its tile plan. */
SRUP_API srup_status srup_job_create_finer(const srup_image* image, const srup_job_settings* settings, int32_t width, int32_t height, int32_t shrink, srup_job** out);
SRUP_API srup_status srup_grid_compute_finer(int32_t width, int32_t height, int32_t shrink, double overlap, srup_grid* out);
SRUP_API srup_status srup_job_destroy(srup_job* job); /* SRUP_E_BUSY while a run uses it */
SRUP_API srup_status srup_job_get_grid(const srup_job* job, srup_grid* out);
SRUP_API srup_status srup_job_get_settings(const srup_job* job, srup_job_settings* out);
SRUP_API int32_t srup_job_tile_done(const srup_job* job, int32_t index);
SRUP_API int32_t srup_job_tiles_done(const srup_job* job);
/* One computed tile's pixels: the full tile (srup_tile_info.output), row 0 = tile top. SRUP_E_TILES_MISSING if the
   tile is not computed, or came with an imported layer (srup_job_import_layer), which has no single tiles. As the model made
   it, without what srup_job_settings.own_tones 0 adds. Any thread, also inside the tile callback. */
SRUP_API srup_status srup_job_tile_pixels(const srup_job* job, int32_t index, srup_pixel_format format,
                                          void* pixels, size_t stride);

typedef enum srup_blend_mode {
    SRUP_BLEND_FINAL = 0,  /* every covering tile must be present (else SRUP_E_TILES_MISSING); equals the full run */
    SRUP_BLEND_PARTIAL = 1 /* tiles present only, normalised by their weights */
} srup_blend_mode;
typedef enum srup_layer {
    SRUP_LAYER_MODEL = 0,  /* the upscaled tiles */
    SRUP_LAYER_BICUBIC = 1, /* the per-tile bicubic inputs, blended with the same windows (for Fidelity) */
    SRUP_LAYER_GRAIN = 2   /* of srup_job_create_finer: what is to be added to the finished picture, as r = g = b around 0; SRUP_FORMAT_RGB_F32 */
} srup_layer;

typedef struct srup_blend_options {
    uint32_t size;
    srup_rect region; /* output pixels; width or height 0 = the whole result */
    srup_blend_mode mode;
    srup_layer layer;
    srup_pixel_format format;
    void* pixels; /* destination for the region, row 0 = region top */
    size_t stride;
    uint8_t* coverage; /* optional: 1 where a pixel was written, 0 where no present tile covers it */
    size_t coverage_stride;
    srup_card* card; /* the card that joins the tiles; NULL: the processor (API version 16). The same pixels, to the last bit. It takes no memory for it
                        beyond what the handle has, and waits only for a piece of another blend with this handle. With colors that are held
                        (srup_job_hold_colors, srup_job_hold_hints) the processor does it all the same. When the call fails some pixels may have been
                        written; the same call with NULL writes them all. */
} srup_blend_options;
SRUP_API void srup_blend_options_init(srup_blend_options* o);
/* Adds the covering tiles of each pixel in row-major grid order, whatever order they were computed in. Partial
   mode: where the present tiles' weights sum to zero (a tile's first row or column next to a missing neighbour),
   the first present covering tile's own value is written; pixels covered by no present tile are left untouched
   (coverage 0). Where all covering tiles are present the result equals SRUP_BLEND_FINAL. The final blend of a
   tiled Flash job whose colors are not held (srup_job_hold_colors) ends with a colour correction that reads up to 31 pixels around the region: partial mode applies
   it when every tile covering those pixels is present, and leaves it out of the whole region otherwise. In the same way
   the seams of SRUP_TILING_AREA have their fine detail strengthened only where every tile it takes is present: it reads
   up to 20 pixels (20 more than the 31 of Flash), so a tile can change pixels up to 4 pixels outside its rectangle. */
SRUP_API srup_status srup_job_blend(const srup_job* job, const srup_blend_options* o, srup_cancel* cancel);

/* For the job of a photo that was painted (SRUP_ADAPTER_PAINT; API version 9): the model fits the paint to the borders of
   things, but its tiles come out a little paler than it, each in its own way. With this, whatever is broader than `sigma`
   pixels of the result has the paint's colour again, and the tiles' colours count `gain` times:
   ab = gain * ab + blur(paint - gain * ab), in CIELAB; the lightness stays the tiles'. */
typedef struct srup_color_hold {
    uint32_t size;
    const float* ab; /* the a* plane, then the b* plane, width x height each, over the whole result; copied */
    int32_t width, height;
    float sigma, gain; /* the upscale adapter's: srup_adapter_info.numbers[0] and [1]; default 128 and 1.1 */
} srup_color_hold;
SRUP_API void srup_color_hold_init(srup_color_hold* h);
/* From now on every blend of the job's model layer is held (NULL: no longer). In partial mode the colours near missing
   tiles are not final: a region's are once every tile within 2.5 * sigma + 32 pixels of it is there. With all tiles the
   result does not depend on their order. SRUP_E_BUSY while a run or a blend uses the job, SRUP_E_UNSUPPORTED_SETTING with
   an imported layer (srup_job_import_layer). */
SRUP_API srup_status srup_job_hold_colors(srup_job* job, const srup_color_hold* hold);

/* For the job of a photo with colors laid on by hand (srup_touch_colors.color; API version 13): the model lets a small patch of color
   fade or spread, and srup_job_hold_colors averages mostly over what is not the patch. With this the hints have again, on average over 32
   pixels of the result and over hints of a like color, the a* and b* of the job's own input. It comes after srup_job_hold_colors, or
   without it, and with any model. Pixels without a weight stay as they are to the last bit; the lightness stays everywhere. */
typedef struct srup_hint_part {
    srup_rect at;
    const uint16_t* weight; /* at.width * at.height: the hint's weight, 0..65535 for 0..1 */
} srup_hint_part;
typedef struct srup_hint_hold {
    uint32_t size;
    int32_t width, height;       /* of the picture that the parts lie in, which covers the whole result: the size of the job's input, or
                                    another up to that of the result (the input of the first of two passes) */
    int32_t count;
    const srup_hint_part* parts; /* they do not overlap; elsewhere the weight is 0; copied */
} srup_hint_hold;
SRUP_API void srup_hint_hold_init(srup_hint_hold* h);
/* From now on every blend of the job's model layer has it (NULL: no longer). In either mode the colors near missing tiles are not final:
   a region's are once every tile within 84 pixels of it is there, within 31 more with Flash, and within 2.5 * sigma + 32 more with
   srup_job_hold_colors. With all tiles the result does not depend on their order. It is no part of a tile (srup_job_take_tile). About 16 bytes
   of memory for each pixel of the job's input near a hint, and 2 for each of the weights there. SRUP_E_BUSY while a run or a blend uses the
   job, SRUP_E_UNSUPPORTED_SETTING with an imported layer (srup_job_import_layer). */
SRUP_API srup_status srup_job_hold_hints(srup_job* job, const srup_hint_hold* hold);

/* Finished tiles in other jobs (API version 13), for a photo of which only a part has changed: a new job of the changed photo
   takes over every tile that would come out the same, and a run computes the rest. A tile is shared, not copied: the jobs and
   the srup_tile objects of it hold the same memory (6 bytes for each pixel of srup_tile_info.output), which goes with the last
   of them. The first of these calls for a job reads its whole input, on several threads (0.04 s for 50 megapixels). */
typedef struct srup_tile srup_tile;
/* A computed tile of a job, which may be destroyed before it. SRUP_E_TILES_MISSING if the tile is not computed, or came with an
   imported layer (srup_job_import_layer), also where srup_job_tile_done says 1. Any thread, also inside the tile callback. */
SRUP_API srup_status srup_job_share_tile(const srup_job* job, int32_t index, srup_tile** out);
/* Puts a tile into the job as its tile `index`, as if a run had computed it; a run then skips it. SRUP_E_MISMATCH, and the job
   stays as it is, unless the tile is the one a run would make: from the same input pixels, at the same place of the same plan,
   with the same settings, and with the model, VAE and adapter of the tiles that are there already. A tile that is there already
   stays. The colors that are held (srup_job_hold_colors) are not part of a tile. SRUP_E_BUSY while a run or a blend uses the job.
   A job without tiles does not know which model is wanted: it takes any model's tile and is bound to that model from then on.
   srup_engine_run compares it with the engine's, also when no tile is missing, and gives SRUP_E_MISMATCH. A caller that does
   not run a complete job must offer only tiles made with the same model files, VAE precision and INT8 path. SRUP_E_EXISTS for a
   job with an imported layer (srup_job_import_layer). */
SRUP_API srup_status srup_job_take_tile(srup_job* job, int32_t index, const srup_tile* tile);
/* Not while another call uses the tile. */
SRUP_API srup_status srup_tile_destroy(srup_tile* tile);

/* A change that stays inside a mask (API version 13): the photo of `job` is that of `before` but for a part of it, and so is its result
   to be. The model draws a whole tile a little differently when a part of it changes; with this, a tile has the pixels of the same tile of
   `before`, to the last bit, where the mask is 0, its own where it is 1, and a mixture in between. mask: values 0..1, row by row, of the
   whole picture at a size of its own (bilinear in between); it should be more than 0 wherever the two photos differ. Copied. A tile that the
   mask does not touch is the one of `before` (srup_job_take_tile takes it from there; a run does, too). A tile of `before` that is not there is computed first, in the same run, and stays in
   `before`, which may be destroyed after this call (SRUP_E_BUSY while a run of `job` goes on, which uses it, too). The two jobs must have the same plan and settings (SRUP_E_MISMATCH), and `before`
   no such other job itself. Once for each job, before its first tile, and before srup_job_take_tile and srup_job_share_tile. The colors that are held
   (srup_job_hold_colors, srup_job_hold_hints) come after it and reach a little beyond the mask. With SRUP_TILING_WHOLE only the places where
   the mask is more than 0 are computed, each with a margin of 128 output pixels, unless that is most of the picture. With SRUP_TILING_AREA and one
   device those places are upscaled as small pictures of their own and laid into the tiles, with the broad brightness of the photo, where that is less
   to compute than the tiles; then a run goes on to all such tiles once it is asked for one, unless it has a list.
   SRUP_E_UNSUPPORTED_SETTING when `before` has an imported layer (srup_job_import_layer), which has no tiles to keep; a run of `job` gives it when
   `before` got one since. */
SRUP_API srup_status srup_job_keep_outside(srup_job* job, srup_job* before, const float* mask, int32_t mask_width, int32_t mask_height);
/* The next stroke (API version 16): `earlier` keeps the outside of a mask of the same size at the same photo, and has another part of it changed. What of
   `job` differs from it by no more than a level or two is taken from there, and a run does not compute it: tiles that are complete with that, or, with
   SRUP_TILING_WHOLE and SRUP_TILING_AREA, all but the places that differ. Such differences do not add up over several jobs. After srup_job_keep_outside and
   srup_job_take_tile, before a run. tiles, or NULL: how many tiles took something. 0 is no error: nothing fits. */
SRUP_API srup_status srup_job_go_on(srup_job* job, const srup_job* earlier, int32_t* tiles);
/* The share of a tile's area that a run computes for it then; 1 for every other tile (API version 16). */
SRUP_API srup_status srup_job_tile_share(const srup_job* job, int32_t index, double* share);

/* ---- engine (GPU) ---------------------------------------------------------------------------------------------- */

typedef struct srup_engine srup_engine;
typedef void (*srup_progress_fn)(void* user, double fraction); /* 0..1, on the loading thread */

/* The arithmetic of the VAE's convolutions (added with the FP16 VAE). */
typedef enum srup_vae_precision {
    /* The default: FP16 operands with an FP16 accumulator, about 1.5x the speed of BF16 on GeForce cards, closer to a
       float32 VAE than BF16 is; the bias, the residual, the GroupNorm statistics and the attention's scores stay in
       float32. */
    SRUP_VAE_FP16 = 0,
    /* BF16 operands with float32 accumulation: the engine's output before the FP16 VAE, byte for byte. */
    SRUP_VAE_BF16 = 1,
    /* Reserved (an INT8 VAE); srup_engine_load returns SRUP_E_UNSUPPORTED_SETTING. */
    SRUP_VAE_INT8 = 2
} srup_vae_precision;
/* "fp16", "bf16" or "int8" (the record's name for it); "" for another value. */
SRUP_API const char* srup_vae_precision_name(srup_vae_precision p);

typedef struct srup_engine_options {
    uint32_t size;
    const wchar_t* transformer_path;
    const wchar_t* vae_path;
    int32_t device;      /* CUDA device index; default 0 (used when device_count is 0) */
    srup_int8_path int8; /* INT8 files only */
    srup_progress_fn progress; /* over the whole load, all devices */
    void* progress_user;
    /* Several devices: a copy of both models on each, and srup_engine_run shares the tiles of a job between them.
       NULL or device_count 0 = the single `device` above. A list of one is checked like `device` (SRUP_E_NO_DEVICE,
       SRUP_E_DEVICE_UNSUPPORTED). A longer list: 2..SRUP_MAX_DEVICES distinct, supported device indices, otherwise
       SRUP_E_INVALID_ARGUMENT; the order sets the slot numbers (srup_engine_get_device_memory). */
    const int32_t* devices;
    int32_t device_count;
    /* Added with the FP16 VAE: default SRUP_VAE_FP16 (a caller with an older, shorter struct gets it too). A job's
       tiles are bound to the precision of its first tile, as to the model files: another engine's run of the same
       job is refused with SRUP_E_MISMATCH. */
    srup_vae_precision vae_precision;
} srup_engine_options;
SRUP_API void srup_engine_options_init(srup_engine_options* o);
/* Synchronous: call from a worker thread. SRUP_CANCELLED or an error leaves nothing allocated. SRUP_E_BUSY if an
   engine exists already in this process. SRUP_E_DEVICE_OUT_OF_MEMORY (within 1 s, see srup_estimate_memory;
   figures from srup_last_error_memory) when the weights would not fit in dedicated VRAM; this call, not a comparison of
   srup_estimate_memory with the free figure beforehand, is what decides (see srup_estimate_memory). With several
   devices every device must hold the models: a device that cannot fails the whole load (nothing stays allocated),
   and the error message names that device. */
SRUP_API srup_status srup_engine_load(const srup_engine_options* o, srup_cancel* cancel, srup_engine** out);
/* Eject: frees all device memory of the engine. Callable from any thread at any time, also while srup_engine_run
   runs on another thread: that run is cancelled at its next cancellation point (it returns SRUP_CANCELLED, its job
   keeps the finished tiles), destroy waits until it has returned, then frees everything. The application must not
   start another call on the engine once it has called destroy. SRUP_E_BUSY only from inside the engine's own call
   (a run callback). To stop a load in progress, cancel the load's token: it returns SRUP_CANCELLED with nothing
   loaded. */
SRUP_API srup_status srup_engine_destroy(srup_engine* e);
/* Resets the device: removes the process's CUDA context on it (any other CUDA user in the process loses its
   allocations; Direct3D is not affected). SRUP_E_BUSY while an engine uses this device. */
SRUP_API srup_status srup_device_release(int32_t device);
/* Frees the scratch arenas and per-tile buffers, the tile pipeline's too (the next run allocates them again). */
SRUP_API srup_status srup_engine_trim(srup_engine* e);
SRUP_API srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* transformer,
                                               srup_file_info* vae);
/* The VAE precision the engine was loaded with. */
SRUP_API srup_status srup_engine_get_vae_precision(const srup_engine* e, srup_vae_precision* out);

typedef struct srup_engine_memory {
    uint32_t size;
    uint64_t weights, scratch, held; /* engine allocations now */
    uint64_t peak;                   /* engine allocations, peak since load or the last reset */
    uint64_t device_free, device_total;
} srup_engine_memory;
/* With several devices: the sum over all of them (device_free and device_total too). */
SRUP_API srup_status srup_engine_get_memory(const srup_engine* e, srup_engine_memory* out);
/* The devices of an engine, by slot (0 .. count - 1, in the order of srup_engine_options.devices). */
SRUP_API srup_status srup_engine_get_device_count(const srup_engine* e, int32_t* count);
/* One device's figures; `device` (may be NULL) gets its CUDA index. */
SRUP_API srup_status srup_engine_get_device_memory(const srup_engine* e, int32_t slot, int32_t* device,
                                                   srup_engine_memory* out);
SRUP_API srup_status srup_engine_reset_peak(srup_engine* e);
/* The plan this engine would use for a picture of width x height at this scale when asked for `requested`, to put
   in srup_job_settings.tiling before srup_job_create. Fitted tiles (SRUP_TILING_AREA or SRUP_TILING_FITTED) become SRUP_TILING_WHOLE when the engine's
   transformer is Flash, the picture is within the model's published limits (and, for SRUP_TILING_AREA, needs two tiles
   or more: one that fits in a single tile has no seams, and the tile is faster), and the whole picture's working memory
   fits on every device of the engine by its total memory: weights, runtime and that working memory, plus the
   memory checks' margin, 384 MiB and 5% of the card. The choice is by total memory, not the memory free at the
   moment, so that the same picture gets the same plan (and result) on the same card; another program holding
   memory then makes srup_engine_run refuse with SRUP_E_DEVICE_OUT_OF_MEMORY instead of falling back to tiles.
   Other values are returned unchanged. */
SRUP_API srup_status srup_engine_choose_tiling(const srup_engine* e, int32_t width, int32_t height, int32_t scale,
                                               srup_tiling requested, srup_tiling* out);
/* Whether SRUP_TILING_WHOLE would find its working memory free at the moment, on every device of the engine: *fits is 0
   when other programs hold too much of it. On Windows srup_engine_run seldom refuses then: Windows makes room by moving
   their memory out, and all of them crawl. 1 also when the driver does not say (NVML). The figures are at most half a
   second old, so this can be asked for every picture of a list. Added with API version 10. */
SRUP_API srup_status srup_engine_whole_fits_now(const srup_engine* e, int32_t width, int32_t height, int32_t scale,
                                                int32_t* fits);

typedef struct srup_tile_result {
    uint32_t size;
    int32_t index, row, col;
    srup_rect visible; /* output pixels the tile contributes to */
    /* The bicubic input's time on the CPU and each stage's time. With the tile pipeline, the GPU time of each stage
       (the upload counted with the encode), and the stages of neighbouring tiles overlap. */
    double bicubic_ms, encode_ms, predict_ms, decode_ms;
    int32_t device; /* CUDA index of the device that computed the tile */
} srup_tile_result;
/* After a tile is stored in the job; on the running thread. Without the tile pipeline the GPU that computed it waits
   until it returns; with it, the GPU goes on with the next tiles meanwhile. Pixels: srup_job_tile_pixels or
   srup_job_blend, both allowed here. */
typedef void (*srup_tile_fn)(void* user, srup_job* job, const srup_tile_result* tile);
/* Pull order: asked before each tile, on the running thread; returns the next tile index, or -1 to stop (the run
   then returns SRUP_OK once the tiles in progress are done). An index the job already has, or one in progress on
   another device, is skipped and the callback asked again. */
typedef int32_t (*srup_next_tile_fn)(void* user, srup_job* job);

typedef struct srup_run_options {
    uint32_t size;
    const int32_t* tiles; /* order of computation; NULL = all tiles in grid order (ignored with next_tile) */
    int32_t tile_count;
    srup_next_tile_fn next_tile; /* optional; when set, it decides the order instead of the list */
    srup_tile_fn on_tile;
    void* user; /* passed to next_tile and on_tile */
    /* Added with API version 4. 1 (the default, also for a caller with an older, shorter struct): the tile pipeline.
       On each device the transformer works on one tile while the VAE decodes the tile before it and encodes the tile
       after it; the result is the same, byte for byte, about 5-8% faster, for about 0.2 GiB more VRAM (the VAE's own
       scratch arena and a second tile's buffers). Where that memory is not free the run goes one stage at a time
       instead (with several devices: all of them), as with 0. Whole pictures (SRUP_TILING_WHOLE) always run one stage
       at a time. A run without the pipeline frees its memory. */
    int32_t tile_pipeline;
} srup_run_options;
SRUP_API void srup_run_options_init(srup_run_options* o);
/* Computes the listed (or pulled) tiles that the job does not have yet, in that order, and stores each in the job.
   Returns SRUP_OK when all listed tiles are present (or next_tile returned -1), SRUP_CANCELLED (finished tiles
   kept, the tiles in progress discarded: one, or with the tile pipeline up to three per device; next_tile asks for
   a tile while the device still works on the one before), or an error (finished tiles kept). Binds the job to this
   engine's model on its first tile.
   Several devices: each device computes one tile at a time (with the tile pipeline two, and asks for the next while
   they are in progress) and takes the next one when it is done, so the tiles are finished out of order. next_tile
   and on_tile are still called only on the calling thread, one call at a time.
   A cancel, an Eject or an error on one device stops all of them (the first error is returned). Tiles computed on
   different devices can differ slightly in their pixels (other kernels per GPU architecture). */
SRUP_API srup_status srup_engine_run(srup_engine* e, srup_job* job, const srup_run_options* o, srup_cancel* cancel);

/* ---- a model layer from another machine (not in upstream's interface: SRUP_API_VERSION above 1000) ------------------- */

/* The model that computed an imported layer: what srup_job_record writes. Texts are UTF-8 and copied. */
typedef struct srup_layer_source {
    uint32_t size;
    /* As srup_identify_file gave them on the other machine. Used: kind, generation, variant, precision, vae_layout,
       file_bytes and fingerprint. */
    const srup_file_info *transformer, *vae;
    const char* transformer_name; /* file names; folders are cut off */
    const char* vae_name;
    srup_vae_precision vae_precision;
    int32_t int8_path;     /* as it ran: 0 none (a BF16 file), 1 fused, 2 dequantized */
    float timestep;        /* the one used: the job's explicit timestep, or its creativity's at its scale */
    const char* attention; /* the kernel that ran, by its name in the record: "flash2", "mea", "int8" or "naive" */
    const char* engine_version; /* srup_engine_version of the engine that computed it, recorded as software.engine;
                                   NULL or "" = this engine's */
} srup_layer_source;
SRUP_API void srup_layer_source_init(srup_layer_source* s); /* everything 0 */
/* Puts the finished model layer of a job with the same image and settings, computed by an engine on another machine,
   into this job. Then every tile counts as done, srup_job_blend returns these pixels for SRUP_LAYER_MODEL (nothing is
   blended or corrected again) and srup_job_record names their model; srup_engine_run with that model has nothing to do,
   with another it returns SRUP_E_MISMATCH. There are no single tiles: srup_job_tile_pixels and srup_job_share_tile have
   nothing to give (SRUP_E_TILES_MISSING), and srup_job_take_tile takes none (SRUP_E_EXISTS). Both layers are whole: a
   partial blend covers everything and is the final one. srup_job_settings.own_tones changes nothing then.
   pixels: the whole result (output_width x output_height of the grid), interleaved RGB, a uint16 each. The high byte is
   floor(v * 255), the value of the 8-bit formats; the next low_bits (0, 4 or 8) bits of v * 255 are at the top of the
   low byte, the rest of which is 0 (else SRUP_E_INVALID_ARGUMENT). The 8-bit formats give the other machine's bytes
   again; SRUP_FORMAT_RGB_F32 gives the middle of each step (without low bits: the high byte / 255).
   The pixels are copied (6 bytes of host memory each; SRUP_E_HOST_OUT_OF_MEMORY). SRUP_E_EXISTS when the job has a tile
   or a layer already, SRUP_E_BUSY while a run uses it, SRUP_E_MISMATCH for a timestep that is not the job's,
   SRUP_E_UNSUPPORTED_SETTING for a job of a painted photo (it names an upscale_adapter, or its colours are held:
   srup_job_hold_colors), which only this machine's engine computes, for one with hints (srup_job_hold_hints) or with
   another job outside its mask (srup_job_keep_outside), which work on tiles, and for a job of srup_job_create_finer, whose
   tiles are matched one by one. After a failure or a cancel the job is as it was.
   Other threads may read the job meanwhile. */
SRUP_API srup_status srup_job_import_layer(srup_job* job, const srup_layer_source* source, const uint16_t* pixels,
                                           size_t stride_bytes, int32_t low_bits, srup_cancel* cancel);

/* ---- colour restoration ---------------------------------------------------------------------------------------- */
/* For faded colour prints: a small model judges the whole picture once and returns one colour transform (three
   curves, a matrix and an offset), which is then applied to every pixel of the result in float; it changes colour
   and tone, never detail. Independent of the upscaling engine: a model may be loaded with no engine, on a GPU or on
   the CPU. The prediction takes a few milliseconds; applying it is plain arithmetic, cheap enough to repeat whenever
   a setting changes. */

typedef struct srup_color_model srup_color_model;

/* Loads a colour-restoration model (safetensors with metadata srup.kind "color-restore", about 1 MiB). device: a CUDA
   device index, or -1 for the CPU. A model on a device must be destroyed before srup_device_release(device).
   SRUP_E_UNSUPPORTED_FILE for another kind of file. */
SRUP_API srup_status srup_color_model_load(const wchar_t* path, int32_t device, srup_color_model** out);
SRUP_API void srup_color_model_destroy(srup_color_model* m);

typedef struct srup_color_model_info {
    uint32_t size;
    char id[64];      /* "faded-prints-1" */
    char name[64];    /* for menus: "Faded prints" (UTF-8) */
    float kept_tint;  /* share of the original's tint the model already keeps (0.25: a quarter) */
    int32_t device;   /* as loaded; -1 = CPU */
} srup_color_model_info;
SRUP_API void srup_color_model_info_init(srup_color_model_info* info);
SRUP_API srup_status srup_color_model_get_info(const srup_color_model* m, srup_color_model_info* out);

#define SRUP_COLOR_KNOTS 40
typedef struct srup_color_transform {
    uint32_t size;
    /* Per channel R, G, B: input density D = -log10(linear) at knots k * dmax / (SRUP_COLOR_KNOTS - 1) maps to
       curve[c][k] (linear between knots); then D' = matrix * D + offset, and the output is 10^-max(D', 0). */
    float curve[3][SRUP_COLOR_KNOTS];
    float dmax;
    float matrix[9]; /* row-major */
    float offset[3];
    /* What the engine measured on the picture: */
    float change;      /* mean CIE76 colour difference the transform makes (faded prints about 10-30, clean 0-4) */
    float residual;    /* mean chroma left after each tone's own tint (about 0 for black-and-white and toned prints) */
    float auto_weight; /* 0..1: the weight Auto uses: 0 for monochrome pictures and for those surely not in need (no
                          cast, or a slight one that may be the look of the period), 1 for sure fades, and the share
                          of the correction matching the rule's certainty in between */
    /* The measures Auto weighs (added after auto_weight; a caller with an older, shorter struct gets them cut off): */
    float chroma_out;  /* mean CIELAB chroma of the transformed picture */
    float white;       /* L* of the picture's lightest 1% (99th percentile) */
    float tone_shift;  /* difference of the mean a*b* of the darkest and the lightest third */
    float auto_score;  /* log-odds that the picture needs correcting: weight 0 below -1.1 (25%), 1 above +1.1 (75%) */
} srup_color_transform;
SRUP_API void srup_color_transform_init(srup_color_transform* t); /* the identity, auto_weight 0 */

/* Judges the picture (all of it, whatever its size) and fills *out. Thread-safe for different models; one call at a
   time per model. */
SRUP_API srup_status srup_color_predict(srup_color_model* m, const srup_image* img, srup_color_transform* out);

typedef struct srup_color_apply_options {
    uint32_t size;
    float weight;     /* 0..1: share of the correction (1 = the model's; Auto passes the transform's auto_weight) */
    float keep_tint;  /* 0..1: share of the original's tint (CIELAB a*, b*) given back, lightness corrected anyway */
} srup_color_apply_options;
SRUP_API void srup_color_apply_options_init(srup_color_apply_options* o); /* weight 1, keep_tint 0 */
/* Values below 0 and above 1 in this function, srup_colorize_apply, srup_tone_apply, srup_restore_apply, srup_paint_apply,
   srup_grain_apply, srup_paint_tones, srup_contrast_apply and srup_skin_apply: a step is calculated on the pixel cut to 0..1, what was
   cut off is added to its result, and the sum is not cut. So a later step can bring back what an earlier one pushed past an end, and
   the caller cuts once, before it makes bytes of the values. What was cut off is added to each channel as it is, but: srup_contrast_apply
   and srup_skin_apply scale its color as they scale the pixel's; srup_colorize_apply adds its mean only; srup_paint_apply takes the mean
   of the three values as they are first, and this mean is what it cuts. srup_skin_apply still cuts its own result before what was cut
   off is added. Once cut, the results are, for input inside 0..1, what these functions returned before API version 13, when each of
   them cut its result; only white is 1 now where srup_color_apply with a weight below 1 or a kept tint gave 0.99999994.

   Applies the transform in place to interleaved float RGB (sRGB, 0..1; values outside: see above), `pixels` pixels
   of 3 floats. Pixel by pixel, so tiles or rows may be done separately and in any order. weight 1 with keep_tint 0
   is the transform itself; otherwise the original and the corrected pixel are mixed in CIELAB. Uses several CPU
   threads; no GPU. */
SRUP_API srup_status srup_color_apply(const srup_color_transform* t, const srup_color_apply_options* o, float* rgb,
                                      size_t pixels);

/* ---- colourisation --------------------------------------------------------------------------------------------- */
/* For black-and-white photographs: a learned colouriser looks at the whole picture once, its lightness squashed to
   input_size x input_size (512; whatever the picture's size and shape), and predicts the CIELAB a* and b* chroma at
   that size. The chroma is then resized bilinearly to the output and put with the output's own lightness, so detail
   and tone never change, and one prediction serves the source, the upscaled result and any patch of either.
   Independent of the upscaling engine. The network needs a CUDA device (about 0.45 GiB of weights and 0.4 GiB of
   scratch at 512); the prediction takes a few milliseconds there. Applying the chroma is plain arithmetic on the CPU,
   cheap enough to repeat whenever a setting changes. */

typedef struct srup_colorize_model srup_colorize_model;

#define SRUP_COLORIZE_INPUT 512      /* the input size the models are trained for, and the default */
#define SRUP_COLORIZE_MAX_INPUT 1024 /* largest input size accepted */

/* Loads a colour model (safetensors with metadata srup.kind "colorize", about 450 MiB). device: a CUDA device index
   (the CPU is not supported: SRUP_E_UNSUPPORTED_SETTING for -1). A model must be destroyed before
   srup_device_release(device). SRUP_E_UNSUPPORTED_FILE for another kind of file. */
SRUP_API srup_status srup_colorize_model_load(const wchar_t* path, int32_t device, srup_colorize_model** out);
SRUP_API void srup_colorize_model_destroy(srup_colorize_model* m);

typedef struct srup_colorize_model_info {
    uint32_t size;
    char id[64];           /* "ddcolor-artistic" */
    char name[64];         /* for menus (UTF-8) */
    char description[256]; /* one line about the model's colours and origin (UTF-8), may be empty */
    int32_t device;
    int32_t input_size;    /* SRUP_COLORIZE_INPUT */
    uint64_t weight_bytes; /* device memory the weights hold */
    int32_t local_pass;    /* 1: trained for the hinted local pass (the file's metadata local_pass = "1") */
} srup_colorize_model_info;
SRUP_API void srup_colorize_model_info_init(srup_colorize_model_info* info);
SRUP_API srup_status srup_colorize_model_get_info(const srup_colorize_model* m, srup_colorize_model_info* out);

typedef struct srup_colorize_options {
    uint32_t size;
    int32_t input_size; /* 0 = SRUP_COLORIZE_INPUT; else a multiple of 32 from 64 to SRUP_COLORIZE_MAX_INPUT */
    /* Tone matching of the network's input, 0..1: how far the squashed picture's lightness moves towards the tone
       distribution of colour photographs before the network sees it (each value's rank in the picture's own
       distribution mapped through the target's), so that dark or flat scans are judged like ordinary photographs.
       0 = the lightness as it is; SRUP_COLORIZE_TONE (half way) is the default. The chroma still goes on the
       picture's own lightness: the output's tone never changes. */
    float tone;
    /* The hinted local pass: after the whole-picture prediction, 3 x 3 overlapping tiles of half the picture's width
       and height are coloured again, each given the whole picture's colours for its area as a hint, and blended:
       objects get consistent colours, small ones their own. Ten network runs instead of one, and the chroma comes
       at the picture's own size (srup_colorize_chroma_size). Only for models trained for it (info.local_pass).
       -1 = when the model was trained for it and the picture is at least 16 pixels each way (the default),
       0 = never, 1 = always (SRUP_E_UNSUPPORTED_SETTING for a model not trained for it). */
    int32_t local;
    /* The local pass's tiles per network run. The engine picks 9, 3 or 1 at each prediction, the largest whose
       working memory (about 0.3, 0.9 and 2.6 GiB at the input size 512, plus 27 bytes per picture pixel) fits in the
       card's free dedicated memory with 384 MiB + 5% of the card to spare beyond the engine's margin; it frees that
       memory again before returning, so between predictions only the weights and the global pass's 0.3 GiB stay.
       If not even 1 fits, the global pass runs alone and its chroma is resized to the picture's size (see
       srup_colorize_get_last); it never spills into system memory. 0 = that choice (the default); 1..9 = at most
       that many (tests). */
    int32_t local_batch;
} srup_colorize_options;
#define SRUP_COLORIZE_TONE 0.5f
/* input_size 0, tone SRUP_COLORIZE_TONE, local -1, local_batch 0 */
SRUP_API void srup_colorize_options_init(srup_colorize_options* o);

/* The size of the chroma srup_colorize_predict gives for this picture and these options: the input size squared, or
   with the local pass the picture's own width and height. */
SRUP_API srup_status srup_colorize_chroma_size(const srup_colorize_model* m, const srup_image* img,
                                               const srup_colorize_options* o, int32_t* width, int32_t* height);

/* Predicts the chroma of the picture (only its lightness is used, so a colour picture is coloured anew). ab receives
   2 * w * h floats (w x h from srup_colorize_chroma_size: S x S, S the input size, or the picture's size with the
   local pass): the a* plane, then the b* plane, rows of w, CIELAB units (about -100..100); ab_count is the buffer's
   length in floats. Thread-safe for different models; one call at a time per model. */
SRUP_API srup_status srup_colorize_predict(srup_colorize_model* m, const srup_image* img,
                                           const srup_colorize_options* o, float* ab, size_t ab_count);

/* What the model's last srup_colorize_predict did (set size = sizeof before the call). */
typedef struct srup_colorize_last {
    uint32_t size;
    int32_t local;          /* 1: the local pass ran */
    int32_t local_batch;    /* its tiles per network run (9, 3 or 1); 0 without it */
    int32_t local_fallback; /* 1: the local pass was due but did not fit in free GPU memory: the global pass ran, its
                               chroma resized to the picture (the record should say "local": 0) */
    uint64_t free_before;   /* dedicated GPU memory free when it started */
    uint64_t free_low;      /* the same with the local pass's working memory held (0: not measured) */
    uint64_t working_bytes; /* the colouriser's working memory on the card, at most (weights not included) */
} srup_colorize_last;
SRUP_API srup_status srup_colorize_get_last(srup_colorize_model* m, srup_colorize_last* out);

typedef struct srup_colorize_apply_options {
    uint32_t size;
    float strength;     /* chroma scale: 1 = the model's colours, 0 = grey, above 1 more saturated (up to 2) */
    /* The buffer is the rectangle at (x, y) of a picture full_width x full_height (0 = the buffer's own size), so
       patches and tiles get the same pixels as the whole picture. */
    int32_t x, y, full_width, full_height;
    /* The lightness goes through this curve first (API version 8; from srup_adapter_make_fields of a guided colouriser).
       NULL: it stays as it is. contrast: how far it goes from its own value to the curve's, 0..1. */
    const struct srup_restore_curve* curve;
    float contrast;
} srup_colorize_apply_options;
SRUP_API void srup_colorize_apply_options_init(srup_colorize_apply_options* o); /* strength 1, the whole picture, no curve, contrast 1 */
/* Colours interleaved float RGB (sRGB, 0..1; values outside: see srup_color_apply) in place: each pixel keeps its CIELAB
   lightness (but for the curve) and takes the chroma ab (ab_width x ab_height planes, as srup_colorize_predict writes them) resized
   bilinearly to full_width x full_height (pixel centres aligned, edges clamped). Uses several CPU threads; no GPU. */
SRUP_API srup_status srup_colorize_apply(const float* ab, int32_t ab_width, int32_t ab_height,
                                         const srup_colorize_apply_options* o, float* rgb, int32_t width,
                                         int32_t height);

/* ---- colour adapters (API version 5) --------------------------------------------------------------------------- */
/* An adapter is a small addition to the upscaler itself, the 4B or the 2B (Flash; signals only), never merged into it, with the recipe it is run by. It has one
   of two forms (srup_adapter_form): low-rank weights that run beside the model's own (LoRA), or a signal, a change of the
   two tables the model reads its strength from, of two megabytes instead of three hundred. A colour adapter colours a finished picture, normally an upscale's result,
   at its own size: the model looks at the whole picture small and chooses the colours, then goes over it in tiles at
   the full size and fits them to the borders of things. Like the colouriser above it returns only CIELAB a* and b*,
   for srup_colorize_apply; the lightness stays the picture's. An upscale never uses the adapter: its result is the
   same byte for byte whether one is loaded or not.

   A guided colouriser (SRUP_ADAPTER_GUIDED, API version 8) is told by a photo's own colours, however faded or tinted, what
   its colours were: it looks at the photo itself first, in colour. The order: srup_engine_adapter_pass on the photo in
   colour and srup_adapter_make_fields, which gives the first pass's a* and b* and a tone curve; the upscale of the photo
   without its colours (every pixel the mean of its red, green and blue); srup_engine_colorize on that upscale with
   srup_adapter_run_options.first_ab; srup_colorize_apply on the same, where the curve gives the picture the contrast the
   first pass proposes, as far as is asked for. A black-and-white photo is coloured the same way.

   Or the photo is painted before its upscale (API version 9), and nothing comes after it. The order:
   srup_engine_adapter_pass with an adapter of the kind SRUP_ADAPTER_PAINT on the photo (grey = 1 for a black-and-white or
   toned one) and srup_adapter_make_fields, which gives a*, b* and a tone curve as a guided colouriser's; the photo without
   its colours (the mean of red, green and blue) with these laid on by srup_colorize_apply, without the curve; the upscale of
   that, with an adapter of the kind SRUP_ADAPTER_UPSCALE in its tiles (srup_engine_set_upscale_adapter,
   srup_job_settings.upscale_adapter), which fits the paint to the borders of things, and srup_job_hold_colors with the same
   a* and b*; srup_contrast_apply on the result. The first pass of a guided colouriser (as above) or of a colour adapter
   (srup_engine_colorize_first) can paint the photo as well. */

typedef enum srup_adapter_form {
    SRUP_ADAPTER_LORA = 0,
    SRUP_ADAPTER_SIGNAL = 1 /* API version 9 */
} srup_adapter_form;

typedef enum srup_adapter_kind {
    SRUP_ADAPTER_COLORIZE = 0, /* "colorize-two-pass": srup_engine_colorize */
    SRUP_ADAPTER_TONE = 1,     /* "tone-fields": srup_engine_adapter_pass, then srup_tone_apply */
    SRUP_ADAPTER_RESTORE = 2,  /* "restore-guided": srup_engine_adapter_pass, then srup_restore_apply */
    SRUP_ADAPTER_GUIDED = 3,   /* "colorize-guided": srup_engine_adapter_pass, then srup_engine_colorize (API version 8) */
    SRUP_ADAPTER_PAINT = 4,    /* "paint-photo": srup_engine_adapter_pass, before the upscale (API version 9) */
    SRUP_ADAPTER_UPSCALE = 5,  /* "upscale-painted": srup_engine_set_upscale_adapter (API version 9) */
    SRUP_ADAPTER_STROKES = 6   /* "paint-strokes": srup_engine_color_strokes, before the upscale (API version 13) */
} srup_adapter_kind;

typedef enum srup_pass_input {
    SRUP_PASS_INPUT_ANY = 0, /* the photo in its own colours, or without them (black-and-white and toned ones) */
    SRUP_PASS_INPUT_GREY = 1, /* always without its colours: taught with black-and-white photos only */
    SRUP_PASS_INPUT_OWN = 2   /* always as it is, a toned print with its tone: taught with such prints too (API version 12) */
} srup_pass_input;

typedef struct srup_adapter_info {
    uint32_t size;
    int32_t recipe_version;
    char id[64];           /* "vintage-film-1"; the characters A-Z a-z 0-9 . _ - */
    char name[128];        /* for menus (UTF-8) */
    char description[512]; /* one line about its colours (UTF-8), may be empty */
    char recipe[64];       /* "colorize-two-pass"; srup_adapter_kind has the others */
    char base_model[128];  /* the model it was made from, as the file says; may be empty */
    uint64_t weight_bytes; /* device memory its weights take beside the model's */
    /* The recipe's sizes in pixels, from which srup_adapter_step_count plans. tile_side, tile_overlap and min_long_side
       are 0 for the kinds with one pass. */
    int32_t first_long_side, tile_side, tile_overlap, min_long_side;
    /* What the adapter is for (srup_adapter_kind, told by its recipe) and the recipe's other numbers, for
       srup_adapter_make_fields (API version 6). SRUP_ADAPTER_TONE: changes.from, .to, .radius, lay.radius, color.from,
       color.to; SRUP_ADAPTER_RESTORE: curve.steps, guide.radius, .eps, .remainder, saturation; SRUP_ADAPTER_GUIDED and
       SRUP_ADAPTER_PAINT: curve.steps, and from version 2 of the recipe on (API version 12) [1] > 0: the photo is drawn anew
       (srup_engine_draw_photo; 2: the signal has numbers of its own for the lightness of a blurred print), [2]: tones.share,
       [3] = 1: the result is black-and-white, [4]: tones.sigma, [5]: draw.scale,
       [6]: draw.least, [7]: draw.most; SRUP_ADAPTER_UPSCALE: keep_broad.sigma, .gain, for srup_job_hold_colors;
       SRUP_ADAPTER_STROKES: strokes.shown, mark.a, .b, .cell, .below, .none; the rest 0. */
    int32_t kind;
    float numbers[8];
    int32_t form;    /* srup_adapter_form (API version 9) */
    uint32_t scales; /* SRUP_ADAPTER_UPSCALE: the scales it was made for (SRUP_SCALE_X1, ...), else 0 (API version 9) */
    int32_t variant;    /* srup_variant: the model it was made for: SRUP_VARIANT_4B, or SRUP_VARIANT_FLASH, signals only (API version 10) */
    int32_t pass_input; /* srup_pass_input: what its pass over the photo must see (API version 10) */
    /* > 0: it was taught with black-and-white photos that have lines of color on them, shown at this share of their color
       (srup_engine_paint_strokes; API version 13): SRUP_ADAPTER_STROKES, and those of SRUP_ADAPTER_PAINT whose recipe has "strokes". */
    float strokes_shown;
} srup_adapter_info;
SRUP_API void srup_adapter_info_init(srup_adapter_info* info);
/* Reads and checks the file's header; no GPU, no weights. SRUP_E_UNSUPPORTED_FILE: not an adapter, or a damaged one;
   SRUP_E_UNSUPPORTED_SETTING: an adapter whose format, model or recipe this version does not know (never run by a
   recipe that is only partly understood), or a LoRA of the earlier color methods in a build without them. */
SRUP_API srup_status srup_adapter_identify(const wchar_t* path, srup_adapter_info* out);
/* The colors that the file proposes for strokes, typical of its look, in the order to show them (API version 13). The first
   `capacity` go to `colors`, which may be NULL when that is 0; *count is how many there are, at most SRUP_PALETTE_COLORS.
   0: the file has none, or none that this version can read, which is no error. Its status is that of srup_adapter_identify. */
#define SRUP_PALETTE_COLORS 11
typedef struct srup_palette_color {
    int32_t l, a, b; /* CIELAB (D65), whole: a* and b* are the color of a stroke, L* only how light the list shows it */
    char name[100];  /* 1 to 24 characters (UTF-8) */
} srup_palette_color;
SRUP_API srup_status srup_adapter_palette(const wchar_t* path, srup_palette_color* colors, int32_t capacity, int32_t* count);
/* How many steps srup_engine_colorize takes for a picture of this size: the first pass (a guided colouriser's too, though
   it is made before) and every tile; 1 for the kinds with one pass, and for SRUP_ADAPTER_STROKES, whose
   srup_engine_color_strokes takes up to three. A step costs about what a tile of an upscale does. */
SRUP_API srup_status srup_adapter_step_count(const srup_adapter_info* info, int32_t width, int32_t height,
                                             srup_tiling tiling, int32_t* count);
/* srup_estimate_memory for a configuration that also holds this adapter and runs it. */
SRUP_API srup_status srup_estimate_adapter_memory(const srup_adapter_info* info, const srup_file_info* transformer,
                                                  const srup_file_info* vae, srup_int8_path int8,
                                                  srup_attention attention, const srup_grid* grid /* may be NULL */,
                                                  srup_memory_estimate* out);

/* The size of the first pass's colours, or of the only pass of the other kinds, for a picture of this size: its shape,
   the long side first_long_side. */
SRUP_API srup_status srup_adapter_first_size(const srup_adapter_info* info, int32_t width, int32_t height,
                                             int32_t* first_width, int32_t* first_height);

/* Puts the adapter at `path` beside the engine's transformer, in place of the one there (well under a second); path
   NULL only takes away what is there. With several devices it goes on the first only. It stays until it is taken away
   or the engine is destroyed; srup_engine_get_memory counts it with the weights.
   An adapter of another kind that was there before waits on the device: naming it again costs nothing, so a batch can
   use two for every picture. At most one waits, and a run or another adapter that needs its memory takes it away.
   vae_path: the official VAE, needed when the engine was loaded with TAEF1, with which the adapters were not made; it
   is then held beside TAEF1 for the colour runs, while upscales go on using TAEF1. Ignored (may be NULL) otherwise.
   After any failure the engine has no adapter and works as before. SRUP_E_MISMATCH: it is made for another
   model than the engine's, or that lacks the recipe's timesteps; the file errors of srup_adapter_identify;
   SRUP_E_DEVICE_OUT_OF_MEMORY with its figures when it does not fit in dedicated memory. */
SRUP_API srup_status srup_engine_set_adapter(srup_engine* e, const wchar_t* path, const wchar_t* vae_path,
                                             srup_cancel* cancel);

/* Colours of a part of the picture as they are so far (srup_adapter_run_options.on_colors). */
typedef struct srup_adapter_colors {
    uint32_t size;
    /* The size the picture is coloured at, the same in every call: its own, or larger for one smaller than the
       recipe's min_long_side. */
    int32_t full_width, full_height;
    srup_rect rect;
    const float *a, *b; /* CIELAB a* and b*, rows of rect.width; valid during the call */
} srup_adapter_colors;

/* The same for the adapter of the upscale's tiles (SRUP_ADAPTER_UPSCALE; API version 9), which has a place of its own and
   goes on every device of the engine. Only the jobs that name it (srup_job_settings.upscale_adapter) run with it; all others
   have the result they have without it, byte for byte. It may be a signal or a LoRA; a LoRA takes memory of its own beside
   the tiles' (srup_estimate_adapter_memory) and makes each tile a little slower. path NULL: takes it away. SRUP_E_MISMATCH:
   an adapter for whole photos, or one made for another model. After a failure the engine has none. No VAE is needed for
   it. */
SRUP_API srup_status srup_engine_set_upscale_adapter(srup_engine* e, const wchar_t* path, srup_cancel* cancel);

/* What a colour run has made so far. A run that is given one leaves there the first pass and every tile it finished, so
   that after a cancel the next run with it, for the same picture, does only the rest; the result is the same. It is empty
   when it is created and after a run that succeeded, and takes about 12 bytes for every pixel in between. With another size,
   tiling or adapter the run starts anew; that the picture and the first colours are the same is the caller's to see to.
   For one run at a time, and not to be destroyed during it. */
typedef struct srup_adapter_progress srup_adapter_progress;
SRUP_API srup_status srup_adapter_progress_create(srup_adapter_progress** out);
SRUP_API void srup_adapter_progress_destroy(srup_adapter_progress* p); /* NULL is allowed */

typedef struct srup_adapter_run_options {
    uint32_t size;
    /* SRUP_TILING_FITTED (the default): the fewest tiles from 896 to 1152 pixels, as an upscale's.
       SRUP_TILING_GRID1024: the tiles of the recipe, as the adapter was tested. */
    srup_tiling tiling;
    /* After each step, on the calling thread; `total` as srup_adapter_step_count. When the run goes on from `progress`, the
       first call says how many are there already. May be NULL. */
    void (*on_step)(void* user, int32_t done, int32_t total);
    void* user;
    /* The tiles nearest this point of the picture are done first; -1 (the default): from the top left. The result is
       the same. */
    int32_t focus_x, focus_y;
    /* For a preview, on the calling thread before on_step: the first pass's colours over the whole picture, a band of
       rows at a time, then each tile's with what it changes around it, laid softly into them. After the last tile the
       whole is the result but for rounding. When the run goes on from `progress`, the whole picture comes first with the
       tiles there are. May be NULL; it takes a little time on the CPU for every tile. */
    void (*on_colors)(void* user, const srup_adapter_colors* c);
    srup_adapter_progress* progress; /* where a cancelled run is gone on with (API version 7); may be NULL */
    /* A guided colouriser's only, and needed there (API version 8): the a* plane, then the b* plane of its first pass, as
       srup_adapter_make_fields gives them. The run's first step is then done before it starts. */
    const float* first_ab;
    int32_t first_width, first_height;
} srup_adapter_run_options;
SRUP_API void srup_adapter_run_options_init(srup_adapter_run_options* o);
/* Colours a picture with the engine's adapter. rgb: interleaved float RGB, 0..1, rows of width * 3; its colours are not
   looked at (each pixel's mean is taken), so a tinted or colour picture is coloured anew. ab receives the a* plane, then
   the b* plane, width x height each, for srup_colorize_apply at the picture's own size (never enlarge them: they
   follow the borders of this picture); ab_count is its length in floats, at least 2 * width * height.
   SRUP_E_NOT_FOUND without an adapter, SRUP_E_MISMATCH with one of another kind. Cancel, Eject, the memory check and
   lost devices as srup_engine_run; SRUP_CANCELLED leaves the adapter in place and the engine ready. The host memory is
   about 35 bytes per pixel. */
SRUP_API srup_status srup_engine_colorize(srup_engine* e, const float* rgb, int32_t width, int32_t height,
                                          const srup_adapter_run_options* o, float* ab, size_t ab_count,
                                          srup_cancel* cancel);
/* Only the first pass: the whole picture seen small, in well under a second. ab receives 2 * w * h floats (w x h from
   srup_adapter_first_size). Stretched over the picture by srup_colorize_apply they show at once about what its colours
   will be, but run over the borders of things: for a preview only, for instance of a picture still to be upscaled.
   (A colour run makes its own from the finished upscale, whose colours come out stronger.) */
SRUP_API srup_status srup_engine_colorize_first(srup_engine* e, const float* rgb, int32_t width, int32_t height,
                                                float* ab, size_t ab_count, srup_cancel* cancel);

/* ---- tone and restoration adapters (API version 6) --------------------------------------------------------------- */
/* Adapters like the ones above that look at a photo once, small and as a whole: a tone adapter paints back what
   burnt-out skies and blocked shadows lost, a restoration adapter gives a faded photo its colours back. What they painted
   is never used as a picture. It is turned into smooth fields that say what changed, and these are laid on the photo or on
   its upscale, pixel by pixel at its own size, so that no detail is lost and nothing runs over a border.

   The order: srup_engine_adapter_pass on the photo that is upscaled (not on the upscale: one step whatever its size),
   srup_adapter_make_fields, then srup_restore_apply on whatever is to be shown or saved, as often as a control moves; or
   srup_tone_apply, best on the photo before its upscale: the upscaler then draws the detail that was too dark or too bright
   to see, while tones laid on a finished upscale stay flat there. Only the pass needs a GPU. */

/* What the pass shows the model: the picture at srup_adapter_first_size, in its own colours, or greyed (grey = 1: a tone
   adapter or one that paints, with a black-and-white or toned photo; refused for the others). No GPU; srup_engine_adapter_pass does this
   itself and returns it. seen: interleaved RGB 0..1; count: its length in floats, at least 3 * w * h. */
SRUP_API srup_status srup_adapter_pass_input(const srup_adapter_info* info, const float* rgb, int32_t width,
                                             int32_t height, int32_t grey, float* seen, size_t count);
/* The one step of the engine's tone or restoration adapter or of one that paints, or the first of its guided colouriser. rgb: interleaved float RGB, 0..1, rows of width * 3.
   seen: what the model was shown; made: what it painted; both interleaved RGB 0..1 of srup_adapter_first_size, `count`
   floats each (at least 3 * w * h). SRUP_E_NOT_FOUND without an adapter, SRUP_E_MISMATCH with one of
   SRUP_ADAPTER_COLORIZE; the rest as srup_engine_colorize. */
SRUP_API srup_status srup_engine_adapter_pass(srup_engine* e, const float* rgb, int32_t width, int32_t height,
                                              int32_t grey, float* seen, float* made, size_t count, srup_cancel* cancel);

/* Colors a user asks for by hand (API version 13): the engine's adapter of the kind SRUP_ADAPTER_STROKES sees the photo without its colors
   and with the strokes on it, and gives each thing the color of the stroke on it. What the strokes have changed comes back as a layer
   at the size of the pass, to be laid on the photo's colors, whoever made these, before the upscale (srup_touch_colors_apply does it). */
typedef struct srup_stroke_wish {
    uint32_t size;
    float a, b;         /* the color, CIELAB; 0, 0: without color */
    float strength;     /* of the result, 0..1 */
    int32_t filled;     /* 0: strokes on a thing, and the model finds what else belongs to it; 1: `shape` is all of the thing */
    const float* shape; /* w x h of srup_adapter_first_size, 0..1: where the color was laid */
    const float* kept;  /* w x h, 0..1: how much of the result stays at each place (an eraser's work); NULL: all of it */
    /* w x h, 0..1: all that was painted, when `shape` is a thinner line along it. The models know lines some 10 to 30 pixels wide; a wider one
       runs over the edges of things. This covers earlier strokes, and is colored where the model does not follow. NULL: the shape. */
    const float* painted;
} srup_stroke_wish;
SRUP_API void srup_stroke_wish_init(srup_stroke_wish* w); /* no color, strength 1, a stroke */
/* rgb: the photo, interleaved float RGB, 0..1; its colors are left out. wishes: in the order they were laid, a later one over an earlier;
   the `size` of the first is that of all. Each may be of several strokes, when they have one color and lie on one thing.
   plain: 2 * w * h floats, with *plain_known the answer for this photo without strokes: at first 0, then with the same photo and the same
   adapter as this call left it, and one step of the model is saved. Both NULL: it is not kept.
   layer: 3 planes of w x h: a* times the weight, b* times the weight, and the weight 0..1; count: its length in floats.
   One step of the model, or two or three when there are strokes; none, and an empty layer, when nothing is left of the wishes. The errors are
   those of srup_engine_adapter_pass. */
SRUP_API srup_status srup_engine_color_strokes(srup_engine* e, const float* rgb, int32_t width, int32_t height, const srup_stroke_wish* wishes,
                                               int32_t wish_count, float* plain, int32_t* plain_known, float* layer, size_t count,
                                               srup_cancel* cancel);

/* A black-and-white photo colored ONCE, with the colors on it that a user has painted (API version 13): the engine's adapter, SRUP_ADAPTER_STROKES or
   SRUP_ADAPTER_PAINT but for one that makes black-and-white photos, sees the photo without its colors and those on it, and what it makes of that is the
   coloring of the whole photo. As srup_engine_adapter_pass in all else; the fields are then made with the info of an adapter that paints.
   strokes: the a* plane, then the b* plane, of srup_adapter_first_size: what the paint shows there, 0 where there is none, -128..128. The model is
   shown the share of it that it was taught with (strokes_shown; an adapter that never saw a line: all). */
SRUP_API srup_status srup_engine_paint_strokes(srup_engine* e, const float* rgb, int32_t width, int32_t height, const float* strokes,
                                               float* seen, float* made, size_t count, srup_cancel* cancel);

/* How a restoration changes the lightness: L* x[i] becomes y[i], straight between the points. */
typedef struct srup_restore_curve {
    uint32_t size;
    int32_t points;
    float x[131], y[131];
} srup_restore_curve;
SRUP_API void srup_restore_curve_init(srup_restore_curve* c); /* no change */
/* The size of the fields of a pass of w x h: planes of field_w x field_h, one after the other. Those of a guided colouriser,
   and of an adapter that paints, are the a* and the b* of what it painted, w x h. */
SRUP_API srup_status srup_adapter_fields_size(const srup_adapter_info* info, int32_t w, int32_t h, int32_t* field_w,
                                              int32_t* field_h, int32_t* planes);
/* The fields from the two pictures of the pass. No GPU, no engine; some hundredths of a second on several CPU threads.
   count: the length of `fields` in floats, at least field_w * field_h * planes. curve: SRUP_ADAPTER_RESTORE,
   SRUP_ADAPTER_GUIDED and SRUP_ADAPTER_PAINT only, else NULL. */
SRUP_API srup_status srup_adapter_make_fields(const srup_adapter_info* info, const float* seen, const float* made,
                                              int32_t w, int32_t h, float* fields, size_t count,
                                              srup_restore_curve* curve);

/* The tint of a black-and-white or toned photo at each lightness: L* x[i] has a[i], b[i], straight between the points,
   constant beyond them. */
typedef struct srup_tone_tint {
    uint32_t size;
    int32_t points;
    float x[33], a[33], b[33];
} srup_tone_tint;
SRUP_API void srup_tone_tint_init(srup_tone_tint* t); /* neutral */
/* Measures it on the photo that is given to the pass, in its own colours (it is reduced as the pass does). No GPU. */
SRUP_API srup_status srup_tone_measure_tint(const srup_adapter_info* info, const float* rgb, int32_t width,
                                            int32_t height, srup_tone_tint* tint);

typedef struct srup_tone_apply_options {
    uint32_t size;
    float highlights, shadows; /* 0..2: 1 as the adapter wants it, 0 leaves burnt-out or blocked parts as they are */
    /* For black-and-white and toned photos: what was healed gets this tint. NULL: a colour photo, which gets the
       adapter's colours where much was healed. */
    const srup_tone_tint* tint;
    /* The buffer is the rectangle at (x, y) of a picture full_width x full_height (0 = the buffer's own size), so
       patches and tiles get the same pixels as the whole picture. */
    int32_t x, y, full_width, full_height;
    float color_from, color_to; /* the recipe's: srup_adapter_info.numbers[4] and [5] */
} srup_tone_apply_options;
SRUP_API void srup_tone_apply_options_init(srup_tone_apply_options* o); /* 1 and 1, no tint, the whole picture, 4 to 12 */
/* Lays the fields of a tone adapter on interleaved float RGB (sRGB, 0..1; values outside: see srup_color_apply) in place. With
   highlights and shadows 0, and wherever the adapter changed nothing, the values stay as they are. No GPU. */
SRUP_API srup_status srup_tone_apply(const float* fields, int32_t field_w, int32_t field_h,
                                     const srup_tone_apply_options* o, float* rgb, int32_t width, int32_t height);

typedef struct srup_restore_apply_options {
    uint32_t size;
    float weight, keep_tint;               /* as srup_color_apply_options */
    int32_t x, y, full_width, full_height; /* as srup_tone_apply_options */
} srup_restore_apply_options;
SRUP_API void srup_restore_apply_options_init(srup_restore_apply_options* o); /* weight 1, keep_tint 0, the whole picture */
/* The same for a restoration adapter. With weight 0 the values stay as they are. No GPU. */
SRUP_API srup_status srup_restore_apply(const float* fields, int32_t field_w, int32_t field_h,
                                        const srup_restore_curve* curve, const srup_restore_apply_options* o, float* rgb,
                                        int32_t width, int32_t height);

/* What an adapter that paints (SRUP_ADAPTER_PAINT) made of a photo, laid on that photo before its upscale: `rgb`, interleaved
   float RGB (sRGB, 0..1; values outside: see srup_color_apply), loses its colours (the mean of red, green and blue) and gets those of `fields`
   (srup_adapter_make_fields), or none where the result is black-and-white. For an adapter that draws photos anew
   (numbers[1]) its lightness goes the share numbers[2] of the way to the pass's as well: this is what, cut to 0..1,
   srup_engine_draw_photo is given. curve: from srup_adapter_make_fields; may be NULL for the others. In place, no GPU.
   (API version 12) */
SRUP_API srup_status srup_paint_apply(const srup_adapter_info* info, const float* fields, int32_t field_w, int32_t field_h,
                                      const srup_restore_curve* curve, float* rgb, int32_t width, int32_t height);

typedef void (*srup_step_fn)(void* user, int32_t done, int32_t total);
/* Draws a photo anew with an adapter whose numbers[1] says so, enlarged and in tiles, and gives it back in its own size.
   A blurred print is first reduced to what it can show, where its grain is taken out, and then drawn once, at four times that
   size: as freely as the model can, whatever creativity is, and *gentle is 1 then, for the settings of its upscale (NULL: not
   wanted); or, made black-and-white, with half of the adapter's strength. With numbers[1] = 2 it is drawn once more, from a grey
   copy, and where the two disagree, at letters and badges, the lightness is that one's. Of the others, one that gets colours (not numbers[3])
   is drawn twice: numbers[5] times its size, the long side from numbers[6] to numbers[7], and then at about its own; one made
   black-and-white is drawn once, never smaller than it is. The broad tones stay, and the drawing makes the colours no stronger than they were painted.
   rgb: interleaved float RGB, from srup_paint_apply and cut to 0..1; replaced only on SRUP_OK. creativity: 0..8, how freely. The engine
   must hold the adapter as its upscale adapter (srup_engine_set_upscale_adapter). on_step may be NULL: on the calling
   thread, after each tile. The statuses are those of srup_engine_run. (API version 12) */
SRUP_API srup_status srup_engine_draw_photo(srup_engine* e, const srup_adapter_info* info, float* rgb, int32_t width, int32_t height,
                                            int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user, srup_cancel* cancel);
/* The same for a photo whose tones were changed by hand (srup_touch_tones_apply). How blurred a print is decides how it is drawn, and strong
   sliders can make it look sharper or softer than it is: that is measured on `plain`, the same picture without them (as large, with
   srup_paint_apply on it and cut to 0..1 too). (API version 13) */
SRUP_API srup_status srup_engine_draw_toned_photo(srup_engine* e, const srup_adapter_info* info, const float* plain, float* rgb, int32_t width,
                                                  int32_t height, int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user, srup_cancel* cancel);
/* The same, and again after a part of the photo changed (API version 13). *kept NULL: draws all of it and puts its tiles there, about 8 bytes for each
   pixel drawn, for the next call; `mask` is not looked at. Else the photo is the one of that call but for where the mask (0..1, row by row, of
   the whole photo at a size of its own) is more than 0: only the tiles that it touches are drawn, the others are those of *kept, which stays as
   it is, and `plain` is not needed (NULL). Outside the mask the result may differ a little from the first one: the caller keeps that one there. Tiles
   of another model, or of a photo drawn at other sizes, are not used: then all is drawn, and *kept is a new one; the one before is still the
   caller's to destroy. */
typedef struct srup_drawing srup_drawing;
SRUP_API srup_status srup_engine_draw_touched_photo(srup_engine* e, const srup_adapter_info* info, const float* plain, float* rgb, int32_t width,
                                                    int32_t height, int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user,
                                                    srup_cancel* cancel, srup_drawing** kept, const float* mask, int32_t mask_width, int32_t mask_height);
SRUP_API void srup_drawing_destroy(srup_drawing* d);

/* The film grain that the drawing took away: photo and drawn, interleaved float RGB (sRGB, 0..1), are what
   srup_engine_draw_photo was given and what it gave. Of a photo that was made smaller for the drawing, `photo` is better the
   larger one (with srup_paint_apply on it as well): there the grain is as fine as it was. Both show the whole of the same
   picture. grain: width x height, L* in eighths. Dust is left out, and so is what lies on the borders of things. No GPU.
   (API version 12) */
SRUP_API srup_status srup_make_grain(const float* photo, int32_t width, int32_t height, const float* drawn, int32_t drawn_width,
                                     int32_t drawn_height, int8_t* grain);
typedef struct srup_grain_options {
    uint32_t size;
    float amount;  /* 0..2: 1 as strong as it was in the photo */
    int32_t x, y, full_width, full_height; /* as srup_tone_apply_options */
} srup_grain_options;
SRUP_API void srup_grain_options_init(srup_grain_options* o); /* 0, the whole picture */
/* Lays it on any picture of the photo, enlarged with it: the lightness of interleaved float RGB (sRGB, 0..1; values outside: see
   srup_color_apply), in place. It goes on the finished picture, after everything else. No GPU. (API version 12) */
SRUP_API srup_status srup_grain_apply(const int8_t* grain, int32_t grain_w, int32_t grain_h, const srup_grain_options* o, float* rgb,
                                      int32_t width, int32_t height);

typedef struct srup_paint_tones_options {
    uint32_t size;
    float contrast;  /* 0..1: how far the lightness goes towards the pass's */
    int32_t painted; /* 1: the picture comes from srup_paint_apply (drawn, upscaled, ...), so it has numbers[2] of that already;
                        0: it has the photo's own lightness */
    int32_t x, y, full_width, full_height; /* as srup_tone_apply_options */
} srup_paint_tones_options;
SRUP_API void srup_paint_tones_options_init(srup_paint_tones_options* o); /* 0, 0, the whole picture */
/* The contrast of a photo that was drawn anew, on any picture of it, its upscale too: interleaved float RGB (sRGB, 0..1; values
   outside: see srup_color_apply), in place. With contrast = numbers[2] and painted = 1 the values stay as they are. No GPU. (API version 12) */
SRUP_API srup_status srup_paint_tones(const srup_adapter_info* info, const float* fields, int32_t field_w, int32_t field_h,
                                      const srup_restore_curve* curve, const srup_paint_tones_options* o, float* rgb,
                                      int32_t width, int32_t height);

/* The contrast that the pass of an adapter that paints proposes, on a picture that has its colours already: the lightness of
   interleaved float RGB (sRGB, 0..1; values outside: see srup_color_apply) goes the share `contrast` (0..1) of the way to the curve, its
   CIELAB a* and b* are multiplied by `strength` (0..2). Each pixel for itself, in place. curve: NULL without one. With 0
   and 1 the values stay as they are. No GPU. (API version 9) */
SRUP_API srup_status srup_contrast_apply(const srup_restore_curve* curve, float contrast, float strength, float* rgb,
                                         int32_t width, int32_t height);
/* The same with a share for each pixel, width x height values from -1 to 2: how much of its color is not the adapter's and keeps its
   strength. a* and b* are multiplied by strength + (1 - strength) * kept. NULL, or 0 everywhere: as above. (API version 13) */
SRUP_API srup_status srup_contrast_apply_kept(const srup_restore_curve* curve, float contrast, float strength, const float* kept,
                                              float* rgb, int32_t width, int32_t height);

/* The CIELAB (D65) L*, a* and b* of `count` pixels, interleaved, from float RGB (sRGB; values below 0 and above 1 as they are), as
   the functions here calculate with them. `lab` may be `rgb`. Up to 65536 pixels on the calling thread. (API version 13) */
SRUP_API srup_status srup_lab_from_rgb(const float* rgb, float* lab, size_t count);

/* ---- touch-up ------------------------------------------------------------------------------------------------------ */
/* What a user corrects on a photo before its upscale (API version 13): the tones and colors of the whole photo, light and
   color laid on by hand. The order: srup_touch_tones_apply; the pass of an adapter that colors the photo, if there is one;
   srup_touch_colors_apply. On interleaved float RGB, sRGB values, in place. Unlike the functions above, which calculate on the pixel cut
   to 0..1 and add what was cut off (srup_color_apply), these calculate with values below 0 and above 1 as they are, and give them back
   as they come out, so that a later step can bring them back. A pixel that nothing changes keeps its bits. No GPU, any number of threads at once.

   What the tones need to know of the whole photo: its darkest and lightest parts and how light it is around each place. Made once
   from the photo as it is before the tones, for all positions of the sliders. width and height at least 1. */
typedef struct srup_touch_measure srup_touch_measure;
SRUP_API srup_status srup_touch_measure_create(const float* rgb, int32_t width, int32_t height, srup_touch_measure** out);
SRUP_API srup_status srup_touch_measure_destroy(srup_touch_measure* m); /* NULL is fine; not while another call uses it */

/* The colors follow the light, except in nearly black pixels, where it grows more than 8 times: those would show their noise. The
   order: auto levels, brightness, contrast, then highlights and shadows together. */
typedef struct srup_touch_tones {
    uint32_t size;
    int32_t auto_levels;  /* 1: brings back the contrast of a faded photo. The darkest 0.5 % go 60 % of the way to L* 5, the lightest
                             70 % of the way to 98, but neither half around the middle tone is stretched more than 3 times; ends
                             that lie beyond that stay, and black and white always do. The middle tone does not get darker, unless
                             it lies in the darkest quarter between the two ends. A picture of one tone (these less than 1 apart) stays */
    float brightness;     /* all -100..100; black and white stay */
    float contrast;       /* around L* 50, an S-curve: -100..0 takes back what 0..100 does */
    float highlights;     /* lighter or darker where the surroundings are light, up to 1.3 stops */
    float shadows;        /* where they are dark, up to 1.5 stops */
    int32_t x, y;                    /* the buffer's place in the whole picture */
    int32_t full_width, full_height; /* of the whole picture; 0: the buffer is the whole. Another size than the photo measured is fine */
} srup_touch_tones;
SRUP_API void srup_touch_tones_init(srup_touch_tones* t); /* all 0: no change, the whole picture */
SRUP_API srup_status srup_touch_tones_apply(const srup_touch_measure* m, const srup_touch_tones* t, float* rgb, int32_t width,
                                            int32_t height);

/* In this order: saturation, vibrance, warmth and tint, light, color. In two calls, the first with these four alone, the result is the same
   but for the rounding of floats. Up to 65536 pixels are done on the calling thread: many small blocks are best called from several. */
typedef struct srup_touch_colors {
    uint32_t size;
    float warmth, tint;   /* -100..100: up to 20 units of CIELAB b* (with a little a*) and a*, less toward black and white */
    const float* color;   /* width * height * 3: a* and b*, each times the weight, and the weight 0..1; or NULL */
    const float* light;   /* width * height: stops of light, the lightness alone; or NULL */
    int32_t stride;       /* pixels from one row of rgb to the next; 0: width */
    int32_t layer_stride; /* the same for color and light; 0: width */
    float saturation;     /* -100..100: a* and b* times 0 to 2; at -100 every pixel is gray */
    float vibrance;       /* -100..100: above 0 pale colors get stronger, strong ones hardly and skin half as much; below 0 strong ones get
                             paler. What these two make stronger stays inside what sRGB can show, with its hue and lightness; nearly black
                             gets less of it, gray stays gray to the last bit */
} srup_touch_colors;
SRUP_API void srup_touch_colors_init(srup_touch_colors* c);
SRUP_API srup_status srup_touch_colors_apply(const srup_touch_colors* c, float* rgb, int32_t width, int32_t height);

/* The same sliders in a viewer, fast enough for every frame while one of them moves: a picture of the photo, or a part of one, that was
   made with one position of them, or without any, as it is with another. From a picture without any the result is that of the two
   functions above, but for less than one step of 8 bits. From one position to another it is as near as the pixels allow.

   One position: the tones and, of `colors`, saturation, vibrance, warmth and tint, which has no color and no light then. x, y, full_width and
   full_height do not count. NULL: none of that. It takes some milliseconds where highlights or shadows are not 0, and some 50 once in a process
   for saturation or vibrance. rough: 1: for a frame that the next one replaces: how light it is around a place may then be less exact, in 1 to 2
   milliseconds; 2: how light it is around a place is found when the first srup_touch_move asks for it: for srup_touch_move_numbers; 3: both;
   6: as 2, but what srup_touch_move finds is as with 1, so that it never waits for long; else 0. The measure is not needed afterwards. Any number of calls may use a position at once. */
typedef struct srup_touch_position srup_touch_position;
SRUP_API srup_status srup_touch_position_create(const srup_touch_measure* m, const srup_touch_tones* tones, const srup_touch_colors* colors, int32_t rough,
                                                srup_touch_position** out);
SRUP_API srup_status srup_touch_position_destroy(srup_touch_position* p); /* NULL is fine; not while another call uses it */

typedef struct srup_touch_move_options {
    uint32_t size;
    int32_t laid;       /* 0: the colors follow the light, as srup_touch_tones_apply has it. 1: they were laid on after the tones, on whatever
                           light there was (srup_paint_apply): a* and b* stay as the light changes */
    double x, y, w, h;  /* the buffer's place on the photo measured, which goes from 0 to 1 in both directions. It may reach beyond */
    const float* plain; /* the picture without any of the sliders at the same pixels, linear too, width * height * 3; or NULL. It says what the
                           pixels cannot: what the position before has pushed past black or white, and how light it was around them. It need
                           not be as sharp */
    int32_t stride;     /* pixels from one row of `linear` to the next; 0: width */
} srup_touch_move_options;
SRUP_API void srup_touch_move_options_init(srup_touch_move_options* o); /* the whole photo, colors that follow the light, no plain picture */
/* was, now: NULL: none. `linear`: interleaved float RGB in linear light (sRGB values with their curve taken off), 1 = white, in place; nothing
   is cut to 0..1. All of it on the calling thread. */
SRUP_API srup_status srup_touch_move(const srup_touch_position* was, const srup_touch_position* now, const srup_touch_move_options* o,
                                     float* linear, int32_t width, int32_t height);

/* For a viewer that moves the sliders on the graphics card, with a shader of its own: the numbers that srup_touch_move goes by. The arithmetic is
   that of src/engine/touch_lanes.inl; the app's shader is src/app/shaders/Move.hlsli. */
typedef struct srup_touch_plane {
    const float* light;     /* how light the photo measured is, L* before any slider: means over squares of it, width * height, no gaps. NULL: highlights
                               and shadows are 0, and nobody asks how light it is around a place */
    int32_t width, height;
    int32_t radius;         /* so many of them to each side go into a mean: over 2 * radius + 1, fewer at the edges */
    int32_t reserved;
    double across, down;    /* so many of them the photo is wide and high: the last ones may be parts of one */
} srup_touch_plane;
typedef struct srup_touch_numbers {
    uint32_t size;
    float was[24], now[24]; /* of a position: 0 the curve's power, 1 contrast, 2 with levels, 3 the curve changes something; 4 the levels' low, 5 middle and
                               6 high L*, 7 the slope at the low one; 8 to 10 where these go, 11 the slope at the middle and 12 at the high one; 13 the
                               stops of highlights, 14 of shadows, 15 one of the two is not 0; 16 what is added to a* and 17 to b*; 20 the gain of all
                               colors, 21 more for pale ones, 22 less for strong ones; the others 0 */
    float steps[8];         /* 1 or 0: 0 laid, 1 the tones are others, 2 a* and b* are taken away, 3 added, 4 colors made weaker, 5 stronger, 6 these two are not
                               the same: else they are left out, but where a picture without sliders is given; 7: 0 */
    int32_t back_count;
    const float* back;      /* the way back along the curve of `was`, back_count times 4: the light there was, how much more at the next, how much farther
                               apart two pixels were, how much more at the next; at place i for the light that is now (i / 1024)^2. NULL: there is no curve */
    const float* gamut;     /* the strongest color there is, gamut_height rows from L* 0 to 100, gamut_width hues once around; NULL: not needed */
    int32_t gamut_width, gamut_height;
    srup_touch_plane was_plane, now_plane;
} srup_touch_numbers;
/* was, now, laid: as in srup_touch_move. The pointers are good for as long as both positions are there; gamut always. */
SRUP_API srup_status srup_touch_move_numbers(const srup_touch_position* was, const srup_touch_position* now, int32_t laid, srup_touch_numbers* out);

/* ---- skin tones -------------------------------------------------------------------------------------------------- */
/* Skin that is too strong in colour, made calmer in a finished picture (API version 11). A small network finds the skin once
   per picture (srup_skin_find; a CUDA device, a few hundredths of a second, about 14 MB of weights, and 0.25 GB of working memory
   only during the call); its colour is measured (srup_skin_measure) and corrected (srup_skin_apply) on the CPU, whenever the
   picture's colours or the level change. CIELAB a* and b* of skin are scaled down, lightness never changes, and pixels away from
   skin stay as they are. */

typedef struct srup_skin_model srup_skin_model;

/* Loads the finder (safetensors with metadata srup.kind "skin-finder", 7 MB). device: a CUDA device index (the CPU is not
   supported: SRUP_E_UNSUPPORTED_SETTING for -1). It must be destroyed before srup_device_release(device).
   SRUP_E_UNSUPPORTED_FILE for another kind of file. */
SRUP_API srup_status srup_skin_model_load(const wchar_t* path, int32_t device, srup_skin_model** out);
SRUP_API void srup_skin_model_destroy(srup_skin_model* m);

/* Where a picture has skin: a map of at most 1024 pixels on its long side. */
typedef struct srup_skin_map srup_skin_map;
typedef struct srup_skin_map_info {
    uint32_t size;
    int32_t width, height;
    float surest_face; /* 0..1: how sure the finder is of the likeliest face */
    float agreement;   /* 0..1: of its two looks at the picture, through larger and smaller windows, on the skin */
    int32_t windows, batch; /* of the call that made it, and how many at a time */
    uint64_t working_bytes; /* its memory on the device, beside the weights */
    float milliseconds;
} srup_skin_map_info;
SRUP_API void srup_skin_map_info_init(srup_skin_map_info* info);

/* rgb: interleaved float RGB (sRGB, 0..1; values outside are clamped), the whole finished picture at any size (a copy of 1024
   pixels on the long side is enough). One call at a time per model. The map belongs to the caller (srup_skin_map_destroy) and
   is good for the picture at every size, and after a change of its colours. */
SRUP_API srup_status srup_skin_find(srup_skin_model* m, const float* rgb, int32_t width, int32_t height, srup_skin_map** out);
SRUP_API void srup_skin_map_destroy(srup_skin_map* map);
SRUP_API srup_status srup_skin_map_get_info(const srup_skin_map* map, srup_skin_map_info* out);
/* How sure the finder is of skin, width x height bytes (0..255). */
SRUP_API srup_status srup_skin_map_get_pixels(const srup_skin_map* map, uint8_t* pixels, size_t count);

typedef enum srup_skin_level {
    SRUP_SKIN_OFF = 0,
    SRUP_SKIN_AUTO = 1, /* only what is above the natural strength of skin, and only where a face is seen clearly */
    SRUP_SKIN_LOW = 2,  /* these take a share of the strength above that of calm skin, on any skin found */
    SRUP_SKIN_MEDIUM = 3,
    SRUP_SKIN_HIGH = 4
} srup_skin_level;

typedef enum srup_skin_state {
    SRUP_SKIN_NONE = 0,       /* no skin found (or too little) */
    SRUP_SKIN_NO_FACE = 1,    /* Auto: skin, but no clear face; nothing is corrected */
    SRUP_SKIN_NOT_NEEDED = 2, /* its colour is not too strong */
    SRUP_SKIN_CORRECTED = 3
} srup_skin_state;

typedef struct srup_skin_correction {
    uint32_t size;
    int32_t level;  /* srup_skin_level */
    int32_t state;  /* srup_skin_state: srup_skin_apply changes the picture only with SRUP_SKIN_CORRECTED */
    int32_t pixels; /* of skin, measured in the copy of 1024 pixels */
    float lightness, hue, chroma; /* their medians: L*, degrees, C* */
    float factor;   /* Auto: what the chroma of skin is multiplied with */
} srup_skin_correction;
SRUP_API void srup_skin_correction_init(srup_skin_correction* c); /* off */

/* Measures the skin of the picture as it is before the correction, and says what is to be done. rgb: the whole picture as for
   srup_skin_find, at any size. No GPU. */
SRUP_API srup_status srup_skin_measure(const srup_skin_map* map, const float* rgb, int32_t width, int32_t height, int32_t level,
                                       srup_skin_correction* out);
/* Corrects interleaved float RGB (sRGB, 0..1; values outside: see srup_color_apply) in place:
   width x height pixels at (x, y) of a picture of full_width x full_height (0 and 0:
   the whole picture). Pieces get the same pixels as the whole picture. No GPU. */
SRUP_API srup_status srup_skin_apply(const srup_skin_map* map, const srup_skin_correction* c, float* rgb, int32_t width,
                                     int32_t height, int32_t x, int32_t y, int32_t full_width, int32_t full_height);

/* ---- selection --------------------------------------------------------------------------------------------------- */
/* The object at a point of a photo, for Fill (API version 13). A network looks at the photo once (srup_selection_prepare: some
   hundredths of a second) and then answers each click with three areas around it, from a part of a thing to all of it
   (srup_selection_click: some milliseconds). A CUDA device; about 130 MB of weights there, and its working memory only during a call. */

typedef struct srup_selection_model srup_selection_model;

/* Loads the network (safetensors with metadata srup.kind "selection", 62 MB). device: a CUDA device index (the CPU is not supported:
   SRUP_E_UNSUPPORTED_SETTING for -1). It must be destroyed before srup_device_release(device). SRUP_E_UNSUPPORTED_FILE for another
   kind of file. */
SRUP_API srup_status srup_selection_model_load(const wchar_t* path, int32_t device, srup_selection_model** out);
SRUP_API void srup_selection_model_destroy(srup_selection_model* m);

/* What the network has seen of one photo: 16 MB of ordinary memory, none on the device. It does not need the model it was made
   with: any model loaded from the same file takes it. */
typedef struct srup_selection_photo srup_selection_photo;

/* rgb: interleaved 8-bit sRGB, the whole photo at any size, `stride` bytes from one row to the next (0: width * 3). gray: not 0 for a
   black-and-white or toned photo, which is then looked at without its tone. The network sees it squeezed to 1024 x 1024: a copy that
   is smaller than the photo, but not than that, gives nearly the same. One call at a time per model, clicks included. */
SRUP_API srup_status srup_selection_prepare(srup_selection_model* m, const uint8_t* rgb, int32_t width, int32_t height, int64_t stride,
                                            int32_t gray, srup_selection_photo** out);
SRUP_API void srup_selection_photo_destroy(srup_selection_photo* photo);

#define SRUP_SELECTION_SIDE 256
#define SRUP_SELECTION_AREAS 3
typedef struct srup_selection {
    uint32_t size;
    float share[SRUP_SELECTION_AREAS]; /* of the photo that each area takes, 0..1; they come from the smallest to the largest */
    float score[SRUP_SELECTION_AREAS]; /* 0..1: how well the network thinks that each fits a thing */
    float milliseconds;
} srup_selection;
SRUP_API void srup_selection_init(srup_selection* s);

/* x, y: the point, 0..1 from the left and the top edge of the photo. maps: SRUP_SELECTION_AREAS maps of SRUP_SELECTION_SIDE x
   SRUP_SELECTION_SIDE values, row by row, whose cells cover the whole photo (count: all of them): above 0 is in the area, and
   further from 0 is surer. Between the middles of the cells the maps are to be interpolated. */
SRUP_API srup_status srup_selection_click(srup_selection_model* m, const srup_selection_photo* photo, float x, float y,
                                          srup_selection* out, float* maps, size_t count);

/* The sky of a photo (API version 13), for what a click on it does not find: a small network of its own. A CUDA device; 5 MB of
   weights there, and about 160 MB of working memory only during a call, some hundredths of a second. */
typedef struct srup_sky_model srup_sky_model;

/* As srup_selection_model_load; metadata srup.kind "sky", 2 MB. */
SRUP_API srup_status srup_sky_model_load(const wchar_t* path, int32_t device, srup_sky_model** out);
SRUP_API void srup_sky_model_destroy(srup_sky_model* m);
/* rgb and stride: as in srup_selection_prepare, with the colors that the photo has. map: SRUP_SELECTION_SIDE x SRUP_SELECTION_SIDE
   values (count: all of them) like those of srup_selection_click: above 0 is sky. One call at a time per model. */
SRUP_API srup_status srup_sky_find(srup_sky_model* m, const uint8_t* rgb, int32_t width, int32_t height, int64_t stride, float* map,
                                   size_t count);

/* ---- soft parts (API version 14) --------------------------------------------------------------------------------- */

/* What is out of focus in a photo stays so in a 2x upscale, while a 4x one may draw it sharp. These functions find where that is and lay the
   enlarged 2x pixels over the 4x result there. They work on finished pictures, RGB floats 0..1, without a model.
   Units: a cell is 2 x 2 pixels of the photo, 4 x 4 of the 2x result, 8 x 8 of the 4x result; cells begin at the photo's corner. A level is 1/255.
   Strides count floats, that of cells counts cells; 0: rows without a gap. Nothing is written unless a function returns SRUP_OK. */

/* A device for them; -1: the processor, without CUDA. On a card it holds about 85 MB there and 50 MB of pinned memory (70 and 35 of it for
   srup_blend_options.card), and srup_soft_blur and
   srup_soft_compare take working memory during a call only (compare: 75 bytes a pixel of the 2x part, 100 MB for 1152 x 1152).
   Any thread, never the one that draws. srup_soft_blur and srup_soft_compare wait for each other, and for an upscaler on this card that is just
   taking its memory (as srup_card_create does); srup_soft_apply waits for neither, only for other calls of itself. After SRUP_E_DEVICE_LOST every
   call returns that. Destroy it before srup_device_release. */
SRUP_API srup_status srup_card_create(int32_t device, srup_card** out);
SRUP_API void srup_card_destroy(srup_card* c); /* waits for the calls that have begun; none may begin after it. NULL is fine */

/* How blurred a picture is: for each cell of 2 * unit pixels the sigma of the blur of the edges around it, in pixels of the photo (0.4 / unit to
   8 / unit). unit: how many pixels of the picture are one of the photo, 1 to 4: 1 the photo, 2 its 2x result. width, height: multiples of 2 * unit.
   blur: (width / (2 * unit)) * (height / (2 * unit)) values, which is `count`. */
SRUP_API srup_status srup_soft_blur(srup_card* c, const float* rgb, int32_t width, int32_t height, int64_t stride, int32_t unit, float* blur, size_t count);

/* What srup_soft_compare finds out: (width / 4) * (height / 4) cells, row by row. The caller sets every pointer. */
typedef struct srup_soft_seen {
    uint32_t size;
    float* mask;       /* 0..1: how much of the 2x result is to be laid over the 4x one */
    float* blur_twice; /* the blur of both, sigma in pixels of the photo */
    float* blur_large;
    float* detail;     /* how much their fine detail differs, in levels */
    float* means;      /* 3 for each cell: the mean of `large` there, 0..1 */
    float grain;       /* out: the grain that the enlarged 2x pixels need to look like the 4x result, in levels of the middle tones; at most 2.4 */
} srup_soft_seen;
SRUP_API void srup_soft_seen_init(srup_soft_seen* s);
/* twice: a part of the 2x result, width x height, multiples of 4. large: the 4x result there, 2 * width x 2 * height. The same input gives the same
   bits, on the processor too. */
SRUP_API srup_status srup_soft_compare(srup_card* c, const float* twice, int64_t twice_stride, const float* large, int64_t large_stride, int32_t width,
                                       int32_t height, srup_soft_seen* out);

typedef struct srup_soft_layer {
    uint32_t size;
    /* Pixels of the 2x result, and where they lie in it. For a piece at X with the width W it takes those from floor(X / 2) - 2 to
       ceil((X + W) / 2) + 2, cut at the picture, and the same down; there may be more. */
    const float* twice;
    int32_t x, y, width, height;
    int64_t stride;
    int32_t full_width, full_height; /* of the whole 2x result */
    /* For each cell the weight, 0..1; the grain, in levels of the middle tones (light and dark pixels get less of it, white almost none); and
       three numbers to add to the enlarged pixels, 0..1. Between the middles of the cells they are interpolated. The whole picture has
       ceil(full_width / 4) x ceil(full_height / 4) cells; the layer has at least those that the piece touches and one more on each side, cut at
       the picture. A row of `tone` has 3 * cell_stride floats. */
    const float* mask;
    const float* grain;
    const float* tone;
    int32_t cell_x, cell_y, cells_wide, cells_high;
    int64_t cell_stride;
    uint32_t seed; /* of the grain, which depends on this and the place of a pixel alone; 0 */
} srup_soft_layer;
SRUP_API void srup_soft_layer_init(srup_soft_layer* l);
/* rgb: a piece of the 4x result, which is twice as large as full_width x full_height, at x, y, in place. Where the weight is below 0.004 not one bit
   changes, nor where a number that the pixel needs is none (NaN). Any pieces give the pixels of the whole, and every device the same bits. */
SRUP_API srup_status srup_soft_apply(srup_card* c, const srup_soft_layer* layer, float* rgb, int32_t width, int32_t height, int64_t stride, int32_t x,
                                     int32_t y);

/* ---- color match (API version 15) -------------------------------------------------------------------------------- */

/* A model colors a black-and-white photo with strokes on it, and what a stroke is on gets about the picked color. These functions move it there: each
   pixel of a painted piece gets the picked a* and b* on its own lightness, and of the shades the model gave it a quarter stays, at most 4 Lab units. What
   did not follow the stroke, such as white letters, stays, unless it is within 20 units of that color anyway; so does what is much lighter
   or darker at the edge of a piece than the piece itself, where the color would be a glaring rim. (Up to 0.5.2 a piece was shifted as a whole, and its lightness changed.)
   Colors are CIELAB (D65), L* 0..100. Planes have width x height values, row by row, the longer side at most 4096. */

/* What lies over the photo's own coloring, the lowest first: where, 0..1. gray: it takes the color out there; else it lays the pieces with its number. */
typedef struct srup_match_layer {
    uint32_t size;
    int32_t gray;
    const float* mask;
    float grow;    /* how much further than the mask it reaches, in pixels at a long side of 1024, up to 100 (API version 16). Below 0: by itself, over the
                      thin rest of the thing's color before that the mask left at its edge, up to 8 pixels, but over nothing larger of that color */
    float feather; /* over how many it fades, up to 100. Below 0: by itself, as wide as that edge is in the photo */
} srup_match_layer;
typedef struct srup_match_piece {
    uint32_t size;
    int32_t layer;         /* one that is not gray; of two in one layer the later one wins */
    const uint8_t* thing;  /* what it is on, 0 or 1 */
    const uint8_t* stroke; /* what the stroke itself covers, 0 or 1; not used any more */
    float a, b, light;     /* the picked color; light below 0: the piece is laid as the model gave it, any other changes nothing */
    /* out */
    float answer; /* how far the model moved the thing's color; below 8 it is corrected less */
    float moved;  /* how far its pixels were moved, the mean */
    float lighter; /* 0 */
    float raise;   /* in: `after` was made with a stroke of a, b so many times as strong (API version 16; 1 to 10000; 0 is 1). It is judged by that color, and
                      then taken back by as much */
} srup_match_piece;
/* How much lighter or darker the pieces are to be. The planes hold no lightness: this goes on the photo itself, before its colors. */
typedef struct srup_lighter srup_lighter;
/* rgb: the photo, interleaved, 0..1; its lightness is that of the mean of the three, as srup_paint_apply sees it. before, after: a*, then b*, of the coloring without the strokes and with them.
   planes: a*, then b*, with all layers laid; where no layer is they are `before`, bit for bit. covered: where any layer is, which may be further than its mask (grow); gray: where a gray one is the
   last; both width x height. lighter: always NULL now. Any thread but the one that draws; it waits as
   srup_soft_blur does. Nothing is written unless it returns SRUP_OK. */
SRUP_API srup_status srup_color_match(srup_card* c, const float* rgb, const float* before, const float* after, int32_t width, int32_t height,
                                      const srup_match_layer* layers, int32_t layer_count, srup_match_piece* pieces, int32_t piece_count, float* planes,
                                      float* covered, float* gray, srup_lighter** lighter);
SRUP_API void srup_lighter_destroy(srup_lighter* l);
/* rgb: a part of the photo, sRGB 0..1, width x height at x, y of full_width x full_height, in place; stride in floats, 0: rows without a gap. The photo may
   have any size, and is toned or gray: the mean of the three gets lighter or darker, and a tint stays. What no piece reaches keeps every bit. It never waits for an upscaler. If the card fails on the way, the processor does the rest;
   SRUP_E_DEVICE_LOST then says that the card was lost, and all is done. After any other failure part of the rows may have changed. */
SRUP_API srup_status srup_lighter_apply(srup_card* c, const srup_lighter* l, float* rgb, int32_t width, int32_t height, int64_t stride, int32_t x, int32_t y,
                                        int32_t full_width, int32_t full_height);

/* ---- the blur between two passes (API version 15) ---------------------------------------------------------------- */

/* A 4x result that goes through a second pass is blurred before, so that this one does not sharpen what the first one made up: by 1.0 pixels where the photo
   is sharp, up to 1.5 where it is soft or has little detail. How sharp both are is measured around each 8th pixel of the result. */
typedef struct srup_between {
    uint32_t size;
    const uint8_t* photo; /* the picture that the first pass got: RGB, rows without a gap */
    int32_t width, height;
    const void* first;    /* rows of its result, 4 * width wide, before any other step, without a gap: SRUP_FORMAT_RGB8 or _RGB_F32 (cut to 0..1) */
    srup_pixel_format format;
    int32_t top, rows;    /* which of them: at least 122 more than are to be made on either side, cut at the picture */
    int32_t y, count;     /* the rows to be made */
    uint8_t* out;         /* 12 * width bytes for each */
    float* map;           /* NULL, or ceil(width / 2) values for each row from y to y + count that is a multiple of 8: the blur there */
    uint64_t most_bytes;  /* working memory on the card; 0: up to about 384 MB. It takes less where there is less */
} srup_between;
SRUP_API void srup_between_init(srup_between* b);
/* Any rows give those of the whole, and every device the same bits. Any thread, never the one that draws; one at a time on a card, and it waits for an upscaler
   that is just taking its memory. SRUP_E_DEVICE_OUT_OF_MEMORY: no room even for a few rows; a handle on the processor does the same. After a failure and
   SRUP_CANCELLED `out` and `map` may hold a part. */
SRUP_API srup_status srup_between_blur(srup_card* c, const srup_between* b, srup_cancel* cancel);

/* ---- 8-bit pictures of another size (API version 16) --------------------------------------------------------------- */

/* Along one side of the result, for each of its `count` pixels: the first pixel of the picture that it is made of, how many (taps), and their weights
   in 1 / 2^22, those of all pixels one after another. Without their signs the weights of a pixel add up to at most two. */
typedef struct srup_resize_side {
    int32_t count;
    const int32_t* first;
    const int32_t* taps;
    const int32_t* weights;
} srup_resize_side;
/* pixels: width x height with 1, 3 or 4 channels of 8 bits; stride in bytes, 0: rows without a gap. First along the rows, then down the columns, each
   rounded to 8 bits, as Pillow does it. out: across->count x down->count, rows without a gap; part of it may be written when it fails. Only with a handle on a card
   (SRUP_E_NO_DEVICE): a caller has these sums for the processor anyway. most_bytes: the working memory; 0: up to about 256 MB. */
SRUP_API srup_status srup_resize8(srup_card* c, const uint8_t* pixels, int32_t width, int32_t height, int64_t stride, int32_t channels, const srup_resize_side* across,
                                  const srup_resize_side* down, uint8_t* out, uint64_t most_bytes);

/* ---- the final adjustments of a finished picture (API version 16) ------------------------------------------------- */

enum {
    SRUP_SHARPEN_NONE = 0,
    SRUP_SHARPEN_BILATERAL = 1,
    SRUP_SHARPEN_UNSHARP = 2,
    SRUP_SHARPEN_DECONVOLUTION = 3,
    SRUP_SHARPEN_HIGH_PASS = 4,
    SRUP_SHARPEN_WAVELET = 5
};
/* The colors: what srup_paint_tones, srup_restore_apply, srup_contrast_apply_kept, srup_skin_apply and, after the sharpening, srup_grain_apply do, in this order. A
   null pointer leaves one out. */
typedef struct srup_finish_colors {
    uint32_t size;
    int32_t x, y, full_width, full_height; /* where the piece lies; 0 and 0: it is the whole picture */
    const float* light;                    /* srup_paint_tones: the third plane of the fields */
    int32_t light_width, light_height;
    const srup_restore_curve* light_curve;
    float light_from, light_to;            /* 0, or the adapter's numbers[2] with `painted`; and the contrast */
    const float* fields;                   /* srup_restore_apply */
    int32_t fields_width, fields_height;
    const srup_restore_curve* fields_curve;
    float weight, keep_tint;
    int32_t contrasted;                    /* != 0: srup_contrast_apply_kept */
    const srup_restore_curve* curve;
    float contrast, strength;
    const float* kept;
    const srup_skin_map* skin;             /* srup_skin_apply */
    const srup_skin_correction* correction;
    const float* skin_kept;                /* NULL, or for each pixel of the piece 0..1: so much of it stays as it is without that step */
    const int8_t* grain;                   /* srup_grain_apply */
    int32_t grain_width, grain_height;
    float grain_amount;
} srup_finish_colors;
SRUP_API void srup_finish_colors_init(srup_finish_colors* c); /* nothing; strength 1 */
/* A photo with the colors of a pass on it, as 8 bits: srup_paint_apply on the photo as floats, and what comes before it. */
typedef struct srup_photo_paint {
    uint32_t size;
    const uint8_t* rgb8;   /* the photo, interleaved RGB, packed: one of these three */
    const uint16_t* rgb16;
    const float* rgb;
    int32_t gray;          /* != 0: first the mean of red, green and blue */
    const srup_lighter* lighter; /* then srup_lighter_apply; NULL: without */
    const srup_adapter_info* info; /* as srup_paint_apply */
    const float* fields;
    int32_t field_w, field_h;
    const srup_restore_curve* curve;
    uint64_t most_pixels;  /* 0, or for tests: in a strip */
} srup_photo_paint;
SRUP_API void srup_photo_paint_init(srup_photo_paint* p);
/* On the card, every byte as the processor makes it with the calls above. Only with a handle on a card (SRUP_E_NO_DEVICE). (API version 16) */
SRUP_API srup_status srup_photo_paint_make(srup_card* c, const srup_photo_paint* paint, int32_t width, int32_t height, srup_image** out);

/* One step of the masks that say which part of a photo a stroke means, on a card, over width x height pixels (the size of the color planes). A mask has 0 or 1
   for each pixel. Only what a kind names is read and written. */
typedef enum srup_mask_kind {
    SRUP_MASK_VOTES = 1, /* plane: 256 x 256; out_mask: where it, stretched over the picture, is above numbers[4]; then as SRUP_MASK_AROUND */
    SRUP_MASK_AROUND,    /* mask, out_mask: numbers[0..3], one after the other: so many pixels more to each side, below 0 fewer */
    SRUP_MASK_FAR,       /* mask, out_mask: what is farther than numbers[0] from all of it */
    SRUP_MASK_CLOSE,     /* mask, out_mask: grown by a circle of numbers[0] and shrunk again */
    SRUP_MASK_FADE,      /* mask, out: 1 in it, fading over numbers[0] pixels outward */
    SRUP_MASK_CHANGE,    /* plane: four planes, how a* and b* changed and how they were; out: the four smoothed with numbers[0], and the length of the
                            change. They stay on the card; kept: gets their number */
    SRUP_MASK_COUNTS,    /* kept: that number; mask: the stroke, other: the thing; out_other: what went the same way, out_mask: what counts. numbers:
                            thing known, change a, b and its length, color before a, b and after a, b, then the four limits of TouchMerge.cpp */
    SRUP_MASK_SQUARE,    /* plane, out: the mean, or with numbers[1] the largest, of the square of 2 numbers[0] + 1 pixels */
    SRUP_MASK_EDGES      /* plane: the photo, interleaved RGB; mask; out: the mask with its outline along the edges of the photo within numbers[0] pixels */
} srup_mask_kind;
typedef struct srup_mask_step {
    uint32_t size;
    int32_t kind, width, height;
    const uint8_t *mask, *other;
    const float* plane;
    uint8_t *out_mask, *out_other;
    float* out;
    double numbers[12];
    uint64_t kept;
} srup_mask_step;
/* Only with a handle on a card (SRUP_E_NO_DEVICE). (API version 16) */
SRUP_API srup_status srup_mask_do(srup_card* c, srup_mask_step* step);

/* In this order; a zero leaves a step out. */
typedef struct srup_finish {
    uint32_t size;
    const float* original;  /* the photo enlarged, as large as the picture: for wavelet and fidelity */
    int32_t wavelet;        /* 1..5: the broad colors, those that so many levels of the a-trous wavelet leave, become the original's */
    int32_t lightness;      /* != 0: only as light as those */
    int32_t shifted;        /* != 0, and no wavelet: every channel times scale plus shift */
    float scale[3], shift[3];
    float fidelity;         /* 0..1: so much of the original is mixed in */
    float* before;          /* NULL, or gets the picture as it is now */
    const srup_finish_colors* colors;
    int32_t sharpen;        /* SRUP_SHARPEN_* */
    float amount;           /* 0..100 */
    uint64_t most_pixels;   /* worked on at once; 0: as the memory has it (128 MB, which the handle keeps from the first call on) */
} srup_finish;
SRUP_API void srup_finish_init(srup_finish* f);
/* On interleaved float RGB, rows without a gap, in place. The same bits as the application's own steps on the processor, which a caller has anyway: only with a
   handle on a card (SRUP_E_NO_DEVICE). The colors, which use powers and roots, agree to within rounding. When it fails, the picture is as it was. */
SRUP_API srup_status srup_finish_apply(srup_card* c, const srup_finish* finish, float* rgb, int32_t width, int32_t height);

/* ---- parameter record and PNG ---------------------------------------------------------------------------------- */

typedef struct srup_record srup_record;
typedef enum srup_record_state {
    SRUP_RECORD_NONE = 0,
    SRUP_RECORD_VALID = 1,
    SRUP_RECORD_DAMAGED = 2,
    SRUP_RECORD_NEWER = 3 /* newer major version: show, do not apply */
} srup_record_state;

typedef struct srup_record_extra {
    uint32_t size;
    const char* app_version;             /* UTF-8 */
    const char* source_name;             /* file name; any folder part is removed */
    const char* source_sha256;           /* from srup_image_sha256 of the original file, or NULL */
    int32_t source_width, source_height; /* before pre-resize; 0 = the job's input size */
    const char* options_json;            /* the application's options, a JSON object, stored as given; or NULL */
} srup_record_extra;
SRUP_API void srup_record_extra_init(srup_record_extra* x);
/* Builds the record of a job that has run (it needs the bound model). */
SRUP_API srup_status srup_job_record(const srup_job* job, const srup_record_extra* x, srup_record** out);
SRUP_API const char* srup_record_json(const srup_record* r); /* the whole document, UTF-8 */
SRUP_API int32_t srup_record_version_major(const srup_record* r);
SRUP_API int32_t srup_record_version_minor(const srup_record* r);
/* the file's "Software" text (a PNG's tEXt chunk, srup:Software in a JPEG's or WebP's XMP), or "" */
SRUP_API const char* srup_record_software(const srup_record* r);
SRUP_API void srup_record_destroy(srup_record* r);

#define SRUP_WRITE_OVERWRITE 0x1u

typedef struct srup_png_write_options {
    uint32_t size;
    const wchar_t* path;
    int32_t width, height;
    srup_pixel_format format; /* RGB8 or BGRA8 (alpha dropped) */
    const void* pixels;
    size_t stride;
    const srup_record* record; /* may be NULL: no record and no "Software" chunk; more than 16 MiB: SRUP_E_UNSUPPORTED_SETTING */
    uint32_t flags;            /* SRUP_WRITE_* */
    /* Copy this source's metadata; NULL = none. From JPEG, PNG and WebP files read by srup_image_load (other
       formats and srup_image_from_pixels images have none): the EXIF block as an eXIf chunk, with the orientation
       set to 1 (it is applied to the pixels), the pixel dimensions set to the result's, the colour
       space to sRGB where the source's profile was applied, and the embedded thumbnail
       removed; the XMP packet as an iTXt chunk, with the same changes; a PNG's text chunks as they are (except
       "Software", the record and ImageMagick's "Raw profile type" copies); a JPEG comment as a "Comment" text.
       Not copied: the colour profile (the pixels are sRGB). */
    const srup_image* metadata_source;
} srup_png_write_options;
SRUP_API void srup_png_write_options_init(srup_png_write_options* o);
/* 8-bit RGB PNG, tagged sRGB (Windows' PNG encoder writes sRGB and gAMA chunks in every file); the copied
   metadata, then the record and "Software", go before the first IDAT. Written to a temporary file in the same
   folder and renamed. */
SRUP_API srup_status srup_png_write(const srup_png_write_options* o);
/* Reads chunk headers up to the first IDAT; pixels are not decoded. *out is NULL unless the state is VALID or
   NEWER. A damaged record is SRUP_OK with state DAMAGED. */
SRUP_API srup_status srup_png_read_record(const wchar_t* path, srup_record_state* state, srup_record** out);
/* The record of a PNG, JPEG or WebP result, told apart by the file's first bytes (not its extension); any other
   file is SRUP_E_UNSUPPORTED_FILE. Pixels are not decoded: a PNG is read as srup_png_read_record reads it; a JPEG's
   segment headers are read up to the first SOS and a WebP's chunk headers, and the record is taken from the XMP
   packet (the first APP1 XMP segment; the first "XMP " chunk, at most 32 MiB). There it is the element
   srup:Record in the namespace "http://ns.sr-upscale.invalid/record/1.0/", holding the same JSON as a PNG's
   record, with srup:Software beside it. A record that a JPEG's XMP segment has no room for is in extended XMP, as
   the XMP standard has it: the first packet has srup:Software and xmpNote:HasExtendedXMP, the name (MD5) of a
   second packet in APP1 segments "http://ns.adobe.com/xmp/extension/", at most 32 MiB, in which srup:Record is; when
   a part of it is missing or another, the state is DAMAGED. States and ownership as srup_png_read_record; a file
   without the namespace has state NONE. */
SRUP_API srup_status srup_image_read_record(const wchar_t* path, srup_record_state* state, srup_record** out);

/* ---- writing a result as PNG, JPEG or WebP ---------------------------------------------------------------------- */

typedef enum srup_file_type {
    SRUP_FILE_TYPE_PNG = 0,  /* exactly what srup_png_write writes */
    SRUP_FILE_TYPE_JPEG = 1, /* baseline JPEG, Y'CbCr 4:4:4 (no chroma subsampling), JFIF */
    SRUP_FILE_TYPE_WEBP = 2  /* lossless WebP: decoding gives back the same RGB bytes */
} srup_file_type;

#define SRUP_JPEG_QUALITY_DEFAULT 95

/* What AI did to a picture, for other programs (API version 13): the IPTC's property DigitalSourceType in the result's XMP, namespace
   "http://iptc.org/std/Iptc4xmpExt/2008-02-29/", with an address below http://cv.iptc.org/newscodes/digitalsourcetype/ as its value. */
typedef enum srup_ai_use {
    SRUP_AI_USE_UNSAID = 0,   /* nothing is written; what the source says is copied with its XMP, as before */
    SRUP_AI_USE_ENHANCED = 1, /* algorithmicallyEnhanced: upscaled, repaired, colored; what it shows is what the source shows */
    SRUP_AI_USE_COMPOSITE = 2 /* compositeWithTrainedAlgorithmicMedia: a part of it is a model's own drawing, as a rebuilt face */
} srup_ai_use;

typedef struct srup_image_write_options {
    uint32_t size;
    const wchar_t* path;      /* written as given; the extension is not checked against file_type */
    srup_file_type file_type; /* default SRUP_FILE_TYPE_PNG */
    int32_t width, height;    /* WebP: at most 16383 x 16383; JPEG: at most 65535 x 65535 */
    /* RGB8, BGRA8 (alpha dropped) or GRAY8. GRAY8 makes a greyscale file: PNG colour type 0 at 8 bits, a JPEG
       with one component; WebP has no grey mode, so it stores R = G = B (decoding gives the grey value in all
       three). */
    srup_pixel_format format;
    const void* pixels;
    size_t stride;
    uint32_t flags; /* SRUP_WRITE_* */
    /* May be NULL: no record. PNG: as srup_png_write. JPEG and WebP: in the XMP packet (see srup_image_read_record),
       merged into the source's packet as an rdf:Description of its own, or in a packet of its own when there is no
       metadata source or it has no XMP; with no metadata source the file still carries the record. A JPEG holds
       its packet in one APP1 segment: when the merged packet does not fit, the source's packet padding is dropped,
       and if it still does not fit, the record goes into extended XMP, in APP1 segments of its own (see
       srup_image_read_record). Only when the source's packet, without its padding, leaves no room for the name of that
       (some 300 bytes) is it left out and the record kept (EXIF is unaffected). In any type a record of more than
       16 MiB is SRUP_E_UNSUPPORTED_SETTING. */
    const srup_record* record;
    /* Copy this source's metadata; NULL = none. PNG: as srup_png_write. JPEG and WebP: the EXIF block and the XMP
       packet, with the same changes as for PNG (orientation 1, the result's pixel dimensions, no thumbnail; a record
       of an earlier upscale in the source's XMP is removed, and the name of extended XMP, which is not copied, in all
       three types), as an
       APP1 segment each (an EXIF block over 65527 bytes or an XMP packet over 65504 bytes, which one segment cannot
       hold, is left out) or as the EXIF and XMP chunks of an extended WebP file; text chunks and JPEG comments are
       not copied. */
    const srup_image* metadata_source;
    int32_t jpeg_quality; /* JPEG only: 1..100, Windows' encoder quality; 0 = SRUP_JPEG_QUALITY_DEFAULT */
    /* With `ai_use` other than UNSAID the file has the property exactly once, in all three types, also without a metadata source or a record; a
       JPEG has it in its first XMP packet. It takes the place of what the source's XMP says, but never makes less of it: a source that says
       trainedAlgorithmicMedia or compositeSynthetic keeps that, and one that says compositeWithTrainedAlgorithmicMedia keeps it with ENHANCED. A
       source's packet that is no whole XML is then left out. `ai_use_source`: the photo whose XMP is asked for that; NULL = metadata_source. */
    const srup_image* ai_use_source;
    srup_ai_use ai_use; /* default SRUP_AI_USE_UNSAID */
} srup_image_write_options;
SRUP_API void srup_image_write_options_init(srup_image_write_options* o);
/* 8-bit sRGB pixels in the chosen file type. No colour profile is written: PNG is tagged sRGB as srup_png_write
   does, JPEG and WebP without a profile are read as sRGB. Written to a temporary file in the same folder and
   renamed; an existing file is SRUP_E_EXISTS unless SRUP_WRITE_OVERWRITE is set. SRUP_E_UNSUPPORTED_SETTING for a
   size the file type cannot hold and for a record that is too large, SRUP_E_NOT_FOUND when the folder does not exist, SRUP_E_IO when it cannot be
   written. */
SRUP_API srup_status srup_image_write(const srup_image_write_options* o);

#ifdef __cplusplus
}
#endif

#endif /* SRUP_H */
