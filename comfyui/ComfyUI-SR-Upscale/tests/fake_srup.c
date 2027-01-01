/* A stand-in for srupengine.dll so that engine.py runs on Linux without a GPU: deterministic arithmetic instead of
   models, and counters of the objects alive. Compiled against the real header, so signatures are checked.
   fake_set_version and fake_set_old_color make it an older engine, or one without the earlier color methods. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "srup.h"

enum { LIVE_ENGINE, LIVE_CANCEL, LIVE_IMAGE, LIVE_JOB, LIVE_COLOR, LIVE_COLORIZE, LIVE_LIGHT, LIVE_SKIN, LIVE_MAP, LIVE_CARD, LIVE_TILE, KINDS };
static int live[KINDS], created[KINDS];
static int delay_ms, lost, seen_grey = -1;
static int version = SRUP_API_VERSION, old_color = 1;
static int grid_tiling, job_tiling, job_attention, job_fields[3];
static double grid_overlap, job_overlap;
static float seen_values[8];
static int whole_fits = 1, whole_fails, pipeline = -1, int8_path;
/* every job since fake_forget, as the engine reads it */
typedef struct { double w, h, scale, creativity, timestep, tiling, overlap, gentle, adapter, first, hold, sigma, gain, shrink, tiles; } job_note;
static job_note notes[64];
static int noted;
/* the last blur between two passes: 0 on which device, 1 whether of floats, 2 and 3 the first value of the photo and, in 8 bits, of the picture */
static int between_seen[4], card_fails;
/* how blurred every photo is, for srup_soft_blur; and how many pixels srup_soft_apply has changed */
static float photo_blur = 0.4f;
static long soft_laid;
static int soft_fails;
static __thread char message[256];
static __thread uint64_t need_bytes, free_bytes;

int fake_live(int kind) { return live[kind]; }
int fake_created(int kind) { return created[kind]; }
void fake_set_delay(int ms) { delay_ms = ms; }
void fake_set_lost(int on) { lost = on; }
void fake_set_version(int v) { version = v; }
void fake_set_old_color(int on) { old_color = on; }
/* Flash in one pass: whether its memory is free, and whether it runs out all the same */
void fake_set_whole(int fits, int fails) { whole_fits = fits, whole_fails = fails; }
int fake_between(int which) { return between_seen[which]; }
void fake_set_card_fails(int on) { card_fails = on; }
void fake_set_soft_fails(int on) { soft_fails = on; }
void fake_set_blur(double sigma) { photo_blur = (float)sigma; }
long fake_soft_laid(void) { const long n = soft_laid; soft_laid = 0; return n; }
void fake_forget(void) { noted = 0; }
int fake_jobs(void) { return noted; }
double fake_note(int job, int field) { return ((double*)&notes[job])[field]; }
int fake_pipeline(void) { return pipeline; }
int fake_int8(void) { return int8_path; }
/* the plan of the last grid and of the last job */
int fake_tiling(int job) { return job ? job_tiling : grid_tiling; }
double fake_overlap(int job) { return job ? job_overlap : grid_overlap; }
int fake_attention(void) { return job_attention; }
/* what the last job was made with, as the engine reads it: 0 the struct's size, 1 gentle, 2 own_tones */
int fake_job(int which) { return job_fields[which]; }
/* The interface whose structs the version has: the fork's 9 has those of 8, its 1000 + n those of n. */
static int layout(void) { return version == 9 ? 8 : version >= 1000 ? version - 1000 : version; }
static int newest(void) { return layout() >= 11; }
int fake_seen_grey(void) { return seen_grey; }
void fake_set_seen_grey(int v) { seen_grey = v; }
/* what was shown to: 0 the adapter pass, 1 the colour adapter, 2 the small colour model, 3 the colouriser, 4 the drawing and 5
   its measure, 6 the skin finder, 7 the skin measure; the first red value, of the last two the first green one */
float fake_value(int which) { return seen_values[which]; }

static void born(int k) { __sync_add_and_fetch(&live[k], 1); created[k]++; }
static void died(int k) { __sync_add_and_fetch(&live[k], -1); }
static srup_status fail(srup_status s, const char* text) { snprintf(message, sizeof message, "%s", text); return s; }

struct srup_cancel { volatile int requested; };
struct srup_engine { srup_variant variant; char adapter[512], tiles[512]; };
struct srup_image { int w, h; uint8_t* px; };
/* `result`: of srup_job_create_finer, with the size w x h that it has */
struct srup_job { int w, h, scale, tiling, note, tiles; float* result; char adapter[64], *done; uint8_t* px; };
struct srup_card { int device; };
struct srup_tile { int index, w, h, scale; };
struct srup_adapter_progress { int unused; };
struct srup_color_model { int unused; };
struct srup_colorize_model { int unused; };
struct srup_touch_measure { int unused; };
struct srup_skin_model { int unused; };
struct srup_skin_map { int unused; };

uint32_t srup_api_version(void) { return version; }
const char* srup_last_error_message(void) { return message; }
void srup_last_error_memory(uint64_t* n, uint64_t* f) { *n = need_bytes, *f = free_bytes; }

srup_status srup_cancel_create(srup_cancel** out) { *out = calloc(1, sizeof **out); born(LIVE_CANCEL); return SRUP_OK; }
void srup_cancel_request(srup_cancel* c) { c->requested = 1; }
int32_t srup_cancel_requested(const srup_cancel* c) { return c->requested; }
void srup_cancel_destroy(srup_cancel* c) { free(c); died(LIVE_CANCEL); }

static void narrow(const wchar_t* w, char* out, size_t n) {
    size_t i = 0;
    for (; w[i] && i + 1 < n; ++i) out[i] = (char)w[i];
    out[i] = 0;
}
static const char* base_name(const char* p) {
    const char *s = strrchr(p, '/'), *b = strrchr(p, '\\');
    if (b && (!s || b > s)) s = b;
    return s ? s + 1 : p;
}

void srup_file_info_init(srup_file_info* i) { memset(i, 0, sizeof *i); i->size = sizeof *i; }
/* The file's name says what it is. */
srup_status srup_identify_file(const wchar_t* path, srup_file_info* out) {
    char p[512];
    narrow(path, p, sizeof p);
    const char* n = base_name(p);
    if (strstr(n, "vae") || strstr(n, "taef")) {
        out->kind = SRUP_FILE_VAE;
        out->vae_layout = strstr(n, "taef") ? SRUP_VAE_TAEF1 : SRUP_VAE_BFL;
    } else if (strstr(n, "model")) {
        out->kind = SRUP_FILE_TRANSFORMER;
        out->variant = strstr(n, "flash") ? SRUP_VARIANT_FLASH : SRUP_VARIANT_4B;
    }
    return SRUP_OK;
}
srup_status srup_get_timesteps(const wchar_t* path, int32_t list, float* out, int32_t capacity, int32_t* count) {
    if (list == 0 && !path) return fail(SRUP_E_INVALID_ARGUMENT, "no path");
    *count = list == 0 ? 3 : 9;
    if (out && capacity >= *count)
        for (int i = 0; i < *count; ++i) out[i] = (float)(100 * list + i);
    return SRUP_OK;
}

srup_status srup_grid_compute_ex(int32_t w, int32_t h, int32_t scale, double overlap, srup_tiling tiling, srup_grid* g) {
    grid_tiling = tiling, grid_overlap = overlap;
    g->width = w, g->height = h, g->scale = scale;
    g->output_width = w * scale, g->output_height = h * scale;
    g->cols = (w + 3) / 4, g->rows = (h + 3) / 4;
    if (tiling == SRUP_TILING_WHOLE) g->cols = g->rows = 1;
    g->tile_count = g->cols * g->rows;
    return SRUP_OK;
}
/* tiles of 4 x 4 pixels of the picture that is upscaled */
srup_status srup_grid_tile(const srup_grid* g, int32_t index, int64_t seed, srup_tile_info* t) {
    (void)seed;
    if (t->size != sizeof *t || index < 0 || index >= g->tile_count) return fail(SRUP_E_INVALID_ARGUMENT, "tile");
    const int side = 4 * g->scale, x = index % g->cols * side, y = index / g->cols * side;
    t->index = index, t->row = index / g->cols, t->col = index % g->cols;
    t->visible = (srup_rect){x, y, g->output_width - x < side ? g->output_width - x : side, g->output_height - y < side ? g->output_height - y : side};
    t->output = t->visible;
    return SRUP_OK;
}
/* tiles of 8 x 8 pixels of the result */
srup_status srup_grid_compute_finer(int32_t w, int32_t h, int32_t shrink, double overlap, srup_grid* g) {
    if (shrink != 2 && shrink != 4 && shrink != 8) return fail(SRUP_E_INVALID_ARGUMENT, "shrink is 2, 4 or 8");
    grid_tiling = SRUP_TILING_AREA, grid_overlap = overlap;
    g->width = g->output_width = w, g->height = g->output_height = h, g->scale = 1, g->shrink = shrink;
    g->cols = (w + 7) / 8, g->rows = (h + 7) / 8, g->tile_count = g->cols * g->rows;
    return SRUP_OK;
}
/* three cards, the second too old */
srup_status srup_device_count(int32_t* c) { *c = 3; return SRUP_OK; }
srup_status srup_device_get_info(int32_t i, srup_device_info* d) { d->index = i, d->supported = i != 1; return SRUP_OK; }

srup_status srup_image_from_pixels(int32_t w, int32_t h, srup_pixel_format f, const void* px, size_t stride,
                                   srup_image** out) {
    if (f != SRUP_FORMAT_RGB8 || stride != (size_t)w * 3) return fail(SRUP_E_INVALID_ARGUMENT, "format");
    srup_image* i = calloc(1, sizeof *i);
    i->w = w, i->h = h, i->px = malloc((size_t)w * h * 3);
    memcpy(i->px, px, (size_t)w * h * 3);
    *out = i, born(LIVE_IMAGE);
    return SRUP_OK;
}
void srup_image_destroy(srup_image* i) { free(i->px), free(i), died(LIVE_IMAGE); }

/* As the engine does: it writes its whole struct, which for an older version is shorter. */
void srup_job_settings_init(srup_job_settings* s) {
    const size_t n = layout() >= 13 ? sizeof *s
                     : newest()     ? offsetof(srup_job_settings, own_tones) /* 11 and 12: gentle is in 11's padding */
                                    : (offsetof(srup_job_settings, upscale_adapter) + 7) / 8 * 8;
    memset(s, 0, n);
    s->size = (uint32_t)n, s->scale = 2;
    s->overlap = newest() ? 0.10 : 0.25;
    s->tiling = newest() ? SRUP_TILING_AREA : SRUP_TILING_FITTED;
}
srup_status srup_job_create(const srup_image* i, const srup_job_settings* s, srup_job** out) {
    if (s->scale != 1 && s->scale != 2 && s->scale != 4) return fail(SRUP_E_INVALID_ARGUMENT, "scale is 1, 2 or 4");
    if (s->timestep < 0) return fail(SRUP_E_INVALID_ARGUMENT, "timestep");
    job_tiling = s->tiling, job_overlap = s->overlap, job_attention = s->attention;
    job_fields[0] = (int)s->size;
    job_fields[1] = s->size > offsetof(srup_job_settings, gentle) ? s->gentle : 0;
    job_fields[2] = s->size > offsetof(srup_job_settings, own_tones) ? s->own_tones : 1;
    srup_job* j = calloc(1, sizeof *j);
    j->w = i->w, j->h = i->h, j->scale = s->scale, j->tiling = s->tiling, j->px = malloc((size_t)i->w * i->h * 3);
    if (newest()) memcpy(j->adapter, s->upscale_adapter, sizeof j->adapter);
    j->note = noted < 63 ? noted++ : noted;
    j->tiles = s->tiling == SRUP_TILING_WHOLE ? 1 : ((i->w + 3) / 4) * ((i->h + 3) / 4), j->done = calloc(1, j->tiles);
    notes[j->note] = (job_note){.w = i->w, .h = i->h, .scale = s->scale, .creativity = s->creativity, .timestep = s->timestep,
                                .tiling = s->tiling, .overlap = s->overlap, .gentle = job_fields[1], .adapter = j->adapter[0] != 0,
                                .first = i->px[0]};
    memcpy(j->px, i->px, (size_t)i->w * i->h * 3);
    *out = j, born(LIVE_JOB);
    return SRUP_OK;
}
/* the picture made smaller by the nearest pixel, and 0.05 lighter */
srup_status srup_job_create_finer(const srup_image* i, const srup_job_settings* s, int32_t w, int32_t h, int32_t shrink, srup_job** out) {
    if (s->scale != 1 || !(s->timestep > 0) || s->tiling != SRUP_TILING_AREA || s->upscale_adapter[0] || s->gentle)
        return fail(SRUP_E_INVALID_ARGUMENT, "settings of the last pass");
    if (i->w != w * shrink / 2 || i->h != h * shrink / 2) return fail(SRUP_E_INVALID_ARGUMENT, "the picture's size");
    srup_job* j = calloc(1, sizeof *j);
    j->w = w, j->h = h, j->scale = 1, j->tiling = s->tiling, j->result = malloc(sizeof(float) * w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w * 3; ++x) j->result[y * w * 3 + x] = i->px[(y * shrink / 2 * i->w + x / 3 * shrink / 2) * 3 + x % 3] / 255.0f + 0.05f;
    j->tiles = ((w + 7) / 8) * ((h + 7) / 8), j->done = calloc(1, j->tiles);
    j->note = noted < 63 ? noted++ : noted;
    notes[j->note] = (job_note){.w = i->w, .h = i->h, .scale = 1, .creativity = s->creativity, .timestep = s->timestep, .tiling = s->tiling,
                                .overlap = s->overlap, .first = i->px[0], .shrink = shrink};
    *out = j, born(LIVE_JOB);
    return SRUP_OK;
}
srup_status srup_job_destroy(srup_job* j) { free(j->px), free(j->result), free(j->done), free(j), died(LIVE_JOB); return SRUP_OK; }
void srup_blend_options_init(srup_blend_options* o) { memset(o, 0, sizeof *o); o->size = sizeof *o; }
/* model layer: the input enlarged by repeating pixels; bicubic layer: half of it; grain: 0.01 in every second column */
srup_status srup_job_blend(const srup_job* j, const srup_blend_options* o, srup_cancel* c) {
    (void)c;
    const int W = j->w * j->scale, H = j->h * j->scale, all = !o->region.width || !o->region.height, side = j->result ? 8 : 4 * j->scale;
    const srup_rect r = all ? (srup_rect){0, 0, W, H} : o->region;
    if (r.x < 0 || r.y < 0 || r.x + r.width > W || r.y + r.height > H) return fail(SRUP_E_INVALID_ARGUMENT, "region");
    if ((o->layer == SRUP_LAYER_GRAIN) != (j->result && o->layer != SRUP_LAYER_MODEL)) return fail(SRUP_E_INVALID_ARGUMENT, "layer");
    for (int y = r.y; y < r.y + r.height; ++y) {
        float* row = (float*)((char*)o->pixels + o->stride * (y - r.y)) - r.x * 3;
        for (int x = r.x; x < r.x + r.width; ++x) {
            if (!j->done[j->tiles == 1 ? 0 : y / side * ((W + side - 1) / side) + x / side]) {
                if (o->mode == SRUP_BLEND_FINAL) return fail(SRUP_E_TILES_MISSING, "a tile is missing");
                continue;
            }
            for (int k = 0; k < 3; ++k)
                row[x * 3 + k] = o->layer == SRUP_LAYER_GRAIN ? 0.01f * (x % 2)
                                 : j->result ? j->result[(y * W + x) * 3 + k]
                                 : j->px[((y / j->scale) * j->w + x / j->scale) * 3 + k] / 255.0f * (o->layer == SRUP_LAYER_BICUBIC ? 0.5f : 1.0f);
        }
    }
    return SRUP_OK;
}

void srup_engine_options_init(srup_engine_options* o) { memset(o, 0, sizeof *o); o->size = sizeof *o; }
srup_status srup_engine_load(const srup_engine_options* o, srup_cancel* c, srup_engine** out) {
    char t[512];
    narrow(o->transformer_path, t, sizeof t);
    if (live[LIVE_ENGINE]) return fail(SRUP_E_BUSY, "an engine exists");
    if (strstr(t, "broken")) return fail(SRUP_E_IO, "cannot read the file");
    if (strstr(t, "huge")) {
        need_bytes = (uint64_t)12 << 30, free_bytes = (uint64_t)3 << 29;
        return fail(SRUP_E_DEVICE_OUT_OF_MEMORY, "not enough video memory");
    }
    if (o->progress) o->progress(o->progress_user, 0.5);
    if (delay_ms) usleep(1000 * delay_ms);
    if (c && c->requested) return SRUP_CANCELLED;
    if (o->progress) o->progress(o->progress_user, 1.0);
    srup_engine* e = calloc(1, sizeof *e);
    e->variant = strstr(t, "flash") ? SRUP_VARIANT_FLASH : SRUP_VARIANT_4B;
    int8_path = o->int8;
    *out = e, born(LIVE_ENGINE);
    return SRUP_OK;
}
srup_status srup_engine_destroy(srup_engine* e) { free(e), died(LIVE_ENGINE); return SRUP_OK; }
srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* t, srup_file_info* v) {
    (void)v;
    if (t) t->variant = e->variant;
    return SRUP_OK;
}
void srup_run_options_init(srup_run_options* o) { memset(o, 0, sizeof *o); o->size = sizeof *o; o->tile_pipeline = 1; }
srup_status srup_engine_run(srup_engine* e, srup_job* j, const srup_run_options* o, srup_cancel* c) {
    if (lost) return fail(SRUP_E_DEVICE_LOST, "the GPU is gone");
    if (j->adapter[0] && !strstr(e->tiles, j->adapter)) return fail(SRUP_E_NOT_FOUND, "the engine does not hold the adapter");
    const int whole = j->tiling == SRUP_TILING_WHOLE;
    if (whole && whole_fails) return fail(SRUP_E_DEVICE_OUT_OF_MEMORY, "not enough video memory");
    pipeline = o->tile_pipeline;
    if (j->result && e->variant != SRUP_VARIANT_4B) return fail(SRUP_E_MISMATCH, "not the 4B model");
    const int tiles = o->tiles ? o->tile_count : j->tiles;
    notes[j->note].tiles += tiles;
    for (int k = 0; k < tiles; ++k) {
        const int i = o->tiles ? o->tiles[k] : k;
        if (i < 0 || i >= j->tiles) return fail(SRUP_E_INVALID_ARGUMENT, "tile");
        if (delay_ms) usleep(1000 * delay_ms);
        if (c && c->requested) return SRUP_CANCELLED;
        srup_tile_result r = {0};
        r.index = i;
        j->done[i] = 1;
        if (o->on_tile) o->on_tile(o->user, j, &r);
    }
    return SRUP_OK;
}

srup_status srup_color_model_load(const wchar_t* path, int32_t device, srup_color_model** out) {
    (void)path;
    if (device != -1) return fail(SRUP_E_INVALID_ARGUMENT, "the CPU is expected");
    *out = calloc(1, sizeof **out), born(LIVE_COLOR);
    return SRUP_OK;
}
void srup_color_model_destroy(srup_color_model* m) { free(m), died(LIVE_COLOR); }
void srup_color_transform_init(srup_color_transform* t) { memset(t, 0, sizeof *t); t->size = sizeof *t; }
/* auto_weight = the first red value; a picture whose first pixel is grey counts as monochrome */
srup_status srup_color_predict(srup_color_model* m, const srup_image* i, srup_color_transform* t) {
    (void)m;
    seen_values[2] = i->px[0] / 255.0f;
    t->auto_weight = seen_values[2];
    t->residual = i->px[0] == i->px[1] && i->px[1] == i->px[2] ? 0.0f : 10.0f;
    return SRUP_OK;
}
void srup_color_apply_options_init(srup_color_apply_options* o) { o->size = sizeof *o, o->weight = 1, o->keep_tint = 0; }
srup_status srup_color_apply(const srup_color_transform* t, const srup_color_apply_options* o, float* rgb, size_t n) {
    (void)t;
    for (size_t i = 0; i < n; ++i) rgb[i * 3 + 1] += 0.1f * o->weight + 0.02f * o->keep_tint;
    return SRUP_OK;
}

static srup_status no_old_color(void) {
    return fail(SRUP_E_UNSUPPORTED_SETTING, "this version does not have the earlier color methods");
}
srup_status srup_adapter_progress_create(srup_adapter_progress** out) {
    *out = NULL;
    if (!old_color) return no_old_color();
    *out = calloc(1, sizeof **out);
    return SRUP_OK;
}
void srup_adapter_progress_destroy(srup_adapter_progress* p) { free(p); }

srup_status srup_colorize_model_load(const wchar_t* path, int32_t device, srup_colorize_model** out) {
    (void)path;
    if (!old_color) return no_old_color();
    if (device < 0) return fail(SRUP_E_UNSUPPORTED_SETTING, "no CPU");
    *out = calloc(1, sizeof **out), born(LIVE_COLORIZE);
    return SRUP_OK;
}
void srup_colorize_model_destroy(srup_colorize_model* m) { free(m), died(LIVE_COLORIZE); }
void srup_colorize_options_init(srup_colorize_options* o) { memset(o, 0, sizeof *o); o->size = sizeof *o; }
srup_status srup_colorize_chroma_size(const srup_colorize_model* m, const srup_image* i, const srup_colorize_options* o,
                                      int32_t* w, int32_t* h) {
    (void)m, (void)i, (void)o;
    *w = 5, *h = 3;
    return SRUP_OK;
}
srup_status srup_colorize_predict(srup_colorize_model* m, const srup_image* i, const srup_colorize_options* o, float* ab,
                                  size_t n) {
    (void)m, (void)o;
    seen_values[3] = i->px[0] / 255.0f;
    for (size_t k = 0; k < n; ++k) ab[k] = 0.2f;
    return SRUP_OK;
}
void srup_colorize_apply_options_init(srup_colorize_apply_options* o) {
    memset(o, 0, sizeof *o);
    o->size = sizeof *o, o->strength = 1;
}
/* red gets the first chroma value */
srup_status srup_colorize_apply(const float* ab, int32_t aw, int32_t ah, const srup_colorize_apply_options* o, float* rgb,
                                int32_t w, int32_t h) {
    (void)aw, (void)ah;
    for (int i = 0; i < w * h; ++i) rgb[i * 3] += ab[0] * o->strength;
    return SRUP_OK;
}

void srup_adapter_info_init(srup_adapter_info* i) {
    const size_t n = layout() >= 13 ? sizeof *i
                     : newest()     ? offsetof(srup_adapter_info, strokes_shown)
                                    : offsetof(srup_adapter_info, form);
    memset(i, 0, n);
    i->size = (uint32_t)n;
}
/* "signal-..." is a signal; "modern", "style", "drawn" (draws the photo anew) and "mono" (that in black and white) in a name are
   the kinds that paint a photo, "upscale" the one that fits its tiles; "grey" was taught with black-and-white photos only. */
srup_status srup_adapter_identify(const wchar_t* path, srup_adapter_info* out) {
    char p[512];
    narrow(path, p, sizeof p);
    const char* n = base_name(p);
    const int signal = strncmp(n, "signal-", 7) == 0;
    if (strstr(n, "bad") || (signal && !newest())) return fail(SRUP_E_UNSUPPORTED_FILE, "not an adapter");
    const int mono = strstr(n, "mono") != NULL, drawn = mono || strstr(n, "drawn");
    out->kind = strstr(n, "upscale") ? SRUP_ADAPTER_UPSCALE
              : drawn || strstr(n, "modern") || strstr(n, "style") || strstr(n, "grey") ? SRUP_ADAPTER_PAINT
              : strstr(n, "tone") ? SRUP_ADAPTER_TONE : strstr(n, "restore") ? SRUP_ADAPTER_RESTORE : SRUP_ADAPTER_COLORIZE;
    if (!signal && !old_color && out->kind != SRUP_ADAPTER_PAINT) return no_old_color();
    if (newest()) out->form = signal ? SRUP_ADAPTER_SIGNAL : SRUP_ADAPTER_LORA;
    const char* small = strstr(n, "-2b."); /* the same signal for the 2B model: another file, the same id */
    out->variant = small ? SRUP_VARIANT_FLASH : SRUP_VARIANT_4B;
    snprintf(out->id, sizeof out->id, "%.*s", small ? (int)(small - n) : (int)strcspn(n, "."), n);
    out->first_long_side = 8, out->numbers[4] = 4, out->numbers[5] = 12;
    if (out->kind == SRUP_ADAPTER_UPSCALE) out->numbers[0] = 3, out->numbers[1] = 0.5f, out->scales = 2 | 4;
    if (out->kind == SRUP_ADAPTER_PAINT) out->numbers[1] = (float)drawn, out->numbers[3] = (float)mono;
    if (newest() && strstr(n, "grey")) out->pass_input = SRUP_PASS_INPUT_GREY;
    return SRUP_OK;
}
srup_status srup_adapter_step_count(const srup_adapter_info* i, int32_t w, int32_t h, srup_tiling t, int32_t* count) {
    (void)i, (void)w, (void)h, (void)t;
    *count = 3;
    return SRUP_OK;
}
srup_status srup_adapter_first_size(const srup_adapter_info* i, int32_t w, int32_t h, int32_t* fw, int32_t* fh) {
    (void)w, (void)h;
    *fw = i->first_long_side, *fh = 6;
    return SRUP_OK;
}
srup_status srup_engine_set_adapter(srup_engine* e, const wchar_t* path, const wchar_t* vae, srup_cancel* c) {
    (void)vae, (void)c;
    if (e->variant != SRUP_VARIANT_4B) return fail(SRUP_E_MISMATCH, "not the 4B model");
    narrow(path, e->adapter, sizeof e->adapter);
    return SRUP_OK;
}
void srup_adapter_run_options_init(srup_adapter_run_options* o) {
    memset(o, 0, sizeof *o);
    o->size = sizeof *o, o->focus_x = o->focus_y = -1;
}
srup_status srup_engine_colorize(srup_engine* e, const float* rgb, int32_t w, int32_t h, const srup_adapter_run_options* o,
                                 float* ab, size_t n, srup_cancel* c) {
    if (!e->adapter[0]) return fail(SRUP_E_NOT_FOUND, "no adapter");
    if (n < (size_t)2 * w * h) return fail(SRUP_E_INVALID_ARGUMENT, "small buffer");
    seen_values[1] = rgb[0];
    for (int i = 1; i <= 3; ++i) {
        if (c && c->requested) return SRUP_CANCELLED;
        if (o->on_step) o->on_step(o->user, i, 3);
    }
    for (size_t k = 0; k < n; ++k) ab[k] = 0.3f;
    return SRUP_OK;
}
srup_status srup_engine_adapter_pass(srup_engine* e, const float* rgb, int32_t w, int32_t h, int32_t grey, float* seen,
                                     float* made, size_t n, srup_cancel* c) {
    (void)w, (void)h, (void)c;
    if (!e->adapter[0]) return fail(SRUP_E_NOT_FOUND, "no adapter");
    seen_values[0] = rgb[0], seen_grey = grey;
    for (size_t k = 0; k < n; ++k) seen[k] = made[k] = 0.5f;
    return SRUP_OK;
}
void srup_restore_curve_init(srup_restore_curve* c) { memset(c, 0, sizeof *c); c->size = sizeof *c; }
srup_status srup_adapter_fields_size(const srup_adapter_info* i, int32_t w, int32_t h, int32_t* fw, int32_t* fh,
                                     int32_t* planes) {
    (void)i;
    *fw = w, *fh = h, *planes = 2;
    return SRUP_OK;
}
srup_status srup_adapter_make_fields(const srup_adapter_info* i, const float* seen, const float* made, int32_t w, int32_t h,
                                     float* fields, size_t n, srup_restore_curve* curve) {
    (void)seen, (void)made, (void)w, (void)h;
    if ((i->kind != SRUP_ADAPTER_TONE) != (curve != NULL)) return fail(SRUP_E_INVALID_ARGUMENT, "curve");
    for (size_t k = 0; k < n; ++k) fields[k] = i->kind == SRUP_ADAPTER_PAINT ? 10 : 0;
    return SRUP_OK;
}
void srup_tone_tint_init(srup_tone_tint* t) { memset(t, 0, sizeof *t); t->size = sizeof *t; }
srup_status srup_tone_measure_tint(const srup_adapter_info* i, const float* rgb, int32_t w, int32_t h, srup_tone_tint* t) {
    (void)i, (void)rgb, (void)w, (void)h;
    t->points = 1;
    return SRUP_OK;
}
void srup_tone_apply_options_init(srup_tone_apply_options* o) {
    memset(o, 0, sizeof *o);
    o->size = sizeof *o, o->highlights = o->shadows = 1;
}
srup_status srup_tone_apply(const float* f, int32_t fw, int32_t fh, const srup_tone_apply_options* o, float* rgb, int32_t w,
                            int32_t h) {
    (void)f, (void)fw, (void)fh;
    if (o->color_from != 4 || o->color_to != 12) return fail(SRUP_E_INVALID_ARGUMENT, "recipe numbers");
    for (int i = 0; i < w * h * 3; ++i) rgb[i] += 0.1f * o->highlights + 0.05f * o->shadows;
    return SRUP_OK;
}
void srup_restore_apply_options_init(srup_restore_apply_options* o) {
    memset(o, 0, sizeof *o);
    o->size = sizeof *o, o->weight = 1;
}
srup_status srup_restore_apply(const float* f, int32_t fw, int32_t fh, const srup_restore_curve* curve,
                               const srup_restore_apply_options* o, float* rgb, int32_t w, int32_t h) {
    (void)f, (void)curve;
    if (fw != 8 || fh != 6) return fail(SRUP_E_INVALID_ARGUMENT, "field size");
    for (int i = 0; i < w * h; ++i) rgb[i * 3 + 2] += 0.2f * o->weight + 0.02f * o->keep_tint;
    return SRUP_OK;
}

/* ---- version 13 ---- */
static float mean(const float* p) { return (p[0] + p[1] + p[2]) / 3; }

srup_status srup_engine_choose_tiling(const srup_engine* e, int32_t w, int32_t h, int32_t scale, srup_tiling asked, srup_tiling* out) {
    (void)w, (void)h, (void)scale;
    *out = e->variant == SRUP_VARIANT_FLASH && asked == SRUP_TILING_AREA ? SRUP_TILING_WHOLE : asked;
    return SRUP_OK;
}
srup_status srup_engine_whole_fits_now(const srup_engine* e, int32_t w, int32_t h, int32_t scale, int32_t* fits) {
    (void)e, (void)w, (void)h, (void)scale;
    *fits = whole_fits;
    return SRUP_OK;
}
srup_status srup_engine_set_upscale_adapter(srup_engine* e, const wchar_t* path, srup_cancel* c) {
    (void)c;
    if (e->variant != SRUP_VARIANT_4B) return fail(SRUP_E_MISMATCH, "not the 4B model");
    narrow(path, e->tiles, sizeof e->tiles);
    return SRUP_OK;
}
void srup_color_hold_init(srup_color_hold* h) { memset(h, 0, sizeof *h); h->size = sizeof *h, h->sigma = 32, h->gain = 1; }
srup_status srup_job_hold_colors(srup_job* j, const srup_color_hold* h) {
    if (h->width != 8 || h->height != 6) return fail(SRUP_E_INVALID_ARGUMENT, "field size");
    notes[j->note].hold = h->ab[0], notes[j->note].sigma = h->sigma, notes[j->note].gain = h->gain;
    return SRUP_OK;
}
/* the mean, with 0.1 more red and as much less blue */
srup_status srup_paint_apply(const srup_adapter_info* i, const float* f, int32_t fw, int32_t fh, const srup_restore_curve* curve, float* rgb,
                             int32_t w, int32_t h) {
    if (i->kind != SRUP_ADAPTER_PAINT || f[0] != 10 || fw != 8 || fh != 6 || !curve) return fail(SRUP_E_INVALID_ARGUMENT, "paint");
    for (int k = 0; k < w * h; ++k) {
        float* p = rgb + k * 3;
        const float m = mean(p);
        p[0] = m + 0.1f, p[1] = m, p[2] = m - 0.1f;
    }
    return SRUP_OK;
}
/* 0.05 lighter, in four steps; gentle after it */
srup_status srup_engine_draw_toned_photo(srup_engine* e, const srup_adapter_info* i, const float* plain, float* rgb, int32_t w, int32_t h,
                                         int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user, srup_cancel* c) {
    if (!strstr(e->tiles, i->id)) return fail(SRUP_E_NOT_FOUND, "the engine does not hold the adapter");
    if (creativity < 0 || creativity > 8 || i->numbers[1] <= 0) return fail(SRUP_E_INVALID_ARGUMENT, "draw");
    for (int k = 0; k < w * h * 3; ++k)
        if (rgb[k] < 0 || rgb[k] > 1 || plain[k] < 0 || plain[k] > 1) return fail(SRUP_E_INVALID_ARGUMENT, "not cut to 0..1");
    seen_values[4] = rgb[0], seen_values[5] = plain[0];
    for (int k = 1; k <= 4; ++k) {
        if (c && c->requested) return SRUP_CANCELLED;
        if (on_step) on_step(user, k, 4);
    }
    for (int k = 0; k < w * h * 3; ++k) rgb[k] += 0.05f;
    *gentle = 1;
    return SRUP_OK;
}
srup_status srup_make_grain(const float* photo, int32_t w, int32_t h, const float* drawn, int32_t dw, int32_t dh, int8_t* grain) {
    (void)dw, (void)dh;
    for (int k = 0; k < w * h; ++k) grain[k] = drawn[k * 3] > photo[k * 3] ? 10 : 0;
    return SRUP_OK;
}
void srup_grain_options_init(srup_grain_options* o) { memset(o, 0, sizeof *o); o->size = sizeof *o; }
srup_status srup_grain_apply(const int8_t* grain, int32_t gw, int32_t gh, const srup_grain_options* o, float* rgb, int32_t w, int32_t h) {
    (void)gw, (void)gh;
    for (int k = 0; k < w * h * 3; ++k) rgb[k] += o->amount * grain[0] / 100.0f;
    return SRUP_OK;
}
void srup_paint_tones_options_init(srup_paint_tones_options* o) { memset(o, 0, sizeof *o); o->size = sizeof *o; }
srup_status srup_paint_tones(const srup_adapter_info* i, const float* f, int32_t fw, int32_t fh, const srup_restore_curve* curve,
                             const srup_paint_tones_options* o, float* rgb, int32_t w, int32_t h) {
    (void)i, (void)f, (void)fw, (void)fh;
    if (!curve || o->painted != 1) return fail(SRUP_E_INVALID_ARGUMENT, "paint tones");
    for (int k = 0; k < w * h * 3; ++k) rgb[k] += 0.04f * o->contrast;
    return SRUP_OK;
}
/* the curve makes it lighter; strength goes from the mean to the pixel */
srup_status srup_contrast_apply(const srup_restore_curve* curve, float contrast, float strength, float* rgb, int32_t w, int32_t h) {
    for (int k = 0; k < w * h; ++k) {
        float* p = rgb + k * 3;
        const float m = mean(p);
        for (int c = 0; c < 3; ++c) p[c] = m + (p[c] - m) * strength + (curve ? 0.08f * contrast : 0);
    }
    return SRUP_OK;
}
srup_status srup_lab_from_rgb(const float* rgb, float* lab, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        const float r = rgb[k * 3], g = rgb[k * 3 + 1], b = rgb[k * 3 + 2];
        lab[k * 3] = g * 100, lab[k * 3 + 1] = (r - g) * 100, lab[k * 3 + 2] = (g - b) * 100;
    }
    return SRUP_OK;
}
srup_status srup_touch_measure_create(const float* rgb, int32_t w, int32_t h, srup_touch_measure** out) {
    (void)rgb, (void)w, (void)h;
    *out = calloc(1, sizeof **out), born(LIVE_LIGHT);
    return SRUP_OK;
}
srup_status srup_touch_measure_destroy(srup_touch_measure* m) { free(m), died(LIVE_LIGHT); return SRUP_OK; }
void srup_touch_tones_init(srup_touch_tones* t) { memset(t, 0, sizeof *t); t->size = sizeof *t; }
/* 0.001 lighter for each unit of brightness */
srup_status srup_touch_tones_apply(const srup_touch_measure* m, const srup_touch_tones* t, float* rgb, int32_t w, int32_t h) {
    if (!m) return fail(SRUP_E_INVALID_ARGUMENT, "no measure");
    for (int k = 0; k < w * h * 3; ++k) rgb[k] += 0.001f * t->brightness;
    return SRUP_OK;
}
void srup_touch_colors_init(srup_touch_colors* c) { memset(c, 0, sizeof *c); c->size = sizeof *c; }
/* saturation from the mean, 0.001 more red for each unit of warmth, and a colour without colour that covers */
srup_status srup_touch_colors_apply(const srup_touch_colors* c, float* rgb, int32_t w, int32_t h) {
    for (int k = 0; k < w * h; ++k) {
        float* p = rgb + k * 3;
        const float m = mean(p), by = (1 + c->saturation / 100) * (c->color ? 1 - c->color[k * 3 + 2] : 1);
        for (int i = 0; i < 3; ++i) p[i] = m + (p[i] - m) * by;
        p[0] += 0.001f * c->warmth;
    }
    return SRUP_OK;
}
srup_status srup_skin_model_load(const wchar_t* path, int32_t device, srup_skin_model** out) {
    (void)path;
    if (device < 0) return fail(SRUP_E_UNSUPPORTED_SETTING, "no CPU");
    *out = calloc(1, sizeof **out), born(LIVE_SKIN);
    return SRUP_OK;
}
void srup_skin_model_destroy(srup_skin_model* m) { free(m), died(LIVE_SKIN); }
srup_status srup_skin_find(srup_skin_model* m, const float* rgb, int32_t w, int32_t h, srup_skin_map** out) {
    (void)m, (void)w, (void)h;
    seen_values[6] = rgb[1];
    *out = calloc(1, sizeof **out), born(LIVE_MAP);
    return SRUP_OK;
}
void srup_skin_map_destroy(srup_skin_map* m) { free(m), died(LIVE_MAP); }
void srup_skin_correction_init(srup_skin_correction* c) { memset(c, 0, sizeof *c); c->size = sizeof *c; }
srup_status srup_skin_measure(const srup_skin_map* m, const float* rgb, int32_t w, int32_t h, int32_t level, srup_skin_correction* out) {
    (void)m, (void)w, (void)h;
    seen_values[7] = rgb[1];
    out->level = level, out->state = SRUP_SKIN_CORRECTED;
    return SRUP_OK;
}
/* 0.01 less red for each level */
srup_status srup_skin_apply(const srup_skin_map* m, const srup_skin_correction* c, float* rgb, int32_t w, int32_t h, int32_t x, int32_t y,
                            int32_t fw, int32_t fh) {
    (void)m, (void)x, (void)y, (void)fw, (void)fh;
    if (c->state != SRUP_SKIN_CORRECTED) return SRUP_OK;
    for (int k = 0; k < w * h; ++k) rgb[k * 3] -= 0.01f * c->level;
    return SRUP_OK;
}

/* ---- versions 14 and 15 ---- */
srup_status srup_card_create(int32_t device, srup_card** out) {
    *out = calloc(1, sizeof **out), (*out)->device = device, born(LIVE_CARD);
    return SRUP_OK;
}
void srup_card_destroy(srup_card* c) { free(c), died(LIVE_CARD); }

void srup_between_init(srup_between* b) { memset(b, 0, sizeof *b); b->size = sizeof *b; }
/* 0.1 darker */
srup_status srup_between_blur(srup_card* card, const srup_between* b, srup_cancel* cancel) {
    (void)cancel;
    if (card_fails && card->device >= 0) return fail(SRUP_E_DEVICE_OUT_OF_MEMORY, "no room");
    if (b->top || b->y || b->rows != 4 * b->height || b->count != b->rows) return fail(SRUP_E_INVALID_ARGUMENT, "rows");
    const int bytes = b->format == SRUP_FORMAT_RGB8;
    if (!bytes && b->format != SRUP_FORMAT_RGB_F32) return fail(SRUP_E_INVALID_ARGUMENT, "format");
    for (size_t k = 0; k < (size_t)b->width * b->height * 48; ++k) {
        const float v = bytes ? ((const uint8_t*)b->first)[k] / 255.0f : ((const float*)b->first)[k];
        b->out[k] = (uint8_t)((v < 0.1f ? 0 : v - 0.1f) * 255 + 0.5f);
    }
    between_seen[0] = card->device, between_seen[1] = !bytes, between_seen[2] = b->photo[0];
    between_seen[3] = bytes ? ((const uint8_t*)b->first)[0] : (int)(((const float*)b->first)[0] * 255 + 0.5f);
    return SRUP_OK;
}

srup_status srup_job_tile_pixels(const srup_job* j, int32_t index, srup_pixel_format f, void* pixels, size_t stride) {
    if (index < 0 || index >= j->tiles || !j->done[index]) return fail(SRUP_E_TILES_MISSING, "a tile is missing");
    if (f != SRUP_FORMAT_RGB_F32) return fail(SRUP_E_INVALID_ARGUMENT, "format");
    srup_grid g = {.size = sizeof g};
    srup_grid_compute_ex(j->w, j->h, j->scale, 0.1, j->tiling, &g);
    srup_tile_info t = {.size = sizeof t};
    srup_grid_tile(&g, index, 0, &t);
    srup_blend_options o = {.size = sizeof o, .region = t.output, .mode = SRUP_BLEND_PARTIAL, .format = f, .pixels = pixels, .stride = stride};
    return srup_job_blend(j, &o, NULL);
}
srup_status srup_job_share_tile(const srup_job* j, int32_t index, srup_tile** out) {
    if (index < 0 || index >= j->tiles || !j->done[index]) return fail(SRUP_E_TILES_MISSING, "a tile is missing");
    *out = calloc(1, sizeof **out), born(LIVE_TILE);
    **out = (srup_tile){index, j->w, j->h, j->scale};
    return SRUP_OK;
}
srup_status srup_job_take_tile(srup_job* j, int32_t index, const srup_tile* t) {
    if (t->index != index || t->w != j->w || t->h != j->h || t->scale != j->scale) return fail(SRUP_E_MISMATCH, "another tile");
    j->done[index] = 1;
    return SRUP_OK;
}
srup_status srup_tile_destroy(srup_tile* t) { free(t), died(LIVE_TILE); return SRUP_OK; }

srup_status srup_soft_blur(srup_card* c, const float* rgb, int32_t w, int32_t h, int64_t stride, int32_t unit, float* blur, size_t count) {
    (void)c, (void)rgb, (void)stride;
    if (w % (2 * unit) || h % (2 * unit) || count != (size_t)(w / (2 * unit)) * (h / (2 * unit))) return fail(SRUP_E_INVALID_ARGUMENT, "cells");
    for (size_t k = 0; k < count; ++k) blur[k] = photo_blur;
    return SRUP_OK;
}
void srup_soft_seen_init(srup_soft_seen* s) { memset(s, 0, sizeof *s); s->size = sizeof *s; }
/* the 4x result is twice as sharp everywhere */
srup_status srup_soft_compare(srup_card* c, const float* twice, int64_t twice_stride, const float* large, int64_t large_stride, int32_t w, int32_t h,
                              srup_soft_seen* out) {
    (void)c, (void)twice, (void)twice_stride;
    if (w % 4 || h % 4) return fail(SRUP_E_INVALID_ARGUMENT, "cells");
    for (int k = 0; k < w / 4 * (h / 4); ++k) {
        out->mask[k] = 1, out->blur_twice[k] = 1.0f, out->blur_large[k] = 0.5f, out->detail[k] = 3;
        const float* p = large + (int64_t)(k / (w / 4)) * 8 * (large_stride ? large_stride : 6 * w) + k % (w / 4) * 24;
        for (int i = 0; i < 3; ++i) out->means[k * 3 + i] = p[i];
    }
    out->grain = 1;
    return SRUP_OK;
}
void srup_soft_layer_init(srup_soft_layer* l) { memset(l, 0, sizeof *l); l->size = sizeof *l; }
/* the nearest pixel of the 2x result, a tenth darker, so far as the cell says */
srup_status srup_soft_apply(srup_card* c, const srup_soft_layer* l, float* rgb, int32_t w, int32_t h, int64_t stride, int32_t x, int32_t y) {
    (void)c;
    if (soft_fails) return fail(SRUP_E_DEVICE_OUT_OF_MEMORY, "no room for it");
    for (int v = y; v < y + h; ++v)
        for (int u = x; u < x + w; ++u) {
            const int cx = u / 8 - l->cell_x, cy = v / 8 - l->cell_y, px = u / 2 - l->x, py = v / 2 - l->y;
            if (cx < 0 || cy < 0 || cx >= l->cells_wide || cy >= l->cells_high || px < 0 || py < 0 || px >= l->width || py >= l->height)
                return fail(SRUP_E_INVALID_ARGUMENT, "the layer does not cover the piece");
            const float m = l->mask[cy * (l->cell_stride ? l->cell_stride : l->cells_wide) + cx];
            if (m < 0.004f) continue;
            float* p = rgb + (v - y) * (stride ? stride : 3 * w) + (u - x) * 3;
            const float* q = l->twice + py * (l->stride ? l->stride : 3 * l->width) + px * 3;
            for (int k = 0; k < 3; ++k) p[k] += m * (q[k] * 0.9f - p[k]);
            ++soft_laid;
        }
    return SRUP_OK;
}
