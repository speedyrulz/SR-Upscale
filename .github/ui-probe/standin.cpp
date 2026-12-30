// UI probe: an engine DLL without a GPU. All that needs none is forwarded to the real engine (exports made by
// standin.py); the calls that need one are answered here: one made-up card, a model that "loads" in a second, tiles that take
// STANDIN_MS each and show a pattern.
#define SRUP_BUILDING_DLL
#include <srup.h>
#include <windows.h>
#include <cstring>
#include <string>
#include <vector>
struct srup_engine { std::wstring model, vae; srup_vae_precision precision; int8_t closing = 0; };
static HMODULE Real() { static HMODULE m = GetModuleHandleW(L"srupengine_real.dll"); return m; }
template <class F> static F* Fn(char const* n) { return reinterpret_cast<F*>(GetProcAddress(Real(), n)); }
#define REAL(n) Fn<decltype(n)>(#n)
static int Ms() { char b[16]{}; return GetEnvironmentVariableA("STANDIN_MS", b, 16) ? atoi(b) : 3000; }
extern "C" {
srup_status srup_device_count(int32_t* c) { *c = 1; return SRUP_OK; }
srup_status srup_device_get_info(int32_t i, srup_device_info* o) {
    if (i) return SRUP_E_NO_DEVICE;
    uint32_t s = o->size; memset(o, 0, s); o->size = s; strcpy_s(o->name, "Stand-in GPU"); o->cc_major = 8; o->cc_minor = 9; o->total_bytes = 24ull << 30; o->supported = 1; o->uuid[0] = 7;
    return SRUP_OK;
}
srup_status srup_engine_load(const srup_engine_options* o, srup_cancel* c, srup_engine** out) {
    for (int i = 0; i < 20; ++i) { if (c && REAL(srup_cancel_requested)(c)) return SRUP_CANCELLED; Sleep(50); }
    *out = new srup_engine{o->transformer_path, o->vae_path, o->vae_precision}; return SRUP_OK;
}
srup_status srup_engine_destroy(srup_engine* e) { delete e; return SRUP_OK; }
srup_status srup_device_release(int32_t) { return SRUP_OK; }
srup_status srup_skin_model_load(const wchar_t*, int32_t, srup_skin_model** out) { *out = nullptr; return SRUP_E_NO_DEVICE; } // it needs a card: an error, as on one that fails
srup_status srup_engine_trim(srup_engine*) { return SRUP_OK; }
srup_status srup_engine_reset_peak(srup_engine*) { return SRUP_OK; }
srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* t, srup_file_info* v) {
    if (t) REAL(srup_identify_file)(e->model.c_str(), t);
    if (v) REAL(srup_identify_file)(e->vae.c_str(), v);
    return SRUP_OK;
}
srup_status srup_engine_get_vae_precision(const srup_engine* e, srup_vae_precision* o) { *o = e->precision; return SRUP_OK; }
srup_status srup_engine_get_memory(const srup_engine*, srup_engine_memory* o) {
    o->weights = o->held = 4ull << 30; o->scratch = 1ull << 30; o->peak = 5ull << 30; o->device_free = 18ull << 30; o->device_total = 24ull << 30; return SRUP_OK;
}
srup_status srup_engine_get_device_count(const srup_engine*, int32_t* c) { *c = 1; return SRUP_OK; }
srup_status srup_engine_get_device_memory(const srup_engine* e, int32_t, int32_t* d, srup_engine_memory* o) { if (d) *d = 0; return srup_engine_get_memory(e, o); }
srup_status srup_engine_choose_tiling(const srup_engine*, int32_t, int32_t, int32_t, srup_tiling r, srup_tiling* o) { *o = r; return SRUP_OK; }
srup_status srup_engine_whole_fits_now(const srup_engine*, int32_t, int32_t, int32_t, int32_t* f) { *f = 1; return SRUP_OK; }
srup_status srup_engine_run(srup_engine* e, srup_job* job, const srup_run_options* o, srup_cancel* c) {
    srup_grid g{sizeof(g)}; REAL(srup_job_get_grid)(job, &g);
    if (REAL(srup_job_tiles_done)(job) >= g.tile_count) return SRUP_OK;
    static int made = 0; char lost[16]{}; // STANDIN_LOST_AFTER: the card is lost in the picture after so many
    if (GetEnvironmentVariableA("STANDIN_LOST_AFTER", lost, 16) && made++ >= atoi(lost)) { Sleep(Ms()); return SRUP_E_DEVICE_LOST; }
    for (int i = 0; i < Ms() * g.tile_count; i += 20) { if (c && REAL(srup_cancel_requested)(c)) return SRUP_CANCELLED; Sleep(20); }
    srup_file_info t{sizeof(t)}, v{sizeof(v)};
    REAL(srup_identify_file)(e->model.c_str(), &t); REAL(srup_identify_file)(e->vae.c_str(), &v);
    srup_job_settings js{sizeof(js)}; REAL(srup_job_get_settings)(job, &js);
    float ts[9]{}; int32_t n = 0; REAL(srup_get_timesteps)(nullptr, js.scale, ts, 9, &n);
    srup_layer_source s{sizeof(s)}; REAL(srup_layer_source_init)(&s);
    s.transformer = &t; s.vae = &v; s.transformer_name = "standin.safetensors"; s.vae_name = "vae.safetensors"; s.vae_precision = e->precision; s.int8_path = 1;
    s.timestep = js.timestep > 0 ? js.timestep : ts[js.creativity]; s.attention = "flash2";
    std::vector<uint16_t> px(size_t(g.output_width) * g.output_height * 3);
    for (int y = 0; y < g.output_height; ++y) for (int x = 0; x < g.output_width; ++x) {
        uint16_t* p = &px[(size_t(y) * g.output_width + x) * 3]; int const k = ((x / 16) ^ (y / 16)) & 1;
        p[0] = uint16_t((k ? 240 : 200) << 8); p[1] = uint16_t((k ? 240 : 205) << 8); p[2] = uint16_t((k ? 235 : 210) << 8);
    }
    srup_status const st = REAL(srup_job_import_layer)(job, &s, px.data(), size_t(g.output_width) * 6, 0, c);
    if (st != SRUP_OK) return st;
    if (o && o->on_tile) for (int32_t i = 0; i < g.tile_count; ++i) { srup_tile_result r{sizeof(r)}; r.index = i; r.visible = {0, 0, g.output_width, g.output_height}; o->on_tile(o->user, job, &r); }
    return SRUP_OK;
}
}
BOOL WINAPI DllMain(HINSTANCE, DWORD, void*) { return TRUE; }
