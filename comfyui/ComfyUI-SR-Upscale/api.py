"""ctypes mirror of include/srup.h (API versions 7 to 9, 11 to 16, 1011 and 1013 to 1016): only what the nodes use.

srup_device_release is deliberately not bound: it calls cudaDeviceReset, which would destroy PyTorch's CUDA context.
"""
import ctypes as C
import os
import threading

# Later versions add fields at the end of structs. Those must be here: the engine's _init functions write the whole struct.
# An older engine leaves them 0 and does not read them. 7 is SR Upscale 0.4.0, 11 is 0.4.1, 12 is 0.4.2, 13 is 0.5.0,
# 14 is 0.5.1 (new functions only), 15 is 0.5.2, 16 is 0.5.3. 9 is this fork's SR Upscale 0.5.0, with the structs of 8.
# 1000 + n is this fork's build (0.6.0 and later) of the original author's interface n, with srup_job_import_layer: the structs of n.
# A new version goes here once the structs below have its fields; until then the nodes refuse it.
API_VERSIONS = 7, 8, 9, 11, 12, 13, 14, 15, 16, 1011, 1013, 1014, 1015, 1016
AREA_VERSION = 11  # from here on tiles fitted by area are the default, with _OVERLAP_AREA (engine.py)
NEW_VERSION = 13  # from here on there are the functions of _NEW_FUNCTIONS
SOFT_VERSION = 14  # and those of _SOFT_FUNCTIONS
FINER_VERSION = 15  # and those of _FINER_FUNCTIONS

OK, CANCELLED, E_DEVICE_OUT_OF_MEMORY, E_DEVICE_LOST = 0, 1, 14, 16
FILE_TRANSFORMER, FILE_VAE = 1, 2
VAE_TAEF1 = 3
VARIANT_4B = 1
VARIANT_FLASH = 2
ADAPTER_COLORIZE, ADAPTER_TONE, ADAPTER_RESTORE, ADAPTER_PAINT, ADAPTER_UPSCALE = 0, 1, 2, 4, 5
PASS_INPUT_GREY, PASS_INPUT_OWN = 1, 2  # srup_adapter_info.pass_input; 0: either
FORM_SIGNAL = 1  # srup_adapter_info.form; 0 is a LoRA
FORMAT_RGB8, FORMAT_RGB_F32 = 1, 3
ATTENTION = {"flash2": 1, "mea": 2, "int8": 3}
VAE_PRECISION = {"fp16": 0, "bf16": 1}
INT8_PATH = {"fused": 0, "dequantized": 2}  # 0 is the default: fused
TILING_FITTED, TILING_GRID1024, TILING_WHOLE, TILING_AREA = 0, 1, 2, 3
SKIN_LEVEL = {"off": 0, "auto": 1, "low": 2, "medium": 3, "high": 4}
BLEND_FINAL = 0
LAYER_MODEL, LAYER_BICUBIC, LAYER_GRAIN = 0, 1, 2
BLEND_PARTIAL = 1


class SRUpError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class Cancelled(SRUpError):
    def __init__(self, message="cancelled", status=CANCELLED):
        super().__init__(message, status)


i32, u32, u64, i64 = C.c_int32, C.c_uint32, C.c_uint64, C.c_int64
f32, f64, ptr, size_t = C.c_float, C.c_double, C.c_void_p, C.c_size_t
char_p, wchar_p, FP = C.c_char_p, C.c_wchar_p, C.POINTER(C.c_float)
P = C.POINTER

PROGRESS_FN = C.CFUNCTYPE(None, ptr, f64)
TILE_FN = C.CFUNCTYPE(None, ptr, ptr, ptr)  # user, job, tile result
STEP_FN = C.CFUNCTYPE(None, ptr, i32, i32)


def _struct(name, *fields):
    """A struct named as in the header; `name:type` pairs in the header's order."""
    return type(name, (C.Structure,), {"_fields_": list(fields)})


srup_rect = _struct("srup_rect", ("x", i32), ("y", i32), ("width", i32), ("height", i32))
srup_file_info = _struct(
    "srup_file_info", ("size", u32), ("kind", i32), ("generation", i32), ("precision", i32), ("vae_layout", i32),
    ("scales", u32), ("file_bytes", u64), ("device_bytes", u64), ("device_bytes_dequant", u64),
    ("fingerprint", C.c_char * 72), ("reason", C.c_char * 256), ("variant", i32))
srup_grid = _struct(
    "srup_grid", ("size", u32), ("width", i32), ("height", i32), ("scale", i32), ("overlap", f64), ("tile", i32),
    ("input_tile", i32), ("stride", i32), ("padded_width", i32), ("padded_height", i32), ("output_width", i32),
    ("output_height", i32), ("rows", i32), ("cols", i32), ("tile_count", i32), ("tile_width", i32),
    ("tile_height", i32), ("tiling", i32), ("tile_pixels", i64),
    ("shrink", i32))  # version 15
srup_device_info = _struct(
    "srup_device_info", ("size", u32), ("index", i32), ("name", C.c_char * 256), ("cc_major", i32),
    ("cc_minor", i32), ("total_bytes", u64), ("luid", C.c_uint8 * 8), ("supported", i32), ("uuid", C.c_uint8 * 16))
srup_job_settings = _struct(
    "srup_job_settings", ("size", u32), ("scale", i32), ("creativity", i32), ("timestep", f32), ("overlap", f64),
    ("attention", i32), ("exact_input", i32), ("seed", i64), ("tiling", i32), ("upscale_adapter", C.c_char * 64),
    ("gentle", i32),  # version 12
    ("own_tones", i32))  # version 13
srup_blend_options = _struct(
    "srup_blend_options", ("size", u32), ("region", srup_rect), ("mode", i32), ("layer", i32), ("format", i32),
    ("pixels", ptr), ("stride", size_t), ("coverage", ptr), ("coverage_stride", size_t),
    ("card", ptr))  # version 16
srup_engine_options = _struct(
    "srup_engine_options", ("size", u32), ("transformer_path", wchar_p), ("vae_path", wchar_p), ("device", i32),
    ("int8", i32), ("progress", PROGRESS_FN), ("progress_user", ptr), ("devices", P(i32)), ("device_count", i32),
    ("vae_precision", i32))
srup_run_options = _struct(
    "srup_run_options", ("size", u32), ("tiles", P(i32)), ("tile_count", i32), ("next_tile", ptr),
    ("on_tile", TILE_FN), ("user", ptr), ("tile_pipeline", i32))
srup_color_transform = _struct(
    "srup_color_transform", ("size", u32), ("curve", (f32 * 40) * 3), ("dmax", f32), ("matrix", f32 * 9),
    ("offset", f32 * 3), ("change", f32), ("residual", f32), ("auto_weight", f32), ("chroma_out", f32),
    ("white", f32), ("tone_shift", f32), ("auto_score", f32))
srup_color_apply_options = _struct("srup_color_apply_options", ("size", u32), ("weight", f32), ("keep_tint", f32))
srup_colorize_options = _struct(
    "srup_colorize_options", ("size", u32), ("input_size", i32), ("tone", f32), ("local", i32), ("local_batch", i32))
srup_colorize_apply_options = _struct(
    "srup_colorize_apply_options", ("size", u32), ("strength", f32), ("x", i32), ("y", i32), ("full_width", i32),
    ("full_height", i32), ("curve", ptr), ("contrast", f32))
srup_adapter_info = _struct(
    "srup_adapter_info", ("size", u32), ("recipe_version", i32), ("id", C.c_char * 64), ("name", C.c_char * 128),
    ("description", C.c_char * 512), ("recipe", C.c_char * 64), ("base_model", C.c_char * 128),
    ("weight_bytes", u64), ("first_long_side", i32), ("tile_side", i32), ("tile_overlap", i32),
    ("min_long_side", i32), ("kind", i32), ("numbers", f32 * 8), ("form", i32), ("scales", u32), ("variant", i32),
    ("pass_input", i32), ("strokes_shown", f32))  # strokes_shown: version 13
srup_adapter_run_options = _struct(
    "srup_adapter_run_options", ("size", u32), ("tiling", i32), ("on_step", STEP_FN), ("user", ptr),
    ("focus_x", i32), ("focus_y", i32), ("on_colors", ptr), ("progress", ptr),
    ("first_ab", ptr), ("first_width", i32), ("first_height", i32))
srup_restore_curve = _struct("srup_restore_curve", ("size", u32), ("points", i32), ("x", f32 * 131), ("y", f32 * 131))
srup_tone_tint = _struct("srup_tone_tint", ("size", u32), ("points", i32), ("x", f32 * 33), ("a", f32 * 33),
                         ("b", f32 * 33))
srup_tone_apply_options = _struct(
    "srup_tone_apply_options", ("size", u32), ("highlights", f32), ("shadows", f32), ("tint", P(srup_tone_tint)),
    ("x", i32), ("y", i32), ("full_width", i32), ("full_height", i32), ("color_from", f32), ("color_to", f32))
srup_restore_apply_options = _struct(
    "srup_restore_apply_options", ("size", u32), ("weight", f32), ("keep_tint", f32), ("x", i32), ("y", i32),
    ("full_width", i32), ("full_height", i32))
# The rest is of interface 13 (NEW_VERSION).
srup_color_hold = _struct(
    "srup_color_hold", ("size", u32), ("ab", FP), ("width", i32), ("height", i32), ("sigma", f32), ("gain", f32))
srup_grain_options = _struct(
    "srup_grain_options", ("size", u32), ("amount", f32), ("x", i32), ("y", i32), ("full_width", i32),
    ("full_height", i32))
srup_paint_tones_options = _struct(
    "srup_paint_tones_options", ("size", u32), ("contrast", f32), ("painted", i32), ("x", i32), ("y", i32),
    ("full_width", i32), ("full_height", i32))
srup_touch_tones = _struct(
    "srup_touch_tones", ("size", u32), ("auto_levels", i32), ("brightness", f32), ("contrast", f32),
    ("highlights", f32), ("shadows", f32), ("x", i32), ("y", i32), ("full_width", i32), ("full_height", i32))
srup_touch_colors = _struct(
    "srup_touch_colors", ("size", u32), ("warmth", f32), ("tint", f32), ("color", FP), ("light", FP), ("stride", i32),
    ("layer_stride", i32), ("saturation", f32), ("vibrance", f32))
srup_skin_correction = _struct(
    "srup_skin_correction", ("size", u32), ("level", i32), ("state", i32), ("pixels", i32), ("lightness", f32),
    ("hue", f32), ("chroma", f32), ("factor", f32))
srup_tile_info = _struct(
    "srup_tile_info", ("size", u32), ("index", i32), ("row", i32), ("col", i32), ("input", srup_rect), ("output", srup_rect),
    ("visible", srup_rect), ("border", u32), ("seed", u64))
# Of interface 14 (SOFT_VERSION):
srup_soft_seen = _struct(
    "srup_soft_seen", ("size", u32), ("mask", FP), ("blur_twice", FP), ("blur_large", FP), ("detail", FP), ("means", FP),
    ("grain", f32))
srup_soft_layer = _struct(
    "srup_soft_layer", ("size", u32), ("twice", FP), ("x", i32), ("y", i32), ("width", i32), ("height", i32), ("stride", i64),
    ("full_width", i32), ("full_height", i32), ("mask", FP), ("grain", FP), ("tone", FP), ("cell_x", i32), ("cell_y", i32),
    ("cells_wide", i32), ("cells_high", i32), ("cell_stride", i64), ("seed", u32))
# And of 15 (FINER_VERSION):
srup_between = _struct(
    "srup_between", ("size", u32), ("photo", ptr), ("width", i32), ("height", i32), ("first", ptr), ("format", i32),
    ("top", i32), ("rows", i32), ("y", i32), ("count", i32), ("out", ptr), ("map", FP), ("most_bytes", u64))

STRUCTS = [v for k, v in list(globals().items()) if k.startswith("srup_")]

_OUT = P(ptr)  # an opaque handle returned through a pointer

# name: (restype, argtypes); status and enum results are int
_FUNCTIONS = {
    "srup_last_error_message": (char_p, []),
    "srup_last_error_memory": (None, [P(u64), P(u64)]),
    "srup_cancel_create": (i32, [_OUT]),
    "srup_cancel_request": (None, [ptr]),
    "srup_cancel_requested": (i32, [ptr]),
    "srup_cancel_destroy": (None, [ptr]),
    "srup_file_info_init": (None, [P(srup_file_info)]),
    "srup_identify_file": (i32, [wchar_p, P(srup_file_info)]),
    "srup_get_timesteps": (i32, [wchar_p, i32, FP, i32, P(i32)]),
    "srup_grid_compute_ex": (i32, [i32, i32, i32, f64, i32, P(srup_grid)]),
    "srup_device_count": (i32, [P(i32)]),
    "srup_device_get_info": (i32, [i32, P(srup_device_info)]),
    "srup_image_from_pixels": (i32, [i32, i32, i32, ptr, size_t, _OUT]),
    "srup_image_destroy": (None, [ptr]),
    "srup_job_settings_init": (None, [P(srup_job_settings)]),
    "srup_job_create": (i32, [ptr, P(srup_job_settings), _OUT]),
    "srup_job_destroy": (i32, [ptr]),
    "srup_blend_options_init": (None, [P(srup_blend_options)]),
    "srup_job_blend": (i32, [ptr, P(srup_blend_options), ptr]),
    "srup_engine_options_init": (None, [P(srup_engine_options)]),
    "srup_engine_load": (i32, [P(srup_engine_options), ptr, _OUT]),
    "srup_engine_destroy": (i32, [ptr]),
    "srup_engine_get_file_info": (i32, [ptr, P(srup_file_info), P(srup_file_info)]),
    "srup_run_options_init": (None, [P(srup_run_options)]),
    "srup_engine_run": (i32, [ptr, ptr, P(srup_run_options), ptr]),
    "srup_color_model_load": (i32, [wchar_p, i32, _OUT]),
    "srup_color_model_destroy": (None, [ptr]),
    "srup_color_transform_init": (None, [P(srup_color_transform)]),
    "srup_color_predict": (i32, [ptr, ptr, P(srup_color_transform)]),
    "srup_color_apply_options_init": (None, [P(srup_color_apply_options)]),
    "srup_color_apply": (i32, [P(srup_color_transform), P(srup_color_apply_options), FP, size_t]),
    "srup_colorize_model_load": (i32, [wchar_p, i32, _OUT]),
    "srup_colorize_model_destroy": (None, [ptr]),
    "srup_colorize_options_init": (None, [P(srup_colorize_options)]),
    "srup_colorize_chroma_size": (i32, [ptr, ptr, P(srup_colorize_options), P(i32), P(i32)]),
    "srup_colorize_predict": (i32, [ptr, ptr, P(srup_colorize_options), FP, size_t]),
    "srup_colorize_apply_options_init": (None, [P(srup_colorize_apply_options)]),
    "srup_colorize_apply": (i32, [FP, i32, i32, P(srup_colorize_apply_options), FP, i32, i32]),
    "srup_adapter_progress_create": (i32, [_OUT]),
    "srup_adapter_progress_destroy": (None, [ptr]),
    "srup_adapter_info_init": (None, [P(srup_adapter_info)]),
    "srup_adapter_identify": (i32, [wchar_p, P(srup_adapter_info)]),
    "srup_adapter_step_count": (i32, [P(srup_adapter_info), i32, i32, i32, P(i32)]),
    "srup_adapter_first_size": (i32, [P(srup_adapter_info), i32, i32, P(i32), P(i32)]),
    "srup_engine_set_adapter": (i32, [ptr, wchar_p, wchar_p, ptr]),
    "srup_adapter_run_options_init": (None, [P(srup_adapter_run_options)]),
    "srup_engine_colorize": (i32, [ptr, FP, i32, i32, P(srup_adapter_run_options), FP, size_t, ptr]),
    "srup_engine_adapter_pass": (i32, [ptr, FP, i32, i32, i32, FP, FP, size_t, ptr]),
    "srup_restore_curve_init": (None, [P(srup_restore_curve)]),
    "srup_adapter_fields_size": (i32, [P(srup_adapter_info), i32, i32, P(i32), P(i32), P(i32)]),
    "srup_adapter_make_fields": (i32, [P(srup_adapter_info), FP, FP, i32, i32, FP, size_t, P(srup_restore_curve)]),
    "srup_tone_tint_init": (None, [P(srup_tone_tint)]),
    "srup_tone_measure_tint": (i32, [P(srup_adapter_info), FP, i32, i32, P(srup_tone_tint)]),
    "srup_tone_apply_options_init": (None, [P(srup_tone_apply_options)]),
    "srup_tone_apply": (i32, [FP, i32, i32, P(srup_tone_apply_options), FP, i32, i32]),
    "srup_restore_apply_options_init": (None, [P(srup_restore_apply_options)]),
    "srup_restore_apply": (i32, [FP, i32, i32, P(srup_restore_curve), P(srup_restore_apply_options), FP, i32, i32]),
}

# Only bound for engines that have them (NEW_VERSION).
_INFO, _CURVE = P(srup_adapter_info), P(srup_restore_curve)
_NEW_FUNCTIONS = {
    "srup_grid_tile": (i32, [P(srup_grid), i32, i64, P(srup_tile_info)]),
    "srup_color_hold_init": (None, [P(srup_color_hold)]),
    "srup_job_hold_colors": (i32, [ptr, P(srup_color_hold)]),
    "srup_engine_choose_tiling": (i32, [ptr, i32, i32, i32, i32, P(i32)]),
    "srup_engine_whole_fits_now": (i32, [ptr, i32, i32, i32, P(i32)]),
    "srup_engine_set_upscale_adapter": (i32, [ptr, wchar_p, ptr]),
    "srup_paint_apply": (i32, [_INFO, FP, i32, i32, _CURVE, FP, i32, i32]),
    "srup_engine_draw_toned_photo": (i32, [ptr, _INFO, FP, FP, i32, i32, i32, P(i32), STEP_FN, ptr, ptr]),
    "srup_make_grain": (i32, [FP, i32, i32, FP, i32, i32, P(C.c_int8)]),
    "srup_grain_options_init": (None, [P(srup_grain_options)]),
    "srup_grain_apply": (i32, [P(C.c_int8), i32, i32, P(srup_grain_options), FP, i32, i32]),
    "srup_paint_tones_options_init": (None, [P(srup_paint_tones_options)]),
    "srup_paint_tones": (i32, [_INFO, FP, i32, i32, _CURVE, P(srup_paint_tones_options), FP, i32, i32]),
    "srup_contrast_apply": (i32, [_CURVE, f32, f32, FP, i32, i32]),
    "srup_lab_from_rgb": (i32, [FP, FP, size_t]),
    "srup_touch_measure_create": (i32, [FP, i32, i32, _OUT]),
    "srup_touch_measure_destroy": (i32, [ptr]),
    "srup_touch_tones_init": (None, [P(srup_touch_tones)]),
    "srup_touch_tones_apply": (i32, [ptr, P(srup_touch_tones), FP, i32, i32]),
    "srup_touch_colors_init": (None, [P(srup_touch_colors)]),
    "srup_touch_colors_apply": (i32, [P(srup_touch_colors), FP, i32, i32]),
    "srup_skin_model_load": (i32, [wchar_p, i32, _OUT]),
    "srup_skin_model_destroy": (None, [ptr]),
    "srup_skin_find": (i32, [ptr, FP, i32, i32, _OUT]),
    "srup_skin_map_destroy": (None, [ptr]),
    "srup_skin_correction_init": (None, [P(srup_skin_correction)]),
    "srup_skin_measure": (i32, [ptr, FP, i32, i32, i32, P(srup_skin_correction)]),
    "srup_skin_apply": (i32, [ptr, P(srup_skin_correction), FP, i32, i32, i32, i32, i32, i32]),
}

_SOFT_FUNCTIONS = {
    "srup_job_tile_pixels": (i32, [ptr, i32, i32, ptr, size_t]),
    "srup_job_share_tile": (i32, [ptr, i32, _OUT]),
    "srup_job_take_tile": (i32, [ptr, i32, ptr]),
    "srup_tile_destroy": (None, [ptr]),
    "srup_card_create": (i32, [i32, _OUT]),
    "srup_card_destroy": (None, [ptr]),
    "srup_soft_blur": (i32, [ptr, FP, i32, i32, i64, i32, FP, size_t]),
    "srup_soft_seen_init": (None, [P(srup_soft_seen)]),
    "srup_soft_compare": (i32, [ptr, FP, i64, FP, i64, i32, i32, P(srup_soft_seen)]),
    "srup_soft_layer_init": (None, [P(srup_soft_layer)]),
    "srup_soft_apply": (i32, [ptr, P(srup_soft_layer), FP, i32, i32, i64, i32, i32]),
}
_FINER_FUNCTIONS = {
    "srup_job_create_finer": (i32, [ptr, P(srup_job_settings), i32, i32, i32, _OUT]),
    "srup_grid_compute_finer": (i32, [i32, i32, i32, f64, P(srup_grid)]),
    "srup_between_init": (None, [P(srup_between)]),
    "srup_between_blur": (i32, [ptr, P(srup_between), ptr]),
}


def interface_of(version):
    """The original author's interface that an API version has: 13 of 1013. This fork's 9 has the structs of 8."""
    return version - 1000 if version >= 1000 else 8 if version == 9 else version


class Api:
    def __init__(self, dll, path):
        self.dll = dll
        # Checked first: an older library lacks some of the functions bound below.
        dll.srup_api_version.restype, dll.srup_api_version.argtypes = u32, []
        version = dll.srup_api_version()
        if version not in API_VERSIONS:
            raise SRUpError(f"{path} has engine API version {version}; these nodes need version "
                            f"{' or '.join(map(str, API_VERSIONS))}. Update SR Upscale or the nodes.")
        interface = interface_of(version)
        self.new, self.soft, self.finer = (interface >= v for v in (NEW_VERSION, SOFT_VERSION, FINER_VERSION))
        functions = dict(_FUNCTIONS)
        for there, more in ((self.new, _NEW_FUNCTIONS), (self.soft, _SOFT_FUNCTIONS), (self.finer, _FINER_FUNCTIONS)):
            functions.update(more if there else {})
        for name, (restype, argtypes) in functions.items():
            function = getattr(dll, name)
            function.restype, function.argtypes = restype, argtypes
            setattr(self, name, function)
        self.area_tiles = version >= AREA_VERSION
        # Whether the earlier color methods are in this build (DDColor and the LoRA adapters for colors and tones). A build
        # without them exports the same functions, and they refuse: this one needs no GPU and no file.
        progress = ptr()
        self.old_color = self.srup_adapter_progress_create(C.byref(progress)) == OK
        if self.old_color:
            self.srup_adapter_progress_destroy(progress)

    def need_new(self, what):
        if not self.new:
            raise SRUpError(f"{what} needs a newer SR Upscale: an engine of API version {NEW_VERSION} or later "
                            "(this fork's 0.6.0, the original author's 0.5.0).")

    def need_finer(self, what):
        if not self.finer:
            raise SRUpError(f"{what} needs a newer SR Upscale: an engine of API version {FINER_VERSION} or later "
                            "(the original author's 0.5.2, or this fork's version with it).")

    def check(self, status, what):
        """Call directly after the engine call, on its thread: the message is per thread and short-lived."""
        if status == OK:
            return
        if status == CANCELLED:
            raise Cancelled()
        message = (self.srup_last_error_message() or b"").decode("utf-8", "replace") or f"status {status}"
        if status == E_DEVICE_OUT_OF_MEMORY:
            needed, free = u64(), u64()
            self.srup_last_error_memory(C.byref(needed), C.byref(free))
            message += f" (needs {needed.value / 2**30:.2f} GiB, {free.value / 2**30:.2f} GiB free)"
        elif status == E_DEVICE_LOST:
            message += ". The graphics card stopped responding: restart ComfyUI."
        raise SRUpError(f"{what}: {message}", status)


_loaded = {}
_load_lock = threading.Lock()


def load(dll_path):
    path = os.path.abspath(os.fspath(dll_path))
    with _load_lock:
        if path not in _loaded:
            try:
                # Its own folder and the system's only, so another program's DLLs on PATH are not picked up.
                dll = C.CDLL(path, winmode=0x100 | 0x1000)
            except OSError as e:
                raise SRUpError(f"cannot load {path}: {e}") from e
            _loaded[path] = Api(dll, path)
        return _loaded[path]
