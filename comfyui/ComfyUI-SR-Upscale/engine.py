"""The one engine of the process and the app's order of steps around an upscale."""
import atexit
import contextvars
import ctypes as C
import functools
import logging
import math
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import api, catalog, ops
from .api import Cancelled, SRUpError, FP

_OVERLAP = 0.25  # fitted tiles
_OVERLAP_AREA = 0.10  # tiles fitted by area (engine 11 and later)
_BW_RESIDUE_MAX = 2.0  # src/app/Grey.h: at or below, black-and-white
_BW_BAND_MAX = 2.75  # and for a signal by the first measure too: else a faded colour photo
_COLORIZE_ALL, _COLORIZE_NONE = 2.0, 2.6  # src/app/Colorize.h
_MONOCHROME_RESIDUAL = 1.0  # src/app/ColorRestore.h


@dataclass(frozen=True)
class ModelConfig:
    app: str
    transformer: str
    vae: str
    official_vae: str | None  # for adapters when `vae` is TAEF1
    devices: tuple
    attention: str  # "flash2" | "mea" | "int8"
    vae_precision: str  # "fp16" | "bf16"
    keep_loaded: bool


@dataclass(frozen=True)
class Tones:
    adapter: str
    highlights: float
    shadows: float


@dataclass(frozen=True)
class Colors:
    mode: str  # "auto" | "always" | "never"
    entry: "catalog.ColorEntry"
    keep_tone: float


@dataclass(frozen=True)
class Post:
    fidelity: float
    sharpen: float
    sharpen_method: str
    color_fix: str  # "none" | "wavelet" | "adain"


def _hidden_cards_hint():
    """ComfyUI on Windows sets CUDA_VISIBLE_DEVICES to 0 by itself, and the engine then sees one card only."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return ""
    return (f" ComfyUI was started with only these graphics cards visible: {visible or 'none'}. "
            "To use the others, start it with --cuda-device all.")


def parse_devices(library, text):
    count = C.c_int32()
    library.check(library.srup_device_count(C.byref(count)), "look for graphics cards")
    supported = []
    for index in range(count.value):
        info = api.srup_device_info()
        info.size = C.sizeof(info)
        library.check(library.srup_device_get_info(index, C.byref(info)), "read the graphics card")
        if info.supported:
            supported.append(index)
    if not supported:
        raise SRUpError("No supported NVIDIA graphics card was found (compute capability 8.6 or newer).")
    text = str(text).strip().lower()
    if text == "all":
        if len(supported) == 1 and _hidden_cards_hint():
            logging.warning("SR Upscale: 'all' is one GPU here.%s", _hidden_cards_hint())
        return tuple(supported[:8])
    try:
        chosen = tuple(dict.fromkeys(int(part) for part in text.split(",")))
    except ValueError:
        raise SRUpError(f"GPUs must be numbers such as 0 or 0,1, or all; not '{text}'.") from None
    for index in chosen:
        if index not in supported:
            found = ", ".join(map(str, supported))
            raise SRUpError(f"GPU {index} is not there or not supported. Supported GPUs: {found}."
                            + _hidden_cards_hint())
    if len(chosen) > 8:
        raise SRUpError("At most 8 GPUs can be used.")
    return chosen


def _fp(array):
    return array.ctypes.data_as(FP)


_closing = threading.Event()  # ComfyUI is ending: cancels what runs


class _Cancel:
    """A fresh cancel token for one operation, the thread that watches `interrupted`, and what callbacks raised
    (ctypes would swallow it)."""

    def __init__(self, library, interrupted):
        self.api, self.error = library, None
        self.interrupted = lambda: _closing.is_set() or (interrupted is not None and interrupted())
        self.token = C.c_void_p()
        self._done = threading.Event()
        self._thread = None

    def __enter__(self):
        self.api.check(self.api.srup_cancel_create(C.byref(self.token)), "cancel token")
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        if self._thread:
            self._thread.join()  # before the token it uses is destroyed
        self.api.srup_cancel_destroy(self.token)

    def _watch(self):
        while not self._done.wait(0.1):
            try:
                if not self.interrupted():
                    continue
            except BaseException as e:
                self.error = self.error or e
            self.api.srup_cancel_request(self.token)
            return

    def guard(self, function):
        def guarded(*args):
            try:
                function(*args)
            except BaseException as e:
                self.error = self.error or e
                self.api.srup_cancel_request(self.token)
        return guarded

    def check(self, status=api.OK, what=""):
        """After an engine call, and between steps."""
        if self.error:
            raise self.error
        self.api.check(status, what)
        if self.api.srup_cancel_requested(self.token) or self.interrupted():
            raise Cancelled()


@contextmanager
def _owned(destroy):
    handle = C.c_void_p()
    try:
        yield handle
    finally:
        if handle:
            destroy(handle)


def _to_8bit(rgb):
    return np.clip(rgb * np.float32(255) + np.float32(0.5), 0, 255).astype(np.uint8)


@contextmanager
def _image(library, rgb8):
    h, w = rgb8.shape[:2]
    with _owned(library.srup_image_destroy) as image:
        library.check(library.srup_image_from_pixels(w, h, api.FORMAT_RGB8, rgb8.ctypes.data, w * 3, C.byref(image)),
                      "read the picture")
        yield image


def _adapter_info(library, path):
    info = api.srup_adapter_info()
    library.srup_adapter_info_init(C.byref(info))
    library.check(library.srup_adapter_identify(str(path), C.byref(info)), "read the adapter")
    return info


def _color_transform(library, path, image):
    """The small model's judgement of the picture, on the CPU."""
    with _owned(library.srup_color_model_destroy) as model:
        library.check(library.srup_color_model_load(str(path), -1, C.byref(model)), "load the colour model")
        transform = api.srup_color_transform()
        library.srup_color_transform_init(C.byref(transform))
        library.check(library.srup_color_predict(model, image, C.byref(transform)), "judge the colours")
        return transform


def _color_weight(mode, transform):
    """src/app/ColorRestore.cpp ColorWeight."""
    if mode == "never" or not transform.residual >= _MONOCHROME_RESIDUAL:
        return 0.0
    if mode == "always":
        return 1.0
    w = transform.auto_weight
    return min(max(w, 0.0), 1.0) if math.isfinite(w) else 0.0


def _colorize_weight(mode, residue):
    """src/app/Colorize.cpp ColorizeWeight."""
    if mode != "auto":
        return 1.0 if mode == "always" else 0.0
    if not residue >= 0:
        return 0.0
    return min(max((_COLORIZE_NONE - residue) / (_COLORIZE_NONE - _COLORIZE_ALL), 0.0), 1.0)


_worker = threading.local()


def _on_own_thread(method):
    """Runs the method on a thread of its own and waits. The engine changes the calling thread's current CUDA device
    and leaves it changed, and PyTorch would then put ComfyUI's models on that card. The context variables go along:
    ComfyUI's progress bar finds its node by them."""
    @functools.wraps(method)
    def call(*args, **kwargs):
        if getattr(_worker, "active", False):
            return method(*args, **kwargs)
        result, error = None, None

        def run():
            nonlocal result, error
            _worker.active = True
            try:
                result = method(*args, **kwargs)
            except BaseException as e:
                error = e

        thread = threading.Thread(target=contextvars.copy_context().run, args=(run,))
        thread.start()
        thread.join()
        if error is not None:
            raise error
        return result
    return call


class Session:
    def __init__(self):
        self._lock = threading.RLock()
        self._api = None
        self._engine = None
        self._config = None
        self._variant = None
        self._colorizer = None  # (path, handle) of the small colorizer: kept, or a video would load it per frame

    # ---- loading

    def needs_load(self, config):
        with self._lock:
            return self._engine is None or replace(self._config, keep_loaded=config.keep_loaded,
                                                   attention=config.attention) != config

    @_on_own_thread
    def ensure(self, config, progress=None, interrupted=None):
        with self._lock:
            if not self.needs_load(config):
                self._config = config
                return
            self.eject()  # first: the engine allows one per process
            library = api.load(Path(config.app) / "res" / "srupengine.dll")
            o = api.srup_engine_options()
            library.srup_engine_options_init(C.byref(o))
            o.transformer_path = config.transformer
            o.vae_path = config.vae
            devices = (C.c_int32 * len(config.devices))(*config.devices)
            o.device = config.devices[0]
            o.devices = devices
            o.device_count = len(config.devices)
            o.vae_precision = api.VAE_PRECISION[config.vae_precision]
            with _Cancel(library, interrupted) as cancel:
                if progress:
                    o.progress = api.PROGRESS_FN(cancel.guard(lambda _, fraction: progress(fraction)))
                cancel.check()
                engine = C.c_void_p()
                status = library.srup_engine_load(C.byref(o), cancel.token, C.byref(engine))
                if status == api.OK:
                    self._api, self._engine, self._config = library, engine, config
                try:
                    cancel.check(status, "load the model")
                    info = api.srup_file_info()
                    library.srup_file_info_init(C.byref(info))
                    library.check(library.srup_engine_get_file_info(engine, C.byref(info), None), "read the model")
                    self._variant = info.variant
                except BaseException:
                    self.eject()
                    raise

    @_on_own_thread
    def eject(self):
        with self._lock:
            self._drop_colorizer()
            if self._engine is not None:
                self._api.srup_engine_destroy(self._engine)
            self._engine = self._config = self._variant = None

    def _drop_colorizer(self):
        if self._colorizer is not None:
            self._api.srup_colorize_model_destroy(self._colorizer[1])
            self._colorizer = None

    def _require_engine(self):
        if self._engine is None:
            raise SRUpError("No model is loaded.")

    def timesteps(self):
        with self._lock:
            self._require_engine()
            library = self._api
            result = {}
            for name, which in (("x1", 1), ("x2", 2), ("x4", 4), ("baked", 0)):
                path = self._config.transformer if which == 0 else None
                count = C.c_int32()
                library.check(library.srup_get_timesteps(path, which, None, 0, C.byref(count)), "read the timesteps")
                values = (C.c_float * count.value)()
                library.check(library.srup_get_timesteps(path, which, values, count.value, C.byref(count)),
                              "read the timesteps")
                result[name] = list(values)
            return result

    # ---- upscaling

    @_on_own_thread
    def upscale(self, rgb8, scale, creativity, timestep, post, tones, colors, step=None, interrupted=None, tiling=None):
        """tiling: "area", "fitted", or None for the engine's default."""
        rgb8 = np.ascontiguousarray(rgb8, dtype=np.uint8)
        if rgb8.ndim != 3 or rgb8.shape[2] != 3:
            raise SRUpError("The picture must be height x width x 3.")
        with self._lock:
            self._require_engine()
            with _Cancel(self._api, interrupted) as cancel:
                cancel.check()
                if self._colorizer and (colors is None or str(colors.entry.path) != self._colorizer[0]):
                    self._drop_colorizer()
                try:
                    return self._upscale(cancel, rgb8, scale, creativity, timestep, post, tones, colors, step, tiling)
                except SRUpError as e:
                    if e.status == api.E_DEVICE_LOST:
                        # The engine refuses all further work. A new one can too: such an error stays in the process.
                        self.eject()
                    raise

    def _upscale(self, cancel, rgb8, scale, creativity, timestep, post, tones, colors, step, tiling):
        library = self._api
        area = library.area_tiles if tiling is None else tiling == "area"
        if area and not library.area_tiles:
            raise SRUpError("Area tiling needs engine API version 11 (SR Upscale 0.4.1) "
                            "or later: set tiling to Auto or Fitted.")
        overlap, tiling = (_OVERLAP_AREA, api.TILING_AREA) if area else (_OVERLAP, api.TILING_FITTED)
        h, w = rgb8.shape[:2]
        toned = tones is not None and (tones.highlights > 0 or tones.shadows > 0)
        weight, transform, residue = 0.0, None, None
        kind = None
        if colors is not None and colors.mode != "never":
            kind = colors.entry.kind
            # Judged on the photo before its tones are recovered, as the app does.
            if kind == "restore-fast":
                with _image(library, rgb8) as image:
                    transform = _color_transform(library, colors.entry.path, image)
                weight = _color_weight(colors.mode, transform)
            elif kind == "restore-adapter":
                weight = 1.0 if colors.mode == "always" else self._restore_auto_weight(rgb8)
            elif kind in ("colorize-fast", "colorize-adapter"):
                residue = ops.bw_residue(rgb8)
                weight = _colorize_weight(colors.mode, residue)
                if colors.keep_tone >= 1:
                    weight = 0.0  # nothing of the new colours would remain
            else:
                raise SRUpError(f"'{colors.entry.name}' is not a colour model.")
        if weight <= 0:
            kind = None
        if (toned or (kind or "").endswith("adapter")) and self._variant != api.VARIANT_4B:
            what = "Recover tones" if toned else colors.entry.name
            raise SRUpError(f"{what} needs the 4B model, not Flash.")

        grid = api.srup_grid()
        grid.size = C.sizeof(grid)
        library.check(library.srup_grid_compute_ex(w, h, scale, overlap, tiling, C.byref(grid)), "plan the tiles")
        total = grid.tile_count + toned + (kind == "restore-adapter")
        if kind == "colorize-adapter":
            adapter = _adapter_info(library, colors.entry.path)
            count = C.c_int32()
            library.check(library.srup_adapter_step_count(C.byref(adapter), grid.output_width, grid.output_height,
                                                          api.TILING_FITTED, C.byref(count)), "plan the colours")
            total += count.value
        done = [0]

        def tick(n=None):
            done[0] = done[0] + 1 if n is None else n
            if step:
                step(done[0], total)

        # 1 tones: the upscaler gets the healed photo, so that it draws the detail
        # The colour models get it healed in full, whatever the sliders say (Engine.cpp HealInFull).
        photo, full = rgb8, None
        if toned:
            left, band = ops.bw_measure(rgb8)
            signal = _adapter_info(library, tones.adapter).form == api.FORM_SIGNAL
            grey = left <= _BW_RESIDUE_MAX and not (signal and band > _BW_BAND_MAX)
            photo, full = self._heal(cancel, rgb8, tones, grey, bool(kind))
            tick()

        restored, chroma = None, None
        if kind == "restore-adapter":
            if full is None:
                full = rgb8.astype(np.float32) / 255
            _, size, fields, curve = self._adapter_pass(cancel, colors.entry.path, full, False)
            restored = fields, size, curve
            tick()
        elif kind == "colorize-fast":
            chroma = self._predict_chroma(cancel, colors.entry.path, rgb8 if full is None else _to_8bit(full))

        # 2 upscale
        with _image(library, photo) as image, _owned(library.srup_job_destroy) as job:
            js = api.srup_job_settings()
            library.srup_job_settings_init(C.byref(js))
            js.scale, js.creativity, js.timestep = scale, creativity, timestep or 0
            js.overlap, js.tiling = overlap, tiling
            js.attention = api.ATTENTION[self._config.attention]
            library.check(library.srup_job_create(image, C.byref(js), C.byref(job)), "prepare the upscale")
            ro = api.srup_run_options()
            library.srup_run_options_init(C.byref(ro))
            ro.on_tile = api.TILE_FN(cancel.guard(lambda *_: tick()))
            cancel.check()
            cancel.check(library.srup_engine_run(self._engine, job, C.byref(ro), cancel.token), "upscale")
            out = self._blend(cancel, job, grid, api.LAYER_MODEL)
            bicubic = None
            if post.fidelity > 0 or post.color_fix == "wavelet":
                bicubic = self._blend(cancel, job, grid, api.LAYER_BICUBIC)

        # The colour adapter looks at the upscale as it is, before Color fix, Fidelity and Sharpen (Engine.cpp).
        if kind == "colorize-adapter":
            base = done[0]
            chroma = self._colorize(cancel, colors.entry.path, out, lambda n: tick(base + n))

        # 3 colour fix and fidelity
        if post.color_fix == "wavelet":
            out = ops.color_fix_wavelet(out, bicubic)
        elif post.color_fix == "adain":
            out = ops.color_fix_adain(out, photo)
        if post.fidelity > 0:
            out = ops.fidelity(out, bicubic, post.fidelity)
        cancel.check()

        # 4 colours
        if kind:
            out = np.require(out, np.float32, ["C", "W"])  # changed in place by the engine
            keep = min(max(colors.keep_tone, 0.0), 1.0)
            if kind == "restore-fast":
                o = api.srup_color_apply_options()
                library.srup_color_apply_options_init(C.byref(o))
                o.weight, o.keep_tint = weight, keep
                library.check(library.srup_color_apply(C.byref(transform), C.byref(o), _fp(out),
                                                       out.shape[0] * out.shape[1]), "restore the colours")
            elif kind == "restore-adapter":
                self._apply_restore(restored, weight, keep, out)
            else:
                out = self._apply_chroma(chroma, weight * (1 - keep), out)

        # 5 sharpen
        if post.sharpen > 0:
            out = ops.sharpen(out, post.sharpen_method, post.sharpen)
        cancel.check()
        return np.clip(out, 0, 1).astype(np.float32, copy=False)

    def _blend(self, cancel, job, grid, layer):
        out = np.empty((grid.output_height, grid.output_width, 3), np.float32)
        o = api.srup_blend_options()
        self._api.srup_blend_options_init(C.byref(o))
        o.mode, o.layer, o.format = api.BLEND_FINAL, layer, api.FORMAT_RGB_F32
        o.pixels, o.stride = out.ctypes.data, grid.output_width * 12
        cancel.check(self._api.srup_job_blend(job, C.byref(o), cancel.token), "put the tiles together")
        return out

    # ---- adapters and small models

    def _set_adapter(self, cancel, path):
        cancel.check()
        cancel.check(self._api.srup_engine_set_adapter(self._engine, str(path), self._config.official_vae,
                                                       cancel.token), "load the adapter")

    def _adapter_pass(self, cancel, path, rgb, grey):
        """The adapter's one look at the float photo; returns its info, the field size, the fields and the curve."""
        library = self._api
        info = _adapter_info(library, path)
        self._set_adapter(cancel, path)
        h, w = rgb.shape[:2]
        sw, sh, fw, fh, planes = (C.c_int32() for _ in range(5))
        library.check(library.srup_adapter_first_size(C.byref(info), w, h, C.byref(sw), C.byref(sh)), "size the pass")
        seen = np.empty((sh.value, sw.value, 3), np.float32)
        made = np.empty_like(seen)
        cancel.check(library.srup_engine_adapter_pass(self._engine, _fp(rgb), w, h, int(grey), _fp(seen), _fp(made),
                                                      seen.size, cancel.token), "run the adapter")
        library.check(library.srup_adapter_fields_size(C.byref(info), sw, sh, C.byref(fw), C.byref(fh),
                                                       C.byref(planes)), "size the fields")
        fields = np.empty(planes.value * fh.value * fw.value, np.float32)
        curve = None
        if info.kind == api.ADAPTER_RESTORE:
            curve = api.srup_restore_curve()
            library.srup_restore_curve_init(C.byref(curve))
        library.check(library.srup_adapter_make_fields(C.byref(info), _fp(seen), _fp(made), sw, sh, _fp(fields),
                                                       fields.size, None if curve is None else C.byref(curve)),
                      "make the fields")
        return info, (fw.value, fh.value), fields, curve

    def _heal(self, cancel, rgb8, tones, grey, want_full):
        """The photo with the sliders' strengths in 8 bits and, if wanted, healed in full as floats."""
        library = self._api
        rgb = rgb8.astype(np.float32) / 255
        h, w = rgb.shape[:2]
        info, (fw, fh), fields, _ = self._adapter_pass(cancel, tones.adapter, rgb, grey)
        o = api.srup_tone_apply_options()
        library.srup_tone_apply_options_init(C.byref(o))
        o.color_from, o.color_to = info.numbers[4], info.numbers[5]
        if grey:  # a black-and-white or toned photo keeps its own tint
            tint = api.srup_tone_tint()
            library.srup_tone_tint_init(C.byref(tint))
            library.check(library.srup_tone_measure_tint(C.byref(info), _fp(rgb), w, h, C.byref(tint)), "read the tint")
            o.tint = C.pointer(tint)

        def apply(highlights, shadows):
            healed = rgb.copy()
            o.highlights, o.shadows = highlights, shadows
            library.check(library.srup_tone_apply(_fp(fields), fw, fh, C.byref(o), _fp(healed), w, h),
                          "recover the tones")
            return healed

        # Engine 13 no longer cuts what its steps give, and the models take 0..1 (Engine.cpp: Cut).
        full = np.clip(apply(1.0, 1.0), 0, 1) if want_full else None
        return _to_8bit(apply(tones.highlights, tones.shadows)), full

    def _restore_auto_weight(self, rgb8):
        """Auto for a restoration adapter goes by the first small colour model, else by black-and-white or not."""
        library = self._api
        for entry in catalog.list_colors(Path(self._config.app)):
            if entry.kind != "restore-fast":
                continue
            with _image(library, rgb8) as image:
                try:
                    return _color_weight("auto", _color_transform(library, entry.path, image))
                except SRUpError:
                    continue  # the app does not list a model it cannot load
        return 0.0 if ops.bw_residue(rgb8) <= _BW_RESIDUE_MAX else 1.0

    def _apply_restore(self, restored, weight, keep, out):
        library = self._api
        fields, size, curve = restored
        o = api.srup_restore_apply_options()
        library.srup_restore_apply_options_init(C.byref(o))
        o.weight, o.keep_tint = weight, keep
        library.check(library.srup_restore_apply(_fp(fields), *size, C.byref(curve), C.byref(o), _fp(out),
                                                 out.shape[1], out.shape[0]), "restore the colours")

    def _predict_chroma(self, cancel, path, rgb8):
        library = self._api
        cancel.check()
        if self._colorizer is None:  # upscale has dropped any other one
            model = C.c_void_p()
            library.check(library.srup_colorize_model_load(str(path), self._config.devices[0], C.byref(model)),
                          "load the colour model")
            self._colorizer = str(path), model
        model = self._colorizer[1]
        with _image(library, rgb8) as image:
            o = api.srup_colorize_options()
            library.srup_colorize_options_init(C.byref(o))
            w, h = C.c_int32(), C.c_int32()
            library.check(library.srup_colorize_chroma_size(model, image, C.byref(o), C.byref(w), C.byref(h)),
                          "colorize")
            ab = np.empty((2, h.value, w.value), np.float32)
            library.check(library.srup_colorize_predict(model, image, C.byref(o), _fp(ab), ab.size), "colorize")
            return ab

    def _colorize(self, cancel, path, rgb, on_step):
        library = self._api
        self._set_adapter(cancel, path)
        h, w = rgb.shape[:2]
        o = api.srup_adapter_run_options()
        library.srup_adapter_run_options_init(C.byref(o))
        o.tiling = api.TILING_FITTED
        o.on_step = api.STEP_FN(cancel.guard(lambda _, done, total: on_step(done)))
        ab = np.empty((2, h, w), np.float32)
        cancel.check(library.srup_engine_colorize(self._engine, _fp(rgb), w, h, C.byref(o), _fp(ab), ab.size,
                                                  cancel.token), "colorize")
        return ab

    def _apply_chroma(self, ab, share, out):
        """src/app/ImageOps.cpp ApplyColorStep: the new colours on the picture's lightness, mixed with the original."""
        library = self._api
        original = out.copy() if share < 1 else None
        o = api.srup_colorize_apply_options()
        library.srup_colorize_apply_options_init(C.byref(o))
        library.check(library.srup_colorize_apply(_fp(ab), ab.shape[2], ab.shape[1], C.byref(o), _fp(out),
                                                  out.shape[1], out.shape[0]), "colorize")
        if original is None:
            return out
        return original + (out - original) * np.float32(share)


SESSION = Session()


@atexit.register
def _close():
    _closing.set()  # or eject would wait until the running picture is finished
    Session.eject.__wrapped__(SESSION)  # not on its own thread: none can be started while Python shuts down
