"""The one engine of the process and the app's order of steps around an upscale."""
import atexit
import contextvars
import copy
import ctypes as C
import functools
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import api, catalog, facefit, faces, ops, sizes, soft, steps
from .api import Cancelled, SRUpError
from .steps import Painted, Touch, fp as _fp

_OVERLAP = 0.25  # fitted tiles and the 1024 grid
_OVERLAP_AREA = 0.10  # tiles fitted by area (engine 11 and later), and the least they take
_TILINGS = {"area": api.TILING_AREA, "fitted": api.TILING_FITTED, "grid1024": api.TILING_GRID1024}
_PAINT_KINDS = "paint-signal", "paint-style"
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
    int8_path: str = "fused"  # "fused" | "dequantized": how an INT8 model is calculated
    tile_pipeline: bool = True  # the stages of two tiles at the same time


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
    # Of a signal or a style:
    treat_as: str = "auto"  # "auto" | "bw" | "color"
    contrast: float = 0.5
    grain: float = 0.0  # of one that makes black-and-white photos
    strength: float = 0.7  # Recolor strength


@dataclass(frozen=True)
class Post:
    fidelity: float
    sharpen: float
    sharpen_method: str
    color_fix: str  # "none" | "wavelet" | "adain"


@dataclass(frozen=True)
class Extras:
    """What the engine's own upscale does not need."""
    touch: Touch | None = None
    skin: str = "off"  # a key of api.SKIN_LEVEL
    small_faces: bool = False
    twice: bool = False  # 16x: 4x, and that result 4x again
    # Both at a scale of 4 (sizes.py); the photo that is upscaled is `sized.input` already.
    sized: sizes.TrueSize | None = None
    ultra: sizes.Ultra | None = None
    overlap: float = 0.0  # 0: the tiling's own


@dataclass(frozen=True)
class _Plan:
    """The settings of one job."""
    scale: int
    creativity: int
    timestep: float | None
    overlap: float
    tiling: int
    may_be_whole: bool = False  # with Flash: the whole picture in one pass where the card has the memory
    gentle: int = 0  # the engine's word for a photo that was drawn anew


@dataclass(frozen=True)
class _Second:
    """A second pass over the result of the first (src/app/TwoPasses.h)."""
    scale: int
    blur: float  # of what it gets
    timestep: float  # whatever Creativity says; a model file without it takes Creativity 0
    follows: bool = False  # the blur grows where the photo is soft (engine 15 and later)


_SECOND_OF_16X = _Second(4, 1.0, 0.134, True)


class _Progress:
    """Counts the steps done. How many there are may turn out only later."""

    def __init__(self, step):
        self.done, self.total, self._step = 0, 0, step

    def tick(self, done=None):
        self.done = self.done + 1 if done is None else done
        if self._step:
            self._step(self.done, self.total)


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
    """A photo that was worked on, for the engine: rounded."""
    return np.clip(rgb * np.float32(255) + np.float32(0.5), 0, 255).astype(np.uint8)


def _cut_to_8bit(rgb):
    """A result, for the next step: the fractions are cut off, as the app does it (ToByte in ImageOps.h). Rounded, the
    next pass would draw other fine texture than in the app."""
    return np.clip(rgb * np.float32(255), 0, 255).astype(np.uint8)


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


def _wants_paint(colors, measure, faded):
    """src/app/ColorRestore.cpp PaintWeight. faded: says what the small model thinks of a photo that has colors."""
    if colors.mode == "always" or colors.entry.redraws:  # one that draws photos anew does so with all of them
        return True
    if colors.entry.grey_only:
        return _colorize_weight(colors.mode, measure.residue) >= 0.5
    return measure.black_and_white or faded() >= 0.5


def _painter_sees_grey(treat_as, entry, pass_input, measure):
    """src/app/TreatAs.h TreatPhoto."""
    if pass_input == api.PASS_INPUT_GREY or treat_as == "bw":
        return True
    if treat_as == "color":
        return measure.neutral
    if entry.to_grey:
        return not measure.colourless
    return measure.colourless and pass_input != api.PASS_INPUT_OWN


def _second_of(extras):
    if extras.twice:
        return _SECOND_OF_16X
    sized = extras.sized
    return _Second(sized.second, sized.blur, sized.timestep) if sized and sized.second else None


def face_net(app):
    path = catalog.face_finder(app)
    try:
        return faces.load(str(path))
    except (OSError, ValueError, KeyError) as e:
        raise SRUpError(f"{path} cannot be read: {e}") from e


def _check_memory(width, height):
    """Several passes grow fast. What cannot end well is told before the work, not after it."""
    try:
        import psutil
        there = psutil.virtual_memory().total
    except (ImportError, OSError):
        return
    needed = width * height * 12 * 3  # the result, the picture it is made in, and what is laid over it: each in floats
    if needed > there:
        raise SRUpError(f"A picture of {width} x {height} pixels would be made and need about {needed / 2 ** 30:.0f} GB of "
                        f"memory; this PC has {there / 2 ** 30:.0f} GB. Use a smaller picture or a smaller scale.")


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
        self.scales = 1, 2, 4  # those that the loaded model has
        self._colorizer = None  # (path, handle) of the small colorizer: kept, or a video would load it per frame
        self._skin = None  # and the network that finds skin
        self._tiles_adapter = None  # the adapter that the engine holds for tiles
        self._never_whole = math.inf  # results of so many pixels did not fit on the card in one pass

    # ---- loading

    def needs_load(self, config):
        with self._lock:
            return self._engine is None or replace(self._config, keep_loaded=config.keep_loaded,
                                                   attention=config.attention,
                                                   tile_pipeline=config.tile_pipeline) != config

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
            o.int8 = api.INT8_PATH[config.int8_path]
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
                    self.scales = tuple(s for s in (1, 2, 4) if info.scales & s) or (1, 2, 4)
                except BaseException:
                    self.eject()
                    raise

    @_on_own_thread
    def eject(self):
        with self._lock:
            self._drop_colorizer()
            if self._skin is not None:
                self._api.srup_skin_model_destroy(self._skin)
            if self._engine is not None:
                self._api.srup_engine_destroy(self._engine)
            self._engine = self._config = self._variant = self._skin = self._tiles_adapter = None
            self._never_whole = math.inf

    def _drop_colorizer(self):
        if self._colorizer is not None:
            self._api.srup_colorize_model_destroy(self._colorizer[1])
            self._colorizer = None

    def _require_engine(self):
        if self._engine is None:
            raise SRUpError("No model is loaded.")

    def begin(self):
        """A new batch: whether a picture fits on the card in one pass is tried again."""
        with self._lock:
            self._never_whole = math.inf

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
    def upscale(self, rgb8, scale, creativity, timestep, post, tones, colors, step=None, interrupted=None, tiling=None,
                extras=None, exact=None):
        """tiling: "area", "fitted", "grid1024", or None for the engine's default. exact: of a photo that was resized: makes
        it once more in floats, for what is changed before the upscale."""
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
                    return self._upscale(cancel, rgb8, scale, creativity, timestep, post, tones, colors,
                                         _Progress(step), tiling, extras or Extras(), exact)
                except SRUpError as e:
                    if e.status == api.E_DEVICE_LOST:
                        # The engine refuses all further work. A new one can too: such an error stays in the process.
                        self.eject()
                    raise

    def _upscale(self, cancel, rgb8, scale, creativity, timestep, post, tones, colors, progress, tiling, extras, exact):
        library = self._api
        self._check(scale, colors, extras)
        plan = self._plan(scale, creativity, timestep, tiling, extras.overlap)
        second, ultra = _second_of(extras), extras.ultra
        grids = self._grids(rgb8, plan, second, ultra)
        progress.total = sum(grid.tile_count for grid in grids)

        toned = tones is not None and (tones.highlights > 0 or tones.shadows > 0)
        touch = extras.touch if extras.touch and (extras.touch.tones or extras.touch.colors) else Touch()
        # Judged on the photo before anything is done to it, as the app does.
        measure = ops.bw_measure(rgb8) if toned or colors is not None else None
        kind, weight, transform = self._judge(rgb8, colors, measure)
        if (toned or (kind and not kind.endswith("fast"))) and self._variant != api.VARIANT_4B:
            what = "Recover tones" if toned else colors.entry.name
            raise SRUpError(f"{what} needs the 4B model, not Flash.")
        progress.total += toned + (kind == "restore-adapter" or kind in _PAINT_KINDS)
        if kind == "colorize-adapter":
            adapter = _adapter_info(library, colors.entry.path)
            count = C.c_int32()
            library.check(library.srup_adapter_step_count(C.byref(adapter), grids[-1].output_width,
                                                          grids[-1].output_height, api.TILING_FITTED, C.byref(count)),
                          "plan the colours")
            progress.total += count.value

        # 1 tones, touch-up and paint: the upscaler gets the edited photo, so that it draws the detail
        photo, healed, restored, chroma, paint, held = rgb8, None, None, None, None, None
        if toned:
            signal = _adapter_info(library, tones.adapter).form == api.FORM_SIGNAL
            grey = measure.black_and_white and not (signal and measure.band > _BW_BAND_MAX)
            healed = self._heal(cancel, rgb8, tones, grey)
            progress.tick()
        with _owned(library.srup_touch_measure_destroy if touch.tones else None) as light:
            if touch.tones:
                steps.measure_light(library, rgb8, light)

            def seen():
                """What an adapter for the colors looks at: the photo healed in full, whatever the sliders of the tones
                say (Engine.cpp HealInFull), and with the touch-up's. The models take 0..1, and the steps do not cut."""
                full = healed(1.0, 1.0) if healed else rgb8.astype(np.float32) / 255
                if touch.tones:
                    steps.touch_tones(library, light, touch, full)
                return np.clip(full, 0, 1)

            if kind == "restore-adapter":
                _, size, fields, curve = self._adapter_pass(cancel, colors.entry.path, seen(), False)
                restored = fields, size, curve
                progress.tick()
            elif kind == "colorize-fast":
                chroma = self._predict_chroma(cancel, colors.entry.path,
                                              _to_8bit(healed(1.0, 1.0)) if healed else rgb8)
            elif kind in _PAINT_KINDS:
                paint = self._painter(cancel, colors, measure, seen())
                progress.tick()

            if healed or touch.tones or touch.colors or paint:
                # An adapter looks at the photo's 8 bits, and a drawing is made of them, too.
                edited = exact() if exact and not (paint and paint.redraws) else rgb8.astype(np.float32) / 255
                if healed:
                    edited = healed(tones.highlights, tones.shadows, edited)
                # How blurred a print is, is measured without the touch-up: strong sliders could change the answer.
                plain = edited.copy() if touch.tones and paint and paint.redraws else None
                if touch.tones:
                    steps.touch_tones(library, light, touch, edited)
                if paint:
                    paint.lay(library, edited)
                    if paint.redraws:
                        if plain is not None:
                            paint.lay(library, plain)
                        edited = self._draw(cancel, colors.entry, paint, plain, edited, creativity, progress)
                held = steps.touch_colors(library, touch, edited, paint, paint.strength if paint else 1.0)
                if held is not None:
                    paint.strength = 1.0  # it is in the photo already
                photo = _to_8bit(edited)
                del edited, plain
        changed = photo is not rgb8
        if paint:
            plan = replace(plan, gentle=paint.gentle)

        # 2 upscale
        need_bicubic = post.fidelity > 0 or post.color_fix == "wavelet"
        out, bicubic = self._run(cancel, photo, plan, grids[0], progress, need_bicubic and not ultra, paint, held)
        measured, levels = None, 5
        if extras.small_faces:
            if post.color_fix == "adain" and not second:
                measured = out.copy()  # Color fix goes by the picture without the redrawn faces
            self._small_faces(cancel, rgb8, photo, out, plan, paint, progress)
        if second:
            between = self._between(cancel, second, photo, out if changed else _cut_to_8bit(out))
            out = None  # it is large
            out, _ = self._run(cancel, between, self._second(plan, second), grids[1], progress)
            del between
            if bicubic is not None:  # the first pass's own, enlarged once more
                bicubic = ops.enlarge_bicubic(bicubic, out.shape[1], out.shape[0])
            levels += int(math.log2(second.scale))  # a pixel of the original is wider now, and so is the split of Color fix
        grain = None
        if ultra:
            out, grain = self._finish_finer(cancel, _cut_to_8bit(out), plan, ultra, grids[-1], progress)
            levels = 5
            if need_bicubic:
                bicubic = ops.enlarge_bicubic(photo.astype(np.float32) / 255, *ultra.result)
        cancel.check()

        # The colour adapter looks at the upscale as it is, before Color fix, Fidelity and Sharpen (Engine.cpp).
        if kind == "colorize-adapter":
            base = progress.done
            chroma = self._colorize(cancel, colors.entry.path, out, lambda n: progress.tick(base + n))

        # 3 colour fix and fidelity
        out = self._fix_colors(post, out, bicubic, photo, paint is not None, levels, measured)
        if post.fidelity > 0:
            out = ops.fidelity(out, bicubic, post.fidelity)
        del bicubic, measured
        cancel.check()

        # 4 colours
        def restore(rgb, in_full=False):
            """Restore Colors on a picture of any size. in_full: with all that it can do, but not its contrast."""
            keep = 0.0 if in_full else min(max(colors.keep_tone, 0.0), 1.0)
            if kind == "restore-fast":
                o = api.srup_color_apply_options()
                library.srup_color_apply_options_init(C.byref(o))
                o.weight, o.keep_tint = weight, keep
                library.check(library.srup_color_apply(C.byref(transform), C.byref(o), _fp(rgb),
                                                       rgb.shape[0] * rgb.shape[1]), "restore the colours")
            elif kind == "restore-adapter":
                self._apply_restore(restored, weight, keep, rgb)
            elif paint:
                if not in_full:
                    paint.finish(library, rgb)
            else:
                rgb = self._apply_chroma(chroma, weight * (1 - keep), rgb)
            return rgb

        small = ops.reduced_copy(out) if extras.skin != "off" else None  # with the redrawn faces, which the app leaves out
        if kind:
            out = restore(np.require(out, np.float32, ["C", "W"]))  # changed in place by the engine
        if small is not None and not (paint and paint.strength <= 0):
            out = np.require(out, np.float32, ["C", "W"])
            self._calm_skin(cancel, extras.skin, small, restore if kind else lambda rgb, _=False: rgb, out)

        # 5 sharpen, and the photo's own grain
        if post.sharpen > 0:
            out = ops.sharpen(out, post.sharpen_method, post.sharpen)
        if paint and paint.grain is not None:
            out = np.require(out, np.float32, ["C", "W"])
            paint.lay_grain(library, out)
        if grain is not None:  # that of the last pass of Ultra upscale, after everything else
            out = out + grain
        cancel.check()
        return np.clip(out, 0, 1).astype(np.float32, copy=False)

    # ---- the plan

    def _check(self, scale, colors, extras):
        """What cannot work is told before the work."""
        library = self._api
        for used, name in ((extras.twice, "16x"), (extras.sized, "True size"), (extras.ultra, "Ultra upscale")):
            if used and scale != 4:
                raise SRUpError(f"{name} begins with a pass of 4x.")
        if extras.twice and (extras.sized or extras.ultra):
            raise SRUpError("16x does not go together with True size and Ultra upscale.")
        if extras.sized and self._variant != api.VARIANT_4B:
            raise SRUpError("True size needs the 4B model, not Flash.")
        if extras.sized and colors is not None and colors.mode != "never" and colors.entry.redraws:
            raise SRUpError(f"True size does not go together with {colors.entry.name}, which draws the photo anew.")
        if extras.ultra:
            library.need_finer("Ultra upscale")
            if self._variant != api.VARIANT_4B:
                raise SRUpError("Ultra upscale needs the 4B model, not Flash.")
            if extras.small_faces:
                raise SRUpError("Ultra upscale draws faces by itself: turn Small face fix off.")
        if extras.touch and (extras.touch.tones or extras.touch.colors):
            library.need_new("Touch-up")
        if extras.skin != "off":
            library.need_new("Skin tones")
        if colors is not None and colors.mode != "never" and colors.entry.kind in _PAINT_KINDS:
            library.need_new(colors.entry.name)
        if extras.small_faces:
            library.need_new("Small face fix")
            if scale not in faces.SCALES:
                raise SRUpError("Small face fix works at 2x, 4x and 16x.")
            if self._variant != api.VARIANT_4B:
                raise SRUpError("Small face fix needs the 4B model, not Flash.")
            face_net(self._config.app)

    def _plan(self, scale, creativity, timestep, tiling, overlap):
        library = self._api
        if tiling is None:
            code = api.TILING_AREA if library.area_tiles else api.TILING_FITTED
        else:
            code = _TILINGS[tiling]
        if code == api.TILING_AREA:
            if not library.area_tiles:
                raise SRUpError("Area tiling needs engine API version 11 (SR Upscale 0.4.1) "
                                "or later: set tiling to Auto or Fitted.")
            overlap = max(overlap, _OVERLAP_AREA)
        return _Plan(scale, creativity, timestep, overlap or _OVERLAP, code,
                     tiling is None and library.new and self._variant != api.VARIANT_4B)

    def _second(self, plan, second):
        """Of the second pass (TwoPasses.cpp MakeSecondPass)."""
        baked = [t for t in self.timesteps()["baked"] if abs(t - second.timestep) < 1e-5]
        return replace(plan, scale=second.scale, creativity=0, timestep=baked[0] if baked else None)

    def _grid(self, width, height, plan):
        """How a picture is cut into tiles."""
        library, tiling = self._api, plan.tiling
        if plan.may_be_whole and width * height * plan.scale ** 2 < self._never_whole:
            chosen, fits = C.c_int32(tiling), C.c_int32(1)
            library.check(library.srup_engine_choose_tiling(self._engine, width, height, plan.scale, tiling,
                                                            C.byref(chosen)), "plan the tiles")
            if chosen.value == api.TILING_WHOLE:
                library.check(library.srup_engine_whole_fits_now(self._engine, width, height, plan.scale, C.byref(fits)),
                              "plan the tiles")
            if fits.value:
                tiling = chosen.value
        grid = api.srup_grid()
        grid.size = C.sizeof(grid)
        library.check(library.srup_grid_compute_ex(width, height, plan.scale, plan.overlap, tiling, C.byref(grid)),
                      "plan the tiles")
        grid.tiling = tiling
        return grid

    def _grids(self, rgb8, plan, second, ultra):
        """One for each pass."""
        library, (height, width) = self._api, rgb8.shape[:2]
        by = plan.scale * (second.scale if second else 1)
        if second or ultra:
            _check_memory(width * by, height * by)
        grids = [self._grid(width, height, plan)]
        if second:
            grids.append(self._grid(width * plan.scale, height * plan.scale, replace(plan, scale=second.scale)))
        if ultra:
            grid = api.srup_grid()
            grid.size = C.sizeof(grid)
            library.check(library.srup_grid_compute_finer(*ultra.result, ultra.shrink, plan.overlap, C.byref(grid)),
                          "plan the tiles")
            grids.append(grid)
        return grids

    # ---- the steps of an upscale

    def _settings(self, plan, tiling):
        js = api.srup_job_settings()
        self._api.srup_job_settings_init(C.byref(js))
        js.scale, js.creativity, js.timestep = plan.scale, plan.creativity, plan.timestep or 0
        js.overlap, js.tiling = plan.overlap, tiling
        js.attention = api.ATTENTION[self._config.attention]
        if plan.gentle:
            js.gentle = plan.gentle
        return js

    def _tiles(self, cancel, job, progress, only=None):
        """Makes the tiles of a job, or `only` those; returns the engine's word."""
        ro = api.srup_run_options()
        self._api.srup_run_options_init(C.byref(ro))
        ro.on_tile = api.TILE_FN(cancel.guard(lambda *_: progress.tick()))
        if only is not None:
            ro.tiles, ro.tile_count = (C.c_int32 * len(only))(*only), len(only)
        if not self._config.tile_pipeline:
            ro.tile_pipeline = 0
        cancel.check()
        return self._api.srup_engine_run(self._engine, job, C.byref(ro), cancel.token)

    def _run(self, cancel, rgb8, plan, grid, progress, bicubic=False, paint=None, held=None):
        """All tiles of a picture, put together; and, if wanted, the picture enlarged without the model."""
        library = self._api
        height, width = rgb8.shape[:2]
        with _image(library, rgb8) as image:
            while True:
                with _owned(library.srup_job_destroy) as job:
                    js, tiles = self._settings(plan, grid.tiling), None
                    if paint:
                        tiles = catalog.latest_upscale(catalog.list_colors(Path(self._config.app)), plan.scale)
                    if tiles:
                        self._hold_tiles_adapter(cancel, tiles.path)
                        js.upscale_adapter = tiles.id.encode()
                    library.check(library.srup_job_create(image, C.byref(js), C.byref(job)), "prepare the upscale")
                    if paint:
                        self._hold_colors(job, paint, held, tiles)
                    status = self._tiles(cancel, job, progress)
                    if status == api.E_DEVICE_OUT_OF_MEMORY and grid.tiling == api.TILING_WHOLE:
                        # It did not fit on the card after all: in tiles, and all others as large as this one too.
                        self._never_whole = width * height * plan.scale ** 2
                        progress.total -= grid.tile_count
                        grid = self._grid(width, height, plan)
                        progress.total += grid.tile_count
                        continue
                    cancel.check(status, "upscale")
                    whole = 0, 0, grid.output_width, grid.output_height
                    return (self._blend(cancel, job, whole),
                            self._blend(cancel, job, whole, api.LAYER_BICUBIC) if bicubic else None)

    def _finish_finer(self, cancel, rgb8, plan, ultra, grid, progress):
        """The last pass of Ultra upscale (EngineJob::CreateFiner): the finished picture drawn once more at twice its size, and
        matched to it. Returns it at the size of ultra.result, and its grain, which is to be laid on at the very end."""
        library = self._api
        timestep = self.timesteps()["x4"][:9][-1]  # as boldly as at Creativity 8
        js = self._settings(replace(plan, scale=1, creativity=0, timestep=timestep, gentle=0), api.TILING_AREA)
        with _image(library, rgb8) as image, _owned(library.srup_job_destroy) as job:
            library.check(library.srup_job_create_finer(image, C.byref(js), *ultra.result, ultra.shrink, C.byref(job)),
                          "prepare the last pass")
            cancel.check(self._tiles(cancel, job, progress), "upscale")
            whole = 0, 0, grid.output_width, grid.output_height
            return self._blend(cancel, job, whole), self._blend(cancel, job, whole, api.LAYER_GRAIN)

    def _between(self, cancel, second, photo, first):
        """What the second pass gets of the first one's result: blurred, so that it does not sharpen what that one made up.
        first: in 8 bits, or in floats of a photo that was changed. photo: what the first pass got."""
        library = self._api
        if not second.follows or not library.finer:
            return ops.blur_between(first, second.blur)
        first = np.ascontiguousarray(first)
        height, width = first.shape[:2]
        out, b = np.empty((height, width, 3), np.uint8), api.srup_between()
        library.srup_between_init(C.byref(b))
        b.photo, b.width, b.height = photo.ctypes.data, photo.shape[1], photo.shape[0]
        b.first, b.format = first.ctypes.data, api.FORMAT_RGB8 if first.dtype == np.uint8 else api.FORMAT_RGB_F32
        b.rows, b.count, b.out = height, height, out.ctypes.data
        for device in (self._config.devices[0], -1):  # where the card cannot, a processor makes the same picture
            with _owned(library.srup_card_destroy) as card:
                status = library.srup_card_create(device, C.byref(card))
                if status == api.OK:
                    status = library.srup_between_blur(card, C.byref(b), cancel.token)
                if status in (api.OK, api.CANCELLED) or device == -1:
                    cancel.check(status, "blur between the passes")
                    return out

    def _blend(self, cancel, job, part, layer=api.LAYER_MODEL, mode=api.BLEND_FINAL):
        """A part of the result, x0, y0, x1, y1: the tiles put together. A partial one is 0 where no tile is."""
        x, y, x1, y1 = part
        out = (np.zeros if mode == api.BLEND_PARTIAL else np.empty)((y1 - y, x1 - x, 3), np.float32)
        o = api.srup_blend_options()
        self._api.srup_blend_options_init(C.byref(o))
        o.region = api.srup_rect(x, y, x1 - x, y1 - y)
        o.mode, o.layer, o.format = mode, layer, api.FORMAT_RGB_F32
        o.pixels, o.stride = out.ctypes.data, out.strides[0]
        cancel.check(self._api.srup_job_blend(job, C.byref(o), cancel.token), "put the tiles together")
        return out

    @staticmethod
    def _fix_colors(post, out, bicubic, photo, painted=False, levels=5, measured=None):
        """photo: what the tiles were made of, in 8 bits."""
        if post.color_fix == "wavelet":
            # A painted photo has other colors than the original: the lightness alone is brought back.
            if levels > 5:
                return ops.color_fix_wavelet_wide(out, bicubic, painted, levels)
            return ops.color_fix_wavelet(out, bicubic, painted)
        if post.color_fix == "adain":
            return ops.color_fix_adain(out, photo, measured)
        return out

    # ---- small faces, and what is out of focus around them (src/cli/small_faces.cpp)

    def _small_faces(self, cancel, source, photo, out, plan, paint, progress):
        """Small faces are drawn again, from the upscale enlarged once more, and laid on `out`, which is the upscale as the engine
        has put it together. At 4x, what is out of focus around a face stays as soft as a 2x upscale has it, too. source: the
        photo before anything was done to it, in which the faces are looked for."""
        library, (height, width), scale = self._api, photo.shape[:2], plan.scale
        net = face_net(self._config.app)
        found = net.find(source, 3.0, faces.WEAK_FACE, check=cancel.check)
        blurred = net.find(source, 1.0, faces.BLURRED_FACE, check=cancel.check) if library.soft and scale == 4 else []
        small = faces.SmallFaces(found, width, height, scale, blurred)
        plan = replace(plan, timestep=None, tiling=api.TILING_AREA, may_be_whole=False,
                       overlap=max(plan.overlap, _OVERLAP_AREA))
        with self._soft_parts(cancel, photo, out, plan, paint, small.soft if library.soft and scale == 4 else [],
                              progress) as (soft_map, lay_soft):
            drawn = {}  # by the number of the window; None: the upscale is out of focus there
            while True:
                # Fitted into the plain upscale, and laid on top of the soft parts
                fits = self._drawn_faces(cancel, net, photo, out, plan, copy.deepcopy(small), soft_map, drawn, progress)
                if soft_map is None or lay_soft():
                    break
                soft_map = None  # that has failed, and `out` is as it was: now the heads in those parts are drawn again, too
        facefit.lay_on(out, fits)

    def _drawn_faces(self, cancel, net, photo, out, plan, small, soft_map, drawn, progress):
        """The windows drawn again, those that are not in `drawn` yet, and made to fit."""
        scale, covered = plan.scale, soft_map.covers if soft_map else lambda head: False

        def under(window):
            return out[window.y * scale:(window.y + window.h) * scale, window.x * scale:(window.x + window.w) * scale]

        def lies_on(i, window):
            """Beside faces that stay garbled a soft one looks right."""
            there = drawn.get(i)
            return there is not None and (not there.haze or small.of_crowd(window))

        todo = []
        for i, (window, place) in enumerate(zip(small.windows, small.places(covered))):
            if place.count and i not in drawn:
                drawn[i] = None
                if not facefit.out_of_focus(under(window), scale):
                    todo.append(i)
        self._draw_windows(cancel, photo, out, plan, {i: small.windows[i] for i in todo}, drawn, progress)

        # The faces beside those, which show only now that they are drawn; on 3x of the photo again
        found = [[] for _ in small.windows]
        for i, drawing in drawn.items():
            if drawing is not None and not drawing.haze:
                found[i] = [f._replace(x0=f.x0 / scale, y0=f.y0 / scale, x1=f.x1 / scale, y1=f.y1 / scale)
                            for f in net.find(drawing.picture, 3.0 / scale, faces.SURE_FACE, check=cancel.check)]
        small.add(found)
        small.settle([lies_on(i, window) for i, window in enumerate(small.windows)])

        def fitted(item):
            i, place = item
            cancel.check()
            return facefit.fit(place.window, place.heads, place.crowd, place.height, drawn[i], out, scale)

        wanted = [(i, p) for i, p in enumerate(small.places(covered)) if p.heads and lies_on(i, p.window)]
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            return list(pool.map(fitted, wanted))

    def _draw_windows(self, cancel, photo, out, plan, windows, drawn, progress):
        """windows: by their numbers. Each is cut from the 4x upscale, enlarged 2 times, and drawn at that size."""
        if not windows:
            return
        plan = replace(plan, gentle=0)  # the heads are laid back with the broad tones
        bold = replace(plan, scale=1, timestep=self.timesteps()["x4"][facefit.SOURCE_CREATIVITY])
        plans = {}
        for i, w in windows.items():
            size = [side * facefit.SOURCE_SCALE * 2 for side in (w.w, w.h)]
            grid = self._grid(*size, bold)
            plans[i] = bold, grid
            if grid.tile_count > 1:
                tiled = replace(bold, tiling=api.TILING_FITTED, overlap=max(plan.overlap, facefit.REDRAW_OVERLAP))
                plans[i] = tiled, self._grid(*size, tiled)
        progress.total += sum(grid.tile_count for _, grid in plans.values())
        parts = {i: facefit.source_part(w, photo.shape[1], photo.shape[0]) for i, w in windows.items()}
        if plan.scale == facefit.SOURCE_SCALE:
            sources = {i: _cut_to_8bit(out[y0:y1, x0:x1]) for i, (x0, y0, x1, y1) in parts.items()}
        else:
            sources = self._parts_of_4x(cancel, photo, plan, parts, progress)
        for i, window in windows.items():
            enlarged = facefit.enlarged_source(sources[i], parts[i], window)
            large, _ = self._run(cancel, enlarged, *plans[i], progress)
            drawn[i] = facefit.keep_drawing(large, sources[i], parts[i], window, plan.scale)

    def _parts_of_4x(self, cancel, photo, plan, parts, progress):
        """Beside a 2x upscale: a 4x one, of which only the tiles under these parts are made."""
        library, (height, width) = self._api, photo.shape[:2]
        plan = replace(plan, scale=facefit.SOURCE_SCALE)
        grid = self._grid(width, height, plan)
        js = self._settings(plan, grid.tiling)
        with _image(library, photo) as image, _owned(library.srup_job_destroy) as job:
            library.check(library.srup_job_create(image, C.byref(js), C.byref(job)), "prepare the small faces")
            tiles = [t.index for t in self._tiles_in(grid) if any(
                facefit.needs_tile(p, (t.visible.x, t.visible.y, t.visible.width, t.visible.height)) for p in parts.values())]
            progress.total += len(tiles)
            cancel.check(self._tiles(cancel, job, progress, tiles), "draw the small faces")
            return {i: _cut_to_8bit(self._blend(cancel, job, part)) for i, part in parts.items()}

    def _tiles_in(self, grid):
        out = []
        for i in range(grid.tile_count):
            tile = api.srup_tile_info()
            tile.size = C.sizeof(tile)
            self._api.check(self._api.srup_grid_tile(C.byref(grid), i, 0, C.byref(tile)), "plan the tiles")
            out.append(tile)
        return out

    @contextmanager
    def _soft_parts(self, cancel, photo, out, plan, paint, heads, progress):
        """Where `out`, a 4x upscale, is to stay as soft as a 2x one (soft.py), and a function that makes it so and says whether
        it has. heads: the ones that may lie there. (None, None): nowhere."""
        if not heads:
            yield None, None
            return
        library, plan = self._api, replace(plan, scale=2)

        def attempt(function):
            """What fails here is a matter of the soft parts alone, and the upscale goes on without them."""
            left = progress.total - progress.done
            try:
                return function()
            except (SRUpError, MemoryError) as e:
                if isinstance(e, Cancelled) or getattr(e, "status", None) == api.E_DEVICE_LOST:
                    raise
                logging.warning("SR Upscale: blurred faces could not be kept soft. (%s)", e)
                progress.total = progress.done + left
                return None

        with (_image(library, photo) as image, _owned(library.srup_card_destroy) as card,
              _owned(library.srup_job_destroy) as laid):
            def blend(part):
                return self._blend(cancel, laid, part, mode=api.BLEND_PARTIAL)

            def lay():
                soft.lay(library, card, blend, found, out)
                return True

            found = attempt(lambda: self._find_soft(cancel, image, card, laid, blend, photo, out, plan, paint, heads, progress))
            yield found, lambda: attempt(lay)

    def _find_soft(self, cancel, image, card, laid, blend, photo, out, plan, paint, heads, progress):
        """The map of the soft parts, or None. laid: becomes a 2x upscale that has the tiles laid there and no others."""
        library, (height, width) = self._api, photo.shape[:2]
        library.check(library.srup_card_create(self._config.devices[0], C.byref(card)), "use the graphics card")
        grid = self._grid(width, height, plan)
        js, tiles = self._settings(plan, grid.tiling), self._tiles_in(grid)
        # The adapter that the 4x upscale has; without its colors, for here the lightness alone counts.
        entry = catalog.latest_upscale(catalog.list_colors(Path(self._config.app)), facefit.SOURCE_SCALE) if paint else None
        if entry and entry.scales & 2:
            js.upscale_adapter = entry.id.encode()
        finder = soft.Finder(width, height, heads, [(v.x // 2, v.y // 2, (v.x + v.width) // 2, (v.y + v.height) // 2)
                                                    for v in (t.visible for t in tiles)])
        with _owned(library.srup_job_destroy) as job:
            while True:
                in_photo, wanted = finder.next()
                for t in in_photo:
                    cancel.check()
                    finder.know_photo(t, soft.blur_of_photo(library, card, photo, finder.whole[t]))
                if in_photo:
                    continue  # that may call for more tiles: all of them in one run
                if not wanted:
                    break
                if not job:
                    library.check(library.srup_job_create(image, C.byref(js), C.byref(job)), "prepare the soft parts")
                progress.total += len(wanted)
                cancel.check(self._tiles(cancel, job, progress, wanted), "upscale the soft parts")
                for t in wanted:
                    cancel.check()
                    finder.know_seen(t, soft.compare(library, card, job, tiles[t], out, finder.whole[t]))
            if not finder.laid:
                return None
            library.check(library.srup_job_create(image, C.byref(js), C.byref(laid)), "prepare the soft parts")
            for t in finder.laid:
                with _owned(library.srup_tile_destroy) as tile:
                    library.check(library.srup_job_share_tile(job, t, C.byref(tile)), "keep a tile")
                    library.check(library.srup_job_take_tile(laid, t, tile), "keep a tile")
        return finder.map(soft.means_of(blend, finder.means_cells()))

    def _calm_skin(self, cancel, level, small, restore, out):
        """Skin tones (SkinTones.cpp) on the finished colors. small: a reduced copy of the picture before Restore Colors."""
        library = self._api
        cancel.check()
        in_full = restore(small.copy(), True)
        if ops.bw_measure(_to_8bit(in_full)).black_and_white:
            return  # there is no color of skin to correct
        if self._skin is None:
            model = C.c_void_p()
            library.check(library.srup_skin_model_load(str(catalog.skin_finder(self._config.app)), self._config.devices[0],
                                                       C.byref(model)), "load the network that finds skin")
            self._skin = model
        h, w = small.shape[:2]
        with _owned(library.srup_skin_map_destroy) as where:
            library.check(library.srup_skin_find(self._skin, _fp(in_full), w, h, C.byref(where)), "find the skin")
            correction = api.srup_skin_correction()
            library.srup_skin_correction_init(C.byref(correction))
            library.check(library.srup_skin_measure(where, _fp(restore(small)), w, h, api.SKIN_LEVEL[level],
                                                    C.byref(correction)), "measure the skin")
            library.check(library.srup_skin_apply(where, C.byref(correction), _fp(out), out.shape[1], out.shape[0],
                                                  0, 0, 0, 0), "correct the skin")

    # ---- a photo painted before its upscale

    def _judge(self, rgb8, colors, measure):
        """Whether the picture's colors are restored: the kind of model (None: they are not), its weight, and what the
        small model for faded prints has said."""
        if colors is None or colors.mode == "never":
            return None, 0.0, None
        kind, weight, transform = colors.entry.kind, 0.0, None
        if kind == "restore-fast":
            with _image(self._api, rgb8) as image:
                transform = _color_transform(self._api, colors.entry.path, image)
            weight = _color_weight(colors.mode, transform)
        elif kind == "restore-adapter":
            weight = 1.0 if colors.mode == "always" else self._faded(rgb8)
            if weight is None:
                weight = 0.0 if measure.black_and_white else 1.0
        elif kind in ("colorize-fast", "colorize-adapter"):
            weight = _colorize_weight(colors.mode, measure.residue)
            if colors.keep_tone >= 1:
                weight = 0.0  # nothing of the new colours would remain
        elif kind in _PAINT_KINDS:
            weight = float(_wants_paint(colors, measure, lambda: self._faded(rgb8) or 0.0))
        else:
            raise SRUpError(f"'{colors.entry.name}' is not a colour model.")
        return (kind if weight > 0 else None), weight, transform

    def _painter(self, cancel, colors, measure, seen):
        """The one look of a signal or a style at the photo."""
        entry = colors.entry
        grey = _painter_sees_grey(colors.treat_as, entry, _adapter_info(self._api, entry.path).pass_input, measure)
        info, size, planes, curve = self._adapter_pass(cancel, entry.path, seen, grey)
        if entry.redraws:
            strength = 0.0 if entry.to_grey else colors.strength
        else:  # colors made from a black-and-white copy are all there are
            strength = 1.0 if grey else colors.strength
        return Painted(info, size, planes, curve, grey, entry.redraws, entry.to_grey, colors.contrast, strength,
                       grain_amount=colors.grain if entry.to_grey else 0.0)

    def _draw(self, cancel, entry, paint, plain, rgb, creativity, progress):
        """The painted photo drawn anew, in its own size and in 8 bits' steps. plain: the same without the touch-up."""
        library = self._api
        np.clip(rgb, 0, 1, out=rgb)
        if plain is None:
            plain = rgb
        else:
            np.clip(plain, 0, 1, out=plain)
        self._hold_tiles_adapter(cancel, entry.path)
        before = rgb.copy() if paint.grain_amount > 0 else None
        base, planned, gentle = progress.done, 0, C.c_int32()

        def on_step(_, done, total):
            nonlocal planned
            progress.total += total - planned
            planned = total
            progress.tick(base + done)

        callback = api.STEP_FN(cancel.guard(on_step))
        cancel.check(library.srup_engine_draw_toned_photo(
            self._engine, C.byref(paint.info), _fp(plain), _fp(rgb), rgb.shape[1], rgb.shape[0], creativity,
            C.byref(gentle), callback, None, cancel.token), "draw the photo")
        paint.gentle = gentle.value
        if before is not None:
            paint.keep_grain(library, before, rgb)
        return _to_8bit(rgb).astype(np.float32) / 255

    def _hold_tiles_adapter(self, cancel, path):
        """The engine holds one adapter for the tiles, beside the one that looks at whole photos."""
        if self._tiles_adapter != str(path):
            self._tiles_adapter = None
            cancel.check(self._api.srup_engine_set_upscale_adapter(self._engine, str(path), cancel.token),
                         "load the adapter")
            self._tiles_adapter = str(path)

    def _hold_colors(self, job, paint, held, tiles):
        """The upscale keeps the colors it was given: `held`, or the signal's own."""
        library, hold = self._api, api.srup_color_hold()
        library.srup_color_hold_init(C.byref(hold))
        planes = paint.planes if held is None else held
        hold.ab = _fp(planes)
        hold.width, hold.height = paint.size
        if tiles:
            numbers = _adapter_info(library, tiles.path).numbers
            hold.sigma, hold.gain = numbers[0], numbers[1]
        library.check(library.srup_job_hold_colors(job, C.byref(hold)), "hold the colors")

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
        if info.kind != api.ADAPTER_TONE:
            curve = api.srup_restore_curve()
            library.srup_restore_curve_init(C.byref(curve))
        library.check(library.srup_adapter_make_fields(C.byref(info), _fp(seen), _fp(made), sw, sh, _fp(fields),
                                                       fields.size, None if curve is None else C.byref(curve)),
                      "make the fields")
        return info, (fw.value, fh.value), fields, curve

    def _heal(self, cancel, rgb8, tones, grey):
        """The tone adapter's pass. Returns a function: the photo, as floats, with the tones recovered as far as asked; or
        another array of it, which is changed in place."""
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

        def healed(highlights, shadows, out=None):
            out = rgb.copy() if out is None else out
            o.highlights, o.shadows = highlights, shadows
            library.check(library.srup_tone_apply(_fp(fields), fw, fh, C.byref(o), _fp(out), w, h), "recover the tones")
            return out
        return healed

    def _faded(self, rgb8):
        """How much the first small colour model would correct the picture in Auto, 0..1; None: there is no such model."""
        library = self._api
        for entry in catalog.list_colors(Path(self._config.app)):
            if entry.kind != "restore-fast":
                continue
            with _image(library, rgb8) as image:
                try:
                    return _color_weight("auto", _color_transform(library, entry.path, image))
                except SRUpError:
                    continue  # the app does not list a model it cannot load
        return None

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
