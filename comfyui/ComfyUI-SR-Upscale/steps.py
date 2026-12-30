"""The app's steps on the photo before its upscale, and on the picture after it, that the engine's library computes on the CPU:
the touch-up's sliders, a painted photo's colors, its film grain. Ported from src/app/TouchPicture.cpp and ImageOps.cpp.

Pictures are contiguous H x W x 3 float32 arrays and are changed in place. Values may leave 0..1 between the steps.
"""
import ctypes as C
from dataclasses import dataclass, replace

import numpy as np

from .api import FP
from . import api

_ROWS = 256  # so many rows at a time where buffers beside the photo are needed


def fp(array):
    return array.ctypes.data_as(FP)


# ---- the touch-up's sliders ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Touch:
    """-100..100 each, 0: no change."""
    auto_levels: bool = False
    brightness: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    saturation: float = 0.0
    vibrance: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0

    @property
    def tones(self):
        """Whether a slider is used that comes before the colors are restored."""
        return bool(self.auto_levels or self.brightness or self.contrast or self.highlights or self.shadows)

    @property
    def colors(self):
        """And one that comes after."""
        return bool(self.saturation or self.vibrance or self.warmth or self.tint)


def measure_light(library, rgb8, handle):
    """What the tones need to know of the photo as it is: into `handle`, which the caller destroys."""
    rgb = rgb8.astype(np.float32) / 255
    library.check(library.srup_touch_measure_create(fp(rgb), rgb.shape[1], rgb.shape[0], C.byref(handle)),
                  "measure the light")


def touch_tones(library, light, touch, rgb):
    o = api.srup_touch_tones()
    library.srup_touch_tones_init(C.byref(o))
    o.auto_levels = int(touch.auto_levels)
    o.brightness, o.contrast, o.highlights, o.shadows = touch.brightness, touch.contrast, touch.highlights, touch.shadows
    library.check(library.srup_touch_tones_apply(light, C.byref(o), fp(rgb), rgb.shape[1], rgb.shape[0]),
                  "change the tones")


def _lay_colors(library, rgb, color=None, **sliders):
    o = api.srup_touch_colors()
    library.srup_touch_colors_init(C.byref(o))
    for name, value in sliders.items():
        setattr(o, name, value)
    if color is not None:
        o.color = fp(color)
    library.check(library.srup_touch_colors_apply(C.byref(o), fp(rgb), rgb.shape[1], rgb.shape[0]), "change the colors")


def _lab(library, rgb):
    out = np.empty_like(rgb)
    library.check(library.srup_lab_from_rgb(fp(rgb), fp(out), rgb.shape[0] * rgb.shape[1]), "measure the colors")
    return out


def _row_means(values, cells):
    """Each row of `values` (h x w x 3) averaged over so many cells: a pixel counts with the part of the cell it covers."""
    h, w = values.shape[:2]
    summed = np.concatenate([np.zeros((h, 1, 3)), np.cumsum(values, axis=1, dtype=np.float64)], axis=1)
    edge = np.arange(cells + 1) * w
    at, rest = edge // cells, (edge % cells / cells)[None, :, None]
    beyond = np.concatenate([values, np.zeros((h, 1, 3))], axis=1)  # the last edge has no pixel after it, and no rest
    total = summed[:, at] + rest * beyond[:, at]
    return np.diff(total, axis=1) * (cells / w)


def touch_colors(library, touch, rgb, painted=None, strength=1.0):
    """The sliders for the colors (ApplyTouchColors), after a signal has painted the photo or without. Returns the colors
    that the upscale is to hold instead of the signal's own; None: those, and `strength` is not in the photo yet."""
    if painted is not None and painted.to_grey:  # its picture is gray, whatever is left in the pixels
        touch = replace(touch, saturation=0.0, vibrance=0.0)
    if not touch.colors:
        return None
    sliders = {name: getattr(touch, name) for name in ("saturation", "vibrance", "warmth", "tint")}
    if painted is None:
        _lay_colors(library, rgb, **sliders)
        return None

    h, w = rgb.shape[:2]
    cw, ch = painted.size
    strength = min(max(strength, 0.0), 1.0)
    scales = bool(touch.saturation or touch.vibrance)
    every = np.float32(1 + touch.saturation / 100)  # of a gray pixel, which has no ratio; and at -100
    sums = np.zeros((ch, cw, 3))
    for y0 in range(0, h, _ROWS):
        part = rgb[y0:y0 + _ROWS]
        rows = part.shape[0]
        if strength < 1:  # the signal's colors made paler, below the sliders
            pale = np.zeros_like(part)
            pale[..., 2] = 1 - strength
            _lay_colors(library, part, color=pale)
        before = _lab(library, part)
        times = np.ones(part.shape[:2], np.float32)
        if scales:  # these two multiply: what they do to a pixel is done to the colors to hold as well
            scaled = part.copy()
            _lay_colors(library, scaled, saturation=touch.saturation, vibrance=touch.vibrance)
            scaled = _lab(library, scaled)
            own = np.hypot(before[..., 1], before[..., 2])
            no_ratio = (own < 0.5) | (every == 0)
            times = np.where(no_ratio, every, np.hypot(scaled[..., 1], scaled[..., 2]) / np.where(no_ratio, 1, own))
        _lay_colors(library, part, **sliders)
        after = _lab(library, np.clip(part, 0, 1))  # as the engine will see it
        change = np.stack([after[..., 1] - times.astype(np.float64) * before[..., 1],
                           after[..., 2] - times.astype(np.float64) * before[..., 2],
                           1 - times.astype(np.float64)], axis=-1)
        line = _row_means(change, cw)
        first, last = y0 * ch // h, ((y0 + rows) * ch - 1) // h
        cell, row = np.arange(first, last + 1)[:, None], np.arange(y0, y0 + rows)[None, :]
        share = np.minimum((cell + 1) * h, (row + 1) * ch) - np.maximum(cell * h, row * ch)
        sums[first:last + 1] += np.tensordot(np.maximum(share, 0) / h, line, axes=1)
    own = 0.0 if painted.to_grey else strength
    left = (1 - np.minimum(sums[..., 2], 1)) * own
    planes = painted.planes[:2 * ch * cw].reshape(2, ch, cw)
    return (left * planes + np.moveaxis(sums[..., :2], -1, 0)).astype(np.float32)


# ---- a photo painted before its upscale ------------------------------------------------------------------------------

@dataclass
class Painted:
    """What a signal or a style has made of a photo."""
    info: object
    size: tuple  # of the planes: width, height
    planes: np.ndarray
    curve: object
    grey: bool  # it was shown the photo without its colors
    redraws: bool
    to_grey: bool
    contrast: float
    strength: float  # of its colors, still to be laid on after the upscale
    gentle: int = 0  # how the tiles of a photo that was drawn anew are to be made
    grain: np.ndarray | None = None
    grain_amount: float = 0.0

    def lay(self, library, rgb):
        """The colors on the photo, before its upscale."""
        library.check(library.srup_paint_apply(C.byref(self.info), fp(self.planes), *self.size, C.byref(self.curve), fp(rgb),
                                               rgb.shape[1], rgb.shape[0]), "paint the photo")

    def finish(self, library, rgb):
        """What is left to do on the upscale: the contrast it proposes, and Recolor strength."""
        h, w = rgb.shape[:2]
        contrast = min(max(self.contrast, 0.0), 1.0)
        curve = None
        if self.redraws:
            o = api.srup_paint_tones_options()
            library.srup_paint_tones_options_init(C.byref(o))
            o.contrast, o.painted = contrast, 1
            library.check(library.srup_paint_tones(C.byref(self.info), fp(self.planes), *self.size, C.byref(self.curve),
                                                   C.byref(o), fp(rgb), w, h), "change the tones")
        elif not self.grey and contrast > 0:  # shown a photo's own colors, it makes them stronger than they were
            curve = C.byref(self.curve)
        strength = min(max(self.strength, 0.0), 1.0)
        if curve is not None or strength != 1:
            library.check(library.srup_contrast_apply(curve, contrast, strength, fp(rgb), w, h), "change the contrast")

    def keep_grain(self, library, photo, drawn):
        h, w = photo.shape[:2]
        grain = np.empty((h, w), np.int8)
        library.check(library.srup_make_grain(fp(photo), w, h, fp(drawn), w, h, grain.ctypes.data_as(C.POINTER(C.c_int8))),
                      "measure the film grain")
        self.grain = grain

    def lay_grain(self, library, rgb):
        o = api.srup_grain_options()
        library.srup_grain_options_init(C.byref(o))
        o.amount = min(max(self.grain_amount, 0.0), 1.0)
        library.check(library.srup_grain_apply(self.grain.ctypes.data_as(C.POINTER(C.c_int8)), self.grain.shape[1],
                                               self.grain.shape[0], C.byref(o), fp(rgb), rgb.shape[1], rgb.shape[0]),
                      "lay on the film grain")
