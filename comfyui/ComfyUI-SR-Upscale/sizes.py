"""At which size a picture is worked on and handed on: Output size and Auto scale, True size, Ultra upscale.

Ported from src/app/OutputSize.cpp, TrueSize.cpp and Ultra.cpp, and SavedSize of MainWindow.OutputSize.cpp. Sizes are (width, height).
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from . import ops


def _round(v):
    return int(max(1.0, math.floor(v + 0.5)))


def _settings(resize):
    return resize.mode, resize.width, resize.height, resize.fit, resize.condition


def upscaled(size, scale):
    return size[0] * scale, size[1] * scale


def least(a, b):
    return min(a[0], b[0]), min(a[1], b[1])


# ---- Output size -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Output:
    mode: str = "upscaled"  # or "original", or one with a number: "longest", "shortest", "width", "height", "area"
    pixels: int = 1920  # of a side; of "area" the side of a square with so many pixels

    @property
    def numbered(self):
        return self.mode not in ("upscaled", "original")


AS_UPSCALED = Output()


def _shaped(w, h, out):
    n = out.pixels
    if out.mode == "area":
        return _round(n * math.sqrt(w / h)), _round(n * math.sqrt(h / w))
    if out.mode == "width" or (out.mode == "longest" and w >= h) or (out.mode == "shortest" and w <= h):
        return _round(n), _round(n * h / w)
    return _round(n * w / h), _round(n)


def output_target(source, resize, out):
    """What is asked for, in the shape of what the result shows of the photo; None: no size with a number.
    resize: the settings of Resize Before, or None."""
    if not out.numbered or not source[0] or not source[1]:
        return None
    if resize is None:
        return _shaped(*map(float, source), out)
    how = _settings(resize)
    if resize.mode == "width_height" and resize.fit == "stretch":  # the photo has another shape then
        size = ops.target_size(*source, *how)
        if size != source:
            return _shaped(*map(float, size), out)
    return _shaped(*ops.source_region(*source, *how)[2:], out)


def reaches(size, scale, out):
    """Whether an upscale of `size` by `scale` is as large as asked for."""
    w, h, n = size[0] * scale, size[1] * scale, out.pixels
    if out.mode == "area":
        if float(w) * h >= float(n) * n:
            return True
        to = _shaped(float(w), float(h), out)  # its sides are whole pixels, and can have a little less
        return w >= to[0] and h >= to[1]
    return {"longest": max(w, h), "shortest": min(w, h), "width": w, "height": h}.get(out.mode, n) >= n


def output_of(source, resize, out, size, scale):
    """The size of the result, of an upscale of `size` by `scale`: as asked for, or that of the upscale where this is smaller."""
    made, target = upscaled(size, scale), output_target(source, resize, out)
    return made if target is None or not reaches(size, scale, out) else least(target, made)


def pick_scale(size, out, can):
    """Auto: the smallest scale that reaches the size, else the largest of those in `can`."""
    for scale in sorted(can):
        if reaches(size, scale, out):
            return scale
    return max(can)


# ---- True size: which plan ---------------------------------------------------------------------------------------

_LIMIT = 0.6  # a measured share of this or more: the photo is sharp enough and stays as it is
_LEAST_EDGES = 60  # with fewer edges than this nothing is known
_CLOSE_ENOUGH = 0.9  # of the size asked for; a result this near it is not worth another pass
_SECOND = {2: (1.0, 0.17), 4: (1.0, 0.134)}  # by the scale of the second pass: the blur before it, and its timestep


@dataclass(frozen=True)
class Measure:
    edges: int = 0  # clear ones that were found
    share: float = 1.0  # of the side length that holds the detail


@dataclass(frozen=True)
class TrueSize:
    photo: tuple  # its size as it is
    input: tuple  # the photo reduced
    second: int  # the scale of the second pass, 2 or 4; 0: there is none. The first is always 4x
    made: tuple  # what the last pass gives

    @property
    def blur(self):
        return _SECOND[self.second][0]

    @property
    def timestep(self):
        return _SECOND[self.second][1]


def _true_size_aim(photo, scale, out):
    return output_of(photo, None, out, photo, scale) if out.numbered and photo[0] and photo[1] else None


def plan_true_size(photo, scale, measure, share=0.0, out=AS_UPSCALED):
    """For a result `scale` times the photo's size, or of the size that `out` asks for. share: set by hand, else 0 for the
    measured one. None: the photo stays as it is."""
    by_hand = share > 0
    if not by_hand and measure.edges < _LEAST_EDGES:
        return None
    wanted = share if by_hand else measure.share
    if wanted >= (1.0 if by_hand else _LIMIT) or not photo[0] or not photo[1]:
        return None
    aim, tiny = _true_size_aim(photo, scale, out), 1e-9
    times = max(aim[0] / photo[0], aim[1] / photo[1]) if aim else float(scale)
    least_size = _CLOSE_ENOUGH * times
    kept = max(wanted, (times if aim else least_size) / 16)
    factor = 4 if kept * 4 >= least_size - tiny else 8 if kept * 8 >= least_size - tiny else 16
    if aim:
        kept = max(kept, min(1.0, times / factor))

    def side(n, to):  # rounded up where the size asked for would come out a pixel short
        return max(1, math.floor(n * kept + 0.5), min(n, (to + factor - 1) // factor))

    size = side(photo[0], aim[0] if aim else 0), side(photo[1], aim[1] if aim else 0)
    return TrueSize(photo, size, 0 if factor == 4 else factor // 4, upscaled(size, factor))


def true_size_result(plan, scale, out):
    """The size of the result where True size has made the photo smaller."""
    aim, full = _true_size_aim(plan.photo, scale, out), least(upscaled(plan.photo, scale), plan.made)
    if aim:
        return least(aim, plan.made)
    return least(plan.photo, full) if out.mode == "original" else full


# ---- Ultra upscale -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ultra:
    result: tuple  # of the last pass
    shrink: int  # the last pass works at so many times that


def plan_ultra(photo, scale, sized=None):
    """photo: as it is upscaled, after Resize Before. sized: the plan of True size for 4x, or None."""
    smaller = 4 // scale
    made = sized.made if sized else upscaled(photo, 4)
    if sized:  # what it makes can be a little less than 4x: then no more than leaves enough
        asked = upscaled(sized.photo, scale)
        while smaller > 1 and (made[0] // smaller < asked[0] or made[1] // smaller < asked[1]):
            smaller //= 2
    return Ultra((made[0] // smaller, made[1] // smaller), 2 * smaller)


# ---- all of it together ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Plan:
    """What is done to one photo."""
    scale: int  # as asked for, 16 too; that of Auto is picked
    result: tuple  # the size of the finished picture
    sized: TrueSize | None = None
    ultra: Ultra | None = None

    @property
    def first(self):
        """The scale of the first pass."""
        return 4 if self.scale == 16 or self.sized or self.ultra else self.scale


def plan(source, size, resize, scale, out, measure=None, share=0.0, ultra=False, can=(1, 2, 4)):
    """source: the size of the photo as it came in; size: after Resize Before, whose settings `resize` is, or None. scale: 0 is
    Auto, which picks one of those in `can`. measure: with True size, which takes the place of Resize Before; share: see
    plan_true_size(). Nothing is ever enlarged to reach a size."""
    if not scale:
        scale = pick_scale(size, out, can)
    sized = None
    if measure is not None:  # before the last pass of Ultra upscale all is as for 4x, whatever is asked for
        sized = plan_true_size(size, 4, measure, share) if ultra else plan_true_size(size, scale, measure, share, out)
    last = plan_ultra(size, scale, sized) if ultra else None
    made = last.result if last else sized.made if sized else upscaled(size, scale)
    if sized:
        result = least(true_size_result(sized, scale, out), made)
    elif out.mode == "original":
        result = source if resize is None else ops.original_size(*source, *_settings(resize))
    else:
        result = output_of(source, resize, out, size, scale)
    return Plan(scale, result, sized, last)


# ---- True size: how much detail a photo has ----------------------------------------------------------------------
# Edges are looked for in the photo and in two smaller copies, and each is compared with steps blurred by known amounts.

def _gaussian(plane, sigma):
    """Mirrored at the edges, the edge pixel twice; summed up in doubles."""
    reach = int(4 * sigma + 0.5)
    weight = [math.exp(-0.5 * i * i / (sigma * sigma)) for i in range(reach + 1)]
    total = 0.0
    for i, v in enumerate(weight):
        total += v * (2 if i else 1)
    weight = [v / total for v in weight]
    h, w = plane.shape

    def mirrored(first, end, n):
        i = torch.arange(first, end) % (2 * n)
        return torch.where(i < n, i, 2 * n - 1 - i)

    out, cols = torch.empty_like(plane), mirrored(-reach, w + reach, w)
    for y0, y1 in ops.bands(h, w):
        n = y1 - y0
        rows = plane.index_select(0, mirrored(y0 - reach, y1 + reach, h)).double()
        down = rows[reach:reach + n] * weight[0]
        for i in range(1, reach + 1):
            down += (rows[reach - i:reach - i + n] + rows[reach + i:reach + i + n]) * weight[i]
        wide = down.float().index_select(1, cols).double()
        across = wide[:, reach:reach + w] * weight[0]
        for i in range(1, reach + 1):
            across += (wide[:, reach - i:reach - i + w] + wide[:, reach + i:reach + i + w]) * weight[i]
        out[y0:y1] = across.float()
    return out


def _lanczos(size, to):
    """Source pixels and weights for each pixel of the copy: two (taps, to) tensors."""
    scale = size / to
    wide = max(1.0, scale)
    support = 3 * wide
    centre = (np.arange(to) + 0.5) * scale
    first = np.maximum(0, np.trunc(centre - support + 0.5).astype(np.int64))
    end = np.minimum(size, np.trunc(centre + support + 0.5).astype(np.int64))
    at = first + np.arange(int((end - first).max()))[:, None]
    x = (at + 0.5 - centre) / wide

    def sinc(v):
        v = np.where(v == 0, 1.0, v * math.pi)
        return np.sin(v) / v

    weight = np.where(x == 0, 1.0, sinc(x) * sinc(x / 3))
    weight = np.where((at < end) & (x > -3) & (x < 3), weight, 0.0)
    weight = weight / np.cumsum(weight, axis=0)[-1]
    return torch.from_numpy(np.minimum(at, size - 1)), torch.from_numpy(weight)


def _reduced(plane, share):
    h, w = plane.shape
    to_w, to_h = max(8, round(w * share)), max(8, round(h * share))  # round: halves to even, as nearbyint
    at, weight = _lanczos(w, to_w)
    across = torch.empty((h, to_w), dtype=torch.float32)
    for y0, y1 in ops.bands(h, w):
        rows, total = plane[y0:y1].double(), torch.zeros((y1 - y0, to_w), dtype=torch.float64)
        for k in range(at.shape[0]):
            total += rows.index_select(1, at[k]) * weight[k]
        across[y0:y1] = total.float()
    at, weight = _lanczos(h, to_h)
    out = torch.empty((to_h, to_w), dtype=torch.float32)
    for y0, y1 in ops.bands(to_h, to_w):
        total = torch.zeros((y1 - y0, to_w), dtype=torch.float64)
        for k in range(at.shape[0]):
            total += across.index_select(0, at[k, y0:y1]).double() * weight[k, y0:y1, None]
        out[y0:y1] = total.float()
    return out


def _quantile(values, q):
    v = np.sort(np.asarray(values, np.float64))
    at = q * (len(v) - 1)
    i = int(at)
    return float(v[i] + (v[i + 1] - v[i]) * (at - i)) if i + 1 < len(v) else float(v[-1])


def _slopes(p):
    """Across and down at each pixel, one-sided at the border."""
    gx, gy = np.empty_like(p), np.empty_like(p)
    gx[:, 1:-1] = (p[:, 2:] - p[:, :-2]) / 2
    gx[:, 0], gx[:, -1] = p[:, 1] - p[:, 0], p[:, -1] - p[:, -2]
    gy[1:-1] = (p[2:] - p[:-2]) / 2
    gy[0], gy[-1] = p[1] - p[0], p[-1] - p[-2]
    return gx, gy


def _blocks(a, size, top=0, left=0, down=None, across=None):
    """(down, across, size * size): the pixels of each block, row by row."""
    down = a.shape[0] // size if down is None else down
    across = a.shape[1] // size if across is None else across
    part = a[top:top + down * size, left:left + across * size]
    return part.reshape(down, size, across, size).transpose(0, 2, 1, 3).reshape(down, across, size * size)


def _grain(plane, steep):
    """How far the finest detail goes up and down in the flattest fifth of the blocks."""
    if min(plane.shape) < 16:
        return 0.0
    d = _blocks(plane.double().numpy() - _gaussian(plane, 1.0).double().numpy(), 16)
    slope = _blocks(steep, 16).astype(np.float64).mean(axis=2)
    spread = np.sqrt(np.maximum(0.0, (d * d).mean(axis=2) - d.mean(axis=2) ** 2))
    return _quantile(spread[slope <= _quantile(slope.ravel(), 0.2)], 0.5)


_WIDTHS, _SHIFTS, _ACROSS, _ALONG = 22, 7, 33, 5


def _steps():
    """Steps blurred by known amounts, seen through the window that an edge of the photo is looked at through."""
    at = [-8 + 0.5 * i for i in range(_ACROSS)]
    window = [math.exp(-0.5 * (v / 3.6) ** 2) for v in at]
    total = 0.0
    for v in window:
        total += v
    window = [v / total for v in window]
    widths, matched = [], np.empty((_WIDTHS * _SHIFTS, _ACROSS), np.float32)
    for k in range(_WIDTHS):
        widths.append(round(0.36 * 1.13 ** k * 1000) / 1000)
        for s in range(_SHIFTS):
            v = [0.5 * math.erfc(-(a - (-1.5 + 0.5 * s)) / widths[k] / math.sqrt(2)) for a in at]
            mean = square = 0.0
            for a, b in zip(v, window):
                mean += a * b
            v = [a - mean for a in v]
            for a, b in zip(v, window):
                square += a * a * b
            matched[k * _SHIFTS + s] = [a / math.sqrt(square) * b for a, b in zip(v, window)]
    return np.array(at), np.array(window), np.array(widths), matched.astype(np.float64)


_STEPS = _steps()


def _at(p, y, x):
    """Between the pixels."""
    h, w = p.shape
    y, x = np.clip(y, 0.0, h - 1.0), np.clip(x, 0.0, w - 1.0)
    y0, x0 = y.astype(np.int64), x.astype(np.int64)
    y1, x1, fy, fx = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1), y - y0, x - x0
    return ((p[y0, x0] * (1 - fx) + p[y0, x1] * fx) * (1 - fy)
            + (p[y1, x0] * (1 - fx) + p[y1, x1] * fx) * fy).astype(np.float32)


def _edges_of(plane, share, cell, narrowest, widest):
    """The steepest place of each cell, if what lies across it is one clear step: (y, x, width) in pixels of the photo."""
    steps_at, window, widths, matched = _STEPS
    h, w = plane.shape
    margin = max(10, int(0.035 * max(w, h)))
    down, across = int((h - 2 * margin) / cell), int((w - 2 * margin) / cell)
    if h <= 2 * margin or w <= 2 * margin or down < 2 or across < 2:
        return np.empty((0, 3))
    soft = _gaussian(plane, 2.0).numpy()
    gx, gy = _slopes(soft)
    steep = np.hypot(gx, gy)
    contrast = max(9.0, 3.0 * _grain(plane, steep))
    cells = _blocks(steep, cell, margin, margin, down, across).reshape(-1, cell * cell)
    first = cells.argmax(axis=1)
    keep = cells[np.arange(len(cells)), first] > np.float32(0.6)
    number, first = np.nonzero(keep)[0], first[keep]
    ey, ex = margin + number // across * cell + first // cell, margin + number % across * cell + first % cell
    steepest = steep[ey, ex].astype(np.float64)
    ux, uy = gx[ey, ex] / steepest, gy[ey, ex] / steepest
    p, line = plane.numpy(), np.zeros((len(ey), _ACROSS))
    for t in range(-_ALONG, _ALONG + 1):
        line += _at(p, ey[:, None] + uy[:, None] * steps_at + (ux * t)[:, None],
                    ex[:, None] + ux[:, None] * steps_at - (uy * t)[:, None])
    line /= 2 * _ALONG + 1
    mean, square = np.zeros(len(ey)), np.zeros(len(ey))
    for i in range(_ACROSS):
        mean += line[:, i] * window[i]
    line -= mean[:, None]
    for i in range(_ACROSS):
        square += line[:, i] * line[:, i] * window[i]
    spread = np.sqrt(square)
    fit = np.zeros((len(ey), len(matched)))
    for i in range(_ACROSS):
        fit += line[:, i, None] * matched[None, :, i]
    of = fit.argmax(axis=1) if len(ey) else np.zeros(0, np.int64)
    width = widths[of // _SHIFTS]
    clear = ((2 * spread > contrast) & (fit[np.arange(len(ey)), of] / np.maximum(spread, 1e-6) > 0.975)
             & (width >= narrowest) & (width < widest))
    return np.stack([ey, ex, width], axis=1)[clear] / share


def _share_of(width):
    """The size at which edges of this width would be as sharp as a true photo's."""
    return min(1.0, 0.45 / math.sqrt(max(width * width - 0.42, 0.001))) if width > 0 else 1.0


def judge_edges(edges, width, height):
    fifth = _quantile(edges[:, 2], 0.2) if len(edges) >= 12 else 0.0
    # A photo can be soft in most places and sharp where it matters: the sharpest of 24 areas may speak against the rest.
    across, down = (6, 4) if width >= height else (4, 6)
    area = np.minimum((edges[:, 0] * down / height).astype(np.int64), down - 1) * across
    area += np.minimum((edges[:, 1] * across / width).astype(np.int64), across - 1)
    sharpest = 0.0
    for i in range(across * down):
        there = edges[area == i, 2]
        if len(there) >= 8:
            w = _quantile(there, 0.3)
            if sharpest == 0 or w < sharpest:
                sharpest = w
    by_fifth, by_area = _share_of(fifth), _share_of(sharpest)
    return Measure(len(edges), by_area if by_area > 1.3 * by_fifth else by_fifth)


def measure_true_size(rgb8):
    height, width = rgb8.shape[:2]
    if width < 32 or height < 32:
        return Measure()
    full = torch.empty((height, width), dtype=torch.float32)
    for y0, y1 in ops.bands(height, width):
        band = torch.from_numpy(np.ascontiguousarray(rgb8[y0:y1], dtype=np.float32))
        full[y0:y1] = band[..., 0] * ops.f32(.299) + band[..., 1] * ops.f32(.587) + band[..., 2] * ops.f32(.114)
    # Up to 2.4 pixels wide they are measured in the photo itself, wider ones in smaller copies, where they are as narrow.
    edges = [_edges_of(full, 1.0, 36, 0, 2.4), _edges_of(_reduced(full, 0.5), 0.5, 24, 1.2, 2.4),
             _edges_of(_reduced(full, 0.25), 0.25, 24, 1.2, 9)]
    return judge_edges(np.concatenate(edges), width, height)
