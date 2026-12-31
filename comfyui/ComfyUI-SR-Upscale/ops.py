"""The app's own image operations, ported from src/app/ImageOps.cpp, Sizes.cpp, Grey.cpp, Compose.cpp, Blur.cpp
and src/video/Modes.cpp.

Images are H x W x 3 numpy arrays, uint8 or float32 0..1. Inputs are never modified. The arithmetic keeps the C++
order and types (float32 per element, double for the statistics), so results match the app's.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

_BAND = 1 << 20  # elements per band: bounds the temporaries


def _tensor(a, dtype=np.float32):
    a = np.ascontiguousarray(a, dtype=dtype)
    if not a.flags.writeable:  # torch.from_numpy refuses to promise not to write
        a = a.copy()
    return torch.from_numpy(a)


def _band_rows(width):
    return max(1, _BAND // max(1, width * 3))


def bands(height, width):
    step = _band_rows(width)
    for y in range(0, height, step):
        yield y, min(height, y + step)


# ---- filters ---------------------------------------------------------------------------------------------------

def _convolve(x, weights, dilation):
    """Separable symmetric kernel (weights[0] is the centre), taps `dilation` apart, edges repeated."""
    h, w = x.shape[:2]
    pad = (len(weights) - 1) * dilation

    def taps(p, axis, n):
        acc = p.narrow(axis, pad, n) * weights[0]
        for k in range(1, len(weights)):
            pair = p.narrow(axis, pad - k * dilation, n) + p.narrow(axis, pad + k * dilation, n)
            acc += pair.mul_(weights[k])  # multiply then add: no fused rounding, as in the C++
        return acc

    # Index clamping rather than replicate padding, which refuses a pad larger than the picture.
    cols = torch.arange(-pad, w + pad).clamp_(0, w - 1)
    tmp = torch.empty_like(x)
    for y0, y1 in bands(h, w):
        tmp[y0:y1] = taps(x[y0:y1].index_select(1, cols), 1, w)
    out = torch.empty_like(x)
    for y0, y1 in bands(h, w):
        rows = torch.arange(y0 - pad, y1 + pad).clamp_(0, h - 1)
        out[y0:y1] = taps(tmp.index_select(0, rows), 0, y1 - y0)
    return out


def f32(v):
    return float(np.float32(v))


def _gaussian(x, sigma):
    radius = max(1, math.ceil(3.0 * sigma))
    w = [f32(math.exp(-0.5 * k * k / (sigma * sigma))) for k in range(radius + 1)]
    total = 0.0
    for k, v in enumerate(w):
        total += v if k == 0 else 2.0 * v
    return _convolve(x, [f32(v / total) for v in w], 1)


def _atrous(x, dilation):
    return _convolve(x, [0.5, 0.25], dilation)


def _bilateral(x, radius=3, sigma_s=1.5, sigma_r=0.08):
    """7 x 7, range weight on the luma difference. numpy in threads, one row band each."""
    src = x.numpy()
    h, w = src.shape[:2]
    out = np.empty_like(src)
    spatial = [[np.float32(math.exp(-0.5 * (dx * dx + dy * dy) / (sigma_s * sigma_s)))
                for dx in range(-radius, radius + 1)] for dy in range(-radius, radius + 1)]
    lut = np.array([math.exp(-0.5 * (i / 4096) / (sigma_r * sigma_r)) for i in range(4096)], dtype=np.float32)
    cols = np.clip(np.arange(-radius, w + radius), 0, w - 1)
    step = max(1, (1 << 17) // w)  # small bands stay in the cache
    cr, cg, cb = np.float32(0.299), np.float32(0.587), np.float32(0.114)

    def band(y0):
        y1 = min(h, y0 + step)
        rows = np.clip(np.arange(y0 - radius, y1 + radius), 0, h - 1)
        pad = src[rows[:, None], cols[None, :]]
        planes = [np.ascontiguousarray(pad[:, :, c]) for c in range(3)]
        luma = planes[0] * cr
        luma += planes[1] * cg
        luma += planes[2] * cb
        shape = (y1 - y0, w)
        centre = luma[radius:radius + shape[0], radius:radius + w]
        acc = [np.zeros(shape, np.float32) for _ in range(3)]
        wsum = np.zeros(shape, np.float32)
        d = np.empty(shape, np.float32)
        wt = np.empty(shape, np.float32)
        idx = np.empty(shape, np.intp)
        prod = np.empty(shape, np.float32)
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                window = (slice(dy, dy + shape[0]), slice(dx, dx + w))
                np.subtract(luma[window], centre, out=d)
                np.multiply(d, d, out=d)
                d *= np.float32(4096)
                np.fmin(d, np.float32(4095), out=d)
                np.copyto(idx, d, casting="unsafe")  # truncates, as int()
                np.take(lut, idx, out=wt, mode="clip")
                wt *= spatial[dy][dx]
                wsum += wt
                for c in range(3):
                    np.multiply(wt, planes[c][window], out=prod)
                    acc[c] += prod
        for c in range(3):
            np.divide(acc[c], wsum, out=out[y0:y1, :, c])

    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        list(pool.map(band, range(0, h, step)))
    return torch.from_numpy(out)


def _add_detail(x, base, amount):
    return (x - base).mul_(amount).add_(x)


# ---- after the model -------------------------------------------------------------------------------------------

def _to_lightness(x):
    """All three channels become the luma."""
    luma = x[..., 0] * f32(0.299) + x[..., 1] * f32(0.587) + x[..., 2] * f32(0.114)
    return luma[..., None].expand(x.shape).contiguous()


def color_fix_wavelet(image, bicubic, lightness=False):
    """The model's detail over the original's low frequencies: high(model) + low(bicubic). lightness: of a painted
    photo, whose original has other colors: only the lightness is changed."""
    x, ref = _tensor(image), _tensor(bicubic)
    if x.shape != ref.shape:
        raise ValueError("The bicubic picture must have the image's size.")
    low, low_ref = (_to_lightness(x), _to_lightness(ref)) if lightness else (x, ref)
    for i in range(5):
        low = _atrous(low, 1 << i)
        low_ref = _atrous(low_ref, 1 << i)
    return (x - low).add_(low_ref).numpy()


def _stats(samples):
    """Mean and deviation per channel; cumsum adds in raster order, as the C++ loop does."""
    mean, std = [], []
    for c in range(3):
        v = samples[..., c].astype(np.float64).ravel()
        n = v.size
        total = np.cumsum(v, out=v)[-1]
        mean.append(float(total) / n)
        v = samples[..., c].astype(np.float64).ravel()
        v *= v
        sq = np.cumsum(v, out=v)[-1]
        std.append(math.sqrt(max(0.0, float(sq) / n - mean[c] * mean[c])))
    return mean, std


def color_fix_wavelet_wide(image, bicubic, lightness=False, levels=7):
    """The same with more levels than 5, for the result of a second pass (AddLowOfDifference): image + low(bicubic - image),
    in cells of 2 x 2 pixels (6 levels) or 4 x 4 (7)."""
    x, ref = _tensor(image), _tensor(bicubic)
    if x.shape != ref.shape:
        raise ValueError("The bicubic picture must have the image's size.")
    by, (h, w) = 1 << (levels - 5), x.shape[:2]
    ch, cw = (h + by - 1) // by, (w + by - 1) // by
    low = torch.zeros((ch, cw, 3), dtype=torch.float32)
    for y0 in range(0, h, 256):  # whole cells
        d = ref[y0:y0 + 256] - x[y0:y0 + 256]
        d = torch.nn.functional.pad(d, (0, 0, 0, cw * by - w, 0, -d.shape[0] % by))
        low[y0 // by:y0 // by + d.shape[0] // by] = d.view(-1, by, cw, by, 3).sum(dim=(1, 3))
    # The last cells of a side may be cut off.
    down = torch.full((ch,), by, dtype=torch.float32)
    across = torch.full((cw,), by, dtype=torch.float32)
    down[-1], across[-1] = h - (ch - 1) * by, w - (cw - 1) * by
    low *= 1.0 / (down[:, None] * across[None, :])[..., None]
    if lightness:
        low = _to_lightness(low)
    for i in range(5):
        low = _atrous(low, 1 << i)

    def places(size, count):
        i = torch.arange(size)
        p = ((i % by).float() + 0.5) / by - 0.5 + (i // by).float()
        p = p.clamp_(0, count - 1)
        first = p.long()
        return first, (first + 1).clamp_(max=count - 1), p - first.float()

    top, bottom, v = places(h, ch)
    left, right, u = places(w, cw)
    out = torch.empty_like(x)
    for y0, y1 in bands(h, w):
        a, b = low.index_select(0, top[y0:y1]), low.index_select(0, bottom[y0:y1])
        row = a + (b - a) * v[y0:y1, None, None]
        a, b = row.index_select(1, left), row.index_select(1, right)
        out[y0:y1] = x[y0:y1] + (a + (b - a) * u[None, :, None])
    return out.numpy()


def color_fix_adain(image, source_rgb8, measured=None):
    """Gives the model's output the original's per-channel mean and deviation. measured: the output to take the present
    ones from, when `image` has something laid on it already."""
    x = _tensor(image)
    source = np.asarray(source_rgb8, dtype=np.uint8)[::4, ::4]
    target_mean, target_std = _stats(source / 255.0)
    source_mean, source_std = _stats((x.numpy() if measured is None else measured)[::8, ::4])
    scale, shift = [], []
    for c in range(3):
        s = target_std[c] / source_std[c] if source_std[c] > 1e-6 else 1.0
        scale.append(f32(s))
        shift.append(f32(target_mean[c] - source_mean[c] * s))
    out = x * torch.tensor(scale, dtype=torch.float32)
    out += torch.tensor(shift, dtype=torch.float32)
    return out.numpy()


def fidelity(image, bicubic, f):
    """Mixes with the original enlarged: 0 the image only, 1 the bicubic only."""
    x = _tensor(image)
    if f <= 0:
        return x.numpy().copy()
    ref = _tensor(bicubic)
    if x.shape != ref.shape:
        raise ValueError("The bicubic picture must have the image's size.")
    k = np.float32(min(1.0, f))
    out = x * float(np.float32(1) - k)
    out += ref * float(k)
    return out.numpy()


def sharpen(image, method, amount):
    """amount 0..2; the result is not clamped."""
    if method not in ("bilateral", "unsharp", "deconvolution", "highpass", "wavelet"):
        raise ValueError(f"Unknown sharpen method: {method}")
    x = _tensor(image)
    if amount <= 0 or x.numel() == 0:
        return x.numpy().copy()
    amount = f32(amount)
    if method == "unsharp":
        out = _add_detail(x, _gaussian(x, 0.5), amount)
    elif method == "highpass":
        out = _add_detail(x, _gaussian(x, 2.0), f32(amount * 0.5))
    elif method == "deconvolution":  # Van Cittert
        beta = f32(amount * 0.5)
        out = x
        for _ in range(3):
            out = (x - _gaussian(out, 0.7)).mul_(beta).add_(out)
    elif method == "wavelet":
        l1 = _atrous(x, 1)
        l2 = _atrous(l1, 2)
        l3 = _atrous(l2, 4)
        detail = x - l1
        detail += (l1 - l2).mul_(0.5)
        detail += (l2 - l3).mul_(0.25)
        out = detail.mul_(amount).add_(x)
    else:
        out = _add_detail(x, _bilateral(x), amount)
    return out.numpy()


# ---- black-and-white -------------------------------------------------------------------------------------------

def bw_residue(rgb8):
    """Colour left after taking out the tint; at most 2.0 means black-and-white. 0 for an empty picture."""
    return bw_measure(rgb8)[0]


class BwMeasure(NamedTuple):
    residue: float
    band: float
    most: float  # the largest colour of a reduced pixel, squared

    @property
    def black_and_white(self):
        return self.residue <= 2.0

    @property
    def colourless(self):  # nothing left that could tell a signal anything
        return self.black_and_white and self.band <= 2.75

    @property
    def neutral(self):  # not even a tone
        return self.colourless and self.most <= 9.0


def bw_measure(rgb8):
    """Grey.cpp MeasureBlackAndWhite."""
    rgb = np.asarray(rgb8, dtype=np.uint8)
    height, width = rgb.shape[:2]
    if width < 1 or height < 1:
        return BwMeasure(0.0, 0.0, 0.0)
    k = max(1, min(width, height) // 384)
    ow, oh = width // k, height // k  # whole blocks only
    sums = rgb[:oh * k, :ow * k].reshape(oh, k, ow, k, 3).sum(axis=(1, 3), dtype=np.uint32).reshape(-1, 3)
    inv = 1.0 / (float(k) * float(k))
    r, g, b = (sums[:, c] * inv for c in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb, cr = 0.564 * (b - y), 0.713 * (r - y)
    n = y.size
    band = np.clip(np.floor(y / 8.0).astype(np.int64), 0, 31)
    count = np.maximum(np.bincount(band, minlength=32), 1)
    band_cb = np.bincount(band, weights=cb, minlength=32) / count
    band_cr = np.bincount(band, weights=cr, minlength=32) / count

    def total(v):  # sequential, like the C++ loop (np.sum adds pairwise)
        return float(np.cumsum(v)[-1])

    mean_cb, mean_cr = total(cb) / n, total(cr) / n
    tint = math.hypot(mean_cb, mean_cr)
    ub, ur = (mean_cb / tint, mean_cr / tint) if tint > 1e-6 else (1.0, 0.0)
    band_residue = total(np.hypot(cb - band_cb[band], cr - band_cr[band])) / n
    across = total(np.abs(ub * cr - ur * cb))
    far_side = total(np.maximum(0.0, -(ub * cb + ur * cr)))
    return BwMeasure(min(band_residue, (across + 4.0 * far_side) / n), band_residue,
                     float(np.max(cb * cb + cr * cr)))


# ---- sizes -----------------------------------------------------------------------------------------------------

def _round_size(v):
    return int(max(1.0, math.floor(v + 0.5)))


def target_size(w, h, mode, width, height, fit, condition):
    """PreResize of Sizes.cpp."""
    if w == 0 or h == 0 or mode == "none":
        return w, h
    tw, th = float(max(1, width)), float(max(1, height))
    if mode == "width":
        t = _round_size(tw), _round_size(h * tw / w)
    elif mode == "height":
        t = _round_size(w * th / h), _round_size(th)
    elif mode in ("longest", "shortest"):
        k = tw / float(max(w, h) if mode == "longest" else min(w, h))
        t = _round_size(w * k), _round_size(h * k)
    elif fit == "proportional":
        k = min(tw / w, th / h)
        t = _round_size(w * k), _round_size(h * k)
    else:
        t = _round_size(tw), _round_size(th)  # stretch, or cover and crop
    before, after = float(w) * h, float(t[0]) * t[1]
    if condition == "only_if_larger" and after >= before:
        return w, h
    if condition == "only_if_smaller" and after <= before:
        return w, h
    return t


def _lanczos3(x):
    x = abs(x)
    if x < 1e-9:
        return 1.0
    if x >= 3.0:
        return 0.0
    px = math.pi * x
    return 3.0 * math.sin(px) * math.sin(px / 3.0) / (px * px)


def _taps(start, length, size, count):
    """Source indices (clamped) and weights per destination pixel: two (taps, count) tensors."""
    scale = length / count
    widen = max(1.0, scale)
    support = 3.0 * widen
    stride = math.ceil(support) * 2 + 2
    index = np.zeros((count, stride), np.int64)
    weight = np.zeros((count, stride), np.float32)
    used = 1
    for i in range(count):
        centre = start + (i + 0.5) * scale
        lo, hi = math.floor(centre - support), math.ceil(centre + support)
        n = min(hi - lo + 1, stride)
        values, total = [], 0.0
        for s in range(lo, lo + n):
            v = _lanczos3((s + 0.5 - centre) / widen)
            values.append(v)
            total += v  # not sum(): it compensates, the C++ does not
        index[i, :n] = range(lo, lo + n)
        weight[i, :n] = [v / total if total != 0 else 0.0 for v in values]
        used = max(used, n)
    np.clip(index, 0, size - 1, out=index)
    return torch.from_numpy(index[:, :used].T.copy()), torch.from_numpy(weight[:, :used].T.copy())


def _resize_lanczos(rgb, region, dw, dh, exact=False):
    """ResizeRgb8: Lanczos-3, widened when reducing, horizontal then vertical, rounded to the nearest value.
    exact: ResizeRgbF, in float32 around 0..1 and not rounded."""
    sh, sw = rgb.shape[:2]
    rx, ry, rw, rh = region
    xi, xw = _taps(rx, rw, sw, dw)
    yi, yw = _taps(ry, rh, sh, dh)
    lo, hi = int(yi.min()), int(yi.max())
    src = _tensor(rgb, np.uint8)[lo:hi + 1]
    mid = torch.zeros((src.shape[0], dw, 3), dtype=torch.float32)
    for y0, y1 in bands(src.shape[0], dw):
        band, acc = src[y0:y1], mid[y0:y1]
        for k in range(xi.shape[0]):
            acc += band.index_select(1, xi[k]).to(torch.float32).mul_(xw[k][None, :, None])
    out = torch.empty((dh, dw, 3), dtype=torch.float32 if exact else torch.uint8)
    for y0, y1 in bands(dh, dw):
        acc = torch.zeros((y1 - y0, dw, 3), dtype=torch.float32)
        for k in range(yi.shape[0]):
            acc += mid.index_select(0, yi[k, y0:y1] - lo).mul_(yw[k, y0:y1][:, None, None])
        if exact:
            out[y0:y1] = acc.div_(255)
            continue
        # lround: half away from zero. In double, so that adding 0.5 cannot round up by itself.
        out[y0:y1] = acc.double().add_(0.5).floor_().clamp_(0, 255).to(torch.uint8)
    return out.numpy()


def pre_resize(rgb8, mode, width, height, fit, condition, exact=False):
    """The pre-resize before the engine. mode none|width|height|width_height|longest|shortest, fit
    proportional|stretch|crop, condition always|only_if_larger|only_if_smaller. exact: as floats (_resize_lanczos)."""
    for value, allowed in ((mode, ("none", "width", "height", "width_height", "longest", "shortest")),
                           (fit, ("proportional", "stretch", "crop")),
                           (condition, ("always", "only_if_larger", "only_if_smaller"))):
        if value not in allowed:
            raise ValueError(f"Unknown pre-resize setting: {value}")
    rgb = np.asarray(rgb8, dtype=np.uint8)
    h, w = rgb.shape[:2]
    tw, th = target_size(w, h, mode, int(width), int(height), fit, condition)
    region = source_region(w, h, mode, width, height, fit, condition)
    if (w == 0 or h == 0) or ((tw, th) == (w, h) and region == (0.0, 0.0, float(w), float(h))):
        return rgb.astype(np.float32) / 255 if exact else rgb.copy()
    return _resize_lanczos(rgb, region, tw, th, exact)


def source_region(w, h, mode, width, height, fit, condition):
    """The part of the source that a pre-resize keeps (SourceRegion): x, y, width, height."""
    whole = 0.0, 0.0, float(w), float(h)
    if mode != "width_height" or fit != "crop" or w == 0 or h == 0:
        return whole
    tw, th = target_size(w, h, mode, int(width), int(height), fit, condition)
    if (tw, th) == (w, h):
        return whole
    k = max(tw / w, th / h)
    cw, ch = min(float(w), tw / k), min(float(h), th / k)
    return (w - cw) / 2, (h - ch) / 2, cw, ch


def original_size(w, h, mode, width, height, fit, condition):
    """Output size > Same as original (OriginalSize): that of the part of the source the picture shows."""
    _, _, cw, ch = source_region(w, h, mode, width, height, fit, condition)
    return _round_size(cw), _round_size(ch)


def resize_to(rgb8, w, h, exact=False):
    """The whole picture at another size, as the app resizes. exact: as floats (_resize_lanczos)."""
    height, width = rgb8.shape[:2]
    if (w, h) == (width, height):
        return rgb8.astype(np.float32) / 255 if exact else rgb8
    return _resize_lanczos(rgb8, (0.0, 0.0, float(width), float(height)), w, h, exact)


def reduced_copy(rgb, longest=1024):
    """Compose.cpp Reducer: each pixel the average of the area it covers; in 8 bits' steps."""
    h, w = rgb.shape[:2]
    by = min(1.0, longest / max(w, h))

    def shares(n):
        to = max(1, math.floor(n * by + 0.5))
        i = np.arange(n, dtype=np.float64)
        start, end = i * to / n, (i + 1) * to / n
        at = np.minimum(start.astype(np.int64), to - 1)
        rest = end - (at + 1)
        over = (rest > 1e-9) & (at + 1 < to)
        here = np.where(over, at + 1 - start, end - start).astype(np.float32)
        return to, at, here, np.where(over, rest, 0.0).astype(np.float32)

    ow, ax, here_x, next_x = shares(w)
    oh, ay, here_y, next_y = shares(h)
    out = torch.zeros((oh + 1, ow, 3), dtype=torch.float32)  # one more row and column: what goes over the edge is 0
    ax, ay = torch.from_numpy(ax), torch.from_numpy(ay)
    for y0, y1 in bands(h, w):
        band = _tensor(rgb[y0:y1])
        row = torch.zeros((y1 - y0, ow + 1, 3), dtype=torch.float32)
        row.index_add_(1, ax, band * torch.from_numpy(here_x)[None, :, None])
        row.index_add_(1, ax + 1, band * torch.from_numpy(next_x)[None, :, None])
        row = row[:, :ow]
        out.index_add_(0, ay[y0:y1], row * torch.from_numpy(here_y[y0:y1])[:, None, None])
        out.index_add_(0, ay[y0:y1] + 1, row * torch.from_numpy(next_y[y0:y1])[:, None, None])
    return out[:oh].clamp_(0, 1).mul_(255).add_(0.5).floor_().div_(255).numpy()


# ---- between and after two passes -------------------------------------------------------------------------------

def blur_between(rgb, sigma=1.0):
    """Blur.cpp: what a second pass gets of the first one's result: blurred, the edges mirrored, in 8 bits. rgb: uint8, or
    float32, whose values are cut to 0..1 first."""
    reach = max(1, int(4 * sigma + 0.5))
    weights = [math.exp(-0.5 * i * i / (sigma * sigma)) for i in range(-reach, reach + 1)]
    total = 0.0
    for v in weights:
        total += v
    weights = [f32(v / total) for v in weights]
    bytes_ = rgb.dtype == np.uint8
    x = _tensor(rgb, np.uint8 if bytes_ else np.float32)
    h, w = x.shape[:2]

    def mirrored(first, end, n):
        i = torch.arange(first, end) % (2 * n)
        return torch.where(i < n, i, 2 * n - 1 - i)

    out = np.empty((h, w, 3), np.uint8)
    cols = mirrored(-reach, w + reach, w)
    for y0, y1 in bands(h, w):
        rows = x.index_select(0, mirrored(y0 - reach, y1 + reach, h))
        rows = rows.to(torch.float32) if bytes_ else rows.clamp(0, 1).mul_(255)
        down = torch.zeros((y1 - y0, w, 3), dtype=torch.float32)
        for k, v in enumerate(weights):
            down += rows[k:k + y1 - y0] * v
        wide = down.index_select(1, cols)
        across = torch.zeros_like(down)
        for k, v in enumerate(weights):
            across += wide[:, k:k + w] * v
        out[y0:y1] = across.add_(0.5).clamp_(0, 255).to(torch.uint8).numpy()
    return out


def enlarge_bicubic(image, width, height):
    """Compose.cpp OriginalInto: the enlarged original of a second pass is the first pass's, enlarged once more; that of
    Ultra upscale the photo, enlarged at once (Keys, -0.5). The factor need not be a whole number."""
    x = _tensor(image)
    h, w = x.shape[:2]

    def taps(n, count):
        at, weight = np.empty((4, count), np.int64), np.empty((4, count), np.float32)
        p = (np.arange(count) + 0.5) / (count / n) - 0.5
        base = np.floor(p).astype(np.int64) - 1
        for k in range(4):
            d = np.abs(p - (base + k))
            near = (1.5 * d - 2.5) * d * d + 1
            far = np.where(d < 2, ((-0.5 * d + 2.5) * d - 4) * d + 2, 0.0)
            at[k], weight[k] = np.clip(base + k, 0, n - 1), np.where(d <= 1, near, far)
        return torch.from_numpy(at), torch.from_numpy(weight)

    at, weight = taps(w, width)
    wide = torch.empty((h, width, 3), dtype=torch.float32)
    for y0, y1 in bands(h, width):
        band = x[y0:y1]
        acc = band.index_select(1, at[0]).mul_(weight[0][None, :, None])
        for k in range(1, 4):
            acc += band.index_select(1, at[k]).mul_(weight[k][None, :, None])
        wide[y0:y1] = acc
    at, weight = taps(h, height)
    out = torch.empty((height, width, 3), dtype=torch.float32)
    for y0, y1 in bands(height, width):
        acc = torch.zeros((y1 - y0, width, 3), dtype=torch.float32)
        for k in range(4):
            acc += wide.index_select(0, at[k, y0:y1]).mul_(weight[k, y0:y1][:, None, None])
        out[y0:y1] = acc
    return out.numpy()


def resample_bicubic(rgb8, w, h):
    """Video frames to the engine's size. The app uses swscale's bicubic: close, not identical."""
    image = Image.fromarray(np.ascontiguousarray(rgb8, dtype=np.uint8))
    return np.array(image.resize((int(w), int(h)), Image.Resampling.BICUBIC))


# ---- video -----------------------------------------------------------------------------------------------------

def video_plan(w, h, mode):
    """(engine_scale, resample_w, resample_h, ratio) for "hd" or "fullhd": square pixels, not rotated."""
    if mode not in ("hd", "fullhd"):
        raise ValueError(f"Unknown video mode: {mode}")
    w, h = int(w), int(h)
    if w <= 0 or h <= 0:
        raise ValueError("The source has no picture size.")
    box_w, box_h = (1280, 720) if mode == "hd" else (1920, 1080)
    if h > w:  # a portrait picture gets the turned box
        box_w, box_h = box_h, box_w
    scale = min(box_w / w, box_h / h)

    def even_at_most(v, limit):
        e = math.floor(v / 2.0 + 0.5) * 2  # llround of a positive value
        if e > limit:
            e = limit - (limit & 1)
        return max(2, e)

    out_w, out_h = even_at_most(w * scale, box_w), even_at_most(h * scale, box_h)
    ratio = math.sqrt((out_w / w) * (out_h / h))
    engine_scale = next((s for s in (2, 4) if (out_w, out_h) == (s * w, s * h)), 1)
    if out_w < 16 or out_h < 16 or out_w > 8192 or out_h > 8192:
        raise ValueError(f"The output would be {out_w} x {out_h}; sides from 16 to 8192 pixels are supported.")
    if engine_scale == 1:
        return 1, out_w, out_h, ratio
    return engine_scale, w, h, ratio


def video_timestep(ratio, creativity, x1, x2, x4, baked):
    """TimestepForRatio then SnapToBaked, in the C++'s float precision."""
    i = min(max(int(creativity), 0), 8)

    def at(v):
        return np.float32(v[min(i, len(v) - 1)]) if len(v) else np.float32(0)

    a, b, c = at(x1), at(x2), at(x4)
    if ratio >= 4.0:
        t = c
    elif ratio >= 2.0:
        f = math.log2(ratio) - 1.0
        t = np.float32(float(b) + (float(c) - float(b)) * f)
    elif ratio > 1.0:
        t = max(a, np.float32(float(b) * math.log2(ratio)))
    else:
        t = a
    if len(baked):
        best = np.float32(baked[0])
        for v in np.asarray(baked, dtype=np.float32):
            d, best_d = abs(v - t), abs(best - t)
            if d < best_d or (d == best_d and v < best):
                best = v
        t = best
    return float(t)
