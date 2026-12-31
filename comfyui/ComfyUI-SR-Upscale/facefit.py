"""Small faces drawn again, and how they are made to fit into the upscale: as soft as it is there, with its tones and its grain.

Ported from src/app/Redraw.cpp, FaceFinish.cpp and LayBack.cpp, and src/engine/grain_noise.h. On the CPU, as in the app. Pictures
are H x W x 3 float32 arrays, 0..1. Rectangles are (x0, y0, x1, y1) in pixels, the end not in it.
"""
import functools
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

SOURCE_SCALE = 4  # of the upscale that a window is cut from, before it is enlarged 2 times
SOURCE_CREATIVITY = 8  # of the presets for 4x: how freely it is drawn, whatever Creativity says
REDRAW_OVERLAP = 0.35  # of its tiles, where there are several
_BLURRED, _HAZE = 0.65, 0.7  # so little fine detail: the photo is out of focus there, or the drawing came out as haze
_BLEND_REACH = 24 + 31  # pixels beside a part of a result in which lie tiles that it depends on
_FULL, _NONE = 0.8, 1.15  # of a head's ellipse, in half axes: its weight falls from 1 to 0
_WEIGHT = 65536  # weights are whole parts of this
_LIGHT = np.array([0.299, 0.587, 0.114], np.float32)
_BLURS = 0.7, 1.4, 2.8  # the bands of the grain: what is between two of these blurs


def _within(x0, y0, x1, y1, among):
    """What of a rectangle lies in another one; None: nothing."""
    x0, y0, x1, y1 = max(x0, among[0]), max(y0, among[1]), min(x1, among[2]), min(y1, among[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _all(image):
    return 0, 0, image.shape[1], image.shape[0]


def _part(image, at, left=0, top=0):
    return image[at[1] - top:at[3] - top, at[0] - left:at[2] - left]


# ---- filters -------------------------------------------------------------------------------------------------------

def _matrix(size, taps):
    """A filter, mirrored at the edges with the edge pixel twice."""
    out, rows, reach = np.zeros((size, size), np.float32), np.arange(size), len(taps) // 2
    for i, v in zip(range(-reach, reach + 1), taps):
        at = (rows + i) % (2 * size)
        out[rows, np.where(at < size, at, 2 * size - 1 - at)] += np.float32(v)
    return out


@functools.lru_cache(maxsize=32)
def _gauss_matrix(size, sigma, reach, order=0):
    """order 2: the second derivative of it."""
    i = np.arange(-reach, reach + 1)
    k = np.exp(-0.5 * i * i / (sigma * sigma))
    k /= k.sum()
    return _matrix(size, k * (i * i / sigma ** 4 - 1 / sigma ** 2) if order == 2 else k)


def _filtered(image, sigma, across=0, down=0):
    """srup::gauss_filtered, for one plane or three."""
    planes = image[..., None] if image.ndim == 2 else image
    reach = max(1, int(4 * sigma + 0.5))
    out = _both_ways(_gauss_matrix(planes.shape[0], sigma, reach, down), planes, _gauss_matrix(planes.shape[1], sigma, reach, across))
    return out[..., 0] if image.ndim == 2 else out


def _reduce_matrix(size, by):
    out = np.zeros((size // by, size), np.float32)
    for i in range(size // by):
        middle, reach = (i + 0.5) * by, 3.0 * by
        first, last = max(0, math.floor(middle - reach + 0.5)), min(size, math.floor(middle + reach + 0.5))
        x = math.pi * (np.arange(first, last) + 0.5 - middle) / by
        safe = np.where(np.abs(x) < 1e-9, 1.0, x)
        w = np.where(np.abs(x) < 1e-9, 1.0, 3 * np.sin(safe) * np.sin(safe / 3) / (safe * safe))
        out[i, first:last] = w / w.sum()
    return out


def _both_ways(down, image, across):
    """down @ image @ across.T for each channel."""
    planes = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    return (torch.from_numpy(down) @ planes @ torch.from_numpy(across).t()).permute(1, 2, 0).contiguous().numpy()


def reduced(image, by):
    """A small float picture made smaller by a whole number (Lanczos)."""
    if by <= 1:
        return image
    h, w = image.shape[:2]
    return np.clip(_both_ways(_reduce_matrix(h, by), np.clip(image, 0, 1), _reduce_matrix(w, by)), 0, 1)


def fine_share(image):
    """How strong the finest detail of a picture (2x of the photo) is against the broader: Redraw.cpp FineShare."""
    h, w = image.shape[:2]
    light = image.mean(axis=2, dtype=np.float32)[..., None]

    def blurred(x, sigma):
        reach = math.ceil(4 * sigma)
        return _both_ways(_gauss_matrix(h, sigma, reach), x, _gauss_matrix(w, sigma, reach))

    def strength(a, b):
        return float(np.std(a.astype(np.float64) - b))

    fine = blurred(light, 1.5)
    broad = blurred(fine, math.sqrt(9 - 2.25))
    of = strength(broad, blurred(broad, math.sqrt(36.0 - 9)))
    return strength(light, fine) / of if of > 1e-4 else 1.0  # an empty wall is not out of focus


def out_of_focus(normal, scale):
    """normal: the upscale under a window, before anything is laid on it."""
    return fine_share(reduced(normal, scale // 2)) < _BLURRED


# ---- a window: its source, and its drawing ---------------------------------------------------------------------------

def source_part(window, width, height):
    """The part of the 4x upscale that a window's enlargement reads. width, height: of the photo."""
    x, y, w, h = (v * SOURCE_SCALE for v in (window.x, window.y, window.w, window.h))
    return _within(x - 4, y - 4, x + w + 4, y + h + 4, (0, 0, width * SOURCE_SCALE, height * SOURCE_SCALE))


def needs_tile(part, tile):
    """Whether these pixels of the 4x upscale depend on a tile. tile: its x, y, width and height there."""
    x, y, w, h = tile
    return (x < part[2] + _BLEND_REACH and part[0] - _BLEND_REACH < x + w
            and y < part[3] + _BLEND_REACH and part[1] - _BLEND_REACH < y + h)


def enlarged_source(rgb8, part, window):
    """The window, twice as large as in the 4x upscale: across, then down. In one call it is up to Pillow which comes first.
    rgb8: the pixels of source_part()."""
    x, y = window.x * SOURCE_SCALE - part[0], window.y * SOURCE_SCALE - part[1]
    w, h = window.w * SOURCE_SCALE, window.h * SOURCE_SCALE
    image = Image.fromarray(np.ascontiguousarray(rgb8))
    image = image.resize((w * 2, rgb8.shape[0]), Image.Resampling.BICUBIC, box=(x, 0, x + w, rgb8.shape[0]))
    return np.array(image.resize((w * 2, h * 2), Image.Resampling.BICUBIC, box=(0, y, w * 2, y + h)))


@dataclass
class Drawing:
    picture: np.ndarray  # of the window, at the size of the result
    haze: bool
    fine: np.ndarray | None = None  # for a 2x result: it, and what it was made of, at 4x of the photo
    source: np.ndarray | None = None


def keep_drawing(large, rgb8, part, window, scale):
    """large: the window drawn at 8 times the photo's size. rgb8, part: as for enlarged_source()."""
    four = reduced(large, 2)
    two = reduced(four, 2)
    haze = fine_share(two) < _HAZE
    if scale == SOURCE_SCALE:
        return Drawing(four, haze)
    x, y = window.x * SOURCE_SCALE - part[0], window.y * SOURCE_SCALE - part[1]
    source = rgb8[y:y + window.h * SOURCE_SCALE, x:x + window.w * SOURCE_SCALE].astype(np.float32) / 255
    return Drawing(two, haze, np.floor(np.clip(four, 0, 1) * 65535 + 0.5) / np.float32(65535), source)


# ---- broad tones -----------------------------------------------------------------------------------------------------

def _cells(size, sigma):
    """For FitWindow (LayBack.cpp): how many pixels a cell has, and the matrix from the pixels to the cells' means, with one
    more on each side, blurred. The edge goes on."""
    step = max(1, int(sigma / 3))
    at = (np.arange(step) + 0.5) / step + 0.5
    share = at - np.floor(at)
    own = sigma * sigma - (step * step - 1) / 12 - float(np.sum(share * (1 - share)) * step)
    small_sigma = math.sqrt(max(own, 0.0)) / step
    reach = max(1, int(4 * small_sigma + 0.5))
    k = np.exp(-0.5 * np.arange(-reach, reach + 1) ** 2 / (small_sigma * small_sigma)) if small_sigma > 0 \
        else (np.arange(-reach, reach + 1) == 0).astype(np.float64)
    k = k / k.sum()
    cells = (size + step - 1) // step + 2
    pixels = np.clip((np.arange(cells)[:, None] - 1) * step + np.arange(step), 0, size - 1)
    mean = np.zeros((cells, size))
    np.add.at(mean, (np.arange(cells)[:, None], pixels), 1.0 / step)
    blur = np.zeros((cells, cells))
    for i, v in zip(range(-reach, reach + 1), k):
        np.add.at(blur, (np.arange(cells), np.clip(np.arange(cells) + i, 0, cells - 1)), v)
    return step, blur @ mean


def _between(place, cells):
    """The matrix that reads values between the middles of the cells."""
    cell = np.minimum(place.astype(np.int64), cells - 2)
    out = np.zeros((len(place), cells))
    out[np.arange(len(place)), cell] = 1 - (place - cell)
    out[np.arange(len(place)), cell + 1] = place - cell
    return out


def _tones(change, sigma):
    """The broad part of `change`: its lightness blurred by sigma, its colors by a third of that. In a blur as wide as for
    the tones a small face gives away some of its color to what is around it, and comes out pale."""
    def matrices(size):
        wide, tones = _cells(size, sigma)
        fine, colors = _cells(size, sigma / 3)
        back = _between((np.arange(size) + 0.5) / fine + 0.5, len(colors))
        # Both in one: the tones, at the middles of the finer cells
        middles = np.clip((np.arange(len(colors)) - 0.5) * fine / wide + 0.5, 0, len(tones) - 1)
        return (back @ _between(middles, len(tones)) @ tones).astype(np.float32), (back @ colors).astype(np.float32)

    light = (change @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    (down, down_colors), (across, across_colors) = matrices(change.shape[0]), matrices(change.shape[1])
    return _both_ways(down, light, across) + _both_ways(down_colors, change - light, across_colors)


# ---- the grain -------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _noise():
    """512 x 512 pixels of each band, which repeat; the same on every machine."""
    side, around = 512, 24
    at = (np.arange(side + 2 * around, dtype=np.uint64) + np.uint64(side - around)) % np.uint64(side)
    with np.errstate(over="ignore"):
        golden = np.uint64(0x9E3779B97F4A7C15)
        state, total = (at[:, None] * np.uint64(side) + at) * (np.uint64(12) * golden), 0
        for _ in range(12):
            state = state + golden
            z = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            total = total + ((z ^ (z >> np.uint64(31))) >> np.uint64(44)).astype(np.int64)
    white = (total / float(1 << 20) - 6).astype(np.float32)
    return [band[around:-around, around:-around] for band in _bands(white)]


def _bands(light):
    out, fine = [], light
    for sigma in _BLURS:
        broad = _filtered(light, sigma)
        out.append(fine - broad)
        fine = broad
    return out


def _noise_at(at):
    """Of each band the part that lies there in the result."""
    rows, cols = np.arange(at[1], at[3]) % 512, np.arange(at[0], at[2]) % 512
    return [band[np.ix_(rows, cols)] for band in _noise()]


def _calm(band, at, share, only=None):
    """The strength of a band where it is calm: the root of the mean square around each pixel, 7 x 7, of which `share` of
    those in `at` have less. only: which of these count."""
    square = np.pad(np.floor((band.astype(np.float64) * (1 << 20)) ** 2 / (1 << 12)).astype(np.int64), 3, "symmetric")
    square = square[at[1]:at[3] + 6, at[0]:at[2] + 6]
    sums = np.pad(square.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    mean = (sums[7:, 7:] - sums[:-7, 7:] - sums[7:, :-7] + sums[:-7, :-7]).astype(np.float64) / 49 / (1 << 28)
    mean = mean.astype(np.float32)
    mean = mean.ravel() if only is None else mean[only]
    place = share * (len(mean) - 1)
    k = int(place)
    ends = [k, min(k + 1, len(mean) - 1)]
    low, high = np.sqrt(np.partition(mean, ends)[ends].astype(np.float64))
    return float(low + (place - k) * (high - low))


# ---- heads -----------------------------------------------------------------------------------------------------------

class _Ellipse(NamedTuple):
    cx: float
    cy: float
    rx: float
    ry: float

    def moved(self, x, y):
        return self._replace(cx=self.cx + x, cy=self.cy + y)

    def away(self, at):
        """How far the middles of pixels are from its middle, in half axes."""
        dx = (np.arange(at[0], at[2]) + 0.5 - self.cx) / self.rx
        dy = (np.arange(at[1], at[3]) + 0.5 - self.cy) / self.ry
        return np.sqrt(dx * dx + (dy * dy)[:, None])

    def box(self, times, among):
        """Around the ellipse `times` as large."""
        rx, ry = times * self.rx, times * self.ry
        return _within(math.floor(self.cx - rx), math.floor(self.cy - ry), math.ceil(self.cx + rx), math.ceil(self.cy + ry), among)


def _ellipse(head, scale):
    return _Ellipse((head.x0 + head.x1) * scale / 2, (head.y0 + head.y1) * scale / 2, 0.62 * (head.x1 - head.x0) * scale,
                    0.62 * (head.y1 - head.y0) * scale)


def _weight(away):
    return np.clip((_NONE - away) / (_NONE - _FULL), 0, 1)


class _Head(NamedTuple):  # itself, also where more than it is drawn (people in a crowd)
    cx: float
    cy: float
    height: float

    def moved(self, x, y):
        return self._replace(cx=self.cx + x, cy=self.cy + y)

    def square(self, half, whole, among):
        """whole: how its corners become whole pixels."""
        half *= self.height
        return _within(*(whole(v) for v in (self.cx - half, self.cy - half, self.cx + half, self.cy + half)), among)


def _head(box, crowd, scale):
    h = box.height / (1.4 if crowd else 1.0)
    return _Head((box.x0 + box.x1) / 2 * scale, ((box.y0 + box.y1) / 2 - (0.15 * h if crowd else 0)) * scale, h * scale)


# ---- as soft as the upscale --------------------------------------------------------------------------------------------

def _detail(light, at):
    """Standard deviation of the Laplacian of a Gaussian."""
    fine = _filtered(light, 1.0, across=2).astype(np.float64) + _filtered(light, 1.0, down=2)
    return float(np.std(_part(fine, at)))


def _blur_for(drawn, source, head):
    """The blur that a head needs, in tenths of a pixel. The detail falls with it, so the first one that does is found by
    halves."""
    square = head.square(0.45, int, _all(drawn))
    if square is None or min(square[2] - square[0], square[3] - square[1]) < 4:
        return 0
    around = _within(square[0] - 11, square[1] - 11, square[2] + 11, square[3] + 11, _all(drawn))
    at = tuple(v - around[i % 2] for i, v in enumerate(square))
    most, light = 0.92 * _detail(_part(source, around) @ _LIGHT, at), _part(drawn, around) @ _LIGHT

    def enough(step):
        return _detail(_filtered(light, step / 10) if step else light, at) <= most

    if enough(0):
        return 0
    least, last = 0, 16  # `least` is too little
    while last - least > 1:
        middle = (least + last) // 2
        least, last = (least, middle) if enough(middle) else (middle, last)
    return last


def _soften(drawn, source, ellipses, heads):
    """Each head as soft as `source` has it, both at 4x of the photo. Where two lie over each other, each pixel is that of the
    head it lies deeper in."""
    out, deepest = drawn.copy(), np.full(drawn.shape[:2], np.inf)
    for ellipse, head in zip(ellipses, heads):
        at = ellipse.box(_NONE, _all(drawn))
        if at is None:
            continue
        blur = _blur_for(drawn, source, head)
        around = _within(at[0] - 7, at[1] - 7, at[2] + 7, at[3] + 7, _all(drawn))
        px = _part(drawn, around)
        px = _part(_filtered(px, blur / 10) if blur else px, at, *around[:2])
        away, best = ellipse.away(at), _part(deepest, at)
        take = (away < _NONE) & (away < best)
        best[take] = away[take]
        _part(out, at)[take] = px[take]
    return out


# ---- lines that only the drawing has: grain that runs in rows becomes dashes in the upscale, and lines in the drawing ----

_RINGS, _WAYS = (0.18, 0.25, 0.32, 0.4, 0.5), 12


@functools.lru_cache(maxsize=8)
def _sectors(n, scale):
    """Of each frequency of n x n the number of its ring and direction, 12 for each ring; -1: none."""
    f = np.fft.fftfreq(n)
    r = np.hypot(f, f[:, None]) * scale / 2
    ring = np.searchsorted(_RINGS, r, side="right") - 1
    way = (np.rint(np.arctan2(f[:, None], f) / math.pi * _WAYS).astype(int) + _WAYS) % _WAYS
    return np.where((ring >= 0) & (r < _RINGS[-1]), ring * _WAYS + way, -1)


def _side_for(least):
    n = 32
    while n < least:
        n *= 2
    return n


def _hold_back(drawn, plain, scale):
    """How much of each ring and direction is left; None: none is worth it. Both: the lightness of a part."""
    h, w = drawn.shape
    n = _side_for(max(w, h))
    hann = [0.5 - 0.5 * np.cos(2 * math.pi * np.arange(side) / (side - 1)) for side in (w, h)]
    window, sectors = (hann[1][:, None] * hann[0]).astype(np.float32), _sectors(n, scale)[:, :n // 2 + 1]
    there = sectors >= 0
    count = np.bincount(sectors[there], minlength=48)

    def shares(light):
        waves = np.fft.rfft2((light - _filtered(light, 2.0 * scale)) * window, (n, n))
        power = np.bincount(sectors[there], (waves.real ** 2 + waves.imag ** 2)[there], minlength=48)
        power = np.divide(power, count, out=np.zeros(48), where=count > 0).reshape(4, _WAYS)
        middle = np.median(power, axis=1, keepdims=True)
        return np.divide(power, middle, out=np.ones_like(power), where=middle > 0)

    q, p = shares(drawn), shares(plain)
    most = np.maximum(3.0, 1.5 * p)  # times the middle direction. A real fence stands out in the picture, too, and stays
    out = np.sqrt(np.minimum(1, most / np.maximum(q, 1e-300)))
    return out if out.min() <= 0.8 else None


def _without(px, hold, scale):
    h, w = px.shape[:2]
    reach = 12 * scale
    n = _side_for(max(w, h) + 2 * reach)
    sectors = _sectors(n, scale)
    factor = np.where(sectors >= 0, hold.ravel()[sectors], 1).astype(np.float32)
    factor = _filtered(np.fft.fftshift(factor), 1.5 * n / (max(w, h) + 2 * reach))
    factor = np.fft.ifftshift(factor)
    back = -np.arange(n) % n
    factor = ((factor + factor[np.ix_(back, back)]) / 2)[:, :n // 2 + 1, None]  # the same for both signs

    def mirrored(side):
        at = (np.arange(n) - reach) % (2 * side)
        return np.where(at < side, at, 2 * side - 1 - at)

    waves = np.fft.rfft2(px[np.ix_(mirrored(h), mirrored(w))], axes=(0, 1)) * factor
    return np.fft.irfft2(waves, (n, n), axes=(0, 1))[reach:reach + h, reach:reach + w].astype(np.float32)


def _without_rows(drawn, plain, ellipses, scale):
    """The drawing of a window without lines that the picture has not. Most heads have none."""
    out, deepest = drawn, np.full(drawn.shape[:2], np.inf)
    for m in ellipses:
        half = 2.2 * max(m.rx, m.ry)
        part = _within(int(m.cx - half), int(m.cy - half), int(m.cx + half), int(m.cy + half), _all(drawn))
        own = part and m.box(_NONE, part)
        if own is None or min(part[2] - part[0], part[3] - part[1]) < 16 * scale:
            continue
        hold = _hold_back(_part(drawn, part) @ _LIGHT, _part(plain, part) @ _LIGHT, scale)
        away, best = m.away(own), _part(deepest, own)
        take = (away < _NONE) & (away < best)
        best[take] = away[take]
        if hold is not None and out is drawn:
            out = drawn.copy()
        if out is not drawn:
            px = _part(drawn, own) if hold is None else _part(_without(_part(drawn, part), hold, scale), own, *part[:2])
            _part(out, own)[take] = px[take]
    return out


# ---- a window made to fit --------------------------------------------------------------------------------------------------

@dataclass
class Fit:
    at: tuple  # where it lies in the result
    picture: np.ndarray  # the drawing with the broad tones of the plain upscale
    weight: np.ndarray  # of its heads, all together
    deep: bool  # where it meets others, the window counts whose border is far: two drawings of one face, half and half, would
    #             be a double exposure
    grain: np.ndarray | None = None  # laid onto the mix of all windows


def _largest_near(much, reach):
    return torch.nn.functional.max_pool2d(torch.from_numpy(much)[None, None], 2 * reach + 1, 1, reach)[0, 0].numpy()


def _keep_ground(ellipses, at, change, scale):
    """The weights of the heads. Beyond the middle of a head only what really changed is laid on: the picture keeps its own
    background. change: what the window would change."""
    k = scale // 2
    much = np.abs(_filtered(change, 2.5 * k)).max(axis=2).astype(np.float64)
    much = np.clip((much - 4 / 255) / (6 / 255), 0, 1).astype(np.float32)
    much = _filtered(_largest_near(much, 2 * k), 2.0 * k)
    out = []
    for m in ellipses:
        box = m.box(_NONE, at)
        away = m.away(box)
        middle = np.clip((0.75 - away) / 0.25, 0, 1)
        out.append((box, (_weight(away) * np.maximum(_part(much, box, *at[:2]), middle)).astype(np.float32)))
    return out


def _whole_steps(weight):
    """Sums of such weights have no rounding, whatever their order."""
    return (np.rint(np.clip(weight, 0, 1) * _WEIGHT) / _WEIGHT).astype(np.float32)


def _finish_part(at, heads, scale, size):
    """What is read of the plain upscale for a window: it, and for the grain what is around it."""
    around, wide = 14, _rule(scale)[0]
    for head in heads:
        half = wide * head.height
        past = max(at[0] - (head.cx - half), at[1] - (head.cy - half), head.cx + half - at[2], head.cy + half - at[3], 0.0)
        around = max(around, math.ceil(min(past, 512.0)) + 14)
    return _within(at[0] - around, at[1] - around, at[2] + around, at[3] + around, (0, 0, *size))


def _rule(scale):
    """Half the side of the squares in which the grain of the picture and of a head is measured, of the head's height; which
    part of either is taken for calm; and whether the picture counts where it is calmer. At 2x eyes and hair are as fine as
    grain, so it is measured farther around, where leaves and cloth can be all there is."""
    return (0.55, 0.55, 0.2, False) if scale > 2 else (1.3, 0.4, 0.1, True)


def _grain(fit, ellipses, weights, heads, crowd, scale, plain, part):
    """The grain that a window needs to have that of what is around it. plain: the pixels of `part` of the upscale."""
    left, top = part[:2]
    laid = plain.copy()
    lay_on(laid, [fit], (left, top))
    had, has, noise = _bands(plain @ _LIGHT), _bands(laid @ _LIGHT), _noise_at(part)
    weight = np.zeros(plain.shape[:2], np.float32)
    for box, plane in weights:
        _part(weight, box, left, top)[...] += plane
    weight = np.minimum(weight, 1)
    lacks = np.sqrt(weight * (2 - weight))  # what mixing old and new grain leaves to be filled
    filled = [band * lacks for band in noise]

    def among(head):
        """Of people in a crowd: in the picture tiny faces are broken up, which would be taken for grain."""
        gain, (wide, close, calm, careful) = np.zeros(3), _rule(scale)
        head, inside_all = head.moved(-left, -top), _all(plain)
        around, inside = head.square(wide, math.floor, inside_all), head.square(close, math.floor, inside_all)
        if around is None or inside is None or _area(around) < 100 or _area(inside) < 64:
            return gain
        for b in range(3):
            p = _calm(had[b], around, calm)
            if careful:
                p = min(p, _calm(had[b], inside, calm))
            m, n = _calm(has[b], inside, calm), _calm(noise[b], around, calm)
            if p > m and n > 0:
                gain[b] = math.sqrt(p * p - m * m) / n
            if careful and b > 0:
                gain[b] = min(gain[b], gain[b - 1])
        return gain

    def measured(m, first, last):
        """Of what lies between two ellipses, at the same places before and after."""
        gain, box = np.zeros(3), m.box(last, part)
        if box is None:
            return gain
        away = m.away(box)
        zone, at = (away > first) & (away < last), tuple(v - part[i % 2] for i, v in enumerate(box))
        if zone.sum() < 64:
            return gain
        for b in range(3):
            p, now, noisy, full = (_calm(band[b], at, 0.3, zone) for band in (had, has, filled, noise))
            if p > now:  # where little is laid on there is hardly any to be filled: not more than all of the picture's
                gain[b] = min(math.sqrt(p * p - now * now) / max(noisy, 0.05), p / max(full, 0.05))
            if b > 0:
                gain[b] = min(gain[b], gain[b - 1])
        return gain

    most, out = np.zeros(fit.weight.shape, np.float32), np.zeros(fit.weight.shape, np.float32)
    x, y = fit.at[:2]
    for m, (box, plane), head, many in zip(ellipses, weights, heads, crowd):
        inner, edge = among(head) if many else measured(m, -1, 0.7), measured(m, 0.8, 1.1)
        plane, best = _whole_steps(plane), _part(most, box, x, y)
        take = plane > best  # where heads lie over each other, that with the most weight
        best[take] = plane[take]
        far = np.clip((m.away(box) - 0.6) / (0.8 - 0.6), 0, 1)
        there = tuple(v - part[i % 2] for i, v in enumerate(box))
        own = sum((a + far * (b - a)) * _part(band, there) for a, b, band in zip(inner, edge, noise))
        _part(out, box, x, y)[take] = own[take]
    return out


def _area(at):
    return (at[2] - at[0]) * (at[3] - at[1])


def fit(window, boxes, crowd, height, drawing, plain, scale):
    """A window made to fit into the plain upscale of the whole photo. boxes: the heads that lie wholly in it, and whether each
    is of a crowd; height: the middle one of all its heads, in pixels of the photo."""
    at = tuple(v * scale for v in (window.x, window.y, window.x + window.w, window.y + window.h))
    under, picture = _part(plain, at), drawing.picture
    by, x, y = SOURCE_SCALE, window.x * SOURCE_SCALE, window.y * SOURCE_SCALE
    picture = _soften(picture if scale == by else drawing.fine, under if scale == by else drawing.source,
                      [_ellipse(b, by).moved(-x, -y) for b in boxes], [_head(b, c, by).moved(-x, -y) for b, c in zip(boxes, crowd)])
    ellipses, heads = [_ellipse(b, scale) for b in boxes], [_head(b, c, scale) for b, c in zip(boxes, crowd)]
    picture = _without_rows(reduced(picture, by // scale), under, [m.moved(-at[0], -at[1]) for m in ellipses], scale)
    picture = picture - _tones(picture - under, height * scale / 5)
    weights = _keep_ground(ellipses, at, picture - under, scale)
    weight = np.zeros(under.shape[:2], np.float32)
    for box, plane in weights:
        _part(weight, box, *at[:2])[...] += _whole_steps(plane)
    out = Fit(at, picture, weight, any(crowd))
    part = _finish_part(at, heads, scale, plain.shape[1::-1])
    out.grain = _grain(out, ellipses, weights, heads, crowd, scale, _part(plain, part), part)
    return out


# ---- all of them laid on -----------------------------------------------------------------------------------------------------

def _depth(at, size, box):
    """Most for the window whose border is far, so that two are mixed in a narrow strip only; the edge of the picture is no
    border."""
    def far(first, last, end, a, b):
        middle = np.arange(a, b) + 0.5
        far_enough = np.full_like(middle, 1024)
        return np.minimum(middle - first if first > 0 else far_enough, np.minimum(last - middle if last < end else far_enough, far_enough))

    d = np.minimum(far(at[0], at[2], size[0], box[0], box[2]), far(at[1], at[3], size[1], box[1], box[3])[:, None])
    return (d.astype(np.float32) / 64) ** 8


def lay_on(rgb, fits, corner=(0, 0), size=None):
    """All windows at once onto a piece of the result, in place. corner: where it lies. size: of the whole result."""
    (left, top), piece = corner, 1024
    size = size or (left + rgb.shape[1], top + rgb.shape[0])
    for y in range(0, rgb.shape[0], piece):
        for x in range(0, rgb.shape[1], piece):
            at = left + x, top + y, min(left + x + piece, left + rgb.shape[1]), min(top + y + piece, top + rgb.shape[0])
            here = [(f, box) for f in fits if (box := _within(*f.at, at))]
            if here:
                _lay_piece(rgb[y:y + piece, x:x + piece], at, here, size)


def _lay_piece(rgb, at, here, size):
    total, parts, grain = (np.zeros(rgb.shape[:2], np.float32) for _ in range(3))
    change = np.zeros_like(rgb)
    for f, box in here:
        mine = _part(f.weight, box, *f.at[:2])
        _part(total, box, *at[:2])[...] += mine
        if f.deep:
            mine = mine * _depth(f.at, size, box)
        _part(parts, box, *at[:2])[...] += mine
        _part(change, box, *at[:2])[...] += mine[..., None] * (_part(f.picture, box, *f.at[:2]) - _part(rgb, box, *at[:2]))
        if f.grain is not None:
            _part(grain, box, *at[:2])[...] += mine * _part(f.grain, box, *f.at[:2])
    # Of the place that all have together, its share
    share = np.divide(np.minimum(total, 1), parts, out=np.zeros_like(parts), where=parts > 0)
    change *= share[..., None]
    if grain.any():  # of the weight w, which it has by now, it becomes sqrt(2 w - w * w): what w parts new and 1 - w old lack
        w = np.minimum(total, 1)
        light = (rgb + change) @ _LIGHT
        fade = np.clip(np.minimum(light, 1 - light) * (255 / 30), 0, 1)  # less toward black and white
        more = grain * share * np.sqrt(np.divide(2 - w, w, out=np.zeros_like(w), where=w > 0)) * fade
        change += more[..., None]
    rgb += change
