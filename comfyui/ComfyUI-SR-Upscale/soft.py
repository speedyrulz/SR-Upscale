"""Soft parts: where a photo is out of focus around a face, and the 4x upscale made that much sharper than the 2x upscale does,
the lightness of the 2x upscale takes the place of the 4x one.

Ported from src/app/SoftParts.cpp and SoftLayer.cpp, for a finished 4x upscale and without strokes. What is measured comes from
the engine; engine.py asks for it. A cell is 2 x 2 pixels of the photo, and a map has one value for each; the last one of a photo
of an odd size is half outside. Rectangles are (x0, y0, x1, y1), the end not in it; those of tiles in pixels of the photo.
"""
import ctypes as C
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from . import api
from .steps import fp as _fp

_PHOTO_BLUR = 0.8  # from this on a head is out of focus in the photo, ...
_TWICE_BLUR, _SHARPENED = 0.5, 1.6  # ... and flagged with more than this at 2x, and so many times what the 4x upscale has
_AROUND = 12  # pixels of the photo around a flagged head whose tiles are laid
_SEAM = 24  # cells in which one tile goes over into the next
_FADE_NONE, _FADE_FULL = 6, 24  # cells from what no tile covers
_PART = 0.25  # a connected part has more than this
_WIDEN, _NEAR_SIGMA, _MARGIN = 6, 2.0, 9  # cells; the margin is more than the reach of that blur
_SHARED = 8  # so many cells each way two tiles must share for one to call for the other
_SEEN, _ONE_IN = 1.5, 10  # levels of detail that differ, and more than one cell in so many: that calls for the next tile
_LEAST = 0.004  # less is nothing: not one step of 8 bits
_TONE_SIGMA, _COLOR_SIGMA = 16.0, 1.0
_PIECE = 1024  # pixels of the 4x upscale that are laid at once


def _common(a, b):
    """What of a rectangle lies in another one; None: nothing."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _grown(a, by, within):
    return _common((a[0] - by, a[1] - by, a[2] + by, a[3] + by), within)


def _part(a, at, of):
    """The part `at` of a map of the cells `of`."""
    return a[at[1] - of[1]:at[3] - of[1], at[0] - of[0]:at[2] - of[0]]


def _around(rects):
    x0, y0, x1, y1 = zip(*rects)
    return min(x0), min(y0), max(x1), max(y1)


def _shape(at):
    return at[3] - at[1], at[2] - at[0]


# ---- the cells of a tile ---------------------------------------------------------------------------------------------

def whole_cells(tile, width, height):
    """Those with all of their pixels in the tile: what the engine is asked for. None: there is none."""
    return _common(((tile[0] + 1) // 2, (tile[1] + 1) // 2, tile[2] // 2, tile[3] // 2), (0, 0, width // 2, height // 2))


def _filled(a, whole, cells):
    """With copies of their neighbors for the cells that are half outside the photo."""
    (h, w), (has_h, has_w) = _shape(cells), _shape(whole)
    return np.pad(a, ((0, h - has_h), (0, w - has_w)) + ((0, 0),) * (a.ndim - 2), "edge")


class Seen(NamedTuple):
    """The 2x upscale of a tile against the 4x one (srup_soft_seen)."""
    mask: np.ndarray
    blur_twice: np.ndarray
    blur_large: np.ndarray
    detail: np.ndarray
    means: np.ndarray  # of the 4x upscale, 3 for each cell
    grain: float


# ---- filters ---------------------------------------------------------------------------------------------------------

def _soften(a, sigma, mirrored):
    """A Gaussian, 4 sigma far. Past the edge: the map mirrored, or nothing."""
    reach = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * np.arange(-reach, reach + 1) ** 2 / (sigma * sigma))
    k = torch.from_numpy((k / k.sum()).astype(np.float32))
    a = np.pad(a, reach, "symmetric") if mirrored else np.pad(a, reach)
    planes = torch.from_numpy(a.astype(np.float32))[None, None]
    return F.conv2d(F.conv2d(planes, k[None, None, :, None]), k[None, None, None, :])[0, 0].numpy()


def _connected(on, marks):
    """The cells of `on` that hang together with one of `marks`, by their sides. A row or column of such cells at a time."""
    def runs(cells):
        first = cells.copy()
        first[:, 1:] &= ~cells[:, :-1]
        return np.where(cells, first.ravel().cumsum().reshape(cells.shape), 0)

    def along(number, has):
        hit = np.zeros(number.max() + 1, bool)
        hit[number[has]] = True
        hit[0] = False
        return hit[number]

    marks, rows, cols, count = marks & on, runs(on), runs(on.T), -1
    while (now := int(marks.sum())) != count:
        count, marks = now, along(cols, along(rows, marks).T).T
    return marks


def _widened(a, by):
    planes = torch.from_numpy(a.astype(np.float32))[None, None]
    return F.max_pool2d(planes, 2 * by + 1, stride=1, padding=by)[0, 0].numpy()


# ---- the rules -------------------------------------------------------------------------------------------------------

@dataclass
class _Sheet:
    """The laid tiles together, which go over into each other."""
    at: tuple  # around them, with a margin where the photo goes on
    mask: np.ndarray
    grain: np.ndarray
    fade: np.ndarray  # toward cells that no tile covers
    chosen: np.ndarray | None  # what hangs together with a flagged head: 1, and 0 far from it; None: nothing does


@dataclass
class Map:
    cells: tuple  # those with a mask above 0, and one more on each side where the photo has one
    mask: np.ndarray
    grain: np.ndarray  # to add, levels of 0..255
    tone: np.ndarray  # 3 for each cell, to add to the 2x upscale
    grid: tuple = field(repr=False)

    def covers(self, head):
        """Whether a head lies in it. A sharp face in a soft picture would show: such a one is not drawn again."""
        x, y = (min(max(math.floor((a + b) / 4), 0), end - 1)
                for a, b, end in ((head.x0, head.x1, self.grid[2]), (head.y0, head.y1, self.grid[3])))
        there = _common((x, y, x + 1, y + 1), self.cells)
        return bool(there and self.mask[y - self.cells[1], x - self.cells[0]] > 0.5)


class Finder:
    """Which tiles of the 2x upscale are made and compared, and which heads are the ones. Ask next(), and put what was measured
    into `photo` (the blur of the photo, by the tile's number) and `seen`, until it wants nothing more. A pure function of
    what is known: the order does not matter."""

    def __init__(self, width, height, heads, tiles):
        """heads: those of SmallFaces.soft. tiles: what is visible of each tile of the 2x upscale."""
        self.size, self.heads = (width, height), heads
        self.grid = 0, 0, (width + 1) // 2, (height + 1) // 2
        self.whole = [whole_cells(tile, width, height) for tile in tiles]
        self.cells = [whole and (*whole[:2], self.grid[2] if tile[2] >= width else whole[2],
                                 self.grid[3] if tile[3] >= height else whole[3]) for tile, whole in zip(tiles, self.whole)]
        self.photo, self.seen, self.flagged, self.laid = {}, {}, [], []

    def know_photo(self, tile, blur):
        """blur: of the whole cells of the tile."""
        self.photo[tile] = _filled(blur, self.whole[tile], self.cells[tile])

    def know_seen(self, tile, seen):
        self.seen[tile] = Seen(*(_filled(a, self.whole[tile], self.cells[tile]) for a in seen[:5]), seen.grain)

    def _tile_of(self, head):
        """The tile whose edges are farthest from the middle of the head."""
        x, y = (head.x0 + head.x1) / 2, (head.y0 + head.y1) / 2
        best, depth = None, 0.0
        for i, c in enumerate(self.cells):
            if c:
                d = min(math.inf if c[0] <= 0 else x - 2 * c[0], math.inf if c[1] <= 0 else y - 2 * c[1],
                        math.inf if c[2] >= self.grid[2] else 2 * c[2] - x, math.inf if c[3] >= self.grid[3] else 2 * c[3] - y)
                if best is None or d > depth:
                    best, depth = i, d
        return best

    def next(self):
        """What to find out now: the tiles where the blur of the photo is wanted, and those that are wanted at 2x."""
        photo, tiles, self.flagged = set(), set(), []
        for head in self.heads:
            t = self._tile_of(head)
            if t is None:
                continue
            x0, y0, x1, y1 = self.cells[t]
            at = (min(max(math.floor((head.y0 + head.y1) / 4), y0), y1 - 1) - y0,
                  min(max(math.floor((head.x0 + head.x1) / 4), x0), x1 - 1) - x0)
            if t not in self.photo:
                photo.add(t)
            elif self.photo[t][at] < _PHOTO_BLUR:
                continue
            elif t not in self.seen:
                tiles.add(t)
            elif self.seen[t].blur_twice[at] > max(_TWICE_BLUR, _SHARPENED * float(self.seen[t].blur_large[at])):
                self.flagged.append(head)

        laid = set()
        for t, c in enumerate(self.cells):
            if c and any(h.x0 - _AROUND < 2 * c[2] and h.x1 + _AROUND > 2 * c[0] and h.y0 - _AROUND < 2 * c[3]
                         and h.y1 + _AROUND > 2 * c[1] for h in self.flagged):
                (laid if t in self.seen else tiles).add(t)
        # The soft area goes on into the tiles beside, as far as it hangs together
        while laid and not photo and not tiles:
            sheet = self._together(sorted(laid))
            if sheet.chosen is None:
                break
            more = {q for t in laid for q in range(len(self.cells)) if q not in laid and self._goes_on(sheet, t, q)}
            laid |= more & self.seen.keys()
            tiles |= more - self.seen.keys()
            if not more & self.seen.keys():
                break
        self.laid = sorted(laid)
        return sorted(photo), sorted(tiles)

    def _goes_on(self, sheet, tile, beside):
        both = self.cells[beside] and _common(self.cells[tile], self.cells[beside])
        if not both or min(_shape(both)) < _SHARED:
            return False
        shows = (_part(sheet.mask * sheet.chosen, both, sheet.at) * _part(self.seen[tile].detail, both, self.cells[tile]) > _SEEN)
        return int(shows.sum()) * _ONE_IN > shows.size

    def _together(self, laid):
        at = _grown(_around(self.cells[t] for t in laid), _MARGIN, self.grid)
        mask, grain, cover = (np.zeros(_shape(at), np.float32) for _ in range(3))

        def ramp(first, end, last):
            """The way from 0 to 1 at the sides of a tile; the edge of the photo is none."""
            out, up = np.ones(end - first, np.float32), ((np.arange(_SEAM) + 0.5) / _SEAM).astype(np.float32)[:end - first]
            if first > 0:
                out[:len(up)] = up
            if end < last:
                out[len(out) - len(up):] = np.minimum(out[len(out) - len(up):], up[::-1])
            return out

        for t in laid:
            c = self.cells[t]
            share = np.minimum(ramp(c[0], c[2], self.grid[2]), ramp(c[1], c[3], self.grid[3])[:, None])
            _part(mask, c, at)[:] += share * self.seen[t].mask
            _part(grain, c, at)[:] += share * np.float32(self.seen[t].grain)
            _part(cover, c, at)[:] += share
        there = cover > 0
        for a in (mask, grain):
            np.divide(a, cover, out=a, where=there)
        fade = self._fade(there)
        return _Sheet(at, mask, grain, fade, self._choose(at, mask * fade))

    @staticmethod
    def _fade(there):
        """0 up to _FADE_NONE cells from the nearest one without a tile, 1 from _FADE_FULL on."""
        far, up = np.float32(_FADE_FULL), np.where(there, np.float32(_FADE_FULL), np.float32(0))
        if there.all():
            return np.ones_like(up)
        for y in range(1, len(up)):  # how far it is in the column
            np.minimum(up[y], up[y - 1] + 1, out=up[y])
        for y in range(len(up) - 2, -1, -1):
            np.minimum(up[y], up[y + 1] + 1, out=up[y])
        square = np.pad(up * up, ((0, 0), (_FADE_FULL, _FADE_FULL)), constant_values=far * far)
        width, best = up.shape[1], up * up
        for k in range(1, _FADE_FULL):
            for side in (_FADE_FULL - k, _FADE_FULL + k):
                np.minimum(best, square[:, side:side + width] + np.float32(k * k), out=best)
        t = np.clip((np.sqrt(best) - _FADE_NONE) / np.float32(_FADE_FULL - _FADE_NONE), 0, 1)
        return t * t * (3 - 2 * t)

    def _choose(self, at, mask):
        """Only what hangs together with a flagged head: a blurred thing elsewhere may be one that the 4x upscale does well."""
        marks = np.zeros(mask.shape, bool)
        for h in self.flagged:
            box = _common((math.floor(h.x0 / 2), math.floor(h.y0 / 2), math.ceil(h.x1 / 2), math.ceil(h.y1 / 2)), at)
            if box:
                _part(marks, box, at)[:] = True
        marks = _connected(mask > _PART, marks)
        return np.minimum(_soften(_widened(marks, _WIDEN), _NEAR_SIGMA, True), 1) if marks.any() else None

    # ---- the map

    def means_cells(self):
        """The cells of which map() wants the means of the 2x upscale."""
        return _around(self.whole[t] for t in self.laid)

    def map(self, means):
        """Where the laid tiles go, with their grain and tones; None: nothing is soft. means: of the finished 2x upscale of these
        tiles and no others, 3 for each of the means_cells()."""
        sheet = self._together(self.laid)
        if sheet.chosen is None:
            return None
        mask = sheet.mask * sheet.chosen * sheet.fade
        mask[~(mask >= np.float32(_LEAST))] = 0
        ys, xs = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
        if not len(xs):
            return None
        left, top = sheet.at[:2]
        cells = _grown((left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1), 1, self.grid)
        return Map(cells, _part(mask, cells, sheet.at).copy(), _part(sheet.grain, cells, sheet.at).copy(),
                   self._tones(cells, sheet.at, means), self.grid)

    def _tones(self, cells, sheet, means):
        """What the 2x upscale lacks to the tones of the 4x one: its lightness only where it is broad, its color as it is, but
        for a little softness. From the covered cells alone, as far as the blur sees."""
        at, has = _grown(cells, int(4 * _TONE_SIGMA + 0.5), sheet), self.means_cells()
        lacks, there = np.zeros((*_shape(at), 3), np.float32), np.zeros(_shape(at), bool)
        # (a cell half outside the photo has the values of its neighbor, here too)
        ys = np.clip(np.arange(at[1], at[3]), has[1], has[3] - 1) - has[1]
        xs = np.clip(np.arange(at[0], at[2]), has[0], has[2] - 1) - has[0]
        small = means[np.ix_(ys, xs)]
        for t in reversed(self.laid):  # of several the one with the lowest number counts
            c = _common(self.cells[t], at)
            if c:
                _part(lacks, c, at)[:] = _part(self.seen[t].means, c, self.cells[t]) - _part(small, c, at)
                _part(there, c, at)[:] = True
        light = lacks @ np.array([0.299, 0.587, 0.114], np.float32)
        broad, fine = (_part(_soften(there, sigma, False), cells, at) for sigma in (_TONE_SIGMA, _COLOR_SIGMA))
        light_there, there = _part(_soften(light, _TONE_SIGMA, False), cells, at), _part(there, cells, at)
        out = np.zeros((*_shape(cells), 3), np.float32)
        for k in range(3):
            color = _part(_soften(lacks[..., k] - light, _COLOR_SIGMA, False), cells, at)
            out[there, k] = light_there[there] / broad[there] + color[there] / fine[there]
        return out


# ---- the engine ------------------------------------------------------------------------------------------------------

def tiles_of(library, grid):
    """What is visible of each tile of the 2x upscale, in pixels of the photo; and where the pixels of each begin there, and how
    many it has: x, y, width, height at 2x."""
    visible, output = [], []
    for i in range(grid.tile_count):
        t = api.srup_tile_info()
        t.size = C.sizeof(t)
        library.check(library.srup_grid_tile(C.byref(grid), i, 0, C.byref(t)), "plan the tiles")
        v, o = t.visible, t.output
        visible.append((v.x // 2, v.y // 2, (v.x + v.width) // 2, (v.y + v.height) // 2))
        output.append((o.x, o.y, o.width, o.height))
    return visible, output


def blur_of_photo(library, card, photo, cells):
    """photo: in 8 bits. For each of these cells how blurred it is."""
    rgb = np.ascontiguousarray(photo[cells[1] * 2:cells[3] * 2, cells[0] * 2:cells[2] * 2].astype(np.float32) / 255)
    out = np.empty(_shape(cells), np.float32)
    library.check(library.srup_soft_blur(card, _fp(rgb), rgb.shape[1], rgb.shape[0], 0, 1, _fp(out), out.size), "measure the blur")
    return out


def compare(library, card, job, tile, output, large, cells):
    """A tile of the 2x upscale, without its neighbors, against the 4x upscale `large`. output: see tiles_of()."""
    left, top, width, height = output
    own = np.empty((height, width, 3), np.float32)
    library.check(library.srup_job_tile_pixels(job, tile, api.FORMAT_RGB_F32, own.ctypes.data, width * 12), "read a tile")
    own = np.ascontiguousarray(own[cells[1] * 4 - top:cells[3] * 4 - top, cells[0] * 4 - left:cells[2] * 4 - left])
    there = np.ascontiguousarray(large[cells[1] * 8:cells[3] * 8, cells[0] * 8:cells[2] * 8])
    maps, means = [np.empty(_shape(cells), np.float32) for _ in range(4)], np.empty((*_shape(cells), 3), np.float32)
    seen = api.srup_soft_seen()
    library.srup_soft_seen_init(C.byref(seen))
    seen.mask, seen.blur_twice, seen.blur_large, seen.detail = map(_fp, maps)
    seen.means = _fp(means)
    library.check(library.srup_soft_compare(card, _fp(own), 0, _fp(there), 0, own.shape[1], own.shape[0], C.byref(seen)),
                  "compare the upscales")
    return Seen(*maps, means, seen.grain)


def means_of(blend, cells):
    """The mean of each of these cells. blend: gives a part of the 2x upscale."""
    out = []
    for y in range(cells[1], cells[3], 64):
        px = blend((cells[0] * 4, y * 4, cells[2] * 4, min(y + 64, cells[3]) * 4))
        h, w = px.shape[0] // 4, px.shape[1] // 4
        out.append(px.reshape(h, 4, w, 4, 3).mean(axis=(1, 3), dtype=np.float64).astype(np.float32))
    return np.concatenate(out)


def lay(library, card, blend, soft, large):
    """Lays the soft parts on the 4x upscale, in place. blend: gives a part of the 2x upscale that has the laid tiles alone. When
    it fails, `large` is as it was."""
    height, width = large.shape[:2]
    cells, before = soft.cells, []
    # A cell counts up to the middles of those beside it.
    all_of_it = _common((cells[0] * 8 - 4, cells[1] * 8 - 4, cells[2] * 8 + 4, cells[3] * 8 + 4), (0, 0, width, height))
    try:
        for y in range(all_of_it[1] // _PIECE * _PIECE, all_of_it[3], _PIECE):
            for x in range(all_of_it[0] // _PIECE * _PIECE, all_of_it[2], _PIECE):
                r = _common((x, y, x + _PIECE, y + _PIECE), all_of_it)
                # Its cells and one more on each side; outside the map all is 0
                at = _common((r[0] // 8 - 1, r[1] // 8 - 1, (r[2] + 7) // 8 + 1, (r[3] + 7) // 8 + 1), soft.grid)
                there = _common(at, cells)
                if not there or not _part(soft.mask, there, cells).any():
                    continue
                maps = [np.zeros((*_shape(at), *a.shape[2:]), np.float32) for a in (soft.mask, soft.grain, soft.tone)]
                for to, a in zip(maps, (soft.mask, soft.grain, soft.tone)):
                    _part(to, there, at)[:] = _part(a, there, cells)
                layer = api.srup_soft_layer()
                library.srup_soft_layer_init(C.byref(layer))
                layer.full_width, layer.full_height = width // 2, height // 2
                px = _common((r[0] // 2 - 2, r[1] // 2 - 2, (r[2] + 1) // 2 + 2, (r[3] + 1) // 2 + 2), (0, 0, width // 2, height // 2))
                twice = blend(px)
                layer.twice, (layer.x, layer.y), (layer.height, layer.width) = _fp(twice), px[:2], _shape(px)
                layer.mask, layer.grain, layer.tone = map(_fp, maps)
                (layer.cell_x, layer.cell_y), (layer.cells_high, layer.cells_wide) = at[:2], _shape(at)
                place = large[r[1]:r[3], r[0]:r[2]]
                piece = np.ascontiguousarray(place).copy()
                library.check(library.srup_soft_apply(card, C.byref(layer), _fp(piece), piece.shape[1], piece.shape[0], 0,
                                                      r[0], r[1]), "lay the soft parts on")
                before.append((place, place.copy()))
                place[:] = piece
    except BaseException:
        for place, was in before:
            place[:] = was
        raise
