"""Faces: the network that finds them, red eye removal, and which small faces are drawn again and how they are laid back.

Ported from src/app/FaceFinder.cpp, RedEyes.cpp, FaceRules.cpp, SmallFaces.cpp, Redraw.cpp and LayBack.cpp. On the CPU,
as in the app. Pictures are H x W x 3 numpy arrays. Boxes are in pixels, where the first pixel covers 0..1.
"""
import functools
import heapq
import json
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

# ---- the network -------------------------------------------------------------------------------------------------

_AROUND = 224  # the network sees 219 pixels around a cell: with these, a part answers as the whole picture does
_PART = 1536  # pixels of the copy that go through at a time, each way


class Box(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0


def _read(path):
    with open(path, "rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 2 <= length <= 1 << 20:
            raise ValueError("it is no safetensors file")
        header = json.loads(f.read(length))
        data = f.read()
    meta = header.pop("__metadata__", {})
    if meta.get("srup.kind") != "face-finder" or meta.get("srup.format") != "1":
        raise ValueError("it is not a face finder these nodes know")
    layers = {}
    for name, t in header.items():
        start, end = t["data_offsets"]
        if t["dtype"] != "F32" or end - start != 4 * math.prod(t["shape"]) or end > len(data):
            raise ValueError("it is damaged")
        layers[name] = torch.frombuffer(bytearray(data[start:end]), dtype=torch.float32).view(t["shape"])
        if not bool((layers[name].abs() <= 1000).all()):
            raise ValueError("it is damaged")
    return layers


class FaceNet:
    def __init__(self, path):
        try:
            layers = _read(path)
            self._weights = {name[:-2]: self._shaped(name[:-2], w, layers[name[:-2] + ".b"])
                             for name, w in layers.items() if name.endswith(".w")}
            self._run(torch.zeros(1, 3, 32, 32))
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError, OSError) as e:
            raise RuntimeError(f"{path}: the network that finds faces cannot be read: {e}") from None

    @staticmethod
    def _shaped(name, w, b):
        if name == "stem":  # row, column, channel -> out
            return w.view(3, 3, 3, -1).permute(3, 2, 0, 1).contiguous(), b
        if name.endswith(".depth"):
            return w.t().reshape(-1, 1, 3, 3), b
        return w.t().reshape(w.shape[1], w.shape[0], 1, 1), b

    def _unit(self, name, x, relu=True):
        x = torch.nn.functional.conv2d(x, *self._weights[name + ".point"])
        w, b = self._weights[name + ".depth"]
        x = torch.nn.functional.conv2d(x, w, b, padding=1, groups=w.shape[0])
        return x.relu_() if relu else x

    def _run(self, x):
        def pool(x):
            return torch.nn.functional.max_pool2d(x, 2)

        def doubled(x):
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")

        unit = self._unit
        x = torch.nn.functional.conv2d(x, *self._weights["stem"], stride=2, padding=1).relu_()
        x = pool(unit("b0", x))
        x = unit("b1.1", unit("b1.0", x))
        x = pool(unit("b2.1", unit("b2.0", x)))
        c8 = unit("b3.1", unit("b3.0", x))
        c16 = unit("b4.1", unit("b4.0", pool(c8)))
        c32 = unit("b5.1", unit("b5.0", pool(c16)))
        p32 = unit("lat32", c32)
        p16 = unit("lat16", c16 + doubled(p32))
        p8 = unit("lat8", c8 + doubled(p16))
        return {8: unit("head8", p8, False), 16: unit("head16", p16, False), 32: unit("head32", p32, False)}

    @torch.inference_mode()
    def find(self, photo, enlarged=3.0, sure=0.5, overlap=0.3, check=None):
        """The faces of a picture (uint8, or float 0..1) in a copy `enlarged` times its size, the surest first.
        check: called now and then; it may raise."""
        height, width = photo.shape[:2]
        w, h = (max(1, round(side * enlarged)) for side in (width, height))  # round: halves to even, as lrint
        across, down = _shares(width, w), _shares(height, h)
        sure = min(max(sure, 0.001), 0.999)
        least = math.log(sure * sure / (1 - sure * sure))  # both numbers have to be above the square of what is asked for
        largest = 8.0 * max(w, h)
        boxes = []
        for y, top, bottom, tall in _parts(-(-h // 32) * 32):
            for x, left, right, wide in _parts(-(-w // 32) * 32):
                if check:
                    check()
                copy = torch.zeros(1, 3, tall, wide)  # black beside and below it
                if x < w and y < h:
                    part = _copy(photo, across, down, x, min(x + wide, w), y, min(y + tall, h))
                    copy[0, :, :part.shape[0], :part.shape[1]] = part.permute(2, 0, 1)
                for size, out in self._run(copy).items():
                    out = out[0, :, (top - y) // size:(bottom - y) // size, (left - x) // size:(right - x) // size]
                    cy, cx = torch.nonzero((out[0] >= least) & (out[1] >= least), as_tuple=True)
                    v = out[:, cy, cx]
                    score = (v[0].sigmoid() * v[1].sigmoid()).sqrt()
                    mx, my = (cx + left // size + v[2]) * size, (cy + top // size + v[3]) * size
                    bw, bh = v[4].exp() * size / 2, v[5].exp() * size / 2
                    good = (score > sure) & (bw < largest) & (bh < largest)
                    fx, fy = width / w, height / h
                    found = torch.stack([(mx - bw) * fx, (my - bh) * fy, (mx + bw) * fx, (my + bh) * fy, score])
                    boxes += [Box(*b) for b in found[:, good].t().tolist()]
        return remove_doubles(boxes, overlap)


def _parts(total):
    """(start, first own pixel, end of the own ones, length) of each part, in whole cells of 32."""
    if total <= _PART:
        return [(0, 0, total, total)]
    out, done = [], 0
    while done < total:
        at = min(max(done - _AROUND, 0), total - _PART)
        end = total if at + _PART == total else at + _PART - _AROUND
        out.append((at, done, end, _PART))
        done = end
    return out


def _shares(size, to):
    """For each pixel of the copy: the first pixel of the photo that it is made of, and how much each from there on counts.
    Enlarged: linear between the pixels. Smaller: a mean of those it lies on and beside, the near ones more."""
    i = np.arange(to, dtype=np.float64)
    if to >= size:
        at = np.clip((i + 0.5) * size / to - 0.5, 0, size - 1)
        first = at.astype(np.int64)
        share = np.stack([1 - (at - first), at - first])
    else:
        reach, middle = size / to, (i + 0.5) * size / to
        first = np.maximum(np.floor(middle - reach).astype(np.int64), 0)
        place = first + np.arange(math.ceil(2 * reach) + 1)[:, None]
        share = np.where(place < size, np.maximum(1 - np.abs(place + 0.5 - middle) / reach, 0), 0)
        share /= share.sum(axis=0)
    return torch.from_numpy(first), torch.from_numpy(share.astype(np.float32)), size


def _copy(photo, across, down, x0, x1, y0, y1):
    """The pixels x0..x1, y0..y1 of the copy, 0..255."""
    first, share, size = down
    first, share = first[y0:y1], share[:, y0:y1]
    top, bottom = int(first[0]), min(int(first[-1]) + share.shape[0], size)
    rows = np.ascontiguousarray(photo[top:bottom])
    if not rows.flags.writeable:
        rows = rows.copy()
    rows = torch.from_numpy(rows)
    rows = rows.float() if photo.dtype == np.uint8 else rows.clamp(0, 1) * 255
    at, part, wide = across
    at, part = at[x0:x1], part[:, x0:x1]
    line = torch.zeros(rows.shape[0], x1 - x0, 3)
    for k in range(part.shape[0]):
        line += rows.index_select(1, (at + k).clamp(max=wide - 1)) * part[k][None, :, None]
    out = torch.zeros(y1 - y0, x1 - x0, 3)
    for k in range(share.shape[0]):
        out += line.index_select(0, (first + k).clamp(max=size - 1) - top) * share[k][:, None, None]
    return out


@functools.lru_cache(maxsize=1)
def load(path):
    return FaceNet(path)


def _doubled(b, kept, overlap):
    """Whether b has more in common with one of `kept` (n x 4) than `overlap` of what they cover together."""
    if not len(kept):
        return False
    k = np.asarray(kept, np.float64)
    w = np.minimum(b[2], k[:, 2]) - np.maximum(b[0], k[:, 0])
    h = np.minimum(b[3], k[:, 3]) - np.maximum(b[1], k[:, 1])
    both = np.maximum(w, 0) * np.maximum(h, 0)
    areas = (b[2] - b[0]) * (b[3] - b[1]) + (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    return bool(np.any(both > overlap * (areas - both)))


def _usable(b):
    return all(map(math.isfinite, b[:4])) and b.x1 > b.x0 and b.y1 > b.y0


def remove_doubles(boxes, overlap=0.3):
    out = []
    for b in sorted(boxes, key=lambda b: (-b.score, b.y0, b.x0, b.y1, b.x1)):
        if _usable(b) and not _doubled(b, [k[:4] for k in out], overlap):
            out.append(b)
    return out


# ---- red eyes ----------------------------------------------------------------------------------------------------

class RedEye(NamedTuple):
    x: float
    y: float
    r: float
    low: float  # how red a pixel is: up to here it stays, from `high` on it is changed wholly
    high: float


@dataclass
class _Spot:  # x, y in widths and heights of the face; d: the larger side, in widths
    eye: RedEye
    x: float
    y: float
    d: float
    red: float
    tighter: bool


def _redness(r, g, b, dark):
    return np.maximum(0.0, (r - np.maximum(g, b)) / np.maximum(r, dark))


def _misfit(a, b, tall):
    """How badly two spots fit as the eyes of one face; None: they cannot be."""
    dx, dy = abs(a.x - b.x), abs(a.y - b.y) * tall
    apart, mx, my = math.hypot(dx, dy), (a.x + b.x) / 2, (a.y + b.y) / 2
    size = max(a.d, b.d) / min(a.d, b.d)
    if apart < 0.22 or apart > 0.65 or dy > 0.6 * dx or size > 2.2 or not 0.18 <= mx <= 0.82 or not 0.18 <= my <= 0.54:
        return None
    return abs(apart - 0.43) + abs(my - 0.38) + 0.2 * (size - 1) + 0.05 * (a.tighter + b.tighter)


def _connected(red, least, first, last):
    """The groups of touching pixels (corners count) that are at least so red and begin in the rows first..last."""
    height, width = red.shape
    left = red >= least
    for y, x in np.argwhere(left[first:last]) + (first, 0):
        if not left[y, x]:
            continue
        left[y, x] = False
        group, k = [(int(y), int(x))], 0
        while k < len(group):
            cy, cx = group[k]
            k += 1
            for v in range(max(cy - 1, 0), min(cy + 2, height)):
                for u in range(max(cx - 1, 0), min(cx + 2, width)):
                    if left[v, u]:
                        left[v, u] = False
                        group.append((v, u))
        yield np.array(group)


def _eyes_of(rgb, face):
    height, width = rgb.shape[:2]
    fw, fh = face.x1 - face.x0, face.y1 - face.y0
    if not (fw >= 24 and fh >= 24):  # a pupil has no whole pixel there
        return []
    x0, x1 = (int(min(max(v, 0), width)) for v in (face.x0, face.x1))
    y0, y1 = (int(min(max(v, 0), height)) for v in (face.y0, face.y1))
    k = max(1, int(fw / 300))  # a copy in which the face is some 300 pixels wide at most
    cw, ch = (x1 - x0) // k, (y1 - y0) // k
    if cw < 8 or ch < 8:
        return []
    part = rgb[y0:y0 + ch * k, x0:x0 + cw * k].reshape(ch, k, cw, k, 3).sum(axis=(1, 3), dtype=np.int64)
    r, g, b = (part[..., c] / (255.0 * k * k) for c in range(3))
    red = _redness(r, g, b, 0.3)
    skin = np.sort(red[ch // 5:ch * 9 // 10, cw // 5:cw * 4 // 5], axis=None)
    own = float(skin[len(skin) // 2])  # the face's own redness
    high = max(0.42, own + 0.18)
    if high > 0.8:
        return []
    spots = []
    # Twice: with the second, higher one a pupil comes free from red skin that it runs into
    for tighter in (False, True):
        least = high + 0.1 if tighter else high
        for group in _connected(red, least, ch * 8 // 100, ch * 64 // 100):
            (t, l), (bottom, right) = group.min(axis=0), group.max(axis=0) + 1
            bw, bh, count = int(right - l), int(bottom - t), len(group)
            side = max(bw, bh)
            d = side * k / fw
            if side * k < 3 or d < 0.015 or d > 0.17:
                continue
            if min(bw, bh) < (0.3 if side <= 3 else 0.5) * side or count < 0.42 * bw * bh:  # a line, a ring, a rag
                continue
            # The iris around it is not red, and not lighter: a pupil throws the flash back, a shadow on the skin does not.
            mx, my, past = (l + right) / 2, (t + bottom) / 2, 1.1 * side + 1
            ys = slice(max(0, int(my - past)), min(ch, int(my + past) + 1))
            xs = slice(max(0, int(mx - past)), min(cw, int(mx + past) + 1))
            away = np.hypot(np.arange(ys.start, ys.stop)[:, None] + 0.5 - my, np.arange(xs.start, xs.stop) + 0.5 - mx)
            ring = (away >= 0.7 * side + 0.5) & (away <= past)
            near = (away >= 0.55 * side) & (away <= 0.85 * side + 0.5) & (away <= past)
            if not ring.any() or not near.any() or int((red[ys, xs][ring] >= least).sum()) * 6 > int(ring.sum()):
                continue
            shine = float(r[group[:, 0], group[:, 1]].mean())
            mean = float(red[group[:, 0], group[:, 1]].mean())
            if shine < 0.35 or shine < float(r[ys, xs][near].mean()) or mean < least + 0.06:
                continue
            eye = RedEye(x0 + mx * k, y0 + my * k, side * k / 2, (own + high) / 2, high)
            spots.append(_Spot(eye, (eye.x - face.x0) / fw, (eye.y - face.y0) / fh, d, mean, tighter))
    best = None
    for i, a in enumerate(spots):
        for b in spots[i + 1:]:
            misfit = _misfit(a, b, fh / fw)
            if misfit is not None and (best is None or misfit < best[0]):
                best = misfit, a, b
    if best:
        return [s.eye for s in sorted(best[1:], key=lambda s: s.x)]
    # One alone, for the other can be shut or turned away: only where an eye of an upright face is, and no speck
    alone = [s for s in spots if not s.tighter and s.eye.r >= 2.5
             and min(math.hypot(s.x - 0.29, s.y - 0.38), math.hypot(s.x - 0.71, s.y - 0.38)) < 0.13]
    return [max(alone, key=lambda s: s.red).eye] if alone else []


def red_eyes_in(rgb8, faces):
    return [eye for face in faces for eye in _eyes_of(rgb8, face)]


def find_red_eyes(net, rgb8, check=None):
    longest, found = max(rgb8.shape[:2]), []
    # The network knows faces of some 10 to 300 pixels: the photo at two sizes, the second for one that fills the picture
    for side in (1600, 400):
        enlarged = min(1.0, side / longest)
        found += net.find(rgb8, enlarged, 0.6, check=check)
        if enlarged * longest <= 400:
            break
    return red_eyes_in(rgb8, remove_doubles(found))


def fix_red_eyes(rgb8, eyes):
    """A copy without the red in them. Every other pixel keeps its value, and so does the light that glints in the eye."""
    out = rgb8.copy()
    height, width = out.shape[:2]

    def smooth(start, end, v):
        t = np.clip((v - start) / max(end - start, 1e-4), 0, 1)
        return t * t * (3 - 2 * t)

    for e in eyes:
        full, none = e.r * 1.2 + 0.5, e.r * 1.6 + 1.5  # the red runs over the edge of the pupil
        ys = slice(max(0, math.floor(e.y - none)), min(height, math.ceil(e.y + none)))
        xs = slice(max(0, math.floor(e.x - none)), min(width, math.ceil(e.x + none)))
        c = out[ys, xs].astype(np.float32) / np.float32(255)
        away = np.hypot(np.arange(ys.start, ys.stop)[:, None] + 0.5 - e.y, np.arange(xs.start, xs.stop) + 0.5 - e.x)
        share = (1 - smooth(full, none, away)) * smooth(e.low, e.high, _redness(c[..., 0], c[..., 1], c[..., 2], 0.1))
        pupil = (c[..., 1] + c[..., 2]) / 2 * 0.85  # the flash has made the other two a little lighter, too
        fixed = np.clip((c + (pupil[..., None] - c) * share[..., None]) * 255 + 0.5, 0, 255).astype(np.uint8)
        out[ys, xs] = np.where(share[..., None] > 0, fixed, out[ys, xs])
    return out


def remove_red_eyes(net, rgb8, check=None):
    eyes = find_red_eyes(net, rgb8, check)
    return fix_red_eyes(rgb8, eyes) if eyes else rgb8


# ---- small faces: which, and in which windows ----------------------------------------------------------------------

SCALES = 2, 4
SURE_FACE, WEAK_FACE = 0.5, 0.05  # the least score of a face, and of a find that is one only among others
WINDOW, _MARGIN = 128, 14  # a window's side in pixels of the photo, and what a head has around it
_PAST_HEAD = 0.62 * 1.15 - 0.5  # how far the ellipse of a head reaches past its box, for each pixel of it


class Head(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


def small_head(scale):
    """Heads less high than this, in pixels of the result, are drawn again."""
    return 140 if scale > 3 else 80


def head_of(f):
    w, h, cx, cy = f.x1 - f.x0, f.y1 - f.y0, (f.x0 + f.x1) / 2, (f.y0 + f.y1) / 2
    return Head(cx - 0.95 * w, cy - h, cx + 0.95 * w, cy + 0.68 * h)


def _rounded(head):
    return Head(*(math.copysign(math.floor(abs(v) * 4 + 0.5), v) / 4 for v in head))  # to quarters


def in_crowd(found, scale):
    """Which finds of the first search are people in a crowd, also far too blurred ones to be found alone: at least five
    others about as large lie within two heads' heights, with some certainty together, and three sure faces within five.
    Only a sure face not much larger than a head that is drawn again is one of the three: larger ones say nothing about
    finds far smaller than the real people, which were hair, coats and flowers."""
    if not found:
        return []
    heads = np.array([head_of(f) for f in found], np.float64)
    score = np.array([f.score for f in found], np.float64)
    x, y, h = (heads[:, 0] + heads[:, 2]) / 2, (heads[:, 1] + heads[:, 3]) / 2, heads[:, 3] - heads[:, 1]
    counts = (h > 0) & (h <= 60)
    witness = 1.2 * small_head(scale) / scale  # in pixels of the photo
    certain, sure = np.floor(np.minimum(score, SURE_FACE) * 1e6 + 0.5), score >= SURE_FACE
    out = []
    for i in range(len(found)):
        if not counts[i]:
            out.append(False)
            continue
        like = counts & (h[i] < 2 * h) & (h < 2 * h[i])
        away = ((x - x[i]) ** 2 + (y - y[i]) ** 2) / np.maximum(h, h[i]) ** 2
        like &= away > 0.35 * 0.35  # nearer it is the same head
        near = like & (away < 2 * 2)
        vouch = like & sure & (away < 5 * 5) & (h < witness)
        out.append(bool(near.sum() >= 5 and certain[near].sum() >= 800000 and vouch.sum() >= 3))
    return out


def _on_person(find, person):
    """Whether a weak find lies on the head or the chest of a person who is far larger: an ear, a mouth or a badge."""
    h, dx = person.height, abs(find.x0 + find.x1 - person.x0 - person.x1) / 2
    dy = (find.y0 + find.y1 - person.y0 - person.y1) / 2
    return find.height < 0.8 * h and -0.6 * h < dy < 2 * h and dx < (0.5 if dy < 0.55 * h else 0.9) * h


def _crowd_boxes(people, width, height):
    """What is drawn again of the people in a crowd: more than the heads, so that nothing garbled is left between them. The
    surest come first; one whose middle another one covers already adds nothing."""
    cells, out = {}, []  # by place, in cells of 32 pixels
    for f in sorted(people, key=lambda f: (-f.score, f.y0, f.x0, f.y1, f.x1)):
        head = head_of(f)
        h, x, y = head.height, (head.x0 + head.x1) / 2, (head.y0 + head.y1) / 2 + 0.15 * head.height
        box = _rounded(Head(x - 0.62 * h, y - 0.7 * h, x + 0.62 * h, y + 0.7 * h))
        if not (box.x1 > 0 and box.y1 > 0 and box.x0 < width and box.y0 < height):
            continue
        x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        cx, cy = math.floor(x / 32), math.floor(y / 32)
        near = (k for j in range(cy - 1, cy + 2) for i in range(cx - 1, cx + 2) for k in cells.get((j, i), ()))
        if any(box.height <= 1.2 * k.height and ((x - (k.x0 + k.x1) / 2) / k.width) ** 2
               + ((y - (k.y0 + k.y1) / 2) / k.height) ** 2 < 0.35 * 0.35 for k in near):
            continue
        cells.setdefault((cy, cx), []).append(box)
        out.append(box)
    return out


@dataclass
class Window:
    x: int
    y: int
    w: int
    h: int
    heads: list = field(default_factory=list)  # numbers in SmallFaces.heads

    def holds(self, need):
        return (need[0] >= self.x and need[1] >= self.y and need[2] <= self.x + self.w and need[3] <= self.y + self.h)


class _Cover:
    """The heads of a photo, and three ways to put them into windows; each a list of the heads that share one."""

    def __init__(self, heads, width, height, close):
        self.W, self.H, self.sw, self.sh = width, height, min(WINDOW, width), min(WINDOW, height)
        self.own, self.needs, self.order, self.alone = [], [], [], []
        for i, q in enumerate(heads):
            own = (min(max(q.x0, 0.0), width), min(max(q.y0, 0.0), height),
                   min(max(q.x1, 0.0), width), min(max(q.y1, 0.0), height))
            margin = 0.0 if i < close else _MARGIN
            mx, my = max(margin, _PAST_HEAD * q.width), max(margin, _PAST_HEAD * q.height)
            need = (max(own[0] - mx, 0.0), max(own[1] - my, 0.0), min(own[2] + mx, width), min(own[3] + my, height))
            self.own.append(own)
            self.needs.append(need)
            large = need[2] - math.floor(need[0]) > self.sw or need[3] - math.floor(need[1]) > self.sh
            (self.alone if large else self.order).append(i)

    def by_rows(self, columns):
        """The topmost head left sets the row, the leftmost one in it the window, which takes all that fit."""
        d, a = (0, 1) if columns else (1, 0)  # which way is down, and which across
        sides, photo = (self.sw, self.sh), (self.W, self.H)
        needs, out = self.needs, []
        left = sorted(self.order, key=lambda i: needs[i][d])
        while left:
            first = left[0]
            y = min(max(int(needs[first][d]), 0), photo[d] - sides[d])
            row = [i for i in left if needs[i][d + 2] <= y + sides[d]]
            x = min(max(int(min(needs[i][a] for i in row)), 0), photo[a] - sides[a])
            group = [i for i in row if needs[i][a + 2] <= x + sides[a]]
            out.append(group)
            group = set(group)
            left = [i for i in left if i not in group]
        return out

    def by_most(self):
        """Always the window that holds the most of those left. For few heads; None: too many."""
        if len(self.order) > 400:
            return None
        needs, sw, sh, left, tries = self.needs, self.sw, self.sh, set(self.order), []

        def inside(x, y):
            window = Window(x, y, sw, sh)
            return [i for i in self.order if i in left and window.holds(needs[i])]

        for i in self.order:
            x = min(max(int(needs[i][0]), 0), self.W - sw)
            for j in self.order:
                window = Window(x, min(max(int(needs[j][1]), 0), self.H - sh), sw, sh)
                if window.holds(needs[i]) and window.holds(needs[j]):
                    tries.append((window.y, x))
            if len(tries) > 4000:
                return None
        # What was counted before can only have become less: only the best one is counted again
        best = [(-len(inside(x, y)), y, x) for y, x in tries]
        heapq.heapify(best)
        out = []
        while best:
            _, y, x = heapq.heappop(best)
            group = inside(x, y)
            if not group:
                continue
            if best and len(group) < -best[0][0]:
                heapq.heappush(best, (-len(group), y, x))
                continue
            left.difference_update(group)
            out.append(group)
        return out

    def window(self, group):
        """In the middle of its heads."""
        def placed(axis, side, photo):
            low, high = min(self.needs[i][axis] for i in group), max(self.needs[i][axis + 2] for i in group)
            middle = (min(self.own[i][axis] for i in group) + max(self.own[i][axis + 2] for i in group)) / 2
            at, most, least = math.floor(middle - side / 2), math.floor(low), math.ceil(high) - side
            if least <= most:
                at = min(max(at, least), most)
            return min(max(at, 0), max(photo - side, 0))
        return Window(placed(0, self.sw, self.W), placed(1, self.sh, self.H), self.sw, self.sh)

    def finish(self, groups):
        out = [self.window(g) for g in groups]
        # In the order in which the app looks through them, which decides between equals
        order = sorted(range(len(out)), key=lambda k: (min(out[k].y // self.sh, self.H // self.sh),
                                                       min(out[k].x // self.sw, self.W // self.sw), k))
        around = {i: [k for k in order if out[k].holds(self.needs[i])] for i in self.order}
        holds = [[i for i in self.order if k in around[i]] for k in range(len(out))]
        times = {i: len(around[i]) for i in self.order}
        # Some hold nothing any more that no other window has: out with them, those with the fewest heads first
        gone = set()
        for k in sorted(range(len(out)), key=lambda k: len(holds[k])):
            if all(times[i] >= 2 for i in holds[k]):
                gone.add(k)
                for i in holds[k]:
                    times[i] -= 1
        # Each head from the window in which it lies farthest from the border; the edge of the photo is none
        for i in self.order:
            own = self.own[i]
            most, best = -1, 0
            for k in around[i]:
                if k in gone:
                    continue
                a, d = out[k], 1e9
                if a.x > 0:
                    d = min(d, own[0] - a.x)
                if a.y > 0:
                    d = min(d, own[1] - a.y)
                if a.x + a.w < self.W:
                    d = min(d, a.x + a.w - own[2])
                if a.y + a.h < self.H:
                    d = min(d, a.y + a.h - own[3])
                if d > most:
                    most, best = d, k
            out[best].heads.append(i)
        return [w for w in out if w.heads]


def cover_heads(heads, width, height, close=0):
    """Few windows of the photo that hold every head with some of its surroundings. The first `close` ones bring their own."""
    if not heads:
        return []
    cover = _Cover(heads, width, height, close)
    out = cover.finish(cover.by_rows(False))
    for groups in (cover.by_rows(True), cover.by_most()):
        if groups:
            other = cover.finish(groups)
            if len(other) < len(out):
                out = other
    for i in cover.alone:
        window = cover.window([i])
        window.heads = [i]
        out.append(window)
    return sorted(out, key=lambda w: (w.y, w.x, w.heads))


class SmallFaces:
    """Which heads of one photo are drawn again, in which windows. found: the first search's, from WEAK_FACE on."""

    def __init__(self, found, width, height, scale):
        self.width, self.height, self.scale = width, height, scale
        found = [Box(*map(float, f)) for f in found]
        self.known = [f for f in found if f.score >= SURE_FACE]
        # Surely found, and not to be drawn again, or nearly so large
        large = [h for h in (_rounded(head_of(f)) for f in self.known) if h.height * scale >= 0.8 * small_head(scale)]
        people, heads = [], []
        for f, crowd in zip(found, in_crowd(found, scale)):
            h = _rounded(head_of(f))
            if not (self._small(h) and h.width > 0 and h.height > 0):
                continue
            if crowd and (f.score >= SURE_FACE or not any(_on_person(h, p) for p in large)):
                people.append(f)
            if not crowd and f.score >= SURE_FACE:
                heads.append(h)
        group = _crowd_boxes(people, width, height)
        self.crowd = len(group)  # so many, the first ones, are people in a crowd, with some of what is around them
        self.heads = sorted(group, key=self._place) + sorted(heads, key=self._place)
        self.first = len(self.heads)  # so many are of the first search: these alone have chosen the windows
        self.windows = cover_heads(self.heads, width, height, self.crowd)

    def _small(self, head):
        return head.height * self.scale < small_head(self.scale)

    def of_crowd(self, window):
        return any(i < self.crowd for i in window.heads)

    def _drawn_with_crowd(self, head):
        """What is laid back with the crowd is there already: from another window it would be a second face, half over it."""
        x, y = (head.x0 + head.x1) / 2, (head.y0 + head.y1) / 2
        return any(abs(x - (k.x0 + k.x1) / 2) < 0.4 * k.width and abs(y - (k.y0 + k.y1) / 2) < 0.4 * k.height
                   and head.height < k.height for k in self.heads[:self.crowd])

    @staticmethod
    def _place(h):
        return h.y0, h.x0, h.y1, h.x1

    def lies_in(self, head, window):
        """Whether the whole ellipse lies in it, or ends with the photo."""
        x, y = _PAST_HEAD * head.width, _PAST_HEAD * head.height
        return ((window.x <= 0 or head.x0 - x >= window.x) and (window.y <= 0 or head.y0 - y >= window.y)
                and (window.x + window.w >= self.width or head.x1 + x <= window.x + window.w)
                and (window.y + window.h >= self.height or head.y1 + y <= window.y + window.h))

    def _deepest(self, head, windows):
        best, depth = None, 0.0
        for w in windows:
            if not self.lies_in(head, w):
                continue
            far = math.inf
            d = min(far if w.x <= 0 else head.x0 - w.x, far if w.y <= 0 else head.y0 - w.y,
                    far if w.x + w.w >= self.width else w.x + w.w - head.x1,
                    far if w.y + w.h >= self.height else w.y + w.h - head.y1)
            if best is None or d > depth:
                best, depth = w, d
        return best

    def add(self, found):
        """What the second search has found: for each window its faces, in pixels of the photo from the window's corner. Only
        heads that are small, new, and lie wholly in a window."""
        more = []
        for w, boxes in zip(self.windows, found):
            for f in boxes:
                f = Box(float(f.x0) + w.x, float(f.y0) + w.y, float(f.x1) + w.x, float(f.y1) + w.y, float(f.score))
                if self.lies_in(_rounded(head_of(f)), w):  # half a face at the border is what a neighbor has whole
                    more.append(f)
        there, heads = [head_of(f) for f in self.known if _usable(f)], []
        for f in remove_doubles(more):
            head = head_of(f)
            if _doubled(head, there, 0.4):  # heads are compared, not faces
                continue
            there.append(head)
            self.known.append(f)
            if self._small(_rounded(head)) and not self._drawn_with_crowd(_rounded(head)):
                heads.append(_rounded(head))
        for head in sorted(heads, key=self._place):
            window = self._deepest(head, self.windows)
            if window is not None:
                window.heads.append(len(self.heads))
                self.heads.append(head)

    def settle(self, laid):
        """laid: for each window, whether its drawing is laid back. A later find in one that is not goes to one that is."""
        good = [w for w, there in zip(self.windows, laid) if there]
        for window, there in zip(self.windows, laid):
            if there:
                continue
            for i in [i for i in window.heads if i >= self.first]:
                best = self._deepest(self.heads[i], good)
                if best is not None:
                    window.heads.remove(i)
                    best.heads = sorted(best.heads + [i])


# ---- small faces: the pixels -------------------------------------------------------------------------------------------

_BLURRED, _HAZE = 0.65, 0.7  # so little fine detail: the photo is out of focus there, or the drawing came out as haze


def cut_out(rgb8, window):
    """The window, enlarged 2 times: across, then down. In one call it is up to Pillow which comes first."""
    top, bottom = max(0, window.y - 4), min(rgb8.shape[0], window.y + window.h + 4)  # two rows more count
    image = Image.fromarray(np.ascontiguousarray(rgb8[top:bottom]))
    w, h, y = window.w * 2, window.h * 2, window.y - top
    image = image.resize((w, bottom - top), Image.Resampling.BICUBIC, box=(window.x, 0, window.x + window.w, bottom - top))
    return np.array(image.resize((w, h), Image.Resampling.BICUBIC, box=(0, y, w, y + window.h)))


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


def _blur_matrix(size, sigma):
    """A Gauss filter, mirrored at the edges with the edge pixel twice."""
    reach = math.ceil(4 * sigma)
    k = np.exp(-0.5 * np.arange(-reach, reach + 1) ** 2 / (sigma * sigma))
    k /= k.sum()
    out = np.zeros((size, size), np.float32)
    rows = np.arange(size)
    for i, v in zip(range(-reach, reach + 1), k):
        at = (rows + i) % (2 * size)
        out[rows, np.where(at < size, at, 2 * size - 1 - at)] += np.float32(v)
    return out


def fine_share(image):
    """How strong the finest detail of a picture (2x of the photo) is against the broader: Redraw.cpp FineShare."""
    h, w = image.shape[:2]
    light = image.mean(axis=2, dtype=np.float32)[..., None]

    def blurred(x, sigma):
        return _both_ways(_blur_matrix(h, sigma), x, _blur_matrix(w, sigma))

    def strength(a, b):
        return float(np.std(a.astype(np.float64) - b))

    fine = blurred(light, 1.5)
    broad = blurred(fine, math.sqrt(9 - 2.25))
    of = strength(broad, blurred(broad, math.sqrt(36.0 - 9)))
    return strength(light, fine) / of if of > 1e-4 else 1.0  # an empty wall is not out of focus


def out_of_focus(normal, scale):
    return fine_share(reduced(normal, scale // 2)) < _BLURRED


def is_haze(drawn):
    """drawn: the window redrawn at 8 times the photo's size."""
    return fine_share(reduced(drawn, 4)) < _HAZE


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


def lay_back(result, faces, drawn):
    """Lays the redrawn windows (at the result's size; None: nothing) on the result, in place: the heads, as ellipses with a
    soft edge and the result's broad tones. Returns how many heads."""
    scale, pieces, count = faces.scale, [], 0
    for window, picture in zip(faces.windows, drawn):
        if picture is None or not window.heads:
            continue
        count += len(window.heads)
        x, y = window.x * scale, window.y * scale
        h, w = picture.shape[:2]
        heads = [faces.heads[i] for i in window.heads]
        sigma = float(np.median([head.height * scale for head in heads])) / 5
        weight = np.zeros((h, w), np.float32)
        for head in heads:
            if not faces.lies_in(head, window):
                continue
            rx, ry = 0.62 * head.width * scale, 0.62 * head.height * scale
            dx = (np.arange(w) + x + 0.5 - (head.x0 + head.x1) * scale / 2) / rx
            dy = (np.arange(h) + y + 0.5 - (head.y0 + head.y1) * scale / 2) / ry
            v = np.clip((1.15 - np.sqrt(dx * dx + (dy * dy)[:, None])) / (1.15 - 0.8), 0, 1)
            weight += (np.rint(v * 65536) / 65536).astype(np.float32)
        rows, cols = np.flatnonzero(weight.any(axis=1)), np.flatnonzero(weight.any(axis=0))
        if not len(rows):
            continue
        change = picture - result[y:y + h, x:x + w]
        change -= _tones(change, sigma)
        part = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
        share = weight
        if faces.of_crowd(window):
            # Where it meets others, the window counts whose border is far: two drawings of one face, half and half, would
            # be a double exposure. The edge of the picture is no border.
            def far(at, side, end):
                middle, none = np.arange(side) + 0.5, np.full(side, 1024.0)
                return np.minimum(middle if at > 0 else none, side - middle if at + side < end else none)

            near = np.minimum(far(x, w, result.shape[1]), far(y, h, result.shape[0])[:, None])
            share = weight * (near.astype(np.float32) / 64) ** 8
        pieces.append((y + int(rows[0]), x + int(cols[0]), weight[part], share[part], change[part]))
    laid = []
    for i, (y, x, weight, share, change) in enumerate(pieces):
        total, shares = weight.copy(), share.copy()
        for j, (v, u, other, others, _) in enumerate(pieces):
            top, left = max(y, v), max(x, u)
            bottom, right = min(y + weight.shape[0], v + other.shape[0]), min(x + weight.shape[1], u + other.shape[1])
            if i != j and top < bottom and left < right:
                here = slice(top - y, bottom - y), slice(left - x, right - x)
                there = slice(top - v, bottom - v), slice(left - u, right - u)
                total[here] += other[there]
                shares[here] += others[there]
        # Of the place that all have together, its share
        laid.append((y, x, change * (np.minimum(1, total) * share / np.where(shares > 0, shares, 1))[..., None]))
    for y, x, change in laid:
        result[y:y + change.shape[0], x:x + change.shape[1]] += change
    return count
