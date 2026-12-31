"""faces.py against the app's own C++ (compiled with g++; skipped without it), and by itself."""

import importlib.machinery
import importlib.util
import math
import platform
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import cpp  # noqa: E402
import facefit  # noqa: E402
import faces  # noqa: E402

# As a part of the package, which ComfyUI's folder name and __init__.py are left out of
_spec = importlib.machinery.ModuleSpec("sr_upscale_faces_test", None, is_package=True)
_spec.submodule_search_locations = [str(HERE.parent)]
sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
soft = importlib.import_module(f"{_spec.name}.soft")

REPO = HERE.parents[2]
NET = REPO / "assets" / "faces" / "faces-1.safetensors"
PHOTO = REPO / "img" / "restore-1.jpg"  # with a face


def photo():
    with Image.open(PHOTO) as image:
        return np.array(image.convert("RGB"))


def crowd(count, width, height, seed):
    """Faces of a random crowd; some small, some large, some in part outside."""
    r = random.Random(seed)
    out = []
    for _ in range(count):
        w = r.choice([4, 6, 9, 14, 30]) * r.uniform(0.8, 1.2)
        x, y, h = r.uniform(-w / 2, width - w / 2), r.uniform(-w / 2, height - w / 2), w * r.uniform(1.1, 1.4)
        out.append(faces.Box(*(float(np.float32(v)) for v in (x, y, x + w, y + h, r.uniform(0.5, 1)))))
    return out


def group_photo(width, height, seed, size=9):
    """Rows of faces side by side, most of them found with little certainty, some twice, and a few people far larger."""
    r = random.Random(seed)
    out = []
    for y in np.arange(size, height - size, size * 2.6):
        for x in np.arange(size, width - size, size * 2.1):
            w, dx, dy = size * r.uniform(0.8, 1.25), r.uniform(-3, 3), r.uniform(-3, 3)
            for _ in range(r.choice([0, 1, 1, 1, 1, 2])):
                a, b = x + dx + r.uniform(-1, 1), y + dy + r.uniform(-1, 1)
                out.append((a, b, a + w, b + w * 1.25, r.choice([r.uniform(0.05, 0.5), r.uniform(0.05, 0.5), r.uniform(0.5, 1)])))
    for _ in range(3):
        x, y, w = r.uniform(0, width - 40), r.uniform(0, height - 50), r.uniform(24, 40)
        out.append((x, y, x + w, y + w * 1.25, 0.95))
    return [faces.Box(*(float(np.float32(v)) for v in box)) for box in out]


def text(boxes):
    return "\n".join(" ".join(f"{v:.9g}" for v in b) for b in boxes) + "\n"


def with_eyes(red, side=240):
    """A drawn face (skin, two eyes with an iris and a pupil) that fills most of the picture."""
    y, x = np.mgrid[0:side, 0:side] + 0.5
    rgb = np.empty((side, side, 3))
    rgb[:] = 200, 150, 125
    for cx in (0.3, 0.7):
        away = np.hypot(x - cx * side, y - 0.4 * side)
        for radius, color in ((0.09, (235, 230, 228)), (0.055, (70, 80, 90)), (0.032, (190, 40, 45) if red else (20, 20, 22))):
            rgb[away < radius * side] = color
    rgb += np.random.default_rng(3).normal(0, 3, rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8), [faces.Box(0, 0, side, side)]


@unittest.skipUnless(cpp.HAS_GXX and platform.machine().lower() in ("x86_64", "amd64"), "needs g++ on x64")
class AgainstCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dir = Path(cls.tmp.name)
        (cls.dir / "json.inc").write_text(cpp.cut("Restore.cpp", "    namespace\n", "    bool ReadRecordSettings("), encoding="utf-8")
        finder = cpp.text("FaceFinder.cpp")
        opened = "std::ifstream f(path, std::ios::binary);"
        assert finder.count(opened) == 1
        finder = finder.replace(opened, "std::ifstream f(std::string(path.begin(), path.end()), std::ios::binary);")
        (cls.dir / "FaceFinder.cpp").write_text(finder, encoding="utf-8")
        cls.exe = cls.dir / "ref"
        cpp.build(cls.exe, cls.dir, [HERE / "faces_reference.cpp", cls.dir / "FaceFinder.cpp", *cpp.app(
            "FaceLanes FaceLanes8 FaceRules FaceFinish SmallFaces SoftParts Redraw LayBack RedEyes Buckets TouchUp ImageOps Sizes")])

    def run_ref(self, *args, given=""):
        return subprocess.run([str(self.exe), *map(str, args)], check=True, input=given, capture_output=True,
                              text=True).stdout.splitlines()

    def file(self, name, array):
        path = self.dir / name
        array.tofile(path)
        return path

    def rows(self, lines, word):
        return np.array([[float(v) for v in line.split()[1:]] for line in lines if line.startswith(word)])

    def test_find(self):
        whole = photo()
        found = 0
        with mock.patch.object(faces, "_PART", 1024):  # so that the larger ones go in parts
            for rgb, enlarged, sure in ((whole, 0.5, 0.3), (whole, 1.0, 0.5), (whole[:301, :333], 3.0, 0.2),
                                        (whole[:200, :90], 1.0, 0.05), (whole[::3, ::3], 3.0, 0.5)):
                h, w = rgb.shape[:2]
                lines = self.run_ref("find", w, h, self.file("photo", rgb), NET, enlarged, sure)
                want = self.rows(lines, "face")
                got = np.array(faces.load(str(NET)).find(rgb, enlarged, sure))
                with self.subTest(size=(w, h), enlarged=enlarged):
                    self.assertEqual(got.shape, want.shape)
                    if len(want):
                        np.testing.assert_allclose(got, want, atol=2e-2)
                found += len(want)
        self.assertGreater(found, 0)

    def test_red_eyes(self):
        for red in (True, False):
            rgb, boxes = with_eyes(red)
            h, w = rgb.shape[:2]
            lines = self.run_ref("red", w, h, self.file("photo", rgb), self.dir / "out", "-",
                                 given=text(b[:4] for b in boxes))
            want = self.rows(lines, "eye")
            got = faces.red_eyes_in(rgb, boxes)
            self.assertEqual(len(got), 2 if red else 0)
            self.assertEqual(len(want), len(got))
            fixed = faces.fix_red_eyes(rgb, got)
            other = np.fromfile(self.dir / "out", np.uint8).reshape(h, w, 3)
            self.assertLessEqual(int(np.abs(fixed.astype(int) - other).max()), 1)
            if red:
                np.testing.assert_allclose(np.array(got), want, atol=1e-3)
                self.assertGreater(int(np.abs(fixed.astype(int) - rgb).max()), 80)
        rgb = photo()  # a photo as it is, through the network
        h, w = rgb.shape[:2]
        lines = self.run_ref("red", w, h, self.file("photo", rgb), self.dir / "out", NET)
        got = faces.find_red_eyes(faces.load(str(NET)), rgb)
        self.assertEqual(len(got), len(self.rows(lines, "eye")))

    def test_which_faces_and_windows(self):
        windows = 0
        for seed, (count, w, h) in enumerate([(1, 60, 90), (3, 300, 200), (12, 400, 300), (60, 700, 500), (150, 900, 260),
                                              (450, 1500, 1100), (9, 128, 128)]):
            for scale in (2, 4):
                boxes = crowd(count, w, h, seed)
                blurred = crowd(count // 3 + 2, w, h, 500 + seed) if scale == 4 else []
                given = f"{len(boxes)}\n{text(boxes)}{len(blurred)}\n{text(blurred)}"
                plan = faces.SmallFaces(boxes, w, h, scale, blurred)
                self.compare(plan, self.run_ref("small", w, h, scale, given=given))
                if not plan.windows:
                    continue
                more = [crowd(4, 128, 128, 1000 + 10 * seed + i) for i in range(len(plan.windows))]
                given += "".join(f"{len(m)}\n{text(m)}" for m in more)
                plan.add(more)
                plan.settle([i % 3 != 1 for i in range(len(plan.windows))])
                self.compare(plan, self.run_ref("small", w, h, scale, given=given))
                windows += len(plan.windows)
        self.assertGreater(windows, 50)

    def test_crowds(self):
        found = 0
        for seed, (w, h, size) in enumerate([(300, 220, 9), (500, 330, 7), (640, 200, 12), (130, 100, 8), (400, 300, 20)]):
            for scale in (2, 4):
                boxes = group_photo(w, h, seed, size)
                given = f"{len(boxes)}\n{text(boxes)}0\n"
                plan = faces.SmallFaces(boxes, w, h, scale)
                with self.subTest(size=(w, h), scale=scale):
                    self.compare(plan, self.run_ref("small", w, h, scale, given=given))
                    more = [crowd(6, 128, 128, 2000 + 10 * seed + i) for i in range(len(plan.windows))]
                    given += "".join(f"{len(m)}\n{text(m)}" for m in more)
                    plan.add(more)
                    plan.settle([i % 3 != 1 for i in range(len(plan.windows))])
                    self.compare(plan, self.run_ref("small", w, h, scale, given=given))
                self.assertLess(len(plan.known), len(boxes) + sum(map(len, more)))
                found += plan.crowd
        self.assertGreater(found, 200)

    def compare(self, plan, lines):
        self.assertEqual(plan.crowd, self.rows(lines, "crowd")[0, 0])
        np.testing.assert_array_equal(np.array(plan.soft).reshape(-1, 4), self.rows(lines, "soft").reshape(-1, 4))
        heads = self.rows(lines, "head")
        np.testing.assert_array_equal(np.array(plan.heads).reshape(-1, 4), heads.reshape(-1, 4))
        want = [[int(v) for v in line.split()[1:]] for line in lines if line.startswith("window")]
        self.assertEqual([[w.x, w.y, w.w, w.h, *w.heads] for w in plan.windows], want)

    def upscales(self, boxes, w, h, seed):
        """A photo with grain and stripes, at 2x and 4x; and for each window a drawing of it that is sharper and has rows."""
        rng = np.random.default_rng(seed)

        def smooth(side_h, side_w, cells):
            small = Image.fromarray(rng.integers(40, 215, (side_h // cells + 2, side_w // cells + 2, 3)).astype(np.uint8))
            return np.array(small.resize((side_w, side_h), Image.Resampling.BICUBIC)).astype(np.float32) / 255

        eight = smooth(h * 8, w * 8, 40) * 0.7 + smooth(h * 8, w * 8, 11) * 0.3
        noise = rng.normal(0, 0.04, (h * 4, w * 4, 1)).astype(np.float32)
        noise[:, w * 2:] /= 20  # on the right the drawing is the sharper one
        four = np.clip(facefit.reduced(eight, 2) + noise, 0, 1)
        y, x = np.mgrid[0:h * 8, 0:w * 8]
        rows = (0.05 * np.sin(2 * np.pi * (0.05 * x + 0.07 * y)) * (x < w * 4))[..., None].astype(np.float32)
        sharp = eight + 1.5 * (eight - facefit._filtered(eight, 3.0)) + rows
        return {4: four, 2: facefit.reduced(four, 2)}, sharp

    def test_a_drawing_made_to_fit(self):
        rng = np.random.default_rng(5)
        for scale, in_crowd, soft in ((2, False, False), (4, False, True), (2, True, True), (4, True, False)):
            with self.subTest(scale=scale, in_crowd=in_crowd):
                w, h = (260, 170) if in_crowd else (400, 170)
                boxes = group_photo(w, h, 3, 12) if in_crowd else crowd(12, w, h, 21)
                plan = faces.SmallFaces(boxes, w, h, scale)
                self.assertGreater(len(plan.windows), 1)
                self.assertEqual(plan.crowd > 0, in_crowd)
                results, sharp = self.upscales(boxes, w, h, 7)
                result, four = results[scale], np.floor(results[4] * 255).astype(np.uint8)
                path = self.file("result", result)
                folder = self.dir / f"drawn{scale}{in_crowd}"
                folder.mkdir()
                four.tofile(folder / "source.u8")
                large = [sharp[at.y * 8:(at.y + at.h) * 8, at.x * 8:(at.x + at.w) * 8].copy() for at in plan.windows]
                large[0][:] = large[0][::16, ::16].repeat(16, 0).repeat(16, 1)  # out of focus
                large[-1] += rng.normal(0, 0.02, large[-1].shape).astype(np.float32)
                for i, picture in enumerate(large):
                    picture.tofile(folder / f"{i}.f32")
                extra, covered = ["-"], lambda head: False
                if soft:  # a part of the photo is soft
                    left, top = (int((a + b) // 4) - n // 2 for a, b, n in zip(plan.heads[0][:2], plan.heads[0][2:], (50, 60)))
                    mask = np.zeros((60, 50), np.float32)
                    mask[5:55, 5:45] = 0.9
                    extra = [self.file("mask", mask), left, top, 50, 60]

                    def covered(head):
                        x, y = int((head.x0 + head.x1) // 4) - left, int((head.y0 + head.y1) // 4) - top
                        return 0 <= x < 50 and 0 <= y < 60 and mask[y, x] > 0.5
                lines = self.run_ref("fit", w, h, scale, path, folder, *extra, given=text(boxes))
                shares, wanted, fits, places = self.rows(lines, "shares"), [], [], plan.places(covered)
                evened, softer = [], []
                without, blur_for = facefit._without, facefit._blur_for
                patches = (mock.patch.object(facefit, "_without", lambda *a: evened.append(1) or without(*a)),
                           mock.patch.object(facefit, "_blur_for", lambda *a: softer.append(blur_for(*a)) or softer[-1]))
                for patch in patches:
                    patch.start()
                    self.addCleanup(patch.stop)
                for at, picture, place in zip(plan.windows, large, places):
                    part = facefit.source_part(at, w, h)
                    drawing = facefit.keep_drawing(picture, four[part[1]:part[3], part[0]:part[2]], part, at, scale)
                    normal = self.part(result, at, scale)
                    wanted.append((facefit.fine_share(facefit.reduced(normal, scale // 2)), facefit.fine_share(
                        drawing.picture if scale == 2 else facefit.reduced(drawing.picture, 2)), drawing.haze, facefit.out_of_focus(normal, scale)))
                    fits.append(facefit.fit(at, place.heads, place.crowd, place.height, drawing, result, scale) if place.heads else None)
                for patch in patches:
                    patch.stop()
                self.assertTrue(evened and any(softer))  # every step had something to do
                np.testing.assert_allclose(wanted, shares, rtol=1e-4)
                self.assertEqual([[p.count, f is not None] for p, f in zip(places, fits)], self.rows(lines, "place").tolist())
                if soft:
                    gone = len(plan.heads) - sum(p.count for p in places)
                    self.assertEqual(gone, self.rows(lines, "covered")[0, 0])
                    self.assertGreater(gone, 0)
                self.assertGreater(self.rows(lines, "grain").max(), 0.01)
                before = result.copy()
                facefit.lay_on(result, [f for f in fits if f])
                want = np.fromfile(path, np.float32).reshape(result.shape)
                changed = np.abs(want - before).max(axis=2) > 0
                off = np.abs(result - want).max(axis=2)
                self.assertLess(off.max(), 0.002)
                self.assertLess((off > 5e-5).sum(), 5)  # as deep in two heads, but for the last digit
                self.assertTrue(0.001 < changed.mean() < 0.9)

    @staticmethod
    def part(result, at, scale):
        return result[at.y * scale:(at.y + at.h) * scale, at.x * scale:(at.x + at.w) * scale]

    def test_soft_parts(self):
        """Which tiles are asked for, which heads are flagged, and the map, with what the engine could have measured."""
        for w, h, seed, growing in ((901, 703, 1, False), (640, 480, 2, False), (1201, 640, 3, True), (300, 260, 4, False)):
            with self.subTest(w=w, h=h):
                rng = np.random.default_rng(seed)
                grid_w, grid_h = (w + 1) // 2, (h + 1) // 2

                def field(low, high, cells=30):
                    small = rng.uniform(low, high, (grid_h // cells + 3, grid_w // cells + 3)).astype(np.float32)
                    return np.array(Image.fromarray(small).resize((grid_w, grid_h), Image.Resampling.BICUBIC))

                def starts(side):  # tiles of about 280 pixels that share some
                    if side <= 280:
                        return [(0, side)]
                    count = math.ceil((side - 30) / 250)
                    return [(round(i * (side - 280) / (count - 1)), 280) for i in range(count)]
                tiles = [(x, y, tw, th) for y, th in starts(h) for x, tw in starts(w)]
                blur, mask = field(0.4, 2.2), np.clip(field(-0.2, 1.4), 0, 1)
                if growing:  # one soft area from side to side
                    mask[100:180], blur[80:200] = 0.95, 1.5
                heads = [faces.Box(x, y, x + 40, y + 50, 1.0) for x, y in rng.integers(0, (w - 40, h - 50), (9, 2)) / 1]
                if growing:
                    heads = [faces.Box(30, 250, 70, 300, 1.0)]
                folder = self.dir / f"soft{seed}"
                folder.mkdir()
                finder = soft.Finder(w, h, heads, [(x, y, x + tw, y + th) for x, y, tw, th in tiles])
                blurs, seens, given = [], [], [str(len(heads)), text(b[:4] for b in heads).strip(), str(len(tiles))]
                for i, (tile, c) in enumerate(zip(tiles, finder.whole)):
                    here = np.s_[c[1]:c[3], c[0]:c[2]]
                    blurs.append(blur[here])
                    m = np.clip(mask[here] + rng.uniform(-0.1, 0.1, mask[here].shape), 0, 1).astype(np.float32)
                    means = rng.uniform(0, 1, (*m.shape, 3)).astype(np.float32)
                    seens.append(soft.Seen(m, blur[here] * 0.9, blur[here] * rng.uniform(0.3, 0.8 if len(tiles) > 6 and not growing else 0.55), 4 * m, means, float(rng.uniform(0, 2.4))))
                    blurs[-1].tofile(folder / f"{i}blur.f32")
                    np.concatenate([np.float32(a).ravel() for a in seens[-1][:5]]).tofile(folder / f"{i}seen.f32")
                    given.append(" ".join(map(str, tile)) + f" {seens[-1].grain!r}")
                small = rng.uniform(0, 1, (h // 2, w // 2, 3)).astype(np.float32)
                small.tofile(folder / "means.f32")
                lines = self.run_ref("soft", w, h, folder, given="\n".join(given))
                asked = []
                while True:
                    photo, wanted = finder.next()
                    asked.append(f"wants {len(photo)} {len(wanted)}" + "".join(f" {t}" for t in photo + wanted))
                    if not photo and not wanted:
                        break
                    for t in photo:
                        finder.know_photo(t, blurs[t])
                    for t in wanted:
                        finder.know_seen(t, soft.Seen(*map(np.float32, seens[t][:5]), seens[t].grain))
                self.assertEqual(asked, [line for line in lines if line.startswith("wants")])
                self.assertEqual([list(f[:4]) for f in finder.flagged], self.rows(lines, "flagged").tolist())
                self.assertEqual(finder.laid, self.rows(lines, "laid").ravel().tolist())
                self.assertTrue(finder.laid)
                print(asked, len(finder.flagged), len(tiles), finder.laid)
                if growing:  # further than the tiles around the heads
                    self.assertGreater(len(asked), 4)
                c = finder.means_cells()
                made, at = finder.map(small[c[1]:c[3], c[0]:c[2]]), self.rows(lines, "map")[0]
                self.assertEqual(list(made.cells), at.tolist())
                for name, a in (("map", made.mask), ("grain", made.grain), ("tone", made.tone)):
                    np.testing.assert_allclose(a, np.fromfile(folder / f"{name}.f32", np.float32).reshape(a.shape), atol=2e-5)
                self.assertTrue(0.01 < (made.mask > 0.5).mean() < 1)

    def test_the_source_of_a_window(self):
        four = np.random.default_rng(6).integers(0, 256, (600, 560, 3)).astype(np.uint8)
        path = self.file("four", four)
        tiles = [(x, y, 100, 90) for y in range(0, 600, 80) for x in range(0, 560, 90)]
        for x, y, w, h in ((0, 0, 128, 128), (12, 22, 128, 128), (3, 9, 60, 41)):
            window = faces.Window(x, y, w, h)
            self.run_ref("cut", 140, 150, path, self.dir / "out", x, y, w, h)
            want = np.fromfile(self.dir / "out", np.uint8).reshape(h * 8, w * 8, 3)
            part = facefit.source_part(window, 140, 150)
            np.testing.assert_array_equal(facefit.enlarged_source(four[part[1]:part[3], part[0]:part[2]], part, window), want)
            lines = self.run_ref("tiles", 140, 150, x, y, w, h, given="\n".join(" ".join(map(str, t)) for t in tiles))
            self.assertEqual([i for i, t in enumerate(tiles) if facefit.needs_tile(part, t)], self.rows(lines, "tile").ravel().tolist())


class ByItself(unittest.TestCase):
    def test_damaged_files(self):
        data = bytearray(NET.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "net.safetensors"
            for broken in (b"", b"hello, world", bytes(data[:len(data) // 2]), bytes(data).replace(b"face-finder", b"skin-finder")):
                path.write_bytes(broken)
                with self.assertRaisesRegex(RuntimeError, "cannot be read"):
                    faces.FaceNet(str(path))

    def test_a_stop_comes_out(self):
        class Stop(Exception):
            pass

        def check():
            raise Stop()

        with self.assertRaises(Stop):
            faces.load(str(NET)).find(photo(), 1.0, check=check)

    def test_crowd_witnesses(self):
        """Sure faces far larger than a head that is drawn again do not make a crowd of the finds around them."""
        def around(height):  # a find, three sure ones and three weak ones around it, all with heads of this height
            w, h = height / 1.68 * 0.8, height / 1.68
            at = [(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (25, 25), (-25, -25)]
            scores = [0.3, 0.9, 0.9, 0.9, 0.3, 0.3, 0.3]
            return [faces.Box(100 + x, 100 + y, 100 + x + w, 100 + y + h, s) for (x, y), s in zip(at, scores)]

        # A head that is drawn again is less than 40 pixels of the photo at 2x and 35 at 4x: witnesses reach 1.2 times that.
        self.assertTrue(faces.in_crowd(around(40), 2)[0])
        self.assertTrue(faces.in_crowd(around(40), 4)[0])
        self.assertTrue(faces.in_crowd(around(45), 2)[0])
        self.assertFalse(faces.in_crowd(around(45), 4)[0])
        self.assertFalse(faces.in_crowd(around(55), 2)[0])

    def test_nothing_red(self):
        rgb = np.full((300, 200, 3), 128, np.uint8)
        self.assertIs(faces.remove_red_eyes(faces.load(str(NET)), rgb), rgb)


if __name__ == "__main__":
    unittest.main()
