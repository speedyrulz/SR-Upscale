"""faces.py against the app's own C++ (compiled with g++; skipped without it), and by itself."""

import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import faces  # noqa: E402

REPO = HERE.parents[2]
APP = REPO / "src" / "app"
NET = REPO / "assets" / "faces" / "faces-1.safetensors"
PHOTO = REPO / "img" / "restore-1.jpg"  # with a face
SOURCES = "FaceLanes FaceLanes8 FaceRules SmallFaces SoftParts Redraw LayBack RedEyes Buckets TouchUp ImageOps Sizes".split()
SHIMS = {  # of the Windows headers, what FaceFinder.cpp uses
    "windows.h": "#pragma once\n#define PF_AVX2_INSTRUCTIONS_AVAILABLE 40\n"
                 'inline int IsProcessorFeaturePresent(int) { return __builtin_cpu_supports("avx2"); }\n',
    "intrin.h": '#pragma once\ninline void __cpuid(int id[4], int leaf) { __asm__("cpuid" : "=a"(id[0]), "=b"(id[1]), '
                '"=c"(id[2]), "=d"(id[3]) : "a"(leaf), "c"(0)); }\n'}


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


@unittest.skipUnless(shutil.which("g++") and os.uname().machine == "x86_64" if hasattr(os, "uname") else False,
                     "needs g++ on x64 Linux")
class AgainstCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dir = Path(cls.tmp.name)
        for name, content in SHIMS.items():
            (cls.dir / name).write_text(content)
        restore = (APP / "Restore.cpp").read_text(encoding="utf-8-sig")
        json = restore[restore.index("    namespace\n"):restore.index("    bool ReadRecordSettings(")]
        (cls.dir / "json.inc").write_text(json, encoding="utf-8")
        finder = (APP / "FaceFinder.cpp").read_text(encoding="utf-8-sig")
        opened = "std::ifstream f(path, std::ios::binary);"
        assert finder.count(opened) == 1
        finder = finder.replace(opened, "std::ifstream f(std::string(path.begin(), path.end()), std::ios::binary);")
        (cls.dir / "FaceFinder.cpp").write_text(finder, encoding="utf-8")
        cls.exe = cls.dir / "ref"

        def build(source):
            extra = ["-mavx2", "-mfma"] if source.stem == "FaceLanes8" else []
            subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-DSRUP_STATIC", "-pthread", "-w", *extra,
                            f"-I{cls.dir}", f"-I{REPO / 'include'}", f"-I{APP}", "-c", str(source), "-o",
                            str(cls.dir / f"{source.stem}.o")], check=True)

        sources = [HERE / "faces_reference.cpp", cls.dir / "FaceFinder.cpp", *(APP / f"{name}.cpp" for name in SOURCES)]
        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            list(pool.map(build, sources))
        subprocess.run(["g++", "-pthread", *(str(cls.dir / f"{s.stem}.o") for s in sources), "-o", str(cls.exe)], check=True)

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
        with unittest.mock.patch.object(faces, "_PART", 1024):  # so that the larger ones go in parts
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
                given = f"{len(boxes)}\n{text(boxes)}"
                plan = faces.SmallFaces(boxes, w, h, scale)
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
                given = f"{len(boxes)}\n{text(boxes)}"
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
        heads = self.rows(lines, "head")
        np.testing.assert_array_equal(np.array(plan.heads).reshape(-1, 4), heads.reshape(-1, 4))
        want = [[int(v) for v in line.split()[1:]] for line in lines if line.startswith("window")]
        self.assertEqual([[w.x, w.y, w.w, w.h, *w.heads] for w in plan.windows], want)

    def test_lay_back(self):
        rng = np.random.default_rng(5)
        for scale, in_crowd in ((2, False), (4, False), (2, True)):
            w, h = 260, 170
            boxes = group_photo(w, h, 3) if in_crowd else crowd(9, w, h, 21)
            plan = faces.SmallFaces(boxes, w, h, scale)
            self.assertGreater(len(plan.windows), 1)
            self.assertEqual(plan.crowd > 0, in_crowd)
            result = rng.random((h * scale, w * scale, 3), np.float32) * 1.1 - 0.05
            path = self.file("result", result)
            folder = self.dir / f"drawn{scale}{in_crowd}"
            folder.mkdir()
            large = [rng.random((at.h * 8, at.w * 8, 3), np.float32) for at in plan.windows]
            large[0][:] = large[0][::16, ::16].repeat(16, 0).repeat(16, 1)  # soft
            for i, picture in enumerate(large):
                picture.tofile(folder / f"{i}.f32")
            lines = self.run_ref("lay", w, h, scale, path, folder, given=text(boxes))
            shares = [(faces.fine_share(faces.reduced(self.part(result, at, scale), scale // 2)),
                       faces.fine_share(faces.reduced(picture, 4))) for at, picture in zip(plan.windows, large)]
            np.testing.assert_allclose(shares, self.rows(lines, "shares"), rtol=1e-4)
            before = result.copy()
            count = faces.lay_back(result, plan, [faces.reduced(picture, 8 // scale) for picture in large])
            self.assertEqual(count, len(plan.heads))
            # In a crowd a weight that is rounded the other way (1/65536) counts up to some 30 times as much at a border
            wanted = np.fromfile(path, np.float32).reshape(result.shape)
            np.testing.assert_allclose(result, wanted, atol=2e-4 if in_crowd else 2e-5)
            self.assertLess((np.abs(result - wanted) > 2e-5).mean(), 1e-4)
            changed = np.abs(result - before).max(axis=2) > 0
            self.assertTrue(0.001 < changed.mean() < (1 if in_crowd else 0.5))

    @staticmethod
    def part(result, at, scale):
        return result[at.y * scale:(at.y + at.h) * scale, at.x * scale:(at.x + at.w) * scale]

    def test_cut_out(self):
        rgb = np.random.default_rng(6).integers(0, 256, (150, 140, 3)).astype(np.uint8)
        for x, y, w, h in ((0, 0, 128, 128), (12, 22, 128, 128), (3, 9, 60, 41)):
            self.run_ref("cut", 140, 150, self.file("photo", rgb), self.dir / "out", x, y, w, h)
            want = np.fromfile(self.dir / "out", np.uint8).reshape(h * 2, w * 2, 3)
            np.testing.assert_array_equal(faces.cut_out(rgb, faces.Window(x, y, w, h)), want)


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
