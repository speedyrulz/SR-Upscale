"""ops.py against the app's own C++ (compiled with g++; skipped without it)."""

import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ops  # noqa: E402

REPO = HERE.parents[2]
SRC = REPO / "src"
METHODS = ["bilateral", "unsharp", "deconvolution", "highpass", "wavelet"]  # SharpenMethod's order
FIXES = ["none", "wavelet", "adain"]
MODES = ["none", "width", "height", "width_height", "longest", "shortest"]
FITS = ["proportional", "stretch", "crop"]
CONDITIONS = ["always", "only_if_larger", "only_if_smaller"]
SIZES = [(1, 1), (2, 3), (1, 17), (23, 1), (5, 4), (31, 29), (64, 48), (257, 130), (700, 531)]  # w, h
TOLERANCE = 2e-5
worst = {}


def note(name, value):
    worst[name] = max(worst.get(name, 0), value)


def pictures(w, h, rng):
    """Random noise, and a structured picture: gradients, hard edges and faint texture."""
    yield rng.random((h, w, 3), dtype=np.float32)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([x / max(1, w - 1), y / max(1, h - 1), ((x // 5 + y // 7) % 2) * 0.8 + 0.1], axis=2)
    yield np.clip(base + rng.normal(0, 0.02, base.shape), 0, 1).astype(np.float32)


@unittest.skipUnless(shutil.which("g++"), "g++ not found")
class AgainstCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        for name, source, first, after in (
                ("clip", "Compose.cpp", "        srup_rect Clip(", "        EngineError BlendInto("),
                ("original_into", "Compose.cpp", "        EngineError OriginalInto(", "        // `region` of the result with"),
                ("reducer", "Compose.cpp", "        class Reducer", "    }\n\n    EngineError ComposeResult("),
                ("measure_stats", "Compose.cpp", "    ColorStats MeasureColorStats(", "    SerialWorker::SerialWorker()"),
                ("mirror", "TwoPasses.cpp", "        int32_t Mirror(", "        // A row of the first result for the viewer"),
                ("blur", "TwoPasses.cpp", "    int32_t BlurReach(", "    std::vector<uint8_t> BlurRgb8(")):
            text = (SRC / "app" / source).read_text(encoding="utf-8-sig")
            start = text.index(first)
            (cls.dir / f"{name}.inc").write_text(text[start:text.index(after, start)], encoding="utf-8")
        cls.exe = cls.dir / "ref"
        sources = [HERE / "ops_reference.cpp", SRC / "app" / "ImageOps.cpp", SRC / "app" / "Sizes.cpp",
                   SRC / "app" / "Grey.cpp", SRC / "video" / "Modes.cpp",
                   SRC / "app" / "TouchUp.cpp"]  # ImageOps.cpp lays the touch-up's colors with it
        subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-DSRUP_STATIC", "-pthread",
                        f"-I{cls.dir}", f"-I{REPO / 'include'}", f"-I{SRC / 'app'}", f"-I{SRC / 'video'}",
                        *map(str, sources), "-o", str(cls.exe)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        print("\nlargest differences from the C++:")
        for k, v in sorted(worst.items()):
            print(f"  {k:32s} {v:.3g}")

    def file(self, name, array=None):
        path = self.dir / name
        if array is not None:
            np.ascontiguousarray(array).tofile(path)
        return str(path)

    def run_ref(self, *args, stdin=None):
        return subprocess.run([str(self.exe), *map(str, args)], input=stdin, check=True,
                              capture_output=True, text=True).stdout

    def post(self, image, fix="none", fidelity=0.0, sharpen=0.0, method="bilateral", bicubic=None, source=None,
             levels=5, lightness=False, measured=None):
        h, w = image.shape[:2]
        sh, sw = source.shape[:2] if source is not None else (0, 0)
        self.run_ref("post", w, h, FIXES.index(fix), repr(fidelity), repr(sharpen), METHODS.index(method),
                     self.file("image", image), self.file("bicubic", bicubic) if bicubic is not None else "-",
                     self.file("source", source) if source is not None else "-", sw, sh, self.file("out"), levels,
                     int(lightness), self.file("measured", measured) if measured is not None else "-")
        return np.fromfile(self.file("out"), np.float32).reshape(h, w, 3)

    def close(self, name, got, want):
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.shape, want.shape)
        self.assertTrue(got.flags.c_contiguous)
        difference = float(np.abs(got - want).max())
        note(name, difference)
        self.assertLessEqual(difference, TOLERANCE, f"{name} {want.shape}")

    def test_sharpen(self):
        rng = np.random.default_rng(1)
        for w, h in SIZES:
            for image in pictures(w, h, rng):
                keep = image.copy()
                for method in METHODS:
                    for amount in (0.3, 1.0, 2.0):
                        self.close(f"sharpen {method}", ops.sharpen(image, method, amount),
                                   self.post(image, sharpen=amount, method=method))
                np.testing.assert_array_equal(image, keep)

    def test_color_and_fidelity(self):
        rng = np.random.default_rng(2)
        for w, h in SIZES + [(90, 1100)]:  # the last crosses MeasureColorStats' 512-row bands
            for image in pictures(w, h, rng):
                bicubic = rng.random(image.shape, dtype=np.float32)
                source = rng.integers(0, 200, (max(1, h // 2), max(1, w // 2), 3), dtype=np.uint8)
                keep = image.copy(), bicubic.copy(), source.copy()
                self.close("color fix wavelet", ops.color_fix_wavelet(image, bicubic),
                           self.post(image, "wavelet", bicubic=bicubic))
                self.close("color fix wavelet, lightness", ops.color_fix_wavelet(image, bicubic, True),
                           self.post(image, "wavelet", bicubic=bicubic, lightness=True))
                for lightness in (False, True):  # of 16x
                    self.close("color fix wavelet, wide", ops.color_fix_wavelet_wide(image, bicubic, lightness),
                               self.post(image, "wavelet", bicubic=bicubic, levels=7, lightness=lightness))
                self.close("color fix adain", ops.color_fix_adain(image, source),
                           self.post(image, "adain", source=source))
                measured = np.clip(image * 0.8 + 0.1, 0, 1)
                self.close("color fix adain, measured", ops.color_fix_adain(image, source, measured),
                           self.post(image, "adain", source=source, measured=measured))
                for f in (0.0, 0.35, 1.0):
                    self.close("fidelity", ops.fidelity(image, bicubic, f), self.post(image, fidelity=f, bicubic=bicubic))
                chain = ops.sharpen(ops.fidelity(ops.color_fix_wavelet(image, bicubic), bicubic, 0.4), "bilateral", 0.8)
                self.close("wavelet+fidelity+bilateral", chain,
                           self.post(image, "wavelet", 0.4, 0.8, bicubic=bicubic))
                for before, after in zip(keep, (image, bicubic, source)):
                    np.testing.assert_array_equal(after, before)

    def test_adain_flat(self):
        image = np.full((20, 30, 3), 0.25, np.float32)
        source = np.random.default_rng(3).integers(0, 255, (10, 15, 3), dtype=np.uint8)
        self.close("color fix adain", ops.color_fix_adain(image, source), self.post(image, "adain", source=source))

    def test_bw_residue(self):
        rng = np.random.default_rng(4)
        for w, h in SIZES + [(1000, 800), (1537, 1153), (800, 3000)]:
            noise = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            grey = np.repeat(noise[:, :, :1], 3, axis=2)
            toned = np.clip(grey.astype(int) + [2, 0, -2], 0, 255).astype(np.uint8)
            sepia = np.clip(grey * np.array([1.0, 0.86, 0.66]) + rng.normal(0, 2, grey.shape), 0, 255).astype(np.uint8)
            for rgb in (noise, grey, toned, sepia):
                self.assertEqual(ops.bw_residue(rgb), ops.bw_measure(rgb)[0])
                got = ops.bw_measure(rgb)
                *measures, bw, colourless, neutral = self.run_ref("bw", w, h, self.file("image", rgb)).split()
                for value, want in zip((got.residue, got.band), measures):
                    note("bw_measure", abs(value - float(want)))
                    self.assertAlmostEqual(value, float(want), delta=1e-12)
                self.assertEqual((got.black_and_white, got.colourless, got.neutral),
                                 (bw == "1", colourless == "1", neutral == "1"))

    def check_resize(self, rgb, mode, width, height, fit, condition):
        h, w = rgb.shape[:2]
        keep = rgb.copy()
        got = ops.pre_resize(rgb, mode, width, height, fit, condition)
        tw, th, *back = map(int, self.run_ref("resize", w, h, MODES.index(mode), width, height, FITS.index(fit),
                                              CONDITIONS.index(condition), self.file("image", rgb),
                                              self.file("out")).split())
        label = f"{w}x{h} {mode} {width}x{height} {fit} {condition}"
        self.assertEqual(ops.original_size(w, h, mode, width, height, fit, condition), tuple(back), label)
        self.assertEqual(got.shape, (th, tw, 3), label)
        self.assertEqual(got.dtype, np.uint8)
        self.assertFalse(np.shares_memory(got, rgb))
        want = np.fromfile(self.file("out"), np.uint8).reshape(th, tw, 3)
        difference = int(np.abs(got.astype(int) - want).max())
        note("pre_resize (8-bit steps)", difference)
        self.assertEqual(difference, 0, label)
        np.testing.assert_array_equal(rgb, keep)

    def test_resize_settings(self):
        rgb = np.random.default_rng(5).integers(0, 256, (37, 61, 3), dtype=np.uint8)
        for mode in MODES:
            for fit in FITS:
                for condition in CONDITIONS:
                    for width, height in ((40, 40), (100, 90), (61, 37), (0, 7)):
                        self.check_resize(rgb, mode, width, height, fit, condition)

    def test_resize_sizes(self):
        rng = np.random.default_rng(6)
        for w, h in SIZES + [(1203, 802)]:
            y, x = np.mgrid[0:h, 0:w]
            structured = np.stack([x % 256, y % 256, ((x // 3 + y // 2) % 2) * 255], axis=2).astype(np.uint8)
            for rgb in (rng.integers(0, 256, (h, w, 3), dtype=np.uint8), structured):
                for width, height in ((1, 1), (3, 5), (17, 2), (w * 2, h * 2), (max(1, w // 3), max(1, h // 2)),
                                      (333, 211)):
                    self.check_resize(rgb, "width_height", width, height, "stretch", "always")
                    self.check_resize(rgb, "width_height", width, height, "crop", "always")

    def test_resize_to(self):
        rgb = np.random.default_rng(11).integers(0, 256, (37, 61, 3), dtype=np.uint8)
        self.assertIs(ops.resize_to(rgb, 61, 37), rgb)
        np.testing.assert_array_equal(ops.resize_to(rgb, 20, 30),
                                      ops.pre_resize(rgb, "width_height", 20, 30, "stretch", "always"))

    def test_between_the_passes_of_16x(self):
        rng = np.random.default_rng(12)
        for w, h in SIZES:
            for image in pictures(w, h, rng):
                image = image * 1.2 - 0.1  # the model goes past black and white
                self.run_ref("blur", w, h, self.file("image", image.astype(np.float32)), self.file("out"))
                got = ops.blur_between(image.astype(np.float32))
                want = np.fromfile(self.file("out"), np.uint8).reshape(h, w, 3)
                self.assertEqual((got.dtype, got.shape), (np.uint8, want.shape))
                difference = np.abs(got.astype(int) - want)
                note("blur (8-bit steps)", int(difference.max()))
                self.assertLessEqual(difference.max(), 1)  # a value on the border of two steps
                self.assertLess(np.count_nonzero(difference), 1 + difference.size // 1000)

    def test_enlarge(self):
        rng = np.random.default_rng(13)
        for w, h in SIZES[:-1]:
            for image in pictures(w, h, rng):
                self.run_ref("enlarge", w, h, self.file("image", image), self.file("out"))
                self.close("enlarge bicubic", ops.enlarge_bicubic(image),
                           np.fromfile(self.file("out"), np.float32).reshape(h * 4, w * 4, 3))

    def test_reduced_copy(self):
        rng = np.random.default_rng(14)
        for w, h in SIZES + [(1300, 90), (90, 1111)]:
            for image in pictures(w, h, rng):
                for longest in (1024, 100, 7):
                    ow, oh = map(int, self.run_ref("reduce", w, h, longest, self.file("image", image),
                                                   self.file("out")).split())
                    want = np.fromfile(self.file("out"), np.float32).reshape(oh, ow, 3)
                    got = ops.reduced_copy(image, longest)
                    self.assertEqual((got.dtype, got.shape), (np.float32, want.shape))
                    # The app rounds it to 8 bits next (SkinTones.cpp); a value on the border of two steps may go either way.
                    difference = np.abs(np.rint(got * 255) - np.floor(np.clip(want, 0, 1) * 255 + 0.5))
                    note("reduced copy (8-bit steps)", difference.max())
                    self.assertLessEqual(difference.max(), 1)
                    self.assertLess(np.count_nonzero(difference), 1 + difference.size // 1000)

    def test_video_plan(self):
        r = random.Random(7)
        sizes = [(640, 360), (960, 540), (480, 270), (320, 180), (1280, 720), (720, 1280), (1, 1), (16, 9000),
                 (9000, 16), (1919, 1079), (1000, 1000), (0, 5), (4000, 100)]
        sizes += [(r.randint(1, 4000), r.randint(1, 4000)) for _ in range(1500)]
        cases = [(w, h, mode) for w, h in sizes for mode in ("hd", "fullhd")]
        lines = self.run_ref("plan", stdin="".join(f"{w} {h} {m}\n" for w, h, m in cases)).splitlines()
        self.assertEqual(len(lines), len(cases))
        for (w, h, mode), line in zip(cases, lines):
            try:
                scale, rw, rh, ratio = ops.video_plan(w, h, mode)
            except ValueError as error:
                self.assertEqual(line, f"ERR {error}", (w, h, mode))
                continue
            want = line.split()
            self.assertEqual([scale, rw, rh], list(map(int, want[:3])), (w, h, mode))
            note("video_plan ratio", abs(ratio - float(want[3])))
            self.assertEqual(ratio, float(want[3]))

    def test_video_timestep(self):
        r = random.Random(8)
        cases = []
        for i in range(3000):
            ratio = r.choice([0.5, 1.0, 1.0000001, 1.5, 2.0, 3.0, 4.0, 6.0, math.sqrt(2), r.uniform(0.2, 5)])
            table = [[r.randint(0, 999) + r.choice([0, 0.25, 0.1]) for _ in range(r.choice([0, 1, 9, 9, 9]))]
                     for _ in range(3)]
            baked = [float(r.choice(range(0, 1000, 50))) for _ in range(r.choice([0, 1, 5, 12]))]
            cases.append((ratio, r.randint(-2, 11), *table, baked))
        text = "".join(f"{c[0]!r} {c[1]} " + " ".join(f"{len(v)} " + " ".join(map(repr, v)) for v in c[2:]) + "\n"
                       for c in cases)
        lines = self.run_ref("step", stdin=text).splitlines()
        self.assertEqual(len(lines), len(cases))
        for case, line in zip(cases, lines):
            got = ops.video_timestep(*case)
            difference = abs(np.float32(got) - np.float32(line))
            note("video_timestep", float(difference))
            self.assertEqual(difference, 0, case)


class Plain(unittest.TestCase):
    def test_bicubic(self):
        rgb = np.random.default_rng(9).integers(0, 256, (8, 12, 3), dtype=np.uint8)
        out = ops.resample_bicubic(rgb, 30, 20)
        self.assertEqual((out.shape, out.dtype), ((20, 30, 3), np.uint8))
        self.assertTrue(out.flags.writeable)

    def test_read_only_and_strided_inputs(self):
        image = np.random.default_rng(10).random((9, 11, 3), dtype=np.float32)
        frozen = image[:, ::-1]
        frozen.flags.writeable = False
        for method in METHODS:
            np.testing.assert_array_equal(ops.sharpen(frozen, method, 1.0),
                                          ops.sharpen(np.ascontiguousarray(frozen), method, 1.0))
        same = ops.sharpen(image, "unsharp", 0.0)
        self.assertFalse(np.shares_memory(same, image))


if __name__ == "__main__":
    unittest.main()
