"""steps.py on the engine's own arithmetic, against the app's own C++ (compiled with g++; skipped without it)."""
import ctypes as C
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_engine import INCLUDE, load  # noqa: E402

api, steps = load("api"), load("steps")
SRC = INCLUDE.parent / "src"


@unittest.skipUnless(shutil.which("g++"), "g++ not found")
class TouchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        out = Path(cls.tmp.name) / "touch.so"
        sources = [HERE / "touch_reference.cpp", SRC / "engine" / "touch.cpp",
                   *(SRC / "app" / f"{name}.cpp" for name in ("TouchPicture", "TouchUp", "StrokesOnGrey", "StrokeWishes"))]
        subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-DSRUP_STATIC", "-w",
                        f"-I{INCLUDE}", f"-I{SRC / 'app'}", f"-I{SRC / 'engine'}", *map(str, sources), "-o", str(out)],
                       check=True)
        cls.library = C.CDLL(str(out))
        for name, (restype, argtypes) in api._NEW_FUNCTIONS.items():
            if name.startswith("srup_touch") or name == "srup_lab_from_rgb":
                function = getattr(cls.library, name)
                function.restype, function.argtypes = restype, argtypes
        cls.library.check = lambda status, what: None if status == api.OK else cls.fail(what)
        cls.library.reference_touch.argtypes = [api.FP, api.i32, api.i32, api.FP, api.i32, api.i32, C.c_int, C.c_double,
                                                api.FP, api.FP]

    def painted(self, planes, to_grey=False):
        height, width = planes.shape[1:]
        return steps.Painted(None, (width, height), planes.ravel(), None, grey=False, redraws=to_grey, to_grey=to_grey,
                             contrast=0.5, strength=0.7)

    def test_colors_and_what_the_upscale_holds(self):
        rng = np.random.default_rng(3)
        kinds = [(0, 0, 0, 0), (40, 0, 0, 0), (-100, 0, 0, 0), (-60, 80, 0, 0), (0, -50, 0, 0), (0, 0, 70, 0), (20, 30, -40, 90)]
        for w, h, pw, ph in ((37, 23, 8, 5), (600, 300, 64, 32), (12, 9, 31, 20)):  # a cell larger than a pixel, and smaller
            smooth = rng.random((h // 8 + 2, w // 8 + 2, 3), dtype=np.float32).repeat(8, 0).repeat(8, 1)[:h, :w]
            photo = np.ascontiguousarray(smooth * 1.1 - 0.05 + rng.normal(0, 0.02, (h, w, 3))).astype(np.float32)
            photo[:3, :3] = 0.4  # gray: it has no ratio
            planes = rng.normal(0, 25, (2, ph, pw)).astype(np.float32)
            for sliders in kinds:
                for to_grey in (False, True):
                    for strength in (0.7, 1.0, 0.0):
                        with self.subTest(size=(w, h), sliders=sliders, to_grey=to_grey, strength=strength):
                            wanted, held = photo.copy(), np.zeros_like(planes)
                            numbers = np.array(sliders, np.float32)
                            inside = self.library.reference_touch(steps.fp(wanted), w, h, steps.fp(planes), pw, ph, to_grey,
                                                                  strength, steps.fp(numbers), steps.fp(held))
                            touch = steps.Touch(saturation=sliders[0], vibrance=sliders[1], warmth=sliders[2], tint=sliders[3])
                            got = photo.copy()
                            mine = steps.touch_colors(self.library, touch, got, self.painted(planes, to_grey), strength)
                            self.assertEqual(mine is not None, bool(inside))
                            np.testing.assert_allclose(got, wanted, atol=1e-6)
                            if inside:
                                np.testing.assert_allclose(mine, held, atol=2e-4)

    def test_without_a_painted_photo(self):
        photo = np.random.default_rng(0).random((20, 30, 3), dtype=np.float32)
        got = photo.copy()
        self.assertIsNone(steps.touch_colors(self.library, steps.Touch(saturation=-100), got))
        np.testing.assert_allclose(got.max(axis=2), got.min(axis=2), atol=2e-4)  # gray
        kept = photo.copy()
        self.assertIsNone(steps.touch_colors(self.library, steps.Touch(brightness=50), kept))  # none of these sliders
        np.testing.assert_array_equal(kept, photo)

    def test_tones(self):
        photo = np.linspace(40, 215, 64 * 48 * 3).reshape(48, 64, 3).astype(np.uint8)
        for touch, lighter in ((steps.Touch(brightness=60), True), (steps.Touch(brightness=-60), False),
                               (steps.Touch(shadows=80), True), (steps.Touch(highlights=-80), False)):
            light, rgb = C.c_void_p(), photo.astype(np.float32) / 255
            steps.measure_light(self.library, photo, light)
            steps.touch_tones(self.library, light, touch, rgb)
            self.library.srup_touch_measure_destroy(light)
            self.assertEqual(float(rgb.mean()) > photo.mean() / 255, lighter)
        light, rgb = C.c_void_p(), photo.astype(np.float32) / 255
        steps.measure_light(self.library, photo, light)
        steps.touch_tones(self.library, light, steps.Touch(auto_levels=True), rgb)
        self.library.srup_touch_measure_destroy(light)
        self.assertGreater(rgb.max() - rgb.min(), (215 - 40) / 255 + 0.05)

    def test_which_sliders_come_when(self):
        self.assertEqual([(t.tones, t.colors) for t in (steps.Touch(), steps.Touch(auto_levels=True), steps.Touch(tint=-1))],
                         [(False, False), (True, False), (False, True)])


if __name__ == "__main__":
    unittest.main()
