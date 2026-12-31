"""sizes.py against the app's own C++ (compiled with g++; skipped without it)."""
import importlib
import importlib.machinery
import importlib.util
import itertools
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cpp  # noqa: E402

REPO = HERE.parents[2]


def load(module):
    """The folder's name has hyphens. Its __init__ (which needs ComfyUI) is not run."""
    name = "sr_upscale_nodes"
    if name not in sys.modules:
        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [str(HERE.parent)]
        sys.modules[name] = importlib.util.module_from_spec(spec)
    return importlib.import_module(f"{name}.{module}")


ops, sizes = load("ops"), load("sizes")
OUTPUTS = ["upscaled", "original", "longest", "shortest", "width", "height", "area"]
RESIZES = ["none", "width", "height", "width_height", "longest", "shortest"]
FITS = ["proportional", "stretch", "crop"]
CONDITIONS = ["always", "only_if_larger", "only_if_smaller"]


@unittest.skipUnless(cpp.HAS_GXX, "g++ not found")
class AgainstCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.exe = cls.dir / "ref"
        cpp.build(cls.exe, cls.dir, [HERE / "sizes_reference.cpp", *cpp.app("OutputSize TrueSize Ultra Sizes ImageOps TouchUp")])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_ref(self, *args, stdin=None):
        return subprocess.run([str(self.exe), *map(str, args)], input=stdin, check=True, capture_output=True, text=True).stdout

    def test_plans(self):
        r = random.Random(1)
        cases = []
        for scale, mode in itertools.product((1, 2, 4), range(7)):
            for _ in range(150):
                photo = r.randint(1, r.choice([40, 900, 6000])), r.randint(1, r.choice([40, 900, 6000]))
                pixels = r.choice([16, 1024, 1920, max(photo), min(photo) * scale, max(photo) * scale, r.randint(16, 9000)])
                cases.append((*photo, scale, mode, max(16, pixels), r.randrange(6), r.randint(1, 5000), r.randint(1, 5000), r.randrange(3),
                              r.randrange(3), r.choice([59, 60, 500]), r.choice([0.05, 0.25, 0.599, 0.6, r.uniform(0.03, 0.7)]),
                              r.choice([0, 0, 0, 0.05, 0.5, 1.0, r.uniform(0.05, 1)])))
        lines = self.run_ref(stdin="\n".join(" ".join(map(repr, c)) for c in cases)).splitlines()
        self.assertEqual(len(lines), len(cases))
        active = 0
        for case, line in zip(cases, lines):
            w, h, scale, mode, pixels, resize, width, height, fit, condition, edges, share, hand = case
            photo, out = (w, h), sizes.Output(OUTPUTS[mode], pixels)
            how = SimpleNamespace(mode=RESIZES[resize], width=width, height=height, fit=FITS[fit], condition=CONDITIONS[condition])
            size = ops.target_size(w, h, how.mode, width, height, how.fit, how.condition)
            got = [*(sizes.output_target(photo, how, out) or (0, 0)), *sizes.output_of(photo, how, out, size, scale),
                   int(sizes.reaches(size, scale, out)), sizes.pick_scale(size, out, (1, 2, 4))]
            measure = sizes.Measure(edges, share)
            for of in (scale, 4):
                p = sizes.plan_true_size(photo, of, measure, hand, out if of == scale else sizes.AS_UPSCALED)
                active += p is not None
                if p:
                    got += [1, *p.input, *p.made, p.second, *((p.blur, p.timestep) if p.second else (0, 0)),
                            *sizes.true_size_result(p, scale, out)]
                else:
                    got += [0, *photo, w * of, h * of, 0, 0, 0, 0, 0]
                u = sizes.plan_ultra(photo, scale, p)
                got += [*u.result, u.shrink]
            np.testing.assert_allclose(got, list(map(float, line.split())), rtol=1e-6, err_msg=str(case))
        self.assertGreater(active, len(cases) // 2)

    def test_measure(self):
        r, pictures = np.random.default_rng(2), []
        for name, side, blur in (("restore-1", 700, 0), ("restore-1", 900, 2.5), ("restore-1", 1000, 5), ("restore-1", 60, 0),
                                 ("restore-1", 31, 0), ("dark", 900, 0), ("dark", 800, 1), ("dark", 640, 2),
                                 ("restore-10", 700, 0), ("restore-10", 800, 1.5), ("restore-10", 900, 3)):
            with Image.open(REPO / "img" / f"{name}.jpg") as image:
                photo = image.convert("RGB")
            size = side, max(1, side * photo.height // photo.width)
            pictures.append(np.array(photo.resize(size, Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(blur))))
        pictures += [np.rot90(pictures[1]), np.zeros((200, 300, 3), np.uint8), r.integers(0, 256, (300, 211, 3), np.uint8)]
        noisy = pictures[2] + r.normal(0, 9, pictures[2].shape)
        pictures.append(np.clip(noisy, 0, 255).astype(np.uint8))
        shares = set()
        for rgb in pictures:
            rgb = np.ascontiguousarray(rgb)
            rgb.tofile(self.dir / "image")
            edges, share = self.run_ref("measure", rgb.shape[1], rgb.shape[0], self.dir / "image").split()
            m = sizes.measure_true_size(rgb)
            self.assertEqual(m.edges, int(edges))
            self.assertAlmostEqual(m.share, float(share), places=12)
            shares.add(share)
        self.assertGreater(len(shares), 5)


if __name__ == "__main__":
    unittest.main()
