import contextvars
import ctypes as C
import importlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
INCLUDE = PACKAGE.parents[1] / "include"


def load(module):
    """The folder's name has hyphens. Its __init__ (which needs ComfyUI) is not run."""
    name = "sr_upscale_nodes"
    if name not in sys.modules:
        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [str(PACKAGE)]
        sys.modules[name] = importlib.util.module_from_spec(spec)
    return importlib.import_module(f"{name}.{module}")


api, catalog, engine = load("api"), load("catalog"), load("engine")
ops, sizes = load("ops"), load("sizes")

GCC = shutil.which("gcc")
ENGINE, CANCEL, IMAGE, JOB, COLOR, COLORIZE, LIGHT, SKIN, MAP, CARD, TILE = KINDS = range(11)


def gcc(*args):
    subprocess.run([GCC, "-DSRUP_STATIC", "-I", str(INCLUDE), *map(str, args)], check=True)


@unittest.skipUnless(GCC, "gcc is missing")
class LayoutTest(unittest.TestCase):
    def test_structs_match_the_header(self):
        lines, expected = [], []
        header = (INCLUDE / "srup.h").read_text("utf-8")
        for s in api.STRUCTS:
            lines.append(f'printf("{s.__name__} size %zu\\n", sizeof({s.__name__}));')
            expected.append(f"{s.__name__} size {C.sizeof(s)}")
            for name, *_ in s._fields_:
                if name == "gentle" and "int32_t gentle;" not in header:  # before version 12
                    continue
                lines.append(f'printf("{s.__name__} {name} %zu\\n", offsetof({s.__name__}, {name}));')
                expected.append(f"{s.__name__} {name} {getattr(s, name).offset}")
        self.assertEqual(len(api.STRUCTS), 28)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "layout.c"
            source.write_text('#include <stdio.h>\n#include "srup.h"\nint main(void) {\n' + "\n".join(lines)
                              + "\nreturn 0;\n}\n")
            gcc(source, "-o", Path(tmp) / "layout")
            got = subprocess.run([str(Path(tmp) / "layout")], capture_output=True, text=True, check=True).stdout
        self.assertEqual(got.splitlines(), expected)


def safetensors(path, metadata=None):
    header = json.dumps({"__metadata__": metadata or {}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, "little") + header)


@unittest.skipUnless(GCC, "gcc is missing")
class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        app = cls.app = Path(cls.tmp.name) / "app"
        (app / "res").mkdir(parents=True)
        dll = app / "res" / "srupengine.dll"
        gcc("-shared", "-fPIC", "-Wall", "-Werror", PACKAGE / "tests" / "fake_srup.c", "-o", dll)
        cls.fake = C.CDLL(str(dll))
        cls.fake.fake_value.restype = C.c_float
        cls.fake.fake_overlap.restype = C.c_double
        cls.fake.fake_note.restype = C.c_double
        cls.header_version = cls.fake.srup_api_version()  # SRUP_API_VERSION, before any test changes it
        for name in ("model.safetensors", "model_flash.safetensors", "vae.safetensors", "taef1_vae.sft"):
            safetensors(app / "models" / name)
        safetensors(app / "models" / "a" / "model.safetensors")
        safetensors(app / "models" / ".cache" / "model_hidden.safetensors")
        safetensors(app / "res" / "color" / "faded.safetensors",
                    {"srup.kind": "color-restore", "srup.format": "1", "id": "faded-1", "name": "Faded"})
        safetensors(app / "res" / "color" / "junk.safetensors", {"srup.kind": "other"})
        safetensors(app / "res" / "colorize" / "dd.safetensors",
                    {"srup.kind": "colorize", "srup.format": "1", "srup.arch": "ddcolor-l", "id": "dd"})
        for name in ("restore-1", "colorize-1", "tone-2", "tone-10", "bad"):
            safetensors(app / "res" / "adapters" / f"{name}.safetensors")
        for name in ("signal-tones-2", "signal-modern-1", "signal-upscale-3", "signal-drawn-1", "signal-mono-1", "signal-grey-1",
                     "signal-gray-1"):
            safetensors(app / "res" / "signals" / f"{name}.safetensors")
        safetensors(app / "res" / "styles" / "style-velvet-1.safetensors")
        safetensors(app / "res" / "skin" / "skin-1.safetensors")
        cls.colors = {e.kind: e for e in catalog.list_colors(app) if not e.signal}
        cls.painters = {e.id: e for e in catalog.list_colors(app) if e.kind.startswith("paint")}

    @classmethod
    def tearDownClass(cls):
        engine.SESSION.eject()
        cls.tmp.cleanup()

    def setUp(self):
        self.session = engine.SESSION
        self.addCleanup(self.assert_clean)
        self.config = engine.ModelConfig(
            app=str(self.app), transformer=str(self.app / "models" / "model.safetensors"),
            vae=str(self.app / "models" / "vae.safetensors"), official_vae=None, devices=(0,), attention="flash2",
            vae_precision="fp16", keep_loaded=True)
        self.session.ensure(self.config)
        # 10 x 6 pixels: 3 x 2 = 6 tiles
        self.rgb = self.colourful()

    def colourful(self):
        """Many hues at one lightness, so that no tint explains them: not black-and-white. Starts (102, 51, 26)."""
        rgb = np.random.default_rng(0).integers(20, 200, (6, 10, 3)).astype(np.uint8)
        rgb[0, 0] = (102, 51, 26)
        return rgb

    def engine_like(self, version=None, old_color=True):
        """Makes the fake another build of the engine for this test, and loads it anew."""
        def forget():
            self.session.eject()
            api._loaded.pop(os.path.abspath(self.app / "res" / "srupengine.dll"), None)

        def reset():
            self.fake.fake_set_version(self.header_version)
            self.fake.fake_set_old_color(1)
            forget()

        self.addCleanup(reset)  # runs before assert_clean
        forget()
        self.fake.fake_set_version(self.header_version if version is None else version)
        self.fake.fake_set_old_color(int(old_color))
        self.session.ensure(self.config)

    def set_blur(self, sigma):
        """How blurred every photo is, as the fake has it."""
        self.fake.fake_set_blur(C.c_double(sigma))

    def plan(self):
        """The tiling and overlap of the last grid and of the last job."""
        return [(self.fake.fake_tiling(j), round(self.fake.fake_overlap(j), 2)) for j in (0, 1)]

    def assert_clean(self):
        self.fake.fake_set_delay(0)
        self.fake.fake_set_lost(0)
        self.fake.fake_set_whole(1, 0)
        self.fake.fake_set_card_fails(0)
        self.fake.fake_set_soft_fails(0)
        self.set_blur(0.4)
        self.session.eject()
        for kind in KINDS:
            self.assertEqual(self.fake.fake_live(kind), 0, f"kind {kind} still alive")

    def run_upscale(self, post=None, tones=None, colors=None, scale=2, timestep=None, **kw):
        post = post or engine.Post(0, 0, "bilateral", "none")
        return self.session.upscale(self.rgb, scale, 4, timestep, post, tones, colors, **kw)

    def plain(self):
        return self.rgb.repeat(2, 0).repeat(2, 1).astype(np.float32) / 255

    def added(self, out, channel):
        """What the colour step added to a channel, where nothing clips."""
        return float(out[0, 0, channel] - self.plain()[0, 0, channel])

    def colors_of(self, kind, mode="always", keep=0.0):
        return engine.Colors(mode, self.colors[kind], keep)

    def tones(self, highlights=1.0, shadows=0.0):
        return engine.Tones(str(self.colors["tone-adapter"].path), highlights, shadows)

    def assert_plain(self, out):
        np.testing.assert_allclose(out, self.plain(), atol=1e-6)

    def test_catalog(self):
        # .cache is skipped; a name found twice gets its folder
        self.assertEqual(sorted(catalog.list_models(self.app)),
                         ["a/model.safetensors", "model_flash.safetensors", "models/model.safetensors"])
        self.assertEqual(list(catalog.list_vaes(self.app)), ["vae.safetensors", "taef1_vae.sft"])
        self.assertEqual(catalog.auto_vae(self.app).name, "vae.safetensors")
        entries = catalog.list_colors(self.app)
        self.assertEqual([e.kind for e in entries],
                         ["restore-adapter", "restore-fast", "colorize-adapter", "colorize-fast", *["paint-signal"] * 4,
                          "paint-style", *["tone-adapter"] * 3, "upscale-adapter"])
        self.assertEqual([e.id for e in entries if e.signal],
                         ["signal-drawn-1", "signal-grey-1", "signal-modern-1", "signal-mono-1", "signal-tones-2",
                          "signal-upscale-3"])
        self.assertEqual({e.id: (e.grey_only, e.redraws, e.to_grey) for e in self.painters.values()},
                         {"signal-drawn-1": (False, True, False), "signal-grey-1": (True, False, False),
                          "signal-modern-1": (False, False, False), "signal-mono-1": (False, True, True),
                          "style-velvet-1": (False, False, False)})
        self.assertEqual([getattr(catalog.latest_upscale(entries, scale), "id", None) for scale in (1, 2, 4)],
                         [None, "signal-upscale-3", "signal-upscale-3"])
        self.assertEqual(catalog.latest_tone(entries).id, "tone-10")  # an earlier adapter before a signal, as the app
        self.assertIsNone(catalog.latest_tone([]))
        self.assertEqual((catalog.list_colors(None), catalog.list_models(None), catalog.list_vaes(None),
                          catalog.settings(None)), ([], {}, {}, {}))

    def test_a_signal_that_a_later_one_has_replaced(self):
        later = self.app / "res" / "signals" / "signal-modern-2.safetensors"
        safetensors(later)
        self.addCleanup(later.unlink)
        self.assertEqual([e.id for e in catalog.list_colors(self.app) if "modern" in e.id], ["signal-modern-2"])

    def test_signals_for_the_2b_model_are_left_out(self):
        before = [(e.kind, e.id, e.path) for e in catalog.list_colors(self.app)]
        # The names sort before those for the 4B model; the last one is there for the 2B model alone.
        for name in ("signal-tones-2", "signal-modern-1", "signal-upscale-3", "signal-modern-2"):
            path = self.app / "res" / "signals" / f"{name}-2b.safetensors"
            safetensors(path)
            self.addCleanup(path.unlink)
        entries = catalog.list_colors(self.app)
        self.assertEqual([(e.kind, e.id, e.path) for e in entries], before)
        self.assertEqual(catalog.latest_upscale(entries, 2).path.name, "signal-upscale-3.safetensors")
        tone = catalog.latest_tone([e for e in entries if e.signal])
        self.assertEqual(tone.path.name, "signal-tones-2.safetensors")

    def test_files_that_come_with_the_app(self):
        self.assertEqual(catalog.skin_finder(self.app).name, "skin-1.safetensors")
        with self.assertRaisesRegex(api.SRUpError, "Red eye removal and the small face fix need it"):
            catalog.face_finder(self.app)
        with self.assertRaisesRegex(api.SRUpError, "Skin tones needs it"):
            catalog.skin_finder(self.app / "models")

    def test_engine_versions(self):
        self.assertIn(self.header_version, api.API_VERSIONS)  # include/srup.h's own
        for version in api.API_VERSIONS:
            with self.subTest(version=version):
                self.engine_like(version)
                area = version >= 11
                self.assert_plain(self.run_upscale())
                # The settings reach the engine with the size of its own struct, and the fields it added are unset.
                layout = {9: 8, 1011: 11, 1013: 13}.get(version, version)
                s = api.srup_job_settings
                size = (C.sizeof(s) if layout >= 13 else s.own_tones.offset if area
                        else (s.upscale_adapter.offset + 7) // 8 * 8)
                self.assertEqual([self.fake.fake_job(i) for i in range(3)], [size, 0, int(layout < 13)])
                wanted = (api.TILING_AREA, 0.10) if area else (api.TILING_FITTED, 0.25)
                self.assertEqual(self.plan(), [wanted, wanted])
                self.assert_plain(self.run_upscale(tiling="fitted"))
                self.assertEqual(self.plan(), [(api.TILING_FITTED, 0.25)] * 2)
                if area:
                    self.run_upscale(tiling="area")
                    self.assertEqual(self.plan(), [(api.TILING_AREA, 0.10)] * 2)
                else:
                    with self.assertRaisesRegex(api.SRUpError, "needs engine API version 11"):
                        self.run_upscale(tiling="area")
                signals = [e.id for e in catalog.list_colors(self.app) if e.signal]
                if layout >= 13:
                    self.assertEqual(len(signals), 6)
                else:  # the nodes paint photos with engine 13 and later
                    self.assertEqual(signals, ["signal-tones-2"] if area else [])
                    self.assertFalse(any(e.kind == "paint-style" for e in catalog.list_colors(self.app)))
                    for name, options in (("Touch-up", {"touch": engine.Touch(tint=5)}), ("Skin tones", {"skin": "auto"}),
                                          ("Small face fix", {"small_faces": True})):
                        with self.assertRaisesRegex(api.SRUpError, f"{name} needs a newer SR Upscale"):
                            self.run_upscale(extras=engine.Extras(**options))
                    with self.assertRaisesRegex(api.SRUpError, "signal-modern-1 needs a newer SR Upscale"):
                        self.run_upscale(colors=self.paint("signal-modern-1"))

    def test_other_engine_versions_are_refused(self):
        for version in (6, 10, 17, 111, 112, 1012, 1017):
            with self.subTest(version=version):
                with self.assertRaisesRegex(api.SRUpError, f"engine API version {version}"):
                    self.engine_like(version)
                self.assertIn(f"engine API version {version}; these nodes need", catalog.engine_problem(self.app))
                self.assertEqual(catalog.list_models(self.app), {})
        self.fake.fake_set_version(self.header_version)
        self.assertIsNone(catalog.engine_problem(self.app))

    def test_engine_that_cannot_be_loaded(self):
        broken = Path(self.tmp.name) / "broken"
        (broken / "res").mkdir(parents=True)
        (broken / "res" / "srupengine.dll").write_bytes(b"MZ")
        self.assertIn("cannot load", catalog.engine_problem(broken))

    def test_engine_without_the_earlier_color_methods(self):
        self.engine_like(old_color=False)
        self.assertFalse(catalog.old_color_methods(self.app))
        entries = catalog.list_colors(self.app)
        self.assertEqual([(e.kind, e.id) for e in entries if not e.kind.startswith("paint")],
                         [("restore-fast", "faded-1"), ("tone-adapter", "signal-tones-2"),
                          ("upscale-adapter", "signal-upscale-3")])
        self.assertEqual(sum(e.kind.startswith("paint") for e in entries), 5)
        tone = catalog.latest_tone(entries)
        self.assertEqual(tone.id, "signal-tones-2")
        steps = []
        out = self.run_upscale(tones=engine.Tones(str(tone.path), 1.0, 0.0), step=lambda *s: steps.append(s))
        self.assertEqual((out.shape, steps[-1]), ((12, 20, 3), (7, 7)))
        self.assertAlmostEqual(self.added(self.run_upscale(colors=self.colors_of("restore-fast")), 1), 0.1, 5)
        with self.assertRaisesRegex(api.SRUpError, "does not have the earlier color methods"):
            self.run_upscale(colors=self.colors_of("colorize-fast"))  # an entry from another build

    def test_app_folder_and_settings(self):
        ini = self.app / "SRUpscale.ini"
        ini.write_text("\ufeff; c\n[x]\nmodels_folder = D:\\a b\\m\r\ngpus=\n", "utf-8")
        self.addCleanup(ini.unlink)
        self.assertEqual(catalog.settings(self.app), {"models_folder": "D:\\a b\\m", "gpus": ""})
        with mock.patch.dict(os.environ, {"SR_UPSCALE_DIR": f'"{self.app / "res"}"'}):
            self.assertEqual(catalog.find_app_folder(), self.app)
        listing = Path(self.tmp.name) / "path.txt"
        listing.write_text(f"\ufeff'{self.app}'\nignored\n", "utf-8")
        with mock.patch.dict(os.environ, {"SR_UPSCALE_DIR": ""}), mock.patch.object(catalog, "_PATH_FILE", listing):
            self.assertEqual(catalog.find_app_folder(), self.app)

    def test_devices(self):
        library = api.load(self.app / "res" / "srupengine.dll")
        self.assertEqual(engine.parse_devices(library, "all"), (0, 2))
        self.assertEqual(engine.parse_devices(library, " 2, 0 "), (2, 0))
        for bad in ("1", "5", "x", ""):
            with self.assertRaises(api.SRUpError):
                engine.parse_devices(library, bad)

    def test_cards_hidden_by_comfyui(self):
        library = api.load(self.app / "res" / "srupengine.dll")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaisesRegex(api.SRUpError, "--cuda-device all"):
                engine.parse_devices(library, "0,5")
            with self.assertNoLogs(level="WARNING"):  # the fake has two supported cards
                engine.parse_devices(library, "all")
            with (mock.patch.object(library, "srup_device_count", self.one_card),
                  self.assertLogs(level="WARNING") as log):
                self.assertEqual(engine.parse_devices(library, "all"), (0,))
        self.assertIn("--cuda-device all", log.output[0])

    @staticmethod
    def one_card(count):
        count._obj.value = 1
        return api.OK

    def test_plain_upscale_and_post(self):
        steps = []
        out = self.run_upscale(step=lambda *s: steps.append(s))
        self.assertEqual(out.dtype, np.float32)
        self.assert_plain(out)
        self.assertEqual(steps, [(n, 6) for n in range(1, 7)])
        self.assert_plain(self.run_upscale(timestep=0))
        self.run_upscale(timestep=350.0)
        out = self.run_upscale(engine.Post(1.0, 0, "bilateral", "none"))
        np.testing.assert_allclose(out, self.plain() / 2, atol=1e-6)
        for fix in ("wavelet", "adain"):
            self.assertEqual(self.run_upscale(engine.Post(0.5, 1.0, "unsharp", fix)).shape, out.shape)

    def test_engine_runs_off_the_callers_thread(self):
        # It changes the thread's CUDA device; the progress bar still needs the caller's context.
        node = contextvars.ContextVar("node", default=None)
        token = node.set("7")
        self.addCleanup(node.reset, token)
        seen = []
        self.run_upscale(step=lambda *_: seen.append((threading.get_ident(), node.get())))
        self.assertNotIn(threading.get_ident(), {t for t, _ in seen})
        self.assertEqual({n for _, n in seen}, {"7"})

    def test_timesteps(self):
        table = self.session.timesteps()
        self.assertEqual(table["x2"][:2], [200.0, 201.0])
        self.assertEqual(table["baked"], [0.0, 1.0, 2.0])

    def test_tones(self):
        steps = []
        out = self.run_upscale(tones=self.tones(), step=lambda *s: steps.append(s))
        healed = np.clip(self.rgb.astype(np.float32) / 255 * 255 + 25.5 + 0.5, 0, 255).astype(np.uint8)
        np.testing.assert_allclose(out, healed.repeat(2, 0).repeat(2, 1) / np.float32(255), atol=1e-6)
        self.assertEqual((steps[0], steps[-1]), ((1, 7), (7, 7)))
        self.assertEqual(self.fake.fake_seen_grey(), 0)
        self.assert_plain(self.run_upscale(tones=self.tones(0.0, 0.0)))
        self.rgb[...] = 90
        self.run_upscale(tones=self.tones())
        self.assertEqual(self.fake.fake_seen_grey(), 1)

    def test_a_signal_sees_a_faded_print_in_its_colours(self):
        # One hue left, in different strengths: black-and-white by the residue, not by the first measure alone.
        self.rgb[...] = 120
        self.rgb[:, ::2] = 136, 114, 118
        measure = ops.bw_measure(self.rgb)
        self.assertLess(measure.residue, 2.0)
        self.assertGreater(measure.band, 2.75)
        signal = str(self.app / "res" / "signals" / "signal-tones-2.safetensors")
        for adapter, grey in ((self.tones().adapter, 1), (signal, 0)):
            self.run_upscale(tones=engine.Tones(adapter, 1.0, 0.0))
            self.assertEqual(self.fake.fake_seen_grey(), grey)
        self.rgb[...] = 90
        self.run_upscale(tones=engine.Tones(signal, 1.0, 0.0))
        self.assertEqual(self.fake.fake_seen_grey(), 1)

    def test_restore_fast(self):
        kind = "restore-fast"
        self.assertAlmostEqual(self.added(self.run_upscale(colors=self.colors_of(kind)), 1), 0.1, 5)
        out = self.run_upscale(colors=self.colors_of(kind, "auto", 0.5))
        self.assertAlmostEqual(self.added(out, 1), 0.1 * 102 / 255 + 0.01, 5)
        self.assert_plain(self.run_upscale(colors=self.colors_of(kind, "never")))
        self.rgb[...] = 90  # monochrome: not even "always" touches it
        self.assert_plain(self.run_upscale(colors=self.colors_of(kind)))

    def test_restore_adapter(self):
        kind = "restore-adapter"
        steps = []
        out = self.run_upscale(colors=self.colors_of(kind), step=lambda *s: steps.append(s))
        self.assertAlmostEqual(self.added(out, 2), 0.2, 5)
        self.assertEqual(steps[-1], (7, 7))
        out = self.run_upscale(colors=self.colors_of(kind, "auto"))  # the first small model's weight
        self.assertAlmostEqual(self.added(out, 2), 0.2 * 102 / 255, 5)
        self.assert_plain(self.run_upscale(colors=self.colors_of(kind, "never")))
        with mock.patch.object(catalog, "list_colors", return_value=[]):  # no small model: black-and-white or not
            self.assertAlmostEqual(self.added(self.run_upscale(colors=self.colors_of(kind, "auto")), 2), 0.2, 5)
            self.rgb[...] = 90
            self.assert_plain(self.run_upscale(colors=self.colors_of(kind, "auto")))

    def test_colorize(self):
        for kind, chroma, total in (("colorize-fast", 0.2, 6), ("colorize-adapter", 0.3, 9)):
            self.rgb[...] = 90
            for mode in ("always", "auto"):
                steps = []
                out = self.run_upscale(colors=self.colors_of(kind, mode, 0.25), step=lambda *s: steps.append(s))
                self.assertAlmostEqual(self.added(out, 0), chroma * 0.75, 5)
                self.assertEqual(steps, [(n, total) for n in range(1, total + 1)])
            before = self.fake.fake_created(COLORIZE)
            self.assert_plain(self.run_upscale(colors=self.colors_of(kind, "never")))
            self.assert_plain(self.run_upscale(colors=self.colors_of(kind, keep=1.0)))
            self.rgb = self.colourful()  # in colour: Auto does nothing
            self.assert_plain(self.run_upscale(colors=self.colors_of(kind, "auto")))
            self.assertEqual(self.fake.fake_created(COLORIZE), before)
            self.assertAlmostEqual(self.added(self.run_upscale(colors=self.colors_of(kind)), 0), chroma, 5)

    def test_what_each_step_is_shown(self):
        # healed in full: highlights and shadows at 1, whatever the sliders say
        raw, healed = 102 / 255, 102 / 255 + 0.15
        out = self.run_upscale(tones=self.tones(0.5), colors=self.colors_of("restore-adapter", "auto"))
        self.assertAlmostEqual(self.fake.fake_value(0), healed, 5)  # restoration pass: as floats
        self.assertAlmostEqual(float(out[0, 0, 0]), 115 / 255, 5)  # the upscaler: the sliders' strengths
        self.assertAlmostEqual(self.fake.fake_value(2), raw, 5)  # its weight: the photo before tones
        self.run_upscale(tones=self.tones(), colors=self.colors_of("restore-fast"))
        self.assertAlmostEqual(self.fake.fake_value(2), raw, 5)
        self.run_upscale(tones=self.tones(), colors=self.colors_of("colorize-fast"))
        self.assertAlmostEqual(self.fake.fake_value(3), 140 / 255, 5)  # the small colorizer: in 8 bits
        # the colour adapter: the upscale before fidelity
        self.run_upscale(engine.Post(1.0, 0, "bilateral", "none"), colors=self.colors_of("colorize-adapter"))
        self.assertAlmostEqual(self.fake.fake_value(1), raw, 5)
        self.rgb = np.full_like(self.rgb, 250)
        self.run_upscale(tones=self.tones(0.5), colors=self.colors_of("restore-adapter"))
        self.assertEqual(self.fake.fake_value(0), 1)  # cut to 0..1, which engine 13 leaves to its callers

    # ---- a photo painted before its upscale

    def paint(self, name, mode="always", **options):
        return engine.Colors(mode, self.painters[name], 0.0, **options)

    def notes(self):
        """The jobs since the last call."""
        fields = "w h scale creativity timestep tiling overlap gentle adapter first hold sigma gain shrink tiles".split()
        jobs = [{f: round(self.fake.fake_note(j, k), 4) for k, f in enumerate(fields)} for j in range(self.fake.fake_jobs())]
        self.fake.fake_forget()
        return jobs

    @staticmethod
    def enlarged(rgb8, by=2):
        return rgb8.repeat(by, 0).repeat(by, 1).astype(np.float32) / 255

    @staticmethod
    def cut(rgb):
        """A result as the app hands it to the next step."""
        return np.clip(rgb * np.float32(255), 0, 255).astype(np.uint8)

    @staticmethod
    def painted(rgb):
        """As the fake paints a photo of floats."""
        middle = rgb.mean(axis=2, keepdims=True)
        return np.concatenate([middle + 0.1, middle, middle - 0.1], axis=2)

    @staticmethod
    def paler(rgb, strength):
        middle = rgb.mean(axis=2, keepdims=True)
        return middle + (rgb - middle) * strength

    def test_paint(self):
        steps, photo = [], engine._to_8bit(self.painted(self.rgb.astype(np.float32) / 255))
        self.fake.fake_forget()
        out = self.run_upscale(colors=self.paint("signal-modern-1"), step=lambda *s: steps.append(s))
        np.testing.assert_allclose(out, np.clip(self.paler(self.enlarged(photo), 0.7) + 0.04, 0, 1), atol=1e-5)
        self.assertEqual(steps, [(n, 7) for n in range(1, 8)])
        job, = self.notes()
        self.assertEqual([job[k] for k in ("adapter", "first", "hold", "sigma", "gain", "gentle")],
                         [1, photo[0, 0, 0], 10, 3, 0.5, 0])
        out = self.run_upscale(colors=self.paint("style-velvet-1", contrast=0.0, strength=1.0), scale=1)
        np.testing.assert_allclose(out, photo / np.float32(255), atol=1e-6)
        job, = self.notes()  # no adapter was made for the tiles of 1x: the engine's own numbers
        self.assertEqual([job[k] for k in ("adapter", "hold", "sigma", "gain")], [0, 10, 32, 1])
        # Color fix brings back the lightness alone: the original has other colors.
        out = self.run_upscale(engine.Post(0, 0, "bilateral", "wavelet"),
                               colors=self.paint("signal-modern-1", contrast=0.0, strength=1.0))
        up = self.enlarged(photo)
        np.testing.assert_allclose(out, np.clip(ops.color_fix_wavelet(up, up / 2, True), 0, 1), atol=1e-6)

    def test_when_a_photo_is_painted_and_from_what(self):
        colourful, grey, faded = self.rgb, np.full_like(self.rgb, 90), self.rgb.copy()
        faded[0, 0] = 200, 51, 26  # the fake's small model goes by the first red value
        for name, mode, treat_as, rgb, sees in (
                ("signal-modern-1", "always", "auto", colourful, 0), ("signal-modern-1", "always", "bw", colourful, 1),
                ("signal-modern-1", "auto", "auto", colourful, None), ("signal-modern-1", "auto", "auto", faded, 0),
                ("signal-modern-1", "auto", "auto", grey, 1), ("signal-modern-1", "auto", "color", grey, 1),
                ("signal-modern-1", "never", "auto", grey, None), ("signal-grey-1", "auto", "auto", faded, None),
                ("signal-grey-1", "auto", "auto", grey, 1), ("signal-grey-1", "always", "color", colourful, 1),
                ("signal-drawn-1", "auto", "auto", colourful, 0), ("signal-mono-1", "auto", "auto", colourful, 1),
                ("signal-mono-1", "auto", "auto", grey, 0), ("signal-mono-1", "auto", "color", colourful, 0)):
            with self.subTest(name=name, mode=mode, treat_as=treat_as, first=rgb[0, 0].tolist()):
                self.rgb = rgb
                self.fake.fake_set_seen_grey(-1)
                self.run_upscale(colors=self.paint(name, mode, treat_as=treat_as))
                self.assertEqual(self.fake.fake_seen_grey(), -1 if sees is None else sees)
        # What was painted from a black-and-white copy has no contrast and no strength to give back.
        self.rgb = colourful
        out = self.run_upscale(colors=self.paint("signal-modern-1", treat_as="bw"))
        photo = engine._to_8bit(self.painted(self.rgb.astype(np.float32) / 255))
        np.testing.assert_allclose(out, self.enlarged(photo), atol=1e-6)

    def test_a_photo_drawn_anew(self):
        steps = []
        self.fake.fake_forget()
        out = self.run_upscale(colors=self.paint("signal-drawn-1", "auto"), step=lambda *s: steps.append(s))
        painted = np.clip(self.painted(self.rgb.astype(np.float32) / 255), 0, 1)
        photo = engine._to_8bit(painted + np.float32(0.05))
        np.testing.assert_allclose(out, np.clip(self.paler(self.enlarged(photo) + 0.02, 0.7), 0, 1), atol=1e-5)
        self.assertEqual((steps[0], steps[1], steps[-1]), ((1, 7), (2, 11), (11, 11)))  # its tiles are known when it begins
        job, = self.notes()
        self.assertEqual([job[k] for k in ("adapter", "first", "gentle")], [1, photo[0, 0, 0], 1])
        # In black and white, with the grain it had.
        plain, grainy = (self.run_upscale(colors=self.paint("signal-mono-1", grain=g)) for g in (0.0, 0.5))
        np.testing.assert_allclose(plain, plain[..., :1].repeat(3, 2), atol=1e-6)
        np.testing.assert_allclose(grainy, np.clip(plain + 0.05, 0, 1), atol=1e-5)
        # How blurred it is, is measured without the touch-up.
        self.run_upscale(colors=self.paint("signal-drawn-1"), extras=engine.Extras(touch=engine.Touch(brightness=50)))
        shown, measured = self.fake.fake_value(4), self.fake.fake_value(5)
        self.assertAlmostEqual(measured, float(painted[0, 0, 0]), 5)
        self.assertAlmostEqual(shown, measured + 0.05, 5)

    def test_painting_needs_the_4b_model(self):
        self.session.ensure(replace(self.config, transformer=str(self.app / "models" / "model_flash.safetensors")))
        with self.assertRaisesRegex(api.SRUpError, "signal-modern-1 needs the 4B model, not Flash"):
            self.run_upscale(colors=self.paint("signal-modern-1"))
        with self.assertRaisesRegex(api.SRUpError, "Small face fix needs the 4B model"):
            self.run_upscale(extras=engine.Extras(small_faces=True))

    # ---- touch-up, skin tones

    def test_touch_up(self):
        touch = engine.Extras(touch=engine.Touch(brightness=100, warmth=50))
        photo = self.rgb.astype(np.float32) / 255 + np.float32(0.1)
        photo[..., 0] += np.float32(0.05)
        np.testing.assert_allclose(self.run_upscale(extras=touch), self.enlarged(engine._to_8bit(photo)), atol=1e-6)
        self.assert_plain(self.run_upscale(extras=engine.Extras(touch=engine.Touch())))
        # An adapter for the colors sees its tones, not its colors; the small model judges the photo as it was.
        self.run_upscale(extras=touch, colors=self.colors_of("restore-adapter", "auto"))
        self.assertAlmostEqual(self.fake.fake_value(0), 102 / 255 + 0.1, 5)
        self.assertAlmostEqual(self.fake.fake_value(2), 102 / 255, 5)
        self.run_upscale(extras=touch, colors=self.colors_of("restore-adapter"), tones=self.tones(0.5))
        self.assertAlmostEqual(self.fake.fake_value(0), 102 / 255 + 0.15 + 0.1, 5)

    def test_touch_up_of_a_painted_photo(self):
        self.fake.fake_forget()
        out = self.run_upscale(colors=self.paint("signal-modern-1"), extras=engine.Extras(touch=engine.Touch(warmth=50)))
        # Recolor strength is laid on below the sliders, and not once more after the upscale.
        photo = self.paler(self.painted(self.rgb.astype(np.float32) / 255), 0.7)
        photo[..., 0] += 0.05
        photo = engine._to_8bit(photo)
        np.testing.assert_allclose(out, np.clip(self.enlarged(photo) + 0.04, 0, 1), atol=1e-5)
        job, = self.notes()
        self.assertAlmostEqual(job["hold"], 0.7 * 10 + 5, delta=0.01)  # the fake's a* is 100 (r - g)

    def test_skin_tones(self):
        for level, less in (("off", 0), ("auto", 0.01), ("high", 0.04)):
            out = self.run_upscale(extras=engine.Extras(skin=level))
            wanted = self.plain()
            wanted[..., 0] -= np.float32(less)
            np.testing.assert_allclose(out, np.clip(wanted, 0, 1), atol=1e-6)
        self.assertEqual((self.fake.fake_live(SKIN), self.fake.fake_live(MAP)), (1, 0))  # the network is kept
        # It is found on the picture with its colors in full, and measured with those it gets.
        out = self.run_upscale(colors=self.colors_of("restore-fast", "auto", 0.5), extras=engine.Extras(skin="low"))
        green, share = 51 / 255, 102 / 255
        self.assertAlmostEqual(self.fake.fake_value(6), green + 0.1 * share, 5)
        self.assertAlmostEqual(self.fake.fake_value(7), green + 0.1 * share + 0.01, 5)
        self.assertAlmostEqual(float(out[0, 0, 0]), 102 / 255 - 0.02, 5)
        self.run_upscale(engine.Post(0, 0, "bilateral", "none"), colors=self.paint("signal-mono-1"),
                         extras=engine.Extras(skin="high"))
        self.assertAlmostEqual(self.fake.fake_value(7), green + 0.1 * share + 0.01, 5)  # not measured
        self.rgb = np.full_like(self.rgb, 90)  # nothing to correct in black and white
        self.assert_plain(self.run_upscale(extras=engine.Extras(skin="high")))

    # ---- 16x, True size, Ultra upscale

    @staticmethod
    def darker(rgb8):
        """As the fake's blur between two passes, which gets 8 bits or floats."""
        rgb = rgb8.astype(np.float32) / 255 if rgb8.dtype == np.uint8 else rgb8
        return engine._to_8bit(np.maximum(rgb - np.float32(0.1), 0))

    def test_16x(self):
        self.fake.fake_forget()
        twice, steps = engine.Extras(twice=True), []
        table = {"baked": [0.1, float(np.float32(0.134)), 0.2]}
        first = self.enlarged(self.rgb, 4)
        with mock.patch.object(type(self.session), "timesteps", return_value=table):
            out = self.run_upscale(scale=4, extras=twice, step=lambda *s: steps.append(s))
        np.testing.assert_allclose(out, self.enlarged(self.darker(self.cut(first)), 4), atol=1e-6)
        one, two = self.notes()
        self.assertEqual([two[k] for k in ("w", "h", "scale", "creativity", "timestep")], [40, 24, 4, 0, 0.134])
        self.assertEqual((one["creativity"], one["timestep"]), (4, 0))
        self.assertEqual((steps[0], steps[-1]), ((1, 6 + 60), (66, 66)))
        self.assertEqual([self.fake.fake_between(i) for i in range(4)], [0, 0, 102, 102])
        # where the card has no room the processor makes the blur
        self.fake.fake_set_card_fails(1)
        np.testing.assert_allclose(self.run_upscale(scale=4, extras=twice), out, atol=1e-6)
        self.assertEqual(self.fake.fake_between(0), -1)
        # what lies between two values of the first result is cut off, as in the app
        run, more = self.session._run, [np.float32(0.7 / 255), 0]

        def uneven(*args, **options):
            out, bicubic = run(*args, **options)
            return out + more.pop(0), bicubic

        with mock.patch.object(self.session, "_run", uneven):
            np.testing.assert_allclose(self.run_upscale(scale=4, extras=twice), out, atol=1e-6)
        self.fake.fake_forget()
        # without that timestep: Creativity 0. Of a photo that was changed, the next pass gets floats
        out = self.run_upscale(engine.Post(0.5, 0, "bilateral", "wavelet"), scale=4, extras=twice,
                               colors=self.paint("signal-modern-1", contrast=0.0, strength=1.0))
        one, two = self.notes()
        self.assertEqual([(j["adapter"], j["hold"], j["timestep"]) for j in (one, two)], [(1, 10, 0), (0, 0, 0)])
        painted = engine._to_8bit(self.painted(self.rgb.astype(np.float32) / 255))
        photo = self.enlarged(painted, 4)
        self.assertEqual([self.fake.fake_between(i) for i in range(1, 4)], [1, painted[0, 0, 0], painted[0, 0, 0]])
        up, bicubic = self.enlarged(self.darker(photo), 4), ops.enlarge_bicubic(photo / 2, 160, 96)
        wanted = ops.fidelity(ops.color_fix_wavelet_wide(up, bicubic, True, 7), bicubic, 0.5)
        np.testing.assert_allclose(out, np.clip(wanted, 0, 1), atol=1e-5)

    def test_16x_of_an_engine_without_the_blur_that_follows_the_photo(self):
        self.engine_like(14)
        out = self.run_upscale(scale=4, extras=engine.Extras(twice=True))
        between = ops.blur_between(self.cut(self.enlarged(self.rgb, 4)))
        self.assertEqual(between.dtype, np.uint8)
        np.testing.assert_allclose(out, self.enlarged(between, 4), atol=1e-6)

    def test_true_size(self):
        plan = sizes.TrueSize((20, 12), (10, 6), 2, (80, 48))
        exact = self.rgb.astype(np.float32) / 255 + np.float32(0.3 / 255)
        self.fake.fake_forget()
        with mock.patch.object(type(self.session), "timesteps", return_value={"baked": [plan.timestep]}):
            out = self.run_upscale(engine.Post(0, 0, "bilateral", "wavelet"), scale=4, extras=engine.Extras(sized=plan))
        one, two = self.notes()
        self.assertEqual([[j[k] for k in ("w", "h", "scale", "creativity")] for j in (one, two)], [[10, 6, 4, 4], [40, 24, 2, 0]])
        self.assertAlmostEqual(two["timestep"], plan.timestep, 3)
        first = self.enlarged(self.rgb, 4)
        up = self.enlarged(ops.blur_between(self.cut(first), plan.blur), 2)
        bicubic = ops.enlarge_bicubic(first / 2, 80, 48)
        np.testing.assert_allclose(out, np.clip(ops.color_fix_wavelet_wide(up, bicubic, False, 6), 0, 1), atol=1e-5)
        # What is changed before the upscale is changed in the photo as it was resized, in floats; an adapter sees 8 bits.
        self.fake.fake_forget()
        made = []
        self.run_upscale(scale=4, extras=engine.Extras(sized=plan, touch=engine.Touch(brightness=100)), tones=self.tones(0.5),
                         exact=lambda: made.append(exact.copy()) or made[-1])
        self.assertEqual(len(made), 1)
        self.assertEqual(self.notes()[0]["first"], engine._to_8bit(exact + np.float32(0.15))[0, 0, 0])
        self.run_upscale(colors=self.colors_of("restore-adapter", "auto"), exact=lambda: exact.copy())
        self.assertAlmostEqual(self.fake.fake_value(0), 102 / 255, 6)
        # one pass is enough
        self.fake.fake_forget()
        out = self.run_upscale(scale=4, extras=engine.Extras(sized=replace(plan, second=0, made=(40, 24))))
        np.testing.assert_allclose(out, first, atol=1e-6)
        self.assertEqual(len(self.notes()), 1)

    def test_ultra(self):
        steps, ultra = [], sizes.plan_ultra((10, 6), 2)
        self.assertEqual(ultra, sizes.Ultra((20, 12), 4))
        self.fake.fake_forget()
        out = self.run_upscale(engine.Post(0.5, 0, "bilateral", "wavelet"), scale=4, extras=engine.Extras(ultra=ultra),
                               step=lambda *s: steps.append(s))
        one, last = self.notes()
        self.assertEqual([one[k] for k in ("w", "h", "scale", "shrink")], [10, 6, 4, 0])
        self.assertEqual([last[k] for k in ("w", "h", "scale", "shrink", "timestep", "creativity", "tiling", "overlap")],
                         [40, 24, 1, 4, 408, 0, api.TILING_AREA, 0.1])
        self.assertEqual((steps[0], steps[-1]), ((1, 6 + 6), (12, 12)))
        up = self.plain() + np.float32(0.05)
        bicubic = ops.enlarge_bicubic(self.rgb.astype(np.float32) / 255, 20, 12)
        wanted = ops.fidelity(ops.color_fix_wavelet(up, bicubic), bicubic, 0.5)
        wanted[:, 1::2] += np.float32(0.01)  # its grain, last of all
        np.testing.assert_allclose(out, np.clip(wanted, 0, 1), atol=1e-5)
        # after the second pass of True size
        self.fake.fake_forget()
        plan = sizes.TrueSize((20, 12), (10, 6), 2, (80, 48))
        ultra = sizes.plan_ultra((20, 12), 1, plan)
        out = self.run_upscale(scale=4, extras=engine.Extras(sized=plan, ultra=ultra))
        self.assertEqual(out.shape, (12, 20, 3))
        self.assertEqual([[j[k] for k in ("w", "h", "scale", "shrink")] for j in self.notes()],
                         [[10, 6, 4, 0], [40, 24, 2, 0], [80, 48, 1, 8]])
        # a painted photo: the last pass has neither its signal nor the hold on its colors
        self.run_upscale(scale=4, extras=engine.Extras(ultra=sizes.plan_ultra((10, 6), 4)), colors=self.paint("signal-drawn-1"))
        self.assertEqual([(j["adapter"], j["hold"], j["gentle"]) for j in self.notes()], [(1, 10, 1), (0, 0, 0)])
        self.engine_like(14)
        with self.assertRaisesRegex(api.SRUpError, "Ultra upscale needs a newer SR Upscale: an engine of API version 15"):
            self.run_upscale(scale=4, extras=engine.Extras(ultra=ultra))

    def test_what_does_not_go_together(self):
        plan, ultra = sizes.TrueSize((20, 12), (10, 6), 2, (80, 48)), sizes.Ultra((40, 24), 2)
        for scale, options, message in (
                (2, {"twice": True}, "16x begins with a pass of 4x"), (2, {"sized": plan}, "True size begins"),
                (1, {"ultra": ultra}, "Ultra upscale begins"), (4, {"twice": True, "sized": plan}, "16x does not go together"),
                (4, {"twice": True, "ultra": ultra}, "16x does not go together"), (1, {"small_faces": True}, "at 2x, 4x and 16x"),
                (4, {"small_faces": True, "ultra": ultra}, "draws faces by itself")):
            with self.assertRaisesRegex(api.SRUpError, message):
                self.run_upscale(scale=scale, extras=engine.Extras(**options))
        with self.assertRaisesRegex(api.SRUpError, "True size does not go together with signal-drawn-1"):
            self.run_upscale(scale=4, extras=engine.Extras(sized=plan), colors=self.paint("signal-drawn-1"))
        self.session.ensure(replace(self.config, transformer=str(self.app / "models" / "model_flash.safetensors")))
        for options, message in (({"sized": plan}, "True size needs the 4B"), ({"ultra": ultra}, "Ultra upscale needs the 4B")):
            with self.assertRaisesRegex(api.SRUpError, message):
                self.run_upscale(scale=4, extras=engine.Extras(**options))
        self.rgb = np.zeros((3000, 3000, 3), np.uint8)
        psutil = mock.Mock(**{"virtual_memory.return_value.total": 64 << 30})
        with (mock.patch.dict(sys.modules, {"psutil": psutil}),
              self.assertRaisesRegex(api.SRUpError, "48000 x 48000 pixels would be made and need about .* GB of memory; this PC has 64 GB")):
            self.run_upscale(scale=4, extras=engine.Extras(twice=True))

    # ---- small faces

    def with_faces(self, *found, **kw):
        """An upscale with Small face fix, and what the network is given and finds: once for each search, then nothing."""
        net = mock.Mock(**{"find.side_effect": [*found, *[[]] * 20]})
        with mock.patch.object(engine, "face_net", return_value=net):
            out = self.run_upscale(kw.pop("post", None), extras=engine.Extras(small_faces=True, **kw.pop("extras", {})), **kw)
        return out, [(*c.args[0].shape[:2], c.args[0].dtype.name, *c.args[1:]) for c in net.find.call_args_list]

    def large_photo(self):
        self.rgb = np.random.default_rng(5).integers(60, 200, (120, 240, 3)).astype(np.uint8)
        return engine.faces.Box(75, 55, 87, 69, 0.9)

    def test_small_faces(self):
        face, steps, bold = self.large_photo(), [], self.session.timesteps()["x4"][8]
        self.fake.fake_forget()
        out, seen = self.with_faces([face], step=lambda *s: steps.append(s))
        self.assertEqual(seen, [(120, 240, "uint8", 3.0, 0.05), (240, 256, "float32", 1.5, 0.5)])
        _, four, drawn = self.notes()
        self.assertEqual([four[k] for k in ("w", "h", "scale", "tiling", "timestep")], [240, 120, 4, api.TILING_AREA, 0])
        self.assertTrue(1000 < four["tiles"] < 1300)  # not those that are far from the window
        self.assertEqual([drawn[k] for k in ("w", "h", "scale", "tiling", "overlap")], [1024, 960, 1, api.TILING_FITTED, 0.35])
        self.assertAlmostEqual(drawn["timestep"], bold, 3)
        self.assertEqual(steps[-1], (1800 + four["tiles"] + 240 * 256,) * 2)
        change = np.abs(out - self.plain()).max(axis=2)
        self.assertGreater(change[115:135, 150:170].mean(), 0.01)  # the middle of the head, at 2x
        self.assertEqual(change[:60].max() + change[:, :90].max(), 0)

        # At 4x, and in the first pass of 16x, the window is cut from the upscale itself
        out, seen = self.with_faces([face], scale=4)
        self.assertEqual(seen, [(120, 240, "uint8", 3.0, 0.05), (120, 240, "uint8", 1.0, 0.42), (480, 512, "float32", 0.75, 0.5)])
        self.assertEqual([(j["w"], j["scale"]) for j in self.notes()], [(240, 4), (1024, 1)])
        change = np.abs(out - self.enlarged(self.rgb, 4)).max(axis=2)
        self.assertGreater(change[230:270, 300:340].mean(), 0.01)
        self.assertEqual(change[:120].max() + change[:, :180].max(), 0)

    def test_faces_in_haze(self):
        """Haze is laid back only where it is people in a crowd, and nothing more is looked for in it."""
        face = self.large_photo()
        crowd = [engine.faces.Box(30 + 14 * i, 40 + 16 * j, 38 + 14 * i, 50 + 16 * j, 0.6) for i in range(4) for j in range(3)]
        keep = engine.facefit.keep_drawing
        for found, laid in (([face], False), (crowd, True)):
            with mock.patch.object(engine.facefit, "keep_drawing", side_effect=lambda *a: replace(keep(*a), haze=True)):
                out, seen = self.with_faces(found)
            self.assertEqual(len(seen), 1)
            self.assertEqual(bool(np.abs(out - self.plain()).max() > 1e-4), laid)
        self.fake.fake_forget()  # out of focus: nothing is drawn again
        self.rgb = np.array(engine.ops.Image.fromarray(self.rgb).resize((30, 15)).resize((240, 120), 3))
        steps = []
        out, seen = self.with_faces([face], step=lambda *s: steps.append(s))
        self.assert_plain(out)
        self.assertEqual((len(self.notes()), len(seen), steps[-1]), (1, 1, (1800, 1800)))

    def test_faces_with_new_colors(self):
        """They are looked for in the photo as it was, and drawn again from the painted one."""
        face = self.large_photo()
        self.fake.fake_forget()
        net = mock.Mock(**{"find.side_effect": [[face], []]})
        with mock.patch.object(engine, "face_net", return_value=net):
            out = self.run_upscale(extras=engine.Extras(small_faces=True),
                                   colors=self.paint("signal-modern-1", contrast=0.0, strength=1.0))
        np.testing.assert_array_equal(net.find.call_args_list[0].args[0], self.rgb)
        photo = engine._to_8bit(self.painted(self.rgb.astype(np.float32) / 255))
        normal, four, drawn = self.notes()
        self.assertEqual([normal["first"], four["first"]], [photo[0, 0, 0]] * 2)
        self.assertEqual([j["adapter"] for j in (normal, four, drawn)], [1, 0, 0])
        change = np.abs(out - self.enlarged(photo)).max(axis=2)
        self.assertGreater(change[115:135, 150:170].mean(), 0.005)
        self.assertEqual(change[:60].max(), 0)

    def test_soft_parts(self):
        """A blurred face at 4x: the 2x upscale (a tenth darker in the fake) takes its place, and it is not drawn again."""
        face = self.large_photo()
        large, steps = engine.faces.Box(60, 40, 90, 76, 0.9), []
        plain = self.enlarged(self.rgb, 4)

        def middle(out):
            return float((out - plain)[200:260, 280:320].mean())

        self.set_blur(1.5)
        self.fake.fake_forget(), self.fake.fake_soft_laid()
        out, seen = self.with_faces([], [large], scale=4, step=lambda *s: steps.append(s))
        first, twice, laid = self.notes()
        self.assertEqual([[j[k] for k in ("w", "h", "scale", "tiling", "timestep")] for j in (twice, laid)],
                         [[240, 120, 2, api.TILING_AREA, 0]] * 2)
        self.assertEqual((laid["tiles"], steps[-1]), (0, (1800 + twice["tiles"],) * 2))
        self.assertTrue(100 < twice["tiles"] < 1200)
        self.assertLess(middle(out), -0.03)
        change = np.abs(out - plain).max(axis=2)
        self.assertEqual(change[:40].max() + change[:, :100].max(), 0)
        self.assertEqual(self.fake.fake_soft_laid(), (change > 0).sum())
        self.assertEqual(len(seen), 2)

        def jobs():
            return [(j["w"], j["scale"]) for j in self.notes()]

        drawing, first, soft = (1024, 1), (240, 4), [(240, 2)] * 2
        # A small face that lies in it is left alone, and one beside it is not
        beside = engine.faces.Box(200, 55, 212, 69, 0.9)
        out, seen = self.with_faces([face], [large], scale=4)
        self.assertEqual((jobs(), len(seen)), ([first, *soft], 2))
        self.assertLess(middle(out), -0.03)
        out, seen = self.with_faces([face, beside], [large], scale=4)
        self.assertEqual((jobs(), len(seen)), ([first, *soft, drawing], 3))

        # Without them, when they fail: the face is drawn after all
        self.fake.fake_set_soft_fails(1)
        with self.assertLogs(level="WARNING") as log:
            out, seen = self.with_faces([face], [large], scale=4)
        self.assertIn("blurred faces could not be kept soft", log.output[0])
        self.assertEqual((jobs(), len(seen)), ([first, *soft, drawing], 3))
        self.assertGreater(middle(out), -0.02)
        self.fake.fake_set_soft_fails(0)
        with self.assertLogs(level="WARNING"), mock.patch.object(engine.soft, "blur_of_photo", side_effect=MemoryError):
            self.with_faces([face], [large], scale=4)
        self.assertEqual(jobs(), [first, drawing])

        # In the first pass of 16x, but not at 2x and with an engine that cannot do it
        self.with_faces([], [large], scale=4, extras={"twice": True})
        self.assertEqual(jobs(), [first, *soft, (960, 4)])
        out, seen = self.with_faces([], [large])
        self.assertEqual((jobs(), len(seen)), ([(240, 2)], 1))
        self.engine_like(13)
        self.fake.fake_forget()
        out, seen = self.with_faces([], [large], scale=4)
        self.assertEqual((jobs(), len(seen)), ([first], 1))

    # ---- tiles

    def test_flash_in_one_pass(self):
        flash = replace(self.config, transformer=str(self.app / "models" / "model_flash.safetensors"))
        self.session.ensure(flash)
        steps = []

        def tilings(**options):
            steps.clear()
            self.fake.fake_forget()
            self.assert_plain(self.run_upscale(step=lambda *s: steps.append(s), **options))
            return [j["tiling"] for j in self.notes()], steps[-1]

        area, whole = api.TILING_AREA, api.TILING_WHOLE
        self.assertEqual(tilings(), ([whole], (1, 1)))
        self.assertEqual(tilings(tiling="area"), ([area], (6, 6)))
        self.fake.fake_set_whole(0, 0)  # another program holds the memory
        self.assertEqual(tilings(), ([area], (6, 6)))
        self.fake.fake_set_whole(1, 1)  # it does not fit after all: in tiles, and the next one at once
        self.assertEqual(tilings(), ([whole, area], (6, 6)))
        self.assertEqual(tilings(), ([area], (6, 6)))
        self.fake.fake_set_whole(1, 0)
        self.session.begin()
        self.assertEqual(tilings(), ([whole], (1, 1)))

    def test_grid_and_overlap(self):
        for tiling, overlap, wanted in (("grid1024", 0.0, (api.TILING_GRID1024, 0.25)), ("fitted", 0.05, (api.TILING_FITTED, 0.05)),
                                        ("area", 0.05, (api.TILING_AREA, 0.10)), (None, 0.4, (api.TILING_AREA, 0.4))):
            self.run_upscale(tiling=tiling, extras=engine.Extras(overlap=overlap))
            self.assertEqual(self.plan(), [wanted, wanted])

    def test_order_of_the_steps(self):
        # Steps that do not commute, so another order gives another picture.
        out = self.run_upscale(engine.Post(0.5, 1.0, "unsharp", "adain"), tones=self.tones(),
                               colors=self.colors_of("restore-fast"))
        photo = np.clip(self.rgb + 25.5 + 0.5, 0, 255).astype(np.uint8)
        up = photo.repeat(2, 0).repeat(2, 1).astype(np.float32) / 255
        expected = ops.fidelity(ops.color_fix_adain(up, photo), up / 2, 0.5)
        expected[..., 1] += np.float32(0.1)
        expected = np.clip(ops.sharpen(expected, "unsharp", 1.0), 0, 1)
        np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_colorizer_is_kept_between_frames(self):
        before = self.fake.fake_created(COLORIZE)
        for _ in range(3):
            self.run_upscale(colors=self.colors_of("colorize-fast"))
        self.assertEqual((self.fake.fake_created(COLORIZE), self.fake.fake_live(COLORIZE)), (before + 1, 1))
        self.run_upscale()  # no longer wanted
        self.assertEqual(self.fake.fake_live(COLORIZE), 0)

    def test_lost_device_unloads(self):
        self.run_upscale(colors=self.colors_of("colorize-fast"))
        self.fake.fake_set_lost(1)
        with self.assertRaisesRegex(api.SRUpError, "the GPU is gone.*restart ComfyUI"):
            self.run_upscale(colors=self.colors_of("colorize-fast"))
        self.assertTrue(self.session.needs_load(self.config))
        self.assertEqual((self.fake.fake_live(ENGINE), self.fake.fake_live(COLORIZE)), (0, 0))
        self.fake.fake_set_lost(0)
        self.session.ensure(self.config)
        self.assert_plain(self.run_upscale())

    def test_vae_folder_chosen_by_hand_comes_first(self):
        safetensors(self.app / "own" / "my_vae.safetensors")
        ini = self.app / "SRUpscale.ini"
        self.addCleanup(ini.unlink)
        for manual, name in (("true", "my_vae.safetensors"), ("false", "vae.safetensors")):
            ini.write_text(f"vae_folder = own\nvae_folder_manual = {manual}\n", "utf-8")
            self.assertEqual(catalog.auto_vae(self.app).name, name)

    def test_reload_on_config_change(self):
        loads = self.fake.fake_created(ENGINE)
        lazy = replace(self.config, keep_loaded=False)
        self.assertFalse(self.session.needs_load(lazy))
        lazy = replace(lazy, attention="int8")  # a setting of the job
        self.assertFalse(self.session.needs_load(lazy))
        self.session.ensure(lazy)
        self.run_upscale()
        self.run_upscale()  # upscale itself never ejects
        self.assertEqual((self.fake.fake_created(ENGINE), self.fake.fake_live(ENGINE)), (loads, 1))
        self.assertEqual(self.fake.fake_attention(), api.ATTENTION["int8"])
        self.assertEqual(self.fake.fake_pipeline(), 1)
        lazy = replace(lazy, tile_pipeline=False)  # of the run
        self.assertFalse(self.session.needs_load(lazy))
        self.session.ensure(lazy)
        self.run_upscale()
        self.assertEqual(self.fake.fake_pipeline(), 0)
        self.assertTrue(self.session.needs_load(replace(lazy, int8_path="dequantized")))
        self.session.ensure(replace(lazy, int8_path="dequantized"))
        self.assertEqual(self.fake.fake_int8(), 2)
        loads += 1
        fractions = []
        changed = replace(self.config, vae_precision="bf16")
        self.assertTrue(self.session.needs_load(changed))
        self.session.ensure(changed, progress=fractions.append)
        self.assertEqual((self.fake.fake_created(ENGINE), self.fake.fake_live(ENGINE)), (loads + 1, 1))
        self.assertEqual(fractions, [0.5, 1.0])

    def test_flash_refuses_adapters(self):
        self.session.ensure(replace(self.config, transformer=str(self.app / "models" / "model_flash.safetensors")))
        with self.assertRaisesRegex(api.SRUpError, "needs the 4B model, not Flash"):
            self.run_upscale(colors=self.colors_of("colorize-adapter"))
        with self.assertRaisesRegex(api.SRUpError, "Recover tones needs the 4B model"):
            self.run_upscale(tones=self.tones(0.0, 1.0))
        self.run_upscale(colors=self.colors_of("colorize-fast"))

    def test_cancel_mid_run(self):
        self.fake.fake_set_delay(150)
        started = time.monotonic()
        stop = threading.Event()
        with self.assertRaises(api.Cancelled):
            self.run_upscale(step=lambda *s: stop.set(), interrupted=stop.is_set)
        self.assertLess(time.monotonic() - started, 0.8)  # 6 tiles would take 0.9 s
        self.fake.fake_set_delay(0)
        self.run_upscale(interrupted=lambda: False)  # a fresh token each time
        with self.assertRaises(api.Cancelled):
            self.run_upscale(interrupted=lambda: True)

    def test_the_end_of_comfyui_cancels_the_running_picture(self):
        self.addCleanup(engine._closing.clear)
        self.fake.fake_set_delay(300)
        running, errors = threading.Event(), []

        def work():
            try:
                self.run_upscale(step=lambda *_: running.set())
            except BaseException as e:
                errors.append(type(e))

        worker = threading.Thread(target=work)
        worker.start()
        running.wait()
        engine._close()  # waits for the engine: 5 more tiles would take 1.5 s
        worker.join()
        self.assertEqual(errors, [api.Cancelled])
        self.assertEqual(self.fake.fake_live(ENGINE), 0)

    def test_cancel_while_loading(self):
        self.session.eject()
        self.fake.fake_set_delay(500)
        started = time.monotonic()
        with self.assertRaises(api.Cancelled):
            self.session.ensure(self.config, interrupted=lambda: time.monotonic() - started > 0.05)
        self.assertTrue(self.session.needs_load(self.config))

    def test_callback_errors_come_out(self):
        class Stop(Exception):
            pass

        def stop(*_):
            raise Stop()

        with self.assertRaises(Stop):
            self.run_upscale(step=stop)
        with self.assertRaises(Stop):
            self.run_upscale(interrupted=stop)
        with self.assertRaises(Stop):
            self.session.ensure(replace(self.config, vae_precision="bf16"), progress=stop)
        self.assertTrue(self.session.needs_load(self.config))

    def test_load_failure_and_memory(self):
        for name, message in (("broken", "cannot read the file"),
                              ("huge", r"not enough video memory \(needs 12.00 GiB, 1.50 GiB free\)")):
            with self.assertRaisesRegex(api.SRUpError, message):
                self.session.ensure(replace(self.config, transformer=f"/x/{name}_model"))
            self.assertEqual(self.fake.fake_live(ENGINE), 0)
            self.assertTrue(self.session.needs_load(self.config))
            with self.assertRaisesRegex(api.SRUpError, "No model is loaded"):
                self.run_upscale()
            self.session.ensure(self.config)

    def test_error_in_the_middle_frees_everything(self):
        with self.assertRaisesRegex(api.SRUpError, "scale is 1, 2 or 4"):
            self.run_upscale(scale=3, colors=self.colors_of("colorize-fast"))


if __name__ == "__main__":
    unittest.main()
