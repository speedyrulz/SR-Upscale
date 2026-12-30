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
ops = load("ops")

GCC = shutil.which("gcc")
ENGINE, CANCEL, IMAGE, JOB, COLOR, COLORIZE = range(6)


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
        self.assertEqual(len(api.STRUCTS), 18)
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
        for name in ("signal-tones-2", "signal-modern-1", "signal-upscale-3"):
            safetensors(app / "res" / "signals" / f"{name}.safetensors")
        cls.colors = {e.kind: e for e in catalog.list_colors(app) if not e.signal}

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

    def plan(self):
        """The tiling and overlap of the last grid and of the last job."""
        return [(self.fake.fake_tiling(j), round(self.fake.fake_overlap(j), 2)) for j in (0, 1)]

    def assert_clean(self):
        self.fake.fake_set_delay(0)
        self.fake.fake_set_lost(0)
        self.session.eject()
        for kind in (ENGINE, CANCEL, IMAGE, JOB, COLOR, COLORIZE):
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
        # of res/signals the tone signal only: the nodes cannot paint a photo
        self.assertEqual([e.kind for e in entries], ["restore-adapter", "restore-fast", "colorize-adapter",
                                                     "colorize-fast", "tone-adapter", "tone-adapter", "tone-adapter"])
        self.assertEqual([e.id for e in entries if e.signal], ["signal-tones-2"])
        self.assertEqual(catalog.latest_tone(entries).id, "tone-10")  # an earlier adapter before a signal, as the app
        self.assertIsNone(catalog.latest_tone([]))
        self.assertEqual((catalog.list_colors(None), catalog.list_models(None), catalog.list_vaes(None),
                          catalog.settings(None)), ([], {}, {}, {}))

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
                self.assertEqual(signals, ["signal-tones-2"] if area else [])

    def test_other_engine_versions_are_refused(self):
        for version in (6, 10, 14, 111, 112, 1012, 1014):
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
        self.assertEqual([(e.kind, e.id) for e in entries],
                         [("restore-fast", "faded-1"), ("tone-adapter", "signal-tones-2")])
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
        residue, band = ops.bw_measure(self.rgb)
        self.assertLess(residue, 2.0)
        self.assertGreater(band, 2.75)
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
