"""Tests for nodes.py with stand-ins for ComfyUI and for the sibling modules (no GPU, no DLL)."""
import dataclasses
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "sr_upscale_nodes"
REAL = types.ModuleType("sr_upscale_real")  # the modules themselves, beside the stand-ins
REAL.__path__ = [str(ROOT)]


def real(name):
    sys.modules.setdefault(REAL.__name__, REAL)
    return importlib.import_module(f"{REAL.__name__}.{name}")


class Interrupted(BaseException):
    pass


class SRUpError(RuntimeError):
    pass


class Cancelled(SRUpError):
    pass


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    app: str
    transformer: str
    vae: str
    official_vae: object
    devices: tuple
    attention: str
    vae_precision: str
    keep_loaded: bool
    int8_path: str
    tile_pipeline: bool


@dataclasses.dataclass
class Tones:
    adapter: str
    highlights: float
    shadows: float


@dataclasses.dataclass
class ColorEntry:
    id: str
    name: str
    kind: str
    path: Path


@dataclasses.dataclass
class Colors:
    mode: str
    entry: ColorEntry
    keep_tone: float
    treat_as: str
    contrast: float
    grain: float
    strength: float


@dataclasses.dataclass(frozen=True)
class Touch:
    auto_levels: bool = False
    brightness: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    saturation: float = 0.0
    vibrance: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0


@dataclasses.dataclass(frozen=True)
class Extras:
    touch: object = None
    skin: str = "off"
    small_faces: bool = False
    twice: bool = False
    sized: object = None
    ultra: object = None
    overlap: float = 0.0


@dataclasses.dataclass
class Post:
    fidelity: float
    sharpen: float
    sharpen_method: str
    color_fix: str


class Session:
    def __init__(self):
        self.calls, self.log, self.cancel, self.begun = [], [], False, 0
        self.scales = 1, 2, 4

    def begin(self):
        self.begun += 1

    def ensure(self, config, progress=None, interrupted=None):
        self.log.append("ensure")

    def timesteps(self):
        return {"x1": [0.1] * 9, "x2": [0.2] * 9, "x4": [0.4] * 9, "baked": [0.1, 0.2]}

    def upscale(self, rgb8, scale, creativity, timestep, post, tones, colors, step=None, interrupted=None, tiling=None,
                extras=None, exact=None):
        self.tiling, self.extras = tiling, extras
        if self.cancel:
            raise Cancelled("cancelled")
        self.log.append("upscale")
        self.calls.append(dict(rgb8=rgb8, scale=scale, creativity=creativity, timestep=timestep, post=post,
                               tones=tones, colors=colors, extras=extras, exact=exact and exact()))
        step(1, 2)
        step(1, 4)  # there was more to do than it seemed
        step(4, 4)
        height, width = (n * scale * (4 if extras.twice else 1) for n in rgb8.shape[:2])
        if extras.sized or extras.ultra:
            width, height = extras.ultra.result if extras.ultra else extras.sized.made
        return np.full((height, width, 3), rgb8[0, 0], np.float32) / 255.0

    def eject(self):
        self.log.append("eject")


ENTRIES = [
    ColorEntry("ra", "Deep restore", "restore-adapter", Path("ra")),
    ColorEntry("faded-prints-1", "Faded prints", "restore-fast", Path("fp")),
    ColorEntry("vintage", "Vintage film", "colorize-adapter", Path("v")),
    ColorEntry("dd", "Natural", "colorize-fast", Path("dd")),
    ColorEntry("signal-modern-2", "Modern", "paint-signal", Path("sm")),
    ColorEntry("style-1", "Fine print", "paint-style", Path("st")),
    ColorEntry("tone-1", "Tones", "tone-adapter", Path("t1")),
    ColorEntry("signal-upscale-3", "Upscale", "upscale-adapter", Path("up")),
]


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


class NodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.events, self.progress, self.interrupted, self.metadata_off = [], [], False, False
        self.app = self.tmp / "app"
        self.session = Session()
        self.ini = {"model": "models/b.safetensors"}  # relative, as the app stores its own
        self.pre_calls, self.timestep_args = [], None
        self.resized, self.eyes = [], []
        self.old_color, self.problem = True, None

        api = module(f"{PACKAGE}.api", SRUpError=SRUpError, Cancelled=Cancelled, load=lambda path: ("api", path))
        catalog = module(
            f"{PACKAGE}.catalog",
            find_app_folder=lambda: self.app,
            engine_problem=lambda app: self.problem,
            settings=lambda app: self.ini,
            list_models=lambda app, extra: {} if app is None else
                {n: app / "models" / n for n in ("a.safetensors", "b.safetensors")},
            list_vaes=lambda app, extra: {"vae.safetensors": app / "models" / "vae.safetensors"},
            auto_vae=lambda app, extra: app / "models" / "vae.safetensors",
            list_colors=lambda app: [] if app is None else ENTRIES,
            old_color_methods=lambda app: self.old_color,
            latest_tone=lambda entries: next((e for e in entries if e.kind == "tone-adapter"), None))
        engine = module(
            f"{PACKAGE}.engine", ModelConfig=ModelConfig, Tones=Tones, Colors=Colors, Post=Post,
            Touch=Touch, Extras=Extras, SESSION=self.session, face_net=lambda app: ("net", app),
            parse_devices=lambda dll, text: tuple(int(t) for t in text.split(",")))

        def pre_resize(rgb8, mode, width, height, fit, condition, exact=False):
            self.pre_calls.append((mode, width, height, fit, condition) + (("exact",) if exact else ()))
            return rgb8[:height, :width]

        def original_size(w, h, *settings):
            self.pre_calls.append((w, h) + settings)
            return w, h - 1

        def resize_to(rgb8, w, h, exact=False):
            self.resized.append((rgb8.dtype, w, h) + (("exact",) if exact else ()))
            self.first_value = rgb8[0, 0, 0]
            return np.full((h, w, 3), 51, np.uint8)

        def remove_red_eyes(net, rgb8, check):
            self.eyes.append((net, rgb8.shape))
            check()
            return np.full_like(rgb8, 7)

        def video_timestep(*args):
            self.timestep_args = args
            return 0.123

        ops = module(
            f"{PACKAGE}.ops", pre_resize=pre_resize, video_timestep=video_timestep,
            original_size=original_size, resize_to=resize_to,
            target_size=real("ops").target_size, source_region=real("ops").source_region,
            video_plan=lambda w, h, mode: (2, w, h, 2.0) if mode == "hd" else (1, w * 3, h * 3, 3.0),
            resample_bicubic=lambda rgb8, w, h: np.zeros((h, w, 3), np.uint8))

        faces = module(f"{PACKAGE}.faces", remove_red_eyes=remove_red_eyes)
        test = self

        class Bar:
            def __init__(self, total):
                self.total = total

            def update_absolute(self, value):
                test.progress.append((value, self.total))

        def throw():
            if test.interrupted:
                raise Interrupted()

        management = module(
            "comfy.model_management",
            processing_interrupted=lambda: test.interrupted,
            throw_exception_if_processing_interrupted=throw,
            unload_all_models=lambda: test.session.log.append("unload"),
            soft_empty_cache=lambda: test.session.log.append("empty_cache"))
        utils = module("comfy.utils", ProgressBar=Bar)

        class Args:
            @property
            def disable_metadata(self):
                return test.metadata_off

        cli_args = module("comfy.cli_args", args=Args())
        comfy = module("comfy", model_management=management, utils=utils, cli_args=cli_args)

        def save_path(prefix, out, width=0, height=0):
            sub, name = os.path.split(prefix)
            folder = os.path.join(out, sub)
            os.makedirs(folder, exist_ok=True)
            return folder, name, 1, sub, prefix

        folders = module(
            "folder_paths", get_folder_paths=lambda kind: [str(self.tmp / kind)], get_save_image_path=save_path,
            get_output_directory=lambda: str(self.tmp / "output"),
            get_temp_directory=lambda: str(self.tmp / "temp"))

        # patch.dict puts sys.modules back afterwards, so other test files see none of this.
        patcher = mock.patch.dict(sys.modules, {
            "comfy": comfy, "comfy.model_management": management, "comfy.utils": utils,
            "comfy.cli_args": cli_args, "folder_paths": folders,
            api.__name__: api, catalog.__name__: catalog, engine.__name__: engine, ops.__name__: ops,
            faces.__name__: faces})
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location(PACKAGE, ROOT / "__init__.py",
                                                      submodule_search_locations=[str(ROOT)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = package
        spec.loader.exec_module(package)
        self.package = package
        self.nodes = sys.modules[f"{PACKAGE}.nodes"]
        self.catalog = catalog

    # helpers

    def model(self, **changes):
        args = dict(model="a.safetensors", vae="auto", gpus="0", attention="flash2", vae_precision="fp16",
                    keep_loaded=True, free_comfy_vram=True)
        args.update(changes)
        return self.nodes.SRUpscaleModelLoader().load(**args)[0]

    def upscale(self, image, model=None, **changes):
        args = dict(scale="2x", creativity=4, fidelity=0.0, sharpen=0.2, sharpen_method="Edge-aware (bilateral)",
                    color_fix="None")
        args.update(changes)
        return self.nodes.SRUpscale().upscale(model or self.model(), image, **args)[0]

    def save(self, images, **changes):
        args = dict(filename_prefix="SR_Upscale", save_automatically=True, format="PNG", jpeg_quality=95,
                    files_in_parallel=2, prompt={"1": {}}, extra_pnginfo={"workflow": {"a": 1}})
        args.update(changes)
        return self.nodes.SRUpscaleSave().save(images, **args)

    # the stand-ins

    def test_stand_ins_are_like_the_real_modules(self):
        engine = real("engine")
        for ours in (ModelConfig, Tones, Colors, Post, Touch, Extras):
            self.assertEqual([f.name for f in dataclasses.fields(ours)],
                             [f.name for f in dataclasses.fields(getattr(engine, ours.__name__))], ours.__name__)
        self.assertEqual(Extras(), Extras(**dataclasses.asdict(engine.Extras())))
        self.assertEqual(engine.Session().scales, Session().scales)
        for name in ("begin", "ensure", "timesteps", "upscale", "eject"):
            self.assertEqual(list(inspect.signature(getattr(Session, name)).parameters),
                             list(inspect.signature(getattr(engine.Session, name)).parameters), name)
        self.assertEqual(set(self.nodes.SKIN_TONES.values()), set(engine.api.SKIN_LEVEL))
        self.assertEqual({t for t in self.nodes.TILINGS.values() if t}, set(engine._TILINGS))
        self.assertLessEqual(set(self.nodes.COLOR_GROUPS), set(engine.catalog._KIND_ORDER))
        choices = self.nodes.SRUpscaleModelLoader.INPUT_TYPES()["optional"]["int8_path"][0]
        self.assertEqual(set(choices), set(engine.api.INT8_PATH))
        inspect.signature(engine.faces.remove_red_eyes).bind("net", "rgb8", check=None)
        inspect.signature(engine.ops.original_size).bind(1, 1, "mode", 1, 1, "fit", "condition")
        inspect.signature(engine.ops.resize_to).bind("rgb8", 1, 1, exact=True)
        inspect.signature(engine.ops.pre_resize).bind("rgb8", "mode", 1, 1, "fit", "condition", exact=True)

    # registration

    def test_mappings(self):
        classes = self.package.NODE_CLASS_MAPPINGS
        self.assertEqual(set(classes), set(self.package.NODE_DISPLAY_NAME_MAPPINGS))
        self.assertEqual(len(classes), 7)
        for cls in classes.values():
            self.assertEqual(cls.CATEGORY, "SR Upscale")
            self.assertTrue(callable(getattr(cls, cls.FUNCTION)))
            inputs = cls.INPUT_TYPES()
            for group in ("required", "optional"):
                for name, spec in inputs.get(group, {}).items():
                    self.assertTrue(spec[1].get("tooltip"), f"{cls.__name__}.{name}")

    # model

    def test_loader(self):
        types_ = self.nodes.SRUpscaleModelLoader.INPUT_TYPES()["required"]
        self.assertEqual(types_["model"][1]["default"], "b.safetensors")
        self.assertEqual(types_["vae"][0], ["auto", "vae.safetensors"])
        model = self.model(gpus="0,1", keep_loaded=False)
        self.assertEqual(model.config.devices, (0, 1))
        self.assertEqual(model.config.transformer, str(self.app / "models" / "a.safetensors"))
        self.assertFalse(model.config.keep_loaded)
        self.assertEqual((model.config.int8_path, model.config.tile_pipeline), ("fused", True))  # as the app
        model = self.model(int8_path="dequantized", overlap_tile_stages=False)
        self.assertEqual((model.config.int8_path, model.config.tile_pipeline), ("dequantized", False))
        self.assertEqual(self.session.log, [])  # nothing loaded yet

    def test_missing_app_folder(self):
        self.catalog.find_app_folder = lambda: None
        loader = self.nodes.SRUpscaleModelLoader
        types_ = loader.INPUT_TYPES()["required"]
        self.assertEqual(types_["model"][0], [self.nodes.NOT_FOUND])
        self.assertIn("sr_upscale_path.txt", self.nodes.NOT_FOUND)
        self.assertEqual(loader.VALIDATE_INPUTS("x", "auto"), self.nodes.NOT_FOUND)
        with self.assertRaisesRegex(RuntimeError, "SR_UPSCALE_DIR"):
            self.model()
        colors = self.nodes.SRUpscaleRestoreColors
        self.assertEqual(colors.INPUT_TYPES()["required"]["color_model"][0], [self.nodes.NOT_FOUND])
        self.assertEqual(colors.VALIDATE_INPUTS("Auto", "x"), self.nodes.NOT_FOUND)
        with self.assertRaisesRegex(RuntimeError, "SR_UPSCALE_DIR"):
            colors().make("Auto", self.nodes.NOT_FOUND, 0.0)
        with self.assertRaisesRegex(RuntimeError, "SR_UPSCALE_DIR"):
            self.nodes.SRUpscaleRecoverTones().make(True, 1.0, 1.0, "latest")

    def test_engine_that_cannot_be_used(self):
        # Without the engine no model is recognized: the reason is said, not "no model found".
        self.catalog.list_models = lambda app, extra: {}
        self.catalog.list_colors = lambda app: []
        loader = self.nodes.SRUpscaleModelLoader
        self.assertEqual(loader.INPUT_TYPES()["required"]["model"][0], [self.nodes.NO_MODEL])
        self.assertEqual(loader.VALIDATE_INPUTS(self.nodes.NO_MODEL, "auto"), self.nodes.NO_MODEL)
        self.problem = "engine API version 99"  # its models cannot be listed
        self.assertEqual(loader.INPUT_TYPES()["required"]["model"][0], [self.problem])
        self.assertEqual(loader.VALIDATE_INPUTS("a.safetensors", "auto"), self.problem)
        with self.assertRaisesRegex(RuntimeError, self.problem):
            self.model()
        with self.assertRaisesRegex(RuntimeError, self.problem):
            self.nodes.SRUpscaleRecoverTones().make(True, 1.0, 1.0, "latest")

    def test_validate(self):
        loader = self.nodes.SRUpscaleModelLoader
        self.assertIs(loader.VALIDATE_INPUTS("a.safetensors", "auto"), True)
        self.assertIn("not found", loader.VALIDATE_INPUTS("gone", "auto"))
        self.assertIn("not found", loader.VALIDATE_INPUTS("a.safetensors", "gone"))
        self.assertIs(self.nodes.SRUpscaleRestoreColors.VALIDATE_INPUTS("Never", "gone"), True)
        self.assertIs(self.nodes.SRUpscaleRecoverTones.VALIDATE_INPUTS(False, "gone"), True)
        self.assertIn("not installed", self.nodes.SRUpscaleRecoverTones.VALIDATE_INPUTS(True, "gone"))

    # tones, colors, resize

    def test_tones(self):
        node = self.nodes.SRUpscaleRecoverTones
        self.assertEqual(node.INPUT_TYPES()["required"]["adapter"][0], ["latest", "Tones"])
        self.assertEqual(node().make(True, 0.5, 0.0, "latest")[0], Tones("t1", 0.5, 0.0))
        self.assertEqual(node().make(True, 1.0, 1.0, "Tones")[0].adapter, "t1")
        self.assertIsNone(node().make(False, 1.0, 1.0, "latest")[0])
        self.assertIsNone(node().make(True, 0.0, 0.0, "latest")[0])
        self.assertEqual(node.IS_CHANGED(True, 1.0, 1.0, "latest"), "t1")  # a newer adapter runs the node again
        self.assertEqual(node.IS_CHANGED(True, 1.0, 1.0, "Tones"), "")
        self.assertEqual(node.IS_CHANGED(False, 1.0, 1.0, "latest"), "")

    def test_colors(self):
        node = self.nodes.SRUpscaleRestoreColors
        spec = node.INPUT_TYPES()["required"]["color_model"]
        self.assertEqual(spec[0], ["Restore (Kandinsky): Deep restore (ra)",
                                   "Restore (fast): Faded prints (faded-prints-1)",
                                   "Colorize (Kandinsky): Vintage film (vintage)", "Colorize (fast): Natural (dd)",
                                   "Colors: Modern (signal-modern-2)", "Styles: Fine print (style-1)"])
        self.assertEqual(spec[1]["default"], spec[0][1])
        colors = node().make("Always", spec[0][3], 0.3)[0]
        self.assertEqual((colors.mode, colors.entry.id, colors.keep_tone), ("always", "dd", 0.3))
        # A workflow saved before there were these inputs gets the app's defaults.
        self.assertEqual((colors.treat_as, colors.contrast, colors.grain, colors.strength), ("auto", 0.5, 0.0, 0.7))
        colors = node().make("Auto", spec[0][5], 0.0, "Black-and-white", 1.0, 0.25, 40)[0]
        self.assertEqual((colors.entry.id, colors.treat_as, colors.contrast, colors.grain, colors.strength),
                         ("style-1", "bw", 1.0, 0.25, 0.4))
        self.assertIsNone(node().make("Never", spec[0][0], 0.0)[0])

    def test_missing_because_of_the_earlier_color_methods(self):
        colors, tones = self.nodes.SRUpscaleRestoreColors, self.nodes.SRUpscaleRecoverTones
        labels = ["Restore (Kandinsky): Gone (g)", "Colorize (Kandinsky): Gone (g)", "Colorize (fast): Gone (g)"]
        for label in labels:
            self.assertIn("not installed", colors.VALIDATE_INPUTS("Auto", label))
        self.old_color = False
        for label in labels:
            self.assertIn("earlier color methods", colors.VALIDATE_INPUTS("Auto", label))
            with self.assertRaisesRegex(RuntimeError, "earlier color methods"):
                colors().make("Auto", label, 0.0)
            self.assertIs(colors.VALIDATE_INPUTS("Never", label), True)
        self.assertIn("not installed", colors.VALIDATE_INPUTS("Auto", "Restore (fast): Gone (g)"))
        self.assertIn("pick 'latest'", tones.VALIDATE_INPUTS(True, "Gone"))
        with self.assertRaisesRegex(RuntimeError, "pick 'latest'"):
            tones().make(True, 1.0, 1.0, "Gone")

    def test_touch_up(self):
        node = self.nodes.SRUpscaleTouchUp
        sliders = [name for name in node.INPUT_TYPES()["required"] if name != "auto_levels"]
        self.assertEqual(["auto_levels"] + sliders, [f.name for f in dataclasses.fields(Touch)])
        nothing = dict.fromkeys(sliders, 0)
        self.assertIsNone(node().make(auto_levels=False, **nothing)[0])
        self.assertEqual(node().make(auto_levels=True, **nothing)[0], Touch(auto_levels=True))
        touch = node().make(auto_levels=False, **{**nothing, "warmth": -20})[0]
        self.assertEqual(touch, Touch(warmth=-20.0))
        self.upscale(torch.zeros(1, 2, 2, 3), touch_up=touch)
        self.assertIs(self.session.extras.touch, touch)

    def test_tiling(self):
        node = self.nodes.SRUpscale.INPUT_TYPES()
        self.assertEqual(node["optional"]["tiling"][0], ["Auto", "Area", "Fitted", "1024 grid"])
        for label, wanted in (("Auto", None), ("Area", "area"), ("Fitted", "fitted"), ("1024 grid", "grid1024")):
            self.upscale(torch.zeros(1, 2, 2, 3), tiling=label)
            self.assertEqual(self.session.tiling, wanted)
        self.upscale(torch.zeros(1, 2, 2, 3), tile_overlap=0.5)
        self.assertEqual(self.session.extras.overlap, 0.5)

    def test_saved_workflows(self):
        # Widget values are saved by their place: these inputs were there first, and all others come after them.
        def widgets(cls):
            inputs = cls.INPUT_TYPES()
            return [name for name, spec in {**inputs["required"], **inputs.get("optional", {})}.items()
                    if isinstance(spec[0], list) or spec[0] in ("INT", "FLOAT", "STRING", "BOOLEAN")]

        earlier = {
            "SRUpscaleModelLoader": ["model", "vae", "gpus", "attention", "vae_precision", "keep_loaded",
                                     "free_comfy_vram"],
            "SRUpscale": ["scale", "creativity", "fidelity", "sharpen", "sharpen_method", "color_fix", "tiling",
                          "tile_overlap", "resize_back", "skin_tones", "small_face_fix", "red_eye_removal"],
            "SRUpscaleRecoverTones": ["enabled", "highlights", "shadows", "adapter"],
            "SRUpscaleRestoreColors": ["mode", "color_model", "keep_tone"],
            "SRUpscaleResizeBefore": ["mode", "width", "height", "fit", "when"],
            "SRUpscaleSave": ["filename_prefix", "save_automatically", "format", "jpeg_quality", "files_in_parallel"]}
        for name, first in earlier.items():
            cls = self.package.NODE_CLASS_MAPPINGS[name]
            self.assertEqual(widgets(cls)[:len(first)], first, name)
            self.assertLessEqual(set(cls.INPUT_TYPES()["required"]) - {"model", "image", "images"}, set(first), name)
        self.upscale(torch.zeros(1, 2, 2, 3))  # and without the new ones all is as before
        self.assertIsNone(self.session.tiling)
        self.assertEqual(self.session.extras, Extras())
        self.assertEqual((self.eyes, self.resized), ([], []))

    def test_resize(self):
        node = self.nodes.SRUpscaleResizeBefore()
        self.assertIsNone(node.make("None", 1024, 1024, "Proportional", "Only if larger")[0])
        resize = node.make("Longest side", 3, 2, "Crop", "Only if smaller")[0]
        self.assertEqual((resize.mode, resize.fit, resize.condition), ("longest", "crop", "only_if_smaller"))
        out = self.upscale(torch.zeros(1, 4, 5, 3), resize=resize)
        settings = ("longest", 3, 2, "crop", "only_if_smaller")
        self.assertEqual(self.pre_calls, [settings, settings + ("exact",)])
        self.assertEqual(tuple(out.shape), (1, 4, 6, 3))
        self.assertEqual(self.resized, [])

    def test_resize_back(self):
        out = self.upscale(torch.zeros(2, 4, 5, 3), resize_back=True)
        self.assertEqual(self.resized, [(np.uint8, 5, 4)] * 2)
        self.assertEqual(tuple(out.shape), (2, 4, 5, 3))
        self.assertAlmostEqual(out[1, 0, 0, 0].item(), 0.2, places=6)
        with mock.patch.object(self.session, "upscale", lambda *a, **k: np.full((8, 10, 3), 100.9 / 255, np.float32)):
            self.upscale(torch.zeros(1, 4, 5, 3), output_size="Same as original")  # another name for the same
        self.assertEqual(self.first_value, 100)  # the fraction is cut off, as in the app
        self.resized.pop()
        self.upscale(torch.zeros(1, 4, 5, 3), resize_back=True, scale="1x")  # it has the size already
        self.assertEqual(len(self.resized), 2)
        resize = self.nodes.SRUpscaleResizeBefore().make("Width and height", 3, 2, "Crop", "Always")[0]
        out = self.upscale(torch.zeros(1, 4, 5, 3), resize_back=True, resize=resize)
        self.assertEqual(tuple(out.shape), (1, 3, 5, 3))  # to what the crop shows of the original

    def test_red_eyes(self):
        resize = self.nodes.SRUpscaleResizeBefore().make("Longest side", 3, 2, "Crop", "Always")[0]
        self.upscale(torch.zeros(2, 4, 5, 3), red_eye_removal=True, resize=resize)
        self.assertEqual(self.eyes, [(("net", str(self.app)), (4, 5, 3))] * 2)  # before the resize
        self.assertTrue((self.session.calls[0]["rgb8"] == 7).all())

    def test_faces_and_16x(self):
        photo = torch.zeros(1, 2, 3, 3)
        out = self.upscale(photo, small_face_fix=True, skin_tones="Medium")
        self.assertEqual(tuple(out.shape), (1, 4, 6, 3))
        self.assertEqual(self.session.extras, Extras(skin="medium", small_faces=True))
        out = self.upscale(photo, scale="16x", small_face_fix=True)
        self.assertEqual(tuple(out.shape), (1, 32, 48, 3))
        self.assertEqual((self.session.calls[-1]["scale"], self.session.extras), (4, Extras(small_faces=True, twice=True)))
        out = self.upscale(photo, scale="16x", output_size="Width", output_pixels=24)
        self.assertEqual(tuple(out.shape), (1, 16, 24, 3))

    def test_output_size(self):
        photo = torch.zeros(1, 40, 60, 3)
        for label, pixels, wanted in (("Longest side", 90, (90, 60)), ("Shortest side", 60, (90, 60)),
                                      ("Width", 30, (30, 20)), ("Height", 30, (45, 30)), ("Area", 98, (120, 80)),
                                      ("Longest side", 500, (120, 80)), ("As upscaled", 30, (120, 80))):
            self.resized.clear()
            out = self.upscale(photo, output_size=label, output_pixels=pixels)
            self.assertEqual((out.shape[2], out.shape[1]), wanted, label)
            self.assertEqual(self.resized, [(np.uint8, *wanted)] if wanted != (120, 80) else [], label)
        self.assertEqual(self.session.extras, Extras())
        # With Resize Before the size is still that of the result.
        resize = self.nodes.SRUpscaleResizeBefore().make("Longest side", 30, 1, "Proportional", "Always")[0]
        out = self.upscale(photo, resize=resize, output_size="Longest side", output_pixels=45)
        self.assertEqual((out.shape[2], self.session.calls[-1]["rgb8"].shape[1]), (45, 30))

    def test_auto_scale(self):
        photo = torch.zeros(2, 40, 60, 3)
        for pixels, factor, width in ((50, 1, 50), (60, 1, 60), (61, 2, 61), (121, 4, 121), (999, 4, 240)):
            out = self.upscale(photo, scale="Auto", output_size="Longest side", output_pixels=pixels, small_face_fix=True)
            self.assertEqual((self.session.calls[-1]["scale"], out.shape[2]), (factor, width))
            self.assertEqual(self.session.extras.small_faces, factor > 1)  # at 1x it does nothing
        self.session.scales = 1, 2  # of a model made for these only
        self.assertEqual(self.upscale(photo, scale="Auto", output_size="Width", output_pixels=999).shape[2], 120)
        for size in ("As upscaled", "Same as original"):
            with self.assertRaisesRegex(RuntimeError, "output_size has to say"):
                self.upscale(photo, scale="Auto", output_size=size)

    def test_true_size(self):
        photo, sizes = torch.zeros(1, 40, 60, 3), self.nodes.sizes
        with mock.patch.object(sizes, "measure_true_size", return_value=sizes.Measure(500, 0.25)) as measure:
            out = self.upscale(photo, true_size=True, small_face_fix=True)
            self.assertEqual(tuple(out.shape), (1, 80, 120, 3))
            call = self.session.calls[-1]
            self.assertEqual((call["scale"], call["rgb8"].shape, call["exact"].dtype), (4, (10, 15, 3), np.uint8))
            self.assertEqual(self.resized, [(np.uint8, 15, 10), (np.uint8, 15, 10, "exact")])
            plan = sizes.TrueSize((60, 40), (15, 10), 2, (120, 80))
            self.assertEqual(call["extras"], Extras(small_faces=True, sized=plan))
            self.assertEqual(self.upscale(photo, true_size=True, scale="1x", small_face_fix=True).shape[2], 60)
            self.assertEqual((self.session.calls[-1]["scale"], self.session.extras.small_faces), (4, True))
            out = self.upscale(photo, true_size=True, scale="Auto", output_size="Longest side", output_pixels=100)
            self.assertEqual(tuple(out.shape), (1, 67, 100, 3))
            self.assertEqual(measure.call_count, 3)
            self.upscale(photo, true_size=True, shrink_to=50)  # by hand nothing is measured
            self.assertEqual(self.session.extras.sized.input, (30, 20))
            self.upscale(photo, true_size=True, shrink_to=1, scale="1x")  # 5 is the least
            self.assertEqual(self.session.extras.sized.input, (3, 2))
            self.upscale(photo, true_size=True, shrink_to=100)
            self.assertEqual(self.session.extras, Extras())
            self.assertEqual(measure.call_count, 3)
        with mock.patch.object(sizes, "measure_true_size", return_value=sizes.Measure(500, 0.9)):  # sharp already
            self.upscale(photo, true_size=True)
        self.assertEqual((self.session.calls[-1]["scale"], self.session.extras), (2, Extras()))

    def test_true_size_of_a_batch(self):
        sizes = self.nodes.sizes
        found = [sizes.Measure(500, 0.9), sizes.Measure(500, 0.23), sizes.Measure()]
        with mock.patch.object(sizes, "measure_true_size", side_effect=found):
            out = self.upscale(torch.zeros(3, 40, 40, 3), true_size=True, scale="4x", red_eye_removal=True)
        self.assertEqual([c["extras"].sized is not None for c in self.session.calls], [False, True, False])
        self.assertEqual(tuple(out.shape), (3, 144, 144, 3))  # 9 pixels are left of the second; the others follow
        self.assertEqual(len(self.eyes), 3)
        self.assertEqual(self.progress[-1], (3000, 3000))

    def test_ultra(self):
        photo, sizes = torch.zeros(1, 40, 60, 3), self.nodes.sizes
        for label, factor, shrink in (("1x", 1, 8), ("2x", 2, 4), ("4x", 4, 2)):
            out = self.upscale(photo, scale=label, ultra_upscale=True, small_face_fix=True)  # it draws them by itself
            result = 60 * factor, 40 * factor
            self.assertEqual((out.shape[2], out.shape[1]), result)
            self.assertEqual((self.session.calls[-1]["scale"], self.session.extras),
                             (4, Extras(ultra=sizes.Ultra(result, shrink))))
        with mock.patch.object(sizes, "measure_true_size", return_value=sizes.Measure(500, 0.25)):
            out = self.upscale(photo, true_size=True, ultra_upscale=True, output_size="Width", output_pixels=100)
        self.assertEqual(tuple(out.shape), (1, 67, 100, 3))
        self.assertEqual((self.session.extras.sized.made, self.session.extras.ultra.result), ((240, 160), (120, 80)))

    def test_what_does_not_go_together(self):
        self.session.log.clear()
        hd, full, resize = "HD (1280x720)", "Full HD (1920x1080)", self.nodes.Resize("longest", 1, 1, "crop", "always")
        for changes, message in (
                (dict(scale="1x", small_face_fix=True), "at 2x, 4x and 16x"),
                (dict(scale=hd, resize_back=True), "Resize back is not possible"),
                (dict(scale=hd, output_size="Width"), "Output size is not possible"),
                (dict(scale=hd, true_size=True), "True size is not possible"),
                (dict(scale=full, ultra_upscale=True), "Ultra upscale is not possible"),
                (dict(scale=full, small_face_fix=True), "Small face fix is not possible"),
                (dict(scale="16x", true_size=True), "True size is not possible with 16x. Choose 1x, 2x, 4x or Auto"),
                (dict(scale="16x", ultra_upscale=True), "Ultra upscale is not possible with 16x"),
                (dict(true_size=True, resize=resize), "disconnect resize"),
                (dict(resize_back=True, output_size="Area"), "both set the size of the result")):
            with self.assertRaisesRegex(RuntimeError, message):
                self.upscale(torch.zeros(1, 2, 2, 3), **changes)
        self.assertEqual(self.session.log, [])  # told before ComfyUI's models are unloaded

    # workflows of 0.2.0, which had passes

    def test_passes_in_a_prompt(self):
        photo = torch.zeros(1, 2, 2, 3)

        def prompt(**inputs):
            return dict(unique_id="7", prompt={"7": {"class_type": "SRUpscale", "inputs": inputs}, "8": {}})

        for changes in (prompt(passes=3, scale="2x"), dict(passes=3)):  # the second: linked to another node
            with self.assertRaisesRegex(RuntimeError, "asks for 3 passes"):
                self.upscale(photo, **changes)
        for changes in (prompt(passes=1), prompt(passes=["8", 0]), prompt(), dict(unique_id="9", prompt={}),
                        dict(passes=1, resize_between_passes=True)):
            self.assertEqual(self.upscale(photo, **changes).shape[1], 4)
        self.assertEqual(self.session.extras, Extras())

    @unittest.skipUnless(shutil.which("node"), "node not found")
    def test_passes_in_the_browser(self):
        self.assertEqual(self.package.WEB_DIRECTORY, "./web")
        script = (ROOT / "web" / "passes.js").read_text(encoding="utf-8")
        load = 'import { app } from "../../scripts/app.js";'
        self.assertIn(load, script)
        script = script.replace(load, """
            let extension, toasts = [];
            const app = {registerExtension: (e) => { extension = e; },
                         extensionManager: {toast: {add: (t) => toasts.push(t)}}};""") + """
            class Node { configure(info) { this.info = info; return "kept"; } }
            class Other { configure(info) { this.info = info; } }
            const before = Other.prototype.configure;
            extension.beforeRegisterNodeDef(Node, {name: "SRUpscale"});
            extension.beforeRegisterNodeDef(Other, {name: "SRUpscaleSave"});
            const out = JSON.parse(process.argv[2]).map((info) => {
                const node = new Node();
                toasts = [];
                return {returned: node.configure(info), info: node.info, told: toasts.map((t) => t.severity + t.detail)};
            });
            console.log(JSON.stringify({out, other: Other.prototype.configure === before}));"""
        first = ["2x", 4, 0.0, 0.2, "Edge-aware (bilateral)", "None", "Auto", 0.0]
        last, new = [True, "Low", True, False], ["As upscaled", 1920, False, 0, False]
        socket = [{"name": n, "link": link} for n, link in (("image", 3), ("passes", None), ("resize_between_passes", None))]
        cases = [dict(widgets_values=first + [2, True] + last, inputs=socket),
                 dict(widgets_values=first + [1, False] + last),
                 dict(widgets_values=first + last + new, inputs=socket[:1]),  # of today
                 dict(widgets_values=first[:7]),  # of 0.1.0
                 dict(widgets_values={"scale": "2x", "passes": 3, "resize_between_passes": False}),
                 dict(widgets_values=first + [2, True] + last, inputs=[{"name": "passes", "link": 5}]),
                 {}]
        path = self.tmp / "passes.mjs"
        path.write_text(script, encoding="utf-8")
        run = subprocess.run(["node", str(path), json.dumps(cases)], capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stderr), (0, ""))
        got = json.loads(run.stdout)
        self.assertTrue(got["other"])
        out = got["out"]
        self.assertEqual({o["returned"] for o in out}, {"kept"})
        self.assertEqual([o["info"].get("widgets_values") for o in out],
                         [first + last, first + last, first + last + new, first[:7], {"scale": "2x"}, first + last, None])
        self.assertEqual([i["name"] for i in out[0]["info"]["inputs"]], ["image"])
        self.assertEqual([i["name"] for i in out[5]["info"]["inputs"]], ["passes"])  # the node tells it, see above
        self.assertEqual([len(o["told"]) for o in out], [1, 0, 0, 0, 1, 1, 0])
        self.assertIn("used 2 passes", out[0]["told"][0])
        self.assertIn("used 3 passes", out[4]["told"][0])

    # upscale

    def test_batch(self):
        image = torch.zeros(3, 4, 5, 4)
        image[..., 0] = 0.5 / 255 + 1e-6  # rounds up to 1
        image[1, ..., 1] = 1.0
        out = self.upscale(image, sharpen_method="Wavelet / multiscale", color_fix="AdaIN", fidelity=0.5)
        self.assertEqual(tuple(out.shape), (3, 8, 10, 3))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out[1, 0, 0, 1].item(), 1.0)
        call = self.session.calls[0]
        self.assertEqual(call["rgb8"].shape, (4, 5, 3))
        self.assertEqual(call["rgb8"][0, 0, 0], 1)
        self.assertEqual(call["post"], Post(0.5, 0.2, "wavelet", "adain"))
        self.assertEqual((call["scale"], call["timestep"], call["tones"], call["colors"]), (2, None, None, None))
        self.assertEqual(self.pre_calls, [])
        self.assertEqual(self.progress[-1], (3000, 3000))
        self.assertEqual(self.progress, sorted(self.progress))
        self.assertEqual(self.session.begun, 1)  # once for the batch
        self.assertEqual(self.session.log[:3], ["unload", "empty_cache", "ensure"])
        self.assertNotIn("eject", self.session.log)

    def test_scales(self):
        for label, factor in (("1x", 1), ("2x", 2), ("4x", 4), ("16x", 16)):
            out = self.upscale(torch.zeros(1, 2, 3, 3), scale=label)
            self.assertEqual(tuple(out.shape), (1, 2 * factor, 3 * factor, 3))

    def test_keep_loaded_off_and_no_freeing(self):
        self.upscale(torch.zeros(2, 2, 2, 3), model=self.model(keep_loaded=False, free_comfy_vram=False))
        self.assertEqual(self.session.log, ["ensure", "upscale", "ensure", "upscale", "eject"])

    def test_video_resampled(self):
        out = self.upscale(torch.zeros(2, 4, 6, 3), scale="Full HD (1920x1080)", creativity=7)
        self.assertEqual(tuple(out.shape), (2, 12, 18, 3))
        call = self.session.calls[0]
        self.assertEqual((call["scale"], call["timestep"]), (1, 0.123))
        self.assertEqual(self.timestep_args, (3.0, 7, [0.1] * 9, [0.2] * 9, [0.4] * 9, [0.1, 0.2]))
        self.assertLess(self.session.log.index("ensure"), self.session.log.index("upscale"))

    def test_video_exact_scale(self):
        out = self.upscale(torch.zeros(1, 4, 6, 3), scale="HD (1280x720)")
        self.assertEqual(tuple(out.shape), (1, 8, 12, 3))
        self.assertIsNone(self.session.calls[0]["timestep"])

    def test_cancel_by_user(self):
        def upscale(*args, **kwargs):
            self.interrupted = True
            raise Cancelled("cancelled")

        self.session.upscale = upscale
        with self.assertRaises(Interrupted):
            self.upscale(torch.zeros(1, 2, 2, 3), model=self.model(keep_loaded=False))
        self.assertEqual(self.session.log[-1], "eject")

    def test_cancel_not_by_user(self):
        self.session.cancel = True
        with self.assertRaises(Cancelled):
            self.upscale(torch.zeros(1, 2, 2, 3))

    def test_interrupt_between_frames(self):
        self.interrupted = True
        with self.assertRaises(Interrupted):
            self.upscale(torch.zeros(1, 2, 2, 3))
        self.assertEqual(self.session.calls, [])

    # save

    def test_save_formats(self):
        images = torch.full((3, 4, 5, 3), 0.999)
        for label, ext, kind in (("PNG", "png", "PNG"), ("JPEG", "jpg", "JPEG"), ("WebP (lossless)", "webp", "WEBP")):
            result = self.save(images, format=label, filename_prefix=f"sub/{ext}")
            self.assertIs(result["result"][0], images)
            files = result["ui"]["images"]
            self.assertEqual([f["filename"] for f in files], [f"{ext}_{n:05}_.{ext}" for n in (1, 2, 3)])
            self.assertEqual({(f["type"], f["subfolder"]) for f in files}, {("output", "sub")})
            with Image.open(self.tmp / "output" / "sub" / files[0]["filename"]) as picture:
                self.assertEqual((picture.format, picture.size), (kind, (5, 4)))
                if ext != "jpg":
                    self.assertEqual(picture.getpixel((0, 0)), (254, 254, 254))  # truncated, not rounded
                if ext == "png":
                    self.assertEqual(json.loads(picture.text["workflow"]), {"a": 1})
                    self.assertEqual(json.loads(picture.text["prompt"]), {"1": {}})

    def test_webp_effort(self):
        with mock.patch.object(Image.Image, "save") as save:
            self.save(torch.zeros(1, 2, 2, 3), format="WebP (lossless)")
        self.assertEqual(save.call_args.kwargs, dict(lossless=True, quality=0, method=0))  # as the app

    def test_save_without_metadata(self):
        self.metadata_off = True
        name = self.save(torch.zeros(1, 2, 2, 3))["ui"]["images"][0]["filename"]
        with Image.open(self.tmp / "output" / name) as picture:
            self.assertEqual(picture.text, {})

    def test_save_off(self):
        files = self.save(torch.zeros(2, 2, 2, 3), save_automatically=False, format="JPEG")["ui"]["images"]
        self.assertEqual({f["type"] for f in files}, {"temp"})
        self.assertTrue(all(f["filename"].endswith(".png") for f in files))
        self.assertEqual(len(list((self.tmp / "temp").iterdir())), 2)
        self.assertFalse((self.tmp / "output").exists())

    def test_webp_too_large(self):
        with self.assertRaisesRegex(ValueError, "16383"):
            self.save(torch.zeros(1, 1, 16384, 3), format="WebP (lossless)")
        self.assertFalse((self.tmp / "output").exists())

    def test_writer_error_is_raised(self):
        with mock.patch.object(Image.Image, "save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.save(torch.zeros(2, 2, 2, 3))

    # example workflow

    def test_workflow(self):
        workflow = json.loads((ROOT / "workflows" / "sr_upscale_example.json").read_text(encoding="utf-8"))
        classes = self.package.NODE_CLASS_MAPPINGS
        by_id = {n["id"]: n for n in workflow["nodes"]}
        self.assertEqual({n["type"] for n in by_id.values()}, set(classes) | {"LoadImage"})
        self.assertEqual(workflow["last_node_id"], max(by_id))
        self.assertEqual(workflow["last_link_id"], max(link[0] for link in workflow["links"]))
        for link_id, source, source_slot, target, target_slot, kind in workflow["links"]:
            output = by_id[source]["outputs"][source_slot]
            socket = by_id[target]["inputs"][target_slot]
            self.assertIn(link_id, output["links"])
            self.assertEqual((socket["link"], socket["type"], output["type"]), (link_id, kind, kind))

        values = {}
        for node in by_id.values():
            if node["type"] not in classes:
                continue
            cls = classes[node["type"]]
            inputs = cls.INPUT_TYPES()
            specs = {**inputs["required"], **inputs.get("optional", {})}
            widgets = [(n, s) for n, s in specs.items()
                       if isinstance(s[0], list) or s[0] in ("INT", "FLOAT", "STRING", "BOOLEAN")]
            sockets = [n for n, s in specs.items() if (n, s) not in widgets]
            self.assertEqual([i["name"] for i in node["inputs"]], sockets, node["type"])
            self.assertEqual([o["type"] for o in node["outputs"]], list(cls.RETURN_TYPES))
            self.assertEqual(len(node["widgets_values"]), len(widgets), node["type"])
            for (name, spec), value in zip(widgets, node["widgets_values"]):
                values[name if node["type"] != "SRUpscaleResizeBefore" else f"resize_{name}"] = value
                if isinstance(spec[0], list):
                    if name != "model":  # the fake catalog has other model names
                        self.assertIn(value, spec[0], f"{node['type']}.{name}")
                else:
                    wanted = {"INT": int, "FLOAT": (int, float), "STRING": str, "BOOLEAN": bool}[spec[0]]
                    self.assertIsInstance(value, wanted, f"{node['type']}.{name}")
                    if "min" in spec[1]:
                        self.assertTrue(spec[1]["min"] <= value <= spec[1]["max"], name)
        expected = dict(scale="4x", creativity=8, fidelity=0.5, sharpen=0.05,
                        sharpen_method="Edge-aware (bilateral)", color_fix="Wavelet", mode="Always",
                        keep_tone=0.0, resize_mode="None", files_in_parallel=1, save_automatically=True,
                        resize_back=False, output_size="As upscaled", true_size=False, ultra_upscale=False, skin_tones="Off", small_face_fix=False, red_eye_removal=False,
                        auto_levels=False, warmth=0, recolor_strength=70, int8_path="fused")
        self.assertEqual({k: values[k] for k in expected}, expected)


if __name__ == "__main__":
    unittest.main()
