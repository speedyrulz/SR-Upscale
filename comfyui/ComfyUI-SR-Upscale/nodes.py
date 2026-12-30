"""The ComfyUI nodes: the SR Upscale app's options pane as node inputs.

ComfyUI's own modules (comfy, folder_paths) are imported inside functions, so this file also loads without ComfyUI.
"""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from . import api, catalog, engine, faces, ops

CATEGORY = "SR Upscale"
NOT_FOUND = ("SR Upscale app folder not found: write its path in sr_upscale_path.txt in this node's folder, "
             "or set SR_UPSCALE_DIR, then restart ComfyUI.")
NO_MODEL = "No model found: download one in the SR Upscale app."
NO_COLOR_MODEL = "No color model installed."

SCALES = ["1x", "2x", "4x", "16x", "HD (1280x720)", "Full HD (1920x1080)"]
VIDEO_MODES = {"HD (1280x720)": "hd", "Full HD (1920x1080)": "fullhd"}
SHARPEN_METHODS = {"Edge-aware (bilateral)": "bilateral", "Unsharp mask": "unsharp", "Deconvolution": "deconvolution",
                   "High pass": "highpass", "Wavelet / multiscale": "wavelet"}
COLOR_FIXES = {"None": "none", "Wavelet": "wavelet", "AdaIN": "adain"}
TILINGS = {"Auto": None, "Area": "area", "Fitted": "fitted", "1024 grid": "grid1024"}
SKIN_TONES = {"Off": "off", "Auto": "auto", "Low": "low", "Medium": "medium", "High": "high"}
TREAT_AS = {"Auto": "auto", "Black-and-white": "bw", "Color": "color"}
COLOR_GROUPS = {"restore-adapter": "Restore (Kandinsky)", "restore-fast": "Restore (fast)",
                "colorize-adapter": "Colorize (Kandinsky)", "colorize-fast": "Colorize (fast)",
                "paint-signal": "Colors", "paint-style": "Styles"}
# The groups an engine without the earlier color methods does not run.
OLD_COLOR_GROUPS = "restore-adapter", "colorize-adapter", "colorize-fast"
RESIZE_MODES = {"None": "none", "Width": "width", "Height": "height", "Width and height": "width_height",
                "Longest side": "longest", "Shortest side": "shortest"}
RESIZE_FITS = {"Proportional": "proportional", "Stretch": "stretch", "Crop": "crop"}
RESIZE_CONDITIONS = {"Always": "always", "Only if larger": "only_if_larger", "Only if smaller": "only_if_smaller"}
FORMATS = {"PNG": "png", "JPEG": "jpg", "WebP (lossless)": "webp"}
WEBP_MAX_SIDE = 16383


@dataclass
class Model:
    """What SRUP_MODEL carries. Nothing is loaded until the first upscale."""
    config: object
    free_comfy_vram: bool


@dataclass
class Resize:
    mode: str
    width: int
    height: int
    fit: str
    condition: str


def _require_app():
    app = catalog.find_app_folder()
    if app is None:
        raise RuntimeError(NOT_FOUND)
    problem = catalog.engine_problem(app)
    if problem:
        raise RuntimeError(problem)
    return app


def _extra(kind):
    try:
        import folder_paths
        return list(folder_paths.get_folder_paths(kind))
    except (ImportError, KeyError):
        return []


def _models(app):
    return catalog.list_models(app, _extra("diffusion_models"))


def _vaes(app):
    return catalog.list_vaes(app, _extra("vae"))


def _ini_model(app, models):
    """The label of the model the app itself has selected."""
    wanted = catalog.settings(app).get("model")
    if wanted:
        key = os.path.normcase(os.path.normpath(os.path.join(str(app), wanted)))  # may be relative to the app
        for label, path in models.items():
            if os.path.normcase(os.path.normpath(str(path))) == key:
                return label
    return None


def _color_choices():
    """Combo label -> ColorEntry, grouped as the app's Color model list."""
    app = catalog.find_app_folder()
    if app is None:
        return {}
    entries = catalog.list_colors(app)
    return {f"{group}: {e.name} ({e.id})": e
            for kind, group in COLOR_GROUPS.items() for e in entries if e.kind == kind}


def _color_missing(label):
    """Why this color model is not in the list."""
    app = catalog.find_app_folder()
    old = any(str(label).startswith(COLOR_GROUPS[kind] + ":") for kind in OLD_COLOR_GROUPS)
    if old and not catalog.old_color_methods(app):
        return (f"Color model '{label}' is one of the earlier color methods, which this SR Upscale does not have. "
                f"Pick a '{COLOR_GROUPS['restore-fast']}' model, or color the picture in the SR Upscale app.")
    return f"Color model '{label}' is not installed. Pick one from the list."


def _tone_missing(name):
    """Why this tone adapter is not in the list."""
    message = f"Tone adapter '{name}' is not installed."
    if not catalog.old_color_methods(catalog.find_app_folder()):
        message += " This SR Upscale runs tone signals only, not the earlier adapters: pick 'latest'."
    return message


def _tone_choices():
    app = catalog.find_app_folder()
    if app is None:
        return {}
    choices = {}
    for e in catalog.list_colors(app):
        if e.kind == "tone-adapter":
            choices[e.name if e.name not in choices else f"{e.name} ({e.id})"] = e
    return choices


class SRUpscaleModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        app = catalog.find_app_folder()
        model_opts = {"tooltip": "The upscaler model, as downloaded in the SR Upscale app."}
        if app is None:
            models, vaes = [NOT_FOUND], [NOT_FOUND]
        else:
            found = _models(app)
            models = list(found) or [catalog.engine_problem(app) or NO_MODEL]
            default = _ini_model(app, found)
            if default:
                model_opts["default"] = default
            vaes = ["auto"] + list(_vaes(app))
        return {"required": {
            "model": (models, model_opts),
            "vae": (vaes, {"tooltip": "auto picks the official VAE. TAEF1 is the app's Fast VAE."}),
            "gpus": ("STRING", {"default": "0", "tooltip": "GPU numbers: 0, or 0,1 or all to share the tiles. "
                                "More than one needs ComfyUI started with --cuda-device all."}),
            "attention": (["flash2", "mea", "int8"], {"default": "flash2",
                          "tooltip": "flash2 is the default. int8 is faster and slightly less exact."}),
            "vae_precision": (["fp16", "bf16"], {"default": "fp16", "tooltip": "fp16 is faster."}),
            "keep_loaded": ("BOOLEAN", {"default": True, "tooltip": "Off: unload the model after each upscale."}),
            "free_comfy_vram": ("BOOLEAN", {"default": True,
                                "tooltip": "Unload ComfyUI's own models before upscaling."}),
        }, "optional": {
            # New inputs come last in every node: a saved workflow keeps its values by their place.
            "int8_path": (["fused", "dequantized"], {"default": "fused",
                          "tooltip": "INT8 models only. fused is faster; dequantized is the older way."}),
            "overlap_tile_stages": ("BOOLEAN", {"default": True, "tooltip": "Encodes and decodes the neighbouring tiles "
                                    "while the model works on one. Same result, 0.3 GB more graphics memory."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, model=None, vae=None):
        # Replaces ComfyUI's "value not in list" for these two with a message that says what to do.
        app = catalog.find_app_folder()
        if app is None:
            return NOT_FOUND
        problem = catalog.engine_problem(app)
        if problem:
            return problem
        models = _models(app)
        if model is not None and model not in models:
            return NO_MODEL if not models else f"SR Upscale model '{model}' was not found. Pick one from the list."
        if vae not in (None, "auto") and vae not in _vaes(app):
            return f"SR Upscale VAE '{vae}' was not found. Pick one from the list."
        return True

    RETURN_TYPES = ("SRUP_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, model, vae, gpus, attention, vae_precision, keep_loaded, free_comfy_vram, int8_path="fused",
             overlap_tile_stages=True):
        app = _require_app()
        models, vaes = _models(app), _vaes(app)
        if model not in models:
            raise RuntimeError(NO_MODEL if not models else f"SR Upscale model '{model}' was not found.")
        if vae == "auto":
            vae_path = catalog.auto_vae(app, _extra("vae"))
        elif vae in vaes:
            vae_path = vaes[vae]
        else:
            raise RuntimeError(f"SR Upscale VAE '{vae}' was not found.")
        try:
            official = str(catalog.auto_vae(app, _extra("vae")))  # adapters need it when the VAE is TAEF1
        except api.SRUpError:
            official = None
        dll = api.load(str(app / "res" / "srupengine.dll"))
        config = engine.ModelConfig(
            app=str(app), transformer=str(models[model]), vae=str(vae_path), official_vae=official,
            devices=engine.parse_devices(dll, gpus), attention=attention, vae_precision=vae_precision,
            keep_loaded=keep_loaded, int8_path=int8_path, tile_pipeline=overlap_tile_stages)
        return (Model(config, free_comfy_vram),)


class SRUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SRUP_MODEL", {"tooltip": "From SR Upscale: Model."}),
                "image": ("IMAGE", {"tooltip": "Picture or video frames. Alpha is dropped."}),
                "scale": (SCALES, {"default": "2x",
                          "tooltip": "1x restores detail at the same size. 16x is 4x, then 4x again: it needs much time "
                                     "and memory. HD and Full HD are for video frames; to match the app's videos, set "
                                     "sharpen to 0 and leave the rest off."}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "step": 1, "display": "slider",
                               "tooltip": "How much new detail the model adds. High values also sharpen noise."}),
                "fidelity": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                             "tooltip": "Blends in the enlarged original: 0 upscale only, 1 original only."}),
                "sharpen": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 2.0, "step": 0.05,
                            "tooltip": "Sharpening strength. 0 is off."}),
                "sharpen_method": (list(SHARPEN_METHODS), {"tooltip": "How to sharpen."}),
                "color_fix": (list(COLOR_FIXES), {"tooltip": "Pulls the result's colors toward the original's."}),
            },
            "optional": {
                "tones": ("SRUP_TONES", {"tooltip": "From SR Upscale: Recover Tones."}),
                "colors": ("SRUP_COLORS", {"tooltip": "From SR Upscale: Restore Colors."}),
                "resize": ("SRUP_RESIZE", {"tooltip": "From SR Upscale: Resize Before."}),
                # New inputs come last: a saved workflow keeps its values by their place.
                "tiling": (list(TILINGS), {"default": "Auto",
                           "tooltip": "How the picture is cut into tiles. Auto: the app's default tiles; with Flash, the "
                                      "whole picture in one pass where the card has the memory. Area: needs engine 11 or "
                                      "later. Fitted: the tiles of earlier engines. 1024 grid: square tiles."}),
                "tile_overlap": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.75, "step": 0.05,
                                 "tooltip": "How far tiles reach over each other. 0: the app's default."}),
                "passes": ("INT", {"default": 1, "min": 1, "max": engine.PASSES_MAX, "step": 1,
                           "tooltip": "Upscales the picture this many times, each time from the result before. 2x with 2 "
                                      "passes makes 4x. Not with 16x, HD and Full HD."}),
                "resize_between_passes": ("BOOLEAN", {"default": False,
                                          "tooltip": "Shrinks each pass's result to the size the first pass started from "
                                                     "before it is upscaled again. The last result keeps its size."}),
                "resize_back": ("BOOLEAN", {"default": False,
                                "tooltip": "Gives the finished result the size of the picture that came in. Not with HD "
                                           "and Full HD."}),
                "skin_tones": (list(SKIN_TONES), {"default": "Off", "tooltip": "Reduces oversaturated skin colors. Auto: "
                               "only where needed. In the app this is on Auto."}),
                "small_face_fix": ("BOOLEAN", {"default": False,
                                   "tooltip": "Finds faces too small to come out well and draws them again, larger. A "
                                              "rebuilt face is a guess. At 2x only, with the 4B model. In the app this "
                                              "is on."}),
                "red_eye_removal": ("BOOLEAN", {"default": False,
                                    "tooltip": "Makes pupils that the flash has turned red dark again, before the "
                                               "upscale. Only in faces."}),
                "touch_up": ("SRUP_TOUCH", {"tooltip": "From SR Upscale: Touch-up."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = CATEGORY

    def upscale(self, model, image, scale, creativity, fidelity, sharpen, sharpen_method, color_fix,
                tones=None, colors=None, resize=None, tiling="Auto", tile_overlap=0.0, passes=1,
                resize_between_passes=False, resize_back=False, skin_tones="Off", small_face_fix=False,
                red_eye_removal=False, touch_up=None):
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        if scale in VIDEO_MODES:
            for used, name in ((passes > 1, "More than one pass"), (resize_back, "Resize back"),
                               (small_face_fix, "Small face fix")):
                if used:
                    raise RuntimeError(f"{name} is not possible with {scale}. Choose 1x, 2x, 4x or 16x, or turn it off.")
        twice = scale == "16x"
        if twice and passes > 1:
            raise RuntimeError("16x is two passes already: set passes to 1, or choose another scale.")
        if small_face_fix and scale != "2x":
            raise RuntimeError("Small face fix works at 2x only: turn it off, or choose 2x.")
        extras = engine.Extras(touch=touch_up, skin=SKIN_TONES[skin_tones], small_faces=small_face_fix, twice=twice,
                               passes=passes, passes_resize=resize_between_passes, overlap=tile_overlap)
        post = engine.Post(fidelity=fidelity, sharpen=sharpen, sharpen_method=SHARPEN_METHODS[sharpen_method],
                           color_fix=COLOR_FIXES[color_fix])
        session, config = engine.SESSION, model.config
        count = image.shape[0]
        progress, shown = ProgressBar(count * 1000), 0
        output = None

        def show(value):
            # How much there is to do may turn out only later; the bar still never goes back.
            nonlocal shown
            shown = max(shown, value)
            progress.update_absolute(shown)

        eyes = engine.face_net(config.app) if red_eye_removal else None
        session.begin()
        if model.free_comfy_vram:
            mm.unload_all_models()
            mm.soft_empty_cache()
        try:
            for i in range(count):
                mm.throw_exception_if_processing_interrupted()
                frame = image[i, ..., :3].cpu().numpy()
                rgb8 = np.ascontiguousarray(np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8))
                original = rgb8.shape[1], rgb8.shape[0]
                if eyes is not None:  # before all else
                    rgb8 = faces.remove_red_eyes(eyes, rgb8, check=mm.throw_exception_if_processing_interrupted)
                if resize is not None:
                    original = ops.original_size(*original, resize.mode, resize.width, resize.height, resize.fit,
                                                 resize.condition)
                    rgb8 = ops.pre_resize(rgb8, resize.mode, resize.width, resize.height, resize.fit,
                                          resize.condition)
                session.ensure(config, interrupted=mm.processing_interrupted)  # no-op when loaded
                timestep = None
                if scale in VIDEO_MODES:
                    height, width = rgb8.shape[:2]
                    factor, w, h, ratio = ops.video_plan(width, height, VIDEO_MODES[scale])
                    if factor == 1:
                        rgb8 = ops.resample_bicubic(rgb8, w, h)
                        table = session.timesteps()
                        timestep = ops.video_timestep(ratio, creativity, table["x1"], table["x2"], table["x4"],
                                                      table["baked"])
                else:
                    factor = 4 if twice else int(scale[0])

                def step(done, total, i=i):
                    show(i * 1000 + min(done, total) * 1000 // max(total, 1))

                result = session.upscale(rgb8, factor, creativity, timestep, post, tones, colors, step=step,
                                         interrupted=mm.processing_interrupted, tiling=TILINGS[tiling], extras=extras)
                if resize_back and original != (result.shape[1], result.shape[0]):
                    # The fractions are cut off, not rounded, as in the app.
                    result = ops.resize_to(np.clip(result * 255.0, 0, 255).astype(np.uint8), *original)
                    result = result.astype(np.float32) / 255.0
                if output is None:  # one allocation for the whole batch: video batches are large
                    output = torch.empty((count,) + result.shape, dtype=torch.float32)
                output[i] = torch.from_numpy(np.ascontiguousarray(result, dtype=np.float32))
                show((i + 1) * 1000)
        except api.Cancelled:
            mm.throw_exception_if_processing_interrupted()
            raise
        finally:
            if not config.keep_loaded:
                session.eject()
        return (output,)


class SRUpscaleRecoverTones:
    @classmethod
    def INPUT_TYPES(cls):
        strength = {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}
        return {"required": {
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off: tones are left as they are."}),
            "highlights": ("FLOAT", {**strength, "tooltip": "Highlight recovery: 0 off, 1 as generated."}),
            "shadows": ("FLOAT", {**strength, "tooltip": "Shadow recovery: 0 off, 1 as generated."}),
            "adapter": (["latest"] + list(_tone_choices()),
                        {"tooltip": "Tone adapter. Download it in the app. Needs the 4B model."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, enabled=True, adapter=None):
        # A switched-off node must not fail because its adapter is not installed.
        if enabled and adapter not in (None, "latest") and adapter not in _tone_choices():
            return _tone_missing(adapter)
        return True

    @classmethod
    def IS_CHANGED(cls, enabled=True, highlights=1.0, shadows=1.0, adapter=None):
        # "latest" may name a newer file after a download, with the inputs unchanged.
        if not enabled or adapter != "latest":
            return ""
        entry = catalog.latest_tone(list(_tone_choices().values()))
        return str(entry.path) if entry else ""

    RETURN_TYPES = ("SRUP_TONES",)
    RETURN_NAMES = ("tones",)
    FUNCTION = "make"
    CATEGORY = CATEGORY

    def make(self, enabled, highlights, shadows, adapter):
        if not enabled or (highlights <= 0 and shadows <= 0):
            return (None,)
        app = _require_app()
        if adapter == "latest":
            entry = catalog.latest_tone(catalog.list_colors(app))
        else:
            entry = _tone_choices().get(adapter)
        if entry is None:
            if adapter != "latest":
                raise RuntimeError(_tone_missing(adapter))
            raise RuntimeError("No tone adapter installed. In the SR Upscale app: Settings > Models > "
                               "Choose adapters.")
        return (engine.Tones(adapter=str(entry.path), highlights=highlights, shadows=shadows),)


class SRUpscaleRestoreColors:
    @classmethod
    def INPUT_TYPES(cls):
        app = catalog.find_app_folder()
        choices = list(_color_choices())
        options = {"tooltip": "Restore faded colors, or colorize black-and-white. Colors and Styles do both, before the "
                              "upscale. All but the fast ones need the 4B model."}
        if app is None:
            choices = [NOT_FOUND]
        elif not choices:
            choices = [NO_COLOR_MODEL]
        else:
            fast = [c for c in choices if c.startswith(COLOR_GROUPS["restore-fast"] + ":")]
            options["default"] = (fast or choices)[0]
        return {"required": {
            "mode": (["Auto", "Always", "Never"], {"default": "Auto",
                     "tooltip": "Auto: only pictures that need it. Always: every picture."}),
            "color_model": (choices, options),
            "keep_tone": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                          "tooltip": "Keeps some of the original tint, such as a sunset. Not with Colors and Styles."}),
        }, "optional": {
            # New inputs come last: a saved workflow keeps its values by their place.
            "treat_as": (list(TREAT_AS), {"default": "Auto",
                         "tooltip": "Colors and Styles: how the model gets the photo. Black-and-white: without its colors "
                                    "and toning. Color: with them. Auto picks one of the two for each photo."}),
            "contrast": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                         "tooltip": "Colors and Styles: 0 original contrast, 1 full contrast suggested by the model."}),
            "film_grain": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                           "tooltip": "Only with a color model that makes black-and-white photos: keeps the photo's own "
                                      "film grain, without the dust. 0 none, 1 full grain."}),
            "recolor_strength": ("INT", {"default": 70, "min": 0, "max": 100, "step": 1,
                                 "tooltip": "Colors and Styles: color strength of photos recolored from their own colors, "
                                            "such as faded ones. 0 black-and-white, 100 full strength."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, mode="Auto", color_model=None):
        if mode != "Never" and color_model is not None and color_model not in _color_choices():
            if catalog.find_app_folder() is None:
                return NOT_FOUND
            return _color_missing(color_model)
        return True

    RETURN_TYPES = ("SRUP_COLORS",)
    RETURN_NAMES = ("colors",)
    FUNCTION = "make"
    CATEGORY = CATEGORY

    def make(self, mode, color_model, keep_tone, treat_as="Auto", contrast=0.5, film_grain=0.0, recolor_strength=70):
        if mode == "Never":
            return (None,)
        _require_app()
        entry = _color_choices().get(color_model)
        if entry is None:
            raise RuntimeError(_color_missing(color_model))
        return (engine.Colors(mode=mode.lower(), entry=entry, keep_tone=keep_tone, treat_as=TREAT_AS[treat_as],
                              contrast=contrast, grain=film_grain, strength=recolor_strength / 100),)


class SRUpscaleTouchUp:
    @classmethod
    def INPUT_TYPES(cls):
        def slider(tooltip):
            return ("INT", {"default": 0, "min": -100, "max": 100, "step": 1, "display": "slider", "tooltip": tooltip})

        return {"required": {
            "auto_levels": ("BOOLEAN", {"default": False, "tooltip": "Brings back the contrast of a faded photo."}),
            "brightness": slider("Darker or lighter, for the whole photo."),
            "contrast": slider("Less or more contrast."),
            "highlights": slider("Darker or lighter bright parts."),
            "shadows": slider("Darker or lighter dark parts."),
            "saturation": slider("Makes all colors stronger or paler alike. -100: black and white."),
            "vibrance": slider("Above 0 makes pale colors stronger, skin less so. Below 0 calms the strong ones."),
            "warmth": slider("Cooler or warmer colors."),
            "tint": slider("Greener or more magenta."),
        }}

    RETURN_TYPES = ("SRUP_TOUCH",)
    RETURN_NAMES = ("touch_up",)
    FUNCTION = "make"
    CATEGORY = CATEGORY

    def make(self, auto_levels, **sliders):
        if not auto_levels and not any(sliders.values()):
            return (None,)
        return (engine.Touch(auto_levels=auto_levels, **{name: float(value) for name, value in sliders.items()}),)


class SRUpscaleResizeBefore:
    @classmethod
    def INPUT_TYPES(cls):
        size = {"default": 1024, "min": 1, "max": 65536, "step": 1}
        return {"required": {
            "mode": (list(RESIZE_MODES), {"default": "None", "tooltip": "What to resize before upscaling."}),
            "width": ("INT", {**size, "tooltip": "Target width. Also the size for longest or shortest side."}),
            "height": ("INT", {**size, "tooltip": "Target height."}),
            "fit": (list(RESIZE_FITS), {"default": "Proportional",
                    "tooltip": "For width and height: keep the shape, stretch, or crop."}),
            "when": (list(RESIZE_CONDITIONS), {"default": "Only if larger", "tooltip": "When to resize."}),
        }}

    RETURN_TYPES = ("SRUP_RESIZE",)
    RETURN_NAMES = ("resize",)
    FUNCTION = "make"
    CATEGORY = CATEGORY

    def make(self, mode, width, height, fit, when):
        if mode == "None":
            return (None,)
        return (Resize(RESIZE_MODES[mode], width, height, RESIZE_FITS[fit], RESIZE_CONDITIONS[when]),)


class SRUpscaleSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The pictures to save."}),
                "filename_prefix": ("STRING", {"default": "SR_Upscale",
                                    "tooltip": "Start of the file name. A folder part makes a subfolder."}),
                "save_automatically": ("BOOLEAN", {"default": True, "tooltip": "Off: preview only, nothing is kept."}),
                "format": (list(FORMATS), {"default": "PNG", "tooltip": "Only PNG stores the workflow."}),
                "jpeg_quality": ("INT", {"default": 95, "min": 1, "max": 100, "step": 1,
                                 "tooltip": "JPEG only. Full color resolution."}),
                "files_in_parallel": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1,
                                      "tooltip": "Files written at the same time."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "save"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def save(self, images, filename_prefix, save_automatically, format, jpeg_quality, files_in_parallel,
             prompt=None, extra_pnginfo=None):
        import folder_paths
        from comfy.cli_args import args

        height, width = images.shape[1], images.shape[2]
        if save_automatically:
            directory, kind, ext = folder_paths.get_output_directory(), "output", FORMATS[format]
        else:
            directory, kind, ext = folder_paths.get_temp_directory(), "temp", "png"
            filename_prefix += "_temp_" + "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=5))
        if ext == "webp" and max(width, height) > WEBP_MAX_SIDE:
            raise ValueError(f"WebP holds at most {WEBP_MAX_SIDE} pixels a side; this picture is "
                             f"{width} x {height}. Save it as PNG or JPEG.")
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, directory,
                                                                              width, height)

        metadata = None
        if ext == "png" and not args.disable_metadata:
            metadata = PngInfo()
            if prompt is not None:
                metadata.add_text("prompt", json.dumps(prompt))
            for key, value in (extra_pnginfo or {}).items():
                metadata.add_text(key, json.dumps(value))

        files = [f"{name.replace('%batch_num%', str(i))}_{counter + i:05}_.{ext}" for i in range(len(images))]

        def write(i):
            # Truncation, not rounding: what ComfyUI's SaveImage does.
            picture = Image.fromarray(np.clip(images[i].cpu().numpy() * 255.0, 0, 255).astype(np.uint8))
            path = os.path.join(folder, files[i])
            if ext == "png":
                picture.save(path, pnginfo=metadata, compress_level=4 if save_automatically else 1)
            elif ext == "jpg":
                picture.convert("RGB").save(path, quality=jpeg_quality, subsampling=0)
            else:
                picture.save(path, lossless=True, quality=0, method=0)  # quality is the effort here: level 0, as the app

        with ThreadPoolExecutor(max_workers=files_in_parallel) as pool:
            list(pool.map(write, range(len(files))))  # list() re-raises a writer's error
        results = [{"filename": f, "subfolder": subfolder, "type": kind} for f in files]
        return {"ui": {"images": results}, "result": (images,)}


NODE_CLASS_MAPPINGS = {
    "SRUpscaleModelLoader": SRUpscaleModelLoader,
    "SRUpscale": SRUpscale,
    "SRUpscaleRecoverTones": SRUpscaleRecoverTones,
    "SRUpscaleRestoreColors": SRUpscaleRestoreColors,
    "SRUpscaleTouchUp": SRUpscaleTouchUp,
    "SRUpscaleResizeBefore": SRUpscaleResizeBefore,
    "SRUpscaleSave": SRUpscaleSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SRUpscaleModelLoader": "SR Upscale: Model",
    "SRUpscale": "SR Upscale",
    "SRUpscaleRecoverTones": "SR Upscale: Recover Tones",
    "SRUpscaleRestoreColors": "SR Upscale: Restore Colors",
    "SRUpscaleTouchUp": "SR Upscale: Touch-up",
    "SRUpscaleResizeBefore": "SR Upscale: Resize Before",
    "SRUpscaleSave": "SR Upscale: Save",
}
