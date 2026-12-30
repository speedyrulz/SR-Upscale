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

from . import api, catalog, engine, ops

CATEGORY = "SR Upscale"
NOT_FOUND = ("SR Upscale app folder not found: write its path in sr_upscale_path.txt in this node's folder, "
             "or set SR_UPSCALE_DIR, then restart ComfyUI.")
NO_MODEL = "No model found: download one in the SR Upscale app."
NO_COLOR_MODEL = "No color model installed."

SCALES = ["1x", "2x", "4x", "HD (1280x720)", "Full HD (1920x1080)"]
VIDEO_MODES = {"HD (1280x720)": "hd", "Full HD (1920x1080)": "fullhd"}
SHARPEN_METHODS = {"Edge-aware (bilateral)": "bilateral", "Unsharp mask": "unsharp", "Deconvolution": "deconvolution",
                   "High pass": "highpass", "Wavelet / multiscale": "wavelet"}
COLOR_FIXES = {"None": "none", "Wavelet": "wavelet", "AdaIN": "adain"}
TILINGS = {"Auto": None, "Area": "area", "Fitted": "fitted"}
COLOR_GROUPS = {"restore-adapter": "Restore (Kandinsky)", "restore-fast": "Restore (fast)",
                "colorize-adapter": "Colorize (Kandinsky)", "colorize-fast": "Colorize (fast)"}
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

    def load(self, model, vae, gpus, attention, vae_precision, keep_loaded, free_comfy_vram):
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
            keep_loaded=keep_loaded)
        return (Model(config, free_comfy_vram),)


class SRUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SRUP_MODEL", {"tooltip": "From SR Upscale: Model."}),
                "image": ("IMAGE", {"tooltip": "Picture or video frames. Alpha is dropped."}),
                "scale": (SCALES, {"default": "2x",
                          "tooltip": "1x restores detail at the same size. HD and Full HD are for video frames; "
                                     "to match the app's videos, set sharpen to 0 and leave the rest off."}),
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
                # Last, so that saved workflows keep their values.
                "tiling": (list(TILINGS), {"default": "Auto",
                           "tooltip": "How the picture is cut into tiles. Auto: the app's default tiles. Area: needs engine "
                                      "11 or later. Fitted: the tiles of earlier engines."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = CATEGORY

    def upscale(self, model, image, scale, creativity, fidelity, sharpen, sharpen_method, color_fix,
                tones=None, colors=None, resize=None, tiling="Auto"):
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        post = engine.Post(fidelity=fidelity, sharpen=sharpen, sharpen_method=SHARPEN_METHODS[sharpen_method],
                           color_fix=COLOR_FIXES[color_fix])
        session, config = engine.SESSION, model.config
        count = image.shape[0]
        progress = ProgressBar(count * 1000)
        output = None
        if model.free_comfy_vram:
            mm.unload_all_models()
            mm.soft_empty_cache()
        try:
            for i in range(count):
                mm.throw_exception_if_processing_interrupted()
                frame = image[i, ..., :3].cpu().numpy()
                rgb8 = np.ascontiguousarray(np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8))
                if resize is not None:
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
                    factor = int(scale[0])

                def step(done, total, i=i):
                    progress.update_absolute(i * 1000 + done * 1000 // max(total, 1))

                result = session.upscale(rgb8, factor, creativity, timestep, post, tones, colors, step=step,
                                         interrupted=mm.processing_interrupted, tiling=TILINGS[tiling])
                if output is None:  # one allocation for the whole batch: video batches are large
                    output = torch.empty((count,) + result.shape, dtype=torch.float32)
                output[i] = torch.from_numpy(np.ascontiguousarray(result, dtype=np.float32))
                progress.update_absolute((i + 1) * 1000)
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
        options = {"tooltip": "Restore faded colors, or colorize black-and-white. Kandinsky ones need the 4B model."}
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
                          "tooltip": "Keeps some of the original tint, such as a sunset."}),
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

    def make(self, mode, color_model, keep_tone):
        if mode == "Never":
            return (None,)
        _require_app()
        entry = _color_choices().get(color_model)
        if entry is None:
            raise RuntimeError(_color_missing(color_model))
        return (engine.Colors(mode=mode.lower(), entry=entry, keep_tone=keep_tone),)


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
    "SRUpscaleResizeBefore": SRUpscaleResizeBefore,
    "SRUpscaleSave": SRUpscaleSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SRUpscaleModelLoader": "SR Upscale: Model",
    "SRUpscale": "SR Upscale",
    "SRUpscaleRecoverTones": "SR Upscale: Recover Tones",
    "SRUpscaleRestoreColors": "SR Upscale: Restore Colors",
    "SRUpscaleResizeBefore": "SR Upscale: Resize Before",
    "SRUpscaleSave": "SR Upscale: Save",
}
