"""Finds the installed SR Upscale app and the model files the nodes can offer."""
import ctypes as C
import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import api

_PATH_FILE = Path(__file__).with_name("sr_upscale_path.txt")
_identified = {}  # (path, size, mtime) -> (kind, vae_layout)


def _as_app_folder(text):
    folder = Path(text.strip().strip("\"'").strip())
    if str(folder) == ".":
        return None
    if (folder / "res" / "srupengine.dll").is_file():
        return folder
    if folder.name.lower() == "res" and (folder / "srupengine.dll").is_file():
        return folder.parent
    return None


def find_app_folder():
    candidates = [os.environ.get("SR_UPSCALE_DIR", "")]
    try:
        candidates += _PATH_FILE.read_text("utf-8-sig").splitlines()[:1]
    except (OSError, UnicodeError):
        pass
    for text in candidates:
        found = _as_app_folder(text) if text.strip() else None
        if found:
            return found
    return None


def settings(app):
    """SRUpscale.ini as the app reads it (src/app/Settings.cpp): values are raw, nothing is escaped."""
    if app is None:
        return {}
    for ini in (Path(app) / "SRUpscale.ini", Path(app) / "res" / "SRUpscale.ini"):
        try:
            text = ini.read_text("utf-8-sig", errors="replace")
        except OSError:
            continue
        values = {}
        for line in text.split("\n"):
            line = line.strip(" \t\r")
            if line and line[0] not in "#;[" and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip(" \t")] = value.strip(" \t")
        return values
    return {}


def _load_api(app):
    try:
        return api.load(Path(app) / "res" / "srupengine.dll")
    except (api.SRUpError, AttributeError, OSError):
        return None


def engine_problem(app):
    """Why the app's engine cannot be used (such as a version the nodes do not know), or None. Without the engine no model
    is recognized, so this has to be said instead of "no model found"."""
    try:
        api.load(Path(app) / "res" / "srupengine.dll")
    except (api.SRUpError, AttributeError, OSError) as e:
        return str(e)
    return None


def _weight_files(folder, depth):
    """Weight files at most `depth` levels below `folder`: files by name, then folders by name; dot-folders skipped."""
    try:
        entries = sorted(os.scandir(folder), key=lambda e: e.name.lower())
    except OSError:
        return
    folders = []
    for entry in entries:
        try:
            if entry.is_dir():
                folders.append(entry)
            elif entry.name.lower().endswith((".safetensors", ".sft")):
                yield Path(entry.path)
        except OSError:
            pass
    if depth > 0:
        for entry in folders:
            if not entry.name.startswith("."):
                yield from _weight_files(entry.path, depth - 1)


def _identify(library, path):
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _identified:
        info = api.srup_file_info()
        library.srup_file_info_init(C.byref(info))
        if library.srup_identify_file(str(path), C.byref(info)) != api.OK:
            return None  # unreadable now; asked again next time
        _identified[key] = (info.kind, info.vae_layout)
    return _identified[key]


def _scan(app, extra_folders, kind):
    """(path, vae_layout) of every file of this kind, in search order."""
    library = _load_api(app) if app is not None else None
    if library is None:
        return []
    app = Path(app)
    ini = settings(app)
    folders = [app / "models"]
    if ini.get("models_folder"):
        folders.append(app / ini["models_folder"])  # stored relative when inside the app's folder
    if ini.get("vae_folder"):
        # One chosen by hand always wins in the app.
        first = kind == api.FILE_VAE and ini.get("vae_folder_manual") == "true"
        folders.insert(0 if first else len(folders), app / ini["vae_folder"])
    folders += [Path(f) for f in extra_folders or ()]
    found, seen = [], set()
    for folder in folders:
        for path in _weight_files(folder, 4):
            same = os.path.normcase(os.path.abspath(path))
            if same in seen:
                continue
            seen.add(same)
            info = _identify(library, path)
            if info and info[0] == kind:
                found.append((path, info[1]))
    return found


def _labelled(paths):
    names = [p.name.lower() for p in paths]
    result = {}
    for path, name in zip(paths, names):
        label = path.name if names.count(name) == 1 else f"{path.parent.name}/{path.name}"
        result[str(path) if label in result else label] = path
    return result


def list_models(app, extra_folders=()):
    return _labelled([p for p, _ in _scan(app, extra_folders, api.FILE_TRANSFORMER)])


def list_vaes(app, extra_folders=()):
    found = _scan(app, extra_folders, api.FILE_VAE)
    found.sort(key=lambda f: f[1] == api.VAE_TAEF1)  # stable: the official VAE first
    return _labelled([p for p, _ in found])


def auto_vae(app, extra_folders=()):
    for path, layout in _scan(app, extra_folders, api.FILE_VAE):
        if layout != api.VAE_TAEF1:
            return path
    raise api.SRUpError("No VAE found. Put the SR Upscale VAE in the app's models folder, or choose one.")


@dataclass
class ColorEntry:
    id: str
    name: str
    kind: str  # one of _KIND_ORDER
    path: Path
    signal: bool = False  # an adapter that is a signal, not a LoRA (engine 11 and later)
    grey_only: bool = False  # a paint adapter that was taught with black-and-white photos only
    redraws: bool = False  # a paint adapter that draws the photo anew, whether its colors need it or not
    to_grey: bool = False  # and makes it black-and-white
    scales: int = 0  # an upscale adapter: the sum of the scales (1, 2, 4) it was made for


# paint-signal and paint-style color a photo before its upscale (engine 13 and later); upscale-adapter keeps those colors
# in the upscale's tiles, and is chosen by itself.
_KIND_ORDER = ("restore-adapter", "restore-fast", "colorize-adapter", "colorize-fast", "paint-signal", "paint-style",
               "tone-adapter", "upscale-adapter")
_ADAPTER_KINDS = {api.ADAPTER_COLORIZE: "colorize-adapter", api.ADAPTER_TONE: "tone-adapter",
                  api.ADAPTER_RESTORE: "restore-adapter"}
_SIGNAL_KINDS = {api.ADAPTER_TONE: "tone-adapter", api.ADAPTER_PAINT: "paint-signal",
                 api.ADAPTER_UPSCALE: "upscale-adapter"}
# Shipped signals that a later one has replaced; an update leaves the old file in place (src/app/Adapters.cpp ReplacedBy).
_REPLACED = {"signal-modern-1": "signal-modern-2", "signal-vintage-2": "signal-vintage-3"}


def _metadata(path):
    try:
        with open(path, "rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 100 << 20:
                return {}
            meta = json.loads(f.read(length)).get("__metadata__")
        return meta if isinstance(meta, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _safetensors(folder):
    try:
        return sorted((p for p in folder.iterdir() if p.suffix.lower() == ".safetensors" and p.is_file()),
                      key=lambda p: p.name.lower())
    except OSError:
        return []


def old_color_methods(app):
    """Whether this app's engine has the earlier color methods; True when that cannot be told."""
    library = _load_api(app) if app is not None else None
    return library is None or library.old_color


def list_colors(app):
    if app is None:
        return []
    res = Path(app) / "res"
    entries = []
    folders = [("color", "color-restore", "restore-fast")]
    if old_color_methods(app):  # an update leaves the colorizers in place, and the engine would refuse them
        folders.append(("colorize", "colorize", "colorize-fast"))
    for folder, wanted, kind in folders:
        for path in _safetensors(res / folder):
            meta = _metadata(path)
            id_ = str(meta.get("id", ""))
            if meta.get("srup.kind") != wanted or meta.get("srup.format") != "1" or not 0 < len(id_) <= 63:
                continue
            if wanted == "colorize" and meta.get("srup.arch") != "ddcolor-l":
                continue
            entries.append(ColorEntry(id_, str(meta.get("name") or id_), kind, path))
    library = _load_api(app)
    if library:
        # res/signals: engine 11 and later. What paints a photo needs engine 13 here.
        signals = _SIGNAL_KINDS if library.new else {api.ADAPTER_TONE: "tone-adapter"}
        folders = [("adapters", _ADAPTER_KINDS), ("signals", signals)]
        if library.new:
            folders.append(("styles", {api.ADAPTER_PAINT: "paint-style"}))
        for folder, kinds in folders:
            for path in _safetensors(res / folder):
                info = api.srup_adapter_info()
                library.srup_adapter_info_init(C.byref(info))
                # An engine without the earlier color methods refuses their adapters here: they are not listed.
                if library.srup_adapter_identify(str(path), C.byref(info)) != api.OK or info.kind not in kinds:
                    continue
                # 0.5.3 has each signal once more for the 2B model (signal-tones-2-2b), with the same id. The nodes run
                # adapters with the 4B model only; an engine from before that leaves the variant unset.
                if info.variant == api.VARIANT_FLASH:
                    continue
                signal = info.form == api.FORM_SIGNAL
                if folder != "adapters" and signal != (folder == "signals"):
                    continue
                id_ = info.id.decode("utf-8", "replace")
                if id_.startswith("signal-gray-"):  # for gray strokes in the app (src/app/Adapters.cpp FindsGray)
                    continue
                paints = info.kind == api.ADAPTER_PAINT
                entries.append(ColorEntry(
                    id_, info.name.decode("utf-8", "replace") or id_, kinds[info.kind], path, signal,
                    grey_only=paints and info.pass_input == api.PASS_INPUT_GREY,
                    redraws=paints and info.numbers[1] > 0,
                    to_grey=paints and info.numbers[1] > 0 and info.numbers[3] > 0,
                    scales=info.scales))
    unique = {}
    for entry in entries:
        unique.setdefault((entry.kind, entry.id), entry)  # the app lists an id once
    there = {e.id for e in entries}
    kept = [e for e in unique.values() if _REPLACED.get(e.id) not in there]
    return sorted(kept, key=lambda e: _KIND_ORDER.index(e.kind))


def _version(entry):
    """src/app/Adapters.cpp LaterVersion: the number after the last hyphen, then the whole id."""
    tail = entry.id.rpartition("-")[2] if "-" in entry.id else ""
    digits = 0
    while digits < len(tail) and tail[digits] in "0123456789":
        digits += 1
    return int(tail[:digits] or 0), entry.id.encode()


def latest_tone(entries):
    """The latest LoRA adapter, else the latest signal, as the app picks (MainWindow::InstalledTone): a build without
    the earlier color methods lists signals only."""
    tones = [e for e in entries if e.kind == "tone-adapter"]
    return max([e for e in tones if not e.signal] or tones, key=_version, default=None)


def latest_upscale(entries, scale):
    """The adapter for the tiles of a painted photo, if the latest one was made for this scale."""
    latest = max([e for e in entries if e.kind == "upscale-adapter"], key=_version, default=None)
    return latest if latest and latest.scales & scale else None


def face_finder(app):
    """The network that finds faces, for red eyes and small faces; it comes with the app."""
    path = Path(app) / "res" / "faces" / "faces-1.safetensors"
    if not path.is_file():
        raise api.SRUpError(f"{path} is missing. Red eye removal and the small face fix need it: update SR Upscale.")
    return path


def skin_finder(app):
    path = Path(app) / "res" / "skin" / "skin-1.safetensors"
    if not path.is_file():
        raise api.SRUpError(f"{path} is missing. Skin tones needs it: update SR Upscale.")
    return path
