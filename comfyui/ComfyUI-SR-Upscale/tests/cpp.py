"""Programs made of the app's own C++ (with g++), for the tests to compare with."""
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
APP = REPO / "src" / "app"
HAS_GXX = shutil.which("g++") is not None
# What the sources use of the Windows headers, for a system that has none.
SHIMS = {
    "windows.h": """#pragma once
#define THREAD_PRIORITY_NORMAL 0
#define PF_AVX2_INSTRUCTIONS_AVAILABLE 40
inline void* GetCurrentThread() { return nullptr; }
inline int GetThreadPriority(void*) { return THREAD_PRIORITY_NORMAL; }
inline int SetThreadPriority(void*, int) { return 1; }
#if defined(__x86_64__)
inline int IsProcessorFeaturePresent(int) { return __builtin_cpu_supports("avx2"); }
#endif
""",
    "intrin.h": """#pragma once
inline void __cpuid(int id[4], int leaf) { __asm__("cpuid" : "=a"(id[0]), "=b"(id[1]), "=c"(id[2]), "=d"(id[3]) : "a"(leaf), "c"(0)); }
"""}


def app(*names):
    return [APP / f"{name}.cpp" for name in " ".join(names).split()]


def text(source):
    return (APP / source).read_text(encoding="utf-8-sig")


def cut(source, first, after):
    """A part of one of the app's sources, for a driver that cannot take the whole file."""
    whole = text(source)
    start = whole.index(first)
    return whole[start:whole.index(after, start)]


def build(out, folder, sources, shared=False, includes=()):
    """`folder`: for the objects, and the first place in which includes are looked for."""
    folder = Path(folder)
    if os.name != "nt":
        for name, content in SHIMS.items():
            (folder / name).write_text(content, encoding="utf-8")
    paths = [f"-I{p}" for p in (folder, REPO / "include", APP, REPO / "src" / "video", *includes)]

    def compiled(source):
        made = folder / f"{Path(source).stem}.o"
        extra = ["-mavx2", "-mfma"] if made.stem == "FaceLanes8" else []
        subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-DSRUP_STATIC", "-pthread", "-w", *(["-fPIC"] if shared else []),
                        *extra, *paths, "-c", str(source), "-o", str(made)], check=True)
        return str(made)

    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        objects = list(pool.map(compiled, sources))
    subprocess.run(["g++", "-pthread", *(["-shared"] if shared else []), *objects, "-o", str(out)], check=True)
