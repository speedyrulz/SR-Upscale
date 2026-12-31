# SR Upscale: building from source

This is the build guide. The user README is [README.md](../README.md) at the top of the repository.

A native Windows command-line image upscaler for NVIDIA GPUs. It runs the one-step super-resolution diffusion model Kandinsky ImageSR 2.0 (transformer plus the 16-channel Flux VAE) in C++ and CUDA, with no Python at run time. It upscales at x1, x2 and x4 (x2 and x4 for files that only support those), tiles large images with overlap and blending, and keeps the reference implementation's image handling: EXIF orientation, embedded colour profiles converted to sRGB, PNG output (or JPEG and lossless WebP).

## Requirements

To run: Windows 10 or 11 (x64), an NVIDIA GeForce RTX 30-series GPU or newer (compute capability 8.6, 8.9 or 12.0) with a current driver. GPU memory, whatever the image size, with the CUDA context and a 256 MiB reserve included: about 6.0 GiB with an INT8 transformer file and 9.5 GiB with a BF16 one (or an INT8 file run with `--int8 dequant`). The finished tiles are kept in system memory, about 13 bytes per output pixel (180 MiB for a 5120×2880 result).

To build the engine and srupscale-cli: Visual Studio 2022 or newer, or its Build Tools, with the "Desktop development with C++" workload and its "C++ CMake tools for Windows" component (CMake and Ninja; `build.cmd` takes them from another Visual Studio installation when the newest one lacks them); the CUDA Toolkit 13 (the release workflow uses 13.5 with Visual Studio 2026; 13.0 with Visual Studio 2022 also builds; 13.3 failed to compile CUTLASS with either on one test machine); Git. The desktop application (`src\app\build-app.cmd`) needs Visual Studio 2026 (toolset v145).

## Build

From a clone of this repository:

```
build.cmd
```

This fetches the pinned submodules if needed, configures with the `release` CMake preset (GPU architectures 8.6, 8.9 and 12.0), builds `srupscale-cli.exe` and `srupengine.dll`, and puts them with `LICENSE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `COLORIZE.md`, `RESTORE.md`, `TRAIN.md`, `VIDEO.md`, their pictures and `SR Upscale test mode.cmd` into the `RELEASE` folder (the DLL and the colour models into its `res` subfolder). That folder is the whole program: it runs from any location with only the NVIDIA driver installed, and nothing is read or written outside it unless a command names a path. `build.cmd package` does the same and then makes `build\release\package\SR-Upscale-<version>-win-x64.zip` from the folder, leaving out settings files, logs and a `models` subfolder. `build.cmd dev` builds for the installed GPU only, into `build\dev\bin`, which compiles faster. `build.cmd ci` builds for the release architectures with the unit tests, into `build\ci`, and fills no `RELEASE` folder; the engine workflow runs it.

Release order with the desktop application: `build.cmd release` (the engine and the CLI), then `src\app\build-app.cmd`, then `build.cmd package`. The folder then holds `SRUpscale.exe` (a small launcher for the desktop application), `srupscale-cli.exe`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `licenses` (the Windows App SDK's licence and notices) and `res`, which holds the application itself (`SRUpscale.App.exe`), `srupengine.dll` and the Windows App SDK files. The application keeps its settings (`SRUpscale.ini`) and looks for a `models` folder at the top of the folder, beside the launcher, also when `res\SRUpscale.App.exe` is started directly. The package step copies `LICENSE` and `THIRD_PARTY_NOTICES.md` from the repository root into the folder again, so the root `THIRD_PARTY_NOTICES.md` is the one list of third-party components for everything in the archive.

### Linux

The command-line program also builds on Linux (x86-64), with everything but the desktop application, the engine DLL and the video encoder of Windows. It is built and tested on Ubuntu 24.04 with GCC 13. It needs CMake 3.26 or newer, Ninja, the CUDA Toolkit 13 and the development packages of libpng, zlib, libjpeg-turbo, libtiff and LittleCMS 2:

```
sudo apt install build-essential cmake ninja-build pkg-config libpng-dev zlib1g-dev libjpeg-turbo8-dev libtiff-dev liblcms2-dev
git submodule update --init third_party/cutlass third_party/flash-attention third_party/comfy-kitchen third_party/libwebp third_party/libjpeg-turbo
cmake/fetch-ffmpeg.sh
cmake --preset linux-cli
cmake --build --preset linux-cli
```

`cmake/fetch-ffmpeg.sh` puts the pinned FFmpeg package (LGPL, 49 MB to download) into `build/ffmpeg-linux`. If `nvcc` is not on the path, set `CUDACXX` to it and `CUDAToolkit_ROOT` to the toolkit's folder before the first `cmake`. `.github/scripts/install-cuda.sh <version> <SHA-256 of the manifest> <folder>` installs the parts of the toolkit that the build needs into a folder, without root; the engine workflow has the values.

The result is the folder `build/linux-cli/bin`: `srupscale-cli`, FFmpeg's libraries in `lib` and the network that finds faces in `res/faces`. The three belong together; the folder can be anywhere. To run, it needs the packages above without `-dev`, which most desktops have, and NVIDIA's driver 580 or newer. Colorizing and Recover tones take their signals as files, from `assets/signals` of this repository.

With `-DSRUP_TESTS=ON` the first `cmake` adds the unit tests; `ctest --test-dir build/linux-cli --output-on-failure` runs them, without a GPU.

The preset `linux` builds the worker of the rented GPU instead, whose engine reads no picture files and which needs none of the packages.

### Kernel cache

Most of a full build is spent compiling a few CUDA kernel files, mostly third-party ones from the submodules: comfy-kitchen's INT8 GEMM and SageAttention launcher alone take about 16 minutes of compiler time, and the longest of them bounds the build's wall time. An optional cache keeps the compiled objects of the six kernel libraries (`srup_ck_int8`, `srup_ck_convrot_fast`, `srup_w8a8_gelu`, `srup_flash2`, `srup_gemm`, `srup_mea`) in a folder outside the repository, and any later build with the same inputs, in any folder, links them instead of compiling them again.

```
set SRUP_KERNEL_CACHE_DIR=%LOCALAPPDATA%\SR-Upscale\kernel-cache
build.cmd
```

The environment variable is read at the first configure of a build folder; after that the CMake variable of the same name holds it (`cmake --preset release -DSRUP_KERNEL_CACHE_DIR=<folder>` sets it directly, an empty value turns the cache off). Without it the build is the same as before. The folder must be outside the source tree and outside `RELEASE`.

Each library is stored under a key: the SHA-256 of the submodule commits, the nvcc and MSVC versions, the CUDA architectures, the build type, the library's compile options, definitions and include folders, the CMake compiler flags, and the contents of the library's own source files and of every header of this repository they include (line endings ignored, paths taken relative to the checkout). The configure output names each library as taken from the cache or compiled; a compiled library is stored at the end of the build, as `<folder>\<library>-<key>`, with the key's text in `key.txt` beside the objects.

Editing a source or header that went into a key reruns CMake, which then compiles that library again. The submodules are named by commit only, so a submodule with uncommitted changes turns the cache off for that configure, and edits inside `third_party` made after a configure are not noticed until the next one. A source tree that is not a git checkout builds without the cache.

The build never deletes entries. `build\release\kernel-cache-entries.txt` lists the ones the current configure uses; anything else in the folder can be deleted. One set of entries for the release preset takes about 80 MB.

Measured with the release preset (CUDA 13.5, architectures 8.6, 8.9 and 12.0, 24 threads): a clean build in a new folder took 785 s with an empty cache, which it filled, and 121 s in a second checkout at another path that found the entries; a normal build without the cache took 765 s. With the cache the longest step is the engine's own `conv2d.cu`, about 100 s.

nvcc writes the source paths into its objects, so an engine linked from cached objects is not byte for byte the one a build in its own folder would make, just as two normal builds in different folders differ; the cached objects come from the same sources, flags and compilers.

The release workflow (`.github/workflows/release.yml`) keeps the folder in the GitHub Actions cache: it restores the newest saved copy, builds, removes the entries the build did not use, and saves the folder again only when it changed. GitHub lets a run restore caches of its own branch or tag and of the default branch only, so a tag build finds the kernels when a Run workflow on `main` has stored them first. The engine workflow (below) uses the same key and stores the folder after each run on `main` that compiled a kernel, which also fills it for tag builds.

### Checks on pull requests

Four workflows run on pull requests and on pushes to `main`. Tests (`.github/workflows/tests.yml`) builds and runs the CPU unit tests (`tests\unit\run.cmd`) on every change. Engine (`.github/workflows/engine.yml`) runs when the engine, the video module, the command-line program, the public header, the tests or the build files change: on Windows it installs the CUDA Toolkit, builds with `build.cmd ci` using the kernel cache, and runs both unit test programs; on Linux it does the same with the `linux-cli` preset and keeps the program for 14 days as the artifact `srupscale-cli-linux`. No GPU is used. App (`.github/workflows/app.yml`) runs when the application, its launcher, the header or the assets change, and builds them with `src\app\build-app.cmd Release`. Worker (`.github/workflows/worker.yml`) runs when the worker of the rented GPU, the engine, the header or the build files change, and builds and tests the worker on Linux, without a GPU.

## Model files

A transformer file and a VAE file, both safetensors:

- Transformer: the official BF16 diffusers bundle (`transformer\diffusion_pytorch_model.safetensors`, with its `config.json` beside it), the official INT8 ConvRot file, or the single-file BF16 and INT8 ConvRot conversions; the file type, generation and supported scales are read from the file.
- VAE: the Flux VAE as a diffusers file (`vae\diffusion_pytorch_model.safetensors`) or a BFL-layout `ae.safetensors`. A 4-channel VAE such as the SDXL VAE is refused with a message.

`srupscale-cli info <file> [...]` prints what a model file is and whether it can be used; given a result written by srupscale-cli (PNG, JPEG or WebP), it prints the parameters stored in it.

## Usage

```
srupscale-cli upscale <input image> <output.png|.jpg|.jpeg|.webp> --transformer <file> --vae <file> [--scale 4] [--creativity 4]
```

With `--out-dir <folder>` in place of the output, `upscale` takes any number of files and folders and loads the models once for all of them: `--suffix`, `--type`, `--recursive` and `--overwrite` set the names, the type, the subfolders and whether existing results are replaced (the README's "Batches from the command line" has the details).

The output's extension sets the file type: PNG, JPEG (4:4:4, through Windows Imaging Component) or lossless WebP (libwebp, at most 16383 pixels on a side). Any other extension is refused before anything is loaded, and so are an output folder that does not exist and a JPEG or WebP result larger than the type allows. All three carry the parameter record.

- `--scale 1|2|4`: output scale.
- `--creativity 0..8`: how much the model may invent (selects the diffusion time step); default 4.
- `--overlap 0.25`: tile overlap as a fraction of the tile, above 0 and below 1 (at 0 the tiles would only touch and leave a seam); default 0.10.
- `--attention flash2|mea|int8`: attention kernel. `flash2` (default) is FlashAttention-2, as accurate as the reference's kernel and faster; `mea` is the memory-efficient kernel the reference itself uses; `int8` is an approximate INT8 attention (SageAttention), faster again, off unless chosen.
- `--int8 fused|dequant`: for INT8 transformer files, run INT8 matrix multiplications with the weights kept in INT8 (`fused`, default: half the memory, faster) or expand the weights to BF16 at load (`dequant`).
- `--gpu 0|1|0,1|all`: the CUDA device or devices to use, numbered as `srupscale-cli gpu` lists them (CUDA's numbering, which can differ from nvidia-smi's); default 0; `all` is every supported device. With several, each device loads its own copy of both models and they share the tiles of the picture, each taking the next tile when it finishes one; the run ends with each device's tile count and time per tile. Devices of different models compute slightly different pixels, so a result made on several devices is not bit-for-bit the same as one made on a single device.
- `--exact-input`: feed the VAE encoder the exact pixel values instead of BF16-rounded ones (the reference rounds them). Closer to exact arithmetic, slightly different from the reference's output.

- `--quality 1..100`: JPEG quality, default 95 (the IJG quality scale). Refused for PNG and WebP output.
- `--no-record`: write the result without the parameter record (see below).
- `--metadata`: copy the source's metadata into the result: EXIF (with the orientation reset, since it is applied to the pixels, the pixel dimensions updated and the embedded thumbnail removed), XMP and text (a JPEG or WebP result gets the EXIF and XMP: APP1 segments or EXIF and XMP chunks), from JPEG, PNG and WebP sources. Off by default. The colour profile is never copied; every output is tagged sRGB.

Each output PNG carries a record of how it was made: an uncompressed `iTXt` chunk holding a JSON document (source file name and SHA-256, input and output size, scale, creativity, seed, overlap, the transformer and VAE files with a fingerprint of each, attention kernel and INT8 path) and a `Software` text chunk. A JPEG or WebP output carries the same JSON in its XMP packet: an `rdf:Description` of its own holding `srup:Record` (the JSON) and `srup:Software`, in the namespace `http://ns.sr-upscale.invalid/record/1.0/` (a reserved domain, so it can belong to no one), added to the source's XMP when `--metadata` copies one, otherwise in a packet of its own. A JPEG keeps XMP in one segment of at most 64 KB; when the source's XMP and the record do not fit together, the record is kept and the source's XMP left out. `srupscale-cli info` reads the record from any of the three types. The pixel data is the same with and without it. A plain file copy keeps the record; most programs drop it when they save the image again.

When the GPU does not have enough free memory for the models or for a run (another program holds it, or the card is too small), srupscale-cli stops with a message giving the memory needed and free, instead of letting the driver move GPU memory into system RAM, which would make the run hundreds of times slower. Ctrl+C stops a run within a fraction of a second.

Inputs are anything Windows Imaging Component reads (JPEG, PNG, TIFF, BMP, WebP and others with the codecs installed). Colour profiles are converted to sRGB as the reference does: RGB and gray profiles in the engine, CMYK profiles through the Windows colour system. When a profile cannot be applied, or a CMYK file is converted, a `note:` line on stderr says so.

### Colour restoration

This command, the five colour models and Keep tint exist only in a build with the earlier color methods (`SRUP_OLD_COLOR=ON`: `build.cmd release-old-color`). The default build refuses `color`, copies `faded-prints-1.safetensors` only, to tell Auto whether a photo is faded, and colors photos with `upscale --colorize`.

```
srupscale-cli color <input image> <output.png> --model <colour model> [--gpu N|cpu] [--mode auto|always] [--weight 0..1] [--keep-tint 0..1] [--json <transform.json>]
```

Restores the colours of a faded print, without upscaling; the output must be a PNG. A colour model (one of the five in `assets/color`, such as `faded-prints-1.safetensors`, about 300,000 parameters each, copied by that build to `RELEASE-old-color/res/color/`) looks at a 256 x 256 copy of the whole picture and returns one transform: three monotone curves in density, a 3 x 3 matrix and an offset. It is applied to every pixel in float, so it changes colour and tone, never detail. `--mode auto` (default) applies the weight the engine derives from what it measured (0 for monochrome pictures, clean ones and those with only a slight cast, 1 for clear fades, a share matching the rule's certainty in between; the rule is in `color_restore.h`); `always` applies weight 1; `--weight` overrides both. `--keep-tint` gives back that share of the original's tint (CIELAB a\*, b\*), lightness corrected anyway. `--gpu` runs the model's convolutions on that CUDA device (default 0) or on the CPU (`cpu`); applying is CPU work either way. `--json` writes the transform and the measures.

The desktop application applies the same transform after Fidelity and before Sharpen (Restore colors: Auto, Always or Never; the colour model; Keep tint), with the model on the CPU, skips monochrome pictures in Always as well, and keeps the mode, the model's id, the weight applied and Keep tint in the parameter record's application options (`options.color_restore`).

## Engine library

`srupengine.dll` is the engine behind a plain C interface, declared in `include/srup.h`, for applications that drive the upscaler themselves: it identifies model files without loading them, estimates memory, loads and unloads the models with progress and cancellation, runs any subset of a job's tiles in any order (for example a preview around a point first) with a callback per finished tile, blends finished tiles into a partial or final image on the CPU, reads and writes PNGs with the parameter record, writes JPEG and lossless WebP results (`srup_image_write`), and restores the colours of faded prints (`srup_color_model_load`, `srup_color_predict`, `srup_color_apply`, on a GPU or the CPU). Every call can be cancelled from another thread, and the calls that use Windows Imaging Component work from STA, MTA and non-COM threads alike. The header documents the threading rules, ownership and error codes; `srupscale-cli` uses the same engine, linked statically.

## Licence

MIT, see `LICENSE`. Third-party code and its licences are listed in `THIRD_PARTY_NOTICES.md`.
