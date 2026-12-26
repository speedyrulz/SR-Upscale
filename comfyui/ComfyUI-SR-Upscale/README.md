# SR Upscale for ComfyUI

These nodes put the options of the SR Upscale app into a ComfyUI workflow. They run the engine of the app you have
installed, with your downloaded models and adapters.

Status: tested without a GPU only, with stand-ins for the engine and for ComfyUI. Not yet run on a real GPU or in a
real ComfyUI.

## Requirements

- ComfyUI running natively on Windows. WSL and Linux do not work.
- SR Upscale 0.5.0, installed, with at least one model downloaded in the app.
- A GeForce RTX 30-series card or newer.

## Install

1. Copy the `ComfyUI-SR-Upscale` folder into `ComfyUI/custom_nodes`.
2. Tell the nodes where the app is. Either create `sr_upscale_path.txt` in the copied folder with the app's folder on
   the first line, for example `D:\Apps\SR-Upscale`, or set the `SR_UPSCALE_DIR` environment variable.
3. Restart ComfyUI.

The nodes are in the **SR Upscale** category. `workflows/sr_upscale_example.json` is an example: drag it onto
ComfyUI, then pick your picture and your model.

## Where each app option went

| In the app | Node | Input |
|---|---|---|
| Model | SR Upscale: Model | `model` |
| VAE, Fast VAE (TAEF1) | SR Upscale: Model | `vae` (pick TAEF1 for Fast VAE) |
| FlashAttention-2, INT8 attention | SR Upscale: Model | `attention` |
| VAE precision | SR Upscale: Model | `vae_precision` |
| GPUs | SR Upscale: Model | `gpus` |
| Eject, load on demand | SR Upscale: Model | `keep_loaded` (off: eject after each upscale) |
| Scale | SR Upscale | `scale` (1x, 2x, 4x) |
| Videos: HD, Full HD | SR Upscale | `scale` (HD, Full HD) |
| Creativity | SR Upscale | `creativity` |
| Fidelity | SR Upscale | `fidelity` |
| Sharpen, method | SR Upscale | `sharpen`, `sharpen_method` |
| Color fix | SR Upscale | `color_fix` |
| Recover tones, Highlights, Shadows | SR Upscale: Recover Tones | `enabled`, `highlights`, `shadows`, `adapter` |
| Restore colors | SR Upscale: Restore Colors | `mode` |
| Color model | SR Upscale: Restore Colors | `color_model` |
| Keep tone | SR Upscale: Restore Colors | `keep_tone` |
| Resize before: mode, size, fit, when | SR Upscale: Resize Before | `mode`, `width`, `height`, `fit`, `when` |
| Save automatically | SR Upscale: Save | `save_automatically` |
| File format, JPEG quality | SR Upscale: Save | `format`, `jpeg_quality` |
| Files in parallel | SR Upscale: Save | `files_in_parallel` |

## The nodes

- **SR Upscale: Model** picks the model and how it runs. The model loads at the first upscale.
  `free_comfy_vram` unloads ComfyUI's own models first.
- **SR Upscale** upscales a picture or a batch of frames. Transparency is dropped.
- **SR Upscale: Recover Tones** recovers blown highlights and clipped shadows. Connect it to `tones`.
- **SR Upscale: Restore Colors** restores faded colors or colorizes black-and-white pictures. Connect it to `colors`.
- **SR Upscale: Resize Before** resizes the picture before it is upscaled. Connect it to `resize`. For longest and
  shortest side, `width` is the size.
- **SR Upscale: Save** writes PNG, JPEG or lossless WebP into ComfyUI's output folder. With `save_automatically`
  off it only shows a preview. Only PNG stores the workflow. WebP holds at most 16383 pixels a side.

## Adapters

Download adapters and color models in the app: Settings > Models > Choose adapters and color models. Then restart
ComfyUI or refresh the page. Tone adapters and the Kandinsky color adapters need the 4B model, not Flash.

## Videos

Load and encode videos with ComfyUI's own nodes: Load Video, Get Video Components, SR Upscale, Create Video, Save
Video. Connect the audio and fps from Get Video Components to Create Video. Codec and quality are set there.

The app upscales video frames without any of the picture options. To match it at any scale, set `sharpen` and
`fidelity` to 0 and `color_fix` to None, and connect no tones, colors or resize. The node does apply them to frames if
you set them, each frame on its own, so tones and colors can flicker.

HD and Full HD frames are resampled with Pillow's bicubic filter. The app uses another one, so even then frames differ
very slightly from the app's.

ComfyUI holds all frames in memory. One Full HD frame takes about 25 MB, so long videos need a lot of RAM. Split
them into parts.

## Two GPUs

Set `gpus` to `0,1` (or `all`) and the two cards share the tiles of each picture.

On Windows, ComfyUI shows only the first card to its nodes unless you start it with `--cuda-device all`. Add that to the
line that starts ComfyUI, for example in `run_nvidia_gpu.bat`. Without it, `all` means one card.

A picture whose result is at most 1152 pixels on both sides is a single tile, which only one card can work on. The
adapters (tones, Kandinsky colors) always run on the first card in the list.

## Memory

The app and ComfyUI each load their own copy of the model. Close the app, or press Eject there, before running here.

With `keep_loaded` on, the model stays in video memory where ComfyUI cannot see or evict it. If a later model in the
workflow runs out of memory, turn it off.

## Not included

- Resize before: Auto (training buckets).
- The app's parameter record in saved files, so the app cannot restore settings from them.
- Tile overlap and tiling (the app's defaults are used) and the INT8 variants.
- Saving black-and-white pictures as greyscale files, and copying the source file's EXIF data.
- The app's output folders and file name suffixes. Use `filename_prefix`.
