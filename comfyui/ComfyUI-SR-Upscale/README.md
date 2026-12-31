# SR Upscale for ComfyUI

These nodes put the options of the SR Upscale app into a ComfyUI workflow. They run the engine of the app you have
installed, with your downloaded models and adapters.

Status: the original author ran them in ComfyUI 0.50.0 on an RTX 5090, with engine API version 12 and the INT8 4B model:
a plain 2x upscale and Recover Tones gave the same pixels as the command line.

Version 0.3.0 of this fork's nodes was compared with the command line on Windows, with engine API version 1015, the INT8
4B model and one card. It gave the same pixels for plain upscales, Recover Tones, the color signals, 16x, Output size,
Auto scale, Ultra upscale, a Flash model and Small face fix without soft faces; elsewhere with Small face fix, at most
11 values in a picture differed by 1 of 255. With True size, results that are reduced at the end differ by 1, rarely 2,
of 255: the nodes cut the fractions off first, as the app does, and the command line does not. Several pictures at once
gave the same as one by one. Eight of these pictures were also made in ComfyUI 0.50.0, and were the same.

Skin tones, Red eye removal, Touch-up and `resize_back` were compared with version 0.2.0 and SR Upscale 0.6.0, and gave
the same pixels as the app. Not tried on a card: styles, videos, two GPUs, TAEF1, large photos with the new features,
and the other engine versions with version 0.3.0.

## Requirements

- ComfyUI running natively on Windows. WSL and Linux do not work.
- SR Upscale, installed, with at least one model downloaded in the app. The nodes run with engine API versions 7
  (SR Upscale 0.4.0), 8, 11 (0.4.1), 12 (0.4.2), 13 (0.5.0), 14 (0.5.1), 15 (0.5.2) and 16 (0.5.3), and with this fork's 9 (its 0.5.0),
  1011, 1013, 1014, 1015 and 1016 (its 0.6.0 and later). They refuse a newer engine until its version is added to `API_VERSIONS`
  in `api.py`, after the structs there got its new fields.
- For Ultra upscale: engine API version 15, 16, 1015 or 1016.
- For Colors and Styles, Skin tones, Small face fix and Touch-up: engine API version 13 to 16, or 1013 to 1016.
  With an earlier engine Colors and Styles are not in the list, the others are refused with a message, and all else
  works as before. Red eye removal and Small face fix also need the face finder that comes with the app (`res/faces`).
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
| Fused INT8 kernels | SR Upscale: Model | `int8_path` (dequantized: switched off in the app) |
| Overlap tile stages | SR Upscale: Model | `overlap_tile_stages` |
| Scale | SR Upscale | `scale` (1x, 2x, 4x, 16x) |
| Output size | SR Upscale | `output_size`, `output_pixels` (`resize_back` is *Same as original* too) |
| Auto, next to Output size | SR Upscale | `scale` (Auto) |
| True size, Shrink to (%) | SR Upscale | `true_size`, `shrink_to` (0: as measured) |
| Ultra upscale | SR Upscale | `ultra_upscale` |
| Videos: HD, Full HD | SR Upscale | `scale` (HD, Full HD) |
| Creativity | SR Upscale | `creativity` |
| Fidelity | SR Upscale | `fidelity` |
| Sharpen, method | SR Upscale | `sharpen`, `sharpen_method` |
| Color fix | SR Upscale | `color_fix` |
| Skin tones | SR Upscale | `skin_tones` |
| Small face fix | SR Upscale | `small_face_fix` |
| Red eye removal | SR Upscale | `red_eye_removal` |
| Tiles, Tile overlap | SR Upscale | `tiling` (Auto is the app's default; its Fitted tiles only is Area here, see [Tiling](#tiling)), `tile_overlap` (0: the tiling's own) |
| Touch-up, the sliders for the whole photo | SR Upscale: Touch-up | the slider of the same name, `auto_levels` |
| Recover tones, Highlights, Shadows | SR Upscale: Recover Tones | `enabled`, `highlights`, `shadows`, `adapter` |
| Restore colors | SR Upscale: Restore Colors | `mode` |
| Color model | SR Upscale: Restore Colors | `color_model` |
| Keep tone | SR Upscale: Restore Colors | `keep_tone` |
| Treat as, Auto contrast, Film grain | SR Upscale: Restore Colors | `treat_as`, `contrast`, `film_grain` |
| Recolor strength | SR Upscale: Restore Colors | `recolor_strength` |
| Input size (was Resize before): mode, size, fit, when | SR Upscale: Resize Before | `mode`, `width`, `height`, `fit`, `when` |
| Save automatically | SR Upscale: Save | `save_automatically` |
| File format, JPEG quality | SR Upscale: Save | `format`, `jpeg_quality` |
| Files in parallel | SR Upscale: Save | `files_in_parallel` |

## The nodes

- **SR Upscale: Model** picks the model and how it runs. The model loads at the first upscale.
  `free_comfy_vram` unloads ComfyUI's own models first.
- **SR Upscale** upscales a picture or a batch of frames. Transparency is dropped. Red eyes are removed first, then
  Resize Before or True size is done; `output_size` comes last.
- **SR Upscale: Recover Tones** recovers blown highlights and clipped shadows. Connect it to `tones`.
- **SR Upscale: Restore Colors** restores faded colors or colorizes black-and-white pictures. Connect it to `colors`.
- **SR Upscale: Touch-up** has the app's Touch-up sliders for the whole photo: light, contrast and colors. They change the
  photo before it is upscaled. Connect it to `touch_up`.
- **SR Upscale: Resize Before** resizes the picture before it is upscaled. Connect it to `resize`. For longest and
  shortest side, `width` is the size.
- **SR Upscale: Save** writes PNG, JPEG or lossless WebP into ComfyUI's output folder. With `save_automatically`
  off it only shows a preview. Only PNG stores the workflow. WebP holds at most 16383 pixels a side.

## New in 0.3.0

These are the features of SR Upscale 0.5.1 and 0.5.2 of the original. The new inputs are at the end of SR Upscale and off.

- **Output size** is the size of the finished picture. *Longest side*, *Shortest side*, *Width* and *Height* take
  `output_pixels` as it is; *Area* takes it as the side of a square, so 1024 means as many pixels as 1024 x 1024. The
  shape stays, and no number enlarges a picture beyond the upscale. *Same as original* is what `resize_back` does, which
  stays for workflows that have it. If Resize Before crops the picture, it means the part that was kept.
- **Auto** as `scale` takes the smallest of 1x, 2x and 4x that reaches `output_pixels`, never 16x.
- **True size** is for soft scans. It measures how much detail the photo really holds, shrinks it to that size and
  upscales it from there, with a second pass where one does not reach the size asked for. A photo that is sharp already
  is upscaled as always. `shrink_to` sets the percentage by hand. It takes the place of Resize Before. In a batch every
  picture is measured; all get the size of the smallest result, which can be a few percent less than without True size.
- **Ultra upscale** upscales the photo to 4x, draws all of it once more and shrinks it to the scale you chose. It is
  slow and needs a lot of memory. It redraws small faces along with everything else, so `small_face_fix` is left out
  with it.
- **Small face fix** works at 2x, 4x and 16x now. As in the app, it draws the faces from the finished upscale and gives
  them the softness and the grain of the picture around them. Results at 2x are therefore not those of 0.2.0. Faces that
  are out of focus stay soft at 4x and 16x (engine 14 and later).
- **16x** blurs more where the photo is soft before its second pass (engine 15, 16, 1015 and 1016).
- True size, Ultra upscale and Small face fix need the 4B model. True size and Ultra upscale do not go with 16x, and
  none of these is for HD and Full HD.

### Passes is gone

SR Upscale no longer has Passes, and neither do the nodes: `passes` and `resize_between_passes` are taken out. For a
larger picture there is `scale` up to 16x, for cleaner detail `ultra_upscale`.

- A workflow saved with 0.2.0 opens with all its other settings as they were. If it used more than one pass, it now
  upscales once, and ComfyUI shows a notice that says so.
- A workflow in API format that asks for more than one pass is refused with a message, so that it does not make a
  smaller picture than expected without a word. Take `passes` out of it.

## New in 0.2.0

A workflow saved with 0.1.0 opens with its values as they were. The new inputs are at the end of each node, and what
changes a result is off. In the app **Skin tones** (Auto) and **Small face fix** are on by default: turn them on here to get
what the app makes of a photo. One result can change by itself: with Flash and `tiling` on Auto, see [Tiling](#tiling).

- **Colors and Styles** (engine 13 and 1013, 4B model): the signals in the app's `res/signals`, such as Modern colors,
  Vintage colors, Blurry prints or Black and white, and the styles you have downloaded. They color or redraw the photo
  before it is upscaled, black-and-white ones too. Pick one as `color_model`. `treat_as`, `contrast`, `film_grain` and
  `recolor_strength` are for these; `keep_tone` is not. With `color_fix` on Wavelet only the lightness is taken from the
  original then, as in the app.
- **Skin tones** tones down oversaturated skin after the colors.
- **Small face fix**: in a crowd everybody is drawn again together.
- **16x** is 4x, a slight blur, and a weak second 4x. The result gets large quickly: a 1024 x 1024 picture at 16x has
  16384 x 16384 pixels. ComfyUI keeps pictures as floats, 12 bytes a pixel, so that is 3 GB, and about three times as
  much while it is made. What cannot fit in this PC's memory is refused first.

## Adapters

The signals come with the app. Styles, new signals and, for a build with the earlier color methods, the adapters are
downloaded in the app: Settings > Models > Choose adapters (0.4.0: Choose adapters and color models, which has the
color models too). Then restart ComfyUI or refresh the page. Signals, styles, tone adapters and the Kandinsky color
adapters need the 4B model, not Flash.

## Engine 11 and later (SR Upscale 0.4.1 and later, this fork's 0.6.0)

Engine 11 replaced the earlier color methods with signals. The normal builds since then do not have DDColor (Colorize
(fast)), the Kandinsky color adapters or the earlier tone adapters, and the nodes work like this with it:

- **Recover Tones** runs the tone signal that comes with the app (`res/signals`). A workflow that names one of the
  earlier tone adapters is refused: set `adapter` to `latest`.
- **Restore Colors** offers the Restore (fast) models, which restore faded colors, and with engine 13 and 1013 the color
  signals and styles. With 11, 12 and 1011 the nodes cannot colorize black-and-white pictures: use the app for that.
- A workflow that names a color model of an earlier method is refused with a message that says so.

A build of the engine with the earlier color methods (the app's `old-color` build) offers them as before.

## Tiling

`tiling` on SR Upscale is **Auto**, the app's default tiles: fitted by area with engine 11 and later, fitted
tiles before that. **Area** needs engine 11 or later. **Fitted** cuts the picture as earlier versions did (the original's
0.4.0, this fork's 0.5.0); pick it to get an earlier result of a workflow again. **1024 grid** cuts square tiles of 1024
pixels.

With a Flash model and engine 13 or 1013, Auto upscales the whole picture in one pass where the card has the memory, as the
app does. Pick **Area** for tiles, as 0.1.0 of the nodes made them.

`tile_overlap` is how far the tiles reach over each other. 0 is the tiling's own: 10 % for Area, 25 % for the others.

## Videos

Load and encode videos with ComfyUI's own nodes: Load Video, Get Video Components, SR Upscale, Create Video, Save
Video. Connect the audio and fps from Get Video Components to Create Video. Codec and quality are set there.

The app upscales video frames without any of the picture options. To match it at any scale, set `sharpen` and
`fidelity` to 0 and `color_fix` to None, leave the options for photos off, and connect no tones, colors, touch-up or
resize. The node does apply them to frames if you set them, each frame on its own, so tones and colors can flicker.

HD and Full HD frames are resampled with Pillow's bicubic filter. The app uses another one, so even then frames differ
very slightly from the app's.

ComfyUI holds all frames in memory. One Full HD frame takes about 25 MB, so long videos need a lot of RAM. Split
them into parts.

## Two GPUs

Set `gpus` to `0,1` (or `all`) and the two cards share the tiles of each picture.

On Windows, ComfyUI shows only the first card to its nodes unless you start it with `--cuda-device all`. Add that to the
line that starts ComfyUI, for example in `run_nvidia_gpu.bat`. Without it, `all` means one card.

A small picture is a single tile, which only one card can work on: a result of at most 1152 pixels on both sides with
fitted tiles, or of about that area with area tiling. The adapters (tones, Kandinsky colors) always run on the first
card in the list.

## Memory

The app and ComfyUI each load their own copy of the model. Close the app, or press Eject there, before running here.

ComfyUI keeps the engine's file open until it is closed. Close it before you update SR Upscale.

With `keep_loaded` on, the model stays in video memory where ComfyUI cannot see or evict it. If a later model in the
workflow runs out of memory, turn it off.

## Not included

- Touch-up on a part of the photo: Brush, Fill, Dodge, Burn and Redraw. Paint in the app, or in another node before this one.
- *Input size* > Auto (training buckets).
- 16-bit files: ComfyUI's pictures reach the engine with 8 bits a color, as in the app's own upscale, but the app takes the
  film grain from the file itself.
- The rented GPU.
- The app's parameter record in saved files, so the app cannot restore settings from them, and its "edited with AI" field.
- Saving black-and-white pictures as greyscale files, and copying the source file's EXIF data.
- The app's output folders and file name suffixes. Use `filename_prefix`.
