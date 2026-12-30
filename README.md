# SR Upscale

This is a native Windows, pure C++ AI upscale tool. No Python dependencies, no cuDNN, no cuBLASLt, just native CUDA kernels the hardcore way. Needs Windows 11 (64-bit) and a GeForce RTX 30-series card or newer; tested on an RTX 5090.

![SR Upscale in the dark theme: a ×4 upscale, before and after](img/dark.jpg)

## Why SR Upscale

- Native Windows (WinUI 3) and native C++: fast, responsive, no external dependencies. Nothing to download except the model weights of your choice.
- Low-level work in native CUDA kernels: no cuDNN, no cuBLASLt, just CUTLASS and native CUDA kernels. Bonus: you only need what you already have, the graphics driver. There is nothing else to install; it "just works".
- Small for what it does, because it does not carry the cuBLASLt DLL (about 460 MB on its own): the whole zip is about 270 MB. The model that finds the thing you click with Fill is 60 MB of that.
- INT8 weights stay INT8 on the GPU. The transformer's linear layers multiply in INT8 on the tensor cores, so the weights take about 4.2 GB of GPU memory instead of 8.2 GB.
- Optional INT8 attention (Settings > Engine) makes each tile about 11 % faster with no visible quality cost (measured on an RTX 5090, INT8 model, ×4).
- Videos too: the same still-image model, one frame after another. See [VIDEO.md](VIDEO.md).

## What's new

**Touch-up.** The model guesses, and sometimes it guesses wrong. Now you can argue. Draw a stroke on the coat, and the model makes the coat that color, sleeves and all; or click the coat with Fill. What you didn't paint stays as it was. Dodge and burn by hand, and there are sliders for the whole photo. It all goes on the photo before the upscale, so the upscale draws on what you meant. More [below](#touch-up).

**New signals.** Modern colors, Vintage colors, Slide film colors and Blurry prints have all been trained again, because the old ones had never seen a stroke. Show them a red line on a brown coat, and you got a brown coat with a red line. Now it means: make this red. Without strokes, they work as before, except that Slide film colors no longer dresses everybody in orange and pink, and Blurry prints draws faces a little softer.

**Small face fix.** The back row of a group photo no longer turns into potatoes. Faces too small for the model are found, drawn again larger, and laid back. On by default, for photos. More in [RESTORE.md](RESTORE.md#small-faces).

**A faster window.** Sliders move the picture while you move them. All that work went off the thread that draws, and most of it to the graphics card.

**Themes.** Settings > Theme: a look with black or white panels, and a color of your choice. From an idea by [speedyrulz](https://github.com/speedyrulz).

**Blurry prints.** For scans where the paper is sharp and the photo isn't: small, grainy, scratched prints. The model draws such a photo anew, in color, and leaves the grain, the dust and the scratches behind. Letters and badges mostly stay letters and badges. The faces look natural, but they are drawn from very little, so a likeness is a guess. Look before you keep the result.

**Black and white.** Not every photo wants colors. This makes a clean black-and-white photo with full tones from anything: faded, too dark, too light, tinted, or in color. *Film grain* puts the photo's own grain back, minus the dust.

**Slide film colors.** A third look, learned from real Kodachrome slides: deep blue skies, warm brick, strong reds.

**Resize back to original size.** The model's detail and clean-up without a larger file. By [speedyrulz](https://github.com/speedyrulz), who also made the [ComfyUI nodes](#comfyui-nodes).

**Colorizing, tone recovery and color restoration are out of preview.** In 0.4.0, they ran on LoRAs, about 300 MB each. Now they run on *signals*: 1.8 MB files that change the settings of the 4B model instead of running extra weights beside it. They come with the program, so there is nothing to download. It's faster, too: a 5200 × 3590 result takes 11 seconds instead of 19 on an RTX 5090, from loading the model to saving the file. They need the full 4B model (INT8 or BF16, not Flash), and they work on stills, not on videos. Some photos will still come out wrong, so look before you keep the result.

**Colorizing.** Black-and-white in, color out, minus the coloring book. The model looks at the whole photo once and decides on the colors; the upscale then draws the detail and puts the colors (mostly) inside the lines. Three looks so far: Modern colors, Vintage colors and Slide film colors. The colors are guesses. Good ones, but guesses. How it works, where the small colorizers fail, and a lot of pictures: [COLORIZE.md](COLORIZE.md).

**Recover tones.** For burnt-out whites, blocked shadows, and slides so dark you can barely tell what's on them. No slider can bring back what isn't in the file, so the model takes a guess at how light the lost parts should be, and the upscale draws texture there. It usually looks right. Whether it was ever there, nobody knows. More in [RESTORE.md](RESTORE.md#recovering-tones).

**Restore colors.** For color prints gone red and slides gone yellow. The signals that color black-and-white photos do this, too: the model peeks at the colors that are left, then paints the photo anew. It fills the gaps, and it makes things up. Not a miracle: a slide that is yellow all through loses the yellow, but its snow stays beige. More in [RESTORE.md](RESTORE.md#restoring-colors).

**Skin tones.** Colorized faces tend to come out too orange. A small neural network finds the skin, and only the skin is toned down.

**Tiles that fit the picture.** Tiles can be long or tall now, so a picture needs fewer of them, and they need less overlap. Most upscales with the 4B model are +30 to +45 % faster than in 0.4.0. The numbers are [below](#timings-and-optimizations), the idea is in [COLORIZE.md](COLORIZE.md#and-the-tiles).

**16x.** For when 4x is not enough.

## Supported models

Currently, Kandinsky ImageSR 2.0 by Kandinsky Lab, BF16 and INT8 checkpoints. Go for the INT8 one unless you have a beefy GPU and want to squeeze the last drop of quality (that your bare eye won't see anyway, but who am I to babysit you).

Also Kandinsky ImageSR 2.0 Flash (2B), the smaller and faster sibling, INT8 (ConvRot) only. That's on purpose: if your card can run the 2B model in BF16, it can run the full 4B model in INT8, and you're better off with that. Flash is for small GPUs and long jobs, such as video; for stills, the full model keeps more detail.

The INT8 model needs about 6.5 GB of free GPU memory, the BF16 model about 10.2 GB, Flash about 4.1 GB; overlapping tile stages (Settings > Engine) wants about 0.3 GB more, and without it a run goes one stage at a time. The repacked checkpoints from art0123/Kandinsky-SR on Hugging Face work too, at ×2 and ×4 only. Finished tiles are kept in system RAM, about 13 bytes per output pixel (180 MiB for a 5120×2880 result).

Speed on an RTX 5090, ×4, per 1024 px output tile: about 0.20 s with the INT8 model, 0.31 s with BF16, 0.14 s with Flash.

The model weights are not part of SR Upscale and come with their own licence: see [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) and [kandinskylab/Kandinsky-ImageSR-2.0-Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) on Hugging Face. The same goes for the optional fast VAE, [TAEF1](https://huggingface.co/madebyollin/taef1) by madebyollin (MIT licence), which is downloaded when Fast VAE is first turned on (Settings > Engine).

## Videos

Open or drop a video, "it just works"; the Videos group in the left panel sets the size and the quality. How it works, how fast it is and what it writes: [VIDEO.md](VIDEO.md).

## Timings and optimizations

All measured on an RTX 5090 unless a row says otherwise. The version numbers here are those of the [original program](https://github.com/aoleg/SR-Upscale), not of this fork. Speed is given as +N %: the old time divided by the new one, minus one, so +100 % is twice as fast. Each row says what it is compared against; "the authors' code" is Kandinsky Lab's own Python pipeline, run on the same card. Each row was measured when that change went in, so the absolute times in different rows come from different versions. The point of most of these is that they cost nothing you can see.

| What | What it gives |
|---|---|
| **All of it together** (0.3.4, ×4, per 1024 px tile) | +175 % with the INT8 model and +110 % with the BF16 model, compared to the authors' code: 0.20 s per tile instead of 0.55 s, and 0.31 s instead of 0.64 s. |
| **FlashAttention-2** instead of the authors' attention kernel | +24 % per tile with the INT8 model and +17 % with the BF16 model, compared to the authors' attention kernel (measured before the first release). Same quality. Switch it off in Settings > Engine and the authors' kernel runs. |
| **CUTLASS and custom CUDA kernels** instead of cuBLASLt and cuDNN | The point is size: no cuBLASLt DLL (about 460 MB on its own), nearly twice the size of the whole zip. Speed: +2 % per tile with the BF16 model and +1 % with the INT8 model, compared to cuBLASLt. Each matrix multiply is picked for its shape; some INT8 shapes that comfy-kitchen's defaults sent to a half-rate kernel now run on the full-rate one, with bit-identical output. |
| **INT8 weights stay INT8** (W8A8 on the tensor cores) | +53 % per tile compared to the BF16 model: 0.20 s instead of 0.31 s. The weights take 4.2 GB instead of 8.2 GB. |
| **FP16 VAE, accumulating in FP16** | Compared to the BF16 VAE: +34 % in the VAE (71 ms per tile instead of 94), +6 to +11 % on whole pictures. GeForce cards run tensor-core math that accumulates in FP32 at half rate, and BF16 has no other kind. FP16 accumulating in FP16 runs at full rate. Checked against a float32 VAE, it comes out closer to it than the BF16 VAE does. BF16 stays selectable (Settings > Advanced > VAE precision, or `--vae-precision bf16` in the command-line tool). |
| **Fitted tiles** (0.4.1) | Each picture gets its own tile plan. Tiles are limited by area, not by side, so they can be long or tall, and a picture needs fewer of them. Compared to 0.4.0, 4B INT8 model: +61 % on 1280 × 720 at ×1 (one tile instead of two), +43 % on 1920 × 1280 at ×1, +35 % on 811 × 525 at ×4, +32 % on 2048 × 2048 at ×2, +11 % on Full HD at ×1 (two tiles either way). Flash in tiles gains about the same. A good part of it comes from the smaller overlap, 0.10 instead of 0.25; the seams keep their texture anyway. The old 1024 grid and the tiles of 0.4.0 stay in Settings > Advanced; the grid, with the BF16 VAE, gives earlier versions' results bit for bit. |
| **Flash instead of the 4B model** | Compared to the 4B INT8 model: +43 % per tile (0.14 s instead of 0.20 s), +36 % per HD video frame, +48 % per Full HD frame. It needs 4.1 GB of graphics memory instead of 6.5 GB. For stills, the 4B model keeps more detail. |
| **The whole picture at once with Flash** (Tiles: Fitted to the picture) | The picture goes through Flash in one pass, as its authors run it, when the card has the memory: input sides up to 2048, result sides up to 8192. No tiles, no seams, and closer to the authors' results. It's for pictures that need two or more tiles; a smaller one is a single tile, which has no seams either and is faster. One pass is not the fastest way: fitted tiles take 9 to 16 % less time on large results (Tiles: Fitted tiles only). It needs more memory (15 GiB at 2048 × 2048 ×4 instead of 3.5); a card without it falls back to tiles. |
| **CUDA graphs and fused kernels** | Each tile's pass through the model is recorded once and replayed, instead of launching 640-odd kernels one by one; LayerNorm, the INT8 quantizer and GELU run as fewer, faster kernels; Flash's wavelet step runs on one team of threads. Same output bit for bit. Compared to 0.3.2: the model's part of a tile +25 % with Flash (61 ms instead of 76) and +17 % with the 4B model (126 ms instead of 147); a whole tile at ×4 +11 % with Flash, +9 % with the 4B INT8 model, +4 % with BF16; an 8192 × 8192 result +14 % with the 4B INT8 model (23.5 s instead of 26.9) and +4 % with Flash as a whole picture (13.4 s instead of 14.0). |
| **Video frames overlapped** | The next frame goes through the model while the current one is blended on the CPU, so the graphics card doesn't wait for the blend. Compared to the build just before it: +24 % per Flash HD frame, +10 % per 4B frame at 2x. With the row above, video frames gain +4 to +30 % compared to 0.3.2 (Flash Full HD: 0.351 s instead of 0.455). |
| **Tile stages overlapped** (on by default) | On each GPU the model works on one tile while the VAE decodes the tile before it and encodes the tile after it. Same output bit for bit. Compared to the same build with it off: +7 % on 1024 × 1024 at ×4 with the 4B INT8 model (25 tiles), +8 % with BF16, +4 % with Flash in fitted tiles, +5 % with the Fast VAE, +4 % on 2048 × 2048 at ×4 (81 tiles); video frames +6 to +9 %. It takes 0.22 to 0.32 GiB more graphics memory; where that isn't free, a run goes one stage at a time, and a whole picture through Flash always does. Switch it off in Settings > Engine > Overlap tile stages, or with `--tile-pipeline off` in the command-line tool. |
| **INT8 attention** (optional) | +11 % per tile compared to FlashAttention-2, +37 % compared to the authors' attention kernel (4B INT8 model, ×4, measured before the first release). Up to 0.6 dB further from the authors' results on small pictures; no difference by eye. |
| **Fast VAE, TAEF1** (optional) | Compared to the FP16 VAE: +30 % per tile with the 4B model (0.171 s instead of 0.222), +43 % with Flash (0.111 s instead of 0.159), and about 0.8 GiB less graphics memory. More on smaller cards: +33 % and +55 % on an RTX 5060 Ti. Less faithful than the VAE: see Settings > Engine below. |
| **Signals instead of LoRAs** (0.4.1) | Colorizing or restoring a photo, the whole job from loading the model to saving the file, with the same tiles both ways. Compared to the LoRAs of 0.4.0: +73 % at 5200 × 3590 (10.8 s instead of 18.7) and +34 % at 2600 × 1795 (5.3 s instead of 7.1). Every tile goes through the model once instead of twice; the coloring itself takes half a second at either size. |
| **Sliders on the graphics card** (0.5.0) | The picture follows a slider about 30 ms behind the mouse. In 0.4.2, the CPU made the whole picture again after each move, about a third of a second for a 4K result. That goes for the sliders of Touch-up, Auto contrast, Sharpen, Film grain and Fidelity. The exact picture still comes from the CPU, a moment after you stop, and the saved files have the same bytes as before. |
| **Corrections after the model** | Color fix, Fidelity, Auto contrast, Recolor strength, Film grain and Sharpen need no new upscale; Upscale reuses the preview's tiles. |
| **Models loaded once per batch** (command line, `--out-dir`) | +32 % on two pictures compared to two separate calls: 7.2 s instead of 9.5 s. |

## What it's built on

The idea came from [AGSoft Kandinsky Image SR Upscale](https://github.com/Art-xmaster/AGSoft-Kandinsky-Image-SR-Upscale), an MIT-licensed tool with only the binaries published. It had no INT8 path: 8-bit weights were unpacked into FP16 in VRAM for no good use, so the INT8 file saved disk space and nothing else. I decided to make it right. No code is shared; SR Upscale is written from scratch against the model authors' Python reference.

- **Engine:** C++ and CUDA. The transformer, the VAE, tiling and blending are written for SR Upscale. Images are read and written through Windows Imaging Component. The CUDA runtime is linked in statically.
- **[CUTLASS](https://github.com/NVIDIA/cutlass)** (NVIDIA, BSD-3-Clause): every matrix multiply, in the transformer and in the VAE, and the VAE's convolutions. Also the memory-efficient attention kernel, used when FlashAttention-2 is switched off.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** 2.7.4 (BSD-3-Clause): the default attention kernel.
- **[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)** 0.2.44 (Comfy-Org, Apache-2.0): the INT8 path. Its kernels quantize the activations and run the INT8 matrix multiplies of the INT8 model, and its SageAttention kernels do the optional INT8 attention.
- **[libwebp](https://chromium.googlesource.com/webm/libwebp)** 1.6.0 (Google, BSD-3-Clause): the lossless WebP encoder, linked in statically.
- **[libjpeg-turbo](https://libjpeg-turbo.org)** 3.2.2 (IJG License): the JPEG in which a rented GPU can send a result, linked in statically. This software is based in part on the work of the Independent JPEG Group.
- **[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter)** (Google, Apache-2.0): the small network that finds skin for Skin tones. Only its weights; the code that runs them is part of the engine.
- **[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)** (MIT): the small network that finds faces for Small face fix. Only its weights; the code that runs them is part of the app.
- **[SAM 2.1](https://github.com/facebookresearch/sam2)** (Meta, Apache-2.0): the network that finds the object you click with Fill or draw a stroke on. Only its weights; the code that runs them is part of the engine.
- **[Sky-Segmentation](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing)** (xiongzhu666, MIT): the small network that finds the sky for Fill. Only its weights, here too.
- **Windows App SDK (WinUI 3)** (Microsoft): the desktop app. Chosen for native DPI scaling and a native dark theme, with nothing foreign-looking like Qt. It ships self-contained in `res\`, so nothing gets installed.
- **[Beyond Fixed Luminance: Towards Panchromatic and Orthochromatic Image Colorization](https://arxiv.org/abs/2608.10798)** by Swarnim Maheshwari, Syed Imam Ali and Vineeth N. Balasubramanian (ECCV 2026). Not code, a paper. Early film didn't see red, so it recorded skin too dark, and a colorizer that trusts the lightness of the photo gets it wrong. The paper explains the problem and shows a way out.

Licences and notices for all of these are in `THIRD_PARTY_NOTICES.md` and the `licenses` folder.

## How to use

Get the zip from [Releases](https://github.com/speedyrulz/SR-Upscale/releases), unzip it anywhere, launch `SRUpscale.exe`. Nothing is installed; settings go into `SRUpscale.ini` beside it. The executables are not code-signed, so Windows SmartScreen may complain on the first start: More info, Run anyway. Or right-click the zip before unpacking, Properties, Unblock.

Choose where the weights go. If you already have the weights downloaded somewhere, like your ComfyUI `diffusion_models` folder, point SR Upscale to that folder (Choose folder... in the model list); it looks through its subfolders too. It tries to find the VAE automatically: in the models folder itself, then in a `vae` folder up to three levels above it, which is where ComfyUI and SwarmUI keep it. Or just click to download the weights into the tool's own `models` folder; a model download fetches the VAE too if there is none. Downloads can be paused and resumed, and each file is checked against its SHA-256 when it is done.

After that, just open a single image or a folder, or drop an image or a folder onto the main window. A preview starts in the background, one tile at a time: the tiles under the view are upscaled for real, those nearest the point you clicked first. The bar and the line below the Upscale button show how far it is, as in a run. At Fit that is the whole picture; zoom in to have only the part you are looking at made. Esc stops the preview until you move the view or change a setting. Click Upscale (Ctrl+Enter) to finish the run and save the image; the preview tiles are reused, not computed again. Esc cancels the run at once and keeps the finished tiles, so the next Upscale carries on from there. By default, the upscaled images are saved alongside the originals as `<filename>_upscaled.png`; a second upscale of the same picture becomes `<filename>_upscaled_2.png`, and nothing is overwritten. PNG is the default; Settings > Output switches to JPEG or lossless WebP.

![SR Upscale in the light theme: a black-and-white photo from the Library of Congress, before and after a ×4 upscale with Restore colors on Auto](img/light.jpg)

Tip: upscaled pictures embed the upscaling parameters, in all three output formats. If you drop a folder that mixes originals and upscales, the upscales are skipped; they are detected by the result suffix (`_upscaled` unless you changed it; numbered ones too, in any of the three output formats) or by that record (which also catches a result that was renamed). The queue says how many were skipped and offers to include them. If you drop a single upscaled picture into the window, it loads the upscale parameters (Undo puts yours back). If the original picture still sits alongside under its recorded name, and its SHA-256 matches the one in the record, it is loaded as well, so you get before and after. Without the original, the result is just shown; Use as source turns it into a normal picture to upscale again.

## The knobs and buttons

![The settings for stills, with Restore colors on Auto](img/restore-colors.png)

- **Model:** the checkpoints found in the models folder, plus the commands Choose folder... and Download models... at the bottom of the list. The line under it says what is loaded and how much GPU memory it takes.
- **Eject** (top row): unloads the model and frees GPU and system memory. Press it again, or press Upscale, to load the model back. By default the model loads when you open the first picture, video or folder, not when the program starts, so that starting it leaves a busy graphics card alone. Settings > Advanced > Load the model on demand turns that off. While *Upscale on* is set to [Rented GPU](#rented-gpu), it does not load by itself.
- **Scale:** 1x, 2x, 4x or 16x. 16x is the 4x upscale, then 4x again: a 1024 × 1024 picture becomes 16384 × 16384, so it takes time and a lot of memory, and it turns itself off when you open other pictures. The art0123 checkpoints have no 1x.
- **Passes:** 1 to 5, default 1. Upscales the picture several times, each time from the result before: 2x with 2 passes makes 4x, with 3 passes 8x. Every pass has the same Creativity and Color fix, so invented detail builds on invented detail; lower the Creativity if it gets too much. Touch-up, Recover tones, Restore colors and Small face fix come in before the last pass, Sharpen and the rest after it. There is no preview with more than one pass: click *Upscale*. The size multiplies with each pass, and so do time and memory; a result too large for the PC's memory or the file type is refused before the work begins. Not with 16x or Auto (training buckets), and not for videos.
  - **Resize to original size between passes:** off by default. Brings each pass's result back to the size the first pass started from (Lanczos) before the next one. The picture is reworked several times without growing; the last pass keeps its upscaled size, so 2x stays 2x. With *Resize before*, that is the resized size.
- **Creativity:** 0 to 8, default 4. How much new fine detail the model draws. Lower keeps the original look; higher adds pores, hair and texture, and also sharpens the noise already in the picture. Each step is one of the model authors' nine calibrated presets for the scale; there is nothing in between.
- **No Seed, no Denoise:** the model is one deterministic step, so a seed would change nothing: the same picture with the same settings gives the same result. AGSoft's Denoise mixes noise in before that step; that greys and alters the picture and removes no noise, so it is not here.
- **Fidelity:** hidden, and 0 while it is; Settings > Advanced > Show Fidelity brings it back. 0 to 1. A per-pixel mix of the upscaled result with the original enlarged with bicubic: 0 is the upscale alone, 1 is the bicubic original. Use it to tone the model down.
- **Recover tones:** Off or On, default Off. Generative recovery of blown-out highlights and clipped shadows with a [signal](#signals-and-styles) of the 4B model (not with Flash). The model sees the whole photo once at reduced size (well under a second on an RTX 5090) and says how light the lost parts should be. That is laid on the photo before it is upscaled, so the upscale can draw texture where there was only black or white. **Highlights** and **Shadows**, 0 to 1.5, set the strength: 0 is off, 1 as generated, above 1 exaggerated; moving them makes a new upscale. Black-and-white and sepia photos keep their own tint. Fully clipped areas hold no information, so what appears there is generated, not recovered: cloth, grass or boards that look right but may never have been there. Film grain and printing dots in the lifted parts come out stronger too. A white background can turn slightly grey: check the result and lower Highlights if it does. Works together with Restore colors: the tones are recovered first, then the colors are painted on the photo with its tones recovered.
- **Restore colors:** Auto, Always or Never, default Never. Gives black-and-white photos colors, and paints faded and tinted ones anew. The 4B model looks at the whole photo once, at 1024 px, and decides on the colors; they go on a black-and-white copy of the photo, and the upscale puts them inside the lines. **Auto** does it only where it's needed: black-and-white, sepia and clearly faded photos. Good color photos are left alone. **Always** paints every picture, good color photos included. A change makes a new upscale. Not with Flash, and not for videos. At 1x, the colors can run over the edges a little, because the upscale signal works at 2x and 4x only. How it works: [COLORIZE.md](COLORIZE.md) and [RESTORE.md](RESTORE.md#restoring-colors).
  - **Color model:** who does the painting. *Modern colors* has the look of modern photos, *Vintage colors* that of old color film, *Slide film colors* that of color slides. Vintage colors also learned the colors of school and army uniforms. Each of them does black-and-white photos and faded ones. [Styles](#signals-and-styles) come below them, once there are any.
  - **Blurry prints** and **Black and white** are in the same list, but they do more: they redraw the photo, not just its colors, and they do it with every photo, on Auto, too. *Blurry prints* is for blurred, grainy and scratched prints. A blurred print is drawn anew as freely as the model can, whatever Creativity says; Creativity then sets how much detail the upscale adds, over a gentler range. *Black and white* takes the colors off and puts the tones right.
  - **Treat as:** Auto, Black-and-white or Color. How the model gets the photo. **Black-and-white** takes its colors and toning off first, so the model starts from nothing but light and dark; it then colors every photo, good color photos included, even with Restore colors on Auto. **Color** leaves them on, sepia too. **Auto**, the default, picks one of the two for each photo and shows which: black-and-white and sepia photos go as Black-and-white, all others as Color, faded ones too. The signals for blurry prints and for black and white have rules of their own; what you read in the list is what they get. It also decides what your [strokes](#touch-up) do. A photo without any color is always black-and-white. There is nothing to keep.
  - **Auto contrast:** 0 to 1, default 0.5. Fading eats contrast, too, and the model has an opinion about that. This is how much of it a faded or tinted photo gets; at 0, it keeps its own tones. Black-and-white photos keep theirs anyway, except with Blurry prints and Black and white, where it works on every photo. Moving it makes no new upscale.
  - **Film grain:** 0 to 1, default 0, only with Black and white. Keeps the photo's own film grain, without the dust. Moving it makes no new upscale.
- **Small face fix:** On or Off, default On, for photos only. Finds faces too small to come out well and draws them again, larger. Small means a head, hair included, under 20 pixels in the photo at 4x, or under 40 at 2x. A rebuilt face is a guess. Only heads and hair are replaced, everything around them stays as it is; the line at the bottom says how many there were, if any. Faces that are out of focus stay as they are.
- **Red eye removal:** On or Off, default Off, for photos only. Makes pupils that the flash has turned red dark again, and keeps the glint in them. It looks only in faces, people's, not pets', and changes only the pupils, before the upscale, so a change makes a new one. The line at the bottom says how many eyes were fixed. No model draws anything here. A photo with 16 bits per channel is upscaled from 8 when an eye in it was fixed. It works for rented GPUs, too.
- **Skin tones:** Off, Auto, Low, Medium or High, default Auto. Tones down oversaturated skin and leaves the rest of the picture alone. Auto acts only when it sees a clear face and the skin is too strong; the line below says what it did. Low, Medium and High act on any skin they find. It works on every still, colorized or not, with either model, and a change makes no new upscale. If all the colors are too strong, not just the skin, that's what [Recolor strength](#advanced) is for.
- **Sharpen:** 0 to 2, default 0.20, applied after the model. **Method:** Edge-aware (bilateral), the default, sharpens texture and fine detail but leaves strong edges alone, so they get no halo; Unsharp mask is the classic, at a 0.5 px radius; Deconvolution reverses a slight blur; High pass works at a wider radius (2 px), so it adds local contrast more than crispness; Wavelet / multiscale sharpens three scales of detail, the finest the most.
- **Color fix:** None, Wavelet or AdaIN. Pulls the colours back to the original's if the model shifted them. Wavelet takes the colours from the original and keeps the model's detail; AdaIN matches the per-channel average and contrast of the whole picture, so on a partial preview it is approximate until every tile is done. On a photo painted by Restore colors, Wavelet corrects the lightness only.
- Color fix, Fidelity, Auto contrast, Recolor strength, Skin tones, Sharpen and Film grain are applied after the model, in that order, so changing them shows without a new upscale (Recolor strength: with one exception, see [Advanced](#advanced)). A result's parameter record keeps them all, together with the signals or styles that were used, and opening the result again restores them.
- **Resize before:** shrinks or enlarges the source before the upscale. Mode: by width, height, width and height, longest side or shortest side. Fit (width and height only): proportional, stretch or crop. When: always, only if larger, only if smaller. The line under it shows the resulting sizes.
- **Resize before > Auto (training buckets):** makes each picture fit a bucket of a LoRA trainer, for training sets. See [TRAIN.md](TRAIN.md).
- **Resize back to original size:** off by default. The finished upscale is saved and copied at the original's pixel dimensions (Lanczos): the model's detail and clean-up without a larger file. The viewer still shows the full upscale; once that has left memory, it shows the smaller saved file, enlarged. If Resize before crops the picture, the result gets the size of the part kept. Not with Auto (training buckets), and not for videos.
- **Files in parallel:** 1 to 8, default 2. How many files are in flight in a batch: decoded ahead and written behind while the GPU works on one. The GPU still upscales one file at a time; 2 keeps it busy, more rarely helps.
- **Save automatically:** on by default. Off, nothing is written until you use Save as (Ctrl+S); SR Upscale asks before Clear all or closing the window throws such results away.
- **The viewer:** click toggles between Fit and 100 %, drag pans, the wheel zooms up to 400 %. Drag the divider to compare before and after; hold B to see the whole "before". Click **Before** or **After** to swap the sides, so that the result is on the left; the program remembers it. Right-click to see the upscaled side alone, without the divider and the labels; another right-click brings both back. While a tool of Touch-up is chosen, a click draws; hold Space or use the middle button to move the photo.
- **Undo and redo:** Ctrl+Z and Ctrl+Y step through the last 100 changes of the picture shown, settings and touch-ups. When you go to another photo, the steps of the settings go; those of a photo's touch-up stay as long as it is in the queue. Opening other files replaces the queue. The upscales you've already made come back at once, and an unfinished one goes on from where it stopped. They are kept in RAM, fewer of them when it runs short, and they go when you show another file. Settings > Advanced > Earlier versions to keep sets how many are kept when a setting changes (0 to 20); with 0, going back to earlier settings upscales again.
- **Shortcuts:** Ctrl+O open, Ctrl+Shift+O open folder, Ctrl+S save as, Ctrl+Enter upscale, Esc cancel (a rented GPU is stopped with the button only), Ctrl+C copies the result, Ctrl+V pastes a picture into the queue. With a drawing tool of Touch-up, `[` and `]` change the size, and Shift with them the feather; with Brush and Fill, Ctrl+click picks a color. Right-click a queue row for Show in folder, Remove and Clear all.

### Touch-up

The **Touch-up** button in the top row (Alt+H) opens a panel on the right. It's for photos, not for videos. A photo with a touch-up is upscaled on this PC only, not on a [rented GPU](#rented-gpu). Everything you do there goes on the photo before the upscale, and only the tiles that change are made again (with Flash in one pass, the whole photo).

**Brush and Fill don't paint. They ask.** On a photo that Restore colors treats as black-and-white, the 4B model gets the photo with your strokes on it, see-through like thin paint, and colors that picture. Only the thing you painted is taken from it. The Before side shows the strokes in full color, so that you can tell a khaki from a brown. What you see is all its own work. So pick a color, draw a stroke on a thing, and the model gives that thing the color, with its own idea of where the thing ends. So don't paint to the edges; one line along the sleeve will do. Fill does the same with one click: a small network finds the object, and Small, Medium or Large says how much of it you meant. Click the sky, and Medium and Large also take what shows between branches and wires. A look takes about half a second on an RTX 5090, a little more for the first one on a photo. Only the color changes; light and dark stay as they are in the photo. The things you didn't paint stay as they were. A look that has not learned about strokes may leave a stroke a stroke; the panel says so then. It works on any other still as well: on a black-and-white photo without Restore colors, or on a color photo with the wrong tie. There, a stroke changes only the thing you paint.

It's a model, so it doesn't always listen. Sometimes the color spills onto the next thing, sometimes it stops halfway. And there is no Gray for black-and-white photos: the model can't tell gray paint from a gray photo. The **Eraser** takes your paint off again. A second stroke of the same color helps with the rest. With Flash, there is nobody to ask: the color is laid over the photo exactly as you paint it, and the panel says so.

- **Hint color** (for Brush and Fill)**:** a set of colors, five of your own, or a color picked from the photo (Ctrl+click). A click on the big color or on **+** opens a picker, a double-click on one of your colors opens it with that color; OK uses the new color, Add to your colors keeps it as well. Right-click one of your colors to remove it, or **+** to remove them all. Light and dark stay as they are in the photo: the same red is dark on a dark coat and light on a light one. **Brightness** and **Saturation** make another shade of the color; a darker color is a duller one in the photo, so a dark orange makes a brown. **Strength** is there for color photos only: it's how much of the new color goes over the photo's own. On black-and-white photos, Saturation says how strong the color is. Some looks bring their own set of colors, which are typical of them; the set changes when you choose such a look for a black-and-white photo, and the color you're painting with stays, except for Gray, which is for color photos only.
- **Strokes over each other:** a new stroke covers what is below it. The same color again only covers more. To change a color, paint over it roughly: when more than half of the old stroke is covered, the new color wins. Two colors on one thing: on a color photo each keeps its place. On a black-and-white photo the model usually blends them.
- **Hold** (the chain button beside the color): a new color is for what you paint next; what is there stays as it is. With Hold pressed, a new color or strength also changes what you have just painted in one color: a flag and a tie, both red, turn blue together, and so do three strokes on one coat. It is one step for Undo.
- **Dodge and Burn** lighten and darken where you paint. No AI in there.
- **Whole photo:** Auto levels, Brightness, Contrast, Highlights, Shadows, Saturation, Vibrance, Warmth and Tint. Saturation turns all colors up or down; Vibrance goes for the pale ones on the way up, easy on the skin, and for the loud ones on the way down. No AI here either, and nothing that is lost comes back; for that, there's Recover tones. If the file has 16 bits per channel, the sliders use all of them. Drag one, and both sides follow at once; the new tiles are made when you let go.
- **Size** is the width on the screen, so zoom in for finer work; `[` and `]` change it, with Shift they change Feather. Hold Space, or use the middle button, to move the photo while a tool is chosen.
- **Show original** shows the photo on the Before side as it is in the file. Off, that side shows it with your touch-up. After always shows the result.
- **The panel remembers** the tool, its size and feather, the colors, Hold, and which groups are open, from one photo to the next and after a restart. The sliders for the whole photo belong to each photo.
- **Undo** takes back the last 100 steps of a photo, strokes and sliders alike. Each photo keeps its own touch-up as long as it is in the queue.
- **Saved pictures keep it.** The strokes are in the record of the result, not in a separate file. Open the result with the original beside it, and you can go on where you stopped. If you close the program, remove the photo or open other files with a touch-up that is in no saved picture, it asks first. **Never ask again** in that question turns it off; Settings > Advanced > Show all warnings again turns it back on.

### Signals and styles

A *signal* is a small change to the settings of the 4B model: 896,000 numbers, 1.8 MB. The model itself stays as it is, and nothing runs beside it. The program comes with eight of them, in `res\signals`:

- **Modern colors 4, Vintage colors 4 and Slide film colors 4** paint the photo (Restore colors). They follow your strokes. The files kept their names, so that a new version replaces the old one: Modern colors 4 is `signal-modern-2.safetensors`.
- **Blurry prints 4 and Black and white 2** redraw it (Restore colors, too). Blurry prints is twice the size: it has a second set of numbers just for letters and badges.
- **Tones 2** says where the photo should be darker or lighter (Recover tones).
- **Color strokes 3** gives a thing in the photo the color of your stroke on it ([Touch-up](#touch-up)). You don't choose it; the program does.
- **Upscale of painted photos 3** is on during the upscale of a painted photo and keeps the colors inside the lines. You don't choose it; the program does.

*Styles* are the next step: small LoRAs, each with a look of its own. The style paints the photo, the upscale signal does the rest. There are none yet. When there are, you will find them, and new signals, under Settings > Models > Choose adapters, which lists what is on [huggingface.co/aoleg/colorize](https://huggingface.co/aoleg/colorize) and works with your version. New ones appear there without a new version of the program. Each file is checked against the SHA-256 the page gives for it.

What a signal is, how the signals were trained and what comes out: [COLORIZE.md](COLORIZE.md).

**Coming from 0.4.0 or earlier?** The LoRAs, DDColor and the small color models are not used any more. If you unpack the new version over the old one, their files stay, and you can delete them:

- the folder `res\adapters`, all of it;
- the folder `res\colorize`, all of it;
- in `res\color`, everything except `faded-prints-1.safetensors`. Auto needs that one to tell a faded photo from a good one.

From 0.4.1 or 0.4.2, two files in `res\signals` can go: `signal-modern-1.safetensors` and `signal-vintage-2.safetensors`.

## Settings

The gear at the top right.

### Engine

![Settings, Engine](img/settings-engine.png)

- **INT8 attention (approximate, faster):** off by default. Runs attention on the INT8 tensor cores (SageAttention): Q and K are quantized to INT8 per block and V per channel, with the softmax kept in float32. About 11 % faster per tile on an RTX 5090 with the INT8 model, 8 % with BF16. It is not the reference's arithmetic: it measures up to 0.6 dB further from the reference on small pictures, and a side-by-side check by eye found no difference.
- **FlashAttention-2:** on by default. Off, the reference's own (memory-efficient) attention kernel runs instead; same quality, slower.
- **Fused INT8 kernels (INT8 models):** on by default. Off, an INT8 model is expanded to BF16 when it loads, the AGSoft way: it then needs as much GPU memory as the BF16 model. Greyed out for a BF16 model.
- **Fast VAE (TAEF1):** off by default. Each tile goes into the model's latent space and back through TAEF1, a tiny stand-in for the VAE (2.5 million weights instead of 84 million). A tile takes about a quarter less time with the 4B model and a third less with Flash (INT8 files, ×2 or ×4: 0.52 s instead of 0.69 s and 0.31 s instead of 0.48 s on an RTX 5060 Ti; 0.59 s instead of 0.80 s and 0.45 s instead of 0.66 s on an RTX 4060 Ti, against the FP16 VAE), and the engine needs about 0.8 GB less graphics memory. TAEF1 always runs in BF16, as in the reference; VAE precision does not apply to it. The 4B model itself does the same work, but it was trained with the VAE, not with TAEF1: results come out slightly darker (by up to about 6 levels out of 255 in tests, most on dark pictures), fine detail comes out grainier, and flat areas can show faint blotches. That is TAEF1's doing, not SR Upscale's: the model authors' own pipeline with TAEF1 gives the same pictures. Color fix: Wavelet undoes the darkening (in the same tests, the brightness then matches the VAE's within 0.05 levels). Flash does not darken with it: its own wavelet step takes the colours from the bicubic enlargement (mean brightness within 0.06 levels of the VAE's in tests). The first time it is turned on, `taef1.safetensors` (10 MB) is downloaded into the VAE folder and checked against its SHA-256; the model then loads again with it. A result records which VAE made it (`info` shows `taef1`).
- **Tile overlap:** 0.10 to 0.75 of a tile, default 0.10 (0.25 in 0.4.0 and earlier). How far neighbouring tiles overlap at least, so their seams blend. More overlap means more tiles and a longer run. The two older kinds of tiles (Settings > Advanced > Tiles) go down to 0.05.
- Changing any of these discards the tiles already computed.
- **Overlap tile stages:** on by default. While the model works on one tile, the VAE decodes the tile before it and encodes the tile after it, on the same card. Same pixels. It gave 4 to 8 % per picture and 6 to 9 % per video frame on an RTX 5090 when it came out in 0.3.4; with the kernels and tiles of today, pictures gain next to nothing from it on that card, and the largest tiles can even lose a few percent. Slower cards may differ, so try it both ways. It takes 0.22 to 0.32 GiB more graphics memory; when that memory is not free, the run goes one stage at a time. A whole picture through Flash always goes one stage at a time.
- **Graphics cards:** the NVIDIA cards in the PC, by name and memory; tick the ones to use (default: the first card). With several ticked, each card holds its own copy of the model, so each needs the free memory the model needs, and the cards share the tiles of every picture, each taking the next tile when it finishes one. The program then also uses more RAM: with the INT8 model and two cards, about 12 GB at its peak instead of 6 GB. Cards of different models compute slightly different pixels (a change about as small as switching FlashAttention-2 off), so a picture done on several cards is not bit-for-bit the same as one done on a single card, or as the same picture done again. A card the engine cannot use (older than RTX 30) is shown greyed out. Changing the cards reloads the model; tiles already computed are kept. The choice is remembered per card, so it still holds when the cards are numbered differently.

### Models

![Settings, Models](img/settings-models.png)

The models folder (Default puts it back to `models` beside the program) and the VAE folder (Find automatically searches again). Below them, what was found. Download has the official files that are still missing, with the GPU memory each of them needs. TAEF1 is listed once it is in the VAE folder, or while Fast VAE is on and it is not. Scan again picks up files copied in while the app runs. Choose adapters lists the signals and styles you can download (see [Signals and styles](#signals-and-styles)), and later versions of the selection model that Fill in Touch-up needs (saved in `res\selection`). The first one comes with the program.

### Output

![Settings, Output](img/settings-output.png)

Where results go: beside the image, in one folder, or in a copy of the folder tree. In one folder, the subfolders of a folder you dropped are recreated under it, so files with the same name do not collide. The suffix is `upscaled` by default; files ending in `_<suffix>` are skipped when you drop a folder.

**In a copy of the folder tree** is made for image sets, such as a training set with captions: the companion files come along, and a stopped run goes on where it left off. See [TRAIN.md](TRAIN.md).

**Save black-and-white sources as greyscale** (off by default): when the source is black and white, the result is saved with one channel (an 8-bit greyscale PNG, a one-channel JPEG; WebP has no grey mode and stores the same value in R, G and B). The model adds a slight tint to such pictures; this takes it out, and the files are smaller. Toned prints (sepia, cyanotype) count as black and white, and their tone is dropped on purpose: what decides is whether colours differ at the same brightness, which a single overall tint does not do, or whether the picture holds more or less of one tone and never its opposite, as an unevenly toned print does. A strongly coloured photograph of mostly one hue (sea and sky) can now and then be taken for a toned print. A picture that a colorizer has coloured keeps its new colours, and so does a photo with color from Touch-up; one with Saturation at -100 there counts as black and white. It applies to every place results go and to Save as.

The file format: PNG (the default), JPEG or WebP (lossless). It can also be chosen in the main window, above the Upscale button.

- **PNG** is lossless.
- **JPEG** makes much smaller files. JPEG quality (1 to 100, default 95) appears when JPEG is chosen. Colour is kept at full resolution (4:4:4, no chroma subsampling). There is also less to download from a [rented GPU](#rented-gpu).
- **WebP (lossless)** keeps every pixel like PNG, in a file usually smaller (by 25 to 32 % on upscaled photographs), and saves quickly (about 0.2 s for 4 megapixels, writing included), but is limited to 16383 pixels on a side. Windows 10 needs the WebP Image Extension from the Microsoft Store to show WebP files; Windows 11 has it.

Every result stores the settings it was made with, whatever the format, so opening it again restores them: a PNG in a text chunk of its own, a JPEG or WebP in its XMP metadata, beside the source's own (other programs show and decode the file as usual). Save as offers all three types, whatever is set here; a name typed with `.png`, `.jpg` or `.webp` is saved in that type.

### Theme

- **Look:** *Ink*, the default, has black panels in the dark theme and white ones in the light theme, with a strong contrast for whatever is chosen. *Standard* is plain Windows 11.
- **Color:** the color of the main button, the sliders and the switches. Red (the default), Blue, Teal, or Gray, which is the one for judging the colors of a photo. *Windows* takes the accent color you have set in Windows.

Both change at once. Dark (the default), light or Windows' own is up to the three buttons at the top right of the window.

### Advanced

- **Tiles:** how a picture is cut. A restored picture uses the tiles it was made with, those of earlier versions too. One made in several tiles with the 4B model in 0.4.1 or 0.4.2 comes out slightly different now: each tile gets the photo's brightness, so no edges show between tiles in an even sky.
  - **Fitted to the picture** (the default): tiles follow the shape of each picture, so fewer are needed. With Flash, a picture that needs two or more tiles goes through in one pass instead, when the graphics card has enough free memory.
  - **Fitted tiles only:** the same, but always in tiles. With Flash, that's faster.
  - **1024 grid:** the tiles of the earliest versions, to repeat an old result. Set Tile overlap back to 0.25 as well.
  - **Fitted, 0.4.0 and earlier:** in the list only while it is in use. Open a result made with those tiles, and they are set for you, with its overlap.
- **Recolor strength:** 0 to 100, default 70. How strong the colors are in photos painted from their own faded or tinted colors; at full strength, those tend to come out oversaturated. With Blurry prints, it works on every photo; other black-and-white photos always get the full strength. A change makes no new upscale, except with Saturation, Vibrance, Warmth or Tint of [Touch-up](#touch-up), which go on top of the colors before the upscale.
- **Show Fidelity:** off by default. Adds the Fidelity slider (see above).
- **VAE precision:** FP16 (faster, the default) or BF16. FP16 takes about a quarter less time in the VAE. A change reloads the model and discards computed tiles; an unfinished video continues only with the precision it was started with. A restored picture uses the precision it was made with.
- **Crash log:** off by default. Without it SR Upscale keeps no logs, except the short record of each run on a [rented GPU](#rented-gpu). On, `SRUpscale.log` beside `SRUpscale.exe` records what is known when the app ends unexpectedly: the time, the app, engine and Windows versions, the error and the program part it happened in (also when Windows ended the program itself, found in the Windows event log at the next start), with paths in error messages left out. The next start then says the app closed unexpectedly, with a button that shows the log. It stays on your PC, is kept under 256 KB, and is written nowhere else: when the program's folder cannot be written (for example under Program Files), the switch goes back off and says why; move SR Upscale to a folder you can write to if you want the log. While a window is open with the log on, it keeps a small hidden `SRUpscale-<number>.running` file beside the log, removed when the window closes. Turning it off stops it at once; the log stays until you delete it.

Settings for *Resize before > Auto (training buckets)*, which prepares a set for training a LoRA. They and the mode itself are described in [TRAIN.md](TRAIN.md).

*Show SR Upscale in Explorer's Send to menu* adds an entry for this copy of SR Upscale to the Send to menu, and turning it off removes it. Select pictures or folders in Explorer, right-click, Send to, SR Upscale.

## Batch mode

It just works. Drop or open a folder, click Upscale, and it goes through every image in it, subfolders included. Earlier results are skipped (see the tip above), and so is a copy of a folder tree found beside its source folder (`pick_upscaled` beside `pick`); the status line says so. For a set to be upscaled into a copy of itself, with captions and other companion files, and to be stopped and continued later, choose *In a copy of the folder tree* in Settings > Output (see [TRAIN.md](TRAIN.md)). A file that fails is marked in the queue and the run moves on to the next one. Files dropped during a run are added to the end of the queue; a run on this PC does not include them, so click Upscale again when it ends (for a run on a rented GPU see [below](#rented-gpu)).

There is one window per copy of SR Upscale. Starting it again while it is open, or sending files to it from Explorer (Send to, see Settings > Advanced), adds the files to the open window's queue and brings it to the front, also during a run. Windows limits a command line to about 32,000 characters, so for a selection of many hundreds of files, send their folder instead. The progress shows on the taskbar button too, and the PC does not go to sleep during a run.

Supported formats are whatever Windows itself can open: JPEG, PNG, TIFF, BMP, GIF, WebP, JPEG XR and ICO out of the box; HEIC, AVIF and camera raw files once the matching image extension from the Microsoft Store is installed. Only the first frame or page of a multi-frame file is used. EXIF orientation is applied, and colour profiles (RGB, grey and CMYK) are converted to sRGB. The output is an 8-bit sRGB image without transparency: PNG by default, or JPEG or lossless WebP (Settings > Output).

## Rented GPU

Pictures can be upscaled on a GPU rented from [vast.ai](https://vast.ai) instead of the one in your PC: choose *Upscale on: Rented GPU* above the Upscale button. No model has to be downloaded here, the rented machine fetches its own. While *Rented GPU* is chosen, no model is loaded on your own graphics card either, so there are no previews; one that is already loaded stays (*Eject* unloads it), and videos and colour steps that run on this PC still load it. You need a vast.ai account with some credit, an API key with the permissions `instance_read`, `instance_write` and `misc` (enter it in Settings > Remote), and Windows' OpenSSH client.

- **What it costs:** nothing is rented before you have seen the machine, its price per hour and an estimate for your pictures, and clicked *Rent and upscale*. vast.ai charges your account for the time the machine exists, starting up and downloading the model included, and for traffic. By default a machine costs at most $0.50 an hour and a run ends at $2.00, or after 4 hours; both amounts are in Settings > Remote. The limit per run is SR Upscale's own count, not a cap at vast.ai: vast.ai's bill can differ, and the limit works only while SR Upscale runs and the machine can be destroyed. The estimate is only an estimate. If the chosen GPU is taken or does not work, another one may be used, within the limits the dialog names. Pictures you add while a run is going join it without a new question, within the same limits; those that need another model or a step only this PC can do wait.
- **How much is downloaded** depends on *File format*. For PNG and WebP, a result comes with more precision than the file will have, for what is still done to it on this PC (*Sharpen*, *Color fix*, *Skin tones*). That makes about 4 bytes a pixel, or about 1 GB for the largest results. For JPEG it comes without the extra precision, about a quarter as much. If the program on the rented machine can do it (a version after 0.6.0; SR Upscale asks), it sends a JPEG itself, about a seventh as much: of a higher quality than your *JPEG quality*, since the file is still made here, and only for pictures that are saved automatically. What counts is the format and JPEG quality set when a picture is added to the run: its result is saved that way even if you change them meanwhile. A result fetched for JPEG can still be saved as PNG with Save as, but it is then a little less exact than one fetched for PNG.
- **The machine is destroyed** right after the last picture, when you click *Stop and destroy*, and when you close SR Upscale. The first click on *Stop and destroy* still fetches results that are finished, for at most about three minutes, while you pay for the machine; *Destroy now* skips that.
- **What can go wrong and what happens:**
  - SR Upscale ends in another way (a crash, Task Manager, Windows shutting down or restarting), the PC is put to sleep or the connection dies: a running machine is set to destroy itself after 15 to 30 minutes without contact, and after 4 hours in any case; pictures not yet fetched are lost. SR Upscale warns you when a connected machine reports that it cannot do that, or does not say whether it can. After a crash or a restart of the PC, the next start says that the run was interrupted and, if it is known, how many pictures were saved.
  - A machine that has not finished starting cannot destroy itself yet: after such an interruption, start SR Upscale again or check [vast.ai](https://cloud.vast.ai/instances/).
  - Destroying cannot be confirmed: a bar says so. Leave SR Upscale open, or destroy the machine on [vast.ai's own page](https://cloud.vast.ai/instances/).
  - A machine was left behind: at the next start SR Upscale looks for it and shows it in a bar at the top. It does not destroy it by itself: click *Destroy* there, or destroy it at vast.ai. If you close SR Upscale while it is shown, you are asked first.
  - The key in Settings > Remote was changed while a machine may still be running: a key of another vast.ai account cannot show or destroy it. SR Upscale keeps its note and rents nothing new until you enter the earlier key again, or click *It is gone: forget it* after checking at vast.ai.
  - Your credit runs out: the run stops, and results already received are kept. Add credit on [vast.ai's billing page](https://cloud.vast.ai/billing/).
  - A result has arrived and cannot be saved, or this PC does not have the memory to take it in: it stays in memory while SR Upscale is open, and the machine does not wait for it. Make room on the disk, or close other programs, and click *Upscale*: it is saved, and nothing is rented for it. A result that this PC does not even have the memory to receive is lost. After two results in a row that could not be received or saved the run is ended.
  - You change the settings and click *Upscale* while such a result is not saved: SR Upscale asks before the new run replaces it. *Save first* saves it with the settings it was made with and then starts; it is not offered with automatic saving off, for pasted pictures, or when the results go into a copy of the folder tree. Removing the picture or clearing the list asks too.
- **A record of each run:** for every run on a rented GPU, SR Upscale writes a small text file with the times, the machine, the price and any errors, never picture names, pictures or keys. The last 20 are kept in `%LOCALAPPDATA%\SRUpscale\runs`, which *Settings > Remote* opens. They stay on your PC.
- **What is sent:** to the rented machine, over SSH, the pixels of your pictures and the upscaling settings; to vast.ai, your key with each request, the search (with up to 1,000 numbers from your file of ignored machines) and, for a rental, a one-time public SSH key and a label with random IDs. File names and photo details such as place and date are not sent. The machine belongs to someone else, who could look at your pictures: do not send what must stay private.
- **Where the key is:** in Windows' Credential Manager, not in `SRUpscale.ini` or any other file of SR Upscale. *Remove* in Settings > Remote deletes it.
- **Only on this PC:** videos, 16x, more than one *Pass*, *Recover tones*, *Restore colors*, *Small face fix* and [Touch-up](#touch-up). The coloring with signals and styles, those that draw a photo anew too, is left out of rented runs: with it or *Recover tones* switched on, SR Upscale asks whether to upscale without it this once. Rented results are made without *Small face fix*. A photo with a touch-up is not sent: it stays waiting in the queue. *Skin tones* is done on this PC when the result arrives, so it needs an NVIDIA card here; without one the results are made without it.
- **Limits:** the official INT8, BF16 and Flash models only, pictures up to 67 megapixels, results up to 268 megapixels. Machines you never want to rent can be listed in a text file of vast.ai machine numbers (Settings > Remote). Every whole number in that file counts as a machine number, so use a file that holds nothing else; if it cannot be read, nothing is rented. Of two copies of SR Upscale open at once, only one can rent.
- **Try it at no cost:** double-click `SR Upscale test mode.cmd` in the program's folder. The window title must say *SR Upscale - TEST, nothing is rented*; if it does not, do not rent from that window. Choose *Upscale on: Rented GPU* as usual. No key is needed, and the results are made up: your picture only enlarged, with broad stripes over it, saved with `_TEST` in the name. What you change about renting there, such as the price limits, is not kept. Pictures added by *Send to*, or dropped on the program itself, go to a normal window, so drag them onto the TEST window.

## The command-line tool

`srupscale-cli.exe` sits next to the app and runs the same engine. It does one picture per call, or a whole batch with `--out-dir` (below), with no model search: you give it both model files. `--vae` takes the VAE or TAEF1 (Fast VAE above).

```
srupscale-cli upscale <input image> <output image> --transformer <file> --vae <file> [options]
```

The output's extension sets the file type: `.png`, `.jpg` or `.jpeg` (JPEG, 4:4:4) or `.webp` (lossless WebP, at most 16383 pixels on a side). Any other extension is refused. All three carry the parameter record (see `info`).

- `--scale 1|2|4`: default 4 (the app's default is 2x).
- `--creativity 0..8`: default 4.
- `--overlap 0.1`: the least tile overlap, as a fraction of a 1024 px tile: above 0 and below 1; fitted tiles take at least 0.1. The default was 0.25 in 0.4.0 and earlier.
- `--tiling auto|area|fitted|grid1024|whole`: `auto` (the default) uses tiles that fit the picture, but with Flash it takes a picture that needs two or more of them whole, at once, when the card is large enough (by its total memory) and the picture is within Flash's limits (input sides up to 2048, result sides up to 8192). `area` always uses the tiles; `whole` asks for the whole picture (Flash only, refused for the 4B model). `fitted` is the tile plan of 0.4.0 and earlier (add `--overlap 0.25` to repeat an old result), and `grid1024` is the 1024 grid of still earlier versions (see Tiles above).
- `--attention flash2|mea|int8`: FlashAttention-2 (default), the reference's own kernel, or INT8 attention.
- `--int8 fused|dequant`: for INT8 checkpoints. `fused` (default) keeps the weights in INT8; `dequant` expands them to BF16 at load.
- `--vae-precision fp16|bf16`: the VAE's arithmetic. `fp16` (default) is faster; `bf16` gives the results of versions before the FP16 VAE. The `video` command takes it too.
- `--tile-pipeline on|off`: overlap tile stages (see Overlap tile stages above), default `on`; the pixels are the same either way. The `video` command takes it too.
- `--gpu 0|1|0,1|all`: the CUDA device(s) to use, numbered as `srupscale-cli gpu` lists them; default 0. With several, each loads the models and they share the tiles (see Graphics cards above), and the run ends with each card's tile count and time per tile.
- `--small-faces`: Small face fix. Finds faces too small to come out well and draws them again, larger. A rebuilt face is a guess. Off by default, unlike the app, so scripts keep getting the results they had. For photos, at 2x and 4x, with the 4B model; anywhere else it stops with an error. It works with `--out-dir`, too.
- `--red-eye`: Red eye removal. Makes pupils that the flash has turned red dark again before the upscale, in the faces it finds. Off by default. For photos, at every scale and with both models, with `--out-dir`, too.
- `--quality 1..100`: JPEG quality, default 95. Refused for PNG and WebP output.
- `--metadata`: copy the source's metadata into the result: EXIF, XMP and text into a PNG, EXIF and XMP into a JPEG or WebP. Off by default, unlike the app.
- `--no-record`: write the result without the parameter record. The "edited with AI" field (see What it writes and sends) always stays in, with `--no-record` and without `--metadata`, too.
- `--colorize <signal or style>`: paints the photo before the upscale, black-and-white or faded, as Always in the app (4B model only). The signals are in `res\signals`, such as `res\signals\signal-vintage-3.safetensors`. `--colorize-strength 0..2`: how strong the colors are, default 1 (0 is grey). `--contrast 0..1`: Auto contrast in the app, default 0.5. `--film-grain 0..1`: Film grain in the app, default 0, only with `signal-bw-2.safetensors`.
- `--upscale-adapter <signal>`: goes with `--colorize`: `res\signals\signal-upscale-3.safetensors`, which keeps the colors inside the lines. The app uses it on its own; here you name it, or the colors run over the edges.
- `--tone <signal>`: Recover tones, with `res\signals\signal-tones-2.safetensors`; `--tone-highlights 0..2` and `--tone-shadows 0..2` (default 1). The tones are recovered before the upscale. With `--colorize`, the colors are chosen on the photo with its tones recovered.
- `--grey auto|yes|no`: for both: whether the photo is a black-and-white or toned one. If it is, `--tone` keeps its tint, and `--colorize` doesn't show the tint to the model. `auto` (the default) measures it. Blurry prints sees the toning unless you say `yes`.
- `--adapter-vae <file>`: the official VAE, which the signals and styles need when the upscale runs with TAEF1.

An existing output file is overwritten, but never the input picture: an output path that names the input is refused. An option the command does not know (a typo such as `--sacle`), or a value that is not a number or is out of range (`--scale 2.5`, `--seed x`), stops it with an error and exit code 2. Fidelity, Skin tones, Recolor strength, Sharpen, Color fix, 16x, Passes, Touch-up, the Auto of Restore colors, Resize before and Resize back to original size are app-only. Ctrl+C stops a run within a fraction of a second. Notes about colour profiles go to stderr, and the timings and GPU memory use go to stdout.

```
srupscale-cli info <file.safetensors | result.png|.jpg|.webp> [...]
```

Tells you what a model file is and whether it can be used. Given a PNG, JPEG or WebP written by SR Upscale, it prints the stored record. The exit code is 1 when a file is not usable.

```
srupscale-cli gpu
```

Lists the CUDA devices with their compute capability and memory, and marks the ones that are not supported. These are the numbers `--gpu` takes; CUDA may number the cards differently from other tools such as nvidia-smi. Running `srupscale-cli` with no arguments prints the usage and the same list.

```
srupscale-cli tone <input> <output.png> --model <tones signal> --transformer <4B file> --vae <file> [--highlights 0..2] [--shadows 0..2]
```

Recovers tones without upscaling, as Recover tones in the app.

Other commands and options in the usage text are for development.

### Batches from the command line

```
srupscale-cli upscale <file or folder> [...] --out-dir <folder> --transformer <file> --vae <file> [--suffix upscaled] [--type png|jpg|webp] [--recursive] [--overwrite] [options]
```

Upscales every picture given, and every picture in the folders given, into the output folder, with the models loaded once (each separate call loads them again, which takes several seconds). The upscale options above apply to every picture; `--colorize`, `--upscale-adapter`, `--tone`, `--contrast`, `--grey`, `--out-tensor` and `--identity` are for one picture and are refused here.

- Folders are scanned for every type Windows can open, as in the app, in Explorer's order. Earlier results (`*_upscaled.*` with the default suffix) are left out. `--recursive` scans subfolders too and mirrors them in the output folder; reparse points (junctions, links) are not followed, and the output folder is never scanned.
- Each result is named `<name>_<suffix>.<type>`: `--suffix` defaults to `upscaled`, `--type` to `png` (`--quality` goes with `jpg`). Two pictures that would get the same name (`photo.jpg` and `photo.png`) get `_2`, `_3`, and so on; a result already there counts for the picture its record names, by file name and contents: pictures of the same name from two folders each get their own, and so does a picture that was changed since. The output folder is made if needed.
- A result that is already there is left alone, so a batch that was stopped or failed half way continues where it ended when run again. `--overwrite` replaces them.
- Each picture gets one line (its result, size, tiles and time), then a summary with the counts and the time per tile. A picture that fails (one Windows cannot open, or too large for the chosen type) is reported and the batch goes on, and the exit code is 1. Ctrl+C stops the batch, and so do two results in a row that cannot be saved (a full disk).

```powershell
$sr = "D:\SR Upscale"
& "$sr\srupscale-cli.exe" upscale "D:\Photos\2019" --out-dir "D:\Photos\2019 x2" --recursive --scale 2 --transformer "$sr\models\Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors" --vae "$sr\models\Kandinsky-ImageSR-2.0-VAE.safetensors"
```

## ComfyUI nodes

[ComfyUI-SR-Upscale](https://github.com/speedyrulz/SR-Upscale/tree/main/comfyui/ComfyUI-SR-Upscale) runs SR Upscale in a ComfyUI workflow, with the engine and the models of the app you have installed. Windows only. The signals that color or redraw a photo, Skin tones and the training buckets stay in the app.

## Troubleshooting

- **"Windows protected your PC":** SmartScreen, because the executables are not signed. More info, Run anyway; or unblock the zip (Properties, Unblock) before unpacking.
- **"Engine not found" or "Engine cannot start":** files are missing from `res\`. Copy the whole folder again; `SRUpscale.exe` does not work on its own.
- **"no CUDA device", or "is older than the minimum, 8.6":** update the NVIDIA driver. Cards older than the RTX 30-series are not supported.
- **"Not enough graphics memory":** close whatever else uses the GPU (games, other AI tools, video in a browser), or switch to the INT8 model. SR Upscale refuses to start rather than spill into system RAM.
- **A run suddenly crawls:** another program took GPU memory during the run and the driver moved part of it into system RAM. Cancel, close that program, Upscale again: finished tiles are kept.
- **"The graphics card stopped responding":** the model was unloaded; press Upscale to load it again. If it keeps happening, update the driver and drop any GPU overclock.
- **"The system is out of memory" or "This picture may not fit in memory":** finished tiles are kept in system RAM. Close memory-hungry programs, or shrink the source with Resize before.
- **The model list is empty although the files are there:** only files the engine recognises are listed, up to four folder levels deep. Check a file with `srupscale-cli info <file>`, then Scan again in Settings > Models.
- **"No VAE found":** use Choose VAE folder... or Download VAE... under the model box.
- **"Models folder not found":** the folder you chose is gone or on a drive that is not connected. Connect the drive, choose another folder, or use the program's own `models` folder, which SR Upscale creates next to `SRUpscale.exe` when it is missing.
- **"Models folder cannot be created":** the program's own `models` folder is missing and SR Upscale cannot write to its own folder, for example under Program Files. Move the SR Upscale folder to a place you can write to, or choose a models folder elsewhere; that choice, like every other setting, is lost at closing as long as SR Upscale cannot write there.
- **A download stopped or failed:** Resume continues from where it stopped. A file that fails its SHA-256 check is deleted; download it again. Downloads use the Windows proxy settings.
- **Only part of the picture previews:** the RAM has no room for all the tiles in view, even without the earlier versions kept for undo; the nearest ones are computed. Close other programs, or zoom in on the part you want to see. After Esc or Cancel the preview waits until you move the view or change a setting.
- **1x is missing:** the art0123 checkpoints have no 1x; use an official one.
- **A folder's images are skipped:** they end in `_upscaled` or carry a record. Use Include them in the queue.
- **SR Upscale closes unexpectedly:** turn on Crash log in Settings > Advanced. After the next crash, the start that follows says so, and `SRUpscale.log` beside `SRUpscale.exe` holds what is known: the error and the program part it happened in, also when Windows ended the program itself. Include its last lines when you report the problem.
- **"Windows cannot open … as an image":** install the codec (HEIF, AVIF or Raw Image Extension) from the Microsoft Store, or convert the file.

## What it writes and sends

- **Upscaling metadata:** the settings, your touch-up (the strokes, the sliders, and a coarse outline of each object you filled; no pixels of the photo), the model files' names and fingerprints, the source file's name and its SHA-256. Every result carries it (a JPEG or WebP in its XMP metadata): the app always writes it; the command-line tool leaves it out with `--no-record`. Most editors drop it when they save the picture again.
- **The source's metadata is copied** into the result: EXIF, XMP and text (a JPEG or WebP result gets the EXIF and XMP), which can include the camera, the date and the GPS location. The orientation is reset (it is already applied to the pixels) and the embedded thumbnail is dropped. Strip it before you share a result if that matters to you.
- **An "edited with AI" field:** every result says in a standard field (IPTC Digital Source Type, in its XMP metadata) how AI was used, so other programs can tell. An upscaled, repaired or colorized picture says "algorithmically enhanced". It says "composite with trained algorithmic media" when the AI drew something of its own: a face rebuilt by Small face fix, a color you gave something in a color photo with Brush or Fill, or a whole photo drawn anew, which the signals for blurry prints and for black-and-white photos do. If the source already says it was made with AI, that stays. A video gets a comment, "Upscaled with AI by SR Upscale". The app and the command-line tool write the field into every result, whatever you choose for the other metadata. Please leave it in. It doesn't replace a label people can see: if you publish realistic fakes professionally, you have to label them visibly.
- **Network:** Hugging Face: model downloads when you click Download or first turn on Fast VAE, and the list of adapters when you open it. For a [rented GPU](#rented-gpu), vast.ai and the rented machine: when you save or test a key, when you upscale there, and at each start while a key is saved, to find machines left running. Without a key vast.ai is never contacted. No telemetry, no update checks.
- **Disk:** results go beside the images, into the output folder you set, or into a copy of the folder tree (with copies of the pictures' companion files, and `_sr-upscale-report.csv` in Auto (training buckets)); models go into the models folder; settings go into `SRUpscale.ini` beside the program. A pasted picture is kept in a temporary folder until the app closes. SR Upscale keeps no logs, with two exceptions. If you turn on Crash log (Settings > Advanced), `SRUpscale.log` beside the program holds what is known about crashes, and nothing else (see Crash log above). A rented GPU adds a record of each run (the last 20, see [Rented GPU](#rented-gpu)), notes of its rentals and, during a run, the keys of the connection, normally under `%LOCALAPPDATA%\SRUpscale`.
- **Removing it:** delete the folder. If you used a rented GPU, first make sure that no machine is left on vast.ai and remove the key in Settings > Remote, then delete `%LOCALAPPDATA%\SRUpscale` too.

## Licence

SR Upscale is MIT-licensed, (c) Oleg Afonin; see `LICENSE`. The model weights are not part of SR Upscale and come with their own licence. Third-party components and their licences are listed in `THIRD_PARTY_NOTICES.md` and the `licenses` folder.
