# SR Upscale

This is a native Windows, pure C++ AI upscale tool. No Python dependencies, no cuDNN, no cuBLASLt, just native CUDA kernels the hardcore way. Needs Windows 11 (64-bit) and a GeForce RTX 30-series card or newer; tested on an RTX 5090.

![SR Upscale in the dark theme: a ×4 upscale, before and after](img/dark.jpg)

## Why SR Upscale

- Native Windows (WinUI 3) and native C++: fast, responsive, no external dependencies. Nothing to download except the model weights of your choice.
- Low-level work in native CUDA kernels: no cuDNN, no cuBLASLt, just CUTLASS and native CUDA kernels. Bonus: you only need what you already have, the graphics driver. There is nothing else to install; it "just works".
- Small for what it does, because it does not carry the cuBLASLt DLL (about 460 MB on its own): the whole zip is about 180 MB.
- INT8 weights stay INT8 on the GPU. The transformer's linear layers multiply in INT8 on the tensor cores, so the weights take about 4.2 GB of GPU memory instead of 8.2 GB.
- Optional INT8 attention (Settings > Engine) makes each tile about 11 % faster with no visible quality cost (measured on an RTX 5090, INT8 model, ×4).
- Videos too: the same still-image model, one frame after another. See [VIDEO.md](VIDEO.md).

## What's new

I trained a few adapters for Kandinsky ImageSR 2.0 (LoRAs, about 300 MB each) that put the upscaler to work on things other than upscaling: missing colors, lost tones and faded prints. **Support for all three is preliminary.** These are early versions; the adapters will change, and so will the controls. Some photos will come out wrong, so look before you keep the result. They need the full 4B model (INT8 or BF16, not Flash) and are a separate download: Settings > Models > Choose adapters and color models.

**Colorizing.** Black-and-white in, color out, minus the coloring book. The upscaler itself does the coloring, tile by tile at full size, so the colors (mostly) stay inside the lines. Two looks so far: Vintage film and Modern look. The colors are guesses. Good ones, but guesses. How it works, where the small colorizers fail, and a lot of pictures: [COLORIZE.md](COLORIZE.md).

**Recover tones.** For burnt-out whites, blocked shadows, and slides so dark you can barely tell what's on them. No slider can bring back what isn't in the file, so the model takes a guess at how light the lost parts should be, and the upscale draws texture there. It usually looks right. Whether it was ever there, nobody knows. More in [RESTORE.md](RESTORE.md#recovering-tones).

**Restore colors.** For color prints gone red and slides gone yellow. The [small models](#the-colour-models) apply one correction to the whole picture; the adapter looks at what's in the photo and corrects every area on its own. The detail stays the upscale's. Not a miracle: a very yellow slide gets much better but stays warm, and a photo with only one color left keeps its tint. More in [RESTORE.md](RESTORE.md#restoring-colors).

## Supported models

Currently, Kandinsky ImageSR 2.0 by Kandinsky Lab, BF16 and INT8 checkpoints. Go for the INT8 one unless you have a beefy GPU and want to squeeze the last drop of quality (that your bare eye won't see anyway, but who am I to babysit you).

Also Kandinsky ImageSR 2.0 Flash (2B), the smaller and faster sibling, INT8 (ConvRot) only. That's on purpose: if your card can run the 2B model in BF16, it can run the full 4B model in INT8, and you're better off with that. Flash is for small GPUs and long jobs, such as video; for stills, the full model keeps more detail.

The INT8 model needs about 6.5 GB of free GPU memory, the BF16 model about 10.2 GB, Flash about 4.1 GB; overlapping tile stages (Settings > Engine) wants about 0.3 GB more, and without it a run goes one stage at a time. The repacked checkpoints from art0123/Kandinsky-SR on Hugging Face work too, at ×2 and ×4 only. Finished tiles are kept in system RAM, about 13 bytes per output pixel (180 MiB for a 5120×2880 result).

Speed on an RTX 5090, ×4, per 1024 px output tile: about 0.20 s with the INT8 model, 0.31 s with BF16, 0.14 s with Flash.

The model weights are not part of SR Upscale and come with their own licence: see [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) and [kandinskylab/Kandinsky-ImageSR-2.0-Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) on Hugging Face. The same goes for the optional fast VAE, [TAEF1](https://huggingface.co/madebyollin/taef1) by madebyollin (MIT licence), which is downloaded when Fast VAE is first turned on (Settings > Engine).

## Videos

Open or drop a video, "it just works"; the Videos group in the left panel sets the size and the quality. How it works, how fast it is and what it writes: [VIDEO.md](VIDEO.md).

## Timings and optimizations

All measured on an RTX 5090 unless a row says otherwise. Speed is given as +N %: the old time divided by the new one, minus one, so +100 % is twice as fast. Each row says what it is compared against; "the authors' code" is Kandinsky Lab's own Python pipeline, run on the same card. Each row was measured when that change went in, so the absolute times in different rows come from different versions. The point of most of these is that they cost nothing you can see.

| What | What it gives |
|---|---|
| **All of it together** (0.3.4, ×4, per 1024 px tile) | +175 % with the INT8 model and +110 % with the BF16 model, compared to the authors' code: 0.20 s per tile instead of 0.55 s, and 0.31 s instead of 0.64 s. |
| **FlashAttention-2** instead of the authors' attention kernel | +24 % per tile with the INT8 model and +17 % with the BF16 model, compared to the authors' attention kernel (measured before the first release). Same quality. Switch it off in Settings > Engine and the authors' kernel runs. |
| **CUTLASS and custom CUDA kernels** instead of cuBLASLt and cuDNN | The point is size: no cuBLASLt DLL (about 460 MB on its own), so the zip is about 180 MB. Speed: +2 % per tile with the BF16 model and +1 % with the INT8 model, compared to cuBLASLt. Each matrix multiply is picked for its shape; some INT8 shapes that comfy-kitchen's defaults sent to a half-rate kernel now run on the full-rate one, with bit-identical output. |
| **INT8 weights stay INT8** (W8A8 on the tensor cores) | +53 % per tile compared to the BF16 model: 0.20 s instead of 0.31 s. The weights take 4.2 GB instead of 8.2 GB. |
| **FP16 VAE, accumulating in FP16** | Compared to the BF16 VAE: +34 % in the VAE (71 ms per tile instead of 94), +6 to +11 % on whole pictures. GeForce cards run tensor-core math that accumulates in FP32 at half rate, and BF16 has no other kind. FP16 accumulating in FP16 runs at full rate. Checked against a float32 VAE, it comes out closer to it than the BF16 VAE does. BF16 stays selectable (Settings > Advanced > VAE precision, or `--vae-precision bf16` in the command-line tool). |
| **Fitted tiles,** 896 to 1152 px a side | The tile size is worked out for each picture, tile overlap included, so a picture slightly over a tile boundary doesn't get a whole extra row of tiles. Compared to the 1024 grid, 4B INT8 model: +107 % on a Full HD frame at ×1 (2 tiles instead of 6, 0.81 s instead of 1.68 s), +14 % on 811 × 525 at ×4, +11 % on 2048 × 2048 at ×4, nothing on 2048 × 2048 at ×2 (25 tiles either way). The old 1024 grid stays in Settings > Advanced and, with the BF16 VAE, gives earlier versions' results bit for bit. |
| **Flash instead of the 4B model** | Compared to the 4B INT8 model: +43 % per tile (0.14 s instead of 0.20 s), +36 % per HD video frame, +48 % per Full HD frame. It needs 4.1 GB of graphics memory instead of 6.5 GB. For stills, the 4B model keeps more detail. |
| **The whole picture at once with Flash** (Tiles: Fitted to the picture) | The picture goes through Flash in one pass, as its authors run it, when the card has the memory: input sides up to 2048, result sides up to 8192. Compared to Flash in fitted tiles (0.3.2): +20 % on 2048 × 2048 at ×2 and at ×4, +28 % on 811 × 525 at ×4, and closer to the authors' results. It needs more memory (15 GiB at 2048 × 2048 ×4 instead of 3.5); a card without it falls back to tiles. |
| **CUDA graphs and fused kernels** | Each tile's pass through the model is recorded once and replayed, instead of launching 640-odd kernels one by one; LayerNorm, the INT8 quantizer and GELU run as fewer, faster kernels; Flash's wavelet step runs on one team of threads. Same output bit for bit. Compared to 0.3.2: the model's part of a tile +25 % with Flash (61 ms instead of 76) and +17 % with the 4B model (126 ms instead of 147); a whole tile at ×4 +11 % with Flash, +9 % with the 4B INT8 model, +4 % with BF16; an 8192 × 8192 result +14 % with the 4B INT8 model (23.5 s instead of 26.9) and +4 % with Flash as a whole picture (13.4 s instead of 14.0). |
| **Video frames overlapped** | The next frame goes through the model while the current one is blended on the CPU, so the graphics card doesn't wait for the blend. Compared to the build just before it: +24 % per Flash HD frame, +10 % per 4B frame at 2x. With the row above, video frames gain +4 to +30 % compared to 0.3.2 (Flash Full HD: 0.351 s instead of 0.455). |
| **Tile stages overlapped** (on by default) | On each GPU the model works on one tile while the VAE decodes the tile before it and encodes the tile after it. Same output bit for bit. Compared to the same build with it off: +7 % on 1024 × 1024 at ×4 with the 4B INT8 model (25 tiles), +8 % with BF16, +4 % with Flash in fitted tiles, +5 % with the Fast VAE, +4 % on 2048 × 2048 at ×4 (81 tiles); video frames +6 to +9 %. It takes 0.22 to 0.32 GiB more graphics memory; where that isn't free, a run goes one stage at a time, and a whole picture through Flash always does. Switch it off in Settings > Engine > Overlap tile stages, or with `--tile-pipeline off` in the command-line tool. |
| **INT8 attention** (optional) | +11 % per tile compared to FlashAttention-2, +37 % compared to the authors' attention kernel (4B INT8 model, ×4, measured before the first release). Up to 0.6 dB further from the authors' results on small pictures; no difference by eye. |
| **Fast VAE, TAEF1** (optional) | Compared to the FP16 VAE: +30 % per tile with the 4B model (0.171 s instead of 0.222), +43 % with Flash (0.111 s instead of 0.159), and about 0.8 GiB less graphics memory. More on smaller cards: +33 % and +55 % on an RTX 5060 Ti. Less faithful than the VAE: see Settings > Engine below. |
| **Everything after the model on the CPU** | Color fix, Fidelity, Restore colors and Sharpen show at once and cost no GPU time; Upscale reuses the preview's tiles. |
| **Models loaded once per batch** (command line, `--out-dir`) | +32 % on two pictures compared to two separate calls: 7.2 s instead of 9.5 s. |

## What it's built on

The idea came from [AGSoft Kandinsky Image SR Upscale](https://github.com/Art-xmaster/AGSoft-Kandinsky-Image-SR-Upscale), an MIT-licensed tool with only the binaries published. It had no INT8 path: 8-bit weights were unpacked into FP16 in VRAM for no good use, so the INT8 file saved disk space and nothing else. I decided to make it right. No code is shared; SR Upscale is written from scratch against the model authors' Python reference.

- **Engine:** C++ and CUDA. The transformer, the VAE, tiling and blending are written for SR Upscale. Images are read and written through Windows Imaging Component. The CUDA runtime is linked in statically.
- **[CUTLASS](https://github.com/NVIDIA/cutlass)** (NVIDIA, BSD-3-Clause): every matrix multiply, in the transformer and in the VAE, and the VAE's convolutions. Also the memory-efficient attention kernel, used when FlashAttention-2 is switched off.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** 2.7.4 (BSD-3-Clause): the default attention kernel.
- **[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)** 0.2.44 (Comfy-Org, Apache-2.0): the INT8 path. Its kernels quantize the activations and run the INT8 matrix multiplies of the INT8 model, and its SageAttention kernels do the optional INT8 attention.
- **[libwebp](https://chromium.googlesource.com/webm/libwebp)** 1.6.0 (Google, BSD-3-Clause): the lossless WebP encoder, linked in statically.
- **Windows App SDK (WinUI 3)** (Microsoft): the desktop app. Chosen for native DPI scaling and a native dark theme, with nothing foreign-looking like Qt. It ships self-contained in `res\`, so nothing gets installed.

Licences and notices for all of these are in `THIRD_PARTY_NOTICES.md` and the `licenses` folder.

## How to use

Get the zip from [Releases](https://github.com/aoleg/SR-Upscale/releases), unzip it anywhere, launch `SRUpscale.exe`. Nothing is installed; settings go into `SRUpscale.ini` beside it. The executables are not code-signed, so Windows SmartScreen may complain on the first start: More info, Run anyway. Or right-click the zip before unpacking, Properties, Unblock.

Choose where the weights go. If you already have the weights downloaded somewhere, like your ComfyUI `diffusion_models` folder, point SR Upscale to that folder (Choose folder... in the model list); it looks through its subfolders too. It tries to find the VAE automatically: in the models folder itself, then in a `vae` folder up to three levels above it, which is where ComfyUI and SwarmUI keep it. Or just click to download the weights into the tool's own `models` folder; a model download fetches the VAE too if there is none. Downloads can be paused and resumed, and each file is checked against its SHA-256 when it is done.

After that, just open a single image or a folder, or drop an image or a folder onto the main window. A preview starts in the background, one tile at a time: the tiles under the view are upscaled for real: all of them, or, when there are more than 64 (Settings > Engine), the 64 nearest the point you clicked. A big picture at Fit has more than that, so click where you want to look, or zoom in. Click Upscale (Ctrl+Enter) to finish the run and save the image; the preview tiles are reused, not computed again. Esc cancels at once and keeps the finished tiles, so the next Upscale carries on from there. By default, the upscaled images are saved alongside the originals as `<filename>_upscaled.png`; a second upscale of the same picture becomes `<filename>_upscaled_2.png`, and nothing is overwritten. PNG is the default; Settings > Output switches to JPEG or lossless WebP.

![SR Upscale in the light theme: a ×4 upscale, before and after](img/light.jpg)

Tip: upscaled pictures embed the upscaling parameters, in all three output formats. If you drop a folder that mixes originals and upscales, the upscales are skipped; they are detected by the result suffix (`_upscaled` unless you changed it; numbered ones too, in any of the three output formats) or by that record (which also catches a result that was renamed). The queue says how many were skipped and offers to include them. If you drop a single upscaled picture into the window, it loads the upscale parameters (Undo puts yours back). If the original picture still sits alongside under its recorded name, and its SHA-256 matches the one in the record, it is loaded as well, so you get before and after. Without the original, the result is just shown; Use as source turns it into a normal picture to upscale again.

## The knobs and buttons

![The Upscale settings, with Restore colors on Auto](img/restore-colors.png)

- **Model:** the checkpoints found in the models folder, plus the commands Choose folder... and Download... at the bottom of the list. The line under it says what is loaded and how much GPU memory it takes.
- **Eject** (top row): unloads the model and frees GPU and system memory. Press it again, or press Upscale, to load the model back. By default the model loads when you open the first picture, video or folder, not when the program starts, so that starting it leaves a busy graphics card alone. Settings > Advanced > Load the model on demand turns that off. While *Upscale on* is set to [Rented GPU](#rented-gpu), it does not load by itself.
- **Scale:** 1x, 2x or 4x. The art0123 checkpoints have no 1x.
- **Creativity:** 0 to 8, default 4. How much new fine detail the model draws. Lower keeps the original look; higher adds pores, hair and texture, and also sharpens the noise already in the picture. Each step is one of the model authors' nine calibrated presets for the scale; there is nothing in between.
- **No Seed, no Denoise:** the model is one deterministic step, so a seed would change nothing: the same picture with the same settings gives the same result. AGSoft's Denoise mixes noise in before that step; that greys and alters the picture and removes no noise, so it is not here.
- **Fidelity:** 0 to 1, default 0. A per-pixel mix of the upscaled result with the original enlarged with bicubic: 0 is the upscale alone, 1 is the bicubic original. Use it to tone the model down.
- **Recover tones:** Off or On, default Off. Generative recovery of blown-out highlights and clipped shadows with an adapter of the 4B model (a separate download, see [The colorizers](#the-colorizers); not with Flash). The adapter sees the whole photo once at reduced size (well under a second on an RTX 5090) and says how light the lost parts should be. That is laid on the photo before it is upscaled, so the upscale can draw texture where there was only black or white. **Highlights** and **Shadows**, 0 to 1.5, set the strength: 0 is off, 1 as generated, above 1 exaggerated; moving them makes a new upscale. Black-and-white and sepia photos keep their own tint. Fully clipped areas hold no information, so what appears there is generated, not recovered: cloth, grass or boards that look right but may never have been there. Film grain and printing dots in the lifted parts come out stronger too. A white background can turn slightly grey: check the result and lower Highlights if it does. Works together with Restore colors: the tones are recovered first, then the colours are restored on the photo with its tones recovered, which takes one more short pass.
- **Restore colors:** Auto, Always or Never, default Never. Corrects the colours of faded prints: a small colour model looks at the whole picture once and works out one correction for it (curves and a colour balance) that takes away the cast and gives a print its blacks and whites back. It changes colours and tones, never detail. Auto judges how sure it is that the picture needs it: it corrects clear fades in full, leaves alone clean photographs and pictures with only a slight cast (which may simply be the look of the period), and gives the uncertain cases in between a share of the correction to match. Always corrects every colour picture in full. Black-and-white and toned pictures are left as they are in both. The estimate is made once per picture, on the CPU, from the picture the model upscales. With a colorizer chosen as the Color model instead, the same three modes give black-and-white pictures colours; the colorizers are a separate download: see [The colorizers](#the-colorizers).
  - **Color model:** four groups, by what they do. **Restore (Kandinsky)** and **Restore (fast)** give faded colour photos their colours back; **Colorize (Kandinsky)** and **Colorize (fast)** give black-and-white ones colours. One entry applies, never two. The Kandinsky entries are adapters in `res\adapters`: the upscaler itself does the work, so they need the 4B model and a graphics card. Restoring takes about a second more per photo on an RTX 5090; colorizing takes about as long as the upscale did (see [The colour adapters](#the-colour-adapters)). The fast ones are small models of their own: for restoring those in `res\color`, Faded prints (the default), Faded prints 2, Kodachrome look, Print film look and Stock photo look (see [The colour models](#the-colour-models)), which need no graphics card; for colorizing the DDColor files in `res\colorize` (see [The colorizers](#the-colorizers)). A group with nothing installed leads to the download. With a restoring adapter, a very yellow slide becomes much better but stays warm. A real sunset or lamplight looks like a tint too: raise Keep tone to get it back, or leave Restore colors on Auto, which leaves such photos alone.
  - **Keep tone:** 0 to 1, default 0 (called Keep tint up to version 0.2.1). How much of the original is given back. With a colour model, the original's tint; the model already keeps a quarter of it, and brightness and contrast are corrected either way. With a colorizer, the original's own colours: a sepia print's toning, a colour photo's colours.
- **Sharpen:** 0 to 2, default 0.20, applied after the model. **Method:** Edge-aware (bilateral), the default, sharpens texture and fine detail but leaves strong edges alone, so they get no halo; Unsharp mask is the classic, at a 0.5 px radius; Deconvolution reverses a slight blur; High pass works at a wider radius (2 px), so it adds local contrast more than crispness; Wavelet / multiscale sharpens three scales of detail, the finest the most.
- **Color fix:** None, Wavelet or AdaIN. Pulls the colours back to the original's if the model shifted them. Wavelet takes the colours from the original and keeps the model's detail; AdaIN matches the per-channel average and contrast of the whole picture, so on a partial preview it is approximate until every tile is done.
- Color fix, Fidelity, Restore colors and Sharpen are applied on the CPU after the model, in that order, so changing them shows at once and costs no GPU time (a colorizer predicts a picture's colours once, on the graphics card, in about 10 ms; a colorizing adapter works a few seconds on the finished upscale and a restoring one about a second on the photo, once for each adapter chosen). A result's parameter record keeps them, Restore colors with the model and the share of the correction that was applied, and opening the result again restores them.
- **Resize before:** shrinks or enlarges the source before the upscale. Mode: by width, height, width and height, longest side or shortest side. Fit (width and height only): proportional, stretch or crop. When: always, only if larger, only if smaller. The line under it shows the resulting sizes.
- **Resize before > Auto (training buckets):** makes each picture fit a bucket of a LoRA trainer, for training sets. See [TRAIN.md](TRAIN.md).
- **Resize back to original size:** off by default. On, the finished upscale is resized to the original picture's size (Lanczos) as the last step before it is saved or copied: the model's detail and clean-up without a larger file. The viewer still shows the full upscale. If Resize before crops the picture, the result gets the size of the part that was kept, so nothing is distorted. Not available with Resize before > Auto (training buckets), and it does not apply to videos.
- **Files in parallel:** 1 to 8, default 2. How many files are in flight in a batch: decoded ahead and written behind while the GPU works on one. The GPU still upscales one file at a time; 2 keeps it busy, more rarely helps.
- **Save automatically:** on by default. Off, nothing is written until you use Save as (Ctrl+S).
- **The viewer:** click toggles between Fit and 100 %, drag pans, the wheel zooms up to 400 %. Drag the divider to compare before and after; hold B to see the whole "before". Click **Before** or **After** to swap the sides, so that the result is on the left; the program remembers it.
- **Undo and redo:** Ctrl+Z and Ctrl+Y step through the last five settings of the picture shown. The upscales you've already made come back with them at once, and an unfinished one goes on from where it stopped. They are kept in RAM, fewer of them when it runs short, and they go when you open another file. Settings > Advanced > Earlier versions to keep sets how many (0 to 20); 0 turns it off.
- **Shortcuts:** Ctrl+O open, Ctrl+Shift+O open folder, Ctrl+S save as, Ctrl+Enter upscale, Esc cancel, Ctrl+C copies the result, Ctrl+V pastes a picture into the queue. Right-click a queue row for Show in folder, Remove and Clear all.

### The colour models

In an attempt to restore colors of faded images without distorting their pixels, I trained several small neural networks. Believe me, I looked hard for an existing solution; none exist. (If you wanted to say "why not auto-balance" or "just load that in Qwen", please talk to your model. No. Solution. Exists. I looked really hard.) Basically, they are trained on pairs of images consisting of a known-good image and its "faded" copy. What is considered a "good" image depends on the model; each model I trained used a different mix, some of them single malts, the two Faded prints models are blends. The Stock photo look was trained on modern stock photos (Unsplash Lite), shot and color-corrected to perfection; Kodachrome look uses scans of 1940s large format Kodachrome slides; Print film look was trained on a bunch of images shot in early 2000s on cheap film, processed and scanned by a lab. The "faded" copy was artificially degraded in one of two ways: for half the set I simulated chemical degradation typical for the process of the era to varying degrees, the other half got the fade of a real faded photo: its cast at each tone, the tone curve and saturation loss.

**What they are, technically.** Each model is a small convolutional network: 298,020 parameters, a 1.2 MB file. It looks at a 256 × 256 copy of the whole picture and predicts one correction for it: three tone curves (one per channel, in optical density, the way film dyes work), a 3 × 3 colour matrix and an offset. The correction is then applied to every pixel of the full-size picture, so it remaps colours and tones and can neither invent nor move a single pixel. On a Core i9-12900K with an RTX 5090, the estimate takes about 35–65 ms on the CPU or about 45 ms on the GPU, and applying it to the full-size picture a fraction of a second on the CPU (about 0.1 s for 2.6 megapixels).

**How they were trained.** Each training pair is a known-good picture (the target) and a degraded copy (the input). About half the fades come from a model of dye fading in colour prints (each dye fading at its own rate, yellowed paper, lifted blacks, a flattened tonal range, then a scan with exposure and white-balance errors), the other half from 367 real faded prints from pastvu.com used as donors; some pairs are not faded at all, so a good picture should come out unchanged. The target keeps 25 % of the fade's colour on purpose, so a restored print still looks its age. Faded prints was trained for about 110,000 steps on about 3,500 known-good pictures, and Faded prints 2 for 40,000 steps from scratch on about 8,000, on an RTX 5090; the three looks are Faded prints fine-tuned for 20,000 steps on their own set, with one more kind of pair: pictures of the set rendered in the other sets' looks, so whatever rendering goes in, the look comes out.

**How they are different.**

- **Faded prints** (the default): neutral restoration. Takes the cast away the hardest; sometimes leaves a picture a touch cool and grey.
- **Faded prints 2:** the same job, warmer and gentler. Leaves more of the period warmth on red-magenta and yellowed prints, and changes clean modern photos less. Trained on Kodachrome, print film, well-preserved old photos and stock in equal shares.
- **Kodachrome look:** restores, then renders like 1940s large-format Kodachrome: deep blacks, contrast, warm and strong reds.
- **Print film look:** restores, then renders like an early-2000s minilab print: lighter, soft blacks, cool-green shadows.
- **Stock photo look:** restores, then renders like modern graded stock. The closest to Faded prints, but leaves more of a magenta fade.

All of them work with Auto. What none of them can do: one correction covers the whole picture, so uneven fading and local stains stay; a sepia-toned print with a little colour in it can come out grey; night pictures and slide film are sometimes over-corrected (Auto reduces this).

### The colorizers

The engine and the app can colour black-and-white photographs with DDColor (Kang et al., ICCV 2023), ported to CUDA. Colorizing is still a gimmick: it gives a picture the look of a coloring book. With DDColor, I pushed it to the limits of its architecture. Maybe another solution emerges; for now, consider this a toy.

The problem is twofold. First, the colours are worked out at 512 × 512 and then stretched over the upscaled picture, which gives it a coloring-book look: flat patches of colour with soft edges, laid over detail they know nothing about. Second, and worse, real black-and-white photographs shot on silver film don't follow the tone curves of later chemistry or of monochrome digital photos, which these models learned from. The result looks like an early 20th-century coloured postcard. The bar is still low.

The adapters and the small colorizers don't come with the zip. Settings > Models > Choose adapters and color models lists what is on [huggingface.co/aoleg/colorize](https://huggingface.co/aoleg/colorize) and works with your version, in groups; tick what you want and press Download. New ones appear there without a new version of the program. Each file is checked against the SHA-256 the page gives for it.

### The colour adapters

A colour adapter is a small addition to the 4B model (a LoRA, about 300 MB, in `res\adapters`), and it makes the upscaler itself do the colouring. It works on the finished upscale: first the whole picture at a small size, for the broad colours, then tile by tile at full size, so the colours keep to the edges they belong to. Only the colours are taken from it; the detail stays the upscale's, to the pixel. Each adapter has a look of its own, such as old colour film. How it works, how the adapters were trained and what comes out: [COLORIZE.md](COLORIZE.md).

The colours are plausible guesses, not the true ones. The model doesn't know what colour that coat was, and neither do I.

What it needs: the 4B model, INT8 or BF16 (not Flash), and every tile of the upscale. You don't have to wait for the colours, though: a rough version, made from the small picture, is on the "after" side before the first tile, and the tiles come in with it. It runs over edges here and there, so it is only ever a preview; once the upscale is complete, the final colours replace it tile by tile, starting with what you are looking at. That takes a few seconds; on a large picture, about as long as the upscale did. Sharpen comes last, once the colours are final. The tiles follow Settings > Advanced > Tiles. Don't use it on faded colour photos: it makes the cast stronger. That is what the two Restore groups are for.

## Settings

The gear at the top right.

### Engine

![Settings, Engine](img/settings-engine.png)

- **INT8 attention (approximate, faster):** off by default. Runs attention on the INT8 tensor cores (SageAttention): Q and K are quantized to INT8 per block and V per channel, with the softmax kept in float32. About 11 % faster per tile on an RTX 5090 with the INT8 model, 8 % with BF16. It is not the reference's arithmetic: it measures up to 0.6 dB further from the reference on small pictures, and a side-by-side check by eye found no difference.
- **FlashAttention-2:** on by default. Off, the reference's own (memory-efficient) attention kernel runs instead; same quality, slower.
- **Fused INT8 kernels (INT8 models):** on by default. Off, an INT8 model is expanded to BF16 when it loads, the AGSoft way: it then needs as much GPU memory as the BF16 model. Greyed out for a BF16 model.
- **Fast VAE (TAEF1):** off by default. Each tile goes into the model's latent space and back through TAEF1, a tiny stand-in for the VAE (2.5 million weights instead of 84 million). A tile takes about a quarter less time with the 4B model and a third less with Flash (INT8 files, ×2 or ×4: 0.52 s instead of 0.69 s and 0.31 s instead of 0.48 s on an RTX 5060 Ti; 0.59 s instead of 0.80 s and 0.45 s instead of 0.66 s on an RTX 4060 Ti, against the FP16 VAE), and the engine needs about 0.8 GB less graphics memory. TAEF1 always runs in BF16, as in the reference; VAE precision does not apply to it. The 4B model itself does the same work, but it was trained with the VAE, not with TAEF1: results come out slightly darker (by up to about 6 levels out of 255 in tests, most on dark pictures), fine detail comes out grainier, and flat areas can show faint blotches. That is TAEF1's doing, not SR Upscale's: the model authors' own pipeline with TAEF1 gives the same pictures. Color fix: Wavelet undoes the darkening (in the same tests, the brightness then matches the VAE's within 0.05 levels). Flash does not darken with it: its own wavelet step takes the colours from the bicubic enlargement (mean brightness within 0.06 levels of the VAE's in tests). The first time it is turned on, `taef1.safetensors` (10 MB) is downloaded into the VAE folder and checked against its SHA-256; the model then loads again with it. A result records which VAE made it (`info` shows `taef1`).
- **Tile overlap:** 0.05 to 0.75 of a tile, default 0.25. How far neighbouring tiles overlap so their seams blend. More overlap means more tiles and a longer run.
- **Preview tiles at most:** default 64 (16 in version 0.2.0 and earlier; a settings file written by those keeps its value). When the view holds more tiles, the preview computes this many, nearest the point you clicked.
- Changing any of these discards the tiles already computed.
- **Overlap tile stages:** on by default. While the model works on one tile, the VAE decodes the tile before it and encodes the tile after it, on the same card. Same pixels, 4 to 8 % faster per picture and 6 to 9 % per video frame on an RTX 5090, for 0.22 to 0.32 GiB more graphics memory; when that memory is not free, the run goes one stage at a time. A whole picture through Flash always goes one stage at a time.
- **Graphics cards:** the NVIDIA cards in the PC, by name and memory; tick the ones to use (default: the first card). With several ticked, each card holds its own copy of the model, so each needs the free memory the model needs, and the cards share the tiles of every picture, each taking the next tile when it finishes one. The program then also uses more RAM: with the INT8 model and two cards, about 12 GB at its peak instead of 6 GB. Cards of different models compute slightly different pixels (a change about as small as switching FlashAttention-2 off), so a picture done on several cards is not bit-for-bit the same as one done on a single card, or as the same picture done again. A card the engine cannot use (older than RTX 30) is shown greyed out. Changing the cards reloads the model; tiles already computed are kept. The choice is remembered per card, so it still holds when the cards are numbered differently.

### Models

![Settings, Models](img/settings-models.png)

The models folder (Default puts it back to `models` beside the program) and the VAE folder (Find automatically searches again). Below them, what was found, and a Download button for each official file that is missing, with the GPU memory it needs. TAEF1 is listed once it is in the VAE folder, or while Fast VAE is on and it is not. Scan again picks up files copied in while the app runs.

### Output

![Settings, Output](img/settings-output.png)

Where results go: beside the image, in one folder, or in a copy of the folder tree. In one folder, the subfolders of a folder you dropped are recreated under it, so files with the same name do not collide. The suffix is `upscaled` by default; files ending in `_<suffix>` are skipped when you drop a folder.

**In a copy of the folder tree** is made for image sets, such as a training set with captions: the companion files come along, and a stopped run goes on where it left off. See [TRAIN.md](TRAIN.md).

**Save black-and-white sources as greyscale** (off by default): when the source is black and white, the result is saved with one channel (an 8-bit greyscale PNG, a one-channel JPEG; WebP has no grey mode and stores the same value in R, G and B). The model adds a slight tint to such pictures; this takes it out, and the files are smaller. Toned prints (sepia, cyanotype) count as black and white, and their tone is dropped on purpose: what decides is whether colours differ at the same brightness, which a single overall tint does not do, or whether the picture holds more or less of one tone and never its opposite, as an unevenly toned print does. A strongly coloured photograph of mostly one hue (sea and sky) can now and then be taken for a toned print. A picture that a colorizer has coloured keeps its new colours. It applies to every place results go and to Save as.

The file format: PNG (the default), JPEG or WebP (lossless).

- **PNG** is lossless.
- **JPEG** makes much smaller files. JPEG quality (1 to 100, default 95) appears when JPEG is chosen. Colour is kept at full resolution (4:4:4, no chroma subsampling).
- **WebP (lossless)** keeps every pixel like PNG, in a file usually smaller (by 25 to 32 % on upscaled photographs), and saves quickly (about 0.2 s for 4 megapixels, writing included), but is limited to 16383 pixels on a side. Windows 10 needs the WebP Image Extension from the Microsoft Store to show WebP files; Windows 11 has it.

Every result stores the settings it was made with, whatever the format, so opening it again restores them: a PNG in a text chunk of its own, a JPEG or WebP in its XMP metadata, beside the source's own (other programs show and decode the file as usual). Save as offers all three types, whatever is set here; a name typed with `.png`, `.jpg` or `.webp` is saved in that type.

### Advanced

- **Tiles:** Fitted to the picture (the default) or 1024 grid. Fitted tiles are 896 to 1152 pixels a side. They speed up upscales by reducing the number of tiles per image. A restored picture uses the tiles it was made with.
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
- **The machine is destroyed** right after the last picture, when you click *Stop and destroy*, and when you close SR Upscale. The first click on *Stop and destroy* still fetches results that are finished, for at most about three minutes, while you pay for the machine; *Destroy now* skips that.
- **What can go wrong and what happens:**
  - SR Upscale ends in another way (a crash, Task Manager, Windows shutting down or restarting), the PC is put to sleep or the connection dies: a running machine is set to destroy itself after 15 to 30 minutes without contact, and after 4 hours in any case; pictures not yet fetched are lost. SR Upscale warns you when a connected machine reports that it cannot do that, or does not say whether it can. After a crash or a restart of the PC, the next start says that the run was interrupted and, if it is known, how many pictures were saved.
  - A machine that has not finished starting cannot destroy itself yet: after such an interruption, start SR Upscale again or check [vast.ai](https://cloud.vast.ai/instances/).
  - Destroying cannot be confirmed: a bar says so. Leave SR Upscale open, or destroy the machine on [vast.ai's own page](https://cloud.vast.ai/instances/).
  - A machine was left behind: at the next start SR Upscale looks for it and shows it in a bar at the top. It does not destroy it by itself: click *Destroy* there, or destroy it at vast.ai. If you close SR Upscale while it is shown, you are asked first.
  - The key in Settings > Remote was changed while a machine may still be running: a key of another vast.ai account cannot show or destroy it. SR Upscale keeps its note and rents nothing new until you enter the earlier key again, or click *It is gone: forget it* after checking at vast.ai.
  - Your credit runs out: the run stops, and results already received are kept. Add credit on [vast.ai's billing page](https://cloud.vast.ai/billing/).
- **A record of each run:** for every run on a rented GPU, SR Upscale writes a small text file with the times, the machine, the price and any errors, never picture names, pictures or keys. The last 20 are kept in `%LOCALAPPDATA%\SRUpscale\runs`, which *Settings > Remote* opens. They stay on your PC.
- **What is sent:** to the rented machine, over SSH, the pixels of your pictures and the upscaling settings; to vast.ai, your key with each request, the search (with up to 1,000 numbers from your file of ignored machines) and, for a rental, a one-time public SSH key and a label with random IDs. File names and photo details such as place and date are not sent. The machine belongs to someone else, who could look at your pictures: do not send what must stay private.
- **Where the key is:** in Windows' Credential Manager, not in `SRUpscale.ini` or any other file of SR Upscale. *Remove* in Settings > Remote deletes it.
- **Only on this PC:** videos, 16x, *Recover tones*, and *Restore colors* with a colorizer, restorer or colour adapter. With *Recover tones* or such a *Restore colors* model switched on, SR Upscale asks whether to upscale without it this once.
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
- `--overlap 0.25`: tile overlap, as a fraction of the tile: above 0 and below 1.
- `--tiling auto|fitted|grid1024|whole`: `auto` (the default) uses fitted tiles, but with Flash it takes the whole picture at once when the card has the memory and the picture is within Flash's limits (input sides up to 2048, result sides up to 8192). `fitted` always uses fitted tiles; `whole` asks for the whole picture (Flash only, refused for the 4B model); `grid1024` is the 1024 grid of earlier versions (see Tiles above).
- `--attention flash2|mea|int8`: FlashAttention-2 (default), the reference's own kernel, or INT8 attention.
- `--int8 fused|dequant`: for INT8 checkpoints. `fused` (default) keeps the weights in INT8; `dequant` expands them to BF16 at load.
- `--vae-precision fp16|bf16`: the VAE's arithmetic. `fp16` (default) is faster; `bf16` gives the results of versions before the FP16 VAE. The `video` command takes it too.
- `--tile-pipeline on|off`: overlap tile stages (see Overlap tile stages above), default `on`; the pixels are the same either way. The `video` command takes it too.
- `--gpu 0|1|0,1|all`: the CUDA device(s) to use, numbered as `srupscale-cli gpu` lists them; default 0. With several, each loads the models and they share the tiles (see Graphics cards above), and the run ends with each card's tile count and time per tile.
- `--quality 1..100`: JPEG quality, default 95. Refused for PNG and WebP output.
- `--metadata`: copy the source's metadata into the result: EXIF, XMP and text into a PNG, EXIF and XMP into a JPEG or WebP. Off by default, unlike the app.
- `--no-record`: write the result without the parameter record.
- `--colorize <colorizer file>`: colours the result with a colorizer file (a separate download; see [The colorizers](#the-colorizers)), as Always in the app: the colours are predicted from the source before the upscaler loads and put on the upscaled result. With a [colour adapter](#the-colour-adapters) (4B model only) the finished upscale is coloured instead; if the upscale runs with TAEF1, `--adapter-vae` names the official VAE it needs. `--colorize-strength 0..2`: the share of the predicted colours, default 1 (0 is grey, above 1 more saturated). Needs a graphics card.
- `--tone <adapter file>`: Recover tones, with `--tone-highlights 0..2` and `--tone-shadows 0..2` (default 1). `--grey auto|yes|no` says whether the photo is a black-and-white or toned one, which keeps its own tint. The tones are recovered before the upscale. With `--colorize`, the colours are chosen on the photo with its tones recovered.
- `--restore <adapter file>`: restores faded colours with an adapter, with `--restore-weight 0..1` (default 1) and `--keep-tint 0..1` (default 0). With `--tone`, the tones are recovered first. Not together with `--colorize`.
- `--adapter-vae <file>`: the official VAE, which the adapters need when the upscale runs with TAEF1.

An existing output file is overwritten, but never the input picture: an output path that names the input is refused. An option the command does not know (a typo such as `--sacle`), or a value that is not a number or is out of range (`--scale 2.5`, `--seed x`), stops it with an error and exit code 2. Fidelity, Restore colors (except with an adapter or a colorizer: `--restore`, `--colorize`), Sharpen, Color fix, Resize before and Resize back to original size are app-only (`color` below does Restore colors on its own). Ctrl+C stops a run within a fraction of a second. Notes about colour profiles go to stderr, and the timings and GPU memory use go to stdout.

```
srupscale-cli info <file.safetensors | result.png|.jpg|.webp> [...]
```

Tells you what a model file is and whether it can be used. Given a PNG, JPEG or WebP written by SR Upscale, it prints the stored record. The exit code is 1 when a file is not usable.

```
srupscale-cli gpu
```

Lists the CUDA devices with their compute capability and memory, and marks the ones that are not supported. These are the numbers `--gpu` takes; CUDA may number the cards differently from other tools such as nvidia-smi. Running `srupscale-cli` with no arguments prints the usage and the same list.

```
srupscale-cli color <input image> <output.png> --model <colour model> [--mode auto|always] [--weight 0..1] [--keep-tint 0..1] [--gpu 0|cpu] [--json <file>]
```

Restores the colours of a faded print without upscaling it, with any of the app's colour models (the files in `res\color`, such as `res\color\faded-prints-1.safetensors`). `--mode auto` (the default) corrects a picture as far as it is sure it needs it (as Auto in the app), `always` in full; `--weight` sets the share directly. `--keep-tint` is the app's Keep tone. The model runs on GPU 0 by default, or on the CPU with `--gpu cpu`, which is nearly as fast. It prints what it measured (the colour change, the measures Auto weighs, its score and the weight it chose); `--json` writes the transform. Unlike the app, `always` also corrects black-and-white pictures. `color` takes a restoration adapter as `--model` too, then with `--transformer` and `--vae`.

```
srupscale-cli tone <input> <output.png> --model <tone adapter> --transformer <4B file> --vae <file> [--highlights 0..2] [--shadows 0..2]
```

Recovers tones without upscaling, as Recover tones in the app.

```
srupscale-cli colorize <input image> <output.png> --model <colorizer file> [--gpu 0] [--strength 0..2]
```

Colours a picture with a colorizer file (a separate download; see [The colorizers](#the-colorizers)) without upscaling it, as Always in the app; `--strength` as `--colorize-strength` above. It needs a graphics card and prints how long the load, the prediction and the colouring took. With a [colour adapter](#the-colour-adapters) as `--model` it also needs the upscaler's `--transformer` and `--vae`, and takes `--tiling` as `upscale` does.

Other commands and options in the usage text are for development.

### Batches from the command line

```
srupscale-cli upscale <file or folder> [...] --out-dir <folder> --transformer <file> --vae <file> [--suffix upscaled] [--type png|jpg|webp] [--recursive] [--overwrite] [options]
```

Upscales every picture given, and every picture in the folders given, into the output folder, with the models loaded once (each separate call loads them again, which takes several seconds). The upscale options above apply to every picture; `--colorize`, `--tone`, `--restore`, `--out-tensor` and `--identity` are for one picture and are refused here.

- Folders are scanned for every type Windows can open, as in the app, in Explorer's order. Earlier results (`*_upscaled.*` with the default suffix) are left out. `--recursive` scans subfolders too and mirrors them in the output folder; reparse points (junctions, links) are not followed, and the output folder is never scanned.
- Each result is named `<name>_<suffix>.<type>`: `--suffix` defaults to `upscaled`, `--type` to `png` (`--quality` goes with `jpg`). Two pictures that would get the same name (`photo.jpg` and `photo.png`) get `_2`, `_3`, and so on; a result already there counts for the picture its record names. The output folder is made if needed.
- A result that is already there is left alone, so a batch that was stopped or failed half way continues where it ended when run again. `--overwrite` replaces them.
- Each picture gets one line (its result, size, tiles and time), then a summary with the counts and the time per tile. A picture that fails (one Windows cannot open, or too large for the chosen type) is reported and the batch goes on, and the exit code is 1. Ctrl+C stops the batch.

```powershell
$sr = "D:\SR Upscale"
& "$sr\srupscale-cli.exe" upscale "D:\Photos\2019" --out-dir "D:\Photos\2019 x2" --recursive --scale 2 --transformer "$sr\models\Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors" --vae "$sr\models\Kandinsky-ImageSR-2.0-VAE.safetensors"
```

## Troubleshooting

- **"Windows protected your PC":** SmartScreen, because the executables are not signed. More info, Run anyway; or unblock the zip (Properties, Unblock) before unpacking.
- **"Engine not found" or "Engine cannot start":** files are missing from `res\`. Copy the whole folder again; `SRUpscale.exe` does not work on its own.
- **"no CUDA device", or "is older than the minimum, 8.6":** update the NVIDIA driver. Cards older than the RTX 30-series are not supported.
- **"Not enough free graphics memory":** close whatever else uses the GPU (games, other AI tools, video in a browser), or switch to the INT8 model. SR Upscale refuses to start rather than spill into system RAM.
- **A run suddenly crawls:** another program took GPU memory during the run and the driver moved part of it into system RAM. Cancel, close that program, Upscale again: finished tiles are kept.
- **"The graphics card stopped responding":** the model was unloaded; press Upscale to load it again. If it keeps happening, update the driver and drop any GPU overclock.
- **"The system is out of memory" or "This picture may not fit in memory":** finished tiles are kept in system RAM. Close memory-hungry programs, or shrink the source with Resize before.
- **The model list is empty although the files are there:** only files the engine recognises are listed, up to four folder levels deep. Check a file with `srupscale-cli info <file>`, then Scan again in Settings > Models.
- **"No VAE found":** use Choose VAE folder... or Download VAE... under the model box.
- **"Models folder not found":** the folder you chose is gone or on a drive that is not connected. Connect the drive, choose another folder, or use the program's own `models` folder, which SR Upscale creates next to `SRUpscale.exe` when it is missing.
- **"Models folder cannot be created":** the program's own `models` folder is missing and SR Upscale cannot write to its own folder, for example under Program Files. Move the SR Upscale folder to a place you can write to, or choose a models folder elsewhere.
- **A download stopped or failed:** Resume continues from where it stopped. A file that fails its SHA-256 check is deleted; download it again. Downloads use the Windows proxy settings.
- **Only part of the picture previews:** the view holds more tiles than Preview tiles at most (64 by default); the nearest ones are computed. Click elsewhere or zoom in to preview another part, or raise the setting in Settings > Engine.
- **1x is missing:** the art0123 checkpoints have no 1x; use an official one.
- **A folder's images are skipped:** they end in `_upscaled` or carry a record. Use Include them in the queue.
- **SR Upscale closes unexpectedly:** turn on Crash log in Settings > Advanced. After the next crash, the start that follows says so, and `SRUpscale.log` beside `SRUpscale.exe` holds what is known: the error and the program part it happened in, also when Windows ended the program itself. Include its last lines when you report the problem.
- **"Windows cannot open … as an image":** install the codec (HEIF, AVIF or Raw Image Extension) from the Microsoft Store, or convert the file.

## What it writes and sends

- **Upscaling metadata:** the settings, the model files' names and fingerprints, the source file's name and its SHA-256. Every result carries it (a JPEG or WebP in its XMP metadata): the app always writes it; the command-line tool leaves it out with `--no-record`. Most editors drop it when they save the picture again.
- **The source's metadata is copied** into the result: EXIF, XMP and text (a JPEG or WebP result gets the EXIF and XMP), which can include the camera, the date and the GPS location. The orientation is reset (it is already applied to the pixels) and the embedded thumbnail is dropped. Strip it before you share a result if that matters to you.
- **Network:** Hugging Face: model downloads when you click Download or first turn on Fast VAE, and the list of adapters when you open it. For a [rented GPU](#rented-gpu), vast.ai and the rented machine: when you save or test a key, when you upscale there, and at each start while a key is saved, to find machines left running. Without a key vast.ai is never contacted. No telemetry, no update checks.
- **Disk:** results go beside the images, into the output folder you set, or into a copy of the folder tree (with copies of the pictures' companion files, and `_sr-upscale-report.csv` in Auto (training buckets)); models go into the models folder; settings go into `SRUpscale.ini` beside the program. A pasted picture is kept in a temporary folder until the app closes. SR Upscale keeps no logs, with two exceptions. If you turn on Crash log (Settings > Advanced), `SRUpscale.log` beside the program holds what is known about crashes, and nothing else (see Crash log above). A rented GPU adds a record of each run (the last 20, see [Rented GPU](#rented-gpu)), notes of its rentals and, during a run, the keys of the connection, normally under `%LOCALAPPDATA%\SRUpscale`.
- **Removing it:** delete the folder. If you used a rented GPU, first make sure that no machine is left on vast.ai and remove the key in Settings > Remote, then delete `%LOCALAPPDATA%\SRUpscale` too.

## Licence

SR Upscale is MIT-licensed, (c) Oleg Afonin; see `LICENSE`. The model weights are not part of SR Upscale and come with their own licence. Third-party components and their licences are listed in `THIRD_PARTY_NOTICES.md` and the `licenses` folder.
