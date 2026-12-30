# Video upscaling

SR Upscale upscales videos using the stills model, processing videos frame by frame.

## The idea

This is not a video model. True video upscalers exist, and they are a different story. Here, a still-image upscaler is run on one frame after another: each frame is decoded, upscaled on its own and handed to the encoder. Nothing is carried over from one frame to the next, so there is no temporal smoothing. The small differences the model makes between neighbouring frames get lost in motion and in the encoder; on the test clips I couldn't see any flicker.

One thing you can see is Creativity. At 8, the videos get that early-AI look; things like single hairs moving in weird ways can happen; up to 4 (the default) looks fine (depends on the video). The setting keeps its full range for videos; your call.

## Speed

Per frame, on an RTX 5090, with the model loaded, measured with version 0.3.4 on a 720 × 432 clip (which comes out as 1200 × 720 in HD and 1800 × 1080 in Full HD):

| Output | 4B model (INT8) | Flash (INT8) |
|---|---|---|
| HD (1200 × 720) | 0.303 s | 0.222 s |
| Full HD (1800 × 1080) | 0.486 s | 0.329 s |

The smaller Flash model is faster, but not by much: 25 to 35 % per frame. Most of the time doesn't go into the transformer anyway. A good part of each tile is the VAE, which takes the frame into the model's latent space and back, and with Flash it is more than half the tile time. So the bigger gains came from the optimizations:

- **The VAE runs in FP16 and accumulates in FP16.** GeForce cards throttle tensor-core math that accumulates in FP32, and BF16 has no other kind. The VAE takes about a quarter less time, and checked against a float32 VAE it is closer to it than the BF16 reference. Before that, the same frames took 0.389 / 0.334 s (HD) and 0.620 / 0.501 s (Full HD).
- **Fitted tiles.** Sized for the frame: a Full HD frame takes 2 tiles instead of 6 on the old 1024 grid. Since 0.4.1, only their area is limited, so an HD frame is a single tile. The figures above are from before that.
- **The next frame goes through the model while this one is blended.** The blend runs on the CPU; the graphics card no longer waits for it. With faster kernels, that took a frame from 0.356 / 0.302 s (HD) and 0.574 / 0.455 s (Full HD) in 0.3.2 to 0.321 / 0.241 s and 0.551 / 0.351 s in 0.3.3.
- **Tile stages overlap.** While the model works on one tile, the VAE decodes the tile before it and encodes the tile after it. That took another 6 to 8 % off each frame in 0.3.4, to the figures above.
- **No frames on disk.** Frames go from the decoder through the model to the encoder in memory; the output file is written about once per second of video.

Still, this is not real time and won't be. A ten-minute clip in Full HD at 25 frames per second is about an hour and a half with Flash and two hours with the 4B model. Start it and go do something else.

## How to use

Open or drop a video like a picture. Pictures and videos can share the queue: the pictures go first, then each video in turn.

- **Model and Creativity** at the top of the left panel apply to videos too. Everything in the Stills group (sharpening, colour fixes, Restore colors, Fidelity) does not.
- **Video size** (Videos group): HD, Full HD, 2x or 4x. HD and Full HD fit the frame inside 1280 × 720 or 1920 × 1080 at the source's aspect ratio, no black bars: a 4:3 source becomes 960 × 720, and a portrait video stays portrait. 2x and 4x double or quadruple the source's own size. Each entry shows the size you'll get.
- **Quality** (Videos group): Small files, Balanced, High (the suggested one) or Highest (for further editing; the files are big).
- **Settings > Video:** codec, bit depth, file format and encoder. The default is H.264 in MP4 through the NVIDIA encoder. H.265 makes smaller files, and in 10-bit it avoids banding in skies and shadows; it needs the NVIDIA encoder. When the NVIDIA encoder can't be used, the Windows H.264 encoder on the CPU takes over, with files about one and a half times bigger.
- **4x of anything wider or taller than 1024 pixels** is too large for the NVIDIA H.264 encoder (4096 × 4096 at most), so with the NVIDIA or Automatic encoder such a video is encoded with H.265, that video only. The Videos group says so before you start. The Windows encoder, if you chose it, stays with H.264: it takes frames up to about 8192 × 4352.
- **Sound, subtitles and chapters** are copied as they are. File format Automatic writes MP4, or MKV when the source has sound or subtitles that MP4 can't hold.
- **Stopping:** stop any time, close the app, or let it crash; open the same video again and Upscale continues from the last part saved, every frame once. After a crash, a few seconds of video at most are computed again. A job keeps the size, Creativity and model it was started with; to change them, press Cancel beside Upscale. The job ends, the part made so far stays (as `video_upscaled.mp4`), and the next upscale starts from scratch as `video_upscaled_2.mp4`. An MP4 made over several sessions is a fragmented MP4, which some TVs and editors don't like, so when it is done you're offered a one-time rewrite as a standard MP4 (a copy, not a new encode); the same is in the video's right-click menu in the queue.
- **The viewer** plays the part that's already done, with the before | after divider. A frame from the part that isn't done yet can be upscaled as a still.

From the command line:

```
srupscale-cli video <input> <output.mp4|.mkv> --mode hd|fullhd|2x|4x --transformer <file> --vae <file> [--codec h264|h265] [--bits 8|10] [--quality compact|standard|high|maximum] [--creativity 0..8] [--resume]
```

`--resume` continues a stopped job; the usage text lists the rest.

## What it doesn't do (yet)

HDR sources (refused with a message), AV1, Intel and AMD encoders, several graphics cards on one video, temporal smoothing.
