# Training sets with SR Upscale

SR Upscale can prepare a set of pictures for training a LoRA: upscale it into a copy of its folder tree with the captions beside the results, crop every picture to the bucket the trainer would use, and write a report of what was done. Everything else is in the [README](README.md).

## A copy of the folder tree

*In a copy of the folder tree* (Settings > Output) is made for image sets, such as a training set with captions:

- A dropped folder `D:\Sets\pick` is upscaled into `D:\Sets\pick_upscaled` (the folder's name, then `_<suffix>`), with the same subfolders. A result keeps its picture's name, with the extension of the chosen file type: `bw\photo.jpg` becomes `pick_upscaled\bw\photo.png`. A file dropped on its own goes into a copy of its folder the same way.
- *Where the copy goes:* empty, the copy goes beside the folder; Browse puts it in another folder (`E:\Out\pick_upscaled`), and Beside the folder empties the box again.
- **The files that belong to a picture come along:** every other file in its folder with the same name before the extension (`photo.txt`, `photo.caption`, `photo.json`, ...) is copied beside its result once the result is written. Pictures the app can open are not copied as companions, nor trainer caches (`.npz`, `.safetensors`). Other files (such as a `tree.txt` listing) are not copied, and folders without results are not made. Names are kept as they are, and an existing file is never replaced; a companion that cannot be copied is noted on the picture's row, and the result stays.
- **Stop and go on later:** a result that is already in the copy counts as done. Click Upscale again and only the pictures without a result are upscaled; the others show *Done earlier* and are not touched, but companions missing beside them are copied.
- **Two pictures, one result name:** `photo.jpg` and `photo.png` in one folder would both become `photo.png`. The first in the queue is upscaled; the other is marked *not upscaled* with the first one's name. Results are never numbered in this mode.
- **Nothing is written in the folder being upscaled:** a run whose copy would land inside a dropped folder, be that folder, or contain it (for example a copy folder chosen inside the set) does not start, and the message says why.

## Settings > Advanced

![Settings, Advanced](img/settings-advanced.png)

**Training buckets** apply when Input size is *Auto (training buckets)*:

- **Trainer:** AI Toolkit or Musubi Tuner: whose bucket sizes the pictures are cropped to.
- **Resolution:** 2048, 1536, 1280, 1024 (the default), 768 or 512: the tier each picture aims for.
- **When a source is too small:** *Lower tier* (the default) or *4x, then lower tier*.
- **Minimum tier:** 512 by default, never above the resolution. A source too small even for it is skipped.
- **Faithful recipe:** *Slightly reduced* (the default) gives the model a little less than the bucket, in whole tiles, at about half the time; *Full size* gives it the whole bucket and reduces the output by half.
- **Detail and grain:** a slider from *Faster* (0) to *More faithful* (2), default 1: how much fine detail or film grain makes a picture get the faithful recipe instead of the cheap one (see *Which recipe* below).

## Training buckets

*Input size > Auto (training buckets)* prepares a set for training a LoRA. Input size is there while the **Advanced** button in the top row is on. Each picture goes to the family of aspect ratios nearest its own (9:16, 2:3, 4:5, 1:1, 5:4, 3:2 or 16:9) and is cropped to the bucket the trainer would use for it, so the trainer does not crop or rescale it again. The crop is centred, or a third from the top for portrait buckets.

- **Which tier:** from the resolution set in Settings > Advanced down to the minimum tier, the first whose bucket the crop reaches at x2 (within 3 %), or at x4 when *4x, then lower tier* is chosen. Tiers below the resolution go into the same folders. A source too small for the minimum tier is skipped, not failed: its row says *Skipped: too small for 512*.
- **Which recipe:** each picture gets one of two. The *cheap* one gives the model half the bucket and takes the model's x2 output as it is: the fastest, and it smooths what lies below the model's input size, which is what removes the dots of a printed screen. The *faithful* one gives the model more of the source (see *Faithful recipe* above), so fine detail and film grain survive. Three numbers, measured on each picture before it goes to the model, decide:
  - *screen score*: how strongly a regular dot pattern (a printed halftone screen) stands out in the picture's spectrum, on up to 36 patches of 256 x 256 across the whole source. A score of 10 or more means a printed screen: always the cheap recipe.
  - *top*: the fine detail the cheap recipe would lose, the standard deviation of the crop at bucket size minus the crop at half size enlarged back.
  - *grain*: the noise in the flattest fifth of the picture, after a slight blur is taken away.
  - A crop smaller than its bucket always gets the faithful recipe (there is nothing to spare); a picture that needs x4 has no choice. Otherwise the faithful recipe when *top* or *grain* is above the slider's value: top 9.0, 7.0 or 6.0; grain 4.0, 3.0 or 2.5, for 0, 1 and 2. Measuring takes about a tenth of a second per picture.
- **What the model gets:** the crop is reduced to the recipe's input, never enlarged; after the model, Colour fix, Fidelity and Restore colors, the result is resampled to the bucket exactly. Both reductions take, for each output pixel, the plain average of the source pixels whose centres fall inside it (the box filter of the Pillow library, with which the recipes were tested): softer filters, an exact area average included, lose part of the grain and the finest detail. The same size is copied as it is; an enlargement, at most 3 %, is Mitchell. A transparent source is put on white.
- **In the window:** Scale is set per picture and greyed out; Sharpen is off (it does not belong in a training set); Creativity is the mode's own (1 by default) and the ordinary one comes back when you leave the mode. The line under the mode names the trainer and resolution. A saved row reads *Saved; 1152 x 768, faithful* or *Saved; 1152 x 768, cheap*, with *at tier 768* when a lower tier was used. The viewer's *before* is the crop.
- **The report:** with *In a copy of the folder tree*, the copy's top folder gets `_sr-upscale-report.csv` (UTF-8, comma-separated, one header): one line per picture saved, skipped or failed, written as each one finishes. It lists the source and result, the source size, the trainer, resolution and tier, the bucket, the crop box, the scale, the recipe and the model's input size, the tiles, Creativity, whether the picture is black and white, the screen score and its period in pixels, top and grain (for a crop at least as large as its bucket), the slider, and with Restore colors on the share of the colour correction applied and the colour change the model measured; a saved row's note says why it got its recipe (*screened*, *detail*, *grain*, *plain*, *smaller than its bucket*). A resumed run adds lines for the new pictures only. Other output locations write no report.
- Each result's stored settings include the mode, its settings and what it did with the picture, so opening a result restores the mode.

Only want the pictures at a certain size, with no cropping? Leave the mode off, and set *Output size* to *Area* and 1024. Your trainer does the buckets.
