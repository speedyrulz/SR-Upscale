# Restoration

> [!IMPORTANT]
> **Support for these models is preliminary.** They are early versions: the models will change, and so will the controls. Some photos will come out wrong, so look before you keep the result. The models are on Hugging Face: [aoleg/colorize](https://huggingface.co/aoleg/colorize).

SR Upscale can repair two things in old photographs besides their resolution: tones that were lost to clipping, and colors that faded or took on a tint. Both are done by adapters of Kandinsky ImageSR 2.0, the same model that does the upscaling. This page describes how they work, how they relate to [colorizing](COLORIZE.md), and which adapters there are.

## Two kinds of damage

Lost tones and lost colors are separate faults and need separate cures. Clipping destroys information: a burnt-out sky or a blocked shadow is one flat value, and no curve can bring back what is no longer in the file. Fading mostly shifts information: each dye loses density at its own rate and the paper yellows, so the picture gets a tint, weak blacks and low contrast, but most of the original relations between the colors are still there. The first calls for a model that can tell what belongs in the empty area, the second for one that can tell the fault from the subject.

## Recovering tones

Recover tones works before the upscale. The whole photo, reduced to 1024 pixels on the long side, goes through the 4B model with the tone adapter in a single step. The picture that comes out is not used as such. Its lightness is compared with the photo's, and the broad difference becomes smooth fields: one that darkens the highlights, one that lightens the shadows, and one for the color of the parts that changed a lot. The fields are laid on the full-size photo, darkening as a ratio and lightening as an addition, each with its own strength (Highlights and Shadows). The upscaler then gets a photo with plausible lightness where there was only white or black, and draws texture there as it does everywhere else. Moving a slider needs a new upscale, but no new pass of the adapter.

![How Recover tones works: the whole photo, small, is repainted by the model; only two smooth maps are kept, one that darkens and one that lightens; they are laid on the full-size photo, and the upscale draws cloth where there was only white and black](img/restore-1.jpg)

## Restoring colors

Restore colors with an adapter also shows the whole photo to the 4B model once, at 1024 pixels, in a single step. The adapter paints the photo as it should have looked, and the program works out what was changed: one rising tone curve for the whole picture, and for every neighborhood a linear function of the photo's own lightness and color (a guided filter), plus the broad part that such a function cannot express. This change, not the painted picture, is laid on the finished upscale. The colors therefore keep to the photo's own edges at any size, and the detail stays the upscale's. Auto, Always and Keep tone only scale the change, so they need neither a new pass nor a new upscale. The small models of the Restore (fast) group are a different thing, one correction for the whole picture; see [The colour models](README.md#the-colour-models).

![How Restore colors works: the whole photo, small, is repainted by the model; only the change is kept, one tone curve and a color rule for every spot; it is laid on the finished upscale, so the detail stays sharp, while the painted picture itself is soft when enlarged](img/restore-2.jpg)

## What they share with colorizing

All of these adapters are LoRAs of the same kind (rank 64 on 302 layers, about 300 MB) and run beside the unchanged weights of the 4B model, INT8 or BF16; Flash cannot use them. All were trained the same way: a good photo is the target, a deliberately damaged copy of it is the input. All start with the same step, the whole picture at 1024 pixels, so that every object is judged in its context and nothing drifts from tile to tile. In none of them does the model's own picture replace the photo: only a chosen part of the answer is used.

## Where they differ from colorizing

A colorizer gets a photo without colors and has to invent all of them. The invented color is new information that must be placed exactly, which is why colorizing needs a second round, tile by tile, on the finished upscale, and takes about as long as the upscale did. The two restoration functions start from what the photo still has and only say how to change it. Such a change is smooth, so it can be enlarged to any size without running over the edges, and one short pass is enough. They also touch different things: a colorizer sets the color and leaves lightness alone, Recover tones mainly changes lightness, and Restore colors changes both, the lightness through a single curve. Finally, Recover tones is the only one of the three that is applied before the upscale and therefore changes what the upscaler draws.

## Using them together

Recover tones combines with either of the other two; Restore colors and colorizing exclude each other, because a photo either has colors or it does not. The order is fixed: first the tones are recovered, then the photo with its tones recovered is upscaled, and the colors are restored or invented from that recovered photo as well, so that a sky that got its tones back can also get its color. The color is laid on after the upscale, and sharpening comes last. Each additional adapter takes about 0.3 GB of graphics memory.

## What they cannot do

What appears in a fully clipped area is generated, not recovered: it looks plausible and may never have been there. A burnt-out face gets darker but stays flat. White paper can turn slightly gray, and film grain and printing dots become stronger in lifted shadows. A photo of which only one color is left keeps a tint, and an extremely yellowed slide becomes much better but stays warm. A real sunset or lamplight looks like a tint to the adapter; Auto leaves such photos alone, and Keep tone gives the warmth back. Scratches, dust and stains are not removed.

![Four photos, each upscaled only and then restored: on Always, a real sunset loses its orange, a very yellow slide stays warm, a photo with only one color left keeps its tint, and white paper turns gray](img/restore-5.jpg)

## The adapters

The names are those shown in the app. Download them there (Settings > Models > Choose adapters and color models) or from [Hugging Face](https://huggingface.co/aoleg/colorize/tree/main/adapters); the files go into `res\adapters`.

### Recover tones 2 (`tone-2.safetensors`)

A tone adapter (recipe `tone-fields`) for black-and-white and color photographs. It was trained from the bare 4B model for 6,300 steps, the last 5,300 of them with a critic, on about 5,600 photos with a full tonal range. In the damaged copies, the lightest or darkest 2 to 40 % of the picture, or both, were pushed into white or black, abruptly as in a digital picture or gradually as on film; others were made dark as a whole, with the shadows pressed together, like a dark slide; some copies were left undamaged. Photos that are white or black by right (snow, paper, night, silhouettes) are part of the set, so that the adapter learns to leave them alone. On held-out test photos, the mean lightness error in burnt-out areas falls from 10.3 to 4.8 L\*, and in blocked areas from 10.1 to 6.4; an ordinary shadows and highlights slider gets 6.8 and 7.7. On the copies made like dark slides, the error of the whole picture falls from 25.5 to 6.6 (slider: 19.0). Black-and-white and toned photos are shown to the model in gray and keep their own tint. It replaces Recover tones (`tone-1.safetensors`), which was too gentle on dark slides, though slightly better in blocked areas (5.9).

![Photos upscaled only and with Recover tones: a burnt-out crowd gets light gray tones where there was only white, a ticket booth and a school yard that were far too dark become light, and a dog in the dark is left as it was](img/restore-3.jpg)

### Faded photos (`faded-1.safetensors`)

A restoration adapter (recipe `restore-guided`) for color photographs that faded or took on a tint. It continues from the first tone adapter and was trained for another 6,100 steps on about 8,200 good color photos. A little over half of the damage was learned from about 6,100 really faded photos, each described as a 3 × 3 matrix and an offset in optical density; the rest is modeled on how dyes are known to age, such as prints that lose cyan and turn red. In the last round, strong stains were added. Half of the pairs also carry grain, dust and scratches in both the input and the target, so the adapter restores colors without cleaning the picture. On held-out test photos, the mean color error (ΔE2000) falls from 11.0 to 4.3 for typical fading and from 23.6 to 5.2 for strong stains. It is the neutral one of the two: it removes the tint and leaves weak colors as weak as they are.

### Faded photos 2 (`faded-2.safetensors`)

*Not on the download page yet.*

The same recipe, trained for another 1,600 steps from Faded photos, with three changes to the training pairs. A third of the damaged copies lost half to 85 % of their own color, so the adapter learns to bring back colors that are nearly gone. The targets of damaged pairs are slightly lighter in the middle tones and about 15 % more colorful. And where the tint is orange to yellow, a tenth of it stays. On really faded photos the result is brighter and more vivid than with Faded photos, with the same tonal range. The price: with ordinary fading it is slightly less exact, some of the regained colors are guesses, and the lightest tones lie a little closer together.

![Four faded photos upscaled only, with Faded photos and with Faded photos 2: a red, a green, a violet and an orange tint are gone, and with Faded photos 2 the colors are stronger](img/restore-4.jpg)
