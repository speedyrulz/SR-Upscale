# Restoration

> [!NOTE]
> Everything described here is in SR Upscale 0.6.0 and later, and the signals come with the program: [get it](https://github.com/speedyrulz/SR-Upscale/releases). Some photos will come out wrong, so look before you keep the result. The LoRAs and the small networks are how I got here; the program used them up to version 0.5.0.

SR Upscale can repair two things in old photos besides their resolution: tones that were lost to clipping, and colors that faded or took on a tint. Both are done by the upscaler itself, Kandinsky ImageSR 2.0, with a small adapter to tell it what to do. This page is about how that works, and about what I tried before. If your photo is black and white and you want it in color, that's [the other page](COLORIZE.md).

## Two kinds of damage

Lost tones and lost colors are different faults, and they need different cures.

Clipping destroys information. A burnt-out sky or a blocked shadow is one flat value, and no curve can bring back what is no longer in the file. Something has to be made up.

Fading mostly shifts it. Each dye goes at its own rate and the paper yellows, so the picture gets a tint, weak blacks and low contrast, but a lot of the original color is still in there. Until it isn't.

## What I started from

**Small networks.** The first ones I trained are tiny, 1.2 MB each. They look at a 256-pixel copy of the photo and work out one correction for the whole picture. Fast, and it can't move a single pixel. But it's one correction. If a print is red on the left and fine on the right, both sides get the same treatment. More about them in the [README of version 0.4.0](https://github.com/aoleg/SR-Upscale/blob/v0.4.0/README.md#the-colour-models).

**LoRAs.** Then I did the same thing as with [colorizing](COLORIZE.md#first-the-lora), and trained LoRAs: one for lost tones, one for faded photos, then one more for badly faded photos. That last kind never painted anything. It worked out how the colors should *change*, spot by spot, and laid that change on the finished upscale. Faithful, but it can't bring back what isn't there. Take the tint off a slide that's gone completely red, and what's underneath is... gray. The color didn't change; it left. Restore that, and you get a very neat gray photo.

**One more LoRA,** then: a colorizer that's allowed to peek at the old colors. That one paints. I put it against the restoring one in a blind test on 40 tinted photos, and picked the painting one 24 times, the restoring one 15 times, with one tie. A lead, not a landslide. But it paid for that with an extra round through all the tiles, just like colorizing.

Add it up: four LoRAs, 1.2 GB, and three different workflows, just to fix old photos.

## The idea of a signal

The long version is [over here](COLORIZE.md#and-then-i-decided-to-hack-the-model). The short one: this upscaler used to be a text-to-image model. The place where the prompt went in is still there, only the prompt is always empty. A *signal* is a small set of learned settings, some for that place and some for the rest of the model: 896,000 numbers, 1.8 MB, that tell the model to do something else for a change. The model itself stays as it is, and nothing runs beside it.

For old photos, there are three kinds:

- **The tones signal** looks at the whole photo and says where it should be darker or lighter.
- **A color signal** looks at the whole photo and paints its colors anew. These are the same files that color black-and-white photos.
- **The upscale signal** is on during the upscale and keeps the new colors inside the lines.

That's 5.4 MB instead of 1.2 GB. And one workflow.

## Recovering tones

This one goes first, before anything else.

1. **One look at the whole photo.** 1024 pixels, one step, with the tones signal on. The model repaints the photo the way it thinks it should have come out.
2. **Only the change is kept:** two smooth maps, one that darkens the highlights and one that lightens the shadows. The painting itself is small and soft, so it goes in the bin.
3. **The maps go on the photo,** at its full size. Each has a slider, Highlights and Shadows.
4. **The upscale does the rest.** It used to see plain white and solid black, and there's nothing to draw in either. Now it sees light gray and dark gray, and draws texture there like it does everywhere else.

![How Recover tones works: with the tones signal, the model repaints the whole photo, small; only two smooth maps are kept, one that darkens and one that lightens; they are laid on the full-size photo, and the upscale draws cloth where there was only white and black](img/restore-1.jpg)

If you move a slider, the upscale has to run again, because the model gets a different photo. The signal doesn't.

Nothing clipped, nothing to recover: on many photos, you won't see any difference. That's not a bug.

What's different from the LoRA? The size. 1.8 MB instead of 296. The method worked, so I left it alone, and the signal learned from the LoRA. On 112 test photos, the LoRA brings the average lightness error down from 9.1 to 3.8, the signal to 4.2. It has one weak spot: a black that is supposed to be black comes out a little lighter, by about one point out of 100.

![Photos upscaled only and with Recover tones: a burnt-out crowd gets light gray tones where there was only white, a ticket booth and a school yard that were far too dark become light, and a dog in the dark is left as it was](img/restore-3.jpg)

## Restoring colors

Here, the method is new, too. As it turned out, a faded photo is just a black-and-white photo with hints. So the same signal does both.

1. **One look at the whole photo, in color,** tint and all, with a color signal on. The model paints the photo the way it thinks it looked before the chemistry gave up. Where something is left, it follows. Where nothing is, it guesses.
2. **Two things are kept:** the colors, and one curve for the tones. The [Contrast](COLORIZE.md#contrast) slider sets how much of that curve you get.
3. **The new colors go on a black-and-white copy of the photo,** at its full size. A tint that isn't there can't get into the upscale.
4. **One upscale,** with the upscale signal on.

![The old way and the new way with the same tinted photo: before, the model only worked out how the colors should change, and the change was laid on the finished upscale; now, it paints new colors, they go on a black-and-white copy, and a single upscale puts them inside the lines](img/restore-2.jpg)

### How it's different

**It paints.** The old way took the colors that were there and shifted them. If a dress went gray, it stayed gray. The new way drops the old colors and paints new ones. It fills the gaps, it gets rid of blotches, and it makes things up. [How much of it is made up?](COLORIZE.md#the-made-up-part) More than you'd think.

**The order.** The old way fixed the colors after the upscale. The new one does it before, so the model never sees the tint while it draws the detail.

**The price.** If the colors are all there and only shifted, the old way was the more faithful one. The new one paints anyway.

### The results

The same photos, both ways. The new one looks better, and that's the catch: a made-up jacket looks just as good as a real one.

![Five faded color photos, upscaled only, corrected the old way, and painted with a color signal: red blotches are painted over, people in a red photo get blue, green and yellow jackets, violet and magenta leave the shadows, two orange sweaters turn red, and a green flood gets bluish water](img/restore-4.jpg)

### "Why not just auto-balance?"

I knew you'd ask. Automatic color balance is that one button in every photo editor. No AI, just arithmetic: stretch red, green and blue until each of them goes from black to white. Smarter ones also make the middle tones gray. It's instant, it's free, and on a slight tint it does the job.

The problem? It has no idea what's in the photo. It has one correction for the whole picture, so when the tint is stronger on the left, you get two tints instead of one. If a picture is cyan because of a tint, gray midtones are a good idea; if it's half sky, they'll paint the ground red. Mind you, in the last row the plain one does just fine. One tint, evenly spread: that's what it's for.

![Four extreme tints, orange, violet, cyan and yellow-green, with two kinds of automatic color balance and with a color signal: auto balance cleans the yellow-green one, but turns the orange one yellow and cyan, leaves the violet one violet, or paints the ground of the cyan one red](img/restore-6.jpg)

## Both at once

Tones first, then colors, then the upscale. That's two quick looks at the small photo instead of one, because a single run only takes a single signal. The colors are painted on the photo with its tones recovered, all the way, wherever the sliders are. So a sky that got its tones back can also get its color. In that case, try Contrast at 0: the tones have been taken care of already, no need to do it twice.

![Two photos, upscaled only, with their colors restored, and with their tones recovered as well: a street with an orange tint, where the tint is gone and the shadows open up, and an underexposed one that loses its blue tint and stays dark](img/restore-5.jpg)

## Where it gives up

Whatever appears in a fully clipped area is made up. It looks plausible, and it may never have been there. A burnt-out face gets darker but stays flat, and a sky that has gone completely white stays pale. White paper can turn slightly gray. Film grain gets stronger in lifted shadows.

It also paints when it shouldn't. A real sunset looks a lot like a tint, so on Always, it loses most of its orange. On Auto, the app leaves this one alone. And if there's only one color in the whole photo, taking it off doesn't bring the others back: the snow stays beige, the sky stays gray.

![A real sunset that loses most of its orange, and a slide that is yellow all through: the yellow is off, but the snow is beige and the sky is gray](img/restore-7.jpg)

Scratches and dust stay, as always. This is not that kind of tool. And it's for photos and the 4B model only: no video, no Flash.
