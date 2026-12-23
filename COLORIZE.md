# Colorization

Colorization. Simple, huh? Load a Qwen Edit model, Ideogram or Klein 9B, or whatever your favorite edit model is, pass it an image and a prompt. The problem? It's slow. It loads a text encoder. Worst, it hallucinates details; it changes the pixels, not just the colors. But mostly slow. And heavy. Needs dedication, if you know what I mean.

Now, there are lightweight colorizers: [DDColor](https://github.com/piddnad/DDColor), the classic, and [ColorMF](https://github.com/AdelZakirov/ColorMF), a newer method. Those are small networks (DDColor is convolutional with a bit of transformer on top, ColorMF is all transformer) that shrink the image to 512 pixels (DDColor) or 256 (ColorMF), colorize that thumbnail by inventing the colors, and pass the colors back to you. You are free to stretch that output with a bilinear upscaler (or Lanczos, or whatever your favorite thing is) and overlay it on your original black-and-white image.

![A small colorizer squashes a 5000-pixel photo to a 512 by 512 thumbnail, invents colors for that thumbnail, and the colors are stretched ten times and laid over the photo as soft patches](img/colorize-1.svg)

See the problem? Resolution. You are painting over a coloring book, essentially. Blobs and patches of color, in low resolution, laid over a black-and-white image. Remember VHS? *That* look. And it's not just the stretching. In that thumbnail, a face in the back row is a few pixels wide. The network doesn't know it's a face, so it stays gray.

![The same crop colored by DDColor and by the Vintage film adapter, and below each its color alone: on the left the uniforms drift from dark red to violet and the color runs over the borders; on the right all of them are olive gray and the borders are clean](img/colorize-2.jpg)

On the left, a small colorizer. On the right, one of the adapters this page is about. Both got the uniforms wrong, by the way. They were blue.

That's one part of the problem. The other part is tonal response. See, real silver film responds to different wavelengths in a different manner than color film or digital cameras (early film didn't see red at all), and those simple networks were trained with pairs of color images and their desaturated copies. They never saw a true black-and-white. A speculation? Yes, but it has substance. Try loading a true black-and-white scan into DDColor, and you'll see what I mean. It fails. Miserably.

I measured it, too. On real black-and-white scans, skin, ground and trees are 12 to 17 points lighter (out of 100) than on desaturated color photos. Funny enough, the wavelengths alone don't explain it: render the same color photos with the color sensitivity of film, and skin, ground and trees stay about where they were. It's the tone curve. Real scans have lighter midtones. Feed desaturated color photos to a DDColor I fine-tuned the usual way, and it leaves 30% of the picture gray, which is about right. Feed it real scans, and it's almost half. Matching the tones wins back a third of the difference. The rest? No idea.

![Skin, ground and trees are 12 to 17 points lighter on real black-and-white scans than on desaturated color photos; below, one drawn scene desaturated, on film that sees red and on film blind to red](img/colorize-3.svg)

I tried. I really did. You can download the "Old photos" model and use it to colorize images in SR Upscale. That's DDColor, fine-tuned on old color photos, with the black-and-white copies rendered the way film would see them. You'll see what I mean. It's a toy, a digital coloring book.

![Eight crops from real black-and-white scans, colored by DDColor and by the Vintage film adapter: DDColor's color changes in the middle of a sleeve or a car, or runs onto the next thing; the adapter's mostly stays where it belongs](img/colorize-8.jpg)

So you have diffusion models (text encoders, VRAM-hungry, slow and heavy) and small networks (fast and lightweight but gimmick-class quality), and next to nothing in between.

Then we have [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). An upscaler. It *upscales* images, but leaves their colors alone (mostly; whatever color shifts it introduces are unwanted and are fixed in post). One step, no prompt, no text encoder. It's deterministic; it invents details, but in a conservative manner. It looks good, but it is not a colorizer.

So there comes an idea: what if we train Kandinsky instead? It was built from a text-to-image model, so it has good world knowledge. It knows styles, it knows film, it knows... a lot. So what if we make *that* model invent colors the way it invents small details?

Long story short, I did it. I trained an adapter that turns Kandinsky ImageSR 2.0 into a colorizing model. Well, actually, a bunch of adapters, with more on the way. The training code: https://github.com/aoleg/kandinsky-trainer

## The adapters

Each adapter is a LoRA, about 300 MB. It runs beside the 4B model like... like a LoRA, which it is.

The training pairs are made from color photos: the model gets a black-and-white copy and has to come up with the colors of the original. This time, more than half of the copies are rendered as black-and-white film, both the kind that sees red and the kind that doesn't, and the midtones are lifted toward where real scans have them. Many copies are also blurred, noised and JPEG'ed, for that authentic feel.

- **Vintage film.** Looks like old color film: calm, a bit muted, warm. Trained on about 28,000 photos, mostly historic: from 1940s Kodachrome slides to the early 1990s, with the 1970s and 80s making up the bulk. The rest is mostly a part of the [Unsplash Lite](https://github.com/unsplash/datasets) set, a free archive of nature photography, and about a hundred of my own photos. It took three rounds, some 11,700 steps in total, six and a half hours. After round one, the colors were right but pale, 60% of the real thing: when in doubt, the model plays it safe. Round two added a critic, a second network that looks at the colors and doesn't buy it. Five hundred steps later, we were at 80%. Round three taught it to work in tiles; more on that below. A quirk: dark coats lean toward purple. That's not the model, that's the film. In the original photos, 9% of the dark areas are purple, too.
- **Modern look.** Looks like the photo was taken yesterday: neutral whites, clean skies, stronger colors. It picks up where Vintage film left off, for another 3,500 steps and two and a half hours, on a different mix: 60% modern photos, 40% historic. About 3,300 of the modern ones come from [coyo-hd-11m-llavanext](https://huggingface.co/datasets/CaptionEmporium/coyo-hd-11m-llavanext) (CC BY-SA 4.0), [COYO-700M](https://huggingface.co/datasets/kakaobrain/coyo-700m) and [PixelProse](https://huggingface.co/datasets/tomg-group-umd/pixelprose) (both CC BY 4.0), the rest mostly from Unsplash Lite. Mind you, those licenses cover the lists and the captions; the photos belong to whoever took them. The fun part: modern photos are clean, old ones are not, and the model notices. Show it grain and scratches, and it goes pale. So I had to age the modern photos: grain, dust, hairs, scratches, the works. The yellow-green tint of old film was gone in the first 500 steps. What it's not good at: sunsets come out paler than with Vintage film, and clothes lean toward purple and blue.

Both were trained on a single RTX 5090, in a single day. On the way: blown-out skies and faded color prints.

## The workflow

You cannot do it in tiles like the upscale; the colors drift between different tiles. Each tile makes its own guess, and the same shirt comes out blue in one tile and red in the next. So it goes like this:

1. **The whole image, small.** 1024 pixels on the long side. That's one tile, it's fast (0.15 to 0.4 s on an RTX 5090), and that's what you see as an instant preview.
2. **The regular upscale.** No adapter here.
3. **The whole image, small, once again,** this time from the finished upscale. Why? Colors made from the original come out 5 to 28% paler. It's a fraction of a second, so why not.
4. **The second round of colorization, now tiled,** at full size. Each tile gets color guidance from its part of the whole image: that soft, blurry color is laid over the black-and-white tile, and the adapter puts it back inside the lines. It was trained to do just that, on tiles with the colors smeared on purpose.

![The workflow in four steps: the whole image colored small, the regular upscale, the whole image colored small again, and the upscale colored tile by tile with the soft color of step three as guidance](img/colorize-4.svg)

Only the colors are taken from the adapter. The detail stays the upscale's, to the pixel. On an RTX 5090, coloring takes about 2 seconds for a 2600 × 1795 image, and about 10 for 5200 × 3590 (24 tiles).

No, we can't do it in a single pass:

- **Just stretch the small image?** Hello, coloring book. The model keeps color in cells of 8 × 8 pixels. Stretch 1024 pixels to 5000, and each cell is 40 pixels wide. The blue sweater bleeds into the white collar.
- **Just the tiles?** Blue shirt, red shirt. See above.
- **The whole image at full size?** At 2048 pixels, it takes 16 GB of VRAM and five times as long as at 1024. And that's 2048. Your upscale is 5000.
- **Upscale and colorize at once?** I tried. With the adapter on, the model colors, but it no longer upscales: hardly any new detail, and a pattern all over the image, like burlap.

![Four shortcuts that fail: stretching the small image, tiles alone, the whole image at full size, and upscaling and colorizing at once, which leaves little new detail and a woven pattern](img/colorize-5.png)

## The final look

Honestly, I am amazed. It came out much better than I could ever hope. The model trains well. The first 500 steps get you the look; by 1,000 it is mostly usable. (That's once the adapter can color. From scratch, you'll go through the pale phase first.)

I also counted faces: 89 small ones, marked by hand on real black-and-white photos. My DDColor left 37 of them pale or gray, most of them in one big crowd. Both adapters: zero.

The colors are still guesses, of course. Good ones. [Try it](https://huggingface.co/aoleg/colorize/tree/main/adapters).

Now, the images.

![Nine Soviet black-and-white photos, 1968 to 1990, each next to the same photo colored by the Vintage film and the Modern look adapters; the first one is also colored by DDColor](img/colorize-6.jpg)

![Nine American black-and-white photos from the 1930s and 1940s, each next to the same photo colored by the Vintage film and the Modern look adapters; the first one is also colored by DDColor](img/colorize-7.jpg)

Photos: Henri Cartier-Bresson, Galina Kmit, Edgar Bryukhanenko, V. G. Karasyov, Aare Olander, Alexei Bezborodov, Joao Pedro Assumpcao Bastos, and others whose names I couldn't find. American photos: Library of Congress, FSA/OWI Collection.
