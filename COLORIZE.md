# Colorization

> [!NOTE]
> Everything described here is in SR Upscale 0.6.0 and later. The signals come with the program: [get it](https://github.com/speedyrulz/SR-Upscale/releases), pick a model, turn on **Advanced** in the top row, and you're set. The LoRAs and the DDColor models on this page are how I got here. The program used them up to version 0.5.0, and that's what they are still on Hugging Face for: [aoleg/colorize](https://huggingface.co/aoleg/colorize).

Colorization. Simple, huh? Load a Qwen Edit model, Ideogram or Klein 9B, or whatever your favorite edit model is, pass it an image and a prompt. The problem? It's slow. It loads a text encoder. Worst, it hallucinates details; it changes the pixels, not just the colors. But mostly slow. And heavy. Needs dedication, if you know what I mean.

Now, there are lightweight colorizers: [DDColor](https://github.com/piddnad/DDColor), the classic, and [ColorMF](https://github.com/AdelZakirov/ColorMF), a newer method. Those are small networks (DDColor is convolutional with a bit of transformer on top, ColorMF is all transformer) that shrink the image to 512 pixels (DDColor) or 256 (ColorMF), colorize that thumbnail by inventing the colors, and pass the colors back to you. You are free to stretch that output with a bilinear upscaler (or Lanczos, or whatever your favorite thing is) and overlay it on your original black-and-white image.

![A small colorizer squashes a 5000-pixel photo to a 512 by 512 thumbnail, invents colors for that thumbnail, and the colors are stretched ten times and laid over the photo as soft patches](img/colorize-1.svg)

See the problem? Resolution. You are painting over a coloring book, essentially. Blobs and patches of color, in low resolution, laid over a black-and-white image. Remember VHS? *That* look. And it's not just the stretching. In that thumbnail, a face in the back row is a few pixels wide. The network doesn't know it's a face, so it stays gray.

![The same crop colored by DDColor and by a Kandinsky adapter, and below each its color alone: on the left the uniforms drift from dark red to violet and the color runs over the borders; on the right all of them are olive gray and the borders are clean](img/colorize-2.jpg)

On the left, a small colorizer. On the right, one of the adapters this page is about. Both got the uniforms wrong, by the way. They were blue.

That's one part of the problem. The other part is tonal response. See, real silver film responds to different wavelengths in a different manner than color film or digital cameras (early film didn't see red at all), and those simple networks were trained with pairs of color images and their desaturated copies. They never saw a true black-and-white. A speculation? Yes, but it has substance. Try loading a true black-and-white scan into DDColor, and you'll see what I mean. It fails. Miserably.

I measured it, too. On real black-and-white scans, skin, ground and trees are 12 to 17 points lighter (out of 100) than on desaturated color photos. Funny enough, the wavelengths alone don't explain it: render the same color photos with the color sensitivity of film, and skin, ground and trees stay about where they were. It's the tone curve. Real scans have lighter midtones. Feed desaturated color photos to a DDColor I fine-tuned the usual way, and it leaves 30% of the picture gray, which is about right. Feed it real scans, and it's almost half. Matching the tones wins back a third of the difference. The rest? No idea.

![Skin, ground and trees are 12 to 17 points lighter on real black-and-white scans than on desaturated color photos; below, one drawn scene desaturated, on film that sees red and on film blind to red](img/colorize-3.svg)

I tried. I really did. You can download the "Old photos" model and use it to colorize images in SR Upscale. That's DDColor, fine-tuned on old color photos, with the black-and-white copies rendered the way film would see them. You'll see what I mean. It's a toy, a digital coloring book.

![Eight crops from real black-and-white scans, colored by DDColor and by a Kandinsky adapter: DDColor's color changes in the middle of a sleeve or a car, or runs onto the next thing; the adapter's mostly stays where it belongs](img/colorize-8.jpg)

So you have diffusion models (text encoders, VRAM-hungry, slow and heavy) and small networks (fast and lightweight but gimmick-class quality), and next to nothing in between.

Then we have [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). An upscaler. It *upscales* images, but leaves their colors alone (mostly; whatever color shifts it introduces are unwanted and are fixed in post). One step, no prompt, no text encoder. It's deterministic; it invents details, but in a conservative manner. It looks good, but it is not a colorizer.

So there comes an idea: what if we train Kandinsky instead? It was built from a text-to-image model, so it has good world knowledge. It knows styles, it knows film, it knows... a lot. So what if we make *that* model invent colors the way it invents small details?

Long story short, I did it. Twice. The first way works. The second way works too, only it's simpler, faster, and 165 times smaller.

A word on words. An *adapter* is a small file that teaches the upscaler a new trick; the upscaler itself stays as it is. It can be a LoRA, or it can be a signal. What's a signal? We'll get there.

## First, the LoRA

Initially, the idea was training a LoRA. Everyone trains LoRAs, right?

So I trained a few. Each is about 300 MB. It runs beside the 4B model like... like a LoRA, which it is.

The training pairs are made from color photos: the model gets a black-and-white copy and has to come up with the colors of the original. This time, more than half of the copies are rendered as black-and-white film, both the kind that sees red and the kind that doesn't, and the midtones are lifted toward where real scans have them. Many copies are also blurred, noised and JPEG'ed, for that authentic feel.

The photos are mostly historic: from 1940s Kodachrome slides to the early 1990s, with the 1970s and 80s making up the bulk. The modern ones come from [Unsplash Lite](https://github.com/unsplash/datasets), a free archive of nature photography, and from [coyo-hd-11m-llavanext](https://huggingface.co/datasets/CaptionEmporium/coyo-hd-11m-llavanext) (CC BY-SA 4.0), [COYO-700M](https://huggingface.co/datasets/kakaobrain/coyo-700m) and [PixelProse](https://huggingface.co/datasets/tomg-group-umd/pixelprose) (both CC BY 4.0), plus about a hundred of my own. Mind you, those licenses cover the lists and the captions; the photos belong to whoever took them.

After the first round, the colors were right but pale, 60% of the real thing: when in doubt, the model plays it safe. So I added a critic, a second network that looks at the colors and doesn't buy it. Five hundred steps later, we were at 80%. The fun part: modern photos are clean, old ones are not, and the model notices. Show it grain and scratches, and it goes pale. So I had to age the modern photos: grain, dust, hairs, scratches, the works.

All of that on a single RTX 5090.

### The LoRA workflow

You cannot do it in tiles like the upscale; the colors drift between different tiles. Each tile makes its own guess, and the same shirt comes out blue in one tile and red in the next. So it goes like this:

1. **The whole image, small.** 1024 pixels on the long side. That's one tile, it's fast (0.15 to 0.4 s on an RTX 5090), and that's what you see as an instant preview.
2. **The regular upscale.** No adapter here.
3. **The whole image, small, once again,** this time from the finished upscale. Why? Colors made from the original come out 5 to 28% paler. It's a fraction of a second, so why not.
4. **The second round of colorization, now tiled,** at full size. Each tile gets color guidance from its part of the whole image: that soft, blurry color is laid over the black-and-white tile, and the adapter puts it back inside the lines. It was trained to do just that, on tiles with the colors smeared on purpose.

![The workflow in four steps: the whole image colored small, the regular upscale, the whole image colored small again, and the upscale colored tile by tile with the soft color of step three as guidance](img/colorize-4.svg)

Only the colors are taken from the adapter. The detail stays the upscale's, to the pixel. On an RTX 5090, coloring takes about 2 seconds for a 2600 × 1795 image, and about 10 for 5200 × 3590 (24 tiles).

No, we can't do it in a single pass. Not with a LoRA like this:

- **Just stretch the small image?** Hello, coloring book. The model keeps color in cells of 8 × 8 pixels. Stretch 1024 pixels to 5000, and each cell is 40 pixels wide. The blue sweater bleeds into the white collar.
- **Just the tiles?** Blue shirt, red shirt. See above.
- **The whole image at full size?** At 2048 pixels, it takes 16 GB of VRAM and five times as long as at 1024. And that's 2048. Your upscale is 5000.
- **Upscale and colorize at once?** I tried. With the adapter on, the model colors, but it no longer upscales: hardly any new detail, and a pattern all over the image, like burlap.

![Four shortcuts that fail: stretching the small image, tiles alone, the whole image at full size, and upscaling and colorizing at once, which leaves little new detail and a woven pattern](img/colorize-5.png)

So, count the trips. The whole image goes through the model twice, and so does every tile: once to upscale it, once to colorize it. Half of the work goes into tiles that are already done. Another look? Another 300 MB. Faded photo instead of a black-and-white one? Another LoRA, another 300 MB. It works, but simple it is not.

## And then I decided to hack the model

Remember where this upscaler comes from? It used to be a text-to-image model. It had a prompt. A text encoder turned the words into numbers, and the numbers told the model what to paint.

To make an upscaler out of it, its authors trained it with an empty prompt. Always empty. And if the prompt never changes, neither do the numbers, so they wrote them down in a table and threw the text encoder out. That's why it's so light, and that's why there is no prompt.

But the table is still there, right next to the other settings the model reads before every step. It's the place where somebody used to tell the model what to do, and what it says now is "nothing in particular".

So what if I write something else in there?

### A signal

That's all a signal is: a change to that table, and to the settings next to it. 896,000 numbers, 1.8 MB. For comparison, one of my LoRAs is 148 million numbers and 296 MB. The model itself is left alone. Nothing runs beside it. The same math, just with other numbers.

![A LoRA adds new parts beside each of the model's 302 layers, a signal changes only the settings of its 50 blocks; drawn to scale beside the model, a signal is a dot; below, all 896,000 numbers of one signal as a picture, one pixel each](img/colorize-9.png)

What do the numbers say? No idea. Nobody wrote them; they are trained, just like a LoRA is. A seventh of them go where the prompt used to be. The rest are settings for each of the model's 50 blocks: what to amplify, what to shift, how much to let through. Change the settings, and the same model with the same photo makes a different picture.

![How a signal works: once, a text encoder turned a prompt into instructions for the model; in the upscaler, a fixed table says what an empty prompt used to say; a signal changes that table. Below, one photo through the same model with no signal, with two color signals and with the tones signal](img/colorize-10.jpg)

Couldn't I just use words? I tried. I took the text layers of the original model and put them back. The funny thing is, it still paints: start it from noise, give it 24 steps, ask for a red apple next to a blue cup, and that's what you get. But as an upscaler, in one step, it doesn't care. Ask for a color photo, and it stays black and white. Ask for a red tram, then for a blue one, and you get the same gray tram twice. Numbers, it listens to. But don't take a signal for a hidden prompt. It says the same thing to the whole picture: "color this". It can't say "this tie is red"; what goes where is still up to the model. Unless you point at the tie. That's [guided color](#guided-color), and we'll get there.

And who taught the signals? Mostly, the LoRAs did. A signal learns to give the same answer the LoRA would give. So the LoRAs were not for nothing. Is the student as good as the teacher? I did a blind test on 60 photos: I picked the signal 24 times, the LoRA 18 times, and 18 times I saw no difference. Let's call it a draw.

There are limits. One run, one signal: two of them were never taught to work together, and if you add them up, most of the color is gone. And a signal is for one model only. The ones on this page are for the 4B; what they know does nothing to Flash. So Flash got signals of its own, a bit smaller, and learned the same things.

### The new workflow

It takes two signals, one after the other:

1. **The input signal** paints the whole image, small. 1024 pixels, one tile, same as before, and for the same reason: the model has to see the whole picture, or it's blue shirt, red shirt again. Only the colors are kept.
2. **The colors go on the original,** before the upscale. Yes, stretched. Yes, over the lines. Hello, coloring book. Bear with me.
3. **The upscale signal** is on during the regular upscale. It was trained on exactly this mess: photos with smeared colors. The model draws the detail like it always does, and while it's at it, it puts the colors back inside the lines.

That's it. There is no step four. Every tile goes through the model once.

![The new workflow: the whole photo, small, is painted by the model with the input signal; the soft colors are laid over the full-size photo; then a single upscale in tiles, with the upscale signal, draws the detail and puts the colors back inside the lines](img/colorize-11.jpg)

The coloring itself is down to half a second, at 2600 pixels or at 5200: only the first look is extra. The whole job at 5200 × 3590, from loading the model to saving the file, took 19 seconds with the LoRA. With signals, it takes 11. Same RTX 5090.

### Why two of them?

Because these are two different jobs, and they don't fit in the same place. To decide what color a sweater is, the model has to see the whole picture. To draw its threads, it needs the full size, and full size only fits in tiles. A thumbnail can't draw. A tile can't decide. And two signals in one run don't add up, see above.

There's a bonus. The upscale signal doesn't care who painted the photo, or how. It's the same file for any look, for 2x and 4x (not for 1x, not yet), for every step of Creativity. A new look only needs a new input signal, and that's another 1.8 MB. That's how Slide film colors got in, by the way.

![Two crops of an upscale, their colors alone below: the soft colors laid on the photo; the upscale without the upscale signal, with red smears on the faces and colored fringes; and the upscale with it, where the colors stay inside the lines](img/colorize-12.jpg)

Is one pass as good as two? I did a blind test for that, too, on 20 crops at 100%. I picked the old way 6 times, the new way not once, and 14 times I saw no difference. The old way was a little crisper, that's all; a bit of sharpening brings it back.

### One signal, three jobs

With LoRAs, I had one kind for black-and-white photos and another for faded ones. A signal does it all. The same file, the same 1.8 MB:

- **Black-and-white photos.** No colors at all, so it makes them up. That's your regular colorizer.
- **Photos with some color left.** A regular colorizer wants black-and-white. It throws away whatever color survived and guesses everything from scratch. Which is a shame, because something usually survives. This one is allowed to peek. Where something is left, it follows. Where nothing is, it guesses.
- **Faded and tinted photos.** Same thing, really. It looks at the photo in color, tint and all, works out what the colors probably were, and paints them anew.

![The same signal with three kinds of photos: a black-and-white one, one with only some of its color left, and one with a strong tint, each before and after](img/colorize-13.jpg)

You don't have to choose. On Auto, the app looks at the photo: black-and-white and sepia go in as black-and-white, faded ones go in with whatever color they have, and a good color photo is left alone. On Always, everything gets painted, good color photos included. And if you don't agree with how it took your photo, **Treat as** right below lets you choose: Black-and-white or Color.

Either way, the old colors never get into the upscale. They are only there for the first look; after that, the new colors go on a black-and-white copy. Sounds backwards, I know, but a tint that isn't there can't get upscaled.

This used to be a part of [restoration](RESTORE.md). It still is, if you have a box of faded slides, so there's more about it over there.

### The made-up part

Let's be clear: these are not the original colors. Some are, more or less, and some are pure fiction, and the picture won't tell you which is which. So I ran a little test: the same photos with the same signal, once with their colors and once in black and white. Without the hints, the red pram is blue. With them, it's red.

The rest is guesswork. In the group photo, there's one color left, and that's red. Still, everybody got their clothes back: yellow, blue, green, violet. Were they really? Some of it is probably right, because even a very red photo is not equally red everywhere, and the model can tell. Would I swear to that blue dress? No.

![What is led and what is made up: a group photo that is red all over has little color left once the tint is off, and the model paints everybody new clothes; below, the same signal without the photo's colors makes a red pram blue, and with them it stays red](img/colorize-14.jpg)

### Auto contrast

Fading doesn't just eat color, it eats contrast, too. The model has an opinion about that. From the first look, the app takes one more thing besides the colors: a tone curve. It's a single curve for the whole picture, so it can make a photo lighter, darker or punchier, but it can't invent any detail. The Auto contrast slider sets how much of that opinion you take. At 0, the photo keeps its own tones. At 1, you get the whole curve. The default is 0.5; a black-and-white photo has nothing faded about it, so it keeps its own tones. Go ahead and play with it: nothing gets painted again, so it's quick.

![The Auto contrast slider at 0, 0.5 and 1: a dark slide gets lighter snow and keeps its blacks, a pale print gets darker shadows and keeps its whites; under each picture its tones and the curve that was used](img/colorize-15.jpg)

### Styles

The LoRAs are not out of a job. An input adapter doesn't have to be a signal: a LoRA can paint the small picture just as well, and the upscale signal takes it from there. That's what I'm going to use them for: styles. More on the way.

### And the tiles

While I was at it, I also looked at the tiles. The model takes about a megapixel at a time, so a large upscale is cut into tiles. So far, the rule was about the sides: 896 to 1152 pixels each. In other words, squares, give or take. Well, photos are not squares. An HD frame took two tiles, more than half of each covered by the other, plus a strip at the bottom that was computed and thrown away.

But the model doesn't care about the sides. It cares about the area: a long tile takes as much time and memory as a square one. So now the area is the limit, and every photo gets tiles that fit its shape. Lying, standing, both in the same picture. An HD frame is one tile now. The fewer tiles, the faster the upscale, and the fewer seams to hide.

![How tiles are cut: before, every side of a tile had to be 896 to 1152 pixels, so tiles were nearly square; now only the area is limited, so tiles can be long or tall; three pictures take 1, 2 and 7 tiles instead of 2, 4 and 12](img/colorize-16.svg)

The tiles are centered now, too, and reach up to 16 pixels past the edge of the photo. A tile is always a little soft around its rim. This way, some of that rim is outside of your picture.

## Guided color

So the model guesses. Good guesses, mostly, but you were there, and you know the coat was red. So far, all you could do was pick another signal and hope. Now you can tell it: draw one line on the coat, in red, and the model does the rest. The sleeves, the folds, the bit behind the newspaper. It's a part of [Touch-up](README.md#touch-up), and the tools are called Brush and Fill.

Why not just paint the coat yourself? Because that's the coloring book again. You stay inside the lines, you do every fold, and then you find out that one red is not enough for a coat that is half in the sun. The model is good at all of that. It's just bad at reading your mind. So don't paint to the edges. One line will do.

There are two ways this works, because there are two kinds of photos. A black-and-white one has no colors to lose, so the model colors all of it, and your line is a part of the picture. In a color photo, you want one tie changed and everything else left alone. Which of the two you get is up to **Treat as**, under Restore colors: Black-and-white, Color, or Auto, which looks at the photo and picks one. If Restore colors leaves the photo alone, it's always the second one. A faded color photo is a color photo, too: your color goes over the restored ones.

### On a black-and-white photo

This one is almost simple. Your line goes on the gray photo, thinned like watercolor so that the folds still show, and that's the picture the model gets. Same signal, same small look at the whole photo, and out comes a woman in a red coat.

And that's where I thought I was done. The trouble is, it's a new picture. The coat is red, sure, but the sky is a little different, the suitcase is a little different, and the man's coat may have caught some of the red. Add another line, and it all shifts again. You fix one thing, and the ones you were happy with start to wander.

So now it goes like this:

1. **You draw a line,** in any color.
2. **The model colors the photo without it.** That's the picture you had anyway, so it's only done once.
3. **And with it.** Again the whole photo.
4. **What is the thing?** The network that Fill uses (more about it below) looks at the place under your line and says how far the thing goes. The app takes what is inside, and has moved toward your color.
5. **Only that is taken over.** The coat comes from the second picture, everything else from the first. Not almost everything. Everything.
6. **Then the upscale,** as in [the workflow](#the-new-workflow) above. Only the coat and a bit around it are made again.

![Guided color on a black-and-white photo: a red line is drawn on the coat of a woman by the tracks; the model colors the small photo twice, without the line and with it; a network finds the thing the line is on; only the coat is taken from the second picture, and the upscale follows. Below, the result without a line, with a red line on her coat, and with a green one on his as well: only the coats change](img/colorize-17.jpg)

Why bother with a second picture at all, and not just dye the coat red? Because the model doesn't dye it, it colors it, in the light of that photo: the sunny side is a different red than the one in the shade. All the app does is keep the rest out of it, and pull the coat to the red you see in the preview, because the model's idea of your red isn't always yours. Light and dark stay out of that, too.

The signals had to learn this first. To one that has never seen a line, it's just some red paint on a brown coat, and that's what you may get back: a brown coat with a red stripe. By now, every signal in the box that makes colors has learned it: Modern, Vintage, Slide film, and Blurry prints, [the one for soft old prints](RESTORE.md#blurred-prints). If you add one that hasn't, the panel says so.

![Two black-and-white photos with colored strokes on them, colored without the strokes, and with them: a gray balloon turns yellow and a beige suit blue; a blue car turns red and a dark sweater green; everything else stays the same](img/colorize-22.jpg)

### On a color photo

Same idea, but there's more at stake: these colors are real, and the model must not touch anything but the shirt. The problem: it can't color just a shirt. Give it a photo, and it colors the photo. So let it, and throw most of it away:

1. **A gray copy** goes to the model, small, with your line on it. The line gets thinner and paler on the way; more about that below.
2. **The model colors it twice:** once with the line, once without.
3. **The app compares the two.** Whatever moved toward your color is probably the shirt. The network that does [Fill](#fill-one-click) has a look, too, and says where the shirt ends. Without it, a red stroke on a bag could get you a red coat.
4. **Only the shirt goes on the photo,** in the color you picked. If the model was shy about it, the rest of the color is added. Everything else in those two pictures goes in the bin.
5. **The upscale draws it.** Only the shirt and a bit around it are made again.

![Guided color on a color photo: a red stroke is drawn on a woman's blue shirt; the model gets a gray copy with a thin line in half the color, and colors it once with the line and once without; what differs is the shirt; only the shirt gets the new color, and the rest of the photo keeps its own](img/colorize-18.jpg)

This takes a signal of its own, Color strokes. You don't choose it, the program does. It takes 0.7 seconds on an RTX 5090, not counting the upscale.

And what if the model would have made the shirt blue anyway, and blue is what you ask for? Then nothing moves, and there is nothing to compare. So the app asks once more, this time for the opposite color, just to see what moves. And if the model won't budge at all, only the place you've painted gets the color.

### What happens to a stroke

- **Light and dark stay out of it.** Only the color goes on. The same red is dark on a dark coat and light on a light one. It also means that a black coat won't turn white, whatever you pick.
- **Strength is for color photos.** It says how much of the new color goes over the old one. On a black-and-white photo, there is no old one, so there's no Strength. You see the color as you've picked it, and the model gets a thin layer of it. Want a stronger red? Pick a stronger red. A dull one? Most real colors are. The model would hardly notice it, so it gets a louder version, and the app takes the answer back to the color you've picked.
- **Don't be neat.** On a color photo, all the model gets is a thin line down the middle of your stroke. If you went over the edge a little, it will never know.
- **Gray is a color, too.** Except that a gray line on a gray photo is... nothing. So, on a color photo, it goes in as a checker mark, and the signal has learned what that means: no color here, please. On a black-and-white photo, it's the other way around: a small copy of the photo gets a violet tint all over, except under your gray stroke. One more signal, Gray strokes, has learned to take the tint off the whole thing, not just off the line. Where the tint is gone, the app leaves the color out.
- **The last stroke wins.** Paint blue over red, and it's blue, not purple. The same color again only covers more; it doesn't get any denser. If the model has missed a part, draw another one there. And if you change your mind on a black-and-white photo, don't be thorough: once more than half of the old stroke is covered, the rest of it goes, too.
- **Two colors on one thing?** On a color photo, each keeps its place. On a black-and-white one, the model blends them, or just leaves your lines standing there. I tried to get a striped balloon. I got a balloon with three lines on it. Gray is different: if one of the two strokes is gray, the later one gets the whole thing.
- **The Eraser takes your paint off.** That's all it does. It doesn't bring the old color back by itself; without the paint, the model is back to its own idea.

![What becomes of a stroke: only its color is used, and the photo keeps its light and dark, so the same red is dark on dark cloth and light on light; on a black-and-white photo, the model sees a thin layer of the red line, and the coat turns red; on a color photo, the model sees a gray copy with a thin line in half the color, and a checker mark where the stroke is gray](img/colorize-19.jpg)

### Fill: one click

For those who can't be bothered to draw a line. Pick Fill, click the car, done.

This takes another network. It doesn't color anything, it only knows where things end: [SAM 2.1](https://github.com/facebookresearch/sam2) by Meta, the smallest one, all of 62 MB. It looks at the photo once, squeezed to 1024 × 1024, and after that, a click takes a few thousandths of a second. The thing is, a click is not much to go by. Did you mean the door, or the car? It can't know, so it gives three answers, Small, Medium and Large, and you choose.

![How Fill works: a click on the door of a car; a small network looks at the photo once, squeezed to 1024 by 1024, and answers with three areas, the door, most of the body and the whole car; the chosen area gets the color, the model colors the photo, and the upscale follows](img/colorize-20.jpg)

The area gets your color, and from there it goes the same way as a stroke. Almost. On a black-and-white photo, it's still a wish, and inside the area the model has the last word: up there, the chrome stayed chrome, though the tires did catch some of the red. On a color photo, nobody has to find out where the thing ends, because you've just said so: the area is the thing.

### Fill: the sky

The sky got a network of its own. To an object finder, a tree is an object, with all the sky between its branches. Click the sky, and you get a blue sky with a white cutout of a tree in it.

So there's a second one, all of 2 MB, that knows exactly one word: sky. Click the sky, and Medium and Large get both answers put together. Then the area grows into whatever small gaps are left, as long as they are as light as the sky around them. On photos it had never seen, the part of the sky that was left out went down from 17% to 2%. The price is half a percent of things that aren't sky. Small is still the object finder alone, for when you only want the open sky.

![How Fill finds the sky: the object finder takes the open sky and stops at the trees; the sky model takes all of the sky, also what shows between the twigs; both are put together, a pale blue goes on, and the model colors the photo](img/colorize-21.jpg)

### When it doesn't listen

It's still a model. On a black-and-white photo, the color stays on the thing, but what's the thing? Draw a line on a jacket, and the pants may come along, as in the picture with the balloon. If Fill takes too much, choose Small. And if something of the same color is right behind the thing, it may catch a narrow edge of the paint. On a color photo, it can spill onto something of the same kind: you asked for one red coat, and now there are two. A two-tone car needs a line on each tone. Very dark cloth comes out flat in a strong color, and in a color photo, a pale one can come out louder than you wanted. Draw another stroke, pick another shade, or take it off.

And it's your word against the photo's. The model will happily paint that coat red, whether it ever was or not.

## The final look

Honestly, I am amazed. It came out much better than I could ever hope. The model trains well, with a LoRA or a signal. The first 500 steps get you the look; by 1,000 it is mostly usable. (For a LoRA, that's once it can color. From scratch, you'll go through the pale phase first.)

I also counted faces: 89 small ones, marked by hand on real black-and-white photos. My DDColor left 37 of them pale or gray, most of them in one big crowd. Both LoRAs: zero. And the signals? Zero for Vintage colors, one for Modern colors.

The colors are still guesses, of course. Good ones. [Try it](https://github.com/speedyrulz/SR-Upscale/releases).

Now, the images.

![Nine Soviet black-and-white photos, 1968 to 1990, each next to the same photo colored by two signals, one with the look of old color film and one with the look of modern photos; the first one is also colored by DDColor](img/colorize-6.jpg)

![Nine American black-and-white photos from the 1930s and 1940s, each next to the same photo colored by the same two signals; the first one is also colored by DDColor](img/colorize-7.jpg)

Photos: Henri Cartier-Bresson, Galina Kmit, Edgar Bryukhanenko, V. G. Karasyov, Aare Olander, Alexei Bezborodov, Joao Pedro Assumpcao Bastos, and others whose names I couldn't find. American photos: Library of Congress, FSA/OWI Collection.
