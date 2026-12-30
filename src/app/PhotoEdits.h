// What the left pane and Touch-up change about a photo before it is upscaled. In this order: Recover tones; the touch-up's sliders for the tones; the
// black-and-white copy, or the colors a signal lays on it; the touch-up's Saturation, Vibrance, Warmth and Tint, Dodge and Burn, and the color
// laid on by hand (TouchPicture.h). All of it runs in one float buffer, from the file's own pixels (resized in float, where it is resized):
// nothing is rounded or cut between the steps, and once at the end, where the engine's input is 8 bits. And the other end: the file of an
// edited photo that is brought to the size of its bucket or saved in one channel, both from the result in float.
// A photo that nothing edits takes neither way: its files stay as they are, byte for byte.
// Plain C++ over the engine's thread-safe calls; runs on worker threads. Memory that is not there: std::bad_alloc.
#pragma once

#include "Buckets.h"
#include "Compose.h"
#include "Engine.h"
#include "TouchPicture.h"

#include <future>

namespace srup_app
{
    // What another thread draws. Empty when that thread leaves it out, and when `stop` says so meanwhile.
    TouchDrawn WaitFor(std::shared_future<TouchDrawn> const& drawn, StopAsked const& stop);

    struct InputEdits
    {
        std::shared_ptr<AdapterFields const> tones; // Recover tones ...
        double highlights = 0, shadows = 0;         // ... as far as its sliders say
        bool grey = false;                          // its black-and-white copy, the mean of red, green and blue: for a guided colorizer
        std::shared_ptr<AdapterFields const> paint; // the colors a signal laid on it, or the photo it drew anew
        double strength = 1;                        // Recolor strength, for those colors: laid on here only with Saturation, Vibrance, Warmth or Tint
        TouchStatePtr touch;                        // the touch-up; needs `light`
        std::shared_ptr<PhotoLight> light;
        std::shared_ptr<AdapterFields const> strokes; // the colors that the model gave for its strokes and fills; none: they are laid on as they are
        std::shared_future<TouchDrawn> drawn; // all that is laid on, which another thread draws already; not valid, or another place's in the end: drawn here
        // Without the colors laid on by hand: what is to see the photo as it was before them. The rest is as it is.
        InputEdits WithoutColors() const;
        bool Any() const { return (tones && (highlights > 0 || shadows > 0)) || grey || paint || !SamePhoto(touch, nullptr); }
    };

    // The same without the colors laid on by hand, but with Dodge and Burn: what the photo stays like beside them.
    InputEdits WithoutColors(InputEdits const& edits);
    // Whether that is the same photo for both: their sliders, Dodge and Burn.
    bool SameButForColors(TouchStatePtr const& a, TouchStatePtr const& b);

    // Where its pixels come from: the file as it was read, and how that becomes the engine's input.
    struct PhotoSource
    {
        EngineImage file, input; // the same one when nothing resizes or crops it; `file` may be missing: `input` is all there is, then
        SourceRect region;       // the part of `file` that `input` shows; when they are the same one, not set
        bool automatic = false;  // Auto (training buckets): its own filters
        bool upscaled = false;   // several passes: `input` is the result of the one before the last, so its pixels are not to be had from `file`
        std::shared_ptr<std::vector<uint8_t> const> alpha; // in Auto, of a photo with transparency: the file's, which goes over white
    };
    // `o` and `measures`: what `input` was made with.
    PhotoSource SourceOf(EngineApi const& api, EngineImage file, EngineImage input, UpscaleOptions const& o, PictureMeasures const& measures,
                         std::shared_ptr<std::vector<uint8_t> const> alpha);
    // The photo at the size of the engine's input, 0..1 and a little past it beside sharp edges where it was resized. The one place that
    // knows how deep the file's pixels are: of a file with 16 bits it takes these, which are read from it again the first time. Throws
    // std::bad_alloc.
    FloatImage ReadPhoto(EngineApi const& api, PhotoSource const& from);
    // Where the engine's input lies on the original photo.
    TouchPlace PlaceOf(EngineApi const& api, PhotoSource const& from);
    // The engine's input with the edits. A photo drawn anew has the tones and the colors already: they went into the drawing. Where only strokes
    // and fills change it, the rest keeps its bytes. `touched`, when given: what the touch-up made of it. Told to stop: nullptr and SRUP_CANCELLED.
    EngineImage EditedInput(EngineApi const& api, PhotoSource const& from, InputEdits const& edits, EngineError& error, TouchedPicture* touched = nullptr,
                            StopAsked const& stop = {});
    // The same before it is rounded to the engine's 8 bits.
    FloatImage EditedPhoto(EngineApi const& api, PhotoSource const& from, InputEdits const& edits, EngineError& error, TouchedPicture* touched = nullptr,
                           StopAsked const& stop = {});

    // ResampleBox8 in float, given the picture row by row, in any order and from several threads.
    class BoxResampler
    {
    public:
        BoxResampler(int32_t width, int32_t height, CropBox box, int32_t outWidth, int32_t outHeight);
        void Row(int32_t y, float const* rgb); // of the whole picture, width * 3
        FloatImage Take();                     // once every row has been given

    private:
        std::vector<SideTaps> m_across, m_down;
        int32_t m_first = 0, m_last = 0; // the rows that are read
        FloatImage m_middle;             // those, as wide as the outcome
    };

    // The pixels of an edited photo's file: the result brought to `size` (empty: its own), in one channel (Rec. 601 luma) or three, cut
    // to 0..1 and rounded once, as ComposeResult rounds.
    EngineError ComposeEdited(EngineJob const& job, PostOptions const& post, PixelSize size, bool grey, int32_t& width, int32_t& height,
                              std::vector<uint8_t>& pixels, srup_cancel* cancel = nullptr);
}
