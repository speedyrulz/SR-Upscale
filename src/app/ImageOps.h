// The application's own image operations (UI design 3.3 and 5.3): the pre-resize before the engine, and after the
// model Color fix, Fidelity, Recover tones, Restore colors and Sharpen. Plain C++, testable on its own; each call may use several threads.
//
// Order after the model: Color fix (towards the original's colours), Fidelity (mix with the original enlarged by the
// engine's per-tile bicubic), Recover tones (a tone adapter's fields, Adapters.h), Restore colors (the colour model's
// transform, ColorRestore.h), Skin tones (SkinTones.h), Sharpen. Images are interleaved RGB float in [0, 1].
#pragma once

#include <srup.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

#include "Settings.h"
#include "Sizes.h"

namespace srup_app
{
    struct FloatImage
    {
        int32_t w = 0, h = 0;
        std::vector<float> px; // w * h * 3

        float* Row(int32_t y) { return px.data() + size_t(y) * w * 3; }
        float const* Row(int32_t y) const { return px.data() + size_t(y) * w * 3; }
    };

    // AdaIN's per-channel statistics: of the original (target) and of the model's output (source).
    struct ColorStats
    {
        bool valid = false;
        double targetMean[3]{}, targetStd[3]{};
        double sourceMean[3]{}, sourceStd[3]{};
        void Shift(float (&scale)[3], float (&shift)[3]) const; // a value of the model times scale plus shift
    };

    // Restore colors: the picture's colour transform, applied pixel by pixel by the engine (srup_color_apply); or,
    // with a colorizer chosen instead (Colorize.h), the picture's predicted chroma laid on the result's own lightness
    // (srup_colorize_apply).
    using ColorApplyFn = srup_status (*)(const srup_color_transform*, const srup_color_apply_options*, float*, size_t);
    using ColorizeApplyFn = decltype(&srup_colorize_apply);
    // The chroma a colorizer predicted for one picture (srup_colorize_predict): a* then b*, width x height each, 512 x
    // 512 or, with the hinted local pass, the picture's own size.
    struct ChromaPlanes
    {
        std::vector<float> ab;
        int32_t width = 0;
        int32_t height = 0;
        bool local = false;         // made with the local pass
        int32_t localBatch = 0;     // its tiles per network run (9, 3 or 1), as the engine chose from free GPU memory
        bool localSkipped = false;  // the local pass was due but did not fit in free GPU memory: the global pass ran
        // Made by a colour adapter (Adapters.h) instead, at the result's own size: its recipe (empty for a colorizer),
        // the tiles it took and the file's SHA-256, for the record.
        std::string recipe;
        int32_t recipeVersion = 0;
        int32_t tiles = 0;
        std::string sha256;
    };
    // What the one pass of a tone or restoration adapter (Adapters.h) changed in a picture, or the colours a guided colorizer's
    // first pass gave it: smooth fields, made once from
    // the picture the engine upscales (srup_adapter_make_fields) and laid on whatever is shown or saved of it, pixel by
    // pixel, by srup_tone_apply (on the picture, before the upscale) or srup_restore_apply (on the upscale). No GPU: a control's
    // change needs no new pass.
    struct PaintedStrokes; // StrokeWishes.h
    // Makes the things that strokes are on lighter or darker, on the photo in sRGB, before its colors are laid on it (ColorMatch.h). For any thread but the one that
    // draws. The rows have no gap; x, y, the full size: where it lies in the photo.
    class PhotoLighter
    {
    public:
        virtual ~PhotoLighter() = default;
        virtual srup_status Apply(float* rgb, int32_t w, int32_t h, int32_t x, int32_t y, int32_t fullWidth, int32_t fullHeight) const = 0;
        virtual srup_lighter const* Made() const { return nullptr; } // the engine's, for the card (PaintOnCard)
    };

    struct AdapterFields
    {
        srup_adapter_info info{};   // the adapter's: its id, its recipe and the recipe's numbers
        std::vector<float> planes;  // info's planes of width x height each
        int32_t width = 0, height = 0;
        srup_restore_curve curve{}; // a restoration adapter's, or a guided colorizer's
        bool ownTint = false;       // a tone adapter on a black-and-white or toned photo: what was healed gets `tint`
        srup_tone_tint tint{};
        std::string sha256;         // the adapter file's, for the record
        // From an adapter that draws photos anew (RedrawsPhoto): the photo so drawn, at its own size, of which the upscale is made.
        std::shared_ptr<srup_image const> drawn;
        int32_t gentle = 0; // srup_job_settings.gentle of that upscale: 1 for a blurred print
        // And the grain it had, from one that makes it black-and-white (srup_make_grain): of the photo's size in its file, if that is larger.
        std::vector<int8_t> grain;
        int32_t grainWidth = 0, grainHeight = 0;
        // From one that colors what strokes are on: the part of the photo that the planes show, in the photo's pixels. None: it is not known.
        SourceRect region;
        // Colors of a photo that was colored with strokes and fills on it (Engine::FieldsRequest::Lines): these. They are in the planes: nothing of them
        // is laid on the photo. Else nullptr. And whose pass it was; "": the adapter's own, for nothing of them can be seen.
        std::shared_ptr<PaintedStrokes const> strokes;
        std::string strokesBy;
        // Then also: the same photo without what was painted (its colors; `strokes` as here), and where it differs from this one, `around`, 0..1 at the size
        // of the planes: outside of that the upscale is to stay as it is without them, too (EngineJob::KeepOutside). `unpainted`: what `without` was
        // made of, the same object from one stroke to the next. nullptr: nothing differs.
        std::shared_ptr<AdapterFields const> without, unpainted;
        std::vector<float> around;
        std::shared_ptr<PhotoLighter const> lighter; // then too: for the photo that the planes are laid on; nullptr: it stays as light. `without` has none
        std::string matched;                    // and how far the colors were moved, for the log
        bool thingsMissed = false; // the network was to say what things they are on and could not
        // How long that took, for the log: without the strokes, with them, finding the things, the mask, drawing, laying together. Milliseconds.
        std::array<float, 6> strokesTook{};
    };
    // Recover tones: burnt-out highlights and blocked shadows, before the colours.
    struct ToneStep
    {
        decltype(&srup_tone_apply) apply = nullptr;  // the engine's; nullptr = off
        std::shared_ptr<AdapterFields const> fields;
        double highlights = 0, shadows = 0;          // 0..2, 1 as the adapter wants it
        bool Active() const { return apply && fields && (highlights > 0 || shadows > 0); }
    };
    class TouchHints; // TouchUp.h
    // Skin tones: the last of the colours, on the picture with everything before it.
    struct SkinStep
    {
        decltype(&srup_skin_apply) apply = nullptr;
        std::shared_ptr<srup_skin_map const> map; // where the skin is; none in a picture without colour
        srup_skin_correction correction{};        // what was measured there, and what is to be done
        uint64_t mapId = 0;                       // tells one map from another
        bool failed = false;                      // the skin could not be looked for: nothing is done
        bool Active() const { return apply && map && correction.state == SRUP_SKIN_CORRECTED; }
        std::wstring Key() const; // tells one correction from another
    };
    struct ColorStep
    {
        ToneStep tone; // first, and by itself; only on the source, shown where no tile is yet: the upscale is made of it healed
        std::shared_ptr<PhotoLighter const> lighter; // right after it, also only on the source
        ColorApplyFn apply = nullptr; // the engine's srup_color_apply; nullptr = off
        srup_color_transform transform{};
        ColorizeApplyFn colorize = nullptr;              // set instead of `apply` for a colorizer
        std::shared_ptr<ChromaPlanes const> chroma;      // for a colorizer
        std::shared_ptr<std::shared_mutex> guard;        // set while `chroma` is still being made: held to read it
        std::shared_ptr<AdapterFields const> curve;      // for a guided colorizer: the tones go towards its curve
        double contrast = 0;                             // how far, 0..1
        bool grey = false;                               // for a guided colorizer: the picture has its own colours still
        decltype(&srup_restore_apply) restore = nullptr; // set instead of both for a restoration adapter
        std::shared_ptr<AdapterFields const> restored;   // for a restoration adapter
        // Set instead of all of these for a photo painted before its upscale: the colours are there, and only the contrast that goes
        // with them (`curve`, `contrast`) and their strength are to come.
        decltype(&srup_contrast_apply_kept) contrasted = nullptr;
        // For a photo drawn anew before its upscale, before all other colours: its tones go the share `contrast` of the way to those the pass
        // proposed (srup_paint_tones). `drawn`: the picture is the upscale, which has a share of them; else it is the photo.
        decltype(&srup_paint_tones) toned = nullptr;
        std::shared_ptr<AdapterFields const> tones;
        bool drawn = false;
        bool Tones() const { return toned && tones && (!drawn || float(contrast) != tones->info.numbers[2]); }
        // Film grain, of a photo drawn anew: laid on the upscale last, after Sharpen (ApplyGrain).
        decltype(&srup_grain_apply) grained = nullptr;
        std::shared_ptr<AdapterFields const> grain;
        double grainAmount = 0;       // 0..1
        bool Grain() const { return grained && grain && !grain->grain.empty() && grainAmount > 0; }
        double strength = 1;          // 0..1, of the painted colours, here and laid over the source (Recolor strength)
        double weight = 0;            // 0..1, as ColorWeight or ColorizeWeight gives it for the mode
        double keepTint = 0;          // 0..1 (Keep tone)
        SkinStep skin;                // after all of these
        // Color laid on by hand before the upscale: `strength` and `skin` leave it as it is. It is no step of its own, so it says nothing to
        // Colors and Active.
        std::shared_ptr<TouchHints const> hints;
        bool Colors() const
        {
            if (contrasted) return (curve && contrast > 0) || strength != 1;
            return weight > 0 && (restore ? restored != nullptr : colorize ? chroma && chroma->width > 0 && chroma->height > 0 : apply != nullptr);
        }
        bool Active() const { return tone.Active() || Tones() || Colors() || skin.Active() || Grain(); }
    };

    // Where an image being processed lies in the whole picture (a colorizer's chroma and an adapter's fields are stretched
    // over the whole picture): its top-left corner and the picture's size; a size of 0 means the image is the whole picture.
    struct ImagePlace
    {
        int32_t x = 0, y = 0, fullWidth = 0, fullHeight = 0;
    };

    // Recover tones alone, on interleaved float RGB (0..1) in place.
    void ApplyToneStep(ToneStep const& tone, float* rgb, int32_t width, int32_t height, ImagePlace const& place);
    // Recover tones, Restore colors and Skin tones, the same way.
    void ApplyColorStep(ColorStep const& color, float* rgb, int32_t width, int32_t height, ImagePlace const& place);
    // Film grain, the same way.
    void ApplyGrain(ColorStep const& color, float* rgb, int32_t width, int32_t height, ImagePlace const& place);

    class RedrawLayer;
    struct PostOptions
    {
        double fidelity = 0;   // 0..1: 0 the upscaled image only, 1 the original enlarged
        double sharpen = 0;    // 0..2
        SharpenMethod sharpenMethod = SharpenMethod::Bilateral;
        ColorFix colorFix = ColorFix::None;
        int waveletLevels = 5; // Wavelet: 5 as in StableSR, made for 4x; the split between detail and colour is 2^levels pixels wide
        // Wavelet acts on the lightness only: for a painted photo, whose painted colours run over the borders of things (the upscale
        // has put that right, and the job holds the broad colours itself).
        bool waveletLightness = false;
        ColorStats stats;      // for AdaIN
        ColorStep color;       // Recover tones and Restore colors; per picture, so PostOptionsFrom leaves it off
        // What has been redrawn of the upscale (RedrawLayer.h), which lies on it before all these: Compose.h's, not one of these operations.
        std::shared_ptr<RedrawLayer const> redrawn;

        bool IsIdentity() const { return fidelity <= 0 && sharpen <= 0 && colorFix == ColorFix::None && !color.Active(); }
        bool NeedsBicubic() const { return fidelity > 0 || colorFix == ColorFix::Wavelet; }
    };

    PostOptions PostOptionsFrom(UpscaleOptions const& o);

    // Splits [0, n) into bands, one per hardware thread, and runs them in parallel.
    // An exception of a band goes to the caller, once all of them have ended.
    void ParallelFor(int32_t n, std::function<void(int32_t, int32_t)> const& fn);

    // How far (in pixels) the operations reach: a change of one pixel alters the result this far around it.
    int32_t OperationsMargin(PostOptions const& post);

    // Applies the operations to `image` in place. `bicubic` is the original enlarged, same size (needed when
    // NeedsBicubic(); otherwise ignored). Pixels beyond the image edge repeat the edge. `beforeColor`, when given,
    // receives the image as it is before Recover tones, Restore colors and Sharpen (the viewer recolours it at once on a change).
    // `place`: where the image lies in the whole picture.
    void ApplyOperations(PostOptions const& post, FloatImage& image, FloatImage const& bicubic, FloatImage* beforeColor = nullptr,
                         ImagePlace const& place = {});

    // The operations by something faster (TileJoin.cpp: the graphics card): Color fix, Fidelity and Sharpen with the same bits, the colors and the grain to within
    // rounding. `parts`: which of them; kFinishColors only where ColorsOnCard says so. False: nothing was done, and the processor does it. `before`, when given,
    // gets the image before the colors.
    enum FinishParts { kFinishBefore = 1, kFinishColors = 2, kFinishSharpen = 4 };
    using FinishCall = bool (*)(PostOptions const& post, int parts, FloatImage& image, FloatImage const& bicubic, FloatImage* before, ImagePlace const& place);
    FinishCall FinishNow();
    bool ColorsOnCard(ColorStep const& color); // not those of the older color models, nor what is only for the source
    void FinishWith(FinishCall call); // nullptr: nothing is faster. Any thread

    // Where `covered` is 0, takes the nearest covered pixel of the row, else of the column: keeps the filters from
    // reading undefined pixels next to tiles not computed yet. All zero leaves the image as it is.
    void FillUncovered(FloatImage& image, std::vector<uint8_t> const& covered);

    // The pre-resize (UI design 3.3): `region` of the 8-bit RGB source resampled to dw x dh with a Lanczos-3 filter,
    // widened when reducing so that it averages, as image editors do. Rounds to the nearest 8-bit value.
    std::vector<uint8_t> ResizeRgb8(uint8_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh);
    // The same, not rounded and not cut: 0..1, and a little past it beside sharp edges. Also of a source with 16 bits (65535 = white).
    FloatImage ResizeRgbF(uint8_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh);
    FloatImage ResizeRgbF(uint16_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh);

    // The engine's 8-bit conversion (truncating, as the reference does): v -> uint8(min(max(v * 255, 0), 255)).
    inline uint8_t ToByte(float v)
    {
        float const s = v * 255.0f;
        return static_cast<uint8_t>(s <= 0.0f ? 0.0f : s >= 255.0f ? 255.0f : s);
    }
}
