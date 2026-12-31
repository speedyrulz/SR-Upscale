// Dropping an upscaled PNG, JPEG or WebP (UI design 6.2): the parameter record read back into settings, and the original looked
// for beside the result by its recorded name and confirmed by its recorded hash. Plain C++, testable on its own.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "Settings.h"
#include "TouchRecord.h"

namespace srup_app
{
    // A JSON value: enough of JSON for the record (no surrogate pairs beyond the basic plane needed, but decoded).
    struct JsonValue
    {
        enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
        bool boolean = false;
        double number = 0;
        std::string string; // UTF-8
        std::vector<JsonValue> items;
        std::vector<std::pair<std::string, JsonValue>> members;

        JsonValue const* Find(std::string_view key) const; // object member, or nullptr
        JsonValue const* Path(std::initializer_list<std::string_view> keys) const;
    };
    bool ParseJson(std::string_view text, JsonValue& out);

    // What a record says about the picture, in the application's terms.
    struct SmallFaces;
    struct RecordSettings
    {
        UpscaleOptions options;                  // every field the record holds; the rest keep their defaults
        bool hasOverlap = false;
        double overlap = 0.25;
        // The tile plan as recorded, "upscale.tiling" or that of 16x's first pass, "" when absent (TilingOf).
        std::string tilingName;
        bool evenTones = false;                  // "upscale.even_tones" (record 1.4): the tiles got the photo's broad brightness (UnevenTiles)
        std::string sourceName, sourceSha256;    // the original
        std::string modelName, modelFingerprint; // the checkpoint that made it
        std::string modelPrecision;              // "bf16", "int8-convrot"
        std::string modelGeneration;             // "A", "B"
        std::string modelVariant;                // "4B", "Flash"
        std::string engineAttention, engineInt8; // shown, not applied (they are about the machine)
        // The VAE's arithmetic, "fp16" or "bf16" ("vae.precision", record 1.2): it changes the pixels, so it is
        // restored like the tile plan. A record without it was made with the BF16 VAE, the only one before.
        std::string vaePrecision = "bf16";
        int32_t outputWidth = 0, outputHeight = 0;
        // Made in Auto (training buckets): options.buckets holds the mode's settings; options.scale and
        // options.creativity are the picture's (the scale its placement gave, the mode's Creativity), not the ordinary
        // ones, and are not restored as such.
        bool automatic = false;
        bool skinCorrected = false; // options.skin_tones: its step has changed the picture
        // Restore colors: options.colorRestore, colorModel and keepTint hold the record's; the weight it applied to the
        // picture (information only, -1 when the record has none: off, or made before colour restoration).
        double colorWeight = -1;
        bool paintedFromGrey = false; // by a signal or style that saw the photo in black and white, and did not draw it anew
        std::string colorSha256; // of the signal's or style's file that painted it: one with the same id can be another file since
        // Recolor strength, 0..100; -1 when the record says nothing of it: not painted, or painted from a black-and-white copy, which
        // is always at full strength. Of a result made black-and-white it is 0, which is not the setting (MainWindow.Restore.cpp).
        int32_t recolorStrength = -1;
        TouchRecord touch; // options.touch_up
        // options.small_faces: the faces that were drawn again, with those left as they were (out of focus), for the scale of `options`; nullptr with options.smallFaces on: no model looked for them.
        // Without the entry the switch is off: a picture made before there was such a thing comes out as it was.
        std::shared_ptr<SmallFaces const> smallFaces;
        int32_t passes = 1; // options.passes, of the fork's 0.6.1: upscaled so many times in a row, which there is no setting for any more
        bool redEyesFixed = false; // options.red_eye: there were some
        // options.true_size: the size the photo was reduced to, and the scale of the second pass, 0 for none. Without it (0): not reduced.
        PixelSize trueInput;
        int32_t trueSecond = 0;
        double trueShare = 0, trueBlur = 0, trueTimestep = 0; // of the reduction, and of the second pass
        PixelSize truePhoto, trueAim;                         // the photo's size and the one asked for, where one was
        double trueFirstTimestep = 0;                         // of the first one, where it was no Creativity (the command line's --t)
        bool ultra = false;                      // made with Ultra upscale: the options are those of the upscale without it
        int32_t ultraRecipe = 0;                 // ... and by which of its recipes (Ultra.h)
        int32_t FirstScale() const { return options.twice || ultra || trueInput.w > 0 ? 4 : options.scale; } // of the pass the photo itself went through
    };
    // False when a required field is missing (the engine's reader has checked the rest).
    bool ReadRecordSettings(std::string_view json, RecordSettings& out);

    // The setting that makes the record's tiles again, when it is `now`. A record without a plan (before record 1.1) was made
    // with the 1024 grid; "Fitted to the picture" and "Fitted tiles only" are the same but for Flash with a picture that needs
    // more than one tile (`oneTile`: it does not).
    Tiling TilingOf(RecordSettings const& r, Tiling now, bool oneTile);
    // Whether its tiles kept a brightness each of their own (4B in 0.4.1 and 0.4.2): made again, the picture has other pixels.
    bool UnevenTiles(RecordSettings const& r, bool oneTile);
    // Whether True size would go another way now than it went for the record: a second pass with other values, or none (the command line can be told so).
    bool OtherTrueSize(RecordSettings const& r);

    // Whether more than the model, the scale and Creativity has made it. What every upscale of a new installation has does not count: a little
    // sharpening, and small faces that were looked for where there are none.
    bool NeedsAdvanced(RecordSettings const& r);

    // Lower-case hex SHA-256 of a file's bytes (Windows CNG), or "" when it cannot be read.
    std::string Sha256OfFile(std::wstring const& path);

    // The original of a result: `name` in the result's folder whose SHA-256 is `sha256`. "" when not found.
    std::wstring FindOriginal(std::wstring const& resultPath, std::string const& name, std::string const& sha256);
}
