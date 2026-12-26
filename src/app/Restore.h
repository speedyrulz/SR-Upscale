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
    struct RecordSettings
    {
        UpscaleOptions options;                  // every field the record holds; the rest keep their defaults
        bool hasOverlap = false;
        double overlap = 0.25;
        // The tile plan as recorded, "upscale.tiling" or that of 16x's first pass, "" when absent (TilingOf).
        std::string tilingName;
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
        // Restore colors: options.colorRestore, colorModel and keepTint hold the record's; the weight it applied to the
        // picture (information only, -1 when the record has none: off, or made before colour restoration).
        double colorWeight = -1;
        // Recolor strength, 0..100; -1 when the record says nothing of it: not painted, or painted from a black-and-white copy, which
        // is always at full strength.
        int32_t recolorStrength = -1;
    };
    // False when a required field is missing (the engine's reader has checked the rest).
    bool ReadRecordSettings(std::string_view json, RecordSettings& out);

    // The setting that makes the record's tiles again, when it is `now`. A record without a plan (before record 1.1) was made
    // with the 1024 grid; "Fitted to the picture" and "Fitted tiles only" are the same but for Flash with a picture that needs
    // more than one tile (`oneTile`: it does not).
    Tiling TilingOf(RecordSettings const& r, Tiling now, bool oneTile);

    // Lower-case hex SHA-256 of a file's bytes (Windows CNG), or "" when it cannot be read.
    std::string Sha256OfFile(std::wstring const& path);

    // The original of a result: `name` in the result's folder whose SHA-256 is `sha256`. "" when not found.
    std::wstring FindOriginal(std::wstring const& resultPath, std::string const& name, std::string const& sha256);
}
