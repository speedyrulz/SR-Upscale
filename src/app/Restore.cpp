#include "Restore.h"
#include "RedEyes.h"
#include "SmallFaces.h"
#include "OutputSize.h"
#include "TrueSize.h"

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

#ifdef _WIN32
#pragma comment(lib, "bcrypt.lib")
#endif

namespace srup_app
{
    namespace
    {
        // Each value takes about a hundred bytes: a file that is nothing but short values must not take gigabytes.
        constexpr size_t kMostValues = 1000000;

        struct Parser
        {
            std::string_view s;
            size_t i = 0, values = 0;
            int depth = 0;

            void Space()
            {
                while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
            }

            bool Literal(std::string_view word)
            {
                if (s.substr(i, word.size()) != word) return false;
                i += word.size();
                return true;
            }

            static void PutUtf8(std::string& out, uint32_t c)
            {
                if (c < 0x80) out += char(c);
                else if (c < 0x800)
                {
                    out += char(0xC0 | (c >> 6));
                    out += char(0x80 | (c & 0x3F));
                }
                else if (c < 0x10000)
                {
                    out += char(0xE0 | (c >> 12));
                    out += char(0x80 | ((c >> 6) & 0x3F));
                    out += char(0x80 | (c & 0x3F));
                }
                else
                {
                    out += char(0xF0 | (c >> 18));
                    out += char(0x80 | ((c >> 12) & 0x3F));
                    out += char(0x80 | ((c >> 6) & 0x3F));
                    out += char(0x80 | (c & 0x3F));
                }
            }

            bool Hex4(uint32_t& v)
            {
                if (i + 4 > s.size()) return false;
                v = 0;
                for (int k = 0; k < 4; ++k)
                {
                    char const c = s[i++];
                    v <<= 4;
                    if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
                    else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
                    else return false;
                }
                return true;
            }

            bool String(std::string& out)
            {
                if (i >= s.size() || s[i] != '"') return false;
                ++i;
                while (i < s.size())
                {
                    char const c = s[i++];
                    if (c == '"') return true;
                    if (c != '\\')
                    {
                        out += c;
                        continue;
                    }
                    if (i >= s.size()) return false;
                    char const e = s[i++];
                    switch (e)
                    {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u':
                    {
                        uint32_t c1;
                        if (!Hex4(c1)) return false;
                        if (c1 >= 0xD800 && c1 < 0xDC00 && s.substr(i, 2) == "\\u")
                        {
                            i += 2;
                            uint32_t c2;
                            if (!Hex4(c2)) return false;
                            c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        }
                        PutUtf8(out, c1);
                        break;
                    }
                    default: return false;
                    }
                }
                return false;
            }

            bool Value(JsonValue& v)
            {
                if (++depth > 64 || ++values > kMostValues) return false;
                Space();
                if (i >= s.size()) return false;
                char const c = s[i];
                bool ok = false;
                if (c == '{')
                {
                    v.type = JsonValue::Type::Object;
                    ++i;
                    Space();
                    if (i < s.size() && s[i] == '}')
                    {
                        ++i;
                        ok = true;
                    }
                    else
                        for (;;)
                        {
                            Space();
                            std::string key;
                            if (!String(key)) break;
                            Space();
                            if (i >= s.size() || s[i] != ':') break;
                            ++i;
                            JsonValue member;
                            if (!Value(member)) break;
                            v.members.emplace_back(std::move(key), std::move(member));
                            Space();
                            if (i < s.size() && s[i] == ',')
                            {
                                ++i;
                                continue;
                            }
                            if (i < s.size() && s[i] == '}')
                            {
                                ++i;
                                ok = true;
                            }
                            break;
                        }
                }
                else if (c == '[')
                {
                    v.type = JsonValue::Type::Array;
                    ++i;
                    Space();
                    if (i < s.size() && s[i] == ']')
                    {
                        ++i;
                        ok = true;
                    }
                    else
                        for (;;)
                        {
                            JsonValue item;
                            if (!Value(item)) break;
                            v.items.push_back(std::move(item));
                            Space();
                            if (i < s.size() && s[i] == ',')
                            {
                                ++i;
                                continue;
                            }
                            if (i < s.size() && s[i] == ']')
                            {
                                ++i;
                                ok = true;
                            }
                            break;
                        }
                }
                else if (c == '"')
                {
                    v.type = JsonValue::Type::String;
                    ok = String(v.string);
                }
                else if (Literal("true"))
                {
                    v.type = JsonValue::Type::Bool;
                    v.boolean = ok = true;
                }
                else if (Literal("false"))
                {
                    v.type = JsonValue::Type::Bool;
                    ok = true;
                }
                else if (Literal("null"))
                {
                    ok = true;
                }
                else
                {
                    size_t const start = i;
                    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E'))
                        ++i;
                    std::string const text(s.substr(start, i - start));
                    char* end = nullptr;
                    v.type = JsonValue::Type::Number;
                    v.number = std::strtod(text.c_str(), &end);
                    ok = !text.empty() && end == text.c_str() + text.size() && std::isfinite(v.number);
                }
                --depth;
                return ok;
            }
        };

        double NumberOr(JsonValue const* v, double fallback) { return v && v->type == JsonValue::Type::Number ? v->number : fallback; }
        std::string StringOr(JsonValue const* v, std::string fallback = {}) { return v && v->type == JsonValue::Type::String ? v->string : fallback; }

        // A number of the record as an integer inside lo..hi: a value outside the range is brought to the nearest end,
        // because converting it as it is would be undefined.
        int64_t IntIn(double v, int64_t lo, int64_t hi)
        {
            if (std::isnan(v) || v <= double(lo)) return lo;
            if (v >= double(hi)) return hi;
            return std::clamp(int64_t(v), lo, hi);
        }
    }

    JsonValue const* JsonValue::Find(std::string_view key) const
    {
        if (type != Type::Object) return nullptr;
        for (auto const& [k, v] : members)
            if (k == key) return &v;
        return nullptr;
    }

    JsonValue const* JsonValue::Path(std::initializer_list<std::string_view> keys) const
    {
        JsonValue const* v = this;
        for (auto k : keys)
            if (!v || !(v = v->Find(k))) return nullptr;
        return v;
    }

    bool ParseJson(std::string_view text, JsonValue& out)
    {
        Parser p{text};
        out = {};
        if (!p.Value(out)) return false;
        p.Space();
        return p.i == text.size();
    }

    bool ReadRecordSettings(std::string_view json, RecordSettings& r)
    {
        JsonValue root;
        if (!ParseJson(json, root) || root.type != JsonValue::Type::Object) return false;
        JsonValue const* scale = root.Path({"upscale", "scale"});
        if (!scale || scale->type != JsonValue::Type::Number) return false;
        r = {};
        auto& o = r.options;
        o.scale = int32_t(IntIn(scale->number, INT32_MIN, INT32_MAX));
        o.creativity = int32_t(IntIn(NumberOr(root.Path({"upscale", "creativity"}), o.creativity), INT32_MIN, INT32_MAX));
        // 16x: "upscale" tells of the second pass, whose settings are fixed; Creativity is the first one's (TwoPasses.h).
        if (JsonValue const* first = root.Path({"options", "first_pass"}); first && first->type == JsonValue::Type::Object)
        {
            o.twice = true;
            JsonValue const* const follows = first->Find("blur_follows_photo");
            o.evenBlur = !(follows && follows->type == JsonValue::Type::Bool && follows->boolean);
            o.creativity = int32_t(IntIn(NumberOr(first->Find("creativity"), o.creativity), INT32_MIN, INT32_MAX));
        }
        // Several passes: "upscale" tells of the last one, and all have its settings.
        if (JsonValue const* passes = root.Path({"options", "passes"}); passes && passes->type == JsonValue::Type::Object)
        {
            o.passes = int32_t(IntIn(NumberOr(passes->Find("count"), o.passes), INT32_MIN, INT32_MAX));
            JsonValue const* const between = passes->Find("resize_between");
            o.passesResize = between && between->type == JsonValue::Type::Bool && between->boolean;
        }
        o.seed = IntIn(NumberOr(root.Path({"upscale", "seed"}), double(o.seed)), -1, INT64_MAX);
        if (JsonValue const* ov = root.Path({"upscale", "overlap"}); ov && ov->type == JsonValue::Type::Number)
        {
            r.hasOverlap = true;
            r.overlap = ov->number;
        }
        r.tilingName = StringOr(root.Path({"upscale", "tiling"}));
        r.evenTones = root.Path({"upscale", "even_tones"}) != nullptr;
        if (JsonValue const* first = root.Path({"options", "first_pass", "tiling"}); first && first->type == JsonValue::Type::String)
            r.tilingName = StringOr(first);
        // True size: the same, and the scale is the one that was asked for. (What was measured is measured again, and comes out the same.)
        if (JsonValue const* sized = root.Path({"options", "true_size"}); sized && sized->type == JsonValue::Type::Object && sized->Find("scale"))
        {
            o.scale = int32_t(IntIn(NumberOr(sized->Find("scale"), o.scale), INT32_MIN, INT32_MAX));
            o.creativity = int32_t(IntIn(NumberOr(sized->Path({"first", "creativity"}), UpscaleOptions{}.creativity), INT32_MIN, INT32_MAX));
            if (std::string const tiling = StringOr(sized->Path({"first", "tiling"})); !tiling.empty()) r.tilingName = tiling;
            o.resize.mode = ResizeMode::TrueSize;
            if (JsonValue const* by = sized->Find("by_hand"); by && by->type == JsonValue::Type::Bool && by->boolean) o.resize.keep = NumberOr(sized->Find(sized->Find("asked") ? "asked" : "keep"), 0) * 100;
            r.trueSecond = int32_t(IntIn(NumberOr(sized->Path({"second", "scale"}), 0), 0, 4));
            r.trueShare = NumberOr(sized->Find("keep"), 0);
            r.trueFirstTimestep = NumberOr(sized->Path({"first", "t"}), 0);
            r.trueBlur = NumberOr(sized->Path({"second", "blur"}), 0);
            r.trueTimestep = NumberOr(sized->Path({"second", "t"}), 0);
            auto const pair = [&](char const* name) {
                JsonValue const* const in = sized->Find(name);
                if (!in || in->type != JsonValue::Type::Array || in->items.size() != 2) return PixelSize{};
                return PixelSize{uint32_t(IntIn(NumberOr(&in->items[0], 0), 0, 1 << 20)), uint32_t(IntIn(NumberOr(&in->items[1], 0), 0, 1 << 20))};
            };
            r.trueInput = pair("input");
            r.truePhoto = pair("photo"), r.trueAim = pair("aim");
        }
        // Ultra upscale: "upscale" tells of its last pass. With True size the entry above has the first one's settings.
        if (JsonValue const* ultra = root.Path({"options", "ultra"}); ultra && ultra->type == JsonValue::Type::Object)
        {
            r.ultra = true;
            r.ultraRecipe = int32_t(IntIn(NumberOr(ultra->Find("recipe"), 1), 1, 99));
            o.scale = int32_t(IntIn(NumberOr(ultra->Find("scale"), 4), INT32_MIN, INT32_MAX));
            if (JsonValue const* first = ultra->Find("first"); first && first->type == JsonValue::Type::Object)
            {
                o.creativity = int32_t(IntIn(NumberOr(first->Find("creativity"), UpscaleOptions{}.creativity), INT32_MIN, INT32_MAX));
                if (std::string const tiling = StringOr(first->Find("tiling")); !tiling.empty()) r.tilingName = tiling;
            }
        }
        // options.denoise (development builds only) is ignored: Denoise was dropped on 2026-12-17.
        r.touch = ReadTouchRecord(root.Find("options"));
        if (auto faces = ReadSmallFaces(root.Find("options"))) r.smallFaces = std::make_shared<SmallFaces const>(std::move(*faces));
        o.smallFaces = SmallFacesOn(root.Find("options"));
        o.redEye = RedEyeOn(root.Find("options")); // off in a record made before it
        r.redEyesFixed = NumberOr(root.Path({"options", "red_eye", "fixed"}), 0) > 0;
        o.fidelity = NumberOr(root.Path({"options", "fidelity"}), o.fidelity);
        o.sharpen = NumberOr(root.Path({"options", "sharpen", "amount"}), o.sharpen);
        std::string const method = StringOr(root.Path({"options", "sharpen", "method"}), "bilateral");
        o.sharpenMethod = method == "unsharp_mask" ? SharpenMethod::Unsharp
                          : method == "deconvolution" ? SharpenMethod::Deconvolution
                          : method == "high_pass"     ? SharpenMethod::HighPass
                          : method == "wavelet"       ? SharpenMethod::Wavelet
                                                      : SharpenMethod::Bilateral;
        std::string const fix = StringOr(root.Path({"options", "color_fix"}), "none");
        o.colorFix = fix == "wavelet" ? ColorFix::Wavelet : fix == "adain" ? ColorFix::AdaIN : ColorFix::None;
        // Restore colors (ColorRestore.h). A record made before it, or with it off, restores Never.
        if (JsonValue const* cr = root.Path({"options", "color_restore"}); cr && cr->type == JsonValue::Type::Object)
        {
            std::string const mode = StringOr(cr->Find("mode"), "never");
            o.colorRestore = mode == "auto" ? ColorRestoreMode::Auto : mode == "always" ? ColorRestoreMode::Always : ColorRestoreMode::Never;
            if (o.colorRestore != ColorRestoreMode::Never)
            {
                o.colorModel = StringOr(cr->Find("model"));
                o.keepTint = NumberOr(cr->Find("keep_tint"), 0.0);
                if (JsonValue const* w = cr->Find("weight"); w && w->type == JsonValue::Type::Number && std::isfinite(w->number))
                    r.colorWeight = std::clamp(w->number, 0.0, 1.0);
            }
        }
        r.colorSha256 = StringOr(root.Path({"options", "colorize", "sha256"}));
        if (JsonValue const* cz = root.Path({"options", "colorize"}))
            r.paintedFromGrey = o.colorRestore != ColorRestoreMode::Never && cz->Find("before_upscale") && !cz->Find("contrast") && !cz->Find("redrawn");
        // Of a guided colorizer's result: with the colours it made.
        o.contrast = std::clamp(NumberOr(root.Path({"options", "colorize", "contrast"}), UpscaleOptions{}.contrast), 0.0, 1.0);
        o.filmGrain = std::clamp(NumberOr(root.Path({"options", "colorize", "film_grain"}), 0.0), 0.0, 1.0);
        o.colorInput = ColorInputFromKey(StringOr(root.Path({"options", "colorize", "colors"})), ColorInput::Auto);
        // Recolor strength: of a photo painted from its own colours or drawn anew. The application writes a contrast for these alone; the
        // command line writes 0 for a black-and-white photo, with the strength it always has.
        if (JsonValue const* cz = root.Path({"options", "colorize"}); cz && cz->Find("before_upscale") && cz->Find("contrast"))
        {
            double const strength = NumberOr(cz->Find("strength"), 1.0);
            if (o.colorRestore != ColorRestoreMode::Never || NumberOr(cz->Find("contrast"), 0.0) > 0 || strength != 1)
                r.recolorStrength = int32_t(std::lround(std::clamp(strength, 0.0, 1.0) * 100));
        }
        if (r.recolorStrength >= 0) o.recolorStrength = r.recolorStrength;
        // Recover tones (Adapters.h). A record made before it, or with it off, has none.
        if (JsonValue const* t = root.Path({"options", "tone"}); t && t->type == JsonValue::Type::Object)
        {
            o.tone = true;
            o.toneModel = StringOr(t->Find("model"));
            o.toneHighlights = std::clamp(NumberOr(t->Find("highlights"), 1.0), 0.0, 1.5);
            o.toneShadows = std::clamp(NumberOr(t->Find("shadows"), 1.0), 0.0, 1.5);
        }
        // Skin tones (SkinTones.h). A record made before it, or with it off, has none.
        o.skinTones = SkinTonesFromKey(StringOr(root.Path({"options", "skin_tones", "mode"})), SkinTones::Off);
        r.skinCorrected = StringOr(root.Path({"options", "skin_tones", "state"})) == "corrected";
        // Colorize as the command line records it, with no Restore colors of its own: the colorizer, always applied.
        if (JsonValue const* cz = root.Path({"options", "colorize"}); cz && cz->type == JsonValue::Type::Object && o.colorRestore == ColorRestoreMode::Never)
        {
            if (std::string const model = StringOr(cz->Find("model")); !model.empty())
            {
                o.colorRestore = ColorRestoreMode::Always;
                o.colorModel = model;
                o.keepTint = 0.0;
            }
        }
        if (JsonValue const* rs = root.Path({"options", "resize"}); rs && StringOr(rs->Find("mode")) == "true_size")
        {
            o.resize.mode = ResizeMode::TrueSize;
            if (o.resize.keep <= 0) o.resize.keep = NumberOr(rs->Find("keep"), 0); // only when set by hand
        }
        else if (rs)
        {
            std::string const mode = StringOr(rs->Find("mode"), "none");
            o.resize.mode = mode == "width"              ? ResizeMode::Width
                            : mode == "height"           ? ResizeMode::Height
                            : mode == "width_and_height" ? ResizeMode::WidthAndHeight
                            : mode == "longest_side"     ? ResizeMode::LongestSide
                            : mode == "shortest_side"    ? ResizeMode::ShortestSide
                            : mode == "auto"             ? ResizeMode::Auto
                                                         : ResizeMode::None;
            o.resize.width = int32_t(IntIn(NumberOr(rs->Find("width"), o.resize.width), INT32_MIN, INT32_MAX));
            o.resize.height = int32_t(IntIn(NumberOr(rs->Find("height"), o.resize.height), INT32_MIN, INT32_MAX));
            std::string const fit = StringOr(rs->Find("fit"), "proportional");
            o.resize.fit = fit == "stretch" ? FitMode::Stretch : fit == "crop" ? FitMode::Crop : FitMode::Proportional;
            std::string const cond = StringOr(rs->Find("condition"), "only_if_larger");
            o.resize.condition = cond == "always" ? ResizeCondition::Always : cond == "only_if_smaller" ? ResizeCondition::OnlyIfSmaller : ResizeCondition::OnlyIfLarger;
            if (o.resize.mode == ResizeMode::Auto)
            {
                // Auto (training buckets): the mode's settings; the picture's own placement is information only.
                auto& b = o.buckets;
                b.trainer = StringOr(rs->Find("trainer"), "ai_toolkit") == "musubi_tuner" ? Trainer::Musubi : Trainer::AiToolkit;
                b.resolution = int32_t(IntIn(NumberOr(rs->Find("resolution"), b.resolution), INT32_MIN, INT32_MAX));
                b.tooSmall = StringOr(rs->Find("too_small"), "lower_tier") == "x4_then_lower_tier" ? TooSmall::X4ThenLowerTier : TooSmall::LowerTier;
                b.minimumTier = int32_t(IntIn(NumberOr(rs->Find("minimum_tier"), b.minimumTier), INT32_MIN, INT32_MAX));
                b.faithful = StringOr(rs->Find("faithful"), "reduced") == "full" ? FaithfulSize::Full : FaithfulSize::Reduced;
                b.slider = int32_t(IntIn(NumberOr(rs->Find("slider"), b.slider), INT32_MIN, INT32_MAX));
                b.creativity = int32_t(IntIn(NumberOr(rs->Find("creativity"), double(o.creativity)), INT32_MIN, INT32_MAX));
                r.automatic = true;
            }
        }
        // Output size: Same as original has the entry it had as "Resize back to original size".
        if (JsonValue const* const back = root.Path({"options", "resize_back"}); back && back->type == JsonValue::Type::Object) o.output.mode = OutputMode::Original;
        if (JsonValue const* const size = root.Path({"options", "output_size"}); size && size->type == JsonValue::Type::Object && ParseOutputMode(StringOr(size->Find("mode")), o.output.mode))
            (o.output.mode == OutputMode::Area ? o.output.area : o.output.pixels) = int32_t(IntIn(NumberOr(size->Find("pixels"), 0), INT32_MIN, INT32_MAX));
        r.sourceName = StringOr(root.Path({"source", "name"}));
        r.sourceSha256 = StringOr(root.Path({"source", "sha256"}));
        r.modelName = StringOr(root.Path({"model", "name"}));
        r.modelFingerprint = StringOr(root.Path({"model", "fingerprint"}));
        r.modelPrecision = StringOr(root.Path({"model", "precision"}));
        r.modelGeneration = StringOr(root.Path({"model", "generation"}));
        r.modelVariant = StringOr(root.Path({"model", "variant"}));
        r.engineAttention = StringOr(root.Path({"engine", "attention"}));
        r.engineInt8 = StringOr(root.Path({"engine", "int8_path"}));
        r.vaePrecision = StringOr(root.Path({"vae", "precision"}), "bf16") == "fp16" ? "fp16" : "bf16";
        r.outputWidth = int32_t(IntIn(NumberOr(root.Path({"output", "width"}), 0), 0, INT32_MAX));
        r.outputHeight = int32_t(IntIn(NumberOr(root.Path({"output", "height"}), 0), 0, INT32_MAX));
        // The same limits as the settings file: whatever a damaged or hand-made record says, the options are valid.
        Settings limits;
        limits.options = o;
        limits.overlap = r.overlap;
        limits.tiling = Tiling::Grid1024; // of the plans' ranges the widest: which plan it is, TilingOf says later
        limits.showFidelity = true; // as recorded; whether it is shown is the window's affair (ApplyDroppedSettings)
        limits.Normalize();
        o = limits.options;
        if (r.hasOverlap) r.overlap = limits.overlap;
        return true;
    }

    Tiling TilingOf(RecordSettings const& r, Tiling now, bool oneTile)
    {
        auto begins = [&](char const* name) { return r.tilingName.rfind(name, 0) == 0; };
        if (begins("whole")) return Tiling::Fitted;
        if (begins("fitted-area")) return (r.modelVariant == "Flash" && !oneTile) || now == Tiling::FittedTiles ? Tiling::FittedTiles : Tiling::Fitted;
        return begins("fitted") ? Tiling::Fitted896 : Tiling::Grid1024;
    }

    bool UnevenTiles(RecordSettings const& r, bool oneTile)
    {
        // (Of 16x the second pass has many, whatever the first one had. True size is younger than the photo's brightness: without the entry there was one tile.)
        return !r.evenTones && !r.ultra && r.trueInput.w == 0 && r.modelVariant != "Flash" && r.tilingName.rfind("fitted-area", 0) == 0 && (r.options.twice || !oneTile);
    }

    bool OtherTrueSize(RecordSettings const& r)
    {
        if (r.trueInput.w == 0 || !(r.trueShare > 0)) return false;
        // The chain goes by the share and the scale alone. One that was measured must also be one that is reduced at all.
        bool const ultra = r.ultra && r.ultraRecipe > 1; // its passes are those of 4x
        bool const aimed = !ultra && r.truePhoto.w && r.truePhoto.h && r.trueAim.w && r.trueAim.h;
        TrueSizePlan const now = PlanTrueSize(aimed ? r.truePhoto : PixelSize{1000, 1000}, ultra ? 4 : r.options.scale, {}, r.trueShare, {}, aimed ? r.trueAim : PixelSize{});
        bool const kept = r.options.resize.keep <= 0 && r.trueShare >= TrueSizeTuning{}.limit;
        return kept || r.trueFirstTimestep > 0 || now.second != r.trueSecond || std::abs(now.blur - r.trueBlur) > 1e-3 || std::abs(now.timestep - r.trueTimestep) > 1e-3 || std::abs(now.share - r.trueShare) > 1e-4;
    }

    bool NeedsAdvanced(RecordSettings const& r)
    {
        UpscaleOptions const& o = r.options;
        bool const sharpened = o.sharpen > 0 && std::abs(o.sharpen - UpscaleOptions{}.sharpen) > 1e-6;
        return r.automatic || o.resize.mode != ResizeMode::None || o.resize.keep > 0 || o.fidelity > 0 || sharpened || o.colorFix != ColorFix::None ||
               EarlierPasses(o) > 0 || r.redEyesFixed || (o.skinTones != SkinTones::Off && (o.skinTones != SkinTones::Auto || r.skinCorrected)) ||
               (o.colorRestore != ColorRestoreMode::Never && r.colorWeight != 0) || (o.tone && (o.toneHighlights > 0 || o.toneShadows > 0)) ||
               r.touch.unread || !r.touch.touch.Empty() || (r.smallFaces && (!r.smallFaces->heads.empty() || !r.smallFaces->soft.heads.empty()));
    }

#ifdef _WIN32 // for the application, which looks for the photo beside its result
    std::string Sha256OfFile(std::wstring const& path)
    {
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE) return {};
        BCRYPT_HASH_HANDLE hash = nullptr;
        std::string hex;
        if (BCRYPT_SUCCESS(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr, 0, nullptr, 0, 0)))
        {
            std::vector<uint8_t> buffer(1 << 20);
            bool ok = true;
            for (;;)
            {
                DWORD read = 0;
                if (!ReadFile(file, buffer.data(), DWORD(buffer.size()), &read, nullptr))
                {
                    ok = false;
                    break;
                }
                if (read == 0) break;
                if (!BCRYPT_SUCCESS(BCryptHashData(hash, buffer.data(), read, 0)))
                {
                    ok = false;
                    break;
                }
            }
            uint8_t digest[32];
            if (ok && BCRYPT_SUCCESS(BCryptFinishHash(hash, digest, sizeof(digest), 0)))
            {
                static char const digits[] = "0123456789abcdef";
                for (uint8_t b : digest)
                {
                    hex += digits[b >> 4];
                    hex += digits[b & 15];
                }
            }
            BCryptDestroyHash(hash);
        }
        CloseHandle(file);
        return hex;
    }

    std::wstring FindOriginal(std::wstring const& resultPath, std::string const& name, std::string const& sha256)
    {
        // The name comes from the file's record, which anyone can write: a plain file name in the result's folder only
        // (no folder, no parent, no drive or alternate data stream, no control characters).
        if (name.empty() || name == "." || name == ".." || name.find_first_of("\\/:") != std::string::npos ||
            std::any_of(name.begin(), name.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20; }))
            return {};
        size_t const slash = resultPath.find_last_of(L"\\/");
        std::wstring const folder = slash == std::wstring::npos ? std::wstring() : resultPath.substr(0, slash + 1);
        std::wstring const candidate = folder + FromUtf8(name);
        DWORD const attributes = GetFileAttributesW(candidate.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY)) return {};
        if (!sha256.empty() && _stricmp(Sha256OfFile(candidate).c_str(), sha256.c_str()) != 0) return {};
        return candidate;
    }
#endif
}
