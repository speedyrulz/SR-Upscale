#include "TouchRecord.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "Restore.h"

namespace srup_app
{
    namespace
    {
        constexpr int kVersion = 1;
        constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

        struct Slider
        {
            char const* name;
            int32_t ToneSliders::* value;
        };
        constexpr Slider kSliders[] = {{"brightness", &ToneSliders::brightness}, {"contrast", &ToneSliders::contrast}, {"highlights", &ToneSliders::highlights},
                                       {"shadows", &ToneSliders::shadows},       {"saturation", &ToneSliders::saturation}, {"vibrance", &ToneSliders::vibrance},
                                       {"warmth", &ToneSliders::warmth},         {"tint", &ToneSliders::tint}};

        std::string Quoted(std::string const& s)
        {
            std::string out = "\"";
            for (char const c : s)
                if (c == '"' || c == '\\') (out += '\\') += c;
                else if (uint8_t(c) >= 32) out += c;
                else
                {
                    char code[8];
                    std::snprintf(code, sizeof(code), "\\u%04x", unsigned(uint8_t(c)));
                    out += code;
                }
            return out + "\"";
        }

        std::string Base64(std::vector<uint8_t> const& bytes)
        {
            std::string out;
            out.reserve((bytes.size() + 2) / 3 * 4);
            for (size_t i = 0; i < bytes.size(); i += 3)
            {
                size_t const n = std::min<size_t>(3, bytes.size() - i);
                uint32_t v = 0;
                for (size_t k = 0; k < 3; ++k) v = v << 8 | (k < n ? bytes[i + k] : 0);
                for (size_t k = 0; k < 4; ++k) out += k <= n ? kDigits[v >> (18 - 6 * k) & 63] : '=';
            }
            return out;
        }

        bool FromBase64(std::string const& text, std::vector<uint8_t>& out)
        {
            static auto const values = [] {
                std::array<int8_t, 256> v;
                v.fill(-1);
                for (int8_t i = 0; i < 64; ++i) v[uint8_t(kDigits[i])] = i;
                return v;
            }();
            if (text.size() % 4 != 0) return false;
            size_t const pad = text.ends_with("==") ? 2 : text.ends_with("=") ? 1 : 0;
            out.clear();
            out.reserve(text.size() / 4 * 3);
            for (size_t i = 0; i < text.size(); i += 4)
            {
                size_t const n = i + 4 == text.size() ? 4 - pad : 4;
                uint32_t v = 0;
                for (size_t k = 0; k < 4; ++k)
                {
                    int8_t const d = k < n ? values[uint8_t(text[i + k])] : 0;
                    if (d < 0) return false;
                    v = v << 6 | uint32_t(d);
                }
                for (size_t k = 0; k + 1 < n; ++k) out.push_back(uint8_t(v >> (16 - 8 * k)));
            }
            return true;
        }

        // Of a record: a number that is a whole one within these.
        bool Whole(JsonValue const* v, double least, double most, int32_t& out)
        {
            if (!v || v->type != JsonValue::Type::Number || v->number != std::floor(v->number) || v->number < least || v->number > most) return false;
            out = int32_t(v->number);
            return true;
        }

        bool Read(JsonValue const& v, TouchRecord& r)
        {
            int32_t version = 0, w = 0, h = 0;
            if (!Whole(v.Find("version"), 1, kVersion, version) || !Whole(v.Find("photo_width"), 1, 1 << 24, w) || !Whole(v.Find("photo_height"), 1, 1 << 24, h)) return false;
            r.photo = {uint32_t(w), uint32_t(h)};
            if (JsonValue const* a = v.Find("auto_levels"))
            {
                if (a->type != JsonValue::Type::Bool) return false;
                r.touch.tones.autoLevels = a->boolean;
            }
            for (Slider const& s : kSliders)
                if (JsonValue const* at = v.Find(s.name); at && !Whole(at, -100, 100, r.touch.tones.*s.value)) return false;
            if (JsonValue const* s = v.Find("colors_by"))
            {
                if (s->type != JsonValue::Type::String) return false;
                r.signal = s->string;
            }
            JsonValue const* const actions = v.Find("actions");
            if (!actions) return true;
            std::vector<uint8_t> bytes;
            return actions->type == JsonValue::Type::String && FromBase64(actions->string, bytes) && ReadActionBytes(bytes.data(), bytes.size(), r.touch.actions);
        }
    }

    std::string TouchRecordJson(TouchUp const& touch, PixelSize photo, std::string const& signal)
    {
        if (touch.Empty()) return {};
        std::string j = "{\"version\": " + std::to_string(kVersion) + ", \"photo_width\": " + std::to_string(photo.w) + ", \"photo_height\": " + std::to_string(photo.h);
        if (touch.tones.autoLevels) j += ", \"auto_levels\": true";
        for (Slider const& s : kSliders)
            if (int32_t const v = touch.tones.*s.value) j += std::string(", \"") + s.name + "\": " + std::to_string(v);
        if (!signal.empty()) j += ", \"colors_by\": " + Quoted(signal);
        if (!touch.actions.empty()) j += ", \"actions\": \"" + Base64(ActionBytes(touch.actions)) + "\"";
        return j + "}";
    }

    TouchRecord ReadTouchRecord(JsonValue const* options)
    {
        TouchRecord r;
        JsonValue const* const v = options ? options->Find("touch_up") : nullptr;
        if (!v || v->type == JsonValue::Type::Null) return r;
        if (v->type == JsonValue::Type::Object && Read(*v, r)) return r;
        r = {};
        r.unread = true;
        return r;
    }
}
