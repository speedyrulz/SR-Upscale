#include "TouchPanel.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>

#include "TouchView.h" // ViewTool

namespace srup_app
{
    namespace
    {
        // sRGB and CIELAB, D65, as the engine has them.
        constexpr double kWhite[3] = {0.95047, 1.0, 1.08883};

        double ToLinear(double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); }
        double ToSrgb(double v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055; }

        // The hint on a part of a photo that is as light as `l` (L*), and how far that is outside of what a screen can show.
        struct Shown
        {
            std::array<double, 3> rgb{};
            double outside = 0;
        };
        Shown ShownAt(double l, HintColor c)
        {
            auto const back = [](double f) { return f > 6.0 / 29 ? f * f * f : (f - 16.0 / 116) * 3 * (6.0 / 29) * (6.0 / 29); };
            double const y = (l + 16) / 116;
            double const X = back(y + c.a / 50000.0) * kWhite[0], Y = back(y), Z = back(y - c.b / 20000.0) * kWhite[2];
            std::array<double, 3> const light = {3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
                                                 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z};
            Shown s;
            for (size_t i = 0; i < 3; ++i)
            {
                double const in = std::clamp(light[i], 0.0, 1.0);
                s.outside = std::max(s.outside, std::fabs(light[i] - in));
                s.rgb[i] = ToSrgb(in);
            }
            return s;
        }

        HintColor HintOfRgb(double red, double green, double blue)
        {
            if (red == green && green == blue) return {}; // to the last digit: the matrix leaves a trace of color in gray
            double const r = ToLinear(red), g = ToLinear(green), b = ToLinear(blue);
            auto const f = [](double t) { return t > 216.0 / 24389 ? std::cbrt(t) : (24389.0 / 27 * t + 16) / 116; };
            double const x = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / kWhite[0]);
            double const y = f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
            double const z = f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / kWhite[2]);
            auto const hundredths = [](double v) { return int16_t(std::clamp(std::lround(100 * v), -12800L, 12800L)); };
            return {hundredths(500 * (x - y)), hundredths(200 * (y - z))};
        }

        std::string ColorText(PanelColor const& c)
        {
            std::string s = std::to_string(c.hint.a);
            for (int32_t const v : {int32_t(c.hint.b), c.hue, c.saturation, c.value}) s += "," + std::to_string(v);
            return s;
        }

        bool WholeNumber(std::string_view v, int64_t& out)
        {
            auto const r = std::from_chars(v.data(), v.data() + v.size(), out);
            return r.ec == std::errc() && r.ptr == v.data() + v.size();
        }

        // Two numbers are a hint alone, as earlier versions wrote it.
        std::optional<PanelColor> ReadColor(std::string_view v)
        {
            constexpr int64_t kLow[5] = {-12800, -12800, 0, 0, 0}, kHigh[5] = {12800, 12800, 35999, 10000, 10000};
            int64_t n[5] = {};
            size_t count = 0;
            for (bool more = true; more; ++count)
            {
                size_t const comma = v.find(',');
                if (count == 5 || !WholeNumber(v.substr(0, comma), n[count]) || n[count] < kLow[count] || n[count] > kHigh[count]) return {};
                more = comma != std::string_view::npos;
                if (more) v.remove_prefix(comma + 1);
            }
            HintColor const hint{int16_t(n[0]), int16_t(n[1])};
            if (count == 2) return PanelColorOf(hint);
            if (count != 5) return {};
            return PanelColor{hint, int32_t(n[2]), int32_t(n[3]), int32_t(n[4])};
        }

        bool LooksLike(PanelColor const& a, PanelColor const& b) { return RgbOf(a) == RgbOf(b); }

        constexpr std::string_view kTools[] = {"move", "fill", "brush", "eraser", "dodge", "burn", "restore"}; // in the order of ViewTool
        constexpr std::string_view kMethods[] = {"clear", "soft"};
    }

    // ---- colors ------------------------------------------------------------------------------------------------

    HintColor HintOf(Rgb8 c) { return HintOfRgb(c.r / 255.0, c.g / 255.0, c.b / 255.0); }

    std::array<double, 3> RgbOf(Hsv const& c)
    {
        double const sixth = c.hue / 60, part = sixth - std::floor(sixth);
        double const high = c.value, low = c.value * (1 - c.saturation);
        double const falls = c.value * (1 - c.saturation * part), rises = c.value * (1 - c.saturation * (1 - part));
        switch (int(std::floor(sixth)) % 6)
        {
        case 0: return {high, rises, low};
        case 1: return {falls, high, low};
        case 2: return {low, high, rises};
        case 3: return {low, falls, high};
        case 4: return {rises, low, high};
        default: return {high, low, falls};
        }
    }

    Hsv HsvOf(std::array<double, 3> const& c, Hsv const& keep)
    {
        auto const [r, g, b] = c;
        double const high = std::max({r, g, b}), range = high - std::min({r, g, b});
        Hsv o = keep;
        o.value = high;
        if (high > 0) o.saturation = range / high;
        if (range <= 0) return o;
        double const sixth = high == r ? (g - b) / range : high == g ? 2 + (b - r) / range : 4 + (r - g) / range;
        o.hue = 60 * (sixth < 0 ? sixth + 6 : sixth);
        return o;
    }

    PanelColor PanelColorOf(Hsv const& c)
    {
        PanelColor o;
        o.hue = int32_t(std::lround(100 * c.hue)) % 36000;
        o.saturation = int32_t(std::lround(10000 * std::clamp(c.saturation, 0.0, 1.0)));
        o.value = int32_t(std::lround(10000 * std::clamp(c.value, 0.0, 1.0)));
        auto const [r, g, b] = RgbOf(HsvOf(o)); // of the rounded one: the same color has the same hint, wherever it came from
        o.hint = HintOfRgb(r, g, b);
        return o;
    }

    PanelColor PanelColorOf(Rgb8 c) { return PanelColorOf(HsvOf(std::array{c.r / 255.0, c.g / 255.0, c.b / 255.0})); }

    // The lightness next to a middle one at which a screen can show the hint; if there is none, the one where the least is lost.
    PanelColor PanelColorOf(HintColor hint)
    {
        for (HintPreset const& p : HintPresets())
            if (p.color.hint == hint) return p.color;
        constexpr int kMiddle = 60;
        int best = kMiddle;
        double least = ShownAt(kMiddle, hint).outside;
        for (int off = 1; off <= 35 && least > 0; ++off)
            for (int const l : {kMiddle + off, kMiddle - off})
                if (double const outside = ShownAt(l, hint).outside; outside < least) least = outside, best = l;
        return PanelColorOf(hint, best);
    }

    PanelColor PanelColorOf(HintColor hint, double l)
    {
        PanelColor c = hint == HintColor{} ? PanelColorOf(Hsv{0, 0, ShownAt(l, hint).rgb[0]}) : PanelColorOf(HsvOf(ShownAt(l, hint).rgb));
        c.hint = hint; // as it was given, to the last digit
        return c;
    }

    Hsv HsvOf(PanelColor const& c) { return {c.hue / 100.0, c.saturation / 10000.0, c.value / 10000.0}; }

    int16_t PickedLight(PanelColor const& c)
    {
        if (IsGray(c)) return -1;
        std::array<double, 3> const rgb = RgbOf(HsvOf(c));
        double const y = 0.2126729 * ToLinear(rgb[0]) + 0.7151522 * ToLinear(rgb[1]) + 0.0721750 * ToLinear(rgb[2]);
        double const l = y > 216.0 / 24389 ? 116 * std::cbrt(y) - 16 : 24389.0 / 27 * y;
        return int16_t(std::clamp(std::lround(100 * l), 0L, 10000L));
    }

    Rgb8 RgbOf(PanelColor const& c)
    {
        auto const [r, g, b] = RgbOf(HsvOf(c));
        auto const byte = [](double v) { return uint8_t(std::lround(255 * std::clamp(v, 0.0, 1.0))); };
        return {byte(r), byte(g), byte(b)};
    }

    // Each at a lightness that people have in mind with its name.
    std::array<HintPreset, 12> const& HintPresets()
    {
        static std::array<HintPreset, 12> const all = {{{L"HintGray", PanelColorOf(HintColor{0, 0}, 55)},
                                                        {L"HintSkin", PanelColorOf(HintColor{1900, 1500}, 72)},
                                                        {L"HintBrown", PanelColorOf(HintColor{1500, 3000}, 38)},
                                                        {L"HintOlive", PanelColorOf(HintColor{-500, 2600}, 46)},
                                                        {L"HintGreen", PanelColorOf(HintColor{-2800, 2200}, 46)},
                                                        {L"HintNavy", PanelColorOf(HintColor{300, -1800}, 27)},
                                                        {L"HintRed", PanelColorOf(HintColor{5000, 3000}, 45)},
                                                        {L"HintPink", PanelColorOf(HintColor{3000, 400}, 74)},
                                                        {L"HintOrange", PanelColorOf(HintColor{3200, 5000}, 66)},
                                                        {L"HintYellow", PanelColorOf(HintColor{400, 5600}, 80)},
                                                        {L"HintBlue", PanelColorOf(HintColor{-300, -3600}, 52)},
                                                        {L"HintPurple", PanelColorOf(HintColor{2600, -2600}, 40)}}};
        return all;
    }

    bool IsGray(PanelColor const& c) { return c.hint == HintColor{} || TouchPanel::Percent(c.saturation) == 0; }

    bool IsGray(HintColor hint, int16_t light)
    {
        constexpr double kLittle = 500; // hundredths
        return hint == HintColor{} || (light < 0 && std::hypot(double(hint.a), double(hint.b)) < kLittle);
    }

    std::wstring HexOf(Rgb8 c)
    {
        std::wstring s = L"#";
        for (uint8_t const v : {c.r, c.g, c.b})
            for (int const digit : {v >> 4, v & 15}) s += L"0123456789ABCDEF"[digit];
        return s;
    }

    std::optional<Rgb8> ParseHex(std::wstring_view text)
    {
        auto const blank = [](wchar_t c) { return c == L' ' || c == L'\t' || c == L'\r' || c == L'\n' || c == L'\u00A0'; }; // also as it is copied from a page
        while (!text.empty() && blank(text.front())) text.remove_prefix(1);
        while (!text.empty() && blank(text.back())) text.remove_suffix(1);
        if (!text.empty() && text.front() == L'#') text.remove_prefix(1);
        if (text.size() != 6 && text.size() != 3) return {};
        int d[6];
        for (size_t i = 0; i < 6; ++i)
        {
            wchar_t const c = text[text.size() == 6 ? i : i / 2];
            if (c >= L'0' && c <= L'9') d[i] = c - L'0';
            else if (c >= L'a' && c <= L'f') d[i] = c - L'a' + 10;
            else if (c >= L'A' && c <= L'F') d[i] = c - L'A' + 10;
            else return {};
        }
        return Rgb8{uint8_t(16 * d[0] + d[1]), uint8_t(16 * d[2] + d[3]), uint8_t(16 * d[4] + d[5])};
    }

    // ---- what is remembered ------------------------------------------------------------------------------------

    void TouchPanel::Normalize()
    {
        if (!std::isfinite(paneWidth) || paneWidth < 0) paneWidth = 0;
        paneWidth = std::min(paneWidth, 4000.0);
        size = std::clamp(size, 2, 400);
        for (int32_t* v : {&feather, &strength, &toneFeather, &toneStrength, &redrawFeather}) *v = std::clamp(*v, 0, 100);
        area = std::clamp(area, 0, 2);
        method = std::clamp(method, 0, 1);
        if (own.size() > kOwnColors) own.resize(kOwnColors);
    }

    int32_t& TouchPanel::FeatherOf(ViewTool t)
    {
        return t == ViewTool::Dodge || t == ViewTool::Burn ? toneFeather : t == ViewTool::Redraw ? redrawFeather : feather;
    }

    void TouchPanel::Choose(PanelColor const& c)
    {
        color = c;
        base.reset();
        forGray = false;
    }

    bool TouchPanel::OfferGray(bool offered, PanelColor const& instead)
    {
        PanelColor const& gray = HintPresets()[0].color;
        if (offered ? !forGray : !(color == gray) || instead == gray) return false;
        Choose(offered ? gray : instead);
        forGray = !offered;
        return true;
    }

    void TouchPanel::Adjust(int32_t saturation, int32_t value)
    {
        PanelColor const from = Base();
        if (saturation == from.saturation && value == from.value) return Choose(from);
        color = PanelColorOf(Hsv{from.hue / 100.0, saturation / 10000.0, value / 10000.0});
        base = from;
        forGray = false;
    }

    bool TouchPanel::SetSaturation(int32_t percent)
    {
        if (Percent(color.saturation) == percent) return false;
        Adjust(Percent(Base().saturation) == percent ? Base().saturation : 100 * percent, color.value);
        return true;
    }

    bool TouchPanel::SetBrightness(int32_t percent)
    {
        if (Percent(color.value) == percent) return false;
        Adjust(color.saturation, Percent(Base().value) == percent ? Base().value : 100 * percent);
        return true;
    }

    void TouchPanel::AddOwn(PanelColor c)
    {
        std::erase_if(own, [&](PanelColor const& o) { return LooksLike(o, c); });
        own.insert(own.begin(), c);
        if (own.size() > kOwnColors) own.resize(kOwnColors);
    }

    void TouchPanel::RemoveOwn(size_t index)
    {
        if (index < own.size()) own.erase(own.begin() + std::ptrdiff_t(index));
    }

    std::string WriteTouchPanel(TouchPanel const& p)
    {
        std::string o;
        auto const line = [&](char const* key, std::string const& value) { o += std::string("touch_up_") + key + " = " + value + "\n"; };
        auto const yes = [](bool v) { return std::string(v ? "true" : "false"); };
        char width[64];
        auto const end = std::to_chars(width, width + sizeof width, p.paneWidth);
        std::string colors;
        for (PanelColor const& c : p.own) colors += (colors.empty() ? "" : ";") + ColorText(c);
        line("open", yes(p.open));
        line("tool", std::string(kTools[std::min(size_t(p.tool), std::size(kTools) - 1)]));
        line("hold", yes(p.hold));
        line("pane_width", std::string(width, end.ptr));
        line("color", ColorText(p.forGray ? HintPresets()[0].color : p.color));
        line("color_base", p.base ? ColorText(*p.base) : "");
        line("colors", colors);
        line("size", std::to_string(p.size));
        line("feather", std::to_string(p.feather));
        line("strength", std::to_string(p.strength));
        line("tone_feather", std::to_string(p.toneFeather));
        line("tone_strength", std::to_string(p.toneStrength));
        line("area", std::to_string(p.area));
        line("restore_feather", std::to_string(p.redrawFeather));
        line("restore_method", std::string(kMethods[std::clamp(p.method, 0, 1)]));
        line("colors_open", yes(p.colorsOpen));
        line("whole_open", yes(p.wholeOpen));
        line("picker_hsl", yes(p.pickerHsl));
        return o;
    }

    bool ReadTouchPanel(TouchPanel& p, std::string_view key, std::string_view v)
    {
        constexpr std::string_view kPrefix = "touch_up_";
        if (key.substr(0, kPrefix.size()) != kPrefix) return false;
        key.remove_prefix(kPrefix.size());
        auto const yes = [&](bool& out) {
            if (v == "true") out = true;
            else if (v == "false") out = false;
        };
        auto const number = [&](int32_t& out, int64_t low, int64_t high) {
            if (int64_t i = 0; WholeNumber(v, i)) out = int32_t(std::clamp(i, low, high));
        };
        if (key == "open") yes(p.open);
        else if (key == "tool")
        {
            if (auto const it = std::find(std::begin(kTools), std::end(kTools), v); it != std::end(kTools)) p.tool = static_cast<ViewTool>(it - std::begin(kTools));
            if (!Offered(p.tool)) p.tool = ViewTool::Move; // from a build that had it
        }
        else if (key == "hold") yes(p.hold);
        else if (key == "pane_width")
        {
            double d = 0;
            auto const r = std::from_chars(v.data(), v.data() + v.size(), d);
            if (r.ec == std::errc() && r.ptr == v.data() + v.size()) p.paneWidth = d;
        }
        else if (key == "color")
        {
            if (auto const c = ReadColor(v)) p.color = *c;
        }
        else if (key == "color_base")
        {
            if (auto const c = ReadColor(v); c || v.empty()) p.base = c;
        }
        else if (key == "colors")
        {
            p.own.clear();
            while (!v.empty())
            {
                size_t const end = v.find(';');
                if (auto const c = ReadColor(v.substr(0, end)); c && p.own.size() < kOwnColors &&
                                                                std::none_of(p.own.begin(), p.own.end(), [&](PanelColor const& o) { return LooksLike(o, *c); }))
                    p.own.push_back(*c);
                v = end == std::string_view::npos ? std::string_view{} : v.substr(end + 1);
            }
        }
        else if (key == "size") number(p.size, 2, 400);
        else if (key == "feather") number(p.feather, 0, 100);
        else if (key == "strength") number(p.strength, 0, 100);
        else if (key == "tone_feather") number(p.toneFeather, 0, 100);
        else if (key == "tone_strength") number(p.toneStrength, 0, 100);
        else if (key == "area") number(p.area, 0, 2);
        else if (key == "restore_feather") number(p.redrawFeather, 0, 100);
        else if (key == "restore_method")
        {
            if (v == "blurred") v = "soft";                       // what had its place before
            else if (v == "faithful" || v == "clean") v = "clear"; // these two are only in saved pictures by now
            if (auto const it = std::find(std::begin(kMethods), std::end(kMethods), v); it != std::end(kMethods)) p.method = int32_t(it - std::begin(kMethods));
        }
        else if (key == "colors_open") yes(p.colorsOpen);
        else if (key == "whole_open") yes(p.wholeOpen);
        else if (key == "picker_hsl") yes(p.pickerHsl);
        else return false;
        return true;
    }
}
