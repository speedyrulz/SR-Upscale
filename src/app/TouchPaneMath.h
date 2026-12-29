// What the Touch-up panel calculates for its controls. Plain C++.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace srup_app
{
    // The filled part of a slider that is filled from 0 and not from its left end. `slider`: its whole width, whose ends the middle of the thumb never
    // reaches.
    struct SliderFill
    {
        double left = 0, width = 0;
    };
    inline SliderFill MiddleFill(double value, double least, double most, double slider, double thumb = 18)
    {
        double const track = std::max(0.0, slider - thumb);
        auto const at = [&](double v) { return thumb / 2 + track * (v - least) / (most - least); };
        return {std::min(at(0), at(value)), std::fabs(at(value) - at(0))};
    }

    // A whole number as the boxes of these sliders show it: "+16", "0", "-16".
    inline std::wstring SignedText(double value)
    {
        long const n = std::lround(value);
        return (n > 0 ? L"+" : L"") + std::to_wstring(n);
    }

    // The same typed by hand: with or without the plus, with a hyphen or a real minus sign, blanks around it, digits after a point or a comma.
    // nullopt: no number.
    inline std::optional<double> ReadSigned(std::wstring_view text)
    {
        auto const trim = [&] {
            auto const blank = [](wchar_t c) { return c == L' ' || c == L'\t' || c == L'\u00A0'; };
            while (!text.empty() && blank(text.front())) text.remove_prefix(1);
            while (!text.empty() && blank(text.back())) text.remove_suffix(1);
        };
        trim();
        bool const minus = text.starts_with(L'-') || text.starts_with(L'\u2212');
        if (minus || text.starts_with(L'+')) text.remove_prefix(1);
        trim();
        double value = 0, place = 0; // place: of the next digit behind the point
        bool digits = false;
        for (wchar_t const c : text)
        {
            if ((c == L'.' || c == L',') && place == 0) place = 0.1;
            else if (c < L'0' || c > L'9') return {};
            else
            {
                digits = true;
                value = place == 0 ? 10 * value + (c - L'0') : value + place * (c - L'0');
                place /= 10;
            }
        }
        if (!digits) return {};
        return minus ? -value : value;
    }
}
