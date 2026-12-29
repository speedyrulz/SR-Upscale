// A color while it is being changed in the picker, in all the ways the picker shows it at once: hue and saturation in the field, the value in the bar,
// red, green and blue, and hue, saturation and lightness. Whoever changes one gets exactly what they ask for; what the change does not say stays as it
// was (the hue of a gray, the saturation of black and white), and nothing moves by rounding. Plain C++.
#pragma once

#include "TouchPanel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace srup_app
{
    class ColorMix
    {
    public:
        ColorMix() = default;
        explicit ColorMix(PanelColor const& from) : m_from(from), m_hsv(HsvOf(from)) { ToHsl(); }

        Hsv const& Now() const { return m_hsv; }
        Rgb8 Rgb() const { return RgbOf(Color()); } // of the color that is given back, so that the panel shows the same one
        std::array<int32_t, 3> RgbShown() const // 0..255
        {
            Rgb8 const c = Rgb();
            return {c.r, c.g, c.b};
        }
        std::array<int32_t, 3> HslShown() const // 0..359, 0..100, 0..100
        {
            return {int32_t(std::lround(m_hsv.hue)) % 360, int32_t(std::lround(100 * m_saturation)), int32_t(std::lround(100 * m_lightness))};
        }

        // The field and the bar.
        void SetHueSaturation(double hue, double saturation) { Set({hue, saturation, m_hsv.value}); }
        void SetValue(double value) { Set({m_hsv.hue, m_hsv.saturation, value}); }
        // A color as it is typed or picked.
        void SetRgb(Rgb8 c)
        {
            if (!(c == Rgb())) Set(HsvOf({c.r / 255.0, c.g / 255.0, c.b / 255.0}, m_hsv));
        }
        // One of the three boxes, 0..2. The number it shows already changes nothing.
        void SetRgbPart(size_t which, int32_t n)
        {
            Rgb8 c = Rgb();
            (which == 0 ? c.r : which == 1 ? c.g : c.b) = uint8_t(std::clamp(n, 0, 255));
            SetRgb(c);
        }
        void SetHslPart(size_t which, int32_t n)
        {
            if (HslShown()[which] == n) return;
            if (which == 0) m_hsv.hue = std::clamp(n, 0, 359);
            else (which == 1 ? m_saturation : m_lightness) = std::clamp(n, 0, 100) / 100.0;
            m_hsv.value = m_lightness + m_saturation * std::min(m_lightness, 1 - m_lightness);
            if (m_hsv.value > 0) m_hsv.saturation = 2 * (1 - m_lightness / m_hsv.value);
        }

        // As it can be used. The color that the picker began with, to the last digit, when it is that one again.
        PanelColor Color() const
        {
            PanelColor const c = PanelColorOf(m_hsv);
            return c.hue == m_from.hue && c.saturation == m_from.saturation && c.value == m_from.value ? m_from : c;
        }

    private:
        void Set(Hsv const& to)
        {
            m_hsv = {to.hue >= 360 ? to.hue - 360 : to.hue, std::clamp(to.saturation, 0.0, 1.0), std::clamp(to.value, 0.0, 1.0)};
            ToHsl();
        }
        void ToHsl()
        {
            m_lightness = m_hsv.value * (1 - m_hsv.saturation / 2);
            if (double const room = std::min(m_lightness, 1 - m_lightness); room > 0) m_saturation = (m_hsv.value - m_lightness) / room;
        }

        PanelColor m_from;
        Hsv m_hsv;
        double m_saturation = 0, m_lightness = 0; // of HSL
    };
}
