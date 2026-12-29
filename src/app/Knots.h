// A slider of the options pane (Contrast, Sharpen, Film grain, Fidelity) on the graphics card, while it moves: the processor makes the part of the upscale that is in
// view with the slider at two or three places, exactly and with all other steps, and the card mixes these pictures. Sharpen is a straight line between its ends, Film grain nearly; for the others a
// curve through three places is less than a step of 8 bits off. Plain C++.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace srup_app
{
    enum class Adjusted : uint8_t
    {
        None,
        Contrast,
        Sharpen,
        Grain,
        Fidelity
    };

    // How much of each picture; one that is not there has 0.
    using KnotWeights = std::array<float, 3>;

    inline std::vector<double> KnotsOf(Adjusted slider)
    {
        if (slider == Adjusted::Sharpen) return {0, 2};
        if (slider == Adjusted::Grain) return {0, 1};
        return {0, 0.5, 1};
    }

    // The curve through all of them (Lagrange).
    inline KnotWeights WeightsAt(Adjusted slider, double value)
    {
        std::vector<double> const at = KnotsOf(slider);
        KnotWeights w{};
        for (size_t i = 0; i < at.size(); ++i)
        {
            double by = 1;
            for (size_t j = 0; j < at.size(); ++j)
                if (j != i) by *= (value - at[j]) / (at[i] - at[j]);
            w[i] = float(by);
        }
        return w;
    }

    // A pixel, red first, 10 bits each: from -0.25 to 1.25, for what Sharpen makes brighter than white is needed for the places between. DXGI_FORMAT_R10G10B10A2_UNORM.
    inline uint32_t PackKnot(float const* rgb, float alpha)
    {
        auto const cut = [](float v) { return uint32_t(std::clamp((v + 0.25f) / 1.5f, 0.0f, 1.0f) * 1023.0f + 0.5f); };
        return cut(rgb[0]) | cut(rgb[1]) << 10 | cut(rgb[2]) << 20 | uint32_t(std::clamp(alpha, 0.0f, 1.0f) * 3.0f + 0.5f) << 30;
    }
    inline float UnpackKnot(uint32_t packed, int channel) { return float(packed >> (10 * channel) & 1023) / 1023.0f * 1.5f - 0.25f; }
}
