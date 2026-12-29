#include "FillSky.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace srup_app
{
    namespace
    {
        constexpr int32_t n = kFillSide;
        constexpr size_t kAll = size_t(n) * n;

        // The numbers were found on 37 photos with their sky marked by hand, with 63 clicks on the sky and 197 on other things.
        constexpr float kMostly = 0.5f;  // more of the medium area is sky than this: the click is on the sky
        constexpr float kPartly = 0.2f;  // so much is enough when the click itself is on the model's sky,
        constexpr int32_t kAround = 2;   // most of the cells this far around it

        // Darker than the middle of the model's sky by this much (lightness is 0..255), in a photo with full contrast; in a faded or a dim one
        // everything lies closer together, and so do these:
        constexpr float kNoSky = 35;     // a cell that only the network has is no sky. Else one twig in its area brings the whole tree
        constexpr float kTree = 75;      // the place of the click is a tree (trunks: 98 and more; between twigs and on a thin one: 46 at most)
        constexpr float kPlace = 0.003f; // it is a disc with this radius, in parts of the photo's longer side,
        constexpr float kLightest = 0.9f; // as light as its lightest tenth: beside a thin twig there is sky

        // Full contrast, told in two ways of which the lower one counts: a white and a black thing in a faded photo do not make it a good one.
        constexpr float kFullRange = 205;   // GrowPhoto::Range: of the photos clicked on all with a sky but one (165) have more,
        constexpr float kFullDepth = 130;   // and the darkest tenth of what is no sky lies further under the sky (134 and more; the one, 108)
        constexpr float kLeastPart = 0.33f; // of the two numbers above: less would be the grain

        // The sky model gets a photo with a range below the first number with more contrast, and below the second one with full contrast.
        constexpr float kStretchBelow = 160, kStretchAll = 130;

        constexpr float kSureNot = -5; // of the model's values, log(p / (1 - p)): below 1 % sky. Between branches it is seldom so sure

        float Quantile(std::vector<float>& v, float part)
        {
            auto const at = v.begin() + ptrdiff_t(part * float(v.size() - 1));
            std::nth_element(v.begin(), at, v.end());
            return *at;
        }

        float LightOfPlace(GrowPhoto const& photo, float x, float y)
        {
            int32_t const w = photo.Width(), h = int32_t(photo.Light().size() / size_t(w));
            int32_t const px = std::clamp(int32_t(x * float(w)), 0, w - 1), py = std::clamp(int32_t(y * float(h)), 0, h - 1);
            float const radius = std::max(1.0f, kPlace * float(std::max(w, h)));
            int32_t const r = int32_t(radius);
            std::vector<float> light;
            for (int32_t j = std::max(-r, -py); j <= std::min(r, h - 1 - py); ++j)
                for (int32_t i = std::max(-r, -px); i <= std::min(r, w - 1 - px); ++i)
                    if (float(i * i + j * j) <= radius * radius) light.push_back(photo.Light()[size_t(py + j) * w + px + i]);
            return Quantile(light, kLightest);
        }
    }

    void StretchForSky(std::vector<uint8_t>& px, GrowPhoto const& photo)
    {
        float const range = photo.Range();
        if (range < 1 || range >= kStretchBelow) return;
        // What is free below and above the range shrinks in proportion: nothing is cut off but what is outside of it.
        float const part = std::min((kStretchBelow - range) / (kStretchBelow - kStretchAll), 1.0f);
        float const wide = std::min(range + part * (kFullRange - range), range / kLeastPart), dark = photo.Dark() * (255 - wide) / (255 - range);
        std::array<uint8_t, 256> to;
        for (size_t v = 0; v < to.size(); ++v) to[v] = uint8_t(std::clamp(dark + (float(v) - photo.Dark()) * wide / range, 0.0f, 255.0f) + 0.5f);
        for (uint8_t& p : px) p = to[p];
    }

    bool JoinSky(float* areas, float const* sky, GrowPhoto const& photo, float x, float y)
    {
        if (photo.Empty()) return false;
        float const* const medium = areas + kAll;
        size_t inside = 0, both = 0;
        std::vector<float> light, others; // of the model's sky, and of the rest
        for (size_t i = 0; i < kAll; ++i)
        {
            inside += medium[i] > 0;
            both += medium[i] > 0 && sky[i] > 0;
            if (!photo.OnBorder(i)) (sky[i] > 0 ? light : others).push_back(photo.CellLight(i));
        }
        if (light.empty()) return false;
        int32_t const cx = std::clamp(int32_t(x * n), 0, n - 1), cy = std::clamp(int32_t(y * n), 0, n - 1);
        int32_t near = 0, of = 0;
        for (int32_t j = std::max(cy - kAround, 0); j <= std::min(cy + kAround, n - 1); ++j)
            for (int32_t i = std::max(cx - kAround, 0); i <= std::min(cx + kAround, n - 1); ++i) near += sky[size_t(j) * n + i] > 0, ++of;
        float const part = inside ? float(both) / float(inside) : 0;
        if (part <= kMostly && (2 * near <= of || part <= kPartly)) return false;

        float const middle = Quantile(light, 0.5f), depth = others.empty() ? kFullDepth : middle - Quantile(others, 0.1f);
        float const contrast = std::clamp(std::min(photo.Range() / kFullRange, depth / kFullDepth), kLeastPart, 1.0f);
        if (LightOfPlace(photo, x, y) < middle - kTree * contrast) return false;
        for (size_t area = 1; area < 3; ++area)
            for (size_t i = 0; i < kAll; ++i)
            {
                float& v = areas[area * kAll + i];
                if (v > 0 && !(sky[i] > 0) && (photo.OnBorder(i) || photo.CellLight(i) < middle - kNoSky * contrast)) v = -v;
                v = std::max(v, sky[i]);
            }
        return true;
    }

    void GrowJoined(std::shared_ptr<FillMap const>* areas, size_t count, GrowPhoto const& photo, float const* sky)
    {
        std::vector<std::shared_ptr<FillMap const>> const before(areas, areas + count);
        GrowAreas(areas, count, photo);
        for (size_t area = 0; area < count; ++area)
        {
            if (!before[area] || areas[area] == before[area]) continue;
            auto map = std::make_shared<FillMap>(*areas[area]);
            for (size_t i = 0; i < kAll; ++i)
                if (sky[i] < kSureNot) (*map)[i] = (*before[area])[i];
            areas[area] = std::move(map);
        }
    }
}
