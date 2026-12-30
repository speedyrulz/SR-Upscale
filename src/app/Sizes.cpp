#include "Sizes.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    namespace
    {
        uint32_t Round(double v) { return static_cast<uint32_t>(std::max(1.0, std::floor(v + 0.5))); }
    }

    PixelSize PreResize(PixelSize s, ResizeSettings const& r)
    {
        if (s.w == 0 || s.h == 0 || r.mode == ResizeMode::None) return s;
        double const w = s.w, h = s.h;
        double const tw = std::max(1, r.width), th = std::max(1, r.height);
        PixelSize t = s;
        switch (r.mode)
        {
        case ResizeMode::None: break;
        case ResizeMode::Width: t = {Round(tw), Round(h * tw / w)}; break;
        case ResizeMode::Height: t = {Round(w * th / h), Round(th)}; break;
        case ResizeMode::LongestSide:
        {
            double k = tw / std::max(w, h);
            t = {Round(w * k), Round(h * k)};
            break;
        }
        case ResizeMode::ShortestSide:
        {
            double k = tw / std::min(w, h);
            t = {Round(w * k), Round(h * k)};
            break;
        }
        case ResizeMode::WidthAndHeight:
            if (r.fit == FitMode::Proportional)
            {
                double k = std::min(tw / w, th / h);
                t = {Round(w * k), Round(h * k)};
            }
            else
            {
                t = {Round(tw), Round(th)}; // stretch, or cover and crop to exactly this size
            }
            break;
        }
        double const before = w * h, after = double(t.w) * double(t.h);
        if (r.condition == ResizeCondition::OnlyIfLarger && after >= before) return s;
        if (r.condition == ResizeCondition::OnlyIfSmaller && after <= before) return s;
        return t;
    }

    SourceRect SourceRegion(PixelSize s, ResizeSettings const& r)
    {
        SourceRect all{0, 0, double(s.w), double(s.h)};
        if (r.mode != ResizeMode::WidthAndHeight || r.fit != FitMode::Crop || s.w == 0 || s.h == 0) return all;
        PixelSize const t = PreResize(s, r);
        if (t == s) return all; // the condition left the image as it is
        double const k = std::max(double(t.w) / s.w, double(t.h) / s.h);
        double const w = std::min(double(s.w), t.w / k), h = std::min(double(s.h), t.h / k);
        return {(s.w - w) / 2, (s.h - h) / 2, w, h};
    }

    PixelSize OriginalSize(PixelSize s, ResizeSettings const& r)
    {
        if (r.mode == ResizeMode::Auto || s.w == 0 || s.h == 0) return {};
        SourceRect const region = SourceRegion(s, r);
        return {Round(region.w), Round(region.h)};
    }

    int32_t EarlierPasses(UpscaleOptions const& o)
    {
        return o.twice || o.resize.mode == ResizeMode::Auto ? 0 : std::clamp(o.passes, 1, kMaxPasses) - 1;
    }

    PixelSize PassInput(PixelSize first, int32_t pass, UpscaleOptions const& o)
    {
        // (65536 pixels, 4x and five passes: 2^24, far within 32 bits)
        for (int32_t p = 0; p < pass && !o.passesResize; ++p) first = Upscaled(first, o.scale);
        return first;
    }
}
