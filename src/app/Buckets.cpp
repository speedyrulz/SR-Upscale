#include "Buckets.h"

#include "ImageOps.h" // ParallelFor
#include "Measures.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <utility>

namespace srup_app
{
    bool IsTier(int32_t t)
    {
        return std::find(std::begin(kTiers), std::end(kTiers), t) != std::end(kTiers);
    }

    int32_t FamilyOf(int32_t w, int32_t h)
    {
        double const r = double(w) / double(h);
        int32_t best = 0;
        double bestDiff = std::abs(r - kFamilies[0].ratio);
        for (int32_t i = 1; i < kFamilyCount; ++i)
        {
            double const d = std::abs(r - kFamilies[i].ratio);
            if (d < bestDiff) // the first wins a tie
            {
                best = i;
                bestDiff = d;
            }
        }
        return best;
    }

    namespace
    {
        // Python's round(): halves to the even integer (the default rounding mode of the floating-point unit).
        double PyRound(double v) { return std::nearbyint(v); }

        // round(x, 6) of a non-negative value, as Python compares it: the nearest multiple of 1e-6.
        double Round6(double v) { return std::nearbyint(v * 1e6) / 1e6; }

        PixelSize AiToolkitBucket(int32_t tier, double nominal)
        {
            double const t2 = double(tier) * tier;
            double const target = std::log(nominal);
            PixelSize best{};
            double bestKey = 0;
            int64_t bestArea = -1;
            for (int32_t w = 64; w <= 4 * tier; w += 64)
                for (int32_t h = 64; h <= 4 * tier; h += 64)
                {
                    int64_t const area = int64_t(w) * h;
                    if (double(area) < 0.80 * t2 || double(area) > t2) continue;
                    double const key = Round6(std::abs(std::log(double(w) / double(h)) - target));
                    bool better = bestArea < 0 || key < bestKey;
                    if (!better && key == bestKey)
                        better = area > bestArea || (area == bestArea && w < int32_t(best.w));
                    if (better)
                    {
                        best = {uint32_t(w), uint32_t(h)};
                        bestKey = key;
                        bestArea = area;
                    }
                }
            return best;
        }

        PixelSize MusubiBucket(int32_t tier, double nominal)
        {
            int64_t const area = int64_t(tier) * tier;
            int64_t const s = int64_t(std::floor(std::sqrt(double(area))));
            int64_t const minSize = (s / 2) / 16 * 16;
            std::set<std::pair<int64_t, int64_t>> sizes; // sorted by (w, h)
            for (int64_t w = minSize; w < s + 16; w += 16)
            {
                int64_t const h = (area / w) / 16 * 16;
                sizes.insert({w, h});
                sizes.insert({h, w});
            }
            PixelSize best{};
            double bestDiff = 0;
            bool first = true;
            for (auto const& [w, h] : sizes)
            {
                if (w <= 0 || h <= 0) continue;
                double const d = std::abs(double(w) / double(h) - nominal);
                if (first || d < bestDiff)
                {
                    best = {uint32_t(w), uint32_t(h)};
                    bestDiff = d;
                    first = false;
                }
            }
            return best;
        }
    }

    PixelSize BucketOf(Trainer trainer, int32_t tier, int32_t family)
    {
        family = std::clamp(family, 0, kFamilyCount - 1);
        double const nominal = kFamilies[family].ratio;
        return trainer == Trainer::Musubi ? MusubiBucket(tier, nominal) : AiToolkitBucket(tier, nominal);
    }

    CropBox CropFor(PixelSize source, PixelSize bucket)
    {
        int32_t const w = int32_t(source.w), h = int32_t(source.h);
        double const ar = double(bucket.w) / double(bucket.h);
        int32_t cw, ch;
        if (double(w) / double(h) > ar)
        {
            cw = int32_t(PyRound(double(h) * ar));
            ch = h;
        }
        else
        {
            cw = w;
            ch = int32_t(PyRound(double(w) / ar));
        }
        cw = std::clamp(cw, 1, std::max(1, w));
        ch = std::clamp(ch, 1, std::max(1, h));
        CropBox b;
        b.width = cw;
        b.height = ch;
        b.left = int32_t(double(w - cw) * 0.5);
        // Python: int((h - ch) * (1/3)) for portrait targets, int((h - ch) * 0.5) otherwise.
        b.top = ar < 1.0 ? int32_t(double(h - ch) * (1.0 / 3.0)) : int32_t(double(h - ch) * 0.5);
        return b;
    }

    bool Reaches(CropBox const& crop, PixelSize bucket, int32_t scale)
    {
        // Python: cw * ch * s * s * 1.03 * 1.03 >= bw * bh (integers first, then the factors, left to right).
        double const area = double(int64_t(crop.width) * crop.height * scale * scale);
        return area * kReachTolerance * kReachTolerance >= double(int64_t(bucket.w) * bucket.h);
    }

    Placement Place(PixelSize source, BucketSettings const& s)
    {
        Placement p;
        if (source.w == 0 || source.h == 0) return p;
        p.family = FamilyOf(int32_t(source.w), int32_t(source.h));
        bool const x4 = s.tooSmall == TooSmall::X4ThenLowerTier;
        for (int32_t tier : kTiers)
        {
            if (tier > s.resolution) continue;
            if (tier < s.minimumTier) break;
            PixelSize const bucket = BucketOf(s.trainer, tier, p.family);
            CropBox const crop = CropFor(source, bucket);
            for (int32_t scale : {2, 4})
            {
                if (scale == 4 && !x4) break;
                if (Reaches(crop, bucket, scale))
                {
                    p.skipped = false;
                    p.tier = tier;
                    p.scale = scale;
                    p.bucket = bucket;
                    p.crop = crop;
                    return p;
                }
            }
        }
        // Skipped: described at the minimum tier.
        p.tier = s.minimumTier;
        p.bucket = BucketOf(s.trainer, s.minimumTier, p.family);
        p.crop = CropFor(source, p.bucket);
        return p;
    }

    char const* RecipeKey(Recipe r)
    {
        switch (r)
        {
        case Recipe::Cheap: return "cheap";
        case Recipe::Full: return "full";
        case Recipe::X4: return "x4";
        default: return "reduced";
        }
    }

    std::string RecipeLabel(Recipe r)
    {
        switch (r)
        {
        case Recipe::Cheap: return "cheap";
        case Recipe::X4: return "x4";
        default: return "faithful";
        }
    }

    int32_t TilesAlong(int32_t side)
    {
        if (side <= 1024) return 1;
        return 1 + (side - 1024 + 767) / 768;
    }

    int32_t ReducedCap(int32_t tier)
    {
        int32_t cap = 1024;
        while (double(cap + 768) <= 1.75 * tier) cap += 768;
        return cap;
    }

    namespace
    {
        RecipeGeometry Make(PixelSize input, int32_t scale)
        {
            RecipeGeometry g;
            g.input = input;
            g.output = Upscaled(input, scale);
            g.tiles = TilesAlong(int32_t(g.output.w)) * TilesAlong(int32_t(g.output.h));
            return g;
        }
    }

    RecipeGeometry NominalGeometry(Recipe recipe, PixelSize bucket, int32_t tier)
    {
        uint32_t const bw = bucket.w, bh = bucket.h;
        uint32_t const L = std::max(bw, bh);
        PixelSize const cheap{bw / 2, bh / 2}; // every bucket side is even
        switch (recipe)
        {
        case Recipe::Cheap: return Make(cheap, 2);
        case Recipe::Full: return Make(bucket, 2);
        case Recipe::X4: return Make(bucket, 4); // not used for a crop large enough
        default: break;
        }
        uint32_t const cap = uint32_t(ReducedCap(tier));
        if (cap >= 2 * L) return Make(bucket, 2);
        if (cap <= L) return Make(cheap, 2);
        uint32_t const longIn = cap / 2;
        uint32_t const shortBucket = std::min(bw, bh);
        uint32_t const shortIn = uint32_t(std::floor(double(shortBucket) * (double(cap) / 2.0) / double(L) + 0.5));
        PixelSize const in = bw >= bh ? PixelSize{longIn, shortIn} : PixelSize{shortIn, longIn};
        return Make(in, 2);
    }

    RecipeGeometry GeometryOf(Recipe recipe, Placement const& p)
    {
        PixelSize const crop{uint32_t(p.crop.width), uint32_t(p.crop.height)};
        if (recipe == Recipe::X4 || p.scale == 4)
        {
            RecipeGeometry g = Make(crop, p.scale);
            g.limited = true;
            return g;
        }
        RecipeGeometry g = NominalGeometry(recipe, p.bucket, p.tier);
        if (crop.w < g.input.w || crop.h < g.input.h)
        {
            g = Make(crop, p.scale);
            g.limited = true;
        }
        return g;
    }

    RecipeChoice ChooseRecipe(Placement const& p, BucketSettings const& s, PictureMeasures const& m)
    {
        RecipeChoice c;
        if (p.scale == 4)
        {
            c.recipe = Recipe::X4;
            c.reasons = "too small for x2";
            return c;
        }
        Recipe const faithful = s.faithful == FaithfulSize::Full ? Recipe::Full : Recipe::Reduced;
        // A printed screen: only the cheap recipe removes the dots (the faithful ones keep them).
        if (m.screenMeasured && m.screened)
        {
            c.recipe = Recipe::Cheap;
            c.reasons = "screened";
            return c;
        }
        // Smaller than its bucket: no pixels to spare.
        if (int64_t(p.crop.width) * p.crop.height < int64_t(p.bucket.w) * p.bucket.h)
        {
            c.recipe = faithful;
            c.reasons = "smaller than its bucket";
            return c;
        }
        // Not measured (planning before the pixels are read): the faithful recipe, as the larger estimate.
        if (!m.detailMeasured)
        {
            c.recipe = faithful;
            c.reasons = "not measured";
            return c;
        }
        measure::DetailCut const cut = measure::kDetailCuts[std::clamp(s.slider, 0, measure::kSliderCount - 1)];
        if (m.top > cut.top || m.grain > cut.grain)
        {
            c.recipe = faithful;
            c.reasons = m.top > cut.top && m.grain > cut.grain ? "detail and grain" : m.top > cut.top ? "detail" : "grain";
            return c;
        }
        c.recipe = Recipe::Cheap;
        c.reasons = "plain";
        return c;
    }

    InputPlan PlanInput(PixelSize source, UpscaleOptions const& o, PictureMeasures const& measures, TrueSizePlan const* sized)
    {
        InputPlan plan;
        if (o.resize.mode != ResizeMode::Auto)
        {
            plan.region = SourceRegion(source, o.resize);
            plan.input = PreResize(source, o.resize);
            plan.twice = o.twice;
            plan.second = o.twice ? 4 : 0;
            plan.scale = o.twice ? 4 : o.scale;
            plan.modelOutput = Upscaled(plan.input, o.twice ? 16 : o.scale);
            plan.result = plan.modelOutput;
            if (o.resize.mode == ResizeMode::TrueSize && sized)
            {
                plan.sized = *sized;
                if (sized->Active()) plan.input = sized->input, plan.scale = 4, plan.second = sized->second, plan.modelOutput = sized->made, plan.result = sized->result;
            }
            return plan;
        }
        plan.automatic = true;
        plan.placement = Place(source, o.buckets);
        Placement const& p = plan.placement;
        plan.region = {double(p.crop.left), double(p.crop.top), double(p.crop.width), double(p.crop.height)};
        plan.scale = p.scale;
        plan.result = p.bucket;
        if (p.skipped || source.w == 0)
        {
            plan.skipped = true;
            plan.input = {};
            plan.modelOutput = {};
            return plan;
        }
        plan.choice = ChooseRecipe(p, o.buckets, measures);
        plan.geometry = GeometryOf(plan.choice.recipe, p);
        plan.input = plan.geometry.input;
        plan.modelOutput = plan.geometry.output;
        return plan;
    }

    // ---- filters ---------------------------------------------------------------------------------------------------

    namespace
    {
        // As Pillow's Resample.c: 22-bit fixed-point weights, 8 bits between the passes.
        constexpr int32_t kPrecisionBits = 32 - 8 - 2;

        // One output pixel along one axis: its first source pixel (in the whole source) and its weights.
        struct FixedTaps
        {
            int32_t first = 0;
            std::vector<int32_t> k;
        };

        int32_t Fixed(double w)
        {
            double const v = w * double(1 << kPrecisionBits);
            return int32_t(v < 0 ? std::trunc(v - 0.5) : std::trunc(v + 0.5));
        }

        double BoxFilter(double x) { return x > -0.5 && x <= 0.5 ? 1.0 : 0.0; }

        double BicubicFilter(double x)
        {
            constexpr double a = -0.5;
            if (x < 0) x = -x;
            if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
            if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
            return 0;
        }

        // Pillow's precompute_coeffs: source coordinates in0..in1 of a side of inSize pixels to outSize pixels.
        std::vector<FixedTaps> PillowTaps(int32_t inSize, double in0, double in1, int32_t outSize, PillowFilter filter)
        {
            double const baseSupport = filter == PillowFilter::Box ? 0.5 : 2.0;
            auto const f = filter == PillowFilter::Box ? BoxFilter : BicubicFilter;
            double const scale = (in1 - in0) / outSize;
            double const filterscale = std::max(scale, 1.0);
            double const support = baseSupport * filterscale;
            double const ss = 1.0 / filterscale;
            std::vector<FixedTaps> out(outSize);
            std::vector<double> w;
            for (int32_t xx = 0; xx < outSize; ++xx)
            {
                double const center = in0 + (xx + 0.5) * scale;
                int32_t xmin = int32_t(center - support + 0.5);
                if (xmin < 0) xmin = 0;
                int32_t xmax = int32_t(center + support + 0.5);
                if (xmax > inSize) xmax = inSize;
                xmax -= xmin;
                w.assign(size_t(std::max(xmax, 0)), 0.0);
                double sum = 0;
                for (int32_t x = 0; x < xmax; ++x) sum += w[x] = f((x + xmin - center + 0.5) * ss);
                out[xx].first = xmin;
                for (int32_t x = 0; x < xmax; ++x) out[xx].k.push_back(Fixed(sum != 0 ? w[x] / sum : w[x]));
            }
            return out;
        }

        double Mitchell(double x)
        {
            constexpr double B = 1.0 / 3.0, C = 1.0 / 3.0;
            x = std::abs(x);
            if (x < 1) return ((12 - 9 * B - 6 * C) * x * x * x + (-18 + 12 * B + 6 * C) * x * x + (6 - 2 * B)) / 6;
            if (x < 2) return ((-B - 6 * C) * x * x * x + (6 * B + 30 * C) * x * x + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6;
            return 0;
        }

        // Mitchell-Netravali enlargement of the n source pixels from `start` to d > n, centres aligned, edges repeated.
        std::vector<FixedTaps> MitchellTaps(int32_t start, int32_t n, int32_t d)
        {
            std::vector<FixedTaps> out(static_cast<size_t>(d));
            double const s = double(n) / double(d);
            for (int32_t i = 0; i < d; ++i)
            {
                double const c = (i + 0.5) * s - 0.5;
                int32_t const x0 = int32_t(std::floor(c)) - 1;
                // Taps clamped to the edges are folded into the edge pixel, so the taps stay a plain run.
                int32_t const lo = std::clamp(x0, 0, n - 1), hi = std::clamp(x0 + 3, 0, n - 1);
                std::vector<double> w(size_t(hi - lo + 1), 0.0);
                double sum = 0;
                for (int32_t x = x0; x <= x0 + 3; ++x)
                {
                    double const k = Mitchell(double(x) - c);
                    w[size_t(std::clamp(x, 0, n - 1) - lo)] += k;
                    sum += k;
                }
                out[size_t(i)].first = start + lo;
                for (double v : w) out[size_t(i)].k.push_back(Fixed(v / sum));
            }
            return out;
        }

        // A reduction or the same size: Pillow's BOX (at the same size each output pixel takes its one source pixel).
        std::vector<FixedTaps> Axis(int32_t size, int32_t start, int32_t n, int32_t d)
        {
            return d <= n ? PillowTaps(size, double(start), double(start + n), d, PillowFilter::Box) : MitchellTaps(start, n, d);
        }

        uint8_t Clip8(int32_t ss)
        {
            int32_t const v = ss >> kPrecisionBits;
            return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v);
        }

        std::vector<uint8_t> TwoPasses(uint8_t const* src, int32_t height, size_t stride, int32_t channels, std::vector<FixedTaps> const& hx,
                                       std::vector<FixedTaps> const& vy)
        {
            // Horizontal first, over the rows the vertical pass reads, to 8 bits; then vertical (as Pillow does).
            int32_t const outWidth = int32_t(hx.size()), outHeight = int32_t(vy.size());
            int32_t first = height, last = 0;
            for (auto const& t : vy)
            {
                first = std::min(first, t.first);
                last = std::max(last, t.first + int32_t(t.k.size()));
            }
            size_t const rowBytes = size_t(outWidth) * size_t(channels);
            std::vector<uint8_t> mid(size_t(std::max(last - first, 0)) * rowBytes);
            // (In 32 bits, as Pillow: the weights of a pixel, without their signs, add up to less than two.)
            constexpr int32_t kHalf = int32_t(1) << (kPrecisionBits - 1);
            ParallelFor(last - first, [&](int32_t from, int32_t to) {
                for (int32_t y = from; y < to; ++y)
                {
                    uint8_t const* row = src + size_t(first + y) * stride;
                    uint8_t* d = mid.data() + size_t(y) * rowBytes;
                    for (int32_t x = 0; x < outWidth; ++x, d += channels)
                        for (int32_t c = 0; c < channels; ++c)
                        {
                            uint8_t const* p = row + size_t(hx[x].first) * channels + c;
                            int32_t ss = kHalf;
                            for (int32_t const k : hx[x].k) ss += *p * k, p += channels;
                            d[c] = Clip8(ss);
                        }
                }
            });
            std::vector<uint8_t> out(size_t(outHeight) * rowBytes);
            ParallelFor(outHeight, [&](int32_t from, int32_t to) {
                std::vector<int32_t> ss(rowBytes); // a row at a time: the rows it is made of lie far apart
                for (int32_t y = from; y < to; ++y)
                {
                    std::fill(ss.begin(), ss.end(), kHalf);
                    uint8_t const* p = mid.data() + size_t(vy[y].first - first) * rowBytes;
                    for (int32_t const k : vy[y].k)
                    {
                        for (size_t x = 0; x < rowBytes; ++x) ss[x] += p[x] * k;
                        p += rowBytes;
                    }
                    uint8_t* d = out.data() + size_t(y) * rowBytes;
                    for (size_t x = 0; x < rowBytes; ++x) d[x] = Clip8(ss[x]);
                }
            });
            return out;
        }
    }

    std::vector<uint8_t> PillowResize(uint8_t const* src, int32_t width, int32_t height, size_t stride, int32_t channels, SourceBox box,
                                      int32_t outWidth, int32_t outHeight, PillowFilter filter)
    {
        return TwoPasses(src, height, stride, channels, PillowTaps(width, box.left, box.right, outWidth, filter),
                         PillowTaps(height, box.top, box.bottom, outHeight, filter));
    }

    std::vector<uint8_t> ResampleBox8(uint8_t const* src, int32_t sw, int32_t sh, size_t stride, int32_t channels, CropBox box, int32_t dw,
                                      int32_t dh)
    {
        ClampBox(box, sw, sh);
        if (dw <= 0 || dh <= 0) return {};
        return TwoPasses(src, sh, stride, channels, Axis(sw, box.left, box.width, dw), Axis(sh, box.top, box.height, dh));
    }

    ResizeSide BoxSide(int32_t size, int32_t start, int32_t n, int32_t d)
    {
        ResizeSide out;
        for (FixedTaps const& t : Axis(size, start, n, d))
        {
            out.first.push_back(t.first);
            out.taps.push_back(int32_t(t.k.size()));
            out.weights.insert(out.weights.end(), t.k.begin(), t.k.end());
        }
        return out;
    }

    std::vector<SideTaps> BoxTaps(int32_t size, int32_t start, int32_t n, int32_t d)
    {
        std::vector<SideTaps> out;
        out.reserve(size_t(std::max(d, 0)));
        if (d <= 0) return out;
        for (FixedTaps& t : Axis(size, start, n, d))
        {
            // Each was rounded by itself. In float no later rounding hides what is missing: white would come out a step darker here and there.
            // Multiples of 2^-22 that add up to exactly 1 leave it 1 to the last bit.
            *std::max_element(t.k.begin(), t.k.end()) += (1 << kPrecisionBits) - std::accumulate(t.k.begin(), t.k.end(), int32_t(0));
            SideTaps& o = out.emplace_back();
            o.first = t.first;
            for (int32_t const k : t.k) o.weights.push_back(float(k) / float(1 << kPrecisionBits));
        }
        return out;
    }

    void ClampBox(CropBox& box, int32_t sw, int32_t sh)
    {
        box.left = std::clamp(box.left, 0, std::max(0, sw - 1));
        box.top = std::clamp(box.top, 0, std::max(0, sh - 1));
        box.width = std::clamp(box.width, 1, sw - box.left);
        box.height = std::clamp(box.height, 1, sh - box.top);
    }

    void OverWhite(uint8_t* rgb, uint8_t const* alpha, size_t pixels)
    {
        for (size_t i = 0; i < pixels; ++i)
        {
            uint32_t const a = alpha[i];
            if (a == 255) continue;
            for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = uint8_t((rgb[i * 3 + c] * a + 255 * (255 - a) + 127) / 255);
        }
    }

    namespace
    {
        std::string Pair(uint32_t a, uint32_t b) { return "[" + std::to_string(a) + ", " + std::to_string(b) + "]"; }
    }

    std::string AutoRecordFields(BucketSettings const& b, InputPlan const& p)
    {
        Placement const& pl = p.placement;
        return "\"mode\": \"auto\", \"trainer\": \"" + std::string(b.trainer == Trainer::Musubi ? "musubi_tuner" : "ai_toolkit") +
               "\", \"resolution\": " + std::to_string(b.resolution) + ", \"too_small\": \"" +
               (b.tooSmall == TooSmall::X4ThenLowerTier ? "x4_then_lower_tier" : "lower_tier") + "\", \"minimum_tier\": " +
               std::to_string(b.minimumTier) + ", \"faithful\": \"" + (b.faithful == FaithfulSize::Full ? "full" : "reduced") +
               "\", \"slider\": " + std::to_string(b.slider) + ", \"creativity\": " + std::to_string(b.creativity) +
               ", \"picture\": {\"family\": \"" + kFamilies[pl.family].name + "\", \"tier\": " + std::to_string(pl.tier) +
               ", \"bucket\": " + Pair(pl.bucket.w, pl.bucket.h) + ", \"crop\": [" + std::to_string(pl.crop.left) + ", " +
               std::to_string(pl.crop.top) + ", " + std::to_string(pl.crop.width) + ", " + std::to_string(pl.crop.height) +
               "], \"scale\": " + std::to_string(p.scale) + ", \"recipe\": \"" + RecipeKey(p.choice.recipe) + "\", \"input\": " +
               Pair(p.input.w, p.input.h) + "}";
    }
}
