#include "RedEyes.h"

#include <algorithm>
#include <cmath>
#include <optional>

#include "Restore.h" // JsonValue

namespace srup_app
{
    namespace
    {
        constexpr float kDark = 0.3f;      // darker red than this is noise when eyes are looked for
        constexpr float kDarkFix = 0.1f;   // the rim of a pupil that was found is dark, and red all the same
        constexpr float kLeastRed = 0.42f; // skin has 0.15 to 0.4, a red pupil 0.5 to 0.9
        constexpr float kOverSkin = 0.18f; // so much redder than the face it is in
        constexpr float kMostRed = 0.8f;
        constexpr float kLeastShine = 0.35f, kOverIris = 1.0f; // of the red channel: at least, and against what is around the pupil
        constexpr float kSure = 0.06f; // the mean of a pupil is so far above the least; that of a shadow in the skin is hardly above it

        float Smooth(float from, float to, float v)
        {
            float const t = std::clamp((v - from) / std::max(to - from, 1e-4f), 0.0f, 1.0f);
            return t * t * (3 - 2 * t);
        }

        struct Spot
        {
            float x = 0, y = 0, d = 0, red = 0; // the middle and the larger side in widths and heights of the face (d: widths)
            RedEye eye;
            bool tighter = false; // found only so
        };

        // Two spots that can be the eyes of one face: how badly they fit, the least is best. Nothing: they cannot be.
        std::optional<float> Misfit(Spot const& a, Spot const& b, float tall)
        {
            float const dx = std::abs(a.x - b.x), dy = std::abs(a.y - b.y) * tall;
            float const apart = std::hypot(dx, dy), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
            float const size = std::max(a.d, b.d) / std::min(a.d, b.d);
            if (apart < 0.22f || apart > 0.65f || dy > 0.6f * dx || size > 2.2f || mx < 0.18f || mx > 0.82f || my < 0.18f || my > 0.54f) return {};
            return std::abs(apart - 0.43f) + std::abs(my - 0.38f) + 0.2f * (size - 1) + 0.05f * (a.tighter + b.tighter);
        }

        // One alone, for the other can be shut, turned away or not red: only where an eye of an upright face is, and
        // no speck: a few red pixels in a tiny face can be anything.
        bool AloneFits(Spot const& s) { return s.eye.r >= 2.5f && std::min(std::hypot(s.x - 0.29f, s.y - 0.38f), std::hypot(s.x - 0.71f, s.y - 0.38f)) < 0.13f; }

        void EyesOf(uint8_t const* rgb, int32_t w, int32_t h, FaceBox const& f, std::vector<RedEye>& out)
        {
            float const fw = f.x1 - f.x0, fh = f.y1 - f.y0;
            if (!(fw >= 24) || !(fh >= 24)) return; // a pupil has no whole pixel there
            int32_t const x0 = int32_t(std::clamp(f.x0, 0.0f, float(w))), x1 = int32_t(std::clamp(f.x1, 0.0f, float(w)));
            int32_t const y0 = int32_t(std::clamp(f.y0, 0.0f, float(h))), y1 = int32_t(std::clamp(f.y1, 0.0f, float(h)));
            // A copy in which the face is some 300 pixels wide at most, each the mean of k x k: the grain of a large photo is no spot.
            int32_t const k = std::max(1, int32_t(fw / 300)), cw = (x1 - x0) / k, ch = (y1 - y0) / k;
            if (cw < 8 || ch < 8) return;
            std::vector<float> red(size_t(cw) * ch), light(red.size()); // `light`: of the red channel
            for (int32_t y = 0; y < ch; ++y)
                for (int32_t x = 0; x < cw; ++x)
                {
                    int32_t sum[3] = {};
                    for (int32_t j = 0; j < k; ++j)
                    {
                        uint8_t const* p = rgb + (size_t(y0 + y * k + j) * w + x0 + x * k) * 3;
                        for (int32_t i = 0; i < k * 3; ++i) sum[i % 3] += p[i];
                    }
                    float const n = 255.0f * k * k;
                    light[size_t(y) * cw + x] = sum[0] / n;
                    red[size_t(y) * cw + x] = RednessOf(sum[0] / n, sum[1] / n, sum[2] / n, kDark);
                }
            // The face's own redness: sunburn, candle light, a print gone red
            std::vector<float> skin;
            for (int32_t y = ch / 5; y < ch * 9 / 10; ++y)
                for (int32_t x = cw / 5; x < cw * 4 / 5; ++x) skin.push_back(red[size_t(y) * cw + x]);
            std::nth_element(skin.begin(), skin.begin() + ptrdiff_t(skin.size() / 2), skin.end());
            float const own = skin[skin.size() / 2], high = std::max(kLeastRed, own + kOverSkin);
            if (high > kMostRed) return;

            // The spots, in the upper part of the face: the mouth is below it
            int32_t const from = ch * 8 / 100, to = ch * 64 / 100;
            std::vector<uint8_t> seen;
            std::vector<Spot> spots;
            std::vector<int32_t> open;
            // Twice: with the second, higher one a pupil comes free from red skin that it runs into
            for (bool const tighter : {false, true})
            {
                float const least = tighter ? high + 0.1f : high;
                seen.assign(red.size(), 0);
                for (int32_t at = from * cw; at < to * cw; ++at)
                {
                    if (seen[size_t(at)] || red[size_t(at)] < least) continue;
                    int32_t l = cw, r = 0, t = ch, b = 0;
                    size_t count = 0;
                    float sum = 0, shine = 0;
                    open.assign(1, at);
                    seen[size_t(at)] = 1;
                    while (!open.empty())
                    {
                        int32_t const i = open.back(), x = i % cw, y = i / cw;
                        open.pop_back();
                        l = std::min(l, x), r = std::max(r, x + 1), t = std::min(t, y), b = std::max(b, y + 1);
                        ++count, sum += red[size_t(i)], shine += light[size_t(i)];
                        for (int32_t v = std::max(y - 1, 0); v <= std::min(y + 1, ch - 1); ++v)
                            for (int32_t u = std::max(x - 1, 0); u <= std::min(x + 1, cw - 1); ++u)
                                if (size_t const n = size_t(v) * cw + u; !seen[n] && red[n] >= least) seen[n] = 1, open.push_back(int32_t(n));
                    }
                    int32_t const bw = r - l, bh = b - t, side = std::max(bw, bh);
                    float const d = float(side) * k / fw;
                    if (side * k < 3 || d < 0.015f || d > 0.17f) continue;
                    if (float(std::min(bw, bh)) < (side <= 3 ? 0.3f : 0.5f) * side || float(count) < 0.42f * bw * bh) continue; // a line, a ring, a rag
                    // The iris around it is not red, or it is part of something larger; and it is not lighter, for the pupil throws the flash back.
                    // That tells it from a shadow on the skin, which is red too in a warm or faded photo.
                    float const mx = (l + r) / 2.0f, my = (t + b) / 2.0f, in = 0.7f * side + 0.5f, past = 1.1f * side + 1;
                    float const iris = 0.85f * side + 0.5f; // up to here it is iris, beyond the white of the eye, lighter than any pupil
                    int32_t around = 0, redAround = 0, near = 0;
                    float shineAround = 0;
                    for (int32_t y = std::max(0, int32_t(my - past)); y < std::min(ch, int32_t(my + past) + 1); ++y)
                        for (int32_t x = std::max(0, int32_t(mx - past)); x < std::min(cw, int32_t(mx + past) + 1); ++x)
                        {
                            float const away = std::hypot(x + 0.5f - mx, y + 0.5f - my);
                            if (away > past) continue;
                            if (away >= in) ++around, redAround += red[size_t(y) * cw + x] >= least;
                            if (away >= 0.55f * side && away <= iris) ++near, shineAround += light[size_t(y) * cw + x];
                        }
                    if (around == 0 || near == 0 || redAround * 6 > around) continue;
                    if (shine < kLeastShine * count || shine / count < kOverIris * shineAround / near || sum / count < least + kSure) continue;
                    Spot s;
                    s.eye = {x0 + mx * k, y0 + my * k, side * k / 2.0f, (own + high) / 2, high};
                    s.x = (s.eye.x - f.x0) / fw, s.y = (s.eye.y - f.y0) / fh, s.d = d, s.red = sum / count, s.tighter = tighter;
                    spots.push_back(s);
                }
            }

            Spot const *left = nullptr, *right = nullptr;
            float best = 0;
            for (size_t i = 0; i < spots.size(); ++i)
                for (size_t j = i + 1; j < spots.size(); ++j)
                    if (auto const m = Misfit(spots[i], spots[j], fh / fw); m && (!left || *m < best)) left = &spots[i], right = &spots[j], best = *m;
            if (left)
            {
                if (right->x < left->x) std::swap(left, right);
                out.push_back(left->eye), out.push_back(right->eye);
                return;
            }
            Spot const* alone = nullptr;
            for (Spot const& s : spots)
                if (AloneFits(s) && !s.tighter && (!alone || s.red > alone->red)) alone = &s;
            if (alone) out.push_back(alone->eye);
        }

        template <class T, class Back>
        void Fix(T* rgb, int32_t w, int32_t h, std::vector<RedEye> const& eyes, float white, Back const& back)
        {
            for (RedEye const& e : eyes)
            {
                // The red runs over the edge of the pupil, more so in a JPEG, whose colors are coarser than its light
                float const full = e.r * 1.2f + 0.5f, none = e.r * 1.6f + 1.5f;
                for (int32_t y = std::max(0, int32_t(std::floor(e.y - none))); y < std::min(h, int32_t(std::ceil(e.y + none))); ++y)
                    for (int32_t x = std::max(0, int32_t(std::floor(e.x - none))); x < std::min(w, int32_t(std::ceil(e.x + none))); ++x)
                    {
                        T* const p = rgb + (size_t(y) * w + x) * 3;
                        float const c[3] = {p[0] / white, p[1] / white, p[2] / white};
                        float const share = (1 - Smooth(full, none, std::hypot(x + 0.5f - e.x, y + 0.5f - e.y))) * Smooth(e.low, e.high, RednessOf(c[0], c[1], c[2], kDarkFix));
                        if (share <= 0) continue;
                        float const pupil = (c[1] + c[2]) / 2 * 0.85f; // the flash has made the other two a little lighter, too
                        for (int i = 0; i < 3; ++i) p[i] = back(c[i] + (pupil - c[i]) * share);
                    }
            }
        }
    }

    float RednessOf(float r, float g, float b, float dark) { return std::max(0.0f, (r - std::max(g, b)) / std::max(r, dark)); }

    std::vector<RedEye> RedEyesIn(uint8_t const* rgb, int32_t w, int32_t h, std::vector<FaceBox> const& faces)
    {
        std::vector<RedEye> out;
        for (FaceBox const& f : faces) EyesOf(rgb, w, h, f, out);
        return out;
    }

    bool FindRedEyes(FaceNet const& net, uint8_t const* rgb, int32_t w, int32_t h, std::vector<RedEye>& found, StopAsked const& stop)
    {
        found.clear();
        if (w <= 0 || h <= 0) return false;
        FacePhoto const photo = PhotoOf(rgb, w, h, size_t(w) * 3, 3, false);
        std::vector<FaceBox> faces;
        // The network knows faces of some 10 to 300 pixels: the photo at two sizes, the second for one that fills the picture
        for (double const side : {1600.0, 400.0})
        {
            FaceSearch how;
            how.enlarged = std::min(1.0, side / std::max(w, h));
            how.sure = 0.6f;
            how.stop = stop;
            std::vector<FaceBox> more;
            if (!net.Find(photo, how, more)) return false;
            faces.insert(faces.end(), more.begin(), more.end());
            if (how.enlarged * std::max(w, h) <= 400) break; // it was that small already
        }
        RemoveDoubles(faces);
        found = RedEyesIn(rgb, w, h, faces);
        return true;
    }

    void FixRedEyes(uint8_t* rgb, int32_t w, int32_t h, std::vector<RedEye> const& eyes)
    {
        Fix(rgb, w, h, eyes, 255.0f, [](float v) { return uint8_t(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f)); });
    }

    void FixRedEyes(float* rgb, int32_t w, int32_t h, std::vector<RedEye> const& eyes)
    {
        Fix(rgb, w, h, eyes, 1.0f, [](float v) { return v; });
    }

    std::string RedEyeJson(size_t fixed) { return "{\"fixed\": " + std::to_string(fixed) + "}"; }

    bool RedEyeOn(JsonValue const* options)
    {
        JsonValue const* const v = options ? options->Find("red_eye") : nullptr;
        return v && v->type == JsonValue::Type::Object;
    }
}
