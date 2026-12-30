#include "touch_move.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <emmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "cielab.h"

#define SRUP_LANES 4
#include "touch_lanes.inl"

namespace srup {

namespace {

constexpr int kSteps = kTouchSteps, kAroundSteps = kTouchAroundSteps;
constexpr int kBackSteps = 1664;                      // the way back begins past white, for with Highlights below 0 even that has become darker
constexpr float kHighlights = 1.3f, kShadows = 1.5f;  // as touch_tones_apply has them
static_assert(kTouchLights == TouchGamut::kLights && kTouchHues == TouchGamut::kHues);

float lightness(float y) { return 116.0f * lab_f(y) - 16.0f; }
float light_of(float l) { return lab_finv((l + 16.0f) / 116.0f); }
float fade(float x, float width) {
    const float u = std::clamp(x / width, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

template <typename F>
std::vector<TouchStep> table(int steps, F&& at) {  // at(i, v, w)
    std::vector<TouchStep> t(static_cast<size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) at(i, t[i].v, t[i].w);
    for (int i = 0; i < steps; ++i) t[i].dv = t[i + 1].v - t[i].v, t[i].dw = t[i + 1].w - t[i].w;
    t[steps].dv = t[steps].dw = 0;
    return t;
}

}  // namespace

float touch_steep(const TouchCurve& curve, float light, float& l) {
    l = curve(lightness(light));
    return light_of(l);
}

int touch_four(const TouchWork& t, float* rgb, const float* plain, const float* const around[4], int w) { return row(t, rgb, plain, around, w); }

TouchPosition::TouchPosition(const TouchMeasure& m, const TouchSliders& s, std::shared_ptr<const TouchSurroundings> around)
    : tones_(s.tones), curve_(m, s.tones), around_(s.tones.local() ? std::move(around) : nullptr), w_(m.w), h_(m.h) {
    const TouchCurve& curve = curve_;
    curved_ = !curve.same();
    if (curved_ || around_) there_ = table(kSteps, [&](int i, float& light, float& l) {
        const float root = static_cast<float>(i) / kSteps;
        l = curve(lightness(root * root));
        light = curved_ ? light_of(l) : root * root;
    });
    if (curved_)  // Brightness above 0 leaves black straight up: no table follows that
        for (int i = 0; i < kSteps; ++i) {
            const float root = (i + 0.5f) / kSteps, l = curve(lightness(root * root)), between = there_[i].v + 0.5f * there_[i].dv;
            if (std::fabs(l - lightness(between)) < 0.1f && std::fabs(l - there_[i].w - 0.5f * there_[i].dw) < 0.1f) continue;
            if (steep_to_ == 0) steep_from_ = static_cast<float>(i);
            steep_to_ = static_cast<float>(i + 1);
        }
    if (curved_) {
        // Back along the curve, whatever it is: it rises. And how much farther apart two pixels are there than here.
        constexpr int kFine = 4096;
        std::vector<float> l(kFine + 1);
        for (int i = 0; i <= kFine; ++i) l[i] = curve(100.0f * i / kFine);
        int k = 0;
        std::vector<float> root(kBackSteps + 1);
        for (int i = 0; i <= kBackSteps; ++i) {
            const float r = static_cast<float>(i) / kSteps, want = lightness(r * r);
            while (k < kFine && l[k + 1] < want) ++k;
            const float share = k == kFine ? 0.0f : std::clamp((want - l[k]) / std::max(l[k + 1] - l[k], 1e-6f), 0.0f, 1.0f);
            root[i] = std::sqrt(std::max(light_of(100.0f * (k + share) / kFine), 0.0f));
        }
        back_ = table(kBackSteps, [&](int i, float& light, float& apart) {
            const int a = std::max(i - 1, 0), b = std::min(i + 1, kBackSteps);
            light = root[i] * root[i];
            apart = (root[b] - root[a]) * kSteps / static_cast<float>(b - a);
            if (i < 32 && root[0] > 0.02f) apart = 1e3f;  // all below that is black now
        });
    }
    if (around_) gain_ = table(kAroundSteps, [&](int i, float& gain, float& none) {
        const float l = 100.0f * i / kAroundSteps;
        gain = std::exp2(kHighlights * tones_.highlights / 100.0f * fade(l - 50.0f, 40.0f) + kShadows * tones_.shadows / 100.0f * fade(60.0f - l, 50.0f));
        none = 0;
    });
    to_a_ = (3.0f * s.warmth + 20.0f * s.tint) / 100.0f, to_b_ = 20.0f * s.warmth / 100.0f;
    tinted_ = s.warmth != 0.0f || s.tint != 0.0f;
    chroma_ = TouchChroma(s.saturation, s.vibrance);
    scaled_ = !chroma_.same();
    if (scaled_) TouchGamut::get();  // here, not in the middle of a picture
    across_ = static_cast<double>(m.width) / m.cell, down_ = static_cast<double>(m.height) / m.cell;
}

TouchMove::TouchMove(const TouchPosition* was, const TouchPosition* now, bool laid) : was_(was), now_(now), laid_(laid) {
    const auto tones = [](const TouchPosition* p) { return p ? p->tones_ : TouchTones(); };
    const TouchTones a = tones(was), b = tones(now);
    tones_ = a.auto_levels != b.auto_levels || a.brightness != b.brightness || a.contrast != b.contrast || a.highlights != b.highlights || a.shadows != b.shadows;
    // Warmth and Tint come after Saturation and Vibrance, and these after the tones: what stays before all that is another need not be touched.
    pale_ = was && was->scaled_, strong_ = now && now->scaled_;
    scales_ = (pale_ || strong_) && !(!tones_ && pale_ && strong_ && was->chroma_.gain == now->chroma_.gain && was->chroma_.more == now->chroma_.more &&
                                      was->chroma_.less == now->chroma_.less);
    undo_ = was && was->tinted_, lay_ = now && now->tinted_;
    if (!tones_ && !scales_ && undo_ && lay_ && was->to_a_ == now->to_a_ && was->to_b_ == now->to_b_) undo_ = lay_ = false;
}

TouchEnd TouchMove::end(const TouchPosition* p) {
    TouchEnd e;
    if (!p) return e;
    const auto table = [](const std::vector<TouchStep>& t) { return TouchEnd::Table{t.data(), t.empty() ? 0.0f : static_cast<float>(t.size() - 1)}; };
    e.curved = p->curved_, e.there = table(p->there_), e.back = table(p->back_), e.gain = table(p->gain_);
    e.steep_from = p->steep_from_, e.steep_to = p->steep_to_, e.curve = &p->curve_;
    e.to_a = p->to_a_, e.to_b = p->to_b_;
    e.more_of_all = p->chroma_.gain, e.more = p->chroma_.more, e.less = p->chroma_.less;
    return e;
}

TouchNumbers TouchMove::numbers() const {
    TouchNumbers n;
    const auto end_of = [](const TouchPosition* p, float* to) {
        to[0] = to[20] = 1;  // the curve's power, and the gain of all colors
        if (!p) return;
        const TouchCurve& c = p->curve_;
        const auto flag = [](bool b) { return b ? 1.0f : 0.0f; };
        const float all[24] = {c.power_, c.contrast_, flag(c.levels_), flag(p->curved_), c.lo_, c.mid_, c.hi_, c.at_lo_, c.to_lo_, c.to_mid_, c.to_hi_, c.at_mid_, c.at_hi_,
                               kHighlights * p->tones_.highlights / 100.0f, kShadows * p->tones_.shadows / 100.0f, flag(p->tones_.local()), p->to_a_, p->to_b_, 0, 0,
                               p->chroma_.gain, p->chroma_.more, p->chroma_.less, 0};
        std::copy(std::begin(all), std::end(all), to);
    };
    end_of(was_, n.was), end_of(now_, n.now);
    const bool steps[] = {laid_, tones_, undo_, lay_, was_ && was_->scaled_, now_ && now_->scaled_, scales_};
    for (int i = 0; i < 7; ++i) n.steps[i] = steps[i] ? 1.0f : 0.0f;
    if (was_ && was_->curved_) n.back = was_->back_.data(), n.back_count = static_cast<int>(was_->back_.size());
    return n;
}

bool TouchMove::eight() {
#ifdef _WIN32
    static const bool can = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
#else
    static const bool can = __builtin_cpu_supports("avx2") != 0;
#endif
    return can;
}

// The two numbers of the surroundings along the rows of a picture: linear between the middles of the cells, beyond the outer ones as there.
struct TouchMove::Around {
    const TouchPosition* of = nullptr;  // nullptr: none
    int w = 0, first = 0, last = 0;     // the columns of cells that count
    std::vector<int> column;
    std::vector<float> part, line, a, b;

    Around(const TouchPosition* p, const TouchArea& at, int width) : w(width) {
        if (!p || !p->around_) return;
        of = p;
        const size_t n = static_cast<size_t>(w) + 3;  // whole fours
        column.resize(n), part.resize(n), a.resize(n), b.resize(n);
        for (int x = 0; x < w; ++x) place((at.x + (x + 0.5) * at.w / w) * p->across_ - 0.5, p->w_, column[x], part[x]);
        first = column[0], last = std::min(column[w - 1] + 1, p->w_ - 1);
        line.resize(2 * (static_cast<size_t>(last - first) + 2));
    }
    static void place(double at, int cells, int& i, float& part) {
        const double held = std::clamp(at, 0.0, cells - 1.0);
        i = static_cast<int>(held), part = static_cast<float>(held - i);
    }
    void row(double y) {
        if (!of) return;
        int j;
        float t;
        place(y * of->down_ - 0.5, of->h_, j, t);
        const size_t up = static_cast<size_t>(j) * of->w_, down = static_cast<size_t>(std::min(j + 1, of->h_ - 1)) * of->w_;
        const float *sa = of->around_->a.data(), *sb = of->around_->b.data();
        for (int i = first; i <= last; ++i) {
            float* to = &line[2 * static_cast<size_t>(i - first)];
            to[0] = sa[up + i] + t * (sa[down + i] - sa[up + i]);
            to[1] = sb[up + i] + t * (sb[down + i] - sb[up + i]);
        }
        const size_t end = 2 * static_cast<size_t>(last - first);
        line[end + 2] = line[end], line[end + 3] = line[end + 1];
        for (int x = 0; x < w; ++x) {
            const float* p = &line[2 * static_cast<size_t>(column[x] - first)];
            a[x] = p[0] + part[x] * (p[2] - p[0]);
            b[x] = p[1] + part[x] * (p[3] - p[1]);
        }
    }
};

void TouchMove::apply(float* rgb, int stride, int w, int h, const TouchArea& at, const float* plain, bool eight) const {
    if (nothing() || w <= 0 || h <= 0) return;
    // What is taken from the picture without sliders gets all of them, also those that are the same before and after.
    const bool needed = tones_ || plain;
    const bool pale = pale_ && (scales_ || plain), strong = strong_ && (scales_ || plain);
    Around was(needed ? was_ : nullptr, at, w), now(needed ? now_ : nullptr, at, w);
    TouchWork work{end(was_), end(now_), laid_, tones_, undo_, lay_, pale, strong, pale || strong ? TouchGamut::get().table() : nullptr};
    std::copy(std::begin(kLab.minv), std::end(kLab.minv), work.from_xyz);
    for (int y = 0; y < h; ++y) {
        const double middle = at.y + (y + 0.5) * at.h / h;
        was.row(middle), now.row(middle);
        float* p = rgb + static_cast<size_t>(y) * (stride ? stride : w) * 3;
        const float* q = plain ? plain + static_cast<size_t>(y) * w * 3 : nullptr;
        int x = 0;
        const auto pixels = [&](decltype(touch_four)& some, float* to, const float* beside, int n) {
            const float* const around[4] = {was.of ? &was.a[x] : nullptr, was.of ? &was.b[x] : nullptr, now.of ? &now.a[x] : nullptr,
                                            now.of ? &now.b[x] : nullptr};
            return some(work, to, beside, around, n);
        };
        const auto at_x = [&](auto* from) { return from ? from + 3 * static_cast<size_t>(x) : nullptr; };
        if (eight) x += pixels(touch_eight, p, q, w);
        x += pixels(touch_four, at_x(p), at_x(q), w - x);
        if (x == w) continue;
        // the last ones, with black beside them
        float some[12] = {}, beside[12] = {};
        const size_t bytes = static_cast<size_t>(w - x) * 3 * sizeof(float);
        std::memcpy(some, p + 3 * static_cast<size_t>(x), bytes);
        if (q) std::memcpy(beside, q + 3 * static_cast<size_t>(x), bytes);
        pixels(touch_four, some, q ? beside : nullptr, 4);
        std::memcpy(p + 3 * static_cast<size_t>(x), some, bytes);
    }
}

}  // namespace srup
