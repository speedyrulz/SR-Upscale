#include "TouchPicture.h"

#include <algorithm>
#include <cmath>
#include <iterator>

#include "Adapters.h"
#include "StrokeWishes.h"
#include "StrokesOnGrey.h"

namespace srup_app
{
    TouchStatePtr StateOf(TouchUp touch, MaskEdge const& edge)
    {
        if (touch.Empty()) return nullptr;
        auto s = std::make_shared<TouchState>();
        s->key = KeyOf(touch);
        s->wishes = WishKey(touch.actions);
        s->edge = edge;
        if (s->wishes && !edge.Automatic())
            for (uint64_t* const key : {&s->key.local, &s->wishes})
                for (float const v : {edge.grow, edge.feather}) *key = std::max<uint64_t>((*key ^ uint64_t(std::lround(v) + 1)) * 1099511628211ull, 1);
        s->text = s->key.Text();
        s->whole = TouchKey{s->key.tones, s->key.colors, 0}.Text();
        if (s->key.tones) s->tones = TouchKey{s->key.tones, 0, 0}.Text().substr(0, 16);
        s->touch = std::move(touch);
        return s;
    }

    bool SameTouch(TouchStatePtr const& a, TouchStatePtr const& b) { return a == b || (a && b && a->key == b->key); }
    bool SamePhoto(TouchStatePtr const& a, TouchStatePtr const& b) { return (a ? a->key.OfPhoto() : TouchKey{}) == (b ? b->key.OfPhoto() : TouchKey{}); }

    std::shared_ptr<srup_touch_measure const> PhotoLight::Of(EngineApi const& api, srup_image const& input, EngineError& error)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (m_measure) return m_measure;
        int32_t const w = api.srup_image_width(&input), h = api.srup_image_height(&input);
        uint8_t const* const bytes = api.srup_image_rgb8(&input);
        std::vector<float> rgb(size_t(w) * h * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = bytes[i] / 255.0f;
        Measure(api, rgb.data(), w, h, error);
        return m_measure;
    }

    std::shared_ptr<srup_touch_measure const> PhotoLight::Of(EngineApi const& api, float const* rgb, int32_t w, int32_t h, EngineError& error)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (!m_measure) Measure(api, rgb, w, h, error);
        return m_measure;
    }

    std::shared_ptr<srup_touch_measure const> PhotoLight::Made() const
    {
        std::unique_lock<std::mutex> guard(m_lock, std::try_to_lock);
        return guard ? m_measure : nullptr;
    }

    void PhotoLight::Measure(EngineApi const& api, float const* rgb, int32_t w, int32_t h, EngineError& error)
    {
        srup_touch_measure* made = nullptr;
        error = CaptureError(api, api.srup_touch_measure_create(rgb, w, h, &made));
        if (error.Ok()) m_measure = {made, [destroy = api.srup_touch_measure_destroy](srup_touch_measure const* m) { destroy(const_cast<srup_touch_measure*>(m)); }};
    }

    namespace
    {
        srup_touch_tones TonesOf(EngineApi const& api, ToneSliders const& tones)
        {
            srup_touch_tones t{};
            api.srup_touch_tones_init(&t);
            t.auto_levels = tones.autoLevels ? 1 : 0;
            t.brightness = float(tones.brightness);
            t.contrast = float(tones.contrast);
            t.highlights = float(tones.highlights);
            t.shadows = float(tones.shadows);
            return t;
        }
    }

    EngineError ApplyTouchTones(EngineApi const& api, srup_touch_measure const& light, ToneSliders const& tones, float* rgb, int32_t w, int32_t h, ImagePlace const& place)
    {
        srup_touch_tones t = TonesOf(api, tones);
        t.x = place.x;
        t.y = place.y;
        t.full_width = place.fullWidth;
        t.full_height = place.fullHeight;
        return CaptureError(api, api.srup_touch_tones_apply(&light, &t, rgb, w, h));
    }

    SliderPositionPtr PositionOf(EngineApi const& api, srup_touch_measure const& light, ToneSliders const& sliders, EngineError& error, bool rough, bool later, bool soon)
    {
        error = {};
        if (sliders == ToneSliders{}) return nullptr;
        srup_touch_tones const t = TonesOf(api, sliders);
        srup_touch_colors c{};
        api.srup_touch_colors_init(&c);
        c.warmth = float(sliders.warmth);
        c.tint = float(sliders.tint);
        c.saturation = float(sliders.saturation);
        c.vibrance = float(sliders.vibrance);
        auto position = std::make_shared<SliderPosition>();
        position->sliders = sliders;
        position->rough = (rough || soon) && (sliders.highlights != 0 || sliders.shadows != 0);
        srup_touch_position* made = nullptr;
        error = CaptureError(api, api.srup_touch_position_create(&light, &t, &c, (rough ? 1 : 0) | (later ? 2 : 0) | (soon ? 4 : 0), &made));
        if (!error.Ok()) return nullptr;
        position->ready = {made, [destroy = api.srup_touch_position_destroy](srup_touch_position const* p) { destroy(const_cast<srup_touch_position*>(p)); }};
        // (At rest: the thread that draws is not to wait for this one. "soon": it takes the rough surroundings, unless the others are there.)
        if (later && !rough && !soon && (sliders.highlights != 0 || sliders.shadows != 0))
        {
            EngineError none; // then there is only the one
            position->quick = PositionOf(api, light, sliders, none, false, true, true);
            if (position->quick) position->exact = std::make_shared<std::atomic<bool>>(false);
        }
        return position;
    }

    MoveSliders MoverOf(EngineApi const& api)
    {
        return [&api](srup_touch_position const* was, srup_touch_position const* now, bool laid, SourceRect const& at, float* rgb, int32_t w, int32_t h, float const* plain) {
            srup_touch_move_options o{};
            api.srup_touch_move_options_init(&o);
            o.laid = laid ? 1 : 0;
            o.x = at.x, o.y = at.y, o.w = at.w, o.h = at.h;
            o.plain = plain;
            return api.srup_touch_move(was, now, &o, rgb, w, h) == SRUP_OK;
        };
    }

    MoveNumbers NumbersOf(EngineApi const& api)
    {
        return [&api](srup_touch_position const* was, srup_touch_position const* now, bool laid, srup_touch_numbers& out) {
            out = {};
            out.size = sizeof(out);
            return api.srup_touch_move_numbers(was, now, laid ? 1 : 0, &out) == SRUP_OK;
        };
    }

    namespace
    {
        // The means of what the touch-up changed over the cells of the signal's planes, as far as a block of the photo reaches into them: of a*, of
        // b* and of the share of the signal's color that is gone. A cell may be larger than a pixel or smaller; each pixel counts with the part of
        // the cell it covers.
        struct Cells
        {
            int32_t x0 = 0, y0 = 0, w = 0, h = 0;
            std::vector<double> sums; // w x h x 3
        };

        // One side: `cells` of them over `pixels`.
        struct Side
        {
            int64_t cells, pixels;
            int32_t First(int32_t pixel) const { return int32_t(pixel * cells / pixels); }
            int32_t Last(int32_t pixel) const { return int32_t(((pixel + 1) * cells - 1) / pixels); }
            double Share(int32_t cell, int32_t pixel) const // in units of which a pixel has `cells` and a cell `pixels`
            {
                return double(std::min((cell + 1) * pixels, (pixel + 1) * cells) - std::max(cell * pixels, pixel * cells)) / double(pixels);
            }
        };

        struct Scratch
        {
            std::vector<float> before, after, kept, scaled, times;
            std::vector<double> line;
        };

        // `before` and `after`: L*, a*, b* of the block's pixels. `color`: its hints, or nullptr. `times`: how many times stronger Saturation and Vibrance
        // have made each; nullptr: 1. A pixel that neither the hints nor the sliders (`whole`) have changed does not count. The third sum is of how much
        // of its own color is gone: the weight, or below 0 where it has become more.
        Cells Changes(PixelRect const& r, Side const& across, Side const& down, float const* before, float const* after, float const* color, float const* times,
                      bool whole, std::vector<double>& line)
        {
            Cells c;
            c.x0 = across.First(r.x), c.y0 = down.First(r.y);
            c.w = across.Last(r.x + r.w - 1) + 1 - c.x0, c.h = down.Last(r.y + r.h - 1) + 1 - c.y0;
            c.sums.resize(size_t(c.w) * c.h * 3);
            line.resize(size_t(c.w) * 3);
            for (int32_t y = 0; y < r.h; ++y)
            {
                std::fill(line.begin(), line.end(), 0.0);
                for (int32_t x = 0; x < r.w; ++x)
                {
                    size_t const i = (size_t(y) * r.w + x) * 3;
                    float const weight = color ? color[i + 2] : 0.0f;
                    if (!whole && weight == 0) continue;
                    double const left = times ? (1.0 - weight) * times[i / 3] : 1.0 - weight, gone = times ? 1.0 - left : weight;
                    double const da = after[i + 1] - left * before[i + 1], db = after[i + 2] - left * before[i + 2];
                    for (int32_t k = across.First(r.x + x); k <= across.Last(r.x + x); ++k)
                    {
                        double const share = across.Share(k, r.x + x);
                        double* const to = &line[size_t(k - c.x0) * 3];
                        to[0] += share * da, to[1] += share * db, to[2] += share * gone;
                    }
                }
                for (int32_t k = down.First(r.y + y); k <= down.Last(r.y + y); ++k)
                {
                    double const share = down.Share(k, r.y + y);
                    double* const to = &c.sums[size_t(k - c.y0) * c.w * 3];
                    for (size_t i = 0; i < line.size(); ++i) to[i] += share * line[i];
                }
            }
            return c;
        }
    }

    EngineError ApplyTouchColors(EngineApi const& api, TouchUp const& touch, TouchPlace const& place, AdapterFields const* signal, double strength,
                                 FloatImage& photo, TouchedPicture& made, StopAsked const& stop, TouchDrawn const* there)
    {
        made = {};
        EngineError error;
        auto const stopped = [&] {
            if (Stopped(stop)) error.status = SRUP_CANCELLED;
            return !error.Ok();
        };
        if (there && !(there->Place() == place)) there = nullptr;
        bool const inside = signal && signal->strokes;
        TouchLayers layers;
        if (!there) layers.Set(inside ? StrokesOnGrey(touch.actions, place.photo, stop) : touch.actions, place, stop);
        if (stopped()) return error;
        TouchDrawn const drawn = there ? *there : layers.Now();
        made.drawn = drawn;
        if (inside) made.inside = TouchPaint(signal->strokes, &signal->strokes->actions);
        bool const hints = !inside && drawn.HasHints();
        bool const neutral = signal && MakesBlackAndWhite(signal->info); // its picture is gray, whatever is left in the pixels
        ToneSliders tones = touch.tones;
        if (neutral) tones.saturation = tones.vibrance = 0; // no color there to be made stronger or paler
        bool const whole = tones.After(), scales = tones.Scales();
        made.color = tones.Tints() || hints;
        made.strengthInside = signal && whole;
        // The strength is laid on as a hint without color that leaves so much of what is there. Not by srup_contrast_apply, which calculates on the
        // pixel as it can be shown: a blue past the ends would then leave a shadow of its own when it is made weaker.
        float const paler = made.strengthInside ? 1.0f - float(std::clamp(strength, 0.0, 1.0)) : 0.0f;
        std::vector<float> pale(paler > 0 ? size_t(kTouchBlock) * kTouchBlock * 3 : 0);
        for (size_t i = 2; i < pale.size(); i += 3) pale[i] = paler;

        int32_t const columns = (photo.w + kTouchBlock - 1) / kTouchBlock, rows = (photo.h + kTouchBlock - 1) / kTouchBlock;
        std::vector<TouchDrawn::Block> at(size_t(columns) * rows);
        for (TouchDrawn::Block b : drawn.Blocks())
        {
            if (inside) b.color = nullptr;
            at[size_t(b.at.y / kTouchBlock) * columns + b.at.x / kTouchBlock] = b;
        }
        bool const hold = signal && (whole || hints), share = signal && hints && !whole;
        Side const across{signal ? signal->width : 1, photo.w}, down{signal ? signal->height : 1, photo.h};
        std::vector<TouchHints::Block> packed(hints ? at.size() : 0);
        std::vector<Cells> changes(hold ? at.size() : 0);
        std::mutex lock; // of `error`
        ForEach<Scratch>(at.size(), [&](size_t i, Scratch& s) {
            TouchDrawn::Block const& b = at[i];
            if (!whole && !b.color && !b.light) return;
            int32_t const bx = int32_t(i % columns) * kTouchBlock, by = int32_t(i / columns) * kTouchBlock;
            PixelRect const r{bx, by, std::min(kTouchBlock, photo.w - bx), std::min(kTouchBlock, photo.h - by)};
            size_t const n = size_t(r.w) * r.h;
            float* const px = photo.Row(r.y) + size_t(r.x) * 3;
            bool const measured = hold && (whole || b.color);
            EngineError e;
            auto const call = [&](srup_status status) {
                if (status == SRUP_OK) return true;
                e = CaptureError(api, status);
                std::lock_guard<std::mutex> guard(lock);
                if (error.Ok()) error = e;
                return false;
            };
            srup_touch_colors lay{};
            api.srup_touch_colors_init(&lay);
            lay.stride = photo.w;
            if (!pale.empty())
            {
                lay.color = pale.data();
                if (!call(api.srup_touch_colors_apply(&lay, px, r.w, r.h))) return;
            }
            if (measured)
            {
                s.before.resize(n * 3);
                for (int32_t y = 0; y < r.h; ++y) std::copy_n(px + size_t(y) * photo.w * 3, size_t(r.w) * 3, &s.before[size_t(y) * r.w * 3]);
                if (scales) s.scaled = s.before;
                if (!call(api.srup_lab_from_rgb(s.before.data(), s.before.data(), n))) return;
            }
            // The colors to hold are the signal's planes with what was done here. Warmth and Tint add the same to the planes and to the pixels, but
            // Saturation and Vibrance multiply: so what they do to a pixel is done to the planes too. Else, where a pixel's color is not quite that
            // of the planes, the difference would be held as it was before, at -100 on a gray photo.
            if (measured && scales)
            {
                srup_touch_colors only{};
                api.srup_touch_colors_init(&only);
                only.saturation = float(tones.saturation);
                only.vibrance = float(tones.vibrance);
                if (!call(api.srup_touch_colors_apply(&only, s.scaled.data(), r.w, r.h)) || !call(api.srup_lab_from_rgb(s.scaled.data(), s.scaled.data(), n))) return;
                float const all = 1.0f + float(tones.saturation) / 100.0f; // of a gray pixel, which has no ratio; and at -100, where nothing is to be left
                s.times.resize(n);
                for (size_t k = 0; k < n; ++k)
                {
                    float const own = std::hypot(s.before[3 * k + 1], s.before[3 * k + 2]);
                    s.times[k] = own < 0.5f || all == 0 ? all : std::hypot(s.scaled[3 * k + 1], s.scaled[3 * k + 2]) / own;
                }
            }
            if (b.color)
            {
                if (share)
                {
                    s.kept.assign(n, 0.0f);
                    for (size_t k = 0; k < n; ++k)
                    {
                        float const* const c = b.color + 3 * k;
                        if (!(c[2] > 0)) continue;
                        float const left = neutral ? 0.0f : 1.0f - c[2]; // of the signal's color
                        float const a = left * s.before[3 * k + 1] + c[0], bb = left * s.before[3 * k + 2] + c[1], square = a * a + bb * bb;
                        s.kept[k] = square < 0.01f ? (neutral ? 0.0f : 1.0f) : std::clamp((c[0] * a + c[1] * bb) / square, -1.0f, 2.0f);
                    }
                }
                packed[i] = TouchHints::Pack(r, b.color, share ? s.kept.data() : nullptr);
            }
            lay.saturation = float(tones.saturation);
            lay.vibrance = float(tones.vibrance);
            lay.warmth = float(tones.warmth);
            lay.tint = float(tones.tint);
            lay.color = b.color;
            lay.light = b.light;
            if (!call(api.srup_touch_colors_apply(&lay, px, r.w, r.h)) || !measured) return;
            // as the engine will see it: colors that a pixel cannot show are not to be asked of the upscale either
            s.after.resize(n * 3);
            for (int32_t y = 0; y < r.h; ++y)
                std::transform(px + size_t(y) * photo.w * 3, px + (size_t(y) * photo.w + r.w) * 3, &s.after[size_t(y) * r.w * 3], [](float v) { return std::clamp(v, 0.0f, 1.0f); });
            if (!call(api.srup_lab_from_rgb(s.after.data(), s.after.data(), n))) return;
            changes[i] = Changes(r, across, down, s.before.data(), s.after.data(), b.color, scales ? s.times.data() : nullptr, whole, s.line);
        }, [&] {
            if (Stopped(stop)) return true;
            std::lock_guard<std::mutex> guard(lock);
            return !error.Ok();
        });
        if (stopped()) return error;

        if (hints)
        {
            std::erase_if(packed, [](TouchHints::Block const& b) { return b.weight.empty(); });
            made.hints = std::make_shared<TouchHints const>(place.input, std::move(packed));
        }
        if (hold)
        {
            // One block after the other, or the sums of cells that several reach into would differ from run to run.
            size_t const cells = size_t(signal->width) * signal->height;
            std::vector<double> sums(cells * 3);
            for (Cells const& c : changes)
                for (int32_t y = 0; y < c.h; ++y)
                {
                    double* const to = &sums[(size_t(c.y0 + y) * signal->width + c.x0) * 3];
                    for (size_t k = 0; k < size_t(c.w) * 3; ++k) to[k] += c.sums[size_t(y) * c.w * 3 + k];
                }
            double const own = neutral ? 0.0 : whole ? std::clamp(strength, 0.0, 1.0) : 1.0;
            auto held = std::make_shared<std::vector<float>>(cells * 2);
            for (size_t k = 0; k < cells; ++k)
                for (size_t c = 0; c < 2; ++c)
                    (*held)[c * cells + k] = float((1.0 - std::min(sums[3 * k + 2], 1.0)) * own * signal->planes[c * cells + k] + sums[3 * k + c]);
            made.held = std::move(held);
        }
        return error;
    }
}
