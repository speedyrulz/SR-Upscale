#include "PhotoEdits.h"

#include "StrokeWishes.h"
#include "TileJoin.h"

#include <algorithm>
#include <climits>
#include <iterator>
#include <limits>
#include <new>

namespace srup_app
{
    namespace
    {
        float Cut(float v) { return std::clamp(v, 0.0f, 1.0f); }

        // Rec. 601 as LumaFromRgb has it. In double, whose rounding leaves a neutral pixel its value to the last bit.
        float Luma(float const* p) { return float(0.299 * Cut(p[0]) + 0.587 * Cut(p[1]) + 0.114 * Cut(p[2])); }

        // A row of float pixels as bytes of the file.
        void ToFile(float const* from, int32_t width, bool grey, uint8_t* to)
        {
            if (grey)
                for (int32_t x = 0; x < width; ++x) to[x] = ToByte(Luma(from + size_t(x) * 3));
            else
                for (size_t i = 0; i < size_t(width) * 3; ++i) to[i] = ToByte(from[i]);
        }
    }

    PhotoSource SourceOf(EngineApi const& api, EngineImage file, EngineImage input, UpscaleOptions const& o, PictureMeasures const& measures,
                         std::shared_ptr<std::vector<uint8_t> const> alpha)
    {
        PhotoSource s;
        if (file && file != input)
        {
            s.region = PlanInput({uint32_t(api.srup_image_width(file.get())), uint32_t(api.srup_image_height(file.get()))}, o, measures).region;
            s.automatic = o.resize.mode == ResizeMode::Auto;
            s.alpha = std::move(alpha);
        }
        s.file = std::move(file);
        s.input = std::move(input);
        return s;
    }

    // `values`: of `picture`, the file or the engine's input; T: with 8 or 16 bits.
    template <class T>
    static FloatImage FloatPhoto(EngineApi const& api, PhotoSource const& from, srup_image const* picture, T const* values)
    {
        constexpr float white = std::numeric_limits<T>::max();
        int32_t const w = api.srup_image_width(from.input.get()), h = api.srup_image_height(from.input.get());
        int32_t const fw = api.srup_image_width(picture), fh = api.srup_image_height(picture);
        bool const resized = picture != from.input.get();
        if (resized && !from.automatic) return ResizeRgbF(values, fw, fh, from.region, w, h);
        if (resized)
        {
            SourceRect const& r = from.region;
            uint8_t const* const alpha = from.alpha && from.alpha->size() == size_t(fw) * fh ? from.alpha->data() : nullptr;
            BoxResampler box(fw, fh, {int32_t(r.x), int32_t(r.y), int32_t(r.w), int32_t(r.h)}, w, h);
            ParallelFor(fh, [&](int32_t y0, int32_t y1) {
                std::vector<float> row(size_t(fw) * 3);
                for (int32_t y = y0; y < y1; ++y)
                {
                    T const* s = values + size_t(y) * fw * 3;
                    for (size_t i = 0; i < row.size(); ++i) row[i] = s[i] / white;
                    if (alpha) // over white
                        for (int32_t x = 0; x < fw; ++x)
                        {
                            uint8_t const a = alpha[size_t(y) * fw + x];
                            if (a == 255) continue;
                            for (int c = 0; c < 3; ++c) row[size_t(x) * 3 + c] = (row[size_t(x) * 3 + c] * a + (255 - a)) / 255.0f;
                        }
                    box.Row(y, row.data());
                }
            });
            return box.Take();
        }
        FloatImage out;
        out.w = w;
        out.h = h;
        out.px.resize(size_t(w) * h * 3);
        ParallelFor(h, [&](int32_t y0, int32_t y1) {
            for (size_t i = size_t(y0) * w * 3, end = size_t(y1) * w * 3; i < end; ++i) out.px[i] = values[i] / white;
        });
        return out;
    }

    FloatImage ReadPhoto(EngineApi const& api, PhotoSource const& from)
    {
        srup_image const* const picture = from.file ? from.file.get() : from.input.get();
        uint16_t const* deep = nullptr;
        if (api.srup_image_deep(picture))
        {
            EngineError const e = CaptureError(api, api.srup_image_rgb16(picture, &deep));
            if (e.status == SRUP_E_HOST_OUT_OF_MEMORY) throw std::bad_alloc(); // never the 8 bits instead: the result must not depend on it
        }
        return deep ? FloatPhoto(api, from, picture, deep) : FloatPhoto(api, from, picture, api.srup_image_rgb8(picture));
    }

    TouchPlace PlaceOf(EngineApi const& api, PhotoSource const& from)
    {
        auto const size = [&](EngineImage const& i) { return PixelSize{uint32_t(api.srup_image_width(i.get())), uint32_t(api.srup_image_height(i.get()))}; };
        PixelSize const input = size(from.input);
        if (from.file && from.file != from.input) return {from.region, size(from.file), input};
        return {{0, 0, double(input.w), double(input.h)}, input, input};
    }

    TouchDrawn WaitFor(std::shared_future<TouchDrawn> const& drawn, StopAsked const& stop)
    {
        if (!drawn.valid()) return {};
        while (drawn.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready)
            if (Stopped(stop)) return {};
        try
        {
            return drawn.get();
        }
        catch (std::future_error const&) // that thread has ended without it
        {
            return {};
        }
    }

    InputEdits InputEdits::WithoutColors() const
    {
        InputEdits out = *this;
        if (!touch) return out;
        TouchUp bare = touch->touch;
        std::erase_if(bare.actions, [](TouchActionPtr const& a) { return HasColor(a->tool); });
        out.touch = StateOf(std::move(bare), touch->edge);
        out.strokes = nullptr;
        out.drawn = {}; // that has them
        return out;
    }

    FloatImage EditedPhoto(EngineApi const& api, PhotoSource const& from, InputEdits const& edits, EngineError& error, TouchedPicture* touched, StopAsked const& stop)
    {
        error = {};
        if (touched) *touched = {};
        auto const stopped = [&] {
            if (Stopped(stop)) error.status = SRUP_CANCELLED;
            return !error.Ok();
        };
        EngineImage const drawn = edits.paint ? edits.paint->drawn : nullptr;
        TouchUp const* const touch = edits.touch ? &edits.touch->touch : nullptr;
        bool const after = touch && (touch->tones.After() || touch->HasLayers()); // steps that follow the pass
        std::shared_ptr<srup_touch_measure const> light;
        if (touch && touch->tones.Before() && !drawn) // before the photo's own buffer is there: it takes one of its own
        {
            light = edits.light->Of(api, *from.input, error);
            if (stopped()) return {};
        }
        TouchDrawn strokes;
        if (after && touch->HasLayers()) // before that buffer too: jobs that wait hold no pixels
        {
            strokes = WaitFor(edits.drawn, stop);
            if (TouchPlace const place = PlaceOf(api, from); edits.strokes && !stopped() && !(strokes.Place() == place))
                strokes = StrokeLayers().Set(touch->actions, place, true, edits.strokes, stop).result;
            if (stopped()) return {};
        }
        FloatImage photo = ReadPhoto(api, drawn ? PhotoSource{drawn, drawn} : from);
        if (!drawn)
        {
            ApplyToneStep({api.srup_tone_apply, edits.tones, edits.highlights, edits.shadows}, photo.px.data(), photo.w, photo.h, {});
            if (light) error = ApplyTouchTones(api, *light, touch->tones, photo.px.data(), photo.w, photo.h);
            if (stopped()) return {};
            if (edits.grey)
                ParallelFor(photo.h, [&](int32_t y0, int32_t y1) {
                    for (size_t i = size_t(y0) * photo.w * 3, end = size_t(y1) * photo.w * 3; i < end; i += 3)
                        photo.px[i] = photo.px[i + 1] = photo.px[i + 2] = (photo.px[i] + photo.px[i + 1] + photo.px[i + 2]) / 3.0f;
                });
            if (edits.paint)
            {
                AdapterFields const& p = *edits.paint;
                if (p.lighter) error.status = p.lighter->Apply(photo.px.data(), photo.w, photo.h, 0, 0, photo.w, photo.h);
                if (!error.Ok()) return {};
                error = CaptureError(api, api.srup_paint_apply(&p.info, p.planes.data(), p.width, p.height, &p.curve, photo.px.data(), photo.w, photo.h));
                if (!error.Ok()) return {};
            }
        }
        if (after)
        {
            TouchedPicture made;
            error = ApplyTouchColors(api, *touch, PlaceOf(api, from), edits.paint.get(), edits.strength, photo, made, stop, &strokes);
            if (!error.Ok()) return {};
            if (touched) *touched = std::move(made);
        }
        return photo;
    }

    namespace
    {
        std::vector<TouchActionPtr> NoColors(TouchStatePtr const& touch)
        {
            std::vector<TouchActionPtr> list;
            if (touch) std::copy_if(touch->touch.actions.begin(), touch->touch.actions.end(), std::back_inserter(list), [](TouchActionPtr const& a) { return !HasColor(a->tool); });
            // (With nothing lighter or darker there is nothing left for the Eraser.)
            if (std::none_of(list.begin(), list.end(), [](TouchActionPtr const& a) { return a->tool == TouchTool::Dodge || a->tool == TouchTool::Burn; }))
                std::erase_if(list, [](TouchActionPtr const& a) { return a->tool == TouchTool::Eraser; });
            return list;
        }
    }

    InputEdits WithoutColors(InputEdits const& edits)
    {
        InputEdits out = edits;
        out.strokes = nullptr, out.drawn = {};
        if (!edits.touch) return out;
        TouchUp touch = edits.touch->touch;
        touch.actions = NoColors(edits.touch);
        out.touch = StateOf(std::move(touch), edits.touch->edge);
        return out;
    }

    bool SameButForColors(TouchStatePtr const& a, TouchStatePtr const& b)
    {
        TouchKey const was = a ? a->key : TouchKey{}, is = b ? b->key : TouchKey{};
        if (was.tones != is.tones || was.colors != is.colors) return false;
        std::vector<TouchActionPtr> const p = NoColors(a), q = NoColors(b);
        return std::equal(p.begin(), p.end(), q.begin(), q.end(), [](TouchActionPtr const& s, TouchActionPtr const& t) { return s == t || s->hash == t->hash; });
    }

    // The photo with the colors of a pass on it, by the card: from its own pixels, or from what the steps before make of them. nullptr: the processor is to do it.
    static EngineImage PaintedByCard(EngineApi const& api, PhotoSource const& from, InputEdits const& edits, EngineError& error, StopAsked const& stop)
    {
        AdapterFields const& p = *edits.paint;
        srup_photo_paint paint{};
        api.srup_photo_paint_init(&paint);
        if (p.lighter && !(paint.lighter = p.lighter->Made())) return {};
        paint.gray = edits.grey, paint.info = &p.info, paint.fields = p.planes.data(), paint.field_w = p.width, paint.field_h = p.height, paint.curve = &p.curve;
        int32_t const w = api.srup_image_width(from.input.get()), h = api.srup_image_height(from.input.get());
        FloatImage photo;
        bool const before = (edits.tones && (edits.highlights > 0 || edits.shadows > 0)) || (edits.touch && edits.touch->touch.tones.Before());
        srup_image const* const picture = from.file ? from.file.get() : from.input.get();
        if (before || picture != from.input.get())
        {
            InputEdits first = edits;
            first.paint = nullptr, first.grey = false;
            photo = EditedPhoto(api, from, first, error, nullptr, stop);
            if (!error.Ok()) return {};
            paint.rgb = photo.px.data();
        }
        else if (api.srup_image_deep(picture))
        {
            EngineError const e = CaptureError(api, api.srup_image_rgb16(picture, &paint.rgb16));
            if (e.status == SRUP_E_HOST_OUT_OF_MEMORY) throw std::bad_alloc(); // as ReadPhoto
        }
        if (!paint.rgb && !paint.rgb16) paint.rgb8 = api.srup_image_rgb8(picture);
        srup_image* made = nullptr;
        if (!PaintOnCard(paint, w, h, made)) return {};
        EngineImage out(made, [destroy = api.srup_image_destroy](srup_image const* i) { destroy(const_cast<srup_image*>(i)); });
        if (Stopped(stop)) error.status = SRUP_CANCELLED;
        return error.Ok() ? out : EngineImage{};
    }

    EngineImage EditedInput(EngineApi const& api, PhotoSource const& from, InputEdits const& edits, EngineError& error, TouchedPicture* touched, StopAsked const& stop)
    {
        error = {};
        if (touched) *touched = {};
        bool const after = edits.touch && (edits.touch->touch.tones.After() || edits.touch->touch.HasLayers());
        if (edits.paint && edits.paint->drawn && !after) return edits.paint->drawn;
        if (!edits.Any()) return from.input;
        if (edits.paint && !edits.paint->drawn && !after)
        {
            EngineImage const made = PaintedByCard(api, from, edits, error, stop);
            if (made || !error.Ok()) return made;
        }
        // Strokes and fills alone: all beside them stays the input's own bytes, so that the tiles there need not be made again. Rounded from the
        // 16 bits of the file, many would be one step off.
        bool const local = after && !edits.touch->touch.tones.After() && !edits.touch->touch.tones.Before() && !edits.grey && !edits.paint &&
                           !(edits.tones && (edits.highlights > 0 || edits.shadows > 0));
        TouchedPicture own;
        if (local && !touched) touched = &own;
        FloatImage photo = EditedPhoto(api, from, edits, error, touched, stop);
        if (!error.Ok()) return {};
        auto const byte = [](float v) { return uint8_t(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f)); };
        std::vector<uint8_t> bytes(photo.px.size());
        if (local)
        {
            std::copy_n(api.srup_image_rgb8(from.input.get()), bytes.size(), bytes.data());
            for (TouchDrawn::Block const& b : touched->drawn.Blocks())
                for (int32_t y = 0; y < b.at.h; ++y)
                    for (int32_t x = 0; x < b.at.w; ++x)
                    {
                        size_t const k = size_t(y) * b.at.w + x, i = (size_t(b.at.y + y) * photo.w + b.at.x + x) * 3;
                        if (!(b.color && b.color[3 * k + 2] != 0) && !(b.light && b.light[k] != 0)) continue; // as srup_touch_colors_apply
                        for (int c = 0; c < 3; ++c) bytes[i + c] = byte(photo.px[i + c]);
                    }
        }
        else
            ParallelFor(photo.h, [&](int32_t y0, int32_t y1) {
                for (size_t i = size_t(y0) * photo.w * 3, end = size_t(y1) * photo.w * 3; i < end; ++i) bytes[i] = byte(photo.px[i]);
            });
        std::vector<float>().swap(photo.px);
        return EngineImageFromPixels(api, photo.w, photo.h, SRUP_FORMAT_RGB8, bytes.data(), size_t(photo.w) * 3, error);
    }

    BoxResampler::BoxResampler(int32_t width, int32_t height, CropBox box, int32_t outWidth, int32_t outHeight)
    {
        ClampBox(box, width, height);
        m_across = BoxTaps(width, box.left, box.width, outWidth);
        m_down = BoxTaps(height, box.top, box.height, outHeight);
        m_first = INT32_MAX;
        for (SideTaps const& t : m_down)
        {
            m_first = std::min(m_first, t.first);
            m_last = std::max(m_last, t.first + int32_t(t.weights.size()));
        }
        m_middle.w = outWidth;
        m_middle.h = std::max(0, m_last - m_first);
        m_middle.px.assign(size_t(m_middle.w) * m_middle.h * 3, 0.0f);
    }

    void BoxResampler::Row(int32_t y, float const* rgb)
    {
        if (y < m_first || y >= m_last) return;
        float* d = m_middle.Row(y - m_first);
        for (SideTaps const& t : m_across)
        {
            float const* s = rgb + size_t(t.first) * 3;
            float sum[3] = {0, 0, 0};
            for (float const k : t.weights)
                for (int c = 0; c < 3; ++c) sum[c] += k * *s++;
            for (int c = 0; c < 3; ++c) *d++ = sum[c];
        }
    }

    FloatImage BoxResampler::Take()
    {
        FloatImage out;
        out.w = m_middle.w;
        out.h = int32_t(m_down.size());
        out.px.assign(size_t(out.w) * out.h * 3, 0.0f);
        ParallelFor(out.h, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y)
            {
                float* d = out.Row(y);
                SideTaps const& t = m_down[size_t(y)];
                for (size_t k = 0; k < t.weights.size(); ++k)
                {
                    float const* s = m_middle.Row(t.first - m_first + int32_t(k));
                    for (size_t i = 0; i < size_t(out.w) * 3; ++i) d[i] += t.weights[k] * s[i];
                }
            }
        });
        m_middle = {};
        return out;
    }

    EngineError ComposeEdited(EngineJob const& job, PostOptions const& post, PixelSize size, bool grey, int32_t& width, int32_t& height,
                              std::vector<uint8_t>& pixels, srup_cancel* cancel)
    {
        int32_t const w = job.Grid().output_width, h = job.Grid().output_height;
        width = size.w ? int32_t(size.w) : w;
        height = size.h ? int32_t(size.h) : h;
        size_t const row = size_t(width) * (grey ? 1 : 3);
        pixels = {};
        if (width == w && height == h)
        {
            pixels.resize(row * height);
            return ComposeFloat(
                job, post, 0,
                [&](int32_t y0, int32_t y1, FloatImage const& image, int32_t top) {
                    for (int32_t y = y0; y < y1; ++y) ToFile(image.Row(y - top), w, grey, pixels.data() + size_t(y) * row);
                },
                cancel);
        }
        // What lies past white is cut before it is averaged: it must not make what is around it lighter.
        BoxResampler box(w, h, {0, 0, w, h}, width, height);
        EngineError const e = ComposeFloat(
            job, post, 0,
            [&](int32_t y0, int32_t y1, FloatImage const& image, int32_t top) {
                std::vector<float> line(size_t(w) * 3);
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* s = image.Row(y - top);
                    for (size_t i = 0; i < line.size(); ++i) line[i] = Cut(s[i]);
                    box.Row(y, line.data());
                }
            },
            cancel);
        if (!e.Ok()) return e;
        FloatImage const small = box.Take();
        pixels.resize(row * height);
        for (int32_t y = 0; y < height; ++y) ToFile(small.Row(y), width, grey, pixels.data() + size_t(y) * row);
        return e;
    }
}
