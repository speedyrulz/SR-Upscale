#include "RedrawVeil.h"

#include <algorithm>
#include <new>
#include <utility>

namespace srup_app
{
    namespace
    {
        void Join(SourceRect& all, SourceRect const& r)
        {
            if (r.w <= 0 || r.h <= 0) return;
            if (all.w <= 0 || all.h <= 0)
            {
                all = r;
                return;
            }
            double const x = std::min(all.x, r.x), y = std::min(all.y, r.y);
            all = {x, y, std::max(all.x + all.w, r.x + r.w) - x, std::max(all.y + all.h, r.y + r.h) - y};
        }

        // Where a picture changes when these pixels of a mask do: one farther, because a finer one goes over smoothly from pixel to pixel.
        SourceRect Reach(TouchPlace const& at, PixelRect const& r)
        {
            if (r.w <= 0 || r.h <= 0) return {};
            int32_t const x0 = std::max(r.x - 1, 0), x1 = std::min(r.x + r.w + 1, static_cast<int32_t>(at.input.w));
            int32_t const y0 = std::max(r.y - 1, 0), y1 = std::min(r.y + r.h + 1, static_cast<int32_t>(at.input.h));
            return PhotoRect(at, {x0, y0, x1 - x0, y1 - y0});
        }

        SourceRect AreaOf(TouchDrawn const& d)
        {
            SourceRect all;
            for (TouchDrawn::Block const& b : d.Blocks()) Join(all, Reach(d.Place(), b.at));
            return all;
        }

        bool Touches(TouchDrawn const& d, TouchPlace const& at, PixelRect const& r) { return !d.Blocks(PixelsOf(at, r, d.Place())).empty(); }
    }

    std::vector<RedrawVeil::Mask> RedrawVeil::Draw(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        std::vector<Mask> out;
        for (size_t i = 0; i < actions.size(); ++i)
        {
            if (actions[i]->tool != TouchTool::Redraw) continue;
            if (stop && stop()) return out;
            TouchAction shape = *actions[i];
            shape.tool = TouchTool::Brush;
            shape.a = shape.b = 0;
            shape.strength = 100;
            std::vector<TouchActionPtr> list{MakeAction(std::move(shape))};
            for (size_t j = i + 1; j < actions.size(); ++j)
                if (actions[j]->tool == TouchTool::Eraser) list.push_back(actions[j]);
            TouchLayers layers;
            layers.Set(list, place, stop);
            out.push_back({actions[i]->hash, layers.Now()});
        }
        return out;
    }

    void RedrawVeil::Clear()
    {
        bool const original = m_original;
        uint64_t const strokes = m_strokes;
        *this = {};
        m_original = original;
        m_strokes = strokes;
    }

    RedrawVeil::Changed RedrawVeil::Original(bool shown)
    {
        Changed all;
        if (std::exchange(m_original, shown) != shown)
            for (Mask const& m : m_masks) Join(all, AreaOf(m.drawn));
        return all;
    }

    RedrawVeil::Changed RedrawVeil::Now(std::vector<Mask> masks, uint64_t strokes)
    {
        Changed all;
        for (Mask const& m : m_masks) Join(all, AreaOf(m.drawn));
        for (Mask const& m : masks) Join(all, AreaOf(m.drawn));
        auto const has = [&](Finished const& f) { return f.number <= strokes; };
        for (Finished const& f : m_finished)
            if (has(f)) Join(all, AreaOf(f.drawn));
        std::erase_if(m_finished, has);
        m_masks = std::move(masks);
        return all;
    }

    RedrawVeil::Changed RedrawVeil::Laid(std::vector<uint64_t> strokes)
    {
        Changed all;
        auto const in = [](std::vector<uint64_t> const& list, uint64_t v) { return std::find(list.begin(), list.end(), v) != list.end(); };
        for (Mask const& m : m_masks)
            if (in(m_laid, m.stroke) != in(strokes, m.stroke)) Join(all, AreaOf(m.drawn));
        m_laid = std::move(strokes);
        return all;
    }

    RedrawVeil::Changed RedrawVeil::Stroke(TouchDrawn drawn, TouchTool tool, PixelRect const& changed)
    {
        // At another place (the view has moved) all of it is another, and what was drawn at the old one goes.
        bool const part = changed.w > 0 && changed.h > 0 && (m_stroke.Place() == drawn.Place() || m_stroke.Blocks().empty());
        Changed all = part ? Reach(drawn.Place(), changed) : AreaOf(m_stroke);
        if (!part) Join(all, AreaOf(drawn));
        m_stroke = std::move(drawn);
        m_tool = tool;
        m_drawing = true;
        return all;
    }

    RedrawVeil::Changed RedrawVeil::Everything() const
    {
        Changed all = AreaOf(m_stroke);
        for (Mask const& m : m_masks) Join(all, AreaOf(m.drawn));
        for (Finished const& f : m_finished) Join(all, AreaOf(f.drawn));
        return all;
    }

    uint64_t RedrawVeil::StrokeEnds()
    {
        if (!m_drawing) return m_strokes;
        m_finished.push_back({m_stroke, m_tool, m_strokes + 1});
        m_stroke = TouchDrawn();
        m_drawing = false;
        return ++m_strokes;
    }

    RedrawVeil::Changed RedrawVeil::StrokeDropped()
    {
        Changed const all = AreaOf(m_stroke);
        m_stroke = TouchDrawn();
        m_drawing = false;
        return all;
    }

    bool RedrawVeil::Shown(Mask const& mask, ViewLayer layer) const
    {
        if (layer == ViewLayer::Before) return !m_original;
        return std::find(m_laid.begin(), m_laid.end(), mask.stroke) == m_laid.end();
    }

    bool RedrawVeil::Lies(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const
    {
        for (Mask const& m : m_masks)
            if (Shown(m, layer) && Touches(m.drawn, at, r)) return true;
        for (Finished const& f : m_finished)
            if (f.tool == TouchTool::Redraw && Touches(f.drawn, at, r)) return true;
        return m_drawing && m_tool == TouchTool::Redraw && Touches(m_stroke, at, r);
    }

    // How white each pixel becomes. Where strokes overlap the whitest counts; an Eraser takes away what was there before it.
    bool RedrawVeil::White(ViewLayer layer, TouchPlace const& at, PixelRect const& r, std::vector<float>& out) const
    {
        size_t const n = static_cast<size_t>(r.w) * r.h;
        TouchSample sample;
        out.clear();
        auto const lay = [&](TouchDrawn const& d, float most) {
            if (!SampleTouch(d, at, r, sample) || sample.color.empty()) return;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) out[i] = std::max(out[i], most * sample.color[i * 3 + 2]);
        };
        auto const take = [&](TouchDrawn const& d) {
            if (out.empty() || !SampleTouch(d, at, r, sample) || sample.color.empty()) return;
            for (size_t i = 0; i < n; ++i) out[i] *= 1 - sample.color[i * 3 + 2];
        };
        for (Mask const& m : m_masks)
            if (Shown(m, layer)) lay(m.drawn, kFaint);
        for (Finished const& f : m_finished) f.tool == TouchTool::Redraw ? lay(f.drawn, kFaint) : take(f.drawn);
        if (m_drawing) m_tool == TouchTool::Redraw ? lay(m_stroke, kPainting) : take(m_stroke);
        return !out.empty();
    }

    bool RedrawVeil::Paint(ViewLayer layer, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride) const
    {
        if (!from.px || !to || r.w <= 0 || r.h <= 0 || !Lies(layer, at, r)) return false;
        std::vector<float> white;
        try
        {
            if (!White(layer, at, r, white)) return false;
        }
        catch (std::bad_alloc const&) // shown without them
        {
            return false;
        }
        for (int32_t y = 0; y < r.h; ++y)
        {
            uint8_t const* p = from.px + static_cast<size_t>(y) * from.stride;
            uint8_t* q = to + static_cast<size_t>(y) * stride;
            float const* w = white.data() + static_cast<size_t>(y) * r.w;
            for (int32_t x = 0; x < r.w; ++x, p += 4, q += 4)
            {
                int32_t const share = static_cast<int32_t>(w[x] * 256 + 0.5f), alpha = p[3]; // premultiplied: white is as much as the alpha
                for (int c = 0; c < 3; ++c) q[c] = static_cast<uint8_t>(p[c] + (((alpha - p[c]) * share + 128) >> 8));
                q[3] = p[3];
            }
        }
        return true;
    }
}
