#include "TouchView.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    namespace
    {
        constexpr double kFarthest = 4194304;  // of a point, in quarters of a pixel, and of a radius: TouchUp.cpp holds them to this
        constexpr uint64_t kSecondFinger = 400; // ms: the first of two fingers that zoom, not a stroke
    }

    ViewPoint PhotoAt(ViewPlace const& p, ViewPoint s) { return {p.region.x + (s.x - p.view.ox) / p.Across(), p.region.y + (s.y - p.view.oy) / p.Down()}; }

    ViewPoint ScreenAt(ViewPlace const& p, ViewPoint q) { return {(q.x - p.region.x) * p.Across() + p.view.ox, (q.y - p.region.y) * p.Down() + p.view.oy}; }

    TouchPoint TouchPointAt(ViewPlace const& p, ViewPoint screen)
    {
        auto const quarters = [](double v) { return int32_t(std::clamp(std::floor(4 * v + 0.5), -kFarthest, kFarthest)); };
        ViewPoint const q = PhotoAt(p, screen);
        return {quarters(q.x), quarters(q.y)};
    }

    int32_t RadiusFor(ViewPlace const& p, double size, double scale)
    {
        double const r = std::floor(64 * (size / 2 * scale) / std::sqrt(p.Across() * p.Down()) + 0.5);
        return int32_t(std::clamp(std::max(r, std::ceil(32 * p.inputPixel)), 1.0, kFarthest));
    }

    RingSize RingFor(ViewPlace const& p, int32_t radius, int32_t feather)
    {
        double const r = radius / 64.0, inner = r * (1 - std::clamp(feather, 0, 100) / 100.0);
        return {r * p.Across(), r * p.Down(), inner * p.Across(), inner * p.Down()};
    }

    bool Reaches(ViewPlace const& p, ViewPoint s, RingSize const& ring)
    {
        double const right = p.view.ox + p.view.imageW * p.view.zoom, bottom = p.view.oy + p.view.imageH * p.view.zoom;
        double const dx = std::max({p.view.ox - s.x, s.x - right, 0.0}), dy = std::max({p.view.oy - s.y, s.y - bottom, 0.0});
        if (dx == 0 && dy == 0) return true;
        if (ring.x <= 0 || ring.y <= 0) return false;
        return (dx / ring.x) * (dx / ring.x) + (dy / ring.y) * (dy / ring.y) < 1;
    }

    bool KeepsPoint(ViewPlace const& from, ViewPlace const& to, ViewPoint s)
    {
        ViewPoint const there = ScreenAt(to, PhotoAt(from, s));
        return std::abs(there.x - s.x) <= 1 && std::abs(there.y - s.y) <= 1;
    }

    int32_t StepSize(int32_t size, int32_t by)
    {
        double const s = std::clamp(size, kLeastSize, kMostSize);
        int32_t next = int32_t(s);
        if (by > 0) next = std::max(next + 1, int32_t(std::floor(s * 1.1 + 0.5)));
        if (by < 0) next = std::min(next - 1, int32_t(std::floor(s / 1.1 + 0.5)));
        return std::clamp(next, kLeastSize, kMostSize);
    }

    int32_t StepFeather(int32_t feather, int32_t by) { return std::clamp(feather + 10 * by, 0, 100); }

    // The square of the slider's place: 60, the size at the start, is a little over a third of the way.
    double SizeToSlider(int32_t size) { return 100 * std::sqrt((std::clamp(size, kLeastSize, kMostSize) - double(kLeastSize)) / (kMostSize - kLeastSize)); }

    int32_t SliderToSize(double slider)
    {
        double const at = std::clamp(slider, 0.0, 100.0) / 100;
        return kLeastSize + int32_t(std::floor((kMostSize - kLeastSize) * at * at + 0.5));
    }

    // ---- ToolGesture -------------------------------------------------------------------------------------------

    ToolGesture::Answer ToolGesture::Stop(Do how)
    {
        m_drawing = false;
        return {m_tap ? Do::Drop : how}; // nothing is filled
    }

    ToolGesture::Answer ToolGesture::Pressed(PointerNow const& p, ViewTool tool, bool panKey, bool reaches)
    {
        using Kind = PointerNow::Kind;
        if (m_held && p.kind == Kind::Touch) return {};
        m_held = false;
        if (m_drawing)
        {
            if (m_kind == Kind::Touch && p.kind == Kind::Touch && p.id != m_id)
                return {Stop(p.ms - m_since < kSecondFinger ? Do::Drop : Do::End).first, Do::Viewer};
            if (m_kind != Kind::Touch || p.kind != Kind::Pen) return {}; // a palm beside the pen, another button
            m_drawing = false;                                          // the pen after the hand that holds it
            return {Do::Drop, Pressed(p, tool, panKey, reaches).first};
        }
        if (p.middle || (panKey && p.left)) return {Do::Pan};
        if (tool == ViewTool::Move || !p.left) return {Do::Viewer};
        if (tool == ViewTool::Pick || (p.ctrl && TakesColor(tool))) return {Do::Pick};
        if (!reaches) return {};
        m_tap = tool == ViewTool::Fill;
        m_id = p.id;
        m_kind = p.kind;
        if (m_tap && p.kind != Kind::Touch)
        {
            m_held = p.kind == Kind::Pen;
            return {Do::Fill};
        }
        m_drawing = true; // a finger may be the first of two that zoom: it fills when it goes up
        m_since = p.ms;
        return {m_tap ? Do::Nothing : Do::Begin};
    }

    // The window tells of a second mouse button, and of the first one's release while the second is down, only as moves.
    ToolGesture::Answer ToolGesture::Moved(PointerNow const& p)
    {
        if (p.id == m_id && !p.left) m_held = false;
        if (!m_drawing) return {Do::Viewer};
        if (p.id != m_id) return {};
        return !p.left ? Stop(Do::End) : m_tap ? Answer{} : Answer{Do::Point};
    }

    ToolGesture::Answer ToolGesture::Released(PointerNow const& p)
    {
        if (p.id == m_id) m_held = false;
        if (!m_drawing) return {Do::Viewer};
        if (p.id != m_id) return {};
        m_drawing = false;
        if (m_tap) return {Do::Fill};
        return {Do::Point, Do::End};
    }

    ToolGesture::Answer ToolGesture::Canceled(uint32_t id)
    {
        if (id == m_id) m_held = false;
        if (!m_drawing) return {Do::Viewer};
        if (id != m_id) return {};
        return Stop(m_kind == PointerNow::Kind::Touch ? Do::Drop : Do::End);
    }

    ToolGesture::Answer ToolGesture::CaptureLost(uint32_t id)
    {
        if (id == m_id) m_held = false;
        if (!m_drawing) return {Do::Viewer};
        return id == m_id ? Stop(Do::End) : Answer{};
    }

    ToolGesture::Answer ToolGesture::Escape() { return m_drawing ? Stop(Do::Drop) : Answer{Do::Viewer}; }

    ToolGesture::Answer ToolGesture::Leave() { return m_drawing ? Stop(Do::End) : Answer{}; }
}
