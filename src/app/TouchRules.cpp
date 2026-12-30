#include "TouchRules.h"

namespace srup_app
{
    TouchBlock WhyNotTouch(TouchSituation const& s)
    {
        if (s.oldColors) return TouchBlock::OldColors;
        if (s.simple) return TouchBlock::Simple;
        if (!s.item) return TouchBlock::NoPhoto;
        if (s.video) return TouchBlock::Video;
        if (s.viewOnly) return TouchBlock::ViewOnly;
        if (!s.engine) return TouchBlock::NoEngine;
        if (s.running) return TouchBlock::Running;
        if (s.rented) return TouchBlock::Rented;
        if (s.failed) return TouchBlock::Unreadable;
        return s.image ? TouchBlock::None : TouchBlock::Loading;
    }

    TouchLook LookOf(TouchBlock why, bool wanted)
    {
        TouchLook look;
        look.button = why != TouchBlock::OldColors;
        look.enabled = look.button && why != TouchBlock::Simple && why != TouchBlock::NoPhoto && why != TouchBlock::Video && why != TouchBlock::ViewOnly;
        look.panel = look.enabled && wanted;
        // Not dim while a photo loads: going through the list would make the panel flicker, and a slider needs no picture.
        look.contents = look.panel && (why == TouchBlock::None || why == TouchBlock::Loading);
        look.drawing = look.contents && why == TouchBlock::None;
        return look;
    }

    wchar_t const* TouchTipKey(TouchBlock why)
    {
        switch (why)
        {
        case TouchBlock::Simple: return L"TouchUpTipSimple";
        case TouchBlock::NoPhoto:
        case TouchBlock::Video:
        case TouchBlock::ViewOnly: return L"TouchUpTipPhotos";
        case TouchBlock::Running: return L"TouchUpTipRunning";
        case TouchBlock::Rented: return L"TouchUpTipRented";
        default: return L"TouchUpTip";
        }
    }

    std::chrono::milliseconds TouchPause(TouchChange how, bool onePass)
    {
        using namespace std::chrono_literals;
        if (how == TouchChange::Release) return 0ms;
        return onePass ? 1000ms : how == TouchChange::Stroke ? 250ms : 0ms;
    }

    std::chrono::milliseconds TimeLeft(std::chrono::steady_clock::time_point now, std::chrono::steady_clock::time_point until)
    {
        using namespace std::chrono;
        return until <= now ? milliseconds(0) : ceil<milliseconds>(until - now);
    }
}
