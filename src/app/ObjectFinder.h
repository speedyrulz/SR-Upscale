// Fill in Touch-up: the object at a point of a photo. The engine's network answers a click with three areas (srup_selection_click); here is
// what the application makes of them: who has the network and what it has seen, and the area as a fill keeps it. Plain C++ without WinRT.
#pragma once

#include <srup.h>

#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "EngineApi.h"
#include "FillGrow.h"
#include "ImageDecode.h" // ImagePyramid
#include "TouchMerge.h"  // PieceArea
#include "TouchUp.h"     // FillMap

namespace srup_app
{
    // The network's answer for one area, kFillSide x kFillSide values that are above 0 inside, as a fill keeps it: how much of each cell is
    // inside, 0..7. Specks beside the area and holes in it that are far smaller than it, and that the network is not sure of, are its
    // mistakes, and go; the piece at x, y (0..1, the click) always stays. nullptr: nothing is inside, or so little that a fill would not show.
    std::shared_ptr<FillMap const> FillMapOf(float const* values, float x, float y);

    // Small, medium, large; nullptr where the network found nothing.
    using FoundAreas = std::array<std::shared_ptr<FillMap const>, SRUP_SELECTION_AREAS>;

    struct RgbPhoto;

    // One for the application. Any thread, one call at a time. The network is loaded on the card at its first use and freed when the tool is
    // left, and whenever the upscaler's cards are released; what it has seen of the last photo stays (16 MB of ordinary memory, and
    // a byte for each pixel that it saw). The sky model beside its file, if there is one, looks at the photo at the same time, and is on the
    // card only for that. Without it, or when it cannot run, a click on the sky finds what the network alone does; when there was no memory for
    // it, the next click has it look again.
    class ObjectFinder
    {
    public:
        explicit ObjectFinder(EngineApi const& api) : m_api(api) {}
        ObjectFinder(ObjectFinder const&) = delete;
        ObjectFinder& operator=(ObjectFinder const&) = delete;
        ~ObjectFinder() { Release(); }

        // `file`: the network's; another one than before is loaded in its place.
        struct Where
        {
            std::wstring file;
            int32_t device = -1;
        };
        // Has it look at the photo, unless it has: some tenths of a second, so that a click after it takes some milliseconds.
        EngineError Look(Where const& where, std::shared_ptr<ImagePyramid const> const& photo);
        EngineError Keep(Where const& where); // on the card, until Release, as Look does: Whole gives it back otherwise
        // x, y: 0..1 of the photo.
        EngineError Find(Where const& where, std::shared_ptr<ImagePyramid const> const& photo, float x, float y, FoundAreas& out);
        // For each group of points on a black-and-white picture: which of them have each cell in the largest area that the network gives, the whole
        // thing (TouchMerge.h); told to stop or failed, of the groups before that. `seen`: what it has seen of that picture, empty at first; what it has seen of the photo of Look stays. When it was not on
        // the card before, it goes again. `sizes`: of a color photo, seen in its colors: all its areas, from the smallest to the largest, one behind the other. Told to stop: SRUP_CANCELLED.
        EngineError Whole(Where const& where, srup_image const& picture, std::shared_ptr<srup_selection_photo>& seen, std::vector<PiecePoints> const& points, std::vector<PieceArea>& areas,
                          StopAsked const& stop, bool sizes = false);
        void Release();
        // Frees it and runs `fn` (the release of the devices), with no click able to load it again meanwhile. `used`: the devices on which it
        // was since the last time.
        void ReleaseAround(std::function<void(std::vector<int32_t> const& used)> const& fn);

    private:
        EngineError Load(Where const& where);
        EngineError Ready(Where const& where, std::shared_ptr<ImagePyramid const> const& photo);
        void Free();
        std::vector<float> SkyOf(Where const& where, RgbPhoto photo); // empty: without the sky model
        EngineApi const& m_api;
        std::mutex m_lock;
        srup_selection_model* m_model = nullptr;
        Where m_where;                         // of m_model
        bool m_stays = false;                  // until Release; also when the cards were released meanwhile, and it has to be loaded again
        std::vector<int32_t> m_used;           // devices, since they were released
        std::weak_ptr<ImagePyramid const> m_photo; // that m_seen is of,
        std::wstring m_seenBy;                 // and by which network
        GrowPhoto m_light;                     // of the same photo,
        std::vector<float> m_sky;              // and its sky,
        bool m_skyDue = false;                 // which there was no memory to look for
        std::unique_ptr<srup_selection_photo, void (*)(srup_selection_photo*)> m_seen{nullptr, [](srup_selection_photo*) {}};
    };

    // For the network: interleaved RGB, transparent parts over white, of the smallest level that is as large as what it looks at.
    struct RgbPhoto
    {
        int32_t w = 0, h = 0;
        std::vector<uint8_t> px;
    };
    RgbPhoto PhotoForFinder(ImagePyramid const& photo);
}
