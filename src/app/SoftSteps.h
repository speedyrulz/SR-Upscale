// The steps of the soft parts (SoftParts.h) that need the engine: what is measured of the photo and of the 2x upscale, which tiles of that have to be made,
// and the finished 2x tiles as a job of their own. The 2x tiles themselves are made by whoever drives this: the application over Engine.h, one call after
// another beside everything else, the command line in a plain loop. Both do
//
//     SoftGroundOf                  what is asked for, and in which tiles
//     repeat NextSoftTurn           measures all that can be measured, and says which 2x tiles are to be made (SoftTurn::run)
//            srup_engine_run        with these numbers, on a job of the ground's settings (NewSoftJob)
//     until `run` is empty
//     ShareSoftTiles, MakeSoftLayer (SoftLayer.h)
//
// and so come to the same pixels. All but the engine's run is for a worker thread. No step is half done: after an error nothing of the soft part counts.
// It calls the engine by its plain names, as SoftCard.h does, and knows a job as srup_job alone (in the application an EngineJob is the owner).
#pragma once

#include <srup.h>

#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <vector>

#include "EngineApi.h" // EngineError
#include "SoftCard.h"
#include "SoftParts.h"

namespace srup_app
{
    using SoftJob = std::shared_ptr<srup_job const>;
    using SoftImage = std::shared_ptr<srup_image const>;
    // Finished 2x tiles by their numbers: kept as tiles and not as a job, which would hold the whole photo in float.
    using SoftTiles = std::map<int32_t, std::shared_ptr<srup_tile const>>;

    // How the 2x upscale of a 4x result is cut and made. It depends on that job's settings and size alone.
    struct SoftGround
    {
        PixelSize input;
        srup_job_settings settings{};            // of every 2x job here
        srup_grid twice{};                       // its grid
        std::vector<SoftTile> tiles;             // of that, all `ready` as far as was known: SoftReady
        std::vector<std::vector<int32_t>> under; // for each, the tiles of the 4x result that it is compared with, with the reach of the blend
    };
    // `adapterScales`: srup_adapter_info.scales of the adapter that the 4x job has; 0 without one. One that is not made for 2x is left out. `more`: so many pixels
    // of the 4x result further than the blend's own reach a tile changes its colors (EngineJob::HoldReach, and 84 with hints).
    EngineError SoftGroundOf(srup_job const& large, uint32_t adapterScales, int32_t more, SoftGround& out);
    std::vector<SoftTile> SoftReady(SoftGround const& ground, srup_job const& large); // which can be compared now

    struct SoftOf // what soft parts are asked for; it never changes
    {
        SoftJob large;     // the 4x result
        SoftJob plain;     // where that one keeps the outside of a mask (srup_job_keep_outside), the job before it: the same photo without what is painted on it. A
                           // stroke must not decide what is soft beside the painted thing: so this one is looked at, and of `large` only its colors are taken
        uint64_t id = 0;   // its number (EngineJob::Id): the layer goes on no other
        SoftImage picture; // that the 2x job is made of: the 4x job's without what is painted on it (EngineJob::Uncolored, or that of `plain`)
        SoftGround ground;
        SoftWish wish;
    };

    struct SoftTurn
    {
        SoftKnown known; // with what this turn has found out
        SoftState state;
        std::vector<int32_t> run; // the 2x tiles to make now, in this order. Empty: nothing more can be done, and `state` says whether for good.
                                  // (An empty list must never reach srup_engine_run, for which it means all tiles.)
        std::vector<int32_t> runPlain; // before that: tiles of SoftOf::plain that it lacks, though `large` has them (from an undo). Seldom any
    };
    // `twice`: the 2x job with the tiles that were made for this so far; nullptr: there is none yet. `open` opens the card: asked before anything is measured, and
    // not at all when all is known. Without it the card is open.
    EngineError NextSoftTurn(SoftCard& card, SoftOf const& of, SoftKnown known, srup_job const* twice, srup_cancel* cancel, SoftTurn& out,
                             std::function<EngineError()> const& open = {});

    EngineError NewSoftJob(SoftOf const& of, std::shared_ptr<srup_job>& out); // for the runs; without a tile
    EngineError ShareSoftTiles(srup_job const& twice, SoftTiles& to);         // all that it has and `to` has not
    // Into a new job, before it is used: those of an earlier photo that the engine says are the same in this one. What is known of them is not taken over.
    // Only tiles that the loaded model has made: the engine cannot tell before it runs, and then the run fails (in the application TileStore's `settings` say it).
    EngineError TakeSoftTiles(srup_job& twice, SoftTiles const& from);

    // The single steps, for the tests. `tile`: its number in the ground.
    EngineError SoftBlurIn(SoftCard& card, SoftOf const& of, int32_t tile, std::shared_ptr<SoftBlur const>& out);
    EngineError SoftSeenIn(SoftCard& card, SoftOf const& of, int32_t tile, srup_job const& twice, srup_cancel* cancel, std::shared_ptr<SoftSeen const>& out);
    // A job that has these tiles and no others, so that its pixels do not depend on what was looked at beside them.
    EngineError LaidSoftJob(SoftOf const& of, SoftTiles const& tiles, std::vector<int32_t> const& laid, SoftJob& out);
    EngineError SoftMeansOf(SoftOf const& of, srup_job const& laidJob, std::vector<int32_t> const& laid, srup_cancel* cancel, SoftMeans& out);
    // Runs `fn`; what it throws becomes an error.
    template <typename F>
    EngineError SoftGuarded(F const& fn)
    {
        EngineError e;
        try
        {
            return fn();
        }
        catch (std::bad_alloc const&)
        {
            e.status = SRUP_E_HOST_OUT_OF_MEMORY;
        }
        catch (std::exception const& x)
        {
            e.status = SRUP_E_INTERNAL;
            e.message = x.what();
        }
        return e;
    }
}
