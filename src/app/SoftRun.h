// The soft parts of a finished 4x result (SoftParts.h) in the application, beside everything else: what SoftSteps.h does, one turn after another. What is
// measured and worked out is done on a worker of its own, the tiles of the 2x upscale by the Engine, between its other calls. Plain C++ over Engine, as
// Redrawer (RedrawRun.h); used from the UI thread, where nothing of it takes time.
//
// A request does what can be done with the 4x tiles that are there now, and ends. If that is not the end of it (SoftOutcome::settled), SoftKept says which 4x
// tiles it waits for, and another request goes on from there once some of them have come (StandOf: Due). So nobody holds the card while tiles are waited for.
#pragma once

#include "Compose.h"
#include "Engine.h"
#include "SoftCard.h"
#include "SoftLayer.h"
#include "SoftParts.h"
#include "SoftSteps.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace srup_app
{
    struct SoftWait // a tile of the 2x upscale that cannot be looked at before 4x tiles are there
    {
        std::vector<int32_t> tiles; // of the 4x result: all that it is compared with
        std::vector<srup_rect> of;  // whom it is for, heads and strokes, in pixels of the 4x result. None: the soft area has only grown up to it
    };

    // What is known of the soft parts of a version of a photo, kept with it (Version::soft): the switch turned off and on, another stroke or 16x make no tile again.
    // Of the UI thread. The one who works on it writes into it as it goes, so that what was made before a cancel stays: whoever drops the version drops this.
    struct SoftKept
    {
        uint64_t job = 0;       // EngineJob::Id of the 4x result (of 16x: of the first pass) that all but `older` is of
        std::wstring settings;  // JobKeyBase of that: all that the tiles were made with but for the photo, the model too
        SoftKnown known;        // of tiles that are in `tiles`
        SoftTiles tiles, older; // of the 2x upscale; `older`: of the photo as it was before a touch-up, until it is known which of them stay
        std::vector<uint64_t> tileBytes; // what each of them takes, and ...
        uint64_t jobBytes = 0;           // ... a job of them, which has the photo in float
        std::vector<SoftWait> waits;     // of the last request
        std::shared_ptr<SoftOutcome const> outcome; // of the last request that came to an end; nullptr: none has
    };

    // The words for what is asked for: another wish has others. "": nothing. A head or a stroke that comes by another way is the same one.
    std::wstring SoftWishText(EngineJob const& job, SoftWish const& wish);

    enum class SoftStand
    {
        None,    // nothing is asked for
        Due,     // a request is to be made
        Waits,   // for 4x tiles: as far as it goes, `outcome` is right
        Settled, // `outcome` is the end
        Failed,  // the same, and there are no soft parts: not tried again before SoftRetry
    };
    // `wish`: SoftWishText with this job.
    SoftStand StandOf(SoftKept const* kept, EngineJob const& job, std::wstring const& wish);
    void SoftRetry(SoftKept& kept); // a failure is forgotten: the user asks once more
    // What `outcome` has could not be laid on a picture (EngineError::soft): from now on it says that it failed. Gives back what is not needed any more: to free
    // it takes time.
    SoftKept SoftBroke(SoftKept& kept);
    void SoftFails(SoftKept& kept, EngineJob const& job, std::wstring const& settings, SoftWish const& wish); // the same before anything was made: there is no room for it
    // For a job that is another one, when a version that shares `kept` still has the job before: one of its own, with the tiles that may stay.
    std::shared_ptr<SoftKept> SoftOwn(SoftKept const& kept);
    // After a touch-up, until something is known of the new job: `now` as far as it lies on tiles of the 4x result that stay, `same`. Else soft faces would be
    // sharp for a moment. nullptr: none does.
    std::shared_ptr<SoftLayer const> SoftLook(SoftLayer const& now, EngineJob const& job, std::vector<int32_t> const& same);
    // The 4x tiles that are missing for what `inView` says yes to: heads and strokes, and not what the soft area may grow into.
    std::vector<int32_t> SoftTilesFor(SoftKept const& kept, EngineJob const& job, std::function<bool(srup_rect const&)> const& inView);

    uint64_t SoftBytes(SoftKept const& kept);                             // host memory. What versions share (they share the whole object) counts once
    uint64_t SoftBytesToCome(SoftKept const* kept, srup_grid const& large); // at most so many more, for soft parts of a 4x result of this plan

    enum class SoftEnd
    {
        Done,     // SoftKept::outcome is new
        Failed,   // it is too, and says so. The picture goes on without soft parts
        Cancelled // also when the model has gone or the card was lost (the error says which): nothing is known by it, and what was made stays
    };

    class SoftRun
    {
    public:
        struct Request
        {
            std::shared_ptr<EngineJob> job; // the 4x result; of 16x the first pass
            std::wstring settings;          // its JobKeyBase, which has the model: the one that is loaded
            SoftWish wish;                  // in pixels of its input
            std::vector<std::shared_ptr<SoftStroke const>> cells; // its strokes, when it has only their hashes: they can be large. None: it has all of them
            std::shared_ptr<SoftKept> kept; // Version::soft
            int32_t device = 0;             // to measure on: the first of the chosen ones
            uint32_t adapterScales = 0;     // srup_adapter_info.scales of the adapter that the job's tiles have (EngineJob::UpscaleAdapter), ...
            std::wstring upscaleAdapter;    // ... and its file
            bool tilePipeline = true;
        };
        struct Callbacks // on the UI thread
        {
            std::function<void(int32_t done, int32_t total)> progress; // tiles of the 2x upscale; `total` can grow
            std::function<void(SoftEnd, EngineError const&)> done;     // once, and nothing comes after it
        };

        // `post`: as Engine's. `card`: ReleaseAround of it is in the engine's release guard; by that a request notices that the model is another one.
        // Whoever has this one lets go of it before the Engine.
        SoftRun(Engine& engine, Engine::Post post, std::shared_ptr<SoftCard> card);
        ~SoftRun(); // as Cancel, but `done` is not told
        SoftRun(SoftRun const&) = delete;
        SoftRun& operator=(SoftRun const&) = delete;

        // Instead of the one that is under way, which is cancelled. Without a model it does what needs none (a stroke is gone, and all else is known), or ends with
        // EngineError::noModel.
        void Start(Request request, Callbacks callbacks);
        void Cancel();                                    // `kept` has the tiles that were made up to now, and is not touched any more
        bool Working() const { return m_work != nullptr; }

    private:
        struct Work;
        struct Step;
        void Turn(std::shared_ptr<Work> const& work);
        void Turned(std::shared_ptr<Work> const& work, std::shared_ptr<Step> const& step, EngineError const& error);
        void Run(std::shared_ptr<Work> const& work, std::vector<int32_t> tiles);
        void RunPlain(std::shared_ptr<Work> const& work, std::vector<int32_t> tiles);
        void GiveBack(SoftKept& kept); // empties it, on the worker: thousands of buffers
        void Finish(std::shared_ptr<Work> work, EngineError const& error);
        bool ModelGone(Work const& work) const;
        EngineError Seen(Work const& work, EngineError const& error) const;

        Engine& m_engine;
        Engine::Post m_post;
        std::shared_ptr<SoftCard> m_card;
        std::shared_ptr<Work> m_work; // the one under way
        SerialWorker m_worker;        // last: it goes first
    };
}
