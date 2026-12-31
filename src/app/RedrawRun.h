// Places of a photo drawn once more, larger (Redraw.h): the passes on the graphics card. Each cut-out is a small picture with a job of its own, of the
// same engine calls as an upscale, one after another between the other calls. Two or three are under way at once, so that the card does not wait
// for the processor. Drawings that are known already come from the store. Plain C++ over Engine; used from the UI thread.
#pragma once

#include "Compose.h"
#include "Engine.h"
#include "FaceFinish.h"
#include "Redraw.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace srup_app
{
    class Redrawer
    {
    public:
        struct Place
        {
            PixelRect cut;
            RedrawMethod method = RedrawMethod::Faithful;
            bool found = false; // a window with small faces: where the photo is out of focus it is not drawn (OutOfFocus), or not a second time (RedrawnCut::haze)
            bool upscaled = false; // it is cut from the finished 4x upscale (FaceFinish.h), of which all tiles that it needs are there; false: from the photo
            RedrawKey key{};       // KeyOf, when the caller has it already
        };
        struct Request
        {
            std::shared_ptr<EngineJob> job; // the upscale the drawings are for: its picture, its scale and its settings
            std::wstring settings;          // JobKeyBase: with the pixels, what a drawing is known again by
            bool tilePipeline = true;
            std::vector<Place> places;      // in this order. One with Soft is an error: there is nothing to draw
        };
        struct Callbacks // on the UI thread
        {
            std::function<void(size_t place, RedrawnCutPtr const& cut)> cut; // not always in the order of the places
            // Once, and no `cut` comes after it: when all are there, SRUP_CANCELLED, or what went wrong. A place that cannot be drawn does not end the
            // others, unless it is for the graphics card or for memory: then all but the `failed` ones are there, and the error is of the first of them.
            std::function<void(EngineError const&, std::vector<size_t> const& failed)> done;
        };

        // `post`: as Engine's. Whoever has this one lets go of it before the Engine.
        Redrawer(Engine& engine, Engine::Post post, std::shared_ptr<RedrawStore> store);
        ~Redrawer(); // as Cancel, but `done` is not told
        Redrawer(Redrawer const&) = delete;
        Redrawer& operator=(Redrawer const&) = delete;

        void Start(Request request, Callbacks callbacks); // instead of the one that is under way, which is cancelled
        void Cancel();                                    // within the engine's cancel latency; what was drawn stays in the store
        bool Working() const { return m_work != nullptr; }
        // Gives back the 4x upscale that a stopped request has left, unless it is of a job that is `wanted` (EngineJob::Id).
        void DropBeside(std::function<bool(uint64_t)> const& wanted);

    private:
        struct Work;
        struct Task;
        struct Beside; // the 4x upscale beside a 2x result
        void DrawBeside(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task);
        void Next(std::shared_ptr<Work> const& work);
        void OnWorker(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task, std::function<EngineError()> make,
                      std::function<void()> then);
        void Begin(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task);
        void Draw(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task);
        void Drawn(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task);
        void Failed(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task, EngineError const& error);
        void Ended(std::shared_ptr<Work> const& work);
        void Finish(std::shared_ptr<Work> work, EngineError const& error);

        Engine& m_engine;
        Engine::Post m_post;
        std::shared_ptr<RedrawStore> m_store;
        std::shared_ptr<Work> m_work; // the one under way
        std::shared_ptr<Beside> m_beside; // kept when a request is stopped, for the next one of the same job
        SerialWorker m_worker;        // last: it goes first
    };

    // What the drawing of a place is known again by, with all that its method uses: the one that everybody goes by. (For one that is cut from the result of `job` that
    // is the job. In the store it lies under SourceKeyOf.)
    RedrawKey KeyOf(EngineJob const& job, Redrawer::Place const& place, std::wstring const& settings);
    // Of a window that is cut from the result of `job` itself, a 4x one: by its pixels. Nothing: a tile is missing there, or it cannot be read.
    // The settings in the key of a drawing that is cut from the upscale. A stroke's is another one than that of faces in the same place, which can be only the word that
    // nothing is drawn there.
    std::wstring UpscaledSettings(std::wstring const& settings, bool found);
    std::optional<RedrawKey> SourceKeyOf(EngineJob const& job, PixelRect const& cut, std::wstring const& settings);
}
