// Places of a photo drawn once more, larger (Redraw.h): the passes on the graphics card. Each cut-out is a small picture with a job of its own, of the
// same engine calls as an upscale, one after another between the other calls. Two or three are under way at once, so that the card does not wait
// for the processor. Drawings that are known already come from the store. Plain C++ over Engine; used from the UI thread.
#pragma once

#include "Compose.h"
#include "Engine.h"
#include "Redraw.h"

#include <cstdint>
#include <functional>
#include <memory>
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
        };
        struct Signal // the one for blurry prints, for RedrawMethod::Blurred; without a file such a place is an error
        {
            std::wstring file, officialVae;
            srup_adapter_info info{};
            bool grey = false; // the photo is black-and-white or toned
            std::function<std::string()> sha256;
        };
        struct Request
        {
            std::shared_ptr<EngineJob> job; // the upscale the drawings are for: its picture, its scale and its settings
            std::wstring settings;          // JobKeyBase: with the pixels, what a drawing is known again by
            bool tilePipeline = true;
            std::vector<Place> places;      // in this order
            Signal signal;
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

    private:
        struct Work;
        struct Task;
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
        SerialWorker m_worker;        // last: it goes first
    };

    // What the drawing of a place is known again by, with all that its method uses: the one that everybody goes by.
    RedrawKey KeyOf(EngineJob const& job, Redrawer::Place const& place, std::wstring const& settings, Redrawer::Signal const& signal);
}
