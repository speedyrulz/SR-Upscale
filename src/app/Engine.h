// All use of the engine's GPU calls, and the engine objects the application keeps (engine API sections 2 and 3).
//
// One Engine owns the loaded model. Its GPU calls (load, run, trim, unload) go one at a time to its own worker thread,
// as the engine requires; the UI thread asks for them and is never blocked. Everything the engine reports - load
// progress, each finished tile, the end of a call, the model's state - reaches the application through the post
// function given at construction, which in the window runs it on the UI thread. Cancel and Eject come from the UI
// thread and take effect within the engine's cancel latency (tens of milliseconds); nothing waits for them.
//
// Plain C++ apart from the Windows headers, so that a console test can drive it with fake GPU calls.
#pragma once

#include "EngineApi.h"
#include "ImageOps.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace srup_app
{
    // A decoded source image (srup_image_load or srup_image_from_pixels); immutable, usable from any thread.
    using EngineImage = std::shared_ptr<srup_image const>;
    EngineImage LoadEngineImage(EngineApi const& api, std::wstring const& path, EngineError& error);
    EngineImage EngineImageFromPixels(EngineApi const& api, int32_t width, int32_t height, srup_pixel_format format,
                                      void const* pixels, size_t stride, EngineError& error);
    // The same pixels, in one object or two.
    bool SamePixels(EngineApi const& api, EngineImage const& a, EngineImage const& b);
    // The picture with its tones recovered: as far as the sliders say it is what the engine upscales; in full (1 and 1) it is
    // what a colorizer looks at (a burnt-out sky would stay white).
    // Its black-and-white copy, the mean of red, green and blue: what is upscaled for a guided colorizer (Adapters.h).
    EngineImage GreyImage(EngineApi const& api, EngineImage const& picture, EngineError& error);
    EngineImage HealedImage(EngineApi const& api, EngineImage const& picture, std::shared_ptr<AdapterFields const> const& tone, double highlights,
                            double shadows, EngineError& error);
    // The picture in the colours a painting adapter gave it, on its black-and-white copy (MainWindow.Paint.cpp).
    EngineImage PaintedImage(EngineApi const& api, EngineImage const& picture, AdapterFields const& paint, EngineError& error);

    // The tiles of "Fitted to the picture" (Settings.h): the whole picture in one pass when Flash is loaded, the card has the
    // memory (srup_engine_choose_tiling) and other programs leave it free (srup_engine_whole_fits_now), else fitted tiles. Used
    // from any thread, also while the engine works.
    class TileChooser
    {
    public:
        explicit TileChooser(EngineApi const& api) : m_api(api) {}
        // `unknown`: the answer while no model is loaded. `crowded`: true when it is tiles only because of other programs.
        srup_tiling Choose(int32_t width, int32_t height, int32_t scale, srup_tiling unknown = SRUP_TILING_AREA, bool* crowded = nullptr) const;
        // A pass failed for lack of memory all the same: pictures of this size and larger ones are made in tiles, until a model is
        // loaded or a run begins (Forget).
        void NoRoomFor(srup_grid const& g);
        void Forget();
        // Changes whenever a job's tiles are to be decided anew: with the three above, not with every byte that comes free.
        uint64_t Decisions() const { return m_decisions; }
        void SetEngine(srup_engine* engine); // engine thread: once loaded, and nullptr before it goes

    private:
        EngineApi const& m_api;
        mutable std::shared_mutex m_mutex;
        srup_engine* m_engine = nullptr;
        std::atomic<uint64_t> m_most{UINT64_MAX}; // output pixels: from here on, tiles
        std::atomic<uint64_t> m_decisions{1};
    };

    // One image with one set of pixel-affecting settings and its tile cache (engine API section 2). Lives in host
    // memory only, so it outlasts an Eject. Blending and tile reads work from any thread, also during a run.
    class EngineJob
    {
    public:
        // `first`: for the second pass of 16x (TwoPasses.h), the job whose result `image` was made of. `chooser`: says the
        // tiling, instead of the settings.
        static std::shared_ptr<EngineJob> Create(EngineApi const& api, EngineImage image, srup_job_settings settings, EngineError& error,
                                                 std::shared_ptr<EngineJob> first = nullptr, std::shared_ptr<TileChooser const> chooser = nullptr);
        // The second pass until there is a first result to make it of: its grid, and no tile.
        static std::shared_ptr<EngineJob> Planned(std::shared_ptr<EngineJob> const& first, EngineError& error);
        ~EngineJob();
        EngineJob(EngineJob const&) = delete;
        EngineJob& operator=(EngineJob const&) = delete;

        srup_job* Get() const { return m_job; } // nullptr while planned
        bool IsPlanned() const { return !m_job; }
        EngineJob const* First() const { return m_first.get(); }
        EngineApi const& Api() const { return m_api; }
        srup_grid const& Grid() const { return m_grid; }
        EngineImage const& Image() const { return m_image; }
        std::shared_ptr<TileChooser const> const& Chooser() const { return m_chooser; }
        // False when it was made before the model was loaded, or the card had no room for its one pass: another tiling is to be
        // had now, and no tile is there yet.
        bool PlanStands() const;
        // In tiles only because other programs hold the graphics memory (TileChooser).
        bool Crowded() const { return m_crowded; }
        bool TileDone(int32_t index) const;
        int32_t TilesDone() const;
        EngineError Blend(srup_blend_options const& options, srup_cancel* cancel = nullptr) const;
        // The finished result from another machine (srup_job_import_layer), for a job without tiles; every tile is then done.
        EngineError Import(srup_layer_source const& source, uint16_t const* pixels, size_t strideBytes, int32_t lowBits,
                           srup_cancel* cancel = nullptr);
        // The id of the adapter its tiles run with, "" without one. And the colours the result's are held at (srup_job_hold_colors),
        // for a painted picture: set right after Create. `tiles`: that adapter's, whose numbers say how; nullptr without one.
        std::string const& UpscaleAdapter() const { return m_upscaleAdapter; }
        EngineError HoldColors(AdapterFields const& paint, srup_adapter_info const* tiles);

    private:
        EngineJob(EngineApi const& api) : m_api(api) {}
        EngineApi const& m_api;
        EngineImage m_image; // the job copied it; kept for the PNG's metadata and the record's hash
        srup_job* m_job = nullptr;
        srup_grid m_grid{};
        std::shared_ptr<EngineJob> m_first;
        std::shared_ptr<TileChooser const> m_chooser;
        mutable std::atomic<uint64_t> m_decided{0}; // the chooser's Decisions its tiles were found right at
        bool m_crowded = false;
        std::string m_upscaleAdapter;
    };

    // The order of a preview run, changed while the run takes tiles from it (UI design 6.2: the engine asks for the
    // next tile before each tile, so the work follows the viewport without a cancel).
    class TileOrder
    {
    public:
        // UI thread: replaces the remaining order. Returns false when no run is taking tiles from it any more (the run
        // ended, or has not started): start a run with it then.
        bool Set(std::vector<int32_t> indices);
        // Engine thread: the next tile, or -1, which ends the run and closes the order.
        int32_t Next();
        void Open();  // a run starts using it
        void Close(); // the run returned

    private:
        std::mutex m_mutex;
        std::deque<int32_t> m_indices;
        bool m_open = false;
    };

    // The model's memory: the sum over its devices, and each device by slot (the order of LoadOptions::devices).
    struct DeviceMemory
    {
        int32_t device = 0; // CUDA index
        srup_engine_memory memory{};
    };
    struct ModelMemory
    {
        srup_engine_memory total{};
        std::vector<DeviceMemory> devices; // empty when the engine gave no per-device figures
    };

    class Engine
    {
    public:
        // Runs a function on the application's UI thread (in the window: DispatcherQueue::TryEnqueue).
        using Post = std::function<void(std::function<void()>)>;

        enum class State
        {
            Empty,   // no model on the GPU
            Loading,
            Ready,
            Running,
        };

        Engine(EngineApi const& api, Post post);
        // Cancels the running call and anything queued, waits for the engine thread (the engine's cancel latency),
        // unloads the model. No callback runs after the destructor has started.
        ~Engine();
        Engine(Engine const&) = delete;
        Engine& operator=(Engine const&) = delete;

        EngineApi const& Api() const { return m_api; }
        std::shared_ptr<TileChooser> const& Chooser() const { return m_chooser; }
        State CurrentState() const { return m_uiState; } // as last reported on the UI thread
        std::function<void(State)> StateChanged;         // UI thread; set before the first request

        struct LoadOptions
        {
            std::wstring transformer, vae;
            std::vector<int32_t> devices; // CUDA indices, at most SRUP_MAX_DEVICES, distinct; empty = {0}
            srup_int8_path int8 = SRUP_INT8_DEFAULT;
            srup_vae_precision vaePrecision = SRUP_VAE_FP16;
        };
        struct LoadCallbacks
        {
            std::function<void(double)> progress;           // 0..1, at most every 1 %
            std::function<void(EngineError const&)> done;   // SRUP_OK, SRUP_CANCELLED (Eject) or an error
        };
        // Loads a model, replacing the loaded one. Returns the request's id (for Cancel).
        uint64_t Load(LoadOptions options, LoadCallbacks callbacks);

        struct RunRequest
        {
            std::shared_ptr<EngineJob> job;
            std::vector<int32_t> tiles;       // in this order; empty with no order: all tiles in grid order
            std::shared_ptr<TileOrder> order; // set: the run takes its tiles from it instead
            bool tilePipeline = true;         // srup_run_options.tile_pipeline
            std::wstring upscaleAdapter;      // the file of EngineJob::UpscaleAdapter, put on every card at its first use
        };
        struct RunCallbacks
        {
            std::function<void()> started;                     // the calls queued before it are done
            std::function<void(srup_tile_result const&)> tile; // each tile stored in the job
            std::function<void(EngineError const&)> done;      // noModel when no model was loaded
        };
        // Queues a run of the job on the loaded model. Returns the request's id.
        uint64_t Run(RunRequest request, RunCallbacks callbacks);

        // The colours of a colour run as they are so far, for the viewer: at first the first pass's, then tile after tile
        // the result's. The engine thread writes them; `mutex` is held to read them. Empty until the first step.
        struct LiveChroma
        {
            std::shared_mutex mutex;
            ChromaPlanes planes;
        };
        // The one pass of a tone or restoration adapter, or a guided colorizer's first, on the picture (srup_engine_adapter_pass), and the
        // fields made of it. Those take CPU threads some tenths of a second, during which the engine thread goes on with
        // the next call: `pending`, when asked for, is what a call queued behind it can wait for (empty: it failed).
        using Fields = std::shared_ptr<AdapterFields const>;
        using PendingFields = std::shared_future<Fields>;
        struct FieldsRequest
        {
            EngineImage picture;
            std::wstring adapter, officialVae;   // as ColorizeRequest's
            srup_adapter_info info{};            // the adapter's
            bool grey = false;                   // for tones and paint: the picture is black-and-white or toned; with tones it stays so
            PendingFields tone;                  // for a restoration adapter with Recover tones on: it is shown the picture healed in full
            std::function<std::string()> sha256; // the adapter file's, on one of those threads
        };
        uint64_t MakeFields(FieldsRequest request, std::function<void(EngineError const&, Fields const&)> done, PendingFields* pending = nullptr);
        // Colours a job's result with a colour adapter (srup_engine_colorize).
        struct ColorizeRequest
        {
            std::shared_ptr<EngineJob> job; // with every tile
            std::wstring adapter;           // the adapter's file; put beside the model at its first use and kept there
            std::wstring officialVae;       // for a model loaded with TAEF1
            srup_tiling tiling = SRUP_TILING_FITTED;
            Fields first;                   // a guided colorizer's first pass (MakeFields)
            std::shared_ptr<LiveChroma> live; // filled while it runs; may be null
            // What the step has made, kept when it is cancelled: the next one with it, for the same job, does only the rest.
            // Empty again after a success. May be null.
            std::shared_ptr<srup_adapter_progress> progress;
            int32_t focusX = -1, focusY = -1; // the tiles nearest this point of the result first
            std::function<void(ChromaPlanes&)> finish; // engine thread, after a success: what the record needs besides
        };
        struct ColorizeCallbacks
        {
            // The first is the whole picture's pass (or what `progress` had already), then the tiles. `changed`: where (in the result's pixels) the live
            // colours are new, empty without them.
            std::function<void(int32_t done, int32_t total, srup_rect const& changed)> step;
            std::function<void(EngineError const&, std::shared_ptr<ChromaPlanes const>)> done;
        };
        std::shared_ptr<srup_adapter_progress> NewColorProgress() const; // null: no memory
        // Queues it like a run. Returns the request's id.
        uint64_t Colorize(ColorizeRequest request, ColorizeCallbacks callbacks);
        // Only the first pass, on a picture that need not be upscaled (srup_engine_colorize_first): small, for a preview.
        struct FirstColorsRequest
        {
            EngineImage picture;
            std::wstring adapter, officialVae; // as ColorizeRequest's
            PendingFields tone;                // Recover tones is on: it is shown the picture healed in full
        };
        uint64_t FirstColors(FirstColorsRequest request, std::function<void(EngineError const&, std::shared_ptr<ChromaPlanes const>)> done);
        // Takes the adapters off the card when it holds one that is not among these files (no longer selected), after the
        // calls queued before. The others come back at their next use.
        void KeepAdapters(std::vector<std::wstring> files);

        // Cancels one load or run (queued or running). Unknown or finished ids are ignored.
        void Cancel(uint64_t id);
        // Cancels every load and run, queued or running.
        void CancelAll();
        // Eject (UI design 3.2): cancels everything queued or running, then frees the model's GPU memory and the
        // CUDA context. Jobs keep their tiles. `done` runs when the memory is free.
        void Eject(std::function<void()> done = {});
        // Runs around every release of the devices, on the engine thread: it must free whatever else holds memory on
        // them (the colorizer, Colorize.h) and then call the function it is given, which releases them. Set once,
        // right after construction.
        using ReleaseGuard = std::function<void(std::function<void()> const& release)>;
        void SetReleaseGuard(ReleaseGuard guard) { m_releaseGuard = std::move(guard); }
        // Frees the scratch memory kept between runs (the next run allocates it again).
        void Trim();
        // The model's memory now, after the calls queued before it.
        void QueryMemory(std::function<void(ModelMemory const&, EngineError const&)> done);

        // A video job's frame (VideoJob.h): runs `fn` on the engine thread, in turn with the other calls, with the
        // loaded engine (null when none), the number of the load it came from (it changes with every load and
        // eject) and the transformer file it was loaded from. Blocks the calling thread until `fn` has run, so never
        // call it from the UI thread. False when the engine is shutting down and `fn` did not run. `fn` returns false when
        // an engine call in it failed: if the device was lost, the model is unloaded, as by a Run.
        bool CallBlocking(std::function<bool(srup_engine*, uint64_t load, wchar_t const* transformer)> const& fn);

    private:
        enum class Kind { Load, Run, Colorize, Fields };
        uint64_t Register(Kind kind, srup_cancel*& token, EngineError& error);
        void Unregister(uint64_t id);
        void Enqueue(std::function<void()> task);
        void WorkerMain();
        void PostToUi(std::function<void()> fn);
        void ReportState(State state);   // engine thread
        void UnloadOnWorker(bool release); // engine thread
        // Queues `work`, which makes a chroma with the loaded engine, and posts what came of it.
        uint64_t QueueColors(bool valid, std::function<EngineError(srup_cancel*, std::shared_ptr<ChromaPlanes>&)> work,
                             std::function<void(EngineError const&, std::shared_ptr<ChromaPlanes const>)> done);
        EngineError UseAdapterOnWorker(std::wstring const& adapter, std::wstring const& officialVae, srup_cancel* token);
        EngineError PassOnWorker(FieldsRequest const& request, srup_cancel* token, std::vector<float>& seen, std::vector<float>& made,
                                 AdapterFields& fields);
        EngineError FieldsFromPass(FieldsRequest const& request, std::vector<float> const& seen, std::vector<float> const& made, AdapterFields& fields) const;
        EngineError ColorizeOnWorker(ColorizeRequest const& request, ColorizeCallbacks const& callbacks, srup_cancel* token,
                                     std::shared_ptr<ChromaPlanes>& chroma);
        static EngineError NoModel();

        EngineApi const& m_api;
        Post m_post;
        std::shared_ptr<TileChooser> const m_chooser; // the jobs hold it too
        std::shared_ptr<bool> m_alive; // read and cleared on the UI thread only

        std::mutex m_mutex; // guards the queue and the tokens
        std::condition_variable m_wake;
        std::deque<std::function<void()>> m_tasks;
        bool m_stop = false;
        struct Token
        {
            Kind kind;
            srup_cancel* cancel;
        };
        std::map<uint64_t, Token> m_tokens;
        uint64_t m_nextId = 0;

        // Engine thread only.
        srup_engine* m_engine = nullptr;
        std::vector<int32_t> m_devices;
        bool m_deviceUsed = false; // a load ran on m_devices since the last release
        uint64_t m_load = 0;       // the number of the load m_engine came from (CallBlocking)
        std::wstring m_transformer; // the file m_engine's transformer came from
        std::wstring m_adapter;     // the file of the adapter m_engine runs, "" without one
        std::wstring m_upscaleAdapter; // the same for the tiles of an upscale
        std::vector<std::wstring> m_adaptersUsed; // the files m_engine may hold: it keeps the one before for a while
        ReleaseGuard m_releaseGuard;
        std::future<void> m_fieldsWork; // the fields being made of the last pass (MakeFields), one at a time

        State m_uiState = State::Empty;
        std::thread m_worker; // last: started when everything above exists
    };
}
