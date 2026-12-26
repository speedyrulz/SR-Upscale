#include <windows.h>

#include <algorithm>

#include "Engine.h"

namespace srup_app
{
    // ---- images and jobs --------------------------------------------------------------------------------------------

    namespace
    {
        EngineImage WrapImage(EngineApi const& api, srup_image* image)
        {
            auto destroy = api.srup_image_destroy;
            return EngineImage(image, [destroy](srup_image const* p) { destroy(const_cast<srup_image*>(p)); });
        }
    }

    EngineImage LoadEngineImage(EngineApi const& api, std::wstring const& path, EngineError& error)
    {
        srup_image* image = nullptr;
        error = CaptureError(api, api.srup_image_load(path.c_str(), &image));
        return error.Ok() ? WrapImage(api, image) : EngineImage{};
    }

    EngineImage EngineImageFromPixels(EngineApi const& api, int32_t width, int32_t height, srup_pixel_format format,
                                      void const* pixels, size_t stride, EngineError& error)
    {
        srup_image* image = nullptr;
        error = CaptureError(api, api.srup_image_from_pixels(width, height, format, pixels, stride, &image));
        return error.Ok() ? WrapImage(api, image) : EngineImage{};
    }

    namespace
    {
        std::vector<float> FloatPixels(EngineApi const& api, srup_image const* image)
        {
            uint8_t const* bytes = api.srup_image_rgb8(image);
            std::vector<float> rgb(size_t(api.srup_image_width(image)) * api.srup_image_height(image) * 3);
            for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = float(bytes[i]) / 255.0f;
            return rgb;
        }

        // What the colorizers are given: the tones as the adapter recovers them, whatever the sliders say, so that a slider
        // never makes the colours stale.
        void HealInFull(EngineApi const& api, std::shared_ptr<AdapterFields const> const& tone, std::vector<float>& rgb, int32_t w, int32_t h)
        {
            ApplyToneStep({api.srup_tone_apply, tone, 1.0, 1.0}, rgb.data(), w, h, {});
        }

        // The same with the fields of a pass queued before (ready, or in a moment), if there is one.
        EngineError HealPending(EngineApi const& api, Engine::PendingFields const& pending, std::vector<float>& rgb, int32_t w, int32_t h)
        {
            EngineError none;
            if (!pending.valid()) return none;
            Engine::Fields const tone = pending.get();
            if (tone) HealInFull(api, tone, rgb, w, h);
            else none.status = SRUP_CANCELLED; // that pass has said why
            return none;
        }
    }

    bool SamePixels(EngineApi const& api, EngineImage const& a, EngineImage const& b)
    {
        if (a == b) return true;
        if (!a || !b) return false;
        int32_t const w = api.srup_image_width(a.get()), h = api.srup_image_height(a.get());
        return w == api.srup_image_width(b.get()) && h == api.srup_image_height(b.get()) &&
               std::memcmp(api.srup_image_rgb8(a.get()), api.srup_image_rgb8(b.get()), size_t(w) * size_t(h) * 3) == 0;
    }

    EngineImage GreyImage(EngineApi const& api, EngineImage const& picture, EngineError& error)
    {
        int32_t const w = api.srup_image_width(picture.get()), h = api.srup_image_height(picture.get());
        uint8_t const* from = api.srup_image_rgb8(picture.get());
        std::vector<uint8_t> bytes(size_t(w) * h * 3);
        for (size_t i = 0; i < bytes.size(); i += 3)
            bytes[i] = bytes[i + 1] = bytes[i + 2] = uint8_t((from[i] + from[i + 1] + from[i + 2] + 1) / 3);
        return EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, bytes.data(), size_t(w) * 3, error);
    }

    EngineImage HealedImage(EngineApi const& api, EngineImage const& picture, std::shared_ptr<AdapterFields const> const& tone, double highlights,
                            double shadows, EngineError& error)
    {
        int32_t const w = api.srup_image_width(picture.get()), h = api.srup_image_height(picture.get());
        std::vector<float> rgb = FloatPixels(api, picture.get());
        ApplyToneStep({api.srup_tone_apply, tone, highlights, shadows}, rgb.data(), w, h, {});
        std::vector<uint8_t> bytes(rgb.size());
        for (size_t i = 0; i < rgb.size(); ++i) bytes[i] = uint8_t(std::clamp(rgb[i] * 255.0f + 0.5f, 0.0f, 255.0f));
        return EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, bytes.data(), size_t(w) * 3, error);
    }

    EngineImage PaintedImage(EngineApi const& api, EngineImage const& picture, AdapterFields const& paint, EngineError& error)
    {
        int32_t const w = api.srup_image_width(picture.get()), h = api.srup_image_height(picture.get());
        std::vector<float> rgb = FloatPixels(api, picture.get());
        for (size_t i = 0; i < rgb.size(); i += 3) rgb[i] = rgb[i + 1] = rgb[i + 2] = (rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3.0f;
        srup_colorize_apply_options co{};
        co.size = sizeof(co);
        co.strength = 1.0f;
        error = CaptureError(api, api.srup_colorize_apply(paint.planes.data(), paint.width, paint.height, &co, rgb.data(), w, h));
        if (!error.Ok()) return {};
        std::vector<uint8_t> bytes(rgb.size());
        for (size_t i = 0; i < rgb.size(); ++i) bytes[i] = uint8_t(std::clamp(rgb[i] * 255.0f + 0.5f, 0.0f, 255.0f));
        return EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, bytes.data(), size_t(w) * 3, error);
    }

    srup_tiling TileChooser::Choose(int32_t width, int32_t height, int32_t scale, srup_tiling unknown, bool* crowded) const
    {
        if (crowded) *crowded = false;
        std::shared_lock lock(m_mutex);
        if (!m_engine) return unknown;
        if (uint64_t(width) * uint64_t(height) * uint64_t(scale) * uint64_t(scale) >= m_most) return SRUP_TILING_AREA;
        srup_tiling tiling = SRUP_TILING_AREA;
        if (m_api.srup_engine_choose_tiling(m_engine, width, height, scale, SRUP_TILING_AREA, &tiling) != SRUP_OK) return SRUP_TILING_AREA;
        if (int32_t fits = 1; tiling == SRUP_TILING_WHOLE && m_api.srup_engine_whole_fits_now(m_engine, width, height, scale, &fits) == SRUP_OK && !fits)
        {
            tiling = SRUP_TILING_AREA;
            if (crowded) *crowded = true;
        }
        return tiling;
    }

    void TileChooser::NoRoomFor(srup_grid const& g)
    {
        m_most = uint64_t(g.output_width) * uint64_t(g.output_height);
        ++m_decisions;
    }

    void TileChooser::Forget()
    {
        m_most = UINT64_MAX;
        ++m_decisions;
    }

    void TileChooser::SetEngine(srup_engine* engine)
    {
        std::unique_lock lock(m_mutex);
        m_engine = engine;
        Forget();
    }

    std::shared_ptr<EngineJob> EngineJob::Create(EngineApi const& api, EngineImage image, srup_job_settings settings, EngineError& error,
                                                 std::shared_ptr<EngineJob> first, std::shared_ptr<TileChooser const> chooser)
    {
        std::shared_ptr<EngineJob> job(new EngineJob(api));
        if (chooser)
        {
            job->m_decided = chooser->Decisions(); // before it is asked
            settings.tiling = chooser->Choose(api.srup_image_width(image.get()), api.srup_image_height(image.get()), settings.scale, SRUP_TILING_AREA, &job->m_crowded);
        }
        error = CaptureError(api, api.srup_job_create(image.get(), &settings, &job->m_job));
        if (!error.Ok()) return {};
        job->m_image = std::move(image);
        job->m_first = std::move(first);
        job->m_chooser = std::move(chooser);
        job->m_upscaleAdapter = settings.upscale_adapter;
        job->m_grid.size = sizeof(srup_grid);
        error = CaptureError(api, api.srup_job_get_grid(job->m_job, &job->m_grid));
        if (!error.Ok()) return {};
        return job;
    }

    std::shared_ptr<EngineJob> EngineJob::Planned(std::shared_ptr<EngineJob> const& first, EngineError& error)
    {
        std::shared_ptr<EngineJob> job(new EngineJob(first->m_api));
        srup_grid const& g = first->m_grid;
        job->m_first = first;
        job->m_chooser = first->m_chooser;
        srup_tiling const tiling = job->m_chooser ? job->m_chooser->Choose(g.output_width, g.output_height, 4) : g.tiling;
        job->m_grid.size = sizeof(srup_grid);
        error = CaptureError(first->m_api, first->m_api.srup_grid_compute_ex(g.output_width, g.output_height, 4, g.overlap, tiling, &job->m_grid));
        return error.Ok() ? job : nullptr;
    }

    EngineError EngineJob::HoldColors(AdapterFields const& paint, srup_adapter_info const* tiles)
    {
        srup_color_hold hold{};
        m_api.srup_color_hold_init(&hold);
        hold.ab = paint.planes.data();
        hold.width = paint.width;
        hold.height = paint.height;
        if (tiles) hold.sigma = tiles->numbers[0], hold.gain = tiles->numbers[1];
        return CaptureError(m_api, m_api.srup_job_hold_colors(m_job, &hold));
    }

    EngineJob::~EngineJob()
    {
        // No run can use the job here: a run holds a reference until it has returned.
        if (m_job) m_api.srup_job_destroy(m_job);
    }

    bool EngineJob::PlanStands() const
    {
        if (!m_chooser || !m_job || TilesDone() > 0) return true;
        uint64_t const now = m_chooser->Decisions();
        if (m_decided == now) return true;
        if (m_chooser->Choose(m_grid.width, m_grid.height, m_grid.scale, m_grid.tiling) != m_grid.tiling) return false;
        m_decided = now;
        return true;
    }

    bool EngineJob::TileDone(int32_t index) const { return m_job && m_api.srup_job_tile_done(m_job, index) != 0; }
    int32_t EngineJob::TilesDone() const { return m_job ? m_api.srup_job_tiles_done(m_job) : 0; }

    EngineError EngineJob::Blend(srup_blend_options const& options, srup_cancel* cancel) const
    {
        return CaptureError(m_api, m_api.srup_job_blend(m_job, &options, cancel));
    }

    EngineError EngineJob::Import(srup_layer_source const& source, uint16_t const* pixels, size_t strideBytes, int32_t lowBits,
                                  srup_cancel* cancel)
    {
        return CaptureError(m_api, m_api.srup_job_import_layer(m_job, &source, pixels, strideBytes, lowBits, cancel));
    }

    // ---- tile order -------------------------------------------------------------------------------------------------

    bool TileOrder::Set(std::vector<int32_t> indices)
    {
        std::lock_guard lock(m_mutex);
        m_indices.assign(indices.begin(), indices.end());
        return m_open;
    }

    int32_t TileOrder::Next()
    {
        std::lock_guard lock(m_mutex);
        if (m_indices.empty())
        {
            m_open = false; // the run ends now; a later Set must start another
            return -1;
        }
        int32_t const index = m_indices.front();
        m_indices.pop_front();
        return index;
    }

    void TileOrder::Open()
    {
        std::lock_guard lock(m_mutex);
        m_open = true;
    }

    void TileOrder::Close()
    {
        std::lock_guard lock(m_mutex);
        m_open = false;
    }

    // ---- engine -----------------------------------------------------------------------------------------------------

    namespace
    {
        // Load progress, on the engine thread: posted when it has moved by 1 % or reached the end.
        struct LoadProgress
        {
            std::function<void(std::function<void()>)> post;
            std::shared_ptr<Engine::LoadCallbacks> callbacks;
            double last = -1;

            static void Callback(void* user, double fraction)
            {
                auto* self = static_cast<LoadProgress*>(user);
                if (!self->callbacks->progress) return;
                if (fraction < self->last + 0.01 && fraction < 1.0) return;
                self->last = fraction;
                self->post([callbacks = self->callbacks, fraction] { callbacks->progress(fraction); });
            }
        };

        // A run's callbacks, on the engine thread: they only take the next index or post, as the engine asks.
        struct RunContext
        {
            std::function<void(std::function<void()>)> post;
            std::shared_ptr<TileOrder> order;
            std::shared_ptr<Engine::RunCallbacks> callbacks;

            static int32_t Next(void* user, srup_job*) { return static_cast<RunContext*>(user)->order->Next(); }
            static void Tile(void* user, srup_job*, srup_tile_result const* tile)
            {
                auto* self = static_cast<RunContext*>(user);
                if (!self->callbacks->tile) return;
                self->post([callbacks = self->callbacks, result = *tile] { callbacks->tile(result); });
            }
        };
    }

    Engine::Engine(EngineApi const& api, Post post) : m_api(api), m_post(std::move(post)), m_chooser(std::make_shared<TileChooser>(api)), m_alive(std::make_shared<bool>(true))
    {
        m_worker = std::thread([this] { WorkerMain(); });
    }

    Engine::~Engine()
    {
        *m_alive = false; // posted callbacks still in the UI thread's queue do nothing now
        CancelAll();
        {
            std::lock_guard lock(m_mutex);
            m_tasks.push_back([this] { UnloadOnWorker(true); });
            m_stop = true;
        }
        m_wake.notify_one();
        if (m_worker.joinable()) m_worker.join();
        if (m_fieldsWork.valid()) m_fieldsWork.wait();
        for (auto& [id, token] : m_tokens) m_api.srup_cancel_destroy(token.cancel); // none left in practice
    }

    void Engine::PostToUi(std::function<void()> fn)
    {
        auto alive = m_alive;
        m_post([alive, fn = std::move(fn)] {
            if (*alive) fn();
        });
    }

    void Engine::ReportState(State state)
    {
        PostToUi([this, state] {
            m_uiState = state;
            if (StateChanged) StateChanged(state);
        });
    }

    void Engine::Enqueue(std::function<void()> task)
    {
        {
            std::lock_guard lock(m_mutex);
            m_tasks.push_back(std::move(task));
        }
        m_wake.notify_one();
    }

    bool Engine::CallBlocking(std::function<bool(srup_engine*, uint64_t, wchar_t const*)> const& fn)
    {
        std::mutex done;
        std::condition_variable ran;
        bool finished = false;
        {
            std::lock_guard lock(m_mutex);
            if (m_stop) return false;
            m_tasks.push_back([this, &fn, &done, &ran, &finished] {
                bool const ok = fn(m_engine, m_engine ? m_load : 0, m_engine ? m_transformer.c_str() : L"");
                // After a sticky CUDA error every call answers so, the trim too (else the failed call's scratch is freed).
                if (!ok && m_engine && m_api.srup_engine_trim(m_engine) == SRUP_E_DEVICE_LOST)
                {
                    UnloadOnWorker(true);
                    ReportState(State::Empty);
                }
                std::lock_guard l(done);
                finished = true;
                ran.notify_all();
            });
        }
        m_wake.notify_one();
        // The worker runs everything queued before it stops, so the task runs.
        std::unique_lock l(done);
        ran.wait(l, [&] { return finished; });
        return true;
    }

    void Engine::WorkerMain()
    {
        SetThreadDescription(GetCurrentThread(), L"SR Upscale engine");
        for (;;)
        {
            std::function<void()> task;
            {
                std::unique_lock lock(m_mutex);
                m_wake.wait(lock, [this] { return m_stop || !m_tasks.empty(); });
                if (m_tasks.empty()) return; // stopping, and everything queued has run
                task = std::move(m_tasks.front());
                m_tasks.pop_front();
            }
            task();
        }
    }

    uint64_t Engine::Register(Kind kind, srup_cancel*& token, EngineError& error)
    {
        token = nullptr;
        error = CaptureError(m_api, m_api.srup_cancel_create(&token));
        if (!error.Ok()) return 0;
        std::lock_guard lock(m_mutex);
        uint64_t const id = ++m_nextId;
        m_tokens[id] = Token{kind, token};
        return id;
    }

    void Engine::Unregister(uint64_t id)
    {
        std::lock_guard lock(m_mutex);
        auto it = m_tokens.find(id);
        if (it == m_tokens.end()) return;
        m_api.srup_cancel_destroy(it->second.cancel); // no call uses it any more, and Cancel needs the lock
        m_tokens.erase(it);
    }

    void Engine::Cancel(uint64_t id)
    {
        std::lock_guard lock(m_mutex);
        auto it = m_tokens.find(id);
        if (it != m_tokens.end()) m_api.srup_cancel_request(it->second.cancel);
    }

    void Engine::CancelAll()
    {
        std::lock_guard lock(m_mutex);
        for (auto& [id, token] : m_tokens) m_api.srup_cancel_request(token.cancel);
    }

    EngineError Engine::NoModel()
    {
        EngineError e;
        e.status = SRUP_E_BUSY;
        e.noModel = true;
        e.message = "No model is loaded.";
        return e;
    }

    void Engine::UnloadOnWorker(bool release)
    {
        if (m_engine)
        {
            m_chooser->SetEngine(nullptr);
            m_api.srup_engine_destroy(m_engine);
            m_engine = nullptr;
            m_adapter.clear();
            m_adaptersUsed.clear();
            m_upscaleAdapter.clear();
            ++m_load;
        }
        // The CUDA context goes too, so the process's GPU memory returns to about zero (engine API section 2).
        if (release && m_deviceUsed)
        {
            auto const releaseDevices = [this] {
                for (int32_t device : m_devices) m_api.srup_device_release(device);
            };
            if (m_releaseGuard) m_releaseGuard(releaseDevices);
            else releaseDevices();
            m_deviceUsed = false;
        }
    }

    uint64_t Engine::Load(LoadOptions options, LoadCallbacks callbacks)
    {
        auto shared = std::make_shared<LoadCallbacks>(std::move(callbacks));
        srup_cancel* token = nullptr;
        EngineError error;
        uint64_t const id = Register(Kind::Load, token, error);
        if (!token)
        {
            PostToUi([shared, error] {
                if (shared->done) shared->done(error);
            });
            return 0;
        }
        Enqueue([this, options = std::move(options), shared, token, id] {
            UnloadOnWorker(true);
            EngineError result;
            if (m_api.srup_cancel_requested(token))
                result.status = SRUP_CANCELLED;
            else
            {
                ReportState(State::Loading);
                LoadProgress progress{[this](std::function<void()> fn) { PostToUi(std::move(fn)); }, shared};
                srup_engine_options o{};
                m_api.srup_engine_options_init(&o);
                o.transformer_path = options.transformer.c_str();
                o.vae_path = options.vae.c_str();
                // Every device holds its own copy of the models; the engine shares the tiles of a job between them.
                std::vector<int32_t> devices = options.devices;
                if (devices.empty()) devices.push_back(0);
                o.device = devices.front();
                o.devices = devices.data();
                o.device_count = static_cast<int32_t>(devices.size());
                o.int8 = options.int8;
                o.vae_precision = options.vaePrecision;
                o.progress = &LoadProgress::Callback;
                o.progress_user = &progress;
                m_devices = devices;
                m_deviceUsed = true;
                srup_engine* engine = nullptr;
                srup_status const status = m_api.srup_engine_load(&o, token, &engine);
                result = CaptureError(m_api, status);
                if (status == SRUP_OK)
                {
                    m_engine = engine;
                    m_chooser->SetEngine(engine);
                    m_transformer = options.transformer;
                    ++m_load;
                }
                else
                    UnloadOnWorker(true); // the attempt's CUDA context
            }
            Unregister(id);
            ReportState(m_engine ? State::Ready : State::Empty);
            PostToUi([shared, result] {
                if (shared->done) shared->done(result);
            });
        });
        return id;
    }

    uint64_t Engine::Run(RunRequest request, RunCallbacks callbacks)
    {
        auto shared = std::make_shared<RunCallbacks>(std::move(callbacks));
        srup_cancel* token = nullptr;
        EngineError error;
        uint64_t const id = Register(Kind::Run, token, error);
        if (!token || !request.job)
        {
            if (token) Unregister(id);
            if (error.Ok()) error = CaptureError(m_api, SRUP_E_INVALID_ARGUMENT);
            PostToUi([shared, error] {
                if (shared->done) shared->done(error);
            });
            return 0;
        }
        if (request.order) request.order->Open(); // tiles set from now on go to this run
        Enqueue([this, request = std::move(request), shared, token, id] {
            EngineError result;
            if (!m_engine)
                result = NoModel();
            else if (m_api.srup_cancel_requested(token))
                result.status = SRUP_CANCELLED;
            else
            {
                ReportState(State::Running);
                RunContext context{[this](std::function<void()> fn) { PostToUi(std::move(fn)); }, request.order, shared};
                srup_run_options o{};
                m_api.srup_run_options_init(&o);
                o.tile_pipeline = request.tilePipeline ? 1 : 0;
                if (request.order)
                    o.next_tile = &RunContext::Next;
                else if (!request.tiles.empty())
                {
                    o.tiles = request.tiles.data();
                    o.tile_count = static_cast<int32_t>(request.tiles.size());
                }
                o.on_tile = &RunContext::Tile;
                o.user = &context;
                srup_status status = SRUP_OK;
                if (!request.upscaleAdapter.empty() && request.upscaleAdapter != m_upscaleAdapter)
                {
                    m_upscaleAdapter.clear();
                    status = m_api.srup_engine_set_upscale_adapter(m_engine, request.upscaleAdapter.c_str(), token);
                    if (status == SRUP_OK) m_upscaleAdapter = request.upscaleAdapter;
                }
                if (shared->started) PostToUi([shared] { shared->started(); });
                if (status == SRUP_OK) status = m_api.srup_engine_run(m_engine, request.job->Get(), &o, token);
                result = CaptureError(m_api, status);
                // A sticky CUDA error: the engine refuses further work and must be destroyed (engine API section 4).
                if (status == SRUP_E_DEVICE_LOST) UnloadOnWorker(true);
                ReportState(m_engine ? State::Ready : State::Empty);
            }
            if (request.order) request.order->Close();
            Unregister(id);
            PostToUi([shared, result] {
                if (shared->done) shared->done(result);
            });
        });
        return id;
    }

    std::shared_ptr<srup_adapter_progress> Engine::NewColorProgress() const
    {
        srup_adapter_progress* p = nullptr;
        if (m_api.srup_adapter_progress_create(&p) != SRUP_OK) return nullptr;
        return {p, m_api.srup_adapter_progress_destroy};
    }

    uint64_t Engine::Colorize(ColorizeRequest request, ColorizeCallbacks callbacks)
    {
        bool const valid = request.job != nullptr;
        auto done = std::move(callbacks.done);
        return QueueColors(valid, [this, request = std::move(request), callbacks = std::move(callbacks)](
                                      srup_cancel* token, std::shared_ptr<ChromaPlanes>& chroma) { return ColorizeOnWorker(request, callbacks, token, chroma); },
                           std::move(done));
    }

    uint64_t Engine::FirstColors(FirstColorsRequest request, std::function<void(EngineError const&, std::shared_ptr<ChromaPlanes const>)> done)
    {
        bool const valid = request.picture != nullptr;
        return QueueColors(valid, [this, request = std::move(request)](srup_cancel* token, std::shared_ptr<ChromaPlanes>& chroma) {
            if (EngineError const e = UseAdapterOnWorker(request.adapter, request.officialVae, token); !e.Ok()) return e;
            int32_t const w = m_api.srup_image_width(request.picture.get()), h = m_api.srup_image_height(request.picture.get());
            std::vector<float> rgb = FloatPixels(m_api, request.picture.get());
            if (EngineError const e = HealPending(m_api, request.tone, rgb, w, h); !e.Ok()) return e;
            srup_adapter_info info{};
            m_api.srup_adapter_info_init(&info);
            auto planes = std::make_shared<ChromaPlanes>();
            EngineError e = CaptureError(m_api, m_api.srup_adapter_identify(request.adapter.c_str(), &info));
            if (e.Ok()) e = CaptureError(m_api, m_api.srup_adapter_first_size(&info, w, h, &planes->width, &planes->height));
            if (!e.Ok()) return e;
            planes->ab.resize(size_t(planes->width) * planes->height * 2);
            e = CaptureError(m_api, m_api.srup_engine_colorize_first(m_engine, rgb.data(), w, h, planes->ab.data(), planes->ab.size(), token));
            chroma = std::move(planes);
            return e;
        }, std::move(done));
    }

    uint64_t Engine::QueueColors(bool valid, std::function<EngineError(srup_cancel*, std::shared_ptr<ChromaPlanes>&)> work,
                                 std::function<void(EngineError const&, std::shared_ptr<ChromaPlanes const>)> done)
    {
        srup_cancel* token = nullptr;
        EngineError error;
        uint64_t const id = Register(Kind::Colorize, token, error);
        if (!token || !valid)
        {
            if (token) Unregister(id);
            if (error.Ok()) error = CaptureError(m_api, SRUP_E_INVALID_ARGUMENT);
            PostToUi([done = std::move(done), error] {
                if (done) done(error, nullptr);
            });
            return 0;
        }
        Enqueue([this, work = std::move(work), done = std::move(done), token, id] {
            EngineError result;
            std::shared_ptr<ChromaPlanes> chroma;
            if (!m_engine) result = NoModel();
            else if (m_api.srup_cancel_requested(token)) result.status = SRUP_CANCELLED;
            else
            {
                ReportState(State::Running);
                try
                {
                    result = work(token, chroma);
                }
                catch (std::bad_alloc const&)
                {
                    result = EngineError{};
                    result.status = SRUP_E_HOST_OUT_OF_MEMORY;
                }
                if (!result.Ok()) chroma = nullptr;
                if (result.status == SRUP_E_DEVICE_LOST) UnloadOnWorker(true);
                ReportState(m_engine ? State::Ready : State::Empty);
            }
            Unregister(id);
            PostToUi([done, result, chroma] {
                if (done) done(result, chroma);
            });
        });
        return id;
    }

    // The adapter beside the model, put there at its first use.
    EngineError Engine::UseAdapterOnWorker(std::wstring const& adapter, std::wstring const& officialVae, srup_cancel* token)
    {
        if (m_adapter == adapter) return {};
        m_adapter.clear();
        if (std::find(m_adaptersUsed.begin(), m_adaptersUsed.end(), adapter) == m_adaptersUsed.end()) m_adaptersUsed.push_back(adapter);
        EngineError const e = CaptureError(
            m_api, m_api.srup_engine_set_adapter(m_engine, adapter.c_str(), officialVae.empty() ? nullptr : officialVae.c_str(), token));
        if (e.Ok()) m_adapter = adapter;
        return e;
    }

    EngineError Engine::ColorizeOnWorker(ColorizeRequest const& request, ColorizeCallbacks const& callbacks, srup_cancel* token,
                                         std::shared_ptr<ChromaPlanes>& chroma)
    {
        if (EngineError const e = UseAdapterOnWorker(request.adapter, request.officialVae, token); !e.Ok()) return e;
        // The upscale as it is, before Color fix, Fidelity and Sharpen, which must not need a new run.
        srup_grid const& g = request.job->Grid();
        size_t const pixels = size_t(g.output_width) * g.output_height;
        std::vector<float> rgb(pixels * 3);
        srup_blend_options blend{};
        m_api.srup_blend_options_init(&blend);
        blend.mode = SRUP_BLEND_FINAL;
        blend.format = SRUP_FORMAT_RGB_F32;
        blend.pixels = rgb.data();
        blend.stride = size_t(g.output_width) * 12;
        if (EngineError const e = request.job->Blend(blend, token); !e.Ok()) return e;

        auto planes = std::make_shared<ChromaPlanes>();
        planes->width = g.output_width;
        planes->height = g.output_height;
        planes->ab.resize(pixels * 2);
        struct Context
        {
            Engine* self;
            ColorizeCallbacks const& callbacks;
            ChromaPlanes& planes;
            LiveChroma* live;
            int32_t width, height; // the result's
            srup_rect changed;
            bool begun = false;
        } context{this, callbacks, *planes, request.live.get(), g.output_width, g.output_height, {}};
        srup_adapter_run_options o{};
        m_api.srup_adapter_run_options_init(&o);
        o.tiling = request.tiling;
        o.focus_x = request.focusX;
        o.focus_y = request.focusY;
        o.progress = request.progress.get();
        if (request.first)
        {
            o.first_ab = request.first->planes.data();
            o.first_width = request.first->width;
            o.first_height = request.first->height;
        }
        o.user = &context;
        o.on_step = [](void* user, int32_t done, int32_t total) {
            auto& c = *static_cast<Context*>(user);
            c.planes.tiles = total - 1;
            if (c.live && !std::exchange(c.begun, true)) c.changed = {0, 0, c.width, c.height};
            if (c.callbacks.step) c.self->PostToUi([step = c.callbacks.step, done, total, changed = c.changed] { step(done, total, changed); });
        };
        if (request.live)
            o.on_colors = [](void* user, srup_adapter_colors const* p) {
                auto& c = *static_cast<Context*>(user);
                if (!c.live) return;
                int64_t const w = p->full_width, h = p->full_height;
                size_t const n = size_t(w) * h;
                srup_rect const r = p->rect;
                try
                {
                    std::unique_lock writing(c.live->mutex);
                    ChromaPlanes& to = c.live->planes;
                    if (to.ab.empty()) to.ab.resize(n * 2);
                    to.width = int32_t(w);
                    to.height = int32_t(h);
                    for (int32_t y = 0; y < r.height; ++y)
                    {
                        size_t const at = size_t(r.y + y) * w + r.x, from = size_t(y) * r.width;
                        std::copy_n(p->a + from, r.width, to.ab.data() + at);
                        std::copy_n(p->b + from, r.width, to.ab.data() + n + at);
                    }
                }
                catch (std::bad_alloc const&)
                {
                    c.live = nullptr; // no memory for a preview: the colours come at the end
                    c.changed = {};
                    return;
                }
                // in the result's pixels: a small picture is coloured larger
                int32_t const x0 = int32_t(int64_t(r.x) * c.width / w), y0 = int32_t(int64_t(r.y) * c.height / h);
                int32_t const x1 = int32_t((int64_t(r.x + r.width) * c.width + w - 1) / w), y1 = int32_t((int64_t(r.y + r.height) * c.height + h - 1) / h);
                c.changed = {x0, y0, x1 - x0, y1 - y0};
            };
        EngineError const e = CaptureError(m_api, m_api.srup_engine_colorize(m_engine, rgb.data(), g.output_width, g.output_height, &o,
                                                                             planes->ab.data(), planes->ab.size(), token));
        if (!e.Ok()) return e;
        if (request.finish) request.finish(*planes);
        chroma = std::move(planes);
        return e;
    }

    uint64_t Engine::MakeFields(FieldsRequest request, std::function<void(EngineError const&, Fields const&)> done, PendingFields* pending)
    {
        auto promise = std::make_shared<std::promise<Fields>>();
        if (pending) *pending = promise->get_future().share();
        srup_cancel* token = nullptr;
        EngineError error;
        uint64_t const id = Register(Kind::Fields, token, error);
        if (!token || !request.picture)
        {
            if (token) Unregister(id);
            if (error.Ok()) error = CaptureError(m_api, SRUP_E_INVALID_ARGUMENT);
            promise->set_value(nullptr);
            PostToUi([done = std::move(done), error] {
                if (done) done(error, nullptr);
            });
            return 0;
        }
        Enqueue([this, request = std::move(request), done = std::move(done), promise, token, id] {
            // Told on the UI thread first: whoever waits for the fields there has them before what is made with them.
            std::function<void(EngineError, Fields const&)> finish = [this, done, promise](EngineError e, Fields const& fields) {
                e.pass = true;
                PostToUi([done, e, fields] {
                    if (done) done(e, fields);
                });
                promise->set_value(fields);
            };
            EngineError result;
            auto fields = std::make_shared<AdapterFields>();
            auto seen = std::make_shared<std::vector<float>>(), made = std::make_shared<std::vector<float>>();
            if (!m_engine) result = NoModel();
            else if (m_api.srup_cancel_requested(token)) result.status = SRUP_CANCELLED;
            else
            {
                ReportState(State::Running);
                try
                {
                    result = PassOnWorker(request, token, *seen, *made, *fields);
                }
                catch (std::bad_alloc const&)
                {
                    result = EngineError{};
                    result.status = SRUP_E_HOST_OUT_OF_MEMORY;
                }
                if (result.status == SRUP_E_DEVICE_LOST) UnloadOnWorker(true);
                ReportState(m_engine ? State::Ready : State::Empty);
            }
            Unregister(id);
            if (!result.Ok()) return finish(result, nullptr);
            if (m_fieldsWork.valid()) m_fieldsWork.wait();
            m_fieldsWork = std::async(std::launch::async, [this, request, fields, seen, made, finish]() mutable {
                EngineError e;
                try
                {
                    e = FieldsFromPass(request, *seen, *made, *fields);
                }
                catch (std::bad_alloc const&)
                {
                    e = EngineError{};
                    e.status = SRUP_E_HOST_OUT_OF_MEMORY;
                }
                finish(e, e.Ok() ? Fields(fields) : Fields());
                // m_fieldsWork holds this closure until the next pass: not the picture, the job and the pass with it.
                finish = nullptr;
                request = {};
                seen.reset();
                made.reset();
                fields.reset();
            });
        });
        return id;
    }

    EngineError Engine::PassOnWorker(FieldsRequest const& request, srup_cancel* token, std::vector<float>& seen, std::vector<float>& made,
                                     AdapterFields& fields)
    {
        if (EngineError const e = UseAdapterOnWorker(request.adapter, request.officialVae, token); !e.Ok()) return e;
        int32_t const w = m_api.srup_image_width(request.picture.get()), h = m_api.srup_image_height(request.picture.get());
        std::vector<float> rgb = FloatPixels(m_api, request.picture.get());
        if (EngineError const e = HealPending(m_api, request.tone, rgb, w, h); !e.Ok()) return e;
        fields.info = request.info;
        fields.ownTint = request.grey && request.info.kind == SRUP_ADAPTER_TONE;
        // The size of the pass, until FieldsFromPass puts that of the fields there.
        if (EngineError const e = CaptureError(m_api, m_api.srup_adapter_first_size(&request.info, w, h, &fields.width, &fields.height)); !e.Ok()) return e;
        seen.resize(size_t(fields.width) * fields.height * 3);
        made.resize(seen.size());
        if (request.grey && request.info.kind == SRUP_ADAPTER_TONE)
        {
            m_api.srup_tone_tint_init(&fields.tint);
            if (EngineError const e = CaptureError(m_api, m_api.srup_tone_measure_tint(&request.info, rgb.data(), w, h, &fields.tint)); !e.Ok()) return e;
        }
        return CaptureError(m_api, m_api.srup_engine_adapter_pass(m_engine, rgb.data(), w, h, request.grey ? 1 : 0, seen.data(), made.data(),
                                                                  seen.size(), token));
    }

    EngineError Engine::FieldsFromPass(FieldsRequest const& request, std::vector<float> const& seen, std::vector<float> const& made,
                                       AdapterFields& fields) const
    {
        int32_t const w = fields.width, h = fields.height;
        int32_t planes = 0;
        if (EngineError const e = CaptureError(m_api, m_api.srup_adapter_fields_size(&request.info, w, h, &fields.width, &fields.height, &planes)); !e.Ok())
            return e;
        fields.planes.resize(size_t(fields.width) * fields.height * planes);
        bool const curve = request.info.kind != SRUP_ADAPTER_TONE;
        if (curve) m_api.srup_restore_curve_init(&fields.curve);
        if (EngineError const e = CaptureError(m_api, m_api.srup_adapter_make_fields(&request.info, seen.data(), made.data(), w, h, fields.planes.data(),
                                                                                     fields.planes.size(), curve ? &fields.curve : nullptr));
            !e.Ok())
            return e;
        if (request.sha256) fields.sha256 = request.sha256();
        return {};
    }

    void Engine::KeepAdapters(std::vector<std::wstring> files)
    {
        Enqueue([this, files = std::move(files)] {
            if (std::all_of(m_adaptersUsed.begin(), m_adaptersUsed.end(),
                            [&](std::wstring const& used) { return std::find(files.begin(), files.end(), used) != files.end(); }))
                return;
            if (m_engine) m_api.srup_engine_set_adapter(m_engine, nullptr, nullptr, nullptr);
            m_adapter.clear();
            m_adaptersUsed.clear();
        });
    }

    void Engine::Eject(std::function<void()> done)
    {
        CancelAll(); // a load stops between tensors, a run at its next cancellation point
        Enqueue([this, done = std::move(done)] {
            UnloadOnWorker(true);
            ReportState(State::Empty);
            if (done) PostToUi(done);
        });
    }

    void Engine::Trim()
    {
        Enqueue([this] {
            if (m_engine) m_api.srup_engine_trim(m_engine);
        });
    }

    void Engine::QueryMemory(std::function<void(ModelMemory const&, EngineError const&)> done)
    {
        Enqueue([this, done = std::move(done)] {
            ModelMemory memory;
            memory.total.size = sizeof(memory.total);
            EngineError result = m_engine ? CaptureError(m_api, m_api.srup_engine_get_memory(m_engine, &memory.total)) : NoModel();
            // Each device by slot; the sum above is what counts if the engine cannot say.
            int32_t slots = 0;
            if (result.Ok() && m_api.srup_engine_get_device_count(m_engine, &slots) == SRUP_OK)
                for (int32_t slot = 0; slot < slots; ++slot)
                {
                    DeviceMemory d;
                    d.memory.size = sizeof(d.memory);
                    if (m_api.srup_engine_get_device_memory(m_engine, slot, &d.device, &d.memory) != SRUP_OK)
                    {
                        memory.devices.clear();
                        break;
                    }
                    memory.devices.push_back(d);
                }
            PostToUi([done, memory = std::move(memory), result] {
                if (done) done(memory, result);
            });
        });
    }
}
