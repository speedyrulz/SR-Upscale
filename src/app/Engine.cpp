#include <windows.h>

#include <algorithm>
#include <chrono>
#include <set>

#include "Adapters.h"
#include "ColorMatch.h"
#include "Engine.h"
#include "ObjectFinder.h"
#include "GrayStrokes.h"
#include "StrokesOnGrey.h"
#include "StrokeWishes.h"
#include "TouchPanel.h" // IsGray
#include "TileJoin.h"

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
            int32_t const h = api.srup_image_height(image);
            size_t const row = size_t(api.srup_image_width(image)) * 3;
            std::vector<float> rgb(row * h);
            ParallelFor(h, [&](int32_t a, int32_t b) {
                for (size_t i = a * row, end = b * row; i < end; ++i) rgb[i] = float(bytes[i]) / 255.0f;
            });
            return rgb;
        }

        // What a network looks at ends at black and at white; the steps before it go on past them.
        void Cut(std::vector<float>& rgb)
        {
            constexpr size_t kPart = size_t(1) << 14;
            ParallelFor(int32_t((rgb.size() + kPart - 1) / kPart), [&](int32_t a, int32_t b) {
                for (size_t i = a * kPart, end = std::min(b * kPart, rgb.size()); i < end; ++i) rgb[i] = std::clamp(rgb[i], 0.0f, 1.0f);
            });
        }

        // What the colorizers are given: the tones as the adapter recovers them, whatever the sliders say, so that a slider
        // never makes the colours stale.
        void HealInFull(EngineApi const& api, std::shared_ptr<AdapterFields const> const& tone, std::vector<float>& rgb, int32_t w, int32_t h)
        {
            ApplyToneStep({api.srup_tone_apply, tone, 1.0, 1.0}, rgb.data(), w, h, {});
        }

        // The same with the fields of a pass queued before (ready, or in a moment), if there is one. Neither cuts what it gives.
        EngineError HealPending(EngineApi const& api, Engine::PendingFields const& pending, std::vector<float>& rgb, int32_t w, int32_t h)
        {
            EngineError none;
            if (!pending.valid()) return none;
            Engine::Fields const tone = pending.get();
            if (tone) HealInFull(api, tone, rgb, w, h);
            else none.status = SRUP_CANCELLED; // that pass has said why
            return none;
        }

        // The touch-up's sliders for the tones, on the request's photo at any size.
        EngineError TouchTones(EngineApi const& api, Engine::FieldsRequest const& request, std::vector<float>& rgb, int32_t w, int32_t h)
        {
            EngineError e;
            if (!request.touch || !request.touch->touch.tones.Before()) return e;
            std::shared_ptr<srup_touch_measure const> const light = request.light->Of(api, *request.picture, e);
            return e.Ok() ? ApplyTouchTones(api, *light, request.touch->touch.tones, rgb.data(), w, h) : e;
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

    EngineImage HealedImage(EngineApi const& api, EngineImage const& picture, std::shared_ptr<AdapterFields const> const& tone, EngineError& error)
    {
        int32_t const w = api.srup_image_width(picture.get()), h = api.srup_image_height(picture.get());
        std::vector<float> rgb = FloatPixels(api, picture.get());
        HealInFull(api, tone, rgb, w, h);
        Cut(rgb);
        std::vector<uint8_t> bytes(rgb.size());
        ParallelFor(h, [&](int32_t a, int32_t b) {
            for (size_t i = size_t(a) * w * 3, end = size_t(b) * w * 3; i < end; ++i) bytes[i] = uint8_t(std::clamp(rgb[i] * 255.0f + 0.5f, 0.0f, 255.0f));
        });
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

    EngineJob::EngineJob(EngineApi const& api) : m_api(api)
    {
        static std::atomic<uint64_t> last{0};
        m_id = ++last;
    }

    std::shared_ptr<EngineJob> EngineJob::Create(EngineApi const& api, EngineImage image, srup_job_settings settings, EngineError& error,
                                                 std::shared_ptr<EngineJob> first, std::shared_ptr<TileChooser const> chooser, bool keepTiling)
    {
        std::shared_ptr<EngineJob> job(new EngineJob(api));
        if (chooser)
        {
            job->m_decided = chooser->Decisions(); // before it is asked
            if (!keepTiling)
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

    std::shared_ptr<EngineJob> EngineJob::Planned(std::shared_ptr<EngineJob> const& first, EngineError& error, EngineJob const* like, int32_t scale)
    {
        std::shared_ptr<EngineJob> job(new EngineJob(first->m_api));
        srup_grid const& g = first->m_grid;
        job->m_first = first;
        job->m_chooser = first->m_chooser;
        srup_tiling const tiling = like ? like->m_grid.tiling : job->m_chooser ? job->m_chooser->Choose(g.output_width, g.output_height, scale) : g.tiling;
        job->m_grid.size = sizeof(srup_grid);
        error = CaptureError(first->m_api, first->m_api.srup_grid_compute_ex(g.output_width, g.output_height, scale, g.overlap, tiling, &job->m_grid));
        return error.Ok() ? job : nullptr;
    }

    std::shared_ptr<EngineJob> EngineJob::CreateFiner(EngineApi const& api, EngineImage image, srup_job_settings settings, int32_t width, int32_t height, int32_t shrink,
                                                      EngineError& error, std::shared_ptr<EngineJob> first)
    {
        std::shared_ptr<EngineJob> job(new EngineJob(api));
        settings.scale = 1;
        settings.tiling = SRUP_TILING_AREA;
        settings.upscale_adapter[0] = 0;
        error = CaptureError(api, api.srup_job_create_finer(image.get(), &settings, width, height, shrink, &job->m_job));
        if (!error.Ok()) return {};
        job->m_image = std::move(image);
        job->m_first = std::move(first);
        job->m_grid.size = sizeof(srup_grid);
        error = CaptureError(api, api.srup_job_get_grid(job->m_job, &job->m_grid));
        return error.Ok() ? job : nullptr;
    }

    std::shared_ptr<EngineJob> EngineJob::PlannedFiner(std::shared_ptr<EngineJob> const& first, int32_t width, int32_t height, int32_t shrink, EngineError& error)
    {
        std::shared_ptr<EngineJob> job(new EngineJob(first->m_api));
        job->m_first = first;
        job->m_grid.size = sizeof(srup_grid);
        error = CaptureError(first->m_api, first->m_api.srup_grid_compute_finer(width, height, shrink, first->m_grid.overlap, &job->m_grid));
        return error.Ok() ? job : nullptr;
    }

    EngineError EngineJob::HoldColors(AdapterFields const& paint, srup_adapter_info const* tiles, std::vector<float> const* held)
    {
        srup_color_hold hold{};
        m_api.srup_color_hold_init(&hold);
        hold.ab = held ? held->data() : paint.planes.data();
        hold.width = paint.width;
        hold.height = paint.height;
        if (tiles) hold.sigma = tiles->numbers[0], hold.gain = tiles->numbers[1];
        EngineError const e = CaptureError(m_api, m_api.srup_job_hold_colors(m_job, &hold));
        if (e.Ok()) m_holdReach = int32_t(std::ceil(2.5f * hold.sigma)) + 32;
        return e;
    }

    EngineError EngineJob::HoldHints(std::shared_ptr<TouchHints const> hints)
    {
        if (!hints || hints->Blocks().empty()) return {};
        std::vector<srup_hint_part> parts;
        for (TouchHints::Block const& b : hints->Blocks()) parts.push_back({{b.at.x, b.at.y, b.at.w, b.at.h}, b.weight.data()});
        srup_hint_hold hold{};
        m_api.srup_hint_hold_init(&hold);
        hold.width = int32_t(hints->Input().w);
        hold.height = int32_t(hints->Input().h);
        hold.count = int32_t(parts.size());
        hold.parts = parts.data();
        EngineError const e = CaptureError(m_api, m_api.srup_job_hold_hints(m_job, &hold));
        if (e.Ok()) m_hints = std::move(hints);
        return e;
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

    std::shared_ptr<srup_tile const> EngineJob::ShareTile(int32_t index) const
    {
        srup_tile* tile = nullptr;
        if (!TileDone(index) || m_api.srup_job_share_tile(m_job, index, &tile) != SRUP_OK) return nullptr;
        return {tile, [destroy = m_api.srup_tile_destroy](srup_tile const* t) { destroy(const_cast<srup_tile*>(t)); }};
    }

    bool EngineJob::TakeTile(int32_t index, srup_tile const& tile) { return m_job && m_api.srup_job_take_tile(m_job, index, &tile) == SRUP_OK; }

    EngineError EngineJob::KeepOutside(std::shared_ptr<EngineJob> before, std::vector<float> const& mask, int32_t w, int32_t h)
    {
        EngineError const e = CaptureError(m_api, m_api.srup_job_keep_outside(m_job, before->m_job, mask.data(), w, h));
        if (!e.Ok()) return e;
        m_before = std::move(before);
        m_around = {mask, w, h};
        if (m_grid.tiling == SRUP_TILING_WHOLE && m_api.srup_job_tile_share(m_job, 0, &m_share) != SRUP_OK) m_share = 1;
        m_touched.assign(size_t(m_grid.tile_count), 0);
        for (int32_t i = 0; i < m_grid.tile_count; ++i)
        {
            srup_tile_info info{};
            info.size = sizeof(info);
            if (m_api.srup_grid_tile(&m_grid, i, 0, &info) != SRUP_OK) continue;
            srup_rect const& r = info.output;
            auto const from = [](int32_t at, int32_t all, int32_t n) { return std::max(int32_t(int64_t(at) * n / all) - 1, 0); };
            auto const to = [](int32_t at, int32_t all, int32_t n) { return std::min(int32_t(int64_t(at) * n / all) + 2, n); };
            for (int32_t y = from(r.y, m_grid.output_height, h), y1 = to(r.y + r.height, m_grid.output_height, h); y < y1 && !m_touched[i]; ++y)
                for (int32_t x = from(r.x, m_grid.output_width, w), x1 = to(r.x + r.width, m_grid.output_width, w); x < x1; ++x) m_touched[i] |= mask[size_t(y) * w + x] > 0;
        }
        return e;
    }

    int32_t EngineJob::GoOn(EngineJob const& earlier)
    {
        int32_t tiles = 0;
        if (!m_job || !m_before || TilesDone() == m_grid.tile_count) return 0;
        if (earlier.m_job && earlier.m_before && m_api.srup_job_go_on(m_job, earlier.m_job, &tiles) != SRUP_OK) tiles = 0;
        m_share = 1;
        for (int32_t i = 0; i < m_grid.tile_count && m_share == 1; ++i)
            if (!TileDone(i) && m_api.srup_job_tile_share(m_job, i, &m_share) != SRUP_OK) m_share = 1;
        return tiles;
    }

    int32_t EngineJob::TilesFor(int32_t index) const { return TileDone(index) ? 0 : m_before && m_touched[size_t(index)] && !m_before->TileDone(index) ? 2 : 1; }

    int32_t EngineJob::TilesToCome() const
    {
        if (!m_before) return m_grid.tile_count - TilesDone();
        int32_t count = 0;
        for (int32_t i = 0; i < m_grid.tile_count; ++i) count += TilesFor(i);
        return count;
    }

    uint64_t EngineJob::TileBytes(int32_t index) const
    {
        srup_tile_info info{};
        info.size = sizeof(info);
        if (m_api.srup_grid_tile(&m_grid, index, 0, &info) != SRUP_OK) return 0;
        return uint64_t(info.output.width) * uint64_t(info.output.height) * (IsFiner() ? 7 : 6); // (its grain)
    }

    EngineError EngineJob::Blend(srup_blend_options const& options, srup_cancel* cancel) const
    {
        return CaptureError(m_api, JoinTilesBy(m_api.srup_job_blend, m_job, &options, cancel));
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
        if (!release) return;
        auto const releaseDevices = [this](std::vector<int32_t> const& others) {
            std::set<int32_t> used(others.begin(), others.end());
            if (m_deviceUsed) used.insert(m_devices.begin(), m_devices.end());
            for (int32_t device : used) m_api.srup_device_release(device);
            m_deviceUsed = false;
        };
        if (m_releaseGuard) m_releaseGuard(releaseDevices);
        else releaseDevices({});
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
            Cut(rgb);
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
                    if (request.lines) result = LinesOnWorker(request, token, *fields);
                    else result = PassOnWorker(request, token, *seen, *made, *fields);
                    if (result.Ok() && !request.lines && RedrawsPhoto(request.info)) // the card is needed again: what lies between is done here too
                    {
                        result = FieldsFromPass(request, *seen, *made, *fields);
                        if (result.Ok()) result = DrawOnWorker(request, token, *fields);
                    }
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
            if (fields->drawn || request.lines) return finish(result, fields);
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
                                     AdapterFields& fields, std::vector<float> const* strokes)
    {
        int32_t const w = m_api.srup_image_width(request.picture.get()), h = m_api.srup_image_height(request.picture.get());
        if (EngineError const e = UseAdapterOnWorker(request.adapter, request.officialVae, token); !e.Ok()) return e;
        if (EngineError e; request.touch && request.touch->touch.tones.Before() && request.info.kind != SRUP_ADAPTER_TONE)
            if (request.light->Of(m_api, *request.picture, e); !e.Ok()) return e; // now, while there is no other buffer of the photo's size
        std::vector<float> rgb = FloatPixels(m_api, request.picture.get());
        if (EngineError const e = HealPending(m_api, request.tone, rgb, w, h); !e.Ok()) return e;
        if (request.info.kind != SRUP_ADAPTER_TONE)
            if (EngineError const e = TouchTones(m_api, request, rgb, w, h); !e.Ok()) return e;
        Cut(rgb);
        fields.info = request.info;
        fields.ownTint = request.grey && request.info.kind == SRUP_ADAPTER_TONE;
        // The size of the pass, until FieldsFromPass puts that of the fields there.
        if (EngineError const e = CaptureError(m_api, m_api.srup_adapter_first_size(&request.info, w, h, &fields.width, &fields.height)); !e.Ok()) return e;
        if (request.info.kind == SRUP_ADAPTER_STROKES) return StrokesOnWorker(request, token, rgb, w, h, fields);
        seen.resize(size_t(fields.width) * fields.height * 3);
        made.resize(seen.size());
        if (request.grey && request.info.kind == SRUP_ADAPTER_TONE)
        {
            m_api.srup_tone_tint_init(&fields.tint);
            if (EngineError const e = CaptureError(m_api, m_api.srup_tone_measure_tint(&request.info, rgb.data(), w, h, &fields.tint)); !e.Ok()) return e;
        }
        if (strokes)
            return CaptureError(m_api, m_api.srup_engine_paint_strokes(m_engine, rgb.data(), w, h, strokes->data(), seen.data(), made.data(), seen.size(), token));
        return CaptureError(m_api, m_api.srup_engine_adapter_pass(m_engine, rgb.data(), w, h, request.grey ? 1 : 0, seen.data(), made.data(),
                                                                  seen.size(), token));
    }

    // A photo colored from black and white, with strokes on it: colored without them, which is kept for the next stroke, and with them. Of the second
    // only the painted thing is taken over, its colors and, of one that is drawn anew, its drawing; all the rest is the first, as it was.
    EngineError Engine::LinesOnWorker(FieldsRequest const& request, srup_cancel* token, AdapterFields& fields)
    {
        auto const stop = [&] { return m_api.srup_cancel_requested(token) != 0; };
        bool const draws = RedrawsPhoto(request.info);
        std::shared_ptr<Unpainted> const kept = request.unpainted ? request.unpainted : std::make_shared<Unpainted>();
        if (!kept->fields && request.before.valid()) kept->fields = request.before.get(); // (none: it was stopped)
        FieldsRequest plain = request;
        plain.lines = false;
        int drawings = 1, drawn = 0; // each has about as many tiles as the other
        auto const step = [&](FieldsRequest& of) {
            of.step = [to = request.step, drawings, drawn](int32_t done, int32_t total) {
                if (to) to(drawn * total + done, drawings * total);
            };
        };
        EngineError e;
        auto last = std::chrono::steady_clock::now();
        std::array<float, 6> took{};
        auto const lap = [&](size_t i) {
            auto const now = std::chrono::steady_clock::now();
            took[i] = std::chrono::duration<float, std::milli>(now - std::exchange(last, now)).count();
        };
        if (!kept->fields)
        {
            if (draws) drawings = 2, step(plain);
            if (!kept->colored)
            {
                auto made = std::make_shared<AdapterFields>();
                std::vector<float> seen, out;
                if (e = PassOnWorker(plain, token, seen, out, *made); !e.Ok()) return e;
                if (e = FieldsFromPass(plain, seen, out, *made); !e.Ok()) return e;
                kept->colored = made;
            }
            auto made = std::make_shared<AdapterFields>(*kept->colored);
            if (draws)
                if (e = DrawOnWorker(plain, token, *made, kept.get()); !e.Ok()) return e;
            kept->colored = nullptr;
            kept->fields = made;
            drawn = drawings - 1;
        }
        lap(0);
        AdapterFields const& before = *kept->fields;
        fields = before; // its tones, its curve and how its tiles are drawn, too: they are of the whole photo
        fields.strokes = std::make_shared<PaintedStrokes const>(PaintedStrokes{request.touch->touch.actions, request.place});
        if (stop()) return CaptureError(m_api, SRUP_CANCELLED);

        // The strokes on the photo, at the size of the pass that sees them.
        TouchPlace place = request.place;
        int32_t w = 0, h = 0;
        if (e = CaptureError(m_api, m_api.srup_adapter_first_size(&request.info, m_api.srup_image_width(request.picture.get()), m_api.srup_image_height(request.picture.get()), &w, &h)); !e.Ok())
            return e;
        place.input = {uint32_t(w), uint32_t(h)};
        FoundAs const painted = Findable(request.touch->touch.actions);
        SeenStrokes const strokes = SeenStrokesOf(painted.actions, place, stop);
        if (stop()) return CaptureError(m_api, SRUP_CANCELLED);
        if (!strokes.Any()) return e; // nothing of them can be seen
        // The colors that a signal gives for the photo with these planes on it (srup_engine_paint_strokes), only as one that paints.
        size_t const n = size_t(w) * h;
        auto const answer = [&](std::wstring const& by, srup_adapter_info const& info, std::vector<float> const& shown, std::vector<float>& planes) -> EngineError {
            FieldsRequest only = plain;
            only.adapter = by, only.info = info;
            if (RedrawsPhoto(info)) std::fill(std::begin(only.info.numbers) + 1, std::end(only.info.numbers), 0.0f);
            only.sha256 = nullptr;
            only.grey = true;
            AdapterFields colored;
            std::vector<float> seen, out;
            if (EngineError const f = PassOnWorker(only, token, seen, out, colored, &shown); !f.Ok()) return f;
            if (EngineError const f = FieldsFromPass(only, seen, out, colored); !f.Ok()) return f;
            if (colored.width != before.width || colored.height != before.height || colored.width != w || colored.height != h || colored.planes.size() < 2 * n)
                return CaptureError(m_api, SRUP_E_MISMATCH);
            planes = std::move(colored.planes);
            return {};
        };
        // Those of a color on the photo as it is, by the look itself.
        // Pale ones are asked for stronger, by one that has learned strokes; everything else goes by the picked colors.
        bool const raises = !strokes.colors.empty() && request.info.strokes_shown > 0 && AnyRaised(strokes.list);
        std::vector<float> const asked = raises ? SeenStrokesOf(Raised(painted.actions), place, stop).colors : strokes.colors;
        if (stop()) return CaptureError(m_api, SRUP_CANCELLED);
        if (!asked.empty() && (kept->painting.empty() || kept->painted != asked))
        {
            kept->painting.clear();
            if (e = answer(request.adapter, request.info, asked, kept->painting); !e.Ok()) return e;
            kept->painted = asked;
        }
        // Gray ones on the photo in the tone, by the signal that finds what they are on.
        std::shared_ptr<GrayPasses> const grays = request.grays ? request.grays : std::make_shared<GrayPasses>();
        if (!strokes.gray.empty())
        {
            bool const own = request.grayBy.empty();
            std::wstring const& by = own ? request.adapter : request.grayBy;
            srup_adapter_info const& info = own ? request.info : request.grayInfo;
            if (!FindsGray(info.id) && grays->without.empty())
                if (e = answer(by, info, TonedPlanes({}, n, info.strokes_shown), grays->without); !e.Ok()) return e;
            if (grays->with.empty() || grays->covered != strokes.gray)
            {
                grays->with.clear();
                if (e = answer(by, info, TonedPlanes(strokes.gray, n, info.strokes_shown), grays->with); !e.Ok()) return e;
                grays->covered = strokes.gray;
            }
        }
        lap(1);

        std::vector<PlaneColor> colors;
        for (TouchActionPtr const& a : strokes.list)
            if (PlaneColor const c{a->a / 100.0f, a->b / 100.0f}; HasColor(a->tool) && !IsGray({a->a, a->b}, a->light) && std::find(colors.begin(), colors.end(), c) == colors.end()) colors.push_back(c);
        std::vector<PlaneColor> const gray{{kGrayMark, 0}};
        // How light each of them was picked: mostly one lightness for a color, the first one first.
        std::vector<std::vector<int16_t>> lights(colors.size());
        std::vector<std::vector<std::vector<float>>> seenBy(colors.size());
        bool match = false;
        for (TouchActionPtr const& a : strokes.list)
            if (auto const c = std::find(colors.begin(), colors.end(), PlaneColor{a->a / 100.0f, a->b / 100.0f}); HasColor(a->tool) && c != colors.end())
                if (auto& of = lights[size_t(c - colors.begin())]; std::find(of.begin(), of.end(), a->light) == of.end()) of.push_back(a->light), match = match || a->light >= 0;
        LastStroke const last_on(strokes.list, place, stop);
        std::vector<PaintedPiece> pieces;
        std::vector<LaidPiece> lie;
        std::vector<PickedColor> picked;
        for (size_t t = 0; t < strokes.turns.size(); ++t)
        {
            bool const g = strokes.turns[t].gray;
            std::vector<size_t> which, lasts; // of the pieces from `begins` on
            size_t const begins = pieces.size();
            std::vector<PaintedPiece> found = PiecesOf(strokes.turns[t].planes, w, h, g ? gray : colors, &which);
            for (size_t k = 0; k < found.size(); ++k)
            {
                auto const add = [&](PaintedPiece&& p, int16_t light) {
                    PickedColor c = g ? PickedColor{} : PickedColor{colors[which[k]].a, colors[which[k]].b, light < 0 ? -1.0f : light / 100.0f};
                    if (!g)
                    {
                        auto const [a, b] = painted.Picked(int16_t(std::lround(c.a * 100)), int16_t(std::lround(c.b * 100)));
                        c.a = a / 100.0f, c.b = b / 100.0f;
                        if (raises) c.raise = RaiseOf(a, b, light);
                    }
                    // Of two that are on one thing the one that was painted last wins.
                    size_t const last = match && !g ? last_on(int16_t(std::lround(colors[which[k]].a * 100)), int16_t(std::lround(colors[which[k]].b * 100)), light, p) : 0;
                    size_t at = pieces.size();
                    for (; at > begins && lasts[at - 1 - begins] > last; --at) {}
                    lasts.insert(lasts.begin() + ptrdiff_t(at - begins), last);
                    pieces.insert(pieces.begin() + ptrdiff_t(at), std::move(p)), picked.insert(picked.begin() + ptrdiff_t(at), c), lie.push_back({{}, g, int32_t(t)});
                };
                if (g || lights[which[k]].size() < 2)
                {
                    add(std::move(found[k]), g ? int16_t(-1) : lights[which[k]].front());
                    continue;
                }
                // Several: each part by itself, a trace of one with the largest.
                std::vector<int16_t> const& of = lights[which[k]];
                std::vector<std::vector<float>>& seen = seenBy[which[k]];
                if (seen.empty()) seen = SeenByLight(strokes.list, int16_t(std::lround(colors[which[k]].a * 100)), int16_t(std::lround(colors[which[k]].b * 100)), of, place, stop);
                std::vector<PaintedPiece> parts(of.size(), PaintedPiece(n));
                std::vector<size_t> count(of.size());
                for (size_t i = 0; i < n; ++i)
                {
                    if (!found[k][i]) continue;
                    size_t best = 0;
                    for (size_t l = 1; l < of.size(); ++l)
                        if (seen[l][i] > seen[best][i]) best = l;
                    parts[best][i] = 1, ++count[best];
                }
                size_t const most = size_t(std::max_element(count.begin(), count.end()) - count.begin());
                for (size_t l = 0; l < of.size(); ++l)
                    if (l != most && count[l] && count[l] < 8)
                        for (size_t i = 0; i < n; ++i) parts[most][i] |= std::exchange(parts[l][i], uint8_t(0));
                for (size_t l = 0; l < of.size(); ++l)
                    if (l == most || count[l] >= 8) add(std::move(parts[l]), of[l]);
            }
        }
        std::vector<PieceArea> areas;
        if (e = ThingsOnWorker(request, pieces, w, h, areas, stop); !e.Ok()) return e;
        lap(2);
        for (size_t i = 0; i < pieces.size(); ++i) lie[i].covers = std::move(pieces[i]);
        bool const lays = match || !strokes.gray.empty(); // gray ones leave a line around the thing, too
        LaidInOrder laid = LayInOrder(before.planes.data(), kept->painting.data(), grays->without.empty() ? nullptr : grays->without.data(), grays->with.data(), w, h, lie, areas, stop, lays, MasksOnCard());
        if (laid.planes.empty() || stop()) return CaptureError(m_api, SRUP_CANCELLED);
        std::shared_ptr<PhotoLighter const> lighter;
        std::string matched;
        if (lays)
        {
            if (kept->photo.empty())
            {
                std::vector<uint8_t> const small = ResizeRgb8(m_api.srup_image_rgb8(request.picture.get()), m_api.srup_image_width(request.picture.get()), m_api.srup_image_height(request.picture.get()),
                                                              {0, 0, double(m_api.srup_image_width(request.picture.get())), double(m_api.srup_image_height(request.picture.get()))}, w, h);
                std::vector<float> photo(small.size());
                std::transform(small.begin(), small.end(), photo.begin(), [](uint8_t v) { return v / 255.0f; });
                if (request.tone.valid())
                    if (Fields const tone = request.tone.get()) HealInFull(m_api, tone, photo, w, h);
                if (e = TouchTones(m_api, request, photo, w, h); !e.Ok()) return e;
                Cut(photo);
                kept->photo = std::move(photo);
            }
            std::shared_ptr<SoftCard> const card = request.card ? request.card : std::make_shared<SoftCard>();
            if (request.card && !m_devices.empty()) (void)card->Open(m_devices.front(), request.releases); // (when that fails, a processor does it)
            if (e = MatchColors(card, kept->photo.data(), before.planes.data(), kept->painting.data(), w, h, lie, picked, request.touch->edge, laid, lighter, &matched); !e.Ok()) return e;
        }
        std::vector<float> const& mask = laid.mask;
        lap(3);
        fields.strokesTook = took;
        fields.strokesBy = request.info.id;
        fields.thingsMissed = request.finder && !request.things.empty() && std::any_of(areas.begin(), areas.end(), [](PieceArea const& a) { return a.empty(); });
        if (std::all_of(mask.begin(), mask.end(), [](float v) { return v <= 0; })) return e; // nothing came of them
        // Over the whole edge of the colors the drawing is the one that was made with them, and over the whole edge of that the upscale.
        std::vector<float> const around = AroundMask(mask, w, h, MasksOnCard());
        fields.around = draws ? AroundMask(around, w, h, MasksOnCard()) : around;
        {
            auto without = std::make_shared<AdapterFields>(before);
            without->strokes = fields.strokes;
            without->strokesBy = fields.strokesBy;
            fields.without = std::move(without);
            fields.unpainted = kept->fields;
        }
        std::copy_n(laid.planes.data(), 2 * n, fields.planes.data());
        fields.lighter = lighter, fields.matched = std::move(matched);
        if (!draws) return e;

        fields.drawn = nullptr;
        step(plain);
        if (e = DrawOnWorker(plain, token, fields, kept.get(), &around); !e.Ok()) return e;
        fields.gentle = before.gentle;
        lap(4);
        int32_t const pw = m_api.srup_image_width(fields.drawn.get()), ph = m_api.srup_image_height(fields.drawn.get());
        if (pw != m_api.srup_image_width(before.drawn.get()) || ph != m_api.srup_image_height(before.drawn.get())) return CaptureError(m_api, SRUP_E_MISMATCH);
        uint8_t const* const px = m_api.srup_image_rgb8(fields.drawn.get());
        std::vector<uint8_t> bytes(px, px + size_t(pw) * ph * 3);
        MergePictures(m_api.srup_image_rgb8(before.drawn.get()), bytes.data(), pw, ph, around, w, h);
        TakeColorOut(bytes.data(), pw, ph, laid.gray, w, h);
        fields.drawn = EngineImageFromPixels(m_api, pw, ph, SRUP_FORMAT_RGB8, bytes.data(), size_t(pw) * 3, e);
        lap(5);
        fields.strokesTook = took;
        return e;
    }

    // Where the things are that are painted on. Without the network, or without memory for it, none is known; that is no error (MergeMask).
    EngineError Engine::ThingsOnWorker(FieldsRequest const& request, std::vector<PaintedPiece> const& pieces, int32_t w, int32_t h, std::vector<PieceArea>& areas, StopAsked const& stop, bool sizes)
    {
        areas.clear();
        if (!request.finder || request.things.empty() || pieces.empty() || m_devices.empty()) return {};
        std::shared_ptr<Unpainted> const kept = request.unpainted ? request.unpainted : std::make_shared<Unpainted>();
        if (kept->seenBy != request.things) kept->seen = nullptr, kept->things.clear(), kept->seenBy = request.things;
        // Those of the strokes before are known.
        std::vector<PiecePoints> points;
        std::map<PiecePoints, PieceArea> known;
        for (PaintedPiece const& piece : pieces)
        {
            points.push_back(PointsOn(piece, w, h));
            if (auto const at = kept->things.find(points.back()); at != kept->things.end()) known.insert(kept->things.extract(at));
        }
        kept->things = std::move(known);
        auto const ask = [&]() -> EngineError {
            std::vector<PiecePoints> fresh;
            for (PiecePoints const& of : points)
                if (!kept->things.count(of)) fresh.push_back(of);
            if (fresh.empty()) return {};
            std::vector<PieceArea> said;
            EngineError const e = request.finder->Whole({request.things, m_devices.front()}, *request.picture, kept->seen, fresh, said, stop, sizes);
            for (size_t i = 0; i < said.size(); ++i) kept->things.insert_or_assign(fresh[i], std::move(said[i]));
            return e;
        };
        EngineError e = ask();
        if (e.status == SRUP_E_DEVICE_OUT_OF_MEMORY) // the upscaler may keep more for its next tiles than this needs
        {
            m_api.srup_engine_trim(m_engine);
            e = ask();
        }
        if (e.status == SRUP_CANCELLED || e.status == SRUP_E_DEVICE_LOST) return e;
        for (PiecePoints const& of : points) // (none for one that it could not be asked about)
        {
            auto const at = kept->things.find(of);
            areas.push_back(at != kept->things.end() ? at->second : PieceArea());
        }
        return {};
    }

    // The colors that the touch-up's strokes and fills ask for, on `rgb`, the photo of w x h. One, two or three steps of the model.
    EngineError Engine::StrokesOnWorker(FieldsRequest const& request, srup_cancel* token, std::vector<float> const& rgb, int32_t w, int32_t h, AdapterFields& fields)
    {
        TouchPlace place = request.place;
        place.input = {uint32_t(fields.width), uint32_t(fields.height)};
        StrokeWishes const asked = WishesOf(request.touch->touch.actions, place, [&] { return m_api.srup_cancel_requested(token) != 0; });
        if (m_api.srup_cancel_requested(token)) return CaptureError(m_api, SRUP_CANCELLED);
        std::vector<srup_stroke_wish> wishes(asked.wishes.size());
        for (size_t i = 0; i < wishes.size(); ++i)
        {
            StrokeWishes::One const& from = asked.wishes[i];
            srup_stroke_wish& to = wishes[i];
            m_api.srup_stroke_wish_init(&to);
            to.a = from.a, to.b = from.b;
            to.strength = from.strength;
            to.filled = from.filled ? 1 : 0;
            to.shape = from.shape.data();
            to.kept = from.kept.empty() ? nullptr : from.kept.data();
            to.painted = from.painted.empty() ? nullptr : from.painted.data();
        }
        size_t const n = size_t(fields.width) * fields.height;
        fields.planes.resize(n * 3);
        fields.region = place.region;
        PlainColors* const plain = request.plain.get();
        if (plain && plain->planes.size() != n * 2) plain->planes.assign(n * 2, 0.0f), plain->known = 0;
        auto from = std::chrono::steady_clock::now();
        auto const lap = [&](size_t i) {
            auto const now = std::chrono::steady_clock::now();
            fields.strokesTook[i] = std::chrono::duration<float, std::milli>(now - from).count(), from = now;
        };
        EngineError e = CaptureError(m_api, m_api.srup_engine_color_strokes(m_engine, rgb.data(), w, h, wishes.data(), int32_t(wishes.size()), plain ? plain->planes.data() : nullptr,
                                                                            plain ? &plain->known : nullptr, fields.planes.data(), fields.planes.size(), token));
        if (!e.Ok() || asked.wishes.empty()) return e;

        lap(1);
        // The model lets a color run on to things like the painted one: it ends where that does.
        StopAsked const stop = [&] { return m_api.srup_cancel_requested(token) != 0; };
        std::vector<LayerPiece> pieces;
        std::vector<PaintedPiece> strokes;
        for (StrokeWishes::One const& of : asked.wishes)
        {
            std::vector<float> const& on = of.painted.empty() ? of.shape : of.painted;
            float const half = 0.5f * std::min(1.0f, *std::max_element(on.begin(), on.end()));
            PaintedPiece covers(n);
            for (size_t i = 0; i < n; ++i) covers[i] = on[i] > half;
            constexpr size_t kMost = 96; // in all, but one for each wish
            size_t const room = of.filled || pieces.size() >= kMost ? 1 : kMost - pieces.size();
            for (PaintedPiece& piece : ApartPieces(covers, fields.width, fields.height, room))
            {
                if (!of.filled) strokes.push_back(piece);
                pieces.push_back({std::move(piece), of.filled});
            }
        }
        std::vector<PieceArea> said, areas(pieces.size());
        if (e = ThingsOnWorker(request, strokes, fields.width, fields.height, said, stop, true); !e.Ok()) return e;
        lap(2);
        for (size_t i = 0, k = 0; i < pieces.size(); ++i)
            if (!pieces[i].filled && k < said.size()) areas[i] = std::move(said[k++]);
        fields.thingsMissed = request.finder && !request.things.empty() && std::any_of(pieces.begin(), pieces.end(), [&](LayerPiece const& p) { return !p.filled && areas[size_t(&p - pieces.data())].empty(); });
        std::vector<uint8_t> const small = ResizeRgb8(m_api.srup_image_rgb8(request.picture.get()), w, h, {0, 0, double(w), double(h)}, fields.width, fields.height);
        std::vector<float> photo(small.size());
        std::transform(small.begin(), small.end(), photo.begin(), [](uint8_t v) { return v / 255.0f; });
        if (!LimitLayer(fields.planes, fields.width, fields.height, pieces, areas, stop, photo, MasksOnCard(), request.touch->edge)) return CaptureError(m_api, SRUP_CANCELLED);
        lap(3);
        return e;
    }

    // The photo with its paint on it, drawn anew in tiles: what the upscale is made of.
    // With `around` it is measured by the colors it had without strokes (kept->fields), so that both drawings are made in the same way.
    EngineError Engine::DrawOnWorker(FieldsRequest const& request, srup_cancel* token, AdapterFields& fields, Unpainted* kept, std::vector<float> const* around)
    {
        int32_t const w = m_api.srup_image_width(request.picture.get()), h = m_api.srup_image_height(request.picture.get());
        std::vector<float> rgb = request.exact ? request.exact() : FloatPixels(m_api, request.picture.get());
        if (request.tone.valid())
            if (Fields const tone = request.tone.get()) ApplyToneStep({m_api.srup_tone_apply, tone, request.highlights, request.shadows}, rgb.data(), w, h, {});
        // Whether it is a blurred print is measured without the touch-up's sliders: at their ends they could change the answer.
        // And once for a photo, whatever is painted on it (Unpainted::drawing).
        bool const again = kept && kept->drawing && around;
        AdapterFields const& measuredBy = around ? *kept->fields : fields;
        std::vector<float> plain = !again && (around || (request.touch && request.touch->touch.tones.Before())) ? rgb : std::vector<float>();
        EngineError e = TouchTones(m_api, request, rgb, w, h);
        for (std::vector<float>* photo : {&rgb, &plain})
        {
            if (!e.Ok() || photo->empty()) continue;
            AdapterFields const& by = photo == &plain ? measuredBy : fields;
            if (by.lighter) e.status = by.lighter->Apply(photo->data(), w, h, 0, 0, w, h);
            if (!e.Ok()) return e;
            e = CaptureError(m_api, m_api.srup_paint_apply(&by.info, by.planes.data(), by.width, by.height, &by.curve, photo->data(), w, h));
            Cut(*photo); // for srup_engine_draw_toned_photo
        }
        if (!e.Ok()) return e;
        if (request.adapter != m_upscaleAdapter)
        {
            m_upscaleAdapter.clear();
            e = CaptureError(m_api, m_api.srup_engine_set_upscale_adapter(m_engine, request.adapter.c_str(), token));
            if (!e.Ok()) return e;
            m_upscaleAdapter = request.adapter;
        }
        struct Context
        {
            Engine* self;
            std::function<void(int32_t, int32_t)> const& step;
        } context{this, request.step};
        std::vector<float> photo = MakesBlackAndWhite(fields.info) && !request.whole ? rgb : std::vector<float>();
        srup_step_fn const step = [](void* user, int32_t done, int32_t total) {
            auto const& c = *static_cast<Context*>(user);
            if (c.step) c.self->PostToUi([step = c.step, done, total] { step(done, total); });
        };
        float const* const measured = plain.empty() ? rgb.data() : plain.data();
        if (kept)
        {
            // What may differ from the photo of that drawing: what was painted then, and what is now.
            std::vector<float> differs = around ? *around : std::vector<float>();
            for (size_t i = 0; again && i < kept->drawnAround.size() && i < differs.size(); ++i) differs[i] = std::max(differs[i], kept->drawnAround[i]);
            srup_drawing* drawing = again ? kept->drawing.get() : nullptr;
            e = CaptureError(m_api, m_api.srup_engine_draw_touched_photo(m_engine, &fields.info, measured, rgb.data(), w, h, request.creativity, &fields.gentle, step, &context, token,
                                                                         &drawing, again ? differs.data() : nullptr, again ? fields.width : 0, again ? fields.height : 0));
            if (e.Ok() && drawing != kept->drawing.get()) // the first one, or the one before was made with another model
            {
                kept->drawing = {drawing, m_api.srup_drawing_destroy};
                kept->drawnAround = around ? *around : std::vector<float>();
            }
        }
        else e = CaptureError(m_api, m_api.srup_engine_draw_toned_photo(m_engine, &fields.info, measured, rgb.data(), w, h, request.creativity, &fields.gentle, step, &context, token));
        if (!e.Ok()) return e;
        if (MakesBlackAndWhite(fields.info))
        {
            int32_t gw = w, gh = h;
            if (request.whole)
            {
                double constexpr kMost = 24e6; // pixels: some hundred bytes each while it is made
                SourceRect const& r = request.region;
                double const k = std::min(1.0, std::sqrt(kMost / (r.w * r.h)));
                gw = std::max(1, int32_t(std::lround(r.w * k)));
                gh = std::max(1, int32_t(std::lround(r.h * k)));
                auto const px = ResizeRgb8(m_api.srup_image_rgb8(request.whole.get()), m_api.srup_image_width(request.whole.get()),
                                           m_api.srup_image_height(request.whole.get()), r, gw, gh);
                photo.resize(px.size());
                for (size_t i = 0; i < px.size(); ++i) photo[i] = px[i] / 255.0f;
                if (request.tone.valid())
                    if (Fields const tone = request.tone.get())
                        ApplyToneStep({m_api.srup_tone_apply, tone, request.highlights, request.shadows}, photo.data(), gw, gh, {});
                e = TouchTones(m_api, request, photo, gw, gh);
                if (e.Ok() && fields.lighter) e.status = fields.lighter->Apply(photo.data(), gw, gh, 0, 0, gw, gh);
                if (!e.Ok()) return e;
                e = CaptureError(m_api, m_api.srup_paint_apply(&fields.info, fields.planes.data(), fields.width, fields.height, &fields.curve, photo.data(), gw, gh));
                if (!e.Ok()) return e;
                Cut(photo);
            }
            fields.grain.resize(size_t(gw) * gh);
            fields.grainWidth = gw;
            fields.grainHeight = gh;
            e = CaptureError(m_api, m_api.srup_make_grain(photo.data(), gw, gh, rgb.data(), w, h, fields.grain.data()));
            if (!e.Ok()) return e;
        }
        std::vector<uint8_t> bytes(rgb.size());
        for (size_t i = 0; i < rgb.size(); ++i) bytes[i] = uint8_t(std::clamp(rgb[i] * 255.0f + 0.5f, 0.0f, 255.0f));
        fields.drawn = EngineImageFromPixels(m_api, w, h, SRUP_FORMAT_RGB8, bytes.data(), size_t(w) * 3, e);
        return e;
    }

    EngineError Engine::FieldsFromPass(FieldsRequest const& request, std::vector<float> const& seen, std::vector<float> const& made,
                                       AdapterFields& fields) const
    {
        if (request.info.kind == SRUP_ADAPTER_STROKES) // its planes are there
        {
            if (request.sha256) fields.sha256 = request.sha256();
            return {};
        }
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

    void Engine::Trim(std::function<void()> done)
    {
        Enqueue([this, done = std::move(done)] {
            if (m_engine) m_api.srup_engine_trim(m_engine);
            if (done) PostToUi(done);
        });
    }

    void Engine::DeviceLost(std::function<void()> done)
    {
        Enqueue([this, done = std::move(done)] {
            UnloadOnWorker(true);
            ReportState(State::Empty);
            if (done) PostToUi(done);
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
