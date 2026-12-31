#include "RedrawRun.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <new>
#include <optional>
#include <utility>

namespace srup_app
{
    namespace
    {
        constexpr size_t kAtOnce = 3; // one on the card, one behind it, and one that is made ready or brought back

        EngineError NoMemory()
        {
            EngineError e;
            e.status = SRUP_E_HOST_OUT_OF_MEMORY;
            return e;
        }

        EngineError Blended(EngineJob const& job, srup_rect region, srup_pixel_format format, void* pixels, size_t stride)
        {
            srup_blend_options o{};
            job.Api().srup_blend_options_init(&o);
            o.region = region;
            o.mode = SRUP_BLEND_FINAL;
            o.layer = SRUP_LAYER_MODEL;
            o.format = format;
            o.pixels = pixels;
            o.stride = stride;
            return job.Blend(o);
        }

        // The job's result `by` times smaller, in bands: that of a large place at 8x is never in memory as a whole.
        EngineError ReducedResult(EngineJob const& job, int32_t by, std::atomic<bool> const& stopped, FloatImage& out)
        {
            srup_grid const& g = job.Grid();
            out.w = g.output_width / by;
            out.h = g.output_height / by;
            out.px.assign(size_t(out.w) * out.h * 3, 0.0f);
            int32_t const rows = std::max(16, 512 / by);
            for (int32_t y0 = 0; y0 < out.h; y0 += rows)
            {
                if (stopped) return {};
                int32_t const y1 = std::min(out.h, y0 + rows), top = std::max(0, y0 * by - ReduceReach(by)), end = std::min(g.output_height, y1 * by + ReduceReach(by));
                FloatImage band;
                band.w = g.output_width;
                band.h = end - top;
                band.px.resize(size_t(band.w) * band.h * 3);
                if (EngineError const e = Blended(job, {0, top, band.w, band.h}, SRUP_FORMAT_RGB_F32, band.px.data(), size_t(band.w) * 12); !e.Ok()) return e;
                ReduceRows(band, top, g.output_height, by, y0, y1, out);
            }
            return {};
        }

        // The same of the tiles that SetRedrawTiles asked for: each is reduced, and then they are joined (JoinTiles).
        EngineError JoinedResult(EngineJob const& job, int32_t by, std::atomic<bool> const& stopped, FloatImage& out)
        {
            EngineApi const& api = job.Api();
            srup_grid const& g = job.Grid();
            if (g.tile_count <= 1 || g.tiling != SRUP_TILING_FITTED) return ReducedResult(job, by, stopped, out);
            int32_t const step = std::min(by, g.scale); // a tile begins on a whole pixel of the job's picture
            double const unit = 4.0 / step;             // the job is of 8x: a quarter of its result is twice the photo
            // The broad tones are those of the engine's blend, which go over along all of the overlap, and have Flash's colors corrected. Each tile gets them
            // before it is joined: one that is a little lighter than the next would leave a step along the line, which nothing takes away afterwards.
            FloatImage even;
            if (EngineError const error = ReducedResult(job, step, stopped, even); !error.Ok() || stopped) return error;
            FloatImage whole;
            int32_t down = 0; // the rows that are there
            for (int32_t row = 0; row < g.rows; ++row)
            {
                FloatImage strip;
                int32_t top = 0;
                for (int32_t col = 0; col < g.cols; ++col)
                {
                    if (stopped) return {};
                    srup_tile_info t{};
                    t.size = sizeof(t);
                    FloatImage tile;
                    srup_status s = api.srup_grid_tile(&g, row * g.cols + col, 0, &t);
                    if (s == SRUP_OK)
                    {
                        tile.w = t.output.width, tile.h = t.output.height;
                        tile.px.resize(size_t(tile.w) * tile.h * 3);
                        s = api.srup_job_tile_pixels(job.Get(), t.index, SRUP_FORMAT_RGB_F32, tile.px.data(), size_t(tile.w) * 12);
                    }
                    if (s != SRUP_OK) return CaptureError(api, s);
                    if (t.visible.width < tile.w || t.visible.height < tile.h) // less what was put on to the photo
                    {
                        for (int32_t y = 0; y < t.visible.height; ++y)
                            std::copy_n(tile.Row(y), size_t(t.visible.width) * 3, tile.px.data() + size_t(y) * t.visible.width * 3);
                        tile.w = t.visible.width, tile.h = t.visible.height;
                        tile.px.resize(size_t(tile.w) * tile.h * 3);
                    }
                    tile = Reduced(tile, step);
                    TakeTones(tile, even, kJoinTones * unit, t.visible.x / step, t.visible.y / step);
                    top = t.visible.y / step;
                    strip = col ? JoinTiles(strip, tile, strip.w - t.visible.x / step, unit) : std::move(tile);
                }
                strip = Turned(strip);
                whole = row ? JoinTiles(whole, strip, down - top, unit) : std::move(strip);
                down = whole.w;
            }
            out = Turned(whole);
            TakeTones(out, even, kJoinTones * unit); // what the join itself has changed of them
            if (by > step) out = Reduced(out, by / step);
            return {};
        }

        // Whether the upscale is out of focus in `cut`, a window with small faces. Nothing: one of its tiles there is not done.
        EngineError UpscaleOutOfFocus(EngineJob const& job, PixelRect const& cut, std::optional<bool>& out)
        {
            int32_t const by = job.Grid().scale;
            FloatImage normal;
            normal.w = cut.w * by;
            normal.h = cut.h * by;
            normal.px.resize(size_t(normal.w) * normal.h * 3);
            EngineError const e = Blended(job, {cut.x * by, cut.y * by, normal.w, normal.h}, SRUP_FORMAT_RGB_F32, normal.px.data(), size_t(normal.w) * 12);
            if (e.status == SRUP_E_TILES_MISSING) return {};
            if (e.Ok()) out = OutOfFocus(normal, by);
            return e;
        }

        PixelSize PhotoOf(EngineJob const& job)
        {
            srup_image const* const image = job.Image().get();
            return {uint32_t(job.Api().srup_image_width(image)), uint32_t(job.Api().srup_image_height(image))};
        }

        // As the upscale, but at 4x, in tiles, and without the signal that keeps painted colors: they are laid back with the broad tones.
        EngineError SettingsAt4x(EngineJob const& job, srup_job_settings& out)
        {
            out.size = sizeof(srup_job_settings);
            EngineError const error = CaptureError(job.Api(), job.Api().srup_job_get_settings(job.Get(), &out));
            out.scale = 4;
            out.timestep = 0;
            out.tiling = SRUP_TILING_AREA;
            out.gentle = 0;
            std::fill(std::begin(out.upscale_adapter), std::end(out.upscale_adapter), '\0');
            return error;
        }

        // The pixels of the 4x upscale that a window is made of. `missing`: a tile is not there.
        EngineError SourceOf(EngineJob const& large, PixelRect const& cut, std::vector<uint8_t>& out, bool& missing)
        {
            PixelRect const at = SourcePart(cut, PhotoOf(large));
            out.resize(size_t(at.w) * at.h * 3);
            EngineError const e = Blended(large, {at.x, at.y, at.w, at.h}, SRUP_FORMAT_RGB8, out.data(), size_t(at.w) * 3);
            missing = e.status == SRUP_E_TILES_MISSING;
            return e;
        }

        // Whether nothing else could be drawn after this either.
        bool EndsAll(EngineError const& e)
        {
            return e.Cancelled() || e.noModel || e.status == SRUP_E_DEVICE_LOST || e.status == SRUP_E_DEVICE_OUT_OF_MEMORY || e.status == SRUP_E_HOST_OUT_OF_MEMORY;
        }
    }

    std::wstring UpscaledSettings(std::wstring const& settings, bool found) { return found ? settings : settings + L"|stroke"; }

    RedrawKey KeyOf(EngineJob const& job, Redrawer::Place const& place, std::wstring const& settings)
    {
        EngineApi const& api = job.Api();
        srup_image const* const image = job.Image().get();
        if (place.upscaled && job.Grid().scale == kSourceScale)
        {
            RedrawKey key;
            key.pixels = job.Id();
            for (int32_t const v : {place.cut.x, place.cut.y, place.cut.w, place.cut.h}) key.made += std::to_wstring(v) + L",";
            key.made += L"of the job|" + UpscaledSettings(settings, place.found);
            return key;
        }
        if (place.upscaled)
        {
            srup_job_settings of{};
            srup_grid grid{};
            grid.size = sizeof(grid);
            if (SettingsAt4x(job, of).Ok() && api.srup_grid_compute_ex(job.Grid().width, job.Grid().height, of.scale, of.overlap, of.tiling, &grid) == SRUP_OK)
                return KeyOfTiles(api.srup_image_rgb8(image), PhotoOf(job), place.cut, grid, UpscaledSettings(settings, place.found), api.srup_grid_tile);
        }
        return KeyOf(api.srup_image_rgb8(image), {uint32_t(api.srup_image_width(image)), uint32_t(api.srup_image_height(image))}, place.cut, place.method, job.Grid().scale,
                     place.found ? settings + L"|found" : settings);
    }

    std::optional<RedrawKey> SourceKeyOf(EngineJob const& job, PixelRect const& cut, std::wstring const& settings)
    {
        std::vector<uint8_t> part;
        bool missing = false;
        if (!SourceOf(job, cut, part, missing).Ok()) return std::nullopt;
        return KeyOfSource(part, cut, PhotoOf(job), settings);
    }

    struct Redrawer::Beside // of the worker thread, but for `job`
    {
        static constexpr int32_t kMost = 32; // tiles: with more it begins anew, for the whole upscale of a large photo would not fit into memory
        uint64_t of = 0;                     // EngineJob::Id of the 2x job
        std::shared_ptr<EngineJob> job;
    };

    struct Redrawer::Work
    {
        Request request;
        Callbacks callbacks;
        srup_job_settings settings{};
        float timestep = 0; // of the drawings that are cut from the upscale
        std::shared_ptr<Beside> beside;
        int32_t scale = 0;
        size_t next = 0, left = 0;            // UI thread: the place to begin with, and how many are not there yet
        size_t underWay = 0;
        std::vector<size_t> failed;
        EngineError reason; // of the first of them
        std::map<Task const*, uint64_t> runs; // UI thread: the requests on the engine
        std::atomic<bool> stopped{false};
    };
    struct Redrawer::Task
    {
        size_t place = 0;
        RedrawSteps steps;
        int32_t pass = 0;    // of steps.passes, those behind it
        bool again = false;  // the drawing was haze: this is kPlainTile's turn
        std::optional<bool> soft; // small faces: the upscale is out of focus there. Asked before the drawing, and after it if the upscale was not there yet
        RedrawKey key;
        std::shared_ptr<RedrawnCut> made;
        RedrawnCutPtr known; // from the store
        EngineImage picture; // for the job
        std::shared_ptr<EngineJob> source; // the 4x upscale that the window is cut from
        std::vector<uint8_t> part;         // those of its pixels
        std::vector<int32_t> tiles;        // to be made of it first
        std::shared_ptr<EngineJob> job;
    };

    Redrawer::Redrawer(Engine& engine, Engine::Post post, std::shared_ptr<RedrawStore> store)
        : m_engine(engine), m_post(std::move(post)), m_store(std::move(store))
    {
    }

    Redrawer::~Redrawer()
    {
        if (m_work) m_work->callbacks = {};
        Cancel();
    }

    void Redrawer::Start(Request request, Callbacks callbacks)
    {
        Cancel();
        auto work = std::make_shared<Work>();
        work->request = std::move(request);
        work->callbacks = std::move(callbacks);
        work->left = work->request.places.size();
        m_work = work;
        EngineError error;
        if (!work->request.job || work->request.job->IsPlanned() || !m_store) error.status = SRUP_E_INVALID_ARGUMENT;
        else
        {
            EngineJob const& job = *work->request.job;
            error = SettingsAt4x(job, work->settings);
            work->scale = job.Grid().scale;
            if (error.Ok() && std::any_of(work->request.places.begin(), work->request.places.end(), [](Place const& p) { return p.upscaled; }))
            {
                float presets[9] = {};
                int32_t count = 0;
                error = CaptureError(job.Api(), job.Api().srup_get_timesteps(nullptr, kSourceScale, presets, 9, &count));
                work->timestep = presets[kSourceCreativity];
                if (!m_beside || m_beside->of != job.Id()) m_beside = std::make_shared<Beside>(job.Id());
                work->beside = m_beside;
            }
        }
        if (!error.Ok() || work->left == 0) return Finish(work, error);
        while (work->underWay < kAtOnce && work->next < work->request.places.size()) Next(work);
    }

    void Redrawer::Cancel()
    {
        if (!m_work) return;
        EngineError e;
        e.status = SRUP_CANCELLED;
        Finish(m_work, e);
    }

    void Redrawer::DropBeside(std::function<bool(uint64_t)> const& wanted)
    {
        if (!m_work && m_beside && !wanted(m_beside->of)) m_beside = nullptr;
    }

    // The end of a request, whatever it is.
    void Redrawer::Finish(std::shared_ptr<Work> work, EngineError const& error)
    {
        if (work->stopped.exchange(true)) return;
        for (auto const& [task, id] : work->runs) m_engine.Cancel(id);
        work->runs.clear();
        if (m_work == work) m_work = nullptr;
        if (error.Ok()) m_beside = nullptr; // all that was wanted is drawn
        // Posted, so that nobody is told in the middle of a call of his own.
        if (work->callbacks.done) m_post([done = std::move(work->callbacks.done), error, failed = std::move(work->failed)] { done(error, failed); });
        work->callbacks = {};
    }

    void Redrawer::Next(std::shared_ptr<Work> const& work)
    {
        auto task = std::make_shared<Task>();
        task->place = work->next++;
        Place const& place = work->request.places[task->place];
        task->steps = place.upscaled ? kSourceSteps : StepsOf(place.method);
        ++work->underWay;
        Begin(work, task);
    }

    // `make` on the worker thread, then `then` on the UI thread, unless it is over by then.
    void Redrawer::OnWorker(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task, std::function<EngineError()> make, std::function<void()> then)
    {
        m_worker.Post([this, post = m_post, work, task, make = std::move(make), then = std::move(then)] {
            if (work->stopped) return;
            EngineError error;
            try
            {
                error = make();
            }
            catch (std::bad_alloc const&)
            {
                error = NoMemory();
            }
            // `this` is asked for only while the request is not over: its destructor ends it, on the thread that this runs on.
            post([this, work, task, error, then] {
                if (work->stopped) return;
                if (error.Ok()) then();
                else Failed(work, task, error);
            });
        });
    }

    // The drawing from the store, or the cut-out made ready for the card.
    void Redrawer::Begin(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task)
    {
        OnWorker(work, task, [store = m_store, work, task]() -> EngineError {
            Place const& place = work->request.places[task->place];
            EngineJob const& job = *work->request.job;
            EngineApi const& api = job.Api();
            srup_image const* const image = job.Image().get();
            PixelSize const size{uint32_t(api.srup_image_width(image)), uint32_t(api.srup_image_height(image))};
            uint8_t const* const rgb = api.srup_image_rgb8(image);
            if (place.cut.w <= 0 || place.cut.h <= 0 || place.cut.x < 0 || place.cut.y < 0 || place.cut.x + place.cut.w > int32_t(size.w) ||
                place.cut.y + place.cut.h > int32_t(size.h) || task->steps.passes < 1)
                return CaptureError(api, SRUP_E_INVALID_ARGUMENT);
            if (!task->again)
            {
                if (place.upscaled && work->scale == kSourceScale)
                {
                    task->source = work->request.job;
                    bool missing = false;
                    if (EngineError const error = SourceOf(job, place.cut, task->part, missing); !error.Ok()) return error;
                    task->key = KeyOfSource(task->part, place.cut, size, UpscaledSettings(work->request.settings, place.found));
                }
                else task->key = place.key.made.empty() ? KeyOf(job, place, work->request.settings) : place.key;
                if (task->known = store->Find(task->key); task->known) return {};
                task->made = std::make_shared<RedrawnCut>();
                if (place.found)
                    if (EngineError const error = UpscaleOutOfFocus(job, place.cut, task->soft); !error.Ok()) return error;
                if (task->soft.value_or(false))
                {
                    task->made->haze = task->made->upscaleSoft = true;
                    store->Keep(task->key, task->made);
                    task->known = task->made;
                    return {};
                }
            }
            if (place.upscaled)
            {
                if (task->source) return {};
                Beside& beside = *work->beside;
                std::vector<int32_t> tiles;
                for (bool anew = false;; anew = true)
                {
                    if (!beside.job || anew)
                    {
                        EngineError error;
                        beside.job = EngineJob::Create(api, job.Image(), work->settings, error);
                        if (!beside.job) return error;
                    }
                    tiles = SourceTiles(beside.job->Grid(), place.cut, size, api.srup_grid_tile);
                    std::erase_if(tiles, [&](int32_t t) { return beside.job->TileDone(t); });
                    if (anew || tiles.empty() || beside.job->TilesDone() + int32_t(tiles.size()) <= Beside::kMost) break;
                }
                task->source = beside.job;
                task->tiles = std::move(tiles);
                return {};
            }
            RedrawSteps const steps = task->steps;
            std::vector<uint8_t> const pixels = CutOut(rgb, size, place.cut, steps.enlarge);
            int32_t const w = place.cut.w * steps.enlarge, h = place.cut.h * steps.enlarge;
            EngineError error;
            task->picture = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, pixels.data(), size_t(w) * 3, error);
            return error;
        }, [this, work, task] {
            if (task->known)
            {
                task->made = nullptr;
                return Drawn(work, task);
            }
            if (task->source) return DrawBeside(work, task);
            Draw(work, task);
        });
    }

    // The tiles of the 4x upscale under a window, when some have to be made, and the window from it, enlarged.
    void Redrawer::DrawBeside(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task)
    {
        auto const cut = [this, work, task] {
            OnWorker(work, task, [work, task]() -> EngineError {
                PixelRect const& at = work->request.places[task->place].cut;
                PixelSize const size = PhotoOf(*task->source);
                bool missing = false;
                if (task->part.empty())
                    if (EngineError const error = SourceOf(*task->source, at, task->part, missing); !error.Ok()) return error;
                task->source = nullptr;
                std::vector<uint8_t> const pixels = EnlargedSource(task->part, SourcePart(at, size), at);
                int32_t const by = kSourceScale * task->steps.enlarge;
                EngineError error;
                task->picture = EngineImageFromPixels(work->request.job->Api(), at.w * by, at.h * by, SRUP_FORMAT_RGB8, pixels.data(), size_t(at.w) * by * 3, error);
                return error;
            }, [this, work, task] { Draw(work, task); });
        };
        if (task->tiles.empty()) return cut();
        Engine::RunRequest request; // (those that the window before has asked for as well are there by then, and are skipped)
        request.job = task->source;
        request.tiles = task->tiles;
        request.tilePipeline = work->request.tilePipeline;
        Engine::RunCallbacks callbacks;
        callbacks.done = [this, work, task, cut](EngineError const& e) {
            if (work->stopped) return;
            work->runs.erase(task.get());
            if (!e.Ok()) return Failed(work, task, e);
            cut();
        };
        work->runs[task.get()] = m_engine.Run(std::move(request), std::move(callbacks));
    }

    // One pass of the model over task->picture, and what comes of it.
    void Redrawer::Draw(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task)
    {
        OnWorker(work, task, [work, task]() -> EngineError {
            Place const& place = work->request.places[task->place];
            srup_job_settings settings = place.upscaled ? DrawingOf(work->settings, work->timestep) : work->settings;
            EngineApi const& api = work->request.job->Api();
            SetRedrawTiles(settings, api.srup_image_width(task->picture.get()), api.srup_image_height(task->picture.get()), api.srup_grid_compute_ex);
            EngineError error;
            task->job = EngineJob::Create(work->request.job->Api(), std::exchange(task->picture, nullptr), settings, error);
            return error;
        }, [this, work, task] {
            Engine::RunRequest request;
            request.job = task->job;
            request.tilePipeline = work->request.tilePipeline;
            Engine::RunCallbacks callbacks;
            callbacks.done = [this, work, task](EngineError const& e) {
                if (work->stopped) return;
                work->runs.erase(task.get());
                if (!e.Ok()) return Failed(work, task, e);
                OnWorker(work, task, [store = m_store, work, task]() -> EngineError {
                    std::shared_ptr<EngineJob> const job = std::exchange(task->job, nullptr);
                    EngineApi const& api = job->Api();
                    if (++task->pass < task->steps.passes) // halved, for another one
                    {
                        FloatImage half;
                        if (EngineError const error = JoinedResult(*job, 2, work->stopped, half); !error.Ok() || work->stopped) return error;
                        std::vector<uint8_t> bytes;
                        bytes.reserve(half.px.size());
                        for (float const v : half.px) bytes.push_back(uint8_t(v * 255 + 0.5f));
                        EngineError error;
                        task->picture = EngineImageFromPixels(api, half.w, half.h, SRUP_FORMAT_RGB8, bytes.data(), size_t(half.w) * 3, error);
                        return error;
                    }
                    Place const& place = work->request.places[task->place];
                    FloatImage& picture = task->made->picture;
                    int32_t const canvas = task->steps.canvas();
                    if (place.upscaled)
                    {
                        FloatImage large;
                        if (EngineError const error = JoinedResult(*job, 1, work->stopped, large); !error.Ok() || work->stopped) return error;
                        KeepDrawing(large, task->part, SourcePart(place.cut, PhotoOf(*work->request.job)), place.cut, work->scale, *task->made);
                        task->part = {};
                        if (!place.found) task->made->fine = {}, task->made->source = {}; // (a stroke is not made softer)
                    }
                    else if (EngineError const error = JoinedResult(*job, canvas / work->scale, work->stopped, picture); !error.Ok() || work->stopped) return error;
                    if (!task->again && !place.upscaled && CanBeHaze(place.method))
                    {
                        FloatImage twice;
                        if (work->scale != 2)
                            if (EngineError const error = JoinedResult(*job, canvas / 2, work->stopped, twice); !error.Ok() || work->stopped) return error;
                        task->made->haze = FineShare(work->scale == 2 ? picture : twice) < kHazeShare;
                        if (task->made->haze && !place.found) return {};
                    }
                    if (place.found && !task->soft)
                    {
                        if (EngineError const error = UpscaleOutOfFocus(*work->request.job, place.cut, task->soft); !error.Ok()) return error;
                        task->made->upscaleSoft = task->soft.value_or(false);
                        task->made->haze = task->made->haze || task->made->upscaleSoft;
                        if (!task->soft) return {}; // still not: it is asked again when the place is
                    }
                    store->Keep(task->key, task->made);
                    return {};
                }, [this, work, task] {
                    if (task->picture) return Draw(work, task);
                    // (what is cut from the upscale has no plain drawing: with Clear a place out of focus gets the one that there is)
                    if (Place const& place = work->request.places[task->place]; task->again || !task->made->haze || place.found || place.upscaled) return Drawn(work, task);
                    task->again = true;
                    task->steps = kPlainTile;
                    task->pass = 0;
                    Begin(work, task);
                });
            };
            work->runs[task.get()] = m_engine.Run(std::move(request), std::move(callbacks));
        });
    }

    void Redrawer::Drawn(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task)
    {
        RedrawnCutPtr const cut = task->known ? task->known : RedrawnCutPtr(task->made);
        if (auto const told = work->callbacks.cut) told(task->place, cut); // it may start another request, or end this one
        if (!work->stopped) Ended(work);
    }

    void Redrawer::Failed(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task, EngineError const& error)
    {
        if (EndsAll(error)) return Finish(work, error);
        if (work->failed.empty()) work->reason = error;
        work->failed.push_back(task->place);
        Ended(work);
    }

    // One place is done with.
    void Redrawer::Ended(std::shared_ptr<Work> const& work)
    {
        --work->underWay;
        if (--work->left == 0) return Finish(work, work->reason);
        if (work->next < work->request.places.size()) Next(work);
    }
}
