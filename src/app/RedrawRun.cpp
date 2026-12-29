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

        // Whether nothing else could be drawn after this either.
        bool EndsAll(EngineError const& e)
        {
            return e.Cancelled() || e.noModel || e.status == SRUP_E_DEVICE_LOST || e.status == SRUP_E_DEVICE_OUT_OF_MEMORY || e.status == SRUP_E_HOST_OUT_OF_MEMORY;
        }
    }

    RedrawKey KeyOf(EngineJob const& job, Redrawer::Place const& place, std::wstring const& settings, Redrawer::Signal const& signal)
    {
        std::wstring made = place.found ? settings + L"|found" : settings;
        if (StepsOf(place.method).signal)
        {
            std::string const id = signal.info.id;
            made += L"|signal " + std::wstring(id.begin(), id.end()) + L"," + std::to_wstring(signal.info.recipe_version) + L"," + signal.file + L"," + signal.officialVae +
                    (signal.grey ? L",grey" : L"");
        }
        EngineApi const& api = job.Api();
        srup_image const* const image = job.Image().get();
        return KeyOf(api.srup_image_rgb8(image), {uint32_t(api.srup_image_width(image)), uint32_t(api.srup_image_height(image))}, place.cut, place.method, job.Grid().scale,
                     made);
    }

    struct Redrawer::Work
    {
        Request request;
        Callbacks callbacks;
        srup_job_settings settings{};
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
        EngineImage picture; // for the signal, or for the job
        int32_t gentle = 0;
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
            work->settings.size = sizeof(srup_job_settings);
            error = CaptureError(job.Api(), job.Api().srup_job_get_settings(job.Get(), &work->settings));
            // As the upscale, but at 4x, in tiles, and without the signal that keeps painted colors: they are laid back with the broad tones.
            work->scale = job.Grid().scale;
            work->settings.scale = 4;
            work->settings.timestep = 0;
            work->settings.tiling = SRUP_TILING_AREA;
            work->settings.gentle = 0;
            std::fill(std::begin(work->settings.upscale_adapter), std::end(work->settings.upscale_adapter), '\0');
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

    // The end of a request, whatever it is.
    void Redrawer::Finish(std::shared_ptr<Work> work, EngineError const& error)
    {
        if (work->stopped.exchange(true)) return;
        for (auto const& [task, id] : work->runs) m_engine.Cancel(id);
        work->runs.clear();
        if (m_work == work) m_work = nullptr;
        // Posted, so that nobody is told in the middle of a call of his own.
        if (work->callbacks.done) m_post([done = std::move(work->callbacks.done), error, failed = std::move(work->failed)] { done(error, failed); });
        work->callbacks = {};
    }

    void Redrawer::Next(std::shared_ptr<Work> const& work)
    {
        auto task = std::make_shared<Task>();
        task->place = work->next++;
        task->steps = StepsOf(work->request.places[task->place].method);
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
                place.cut.y + place.cut.h > int32_t(size.h))
                return CaptureError(api, SRUP_E_INVALID_ARGUMENT);
            if (!task->again)
            {
                task->key = KeyOf(job, place, work->request.settings, work->request.signal);
                if (task->known = store->Find(task->key); task->known) return {};
                task->made = std::make_shared<RedrawnCut>();
                if (place.found)
                    if (EngineError const error = UpscaleOutOfFocus(job, place.cut, task->soft); !error.Ok()) return error;
                if (task->soft.value_or(false))
                {
                    task->made->haze = true;
                    store->Keep(task->key, task->made);
                    task->known = task->made;
                    return {};
                }
            }
            RedrawSteps const steps = task->steps;
            std::vector<uint8_t> const pixels = CutOut(rgb, size, place.cut, steps.enlarge);
            int32_t const w = place.cut.w * steps.enlarge, h = place.cut.h * steps.enlarge;
            EngineError error;
            task->gentle = 0;
            task->picture = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, pixels.data(), size_t(w) * 3, error);
            return error;
        }, [this, work, task] {
            if (task->known)
            {
                task->made = nullptr;
                return Drawn(work, task);
            }
            if (!task->steps.signal) return Draw(work, task);
            Signal const& signal = work->request.signal;
            Engine::FieldsRequest request;
            request.picture = task->picture;
            request.adapter = signal.file;
            request.officialVae = signal.officialVae;
            request.info = signal.info;
            request.grey = signal.grey;
            request.creativity = work->settings.creativity;
            request.sha256 = signal.sha256 ? signal.sha256 : [] { return std::string(); };
            work->runs[task.get()] = m_engine.MakeFields(std::move(request), [this, work, task](EngineError const& e, Engine::Fields const& fields) {
                if (work->stopped) return;
                work->runs.erase(task.get());
                EngineError error = e;
                if (e.Ok() && !(fields && fields->drawn)) error.status = SRUP_E_INVALID_ARGUMENT; // not a signal that draws photos
                if (!error.Ok()) return Failed(work, task, error);
                task->picture = fields->drawn;
                task->gentle = fields->gentle;
                Draw(work, task);
            });
        });
    }

    // One pass of the model over task->picture, and what comes of it.
    void Redrawer::Draw(std::shared_ptr<Work> const& work, std::shared_ptr<Task> const& task)
    {
        OnWorker(work, task, [work, task]() -> EngineError {
            srup_job_settings settings = work->settings;
            settings.gentle = task->gentle;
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
                    if (EngineError const error = JoinedResult(*job, canvas / work->scale, work->stopped, picture); !error.Ok() || work->stopped) return error;
                    if (!task->again && CanBeHaze(place.method))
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
                        task->made->haze = task->made->haze || task->soft.value_or(false);
                        if (!task->soft) return {}; // still not: it is asked again when the place is
                    }
                    store->Keep(task->key, task->made);
                    return {};
                }, [this, work, task] {
                    if (task->picture) return Draw(work, task);
                    if (task->again || !task->made->haze || work->request.places[task->place].found) return Drawn(work, task);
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
