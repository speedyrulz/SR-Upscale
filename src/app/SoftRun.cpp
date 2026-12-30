#include "SoftRun.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <set>
#include <utility>

namespace srup_app
{
    namespace
    {
        constexpr int32_t kHintReach = 84; // pixels of the result (srup_job_hold_hints)
        constexpr double kHeadReach = 12;  // pixels of the photo around a flagged head whose tiles are laid (SoftParts.cpp)

        EngineError Status(srup_status s, char const* message = "")
        {
            EngineError e;
            e.status = s;
            e.message = message;
            return e;
        }

        void Mix(uint64_t& h, uint64_t v)
        {
            h = (h ^ v) * 0x9e3779b97f4a7c15;
            h ^= h >> 32;
        }

        srup_rect Both(srup_rect const& a, srup_rect const& b)
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.width, b.x + b.width), y1 = std::min(a.y + a.height, b.y + b.height);
            return x0 < x1 && y0 < y1 ? srup_rect{x0, y0, x1 - x0, y1 - y0} : srup_rect{};
        }

        std::vector<SoftWait> WaitsOf(SoftOf const& of, SoftState const& state)
        {
            std::vector<SoftWait> out;
            srup_rect const all{0, 0, int32_t(of.ground.input.w) * 4, int32_t(of.ground.input.h) * 4};
            for (int32_t const t : state.waitsFor)
            {
                SoftWait w;
                w.tiles = of.ground.under.at(size_t(t));
                if (std::find(state.waitsGrow.begin(), state.waitsGrow.end(), t) == state.waitsGrow.end())
                {
                    PixelRect const& at = of.ground.tiles.at(size_t(t)).at;
                    srup_rect const tile{at.x * 4, at.y * 4, at.w * 4, at.h * 4};
                    for (SoftHead const& h : of.wish.heads)
                    {
                        auto const pixel = [](double v) { return int32_t(std::floor(v * 4)); };
                        srup_rect const head{pixel(h.x0), pixel(h.y0), pixel(h.x1) - pixel(h.x0) + 1, pixel(h.y1) - pixel(h.y0) + 1};
                        constexpr int32_t by = int32_t(kHeadReach * 4);
                        if (Both({head.x - by, head.y - by, head.width + 2 * by, head.height + 2 * by}, tile).width)
                            if (srup_rect const in = Both(head, all); in.width) w.of.push_back(in);
                    }
                    for (SoftStroke const& s : of.wish.strokes)
                        if (srup_rect const in = Both({s.cells.x * 8, s.cells.y * 8, s.cells.w * 8, s.cells.h * 8}, tile); in.width) w.of.push_back(in);
                    if (w.of.empty()) w.of.push_back(Both(tile, all)); // (it is for somebody)
                }
                out.push_back(std::move(w));
            }
            return out;
        }

        // Of the UI thread.
        uint64_t NextOutcome()
        {
            static uint64_t last = 0;
            return ++last;
        }

        EngineError NoModel()
        {
            EngineError e = Status(SRUP_E_BUSY, "No model is loaded.");
            e.noModel = true;
            return e;
        }

        std::shared_ptr<SoftOutcome> OutcomeFor(EngineJob const& job, SoftWish const& wish)
        {
            auto out = std::make_shared<SoftOutcome>();
            out->number = NextOutcome();
            out->job = job.Id();
            out->wish = SoftWishText(job, wish);
            for (SoftStroke const& s : wish.strokes) out->strokes.push_back(s.hash);
            return out;
        }
    }

    // ---- what is known -----------------------------------------------------------------------------------------

    std::wstring SoftWishText(EngineJob const& job, SoftWish const& wish)
    {
        if (wish.heads.empty() && wish.strokes.empty()) return {};
        uint64_t heads = wish.judged, strokes = 0;
        for (SoftHead const& h : wish.heads)
            for (double const v : {h.x0, h.y0, h.x1, h.y1}) Mix(heads, std::bit_cast<uint64_t>(v + 0.0)); // (-0 is 0)
        for (SoftStroke const& s : wish.strokes) Mix(strokes, s.hash);
        return std::to_wstring(job.Id()) + L"|" + std::to_wstring(wish.heads.size()) + L"|" + std::to_wstring(heads) + L"|" + std::to_wstring(wish.strokes.size()) + L"|" +
               std::to_wstring(strokes);
    }

    SoftStand StandOf(SoftKept const* kept, EngineJob const& job, std::wstring const& wish)
    {
        if (wish.empty()) return SoftStand::None;
        SoftOutcome const* const known = kept && kept->job == job.Id() ? kept->outcome.get() : nullptr;
        if (!known || known->wish != wish) return SoftStand::Due;
        if (known->failed) return SoftStand::Failed;
        if (known->settled) return SoftStand::Settled;
        bool const more = std::any_of(kept->waits.begin(), kept->waits.end(), [&](SoftWait const& w) {
            return std::all_of(w.tiles.begin(), w.tiles.end(), [&](int32_t t) { return job.TileDone(t); });
        });
        return more ? SoftStand::Due : SoftStand::Waits;
    }

    void SoftRetry(SoftKept& kept)
    {
        if (kept.outcome && kept.outcome->failed) kept.outcome = nullptr;
    }

    SoftKept SoftBroke(SoftKept& kept)
    {
        if (!kept.outcome || kept.outcome->failed) return {};
        auto out = std::make_shared<SoftOutcome>(*kept.outcome);
        out->number = NextOutcome();
        out->settled = false;
        out->failed = true;
        out->layer = nullptr;
        SoftKept left; // the tiles are given back, as after a failure of a request
        left.job = kept.job;
        left.settings = kept.settings;
        left.outcome = std::move(out);
        std::swap(kept, left);
        return left;
    }

    void SoftFails(SoftKept& kept, EngineJob const& job, std::wstring const& settings, SoftWish const& wish)
    {
        auto out = OutcomeFor(job, wish);
        out->failed = true;
        kept.job = job.Id();
        kept.settings = settings;
        kept.outcome = std::move(out);
    }

    std::shared_ptr<SoftKept> SoftOwn(SoftKept const& kept)
    {
        auto out = std::make_shared<SoftKept>();
        out->settings = kept.settings;
        out->older = kept.older;
        for (auto const& [t, tile] : kept.tiles) out->older[t] = tile;
        out->tileBytes = kept.tileBytes;
        return out;
    }

    std::shared_ptr<SoftLayer const> SoftLook(SoftLayer const& now, EngineJob const& job, std::vector<int32_t> const& same)
    {
        srup_grid const& g = job.Grid();
        int32_t const reach = job.HoldReach() + (job.Hints() ? kHintReach : 0); // so far beside a tile its colors are held
        std::vector<srup_rect> others;
        for (int32_t i = 0; i < g.tile_count; ++i)
        {
            srup_tile_info t{};
            t.size = sizeof(t);
            if (std::find(same.begin(), same.end(), i) != same.end()) continue;
            if (job.Api().srup_grid_tile(&g, i, 0, &t) != SRUP_OK) return nullptr;
            others.push_back({t.output.x - reach, t.output.y - reach, t.output.width + 2 * reach, t.output.height + 2 * reach});
        }
        if (now.Size().w != uint32_t(g.output_width) || now.Size().h != uint32_t(g.output_height)) return nullptr;
        auto look = std::make_shared<SoftLayer const>(now, job.Id(), others);
        return look->Changes({0, 0, g.output_width, g.output_height}).empty() ? nullptr : look;
    }

    std::vector<int32_t> SoftTilesFor(SoftKept const& kept, EngineJob const& job, std::function<bool(srup_rect const&)> const& inView)
    {
        std::vector<int32_t> out;
        if (kept.job != job.Id()) return out;
        for (SoftWait const& w : kept.waits)
        {
            if (std::none_of(w.of.begin(), w.of.end(), inView)) continue;
            for (int32_t const t : w.tiles)
                if (!job.TileDone(t) && std::find(out.begin(), out.end(), t) == out.end()) out.push_back(t);
        }
        return out;
    }

    uint64_t SoftBytes(SoftKept const& kept)
    {
        uint64_t bytes = 0;
        for (SoftTiles const* const tiles : {&kept.tiles, &kept.older})
            for (auto const& [t, tile] : *tiles)
                if (tile && size_t(t) < kept.tileBytes.size()) bytes += kept.tileBytes[size_t(t)];
        auto const floats = [&](std::vector<float> const& v) { bytes += v.capacity() * sizeof(float); };
        for (auto const& [t, blur] : kept.known.photo)
            if (blur) floats(blur->sigma);
        for (auto const& [t, seen] : kept.known.tiles)
            if (seen)
                for (auto const* v : {&seen->mask, &seen->blurTwice, &seen->blurLarge, &seen->detail, &seen->means}) floats(*v);
        if (kept.outcome && kept.outcome->layer) bytes += kept.outcome->layer->MapBytes() + kept.outcome->layer->Sheets().size() * kept.jobBytes; // (its tiles are among those above)
        return bytes;
    }

    uint64_t SoftBytesToCome(SoftKept const* kept, srup_grid const& large)
    {
        if (kept && kept->outcome && (kept->outcome->settled || kept->outcome->failed)) return 0;
        // For a pixel of the photo: 4 of the 2x upscale at 6 bytes and a fourth of that for the overlaps, the photo in float, and of each cell 8 numbers for the
        // tiles, with the overlaps, and 5 for the map; and what one comparison takes.
        uint64_t const pixels = uint64_t(large.width) * uint64_t(large.height), most = pixels * (30 + 12 + 10 + 5) + (uint64_t(128) << 20), has = kept ? SoftBytes(*kept) : 0;
        return most - std::min(most, has);
    }

    // ---- a request ---------------------------------------------------------------------------------------------

    struct SoftRun::Work
    {
        Request request;
        Callbacks callbacks;
        std::shared_ptr<srup_cancel> cancel;
        std::atomic<bool> stopped{false};
        uint64_t releases = 0; // SoftCard::Releases when it began, and ...
        bool model = false;    // ... whether one was loaded then
        uint64_t run = 0;      // UI thread: the request on the engine
        int32_t done = 0, total = 0;
        std::set<int32_t> asked, askedPlain; // the tiles that the engine was to make, of the 2x job and of SoftOf::plain
        // Of the turns, one after another: the worker thread, and the UI thread while no turn is under way.
        SoftOf of;
        std::shared_ptr<EngineJob> twice; // the 2x job with the tiles that are there; nullptr: none was needed yet
    };
    struct SoftRun::Step // of one turn: what goes in and what comes out
    {
        SoftTurn turn;
        SoftTiles tiles, older;
        std::shared_ptr<SoftLayer const> layer; // in: an earlier one
        std::vector<SoftWait> waits;
        std::vector<uint64_t> tileBytes;
        uint64_t jobBytes = 0;
        bool took = false; // `older` was gone through
    };

    SoftRun::SoftRun(Engine& engine, Engine::Post post, std::shared_ptr<SoftCard> card) : m_engine(engine), m_post(std::move(post)), m_card(std::move(card)) {}

    SoftRun::~SoftRun()
    {
        if (m_work) m_work->callbacks = {};
        Cancel();
    }

    void SoftRun::Start(Request request, Callbacks callbacks)
    {
        Cancel();
        auto work = std::make_shared<Work>();
        work->request = std::move(request);
        work->callbacks = std::move(callbacks);
        m_work = work;
        Request const& r = work->request;
        if (!r.job || r.job->IsPlanned() || r.job->Grid().scale != 4 || !r.kept || !m_card) return Finish(work, Status(SRUP_E_INVALID_ARGUMENT));
        SoftKept& kept = *r.kept;
        if (kept.settings != r.settings) GiveBack(kept); // tiles of another model, which the engine would not notice in a job without any (srup_job_take_tile)
        if (kept.job != r.job->Id())
        {
            SoftKept next, gone;
            next.older = std::move(kept.older);
            for (auto& [t, tile] : kept.tiles) next.older[t] = tile;
            next.tileBytes = kept.tileBytes;
            std::swap(gone, kept);
            kept = std::move(next);
            GiveBack(gone);
        }
        kept.job = r.job->Id();
        kept.settings = r.settings;
        work->releases = m_card->Releases();
        Engine::State const s = m_engine.CurrentState();
        work->model = s == Engine::State::Ready || s == Engine::State::Running;
        srup_cancel* cancel = nullptr;
        EngineApi const& api = r.job->Api();
        if (EngineError const e = CaptureError(api, api.srup_cancel_create(&cancel)); !e.Ok()) return Finish(work, e);
        work->cancel = {cancel, [destroy = api.srup_cancel_destroy](srup_cancel* c) { destroy(c); }};
        Turn(work);
    }

    void SoftRun::Cancel()
    {
        if (m_work) Finish(m_work, Status(SRUP_CANCELLED));
    }

    // The devices were released since it began: the tiles would be another model's, or none.
    bool SoftRun::ModelGone(Work const& work) const { return m_card->Releases() != work.releases; }

    // What a step came to: once the model has gone, nothing that fails is a fault of the soft parts. (A lost card releases the devices, too, and is told.)
    EngineError SoftRun::Seen(Work const& work, EngineError const& error) const
    {
        return ModelGone(work) && !error.noModel && error.status != SRUP_E_DEVICE_LOST ? Status(SRUP_CANCELLED) : error;
    }

    // The end of a request, whatever it is.
    void SoftRun::Finish(std::shared_ptr<Work> work, EngineError const& error)
    {
        if (work->stopped.exchange(true)) return;
        if (work->cancel) work->request.job->Api().srup_cancel_request(work->cancel.get());
        if (work->run) m_engine.Cancel(std::exchange(work->run, 0));
        if (m_work == work) m_work = nullptr;
        SoftEnd const end = error.Ok() ? SoftEnd::Done : error.Cancelled() || error.noModel || error.status == SRUP_E_DEVICE_LOST ? SoftEnd::Cancelled : SoftEnd::Failed;
        if (Request const& r = work->request; end == SoftEnd::Failed && r.kept && r.job)
        {
            GiveBack(*r.kept); // all of it: it can be the memory that was missing
            SoftFails(*r.kept, *r.job, r.settings, r.wish);
        }
        // Posted, so that nobody is told in the middle of a call of his own.
        if (work->callbacks.done) m_post([done = std::move(work->callbacks.done), end, error] { done(end, error); });
        work->callbacks = {};
    }

    void SoftRun::GiveBack(SoftKept& kept)
    {
        auto old = std::make_shared<SoftKept>();
        std::swap(*old, kept);
        m_worker.Post([old = std::move(old)]() mutable { old.reset(); });
    }

    // On the worker: all that can be measured, and which tiles are to be made then. When there is none, the layer.
    void SoftRun::Turn(std::shared_ptr<Work> const& work)
    {
        SoftKept const& kept = *work->request.kept;
        auto step = std::make_shared<Step>();
        step->turn.known = kept.known;
        step->tiles = kept.tiles;
        if (!work->twice) step->older = kept.older;
        if (kept.outcome) step->layer = kept.outcome->layer;
        m_worker.Post([this, post = m_post, card = m_card, work, step] {
            if (work->stopped) return;
            EngineError const error = SoftGuarded([&]() -> EngineError {
                Request const& r = work->request;
                EngineApi const& api = r.job->Api();
                SoftOf& of = work->of;
                srup_cancel* const cancel = work->cancel.get();
                if (!of.large)
                {
                    int32_t const more = r.job->HoldReach() + (r.job->Hints() ? kHintReach : 0);
                    if (EngineError const e = SoftGroundOf(*r.job->Get(), r.upscaleAdapter.empty() ? 0 : r.adapterScales, more, of.ground); !e.Ok()) return e;
                    // The photo without what is painted on it: its color comes from the 4x result, and a stroke must change nothing beside the painted thing. (Where
                    // the job keeps the outside of that, it has another one for it.)
                    std::shared_ptr<EngineJob> const& plain = r.job->Before();
                    EngineError made;
                    of.picture = plain ? plain->Image() : r.job->Uncolored(made);
                    if (!made.Ok()) return made;
                    of.plain = plain ? SoftJob(plain, plain->Get()) : nullptr;
                    of.id = r.job->Id();
                    of.wish = r.wish;
                    for (size_t i = 0; i < std::min(r.cells.size(), of.wish.strokes.size()); ++i) of.wish.strokes[i] = *r.cells[i];
                    of.wish.input = of.ground.input;
                    of.large = SoftJob(r.job, r.job->Get());
                }
                srup_grid const& g = of.ground.twice;
                step->jobBytes = uint64_t(g.padded_width) * uint64_t(g.padded_height) * 12;
                for (int32_t i = 0; i < g.tile_count; ++i)
                {
                    srup_tile_info t{};
                    t.size = sizeof(t);
                    if (EngineError const e = CaptureError(api, api.srup_grid_tile(&g, i, 0, &t)); !e.Ok()) return e;
                    step->tileBytes.push_back(uint64_t(t.output.width) * uint64_t(t.output.height) * 6);
                }
                auto const open = [&] { return work->model ? card->Open(r.device, work->releases) : NoModel(); };
                auto const next = [&] { return NextSoftTurn(*card, of, std::move(step->turn.known), work->twice ? work->twice->Get() : nullptr, cancel, step->turn, open); };
                if (EngineError const e = next(); !e.Ok()) return e;
                if (!step->turn.runPlain.empty()) return work->twice ? ShareSoftTiles(*work->twice->Get(), step->tiles) : EngineError{}; // first of all
                if (!step->turn.run.empty() && !work->twice)
                {
                    EngineError e;
                    auto const twice = EngineJob::Create(api, of.picture, of.ground.settings, e);
                    if (!e.Ok()) return e;
                    for (SoftTiles const* const from : {&step->tiles, &step->older})
                        if (e = TakeSoftTiles(*twice->Get(), *from); !e.Ok()) return e;
                    step->tiles.clear(); // those that it has taken, and no others
                    step->took = true;
                    work->twice = twice;
                    if (e = next(); !e.Ok()) return e;
                    if (!step->turn.runPlain.empty()) return ShareSoftTiles(*twice->Get(), step->tiles); // (another tile is wanted by now)
                }
                if (work->twice)
                    if (EngineError const e = ShareSoftTiles(*work->twice->Get(), step->tiles); !e.Ok()) return e;
                if (!step->turn.run.empty()) return {};
                work->twice = nullptr; // (the photo in float, once and not twice)
                std::shared_ptr<SoftLayer const> const before = std::exchange(step->layer, nullptr);
                step->waits = WaitsOf(of, step->turn.state);
                return MakeSoftLayer(of, step->turn, step->tiles, before.get(), cancel, step->layer);
            });
            // `this` is asked for only while the request is not over: its destructor ends it, on the thread that this runs on.
            post([this, work, step, error] {
                if (!work->stopped) Turned(work, step, error);
            });
        });
    }

    void SoftRun::Turned(std::shared_ptr<Work> const& work, std::shared_ptr<Step> const& step, EngineError const& error)
    {
        if (!error.Ok()) return Finish(work, Seen(*work, error));
        SoftKept& kept = *work->request.kept;
        SoftState const& state = step->turn.state;
        kept.known = std::move(step->turn.known);
        kept.tiles = std::move(step->tiles); // (with those that were stored meanwhile)
        kept.tileBytes = std::move(step->tileBytes);
        kept.jobBytes = step->jobBytes;
        if (step->took || (step->turn.run.empty() && step->turn.runPlain.empty() && state.settled)) // (`step` has them too, or the 2x job)
        {
            SoftKept gone;
            gone.older.swap(kept.older);
            GiveBack(gone);
        }
        if (!step->turn.runPlain.empty()) return RunPlain(work, std::move(step->turn.runPlain));
        if (!step->turn.run.empty()) return Run(work, std::move(step->turn.run));
        kept.waits = std::move(step->waits);
        auto out = OutcomeFor(*work->request.job, work->request.wish);
        out->settled = state.settled;
        out->layer = std::move(step->layer);
        kept.outcome = std::move(out);
        Finish(work, {});
    }

    // On the card. `tiles` is never empty: that would mean all of them.
    void SoftRun::Run(std::shared_ptr<Work> const& work, std::vector<int32_t> tiles)
    {
        if (ModelGone(*work)) return Finish(work, Status(SRUP_CANCELLED));
        for (int32_t const t : tiles)
            if (!work->asked.insert(t).second) return Finish(work, Status(SRUP_E_INTERNAL, "a tile of the 2x upscale was not made")); // never the same over and over
        work->total += int32_t(tiles.size());
        if (work->callbacks.progress) work->callbacks.progress(work->done, work->total); // it may start another request, or end this one
        if (work->stopped) return;
        Engine::RunRequest request;
        request.job = work->twice;
        request.tiles = std::move(tiles);
        request.tilePipeline = work->request.tilePipeline;
        if (!work->twice->UpscaleAdapter().empty()) request.upscaleAdapter = work->request.upscaleAdapter;
        Engine::RunCallbacks callbacks;
        callbacks.tile = [this, work](srup_tile_result const& t) {
            if (work->stopped || ModelGone(*work)) return;
            // It stays, whatever comes. (On the worker: the first time the whole photo is read.)
            m_worker.Post([post = m_post, work, twice = work->twice, i = t.index] {
                if (work->stopped) return;
                post([work, i, tile = twice->ShareTile(i)] {
                    if (!work->stopped && tile) work->request.kept->tiles[i] = tile;
                });
            });
            ++work->done;
            if (work->callbacks.progress) work->callbacks.progress(work->done, work->total);
        };
        callbacks.done = [this, work](EngineError const& e) {
            if (work->stopped) return;
            work->run = 0;
            if (EngineError const seen = Seen(*work, e); !seen.Ok()) return Finish(work, seen);
            Turn(work);
        };
        work->run = m_engine.Run(std::move(request), std::move(callbacks));
    }

    // The same for the photo without what is painted on it: an undo can have brought tiles back whose own there are gone.
    void SoftRun::RunPlain(std::shared_ptr<Work> const& work, std::vector<int32_t> tiles)
    {
        if (ModelGone(*work)) return Finish(work, Status(SRUP_CANCELLED));
        for (int32_t const t : tiles)
            if (!work->askedPlain.insert(t).second) return Finish(work, Status(SRUP_E_INTERNAL, "a tile without the paint was not made"));
        Engine::RunRequest request;
        request.job = work->request.job->Before();
        request.tiles = std::move(tiles);
        request.tilePipeline = work->request.tilePipeline;
        if (!request.job->UpscaleAdapter().empty()) request.upscaleAdapter = work->request.upscaleAdapter;
        Engine::RunCallbacks callbacks;
        callbacks.done = [this, work](EngineError const& e) {
            if (work->stopped) return;
            work->run = 0;
            if (EngineError const seen = Seen(*work, e); !seen.Ok()) return Finish(work, seen);
            Turn(work);
        };
        work->run = m_engine.Run(std::move(request), std::move(callbacks));
    }
}
