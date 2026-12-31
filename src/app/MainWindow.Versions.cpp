// Earlier versions of the picture shown, for a quick comparison (Settings.h: earlierVersions): the upscale made with other
// settings stays in host memory with the tiles it has and its colours, finished or as far as they came, and is there again,
// at once, when the settings come back to it, also by undo and redo (MainWindow.History.cpp). Only for the picture shown: all of
// it goes with another file, a video or a run over several files. Videos and their stills have none.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "OutputSize.h"
#include "MemoryCheck.h"
#include "Progress.h"
#include "Ultra.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // Host memory a result takes beside its tiles, per pixel: 6 to compose and save it (measured: 160 MB for 27 megapixels),
        // 8 for the side on screen and what the colours are laid on, 8 for a colour adapter's colours.
        constexpr uint64_t kResultBytes = 24;

        // Of a job: its padded copy (float), and the picture itself, also healed. (The 16 bits that edits read from a file which has them are not in
        // it: 6 bytes for each of its pixels, a small part of what an upscale of it takes.)
        uint64_t InputBytes(srup_grid const& g)
        {
            if (g.shrink > 1) return 0; // Ultra's last pass: PictureBytes, of the one before it
            return uint64_t(g.padded_width) * uint64_t(g.padded_height) * 12 + uint64_t(g.width) * uint64_t(g.height) * 6;
        }

        // A colour step that was stopped: the engine's sums, and the viewer's colours.
        uint64_t PartBytes(srup_grid const& g) { return uint64_t(g.output_width) * uint64_t(g.output_height) * 20; }

        // The side on screen with its reduced levels, and what the colours are laid on.
        uint64_t SideBytes(ImagePyramid const& after, HostImage const* plain)
        {
            uint64_t bytes = plain ? uint64_t(plain->stride) * plain->h : 0;
            for (HostImage const& level : after.levels) bytes += uint64_t(level.stride) * level.h;
            return bytes;
        }

        // So many tiles of a plan, each taken for as large as they are on average.
        uint64_t TileBytes(srup_grid const& g, int32_t tiles) { return g.tile_count > 0 ? uint64_t(g.tile_pixels) / uint64_t(std::max(1, g.shrink) * std::max(1, g.shrink)) * (g.shrink > 1 ? 7 : 6) / uint64_t(g.tile_count) * uint64_t(tiles) : 0; }

        // The result that Ultra's last pass is made of, which it holds.
        uint64_t PictureBytes(srup_grid const& g) { return uint64_t(g.output_width) * uint64_t(g.output_height) * 3; }
    }

    // ---- the versions ------------------------------------------------------------------------------------------

    // The whole result as it is saved, and the engine's copy of it: a PNG over 4 GiB goes out in parts of 256 MiB.
    static uint64_t SavedBytes(uint64_t pixels)
    {
        uint64_t const bytes = pixels * 3;
        return bytes + (bytes > UINT32_MAX ? uint64_t(256) << 20 : bytes);
    }

    uint64_t MainWindow::MemoryToCome(Version const& v)
    {
        srup_grid const& g = v.job->Grid();
        // (16x after a stroke: nearly all tiles come from the second pass before it, and are in memory)
        int32_t const lacks = v.job->IsPlanned() && v.before && v.before->Grid().tile_count == g.tile_count ? g.tile_count - v.before->TilesDone() : v.job->TilesToCome();
        uint64_t const picture = IsUltra(v) && v.job->IsPlanned() ? 2 * PictureBytes((v.middle ? v.middle : v.first)->Grid()) : 0; // twice while it is made
        return TileBytes(g, lacks) + (v.job->IsPlanned() ? InputBytes(g) : 0) + picture +
               (v.first ? TileBytes(v.first->Grid(), v.first->TilesToCome()) : 0) +
               (v.middle ? TileBytes(v.middle->Grid(), v.middle->TilesToCome()) + (v.middle->IsPlanned() ? InputBytes(v.middle->Grid()) : 0) : 0) +
               SavedBytes(uint64_t(g.output_width) * uint64_t(g.output_height));
    }

    uint64_t MainWindow::MemoryOf(srup_grid const& g)
    {
        return TileBytes(g, g.tile_count) + InputBytes(g) + SavedBytes(uint64_t(g.output_width) * uint64_t(g.output_height));
    }

    bool MainWindow::PlanPasses(Version& v, std::shared_ptr<EngineJob> const& first, EngineError& error, EngineJob const* like)
    {
        std::shared_ptr<EngineJob> middle, last;
        if (v.options.ultra)
        {
            if (v.sized.second && !(middle = EngineJob::Planned(first, error, v.middleBefore.get(), v.pass.scale))) return false;
            srup_grid const& g = first->Grid();
            UltraPlan const ultra = PlanUltra({uint32_t(g.width), uint32_t(g.height)}, v.options.scale, v.sized);
            last = EngineJob::PlannedFiner(middle ? middle : first, int32_t(ultra.result.w), int32_t(ultra.result.h), ultra.shrink, error);
        }
        else last = EngineJob::Planned(first, error, like, v.pass.scale);
        if (!last) return false;
        v.first = first;
        v.middle = std::move(middle);
        v.job = std::move(last);
        return true;
    }

    std::wstring MainWindow::ChainText(TrueSizePlan const& p)
    {
        return p.Active() ? L"|c" + std::to_wstring(p.input.w) + L"x" + std::to_wstring(p.input.h) + L"x" + std::to_wstring(p.second) : std::wstring(L"|c");
    }

    // 16x is made of the 4x upscale with the same settings: one goes on where the other is. So is Ultra upscale at any scale, or of both passes of True size
    // at 4x. `to`: what `v` is to be an upscale of.
    bool MainWindow::Convert(Version& v, UpscaleOptions const& to, std::wstring const& key, std::wstring const& base)
    {
        if (!v.job) return false;
        bool const ultra = IsUltra(v), reduced = v.sized.Active();
        if (to.ultra != ultra)
        {
            // (what is asked for in pixels can make True size take other passes than these)
            if (reduced && base.find(ChainText(v.sized)) == std::wstring::npos) return false;
            if (to.ultra)
            {
                if (reduced ? v.options.scale != 4 : v.first || v.job->Grid().scale != 4) return false;
                UpscaleOptions const was = std::exchange(v.options, to);
                std::shared_ptr<EngineJob> const second = v.first ? v.job : nullptr, secondBefore = v.first ? v.before : nullptr;
                v.middleBefore = secondBefore;
                EngineError e;
                std::shared_ptr<EngineJob> const passed = v.first ? v.first : v.job;
                if (!PlanPasses(v, passed, e)) return v.options = was, false;
                if (second && !second->IsPlanned())
                {
                    srup_grid const g = v.job->Grid();
                    std::shared_ptr<EngineJob> const last = EngineJob::PlannedFiner(second, g.output_width, g.output_height, g.shrink, e);
                    if (!last) return v.options = was, false;
                    v.middle = second;
                    v.job = last;
                }
                else if (!second) v.secondOf = nullptr;
                v.before = nullptr;
            }
            else
            {
                if (to.scale != 4 || to.twice) return false;
                v.job = v.middle ? std::exchange(v.middle, nullptr) : std::exchange(v.first, nullptr);
                v.before = std::exchange(v.middleBefore, nullptr);
                v.firstView = nullptr;
                if (!v.first) v.secondOf = nullptr;
                v.options = to;
            }
            v.secondFailed = false;
            v.key = key;
            v.base = base;
            v.family = v.job->Id();
            return true;
        }
        if (ultra || reduced || to.twice == bool(v.first)) return false;
        if (to.twice)
        {
            EngineError e;
            std::shared_ptr<EngineJob> const planned = EngineJob::Planned(v.job, e);
            if (!planned) return false;
            v.first = std::exchange(v.job, planned);
        }
        else
        {
            v.job = std::exchange(v.first, nullptr);
            v.firstView = nullptr;
        }
        v.secondFailed = false;
        v.secondOf = nullptr;
        v.before = nullptr;
        v.options.twice = to.twice;
        v.options.passes = 1; // only a 4x of one pass is paired, and 16x keeps a number that it does not use
        v.pass = {};
        v.sized = {};
        v.key = key;
        v.base = base;
        v.family = v.job->Id();
        return true;
    }

    bool MainWindow::KeepsVersions(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        auto const work = m_work.find(id); // an upscale and its Ultra are both there, whatever the setting says
        bool const ultra = m_ultraRun == id || (work != m_work.end() && (IsUltra(work->second) || std::any_of(work->second.kept.begin(), work->second.kept.end(), IsUltra)));
        return (Ctx().settings.earlierVersions > 0 || ultra) && item && id == m_current && item->kind == ItemKind::Picture && !item->viewOnly && !m_running && !OtherRun();
    }

    // Called wherever the settings may have changed: the picture's upscale for the settings before goes to its earlier versions,
    // and the one for the settings now comes back when it is among them (its tiles, all or some, and its colours).
    // True when it did.
    bool MainWindow::SwitchVersion(uint64_t id)
    {
        auto it = m_work.find(id);
        if (it == m_work.end() || !KeepsVersions(id) || HoldsRented(id)) return false; // paid for and not saved: it stays where it is
        ItemWork& w = it->second;
        std::wstring const key = JobKey(id);
        if (w.job && w.key == key) return false;
        if (m_previewItem == id) StopPreview(); // of the version before
        // The 4x upscale for the settings of a 16x one, and the other way round. The same for Ultra upscale, which has the upscale at its own scale beside it.
        UpscaleOptions const asked = StillOptions(id);
        std::vector<UpscaleOptions> pairs;
        auto const pair = [&](bool twice, bool ultra, int32_t scale) {
            UpscaleOptions o = asked.ultra ? BeforeUltra(asked) : asked;
            o.twice = twice, o.ultra = ultra, o.scale = scale;
            if (EarlierPasses(o) > 0 || EarlierPasses(asked) > 0) return; // of several passes none is a 4x upscale of the photo
            pairs.push_back(o);
        };
        bool const whole = asked.resize.mode != ResizeMode::Auto && asked.resize.mode != ResizeMode::TrueSize;
        if (asked.ultra) pair(false, false, 4);
        else
        {
            if (asked.twice || (asked.scale == 4 && whole)) pair(!asked.twice, false, 4);
            if (!asked.twice && asked.scale == 4 && asked.resize.mode != ResizeMode::Auto) pair(false, true, 4);
        }
        std::wstring const base = JobKeyBase(id);
        TouchStatePtr const touch = TouchOf(id);
        // A finished Ultra upscale of the photo before a stroke stays beside the one after it: undo shows it again, and never computes any of it (UltraOn).
        auto const finished = [&](Version const& v) {
            auto const done = m_ultraDone.find(id);
            return IsUltra(v) && v.job && Whole(*v.job) && done != m_ultraDone.end() && done->second.count(v.key) > 0;
        };
        if (w.job && TilesHeld(w) > 0)
        {
            // (one of these settings with a touch-up before this one, too: each is there once)
            std::erase_if(w.kept, [&](Version const& v) { return v.key == w.key || (v.base == w.base && !SameTouch(v.touch, w.touch) && !finished(v)); });
            w.kept.push_back(w); // the last one is the newest
            w.job.reset();       // what else belongs to the input stays for the job to come (OnJobPrepared)
            w.first.reset();
            w.firstView.reset();
            w.healing.reset();
            w.second.reset();
            w.before.reset();
            w.middle.reset();
            w.middleBefore.reset();
            w.input.reset();
            w.touchPicture.reset();
            w.redrawn.reset();
            w.soft.reset();
            w.softLook.reset();
            w.secondOf.reset();
            w.redrawMaking.reset();
            w.chroma.clear();
            w.parts.clear();
        }
        // Or one of these settings from before the last strokes: it gets them (TakeTouch), and keeps the tiles they leave as they are.
        auto keptAs = [&](std::wstring const& k, std::wstring const& b) {
            auto const same = std::find_if(w.kept.begin(), w.kept.end(), [&](Version const& v) { return v.key == k; });
            if (same != w.kept.end()) return same;
            // (Not one of a rented GPU: TouchChanged.)
            auto const newest = std::find_if(w.kept.rbegin(), w.kept.rend(), [&](Version const& v) { return v.base == b && !v.rented && !SameTouch(v.touch, touch); });
            return newest == w.kept.rend() ? w.kept.end() : std::prev(newest.base());
        };
        Version v;
        bool back = false;
        if (auto const found = keptAs(key, base); found != w.kept.end())
        {
            if (found->key != key && finished(*found)) v = *found;
            else
            {
                v = std::move(*found);
                w.kept.erase(found);
            }
            back = true;
        }
        for (UpscaleOptions const& pairOf : pairs)
        {
            auto other = keptAs(JobKey(id, pairOf), JobKeyBase(id, pairOf));
            // An Ultra at another scale has the same passes before its last one.
            if (other == w.kept.end() && pairOf.ultra)
            {
                auto const newest = std::find_if(w.kept.rbegin(), w.kept.rend(), [&](Version const& v) { return IsUltra(v) && SameTouch(v.touch, touch) && FirstBase(v) == base; });
                if (newest != w.kept.rend()) other = std::prev(newest.base());
            }
            if (other == w.kept.end() || other->rented) continue; // a rented one may lack tones or colours
            // (between Ultra and an upscale whose passes are not its own nothing goes over)
            Version made = *other;
            bool const fits = Convert(made, asked, key, base);
            if (!back)
            {
                if (!fits) continue;
                v = std::move(made);
                back = true;
            }
            else if (!fits) continue;
            else if (asked.ultra && !SameTouch(v.touch, touch) && SameTouch(other->touch, touch))
            {
                // It has the passes of the photo as it is now, and the Ultra from before the last strokes the tiles that these leave as they are.
                if (made.job->IsPlanned()) made.before = v.job->IsPlanned() ? v.before : v.job;
                if (made.middle && made.middle->IsPlanned() && !made.middleBefore) made.middleBefore = v.middle && !v.middle->IsPlanned() ? v.middle : v.middleBefore;
                if (!made.secondOf) made.secondOf = v.secondOf;
                v = std::move(made);
            }
            else if (SameTouch(v.touch, other->touch)) // the colours made since: both have them of the same job
            {
                v.chroma.insert(other->chroma.begin(), other->chroma.end());
                for (auto const& [k, part] : other->parts) v.parts.insert_or_assign(k, part);
                std::erase_if(v.parts, [&](auto const& p) { return v.chroma.count(p.first) > 0; });
                if (!v.soft && FirstJob(v) == FirstJob(*other)) v.soft = other->soft;
            }
            // The one taken has all of it. (Not of the 4x upscale beside an Ultra: that one is wanted for itself, with its small faces.)
            bool const has = asked.ultra ? false : asked.twice || (other->job->IsPlanned() && !other->before && (!other->middle || other->middle->IsPlanned()));
            if (SameTouch(v.touch, other->touch) && has) w.kept.erase(other);
        }
        if (back)
        {
            if (w.overlayInput && SamePixels(Ctx().engine, v.input, w.overlayInput))
            {
                v.fields.merge(w.fields); // of the same input: what was made since
                v.overlay.merge(w.overlay);
                v.overlayInput = w.overlayInput; // passes under way are for it
            }
            else
            {
                StopColoring([id](ColorRun const& c) { return c.pass && c.item == id; });
                w.overlayAsked.clear();
                w.overlayPending = false;
            }
            static_cast<Version&>(w) = std::move(v);
            w.healing = nullptr;
            w.healFailed = false;
            w.second = nullptr;
            w.redrawMaking = nullptr;
            if (!SameTouch(w.touch, touch)) TakeTouch(id, w);
            w.skipped = false;
            w.error.clear();
            // A preparation under way was for other settings; who waits for it gets this job.
            w.preparing = false;
            w.earlier = nullptr;
            if (auto waiters = std::exchange(w.waiters, {}); !waiters.empty())
                DispatcherQueue().TryEnqueue([strong = get_strong(), waiters = std::move(waiters)] {
                    for (auto const& fn : waiters)
                        if (fn && !strong->m_closing) fn(true);
                });
            if (QueueItem* item = m_queue.Find(id))
            {
                item->tileCount = TileCount(w);
                item->tileDone = TilesHeld(w);
                // The whole 4x result was the first pass of 16x meanwhile, and its row waited (NoteLostResults).
                if (item->state == ItemState::Waiting && item->resultKey == w.key && !w.rented && w.job->TilesDone() == w.job->Grid().tile_count &&
                    !Ctx().settings.saveAutomatically)
                {
                    item->state = ItemState::Finished;
                    RefreshRow(id);
                }
            }
            if (w.automatic || Ctx().settings.options.trueSize) UpdateSizesText();
        }
        // The colours being made for the version before stop where they are (Version::parts); a pass is the input's and goes on.
        StopColoring([id, job = FirstJob(w)](ColorRun const& c) { return c.item == id && !c.pass && c.job != job; });
        TrimVersions();
        return back;
    }

    // Whether unfinished colours are still those of a version: a side that shows them can come back only then.
    bool MainWindow::PartThere(ItemWork const& w, uint64_t part)
    {
        auto has = [&](Version const& v) { return std::any_of(v.parts.begin(), v.parts.end(), [&](auto const& p) { return p.second->id == part; }); };
        return !part || has(w) || std::any_of(w.kept.begin(), w.kept.end(), has);
    }

    // The "after" side on screen, before another state of the settings takes its place: kept when it is whole.
    void MainWindow::KeepSide()
    {
        if (!m_afterWhole || !m_after || m_patchesDue != 0 || !m_partsToLay.empty() || m_recolor.Open() || m_afterSignature.empty() || m_afterJob.expired() || !KeepsVersions(m_current)) return;
        auto it = m_work.find(m_current);
        std::shared_ptr<EngineJob> const job = m_afterJob.lock();
        // of this picture, not of the one shown before it
        auto of = [&](Version const& v) { return v.job == job || v.first == job || v.middle == job; };
        if (it == m_work.end() || (!of(it->second) && std::none_of(it->second.kept.begin(), it->second.kept.end(), of))) return;
        if (!PartThere(it->second, m_afterPart)) return; // the same settings, whose colours have just been finished
        std::erase_if(m_sides, [&](AfterSide const& s) { return s.signature == m_afterSignature; });
        m_sides.push_back({m_afterSignature, m_plainKey, m_sharpKey, m_afterJob, m_afterPart, m_after, m_plainKey.empty() ? nullptr : m_afterPlain, m_redrawnShown});
        TrimVersions();
    }

    bool MainWindow::TakeSide(std::wstring const& signature, std::wstring const& place, std::wstring const& base, ItemWork const& w)
    {
        auto const found = std::find_if(m_sides.begin(), m_sides.end(), [&](AfterSide const& s) { return s.signature == signature && s.job.lock() == w.job; });
        if (found == m_sides.end() || !m_renderer) return false;
        AfterSide side = std::move(*found);
        m_sides.erase(found);
        ++*m_afterGeneration;
        if (m_composer) m_composer->Clear();
        m_patchesDue = 0;
        m_recolor.Stops();
        m_afterStats = std::make_shared<ColorStats>();
        m_afterStatsTiles = w.job->Grid().tile_count;
        AfterIsWhole(true);
        auto old = std::exchange(m_after, std::move(side.after));
        GiveBack(std::exchange(m_afterPlain, std::move(side.plain)));
        m_afterSignature = signature;
        m_afterPlace = place;
        m_afterBase = base;
        m_afterJobId = m_afterSettled = w.job->Id();
        m_plainKey = std::move(side.plainKey);
        m_sharpKey = std::move(side.sharpKey);
        m_afterWhole = true;
        m_afterJob = w.job;
        m_afterPart = side.part;
        m_redrawnShown = std::move(side.redrawn); // (ShowRedrawn: if it is another by now)
        m_touchShow.AfterIs(MadeOf(w), {m_after->Width(), m_after->Height()});
        m_renderer->SetAfter(m_after);
        GiveBack(std::move(old)); // after the viewer has let go of it
        RequestRender();
        return true;
    }

    void MainWindow::GiveUpSides(size_t oldest)
    {
        if (!oldest) return;
        auto const begin = m_sides.begin(), end = begin + std::ptrdiff_t(oldest);
        uint64_t bytes = 0; // only of pictures nobody else has: the one on screen stays, and several sides can have the same plain one
        for (auto s = begin; s != end; ++s)
        {
            if (s->after.use_count() == 1) bytes += SideBytes(*s->after, nullptr);
            auto const same = [&](AfterSide const& other) { return other.plain == s->plain; };
            if (s->plain && std::find_if(begin, end, same) == s && s->plain.use_count() == std::count_if(begin, end, same)) bytes += uint64_t(s->plain->stride) * s->plain->h;
        }
        struct Given
        {
            BeingFreed count; // goes after the sides
            std::vector<AfterSide> sides;
        };
        GiveBack(std::shared_ptr<Given>(new Given{BeingFreed(bytes), {std::make_move_iterator(begin), std::make_move_iterator(end)}}));
        m_sides.erase(begin, end);
    }

    void MainWindow::DropVersions()
    {
        GiveUpSides(m_sides.size());
        m_undoTiles->Clear();
        m_redrawStore->Trim(RedrawStore::kMost / 4);
        for (auto& [id, w] : m_work)
        {
            w.kept.clear();
            // The colour step of the picture shown can still go on, in a run too.
            Adapters::Entry const* const adapter = id == m_current ? AdapterFor(id) : nullptr;
            std::string const wanted = adapter ? ColorKey(id, adapter->info.id) : std::string();
            std::erase_if(w.parts, [&](auto const& p) { return p.first != wanted; });
        }
        if (m_versionTimer) m_versionTimer.Stop();
        NoteLostResults();
    }

    // Results that wait for Save as, but whose tiles have just been given up: their rows no longer say that they are done, and
    // Upscale makes them again.
    void MainWindow::NoteLostResults()
    {
        for (QueueItem const& item : m_queue.Items())
        {
            if (item.state != ItemState::Finished || HeldPaid(item.id)) continue;
            auto const whole = [&](Version const& v) { return v.job && v.key == item.resultKey && v.job->TilesDone() == v.job->Grid().tile_count; };
            auto const it = m_work.find(item.id);
            if (it != m_work.end() && (whole(it->second) || std::any_of(it->second.kept.begin(), it->second.kept.end(), whole))) continue;
            QueueItem* const lost = m_queue.Find(item.id);
            lost->state = ItemState::Waiting;
            lost->tileDone = 0;
            RefreshRow(item.id);
        }
    }

    uint64_t MainWindow::SoftToCome(uint64_t id)
    {
        SoftStand const stand = SoftStandOf(id, false);
        if (stand != SoftStand::Due && stand != SoftStand::Waits) return 0;
        ItemWork const& w = m_work.at(id);
        return SoftBytesToCome(w.soft && w.soft->job == FirstJob(w)->Id() ? w.soft.get() : nullptr, FirstJob(w)->Grid());
    }

    // Host memory the picture shown can still need: the tiles it lacks (with its job, while that is being made), its soft parts, and its result
    // composed and saved.
    uint64_t MainWindow::HostMemoryToCome()
    {
        srup_grid g{};
        g.size = sizeof(g);
        if (!CurrentGrid(g)) return 0;
        auto it = m_work.find(m_current);
        bool const made = it != m_work.end() && it->second.job && it->second.key == JobKey();
        uint64_t const pixels = uint64_t(g.output_width) * uint64_t(g.output_height), soft = made ? SoftToCome(m_current) : 0;
        if (SecondScale(m_current)) // shown reduced, and coloured at a sixteenth of the size
        {
            double const reduction = std::min(1.0, 16384.0 / std::max(g.output_width, g.output_height));
            return soft + (made ? MemoryToCome(it->second) : TileBytes(g, g.tile_count) + InputBytes(g) + SavedBytes(pixels)) + uint64_t(double(pixels) * reduction * reduction * 10) + pixels / 2;
        }
        return soft + TileBytes(g, made ? it->second.job->TilesToCome() : g.tile_count) + (made ? 0 : InputBytes(g)) + pixels * kResultBytes;
    }

    // How many more tiles of the picture shown the preview may make. The earlier versions have made room by then (TrimVersions).
    size_t MainWindow::RoomForPreview(srup_grid const& g) const
    {
        HostMemory const memory = ReadHostMemory();
        return memory.total ? size_t(PreviewRoom(memory.free, HostReserve(memory), TileBytes(g, 1))) : SIZE_MAX;
    }

    // The pictures looked at before keep what was made for their preview, for the run to come. When memory gets short, by the measure
    // of TrimVersions, those that wait for a run give it up: it is made again when they are shown or upscaled. The tiles of a
    // cancelled run and results that are not saved stay.
    void MainWindow::FreeUnseenWork()
    {
        HostMemory const memory = ReadHostMemory();
        if (!memory.total) return;
        uint64_t const wanted = HostMemoryToCome() + HostReserve(memory);
        uint64_t free = memory.free;
        for (auto it = m_work.begin(); it != m_work.end() && free < wanted;)
        {
            uint64_t const id = it->first;
            ItemWork const& w = it->second;
            QueueItem* const item = m_queue.Find(id);
            if (!item || item->state != ItemState::Waiting || id == m_current || id == m_previewItem || id == m_playerItem || w.preparing || w.healing || w.second ||
                InFlight(id) || ColoringOf(id) || PassOf(id) || RedrawWaited(id) || HeldPaid(id))
            {
                ++it;
                continue;
            }
            for (EngineJob const* const job : {w.job.get(), w.first.get(), w.middle.get()})
                if (job) free += TileBytes(job->Grid(), job->TilesDone()) + (job->IsPlanned() ? 0 : InputBytes(job->Grid()));
            item->tileDone = 0;
            it = m_work.erase(it);
        }
    }

    // The earlier versions the setting and the memory allow, the oldest going first. The memory: what the picture shown can still
    // need must be free, and beside it an eighth of the RAM (at least 2 GB) for the system and other programs. Looked at whenever
    // a version is added, at every tile, before a model is loaded (`besides`: what that takes), and every two seconds as long as
    // there are any. The sides kept for the screen go first: they can be made again without the card. Then the tiles kept for undo. The colour steps of the
    // picture shown that were stopped, for another adapter, go last.
    void MainWindow::TrimVersions(uint64_t besides)
    {
        auto it = m_work.find(m_current);
        auto none = [&] { return it->second.kept.empty() && it->second.parts.empty() && m_sides.empty() && m_undoTiles->Bytes() == 0 && m_redrawStore->Idle() == 0; };
        if (it == m_work.end() || none())
        {
            if (m_versionTimer) m_versionTimer.Stop();
            return;
        }
        ItemWork& w = it->second;
        auto dropGone = [&] {
            auto const gone = std::stable_partition(m_sides.begin(), m_sides.end(), [&](AfterSide const& s) { return s.job.expired() || !PartThere(w, s.part); });
            GiveUpSides(size_t(gone - m_sides.begin()));
        };
        dropGone();
        bool const ultra = IsUltra(w) || std::any_of(w.kept.begin(), w.kept.end(), IsUltra);
        size_t const most = size_t(std::max(ultra ? 2 : 0, Ctx().settings.earlierVersions));
        if (w.kept.size() > most) w.kept.erase(w.kept.begin(), w.kept.end() - std::ptrdiff_t(most));
        if (m_sides.size() > most) GiveUpSides(m_sides.size() - most);
        HostMemory const memory = ReadHostMemory();
        if (memory.total)
        {
            uint64_t const wanted = besides + HostMemoryToCome() + HostReserve(memory);
            uint64_t free = memory.free;
            size_t given = 0;
            for (; given < m_sides.size() && free < wanted; ++given) free += SideBytes(*m_sides[given].after, m_sides[given].plain.get());
            GiveUpSides(given);
            if (uint64_t const undo = m_undoTiles->Bytes(); undo && free < wanted) // the touch-ups before this one: they are computed again
            {
                m_undoTiles->Trim(undo - std::min(undo, wanted - free));
                free += undo - m_undoTiles->Bytes();
            }
            if (uint64_t const idle = m_redrawStore->Idle(); idle && free < wanted) // the drawings of strokes and faces that are not in the picture
            {
                m_redrawStore->Trim(idle - std::min(idle, wanted - free));
                free += idle - m_redrawStore->Idle();
            }
            while (!w.kept.empty() && free < wanted)
            {
                Version const& v = w.kept.front();
                auto const has = [](Version const& of, std::shared_ptr<EngineJob> const& job) { return job == of.job || job == of.first || job == of.middle; };
                for (std::shared_ptr<EngineJob> const& job : {v.job, v.first, v.middle, v.before, v.middleBefore})
                {
                    if (!job || job->IsPlanned() || has(w, job) || std::any_of(w.kept.begin() + 1, w.kept.end(), [&](Version const& o) { return has(o, job); })) continue;
                    free += TileBytes(job->Grid(), job->TilesDone()) + InputBytes(job->Grid()) + (job->IsFiner() ? PictureBytes(job->First()->Grid()) : 0);
                }
                for (auto const& [key, chroma] : v.chroma)
                    if (chroma) free += chroma->ab.size() * sizeof(float);
                for (auto const& [key, part] : v.parts)
                    if (part->done > 0) free += PartBytes(FirstJob(v)->Grid());
                if (v.soft && v.soft != w.soft && std::none_of(w.kept.begin() + 1, w.kept.end(), [&](Version const& o) { return o.soft == v.soft; })) free += SoftBytes(*v.soft);
                w.kept.erase(w.kept.begin());
            }
            if (free < wanted)
                std::erase_if(w.parts, [&](auto const& p) {
                    return std::none_of(m_colorings.begin(), m_colorings.end(), [&](auto const& c) { return c->part == p.second; });
                });
        }
        dropGone();
        if (none())
        {
            if (m_versionTimer) m_versionTimer.Stop();
            return;
        }
        if (!m_versionTimer)
        {
            m_versionTimer = DispatcherQueue().CreateTimer();
            m_versionTimer.Interval(std::chrono::seconds(2));
            m_versionTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                if (auto self = weak.get(); self && !self->m_closing) self->TrimVersions();
            });
        }
        if (!m_versionTimer.IsRunning()) m_versionTimer.Start();
    }
}
