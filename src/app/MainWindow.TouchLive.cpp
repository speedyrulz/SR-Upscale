// Touch-up in the viewer: what the user draws is on screen at once, and stays there until the upscale has it.
//
// The pictures in the viewer (the photo, the edited photo where no tile is there yet, the upscale) are never written into. TouchShow knows which
// strokes each of them has in its pixels already and which it is to show; the difference is laid on when a part of a picture goes to the graphics
// card (ViewRenderer::SetPaint). So a tile brings its pixels and what was drawn into them in one go, and nothing is ever seen twice.
//
//   The stroke under the pointer: drawn on the UI thread, once for each frame, for the part in view at the resolution of the screen (m_live).
//   All strokes, exactly: on one worker thread, at the size of the job's input (DrawLayers); the job takes them from there (LayersFor).
//   A slider of the whole photo: laid on as the strokes are, before each frame (ShowSliders), on whatever sliders a picture was made with. While it is
//   held no tile is computed (SliderHeld); then the new ones take their places among those from before.
#include "pch.h"
#include "MainWindow.xaml.h"
#include "FrameTimes.h"

#include "AppContext.h"

#include <cmath>

using namespace winrt;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // (The viewer has no picture without a level.)
        PixelSize SizeOf(ImagePyramid const& picture) { return {picture.levels[0].w, picture.levels[0].h}; }
        SourceRect AllOf(ImagePyramid const& picture) { return {0, 0, double(picture.levels[0].w), double(picture.levels[0].h)}; }
        bool SameRect(SourceRect const& a, SourceRect const& b) { return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h; }
    }

    // ---- the pictures ------------------------------------------------------------------------------------------

    void MainWindow::SetupTouchView()
    {
        m_renderer->SetPaint([this](ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at, uint8_t* to, size_t stride) {
            return PaintTouch(layer, picture, fills, level, at, to, stride, true, m_renderer->Roughly());
        }, [this] { return m_touchShow.Waits(); });
        m_renderer->SetPaintLater([this] { return PaintLater(); });
        m_renderer->SetWake([weak = get_weak(), dispatcher = DispatcherQueue()] {
            dispatcher.TryEnqueue([weak] {
                auto const self = weak.get();
                if (!self || self->m_closing) return;
                Frames().Counts(FrameTimes::What::Arrived);
                self->AskFrame();
            });
        });
        // The graphics card's way for the sliders goes by the same (ViewRenderer::OnCard).
        auto const place = [this](ImagePyramid const& picture, SourceRect const& fills, int level) {
            return LevelPlace(m_shownRegion, SizeOf(*m_image), fills, SizeOf(picture), {picture.levels[size_t(level)].w, picture.levels[size_t(level)].h});
        };
        ViewRenderer::OnCard way;
        way.ask = [this, place](ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at) {
            if (!m_image || m_shownRegion.w <= 0 || m_shownRegion.h <= 0) return CardMove{};
            TouchPlace const here = place(picture, fills, level);
            return m_veil.Lies(layer, here, at) ? CardMove{} : m_touchShow.ForCard(layer, here, at); // the masks of Restore are laid on by the processor
        };
        way.parts = [this, place](ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at) {
            if (!m_image || m_shownRegion.w <= 0 || m_shownRegion.h <= 0) return std::vector<CardPart>();
            TouchPlace const here = place(picture, fills, level);
            return m_veil.Lies(layer, here, at) ? std::vector<CardPart>() : m_touchShow.CardParts(layer, here, at);
        };
        way.on = [this, place](ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at) { return m_touchShow.OnShown(place(picture, fills, level), at); };
        way.plain = [this, place](ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at, std::vector<float>& rgb) {
            return m_touchShow.Plain(place(picture, fills, level), at, UnderTouch(), rgb);
        };
        way.numbers = NumbersOf(Ctx().engine);
        m_renderer->SetOnCard(std::move(way), Ctx().settings.sliderWay);
        m_touchShow.Engine(MoverOf(Ctx().engine));
        m_layersWorker = std::make_unique<SerialWorker>();
        m_fillWorker = std::make_unique<SerialWorker>();
    }

    // For the renderer, during a drawing, on several of its threads: nothing here changes meanwhile.
    // `masks`: with those of Restore, which are no part of the picture.
    bool MainWindow::PaintTouch(ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at, uint8_t* to, size_t stride, bool masks, bool quick) const
    {
        if (!m_image || m_shownRegion.w <= 0 || m_shownRegion.h <= 0) return false;
        HostImage const& from = picture.levels[size_t(level)];
        TouchPlace const place = LevelPlace(m_shownRegion, SizeOf(*m_image), fills, SizeOf(picture), {from.w, from.h});
        Pixels const own{from.Row(uint32_t(at.y)) + size_t(at.x) * 4, from.stride};
        bool const painted = m_touchShow.Paint(layer, place, at, own, to, stride, UnderTouch(), quick);
        return (masks && m_veil.Paint(layer, place, at, painted ? Pixels{to, stride} : own, to, stride)) || painted; // on top
    }

    // Where a hint is taken away its place gets the color of the photo, or of the edited photo, which has a signal's.
    TouchShow::UnderAt MainWindow::UnderTouch() const
    {
        return [this](TouchPlace const& place, PixelRect const& r, std::vector<uint8_t>& bgra) {
            bool const edited = m_standIn && !m_standInFirst;
            return PictureAt(edited ? *m_standIn : *m_image, edited ? m_standInRegion : m_shownRegion, m_shownRegion, SizeOf(*m_image), place, r, bgra);
        };
    }

    // The same with copies of all it goes by (they share the drawings and the pictures, which do not change).
    ViewRenderer::LaterPaint MainWindow::PaintLater() const
    {
        if (!m_image || m_shownRegion.w <= 0 || m_shownRegion.h <= 0 || !m_touchShow.Rests() || !m_veil.Rests()) return {};
        if (m_touchShow.Nothing() && m_veil.Nothing()) return {nullptr, true};
        struct Now
        {
            TouchShow show;
            RedrawVeil veil;
            std::shared_ptr<ImagePyramid const> photo, under;
            SourceRect shown, underRegion;
        };
        bool const edited = m_standIn && !m_standInFirst; // UnderTouch
        auto const now = std::make_shared<Now const>(Now{m_touchShow, m_veil, m_image, edited ? m_standIn : m_image, m_shownRegion, edited ? m_standInRegion : m_shownRegion});
        return {[now](ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at, uint8_t* to, size_t stride) {
            HostImage const& from = picture.levels[size_t(level)];
            TouchPlace const place = LevelPlace(now->shown, SizeOf(*now->photo), fills, SizeOf(picture), {from.w, from.h});
            Pixels const own{from.Row(uint32_t(at.y)) + size_t(at.x) * 4, from.stride};
            bool const painted = now->show.Paint(layer, place, at, own, to, stride, [&](TouchPlace const& of, PixelRect const& r, std::vector<uint8_t>& bgra) {
                return PictureAt(*now->under, now->underRegion, now->shown, SizeOf(*now->photo), of, r, bgra);
            });
            return now->veil.Paint(layer, place, at, painted ? Pixels{to, stride} : own, to, stride) || painted;
        }};
    }

    // Something else is to be drawn on this part of the photo.
    void MainWindow::RepaintTouch(SourceRect const& changed, bool same)
    {
        if (changed.w <= 0 || changed.h <= 0 || !m_image || !m_renderer) return;
        PixelSize const photo = SizeOf(*m_image);
        auto const repaint = [&](ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills) {
            m_renderer->Repaint(layer, PixelsAt(LevelPlace(m_shownRegion, photo, fills, SizeOf(picture), SizeOf(picture)), changed), same);
        };
        repaint(ViewLayer::Before, *m_image, m_shownRegion);
        if (m_standIn) repaint(ViewLayer::StandIn, *m_standIn, m_standInRegion);
        if (m_after) repaint(ViewLayer::After, *m_after, AllOf(*m_after));
        RequestRender();
    }

    // Another photo, or none.
    void MainWindow::ClearTouchView()
    {
        m_touchShow.Clear();
        m_veil.Clear();
        if (m_masksAsked.stop) *m_masksAsked.stop = true;
        m_masksAsked = {};
        m_shownRegion = {};
        m_inputPixel = 1;
        if (m_afterSourceStop) *m_afterSourceStop = true;
        m_afterSourceKey.clear();
        m_afterSourcePlace.clear();
        m_afterSourcePart.clear();
        SetStandIn(nullptr, {});
        m_sourceLight = {};
        m_slidersLight = m_lightAsked = nullptr;
        if (m_layersAsked.stop) *m_layersAsked.stop = true;
        uint64_t const number = m_layersAsked.number;
        m_layersAsked = {};
        m_layersAsked.number = *m_layersNewest = number + 1;
        if (m_layersWorker) m_layersWorker->Post([layers = m_layers] { layers->Clear(); }); // the memory
    }

    // The part of the photo that is in the viewer, and how large a pixel of the job's input is on it.
    void MainWindow::PlaceTouch(SourceRect const& region, PixelSize input)
    {
        m_shownRegion = region;
        m_inputPixel = input.w && input.h && region.w > 0 && region.h > 0 ? std::sqrt(region.w * region.h / (double(input.w) * input.h)) : 1;
        if (m_image) m_touchShow.Place(region, SizeOf(*m_image)); // (all of it is drawn anew in any case: ViewRenderer::SetGeometry)
    }

    ViewPlace MainWindow::PhotoPlace() const { return {m_shownRegion, m_inputPixel, m_view}; }

    // What the "after" side shows where the upscale has nothing. `made`: what of the touch-up is in it. `first`: it is the result of a first pass.
    void MainWindow::SetStandIn(std::shared_ptr<ImagePyramid const> picture, SourceRect const& region, TouchMade made, bool first)
    {
        if (!m_renderer) return;
        if (picture == m_standIn && first == m_standInFirst && (!picture || SameRect(region, m_standInRegion))) return;
        m_standIn = std::move(picture);
        m_standInRegion = region;
        m_standInFirst = first;
        bool const under = m_standIn && !first; // PaintTouch
        m_touchShow.UnderIs(under ? made.sliders : nullptr, under && made.laid);
        m_touchShow.StandInIs(std::move(made));
        m_renderer->SetAfterSource(m_standIn, region);
        RequestRender();
    }

    // What the tiles of a version were made with.
    TouchMade MainWindow::MadeOf(Version const& v)
    {
        TouchMade made{{}, {}, v.painted != nullptr};
        if (v.touchPicture) made.drawn = v.touchPicture->drawn, made.sliders = v.touchPicture->sliders, made.inside = v.touchPicture->inside;
        return made;
    }

    // Once all the tiles there are on screen, the upscaled side is of one state of the strokes: exactly that of its job. A tile that the job took over from the one
    // before has not been composed again, and a stroke that the model made nothing of still lies on it. Where a tile is missing the old picture stays, as it was.
    void MainWindow::AfterSettles()
    {
        if (!m_after || m_patchesDue != 0) return;
        auto const it = m_work.find(m_current);
        if (it == m_work.end() || !it->second.job || it->second.key != JobKey() || JobWaits(it->second)) return;
        EngineJob const& job = *it->second.job;
        srup_grid const& g = job.Grid();
        int32_t const done = job.TilesDone();
        if (job.Id() != m_afterJobId || done == 0 || (job.Id() == m_afterSettled && done == m_afterSettledTiles)) return;
        if (std::any_of(m_afterStale.begin(), m_afterStale.end(), [&](int32_t i) { return job.TileDone(i); })) return; // it is still to be composed
        std::vector<PixelRect> missing; // on the picture as it is shown, perhaps reduced, with the rounding of ComposePatch
        double const fx = double(m_after->Width()) / g.output_width, fy = double(m_after->Height()) / g.output_height;
        for (int32_t i = 0; done < g.tile_count && i < g.tile_count; ++i)
        {
            srup_tile_info info{};
            info.size = sizeof(info);
            if (job.TileDone(i) || Ctx().engine.srup_grid_tile(&g, i, 0, &info) != SRUP_OK) continue;
            srup_rect const& t = info.visible;
            int32_t const x0 = int32_t(std::lround(t.x * fx)), y0 = int32_t(std::lround(t.y * fy));
            missing.push_back({x0, y0, int32_t(std::lround((t.x + t.width) * fx)) - x0, int32_t(std::lround((t.y + t.height) * fy)) - y0});
        }
        m_afterSettled = job.Id();
        m_afterSettledTiles = done;
        RepaintTouch(m_touchShow.AfterStays(MadeOf(it->second), missing));
    }

    // ---- the sliders for the whole photo -----------------------------------------------------------------------

    // Whose light they go by on screen: the one the job goes by, as soon as it has an input.
    LightOf MainWindow::ShownLight()
    {
        if (auto const it = m_work.find(m_current); it != m_work.end() && it->second.light && it->second.input && it->second.base == JobKeyBase(m_current))
            return {it->second.light, it->second.input, nullptr, {}};
        if (m_sourceLight.photo != m_image || !SameRect(m_sourceLight.region, m_shownRegion)) m_sourceLight = {std::make_shared<PhotoLight>(), nullptr, m_image, m_shownRegion};
        return m_sourceLight;
    }

    // Measured as soon as the panel can be used: the first move of a slider is to find it there, and the table that Saturation and Vibrance need once.
    void MainWindow::MeasureLight(LightOf const& of)
    {
        if (m_lightAsked == of.light) return;
        m_lightAsked = of.light;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, LightOf of) -> fire_and_forget {
            co_await resume_background();
            ToneSliders any;
            any.saturation = 1;
            try
            {
                of.Position(Ctx().engine, any);
            }
            catch (std::bad_alloc const&) // the job of this photo tells of it
            {
            }
            dispatcher.TryEnqueue([weak] {
                if (auto self = weak.get(); self && !self->m_closing) self->ShowSliders();
            });
        }(get_weak(), DispatcherQueue(), of);
    }

    // Before each frame: the pictures in the viewer are to show the sliders as they are now.
    void MainWindow::ShowSliders()
    {
        if (!m_image || m_imageId != m_current || !StepsHere() || m_shownRegion.w <= 0 || m_shownRegion.h <= 0) return; // TouchShow has nothing then
        TouchStatePtr const touch = ShownTouch();
        ToneSliders const sliders = touch ? touch->touch.tones : ToneSliders{};
        SliderPositionPtr const now = m_touchShow.SlidersNow();
        bool const none = sliders == ToneSliders{};
        if (none && now) RepaintTouch(m_touchShow.Sliders(nullptr));
        if (none && !(m_touchLook && m_touchLook->panel && m_touchLook->contents)) return; // nothing is measured of a photo that is only looked at
        LightOf const of = ShownLight();
        bool const same = now && now->sliders == sliders, moves = PhotoMoves();
        if (same && m_slidersLight == of.light && (moves || !now->rough)) return;
        auto by = of.light;
        auto measure = by->Made();
        if (!measure)
        {
            MeasureLight(of); // then here again; a slider on its way goes by the photo's own light until then, if that is measured
            if (none || !m_sourceLight.light || m_sourceLight.photo != m_image || !SameRect(m_sourceLight.region, m_shownRegion)) return;
            by = m_sourceLight.light;
            measure = by->Made();
            if (!measure || (same && m_slidersLight == by && (moves || !now->rough))) return;
        }
        if (none) return;
        EngineError error;
        // (The card itself finds how light it is around a place, exactly, and the processor only for tiles with strokes, and roughly. At rest it is left to the threads that
        // paint: it can take a quarter of a second beside an upscale.)
        bool const card = moves && m_renderer->MovesOnCard();
        SliderPositionPtr const next = PositionOf(Ctx().engine, *measure, sliders, error, moves && (!card || m_renderer->MostByProcessor()), card || !moves, card);
        if (!next) return;
        SourceRect const changed = m_touchShow.Sliders(next);
        m_slidersLight = by;
        RepaintTouch(same ? AllOf(*m_image) : changed, same); // the same, by the light of the job's input now, or exact again
    }

    // A slider of the whole photo is on its way: only for these does the renderer draw less than it can (ViewRenderer::Moving).
    bool MainWindow::PhotoMoves() const
    {
        return m_touchMoving && m_touchMoving->item == m_current && m_touchMoving->slider != StepName::HeldColor && m_touchMoving->slider != StepName::HeldStrength;
    }

    // The pointer is down on a slider that changes the photo: from its first move on no tile is computed, for the next move would make it useless. It
    // goes up: the tiles for where the slider is now start at once, and the drag is one step, also when the next one comes right after it.
    void MainWindow::SliderHeld(bool held, bool mouse, uint32_t pointer)
    {
        if (held ? !m_slider.down.insert(pointer).second : !m_slider.down.erase(pointer)) return; // told twice
        if (!held && m_slider.down.empty()) return SliderLetGo();
        if (!held || m_slider.down.size() > 1) return; // another finger holds one, too
        m_slider.held = true;
        m_slider.mouse = mouse;
        if (mouse && m_touchMoving && !m_touchMoving->down) SettleMoving();
        Steps().Settle(CurrentStep()); // what the keys did just before is a step of its own
        m_renderer->PrepareMove();
        RequestRender(); // nothing new: it wakes the graphics card up before the first move
        if (m_touchMoving) SliderMoves(); // (a press beside the thumb has moved it already)
    }

    void MainWindow::SliderLetGo()
    {
        m_slider.down.clear();
        m_slider.held = m_slider.mouse = false;
        m_fineTimer.Rests();
        RequestRender(); // what has rested meanwhile (ViewRenderer::Rest)
        if (!std::exchange(m_slider.moved, false)) return;
        SettleMoving(TouchChange::Release);
        SettleSteps();
        m_heldSlider = StepName::None;
        PreviewAfterFrame(); // also when it is back where it was: the tiles were stopped
    }

    void MainWindow::SliderMoves()
    {
        if (!std::exchange(m_slider.moved, true)) StopPreview(); // the tiles it has stay
        if (PhotoMoves()) m_fineTimer.Moves();
    }

    // ---- the exact strokes -------------------------------------------------------------------------------------

    // The touch-up on screen: with a slider that is on its way.
    TouchStatePtr MainWindow::ShownTouch() const { return m_touchMoving && m_touchMoving->item == m_current ? m_touchMoving->state : TouchOf(m_current); }

    // Where the job's input lies on the photo; also before there is a job. (In Auto the photo's measure can change the size.)
    TouchPlace MainWindow::InputPlace() const
    {
        EngineApi const& api = Ctx().engine;
        if (auto const it = m_work.find(m_current); it != m_work.end() && it->second.input && it->second.source && it->second.base == JobKeyBase(m_current))
        {
            ItemWork const& w = it->second;
            return PlaceOf(api, SourceOf(api, w.source, w.input, w.options, w.measures, w.alpha));
        }
        PixelSize const photo = SizeOf(*m_image);
        InputPlan const plan = PlanFor(m_current, photo, StillOptions(m_current));
        if (plan.input.w && plan.input.h) return {plan.region, photo, plan.input};
        return {AllOf(*m_image), photo, photo}; // too small for Auto: it is only looked at
    }

    // Has the strokes of the photo shown drawn, unless they are, or are being drawn. Asked at every refresh.
    void MainWindow::DrawLayers()
    {
        if (!m_image || m_imageId != m_current || !StepsHere() || !m_layersWorker) return; // TouchShow has nothing then
        TouchStatePtr const touch = ShownTouch();
        uint64_t const local = touch ? touch->key.local : 0, strokes = m_touchShow.LastStroke();
        bool const grey = LinesOn(m_current);
        bool const asked = StrokeSignal(touch) && !grey; // else they are shown as drawn, until the photo's colors have them
        Engine::Fields const answer = asked ? StrokeAnswer(m_current, touch) : nullptr;
        std::vector<TouchPaint> const inside = m_touchShow.Inside();
        auto const told = [&](TouchPaint const& p) { return std::find(m_layersAsked.inside.begin(), m_layersAsked.inside.end(), p) != m_layersAsked.inside.end(); };
        bool const known = m_layersAsked.item == m_current && m_layersAsked.local == local && m_layersAsked.strokes == strokes && m_layersAsked.asked == asked &&
                           m_layersAsked.grey == grey && m_layersAsked.answer == answer && std::all_of(inside.begin(), inside.end(), told);
        if (known && !local) return;
        TouchPlace const place = local ? InputPlace() : TouchPlace{};
        if (known && place == m_layersAsked.place) return;

        // Never stopped because another stroke has come: after that all of them would have to be drawn anew.
        bool const elsewhere = m_layersAsked.item != m_current || !(m_layersAsked.place == place);
        if (elsewhere && local && m_layersAsked.stop) *m_layersAsked.stop = true;
        LayersAsked next;
        next.item = m_current;
        next.number = m_layersAsked.number + 1;
        next.strokes = strokes;
        next.local = local;
        next.asked = asked;
        next.grey = grey;
        next.answer = answer;
        next.inside = inside;
        next.place = place;
        *m_layersNewest = next.number;
        if (!local)
        {
            next.stop = m_layersAsked.stop;
            next.place = m_layersAsked.place;
            m_layersAsked = std::move(next);
            RepaintTouch(m_touchShow.Now({}, strokes));
            return;
        }
        next.stop = elsewhere || !m_layersAsked.stop ? std::make_shared<std::atomic<bool>>(false) : m_layersAsked.stop;
        next.wanted = std::make_shared<std::atomic<int32_t>>(0);
        auto const promise = std::make_shared<std::promise<TouchDrawn>>();
        next.drawn = promise->get_future().share();
        m_layersWorker->Post([weak = get_weak(), dispatcher = DispatcherQueue(), layers = m_layers, newest = m_layersNewest, id = m_current, number = next.number,
                              strokes, touch, asked, grey, answer, inside, place, stop = next.stop, wanted = next.wanted, promise] {
            // (Who waits for one that is left out hears of it from the promise.)
            if (*stop || (newest->load() != number && !wanted->load())) return;
            try
            {
                auto const stopped = [stop] { return stop->load(); };
                std::vector<TouchActionPtr> const& all = touch->touch.actions;
                StrokeLayers::Drawn const drawn = layers->Set(grey ? StrokesOnGrey(all, place.photo, stopped) : all, place, asked, answer, stopped);
                std::vector<TouchShow::New> paint;
                for (TouchPaint const& had : inside)
                    if (!*stop) paint.push_back({had, NewPaint(*had, touch->touch.actions, place, [stop] { return stop->load(); })});
                if (*stop) return;
                // First the viewer, then the job: no tile of it is on screen before this.
                dispatcher.TryEnqueue([weak, id, number, strokes, drawn, paint] {
                    if (auto self = weak.get()) self->OnLayersDrawn(id, number, strokes, drawn, paint);
                });
                promise->set_value(drawn.result);
            }
            catch (std::bad_alloc const&) // they stay as they were painted; the job tells of it
            {
                dispatcher.TryEnqueue([weak, id, number, strokes] {
                    auto const self = weak.get();
                    if (!self || self->m_closing || id != self->m_current || self->m_layersAsked.item != id || self->m_layersAsked.number != number) return;
                    self->m_touchShow.GaveUp(strokes); // or the viewer would wait for them for ever
                    self->RequestRender();
                });
            }
        });
        m_layersAsked = std::move(next);
    }

    // A picture with other strokes inside its colors is on screen: which of now's are new for it? Before each frame.
    void MainWindow::TellNewPaint()
    {
        std::vector<TouchPaint> const inside = m_touchShow.Inside(), &told = m_layersAsked.inside;
        if (std::any_of(inside.begin(), inside.end(), [&](TouchPaint const& p) { return std::find(told.begin(), told.end(), p) == told.end(); })) DrawLayers();
    }

    void MainWindow::OnLayersDrawn(uint64_t id, uint64_t number, uint64_t strokes, StrokeLayers::Drawn const& drawn, std::vector<TouchShow::New> paint)
    {
        if (m_closing || id != m_current || m_layersAsked.item != id || m_layersAsked.number != number) return;
        RepaintTouch(m_touchShow.Now(drawn.result, drawn.strokes, strokes, std::move(paint)));
        TouchNote(m_layersAsked.answer ? "the model's colors are shown" : "the strokes are drawn exactly");
    }

    // The same for the masks of the Restore brush, which are in no picture.
    void MainWindow::DrawMasks()
    {
        if (!m_image || m_imageId != m_current || !StepsHere() || !m_layersWorker) return;
        TouchStatePtr const touch = ShownTouch();
        uint64_t const redraw = touch ? touch->key.redraw : 0, strokes = m_veil.LastStroke();
        TouchPlace const place = redraw ? InputPlace() : TouchPlace{};
        if (m_masksAsked.item == m_current && m_masksAsked.redraw == redraw && m_masksAsked.strokes == strokes && m_masksAsked.place == place) return;
        if (m_masksAsked.stop) *m_masksAsked.stop = true;
        m_masksAsked = {m_current, redraw, strokes, place, std::make_shared<std::atomic<bool>>(false)};
        if (!redraw) return RepaintTouch(m_veil.Now({}, strokes));
        m_layersWorker->Post([weak = get_weak(), dispatcher = DispatcherQueue(), strokes, touch, place, stop = m_masksAsked.stop] {
            if (*stop) return;
            try
            {
                auto masks = std::make_shared<std::vector<RedrawVeil::Mask>>(RedrawVeil::Draw(touch->touch.actions, place, [stop] { return stop->load(); }));
                dispatcher.TryEnqueue([weak, strokes, masks, stop] {
                    auto const self = weak.get();
                    if (!self || self->m_closing || *stop || self->m_masksAsked.stop != stop) return;
                    self->RepaintTouch(self->m_veil.Now(std::move(*masks), strokes));
                    self->TouchNote("the masks are drawn exactly");
                });
            }
            catch (std::bad_alloc const&) // the stroke as it was painted stays
            {
                dispatcher.TryEnqueue([weak, strokes, stop] {
                    auto const self = weak.get();
                    if (!self || self->m_closing || *stop || self->m_masksAsked.stop != stop) return;
                    self->m_veil.GaveUp(strokes);
                    self->RequestRender();
                });
            }
        });
    }

    // The strokes of `touch` for its job, when they are those of the viewer; `answer`: with the colors that the model gave for them.
    MainWindow::LayersWish MainWindow::LayersFor(uint64_t id, TouchStatePtr const& touch, Engine::Fields const& answer)
    {
        if (!touch || !touch->key.local || m_layersAsked.item != id || m_layersAsked.local != touch->key.local || !m_layersAsked.wanted) return {};
        if (m_layersAsked.answer != answer || m_layersAsked.asked != (answer != nullptr) || m_layersAsked.grey != LinesOn(id)) return {};
        auto const wanted = m_layersAsked.wanted;
        ++*wanted;
        return {m_layersAsked.drawn, std::shared_ptr<void const>(wanted.get(), [wanted](void const*) { --*wanted; })};
    }

    // A slider on its way, before the photo's touch-up has it.
    void MainWindow::ShowTouch()
    {
        DrawLayers();      // the strength of what is held
        DrawMasks();
        SyncAfterSource(); // the first change of a photo gives the "after" side a picture of its own
        UpdateTouchUi();
        RequestRender(); // ShowSliders
    }

    // ---- the stroke under the pointer --------------------------------------------------------------------------

    // The part in view, two pixels of the screen more on each side, as fine as the screen; finer than the job's input would be of no use.
    TouchPlace MainWindow::LivePlace() const
    {
        ViewPlace const p = PhotoPlace();
        SourceRect const& all = p.region;
        ViewPoint const a = PhotoAt(p, {-2, -2}), b = PhotoAt(p, {m_view.viewW + 2, m_view.viewH + 2});
        double const x0 = std::clamp(a.x, all.x, all.x + all.w), x1 = std::clamp(b.x, all.x, all.x + all.w);
        double const y0 = std::clamp(a.y, all.y, all.y + all.h), y1 = std::clamp(b.y, all.y, all.y + all.h);
        double const fine = std::min({1 / p.inputPixel, p.Across(), p.Down()});
        auto const pixels = [&](double length) { return uint32_t(std::max(1.0, std::ceil(length * fine))); };
        return {{x0, y0, std::max(x1 - x0, 1e-3), std::max(y1 - y0, 1e-3)}, SizeOf(*m_image), {pixels(x1 - x0), pixels(y1 - y0)}};
    }

    void MainWindow::BeginStroke(ViewPoint at)
    {
        ViewTool const tool = ActiveTool();
        ViewPlace const place = PhotoPlace();
        if (!ToolDraws() || !m_image || !place.Ok()) return;
        SettleMoving();
        StopPreview(); // the tiles it has stay
        TouchPanel const& values = Ctx().settings.touch;
        bool const tones = tool == ViewTool::Dodge || tool == ViewTool::Burn;
        StrokeNow s;
        s.item = m_current;
        s.style.tool = tool == ViewTool::Brush ? TouchTool::Brush : tool == ViewTool::Eraser ? TouchTool::Eraser : tool == ViewTool::Dodge ? TouchTool::Dodge :
                       tool == ViewTool::Redraw ? TouchTool::Redraw : TouchTool::Burn;
        if (tool == ViewTool::Redraw) s.style.method = RedrawMethodNow();
        if (tool == ViewTool::Brush) s.style.a = values.color.hint.a, s.style.b = values.color.hint.b, s.style.light = PickedLight(values.color);
        s.style.strength = uint8_t(tones ? values.toneStrength : tool == ViewTool::Brush ? HintStrength() : 100);
        s.style.feather = uint8_t(values.FeatherOf(tool));
        s.style.radius = RadiusFor(place, values.size, ViewerPanel().CompositionScaleX());
        m_stroke = std::move(s);
        AddStrokePoint(at);
    }

    void MainWindow::AddStrokePoint(ViewPoint at)
    {
        if (!m_stroke) return;
        TouchPoint const p = TouchPointAt(PhotoPlace(), at);
        if (!m_stroke->points.empty() && m_stroke->points.back() == p) return;
        m_stroke->points.push_back(p);
        m_stroke->last = at;
        RequestRender(); // all that have come by then are drawn together
    }

    // Before each frame.
    void MainWindow::DrawStroke()
    {
        if (!m_stroke) return;
        StrokeNow& s = *m_stroke;
        try
        {
            TouchPlace const place = LivePlace();
            bool const anew = !m_live.Drawing() || !(place == s.place);
            if (anew)
            {
                m_live = TouchLayers();
                m_live.Set({}, place);
                TouchAction style = s.style;
                if (style.tool == TouchTool::Eraser || style.tool == TouchTool::Redraw) // on nothing: how much it takes away (TouchLive.h), or its mask
                    style.tool = TouchTool::Brush, style.a = style.b = 0, style.light = -1, style.strength = 100;
                if (HasColor(style.tool)) style.strength = 100; // (LayStroke)
                m_live.Begin(style);
                s.place = place;
                s.drawn = 0;
            }
            if (s.drawn == s.points.size()) return;
            PixelRect changed;
            for (; s.drawn < s.points.size(); ++s.drawn)
            {
                PixelRect const r = m_live.Extend(s.points[s.drawn]);
                if (r.w <= 0 || r.h <= 0) continue;
                if (changed.w <= 0)
                {
                    changed = r;
                    continue;
                }
                int32_t const x1 = std::max(changed.x + changed.w, r.x + r.w), y1 = std::max(changed.y + changed.h, r.y + r.h);
                changed.x = std::min(changed.x, r.x);
                changed.y = std::min(changed.y, r.y);
                changed.w = x1 - changed.x;
                changed.h = y1 - changed.y;
            }
            if (changed.w <= 0 && !anew) return;
            PixelRect const part = anew ? PixelRect{} : changed;
            if (s.style.tool == TouchTool::Redraw || s.style.tool == TouchTool::Eraser) RepaintTouch(m_veil.Stroke(m_live.Now(), s.style.tool, part));
            if (s.style.tool != TouchTool::Redraw)
                RepaintTouch(m_touchShow.Stroke(m_live.Now(), s.style.tool, part, HasColor(s.style.tool) ? s.style.strength / 100.0f : 1.0f));
        }
        catch (std::bad_alloc const&)
        {
            DropStroke();
        }
    }

    // The pointer has gone up, or something else ends the stroke: it is one more action of the photo.
    void MainWindow::EndStroke()
    {
        SettleMoving(); // a slider under another finger: its step comes before this one
        DrawStroke();   // the points that no frame has shown yet
        if (!m_stroke) return;
        StrokeNow s = std::move(*m_stroke);
        TouchTool const tool = s.style.tool;
        m_stroke.reset();
        TouchActionPtr const thinned = m_live.Drawing() ? m_live.End() : nullptr; // without the points that say nothing new
        m_live = TouchLayers();
        TakeFillAnswers(); // these fills come before it
        std::optional<TouchUp> next;
        bool const waits = m_fills.Any();
        if (thinned && s.item == m_current)
        {
            s.style.points = thinned->points;
            if (!waits) next = WithAction(TouchSeen(), std::move(s.style));
            else if (Steps().Settle(CurrentStep()); m_fills.Stroke(std::move(s.style), Steps().Last())) next = TouchWithFills();
        }
        m_touchShow.StrokeEnds(); // it stays on top until it is drawn exactly
        m_veil.StrokeEnds();
        if (tool == TouchTool::Redraw) RepaintTouch(m_veil.Everything()); // fainter from now on
        TouchNote("a stroke has ended");
        if (next)
        {
            // Its tiles first, from the pointer on.
            double const z = m_view.zoom * m_shownReduction;
            m_previewFocusX = (s.last.x - m_view.ox) / z;
            m_previewFocusY = (s.last.y - m_view.oy) / z;
            m_previewFocusSet = true;
            bool const fits = FitsRecord(next->actions);
            if (EditTouch(std::move(*next)))
            {
                UpdateToolPointer();
                return;
            }
            if (waits) m_fills.TakeBack();
            if (!fits) ShowMessage(Str(L"MsgTouchUpFull"), Microsoft::UI::Xaml::Controls::InfoBarSeverity::Warning);
        }
        DrawLayers(); // without it
        DrawMasks();
        RequestPreview();
        UpdateToolPointer();
    }

    // It is taken back: no step, as if it had not been.
    void MainWindow::DropStroke()
    {
        m_gesture.Escape();
        DiscardStroke();
    }

    void MainWindow::DiscardStroke()
    {
        if (!m_stroke) return;
        m_stroke.reset();
        m_live = TouchLayers();
        RepaintTouch(m_touchShow.StrokeDropped());
        RepaintTouch(m_veil.StrokeDropped());
        TakeFillAnswers();
        RequestPreview();
        UpdateToolPointer();
    }

    // The photo, the view or the run is to be another: it ends here, as if the pointer had gone up.
    void MainWindow::LeaveStroke()
    {
        if (m_gesture.Leave().first == ToolGesture::Do::End || m_stroke) EndStroke();
    }

    // ---- the pause before the tiles ----------------------------------------------------------------------------

    // After a change of the touch-up the tiles wait a moment: another one may follow.
    void MainWindow::PausePreview(TouchChange how)
    {
        srup_grid grid{}, first{};
        grid.size = sizeof(grid);
        bool const onePass = CurrentGrid(grid, &first) && (first.tile_count ? first : grid).tiling == SRUP_TILING_WHOLE;
        m_previewNotBefore = std::chrono::steady_clock::now() + TouchPause(how, onePass);
    }

    // Asked when there are tiles to compute: true when they are to wait. Then they are asked for again by themselves.
    bool MainWindow::PreviewPaused()
    {
        if (!m_gesture.Drawing() || m_gesture.Taps())
        {
            auto const left = TimeLeft(std::chrono::steady_clock::now(), m_previewNotBefore);
            if (left.count() <= 0) return false;
            StopPreview();
            StartPreviewTimer(left);
        }
        m_previewDue = true;
        return true;
    }
}
