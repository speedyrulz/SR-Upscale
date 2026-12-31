// Fill in Touch-up: a click finds the object there and lays the color on it (ObjectFinder.h). The network looks at the photo as soon as the
// tool is chosen, on a thread of its own, so that a click is answered at once; it always sees the photo as it was read, whatever the sliders
// say. The fill is one more action of the photo, like a stroke (EditTouch), and keeps the area that was found: nothing is looked for again.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // Fill is chosen and can be used; also while the eyedropper picks a color for it.
    bool MainWindow::FillReady() const
    {
        ViewTool const tool = ActiveTool();
        return (tool == ViewTool::Fill || (tool == ViewTool::Pick && m_toolBefore == ViewTool::Fill)) && m_image && m_objects && m_fillWorker && HasSelectionModel();
    }

    ObjectFinder::Where MainWindow::FinderWhere() const { return {SelectionModelFile(), ColorizeDevice()}; }

    // Wherever the tool, the photo or the model may have become another. What the network needs on the card is there only as long as the tool is.
    void MainWindow::SyncFill()
    {
        if (!m_objects || !m_fillWorker) return;
        if (m_fills.Any() && m_fills.Photo() != m_image) DropFills();
        std::shared_ptr<ImagePyramid const> photo = FillReady() ? m_image : nullptr;
        // The brush needs no more than the network itself, for each of its strokes on a photo that is colored from black and white.
        ViewTool const tool = ActiveTool();
        bool const lines = !photo && (tool == ViewTool::Brush || (tool == ViewTool::Pick && m_toolBefore == ViewTool::Brush)) && m_image && HasSelectionModel() && LinesOn(m_current);
        if (photo == m_fillPhoto && lines == m_fillForLines) return;
        m_fillPhoto = photo;
        m_fillForLines = lines;
        uint64_t const number = ++*m_fillNumber;
        if (lines)
        {
            m_fillWorker->Post([finder = m_objects, where = FinderWhere(), newest = m_fillNumber, number] {
                if (*newest == number) finder->Keep(where);
            });
            return;
        }
        if (!photo)
        {
            m_fillWorker->Post([finder = m_objects, newest = m_fillNumber, number] {
                if (*newest == number) finder->Release();
            });
            return;
        }
        m_fillWorker->Post([finder = m_objects, where = FinderWhere(), seen = std::weak_ptr(photo), newest = m_fillNumber, number] {
            if (*newest != number) return; // the list is being gone through
            auto const photo = seen.lock(); // held only now: many may wait here while a model is loaded
            if (!photo) return;
            try
            {
                finder->Look(where, photo); // what goes wrong here goes wrong at the click too, which tells
            }
            catch (std::bad_alloc const&)
            {
            }
        });
    }

    void MainWindow::FillAt(ViewPoint at)
    {
        ViewPlace const place = PhotoPlace();
        if (ActiveTool() != ViewTool::Fill || !FillReady() || !place.Ok() || !Reaches(place, at, {})) return; // without the model the panel says what is missing
        // The second click of a double-click is no other fill, and it may have moved by a pixel, to a point with an area a little different.
        TouchPanel const& values = Ctx().settings.touch;
        FillPress const press{GetTickCount64(), m_current, at, values.color.hint, PickedLight(values.color), HintStrength(), values.area};
        double const reach = 6 * ViewerPanel().CompositionScaleX();
        bool const twice = m_fillPress && press.ms - m_fillPress->ms <= GetDoubleClickTime() && m_fillPress->item == press.item && m_fillPress->color == press.color && m_fillPress->light == press.light &&
                           m_fillPress->strength == press.strength && m_fillPress->area == press.area && std::hypot(at.x - m_fillPress->at.x, at.y - m_fillPress->at.y) <= reach;
        m_fillPress = press;
        if (twice) return;
        SyncFill();
        SettleSteps();  // these come before this one
        StopPreview();  // it would keep the card until its next tile is there, and with this fill the tile is of no use
        PixelSize const size{m_image->Width(), m_image->Height()};
        TouchPoint point = TouchPointAt(place, at);
        point.x = std::clamp(point.x, 0, int32_t(4 * size.w) - 1); // the right and the bottom edge belong to the last pixel
        point.y = std::clamp(point.y, 0, int32_t(4 * size.h) - 1);
        FillClick asked{m_current, m_image, size, point, values.color.hint, press.strength, values.area};
        asked.light = press.light;
        FillClick const& click = m_fills.Add(std::move(asked), TouchSeen().actions, Steps().Last());
        TouchNote("a click of Fill");
        FindObject(click);
        UpdateToolPointer();
        UpdateTouchUi(); // Undo
    }

    void MainWindow::FindObject(FillClick click)
    {
        m_fillWorker->Post([weak = get_weak(), dispatcher = DispatcherQueue(), finder = m_objects, where = FinderWhere(), click = std::move(click)] {
            FoundAreas areas;
            EngineError error;
            auto const part = [](int32_t at, uint32_t size) { return float(at / 4.0 / std::max(size, 1u)); };
            try
            {
                error = finder->Find(where, click.photo, part(click.point.x, click.photo->Width()), part(click.point.y, click.photo->Height()), areas);
            }
            catch (std::bad_alloc const&)
            {
                error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            }
            if (click.again) finder->Release(); // on so full a card the next tiles need its place
            dispatcher.TryEnqueue([weak, number = click.number, areas, error] {
                if (auto self = weak.get(); self && !self->m_closing) self->OnFillAnswer(number, areas, error);
            });
        });
    }

    void MainWindow::OnFillAnswer(uint64_t number, FoundAreas const& areas, EngineError const& error)
    {
        if (error.status == SRUP_E_DEVICE_LOST && m_engine) // whoever asked: nothing on the card can be used any more
            m_engine->DeviceLost([weak = get_weak()] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                self->m_modelState = ModelState::NotLoaded;
                self->m_loadedModel.clear();
                self->UpdateModelUi();
            });
        if (m_stroke) // nothing changes under it
        {
            m_fillAnswers.push_back({number, areas, error});
            return;
        }
        FillClick* const click = m_fills.Waiting(number);
        if (!click) return; // taken back
        if (error.status == SRUP_E_DEVICE_OUT_OF_MEMORY && !click->again && m_engine && !m_running && !m_videoRunning)
        {
            // The upscaler may keep more for its next tiles than this needs.
            click->again = true;
            m_engine->Trim([weak = get_weak(), number] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                if (FillClick const* const again = self->m_fills.Waiting(number)) self->FindObject(*again);
            });
            return;
        }
        if (!OnObjectFound(FillClick(*click), areas, error)) RequestPreview(); // the click has stopped it
        UpdateToolPointer();
        UpdateTouchUi();
    }

    // Those that came during a stroke, which is over.
    void MainWindow::TakeFillAnswers()
    {
        for (FillAnswer const& a : std::exchange(m_fillAnswers, {})) OnFillAnswer(a.number, a.areas, a.error);
    }

    // The photo as it is to be with what was done while clicks wait.
    TouchUp MainWindow::TouchWithFills() const
    {
        TouchUp next = TouchSeen();
        next.actions = m_fills.Now();
        return next;
    }

    // Leaves out the clicks that still wait for their object. What was done since stays. false: there are none.
    bool MainWindow::DropFills()
    {
        if (!m_fills.Any()) return false;
        m_fills.Drop();
        m_fillPress.reset();
        UpdateToolPointer();
        RequestPreview(); // the click has stopped it
        return true;
    }

    // true: the photo is another now. (The fill may be hidden, or wait for one before it.)
    bool MainWindow::OnObjectFound(FillClick const& click, FoundAreas const& areas, EngineError const& error)
    {
        if (click.item != m_current || click.photo != m_image || EditsOff() || TouchHeld(m_current) || !StepsHere())
        {
            DropFills();
            return false;
        }
        SettleMoving();
        // What Hold changed after it may belong to what was there before.
        auto const leave = [&] {
            m_fills.Leave(click.number);
            TouchUp next = TouchWithFills();
            if (!(next == TouchSeen())) return EditTouch(std::move(next));
            SetTouch(m_current, StateNow(next)); // what the click had parted may be one group now
            return false;
        };
        if (!error.Ok())
        {
            if (error.status == SRUP_E_NOT_FOUND) RenewSelectionModel(); // the file is gone: the panel offers it again
            ShowMessage(error.status == SRUP_E_DEVICE_OUT_OF_MEMORY ? StrF(L"MsgFillNoMemory", {FormatBytes(error.neededBytes), FormatBytes(error.freeBytes)})
                        : error.status == SRUP_E_HOST_OUT_OF_MEMORY ? Str(L"MsgHostMemory")
                        : error.status == SRUP_E_DEVICE_LOST        ? Str(L"MsgDeviceLost")
                                                                    : StrF(L"MsgFillFailed", {std::wstring(to_hstring(error.message))}),
                        InfoBarSeverity::Error);
            return leave();
        }
        if (!FillOf(click, areas))
        {
            ShowMessage(Str(L"MsgFillNothing"), InfoBarSeverity::Informational);
            return leave();
        }
        m_fillsFound.Add(m_current, click.point, areas);
        m_fills.Answer(click.number, areas);
        TouchUp next = TouchWithFills();
        if (next == TouchSeen()) return false; // it is filled already, or waits for one before it
        if (!FitsRecord(next.actions))
        {
            ShowMessage(Str(L"MsgTouchUpFull"), InfoBarSeverity::Warning);
            m_fills.Drop(); // (it has none of them)
            return false;
        }
        // Its tiles first, from the click on.
        if (ViewPlace const place = PhotoPlace(); place.Ok())
        {
            double const z = m_view.zoom * m_shownReduction;
            ViewPoint const at = ScreenAt(place, {click.point.x / 4.0, click.point.y / 4.0});
            m_previewFocusX = (at.x - m_view.ox) / z;
            m_previewFocusY = (at.y - m_view.oy) / z;
            m_previewFocusSet = true;
        }
        if (!EditTouch(std::move(next))) return false;
        TouchNote("an object is filled");
        return true;
    }
}
