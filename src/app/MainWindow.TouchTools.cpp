// The tools of Touch-up over the viewer: what a press, a move or a key does while one is chosen, the ring under the pointer, the eyedropper; and
// when the panel is there and can be used. What belongs together is decided in plain C++ (TouchView.h: ToolGesture; TouchRules.h: LookOf).
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "OldColor.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    using Do = ToolGesture::Do;

    // ---- when it can be used -----------------------------------------------------------------------------------

    TouchBlock MainWindow::TouchBlocked()
    {
        QueueItem const* const item = m_queue.Find(m_current);
        TouchSituation s;
        s.oldColors = kOldColor;
        s.simple = !Ctx().settings.advanced;
        s.item = item != nullptr;
        s.video = item && item->kind == ItemKind::Video;
        s.viewOnly = item && item->viewOnly;
        s.engine = m_engine != nullptr;
        s.running = m_running || m_videoRunning; // a run on a rented GPU leaves the other photos as they were
        s.rented = TouchHeld(m_current);
        s.image = m_image && m_imageId == m_current; // (while another file is being shown, m_image is still the one before)
        s.failed = m_imageFailed;
        return WhyNotTouch(s);
    }

    // The button, the panel and what it shows of the photo. Called wherever something of it may be another, many times in a run.
    void MainWindow::UpdateTouchUi()
    {
        UpdateTreatAs();
        if (m_closing || !m_touchHost) return;
        TouchBlock const why = TouchBlocked();
        TouchLook const look = LookOf(why, Ctx().settings.touch.open);
        if (!m_touchLook || !(*m_touchLook == look) || m_touchWhy != why)
        {
            m_touchLook = look;
            m_touchWhy = why;
            if (!look.drawing) LeaveStroke();
            ShowTouchLook(look, why);
            SyncAfterSource(); // the edited photo has a picture of its own while it can be drawn on
            UpdateToolPointer();
        }
        SyncFill();
        if (!look.panel) return;
        TouchPaneState state;
        state.fill = HasSelectionModel();
        if (auto const lines = LinesShown(); !lines || *lines) // (not known yet: nothing is said)
        {
            if (lines && !((*lines)->info.strokes_shown > 0)) state.flat = Str(L"TouchFlatLook");
        }
        else if (m_adapters && !m_scanPending && !StrokeSignal()) // (not known yet: nothing is said)
            state.flat = Str(ColorizeDevice() < 0 ? L"TouchFlatGpu" : !AdaptersRun() ? L"TouchFlatModel" : L"TouchFlatSignal");
        // (Not known yet, or no photo: the colors stay as they are, and do not change twice.)
        if (auto const chosen = LinesChosen()) m_palette = *chosen ? (*chosen)->palette : nullptr;
        state.palette = m_palette;
        HintStrength();
        state.strength = m_hintHasStrength;
        TouchUp const touch = TouchSeen();
        SettingsStep const now = CurrentStep();
        // Undo takes back a click that waits too, which is a new step: there is nothing to redo then.
        bool const waits = m_fills.Any() && !Steps().OtherSince(m_fills.LastStep(), now);
        StepName const back = waits ? m_fills.LastName() : Steps().Name(-1, now), again = m_fills.Any() ? StepName::None : Steps().Name(1, now);
        state.contents = look.contents;
        state.undo = look.contents && (back != StepName::None || (m_touchMoving && m_touchMoving->item == m_current));
        state.redo = look.contents && again != StepName::None;
        state.reset = look.contents && !touch.Empty();
        state.tones = touch.tones;
        std::tie(state.redrawOff, state.softOff) = RedrawOff();
        if (state.redrawOff.empty()) state.redrawOff = RestoreOffHere();
        ShowTouchState(std::move(state), back, again);
    }

    // Why the Restore brush, and why its Soft alone, can do nothing with the photo shown; empty: it can. Not known yet: nothing is said.
    std::pair<std::wstring, std::wstring> MainWindow::RedrawOff()
    {
        if (!m_adapters || m_scanPending) return {};
        if (ColorizeDevice() < 0) return {std::wstring(Str(L"RedrawOffGpu")), {}};
        if (!AdaptersRun()) return {std::wstring(Str(L"RedrawOffModel")), {}};
        if (int32_t const scale = ScaleShown(); scale && !SoftAt(scale)) return {{}, std::wstring(Str(L"RedrawOffScale"))};
        return {};
    }

    // Why there is nothing to paint for it here, though strokes of a saved picture are drawn: at 1x.
    std::wstring MainWindow::RestoreOffHere()
    {
        int32_t const scale = ScaleShown();
        return scale && !ClearAt(scale) ? std::wstring(Str(L"SmallFacesNoteScale")) : std::wstring();
    }

    // The scale of the job of the photo shown; before there is one for these settings the one that is set. With Auto and
    // True size each photo gets its own, not known until then: 0.
    int32_t MainWindow::ScaleShown()
    {
        auto const w = m_work.find(m_current);
        bool const made = w != m_work.end() && w->second.job && w->second.base == JobKeyBase(m_current);
        if (made) return AskedScale(w->second);
        UpscaleOptions const o = InEffect(m_current);
        if (o.resize.mode == ResizeMode::Auto) return 0;
        if (o.resize.mode == ResizeMode::TrueSize) // at 4x if it shrinks the photo, which the measure tells
        {
            auto const known = m_sizeById.find(m_current);
            if (known == m_sizeById.end() || known->second.w == 0 || (!MeasureOf(m_current) && KeepOf(m_current) <= 0)) return 0;
            return PlanFor(m_current, known->second, o).sized.Active() ? 4 : o.scale;
        }
        return Twice(m_current) ? 4 : o.scale;
    }

    bool MainWindow::RedrawWorks() { return RedrawOff().first.empty(); }

    // Whether a press on the photo begins a stroke.
    bool MainWindow::ToolDraws()
    {
        ViewTool const tool = ActiveTool();
        return Draws(tool) && (tool != ViewTool::Redraw || (RedrawWorks() && RestoreOffHere().empty()));
    }

    // What the next stroke is redrawn with.
    RedrawMethod MainWindow::RedrawMethodNow()
    {
        return Ctx().settings.touch.method == 1 && RedrawOff().second.empty() ? RedrawMethod::Soft : RedrawMethod::Clear;
    }

    // The tool that works on the photo now; Move wherever they have nothing to do.
    ViewTool MainWindow::ActiveTool() const { return m_touchLook && m_touchLook->drawing && !m_closing ? m_tool : ViewTool::Move; }

    void MainWindow::ToolChosen(ViewTool tool, bool byPointer)
    {
        LeaveStroke();
        if (tool != ViewTool::Pick) m_toolBefore = tool; // the eyedropper gives a color to the one that comes back after it
        m_tool = tool;
        SyncFill();
        SyncAfterSource();
        UpdateToolPointer();
        if (byPointer) ViewerPanel().Focus(FocusState::Programmatic); // the keys of the tools work at once
    }

    // ---- the pointer -------------------------------------------------------------------------------------------

    void MainWindow::SetupTools()
    {
        // The ring: a line that is seen on white and on black. In one canvas that is moved as a whole, so that a move lays nothing out anew.
        m_ringHost = Canvas();
        m_ringHost.IsHitTestVisible(false);
        m_ringHost.Visibility(Visibility::Collapsed);
        Automation::AutomationProperties::SetAccessibilityView(m_ringHost, Automation::Peers::AccessibilityView::Raw);
        Canvas middle;
        m_ringAt = Media::TranslateTransform();
        middle.RenderTransform(m_ringAt);
        auto const line = [&](double thickness, Windows::UI::Color color, bool dashed) {
            Shapes::Ellipse e;
            e.StrokeThickness(thickness);
            e.Stroke(Media::SolidColorBrush(color));
            if (dashed)
            {
                Media::DoubleCollection dashes;
                dashes.Append(4);
                dashes.Append(3);
                e.StrokeDashArray(dashes);
            }
            e.UseLayoutRounding(false);
            middle.Children().Append(e);
            return e;
        };
        m_ring = {line(3.5, {0x99, 0, 0, 0}, false), line(1.5, {0xFF, 0xFF, 0xFF, 0xFF}, false), line(1, {0x59, 0, 0, 0}, false),
                  line(1, {0xFF, 0xFF, 0xFF, 0xFF}, true)};
        m_ringHost.Children().Append(middle);
        ViewerHost().Children().InsertAt(2, m_ringHost); // above the divider, below the labels and the bottom bar
        ViewerPanel().SizeChanged([this](auto const&, SizeChangedEventArgs const& e) {
            Media::RectangleGeometry clip; // a Canvas does not cut what sticks out
            clip.Rect({0, 0, e.NewSize().Width, e.NewSize().Height});
            m_ringHost.Clip(clip);
        });

        // Space moves the photo while it is held. Before the control that has the focus sees it: a button would be pressed.
        RootGrid().PreviewKeyDown([this](auto const&, Input::KeyRoutedEventArgs const& e) {
            if (e.Key() != Windows::System::VirtualKey::Space || (!m_panKey && !SpaceMovesPhoto())) return;
            e.Handled(true); // also when it repeats
            if (std::exchange(m_panKey, true)) return;
            UpdateToolPointer();
        });
        RootGrid().PreviewKeyUp([this](auto const&, Input::KeyRoutedEventArgs const& e) {
            if (e.Key() != Windows::System::VirtualKey::Space || !std::exchange(m_panKey, false)) return;
            e.Handled(true);
            UpdateToolPointer();
        });
        // [ and ]: by the place of the key, so that they work with other alphabets too.
        RootGrid().AddHandler(UIElement::KeyDownEvent(), box_value(Input::KeyEventHandler([this](IInspectable const&, Input::KeyRoutedEventArgs const& e) {
                                  int const key = int(e.Key());
                                  if ((key != VK_OEM_4 && key != VK_OEM_6) || !Draws(ActiveTool()) || TextHasFocus()) return;
                                  StepBrush(key == VK_OEM_6 ? 1 : -1, GetKeyState(VK_SHIFT) < 0);
                              })),
                              true);
        // Another window comes to the front: what is held down here is let go there, and nobody tells.
        Activated([this](auto const&, WindowActivatedEventArgs const& e) {
            if (e.WindowActivationState() != WindowActivationState::Deactivated) return;
            LeaveStroke();
            m_panKey = false;
            if (std::exchange(m_holdBefore, false)) RequestRender();
            UpdateToolPointer();
        });
    }

    bool MainWindow::TextHasFocus() const { return Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>() != nullptr; }

    // Whoever goes through the panel with the keyboard can still press its buttons, wherever the mouse lies.
    bool MainWindow::SpaceMovesPhoto()
    {
        if (ActiveTool() == ViewTool::Move) return false;
        auto const focused = Input::FocusManager::GetFocusedElement(Content().XamlRoot());
        if (focused.try_as<TextBox>()) return false;
        auto const element = focused.try_as<UIElement>();
        if (element && (element == ViewerPanel() || (m_divider && element == m_divider.as<UIElement>()))) return true;
        return m_pointerOver && (!element || element.FocusState() != FocusState::Keyboard);
    }

    PointerNow MainWindow::PointerOf(Microsoft::UI::Input::PointerPoint const& point, bool ctrl)
    {
        using Type = Microsoft::UI::Input::PointerDeviceType;
        auto const props = point.Properties();
        PointerNow p;
        p.id = point.PointerId();
        p.kind = point.PointerDeviceType() == Type::Touch ? PointerNow::Kind::Touch : point.PointerDeviceType() == Type::Pen ? PointerNow::Kind::Pen : PointerNow::Kind::Mouse;
        p.at = {point.Position().X * ViewerPanel().CompositionScaleX(), point.Position().Y * ViewerPanel().CompositionScaleY()};
        p.left = p.kind == PointerNow::Kind::Touch ? point.IsInContact() : props.IsLeftButtonPressed();
        p.middle = props.IsMiddleButtonPressed();
        p.ctrl = ctrl;
        p.ms = point.Timestamp() / 1000;
        return p;
    }

    // Does what the gesture says, and gives what is left for the viewer's own handler: Viewer, Pan or Nothing.
    Do MainWindow::Act(ToolGesture::Answer const& answer, ViewPoint at)
    {
        Do left = Do::Nothing;
        for (Do const what : {answer.first, answer.then})
            switch (what)
            {
            case Do::Viewer:
            case Do::Pan: left = what; break;
            case Do::Begin: BeginStroke(at); break;
            case Do::Point: AddStrokePoint(at); break;
            case Do::End: EndStroke(); break;
            case Do::Drop: DiscardStroke(); break; // the gesture may already be the next one's
            case Do::Pick: PickColor(at); break;
            case Do::Fill: FillAt(at); break;
            case Do::Nothing: break;
            }
        return left;
    }

    Do MainWindow::ToolPressed(PointerNow const& p)
    {
        m_pointerAt = p.at;
        m_pointerOver = p.kind != PointerNow::Kind::Touch;
        ViewTool const tool = ActiveTool();
        if (!m_gesture.Drawing() && tool != ViewTool::Move && p.left) TakeTypedValue(); // a number that is still being typed counts for this stroke
        bool reaches = false;
        if (ToolDraws())
        {
            ViewPlace const place = PhotoPlace();
            TouchPanel const& values = Ctx().settings.touch;
            reaches = place.Ok() && Reaches(place, p.at, RingFor(place, RadiusFor(place, values.size, ViewerPanel().CompositionScaleX()), 0));
        }
        else if (tool == ViewTool::Fill)
        {
            ViewPlace const place = PhotoPlace();
            reaches = place.Ok() && Reaches(place, p.at, {});
        }
        return Act(m_gesture.Pressed(p, tool, m_panKey, reaches), p.at);
    }

    // true: the tool has it.
    bool MainWindow::ToolMoved(PointerNow const& p)
    {
        m_pointerAt = p.at;
        m_pointerOver = p.kind != PointerNow::Kind::Touch;
        return Act(m_gesture.Moved(p), p.at) == Do::Nothing;
    }

    bool MainWindow::ToolMoved(Input::PointerRoutedEventArgs const& e)
    {
        if (e.IsGenerated()) return m_gesture.Drawing(); // the pointer itself has not moved
        if (m_gesture.Drawing())
        {
            // All places it was at since the last event, whichever way round they are given.
            auto const points = e.GetIntermediatePoints(ViewerPanel());
            uint32_t const n = points.Size();
            bool const back = n > 1 && points.GetAt(0).Timestamp() > points.GetAt(n - 1).Timestamp();
            for (uint32_t i = 0; i < n && m_gesture.Drawing(); ++i)
                if (auto const point = points.GetAt(back ? n - 1 - i : i); point.IsInContact()) ToolMoved(PointerOf(point, false));
            if (!m_gesture.Drawing()) return true;
        }
        return ToolMoved(PointerOf(e.GetCurrentPoint(ViewerPanel()), false));
    }

    bool MainWindow::ToolReleased(PointerNow const& p)
    {
        m_pointerAt = p.at;
        bool const drawing = m_gesture.Drawing();
        ToolGesture::Answer const answer = m_gesture.Released(p);
        if (!drawing) return false;
        Act(answer, p.at);
        if (p.kind == PointerNow::Kind::Touch) m_afterOnlyAt = GetTickCount64(); // a long touch is told as a right-click after the release
        return true;
    }

    // The system took the pointer (`canceled`), or somebody else has its capture; the latter also comes after each release.
    void MainWindow::ToolLost(uint32_t id, bool canceled) { Act(canceled ? m_gesture.Canceled(id) : m_gesture.CaptureLost(id), m_pointerAt); }

    // The ring and the cursor of the tool. false: there is none, and the viewer's own cursors are right.
    bool MainWindow::UpdateToolPointer()
    {
        if (!m_ringHost) return false;
        ViewTool const tool = ActiveTool();
        bool const drawing = m_stroke.has_value();
        bool const moves = m_viewPressed || m_pinching || m_panKey;
        ViewPlace const place = PhotoPlace();
        bool ring = false;
        if (place.Ok() && ((ToolDraws() && m_pointerOver && !moves) || drawing))
        {
            TouchPanel const& values = Ctx().settings.touch;
            // The stroke keeps the size it has on the photo; between strokes the ring has the one on the screen.
            int32_t const radius = drawing ? m_stroke->style.radius : RadiusFor(place, values.size, ViewerPanel().CompositionScaleX());
            int32_t const feather = drawing ? m_stroke->style.feather : values.FeatherOf(tool);
            RingSize const size = RingFor(place, radius, feather);
            ring = drawing || Reaches(place, m_pointerAt, size);
            if (ring) PlaceRing(size);
        }
        m_ringHost.Visibility(ring ? Visibility::Visible : Visibility::Collapsed);
        if (tool == ViewTool::Move) return false;
        bool const fills = tool == ViewTool::Fill && place.Ok() && Reaches(place, m_pointerAt, {}) && HasSelectionModel();
        if (m_pointerOver || drawing)
            SetViewerCursor(m_viewDragging               ? ViewCursor::Closed
                            : moves                      ? ViewCursor::Open
                            : tool == ViewTool::Pick     ? ViewCursor::Pick
                            : fills && m_fills.Any()    ? ViewCursor::Busy
                            : ring || fills              ? ViewCursor::Cross
                                                         : ViewCursor::Arrow);
        return true;
    }

    void MainWindow::PlaceRing(RingSize const& size)
    {
        double const scaleX = ViewerPanel().CompositionScaleX(), scaleY = ViewerPanel().CompositionScaleY();
        m_ringAt.X(m_pointerAt.x / scaleX);
        m_ringAt.Y(m_pointerAt.y / scaleY);
        if (m_ringSize.x == size.x && m_ringSize.y == size.y && m_ringSize.innerX == size.innerX && m_ringSize.innerY == size.innerY) return;
        m_ringSize = size;
        // The line of an ellipse lies inside its box: its middle is to be at the radius.
        auto const place = [&](Shapes::Ellipse const& e, double x, double y) {
            double const line = e.StrokeThickness();
            e.Width(2 * x / scaleX + line);
            e.Height(2 * y / scaleY + line);
            Canvas::SetLeft(e, -x / scaleX - line / 2);
            Canvas::SetTop(e, -y / scaleY - line / 2);
        };
        place(m_ring[0], size.x, size.y);
        place(m_ring[1], size.x, size.y);
        bool const inner = std::min(size.innerX, size.innerY) >= 2 && std::min(size.x - size.innerX, size.y - size.innerY) >= 2;
        for (Shapes::Ellipse const& e : {m_ring[2], m_ring[3]})
        {
            e.Visibility(inner ? Visibility::Visible : Visibility::Collapsed);
            if (inner) place(e, size.innerX, size.innerY);
        }
    }

    // Every change of zoom or place that is not made with the pointer itself. During a stroke only one that leaves the photo where it is under the
    // pointer: else the next move would draw a line of its own.
    void MainWindow::ChangeView(std::function<void(ViewState&)> const& change)
    {
        ViewState view = m_view;
        change(view);
        if (m_gesture.Drawing() && !KeepsPoint(PhotoPlace(), {m_shownRegion, m_inputPixel, view}, m_pointerAt)) return;
        m_view = view;
        UpdateZoomUi();
        UpdateToolPointer();
        RequestRender();
        RequestPreview();
    }

    // ---- the eyedropper ----------------------------------------------------------------------------------------

    // The mean of the 5 x 5 pixels of the screen there, as they are drawn: from the side they are on, with the strokes.
    std::optional<Rgb8> MainWindow::ColorAt(ViewPoint at) const
    {
        if (!m_image || !HasImage(m_view) || m_view.zoom <= 0) return {};
        bool after = m_twoSides && !m_holdBefore;
        if (after && !m_afterOnly && m_divider) after = (at.x >= m_divider->Position() * m_view.viewW) != Ctx().settings.afterOnLeft;
        struct Layer
        {
            ViewLayer layer;
            ImagePyramid const* picture;
            SourceRect fills;
        };
        std::vector<Layer> layers; // from the top
        if (after && m_after) layers.push_back({ViewLayer::After, m_after.get(), {0, 0, double(m_after->levels[0].w), double(m_after->levels[0].h)}});
        if (after && m_standIn) layers.push_back({ViewLayer::StandIn, m_standIn.get(), m_standInRegion});
        layers.push_back({ViewLayer::Before, m_image.get(), m_shownRegion});

        constexpr int kSide = 5;
        std::array<bool, kSide * kSide> found{};
        double sum[3] = {};
        int count = 0;
        for (Layer const& l : layers)
        {
            int const level = LevelFor(m_view.zoom * m_view.imageW / l.fills.w, l.picture->levels.size());
            HostImage const& from = l.picture->levels[size_t(level)];
            double const smallerX = double(from.w) / l.picture->levels[0].w, smallerY = double(from.h) / l.picture->levels[0].h;
            std::array<std::pair<int32_t, int32_t>, kSide * kSide> pixels;
            int32_t x0 = INT32_MAX, y0 = INT32_MAX, x1 = -1, y1 = -1;
            for (int i = 0; i < kSide * kSide; ++i)
            {
                double const u = (std::floor(at.x) + 0.5 + i % kSide - kSide / 2 - m_view.ox) / (m_view.zoom * m_view.imageW);
                double const v = (std::floor(at.y) + 0.5 + i / kSide - kSide / 2 - m_view.oy) / (m_view.zoom * m_view.imageH);
                pixels[i] = {-1, -1};
                if (found[i] || u < 0 || v < 0 || u >= 1 || v >= 1) continue;
                pixels[i] = {std::clamp(int32_t((l.fills.x + u * l.fills.w) * smallerX), 0, int32_t(from.w) - 1),
                             std::clamp(int32_t((l.fills.y + v * l.fills.h) * smallerY), 0, int32_t(from.h) - 1)};
                x0 = std::min(x0, pixels[i].first), x1 = std::max(x1, pixels[i].first);
                y0 = std::min(y0, pixels[i].second), y1 = std::max(y1, pixels[i].second);
            }
            if (x1 < 0) break;
            PixelRect const r{x0, y0, x1 - x0 + 1, y1 - y0 + 1};
            size_t const stride = size_t(r.w) * 4;
            std::vector<uint8_t> painted(stride * size_t(r.h));
            if (!PaintTouch(l.layer, *l.picture, l.fills, level, r, painted.data(), stride, false)) // the white of a mask is no color of the photo
                for (int32_t y = 0; y < r.h; ++y) std::memcpy(painted.data() + size_t(y) * stride, from.Row(uint32_t(r.y + y)) + size_t(r.x) * 4, stride);
            for (int i = 0; i < kSide * kSide; ++i)
            {
                if (pixels[i].first < 0) continue;
                uint8_t const* const p = painted.data() + size_t(pixels[i].second - r.y) * stride + size_t(pixels[i].first - r.x) * 4;
                if (!p[3]) continue; // nothing there: what lies under it
                found[i] = true;
                for (int c = 0; c < 3; ++c) sum[c] += p[2 - c] * 255.0 / p[3];
                ++count;
            }
        }
        if (!count) return {};
        auto const mean = [&](int c) { return uint8_t(std::clamp(std::lround(sum[c] / count), 0L, 255L)); };
        return Rgb8{mean(0), mean(1), mean(2)};
    }

    // Beside the photo there is none: the eyedropper stays.
    void MainWindow::PickColor(ViewPoint at)
    {
        std::optional<Rgb8> const color = ColorAt(at);
        if (color) GivePickedColor(*color);
    }
}
