// The viewer (UI design 5): the current file decoded off the UI thread, zoom and pan by mouse, wheel, keyboard and
// touch, the before | after divider, and drawing on demand once per frame.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "ContextMenu.h"
#include "CursorIds.h"
#include "FrameTimes.h"

#include <timeapi.h>

#pragma comment(lib, "winmm.lib")

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr double kMaxShown = 16384; // the largest picture a graphics card shows in one piece (UI design 5.5)

        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }

        // The viewer's own cursors (SRUpscale.rc) at the size Windows uses for cursors at the window's DPI.
        HCURSOR LoadViewerCursor(wchar_t const* name, HWND hwnd)
        {
            UINT const dpi = hwnd ? GetDpiForWindow(hwnd) : 96;
            int const size = GetSystemMetricsForDpi(SM_CXCURSOR, dpi);
            return static_cast<HCURSOR>(LoadImageW(GetModuleHandleW(nullptr), name, IMAGE_CURSOR, size, size, 0));
        }
    }

    void MainWindow::SetupViewer()
    {
        m_renderer = std::make_unique<ViewRenderer>(ViewerPanel());
        m_fineTimer.Use([] { return timeBeginPeriod(1) == TIMERR_NOERROR; }, [] { timeEndPeriod(1); });
        // Set through WM_SETCURSOR (MainWindow.Input.cpp): InputDesktopNamedResourceCursor does not find standard
        // cursor resources in this executable.
        m_cursorOpen = LoadViewerCursor(SRUP_WIDEN(IDC_SRUP_HAND_OPEN), m_hwnd);
        m_cursorClosed = LoadViewerCursor(SRUP_WIDEN(IDC_SRUP_HAND_CLOSED), m_hwnd);
        m_cursorZoom = LoadViewerCursor(SRUP_WIDEN(IDC_SRUP_ZOOM_IN), m_hwnd);
        m_cursorCross = LoadViewerCursor(SRUP_WIDEN(IDC_SRUP_CROSS), m_hwnd);
        m_cursorPick = LoadViewerCursor(SRUP_WIDEN(IDC_SRUP_PICK), m_hwnd);

        auto panel = ViewerPanel();
        panel.SizeChanged([this](auto const&, auto const&) { OnViewerSizeChanged(); });
        panel.CompositionScaleChanged([this](auto const&, auto const&) { OnViewerSizeChanged(); });
        panel.PointerPressed({this, &MainWindow::OnViewerPointerPressed});
        panel.PointerMoved({this, &MainWindow::OnViewerPointerMoved});
        panel.PointerReleased({this, &MainWindow::OnViewerPointerReleased});
        panel.PointerCanceled([this](IInspectable const& sender, Input::PointerRoutedEventArgs const& e) {
            ToolLost(e.Pointer().PointerId(), true);
            OnViewerPointerCanceled(sender, e);
        });
        panel.PointerCaptureLost([this](IInspectable const& sender, Input::PointerRoutedEventArgs const& e) {
            ToolLost(e.Pointer().PointerId(), false);
            OnViewerPointerCanceled(sender, e);
        });
        panel.PointerExited([this](auto const&, auto const&) {
            m_pointerOver = false;
            UpdateToolPointer(); // the ring
            if (!m_viewPressed && !m_gesture.Drawing()) SetViewerCursor(ViewCursor::Arrow);
        });
        panel.PointerWheelChanged({this, &MainWindow::OnViewerWheel});
        panel.KeyDown({this, &MainWindow::OnViewerKeyDown});
        // What the picture leaves is black, or white in the light theme, drawn here: a change of theme (the buttons,
        // or Windows' own while the app follows it) draws the view again in the new colour.
        auto const themed = [this] {
            bool const light = ViewerPanel().ActualTheme() == ElementTheme::Light;
            m_renderer->SetBackground(light ? D2D1::ColorF(1, 1, 1, 1) : D2D1::ColorF(0, 0, 0, 1));
            RequestRender();
        };
        themed();
        panel.ActualThemeChanged([themed](auto const&, auto const&) { themed(); });

        // The divider is a control of this application's own (Divider.cpp), created here because XAML only builds
        // registered types. It sits above the picture and below the bottom bar.
        m_divider = make_self<BeforeAfterDivider>();
        auto divider = m_divider.as<Control>();
        divider.Template(ViewerHost().Resources().Lookup(box_value(L"DividerTemplate")).as<ControlTemplate>());
        divider.HorizontalAlignment(HorizontalAlignment::Stretch);
        divider.VerticalAlignment(VerticalAlignment::Stretch);
        divider.Visibility(Visibility::Collapsed);
        ViewerHost().Children().InsertAt(1, divider);
        m_divider->Moved = [this](double) { RequestRender(); };
        if (!kOldColor)
        {
            SetupTouchView();
            SetupAdjust();
            SetupTools();
        }
        // A right-click shows the upscaled side alone, the next one both again. The release answers it wherever the mouse moved
        // meanwhile, as in the queue; a long touch comes through ContextRequested.
        for (UIElement const& part : std::initializer_list<UIElement>{panel, divider, BeforeLabel(), AfterLabel()})
        {
            OnRightRelease(part, [this](auto const&) { ToggleAfterOnly(); });
            part.ContextRequested([this](UIElement const&, Input::ContextRequestedEventArgs const& e) {
                e.Handled(true);
                // From the keyboard: the divider and the labels are about to be hidden, and the next press has to come here again.
                if (Windows::Foundation::Point at{}; !e.TryGetPosition(nullptr, at)) ViewerPanel().Focus(FocusState::Keyboard);
                ToggleAfterOnly();
            });
        }
        PlaceSides();
        // The tooltips of the player's buttons name the arrow keys: they step also with the focus on a button.
        VideoBar().KeyDown([this](IInspectable const&, Input::KeyRoutedEventArgs const& e) {
            if ((e.Key() == Windows::System::VirtualKey::Left || e.Key() == Windows::System::VirtualKey::Right) && PlayerKeyDown(e.Key(), false)) e.Handled(true);
        });

        // Holding B shows the "before" side everywhere (except while typing in a field).
        RootGrid().AddHandler(UIElement::KeyDownEvent(), box_value(Input::KeyEventHandler([this](IInspectable const&, Input::KeyRoutedEventArgs const& e) {
                                  if (e.Key() != Windows::System::VirtualKey::B || m_holdBefore) return;
                                  if (Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>()) return;
                                  m_holdBefore = true;
                                  RequestRender();
                              })),
                              true);
        RootGrid().AddHandler(UIElement::KeyUpEvent(), box_value(Input::KeyEventHandler([this](IInspectable const&, Input::KeyRoutedEventArgs const& e) {
                                  if (e.Key() != Windows::System::VirtualKey::B || !m_holdBefore) return;
                                  m_holdBefore = false;
                                  RequestRender();
                              })),
                              true);

        // B released in another window is not seen here.
        Activated([this](auto const&, WindowActivatedEventArgs const& e) {
            if (!m_holdBefore || e.WindowActivationState() != WindowActivationState::Deactivated) return;
            m_holdBefore = false;
            RequestRender();
        });

        // The swap chain has to leave the panel while XAML still exists: release the renderer when the window closes.
        Closed([this](auto const&, auto const&) {
            if (m_renderPending) Media::CompositionTarget::Rendering(m_renderingToken);
            m_renderPending = false;
            ++*m_decodeGeneration; // a decode still running stops
            ClosePlayer();
            m_renderer.reset();
            m_fineTimer.Rests();
            if (m_layersAsked.stop) *m_layersAsked.stop = true; // its thread is waited for
            m_layersWorker.reset();
            if (m_fillWorker) m_fillWorker->Clear(); // it is waited for once the engine is gone: it may itself wait for a model that is being loaded
        });
    }

    // ---- drawing -----------------------------------------------------------------------------------------------

    // Draws at the next frame; several requests within one frame draw once.
    void MainWindow::RequestRender()
    {
        if (m_divider)
        {
            double left = 0, right = 1;
            PictureSpan(m_view, left, right);
            m_divider->Limits(left, right); // the divider stays on the picture
        }
        Frames().Counts(FrameTimes::What::Asked);
        AskFrame();
    }

    void MainWindow::AskFrame()
    {
        if (m_renderPending || !m_renderer) return;
        m_renderPending = true;
        m_frameAsked = std::chrono::steady_clock::now();
        m_renderingToken = Media::CompositionTarget::Rendering([weak = get_weak()](auto const&, auto const&) {
            if (auto self = weak.get()) self->RenderViewer();
        });
    }

    void MainWindow::RenderViewer()
    {
        TimeMove(MoveTime::Frame);
        auto const begun = std::chrono::steady_clock::now();
        Frames().Took(FrameTimes::Kind::Wait, std::chrono::duration<double, std::milli>(begun - m_frameAsked).count());
        FrameTimes::Scope const drawing(Frames(), FrameTimes::Kind::Draw);
        bool moves = PhotoMoves();
        if (!moves) m_fineTimer.Rests(); // undone, or another photo came, with the pointer still down
        // The first move of a drag: shown once the card has all it needs, for that is made in portions. (Not for ever: what is left the move makes itself.)
        bool const waits = moves && m_renderer && !m_renderer->ReadyToMove() && m_moveWaits && begun - *m_moveWaits < std::chrono::milliseconds(400);
        if (waits) moves = false;
        m_dragPace.Frame(moves, m_view.zoom);
        if (m_renderer) m_renderer->Moving(moves, m_dragPace.Down()); // (first: what ends a move, and what changes after it, are two things)
        DrawStroke(); // (what these ask to be drawn is drawn now: this frame is still the one to come)
        TellNewPaint();
        if (!waits) ShowSliders();
        double const placed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
        TimeMove(MoveTime::Placed);
        Media::CompositionTarget::Rendering(m_renderingToken);
        m_renderPending = false;
        if (!m_renderer) return;
        // A lost graphics device is recreated by the next frame, so one is asked for (the renderer reports a loss once).
        auto const shows = m_holdBefore                  ? ViewRenderer::Sides::Before
                           : m_afterOnly                 ? ViewRenderer::Sides::After
                           : Ctx().settings.afterOnLeft ? ViewRenderer::Sides::AfterBefore
                                                        : ViewRenderer::Sides::BeforeAfter;
        m_renderer->Rest(m_slider.held || waits);
        // (Also while the tiles of a preview come: the first of them takes away what all had, and the next slider may move before the last is there.)
        m_renderer->Idle(m_touchLook && m_touchLook->panel && m_touchLook->contents && !m_running);
        if (!m_renderer->Render(m_view, m_divider ? m_divider->Position() * m_view.viewW : 0, shows)) RequestRender();
        else FrameAfter(m_renderer->Asks());
        if (m_renderer->Adjusts()) OrderAdjust(); // tiles that have come into view
        if (waits) AskFrame();
        else if (!moves) LayParts(); // those that waited for the end of a move
        auto const since = [now = std::chrono::steady_clock::now()](auto from) { return std::chrono::duration<double, std::milli>(now - from).count(); };
        // (Where the graphics card has painted, a move that waited did not wait for that: only the frame itself says whether fewer pixels would help.)
        auto const& s = m_renderer->LastStats();
        Frames().Counts(FrameTimes::What::PixelsHere, s.here);
        if (s.stateMs) Frames().Took(FrameTimes::Kind::State, s.stateMs);
        Frames().Counts(FrameTimes::What::PixelsBeside, s.beside);
        struct Took
        {
            ViewRenderer::Stats const& s;
            double all, placed;
            bool moves;
        } const took{s, since(begun), placed, moves};
        Frames().Slow(took.all, [](void const* of) {
            auto const& t = *static_cast<Took const*>(of);
            char text[280];
            std::snprintf(text, sizeof text, " | slowest %.0f: %s, strokes and sliders %.0f, painting %.0f, to the card %.0f, all of the drawing %.0f (snapshot %.0f, sent %.0f, shown %.0f); %zuk of %zuk by the card, level %d", t.all,
                          t.moves ? "a move" : "at rest", t.placed, t.s.paintMs, t.s.uploadMs, t.s.renderMs, t.s.snapMs, t.s.endMs, t.s.presentMs, t.s.onCard / 1000, t.s.painted / 1000, t.s.level);
            return std::string(text);
        }, &took);
        double const card = 2 * s.onCard > s.painted ? s.cardMs : 0, frame = since(begun) + card;
        if (moves) m_dragPace.Took(2 * s.onCard > s.painted ? frame : since(m_moveWaits.value_or(begun)), frame, s.paintMs + card, s.lighter ? 4 : 1);
        if (!waits) m_moveWaits.reset();
        if (!waits) TimeMove(MoveTime::Shown);
        if (std::exchange(m_previewAfterFrame, false)) StartPreviewTimer(std::chrono::milliseconds(1));
    }

    // Nothing is drawn, nor looked at, while only other threads are at work.
    void MainWindow::FrameAfter(ViewRenderer::Next next)
    {
        if (next == ViewRenderer::Next::Frame)
        {
            Frames().Counts(FrameTimes::What::More);
            AskFrame();
        }
        if (next == ViewRenderer::Next::Soon || (next == ViewRenderer::Next::Arrival && m_renderer->StateWaits()))
        {
            if (!m_soonTimer)
            {
                m_soonTimer = DispatcherQueue().CreateTimer();
                m_soonTimer.Interval(std::chrono::milliseconds(100));
                m_soonTimer.IsRepeating(false);
                m_soonTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                    auto const self = weak.get();
                    if (!self || self->m_closing) return;
                    Frames().Counts(FrameTimes::What::Soon);
                    self->AskFrame();
                });
            }
            if (!m_soonTimer.IsRunning()) m_soonTimer.Start();
        }
    }

    void MainWindow::OnViewerSizeChanged()
    {
        auto panel = ViewerPanel();
        float const sx = panel.CompositionScaleX(), sy = panel.CompositionScaleY();
        double const w = std::round(panel.ActualWidth() * sx), h = std::round(panel.ActualHeight() * sy);
        if (w <= 0 || h <= 0 || !m_renderer) return;
        if (w != m_view.viewW || h != m_view.viewH) LeaveStroke(); // a message has come above the photo: under the pointer is another place now
        m_renderer->Resize(static_cast<uint32_t>(w), static_cast<uint32_t>(h), sx, sy);
        bool const held = !m_previewHeld.empty() && m_previewHeld == PreviewView();
        ResizeView(m_view, w, h);
        if (held) m_previewHeld = PreviewView(); // the message that says what was cancelled must not start it again
        UpdateZoomUi();
        UpdateToolPointer();
        RequestRender();
        RequestPreview();
    }

    // ---- the image ---------------------------------------------------------------------------------------------

    // Decodes the file shown (on the thread pool), unless it is already decoded. 0 shows nothing.
    void MainWindow::LoadViewerImage(uint64_t id)
    {
        if (!m_renderer) return;
        if (id != 0 && id == m_imageId && m_image) return;
        uint64_t const generation = ++*m_decodeGeneration;
        ClearTouchView();
        m_image = nullptr;
        m_imageId = 0;
        m_imageFailed = false;
        m_renderer->SetSource(nullptr);
        UpdateViewerGeometry();
        UpdateTouchUi();
        QueueItem* item = m_queue.Find(id);
        if (!item)
        {
            ViewerMessage().Visibility(Visibility::Collapsed);
            return;
        }
        std::wstring path = item->path;
        ViewerMessage().Text(StrF(L"ViewerLoading", {FileNameOf(path)}));
        ViewerMessage().Visibility(Visibility::Visible);
        [](std::wstring path, uint64_t id, uint64_t generation, std::shared_ptr<std::atomic<uint64_t>> current, weak_ref<MainWindow> weak,
           Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
            co_await resume_background();
            auto cancelled = [current, generation] { return current->load() != generation; };
            auto pyramid = std::make_shared<ImagePyramid>();
            pyramid->levels.emplace_back();
            DecodeResult result = DecodeImage(path, cancelled, pyramid->levels[0]);
            if (result == DecodeResult::Ok && !BuildPyramid(*pyramid, 512, cancelled))
                result = cancelled() ? DecodeResult::Cancelled : DecodeResult::OutOfMemory;
            if (result == DecodeResult::Cancelled) co_return;
            dispatcher.TryEnqueue([weak, id, generation, result, pyramid]() mutable {
                if (auto self = weak.get()) self->OnViewerImageDecoded(id, generation, result, std::move(pyramid));
            });
        }(std::move(path), id, generation, m_decodeGeneration, get_weak(), DispatcherQueue());
    }

    void MainWindow::OnViewerImageDecoded(uint64_t id, uint64_t generation, DecodeResult result, std::shared_ptr<ImagePyramid> pyramid)
    {
        if (generation != m_decodeGeneration->load() || id != m_current || !m_renderer) return;
        ViewerMessage().Visibility(Visibility::Collapsed);
        QueueItem* item = m_queue.Find(id);
        if (!item) return;
        if (result == DecodeResult::Ok)
        {
            m_image = std::move(pyramid);
            m_imageId = id;
            m_sizeById[id] = {m_image->Width(), m_image->Height()}; // the decoder's size is the size as displayed
            m_renderer->SetSource(m_image);
            UpdateSizesText(); // also sets the geometry
            UpdateTreatAs();
            if (m_divider) m_divider->Position(0.5); // each picture starts with the divider in the middle
            m_previewFocusSet = false;
            RequestPreview();
            UpdateTouchUi();
            return;
        }
        m_imageFailed = true;
        UpdateTouchUi();
        if (result == DecodeResult::Unreadable)
        {
            m_sizeById[id] = {};
            UpdateSizesText();
            return;
        }
        ShowMessage(StrF(L"ViewerTooLarge", {FileNameOf(item->path)}), InfoBarSeverity::Warning);
    }

    // The displayed image for the current options: the output size (source after pre-resize, times scale), reduced to
    // fit what a graphics card can show in one piece. A new size starts again at fit.
    void MainWindow::UpdateViewerGeometry()
    {
        if (!m_renderer) return;
        if (m_renderer->Streaming() && m_player && !m_player->Current().after.Empty())
        {
            // The player's frames: shown at the size of the "after" frame (the output's), the source stretched over it.
            HostImage const& before = *m_player->Current().before.image;
            HostImage const& after = *m_player->Current().after.image;
            m_shownReduction = 1;
            PlaceTouch({}, {});
            m_renderer->SetGeometry({0, 0, double(before.w), double(before.h)}, after.w, after.h);
            if (after.w != m_view.imageW || after.h != m_view.imageH) SetImage(m_view, after.w, after.h);
            ShowSides(true);
            UpdateZoomUi();
            RequestRender();
            return;
        }
        bool const shown = m_image != nullptr;
        bool const viewOnly = CurrentViewOnly();
        if (shown)
        {
            UpscaleOptions const o = StillOptions(m_current);
            PixelSize const src{m_image->Width(), m_image->Height()};
            // A result shown on its own is not upscaled again: it is displayed at its own size (UI design 6.2).
            SourceRect region{0, 0, double(src.w), double(src.h)};
            PixelSize out = src, input;
            double limit = 1.0, ofResult = 1.0;
            bool automatic = false, sized = false;
            if (!viewOnly)
            {
                InputPlan const plan = PlanFor(m_current, src, o);
                region = plan.region;
                out = plan.modelOutput;
                input = plan.input;
                automatic = plan.automatic;
                if (plan.automatic)
                {
                    // Auto (training buckets): "before" is the crop; "after" is shown at the bucket's size, the size of
                    // the result, whatever the model's own output (the job's, once there is one).
                    auto it = m_work.find(m_current);
                    if (it != m_work.end() && it->second.job && it->second.key == JobKey())
                        out = {uint32_t(it->second.job->Grid().output_width), uint32_t(it->second.job->Grid().output_height)};
                    if (out.w == 0) out = plan.result; // skipped: nothing to show on the "after" side
                    limit = double(std::max(plan.result.w, plan.result.h)) / std::max(out.w, out.h);
                }
                sized = o.resize.mode == ResizeMode::TrueSize;
                if (plan.sized.Active()) limit = ofResult = double(std::max(plan.result.w, plan.result.h)) / std::max(out.w, out.h); // shown as large as it is saved
                // A still of a video: the whole frame, shown at the video's output size as its processed frames are
                // (MainWindow.Player.cpp; the output's own once there is one, else the size planned for its mode). Its job
                // makes the frame as the video's job does, not at the Stills scale: the reduction is from the job's
                // output (until it is made, the size shown) to the size shown.
                QueueItem const* video = m_queue.Find(m_current);
                PixelSize shownSize{};
                if (m_player && m_playerItem == m_current && m_player->AfterInfo())
                    shownSize = {uint32_t(m_player->AfterInfo()->width), uint32_t(m_player->AfterInfo()->height)};
                else if (video && video->kind == ItemKind::Video && video->video.outWidth > 0)
                    shownSize = {uint32_t(video->video.outWidth), uint32_t(video->video.outHeight)};
                if (video && video->kind == ItemKind::Video && shownSize.w > 0 && shownSize.h > 0)
                {
                    region = {0, 0, double(src.w), double(src.h)};
                    out = shownSize;
                    auto it = m_work.find(m_current);
                    if (it != m_work.end() && it->second.job && it->second.key == JobKey())
                        out = {uint32_t(it->second.job->Grid().output_width), uint32_t(it->second.job->Grid().output_height)};
                    if (out.w > 0 && out.h > 0) limit = std::min(double(shownSize.w) / out.w, double(shownSize.h) / out.h);
                }
            }
            m_shownReduction = std::min({1.0, kMaxShown / std::max(out.w, out.h), limit});
            m_resultReduction = ofResult;
            double const dw = std::max(1.0, std::round(out.w * m_shownReduction)), dh = std::max(1.0, std::round(out.h * m_shownReduction));
            bool const samePart = region.x == m_shownRegion.x && region.y == m_shownRegion.y && region.w == m_shownRegion.w && region.h == m_shownRegion.h;
            bool const sameSize = dw == m_view.imageW && dh == m_view.imageH;
            auto const tenth = [](double a, double b) { return std::min(a, b) > 0.89 * std::max(a, b); };
            if (!samePart || !sameSize) LeaveStroke(); // its points are of the view before
            PlaceTouch(region, input);
            m_renderer->SetGeometry(region, dw, dh);
            // In Auto the job's size can be a pixel off the planned one: that is no reason to show all of the picture again.
            if (automatic && samePart && !sameSize && std::abs(dw - m_view.imageW) <= 2 && std::abs(dh - m_view.imageH) <= 2)
            {
                m_view.imageW = dw;
                m_view.imageH = dh;
                if (m_view.fit) SetFit(m_view);
                else Clamp(m_view);
            }
            // True size: measured only now, or kept in another share, the photo comes out up to a tenth smaller or larger. It stays as it is on screen.
            else if (sized && samePart && !sameSize && HasImage(m_view) && !m_view.fit && tenth(dw, m_view.imageW) && tenth(dh, m_view.imageH))
            {
                m_view.zoom *= m_view.imageW / dw;
                m_view.imageW = dw;
                m_view.imageH = dh;
                Clamp(m_view);
            }
            else if (!sameSize) SetImage(m_view, dw, dh);
        }
        else
        {
            m_shownReduction = m_resultReduction = 1;
            LeaveStroke();
            PlaceTouch({}, {});
            SetImage(m_view, 0, 0);
        }
        // Without an original the divider is inactive and the pane is a viewer.
        ShowSides(shown && !viewOnly);
        UpdateZoomUi();
        RequestRender();
        SyncAfter();
    }

    void MainWindow::UpdateZoomUi()
    {
        bool const shown = ViewerHasPicture() && HasImage(m_view);
        FitButton().IsEnabled(shown);
        ActualButton().IsEnabled(shown);
        FitButton().IsChecked(shown && m_view.fit);
        ActualButton().IsChecked(shown && std::abs(m_view.zoom - 1) < 1e-6);
        // A video's stills count in the video's output pixels, as its processed frames do (MainWindow.Player.cpp).
        double const reduction = m_playerItem != 0 && m_playerItem == m_current ? 1.0 : ShownOfResult();
        std::wstring percent = shown ? std::to_wstring(std::lround(m_view.zoom * reduction * 100)) : L"";
        ZoomText().Text(shown ? hstring(percent + L" %") : hstring());
        Automation::AutomationProperties::SetItemStatus(
            ViewerPanel(), shown ? StrF(m_view.fit ? L"ViewerStatusFit" : L"ViewerStatusZoom", {percent}) : hstring());
    }

    // The divider and its labels: where there are two sides to compare, unless the upscaled one is shown alone.
    void MainWindow::ShowSides(bool both)
    {
        m_twoSides = both;
        auto const visibility = both && !m_afterOnly ? Visibility::Visible : Visibility::Collapsed;
        BeforeLabel().Visibility(visibility);
        AfterLabel().Visibility(visibility);
        if (m_divider) m_divider.as<Control>().Visibility(visibility);
    }

    // Not a setting: a new picture starts with both sides (NewPicture), another one of the queue keeps the view.
    void MainWindow::ToggleAfterOnly()
    {
        if (GetTickCount64() - m_afterOnlyAt < 250 || !m_twoSides || m_gesture.Drawing()) return; // the same click, told a second time
        m_afterOnlyAt = GetTickCount64();
        m_afterOnly = !m_afterOnly;
        ShowSides(m_twoSides);
        RequestRender();
    }

    // A picture was opened, dropped or pasted in place of the ones before: what lasts only that long goes back to the usual, the
    // upscaled side alone and 16x. Never during a run.
    void MainWindow::NewPicture()
    {
        if (PictureRun() || m_videoRunning) return;
        if (std::exchange(m_afterOnly, false)) ShowSides(m_twoSides);
        if (!std::exchange(Ctx().settings.options.twice, false)) return;
        UpdateScaleButtons();
        UpdateResizeUi();
    }

    // The labels over the sides they name; the divider stays where it is.
    void MainWindow::PlaceSides()
    {
        bool const swapped = Ctx().settings.afterOnLeft;
        BeforeLabel().HorizontalAlignment(swapped ? HorizontalAlignment::Right : HorizontalAlignment::Left);
        AfterLabel().HorizontalAlignment(swapped ? HorizontalAlignment::Left : HorizontalAlignment::Right);
        if (m_divider) Automation::AutomationProperties::SetName(m_divider.as<Control>(), Str(swapped ? L"DividerNameSwapped" : L"DividerName"));
        RequestRender();
    }

    void MainWindow::OnSwapSidesClick(IInspectable const&, RoutedEventArgs const&)
    {
        Ctx().settings.afterOnLeft = !Ctx().settings.afterOnLeft;
        PlaceSides();
    }

    void MainWindow::OnZoomModeClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        bool const fit = unbox_value<hstring>(sender.as<FrameworkElement>().Tag()) == L"fit";
        ChangeView([&](ViewState& v) {
            if (fit) SetFit(v);
            else ZoomAt(v, 1, v.viewW / 2, v.viewH / 2);
        });
    }

    // ---- input -------------------------------------------------------------------------------------------------

    Windows::Foundation::Point MainWindow::ViewerPoint(Input::PointerRoutedEventArgs const& e)
    {
        auto p = e.GetCurrentPoint(ViewerPanel()).Position();
        return {p.X * ViewerPanel().CompositionScaleX(), p.Y * ViewerPanel().CompositionScaleY()};
    }

    void MainWindow::SetViewerCursor(ViewCursor kind)
    {
        if (kind == m_cursorKind) return;
        m_cursorKind = kind;
        HCURSOR cursor = nullptr; // the arrow, set by WinUI
        if (kind == ViewCursor::Zoom) cursor = m_cursorZoom;
        else if (kind == ViewCursor::Open) cursor = m_cursorOpen;
        else if (kind == ViewCursor::Closed) cursor = m_cursorClosed;
        else if (kind == ViewCursor::Cross) cursor = m_cursorCross;
        else if (kind == ViewCursor::Pick) cursor = m_cursorPick;
        else if (kind == ViewCursor::Busy) cursor = LoadCursorW(nullptr, IDC_APPSTARTING);
        m_viewCursor = cursor;
        SetCursor(cursor ? cursor : LoadCursorW(nullptr, IDC_ARROW));
    }

    // Magnifier at fit (a click zooms), open hand over a zoomed image, closed hand while dragging it.
    // With a tool of Touch-up its ring, or the hands while the photo is moved.
    void MainWindow::UpdateViewerCursor(Windows::Foundation::Point at)
    {
        if (UpdateToolPointer()) return;
        if (m_viewDragging)
        {
            SetViewerCursor(ViewCursor::Closed);
            return;
        }
        bool const over = ViewerHasPicture() && HasImage(m_view) && at.X >= m_view.ox && at.Y >= m_view.oy && at.X < m_view.ox + m_view.imageW * m_view.zoom &&
                          at.Y < m_view.oy + m_view.imageH * m_view.zoom;
        if (!over) SetViewerCursor(ViewCursor::Arrow);
        else if (!m_view.fit) SetViewerCursor(ViewCursor::Open);
        else if (std::max(1.0, CoverZoom(m_view)) > FitZoom(m_view) + 1e-9) SetViewerCursor(ViewCursor::Zoom);
        else SetViewerCursor(ViewCursor::Arrow);
    }

    void MainWindow::OnViewerPointerPressed(IInspectable const&, Input::PointerRoutedEventArgs const& e)
    {
        auto const point = e.GetCurrentPoint(ViewerPanel());
        bool const touch = e.Pointer().PointerDeviceType() == Microsoft::UI::Input::PointerDeviceType::Touch;
        auto const at = ViewerPoint(e);
        if (touch) m_touches[e.Pointer().PointerId()] = at;
        using Do = ToolGesture::Do;
        bool const ctrl = (e.KeyModifiers() & Windows::System::VirtualKeyModifiers::Control) == Windows::System::VirtualKeyModifiers::Control;
        // A second finger that finds no stroke under way is for the viewer, whatever the first one has done: they pinch.
        bool const pinches = m_pinching || (touch && m_touches.size() > 1 && !m_gesture.Holds());
        Do const what = pinches || m_viewPressed ? Do::Viewer : ToolPressed(PointerOf(point, ctrl));
        if (what == Do::Nothing) // the tool has it
        {
            ViewerPanel().Focus(FocusState::Pointer);
            // A finger or a pen that does nothing here too: wherever it goes up, it must be told, or it would count as one that is down.
            bool const mouse = e.Pointer().PointerDeviceType() == Microsoft::UI::Input::PointerDeviceType::Mouse;
            if ((m_gesture.Drawing() || !mouse) && !ViewerPanel().CapturePointer(e.Pointer()))
            {
                ToolLost(e.Pointer().PointerId(), false);
                m_touches.erase(e.Pointer().PointerId());
            }
            UpdateToolPointer();
            e.Handled(true);
            return;
        }
        bool const pan = what == Do::Pan; // the middle button, or with Space: never a click
        if (!touch && !pan && !point.Properties().IsLeftButtonPressed()) return;
        ViewerPanel().Focus(FocusState::Pointer);
        if (touch)
        {
            if (m_touches.size() == 2)
            {
                // Pinch: the zoom follows the distance between the two fingers, around their midpoint.
                auto a = m_touches.begin()->second, b = std::next(m_touches.begin())->second;
                m_pinchDistance = std::max(1.0, std::hypot(double(a.X - b.X), double(a.Y - b.Y)));
                m_pinchZoom = m_view.zoom;
                m_pinchMid = {(a.X + b.X) / 2, (a.Y + b.Y) / 2};
                m_pinching = true;
                m_viewPressed = false;
                m_viewDragging = false;
                ViewerPanel().CapturePointer(e.Pointer());
                e.Handled(true);
                return;
            }
        }
        if (m_pinching)
        {
            if (touch) ViewerPanel().CapturePointer(e.Pointer()); // a third finger: it must be told when it goes up
            return;
        }
        m_viewPressed = true;
        m_viewMoved = pan;
        m_viewDragging = pan && !m_view.fit;
        m_pressAt = at;
        m_pressOx = m_view.ox;
        m_pressOy = m_view.oy;
        ViewerPanel().CapturePointer(e.Pointer());
        UpdateToolPointer();
        e.Handled(true);
    }

    void MainWindow::OnViewerPointerMoved(IInspectable const&, Input::PointerRoutedEventArgs const& e)
    {
        auto const at = ViewerPoint(e);
        m_pointerAt = {at.X, at.Y};
        m_pointerOver = e.Pointer().PointerDeviceType() != Microsoft::UI::Input::PointerDeviceType::Touch;
        if (!m_pinching && !m_viewPressed && ToolMoved(e))
        {
            UpdateToolPointer();
            e.Handled(true);
            return;
        }
        if (m_pinching)
        {
            auto it = m_touches.find(e.Pointer().PointerId());
            if (it == m_touches.end() || m_touches.size() < 2) return;
            it->second = at;
            auto a = m_touches.begin()->second, b = std::next(m_touches.begin())->second;
            double const distance = std::max(1.0, std::hypot(double(a.X - b.X), double(a.Y - b.Y)));
            Windows::Foundation::Point const mid{(a.X + b.X) / 2, (a.Y + b.Y) / 2};
            ZoomAt(m_view, std::clamp(m_pinchZoom * distance / m_pinchDistance, FitZoom(m_view), std::max(kMaxZoom, FitZoom(m_view))), mid.X, mid.Y);
            PanBy(m_view, mid.X - m_pinchMid.X, mid.Y - m_pinchMid.Y);
            m_pinchMid = mid;
            UpdateZoomUi();
            RequestRender();
            e.Handled(true);
            return;
        }
        if (m_viewPressed)
        {
            // Past the system's drag threshold a press is no longer a click; on a zoomed image it drags the image.
            double const threshold = GetSystemMetrics(SM_CXDRAG) * ViewerPanel().CompositionScaleX();
            if (!m_viewMoved && std::hypot(double(at.X - m_pressAt.X), double(at.Y - m_pressAt.Y)) > threshold)
            {
                m_viewMoved = true;
                m_viewDragging = !m_view.fit;
            }
            if (m_viewDragging)
            {
                m_view.ox = m_pressOx + (at.X - m_pressAt.X);
                m_view.oy = m_pressOy + (at.Y - m_pressAt.Y);
                Clamp(m_view);
                RequestRender();
            }
            e.Handled(true);
        }
        UpdateViewerCursor(at);
    }

    void MainWindow::OnViewerPointerReleased(IInspectable const&, Input::PointerRoutedEventArgs const& e)
    {
        auto const at = ViewerPoint(e);
        if (ToolReleased(PointerOf(e.GetCurrentPoint(ViewerPanel()), false)))
        {
            m_touches.erase(e.Pointer().PointerId());
            ViewerPanel().ReleasePointerCapture(e.Pointer());
            UpdateToolPointer();
            e.Handled(true);
            return;
        }
        if (m_touches.erase(e.Pointer().PointerId()) && m_pinching)
        {
            if (m_touches.empty()) m_pinching = false; // the finger left last starts nothing
            e.Handled(true);
            return;
        }
        if (!m_viewPressed) return;
        m_viewPressed = false;
        bool const click = !m_viewMoved;
        m_viewDragging = false;
        ViewerPanel().ReleasePointerCapture(e.Pointer());
        if (click && ViewerHasPicture())
        {
            // Tiles nearest the clicked point are computed first (UI design 5.3).
            double const z = m_view.zoom * m_shownReduction;
            m_previewFocusX = (at.X - m_view.ox) / z;
            m_previewFocusY = (at.Y - m_view.oy) / z;
            m_previewFocusSet = true;
            ToggleZoomAt(m_view, at.X, at.Y);
            UpdateZoomUi();
            RequestRender();
        }
        RequestPreview();
        UpdateViewerCursor(at);
        e.Handled(true);
    }

    void MainWindow::OnViewerPointerCanceled(IInspectable const&, Input::PointerRoutedEventArgs const& e)
    {
        m_touches.erase(e.Pointer().PointerId());
        if (m_touches.empty()) m_pinching = false;
        m_viewPressed = false;
        m_viewDragging = false;
        if (!UpdateToolPointer()) SetViewerCursor(ViewCursor::Arrow);
    }

    void MainWindow::OnViewerWheel(IInspectable const&, Input::PointerRoutedEventArgs const& e)
    {
        auto const props = e.GetCurrentPoint(ViewerPanel()).Properties();
        if (props.IsHorizontalMouseWheel() || !ViewerHasPicture()) return;
        auto const at = ViewerPoint(e);
        m_pointerAt = {at.X, at.Y};
        ChangeView([&](ViewState& v) { WheelZoom(v, props.MouseWheelDelta() / double(WHEEL_DELTA), at.X, at.Y); });
        UpdateViewerCursor(at);
        e.Handled(true);
    }

    // A wheel message posted to the window by a mouse utility (MainWindow.Input.cpp), at a point in the window's
    // content: zooms if it is over the viewer.
    bool MainWindow::ViewerWheelAt(Windows::Foundation::Point windowPoint, int delta)
    {
        if (!ViewerHasPicture()) return false;
        auto panel = ViewerPanel();
        auto origin = panel.TransformToVisual(nullptr).TransformPoint({0, 0});
        float const x = windowPoint.X - origin.X, y = windowPoint.Y - origin.Y;
        if (x < 0 || y < 0 || x >= panel.ActualWidth() || y >= panel.ActualHeight()) return false;
        ChangeView([&](ViewState& v) { WheelZoom(v, delta / double(WHEEL_DELTA), x * panel.CompositionScaleX(), y * panel.CompositionScaleY()); });
        return true;
    }

    // Enter or Space toggles zoom, the arrow keys pan, plus and minus zoom by a wheel notch. A video has its own keys
    // first (MainWindow.Player.cpp): Space plays, Left and Right step; there Shift with an arrow pans.
    void MainWindow::OnViewerKeyDown(IInspectable const&, Input::KeyRoutedEventArgs const& e)
    {
        if (PlayerKeyDown(e.Key(), GetKeyState(VK_SHIFT) < 0))
        {
            e.Handled(true);
            return;
        }
        if (!ViewerHasPicture()) return;
        ViewState view = m_view;
        double const cx = view.viewW / 2, cy = view.viewH / 2;
        double const stepX = view.viewW / 10, stepY = view.viewH / 10;
        switch (static_cast<int>(e.Key()))
        {
        case VK_RETURN:
        case VK_SPACE: ToggleZoomAt(view, cx, cy); break;
        case VK_LEFT: PanBy(view, stepX, 0); break;
        case VK_RIGHT: PanBy(view, -stepX, 0); break;
        case VK_UP: PanBy(view, 0, stepY); break;
        case VK_DOWN: PanBy(view, 0, -stepY); break;
        case VK_ADD:
        case VK_OEM_PLUS: WheelZoom(view, 1, cx, cy); break;
        case VK_SUBTRACT:
        case VK_OEM_MINUS: WheelZoom(view, -1, cx, cy); break;
        default: return;
        }
        ChangeView([&](ViewState& v) { v = view; });
        e.Handled(true);
    }
}
