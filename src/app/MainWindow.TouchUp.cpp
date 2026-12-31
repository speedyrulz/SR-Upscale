// Touch-up: what the user does to one photo by hand (TouchUp.h) and where the window keeps it. The way from there into the picture:
//
// JobKey has its fingerprint, so another touch-up is another job, and ColorKey the part of it that a coloring pass sees. The job of a photo with one
// waits like that of a photo with Recover tones (InputWaits), also when nothing else is on: HealJob makes it of the photo as EditedInput
// (PhotoEdits.h) gives it. What the steps after the upscale have to know of the color laid on by hand comes with it (TouchedPicture).
//
// Brush and Fill do not color the photo themselves: they tell the 4B model which color is wanted (StrokeWishes.h). A photo that is colored from black
// and white is colored with them on it: that is its one coloring (LinesBy), in the pass of the painting adapter (PaintPass), for each touch-up another
// one. For any other photo a signal of its own answers in one more pass, StrokePass, after the other steps before the upscale have been asked for; what
// it gives is laid on the photo in place of the strokes. The viewer has the strokes until then. With another model, or without that signal, they are
// laid on as they are.
//
// A build with the earlier color methods (OldColor.h) has none of it: they put their colors over the finished upscale.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "CrashLog.h"
#include "ImageInfo.h"
#include "TouchTest.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

using namespace winrt;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr char kStrokesKey[] = "|strokes "; // in the key of a pass (StrokeKey)

        // SRUP_TOUCH_TEST=<file>: every photo gets the touch-up of that file (TouchTest.h), as if the user had made it. When the file is
        // written anew, the photo shown gets what it says then. For tests of the window, in a build made for them (build-app.cmd window-tests).
        // Not set, or another build: "", and then nothing below does anything.
        std::wstring const& TouchTestPath()
        {
#if SRUP_WINDOW_TESTS
            static std::wstring const path = [] {
                wchar_t name[4096];
                DWORD const n = GetEnvironmentVariableW(L"SRUP_TOUCH_TEST", name, DWORD(std::size(name)));
                return n == 0 || n >= std::size(name) ? std::wstring() : std::wstring(name, n);
            }();
#else
            static std::wstring const path;
#endif
            return path;
        }

        std::string ReadTestFile()
        {
            if (TouchTestPath().empty()) return {};
            std::ifstream file(TouchTestPath(), std::ios::binary);
            std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            if (text.empty()) OutputDebugStringW((L"SRUpscale: the test's touch-up: nothing in " + TouchTestPath() + L"\n").c_str());
            return text;
        }

        std::string& TestText() // of the UI thread
        {
            static std::string text = ReadTestFile();
            return text;
        }
    }

    // The photo's touch-up, or nullptr. Asked many times for each refresh: nothing is computed here.
    // A photo that a rented GPU has, or whose paid result is not saved, was sent without one: either it had none, or Advanced was off. Turned on
    // since, Advanced must not lay the kept one over that result, nor write it into its record.
    TouchStatePtr MainWindow::TouchOf(uint64_t id) const { return Simple(id) || TouchHeld(id) ? nullptr : TouchKept(id); }

    TouchStatePtr MainWindow::TouchKept(uint64_t id) const
    {
        if (auto const it = m_touchUps.find(id); it != m_touchUps.end()) return it->second;
        if (kOldColor || TestText().empty()) return nullptr;
        TouchStatePtr const touch = TestTouch(id);
        if (touch) m_touchUps.emplace(id, touch);
        return touch;
    }

    TouchStatePtr MainWindow::TestTouch(uint64_t id) const
    {
        auto const& items = m_queue.Items();
        auto const item = std::find_if(items.begin(), items.end(), [&](QueueItem const& q) { return q.id == id; });
        if (item == items.end() || item->kind != ItemKind::Picture || item->viewOnly) return nullptr;
        TouchUp touch;
        std::string error;
        PixelSize const size = ReadImageSize(item->path);
        if (!size.w) error = "the photo's size is not known";
        else ReadTouchTest(TestText(), size, touch, error);
        if (!error.empty()) OutputDebugStringA(("SRUpscale: the test's touch-up: " + error + "\n").c_str());
        return StateNow(std::move(touch));
    }

    TouchStatePtr MainWindow::StateNow(TouchUp touch) const
    {
        auto const& s = Ctx().settings;
        return StateOf(std::move(touch), {float(s.maskExpansion), float(s.maskFeathering)});
    }

    void MainWindow::RenewEdges()
    {
        if (EditsOff()) return;
        std::vector<std::pair<uint64_t, TouchStatePtr>> others;
        for (auto const& [id, touch] : m_touchUps)
            if (touch && touch->wishes)
                if (TouchStatePtr now = StateNow(touch->touch); !SameTouch(now, touch)) others.emplace_back(id, std::move(now));
        for (auto& [id, touch] : others)
            if (!SetTouch(id, touch)) m_touchUps.insert_or_assign(id, touch); // (with Advanced off its touch-up waits)
    }

    namespace
    {
        // The viewer's pictures, for a comparison with the saved result: width, height, then BGRA; 0 x 0: none.
        void WriteViews(std::filesystem::path const& request, std::initializer_list<HostImage const*> views)
        {
            std::string path;
            std::getline(std::ifstream(request), path);
            std::ofstream out(std::filesystem::path(path + ".new"), std::ios::binary);
            for (HostImage const* view : views)
            {
                uint32_t const size[2] = {view ? view->w : 0, view ? view->h : 0};
                out.write(reinterpret_cast<char const*>(size), sizeof(size));
                for (uint32_t y = 0; y < size[1]; ++y) out.write(reinterpret_cast<char const*>(view->Row(y)), std::streamsize(size[0]) * 4);
            }
            out.close();
            std::error_code none;
            std::filesystem::rename(path + ".new", path, none);
            std::filesystem::remove(request, none);
        }
    }

    void MainWindow::WatchTouchTest()
    {
        if (kOldColor || TouchTestPath().empty()) return;
        TestText();
        std::error_code none;
        m_touchTestTimer = DispatcherQueue().CreateTimer();
        m_touchTestTimer.Interval(std::chrono::milliseconds(50));
        m_touchTestTimer.Tick([weak = get_weak(), written = std::filesystem::last_write_time(TouchTestPath(), none)](auto const&, auto const&) mutable {
            auto self = weak.get();
            std::error_code error;
            if (std::filesystem::path const request = std::filesystem::path(TouchTestPath()) += L".view"; self && std::filesystem::exists(request, error))
            {
                // Two as they are kept, After and StandIn, then all three as they are drawn, with the touch-up that is laid over them.
                TouchStatePtr const wanted = self->ShownTouch();
                SliderPositionPtr const shown = self->m_touchShow.SlidersNow();
                if (!((shown ? shown->sliders : ToneSliders{}) == (wanted ? wanted->touch.tones : ToneSliders{}))) TouchNote("the viewer shows other sliders than the panel");
                self->ShowSliders();
                auto const kept = [](auto const& picture) { return picture ? &picture->levels[0] : nullptr; };
                auto const drawn = [&](ViewLayer layer, auto const& picture, SourceRect const& fills) {
                    HostImage out;
                    if (!picture) return out;
                    HostImage const& from = picture->levels[0];
                    if (!out.Allocate(from.w, from.h)) return HostImage();
                    for (uint32_t y = 0; y < from.h; y += 256)
                    {
                        uint32_t const rows = std::min(256u, from.h - y);
                        if (!self->PaintTouch(layer, *picture, fills, 0, {0, int32_t(y), int32_t(from.w), int32_t(rows)}, out.Row(y), out.stride))
                            for (uint32_t r = y; r < y + rows; ++r) std::memcpy(out.Row(r), from.Row(r), out.stride);
                    }
                    return out;
                };
                SourceRect const all = self->m_after ? SourceRect{0, 0, double(self->m_after->levels[0].w), double(self->m_after->levels[0].h)} : SourceRect{};
                HostImage const before = drawn(ViewLayer::Before, self->m_image, self->m_shownRegion), standIn = drawn(ViewLayer::StandIn, self->m_standIn, self->m_standInRegion),
                                after = drawn(ViewLayer::After, self->m_after, all);
                WriteViews(request, {kept(self->m_after), kept(self->m_standIn), &before, &standIn, &after});
                TouchNote("the viewer's pictures are written");
            }
            // The frame as it is on screen, whoever has painted it.
            if (std::filesystem::path const request = std::filesystem::path(TouchTestPath()) += L".screen"; self && self->m_renderer && std::filesystem::exists(request, error))
            {
                HostImage screen;
                self->m_renderer->Shoot(&screen);
                self->RenderViewer();
                self->m_renderer->Shoot(nullptr);
                WriteViews(request, {&screen});
            }
            // A slider cannot be held from outside: "1" is the press, "0" the release (TouchPaneHost::TouchSliderHeld).
            if (std::filesystem::path const hold = std::filesystem::path(TouchTestPath()) += L".hold"; self && std::filesystem::exists(hold, error))
            {
                int const down = std::ifstream(hold).get();
                std::filesystem::remove(hold, error);
                TouchNote(down == '1' ? "a slider is held" : "the slider is let go");
                self->SliderHeld(down == '1');
            }
            auto const now = std::filesystem::last_write_time(TouchTestPath(), error);
            if (!self || error || now == written || self->EditsOff() || !Ctx().settings.advanced || self->TouchHeld(self->m_current)) return;
            written = now;
            self->m_touchUps.insert_or_assign(self->m_current, self->TouchKept(self->m_current)); // from here on without the file's text
            TestText() = ReadTestFile();
            TouchNote("another touch-up");
            TouchStatePtr const touch = self->TestTouch(self->m_current);
            self->EditTouch(touch ? touch->touch : TouchUp{});
        });
        m_touchTestTimer.Start();
    }

    // WinUI does not listen to mouse messages that a program posts to the window. In a test they reach the tools, as the pointer does.
    bool MainWindow::TestPointer(UINT msg, WPARAM keys, POINT screen)
    {
        if (TouchTestPath().empty() || !m_image) return false;
        auto const point = XamlPointFromScreen(screen);
        auto const origin = ViewerPanel().TransformToVisual(nullptr).TransformPoint({0, 0});
        PointerNow p;
        p.id = 1;
        p.at = {(point.X - origin.X) * ViewerPanel().CompositionScaleX(), (point.Y - origin.Y) * ViewerPanel().CompositionScaleY()};
        p.left = (keys & MK_LBUTTON) && msg != WM_LBUTTONUP;
        p.ctrl = (keys & MK_CONTROL) != 0;
        p.ms = GetTickCount64();
        bool taken = false;
        if (msg == WM_LBUTTONDOWN) taken = ToolPressed(p) == ToolGesture::Do::Nothing;
        else if (msg == WM_LBUTTONUP) taken = ToolReleased(p);
        else taken = ToolMoved(p);
        UpdateToolPointer();
        return taken;
    }

    // How the picture follows a change of the touch-up, for tests of the window: into the log, with the time.
    void MainWindow::TouchNote(std::string const& text)
    {
        if (TouchTestPath().empty()) return;
        auto const now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        LogCrashNote("touch-up, at " + std::to_string(now) + " ms: " + text);
    }

    void MainWindow::TimeMove(MoveTime at)
    {
        if (TouchTestPath().empty() || (at == MoveTime::Moved) == m_moveTimed) return; // of several moves before one frame the first
        m_moveTimed = true;
        m_moveTimes[size_t(at)] = std::chrono::steady_clock::now();
        if (at != MoveTime::Shown) return;
        m_moveTimed = false;
        auto const ms = [&](MoveTime from, MoveTime to) {
            auto const us = std::chrono::duration_cast<std::chrono::microseconds>(m_moveTimes[size_t(to)] - m_moveTimes[size_t(from)]).count();
            return std::to_string(us / 1000) + "." + std::to_string(us / 100 % 10);
        };
        auto const& s = m_renderer->LastStats();
        TouchNote("a move is on screen after " + ms(MoveTime::Moved, MoveTime::Shown) + " ms: the frame after " + ms(MoveTime::Moved, MoveTime::Frame) + ", position " +
                  ms(MoveTime::Frame, MoveTime::Placed) + ", drawn " + ms(MoveTime::Placed, MoveTime::Shown) + " (painted " + std::to_string(int(s.paintMs * 10) / 10.0).substr(0, 5) +
                  " for " + std::to_string(s.painted / 1000) + "k pixels, " + std::to_string(s.uploads) + " uploads " + std::to_string(s.uploadMs).substr(0, 4) + "), level " +
                  std::to_string(s.level) + ", " + std::to_string(s.onCard / 1000) + "k by the card, which took " + std::to_string(s.cardMs).substr(0, 4) + " ms for one before");
    }

    // Below Saturation, Vibrance, Warmth and Tint the strength of a signal's colors is in the tiles (ApplyTouchColors): which it is, or -1. Not
    // where the settings alone say that it is always 0 or 1 (PaintStrength); that it is so for this very photo is known too late for its key.
    int32_t MainWindow::StrengthInside(TouchStatePtr const& touch, UpscaleOptions const& o) const
    {
        Adapters::Entry const* const painter = touch && touch->touch.tones.After() ? PainterIn(o) : nullptr;
        bool const inside =
            painter && !MakesBlackAndWhite(painter->info) && (RedrawsPhoto(painter->info) || (!painter->GreyOnly() && o.colorInput != ColorInput::BlackAndWhite));
        return inside ? o.recolorStrength : -1;
    }

    // The touch-up's part of a job's key.
    std::wstring MainWindow::TouchPart(TouchStatePtr const& touch, UpscaleOptions const& o) const
    {
        if (!touch) return {};
        std::wstring key = L"|touch " + touch->text;
        if (int32_t const strength = StrengthInside(touch, o); strength >= 0) key += L"," + std::to_wstring(strength);
        if (Adapters::Entry const* const signal = StrokeSignal(touch)) key += L"|by " + std::wstring(to_hstring(signal->info.id));
        return key;
    }

    Adapters::Entry const* MainWindow::StrokeSignal() const { return !kOldColor && m_adapters && AdaptersRun() ? m_adapters->LatestStrokes() : nullptr; }

    Adapters::Entry const* MainWindow::StrokePass(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        auto const it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        if (LinesBy(id)) return nullptr;
        if (!it->second.job) return StrokeSignal(TouchOf(id));
        return !it->second.strokesId.empty() && AdaptersRun() ? m_adapters->ForRun(it->second.strokesId) : nullptr;
    }

    // One that has not learned lines (strokes_shown) is asked as well, and the panel says so: no other signal colors the photo in its place.
    Adapters::Entry const* MainWindow::LinesBy(uint64_t id)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end()) return nullptr;
        ItemWork& w = it->second;
        // (A job goes on with the look it was made for, whatever model is chosen by then.)
        Adapters::Entry const* const painter = w.job && m_adapters && !w.paintId.empty() ? m_adapters->Find(w.paintId) : PaintPass(id);
        if (!painter) return nullptr;
        TouchStatePtr const touch = w.job ? w.touch : TouchOf(id);
        return touch && touch->wishes && ColoredFromGrey(w, painter->info) ? painter : nullptr;
    }

    // The same without a job, as for a photo that is shown from its file: by the look that is chosen, which the panel goes by as well.
    bool MainWindow::LinesOn(uint64_t id)
    {
        if (auto const it = m_work.find(id); it != m_work.end() && it->second.job) return LinesBy(id) != nullptr;
        if (id != m_current) return false;
        TouchStatePtr const touch = TouchOf(id);
        if (!touch || !touch->wishes) return false;
        auto const lines = LinesShown();
        return lines ? *lines != nullptr : m_layersAsked.item == id && m_layersAsked.grey; // (not measured yet: as they are on the screen)
    }

    // (Of a photo that is drawn anew the record does not say whether it was colored from black and white: either will do.)
    Adapters::Entry const* MainWindow::StrokesBy(RecordSettings const& r) const
    {
        Adapters::Entry const* const painter = PainterIn(InEffect());
        return painter && (r.paintedFromGrey || painter->info.id == r.touch.signal) ? painter : StrokeSignal();
    }

    bool MainWindow::StrokesAs(RecordSettings const& r) const
    {
        Adapters::Entry const* const by = StrokesBy(r);
        return (by ? by->info.id : std::string()) == r.touch.signal;
    }

    // Another one for each stroke, and for all that ColorKey has: the signal sees the photo as the others do.
    std::string MainWindow::StrokeKey(uint64_t id, std::string const& signal)
    {
        auto const it = m_work.find(id);
        TouchStatePtr const touch = it != m_work.end() && it->second.job ? it->second.touch : TouchOf(id);
        std::wstring const things = it != m_work.end() && it->second.job ? it->second.things : SelectionModelFile(); // the network says where a thing ends
        return ColorKey(id, signal) + kStrokesKey + std::to_string(touch ? touch->wishes : 0) + (things.empty() ? std::string() : "|by " + ToUtf8(std::filesystem::path(things).filename().wstring()));
    }

    // For the strokes of `touch`, whatever its sliders say: they may be on their way.
    Engine::Fields MainWindow::StrokeAnswer(uint64_t id, TouchStatePtr const& touch)
    {
        if (LinesBy(id)) return nullptr; // it is in the photo's colors
        auto const it = m_work.find(id);
        bool const job = it != m_work.end() && it->second.job;
        Adapters::Entry const* const signal = job ? StrokePass(id) : StrokeSignal(touch);
        TouchStatePtr const of = job ? it->second.touch : TouchOf(id);
        if (!signal || !touch || !of || of->wishes != touch->wishes) return nullptr;
        std::string const key = StrokeKey(id, signal->Key());
        if (it != m_work.end())
            if (auto const made = it->second.fields.find(key); made != it->second.fields.end()) return made->second;
        auto const written = m_touchResults.find(id);
        if (written == m_touchResults.end()) return nullptr;
        // (A file that is shown as it is has the colors that it was saved with, whatever network is there by now.)
        auto const bare = [](std::string const& k) { return k.substr(0, std::min(k.size(), k.find("|by ", std::min(k.size(), k.find(kStrokesKey))))); };
        return written->second.answerKey == key || (!job && bare(written->second.answerKey) == bare(key)) ? written->second.answer : nullptr;
    }

    // A photo whose work was given back is shown from its file, and drawn on: what the strokes in it look like has to be known, and the pass for
    // them need not be made again. Megabytes each: of the last few.
    void MainWindow::KeepAnswer(uint64_t id, TouchResult& result, Engine::Fields answer, std::string key)
    {
        constexpr size_t kMost = 8;
        std::erase(m_answersKept, id);
        result.answer = std::move(answer);
        result.answerKey = std::move(key);
        if (!result.answer) return;
        m_answersKept.push_back(id);
        if (m_answersKept.size() <= kMost) return;
        if (auto const oldest = m_touchResults.find(m_answersKept.front()); oldest != m_touchResults.end()) oldest->second.answer = nullptr;
        m_answersKept.erase(m_answersKept.begin());
    }

    // A new job of a photo whose saved file has these strokes.
    void MainWindow::TakeAnswer(uint64_t id, ItemWork& w)
    {
        if (w.strokesId.empty() || !w.source || !w.input) return;
        std::string const key = StrokeKey(id, w.strokesId);
        auto const written = m_touchResults.find(id);
        if (w.fields.count(key) || written == m_touchResults.end() || !written->second.answer || written->second.answerKey != key) return;
        if (ShowsPlace(*written->second.answer, PlaceOf(Ctx().engine, SourceOf(Ctx().engine, w.source, w.input, w.options, w.measures, nullptr))))
        {
            w.fields.emplace(key, written->second.answer);
            if (!w.overlayInput) w.overlayInput = w.input; // as StartPasses does: the job of another part of the photo drops it then
        }
    }

    // The job of `w`, whose settings are those of now, is to have the photo's touch-up as it is now. Until HealJob has made it, it waits (JobWaits).
    void MainWindow::TakeTouch(uint64_t id, ItemWork& w)
    {
        UpscaleOptions const o = InEffect(id);
        uint64_t const wishes = w.touch ? w.touch->wishes : 0;
        w.touch = TouchOf(id);
        w.strength = StrengthInside(w.touch, o);
        Adapters::Entry const* const signal = StrokeSignal(w.touch);
        w.strokesId = signal ? signal->Key() : "";
        bool const colored = w.painted || (w.touched && w.touched->wishes);
        if (!colored || wishes != (w.touch ? w.touch->wishes : 0)) 
            w.things = w.touched && w.touched->wishes && w.touch && w.touched->wishes == w.touch->wishes ? w.thingsIn : SelectionModelFile(); // else the colors there are stay those of this photo (ColorKey)
        w.options.recolorStrength = o.recolorStrength; // not of the job's settings, but in its key
        w.key = w.base + TouchPart(id, o);
    }

    // The user has made a stroke, moved a slider, or taken something back (nullptr: all of it): from EditTouch and TakeStep, which keep the
    // steps, and from RestoreTouch for a photo that is not shown, without one. Not during a run.
    bool MainWindow::SetTouch(uint64_t id, TouchStatePtr touch)
    {
        if (kOldColor || EditsOff() || !Ctx().settings.advanced || TouchHeld(id)) return false;
        bool const same = SameTouch(TouchOf(id), touch);
        m_touchUps.insert_or_assign(id, std::move(touch));
        if (!same) TouchChanged(id);
        return true;
    }

    // Whether the photo's last result has another touch-up than it has now: then Upscale takes it up again by itself.
    bool MainWindow::TouchToRun(QueueItem const& item) const
    {
        // (With Advanced off its touch-up waits: Upscale would make every such photo anew without it.)
        return Ctx().settings.advanced && TouchDiffers(item);
    }

    bool MainWindow::TouchDiffers(QueueItem const& item) const
    {
        if (item.kind != ItemKind::Picture || item.viewOnly) return false;
        auto const it = m_touchResults.find(item.id);
        if (SameTouch(TouchOf(item.id), it == m_touchResults.end() ? nullptr : it->second.last)) return false;
        return item.state != ItemState::Saved || item.resultKey != JobKey(item.id); // the last one may be another file, by Save as
    }

    // Another touch-up, with the settings as they are. The upscale there is stays, and does not become an earlier version: HealJob makes a job
    // of the photo as it is now, which takes over each tile that would come out the same (TileStore.h); only the others are computed.
    void MainWindow::TouchChanged(uint64_t id)
    {
        // What a rented GPU has made (it is saved: SetTouch) cannot be healed: it came as one picture, without the tiles that HealJob would keep, and
        // perhaps without steps that its key names (Version::leftOut). The photo gets a job of its own here.
        if (auto const rented = m_work.find(id); rented != m_work.end() && rented->second.rented && rented->second.job)
        {
            if (m_previewItem == id) StopPreview();
            if (RedrawWaited(id)) StopRedraw(id);
            StopColoringOf(id);
            if (auto const w = m_work.find(id); w != m_work.end()) DropJob(w->second);
        }
        auto const it = m_work.find(id);
        bool heal = false;
        if (it != m_work.end() && it->second.base == JobKeyBase(id) && (it->second.job || it->second.skipped))
        {
            ItemWork& w = it->second;
            if (m_previewItem == id) StopPreview(); // its tiles stay
            if (RedrawWaited(id)) StopRedraw(id);   // a Save as was of the touch-up before
            uint64_t const wishes = w.touch ? w.touch->wishes : 0;
            auto const sliders = [&] { return w.touch ? w.touch->whole : std::wstring(); };
            std::wstring const before = sliders();
            TakeTouch(id, w);
            if (sliders() != before) w.passDeclined.clear(); // a pass of a new choice
            else std::erase_if(w.passDeclined, [](std::string const& key) { return key.find(kStrokesKey) != std::string::npos || key.find("|lines ") != std::string::npos; });
            if (wishes != (w.touch ? w.touch->wishes : 0))
            {
                if (!w.paintId.empty()) w.passDeclined.erase(ColorKey(id, w.paintId, false)); // the photo without them is needed again
                // Colors of strokes that the network could not be asked about are not kept for the time when it can. (Those of the touch-up that this goes
                // back to are: perhaps it never can.)
                std::string const now = w.paintId.empty() ? std::string() : ColorKey(id, w.paintId), nowStrokes = w.strokesId.empty() ? std::string() : StrokeKey(id, w.strokesId);
                std::erase_if(w.fields, [&](auto const& f) { return f.second && f.second->thingsMissed && f.second != w.painted && f.second != w.strokesOf && f.first != now && f.first != nowStrokes && w.overlay.erase(f.first) + 1; });
            }
            w.healing = nullptr;
            w.healFailed = false;
            w.second = nullptr;
            w.secondFailed = false;
            auto const passes = PassesFor(id); // a signal sees the photo after the sliders for the tones: those for other positions stop
            Adapters::Entry const* const lines = LinesBy(id);
            std::string const unpainted = lines ? ColorKey(id, lines->Key(), false) : std::string(); // the one with the strokes needs it
            StopColoring([&](ColorRun const& c) {
                return c.item == id && !(c.pass && c.key == unpainted) && (!c.pass || std::none_of(passes.begin(), passes.end(), [&](Pass const& p) { return p.key == c.key; }));
            });
            heal = w.job && JobWaits(w) && InputsReady(id, w);
        }
        // Taken back before the job of a photo that is shown from its file was made: it is not needed.
        if (QueueItem const* item = m_queue.Find(id); it != m_work.end() && it->second.preparing && !it->second.job && item && item->state == ItemState::Saved &&
                                                      item->resultKey == JobKey(id))
        {
            it->second.preparing = false;
            it->second.waiters.clear(); // the preview
        }
        if (id != m_current) return; // made when its turn comes
        SyncFill(); // the first stroke
        RequestRender(); // the sliders are laid on there (ShowSliders), also those of a step back
        SyncAfter();
        UpdateRunEstimate();
        UpdateUpscaleUi();
        if (heal) HealJob(id); // also without a model: then the tiles there are, at least
        else RequestPreview();
    }

    // Each position of a slider for the tones gives a signal or a style another photo to see, and each stroke asks the model anew; what a pass gives (with
    // a photo drawn anew tens of megabytes) is kept. Called with a new one: the last eight of its kind stay, and those that this version of the picture
    // or an earlier one has.
    void MainWindow::LimitPasses(ItemWork& w, Engine::Fields const& made)
    {
        int32_t const kind = made->info.kind;
        if (kind != SRUP_ADAPTER_PAINT && kind != SRUP_ADAPTER_STROKES) return;
        constexpr ptrdiff_t kMost = 8;
        w.lastPasses.push_back(made);
        std::erase_if(w.lastPasses, [](auto const& p) { return p.expired(); });
        auto const ofKind = [&](auto const& p) {
            auto const f = p.lock();
            return f && f->info.kind == kind;
        };
        if (std::count_if(w.lastPasses.begin(), w.lastPasses.end(), ofKind) > kMost) w.lastPasses.erase(std::find_if(w.lastPasses.begin(), w.lastPasses.end(), ofKind));
        auto const stays = [&](Engine::Fields const& f) {
            return f->info.kind != kind || f == w.painted ||
                   std::any_of(w.kept.begin(), w.kept.end(), [&](Version const& v) { return v.painted == f; }) ||
                   std::any_of(w.lastPasses.begin(), w.lastPasses.end(), [&](auto const& p) { return p.lock() == f; });
        };
        auto const limit = [&](Version& v) {
            for (auto it = v.fields.begin(); it != v.fields.end();)
            {
                if (stays(it->second))
                {
                    ++it;
                    continue;
                }
                v.overlay.erase(it->first); // its colors, for the viewer
                it = v.fields.erase(it);
            }
        };
        limit(w);
        for (Version& v : w.kept) limit(v);
    }
}
