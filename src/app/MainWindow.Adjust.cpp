// Contrast, Sharpen, Film grain and Fidelity in the viewer while their slider moves. A quarter of a second after the last move the processor makes the "after" side anew
// with the new value (OnPostOptionsChanged); until that is on screen the graphics card shows it, mixed of pictures of the part in view that were made with the slider at
// two or three places (Knots.h, ViewRenderer::Adjust). They are made once, on a thread of their own, when the pointer rests over the slider. Where that cannot be
// - no card, no room, colors or tiles still to come, another kind of Sharpen - the slider goes the processor's way alone. What is saved never comes from here.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr double kMostPixels = 80e6; // of the result, for all pictures of a view: some seconds

        double ValueOf(Adjusted slider, UpscaleOptions const& o)
        {
            return slider == Adjusted::Contrast ? o.contrast : slider == Adjusted::Sharpen ? o.sharpen : slider == Adjusted::Grain ? o.filmGrain : o.fidelity;
        }
        std::wstring OthersOf(Adjusted slider, UpscaleOptions const& o)
        {
            std::wstring s;
            for (Adjusted const other : {Adjusted::Contrast, Adjusted::Sharpen, Adjusted::Grain, Adjusted::Fidelity})
                s += L"," + (other == slider ? std::wstring(L"-") : std::to_wstring(ValueOf(other, o)));
            return s + L"," + std::to_wstring(int(o.sharpenMethod)) + L"," + std::to_wstring(int(o.colorFix)) + L"," + std::to_wstring(int(o.colorRestore)) + L"," + FromUtf8(o.colorModel) + L"," +
                   std::to_wstring(o.keepTint) + L"," + std::to_wstring(o.recolorStrength);
        }
    }

    void MainWindow::SetupAdjust()
    {
        for (auto const& [slider, which] : {std::pair{ContrastSlider(), Adjusted::Contrast}, {SharpenSlider(), Adjusted::Sharpen}, {GrainSlider(), Adjusted::Grain}, {FidelitySlider(), Adjusted::Fidelity}})
        {
            auto const ready = box_value(Input::PointerEventHandler([this, which](auto const&, auto const&) { PrepareAdjust(which); }));
            slider.PointerEntered([this, which](auto const&, auto const&) { // (not for one that only passes)
                if (!m_adjustHover)
                {
                    m_adjustHover = DispatcherQueue().CreateTimer();
                    m_adjustHover.Interval(std::chrono::milliseconds(150));
                    m_adjustHover.IsRepeating(false);
                    m_adjustHover.Tick([weak = get_weak()](auto const&, auto const&) {
                        if (auto const self = weak.get(); self && !self->m_closing) self->PrepareAdjust(self->m_adjustOver);
                    });
                }
                m_adjustOver = which;
                m_adjustHover.Stop();
                m_adjustHover.Start();
            });
            slider.PointerExited([this](auto const&, auto const&) {
                if (m_adjustHover) m_adjustHover.Stop();
                if (!m_adjust.asked.empty() && !m_adjust.moved && m_renderer && !m_renderer->Adjusts()) ForgetAdjust(); // left before all was ready
            });
            slider.AddHandler(UIElement::PointerPressedEvent(), ready, true);
        }
    }

    // What the pictures are made of; empty: the card cannot show this slider now.
    std::wstring MainWindow::AdjustKey(Adjusted slider)
    {
        auto const it = m_work.find(m_current);
        QueueItem const* const item = m_queue.Find(m_current);
        if (!m_renderer || !m_renderer->CanAdjust() || !m_image || !m_after || !HasImage(m_view) || !item || item->kind != ItemKind::Picture || it == m_work.end()) return {};
        ItemWork& w = it->second;
        if (!w.job || w.key != JobKey() || w.job->Id() != m_afterJobId || w.job->IsPlanned() || JobWaits(w) || LayerComes(w) || w.overlayPending || PassOf(m_current) || ColorsToCome(m_current, w))
            return {};
        if (m_patchesDue != 0 || !m_partsToLay.empty() || !m_afterStale.empty() || m_afterSignature.empty()) return {}; // what is on screen is still on its way
        UpscaleOptions const o = OptionsFor(m_current);
        if (slider == Adjusted::Sharpen && (o.sharpenMethod != SharpenMethod::Bilateral || w.options.resize.mode == ResizeMode::Auto || o.resize.mode == ResizeMode::Auto)) return {};
        std::wstring key = m_afterBase + L"|" + std::to_wstring(m_afterJobId) + L"|" + std::to_wstring(w.job->TilesDone()) + L"|" + std::to_wstring(int(slider)) + OthersOf(slider, o) + L"|" +
                           std::to_wstring(m_shownReduction) + ColorState(m_current, w) + L"|k" + (w.skinStep.Active() ? w.skinStep.Key() : std::wstring()) + L"|r" +
                           std::to_wstring(reinterpret_cast<uintptr_t>(w.redrawn.get()));
        for (Pass const& pass : PassesFor(m_current))
        {
            auto const made = w.fields.find(pass.key);
            key += L"|p" + std::to_wstring(reinterpret_cast<uintptr_t>(made == w.fields.end() ? nullptr : made->second.get()));
        }
        return key;
    }

    // The operations with the slider at each of its places; empty: it does nothing for this picture.
    std::vector<PostOptions> MainWindow::AdjustPosts(Adjusted slider)
    {
        double const some = 1; // (without any contrast PostBeforeSkin leaves out what it is made of)
        PostOptions post = PostBeforeSkin(m_current, false, slider == Adjusted::Contrast ? &some : nullptr);
        post.color.skin = m_work[m_current].skinStep;
        if (post.colorFix == ColorFix::AdaIN)
        {
            if (!m_afterStats || !m_afterStats->valid) return {};
            post.stats = *m_afterStats;
        }
        if (slider == Adjusted::Contrast && !post.color.curve && !(post.color.toned && post.color.tones)) return {};
        if (slider == Adjusted::Grain && !(post.color.grained && post.color.grain)) return {};
        std::vector<PostOptions> posts;
        for (double const at : KnotsOf(slider))
        {
            (slider == Adjusted::Contrast ? post.color.contrast : slider == Adjusted::Sharpen ? post.sharpen : slider == Adjusted::Grain ? post.color.grainAmount : post.fidelity) = at;
            posts.push_back(post);
        }
        return posts;
    }

    // The slider may move soon.
    void MainWindow::PrepareAdjust(Adjusted slider)
    {
        if (m_renderer && m_renderer->Adjusts()) return; // the exact picture is still to come
        std::wstring const key = AdjustKey(slider);
        if (key.empty())
        {
            if (m_patchesDue == 0 && m_partsToLay.empty() && m_afterStale.empty()) ForgetAdjust(); // of another kind of Sharpen, or of the job before; else it may still serve
            return;
        }
        if (key != m_adjust.key || slider != m_adjust.slider)
        {
            ForgetAdjust();
            m_adjust.posts = AdjustPosts(slider);
            m_adjust.key = key;
            m_adjust.slider = slider;
            m_adjust.job = m_work[m_current].job;
        }
        if (!m_adjustTimer)
        {
            m_adjustTimer = DispatcherQueue().CreateTimer();
            m_adjustTimer.Interval(std::chrono::seconds(15));
            m_adjustTimer.IsRepeating(false);
            m_adjustTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                auto const self = weak.get();
                if (!self || self->m_closing) return;
                if (self->m_renderer && self->m_renderer->Adjusts()) self->m_adjustTimer.Start();
                else
                {
                    size_t const had = self->m_renderer ? self->m_renderer->CardBytes() : 0;
                    self->ForgetAdjust(); // the memory: the slider is left
                    self->RequestRender(); // Direct3D gives back what is let go of with the next frame, and in a window at rest none would come
                    if (self->m_renderer) TouchNote("a slider of the options has given back " + std::to_string((had - self->m_renderer->CardBytes()) >> 20) + " MB of " + std::to_string(had >> 20));
                }
            });
        }
        m_adjustTimer.Stop();
        m_adjustTimer.Start();
        OrderAdjust();
    }

    void MainWindow::ForgetAdjust()
    {
        uint64_t const number = ++*m_adjustNewest;
        if (m_renderer) m_renderer->AdjustEnds(), m_renderer->AdjustForget();
        if (m_adjustWorker) m_adjustWorker->Clear();
        m_adjust = {};
        m_adjust.number = number;
    }

    // The tiles in view that have no pictures yet.
    void MainWindow::OrderAdjust()
    {
        if (m_adjust.posts.empty() || m_adjust.refused || !m_adjust.job || !m_renderer) return;
        std::vector<ViewRenderer::AdjustPlace> lacks = m_renderer->AdjustLacks(m_adjust.number);
        double const across = double(m_adjust.job->Grid().output_width) / m_after->Width();
        for (auto const& l : lacks)
        {
            if (!m_adjust.asked.insert(l.key).second) continue;
            m_adjust.pixels += double(l.at.w) * l.at.h * std::ldexp(across * across, 2 * l.level) * double(m_adjust.posts.size());
            if (m_adjust.pixels > kMostPixels)
            {
                if (m_renderer->Adjusts()) return; // those that are there go on
                ++*m_adjustNewest, m_adjust.number = *m_adjustNewest, m_adjust.refused = true;
                return;
            }
            if (!m_adjustWorker)
            {
                m_adjustWorker = std::make_unique<SerialWorker>();
                m_adjustWorker->Post([] { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL); });
            }
            m_adjustWorker->Post([weak = get_weak(), dispatcher = DispatcherQueue(), job = m_adjust.job, posts = m_adjust.posts, shown = PixelSize{m_after->Width(), m_after->Height()}, l,
                                  number = m_adjust.number, newest = m_adjustNewest] {
                if (*newest != number) return;
                auto made = std::make_shared<std::vector<std::vector<uint32_t>>>();
                try
                {
                    if (!ComposeKnots(*job, posts, shown, l.level, l.at, *made, [&] { return *newest != number; }).Ok()) made->clear();
                }
                catch (std::bad_alloc const&) // leaving the thread it would end the program
                {
                    made->clear();
                }
                dispatcher.TryEnqueue([weak, l, number, made] {
                    if (auto const self = weak.get(); self && !self->m_closing && number == self->m_adjust.number) self->AdjustMade(l, *made);
                });
            });
        }
    }

    void MainWindow::AdjustMade(ViewRenderer::AdjustPlace const& of, std::vector<std::vector<uint32_t>> const& made)
    {
        if (m_adjust.refused || !m_renderer) return;
        bool const exact = !m_renderer->Adjusts() && m_patchesDue == 0 && !m_laying && m_partsToLay.empty();
        m_adjust.asked.erase(of.key);
        if (!m_renderer->AdjustGet(m_adjust.number, of, made, exact ? std::optional(WeightsAt(m_adjust.slider, m_adjustShown[size_t(m_adjust.slider)])) : std::nullopt))
        {
            TouchNote("a slider of the options is left to the processor");
            m_adjust.asked.insert(of.key);
            if (!m_renderer->Adjusts()) m_adjust.refused = true, m_renderer->AdjustForget();
            return;
        }
        ShowAdjust();
    }

    // The slider has moved: at once if all is there, else as soon as it is.
    void MainWindow::AdjustMoves(Adjusted slider)
    {
        if (!m_renderer) return;
        if (!m_renderer->Adjusts()) PrepareAdjust(slider);
        m_adjust.moved = m_adjust.slider == slider;
        if (m_renderer->Adjusts()) TimeMove(MoveTime::Moved);
        ShowAdjust();
    }

    void MainWindow::ShowAdjust()
    {
        if (!m_adjust.moved || m_adjust.refused || m_adjust.posts.empty()) return;
        bool const first = !m_renderer->Adjusts();
        if (first && (m_patchesDue != 0 || m_laying || !m_partsToLay.empty())) return; // the processor was faster
        double const now = ValueOf(m_adjust.slider, OptionsFor(m_current)), shown = m_adjustShown[size_t(m_adjust.slider)];
        if (first && (now == shown || AdjustKey(m_adjust.slider) != m_adjust.key)) return;
        if (m_adjust.slider == Adjusted::Sharpen && OptionsFor(m_current).sharpenMethod != SharpenMethod::Bilateral) return; // chosen while the picture is still on its way
        if (!m_renderer->Adjust(m_adjust.number, WeightsAt(m_adjust.slider, now), WeightsAt(m_adjust.slider, shown))) return;
        if (first) TouchNote("a slider of the options goes by the card");
        RequestRender();
    }

    // The "after" side is made with these from now on (SyncAfterTiles).
    void MainWindow::AdjustMadeWith(UpscaleOptions const& o)
    {
        for (Adjusted const slider : {Adjusted::Contrast, Adjusted::Sharpen, Adjusted::Grain, Adjusted::Fidelity}) m_adjustShown[size_t(slider)] = ValueOf(slider, o);
    }

    // Once all of it is on screen, or in memory below what the card shows.
    void MainWindow::AdjustSettles()
    {
        if (m_patchesDue != 0 || m_laying || !m_partsToLay.empty() || (m_afterTimer && m_afterTimer.IsRunning())) return;
        m_adjust.moved = false;
        if (!m_renderer || !m_renderer->Adjusts()) return;
        TouchNote("the exact picture is there");
        m_renderer->AdjustEnds();
        RequestRender();
    }
}
