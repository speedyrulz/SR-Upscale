// Skin tones (SkinTones.h): the step for the picture shown, made in the background and laid on by the same calls as the other
// colours (PostFor, SyncAfter), and the line under the control that says what came of it.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    void MainWindow::LoadSkinFinder()
    {
        m_skinFinder = std::make_shared<SkinFinder>(Ctx().engine, Ctx().exeDir + L"skin\\skin-1.safetensors");
    }

    // The setting is off: the finder's memory on the card is given back (in the background: it waits for a picture).
    void MainWindow::ReleaseSkinFinder()
    {
        if (!m_skinFinder || Ctx().settings.options.skinTones != SkinTones::Off) return;
        [](std::shared_ptr<SkinFinder> finder) -> fire_and_forget {
            co_await resume_background();
            finder->Release();
        }(m_skinFinder);
    }

    // What a result of this file is written or copied with (SkinWork::Make, on the thread that does it).
    SkinWork MainWindow::SkinFor(uint64_t id)
    {
        SkinWork work;
        work.level = OptionsFor(id).skinTones;
        auto it = m_work.find(id);
        if (work.level == SkinTones::Off || !m_skinFinder || it == m_work.end() || !it->second.job || it->second.job->IsPlanned()) return work;
        ItemWork& w = it->second;
        if (!w.skin || w.skin->Job() != w.job)
        {
            w.skin = std::make_shared<SkinOfPicture>(w.job);
            if (std::exchange(w.skinFamily, w.family) != w.family) w.skinStep = {}; // after a stroke the one before stays until its own is made
        }
        work.picture = w.skin;
        work.finder = m_skinFinder;
        work.device = ColorizeDevice();
        return work;
    }

    // The step for the picture shown with the colours `post` has. When it is not known yet, it is made in the background, and until then
    // it is the one before: the skin moves only a little from one to the other. Before every tile is there it goes by the picture that is upscaled.
    SkinStep MainWindow::SkinShown(uint64_t id, PostOptions const& post)
    {
        SkinWork const work = SkinFor(id);
        auto it = m_work.find(id);
        if (it == m_work.end()) return {};
        ItemWork& w = it->second;
        bool const whole = work.Wanted() && w.job->TilesDone() == w.job->Grid().tile_count && !ColorsToCome(id, w);
        // The second pass of 16x after a stroke, until its job is there.
        if (work.level != SkinTones::Off && w.before && w.job && w.job->IsPlanned()) return w.skinStep;
        // Not on a job that waits for a pass: its picture is another one then. And no card is woken for a picture without tiles.
        if (work.Wanted() && OnlyTouchWaits(w)) return w.skinStep;
        if (!work.Wanted() || work.device < 0 || JobWaits(w) || (!whole && m_modelState != ModelState::Loaded))
        {
            w.skinStep = {};
            return {};
        }
        if (work.picture->Ready(post, work.level, whole, w.skinStep) || w.skinMaking) return w.skinStep;
        w.skinMaking = true;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, SkinWork work, PostOptions post,
           bool whole) -> fire_and_forget {
            co_await resume_background();
            SkinStep step;
            work.picture->Make(post, work.level, whole, *work.finder, work.device, step);
            dispatcher.TryEnqueue([weak, id] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                if (auto it = self->m_work.find(id); it != self->m_work.end()) it->second.skinMaking = false;
                if (id == self->m_current) self->SyncAfter(); // takes it, or asks for what is wanted by now
            });
        }(get_weak(), DispatcherQueue(), id, work, post, whole);
        return w.skinStep;
    }

    void MainWindow::UpdateSkinNote()
    {
        auto const it = m_work.find(m_current);
        SkinStep const step = it != m_work.end() ? it->second.skinStep : SkinStep{};
        wchar_t const* text = nullptr;
        if (step.failed) text = L"SkinFailed";
        else if (step.mapId)
            switch (step.correction.state)
            {
            case SRUP_SKIN_CORRECTED: text = L"SkinCorrected"; break;
            case SRUP_SKIN_NOT_NEEDED: text = L"SkinNotNeeded"; break;
            case SRUP_SKIN_NO_FACE: text = L"SkinNoFace"; break;
            default: text = L"SkinNone"; break;
            }
        SkinTonesNote().Text(text ? Str(text) : hstring());
        SkinTonesNote().Visibility(text ? Visibility::Visible : Visibility::Collapsed);
    }
}
