// Skin tones in the application: skin whose colour is too strong made calmer, the last of the colour steps (after Restore
// colors and Contrast, before Sharpen; ImageOps.h). The engine finds the skin once per picture on the graphics card
// (srup_skin_find); measuring and correcting it is the processor's work, so another level or another contrast needs no new
// upscale. Plain C++ with no WinRT dependency; the engine's functions come in through EngineApi.
//
// The skin is looked for in a copy of the finished picture, 1024 pixels on its long side, with its new colours in full and without
// their contrast: whatever the sliders say, a picture has one map, and the file saved gets the correction seen on screen. Until every
// tile is there the picture that is upscaled stands in for it.
#pragma once

#include <srup.h>

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "Compose.h"
#include "EngineApi.h"
#include "ImageOps.h"
#include "Settings.h"

namespace srup_app
{
    // The record's "skin_tones" object: {"mode": ..., "state": "corrected", "chroma": ..., "factor": ...}, the last with Auto only.
    // `options` with it, for a result made with `level` on.
    std::string WithSkinRecord(std::string const& options, SkinTones level, SkinStep const& step);

    // The network that finds skin: one for the application, loaded on the card at its first use (7 MB from disk, 14 MB there) and
    // freed whenever the upscaler's cards are released.
    class SkinFinder
    {
    public:
        SkinFinder(EngineApi const& api, std::wstring path) : m_api(api), m_path(std::move(path)) {}
        SkinFinder(SkinFinder const&) = delete;
        SkinFinder& operator=(SkinFinder const&) = delete;
        ~SkinFinder() { Release(); }

        // Any thread, one picture at a time. Null on failure (`error` says why).
        std::shared_ptr<srup_skin_map const> Find(int32_t device, FloatImage const& picture, EngineError& error);
        void Release();
        // Frees it and runs `fn` (the release of the devices), with no picture able to load it again meanwhile.
        void ReleaseAround(std::function<void()> const& fn);

    private:
        EngineApi const& m_api;
        std::wstring const m_path;
        std::mutex m_lock;
        srup_skin_model* m_model = nullptr;
        int32_t m_device = -1;
    };

    // What is known of the skin in one job's picture. `post`: the operations as they are (its own skin step is not looked at);
    // `whole`: of the finished picture, every tile and every colour there.
    class SkinOfPicture
    {
    public:
        explicit SkinOfPicture(std::shared_ptr<EngineJob const> const& job) : m_job(job) {}
        std::shared_ptr<EngineJob const> Job() const { return m_job.lock(); } // null once the tiles were given back

        // At once, for the window's own thread: true with the step for just these settings, one that could not be made included.
        bool Ready(PostOptions const& post, SkinTones level, bool whole, SkinStep& out);
        // Makes what is missing of it: some tenths of a second for a new picture, some milliseconds for another slider value.
        EngineError Make(PostOptions const& post, SkinTones level, bool whole, SkinFinder& finder, int32_t device, SkinStep& out);

    private:
        struct Asked
        {
            bool whole = false;
            double fidelity = 0;
            ColorFix colorFix = ColorFix::None;
            ColorStep color;
            SkinTones level = SkinTones::Off;
        };
        static Asked AskedOf(PostOptions const& post, SkinTones level, bool whole);
        static bool SamePicture(Asked const& a, Asked const& b);
        static bool SameColors(Asked const& a, Asked const& b); // but for the sliders
        static bool Same(Asked const& a, Asked const& b);
        EngineError Fill(Asked const& asked, PostOptions const& post, SkinFinder& finder, int32_t device, SkinStep& step);
        EngineError Copy(EngineJob const& job, PostOptions const& post, bool whole);
        FloatImage Colored(ColorStep const& color) const;

        std::weak_ptr<EngineJob const> const m_job;
        std::mutex m_making; // held while something is made
        // The copy without the colour steps, the map and whether there is any colour, made for `m_seen`.
        Asked m_seen;
        int32_t m_width = 0, m_height = 0;
        std::vector<uint8_t> m_plain;
        std::shared_ptr<srup_skin_map const> m_map;
        uint64_t m_mapId = 0;
        bool m_colorless = false;

        std::mutex m_lock; // of what Ready gives
        bool m_known = false;
        Asked m_asked;
        SkinStep m_step;
    };

    // What a worker thread that writes or copies a result needs for the step.
    struct SkinWork
    {
        SkinTones level = SkinTones::Off;
        std::shared_ptr<SkinOfPicture> picture;
        std::shared_ptr<SkinFinder> finder;
        int32_t device = -1;

        bool Wanted() const { return level != SkinTones::Off && picture && finder; }
        // The step in `post`, for its finished picture.
        EngineError Make(PostOptions& post) const;
    };
}
