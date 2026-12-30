#include "TwoPasses.h"

#include "Compose.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <thread>

namespace srup_app
{
    namespace
    {
        // fn(first row, end row) over the rows, on several threads.
        template <typename F>
        void OverRows(int32_t rows, F const& fn)
        {
            int32_t const n = std::clamp<int32_t>(int32_t(std::thread::hardware_concurrency()), 1, std::clamp(rows / 64, 1, 16));
            std::vector<std::thread> helpers;
            for (int32_t t = 1; t < n; ++t) helpers.emplace_back([&fn, rows, n, t] { fn(int32_t(int64_t(rows) * t / n), int32_t(int64_t(rows) * (t + 1) / n)); });
            fn(0, rows / n);
            for (auto& t : helpers) t.join();
        }

        // A row of the first result for the viewer: byte(i) is the i-th value of its red, green and blue.
        template <typename Byte>
        void ViewRow(uint8_t* d, int32_t width, Byte const& byte)
        {
            for (size_t i = 0; i < size_t(width) * 3; i += 3, d += 4)
            {
                d[0] = byte(i + 2);
                d[1] = byte(i + 1);
                d[2] = byte(i);
                d[3] = 255;
            }
        }

        std::shared_ptr<ImagePyramid> EmptyView(int32_t width, int32_t height)
        {
            auto view = std::make_shared<ImagePyramid>();
            return view->levels.emplace_back().Allocate(uint32_t(width), uint32_t(height)) ? view : nullptr;
        }

        std::shared_ptr<ImagePyramid> Finished(std::shared_ptr<ImagePyramid> view)
        {
            return view && BuildPyramid(*view, 512, [] { return false; }) ? view : nullptr;
        }

        std::shared_ptr<ImagePyramid> ViewOf(std::vector<uint8_t> const& rgb, int32_t width, int32_t height)
        {
            auto view = EmptyView(width, height);
            if (!view) return nullptr;
            OverRows(height, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    uint8_t const* s = rgb.data() + size_t(y) * width * 3;
                    ViewRow(view->levels[0].Row(uint32_t(y)), width, [s](size_t i) { return s[i]; });
                }
            });
            return Finished(std::move(view));
        }

        float BakedOrNone(EngineApi const& api, std::wstring const& transformer, float wanted)
        {
            int32_t count = 0;
            api.srup_get_timesteps(transformer.c_str(), SRUP_TIMESTEPS_BAKED, nullptr, 0, &count);
            std::vector<float> baked(size_t(std::max(0, count)));
            if (baked.empty() || api.srup_get_timesteps(transformer.c_str(), SRUP_TIMESTEPS_BAKED, baked.data(), count, &count) != SRUP_OK) return 0;
            for (float t : baked)
                if (std::abs(t - wanted) < 1e-5f) return t;
            return 0;
        }
    }

    std::shared_ptr<EngineJob> MakeSecondPass(std::shared_ptr<EngineJob> const& first, std::wstring const& transformer,
                                              std::shared_ptr<ImagePyramid>* view, EngineError& error, EngineJob const* like,
                                              std::shared_ptr<RedrawLayer const> redrawn, SecondPass const& pass)
    {
        EngineApi const& api = first->Api();
        try
        {
            srup_job_settings js{};
            api.srup_job_settings_init(&js);
            error = CaptureError(api, api.srup_job_get_settings(first->Get(), &js));
            if (!error.Ok()) return {};
            js.scale = pass.scale;
            js.creativity = 0;
            js.upscale_adapter[0] = 0; // a painted photo has its colours by now
            js.timestep = BakedOrNone(api, transformer, pass.timestep);
            if (like) js.tiling = like->Grid().tiling;
            int32_t const w = first->Grid().output_width, h = first->Grid().output_height;
            std::vector<uint8_t> rgb;
            // As the engine blends it: Color fix, Fidelity and Sharpen come once, at the end.
            PostOptions none;
            none.redrawn = std::move(redrawn);
            if (first->Edited())
            {
                rgb.resize(size_t(w) * h * 3);
                std::shared_ptr<ImagePyramid> shown = view ? EmptyView(w, h) : nullptr;
                error = ComposeFloat(*first, none, pass.blur > 0 ? BlurReach(pass.blur) : 0, [&](int32_t y0, int32_t y1, FloatImage const& image, int32_t top) {
                    if (pass.blur > 0) BlurRows(image, top, h, y0, y1, pass.blur, rgb);
                    else
                        for (int32_t y = y0; y < y1; ++y) std::transform(image.Row(y - top), image.Row(y - top) + size_t(w) * 3, rgb.begin() + size_t(y) * w * 3, [](float v) { return ToByte(v); });
                    for (int32_t y = y0; shown && y < y1; ++y)
                        ViewRow(shown->levels[0].Row(uint32_t(y)), w, [s = image.Row(y - top)](size_t i) { return ToByte(s[i]); });
                });
                if (!error.Ok()) return {};
                if (view) *view = Finished(std::move(shown));
            }
            else
            {
                error = ComposeResult(*first, none, rgb);
                if (!error.Ok()) return {};
                if (view) *view = ViewOf(rgb, w, h);
                if (pass.blur > 0) rgb = BlurRgb8(rgb, w, h, pass.blur);
            }
            EngineImage const input = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, rgb.data(), size_t(w) * 3, error);
            std::vector<uint8_t>().swap(rgb);
            std::shared_ptr<EngineJob> job = input ? EngineJob::Create(api, input, js, error, first, first->Chooser(), like != nullptr) : nullptr;
            if (job) error = job->HoldHints(first->Hints()); // the first result has their colors; this pass may weaken them again
            return error.Ok() ? job : nullptr;
        }
        catch (std::bad_alloc const&)
        {
            error = {};
            error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            return {};
        }
    }

    void KeepSecondOutside(EngineJob& second, EngineJob const& first, std::shared_ptr<EngineJob> const& before, bool painted)
    {
        if (!first.Before() || !before) return;
        for (std::shared_ptr<EngineJob> const& plain : {before, before->Before()})
            if (plain && !plain->IsPlanned() && !plain->Before() && plain->First() == first.Before().get())
            {
                second.KeepOutside(plain, first.Around().values, first.Around().w, first.Around().h); // (made with other settings: not)
                return;
            }
        for (std::shared_ptr<EngineJob> const& other : {before, before->Before()})
        {
            if (!painted || !other || other->IsPlanned() || other->Before() || !other->First() || other->First()->Before() != first.Before()) continue;
            EngineJob::Mask both = first.Around();
            EngineJob::Mask const& theirs = other->First()->Around();
            if (both.w != theirs.w || both.h != theirs.h || both.values.size() != theirs.values.size()) continue;
            std::transform(both.values.begin(), both.values.end(), theirs.values.begin(), both.values.begin(), [](float a, float b) { return std::max(a, b); });
            second.KeepOutside(other, both.values, both.w, both.h);
            return;
        }
    }
}
