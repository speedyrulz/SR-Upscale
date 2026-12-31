#include "TwoPasses.h"

#include "Compose.h"
#include "Ultra.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <mutex>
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

        constexpr int32_t kBetweenReach = 122; // rows of the first result that srup_between_blur needs above and below those it makes

        // A result for the viewer is halved until it has no more pixels than this: with Ultra upscale the first one can be sixteen times what is saved.
        constexpr int64_t kMostSeen = 64'000'000;

        std::shared_ptr<ImagePyramid> HalvedView(std::vector<uint8_t> const& rgb, int32_t width, int32_t height, int32_t by)
        {
            int32_t const w = (width + by - 1) / by, h = (height + by - 1) / by;
            auto view = EmptyView(w, h);
            if (!view) return nullptr;
            OverRows(h, [&](int32_t y0, int32_t y1) {
                std::vector<uint32_t> sum(size_t(w) * 3);
                for (int32_t y = y0; y < y1; ++y)
                {
                    std::fill(sum.begin(), sum.end(), 0u);
                    int32_t const rows = std::min(by, height - y * by);
                    for (int32_t r = 0; r < rows; ++r)
                    {
                        uint8_t const* s = rgb.data() + size_t(y * by + r) * width * 3;
                        for (int32_t x = 0; x < width; ++x, s += 3)
                            for (int32_t c = 0; c < 3; ++c) sum[size_t(x / by) * 3 + c] += s[c];
                    }
                    ViewRow(view->levels[0].Row(uint32_t(y)), w, [&](size_t i) {
                        uint32_t const n = uint32_t(rows * std::min(by, width - int32_t(i / 3) * by));
                        return uint8_t((sum[i] + n / 2) / n);
                    });
                }
            });
            return view;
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
                                              std::shared_ptr<RedrawLayer const> redrawn, SecondPass const& pass, BetweenOn const& on)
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
            js.timestep = pass.shrink ? UltraTimestep(api.srup_get_timesteps) : BakedOrNone(api, transformer, pass.timestep);
            if (like) js.tiling = like->Grid().tiling;
            int32_t const w = first->Grid().output_width, h = first->Grid().output_height;
            int32_t seen = 1;
            while (pass.shrink && int64_t(w / seen) * (h / seen) > kMostSeen) seen *= 2;
            std::vector<uint8_t> rgb;
            // As the engine blends it: Color fix, Fidelity and Sharpen come once, at the end.
            PostOptions none;
            none.redrawn = std::move(redrawn);
            // The blur that follows the photo: rows of the first result in, rows of the picture for the second pass out.
            std::shared_ptr<SoftCard> const card = on.card ? on.card : std::make_shared<SoftCard>();
            if (pass.follows && on.device >= 0) (void)card->Open(on.device, on.releases); // (when that fails, a processor does it)
            std::atomic<bool> byProcessor{false};
            auto const blurred = [&](void const* rows, srup_pixel_format format, int32_t top, int32_t count, int32_t y0, int32_t y1, uint8_t* out) {
                srup_image const* const photo = first->Image().get();
                srup_between b;
                api.srup_between_init(&b);
                b.photo = api.srup_image_rgb8(photo), b.width = api.srup_image_width(photo), b.height = api.srup_image_height(photo);
                b.first = rows, b.format = format, b.top = top, b.rows = count;
                b.y = y0, b.count = y1 - y0, b.out = out;
                bool processor = false;
                EngineError const e = card->Between(b, on.stop.get(), processor);
                if (processor) byProcessor = true;
                return e;
            };
            int32_t const reach = pass.follows ? kBetweenReach : pass.blur > 0 ? BlurReach(pass.blur) : 0;
            std::mutex lock;
            EngineError failed;
            auto const begun = std::chrono::steady_clock::now();
            auto const lap = [&](char const* what) {
                if (on.said) *on.said += (on.said->empty() ? "" : ", ") + std::string(what) + " at " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begun).count()) + " ms";
            };
            if (first->Edited())
            {
                rgb.resize(size_t(w) * h * 3);
                std::shared_ptr<ImagePyramid> shown = view && seen == 1 ? EmptyView(w, h) : nullptr;
                error = ComposeFloat(*first, none, reach, [&](int32_t y0, int32_t y1, FloatImage const& image, int32_t top) {
                    if (pass.follows)
                    {
                        if (EngineError const e = blurred(image.px.data(), SRUP_FORMAT_RGB_F32, top, image.h, y0, y1, rgb.data() + size_t(y0) * w * 3); !e.Ok())
                        {
                            std::lock_guard<std::mutex> guard(lock);
                            if (failed.Ok()) failed = e;
                        }
                    }
                    else if (pass.blur > 0) BlurRows(image, top, h, y0, y1, pass.blur, rgb);
                    else
                        for (int32_t y = y0; y < y1; ++y) std::transform(image.Row(y - top), image.Row(y - top) + size_t(w) * 3, rgb.begin() + size_t(y) * w * 3, [](float v) { return ToByte(v); });
                    for (int32_t y = y0; shown && y < y1; ++y)
                        ViewRow(shown->levels[0].Row(uint32_t(y)), w, [s = image.Row(y - top)](size_t i) { return ToByte(s[i]); });
                }, on.stop.get());
                if (error.Ok()) error = failed;
                if (!error.Ok()) return {};
                if (view) *view = Finished(seen == 1 ? std::move(shown) : HalvedView(rgb, w, h, seen));
            }
            else
            {
                error = ComposeResult(*first, none, rgb, on.stop.get());
                if (!error.Ok()) return {};
                lap("joined");
                auto const show = [&] { *view = seen == 1 ? ViewOf(rgb, w, h) : Finished(HalvedView(rgb, w, h, seen)); };
                if (pass.follows)
                {
                    std::vector<uint8_t> out(rgb.size());
                    std::future<void> shown; // beside the card, which leaves the processor to it
                    if (view) shown = std::async(std::launch::async, show);
                    error = blurred(rgb.data(), SRUP_FORMAT_RGB8, 0, h, 0, h, out.data());
                    lap("blurred");
                    if (shown.valid()) shown.get();
                    if (!error.Ok()) return {};
                    rgb = std::move(out);
                }
                else
                {
                    if (view) show();
                    if (pass.blur > 0) rgb = BlurRgb8(rgb, w, h, pass.blur);
                }
            }
            lap(byProcessor ? "blurred by a processor, and shown" : "blurred and shown");
            EngineImage const input = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, rgb.data(), size_t(w) * 3, error);
            std::vector<uint8_t>().swap(rgb);
            std::shared_ptr<EngineJob> job;
            if (input && pass.shrink) job = EngineJob::CreateFiner(api, input, js, int32_t(pass.result.w), int32_t(pass.result.h), pass.shrink, error, first);
            else if (input) job = EngineJob::Create(api, input, js, error, first, first->Chooser(), like != nullptr);
            lap("made");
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
