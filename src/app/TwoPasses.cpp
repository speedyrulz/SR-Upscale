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

        // The index mirrored at the edges, the edge pixel twice: c b a | a b c | c b a.
        int32_t Mirror(int32_t i, int32_t n)
        {
            int32_t const period = 2 * n;
            i = ((i % period) + period) % period;
            return i < n ? i : period - 1 - i;
        }

        std::shared_ptr<ImagePyramid> ViewOf(std::vector<uint8_t> const& rgb, int32_t width, int32_t height)
        {
            auto view = std::make_shared<ImagePyramid>();
            HostImage& level = view->levels.emplace_back();
            if (!level.Allocate(uint32_t(width), uint32_t(height))) return nullptr;
            OverRows(height, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    uint8_t const* s = rgb.data() + size_t(y) * width * 3;
                    uint8_t* d = level.Row(uint32_t(y));
                    for (int32_t x = 0; x < width; ++x, s += 3, d += 4)
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = 255;
                    }
                }
            });
            return BuildPyramid(*view, 512, [] { return false; }) ? view : nullptr;
        }

        float SecondTimestep(EngineApi const& api, std::wstring const& transformer)
        {
            int32_t count = 0;
            api.srup_get_timesteps(transformer.c_str(), SRUP_TIMESTEPS_BAKED, nullptr, 0, &count);
            std::vector<float> baked(size_t(std::max(0, count)));
            if (baked.empty() || api.srup_get_timesteps(transformer.c_str(), SRUP_TIMESTEPS_BAKED, baked.data(), count, &count) != SRUP_OK) return 0;
            for (float t : baked)
                if (std::abs(t - kSecondTimestep) < 1e-5f) return t;
            return 0;
        }
    }

    std::vector<uint8_t> BlurRgb8(std::vector<uint8_t> const& rgb, int32_t width, int32_t height, double sigma)
    {
        int32_t const reach = std::max(1, int32_t(4 * sigma + 0.5));
        std::vector<float> weight(size_t(2 * reach + 1));
        double sum = 0;
        for (int32_t i = -reach; i <= reach; ++i) sum += std::exp(-0.5 * i * i / (sigma * sigma));
        for (int32_t i = -reach; i <= reach; ++i) weight[size_t(i + reach)] = float(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);

        std::vector<uint8_t> out(rgb.size());
        size_t const row = size_t(width) * 3;
        OverRows(height, [&](int32_t y0, int32_t y1) {
            std::vector<float> down(size_t(width + 2 * reach) * 3); // one row blurred across the rows, with its mirrored ends
            std::vector<float> across(row);
            float* const middle = down.data() + size_t(reach) * 3;
            for (int32_t y = y0; y < y1; ++y)
            {
                std::fill(middle, middle + row, 0.0f);
                for (int32_t i = -reach; i <= reach; ++i)
                {
                    uint8_t const* s = rgb.data() + size_t(Mirror(y + i, height)) * row;
                    float const k = weight[size_t(i + reach)];
                    for (size_t x = 0; x < row; ++x) middle[x] += k * float(s[x]);
                }
                for (int32_t i = 1; i <= reach; ++i)
                    for (int32_t c = 0; c < 3; ++c)
                    {
                        middle[-i * 3 + c] = middle[Mirror(-i, width) * 3 + c];
                        middle[(width - 1 + i) * 3 + c] = middle[Mirror(width - 1 + i, width) * 3 + c];
                    }
                std::fill(across.begin(), across.end(), 0.0f);
                for (int32_t i = -reach; i <= reach; ++i)
                {
                    float const* s = middle + ptrdiff_t(i) * 3;
                    float const k = weight[size_t(i + reach)];
                    for (size_t x = 0; x < row; ++x) across[x] += k * s[x];
                }
                uint8_t* d = out.data() + size_t(y) * row;
                for (size_t x = 0; x < row; ++x) d[x] = uint8_t(std::clamp(across[x] + 0.5f, 0.0f, 255.0f));
            }
        });
        return out;
    }

    std::shared_ptr<EngineJob> MakeSecondPass(std::shared_ptr<EngineJob> const& first, std::wstring const& transformer,
                                              std::shared_ptr<ImagePyramid>* view, EngineError& error)
    {
        EngineApi const& api = first->Api();
        try
        {
            srup_job_settings js{};
            api.srup_job_settings_init(&js);
            error = CaptureError(api, api.srup_job_get_settings(first->Get(), &js));
            if (!error.Ok()) return {};
            js.scale = 4;
            js.creativity = 0;
            js.upscale_adapter[0] = 0; // a painted photo has its colours by now
            js.timestep = SecondTimestep(api, transformer);
            int32_t const w = first->Grid().output_width, h = first->Grid().output_height;
            std::vector<uint8_t> rgb;
            error = ComposeResult(*first, {}, rgb); // as the engine blends it: Color fix, Fidelity and Sharpen come once, at the end
            if (!error.Ok()) return {};
            if (view) *view = ViewOf(rgb, w, h);
            rgb = BlurRgb8(rgb, w, h, kBetweenBlur);
            EngineImage const input = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, rgb.data(), size_t(w) * 3, error);
            rgb = {};
            return input ? EngineJob::Create(api, input, js, error, first, first->Chooser()) : nullptr;
        }
        catch (std::bad_alloc const&)
        {
            error = {};
            error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            return {};
        }
    }
}
