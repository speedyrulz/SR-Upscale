#include "Blur.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    int32_t BlurReach(double sigma) { return std::max(1, int32_t(4 * sigma + 0.5)); }

    namespace
    {
        // The index mirrored at the edges, the edge pixel twice: c b a | a b c | c b a.
        int32_t Mirror(int32_t i, int32_t n)
        {
            int32_t const period = 2 * n;
            i = ((i % period) + period) % period;
            return i < n ? i : period - 1 - i;
        }

        // Rows y0..y1 of the blurred picture, into `out`, the whole one's. row(y): a row of the picture, value(v): one of its values as 0..255.
        template <typename Row, typename Value>
        void Blur(Row const& source, Value const& value, int32_t width, int32_t height, int32_t y0, int32_t y1, double sigma, std::vector<uint8_t>& out)
        {
            int32_t const reach = BlurReach(sigma);
            std::vector<float> weight(size_t(2 * reach + 1));
            double sum = 0;
            for (int32_t i = -reach; i <= reach; ++i) sum += std::exp(-0.5 * i * i / (sigma * sigma));
            for (int32_t i = -reach; i <= reach; ++i) weight[size_t(i + reach)] = float(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);
            size_t const row = size_t(width) * 3;
            std::vector<float> down(size_t(width + 2 * reach) * 3); // one row blurred across the rows, with its mirrored ends
            std::vector<float> across(row);
            float* const middle = down.data() + size_t(reach) * 3;
            for (int32_t y = y0; y < y1; ++y)
            {
                std::fill(middle, middle + row, 0.0f);
                for (int32_t i = -reach; i <= reach; ++i)
                {
                    auto const* s = source(Mirror(y + i, height));
                    float const k = weight[size_t(i + reach)];
                    for (size_t x = 0; x < row; ++x) middle[x] += k * value(s[x]);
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
        }
    }

    std::vector<uint8_t> BlurRgb8(std::vector<uint8_t> const& rgb, int32_t width, int32_t height, double sigma)
    {
        std::vector<uint8_t> out(rgb.size());
        ParallelFor(height, [&](int32_t y0, int32_t y1) {
            Blur([&](int32_t y) { return rgb.data() + size_t(y) * width * 3; }, [](uint8_t v) { return float(v); }, width, height, y0, y1, sigma, out);
        });
        return out;
    }

    void BlurRows(FloatImage const& image, int32_t top, int32_t height, int32_t y0, int32_t y1, double sigma, std::vector<uint8_t>& out)
    {
        // Cut first: what lies past white must not make what is around it lighter.
        Blur([&](int32_t y) { return image.Row(y - top); }, [](float v) { return std::clamp(v, 0.0f, 1.0f) * 255.0f; }, image.w, height, y0, y1, sigma, out);
    }
}
