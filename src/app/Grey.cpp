#include "Grey.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    namespace
    {
        // Calls f(Y, Cb, Cr) for each block of the reduced picture, row by row.
        template <class F>
        void ForEachBlock(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, uint8_t const* leftOut, F&& f)
        {
            int32_t const k = std::max<int32_t>(1, std::min(width, height) / kBwReduceTo);
            int32_t const ow = width / k, oh = height / k; // whole blocks only
            std::vector<uint32_t> sums(static_cast<size_t>(ow) * 3);
            std::vector<uint8_t> out(leftOut ? static_cast<size_t>(ow) : 0);
            double const inv = 1.0 / (double(k) * double(k));
            for (int32_t oy = 0; oy < oh; ++oy)
            {
                std::fill(sums.begin(), sums.end(), 0u);
                for (int32_t dy = 0; dy < k; ++dy)
                {
                    uint8_t const* p = rgb + static_cast<size_t>(oy * k + dy) * stride;
                    for (int32_t ox = 0; ox < ow; ++ox)
                    {
                        uint32_t* s = &sums[static_cast<size_t>(ox) * 3];
                        for (int32_t dx = 0; dx < k; ++dx, p += 3)
                        {
                            s[0] += p[0];
                            s[1] += p[1];
                            s[2] += p[2];
                        }
                    }
                }
                std::fill(out.begin(), out.end(), uint8_t(0));
                if (leftOut)
                    for (int32_t dy = 0; dy < k; ++dy)
                        for (int32_t x = 0; x < ow * k; ++x) out[static_cast<size_t>(x / k)] |= leftOut[static_cast<size_t>(oy * k + dy) * width + x];
                for (int32_t ox = 0; ox < ow; ++ox)
                {
                    if (leftOut && out[static_cast<size_t>(ox)]) continue;
                    uint32_t const* s = &sums[static_cast<size_t>(ox) * 3];
                    double const r = s[0] * inv, g = s[1] * inv, b = s[2] * inv;
                    double const y = 0.299 * r + 0.587 * g + 0.114 * b;
                    f(y, 0.564 * (b - y), 0.713 * (r - y));
                }
            }
        }

        int BandOf(double y) { return std::clamp(static_cast<int>(std::floor(y / 8.0)), 0, 31); }
    }

    BwMeasure MeasureBlackAndWhite(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, uint8_t const* leftOut)
    {
        BwMeasure m;
        if (!rgb || width < 1 || height < 1) return m;
        // Two passes over the reduced picture (it is cheap to reduce twice; nothing per pixel is kept): the tint of
        // each brightness band, then the mean length of what is left.
        double bandCb[32] = {}, bandCr[32] = {};
        uint64_t bandCount[32] = {};
        double meanCb = 0.0, meanCr = 0.0;
        ForEachBlock(rgb, width, height, stride, leftOut, [&](double y, double cb, double cr) {
            int const band = BandOf(y);
            bandCb[band] += cb;
            bandCr[band] += cr;
            ++bandCount[band];
            meanCb += cb;
            meanCr += cr;
        });
        uint64_t n = 0;
        for (int i = 0; i < 32; ++i)
            if (bandCount[i])
            {
                bandCb[i] /= double(bandCount[i]);
                bandCr[i] /= double(bandCount[i]);
                n += bandCount[i];
            }
        if (n == 0) return m;
        // The tone's direction: the mean tint (any direction for a neutral picture; it is then near 0 both ways).
        meanCb /= double(n);
        meanCr /= double(n);
        double const tint = std::hypot(meanCb, meanCr);
        double const ub = tint > 1e-6 ? meanCb / tint : 1.0, ur = tint > 1e-6 ? meanCr / tint : 0.0;
        double sum = 0.0, across = 0.0, farSide = 0.0, most = 0.0;
        ForEachBlock(rgb, width, height, stride, leftOut, [&](double y, double cb, double cr) {
            int const band = BandOf(y);
            sum += std::hypot(cb - bandCb[band], cr - bandCr[band]);
            across += std::fabs(ub * cr - ur * cb);
            farSide += std::max(0.0, -(ub * cb + ur * cr));
            most = std::max(most, cb * cb + cr * cr);
        });
        m.bandResidue = sum / double(n);
        m.toneResidue = (across + kBwFarSideWeight * farSide) / double(n);
        m.residue = std::min(m.bandResidue, m.toneResidue);
        m.blackAndWhite = m.residue <= kBwResidueMax;
        m.colourless = m.blackAndWhite && m.bandResidue <= kBwBandMax;
        m.neutral = m.colourless && most <= kBwNeutralMax * kBwNeutralMax;
        return m;
    }

    void LumaFromRgb(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, std::vector<uint8_t>& out)
    {
        out.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
        for (int32_t y = 0; y < height; ++y)
        {
            uint8_t const* p = rgb + static_cast<size_t>(y) * stride;
            uint8_t* d = out.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int32_t x = 0; x < width; ++x, p += 3)
                d[x] = static_cast<uint8_t>((299u * p[0] + 587u * p[1] + 114u * p[2] + 500u) / 1000u);
        }
    }
}
