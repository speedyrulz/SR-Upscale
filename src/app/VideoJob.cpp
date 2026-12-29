#include "VideoJob.h"

#include <algorithm>
#include <cstring>

namespace srup_app
{
    double VideoSecondsLeft(VideoJobProgress const& p)
    {
        if (p.framesPerSecond <= 0 || p.framesTotal <= 0) return -1;
        return double(std::max<int64_t>(0, p.framesTotal - p.framesDone)) / p.framesPerSecond;
    }

    std::wstring VideoJobFileFor(std::wstring const& output) { return output + L".srjob"; }

    FrameFunctionModel ModelOfFrameFunction(std::string const& identity)
    {
        FrameFunctionModel m;
        if (identity.rfind("F0", 0) != 0) return m;
        static constexpr char kCreativity[] = "Creativity ";
        if (size_t const c = identity.find(kCreativity); c != std::string::npos)
        {
            size_t i = c + sizeof kCreativity - 1;
            int32_t v = 0;
            bool any = false;
            for (; i < identity.size() && identity[i] >= '0' && identity[i] <= '9'; ++i, any = true) v = v * 10 + (identity[i] - '0');
            if (any) m.creativity = v;
        }
        static constexpr char kTransformer[] = "transformer ";
        size_t const at = identity.find(kTransformer);
        if (at == std::string::npos) return m;
        size_t const from = at + sizeof kTransformer - 1;
        size_t const end = identity.find_first_of(",; ", from);
        m.fingerprint = identity.substr(from, end == std::string::npos ? std::string::npos : end - from);
        m.vaePrecision = "bf16";
        m.ownTones = identity.find(", even tones") == std::string::npos;
        static constexpr char kVae[] = "vae ";
        if (size_t const v = identity.find(kVae, from); v != std::string::npos)
        {
            // "vae sha256:...; " or "vae sha256:... (fp16 VAE); "
            size_t const close = identity.find_first_of(";,", v);
            size_t const open = identity.find(" (", v);
            static constexpr char kVaeTail[] = " VAE)";
            if (open != std::string::npos && (close == std::string::npos || open < close))
                if (size_t const tail = identity.find(kVaeTail, open); tail != std::string::npos && (close == std::string::npos || tail < close))
                    m.vaePrecision = identity.substr(open + 2, tail - (open + 2));
        }
        static constexpr char kWith[] = "F0 with ";
        size_t const colon = identity.find(": ");
        if (identity.rfind(kWith, 0) == 0 && colon != std::string::npos && colon < at)
            m.headline = identity.substr(sizeof kWith - 1, colon - (sizeof kWith - 1));
        return m;
    }

    std::string SpeedKeyOf(std::string const& identity)
    {
        FrameFunctionModel const m = ModelOfFrameFunction(identity);
        return m.Known() ? m.fingerprint : std::string("stand-in");
    }

    std::wstring VideoPartialPathFor(std::wstring const& output)
    {
        size_t const slash = output.find_last_of(L"\\/");
        size_t const dot = output.find_last_of(L'.');
        if (dot == std::wstring::npos || (slash != std::wstring::npos && dot < slash)) return output + L".partial";
        return output.substr(0, dot) + L".partial" + output.substr(dot);
    }

    char const* VideoModeName(VideoMode mode)
    {
        switch (mode)
        {
        case VideoMode::Hd: return "hd";
        case VideoMode::FullHd: return "fullhd";
        case VideoMode::X2: return "2x";
        case VideoMode::X4: return "4x";
        }
        return "fullhd";
    }

    bool ParseVideoMode(std::string const& name, VideoMode& out)
    {
        for (VideoMode m : {VideoMode::Hd, VideoMode::FullHd, VideoMode::X2, VideoMode::X4})
            if (name == VideoModeName(m))
            {
                out = m;
                return true;
            }
        return false;
    }
}

namespace srup_app
{
    void TurnPixels(uint8_t const* src, int32_t width, int32_t height, size_t srcStride, int32_t bytesPerPixel, int32_t rotation,
                    uint8_t* dst, size_t dstStride)
    {
        size_t const bpp = size_t(bytesPerPixel);
        if (rotation != 90 && rotation != 180 && rotation != 270)
        {
            for (int32_t y = 0; y < height; ++y) std::memcpy(dst + size_t(y) * dstStride, src + size_t(y) * srcStride, size_t(width) * bpp);
            return;
        }
        int32_t const outW = QuarterTurn(rotation) ? height : width;
        int32_t const outH = QuarterTurn(rotation) ? width : height;
        for (int32_t y = 0; y < outH; ++y)
        {
            uint8_t* o = dst + size_t(y) * dstStride;
            for (int32_t x = 0; x < outW; ++x, o += bpp)
            {
                // The stored pixel shown at (x, y) after the clockwise turn.
                int32_t sx, sy;
                if (rotation == 90) sx = y, sy = height - 1 - x;
                else if (rotation == 270) sx = width - 1 - y, sy = x;
                else sx = width - 1 - x, sy = height - 1 - y;
                std::memcpy(o, src + size_t(sy) * srcStride + size_t(sx) * bpp, bpp);
            }
        }
    }
}
