#include "VideoTypes.h"

#ifdef _WIN32
#include <malloc.h>
#endif

#include <cstdlib>
#include <cstring>
#include <new>

namespace srup_video
{
    namespace
    {
        constexpr size_t kAlign = 64;

        size_t AlignUp(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

#ifdef _WIN32
        void* AlignedAlloc(size_t n) { return _aligned_malloc(n, kAlign); }
        void AlignedFree(void* p) { _aligned_free(p); }
#else
        void* AlignedAlloc(size_t n) { return std::aligned_alloc(kAlign, AlignUp(n)); }
        void AlignedFree(void* p) { std::free(p); }
#endif

        struct PlaneShape
        {
            size_t rowBytes = 0;
            int32_t rows = 0;
        };

        // Bytes per row and rows of each plane; unused planes have 0 rows.
        void Shapes(int32_t w, int32_t h, PixelFormat f, PlaneShape (&p)[3])
        {
            size_t const cw = size_t((w + 1) / 2);
            int32_t const ch = (h + 1) / 2;
            switch (f)
            {
            case PixelFormat::Rgb24: p[0] = {size_t(w) * 3, h}; break;
            case PixelFormat::Bgra32: p[0] = {size_t(w) * 4, h}; break;
            case PixelFormat::Yuv420p: p[0] = {size_t(w), h}; p[1] = {cw, ch}; p[2] = {cw, ch}; break;
            case PixelFormat::Yuv420p10: p[0] = {size_t(w) * 2, h}; p[1] = {cw * 2, ch}; p[2] = {cw * 2, ch}; break;
            case PixelFormat::Nv12: p[0] = {size_t(w), h}; p[1] = {cw * 2, ch}; break;
            case PixelFormat::P010: p[0] = {size_t(w) * 2, h}; p[1] = {cw * 4, ch}; break;
            case PixelFormat::None: break;
            }
        }
    }

    void Frame::Allocate(int32_t w, int32_t h, PixelFormat f)
    {
        PlaneShape p[3];
        Shapes(w, h, f, p);
        size_t offsets[3]{};
        size_t total = 0;
        for (int i = 0; i < 3; ++i)
        {
            offsets[i] = total;
            total += AlignUp(p[i].rowBytes) * size_t(p[i].rows);
        }
        width = w;
        height = h;
        format = f;
        data = {};
        stride = {};
        if (total == 0)
        {
            storage.reset();
            return;
        }
        auto* mem = static_cast<uint8_t*>(AlignedAlloc(total));
        if (!mem) throw std::bad_alloc();
        std::memset(mem, 0, total);
        storage = std::shared_ptr<uint8_t>(mem, [](uint8_t* q) { AlignedFree(q); });
        for (int i = 0; i < 3; ++i)
        {
            if (p[i].rows == 0) continue;
            data[i] = mem + offsets[i];
            stride[i] = ptrdiff_t(AlignUp(p[i].rowBytes));
        }
    }

    Frame Frame::Clone() const
    {
        Frame c = *this;
        if (Empty()) return c;
        c.Allocate(width, height, format);
        PlaneShape p[3];
        Shapes(width, height, format, p);
        for (int i = 0; i < 3; ++i)
            for (int32_t y = 0; y < p[i].rows; ++y)
                std::memcpy(c.data[i] + y * c.stride[i], data[i] + y * stride[i], p[i].rowBytes);
        return c;
    }

    char const* CodeName(Code c)
    {
        switch (c)
        {
        case Code::Ok: return "ok";
        case Code::EndOfStream: return "end of stream";
        case Code::NotYet: return "no more data yet";
        case Code::Paused: return "paused";
        case Code::Stopped: return "stopped";
        case Code::Cancelled: return "cancelled";
        case Code::InvalidArgument: return "invalid argument";
        case Code::NotFound: return "not found";
        case Code::Unsupported: return "unsupported";
        case Code::FfmpegMissing: return "FFmpeg missing";
        case Code::EncoderMissing: return "encoder missing";
        case Code::FrameSizeUnsupported: return "frame size not supported by the encoder";
        case Code::Io: return "read or write failed";
        case Code::DiskFull: return "disk full";
        case Code::Decode: return "decode error";
        case Code::Encode: return "encode error";
        case Code::Mux: return "container error";
        case Code::Engine: return "frame function error";
        case Code::SourceChanged: return "source changed";
        case Code::CannotResume: return "cannot resume";
        case Code::Internal: return "internal error";
        }
        return "unknown";
    }
}
