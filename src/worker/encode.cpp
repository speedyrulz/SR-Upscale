#include "encode.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#include "parallel.h"

namespace srup {

Status encode_result(Rendered& r, const PictureSettings& s, Cancel& cancel, const std::function<void()>& on_part,
                     Result* out) {
    // each thread holds up to 17 bytes for a pixel of its part (71 MB), and the WebP encoder's memory
    constexpr int kMaxThreads = 16;
    const wire::PartGrid grid{s.width * s.scale, s.height * s.scale};
    const int threads = std::min(kMaxThreads, static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    out->width = grid.width, out->height = grid.height, out->low_bits = s.low_bits;
    out->binding = r.binding;
    out->parts.assign(static_cast<size_t>(grid.count()), {});

    std::mutex m;  // held for the blend (it has threads of its own) and for `failed`
    Status failed;
    parallel_strided(grid.count(), threads, [&](int i) {
        const wire::PartRect rect = grid.rect(i);
        const size_t samples = 3 * rect.pixels();
        auto values = std::make_unique_for_overwrite<float[]>(samples);
        {
            std::lock_guard lk(m);
            if (failed.ok() && cancel.requested()) failed = {kCancelled, ""};
            if (failed.ok()) failed = r.blend(rect, values.get(), cancel);
            if (!failed.ok()) return;
        }
        ResultPart& p = out->parts[static_cast<size_t>(i)];
        const size_t low = wire::low_bytes(samples, s.low_bits);
        std::vector<uint8_t> hi(samples), lo(low);
        wire::to_fixed(values.get(), samples, s.low_bits, hi.data(), lo.data());
        values.reset();
        p.codec = s.codec;
        if (s.codec == wire::Codec::Webp) {
            std::optional<std::vector<uint8_t>> w = wire::encode_webp(hi.data(), rect.w, rect.h);
            if (!w) throw std::bad_alloc();  // nothing else can go wrong with a picture of this size
            hi = std::move(*w);
        }
        if (s.codec == wire::Codec::Jpeg) {
            std::optional<std::vector<uint8_t>> j = wire::encode_jpeg(hi.data(), rect.w, rect.h, s.quality);
            if (!j) throw std::bad_alloc();  // as above
            hi = std::move(*j);
        }
        p.hi_bytes = hi.size();
        p.data = std::move(hi);
        p.data.insert(p.data.end(), lo.begin(), lo.end());
        p.data.shrink_to_fit();
        p.sha256 = wire::sha256_hex(p.data.data(), p.data.size());
        on_part();
    });
    if (failed.ok() && cancel.requested()) failed = {kCancelled, ""};
    for (const ResultPart& p : out->parts) out->bytes += p.data.size();
    return failed;
}

}  // namespace srup
