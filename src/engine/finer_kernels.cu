// The steps of Ultra's matching on the card (finer_kernels.h; their arithmetic: finer_math.h).
#include "finer_kernels.h"

#include "common.h"

namespace srup::finer_steps {
namespace {

constexpr int kAcross = 32, kDown = 8;  // threads of a block

template <typename Step>
__global__ void every(Step step, int w, int h) {
    const int x = static_cast<int>(blockIdx.x) * kAcross + static_cast<int>(threadIdx.x), y = static_cast<int>(blockIdx.y) * kDown + static_cast<int>(threadIdx.y);
    if (x < w && y < h) step(x, y);
}

template <typename Step>
void launch(const Step& step, int w, int h, cudaStream_t stream) {
    if (w < 1 || h < 1) return;
    const dim3 grid(static_cast<unsigned>((w + kAcross - 1) / kAcross), static_cast<unsigned>((h + kDown - 1) / kDown)), block(kAcross, kDown);
    every<Step><<<grid, block, 0, stream>>>(step, w, h);
    SRUP_CHECK_LAUNCH();
}

constexpr int kThreads = 64;

// A block for each ring of each square. The value is found bit by bit, by how many lie below.
__global__ void quantile(const float* values, const int* list, const int* starts, const int* rank, const float* part, float* out) {
    __shared__ uint32_t v[kMostInRing];
    __shared__ uint32_t many, next;
    const int r = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x), n = starts[r + 1] - starts[r];
    const float* square = values + static_cast<size_t>(blockIdx.y) * kSide * kHalf;
    for (int i = t; i < n; i += kThreads) v[i] = bits_of(square[list[starts[r] + i]]);
    const uint32_t k = static_cast<uint32_t>(rank[r]);
    uint32_t found = 0;
    const auto count = [&](uint32_t limit) {
        if (t == 0) many = 0;
        __syncthreads();
        uint32_t mine = 0;
        for (int i = t; i < n; i += kThreads) mine += v[i] < limit;
        atomicAdd(&many, mine);
        __syncthreads();
        const uint32_t all = many;
        __syncthreads();
        return all;
    };
    __syncthreads();
    for (int bit = 30; bit >= 0; --bit) {
        const uint32_t more = found | (1u << bit);
        if (count(more) <= k) found = more;
    }
    uint32_t high = found;
    if (static_cast<int>(k) + 1 < n && count(found + 1) <= k + 1) {
        if (t == 0) next = 0xffffffffu;
        __syncthreads();
        uint32_t mine = 0xffffffffu;
        for (int i = t; i < n; i += kThreads)
            if (v[i] > found && v[i] < mine) mine = v[i];
        atomicMin(&next, mine);
        __syncthreads();
        high = next;
    }
    if (t == 0) out[static_cast<size_t>(blockIdx.y) * kRings + r] = between(from_bits(found), from_bits(high), part[r]);
}

}  // namespace

#define FINER_DEFINE(...) \
    void run(const __VA_ARGS__& step, int w, int h, cudaStream_t stream) { launch(step, w, h, stream); }
FINER_STEPS(FINER_DEFINE)
#undef FINER_DEFINE

void ring_quantiles(const float* values, const int* list, const int* starts, const int* rank, const float* part, float* out, int squares, cudaStream_t stream) {
    quantile<<<dim3(kRings, static_cast<unsigned>(squares)), kThreads, 0, stream>>>(values, list, starts, rank, part, out);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup::finer_steps
