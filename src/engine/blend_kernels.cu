// The steps of the joining of tiles on the card (blend_kernels.h; their arithmetic: blend_math.h).
#include "blend_kernels.h"

#include "common.h"

namespace srup::join {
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

}  // namespace

#define JOIN_DEFINE(Step) \
    void run(const Step& step, int w, int h, cudaStream_t stream) { launch(step, w, h, stream); }
JOIN_STEPS(JOIN_DEFINE)
#undef JOIN_DEFINE

}  // namespace srup::join
