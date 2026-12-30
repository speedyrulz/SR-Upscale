// The estimates of the graphics memory, against what the engine asks for. No GPU needed.
#include <algorithm>
#include <cstdint>

#include "api_memory.h"
#include "test.h"

using namespace srup;

namespace {

constexpr uint64_t kMiB = 1ull << 20;

// What the official VAE and the transformer lease beside each other with the tile pipeline, for tiles of w x h output
// pixels: the estimate without the two tiles' buffers (float32 picture, 16-channel latents, BF16 result) and the 8 MiB
// of the group norms.
uint64_t leases(bool fused, srup_attention attention, int w, int h) {
    const uint64_t P = uint64_t(kMaxTileOut) * kMaxTileOut;
    const uint64_t buffers = 3 * P * 4 + 16 * (P / 64) * (2 + 4 + 4 + 4) + 3 * P * 2;
    return scratch_device_bytes(fused, attention, false, w, h, true) - 2 * buffers - 8 * kMiB;
}

}  // namespace

TEST(memory_estimate_of_the_vae_holds_no_workspace_beside_its_weights) {
    // the weights with the upsampling kernels, 167.9 MiB; the attention's 64 MiB of workspace are in the shared memory
    CHECK(vae_device_bytes(false) >= 168 * kMiB);
    CHECK(vae_device_bytes(false) < 180 * kMiB);
}

TEST(memory_estimate_has_the_vaes_workspace_in_small_tiles) {
    // Vae::encode's plan of the shared memory: 64.5 MiB for 64 x 64 pixels and 66.0 for 128 x 128, nearly all of it the
    // attention's workspace. Larger tiles have their peak elsewhere.
    CHECK(leases(false, SRUP_ATTENTION_MEA, 64, 64) >= uint64_t(64.5 * kMiB));
    CHECK(leases(false, SRUP_ATTENTION_MEA, 128, 128) >= 66 * kMiB);
}

TEST(memory_estimate_has_the_feed_forward_in_the_attentions_memory) {
    // Transformer::predict for tiles of 1152 x 1152: L tokens of D values, in BF16
    const uint64_t L = 72 * 72, D = 2560, F = 10240, heads = 20;
    const uint64_t vae = 1056 * kMiB * 81 / 64;                   // the VAE's lease: by the area, 1056 MiB at 1024 px
    const uint64_t tokens = 2 * L * 64 * 2;                       // in and out
    const uint64_t states = 2 * L * D * 2;                        // x and h
    const uint64_t shared = std::max(4 * L * D * 2, L * F * 2);   // queries, keys, values and result, or feed-forward
    const uint64_t flash = L * D * 4;                             // Flash's float32 residual
    const uint64_t int8 = L * F + L * 4;                          // the fused INT8 kernels' input and its scales
    const uint64_t want = vae + tokens + states + shared + flash;
    const uint64_t bf16 = leases(false, SRUP_ATTENTION_MEA, 1152, 1152);
    CHECK(bf16 >= want && bf16 < want + kMiB);
    const uint64_t fused = leases(true, SRUP_ATTENTION_FLASH2, 1152, 1152);
    CHECK(fused >= want + int8 + heads * L * 4 && fused < want + int8 + heads * L * 4 + kMiB);
}
