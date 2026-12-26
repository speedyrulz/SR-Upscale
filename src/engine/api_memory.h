// Memory figures for srup_estimate_memory and srup_identify_file: computed from tensor shapes and the engine's
// fixed tile size; the constants were measured on the engine itself (see the API description).
#pragma once

#include <cstddef>
#include <cstdint>

#include "model_info.h"
#include "safetensors.h"
#include "srup.h"
#include "tiling.h"

namespace srup {

// Device bytes of the transformer's weights and tables as the loader allocates them, with its GEMM workspace only
// when the stream-K test kernels are chosen (--gemm cutlass-sk): the default kernels need none.
uint64_t transformer_device_bytes(const TransformerInfo& t, bool fused);
// Device bytes of the VAE's weights (the same for both Flux key layouts), with its GEMM workspace; tiny: TAEF1.
uint64_t vae_device_bytes(bool tiny);
// Shared arena, per-tile buffers and GroupNorm scratch, for tiles of tile_w x tile_h output pixels; tiny: the VAE
// is TAEF1. pipeline: with the tile pipeline (srup_run_options.tile_pipeline): the VAE's and the transformer's
// arenas side by side, and two tiles' buffers. lora: the tiles run with a LoRA adapter beside the 4B model's weights.
uint64_t scratch_device_bytes(bool fused, srup_attention attention, bool tiny, int tile_w = kMaxTileOut,
                              int tile_h = kMaxTileOut, bool pipeline = false, bool lora = false);
// What a plan whose tiles differ in shape takes beyond that: a position table of the transformer for each further shape.
uint64_t shape_device_bytes(const Grid& g);
// The same for a colour run with an adapter (adapter_colorize.h), whose largest pass is w x h pixels: the official VAE
// and the transformer with the adapter beside its weights, the run's own buffers, and an upscale's per-tile buffers,
// which stay. pipeline: the two arenas are apart already (a pipelined upscale left them so).
uint64_t adapter_scratch_bytes(bool fused, int w, int h, bool pipeline = false);
// Device bytes of an adapter's weights as Transformer::set_adapter allocates them.
uint64_t adapter_weight_bytes(const SafeTensors& st);
// The same for a whole picture of W x H input pixels at this scale through the Flash pipeline (flash_pipeline.h):
// the shared arena (the transformer's lease over the whole latent, or the VAE's for a 1024-pixel tile), the
// pipeline's own buffers, GroupNorm scratch and the per-tile buffers the run allocates anyway.
uint64_t whole_device_bytes(const TransformerInfo& t, int W, int H, int scale, bool fused, bool tiny);
// The published Flash model's shape (widths and feed-forward), for estimates made before a model is loaded.
const TransformerInfo& flash_model_shape();
// A whole picture through Flash: within the model's published limits (input sides up to 2048, result sides up to
// 8192)?
bool whole_within_limits(int W, int H, int scale);
// Headroom a whole-picture plan leaves on the card (the choice is by the card's total memory, srup.h): the margin of
// the memory checks, 384 MiB, and 5% of the card (Windows lowers a process's budget by up to about 1 GiB once memory
// near it is written).
uint64_t whole_headroom_bytes(uint64_t device_total);
// CUDA context and loaded kernels (measured); fused: the INT8 kernels are used.
uint64_t runtime_device_bytes(bool fused);
// What a load and a first run allocate outside the engine's allocator, once the context exists (measured).
uint64_t load_extra_bytes(bool fused);
uint64_t run_extra_bytes(bool fused);
// The margin srup_engine_load and srup_engine_run keep free in dedicated memory (see srup.h).
uint64_t device_margin_bytes();
// A job's input copy and its full tile cache.
uint64_t job_host_bytes(const Grid& g);
// RTX 30 or newer: compute capability 8.6 or higher.
bool device_supported(int major, int minor);

}  // namespace srup
