// Identification of transformer and VAE checkpoints by tensor names and shapes.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "safetensors.h"

namespace srup {

enum class FileKind { Transformer, Vae, Unknown };
enum class Precision { BF16, Int8ConvRot };
enum class VaeLayout { BFL, Diffusers, Taef1 };  // Taef1: the tiny autoencoder (taef1.h)

struct TransformerInfo {
    char generation = '?';  // 'A' = art0123 repack (modulation linears), 'B' = official (modulation tables)
    Precision precision = Precision::BF16;
    // Kandinsky ImageSR 2.0 Flash: per-block widths, a fused qkv linear, the bridge before block kFlashBridgeBlock,
    // a float32 residual and 31 x 31 neighbourhood attention
    bool flash = false;
    int blocks = 0;
    int model_dim = 0;
    int ff_dim = 0;   // the widest block's
    int time_dim = 0;
    int heads = 0;    // the widest block's
    std::vector<int> block_heads, block_ff;  // per block (equal in every block of the 4B model)
    int head_dim = 0;
    int in_channels = 0;  // latent channels
    int convrot_group = 0;
    std::vector<float> timesteps;
    std::string timestep_source;
    std::vector<int> scales;  // upscale factors whose nine creativity timesteps are all present
};

struct VaeInfo {
    VaeLayout layout = VaeLayout::Diffusers;
    DType dtype = DType::Unknown;
    int latent_channels = 0;
};

struct ModelInfo {
    FileKind kind = FileKind::Unknown;
    TransformerInfo transformer;
    VaeInfo vae;
    std::string reason;  // why a file was not recognised
};

constexpr int kFlashBridgeBlock = 35;  // the bridge is added to the residual before this block
constexpr int kFlashWindow = 31;       // neighbourhood attention window (tokens per side)

// Creativity presets (0..8) per upscale factor, as in the reference pipeline.
const std::vector<float>& creativity_timesteps(int scale);
// The same for a blurred print that was drawn anew (srup_job_settings.gentle). The first is where skin gets the texture that it has in a
// photo of that size, measured on portraits; the presets of the reference draw two to three times as much, over what was drawn already.
const std::vector<float>& gentle_timesteps(int scale);

ModelInfo identify(const SafeTensors& st);
// Throws with a readable message unless the file is a usable transformer / VAE.
TransformerInfo require_transformer(const SafeTensors& st);
VaeInfo require_vae(const SafeTensors& st);

std::string describe(const ModelInfo& info);

}  // namespace srup
