// What computes the pictures: the engine (engine_backend.cpp) or a stand-in without a GPU (fake_backend.cpp).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "cancel.h"
#include "wire_json.h"
#include "wire_parts.h"

namespace srup {

// How an operation ended: a code of PROTOCOL.md, or kCancelled, which is never sent.
struct Status {
    std::string code, message;
    bool ok() const { return code.empty(); }
};
inline constexpr const char* kCancelled = "cancelled";

// The settings of `load`, valid names all.
struct LoadSettings {
    std::string model, vae, vae_precision, int8_path;
    bool operator==(const LoadSettings&) const = default;
};

// The settings of `picture`, all within their ranges.
struct PictureSettings {
    int width = 0, height = 0;
    std::string sha256;
    int scale = 0, creativity = 0;
    double timestep = 0, overlap = 0;
    std::string attention;
    bool exact_input = false;
    int64_t seed = 0;
    std::string tiling;
    bool tile_pipeline = false;
    int low_bits = 0;
    wire::Codec codec = wire::Codec::Raw;
    int quality = 0;  // with Jpeg, else 0
    bool operator==(const PictureSettings&) const = default;
};

// A computed picture, not yet blended.
class Rendered {
public:
    virtual ~Rendered() = default;
    // A rectangle of the result as interleaved float32 RGB, without padding. One call at a time.
    virtual Status blend(const wire::PartRect& r, float* rgb, Cancel& cancel) = 0;
    wire::Json binding;
};

using LoadProgress = std::function<void(const char* stage, const std::string& file, uint64_t done, uint64_t total)>;

// load, run and unload are called from one thread; check from another, at any time.
class Backend {
public:
    virtual ~Backend() = default;
    virtual wire::Json gpu() = 0;  // `welcome.gpu`
    // Whether the settings can be computed at all, and in how many tiles.
    virtual Status check(const PictureSettings& s, int* tiles) = 0;
    // Frees the model held before, then loads. An error leaves nothing loaded.
    virtual Status load(const LoadSettings& s, Cancel& cancel, const LoadProgress& progress, wire::Json* binding) = 0;
    virtual void unload(bool device_lost) = 0;
    // on_tile: called with the number of finished tiles
    virtual Status run(const PictureSettings& s, std::shared_ptr<const uint8_t[]> rgb, Cancel& cancel,
                       const std::function<void(int)>& on_tile, std::unique_ptr<Rendered>* out) = 0;
};

std::unique_ptr<Backend> make_fake_backend(int tile_ms);
std::unique_ptr<Backend> make_engine_backend(const std::string& models_dir, int device);

}  // namespace srup
