// The stand-in for the engine (serve --fake): no GPU, no model files. The result is the picture enlarged by repeating
// its pixels, with v = (byte + 0.25) / 255.
#include <chrono>

#include "backend.h"

namespace srup {

namespace {

constexpr int kTile = 1024;  // output pixels; for the count only

wire::Json fake_binding(const LoadSettings& s) {
    wire::Json t = wire::Json::object(), v = wire::Json::object(), b = wire::Json::object();
    const std::string none = "sha256:" + std::string(64, '0');
    t.set("name", s.model + ".fake"), t.set("fingerprint", none), t.set("bytes", 0);
    t.set("generation", "B"), t.set("variant", s.model == "flash-int8" ? "Flash" : "4B");
    t.set("precision", s.model == "bf16" ? "bf16" : "int8-convrot");
    v.set("name", s.vae + ".fake"), v.set("fingerprint", none), v.set("bytes", 0);
    v.set("layout", s.vae == "taef1" ? "taef1" : "diffusers"), v.set("precision", s.vae_precision);
    b.set("engine", "fake"), b.set("transformer", std::move(t)), b.set("vae", std::move(v));
    b.set("int8_path", s.model == "bf16" ? "none" : s.int8_path == "dequant" ? "dequant" : "fused");
    b.set("timestep", wire::Json()), b.set("attention", wire::Json());
    return b;
}

class FakeRendered : public Rendered {
public:
    FakeRendered(const PictureSettings& s, std::shared_ptr<const uint8_t[]> rgb) : s_(s), rgb_(std::move(rgb)) {}

    Status blend(const wire::PartRect& r, float* out, Cancel& cancel) override {
        for (int y = r.y; y < r.y + r.h; ++y) {
            if (cancel.requested()) return {kCancelled, ""};
            const uint8_t* row = rgb_.get() + static_cast<size_t>(y / s_.scale) * static_cast<size_t>(s_.width) * 3;
            for (int x = r.x; x < r.x + r.w; ++x)
                for (int c = 0; c < 3; ++c) *out++ = (static_cast<float>(row[x / s_.scale * 3 + c]) + 0.25f) / 255.0f;
        }
        return {};
    }

private:
    PictureSettings s_;
    std::shared_ptr<const uint8_t[]> rgb_;
};

class FakeBackend : public Backend {
public:
    explicit FakeBackend(int tile_ms) : tile_(tile_ms) {}

    wire::Json gpu() override { return {}; }

    Status check(const PictureSettings& s, int* tiles) override {
        *tiles = ((s.width * s.scale - 1) / kTile + 1) * ((s.height * s.scale - 1) / kTile + 1);
        return {};
    }

    Status load(const LoadSettings& s, Cancel& cancel, const LoadProgress& progress, wire::Json* binding) override {
        for (uint64_t i = 0; i < 4; ++i) {
            progress("load", s.model + ".fake", i, 4);
            if (cancel.wait(tile_)) return {kCancelled, ""};
        }
        *binding = binding_ = fake_binding(s);
        return {};
    }

    void unload(bool) override {}

    Status run(const PictureSettings& s, std::shared_ptr<const uint8_t[]> rgb, Cancel& cancel,
               const std::function<void(int)>& on_tile, std::unique_ptr<Rendered>* out) override {
        int tiles = 0;
        check(s, &tiles);
        for (int i = 1; i <= tiles; ++i) {
            if (cancel.wait(tile_)) return {kCancelled, ""};
            on_tile(i);
        }
        *out = std::make_unique<FakeRendered>(s, std::move(rgb));
        (*out)->binding = binding_;
        (*out)->binding.set("timestep", s.timestep);
        (*out)->binding.set("attention", s.attention == "default" ? "flash2" : s.attention);
        return {};
    }

private:
    std::chrono::milliseconds tile_;
    wire::Json binding_;
};

}  // namespace

std::unique_ptr<Backend> make_fake_backend(int tile_ms) { return std::make_unique<FakeBackend>(tile_ms); }

}  // namespace srup
