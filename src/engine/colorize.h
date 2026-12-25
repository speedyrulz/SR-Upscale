// Automatic colourisation of black-and-white photographs: a learned colouriser (the DDColor large architecture:
// ConvNeXt-L encoder, U-Net pixel decoder and a multi-scale colour decoder with 100 queries) judges the whole
// picture once, from its lightness squashed to S x S (512 by default), and predicts the CIELAB a*b* chroma at S x S.
// The chroma is then resized to any output size and put with the output's own lightness, so detail and tone never
// change and the same prediction serves the source, the upscaled result or any patch of it. The network runs on a
// CUDA device in BF16 with float32 accumulation; applying the chroma is plain arithmetic on the CPU.
//
// Model file: safetensors, kind "colorize" format 1 (tests/colorize/export.py writes it from a PyTorch state dict;
// tests/colorize/reference.py is the reference this code is checked against). docs/COLORIZE.md has the design.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace srup {

struct RestoreCurve;

constexpr int kColorizeInput = 512;     // the network input DDColor was trained and is run at
constexpr int kColorizeMaxInput = 1024;
constexpr float kColorizeTone = 0.5f;
constexpr int kColorizeLocalMin = 16;  // largest input side accepted (memory grows with its square)

class Colorizer {
public:
    // Reads the file and uploads the weights to `device` (selected by the caller). Throws on a file that is not a
    // colouriser of this architecture.
    Colorizer(const std::filesystem::path& path, int device);
    ~Colorizer();
    Colorizer(const Colorizer&) = delete;
    Colorizer& operator=(const Colorizer&) = delete;

    const std::string& id() const { return id_; }
    const std::string& name() const { return name_; }
    const std::string& description() const { return description_; }
    int device() const { return device_; }

    // The a*b* chroma (planar float32, a* plane then b* plane, size x size each) for an 8-bit RGB picture
    // (interleaved, stride 3 * width; only its lightness is used). size: a multiple of 32 from 64 to
    // kColorizeMaxInput. If timings is given it receives the milliseconds of the input preparation, the encoder,
    // the pixel decoder and the colour decoder (with a device synchronisation after each; slightly slower).
    // tone (0..1): how far the input's lightness moves towards the target tone distribution before the network sees
    // it (0: as it is; kColorizeTone, half way, is the default); the chroma still goes on the picture's own L*.
    // local (only for a model with local_pass(); pictures at least kColorizeLocalMin each way): the hinted local
    // pass after the global one, 10 network runs; ab then holds width x height per plane (chroma_size).
    // max_batch: the local pass's tiles per network run at most (1..9; chosen from free dedicated memory: 9, 3 or 1).
    void predict(const uint8_t* rgb, int width, int height, int size, float tone, bool local, float* ab,
                 float* timings = nullptr, int max_batch = 9);
    // What the last predict() did.
    struct LastRun {
        bool local = false;     // the local pass ran
        int batch = 0;          // its tiles per network run
        bool fallback = false;  // the local pass was asked for but did not fit: the global pass, resized
        size_t free_before = 0; // dedicated memory free before it (cudaMemGetInfo)
        size_t free_low = 0;    // ... with the local pass's working memory allocated and written (0: not measured)
        size_t working = 0;     // the colouriser's scratch on the card at most (weights not included)
    };
    const LastRun& last() const { return last_; }
    // whether the file says the model was trained for the local pass (metadata local_pass = "1")
    bool local_pass() const;
    // the chroma predict() gives: size x size, or with the local pass the picture's own size
    static void chroma_size(int width, int height, int size, bool local, int* out_width, int* out_height);

    // For tests: when set, each prediction also stores some intermediate features there (float32, NHWC rows):
    // input_L (the input's L*, S x S, after the tone matching), enc_norm3 (the encoder's last hooked norm), dec_out0..2
    // (the U-Net blocks' outputs), color_embed.
    void set_feature_dump(std::map<std::string, std::vector<float>>* dump) { dump_ = dump; }
    // For tests: when set, each prediction adds the device time of each step there (milliseconds, by step name).
    void set_fine_timing(std::map<std::string, double>* fine) { fine_ = fine; }

    // Device memory the weights hold, and the scratch of the last prediction.
    size_t weight_bytes() const;
    size_t scratch_bytes() const;
    // whether the last prediction ran as the captured CUDA graph (tests)
    bool used_graph() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    std::map<std::string, std::vector<float>>* dump_ = nullptr;
    std::map<std::string, double>* fine_ = nullptr;
    std::string id_, name_, description_;
    int device_ = 0;
    bool local_pass_ = false;
    LastRun last_;
    long long noted_ = 0;  // bytes counted with add_other_bytes
    int trim_id_ = 0;      // register_trim
    void note_held();
};

// Puts the chroma (planar a*b*, ab_width x ab_height) on interleaved float RGB (sRGB, 0..1) in place: each pixel
// keeps its own CIELAB lightness and takes the chroma resized bilinearly (half-pixel centres, edges clamped, as
// PyTorch's bilinear interpolation without corner alignment) times `strength`. curve (adapter_fields.h), when given: the
// lightness goes through it first. The buffer holds the rectangle at
// (x0, y0) of a picture full_width x full_height, so patches give the same pixels as the whole. Several CPU threads.
void colorize_apply(const float* ab, int ab_width, int ab_height, float strength, float* rgb, int width, int height,
                    int x0, int y0, int full_width, int full_height, const RestoreCurve* curve = nullptr);

}  // namespace srup
