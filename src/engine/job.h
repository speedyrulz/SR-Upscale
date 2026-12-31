// A job of the C interface: one image with one set of pixel-affecting settings, its tile grid and its tile cache
// (host memory only), and the CPU blend of cached tiles. In place of tiles it can hold the whole result, computed on
// another machine (srup_job_import_layer).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "color_hold.h"
#include "common.h"
#include "finer.h"
#include "hint_hold.h"
#include "match_tile.h"
#include "merge_tile.h"
#include "srup.h"
#include "tile_tones.h"
#include "tiling.h"
#include "whole_parts.h"

namespace srup {

class JoinCard;  // blend_card.h
class JoinProcessor;

// The model a job's tiles were computed with: set by the first tile or the imported layer, checked by every later run.
struct ModelBinding {
    bool bound = false;
    std::string transformer_fp, vae_fp;
    int int8_path = 0;  // resolved: 1 fused, 2 dequant, 0 BF16 file
    srup_file_info transformer{}, vae{};
    std::string transformer_name, vae_name;  // file names, no folders
    float timestep = 0;
    std::string attention;                   // resolved backend name
    srup_vae_precision vae_precision = SRUP_VAE_FP16;  // the VAE's: the stored tiles hold BF16 or FP16 values
    std::string engine_version;              // of the engine that computed an imported layer; empty: this one
    // the adapter the tiles ran with; empty: none
    std::string upscale_adapter, upscale_adapter_name, upscale_adapter_sha256, upscale_recipe;
    int upscale_recipe_version = 0;
};

// Whether tiles of both may be in one job (api_tile.cpp).
bool same_model(const ModelBinding& a, const ModelBinding& b);

// The stored pixels of a tile: the job's and every SharedTile's of it.
using TilePixels = std::shared_ptr<const uint16_t[]>;

// A finished tile outside its job, for another one that would compute the same (api_tile.cpp).
struct AreaParts;

struct SharedTile {
    std::string key;         // Job::tile_key
    ModelBinding made_with;  // the rest of what makes a tile: the model and what goes with it
    TilePixels pixels;
    std::shared_ptr<const PartDrift> drift;  // of one that was taken for another: how far it is from what its own job would make (whole_parts.h)
    std::shared_ptr<const TileTones> tones;  // of a tile that a mask reaches into: they take the job before it
};

// What a tile of the picture needs of a mask of the whole (srup_job_keep_outside); its values; and whether there is anything in it.
MaskPart mask_part(const Grid& g, const Rect& out, int mask_w, int mask_h);
std::vector<float> cut_mask(const std::vector<float>& mask, const MaskPart& p);
bool mask_touches(const std::vector<float>& mask, const MaskPart& p);

class Job {
public:
    Job(const uint8_t* rgb, int W, int H, const srup_job_settings& s);

    // srup_job_create_finer.
    Job(std::shared_ptr<const RgbImage> from, int W, int H, int shrink, const srup_job_settings& s);

    const Grid& grid() const { return grid_; }
    const FinerPicture* finer() const { return finer_.get(); }
    const Grid& work() const { return finer_ ? finer_->work() : grid_; }  // the tiles as the model has them
    // The model's input for a tile: planar [3, h, w] of its size in work(), 0..1.
    void input_tile(int i, float* out) const;
    // What is stored of a tile that the model made in the size of work(): with finer(), matched and reduced, and with the tile of the job before outside the mask.
    std::unique_ptr<uint16_t[]> finished(int i, std::unique_ptr<uint16_t[]> px, bool f16, bool matched = false) const;
    const srup_job_settings& settings() const { return set_; }
    float timestep() const;  // that its tiles are made with: the settings' own, or that of creativity
    const std::vector<float>& padded() const { return padded_; }  // planar [3, Hp, Wp], v / 255, the picture at (padX, padY); with finer(): empty

    bool has(int i) const;  // also every tile of an imported layer, for which tile() is null
    int done() const { return done_.load(); }
    // The tile's stored pixels (BF16 planar [3, h, w] of its own size, clamp(v, -1, 1); with finer(), its grain after them), or null. Stable once stored.
    const uint16_t* tile(int i) const;
    void store(int i, TilePixels t);
    // The finished result and its model (see srup_job_import_layer), for a job without tiles. The caller holds `running`
    // and has checked b. On an exception (a cancel too) the job is as it was.
    void import_layer(ModelBinding b, const uint16_t* pixels, size_t stride, int low_bits, CancelFlag cancel);
    TilePixels pixels(int i) const;  // tile(i), and it stays; an imported layer has none: SRUP_E_TILES_MISSING

    // srup_job_keep_outside. before(): the job whose tiles stay outside the mask, or null; touched(i): the mask reaches into the tile.
    struct Outside {
        std::shared_ptr<Job> before;
        std::vector<float> mask;
        int w = 0, h = 0;
        std::vector<char> touched;  // per tile
        std::vector<WholePart> parts;  // of a picture that is one tile: what of it is computed; empty: all, but for `from`
        TilePixels from;               // of such a picture: the one it goes on from (go_on), which it is but for these cells
        PartCells apart;
    };
    void keep_outside(std::shared_ptr<Job> before, std::vector<float> mask, int w, int h);
    const Outside* outside() const { return outside_.get(); }
    Job* before() const { return outside_ ? outside_->before.get() : nullptr; }
    void check_before() const;  // of a run, which uses its tiles: SRUP_E_UNSUPPORTED_SETTING when it got an imported layer since
    bool touched(int i) const { return !outside_ || outside_->touched[i]; }
    void mix(int i, uint16_t* px, bool f16) const;  // mix_tile, on the processor
    // Before a run: `earlier` is of the same photo with other things painted on it, and what comes out as in that one, but for a level or two, is taken
    // from there. How many tiles that is; of a picture that is one tile 1, and a run still computes its parts. (whole_parts.h)
    int go_on(const Job& earlier);
    // A picture that is one tile and is computed in parts: as it is without them, and one laid into it, `made` planar and as large as its region.
    std::unique_ptr<uint16_t[]> as_before_parts() const;
    void lay_part(const WholePart& part, const uint16_t* made, bool f16, uint16_t* out) const;
    bool in_parts() const { return outside_ && (outside_->from || !outside_->parts.empty()); }

    // What the tile is made of, as far as the job knows it: a hash of its part of the padded input, its place in the plan and
    // the settings. Equal keys and equal models make equal tiles. The keys of all tiles are made at the first call.
    const std::string& tile_key(int i) const;
    SharedTile share(int i) const;  // SRUP_E_TILES_MISSING: it is not there
    // In place of computing it. SRUP_E_MISMATCH: it is not what the job would compute, and the job stays as it is. Not during a
    // run or a blend.
    void take(int i, const SharedTile& t);

    // Tile pixels of one tile in an output format.
    void tile_pixels(int i, srup_pixel_format fmt, void* dst, size_t stride) const;
    // The blend (see srup_job_blend). way: runs one piece of it with the caller's card (or with the steps of the card on the processor); empty: the
    // processor.
    using JoinWay = std::function<void(const std::function<void(JoinCard&)>& on_card, const std::function<void(JoinProcessor&)>& on_processor)>;
    void blend(const srup_blend_options& o, CancelFlag cancel, const JoinWay& way = {}) const;
    // Holds the broad colour of the blend at the paint's (color_hold.h); nullptr: as the tiles have it. Not during a
    // blend.
    void hold_colors(std::unique_ptr<ColorHold> h) {
        hold_ = std::move(h);
        if (hints_) hints_->forget();  // with Flash the blend that they are measured in depends on it
    }
    // Whether the tiles are given the broad brightness of the picture before they are joined (tile_tones.h): those of the default plan, two or
    // more; of Flash's only those of a photo with its colors held. Not before the job is bound.
    bool evens_tones() const;
    bool evens_tones(int variant) const;  // with a model of it (srup_variant)
    bool holds_colors() const { return hold_ != nullptr; }
    const ColorHold* held() const { return hold_.get(); }
    bool imported() const { return layer() != nullptr; }  // the model layer came from another machine
    // After that, or alone: holds the colors laid on by hand (hint_hold.h); nullptr: no longer. Not during a blend.
    void hold_hints(std::unique_ptr<HintHold> h) { hints_ = std::move(h); }
    bool holds_hints() const { return hints_ != nullptr; }

    // How much of its signal the tiles run with (a LoRA always whole), and with which of its numbers: those for the lightness
    // (AdapterInfo::light). Not changed after the first tile or key.
    float signal_share = 1.0f;
    bool signal_light = false;
    // The photo is drawn anew (api_draw.cpp), with other broad tones on purpose: no wavelet step puts the old ones back at the end of a Flash job.
    bool drawn_anew = false;
    // A part of a photo whose tiles are evened (area_parts.h): so is this, be it one tile only. Not changed after the first tile.
    bool one_evened = false;

    // area_parts.h: what of the touched tiles that are not there yet is computed in areas, with a model of that srup_variant; none: compute the tiles, it
    // is not less. make: with the areas' jobs.
    AreaParts area_parts(int variant, bool make) const;
    std::vector<int> area_needs(const AreaParts& a, int i) const;  // the areas that tile i waits for
    void area_made(AreaParts& a, int k, CancelFlag cancel) const;  // all tiles of that one's job are there
    void store_of_areas(const AreaParts& a, int i);                // and then the tile

    // in-use accounting for the C interface: a run (exclusive) and readers (blend, tile reads)
    std::atomic<bool> running{false};
    std::atomic<int> users{0};
    ModelBinding binding;  // written only by the run, the import or the take of a tile, holding `running`
    mutable std::mutex binding_mutex;

private:
    bool same_plan(const Job& other) const;  // the same tiles, and settings that make the same of them
    std::shared_ptr<const PartDrift> drift(int i) const {
        std::lock_guard lk(tones_m_);
        const auto at = drift_.find(i);
        return at == drift_.end() ? nullptr : at->second;
    }
    void set_drift(int i, std::shared_ptr<const PartDrift> d) {
        std::lock_guard lk(tones_m_);
        drift_[i] = std::move(d);
    }
    SharedTile base(int i) const {
        std::lock_guard lk(tones_m_);
        const auto at = bases_.find(i);
        return at == bases_.end() ? SharedTile{} : at->second;
    }
    std::map<int, SharedTile> bases_;  // of tiles that are not there yet: the job before's, which they are but for the cells of Outside::apart
    std::map<int, std::shared_ptr<const PartDrift>> drift_;  // of the tiles that were taken by go_on
    // The blend of the present tiles over r, one output row at a time: sink(y, rgb, any) with rgb interleaved
    // [3 * r.w] and any[j] = 1 where a present tile covers the pixel (rows in any order, from several threads).
    // texture: at the seams of Tiling::Area it gets its strength back (seam_texture.h), where every tile that takes is there.
    using RowSink = std::function<void(int y, const float* rgb, const uint8_t* any)>;
    // grain: of finer(), in the place of the tiles, the same for r, g and b.
    void blend_rows(const Rect& r, bool partial, bool bicubic, CancelFlag cancel, const RowSink& sink,
                    bool texture = true, bool grain = false) const;
    void need_tiles(const Rect& r) const;  // SRUP_E_TILES_MISSING unless every tile that covers r is there
    // The seams' part of it: the pixels of r, interleaved, of the tiles in `tiles` that are stored.
    void blend_seam(const Rect& r, const std::vector<int>& tiles, const std::vector<const uint16_t*>& stored, bool f16,
                    const std::vector<std::shared_ptr<const TileTones>>& tones, float* rgb) const;
    Rect support(int i) const;  // where the tile weighs something, of the result
    // What is added to the tiles of `which` then, by index; they are there.
    std::vector<std::shared_ptr<const TileTones>> tones(const std::vector<int>& which) const;
    bool tiles_f16() const;  // the stored tiles hold FP16 values (the job is bound to an FP16 VAE)
    // The final blend of a Flash job's model layer (also a partial one with every tile present): the blend, then the
    // wavelet step (wavelet.h).
    void blend_wavelet(const Rect& r, bool partial, CancelFlag cancel, const RowSink& sink, bool texture = true) const;
    struct Layer {
        std::unique_ptr<uint16_t[]> pixels;  // interleaved RGB, outW x outH, read by fixed_value
        int low_bits = 0;
    };
    const Layer* layer() const;  // null without one; stable once there
    void blend_layer(const Layer& l, const srup_blend_options& o, const Rect& r, CancelFlag cancel) const;
    // Rows of the blend, with the wavelet step or without, as `o` wants them. alter(y, rgb, any): applied to each row first, or empty.
    void blend_out(const srup_blend_options& o, const Rect& r, bool wavelet, CancelFlag cancel,
                   const std::function<void(int y, float* rgb, const uint8_t* any)>& alter) const;

    // The same as blend_out on a card, a piece at a time (job_card.cpp).
    struct Joining;
    template <typename Way>
    void join_piece(Way& way, Joining& j, const Rect& piece, int px, uint8_t* out, size_t stride, uint8_t* cov, size_t cov_stride) const;
    void blend_with(const JoinWay& way, const srup_blend_options& o, const Rect& r, bool wavelet, CancelFlag cancel) const;

    void plan_blend();  // the weights and the seams, of grid_

    Grid grid_;
    srup_job_settings set_{};
    std::unique_ptr<const FinerPicture> finer_;
    int band_ = 0;  // the blend's
    std::vector<float> padded_;
    // The blend weight of a tile is the product of two profiles, one along each axis; tiles share them.
    struct Profile {
        std::vector<float> w;
        int lo = 0, hi = 0;  // it is 0 outside [lo, hi)
    };
    struct TileProfiles {
        int x = 0, y = 0;  // indices into profiles_
    };
    std::vector<Profile> profiles_;
    std::vector<TileProfiles> weights_;  // per tile
    std::vector<Rect> seams_;  // Area: where two tiles or more weigh something, and kTextureReach around that; clipped to the result
    std::unique_ptr<ColorHold> hold_;
    std::unique_ptr<HintHold> hints_;
    std::unique_ptr<const Outside> outside_;
    mutable std::shared_mutex m_;
    std::vector<TilePixels> tiles_;
    std::unique_ptr<const Layer> layer_;  // in place of tiles
    mutable std::mutex tones_m_;
    mutable std::vector<std::shared_ptr<const TileTones>> tones_;  // per tile; made when it is first joined
    mutable std::once_flag keys_made_;
    mutable std::vector<std::string> keys_;  // tile_key
    std::atomic<int> done_{0};
};

// The blend window's base values for T = 1024, as the GPU blend kernel computes them.
const float* window_table();
// Checks window_table() against the GPU kernel (test aid); returns the number of differing entries.
int window_table_mismatches();
// The host formula for hann(i, T) against the GPU kernel at length T (test aid): the number of differing entries.
int window_formula_mismatches(int T);

// Writes float32 pixel values in an output format (truncating conversion for 8-bit formats, as the reference).
uint8_t to_u8(float v);

// The value of an imported layer's element: v * 255 with low_bits (0, 4 or 8) bits after the point, in the upper bits of
// v (the rest 0). In the middle of its step, or without low bits at its lower end, and at most 1; to_u8 of it is v >> 8.
float fixed_value(uint16_t v, int low_bits);

}  // namespace srup
