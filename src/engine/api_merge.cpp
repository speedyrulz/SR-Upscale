// C interface: a result that changes only where a mask says so (srup.h, srup_job_keep_outside), and the job's part of it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "api_internal.h"
#include "api_objects.h"
#include "area_parts.h"
#include "job.h"
#include "merge_tile.h"
#include "parallel.h"

namespace srup {

// Rounded to the nearest, a tie to the even one, as the card does it; for the values of a tile, -1..1.
uint16_t f32_to_f16(float v) {
    const float a = std::fabs(v);
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    if (a < 0x1p-14f) return static_cast<uint16_t>(sign + std::lrint(a * 0x1p24f));  // (on into the first that is not denormal)
    int e = 0;
    const float m = std::frexp(a, &e);  // 0.5..1
    return static_cast<uint16_t>(sign + ((e + 13) << 10) + std::lrint(m * 2048.0f));  // m's own leading 1 adds 1 to the exponent
}

namespace {

bool same_tile(const Tile& a, const Tile& b) { return a.out.x == b.out.x && a.out.y == b.out.y && a.out.w == b.out.w && a.out.h == b.out.h; }

}  // namespace

MaskPart mask_part(const Grid& g, const Rect& out, int mask_w, int mask_h) {
    // the first and the last of the mask's pixels that a weight between the pixels a and b of an axis is made of
    auto axis = [](int a, int b, int n, int size, int& from, int& count) {
        const double k = static_cast<double>(n) / size;
        from = std::clamp(static_cast<int>(std::floor((a + 0.5) * k - 0.5)) - 1, 0, n - 1);
        count = std::clamp(static_cast<int>(std::floor((b - 0.5) * k - 0.5)) + 2, from, n - 1) + 1 - from;
    };
    MaskPart p;
    p.mask_w = mask_w, p.mask_h = mask_h;
    axis(out.x, out.x + out.w, mask_w, g.outW, p.x, p.w);
    axis(out.y, out.y + out.h, mask_h, g.outH, p.y, p.h);
    p.out_w = g.outW, p.out_h = g.outH;
    p.tile_x = out.x, p.tile_y = out.y, p.tile_w = out.w, p.tile_h = out.h;
    return p;
}

std::vector<float> cut_mask(const std::vector<float>& mask, const MaskPart& p) {
    std::vector<float> v(static_cast<size_t>(p.w) * p.h);
    for (int y = 0; y < p.h; ++y) std::copy_n(mask.data() + static_cast<size_t>(p.y + y) * p.mask_w + p.x, p.w, v.data() + static_cast<size_t>(y) * p.w);
    return v;
}

bool mask_touches(const std::vector<float>& mask, const MaskPart& p) {
    for (int y = p.y; y < p.y + p.h; ++y) {
        const float* row = mask.data() + static_cast<size_t>(y) * p.mask_w + p.x;
        if (std::any_of(row, row + p.w, [](float v) { return v > 0; })) return true;
    }
    return false;
}

bool Job::same_plan(const Job& other) const {
    const Job* const before = &other;
    const Grid &a = grid_, &b = before->grid_;
    bool same = a.tiling == b.tiling && a.W == b.W && a.H == b.H && a.scale == b.scale && a.shrink == b.shrink && a.count() == b.count() && timestep() == before->timestep() &&
                set_.own_tones == before->set_.own_tones && set_.attention == before->set_.attention && set_.exact_input == before->set_.exact_input && set_.seed == before->set_.seed &&
                std::string(set_.upscale_adapter) == before->set_.upscale_adapter && signal_share == before->signal_share && signal_light == before->signal_light;
    for (int i = 0; same && i < a.count(); ++i) same = same_tile(a.tiles[i], b.tiles[i]);
    return same;
}

void Job::keep_outside(std::shared_ptr<Job> before, std::vector<float> mask, int w, int h) {
    if (done() > 0 || outside_) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_keep_outside: the job has tiles or was given another already");
    if (before->imported())
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "srup_job_keep_outside: the job before has an imported layer: there are no single tiles to keep");
    const Grid& a = grid_;
    if (before->outside_ || !same_plan(*before)) throw ApiError(SRUP_E_MISMATCH, "srup_job_keep_outside: the other job has another plan or other settings");
    auto o = std::make_unique<Outside>();
    o->before = std::move(before), o->mask = std::move(mask), o->w = w, o->h = h;
    for (int i = 0; i < a.count(); ++i) o->touched.push_back(mask_touches(o->mask, mask_part(a, a.output_rect(i), w, h)));
    if (a.tiling == Tiling::Whole) o->parts = whole_parts(a, cells_of_mask(a, o->mask, w, h));
    outside_ = std::move(o);
}

void Job::check_before() const {
    if (before() && before()->imported())
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the job before the change has an imported layer: there are no single tiles to keep");
}

void Job::mix(int i, uint16_t* px, bool f16) const {
    const TilePixels was = outside_->before->pixels(i);
    const MaskPart p = mask_part(grid_, grid_.output_rect(i), outside_->w, outside_->h);
    const std::vector<float> mask = cut_mask(outside_->mask, p);
    const size_t n = static_cast<size_t>(p.tile_w) * p.tile_h;
    auto value = [f16](uint16_t b) { return f16 ? f16_to_f32(b) : bf16_to_f32(b); };
    auto* const grain = finer_ ? reinterpret_cast<int8_t*>(px + 3 * n) : nullptr;
    const int8_t* const grain_was = finer_ ? FinerPicture::grain(was.get(), n) : nullptr;
    parallel_strided(p.tile_h, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int y) {
        for (int x = 0; x < p.tile_w; ++x) {
            const float w = mask_weight(p, mask.data(), x, y);
            if (w >= 1.0f) continue;
            if (const size_t k = static_cast<size_t>(y) * p.tile_w + x; grain)
                grain[k] = static_cast<int8_t>(std::lrint(grain_was[k] + static_cast<float>(grain[k] - grain_was[k]) * std::max(w, 0.0f)));
            for (size_t k = static_cast<size_t>(y) * p.tile_w + x, c = 0; c < 3; ++c, k += n) {
                if (w <= 0.0f) {
                    px[k] = was[k];
                    continue;
                }
                const float a = value(was[k]), v = a + (value(px[k]) - a) * w;
                px[k] = f16 ? f32_to_f16(v) : f32_to_bf16(v);
            }
        }
    });
}

}  // namespace srup

using namespace srup;

extern "C" {

srup_status srup_job_tile_share(const srup_job* job, int32_t index, double* share) {
    return api_guard([&] {
        if (!job || !share || index < 0 || index >= job->job->grid().count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_tile_share: bad argument");
        const Job::Outside* const o = job->job->outside();
        *share = !o || o->before->imported() ? 1.0 : job->job->grid().tiling == Tiling::Area ? [&] { const AreaParts a = job->job->area_parts(0, false); return a.any() && a.tiles[index] ? a.share : 1.0; }() : o->from && o->parts.empty() ? 0.0 : parts_share(job->job->grid(), o->parts);
        return SRUP_OK;
    });
}

srup_status srup_job_go_on(srup_job* job, const srup_job* earlier, int32_t* tiles) {
    return api_guard([&] {
        if (!job || !earlier || job == earlier) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_go_on: bad argument");
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        if (J.users.load() > 0) throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        UserCount u(earlier->job->users);
        const int n = J.go_on(*earlier->job);
        if (tiles) *tiles = n;
        return SRUP_OK;
    });
}

srup_status srup_job_keep_outside(srup_job* job, srup_job* before, const float* mask, int32_t mask_width, int32_t mask_height) {
    return api_guard([&] {
        if (!job || !before || job == before || !mask || mask_width < 1 || mask_height < 1 || mask_width > 1 << 14 || mask_height > 1 << 14)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_keep_outside: bad argument");
        std::vector<float> m(mask, mask + static_cast<size_t>(mask_width) * mask_height);
        for (const float v : m)
            if (!(v >= 0 && v <= 1)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_job_keep_outside: the mask is not between 0 and 1");
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        if (J.users.load() > 0) throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        UserCount u(before->job->users);
        J.keep_outside(before->job, std::move(m), mask_width, mask_height);
        return SRUP_OK;
    });
}

}  // extern "C"
