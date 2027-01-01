// Job::blend by the steps of blend_math.h: on a card (JoinCard), a piece of the result at a time. The values are those of Job::blend_rows, blend_seam and
// blend_wavelet (job.cpp), to the last bit.
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <utility>

#include "api_internal.h"
#include "blend_card.h"
#include "job.h"
#include "match_tile.h"
#include "seam_texture.h"
#include "upscaler.h"
#include "wavelet.h"

namespace srup {

using namespace join;

namespace {

constexpr int kFine = 5, kWide = 15;
static_assert(kFine + kWide == kTextureReach && kWide == kMostTaps && kToneCell == kCell && kWaveletReach + kTextureReach == kJoinRoom);
constexpr float kFineTaps[kFine + 1] = {0.266011745f, 0.213005543f, 0.109360695f, 0.0360007733f, 0.00759875868f, 0.00102838024f};  // as seam_texture.cpp
constexpr float kWideTaps[kWide + 1] = {0.0799404755f, 0.0783575475f, 0.0737943575f, 0.0667718947f, 0.0580486953f, 0.0484863482f, 0.0389112048f, 0.0300025474f,
                                        0.0222264342f, 0.0158201158f, 0.0108187664f, 0.00710843597f, 0.00448743952f, 0.00272176974f, 0.00158610661f, 0.00088805845f};

bool any_of(const Rect& r) { return r.w > 0 && r.h > 0; }

// What goes to the card for one step: laid out here, then sent as one.
class Parcel {
public:
    // The place of n values in it, from its beginning on.
    template <typename T>
    size_t add(size_t n) {
        const size_t at = (bytes + 15) / 16 * 16;
        bytes = at + n * sizeof(T);
        return at;
    }
    size_t bytes = 0;
};

// The taps of `n` places from `from` on, their sources counted from the first that any of them reads: that one, and how many there are.
struct Span {
    int first = 0, count = 0;
};
Span span_of(const std::vector<CubicTaps>& t, int from, int n) {
    int lo = t[from].idx[0], hi = lo;
    for (int i = from; i < from + n; ++i)
        for (const int k : t[i].idx) lo = std::min(lo, k), hi = std::max(hi, k);
    return {lo, hi - lo + 1};
}
void put_taps(const std::vector<CubicTaps>& t, int from, int n, int first, Taps4* out) {
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 4; ++k) out[i].idx[k] = t[from + i].idx[k] - first, out[i].w[k] = t[from + i].w[k];
}
std::vector<CubicTaps> taps_or_same(int in, int out) {
    if (in != out) return cubic_taps(in, out);
    std::vector<CubicTaps> t(out);
    for (int i = 0; i < out; ++i) t[i] = {{i, i, i, i}, {1.0f, 0.0f, 0.0f, 0.0f}};
    return t;
}

}  // namespace

// What does not change from piece to piece.
struct Job::Joining {
    bool partial = false, bicubic = false, grain = false, wavelet = false, f16 = false;
    std::vector<TilePixels> stored;                          // by index: one look for the whole call. Null: not there
    std::vector<std::shared_ptr<const TileTones>> even;      // by index, or empty
    std::map<std::pair<int, int>, std::vector<CubicTaps>> taps;
    const std::vector<CubicTaps>& of(int in, int out) {
        auto& t = taps[{in, out}];
        if (t.empty()) t = taps_or_same(in, out);
        return t;
    }
};

template <typename Way>
void Job::join_piece(Way& way, Joining& j, const Rect& piece, int px, uint8_t* out, size_t stride, uint8_t* cov, size_t cov_stride) const {
    const Grid& g = grid_;
    const bool area = g.tiling == Tiling::Area;
    const Rect all{0, 0, g.outW, g.outH};
    const Rect q = j.wavelet ? common(grown(piece, kWaveletReach), all) : piece;  // what must be finished
    // The seams in it, and one rectangle around them.
    std::vector<Box> boxes;
    Rect seam{};
    if (!j.bicubic && !j.grain) {
        int x0 = all.w, y0 = all.h, x1 = 0, y1 = 0;
        for (const Rect& s : seams_)
            if (const Rect c = common(s, q); any_of(c)) {
                boxes.push_back({c.x, c.y, c.w, c.h});
                x0 = std::min(x0, c.x), y0 = std::min(y0, c.y), x1 = std::max(x1, c.x + c.w), y1 = std::max(y1, c.y + c.h);
            }
        if (!boxes.empty()) seam = {x0, y0, x1 - x0, y1 - y0};
    }
    const Rect b = boxes.empty() ? q : common(grown(q, kTextureReach), all);  // what the planes hold
    const size_t n = static_cast<size_t>(b.w) * b.h;
    float* const f = way.planes();
    float *const sum = f, *const value = f + 3 * n, *const first = f + 6 * n, *const weight = f + 9 * n, *const wanted = f + 10 * n;
    float *const luma = f + 11 * n, *const mid = f + 12 * n, *const low = f + 13 * n, *const energy = f + 14 * n;
    uint8_t *const any = way.flags(), *const missing = any + n;
    way.begin();
    way.zero(sum, 3 * n * sizeof(float)), way.zero(weight, 2 * n * sizeof(float)), way.zero(any, 2 * n);

    const auto blur = [&](const float* from, float* to, const Rect& over, const Rect& whole, const float* k, int reach) {
        Blur s{from, mid, b.w, 0, 0, reach, true, whole.y - b.y, whole.y + whole.h - 1 - b.y, {}};
        std::copy_n(k, reach + 1, s.k);
        const Rect wide = common({over.x - reach, over.y, over.w + 2 * reach, over.h}, whole);
        s.x0 = wide.x - b.x, s.y0 = wide.y - b.y;
        way.each(s, wide.w, wide.h);
        s.in = mid, s.out = to, s.down = false, s.lo = whole.x - b.x, s.hi = whole.x + whole.w - 1 - b.x, s.x0 = over.x - b.x, s.y0 = over.y - b.y;
        way.each(s, over.w, over.h);
    };
    // energy() of seam_texture.h over `to`, of the picture `whole`, of which `rgb` has what lies around it
    const auto measure = [&](const float* rgb, const Rect& whole, const Rect& to) {
        const Rect reads = common(grown(to, kTextureReach), whole), middle = common(grown(to, kWide), whole);
        way.each(Luma{rgb, luma, b.w, reads.x - b.x, reads.y - b.y, n}, reads.w, reads.h);
        blur(luma, low, middle, whole, kFineTaps, kFine);
        way.each(Fine{luma, low, b.w, middle.x - b.x, middle.y - b.y}, middle.w, middle.h);
        blur(low, energy, to, whole, kWideTaps, kWide);
    };

    for (int i = 0; i < g.count(); ++i) {
        const Rect &t = g.output_rect(i), weighs = support(i);
        const bool there = j.bicubic ? (!j.partial || j.stored[i]) : j.stored[i] != nullptr;
        if (!there) {
            if (const Rect c = common(area ? weighs : t, b); any_of(c)) way.each(Missing{missing, b.w, c.x - b.x, c.y - b.y}, c.w, c.h);
            continue;
        }
        const Rect put = common(area && !j.partial ? weighs : t, b), measured = boxes.empty() ? Rect{} : common(weighs, seam);
        Rect used = put;
        if (any_of(measured)) {
            const Rect more = common(common(grown(measured, kTextureReach), t), b);
            if (!any_of(used)) used = more;
            else {
                const int x = std::min(used.x, more.x), y = std::min(used.y, more.y);
                used = {x, y, std::max(used.x + used.w, more.x + more.w) - x, std::max(used.y + used.h, more.y + more.h) - y};
            }
        }
        if (!any_of(used)) continue;
        const Profile &wx = profiles_[weights_[i].x], &wy = profiles_[weights_[i].y];
        Parcel all_of;
        const size_t across = all_of.add<float>(used.w), down = all_of.add<float>(used.h);
        const auto weights = [&](uint8_t* to) {
            std::copy_n(wx.w.data() + (used.x - t.x), used.w, reinterpret_cast<float*>(to + across));
            std::copy_n(wy.w.data() + (used.y - t.y), used.h, reinterpret_cast<float*>(to + down));
        };
        const uint8_t* base = nullptr;
        if (j.bicubic) {
            const Rect in = g.input_rect(i);
            const auto &tx = j.of(in.w, t.w), &ty = j.of(in.h, t.h);
            const Span sx = span_of(tx, used.x - t.x, used.w), sy = span_of(ty, used.y - t.y, used.h);
            const size_t ax = all_of.add<Taps4>(used.w), ay = all_of.add<Taps4>(used.h), sent = static_cast<size_t>(sx.count) * sy.count, photo = all_of.add<float>(3 * sent);
            uint8_t* const to = way.room(all_of.bytes);
            weights(to);
            put_taps(tx, used.x - t.x, used.w, sx.first, reinterpret_cast<Taps4*>(to + ax)), put_taps(ty, used.y - t.y, used.h, sy.first, reinterpret_cast<Taps4*>(to + ay));
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < sy.count; ++y)
                    std::copy_n(padded_.data() + (static_cast<size_t>(c) * g.Hp + in.y + sy.first + y) * g.Wp + in.x + sx.first, sx.count,
                                reinterpret_cast<float*>(to + photo) + c * sent + static_cast<size_t>(y) * sx.count);
            base = way.sent(all_of.bytes);
            way.each(Bicubic{reinterpret_cast<const float*>(base + photo), sx.count, sent, reinterpret_cast<const Taps4*>(base + ax), reinterpret_cast<const Taps4*>(base + ay), value,
                             b.w, used.x - b.x, used.y - b.y, n},
                     used.w, used.h);
        } else {
            const size_t m = g.pixels(i), sent = static_cast<size_t>(used.w) * used.h;
            const TileTones* const even = j.even.empty() ? nullptr : j.even[i].get();
            const size_t pixels = j.grain ? all_of.add<int8_t>(sent) : all_of.add<uint16_t>(3 * sent);
            Field field{};
            size_t now = 0, was = 0, mask = 0;
            if (even) {
                field.w = even->now->w, field.h = even->now->h, field.left = used.x - t.x, field.top = used.y - t.y;
                now = all_of.add<float>(even->now->v.size());
                if (even->was) {
                    // of the mask only what these pixels read
                    MaskPart& p = field.part = even->part;
                    const auto at = [](int v, int size, int out_size, bool more) {
                        const int k = mask_at((static_cast<float>(v) + 0.5f) * (static_cast<float>(size) / static_cast<float>(out_size)) - 0.5f, size);
                        return more ? std::min(k + 2, size - 1) : std::max(k - 1, 0);
                    };
                    const int x0 = std::max(at(used.x, p.mask_w, p.out_w, false), p.x), x1 = std::min(at(used.x + used.w - 1, p.mask_w, p.out_w, true), p.x + p.w - 1);
                    const int y0 = std::max(at(used.y, p.mask_h, p.out_h, false), p.y), y1 = std::min(at(used.y + used.h - 1, p.mask_h, p.out_h, true), p.y + p.h - 1);
                    p.x = x0, p.y = y0, p.w = x1 - x0 + 1, p.h = y1 - y0 + 1;
                    was = all_of.add<float>(even->was->v.size()), mask = all_of.add<float>(static_cast<size_t>(p.w) * p.h);
                }
            }
            if (all_of.bytes > kJoinSent) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the mask is too fine for the card");
            uint8_t* const to = way.room(all_of.bytes);
            weights(to);
            const size_t from = static_cast<size_t>(used.y - t.y) * t.w + (used.x - t.x);
            if (j.grain) {
                const int8_t* s = FinerPicture::grain(j.stored[i].get(), m) + from;
                for (int y = 0; y < used.h; ++y) std::memcpy(to + pixels + static_cast<size_t>(y) * used.w, s + static_cast<size_t>(y) * t.w, used.w);
            } else {
                const uint16_t* const s = j.stored[i].get() + from;
                uint16_t* const d = reinterpret_cast<uint16_t*>(to + pixels);
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < used.h; ++y) std::memcpy(d + c * sent + static_cast<size_t>(y) * used.w, s + c * m + static_cast<size_t>(y) * t.w, 2 * static_cast<size_t>(used.w));
            }
            if (even) {
                std::copy(even->now->v.begin(), even->now->v.end(), reinterpret_cast<float*>(to + now));
                if (even->was) {
                    std::copy(even->was->v.begin(), even->was->v.end(), reinterpret_cast<float*>(to + was));
                    const MaskPart &p = field.part, &w = even->part;
                    for (int y = 0; y < p.h; ++y)
                        std::copy_n(even->mask.data() + static_cast<size_t>(p.y - w.y + y) * w.w + (p.x - w.x), p.w, reinterpret_cast<float*>(to + mask) + static_cast<size_t>(y) * p.w);
                }
            }
            base = way.sent(all_of.bytes);
            if (even) {
                field.now = reinterpret_cast<const float*>(base + now);
                if (even->was) field.was = reinterpret_cast<const float*>(base + was), field.mask = reinterpret_cast<const float*>(base + mask);
            }
            way.each(Stored{j.grain ? nullptr : reinterpret_cast<const uint16_t*>(base + pixels), j.grain ? reinterpret_cast<const int8_t*>(base + pixels) : nullptr, used.w, sent, j.f16,
                            kKeptGrainStep, field, value, b.w, used.x - b.x, used.y - b.y, n},
                     used.w, used.h);
        }
        const float *const hx = reinterpret_cast<const float*>(base + across), *const hy = reinterpret_cast<const float*>(base + down);
        if (any_of(put)) way.each(Put{value, hx + (put.x - used.x), hy + (put.y - used.y), sum, weight, first, any, b.w, put.x - b.x, put.y - b.y, n}, put.w, put.h);
        if (any_of(measured)) {
            measure(value, g.visible_rect(i), measured);
            way.each(Want{energy, hx + (measured.x - used.x), hy + (measured.y - used.y), wanted, b.w, measured.x - b.x, measured.y - b.y}, measured.w, measured.h);
        }
    }

    if (!boxes.empty()) {  // from the sums: a seam's weights add up to 1
        measure(sum, all, seam);
        way.each(Gain{wanted, energy, b.w, seam.x - b.x, seam.y - b.y}, seam.w, seam.h);
        for (int c = 0; c < 3; ++c) {
            blur(sum + c * n, low, seam, all, kFineTaps, kFine);
            way.each(Raise{sum + c * n, low, energy, value + c * n, b.w, seam.x - b.x, seam.y - b.y}, seam.w, seam.h);
        }
    }
    way.each(Finish{sum, weight, first, any, missing, area, j.partial, b.w, n}, b.w, b.h);
    if (!boxes.empty()) {
        const int seams = static_cast<int>(boxes.size());
        for (int i = 0; i < g.count(); ++i)
            if (!j.stored[i])
                if (const Rect c = common(grown(support(i), kTextureReach), seam); any_of(c)) boxes.push_back({c.x, c.y, c.w, c.h});
        for (Box& k : boxes) k.x -= b.x, k.y -= b.y;
        const size_t bytes = boxes.size() * sizeof(Box);
        std::memcpy(way.room(bytes), boxes.data(), bytes);
        way.each(Take{reinterpret_cast<const Box*>(way.sent(bytes)), seams, static_cast<int>(boxes.size()) - seams, value, sum, b.w, seam.x - b.x, seam.y - b.y, n}, seam.w, seam.h);
    }

    if (j.wavelet) {
        const auto &tx = j.of(g.W, g.outW), &ty = j.of(g.H, g.outH);
        const Span sx = span_of(tx, q.x, q.w), sy = span_of(ty, q.y, q.h);
        Parcel all_of;
        const size_t ax = all_of.add<Taps4>(q.w), ay = all_of.add<Taps4>(q.h), sent = static_cast<size_t>(sx.count) * sy.count, photo = all_of.add<float>(3 * sent);
        uint8_t* const to = way.room(all_of.bytes);
        put_taps(tx, q.x, q.w, sx.first, reinterpret_cast<Taps4*>(to + ax)), put_taps(ty, q.y, q.h, sy.first, reinterpret_cast<Taps4*>(to + ay));
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < sy.count; ++y)
                std::copy_n(padded_.data() + (static_cast<size_t>(c) * g.Hp + g.padY + sy.first + y) * g.Wp + g.padX + sx.first, sx.count,
                            reinterpret_cast<float*>(to + photo) + c * sent + static_cast<size_t>(y) * sx.count);
        const uint8_t* const base = way.sent(all_of.bytes);
        const int x0 = q.x - b.x, y0 = q.y - b.y;
        way.each(Bicubic{reinterpret_cast<const float*>(base + photo), sx.count, sent, reinterpret_cast<const Taps4*>(base + ax), reinterpret_cast<const Taps4*>(base + ay), value, b.w, x0,
                         y0, n},
                 q.w, q.h);
        float *const d = first, *const t = luma;  // three planes each: these, and mid and low
        way.each(Less{value, sum, d, b.w, x0, y0, n}, q.w, q.h);
        for (const int r : {1, 2, 4, 8, 16}) {
            way.each(Three{d, t, b.w, x0, y0, q.w, q.h, r, false, false, n}, q.w, q.h);
            way.each(Three{t, r == 16 ? sum : d, b.w, x0, y0, q.w, q.h, r, true, r == 16, n}, q.w, q.h);
        }
    }

    // A partial picture's holes stay as they are in the caller's memory.
    std::vector<uint8_t> holes;
    if (j.partial) {
        const uint8_t* const a = way.fetched_flags(n);
        holes.resize(static_cast<size_t>(piece.w) * piece.h);
        for (int y = 0; y < piece.h; ++y) std::memcpy(holes.data() + static_cast<size_t>(y) * piece.w, a + static_cast<size_t>(piece.y - b.y + y) * b.w + (piece.x - b.x), piece.w);
    }
    way.each(Pack{sum, b.w, piece.x - b.x, piece.y - b.y, n, px, piece.w, way.packed()}, piece.w, piece.h);
    const size_t row = static_cast<size_t>(piece.w) * px;
    const uint8_t* const made = way.fetched(row * piece.h);
    for (int y = 0; y < piece.h; ++y) {
        const uint8_t* const s = made + y * row;
        uint8_t* const d = out + y * stride;
        const uint8_t* const a = holes.empty() ? nullptr : holes.data() + static_cast<size_t>(y) * piece.w;
        if (cov) {
            if (a) std::memcpy(cov + y * cov_stride, a, piece.w);
            else std::memset(cov + y * cov_stride, 1, piece.w);
        }
        for (int x = 0; x < piece.w;) {  // in runs
            int end = piece.w;
            if (a) {
                if (!a[x]) {
                    ++x;
                    continue;
                }
                for (end = x; end < piece.w && a[end];) ++end;
            }
            std::memcpy(d + static_cast<size_t>(x) * px, s + static_cast<size_t>(x) * px, static_cast<size_t>(end - x) * px);
            x = end;
        }
    }
}

void Job::blend_with(const JoinWay& way, const srup_blend_options& o, const Rect& r, bool wavelet, CancelFlag cancel) const {
    Joining j;
    j.partial = o.mode == SRUP_BLEND_PARTIAL && !wavelet, j.bicubic = o.layer == SRUP_LAYER_BICUBIC, j.grain = o.layer == SRUP_LAYER_GRAIN, j.wavelet = wavelet;
    {
        std::shared_lock lk(m_);
        j.stored = tiles_;
    }
    j.f16 = tiles_f16();  // after the tiles: the job is bound before its first one is stored
    if (!j.bicubic && evens_tones()) {
        std::vector<int> need;
        const Rect reads = grown(r, kJoinRoom);
        for (int i = 0; i < grid_.count(); ++i)
            if (j.stored[i] && any_of(common(grid_.output_rect(i), reads))) need.push_back(i);
        j.even = tones(need);
    }
    const int px = o.format == SRUP_FORMAT_RGB_F32 ? 12 : o.format == SRUP_FORMAT_BGRA8 ? 4 : 3;
    for (int y = 0; y < r.h; y += kJoinPiece)
        for (int x = 0; x < r.w; x += kJoinPiece) {
            check_cancel(cancel);
            const Rect piece{r.x + x, r.y + y, std::min(kJoinPiece, r.w - x), std::min(kJoinPiece, r.h - y)};
            uint8_t* const out = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y) * o.stride + static_cast<size_t>(x) * px;
            uint8_t* const cov = o.coverage ? o.coverage + static_cast<size_t>(y) * o.coverage_stride + x : nullptr;
            way([&](JoinCard& w) { join_piece(w, j, piece, px, out, o.stride, cov, o.coverage_stride); },
                [&](JoinProcessor& w) { join_piece(w, j, piece, px, out, o.stride, cov, o.coverage_stride); });
        }
}

}  // namespace srup
