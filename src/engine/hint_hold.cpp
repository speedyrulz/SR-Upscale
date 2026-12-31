#include "hint_hold.h"

#include <cmath>

#include "cielab.h"

namespace srup {

namespace {

constexpr float kStep = 1.0f / 128.0f;  // of a* and b* as they are kept
constexpr int16_t kOpen = INT16_MIN;
constexpr float kLike = 200.0f;  // twice the square of 10 units of a*, b*

int16_t packed(double v) { return static_cast<int16_t>(std::lround(std::clamp(v, -255.0, 255.0) / kStep)); }

// The two places between which one lies, centers aligned, and how near it is to the second.
struct Between {
    int i0, i1;
    float f;
    Between(int i, int out, int in) {
        const double at = std::clamp((i + 0.5) * in / out - 0.5, 0.0, in - 1.0);
        i0 = static_cast<int>(at), i1 = std::min(i0 + 1, in - 1), f = static_cast<float>(at - i0);
    }
};

// exp(-x / kLike) from a table, straight between its places: the same on every processor, and an exp for each pair of cells takes long. Its end is
// far below the 1e-3 that a hint without an inside counts with.
struct Likeness {
    static constexpr int kPer = 128, kTo = 40;
    std::vector<float> v;
    Likeness() : v(kPer * kTo + 1) {
        for (int i = 0; i < kPer * kTo; ++i) v[i] = static_cast<float>(std::exp(-static_cast<double>(i) / kPer));
    }  // (the last is 0)
    float operator()(float square) const {
        const float x = square * (kPer / kLike);
        if (!(x < kPer * kTo)) return 0.0f;
        const int i = static_cast<int>(x);
        return v[i] + (x - static_cast<float>(i)) * (v[i + 1] - v[i]);
    }
};

const Likeness kLikeness;

// What a cell is made of, along one side of the picture that the weights are of: the mean of the enlarged weights over its pixels.
struct CellTaps {
    int first = 0, n = 0;
    std::array<float, 6> w{};  // a cell has 4 pixels at most
};
std::vector<CellTaps> cell_taps(int out, int in, int k) {
    std::vector<CellTaps> taps((out + k - 1) / k);
    for (int c = 0; c < static_cast<int>(taps.size()); ++c) {
        const int p0 = c * k, p1 = std::min(out, p0 + k);
        CellTaps& t = taps[c];
        t.first = Between(p0, out, in).i0;
        for (int p = p0; p < p1; ++p) {
            const Between b(p, out, in);
            t.w[b.i0 - t.first] += (1 - b.f) / (p1 - p0);
            t.w[b.i1 - t.first] += b.f / (p1 - p0);
            t.n = std::max(t.n, b.i1 - t.first + 1);
        }
    }
    return taps;
}

bool meet(const Rect& a, const Rect& b) { return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h; }

}  // namespace

HintHold::HintHold(int map_w, int map_h, const std::vector<Part>& parts, const Grid& g, const float* input, size_t stride, size_t plane)
    : HintHold(map_w, map_h, parts, g, input, stride, plane, {}) {}

HintHold::HintHold(int map_w, int map_h, const std::vector<Part>& parts, const Grid& g, const Picture& picture)
    : HintHold(map_w, map_h, parts, g, nullptr, 0, 0, picture) {}

HintHold::HintHold(int map_w, int map_h, const std::vector<Part>& parts, const Grid& g, const float* input, size_t stride, size_t plane, const Picture& picture)
    : W_(g.outW), H_(g.outH), cell_(std::max(2, g.scale)), reach_(5 * kSigma / (2 * cell_)), gauss_(2 * static_cast<size_t>(reach_) + 1), weight_(map_w, map_h) {
    const int k = cell_;
    for (int d = -reach_; d <= reach_; ++d) {
        const double at = static_cast<double>(d) * k / kSigma;
        gauss_[d + reach_] = static_cast<float>(std::exp(-at * at / 2));
    }
    const int cw = (W_ + k - 1) / k, ch = (H_ + k - 1) / k;
    share_ = {cw, ch}, want_ = {cw, ch}, have_ = {cw, ch};
    open_.resize(share_.at.size());
    for (const Part& p : parts)
        for (int y = 0; y < p.at.h; ++y)
            for (int x = 0; x < p.at.w;) {  // as far as the square goes
                const int px = p.at.x + x, py = p.at.y + y, n = std::min(p.at.w - x, kSide - px % kSide);
                const uint16_t* const v = p.weight + static_cast<size_t>(y) * p.at.w + x;
                x += n;
                if (std::all_of(v, v + n, [](uint16_t w) { return w == 0; })) continue;
                auto& s = weight_.at[static_cast<size_t>(py / kSide) * weight_.across + px / kSide];
                if (!s) s = std::make_shared<Squares<uint16_t, 1>::Square>();
                std::copy_n(v, n, s->data() + static_cast<size_t>(py % kSide) * kSide + px % kSide);
            }
    // the squares of cells that a square of weights reaches, with the pixel around it that the enlargement takes
    std::vector<char> touched(share_.at.size(), 0);
    for (size_t i = 0; i < weight_.at.size(); ++i) {
        if (!weight_.at[i]) continue;
        const int64_t mx = static_cast<int64_t>(i % weight_.across) * kSide, my = static_cast<int64_t>(i / weight_.across) * kSide;
        const int x0 = static_cast<int>(std::max<int64_t>(0, mx - 1) * W_ / map_w / k / kSide), y0 = static_cast<int>(std::max<int64_t>(0, my - 1) * H_ / map_h / k / kSide);
        const int x1 = static_cast<int>(std::min<int64_t>((mx + kSide + 1) * W_ / map_w / k, cw - 1) / kSide);
        const int y1 = static_cast<int>(std::min<int64_t>((my + kSide + 1) * H_ / map_h / k, ch - 1) / kSide);
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) touched[static_cast<size_t>(y) * share_.across + x] = 1;
    }
    std::vector<int> squares;
    for (size_t i = 0; i < touched.size(); ++i)
        if (touched[i]) squares.push_back(static_cast<int>(i));
    // the weights' means, first
    const std::vector<CellTaps> across = cell_taps(W_, map_w, k), down = cell_taps(H_, map_h, k);
    Squares<float, 1> mean(cw, ch);
    hold::rows(static_cast<int>(squares.size()), [&](int i) {
        const int sx = squares[i] % share_.across, sy = squares[i] / share_.across;
        const int cx0 = sx * kSide, cx1 = std::min(cw, cx0 + kSide), cy0 = sy * kSide, cy1 = std::min(ch, cy0 + kSide);
        const int from = across[cx0].first, n = across[cx1 - 1].first + across[cx1 - 1].n - from;
        std::vector<uint16_t> line(n);
        std::vector<float> sum(n);
        auto s = std::make_shared<Squares<float, 1>::Square>();
        bool any = false;
        for (int cy = cy0; cy < cy1; ++cy) {
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int j = 0; j < down[cy].n; ++j) {
                weight_.row(down[cy].first + j, from, n, line.data());
                for (int x = 0; x < n; ++x) sum[x] += down[cy].w[j] * line[x];
            }
            for (int cx = cx0; cx < cx1; ++cx) {
                float v = 0;
                for (int j = 0; j < across[cx].n; ++j) v += across[cx].w[j] * sum[across[cx].first - from + j];
                (*s)[static_cast<size_t>(cy - cy0) * kSide + (cx - cx0)] = v / 65535.0f;
                any = any || v > 0;
            }
        }
        if (any) mean.at[squares[i]] = std::move(s);
    });
    std::erase_if(squares, [&](int i) { return !mean.at[i]; });
    // then what each cell counts, and the color it is to have
    hold::rows(static_cast<int>(squares.size()), [&](int i) {
        const int sx = squares[i] % share_.across, sy = squares[i] / share_.across;
        const int cx0 = sx * kSide, cx1 = std::min(cw, cx0 + kSide), cy0 = sy * kSide, cy1 = std::min(ch, cy0 + kSide);
        auto share = std::make_shared<Squares<float, 1>::Square>();
        auto want = std::make_shared<Now::Square>(), have = std::make_shared<Now::Square>();
        have->fill(kOpen);
        int open = 0;
        std::array<std::array<float, kSide + 2>, 3> near_by;  // rows of the means
        for (int cy = cy0; cy < cy1; ++cy) {
            for (int j = 0; j < 3; ++j) {
                const int y = std::clamp(cy + j - 1, 0, ch - 1);  // at the picture's edges what is there counts
                mean.row(y, cx0 - 1, kSide + 2, near_by[j].data());
                if (cx0 == 0) near_by[j][0] = near_by[j][1];
                if (cx1 == cw) near_by[j][cx1 - cx0 + 1] = near_by[j][cx1 - cx0];
            }
            const int y0 = cy * k / g.scale, y1 = std::min(g.H, (cy * k + k + g.scale - 1) / g.scale);
            for (int cx = cx0; cx < cx1; ++cx) {
                const int c = cx - cx0 + 1;
                const float w = near_by[1][c];
                if (!(w > 0)) continue;
                float m = 1;
                for (const auto& r : near_by) m = std::min({m, r[c - 1], r[c], r[c + 1]});
                const size_t at = static_cast<size_t>(cy - cy0) * kSide + (cx - cx0);
                (*share)[at] = m * m * m * m + 1e-3f * w;
                ++open;
                double a = 0, b = 0;
                if (picture.rgb) {  // what of it lies under the cell
                    const int px0 = static_cast<int>(int64_t(cx) * k * picture.w / W_), px1 = std::clamp(static_cast<int>((int64_t(cx + 1) * k * picture.w + W_ - 1) / W_), px0 + 1, picture.w);
                    const int py0 = static_cast<int>(int64_t(cy) * k * picture.h / H_), py1 = std::clamp(static_cast<int>((int64_t(cy + 1) * k * picture.h + H_ - 1) / H_), py0 + 1, picture.h);
                    for (int y = py0; y < py1; ++y)
                        for (int x = px0; x < px1; ++x) {
                            const uint8_t* p = picture.rgb + (static_cast<size_t>(y) * picture.w + x) * 3;
                            float fy, pa, pb;
                            lab_from_srgb(p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f, fy, pa, pb);
                            a += pa, b += pb;
                        }
                    const double n = static_cast<double>(py1 - py0) * (px1 - px0);
                    (*want)[2 * at] = packed(a / n), (*want)[2 * at + 1] = packed(b / n);
                    continue;
                }
                const int x0 = cx * k / g.scale, x1 = std::min(g.W, (cx * k + k + g.scale - 1) / g.scale);
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x) {
                        const float* p = input + static_cast<size_t>(y) * stride + x;
                        float fy, pa, pb;
                        lab_from_srgb(p[0], p[plane], p[2 * plane], fy, pa, pb);
                        a += pa, b += pb;
                    }
                const double n = static_cast<double>(y1 - y0) * (x1 - x0);
                (*want)[2 * at] = packed(a / n), (*want)[2 * at + 1] = packed(b / n);
            }
        }
        open_[squares[i]] = open;
        share_.at[squares[i]] = std::move(share), want_.at[squares[i]] = std::move(want), have_.at[squares[i]] = std::move(have);
    });
}

void HintHold::measure(const std::vector<Rect>& tiles, const std::function<bool(int)>& has, int reach, const Blend& blend) {
    std::lock_guard lk(m_);
    std::vector<Rect> missing;  // with all that they have a part in
    for (int i = 0; i < static_cast<int>(tiles.size()); ++i)
        if (!has(i)) missing.push_back({tiles[i].x - reach, tiles[i].y - reach, tiles[i].w + 2 * reach, tiles[i].h + 2 * reach});
    const int there = static_cast<int>(tiles.size() - missing.size());
    if (there == tiles_) return;
    const int k = cell_;
    for (int sy = 0; sy < share_.down; ++sy) {
        // the cells of this row of squares that are whole now and were not; in one go for squares beside each other
        const int cy0 = sy * kSide, cy1 = std::min(share_.h, cy0 + kSide);
        std::vector<std::vector<char>> fresh(share_.across);
        for (int sx = 0; sx < share_.across; ++sx) {
            const size_t at = static_cast<size_t>(sy) * share_.across + sx;
            if (!open_[at]) continue;
            const int cx0 = sx * kSide, cx1 = std::min(share_.w, cx0 + kSide);
            std::vector<Rect> near_by;
            for (const Rect& m : missing)
                if (meet(m, {cx0 * k, cy0 * k, kSide * k, kSide * k})) near_by.push_back(m);
            std::vector<char> f(static_cast<size_t>(kSide) * kSide, 0);
            int n = 0;
            for (int cy = cy0; cy < cy1; ++cy)
                for (int cx = cx0; cx < cx1; ++cx) {
                    const size_t c = static_cast<size_t>(cy - cy0) * kSide + (cx - cx0);
                    if ((*share_.at[at])[c] == 0 || (*have_.at[at])[2 * c] != kOpen) continue;
                    const Rect cell{cx * k, cy * k, k, k};
                    if (std::any_of(near_by.begin(), near_by.end(), [&](const Rect& m) { return meet(m, cell); })) continue;
                    f[c] = 1, ++n;
                }
            if (n) fresh[sx] = std::move(f);
        }
        for (int sx = 0; sx < share_.across; ++sx) {
            if (fresh[sx].empty()) continue;
            int end = sx + 1;
            while (end < share_.across && !fresh[end].empty()) ++end;
            const auto is_fresh = [&](int cx, int cy) { return fresh[cx / kSide][static_cast<size_t>(cy - cy0) * kSide + cx % kSide] != 0; };
            int left = share_.w, right = 0, top = cy1, bottom = cy0;
            for (int cy = cy0; cy < cy1; ++cy)
                for (int cx = sx * kSide; cx < std::min(share_.w, end * kSide); ++cx)
                    if (is_fresh(cx, cy)) left = std::min(left, cx), right = std::max(right, cx + 1), top = std::min(top, cy), bottom = std::max(bottom, cy + 1);
            const int n = right - left;
            const Rect r{left * k, top * k, std::min(W_, right * k) - left * k, std::min(H_, bottom * k) - top * k};
            std::vector<double> sums(static_cast<size_t>(r.h) * n * 2, 0.0);  // each row's own: the rows come in any order
            blend(r, [&](int y, const float* rgb, const uint8_t*) {
                double* s = sums.data() + static_cast<size_t>(y - r.y) * n * 2;
                for (int cx = left; cx < right; ++cx, s += 2) {
                    if (!is_fresh(cx, y / k)) continue;
                    for (int x = cx * k; x < std::min(W_, cx * k + k); ++x) {
                        const float* p = rgb + 3 * static_cast<size_t>(x - r.x);
                        float fy, a, b;
                        lab_from_srgb(p[0], p[1], p[2], fy, a, b);
                        s[0] += a, s[1] += b;
                    }
                }
            });
            for (int cy = top; cy < bottom; ++cy)
                for (int cx = left; cx < right; ++cx) {
                    if (!is_fresh(cx, cy)) continue;
                    double a = 0, b = 0;
                    const int y1 = std::min(H_, cy * k + k);
                    for (int y = cy * k; y < y1; ++y) {
                        const double* s = sums.data() + (static_cast<size_t>(y - r.y) * n + (cx - left)) * 2;
                        a += s[0], b += s[1];
                    }
                    const double area = static_cast<double>(y1 - cy * k) * (std::min(W_, cx * k + k) - cx * k);
                    const size_t at = static_cast<size_t>(sy) * share_.across + cx / kSide, c = static_cast<size_t>(cy - cy0) * kSide + cx % kSide;
                    (*have_.at[at])[2 * c] = packed(a / area), (*have_.at[at])[2 * c + 1] = packed(b / area);
                    --open_[at];
                }
            ++measured_;
            sx = end;
        }
    }
    tiles_ = there;
}

void HintHold::forget() {
    std::lock_guard lk(m_);
    for (size_t i = 0; i < share_.at.size(); ++i) {
        if (!share_.at[i]) continue;
        have_.at[i]->fill(kOpen);
        open_[i] = static_cast<int>(std::count_if(share_.at[i]->begin(), share_.at[i]->end(), [](float u) { return u > 0; }));
    }
    tiles_ = 0;
    ++measured_;
}

std::shared_ptr<HintHold::Now::Square> HintHold::even(int sx, int sy, const ColorHold* broad, const ColorHold::Now* known) const {
    const int k = cell_, R = reach_, rows = kSide + 2 * R, wide = kSide + 2 * R;
    const int cx0 = sx * kSide, cy0 = sy * kSide;
    // sums over the row, for the rows that the square needs, and the color of the cell itself
    struct Cell {
        float a, b, n;  // the sums; n = 0: nothing there
        float ta, tb;
    };
    std::vector<Cell> mid(static_cast<size_t>(rows) * kSide, Cell{});
    std::vector<float> share(wide), ta(wide), tb(wide), ea(wide), eb(wide), un(wide);
    std::vector<int16_t> want(2 * static_cast<size_t>(wide)), have(want.size());
    for (int j = 0; j < rows; ++j) {
        const int cy = cy0 + j - R;
        if (cy < 0 || cy >= share_.h) continue;
        share_.row(cy, cx0 - R, wide, share.data());
        if (std::none_of(share.begin() + R, share.begin() + R + kSide, [](float v) { return v > 0; })) continue;
        want_.row(cy, cx0 - R, wide, want.data());
        have_.row(cy, cx0 - R, wide, have.data());
        for (int i = 0; i < wide; ++i) {
            un[i] = 0;
            if (!(share[i] > 0)) continue;
            ta[i] = want[2 * i] * kStep, tb[i] = want[2 * i + 1] * kStep;
            if (have[2 * i] == kOpen) continue;
            float a = have[2 * i] * kStep, b = have[2 * i + 1] * kStep;
            if (broad) broad->mean(*known, (cx0 - R + i) * k, cy * k, k, a, b);
            un[i] = share[i], ea[i] = share[i] * (ta[i] - a), eb[i] = share[i] * (tb[i] - b);
        }
        for (int x = 0; x < kSide; ++x) {
            if (!(share[x + R] > 0)) continue;
            Cell& c = mid[static_cast<size_t>(j) * kSide + x];
            c.ta = ta[x + R], c.tb = tb[x + R];
            for (int d = 0; d <= 2 * R; ++d) {
                const int i = x + d;
                if (!(un[i] > 0)) continue;
                const float da = c.ta - ta[i], db = c.tb - tb[i], g = gauss_[d] * kLikeness(da * da + db * db);
                c.a += g * ea[i], c.b += g * eb[i], c.n += g * un[i];
            }
        }
    }
    auto out = std::make_shared<Now::Square>();
    const Squares<float, 1>::Square& own = *share_.at[static_cast<size_t>(sy) * share_.across + sx];
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) {
            if (!(own[static_cast<size_t>(y) * kSide + x] > 0)) continue;
            const Cell& self = mid[static_cast<size_t>(y + R) * kSide + x];
            float a = 0, b = 0, n = 0;
            for (int d = 0; d <= 2 * R; ++d) {
                const Cell& c = mid[static_cast<size_t>(y + d) * kSide + x];
                if (!(c.n > 0)) continue;
                const float da = self.ta - c.ta, db = self.tb - c.tb, g = gauss_[d] * kLikeness(da * da + db * db);
                a += g * c.a, b += g * c.b, n += g * c.n;
            }
            if (!(n > 0)) continue;
            int16_t* e = out->data() + (static_cast<size_t>(y) * kSide + x) * 2;
            e[0] = packed(a / n), e[1] = packed(b / n);
        }
    return out;
}

std::shared_ptr<const HintHold::Now> HintHold::now(const Rect& r, const ColorHold* broad, const std::shared_ptr<const ColorHold::Now>& known) {
    std::lock_guard lk(m_);
    if (!last_ || known_ != known || made_ != measured_) last_ = std::make_shared<Now>(share_.w, share_.h), known_ = known, made_ = measured_;
    const auto squares = [&] {
        std::vector<int> at;
        // (the cells beside the outer pixels, too)
        const int x0 = std::max(0, r.x / cell_ - 1) / kSide, x1 = std::min(share_.w - 1, (r.x + r.w - 1) / cell_ + 1) / kSide;
        const int y0 = std::max(0, r.y / cell_ - 1) / kSide, y1 = std::min(share_.h - 1, (r.y + r.h - 1) / cell_ + 1) / kSide;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                if (const int i = y * share_.across + x; share_.at[i] && !last_->at[i]) at.push_back(i);
        return at;
    }();
    if (squares.empty()) return last_;
    // others may be reading what is there: they keep it, and this is a copy with more
    auto more = std::make_shared<Now>(*last_);
    hold::rows(static_cast<int>(squares.size()), [&](int i) { more->at[squares[i]] = even(squares[i] % share_.across, squares[i] / share_.across, broad, known.get()); });
    last_ = more;
    return last_;
}

bool HintHold::row(const Now& now, int y, int x0, int n, float* add) const {
    if (n < 1) return false;
    const auto of_row = share_.at.begin() + static_cast<ptrdiff_t>(y / cell_ / kSide) * share_.across;
    if (std::none_of(of_row + x0 / cell_ / kSide, of_row + (x0 + n - 1) / cell_ / kSide + 1, [](const auto& s) { return s != nullptr; })) return false;
    const Between wy(y, H_, weight_.h);
    const int m0 = Between(x0, W_, weight_.w).i0, m1 = Between(x0 + n - 1, W_, weight_.w).i1 + 1;
    std::vector<uint16_t> up(m1 - m0), down(m1 - m0);
    weight_.row(wy.i0, m0, m1 - m0, up.data()), weight_.row(wy.i1, m0, m1 - m0, down.data());
    if (std::all_of(up.begin(), up.end(), [](uint16_t v) { return v == 0; }) && std::all_of(down.begin(), down.end(), [](uint16_t v) { return v == 0; })) return false;
    // e lies on the cells' centers, also where the last cell is cut off by the picture's edge
    const Between ey(y, share_.h * cell_, share_.h);
    const int c0 = std::max(0, x0 / cell_ - 1), c1 = std::min(share_.w, (x0 + n - 1) / cell_ + 2);
    std::vector<int16_t> eu(2 * static_cast<size_t>(c1 - c0)), ed(eu.size());
    now.row(ey.i0, c0, c1 - c0, eu.data()), now.row(ey.i1, c0, c1 - c0, ed.data());
    for (int x = 0; x < n; ++x) {
        add[2 * x] = add[2 * x + 1] = 0;
        const Between wx(x0 + x, W_, weight_.w);
        const int a = wx.i0 - m0, b = wx.i1 - m0;
        const float w = ((1 - wy.f) * ((1 - wx.f) * up[a] + wx.f * up[b]) + wy.f * ((1 - wx.f) * down[a] + wx.f * down[b])) / 65535.0f;
        if (!(w > 0)) continue;
        const Between ex(x0 + x, share_.w * cell_, share_.w);
        const size_t i = 2 * static_cast<size_t>(ex.i0 - c0), j = 2 * static_cast<size_t>(ex.i1 - c0);
        const float c = std::min(1.0f, 2 * w) * kStep;
        for (int q = 0; q < 2; ++q)
            add[2 * x + q] = c * ((1 - ey.f) * ((1 - ex.f) * eu[i + q] + ex.f * eu[j + q]) + ey.f * ((1 - ex.f) * ed[i + q] + ex.f * ed[j + q]));
    }
    return true;
}

}  // namespace srup
