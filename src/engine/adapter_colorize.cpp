#include "adapter_colorize.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "adapter_fields.h"
#include "adapter_step.h"
#include "cielab.h"
#include "parallel.h"

namespace srup {

namespace {

constexpr float kPi = 3.14159265358979323846f;

template <typename F>
void rows(int n, F&& fn) {
    parallel_strided(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), fn);
}

struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int w_, int h_) : w(w_), h(h_), v(static_cast<size_t>(w_) * h_) {}
    float* row(int y) { return v.data() + static_cast<size_t>(y) * w; }
    const float* row(int y) const { return v.data() + static_cast<size_t>(y) * w; }
};

// ---- resizing ----

struct Window {
    int first = 0;
    std::vector<float> w;
};
// Lanczos-3 windows widened by the reduction (as Pillow's), normalised
std::vector<Window> lanczos(int in, int out) {
    const double scale = static_cast<double>(in) / out, wide = std::max(scale, 1.0), support = 3.0 * wide;
    std::vector<Window> r(out);
    auto sinc = [](double x) { return x == 0.0 ? 1.0 : std::sin(kPi * x) / (kPi * x); };
    for (int i = 0; i < out; ++i) {
        const double centre = (i + 0.5) * scale;
        const int a = std::max(0, static_cast<int>(centre - support + 0.5));
        const int b = std::min(in, static_cast<int>(centre + support + 0.5));
        std::vector<double> w(b - a);
        double sum = 0;
        for (int x = a; x < b; ++x) {
            const double d = (x + 0.5 - centre) / wide;
            sum += w[x - a] = std::fabs(d) < 3.0 ? sinc(d) * sinc(d / 3.0) : 0.0;
        }
        r[i].first = a;
        for (double v : w) r[i].w.push_back(static_cast<float>(v / sum));
    }
    return r;
}
// eight_bit: 0..1, rounded to 1/255 and clamped after each of the two directions, as Pillow reduces an 8-bit picture.
// The adapter was trained on such pictures, and the VAE's encoder answers even to this rounding: latents of the same
// picture reduced in float differ by a tenth.
Plane reduce(const Plane& in, int w, int h, bool eight_bit) {
    auto finish = [eight_bit](float* p, int n) {
        for (int i = 0; eight_bit && i < n; ++i) p[i] = std::floor(std::clamp(p[i], 0.0f, 1.0f) * 255.0f + 0.5f) / 255.0f;
    };
    const std::vector<Window> wx = lanczos(in.w, w), wy = lanczos(in.h, h);
    Plane mid(w, in.h), out(w, h);
    rows(in.h, [&](int y) {
        const float* s = in.row(y);
        float* d = mid.row(y);
        for (int x = 0; x < w; ++x) {
            float acc = 0;
            for (size_t i = 0; i < wx[x].w.size(); ++i) acc += s[wx[x].first + i] * wx[x].w[i];
            d[x] = acc;
        }
        finish(d, w);
    });
    rows(h, [&](int y) {
        float* d = out.row(y);
        for (size_t i = 0; i < wy[y].w.size(); ++i) {
            const float* s = mid.row(wy[y].first + static_cast<int>(i));
            for (int x = 0; x < w; ++x) d[x] += s[x] * wy[y].w[i];
        }
        finish(d, w);
    });
    return out;
}

// The bicubic enlargement (cubic_taps: A = -0.75, pixel centres aligned) of a small plane, any row of it on demand.
class Enlarged {
public:
    Enlarged(const Plane& s, int w, int h) : s_(s), tx_(cubic_taps(s.w, w)), ty_(cubic_taps(s.h, h)) {}
    void row(int y, int x0, int n, float* out) const {
        for (int i = 0; i < 4; ++i) {
            const float* r = s_.row(ty_[y].idx[i]);
            for (int x = 0; x < n; ++x) {
                const CubicTaps& t = tx_[x0 + x];
                const float v = r[t.idx[0]] * t.w[0] + r[t.idx[1]] * t.w[1] + r[t.idx[2]] * t.w[2] + r[t.idx[3]] * t.w[3];
                out[x] = i == 0 ? v * ty_[y].w[0] : out[x] + v * ty_[y].w[i];
            }
        }
    }

private:
    const Plane& s_;
    std::vector<CubicTaps> tx_, ty_;
};

// ---- tiles ----

struct Axis {
    std::vector<int> pos;
    int tile = 0;
};
// Tile origins along one side; a side shorter than a tile is one tile of its own length (never padded up to a full tile).
Axis plan_axis(int n, const AdapterRecipe& r, bool fixed) {
    if (!fixed) {
        AxisPlan p = fit_axis(n, 1, r.tile_overlap);
        return {std::move(p.pos), std::min(n, p.tile)};
    }
    if (n <= r.tile_side) return {{0}, n};
    const int k = (n - r.tile_overlap + r.tile_side - r.tile_overlap - 1) / (r.tile_side - r.tile_overlap);
    Axis a{{}, r.tile_side};
    // spread evenly, halves rounded to even: the origins the adapter was tested with
    for (int i = 0; i < k; ++i)
        a.pos.push_back(static_cast<int>(std::nearbyint(static_cast<double>(i) * (n - r.tile_side) / (k - 1))));
    return a;
}
// The blend weight along one side of a tile: 1, falling to the edge where another tile overlaps.
std::vector<float> ramp(int n, bool before, bool after, int overlap) {
    std::vector<float> w(n, 1.0f);
    for (int i = 0; i < std::min(overlap, n); ++i) {
        const float v = (static_cast<float>(i) + 0.5f) / static_cast<float>(overlap);
        if (before) w[i] = std::min(w[i], v);
        if (after) w[n - 1 - i] = std::min(w[n - 1 - i], v);
    }
    return w;
}

// The a*b* of planar RGB
void chroma(const std::vector<float>& rgb, Plane& a, Plane& b) {
    const size_t n = static_cast<size_t>(a.w) * a.h;
    rows(a.h, [&](int y) {
        const float* p = rgb.data() + static_cast<size_t>(y) * a.w;
        float *pa = a.row(y), *pb = b.row(y), fy;
        for (int x = 0; x < a.w; ++x) lab_from_srgb(p[x], p[n + x], p[2 * n + x], fy, pa[x], pb[x]);
    });
}

void add_pair(SafeTensorsWriter& w, const std::string& name, const Plane& a, const Plane& b) {
    std::vector<float> v(a.v);
    v.insert(v.end(), b.v.begin(), b.v.end());
    w.add_f32(name, {2, a.h, a.w}, v);
}

// ---- the strength ----

// The Gaussian works on averages of this many pixels squared.
int cell_side(double sigma) { return std::max(1, static_cast<int>(std::nearbyint(sigma / 8.0))); }

int blur_radius(double sigma, int k) { return std::max(1, static_cast<int>(std::nearbyint(2.5 * sigma / k))); }

void blur_cells(Plane& cells, double sigma, int k) {
    Plane mid(cells.w, cells.h);
    const double sc = sigma / k;
    const int r = blur_radius(sigma, k);
    std::vector<float> g(2 * r + 1);
    double total = 0;
    for (int i = -r; i <= r; ++i) total += std::exp(-(i / sc) * (i / sc) / 2);
    for (int i = -r; i <= r; ++i) g[i + r] = static_cast<float>(std::exp(-(i / sc) * (i / sc) / 2) / total);
    rows(cells.h, [&](int y) {
        for (int x = 0; x < cells.w; ++x) {
            float acc = 0;
            for (int i = -r; i <= r; ++i) acc += cells.row(std::clamp(y + i, 0, cells.h - 1))[x] * g[i + r];
            mid.row(y)[x] = acc;
        }
    });
    rows(cells.h, [&](int y) {
        for (int x = 0; x < cells.w; ++x) {
            float acc = 0;
            for (int i = -r; i <= r; ++i) acc += mid.row(y)[std::clamp(x + i, 0, cells.w - 1)] * g[i + r];
            cells.row(y)[x] = acc;
        }
    });
}

// Bilinear enlargement, pixel centres aligned: pixel i of `out` lies between i0 and i1 of `in`.
void bilinear_at(int i, int in, int out, int& i0, int& i1, float& f) {
    const float s = std::max(0.0f, static_cast<float>(in) / static_cast<float>(out) * (static_cast<float>(i) + 0.5f) - 0.5f);
    i0 = std::min(static_cast<int>(s), in - 1);
    i1 = std::min(i0 + 1, in - 1);
    f = s - static_cast<float>(i0);
}

// ab = ab * gain + blur(soft - ab * gain): what is broader than sigma comes from the first pass, the detail from the tiles,
// which come out paler than the colour they were given.
void keep_broad(Plane& ab, const Enlarged& soft, double sigma, double gain_) {
    const float gain = static_cast<float>(gain_);
    const int k = cell_side(sigma);
    Plane cells((ab.w + k - 1) / k, (ab.h + k - 1) / k);
    rows(cells.h, [&](int cy) {
        std::vector<float> s(ab.w);
        std::vector<double> sum(cells.w);
        const int y1 = std::min(ab.h, (cy + 1) * k);
        for (int y = cy * k; y < y1; ++y) {
            soft.row(y, 0, ab.w, s.data());
            const float* p = ab.row(y);
            for (int x = 0; x < ab.w; ++x) sum[x / k] += s[x] - p[x] * gain;
        }
        for (int cx = 0; cx < cells.w; ++cx)
            cells.row(cy)[cx] = static_cast<float>(sum[cx] / ((y1 - cy * k) * (std::min(ab.w, (cx + 1) * k) - cx * k)));
    });
    blur_cells(cells, sigma, k);
    rows(ab.h, [&](int y) {
        int y0, y1, x0, x1;
        float fy, fx;
        bilinear_at(y, cells.h, ab.h, y0, y1, fy);
        const float *u = cells.row(y0), *d = cells.row(y1);
        float* p = ab.row(y);
        for (int x = 0; x < ab.w; ++x) {
            bilinear_at(x, cells.w, ab.w, x0, x1, fx);
            p[x] = p[x] * gain + (1 - fy) * ((1 - fx) * u[x0] + fx * u[x1]) + fy * ((1 - fx) * d[x0] + fx * d[x1]);
        }
    });
}

// The tiles added up with their weights, in whole numbers, so that their order does not matter.
struct Sum {
    static constexpr double kValue = 1 << 20, kWeight = 1 << 24;  // up to 9 tiles of a*b* up to 128 lie on one pixel
    int w = 0, h = 0;
    std::vector<int32_t> v;
    Sum() = default;
    Sum(int width, int height) : w(width), h(height), v(static_cast<size_t>(width) * height) {}
    int32_t* row(int y) { return v.data() + static_cast<size_t>(y) * w; }
    const int32_t* row(int y) const { return v.data() + static_cast<size_t>(y) * w; }
};
float mean_of(int32_t sum, int32_t weight) { return static_cast<float>(sum / Sum::kValue / (weight / Sum::kWeight)); }

// What keep_broad gives with only some of the tiles there: where none is, the first pass's colours.
class Preview {
public:
    Preview(int w, int h, const AdapterRecipe& r) : r_(r), k_(cell_side(r.keep_sigma)), cells_((w + k_ - 1) / k_, (h + k_ - 1) / k_) {}
    // How far a new tile changes the colours around it.
    int reach() const { return (blur_radius(r_.keep_sigma, k_) + 2) * k_; }
    // Something was added to the sum at (tx, ty), tw x th.
    void measure(const Sum& sum, const Sum& weight, const Enlarged& soft, int tx, int ty, int tw, int th) {
        const float gain = static_cast<float>(r_.keep_gain);
        // the cells the tile touches, measured again; the others stand
        const int cx0 = tx / k_, cy0 = ty / k_, cx1 = (tx + tw + k_ - 1) / k_, cy1 = (ty + th + k_ - 1) / k_;
        const int bx = cx0 * k_, bw = std::min(sum.w, cx1 * k_) - bx;
        rows(cy1 - cy0, [&](int i) {
            const int cy = cy0 + i, y1 = std::min(sum.h, (cy + 1) * k_);
            std::vector<float> s(bw);
            std::vector<double> acc(cx1 - cx0);
            for (int y = cy * k_; y < y1; ++y) {
                soft.row(y, bx, bw, s.data());
                const int32_t *p = sum.row(y) + bx, *w = weight.row(y) + bx;
                for (int x = 0; x < bw; ++x)
                    if (w[x] > 0) acc[x / k_] += covered(w[x]) * (s[x] - mean_of(p[x], w[x]) * gain);
            }
            for (int cx = cx0; cx < cx1; ++cx)
                cells_.row(cy)[cx] = static_cast<float>(acc[cx - cx0] / ((y1 - cy * k_) * (std::min(sum.w, (cx + 1) * k_) - cx * k_)));
        });
    }
    // The colours of the area at (x0, y0) as they are now.
    void draw(const Sum& sum, const Sum& weight, const Enlarged& soft, int x0, int y0, Plane& out) const {
        const float gain = static_cast<float>(r_.keep_gain);
        Plane broad = cells_;
        blur_cells(broad, r_.keep_sigma, k_);
        rows(out.h, [&](int y) {
            int i0, i1, j0, j1;
            float fy, fx;
            bilinear_at(y0 + y, broad.h, sum.h, i0, i1, fy);
            const float *u = broad.row(i0), *d = broad.row(i1);
            const int32_t *p = sum.row(y0 + y) + x0, *w = weight.row(y0 + y) + x0;
            float* o = out.row(y);
            soft.row(y0 + y, x0, out.w, o);
            for (int x = 0; x < out.w; ++x) {
                bilinear_at(x0 + x, broad.w, sum.w, j0, j1, fx);
                const float c = covered(w[x]);
                o[x] = (1 - c) * o[x] + (w[x] > 0 ? c * gain * mean_of(p[x], w[x]) : 0.0f) + (1 - fy) * ((1 - fx) * u[j0] + fx * u[j1]) +
                       fy * ((1 - fx) * d[j0] + fx * d[j1]);
            }
        });
    }

private:
    static float covered(int32_t w) { return std::min(1.0f, static_cast<float>(w / Sum::kWeight)); }
    const AdapterRecipe& r_;
    int k_;
    Plane cells_;  // soft - ab * gain, as far as tiles cover them
};

}  // namespace

struct AdapterColorProgress::State {
    // whose it is: another picture size, tiling or adapter starts anew
    std::string adapter;
    int width = 0, height = 0;
    bool fixed_tiles = false;
    Plane soft_a, soft_b;  // the first pass's colours
    Sum a, b, weight;      // the tiles so far
    std::vector<char> made;
};
AdapterColorProgress::AdapterColorProgress() = default;
AdapterColorProgress::~AdapterColorProgress() = default;

AdapterPlan adapter_plan(const AdapterRecipe& r, int width, int height, bool fixed_tiles) {
    SRUP_REQUIRE(width > 0 && height > 0, "colorize: empty picture");
    const bool enlarge = std::max(width, height) < r.min_long_side;
    const Axis ax = plan_axis(enlarge ? adapter_fit(r.min_long_side, width, width, height) : width, r, fixed_tiles),
               ay = plan_axis(enlarge ? adapter_fit(r.min_long_side, height, width, height) : height, r, fixed_tiles);
    return {adapter_padded(adapter_fit(r.first_long_side, width, width, height)),
            adapter_padded(adapter_fit(r.first_long_side, height, width, height)),
            adapter_padded(ax.tile), adapter_padded(ay.tile), static_cast<int>(ax.pos.size() * ay.pos.size())};
}

void adapter_first_size(const AdapterRecipe& r, int width, int height, int& w, int& h) {
    SRUP_REQUIRE(width > 0 && height > 0, "colorize: empty picture");
    w = adapter_fit(r.first_long_side, width, width, height), h = adapter_fit(r.first_long_side, height, width, height);
}

void adapter_colorize(Transformer& tr, Vae& vae, const AdapterRecipe& r, const float* rgb, int width, int height,
                      const AdapterColorizeOptions& o, float* ab, AdapterColorizeStats* stats) {
    SRUP_REQUIRE(width > 0 && height > 0, "colorize: empty picture");
    const bool guided = r.kind == AdapterKind::Guided;
    SRUP_REQUIRE(r.two_passes(), "colorize: the adapter has another recipe");
    SRUP_REQUIRE(guided ? o.first_ab && o.first_w > 0 && o.first_h > 0 && !o.first_only : !o.first_ab && !o.curve,
                 "colorize: the first pass's colours go with the recipe \"colorize-guided\", and only with it");
    Stopwatch total;
    AdapterColorizeStats st;

    // the picture to colour: neutral grey, small pictures enlarged
    Plane grey(width, height);
    rows(height, [&](int y) {
        const float* p = rgb + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x, p += 3)
            grey.row(y)[x] = std::clamp((p[0] + p[1] + p[2]) / 3.0f, 0.0f, 1.0f);
    });
    const bool enlarge = std::max(width, height) < r.min_long_side;
    if (enlarge) {
        Plane big(adapter_fit(r.min_long_side, width, width, height), adapter_fit(r.min_long_side, height, width, height));
        const Enlarged e(grey, big.w, big.h);
        rows(big.h, [&](int y) {
            e.row(y, 0, big.w, big.row(y));
            for (int x = 0; x < big.w; ++x) big.row(y)[x] = std::clamp(big.row(y)[x], 0.0f, 1.0f);
        });
        grey = std::move(big);
    }
    const int W = grey.w, H = grey.h;
    const Axis ax = plan_axis(W, r, o.fixed_tiles), ay = plan_axis(H, r, o.fixed_tiles);
    const int cols = static_cast<int>(ax.pos.size()), nrows = static_cast<int>(ay.pos.size());
    st.tiles = cols * nrows, st.tile_w = ax.tile, st.tile_h = ay.tile;

    // what a run before this one made, when it was cancelled
    std::unique_ptr<AdapterColorProgress::State> own;
    std::unique_ptr<AdapterColorProgress::State>& held = o.progress && !o.first_only ? o.progress->state : own;
    if (held && (held->adapter != o.adapter || held->width != width || held->height != height || held->fixed_tiles != o.fixed_tiles ||
                 held->made.size() != static_cast<size_t>(st.tiles)))
        held.reset();
    const bool going_on = held != nullptr;

    // 1: the whole picture, small and grey: the model chooses the colours
    int sw = o.first_w, sh = o.first_h;
    if (!guided) adapter_first_size(r, width, height, sw, sh);
    const int tile_px = o.first_only ? 0 : adapter_padded(ax.tile) * adapter_padded(ay.tile);
    AdapterStep step(tr, vae, static_cast<size_t>(guided ? tile_px : std::max(adapter_padded(sw) * adapter_padded(sh), tile_px)));
    check_cancel(current_cancel());
    Stopwatch part;
    if (!going_on) {
        auto s = std::make_unique<AdapterColorProgress::State>();
        s->adapter = o.adapter, s->width = width, s->height = height, s->fixed_tiles = o.fixed_tiles;
        s->soft_a = Plane(sw, sh), s->soft_b = Plane(sw, sh);
        if (guided) {
            const size_t n = s->soft_a.v.size();
            std::copy_n(o.first_ab, n, s->soft_a.v.begin());
            std::copy_n(o.first_ab + n, n, s->soft_b.v.begin());
        } else {
            const Plane small = reduce(grey, sw, sh, true);
            std::vector<float> x;
            x.reserve(small.v.size() * 3);
            for (int c = 0; c < 3; ++c)
                x.insert(x.end(), small.v.begin(), small.v.end());
            SafeTensorsWriter* d = o.dump ? &(*o.dump)["pass1"] : nullptr;
            step.run(x, sw, sh, r.first_t, d);
            chroma(x, s->soft_a, s->soft_b);
            if (d) add_pair(*d, "soft", s->soft_a, s->soft_b);
        }
        if (!o.first_only) s->a = Sum(W, H), s->b = Sum(W, H), s->weight = Sum(W, H), s->made.assign(st.tiles, 0);
        held = std::move(s);
    }
    const Plane &soft_a = held->soft_a, &soft_b = held->soft_b;
    st.first_s = part.seconds();
    if (o.first_only) {
        std::copy(soft_a.v.begin(), soft_a.v.end(), ab);
        std::copy(soft_b.v.begin(), soft_b.v.end(), ab + soft_a.v.size());
        if (o.on_step) o.on_step(1, 1);
        st.tiles = 0, st.model_s = step.seconds, st.total_s = total.seconds();
        if (stats) *stats = st;
        return;
    }

    // 2: tiles at the full size, each with those colours on it: the model fits them to the borders
    part.reset();
    const Enlarged big_a(soft_a, W, H), big_b(soft_b, W, H);
    Sum &A = held->a, &B = held->b, &weight = held->weight;
    Preview preview_a(W, H, r), preview_b(W, H, r);
    if (going_on && o.on_colors) preview_a.measure(A, weight, big_a, 0, 0, W, H), preview_b.measure(B, weight, big_b, 0, 0, W, H);
    for (int y0 = 0; o.on_colors && y0 < H; y0 += 512) {
        Plane pa(W, std::min(512, H - y0)), pb(W, pa.h);
        if (going_on) preview_a.draw(A, weight, big_a, 0, y0, pa), preview_b.draw(B, weight, big_b, 0, y0, pb);
        else rows(pa.h, [&](int y) { big_a.row(y0 + y, 0, W, pa.row(y)), big_b.row(y0 + y, 0, W, pb.row(y)); });
        o.on_colors({W, H, 0, y0, W, pa.h, pa.v.data(), pb.v.data()});
    }
    int done = 1 + static_cast<int>(std::count(held->made.begin(), held->made.end(), 1));
    if (o.on_step) o.on_step(done, st.tiles + 1);
    Plane fy(W, H);
    rows(H, [&](int y) {
        // a neutral grey has Y = its linear value (the matrix's middle row adds up to 1)
        for (int x = 0; x < W; ++x) fy.row(y)[x] = lab_f(srgb_lin(grey.row(y)[x]));
        for (int x = 0; o.curve && x < W; ++x) fy.row(y)[x] = curve_fy(*o.curve, fy.row(y)[x]);
    });
    grey = Plane();
    std::vector<float> gaps;
    const int tw = ax.tile, th = ay.tile;
    std::vector<int> order(st.tiles);
    std::iota(order.begin(), order.end(), 0);
    if (o.focus_x >= 0 && o.focus_y >= 0) {
        const double x = (o.focus_x + 0.5) * W / width, y = (o.focus_y + 0.5) * H / height;
        auto far = [&](int i) { return std::hypot(ax.pos[i % cols] + tw / 2.0 - x, ay.pos[i / cols] + th / 2.0 - y); };
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return far(i) < far(j); });
    }
    for (const int i : order) {
        if (held->made[i]) continue;
        check_cancel(current_cancel());
        const int ty = i / cols, tx = i % cols, y0 = ay.pos[ty], x0 = ax.pos[tx];
        const size_t n = static_cast<size_t>(tw) * th;
        std::vector<float> x(3 * n);
        rows(th, [&](int y) {
            std::vector<float> a(tw), b(tw);
            big_a.row(y0 + y, x0, tw, a.data());
            big_b.row(y0 + y, x0, tw, b.data());
            const float* f = fy.row(y0 + y) + x0;
            float* p = x.data() + static_cast<size_t>(y) * tw;
            for (int k = 0; k < tw; ++k) {
                float c[3];
                srgb_from_lab(f[k], a[k], b[k], c);
                p[k] = c[0], p[n + k] = c[1], p[2 * n + k] = c[2];
            }
        });
        SafeTensorsWriter* d = !o.dump                                      ? nullptr
                               : i == 0                                     ? &(*o.dump)["tile_corner"]
                               : i == nrows / 2 * cols + cols / 2 ? &(*o.dump)["tile_inner"]
                                                                            : nullptr;
        step.run(x, tw, th, r.tile_t, d);
        Plane a(tw, th), b(tw, th);
        chroma(x, a, b);
        if (d) add_pair(*d, "ab", a, b);
        // how far this tile is from what is there already
        for (int by = 0; by + 16 <= th; by += 16)
            for (int bx = 0; bx + 16 <= tw; bx += 16) {
                double da = 0, db = 0;
                bool all = true;
                for (int y = by; y < by + 16 && all; ++y)
                    for (int k = bx; k < bx + 16; ++k) {
                        const int32_t w = weight.row(y0 + y)[x0 + k];
                        if (w <= Sum::kWeight / 2) {
                            all = false;
                            break;
                        }
                        da += mean_of(A.row(y0 + y)[x0 + k], w) - a.row(y)[k], db += mean_of(B.row(y0 + y)[x0 + k], w) - b.row(y)[k];
                    }
                if (all) gaps.push_back(static_cast<float>(std::hypot(da, db) / 256.0));
            }
        const std::vector<float> wy = ramp(th, ty > 0, ty + 1 < nrows, r.tile_overlap), wx = ramp(tw, tx > 0, tx + 1 < cols, r.tile_overlap);
        rows(th, [&](int y) {
            int32_t *pa = A.row(y0 + y) + x0, *pb = B.row(y0 + y) + x0, *pw = weight.row(y0 + y) + x0;
            for (int k = 0; k < tw; ++k) {
                const double w = std::max(wy[y] * wx[k], 1e-3f);
                pa[k] += static_cast<int32_t>(std::lrint(a.row(y)[k] * w * Sum::kValue));
                pb[k] += static_cast<int32_t>(std::lrint(b.row(y)[k] * w * Sum::kValue));
                pw[k] += static_cast<int32_t>(std::lrint(w * Sum::kWeight));
            }
        });
        held->made[i] = 1;
        if (o.on_colors) {
            const int m = preview_a.reach(), px = std::max(0, x0 - m), py = std::max(0, y0 - m);
            Plane pa(std::min(W, x0 + tw + m) - px, std::min(H, y0 + th + m) - py), pb(pa.w, pa.h);
            preview_a.measure(A, weight, big_a, x0, y0, tw, th), preview_a.draw(A, weight, big_a, px, py, pa);
            preview_b.measure(B, weight, big_b, x0, y0, tw, th), preview_b.draw(B, weight, big_b, px, py, pb);
            o.on_colors({W, H, px, py, pa.w, pa.h, pa.v.data(), pb.v.data()});
        }
        ++done;
        if (o.on_step) o.on_step(done, st.tiles + 1);
    }
    const std::unique_ptr<AdapterColorProgress::State> last = std::move(held);  // from here on it is used up
    auto finished = [&](Sum& sum) {
        Plane p(W, H);
        rows(H, [&](int y) {
            for (int x = 0; x < W; ++x) p.row(y)[x] = mean_of(sum.row(y)[x], weight.row(y)[x]);
        });
        std::vector<int32_t>().swap(sum.v);
        return p;
    };
    Plane final_a = finished(A), final_b = finished(B);
    if (o.dump) {
        SafeTensorsWriter& w = (*o.dump)["whole"];
        add_pair(w, "ab_blended", final_a, final_b);
        Plane ea(W, H), eb(W, H);
        rows(H, [&](int y) { big_a.row(y, 0, W, ea.row(y)), big_b.row(y, 0, W, eb.row(y)); });
        add_pair(w, "soft_enlarged", ea, eb);
        w.add_f32("left", {cols}, std::vector<float>(ax.pos.begin(), ax.pos.end()));
        w.add_f32("top", {nrows}, std::vector<float>(ay.pos.begin(), ay.pos.end()));
    }

    // 3: the strength
    keep_broad(final_a, big_a, r.keep_sigma, r.keep_gain);
    keep_broad(final_b, big_b, r.keep_sigma, r.keep_gain);
    if (enlarge) final_a = reduce(final_a, width, height, false), final_b = reduce(final_b, width, height, false);
    if (o.dump) add_pair((*o.dump)["whole"], "ab_final", final_a, final_b);
    std::copy(final_a.v.begin(), final_a.v.end(), ab);
    std::copy(final_b.v.begin(), final_b.v.end(), ab + final_a.v.size());
    st.tiles_s = part.seconds();
    st.model_s = step.seconds;
    st.total_s = total.seconds();
    if (!gaps.empty()) {
        double sum = 0;
        for (float g : gaps) sum += g;
        st.gap_mean = sum / static_cast<double>(gaps.size());
        const auto p = gaps.begin() + static_cast<std::ptrdiff_t>(gaps.size() * 9 / 10);
        std::nth_element(gaps.begin(), p, gaps.end());
        st.gap_p90 = *p;
    }
    if (stats) *stats = st;
}

}  // namespace srup
