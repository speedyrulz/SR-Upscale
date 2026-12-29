// The selection network (selection_net.h).
//
// The encoder (Hiera): patches of 7 x 7 pixels, one every 4 (256 x 256 cells), then 12 blocks in four stages of 96, 192, 384 and 768
// channels; the first block of a later stage halves the sides. A block: LayerNorm, attention inside windows (three times over the
// whole map), LayerNorm, two matrices with a GELU between them; each half added to what came in.
//   maps: the stages' ends at 256, 128 and 64 cells through a matrix each; the one of 32 cells enlarged and added to that of 64
// The click: the point's position in random Fourier features is one of 8 tokens (2 of the network's own for the score, 4 for the
// areas, the point, and one that fills up). Two layers and a last step of attention: among the tokens, from the tokens to the map of
// 64 cells, and from that map to the tokens. The map, doubled twice with the two larger ones added, times a vector that each area's
// token gives, is that area.
#include "selection_net.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

#include "device.h"
#include "gemm.h"
#include "parallel.h"
#include "safetensors.h"
#include "selection_net_kernels.h"
#include "skin_finder_kernels.h"
#include "with_room.h"

namespace srup {

namespace {

constexpr int kPicture = 1024;
constexpr int kPatch = 96;                    // channels of the first stage, and of every head of attention in the encoder
constexpr int kWide = 256;                    // channels of the decoder
constexpr int kGrid = 64, kCells = kGrid * kGrid;  // the map that the click asks
constexpr int kTokens = 8;
constexpr int kHeads = 8;                     // in the decoder
constexpr size_t kMaps[3] = {size_t{256} * 256 * 32, size_t{128} * 128 * 64, size_t{kCells} * kWide};
constexpr size_t kValues = kMaps[0] + kMaps[1] + kMaps[2];

struct Block {
    int in, out;       // channels
    int side, window;  // cells, as it comes in; the whole map is a window too
    bool halve;
};
constexpr Block kBlocks[12] = {{96, 96, 256, 8, false},   {96, 192, 256, 8, true},   {192, 192, 128, 4, false}, {192, 384, 128, 4, true},
                               {384, 384, 64, 14, false}, {384, 384, 64, 64, false}, {384, 384, 64, 14, false}, {384, 384, 64, 64, false},
                               {384, 384, 64, 14, false}, {384, 384, 64, 64, false}, {384, 768, 64, 14, true},  {768, 768, 32, 7, false}};
// Values that go through a block at once: as many windows as fit, or rows. All of 25 windows of 14 x 14 cells at 384 channels.
constexpr int kAtOnce = 70 * 70 * 384;

struct Linear {
    const float *w = nullptr, *b = nullptr;  // a LayerNorm: its gain and bias
    int in = 0, out = 0;
};

int threads() { return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)); }

// The shares of the source pixels in each new one, as PIL calculates them (precompute_coeffs, normalize_coeffs_8bpc).
constexpr int kBits = 22;
struct Taps {
    int most = 0;  // shares of one pixel
    std::vector<int> first, count, share;
    Taps(int from, int to, Shrink how) : first(static_cast<size_t>(to)), count(static_cast<size_t>(to)) {
        const double scale = static_cast<double>(from) / to, unit = std::max(scale, 1.0), narrow = 1.0 / unit;
        const double wide = unit * (how == Shrink::Area ? 0.5 : how == Shrink::Bicubic ? 2.0 : 1.0);
        const auto weight = [&](double x) {
            if (how == Shrink::Area) return x > -0.5 && x <= 0.5 ? 1.0 : 0.0;
            x = std::abs(x);
            if (how == Shrink::Bilinear) return std::max(0.0, 1.0 - x);
            return x < 1.0 ? (1.5 * x - 2.5) * x * x + 1.0 : x < 2.0 ? (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5 : 0.0;
        };
        most = static_cast<int>(std::ceil(wide)) * 2 + 1;
        share.assign(static_cast<size_t>(to) * most, 0);
        std::vector<double> k(static_cast<size_t>(most));
        for (int i = 0; i < to; ++i) {
            const double c = (i + 0.5) * scale;
            const int a = std::max(static_cast<int>(c - wide + 0.5), 0), n = std::min(static_cast<int>(c + wide + 0.5), from) - a;
            double sum = 0.0;
            for (int j = 0; j < n; ++j) sum += k[static_cast<size_t>(j)] = weight((j + a - c + 0.5) * narrow);
            for (int j = 0; j < n; ++j) {
                const double v = k[static_cast<size_t>(j)] / sum * (1 << kBits);
                share[static_cast<size_t>(i) * most + j] = static_cast<int>(v < 0.0 ? v - 0.5 : v + 0.5);
            }
            first[static_cast<size_t>(i)] = a, count[static_cast<size_t>(i)] = n;
        }
    }
};
uint8_t byte_of(int sum) { return static_cast<uint8_t>(std::clamp(sum >> kBits, 0, 255)); }

// One row of C channels resized.
template <int C>
void squeeze_row(const uint8_t* s, const Taps& t, int to, uint8_t* d) {
    for (int x = 0; x < to; ++x, d += C) {
        const int* k = t.share.data() + static_cast<size_t>(x) * t.most;
        const uint8_t* p = s + static_cast<size_t>(t.first[static_cast<size_t>(x)]) * C;
        int sum[C];
        for (int c = 0; c < C; ++c) sum[c] = 1 << (kBits - 1);
        for (int j = 0; j < t.count[static_cast<size_t>(x)]; ++j, p += C)
            for (int c = 0; c < C; ++c) sum[c] += p[c] * k[j];
        for (int c = 0; c < C; ++c) d[c] = byte_of(sum[c]);
    }
}

// The shares of the 7 lines of the encoder's coarse grid in each of its 256: bicubic (a = -0.75), the ends repeated.
std::vector<float> cubic_shares() {
    std::vector<float> r(static_cast<size_t>(SelectionNet::kSide) * 7, 0.0f);
    constexpr double a = -0.75;
    for (int i = 0; i < SelectionNet::kSide; ++i) {
        const double at = (i + 0.5) * 7 / SelectionNet::kSide - 0.5, base = std::floor(at);
        for (int k = -1; k <= 2; ++k) {
            const double d = std::abs(at - base - k);
            const double w = d <= 1 ? ((a + 2) * d - (a + 3)) * d * d + 1 : ((a * d - 5 * a) * d + 8 * a) * d - 4 * a;
            r[static_cast<size_t>(i) * 7 + std::clamp(static_cast<int>(base) + k, 0, 6)] += static_cast<float>(w);
        }
    }
    return r;
}

// The place (x, y), 0..1, in the network's random Fourier features: `fourier` [2, 128], out 256 values.
void place(const std::vector<float>& fourier, float x, float y, float* out) {
    constexpr int kHalf = kWide / 2;
    constexpr float kTurn = 6.283185307179586f;
    for (int i = 0; i < kHalf; ++i) {
        const float a = kTurn * ((2 * x - 1) * fourier[static_cast<size_t>(i)] + (2 * y - 1) * fourier[static_cast<size_t>(kHalf + i)]);
        out[i] = std::sin(a), out[kHalf + i] = std::cos(a);
    }
}

}  // namespace

std::vector<uint8_t> selection_copy(const uint8_t* rgb, int w, int h, size_t stride, bool gray, int side, Shrink how) {
    const size_t c = gray ? 1 : 3, line = static_cast<size_t>(side) * c;
    const Taps tx(w, side, how), ty(h, side, how);
    std::vector<uint8_t> narrow(static_cast<size_t>(h) * line), out(static_cast<size_t>(side) * side * 3);
    constexpr int kRows = 16;  // of the photo, for a thread at a time
    parallel_strided((h + kRows - 1) / kRows, threads(), [&](int part) {
        std::vector<uint8_t> l(gray ? static_cast<size_t>(w) : 0);
        for (int y = part * kRows; y < std::min(h, (part + 1) * kRows); ++y) {
            const uint8_t* s = rgb + static_cast<size_t>(y) * stride;
            uint8_t* d = narrow.data() + static_cast<size_t>(y) * line;
            if (gray) {
                for (size_t x = 0; x < l.size(); ++x, s += 3) l[x] = static_cast<uint8_t>((s[0] * 19595 + s[1] * 38470 + s[2] * 7471 + 0x8000) >> 16);
                squeeze_row<1>(l.data(), tx, side, d);
            } else {
                squeeze_row<3>(s, tx, side, d);
            }
        }
    });
    parallel_strided(side, threads(), [&](int y) {
        std::vector<int> sum(line, 1 << (kBits - 1));
        for (int j = 0; j < ty.count[static_cast<size_t>(y)]; ++j) {
            const uint8_t* s = narrow.data() + static_cast<size_t>(ty.first[static_cast<size_t>(y)] + j) * line;
            const int k = ty.share[static_cast<size_t>(y) * ty.most + j];
            for (size_t x = 0; x < line; ++x) sum[x] += s[x] * k;
        }
        uint8_t* d = out.data() + static_cast<size_t>(y) * side * 3;
        for (size_t x = 0; x < static_cast<size_t>(side) * 3; ++x) d[x] = byte_of(sum[gray ? x / 3 : x]);
    });
    return out;
}

struct SelectionNet::Impl {
    DeviceBuffer weights;
    std::map<std::string, Linear> parts;
    // calculated when the file is loaded: the lines and shares of the patches' places, the places of the map of 64 x 64
    const float *lines = nullptr, *share = nullptr, *window = nullptr, *grid = nullptr, *no_mask = nullptr;
    std::vector<float> fourier, tokens;  // [2, 128]; the tokens as they come in [8, 256], but for the place of the click
    Gemm gemm{0};
    cudaStream_t s = nullptr;

    // Working memory of one call, cut into pieces.
    struct Work {
        DeviceBuffer buf;
        explicit Work(std::initializer_list<std::pair<float**, size_t>> list) {
            size_t total = 0;
            for (const auto& [p, n] : list) total += (n + 63) / 64 * 64;
            buf.alloc(total * sizeof(float));
            float* at = buf.as<float>();
            for (const auto& [p, n] : list) *p = at, at += (n + 63) / 64 * 64;
        }
    };

    const Linear& part(const std::string& name) const { return parts.at(name); }

    enum class Then { Nothing, Relu, Gelu };
    // y [rows, out] = x [rows, in] w + b, and what is to come then
    void linear(const std::string& name, const float* x, float* y, int rows, Then then = Then::Nothing) {
        const Linear& l = part(name);
        GemmDesc d;
        d.M = rows, d.N = l.out, d.K = l.in;
        d.A = reinterpret_cast<const bf16*>(x), d.lda = l.in;
        d.B = reinterpret_cast<const bf16*>(l.w), d.ldb = l.out, d.trans_b = false;
        d.C = y, d.ldc = l.out, d.in = InType::F32, d.out = OutType::F32;
        gemm.run(d, s);
        if (then == Then::Gelu) selection_gelu(y, rows, l.out, l.b, s);
        else skin_bias(y, rows, l.out, l.b, then == Then::Relu, s);
    }
    void norm(const std::string& name, const float* x, int side, int window_, int first, int rows, float* y, float eps) {
        const Linear& l = part(name);
        selection_norm(x, side, window_, first, rows, l.out, l.w, l.b, eps, y, s);
    }

    struct Look {
        float *x, *other, *a, *wide, *half;
    };
    // The map w.x through a block; one that halves it leaves it in w.other, and the two change places.
    void block(int i, Look& w) {
        const Block& b = kBlocks[i];
        const std::string p = "b" + std::to_string(i) + ".";
        const int cells = b.window * b.window, across = (b.side + b.window - 1) / b.window, windows = across * across;
        const int less = b.halve ? 2 : 1, left = cells / (less * less), side = b.side / less;
        const int step = std::max(1, kAtOnce / (cells * b.out));
        constexpr float kEps = 1e-6f;
        for (int at = 0; at < windows; at += step) {
            const int n = std::min(step, windows - at), rows = n * cells;
            norm(p + "norm1", w.x, b.side, b.window, at * cells, rows, w.a, kEps);
            linear(p + "qkv", w.a, w.wide, rows);
            const float *q = w.wide, *skip = nullptr;
            int ldq = 3 * b.out;
            if (b.halve) {
                float *all = w.wide + static_cast<size_t>(rows) * ldq, *q2 = w.half + static_cast<size_t>(n) * left * b.out;
                linear(p + "skip", w.a, all, rows);
                selection_halve(all, b.out, b.window, n, b.out, w.half, s);
                selection_halve(w.wide, ldq, b.window, n, b.out, q2, s);
                skip = w.half, q = q2, ldq = b.out;
            }
            selection_attention(q, ldq, w.wide + b.out, w.wide + 2 * b.out, 3 * b.out, n, b.out / kPatch, kPatch, left, cells, w.a, s);
            linear(p + "out", w.a, w.wide, n * left);
            selection_back(w.wide, skip, side, b.window / less, at * left, n * left, b.out, b.halve ? w.other : w.x, s);
        }
        if (b.halve) std::swap(w.x, w.other);
        for (int at = 0, rows = side * side; at < rows; at += kAtOnce / b.out) {
            const int n = std::min(kAtOnce / b.out, rows - at);
            norm(p + "norm2", w.x, side, side, at, n, w.a, kEps);
            linear(p + "up", w.a, w.wide, n, Then::Gelu);
            linear(p + "down", w.wide, w.a, n);
            selection_back(w.a, nullptr, side, side, at, n, b.out, w.x, s);
        }
    }

    void download(const float* from, size_t n, float* to) {
        SRUP_CUDA(cudaMemcpyAsync(to, from, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    }

    // The picture (selection_copy's) -> the three maps
    void look(const std::vector<uint8_t>& picture, float* maps) {
        Look w{};
        const size_t first = static_cast<size_t>(kSide) * kSide * kPatch, second = first / 2;  // the maps of the first two stages
        const Work work({{&w.x, first}, {&w.other, second}, {&w.a, kAtOnce}, {&w.wide, size_t{4} * kAtOnce}, {&w.half, kAtOnce / 2}});
        SRUP_CUDA(cudaMemcpyAsync(w.wide, picture.data(), picture.size(), cudaMemcpyHostToDevice, s));
        const Linear& patch = part("patch");
        selection_patches(reinterpret_cast<const uint8_t*>(w.wide), kSide, kPatch, patch.w, patch.b, lines, share, window, w.x, s);
        block(0, w);
        linear("map256", w.x, w.wide, kSide * kSide);
        download(w.wide, kMaps[0], maps);
        block(1, w), block(2, w);
        linear("map128", w.x, w.wide, kSide * kSide / 4);
        download(w.wide, kMaps[1], maps + kMaps[0]);
        for (int i = 3; i < 10; ++i) block(i, w);
        float* map64 = w.x + static_cast<size_t>(kCells) * 384;  // behind the map of this stage, where the first one was
        linear("map64", w.x, map64, kCells);
        block(10, w), block(11, w);
        linear("map32", w.x, w.a, kCells / 4);
        skin_double_add(w.a, map64, 1, kGrid / 2, kWide, w.wide, s);
        download(w.wide, kMaps[2], maps + kMaps[0] + kMaps[1]);
        SRUP_CUDA(cudaStreamSynchronize(s));
    }

    struct Ask {
        float *map256, *map128, *keys, *placed, *t[4], *o, *queries, *first, *sum, *small;
    };
    void sum(const float* a, const float* b, size_t rows, float* y) {
        SRUP_CUDA(cudaMemcpyAsync(y, a, rows * kWide * sizeof(float), cudaMemcpyDeviceToDevice, s));
        skin_add(y, b, nullptr, rows * kWide, s);
    }
    // o [nq, 256] = the attention of q's rows to those of k and v
    void attend(const std::string& name, Ask& w, const float* q, int nq, const float* k, const float* v, int nk) {
        const int inner = part(name + ".q").out;
        linear(name + ".q", q, w.t[0], nq);
        linear(name + ".k", k, w.t[1], nk);
        linear(name + ".v", v, w.t[2], nk);
        selection_attention(w.t[0], inner, w.t[1], w.t[2], inner, 1, kHeads, inner / kHeads, nq, nk, w.t[3], s);
        linear(name + ".o", w.t[3], w.o, nq);
    }
    // x = norm(x + o)
    void settle(const std::string& name, Ask& w, float* x, int rows) {
        skin_add(w.o, x, nullptr, static_cast<size_t>(rows) * kWide, s);
        norm(name, w.o, kGrid, kGrid, 0, rows, x, 1e-5f);
    }

    // first: the tokens as they come in. maps: kAreas x kSide x kSide, in the network's order; score: before the sigmoid
    void ask(const Photo& photo, const std::vector<float>& first, float* maps, float* score) {
        Ask w{};
        constexpr size_t kInner = kMaps[2] / 2, kFew = size_t{kTokens} * kWide;
        // the four t in a row are also the map before it doubles for the last time (128 x 128 cells of 128 values)
        const Work work({{&w.map256, kMaps[0]}, {&w.map128, kMaps[1]}, {&w.keys, kMaps[2]}, {&w.placed, kMaps[2]}, {&w.t[0], kInner},
                         {&w.t[1], kInner}, {&w.t[2], kInner}, {&w.t[3], kInner}, {&w.o, kMaps[2]}, {&w.queries, kFew}, {&w.first, kFew},
                         {&w.sum, kFew}, {&w.small, kFew}});
        SRUP_CUDA(cudaMemcpyAsync(w.map256, photo.values.data(), kValues * sizeof(float), cudaMemcpyHostToDevice, s));
        SRUP_CUDA(cudaMemcpyAsync(w.first, first.data(), kFew * sizeof(float), cudaMemcpyHostToDevice, s));
        SRUP_CUDA(cudaMemcpyAsync(w.queries, w.first, kFew * sizeof(float), cudaMemcpyDeviceToDevice, s));
        skin_bias(w.keys, kCells, kWide, no_mask, false, s);
        for (int i = 0; i < 2; ++i) {
            const std::string p = "d" + std::to_string(i) + ".";
            if (i == 0) {  // the first layer looks at the tokens as they are, and forgets them
                attend(p + "self", w, w.queries, kTokens, w.queries, w.queries, kTokens);
                norm(p + "norm1", w.o, kGrid, kGrid, 0, kTokens, w.queries, 1e-5f);
            } else {
                sum(w.queries, w.first, kTokens, w.sum);
                attend(p + "self", w, w.sum, kTokens, w.sum, w.queries, kTokens);
                settle(p + "norm1", w, w.queries, kTokens);
            }
            sum(w.queries, w.first, kTokens, w.sum);
            sum(w.keys, grid, kCells, w.placed);
            attend(p + "read", w, w.sum, kTokens, w.placed, w.keys, kCells);
            settle(p + "norm2", w, w.queries, kTokens);
            linear(p + "up", w.queries, w.t[0], kTokens, Then::Relu);
            linear(p + "down", w.t[0], w.o, kTokens);
            settle(p + "norm3", w, w.queries, kTokens);
            sum(w.queries, w.first, kTokens, w.sum);
            attend(p + "write", w, w.placed, kCells, w.sum, w.queries, kTokens);
            settle(p + "norm4", w, w.keys, kCells);
        }
        sum(w.queries, w.first, kTokens, w.sum);
        sum(w.keys, grid, kCells, w.placed);
        attend("last", w, w.sum, kTokens, w.placed, w.keys, kCells);
        settle("last.norm", w, w.queries, kTokens);

        float* const map = w.placed;  // 128 x 128 x 64 from here on
        linear("grow1", w.keys, w.o, kCells);
        selection_grow(w.o, kGrid, 64, w.map128, map, s);
        norm("grow.norm", map, 2 * kGrid, 2 * kGrid, 0, 4 * kCells, map, 1e-6f);
        selection_gelu(map, 4 * kCells, 64, nullptr, s);
        linear("grow2", map, w.t[0], 4 * kCells);
        // three matrices each for the areas' vectors and for the scores
        const auto head = [&](const std::string& name, int token, float* y) {
            linear(name + ".0", w.queries + static_cast<size_t>(token) * kWide, w.small, 1, Then::Relu);
            linear(name + ".1", w.small, w.small + kWide, 1, Then::Relu);
            linear(name + ".2", w.small + kWide, y, 1);
        };
        for (int i = 0; i < kAreas; ++i) head("area" + std::to_string(i + 1), 3 + i, w.sum + static_cast<size_t>(i) * 32);
        head("score", 1, w.first);
        selection_areas(w.t[0], 2 * kGrid, w.map256, w.sum, w.o, s);
        download(w.o, static_cast<size_t>(kAreas) * kSide * kSide, maps);
        download(w.first, kAreas, score);
        SRUP_CUDA(cudaStreamSynchronize(s));
    }
};

SelectionNet::SelectionNet(const std::filesystem::path& path, int device) : impl_(std::make_unique<Impl>()), device_(device) {
    const SafeTensors st(path);
    const auto meta = [&](const char* key) {
        const auto it = st.metadata().find(key);
        return it == st.metadata().end() ? std::string() : it->second;
    };
    if (meta("srup.kind") != "selection") throw std::runtime_error("not a selection model (metadata srup.kind is not \"selection\")");
    if (meta("srup.format") != "1") throw std::runtime_error("unsupported selection model format \"" + meta("srup.format") + "\"");
    id_ = meta("id");
    const auto read = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const TensorInfo* t = st.find(name);
        if (!t) throw std::runtime_error("tensor " + name + " missing");
        if (t->shape != shape) throw std::runtime_error(name + " has shape " + t->shape_str());
        return st.read_f32(name);
    };
    // every layer with its size: a file that differs is refused here. in 0: a LayerNorm.
    struct Shape {
        std::string name;
        int in, out;
    };
    std::vector<Shape> shapes = {{"patch", 7 * 7 * 3, kPatch}, {"map256", 96, 32}, {"map128", 192, 64}, {"map64", 384, kWide}, {"map32", 768, kWide},
                                 {"grow1", kWide, 4 * 64}, {"grow.norm", 0, 64}, {"grow2", 64, 4 * 32}, {"last.norm", 0, kWide}};
    for (size_t i = 0; i < std::size(kBlocks); ++i) {
        const Block& b = kBlocks[i];
        const std::string p = "b" + std::to_string(i) + ".";
        shapes.insert(shapes.end(), {{p + "norm1", 0, b.in}, {p + "qkv", b.in, 3 * b.out}, {p + "out", b.out, b.out},
                                     {p + "norm2", 0, b.out}, {p + "up", b.out, 4 * b.out}, {p + "down", 4 * b.out, b.out}});
        if (b.halve) shapes.push_back({p + "skip", b.in, b.out});
    }
    const auto attention = [&](const std::string& n, int inner) {
        shapes.insert(shapes.end(), {{n + ".q", kWide, inner}, {n + ".k", kWide, inner}, {n + ".v", kWide, inner}, {n + ".o", inner, kWide}});
    };
    for (const std::string p : {"d0.", "d1."}) {
        attention(p + "self", kWide), attention(p + "read", kWide / 2), attention(p + "write", kWide / 2);
        for (const char* n : {"norm1", "norm2", "norm3", "norm4"}) shapes.push_back({p + n, 0, kWide});
        shapes.insert(shapes.end(), {{p + "up", kWide, 8 * kWide}, {p + "down", 8 * kWide, kWide}});
    }
    attention("last", kWide / 2);
    const auto head = [&](const std::string& n, int out) {
        shapes.insert(shapes.end(), {{n + ".0", kWide, kWide}, {n + ".1", kWide, kWide}, {n + ".2", kWide, out}});
    };
    head("area1", 32), head("area2", 32), head("area3", 32), head("score", kAreas);

    std::vector<float> all;
    const auto add = [&](const std::vector<float>& v) {
        const size_t begin = (all.size() + 63) / 64 * 64;
        all.resize(begin);
        all.insert(all.end(), v.begin(), v.end());
        return begin;
    };
    std::vector<std::pair<size_t, size_t>> at;
    for (const Shape& l : shapes) {
        const size_t w = add(read(l.name + ".w", l.in ? std::vector<int64_t>{l.in, l.out} : std::vector<int64_t>{l.out}));
        at.emplace_back(w, add(read(l.name + ".b", {l.out})));
    }
    Impl& m = *impl_;
    // the tokens as they come in, but for the place of the click
    m.fourier = read("fourier", {2, kWide / 2});
    m.tokens = read("tokens", {kTokens - 2, kWide});
    for (const char* name : {"point", "padding"}) {
        const std::vector<float> v = read(name, {kWide});
        m.tokens.insert(m.tokens.end(), v.begin(), v.end());
    }
    const size_t no_mask = add(read("no_mask", {kWide})), window = add(read("place.window", {8 * 8, kPatch}));
    // The places of the encoder's patches: its grid of 7 x 7 enlarged along the rows here; along the columns with the same shares
    // where the patches are made, since all of it would be 25 MB. The places of the map that a click asks: complete.
    const std::vector<float> coarse = read("place.grid", {7 * 7, kPatch}), share = cubic_shares();
    std::vector<float> lines(size_t{7} * kSide * kPatch, 0.0f), grid(kMaps[2]);
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < kSide; ++x)
            for (int k = 0; k < 7; ++k)
                for (int c = 0; c < kPatch; ++c) {
                    const float v = coarse[(static_cast<size_t>(y) * 7 + k) * kPatch + c];
                    lines[(static_cast<size_t>(y) * kSide + x) * kPatch + c] += share[static_cast<size_t>(x) * 7 + k] * v;
                }
    for (int i = 0; i < kCells; ++i)
        place(m.fourier, (i % kGrid + 0.5f) / kGrid, (i / kGrid + 0.5f) / kGrid, grid.data() + static_cast<size_t>(i) * kWide);
    const size_t at_lines = add(lines), at_share = add(share), at_grid = add(grid);

    GrowthGate gate(device_);  // no upscaler allocates meanwhile
    SpillGuard spill_guard;
    m.weights = upload_vec(all);
    const float* base = m.weights.as<float>();
    for (size_t i = 0; i < shapes.size(); ++i) m.parts[shapes[i].name] = Linear{base + at[i].first, base + at[i].second, shapes[i].in, shapes[i].out};
    m.no_mask = base + no_mask, m.window = base + window, m.lines = base + at_lines, m.share = base + at_share, m.grid = base + at_grid;
    SRUP_CUDA(cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking));
    add_other_bytes(device_, static_cast<long long>(m.weights.bytes()));
}

SelectionNet::~SelectionNet() {
    if (impl_->s) {
        cudaStreamSynchronize(impl_->s);
        cudaStreamDestroy(impl_->s);
        add_other_bytes(device_, -static_cast<long long>(impl_->weights.bytes()));
    }
}

size_t SelectionNet::weight_bytes() const { return impl_->weights.bytes(); }

SelectionNet::Photo SelectionNet::prepare(const uint8_t* rgb, int width, int height, size_t stride, bool gray) {
    const std::vector<uint8_t> picture = selection_copy(rgb, width, height, stride, gray, kPicture);
    Photo photo;
    photo.values.resize(kValues);
    with_room(device_, impl_->s, [&] { impl_->look(picture, photo.values.data()); });
    return photo;
}

SelectionNet::Click SelectionNet::click(const Photo& photo, float x, float y, float* maps) {
    if (photo.values.size() != kValues) throw std::invalid_argument("selection model: the photo is not prepared");
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> first = impl_->tokens, at(kWide);
    place(impl_->fourier, x, y, at.data());
    float* point = first.data() + size_t{kTokens - 2} * kWide;
    for (int i = 0; i < kWide; ++i) point[i] += at[static_cast<size_t>(i)];
    constexpr size_t kMap = static_cast<size_t>(kSide) * kSide;
    std::vector<float> found(kAreas * kMap);
    float score[kAreas];
    with_room(device_, impl_->s, [&] { impl_->ask(photo, first, found.data(), score); });

    std::array<size_t, kAreas> inside{};
    std::array<int, kAreas> order{};
    for (int i = 0; i < kAreas; ++i) {
        const float* m = found.data() + i * kMap;
        order[static_cast<size_t>(i)] = i;
        inside[static_cast<size_t>(i)] = static_cast<size_t>(std::count_if(m, m + kMap, [](float v) { return v > 0; }));
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return inside[static_cast<size_t>(a)] < inside[static_cast<size_t>(b)]; });
    Click r;
    for (int i = 0; i < kAreas; ++i) {
        const int o = order[static_cast<size_t>(i)];
        std::copy_n(found.data() + o * kMap, kMap, maps + i * kMap);
        r.share[i] = static_cast<float>(inside[static_cast<size_t>(o)]) / kMap;
        r.score[i] = 1.0f / (1.0f + std::exp(-score[o]));
    }
    r.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return r;
}

}  // namespace srup
