#include "stroke_colors.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

#include "cielab.h"

namespace srup {

namespace {

// Threads that wait between the many short loops here; starting them for each would take longer than the loops.
class Crew {
public:
    Crew() {
        const int n = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)) - 1;
        threads_.reserve(n);
        try {
            for (int k = 0; k < n; ++k) threads_.emplace_back([this, k] { work(k + 1); });
        } catch (...) {  // fewer do it too
        }
        size_ = static_cast<int>(threads_.size()) + 1;
    }
    ~Crew() {
        {
            std::lock_guard lk(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;

    // fn(from, to) for parts of [0, n), all at the same time; what a part computes must not depend on where it begins.
    template <typename F>
    void parts(int n, F&& fn) {
        const std::function<void(int)> job = [&](int k) {
            const int a = static_cast<int>(static_cast<long long>(n) * k / size_), b = static_cast<int>(static_cast<long long>(n) * (k + 1) / size_);
            if (a < b) fn(a, b);
        };
        if (size_ == 1) return job(0);
        {
            std::lock_guard lk(m_);
            job_ = &job, left_ = size_ - 1, first_ = nullptr, ++round_;
        }
        wake_.notify_all();
        std::exception_ptr mine;
        try {
            job(0);
        } catch (...) {
            mine = std::current_exception();
        }
        std::unique_lock lk(m_);
        done_.wait(lk, [&] { return left_ == 0; });
        job_ = nullptr;
        if (!mine) mine = first_;
        lk.unlock();
        if (mine) std::rethrow_exception(mine);
    }

private:
    void work(int k) {
        unsigned long long seen = 0;
        std::unique_lock lk(m_);
        for (;;) {
            wake_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            const auto* job = job_;
            const bool in = k < size_;
            lk.unlock();
            std::exception_ptr e;
            try {
                if (in && job) (*job)(k);
            } catch (...) {
                e = std::current_exception();
            }
            lk.lock();
            if (e && !first_) first_ = e;
            if (in && --left_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> threads_;
    int size_ = 1;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(int)>* job_ = nullptr;
    int left_ = 0;
    unsigned long long round_ = 0;
    bool stop_ = false;
    std::exception_ptr first_;
};

float fade(float v, float lo, float hi) {
    const float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Memory of the planes: dozens of the same size, one after the other. While a PlanePool lives on this thread, what one leaves is the next one's: new
// pages cost more than most of the loops here.
class PlanePool {
public:
    PlanePool() : before_(current) { current = this; }
    ~PlanePool() {
        current = before_;
        for (auto& [bytes, p] : free_) ::operator delete(p);
    }
    PlanePool(const PlanePool&) = delete;
    PlanePool& operator=(const PlanePool&) = delete;

    static void* take(size_t bytes) {
        if (current && bytes >= kLeast)
            for (auto& f : current->free_)
                if (f.first == bytes) {
                    void* const p = f.second;
                    f = current->free_.back();
                    current->free_.pop_back();
                    return p;
                }
        return ::operator new(bytes);
    }
    static void give(void* p, size_t bytes) noexcept {
        if (current && bytes >= kLeast && current->free_.size() < kMost) try {
                current->free_.emplace_back(bytes, p);
                return;
            } catch (...) {
            }
        ::operator delete(p);
    }

private:
    static constexpr size_t kLeast = 1 << 16, kMost = 24;
    static inline thread_local PlanePool* current = nullptr;
    PlanePool* before_;
    std::vector<std::pair<size_t, void*>> free_;
};
template <typename T>
struct Pooled {
    using value_type = T;
    Pooled() = default;
    template <typename U>
    Pooled(const Pooled<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(PlanePool::take(n * sizeof(T))); }
    void deallocate(T* p, size_t n) noexcept { PlanePool::give(p, n * sizeof(T)); }
    template <typename U>
    void construct(U* p) noexcept {  // Plane(n) is not filled: who makes one writes all of it
        ::new (static_cast<void*>(p)) U;
    }
    template <typename U, typename... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
    template <typename U>
    bool operator==(const Pooled<U>&) const { return true; }
};
using Plane = std::vector<float, Pooled<float>>;
using Stored = std::vector<float>;  // what lives longer
constexpr int kStrip = 64;          // columns done together going down

float unit(float v) { return v >= 0 ? std::min(v, 1.0f) : 0.0f; }  // (not a number: 0)

struct Field {
    int w, h;
    Crew& crew;

    size_t size() const { return static_cast<size_t>(w) * h; }

    template <typename F>
    void each(F&& fn) const {  // fn(pixel)
        crew.parts(h, [&](int y0, int y1) {
            for (size_t i = static_cast<size_t>(y0) * w, n = static_cast<size_t>(y1) * w; i < n; ++i) fn(i);
        });
    }
    template <typename P = Plane, typename F>
    P make(F&& fn) const {
        P p(size());
        each([&](size_t i) { p[i] = fn(i); });
        return p;
    }
    // The sum of fn(pixel): row by row, so that it does not depend on the threads.
    template <typename F>
    double sum(F&& fn) const {
        std::vector<double> rows(h);
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                double s = 0;
                for (size_t i = static_cast<size_t>(y) * w, n = i + w; i < n; ++i) s += fn(i);
                rows[y] = s;
            }
        });
        double s = 0;
        for (const double r : rows) s += r;
        return s;
    }
    // The pixels that fn holds for, in their order.
    template <typename F>
    std::vector<int> where(F&& fn) const {
        std::vector<std::vector<int>> rows((h + kStrip - 1) / kStrip);
        crew.parts(static_cast<int>(rows.size()), [&](int s0, int s1) {
            for (int s = s0; s < s1; ++s)
                for (size_t i = static_cast<size_t>(s) * kStrip * w, n = static_cast<size_t>(std::min(h, (s + 1) * kStrip)) * w; i < n; ++i)
                    if (fn(i)) rows[s].push_back(static_cast<int>(i));
        });
        std::vector<int> r;
        for (const auto& row : rows) r.insert(r.end(), row.begin(), row.end());
        return r;
    }

    // Mean of the (2 r + 1)^2 pixels around each, of those that exist.
    Plane box(const Plane& in, int r) const {
        Plane mid(size()), out(size());
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const float* s = in.data() + static_cast<size_t>(y) * w;
                float* d = mid.data() + static_cast<size_t>(y) * w;
                double sum = 0;
                for (int x = 0; x < std::min(r, w); ++x) sum += s[x];
                for (int x = 0; x < w; ++x) {
                    if (x + r < w) sum += s[x + r];
                    if (x - r - 1 >= 0) sum -= s[x - r - 1];
                    d[x] = static_cast<float>(sum / (std::min(w - 1, x + r) - std::max(0, x - r) + 1));
                }
            }
        });
        crew.parts((w + kStrip - 1) / kStrip, [&](int s0, int s1) {
            for (int i = s0; i < s1; ++i) {
                const int x0 = i * kStrip, n = std::min(kStrip, w - x0);
                double sum[kStrip] = {};
                for (int y = 0; y < std::min(r, h); ++y)
                    for (int x = 0; x < n; ++x) sum[x] += mid[static_cast<size_t>(y) * w + x0 + x];
                for (int y = 0; y < h; ++y) {
                    if (y + r < h)
                        for (int x = 0; x < n; ++x) sum[x] += mid[static_cast<size_t>(y + r) * w + x0 + x];
                    if (y - r - 1 >= 0)
                        for (int x = 0; x < n; ++x) sum[x] -= mid[static_cast<size_t>(y - r - 1) * w + x0 + x];
                    const double count = std::min(h - 1, y + r) - std::max(0, y - r) + 1;
                    for (int x = 0; x < n; ++x) out[static_cast<size_t>(y) * w + x0 + x] = static_cast<float>(sum[x] / count);
                }
            }
        });
        return out;
    }

    // The highest value within r pixels, across and down (van Herk: three comparisons a pixel, however wide).
    Plane widest(const Plane& in, int r) const {
        Plane mid(size()), out(size());
        crew.parts(h, [&](int y0, int y1) {
            Plane room(2 * (static_cast<size_t>(w) + 2 * r));
            for (int y = y0; y < y1; ++y) highest<1>(in.data() + static_cast<size_t>(y) * w, 1, w, r, 1, room, mid.data() + static_cast<size_t>(y) * w);
        });
        crew.parts((w + kStrip - 1) / kStrip, [&](int s0, int s1) {
            Plane room(2 * (static_cast<size_t>(h) + 2 * r) * kStrip);
            for (int s = s0; s < s1; ++s) {
                const int x0 = s * kStrip, n = std::min(kStrip, w - x0);
                highest<kStrip>(mid.data() + x0, w, h, r, n, room, out.data() + x0);
            }
        });
        return out;
    }
    Plane narrowest(const Plane& in, int r) const {
        const Plane p = widest(make([&](size_t i) { return -in[i]; }), r);
        return make([&](size_t i) { return -p[i]; });
    }

    // Gaussian of the width sigma; a wide one at a half or a quarter of the size.
    Plane gauss(const Plane& in, double sigma) const {
        const int q = sigma < 6 ? 1 : sigma < 14 ? 2 : 4;
        if (q == 1) return blurred(in, sigma);
        const Field small{(w + q - 1) / q, (h + q - 1) / q, crew};
        Plane s(small.size());
        crew.parts(small.h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
                for (int x = 0; x < small.w; ++x) {
                    float sum = 0;
                    int n = 0;
                    for (int v = y * q; v < std::min(h, (y + 1) * q); ++v)
                        for (int u = x * q; u < std::min(w, (x + 1) * q); ++u) sum += in[static_cast<size_t>(v) * w + u], ++n;
                    s[static_cast<size_t>(y) * small.w + x] = sum / n;
                }
        });
        s = small.blurred(s, sigma / q);
        Plane out(size());
        const auto at = [](int i, int from, int to, int& i0, int& i1, float& f) {
            const float v = std::max(0.0f, (i + 0.5f) * from / to - 0.5f);
            i0 = std::min(static_cast<int>(v), from - 1), i1 = std::min(i0 + 1, from - 1), f = v - i0;
        };
        struct Column {
            int i0, i1;
            float f;
        };
        std::vector<Column> cols(w);
        for (int x = 0; x < w; ++x) at(x, small.w, w, cols[x].i0, cols[x].i1, cols[x].f);
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                int v0, v1;
                float g;
                at(y, small.h, h, v0, v1, g);
                const float *u = s.data() + static_cast<size_t>(v0) * small.w, *d = s.data() + static_cast<size_t>(v1) * small.w;
                float* o = out.data() + static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    const Column& c = cols[x];
                    const float a = u[c.i0] + c.f * (u[c.i1] - u[c.i0]), b = d[c.i0] + c.f * (d[c.i1] - d[c.i0]);
                    o[x] = a + g * (b - a);
                }
            }
        });
        return out;
    }

    // The middle value at the pixels of `on`; 0 where there are none.
    static float middle(const Plane& p, const std::vector<int>& on, Plane& room) {
        if (on.empty()) return 0;
        room.clear();
        room.reserve(on.size());
        for (const int i : on) room.push_back(p[i]);
        const auto m = room.begin() + (room.size() - 1) / 2;
        std::nth_element(room.begin(), m, room.end());
        return *m;
    }

private:
    // Of `lines` lines beside each other, each of n numbers that lie `step` apart: with r numbers of nothing at both ends, in blocks as long as the
    // window: a window ends one block's part and begins the next one's.
    template <int L>
    static void highest(const float* s, size_t step, int n, int r, int lines, Plane& room, float* d) {
        const int k = 2 * r + 1, all = n + 2 * r;
        float *a = room.data(), *b = a + static_cast<size_t>(all) * L;  // up to here from the block's beginning, and from here to its end
        float none[L];
        std::fill_n(none, L, -1e30f);
        const auto at = [&](int i) { return i < r || i >= n + r ? none : s + static_cast<size_t>(i - r) * step; };
        for (int from = 0; from < all; from += k) {
            const int to = std::min(from + k, all);
            std::copy_n(at(from), lines, a + static_cast<size_t>(from) * L);
            for (int i = from + 1; i < to; ++i) {
                const float *v = at(i), *p = a + static_cast<size_t>(i - 1) * L;
                float* o = a + static_cast<size_t>(i) * L;
                for (int x = 0; x < lines; ++x) o[x] = std::max(p[x], v[x]);
            }
            std::copy_n(at(to - 1), lines, b + static_cast<size_t>(to - 1) * L);
            for (int i = to - 2; i >= from; --i) {
                const float *v = at(i), *p = b + static_cast<size_t>(i + 1) * L;
                float* o = b + static_cast<size_t>(i) * L;
                for (int x = 0; x < lines; ++x) o[x] = std::max(p[x], v[x]);
            }
        }
        for (int i = 0; i < n; ++i) {
            const float *u = b + static_cast<size_t>(i) * L, *v = a + static_cast<size_t>(i + 2 * r) * L;
            float* o = d + static_cast<size_t>(i) * step;
            for (int x = 0; x < lines; ++x) o[x] = std::max(u[x], v[x]);
        }
    }
    Plane blurred(const Plane& in, double sigma) const {
        const int n = static_cast<int>(3 * sigma + 1);
        std::vector<float> k(2 * n + 1);
        double sum = 0;
        for (int i = -n; i <= n; ++i) sum += std::exp(-double(i) * i / (2 * sigma * sigma));
        for (int i = -n; i <= n; ++i) k[i + n] = static_cast<float>(std::exp(-double(i) * i / (2 * sigma * sigma)) / sum);
        Plane mid(size()), out(size());
        crew.parts(h, [&](int y0, int y1) {
            Plane line(static_cast<size_t>(w) + 2 * n);
            for (int y = y0; y < y1; ++y) {
                const float* s = in.data() + static_cast<size_t>(y) * w;
                std::fill_n(line.begin(), n, s[0]);
                std::copy_n(s, w, line.begin() + n);
                std::fill_n(line.begin() + n + w, n, s[w - 1]);
                float* d = mid.data() + static_cast<size_t>(y) * w;
                std::fill_n(d, w, 0.0f);
                for (int j = 0; j <= 2 * n; ++j) {
                    const float f = k[j];
                    const float* l = line.data() + j;
                    for (int x = 0; x < w; ++x) d[x] += f * l[x];
                }
            }
        });
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                float* d = out.data() + static_cast<size_t>(y) * w;
                std::fill_n(d, w, 0.0f);
                for (int j = -n; j <= n; ++j) {
                    const float f = k[j + n];
                    const float* s = mid.data() + static_cast<size_t>(std::clamp(y + j, 0, h - 1)) * w;
                    for (int x = 0; x < w; ++x) d[x] += f * s[x];
                }
            }
        });
        return out;
    }
};

struct Chroma {
    Plane a, b;
};
Chroma chroma_of(const Field& f, const float* ab) {
    return {Plane(ab, ab + f.size()), Plane(ab + f.size(), ab + 2 * f.size())};
}
Chroma gauss(const Field& f, const Chroma& c, double sigma) { return {f.gauss(c.a, sigma), f.gauss(c.b, sigma)}; }

// Under a stroke: where at least half of it is laid.
std::vector<int> under(const Field& f, const Stored& s) {
    const float half = 0.5f * std::min(1.0f, *std::max_element(s.begin(), s.end()));
    return f.where([&](size_t i) { return s[i] > half; });
}

// The middle of a line, place by place: elsewhere it may be thicker, and it may bend.
std::vector<int> middle_of(const Field& f, const float* line) {
    std::vector<float> rows(f.h);
    f.crew.parts(f.h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) rows[y] = *std::max_element(line + static_cast<size_t>(y) * f.w, line + static_cast<size_t>(y + 1) * f.w);
    });
    const float half = 0.5f * unit(*std::max_element(rows.begin(), rows.end()));
    if (!(half > 0)) return {};
    // How far it is to its edge.
    Plane d = f.make([&](size_t i) { return line[i] > half ? 1e6f : 0.0f; });
    const auto step = [&](size_t i, int x, int y, float length) {
        if (x >= 0 && x < f.w && y >= 0 && y < f.h) d[i] = std::min(d[i], d[static_cast<size_t>(y) * f.w + x] + length);
    };
    for (int y = 0; y < f.h; ++y)
        for (int x = 0; x < f.w; ++x)
            if (const size_t i = static_cast<size_t>(y) * f.w + x; d[i] > 0) step(i, x - 1, y, 1), step(i, x - 1, y - 1, 1.414f), step(i, x, y - 1, 1), step(i, x + 1, y - 1, 1.414f);
    for (int y = f.h; y-- > 0;)
        for (int x = f.w; x-- > 0;)
            if (const size_t i = static_cast<size_t>(y) * f.w + x; d[i] > 0) step(i, x + 1, y, 1), step(i, x + 1, y + 1, 1.414f), step(i, x, y + 1, 1), step(i, x - 1, y + 1, 1.414f);
    const Plane most = f.widest(d, 13);
    return f.where([&](size_t i) { return d[i] > 0 && d[i] >= 0.75f * most[i]; });
}

struct Look {  // of a place in the photo: its lightness and its color
    float light, a, b;
};

struct Shared {  // what every wish needs of the photo and the answers
    Plane light, light_box, light_var, light_soft;  // L*, its mean and its spread around each pixel (a guided filter's), softened
    Chroma plain, plain_soft, made, made_soft;
};

// Which pixels went the way of the stroke, 0..1. change: from the plain answer to the one with it. share: how far a pixel is this stroke's
// and no other's. close: gets what lies within 8 pixels of the stroke, 0 or 1.
Plane thing_of(const Field& f, const Shared& g, const Chroma& change, const Stored& shape, const Plane& share, const std::vector<int>& on, Plane& close) {
    Plane room;
    const float da = f.middle(change.a, on, room), db = f.middle(change.b, on, room), n = std::hypot(da, db);
    const float ua = da / std::max(n, 1e-3f), ub = db / std::max(n, 1e-3f), at = f.middle(g.light, on, room);
    const float pa = f.middle(g.plain_soft.a, on, room), pb = f.middle(g.plain_soft.b, on, room), pp = std::max(pa * pa + pb * pb, 9.0f);
    Plane sign = f.make([&](size_t i) {
        const float along = change.a[i] * ua + change.b[i] * ub, side = std::fabs(change.a[i] * ub - change.b[i] * ua);
        // what is darker than the place of the stroke can change less
        const float can = std::max(n, 4.0f) * std::clamp((g.light[i] + 16) / (at + 16), 0.4f, 1.0f);
        // and what had another color than that place, whatever its strength, is hardly the same thing
        const float a = g.plain_soft.a[i], b = g.plain_soft.b[i], t = std::clamp((a * pa + b * pb) / pp, 0.3f, 3.0f);
        const float other = std::max(0.0f, std::hypot(a - pa * t, b - pb * t) - 8);
        return along / can * (1 - fade(side / std::max(along, 1.0f), 0.5f, 1.1f)) / (1 + other / 12);
    });
    // How far the thing went beside the stroke: under it the model follows more.
    const Plane laid = f.make([&](size_t i) { return shape[i] > 0.02f ? 1.0f : 0.0f; });
    const Plane wide = f.widest(laid, 45);
    close = f.widest(laid, 8);
    const std::vector<int> ring = f.where([&](size_t i) { return wide[i] > close[i] && sign[i] > 0.15f && share[i] > 0.5f; });
    const float level = ring.size() > 200 ? std::clamp(f.middle(sign, ring, room), 0.3f, 1.0f) : 1.0f;
    f.each([&](size_t i) { sign[i] = std::clamp(sign[i] / level, 0.0f, 1.2f); });
    {  // smooth, with the edges of the lightness
        const Plane ms = f.box(sign, 6), ls = f.box(f.make([&](size_t i) { return g.light[i] * sign[i]; }), 6);
        const Plane k = f.make([&](size_t i) { return (ls[i] - g.light_box[i] * ms[i]) / (g.light_var[i] + 9.0f); });
        const Plane c = f.box(f.make([&](size_t i) { return ms[i] - k[i] * g.light_box[i]; }), 6), kk = f.box(k, 6);
        f.each([&](size_t i) { sign[i] = kk[i] * g.light[i] + c[i]; });
    }
    Plane m = f.make([&](size_t i) { return fade(sign[i], 0.25f, 0.6f); });
    // Gaps: with the thing all around, and like it, a weaker sign is enough.
    const Plane near = f.gauss(m, 10), na = f.gauss(f.make([&](size_t i) { return m[i] * g.plain.a[i]; }), 10),
                nb = f.gauss(f.make([&](size_t i) { return m[i] * g.plain.b[i]; }), 10), nl = f.gauss(f.make([&](size_t i) { return m[i] * g.light[i]; }), 10);
    f.each([&](size_t i) {
        if (near[i] <= 0.4f) return;
        const float like = fade(near[i], 0.4f, 0.7f) * (1 - fade(std::hypot(g.plain_soft.a[i] - na[i] / near[i], g.plain_soft.b[i] - nb[i] / near[i]), 4, 9)) *
                           (1 - fade(std::fabs(g.light_soft[i] - nl[i] / near[i]), 10, 20));
        m[i] = std::max(m[i], like * std::max(fade(sign[i], 0.06f, 0.25f), shape[i] > 0.5f ? 1.0f : 0.0f));
    });
    return m;
}

// How far it is from a stroke to each pixel. A step over an edge of the lightness counts far more than the pixels: behind one is another thing.
Plane way_from(const Field& f, const Plane& light, const std::vector<int>& on) {
    constexpr float kPixel = 0.1f, kEdge = 4, kGrain = 0.5f;  // kEdge for each L* that a step has over kGrain
    Plane d(f.size(), 1e9f);
    for (const int i : on) d[i] = 0;
    bool shorter = true;
    const auto step = [&](size_t i, int x, int y, float length) {
        if (x < 0 || x >= f.w || y < 0 || y >= f.h) return;
        const size_t j = static_cast<size_t>(y) * f.w + x;
        if (const float v = d[j] + kPixel * length + kEdge * std::max(0.0f, std::fabs(light[i] - light[j]) - kGrain); v < d[i]) shorter = shorter || v < d[i] - 0.1f, d[i] = v;
    };
    for (int round = 0; round < 8 && shorter; ++round) {
        shorter = false;
        for (int y = 0; y < f.h; ++y)
            for (int x = 0; x < f.w; ++x) {
                const size_t i = static_cast<size_t>(y) * f.w + x;
                step(i, x - 1, y, 1), step(i, x - 1, y - 1, 1.414f), step(i, x, y - 1, 1), step(i, x + 1, y - 1, 1.414f);
            }
        for (int y = f.h; y-- > 0;)
            for (int x = f.w; x-- > 0;) {
                const size_t i = static_cast<size_t>(y) * f.w + x;
                step(i, x + 1, y, 1), step(i, x + 1, y + 1, 1.414f), step(i, x, y + 1, 1), step(i, x - 1, y + 1, 1.414f);
            }
    }
    return d;
}

// The parts of what is over `least` that hang together, from 1 on; 0: under it.
std::vector<int> parts_over(const Field& f, const Plane& m, float least) {
    std::vector<int> part(f.size(), 0), todo;
    int count = 0;
    for (size_t s = 0; s < f.size(); ++s) {
        if (part[s] || !(m[s] > least)) continue;
        part[s] = ++count;
        todo.assign(1, static_cast<int>(s));
        while (!todo.empty()) {
            const int x = todo.back() % f.w, y = todo.back() / f.w;
            todo.pop_back();
            for (int v = std::max(0, y - 1); v <= std::min(f.h - 1, y + 1); ++v)
                for (int u = std::max(0, x - 1); u <= std::min(f.w - 1, x + 1); ++u)
                    if (const int j = v * f.w + u; !part[j] && m[j] > least) part[j] = count, todo.push_back(j);
        }
    }
    return part;
}

// The model tints what is around a filled area too, and in about the color of a stroke that would be taken for the stroke's. m: how far each
// pixel is its thing. 1 for what is the stroke's, 0 for what is not: a part that is nearer to the area than to a stroke, and that does not hang
// together with a stroke, not even across the area (which may cut a thing in two); if most of it is around the area, or if it is unlike() the
// place of each stroke. filled: the area, 0 or 1. to_stroke, to_area: way_from() them; 0 on the strokes.
template <typename F>
Plane parts_of(const Field& f, const Plane& m, const std::vector<char>& filled, const Plane& to_stroke, const Plane& to_area, F&& unlike) {
    const Plane area = f.make([&](size_t i) { return filled[i] ? 1.0f : 0.0f; }), around = f.box(area, 40), edge = f.box(area, 4);
    const std::vector<int> across = parts_over(f, f.make([&](size_t i) { return edge[i] > 5e-3f ? 1.0f : m[i]; }), 0.5f);
    std::vector<bool> with(1 + *std::max_element(across.begin(), across.end()), false);  // a stroke lies in it
    for (size_t i = 0; i < f.size(); ++i)
        if (across[i] && to_stroke[i] <= 0) with[across[i]] = true;
    std::vector<int> part(f.size(), -1), todo;
    std::vector<bool> its;  // of each part
    const auto grow = [&](float least) {
        for (size_t at = 0; at < todo.size(); ++at) {
            const int i = todo[at], x = i % f.w, y = i / f.w;
            for (int v = std::max(0, y - 1); v <= std::min(f.h - 1, y + 1); ++v)
                for (int u = std::max(0, x - 1); u <= std::min(f.w - 1, x + 1); ++u)
                    if (const int j = v * f.w + u; part[j] < 0 && !filled[j] && m[j] > least) part[j] = part[i], todo.push_back(j);
        }
    };
    // First what is clearly in it, part by part; then all around these; then what is weak everywhere.
    for (const float least : {0.5f, 0.02f}) {
        for (size_t i = 0; i < f.size(); ++i) {
            if (part[i] >= 0 || filled[i] || !(m[i] > least)) continue;
            todo.assign(1, static_cast<int>(i));
            part[i] = static_cast<int>(its.size());
            grow(least);
            float to = 1e9f, from = 1e9f;
            size_t near = 0;
            bool hangs = false;
            for (const int j : todo) {
                to = std::min(to, to_stroke[j]), from = std::min(from, to_area[j]);
                near += around[j] > 5e-4f, hangs = hangs || with[across[j]];
            }
            its.push_back(hangs || to <= from || (2 * near < todo.size() && !unlike(todo)));
        }
        if (least < 0.5f) break;
        todo.clear();
        for (size_t i = 0; i < f.size(); ++i)
            if (part[i] >= 0) todo.push_back(static_cast<int>(i));
        grow(0.02f);
    }
    // Nor is the area itself the stroke's if they do not hang together: a weak one would let its color through.
    return f.make([&](size_t i) { return (filled[i] ? with[across[i]] : part[i] < 0 || its[part[i]]) ? 1.0f : 0.0f; });
}

float cube_or_line(float f) { return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f; }

}  // namespace

void possible_color(float light, float a, float b, float& pa, float& pb) {
    const float fy = (light + 16) / 116, Y = cube_or_line(fy);
    const auto shows = [&](float t) {
        const float X = cube_or_line(fy + a * t / 500) * 0.95047f, Z = cube_or_line(fy - b * t / 200) * 1.08883f;
        for (int c = 0; c < 3; ++c) {
            const float v = kLab.minv[3 * c] * X + kLab.minv[3 * c + 1] * Y + kLab.minv[3 * c + 2] * Z;
            if (!(v > -0.002f && v < 1.01f)) return false;
        }
        return true;
    };
    float t = 1;
    if (!shows(1)) {
        float lo = 0, hi = 1;
        for (int i = 0; i < 7; ++i) {
            const float m = (lo + hi) / 2;
            (shows(m) ? lo : hi) = m;
        }
        t = lo;
    }
    pa = a * t, pb = b * t;
}

void lightness_of(const float* rgb, int w, int h, float* light) {
    Crew crew;
    Field{w, h, crew}.each([&](size_t i) {
        float fy, a, b;
        lab_from_srgb(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], fy, a, b);
        light[i] = 116 * fy - 16;
    });
}

void colors_of(const float* planes, int w, int h, float* ab) {
    Crew crew;
    const size_t n = static_cast<size_t>(w) * h;
    Field{w, h, crew}.each([&](size_t i) {
        float fy;
        lab_from_srgb(std::clamp(planes[i], 0.0f, 1.0f), std::clamp(planes[n + i], 0.0f, 1.0f), std::clamp(planes[2 * n + i], 0.0f, 1.0f), fy, ab[i], ab[n + i]);
    });
}

StrokeColors::StrokeColors(const StrokeRule& rule, const float* light, int w, int h, std::vector<StrokeWish> wishes, std::function<void()> check)
    : rule_(rule), light_(light), w_(w), h_(h), wishes_(std::move(wishes)), check_(std::move(check)) {
    PlanePool pool;
    Crew crew;
    const Field f{w, h, crew};
    const int count = static_cast<int>(wishes_.size());
    for (StrokeWish& p : wishes_) p.strength = unit(p.strength);
    goes_to_.assign(count, -1);
    // What the later ones leave: of a stroke by all that they have painted, of an area by what is shown of them.
    Plane free(f.size(), 1.0f), beside(f.size(), 1.0f);
    const auto all_of = [](const StrokeWish& p) { return p.painted ? p.painted : p.shape; };
    for (int k = count - 1; k >= 0; --k) {
        this->check();
        StrokeWish& wish = wishes_[k];
        if (!(wish.strength > 0)) continue;
        const Plane& over = wish.filled ? beside : free;
        Shown s;
        s.wish = k;
        s.shape = f.make<Stored>([&](size_t i) { return unit(wish.shape[i]) * over[i]; });
        if (wish.painted) s.painted = f.make<Stored>([&](size_t i) { return unit(wish.painted[i]) * free[i]; });
        const double all = f.sum([&](size_t i) { return unit(wish.shape[i]); }), left = f.sum([&](size_t i) { return s.shape[i]; });
        // Half painted over, a stroke is taken back rather than meant; of an area what is left is still one.
        bool shown = left >= 4 && left >= (wish.filled ? 0.02 : 0.5) * all;
        if (shown && !wish.filled && wish.painted) {  // a very thin one is shown wider than it was painted, and is gone when its paint is
            const double paint = f.sum([&](size_t i) { return unit(wish.painted[i]); });
            shown = paint >= all || f.sum([&](size_t i) { return s.painted[i]; }) >= 0.5 * paint;
        }
        // One of its own color but another strength takes nothing back: what can still be seen of this one keeps its strength. (Not a rim that was left.)
        const auto shade = [&](int j) {
            const StrokeWish& q = wishes_[j];
            return !q.filled && q.strength > 0 && std::hypot(wish.a - q.a, wish.b - q.b) < 3 && std::fabs(wish.strength - q.strength) >= 0.02f;
        };
        bool has_shade = false;
        for (int j = k + 1; j < count && !shown && !wish.filled; ++j) has_shade = has_shade || shade(j);
        if (has_shade) {
            Plane others(f.size(), 1.0f);
            for (int j = k + 1; j < count; ++j)
                if (wishes_[j].strength > 0 && !shade(j)) f.each([&](size_t i) { others[i] *= 1 - unit(all_of(wishes_[j])[i]); });
            const float* const mine = all_of(wish);
            const double whole = f.sum([&](size_t i) { return unit(mine[i]); }), seen = f.sum([&](size_t i) { return unit(mine[i]) * free[i]; });
            shown = left >= std::max(4.0, 0.15 * all) && seen >= 0.15 * whole && f.sum([&](size_t i) { return unit(mine[i]) * others[i]; }) >= 0.5 * whole;
        }
        if (wish.filled) {
            s.area = s.shape;
            if (const double seen = f.sum([&](size_t i) { return s.shape[i]; }); shown && seen >= 4) {
                const Plane in = f.narrowest(f.make([&](size_t i) { return s.shape[i]; }), 4);  // the edges may be a little off the thing's
                if (f.sum([&](size_t i) { return in[i]; }) > 0.3 * seen) s.shape.assign(in.begin(), in.end());
            } else if (!shown && all >= 4 && f.sum([&](size_t i) { return unit(wish.shape[i]) * beside[i]; }) >= 0.02 * all) {
                // Of a very small one there is something left, but too little to be shown.
                s.area = f.make<Stored>([&](size_t i) { return unit(wish.shape[i]); });
                s.shape.assign(f.size(), 0.0f);
                shown = s.under = true;
            }
        } else if (!shown && all >= 4) gone_.push_back(k);
        f.each([&](size_t i) { free[i] *= 1 - unit(all_of(wish)[i]), beside[i] *= 1 - unit(wish.shape[i]); });
        if (shown) shown_.push_back(std::move(s));
    }
    // Of a stroke that is not shown: which one lies on it. From the lowest up.
    for (auto t = gone_.rbegin(); t != gone_.rend(); ++t) {
        const StrokeWish& low = wishes_[*t];
        const double all = f.sum([&](size_t i) { return unit(low.shape[i]); });
        int on = -1;
        double most = 0;
        for (int k = *t + 1; k < count && most < 0.5 * all; ++k) {
            if (!(wishes_[k].strength > 0)) continue;
            const float* const high = all_of(wishes_[k]);
            const double both = f.sum([&](size_t i) { return unit(low.shape[i]) * unit(high[i]); });
            if (both > most) most = both, on = k;
        }
        this->check();
        if (on < 0) continue;
        const StrokeWish& high = wishes_[on];
        // By its own size: the later line may run beside it, below the same paint, and a scribble is long. A click has some 300 pixels; under a long
        // line its color was not all of that thing's.
        if (all >= std::min(1200.0, 0.25 * f.sum([&](size_t i) { return unit(high.shape[i]); }))) goes_to_[*t] = on;
    }
    std::sort(shown_.begin(), shown_.end(), [](const Shown& p, const Shown& q) { return p.wish < q.wish; });
}

int StrokeColors::top_of(int wish) const {
    while (goes_to_[wish] >= 0) wish = goes_to_[wish];
    return wish;
}

bool StrokeColors::needs_plain() const {
    return std::any_of(shown_.begin(), shown_.end(), [](const Shown& s) { return s.area.empty(); });
}

void StrokeColors::show(float* rgb, const std::vector<bool>* opposite) const {
    Crew crew;
    const Field f{w_, h_, crew};
    crew.parts(h_, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < w_; ++x) {
                const size_t i = static_cast<size_t>(y) * w_ + x;
                float a = 0, b = 0;
                for (size_t k = 0; k < shown_.size(); ++k) {
                    const float s = shown_[k].shape[i];
                    if (s <= 0) continue;
                    const StrokeWish& wish = wishes_[shown_[k].wish];
                    float wa = wish.a, wb = wish.b, n = std::hypot(wa, wb);
                    if (opposite && (*opposite)[k]) {
                        wa = n > 8 ? -wa / n * 40 : 34, wb = n > 8 ? -wb / n * 40 : 21;
                        n = 40;
                    }
                    const float m = static_cast<float>(std::clamp((rule_.mark_none - n) / (rule_.mark_none - rule_.mark_below), 0.0, 1.0)) *
                                    ((x / rule_.cell + y / rule_.cell) % 2 ? -1 : 1);
                    a += s * static_cast<float>(wa * rule_.shown + rule_.mark_a * m);  // (each has what the later ones leave of it)
                    b += s * static_cast<float>(wb * rule_.shown + rule_.mark_b * m);
                }
                srgb_from_lab((light_[i] + 16) / 116, a, b, rgb + i * 3);
            }
    });
}

std::vector<bool> StrokeColors::unanswered(const float* plain, const float* made) const {
    PlanePool pool;
    Crew crew;
    const Field f{w_, h_, crew};
    const size_t n = f.size();
    const Plane da = f.gauss(f.make([&](size_t i) { return made[i] - plain[i]; }), 1.0), db = f.gauss(f.make([&](size_t i) { return made[n + i] - plain[n + i]; }), 1.0);
    std::vector<bool> r(shown_.size(), false);
    bool any = false;
    Plane room;
    for (size_t k = 0; k < shown_.size(); ++k) {
        if (!shown_[k].area.empty()) continue;
        const std::vector<int> on = under(f, shown_[k].shape);
        r[k] = std::hypot(f.middle(da, on, room), f.middle(db, on, room)) < 7;
        any = any || r[k];
    }
    if (!any) r.clear();
    return r;
}

void StrokeColors::apply(const float* plain, const float* made, const float* other, const std::vector<bool>* opposite, float* layer) const {
    PlanePool pool;
    Crew crew;
    const Field f{w_, h_, crew};
    const size_t n = f.size(), count = shown_.size();
    std::fill_n(layer, 3 * n, 0.0f);
    if (!any()) return;
    Shared g;
    g.light.assign(light_, light_ + n);
    g.made = chroma_of(f, made);

    // How much each covers of a pixel, laid in their order; and which pixels say what is missing to its color (without those that a later one covers,
    // which are of another color in the answer).
    std::vector<Plane> weight(count), counts(count), close(count);
    std::vector<bool> erased(count, false);  // the weight has what the Eraser took in it
    std::vector<size_t> strokes;
    for (size_t k = 0; k < count; ++k) {
        if (shown_[k].area.empty()) {
            strokes.push_back(k);
            continue;
        }
        const float* all = wishes_[shown_[k].wish].shape;
        weight[k] = f.make([&](size_t i) { return unit(all[i]); });
        counts[k].assign(shown_[k].area.begin(), shown_[k].area.end());
    }
    if (!strokes.empty()) {
        g.plain = chroma_of(f, plain);
        g.plain_soft = gauss(f, g.plain, 1.5), g.made_soft = gauss(f, g.made, 1.5);
        g.light_soft = f.gauss(g.light, 1.5), g.light_box = f.box(g.light, 6);
        g.light_var = f.box(f.make([&](size_t i) { return g.light[i] * g.light[i]; }), 6);
        f.each([&](size_t i) { g.light_var[i] -= g.light_box[i] * g.light_box[i]; });
        const auto change_to = [&](const float* to) {
            return Chroma{f.gauss(f.make([&](size_t i) { return to[i] - plain[i]; }), 1.0), f.gauss(f.make([&](size_t i) { return to[n + i] - plain[n + i]; }), 1.0)};
        };
        const Chroma change = change_to(made);
        const bool twice = other && opposite && opposite->size() == count;
        const Chroma change_other = twice ? change_to(other) : Chroma{};

        std::vector<std::vector<int>> on(count);
        for (const size_t k : strokes) on[k] = under(f, shown_[k].shape);
        // With several strokes a pixel is that one's whose color it has in the answer, paler or stronger; the pixels around it count too.
        std::vector<Plane> share(count);
        std::vector<std::pair<float, float>> answer(count);  // under each
        if (strokes.size() == 1) share[strokes[0]] = Plane(n, 1.0f);
        else {
            Plane room, least(n, 1e9f), sum(n, 0.0f);
            for (const size_t k : strokes) {
                check();
                const float a = f.middle(g.made_soft.a, on[k], room), b = f.middle(g.made_soft.b, on[k], room), aa = a * a + b * b;
                answer[k] = {a, b};
                share[k] = f.make([&](size_t i) {
                    const float x = g.made_soft.a[i], y = g.made_soft.b[i], t = aa > 36 ? std::clamp((x * a + y * b) / aa, 0.5f, 1.5f) : 1.0f;
                    const float ex = x - a * t, ey = y - b * t;
                    return (ex * ex + ey * ey) / 32;
                });
                f.each([&](size_t i) { least[i] = std::min(least[i], share[k][i]); });
            }
            for (const size_t k : strokes) {
                f.each([&](size_t i) { share[k][i] = std::min(share[k][i] - least[i], 6.0f); });
                share[k] = f.gauss(share[k], 4);
                f.each([&](size_t i) { sum[i] += share[k][i] = std::exp(-2 * share[k][i]); });
            }
            for (const size_t k : strokes) f.each([&](size_t i) { share[k][i] /= sum[i]; });
        }
        std::vector<Plane> area(count);
        for (const size_t k : strokes) {
            check();
            area[k] = thing_of(f, g, twice && (*opposite)[k] ? change_other : change, shown_[k].shape, share[k], on[k], close[k]);
        }
        // Strokes of one color share what each of them has found, and so do two shades of one hue, which the answer has at either place; between
        // others the color decides.
        const auto same = [&](size_t j, size_t k) {
            const StrokeWish &p = wishes_[shown_[j].wish], &q = wishes_[shown_[k].wish];
            return std::hypot(p.a - q.a, p.b - q.b) < 3;
        };
        const auto shade_of = [&](size_t j, size_t k) {
            const auto [x, y] = answer[j];
            const auto [a, b] = answer[k];
            const float aa = a * a + b * b, t = aa > 36 ? std::clamp((x * a + y * b) / aa, 0.5f, 1.5f) : 1.0f;
            return std::hypot(x - a * t, y - b * t) < 6;
        };
        struct Group {
            std::vector<size_t> with, of;  // the strokes that share; for which of them ("one color" has a width, so there can be others)
            std::vector<size_t> areas;     // filled ones of about this color that none of these strokes lies in
            bool uneven = false;           // they differ in strength or in color
            bool shades = false;           // in color
        };
        std::vector<Group> groups;
        for (const size_t k : strokes) {
            const StrokeWish& one = wishes_[shown_[k].wish];
            Group p;
            for (const size_t j : strokes)
                if (same(j, k) || shade_of(j, k) || shade_of(k, j)) p.with.push_back(j);
            const auto there = std::find_if(groups.begin(), groups.end(), [&](const Group& q) { return q.with == p.with; });
            if (there != groups.end()) {
                there->of.push_back(k);
                continue;
            }
            p.of.push_back(k);
            p.shades = std::any_of(p.with.begin(), p.with.end(), [&](size_t j) { return !same(j, k); });
            p.uneven = p.shades || std::any_of(p.with.begin(), p.with.end(), [&](size_t j) { return std::fabs(wishes_[shown_[j].wish].strength - one.strength) >= 0.02f; });
            for (size_t j = 0; j < count; ++j) {
                const StrokeWish& q = wishes_[shown_[j].wish];
                if (shown_[j].area.empty() || shown_[j].under || std::hypot(q.a - one.a, q.b - one.b) >= 10) continue;
                double in = 0, all = 0;
                for (const size_t s : p.with) {
                    all += on[s].size();
                    for (const int i : on[s]) in += unit(q.shape[i]);
                }
                if (in < 0.2 * all) p.areas.push_back(j);
            }
            groups.push_back(std::move(p));
        }
        // An area filled by hand is that color's, unless the stroke lies in it. cut: what the earlier ones leave of a stroke's thing; bare: what the
        // later ones do. Both are empty where there are none.
        std::vector<Plane> cut(count), bare(count);
        std::vector<std::vector<size_t>> beside(count);
        for (const size_t k : strokes)
            for (size_t j = 0; j < count; ++j) {
                if (shown_[j].area.empty() || shown_[j].under) continue;
                double in = 0;
                for (const int i : on[k]) in += unit(wishes_[shown_[j].wish].shape[i]);
                const bool lies_in = in >= 0.2 * on[k].size();
                if (!lies_in) beside[k].push_back(j);
                if (j < k && lies_in) continue;
                Plane& left = j < k ? cut[k] : bare[k];
                if (left.empty()) left = Plane(n, 1.0f);
                f.each([&](size_t i) { left[i] *= 1 - weight[j][i]; });
            }
        // How far it is to each pixel from a stroke or an area, for those that this is asked of.
        std::vector<Plane> way(count);
        const auto find_ways = [&](std::vector<size_t> of) {
            std::sort(of.begin(), of.end());
            of.erase(std::unique(of.begin(), of.end()), of.end());
            std::vector<std::vector<int>> places;
            std::vector<size_t> to;
            for (const size_t j : of) {
                if (!way[j].empty()) continue;
                to.push_back(j);
                // Of an area from well inside it, as a stroke is inside its thing: its edge is half way over that of the lightness already.
                places.push_back(shown_[j].area.empty() ? on[j] : f.where([&](size_t i) { return shown_[j].shape[i] > 0.5f; }));
                if (places.back().empty()) places.back() = f.where([&](size_t i) { return wishes_[shown_[j].wish].shape[i] > 0.5f; });
            }
            crew.parts(static_cast<int>(to.size()), [&](int first, int last) {
                for (int j = first; j < last; ++j) way[to[j]] = way_from(f, g.light_soft, places[j]);
            });
        };
        const auto nearest = [&](const std::vector<size_t>& of) {
            Plane p = way[of[0]];
            for (size_t j = 1; j < of.size(); ++j) f.each([&](size_t i) { p[i] = std::min(p[i], way[of[j]][i]); });
            return p;
        };
        std::vector<size_t> asked;
        for (const Group& p : groups) {
            if (p.uneven || !p.areas.empty()) asked.insert(asked.end(), p.with.begin(), p.with.end());
            asked.insert(asked.end(), p.areas.begin(), p.areas.end());
        }
        check();
        find_ways(asked);
        // What the Eraser took of a color, from a stroke or from an area, stays away, for another stroke of about that color finds the same thing,
        // until a stroke is drawn through it. That one brings it back for itself, as far as it looks like the place of the stroke, or changes little
        // by little. And the Eraser may have run over the edge of that thing: what lies beyond an edge from there, but not from another stroke, is
        // that one's. How much of each of p.with is left at each pixel; empty: all of each. m: how far each pixel is their thing.
        const auto left_of_each = [&](const Group& p, const Plane& m) {
            std::vector<Plane> r;
            struct Took {
                int wish;
                size_t from;  // of those shown: itself, or what was painted over it; count: none is
            };
            std::vector<Took> took;
            const auto apart = [&](int j, size_t s) { return std::hypot(wishes_[j].a - wishes_[shown_[s].wish].a, wishes_[j].b - wishes_[shown_[s].wish].b); };
            constexpr float kNear = 10, kFar = 20;  // about that color; another one, which the Eraser took nothing of
            for (int j = 0; j < static_cast<int>(wishes_.size()); ++j) {
                if (!wishes_[j].kept || !(wishes_[j].strength > 0)) continue;
                if (std::none_of(p.with.begin(), p.with.end(), [&](size_t s) { return shown_[s].wish != j && apart(j, s) < kFar; })) continue;
                const int seen = top_of(j);
                took.push_back({j, static_cast<size_t>(std::find_if(shown_.begin(), shown_.end(), [&](const Shown& s) { return s.wish == seen; }) - shown_.begin())});
            }
            if (took.empty()) return r;
            std::vector<size_t> asked = p.with;
            for (const Took& t : took)
                if (t.from < count) asked.push_back(t.from);
            find_ways(asked);
            const Plane whole = f.make([&](size_t i) { return m[i] > 0.02f ? 1.0f : 0.0f; }), whole_soft = f.gauss(whole, 1.2);
            for (const size_t s : p.with) {
                check();
                Plane least(n, 1.0f), taken(n, 1.0f);  // taken: also beyond an edge
                for (const Took& t : took) {
                    const float other = unit((apart(t.wish, s) - kNear) / (kFar - kNear));
                    if (other >= 1) continue;
                    const float* const kept = wishes_[t.wish].kept;
                    const bool beyond = t.from < count && t.from != s;
                    f.each([&](size_t i) {
                        taken[i] = std::min(taken[i], std::max(unit(kept[i]), other));
                        if (const float v = unit(kept[i]); v < least[i])
                            least[i] = std::min(least[i], std::max({v, other, beyond ? unit((way[t.from][i] - way[s][i] - 15) / 25) : 0.0f}));
                    });
                }
                // What it brings back; and so do those of its color that it was painted over.
                Plane got(n, 0.0f);
                const auto bring = [&](const StrokeWish& line) {
                    const auto own = [&](size_t i) { return line.kept ? unit(line.kept[i]) : 1.0f; };
                    std::vector<int> todo;
                    for (const int i : middle_of(f, line.shape))
                        if (taken[i] < 0.5f && own(i) >= 0.5f) todo.push_back(i);
                    Plane back(n, 0.0f);
                    if (todo.size() >= 4) {
                        for (const int i : todo) back[i] = 1;
                        std::vector<Look> looks;  // of what is under it: of plaid and stripes there are several
                        {
                            // From a little beside the middle too, which may run along the edge between two of them.
                            const Plane near_it = f.widest(back, 3);
                            const std::vector<int> seen = f.where([&](size_t i) { return near_it[i] > 0 && line.shape[i] > 0.5f && taken[i] < 0.5f; });
                            constexpr int kEach = 6;
                            struct Sum {
                                double light = 0, a = 0, b = 0;
                                size_t count = 0;
                            } sums[100 / kEach + 1];
                            for (const int i : seen) {
                                Sum& v = sums[std::clamp(static_cast<int>(g.light_soft[i]) / kEach, 0, 100 / kEach)];
                                v.light += g.light_soft[i], v.a += g.plain_soft.a[i], v.b += g.plain_soft.b[i], ++v.count;
                            }
                            for (const Sum& v : sums)
                                if (v.count && 20 * v.count >= seen.size())
                                    looks.push_back({static_cast<float>(v.light / v.count), static_cast<float>(v.a / v.count), static_cast<float>(v.b / v.count)});
                        }
                        const auto alike = [&](int i) {
                            return std::any_of(looks.begin(), looks.end(), [&](const Look& v) {
                                return std::fabs(g.light_soft[i] - v.light) < 12 && std::hypot(g.plain_soft.a[i] - v.a, g.plain_soft.b[i] - v.b) < 12;
                            });
                        };
                        for (size_t at = 0; at < todo.size(); ++at) {
                            const int i = todo[at], x = i % w_, y = i / w_;
                            for (int v = std::max(0, y - 1); v <= std::min(h_ - 1, y + 1); ++v)
                                for (int u = std::max(0, x - 1); u <= std::min(w_ - 1, x + 1); ++u) {
                                    const int q = v * w_ + u;
                                    if (back[q] > 0 || taken[q] > 0.98f || !(m[q] > 0.02f)) continue;
                                    if (alike(q) || std::fabs(g.light_soft[q] - g.light_soft[i]) < 1) back[q] = 1, todo.push_back(q);
                                }
                        }
                        // Small gaps with it all around are part of it, and it ends softly.
                        const Plane closed = f.narrowest(f.widest(back, 5), 5);
                        back = f.gauss(f.make([&](size_t i) { return whole[i] * std::max({back[i], closed[i], least[i]}); }), 1.2);
                        f.each([&](size_t i) { back[i] = whole_soft[i] > 1e-3f ? unit(back[i] / whole_soft[i]) : 0.0f; });
                    }
                    const float* const laid = line.painted ? line.painted : line.shape;
                    f.each([&](size_t i) { got[i] = std::max(got[i], std::min(own(i), std::max(back[i], unit(laid[i])))); });
                };
                const int me = shown_[s].wish;
                const StrokeWish& wish = wishes_[me];
                bring(wish);
                for (const int low : gone_)
                    if (goes_to_[low] >= 0 && top_of(low) == me && apart(low, s) < kNear) bring(wishes_[low]);
                r.push_back(f.make([&](size_t i) { return std::min(wish.kept ? unit(wish.kept[i]) : 1.0f, std::max(least[i], got[i])); }));
            }
            return r;
        };
        for (const Group& p : groups) {
            check();
            Plane all(n, 0.0f), own(n, 0.0f), high(n, 0.0f);
            for (const size_t j : p.with)
                f.each([&](size_t i) { all[i] += area[j][i] * share[j][i], own[i] += share[j][i], high[i] = std::max(high[i], area[j][i]); });
            if (!p.areas.empty()) {
                std::vector<char> filled(n, 0);
                for (const size_t j : p.areas) f.each([&](size_t i) { filled[i] = filled[i] || wishes_[shown_[j].wish].shape[i] > 0.5f; });
                std::vector<Look> places;
                Plane room;
                const auto look = [&](const std::vector<int>& at) { return Look{f.middle(g.light_soft, at, room), f.middle(g.plain_soft.a, at, room), f.middle(g.plain_soft.b, at, room)}; };
                for (const size_t j : p.with) places.push_back(look(on[j]));
                const auto unlike = [&](const std::vector<int>& at) {
                    const Look v = look(at);
                    return std::all_of(places.begin(), places.end(), [&](const Look& q) { return std::fabs(v.light - q.light) > 20 || std::hypot(v.a - q.a, v.b - q.b) > 12; });
                };
                const Plane part = parts_of(f, f.make([&](size_t i) { return own[i] * high[i]; }), filled, nearest(p.with), nearest(p.areas), unlike);
                f.each([&](size_t i) { own[i] *= part[i]; });
            }
            // The model is not told the strengths, and of two shades it may give either: which of them a thing has, only the place can say. So then
            // the nearest has the most of it.
            Plane least;
            if (p.uneven) least = nearest(p.with);
            std::vector<Plane> tone(p.shades ? count : 0);  // how far it is each one's color, with those of the same
            if (p.shades)
                for (const size_t j : p.with) {
                    tone[j] = Plane(n, 1e-6f);
                    for (const size_t s : p.with)
                        if (same(s, j)) f.each([&](size_t i) { tone[j][i] += share[s][i]; });
                }
            const auto by_way = [&](size_t j, size_t i) {
                const float t = (least[i] + 2) / (way[j][i] + 2), t2 = t * t;
                return p.shades ? t2 * t2 * t2 * tone[j][i] : t2 * t2 * t2;
            };
            // Where a later one of another strength lies on them, that one's counts, as far as it covers them and may lie there itself.
            const auto differ = [&](size_t j, size_t s) { return std::fabs(wishes_[shown_[j].wish].strength - wishes_[shown_[s].wish].strength) >= 0.02f; };
            std::vector<Plane> laid(count);
            if (p.uneven && std::any_of(p.with.begin(), p.with.end(), [&](size_t s) { return differ(p.with[0], s); })) {
                Plane sum(n, 0.0f);
                for (const size_t j : p.with) {
                    laid[j] = f.make([&](size_t i) { return by_way(j, i); });
                    f.each([&](size_t i) { sum[i] += laid[j][i]; });
                }
                for (const size_t j : p.with) f.each([&](size_t i) { laid[j][i] = sum[i] > 1e-20f ? laid[j][i] / sum[i] : 0.0f; });
                for (size_t y = 1; y < p.with.size(); ++y) {
                    const size_t s = p.with[y];
                    if (std::none_of(p.with.begin(), p.with.begin() + static_cast<std::ptrdiff_t>(y), [&](size_t j) { return differ(j, s); })) continue;
                    const StrokeWish& on_it = wishes_[shown_[s].wish];
                    const float* const paint = on_it.painted ? on_it.painted : on_it.shape;
                    const auto covers = [&](size_t i) { return unit(paint[i]) * (cut[s].empty() ? 1.0f : cut[s][i]); };
                    for (size_t x = 0; x < y; ++x)
                        if (differ(p.with[x], s)) f.each([&](size_t i) { laid[p.with[x]][i] *= 1 - covers(i); });
                    f.each([&](size_t i) { laid[s][i] += (1 - laid[s][i]) * covers(i); });
                }
            }
            const auto part_of = [&](size_t j, size_t i) { return !p.uneven ? area[j][i] * share[j][i] : laid[j].empty() ? by_way(j, i) : laid[j][i]; };
            if (p.uneven) {
                f.each([&](size_t i) {
                    all[i] = 0;
                    for (const size_t j : p.with) all[i] += part_of(j, i);
                });
            }
            const std::vector<Plane> rest = left_of_each(p, f.make([&](size_t i) { return own[i] * high[i]; }));
            const bool less = !rest.empty() || std::any_of(p.with.begin(), p.with.end(), [&](size_t j) { return !cut[j].empty() || !bare[j].empty(); });
            const float none = p.uneven ? 1e-20f : 1e-6f;
            for (const size_t k : p.of) {
                weight[k] = f.make([&](size_t i) { return all[i] > none ? own[i] * high[i] * part_of(k, i) / all[i] : 0.0f; });
                double under_it = 0;
                for (const int i : on[k]) under_it += all[i] > none ? own[i] * high[i] : 0.0f;
                // The model did not follow at all: then what is under the stroke has its color, and nothing else.
                const bool follows = on[k].empty() || under_it >= 0.3 * on[k].size();
                if (!follows) {
                    const Stored& laid = shown_[k].painted.empty() ? shown_[k].shape : shown_[k].painted;
                    f.each([&](size_t i) { weight[k][i] = std::max(weight[k][i], laid[i]); });
                }
                counts[k] = weight[k];
                for (const size_t j : beside[k]) f.each([&](size_t i) { counts[k][i] *= 1 - weight[j][i]; });
                if (!less) continue;
                erased[k] = !rest.empty();
                // What one has lost, to the Eraser or to an area, is for those that have not. One that a later area covers needs none of it there.
                const size_t me = std::find(p.with.begin(), p.with.end(), k) - p.with.begin();
                const auto left = [&](size_t j, size_t i) { return (rest.empty() ? 1.0f : rest[j][i]) * (cut[p.with[j]].empty() ? 1.0f : cut[p.with[j]][i]); };
                f.each([&](size_t i) {
                    const float mine = left(me, i);
                    if (mine <= 0) {
                        weight[k][i] = 0;
                        return;
                    }
                    float sum = 0, most = 0;
                    for (size_t j = 0; j < p.with.size(); ++j) {
                        const Plane& b = bare[p.with[j]];
                        const float v = left(j, i) * (b.empty() ? 1.0f : std::max(b[i], 1e-3f));
                        sum += part_of(p.with[j], i) * v, most = std::max(most, v);
                    }
                    const float shared = sum > 1e-20f ? own[i] * high[i] * std::min(part_of(k, i) * mine / sum * most, 1.0f) : 0.0f;
                    weight[k][i] = std::max(shared, follows ? 0.0f : weight[k][i] * mine);
                });
            }
        }
    }

    // In an area of its own color a stroke of another strength covers its place only: the rest is as it was filled.
    for (const size_t k : strokes)
        for (size_t j = 0; j < k; ++j) {
            const StrokeWish &p = wishes_[shown_[j].wish], &q = wishes_[shown_[k].wish];
            if (shown_[j].area.empty() || std::hypot(p.a - q.a, p.b - q.b) >= 3 || std::fabs(p.strength - q.strength) < 0.02f) continue;
            const float* const paint = q.painted ? q.painted : q.shape;
            Plane seen = weight[j];  // where an area of another color was laid on it since, the stroke does not lie in it
            for (size_t m = j + 1; m < k; ++m)
                if (!shown_[m].area.empty()) f.each([&](size_t i) { seen[i] *= 1 - unit(weight[m][i]); });
            f.each([&](size_t i) { weight[k][i] = std::min(weight[k][i], std::max(unit(paint[i]), 1 - seen[i])); });
        }

    // Of an area the answer says nothing where a later stroke's thing lies in it: it has that one's color there.
    std::vector<Plane> hidden(count);
    for (size_t k = 0; k < count; ++k)
        for (size_t j = k + 1; j < count && !shown_[k].area.empty(); ++j) {
            if (!shown_[j].area.empty() || f.sum([&](size_t i) { return weight[j][i] * weight[k][i]; }) < 4) continue;
            if (hidden[k].empty()) hidden[k] = Plane(n, 0.0f);
            f.each([&](size_t i) { hidden[k][i] = 1 - (1 - hidden[k][i]) * (1 - unit(weight[j][i])); });
        }
    for (size_t k = 0; k < count; ++k)
        if (!hidden[k].empty()) f.each([&](size_t i) { counts[k][i] *= 1 - hidden[k][i]; });

    // In their order, a filled area over what was there before. Strokes have parts that add up, also with an area between them that lies elsewhere:
    // strokes_*: what of the layer is from strokes, and not under an area. _w: how much color; _c: how much is covered, which takes the place of what
    // is below whatever the strength is.
    float *la = layer, *lb = layer + n, *lw = layer + 2 * n;
    Plane run_a(n, 0.0f), run_b(n, 0.0f), run_w(n, 0.0f), run_c(n, 0.0f), strokes_a(n, 0.0f), strokes_b(n, 0.0f), strokes_w(n, 0.0f), strokes_c(n, 0.0f);
    bool open = false;
    const auto lay = [&](bool filled) {
        if (!open) return;
        f.each([&](size_t i) {
            const float c = std::min(run_c[i], 1.0f), k = run_c[i] > 1 ? 1 / run_c[i] : 1.0f, a = run_a[i] * k, b = run_b[i] * k, w = run_w[i] < run_c[i] ? run_w[i] * k : c;
            run_a[i] = run_b[i] = run_w[i] = run_c[i] = 0;
            float &sa = strokes_a[i], &sb = strokes_b[i], &sw = strokes_w[i], &sc = strokes_c[i];
            if (filled || !(sc > 0)) {
                la[i] = la[i] * (1 - c) + a, lb[i] = lb[i] * (1 - c) + b, lw[i] = lw[i] * (1 - c) + w;
                if (!filled) sa = a, sb = b, sw = w, sc = c;
                return;
            }
            if (!(c > 0)) return;
            const float room = 1 - sc;  // what lies below makes room first, and then the earlier strokes
            const float below = c < room ? (room - c) / room : 0.0f, keep = c > room ? (1 - c) / sc : 1.0f;
            la[i] = sa * keep + (la[i] - sa) * below + a, lb[i] = sb * keep + (lb[i] - sb) * below + b, lw[i] = sw * keep + (lw[i] - sw) * below + w;
            sa = sa * keep + a, sb = sb * keep + b, sw = std::min(sw * keep + w, 1.0f), sc = std::min(sc * keep + c, 1.0f);
        });
        open = false;
    };
    // m: how much of it is at a pixel; from: the pixels that say what is missing.
    const auto add = [&](size_t k, const Plane& m, const Plane& from) {
        const StrokeWish& wish = wishes_[shown_[k].wish];
        const float* const kept = erased[k] ? nullptr : wish.kept;
        const bool filled = !shown_[k].area.empty();
        // What is missing to the color asked for, as a smooth field: beside the stroke finer, for the model follows more under it.
        Plane ea(n), eb(n);
        f.each([&](size_t i) {
            ea[i] = eb[i] = 0;
            if (!(from[i] > 0)) return;  // it does not count
            possible_color(g.light[i], wish.a, wish.b, ea[i], eb[i]);
            ea[i] -= g.made.a[i], eb[i] -= g.made.b[i];
        });
        const auto spread = [&](const Plane& v, double sigma, Plane& a, Plane& b, Plane& s) {
            a = f.gauss(f.make([&](size_t i) { return ea[i] * v[i]; }), sigma);
            b = f.gauss(f.make([&](size_t i) { return eb[i] * v[i]; }), sigma);
            s = f.gauss(v, sigma);
        };
        Plane wa, wb, ws, fa, fb, fs, near;
        spread(from, 32, wa, wb, ws);
        if (!filled) {
            near = f.gauss(close[k], 4);
            close[k] = Plane();
            Plane oa, ob, os;
            spread(f.make([&](size_t i) { return from[i] * (1 - near[i]); }), 32, oa, ob, os);
            f.each([&](size_t i) { wa[i] = oa[i] + 0.05f * wa[i], wb[i] = ob[i] + 0.05f * wb[i], ws[i] = os[i] + 0.05f * ws[i]; });
            spread(from, 6, fa, fb, fs);
        }
        f.each([&](size_t i) {
            float a = wish.a, b = wish.b;
            const float c = m[i] * (kept ? unit(kept[i]) : 1.0f), v = c * wish.strength;
            if (c <= 0) return;
            const float s = std::max(ws[i], 1e-4f);
            float ca = wa[i] / s, cb = wb[i] / s;
            if (!filled) {
                const float t = std::max(fs[i], 1e-3f);
                ca += (fa[i] / t - ca) * near[i], cb += (fb[i] / t - cb) * near[i];
            }
            if (const float over = filled && !hidden[k].empty() ? hidden[k][i] : 0.0f; over > 0) ca += (a - g.made.a[i] - ca) * over, cb += (b - g.made.b[i] - cb) * over;
            possible_color(g.light[i], g.made.a[i] + ca, g.made.b[i] + cb, a, b);
            run_a[i] += v * a, run_b[i] += v * b, run_w[i] += v, run_c[i] += c;
        });
        open = true;
    };
    for (size_t k = 0; k < count; ++k) {
        check();
        const Plane m = std::move(weight[k]), from = std::move(counts[k]);
        const bool filled = !shown_[k].area.empty();
        if (filled) lay(false);
        add(k, m, from);
        if (!filled) continue;
        lay(true);
        const float* const kept = wishes_[shown_[k].wish].kept;
        f.each([&](size_t i) {
            const float beside = 1 - unit(m[i]) * (kept ? unit(kept[i]) : 1.0f);
            strokes_a[i] *= beside, strokes_b[i] *= beside, strokes_w[i] *= beside, strokes_c[i] *= beside;
        });
    }
    lay(false);
}

}  // namespace srup
