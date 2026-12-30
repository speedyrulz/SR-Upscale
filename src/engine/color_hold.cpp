#include "color_hold.h"

#include "cielab.h"

namespace srup {

using hold::Plane;

namespace {

Plane plane_of(const float* v, int w, int h) {
    Plane p(w, h);
    std::copy_n(v, p.v.size(), p.v.begin());
    return p;
}

}  // namespace

ColorHold::ColorHold(const float* ab, int w, int h, int out_w, int out_h, double sigma, double gain)
    : W_(out_w), H_(out_h), sigma_(sigma), gain_(static_cast<float>(gain)), k_(hold::cell_side(sigma)),
      paint_a_(plane_of(ab, w, h)), paint_b_(plane_of(ab + static_cast<size_t>(w) * h, w, h)), big_a_(paint_a_, out_w, out_h),
      big_b_(paint_b_, out_w, out_h), cells_a_((out_w + k_ - 1) / k_, (out_h + k_ - 1) / k_), cells_b_(cells_a_.w, cells_a_.h) {}

void ColorHold::measure(const std::vector<Rect>& tiles, const std::function<bool(int)>& has, const Blend& blend) {
    std::lock_guard lk(m_);
    measured_.resize(tiles.size(), 0);
    const int cw = cells_a_.w, ch = cells_a_.h;
    // the cells that new tiles touch, in bands of rows; each is measured over all the tiles there are now
    std::vector<char> fresh(static_cast<size_t>(ch) * cw, 0);
    std::vector<int> taken;
    for (int i = 0; i < static_cast<int>(tiles.size()); ++i) {
        if (measured_[i] || !has(i)) continue;
        const Rect& t = tiles[i];
        taken.push_back(i);
        for (int cy = t.y / k_; cy < std::min(ch, (t.y + t.h + k_ - 1) / k_); ++cy)
            for (int cx = t.x / k_; cx < std::min(cw, (t.x + t.w + k_ - 1) / k_); ++cx) fresh[static_cast<size_t>(cy) * cw + cx] = 1;
    }
    if (taken.empty()) return;
    now_.reset();
    constexpr int kBand = 32;  // rows of cells
    for (int c0 = 0; c0 < ch; c0 += kBand) {
        const int c1 = std::min(ch, c0 + kBand);
        int left = cw, right = 0, top = c1, bottom = c0;
        for (int cy = c0; cy < c1; ++cy)
            for (int cx = 0; cx < cw; ++cx)
                if (fresh[static_cast<size_t>(cy) * cw + cx]) {
                    left = std::min(left, cx), right = std::max(right, cx + 1);
                    top = std::min(top, cy), bottom = std::max(bottom, cy + 1);
                }
        if (left >= right) continue;
        const int n = right - left;
        const Rect r{left * k_, top * k_, std::min(W_, right * k_) - left * k_, std::min(H_, bottom * k_) - top * k_};
        // every row's sums first: the rows come in any order, their sums are added up in one
        std::vector<double> sums(static_cast<size_t>(r.h) * n * 2, 0.0);
        blend(r, [&](int y, const float* rgb, const uint8_t* any) {
            std::vector<float> pa(r.w), pb(r.w);
            big_a_.row(y, r.x, r.w, pa.data()), big_b_.row(y, r.x, r.w, pb.data());
            double* s = sums.data() + static_cast<size_t>(y - r.y) * n * 2;
            for (int x = 0; x < r.w; ++x) {
                if (!any[x]) continue;
                float fy, a, b;
                lab_from_srgb(rgb[3 * x], rgb[3 * x + 1], rgb[3 * x + 2], fy, a, b);
                double* c = s + static_cast<size_t>(x / k_) * 2;
                c[0] += pa[x] - a * gain_, c[1] += pb[x] - b * gain_;
            }
        });
        for (int cy = top; cy < bottom; ++cy) {
            const int y0 = cy * k_ - r.y, y1 = std::min(H_, (cy + 1) * k_) - r.y;
            for (int cx = left; cx < right; ++cx) {
                double a = 0, b = 0;
                for (int y = y0; y < y1; ++y) {
                    const double* s = sums.data() + (static_cast<size_t>(y) * n + (cx - left)) * 2;
                    a += s[0], b += s[1];
                }
                const double area = static_cast<double>(y1 - y0) * (std::min(W_, (cx + 1) * k_) - cx * k_);
                cells_a_.row(cy)[cx] = static_cast<float>(a / area), cells_b_.row(cy)[cx] = static_cast<float>(b / area);
            }
        }
    }
    for (const int i : taken) measured_[i] = 1;
}

std::shared_ptr<const ColorHold::Now> ColorHold::now() {
    std::lock_guard lk(m_);
    if (!now_) {
        auto n = std::make_shared<Now>(Now{cells_a_, cells_b_});
        hold::blur_cells(n->a, sigma_, k_), hold::blur_cells(n->b, sigma_, k_);
        now_ = std::move(n);
    }
    return now_;
}

void ColorHold::mean(const Now& now, int x, int y, int k, float& a, float& b) const {
    // At the four pixels around the middle: between the cells' centers it is straight, and those of 16 pixels lie at the edge of 4.
    float sum_a = 0, sum_b = 0;
    for (const int py : {(k - 1) / 2, k / 2})
        for (const int px : {(k - 1) / 2, k / 2}) {
            int i0, i1, j0, j1;
            float fy, fx;
            hold::bilinear_at(std::min(y + py, H_ - 1), now.a.h, H_, i0, i1, fy), hold::bilinear_at(std::min(x + px, W_ - 1), now.a.w, W_, j0, j1, fx);
            sum_a += (1 - fy) * ((1 - fx) * now.a.row(i0)[j0] + fx * now.a.row(i0)[j1]) + fy * ((1 - fx) * now.a.row(i1)[j0] + fx * now.a.row(i1)[j1]);
            sum_b += (1 - fy) * ((1 - fx) * now.b.row(i0)[j0] + fx * now.b.row(i0)[j1]) + fy * ((1 - fx) * now.b.row(i1)[j0] + fx * now.b.row(i1)[j1]);
        }
    a = a * gain_ + 0.25f * sum_a, b = b * gain_ + 0.25f * sum_b;
}

void ColorHold::row(const Now& now, int y, int x0, int n, const uint8_t* any, float* rgb, const float* more) const {
    int i0, i1, j0, j1;
    float fy, fx;
    hold::bilinear_at(y, now.a.h, H_, i0, i1, fy);
    const float *ua = now.a.row(i0), *da = now.a.row(i1), *ub = now.b.row(i0), *db = now.b.row(i1);
    for (int x = 0; x < n; ++x, rgb += 3) {
        if (!any[x]) continue;
        hold::bilinear_at(x0 + x, now.a.w, W_, j0, j1, fx);
        float l, a, b;
        lab_from_srgb(rgb[0], rgb[1], rgb[2], l, a, b);
        a = a * gain_ + (1 - fy) * ((1 - fx) * ua[j0] + fx * ua[j1]) + fy * ((1 - fx) * da[j0] + fx * da[j1]);
        b = b * gain_ + (1 - fy) * ((1 - fx) * ub[j0] + fx * ub[j1]) + fy * ((1 - fx) * db[j0] + fx * db[j1]);
        if (more) a += more[2 * x], b += more[2 * x + 1];
        srgb_from_lab(l, a, b, rgb);
    }
}

}  // namespace srup
