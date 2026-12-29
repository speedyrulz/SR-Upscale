#include "SmallFaces.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "Restore.h"

namespace srup_app
{
    namespace
    {
        constexpr size_t kMostFaces = 100000; // of a record
        constexpr double kMostSide = 65535;   // of its photo
        double Quarter(double v) { return std::round(v * 4) / 4; }
        HeadBox Rounded(HeadBox const& h) { return {Quarter(h.x0), Quarter(h.y0), Quarter(h.x1), Quarter(h.y1)}; }
        auto PlaceOf(HeadBox const& h) { return std::tie(h.y0, h.x0, h.y1, h.x1); }
        bool Before(HeadBox const& a, HeadBox const& b) { return PlaceOf(a) < PlaceOf(b); }

        // How far a head lies from the border of a window; where the photo ends there is none.
        double Depth(HeadBox const& h, PixelRect const& w, PixelSize photo)
        {
            double const far = std::numeric_limits<double>::max();
            return std::min({w.x <= 0 ? far : h.x0 - w.x, w.y <= 0 ? far : h.y0 - w.y, w.x + w.w >= int32_t(photo.w) ? far : w.x + w.w - h.x1,
                             w.y + w.h >= int32_t(photo.h) ? far : w.y + w.h - h.y1});
        }

        // The window in which a head lies deepest, of those in `of` (nullptr: of all). As many as there are: it lies wholly in none.
        size_t DeepestIn(SmallFaces const& faces, HeadBox const& h, std::vector<bool> const* of)
        {
            size_t best = faces.windows.size();
            double depth = 0;
            for (size_t i = 0; i < faces.windows.size(); ++i)
                if ((!of || (i < of->size() && (*of)[i])) && LiesIn(h, faces.windows[i].at, faces.input))
                    if (double const d = Depth(h, faces.windows[i].at, faces.input); best == faces.windows.size() || d > depth) best = i, depth = d;
            return best;
        }

        // More heads, each into the window in which it lies deepest; those that lie wholly in none are left out.
        void Settle(SmallFaces& faces, std::vector<HeadBox> const& more)
        {
            for (HeadBox const& h : more)
            {
                size_t const best = DeepestIn(faces, h, nullptr);
                if (best == faces.windows.size()) continue;
                faces.windows[best].heads.push_back(uint32_t(faces.heads.size()));
                faces.heads.push_back(h);
            }
        }
    }

    SmallFaces FacesOf(std::vector<FaceBox> found, PixelSize input, double scale)
    {
        SmallFaces out;
        out.input = input;
        for (FaceBox const& f : found)
            if (HeadBox const h = Rounded(HeadOf(f)); IsSmall(h, scale) && h.Width() > 0 && h.Height() > 0) out.heads.push_back(h);
        std::sort(out.heads.begin(), out.heads.end(), Before);
        out.first = out.heads.size();
        out.windows = CoverHeads(out.heads, input);
        out.known = std::move(found);
        out.searched = out.windows.empty();
        return out;
    }

    SmallFaces WithMore(SmallFaces faces, std::vector<std::vector<FaceBox>> const& found, double scale)
    {
        std::vector<FaceBox> more;
        for (size_t i = 0; i < std::min(found.size(), faces.windows.size()); ++i)
            for (FaceBox f : found[i])
            {
                PixelRect const& w = faces.windows[i].at;
                f.x0 += w.x, f.x1 += w.x, f.y0 += w.y, f.y1 += w.y;
                if (LiesIn(Rounded(HeadOf(f)), w, faces.input)) more.push_back(f); // half a face at the border is what a neighbor has whole
            }
        size_t const before = faces.known.size();
        AddNewFaces(faces.known, std::move(more));
        std::vector<HeadBox> heads;
        for (size_t i = before; i < faces.known.size(); ++i)
            if (HeadBox const h = Rounded(HeadOf(faces.known[i])); IsSmall(h, scale)) heads.push_back(h);
        std::sort(heads.begin(), heads.end(), Before);
        Settle(faces, heads);
        faces.searched = true;
        return faces;
    }

    std::optional<SmallFaces> Settled(SmallFaces const& faces, std::vector<bool> const& laid)
    {
        std::optional<SmallFaces> out;
        for (size_t i = 0; i < faces.windows.size(); ++i)
        {
            if (i >= laid.size() || laid[i]) continue;
            for (uint32_t const head : faces.windows[i].heads)
            {
                if (head < faces.first) continue; // the windows were chosen for these
                size_t const best = DeepestIn(faces, faces.heads[head], &laid);
                if (best == faces.windows.size()) continue;
                if (!out) out = faces;
                std::erase(out->windows[i].heads, head);
                auto& heads = out->windows[best].heads;
                heads.insert(std::upper_bound(heads.begin(), heads.end(), head), head);
            }
        }
        return out;
    }

    std::vector<RedrawPlace> PlacesOf(SmallFaces const& faces, std::vector<RedrawPlace> const& strokes)
    {
        std::vector<RedrawPlace> out;
        for (FaceWindow const& w : faces.windows)
        {
            if (w.heads.empty()) continue;
            RedrawPlace p;
            p.wish = kFoundPlace;
            p.cut = w.at;
            p.input = faces.input;
            for (uint32_t const i : w.heads) p.heads.push_back(faces.heads[i]);
            for (RedrawPlace const& s : strokes)
                if (!s.Found() && !s.mask.Empty() && s.mask.at.x < w.at.x + w.at.w && w.at.x < s.mask.at.x + s.mask.at.w && s.mask.at.y < w.at.y + w.at.h &&
                    w.at.y < s.mask.at.y + s.mask.at.h)
                    p.above.push_back(s.mask);
            out.push_back(std::move(p));
        }
        return out;
    }

    namespace
    {
        // `mask` with less weight where `above` has some: where that one is full, nothing is left. What it does not touch stays the ellipse.
        void GiveWay(LayMask& mask, PixelRect const& window, LayMask const& above)
        {
            PixelRect at = mask.at;
            if (!mask.plane)
            {
                int32_t const x0 = std::max(int32_t(std::floor(mask.cx - mask.rx * mask.none)), window.x), y0 = std::max(int32_t(std::floor(mask.cy - mask.ry * mask.none)), window.y);
                at = {x0, y0, std::min(int32_t(std::ceil(mask.cx + mask.rx * mask.none)), window.x + window.w) - x0,
                      std::min(int32_t(std::ceil(mask.cy + mask.ry * mask.none)), window.y + window.h) - y0};
            }
            if (at.w <= 0 || at.h <= 0 || at.x >= above.at.x + above.at.w || above.at.x >= at.x + at.w || at.y >= above.at.y + above.at.h || above.at.y >= at.y + at.h) return;
            auto plane = std::make_shared<std::vector<float>>(size_t(at.w) * at.h);
            for (int32_t y = 0; y < at.h; ++y)
                for (int32_t x = 0; x < at.w; ++x)
                {
                    size_t const i = size_t(y) * at.w + x;
                    double const dx = (at.x + x + 0.5 - mask.cx) / mask.rx, dy = (at.y + y + 0.5 - mask.cy) / mask.ry;
                    double const own = mask.plane ? (*mask.plane)[i] : std::clamp((mask.none - std::sqrt(dx * dx + dy * dy)) / (mask.none - mask.full), 0.0, 1.0);
                    int32_t const u = at.x + x - above.at.x, v = at.y + y - above.at.y;
                    bool const there = u >= 0 && v >= 0 && u < above.at.w && v < above.at.h;
                    (*plane)[i] = float(own * (there ? 1 - (*above.plane)[size_t(v) * above.at.w + u] : 1));
                }
            mask.at = at;
            mask.plane = std::move(plane);
        }
    }

    std::optional<LayWindow> FaceWindowOf(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale)
    {
        PixelRect const at = WindowAt(place, scale);
        if (!drawn || drawn->haze || drawn->picture.w != at.w || drawn->picture.h != at.h) return std::nullopt;
        FaceWindow window{place.cut, {}};
        for (uint32_t i = 0; i < place.heads.size(); ++i) window.heads.push_back(i);
        std::vector<LayWindow> out;
        LayHeads(window, place.heads, place.input, scale, std::shared_ptr<FloatImage const>(drawn, &drawn->picture), nullptr, false, out);
        if (out.empty()) return std::nullopt;
        if (place.above.empty()) return std::move(out[0]);
        // All strokes together, for the parts of one go over into each other: a face that gave way to one after the other would show there.
        LayMask strokes;
        strokes.at = at;
        auto plane = std::make_shared<std::vector<float>>(size_t(at.w) * at.h);
        for (RedrawMask const& s : place.above)
        {
            LayMask const above = LayMaskOf(s, scale);
            int32_t const x0 = std::max(at.x, above.at.x), x1 = std::min(at.x + at.w, above.at.x + above.at.w);
            for (int32_t y = std::max(at.y, above.at.y); y < std::min(at.y + at.h, above.at.y + above.at.h); ++y)
                for (int32_t x = x0; x < x1; ++x)
                {
                    float& w = (*plane)[size_t(y - at.y) * at.w + (x - at.x)];
                    w = std::min(1.0f, w + (*above.plane)[size_t(y - above.at.y) * above.at.w + (x - above.at.x)]);
                }
        }
        strokes.plane = std::move(plane);
        for (LayMask& m : out[0].masks) GiveWay(m, at, strokes);
        return std::move(out[0]);
    }

    std::string SmallFacesJson(SmallFaces const& faces, size_t rebuilt)
    {
        std::string s = "{\"faces\": " + std::to_string(faces.heads.size()) + ", \"rebuilt\": " + std::to_string(rebuilt) + ", \"first\": " + std::to_string(faces.first) + ", \"width\": " +
                        std::to_string(faces.input.w) + ", \"height\": " + std::to_string(faces.input.h) + ", \"quarters\": [";
        for (size_t i = 0; i < faces.heads.size(); ++i)
        {
            HeadBox const& h = faces.heads[i];
            for (double const v : {h.x0, h.y0, h.x1, h.y1})
            {
                if (s.back() != '[') s += ", ";
                s += std::to_string(std::llround(v * 4));
            }
        }
        return s + "]}";
    }

    std::string SmallFacesEntry(bool on, SmallFaces const* faces, size_t rebuilt) { return !on ? std::string() : faces ? SmallFacesJson(*faces, rebuilt) : "true"; }

    bool SmallFacesOn(JsonValue const* options)
    {
        JsonValue const* const v = options ? options->Find("small_faces") : nullptr;
        return v && (v->type == JsonValue::Type::Object || (v->type == JsonValue::Type::Bool && v->boolean));
    }

    std::optional<SmallFaces> ReadSmallFaces(JsonValue const* options)
    {
        JsonValue const* const v = options ? options->Find("small_faces") : nullptr;
        if (!v || v->type != JsonValue::Type::Object) return std::nullopt;
        auto const whole = [](JsonValue const* n, double least, double most, double& out) {
            if (!n || n->type != JsonValue::Type::Number || !(n->number >= least && n->number <= most) || n->number != std::floor(n->number)) return false;
            out = n->number;
            return true;
        };
        double count = 0, first = 0, w = 0, h = 0;
        if (!whole(v->Find("faces"), 0, kMostFaces, count) || !whole(v->Find("first"), 0, count, first) || !whole(v->Find("width"), 1, kMostSide, w) ||
            !whole(v->Find("height"), 1, kMostSide, h))
            return std::nullopt;
        JsonValue const* const places = v->Find("quarters");
        if (!places || places->type != JsonValue::Type::Array || places->items.size() != size_t(count) * 4) return std::nullopt;
        SmallFaces out;
        out.input = {uint32_t(w), uint32_t(h)};
        std::vector<HeadBox> heads;
        for (size_t i = 0; i < places->items.size(); i += 4)
        {
            double q[4];
            for (size_t k = 0; k < 4; ++k)
                if (!whole(&places->items[i + k], -4 * kMostSide, 8 * kMostSide, q[k])) return std::nullopt;
            HeadBox const head{q[0] / 4, q[1] / 4, q[2] / 4, q[3] / 4};
            // As the finder's are: something of it in the photo, and small at any scale. A giant one would take minutes to lay back.
            if (head.Width() <= 0 || head.Height() <= 0 || !IsSmall(head, 1) || head.x1 <= 0 || head.y1 <= 0 || head.x0 >= w || head.y0 >= h) return std::nullopt;
            heads.push_back(head);
        }
        out.first = size_t(first);
        out.heads.assign(heads.begin(), heads.begin() + ptrdiff_t(out.first));
        out.windows = CoverHeads(out.heads, out.input);
        Settle(out, {heads.begin() + ptrdiff_t(out.first), heads.end()});
        out.searched = true;
        return out;
    }
}
