#include "SmallFaces.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

#include "Restore.h"

namespace srup_app
{
    namespace
    {
        constexpr size_t kMostFaces = 100000; // of a record
        constexpr double kMostSide = 65535;   // of its photo
        constexpr int kSoftRule = 1;          // how the soft parts follow from their heads: another number is another way
        double Quarter(double v) { return std::round(v * 4) / 4; }
        HeadBox Rounded(HeadBox const& h) { return {Quarter(h.x0), Quarter(h.y0), Quarter(h.x1), Quarter(h.y1)}; }
        auto PlaceOf(HeadBox const& h) { return std::tie(h.y0, h.x0, h.y1, h.x1); }
        bool Before(HeadBox const& a, HeadBox const& b) { return PlaceOf(a) < PlaceOf(b); }

        std::string QuartersOf(std::vector<HeadBox> const& heads)
        {
            std::string s = "[";
            for (HeadBox const& h : heads)
                for (double const v : {h.x0, h.y0, h.x1, h.y1})
                {
                    if (s.back() != '[') s += ", ";
                    s += std::to_string(std::llround(v * 4));
                }
            return s + "]";
        }
        bool Whole(JsonValue const* n, double least, double most, double& out)
        {
            if (!n || n->type != JsonValue::Type::Number || !(n->number >= least && n->number <= most) || n->number != std::floor(n->number)) return false;
            out = n->number;
            return true;
        }
        // The heads of a record; false: damaged. `fits`: whether it is one that the finder can have given.
        template <typename Fits>
        bool ReadQuarters(JsonValue const* places, std::vector<HeadBox>& heads, Fits const& fits)
        {
            if (!places || places->type != JsonValue::Type::Array || places->items.size() % 4 || places->items.size() > 4 * kMostFaces) return false;
            for (size_t i = 0; i < places->items.size(); i += 4)
            {
                double q[4];
                for (size_t k = 0; k < 4; ++k)
                    if (!Whole(&places->items[i + k], -4 * kMostSide, 8 * kMostSide, q[k])) return false;
                HeadBox const head{q[0] / 4, q[1] / 4, q[2] / 4, q[3] / 4};
                if (!fits(head)) return false;
                heads.push_back(head);
            }
            return true;
        }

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

        // Whether a weak find lies on the head or the chest of a person who is far larger: an ear, a mouth or a badge, and drawn again with the crowd it would
        // take a piece of someone who came out well.
        bool OnPerson(HeadBox const& find, HeadBox const& person)
        {
            double const h = person.Height(), dx = std::abs(find.x0 + find.x1 - person.x0 - person.x1) / 2, dy = (find.y0 + find.y1 - person.y0 - person.y1) / 2;
            return find.Height() < 0.8 * h && dy > -0.6 * h && dy < 2 * h && dx < (dy < 0.55 * h ? 0.5 : 0.9) * h;
        }

        // The boxes of the people in a crowd. The surest come first; one whose middle another one covers already adds nothing to be drawn, and is left out.
        std::vector<HeadBox> Thinned(std::vector<FaceBox> people, PixelSize input)
        {
            std::sort(people.begin(), people.end(), [](FaceBox const& a, FaceBox const& b) {
                return std::tie(b.score, a.y0, a.x0, a.y1, a.x1) < std::tie(a.score, b.y0, b.x0, b.y1, b.x1);
            });
            std::map<std::pair<int, int>, std::vector<HeadBox>> kept; // by place, in cells of 32 pixels
            std::vector<HeadBox> out;
            for (FaceBox const& f : people)
            {
                HeadBox const h = HeadOf(f), box = Rounded(CrowdBox(h));
                if (!(box.x1 > 0 && box.y1 > 0 && box.x0 < input.w && box.y0 < input.h)) continue;
                double const x = (box.x0 + box.x1) / 2, y = (box.y0 + box.y1) / 2;
                int const cx = int(std::floor(x / 32)), cy = int(std::floor(y / 32));
                bool covered = false;
                for (int j = cy - 1; j <= cy + 1 && !covered; ++j)
                    for (int i = cx - 1; i <= cx + 1 && !covered; ++i)
                        if (auto const it = kept.find({j, i}); it != kept.end())
                            covered = std::any_of(it->second.begin(), it->second.end(), [&](HeadBox const& k) {
                                double const dx = (x - (k.x0 + k.x1) / 2) / k.Width(), dy = (y - (k.y0 + k.y1) / 2) / k.Height();
                                return box.Height() <= 1.2 * k.Height() && dx * dx + dy * dy < 0.35 * 0.35;
                            });
                if (covered) continue;
                kept[{cy, cx}].push_back(box);
                out.push_back(box);
            }
            return out;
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

    bool OfCrowd(SmallFaces const& faces, FaceWindow const& window)
    {
        return std::any_of(window.heads.begin(), window.heads.end(), [&](uint32_t i) { return i < faces.crowd; });
    }

    SmallFaces FacesOf(std::vector<FaceBox> found, PixelSize input, double scale, std::vector<FaceBox> blurred, bool anyWitness)
    {
        SmallFaces out;
        out.input = input;
        std::vector<bool> const crowd = InCrowd(found, anyWitness ? std::numeric_limits<double>::infinity() : WitnessHead(scale));
        std::vector<FaceBox> known, people;
        std::vector<HeadBox> large; // surely found, and not to be drawn again, or nearly so large
        for (FaceBox const& f : found)
            if (HeadBox const h = Rounded(HeadOf(f)); f.score >= kSureFace && h.Height() * scale >= 0.8 * SmallHead(scale)) large.push_back(h);
        for (size_t i = 0; i < found.size(); ++i)
        {
            FaceBox const& f = found[i];
            HeadBox const h = Rounded(HeadOf(f));
            bool const small = IsSmall(h, scale) && h.Width() > 0 && h.Height() > 0;
            if (small && crowd[i] && (f.score >= kSureFace || std::none_of(large.begin(), large.end(), [&](HeadBox const& p) { return OnPerson(h, p); })))
                people.push_back(f);
            if (f.score < kSureFace) continue;
            known.push_back(f);
            if (small && !crowd[i]) out.heads.push_back(h);
            if (CanBeSoft(h, input)) out.soft.heads.push_back(h);
        }
        found = std::move(known);
        std::vector<HeadBox> group = Thinned(people, input);
        std::sort(group.begin(), group.end(), Before);
        if (!blurred.empty()) // held against all of the first search: one that is there, but too small or too large for a soft part, stays out
        {
            std::vector<FaceBox> all = found;
            AddNewFaces(all, std::move(blurred));
            for (size_t i = found.size(); i < all.size(); ++i)
                if (HeadBox const h = Rounded(HeadOf(all[i])); CanBeSoft(h, input)) out.soft.heads.push_back(h);
        }
        std::sort(out.heads.begin(), out.heads.end(), Before);
        std::sort(out.soft.heads.begin(), out.soft.heads.end(), Before);
        out.crowd = group.size();
        out.heads.insert(out.heads.begin(), group.begin(), group.end());
        out.first = out.heads.size();
        out.windows = CoverHeads(out.heads, input, {.close = out.crowd});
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
        // What is laid back with the crowd is there already: from another window it would be a second face, half over the first.
        auto const drawnWithCrowd = [&](HeadBox const& h) {
            double const x = (h.x0 + h.x1) / 2, y = (h.y0 + h.y1) / 2;
            return std::any_of(faces.heads.begin(), faces.heads.begin() + ptrdiff_t(faces.crowd), [&](HeadBox const& k) {
                return std::abs(x - (k.x0 + k.x1) / 2) < 0.4 * k.Width() && std::abs(y - (k.y0 + k.y1) / 2) < 0.4 * k.Height() && h.Height() < k.Height();
            });
        };
        size_t const before = faces.known.size();
        AddNewFaces(faces.known, std::move(more));
        std::vector<HeadBox> heads;
        for (size_t i = before; i < faces.known.size(); ++i)
            if (HeadBox const h = Rounded(HeadOf(faces.known[i])); IsSmall(h, scale) && !drawnWithCrowd(h)) heads.push_back(h);
        std::sort(heads.begin(), heads.end(), Before);
        Settle(faces, heads);
        faces.searched = true;
        return faces;
    }

    std::vector<bool> LaidOf(SmallFaces const& faces, std::vector<RedrawnCutPtr> const& drawn)
    {
        std::vector<bool> out;
        for (size_t i = 0; i < drawn.size(); ++i) out.push_back(drawn[i] && drawn[i]->LiesOn(i < faces.windows.size() && OfCrowd(faces, faces.windows[i])));
        return out;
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

    namespace
    {
        // The part of a mask that a window sees: with one pixel around it, for LayMaskOf goes from pixel to pixel. A stroke with Soft can be as large as the
        // photo, and each window has its own copy. Empty: nothing of it is there.
        RedrawMask PartOf(RedrawMask const& m, PixelRect const& window)
        {
            int32_t const x0 = std::max(m.at.x, window.x - 1), x1 = std::min(m.at.x + m.at.w, window.x + window.w + 1);
            int32_t const y0 = std::max(m.at.y, window.y - 1), y1 = std::min(m.at.y + m.at.h, window.y + window.h + 1);
            RedrawMask out;
            if (x0 >= x1 || y0 >= y1) return out;
            out.at = {x0, y0, x1 - x0, y1 - y0};
            out.weight.reserve(size_t(out.at.w) * out.at.h);
            for (int32_t y = y0; y < y1; ++y)
            {
                auto const row = m.weight.begin() + ptrdiff_t(y - m.at.y) * m.at.w + (x0 - m.at.x);
                out.weight.insert(out.weight.end(), row, row + out.at.w);
            }
            return std::any_of(out.weight.begin(), out.weight.end(), [](float v) { return v > 0; }) ? out : RedrawMask{};
        }
    }

    std::vector<RedrawPlace> PlacesOf(SmallFaces const& faces, std::vector<RedrawPlace> const& strokes, std::vector<RedrawSoft> const& soft)
    {
        std::vector<RedrawPlace> out;
        for (FaceWindow const& w : faces.windows)
        {
            if (w.heads.empty()) continue;
            RedrawPlace p;
            p.wish = kFoundPlace;
            p.cut = w.at;
            p.input = faces.input;
            p.crowd = OfCrowd(faces, w);
            p.upscaled = faces.upscaled;
            for (uint32_t const i : w.heads) p.heads.push_back(faces.heads[i]), p.heads.back().crowd = i < faces.crowd;
            for (RedrawPlace const& s : strokes)
                if (!s.Found() && !s.mask.Empty() && s.mask.at.x < w.at.x + w.at.w && w.at.x < s.mask.at.x + s.mask.at.w && s.mask.at.y < w.at.y + w.at.h &&
                    w.at.y < s.mask.at.y + s.mask.at.h)
                    p.above.push_back(s.mask);
            for (RedrawSoft const& s : soft)
                if (RedrawMask part = PartOf(s.mask, w.at); !part.Empty()) p.above.push_back(std::move(part));
            out.push_back(std::move(p));
        }
        return out;
    }

    size_t LeaveCovered(RedrawPlace& place, SoftMap const& soft, int32_t scale)
    {
        if (soft.cells.w <= 0 || place.heads.empty()) return 0;
        PixelRect const grid = SoftGrid(place.input), &at = soft.cells;
        auto const covered = [&](HeadBox const& h) {
            int32_t const x = std::clamp(int32_t(std::floor((h.x0 + h.x1) / 4)), 0, grid.w - 1) - at.x;
            int32_t const y = std::clamp(int32_t(std::floor((h.y0 + h.y1) / 4)), 0, grid.h - 1) - at.y;
            return x >= 0 && y >= 0 && x < at.w && y < at.h && soft.mask[size_t(y) * at.w + x] > 0.5f;
        };
        std::vector<double> heights;
        for (HeadBox const& h : place.heads) heights.push_back(h.Height() * scale);
        size_t const gone = std::erase_if(place.heads, covered);
        if (gone) place.sigma = HeadSigma(std::move(heights)), place.covered = place.heads.empty();
        return gone;
    }

    size_t LeaveCovered(std::vector<RedrawPlace>& places, SmallFaces const& faces, SoftMap const& soft, int32_t scale)
    {
        size_t gone = 0, i = 0;
        for (FaceWindow const& w : faces.windows)
        {
            if (w.heads.empty()) continue; // (it has no place)
            RedrawPlace& p = places.at(i++);
            RedrawPlace first;
            first.input = p.input;
            for (uint32_t const head : w.heads)
                if (head < faces.first) first.heads.push_back(faces.heads[head]);
            gone += LeaveCovered(p, soft, scale);
            LeaveCovered(first, soft, scale);
            if (!first.covered || p.covered) continue;
            gone += p.heads.size();
            p.heads.clear();
            p.covered = true;
        }
        return gone;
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
        if (!drawn || !drawn->LiesOn(place.crowd) || drawn->picture.w != at.w || drawn->picture.h != at.h) return std::nullopt;
        FaceWindow window{place.cut, {}};
        for (uint32_t i = 0; i < place.heads.size(); ++i) window.heads.push_back(i);
        std::vector<LayWindow> out;
        LayHeads(window, place.heads, place.input, scale, std::shared_ptr<FloatImage const>(drawn, &drawn->picture), nullptr, false, out);
        if (out.empty()) return std::nullopt;
        out[0].deep = place.crowd;
        if (place.sigma > 0) out[0].sigma = place.sigma, out[0].color = place.sigma * kColorOfSigma; // as before some heads were taken out: the others keep their tones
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

    std::string SmallFacesJson(SmallFaces const& faces, size_t rebuilt, std::vector<SoftHead> const* soft)
    {
        std::string s = "{\"faces\": " + std::to_string(faces.heads.size()) + ", \"rebuilt\": " + std::to_string(rebuilt) + ", \"first\": " + std::to_string(faces.first) +
                              (faces.crowd ? ", \"crowd\": " + std::to_string(faces.crowd) : std::string()) + ", \"width\": " + std::to_string(faces.input.w) + ", \"height\": " + std::to_string(faces.input.h) + ", \"quarters\": " + QuartersOf(faces.heads);
        s += faces.upscaled ? ", \"from\": \"upscale\"" : "";
        return s + (soft && !soft->empty() ? ", \"soft\": {\"rule\": " + std::to_string(kSoftRule) + ", \"quarters\": " + QuartersOf(*soft) + "}}" : "}");
    }

    std::string SmallFacesEntry(bool on, SmallFaces const* faces, size_t rebuilt, std::vector<SoftHead> const* soft)
    {
        return !on ? std::string() : faces ? SmallFacesJson(*faces, rebuilt, soft) : "true";
    }

    bool SmallFacesOn(JsonValue const* options)
    {
        JsonValue const* const v = options ? options->Find("small_faces") : nullptr;
        return v && (v->type == JsonValue::Type::Object || (v->type == JsonValue::Type::Bool && v->boolean));
    }

    std::optional<SmallFaces> ReadSmallFaces(JsonValue const* options)
    {
        JsonValue const* const v = options ? options->Find("small_faces") : nullptr;
        if (!v || v->type != JsonValue::Type::Object) return std::nullopt;
        double count = 0, first = 0, w = 0, h = 0;
        if (!Whole(v->Find("faces"), 0, kMostFaces, count) || !Whole(v->Find("first"), 0, count, first) || !Whole(v->Find("width"), 1, kMostSide, w) ||
            !Whole(v->Find("height"), 1, kMostSide, h))
            return std::nullopt;
        double crowd = 0; // (0.5.0 knew none)
        if (JsonValue const* const n = v->Find("crowd"); n && !Whole(n, 0, first, crowd)) return std::nullopt;
        SmallFaces out;
        JsonValue const* const from = v->Find("from"); // (0.5.0 did not write it)
        if (from && (from->type != JsonValue::Type::String || from->string != "upscale")) return std::nullopt;
        out.upscaled = from != nullptr;
        out.crowd = size_t(crowd);
        out.input = {uint32_t(w), uint32_t(h)};
        std::vector<HeadBox> heads;
        // As the finder's are: something of it in the photo, and small at any scale. A giant one would take minutes to lay back.
        auto const small = [&](HeadBox const& head) {
            return head.Width() > 0 && head.Height() > 0 && IsSmall(head, 1) && head.x1 > 0 && head.y1 > 0 && head.x0 < w && head.y0 < h;
        };
        if (!ReadQuarters(v->Find("quarters"), heads, small) || heads.size() != size_t(count)) return std::nullopt;
        out.soft.judged = true;
        if (JsonValue const* const soft = v->Find("soft"); soft && soft->type == JsonValue::Type::Object)
        {
            double rule = 0;
            std::vector<SoftHead> flagged;
            auto const fits = [&](HeadBox const& head) { return CanBeSoft(head, out.input); };
            if (Whole(soft->Find("rule"), kSoftRule, kSoftRule, rule) && ReadQuarters(soft->Find("quarters"), flagged, fits))
                out.soft.heads = std::move(flagged);
        }
        out.first = size_t(first);
        out.heads.assign(heads.begin(), heads.begin() + ptrdiff_t(out.first));
        out.windows = CoverHeads(out.heads, out.input, {.close = out.crowd});
        Settle(out, {heads.begin() + ptrdiff_t(out.first), heads.end()});
        out.searched = true;
        return out;
    }
}
