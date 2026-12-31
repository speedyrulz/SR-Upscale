#include "TouchUp.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <new>
#include <optional>

namespace srup_app
{
    namespace
    {
        constexpr int32_t kFarthest = 1 << 22; // of a point, in quarter pixels, and of a radius, in 1/64
        constexpr int32_t kMostColor = 12800;
        constexpr int16_t kMostLight = 10000;

        bool IsStroke(TouchTool t) { return t != TouchTool::Fill; }
        bool Known(TouchTool t) { return t >= TouchTool::Brush && t <= TouchTool::Redraw; }
        bool HasStrength(TouchTool t) { return t != TouchTool::Eraser && t != TouchTool::Redraw; }
        bool OnLayers(TouchTool t) { return t != TouchTool::Redraw; }

        TouchPoint Held(TouchPoint p) { return {std::clamp(p.x, -kFarthest, kFarthest), std::clamp(p.y, -kFarthest, kFarthest)}; }

        // Everything but the points and the map.
        void Hold(TouchAction& a)
        {
            TouchAction const d;
            a.a = HasColor(a.tool) ? std::clamp<int16_t>(a.a, -kMostColor, kMostColor) : d.a;
            a.b = HasColor(a.tool) ? std::clamp<int16_t>(a.b, -kMostColor, kMostColor) : d.b;
            a.light = HasColor(a.tool) && a.light >= 0 ? std::min<int16_t>(a.light, kMostLight) : d.light;
            a.strength = HasStrength(a.tool) ? std::min<uint8_t>(a.strength, 100) : d.strength;
            a.feather = IsStroke(a.tool) ? std::min<uint8_t>(a.feather, 100) : d.feather;
            a.radius = IsStroke(a.tool) ? std::clamp(a.radius, 1, kFarthest) : d.radius;
            a.area = IsStroke(a.tool) ? d.area : std::min<uint8_t>(a.area, 2);
            a.group = HasColor(a.tool) ? a.group : d.group;
            a.method = a.tool == TouchTool::Redraw && a.method >= RedrawMethod::Faithful && a.method <= RedrawMethod::Clear ? a.method : d.method;
        }

        // ---- bytes: whole numbers with 7 bits in each byte, the low ones first; signed ones with the sign in the lowest bit ----

        constexpr uint8_t kBytesVersion = 1;
        constexpr uint8_t kWithLight = 8; // beside the number of a tool that has a color: the lightness of that follows it

        void Put(std::vector<uint8_t>& out, uint64_t v)
        {
            for (; v >= 0x80; v >>= 7) out.push_back(static_cast<uint8_t>(v) | 0x80);
            out.push_back(static_cast<uint8_t>(v));
        }
        void PutSigned(std::vector<uint8_t>& out, int64_t v) { Put(out, v < 0 ? (static_cast<uint64_t>(-(v + 1)) << 1) | 1 : static_cast<uint64_t>(v) << 1); }

        void PutAction(std::vector<uint8_t>& out, TouchAction const& a)
        {
            bool const light = HasColor(a.tool) && a.light >= 0;
            out.push_back(static_cast<uint8_t>(static_cast<uint8_t>(a.tool) | (light ? kWithLight : 0)));
            if (HasColor(a.tool)) PutSigned(out, a.a), PutSigned(out, a.b);
            if (light) Put(out, static_cast<uint64_t>(a.light));
            if (HasStrength(a.tool)) out.push_back(a.strength);
            if (a.tool == TouchTool::Redraw) out.push_back(static_cast<uint8_t>(a.method));
            if (IsStroke(a.tool))
            {
                out.push_back(a.feather);
                Put(out, static_cast<uint64_t>(a.radius));
                Put(out, a.points->size());
            }
            else
            {
                out.push_back(a.area);
            }
            TouchPoint last;
            for (TouchPoint const p : *a.points)
            {
                PutSigned(out, int64_t{p.x} - last.x), PutSigned(out, int64_t{p.y} - last.y);
                last = p;
            }
            if (IsStroke(a.tool)) return;
            // The map in runs: the level in the upper 3 bits of a byte, the length less 1 in the others; with 31 there, what is more in a number.
            auto const& map = *a.map;
            for (size_t i = 0; i < map.size();)
            {
                size_t n = 1;
                while (i + n < map.size() && map[i + n] == map[i]) ++n;
                out.push_back(static_cast<uint8_t>(map[i] << 5 | std::min<size_t>(n - 1, 31)));
                if (n >= 32) Put(out, n - 32);
                i += n;
            }
        }

        class Reader
        {
        public:
            Reader(uint8_t const* p, size_t n) : m_p(p), m_end(p + n) {}
            size_t Left() const { return static_cast<size_t>(m_end - m_p); }
            bool Byte(uint8_t& v, uint8_t most)
            {
                if (m_p == m_end || *m_p > most) return false;
                v = *m_p++;
                return true;
            }
            bool Number(uint64_t& v, uint64_t most)
            {
                v = 0;
                for (int shift = 0; shift < 63; shift += 7)
                {
                    if (m_p == m_end) return false;
                    uint8_t const b = *m_p++;
                    v |= static_cast<uint64_t>(b & 0x7f) << shift;
                    if (!(b & 0x80)) return v <= most;
                }
                return false;
            }
            bool Signed(int64_t& v, int64_t most) // -most..most
            {
                uint64_t u = 0;
                if (!Number(u, static_cast<uint64_t>(most) * 2)) return false;
                v = u & 1 ? -static_cast<int64_t>(u >> 1) - 1 : static_cast<int64_t>(u >> 1);
                return true;
            }

        private:
            uint8_t const *m_p, *m_end;
        };

        TouchActionPtr ReadAction(Reader& in, std::vector<TouchActionPtr> const& before)
        {
            TouchAction a;
            uint8_t tool = 0;
            if (!in.Byte(tool, kWithLight | 6)) return nullptr;
            bool const light = (tool & kWithLight) != 0;
            tool &= ~kWithLight;
            if (tool == 0 || tool > 6) return nullptr;
            a.tool = static_cast<TouchTool>(tool);
            if (light && !HasColor(a.tool)) return nullptr;
            int64_t ca = 0, cb = 0;
            if (HasColor(a.tool) && (!in.Signed(ca, kMostColor) || !in.Signed(cb, kMostColor))) return nullptr;
            a.a = static_cast<int16_t>(ca), a.b = static_cast<int16_t>(cb);
            uint64_t l = 0;
            if (light && !in.Number(l, kMostLight)) return nullptr;
            if (light) a.light = static_cast<int16_t>(l);
            if (HasStrength(a.tool) && !in.Byte(a.strength, 100)) return nullptr;
            if (a.tool == TouchTool::Redraw)
            {
                uint8_t method = 0;
                if (!in.Byte(method, 4) || method == 0) return nullptr;
                a.method = static_cast<RedrawMethod>(method);
            }
            uint64_t radius = 0, count = 1;
            if (IsStroke(a.tool))
            {
                if (!in.Byte(a.feather, 100) || !in.Number(radius, kFarthest) || radius == 0) return nullptr;
                if (!in.Number(count, in.Left() / 2) || count == 0) return nullptr; // two bytes at least for each
                a.radius = static_cast<int32_t>(radius);
            }
            else if (!in.Byte(a.area, 2))
            {
                return nullptr;
            }
            auto points = std::make_shared<std::vector<TouchPoint>>();
            points->reserve(static_cast<size_t>(count));
            int64_t x = 0, y = 0;
            for (uint64_t i = 0; i < count; ++i)
            {
                int64_t dx = 0, dy = 0;
                if (!in.Signed(dx, int64_t{kFarthest} * 2) || !in.Signed(dy, int64_t{kFarthest} * 2)) return nullptr;
                x += dx, y += dy;
                if (std::abs(x) > kFarthest || std::abs(y) > kFarthest) return nullptr;
                points->push_back({static_cast<int32_t>(x), static_cast<int32_t>(y)});
            }
            a.points = std::move(points);
            if (!IsStroke(a.tool))
            {
                auto map = std::make_shared<FillMap>();
                for (size_t i = 0; i < map->size();)
                {
                    uint8_t b = 0;
                    uint64_t n = 0;
                    if (!in.Byte(b, 255)) return nullptr;
                    if ((b & 31) == 31 && !in.Number(n, map->size())) return nullptr;
                    n += (b & 31) + 1;
                    if (n > map->size() - i) return nullptr;
                    std::fill_n(map->begin() + static_cast<ptrdiff_t>(i), static_cast<size_t>(n), static_cast<uint8_t>(b >> 5));
                    i += static_cast<size_t>(n);
                }
                a.map = std::move(map);
            }
            a.group = GroupFor(before, a);
            return MakeAction(std::move(a));
        }

        uint64_t Hash(uint8_t const* p, size_t n) // FNV-1a
        {
            uint64_t h = 14695981039346656037ull;
            for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
            return h;
        }
        uint64_t Hash(std::vector<uint8_t> const& v) { return Hash(v.data(), v.size()); }

        bool Same(TouchActionPtr const& a, TouchActionPtr const& b) { return a == b || (a && b && a->hash == b->hash); }
    }

    TouchActionPtr MakeAction(TouchAction a)
    {
        if (!Known(a.tool) || !a.points || a.points->empty() || (!IsStroke(a.tool) && !a.map)) return nullptr;
        Hold(a);
        if (!IsStroke(a.tool) && a.points->size() > 1) a.points = std::make_shared<std::vector<TouchPoint> const>(1, a.points->front());
        if (std::any_of(a.points->begin(), a.points->end(), [](TouchPoint p) { return !(Held(p) == p); }))
        {
            auto held = std::make_shared<std::vector<TouchPoint>>(*a.points);
            for (TouchPoint& p : *held) p = Held(p);
            a.points = std::move(held);
        }
        if (IsStroke(a.tool))
        {
            a.map = nullptr;
        }
        else if (std::any_of(a.map->begin(), a.map->end(), [](uint8_t v) { return v > 7; }))
        {
            auto held = std::make_shared<FillMap>(*a.map);
            for (uint8_t& v : *held) v = std::min<uint8_t>(v, 7);
            a.map = std::move(held);
        }
        std::vector<uint8_t> bytes;
        PutAction(bytes, a);
        a.hash = Hash(bytes);
        a.bytes = static_cast<uint32_t>(bytes.size());
        return std::make_shared<TouchAction const>(std::move(a));
    }

    uint32_t GroupFor(std::vector<TouchActionPtr> const& before, TouchAction const& next)
    {
        if (!HasColor(next.tool)) return 0;
        auto const last = std::find_if(before.rbegin(), before.rend(), [](TouchActionPtr const& a) { return HasColor(a->tool); });
        if (last == before.rend()) return 1;
        TouchAction const& a = **last; // no other has a higher number
        return a.a == next.a && a.b == next.b && a.light == next.light ? a.group : a.group + 1;
    }

    bool TouchUp::Empty() const { return actions.empty() && tones == ToneSliders{}; }
    namespace
    {
        // The actions that are drawn on the photo's layers. An Eraser that has only strokes of Redraw before it takes away nothing there: the photo is
        // the same to all that asks for the layers. (With nothing at all before it, it counts: such a touch-up has had its key since before Redraw.)
        std::vector<TouchAction const*> LayerActions(std::vector<TouchActionPtr> const& actions)
        {
            std::vector<TouchAction const*> out;
            bool redraw = false;
            for (TouchActionPtr const& a : actions)
            {
                redraw = redraw || a->tool == TouchTool::Redraw;
                if (OnLayers(a->tool) && !(a->tool == TouchTool::Eraser && redraw && out.empty())) out.push_back(a.get());
            }
            return out;
        }
    }

    bool TouchUp::HasLayers() const { return !LayerActions(actions).empty(); }
    bool TouchUp::operator==(TouchUp const& o) const
    {
        return tones == o.tones && std::equal(actions.begin(), actions.end(), o.actions.begin(), o.actions.end(), Same);
    }

    TouchKey KeyOf(TouchUp const& t)
    {
        TouchKey k;
        ToneSliders const& s = t.tones;
        if (s.Before())
        {
            std::vector<uint8_t> b{s.autoLevels};
            for (int32_t const v : {s.brightness, s.contrast, s.highlights, s.shadows}) PutSigned(b, v);
            k.tones = std::max<uint64_t>(Hash(b), 1);
        }
        if (s.After())
        {
            std::vector<uint8_t> b;
            PutSigned(b, s.warmth), PutSigned(b, s.tint);
            if (s.Scales()) PutSigned(b, s.saturation), PutSigned(b, s.vibrance); // (a touch-up without them has the key it had before there were any)
            k.colors = std::max<uint64_t>(Hash(b), 1);
        }
        std::vector<uint8_t> local, redraw;
        auto const add = [](std::vector<uint8_t>& b, TouchAction const& a) {
            for (int i = 0; i < 64; i += 8) b.push_back(static_cast<uint8_t>(a.hash >> i));
        };
        for (TouchAction const* const a : LayerActions(t.actions)) add(local, *a);
        for (auto const& a : t.actions)
            if (a->tool == TouchTool::Redraw || (a->tool == TouchTool::Eraser && !redraw.empty())) add(redraw, *a); // the Eraser takes both away
        if (!local.empty()) k.local = std::max<uint64_t>(Hash(local), 1);
        if (!redraw.empty()) k.redraw = std::max<uint64_t>(Hash(redraw), 1);
        return k;
    }

    std::wstring TouchKey::Text() const
    {
        std::wstring s;
        auto const put = [&](uint64_t v) {
            if (!s.empty()) s += L'-';
            for (int i = 60; i >= 0; i -= 4) s += L"0123456789abcdef"[v >> i & 15];
        };
        put(tones), put(colors), put(local);
        if (redraw) put(redraw);
        return s;
    }

    namespace
    {
        struct Count
        {
            size_t fills = 0, points = 0, bytes = 0;
            bool Add(TouchAction const& a) // false: too many
            {
                points += a.points->size();
                fills += a.tool == TouchTool::Fill;
                bytes += a.bytes;
                return points <= kMostTouchPoints && fills <= kMostTouchFills && bytes <= kMostTouchBytes;
            }
        };
    }

    bool FitsRecord(std::vector<TouchActionPtr> const& actions)
    {
        Count count;
        return actions.size() <= kMostTouchActions && std::all_of(actions.begin(), actions.end(), [&](TouchActionPtr const& a) { return count.Add(*a); });
    }

    std::vector<uint8_t> ActionBytes(std::vector<TouchActionPtr> const& actions)
    {
        std::vector<uint8_t> out{kBytesVersion};
        Put(out, actions.size());
        for (auto const& a : actions) PutAction(out, *a);
        return out;
    }

    bool ReadActionBytes(uint8_t const* bytes, size_t count, std::vector<TouchActionPtr>& out)
    {
        Reader in(bytes, bytes ? count : 0);
        uint8_t version = 0;
        uint64_t n = 0;
        if (!in.Byte(version, kBytesVersion) || version != kBytesVersion || !in.Number(n, kMostTouchActions)) return false;
        std::vector<TouchActionPtr> actions;
        Count so_far;
        for (uint64_t i = 0; i < n; ++i)
        {
            TouchActionPtr a = ReadAction(in, actions);
            if (!a || !so_far.Add(*a)) return false;
            actions.push_back(std::move(a));
        }
        if (in.Left() != 0) return false;
        out = std::move(actions);
        return true;
    }

    // ---- drawing ----

    bool TouchPlace::operator==(TouchPlace const& o) const
    {
        return region.x == o.region.x && region.y == o.region.y && region.w == o.region.w && region.h == o.region.h && photo == o.photo && input == o.input;
    }

    namespace
    {
        constexpr float kNever = std::numeric_limits<float>::infinity();

        struct BlockData
        {
            std::vector<float> color, light; // empty: nothing there
            bool Empty() const { return color.empty() && light.empty(); }
            size_t Bytes() const { return (color.capacity() + light.capacity()) * sizeof(float); }
        };

        // The pixels x0 <= x < x1, y0 <= y < y1 of a block.
        struct Range
        {
            int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            bool Empty() const { return x0 >= x1 || y0 >= y1; }
            void Join(Range const& r)
            {
                if (r.Empty()) return;
                *this = Empty() ? r : Range{std::min(x0, r.x0), std::min(y0, r.y0), std::max(x1, r.x1), std::max(y1, r.y1)};
            }
        };

        // How a job's input lies on the photo, and its blocks.
        struct Lattice
        {
            TouchPlace place;
            double sx = 1, sy = 1; // the sides of a pixel of the input, in pixels of the photo
            int32_t w = 0, h = 0, columns = 0, rows = 0;

            Lattice() = default;
            explicit Lattice(TouchPlace const& p) : place(p)
            {
                if (!p.input.w || !p.input.h || !p.photo.w || !p.photo.h || !(p.region.w > 0) || !(p.region.h > 0)) return;
                w = static_cast<int32_t>(p.input.w), h = static_cast<int32_t>(p.input.h);
                sx = p.region.w / w, sy = p.region.h / h;
                columns = (w + kTouchBlock - 1) / kTouchBlock, rows = (h + kTouchBlock - 1) / kTouchBlock;
            }
            size_t Count() const { return static_cast<size_t>(columns) * rows; }
            PixelRect Block(size_t i) const
            {
                int32_t const x = static_cast<int32_t>(i % columns) * kTouchBlock, y = static_cast<int32_t>(i / columns) * kTouchBlock;
                return {x, y, std::min(kTouchBlock, w - x), std::min(kTouchBlock, h - y)};
            }
        };

        // From the smallest distance to the line of a stroke to its coverage: 1 up to `inner`, then a cosine down to 0 at `outer`.
        struct Edge
        {
            double outer = 0;
            float inner = 0, ramp = 1, outer2 = 0, inner2 = -1, most = 1;

            Edge() = default;
            Edge(TouchAction const& a, Lattice const& at)
            {
                double const r = a.radius / 64.0, soft = r * a.feather / 100.0, pixel = std::sqrt(at.sx * at.sy);
                double const width = std::max(soft, pixel); // a hard edge is one pixel wide, or it has stairs
                outer = r + (width - soft) / 2;
                double const in = outer - width;
                inner = static_cast<float>(in), ramp = static_cast<float>(width);
                outer2 = static_cast<float>(outer * outer), inner2 = in >= 0 ? static_cast<float>(in * in) : -1.0f;
                most = static_cast<float>(std::min(1.0, 2 * r / pixel)); // thinner than a pixel: paler, not wider
            }
            float operator()(float squared) const
            {
                if (squared >= outer2) return 0.0f;
                if (squared <= inner2) return most;
                float const u = std::clamp((std::sqrt(squared) - inner) / ramp, 0.0f, 1.0f);
                return most * (0.5f + 0.5f * std::cos(3.14159265f * u));
            }
        };

        // A piece of a stroke's line, relative to the outer corner of a block, in pixels of the photo.
        struct Piece
        {
            float x, y, dx, dy, by; // by: 1 / length squared, 0 for a point
            Range reach;            // the pixels it can touch
        };
        Piece PieceOf(TouchPoint a, TouchPoint b, double outer, Lattice const& at, PixelRect const& block)
        {
            double const ox = at.place.region.x + block.x * at.sx, oy = at.place.region.y + block.y * at.sy;
            double const ax = a.x / 4.0 - ox, ay = a.y / 4.0 - oy, bx = b.x / 4.0 - ox, by = b.y / 4.0 - oy;
            Piece p{static_cast<float>(ax), static_cast<float>(ay), static_cast<float>(bx - ax), static_cast<float>(by - ay), 0, {}};
            float const length = p.dx * p.dx + p.dy * p.dy;
            p.by = length > 0 ? 1.0f / length : 0.0f;
            auto const first = [](double v, int32_t n) { return static_cast<int32_t>(std::clamp(std::floor(v) - 1, 0.0, static_cast<double>(n))); };
            auto const last = [](double v, int32_t n) { return static_cast<int32_t>(std::clamp(std::ceil(v) + 1, 0.0, static_cast<double>(n))); };
            p.reach = {first((std::min(ax, bx) - outer) / at.sx, block.w), first((std::min(ay, by) - outer) / at.sy, block.h),
                       last((std::max(ax, bx) + outer) / at.sx, block.w), last((std::max(ay, by) + outer) / at.sy, block.h)};
            return p;
        }

        // Lowers the squared distances of a block to those from the piece. The smallest of the same numbers does not depend on their order, so
        // a stroke drawn point by point ends as one drawn at once.
        void Nearer(Piece const& p, float* squared, int32_t w, Lattice const& at)
        {
            // (locals, or the compiler does not work on several pixels at once)
            float const sx = static_cast<float>(at.sx), sy = static_cast<float>(at.sy), px = p.x, dx = p.dx, dy = p.dy, by = p.by;
            int32_t const x0 = p.reach.x0, n = p.reach.x1 - x0;
            for (int32_t y = p.reach.y0; y < p.reach.y1; ++y)
            {
                float* const d = squared + static_cast<size_t>(y) * w + x0;
                float const ey = (static_cast<float>(y) + 0.5f) * sy - p.y, along = ey * dy;
                for (int32_t i = 0; i < n; ++i)
                {
                    float const ex = (static_cast<float>(x0 + i) + 0.5f) * sx - px;
                    float t = (ex * dx + along) * by;
                    t = t > 0.0f ? t : 0.0f;
                    t = t < 1.0f ? t : 1.0f;
                    float const fx = ex - t * dx, fy = ey - t * dy, now = fx * fx + fy * fy;
                    d[i] = now < d[i] ? now : d[i];
                }
            }
        }

        // One action on the pixels of a block. own() gives the block, to be changed, and is asked for only when a pixel is covered. `without`:
        // the block without the action, or nullptr when that is the block itself. true when any pixel is covered. cover(x, y) gives 0..1.
        template <typename O, typename F>
        bool Lay(TouchAction const& a, BlockData const* without, O const& own, int32_t w, int32_t h, Range const& r, F const& cover)
        {
            float const strength = a.strength / 100.0f, ha = a.a / 100.0f, hb = a.b / 100.0f;
            size_t const n = static_cast<size_t>(w) * h;
            BlockData* mine = nullptr;
            for (int32_t y = r.y0; y < r.y1; ++y)
                for (int32_t x = r.x0; x < r.x1; ++x)
                {
                    float const c = cover(x, y);
                    if (!(c > 0)) continue;
                    if (!mine) mine = &own();
                    BlockData& to = *mine;
                    BlockData const& was = without ? *without : to;
                    size_t const i = static_cast<size_t>(y) * w + x;
                    if (HasColor(a.tool))
                    {
                        float const k = strength * c, rest = 1.0f - c; // it takes the place of what is there, also with less strength: nothing adds up
                        if (to.color.empty()) to.color.resize(n * 3);
                        float const old[3] = {was.color.empty() ? 0 : was.color[3 * i], was.color.empty() ? 0 : was.color[3 * i + 1],
                                              was.color.empty() ? 0 : was.color[3 * i + 2]};
                        to.color[3 * i] = rest * old[0] + k * ha;
                        to.color[3 * i + 1] = rest * old[1] + k * hb;
                        to.color[3 * i + 2] = rest * old[2] + k;
                    }
                    else if (a.tool == TouchTool::Eraser)
                    {
                        // (+ 0 makes 0 of -0 where nothing is left: a block may have been thrown away between two strokes, or not)
                        float const rest = 1.0f - c;
                        if (!was.color.empty())
                            for (size_t j = 3 * i; j < 3 * i + 3; ++j) to.color[j] = was.color[j] * rest + 0.0f;
                        if (!was.light.empty()) to.light[i] = was.light[i] * rest + 0.0f;
                    }
                    else
                    {
                        float const e = (a.tool == TouchTool::Dodge ? kTouchStops : -kTouchStops) * strength * c;
                        if (to.light.empty()) to.light.resize(n);
                        to.light[i] = std::clamp((was.light.empty() ? 0 : was.light[i]) + e, -kTouchStops, kTouchStops);
                    }
                }
            return mine != nullptr;
        }

        // An action made ready to be drawn at a place.
        struct Drawn
        {
            TouchAction const* action = nullptr;
            Edge edge;
            std::vector<float> soft; // of a fill: its map 0..1, softened, so that an edge has no stairs (see SharperEdge)

            void Prepare(TouchAction const& a, Lattice const& at)
            {
                action = &a;
                if (IsStroke(a.tool))
                {
                    edge = Edge(a, at);
                    return;
                }
                constexpr int32_t n = kFillSide;
                std::vector<float> across(a.map->size());
                soft.resize(a.map->size());
                for (int32_t y = 0; y < n; ++y)
                    for (int32_t x = 0; x < n; ++x)
                    {
                        uint8_t const* m = a.map->data() + static_cast<size_t>(y) * n;
                        across[static_cast<size_t>(y) * n + x] = (m[std::max(x - 1, 0)] + 6 * m[x] + m[std::min(x + 1, n - 1)]) / 56.0f;
                    }
                for (int32_t y = 0; y < n; ++y)
                {
                    float const *u = &across[static_cast<size_t>(std::max(y - 1, 0)) * n], *m = &across[static_cast<size_t>(y) * n],
                                *d = &across[static_cast<size_t>(std::min(y + 1, n - 1)) * n];
                    for (int32_t x = 0; x < n; ++x) soft[static_cast<size_t>(y) * n + x] = (u[x] + 6.0f * m[x] + d[x]) / 8.0f;
                }
            }
        };

        // The softened map between its cells has an edge of 1.4 cells, 45 pixels of a photo of 8000: this makes it 0.4 (from 10 to 90 %).
        float SharperEdge(float v)
        {
            float const u = std::clamp((v - 0.25f) / 0.5f, 0.0f, 1.0f);
            return u * u * (3.0f - 2.0f * u);
        }

        // Where the pixels of a block's row or column lie between the cells of a fill's map.
        struct Cells
        {
            std::vector<int32_t> i0;
            std::vector<float> f;
            Cells(double from, double step, double photo, int32_t first, int32_t n) : i0(n), f(n)
            {
                for (int32_t i = 0; i < n; ++i)
                {
                    double const at = std::clamp((from + (first + i + 0.5) * step) / photo * kFillSide - 0.5, 0.0, kFillSide - 1.0);
                    i0[i] = std::min(static_cast<int32_t>(at), kFillSide - 2);
                    f[i] = static_cast<float>(at - i0[i]);
                }
            }
        };

        // Whether the straight line from a to b comes into the rectangle.
        bool Crosses(double ax, double ay, double bx, double by, double x0, double y0, double x1, double y1)
        {
            double from = 0, to = 1;
            for (auto const& [p, d, lo, hi] : {std::array{ax, bx - ax, x0, x1}, std::array{ay, by - ay, y0, y1}})
            {
                if (d == 0)
                {
                    if (p < lo || p > hi) return false;
                    continue;
                }
                double const s = (lo - p) / d, e = (hi - p) / d;
                from = std::max(from, std::min(s, e)), to = std::min(to, std::max(s, e));
            }
            return from <= to;
        }

        // The blocks that a piece of a line can reach.
        template <typename F>
        void BlocksAlong(TouchPoint a, TouchPoint b, double outer, Lattice const& at, F const& fn)
        {
            if (!at.Count()) return;
            double const ax = (a.x / 4.0 - at.place.region.x) / at.sx, ay = (a.y / 4.0 - at.place.region.y) / at.sy; // in pixels of the input
            double const bx = (b.x / 4.0 - at.place.region.x) / at.sx, by = (b.y / 4.0 - at.place.region.y) / at.sy;
            double const rx = outer / at.sx, ry = outer / at.sy;
            auto const cell = [](double v, int32_t n) { return static_cast<int32_t>(std::clamp(std::floor(v / kTouchBlock), 0.0, n - 1.0)); };
            int32_t const x0 = cell(std::min(ax, bx) - rx, at.columns), x1 = cell(std::max(ax, bx) + rx, at.columns);
            int32_t const y0 = cell(std::min(ay, by) - ry, at.rows), y1 = cell(std::max(ay, by) + ry, at.rows);
            for (int32_t y = y0; y <= y1; ++y)
                for (int32_t x = x0; x <= x1; ++x)
                {
                    size_t const i = static_cast<size_t>(y) * at.columns + x;
                    PixelRect const r = at.Block(i);
                    if (Crosses(ax, ay, bx, by, r.x - rx, r.y - ry, r.x + r.w + rx, r.y + r.h + ry)) fn(i);
                }
        }

        // The blocks an action may touch, in rising order.
        std::vector<uint32_t> BlocksOf(Drawn const& d, Lattice const& at, StopAsked const& stop)
        {
            std::vector<uint8_t> hit(at.Count());
            if (IsStroke(d.action->tool))
            {
                auto const& p = *d.action->points;
                for (size_t i = 0; i < p.size(); ++i)
                {
                    if (i % 1024 == 1023 && Stopped(stop)) return {};
                    BlocksAlong(p[i ? i - 1 : 0], p[i], d.edge.outer, at, [&](size_t b) { hit[b] = 1; });
                }
            }
            else
            {
                std::fill(hit.begin(), hit.end(), uint8_t{1});
            }
            std::vector<uint32_t> out;
            for (size_t i = 0; i < hit.size(); ++i)
                if (hit[i]) out.push_back(static_cast<uint32_t>(i));
            return out;
        }

        // Draws the action into a block. false when it covers nothing there. own() gives the block, to be changed, and is not called when that
        // is clear beforehand. When it is told to stop, what it leaves is of no use.
        template <typename F>
        bool Draw(Drawn const& d, Lattice const& at, size_t index, F const& own, std::vector<float>& squared, StopAsked const& stop)
        {
            PixelRect const block = at.Block(index);
            TouchAction const& a = *d.action;
            if (IsStroke(a.tool))
            {
                auto const& p = *a.points;
                Range all;
                squared.assign(static_cast<size_t>(block.w) * block.h, kNever);
                for (size_t i = 0; i < p.size(); ++i) // the first point alone, and then from each to the next: as it is drawn by hand
                {
                    if (i % 64 == 63 && Stopped(stop)) return false;
                    Piece const piece = PieceOf(p[i ? i - 1 : 0], p[i], d.edge.outer, at, block);
                    if (piece.reach.Empty()) continue;
                    Nearer(piece, squared.data(), block.w, at);
                    all.Join(piece.reach);
                }
                if (all.Empty()) return false;
                return Lay(a, nullptr, own, block.w, block.h, all, [&](int32_t x, int32_t y) { return d.edge(squared[static_cast<size_t>(y) * block.w + x]); });
            }
            Cells const across(at.place.region.x, at.sx, at.place.photo.w, block.x, block.w), down(at.place.region.y, at.sy, at.place.photo.h, block.y, block.h);
            bool any = false; // of the cells that the block sees
            for (int32_t y = down.i0.front(); y <= down.i0.back() + 1 && !any; ++y)
                for (int32_t x = across.i0.front(); x <= across.i0.back() + 1 && !any; ++x) any = SharperEdge(d.soft[static_cast<size_t>(y) * kFillSide + x]) > 0;
            if (!any) return false;
            return Lay(a, nullptr, own, block.w, block.h, {0, 0, block.w, block.h}, [&](int32_t x, int32_t y) {
                float const* u = &d.soft[static_cast<size_t>(down.i0[y]) * kFillSide + across.i0[x]];
                float const* v = u + kFillSide;
                float const f = across.f[x], top = u[0] + f * (u[1] - u[0]), low = v[0] + f * (v[1] - v[0]);
                return SharperEdge(top + down.f[y] * (low - top));
            });
        }
    }

    // The blocks, nullptr where nothing is.
    struct TouchDrawn::Data
    {
        Lattice at;
        std::vector<std::shared_ptr<BlockData>> blocks;

        std::vector<Block> In(PixelRect const& in) const;
        bool Hints() const;
        bool Weights(ImagePlace const& place, int32_t w, int32_t h, float* out) const;
        size_t Memory() const;
    };

    struct TouchLayers::State : TouchDrawn::Data
    {
        std::shared_ptr<TouchDrawn::Data const> base; // below the first action, or none
        std::shared_ptr<BlockData> Bottom(size_t i) const { return base && base->at.place == at.place ? base->blocks[i] : nullptr; }

        // The block, to be changed: a copy if someone else has it too. Only this one hands blocks out, so nobody can come to have one that it
        // has alone; the fence is for what a thread that has just let go of it had read.
        BlockData& Own(size_t i)
        {
            std::shared_ptr<BlockData>& b = blocks[i];
            if (!b)
                b = std::make_shared<BlockData>();
            else if (b.use_count() > 1)
                b = std::make_shared<BlockData>(*b);
            else
                std::atomic_thread_fence(std::memory_order_acquire);
            return *b;
        }
        // Throws away a layer of the block with nothing in it.
        void Tidy(size_t i)
        {
            if (!blocks[i]) return;
            auto const none = [](std::vector<float> const& v) { return std::all_of(v.begin(), v.end(), [](float x) { return x == 0.0f; }); };
            bool const color = none(blocks[i]->color), light = none(blocks[i]->light); // (true of one that is not there)
            if (color && light)
                blocks[i] = nullptr;
            else if (color && !blocks[i]->color.empty())
                std::vector<float>().swap(Own(i).color);
            else if (light && !blocks[i]->light.empty())
                std::vector<float>().swap(Own(i).light);
        }

        struct Done
        {
            TouchActionPtr action;
            std::vector<uint32_t> blocks; // in which it covers something, in rising order
        };
        std::vector<Done> done;
        bool lost = false; // the last change did not come to its end: what the blocks were is not known

        struct Before
        {
            std::shared_ptr<BlockData> data; // the block without the stroke, or none
            std::vector<float> squared;      // its distances so far
            bool covered = false;
        };
        struct Stroke
        {
            TouchAction style;
            Edge edge;
            std::vector<TouchPoint> points;
            std::optional<TouchPoint> skipped; // the last one, when it was left out
            std::map<size_t, Before> before;
        };
        std::optional<Stroke> stroke;

        PixelRect Add(TouchPoint p)
        {
            Stroke& s = *stroke;
            bool const lostBefore = std::exchange(lost, true); // (until this has come to its end)
            TouchPoint const last = s.points.empty() ? p : s.points.back();
            s.points.push_back(p);
            s.skipped.reset();
            if (!OnLayers(s.style.tool))
            {
                lost = lostBefore;
                return {};
            }
            Range all; // in the input
            BlocksAlong(last, p, s.edge.outer, at, [&](size_t i) {
                PixelRect const block = at.Block(i);
                Piece const piece = PieceOf(last, p, s.edge.outer, at, block);
                if (piece.reach.Empty()) return;
                auto it = s.before.find(i);
                if (it == s.before.end())
                    it = s.before.emplace(i, Before{blocks[i], std::vector<float>(static_cast<size_t>(block.w) * block.h, kNever)}).first;
                Before& b = it->second;
                Nearer(piece, b.squared.data(), block.w, at);
                static BlockData const nothing;
                if (!Lay(s.style, b.data ? b.data.get() : &nothing, [&]() -> BlockData& { return Own(i); }, block.w, block.h, piece.reach,
                         [&](int32_t x, int32_t y) { return s.edge(b.squared[static_cast<size_t>(y) * block.w + x]); }))
                    return;
                b.covered = true;
                all.Join({block.x + piece.reach.x0, block.y + piece.reach.y0, block.x + piece.reach.x1, block.y + piece.reach.y1});
            });
            lost = lostBefore;
            return {all.x0, all.y0, all.x1 - all.x0, all.y1 - all.y0};
        }
    };

    TouchLayers::TouchLayers() : m_state(std::make_unique<State>()) {}
    TouchLayers::~TouchLayers() = default;
    TouchLayers::TouchLayers(TouchLayers&&) noexcept = default;
    TouchLayers& TouchLayers::operator=(TouchLayers&&) noexcept = default;

    std::vector<PixelRect> TouchLayers::Set(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        State& s = *m_state;
        std::vector<uint8_t> changed;
        bool const moved = !(s.at.place == place), lost = std::exchange(s.lost, true); // (until this has come to its end)
        if (moved || lost)
        {
            Lattice const at(place);
            std::vector<std::shared_ptr<BlockData>> blocks(at.Count()); // (from here on nothing fails: the blocks always fit the place)
            s.stroke.reset();
            s.done.clear();
            s.at = at;
            s.blocks.swap(blocks);
            for (size_t i = 0; i < s.blocks.size(); ++i) s.blocks[i] = s.Bottom(i);
        }
        changed.resize(s.at.Count());
        if (moved || lost)
            for (size_t i = 0; i < changed.size(); ++i) changed[i] = s.blocks[i] != nullptr;
        if (s.stroke)
        {
            for (auto& [i, b] : s.stroke->before)
            {
                changed[i] = b.covered;
                s.blocks[i] = std::move(b.data);
            }
            s.stroke.reset();
        }

        size_t keep = 0;
        while (keep < s.done.size() && keep < actions.size() && Same(s.done[keep].action, actions[keep])) ++keep;
        std::vector<uint8_t> anew(s.at.Count()); // the blocks that an action was in which is no longer there
        for (size_t k = keep; k < s.done.size(); ++k)
            for (uint32_t const i : s.done[k].blocks) anew[i] = changed[i] = 1;
        s.done.resize(keep);

        // What is to be drawn: in those blocks everything, in the others the new actions.
        std::vector<Drawn> drawn(actions.size());
        std::vector<std::vector<uint32_t>> in(actions.size()); // the blocks each may touch, of those it is to be drawn in
        ForEach<char>(actions.size(), [&](size_t k, char&) {
            if (k < keep)
                std::copy_if(s.done[k].blocks.begin(), s.done[k].blocks.end(), std::back_inserter(in[k]), [&](uint32_t i) { return anew[i] != 0; });
            if ((k < keep && in[k].empty()) || !OnLayers(actions[k]->tool)) return;
            drawn[k].Prepare(*actions[k], s.at);
            if (k >= keep) in[k] = BlocksOf(drawn[k], s.at, stop);
        }, stop);
        if (Stopped(stop)) return {};
        std::vector<std::vector<uint32_t>> of(s.at.Count()); // the actions of each block, in their order
        for (size_t k = 0; k < actions.size(); ++k)
            for (uint32_t const i : in[k]) of[i].push_back(static_cast<uint32_t>(k));
        std::vector<uint32_t> work;
        for (size_t i = 0; i < of.size(); ++i)
            if (anew[i] || !of[i].empty()) work.push_back(static_cast<uint32_t>(i));
        std::vector<std::vector<uint32_t>> covers(work.size()); // of the new actions, by block
        ForEach<std::vector<float>>(work.size(), [&](size_t j, std::vector<float>& squared) {
            uint32_t const i = work[j];
            if (anew[i]) s.blocks[i] = s.Bottom(i);
            bool any = false;
            for (uint32_t const k : of[i])
            {
                if (Stopped(stop)) return;
                if (!Draw(drawn[k], s.at, i, [&]() -> BlockData& { return s.Own(i); }, squared, stop)) continue;
                any = true;
                if (k >= keep) covers[j].push_back(k);
            }
            if (any || (s.blocks[i] && s.blocks[i]->Empty())) s.Tidy(i);
        }, stop);
        if (Stopped(stop)) return {}; // (`lost` stays)
        s.done.reserve(actions.size());
        for (size_t k = keep; k < actions.size(); ++k) s.done.push_back({actions[k], {}});
        for (size_t j = 0; j < work.size(); ++j)
            for (uint32_t const k : covers[j]) s.done[k].blocks.push_back(work[j]), changed[work[j]] = 1;

        std::vector<PixelRect> out;
        if (lost && s.at.Count()) out.push_back({0, 0, s.at.w, s.at.h});
        for (size_t i = 0; !lost && i < changed.size(); ++i)
            if (changed[i]) out.push_back(s.at.Block(i));
        s.lost = false;
        return out;
    }

    void TouchLayers::Over(TouchDrawn const& base)
    {
        if (m_state->base == base.m_data) return;
        m_state->base = base.m_data;
        m_state->lost = true;
    }

    void TouchLayers::Begin(TouchAction const& style)
    {
        bool const lostBefore = std::exchange(m_state->lost, true); // (until this has come to its end)
        Drop();
        if (Known(style.tool) && IsStroke(style.tool))
        {
            State::Stroke s;
            s.style = style;
            s.style.points = nullptr, s.style.map = nullptr;
            Hold(s.style);
            s.edge = Edge(s.style, m_state->at);
            m_state->stroke = std::move(s);
        }
        m_state->lost = lostBefore;
    }

    PixelRect TouchLayers::Extend(TouchPoint p)
    {
        State& s = *m_state;
        if (!s.stroke) return {};
        p = Held(p);
        if (!s.stroke->points.empty())
        {
            TouchPoint const last = s.stroke->points.back();
            double const least = std::max(0.5, s.stroke->style.radius / 64.0 / 16), dx = (p.x - last.x) / 4.0, dy = (p.y - last.y) / 4.0;
            if (dx * dx + dy * dy < least * least)
            {
                s.stroke->skipped = p;
                return {};
            }
        }
        return s.Add(p);
    }

    TouchActionPtr TouchLayers::End(PixelRect* changed)
    {
        State& s = *m_state;
        if (changed) *changed = {};
        if (!s.stroke) return nullptr;
        bool const lostBefore = std::exchange(s.lost, true); // (until this has come to its end)
        if (s.stroke->skipped && !(*s.stroke->skipped == s.stroke->points.back()))
        {
            PixelRect const r = s.Add(TouchPoint{*s.stroke->skipped});
            if (changed) *changed = r;
        }
        TouchAction a = s.stroke->style;
        a.points = std::make_shared<std::vector<TouchPoint> const>(s.stroke->points);
        TouchActionPtr action = MakeAction(std::move(a));
        if (action)
        {
            State::Done done{action, {}};
            for (auto const& [i, b] : s.stroke->before)
                if (b.covered) done.blocks.push_back(static_cast<uint32_t>(i));
            s.done.push_back(std::move(done));
        }
        s.stroke.reset(); // (before Tidy: the stroke counts on the layers of its blocks)
        try
        {
            if (action)
                for (uint32_t const i : s.done.back().blocks) s.Tidy(i);
            s.lost = lostBefore;
        }
        catch (std::bad_alloc const&) // the action is good all the same, and the next Set draws the blocks anew
        {
        }
        return action;
    }

    std::vector<PixelRect> TouchLayers::Drop()
    {
        State& s = *m_state;
        std::vector<PixelRect> out;
        if (!s.stroke) return out;
        bool const lostBefore = std::exchange(s.lost, true);
        out.reserve(s.stroke->before.size()); // (nothing below fails)
        for (auto& [i, b] : s.stroke->before)
        {
            if (b.covered) out.push_back(s.at.Block(i));
            s.blocks[i] = std::move(b.data);
        }
        s.stroke.reset();
        s.lost = lostBefore;
        return out;
    }

    bool TouchLayers::Drawing() const { return m_state->stroke.has_value(); }

    TouchDrawn TouchLayers::Now() const { return TouchDrawn(std::make_shared<TouchDrawn::Data const>(static_cast<TouchDrawn::Data const&>(*m_state))); }

    // ---- reading the layers ----

    namespace
    {
        // Which pixels of n, and with which shares, give each of `count` pixels from `first` on of a picture of `full` pixels that shows the
        // same: the two around it, or in a smaller picture all that it covers.
        struct Taps
        {
            int32_t each = 2;           // for one pixel at the most
            std::vector<int32_t> from;  // the first
            std::vector<float> share;   // `each` for every pixel, 0 for those it does not have
            Taps(int32_t first, int32_t count, int32_t full, int32_t n) : from(count)
            {
                if (n > full) each = (n - 1) / full + 2;
                each = std::min(each, n);
                share.resize(static_cast<size_t>(count) * each);
                for (int32_t i = 0; i < count; ++i)
                {
                    float* const to = &share[static_cast<size_t>(i) * each];
                    int64_t const at = std::clamp(int64_t{first} + i, int64_t{0}, int64_t{full} - 1);
                    if (n > full)
                    {
                        // (in whole numbers, a pixel of the input being `full` long: a pixel that is only touched must not get a tiny share)
                        int64_t const lo = at * n, hi = lo + n;
                        from[i] = static_cast<int32_t>(std::min<int64_t>(lo / full, n - each));
                        for (int32_t k = 0; k < each; ++k)
                        {
                            int64_t const p = int64_t{from[i]} + k;
                            to[k] = static_cast<float>(static_cast<double>(std::max<int64_t>(0, std::min(hi, (p + 1) * full) - std::max(lo, p * full))) / n);
                        }
                    }
                    else
                    {
                        double const x = std::clamp((at + 0.5) * n / full - 0.5, 0.0, n - 1.0);
                        from[i] = std::min(static_cast<int32_t>(x), n - each);
                        float const f = static_cast<float>(x - from[i]);
                        to[0] = 1.0f - f;
                        if (each > 1) to[1] = f;
                    }
                }
            }
        };
    }

    std::vector<TouchDrawn::Block> TouchDrawn::Data::In(PixelRect const& in) const
    {
        std::vector<Block> out;
        for (size_t i = 0; i < blocks.size(); ++i)
        {
            if (!blocks[i] || blocks[i]->Empty()) continue;
            BlockData const& b = *blocks[i];
            PixelRect const r = at.Block(i);
            if (r.x >= int64_t{in.x} + in.w || r.y >= int64_t{in.y} + in.h || r.x + r.w <= in.x || r.y + r.h <= in.y) continue;
            out.push_back({r, b.color.empty() ? nullptr : b.color.data(), b.light.empty() ? nullptr : b.light.data()});
        }
        return out;
    }

    bool TouchDrawn::Data::Hints() const
    {
        return std::any_of(blocks.begin(), blocks.end(), [](auto const& b) { return b && !b->color.empty(); });
    }

    namespace
    {
        // Values of the input's pixels that are kept in blocks, 0 where none is, at the pixels of a picture of another size that shows the
        // same. `blocks`: where they are; row(i, y, x0, n, to): of the i-th, n values from the input's pixel x0, y on. false when all are 0.
        template <typename F>
        bool Sample(PixelSize input, std::vector<PixelRect> const& blocks, F const& row, ImagePlace const& place, int32_t w, int32_t h, float* out)
        {
            if (w <= 0 || h <= 0) return false;
            std::fill_n(out, static_cast<size_t>(w) * h, 0.0f);
            if (!input.w || !input.h || blocks.empty()) return false;
            Taps const across(place.x, w, place.fullWidth ? place.fullWidth : w, static_cast<int32_t>(input.w)),
                down(place.y, h, place.fullHeight ? place.fullHeight : h, static_cast<int32_t>(input.h));
            PixelRect const seen{across.from.front(), down.from.front(), across.from.back() + across.each - across.from.front(), down.from.back() + down.each - down.from.front()};
            std::vector<size_t> hit;
            for (size_t i = 0; i < blocks.size(); ++i)
                if (PixelRect const& r = blocks[i]; r.x < seen.x + seen.w && r.y < seen.y + seen.h && r.x + r.w > seen.x && r.y + r.h > seen.y) hit.push_back(i);
            if (hit.empty()) return false;

            struct Lines // rows of the input, brought to the width of the picture
            {
                std::vector<float> row, lines;
                std::vector<int32_t> held;
            };
            std::atomic<bool> any{false};
            constexpr int32_t kBand = 64;
            ForEach<Lines>(static_cast<size_t>((h + kBand - 1) / kBand), [&](size_t band, Lines& l) {
                l.row.resize(seen.w), l.lines.resize(static_cast<size_t>(w) * down.each), l.held.assign(down.each, -1);
                auto const line = [&](int32_t y) {
                    size_t const slot = static_cast<size_t>(y % down.each);
                    float* const to = &l.lines[slot * w];
                    if (std::exchange(l.held[slot], y) == y) return to;
                    std::fill(l.row.begin(), l.row.end(), 0.0f);
                    bool some = false;
                    for (size_t const i : hit)
                    {
                        PixelRect const& r = blocks[i];
                        if (y < r.y || y >= r.y + r.h) continue;
                        some = true;
                        int32_t const x0 = std::max(seen.x, r.x), x1 = std::min(seen.x + seen.w, r.x + r.w);
                        row(i, y, x0, x1 - x0, &l.row[x0 - seen.x]);
                    }
                    std::fill_n(to, w, 0.0f);
                    for (int32_t x = 0; some && x < w; ++x)
                    {
                        float const *from = &l.row[across.from[x] - seen.x], *share = &across.share[static_cast<size_t>(x) * across.each];
                        for (int32_t k = 0; k < across.each; ++k) to[x] += share[k] * from[k];
                    }
                    return to;
                };
                bool found = false;
                for (int32_t y = static_cast<int32_t>(band) * kBand; y < std::min(h, static_cast<int32_t>(band + 1) * kBand); ++y)
                {
                    float* const to = out + static_cast<size_t>(y) * w;
                    for (int32_t k = 0; k < down.each; ++k)
                    {
                        float const share = down.share[static_cast<size_t>(y) * down.each + k];
                        if (share == 0) continue;
                        float const* const from = line(down.from[y] + k);
                        for (int32_t x = 0; x < w; ++x) to[x] += share * from[x];
                    }
                    for (int32_t x = 0; x < w; ++x) found |= to[x] != 0;
                }
                if (found) any = true;
            });
            return any;
        }
    }

    bool TouchDrawn::Data::Weights(ImagePlace const& place, int32_t w, int32_t h, float* out) const
    {
        std::vector<Block> hints = In({0, 0, at.w, at.h});
        std::erase_if(hints, [](Block const& b) { return !b.color; });
        std::vector<PixelRect> where;
        for (Block const& b : hints) where.push_back(b.at);
        bool const any = Sample(at.place.input, where, [&](size_t i, int32_t y, int32_t x0, int32_t n, float* to) {
            PixelRect const& r = hints[i].at;
            float const* c = hints[i].color + (static_cast<size_t>(y - r.y) * r.w + (x0 - r.x)) * 3 + 2;
            for (int32_t x = 0; x < n; ++x) to[x] = c[3 * static_cast<size_t>(x)];
        }, place, w, h, out);
        if (any)
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) out[i] = std::min(out[i], 1.0f);
        return any;
    }

    // ---- what the steps after the upscale need of the hints ----

    namespace
    {
        constexpr float kWeightSteps = 65535, kKeptSteps = 16000; // to 1
    }

    TouchHints::TouchHints(PixelSize input, std::vector<Block> blocks) : m_input(input), m_blocks(std::move(blocks))
    {
        for (Block const& b : m_blocks) m_where.push_back(b.at);
    }

    TouchHints::Block TouchHints::Pack(PixelRect const& at, float const* color, float const* kept)
    {
        size_t const n = static_cast<size_t>(at.w) * at.h;
        Block b;
        b.at = at;
        b.weight.resize(n);
        for (size_t i = 0; i < n; ++i) // (never 0 where there is a little)
            if (float const w = color[3 * i + 2]; w > 0) b.weight[i] = static_cast<uint16_t>(std::max(1.0f, std::min(w, 1.0f) * kWeightSteps + 0.5f));
        if (!kept) return b;
        b.kept.resize(n);
        for (size_t i = 0; i < n; ++i) b.kept[i] = static_cast<int16_t>(std::lround(std::clamp(kept[i], -1.0f, 2.0f) * kKeptSteps));
        return b;
    }

    bool TouchHints::Weights(ImagePlace const& place, int32_t w, int32_t h, float* out) const
    {
        return Sample(m_input, m_where, [&](size_t i, int32_t y, int32_t x0, int32_t n, float* to) {
            Block const& b = m_blocks[i];
            uint16_t const* v = &b.weight[static_cast<size_t>(y - b.at.y) * b.at.w + (x0 - b.at.x)];
            for (int32_t x = 0; x < n; ++x) to[x] = v[x] / kWeightSteps;
        }, place, w, h, out);
    }

    bool TouchHints::Kept(ImagePlace const& place, int32_t w, int32_t h, float* out) const
    {
        return Sample(m_input, m_where, [&](size_t i, int32_t y, int32_t x0, int32_t n, float* to) {
            Block const& b = m_blocks[i];
            if (b.kept.empty()) return; // (0)
            int16_t const* v = &b.kept[static_cast<size_t>(y - b.at.y) * b.at.w + (x0 - b.at.x)];
            for (int32_t x = 0; x < n; ++x) to[x] = v[x] / kKeptSteps;
        }, place, w, h, out);
    }

    size_t TouchHints::Bytes() const
    {
        size_t n = 0;
        for (Block const& b : m_blocks) n += b.weight.capacity() * 2 + b.kept.capacity() * 2;
        return n;
    }

    std::vector<PixelRect> HintsApart(TouchHints const* a, TouchHints const* b)
    {
        std::vector<PixelRect> apart;
        bool const comparable = a && b && a->Input().w == b->Input().w && a->Input().h == b->Input().h;
        auto const add = [&](TouchHints const* of, TouchHints const* other) {
            if (!of) return;
            for (TouchHints::Block const& one : of->Blocks())
                if (!comparable || std::none_of(other->Blocks().begin(), other->Blocks().end(), [&](TouchHints::Block const& o) {
                        return o.at == one.at && o.weight == one.weight && o.kept == one.kept;
                    }))
                    apart.push_back(one.at);
        };
        add(a, b);
        add(b, a);
        return apart;
    }

    size_t TouchDrawn::Data::Memory() const
    {
        size_t n = 0;
        for (auto const& b : blocks) n += b ? b->Bytes() : 0;
        return n;
    }

    TouchDrawn::TouchDrawn() : m_data(std::make_shared<Data const>()) {}
    TouchDrawn::TouchDrawn(std::shared_ptr<Data const> data) : m_data(std::move(data)) {}
    TouchPlace const& TouchDrawn::Place() const { return m_data->at.place; }
    std::vector<TouchDrawn::Block> TouchDrawn::Blocks(PixelRect const& in) const { return m_data->In(in); }
    std::vector<TouchDrawn::Block> TouchDrawn::Blocks() const { return m_data->In({0, 0, m_data->at.w, m_data->at.h}); }
    bool TouchDrawn::HasHints() const { return m_data->Hints(); }

    bool TouchDrawn::SameLight(TouchDrawn const& o) const
    {
        if (m_data == o.m_data) return true;
        if (!(Place() == o.Place())) return false;
        static std::vector<float> const none;
        auto const dark = [](std::vector<float> const& v) { return std::all_of(v.begin(), v.end(), [](float e) { return e == 0; }); };
        for (size_t i = 0; i < m_data->blocks.size(); ++i)
        {
            auto const &a = m_data->blocks[i], &b = o.m_data->blocks[i];
            if (a == b) continue;
            auto const &p = a ? a->light : none, &q = b ? b->light : none;
            if (p != q && !(p.size() != q.size() && dark(p) && dark(q))) return false;
        }
        return true;
    }

    namespace
    {
        // Planes made smaller: each pixel is the mean of what it covers.
        std::vector<float> Shrunk(std::vector<float> const& planes, int32_t w, int32_t h, int32_t tw, int32_t th)
        {
            struct Part { int32_t from; std::vector<float> share; };
            auto const parts = [](int32_t from, int32_t to) {
                std::vector<Part> all(to);
                double const k = static_cast<double>(from) / to;
                for (int32_t i = 0; i < to; ++i)
                {
                    double const lo = i * k, hi = std::min((i + 1) * k, static_cast<double>(from));
                    all[i].from = static_cast<int32_t>(lo);
                    for (int32_t j = all[i].from; j < from && j < hi; ++j)
                        all[i].share.push_back(static_cast<float>((std::min(hi, j + 1.0) - std::max(lo, static_cast<double>(j))) / (hi - lo)));
                }
                return all;
            };
            std::vector<Part> const across = parts(w, tw), down = parts(h, th);
            std::vector<float> out(static_cast<size_t>(tw) * th * 3);
            ForEach<char>(static_cast<size_t>(th) * 3, [&](size_t k, char&) {
                size_t const c = k / th, y = k % th;
                std::vector<float> row(w);
                for (size_t j = 0; j < down[y].share.size(); ++j)
                {
                    float const* const from = planes.data() + (c * h + down[y].from + j) * w;
                    for (int32_t x = 0; x < w; ++x) row[x] += down[y].share[j] * from[x];
                }
                float* const to = out.data() + (c * th + y) * tw;
                for (int32_t x = 0; x < tw; ++x)
                    for (size_t j = 0; j < across[x].share.size(); ++j) to[x] += across[x].share[j] * row[across[x].from + j];
            });
            return out;
        }
    }

    TouchDrawn TouchDrawn::Colored(TouchDrawn const& drawn, int32_t w, int32_t h, std::vector<float> const& planes)
    {
        auto const& to = drawn.m_data->at; // the size of the input
        if (w > 0 && h > 0 && to.w > 0 && to.h > 0 && planes.size() >= static_cast<size_t>(w) * h * 3 && (w > 2 * to.w || h > 2 * to.h))
        {
            // From more than two pixels to one, going over between neighbors would leave some out.
            int32_t const tw = w > 2 * to.w ? to.w : w, th = h > 2 * to.h ? to.h : h;
            return Colored(drawn, tw, th, Shrunk(planes, w, h, tw, th));
        }
        auto data = std::make_shared<Data>();
        data->at = drawn.m_data->at;
        data->blocks.resize(data->at.Count());
        size_t const n = static_cast<size_t>(w) * h;
        if (w < 1 || h < 1 || planes.size() < n * 3) return TouchDrawn(std::move(data));
        // Where the pixels of the input lie between those of the planes.
        struct Across
        {
            std::vector<int32_t> i0, i1;
            std::vector<float> f;
            Across(int32_t to, int32_t from) : i0(to), i1(to), f(to)
            {
                for (int32_t i = 0; i < to; ++i)
                {
                    double const v = std::clamp((i + 0.5) * from / to - 0.5, 0.0, from - 1.0);
                    i0[i] = static_cast<int32_t>(v), i1[i] = std::min(i0[i] + 1, from - 1), f[i] = static_cast<float>(v - i0[i]);
                }
            }
        };
        Across const x(data->at.w, w), y(data->at.h, h);
        ForEach<char>(data->blocks.size(), [&](size_t i, char&) {
            PixelRect const r = data->at.Block(i);
            auto const& was = drawn.m_data->blocks[i];
            auto block = std::make_shared<BlockData>();
            if (was) block->light = was->light;
            for (int32_t v = 0; v < r.h; ++v)
            {
                float const* const top = planes.data() + static_cast<size_t>(y.i0[r.y + v]) * w;
                float const* const low = planes.data() + static_cast<size_t>(y.i1[r.y + v]) * w;
                float const down = y.f[r.y + v];
                for (int32_t u = 0; u < r.w; ++u)
                {
                    int32_t const p = x.i0[r.x + u], q = x.i1[r.x + u];
                    float const across = x.f[r.x + u];
                    auto const at = [&](size_t c) {
                        float const *t = top + c * n, *l = low + c * n;
                        float const a = t[p] + across * (t[q] - t[p]), b = l[p] + across * (l[q] - l[p]);
                        return a + down * (b - a);
                    };
                    float const weight = at(2);
                    if (!(weight > 0)) continue;
                    if (block->color.empty()) block->color.resize(static_cast<size_t>(r.w) * r.h * 3);
                    float* const to = &block->color[(static_cast<size_t>(v) * r.w + u) * 3];
                    to[0] = at(0), to[1] = at(1), to[2] = std::min(weight, 1.0f);
                }
            }
            if (!block->Empty()) data->blocks[i] = std::move(block);
        });
        return TouchDrawn(std::move(data));
    }
    bool TouchDrawn::HintWeights(ImagePlace const& place, int32_t w, int32_t h, float* out) const { return m_data->Weights(place, w, h, out); }
    size_t TouchDrawn::Bytes() const { return m_data->Memory(); }

    std::vector<TouchLayers::Block> TouchLayers::Blocks(PixelRect const& in) const { return m_state->In(in); }
    std::vector<TouchLayers::Block> TouchLayers::Blocks() const { return m_state->In({0, 0, m_state->at.w, m_state->at.h}); }
    bool TouchLayers::HasHints() const { return m_state->Hints(); }
    bool TouchLayers::HintWeights(ImagePlace const& place, int32_t w, int32_t h, float* out) const { return m_state->Weights(place, w, h, out); }
    size_t TouchLayers::Bytes() const
    {
        size_t n = m_state->Memory();
        if (m_state->stroke)
            for (auto const& [i, b] : m_state->stroke->before) n += (b.data ? b.data->Bytes() : 0) + b.squared.capacity() * sizeof(float);
        return n;
    }
}
