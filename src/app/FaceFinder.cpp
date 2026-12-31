#include "FaceFinder.h"

#include "FaceLanes.h"
#include "Restore.h" // ParseJson
#include "Team.h"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>

namespace srup_app
{
    namespace
    {
        FaceLanes const& Lanes(bool plain)
        {
            static bool const can = [] {
#ifdef _WIN32
                int id[4] = {};
                __cpuid(id, 1);
                return IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0 && (id[2] & (1 << 12)) != 0; // FMA is a bit of its own
#else
                return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
            }();
            return can && !plain ? kFaceLanes8 : kFaceLanes4;
        }
        constexpr int kSizes[3] = {8, 16, 32};     // of the cells that answer
        constexpr int kAnswer = 16, kNumbers = 6;  // channels of an answer, and those that say something
    }

    std::shared_ptr<FaceNet const> FaceNet::Load(std::wstring const& path, std::string& error)
    {
        std::ifstream f(std::filesystem::path(path), std::ios::binary);
        uint64_t length = 0;
        JsonValue root;
        std::string header;
        if (!f.read(reinterpret_cast<char*>(&length), 8) || length < 2 || length > (1u << 20)) return error = "the face finder's file is missing or no safetensors file", nullptr;
        header.resize(size_t(length));
        if (!f.read(header.data(), std::streamsize(length)) || !ParseJson(header, root)) return error = "the face finder's file is damaged", nullptr;
        JsonValue const* const meta = root.Find("__metadata__");
        auto const said = [&](char const* key) {
            JsonValue const* const v = meta ? meta->Find(key) : nullptr;
            return v ? v->string : std::string();
        };
        if (said("srup.kind") != "face-finder") return error = "not a face finder (metadata srup.kind is not \"face-finder\")", nullptr;
        if (said("srup.format") != "1") return error = "unsupported face finder format \"" + said("srup.format") + "\"", nullptr;

        std::vector<char> data(std::istreambuf_iterator<char>(f), {});
        // Every layer with its size: a file that differs is refused here
        auto const read = [&](std::string const& name, std::vector<size_t> const& shape, std::vector<float>& out) {
            JsonValue const* const t = root.Find(name);
            JsonValue const *const type = t ? t->Find("dtype") : nullptr, *const sides = t ? t->Find("shape") : nullptr, *const at = t ? t->Find("data_offsets") : nullptr;
            size_t count = 1;
            for (size_t s : shape) count *= s;
            bool ok = type && sides && at && type->string == "F32" && sides->items.size() == shape.size() && at->items.size() == 2;
            for (size_t i = 0; ok && i < shape.size(); ++i) ok = sides->items[i].number == double(shape[i]);
            double const from = ok ? at->items[0].number : 0, to = ok ? at->items[1].number : 0;
            if (!ok || from < 0 || to - from != double(count * 4) || to > double(data.size())) return false;
            out.resize(count);
            std::memcpy(out.data(), data.data() + size_t(from), count * 4);
            // Damaged numbers: none of them is above 6, and a layer of nothing but zeros is what a file looks like that was never written to the end
            float most = 0;
            for (float v : out)
                if (!(std::abs(v) <= 1000)) return false; // (nor is this one a number)
                else most = std::max(most, std::abs(v));
            return most > 0;
        };
        auto net = std::shared_ptr<FaceNet>(new FaceNet());
        auto const unit = [&](std::string const& name, int in, int out, bool withDepth = true) {
            Unit& u = net->m_units[name];
            int const wide = (out + 15) / 16 * 16; // the answers have six channels: nothing in the others
            u.in = in, u.out = wide;
            std::vector<float> w, b, dw, db;
            std::string const p = withDepth ? name + ".point." : name + ".";
            if (!read(p + "w", {size_t(in), size_t(out)}, w) || !read(p + "b", {size_t(out)}, b)) return false;
            if (withDepth && (!read(name + ".depth.w", {9, size_t(out)}, dw) || !read(name + ".depth.b", {size_t(out)}, db))) return false;
            u.pointW.assign(size_t(in) * wide, 0), u.pointB.assign(size_t(wide), 0);
            for (int c = 0; c < out; ++c)
            {
                u.pointB[size_t(c)] = b[size_t(c)];
                for (int i = 0; i < in; ++i) u.pointW[size_t(c / 16) * 16 * in + size_t(i) * 16 + c % 16] = w[size_t(i) * out + c];
            }
            if (!withDepth) return true;
            u.depthW.assign(size_t(9) * wide, 0), u.depthB.assign(size_t(wide), 0);
            for (int c = 0; c < out; ++c)
            {
                u.depthB[size_t(c)] = db[size_t(c)];
                for (int i = 0; i < 9; ++i) u.depthW[size_t(i) * wide + c] = dw[size_t(i) * out + c];
            }
            return true;
        };
        bool ok = unit("stem", 27, 16, false) && unit("b0", 16, 16) && unit("b1.0", 16, 16) && unit("b1.1", 16, 32) && unit("b2.0", 32, 32) && unit("b2.1", 32, 64);
        for (char const* n : {"b3.0", "b3.1", "b4.0", "b4.1", "b5.0", "b5.1", "lat32", "lat16", "lat8"}) ok = ok && unit(n, 64, 64);
        for (int s : kSizes) ok = ok && unit("head" + std::to_string(s), 64, kNumbers);
        if (!ok) return error = "the face finder's file has other layers than expected, or damaged ones", nullptr;
        return net;
    }

    // One picture on its way through the network. Every step has an outcome of so many rows, of which it makes as many as those before it allow.
    struct FaceNet::Run
    {
        enum class Kind { Picture, Stem, Point, Depth, Pool, AddDoubled };
        struct Step
        {
            Kind kind;
            Unit const* unit;
            int from, second; // the steps whose outcome it reads; -1: none
            bool relu;
            int w, h, C;
            int have = 0, kept = 0; // rows made, and the first that is still there
            int room = 0;           // rows in memory, used in turn
            std::vector<float> rows;
            float* Row(int y) { return rows.data() + size_t(y % room) * size_t(w + 2) * C + C; } // (a pixel of zeros on each side)
        };
        std::vector<Step> steps;
        int answers[3] = {};
        std::vector<float> nothing; // a row of zeros, above and below everything

        Run(FaceNet const& net, int w, int h)
        {
            auto const add = [&](Kind kind, Unit const* unit, int from, int second, bool relu, int sw, int sh, int C) {
                steps.push_back({kind, unit, from, second, relu, sw, sh, C});
                return int(steps.size()) - 1;
            };
            auto const through = [&](char const* name, int from, bool relu = true) {
                Unit const* const u = &net.m_units.at(name);
                Step const s = steps[size_t(from)];
                int const p = add(Kind::Point, u, from, -1, false, s.w, s.h, u->out);
                return add(Kind::Depth, u, p, -1, relu, s.w, s.h, u->out);
            };
            auto const pool = [&](int from) {
                Step const s = steps[size_t(from)];
                return add(Kind::Pool, nullptr, from, -1, false, s.w / 2, s.h / 2, s.C);
            };
            auto const plus = [&](int a, int half) {
                Step const s = steps[size_t(a)];
                return add(Kind::AddDoubled, nullptr, a, half, false, s.w, s.h, s.C);
            };
            int const picture = add(Kind::Picture, nullptr, -1, -1, false, w, h, 3);
            int x = add(Kind::Stem, &net.m_units.at("stem"), picture, -1, true, w / 2, h / 2, 16);
            x = pool(through("b0", x));
            x = through("b1.1", through("b1.0", x));
            x = pool(through("b2.1", through("b2.0", x)));
            int const c8 = through("b3.1", through("b3.0", x));
            int const c16 = through("b4.1", through("b4.0", pool(c8)));
            int const c32 = through("b5.1", through("b5.0", pool(c16)));
            int const p32 = through("lat32", c32), p16 = through("lat16", plus(c16, p32)), p8 = through("lat8", plus(c8, p16));
            answers[0] = through("head8", p8, false), answers[1] = through("head16", p16, false), answers[2] = through("head32", p32, false);
            nothing.assign(size_t(w / 2 + 2) * 64, 0.0f);
        }

        int Can(Step const& s) const // rows it can have, with what is there
        {
            if (s.kind == Kind::Picture) return s.have;
            Step const& a = steps[size_t(s.from)];
            switch (s.kind)
            {
            case Kind::Point: return a.have;
            case Kind::Depth: return a.have == a.h ? s.h : std::max(a.have - 1, 0);
            case Kind::AddDoubled: return std::min(a.have, steps[size_t(s.second)].have * 2);
            default: return a.have / 2;
            }
        }
        // What the steps that read an outcome still need of it
        void Drop()
        {
            std::vector<int> first(steps.size(), std::numeric_limits<int>::max());
            for (Step const& s : steps)
            {
                if (s.kind == Kind::Picture) continue;
                int& a = first[size_t(s.from)];
                a = std::min(a, s.kind == Kind::Stem ? 2 * s.have - 1 : s.kind == Kind::Pool ? 2 * s.have : s.kind == Kind::Depth ? s.have - 1 : s.have);
                if (s.second >= 0) first[size_t(s.second)] = std::min(first[size_t(s.second)], s.have / 2);
            }
            for (size_t i = 0; i < steps.size(); ++i) steps[i].kept = std::max(steps[i].kept, std::min(first[i], steps[i].have));
        }
        // How many rows of each have to be in memory: the whole way once without the work
        void Plan(int strip)
        {
            Step& picture = steps[0];
            for (int have = 0; have < picture.h;)
            {
                have = std::min(have + strip, picture.h);
                picture.have = have;
                for (Step& s : steps) s.have = std::max(s.have, Can(s)), s.room = std::max(s.room, s.have - s.kept);
                Drop();
            }
            Again();
        }
        void Again() // from the top
        {
            for (Step& s : steps) s.have = s.kept = 0;
        }
        static size_t Floats(Step const& s) { return size_t(s.room) * size_t(s.w + 2) * s.C; }
        void MakeRoom(int strip)
        {
            Plan(strip);
            for (Step& s : steps) s.rows.assign(Floats(s), 0.0f);
        }
        size_t Bytes() const // with its room, made or not
        {
            size_t n = nothing.size();
            for (Step const& s : steps) n += Floats(s);
            return n * sizeof(float);
        }

        // The rows y0..y1 of a step, the pixels x0..x1
        void Make(FaceLanes const& lanes, Step& s, int y0, int y1, int x0, int x1)
        {
            Step& a = steps[size_t(s.from)];
            int const n = x1 - x0, C = s.C;
            auto const above = [&](int y) { return y < 0 || y >= a.h ? nothing.data() + a.C : a.Row(y); };
            for (int y = y0; y < y1; ++y)
            {
                float* const to = s.Row(y) + size_t(x0) * C;
                switch (s.kind)
                {
                case Kind::Stem:
                {
                    float const* const from[3] = {above(2 * y - 1) + 6 * x0 - 3, above(2 * y) + 6 * x0 - 3, above(2 * y + 1) + 6 * x0 - 3};
                    lanes.point(from, 3, 9, 6, s.unit->pointW.data(), s.unit->pointB.data(), C, to, n, true);
                    break;
                }
                case Kind::Point:
                {
                    float const* const from[1] = {a.Row(y) + size_t(x0) * a.C};
                    lanes.point(from, 1, a.C, a.C, s.unit->pointW.data(), s.unit->pointB.data(), C, to, n, false);
                    break;
                }
                case Kind::Depth:
                {
                    float const* const from[3] = {above(y - 1) + size_t(x0) * C, above(y) + size_t(x0) * C, above(y + 1) + size_t(x0) * C};
                    lanes.depth(from, s.unit->depthW.data(), s.unit->depthB.data(), C, to, n, s.relu);
                    break;
                }
                case Kind::Pool: lanes.pool(a.Row(2 * y) + size_t(x0) * 2 * C, a.Row(2 * y + 1) + size_t(x0) * 2 * C, C, to, n); break;
                case Kind::AddDoubled: lanes.addDoubled(a.Row(y) + size_t(x0) * C, steps[size_t(s.second)].Row(y / 2), C, to, x0, n); break;
                default: break;
                }
            }
        }
        static double Cost(Step const& s) // multiplications for a pixel, about
        {
            switch (s.kind)
            {
            case Kind::Stem: return 27.0 * 16;
            case Kind::Point: return double(s.unit->in) * s.C;
            case Kind::Depth: return 12.0 * s.C;
            default: return 4.0 * s.C;
            }
        }

        // `picture(y0, y1)`: makes these rows of the picture. `answered(size, row, cells, y)`: a row of answers. false: stopped.
        bool Go(Team& team, FaceLanes const& lanes, int threads, int strip, StopAsked const& stop, std::function<void(int, int)> const& picture,
                std::function<void(int, float const*, int, int)> const& answered)
        {
            for (int have = 0; have < steps[0].h;)
            {
                int const next = std::min(have + strip, steps[0].h);
                picture(have, next);
                steps[0].have = have = next;
                for (Step& s : steps)
                {
                    if (Stopped(stop)) return false;
                    int const y0 = s.have, y1 = Can(s);
                    if (y1 <= y0) continue;
                    // Side by side, so that a thread's rows lie in its own cache; few parts where there is little to do
                    double const work = Cost(s) * s.w * (y1 - y0);
                    int const parts = std::clamp(int(work / 150000), 1, std::min(2 * threads, (s.w + 23) / 24));
                    team.Run(size_t(parts), [&](size_t i) {
                        auto const at = [&](size_t k) { return k == size_t(parts) ? s.w : int(size_t(s.w) * k / size_t(parts)) / 6 * 6; };
                        Make(lanes, s, y0, y1, at(i), at(i + 1));
                    });
                    s.have = y1;
                }
                for (int i = 0; i < 3; ++i)
                {
                    Step& s = steps[size_t(answers[i])];
                    for (int y = s.kept; y < s.have; ++y) answered(kSizes[i], s.Row(y), s.w, y);
                    s.kept = s.have;
                }
                Drop();
            }
            return true;
        }
    };

    namespace
    {
        // The columns x0..x1 of the copy, row by row. The enlarged one is linear between the photo's pixels, as the network was tried with it. In a
        // smaller one a pixel is the mean of those of the photo it lies on and beside, the near ones more, which is what the reference does there.
        class Copy
        {
        public:
            Copy(FacePhoto const& photo, int w, int h, int x0, int x1)
                : m_photo(photo), m_w(w), m_h(h), m_wide(x1 - x0), m_across(photo.w, w, x0, x1), m_from(m_across.first.front()),
                  m_to(m_across.first.back() + m_across.each)
            {
            }
            // The rows y0..y1 of the copy to rows(y); below it stays what is there
            template <typename Rows>
            void Make(Team& team, FaceLanes const& lanes, int y0, int y1, Rows const& rows)
            {
                y1 = std::min(y1, m_h);
                if (y0 >= y1) return;
                Shares const down(m_photo.h, m_h, y0, y1);
                size_t const wide = size_t(m_wide) * 3;
                constexpr int kRows = 8;
                size_t const parts = size_t((y1 - y0 + kRows - 1) / kRows);
                if (down.each > 2)
                {
                    team.Run(parts, [&](size_t part) { // each photo row once, and to all rows of the copy that it is a part of
                        int const a = int(part) * kRows, b = std::min(a + kRows, y1 - y0);
                        for (int i = a; i < b; ++i) std::memset(rows(y0 + i), 0, wide * sizeof(float));
                        std::vector<float> read, line(wide);
                        for (int y = down.first[size_t(a)], end = std::min(down.first[size_t(b - 1)] + down.each, m_photo.h); y < end; ++y)
                        {
                            Across(y, read, line.data());
                            for (int i = a; i < b; ++i)
                            {
                                int const k = y - down.first[size_t(i)];
                                float const v = k >= 0 && k < down.each ? down.Of(i)[k] : 0.0f;
                                if (v == 0) continue;
                                float* const to = rows(y0 + i);
                                for (size_t x = 0; x < wide; ++x) to[x] += v * line[x];
                            }
                        }
                    });
                    return;
                }
                int const first = down.first.front(), last = std::min(down.first.back() + 1, m_photo.h - 1);
                m_rows.resize(std::max(m_rows.size(), size_t(last - first + 1) * wide));
                team.Run(size_t(last - first + 1), [&](size_t i) {
                    std::vector<float> read;
                    Across(first + int(i), read, m_rows.data() + i * wide);
                });
                team.Run(parts, [&](size_t part) {
                    for (int i = int(part) * kRows, end = std::min(i + kRows, y1 - y0); i < end; ++i)
                    {
                        int const cell = down.first[size_t(i)];
                        float const* const a = m_rows.data() + size_t(cell - first) * wide;
                        lanes.mix(a, m_rows.data() + size_t(std::min(cell + 1, last) - first) * wide, down.Of(i)[1], rows(y0 + i), int(wide));
                    }
                });
            }
            // The memory it takes with so many threads and rows at a time
            size_t Bytes(size_t threads, int strip) const
            {
                Shares const down(m_photo.h, m_h, 0, 1);
                size_t const read = size_t(m_to - m_from) * 3 * threads;
                size_t const rows = down.each > 2 ? size_t(m_wide) * 3 * threads : size_t(double(strip) * m_photo.h / m_h + 3) * m_wide * 3;
                return (m_across.first.size() + m_across.share.size() + read + rows) * sizeof(float);
            }

        private:
            // Which pixels of the photo the pixels i0..i1 of the copy are made of, and how much each counts. For the whole copy: a band has the same.
            struct Shares
            {
                int each = 2; // so many from the first on; past the photo's edge they count nothing
                std::vector<int> first;
                std::vector<float> share;
                float const* Of(int i) const { return share.data() + size_t(i) * each; }

                Shares(int from, int to, int i0, int i1)
                {
                    double const reach = double(from) / to; // one pixel of the copy
                    if (to < from) each = int(std::ceil(2 * reach)) + 1;
                    first.resize(size_t(i1 - i0)), share.assign(first.size() * each, 0.0f);
                    std::vector<double> part(size_t(each), 0.0);
                    for (int i = i0; i < i1; ++i)
                    {
                        float* const v = share.data() + size_t(i - i0) * each;
                        if (to >= from)
                        {
                            double const at = std::clamp((i + 0.5) * from / to - 0.5, 0.0, double(from - 1));
                            int const cell = first[size_t(i - i0)] = int(at);
                            v[1] = float(at - cell), v[0] = 1 - v[1];
                            continue;
                        }
                        double const middle = (i + 0.5) * from / to;
                        int const cell = first[size_t(i - i0)] = std::max(int(std::floor(middle - reach)), 0);
                        double all = 0;
                        for (int k = 0; k < each; ++k)
                            all += part[size_t(k)] = cell + k < from ? std::max(1 - std::abs(cell + k + 0.5 - middle) / reach, 0.0) : 0.0;
                        for (int k = 0; k < each; ++k) v[k] = float(part[size_t(k)] / all);
                    }
                }
            };
            // A row of the photo, as wide as the copy
            void Across(int y, std::vector<float>& read, float* to) const
            {
                int const end = std::min(m_to, m_photo.w), each = m_across.each;
                read.resize(size_t(m_to - m_from) * 3);
                m_photo.row(y, m_from, end, read.data());
                for (int x = end; x < m_to; ++x) std::memcpy(read.data() + size_t(x - m_from) * 3, read.data() + size_t(end - 1 - m_from) * 3, 3 * sizeof(float));
                for (int x = 0; x < m_wide; ++x, to += 3)
                {
                    float const *p = read.data() + size_t(m_across.first[size_t(x)] - m_from) * 3, *const v = m_across.Of(x);
                    if (each == 2)
                    {
                        to[0] = p[0] + v[1] * (p[3] - p[0]), to[1] = p[1] + v[1] * (p[4] - p[1]), to[2] = p[2] + v[1] * (p[5] - p[2]);
                        continue;
                    }
                    float sum[3] = {};
                    for (int k = 0; k < each; ++k, p += 3) sum[0] += v[k] * p[0], sum[1] += v[k] * p[1], sum[2] += v[k] * p[2];
                    to[0] = sum[0], to[1] = sum[1], to[2] = sum[2];
                }
            }
            FacePhoto const& m_photo;
            int const m_w, m_h, m_wide;
            Shares const m_across;
            int const m_from, m_to; // the photo's columns
            std::vector<float> m_rows;
        };
        // Rows of the copy at a time: what a step makes of them stays in the caches
        constexpr int kStrip = 64;

        int Sized(int side, double enlarged) { return std::max(int(std::lrint(side * enlarged)), 1); }
        int Padded(int side) { return (side + 31) / 32 * 32; }

        // How far a band reaches past its own cells, in whole cells of 32. The network sees 219 pixels around a cell, so each answers as in the whole copy.
        constexpr int kAround = 224;
        // The padded copy in as few bands as `widest` allows, all of the same width; the cells between `from` and `to` are the band's own
        struct Band
        {
            int at, from, to;
        };
        std::vector<Band> Bands(int width, int widest, int& wide)
        {
            int const most = std::max(widest, 2 * kAround + 256) / 32 * 32, own = most - 2 * kAround;
            int const count = width <= most ? 1 : (width - 2 * kAround + own - 1) / own;
            wide = std::min(Padded((width - 2 * kAround + count - 1) / count + 2 * kAround), width);
            std::vector<Band> out;
            for (int done = 0; done < width;)
            {
                int const at = std::min(std::max(done - kAround, 0), width - wide), to = at + wide == width ? width : at + wide - kAround;
                out.push_back({at, done, to});
                done = to;
            }
            return out;
        }
    }

    size_t FaceNet::Memory(PixelSize size, FaceSearch const& how) const
    {
        if (!size.w || !size.h || !(how.enlarged > 0)) return 0;
        FacePhoto const photo{int32_t(size.w), int32_t(size.h), {}};
        int const w = Sized(photo.w, how.enlarged), h = Sized(photo.h, how.enlarged);
        int wide = 0;
        Bands(Padded(w), how.widest, wide);
        Run run(*this, wide, Padded(h));
        run.Plan(kStrip);
        return run.Bytes() + Copy(photo, w, h, 0, std::min(wide, w)).Bytes(std::max<size_t>(how.threads, 1), kStrip);
    }

    bool FaceNet::Find(FacePhoto const& photo, FaceSearch const& how, std::vector<FaceBox>& found) const
    {
        found.clear();
        if (photo.w <= 0 || photo.h <= 0 || !photo.row || !(how.enlarged > 0) || Stopped(how.stop)) return false;
        int const w = Sized(photo.w, how.enlarged), h = Sized(photo.h, how.enlarged);
        size_t const threads = std::max<size_t>(how.threads, 1);
        FaceLanes const& lanes = Lanes(how.plain);
        Team team(threads);
        // Both numbers have to be above the square of what is asked for, so most cells need no exponential
        float const sure = std::clamp(how.sure, 0.001f, 0.999f), least = std::log(sure * sure / (1 - sure * sure));
        auto const sigmoid = [](float v) { return 1 / (1 + std::exp(-v)); };
        float const across = float(photo.w) / w, down = float(photo.h) / h;
        float const largest = 8.0f * std::max(w, h); // no face, whatever the network says
        std::vector<FaceBox> boxes;
        int wide = 0;
        std::vector<Band> const bands = Bands(Padded(w), how.widest, wide);
        Run run(*this, wide, Padded(h));
        run.MakeRoom(kStrip);
        for (Band const& band : bands)
        {
            run.Again();
            int const end = std::min(band.at + wide, w); // black beside the copy
            Copy copy(photo, w, h, band.at, end);
            bool const whole = run.Go(
                team, lanes, int(threads), kStrip, how.stop,
                [&](int y0, int y1) {
                    Run::Step& s = run.steps[0];
                    for (int y = y0; y < y1; ++y)
                    {
                        int const from = y < h ? end - band.at : 0; // and below it
                        std::memset(s.Row(y) + size_t(from) * 3, 0, size_t(s.w - from) * 3 * sizeof(float));
                    }
                    copy.Make(team, lanes, y0, y1, [&](int y) { return s.Row(y); });
                },
                [&](int size, float const* row, int, int y) {
                    row += size_t((band.from - band.at) / size) * kAnswer;
                    for (int x = band.from / size; x < band.to / size; ++x, row += kAnswer)
                    {
                        if (row[0] < least || row[1] < least) continue;
                        float const score = std::sqrt(sigmoid(row[0]) * sigmoid(row[1]));
                        if (!(score > sure)) continue;
                        float const cx = (x + row[2]) * size, cy = (y + row[3]) * size, bw = std::exp(row[4]) * size / 2, bh = std::exp(row[5]) * size / 2;
                        if (bw < largest && bh < largest) boxes.push_back({(cx - bw) * across, (cy - bh) * down, (cx + bw) * across, (cy + bh) * down, score});
                    }
                });
            if (!whole || Stopped(how.stop)) return false;
        }
        RemoveDoubles(boxes, how.overlap);
        found = std::move(boxes);
        return true;
    }

    bool FaceNet::FindAll(std::vector<FacePhoto> const& photos, FaceSearch const& how, std::vector<std::vector<FaceBox>>& found) const
    {
        found.assign(photos.size(), {});
        FaceSearch one = how;
        one.threads = 1;
        Team(how.threads).Run(photos.size(), [&](size_t i) { Find(photos[i], one, found[i]); });
        if (!Stopped(how.stop)) return true;
        found.assign(photos.size(), {});
        return false;
    }

    bool FindBlurred(FaceNet const& net, FacePhoto const& photo, FaceSearch how, std::vector<FaceBox>& blurred)
    {
        how.enlarged = 1, how.sure = 0.42f; // below it a coat, mittens and the back of a head were among the finds
        try
        {
            return net.Find(photo, how, blurred);
        }
        catch (std::bad_alloc const&)
        {
            blurred.clear();
            return true;
        }
    }

    std::vector<float> FaceNet::Answers(FacePhoto const& photo, bool plain) const
    {
        std::vector<float> out[3], all;
        if (photo.w <= 0 || photo.h <= 0 || photo.w % 32 || photo.h % 32) return all;
        Team team(2);
        Run run(*this, photo.w, photo.h);
        run.MakeRoom(kStrip);
        run.Go(
            team, Lanes(plain), 2, kStrip, {},
            [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) photo.row(y, 0, photo.w, run.steps[0].Row(y));
            },
            [&](int size, float const* row, int cells, int) {
                for (int x = 0; x < cells; ++x, row += kAnswer) out[size == 8 ? 0 : size == 16 ? 1 : 2].insert(out[size == 8 ? 0 : size == 16 ? 1 : 2].end(), row, row + kNumbers);
            });
        for (auto const& o : out) all.insert(all.end(), o.begin(), o.end());
        return all;
    }

    FacePhoto PhotoOf(uint8_t const* px, int32_t w, int32_t h, size_t stride, int channels, bool bgr)
    {
        return {w, h, [=](int32_t y, int32_t x0, int32_t x1, float* rgb) {
                    uint8_t const* p = px + size_t(y) * stride + size_t(x0) * channels;
                    int const r = bgr ? 2 : 0, b = 2 - r;
                    for (int32_t x = x0; x < x1; ++x, p += channels, rgb += 3) rgb[0] = p[r], rgb[1] = p[1], rgb[2] = p[b];
                }};
    }
    FacePhoto PhotoOf(FloatImage const& picture)
    {
        return {picture.w, picture.h, [&picture](int32_t y, int32_t x0, int32_t x1, float* rgb) {
                    float const* const p = picture.Row(y) + size_t(x0) * 3;
                    for (size_t i = 0; i < size_t(x1 - x0) * 3; ++i) rgb[i] = std::clamp(p[i], 0.0f, 1.0f) * 255;
                }};
    }
}
