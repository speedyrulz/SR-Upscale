// The loops of FaceLanes.h for SRUP_LANES numbers at a time. No includes here: see there.
namespace
{
#if SRUP_LANES == 8
    using V = __m256;
    inline V Load(float const* p) { return _mm256_loadu_ps(p); }
    inline V All(float v) { return _mm256_set1_ps(v); }
    inline V All(float const* p) { return _mm256_broadcast_ss(p); }
    inline void Store(float* p, V v) { _mm256_storeu_ps(p, v); }
    inline V Add(V a, V b) { return _mm256_add_ps(a, b); }
    inline V Sub(V a, V b) { return _mm256_sub_ps(a, b); }
    inline V Max(V a, V b) { return _mm256_max_ps(a, b); }
    inline V Mul(V a, V b) { return _mm256_mul_ps(a, b); }
    inline V More(V sum, V a, V b) { return _mm256_fmadd_ps(a, b, sum); }
#else
    using V = __m128;
    inline V Load(float const* p) { return _mm_loadu_ps(p); }
    inline V All(float v) { return _mm_set1_ps(v); }
    inline V All(float const* p) { return _mm_load1_ps(p); }
    inline void Store(float* p, V v) { _mm_storeu_ps(p, v); }
    inline V Add(V a, V b) { return _mm_add_ps(a, b); }
    inline V Sub(V a, V b) { return _mm_sub_ps(a, b); }
    inline V Max(V a, V b) { return _mm_max_ps(a, b); }
    inline V Mul(V a, V b) { return _mm_mul_ps(a, b); }
    inline V More(V sum, V a, V b) { return _mm_add_ps(sum, _mm_mul_ps(a, b)); }
#endif
    constexpr int L = SRUP_LANES;

    // Six pixels, two registers each: as many sums as a multiplication takes to come out. (Named one by one: from an array of registers the
    // compiler makes memory.)
    inline void Six(float const* const* x, int runs, int run, int step, float const* w, float const* b, float* y, int out, bool relu)
    {
        V const b0 = Load(b), b1 = Load(b + L);
        V p0 = b0, q0 = b1, p1 = b0, q1 = b1, p2 = b0, q2 = b1, p3 = b0, q3 = b1, p4 = b0, q4 = b1, p5 = b0, q5 = b1;
        for (int k = 0; k < runs; ++k)
        {
            float const* const a = x[k];
            for (int i = 0; i < run; ++i, w += 16)
            {
                V const u = Load(w), v = Load(w + L);
                V s = All(a + i);
                p0 = More(p0, s, u), q0 = More(q0, s, v), s = All(a + step + i);
                p1 = More(p1, s, u), q1 = More(q1, s, v), s = All(a + 2 * step + i);
                p2 = More(p2, s, u), q2 = More(q2, s, v), s = All(a + 3 * step + i);
                p3 = More(p3, s, u), q3 = More(q3, s, v), s = All(a + 4 * step + i);
                p4 = More(p4, s, u), q4 = More(q4, s, v), s = All(a + 5 * step + i);
                p5 = More(p5, s, u), q5 = More(q5, s, v);
            }
        }
        if (relu)
        {
            V const o = All(0.0f);
            p0 = Max(p0, o), q0 = Max(q0, o), p1 = Max(p1, o), q1 = Max(q1, o), p2 = Max(p2, o), q2 = Max(q2, o);
            p3 = Max(p3, o), q3 = Max(q3, o), p4 = Max(p4, o), q4 = Max(q4, o), p5 = Max(p5, o), q5 = Max(q5, o);
        }
        Store(y, p0), Store(y + L, q0), y += out;
        Store(y, p1), Store(y + L, q1), y += out;
        Store(y, p2), Store(y + L, q2), y += out;
        Store(y, p3), Store(y + L, q3), y += out;
        Store(y, p4), Store(y + L, q4), y += out;
        Store(y, p5), Store(y + L, q5);
    }
    inline void One(float const* const* x, int runs, int run, int at, float const* w, float const* b, float* y, bool relu)
    {
        V p = Load(b), q = Load(b + L);
        for (int k = 0; k < runs; ++k)
            for (int i = 0; i < run; ++i, w += 16)
            {
                V const s = All(x[k] + at + i);
                p = More(p, s, Load(w)), q = More(q, s, Load(w + L));
            }
        if (relu) p = Max(p, All(0.0f)), q = Max(q, All(0.0f));
        Store(y, p), Store(y + L, q);
    }

    void Point(float const* const* x, int runs, int run, int step, float const* w, float const* b, int out, float* y, int n, bool relu)
    {
        int i = 0;
        for (; i < n; i += 6)
        {
            float const* at[3];
            for (int k = 0; k < runs; ++k) at[k] = x[k] + i * step;
            bool const six = i + 6 <= n;
            for (int c = 0; c < out; c += 2 * L)
            {
                float const* const block = w + (c / 16) * (16 * runs * run) + c % 16;
                if (six) Six(at, runs, run, step, block, b + c, y + i * out + c, out, relu);
                else
                    for (int j = i; j < n; ++j) One(at, runs, run, (j - i) * step, block, b + c, y + j * out + c, relu);
            }
        }
    }

    void Depth(float const* const x[3], float const* w, float const* b, int C, float* y, int n, bool relu)
    {
        for (int i = 0; i < n; ++i, y += C)
        {
            float const *const a = x[0] + (i - 1) * C, *const m = x[1] + (i - 1) * C, *const z = x[2] + (i - 1) * C;
            for (int c = 0; c < C; c += L)
            {
                float const* const k = w + c;
                V s = Load(b + c);
                s = More(s, Load(a + c), Load(k)), s = More(s, Load(a + C + c), Load(k + C)), s = More(s, Load(a + 2 * C + c), Load(k + 2 * C));
                s = More(s, Load(m + c), Load(k + 3 * C)), s = More(s, Load(m + C + c), Load(k + 4 * C)), s = More(s, Load(m + 2 * C + c), Load(k + 5 * C));
                s = More(s, Load(z + c), Load(k + 6 * C)), s = More(s, Load(z + C + c), Load(k + 7 * C)), s = More(s, Load(z + 2 * C + c), Load(k + 8 * C));
                Store(y + c, relu ? Max(s, All(0.0f)) : s);
            }
        }
    }

    void Pool(float const* x0, float const* x1, int C, float* y, int n)
    {
        for (int i = 0; i < n; ++i, x0 += 2 * C, x1 += 2 * C, y += C)
            for (int c = 0; c < C; c += L) Store(y + c, Max(Max(Load(x0 + c), Load(x0 + C + c)), Max(Load(x1 + c), Load(x1 + C + c))));
    }

    void AddDoubled(float const* a, float const* b, int C, float* y, int first, int n)
    {
        for (int i = 0; i < n; ++i, a += C, y += C)
        {
            float const* const half = b + (first + i) / 2 * C;
            for (int c = 0; c < C; c += L) Store(y + c, Add(Load(a + c), Load(half + c)));
        }
    }

    void Mix(float const* a, float const* b, float share, float* y, int count)
    {
        V const s = All(share);
        int i = 0;
        for (; i + L <= count; i += L) Store(y + i, Add(Load(a + i), Mul(s, Sub(Load(b + i), Load(a + i)))));
        for (; i < count; ++i) y[i] = a[i] + share * (b[i] - a[i]);
    }
}
