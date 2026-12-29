// The loops of the face finder's network (FaceFinder.cpp): four numbers at a time or, on a processor with AVX2, eight. Both are compiled from
// FaceLanes.inl and give the same but for the rounding of a float. Neither this file nor that one may bring functions of other headers along: of
// two copies of one, the one made for AVX2 might be linked for every processor.
#pragma once

namespace srup_app
{
    struct FaceLanes
    {
        // y = x w + b for n pixels. The values of pixel i are `runs` times `run` numbers, at x[k] + i * step. `w`: for each 16 of the `out` (a multiple of
        // 16) the matrix [runs * run][16]. relu: nothing below 0.
        void (*point)(float const* const* x, int runs, int run, int step, float const* w, float const* b, int out, float* y, int n, bool relu);
        // Each of the C channels (a multiple of 8) with its own 3 x 3 weights, w [9][C]. `x`: the rows above, here and below, at the first pixel; those
        // left of it and right of the last are read, too.
        void (*depth)(float const* const x[3], float const* w, float const* b, int C, float* y, int n, bool relu);
        void (*pool)(float const* x0, float const* x1, int C, float* y, int n);                  // the largest of 2 x 2
        void (*addDoubled)(float const* a, float const* b, int C, float* y, int first, int n);   // a + b, whose pixels count twice; b at pixel 0
        void (*mix)(float const* a, float const* b, float share, float* y, int count);           // a + share * (b - a)
    };
    extern FaceLanes const kFaceLanes4;
    extern FaceLanes const kFaceLanes8; // only where the processor has AVX2 and FMA
}
