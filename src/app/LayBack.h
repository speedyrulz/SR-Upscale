// Laying redrawn places back onto the upscaled picture: a painted stroke of the Restore brush, or all small faces of a photo at once. It does
// not care who chose the places or how they were redrawn. Plain C++ without WinRT and without the engine, testable on its own.
//
//   result = normal + W x (fit - normal),  fit = redrawn + blur(normal - redrawn)
//
// (the colors through a finer blur, when a window says so). So broad tones and colors stay those of the normal result, and where the weight W is 0 not one bit changes. The normal result is read once, and
// the outcome does not depend on the order of the windows or of their masks. Where masks overlap, it is their weighted mean, but of windows of a crowd
// (`deep`) mostly the one whose border is far; what is laid back as whole windows has only the place that the masks leave.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ForEach.h"  // StopAsked
#include "ImageOps.h" // FloatImage
#include "TouchUp.h"  // PixelRect
#include "../engine/grain_noise.h"

namespace srup_app
{
    // The weight of the redrawn detail: an ellipse, or any shape. All in pixels of the result, whose first pixel covers 0..1.
    struct LayMask
    {
        double cx = 0, cy = 0, rx = 0, ry = 0; // an ellipse and its half axes (beside a `plane` only for LayFit::edgeGrain): ...
        double full = 0.8, none = 1.15;        // ... 1 up to `full` of them from the middle, then evenly down to 0 at `none`
        PixelRect at;                          // or these pixels, ...
        std::shared_ptr<std::vector<float> const> plane; // ... at.w * at.h weights of 0 to 1; nullptr: the ellipse
    };
    LayMask HeadMask(double x0, double y0, double x1, double y1); // the ellipse for a head's box

    // Grain for what is laid back: noise in bands of fineness, each what is between two of these blurs (the first one from the picture itself), in pixels of the
    // result. It depends on the pixel's place in the result alone, so that any piece, window or run has the same.
    using srup::kGrainBands;
    using srup::kGrainBlurs;
    float GrainNoise(size_t band, int32_t x, int32_t y);
    // A Gauss filter over `channels` values for each of w x h pixels, up to four sigma; beyond the edge the picture is mirrored. `acrossOrder`, `downOrder`: 0, or 2 for the
    // second derivative that way.
    std::vector<float> GaussFiltered(std::vector<float> const& from, int32_t w, int32_t h, double sigma, int32_t channels, int acrossOrder, int downOrder);

    // A redrawn window, at the size of the result. One place may come twice, with other pixels and other masks (heads that came out soft take
    // another picture).
    struct LayWindow
    {
        PixelRect at;                              // where it lies; what is outside the result does not count
        std::shared_ptr<FloatImage const> redrawn; // at.w x at.h
        double sigma = 0;                          // of the blur, in pixels of the result; 0: none, the redrawn tones as they are
        double color = 0;                          // of the blur for the colors, less than `sigma`; 0: as the tones. In one as wide as for the tones, a
                                                   // small face gives away some of its color to what is around it, and comes out pale.
        std::vector<LayMask> masks;                // cut to the window: keep them inside
        bool deep = false;                         // where its masks meet those of others, the window counts whose border is far: two drawings of one face,
                                                   // half and half, would be a double exposure
        bool whole = false;                        // all of it, below its masks and those of others: the whole windows together are one place, soft
                                                   // only at the edge of them all
    };

    // Step 1, for each window alone: what its blur needs of the normal result. `normal`: the pixels under the window, RGB, rows `stride` floats
    // apart; always the picture before anything was laid on it. Small beside the window, whose pixels it shares.
    struct LayFit
    {
        PixelRect at;
        std::shared_ptr<FloatImage const> redrawn;
        std::vector<LayMask> masks;
        bool deep = false, whole = false;
        // The broad part of (normal - redrawn), one value for each `step` pixels, with one more on each side
        int32_t step = 0, w = 0, h = 0;
        std::vector<float> tones; // w * h * 3; empty: none
        std::vector<std::array<float, kGrainBands>> grain; // for each mask, how much of each band is added under it to the lightness, less toward black and
                                                           // white; where masks overlap, that of the one with the most weight. Empty: none
        // The same for the soft edge of an ellipse; between kEdgeFrom and kEdgeTo from the middle (in half axes) `grain` goes over into it. With it all grain goes
        // onto the mix of all windows, so much more of it where old and new are mixed as their own grain loses there: two halves of other grain are weaker
        // than either. Empty: `grain` alone, onto the drawing, with its weight
        std::vector<std::array<float, kGrainBands>> edgeGrain;
    };
    inline constexpr double kEdgeFrom = 0.6, kEdgeTo = 0.8;
    LayFit FitWindow(LayWindow const& window, float const* normal, size_t stride);

    struct LayOptions
    {
        double edge = 16;    // of the whole windows: how far inside their common edge the weight reaches 1. The edge of the picture is none.
        size_t threads = 8;
        StopAsked stop;      // LayBack asks it before the picture is changed; from then on it is carried through. LayOn does not: between two pieces
                             // it would leave half a face. Its caller asks before the first one.
    };

    // Step 2: all of them at once onto a piece of the normal result: w x h pixels, whose first one lies at (left, top) of the whole result of
    // `size`. Any piece gives the same pixels as the whole. `fits`: all of the picture's, also those that do not touch the piece.
    void LayOn(float* rgb, size_t stride, PixelRect const& piece, PixelSize size, std::vector<LayFit> const& fits, LayOptions const& options = {});

    // Step 1 for all windows of a whole picture in memory, one fit for each: for a caller that changes the picture before step 2 (soft parts). Past the edge
    // of the picture the outermost difference goes on. Stopped: some are missing, and the caller asks `stop` again.
    std::vector<LayFit> FitAll(FloatImage const& normal, std::vector<LayWindow> const& windows, LayOptions const& options = {});
    // Both steps for a whole result in memory. false: stopped, and the picture is as it was.
    bool LayBack(FloatImage& result, std::vector<LayWindow> const& windows, LayOptions const& options = {});

    // The pixels that may be others when a window comes or goes. Of a whole one that is more than its own: beside it the soft edge of a neighbor ends.
    // Not cut to the picture. `edge`: as in LayOptions.
    PixelRect LayReach(LayWindow const& window, double edge = LayOptions{}.edge);
}
