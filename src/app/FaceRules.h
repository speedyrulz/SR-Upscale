// The rules of "Small face fix", each a function of its own: the head around a face, whether it is too small to come out well, the windows
// that are drawn again for them, what is found twice, and which heads came out soft. No threads, no files, nothing remembered.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "LayBack.h"
#include "Sizes.h"

namespace srup_app
{
    struct FaceBox // in pixels of the photo, where its first pixel covers 0..1
    {
        float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        float score = 0; // 0 to 1
    };
    struct HeadBox // with the hair; it may reach past the edge of the photo
    {
        double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        bool crowd = false; // of a RedrawPlace: this is a CrowdBox
        double Width() const { return x1 - x0; }
        double Height() const { return y1 - y0; }
    };
    HeadBox HeadOf(FaceBox const& face);

    // Whether the model draws a head too coarsely. On its canvas, which has `scale` pixels for one of the photo, it must be so many pixels high: at 2x 80
    // (40 of the photo; above that, drawn again it comes out no better), at 4x 140 (35 of the photo; it was 80 in 0.5.0, and in crowds most garbled faces
    // lay between the two).
    constexpr double SmallHead(double scale) { return scale > 3 ? 140 : 80; }
    inline bool IsSmall(HeadBox const& head, double scale) { return head.Height() * scale < SmallHead(scale); }

    // The least score of a face, and of a find that is one only among others (InCrowd). The first search gives all of the latter.
    constexpr float kSureFace = 0.5f, kWeakFace = 0.05f;
    // Which finds of the first search are people in a crowd, also far too blurred ones to be found alone: at least five others about as large lie within two
    // heads' heights, with some certainty together, and three sure faces within five. Without these three, leaves, windows and flowered cloth are crowds, too.
    // `witness`: how high a sure face must be at most to be one of the three, in pixels of the photo (WitnessHead). Larger ones say nothing about finds far
    // smaller than the real people: those were hair, coats and flowers.
    // In 90 photos that had no part in the making of the rule it marked 24: groups of people in 20 of them, small spots in the other four.
    std::vector<bool> InCrowd(std::vector<FaceBox> const& finds, double witness);
    constexpr double WitnessHead(double scale) { return 1.2 * SmallHead(scale) / scale; }
    // What is drawn again of one of them: more than the head, so that those side by side go over into each other and nothing garbled is left between them.
    HeadBox CrowdBox(HeadBox const& head);

    // Takes away what is found twice: the surer one of two boxes that have more in common than `overlap` (of what they cover together) stays. The
    // surest first. A box is held only against those near it.
    void RemoveDoubles(std::vector<FaceBox>& boxes, float overlap = 0.3f);
    // Adds the faces of a second search that are not there yet; how many that were. `known` stays as it is. Heads are compared, not faces: of two
    // finds of one person the faces may lie side by side. In nine photos two people one half behind the other had up to 0.36 in common, one person
    // found twice 0.48 and more.
    size_t AddNewFaces(std::vector<FaceBox>& known, std::vector<FaceBox> more, float overlap = 0.4f);

    // How far the ellipse of a head (HeadMask) reaches past its box, for each pixel of the box's width or height
    constexpr double kPastHead = 0.62 * 1.15 - 0.5;
    // Whether the whole ellipse lies in a window, or ends with the photo: only then is a head laid back whole. For the finds of the second search: a
    // face at the border of its window is half a face, and often one that a neighbor has.
    bool LiesIn(HeadBox const& head, PixelRect const& window, PixelSize photo);

    // Few square windows of the photo that hold every head with some of its surroundings
    struct CoverRule
    {
        int32_t side = 128; // of a window, in pixels of the photo; a smaller photo has smaller ones
        double margin = 14; // around a head, except where the photo ends; more for large heads, whose ellipse reaches farther
        size_t close = 0;   // so many, the first ones, need no more than their ellipse: CrowdBox has some surroundings in it
    };
    struct FaceWindow
    {
        PixelRect at;                // in pixels of the photo
        std::vector<uint32_t> heads; // those taken from this window: each head from one, in which it lies farthest from the border
    };
    // From the top down; the same windows whatever the order of the heads. A head too large for a window has one of its own, with the middle of the
    // head in it, and no other head is taken from that one.
    std::vector<FaceWindow> CoverHeads(std::vector<HeadBox> const& heads, PixelSize photo, CoverRule const& rule = {});

    // A head that came out soft: with less than this of the detail (FineDetail in Redraw.h) of a plain 4x tile, which is taken for it then. Measured
    // against tiles of the whole photo; those of a cut-out are softer themselves (kReplaceSoft).
    constexpr double kSoftHead = 0.84;
    inline bool CameOutSoft(double redrawn, double plain) { return redrawn < kSoftHead * plain; }

    // The blur of a window (LayWindow::sigma) with heads of these heights, in pixels of the result
    double HeadSigma(std::vector<double> heights);
    constexpr double kColorOfSigma = 1.0 / 3; // and for the colors (LayWindow::color)
    // A redrawn window with its heads, ready for LayBack. `redrawn` and `plain` (of a plain 4x tile; nullptr: none) are at the size of the result,
    // `scale` times the photo's. Adds one window to `out`, or two where some of the heads came out soft; returns how many those were.
    // A head whose ellipse does not lie in the window (LiesIn: at 1x one may be wider than it) would be laid back cut off: it stays as it is.
    // `whole`: all of `redrawn` is laid back, the heads on top of it, the soft ones from `plain`.
    size_t LayHeads(FaceWindow const& window, std::vector<HeadBox> const& heads, PixelSize photo, double scale, std::shared_ptr<FloatImage const> const& redrawn,
                    std::shared_ptr<FloatImage const> const& plain, bool whole, std::vector<LayWindow>& out);
}
