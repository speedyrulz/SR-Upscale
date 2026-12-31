// Places of a photo that are drawn once more, larger, and laid onto the upscale: small faces, letters and other fine things, which the model
// garbles at the size they have and draws well when it sees them enlarged. The places come from a stroke of the Restore brush or from a finder
// of faces; nothing here asks from which. (Not to be confused with a signal that draws a whole photo anew: RedrawsPhoto, Adapters.h.)
//
// Here is what the processor works out: which part of the photo is cut out for a place, how it is enlarged and brought back to the size of the
// result, how the drawings that were made are known again, and which of them came out soft. RedrawRun.h has the passes on the graphics card,
// LayBack.h lays the outcome onto the result. All of it is in pixels of the job's input, unless it says otherwise. Plain C++ without WinRT.
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "FaceRules.h"
#include "ImageOps.h"
#include "LayBack.h"
#include "SoftParts.h"
#include "TouchUp.h"

namespace srup_app
{
    // ---- the methods -----------------------------------------------------------------------------------------------

    struct RedrawSteps // of a RedrawMethod (TouchUp.h)
    {
        int32_t enlarge = 1;  // the plain enlargement (2, or 1: none), ...
        int32_t passes = 1;   // ... and so many passes at 4x, the picture halved between two; 0: Soft, of which nothing is drawn
        int32_t canvas() const { return enlarge * 4 * (passes == 2 ? 2 : 1); } // of the last pass, for one pixel of the input
        bool operator==(RedrawSteps const&) const = default;
    };
    RedrawSteps StepsOf(RedrawMethod method);
    inline constexpr RedrawSteps kPlainTile{}; // the cut-out as it is at 4x: what a stroke gets where the enlarged one comes out as haze

    // The tiles for a picture of w x h that is drawn at 4x for a place. One tile: as `settings` say. Several: fitted ones, which go over into each
    // other along all of their overlap. The change-over of SRUP_TILING_AREA is 64 pixels wide, at 8x eight of the photo, and where the model draws
    // grain in one tile and none in the next, that shows as an edge. `grid`: srup_grid_compute_ex.
    inline constexpr double kRedrawOverlap = 0.35;
    void SetRedrawTiles(srup_job_settings& settings, int32_t w, int32_t h, decltype(&srup_grid_compute_ex) grid);

    // Two neighbors joined, `right` on the last `overlap` columns of `left`. The engine's blend takes the mean of the two over all of the overlap: a
    // face is there twice, a little beside itself, and grain is softer than in either. Here the picture goes from one to the other in a few pixels,
    // along the line on which they differ least. Where one has gravel and the other a smooth road, such a line shows whatever its way: there the change
    // takes all of the overlap after all. Then the strength of the fine detail is made to go over evenly from that of the one to that of the other.
    // `unit`: how many of these pixels are one at twice the photo's size.
    FloatImage JoinTiles(FloatImage const& left, FloatImage const& right, int32_t overlap, double unit);
    inline constexpr double kJoinTones = 8; // in units: what is broader (sigma) is no detail
    void TakeTones(FloatImage& image, FloatImage const& from, double sigma, int32_t x = 0, int32_t y = 0); // what is broader than that from another one, whose part at x, y it is
    FloatImage Turned(FloatImage const& image); // rows and columns changed over, for two that lie one above the other

    // ---- which parts of the photo ----------------------------------------------------------------------------------

    inline constexpr int32_t kRedrawCut = 128;    // the least side of a cut-out: at 8x one tile of the model
    inline constexpr int32_t kRedrawMargin = 14;  // of real surroundings around the place
    inline constexpr int32_t kRedrawMostCut = 512; // the most: a longer place is drawn in several cut-outs that go over into each other
    inline constexpr int64_t kRedrawMostPixels = int64_t(1) << 20; // of all cut-outs of one stroke: about 100 tiles, some 30 seconds

    // How much of the redrawn detail each pixel is to have, 0..1.
    struct RedrawMask
    {
        PixelRect at;
        std::vector<float> weight; // at.w * at.h; empty with at.w = 0: nothing anywhere
        bool Empty() const { return at.w <= 0 || at.h <= 0; }
    };
    // Of a stroke, whatever its tool is: its shape alone, less what the strokes of the Eraser among `later` have taken away.
    RedrawMask MaskOf(TouchAction const& stroke, std::vector<TouchActionPtr> const& later, TouchPlace const& place);
    // A later drawing lies on top: `below` gives way to it, so that the two are never mixed where that one counts in full.
    void GiveWay(RedrawMask& below, RedrawMask const& above);

    struct RedrawPart
    {
        PixelRect cut;   // the part of the input that is redrawn, ...
        RedrawMask mask; // ... and what of it is laid back; inside `cut`
    };
    // The cut-outs for one stroke, or for one face: one, where one is as good, and several for a long stroke or for things far apart. The
    // masks of all together are `mask`: where a place is divided, one goes over into the other. Too much of the photo at once (kRedrawMostPixels):
    // none, and `tooLarge`.
    std::vector<RedrawPart> PartsOf(RedrawMask const& mask, PixelSize input, bool* tooLarge = nullptr);
    // The cut-out for a place: with its margin, not under kRedrawCut where the photo is as large, and inside the photo.
    PixelRect CutFor(PixelRect const& place, PixelSize input);

    // Another try. The model has no dice: the same pixels always give the same drawing. Seen from a few pixels beside, it draws a face a little
    // differently. `attempt` 0 is the cut-out itself. `place`: stays inside.
    PixelRect MovedCut(PixelRect const& cut, PixelRect const& place, int32_t attempt, PixelSize input);
    // Which try the stroke `index` is: how many of those before it, with the same tool and method, were painted over the same place. By the
    // strokes alone, so that the preview, the saved file and the picture opened again have the same.
    struct RedrawStroke
    {
        RedrawMethod method;
        PixelRect at; // of its mask, before any Eraser
    };
    int32_t AttemptOf(std::vector<RedrawStroke> const& strokes, size_t index);

    // ---- the pixels ------------------------------------------------------------------------------------------------

    // `cut` of an 8-bit RGB picture, `by` times as large (1 or 2): bicubic, with the pixels around the cut-out at its edges.
    std::vector<uint8_t> CutOut(uint8_t const* rgb, PixelSize size, PixelRect const& cut, int32_t by);
    // The other way: rows y0..y1 of a picture `by` times smaller than one of `height` rows, of which `rows` has those from `top` on: Lanczos, as
    // image editors reduce. The values are cut to 0..1 first. `out` has the whole smaller picture's size. ReduceReach: so many rows of the
    // larger picture are needed above y0 * by and below y1 * by, where there are any.
    int32_t ReduceReach(int32_t by);
    void ReduceRows(FloatImage const& rows, int32_t top, int32_t height, int32_t by, int32_t y0, int32_t y1, FloatImage& out);
    FloatImage Reduced(FloatImage const& image, int32_t by);

    // ---- soft drawings ---------------------------------------------------------------------------------------------

    // Of a photo out of focus the enlarged cut-out comes out as haze, much softer than the upscale: the model takes it for a blurred thing. A stroke of
    // the Restore brush then gets kPlainTile, and small faces keep the upscale. Told by the drawing alone, at twice the size of the photo: how strong
    // its finest detail (without its blur of 1.5 pixels) is, for that of what is four times as broad. In 38 cut-outs it was 0.30 to 0.66 for those that
    // were haze, and 0.75 to 1.74 for the others.
    double FineShare(FloatImage const& twice);
    inline constexpr double kHazeShare = 0.7;
    // Small faces: where the upscale itself is as soft as this, nothing is drawn at all. Of a blurred head the enlarged cut-out can be a mask full of sharp
    // lines, which is no haze. `normal`: the upscale there, before anything is laid on it. At 4x it is halved first. At 1x it is measured as it is, and the
    // rule takes less: of 711 windows it leaves 85 of the 147 that it leaves at 2x, and 3 of the others.
    inline constexpr double kBlurredShare = 0.65;
    bool OutOfFocus(FloatImage const& normal, int32_t scale);
    inline bool CanBeHaze(RedrawMethod method) { return method == RedrawMethod::Faithful; }
    // The finest detail in the part `at` of a picture: its standard deviation there. `weight`: at.w * at.h, how much each pixel counts; nullptr: all alike.
    double FineDetail(FloatImage const& image, PixelRect const& at, float const* weight);

    // ---- what is kept ----------------------------------------------------------------------------------------------

    // A cut-out as it was redrawn, at the size of the result.
    struct RedrawnCut
    {
        FloatImage picture; // 0..1
        bool haze = false;  // the enlarged cut-out was that; of a window with small faces nothing is laid back then, and it can be without a picture (OutOfFocus)
        bool upscaleSoft = false; // so is the upscale there (OutOfFocus)
        // Whether a window with small faces is laid back. One with people of a crowd also as haze: beside those of the next window that stay garbled, a face that
        // is soft looks right, and so does a blurred crowd. Not where the upscale is soft itself: there it stays.
        bool LiesOn(bool crowd) const { return !haze || (crowd && !upscaleSoft && !picture.px.empty()); }
        // Of a window with small faces that was drawn from the finished upscale, for a 2x result: the drawing and what it was made of, at 4x of the photo. How soft
        // each head is to be is measured there, and not before the second search has found the last of them (FitFaces in FaceFinish.h).
        std::vector<uint16_t> fine;
        std::vector<uint8_t> source;
        size_t Bytes() const { return picture.px.size() * sizeof(float) + fine.size() * sizeof(uint16_t) + source.size(); }
    };
    using RedrawnCutPtr = std::shared_ptr<RedrawnCut const>;

    // What a drawing is known again by: the pixels that it was made of, and how it was made. Two that are equal are the same drawing to the last bit.
    struct RedrawKey
    {
        uint64_t pixels = 0, more = 0; // of the cut-out and what its enlargement saw around it, in two ways
        std::wstring made;
        bool operator==(RedrawKey const&) const = default;
    };
    // `settings`: all that the model's tiles depend on but for the photo (MainWindow::JobKeyBase). `cut` as it is used, after MovedCut.
    RedrawKey KeyOf(uint8_t const* rgb, PixelSize size, PixelRect const& cut, RedrawMethod method, int32_t scale, std::wstring const& settings);

    // MainWindow::JobKeyBase of a 16x job as it is of the same photo at 4x: its first pass is that upscale, and the drawings are the same.
    std::wstring FirstPassSettings(std::wstring settings);

    // The drawings of the photos that were worked on: undo, redo and a stroke elsewhere need no graphics card. Those that somebody still uses do
    // not count and do not go: to forget them here would free nothing, and they would have to be drawn again. Thread-safe.
    class RedrawStore
    {
    public:
        static constexpr uint64_t kMost = uint64_t(1) << 29; // bytes: some 700 cut-outs at 2x, 170 at 4x
        RedrawnCutPtr Find(RedrawKey const& key); // and it is the newest from then on; nullptr: not there
        void Keep(RedrawKey key, RedrawnCutPtr cut);
        void Trim(uint64_t most); // the oldest go first
        bool Empty() const;
        uint64_t Bytes() const;
        uint64_t Idle() const; // of those that nobody uses

    private:
        mutable std::mutex m_lock;
        std::deque<std::pair<RedrawKey, RedrawnCutPtr>> m_kept; // the newest last
    };

    // ---- laying back -----------------------------------------------------------------------------------------------

    // The mask at the size of the result, for LayWindow: 0 wherever the stroke has nothing.
    LayMask LayMaskOf(RedrawMask const& mask, int32_t scale);
    // How broad tones are that stay the normal result's: half the brush's radius, at least 4 pixels of the original photo. `radius` in those,
    // `place`: how the input lies on it. In pixels of the result.
    double LaySigma(double radius, TouchPlace const& place, int32_t scale);

    // ---- from the strokes to the windows ---------------------------------------------------------------------------

    struct RedrawWish // a stroke of the Restore brush
    {
        TouchActionPtr stroke;
        RedrawMethod method = RedrawMethod::Faithful;
        std::vector<TouchActionPtr> later; // the strokes of the Eraser after it; others are left alone
        bool off = false; // it does nothing here (Soft or Clear at a scale without it): no place, and the strokes under it stay
    };
    std::vector<RedrawWish> RedrawWishesOf(std::vector<TouchActionPtr> const& actions); // of a touch-up, in its order
    // Whether Soft does anything in a job of this scale: at 1x and 2x there is no softer upscale to take. At 16x the first pass has it.
    inline constexpr bool SoftAt(int32_t scale) { return scale == 4; }
    inline constexpr bool ClearAt(int32_t scale) { return scale == 2 || scale == 4; } // the same for Clear: it is drawn from a 4x upscale
    struct RedrawSoft // a stroke with Soft: what it covers, less what the Eraser took. Later strokes lie on it by themselves
    {
        size_t wish = 0;
        RedrawMask mask; // in pixels of the input
    };
    // The same for the soft parts: each cell has the mean of its pixels, those outside the photo left out. (The Eraser and the soft edge of the brush are in the
    // mask.) `hash`: of the cells and their weights, so that an Eraser elsewhere makes it no other one.
    SoftStroke SoftStrokeOf(RedrawMask const& mask, PixelSize input);
    struct RedrawPlace // what is redrawn and laid back in one piece
    {
        size_t wish = 0; // of which stroke; kFoundPlace: a window with small faces (SmallFaces.h)
        RedrawMethod method = RedrawMethod::Faithful;
        PixelRect cut;       // of the input; as it is redrawn
        RedrawMask mask;     // in pixels of the input
        double sigma = 0;    // LaySigma; of a window with faces only where some were taken out (LeaveCovered): that of all its heads
        PixelSize input;               // of a window with faces: the photo's, ...
        std::vector<HeadBox> heads;    // ... and the heads, instead of the mask: only these are laid back, ...
        std::vector<RedrawMask> above; // ... less what strokes of the Restore brush have there
        bool crowd = false;            // some of the heads are of a crowd (OfCrowd in SmallFaces.h)
        bool upscaled = false;         // cut from the finished 4x upscale: a stroke with Clear, or a window with faces (SmallFaces::upscaled)
        bool covered = false;          // all heads lie in soft parts and were taken out: nothing is laid back, and nothing needs to be drawn
        bool Found() const { return covered || !heads.empty(); }
    };
    inline constexpr size_t kFoundPlace = SIZE_MAX;
    // In the order of the strokes, the ones first that are to be drawn first. A stroke on another gives way to nobody: the older one keeps what
    // is left of it. `tooLarge`: the strokes that want too much at once (PartsOf), and have no place here; those under them stay whole.
    // A stroke with Soft has no place, whatever its size: `soft` gets it, unless nothing is left of it. Older strokes give way to it as to any other.
    std::vector<RedrawPlace> PlacesOf(std::vector<RedrawWish> const& wishes, TouchPlace const& place, int32_t scale, std::vector<size_t>* tooLarge = nullptr,
                                      std::vector<RedrawSoft>* soft = nullptr);
    // A drawn place, ready for LayBack.h
    std::optional<LayWindow> WindowOf(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale);
    PixelRect WindowAt(RedrawPlace const& place, int32_t scale); // where it will lie, before there is a drawing
}
