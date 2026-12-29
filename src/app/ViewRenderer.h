// Draws the viewer: Direct3D 11 and Direct2D on the viewer's SwapChainPanel (UI design 2 and 5). UI thread only.
//
// The picture is never one large texture. The source is kept in host memory as a pyramid of reduced copies; the tiles
// of the level that suits the zoom are uploaded as they come into view and kept in a cache of bounded size. Each tile
// carries a border of its neighbours' pixels and is clipped to its own area, so filtering shows no seams.
//
// Below 100 % the source is drawn straight to the screen with good filtering. At 100 % and above the visible part is
// first drawn at output size (source enlarged with bicubic), then enlarged with no smoothing, so that output pixels
// show as squares (UI design 5.1).
#pragma once

#include <d2d1_3.h>
#include <d3d11_4.h>
#include <dxgi1_3.h>

#include <functional>
#include <memory>
#include <thread>
#include <optional>
#include <algorithm>
#include <atomic>
#include <unordered_map>
#include <vector>

#include "CardPace.h"
#include "ImageDecode.h"
#include "LatePart.h"
#include "Sizes.h"
#include "SliderPass.h"
#include "Beside.h"
#include "Team.h"
#include "TouchShow.h"
#include "ViewMath.h"

namespace srup_app
{
    class ViewRenderer
    {
    public:
        explicit ViewRenderer(winrt::Microsoft::UI::Xaml::Controls::SwapChainPanel const& panel);
        ~ViewRenderer();
        ViewRenderer(ViewRenderer const&) = delete;
        ViewRenderer& operator=(ViewRenderer const&) = delete;

        // The pane in physical pixels.
        void Resize(uint32_t width, uint32_t height, float scaleX, float scaleY);
        // The decoded source; nullptr shows nothing.
        void SetSource(std::shared_ptr<ImagePyramid const> source);
        // The upscaled side: a pyramid whose level 0 is drawn over the whole displayed image, transparent where nothing
        // is computed yet (the source shows there). nullptr: the "after" side shows the source too.
        void SetAfter(std::shared_ptr<ImagePyramid const> after);
        void ReplaceAfter(std::shared_ptr<ImagePyramid const> copy); // the same pixels in other memory
        // What the "after" side shows where nothing is computed yet, in place of the source: the source with the colours to
        // come (`region` of it fills the displayed image). nullptr: the source.
        void SetAfterSource(std::shared_ptr<ImagePyramid const> source, SourceRect region);
        // Level-0 pixels [x0, x1) x [y0, y1) of the "after" pyramid changed: they go to the graphics card again. `later`: they may wait (More); until then
        // what was there stays.
        void InvalidateAfter(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, bool later = false);
        // What is laid over the pictures on their way to the graphics card (TouchShow.h): asked for each tile, and for the part of one that is to
        // change. `at` of `level` of the picture, of whose level 0 `fills` fills the displayed image. false: the picture's own pixels. Called on
        // several threads at once, during Render only.
        using Paint = PaintLayer;
        struct LaterPaint
        {
            Paint paint;          // as it is at this moment, for threads that go on with it while everything changes; empty: not now, ...
            bool nothing = false; // ... or there is nothing to be laid over any picture
        };
        // Whatever changes how a picture looks afterwards is told by Repaint or InvalidateAfter, and what was painted of it is dropped then.
        void SetPaintLater(std::function<LaterPaint()> now) { m_paintNow = std::move(now); }
        // `waits`: what Paint goes by is not all there, threads are at work on it, and the one that draws would have to wait. Then it paints roughly (Roughly, during
        // Paint only), and those pixels are made again.
        void SetPaint(Paint paint, std::function<bool()> waits = {}) { m_paint = std::move(paint), m_paintWaits = std::move(waits); }
        bool Roughly() const { return m_roughly; }
        // Another thread lays new pixels into this part of the "after" picture's level 0 from now on, until InvalidateAfter tells of them: what was painted of it is
        // neither shown before that, nor asked for. w = 0: it has ended; then the next frame goes on with it.
        void Laying(PixelRect const& part) { m_beingLaid = part; }
        // The graphics card's own way for what the sliders do, while one moves (SliderPass.h): where `ask` says that it can, Paint is not called, and the tile keeps
        // its own pixels beside those that are shown. When the slider is let go Paint makes all of them again: a few of the card's differ by more than one step.
        // `on`: where pixels of a level lie, of all that is shown, 0 to 1. `plain`: TouchShow::Plain; on several threads at once.
        struct OnCard
        {
            std::function<CardMove(ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at)> ask;
            std::function<SourceRect(ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at)> on;
            std::function<bool(ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at, std::vector<float>& rgb)> plain;
            MoveNumbers numbers;
            std::function<std::vector<CardPart>(ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at)> parts; // CardParts
        };
        void SetOnCard(OnCard way, SliderWay choice)
        {
            m_way = std::move(way);
            m_choice = choice;
            m_cardPace.Choose(m_choice, m_software);
        }
        // A slider of the options pane moves (Knots.h): each tile of the "after" picture in view is given its pictures once, and from then on every frame is mixed of them by the
        // card, in one pass with the sliders of Touch-up; under strokes the difference is laid on what is there. The tiles stay like that, whatever comes into the "after" picture
        // meanwhile, until AdjustEnds: then the exact pixels take their place, as after a move.
        struct AdjustPlace
        {
            uint64_t key = 0;
            int level = 0;
            PixelRect at;
        };
        // The tiles in view that do not have the pictures `id` (what they are made of: another one for each slider and state of the others). Empty also when there are none.
        std::vector<AdjustPlace> AdjustLacks(uint64_t id) const;
        // As ComposeKnots gives them. `shown`: how what is on screen is mixed, if it is exact now; false: that is not so, or there is no room, and the slider is left to the processor.
        bool AdjustGet(uint64_t id, AdjustPlace const& of, std::vector<std::vector<uint32_t>> const& knots, std::optional<KnotWeights> const& shown);
        // false: not by the card (now): some tile in view lacks its pictures, or is not finished itself. `shown`: as it was made; it counts for the first call.
        bool Adjust(uint64_t id, KnotWeights const& now, KnotWeights const& shown);
        bool Adjusts() const { return m_adjust.on; }
        void AdjustEnds();
        void AdjustForget(); // the pictures: the slider is left
        bool CanAdjust() const { return m_pass && !m_streamBefore && MovesOnCard(); }
        size_t CardBytes() const { return m_cacheBytes; } // of the tiles and all that is kept for them, now
        // Whether it is taken now, and whether in the last frame of this drag the processor had the larger part all the same (strokes).
        bool MovesOnCard() const { return m_way.ask && !m_passFailed && m_cardPace.Card(); }
        bool MostByProcessor() const { return m_beside; }
        // A slider is about to move: the next frame makes ready what the first move would wait for.
        void PrepareMove() { m_prepare = true; }
        // Nothing else is to be done: the same is made ready ahead, as far as there is room, so that the first move of a drag waits for nothing.
        void Idle(bool may) { m_idle = may; }
        // A slider has moved, and no frame shows it yet: false while the card lacks pixels for that. The frames until then get them, a portion each, and show the
        // picture as it was; all at once would hold the window up. (Rest: held until then, too.) Where the card does not do it there is nothing to wait for.
        bool ReadyToMove()
        {
            if (m_moving || !m_onCard || m_streamBefore) return m_hurry = false, true;
            if (!m_hurry && ShowsAll() && Lacking().empty()) return true;
            if (!m_hurry) return m_hurry = m_prepare = true, false;
            return !m_prepare && (m_hurry = false, true);
        }
        // But for a slider's own moves, and a stroke on its way, the thread that draws paints nothing: threads beside it do. Until it is there a tile shows what it
        // had: the card's picture after a move, or the pixels before those of a finished tile. What is to look different, as after a step back, changes in one frame:
        // by the card at once where it can, else once all of it is there, and after a tenth of a second whatever is there by then: where a tile has nothing yet, a
        // picture of fewer pixels is seen.
        // More: there is some left, for a later frame. Rest: a slider is held; what would look the same but for a rounding is not made then, and what its moves need is,
        // in portions of a few ms a frame.
        bool More() const { return m_more || m_soon || !m_late.empty(); }
        // How the next frame is to be asked for. Arrival: not at all, for the function of SetWake is called once, on another thread, when a frame has something to show.
        // Soon: what it waits for says nothing: in a tenth of a second.
        enum class Next
        {
            Nothing,
            Frame,
            Arrival,
            Soon
        };
        Next Asks();
        bool StateWaits() const { return m_stateFrom != 0; } // a frame in a tenth of a second is needed as well
        void Patience(double ms) { m_patience = ms; }         // for tests: that tenth
        void SetWake(std::function<void()> wake) { m_waker->wake = std::move(wake); }
        void Rest(bool held)
        {
            if (held && !m_rest) DropLate(true);
            m_rest = held;
            if (!held) m_prepare = m_hurry = false;
        }
        void Portion(double ms) { m_portion = ms; } // for tests
        void WaitForLate(bool on) { m_waits = on; } // also
        void NoThreads(bool on) { m_noThreads = on; } // also: as if none could be had
        // The next frame as it is on screen, for tests.
        void Shoot(HostImage* into, bool asItIs = false) { m_shot = into, m_asItIs = asItIs; } // else with all that is still to come
        void Budget(size_t bytes) { m_budget = bytes; } // also for tests
        // Something else is to be laid over these pixels of the layer's level 0; the picture is the same. Done when they are drawn next. `same`: they will look the
        // same but for a rounding, and may wait (More).
        void Repaint(ViewLayer layer, PixelRect const& part, bool same = false);
        // For as long as every frame has all of the picture painted anew, since a slider moves: then only what is in view is painted, nothing that the
        // upscaled side hides, and of a picture that is shown reduced by more than 1.41 the next smaller level, which has 0.7 pixels for one of the
        // screen or more. Off: the first frame makes up for all of it.
        // `down`: of the picture after that, if it has at least half a pixel for each of the screen (DragPace). On the card's way the first of these waits for
        // `down` too: it is fast enough for all pixels.
        // At the end of a move first this, then whatever changes the look: that is a change of its own, and comes in one frame.
        void Moving(bool on, bool down)
        {
            if (m_moving && !on) LeaveCard();
            if (on != m_moving) m_beside = false; // (it is asked before the first frame of the next drag)
            m_cardPace.Frame(on);
            m_moving = on, m_down = down;
        }
        // A stream of frames (the video player) drawn in place of the pyramids: `before` stretched over the displayed
        // image, `after` over it on its side of the divider (null: "before" everywhere). Each frame is one texture, uploaded
        // when it changes. ClearStream returns to the pyramids, which are kept meanwhile.
        void SetStreamFrames(std::shared_ptr<HostImage const> before, std::shared_ptr<HostImage const> after);
        void ClearStream();
        // The colour of what the picture leaves: the theme's (MainWindow::SetupViewer). The window's own backdrop
        // showed through a transparent swap chain and kept the old theme's colour until a resize.
        void SetBackground(D2D1_COLOR_F color) { m_background = color; }
        bool Streaming() const { return m_streamBefore != nullptr; }
        // How the source maps to the displayed image: `region` of the source fills displayW x displayH.
        void SetGeometry(SourceRect region, double displayW, double displayH);
        // What is left and right of the divider; Before, After: that side everywhere.
        enum class Sides { BeforeAfter, AfterBefore, Before, After };
        // Draws and presents. `dividerX` is the divider's position in physical pixels from the pane's left edge. False when
        // the graphics device was lost while presenting (it is recreated by the next Render, which the caller should ask
        // for); reported once per loss, so a device that keeps failing does not make the caller loop.
        bool Render(ViewState const& view, double dividerX, Sides sides);

        struct Stats
        {
            double renderMs = 0;   // the last Render call, presenting included
            int uploads = 0;       // tiles uploaded by it
            double uploadMs = 0;   // time spent uploading them
            int tilesDrawn = 0;
            size_t painted = 0;    // pixels that something was laid over: by Paint, or by the card
            double paintMs = 0;
            size_t onCard = 0;     // of `painted`: by the card, without Paint
            size_t adjusted = 0;   // of `onCard`: with a slider of the options pane
            size_t beside = 0;     // of `painted`: by other threads, before this frame
            double snapMs = 0, endMs = 0, presentMs = 0; // the state for other threads; the drawing sent off; shown
            double stateMs = 0;    // how long what was to change as one took until it is there, in this frame
            size_t here = 0;       // pixels that the thread that draws has painted itself, or waited for
            double cardMs = 0;     // how long it has worked for one of the last frames, 0 if none is known
            bool lighter = false;  // a quarter of the pixels: Moving's `down`
            int level = 0;         // pyramid level drawn
            size_t cacheBytes = 0; // tiles held on the graphics card
        };
        Stats const& LastStats() const { return m_stats; }

    private:
        // Two processors stay free, for the window and for whoever feeds the graphics card.
        static size_t LatePainters() { return size_t(std::clamp(int(std::thread::hardware_concurrency()) - 2, 1, 6)); }
        struct Tile
        {
            winrt::com_ptr<ID2D1Bitmap1> bitmap; // none while it is painted for the first time
            D2D1_RECT_F bordered{}; // in level pixels
            PixelRect dirty;        // in level pixels: to be painted anew, ...
            PixelRect fresh;        // ... but for this part of it, which has been since (Moving)
            PixelRect valid;        // only these pixels are of the state that is shown, w = 0: all. (Then all of the tile is `dirty`.)
            bool old = false;       // none of them are: something else has been told since
            bool later = false;     // `dirty` need not come together with that of the other tiles, ...
            bool same = false;      // ... and will look the same but for a rounding
            bool gone = false;      // its pixels are of a state that is not to be seen any more
            bool halfLaid = false;  // painted while a part was being laid into its picture: anew at once when that has ended
            uint64_t stamp = 0;     // another one whenever pixels of it are to be made anew
            uint64_t lastFrame = 0;
            size_t bytes = 0;
            // On the card's way: its own pixels, the same without sliders if it was made with some, and those that are shown: `bitmap` is these then.
            SliderPass::Picture own, plain, shown;
            struct Ahead
            {
                std::unique_ptr<uint16_t[]> pixels;
                int32_t rows = 0;
            };
            std::shared_ptr<Ahead> ahead; // so much of `plain` is made
            bool byCard = false; // some of them were made by it
            // Adjust: its pictures, and what is shown is mixed of them. `under`: what was shown before that, where strokes are.
            SliderPass::Picture knots[3], under;
            uint64_t knotsId = 0, mixed = 0; // `stamp` as it was drawn with
            bool adjusted = false;
        };
        struct Adjusting
        {
            bool on = false;
            uint64_t id = 0;
            KnotWeights now{}, shown{};
            bool begins = false; // no frame has shown it yet: all in view is as `shown` says
        };
        void FreeAdjust(Tile& tile, bool knots);
        void DrawAdjusted();
        bool RoomOnCard(size_t bytes) const;

        bool CreateDevice();
        void CreateSwapChain();
        void CreateTarget();
        void ReleaseDevice();
        // Draws `src` (its `region` filling the displayed image) through `displayToTarget`, which scales by
        // `targetScale`; `targetVisible` is the target area that needs drawing. `layer` keys the tile cache.
        void DrawLayer(ImagePyramid const& src, SourceRect const& region, uint64_t layer, D2D1_INTERPOLATION_MODE enlarge,
                       D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible);
        // `after`: the part of `targetVisible` that shows the "after" side; empty for none.
        void DrawBoth(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible, D2D1_RECT_F const& after);
        void DrawStream(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& after);
        // The texture of a stream frame, uploaded again when the frame changed or the device was recreated.
        ID2D1Bitmap1* StreamBitmap(std::shared_ptr<HostImage const> const& frame, winrt::com_ptr<ID2D1Bitmap1>& bitmap, HostImage const*& uploaded);
        // A part of a picture that is to go to the graphics card.
        struct Piece
        {
            ImagePyramid const* src = nullptr;
            SourceRect region;
            uint64_t key = 0;
            PixelRect tile, at;  // all of the tile, and the part to be uploaded
            bool hidden = false; // but for a line at the edge of the picture: as it is will do
            bool later = false, same = false; // as the tile
            bool missing = false;             // it has no pixels yet
            bool covered = false;             // nor would they be seen, below the upscale
            Pages px;
            bool painted = false;
            CardMove move;
            std::vector<CardPart> parts;
            bool done = false; // it is there, by the card
            bool rest = false; // a part of one that is, with strokes: by the processor
            bool Strokes() const { return std::any_of(parts.begin(), parts.end(), [](CardPart const& c) { return c.strokes; }); }
            size_t Count() const { return size_t(at.w) * size_t(at.h); }
        };
        Piece PieceOf(uint64_t key) const; // all of a tile; src is nullptr when it has no picture
        // Of the tiles [tx0, tx1] x [ty0, ty1] of a level what is not there as it is to be shown; `seen`: what of the level is in view.
        // (`toTarget`: of the level)
        bool Covered(uint64_t layer, ImagePyramid const& src, SourceRect const& region, HostImage const& lv, PixelRect const& at, D2D1_MATRIX_3X2_F const& toTarget) const;
        void FindPieces(ImagePyramid const& src, SourceRect const& region, uint64_t layer, int level, uint32_t tx0, uint32_t ty0, uint32_t tx1, uint32_t ty1,
                        PixelRect const& seen, D2D1_MATRIX_3X2_F const& toTarget);
        // A piece that can wait, while threads paint it. They have `part`, and nothing else of it.
        struct Late
        {
            std::shared_ptr<LatePart> part;
            uint64_t key = 0, stamp = 0;
            PixelRect tile;
            winrt::com_ptr<ID2D1Bitmap1> bitmap; // `px` on the graphics card
            bool together = false, same = false;
            bool failed = false; // it cannot go there
            bool Done() const { return part->done; }
            bool Failed() const { return failed || part->failed; }
        };
        void MakePieces();
        enum class Wait
        {
            No,
            NotNow,
            Nothing,
            Yes
        };
        Wait CanWait(); // whether other threads may paint something of this frame
        Late Order(Piece const& piece, bool state);
        bool Ordered(Piece const& piece) const; // already, as the tile is now
        void PaintLate(std::vector<Piece>& pieces);
        void NothingDrawn();
        bool BeingLaid(uint64_t key, PixelRect const& at) const;
        void MakeAsBefore(std::vector<Piece>& pieces);
        void DropShown(); // m_shownPaint
        void Hand(std::vector<std::shared_ptr<LatePart>> gone); // to a thread: to free large memory takes its time
        void TakeLate();
        bool Arrived() const; // a frame now would get on with it
        void ByCard();
        void GiveUpState();
        Tile* Awaits(Late const& late); // nullptr: it is of no use any more
        void DropLate(bool same); // what no tile waits for any more; `same`: and what may wait for the end of a drag
        void MakeNow(std::vector<Piece>& pieces, bool exactly = false);
        bool Spent(); // the portion of this frame
        void MovePieces(std::vector<Piece>& pieces);            // what of them the card can do
        bool Asked(Piece& piece) const;
        bool DrawOnCard(std::vector<Piece*> const& pieces);
        bool Ready(Piece const& piece, Tile& tile, bool whole, bool own = true); // its textures for that
        void MakePlain(std::vector<Piece*> const& pieces);
        bool MakePlainAhead(Piece const& piece, Tile& tile); // the same by this thread alone, some rows in each frame. false: not all yet
        bool PrepareTiles(bool ahead = false); // false: some are left
        std::vector<Piece> Lacking() const;    // the tiles in view that the first move of a drag would have to make something for
        bool ShowsAll() const;                 // the last frame had a tile, with something in it, for all that the next one is to show
        void Changed(Tile& tile, PixelRect const& here, bool later, bool same); // these pixels of it are to be made anew
        void DropPlain();
        void Free(Tile& tile, bool plain, bool own); // of what the card has for the next move
        void LeaveCard();
        void FreeCard();
        static void Shown(Tile& tile, PixelRect const& at); // these pixels are of the state that is to be shown now, but perhaps for a rounding, ...
        static void Done(Tile& tile, PixelRect const& at);  // ... and exact
        bool ReadTarget(HostImage& out);
        // This part of the displayed image, which goes from 0 to 1. (By the pixels in memory; not where the card does not have them yet.)
        bool AfterHides(SourceRect const& part) const;
        // Pixels of a level that are in no frame of a drag: the upscaled side is over them.
        bool Hidden(uint64_t layer, ImagePyramid const& src, SourceRect const& region, HostImage const& level, PixelRect const& at) const;
        void ReplaceLayer(uint64_t layer, ImagePyramid const* was, ImagePyramid const* now);
        void DropLayer(uint64_t layer); // its cached tiles
        void Trim();

        winrt::Microsoft::UI::Xaml::Controls::SwapChainPanel m_panel{nullptr};
        winrt::com_ptr<ID3D11Device> m_d3d;
        winrt::com_ptr<ID2D1Factory1> m_factory;
        winrt::com_ptr<ID2D1Device> m_d2d;
        winrt::com_ptr<ID2D1DeviceContext> m_ctx;
        winrt::com_ptr<IDXGISwapChain1> m_swapChain;
        winrt::com_ptr<ID2D1Bitmap1> m_target;
        winrt::com_ptr<ID2D1Bitmap1> m_intermediate;
        D2D1_SIZE_U m_intermediateSize{};
        uint32_t m_width = 1, m_height = 1;
        float m_scaleX = 1, m_scaleY = 1;

        std::shared_ptr<ImagePyramid const> m_source;
        std::shared_ptr<ImagePyramid const> m_after;
        SourceRect m_region{};
        std::shared_ptr<ImagePyramid const> m_afterSource;
        SourceRect m_afterSourceRegion{};
        double m_displayW = 0, m_displayH = 0;
        std::shared_ptr<HostImage const> m_streamBefore, m_streamAfter;
        winrt::com_ptr<ID2D1Bitmap1> m_streamBeforeBitmap, m_streamAfterBitmap;
        HostImage const* m_streamBeforeUploaded = nullptr; // the frame in each texture
        HostImage const* m_streamAfterUploaded = nullptr;
        Paint m_paint;
        std::function<bool()> m_paintWaits;
        bool m_roughly = false;
        PixelRect m_beingLaid;
        bool m_looked = false; // this frame has seen what is painted beside
        bool m_moving = false, m_down = false;
        std::vector<Piece> m_pieces;
        Adjusting m_adjust;
        double m_patience = 100;
        double m_stateFrom = 0; // since then something waits to change as one
        bool m_finding = false; // DrawLayer draws nothing, it only finds the pieces
        bool m_repaint = false; // some of what is there is to be painted anew
        OnCard m_way;
        SliderWay m_choice = SliderWay::Automatic;
        CardPace m_cardPace;
        std::unique_ptr<SliderPass> m_pass;
        bool m_passFailed = false; // until there is another device
        bool m_software = false;   // the device is a program on the processor
        bool m_onCard = false;     // this frame
        bool m_beside = false, m_prepare = false;
        bool m_rest = false, m_more = false, m_soon = false;
        double m_portion = 5, m_portionFrom = 0; // ms
        bool m_hurry = false;                    // a move waits for what is prepared
        bool m_idle = false;
        bool m_other = true; // a picture or its place is another since the last frame, and has no tiles yet
        bool m_waits = false, m_noThreads = false;
        uint64_t m_stamp = 0;
        std::function<LaterPaint()> m_paintNow;
        std::vector<Late> m_late;
        struct Waker
        {
            std::atomic<bool> wanted{false};
            std::function<void()> wake;
        };
        std::shared_ptr<Waker> m_waker = std::make_shared<Waker>();
        std::optional<D2D1_RECT_F> m_coveredPart; // of the target: nothing of the source is seen there
        Beside m_latePainters{LatePainters(), [] { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL); },
                              [](std::thread& t, bool late) { SetThreadPriority(t.native_handle(), late ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_BELOW_NORMAL); }};
        HostImage* m_shot = nullptr;
        bool m_asItIs = false;
        std::optional<LaterPaint> m_framePaint; // CanWait
        std::optional<LaterPaint> m_shownPaint; // by which what is on screen was painted, while nothing waits to change as one
        bool m_shownKnows = true; // ... and it knows every part of the "after" picture that is there
        bool m_drew = false;                    // a picture of this frame is drawn: what changes together waits for the next one
        int m_complete[4] = {-1, -1, -1, -1}; // of each layer the level that was drawn last without a gap
        Team m_painters{8};
        std::unordered_map<uint64_t, Tile> m_tiles;
        size_t m_cacheBytes = 0, m_budget = 256ull << 20; // on the graphics card: more than that is only what is in view
        uint64_t m_frame = 0;
        D2D1_COLOR_F m_background{0, 0, 0, 1};
        bool m_deviceLostReported = false; // Render has returned false for a loss and no frame has been presented since
        Stats m_stats;
    };
}
