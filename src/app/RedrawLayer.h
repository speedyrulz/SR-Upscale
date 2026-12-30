// What has been redrawn of one job's result (Redraw.h), as those see it that read its pixels through Compose.h: the viewer, the file, the clipboard,
// the second pass of 16x. They get it with the operations (PostOptions::redrawn), so that all of a picture has the same. It never changes: another
// stroke or one more drawing makes another one. Any thread.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "Engine.h"
#include "LayBack.h"
#include "Redraw.h"
#include "RedrawRun.h"
#include "SmallFaces.h"

namespace srup_app
{
    class RedrawLayer
    {
    public:
        struct Piece
        {
            std::shared_ptr<RedrawPlace const> place;
            RedrawnCutPtr drawn; // nullptr: not there yet
            RedrawKey key;       // what that is known again by
            uint64_t stroke = 0; // of which one (TouchAction::hash); 0: of small faces
            bool failed = false; // it could not be drawn: the upscale stays there
        };
        struct Of // what it was made for
        {
            std::wstring wish;                       // in words of the caller's: another layer has others
            std::vector<uint64_t> strokes;           // all of the Restore brush, but for those that cannot be drawn
            std::shared_ptr<SmallFaces const> faces; // whose windows are the last pieces
            size_t off = 0;                          // so many strokes cannot be drawn here (RedrawWish::off), ...
            size_t tooLarge = 0;                     // ... and so many want too much at once
        };
        // Of this job and no other: broad tones are taken from its tiles. What was worked out for `before` of the pieces that stay is not worked out again.
        RedrawLayer(EngineJob const& job, std::vector<Piece> pieces, Of of = {}, RedrawLayer const* before = nullptr);
        // The same with one more drawing; nullptr: with one that failed.
        RedrawLayer(RedrawLayer const& before, size_t piece, RedrawnCutPtr drawn);

        uint64_t JobId() const { return m_job; }
        Of const& For() const { return m_of; }
        std::vector<Piece> const& Pieces() const { return m_pieces; }
        size_t Done() const;   // so many drawings are there, ...
        size_t Failed() const; // ... with those that failed, which are so many
        bool Whole() const { return Done() == m_pieces.size(); }
        // Those of the small faces, in the order of their windows. nullptr: it is not there.
        std::vector<RedrawnCutPtr> Faces() const;
        // The faces for the record of a picture that has this layer: those whose drawings are in it. Nothing: none is.
        std::optional<SmallFaces> FacesDrawn() const;
        std::optional<SmallFaces> FacesSettled() const; // once it is whole, those with other windows for some (Settled). Nothing: none needs one
        size_t FacesRebuilt() const; // how many of them are laid back: not those of a window that came out as haze, ...
        size_t FacesLeft() const;    // ... which are these
        size_t PlacesDrawn() const;  // those of strokes whose drawing is in the picture
        size_t PlacesOutOfFocus() const; // those of strokes whose enlarged drawing was haze, and which got the plain one
        // Whether it can be seen: its drawing is there, and each tile that the upscale under its whole window depends on. Before that the upscale is shown.
        bool Ready(EngineJob const& job, size_t piece) const;
        // Where a piece lies in the result, a small face's whole window; and what may change with this tile, now that it is there: of the pieces that it was
        // the last one for.
        srup_rect Reach(size_t piece) const;
        std::vector<srup_rect> ReadyWith(EngineJob const& job, int32_t tile) const;
        std::vector<int32_t> const& TilesOf(size_t piece) const { return m_slots[piece]->tiles; } // that it waits for
        // Where it changes anything in a part of the result now: around the heads, for the windows are many times that, and lie over each other.
        std::vector<srup_rect> In(EngineJob const& job, srup_rect const& region) const;
        // Lays what is ready onto `rgb`, that part of the upscale, whose rows are `stride` floats apart. Any part gives the pixels of the whole.
        EngineError LayOnto(EngineJob const& job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel = nullptr) const;
        // Where a picture that was composed of `job` with `before` has to be composed again to be as with `now`. (With one of another job everything
        // that is drawn: what it lies on can be another.) nullptr: none.
        static std::vector<srup_rect> Differ(RedrawLayer const* before, RedrawLayer const* now, EngineJob const& job);

    private:
        struct Slot // what is worked out of a piece, by the first who needs it
        {
            std::vector<int32_t> tiles; // those it waits for
            std::atomic<bool> there{false};
            std::mutex lock;
            bool made = false;
            std::vector<LayFit> fit; // none: a drawing that is not used
        };
        EngineError Fit(EngineJob const& job, size_t piece, srup_cancel* cancel) const;
        void AddChanges(size_t piece, srup_rect const& within, std::vector<srup_rect>& to) const; // the pixels that a piece changes, once it is Ready
        uint64_t m_job = 0;
        int32_t m_scale = 1;
        PixelSize m_size; // of the result
        Of m_of;
        std::vector<Piece> m_pieces;
        std::vector<std::shared_ptr<Slot>> m_slots; // one for each; with one more drawing the others keep theirs
    };

    // The same pixels, and few more, in fewer rectangles: those that lie over each other or close by become one, none with a side above `most`.
    std::vector<srup_rect> Joined(std::vector<srup_rect> rects, int32_t most);

    // What is to be redrawn of a job's result: here, and only here, the strokes and the small faces become places.
    struct RedrawAsk
    {
        std::vector<TouchActionPtr> actions;     // the touch-up's
        TouchPlace place;                        // how the job's picture lies on the photo
        Redrawer::Signal signal;                 // for RedrawMethod::Blurred; without a file such a stroke is left out
        std::shared_ptr<SmallFaces const> faces; // nullptr: none
        std::wstring settings;                   // MainWindow::JobKeyBase, for KeyOf
        std::wstring wish;
    };
    // With the drawings that `before` and the store have. `tooLarge`: the strokes that want too much at once, and are left out too. Tens of milliseconds:
    // not on the UI thread.
    std::shared_ptr<RedrawLayer const> LayerFor(EngineJob const& job, RedrawAsk const& ask, RedrawLayer const* before, RedrawStore& store,
                                                std::vector<TouchActionPtr>* tooLarge = nullptr);
}
