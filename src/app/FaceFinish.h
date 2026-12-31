// "Small face fix" from the finished upscale: a window is cut from the 4x upscale of the photo, enlarged 2x and drawn again at that size. (Until 0.5.0
// it was cut from the photo, and small faces came out with staring or doubled eyes.) Here is what that needs beside RedrawRun.h: the settings of the two
// jobs, which tiles of the 4x upscale lie under a window, and how a head is made to fit in as it is laid back: as soft as the picture it lies in, and with
// its grain. Plain C++ without WinRT; the command line does the same with it.
#pragma once

#include <srup.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "LayBack.h"
#include "Redraw.h"

namespace srup_app
{
    inline constexpr int32_t kSourceScale = 4;      // of the upscale that a window is cut from: for a 2x result an upscale of its own, of which only some tiles are made
    inline constexpr int32_t kSourceCreativity = 8; // of the presets of that scale: how freely the window is drawn, whatever Creativity the user has set
    inline constexpr RedrawSteps kSourceSteps{2, 1};
    // `settings`: of the photo's upscale, with scale 4, in tiles, and without a signal (Redrawer::Start), as the 4x upscale beside a 2x result has them.
    // Those of the drawing. `timestep`: that of kSourceCreativity (srup_get_timesteps, list 4).
    srup_job_settings DrawingOf(srup_job_settings settings, float timestep);

    // The part of the 4x upscale that a window's enlargement reads: some pixels more than the window, where there are any. `photo`: the size of the photo.
    PixelRect SourcePart(PixelRect const& cut, PixelSize photo);
    // `part`: its pixels as 8-bit RGB, rows without a gap. The window from it, twice as large.
    std::vector<uint8_t> EnlargedSource(std::vector<uint8_t> const& part, PixelRect const& at, PixelRect const& cut);
    // The tiles of the 4x upscale that those pixels depend on. `tile`: srup_grid_tile.
    std::vector<int32_t> SourceTiles(srup_grid const& grid, PixelRect const& cut, PixelSize photo, decltype(&srup_grid_tile) tile);
    // What a drawing is known again by: beside a 2x result all of the photo that those tiles see (`grid`: of the 4x upscale), ...
    RedrawKey KeyOfTiles(uint8_t const* rgb, PixelSize photo, PixelRect const& cut, srup_grid const& grid, std::wstring const& settings, decltype(&srup_grid_tile) tile);
    // ... and of a 4x result the pixels themselves: a stroke somewhere else makes another upscale, but mostly the same one here.
    RedrawKey KeyOfSource(std::vector<uint8_t> const& part, PixelRect const& cut, PixelSize photo, std::wstring const& settings);

    // The drawing at 8x of the photo, as it is kept (RedrawnCut): its picture at the size of the result, and for 2x what FitFaces needs at 4x.
    // Also whether it is haze. Gives its FineShare. `scale`: 2 or 4.
    double KeepDrawing(FloatImage const& large, std::vector<uint8_t> const& part, PixelRect const& at, PixelRect const& cut, int32_t scale, RedrawnCut& out);

    struct FaceSteps // tests leave some out
    {
        bool softness = true, grain = true;
        bool rows = true, ground = true; // whether lines that the drawing alone has are taken out, and the picture's own background is kept
        bool whole = false; // LayWindow::whole
    };
    struct PlainPart // of the plain upscale, before anything is laid on it
    {
        PixelRect at;       // in pixels of the result: FinishPart, or more
        float const* rgb = nullptr;
        size_t stride = 0;  // in floats
    };
    // What FitFaces reads of the plain upscale: the window, and for the grain what is around it. `size`: of the result.
    PixelRect FinishPart(RedrawPlace const& place, int32_t scale, PixelSize size);
    // A window with small faces, ready to be laid on (LayOn). Of one drawn from the photo it is FitWindow of FaceWindowOf, and no more. Else each head is made as
    // soft as the picture there, loses lines that only the drawing has, is laid on where it changes something, and gets the grain. The place
    // of a stroke with Clear loses such lines and gets the grain, too, but by the stroke's own shape: no softer, and all of it is laid on. Nothing: nothing of it is laid on. The same whatever else is laid beside it, and on any thread.
    std::optional<LayFit> FitFaces(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale, PixelSize size, PlainPart const& plain, FaceSteps const& steps = {});
}
