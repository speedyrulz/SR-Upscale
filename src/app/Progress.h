// The progress bar and time left of a run, counted from its files, and of the preview (plain C++, unit tested).
#pragma once

#include <cstdint>
#include <vector>

namespace srup_app
{
    // One file of a run, as the progress counts it.
    struct ProgressFile
    {
        enum class Stage
        {
            Upscaling, // waiting, being read or upscaled: tilesDone of tiles
            Writing,   // every tile done, the result being written
            Done,      // written, kept for Save as, skipped or failed: nothing left to do
        };
        Stage stage = Stage::Upscaling;
        int64_t tiles = 0;     // 0 when not known yet (or none)
        int64_t tilesDone = 0;
        bool writes = false;   // its result is written when it is upscaled (saving automatically)
        double tileWeight = 1; // one tile's cost against a 1024 x 1024 tile (fitted tiles: by their area)
    };

    struct ProgressCount
    {
        // One unit per tile, and one per file for its end (written, or kept for Save as): the bar is full only when
        // every file is done, not when the last tile is.
        int64_t done = 0, total = 0;
        int64_t tilesLeft = 0;
        double workLeft = 0;     // the tiles left, each weighed by its file's tileWeight
        bool writeAhead = false; // a result is still to be written
        bool known = false;      // false: the sizes are still being read, the bar shows activity instead of a value
    };

    ProgressCount CountProgress(std::vector<ProgressFile> const& files, bool sizesPending);

    // The preview, counted as a file of a run is: the tiles in view, `leftOut` of them not to be made for want of memory, and of 16x
    // (`first`) every tile of the first pass before them.
    ProgressFile PreviewProgress(int64_t first, int64_t firstDone, int64_t inView, int64_t inViewDone, int64_t leftOut);

    // How many tiles the preview may add with `free` bytes of memory, of which `reserve` stay for other programs. 64 (half a
    // gigabyte at most) in any case.
    int64_t PreviewRoom(uint64_t free, uint64_t reserve, uint64_t tileBytes);

    // The time left in seconds: the weighed tiles left at the measured seconds per 1024 x 1024 tile, plus one write when one is ahead (the
    // writes of earlier files run while later files are upscaled, so only the last one adds to the time). A write time
    // of 0 (none measured yet) adds nothing.
    double SecondsLeft(ProgressCount const& p, double secondsPerTile, double secondsPerWrite);
}
