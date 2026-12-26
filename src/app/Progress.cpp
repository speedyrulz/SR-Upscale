#include "Progress.h"

#include <algorithm>

namespace srup_app
{
    ProgressCount CountProgress(std::vector<ProgressFile> const& files, bool sizesPending)
    {
        ProgressCount p;
        for (ProgressFile const& f : files)
        {
            int64_t const tiles = std::max<int64_t>(0, f.tiles);
            int64_t const tilesDone = std::clamp<int64_t>(f.tilesDone, 0, tiles);
            p.total += tiles + 1;
            switch (f.stage)
            {
            case ProgressFile::Stage::Upscaling:
                p.done += tilesDone;
                p.tilesLeft += tiles - tilesDone;
                p.workLeft += double(tiles - tilesDone) * std::max(0.0, f.tileWeight);
                p.writeAhead = p.writeAhead || f.writes;
                break;
            case ProgressFile::Stage::Writing:
                p.done += tiles;
                p.writeAhead = true;
                break;
            case ProgressFile::Stage::Done: p.done += tiles + 1; break;
            }
        }
        p.known = !sizesPending && p.total > 0;
        return p;
    }

    ProgressFile PreviewProgress(int64_t first, int64_t firstDone, int64_t inView, int64_t inViewDone, int64_t leftOut)
    {
        ProgressFile f;
        f.tiles = first + std::max(inViewDone, inView - leftOut); // the view may have moved since they were left out
        f.tilesDone = firstDone + inViewDone;
        return f;
    }

    int64_t PreviewRoom(uint64_t free, uint64_t reserve, uint64_t tileBytes)
    {
        uint64_t const spare = free > reserve ? free - reserve : 0;
        return std::max<int64_t>(64, int64_t(spare / std::max<uint64_t>(1, tileBytes)));
    }

    double SecondsLeft(ProgressCount const& p, double secondsPerTile, double secondsPerWrite)
    {
        double s = std::max(0.0, secondsPerTile) * p.workLeft;
        if (p.writeAhead) s += std::max(0.0, secondsPerWrite);
        return s;
    }
}
