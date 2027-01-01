// A new touch-up is a new job, but most of its tiles are made of the same pixels as before: those it takes over from the job whose place it takes.
// The others of that job stay here for a while, for undo and redo: a job of the photo as it was has them again, without the graphics card.
// The engine compares what a tile was made of (srup_job_take_tile), so a wrong one is never taken. Plain C++; thread-safe.
#pragma once

#include "Engine.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace srup_app
{
    class TileStore
    {
    public:
        using Tile = std::shared_ptr<srup_tile const>;
        static constexpr uint64_t kMost = uint64_t(1) << 30; // bytes: about 170 tiles
        // For a computer with so much memory: an eighth of it. A stroke can change a whole picture, and at 4x that is 100 to 400 MB each time.
        static constexpr uint64_t MostFor(uint64_t memory) { return memory / 8 > kMost ? memory / 8 : kMost; }
        explicit TileStore(uint64_t most = kMost) : m_most(most) {}

        struct Taken
        {
            std::vector<int32_t> before; // of the job before: these tiles
            std::vector<Tile> kept;      // of those here: these
            int32_t alike = 0;           // and so many that are not quite the same took something of the job before (EngineJob::GoOn)
        };
        // Gives `job`, which has just been made and which nobody uses yet, each tile that would come out the same: of `before` (nullptr: none), else of
        // those here, or of the one whose tiles it keeps outside a mask (EngineJob::Before). `settings`: all that the tiles were made with but for the photo (JobKeyBase); tiles of other settings are not offered, for
        // a job without tiles takes those of any model.
        Taken Fill(EngineJob& job, EngineJob const* before, std::wstring const& settings) const;
        // The job so filled has taken the place of `before`: that one's other tiles are kept, and those from here no longer.
        void Replace(EngineJob const& before, Taken const& taken, std::wstring const& settings);
        void Trim(uint64_t most); // bytes: the oldest go first
        void Clear() { Trim(0); }
        uint64_t Bytes() const;

    private:
        struct Kept
        {
            int32_t index;
            std::wstring settings;
            Tile tile;
            uint64_t bytes;
        };
        uint64_t const m_most;
        mutable std::mutex m_lock;
        std::deque<Kept> m_kept; // the newest last
    };
}
