// The order of work in a run (UI design 3.3, "files in parallel"): files are decoded ahead and their results
// written behind while the GPU works on one file, with at most `slots` files in flight together. A file is in
// flight from the start of its decoding until its result is written; each one holds its tiles in host memory.
// Plain C++ with no threads of its own: the window reports what finished and carries out what Pump() asks for.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace srup_app
{
    class RunPipeline
    {
    public:
        enum class Action { Prepare, Run, Finish };
        struct Step
        {
            Action action;
            uint64_t id = 0; // 0 for Finish
        };

        // A new run over `ids`, in this order (the queue's).
        void Start(std::vector<uint64_t> ids);
        void Clear();

        // A run that is shared with a rented GPU (SplitRun.h) begins with the pictures only this PC can do and gets others as it goes. While
        // it is held open it does not finish. Append: at the end; one that has failed or was removed before is run again, one under way is
        // left alone (false).
        void HoldOpen(bool open) { m_open = open; }
        bool Append(uint64_t id);
        // Whether it has room for another file and none left that it could take.
        bool Wants(size_t slots) const;

        // What to do now: decode the next files while there is room, give the next decoded file to the GPU when it is
        // free (in queue order: a file decoded early waits for the ones before it), and Finish once, when every file
        // has been run and written. `slots` may change between calls; below 1 counts as 1.
        std::vector<Step> Pump(size_t slots);

        // Reports.
        void Prepared(uint64_t id, bool ok); // decoded and its job made, or could not be read
        void Reprepare(uint64_t id);         // a Run asked for went back to decoding (its settings changed): Prepare it again
        void RunEnded(uint64_t id, bool ok, bool writing); // the GPU is free; the result is being written, or nothing to write
        void Written(uint64_t id);           // the result is on disk (or failed to be written)
        void Removed(uint64_t id);           // taken out of the queue before it reached the GPU

        uint64_t Running() const { return m_running; }
        bool InFlight(uint64_t id) const;
        size_t InFlightCount() const;
        bool Active() const { return m_active; }

    private:
        enum class State { Pending, Preparing, Ready, Failed, Removed, Running, Writing, Done };
        std::vector<uint64_t> m_ids;
        std::unordered_map<uint64_t, State> m_state;
        size_t m_runPos = 0;      // m_ids before it have gone to the GPU (or were skipped)
        size_t m_prefetchPos = 0; // m_ids before it have been asked to be prepared
        size_t m_writing = 0;
        uint64_t m_running = 0;
        bool m_active = false;
        bool m_open = false;
    };
}
