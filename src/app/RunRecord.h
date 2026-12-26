// A small text file about each rented run, so that a run that went wrong can be understood, and sent to somebody, afterwards:
// what was rented, how it went, and why it ended. Plain C++ without Windows or WinRT.
//
// It never holds the name or the path of a picture, a key, a user name or an address. What others say (ssh, vast.ai, the
// worker) may contain any of these: it goes through Redacted, all of it, always.
//
// A record must never disturb a run: nothing here throws, and the disk is used by a thread of its own, which nobody waits for
// except as long as they say. What cannot be written is left out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace srup_app
{
    // Foreign text for a record, on one line: without paths, addresses, names of computers and files, and anything that looks
    // like a key. It rather takes out too much, but the words of the usual errors stay. At most `most` bytes, cut between
    // characters.
    std::string Redacted(std::string_view text, size_t most = 300);

    class RunRecord
    {
    public:
        static constexpr size_t kFiles = 20;         // kept: the latest
        static constexpr size_t kBytes = 64 << 10;   // of one, but for its last lines
        static constexpr size_t kLineBytes = 1000;

        // Nothing is made or looked at yet. An empty folder: nothing is ever written.
        explicit RunRecord(std::filesystem::path folder);
        ~RunRecord(); // waits up to a second for the disk
        RunRecord(RunRecord const&) = delete;
        RunRecord& operator=(RunRecord const&) = delete;

        // These may be called from any thread and return at once. The times are unix seconds.
        // Begins a new file: "run-20261225-202154-0f3a9c.txt", its time in UTC. The oldest ones go.
        void Begin(int64_t time) noexcept;
        // Another line, on the disk soon after. `last`: it belongs to the end of the run and is written even if the file is full.
        void Write(int64_t time, std::string_view line, bool last = false) noexcept;

        // Waits until everything is written or given up. False: not within that time.
        bool Wait(int64_t ms) noexcept;

    private:
        struct State;
        std::shared_ptr<State> m_state; // its thread's too, which may be left behind when the disk does not answer
    };
}
