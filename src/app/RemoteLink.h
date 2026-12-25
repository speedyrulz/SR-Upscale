// The bytes between the application and the worker on a rented machine, whatever carries them: SSH (SshLink.h), or a stand-in
// in the tests. Plain C++, no Windows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "Vast.h" // VastStop

namespace srup_app
{
    // One connection. One thread may read while another writes.
    class RemotePipe
    {
    public:
        virtual ~RemotePipe() = default; // closes it
        // Waits for at least one byte. 0: the connection has ended.
        virtual size_t Read(std::span<uint8_t> into) = 0;
        // Waits until everything is taken. False: the connection has ended, and any part may have arrived.
        virtual bool Write(std::span<uint8_t const> bytes) = 0;
        // Ends it, from any thread and more than once: a Read or Write under way returns soon.
        virtual void Close() = 0;
        // Once it has ended: why, as far as known (UTF-8, for the user), or empty.
        virtual std::string Problem() = 0;
    };

    // Makes connections to one machine, one after the other.
    class RemoteLink
    {
    public:
        enum class Failure
        {
            None,
            NotReady,   // nobody answers yet, or the connection was refused or lost: worth trying again
            HostKey,    // the machine shows another key than before: never go on
            Rejected,   // it does not accept our key; just after the start that may only be too early
            NoProgram,  // ssh.exe or ssh-keygen.exe is missing or does not start: trying again does not help
            Cancelled
        };

        virtual ~RemoteLink() = default;
        // Starts the worker's `connect` on the machine. A pipe returned here is not yet known to work: the greeting shows it,
        // and LastFailure says more when the pipe ends before that.
        virtual std::unique_ptr<RemotePipe> Connect(VastStop const& stop) = 0;
        // Of the latest connection: why it could not be made, or ended before a byte arrived.
        virtual Failure LastFailure() = 0;
        // The text to it (UTF-8, technical), or empty.
        virtual std::string LastProblem() = 0;
    };
}
