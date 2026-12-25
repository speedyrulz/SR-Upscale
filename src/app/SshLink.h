// The connection to a rented machine (RemoteLink.h) through Windows' own ssh.exe, started hidden, and the key pair made for
// one rental. The private key is never read by the application and never in a text.
//
// Each pair has a folder of its own, "srup-ssh-<random>", which is also ssh's current folder: ssh gets only bare file names,
// so no path has to survive its option parser (spaces, '%', letters outside ASCII).
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "RemoteLink.h"

namespace srup_app
{
    // For the tests only: what replaces the real thing. An empty member replaces nothing.
    struct SshTest
    {
        std::wstring ssh, keygen;        // full paths
        std::vector<std::string> before; // arguments in front of ssh's own
        std::string user, command;       // on the machine
        std::filesystem::path local;     // instead of the folders of the Windows user
    };

    // An ed25519 key pair without passphrase, deleted with this object, together with the host key noted beside it. It is
    // for one rental and does not outlive the application: a machine of an earlier start is only destroyed.
    class SshKeys
    {
    public:
        // In a new folder that only the current user can read: ssh refuses a key others can read. It is under
        // %LOCALAPPDATA%\SRUpscale\ssh, which no OneDrive or other sync carries away, as it may a portable folder. Where
        // that cannot be used (a drive without rights such as FAT or exFAT, a network drive, a path too long for ssh, a
        // folder that is not writable), under `root`, then in the temp folder. Null: `problem` says why (UTF-8).
        static std::shared_ptr<SshKeys> Make(std::filesystem::path const& root, std::string& problem, SshTest const& test = {});
        ~SshKeys();
        SshKeys(SshKeys const&) = delete;
        SshKeys& operator=(SshKeys const&) = delete;

        std::string const& PublicKey() const { return m_public; } // one line, for vast.ai
        std::filesystem::path const& Folder() const { return m_folder; }

    private:
        SshKeys() = default;
        std::filesystem::path m_folder;
        std::string m_public;
        void* m_lock = nullptr; // a file held open: this folder is in use
    };

    // Deletes what a crashed run left in the places Make uses: only our own file names in folders with our own kind of name,
    // and none that a running copy of the application uses. For the application's start.
    void CleanSshLeftovers(std::filesystem::path const& root, SshTest const& test = {});

    // As ssh.exe names itself ("OpenSSH_for_Windows_9.5p1, ..."); empty: it is missing or does not start.
    std::string SshVersion();

    // Each Connect tries one address: the one that worked last, at first the first; after a failure the next one.
    // The machine's host key is the one of the first connection that got through (a byte arrived, or the worker's `connect`
    // ran and said why it ended). From then on no other is accepted, whichever address shows it.
    class SshLink : public RemoteLink
    {
    public:
        SshLink(std::shared_ptr<SshKeys const> keys, std::vector<VastSsh> addresses, SshTest test = {});
        ~SshLink() override;

        // Does not wait for the connection. Close ends ssh at once: what was written last may not arrive.
        std::unique_ptr<RemotePipe> Connect(VastStop const& stop) override;
        Failure LastFailure() override;
        std::string LastProblem() override; // also when Connect returned nothing

        struct State;

    private:
        std::shared_ptr<State> m_state; // shared with the pipes
    };

    // ---- parts, for the tests ----
    std::wstring QuoteArgument(std::wstring const& argument); // for CreateProcess
    bool UsableSshAddress(VastSsh const& address);
    std::vector<std::string> SshArguments(VastSsh const& address, bool pinned, SshTest const& test = {});
    // Why ssh ended before a byte arrived, from its exit code and the last lines of its error output.
    RemoteLink::Failure SshFailure(uint32_t exitCode, std::vector<std::string> const& lines);
    std::string CleanSshLine(std::string const& bytes); // valid UTF-8 without control characters
}
