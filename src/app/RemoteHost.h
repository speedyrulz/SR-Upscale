// Upscaling on a rented GPU, the Windows side: what RemoteRun is made with, the vast.ai key, the folder in which rentals are
// noted, and the choice between vast.ai and its stand-in (RemoteFake.h). For the window and the Settings dialog.
//
// The choice is the environment variable SRUP_REMOTE_BACKEND, read once. With the stand-in nothing here opens a connection,
// starts ssh or reads the key. A start with the variable set has a window of its own (InstanceKey in SingleInstance.h), with
// TEST in its title: it never ends up in an open window that rents for real.
#pragma once

#include <filesystem>
#include <functional>
#include <string>

#include "RemoteRun.h"
#include "VastWin.h"

namespace srup_app
{
    enum class RemoteMode
    {
        Real,   // the variable is not set, or empty
        Test,   // "fake"
        Refused // anything else: a typing error must not rent anything, so nothing can be rented
    };
    RemoteMode RemoteBackend();
    // Whether there is a key; it is not kept. Test: Found. Refused: None.
    VastKeyState RemoteKey();
    // Whether a rental is noted on the disk: from before a machine is asked for until it is surely gone. It does not open the
    // journal, so it works beside a run and beside another copy of the application. True also when the folder cannot be read. Refused: whether a real one is noted.
    bool RemoteJournalHasRentals();
    // With the stand-in, or Refused: whether a real rental is noted. It may be one of another window that rents for real. Only the
    // disk is read. Real: false, since the search for leftovers tells of them.
    bool RemoteRealRentalNoted();
    // The folder of the records of the runs (RunRecord.h); the stand-in has its own. It may not exist yet. Empty: Windows does not
    // name the place.
    std::filesystem::path RemoteRecordsFolder();
    // True once, for the first result, with the stand-in and its word "nomemory": the import is to fail as if the PC were out of
    // memory. Always false for real, and when Refused. Any thread.
    bool RemoteImportFails();
    // Deletes the SSH keys that a crash left behind. It may wait for the disk: for a background thread.
    void CleanRemoteLeftovers();

    // What RemoteRun is made with. Once per process: it makes the only journal, which is locked from the first search for
    // leftovers, or the first rental, until the last copy of what this returns is gone.
    RunHost MakeRemoteHost(std::function<void()> notify);

    struct RemoteKeyTest
    {
        VastError error; // KeyRejected also when there is no key, or `key` cannot be one
        VastAccount account;
    };
    // Tries the key at vast.ai; an empty one: the stored one. It can take minutes when vast.ai asks for patience, and `stop` ends
    // it sooner: for a background thread. Also during a run: it does not touch the journal.
    RemoteKeyTest TestRemoteKey(std::string key, VastStop const& stop);
}
