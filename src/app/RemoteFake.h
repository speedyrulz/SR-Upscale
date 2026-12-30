// The stand-in for vast.ai and its machines, for trying the application at no cost (SRUP_REMOTE_BACKEND=fake, see
// RemoteHost.h) and for the tests: an account in memory, and machines whose worker speaks the real protocol and only enlarges
// the pictures. RemoteRun, RemoteSession and the vast.ai client are the real ones. No connection is made and no key is read.
//
// What comes from it cannot be taken for the real thing: the GPUs, the model and the VAE are named TEST, and broad diagonal
// stripes lie over every result. Plain C++ without Windows.
#pragma once

#include <filesystem>
#include <memory>
#include <string_view>

#include "RemoteRun.h"

namespace srup_app
{
    class RemoteFake
    {
    public:
        // What goes wrong.
        struct Script
        {
            bool taken = false;       // the first offer asked for is gone
            bool cut = false;         // each machine drops the connection once, in its first picture
            bool nodestroy = false;   // a machine cannot be destroyed for 7 minutes from the first try
            bool leftover = false;    // a machine of an earlier start is there
            bool slow = false;        // a tile takes 3 seconds
            bool slowline = false;    // each result takes 8 seconds more to come
            bool failpicture = false; // the second picture of each machine fails
            bool nostart = false;     // the first machine reports that it has exited: another one is rented
            bool nomodel = false;     // the first machine cannot load the model: another one is rented
            bool nowatchdog = false;  // no machine can destroy itself: they say that they have no key for it
            bool nocredit = false;    // renting is refused for lack of credit
            bool unclear = false;     // the reply to the first rental is lost, and its machine never shows up: an hour passes until
                                      // that is certain
            bool dead = false;        // the first machine loses the connection for good once its first picture is saved
            bool otherkey = false;    // a machine is noted that was rented with another key, and this one does not show it. The note
                                      // stays for the next start, until it is forgotten
            bool mutewatchdog = false; // no machine says whether it can destroy itself
            bool nomemory = false;     // this PC has no memory to import the first result (RemoteImportFails); Upscale imports it again
            bool published = false;    // the machines are as the published worker (kWorkerImage), which is older than this application: they
                                       // give its number, take no picture with a field that it does not know, and each part of a result
                                       // has a brightness of its own (OwnTone), as the tiles of a model have
        };
        static Script ReadScript(std::string_view words); // comma-separated, as in SRUP_REMOTE_FAKE; others mean nothing

        // `clock`: null: the system's. It must outlive this and all that is made here; the rest of it may outlive this.
        explicit RemoteFake(Script script, int tileMs = 150, VastClock* clock = nullptr);
        ~RemoteFake();
        RemoteFake(RemoteFake const&) = delete;
        RemoteFake& operator=(RemoteFake const&) = delete;

        std::unique_ptr<VastTransport> Transport();
        RunSsh Ssh(); // no real key; the link leads to the worker of the machine with the address
        // A real journal in this folder. When it is opened, the machines noted there are in the account again, as those of an
        // earlier start are, and with `leftover` one more that is not noted.
        std::shared_ptr<VastJournal> Journal(std::filesystem::path folder);

        int Rented() const;  // so far, here
        int Running() const; // now, those of an earlier start too

        // Whether a pixel of a result of this size lies on a stripe.
        static bool OnStripe(int x, int y, int width, int height);
        // With `published`: how much of its brightness a pixel of a result has.
        static float OwnTone(int x, int y);
        static constexpr int kPublishedApi = 1011;

    private:
        class Account;
        class AccountTransport;
        class NotedJournal;
        std::shared_ptr<Account> m_account;
    };
}
