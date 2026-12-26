// One run on a rented machine, from the confirmed offer to the destroyed machine: joins the vast.ai client (Vast.h), the
// connection (RemoteLink.h) and the session (RemoteSession.h) for a user interface. Plain C++ without Windows or WinRT.
//
// Money and results:
//   - From the moment a machine is asked for, every way out of a run leads through one function that destroys it and has the
//     server confirm that. While it is not confirmed, State().unsettled names the machine, it is tried again every minute as
//     long as the application runs, nothing else is rented, and the journal keeps it for the next start.
//   - Every picture that was taken gets exactly one last event: Done, Failed or NotDone. A result that has arrived is told.
//
// Threads: every function may be called from any thread, the user interface's above all, and returns at once, except
// Shutdown and the destructor. Those two must not be called from `notify` or another callback: they wait for them. No callback
// is called, copied or freed with a lock held. All waiting is done on threads of the controller. Nothing here is a text for the user:
// RunProblem has the kind, and technical words for a detail line. Keys are not seen here at all.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "RemoteLink.h"
#include "RemoteSession.h"
#include "RunRecord.h"
#include "Vast.h"

namespace srup_app
{
    // ---- errors --------------------------------------------------------------------------------------------------

    enum class RunError
    {
        None,
        // of the controller
        Cancelled, // a search or a picture, on request; a run of which all pictures were
        Stopped,   // the run, by Stop or Shutdown
        CostLimit, // the rest does not fit into the confirmed total
        TimeLimit, // or into the machine's time
        NotSaved,  // the owner did not answer a Done in time
        NoKey,     // no key for vast.ai
        SshKeys,   // no key pair could be made; nothing was rented
        MachineGone,    // vast.ai does not know the machine any more
        MachineStopped, // it does not run any more: the host is offline, or the balance is used up
        Internal,       // out of memory, or an error of the system
        // VastError::Kind
        BadRequest, Network, Busy, KeyRejected, NoCredit, NotFound, VastRejected, VastServer, VastBadReply, IgnoredList, Journal,
        JournalInUse, OpenRental, NoOffer, OffersTaken, RentUnclear, StartTimeout, StartFailed, WrongMachine, PriceChanged, OtherKey,
        // RemoteEnd
        HostKey, NoSshProgram, SshRejected, NoConnection, WorkerVersion, WorkerProtocol, ModelDownload, ModelLoad, DeviceLost,
        MachineOutOfMemory, EngineFailing, NoProgress, WorkerRestarts, WorkerRefused,
        // RemoteFailure: of one picture
        NoPixels, PictureSettings, PictureTooLarge, PictureOutOfMemory, PictureEngine, PictureDamaged, PictureEndsWorker, NoMemoryHere,
        PictureRefused
    };

    struct RunProblem
    {
        RunError kind = RunError::None;
        int status = 0;   // of vast.ai's HTTP answer
        std::string code; // the worker's
        std::string text; // technical, for details
        explicit operator bool() const { return kind != RunError::None; }
    };

    // Its name as above, for technical texts: "NoConnection".
    char const* RunErrorName(RunError error);

    // ---- what is given -------------------------------------------------------------------------------------------

    // A key pair for one rental.
    struct RunSsh
    {
        std::string publicKey;
        // The connection to the machine with these addresses. It may outlive this struct and must keep the pair itself. Called
        // on a thread of its own: while it does not return, the machine is watched and destroyed all the same.
        std::function<std::unique_ptr<RemoteLink>(std::vector<VastSsh> const& addresses)> link;
    };

    struct RunHost
    {
        // Called on a thread of the controller, for each operation, so that a new key is used at once. Null: there is no key.
        std::function<std::unique_ptr<VastTransport>()> transport;
        // The same, before each rental. Nothing: `problem` says why.
        std::function<std::optional<RunSsh>(std::string& problem)> ssh;
        std::shared_ptr<VastJournal> journal; // nothing else may use it
        VastClock* clock = nullptr;           // null: the system's. Read from several threads; must outlive the controller
        // An event waits after there was none: take them until Next returns false. Called from any thread, also from within the
        // functions below and until the destructor has returned: what it uses must live that long. It must not wait for anything.
        std::function<void()> notify;
        RemoteOptions session;
        int64_t saveMs = 10 * 60000; // for the owner's answer to a Done, since its last answer
        // After Stop, for results on their way: so long without a piece of one, and in all. After a limit the first is twice as
        // long, and the limit itself, less what the end takes, is the other.
        int64_t stopFetchMs = 30000, stopFetchMostMs = 3 * 60000;
        // The folder for a text file about each run that asked for a machine (RunRecord.h). It is made when needed, and the
        // last 20 files are kept. The mark of a run under way is there too. Empty: none are written.
        std::filesystem::path records;
        std::string version; // the application's, for the records
        bool test = false;   // the records say that nothing was really rented
    };

    struct RunPicture
    {
        uint64_t id = 0; // the owner's; not 0, and not one that the run still has
        int64_t tiles = 0; // to foresee its time; 0: not known
        RemotePicture picture;
    };

    struct RunRequest
    {
        std::vector<VastOffer> offers;     // from a Quote, the one to use first. Others stand in when it is gone or does not work
        double confirmedPerHour = 0;       // what the user agreed to, each at most the limit. The estimate of an offer must fit into
        double confirmedTotal = 0;         // the total, or it is not rented; a run that reaches the total ends
        VastLimits limits;
        std::string image;                 // with its digest
        RemoteLoad load;
        double modelBytes = 0;             // which the machine downloads
        int maxMinutes = 0;                // then the machine destroys itself. 0: from the offers' estimates, 60 to 240
        std::vector<RunPicture> pictures;
    };

    // ---- what comes back -----------------------------------------------------------------------------------------

    enum class RunPhase
    {
        Idle,
        Looking,    // the key test, the leftovers, the search
        Preparing,  // the key pair
        Renting,    // from here on it may cost money
        Starting,   // `detail`: vast.ai's words
        Connecting, // `detail`: why there is no connection yet, once that is known
        Loading,    // `detail`: the stage and the file; `done` of `total` bytes
        Working,
        Fetching,   // the run ends: only results on their way are waited for
        Destroying  // also while a callback of the owner's has not returned after it: RunState::rented says whether it is gone
    };

    struct RunMachine
    {
        int64_t id = 0; // 0: not known; there may or may not be a machine
        std::string label;
        int64_t machine = 0;
        double perHour = 0;
        int64_t since = 0; // unix seconds; 0: not known
        RunProblem last;   // why it is not confirmed gone
    };

    struct RunState
    {
        RunPhase phase = RunPhase::Idle;
        bool running = false; // a run is under way, until its Ended
        bool taking = false;  // Add would take a picture
        std::string detail;   // technical. After Loading began and while `connected` is false: why the connection was lost
        int64_t done = 0, total = 0;
        // Of the run, or of the last one.
        VastOffer offer;        // with the machine's own price if that is higher
        int64_t machineId = 0;  // 0: none, or not known
        std::string label;
        bool rented = false;    // a machine of the run is there, or may be; false once it is confirmed gone
        bool connected = false;
        bool welcomed = false; // the machine asked for last was connected at least once, and so has told about its watchdog
        RemoteMachine::Watchdog watchdog = RemoteMachine::Watchdog::Unknown; // CannotDestroyItself (RemotePlan.h) says when to warn
        double seconds = 0;     // since the first machine was asked for, until the last one was gone
        double cost = 0;        // dollars, of all its machines, traffic included; rather too much than too little
        double limit = 0;
        int machines = 0;       // asked for
        size_t waiting = 0, working = 0, unsaved = 0, finished = 0, failed = 0, notDone = 0; // pictures
        RunProblem end;         // why it ended, as in Ended
        // When the first machine was given up for another: why, and which one. They stay until the next run, however this one ends.
        RunProblem firstFault;
        VastOffer firstOffer;
        // Machines that should be gone and are not confirmed to be. They may cost money. One whose `last` is OtherKey is tried
        // again only on request, or with another key; Forget gives it up.
        std::vector<RunMachine> unsettled;
    };

    // Names one Done, of one run: only the controller makes them.
    class RunTicket
    {
    public:
        RunTicket() = default; // of nothing

    private:
        friend class RemoteRun;
        RunTicket(uint64_t p, uint64_t n) : picture(p), number(n) {}
        uint64_t picture = 0, number = 0;
    };

    struct RunEvent
    {
        enum class Kind
        {
            None,
            Changed,    // State() has another phase, connection or list
            // `interrupted`: a run of an earlier start was cut off, by a crash or the PC's end. At most once, with the first request that
            // needs the notes of rentals (FindLeftovers, Destroy, Forget, Start), and before its answer
            Interrupted,
            // Answers. `request` is what the call returned; `problem`
            KeyTested,  // `account`
            Leftovers,  // `leftovers`. With a problem the search is not complete
            Quote,      // `offers`, the cheapest estimate first; `ignored` machines were read from the list
            Forgotten,  // `machine`, its label at least; with a problem nothing was changed
            Destroyed,  // `machine`; with a problem it is not confirmed and stays in State().unsettled. Also, with `request` 0, when an
                        // unsettled one is gone at last
            // Of `picture`
            Uploading,  // `done` of `total` parts, `bytes`
            Queued,
            Running,    // `done` of `total` tiles
            Downloading,
            Done,       // `result`. Answer with Saved or SaveFailed, and `ticket`
            Failed,     // `problem`
            NotDone,    // it goes back to waiting; `problem`: why the run ended, or Cancelled
            // Of the run
            Watchdog,   // `watchdog`: the machine cannot destroy itself, or does not say whether it can (Unknown); that is up to this application alone
            // The last one of a run, and no `pixels` is called after it: `problem`, `confirmed`. None: every picture is done or
            // has failed, but for those that were cancelled; Cancelled: they all were
            Ended
        };
        Kind kind = Kind::None;
        uint64_t request = 0;
        uint64_t picture = 0;
        int64_t done = 0, total = 0, bytes = 0;
        RemoteResult result;
        RunTicket ticket;
        RunProblem problem;
        VastAccount account;
        VastLeftovers leftovers;
        std::vector<VastOffer> offers;
        size_t ignored = 0;
        RunMachine machine;
        RemoteMachine::Watchdog watchdog = RemoteMachine::Watchdog::Unknown;
        OpenRun interrupted;
        bool confirmed = false; // no machine of the run is left
    };

    enum class RunStart
    {
        Ok,
        Busy,       // a run or a destruction is under way
        Unsettled,  // a machine of before may still be running
        BadRequest, // no offer, no picture, two with the same id, no price
        Closing
    };

    enum class RunAdd
    {
        Taken,     // the run has it, and it will have its last event
        NotTaken,  // there is no run, or it is ending. In the second case Start still says Busy: keep the picture until Ended
        Duplicate  // the run has one with this id, or it is 0
    };

    // ---- the controller ------------------------------------------------------------------------------------------

    class RemoteRun
    {
    public:
        explicit RemoteRun(RunHost host);
        // Shutdown, and then waits for the threads: together at most about 20 seconds, if the connection keeps its promise to
        // stop when told, and no call of `pixels`, `transport`, `ssh` or `link` takes longer.
        ~RemoteRun();
        RemoteRun(RemoteRun const&) = delete;
        RemoteRun& operator=(RemoteRun const&) = delete;

        // These four are done one after the other and answered by an event with the number returned. 0: not now, because of a
        // run. A new one replaces one of the same kind that is not answered yet: that one ends as Cancelled.
        uint64_t TestKey(std::shared_ptr<VastTransport> with = {}); // `with`: for a key that is not the host's yet
        uint64_t FindLeftovers();                                   // for the application's start, and after OpenRental
        uint64_t Search(VastNeeds needs, VastLimits limits);
        // Machines of a Leftovers event that the user wants gone, running or possible. One event for each; never replaced.
        // A machine asked for again before its event has one for the later number. The earlier number has its own only when it
        // was tried for that, and is not gone.
        uint64_t Destroy(std::vector<VastRental> machines);
        // The unsettled ones again, now and for longer, each with its event. Those that a Destroy is to try yet, or tries, are
        // left to it. False: there are none. During a run too, once its own try has failed: Ended waits for callbacks of the
        // owner's that have not returned, and meanwhile the machine is tried again as at any other time.
        bool DestroyAgain();
        // The user says that a machine rented with another vast.ai key is gone (VastRental::OtherKey, or OtherKey in `unsettled`): its
        // note goes, and it is not tried again. One Forgotten event for each; never replaced. It checks when it is its turn: with
        // the key that rented it the answer is OpenRental, since that key can tell; without a key NoKey. 0: not now, because of a run.
        uint64_t Forget(std::string label);

        // Rents and works. A second machine is tried when the first does not work, nothing was computed, and it is confirmed gone.
        // What is not taken stays as it was: only Ok moves from `request`, and only Taken from `picture`.
        RunStart Start(RunRequest&& request);
        RunAdd Add(RunPicture&& picture);
        // False: the run does not have it any more, or its result is here already and Done comes, or has come.
        bool Cancel(uint64_t picture);
        // The answer to Done, either is final: SaveFailed gives the result up for good, on the machine too. When all pictures are
        // done and answered, the machine is destroyed. After Ended an answer is not needed: it only moves the picture from
        // `unsaved` to `finished` or `failed` in State. Once the next run has begun, those of the one before do nothing.
        // `onDisk`: whether it is in a file. If one is only in memory, or this is not said, `interrupted` has no number: the user may
        // save it later, and nobody counts that.
        void Saved(RunTicket done, std::optional<bool> onDisk = {});
        void SaveFailed(RunTicket done);
        // Ends the run and destroys the machine. Results on their way are waited for as RunHost says, unless `atOnce`, which may
        // also follow later. Without a connection it may come back in that time: the machine then tells what it has done.
        // A run that is trying to destroy its machine goes on with that.
        void Stop(bool atOnce = false);

        RunState State() const;
        // The next event, waiting up to `waitMs` of real time for it. Progress not taken in time is replaced by the newer one.
        bool Next(RunEvent& event, int64_t waitMs = 0);

        // For the application's exit: stops at once, waits up to `waitMs` of real time until the machine is confirmed gone, then
        // gives that up within seconds: the journal has the machine for the next start. Nothing is begun after it. Events can
        // still be taken: results that arrived are among them. True: no machine is left. False: one may be, or a callback of the
        // owner's has not returned; `rented` and `unsettled` of State tell which.
        bool Shutdown(int64_t waitMs = 12000);

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };

    // The time limit of a machine for a run that is estimated to take so long.
    int RunMinutes(double estimatedSeconds);
}
