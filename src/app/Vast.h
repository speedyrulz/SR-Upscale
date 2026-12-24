// The vast.ai client of remote upscaling: finds offers, ranks them by what a job would cost, rents one machine, waits until
// it can be reached, destroys it for certain, and finds what an earlier run left behind.
// Plain C++ without Windows or WinRT: the connection, the clock and the folder are given by the caller (VastWin.h has the
// connection), so it can be tested against a made-up vast.ai. Every call blocks: use it from one worker thread.
//
// A forgotten machine costs money, so three rules hold everywhere:
//   - a label is on the disk before a machine is asked for (VastJournal), and stays there until the machine is surely gone;
//   - an answer that is not clear never counts as "not rented" or "gone";
//   - nothing is destroyed whose label, read from the server, is another than the rental's own. No function takes a bare ID.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace srup_app
{
    // ---- the connection and the clock ----------------------------------------------------------------------------

    struct VastReply
    {
        enum class State
        {
            NotSent, // surely nothing reached the server
            Unknown, // the request may have been received, and carried out: a timeout, a dropped line, a reply cut short
            Answered // `status` and the whole `body`
        };
        State state = State::NotSent;
        int status = 0;
        std::string body;
        std::string error; // the system's text when not answered (UTF-8), never with the key
    };

    // Sends one request to https://console.vast.ai with the account's key, which only the transport knows. It must not
    // follow redirects or send a request twice, and it returns soon after `cancel` is set.
    class VastTransport
    {
    public:
        virtual ~VastTransport() = default;
        virtual VastReply Call(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& cancel) = 0;
    };

    class VastClock
    {
    public:
        virtual ~VastClock() = default;
        virtual int64_t NowMs() = 0;       // never goes back
        virtual int64_t UnixSeconds() = 0; // the wall clock
        virtual void Sleep(int64_t ms) = 0;
    };

    class VastSystemClock : public VastClock
    {
    public:
        int64_t NowMs() override;
        int64_t UnixSeconds() override;
        void Sleep(int64_t ms) override;
    };

    // ---- errors --------------------------------------------------------------------------------------------------

    struct VastError
    {
        enum class Kind
        {
            None,
            Cancelled,
            BadRequest,   // the caller's values make no sense (`text` names the one)
            Network,      // no answer
            Busy,         // too many requests, also after waiting
            KeyRejected,  // the key is wrong or lacks a permission
            NoCredit,     // guessed from the status or the words of the answer: its exact form is not known
            NotFound,
            Rejected,     // another refusal
            Server,       // a fault of vast.ai
            BadReply,     // an answer that cannot be understood
            IgnoredList,  // the list of ignored machines cannot be read: nothing is searched or rented without it
            Journal,      // the rental could not be noted down: nothing was rented
            OpenRental,   // the journal names a machine that may still be running: look for leftovers first
            NoOffer,      // no candidate is within what was confirmed, or left
            Taken,        // the offers tried were gone
            Unclear,      // the rental may or may not have gone through, and no machine with its label was found
            StartTimeout, // the machine was not reachable in time
            StartFailed,  // it stopped, went offline, disappeared or reports errors
            WrongMachine, // not the machine or the label that was asked for
            PriceChanged  // it costs more than confirmed
        };
        Kind kind = Kind::None;
        int status = 0;   // of the HTTP answer, when there was one
        std::string text; // the server's or the system's words, cut and without control characters: for details, not a message
        explicit operator bool() const { return kind != Kind::None; }
    };

    // Trims a key as pasted. False when it is empty, too long or has characters that cannot be in a header.
    bool CleanVastKey(std::string& key);

    // ---- limits and ignored machines -----------------------------------------------------------------------------

    struct VastLimits
    {
        double maxPerHour = 0.50; // dollars
        double maxPerRun = 2.00;
        double minReliability = 0.98;
        bool datacenterOnly = false;
        int idleMinutes = 15; // without contact before the machine destroys itself; at least 5
        std::filesystem::path ignoredFile;    // empty: none. A file that is named must be readable
        std::vector<uint64_t> ignoredByHand;
    };

    // Every whole number in the text, whatever is around it, and numbers with separated thousands ("140,914") joined as
    // well as in parts: a number too many only blocks one more machine. Sorted, without duplicates.
    // False for a text that is not UTF-8 (or another code page) or UTF-16 with its mark.
    bool ReadVastIgnored(std::string_view bytes, std::vector<uint64_t>& ids);
    // The file's numbers and those by hand. With an error `ids` is empty and must not be used.
    VastError LoadVastIgnored(VastLimits const& limits, std::vector<uint64_t>& ids);

    // ---- the job, offers and the estimate ------------------------------------------------------------------------

    struct VastJob
    {
        int pictures = 1;
        int64_t tiles = 0;
        double bytesUp = 0;    // the pictures, sent to the machine
        double bytesDown = 0;  // the results, sent back
        double modelBytes = 0; // the machine downloads these itself
        double userUpMbit = 0, userDownMbit = 0; // the user's own line, Mbit/s; 0: not known, a modest line is assumed
        double modelFactor = 1; // time per tile compared to the INT8 4B model
    };

    struct VastNeeds
    {
        VastJob job;
        int gpuRamMiB = 0;
        int diskGb = 30;
        int maxMinutes = 240; // the run's time limit: the host's contract must last at least that long
    };

    struct VastEstimate
    {
        double tileSeconds = 0;
        double seconds = 0; // from renting to destroying
        double cost = 0;    // dollars, traffic included
        double traffic = 0; // the traffic's part of it
    };

    struct VastOffer
    {
        int64_t id = 0;
        int64_t machine = 0;
        std::string gpuName, location;
        int gpuRamMiB = 0;
        int diskGb = 0;        // what the price includes, and what is rented
        double perHour = 0;    // dollars, with the disk
        double reliability = 0;
        double dlperf = 0;     // vast.ai's score for deep learning
        double downMbit = 0, upMbit = 0;         // the machine's line
        double downPerGb = 0, upPerGb = 0;       // dollars for what the machine downloads and uploads
        double contractSeconds = 0;
        bool datacenter = false;
        VastEstimate estimate;
        bool overRunLimit = false;  // the estimate is above the limit per run
        bool overTimeLimit = false; // the estimate is longer than the run's time limit
    };

    // Approximate, and a little pessimistic.
    VastEstimate EstimateVast(VastJob const& job, VastOffer const& offer);
    // What a run has cost: the time since renting and the bytes the machine has downloaded and uploaded.
    double VastCostSoFar(VastOffer const& offer, double seconds, double bytesIn, double bytesOut);
    // The offers of a search reply that meet every condition, whatever the server filtered, the cheapest estimate first.
    // An entry with a missing or odd field is left out. False when the reply is not a list of offers.
    bool ReadVastOffers(std::string_view reply, VastNeeds const& needs, VastLimits const& limits, std::vector<uint64_t> const& ignored,
                        std::vector<VastOffer>& offers);

    // ---- the journal ---------------------------------------------------------------------------------------------

    // One rental as noted on the disk.
    struct VastEntry
    {
        std::string label; // "srup-<install>-<random>"
        int64_t offer = 0, machine = 0;
        double perHour = 0; // as confirmed
        int64_t time = 0;   // when it was asked for, unix seconds
        int64_t id = 0;     // the instance; 0: not known, so there may or may not be a machine
        int64_t missingSince = 0; // id 0: the first complete list without the label
    };

    // One small file per rental, named by its label, so that a damaged file still says which machine to look for, and two
    // copies of the application cannot overwrite each other's notes. A file goes away when its machine is surely gone.
    // The install ID, which marks this copy's machines, has a file of its own.
    class VastJournal
    {
    public:
        explicit VastJournal(std::filesystem::path folder) : m_folder(std::move(folder)) {}
        virtual ~VastJournal() = default;

        // Virtual for the tests.
        virtual bool Open(); // makes the folder and the install ID when they are missing
        virtual bool Entries(std::vector<VastEntry>& entries); // false when the folder cannot be read
        virtual bool Save(VastEntry const& entry);             // on the disk when it returns true
        virtual bool Close(std::string const& label);
        std::string NewLabel() const;
        bool OurPrefix(std::string_view label) const; // of this install
        // Damaged files met so far; their contents were copied to "<name>.damaged".
        std::vector<std::filesystem::path> const& Damaged() const { return m_damaged; }

    protected:
        std::string m_install;

    private:
        void SetAside(std::filesystem::path const& file);

        std::filesystem::path m_folder;
        std::vector<std::filesystem::path> m_damaged;
    };

    // ---- the client ----------------------------------------------------------------------------------------------

    // A machine of ours, or one that may exist. Only the client makes them.
    class VastRental
    {
    public:
        std::string const& Label() const { return m_entry.label; }
        int64_t Id() const { return m_entry.id; } // 0: not known
        int64_t Machine() const { return m_entry.machine; }
        double PerHour() const { return m_entry.perHour; }
        int64_t Since() const { return m_entry.time; }

    private:
        friend class VastClient;
        explicit VastRental(VastEntry entry) : m_entry(std::move(entry)) {}
        VastEntry m_entry;
        bool m_ownReply = false; // the ID is from the answer to our own request
        bool m_seen = false;     // the server has shown it
    };

    struct VastSsh
    {
        std::string host; // letters, digits, '.', '-' and ':' only, not starting with '-'
        int port = 0;
    };

    struct VastAccount
    {
        std::optional<double> credit; // not known when the key may not read the account
        std::optional<bool> canPay;
    };

    struct VastStart
    {
        std::vector<VastOffer> candidates; // from Search, in the order to try
        double confirmedPerHour = 0;       // what the user agreed to: no candidate above either is rented
        double confirmedTotal = 0;
        VastLimits limits;
        std::string image;        // with its digest: "ghcr.io/speedyrulz/srup-worker@sha256:..."
        std::string sshPublicKey; // one line, as in a .pub file
        int maxMinutes = 240;          // then the machine destroys itself
        int firstContactMinutes = 30;  // the same without any contact
        int machines = 2;              // a machine that does not start is destroyed and another one tried
        bool despiteOpenRental = false; // the user knows that an earlier machine may still be running
    };

    struct VastStarted
    {
        VastError error;
        // Without an error: the machine. With one: a machine that may still be running, or nothing when none is.
        std::optional<VastRental> rental;
        VastOffer offer;
        std::vector<VastSsh> ssh; // how to reach it, the direct way first
    };

    struct VastDestroyed
    {
        enum class Outcome
        {
            Destroyed,    // confirmed by the server
            NotConfirmed, // it may still be running; the journal keeps it
            NotOurs       // the machine with this ID has another label, and none has ours: nothing was destroyed
        };
        Outcome outcome = Outcome::NotConfirmed;
        VastError last; // the latest trouble on the way
    };

    struct VastLeftovers
    {
        // Set: the search is not complete, so an empty list below does not mean that there is nothing.
        VastError error;
        std::vector<VastRental> running;
        std::vector<VastRental> possible; // noted, not found and not surely gone (with an error: every noted one)
        struct Other
        {
            int64_t id = 0;
            std::string label;
        };
        std::vector<Other> elsewhere; // machines of SR Upscale on another PC, or of a lost install ID: Destroy refuses them
    };

    class VastClient
    {
    public:
        VastClient(VastTransport& transport, VastClock& clock, VastJournal& journal) : m_transport(transport), m_clock(clock), m_journal(journal) {}

        VastError TestKey(VastAccount& account, std::atomic<bool> const& cancel);
        VastError Search(VastNeeds const& needs, VastLimits const& limits, std::vector<VastOffer>& offers, std::atomic<bool> const& cancel);

        // Rents a machine and waits until it runs. Whatever goes wrong, and when cancelled, it is destroyed before this
        // returns: after a cancel that can take a few minutes when vast.ai does not answer.
        VastStarted Start(VastStart const& request, std::atomic<bool> const& cancel);

        // Tries for `forMs` and at least once. Only `abandon` ends it earlier.
        VastDestroyed Destroy(VastRental const& rental, int64_t forMs, std::atomic<bool> const* abandon = nullptr);

        // For the application's start, and when a rental is open. It also returns the machine of a run under way.
        VastLeftovers FindLeftovers(std::atomic<bool> const& cancel);

    private:
        struct Instance;
        enum class Look { Gone, Present, Unreadable };

        bool Wait(int64_t ms, std::atomic<bool> const& cancel); // false when cancelled
        VastReply CallPaced(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& cancel);
        Look LookAt(int64_t id, Instance& instance, VastError& error, std::atomic<bool> const& cancel);
        VastError List(std::vector<Instance>& all, std::atomic<bool> const& cancel);
        VastError Rent(VastStart const& request, size_t& next, int64_t avoid, std::optional<VastRental>& rental, VastOffer& offer,
                       std::atomic<bool> const& cancel);
        VastError FindUnclear(VastRental& rental);
        VastError WaitUntilReady(VastStart const& request, VastRental& rental, std::vector<VastSsh>& ssh, std::atomic<bool> const& cancel);

        VastTransport& m_transport;
        VastClock& m_clock;
        VastJournal& m_journal;
    };
}
