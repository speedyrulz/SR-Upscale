// The vast.ai client of remote upscaling: finds offers, ranks them by what a job would cost, rents one machine, waits until
// it can be reached, destroys it for certain, and finds what an earlier run left behind.
// Plain C++ without Windows or WinRT: the connection, the clock and the folder are given by the caller (VastWin.h has the
// connection), so it can be tested against a made-up vast.ai. Every call blocks: use it from one worker thread.
//
// A forgotten machine costs money, so three rules hold everywhere:
//   - a label is on the disk before a machine is asked for (VastJournal), and stays there until the machine is surely gone;
//   - an answer that is not clear never counts as "not rented" or "gone";
//   - nothing is destroyed whose label, read from the server, is another than the rental's own. No function takes a bare ID.
// Another key may belong to another account, which shows none of the machines of the first: for a rental made with another key
// than the one in use, that a machine is not there says nothing (VastEntry::key).
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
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

    // When to stop waiting: as soon as one of its flags is set. Without flags: never.
    class VastStop
    {
    public:
        VastStop() = default;
        VastStop(std::atomic<bool> const& flag) : m_first(&flag) {}
        VastStop(std::atomic<bool> const* first, std::atomic<bool> const* second) : m_first(first), m_second(second) {}
        explicit operator bool() const { return (m_first && *m_first) || (m_second && *m_second); }

    private:
        std::atomic<bool> const* m_first = nullptr;
        std::atomic<bool> const* m_second = nullptr;
    };

    // Sends one request to https://console.vast.ai with the account's key, which only the transport knows. It must not
    // follow redirects or send a request twice, and it returns soon after `stop` says so.
    class VastTransport
    {
    public:
        virtual ~VastTransport() = default;
        virtual VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) = 0;
        // Tells the key from another one, and does not tell the key: 16 hex digits of a hash. The same for the same key, always,
        // since it is noted on the disk. Empty: not known.
        virtual std::string KeyMark() const { return {}; }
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
            InUse,        // another copy of the application has the journal: nothing is rented, searched for or destroyed
            OpenRental,   // the journal names a machine that may still be running: look for leftovers first
            NoOffer,      // no candidate is within what was confirmed, or left
            Taken,        // the offers tried were gone
            Unclear,      // the rental may or may not have gone through, and no machine with its label was found
            StartTimeout, // the machine was not reachable in time
            StartFailed,  // it stopped, went offline, disappeared or reports errors
            WrongMachine, // not the machine or the label that was asked for
            PriceChanged, // it costs more than confirmed
            OtherKey      // it was rented with another key, and this one does not show it: that does not say that it is gone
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

    // Every whole number in the text, whatever is around it, and numbers whose digits are separated in groups of two or
    // three ("140,914", "140_914", "1 40 914") joined as well as in parts: a number too many only blocks one more machine.
    // Sorted, without duplicates.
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
        int64_t idTime = 0; // when the ID became known, unix seconds
        bool seen = false;    // the server has shown the machine; before that, "no such instance" may only mean "not yet"
        bool deleted = false; // not seen, but the server has accepted to destroy it
        int64_t looks = 0;    // complete looks in a row that did not show it (not seen: since it was deleted)
        int64_t missingSince = 0; // id 0: the first of them, unix seconds
        bool tried = false;   // not seen: the server has answered a request to destroy it, if only that it knows no such machine
        bool foreign = false; // id 0: the server has shown the ID we had with another label, so it is nothing to touch
        bool unreadable = false;  // not stored: the file is there but cannot be read now, so only the label is known
        std::string key;      // VastTransport::KeyMark of the key that rented it, or that has shown it since. Empty: not known, as in
                              // a note of an older version: then every key counts as the right one
    };

    // One small file per rental, named by its label, so that a damaged file still says which machine to look for. A file
    // goes away when its machine is surely gone. The install ID, which marks this copy's machines, has a file of its own.
    // One process at a time has the journal, from Open until the object or the process ends: two copies of the application
    // would each rent a machine, or take the other's for a leftover.
    class VastJournal
    {
    public:
        explicit VastJournal(std::filesystem::path folder) : m_folder(std::move(folder)) {}
        virtual ~VastJournal();
        VastJournal(VastJournal const&) = delete;
        VastJournal& operator=(VastJournal const&) = delete;

        // Virtual for the tests.
        virtual VastError Open(); // makes the folder and the install ID when they are missing. InUse or Journal
        virtual bool Entries(std::vector<VastEntry>& entries); // false when the folder cannot be read
        virtual bool Save(VastEntry const& entry);             // on the disk when it returns true; never over an unreadable file
        virtual bool Close(std::string const& label);
        std::string NewLabel() const;
        bool OurPrefix(std::string_view label) const; // of this install
        // Damaged files met so far; their contents were copied to "<name>.damaged".
        std::vector<std::filesystem::path> const& Damaged() const { return m_damaged; }

        // Since when this process knows of a rental, by the clock that nobody can put forward: `nowMs` the first time.
        int64_t KnownSince(std::string const& label, int64_t nowMs) { return m_known.try_emplace(label, nowMs).first->second; }
        void KnowFrom(std::string const& label, int64_t nowMs) { m_known[label] = nowMs; }

        // Close, for a machine that is surely gone. A copy of its rental that is still around must not bring the entry back.
        bool CloseGone(std::string const& label)
        {
            m_gone.insert(label);
            return Close(label);
        }
        bool WasGone(std::string const& label) const { return m_gone.count(label) != 0; }

    protected:
        std::string m_install;

    private:
        void SetAside(std::filesystem::path const& file);

        std::filesystem::path m_folder;
        std::vector<std::filesystem::path> m_damaged;
        std::map<std::string, int64_t> m_known;
        std::set<std::string> m_gone;
        int m_lock = -1; // the lock file, open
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
        int64_t Since() const { return m_entry.time; } // when it was asked for: it may cost money from then on
        // Of FindLeftovers: rented with another key than the one that searched, which does not show it. Destroy can do nothing
        // with this key, and more searches with it tell nothing new. Only the user can say that it is gone (Forget).
        bool OtherKey() const { return m_otherKey; }

    private:
        friend class VastClient;
        explicit VastRental(VastEntry entry, bool otherKey = false) : m_entry(std::move(entry)), m_otherKey(otherKey) {}
        VastEntry m_entry;
        bool m_otherKey = false;
        bool m_ownReply = false; // the ID is from the answer to our own request
        int64_t m_askedMs = 0;   // the same moment as Since, by the clock that nobody can put forward
    };

    // What Start is doing, told on its thread.
    struct VastEvent
    {
        enum class Kind
        {
            Renting,      // asks for `offer` next. `rental` has the label that the machine will have, and no ID
            Rented,       // `rental` costs money, since `time`
            Waiting,      // `text`: vast.ai's status of the machine
            Destroying,   // `rental`
            TryingAnother // the machine is gone, and another one is next
        };
        Kind kind;
        VastOffer const& offer;
        VastRental const* rental = nullptr;
        int64_t time = 0; // unix seconds
        std::string text{};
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
        std::function<void(VastEvent const&)> events; // may be empty
    };

    struct VastStarted
    {
        VastError error;
        // Without an error: the machine. With one: a machine that may still be running, or nothing when none is.
        std::optional<VastRental> rental;
        VastOffer offer; // `perHour`: as offered, or what the machine says if that is more
        std::vector<VastSsh> ssh; // how to reach it, the direct way first
        bool direct = false;      // there is a direct way, and not only vast.ai's proxy
        // The machines of this call that are gone again, and how long each cost money: they count for the run's limit.
        struct Earlier
        {
            VastOffer offer;
            double seconds = 0;
        };
        std::vector<Earlier> earlier;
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
        bool byTime = false; // Destroyed: for ten minutes the server never showed the machine, and it answered that it knows none to destroy
        bool looked = false; // `last` is OtherKey: this key's machines were read whole, so another try with it tells nothing new
    };

    struct VastCheck
    {
        enum class State
        {
            Running,
            NotRunning, // yet, or any more: `status`
            Gone,       // no such machine
            Unknown     // `error` says why
        };
        State state = State::Unknown;
        std::string status, message; // vast.ai's words
        VastError error;
    };

    struct VastLeftovers
    {
        // Set: the search is not complete, so an empty list below does not mean that there is nothing.
        VastError error;
        std::vector<VastRental> running;
        std::vector<VastRental> possible; // noted, not found and not surely gone (with an error: every noted one). Those with an ID need Destroy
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

        VastError TestKey(VastAccount& account, VastStop const& cancel);
        VastError Search(VastNeeds const& needs, VastLimits const& limits, std::vector<VastOffer>& offers, VastStop const& cancel);

        // Rents a machine and waits until it runs. Whatever goes wrong, and when cancelled, it is destroyed before this
        // returns: that can take a few minutes when vast.ai does not answer. `abandon` cancels too, and also ends the
        // cleaning up, within seconds: the machine is returned with the error and stays in the journal.
        VastStarted Start(VastStart const& request, std::atomic<bool> const& cancel, std::atomic<bool> const* abandon = nullptr);

        // Tries for `forMs` and at least once. Only `abandon` ends it earlier. For a rental of another key it looks once for its
        // label, changes nothing if that is not shown, and returns OtherKey at once.
        VastDestroyed Destroy(VastRental const& rental, int64_t forMs, std::atomic<bool> const* abandon = nullptr);

        // Whether it was rented with another key than this client's. Not known counts as no.
        bool OtherKey(VastRental const& rental) const { return OtherKey(rental.m_entry); }

        // The user says that the machine with this label is gone: closes its note. Only for a rental of another key, as the note
        // says now, or `copy` when there is none; OpenRental for any other: that one is looked for and destroyed. Asks nothing.
        VastError Forget(std::string const& label, VastRental const* copy = nullptr);

        // One look at a machine. "Gone" is one answer of the server, not a confirmation: that is Destroy's.
        VastCheck Check(VastRental const& rental, VastStop const& cancel);

        // For the application's start, and when a rental is open. It also returns the machine of a run under way.
        // What it finds is noted in the journal, and what is surely gone is taken out.
        VastLeftovers FindLeftovers(VastStop const& cancel);

    private:
        struct Instance;
        enum class Look { Gone, Present, Unreadable };
        enum class Owner { Ours, NotSaid, Foreign };

        bool Wait(int64_t ms, VastStop const& stop); // false when stopped
        VastReply CallPaced(char const* method, std::string const& path, std::string const& body, VastStop const& stop);
        Look LookAt(int64_t id, Instance& instance, VastError& error, VastStop const& stop);
        VastError List(std::vector<Instance>& all, VastStop const& stop);
        VastError Rent(VastStart const& request, size_t& next, int64_t avoid, double spent, std::optional<VastRental>& rental, VastOffer& offer,
                       VastStop const& cancel, VastStop const& abandon);
        VastError FindUnclear(VastRental& rental, VastStop const& abandon);
        VastError WaitUntilReady(VastStart const& request, VastRental& rental, VastStarted& started, VastStop const& cancel);
        VastDestroyed Remove(VastRental& rental, int64_t forMs, VastStop const& abandon);
        static Owner OwnerOf(Instance const& instance, VastEntry const& entry);
        void SetId(VastEntry& entry, int64_t id);
        static void ForgetId(VastEntry& entry);
        void Disown(VastRental& rental);
        bool OtherKey(VastEntry const& entry) const;
        bool Adopt(VastEntry& entry) const;
        bool ShownAfterAll(VastEntry& entry, VastError& error, VastStop const& stop);
        bool Closed(std::string const& label);
        VastError Refresh(VastRental& rental);
        bool Settled(VastEntry const& entry);

        VastTransport& m_transport;
        VastClock& m_clock;
        VastJournal& m_journal;
    };
}
