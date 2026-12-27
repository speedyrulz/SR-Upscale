#include "RemoteRun.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

namespace srup_app
{
    namespace
    {
        using Kind = RunEvent::Kind;

        constexpr int kTickMs = 20;                  // real time: how often a run looks at its limits and at Stop
        constexpr int kMachines = 2;                 // at most, for one run
        constexpr int64_t kDestroyMs = 5 * 60000;    // of trying, at the end of a run and on request
        constexpr int64_t kRetryMs = 30000;          // the same, each time later
        constexpr int64_t kRetryPauseMs = 60000;
        constexpr int64_t kAwayMs = 3 * 60000;       // without a look at the limits: the PC slept
        constexpr int64_t kCheckMs = 20000;          // between looks at a machine without a connection
        constexpr int kGoneLooks = 2, kStoppedLooks = 3; // in a row: one answer is no proof, and a container may start again
        constexpr double kDestroyS = 30, kFetchS = 60;   // of the limits, kept for the end and for results on their way
        constexpr double kImageBytes = 0.22e9;       // the container image, as in Vast.cpp
        constexpr double kSshShare = 1.05;           // bytes on the line for one of the protocol
        constexpr int kEventsAtOnce = 64;            // of the session, before the limits and Stop are looked at again
        constexpr uint64_t kFetchBytes = 32768;      // so many received are progress of a result: more than pings and reports
        constexpr std::chrono::milliseconds kWelcomeMs{200}; // real time: from Connected until the session has told what is done
        constexpr double kUpPerPixel = 3, kDownPerPixel = 4; // bytes of a picture and a result, to foresee their price

        RunProblem Problem(RunError kind, std::string text = {}) { return {kind, 0, {}, std::move(text)}; }

        // Of the exception being handled.
        RunProblem Caught() noexcept
        {
            RunProblem p;
            p.kind = RunError::Internal;
            try
            {
                throw;
            }
            catch (std::exception const& e)
            {
                try { p.text = e.what(); } catch (std::exception const&) {}
            }
            catch (...)
            {
            }
            return p;
        }

        RunError Map(VastError::Kind kind)
        {
            using K = VastError::Kind;
            switch (kind)
            {
            case K::None: return RunError::None;
            case K::Cancelled: return RunError::Cancelled;
            case K::BadRequest: return RunError::BadRequest;
            case K::Network: return RunError::Network;
            case K::Busy: return RunError::Busy;
            case K::KeyRejected: return RunError::KeyRejected;
            case K::NoCredit: return RunError::NoCredit;
            case K::NotFound: return RunError::NotFound;
            case K::Rejected: return RunError::VastRejected;
            case K::Server: return RunError::VastServer;
            case K::BadReply: return RunError::VastBadReply;
            case K::IgnoredList: return RunError::IgnoredList;
            case K::Journal: return RunError::Journal;
            case K::InUse: return RunError::JournalInUse;
            case K::OpenRental: return RunError::OpenRental;
            case K::NoOffer: return RunError::NoOffer;
            case K::Taken: return RunError::OffersTaken;
            case K::Unclear: return RunError::RentUnclear;
            case K::StartTimeout: return RunError::StartTimeout;
            case K::StartFailed: return RunError::StartFailed;
            case K::WrongMachine: return RunError::WrongMachine;
            case K::PriceChanged: return RunError::PriceChanged;
            case K::OtherKey: return RunError::OtherKey;
            }
            return RunError::Internal;
        }

        RunError Map(RemoteEnd end)
        {
            switch (end)
            {
            case RemoteEnd::None: return RunError::Internal; // an end has a reason
            case RemoteEnd::HostKey: return RunError::HostKey;
            case RemoteEnd::NoProgram: return RunError::NoSshProgram;
            case RemoteEnd::KeyRejected: return RunError::SshRejected;
            case RemoteEnd::NoConnection: return RunError::NoConnection;
            case RemoteEnd::Version: return RunError::WorkerVersion;
            case RemoteEnd::Protocol: return RunError::WorkerProtocol;
            case RemoteEnd::Download: return RunError::ModelDownload;
            case RemoteEnd::LoadFailed: return RunError::ModelLoad;
            case RemoteEnd::DeviceLost: return RunError::DeviceLost;
            case RemoteEnd::OutOfMemory: return RunError::MachineOutOfMemory;
            case RemoteEnd::EngineFailing: return RunError::EngineFailing;
            case RemoteEnd::NoProgress: return RunError::NoProgress;
            case RemoteEnd::Restarts: return RunError::WorkerRestarts;
            case RemoteEnd::Refused: return RunError::WorkerRefused;
            case RemoteEnd::Internal: return RunError::Internal;
            }
            return RunError::Internal;
        }

        RunError Map(RemoteFailure failure)
        {
            switch (failure)
            {
            case RemoteFailure::None: return RunError::Internal;
            case RemoteFailure::NoPixels: return RunError::NoPixels;
            case RemoteFailure::BadRequest: return RunError::PictureSettings;
            case RemoteFailure::TooLarge: return RunError::PictureTooLarge;
            case RemoteFailure::OutOfMemory: return RunError::PictureOutOfMemory;
            case RemoteFailure::Engine: return RunError::PictureEngine;
            case RemoteFailure::Damaged: return RunError::PictureDamaged;
            case RemoteFailure::WorkerRestarted: return RunError::PictureEndsWorker;
            case RemoteFailure::HostMemory: return RunError::NoMemoryHere;
            case RemoteFailure::Refused: return RunError::PictureRefused;
            }
            return RunError::Internal;
        }

        RunProblem Map(VastError const& e) { return {Map(e.kind), e.status, {}, e.text}; }

        // ---- words for the record: nothing of others without Redacted

        std::string Said(std::string const& foreign) { return foreign.empty() ? std::string() : ": " + Redacted(foreign); }

        std::string Words(RunProblem const& p)
        {
            std::string s = p.kind == RunError::None ? "everything is done" : RunErrorName(p.kind);
            if (p.status != 0) s += ", HTTP " + std::to_string(p.status);
            if (!p.code.empty()) s += ", the worker's code " + Redacted(p.code, 60);
            return s + Said(p.text);
        }

        std::string Dollars(double value) // "$0.0123", whatever the system's language
        {
            auto const n = static_cast<int64_t>(std::clamp(std::isfinite(value) ? value : 0, 0.0, 1e9) * 10000 + 0.5);
            std::string const rest = std::to_string(n % 10000);
            return "$" + std::to_string(n / 10000) + "." + std::string(4 - rest.size(), '0') + rest;
        }

        char const* Words(RunPhase phase) // null: not worth a line
        {
            switch (phase)
            {
            case RunPhase::Idle:
            case RunPhase::Looking:
            case RunPhase::Renting: break; // has lines of its own
            case RunPhase::Preparing: return "Preparing another machine";
            case RunPhase::Starting: return "The machine is starting";
            case RunPhase::Connecting: return "Connecting";
            case RunPhase::Loading: return "Loading the model";
            case RunPhase::Working: return "Working";
            case RunPhase::Fetching: return "Ending: waiting for results on their way";
            case RunPhase::Destroying: return "Destroying the machine";
            }
            return nullptr;
        }

        // Another machine may do better. Not for what our own side, the worker's image or the pictures cause.
        bool MachinesFault(RunError e)
        {
            return e == RunError::HostKey || e == RunError::SshRejected || e == RunError::NoConnection || e == RunError::ModelDownload ||
                   e == RunError::ModelLoad || e == RunError::DeviceLost || e == RunError::NoProgress || e == RunError::WorkerRestarts ||
                   e == RunError::MachineGone || e == RunError::MachineStopped || e == RunError::StartTimeout || e == RunError::StartFailed;
        }

        // One blocking call on a thread of its own. Its end sets `stop`, which the call must heed, and waits.
        class Background
        {
        public:
            template <typename F>
            Background(std::atomic<bool>& stop, F call) : m_stop(stop)
            {
                m_thread = std::thread([this, call = std::move(call)] {
                    std::exception_ptr error;
                    try
                    {
                        call();
                    }
                    catch (...)
                    {
                        error = std::current_exception();
                    }
                    std::lock_guard lock(m_mutex);
                    m_error = error;
                    m_done = true;
                    m_told.notify_all();
                });
            }
            ~Background()
            {
                m_stop = true;
                if (m_thread.joinable()) m_thread.join();
            }
            Background(Background const&) = delete;
            Background& operator=(Background const&) = delete;

            bool Wait(int ms)
            {
                std::unique_lock lock(m_mutex);
                return m_told.wait_for(lock, std::chrono::milliseconds(ms), [&] { return m_done; });
            }
            void Finish() // after Wait said so; throws what the call threw
            {
                m_thread.join();
                if (m_error) std::rethrow_exception(m_error);
            }

        private:
            std::atomic<bool>& m_stop;
            std::mutex m_mutex;
            std::condition_variable m_told;
            bool m_done = false;
            std::exception_ptr m_error;
            std::thread m_thread;
        };
    }

    char const* RunErrorName(RunError error)
    {
        switch (error)
        {
        case RunError::None: return "None";
        case RunError::Cancelled: return "Cancelled";
        case RunError::Stopped: return "Stopped";
        case RunError::CostLimit: return "CostLimit";
        case RunError::TimeLimit: return "TimeLimit";
        case RunError::NotSaved: return "NotSaved";
        case RunError::NoKey: return "NoKey";
        case RunError::SshKeys: return "SshKeys";
        case RunError::MachineGone: return "MachineGone";
        case RunError::MachineStopped: return "MachineStopped";
        case RunError::Internal: return "Internal";
        case RunError::BadRequest: return "BadRequest";
        case RunError::Network: return "Network";
        case RunError::Busy: return "Busy";
        case RunError::KeyRejected: return "KeyRejected";
        case RunError::NoCredit: return "NoCredit";
        case RunError::NotFound: return "NotFound";
        case RunError::VastRejected: return "VastRejected";
        case RunError::VastServer: return "VastServer";
        case RunError::VastBadReply: return "VastBadReply";
        case RunError::IgnoredList: return "IgnoredList";
        case RunError::Journal: return "Journal";
        case RunError::JournalInUse: return "JournalInUse";
        case RunError::OpenRental: return "OpenRental";
        case RunError::NoOffer: return "NoOffer";
        case RunError::OffersTaken: return "OffersTaken";
        case RunError::RentUnclear: return "RentUnclear";
        case RunError::StartTimeout: return "StartTimeout";
        case RunError::StartFailed: return "StartFailed";
        case RunError::WrongMachine: return "WrongMachine";
        case RunError::PriceChanged: return "PriceChanged";
        case RunError::OtherKey: return "OtherKey";
        case RunError::HostKey: return "HostKey";
        case RunError::NoSshProgram: return "NoSshProgram";
        case RunError::SshRejected: return "SshRejected";
        case RunError::NoConnection: return "NoConnection";
        case RunError::WorkerVersion: return "WorkerVersion";
        case RunError::WorkerProtocol: return "WorkerProtocol";
        case RunError::ModelDownload: return "ModelDownload";
        case RunError::ModelLoad: return "ModelLoad";
        case RunError::DeviceLost: return "DeviceLost";
        case RunError::MachineOutOfMemory: return "MachineOutOfMemory";
        case RunError::EngineFailing: return "EngineFailing";
        case RunError::NoProgress: return "NoProgress";
        case RunError::WorkerRestarts: return "WorkerRestarts";
        case RunError::WorkerRefused: return "WorkerRefused";
        case RunError::NoPixels: return "NoPixels";
        case RunError::PictureSettings: return "PictureSettings";
        case RunError::PictureTooLarge: return "PictureTooLarge";
        case RunError::PictureOutOfMemory: return "PictureOutOfMemory";
        case RunError::PictureEngine: return "PictureEngine";
        case RunError::PictureDamaged: return "PictureDamaged";
        case RunError::PictureEndsWorker: return "PictureEndsWorker";
        case RunError::NoMemoryHere: return "NoMemoryHere";
        case RunError::PictureRefused: return "PictureRefused";
        }
        return "Unknown";
    }

    int RunMinutes(double seconds)
    {
        if (!(seconds > 0)) seconds = 0;
        return static_cast<int>(std::ceil(std::min(60 + 2 * seconds / 60, 240.0)));
    }

    // One thread, Loop, does everything that waits, one operation after the other. Only it uses the vast.ai client, or lets one
    // Background use it while it does not. What it shares with the public functions is under m_mutex.
    class RemoteRun::Impl
    {
    public:
        explicit Impl(RunHost host)
            : m_host(std::move(host)), m_clock(m_host.clock ? *m_host.clock : m_systemClock), m_record(m_host.records)
        {
            m_thread = std::thread([this] { Loop(); });
        }

        ~Impl()
        {
            Shutdown(12000);
            m_thread.join();
        }

        // ---- requests

        struct Op
        {
            enum class What { Key, Leftovers, Search, Destroy, Forget, Run };
            What what = What::Key;
            uint64_t number = 0;
            std::atomic<bool> cancel{false};
            std::shared_ptr<VastTransport> with{};
            VastNeeds needs{};
            VastLimits limits{};
            std::string label{};
        };

        uint64_t Look(std::shared_ptr<Op> op)
        {
            Lock lock(*this);
            if (m_closing || m_run.active) return 0;
            for (std::shared_ptr<Op> const& o : m_ops)
                if (o->what == op->what) o->cancel = true;
            if (m_current && m_current->what == op->what) m_current->cancel = true;
            return Enqueue(op);
        }

        uint64_t Destroy(std::vector<VastRental> const& machines)
        {
            auto op = std::make_shared<Op>();
            op->what = Op::What::Destroy;
            std::vector<Debt> debts(machines.size());
            for (size_t i = 0; i < debts.size(); ++i) debts[i].rental = machines[i], debts[i].machine = machines[i].Machine();
            Lock lock(*this);
            if (m_closing || m_run.active || machines.empty()) return 0;
            m_debts.reserve(m_debts.size() + debts.size());
            uint64_t const number = Enqueue(op);
            for (Debt& d : debts)
            {
                auto it = std::find_if(m_debts.begin(), m_debts.end(), [&](Debt const& o) { return o.rental->Label() == d.rental->Label(); });
                if (it == m_debts.end())
                {
                    d.number = ++m_lastDebt;
                    it = m_debts.insert(it, std::move(d));
                }
                it->request = number;
            }
            return number;
        }

        uint64_t Forget(std::string label)
        {
            auto op = std::make_shared<Op>();
            op->what = Op::What::Forget, op->label = std::move(label);
            Lock lock(*this);
            return m_closing || m_run.active ? 0 : Enqueue(op);
        }

        bool DestroyAgain()
        {
            auto op = std::make_shared<Op>();
            op->what = Op::What::Destroy;
            Lock lock(*this);
            if (m_closing || std::none_of(m_debts.begin(), m_debts.end(), [&](Debt const& d) { return d.tried || !m_run.active; })) return false;
            // Another one may wait or be under way: what it is for keeps its number, and so its event.
            if (std::none_of(m_debts.begin(), m_debts.end(), [](Debt const& d) { return d.request == 0; })) return true;
            uint64_t const number = Enqueue(op);
            for (Debt& d : m_debts)
                if (d.request == 0) d.request = number;
            return true;
        }

        // Moves from `request` only for Ok.
        RunStart Start(RunRequest& request)
        {
            std::set<uint64_t> ids;
            for (RunPicture const& p : request.pictures)
                if (p.id == 0 || !ids.insert(p.id).second) return RunStart::BadRequest;
            if (request.offers.empty() || ids.empty() || !(request.confirmedPerHour > 0) || !(request.confirmedTotal > 0)) return RunStart::BadRequest;
            auto const op = std::make_shared<Op>();
            op->what = Op::What::Run;
            std::vector<RunPicture> empty; // freed, as the run before, without the lock
            Run run;
            struct Taking
            {
                std::vector<RunPicture>& from;
                Pictures& to;
                bool taken = false;
                ~Taking()
                {
                    if (taken) return;
                    for (RunPicture& p : from)
                        if (auto const it = to.find(p.id); it != to.end() && it->second.order != 0) Unwrap(it->second, p);
                }
            } taking{request.pictures, run.pictures};
            for (RunPicture& p : request.pictures)
            {
                run.waiting.push_back(p.id);
                Picture& to = run.pictures[p.id];
                Wrap(p, to);
                to.order = ++run.lastOrder;
            }
            run.limit = std::min(request.confirmedTotal, request.limits.maxPerRun);
            run.minutes = std::min(request.maxMinutes, 10080);
            if (run.minutes <= 0)
            {
                double longest = 0;
                for (VastOffer const& o : request.offers) longest = std::max(longest, o.estimate.seconds);
                run.minutes = RunMinutes(longest);
            }
            run.active = run.accepting = true;

            Lock lock(*this);
            if (m_closing) return RunStart::Closing;
            if (m_run.active || m_destroying) return RunStart::Busy;
            if (!m_debts.empty()) return RunStart::Unsettled;
            for (std::shared_ptr<Op> const& o : m_ops) // what it would show is decided
                if (o->what == Op::What::Search) o->cancel = true;
            if (m_current && m_current->what == Op::What::Search) m_current->cancel = true;
            Enqueue(op);
            taking.taken = true;
            empty.swap(request.pictures);
            run.request = std::move(request);
            std::swap(m_run, run);
            m_recording = false;
            Changed();
            return RunStart::Ok;
        }

        // Moves from `picture` only for Taken.
        RunAdd Add(RunPicture& picture)
        {
            Pictures one;
            Picture& p = one[picture.id];
            Wrap(picture, p);
            RunAdd answer = RunAdd::NotTaken;
            try
            {
                answer = Take(one);
            }
            catch (...)
            {
                Unwrap(p, picture);
                throw;
            }
            if (answer != RunAdd::Taken) Unwrap(p, picture);
            return answer;
        }

        bool Cancel(uint64_t id)
        {
            Lock lock(*this);
            auto const it = m_run.pictures.find(id);
            if (!m_run.active || it == m_run.pictures.end() || it->second.stage == Stage::Told) return false;
            GiveBack(lock, it, Problem(RunError::Cancelled));
            return true;
        }

        void Answer(RunTicket const& done, bool saved, std::optional<bool> onDisk = {})
        {
            Lock lock(*this);
            auto const it = m_run.pictures.find(done.picture);
            if (it == m_run.pictures.end() || it->second.stage != Stage::Told || it->second.ticket != done.number) return;
            lock.trash.reserve(1);
            m_run.commands.push_back({it->second.session, true});
            ++(saved ? m_run.finished : m_run.failed);
            if (m_marked && saved)
            {
                if (onDisk != true) m_mark.saved.reset();
                else if (m_mark.saved) ++*m_mark.saved;
                m_record.Mark(m_mark);
            }
            m_run.answeredMs = m_clock.NowMs();
            lock.trash.push_back(m_run.pictures.extract(it));
        }

        void Stop(bool atOnce)
        {
            Lock lock(*this);
            if (!m_run.active) return;
            if (atOnce && !m_run.atOnce) Note([] { return "Stop was asked for, at once: no result is waited for"; });
            else if (!m_run.stop) Note([] { return "Stop was asked for: only results on their way are waited for"; });
            m_run.stop = true;
            m_run.atOnce = m_run.atOnce || atOnce;
        }

        bool Shutdown(int64_t waitMs)
        {
            std::unique_lock lock(m_mutex);
            if (m_run.active && !m_closing) Note([] { return "The application closes"; });
            m_closing = m_yield = true;
            if (m_run.active) m_run.stop = m_run.atOnce = true;
            for (std::shared_ptr<Op> const& o : m_ops) o->cancel = true;
            if (m_current) m_current->cancel = true;
            m_wake.notify_all();
            m_told.notify_all();
            if (!m_over.wait_for(lock, std::chrono::milliseconds(waitMs), [&] { return m_finished; })) m_abandon = true;
            return m_finished && m_debts.empty();
        }

        RunState State() const
        {
            std::lock_guard lock(m_mutex);
            RunState s;
            Run const& r = m_run;
            s.phase = m_phase, s.detail = m_detail, s.done = m_done, s.total = m_total;
            if (m_destroying && !r.active) s.phase = RunPhase::Destroying; // also while it waits for a search to end
            s.running = r.active, s.taking = r.active && r.accepting;
            s.rented = r.open, s.connected = r.connected, s.watchdog = r.watchdog, s.limit = r.limit, s.end = r.end;
            s.firstFault = r.firstFault, s.firstOffer = r.firstOffer;
            int64_t const now = m_clock.NowMs();
            if (!r.machines.empty())
            {
                Machine const& m = r.machines.back();
                s.offer = m.offer, s.machineId = m.id, s.label = m.label, s.welcomed = m.connected;
                s.seconds = static_cast<double>((m.goneMs ? m.goneMs : now) - r.machines.front().askedMs) / 1000;
            }
            s.cost = Cost(now), s.machines = static_cast<int>(r.machines.size());
            for (auto const& [id, p] : r.pictures) ++(p.stage == Stage::Waiting ? s.waiting : p.stage == Stage::Given ? s.working : s.unsaved);
            s.finished = r.finished, s.failed = r.failed, s.notDone = r.notDone;
            for (Debt const& d : m_debts)
                if (d.tried) s.unsettled.push_back(Describe(d));
            return s;
        }

        bool Next(RunEvent& event, int64_t waitMs)
        {
            RunEvent const old = std::exchange(event, {}); // freed without the lock: a result may be large
            std::unique_lock lock(m_mutex);
            if (waitMs > 0) m_told.wait_for(lock, std::chrono::milliseconds(waitMs), [&] { return m_finished || !m_events.empty(); });
            if (m_events.empty()) return false;
            event = std::move(m_events.front());
            m_events.pop_front();
            return true;
        }

    private:
        enum class Stage
        {
            Waiting,
            Given, // to the session
            Told   // Done, without an answer yet
        };
        struct Progress // with this machine
        {
            int64_t tilesDone = 0;
            double up = 0, down = 0;   // the parts of its bytes that are in the traffic already
            bool there = false;        // the machine has all of it
            bool arriving = false;     // computed: only its result is to come
            int64_t parts = -1;        // of the result, here
            int64_t beganMs = -1;      // its first tile, if that was seen on this connection
            int64_t tookMs = 0;        // from the end of the one before to its own; 0: not known
        };
        struct Picture
        {
            RunPicture want; // its `pixels` only calls the owner's: it may be copied under the lock
            std::shared_ptr<std::function<RemotePixels()>> pixels;
            uint64_t order = 0;
            Stage stage = Stage::Waiting;
            uint64_t session = 0; // its number there
            Progress at;
            uint64_t ticket = 0;
            int64_t toldMs = 0;
        };
        using Pictures = std::map<uint64_t, Picture>;

        struct Machine
        {
            VastOffer offer;
            int64_t askedMs = 0, goneMs = 0; // by the clock that nobody can put forward; asked for no earlier than that
            int64_t id = 0;
            std::string label;
            bool seen = false; // vast.ai has shown it
            struct File
            {
                int64_t done = 0, total = 0, again = 0;
            };
            std::map<std::string, File> files; // of the model, as it downloads them
            bool loads = false;                // it was told to
            bool connecting = false, connected = false; // so far it has come
            std::string trouble, troubleBefore;         // the last two of the connection, as the record has them
            RemoteTraffic traffic{};
        };

        struct Command
        {
            uint64_t session;
            bool stored; // false: cancel
        };

        struct Run
        {
            RunRequest request; // without the pictures
            double limit = 0;
            int minutes = 0;
            bool active = false, accepting = false, stop = false, atOnce = false;
            Pictures pictures; // that have not had their last event, and unanswered results
            std::deque<uint64_t> waiting;
            uint64_t lastOrder = 0;
            std::map<uint64_t, uint64_t> bySession;
            std::vector<Command> commands; // for the session
            size_t finished = 0, failed = 0, notDone = 0;
            int64_t answeredMs = 0;
            RunProblem end, firstFault;
            VastOffer firstOffer; // of the machine with `firstFault`

            std::vector<Machine> machines;
            bool open = false;                // the last of them may exist
            std::optional<VastRental> rental; // it, with its label at least, once one was asked for
            std::set<int64_t> tried;          // the numbers of all that were asked for
            bool connected = false;
            bool computed = false;            // a machine has worked on a picture
            bool last = false;                // no other machine may follow
            struct Pace
            {
                double seconds = 0, tiles = 0;
            } first, pace;                    // of the results so far. The first one has the warm-up in it
            int64_t computedMs = -1;          // the last end of a picture's tiles that was seen as it happened
            std::chrono::steady_clock::time_point connectedAt{};
            RemoteMachine::Watchdog watchdog = RemoteMachine::Watchdog::Unknown;
        };

        struct Making // of the link, by the owner's code: it may hang
        {
            RunSsh ssh;
            std::vector<VastSsh> to;
            std::unique_ptr<RemoteLink> link;
            std::atomic<bool> stop{false};
            std::optional<Background> call; // the last one: it uses the others
        };

        struct Used // for one machine. Its end may wait for a call of the owner's, so it comes after the machine's
        {
            Making making;
            std::unique_ptr<RemoteLink> link;
            std::unique_ptr<RemoteSession> session; // uses the link
        };

        // A machine that must go.
        struct Debt
        {
            uint64_t number = 0, request = 0;
            std::optional<VastRental> rental; // always there: with its label at least
            int64_t machine = 0;
            bool ofRun = false;
            bool byList = false; // its ID is not to be trusted
            bool tried = false;  // for the whole time once, without a confirmation
            RunProblem last;
            std::string otherKey; // `last` is OtherKey: the mark of the key that does not show it, once its machines were read whole
        };

        // Holds m_mutex. What is put into `trash` is freed, and the owner notified, after it is let go: both are the owner's code.
        struct Lock
        {
            explicit Lock(Impl& i) : impl(i), lock(i.m_mutex) {}
            ~Lock()
            {
                bool const news = std::exchange(impl.m_news, false);
                impl.m_wake.notify_all();
                lock.unlock();
                if (!news || !impl.m_host.notify) return;
                try
                {
                    impl.m_host.notify();
                }
                catch (...)
                {
                }
            }
            Lock(Lock const&) = delete;
            Lock& operator=(Lock const&) = delete;
            std::vector<Pictures::node_type> trash;
            Impl& impl;
            std::unique_lock<std::mutex> lock;
        };

        // ---- with the lock held

        uint64_t Enqueue(std::shared_ptr<Op> const& op)
        {
            m_ops.push_back(op);
            op->number = ++m_lastRequest;
            m_yield = true; // a retry in the background gives way
            m_destroying = m_destroying || op->what == Op::What::Destroy;
            return m_lastRequest;
        }

        // Without memory it throws, and `event` is as it was.
        void Push(RunEvent&& event)
        {
            bool const progress = event.kind == Kind::Uploading || event.kind == Kind::Running || event.kind == Kind::Downloading;
            if (event.kind == Kind::Changed || progress)
            {
                auto const last = std::find_if(m_events.rbegin(), m_events.rend(), [&](RunEvent const& e) {
                    return progress ? e.picture == event.picture : e.kind == Kind::Changed;
                });
                if (last != m_events.rend() && last->kind == event.kind)
                {
                    *last = std::move(event);
                    return;
                }
            }
            m_events.emplace_back();
            m_events.back() = std::move(event);
            m_news = m_news || m_events.size() == 1;
            m_told.notify_all();
        }

        void Changed() noexcept
        {
            try
            {
                RunEvent e;
                e.kind = Kind::Changed;
                Push(std::move(e));
            }
            catch (std::exception const&) // no memory: State() says it all the same
            {
            }
        }

        // A line for the record, once it has begun: `words` makes it. In the order of what happens, since the lock is held. The
        // disk is not waited for.
        template <typename F>
        void Note(F const& words, bool last = false) noexcept
        {
            if (!m_recording) return;
            try
            {
                m_record.Write(m_clock.UnixSeconds(), words(), last);
            }
            catch (...) // no memory: a line less
            {
            }
        }

        // A machine is asked for; for the first one of a run the record begins.
        void NoteRenting(VastOffer const& offer) noexcept
        {
            if (!m_recording)
            {
                int64_t const now = m_clock.UnixSeconds();
                m_record.Begin(now);
                m_mark = {now, 0};
                m_record.Mark(m_mark);
                m_recording = m_marked = m_markTaken = true;
                char const* const kind = m_host.test ? ": a TEST run, nothing is really rented" : ": a run on a rented machine";
                Note([&] { return "SR Upscale " + m_host.version + kind; });
                Note([&] {
                    return std::to_string(m_run.pictures.size()) + " pictures, at most " + Dollars(m_run.limit) + " and " +
                           std::to_string(m_run.minutes) + " minutes, " + std::to_string(m_run.request.offers.size()) + " offers";
                });
            }
            Note([&] {
                return "Asking for vast.ai machine " + std::to_string(offer.machine) + ": " + Redacted(offer.gpuName, 60) + ", " +
                       Dollars(offer.perHour) + " per hour";
            });
        }

        // Why there is no connection. Two addresses may take turns, each with its own problem: neither is news again.
        void NoteTrouble(Machine& m, char const* what, std::string const& text, bool always) noexcept
        {
            if (!m_recording) return;
            try
            {
                std::string words = Redacted(text);
                bool const news = words != m.trouble && words != m.troubleBefore;
                if (always || news) Note([&] { return what + (words.empty() ? words : ": " + words); });
                if (words == m.trouble) return;
                m.troubleBefore = std::move(m.trouble);
                m.trouble = std::move(words);
            }
            catch (...)
            {
            }
        }

        void NoteEnd(RunProblem const& end, bool confirmed) noexcept
        {
            Note([&] { return "The run has ended: " + Words(end); }, true);
            if (!m_run.machines.empty() && m_run.machines.back().connecting && !m_run.machines.back().connected)
                Note([&] {
                    std::string const& why = m_run.machines.back().trouble;
                    return "The last machine was never connected. The last problem: " + (why.empty() ? "none was seen yet" : why);
                }, true);
            Note([&] {
                return "Pictures: " + std::to_string(m_run.finished) + " saved, " + std::to_string(m_run.pictures.size()) +
                       " received and not saved yet, " + std::to_string(m_run.failed) + " failed, " + std::to_string(m_run.notDone) + " not done";
            }, true);
            Note([&] {
                int64_t const now = m_clock.NowMs();
                std::string s = std::to_string(m_run.machines.size()) + " machines";
                if (!m_run.machines.empty())
                {
                    int64_t const gone = m_run.machines.back().goneMs;
                    s += ", " + std::to_string(((gone ? gone : now) - m_run.machines.front().askedMs) / 1000) + " seconds";
                }
                return s + ", about " + Dollars(Cost(now));
            }, true);
            Note([&] { return confirmed ? "No machine of this run is left" : "A MACHINE MAY STILL BE RUNNING: it is not confirmed destroyed"; }, true);
        }

        void SetPhase(RunPhase phase, std::string detail = {}, int64_t done = 0, int64_t total = 0) noexcept
        {
            bool const news = m_phase != phase;
            m_phase = phase, m_detail = std::move(detail), m_done = done, m_total = total;
            if (news) Changed();
            if (char const* const words = Words(phase); news && words && m_run.active) Note([&] { return words; });
        }

        static double Bytes(Machine const& m, double model)
        {
            double loaded = 0;
            for (auto const& [name, f] : m.files) loaded += static_cast<double>(std::max(f.done, f.total) + f.again);
            return kImageBytes + (m.loads ? std::max(model, loaded) : 0) + kSshShare * static_cast<double>(m.traffic.sent);
        }

        // `seconds` from now, and with so many more bytes. A model counts as a whole once the machine is told to load it.
        double Cost(int64_t now, double seconds = 0, double in = 0, double out = 0) const
        {
            double cost = 0;
            for (Machine const& m : m_run.machines)
            {
                bool const last = &m == &m_run.machines.back() && m.goneMs == 0;
                double const time = static_cast<double>((m.goneMs ? m.goneMs : now) - m.askedMs) / 1000;
                cost += VastCostSoFar(m.offer, time + (last ? seconds : 0), Bytes(m, m_run.request.modelBytes) + (last ? in : 0),
                                      kSshShare * static_cast<double>(m.traffic.received) + (last ? out : 0));
            }
            return cost;
        }

        // Whether `seconds` more, and then the end, are within the limits.
        std::optional<RunProblem> Beyond(int64_t now, double seconds, double in = 0, double out = 0) const
        {
            if (!m_run.open) return {};
            if (Cost(now, seconds, in, out) >= m_run.limit) return Problem(RunError::CostLimit);
            if (static_cast<double>(now - m_run.machines.back().askedMs) / 1000 + seconds >= m_run.minutes * 60.0) return Problem(RunError::TimeLimit);
            return {};
        }

        // `one` holds a picture, wrapped: the only allocation left is that of `waiting`.
        RunAdd Take(Pictures& one)
        {
            Lock lock(*this);
            uint64_t const id = one.begin()->first;
            if (!m_run.active || !m_run.accepting) return RunAdd::NotTaken;
            if (id == 0 || m_run.pictures.count(id)) return RunAdd::Duplicate;
            m_run.waiting.push_back(id);
            one.begin()->second.order = ++m_run.lastOrder;
            m_run.pictures.insert(one.extract(one.begin()));
            return RunAdd::Taken;
        }

        // The last event of a picture that goes back to the owner. Returns the next one. Throws before anything is changed.
        Pictures::iterator GiveBack(Lock& lock, Pictures::iterator it, RunProblem const& why)
        {
            bool const waits = it->second.stage == Stage::Waiting;
            RunEvent e;
            e.kind = Kind::NotDone, e.picture = it->first, e.problem = why;
            lock.trash.reserve(lock.trash.size() + 1);
            if (!waits) m_run.commands.reserve(m_run.commands.size() + 1);
            Push(std::move(e));
            ++m_run.notDone;
            if (waits) std::erase(m_run.waiting, it->first);
            else m_run.commands.push_back({it->second.session, false}), m_run.bySession.erase(it->second.session);
            auto const next = std::next(it);
            lock.trash.push_back(m_run.pictures.extract(it));
            return next;
        }

        // The run takes nothing any more. All pictures go back but those whose results are here, or, with `arrive`, may still come:
        // they are on their way, or the machine had them and has not said yet, since the connection was lost, whether they are done.
        void EndPictures(Lock& lock, RunProblem const& why, bool arrive)
        {
            m_run.accepting = false;
            m_run.waiting.clear();
            lock.trash.reserve(m_run.pictures.size());
            bool const told = m_run.connected && std::chrono::steady_clock::now() - m_run.connectedAt >= kWelcomeMs;
            for (auto it = m_run.pictures.begin(); it != m_run.pictures.end();)
            {
                Picture const& p = it->second;
                bool const comes = arrive && p.stage == Stage::Given && (p.at.arriving || (p.at.there && !told));
                it = p.stage == Stage::Told || comes ? std::next(it) : GiveBack(lock, it, why);
            }
        }

        // ---- without the lock

        // The owner's function may be costly to copy, and it does what it likes: it gets a place of its own here.
        static void Wrap(RunPicture& from, Picture& to)
        {
            using Pixels = std::function<RemotePixels()>;
            auto own = from.picture.pixels ? std::make_shared<Pixels>() : nullptr;
            Pixels call;
            if (own) call = [own] { return (*own)(); };
            to.want = std::move(from); // from here on nothing throws
            if (own) own->swap(to.want.picture.pixels), to.want.picture.pixels = std::move(call);
            to.pixels = std::move(own);
        }
        static void Unwrap(Picture& from, RunPicture& to) noexcept
        {
            if (from.pixels) from.want.picture.pixels = std::exchange(*from.pixels, nullptr);
            to = std::move(from.want);
        }

        // For what must be done, in memory alone: there will be some again.
        template <typename F>
        void Insist(F const& f) noexcept
        {
            for (int late = 0; late < 5; late += m_abandon ? 1 : 0)
            {
                try
                {
                    return f();
                }
                catch (...)
                {
                }
                m_clock.Sleep(200);
            }
        }

        RunMachine Describe(Debt const& d) const
        {
            RunMachine m;
            m.machine = d.machine, m.last = d.last;
            m.id = d.rental->Id(), m.label = d.rental->Label(), m.perHour = d.rental->PerHour(), m.since = d.rental->Since();
            return m;
        }

        // ---- the thread

        void Loop()
        {
            for (;;)
            {
                std::shared_ptr<Op> op;
                {
                    std::shared_ptr<Op> old; // may hold a transport of the owner's: freed without the lock
                    Lock lock(*this);
                    old.swap(m_current);
                    m_destroying = std::any_of(m_ops.begin(), m_ops.end(), [](auto const& o) { return o->what == Op::What::Destroy; });
                    if (m_ops.empty()) SetPhase(RunPhase::Idle);
                }
                {
                    std::unique_lock lock(m_mutex);
                    while (m_ops.empty() && !m_closing && (m_debts.empty() || m_clock.NowMs() < m_retryAt))
                    {
                        if (m_debts.empty()) m_wake.wait(lock);
                        else m_wake.wait_for(lock, std::chrono::milliseconds(50));
                    }
                    m_yield = false;
                    if (!m_ops.empty())
                    {
                        op = m_ops.front();
                        m_ops.pop_front();
                        m_current = op;
                    }
                    else if (m_closing && (m_debts.empty() || m_abandon || m_lastTry)) break;
                    m_lastTry = m_closing && !op;
                }
                Do(op.get());
            }
            std::lock_guard lock(m_mutex);
            m_finished = true;
            m_over.notify_all();
            m_told.notify_all();
        }

        // A run of an earlier start may have left its mark. Once, and only when this copy has the journal: before that it may be
        // the mark of a run that is under way in another one. Before every use of the journal, and so before a run here makes its own.
        void TakeMark() noexcept
        {
            try
            {
                if (m_markTaken || m_host.records.empty() || m_host.journal->Open()) return;
                m_markTaken = true;
                std::optional<OpenRun> const run = TakeOpenRun(m_host.records);
                if (!run) return;
                Insist([&] {
                    RunEvent e;
                    e.kind = Kind::Interrupted, e.interrupted = *run;
                    Lock lock(*this);
                    Push(std::move(e));
                });
            }
            catch (...) // the journal's; its next user has the same trouble, and tells it
            {
            }
        }

        void Do(Op* op) noexcept // nothing: the retry in the background
        {
            try
            {
                if (!op) Settle(kRetryMs, 0, m_lastTry ? m_abandon : m_yield);
                else if (op->what == Op::What::Run) RunOnce();
                else if (op->what == Op::What::Destroy) Settle(kDestroyMs, op->number, m_abandon);
                else DoLook(*op);
            }
            catch (...) // no memory: the retry has what is left
            {
                m_retryAt = m_clock.NowMs() + kRetryPauseMs;
                std::lock_guard lock(m_mutex);
                for (Debt& d : m_debts)
                    if (op && d.request == op->number) d.request = 0;
            }
        }

        void DoLook(Op& op)
        {
            RunEvent e;
            e.request = op.number;
            e.kind = op.what == Op::What::Key      ? Kind::KeyTested
                     : op.what == Op::What::Search ? Kind::Quote
                     : op.what == Op::What::Forget ? Kind::Forgotten
                                                   : Kind::Leftovers;
            e.machine.label = op.label;
            {
                Lock lock(*this);
                SetPhase(RunPhase::Looking);
            }
            try
            {
                std::shared_ptr<VastTransport> transport = op.with;
                if (op.cancel) e.problem = Problem(RunError::Cancelled);
                else if (!transport && !(transport = Transport())) e.problem = Problem(RunError::NoKey);
                else
                {
                    VastClient client(*transport, m_clock, *m_host.journal);
                    if (op.what == Op::What::Key) e.problem = Map(client.TestKey(e.account, op.cancel));
                    else if (op.what == Op::What::Search)
                    {
                        std::vector<uint64_t> ignored;
                        VastError error = LoadVastIgnored(op.limits, ignored);
                        e.ignored = ignored.size();
                        if (!error) error = client.Search(op.needs, op.limits, e.offers, op.cancel);
                        e.problem = Map(error);
                    }
                    else if (op.what == Op::What::Forget)
                    {
                        TakeMark();
                        e.problem = GiveUp(client, op.label, e.machine);
                    }
                    else
                    {
                        TakeMark();
                        e.leftovers = client.FindLeftovers(op.cancel);
                        e.problem = Map(e.leftovers.error);
                    }
                }
            }
            catch (...)
            {
                e.problem = Caught();
            }
            Insist([&] {
                Lock lock(*this);
                Push(std::move(e));
            });
        }

        std::shared_ptr<VastTransport> Transport() { return m_host.transport ? m_host.transport() : nullptr; }

        // Closes the note of a machine of another key, and lets go of it here. Only this thread changes the debts' rentals.
        RunProblem GiveUp(VastClient& client, std::string const& label, RunMachine& told)
        {
            auto const mine = [&](Debt const& d) { return d.rental->Label() == label; };
            std::optional<VastRental> copy;
            {
                std::lock_guard lock(m_mutex);
                if (auto const it = std::find_if(m_debts.begin(), m_debts.end(), mine); it != m_debts.end()) copy = it->rental, told = Describe(*it);
            }
            if (VastError const e = client.Forget(label, copy ? &*copy : nullptr)) return Map(e);
            if (!copy) return {};
            Insist([&] {
                Lock lock(*this);
                auto const it = std::find_if(m_debts.begin(), m_debts.end(), mine);
                if (it->request != 0) // a Destroy after this: it finds nothing, but has its event
                {
                    RunEvent e;
                    e.kind = Kind::Destroyed, e.request = it->request, e.machine = told, e.problem = Problem(RunError::OtherKey);
                    Push(std::move(e));
                }
                if (it->ofRun)
                {
                    if (!m_run.machines.empty()) m_run.machines.back().goneMs = m_clock.NowMs();
                    m_run.open = false;
                    Note([] { return "The machine is given up: the user says that it is gone, and vast.ai has not confirmed it"; }, true);
                }
                m_debts.erase(it);
                Changed();
            });
            return {};
        }

        // ---- destroying: the only way for every machine

        // Whether a retry in the background would tell nothing new: the key is still one that does not show the machine. Then
        // vast.ai is not asked, and nobody hears of it.
        bool Useless(Debt const& d, std::shared_ptr<VastTransport>& own)
        {
            if (d.last.kind != RunError::OtherKey || d.otherKey.empty()) return false;
            try
            {
                if (!own) own = Transport();
                return own && own->KeyMark() == d.otherKey;
            }
            catch (...)
            {
                return false;
            }
        }

        // Tries the debts of the request (0: all) for `forMs` each. True: none of them is left.
        bool Settle(int64_t forMs, uint64_t request, std::atomic<bool> const& stop, VastTransport* with = nullptr)
        {
            std::shared_ptr<VastTransport> own;
            bool all = true;
            for (uint64_t last = 0;;)
            {
                Debt debt;
                {
                    Lock lock(*this);
                    auto const mine = [&](Debt const& d) { return d.number > last && (request == 0 || d.request == request); };
                    auto const it = std::find_if(m_debts.begin(), m_debts.end(), mine);
                    if (it == m_debts.end()) break;
                    debt = *it;
                }
                last = debt.number;
                if (request == 0 && !with && Useless(debt, own))
                {
                    all = false;
                    continue;
                }
                {
                    Lock lock(*this);
                    SetPhase(RunPhase::Destroying);
                }
                bool gone = false;
                for (int64_t const begin = m_clock.NowMs();;)
                {
                    try
                    {
                        if (!with && !own) own = Transport();
                        if (with || own) gone = TryDestroy(with ? *with : *own, debt, forMs, stop);
                        else debt.last = Problem(RunError::NoKey);
                        break;
                    }
                    catch (...)
                    {
                        debt.last = Caught();
                    }
                    if (stop || m_clock.NowMs() - begin >= forMs) break;
                    m_clock.Sleep(1000);
                }
                all = all && gone;
                Lock lock(*this);
                auto const it = std::find_if(m_debts.begin(), m_debts.end(), [&](Debt const& d) { return d.number == debt.number; });
                if (debt.ofRun && gone && !m_run.machines.empty()) m_run.machines.back().goneMs = m_clock.NowMs(), m_run.open = false;
                if (debt.ofRun && gone) Note([] { return "The machine is destroyed, and vast.ai confirms it"; }, true);
                else if (debt.ofRun && !debt.tried)
                    Note([&] { return "The machine is NOT confirmed destroyed, and it is tried again: " + Words(debt.last); }, true);
                // The first try for a run's machine is told by the run's Ended.
                auto const tell = [&](uint64_t number) {
                    RunEvent e;
                    e.kind = Kind::Destroyed, e.request = number, e.machine = Describe(debt);
                    if (!gone) e.problem = debt.last ? debt.last : Problem(RunError::RentUnclear);
                    Push(std::move(e));
                };
                uint64_t const now = it->request; // asked for meanwhile, perhaps
                if (gone) m_debts.erase(it); // before what may throw: a debt that stays would be taken for the next machine's
                if (gone && !with) tell(now);
                else if (!gone && request != 0) tell(request);
                if (!gone) debt.request = now == request ? 0 : now, debt.tried = true, *it = std::move(debt);
                Changed();
            }
            m_retryAt = m_clock.NowMs() + kRetryPauseMs;
            return all;
        }

        // True: it is surely gone.
        bool TryDestroy(VastTransport& transport, Debt& debt, int64_t forMs, std::atomic<bool> const& stop)
        {
            VastClient client(transport, m_clock, *m_host.journal);
            TakeMark();
            debt.otherKey.clear();
            // Not for one of another key, whose absence says nothing: Destroy looks for its label, and no more.
            if ((debt.rental->Id() == 0 || debt.byList) && !client.OtherKey(*debt.rental))
            {
                // Only by its label: another one of ours may be on the same physical machine, and a damaged entry has nothing else.
                VastLeftovers const l = client.FindLeftovers(stop);
                auto const ours = [&](VastRental const& r) { return r.Label() == debt.rental->Label(); };
                auto const running = std::find_if(l.running.begin(), l.running.end(), ours), possible = std::find_if(l.possible.begin(), l.possible.end(), ours);
                bool const found = running != l.running.end() || possible != l.possible.end();
                debt.last = l.error ? Map(l.error) : Problem(RunError::RentUnclear);
                if (!found) return !l.error;
                debt.rental = running != l.running.end() ? *running : *possible;
                if (debt.rental->Id() == 0 && !debt.rental->OtherKey()) return false; // the journal's rules say when there never was one: each look counts
                debt.byList = false;
            }
            VastDestroyed const d = client.Destroy(*debt.rental, forMs, &stop);
            debt.last = Map(d.last);
            if (d.last.kind == VastError::Kind::OtherKey)
            {
                if (d.looked) debt.otherKey = transport.KeyMark();
                return false;
            }
            debt.byList = d.outcome == VastDestroyed::Outcome::NotOurs;
            return d.outcome == VastDestroyed::Outcome::Destroyed;
        }

        // ---- a run

        void RunOnce()
        {
            RunProblem end;
            bool confirmed = false;
            try
            {
                confirmed = Machines(end);
            }
            catch (std::exception const&) // no memory between two machines
            {
                end.kind = RunError::Internal;
                End(end);
                confirmed = Release(nullptr);
            }
            Insist([&] {
                Lock lock(*this);
                EndPictures(lock, end, false); // those that End had no memory for
                m_run.end = end;
                RunEvent e;
                e.kind = Kind::Ended, e.problem = end, e.confirmed = confirmed;
                SetPhase(RunPhase::Idle);
                Push(std::move(e));
                NoteEnd(end, confirmed);
                if (std::exchange(m_marked, false)) m_record.Unmark();
                m_run.active = m_run.connected = false;
            });
        }

        // One after the other, until the run is over. True: none is left.
        bool Machines(RunProblem& end)
        {
            std::shared_ptr<VastTransport> transport;
            RunProblem first; // why the first machine did not work
            bool confirmed = true;
            for (int n = 1;; ++n)
            {
                auto used = std::make_unique<Used>();
                try
                {
                    if (!transport) transport = Transport();
                    end = transport ? RentAndWork(*transport, used->making, used->link, used->session) : Problem(RunError::NoKey);
                }
                catch (...)
                {
                    end = Caught();
                }
                if (used->session) used->session->Close();
                if (n > 1 && (end.kind == RunError::NoOffer || end.kind == RunError::OffersTaken)) end = first;
                if (std::lock_guard lock(m_mutex); MachinesFault(end.kind) && m_run.pictures.empty()) end = NothingLeft(), m_run.accepting = false;
                bool const another = n < kMachines && MachinesFault(end.kind) && AnotherOffer();
                if (!another) End(end);
                Release(transport.get());
                confirmed = LetGo(std::move(used));
                if (!another) break;
                if (!confirmed || !AnotherOffer())
                {
                    if (std::lock_guard lock(m_mutex); m_run.pictures.empty()) end = NothingLeft(), m_run.accepting = false;
                    else if (m_run.stop) end = Problem(RunError::Stopped);
                    End(end);
                    break;
                }
                first = end;
                Lock lock(*this);
                m_run.firstFault = end, m_run.firstOffer = m_run.machines.back().offer;
                Note([&] { return "This machine is given up for another one: " + Words(end); });
                m_run.bySession.clear();
                m_run.waiting.clear();
                std::vector<std::pair<uint64_t, uint64_t>> order;
                for (auto& [id, p] : m_run.pictures) p.stage = Stage::Waiting, p.at = {}, order.emplace_back(p.order, id);
                std::sort(order.begin(), order.end());
                for (auto const& [number, id] : order) m_run.waiting.push_back(id);
            }
            // Why a machine was stopped is seen at the account.
            if ((end.kind == RunError::MachineStopped || end.kind == RunError::MachineGone) && !m_closing && transport)
            {
                try
                {
                    VastAccount account;
                    VastClient client(*transport, m_clock, *m_host.journal);
                    if (!client.TestKey(account, m_closing) && account.credit && *account.credit <= 0) end.kind = RunError::NoCredit;
                }
                catch (...)
                {
                }
            }
            return confirmed;
        }

        // Nothing it does may keep the machine from being destroyed: what it has no memory for is done at the very end.
        void End(RunProblem const& why) noexcept
        {
            try
            {
                Lock lock(*this);
                EndPictures(lock, why, false);
            }
            catch (...)
            {
            }
        }

        // Destroys the run's machine if there may be one. True: there is none any more.
        bool Release(VastTransport* transport) noexcept
        {
            for (;;)
            {
                try
                {
                    {
                        Lock lock(*this);
                        m_run.connected = false;
                        if (!m_run.open) return true;
                        if (std::none_of(m_debts.begin(), m_debts.end(), [](Debt const& d) { return d.ofRun; }))
                        {
                            Debt debt;
                            debt.number = ++m_lastDebt, debt.rental = m_run.rental, debt.ofRun = true;
                            debt.machine = m_run.machines.back().offer.machine;
                            m_debts.push_back(std::move(debt));
                        }
                    }
                    return Settle(kDestroyMs, 0, m_abandon, transport);
                }
                catch (...) // no memory: there will be some again
                {
                    if (m_abandon) return false;
                    m_clock.Sleep(1000);
                }
            }
        }

        // Takes down what the run used, which waits for calls of the owner's that have not returned. The machine does not wait for
        // them: while it is not confirmed gone it is tried again, each minute and for DestroyAgain. True: none is left.
        bool LetGo(std::unique_ptr<Used> used)
        {
            std::atomic<bool> stop{false};
            std::optional<Background> call;
            bool closed = m_closing; // and so tried for the last time
            for (;;)
            {
                if (!call)
                {
                    try
                    {
                        call.emplace(stop, [&used] { used.reset(); });
                    }
                    catch (std::exception const&) // no memory or no thread, for now
                    {
                        if (m_abandon) used.reset();
                        if (!used) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(kTickMs));
                    }
                }
                if (call && call->Wait(kTickMs)) break;
                std::shared_ptr<Op> op;
                {
                    Lock lock(*this);
                    bool const last = m_closing && !closed;
                    if (!m_ops.empty() && m_ops.front()->what == Op::What::Destroy)
                    {
                        op = m_ops.front();
                        m_ops.pop_front();
                    }
                    else if (m_debts.empty() || m_abandon || !(last || m_clock.NowMs() >= m_retryAt)) continue;
                    m_yield = false;
                    m_lastTry = m_closing && !op;
                    closed = closed || m_lastTry;
                }
                Do(op.get());
                Lock lock(*this);
                m_lastTry = false;
                m_destroying = std::any_of(m_ops.begin(), m_ops.end(), [](auto const& o) { return o->what == Op::What::Destroy; });
            }
            std::lock_guard lock(m_mutex);
            return !m_run.open;
        }

        RunProblem NothingLeft() const // of the pictures; m_mutex held
        {
            return Problem(m_run.finished + m_run.failed > 0 ? RunError::None : RunError::Cancelled);
        }

        double Left() const // for another machine; m_mutex held
        {
            return m_run.limit - Cost(m_clock.NowMs());
        }

        std::vector<VastOffer> Offers() const // that were not tried and fit; m_mutex held
        {
            std::vector<VastOffer> offers;
            for (VastOffer const& o : m_run.request.offers)
                if (!m_run.tried.count(o.machine) && o.perHour <= m_run.request.confirmedPerHour && o.estimate.cost <= Left()) offers.push_back(o);
            return offers;
        }

        bool AnotherOffer()
        {
            std::lock_guard lock(m_mutex);
            return !m_run.computed && !m_run.last && !m_run.stop && !m_run.pictures.empty() && !Offers().empty();
        }

        // Whether the run is to end now: everything is done, on request, or at a limit. From then on it takes no picture.
        std::optional<RunProblem> WantsToEnd()
        {
            Lock lock(*this);
            int64_t const now = m_clock.NowMs();
            if (now - std::exchange(m_lookedMs, now) > kAwayMs) m_run.answeredMs = now; // the PC slept, and so did the owner
            std::optional<RunProblem> end;
            bool given = false;
            int64_t oldest = INT64_MAX;
            for (auto const& [id, p] : m_run.pictures)
            {
                given = given || p.stage == Stage::Given;
                if (p.stage == Stage::Told) oldest = std::min(oldest, p.toldMs);
            }
            if (m_run.pictures.empty()) end = NothingLeft();
            else if (m_run.stop) end = Problem(RunError::Stopped);
            else if (oldest != INT64_MAX && now - std::max(oldest, m_run.answeredMs) > m_host.saveMs) end = Problem(RunError::NotSaved);
            else end = Beyond(now, kDestroyS + (given ? kFetchS : 0));
            if (end) m_run.accepting = false;
            return end;
        }

        RunProblem RentAndWork(VastTransport& transport, Making& making, std::unique_ptr<RemoteLink>& link, std::unique_ptr<RemoteSession>& session)
        {
            VastStart request;
            {
                Lock lock(*this);
                SetPhase(RunPhase::Preparing);
                RunRequest const& r = m_run.request;
                request.candidates = Offers();
                request.confirmedPerHour = r.confirmedPerHour;
                request.confirmedTotal = Left();
                request.limits = r.limits;
                request.image = r.image;
                request.maxMinutes = m_run.minutes;
                request.machines = 1; // the next one gets a key pair of its own
            }
            if (request.candidates.empty()) return Problem(RunError::NoOffer);
            if (auto const end = WantsToEnd()) return *end;
            std::string problem;
            std::optional<RunSsh> ssh = m_host.ssh ? m_host.ssh(problem) : std::nullopt;
            if (!ssh || !ssh->link) return Problem(RunError::SshKeys, problem);
            making.ssh = std::move(*ssh);
            request.sshPublicKey = making.ssh.publicKey;
            if (auto const end = WantsToEnd()) return *end;

            TakeMark();
            VastClient client(transport, m_clock, *m_host.journal);
            size_t const before = m_run.machines.size(); // only this thread and Start's change it
            std::atomic<bool> cancel{false};
            bool unnoted = false, rented = false;
            request.events = [&](VastEvent const& e) {
                try
                {
                    OnRenting(e, before);
                }
                catch (std::exception const&) // no memory: what is not noted here must not be rented
                {
                    if (e.kind == VastEvent::Kind::Renting) unnoted = cancel = true;
                }
            };
            VastStarted started;
            std::optional<RunProblem> end;
            {
                Background call(cancel, [&] {
                    started = client.Start(request, cancel, &m_abandon);
                    std::lock_guard lock(m_mutex);
                    m_run.open = rented = started.rental.has_value();
                    m_run.rental = std::move(started.rental);
                });
                while (!call.Wait(kTickMs))
                    if (!end && (end = WantsToEnd())) cancel = true;
                call.Finish();
            }
            {
                Lock lock(*this);
                if (m_run.machines.size() > before)
                {
                    Machine& m = m_run.machines.back();
                    if (rented) m.offer = started.offer;
                    else if (!started.earlier.empty())
                    {
                        m.goneMs = m_clock.NowMs();
                        Note([] { return "The machine is destroyed, and vast.ai confirms it"; }, true);
                    }
                    else
                    {
                        m_run.machines.pop_back(); // refused
                        Note([] { return "It was not rented"; });
                    }
                    if (rented && !started.error)
                        Note([&] { return started.direct ? "It has a direct address" : "It has only vast.ai's proxy, no direct address"; });
                }
                // One that was never shown may still turn up: no other one then.
                bool const seen = m_run.machines.size() > before && m_run.machines.back().seen;
                m_run.last = m_run.last || !seen;
            }
            if (end) return *end;
            if (unnoted) return Problem(RunError::Internal);
            if (started.error) return Map(started.error);

            RemoteLoad load;
            {
                Lock lock(*this);
                SetPhase(RunPhase::Connecting);
                m_run.commands.clear(); // of a session before
                m_run.computedMs = -1;
                m_run.machines.back().connecting = true;
                load = m_run.request.load;
            }
            making.to = std::move(started.ssh);
            making.call.emplace(making.stop, [&making] { making.link = making.ssh.link(making.to); });
            while (!making.call->Wait(kTickMs))
                if (auto const why = WantsToEnd()) return *why;
            making.call->Finish();
            link = std::move(making.link);
            if (!link) return Problem(RunError::Internal, "no connection could be prepared");
            session = std::make_unique<RemoteSession>(*link, load, m_host.session, &m_clock);
            return Work(client, *session);
        }

        // On the thread of VastClient::Start.
        void OnRenting(VastEvent const& e, size_t before)
        {
            Lock lock(*this);
            if (e.kind == VastEvent::Kind::Renting)
            {
                Machine m;
                m.offer = e.offer, m.askedMs = m_clock.NowMs(), m.label = e.rental->Label();
                std::optional<VastRental> rental = *e.rental;
                m_run.tried.insert(e.offer.machine);
                m_run.machines.reserve(before + 1);
                // Nothing throws from here on.
                if (m_run.machines.size() > before)
                {
                    m_run.machines.pop_back(); // the one before was refused
                    Note([] { return "It was not rented"; });
                }
                m_run.machines.push_back(std::move(m));
                m_run.rental = std::move(rental);
                m_run.open = true;
                m_run.watchdog = RemoteMachine::Watchdog::Unknown; // that of a machine before says nothing about this one
                NoteRenting(e.offer);
                SetPhase(RunPhase::Renting);
                return;
            }
            Machine& m = m_run.machines.back();
            m.offer = e.offer;
            if (e.rental)
            {
                m_run.rental = *e.rental;
                m.id = e.rental->Id(), m.label = e.rental->Label();
            }
            if (e.kind == VastEvent::Kind::Rented)
            {
                Note([&] { return "Rented: instance " + std::to_string(m.id) + ", " + Dollars(m.offer.perHour) + " per hour"; });
                SetPhase(RunPhase::Starting);
            }
            else if (e.kind == VastEvent::Kind::Destroying) SetPhase(RunPhase::Destroying);
            else if (e.kind == VastEvent::Kind::Waiting)
            {
                m.seen = true;
                m_detail = e.text;
            }
        }

        // From the connection until nothing more is wanted of the machine.
        RunProblem Work(VastClient& client, RemoteSession& session)
        {
            RunProblem end = Watch(client, session);
            // The last answers too. What is closed at once sends nothing any more.
            if (HandOver(session)) std::this_thread::sleep_for(std::chrono::milliseconds(kTickMs));
            return end;
        }

        // Tells the session what was answered and cancelled. True: an answer was among it.
        bool HandOver(RemoteSession& session)
        {
            std::vector<Command> commands;
            {
                std::lock_guard lock(m_mutex);
                commands.swap(m_run.commands);
            }
            for (Command const& c : commands) c.stored ? session.Stored(c.session) : session.Cancel(c.session);
            return std::any_of(commands.begin(), commands.end(), [](Command const& c) { return c.stored; });
        }

        RunProblem Watch(VastClient& client, RemoteSession& session)
        {
            RemoteEvent event;
            bool held = false; // there was no memory for it yet
            int silent = 0;

            // Once it ends: results on their way are waited for until the first of these.
            std::optional<RunProblem> end;
            int64_t pause = 0, fetchUntil = 0, fetchMost = INT64_MAX;
            uint64_t counted = 0; // of the bytes received

            // While there is no connection: is the machine still there?
            std::optional<int64_t> checkAt;
            int gone = 0, stopped = 0;
            VastCheck check;
            std::atomic<bool> stopCheck{false};
            std::optional<Background> checking;

            for (;;)
            {
                HandOver(session);
                auto const asked = std::chrono::steady_clock::now();
                bool more = held || session.Next(event, kTickMs), arrived = false;
                // At once and with nothing: the session is over, and could not even say so.
                silent = !more && std::chrono::steady_clock::now() - asked < std::chrono::milliseconds(kTickMs / 2) ? silent + 1 : 0;
                if (silent >= 3) return end ? *end : Problem(RunError::Internal, "the session ended without a word");
                for (int n = 1; more; more = n++ < kEventsAtOnce && session.Next(event, 0))
                {
                    if (event.kind == RemoteEvent::Kind::Ended)
                    {
                        CountTraffic(session);
                        return end ? *end : RunProblem{Map(event.end), 0, event.code, event.text};
                    }
                    held = true;
                    try
                    {
                        arrived = OnSession(event) || arrived;
                    }
                    catch (std::bad_alloc const&)
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds(kTickMs));
                        break;
                    }
                    held = false;
                }
                uint64_t const received = CountTraffic(session);

                if (!end)
                {
                    end = WantsToEnd();
                    if (!end) end = Feed(session);
                    if (end)
                    {
                        pause = (end->kind == RunError::Stopped ? 1 : 2) * m_host.stopFetchMs;
                        fetchUntil = m_clock.NowMs() + pause;
                        counted = received;
                    }
                }
                if (end)
                {
                    Lock lock(*this);
                    int64_t const now = m_clock.NowMs();
                    if (m_run.stop) fetchMost = std::min(fetchMost, now + m_host.stopFetchMostMs);
                    if (arrived || received - counted >= kFetchBytes) fetchUntil = now + pause, counted = received;
                    EndPictures(lock, *end, !m_run.atOnce && now < std::min(fetchUntil, fetchMost) && !Beyond(now, kDestroyS));
                    if (std::none_of(m_run.pictures.begin(), m_run.pictures.end(), [](auto const& p) { return p.second.stage == Stage::Given; })) return *end;
                    // Without a connection, why it was lost stays.
                    SetPhase(RunPhase::Fetching, m_run.connected ? std::string() : std::move(m_detail));
                    continue;
                }

                if (checking && checking->Wait(0))
                {
                    checking->Finish();
                    checking.reset();
                    gone = check.state == VastCheck::State::Gone ? gone + 1 : 0;
                    stopped = check.state == VastCheck::State::NotRunning ? stopped + 1 : 0;
                    std::string const& words = check.message.empty() ? check.status : check.message;
                    if (gone >= kGoneLooks) return Problem(RunError::MachineGone);
                    if (stopped >= kStoppedLooks) return Problem(RunError::MachineStopped, words);
                    checkAt = m_clock.NowMs() + kCheckMs;
                }
                bool connected = false;
                {
                    std::lock_guard lock(m_mutex);
                    connected = m_run.connected;
                }
                if (connected) checkAt.reset(), gone = stopped = 0;
                else if (!checkAt) checkAt = m_clock.NowMs() + kCheckMs;
                else if (!checking && m_clock.NowMs() >= *checkAt)
                {
                    stopCheck = false;
                    std::optional<VastRental> rental;
                    {
                        std::lock_guard lock(m_mutex);
                        rental = m_run.rental;
                    }
                    checking.emplace(stopCheck, [&, rental] { check = client.Check(*rental, stopCheck); });
                }
            }
        }

        uint64_t CountTraffic(RemoteSession const& session) // received so far
        {
            RemoteTraffic const t = session.Traffic();
            std::lock_guard lock(m_mutex);
            m_run.machines.back().traffic = t;
            return t.received;
        }

        // Gives the session as many pictures as it works on at a time, so that one is begun only when it can be finished.
        std::optional<RunProblem> Feed(RemoteSession& session)
        {
            Lock lock(*this);
            Machine const& machine = m_run.machines.back();
            Run::Pace const& pace = m_run.pace.tiles > 0 ? m_run.pace : m_run.first;
            double const perTile = pace.tiles > 0 ? pace.seconds / pace.tiles : machine.offer.estimate.tileSeconds;
            size_t held = 0, given = 0;
            double seconds = 0, in = 0, out = 0;
            auto const count = [&](Picture const& p) {
                RemotePicture const& w = p.want.picture;
                double const pixels = static_cast<double>(w.width) * w.height;
                if (!p.at.arriving) seconds += static_cast<double>(std::max<int64_t>(p.want.tiles - p.at.tilesDone, 0)) * perTile;
                in += kUpPerPixel * pixels * (1 - p.at.up);
                out += kDownPerPixel * pixels * w.scale * w.scale * (1 - p.at.down);
            };
            for (auto const& [id, p] : m_run.pictures)
            {
                held += p.stage != Stage::Waiting;
                if (p.stage == Stage::Given) ++given, count(p);
            }
            while (!m_run.waiting.empty() && held < static_cast<size_t>(std::max(m_host.session.inFlight, 1)))
            {
                uint64_t const id = m_run.waiting.front();
                Picture& p = m_run.pictures.at(id);
                count(p);
                // The first one is always worth it: the machine is paid for, and how fast it is shows only then.
                if (auto const end = Beyond(m_clock.NowMs(), seconds + kDestroyS + kFetchS, in, out); end && (given > 0 || m_run.computed))
                {
                    if (given > 0) break; // with what these show, or free, it may fit after all
                    m_run.accepting = false;
                    return end;
                }
                p.session = session.Add(p.want.picture);
                p.stage = Stage::Given;
                m_run.bySession[p.session] = id;
                m_run.waiting.pop_front();
                ++held, ++given;
            }
            return {};
        }

        // Its tiles are done. Pictures overlap on the machine, so what one takes is the time since the end of the one before, if both
        // ends were seen as they happened and not told after a reconnect.
        void Computed(Progress& p)
        {
            int64_t const now = m_clock.NowMs();
            bool const seen = p.beganMs >= 0;
            if (seen && m_run.computedMs >= 0) p.tookMs = now - m_run.computedMs;
            m_run.computedMs = seen ? now : -1;
            p.arriving = true;
        }

        // True: a piece of a result has arrived. Without memory it throws, and the event can be told again.
        bool OnSession(RemoteEvent& event)
        {
            using K = RemoteEvent::Kind;
            Lock lock(*this);
            Machine& machine = m_run.machines.back();
            RunEvent e;
            switch (event.kind)
            {
            case K::Connected:
                // The first time also when it is Unknown, which is what it was until now.
                if ((!machine.connected || event.machine.watchdog != m_run.watchdog) && event.machine.watchdog != RemoteMachine::Watchdog::Ok)
                {
                    RemoteMachine::Watchdog const said = event.machine.watchdog;
                    e.kind = Kind::Watchdog, e.watchdog = said;
                    Push(std::move(e));
                    Note([&] {
                        return said == RemoteMachine::Watchdog::NoKey     ? "The machine cannot destroy itself: its watchdog has no key"
                               : said == RemoteMachine::Watchdog::Failing ? "The machine cannot destroy itself: its watchdog fails"
                                                                          : "The machine does not say whether it can destroy itself";
                    });
                }
                m_run.watchdog = event.machine.watchdog;
                m_run.connected = machine.loads = machine.connected = true;
                Note([] { return "Connected"; });
                m_detail.clear();
                m_run.connectedAt = std::chrono::steady_clock::now();
                if (m_phase == RunPhase::Connecting) SetPhase(RunPhase::Loading);
                else Changed();
                return false;
            case K::Lost:
                m_run.connected = false;
                m_run.computedMs = -1;
                for (auto& [id, p] : m_run.pictures) p.at.beganMs = -1;
                NoteTrouble(machine, "The connection was lost", event.text, true);
                m_detail = std::move(event.text), m_done = m_total = 0;
                Changed();
                return false;
            case K::Trying:
                NoteTrouble(machine, "No connection", event.text, false);
                m_detail = std::move(event.text);
                Changed();
                return false;
            case K::Loading:
                if (event.stage == "download")
                {
                    Machine::File& f = machine.files[event.file];
                    if (event.done < f.done) f.again += f.done;
                    f.done = event.done, f.total = event.total;
                }
                if (m_phase != RunPhase::Fetching) SetPhase(RunPhase::Loading, event.stage + " " + event.file, event.done, event.total);
                return false;
            case K::Loaded:
                if (m_phase != RunPhase::Fetching) SetPhase(RunPhase::Working);
                return false;
            default: break;
            }

            auto const known = m_run.bySession.find(event.picture);
            if (known == m_run.bySession.end()) return false; // given back meanwhile, and Cancel is on its way
            auto const it = m_run.pictures.find(known->second);
            Picture& p = it->second;
            Progress& at = p.at;
            double const part = event.total > 0 ? static_cast<double>(std::clamp<int64_t>(event.done, 0, event.total)) / static_cast<double>(event.total) : 0;
            bool arrived = false;
            e.picture = it->first, e.done = event.done, e.total = event.total, e.bytes = event.bytes;
            switch (event.kind)
            {
            case K::Uploading:
                e.kind = Kind::Uploading;
                at = {}, at.up = part, at.there = part >= 1;
                break;
            case K::Queued:
                e.kind = Kind::Queued;
                at = {}, at.up = 1, at.there = true;
                break;
            case K::Running:
                e.kind = Kind::Running;
                at.tilesDone = event.done, at.up = 1, at.there = true;
                if (event.done == 0) at.beganMs = m_clock.NowMs();
                if (part < 1) at.arriving = false;
                else if (!at.arriving) Computed(at);
                m_run.computed = m_run.computed || event.done > 0;
                break;
            case K::Downloading:
                e.kind = Kind::Downloading;
                if (!at.arriving) Computed(at);
                arrived = event.done > at.parts;
                at.up = 1, at.there = m_run.computed = true;
                at.down = std::max(at.down, part), at.parts = std::max(at.parts, event.done);
                break;
            case K::Done:
            {
                e.kind = Kind::Done, e.ticket = {it->first, ++m_lastTicket};
                double seconds = event.result.seconds;
                e.result = std::move(event.result);
                try
                {
                    Push(std::move(e));
                }
                catch (...)
                {
                    event.result = std::move(e.result);
                    throw;
                }
                p.stage = Stage::Told, p.toldMs = m_clock.NowMs(), p.ticket = m_lastTicket;
                if (at.tookMs > 0) seconds = std::min(seconds, static_cast<double>(at.tookMs) / 1000);
                if (p.want.tiles > 0 && seconds > 0)
                {
                    Run::Pace& pace = m_run.first.tiles > 0 ? m_run.pace : m_run.first;
                    pace.seconds += seconds, pace.tiles += static_cast<double>(p.want.tiles);
                }
                m_run.computed = true;
                m_run.bySession.erase(known);
                return true;
            }
            case K::Failed:
                e.kind = Kind::Failed, e.problem = {Map(event.failure), 0, event.code, event.text};
                lock.trash.reserve(1);
                Push(std::move(e));
                ++m_run.failed;
                Note([&] { // not which one
                    return std::string("A picture failed: ") + RunErrorName(Map(event.failure)) +
                           (event.code.empty() ? "" : ", the worker's code " + Redacted(event.code, 60));
                });
                m_run.bySession.erase(known);
                lock.trash.push_back(m_run.pictures.extract(it));
                return false;
            default: return false;
            }
            Push(std::move(e));
            return arrived;
        }

        RunHost const m_host;
        VastSystemClock m_systemClock;
        VastClock& m_clock;

        std::atomic<bool> m_abandon{false}, m_closing{false}, m_yield{false}; // m_yield: the retry in the background

        mutable std::mutex m_mutex;
        std::condition_variable m_wake, m_told, m_over; // Loop, Next, Shutdown
        std::deque<std::shared_ptr<Op>> m_ops;
        std::shared_ptr<Op> m_current;
        bool m_destroying = false; // a Destroy waits or is under way
        bool m_finished = false, m_news = false;
        uint64_t m_lastRequest = 0, m_lastDebt = 0, m_lastTicket = 0;
        std::deque<RunEvent> m_events;
        std::vector<Debt> m_debts;
        Run m_run;
        RunPhase m_phase = RunPhase::Idle;
        std::string m_detail;
        int64_t m_done = 0, m_total = 0;
        RunRecord m_record;
        bool m_recording = false; // a file for `m_run` has begun
        bool m_marked = false;    // and it has its mark, which goes when the run ends
        OpenRun m_mark;           // what it says
        bool m_markTaken = false; // that of an earlier start was looked for. The thread's, and Start's while that waits

        int64_t m_retryAt = 0, m_lookedMs = 0; // Loop's
        bool m_lastTry = false;
        std::thread m_thread;
    };

    RemoteRun::RemoteRun(RunHost host) : m_impl(std::make_unique<Impl>(std::move(host))) {}
    RemoteRun::~RemoteRun() = default;

    uint64_t RemoteRun::TestKey(std::shared_ptr<VastTransport> with)
    {
        auto op = std::make_shared<Impl::Op>();
        op->what = Impl::Op::What::Key, op->with = std::move(with);
        return m_impl->Look(std::move(op));
    }
    uint64_t RemoteRun::FindLeftovers()
    {
        auto op = std::make_shared<Impl::Op>();
        op->what = Impl::Op::What::Leftovers;
        return m_impl->Look(std::move(op));
    }
    uint64_t RemoteRun::Search(VastNeeds needs, VastLimits limits)
    {
        auto op = std::make_shared<Impl::Op>();
        op->what = Impl::Op::What::Search, op->needs = std::move(needs), op->limits = std::move(limits);
        return m_impl->Look(std::move(op));
    }
    uint64_t RemoteRun::Destroy(std::vector<VastRental> machines) { return m_impl->Destroy(machines); }
    bool RemoteRun::DestroyAgain() { return m_impl->DestroyAgain(); }
    uint64_t RemoteRun::Forget(std::string label) { return m_impl->Forget(std::move(label)); }
    RunStart RemoteRun::Start(RunRequest&& request) { return m_impl->Start(request); }
    RunAdd RemoteRun::Add(RunPicture&& picture) { return m_impl->Add(picture); }
    bool RemoteRun::Cancel(uint64_t picture) { return m_impl->Cancel(picture); }
    void RemoteRun::Saved(RunTicket done, std::optional<bool> onDisk) { m_impl->Answer(done, true, onDisk); }
    void RemoteRun::SaveFailed(RunTicket done) { m_impl->Answer(done, false); }
    void RemoteRun::Stop(bool atOnce) { m_impl->Stop(atOnce); }
    RunState RemoteRun::State() const { return m_impl->State(); }
    bool RemoteRun::Next(RunEvent& event, int64_t waitMs) { return m_impl->Next(event, waitMs); }
    bool RemoteRun::Shutdown(int64_t waitMs) { return m_impl->Shutdown(waitMs); }
}
