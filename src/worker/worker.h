// The worker's state and rules (PROTOCOL.md): the pictures it holds, the model, and the two threads that compute.
// Connections come and go; only the current one is told what happens.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "backend.h"
#include "connection.h"
#include "encode.h"
#include "hash.h"
#include "wire_frame.h"

namespace srup {

struct WorkerLimits {
    int pictures = 8;
    int64_t pixels_in = int64_t(1) << 26;            // 8192 x 8192
    int64_t pixels_out = int64_t(1) << 28;           // 16384 x 16384
    uint64_t result_bytes = uint64_t(4) << 30;       // the next picture waits when this much is held
    // Not in `welcome`:
    int side = 65536;                                // of a picture's input: keeps the number of parts small
    uint64_t input_bytes = uint64_t(2) << 30;        // of all pictures not yet computed
    std::chrono::milliseconds stall = std::chrono::minutes(10);  // work without progress for this long is stalled
};

// Whether a thread gets on with its work.
class Activity {
public:
    void step() { last_ = Clock::now().time_since_epoch().count(); }  // the work began or went on
    void rest() { last_ = 0; }  // there is none, or it waits for something else
    bool stalled(std::chrono::milliseconds limit) const {
        const Clock::rep last = last_;
        return last != 0 && Clock::now().time_since_epoch() - Clock::duration(last) > limit;
    }

private:
    using Clock = std::chrono::steady_clock;
    std::atomic<Clock::rep> last_{0};
};

class Worker {
public:
    // watchdog_file: where the machine's watchdog keeps its state for `welcome`; may be empty
    Worker(Backend& backend, const WorkerLimits& limits, std::string watchdog_file = {});
    ~Worker();

    // The new connection takes the place of the one before, which is told nothing from now on.
    void attach(const std::shared_ptr<Connection>& c);
    void detach(const Connection& c);  // the connection has ended
    // One frame of the current connection, on its reader thread, one at a time. False: the connection is to end.
    bool handle(Connection& c, wire::Frame& f);
    // Whether a load or a picture, also one no longer wanted, has made no progress for too long. Any thread.
    bool stalled() const { return gpu_work_.stalled(limits_.stall) || finish_work_.stalled(limits_.stall); }

private:
    enum class State { Receiving, Queued, Running, Done, Failed };
    struct Picture {
        std::string id;
        PictureSettings set;
        wire::PartGrid grid;
        State state = State::Receiving;
        std::shared_ptr<uint8_t[]> rgb;  // until it runs
        std::vector<bool> have;
        int missing = 0;
        std::optional<Sha256> hash;  // of the first hashed_rows rows of parts; only the reader thread uses the two
        int hashed_rows = 0;
        int tiles = 0, tiles_done = 0;
        bool forgotten = false;  // cancelled or acknowledged
        Cancel cancel;
        std::chrono::steady_clock::time_point started;
        std::shared_ptr<const Result> result;
        std::string code, message;  // of Failed
        uint64_t input_bytes() const {
            return static_cast<uint64_t>(set.width) * static_cast<uint64_t>(set.height) * 3;
        }
    };
    using PicturePtr = std::shared_ptr<Picture>;

    bool on_hello(Connection& c, const wire::Json& h);
    bool on_load(Connection& c, const wire::Json& h);
    bool on_picture(Connection& c, const wire::Json& h);
    bool on_part(Connection& c, wire::Frame& f);
    bool on_get(Connection& c, const wire::Json& h);
    bool on_forget(Connection& c, const wire::Json& h, bool may_be_all);

    // The rest is called with m_ held (the loops take it themselves).
    wire::Json state_json(const Picture& p) const;
    wire::Json result_json(const Picture& p, const char* type) const;
    wire::Json loaded_json() const;
    void tell(const wire::Json& frame);  // the current client, once it said hello
    void complete(const PicturePtr& p);  // every part is there and right
    void fail(const PicturePtr& p, const Status& why);
    void forget(PicturePtr p);
    void drop_input(Picture& p);
    void lose_device(std::unique_lock<std::mutex>& lk, const std::string& message);
    bool may_run() const;

    void gpu_loop();
    void load_model(std::unique_lock<std::mutex>& lk);
    void run_picture(std::unique_lock<std::mutex>& lk);
    void finish_loop();

    Backend& backend_;
    const WorkerLimits limits_;
    const std::string watchdog_file_, boot_;
    const wire::Json gpu_;
    Activity gpu_work_, finish_work_;  // of the two threads

    std::mutex m_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::shared_ptr<Connection> attached_, client_;  // client_: attached_ after its hello

    std::map<std::string, PicturePtr> pictures_;
    std::deque<PicturePtr> queue_;
    uint64_t input_held_ = 0, result_held_ = 0;

    std::optional<LoadSettings> wanted_, loading_, loaded_;  // asked for and not begun; being loaded; ready
    std::shared_ptr<Cancel> load_cancel_;
    wire::Json binding_;  // of loaded_

    PicturePtr finishing_;  // computed, being blended and encoded by the second thread
    std::unique_ptr<Rendered> rendered_;

    std::thread gpu_thread_, finish_thread_;
};

}  // namespace srup
