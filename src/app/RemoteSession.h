// The application's side of the worker protocol (src/worker/PROTOCOL.md): sends pictures to srup-worker on a rented machine
// and brings their results back, over any RemoteLink. Plain C++ without Windows or WinRT, like Vast.h.
//
// It keeps the protocol's rules about money: a lost connection is made again and the work goes on where it was, nothing is
// computed or sent twice without need, and a machine that does not get on with the work ends the session with a reason.
// It rents and destroys nothing: after Ended, or when everything is done, its owner destroys the machine.
//
// Threads: the session has its own. Every function here may be called from any thread and returns at once, except Next, which
// waits for the time given, and the destructor, which waits for the session's threads. Events come from one queue: take
// them with Next on one thread, the owner's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "RemoteLink.h"
#include "srup.h"

namespace srup_app
{
    // ---- what is asked for ---------------------------------------------------------------------------------------

    // The model, with the names of PROTOCOL.md (`load`).
    struct RemoteLoad
    {
        std::string model = "int8"; // int8, flash-int8, bf16
        std::string vae = "vae";    // vae, taef1
        std::string vaePrecision = "fp16";
        std::string int8Path = "auto"; // auto, fused, dequant
    };

    // width x height RGB pixels of 8 bits, rows without padding.
    using RemotePixels = std::shared_ptr<uint8_t const[]>;

    struct RemotePicture
    {
        int width = 0, height = 0;
        int scale = 2, creativity = 4;
        double timestep = 0, overlap = 0.25;
        std::string attention = "default";
        bool exactInput = false;
        int64_t seed = 0;
        std::string tiling = "fitted"; // area, fitted, grid1024, whole
        bool tilePipeline = true;
        int lowBits = 4; // of the result: 0, 4, 8
        bool webpInput = true, webpResult = true; // lossless WebP, or raw pixels for a line faster than the processor
        int jpegQuality = 0; // 1 to 100: the result comes as JPEG of that quality, with lowBits 0, from a machine that knows it; from an
                             // older one without loss, by webpResult. 0: always without loss
        // Called when the picture's turn to be sent comes, on a thread of the session that does nothing else, and again if the
        // machine loses the picture: it must then give the same pixels. Null, or an exception: the picture fails. The session
        // holds the pixels only until the machine has them all, and of two pictures at most.
        // The end of the session waits for a call under way, so it must not wait for the thread that destroys the session (the
        // user interface's, say). What it holds, and the deleter of the pixels, may be freed on any thread.
        std::function<RemotePixels()> pixels;
    };

    struct RemoteOptions
    {
        std::string app = "SR Upscale";      // our name and version, for the worker
        int64_t firstMs = 5 * 60000;         // for the first connection; until then a rejected key may only be too early
        int64_t reconnectMs = 5 * 60000;     // without a working connection, later
        int64_t pingMs = 15000;
        int64_t deadMs = 60000;              // no byte came and none of a part went: the connection is dead (later on a slow line)
        int64_t noProgressMs = 10 * 60000;   // the machine owes something and nothing advances
        int64_t salvageMs = 60000;           // before an end: for the next piece of a result that is done
        int inFlight = 5;                    // pictures from fetching their pixels until Stored; the worker may allow fewer
        uint64_t resultBytes = uint64_t{4} << 30; // of the same pictures' results here, 6 bytes a pixel; one always goes
    };

    // ---- what comes back -----------------------------------------------------------------------------------------

    // The model that computed a result, checked as strictly as srup_job_import_layer does.
    struct RemoteBinding
    {
        std::string engine; // srup_engine_version of the machine's engine
        std::string transformerName, transformerFingerprint, vaeName, vaeFingerprint;
        uint64_t transformerBytes = 0, vaeBytes = 0;
        srup_generation generation = SRUP_GEN_NONE;
        srup_variant variant = SRUP_VARIANT_NONE;
        srup_precision precision = SRUP_PRECISION_BF16;
        srup_vae_layout vaeLayout = SRUP_VAE_NONE;
        srup_vae_precision vaePrecision = SRUP_VAE_FP16;
        int32_t int8Path = 0;   // 0 none, 1 fused, 2 dequantized
        float timestep = 0;     // of a result; 0 in Loaded
        std::string attention;  // the same; empty in Loaded
    };
    // Fills the three structs, which then point to each other and into `binding`: keep all four until the import returns.
    void FillLayerSource(RemoteBinding const& binding, srup_file_info& transformer, srup_file_info& vae, srup_layer_source& source);

    // A result as srup_job_import_layer takes it.
    struct RemoteResult
    {
        std::unique_ptr<uint16_t[]> pixels; // interleaved RGB, 3 * width * height
        int width = 0, height = 0, lowBits = 0;
        double seconds = 0; // the machine's time for it
        RemoteBinding binding;
        size_t StrideBytes() const { return size_t{6} * static_cast<size_t>(width); }
    };

    struct RemoteMachine
    {
        enum class Watchdog
        {
            Unknown, // it has not said, or not lately
            Ok,
            NoKey,  // these two: the machine cannot destroy itself
            Failing
        };
        Watchdog watchdog = Watchdog::Unknown;
        std::string worker; // its version
        int64_t api = 0;    // SRUP_API_VERSION there
        std::string gpuName, gpuCompute, gpuDriver; // empty when the worker does not know
        uint64_t gpuMemory = 0;
        int64_t pixelsIn = 0, pixelsOut = 0; // the largest picture and result
    };

    // Why one picture failed. The others go on.
    enum class RemoteFailure
    {
        None,
        NoPixels,        // the callback gave none, or others than the first time
        BadRequest,      // a setting the worker does not accept
        TooLarge,
        OutOfMemory,     // of the graphics card or of the machine
        Engine,          // any other error of the engine there
        Damaged,         // parts arrived damaged again and again
        WorkerRestarted, // the worker ended twice while it had this picture: the picture may be the cause
        HostMemory,      // no memory here for the result
        Refused          // anything else the worker says
    };

    // Why the session ended by itself.
    enum class RemoteEnd
    {
        None,
        HostKey,       // RemoteLink::Failure
        NoProgram,     // the same
        KeyRejected,   // the same, at least once in the time for connecting that is now over
        NoConnection,  // for longer than the options allow
        Version,       // the worker speaks another protocol
        Protocol,      // the other side broke the protocol again and again
        Download,      // the machine could not download the model
        LoadFailed,    // it could not load it; `code` is the worker's
        DeviceLost,    // its graphics card
        OutOfMemory,   // two pictures in a row did not fit
        EngineFailing, // three pictures in a row failed in the engine
        NoProgress,
        Restarts,      // the worker ended again and again, and not because of a picture
        Refused,       // it accepts no picture though it holds none of ours
        Internal       // here: out of memory, or an error of the system
    };

    struct RemoteEvent
    {
        enum class Kind
        {
            None,
            Connected,   // `machine`; the first time and again after Lost
            Lost,        // the connection; it is being made again. `text`: why
            Trying,      // there is no connection yet, or again none, and it goes on trying. `text`: why, each time that changes
            Loading,     // `stage` (download, verify, load), `file`, `done` of `total` bytes
            Loaded,      // `binding`; again when the worker had to load it again
            // Of `picture`. After a restart of the worker these may begin again.
            Uploading,   // `done` of `total` parts are sent, `bytes` in all
            Queued,      // the machine has it
            Running,     // `done` of `total` tiles
            Downloading, // `done` of `total` parts are here, `bytes` in all
            Done,        // `result`. Answer every one: Stored once it is safe, and Stored or Cancel also when saving failed. Until
                         // then the machine keeps its copy, and the session cannot tell a machine that hangs from one that waits
            Failed,      // `failure`, `code`, `text`
            // Of the session, the last event: `end`, `code`, `text`. Every result that was done and could still be fetched came
            // before it. Pictures without Done or Failed are not done.
            Ended
        };
        Kind kind = Kind::None;
        uint64_t picture = 0;
        int64_t done = 0, total = 0, bytes = 0;
        std::string stage, file;
        RemoteMachine machine;
        RemoteBinding binding;
        RemoteResult result;
        RemoteFailure failure = RemoteFailure::None;
        RemoteEnd end = RemoteEnd::None;
        std::string code; // the worker's own error code, if it was one
        std::string text; // technical, in English, cut and without control characters: for details, not a message
    };

    struct RemoteTraffic
    {
        uint64_t sent = 0, received = 0; // bytes, seen from here and without what SSH adds
    };

    // ---- the session ---------------------------------------------------------------------------------------------

    class RemoteSession
    {
    public:
        // Begins to connect at once, and to load the model as soon as that is done. The link and the clock (none: the system's)
        // must outlive the session; the clock is read from several threads.
        RemoteSession(RemoteLink& link, RemoteLoad load, RemoteOptions options = {}, VastClock* clock = nullptr);
        ~RemoteSession();
        RemoteSession(RemoteSession const&) = delete;
        RemoteSession& operator=(RemoteSession const&) = delete;

        // The picture's number in the events, never 0. Pictures are computed in this order. Also while others run.
        uint64_t Add(RemotePicture picture);
        // Forgets it here and on the machine, also when it is done: no event of it comes after this.
        void Cancel(uint64_t picture);
        void CancelAll();
        // The result of Done is stored, or saving it failed for good: the machine may forget it, and its place is free.
        // Every Done needs this or Cancel. Without it nothing notices when the machine hangs.
        void Stored(uint64_t picture);

        // Waits up to `waitMs` (real time) for the next event. False: none came, or none will: after Ended, and after Close.
        // `event` is emptied first. Progress that was not taken in time is replaced by the newer one.
        bool Next(RemoteEvent& event, int64_t waitMs);
        RemoteTraffic Traffic() const;
        // Ends everything now, without fetching or telling anything more. What the machine was doing goes on there.
        void Close();

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };
}
