// The decisions of upscaling pictures on a rented GPU that need no window: which steps stay on this PC, what the machine
// loads, which pictures can be sent, what is asked of vast.ai and agreed to, the ids of the texts, and how the window closes
// meanwhile. Plain C++ without WinUI or windows.h; of Settings.h only the types are used (Settings.cpp needs Windows).
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <srup.h>

#include "RemoteRun.h"
#include "Settings.h"
#include "Sizes.h"
#include "Vast.h"

namespace srup_app
{
    // The published worker, by digest. 0.4.0
    inline constexpr char kWorkerImage[] =
        "ghcr.io/speedyrulz/srup-worker@sha256:12c294460fa178264bc631f1f679ad0b9fe578129147826d49d98686e6b89707";

    // ---- which steps need the graphics card here -----------------------------------------------------------------

    enum class RemoteColor { None, Model, Colorizer, Adapter, Restorer, Missing }; // MainWindow::ColorKind, same order

    struct GpuSteps
    {
        bool tone = false, color = false;
        explicit operator bool() const { return tone || color; }
    };
    GpuSteps GpuStepsOf(UpscaleOptions const& o, RemoteColor kind); // by the settings, whatever models are installed
    UpscaleOptions WithoutGpuSteps(UpscaleOptions o, GpuSteps steps);

    // ---- the model on the machine --------------------------------------------------------------------------------

    enum class RemoteModel { Int8 = 0, Flash = 1, Bf16 = 2 };
    // Only the published files: nothing for any other, such as a converted or fine-tuned one.
    std::optional<RemoteModel> RemoteModelOf(srup_variant variant, srup_precision precision, uint64_t fileBytes);
    RemoteLoad LoadFor(RemoteModel model, bool taef1, VaePrecision precision, bool int8Fused);
    double ModelBytes(RemoteLoad const& load); // model + VAE
    int GpuRamMiB(RemoteModel model);
    double ModelFactor(RemoteModel model); // time per tile against INT8

    // ---- the pictures --------------------------------------------------------------------------------------------

    enum class PictureRefusal { None, Unreadable, TooLarge, ResultTooLarge, TooSmall };

    struct PlannedPicture
    {
        uint64_t id = 0;
        int width = 0, height = 0, scale = 0; // what goes into the model
        int64_t tiles = 0;
        double tileArea = 1; // of one tile, against 1024 x 1024
        PictureRefusal refusal = PictureRefusal::None;
    };

    // What the worker takes: 8192 x 8192 in and 16384 x 16384 out, as areas, and no side over 65536.
    PictureRefusal CheckSize(int width, int height, int scale);
    int LowBitsFor(UpscaleOptions const& o); // of the result: 8 when anything is done to it here, else 0

    struct PictureChoices // the creativity comes from the options
    {
        double overlap;
        srup_attention attention;
        Tiling tiling;
        bool tilePipeline;
        int64_t seed;
    };
    RemotePicture PictureFor(PlannedPicture const& p, PictureChoices const& c, UpscaleOptions const& o); // without `pixels`

    // ---- the offer -----------------------------------------------------------------------------------------------

    VastLimits LimitsOf(RemoteSettings const& s);
    // Of the pictures that are not refused.
    VastNeeds NeedsFor(RemoteModel model, RemoteLoad const& load, std::vector<PlannedPicture> const& pictures);
    inline constexpr int kRunMinutes = 240; // the time limit of every run: NeedsFor, RunRequest and the dialog
    bool Selectable(VastOffer const& o);    // neither over the run's limit nor over its time limit

    struct Agreed
    {
        double perHour = 0, total = 0;
        double estimate = 0; // the most that a stand-in's may be
    };
    Agreed AgreedFor(VastOffer const& chosen, VastLimits const& limits);
    // The chosen one, then those that may stand in for it, in their order. None that was not agreed to.
    std::vector<VastOffer> ChosenFirst(std::vector<VastOffer> offers, size_t chosen, Agreed const& agreed);

    // ---- texts ---------------------------------------------------------------------------------------------------

    std::wstring_view ErrorTextId(RunError e); // empty for None

    enum class RemoteLine { Preparing, Renting, Starting, Connecting, Downloading, Loading, Working, Fetching, Destroying };
    bool CannotDestroyItself(RunState const& s);
    RemoteLine LineOf(RunState const& s);
    double ProgressOf(RunState const& s, int64_t tilesDone, int64_t tilesAll); // 0..1; negative: not known

    // Said in place of the line of LineOf; `detail` has the reason.
    enum class RemoteTrouble
    {
        None,
        NotYet, // the first connection has failed so far, and is tried again
        Lost    // the machine was connected, and the connection is tried again
    };
    RemoteTrouble TroubleOf(RunState const& s);

    // Which machines the end of a run is told of, by name and number.
    struct EndMachines
    {
        bool first = false; // the first one was given up for another, which is not told by the reason of the end itself
        bool last = false;  // the reason lies with the last one (RunState::offer), so another may do better
    };
    EndMachines EndMachinesOf(RunState const& s, RunError why);
    bool CreditMayHelp(RunError e); // the way to vast.ai's billing page is offered
    std::wstring Money(double dollars); // "$0.07"; rounded up to the cent; never negative

    // ---- the settings --------------------------------------------------------------------------------------------

    // What goes into the settings file. In the test mode what is chosen about renting counts only until the window closes:
    // the file keeps what it had at the start, or a limit tried there would hold for real money later.
    Settings SettingsToSave(Settings now, RemoteSettings const& ofFile, bool test);

    // ---- machines left -------------------------------------------------------------------------------------------

    // Search for leftovers again without being asked, after a while.
    bool LookAgain(RunError problem, VastLeftovers const& last);
    // The PC must not sleep: a machine is being destroyed, or tried again.
    bool KeepAwake(RunState const& s);

    // A PNG or WebP with an EXIF block, which can hold a rotation that Windows does not tell of (ReadImageSize) but the engine
    // applies. Reads only the heads of the chunks.
    bool HasExifChunk(std::istream& file);

    // ---- closing the window --------------------------------------------------------------------------------------

    struct CloseFacts
    {
        bool run = false;
        bool writing = false; // a result waits, is imported or written, or the run's end is not handled yet
        bool unsettled = false, destroying = false;
        bool unsaved = false; // rented results are only in memory
        bool late = false;    // the window has waited for 30 s
    };
    CloseFacts FactsOf(RunState const& s, bool writing, bool unsaved, bool late);

    enum class CloseStep { Close, AskStop, AskGiveUp, AskUnsaved, Wait, Shutdown };

    // What to do when the window is to close. An answer to a question that no longer counts gives Wait.
    class RemoteClose
    {
    public:
        CloseStep Requested(CloseFacts const& f); // the X, Alt+F4
        void Agreed();                            // Yes to AskStop
        CloseStep GiveUp(CloseFacts const& f);    // Yes to AskGiveUp; results in memory are still asked for
        CloseStep LoseUnsaved();                  // Yes to AskUnsaved
        void Stay();                              // No to any of the three
        CloseStep Changed(CloseFacts const& f);   // after every event, write and tick; never AskStop
        void ShutDown();                          // RemoteRun::Shutdown has returned
        bool Closing() const;

    private:
        enum class State { Open, Stopping, Trying, Leaving, ShuttingDown, Done };
        CloseStep GiveUpMachine();
        CloseStep AskForUnsaved();
        CloseStep Shut();
        State m_state = State::Open;
        bool m_shutDown = false;
    };
}
