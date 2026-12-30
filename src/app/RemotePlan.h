// The decisions of upscaling pictures on a rented GPU that need no window: which steps stay on this PC, what the machine
// loads, which pictures can be sent, what is asked of vast.ai and agreed to, the ids of the texts, and how the window closes
// meanwhile. Plain C++ without WinUI or windows.h; of Settings.h only the types are used (Settings.cpp needs Windows).
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <srup.h>

#include "RemoteRun.h"
#include "Settings.h"
#include "Sizes.h"
#include "Vast.h"

namespace srup_app
{
    // The published worker, by digest. 0.6.1
    inline constexpr char kWorkerImage[] =
        "ghcr.io/speedyrulz/srup-worker@sha256:ac145693e3ef42f78364a6e563f7e27081f0288a2a229009f4d3bd11629a79d6";
    // Whether that one knows the tiles of 0.4.1 (`area`). As long as it does not, no machine is rented for them (WorkerTakes).
    inline constexpr bool kWorkerTakesArea = true;

    // ---- which steps need the graphics card here -----------------------------------------------------------------

    enum class RemoteColor { None, Model, Colorizer, Adapter, Restorer, Painter, Missing }; // MainWindow::ColorKind, same order

    struct GpuSteps
    {
        bool tone = false, color = false, faces = false; // faces: Small face fix, which draws on tiles of this PC
        explicit operator bool() const { return tone || color || faces; }
        // Those of these that are not in `other`.
        GpuSteps Without(GpuSteps other) const { return {tone && !other.tone, color && !other.color, faces && !other.faces}; }
        // Those that the user is asked about. Small face fix is on from the start, so that a run is without it is only said.
        GpuSteps Asked() const { return {tone, color, false}; }
    };
    GpuSteps GpuStepsOf(UpscaleOptions const& o, RemoteColor kind); // by the settings, whatever models are installed
    UpscaleOptions WithoutGpuSteps(UpscaleOptions o, GpuSteps steps);
    // Ways to upscale that only this PC has, of the options in effect: nothing is rented for them. In this order.
    enum class LocalOnly { None, Passes, Sixteen, TrueSize };
    LocalOnly LocalOnlyOf(UpscaleOptions const& o);
    // Skin tones is made here, of the result: off without a card for it (`device` negative). True: it was on.
    bool WithoutSkin(UpscaleOptions& o, int32_t device);

    // ---- the model on the machine --------------------------------------------------------------------------------

    enum class RemoteModel { Int8 = 0, Flash = 1, Bf16 = 2 };
    // Only the published files: nothing for any other, such as a converted or fine-tuned one.
    std::optional<RemoteModel> RemoteModelOf(srup_variant variant, srup_precision precision, uint64_t fileBytes);
    RemoteLoad LoadFor(RemoteModel model, bool taef1, VaePrecision precision, bool int8Fused);
    double ModelBytes(RemoteLoad const& load); // model + VAE
    int GpuRamMiB(RemoteModel model);
    double ModelFactor(RemoteModel model); // time per tile against INT8

    // ---- the pictures --------------------------------------------------------------------------------------------

    enum class PictureRefusal
    {
        None,
        Unreadable,
        TooLarge,
        ResultTooLarge,
        TooManyTiles,
        TooSmall,
        TouchedUp // not of the picture itself: a machine cannot make its touch-up. Its row stays as it is (Waits)
    };
    // Whether a picture that is not sent waits for a run on this PC. The others have failed.
    inline bool Waits(PictureRefusal refusal) { return refusal == PictureRefusal::TouchedUp; }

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
    PictureRefusal CheckTiles(int64_t tilePixels); // of all tiles together (srup_grid): the machine holds them in memory
    // Of the result: 8 when anything is done to it here, else 0. None for a JPEG either: it does not keep what they hold, and they are
    // three of the about four bytes a pixel that are fetched.
    int LowBitsFor(UpscaleOptions const& o, OutputFormat format);
    // For a result that becomes a JPEG file of `quality`: the quality of the JPEG in which a machine sends it (RemotePicture::jpegQuality).
    // Halfway from that to 100: the file is made here, after what is still done to the result, so that both lose something.
    int FetchQuality(int quality);

    // The tiles by their name in PROTOCOL.md; null: a machine is not asked for them.
    char const* WireTiling(srup_tiling tiling);
    // Whether the published worker can make them. Not asked of the stand-in (RemoteFake), which knows them all.
    bool WorkerTakes(srup_tiling tiling, bool takesArea = kWorkerTakesArea);

    struct PictureChoices // the creativity comes from the options
    {
        double overlap;
        srup_attention attention;
        srup_tiling tiling; // of the job that takes the result
        bool tilePipeline;
        int64_t seed;
        OutputFormat format; // of the saved result
        int jpegQuality = 0; // of a JPEG file that is all that becomes of the result; else 0, and it comes without loss
    };
    RemotePicture PictureFor(PlannedPicture const& p, PictureChoices const& c, UpscaleOptions const& o); // without `pixels`

    // ---- what a result is saved with -------------------------------------------------------------------------------

    struct FileChoice
    {
        OutputFormat format = OutputFormat::Png;
        int32_t jpegQuality = 95;
        friend bool operator==(FileChoice const&, FileChoice const&) = default;
    };
    inline FileChoice FileChoiceOf(Settings const& s) { return {s.outputFormat, s.jpegQuality}; }

    // The options of a picture upscaled on a rented GPU, and the file it was fetched for, in place of the user's, while its result
    // is saved or reported: saving reads the settings. Everything between the two ends runs through on the UI thread: it must not
    // wait, nor open a window.
    // `test`: with the stand-in for vast.ai; a made-up result gets a name of its own and never lands in a tree copy.
    class WithOptions
    {
    public:
        WithOptions(Settings& settings, UpscaleOptions const& options, FileChoice const& file, bool test)
            : m_settings(settings), m_options(options), m_suffix(test ? settings.suffix + L"_TEST" : settings.suffix), m_location(settings.outputLocation),
              m_file(FileChoiceOf(settings)), m_advanced(settings.advanced)
        {
            static_assert(std::is_nothrow_swappable_v<UpscaleOptions>);
            std::swap(settings.options, m_options); // nothing throws once the user's are touched: they would not come back
            settings.suffix.swap(m_suffix);
            ++s_active;
            settings.advanced = true; // `options` are what it was made with, whole: the button has had its say (InEffect), and may be another by now
            if (test && settings.outputLocation == OutputLocation::TreeCopy) settings.outputLocation = OutputLocation::BesideImage;
            settings.outputFormat = file.format;
            settings.jpegQuality = file.jpegQuality;
        }
        ~WithOptions()
        {
            m_settings.options = std::move(m_options);
            m_settings.suffix = std::move(m_suffix);
            m_settings.outputLocation = m_location;
            m_settings.outputFormat = m_file.format;
            m_settings.jpegQuality = m_file.jpegQuality;
            m_settings.advanced = m_advanced;
            --s_active;
        }
        WithOptions(WithOptions const&) = delete;
        WithOptions& operator=(WithOptions const&) = delete;
        static bool Active() { return s_active > 0; } // then nothing is Simple, however a run here once began the picture

    private:
        Settings& m_settings;
        UpscaleOptions m_options;
        std::wstring m_suffix;
        OutputLocation m_location;
        FileChoice m_file;
        bool m_advanced;
        static inline int s_active = 0; // on the UI thread alone
    };

    // JobKey of a result that is not saved yet (`held`), against `key`, the settings' without a colour step in it: whether the two
    // differ in nothing but that step, which the held one has at its end ("|paint ...", "|grey", "|grey?"). A touch-up ("|touch ...") is
    // something else.
    bool SameButColors(std::wstring_view held, std::wstring_view key);

    // ---- paid results that are not saved ---------------------------------------------------------------------------

    enum class ImportFate
    {
        Imported,
        Keep,  // this PC had no memory for it: as it came it can be imported later
        GiveUp // it would fail again, or something of it is missing
    };
    ImportFate FateOf(srup_status status, bool hasPixels, bool hasInput);

    // What a click on Upscale does with a picture's paid result.
    enum class PaidKind { None, Job, Raw }; // Raw: as it came, ImportFate::Keep
    enum class PaidStep
    {
        None,   // there is none
        Write,
        Import, // and then as with a job
        Stays,  // it is not saved by itself: Save as
        Ask     // it is of other settings, and would be replaced
    };
    PaidStep PaidStepOf(PaidKind kind, bool sameSettings, bool saveAutomatically, bool pasted);

    // Whether those of other settings can be saved before they are replaced. Not in a copy of the folder tree: its names are fixed,
    // so the old result would have the name of the new one.
    bool SaveFirstOffered(bool saveAutomatically, bool anyPasted, bool treeCopy);

    using PaidKeys = std::map<uint64_t, std::wstring>; // paid results, by picture: the JobKey each was made with
    // Whether the user has agreed to lose this one, and each of these: the result asked about, not a later one of the picture.
    bool AgreedToLose(PaidKeys const& agreed, uint64_t id, std::wstring_view key);
    bool AgreedToLose(PaidKeys const& agreed, PaidKeys const& now);

    // The paid results that are saved before a run replaces them: it starts when each is on the disk, or gone with its picture.
    class SaveFirst
    {
    public:
        enum class Step { None, Wait, Go, Stop }; // Stop: one was not saved. Go and Stop only when nothing is left to wait for
        void Begin(PaidKeys results);
        void Written(uint64_t id, bool onDisk); // nothing for a picture that is not waited for
        void Gone(uint64_t id);
        Step Now() const;
        PaidKeys End(); // those that are saved; None from then on
        // Whether a picture is upscaled now that its result is saved: it still shows that one, and the settings ask for another.
        static bool Again(std::wstring_view resultKey, std::wstring_view savedKey, bool sameSettings) { return resultKey == savedKey && !sameSettings; }

    private:
        bool m_active = false, m_failed = false;
        PaidKeys m_waiting, m_saved;
    };

    // ---- the offer -----------------------------------------------------------------------------------------------

    VastLimits LimitsOf(RemoteSettings const& s);
    // Of the pictures that are not refused. `lowBits`: of their results (LowBitsFor).
    VastNeeds NeedsFor(RemoteModel model, RemoteLoad const& load, std::vector<PlannedPicture> const& pictures, int lowBits);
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
    // A machine is there that cannot destroy itself, or, once it was connected, has not said whether it can (`watchdog` is Unknown:
    // that has a text of its own). It stays so when the connection is lost.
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

    // NoKey, KeyRejected and OtherKey: trying again is of no use until there is another key.
    bool OnlyAnotherKeyHelps(RunError e);
    // Search for leftovers again without being asked, after a while. Not for those of another key alone.
    bool LookAgain(RunError problem, VastLeftovers const& last);
    // Whether the last search has found a machine, running or possible, that a line of the bar tells of: one that is not in
    // State().unsettled, which has its own. `run`: the window's run is not over; then they are of before it. `noted`: a rental is
    // noted on the disk; then a search that failed, for want of a key too, has a line as well.
    bool LeftoverShown(RunState const& s, bool run, RunError problem, VastLeftovers const& last, bool noted);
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
        bool left = false;    // LeftoverShown
    };
    CloseFacts FactsOf(RunState const& s, bool writing, bool unsaved, bool late, bool left = false);

    // AskLeft: a machine of an earlier start may still be running and cost money. It is answered as AskGiveUp is.
    enum class CloseStep { Close, AskStop, AskGiveUp, AskLeft, AskUnsaved, Wait, Shutdown };

    // What to do when the window is to close. An answer to a question that no longer counts gives Wait.
    class RemoteClose
    {
    public:
        CloseStep Requested(CloseFacts const& f); // the X, Alt+F4
        void Agreed();                            // Yes to AskStop
        CloseStep GiveUp(CloseFacts const& f);    // Yes to AskGiveUp or AskLeft; results in memory are still asked for
        CloseStep LoseUnsaved();                  // Yes to AskUnsaved
        void Stay();                              // No to any of the four
        CloseStep Changed(CloseFacts const& f);   // after every event, write and tick; never AskStop
        void ShutDown();                          // RemoteRun::Shutdown has returned
        bool Closing() const;

    private:
        enum class State { Open, Stopping, Trying, Leaving, ShuttingDown, Done };
        CloseStep GiveUpMachine(CloseStep question);
        CloseStep AskForUnsaved();
        CloseStep Shut();
        State m_state = State::Open;
        bool m_shutDown = false;
    };
}
