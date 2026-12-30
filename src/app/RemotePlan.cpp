#include "RemotePlan.h"

#include "Sizes.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <utility>

namespace srup_app
{
    namespace
    {
        // The published files (Downloader.cpp).
        constexpr uint64_t kInt8Bytes = 4002479920, kFlashBytes = 2077009336, kBf16Bytes = 7929931224;
        constexpr uint64_t kVaeBytes = 167666902, kTaef1Bytes = 9848636;
        // The worker's limits (src/worker/worker.h).
        constexpr int kSide = 65536;
        constexpr int64_t kPixelsIn = int64_t{1} << 26, kPixelsOut = int64_t{1} << 28;
        constexpr int64_t kTileBytes = int64_t{8} << 30; // kMaxTileBytes of engine_backend.cpp, at six bytes a pixel
    }

    // ---- which steps need the graphics card here -----------------------------------------------------------------

    GpuSteps GpuStepsOf(UpscaleOptions const& o, RemoteColor kind)
    {
        GpuSteps steps;
        steps.tone = o.tone && (o.toneHighlights > 0 || o.toneShadows > 0);
        steps.color = o.colorRestore != ColorRestoreMode::Never &&
                      (kind == RemoteColor::Colorizer || kind == RemoteColor::Adapter || kind == RemoteColor::Restorer ||
                       kind == RemoteColor::Painter);
        steps.faces = o.smallFaces;
        return steps;
    }

    LocalOnly LocalOnlyOf(UpscaleOptions const& o)
    {
        if (EarlierPasses(o) > 0) return LocalOnly::Passes;
        if (o.resize.mode == ResizeMode::Auto) return LocalOnly::None; // it has scales of its own
        return o.twice ? LocalOnly::Sixteen : o.resize.mode == ResizeMode::TrueSize ? LocalOnly::TrueSize : LocalOnly::None;
    }

    UpscaleOptions WithoutGpuSteps(UpscaleOptions o, GpuSteps steps)
    {
        if (steps.tone) o.tone = false;
        if (steps.color) o.colorRestore = ColorRestoreMode::Never;
        if (steps.faces) o.smallFaces = false;
        return o;
    }

    bool WithoutSkin(UpscaleOptions& o, int32_t device)
    {
        if (device >= 0 || o.skinTones == SkinTones::Off) return false;
        o.skinTones = SkinTones::Off;
        return true;
    }

    // ---- the model on the machine --------------------------------------------------------------------------------

    std::optional<RemoteModel> RemoteModelOf(srup_variant variant, srup_precision precision, uint64_t fileBytes)
    {
        bool const int8 = precision == SRUP_PRECISION_INT8_CONVROT;
        if (variant == SRUP_VARIANT_4B && int8 && fileBytes == kInt8Bytes) return RemoteModel::Int8;
        if (variant == SRUP_VARIANT_FLASH && int8 && fileBytes == kFlashBytes) return RemoteModel::Flash;
        if (variant == SRUP_VARIANT_4B && precision == SRUP_PRECISION_BF16 && fileBytes == kBf16Bytes) return RemoteModel::Bf16;
        return std::nullopt;
    }

    RemoteLoad LoadFor(RemoteModel model, bool taef1, VaePrecision precision, bool int8Fused)
    {
        RemoteLoad load;
        load.model = model == RemoteModel::Flash ? "flash-int8" : model == RemoteModel::Bf16 ? "bf16" : "int8";
        load.vae = taef1 ? "taef1" : "vae";
        load.vaePrecision = taef1 || precision == VaePrecision::Bf16 ? "bf16" : "fp16"; // TAEF1 runs in nothing else
        load.int8Path = model == RemoteModel::Bf16 || int8Fused ? "auto" : "dequant";
        return load;
    }

    double ModelBytes(RemoteLoad const& load)
    {
        uint64_t const model = load.model == "flash-int8" ? kFlashBytes : load.model == "bf16" ? kBf16Bytes : kInt8Bytes;
        return static_cast<double>(model + (load.vae == "taef1" ? kTaef1Bytes : kVaeBytes));
    }

    int GpuRamMiB(RemoteModel model) { return model == RemoteModel::Flash ? 5800 : model == RemoteModel::Bf16 ? 11500 : 8000; }

    double ModelFactor(RemoteModel model) { return model == RemoteModel::Flash ? 0.7 : model == RemoteModel::Bf16 ? 1.55 : 1.0; }

    // ---- the pictures --------------------------------------------------------------------------------------------

    PictureRefusal CheckSize(int width, int height, int scale)
    {
        if (width <= 0 || height <= 0) return PictureRefusal::Unreadable;
        int64_t const area = int64_t{width} * height;
        if (width > kSide || height > kSide || area > kPixelsIn) return PictureRefusal::TooLarge;
        if (area * scale * scale > kPixelsOut) return PictureRefusal::ResultTooLarge;
        return PictureRefusal::None;
    }

    PictureRefusal CheckTiles(int64_t tilePixels) { return tilePixels > kTileBytes / 6 ? PictureRefusal::TooManyTiles : PictureRefusal::None; }

    int LowBitsFor(UpscaleOptions const& o, OutputFormat format)
    {
        if (format == OutputFormat::Jpeg) return 0;
        bool const after = o.fidelity > 0 || o.sharpen > 0 || o.colorFix != ColorFix::None || o.skinTones != SkinTones::Off ||
                           o.colorRestore != ColorRestoreMode::Never || o.resizeBack || o.resize.mode == ResizeMode::Auto;
        return after ? 8 : 0;
    }

    int FetchQuality(int quality) { return (quality + 101) / 2; }

    char const* WireTiling(srup_tiling tiling)
    {
        return tiling == SRUP_TILING_AREA       ? "area"
               : tiling == SRUP_TILING_FITTED   ? "fitted"
               : tiling == SRUP_TILING_GRID1024 ? "grid1024"
                                                : nullptr;
    }

    bool WorkerTakes(srup_tiling tiling, bool takesArea) { return WireTiling(tiling) && (tiling != SRUP_TILING_AREA || takesArea); }

    RemotePicture PictureFor(PlannedPicture const& p, PictureChoices const& c, UpscaleOptions const& o)
    {
        RemotePicture picture;
        picture.width = p.width;
        picture.height = p.height;
        picture.scale = p.scale;
        picture.creativity = o.resize.mode == ResizeMode::Auto ? o.buckets.creativity : o.creativity;
        picture.overlap = c.overlap;
        picture.attention = c.attention == SRUP_ATTENTION_FLASH2 ? "flash2"
                            : c.attention == SRUP_ATTENTION_MEA  ? "mea"
                            : c.attention == SRUP_ATTENTION_INT8 ? "int8"
                                                                 : "default";
        picture.seed = c.seed;
        char const* const tiling = WireTiling(c.tiling);
        picture.tiling = tiling ? tiling : ""; // refused before it comes to this; the worker would refuse it too
        picture.tilePipeline = c.tilePipeline;
        picture.lowBits = LowBitsFor(o, c.format);
        picture.jpegQuality = c.format == OutputFormat::Jpeg && c.jpegQuality > 0 ? FetchQuality(c.jpegQuality) : 0;
        return picture;
    }

    bool SameButColors(std::wstring_view held, std::wstring_view key)
    {
        if (!held.starts_with(key)) return false;
        std::wstring_view const rest = held.substr(key.size());
        if (rest.find(L"|touch") != std::wstring_view::npos) return false;
        return rest.empty() || rest == L"|grey" || rest == L"|grey?" || rest.starts_with(L"|paint ");
    }

    // ---- paid results that are not saved ---------------------------------------------------------------------------

    ImportFate FateOf(srup_status status, bool hasPixels, bool hasInput)
    {
        if (status == SRUP_OK) return ImportFate::Imported;
        return status == SRUP_E_HOST_OUT_OF_MEMORY && hasPixels && hasInput ? ImportFate::Keep : ImportFate::GiveUp;
    }

    PaidStep PaidStepOf(PaidKind kind, bool sameSettings, bool saveAutomatically, bool pasted)
    {
        if (kind == PaidKind::None) return PaidStep::None;
        if (!sameSettings) return PaidStep::Ask;
        if (kind == PaidKind::Raw) return PaidStep::Import;
        return saveAutomatically && !pasted ? PaidStep::Write : PaidStep::Stays;
    }

    bool SaveFirstOffered(bool saveAutomatically, bool anyPasted, bool treeCopy) { return saveAutomatically && !anyPasted && !treeCopy; }

    bool AgreedToLose(PaidKeys const& agreed, uint64_t id, std::wstring_view key)
    {
        auto const it = agreed.find(id);
        return it != agreed.end() && it->second == key;
    }

    bool AgreedToLose(PaidKeys const& agreed, PaidKeys const& now)
    {
        return std::all_of(now.begin(), now.end(), [&](auto const& p) { return AgreedToLose(agreed, p.first, p.second); });
    }

    void SaveFirst::Begin(PaidKeys results)
    {
        m_waiting = std::move(results);
        m_saved.clear();
        m_active = true;
        m_failed = false;
    }

    void SaveFirst::Written(uint64_t id, bool onDisk)
    {
        auto const it = m_waiting.find(id);
        if (it == m_waiting.end()) return;
        if (onDisk) m_saved.insert(m_waiting.extract(it)); // no memory is needed for it
        else
        {
            m_waiting.erase(it);
            m_failed = true;
        }
    }

    void SaveFirst::Gone(uint64_t id) { m_waiting.erase(id); }

    SaveFirst::Step SaveFirst::Now() const
    {
        if (!m_active) return Step::None;
        if (!m_waiting.empty()) return Step::Wait;
        return m_failed ? Step::Stop : Step::Go;
    }

    PaidKeys SaveFirst::End()
    {
        m_active = m_failed = false;
        m_waiting.clear();
        return std::exchange(m_saved, {});
    }

    // ---- the offer -----------------------------------------------------------------------------------------------

    VastLimits LimitsOf(RemoteSettings const& s)
    {
        VastLimits limits; // the reliability, the idle time and the kinds of hosts stay as they are
        limits.maxPerHour = s.maxPerHour;
        limits.maxPerRun = s.maxPerRun;
        limits.ignoredFile = s.ignoredFile;
        return limits;
    }

    VastNeeds NeedsFor(RemoteModel model, RemoteLoad const& load, std::vector<PlannedPicture> const& pictures, int lowBits)
    {
        VastNeeds needs;
        needs.gpuRamMiB = GpuRamMiB(model);
        needs.diskGb = 30;
        needs.maxMinutes = kRunMinutes;
        needs.job.pictures = 0;
        needs.job.modelBytes = ModelBytes(load);
        needs.job.modelFactor = ModelFactor(model);
        double tiles = 0;
        for (PlannedPicture const& p : pictures)
        {
            if (p.refusal != PictureRefusal::None) continue;
            double const in = static_cast<double>(p.width) * p.height;
            ++needs.job.pictures;
            tiles += static_cast<double>(p.tiles) * p.tileArea;
            needs.job.bytesUp += 3 * in;
            needs.job.bytesDown += (lowBits > 0 ? 6 : 4) * in * p.scale * p.scale; // the low bits do not shrink
        }
        needs.job.tiles = static_cast<int64_t>(std::ceil(tiles));
        return needs;
    }

    bool Selectable(VastOffer const& o) { return !o.overRunLimit && !o.overTimeLimit; }

    Agreed AgreedFor(VastOffer const& chosen, VastLimits const& limits)
    {
        Agreed agreed;
        agreed.perHour = std::min(limits.maxPerHour, 1.25 * chosen.perHour);
        agreed.total = limits.maxPerRun;
        agreed.estimate = std::min(limits.maxPerRun, std::max(1.5 * chosen.estimate.cost, chosen.estimate.cost + 0.05));
        return agreed;
    }

    std::vector<VastOffer> ChosenFirst(std::vector<VastOffer> offers, size_t chosen, Agreed const& agreed)
    {
        if (chosen >= offers.size()) return {};
        auto const at = offers.begin() + static_cast<std::ptrdiff_t>(chosen);
        std::rotate(offers.begin(), at, at + 1);
        std::erase_if(offers, [&](VastOffer const& o) {
            return !Selectable(o) || o.perHour > agreed.perHour || o.estimate.cost > agreed.estimate;
        });
        return offers;
    }

    // ---- texts ---------------------------------------------------------------------------------------------------

// A new RunError must not compile without its text.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(error : 4062)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
#endif
    std::wstring_view ErrorTextId(RunError e)
    {
        switch (e)
        {
        case RunError::None: return {};
        case RunError::Cancelled: return L"RemoteErrCancelled";
        case RunError::Stopped: return L"RemoteErrStopped";
        case RunError::CostLimit: return L"RemoteErrCostLimit";
        case RunError::TimeLimit: return L"RemoteErrTimeLimit";
        case RunError::NotSaved: return L"RemoteErrNotSaved";
        case RunError::NoKey: return L"RemoteErrNoKey";
        case RunError::SshKeys: return L"RemoteErrSshKeys";
        case RunError::MachineGone: return L"RemoteErrMachineGone";
        case RunError::MachineStopped: return L"RemoteErrMachineStopped";
        case RunError::Internal: return L"RemoteErrInternal";
        case RunError::BadRequest: return L"RemoteErrBadRequest";
        case RunError::Network: return L"RemoteErrNetwork";
        case RunError::Busy: return L"RemoteErrBusy";
        case RunError::KeyRejected: return L"RemoteErrKeyRejected";
        case RunError::NoCredit: return L"RemoteErrNoCredit";
        case RunError::NotFound: return L"RemoteErrNotFound";
        case RunError::VastRejected: return L"RemoteErrVastRejected";
        case RunError::VastServer: return L"RemoteErrVastServer";
        case RunError::VastBadReply: return L"RemoteErrVastBadReply";
        case RunError::IgnoredList: return L"RemoteErrIgnoredList";
        case RunError::Journal: return L"RemoteErrJournal";
        case RunError::JournalInUse: return L"RemoteErrJournalInUse";
        case RunError::OpenRental: return L"RemoteErrOpenRental";
        case RunError::NoOffer: return L"RemoteErrNoOffer";
        case RunError::OffersTaken: return L"RemoteErrOffersTaken";
        case RunError::RentUnclear: return L"RemoteErrRentUnclear";
        case RunError::StartTimeout: return L"RemoteErrStartTimeout";
        case RunError::StartFailed: return L"RemoteErrStartFailed";
        case RunError::WrongMachine: return L"RemoteErrWrongMachine";
        case RunError::PriceChanged: return L"RemoteErrPriceChanged";
        case RunError::OtherKey: return L"RemoteErrOtherKey";
        case RunError::HostKey: return L"RemoteErrHostKey";
        case RunError::NoSshProgram: return L"RemoteErrNoSshProgram";
        case RunError::SshRejected: return L"RemoteErrSshRejected";
        case RunError::NoConnection: return L"RemoteErrNoConnection";
        case RunError::WorkerVersion: return L"RemoteErrWorkerVersion";
        case RunError::WorkerProtocol: return L"RemoteErrWorkerProtocol";
        case RunError::ModelDownload: return L"RemoteErrModelDownload";
        case RunError::ModelLoad: return L"RemoteErrModelLoad";
        case RunError::DeviceLost: return L"RemoteErrDeviceLost";
        case RunError::MachineOutOfMemory: return L"RemoteErrMachineOutOfMemory";
        case RunError::EngineFailing: return L"RemoteErrEngineFailing";
        case RunError::NoProgress: return L"RemoteErrNoProgress";
        case RunError::WorkerRestarts: return L"RemoteErrWorkerRestarts";
        case RunError::WorkerRefused: return L"RemoteErrWorkerRefused";
        case RunError::NoPixels: return L"RemoteErrNoPixels";
        case RunError::PictureSettings: return L"RemoteErrPictureSettings";
        case RunError::PictureTooLarge: return L"RemoteErrPictureTooLarge";
        case RunError::PictureOutOfMemory: return L"RemoteErrPictureOutOfMemory";
        case RunError::PictureEngine: return L"RemoteErrPictureEngine";
        case RunError::PictureDamaged: return L"RemoteErrPictureDamaged";
        case RunError::PictureEndsWorker: return L"RemoteErrPictureEndsWorker";
        case RunError::NoMemoryHere: return L"RemoteErrNoMemoryHere";
        case RunError::PictureRefused: return L"RemoteErrPictureRefused";
        }
        return {};
    }

    namespace
    {
        // Another machine may do better: not for what this PC, the account, the worker's image or the pictures cause.
        bool OfTheMachine(RunError e)
        {
            switch (e)
            {
            case RunError::MachineGone:
            case RunError::MachineStopped:
            case RunError::StartTimeout:
            case RunError::StartFailed:
            case RunError::HostKey:
            case RunError::SshRejected:
            case RunError::NoConnection:
            case RunError::WorkerProtocol:
            case RunError::ModelDownload:
            case RunError::ModelLoad:
            case RunError::DeviceLost:
            case RunError::MachineOutOfMemory:
            case RunError::EngineFailing:
            case RunError::NoProgress:
            case RunError::WorkerRestarts: return true;
            case RunError::None:
            case RunError::Cancelled:
            case RunError::Stopped:
            case RunError::CostLimit:
            case RunError::TimeLimit:
            case RunError::NotSaved:
            case RunError::NoKey:
            case RunError::SshKeys:
            case RunError::Internal:
            case RunError::BadRequest:
            case RunError::Network:
            case RunError::Busy:
            case RunError::KeyRejected:
            case RunError::NoCredit:
            case RunError::NotFound:
            case RunError::VastRejected:
            case RunError::VastServer:
            case RunError::VastBadReply:
            case RunError::IgnoredList:
            case RunError::Journal:
            case RunError::JournalInUse:
            case RunError::OpenRental:
            case RunError::NoOffer:
            case RunError::OffersTaken:
            case RunError::RentUnclear:
            case RunError::WrongMachine:
            case RunError::PriceChanged:
            case RunError::OtherKey:
            case RunError::NoSshProgram:
            case RunError::WorkerVersion:
            case RunError::WorkerRefused:
            case RunError::NoPixels:
            case RunError::PictureSettings:
            case RunError::PictureTooLarge:
            case RunError::PictureOutOfMemory:
            case RunError::PictureEngine:
            case RunError::PictureDamaged:
            case RunError::PictureEndsWorker:
            case RunError::NoMemoryHere:
            case RunError::PictureRefused: break;
            }
            return false;
        }
    }
#if defined(_MSC_VER)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif

    bool CannotDestroyItself(RunState const& s)
    {
        bool const silent = s.watchdog == RemoteMachine::Watchdog::Unknown && s.welcomed; // before that it could not say anything
        return s.rented && (s.watchdog == RemoteMachine::Watchdog::NoKey || s.watchdog == RemoteMachine::Watchdog::Failing || silent);
    }

    RemoteLine LineOf(RunState const& s)
    {
        switch (s.phase)
        {
        case RunPhase::Idle:
        case RunPhase::Looking:
        case RunPhase::Preparing: break;
        case RunPhase::Renting: return RemoteLine::Renting;
        case RunPhase::Starting: return RemoteLine::Starting;
        case RunPhase::Connecting: return RemoteLine::Connecting;
        case RunPhase::Loading: return s.detail.starts_with("download") ? RemoteLine::Downloading : RemoteLine::Loading;
        case RunPhase::Working: return RemoteLine::Working;
        case RunPhase::Fetching: return RemoteLine::Fetching;
        case RunPhase::Destroying: return RemoteLine::Destroying;
        }
        return RemoteLine::Preparing;
    }

    double ProgressOf(RunState const& s, int64_t tilesDone, int64_t tilesAll)
    {
        bool const computing = s.phase == RunPhase::Working || s.phase == RunPhase::Fetching || s.phase == RunPhase::Destroying;
        if (!computing || tilesAll <= 0) return -1;
        return std::clamp(static_cast<double>(tilesDone) / static_cast<double>(tilesAll), 0.0, 1.0);
    }

    RemoteTrouble TroubleOf(RunState const& s)
    {
        if (!s.running || s.connected) return RemoteTrouble::None;
        if (s.phase == RunPhase::Connecting) return s.detail.empty() ? RemoteTrouble::None : RemoteTrouble::NotYet;
        // Loading begins with the connection.
        bool const after = s.phase == RunPhase::Loading || s.phase == RunPhase::Working || s.phase == RunPhase::Fetching;
        return after ? RemoteTrouble::Lost : RemoteTrouble::None;
    }

    EndMachines EndMachinesOf(RunState const& s, RunError why)
    {
        EndMachines told;
        told.last = s.machines > 0 && OfTheMachine(why);
        // With one machine and the same reason no second one could be had: the reason of the end is the first one's.
        told.first = s.firstFault && !(s.machines < 2 && why == s.firstFault.kind);
        return told;
    }

    bool CreditMayHelp(RunError e) { return e == RunError::NoCredit || e == RunError::MachineStopped; }

    std::wstring Money(double dollars)
    {
        if (!(dollars > 0)) dollars = 0;
        // Not up for what the binary form of an amount adds: 0.07 is 7.000000000000001 cents.
        auto const cents = static_cast<int64_t>(std::ceil(std::min(dollars, 1e12) * 100 - 1e-6));
        int64_t const rest = cents % 100;
        return L"$" + std::to_wstring(cents / 100) + (rest < 10 ? L".0" : L".") + std::to_wstring(rest);
    }

    // ---- the settings --------------------------------------------------------------------------------------------

    Settings SettingsToSave(Settings now, RemoteSettings const& ofFile, bool test)
    {
        if (test) now.remote = ofFile;
        return now;
    }

    // ---- machines left -------------------------------------------------------------------------------------------

    bool OnlyAnotherKeyHelps(RunError e) { return e == RunError::NoKey || e == RunError::KeyRejected || e == RunError::OtherKey; }

    bool LookAgain(RunError problem, VastLeftovers const& last)
    {
        if (OnlyAnotherKeyHelps(problem)) return false;
        return problem != RunError::None || !last.running.empty() ||
               std::any_of(last.possible.begin(), last.possible.end(), [](VastRental const& r) { return !r.OtherKey(); });
    }

    bool LeftoverShown(RunState const& s, bool run, RunError problem, VastLeftovers const& last, bool noted)
    {
        if (run || problem == RunError::JournalInUse) return false; // else they are the other copy's
        if (noted && problem != RunError::None && problem != RunError::Cancelled) return true; // it could not be looked for
        auto const shown = [&](VastRental const& r) {
            return std::none_of(s.unsettled.begin(), s.unsettled.end(), [&](RunMachine const& m) { return m.label == r.Label(); });
        };
        return std::any_of(last.running.begin(), last.running.end(), shown) || std::any_of(last.possible.begin(), last.possible.end(), shown);
    }

    bool KeepAwake(RunState const& s)
    {
        return s.phase == RunPhase::Destroying ||
               std::any_of(s.unsettled.begin(), s.unsettled.end(), [](RunMachine const& m) { return !OnlyAnotherKeyHelps(m.last.kind); });
    }

    bool HasExifChunk(std::istream& file)
    {
        unsigned char b[12];
        auto const read = [&](size_t n) { return static_cast<bool>(file.read(reinterpret_cast<char*>(b), static_cast<std::streamsize>(n))); };
        if (!read(8)) return false;
        bool const png = !std::memcmp(b, "\x89PNG\r\n\x1a\n", 8);
        if (!png && (std::memcmp(b, "RIFF", 4) || !read(4) || std::memcmp(b, "WEBP", 4))) return false;
        while (read(8))
        {
            // PNG: size, type, data, checksum. WebP: type, size, data to an even length.
            if (!std::memcmp(png ? b + 4 : b, png ? "eXIf" : "EXIF", 4)) return true;
            uint32_t const size = png ? uint32_t{b[0]} << 24 | uint32_t{b[1]} << 16 | uint32_t{b[2]} << 8 | b[3]
                                      : uint32_t{b[7]} << 24 | uint32_t{b[6]} << 16 | uint32_t{b[5]} << 8 | b[4];
            if (!file.seekg(png ? std::streamoff{size} + 4 : std::streamoff{size} + (size & 1), std::ios::cur)) return false;
        }
        return false;
    }

    // ---- closing the window --------------------------------------------------------------------------------------

    CloseFacts FactsOf(RunState const& s, bool writing, bool unsaved, bool late, bool left)
    {
        CloseFacts f;
        f.run = s.running;
        f.writing = writing;
        f.unsettled = !s.unsettled.empty();
        // A machine that could not be destroyed stays `rented`: it is unsettled, or the window would wait for ever.
        f.destroying = !s.running && s.unsettled.empty() && (s.rented || s.phase == RunPhase::Destroying);
        f.unsaved = unsaved;
        f.late = late;
        f.left = left;
        return f;
    }

    // One question in one closing, whichever of the two comes first: from Trying no way leads back to Stopping.
    CloseStep RemoteClose::GiveUpMachine(CloseStep question)
    {
        m_state = State::Trying;
        return question;
    }

    CloseStep RemoteClose::AskForUnsaved()
    {
        m_state = State::Leaving;
        return CloseStep::AskUnsaved;
    }

    CloseStep RemoteClose::Shut()
    {
        m_state = State::ShuttingDown;
        return CloseStep::Shutdown;
    }

    CloseStep RemoteClose::Requested(CloseFacts const& f)
    {
        if (m_state == State::Open)
        {
            if (f.run) return CloseStep::AskStop;
            if (f.unsettled) return GiveUpMachine(CloseStep::AskGiveUp);
            if (f.destroying || f.writing)
            {
                m_state = State::Stopping;
                return CloseStep::Wait;
            }
            if (f.left) return GiveUpMachine(CloseStep::AskLeft);
            return f.unsaved ? AskForUnsaved() : CloseStep::Close;
        }
        if (m_state == State::Stopping && (f.unsettled || ((f.run || f.destroying) && f.late))) return GiveUpMachine(CloseStep::AskGiveUp);
        return CloseStep::Wait;
    }

    void RemoteClose::Agreed()
    {
        if (m_state == State::Open) m_state = State::Stopping;
    }

    // Before Shutdown, which is final: after it "Keep open" could not be kept.
    CloseStep RemoteClose::GiveUp(CloseFacts const& f)
    {
        if (m_state != State::Trying) return CloseStep::Wait;
        return f.unsaved || f.writing ? AskForUnsaved() : Shut();
    }

    CloseStep RemoteClose::LoseUnsaved() { return m_state == State::Leaving ? Shut() : CloseStep::Wait; }

    void RemoteClose::Stay()
    {
        if (m_state == State::Trying || m_state == State::Leaving) m_state = State::Open;
    }

    CloseStep RemoteClose::Changed(CloseFacts const& f)
    {
        bool const busy = f.run || f.writing || f.destroying;
        switch (m_state)
        {
        case State::Stopping:
            if (busy) break;
            if (f.unsettled) return GiveUpMachine(CloseStep::AskGiveUp);
            if (f.left) return GiveUpMachine(CloseStep::AskLeft);
            return f.unsaved ? AskForUnsaved() : Shut();
        case State::Trying:
            if (busy || f.unsettled || f.left) break;
            return f.unsaved ? AskForUnsaved() : Shut(); // it is gone after all
        case State::ShuttingDown:
            if (!m_shutDown || f.writing) break;
            m_state = State::Done;
            return CloseStep::Close;
        case State::Open:
        case State::Leaving:
        case State::Done: break;
        }
        return CloseStep::Wait;
    }

    void RemoteClose::ShutDown()
    {
        if (m_state == State::ShuttingDown) m_shutDown = true;
    }

    bool RemoteClose::Closing() const { return m_state != State::Open && m_state != State::Done; }
}
