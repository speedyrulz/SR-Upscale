# Step 3: upscaling pictures on a rented GPU, in the app

Rests on SR-Upscale at `4b00b9f` (branch `claude/vast-app`). Paths without a folder are in `src/app/`. `Run:530` means
`MainWindow.Run.cpp` line 530; the same for `Queue:`, `Models:`, `Color:`, `Video:`, `Engine:`, `Restore:`, `Player:`, `Versions:`
(`MainWindow.<name>.cpp`), `Window:` is `MainWindow.xaml.cpp`. Line numbers are exact to a few lines. Nothing here was compiled or run.

## 0. The idea in ten lines

- `RemoteRun` (done) rents, uploads, computes, downloads, destroys. This step gives it pictures and saves its results.
- A picture is prepared by the code that prepares it today, moved into one function. Its result is imported into the fresh
  job made there; the job goes into `m_work[id]`, and today's `SaveResult` does the rest: colours by the small models, Color
  fix, Sharpen, resize back, metadata, record, sidecars, report. There is no second save path.
- `SaveResult`, `WriteResult`, `PostFor` and `AppendReport` read `Ctx().settings.options`. A remote result needs the options
  from when its picture joined. So those options are put into `Ctx().settings.options` for the length of that one call on the
  UI thread, and the user's are put back (`WithOptions`, 2.6). These four functions then stay unchanged for local pictures.
- One of three things runs at a time: a local run, a video run, a remote run.
- Status goes to the lines that show it today (`RunStatusText`, `RunProgress`). One new bar shows machines that may still
  cost money. One new dialog asks before renting.
- The worker image `0.4.0` is used as published. The app needs `srupengine.dll`, but no model and no NVIDIA card (cudart is
  linked statically: `src/engine/CMakeLists.txt:165`).

## 0.1 State of the build (this section wins over the others)

- All tasks are built and merged in PR 35. Not done yet: section 6.2, on a Windows PC.
- A start with `SRUP_REMOTE_BACKEND` set has a window of its own (`InstanceKey` in `SingleInstance.h`). It shares `SRUpscale.ini` with the normal one.
- From the reviews: `GiveUp` asks for unsaved results first. A Destroy that waits shows as Destroying. A PNG or WebP with an EXIF block is
  planned with the size the engine sees (`HasExifChunk`).
- The two addresses at vast.ai are in its public documentation (checked 2026-12-25).
- Task A: RemotePlan, Settings, all texts (with `RemoteTestTitle`, `RemoteTestMark`), project file, test lists.
- The user has answered section 9: yes to both.
- `PictureChoices` has no creativity. `ChosenFirst` holds the chosen offer to the same rules; an index out of range gives nothing.
- Resource keys. x:Uid with `.Text`: UpscaleOnLabel, RemoteSection, RemoteKeyNote, RemoteLimitNote, RemoteIgnoredNote (code reads `Str(L"RemoteIgnoredNote/Text")`).
  `.Content`: UpscaleOnThisPc, UpscaleOnRented, RemoteKeySaveButton, RemoteKeyTestButton, RemoteKeyRemoveButton, RemoteKeyLink (HyperlinkButton),
  RemoteIgnoredClear. `.Header` and AutomationProperties.Name: RemoteKeyBox, RemotePerHourBox, RemotePerRunBox, RemoteIgnoredHeader (x:Uid of the path TextBox).
  UpscaleOnCombo: AutomationProperties.Name and ToolTip only. Every other id is a plain key for `Str`/`StrF`. A wrong property fails when the XAML is loaded.
- The Browse button of the Remote page takes only its content from `Str(L"ModelsFolderBrowse/Content")`, not the x:Uid (its name says "models folder").

## 1. Files

| File | New | What goes in | Task |
| --- | --- | --- | --- |
| `RemotePlan.h/.cpp` | yes | All decisions without WinUI or `windows.h` (1.1) | A |
| `Settings.h/.cpp` | | `RemoteSettings`, four ini keys (4) | A |
| `Strings/en-US/Resources.resw` | | Every text of section 3 | A |
| `SRUpscale.vcxproj` | | The new files of all tasks: `ClInclude` near :158-201; `ClCompile` near :244, `NotUsing` precompiled header for `RemotePlan`, `RemoteHost`, `RemoteFake`; `MainWindow.Remote.cpp` like `MainWindow.Video.cpp` (`DependentUpon`) | A |
| `tests/unit/test_cpu_remoteplan.cpp`, `test_cpu_settings.cpp` | first | Tests (6) | A |
| `RemoteHost.h/.cpp` | yes | Windows only: builds the `RunHost`, key, journal folder, test mode (1.2) | B |
| `RemoteFake.h/.cpp` | yes | The stand-in for vast.ai and the machine; plain C++ (5) | B |
| `tests/unit/test_cpu_remotefake.cpp` | yes | Tests (6) | B |
| `tests/unit/CMakeLists.txt`, `src/worker/tests/CMakeLists.txt` | | Sources and test names. A first; B gets both when A is checked | A, then B |
| `MainWindow.Remote.cpp` | yes | The controller's window side: dialogs, run, results, bar, exit | C |
| `MainWindow.xaml`, `.xaml.h`, `.xaml.cpp`, `.Run.cpp`, `.Queue.cpp`, `.Color.cpp`, `.Video.cpp`, `.Restore.cpp`, `.Player.cpp`, `.Versions.cpp`, `.Engine.cpp` | | The hooks of 2.9 | C |
| `SettingsDialog.xaml`, `.xaml.h`, `.xaml.cpp` | | The Remote section (3.6) | D |
| `README.md` | | A short section "Rented GPU" and the line on what is sent | D |

`Queue.h/.cpp`, `RunPipeline.*`, `Engine.*`, `RemoteRun.*`, `RemoteSession.*`, `Vast.*` do not change. All files are LF.

### 1.1 `RemotePlan.h` (namespace `srup_app`)

Includes `Settings.h`, `Sizes.h`, `Vast.h`, `RemoteRun.h`, and nothing of Windows. Compiles in `srup_unit_cpu` (Windows) and
in `srup_remote_tests` (Linux). `Settings.cpp` uses `windows.h`, so this module may use only the types of `Settings.h`.

```cpp
// The published worker, by digest. 0.4.0
inline constexpr char kWorkerImage[] =
    "ghcr.io/speedyrulz/srup-worker@sha256:12c294460fa178264bc631f1f679ad0b9fe578129147826d49d98686e6b89707";

// ---- which steps need the graphics card here
enum class RemoteColor { None, Model, Colorizer, Adapter, Restorer, Missing }; // MainWindow::ColorKind, same order
struct GpuSteps { bool tone = false, color = false; explicit operator bool() const { return tone || color; } };
GpuSteps GpuStepsOf(UpscaleOptions const& o, RemoteColor kind);
UpscaleOptions WithoutGpuSteps(UpscaleOptions o, GpuSteps steps); // tone = false; colorRestore = Never

// ---- the model on the machine
enum class RemoteModel { Int8 = 0, Flash = 1, Bf16 = 2 };
std::optional<RemoteModel> RemoteModelOf(srup_variant, srup_precision, uint64_t fileBytes);
RemoteLoad LoadFor(RemoteModel model, bool taef1, VaePrecision precision, bool int8Fused);
double ModelBytes(RemoteLoad const& load);    // model + VAE
int GpuRamMiB(RemoteModel model);             // 8000, 5800, 11500
double ModelFactor(RemoteModel model);        // 1, 0.7, 1.55

// ---- the pictures
enum class PictureRefusal { None, Unreadable, TooLarge, ResultTooLarge, TooSmall };
struct PlannedPicture
{
    uint64_t id = 0;
    int width = 0, height = 0, scale = 0;     // what goes into the model
    int64_t tiles = 0;
    double tileArea = 1;                      // of one tile, against 1024 x 1024
    PictureRefusal refusal = PictureRefusal::None;
};
PictureRefusal CheckSize(int width, int height, int scale); // 8192 x 8192 in, 16384 x 16384 out, as areas; a side <= 65536
int LowBitsFor(UpscaleOptions const& o);      // 8 with any operation on, else 0
struct PictureChoices { double overlap; srup_attention attention; Tiling tiling; bool tilePipeline; int64_t seed; };
RemotePicture PictureFor(PlannedPicture const& p, PictureChoices const& c, UpscaleOptions const& o); // without `pixels`

// ---- the offer
VastLimits LimitsOf(RemoteSettings const& s);
VastNeeds NeedsFor(RemoteModel model, RemoteLoad const& load, std::vector<PlannedPicture> const& pictures);
inline constexpr int kRunMinutes = 240;       // the time limit of every run: NeedsFor, RunRequest and the dialog
bool Selectable(VastOffer const& o);          // neither overRunLimit nor overTimeLimit
struct Agreed { double perHour = 0, total = 0, estimate = 0; }; // `estimate`: the most that a stand-in's may be
Agreed AgreedFor(VastOffer const& chosen, VastLimits const& limits);
// The chosen one, then those that may stand in for it, in their order.
std::vector<VastOffer> ChosenFirst(std::vector<VastOffer> offers, size_t chosen, Agreed const& agreed);

// ---- texts
std::wstring_view ErrorTextId(RunError e);    // L"RemoteErrNoKey", ...; empty for None
enum class RemoteLine { Preparing, Renting, Starting, Connecting, Downloading, Loading, Working, Fetching, Destroying };
bool CannotDestroyItself(RunState const& s);  // rented, and the watchdog says NoKey or Failing
RemoteLine LineOf(RunState const& s);         // Loading with detail "download ..." is Downloading
double ProgressOf(RunState const& s, int64_t tilesDone, int64_t tilesAll); // 0..1; negative: not known
std::wstring Money(double dollars);           // "$0.07"; rounded up to the cent; never negative

// ---- machines left (2.7)
bool LookAgain(RunError problem, VastLeftovers const& last); // search for leftovers again by itself, after a while
bool KeepAwake(RunState const& s);            // the PC must not sleep: a machine is being destroyed, or tried again

// ---- closing the window (2.8)
struct CloseFacts { bool run = false, writing = false, unsettled = false, destroying = false, unsaved = false, late = false; };
// `writing`: a result waits, is imported or written, or Ended is not handled yet. `unsaved`: rented results are only in
// memory. `late`: 30 s have passed since the window began to wait.
CloseFacts FactsOf(RunState const& s, bool writing, bool unsaved, bool late);
enum class CloseStep { Close, AskStop, AskGiveUp, AskUnsaved, Wait, Shutdown };
class RemoteClose
{
public:
    CloseStep Requested(CloseFacts const& f);  // the X, Alt+F4
    void Agreed();                             // Yes to AskStop
    CloseStep GiveUp(CloseFacts const& f);     // Yes to AskGiveUp
    CloseStep LoseUnsaved();                   // Yes to AskUnsaved
    void Stay();                               // No to any of the three
    CloseStep Changed(CloseFacts const& f);    // after every event, write and tick; never AskStop
    void ShutDown();                           // RemoteRun::Shutdown has returned
    bool Closing() const;                      // in Stopping, Trying, Leaving or ShuttingDown
};
```

Rules a builder could get wrong:

- `GpuStepsOf`: `tone = o.tone && (o.toneHighlights > 0 || o.toneShadows > 0)`; `color = o.colorRestore != Never` and kind is
  Colorizer, Adapter or Restorer. It tests the settings, not `ToneAdapter()` (`Color:77`), which is null without a local model.
- `RemoteModelOf` needs all three to match: INT8 `4B`, `int8-convrot`, 4,002,479,920 bytes; Flash 2,077,009,336; BF16
  7,929,931,224 (`Downloader.cpp:25-35`). Any other file, such as a converted or fine-tuned one: nothing, and the user picks.
- `LoadFor`: names of `PROTOCOL.md`: `int8`, `flash-int8`, `bf16`; `vae` or `taef1` (then `vaePrecision` is `bf16`: TAEF1 runs
  in nothing else); `int8Path` `auto` when `int8Fused` is on, else `dequant`; `auto` for BF16. VAE bytes: 167,666,902 and 9,848,636.
- `LowBitsFor`: an operation is on when `PostOptions` would not be the identity (`ImageOps.h:123`) or a resize follows:
  fidelity, sharpen, colorFix, colorRestore, resizeBack, or Auto.
- `NeedsFor`: `job.tiles = ceil(sum of tiles x tileArea)`; `bytesUp` 3 per input pixel, `bytesDown` 4 per output pixel (the
  guesses of `RemoteRun.cpp:35`); disk 30, `maxMinutes` `kRunMinutes`. `RunPicture::tiles` gets the true count, without the area.
- `AgreedFor`: `perHour` = min(the hourly limit, 1.25 x the chosen price); `total` = the limit per run; `estimate` = min(the
  limit per run, max(1.5 x the chosen estimate, the chosen estimate + $0.05)).
- `ChosenFirst` leaves out every offer that is not `Selectable`, costs more than `perHour` an hour, or is estimated above
  `estimate`. `RemoteRun` itself only looks at the price per hour and the money left (`RemoteRun.cpp:1095`), and nothing after the
  search looks at `overTimeLimit`: a slow offer that the dialog hides would otherwise be rented as a stand-in.
- `LookAgain`: false for `NoKey` and `KeyRejected` (only another key helps); true for every other problem; without a problem true
  while `running` or `possible` is not empty. `elsewhere` alone: false.
- `KeepAwake`: `phase == Destroying`, or an `unsettled` one whose `last.kind` is neither `NoKey` nor `KeyRejected`.
- `FactsOf`: `run = running`; `unsettled` = the list is not empty; `destroying = !running && unsettled.empty() && (rented || phase ==
  Destroying)`. After a destruction that failed `rented` stays true (`RemoteRun.cpp:400`, `:876`) and each retry sets the phase: such a
  machine is `unsettled`, never `destroying`, or the window would wait for ever.
- `tiling`: `fitted` or `grid1024`; `attention`: FLASH2 `flash2`, MEA `mea`, INT8 `int8`. `timestep` stays 0 (the preset).
  `exactInput` stays false, as in `PrepareJob`. `creativity` is `o.buckets.creativity` in Auto, else `o.creativity`.

`RemoteClose` states: Open, Stopping, Trying (the question AskGiveUp is open), Leaving (AskUnsaved is open), ShuttingDown, Done.
In each cell the first rule that fits counts.

| State | Call | Result |
| --- | --- | --- |
| Open | Requested | `run`: AskStop, stays Open. `unsettled`: AskGiveUp, Trying. `destroying` or `writing`: Wait, Stopping. `unsaved`: AskUnsaved, Leaving. Else Close |
| Open | Agreed | Stopping |
| Open | Changed | Wait: nothing happens |
| Stopping | Changed | `run`, `writing` or `destroying`: Wait. `unsettled`: AskGiveUp, Trying. `unsaved`: AskUnsaved, Leaving. Else Shutdown, ShuttingDown |
| Stopping | Requested | `unsettled`, or `run` or `destroying` with `late`: AskGiveUp, Trying. Else Wait |
| Trying | Changed | Any of `run`, `writing`, `destroying`, `unsettled`: Wait. `unsaved`: AskUnsaved, Leaving. Else Shutdown, ShuttingDown: it is gone after all |
| Trying | GiveUp | `unsaved` or `writing`: AskUnsaved, Leaving. Else Shutdown, ShuttingDown |
| Leaving | LoseUnsaved | Shutdown, ShuttingDown |
| Trying, Leaving | Stay | Open: the app stays open; what destroys goes on |
| Trying, Leaving | Requested; Leaving: Changed | Wait: the question is on the screen |
| ShuttingDown | ShutDown, then Changed with `writing` | Wait |
| ShuttingDown | ShutDown, then Changed without | Close, Done |
| any other | any other | Wait, and the state stays (an answer that comes too late does nothing) |

Destroying at the end of a run is tried for 5 minutes before the machine counts as `unsettled` (`kDestroyMs`, `RemoteRun.cpp:26`). `late` is
for these minutes: a second click on X soon after the first is no reason to speak of a GPU that is not confirmed.

### 1.2 `RemoteHost.h` (Windows; used by the window and the Settings dialog)

```cpp
enum class RemoteMode { Real, Test, Refused };   // SRUP_REMOTE_BACKEND unset or empty; "fake"; anything else
RemoteMode RemoteBackend();                      // read once
VastKeyState RemoteKey();                        // Real: LoadVastKey, the key is wiped at once. Test: Found
bool RemoteJournalHasRentals();                  // a "srup-*.json" in the journal folder: from before the request to rent until the
                                                 // machine is surely gone. Does not open the journal
void CleanRemoteLeftovers();                     // CleanSshLeftovers(homeDir); in the background
// The host for RemoteRun. `session.app` = "SR Upscale <version>". One per process: it owns the only VastJournal.
RunHost MakeRemoteHost(std::function<void()> notify);
struct RemoteKeyTest { VastError error; VastAccount account; };
// Blocking, up to about half a minute: for a background thread. An empty key: the stored one. Works during a run too.
RemoteKeyTest TestRemoteKey(std::string key, VastStop const& stop);
```

- Journal folder: `%LOCALAPPDATA%\SRUpscale\rentals`, in test mode `rentals-test`. It is shared by all copies of the app of
  this Windows user on purpose: `VastJournal::Open` locks it, so two copies cannot rent at once. The lock is held until the process
  ends, from the first search for leftovers on.
- `transport`: `LoadVastKey` Found -> `VastWinHttp(key)`; None or Failed -> null (the controller says `NoKey`).
- `ssh`: `SshKeys::Make(homeDir, problem)`; `link` captures the `shared_ptr<SshKeys>` and returns `SshLink(keys, addresses)`.
- `TestRemoteKey` uses a `VastWinHttp`, a `VastSystemClock` and a `VastJournal` that it never opens: `VastClient::TestKey`
  (`Vast.cpp:838`) reads the account and, if refused, the list of machines. Builder B checks that no path of it touches the journal.

## 2. State and flow

### 2.1 State in the window (`MainWindow.xaml.h`, UI thread only)

```cpp
bool PictureRun() const { return m_running || m_remoteRunning; }
bool OtherRun() const { return m_videoRunning || m_remoteRunning; }

struct Prepared { EngineImage source, input; std::shared_ptr<EngineJob> job; srup_job_settings js; EngineError error;
                  std::shared_ptr<AutoPrepared> automatic; std::shared_ptr<ColorEstimates> colors;
                  std::shared_ptr<ColorizePrepared> colorize; };
struct PrepareRequest { bool withJob = true; /* and the parameters of the lambda at Run:279, without weak, dispatcher, id and key */ };
static Prepared PreparePicture(PrepareRequest request);      // any thread; blocking

struct RemoteSetup                                           // the settings of a click or of an add, all read at once
{
    srup_app::UpscaleOptions options;                        // as the user has them
    srup_job_settings js;                                    // JobSettingsNow()
    srup_app::PictureChoices choices; std::wstring model;    // `model`: file, VAE, its precision, INT8 path: what the load stands for
    std::map<uint64_t, std::wstring> keys;                   // JobKey(id)
};
struct RemoteStash { std::mutex mutex; Prepared made; };     // filled by `pixels`, on a thread of the session. Without a job
struct RemoteItem                                            // one picture of the run
{
    uint64_t id; std::wstring key; srup_app::UpscaleOptions options; // of its RemoteSetup, without the steps left out
    srup_app::PlannedPicture plan; std::shared_ptr<RemoteStash> stash;
    enum class Stage { Waiting, Uploading, Queued, Running, Downloading, Importing } stage;
    int64_t done, total; srup_app::RunTicket ticket; bool leftOut; // tone or colour left out this once
};
// A result to save. Without `result`: one that is in m_work since before and is only written again (2.6), with an empty ticket.
struct RemoteDone { uint64_t id; srup_app::RunTicket ticket; std::shared_ptr<srup_app::RemoteResult> result;
                    srup_app::UpscaleOptions options; };

std::unique_ptr<srup_app::RemoteRun> m_remote;
bool m_remoteRunning = false;   // from Start's Ok until Ended has come and the last result is saved
bool m_remoteAsking = false;    // from the click until the dialog is closed
bool m_remoteEnded = false;     // Ended came; `m_remoteEnd` has it
std::map<uint64_t, RemoteItem> m_remoteItems;
std::deque<RemoteDone> m_remoteDone; std::optional<RemoteDone> m_remoteNow; // one import and save at a time
uint64_t m_remoteWriting = 0;   // the picture whose WriteResult is `m_remoteNow`'s; 0 while it is imported
int m_remoteBad = 0;            // imports and writes that failed in a row
srup_app::RemoteLoad m_remoteLoad; srup_app::GpuSteps m_remoteWithout; std::wstring m_remoteModel; // of this run
srup_app::VastLeftovers m_remoteLeft; srup_app::RunProblem m_remoteLeftProblem; // the last Leftovers event
srup_app::RemoteClose m_remoteClose; bool m_closeAsking = false, m_closeDecided = false; DispatcherQueueTimer m_remoteTimer;
```

`Version` (`MainWindow.xaml.h` ~:270) gets two fields. They are there, not in `ItemWork`, so that they go along into the earlier versions.

- `bool rented = false;`: its tiles came from a rented machine. Such a job is always complete.
- `std::string colorLeftOut;`: the colour choice (mode and model id, as one string) that was left out of it "this once", else empty.
  **`OptionsFor(id)` (`Run:1781`) returns `colorRestore = Never` for a picture whose `m_work` has a job and whose `colorLeftOut` is the colour choice of
  now.** Every colour step of the viewer asks `OptionsFor` (`PostFor`, `SyncAfter`, `RestorePass`, `NeedsColoring`, `EnsureOverlay`,
  `EnsureColorEstimate`, `ColorsToCome`, `SyncAfterSource`), so none of them runs on this PC for such a result, and the viewer shows what the
  file has. When the user chooses another colour mode or model, the mark no longer fits and the step is done here as for any upscale.
  `WriteResult` (`Run:1491`) takes `OptionsFor(id)` instead of `Ctx().settings.options`: the same for every picture without the mark.
  Recover tones needs no mark: the passes of a picture with a job go by its `toneId` (`TonePass`), which is empty here.

`bool UnsavedRented(uint64_t id = 0)`: `m_work` has a `rented` job for a picture in state Finished or Failed (0: for any).

### 2.2 The controller's life

- `SetupRemote()`, called at the start of `OnEngineApiLoaded` (`Engine:79`) **whatever became of the engine**: destroying needs none; new
  runs are refused without it by the check for `m_engine` in `StartRun`. Mode Refused -> nothing. Otherwise, if
  `RemoteKey() == Found || RemoteJournalHasRentals()`: `EnsureRemote()`, `m_remote->FindLeftovers()`, and
  `CleanRemoteLeftovers()` on a background thread. An app without a key never talks to vast.ai.
- `EnsureRemote()` makes `m_remote` once. `notify` captures a `weak_ref`, the `DispatcherQueue` and a
  `shared_ptr<atomic<bool>> posted`, never `this`: `if (!posted->exchange(true)) dispatcher.TryEnqueue(...)`. The posted
  function first clears `posted`, then calls `OnRemoteEvents()`. It never waits.
- **The timer** (`m_remoteTimer`): every second while `m_remoteRunning` or `m_remoteClose.Closing()`; every 5 seconds while something is unsettled,
  being destroyed, or `LookAgain(...)` is true; else stopped. A tick calls `UpdateRemoteUi()`, `RemoteCloseChanged()` and:
  - **looks again**: `FindLeftovers()` when 60 seconds have passed since the last Leftovers event, `LookAgain` is true, no run is under way,
    `m_remoteAsking` is false, `unsettled` is empty and the phase is Idle. The controller retries only machines it was told to destroy; a
    rental without an ID settles only through several complete searches over about an hour (`Vast.cpp:1450`), and a request for a search
    interrupts a retry (`m_yield`), hence the last two conditions.
  - **stays awake**: `if (KeepAwake(state)) SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`, at each tick, since the end of a local run
    clears it. When it becomes false and no run of any kind is on: `ES_CONTINUOUS`.
- `OnRemoteEvents()`: `RunEvent e; while (m_remote && m_remote->Next(e)) OnRemoteEvent(std::move(e));` then `UpdateRemoteUi()`
  and `RemoteCloseChanged()`.
- After Settings (`OpenSettings`, at its end): if the dialog says `KeyChanged()`, the key is Found and no run is on: `EnsureRemote()` and
  `FindLeftovers()`. So a key entered because of `RemoteLeftNoKey` is used at once.
- **Coroutines**: after every `co_await` on the window (`StartRemoteRun`, the plan, the dialogs, the import, `JoinRemote`): `if (m_closing || !m_remote) co_return;`,
  and `StartRemoteRun` checks it again right before `Start`. `get_strong()` keeps the object, not what `Closed` has taken down.

### 2.3 From the click to the confirmation

UI thread unless said otherwise.

1. `OnUpscaleClick` (`Run:512`): first `if (m_remoteRunning) return StopRemoteRun();`.
2. `StartRun` (`Run:530`) keeps the choice of the pictures and the plan of a tree copy. The edits:
   - `Run:532`: `if (OtherRun() || m_remoteAsking) return;` and `bool const rent = settings.remote.upscaleOn == RentedGpu;`
   - `Run:540-544`: with `rent` and only videos waiting, the videos start here as today, with the message `RemoteVideosHere`.
   - `Run:549`: the check for a local model and VAE only without `rent`, and not yet with `UnsavedRented()`: then it comes after `SaveKept`, for what is
     left. The check for `m_engine` stays.
   - After the block of the tree copy (`Run:579`), before `StopPreview`: `SaveKept(ids);` (2.6: it does nothing where nothing was rented), then
     `if (ids.empty()) return;` and `if (rent) { StartRemoteRun(std::move(ids), treeNotice); return; }`
3. `StartRemoteRun(ids, notice)`, a coroutine with `get_strong()`, `m_remoteAsking = true` until it returns. It reads a `RemoteSetup` first; everything below
   uses that one, also for the pictures of the run:
   1. Mode Refused: message `RemoteBackendUnknown`, end.
   2. `RemoteKey()`: None -> dialog `RemoteNoKey*`; Primary opens Settings > Remote; end. Failed -> message `RemoteKeyUnreadable`.
   3. `EnsureRemote()`. `State().unsettled` not empty or `RemoteJournalHasRentals()` -> message `RemoteUnsettledFirst`, or
      `RemoteErrJournalInUse` when that was the last Leftovers problem; `FindLeftovers()`; end. `Start` would refuse it all the same (`Vast.cpp:1189`).
   4. `GpuStepsOf(options, kind)`; if any: dialog `RemoteSteps*`. Primary: go on, `m_remoteWithout` = the steps. Close: end.
   5. `ConfirmRemote(ids)` (2.4). Not confirmed: end. Nothing has changed but what the plan of the tree copy marked, as today.
   6. `BeginRemoteRun` (2.5).

### 2.4 The confirmation

One `ContentDialog` made in code as in `AskCancelVideoJob` (`Video:840`), open from the first moment:

1. **Plan** (background, one thread, after `resume_background()`): for each picture its `PlannedPicture`.
   - Without Auto: `ReadImageSize(path)` (`ImageInfo.cpp:68`, right for turned photos), `PlanInput`, then
     `srup_grid_compute_ex` with the overlap and tiling as captured.
   - With Auto (training buckets) the recipe depends on the pixels: `PreparePicture` with `withJob = false` and `colorModels` null, of which only
     the plan is kept, and for a picture that is too small its `AutoPrepared` (small, no pixels). The dialog counts: "Reading the pictures: 3 of 40".
   - A shared `atomic<bool>` stops it when the dialog closes.
   - Refused ones are left out of the request. `RefusePictures`, on the UI thread when the run has begun, and when none was left and the dialog
     closes, does what a local run does (`Run:820-835`): Skipped or Failed, `item->error`, tiles 0 and `RefreshRow`; with Auto the fields of
     `m_work[id]` that `OnJobPrepared` sets for a skipped picture (`Run:409-426`: `automatic`, `skipped`, sizes, plan, measures, `error`, `key`); then
     `AppendReport(id, "skipped" or "failed", item->error)` inside `WithOptions`. The number skipped goes into the end text.
     None left: the dialog says so, and nothing can be rented.
2. **Model**: `RemoteModelOf(SelectedModel()->info)`; if none, or the search says `NoOffer` for it, the dialog shows the list
   of models, INT8 chosen. A change searches again.
3. **Search**: `m_remote->Search(NeedsFor(...), LimitsOf(...))`. The Quote whose `request` is the latest number fills the
   dialog; others are ignored (`m_remoteDialog`, a struct with the controls, the number, the offers; null when closed).
4. The first `Selectable` offer is chosen. Offers over a limit are neither listed nor handed on. Primary is enabled only with one chosen.
5. Primary "Rent and upscale" returns the offers, the chosen index, the model. Default button: Cancel.
   Pictures that are no longer in the queue by then (`m_queue.Find`) are dropped; with none left nothing is rented.

### 2.5 The run

`BeginRemoteRun`: `RunRequest{ChosenFirst(offers, chosen, agreed), agreed.perHour, agreed.total, LimitsOf(...), kWorkerImage, load, ModelBytes(load),
kRunMinutes, pictures}`, then `Start`. With 0 minutes the limit would come from the first queue alone (`RunMinutes`: an hour for a small one) and cut off
pictures that are added; so the money limit is the one that counts, and the dialog names both. Answers:

| Answer | What happens |
| --- | --- |
| Ok | below |
| Busy | message `RemoteStillDestroying` |
| Unsettled | message `RemoteUnsettledFirst` |
| BadRequest | message `RemoteErrBadRequest` |
| Closing | nothing |

After Ok, the part of `StartRun` that also applies (`Run:581-613`), written out in `BeginRemoteRun`: `StopPreview()`,
`StopColoring()`, `DropStaleJobs()`, `DropVersions()` under the same condition, `MessageBar` closed, notice shown,
`m_reportsFailed`, `m_scanNote`, `m_reportSkipped` cleared, `m_reserved` cleared if `m_writesPending` is empty,
`SetThreadExecutionState`, `m_remoteBad = 0`. Then `m_remoteRunning = true`, items to `Waiting` with their tile counts, timer on, all of
`UpdateQueueSummary`, `UpdateModelUi`, `UpdateUpscaleUi`, `UpdateRemoteUi`.

**A picture** (`MakeRunPicture(id, plan, setup)`): `RemoteItem` with `key = setup.keys[id]`, `options = WithoutGpuSteps(setup.options,
m_remoteWithout)`, and a `PrepareRequest` with `withJob = false`, these options, `setup.js`, empty `toneId` and `colorizeId`, colour models only if
`colorRestore != Never`. It reads nothing from `Ctx().settings`: the pane stays usable, and the plan was made with `setup`.
`JobSettingsNow()` is `Run:234-252` as a function. `RemotePicture::seed` is the seed in `setup.js`; with a seed of -1 each picture draws its own here.

**`pixels`** (thread of the session, again if the machine lost the picture): captures the request, the plan and the
`shared_ptr<RemoteStash>`; no window, no big buffer.

```cpp
Prepared p = PreparePicture(request);
if (!p.input || width/height/scale differ from the plan) return RemotePixels();         // the picture fails with NoPixels
RemotePixels pixels(p.input, Ctx().engine.srup_image_rgb8(p.input.get()));             // shares ownership, copies nothing
{ std::lock_guard lock(stash->mutex); stash->made = std::move(p); }
return pixels;
```

Without a job the stash holds 3 bytes for each pixel of the source and of the input; a job would add 18 for each input pixel (a padded copy as
floats), for up to five pictures at once.

The image functions care for COM themselves (`image_io.cpp:43`, `ImageInfo.cpp:14`, `ImageDecode.cpp:40`), so a plain thread is fine.

**Events** (`OnRemoteEvent`):

| Event | Action |
| --- | --- |
| Changed | `UpdateRemoteUi()` |
| Uploading, Queued, Running, Downloading | stage, `done`, `total` of the `RemoteItem`; `ItemState::Running`; `RefreshRow(id)` |
| Done | stage Importing; into `m_remoteDone`; `NextRemoteResult()` |
| Failed | `ItemState::Failed`, `item->error` = text of the kind; `AppendReport("failed")` with the item's options; item forgotten |
| NotDone | `ItemState::Waiting`, tiles 0; item forgotten |
| Watchdog | `UpdateRemoteUi()`: the warning is in `RentBar` (2.7) for as long as `CannotDestroyItself(State())`, not in `MessageBar`, which ordinary actions close |
| Ended | `m_remoteEnded = true`, event kept; `FinishRemoteRun()` once `m_remoteDone` is empty and `m_remoteNow` is not set |
| Quote | the dialog (2.4) |
| Leftovers, Destroyed | kept in `m_remoteLeft`, `m_remoteLeftProblem`; the bar (2.7) |
| KeyTested | not used: the Settings dialog has its own test |

An event for a picture that is not in `m_remoteItems` is ignored; a Done for one is answered with `SaveFailed`.

### 2.6 A result: import, post-processing, save

`NextRemoteResult()`: returns if `m_remoteNow` is set or nothing waits; else the next one becomes `m_remoteNow`. One at a time keeps the memory low (6
bytes a pixel). For one without `result`, begin at step 5.

1. Background: take `Prepared` out of the stash; `job = EngineJob::Create(api, input, js, error)` (a fresh one: `js` has the scale of Auto too);
   `FillLayerSource(result->binding, transformer, vae, source)` with all four
   objects as locals; `job->Import(source, result->pixels.get(), result->StrideBytes(), result->lowBits)` (`Engine.h:61`).
   The job has no tiles, as the import demands; the preset gives it the timestep the machine used.
2. UI thread, `OnRemoteImported(id, prepared, error)`. Error: Failed, text `RemoteImportFailed`, `SaveFailed(ticket)`, next.
3. If `id` is the preview's item, `StopPreview()`; `StopColoringOf(id)`. Then the fields of `m_work[id]` as
   `OnJobPrepared` sets them (`Run:407-451`), with the item's `key` and `options`, `preparing = false`, `skipped = false`,
   `toneId` empty, `toned` and `healing` null, `rented = true`, `colorLeftOut` = the colour choice of its setup if the run leaves colours out. Put the shared assignments into one function
   `TakePrepared(ItemWork&, id, key, options, Prepared const&)`, which `OnJobPrepared` calls too; it sets `rented = false` and
   clears `colorLeftOut`, and the import sets them after it.
4. `tileCount = tileDone = job->Grid().tile_count`.
5. ```cpp
   m_remoteWriting = id;
   bool writing;
   {
       WithOptions const now(Ctx().settings, m_remoteNow->options, RemoteBackend() == RemoteMode::Test); // restores in its destructor
       writing = SaveResult(id);
   }
   UpdateUpscaleUi(); // CanSaveCurrent with the user's options again
   ```
   This is safe: `SaveResult` and `WriteResult` (`Run:1435-1649`) run through on the UI thread, open no dialog, and copy
   what the background needs. In test mode `WithOptions` also adds `_TEST` to `suffix` and turns a tree copy into "beside the
   image", so that a made-up result never lands in a real copy, where a later run would take it for done. (The plan of the tree copy at the click still runs, and marks what is there already.)
   `SaveResult`'s `if (m_running) m_runWrites.insert(id)` (`Run:1452`) gets `&& id != m_remoteWriting`: a kept result (below) may be written while a local
   run is on, and is not that run's.
6. Not `writing` (automatic saving is off, or a pasted picture): `m_remoteWriting = 0`, state Finished, the result stays in
   memory as after a local run; `Saved(ticket)`, forget the item, next.
7. `OnResultWritten` (`Run:1651`): after `m_writesPending.erase` and the `saveAs` part, `bool const ofRemote = !saveAs && id ==
   m_remoteWriting;`. `AppendReport` for `ofRun || ofRemote`, for the latter inside `WithOptions`. At both ends of the function
   (also for `!item`): `if (ofRemote) OnRemoteWritten(id, e);`, which answers `Saved` or `SaveFailed`, clears
   `m_remoteWriting` and `m_remoteNow`, forgets the item and calls `NextRemoteResult()`, or `FinishRemoteRun()` if all is over. In the `saveAs` part
   `item->state == Finished` becomes `item->state == Finished || UnsavedRented(id)`: a result whose saving failed is Saved once Save as has it.
8. For the picture shown: `SyncAfter()` comes from `OnResultWritten`; before it, once, `ResyncAfter(true)` after step 5.

**When a result cannot be written** (disk full, drive gone) it is paid for and must not be lost, nor the rest be computed for nothing:

- The picture is Failed with `ErrorWrite`, and its complete job stays in `m_work`, as `OnResultWritten` does today.
- `m_remoteBad` counts imports and writes that failed one after the other; a success sets it to 0. At 2, once: `m_remote->Stop(false)`: what is
  on its way is still fetched and kept the same way, the rest goes back to Waiting, the GPU is destroyed. The end text says why
  (`RemoteEndNotWritten`) instead of "Stopped by you".
- `SaveKept(ids)`, at every click on Upscale, with either choice of "Upscale on": each picture of `ids` with `UnsavedRented(id)`, a complete job and `key ==
  JobKey(id)` leaves `ids` and goes into `m_remoteDone` without a `result`, with the options of now less `GpuStepsOf` them. It is written from memory;
  nothing is rented and no model is needed. With automatic saving off (or a pasted picture) it stays Finished, and if nothing else is to be done the message is
  `RemoteKept`. `StartRun` returns if `ids` is empty then.
- `DropStaleJobs` (`Run:492`) leaves out pictures with `UnsavedRented(id)`: with the old settings back the result is there again. It is given up only when
  its picture is upscaled anew with other settings, removed, or the user says so on closing.
- Files opened while there are such results are added to the queue, not put in its place (`Queue:227`).

Consequences, on purpose:

- `key` is the `JobKey` of the settings, also with "without it this once" or another model. So the viewer takes the saved
  file as the result of these settings, shows it without the colours that were left out (`colorLeftOut`, 2.1), and the row's note says what was left out
  (`RemoteLeftOutNote`, put into `item->error` after Saved, which `StateText` shows as a note; set it before
  `AppendReport`, so that the report has it too).
- Sharpen and the other operations are those from when the picture joined. A local run reads them when it writes.
- The record names the model that did the work: it comes from the binding.
- **`rented` jobs and the local model**: the engine refuses to go on with such a job with another model
  (`SRUP_E_MISMATCH`, `api_engine.cpp` ~1544). So `StartRun`, right after `DropStaleJobs()` (`Run:582`), resets `job` and `input` of
  every picture still in `ids` with `rented`. After `SaveKept` these are results that are saved already: with "This PC" they are computed anew here. A local
  run passes through this and `SaveKept`; both do something only after a remote run.

### 2.7 Adding, cancelling, stopping, ending, machines left

**Adding**: `ApplyPlan` (`Queue:229`) and `OnIncludeSkippedClick` (`Queue:252`) call `JoinRemote(added)` if `m_remoteRunning`:
pictures only, not `viewOnly`, not yet Saved. With a tree copy, `PlanTreeCopyRun` first. Then a `RemoteSetup` of now, and with it:

- The settings need a GPU step that was not left out by the user for this run: the pictures wait, message `RemoteStepsLate`.
- `setup.model` is not `m_remoteModel` (the machine has another model loaded): they wait, message `RemoteModelLate`.
- Else the plan in the background as in 2.4, one batch after the other, with that same `RemoteSetup`, and refused ones as there. The pane can be changed
  meanwhile: these pictures keep the settings with which they were added.
- On the UI thread, for each: not in the queue any more (`m_queue.Find`), or no longer Waiting: dropped, never sent. Else `Add`: Taken -> in the run.
  NotTaken -> it stays Waiting, status `RemoteLate` once. Duplicate -> cannot happen, ids are never used again.

**Cancel of one picture**: Remove in the row's menu, Delete, and Clear. `bool RemoteLetsGo(id)`: true if it is not in the run;
also while it is only being planned (the check before `Add` finds it gone); else `m_remote->Cancel(id)`: true -> `ItemState::Waiting`, item forgotten, return true. False -> its result is here: the row stays.
`RemoveItem` (`Queue:551`) returns if it is false; `OnQueueClearClick` (`Queue:524`) skips the row. The menu's `busy`
(`Queue:490`) is false for rows of the run before stage Importing. The last picture cancelled: the run ends, the machine goes.

**Stop**: `StopRemoteRun()`: the first click `Stop(false)`: results on their way are still fetched, up to 3 minutes, the button
then says "Destroy now"; the second `Stop(true)`. No question before it: it costs at most the pictures not yet done. Esc does
nothing in a remote run (`Run:522`): too easy to hit.

**Ended** -> `FinishRemoteRun()`: `m_remoteRunning = false`, items cleared, the timer as in 2.2, `SetThreadExecutionState(ES_CONTINUOUS)` only
without `KeepAwake(State())`: with an unconfirmed machine a PC that sleeps would end the retries. Taskbar and flash as in `FinishRun` (`Run:1077-1112`);
the end text goes into `RunStatusText`, `m_runNote` **and** `m_runNoteKey` (`Run:1098-1103`: without the key `UpdateRunEstimate` clears it at
once); `Ctx().Save()`, `RequestPreview()`. Videos do not start.
The end text (3.5) has the numbers from `State()`, the pictures skipped (`RunStatusSkipped`), the reason from `problem`, and whether the machine is gone
from `confirmed`.
`OpenRental` -> also `FindLeftovers()`. `KeyRejected` or `NoKey` -> message with a button that opens Settings > Remote.

**Machines that may still run**: one bar, `RentBar`, filled by `UpdateRemoteUi()` from `State()`, `m_remoteLeft` and `m_remoteLeftProblem`. A machine that is in
both lists (by its label) is shown once, as `unsettled`. The bar can be closed only when it has nothing but `elsewhere`.

- `CannotDestroyItself`: title `RentBarWatchTitle`, text `RemoteWatchdog`, as long as it holds.
- `unsettled`: "Try again" -> `DestroyAgain()`. It stays until the list is empty.
- Leftovers `running`, and `possible` with an ID: "Destroy" -> `Destroy(list)`; while that is tried, `RemoteLineDestroying` in place of the button.
- `possible` without an ID: `RentBarNoId`, no button. The timer looks again each minute (2.2). When it turns up it is in `running` and has the button; when it
  does not, the journal gives it up after about an hour. Until then nothing new can be rented, and the text says so.
- `elsewhere`: a sentence, with the link to vast.ai. Such machines are never destroyed from here.
- The search had a `problem` and `RemoteJournalHasRentals()`: `NoKey` -> `RemoteLeftNoKey` with a button to Settings > Remote. `KeyRejected` -> `RentBarNoCheck`,
  the same button. `JournalInUse` -> nothing (the machines are the other copy's business; `RemoteErrJournalInUse` comes at a click). Any other ->
  `RentBarNoCheck` with "Try again" -> `FindLeftovers()`. Without a rental noted there is no text, only the timer: a PC that is offline
  must not warn every user who has a key.
- `Destroyed` without a problem: the machine leaves the bar. With one: it is in `unsettled`.

### 2.8 Closing the window

`AppWindow.Closing` (`Window:84`) gets its `args`. After `RememberPlacement()` and `Save()`: `if (m_closeDecided || !m_remote) return;`

The facts come from `FactsOf(m_remote->State(), writing, UnsavedRented(), late)`: `writing` = `m_remoteDone` is not empty, `m_remoteNow` is set, or
`m_remoteRunning` without `running`; `late` = 30 seconds since the window began to wait.

| Step | Action |
| --- | --- |
| Close | nothing: the window closes |
| AskStop | `args.Cancel(true)`; dialog `RemoteClose*`. Yes: `Agreed()`, `Stop(true)`, `RemoteCloseChanged()`. No: `Stay()` |
| AskGiveUp | `args.Cancel(true)`; dialog `RemoteGiveUp*`. "Keep SR Upscale open": `Stay()`. "Close anyway": `GiveUp(facts)` |
| AskUnsaved | `args.Cancel(true)`; dialog `RemoteUnsaved*`. "Keep SR Upscale open": `Stay()`. "Close anyway": `LoseUnsaved()` |
| Wait | `args.Cancel(true)`; status text only: `RemoteLineClosing`, or `RemoteLineClosingSaving` when only `writing` is set |
| Shutdown | an open question is hidden; background thread: `m_remote->Shutdown()`; then UI thread: `ShutDown()`, `OnRemoteEvents()` (results that arrived are saved) |
| Close, from Changed | `m_closeDecided = true; Close();` |

- What the user sees when destroying fails: "Destroying the rented GPU, then SR Upscale closes", for up to 5 minutes; then the question by itself
  (AskGiveUp). A click on X after 30 seconds brings it earlier. When a later try succeeds while the question is open, the window closes by itself.
- While one of these questions is open (`m_closeAsking`), another click on X only sets `args.Cancel(true)`, so that it never comes to the `MessageBoxW`
  below. An answer after the window has moved on does nothing either: `RemoteClose` returns Wait. A `MessageBoxW` cannot be hidden: while one is open,
  `RemoteCloseChanged()` returns at once, and is called after the answer.
- `Shutdown` is final, so it is called only when closing is decided. `RemoteCloseChanged()` runs after events, writes and ticks.
- If another dialog is open, `ShowAsync` throws (as `Video:861`). Then the same question with `MessageBoxW`
  (`MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2`): the way out must never be blocked.
- Unsaved results are asked for last, when the GPU is gone: waiting for the answer costs nothing. Results of a local run are not asked for, as today.
- `Closed` (`Engine:27`): `m_remote.reset()` before `m_engine.reset()`. By then it is settled; in a path not foreseen it takes up to
  about 20 seconds. `m_remoteTimer` is stopped.
- When Windows shuts down or the app crashes, no question comes. The journal has the machine for the next start, and the
  machine destroys itself after 15 minutes without contact, if its watchdog works (the Watchdog event says when not).

### 2.9 Every existing guard and hook that changes

`PictureRun()` replaces `m_running`, `OtherRun()` replaces `m_videoRunning`. For a local or video run all of these are as before.

| Where | Change | Why |
| --- | --- | --- |
| `Run:190-391` | body into `PreparePicture`, settings into `JobSettingsNow` | used by `pixels`. Moved, not changed |
| `Run:393-466` | assignments into `TakePrepared` | used by the import |
| `Run:512`, `Run:522` | 2.3, 2.7 | Stop; Esc |
| `Run:532-582` | 2.3, 2.6 | the way in; `rented` jobs |
| `Run:492` | without pictures with `UnsavedRented` | a paid result |
| `Run:1452` | `&& id != m_remoteWriting` | 2.6 step 5 |
| `Run:1491`, `Run:1781` | `OptionsFor(id)`; `colorLeftOut` in it | 2.1 |
| `Run:1333` | `m_running \|\| OtherRun()` | the status line is the run's |
| `Run:1376` | with "Rented GPU" set, `spt = 0`: only the tile count | the time would be this PC's |
| `Run:1396-1407` | label Stop and destroy / Destroy now; `waited && !OtherRun()`; `UpscaleOnCombo` enabled only with no run | |
| `Run:1651-1719` | 2.6 step 7 | the answer to Done; Save as |
| `Run:2404-2406` | `PictureRun()` both times | no preview in a remote run |
| `Queue:78, 135, 227` | `PictureRun()`; at 227 also `UnsavedRented()` | files dropped are added, not replaced |
| `Queue:229, 252, 270, 490, 524, 551` | `JoinRemote`; row text; Remove, Clear | |
| `Restore:83, 103, 139, 152, 281` | `PictureRun()` | the same |
| `Player:489` | `PictureRun()` | the same |
| `Versions:49, 320` | `!m_running && !OtherRun()` | no undo in a run |
| `Color:655, 732, 764` | `OtherRun()` | no colour step by itself |
| `Color:722, 946` | `m_running` -> `PictureRun()` | the status line is the run's |
| `Color:975` | `OtherRun()` | the same |
| `Video:439` | `if (PictureRun() \|\| m_remoteAsking \|\| !m_videoBackend) return;` | one run at a time |
| `Video:826` | `PictureRun()`, text `RemoteVideoLater` in a remote run | |
| `Engine:27-40`, `Engine:79` | reset; `SetupRemote()` | |
| `Window:84` | 2.8 | |
| `Window:209` | `UpscaleOnCombo` from the settings | |
| `Window:896` | `OpenSettings` gets `bool remote = false` as its last parameter -> `impl->ShowRemote()`; `impl->SetRemoteRun(m_remoteRunning)`; `KeyChanged()` at its end (2.2) | |

Left alone on purpose: `Models:274, 291, 476`, `Engine:270-280` (a local model may load during a remote run: it uses this PC's card
only, and nothing remote depends on it), the calls of `SetThreadExecutionState` in local and video runs (2.2), `Engine:556` (Eject), `RunPipeline`, `PumpRun`, `RunItem`, `FinishRun`.

A loaded local model stays loaded in a remote run. During a local or video run the button says Cancel or Stop and the choice "Upscale on" is
disabled, so a remote run cannot start.

## 3. What the user sees

Names are resource ids. `{0}` as in `StrF`. Money is `Money()`, with a decimal point everywhere; time is `Duration()`: a copy in the new
file's unnamed namespace, as `Models:53` and `Video:42` have one.

### 3.1 The options pane, above the Upscale button (`MainWindow.xaml:576`)

A row: `TextBlock` and `ComboBox x:Name="UpscaleOnCombo"` with two items, label column 108 as elsewhere in the pane.

| Id | Text |
| --- | --- |
| `UpscaleOnLabel.Text`, `UpscaleOnCombo` AutomationProperties.Name | Upscale on |
| `UpscaleOnThisPc.Content` | This PC |
| `UpscaleOnRented.Content` | Rented GPU |
| `UpscaleOnCombo` ToolTip | Rented GPU: pictures are upscaled on a GPU rented from vast.ai for as long as they take. You see the price first. |
| `RemoteStopButton` | Stop and destroy |
| `RemoteStopNowButton` | Destroy now |

### 3.2 Before the confirmation

| Id | Text |
| --- | --- |
| `RemoteNoKeyTitle` | A key for vast.ai is needed |
| `RemoteNoKeyText` | Rented GPUs come from vast.ai. You need an account there with some credit, and an API key. Enter the key in Settings > Remote. |
| `RemoteNoKeyOpen` / `RemoteCancel` | Open settings / Cancel |
| `RemoteKeyUnreadable` | Windows could not read the saved vast.ai key. Enter it again in Settings > Remote. |
| `RemoteStepsTitle` | Not possible on a rented GPU |
| `RemoteStepsText` | {0} works only on this PC. Upscale without it this once? Your settings stay as they are. |
| `RemoteStepsTone` / `RemoteStepsColor` / `RemoteStepsBoth` | Recover tones / Restore colors with the chosen model / Recover tones and Restore colors with the chosen model |
| `RemoteStepsGo` | Continue without it |
| `RemoteVideosHere` | Videos are always upscaled on this PC. |
| `RemoteVideoLater` | The video can go on when the pictures on the rented GPU are done. |
| `RemoteUnsettledFirst` | An earlier rented GPU may still be running. Nothing new is rented until it is gone. |
| `RemoteStillDestroying` | The last rented GPU is still being destroyed. Try again in a minute. |
| `RemoteBackendUnknown` | SRUP_REMOTE_BACKEND has a value that SR Upscale does not know. Nothing is rented. |

### 3.3 The confirmation

Title, then from top to bottom; caption style for the notes. Width as the default dialog.

| Id | Text |
| --- | --- |
| `RemoteAskTitle` | Rent a GPU? |
| `RemoteAskReading` | Reading the pictures: {0} of {1} |
| `RemoteAskSearching` | Looking for a GPU... |
| `RemoteAskMachine` (header of the ComboBox) | GPU (choose another here) |
| `RemoteAskOffer` (item) | {0}, {1} GB, {2} an hour, about {3} in all, {4} |
| `RemoteAskEstimate` | {0} pictures, about {1} and {2} in all. This is an estimate. |
| `RemoteAskLimit` | The run ends at {0} or after {1} at the latest, also when pictures are left. The amount is set in Settings > Remote. |
| `RemoteAskOther` | If this GPU is taken or does not work, another one is used: at most {0} an hour, and by its estimate at most {1} in all. |
| `RemoteAskEnd` | The GPU is destroyed right after the last picture. |
| `RemoteAskPrivacy` | Your pictures are sent to a computer that belongs to someone else, who could look at them. File names and photo details such as place and date are not sent. |
| `RemoteAskIgnored` | Machines on your ignore list: {0}. |
| `RemoteAskModel` (header) | Model on the rented GPU |
| `RemoteAskModelNone` | No model is selected on this PC. |
| `RemoteAskModelOther` | The model selected on this PC cannot be used on a rented GPU. |
| `RemoteAskLeftOut` | Pictures that cannot be sent: {0}. The list says why. |
| `RemoteAskNoneLeft` | None of the pictures can be upscaled on a rented GPU. The list says why. |
| `RemoteAskNotSaved` | Automatic saving is off: the results stay in memory until you save them. |
| `RemoteAskPasted` (automatic saving on, pasted pictures among them) | Pasted pictures are not saved by themselves: their results stay in memory until you use Save as. |
| `RemoteAskAgain` (link button after an error) | Search again |
| `RemoteAskGo` / `RemoteCancel` | Rent and upscale / Cancel |

Models: `DownloadNameInt8`, `DownloadNameFlash`, `DownloadNameBf16` (there already). An error shows its text from 3.5 in place of the offer.
`RemoteAskLimit`: {1} is `Duration(kRunMinutes * 60)`. `RemoteAskOther` only when `ChosenFirst` has more than one; its numbers are from `AgreedFor`.
`RemoteAskIgnored` only with a list set. The ids `RemoteAskLeftOut` rows: `RemoteTooLarge` "Too large for a rented GPU (at most 67 megapixels)",
`RemoteResultTooLarge` "The result is too large for a rented GPU (at most 268 megapixels)", `ErrorUnreadable`, `SkippedTooSmall` (both there).

### 3.4 During the run

`RunStatusText` (always two lines, always visible with the pane): line 1 and 2 with a line break, refreshed each second.
`RunProgress`: indeterminate until Working, then `ProgressOf`. The taskbar the same. vast.ai's own words (`detail`) only in the tooltip.

| Id | Text |
| --- | --- |
| `RemoteLinePreparing` | Preparing the connection |
| `RemoteLineRenting` | Renting {0} |
| `RemoteLineStarting` | Waiting for the {0} to start |
| `RemoteLineConnecting` | Connecting to the {0} |
| `RemoteLineDownloading` | The {0} is downloading the model: {1} % |
| `RemoteLineLoading` | The {0} is loading the model |
| `RemoteLineWorking` | {0}: {1} of {2} pictures done |
| `RemoteLineFetching` | Fetching the last results |
| `RemoteLineDestroying` | Destroying the rented GPU |
| `RemoteLineClosing` | Destroying the rented GPU, then SR Upscale closes |
| `RemoteLineClosingSaving` | Saving the last results, then SR Upscale closes |
| `RemoteLineCost` | {0}, about {1} so far, limit {2} |
| `RemoteRowUploading` | Uploading {0} % |
| `RemoteRowQueued` | On the rented GPU, waiting |
| `RemoteRowDownloading` | Downloading {0} % |
| `QueueStateWaiting`, `QueueStateTile`, `QueueStateSaving`, `QueueStateSaved` | there already; Importing shows Saving |
| `RemoteLate` | The run is ending. Pictures added now wait for the next one. |
| `RemoteStepsLate` | {0} works only on this PC. The pictures just added wait. |
| `RemoteModelLate` | The model was changed. The pictures just added wait for the next run. |
| `RemoteKept` | The result is there already and not saved. Use Save as. |
| `RemoteLeftOutNote` | without {0} |
| `RemoteWatchdog` (in `RentBar`) | The rented GPU cannot destroy itself if the connection breaks. Keep SR Upscale open until the run has ended. |
| `RemoteImportFailed` | The result could not be read: {0} |

### 3.5 The end, machines left, errors

| Id | Text |
| --- | --- |
| `RemoteEndDone` | {0} pictures done in {1} for about {2}. |
| `RemoteEndSome` | {0} of {1} pictures done in {2} for about {3}. |
| `RemoteEndNotWritten` | The results could not be saved, so the run was ended. They are kept: click Upscale to save them again. |
| `RemoteEndNothing` | Nothing was rented. |
| `RemoteEndGone` / `RemoteEndNotGone` | The GPU is destroyed. / The GPU may still be running: see the message at the top. |
| `RentBarTitle` | A rented GPU may still cost money |
| `RentBarUnsettled` | Machine {0} ({1}) is not confirmed to be destroyed. SR Upscale keeps trying: leave it open and the PC on. You can also destroy it at vast.ai. |
| `RentBarWatchTitle` | Keep SR Upscale open |
| `RentBarNoId` | A rental ({0}) was asked for and never confirmed. SR Upscale keeps looking for it. Until that is clear, which can take an hour, nothing new is rented. |
| `RentBarNoCheck` | SR Upscale could not check whether an earlier rented GPU is still running. {0} |
| `RentBarLeft` | From an earlier start: machine {0} ({1}), {2} an hour. |
| `RentBarElsewhere` | Also in your account, from SR Upscale on another PC: {0}. If it is not in use, destroy it at vast.ai. |
| `RemoteLeftNoKey` | A GPU was rented earlier and may still be running. Enter your vast.ai key in Settings > Remote so that it can be destroyed. |
| `RentBarTry` / `RentBarDestroy` / `RentBarOpen` | Try again / Destroy / Open vast.ai (`RemoteNoKeyOpen` for the settings) |
| `RemoteCloseTitle` / `RemoteCloseText` | A rented GPU is running / If you close SR Upscale now, the GPU is destroyed. Pictures that are not finished are not upscaled. |
| `RemoteCloseYes` / `RemoteCloseNo` | Destroy and close / Keep running |
| `RemoteGiveUpTitle` / `RemoteGiveUpText` | The GPU is not confirmed to be destroyed / It may still cost money. SR Upscale has noted it and looks for it at the next start. You can also destroy it at vast.ai. |
| `RemoteUnsavedTitle` / `RemoteUnsavedText` | Results are not saved / Results from the rented GPU are only in memory. They are lost if you close SR Upscale now. |
| `RemoteGiveUpNo` / `RemoteGiveUpYes` (both questions) | Keep SR Upscale open / Close anyway |

`RentBarOpen` opens `https://cloud.vast.ai/instances/`, the key link of 3.6 `https://cloud.vast.ai/manage-keys/`. **Both addresses are from
memory: open them once in a browser before the build is merged.**

Errors: id `RemoteErr` + the name in `RunError`. `problem.text` is never the message; it goes into the tooltip of the message, after the text.

| `RunError` | Text |
| --- | --- |
| Cancelled | Cancelled. |
| Stopped | Stopped by you. |
| CostLimit | The limit for one run is reached. |
| TimeLimit | The time limit of the rented GPU is reached. |
| NotSaved | A result could not be saved in time. |
| NoKey | There is no vast.ai key. Enter it in Settings > Remote. |
| SshKeys | The keys for the connection could not be made. |
| MachineGone | The rented GPU is gone. |
| MachineStopped | The rented GPU stopped. Its owner may be offline, or your vast.ai credit is used up. |
| Internal | Something went wrong in SR Upscale, or the PC is out of memory. |
| BadRequest | The request makes no sense to SR Upscale. Check the limits in Settings > Remote. |
| Network | vast.ai cannot be reached. Check the internet connection. |
| Busy | vast.ai is busy. Try again in a minute. |
| KeyRejected | vast.ai does not accept the key, or the key lacks a permission. |
| NoCredit | Your vast.ai credit is not enough. |
| NotFound | vast.ai does not know what was asked for. |
| VastRejected | vast.ai refused the request. |
| VastServer | vast.ai has a problem. Try again later. |
| VastBadReply | vast.ai gave an answer that SR Upscale does not understand. |
| IgnoredList | The list of ignored machines cannot be read. Check it in Settings > Remote. |
| Journal | SR Upscale could not note the rental on this PC, so nothing was rented. |
| JournalInUse | Another copy of SR Upscale is open and keeps the list of rented GPUs. Close it first. |
| OpenRental | An earlier rented GPU may still be running. |
| NoOffer | No suitable GPU is free within your limits. Try again later, or raise the limit in Settings > Remote. |
| OffersTaken | The GPUs were taken by others. Try again. |
| RentUnclear | It is not clear whether the GPU was rented. SR Upscale looks for it. |
| StartTimeout | The rented GPU did not start in time. |
| StartFailed | The rented GPU did not start. |
| WrongMachine | vast.ai gave another machine than the one asked for. |
| PriceChanged | The price went up, so it was not rented. |
| HostKey | The rented GPU changed its identity. The connection was ended to be safe. |
| NoSshProgram | Windows' OpenSSH client is missing. Add it in Windows Settings > System > Optional features. |
| SshRejected | The rented GPU did not accept the connection. |
| NoConnection | The connection to the rented GPU was lost and did not come back. |
| WorkerVersion | The program on the rented GPU does not fit this version of SR Upscale. |
| WorkerProtocol | The rented GPU sent answers that make no sense. |
| ModelDownload | The rented GPU could not download the model. |
| ModelLoad | The rented GPU could not load the model. |
| DeviceLost | The graphics card of the rented GPU failed. |
| MachineOutOfMemory | The rented GPU has too little memory for these pictures. |
| EngineFailing | The rented GPU failed on several pictures in a row. |
| NoProgress | The rented GPU stopped working. |
| WorkerRestarts | The program on the rented GPU ended again and again. |
| WorkerRefused | The rented GPU accepts no pictures. |
| NoPixels | The picture could not be read. |
| PictureSettings | The rented GPU does not accept the settings of this picture. |
| PictureTooLarge | The picture is too large for the rented GPU. |
| PictureOutOfMemory | The rented GPU has too little memory for this picture. |
| PictureEngine | The upscale failed on the rented GPU. |
| PictureDamaged | The picture was damaged on its way again and again. |
| PictureEndsWorker | This picture made the program on the rented GPU stop twice. |
| NoMemoryHere | There is not enough memory on this PC for the result. |
| PictureRefused | The rented GPU refused this picture. |

### 3.6 Settings > Remote (`SettingsDialog.xaml`, a `SelectorBarItem` with Tag `remote` between Engine and Advanced)

Built like the Video panel: `ScrollViewer > StackPanel Spacing="12" MaxWidth="640"`, caption notes with `Margin="0,-8,0,0"`.
`ShowRemote()` is a copy of `ShowVideo()` (`SettingsDialog.xaml.cpp:277`) with the focus on the key box.

| Control | Id and text |
| --- | --- |
| section | `RemoteSection.Text` Remote |
| `PasswordBox RemoteKeyBox` | `.Header` vast.ai API key; `.PlaceholderText` is set in code: `RemoteKeySaved` "Saved. Enter another one to replace it." or `RemoteKeyNone` "Not set" |
| `Button` Save | `RemoteKeySaveButton` Save |
| `Button` Test | `RemoteKeyTestButton` Test |
| `Button` Remove | `RemoteKeyRemoveButton` Remove |
| result text | `RemoteKeyWorks` The key works. Your credit: {0}. / `RemoteKeyWorksOnly` The key works. / `RemoteKeyCannotPay` The key works, but the account cannot pay yet. / `RemoteKeyTesting` Testing... / `RemoteKeyWrong` This cannot be a key. / `RemoteKeyNotSaved` Windows could not save the key: {0} / the texts of 3.5 |
| note | `RemoteKeyNote` Windows keeps the key in its Credential Manager, not in a file of SR Upscale. Make a key at vast.ai with the permissions instance_read, instance_write and misc. |
| warning below the buttons | `RemoteKeyInUse` A GPU is rented with this key. It can be changed after the run. / `RemoteKeySameAccount` A rented GPU may still be running. Only a key of the same vast.ai account can find and destroy it. |
| Save, after a first click with that warning | `RemoteKeySaveAnyway` Save anyway |
| link | `RemoteKeyLink` Make a key at vast.ai |
| `NumberBox` | `RemotePerHourBox.Header` Highest price for one hour, in dollars |
| `NumberBox` | `RemotePerRunBox.Header` Highest cost of one run, in dollars |
| note | `RemoteLimitNote` A run ends when it reaches this cost, and the GPU is destroyed. |
| path, Browse..., Clear | `RemoteIgnoredHeader` Machines never to rent; `ModelsFolderBrowse` (there); `RemoteIgnoredClear` Clear |
| note | `RemoteIgnoredNote` Any text file with vast.ai machine numbers. / `RemoteIgnoredCount` Numbers read from the file: {0} / `RemoteErrIgnoredList` |

**The key and a rented machine.** Each retry and each search loads the key anew (`RunHost::transport`). Without it nothing can be destroyed; with a key of another
account the machine is not in the list, counts as gone, and leaves the journal although it runs (`Vast.cpp:1335`, `:1447`). So:

- `SetRemoteRun(true)` (a run was on when the dialog opened; none can begin while it is open): Save and Remove are disabled, note `RemoteKeyInUse`.
- `RemoteJournalHasRentals()`, asked at opening and at each click: Remove is disabled, note `RemoteKeySameAccount`. Save stays, since a new key may be just what is
  missing, but takes two clicks: the first turns it into `RemoteKeySaveAnyway`.
- `bool KeyChanged()`: a key was saved while the dialog was open. The window then looks for leftovers (2.2).

Save calls `SaveVastKey` and empties the box. Test: with text in the box that key, else the saved one; `TestRemoteKey` on a background
thread, stopped and ignored when the dialog closes. The box is emptied on close. The numbers count comes from `LoadVastIgnored` in the background. In
test mode the box, Save and Remove are disabled and the placeholder is `RemoteTestKey` "TEST: no key is used".

## 4. Settings

`Settings.h`: `enum class UpscaleOn { ThisPc = 0, RentedGpu = 1 };` and in `Settings` after "engine", `RemoteSettings remote;`

| Ini key | Field | Default | Range in `Normalize` |
| --- | --- | --- | --- |
| `upscale_on` | `upscaleOn` | `this_pc` (`rented_gpu`) | another value: `this_pc` |
| `remote_max_per_hour` | `double maxPerHour` | 0.50 | 0.05 to 10, not finite: default |
| `remote_max_per_run` | `double maxPerRun` | 2.00 | 0.10 to 100, not finite: default |
| `remote_ignored_file` | `std::wstring ignoredFile` | empty | |

- Constants, not settings: reliability 0.98, idle 15 minutes, all kinds of hosts.
- The key: only in the Windows Credential Manager, target `SRUpscale/vast.ai` (`VastWin.h`). **Never** in the ini, `SRUpscale.log`,
  `OutputDebugStringW`, a message, an exception text or a test. The local `std::string` is overwritten after use.
- Also never logged: `problem.text` (may hold addresses), offers, pictures' names together with a machine.
- The journal and the SSH keys have their own folders under `%LOCALAPPDATA%\SRUpscale`; nothing of a rental is in the ini.
- The remote choice is kept over a restart. Nothing is rented without the dialog, so that is safe.

## 5. The fake backend

`SRUP_REMOTE_BACKEND=fake`, read once by `RemoteBackend()`. Any other value that is not empty refuses remote runs (a typing error must
not rent anything). The seam is the `RunHost`: transport and link are replaced, `RemoteRun`, `RemoteSession`, `Vast.cpp`, the
import and the save path are the real ones.

`RemoteFake.h`, plain C++:

```cpp
class RemoteFake   // the made-up account and its machines; shared by all transports and links
{
public:
    struct Script { bool taken, cut, nodestroy, leftover, slow, failpicture; }; // from SRUP_REMOTE_FAKE, comma-separated
    explicit RemoteFake(Script script, int tileMs = 150);
    std::unique_ptr<VastTransport> Transport();
    RunSsh Ssh();                              // a made-up public key line; the link to the machine's worker
    int Rented() const, Running() const;       // for the tests
};
```

- **vast.ai**: answers the calls that `Vast.cpp` makes, in memory (model: `tests/unit/vast_fake.h`): three offers, "TEST RTX 4090" $0.31,
  "TEST RTX 5090" $0.45, "TEST RTX 3090" $0.18; credit $12.34; a machine that runs after about 5 seconds. Offers obey memory and limits.
- **The machine**: a worker behind a `RemoteLink` in memory (model: `Wire`, `WirePipe`, `Worker`, `WorkerLink` in
  `tests/unit/test_cpu_remoterun.cpp:36-385`), with pictures and results in several parts as `wire_parts.h` cuts them. About 2 seconds of model
  download with progress. A result is the input enlarged by repeating pixels, **with broad diagonal stripes over it**.
- **Binding**: must pass the checks of `RemoteSession.cpp:150-175` and of `srup_job_import_layer`: fingerprints `sha256:` + 64 hex digits,
  sizes above 0, model and VAE as asked for in `load`, attention as asked (`default` -> `flash2`), and exactly the preset's timestep. So
  `RemoteFake.cpp` has a copy of the table in `src/engine/model_info.cpp:287-289`. Names: `TEST-<model>`, `TEST-<vae>`.
- **`SRUP_REMOTE_FAKE`**: `taken` (the first offer is gone), `cut` (the connection drops once), `nodestroy` (destroying fails for 7
  minutes from the first try: at the end of a run it is tried for 5 before the machine counts as unsettled), `leftover` (a machine of an earlier start is there), `slow` (tiles of 3 seconds), `failpicture` (the second picture fails).

It cannot be mistaken for a real run, and cannot cost anything:

- `RemoteHost.cpp` decides once. In test mode it makes no `VastWinHttp`, no `SshKeys`, no `SshLink`, and never calls `LoadVastKey`.
- Its own journal folder, so a made-up rental never hides or replaces a real one.
- Window title "SR Upscale - TEST, nothing is rented" (`RemoteTestTitle`). The first line of the dialog and the second line of the status begin
  with `RemoteTestMark` "TEST, nothing is paid". GPU names begin with TEST.
- Result files end in `_TEST`, carry stripes, and their record names a model `TEST-...`.

## 6. Tests

### 6.1 Automatic

`test_cpu_remoteplan.cpp`, test names `plan_*` (Linux and Windows):

- GPU steps: each colour kind with each mode; tone with both sliders 0; what `WithoutGpuSteps` leaves alone.
- `RemoteModelOf`: the three files; one byte more; `SRUP_VARIANT_OTHER`. `LoadFor` for every combination, TAEF1 with FP16 set.
- Sizes: 8192 x 8192 fits, 8193 x 8192 does not; 4096 at x4 fits; a long thin picture; 0.
- `LowBitsFor`: the defaults give 8 (Sharpen 0.20); all off gives 0; Auto and resize back.
- Needs and money: sums; `AgreedFor` never above the limits, never below the chosen price and estimate; `ChosenFirst`: the chosen one first, the
  others in their order, and none that is over the run or time limit, over the price per hour, or over the estimate agreed to.
- `ErrorTextId`: every value of `RunError` has an id, all different, and **the id is in `Resources.resw`** (path by a compile
  definition); so is every other id in section 3 that `RemotePlan.cpp` returns. A new `RunError` must not compile: a `switch` without `default`.
- `Money`: 0, 0.001, 0.07, 2, 12.345, negative. `LineOf` and `ProgressOf` for each phase.
- `CannotDestroyItself`, `LookAgain` for every `RunError`, `KeepAwake` with each reason why a machine is not gone.
- `RemoteClose`: each row of the table, **with facts made by `FactsOf` from a `RunState`**, above all the end of a run whose machine is not confirmed gone
  (`running` false, `rented` true, `unsettled` with one entry, phase Idle and Destroying): AskGiveUp comes by itself. Also: a second X at once and
  after `late`; the machine that goes while the question is open; closing twice; an answer that comes too late; writes after `ShutDown`; unsaved results.

`test_cpu_settings.cpp`: the four keys there and back, defaults, out of range, NaN, an old ini without them.

`test_cpu_remotefake.cpp`, names `fake_*`: a real `RemoteRun` on `RemoteFake`: three pictures at x2 with 0, 4 and 8 low bits, one of several
parts, the result as expected with stripes; `Running() == 0` afterwards; each script word gives its event; `Stop`; `Shutdown` with
`nodestroy` leaves one unsettled and an entry in the journal; a run that ends with `nodestroy` (with a clock that runs faster) gives AskGiveUp through
`FactsOf` and `RemoteClose`, and Shutdown once a retry has worked.

Commands on Linux:

```
cmake -S src/worker -B build/worker -G Ninja && cmake --build build/worker
ctest --test-dir build/worker --output-on-failure
```

`src/worker/tests/CMakeLists.txt:25-33`: add the two tests, `RemotePlan.cpp`, `RemoteFake.cpp` and what `RemotePlan` needs, and
`add_test(NAME srup_remote_plan COMMAND srup_remote_tests plan_)`, the same for `fake_`. On Windows `tests\unit\run.cmd`; `tests/unit/CMakeLists.txt`
finds the tests by itself and gets the two sources at :59. The window compiles only in the Windows CI job.

### 6.2 To test on the PC, at no cost

Start with `set SRUP_REMOTE_BACKEND=fake` in a command prompt, then `SRUpscale.exe` from it.

1. The title says TEST. "Upscale on: Rented GPU", three pictures, Upscale. The dialog shows an offer; choose another; Cancel: nothing happens.
2. Again, Rent: status, rows, cost each second, results `..._TEST.png` with stripes, the end text, the machine destroyed.
3. Add two pictures during the run. Remove one that waits. Remove one that is being uploaded.
4. Stop and destroy; again with a second click. Close the window in a run: No, then Yes; the window closes by itself.
5. `SRUP_REMOTE_FAKE=nodestroy`: a run to its end; after 5 minutes of trying the bar; Try again; the PC does not sleep. Close in a second run: a second X at once
   does nothing, after 30 seconds it asks; without it the question comes by itself after 5 minutes. "Close anyway": the bar at the next start.
6. `leftover`, `taken`, `cut`, `failpicture`, one after the other.
7. Recover tones on; a colour adapter; a small colour model (goes along); Auto (training buckets) with a picture too small; a tree copy;
   automatic saving off and then closing (the question); a pasted picture; a photo that is turned by its EXIF data; a large picture (6000 x 4000 at x2).
8. A picture with the model loaded and a preview shown. After the run: Undo, Save as, then "This PC" and Upscale again: it is computed here.
   With a colour adapter and "Continue without it": the viewer shows the picture without the colours, as the file; another colour model chosen: its colours come.
9. Move Sharpen while pictures are on their way: files have the old value, the viewer the new one.
10. During a video run the choice is disabled. Drop a video in a remote run: it waits.
11. **Local upscaling without the variable**: a picture, a folder, Auto, Recover tones, a video, against the last release: same files.
12. An output folder that cannot be written (a removed drive): the run ends after the second result. With another folder, Upscale: they are saved, nothing is rented for them.
13. In a run: add a picture and at once change the scale; add one and at once remove it; change the model, then add one.
14. Settings > Remote during a run, and with `leftover`: Save and Remove as in 3.6. A new key saved: the search starts.
15. A second copy of the app beside the first: its Upscale says which copy to close.
16. Without the NVIDIA driver or without a model, if a PC is at hand.

With the real key, and only when the user says so (it costs cents): Test in the settings; one picture with $0.20 as the limit; look at vast.ai's own page
that the machine is gone.

## 7. Build tasks

Order: **A**, check; then **B**, **C** and **D** at the same time; then the join: CI, two independent reviews (level 3: money, and the
path of local upscaling), the PC tests. Each brief begins with this:

> You are an agent on this task, not the orchestrator. Do not start other agents. Do not commit, push, merge, switch branches or touch git
> stashes. Report back to me. Make no request to vast.ai. Read `<path>/design.md` whole and `src/app/RemoteRun.h` first. Edit only the files named.
> Keep LF line endings. Warnings are errors (/W4). Style: as the file around it. No new texts beside section 3. If the design is wrong
> or silent, stop and say so.
> Output: a list of the changes with `file:line`, what the checks said, and what you could not check.

**A. Rules, settings, texts** (Sonnet, high effort)
- Goal: sections 1.1, 4 and the texts of 3 exist and are tested; the project file names all new files of the step.
- May edit: `RemotePlan.h/.cpp`, `Settings.h/.cpp`, `Resources.resw`, `SRUpscale.vcxproj`, `tests/unit/test_cpu_remoteplan.cpp`,
  `tests/unit/test_cpu_settings.cpp`, both `CMakeLists.txt` of the tests.
- Check: the Linux commands of 6.1 with no warning; `plan_` passes; the resw is valid XML without a name twice; `git diff --stat` shows no file rewritten.

**B. Host and fake** (Opus, high effort: it decides whether something real is rented)
- Goal: sections 1.2 and 5.
- May edit: `RemoteHost.h/.cpp`, `RemoteFake.h/.cpp`, `tests/unit/test_cpu_remotefake.cpp`, both `CMakeLists.txt` of the tests (from A on).
- Check: `fake_` passes ten times in a row, and with `-fsanitize=address,undefined` as in `worker.yml`; the tests of `nodestroy` need no real minutes; `grep` shows that `VastWinHttp`, `SshKeys`,
  `SshLink` and `LoadVastKey` are only in the branch for `RemoteMode::Real`. `RemoteHost.cpp` compiles only on Windows: say so.

**C. The window** (Opus, high effort)
- Goal: sections 2 and 3.1 to 3.5.
- May edit: `MainWindow.*` only. Uses `RemotePlan.h`, `RemoteHost.h`, and `ShowRemote()`, `SetRemoteRun(bool)`, `KeyChanged()` of `SettingsDialog` as given here.
- In two steps, reported one after the other. **C1**: `PreparePicture` (with
  `withJob`), `JobSettingsNow`, `TakePrepared`: code moved, nothing else. **C2**: the rest.
- Check: `git diff --color-moved=dimmed-zebra` of C1 shows only moved lines; every row of 2.9 is there, and no other use of `m_running` or
  `m_videoRunning` has changed; no `this` in `notify` or `pixels`; every path of a Done ends in `Saved` or `SaveFailed`; the check for
  `m_closing` and `m_remote` after every `co_await`; `MakeRunPicture` and the plan read no settings but their `RemoteSetup`; every id used is in the resw. The compiler is the
  Windows CI job: the orchestrator pushes, and hands errors back.

**D. Settings dialog and README** (Sonnet)
- Goal: section 3.6 with the rules for the key while a machine may run; in the README what it is, what it costs, what is sent, where the key is, that the machine is destroyed.
- May edit: `SettingsDialog.xaml`, `.xaml.h`, `.xaml.cpp`, `README.md`.
- Check: every `x:Uid` has its texts; the key is in no ini, message or debug output; the dialog closes during a test without a crash (reading the code: weak references).

What the reviews should look at: (1) money: can anything be rented without the dialog, twice, or be forgotten; what may stand in for the chosen offer; the exit; results
that are paid for and lost; (2) local upscaling: is every change of 2.9 without
effect when nothing was rented; `WithOptions`, `OptionsFor`, `SaveKept`; the moved code. These reviewers are all Claude; an outside review on the PC is worth it.

## 8. Risks and limits, known and accepted

- **Swapped options** (2.6) are the price for not touching the save path. They hold only while `SaveResult` and `AppendReport` do not wait or
  open a window. A comment at both says so.
- **Memory**: an imported result is as large as a local one. Beside it there are up to five waiting results (4 GiB at most, `RemoteOptions::resultBytes`) and,
  for the same pictures, their decoded source and input (3 bytes a pixel each: up to 0.4 GB a picture at the largest input, more with a larger source that is
  reduced first). Results that could not be written stay as well: two, and those on their way when the run is stopped.
- **An unsaved result of the picture shown** goes to its earlier versions when a setting is changed, as today, and is lost from there like any of them (another
  file is shown, memory runs low). The question at closing does not count those.
- **The PC stays awake** as long as the app tries to destroy a machine, also for days without a connection. That is wanted: the machine costs money.
- **A stand-in is held to its estimate, not to its cost**: with a slow line it can cost more than the dialog said, up to the limit per run.
- **The picture is read twice** in Auto (for the plan, then to be sent). It must not change in between: another size fails that picture.
- **A machine whose start vast.ai words with "error" in a package name** (`libgpg-error0`) could be taken for a failed start. Known from the
  plan, in `Vast.cpp`; not part of this step.
- **Not checked here**: nothing was compiled; the two addresses at vast.ai; that `Close()` raises no second `Closing` (harmless: `m_closeDecided`).

## 9. Questions for the user

1. **When the chosen GPU is taken or does not work, may another one be used without asking again?** Proposed: yes, if it costs at most 25 % more an hour
   (never above the hourly limit) and is estimated at most 50 % (or 5 cents) above the shown total. The dialog names both amounts. Otherwise the run fails and
   the dialog has to be answered again. Recommended: yes.
2. **"Stop and destroy" waits up to 3 minutes for results that are already paid for**; a second click destroys at once. Recommended: yes.
   (Closing the app destroys at once.)

## 10. Points of the reviews that were not taken over

- **"Look for leftovers at the start only when the journal has a rental"** (so that a copy that is merely open does not hold the journal). Refused: that search is
  the only thing that finds a machine whose entry is missing here, for example after a key of another account was used, and the user wants leftovers looked for
  at the start. The price is that of two copies open at once only the first can rent; the text now says that and what to do.
- **"Do not keep the job of a picture whose colours were left out"**, the second way offered for the viewer. Refused for the first one (`colorLeftOut`): without
  the job there is nothing to save again, and nothing to show with automatic saving off.
- **"Say in the dialog that a stand-in can cost up to the limit"**, instead of a filter. Refused for the filter by estimate; the limit is in the dialog anyway.
