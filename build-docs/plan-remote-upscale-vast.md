# Plan: upscale the queue on a rented vast.ai GPU

Status: phases 0 to 4 are built and merged, and the user has upscaled pictures on a real rental from the app (2026-12-25).
Phase 5 is built in pull request 37 (see its results). Written 2026-12-24 against 0.4.0.

## Goal

An "Upscale on" choice in the app: **This PC** or **Rented GPU (vast.ai)**. With the second, clicking Upscale rents a
machine, sends the queued pictures, saves each result where a local run would have saved it, and destroys the machine
when the queue is done. Nothing is rented without a confirmation showing the price.

**In version 1:** pictures, all three upscalers, the VAE and TAEF1, every resize and output option, one instance with one
GPU, on-demand rentals.

**Not in version 1:** videos, live previews, multiple instances, interruptible rentals, and the steps that run an adapter
or colorizer on the GPU (Recover tones, the colorizers, adapter-based restore). A queue that needs one of those is
refused before renting, naming the option. The small colour models can run on the CPU, so they stay available.

## The main constraint, and the design that follows

vast.ai machines run Linux; I found no documented Windows support. The engine is Windows-only today: Windows Imaging
Component, colour management, DXGI, BCrypt and Win32 files.

So only the GPU step moves. The app already splits a picture into three stages, and only the middle one needs the GPU:

| Stage | Where | Code today |
| --- | --- | --- |
| Decode, orientation, sRGB, resize or crop | PC | `MainWindow::PrepareJob` |
| Tiles through the model, then the blend | **Rented GPU** | `srup_engine_run`, `srup_job_blend` |
| Fidelity, colour fix, sharpen, metadata, file writing, sidecars | PC | `MainWindow::WriteResult`, `Compose.cpp` |

This has three benefits:

- The Linux worker needs no image codecs, colour management or metadata code, which is most of the Windows dependency.
- File names, folder-tree copies, training buckets and reports keep using today's code.
- The machine never gets the original file, its name, or its EXIF and GPS data. It gets pixels and settings.

### Alternatives turned down

| Option | Why not |
| --- | --- |
| Port the whole command-line tool to Linux | Needs replacements for the Windows codecs and colour code, whose output could differ from the app's |
| Run the Windows build under Wine | CUDA under Wine is unofficial, and would depend on each host's driver |
| Python or ComfyUI on the machine | A second implementation of the model with different output and speed |
| Send back raw tiles, not the blended picture | Simplest for the engine, but tiles overlap and are 6 bytes per pixel, so the paid GPU waits for the download |

## Parts to build

### 1. Linux worker (`src/worker`, new)

A small program linking a reduced engine library: model loading, tiling, the transformer and VAE, blending, CUDA kernels.

- Port `device.cpp` (DXGI), `safetensors.cpp` (file mapping), `hash.cpp` (BCrypt), `common.cpp` (UTF-16), and the
  Windows parts of `api_engine.cpp`. Leave out `image_io.cpp`, `image_write.cpp` and `record.cpp`.
- Put platform code in `platform_win.cpp` and `platform_linux.cpp`, not `#ifdef`s through the engine. This keeps merges
  from upstream (aoleg/SR-Upscale) manageable.
- Make the MSVC-only flags in `src/engine/CMakeLists.txt` conditional.
- Build with CUDA 12.8, the project's minimum, to accept more hosts than the 13.x toolkit used for releases.
- Ship it as a public container image, pinned by digest in the app. Model files are not in the image; the worker downloads
  them from the pinned Hugging Face URLs and checks the hashes already in `Downloader.cpp`.

### 2. Engine API addition (`include/srup.h`)

One new function imports a finished model layer and the identity of the model that made it into a local `srup_job`. After
that, `srup_job_blend` and `srup_job_record` work as if the tiles had been computed here, so composing, the viewer,
Save as and the result's record need no remote version. The API version goes up by one.

### 3. vast.ai client (`src/app/Vast.*` and `VastWin.*`, new)

Plain C++ on WinHTTP, like `Downloader`, with JSON handling covered by unit tests.

| Need | Call |
| --- | --- |
| Find offers | `POST /api/v0/bundles/` |
| Rent | `PUT /api/v0/asks/{offer}/`, with a label unique to this copy of the app |
| Attach the session's SSH key | `POST /api/v0/instances/{id}/ssh/` |
| Watch startup | `GET /api/v0/instances/{id}/` |
| Find leftovers | `GET /api/v1/instances/`, filtered by our label |
| Destroy | `DELETE /api/v0/instances/{id}/`, retried until the instance is gone |

**Offer filter:** verified, one GPU, compute capability 8.6, 8.9 or 12.0 (what the kernels are built for), CUDA 12.8 or
newer, enough memory for the chosen model, reliability of at least 0.98, a direct port, and not on the user's ignored list.

**Ranking:** by estimated total for this queue (GPU time, disk and traffic), not hourly price. Traffic matters: in a
sample of 200 offers it ranged from free to $0.08 per GB.

### 4. Connection (`src/app/RemoteSession.*`, new)

Windows 11's own `ssh.exe`, started hidden, carrying a small framed protocol over its input and output. No port of ours is
exposed and no library is added. If `ssh.exe` is missing, the app says how to add it.

- A new key pair per rental, deleted afterwards. The host key is accepted on first connection and pinned for the session.
- Messages: `hello` (versions), `load`, `picture`, `progress`, `result`, `ack`, `cancel`, `ping`.
- The worker runs apart from the SSH connection and keeps each result until it is acknowledged, so a dropped connection
  resumes without computing anything twice.
- Every picture and result carries a SHA-256.
- Results travel as the blended picture, losslessly compressed, at 16 bits per channel so later steps don't work on rounded
  values. Phase 1 measures this against 8 bits, which would be much smaller.

### 5. Run controller and queue (`src/app/MainWindow.Remote.cpp`, new)

A separate controller, as videos already have, not a change to the local run. `RunPipeline` allows one picture on the GPU
at a time. A remote run needs three stages overlapping: one uploading, one computing, one downloading. It reuses
`PrepareJob` and `SaveResult`. Rows gain the states Uploading, On the rented GPU and Downloading.

`JobKey` and the model checks currently assume a model file on this PC. Remote runs need a catalogue entry instead, so the
app works on a PC without the model or a supported card.

### 6. Interface

- **Options pane:** "Upscale on", beside the Upscale button.
- **Settings > Remote (new section):** API key with Test, maximum price per hour, maximum spend per run, the file of ignored
  machine IDs, the run records. Built as constants, not settings: reliability, all kinds of hosts, idle minutes.
- **Confirmation before every rental:** GPU, location, price per hour, estimated time and total, the spending limit, and
  that the host could technically see the pictures.
- **During a run:** status, elapsed time, cost so far, and **Stop and destroy**, always visible while a machine exists.

The API key goes in Windows Credential Manager, never in `SRUpscale.ini`, the crash log or the rented machine. The settings
page names the permissions a restricted key needs: `instance_read`, `instance_write`, `misc`.

## Making sure no machine is left running

vast.ai has no documented expiry option at rental, so this needs several independent layers:

1. The app destroys the machine when the run finishes, fails, is cancelled or reaches the spending limit, and confirms it
   is gone.
2. A label is chosen and saved **before** the rental request, so a machine is findable even if the app dies before the reply.
3. At every start, the app looks for machines with its label and offers to destroy them. It never touches others.
4. A watchdog on the machine destroys it after 15 minutes without contact from the app (30 when it was never reached), or at the run's time limit. It uses
   the restricted key vast.ai puts in each container and is separate from the worker, so a worker crash cannot stop it.
5. If a destroy cannot be confirmed, the app keeps a red message with a link to the vast.ai console.

Machines are destroyed, not stopped: a stopped one still costs storage.

## Failures

| What happens | Response |
| --- | --- |
| The offer is taken | Try the next one within the confirmed price, up to three times |
| Startup is stuck or too slow (10 minutes) | Destroy, try one other machine, then stop |
| Connection drops | Reconnect for 5 minutes, then destroy; unfinished pictures go back to Waiting |
| One picture fails | Mark it Failed and continue, as today |
| GPU out of memory or lost | Destroy and stop with the reason; before anything is computed, one other GPU is tried first |
| Balance runs out | Stop, keep finished results, link to billing |
| App closed during a run | Ask, then destroy; finished results are already saved |

## Order of work

Each phase is useful to check on its own, and the first two decide whether the rest is worth building.

| Phase | Work | Done when |
| --- | --- | --- |
| **0. Trial** | Build the reduced engine on Linux; rent one cheap machine by hand; check startup, SSH and the self-destroy key | One test picture's tiles come back, and the machine destroys itself |
| **1. Worker** | Worker, protocol, container image, CI build; measure 16-bit against 8-bit results | A scripted batch survives a cut connection, with output matching a local run within the agreed tolerance |
| **2. Engine import** | The new API function | A job made from imported pixels saves the same file as the local job they came from |
| **3. vast.ai client** | Client, key storage, offer ranking, leftover search | Unit tests pass against recorded replies; one supervised rent and destroy works |
| **4. App** | Controller, queue states, interface, spending limit | A mixed folder runs from click to saved files, and the machine is gone |
| **5. Hardening** | Every row of the failure table forced on purpose; README and privacy section | No case leaves a machine running |

Phases 2 and 3 can run alongside phase 1. Phases 0, 1, 3, 4 and 5 need paid rentals, each agreed beforehand. The app needs a
Windows PC to test, and the comparison with local output needs a local RTX card.

**Tests without a GPU or spending:** offer filtering and ranking, cost estimates, JSON, protocol framing, the controller's
states against a fake worker and a fake vast.ai server, and the watchdog's timing.

### Phase 0 results, 2026-12-24

The engine builds on Linux and ran on a rented RTX 5060 Ti (vast.ai, $0.114 per hour, driver 610.57), from the
`claude/linux-engine-trial` branch with the INT8 model:

- 1024 x 1024 at x4: 25 tiles in 19.5 s, 0.78 s per tile (the README gives 0.69 s for this card on Windows).
- Two runs gave the same bytes. The picture looked right by eye. Not yet compared with a Windows result.
- Model load 3.1 s, engine peak 5.27 GiB.
- Rental to running container: about 3 minutes, with NVIDIA's large development image. The worker's image will be smaller.
- The container does get its own key and ID. **Self-destroy is still unproven:** the test script's own command was wrong,
  and the machine was destroyed from outside, as the plan's other layers intend.

Self-destroy was settled in phase 1.

### Phase 1 results, 2026-12-24

Merged as pull request 30: the worker, its protocol (`src/worker/PROTOCOL.md`, which replaces the outline above where they differ),
the watchdog, and the image `ghcr.io/speedyrulz/srup-worker:0.4.0` (216 MB, public). Two rentals of an RTX 5060 Ti:

- Running 40 to 80 seconds after the rental. The first picture took 2.5 minutes, most of it the 4 GB model download.
- 1024 x 1024 at x4: 20.2 s through the worker, and exactly the pixels of phase 0's direct run.
- Three pictures over SSH from the machine to itself, with the link cut twice: all complete, nothing computed twice.
- **Self-destroy works**, twice, with the machine's own key, after 5 idle minutes.
- vast.ai starts sshd before `onstart`. The image has no host keys, so that sshd ends; `srup-start` makes keys and starts it.
- vast.ai's `authorized_keys` ends without a line break: whoever appends a key must start with one.
- A 4096 x 4096 result is 13.8 MB at 8 bits and 38.9 MB at 12 (a generated pattern; photos will differ).

Still open: SSH from Windows with a key per rental, a comparison with a Windows result, photos, and cards other than this one.

### Phase 2 results, 2026-12-24

`srup_job_import_layer` is in the engine (API version 8), merged in PR 31. The app does not use it yet.

- Without extra steps the saved pixels are exactly the 8-bit values the rented machine computed. The record matches a local
  job's, except `software.engine` when the machine ran another engine version.
- Colour fix, fidelity and sharpen work in float, so with them a value can differ by 1 of 255. Phase 4: ask for 16-bit results
  whenever such a step is on.
- Phase 4: take the model from the `result` message, not from `loaded`, which has no timestep or attention.
- ComfyUI nodes already installed refuse API version 8. The updated ones take 7 and 8: release them with the app.
- Still open: a run on an imported job, on a GPU.

### Phase 3 results, 2026-12-25

`src/app/Vast.*` (portable) and `VastWin.*` (WinHTTP, Credential Manager), merged in PR 32. The app does not use them yet.

- Tested against a simulated vast.ai, including thousands of random runs with lost replies, crashes and clock jumps.
- The key test, the search and the leftover list work with the real service: 137 suitable offers on 2026-12-25.
- Every rental is noted on the disk before it is asked for. While a note is open, nothing else is rented.
- A second machine is tried only when the first one was shown by vast.ai and is confirmed gone.
- One copy of the app at a time owns the notes. Any other gets the error `InUse`.
- Phase 4: call `Destroy` for each `possible` leftover that has an ID, show how many ignored machines were read, and map all
  error kinds to texts.
- Two small things to tidy in phase 4: `Destroy` of an old copy of a rental that never had an ID searches for its whole time, and
  an old copy whose ID now has another label can bring a closed note back for an hour.
- **Supervised rental done** (RTX 5060 Ti, $0.135 per hour): running after 84 seconds, destroyed, and confirmed gone 5 seconds
  later. Label, machine and price were right from the first look, and the SSH key was accepted before the machine ran. A second
  DELETE for the machine answered 404. The test did not log in over SSH.
- Phase 4: while loading, vast.ai shows the package installer's output. A package name such as `libgpg-error0` in it could be
  taken for a failed start when it stays for several looks. Make that check stricter.

### Phase 4 results, 2026-12-25

Merged in PR 33 (connection), PR 34 (run controller) and PR 35 (interface). The design of the interface is in
[design-remote-interface.md](design-remote-interface.md).

- **Speed of the connection on a rented machine:** 151 and 104 Mbit/s up, 1352 and 857 Mbit/s down.
- **Decided:** the machine is destroyed right after the last picture. With Recover tones or a GPU colour step on, the app asks
  before it rents. The model is the one selected on the PC, else the user picks one.
- **Decided:** another GPU may stand in without a new question, at most 25 % more per hour and never above the hourly limit. The
  first click on Stop and destroy still fetches finished results, the second destroys at once.
- Every run ends after 4 hours at the latest. The PC stays awake while a machine is not confirmed gone.
- `SRUP_REMOTE_BACKEND=fake` runs the whole flow with a made-up vast.ai, in a window of its own. Steps: design, section 6.2.
- Tests run on Linux and Windows for everything but the window itself, which has none. All reviewers were Claude: an outside
  review is still worth it.
- Building the app and the unit tests now also needs the submodule `third_party/libwebp`.
- Done since: only the last line of the status text counts as a failed start, so a package name such as `libgpg-error0` does not.

### Phase 5 results, 2026-12-26

In pull request 37. The audit found no way in the code that leaves a machine running without a warning, but these gaps, now closed:

- The reason why a first machine was given up was thrown away. It is now shown, during the run and at its end.
- Every rented run writes a small text file, the last 20 kept, without picture names, pictures, keys or addresses.
- One "no such machine" answer ended a start. Now two in a row do.
- `SR Upscale test mode.cmd` starts the TEST window: `set` in PowerShell sets no environment variable, and that led to a real rental.
- The stand-in can force six more failures (`nostart`, `nomodel`, `nowatchdog`, `nocredit`, `unclear`, `dead`).
- Credit used up now links to vast.ai's billing page.

- **Killed app, real rental, done** (2026-12-26, version 0.4.0, RTX A4000, $0.092 per hour): the app was ended by force after two of
  19 results were saved. The machine destroyed itself: still there 15.0 minutes later, gone at 15.4, with `idleMinutes` at 15.
  Nothing else destroyed it: the run record stopped at "Working" and the rental's note was still on the disk. At the next start
  the app cleared that note, and showed no message about the interrupted run.
- The list of machines shows no machine numbers, so equal offers cannot be told apart.
- With "Upscale on: Rented GPU", the code still loads the model and previews on the PC's own GPU when a picture is opened (read in
  the code, not run). Eject before adding pictures prevents it.
- The file of ignored machines may be the RulZ apps' `vast-machines.json`, but every number in it counts, favorites included.

Still open: whether the restricted key can read the credit; the manual steps on a Windows PC; a review by someone other than Claude.

## What it might cost

An illustration, not a measurement: 500 pictures of 1024 x 1024 at x4 are about 25 tiles each. At the README's 0.69 s per
tile on an RTX 5060 Ti that is about 2.4 hours. The cheapest such offers on 2026-12-24 were about $0.08 to $0.09 per hour, so
about **$0.20** of GPU time. If each result is about 70 MB (a guess until phase 1), 35 GB of traffic adds about $0.18 at the
sample's typical $0.005 per GB, but $2.80 at its highest. Startup and disk are extra.

## Risks

- **Linux output is not yet compared with Windows output.** The engine runs on Linux, but no Windows reference was available.
- **Slow home connections.** The GPU waits if downloads can't keep up. The estimate must include the user's speed.
- **Slightly different pixels.** `srup.h` already warns that GPU architectures differ slightly, so a remote result may not be
  byte-identical to a local one.
- **Privacy.** vast.ai says hosts can technically access files on their machines. Encryption in transit does not change that.
- **vast.ai's documentation contradicts itself** on the format of `env` and on which machines get an account's SSH key.
  `env` was not needed so far; the SSH key question is for phase 2 or 3.

## Decisions needed

1. **Decided 2026-12-24:** version 1 is pictures only, without videos or GPU colour steps.
2. **Decided 2026-12-24:** the worker is a public image on GitHub's registry under your account, and the app talks to it with
   messages over SSH.
3. **Decided 2026-12-24:** the best offer is picked automatically, with "Choose another" in the confirmation.
4. **Decided 2026-12-24:** the default limits are $0.50 per hour and $2 per run, both editable.
5. **Decided 2026-12-24:** the ignored machines come from any text file, plus manual entries. Every whole number in it counts as a
   machine ID, and nothing is rented when the file cannot be read.
6. **Keep this in your fork, or offer it upstream?** Recommended: build in the fork, and offer the Linux platform split
   upstream early, since that is the part most likely to conflict in merges.

## Sources

vast.ai's [API reference](https://docs.vast.ai/api-reference) and [guides](https://docs.vast.ai/guides), read 2026-12-24. The offer
filter was also run as a live, read-only search that day. Nothing was rented.
