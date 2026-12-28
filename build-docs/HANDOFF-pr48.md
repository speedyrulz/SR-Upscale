# Handoff: finish SR-Upscale PR 48 on the PC

Written 2026-12-28 by the cloud session that did the audit. Everything below was checked at commit `953fe31`.

## The job

Try the fixes in [speedyrulz/SR-Upscale#48](https://github.com/speedyrulz/SR-Upscale/pull/48) in the real app on this PC, fix or remove what fails, and merge the rest. The PR is a draft on branch `claude/hopeful-davinci-8jolt3`.

These fixes pass every GitHub check (App, Engine, Tests), so they compile. **Most have never been run**: the cloud machine had no Windows, no app window and no graphics card.

Done means: every numbered test below has a result, failing fixes are repaired or reverted, GitHub's checks are green, the PR is merged (except the docs commit, see "The docs commit"), and the user has a short report.

## Rules from the user

- **Ask before using the GPU, every time work starts on it.** The user's standing preference: "Always get permission before using my machine's local GPUs, or vast.ai GPUs for generating, training, or testing." Say which GPU, what will run and for how long, then wait for the OK. One OK can cover a named list of tests.
- **The app may load a model onto the GPU when it starts.** For tests in group A, use a test copy of the program without a `models` folder and with none chosen in Settings, or get the OK first.
- **Never rent a real machine.** Use `SRUP_REMOTE_BACKEND=fake`.
- Use the existing local checkout. If there is none, ask before cloning.
- This is a fork of `aoleg/SR-Upscale`: keep changes small, and do not write to the original project.
- The user asked for finished and checked fixes to be merged. A fix that was not tested stays out of main.

Also ask before a test that touches the PC itself: filling memory, turning off the page file, changing the sleep time, or disabling the graphics driver. Restore each setting afterwards. Use copies of photos and videos, never the user's originals.

## What is already done

- [#47](https://github.com/speedyrulz/SR-Upscale/pull/47): 95 tested changes, merged. Main was green afterwards.
- [#49](https://github.com/speedyrulz/SR-Upscale/pull/49): UI work from another session, merged to main and then into this branch. Its one conflict, after the rent dialog in `src/app/MainWindow.Remote.cpp`, was read again and is right.
- The user has a file `sr-upscale-audit-findings.md` with every finding. It is not in the repository.

Do not repeat the audit. If something in `src/app` looks odd, read the commit message first.

## Get the build

GitHub's checks keep no downloadable build, so build it here.

First look for uncommitted work in the checkout. Then use a separate worktree, so that nothing of the user's is touched:

```bash
git fetch origin
```

```bash
git worktree add --detach ../sr-upscale-pr48 origin/claude/hopeful-davinci-8jolt3
```

`git log -1` there should show `953fe31` or a later commit.

Build in this order, from the worktree (details in `build-docs/README.md`):

```bash
build.cmd
```

```bash
src\app\build-app.cmd
```

The program is then in `RELEASE`, started with `RELEASE\SRUpscale.exe`. It needs Visual Studio 2026 (toolset v145) for the app and the CUDA Toolkit 13. A first build takes about 13 minutes on 24 threads, or about 2 with the kernel cache: set `SRUP_KERNEL_CACHE_DIR=%LOCALAPPDATA%\SR-Upscale\kernel-cache` before the first build.

For before-and-after comparisons, build main the same way in a second worktree. Run the CPU unit tests once, without a GPU:

```bash
tests\unit\run.cmd
```

## Switches that help

| Environment variable | Effect |
|---|---|
| `SRUP_REMOTE_BACKEND=fake` | A stand-in for vast.ai: no connection, no cost |
| `SRUP_REMOTE_FAKE=nomemory` | With the one above: this PC has no memory for the first result |
| `SRUP_VIDEO_BACKEND=fake` | A stand-in for the video module. Not proof for tests about real videos |
| `SRUP_HOST_TAKEN=<MB>` | The app counts this much memory as in use by others. It changes only what the app reads. It does not make an allocation fail, so it cannot replace a real shortage |

## Tests, group A: no upscale needed

These should not need the GPU if no model is loaded (see the rules). Two exceptions: steps 3 and later of test 1 start a video job, and tests 2 and 4 may ask for a model file to be present. Ask first for those.

A test's title usually names the **old problem**. The text under it says what should happen now. Where a test says to look for SRUpscale.exe in Task Manager, the program itself is `SRUpscale.App.exe`; `SRUpscale.exe` is only its launcher.

**1. Only the video shown keeps its decoder open** (medium; `845210c`)

1. Drop a folder with about 20 clips in 4K into the app and watch its memory in Task Manager: it should grow by about one decoder (up to 400 MB), not once per clip. 2. Click through several videos and a picture: each video shows its first frame after a short moment, and memory stays level. 3. Start a video job, select another row, come back: the timeline shows the processed part and Play works. 4. Stop the job, go away and back: the part made is still shown. 5. Cancel the job while its row is shown and while it is not: the partial file is renamed to the output's name. 6. Rewrite an interrupted MP4 and click away and back during it: no error, and the result can be played afterwards.

**2. A run ends when this PC has no memory to receive its results, instead of paying for all the rest** (medium; `74bcb5b`)

Set SRUP_REMOTE_BACKEND=fake (no cost) and start the app. Queue about 20 pictures whose results are very large (for example 4096 x 4096 at 4x, 1.6 GB each), choose Rented GPU and start. After the run has begun, use up the PC's memory with another program, with a small fixed page file, so that no 1.6 GB block is left. Expected: after the second row in a row with 'There is not enough memory on this PC for the result.' the run stops, the remaining rows go back to Waiting, and the closing message says that the results could not be saved and which ones are kept. Before the fix all 20 rows fail one after the other.

**3. Settings that could not be saved were lost without a word** (medium; `59da796`)

Put SR Upscale under C:\Program Files (or make SRUpscale.ini read-only), start it without administrator rights, open Settings, change something and close the dialog: a warning names the file. The same after choosing a models folder. In a writable folder no message appears.

**4. Nothing can be rented from the open rent dialog once the window is closing** (low; `fdb81ff`)

Set SRUP_REMOTE_BACKEND=fake and SRUP_REMOTE_FAKE=nomemory and start the app. Upscale one very large picture on Rented GPU: its result is kept ('Click Upscale to save them'). Add a second picture and click Upscale: the kept result is written and the rent dialog opens. While it is still being written press X, then click 'Rent and upscale'. Expected: no run starts, and the window closes by itself when the file is written. Before the fix a run starts and the status line says that the GPU is being destroyed.

**5. Files given with a relative path at the start were not treated like others** (low; `be52f7c`)

In a console: cd to a folder with photo.jpg and run the full path of SRUpscale.exe with photo.jpg. The picture opens; Show in folder opens Explorer there; dropping the same file again does not add a second row; output as a copy of the folder tree is accepted.

**6. Starting again just after closing could show nothing for 5 seconds** (low; `44f6e6a`)

Close SR Upscale and start it again within half a second, several times: a window is there each time without a pause of 5 s. With a window open, start it with a picture: the picture goes to the open window and no second window opens.

**7. A crash log that could not be opened once was switched off for good** (low; `0d52628`)

With the crash log on, make SRUpscale.log read-only, start and close the program, make it writable again, start: Settings shows the crash log on. Then switch it off by hand, close and start: it stays off.

**8. A maximized window closed while minimized came back as a normal one** (low; `9b5a644`)

Maximize the window, minimize it, close it from the taskbar's right-click menu, start again: it opens maximized. The same with a normal window: it opens normal at its old place.

**9. Dropped or pasted things without a file were ignored without a message** (low; `dafbc1c`)

Drag a picture out of an opened .zip (or from a phone connected by USB) into the window: either it opens or the message says that there is nothing to open. The same with copy and Ctrl+V. A normal file still opens both ways.

**10. Pasted pictures stayed in the temporary folder for good after a crash** (low; `3cf1bb0`)

Paste a picture with Ctrl+V, end SRUpscale.exe in Task Manager, look for the pasted-<number> folder in SR Upscale's folder under %TEMP%: it is there. Start again: it is gone after a second. With a window open that has a pasted picture, start a second copy from another folder: the first one's pasted picture still opens.

**11. Clear on a long queue stopped the window** (low; `dd0be31`)

Open a folder with 10,000 small files and click Clear: the queue is empty at once. With a video whose job is stopped, or a paid result that is not saved, among the files: the same questions and the same files kept as before.

**12. Portrait phone photos were decoded again for every band of rows** (medium; `6c7f64b`)

On Windows time the opening of a 12 to 50-megapixel portrait phone JPEG (EXIF orientation 6 or 8) with main and with this commit, several rounds alternating: it should be clearly faster and never slower. The picture must look the same and upright; also try orientations 3 and 5, and a rotated PNG with transparency. If it is not faster, drop the commit.

## Tests, group B: need upscales, so ask for the GPU first

Start with test 13, the only one of high severity.

**13. Closing the window while a result is being written lost the result** (high; `18b7a33`)

Upscale a 24-megapixel photo at 4x as PNG with automatic saving. The moment the row says it is saving, close the window. The window goes away, SRUpscale.exe stays in Task Manager for some seconds, then ends; the finished PNG is in the output folder and no .srup-tmp file. Repeat with Save as.

**14. The result of a finished short clip can be played** (medium; `5fd1336`)

Upscale a clip shorter than one second with NVENC and keep its row selected. When the row says it is saved, the timeline should be fully marked as processed, Play should be enabled, and the divider should show source against result. Then do the same with a clip of a minute that is playing while the job ends: playback should not be interrupted.

**15. Finished results that had been dropped from memory still said 'Done, not saved'** (medium; `b8e7216`)

Turn automatic saving off. Upscale three small pictures: all rows say 'Done, not saved'. Change the scale from 2x to 4x: the rows of the pictures not shown go back to waiting; the one shown too, once another row is clicked. Click Upscale: all are made again. Also: change the scale and back to 2x without clicking another row: the picture shown is done again as before.

**16. Looking through a folder filled the memory** (medium; `41e32c5`)

On a PC with 16 or 32 GB open a folder of 60 photos of 24 megapixels, model loaded, and step through all with the arrow keys, waiting for each preview. Memory of SRUpscale.exe in Task Manager must level off with about an eighth of the RAM free, and the last previews must be complete. Then cancel a run half way, look at other pictures, and Upscale again: the cancelled picture goes on from its tiles.

**17. A result too large for WebP or JPEG was found out only after the whole upscale** (medium; `ca6d24e`)

Output type WebP, automatic saving on, 4x. Queue a 6000x4000 photo and a 1000x1000 one, click Upscale. The large one fails at once with the message that WebP holds 16383 pixels a side; the small one is made and saved. With PNG both are made. Repeat at 16x with a 1200x800 picture: refused at once as before.

**18. With a full disk the run went on and filled the memory** (medium; `de7e570`)

Set the output folder to a nearly full USB stick, queue 10 pictures, click Upscale. After two rows fail to be written the run stops and the message bar says 'The run was stopped, for two results in a row could not be written'. Free some space, click Upscale: the two are written without being computed again and the rest follows. A single failure between good ones must not stop a run.

**19. An older, slower scan replaced the list of the models folder chosen after it** (medium; `8168c34`)

Set the models folder to one with many files on a sleeping or network drive, click Scan again and at once choose another folder on the SSD. After both scans have ended, the list, the VAE and the loaded model are those of the SSD folder.

**20. No memory for an area or a helper thread ended the program from inside ComposeAfter** (medium; `805ab0f`)

With little free memory (another program holding it, page file off) open a large result (6144x6144 or more), set the color fix to Wavelet and change the sharpening strength several times. The program stays open; at worst some areas keep the old look until the next change. With enough memory the 'after' side looks as before.

**21. A picture opened beside a stopped video was not the one shown** (medium; `6372c1f`)

Start a video upscale, stop it so that it can be continued, then drop a photo on the window: the photo is shown and its row selected, the video's row stays above it with Continue. Opening files with an empty queue still shows the first one.

**22. Save as could write another picture than the one it was opened for** (low; `8197bf2`)

Add a very large folder on a slow drive, and before its files are listed open Save as for a finished result. Wait with the dialog open until the queue has been replaced, then choose a name: the message says that it could not be saved because the result is not there any more, and no file is written. Without the folder, Save as works as before.

**23. No memory while a picture is prepared ended the program** (low; `b3703df`)

Fill the memory of the PC with another program until about 1 GB is left (page file off), set the size to Auto (training buckets), queue a 100-megapixel picture and a small one, click Upscale. The large one fails with a memory reason, the small one is made, the program stays open.

**24. Pictures still being written at a Cancel were missing in the training report** (low; `bccd1ff`)

With the training report on, upscale several large pictures and press Cancel in the moment a row says it is saving. When the file is there, _sr-upscale-report.csv in the output folder has exactly one line for it.

**25. The black-and-white measure was made twice, the second time by the window** (low; `505c0be`)

With Restore colors on Auto open a 100-megapixel colour photo and a black-and-white scan. The scan must still be recognised as black and white (same hints and the same offer to colorize as before), and panning during the preparation must not stop for a third of a second.

**26. Dropping a result onto a window with a video kept the video open** (low; `6666ac0`)

Open a video, then drop a PNG made by SR Upscale on the window so that its settings are restored. Delete the video's folder in Explorer: it works while SR Upscale is open. With a stopped video job in the queue: its row stays and shows its size.

**27. A result finished while the window closes is listed in the training report** (low; `4ace6f8`)

Auto (training buckets) with the report on: close the window while a row says it is saving. When the file is there, the report has exactly one line for it.

**28. A finished 4x result is done again after a look at 16x** (low; `a897b07`)

Automatic saving off, upscale at 4x, choose 16x, go back to 4x: the row says 'Done, not saved' again, not 'Waiting'.

**29. Starting again while the closed window still writes no longer waits 10 seconds** (low; `b922993`)

Close the window while a large result is being written and start the program again at once: a window comes after 5 seconds at most.

**30. Batch: the next picture's tiles are computed while a result is blended and written** (medium; `e390650`)

On Windows with an NVIDIA card: put 20 photos of about 1000x1000 in a folder. Run 'srupscale-cli upscale <folder> --out-dir <empty folder> --scale 2 ...' with a build of main and with one of this branch, three times each, alternating, once with Flash and once with the 4B model at x4. Compare 'total' in the last line and compare the files with 'fc /b': they must be identical. Press Ctrl+C in the middle once: the picture whose tiles are done must be saved, the next one is reported as stopped. Keep the commit only if the total is clearly shorter.

**31. The PC stays awake during a batch or a video from the command line** (medium; `a67cedf`)

On Windows: start a batch of several pictures or a video, and during the run open an elevated console and run 'powercfg /requests'. srupscale-cli.exe must be listed under SYSTEM, and be gone after the command ends. Optional: set the sleep time to 1 minute, start a run of several minutes, do not touch the PC; it must not go to sleep before the run ends.

Also in this PR, without a step of its own: `2b31023` (a color estimate that fails is not retried without end) and `7de3efc` (a video that stays in the queue closes its files when a result is dropped on the window). No easy way to trigger the first is known; report it as not tested. For the second, repeat the test about dropping a result with a stopped video job in the queue.

## If a test fails

1. Try the same step on main, to see whether the fix broke it or only does not help.
2. Fix it in a small commit, or take it out with `git revert <commit>`.
3. Some commits build on others. Revert the later one first:

| Revert first | Before |
|---|---|
| `b922993`, `4ace6f8` | `18b7a33` (closing while a result is written) |
| `4ace6f8` | `bccd1ff` (training report after a Cancel) |
| `a897b07` | `b8e7216` (results no longer in memory) |
| `7de3efc` | `845210c` (only the video shown stays open) |

Two fixes were always conditional:

- **Portrait photos (`6c7f64b`):** revert it if it is not measurably faster.
- **Batch overlap (`e390650`):** it must give identical files and a shorter total time. If not, revert it.

Known and accepted: closing during a write keeps a hidden process for up to 60 seconds, and a second start in that time can wait up to 5 seconds.

## The docs commit

`faf8a2a` (`COLORIZE.md`, `RESTORE.md`) names version 0.6.0 and must not reach main before that release. The newest release is 0.5.0. If 0.6.0 is not about to be tagged, move this commit to a branch and draft PR of its own, revert it here, and merge the rest.

## Shipping

1. Fetch first: the branch may have moved. Another session has already pushed to it.
2. Push to `claude/hopeful-davinci-8jolt3`. Do not force-push.
3. Delete this file (`build-docs/HANDOFF-pr48.md`) from the branch, so that it does not reach main.
4. Tick the tests that passed in the PR's description and note the PC's CPU and GPU.
5. Wait for green checks on the last commit, mark the PR ready, and merge it with a merge commit, as the repository does.
6. Check that main's own runs are green.

## After the merge: a decision for the user

Two merged improvements for rented machines (a faster model check, an earlier error when a model cannot be downloaded) reach nobody until a new worker image is published. That takes:

1. A new version in `CMakeLists.txt` if the image tagged 0.6.0 exists already: the workflow refuses to overwrite a version.
2. A manual run of the Worker workflow on main with "publish". It can take hours.
3. The new digest in `kWorkerImage`, in `src/app/RemotePlan.h`.

Ask the user before doing this: it publishes an image. The rented run after it costs money and needs its own OK.

## Final report

Tell the user, in plain English: which tests passed, failed or were not run and why; what was fixed or taken out; the measured times with the CPU and GPU named; where everything is now, with PR links; and what still needs them. Then remove the test worktrees and any test settings.
