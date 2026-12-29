---
name: ui-probe
description: Drives the SR Upscale app on a GitHub Windows runner, without a GPU, and brings back before and after screenshots. Use to check a change to the window, the Settings dialog, messages, keys or themes (src/app XAML, MainWindow.*, SettingsDialog, Strings) before a merge, or when asked how the app looks.
---

# UI probe

The app of `main` (before) and of the branch (after) are built on a `windows-2025` runner. A stand-in engine replaces everything that
needs a GPU, "Rented GPU" is simulated, and a script drives the window by keyboard and mouse. You get screenshots, a log and what was
announced to screen readers.

It is for the runner only. `probe.py` writes over the app's settings, deletes the saved vast.ai key and ends every running SR Upscale,
so it refuses to start anywhere else. Do not take that check out.

## Run it

1. On the pull request's branch, never on `main`:

   ```
   mkdir -p .github/ui-probe
   cp .claude/skills/ui-probe/files/* .github/ui-probe/
   mv .github/ui-probe/ui-probe.yml .github/workflows/ui-probe.yml
   ```

2. Write scenes for the change in `.github/ui-probe/scenes.py`; delete those that do not matter. `App` in `probe.py` has the helpers:
   `shot`, `click`, `click_name`, `key`, `find`, `text`, `tip`, `rows`, `focus`, `size`, `quit`, `dump`. Controls are found by
   AutomationId, which is the `x:Name` in the XAML; `dump()` lists them. Settings are lines of `SRUpscale.ini` (`src/app/Settings.cpp`).
   `STANDIN_MS` is the time a tile takes. About fifteen more scenes (downloads, unsaved results, video, rental faults):
   `git show 6f77fca:.github/ui-probe/scenes.py`.
3. Commit as `TEMPORARY: UI probe` and push. The push starts the workflow "UI probe"; each later push runs it again. To run some scenes
   only, add their names after `probe-out` in the workflow's last command.
4. When the run ends (about 16 minutes when neither engine nor app is cached), download the artifacts `ui-probe-before` and `ui-probe-after` into a new folder outside the repository
   (`gh api repos/<owner>/<repo>/actions/runs/<run id>/artifacts`, then each one's `archive_download_url`).
   GitHub serves them from `*.blob.core.windows.net`, which the network settings of a cloud session may refuse. The job's log
   (`gh api repos/<owner>/<repo>/actions/jobs/<job id>/logs`) still has all of `log.txt`. For the pictures, ask the user to allow the
   host or to open them on the run's page, and do not describe a screenshot that you have not seen.
5. Read `log.txt` first: a scene that broke says `FAILED` and leaves `fail-<scene>.png`, and the job is red. `spoken.txt` has the
   announcements. Then look at the screenshots of both and compare them.
6. Before the merge, remove both in a commit of their own and check that nothing is left:

   ```
   git rm -r .github/ui-probe .github/workflows/ui-probe.yml
   git diff --stat origin/main -- .github
   ```

A fix to the probe itself belongs in `.claude/skills/ui-probe/files/`, so that the next one has it.

## What it does not show

- Real upscaling, picture quality, speed and GPU memory: results are a pattern.
- Steps that call the engine in a way `standin.cpp` does not answer, such as coloring strokes and drawing over a photo (`srup_engine_*` calls
  that came with #52). They reach the real engine with a made-up handle: add them to `standin.cpp` before a scene uses them.
- Real video files: the clips are of the app's own test backend.
- vast.ai, SSH and a real worker.
- "Before" is the app of `main` with the branch's engine, so it does not show the effect of an engine change.
- Other screen sizes, scalings and languages than the runner's.

Say in the report which of these the change touches, as not tested. The pull request's Tests, App and Engine checks are still needed.
