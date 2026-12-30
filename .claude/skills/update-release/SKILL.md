---
name: update-release
description: Updates the RELEASE folder on the PC to a new build, with a backup of the old program files and the user's settings, models and downloaded extras kept.
disable-model-invocation: true
argument-hint: "[branch or commit, default main]"
---

# Update RELEASE

Works on the Windows PC that has the checkout and its `RELEASE` folder. From a cloud session, reach that PC first; there is nothing to
update in the cloud. What to build: $ARGUMENTS (nothing given: `main`).

## Never

- Delete, move or rename `RELEASE\SRUpscale.ini`, `RELEASE\models` or anything in `RELEASE\res\signals`, `styles`, `color`, `skin`,
  `faces`, `selection`, `adapters` or `colorize`: they hold the user's settings and downloads. The build scripts leave them alone; keep it that way. No
  `robocopy /MIR` or `/PURGE` of your own into `RELEASE`, and no emptying it first.
- End an SR Upscale that you did not start. If one runs from this folder, ask the user to close it: it may hold unsaved results or a
  rented machine.
- Start an upscale, a preview or a speed test without asking: they use the GPU. Building does not.
- Build changes that are not on `main` unless the user named them.

## Steps

In the root of the checkout. Stop at the first step that fails.

1. **Look.** If `git status --short` shows work of the user's that a checkout would touch, ask first.
2. **Back up** the program files and settings, and note the user's files. Keep the folder it prints:

   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File .claude\skills\update-release\backup.ps1
   ```

   It stops when SR Upscale runs from `RELEASE`. `models` is not copied: it is large, and an update does not write to it. Backups are in
   `work\release-backups`, which git ignores and which is outside `RELEASE`, so they never get into the release archive.
3. **Get the source** that was asked for (for `main`: `git switch main`, `git pull --ff-only`), and note the commit.
4. **Build**, in this order, each in the background, since the first can take over ten minutes. The first needs the CUDA Toolkit, the second
   Visual Studio 2026:

   ```
   .\build.cmd release
   .\src\app\build-app.cmd Release
   ```

   The selection model (62 MB, for Fill) is in neither. When `RELEASE\res\selection\selection-1.safetensors` is missing, run
   `cmake\fetch-selection.ps1` before the first, or tell the user that Fill will offer the download.

   When the first succeeds and the second fails, `RELEASE` holds a new engine with the old app: fix that or go back (below).
5. **Check** with the folder of step 2:

   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File .claude\skills\update-release\check.ps1 <backup folder>
   ```

   It must report 0 files missing or changed, and the app's version must be that of `src\app\Version.h`. A program file that did not change
   may keep its old date.
6. **Report** the commit and version, where the backup is and what the check said, and plainly that the program was built but not started,
   unless the user agreed to a start. Old backups are the user's to delete.

## Going back

With SR Upscale closed: `robocopy <backup folder> RELEASE /E`. It puts the old program files and settings back and deletes nothing, so files that
only the new version has stay.
