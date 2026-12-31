// The file queue and its rules (UI design, sections 4 and 6): what a drop or an Open adds, which files of a folder are
// earlier results and skipped, and where a result is written. Plain C++ with no WinRT dependency, so it can be tested.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "ResultNames.h"
#include "Settings.h"
#include "VideoOptions.h"

namespace srup_app
{
    enum class ItemState
    {
        Waiting,   // not started
        Decoding,  // being read from disk
        Decoded,   // read, waiting for the GPU
        Running,   // tiles in progress (tileDone of tileCount)
        Saving,    // result being written
        Saved,     // result on disk (outputPath)
        Finished,  // upscaled, not saved (saving automatically is off): Save as writes it
        Failed,    // error holds the reason; the queue goes on
        Cancelled, // stopped by Cancel; finished tiles are kept for the next run
        Skipped,   // Auto (training buckets): too small for the minimum tier; error holds the reason
        Paused,    // a video job paused (in memory) or unfinished on disk (video.jobFile): Continue goes on from there
    };

    enum class ItemKind
    {
        Picture,
        Video, // shown in the player (MainWindow.Player.cpp), made by a video job (MainWindow.Video.cpp)
    };

    // What the queue knows of a video item (video plan, work package A1).
    struct VideoItem
    {
        VideoMode mode = VideoMode::FullHd; // the job's mode; follows the options pane until the job exists
        bool probed = false;      // the source has been read (Probe): the sizes below are known
        int32_t outWidth = 0;     // the output size of `mode`
        int32_t outHeight = 0;
        double frameRate = 0;
        int64_t framesDone = 0;
        int64_t framesTotal = 0;
        double framesPerSecond = 0; // measured while running; before a run, the estimate (0: none)
        std::wstring jobFile;     // the job's file once it exists (a job that was started)
        std::string modelFingerprint; // the transformer the job was started with (empty: none, or no job yet)
        std::string modelHeadline;    // and how the job file names it (MainWindow::VideoModelName)
        int32_t jobCreativity = -1;   // the Creativity the job was started with (-1: no job, or not known)
        std::string jobVaePrecision;  // and the VAE's precision, "fp16" or "bf16" (empty: no job, or not known)
        bool jobOwnTones = false;     // it was begun before the tiles got the frame's broad brightness, and so are its stills made
        // No job yet: the encoder settings cannot write `mode`'s size (VideoSizeCheck), so the video is not started;
        // the reason (UTF-16, the video module's message) is shown in the pane.
        bool sizeRefused = false;
        std::wstring sizeRefusal;
        std::wstring planRefusal; // `mode` cannot make this video at all (outWidth 0): the module's reason
        // A job's encoding as it was made (spec.encode, and the module's line when it was changed for the size).
        bool jobEncodeKnown = false;
        ResolvedVideo jobEncode;
        std::wstring jobEncodingNote;
        // Finished as an MP4 made in more than one session (a fragmented MP4) and not rewritten since: the row offers
        // the rewrite as a standard MP4 (OffersRewrite). Known only for a job finished while the row is in the queue.
        bool endedFragmented = false;
        bool rewriting = false; // its output is being rewritten now
        bool interrupted = false; // resumed at least once: an MP4 output ends fragmented
    };

    struct QueueItem
    {
        uint64_t id = 0;
        ItemKind kind = ItemKind::Picture;
        std::wstring path;        // full path of the source image
        std::wstring root;        // folder that was scanned, empty for files added one by one
        std::wstring relativeDir; // folder of the file below root ("" at the top or for single files)
        ItemState state = ItemState::Waiting;
        int32_t tileDone = 0;
        int32_t tileCount = 0;
        std::wstring error;
        std::wstring outputPath;
        std::optional<OutputSettings> resultOutput; // the size its file was saved with, when that is known
        std::wstring resultKey;  // the job settings the finished result was made with (MainWindow::JobKey)
        bool viewOnly = false;
        bool doneEarlier = false; // copy of the folder tree: its result was already there at the start of the run (TreeCopy.h)
        std::wstring detail;     // Auto (training buckets): the bucket and the recipe of the saved result
        VideoItem video;         // kind Video only
        bool pasted = false;     // a pasted picture: it has only a temporary folder of its own (SettingsForPasted)   // a dropped result whose original was not found: shown as it is, not upscaled (UI design 6.2)
    };

    // The row's "Rewrite as standard MP4": a finished video whose MP4 ended fragmented, not rewritten since, not being
    // rewritten now, and whose output is still there (`outputExists`, asked by the caller). Never for MKV.
    bool OffersRewrite(QueueItem const& item, bool outputExists);

    // Answers "does this file carry an SR Upscale record?" (section 6.1).
    using RecordProbe = std::function<bool(std::wstring const& path)>;

    // Lower-case extensions with the dot (".jpg"); Windows decides which types it can decode.
    using ExtensionSet = std::set<std::wstring>;
    bool HasImageExtension(std::wstring_view path, ExtensionSet const& extensions);
    // The extensions the video reader is meant for (src/video/Reader.h: HasVideoExtension), case ignored. Whether a
    // file is a video the reader can open is decided by reading it (VideoBackend::Probe).
    bool HasVideoExtension(std::wstring_view path);
    // A video job's output while it is being made: "<stem>.partial<ext>" (the video module's PartialPathFor).
    bool IsPartialVideoName(std::wstring_view path);
    // "*.mp4;*.mkv;..." for an Open dialog's filter.
    std::wstring VideoExtensionPattern();

    // What a drop, a paste or an Open of several items amounts to.
    struct AddPlan
    {
        std::vector<QueueItem> files;   // to be queued (id, state not yet set)
        std::vector<QueueItem> skipped; // earlier results, offered with "Include them"
        std::vector<std::wstring> notImages; // files Windows cannot decode, by extension
        std::vector<std::wstring> missing;   // paths that no longer exist or cannot be read
        std::vector<std::wstring> copies;    // subfolders "<X>_<suffix>" beside their "<X>": tree copies, not scanned
        bool hadFolder = false;
    };

    // Expands dropped or opened paths: folders are scanned recursively in natural (Explorer) order and their earlier
    // results skipped, tree copies beside their sources left out; files given together are skipped by the same rule;
    // a single file given alone is always queued (a single result is handled by its record, section 6.2). Videos (by
    // extension) are queued as kind Video; a video output still being made (IsPartialVideoName) is left out of a scan.
    // `cancelled` is polled during long scans.
    AddPlan PlanAdd(std::vector<std::wstring> const& paths, ExtensionSet const& extensions, std::wstring const& suffix,
                    RecordProbe const& hasRecord, std::function<bool()> const& cancelled = {});

    // Where the result of `item` goes: beside the source, or in the output folder with the scanned subfolders mirrored.
    // "<stem>_<suffix><ext>" (".png", ".jpg" or ".webp", from the output format), then "_2", "_3", ...: never an existing file (`exists`) or a name already given to another
    // file of this run (`reserved`, which receives the returned path). A source named like a result ("<X>_<suffix>" or
    // "<X>_<suffix>_<n>", upscaled again) continues that numbering: the next free "<X>_<suffix>_<n>", not a second suffix.
    // `extension` replaces the picture format's (".mp4" or ".mkv" for a video); `tail` comes before the number (kUltraName).
    std::wstring OutputPathFor(QueueItem const& item, Settings const& settings,
                               std::function<bool(std::wstring const&)> const& exists, std::set<std::wstring>& reserved,
                               std::wstring const& extension = {}, std::wstring const& tail = {});
    // For a pasted picture: into the output folder when one is set, else into `pictures`.
    Settings SettingsForPasted(Settings settings, std::wstring const& pictures);
    // `path`, or with "_2", "_3", ... behind its stem the first one that is free: as above, for a result that has a fixed name otherwise.
    std::wstring FreeResultName(std::wstring const& path, std::function<bool(std::wstring const&)> const& exists, std::set<std::wstring>& reserved);
    // The part every one of those paths begins with: the folder and "<stem>_<suffix>", without a number or an extension.
    std::wstring OutputStemFor(QueueItem const& item, Settings const& settings);

    // Whether Upscale takes this picture up by itself. `again`: its last result is not of the photo as it has been touched up since.
    bool WaitsForRun(QueueItem const& item, bool again);

    class Queue
    {
    public:
        std::vector<QueueItem> const& Items() const { return m_items; }
        std::vector<QueueItem> const& Skipped() const { return m_skipped; }
        QueueItem* Find(uint64_t id);

        // A drop or an Open: replaces the queue when nothing runs, appends during a run (section 4) and for the files
        // another start handed over (`append`). Videos whose job runs or is paused stay. Files already in the queue
        // are not added twice. Returns the ids added.
        std::vector<uint64_t> Add(AddPlan&& plan, bool append);
        // "Include them": the skipped files join the queue as waiting files.
        std::vector<uint64_t> IncludeSkipped();
        bool Remove(uint64_t id);
        void Clear();

        size_t CountIn(ItemState state) const;

    private:
        std::vector<uint64_t> Append(std::vector<QueueItem>&& files);
        std::vector<QueueItem> m_items;
        std::vector<QueueItem> m_skipped;
        uint64_t m_nextId = 1;
    };

    // The result format a file name asks for by its extension (.png; .jpg or .jpeg; .webp, any case); false for others.
    bool OutputFormatOfPath(std::wstring_view path, OutputFormat& format);

    // Case-insensitive comparison of two paths in the file system's sense.
    bool SamePath(std::wstring const& a, std::wstring const& b);
}
