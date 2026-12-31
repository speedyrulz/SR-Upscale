// Output as a copy of the folder tree (Settings > Output, "Copy of the folder tree"): a folder such as D:\Sets\pick is
// upscaled into D:\Sets\pick_upscaled (or <chosen folder>\pick_upscaled), with its subfolders, each result named
// <stem><ext> like its source and each source's sidecar files (captions and the like) copied beside it. A result that
// is already there means the picture is done, so a stopped run carries on where it was. Plain C++ with no WinRT
// dependency, so it can be tested on its own.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Queue.h"
#include "Settings.h"

namespace srup_app
{
    // ---- paths -----------------------------------------------------------------------------------------------

    // The folder whose tree a source belongs to: the folder that was scanned, or for a file added on its own, the
    // folder it is in.
    std::wstring SourceRootOf(QueueItem const& item);

    // The copy of a source root: "<where>\<root name>_<suffix>", where is Settings::treeCopyFolder, or the root's own
    // parent folder when that is empty. Empty when the root has no name of its own (a drive root such as D:\), or is
    // a network share's root (\\nas\photos) and would be copied beside itself.
    std::wstring TreeCopyRootFor(std::wstring const& sourceRoot, Settings const& settings);

    // "<copy root>\<subfolders below the root>\<source stem><extension of the output format>": never numbered, so that
    // the name matches the sidecars. Empty when the copy root is.
    std::wstring TreeCopyTarget(QueueItem const& item, Settings const& settings);

    // Whether a file beside `source` has the name of `result`, whatever its extension: added to the queue later, that one's own result would be `result`.
    bool StemInFolderOf(std::wstring const& source, std::wstring const& result);

    enum class TreeCopyProblem
    {
        None,
        NoFolderName, // the source root is the root of a drive or a share: its copy would have no name or no place
        Same,         // the copy root is the source root
        Inside,       // the copy root lies inside the source root
        Contains,     // the source root lies inside the copy root
    };

    // How a copy root stands to a source root; both are made absolute and compared without case.
    TreeCopyProblem RelationOf(std::wstring const& copyRoot, std::wstring const& sourceRoot);

    struct TreeCopyRefusal
    {
        TreeCopyProblem problem = TreeCopyProblem::None;
        std::wstring sourceRoot; // whose copy is refused
        std::wstring copyRoot;   // where that copy would go
        std::wstring otherRoot;  // the source root it collides with (often sourceRoot itself)
    };

    // Nothing may be written inside any source tree of a run: the copy of every root is checked against every root.
    // The first problem found, in the order of `sourceRoots`; problem None when there is none.
    TreeCopyRefusal CheckTreeCopy(std::vector<std::wstring> const& sourceRoots, Settings const& settings);

    // ---- folders and sidecars ------------------------------------------------------------------------------------

    // Trainer caches (.npz latents, .safetensors text-encoder outputs) describe the source's pixels and never travel
    // with a result.
    bool IsTrainerCache(std::wstring_view fileName);

    // The sidecars of an image among the file names of its folder: every other file with the same stem (compared
    // without case) that is not an image the app reads (`extensions`) and not a trainer cache. The rule of the
    // owner's k2prep tool. In the order of `names`.
    std::vector<std::wstring> SidecarNames(std::wstring_view imageName, std::vector<std::wstring> const& names,
                                           ExtensionSet const& extensions);

    // The file names in a folder (files only, no subfolders); empty when it does not exist or cannot be read.
    std::vector<std::wstring> ListFileNames(std::wstring const& dir);

    // The files of folders, each folder read once, looked up without case: one listing per folder serves the tens of
    // thousands of pictures in it.
    class FolderFiles
    {
    public:
        using Lister = std::function<std::vector<std::wstring>(std::wstring const& dir)>;
        explicit FolderFiles(ExtensionSet extensions = {}, Lister lister = {});

        bool Contains(std::wstring const& dir, std::wstring_view name);
        // The sidecars of an image file, as full paths (SidecarNames on its folder's listing).
        std::vector<std::wstring> SidecarsOf(std::wstring const& imagePath);
        // A file was added (a result or a sidecar written): later lookups see it without reading the folder again.
        void Add(std::wstring const& dir, std::wstring const& name);
        size_t FoldersRead() const { return m_reads; }

    private:
        struct Folder
        {
            std::unordered_set<std::wstring> lower;                               // every name, lower case
            std::unordered_map<std::wstring, std::vector<std::wstring>> sidecars; // lower stem -> sidecar names
        };
        Folder& Get(std::wstring const& dir);
        ExtensionSet m_extensions;
        Lister m_lister;
        std::unordered_map<std::wstring, Folder> m_folders; // key: lower-case folder path
        size_t m_reads = 0;
    };

    // ---- a run ---------------------------------------------------------------------------------------------------

    enum class TreeCopyAction
    {
        Run,       // to be upscaled
        Done,      // its result is already there: not upscaled again, not overwritten, not numbered
        Collision, // an earlier file of the queue gets the same result name: not upscaled
    };

    struct TreeCopyStep
    {
        uint64_t id = 0;
        TreeCopyAction action = TreeCopyAction::Run;
        std::wstring target;                       // the result's path
        std::wstring firstSource;                  // Collision: the file that has the name
        std::vector<std::wstring> missingSidecars; // Done: source sidecars not yet in the copy (full paths)
    };

    // Decides each file of a run at its start. `queue` is every item in queue order: the first file that claims a
    // result name has it, whether or not it is part of this run; `run` are the ids of the run. Items that are only
    // viewed or pasted are left out (a pasted picture lies in no tree), and so are videos (OutputPathFor
    // names theirs). `sources` lists the source folders (for sidecars), `targets` the folders of the copy (for results
    // already there).
    std::vector<TreeCopyStep> PlanTreeCopy(std::vector<QueueItem> const& queue, std::vector<uint64_t> const& run,
                                           Settings const& settings, FolderFiles& sources, FolderFiles& targets,
                                           std::set<uint64_t> const& again = {}); // of the run: upscaled also when the result is there

    struct SidecarCopy
    {
        int copied = 0;
        int existed = 0;                                        // already in the copy: kept as it is
        std::vector<std::wstring> vanished;                     // source names no longer there
        std::vector<std::pair<std::wstring, uint32_t>> failed;  // source name, Windows error code
        bool Ok() const { return vanished.empty() && failed.empty(); }
    };

    // Copies each sidecar into targetDir under its own name with CopyFileW: a real copy (a hard-linked source does
    // not make a link), never over an existing file.
    SidecarCopy CopySidecars(std::vector<std::wstring> const& sources, std::wstring const& targetDir);
}
