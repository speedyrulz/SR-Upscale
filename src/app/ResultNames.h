#pragma once
// The file names of results: shared by the application (Queue.cpp, Settings.cpp) and srupscale-cli's batch mode, so
// that both name and recognise results alike. Plain C++ and Win32 (no WinRT); also for the command-line program on Linux.
#include <string>
#include <string_view>
#include <vector>

namespace srup_app
{
    // Lower case, as Windows compares file names (invariant locale).
    std::wstring LowerInvariant(std::wstring_view s);

    // The suffix as a file name part: characters Windows refuses in a name removed, leading '_' and spaces and trailing
    // spaces and dots trimmed; "upscaled" when nothing is left.
    std::wstring CleanSuffix(std::wstring_view suffix);

    // What the name of an Ultra upscale has after the suffix: "photo_upscaled_ultra.png", "photo_upscaled_ultra_2.png".
    inline constexpr wchar_t kUltraName[] = L"_ultra";

    // A file name (with or without folder) whose stem ends in "_<suffix>" or "_<suffix>_<n>", or in these with kUltraName before the number, ignoring case:
    // the name of an earlier result. An empty suffix matches nothing.
    bool IsEarlierResultName(std::wstring_view fileName, std::wstring_view suffix);

    // In a folder holding `names` (its subfolders), whether the subfolder `name` is a tree copy of one beside it:
    // "<X>_<suffix>" while "<X>" is there too. Such a folder is not scanned as a source.
    bool IsTreeCopyBeside(std::wstring_view name, std::vector<std::wstring> const& names, std::wstring_view suffix);

    // The result's name without number and extension, for the source `path` (a file name, with or without folder):
    // "<stem>_<suffix>". A source named like a result ("<X>_<suffix>" or "<X>_<suffix>_<n>", upscaled again) gives
    // "<X>_<suffix>", so that its numbering continues instead of a second suffix being added.
    std::wstring ResultStem(std::wstring_view path, std::wstring_view suffix);

    // `stem`, then "_<n>" when n > 1, then `extension` (".png").
    std::wstring NumberedResultName(std::wstring_view stem, int n, std::wstring_view extension);
}
