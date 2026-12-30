// The selection model: the network that finds the object at a point of a photo, for Fill (Touch-up). One file of 62 MB in
// the application's own selection\ folder. It comes with the release; a later version, or a missing one, is a download from the project's
// page (ModelPage.h). Here is what its file says of itself; the engine runs it (srup.h, srup_selection_model_load).
// The sky model (srup.h, srup_sky_find) lies beside it, a file of the same kind of 2 MB. It is a help, not a need: without it Fill works too.
// Plain C++ with no WinRT dependency.
#pragma once

#include <string>

namespace srup_app
{
    struct SelectionFile
    {
        std::string id;          // "selection-1"
        std::string name;        // "Selection model" (UTF-8)
        std::string description; // may be empty
    };

    // Whether the file is a selection model this version can run, from its header and its length only, and what it says of itself. `newer`: it
    // is one, but needs a newer version.
    bool IdentifySelectionModel(std::wstring const& path, SelectionFile& f, bool* newer = nullptr);

    // The path of the newest version (LaterVersion) among the *.safetensors files of `folder` that this version can run; ""
    // when there is none.
    std::wstring FindSelectionModel(std::wstring const& folder);

    // The same for the sky model. The two are told apart by what their files say, not by their names, and neither is ever taken for the other.
    std::wstring FindSkyModel(std::wstring const& folder);
}
