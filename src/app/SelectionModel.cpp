#include "SelectionModel.h"

#include <windows.h>

#include <filesystem>

#include "Adapters.h"
#include "Colorize.h"

namespace srup_app
{
    namespace
    {
        bool Identify(std::wstring const& path, char const* kind, SelectionFile& f, bool* newer)
        {
            if (SafetensorsMetadata(path, "srup.kind") != kind) return false;
            if (SafetensorsMetadata(path, "srup.format") != "1")
            {
                if (newer) *newer = true;
                return false;
            }
            if (!SafetensorsComplete(path)) return false;
            f.id = SafetensorsMetadata(path, "id");
            f.name = SafetensorsMetadata(path, "name");
            f.description = SafetensorsMetadata(path, "description");
            return true;
        }

        std::wstring Newest(std::wstring const& folder, char const* kind)
        {
            std::wstring found;
            std::string newest;
            std::filesystem::path const in(folder);
            WIN32_FIND_DATAW fd{};
            HANDLE h = FindFirstFileW((in / L"*.safetensors").c_str(), &fd);
            if (h == INVALID_HANDLE_VALUE) return found;
            do
            {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                std::wstring const path = (in / fd.cFileName).wstring();
                SelectionFile f;
                if (!Identify(path, kind, f, nullptr) || (!found.empty() && !LaterVersion(f.id, newest))) continue;
                found = path;
                newest = f.id;
            } while (FindNextFileW(h, &fd));
            FindClose(h);
            return found;
        }
    }

    bool IdentifySelectionModel(std::wstring const& path, SelectionFile& f, bool* newer) { return Identify(path, "selection", f, newer); }
    std::wstring FindSelectionModel(std::wstring const& folder) { return Newest(folder, "selection"); }
    std::wstring FindSkyModel(std::wstring const& folder) { return Newest(folder, "sky"); }
}
