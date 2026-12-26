#include "ModelCatalog.h"

#include <windows.h>

#include <algorithm>
#include <cwctype>
#include <filesystem>

namespace fs = std::filesystem;

namespace srup_app
{
    namespace
    {
        bool IsWeightsFile(fs::path const& p)
        {
            auto const ext = p.extension().wstring();
            return _wcsicmp(ext.c_str(), L".safetensors") == 0 || _wcsicmp(ext.c_str(), L".sft") == 0;
        }

        // Weight files below `folder`, in a stable order (folders by name, then files by name), at most `depth` levels
        // deep. Unreadable folders are skipped silently.
        void CollectFiles(fs::path const& folder, int depth, std::vector<fs::path>& out)
        {
            std::error_code ec;
            std::vector<fs::path> files, folders;
            for (fs::directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec))
            {
                std::error_code e2;
                if (it->is_directory(e2)) folders.push_back(it->path());
                else if (it->is_regular_file(e2) && IsWeightsFile(it->path())) files.push_back(it->path());
            }
            auto byName = [](fs::path const& a, fs::path const& b) { return _wcsicmp(a.filename().c_str(), b.filename().c_str()) < 0; };
            std::sort(files.begin(), files.end(), byName);
            std::sort(folders.begin(), folders.end(), byName);
            out.insert(out.end(), files.begin(), files.end());
            if (depth > 0)
                for (auto const& f : folders)
                {
                    auto const name = f.filename().wstring();
                    if (!name.empty() && name[0] == L'.') continue; // ".cache" and the like
                    CollectFiles(f, depth - 1, out);
                }
        }

        // A VAE file goes to `vae`, or to `tiny` when it is TAEF1, each only while still empty.
        void Take(ModelFile& vae, ModelFile& tiny, fs::path const& f, srup_file_info const& info)
        {
            ModelFile& slot = info.vae_layout == SRUP_VAE_TAEF1 ? tiny : vae;
            if (slot.path.empty()) slot = {f.wstring(), info};
        }

        // The VAE below `folder` (TAEF1 too, if there is one): true when the VAE was found.
        bool FindVae(EngineApi const& api, IdentifyCache& cache, fs::path const& folder, int depth, ModelFile& out, ModelFile& tiny)
        {
            std::vector<fs::path> files;
            CollectFiles(folder, depth, files);
            for (auto const& f : files)
            {
                srup_file_info info{};
                if (cache.Identify(api, f.wstring(), info) && info.kind == SRUP_FILE_VAE) Take(out, tiny, f, info);
                if (!out.path.empty() && !tiny.path.empty()) break;
            }
            return !out.path.empty();
        }

        // A subfolder of `parent` named "vae" in any letter case (SwarmUI writes "VAE").
        fs::path VaeSubfolder(fs::path const& parent)
        {
            std::error_code ec;
            for (fs::directory_iterator it(parent, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec))
            {
                std::error_code e2;
                if (it->is_directory(e2) && _wcsicmp(it->path().filename().c_str(), L"vae") == 0) return it->path();
            }
            return {};
        }
    }

    bool IdentifyCache::Identify(EngineApi const& api, std::wstring const& path, srup_file_info& out)
    {
        WIN32_FILE_ATTRIBUTE_DATA attr{};
        if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attr)) return false;
        uint64_t const bytes = (uint64_t(attr.nFileSizeHigh) << 32) | attr.nFileSizeLow;
        uint64_t const written = (uint64_t(attr.ftLastWriteTime.dwHighDateTime) << 32) | attr.ftLastWriteTime.dwLowDateTime;
        {
            std::lock_guard lock(m_mutex);
            if (auto it = m_entries.find(path); it != m_entries.end() && it->second.bytes == bytes && it->second.written == written)
            {
                out = it->second.info;
                return true;
            }
        }
        srup_file_info info{};
        api.srup_file_info_init(&info);
        if (api.srup_identify_file(path.c_str(), &info) != SRUP_OK) return false;
        std::lock_guard lock(m_mutex);
        m_entries[path] = {bytes, written, info};
        out = info;
        return true;
    }

    ModelCatalog ScanModels(EngineApi const& api, IdentifyCache& cache, std::wstring const& modelsFolder, std::wstring const& vaeFolder,
                            bool vaeFolderManual)
    {
        ModelCatalog c;
        c.modelsFolder = modelsFolder;
        std::error_code ec;
        fs::path const folder(modelsFolder);
        if (!fs::is_directory(folder, ec))
        {
            c.folderMissing = true;
        }
        else
        {
            std::vector<fs::path> files;
            CollectFiles(folder, 4, files);
            for (auto const& f : files)
            {
                srup_file_info info{};
                if (!cache.Identify(api, f.wstring(), info)) continue;
                if (info.kind == SRUP_FILE_TRANSFORMER) c.transformers.push_back({f.wstring(), info});
                else if (info.kind == SRUP_FILE_VAE && !vaeFolderManual) Take(c.vae, c.tinyVae, f, info);
            }
        }

        if (vaeFolderManual)
        {
            if (!vaeFolder.empty() && FindVae(api, cache, vaeFolder, 2, c.vae, c.tinyVae)) c.vaeFolder = vaeFolder;
            return c;
        }
        if (!c.vae.path.empty())
        {
            c.vaeFolder = fs::path(c.vae.path).parent_path().wstring();
            return c;
        }
        if (!vaeFolder.empty() && FindVae(api, cache, vaeFolder, 2, c.vae, c.tinyVae))
        {
            c.vaeFolder = vaeFolder;
            return c;
        }
        // ComfyUI: models\diffusion_models\<subfolder> beside models\vae. Climb from the models folder itself.
        fs::path at = folder;
        for (int up = 0; up <= 3 && !at.empty(); ++up)
        {
            fs::path const vae = VaeSubfolder(at);
            if (!vae.empty() && FindVae(api, cache, vae, 2, c.vae, c.tinyVae))
            {
                c.vaeFolder = vae.wstring();
                return c;
            }
            fs::path const parent = at.parent_path();
            if (parent == at) break;
            at = parent;
        }
        return c;
    }

    std::wstring FormatBytes(uint64_t bytes)
    {
        wchar_t buf[32];
        if (bytes >= 1'000'000'000ull) swprintf_s(buf, L"%.1f GB", bytes / 1e9);
        else swprintf_s(buf, L"%.0f MB", bytes / 1e6);
        return buf;
    }

    std::wstring DescribeModel(srup_file_info const& info)
    {
        std::wstring s = info.precision == SRUP_PRECISION_INT8_CONVROT ? L"INT8" : L"BF16";
        // The model's size first, as the names of signals and styles have it: "(4B)", "(2B)". Flash is the lighter one (app
        // label "Flash", owner 2026-12-20).
        if (info.variant == SRUP_VARIANT_FLASH) s = L"Flash (2B), " + s;
        else s = L"4B, " + s + (info.generation == SRUP_GEN_A ? L", art0123 repack" : L", official");
        s += L", " + FormatBytes(info.file_bytes);
        return s;
    }

    bool SupportsScale(srup_file_info const& info, int32_t scale)
    {
        uint32_t const bit = scale == 1 ? SRUP_SCALE_X1 : scale == 2 ? SRUP_SCALE_X2 : scale == 4 ? SRUP_SCALE_X4 : 0;
        return (info.scales & bit) != 0;
    }
}
