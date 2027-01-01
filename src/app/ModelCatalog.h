// The checkpoints and the VAE the application can use (UI design 7): every .safetensors or .sft file of the models
// folder, scanned recursively and identified by the engine from its tensors, and the VAE found beside the models or in
// a ComfyUI-style "vae" folder up to three levels above. Plain C++ over the engine's pure queries; runs on a worker.
#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "EngineApi.h"

namespace srup_app
{
    // The models that have signals, and draw a finished picture once more (srup_job_create_finer): the 4B one and the 2B one.
    inline bool HasSignals(int32_t variant) { return variant == SRUP_VARIANT_4B || variant == SRUP_VARIANT_FLASH; }

    struct ModelFile
    {
        std::wstring path;
        srup_file_info info{};
    };

    // Identification results by path, size and date, so a large folder is read only once per session.
    class IdentifyCache
    {
    public:
        bool Identify(EngineApi const& api, std::wstring const& path, srup_file_info& out);

    private:
        struct Entry
        {
            uint64_t bytes = 0, written = 0;
            srup_file_info info{};
        };
        std::mutex m_mutex;
        std::map<std::wstring, Entry> m_entries;
    };

    struct ModelCatalog
    {
        std::wstring modelsFolder;
        bool folderMissing = false;          // the models folder does not exist (an unplugged drive, a typo)
        std::wstring createError;            // the application's own models folder is missing and could not be made: why
        std::vector<ModelFile> transformers; // in folder order
        ModelFile vae;                       // path empty: no VAE found
        std::wstring vaeFolder;              // the folder it was found in (to be remembered)
        ModelFile tinyVae;                   // TAEF1, the optional fast VAE, where the VAE is looked for; path empty: none
    };

    // Scans `modelsFolder` recursively. The VAE: in `vaeFolder` alone when it was chosen by hand; otherwise in the models
    // folder first, then in `vaeFolder` if one was settled earlier, then in a folder named "vae" (any case) beside the
    // models folder or up to three levels above it. Either known VAE file will do. TAEF1 is never taken for the VAE: it
    // is listed apart, from the folders searched for the VAE.
    ModelCatalog ScanModels(EngineApi const& api, IdentifyCache& cache, std::wstring const& modelsFolder, std::wstring const& vaeFolder,
                            bool vaeFolderManual);

    // "4B, INT8, official, 4.0 GB" or "Flash (2B), INT8, 2.1 GB": what the engine identified, for the model list.
    std::wstring DescribeModel(srup_file_info const& info);
    // "4.0 GB" (decimal units, as Explorer's sizes are read by most people; one decimal).
    std::wstring FormatBytes(uint64_t bytes);
    // Which scales (1, 2, 4) a checkpoint supports.
    bool SupportsScale(srup_file_info const& info, int32_t scale);
}
