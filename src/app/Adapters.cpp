#include "Adapters.h"

#include <windows.h>

#include <algorithm>

#include "Restore.h"

namespace srup_app
{
    namespace
    {
        // The number after the last hyphen: 10 of "tone-10"; 0 without one.
        uint64_t VersionNumber(std::string_view id)
        {
            size_t const hyphen = id.rfind('-');
            uint64_t n = 0;
            if (hyphen != std::string_view::npos)
                for (size_t i = hyphen + 1; i < id.size() && id[i] >= '0' && id[i] <= '9' && n < 1'000'000'000'000'000ull; ++i) n = n * 10 + uint64_t(id[i] - '0');
            return n;
        }
    }

    bool LaterVersion(std::string_view a, std::string_view b)
    {
        uint64_t const va = VersionNumber(a), vb = VersionNumber(b);
        return va != vb ? va > vb : a > b;
    }

    size_t Adapters::Scan(EngineApi const& api, std::wstring const& folder)
    {
        std::vector<std::wstring> names;
        WIN32_FIND_DATAW fd{};
        HANDLE h = FindFirstFileW((folder + L"*.safetensors").c_str(), &fd);
        if (h != INVALID_HANDLE_VALUE)
        {
            do
            {
                if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) names.push_back(fd.cFileName);
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
        std::sort(names.begin(), names.end(), [](std::wstring const& a, std::wstring const& b) {
            return CompareStringOrdinal(a.c_str(), int(a.size()), b.c_str(), int(b.size()), TRUE) == CSTR_LESS_THAN;
        });
        for (auto const& n : names)
        {
            Entry e;
            e.path = folder + n;
            api.srup_adapter_info_init(&e.info);
            // A file of another kind, a damaged one, or one a newer version is needed for: not listed.
            if (api.srup_adapter_identify(e.path.c_str(), &e.info) == SRUP_OK && !Find(e.info.id)) m_entries.push_back(std::move(e));
        }
        return m_entries.size();
    }

    Adapters::Entry const* Adapters::Find(std::string const& id) const
    {
        for (auto const& e : m_entries)
            if (id == e.info.id) return &e;
        return nullptr;
    }

    Adapters::Entry const* Adapters::LatestTone() const
    {
        Entry const* latest = nullptr;
        for (auto const& e : m_entries)
            if (e.info.kind == SRUP_ADAPTER_TONE && (!latest || LaterVersion(e.info.id, latest->info.id))) latest = &e;
        return latest;
    }

    std::string Adapters::Sha256(std::wstring const& path)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        auto it = m_sha256.find(path);
        if (it == m_sha256.end()) it = m_sha256.emplace(path, Sha256OfFile(path)).first;
        return it->second;
    }
}
