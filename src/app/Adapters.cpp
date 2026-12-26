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

    size_t Adapters::Scan(EngineApi const& api, std::wstring const& folder, Folder holds)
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
            // A file of another kind, a damaged one, one of an earlier method in a build without those, or one a newer version is
            // needed for: not listed.
            if (api.srup_adapter_identify(e.path.c_str(), &e.info) != SRUP_OK) continue;
            bool const style = e.Paints() && !e.Signal();
            if (holds == Folder::Signals ? e.Signal() : holds == Folder::Styles ? style : !e.Signal() && !style) Add(std::move(e));
        }
        return m_entries.size();
    }

    void Adapters::Add(Entry e)
    {
        if (!Has(e.info.id, e.info.variant)) m_entries.push_back(std::move(e));
    }

    bool Adapters::Has(std::string_view id, int32_t variant) const
    {
        return std::any_of(m_entries.begin(), m_entries.end(), [&](Entry const& e) { return id == e.info.id && e.info.variant == variant; });
    }

    Adapters::Entry const* Adapters::Find(std::string const& id) const
    {
        Entry const* found = nullptr;
        for (auto const& e : m_entries)
            if (id == e.info.id && (!found || e.info.variant == m_variant)) found = &e;
        return found;
    }

    Adapters::Entry const* Adapters::Latest(srup_adapter_kind kind, bool signal) const
    {
        Entry const* latest = nullptr;
        for (auto const& e : m_entries)
        {
            if (e.info.kind != kind || e.Signal() != signal) continue;
            bool const runs = e.info.variant == m_variant, before = latest && latest->info.variant == m_variant;
            if (!latest || (runs == before ? LaterVersion(e.info.id, latest->info.id) : runs)) latest = &e;
        }
        return latest;
    }

    std::string Adapters::Sha256(std::wstring const& path)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        auto it = m_sha256.find(path);
        if (it == m_sha256.end()) it = m_sha256.emplace(path, Sha256OfFile(path)).first;
        return it->second;
    }

    char const* ModelMark(int32_t variant) { return variant == SRUP_VARIANT_FLASH ? " (2B)" : " (4B)"; }

    bool LookBefore(std::string const& nameA, std::string const& idA, std::string const& nameB, std::string const& idB)
    {
        auto const look = [](std::string const& name) { // without the number that ends it
            size_t n = name.size();
            while (n && name[n - 1] >= '0' && name[n - 1] <= '9') --n;
            while (n && name[n - 1] == ' ') --n;
            return n ? name.substr(0, n) : name;
        };
        int const order = _stricmp(look(nameA).c_str(), look(nameB).c_str());
        return order ? order < 0 : LaterVersion(idA, idB);
    }

    std::vector<ColorChoice> ColorChoices(std::vector<Adapters::Entry> const& entries)
    {
        std::vector<ColorChoice> out;
        for (auto const& e : entries)
        {
            if (!e.Paints()) continue;
            auto const same = std::find_if(out.begin(), out.end(), [&](ColorChoice const& c) { return !c.style && c.id == e.info.id; });
            if (e.Signal() && same != out.end()) same->variant = 0; // for the other model too
            else out.push_back({e.info.id, e.info.name, e.info.description, e.info.variant, !e.Signal(), e.GreyOnly()});
        }
        std::sort(out.begin(), out.end(), [](ColorChoice const& a, ColorChoice const& b) {
            return a.style != b.style ? b.style : LookBefore(a.name, a.id, b.name, b.id);
        });
        for (auto& c : out)
            if (c.variant) c.name += ModelMark(c.variant);
        return out;
    }
}
