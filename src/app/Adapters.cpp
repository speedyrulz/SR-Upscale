#include "Adapters.h"

#include <windows.h>

#include <algorithm>

#include "Restore.h"
#include "Settings.h" // FromUtf8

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

        std::shared_ptr<LookPalette const> PaletteOf(EngineApi const& api, std::wstring const& path)
        {
            srup_palette_color colors[SRUP_PALETTE_COLORS] = {};
            int32_t count = 0;
            if (api.srup_adapter_palette(path.c_str(), colors, SRUP_PALETTE_COLORS, &count) != SRUP_OK || count < 1) return nullptr;
            LookPalette all;
            for (int32_t i = 0; i < std::min(count, SRUP_PALETTE_COLORS); ++i)
                all.push_back({FromUtf8(colors[i].name), PanelColorOf(HintColor{int16_t(100 * colors[i].a), int16_t(100 * colors[i].b)}, colors[i].l)});
            return std::make_shared<LookPalette const>(std::move(all));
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
            if (e.Paints()) e.palette = PaletteOf(api, e.path);
            bool const style = e.Paints() && !e.Signal();
            if (holds == Folder::Signals ? e.Signal() : holds == Folder::Styles ? style : !e.Signal() && !style) Add(std::move(e));
        }
        std::vector<Entry> kept;
        for (Entry const& e : m_entries)
            if (!Has(ReplacedBy(e.info.id), e.info.variant)) kept.push_back(e);
        m_entries = std::move(kept);
        return m_entries.size();
    }

    std::string_view ReplacedBy(std::string_view id)
    {
        return id == "signal-modern-1" ? "signal-modern-2" : id == "signal-vintage-2" ? "signal-vintage-3" : std::string_view();
    }

    bool FindsGray(std::string_view id) { return id.starts_with("signal-gray-"); }

    Adapters::Entry const* Adapters::GrayHelper(Entry const& look) const
    {
        for (char const* const id : {"signal-gray-1", "signal-modern-2"})
            if (Entry const* const e = Find(id); e && e->Paints() && e->info.variant == look.info.variant && e->info.first_long_side == look.info.first_long_side && // (both are given the same planes)
                GetFileAttributesW(e->path.c_str()) != INVALID_FILE_ATTRIBUTES) return e; // (it may be deleted while the program runs)
        return &look;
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
        return order ? order < 0 : LaterVersion(idB, idA);
    }

    std::vector<ColorChoice> ColorChoices(std::vector<Adapters::Entry> const& entries)
    {
        std::vector<ColorChoice> out;
        for (auto const& e : entries)
        {
            if (!e.Paints() || FindsGray(e.info.id)) continue;
            auto const same = std::find_if(out.begin(), out.end(), [&](ColorChoice const& c) { return !c.style && c.id == e.info.id; });
            if (e.Signal() && same != out.end()) same->variant = 0; // for the other model too
            else out.push_back({e.info.id, e.info.name, e.info.description, e.info.variant, !e.Signal(), e.GreyOnly(), RedrawsPhoto(e.info)});
        }
        std::sort(out.begin(), out.end(), [](ColorChoice const& a, ColorChoice const& b) {
            return a.style != b.style ? b.style : LookBefore(a.name, a.id, b.name, b.id);
        });
        for (auto& c : out)
            if (c.variant) c.name += ModelMark(c.variant);
        return out;
    }

    // "signal-modern-2" without the version.
    static std::string_view LookOf(std::string_view id) { return id.substr(0, id.find_last_of('-')); }

    std::string InstalledVersion(std::vector<Adapters::Entry> const& entries, std::string const& id)
    {
        if (id.empty() || VersionNumber(id) == 0) return id;
        std::string found;
        for (Adapters::Entry const& e : entries)
        {
            if (!e.Paints()) continue;
            if (e.info.id == id) return id;
            if (LookOf(e.info.id) == LookOf(id) && (found.empty() || LaterVersion(e.info.id, found))) found = e.info.id;
        }
        return found.empty() ? id : found;
    }

    std::string FirstColorChoice(std::vector<ColorChoice> const& choices)
    {
        if (choices.empty()) return {};
        ColorChoice const* first = nullptr;
        for (ColorChoice const& c : choices) // sorted: later ones of the same look are later versions
            if (!c.redraws && (!first || LookOf(c.id) == LookOf(first->id))) first = &c;
        return first ? first->id : choices.front().id;
    }
}
