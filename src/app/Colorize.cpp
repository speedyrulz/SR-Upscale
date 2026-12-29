#include "Colorize.h"

#include <windows.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "Restore.h"

namespace srup_app
{
    namespace
    {
        std::string Number(double v)
        {
            char buf[32];
            auto r = std::to_chars(buf, buf + sizeof(buf), v);
            return std::string(buf, r.ptr);
        }

        std::string JsonString(std::string const& s)
        {
            std::string out = "\"";
            for (unsigned char c : s)
            {
                if (c == '"' || c == '\\')
                {
                    out += '\\';
                    out += char(c);
                }
                else if (c < 0x20)
                {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                }
                else out += char(c);
            }
            return out + "\"";
        }

        // The header of a safetensors file: an 8-byte little-endian length, then that much JSON.
        bool ReadHeader(std::wstring const& path, JsonValue& root, uint64_t& length)
        {
            std::ifstream f(path, std::ios::binary);
            length = 0;
            if (!f.read(reinterpret_cast<char*>(&length), 8) || length < 2 || length > (64ull << 20)) return false;
            std::string header(size_t(length), '\0');
            return f.read(header.data(), std::streamsize(length)) && ParseJson(header, root);
        }

        // Its "__metadata__" object.
        bool ReadMetadata(std::wstring const& path, JsonValue& metadata)
        {
            JsonValue root;
            uint64_t length = 0;
            if (!ReadHeader(path, root, length)) return false;
            JsonValue const* m = root.Find("__metadata__");
            if (!m || m->type != JsonValue::Type::Object) return false;
            metadata = *m;
            return true;
        }

        std::string StringOf(JsonValue const& o, std::string_view key)
        {
            JsonValue const* v = o.Find(key);
            return v && v->type == JsonValue::Type::String ? v->string : std::string();
        }
    }

    std::string SafetensorsMetadata(std::wstring const& path, std::string_view key)
    {
        JsonValue metadata;
        return ReadMetadata(path, metadata) ? StringOf(metadata, key) : std::string();
    }

    bool SafetensorsComplete(std::wstring const& path)
    {
        JsonValue root;
        uint64_t length = 0;
        if (!ReadHeader(path, root, length)) return false;
        double end = 0;
        for (auto const& member : root.members)
            if (JsonValue const* const at = member.second.Find("data_offsets"); at && at->items.size() == 2) end = std::max(end, at->items[1].number);
        std::error_code unknown;
        auto const size = std::filesystem::file_size(path, unknown);
        return !unknown && double(size) >= 8 + double(length) + end;
    }

    double ColorizeWeight(ColorRestoreMode mode, double residue)
    {
        if (mode == ColorRestoreMode::Never) return 0.0;
        if (mode == ColorRestoreMode::Always) return 1.0;
        if (!(residue >= 0.0)) return 0.0;
        return std::clamp((kColorizeNone - residue) / (kColorizeNone - kColorizeAll), 0.0, 1.0);
    }

    std::string ColorizeRecordJson(std::string const& modelId, double strength, ChromaPlanes const& chroma, bool afterTone, double tone,
                                   double const* contrast)
    {
        char const* const end = afterTone ? ", \"after_tone\": true}" : "}";
        double const s = std::round(std::clamp(strength, 0.0, 1.0) * 10000.0) / 10000.0;
        if (!chroma.recipe.empty())
            return "{\"model\": " + JsonString(modelId) + ", \"strength\": " + Number(s) + ", \"recipe\": " + JsonString(chroma.recipe) +
                   ", \"recipe_version\": " + std::to_string(chroma.recipeVersion) + ", \"tiles\": " + std::to_string(chroma.tiles) +
                   ", \"sha256\": " + JsonString(chroma.sha256) +
                   (contrast ? ", \"contrast\": " + Number(*contrast) : std::string()) + end;
        double const t = std::round(std::clamp(tone, 0.0, 1.0) * 10000.0) / 10000.0;
        return "{\"model\": " + JsonString(modelId) + ", \"strength\": " + Number(s) + ", \"tone\": " + Number(t) +
               ", \"local\": " + (chroma.local ? "1" : "0") +
               (chroma.local ? ", \"local_batch\": " + std::to_string(chroma.localBatch) : std::string()) +
               (chroma.localSkipped ? ", \"local_skipped\": \"memory\"" : "") + end;
    }

    Colorizers::~Colorizers() { Release(); }

    bool Colorizers::Identify(std::wstring const& path, Entry& e, bool* newer)
    {
        JsonValue metadata;
        if (!ReadMetadata(path, metadata) || StringOf(metadata, "srup.kind") != "colorize") return false;
        // As the engine's loader has it (src/engine/colorize.cpp).
        if (StringOf(metadata, "srup.format") != "1" || StringOf(metadata, "srup.arch") != "ddcolor-l")
        {
            if (newer) *newer = true;
            return false;
        }
        e.path = path;
        e.id = StringOf(metadata, "id");
        e.name = StringOf(metadata, "name");
        e.description = StringOf(metadata, "description");
        if (e.name.empty()) e.name = e.id;
        return !e.id.empty() && e.id.size() <= 63;
    }

    size_t Colorizers::Scan(EngineApi const& api, std::wstring const& folder)
    {
        m_api = &api;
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
            if (!Identify(folder + n, e)) continue;
            if (std::any_of(m_entries.begin(), m_entries.end(), [&](Entry const& o) { return o.id == e.id; })) continue;
            std::lock_guard<std::mutex> guard(m_lock); // a prediction holds an entry's path
            m_entries.push_back(std::move(e));
        }
        return m_entries.size();
    }

    Colorizers::Entry const* Colorizers::Find(std::string const& id) const
    {
        for (auto const& e : m_entries)
            if (e.id == id) return &e;
        return nullptr;
    }

    ChromaMap Colorizers::Predict(std::string const& id, int32_t device, srup_image const* image, srup_status* status)
    {
        srup_status ignored;
        srup_status& st = status ? *status : ignored;
        st = SRUP_E_INVALID_ARGUMENT;
        std::lock_guard<std::mutex> guard(m_lock);
        Entry const* e = Find(id);
        if (!e || !image || !m_api || !m_api->srup_colorize_model_load || device < 0) return nullptr;
        if (m_model && (m_loadedId != id || m_device != device))
        {
            m_api->srup_colorize_model_destroy(m_model);
            m_model = nullptr;
            m_loadedId.clear();
        }
        if (!m_model)
        {
            st = m_api->srup_colorize_model_load(e->path.c_str(), device, &m_model);
            if (st != SRUP_OK || !m_model)
            {
                m_model = nullptr;
                return nullptr;
            }
            m_loadedId = id;
            m_device = device;
        }
        srup_colorize_options o{};
        m_api->srup_colorize_options_init(&o);
        // 512 x 512, or the picture's own size with the local pass (the engine decides it from the model's metadata).
        auto chroma = std::make_shared<ChromaPlanes>();
        st = m_api->srup_colorize_chroma_size(m_model, image, &o, &chroma->width, &chroma->height);
        if (st != SRUP_OK || chroma->width <= 0 || chroma->height <= 0) return nullptr;
        chroma->ab.resize(size_t(2) * size_t(chroma->width) * size_t(chroma->height));
        st = m_api->srup_colorize_predict(m_model, image, &o, chroma->ab.data(), chroma->ab.size());
        if (st != SRUP_OK) return nullptr;
        // Whether the local pass ran, and at which batch (the engine picks it from free GPU memory and falls back to the
        // global pass, at the same size, when not even one tile fits).
        srup_colorize_last last{};
        last.size = sizeof(last);
        if (m_api->srup_colorize_get_last && m_api->srup_colorize_get_last(m_model, &last) == SRUP_OK)
        {
            chroma->local = last.local != 0;
            chroma->localBatch = last.local_batch;
            chroma->localSkipped = last.local_fallback != 0;
        }
        return chroma;
    }

    void Colorizers::Release()
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (m_model && m_api) m_api->srup_colorize_model_destroy(m_model);
        m_model = nullptr;
        m_loadedId.clear();
    }

    void Colorizers::ReleaseAround(std::function<void()> const& fn)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (m_model && m_api) m_api->srup_colorize_model_destroy(m_model);
        m_model = nullptr;
        m_loadedId.clear();
        if (fn) fn();
    }

    bool Colorizers::Loaded()
    {
        std::lock_guard<std::mutex> guard(m_lock);
        return m_model != nullptr;
    }
}
