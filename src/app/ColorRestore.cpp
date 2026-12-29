#include "ColorRestore.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "Colorize.h"
#include "Grey.h"

namespace srup_app
{
    namespace
    {
        constexpr std::string_view kDetector = "faded-prints-1";

        std::string Number(double v)
        {
            char buf[32];
            auto r = std::to_chars(buf, buf + sizeof(buf), v);
            return std::string(buf, r.ptr);
        }

        // A JSON string of an id or a name (UTF-8): quotes, backslashes and control characters escaped.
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

        // What says which adapter it was, whatever its file is called by then.
        std::string AdapterJson(AdapterFields const& f)
        {
            return ", \"recipe\": " + JsonString(f.info.recipe) + ", \"recipe_version\": " + std::to_string(f.info.recipe_version) + ", \"sha256\": " +
                   JsonString(f.sha256);
        }
    }

    ColorEstimate const* FindEstimate(ColorEstimates const& estimates, std::string const& id)
    {
        auto it = estimates.find(id);
        return it != estimates.end() && it->second.valid ? &it->second : nullptr;
    }

    bool IsMonochrome(srup_color_transform const& t) { return !(t.residual >= kColorMonochromeResidual); }

    double ColorWeight(ColorRestoreMode mode, ColorEstimate const& e)
    {
        if (mode == ColorRestoreMode::Never || !e.valid || IsMonochrome(e.transform)) return 0.0;
        if (mode == ColorRestoreMode::Always) return 1.0;
        float const w = e.transform.auto_weight;
        return std::isfinite(w) ? std::clamp(double(w), 0.0, 1.0) : 0.0;
    }

    double GuidedWeight(ColorRestoreMode mode, double residue, ColorEstimate const* estimate)
    {
        if (mode != ColorRestoreMode::Auto) return mode == ColorRestoreMode::Always ? 1.0 : 0.0;
        if (residue >= 0.0 && residue <= kBwResidueMax) return 1.0;
        return estimate && ColorWeight(mode, *estimate) >= 0.5 ? 1.0 : 0.0;
    }

    double PaintWeight(ColorRestoreMode mode, double residue, ColorEstimate const* estimate, bool greyOnly)
    {
        return greyOnly ? (ColorizeWeight(mode, residue) >= 0.5 ? 1.0 : 0.0) : GuidedWeight(mode, residue, estimate);
    }

    char const* ColorRestoreKey(ColorRestoreMode mode)
    {
        return mode == ColorRestoreMode::Auto ? "auto" : mode == ColorRestoreMode::Always ? "always" : "never";
    }

    bool ColorRestoreFromKey(std::string_view key, ColorRestoreMode& out)
    {
        if (key == "never") out = ColorRestoreMode::Never;
        else if (key == "auto") out = ColorRestoreMode::Auto;
        else if (key == "always") out = ColorRestoreMode::Always;
        else return false;
        return true;
    }

    std::string ColorRecordJson(ColorRestoreMode mode, std::string const& modelId, double weight, double keepTint, AdapterFields const* adapter,
                                bool afterTone)
    {
        std::string j = std::string("{\"mode\": \"") + ColorRestoreKey(mode) + "\"";
        if (mode != ColorRestoreMode::Never)
        {
            // The weight as applied, rounded to 4 decimals: it is information, not a setting.
            double const w = std::round(std::clamp(weight, 0.0, 1.0) * 10000.0) / 10000.0;
            j += ", \"model\": " + JsonString(modelId) + ", \"weight\": " + Number(w) + ", \"keep_tint\": " + Number(keepTint);
            if (adapter) j += AdapterJson(*adapter);
            if (adapter && afterTone) j += ", \"after_tone\": true";
        }
        return j + "}";
    }

    std::string ToneRecordJson(AdapterFields const& adapter, double highlights, double shadows)
    {
        return "{\"model\": " + JsonString(adapter.info.id) + ", \"highlights\": " + Number(highlights) + ", \"shadows\": " + Number(shadows) +
               AdapterJson(adapter) + ", \"before_upscale\": true}";
    }

    std::string PaintRecordJson(AdapterFields const& adapter, double strength, double const* contrast, bool afterTone, ColorInput input, double filmGrain)
    {
        return "{\"model\": " + JsonString(adapter.info.id) + ", \"strength\": " + Number(strength) + AdapterJson(adapter) + ", \"before_upscale\": true" +
               (adapter.drawn ? ", \"redrawn\": true" : "") + (contrast ? ", \"contrast\": " + Number(*contrast) : std::string()) +
               (filmGrain > 0 ? ", \"film_grain\": " + Number(filmGrain) : std::string()) +
               (input != ColorInput::Auto ? std::string(", \"colors\": \"") + ColorInputKey(input) + "\"" : std::string()) + (afterTone ? ", \"after_tone\": true}" : "}");
    }

    ColorModels::~ColorModels()
    {
        for (auto& e : m_entries)
            if (e.model && m_api && m_api->srup_color_model_destroy) m_api->srup_color_model_destroy(e.model);
    }

    size_t ColorModels::Load(EngineApi const& api, std::wstring const& folder, bool detectorOnly)
    {
        m_api = &api;
        if (!api.srup_color_model_load) return 0;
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
            if (api.srup_color_model_load(e.path.c_str(), -1, &e.model) != SRUP_OK || !e.model) continue;
            srup_color_model_info info{};
            api.srup_color_model_info_init(&info);
            if (api.srup_color_model_get_info(e.model, &info) != SRUP_OK || (detectorOnly && std::string_view(info.id) != kDetector))
            {
                api.srup_color_model_destroy(e.model);
                continue;
            }
            e.id.assign(info.id, strnlen(info.id, sizeof(info.id)));
            e.name.assign(info.name, strnlen(info.name, sizeof(info.name)));
            if (e.name.empty()) e.name = e.id;
            bool const duplicate = std::any_of(m_entries.begin(), m_entries.end(), [&](Entry const& o) { return o.id == e.id; });
            if (e.id.empty() || duplicate)
            {
                api.srup_color_model_destroy(e.model);
                continue;
            }
            e.lock = std::make_unique<std::mutex>();
            m_entries.push_back(std::move(e));
        }
        return m_entries.size();
    }

    ColorModels::Entry const* ColorModels::Detector() const
    {
        for (auto const& e : m_entries)
            if (e.id == kDetector) return &e;
        return nullptr;
    }

    ColorModels::Entry const* ColorModels::Find(std::string const& id) const
    {
        if (m_entries.empty()) return nullptr;
        for (auto const& e : m_entries)
            if (e.id == id) return &e;
        return &m_entries.front();
    }

    bool ColorModels::Predict(std::string const& id, srup_image const* image, ColorEstimate& out) const
    {
        out = {};
        Entry const* e = Find(id);
        if (!e || !image || !m_api) return false;
        m_api->srup_color_transform_init(&out.transform);
        srup_status status;
        {
            std::lock_guard<std::mutex> guard(*e->lock);
            status = m_api->srup_color_predict(e->model, image, &out.transform);
        }
        if (status != SRUP_OK) return false;
        out.valid = true;
        out.modelId = e->id;
        return true;
    }

    void ColorModels::PredictAll(srup_image const* image, int32_t threads, ColorEstimates& estimates) const
    {
        std::vector<std::string> todo;
        for (auto const& e : m_entries)
            if (!FindEstimate(estimates, e.id)) todo.push_back(e.id);
        if (todo.empty() || !image) return;
        std::vector<ColorEstimate> made(todo.size());
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t i; (i = next.fetch_add(1)) < todo.size();) Predict(todo[i], image, made[i]);
        };
        size_t const n = std::min(todo.size(), size_t(std::max(1, threads)));
        std::vector<std::thread> helpers;
        for (size_t t = 1; t < n; ++t) helpers.emplace_back(work);
        work();
        for (auto& t : helpers) t.join();
        for (size_t i = 0; i < todo.size(); ++i)
            if (made[i].valid) estimates[todo[i]] = std::move(made[i]);
    }
}
