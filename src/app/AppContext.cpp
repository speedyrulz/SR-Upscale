#include "pch.h"
#include "AppContext.h"

#include "Layout.h"
#include "RemoteHost.h"
#include "RemotePlan.h"

#include <winrt/Microsoft.Windows.ApplicationModel.Resources.h>

#include <cstdio>

namespace srup_app
{
    AppContext& Ctx()
    {
        static AppContext ctx;
        return ctx;
    }

    void AppContext::Load()
    {
        wchar_t buf[32768];
        DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
        std::wstring exe(buf, n);
        exeDir = exe.substr(0, exe.find_last_of(L"\\/") + 1);
        homeDir = exeDir;
        launcherPath = exe;
        // In the release folder the exe sits in res\ under the launcher: the launcher's folder is home, however the
        // exe was started.
        std::wstring const inner = exeDir.substr(0, exeDir.size() - 1);
        size_t const cut = inner.find_last_of(L"\\/");
        if (cut != std::wstring::npos && _wcsicmp(inner.c_str() + cut + 1, srup_layout::kAppFolder) == 0)
        {
            std::wstring const parent = inner.substr(0, cut + 1);
            DWORD const a = GetFileAttributesW((parent + srup_layout::kLauncherName).c_str());
            if (a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY))
            {
                homeDir = parent;
                launcherPath = parent + srup_layout::kLauncherName;
            }
        }
        settingsPath = homeDir + kSettingsFileName;
        settings = LoadSettings(settingsPath);
        remoteOfFile = settings.remote;
        videoEncoders = ProbeVideoEncoders();
    }

    bool AppContext::Save()
    {
        Settings s = SettingsToSave(settings, remoteOfFile, RemoteBackend() == RemoteMode::Test);
        if (!crashLogRefused.empty()) s.crashLog = true; // off for this run only
        settingsWritable = SaveSettings(settingsPath, s);
        return settingsWritable;
    }

    std::wstring AppContext::ModelsFolder() const
    {
        if (!settings.modelsFolder.empty()) return ResolvedPath(settings.modelsFolder);
        return DefaultModelsFolder();
    }

    bool AppContext::IsDefaultModelsFolder(std::wstring const& folder) const
    {
        auto trimmed = [](std::wstring s) {
            while (!s.empty() && (s.back() == L'\\' || s.back() == L'/')) s.pop_back();
            return s;
        };
        return _wcsicmp(trimmed(folder).c_str(), trimmed(DefaultModelsFolder()).c_str()) == 0;
    }

    std::wstring AppContext::EnsureDefaultModelsFolder() const
    {
        std::wstring const folder = DefaultModelsFolder();
        DWORD const attributes = GetFileAttributesW(folder.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY)) return {};
        if (CreateDirectoryW(folder.c_str(), nullptr)) return {}; // one level: homeDir itself always exists
        return SystemErrorText(GetLastError());
    }

    std::wstring SystemErrorText(DWORD error)
    {
        wchar_t* text = nullptr;
        DWORD const n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                       nullptr, error, 0, reinterpret_cast<wchar_t*>(&text), 0, nullptr);
        std::wstring s = n ? std::wstring(text, n) : L"error " + std::to_wstring(error);
        if (text) LocalFree(text);
        while (!s.empty() && (s.back() == L'\n' || s.back() == L'\r' || s.back() == L' ' || s.back() == L'.')) s.pop_back();
        return s;
    }

    std::wstring AppContext::StoredPath(std::wstring const& path) const
    {
        if (path.size() > homeDir.size() && _wcsnicmp(path.c_str(), homeDir.c_str(), homeDir.size()) == 0) return path.substr(homeDir.size());
        return path;
    }

    std::wstring AppContext::ResolvedPath(std::wstring const& stored) const
    {
        if (stored.empty()) return stored;
        bool const absolute = (stored.size() >= 2 && stored[1] == L':') || (stored.size() >= 2 && stored[0] == L'\\' && stored[1] == L'\\');
        return absolute ? stored : homeDir + stored;
    }

    namespace
    {
        winrt::Microsoft::Windows::ApplicationModel::Resources::ResourceLoader& Loader()
        {
            static winrt::Microsoft::Windows::ApplicationModel::Resources::ResourceLoader loader{nullptr};
            if (!loader) loader = winrt::Microsoft::Windows::ApplicationModel::Resources::ResourceLoader();
            return loader;
        }
    }

    winrt::hstring Str(std::wstring_view key)
    {
        try
        {
            winrt::hstring s = Loader().GetString(winrt::hstring(key));
            if (!s.empty()) return s;
        }
        catch (...)
        {
        }
        return winrt::hstring(key); // a missing string shows its key, which is visible in testing
    }

    winrt::hstring StrF(std::wstring_view key, std::initializer_list<std::wstring_view> args)
    {
        std::wstring const tmpl(Str(key));
        std::vector<std::wstring_view> const list(args);
        // One pass over the template: argument text is copied as it is and never searched again for "{n}".
        std::wstring out;
        for (size_t p = 0; p < tmpl.size();)
        {
            if (tmpl[p] == L'{')
            {
                size_t q = p + 1;
                size_t n = 0;
                while (q < tmpl.size() && tmpl[q] >= L'0' && tmpl[q] <= L'9' && n < list.size())
                    n = n * 10 + (tmpl[q++] - L'0');
                if (q > p + 1 && q < tmpl.size() && tmpl[q] == L'}' && n < list.size())
                {
                    out.append(list[n]);
                    p = q + 1;
                    continue;
                }
            }
            out.push_back(tmpl[p++]);
        }
        return winrt::hstring(out);
    }

    winrt::Windows::Globalization::NumberFormatting::DecimalFormatter MakeValueFormatter(int decimals)
    {
        winrt::Windows::Globalization::NumberFormatting::DecimalFormatter f;
        f.IntegerDigits(1);
        f.FractionDigits(decimals);
        f.IsGrouped(false);
        return f;
    }

    std::wstring FormatNumber(double v, int decimals)
    {
        wchar_t buf[64];
        swprintf_s(buf, L"%.*f", decimals, v);
        return buf;
    }
}
