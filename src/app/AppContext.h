// Process-wide state of the application: paths, settings, localised strings.
#pragma once

#include "EngineApi.h"
#include "Settings.h"
#include "Version.h"
#include "VideoOptions.h"

#include <string>

namespace srup_app
{
    inline constexpr wchar_t kAppName[] = L"SR Upscale";
    inline constexpr char kAppVersion[] = SRUP_VERSION_STRING;
    inline constexpr wchar_t kSettingsFileName[] = L"SRUpscale.ini";

    struct AppContext
    {
        std::wstring exeDir;       // folder of the application's exe (and of srupengine.dll), with a trailing backslash
        // The application's home, with a trailing backslash: the folder of the launcher when the exe sits in its res\
        // folder (Layout.h), otherwise exeDir. Settings, the default models folder and the notices are there.
        std::wstring homeDir;
        std::wstring launcherPath; // the program to start again (pinning, relaunch): the launcher, or this exe
        std::wstring settingsPath; // homeDir + kSettingsFileName
        Settings settings;
        RemoteSettings remoteOfFile; // settings.remote as loaded: what the test mode saves (SettingsToSave in RemotePlan.h)
        bool settingsWritable = true;
        // Crash log on in the settings, but the program's folder could not be written at start: why (the window says
        // so; the setting is off for this run). Empty otherwise.
        std::wstring crashLogRefused;
        HWND mainHwnd = nullptr;   // the main window, owner of the file dialogs
        EngineApi engine;          // the engine's functions; set on the UI thread once srupengine.dll has loaded, then fixed
        EncoderSupport videoEncoders; // the video encoders that started, probed once at start (VideoOptions.h)

        void Load();
        bool Save();
        std::wstring ModelsFolder() const; // settings.modelsFolder, or homeDir + "models"
        std::wstring DefaultModelsFolder() const { return homeDir + L"models"; }
        bool IsDefaultModelsFolder(std::wstring const& folder) const; // case and trailing slashes aside
        // Creates the application's own models folder when it is missing. Only that one: a folder chosen elsewhere may
        // be on a drive that is not connected or removed on purpose, and is never created. Returns empty when the
        // folder is there; otherwise why it could not be made.
        std::wstring EnsureDefaultModelsFolder() const;
        // A folder as stored: relative when it lies inside the application's folder, so a copied folder keeps working
        // (UI design 7); and back.
        std::wstring StoredPath(std::wstring const& path) const;
        std::wstring ResolvedPath(std::wstring const& stored) const;
    };

    AppContext& Ctx();

    // The system's text for a Win32 error code, without the closing period.
    std::wstring SystemErrorText(DWORD error);

    // A string from Strings\en-US\Resources.resw. Keys with a dot are written with '/' (MRT convention).
    winrt::hstring Str(std::wstring_view key);
    // Str(key) with {0}, {1}, ... replaced by the arguments.
    winrt::hstring StrF(std::wstring_view key, std::initializer_list<std::wstring_view> args);
    std::wstring FormatNumber(double v, int decimals);
    // Formatter for the value boxes beside the sliders: the user's number format, a fixed number of decimals, no grouping.
    winrt::Windows::Globalization::NumberFormatting::DecimalFormatter MakeValueFormatter(int decimals);
}
