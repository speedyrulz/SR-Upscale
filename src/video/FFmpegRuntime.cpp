#include "FFmpegRuntime.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <cstring>
#include <mutex>
#include <vector>

#include "Internal.h"

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/log.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

namespace srup_video
{
    namespace
    {
        struct Library
        {
            wchar_t const* base;
            unsigned major;
        };
        // In dependency order: each one's imports are loaded before it.
        Library const kLibraries[] = {
            {L"avutil", LIBAVUTIL_VERSION_MAJOR},     {L"swresample", LIBSWRESAMPLE_VERSION_MAJOR},
            {L"swscale", LIBSWSCALE_VERSION_MAJOR},   {L"avcodec", LIBAVCODEC_VERSION_MAJOR},
            {L"avformat", LIBAVFORMAT_VERSION_MAJOR}, {L"avfilter", LIBAVFILTER_VERSION_MAJOR},
        };

        std::mutex g_mutex;
        bool g_loaded = false;
        Status g_refusal; // set when the libraries were found but must not be used (licence, version)
        std::string g_license;
        int g_logLevel = AV_LOG_FATAL;

#ifdef _WIN32
        std::wstring DllName(Library const& l) { return std::wstring(l.base) + L"-" + std::to_wstring(l.major) + L".dll"; }

        std::wstring ProgramFolder()
        {
            std::vector<wchar_t> buf(MAX_PATH);
            for (;;)
            {
                DWORD n = GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
                if (n == 0) return {};
                if (n < buf.size())
                {
                    std::wstring p(buf.data(), n);
                    size_t cut = p.find_last_of(L"\\/");
                    return cut == std::wstring::npos ? std::wstring() : p.substr(0, cut);
                }
                buf.resize(buf.size() * 2);
            }
        }

        bool FileExists(std::wstring const& p)
        {
            DWORD a = GetFileAttributesW(p.c_str());
            return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
        }

        bool AllPresent(std::wstring const& folder)
        {
            for (auto const& l : kLibraries)
                if (!FileExists(folder + L"\\" + DllName(l))) return false;
            return true;
        }

        Status LoadLibraries(std::wstring const& folder)
        {
            std::vector<std::wstring> candidates;
            if (!folder.empty())
                candidates.push_back(folder);
            else
            {
                std::wstring program = ProgramFolder();
                candidates.push_back(program);
                candidates.push_back(program + L"\\res");
            }
            std::wstring chosen;
            for (auto const& c : candidates)
                if (AllPresent(c))
                {
                    chosen = c;
                    break;
                }
            std::string avcodecName = detail::Utf8(DllName(kLibraries[3]));
            if (chosen.empty())
                return Status::Error(Code::FfmpegMissing, "The FFmpeg libraries (" + avcodecName + " and the others) were not found in " +
                                                              detail::Utf8(candidates.front()) +
                                                              (folder.empty() ? " or its res folder." : "."));

            std::vector<HMODULE> loaded;
            for (auto const& l : kLibraries)
            {
                std::wstring path = chosen + L"\\" + DllName(l);
                HMODULE m = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if (!m)
                {
                    DWORD e = GetLastError();
                    for (auto it = loaded.rbegin(); it != loaded.rend(); ++it) FreeLibrary(*it);
                    return Status::Error(Code::FfmpegMissing, "The FFmpeg library " + detail::Utf8(path) +
                                                                  " could not be loaded (Windows error " + std::to_string(e) + ").");
                }
                loaded.push_back(m);
            }
            return Status::Success();
        }
#else
        std::wstring DllName(Library const& l) { return L"lib" + std::wstring(l.base) + L".so." + std::to_wstring(l.major); }

        // The system's loader has done it before the program began (cmake/ffmpeg.cmake: from the program's lib folder).
        Status LoadLibraries(std::wstring const&) { return Status::Success(); }
#endif

        std::string Version(unsigned v)
        {
            return std::to_string(v >> 16) + "." + std::to_string((v >> 8) & 0xFF) + "." + std::to_string(v & 0xFF);
        }

        // "LGPL version 2.1 or later" and "LGPL version 3 or later" are accepted; GPL and nonfree builds are not.
        bool AcceptableLicense(char const* l) { return l && std::strncmp(l, "LGPL", 4) == 0; }
    }

    Status LoadFFmpeg(std::wstring const& folder)
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_loaded) return Status::Success();
        if (!g_refusal.Ok()) return g_refusal;

        if (Status s = LoadLibraries(folder); !s) return s;

        // From here the functions resolve (on Windows through the delay-load helper) to the modules just loaded (same names). The
        // modules stay loaded even when refused: nothing else is called in them, and unloading would leave bound imports.
        unsigned const versions[] = {avutil_version(), swresample_version(), swscale_version(),
                                     avcodec_version(), avformat_version(), avfilter_version()};
        for (size_t i = 0; i < std::size(kLibraries); ++i)
            if ((versions[i] >> 16) != kLibraries[i].major)
            {
                g_refusal = Status::Error(Code::FfmpegMissing, "The FFmpeg library " + detail::Utf8(DllName(kLibraries[i])) +
                                                                   " reports version " + Version(versions[i]) + ", not the one this program was built for.");
                return g_refusal;
            }
        char const* licenses[] = {avutil_license(), swresample_license(), swscale_license(),
                                  avcodec_license(), avformat_license(), avfilter_license()};
        for (size_t i = 0; i < std::size(kLibraries); ++i)
            if (!AcceptableLicense(licenses[i]))
            {
                g_refusal = Status::Error(Code::FfmpegMissing, "The FFmpeg library " + detail::Utf8(DllName(kLibraries[i])) +
                                                                   " is licensed \"" + (licenses[i] ? licenses[i] : "?") +
                                                                   "\"; only an LGPL build may be used.");
                return g_refusal;
            }
        g_license = avcodec_license();
        av_log_set_level(g_logLevel);
        g_loaded = true;
        return Status::Success();
    }

    bool FFmpegLoaded()
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        return g_loaded;
    }

    std::string FFmpegLicense()
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        return g_license;
    }

    void SetFFmpegLogLevel(int level)
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_logLevel = level;
        if (g_loaded) av_log_set_level(level);
    }

    std::string FFmpegDescription()
    {
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            if (!g_loaded) return {};
        }
        return std::string("FFmpeg ") + av_version_info() + " (avcodec " + Version(avcodec_version()) + ", avformat " +
               Version(avformat_version()) + ", avfilter " + Version(avfilter_version()) + ", avutil " +
               Version(avutil_version()) + ", swscale " + Version(swscale_version()) + ", swresample " +
               Version(swresample_version()) + "), " + g_license;
    }
}
