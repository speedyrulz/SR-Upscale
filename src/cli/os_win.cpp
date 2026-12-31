// Windows: see os.h.
#include "os.h"

#include <algorithm>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <windows.h>

#include <objbase.h>
#include <shlwapi.h>
#include <wincodec.h>

#include "common.h"

#include "../app/ResultNames.h"

namespace fs = std::filesystem;
using srup::utf8_from_wide;

namespace {

srup_cancel* g_token = nullptr;
BOOL WINAPI on_ctrl_c(DWORD type) {
    if ((type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) && g_token) {
        srup_cancel_request(g_token);
        return TRUE;
    }
    return FALSE;
}

bool (*g_stop)() = nullptr;
BOOL WINAPI on_ctrl_stop(DWORD type) {
    return (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT || type == CTRL_CLOSE_EVENT) && g_stop();
}

}  // namespace

namespace srup_cli {

std::vector<std::string> arguments(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.push_back(utf8_from_wide(argv[i]));
    return args;
}

fs::path program_folder() {
    std::wstring exe(32768, L'\0');
    exe.resize(GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size())));
    return fs::path(exe).parent_path();
}

void cancel_on_ctrl_c(srup_cancel* token) {
    g_token = token;
    SetConsoleCtrlHandler(on_ctrl_c, TRUE);
}

void stop_on_ctrl_c(bool (*stop)()) {
    if (stop) g_stop = stop;
    SetConsoleCtrlHandler(on_ctrl_stop, stop != nullptr);
}

// Every image decoder installed in Windows Imaging Component, as the application does (ImageInfo.cpp).
std::set<std::wstring> decodable_extensions() {
    std::set<std::wstring> set;
    const HRESULT ci = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    {
        IWICImagingFactory* factory = nullptr;
        IEnumUnknown* en = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) &&
            SUCCEEDED(factory->CreateComponentEnumerator(WICDecoder, WICComponentEnumerateDefault, &en))) {
            IUnknown* unk = nullptr;
            ULONG got = 0;
            while (en->Next(1, &unk, &got) == S_OK && got == 1) {
                IWICBitmapCodecInfo* info = nullptr;
                UINT len = 0;
                if (SUCCEEDED(unk->QueryInterface(IID_PPV_ARGS(&info))) &&
                    SUCCEEDED(info->GetFileExtensions(0, nullptr, &len)) && len > 0) {
                    std::wstring list(len, L'\0');
                    if (SUCCEEDED(info->GetFileExtensions(len, list.data(), &len))) {
                        list.resize(wcsnlen(list.c_str(), list.size()));
                        size_t start = 0;
                        while (start < list.size()) {
                            const size_t comma = list.find(L',', start);
                            std::wstring e = list.substr(start, comma == std::wstring::npos ? std::wstring::npos : comma - start);
                            start = comma == std::wstring::npos ? list.size() : comma + 1;
                            if (e.empty()) continue;
                            if (e[0] != L'.') e.insert(e.begin(), L'.');
                            set.insert(srup_app::LowerInvariant(e));
                        }
                    }
                }
                if (info) info->Release();
                unk->Release();
            }
        }
        if (en) en->Release();
        if (factory) factory->Release();
    }
    if (SUCCEEDED(ci)) CoUninitialize();
    return set;
}

// Reparse points (junctions, links) to folders are left out.
bool list_folder(const fs::path& dir, std::vector<std::wstring>& files, std::vector<std::wstring>& dirs) {
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileExW((dir / L"*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr,
                                FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) return false;
    do {
        std::wstring name = fd.cFileName;
        if (name == L"." || name == L"..") continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) dirs.push_back(std::move(name));
        } else {
            files.push_back(std::move(name));
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    const auto natural = [](const std::wstring& a, const std::wstring& b) { return StrCmpLogicalW(a.c_str(), b.c_str()) < 0; };
    std::sort(files.begin(), files.end(), natural);
    std::sort(dirs.begin(), dirs.end(), natural);
    return true;
}

bool same_name(const std::wstring& a, const std::wstring& b) { return _wcsicmp(a.c_str(), b.c_str()) == 0; }

std::wstring path_key(const fs::path& p) {
    std::error_code ec;
    fs::path a = fs::absolute(p, ec);
    if (ec) a = p;
    a = a.lexically_normal();
    a.make_preferred();
    std::wstring s = a.wstring();
    while (s.size() > 3 && (s.back() == L'\\' || s.back() == L'/')) s.pop_back();
    return srup_app::LowerInvariant(s);
}

void probe_output(const fs::path& out) {
    const HANDLE h = CreateFileW(out.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    const DWORD e = GetLastError();
    if (h != INVALID_HANDLE_VALUE) {
        CloseHandle(h);
        return;
    }
    if (e != ERROR_FILE_EXISTS && e != ERROR_ALREADY_EXISTS)
        throw std::runtime_error("cannot write " + utf8_from_wide(out.wstring()) + ": " +
                                 std::system_category().message(static_cast<int>(e)));
    const HANDLE old = CreateFileW(out.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    const DWORD why = GetLastError();
    if (old != INVALID_HANDLE_VALUE) CloseHandle(old);
    const DWORD attributes = GetFileAttributesW(out.c_str());
    const bool read_only = attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_READONLY);
    if (old == INVALID_HANDLE_VALUE || read_only)
        throw std::runtime_error("cannot replace " + utf8_from_wide(out.wstring()) + ": " +
                                 (read_only ? "it is read-only" : std::system_category().message(static_cast<int>(why))));
}

std::FILE* create_text_file(const fs::path& p) {
    std::FILE* f = nullptr;
    return _wfopen_s(&f, p.c_str(), L"w") == 0 ? f : nullptr;
}

}  // namespace srup_cli
