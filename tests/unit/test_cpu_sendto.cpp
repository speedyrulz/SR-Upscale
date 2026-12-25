// Tests of one window per copy (src/app/SingleInstance.h) and the Send to shortcut (src/app/SendTo.cpp). The shortcut
// tests write into a temporary folder, never into the real Send to folder.
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <windows.h>
#include <objbase.h>

#include "SendTo.h"
#include "SingleInstance.h"
#include "test.h"

using namespace srup_app;
using namespace srup_single;

namespace {

std::vector<std::wstring> g_received;
bool g_answer = true;

LRESULT CALLBACK TestForwardProc(HWND h, UINT msg, WPARAM w, LPARAM l)
{
    if (msg == WM_COPYDATA)
    {
        auto const* cd = reinterpret_cast<COPYDATASTRUCT const*>(l);
        if (!cd || cd->dwData != kCopyDataPaths) return FALSE;
        g_received = DecodePaths(static_cast<wchar_t const*>(cd->lpData), cd->cbData / sizeof(wchar_t));
        return g_answer ? TRUE : FALSE;
    }
    return DefWindowProcW(h, msg, w, l);
}

std::filesystem::path TempFolder(wchar_t const* name)
{
    std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

}  // namespace

TEST(single_instance_paths_round_trip)
{
    std::vector<std::wstring> const paths{L"C:\\pictures\\a b.png", L"D:\\\u00e9t\u00e9\\\u5199\u771f.jpg", L"\\\\server\\share\\folder"};
    std::wstring const block = EncodePaths(paths);
    CHECK(DecodePaths(block.data(), block.size()) == paths);
    // Empty paths are dropped; no paths is an empty block (bring the window to the front).
    CHECK(EncodePaths({L"", L"x"}) == std::wstring(L"x") + L'\0');
    CHECK(EncodePaths({}).empty());
    CHECK(DecodePaths(nullptr, 0).empty());
    CHECK(DecodePaths(L"", 0).empty());
    // A last path without its NUL still counts; empty runs are skipped.
    std::wstring const loose = std::wstring(L"a") + L'\0' + L'\0' + L"b";
    CHECK((DecodePaths(loose.data(), loose.size()) == std::vector<std::wstring>{L"a", L"b"}));
}

TEST(single_instance_keys_are_per_copy)
{
    CHECK(HomeKey(L"C:\\Tools\\SR Upscale\\") == L"c:\\tools\\sr upscale");
    CHECK(HomeKey(L"C:\\Tools\\SR Upscale") == HomeKey(L"c:\\tools\\sr upscale\\"));
    CHECK(HomeKey(L"C:\\Tools\\SR Upscale\\res\\..") == HomeKey(L"C:\\Tools\\SR Upscale"));
    CHECK(HomeKey(L"D:\\") == L"d:\\");
    CHECK(MutexName(HomeKey(L"C:\\A")) == MutexName(HomeKey(L"c:\\a\\")));
    CHECK(MutexName(HomeKey(L"C:\\A")) != MutexName(HomeKey(L"C:\\B")));
    // A test of the rented GPU has a window of its own.
    CHECK(InstanceKey(L"C:\\A") == HomeKey(L"C:\\A"));
    SetEnvironmentVariableW(L"SRUP_REMOTE_BACKEND", L"fake");
    CHECK(InstanceKey(L"C:\\A") != HomeKey(L"C:\\A") && InstanceKey(L"C:\\A") == InstanceKey(L"c:\\a\\"));
    SetEnvironmentVariableW(L"SRUP_REMOTE_BACKEND", nullptr);
    CHECK(MutexName(L"x").rfind(L"Local\\SRUpscale.", 0) == 0);
}

TEST(single_instance_forwards_to_the_open_window_of_the_same_copy)
{
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof wc;
    wc.lpfnWndProc = &TestForwardProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = kForwardClass;
    ATOM const atom = RegisterClassExW(&wc);
    CHECK(atom != 0);
    std::wstring const key = HomeKey(L"C:\\srup-test-copy");
    HWND const w = CreateWindowExW(0, kForwardClass, key.c_str(), 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, GetModuleHandleW(nullptr), nullptr);
    CHECK(w != nullptr);
    CHECK(FindForwardWindow(key) == w);
    CHECK(FindForwardWindow(HomeKey(L"C:\\another-copy")) == nullptr);
    g_answer = true;
    std::vector<std::wstring> const paths{L"C:\\pictures\\one.png", L"C:\\pictures\\two folder"};
    CHECK(ForwardToRunning(key, paths, 1000));
    CHECK(g_received == paths);
    CHECK(ForwardToRunning(key, {}, 1000)); // no files: to the front
    CHECK(g_received.empty());
    g_answer = false; // a window that refuses: the start opens its own
    CHECK(!ForwardToRunning(key, paths, 1000));
    CHECK(!ForwardToRunning(HomeKey(L"C:\\another-copy"), paths, 1000));
    DestroyWindow(w);
    CHECK(!ForwardToRunning(key, paths, 1000));
    UnregisterClassW(kForwardClass, GetModuleHandleW(nullptr));
}

TEST(send_to_shortcut_round_trips)
{
    HRESULT const com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    std::filesystem::path const folder = TempFolder(L"srup-sendto-test");
    std::wstring const lnk = (folder / L"SR Upscale.lnk").wstring();
    std::wstring const target = L"C:\\Tools\\SR Upscale\\SRUpscale.exe";
    CHECK(ShortcutTarget(lnk).empty());
    std::wstring error;
    CHECK(WriteShortcut(lnk, target, L"Upscale with SR Upscale", error));
    CHECK(error.empty());
    CHECK(_wcsicmp(ShortcutTarget(lnk).c_str(), target.c_str()) == 0);
    // Replaced by another copy's.
    CHECK(WriteShortcut(lnk, L"D:\\Other\\SRUpscale.exe", L"x", error));
    CHECK(_wcsicmp(ShortcutTarget(lnk).c_str(), L"D:\\Other\\SRUpscale.exe") == 0);
    // Not a shortcut.
    std::wstring const junk = (folder / L"junk.lnk").wstring();
    std::ofstream(std::filesystem::path(junk), std::ios::binary) << "not a shortcut";
    CHECK(ShortcutTarget(junk).empty());
    // A folder that does not exist: refused with a reason.
    error.clear();
    CHECK(!WriteShortcut((folder / L"missing" / L"x.lnk").wstring(), target, L"x", error));
    CHECK(!error.empty());
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);
    CHECK(!SendToShortcutPath().empty());
    if (SUCCEEDED(com)) CoUninitialize();
}
