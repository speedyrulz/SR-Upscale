// Tests of the settings file (Settings.cpp).
#include <filesystem>
#include <limits>
#include <string>

#include <windows.h>

#include "Settings.h"
#include "test.h"

using namespace srup_app;

// A write that fails, as on a full disk, keeps the settings file there was. The failure here is a lock another handle
// holds on the temporary file: it opens, and the text cannot be written.
TEST(settings_failed_write_keeps_the_old_file)
{
    namespace fs = std::filesystem;
    fs::path const dir = fs::temp_directory_path() / (L"srup_settings_" + std::to_wstring(GetCurrentProcessId()));
    fs::create_directories(dir);
    std::wstring const path = (dir / L"SRUpscale.ini").wstring();
    Settings s;
    s.suffix = L"first";
    CHECK(SaveSettings(path, s));
    CHECK(LoadSettings(path).suffix == L"first");

    HANDLE const lock = CreateFileW((path + L".tmp").c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(lock != INVALID_HANDLE_VALUE);
    CHECK(LockFile(lock, 0, 0, 1 << 20, 0));
    HANDLE const other = CreateFileW((path + L".tmp").c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD written = 0;
    bool const refused = other != INVALID_HANDLE_VALUE && !WriteFile(other, "x", 1, &written, nullptr);
    if (other != INVALID_HANDLE_VALUE) CloseHandle(other);
    s.suffix = L"second";
    if (refused) CHECK(!SaveSettings(path, s));
    else std::printf("  skipped: this system does not enforce file locks (Wine)\n");
    CloseHandle(lock);
    CHECK(LoadSettings(path).suffix == L"first");

    CHECK(SaveSettings(path, s));
    CHECK(LoadSettings(path).suffix == L"second");
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST(settings_remote_there_and_back)
{
    Settings s;
    CHECK(s.remote.upscaleOn == UpscaleOn::ThisPc && s.remote.maxPerHour == 0.5 && s.remote.maxPerRun == 2.0 && s.remote.ignoredFile.empty());
    Settings const defaults = ParseSettings(SerializeSettings(s));
    CHECK(defaults.remote == s.remote);
    CHECK(SerializeSettings(s).find("upscale_on = this_pc\n") != std::string::npos);

    s.remote.upscaleOn = UpscaleOn::RentedGpu;
    s.remote.maxPerHour = 0.75;
    s.remote.maxPerRun = 12.5;
    s.remote.ignoredFile = L"C:\\lists\\b\u00f6se machines.txt";
    std::string const text = SerializeSettings(s);
    for (char const* key : {"upscale_on = rented_gpu\n", "remote_max_per_hour = 0.75\n", "remote_max_per_run = 12.5\n", "remote_ignored_file = "})
        CHECK(text.find(key) != std::string::npos);
    CHECK(ParseSettings(text).remote == s.remote);

    s.remote.upscaleOn = UpscaleOn::Both;
    s.Normalize();
    CHECK(SerializeSettings(s).find("upscale_on = both\n") != std::string::npos);
    CHECK(ParseSettings(SerializeSettings(s)).remote == s.remote && s.remote.upscaleOn == UpscaleOn::Both);
}

TEST(settings_remote_of_an_old_file_and_out_of_range)
{
    RemoteSettings const defaults;
    CHECK(ParseSettings("theme = dark\nscale = 4\n").remote == defaults);
    CHECK(ParseSettings("upscale_on = cloud\n").remote.upscaleOn == UpscaleOn::ThisPc);
    CHECK(ParseSettings("upscale_on = rented_gpu\nupscale_on = \n").remote.upscaleOn == UpscaleOn::ThisPc);
    Settings s = ParseSettings("remote_max_per_hour = 0.01\nremote_max_per_run = 0\n");
    CHECK(s.remote.maxPerHour == 0.05 && s.remote.maxPerRun == 0.10);
    s = ParseSettings("remote_max_per_hour = 25\nremote_max_per_run = 1000\n");
    CHECK(s.remote.maxPerHour == 10 && s.remote.maxPerRun == 100);
    for (char const* bad : {"nan", "inf", "-inf", "a lot", ""})
    {
        s = ParseSettings(std::string("remote_max_per_hour = ") + bad + "\nremote_max_per_run = " + bad + "\n");
        CHECK(s.remote == defaults);
    }
    s.remote.upscaleOn = static_cast<UpscaleOn>(7);
    s.remote.maxPerHour = std::numeric_limits<double>::quiet_NaN();
    s.remote.maxPerRun = -std::numeric_limits<double>::infinity();
    s.Normalize();
    CHECK(s.remote == defaults);
}

// The tiles of 0.4.1 take the place of the fitted ones, and 0.25 was no choice; what was chosen stays.
TEST(settings_of_0_5_0)
{
    std::string const file = "; SR Upscale settings. Plain text, UTF-8, one \"key = value\" per line. Delete this file to reset.\n"
                             "scale = 4\ncreativity = 6\nsharpen = 0.35\ncolor_restore = never\ncolor_model = \nresize_mode = none\nresize_back = true\n"
                             "vae_precision = bf16\ntile_pipeline = true\noverlap = 0.25\ntiling = fitted\ntile_cap = 0\ngpus = \nupscale_on = rented_gpu\n"
                             "remote_max_per_hour = 0.8\nremote_max_per_run = 3\nremote_ignored_file = C:\\ignored.txt\n";
    Settings s = ParseSettings(file);
    CHECK(s.options.scale == 4 && s.options.creativity == 6 && s.options.sharpen == 0.35 && s.options.output.mode == OutputMode::Original && s.vaePrecision == VaePrecision::Bf16);
    CHECK(s.remote.upscaleOn == UpscaleOn::RentedGpu && s.remote.maxPerHour == 0.8 && s.remote.maxPerRun == 3 && s.remote.ignoredFile == L"C:\\ignored.txt");
    CHECK(s.tiling == Tiling::Fitted && s.overlap == Settings{}.overlap && s.options.skinTones == SkinTones::Auto);
    Settings const again = ParseSettings(SerializeSettings(s));
    CHECK(again.options == s.options && again.remote == s.remote && again.tiling == s.tiling && again.overlap == s.overlap);

    // "Resize back" is Output size "Same as original" from now on, at every scale; it stays so when the file is written again.
    for (char const* const scale : {"1", "2", "4"})
    {
        s = ParseSettings(std::string("scale = ") + scale + "\nresize_mode = none\nresize_back = true\nsave_automatically = true\n");
        CHECK(s.options.output.mode == OutputMode::Original && s.saveAutomatically);
        CHECK(ParseSettings(SerializeSettings(s)).options == s.options);
    }
    CHECK(ParseSettings("resize_back = false\n").options.output.mode == OutputMode::Upscaled);

    // Saving by itself can be off, which is kept.
    s = ParseSettings("save_automatically = false\n");
    CHECK(!s.saveAutomatically && !ParseSettings(SerializeSettings(s)).saveAutomatically && Settings{}.saveAutomatically);

    s = ParseSettings("overlap = 0.4\ntiling = grid1024\n");
    CHECK(s.tiling == Tiling::Grid1024 && s.overlap == 0.4);
}
