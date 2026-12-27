// Tests of the model downloads (Downloader.cpp) that need no server.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>

#include "Downloader.h"
#include "test.h"

using namespace srup_app;

// A folder on a share that is not there answers with an error other than "not found". The download fails with a
// message; an exception on the worker's thread would end the program.
TEST(download_into_an_unreachable_share_fails)
{
    std::mutex mutex;
    std::vector<std::function<void()>> posted;
    Downloader d(
        L"SRUpscale-test", [&](std::function<void()> fn) { std::lock_guard lock(mutex); posted.push_back(std::move(fn)); },
        [](Downloader::Status const&, bool) {});
    Downloader::Request r;
    r.key = 1;
    r.url = L"http://localhost/none";
    r.folder = L"\\\\localhost\\srup_no_such_share\\models";
    r.fileName = L"model.safetensors";
    r.bytes = 1;
    d.Start(r);
    for (int i = 0; i < 600; ++i)
    {
        std::vector<std::function<void()>> run;
        {
            std::lock_guard lock(mutex);
            run.swap(posted);
        }
        for (auto& fn : run) fn();
        if (auto s = d.Find(1); s && s->state == Downloader::State::Failed) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    auto const s = d.Find(1);
    CHECK(s && s->state == Downloader::State::Failed && s->failure == Downloader::Failure::CannotWrite);
    CHECK(s && !s->detail.empty());
}

// Two windows on one models folder: while the first checks a finished .part, the second can neither keep it from getting
// its name nor delete it.
TEST(download_checked_in_one_window_is_left_alone_by_another)
{
    namespace fs = std::filesystem;
    fs::path const folder = fs::temp_directory_path() / (L"srup_downloads_" + std::to_wstring(GetCurrentProcessId()));
    fs::create_directories(folder);
    Downloader::Request r;
    r.key = 1;
    r.url = L"http://localhost/none";
    r.folder = folder.wstring();
    r.fileName = L"model.safetensors";
    r.bytes = 3;
    r.sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"; // of "abc"
    fs::path const part = folder / L"model.safetensors.part";
    std::ofstream(part, std::ios::binary) << "abc";

    // A window whose check of the file waits with the file open until `go`. The reports run on the download's thread.
    struct Window
    {
        std::atomic<bool> open{false}, go{false}, done{false}, failed{false};
        Downloader d{L"SRUpscale-test", [](std::function<void()> fn) { fn(); },
                     [this](Downloader::Status const& s, bool) {
                         if (s.state == Downloader::State::Verifying && s.done == 0)
                             std::this_thread::sleep_for(std::chrono::milliseconds(300)); // so that the next report comes at once
                         else if (s.state == Downloader::State::Verifying)
                             for (open = true; !go;) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                         if (s.state == Downloader::State::Done) done = true;
                         if (s.state == Downloader::State::Failed) failed = true;
                     }};
    };
    auto const within10s = [](std::function<bool()> const& ready) {
        for (int i = 0; i < 1000 && !ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return ready();
    };
    {
        Window a, b;
        a.d.Start(r);
        CHECK(within10s([&] { return a.open.load(); }));
        b.d.Start(r);
        CHECK(within10s([&] { return b.open || b.failed; }));
        a.go = true;
        CHECK(within10s([&] { return a.done || a.failed; }));
        CHECK(a.done);
        b.d.Cancel(1);
        b.go = true;
    }
    CHECK(fs::exists(folder / L"model.safetensors"));
    std::error_code ec;
    fs::remove_all(folder, ec);
}
