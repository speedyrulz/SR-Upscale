// The model files and their download (models.h), with files instead of a server.
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <thread>

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "lock_file.h"
#include "models.h"
#include "temp_dir.h"
#include "test.h"

using namespace srup;
namespace fs = std::filesystem;

namespace {

std::string text_of(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
void write(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }

const LoadProgress kQuiet = [](const char*, const std::string&, uint64_t, uint64_t) {};

struct Fixture {
    TempDir dir;
    std::string content;
    ModelFile file;
    Cancel cancel;
    std::string path;

    Fixture() {
        for (int i = 0; i < 100000; ++i) content += static_cast<char>(i * 7 + i / 256);
        file = {"x", "https://localhost/none", "x.safetensors", content.size(),
                wire::sha256_hex(content.data(), content.size())};
        fs::create_directories(dir.path / "server");
        write(dir.path / "server/x.safetensors", content);
    }
    fs::path models() const { return dir.path / "models"; }
    ModelStore store() const { return ModelStore(models().string(), "file://" + (dir.path / "server").string()); }
};

}  // namespace

// The same files as the application downloads, whatever is done to either list.
TEST(model_files_match_the_application) {
    std::string s = text_of(SRUP_DOWNLOADER_CPP);
    const size_t a = s.find("files = {"), b = s.find("return files;");
    CHECK(a != std::string::npos && b != std::string::npos && a < b);
    if (a == std::string::npos || b == std::string::npos) return;
    s = std::regex_replace(s.substr(a, b - a), std::regex("//[^\"\n]*\n"), "\n");
    s = std::regex_replace(s, std::regex("\"\\s+L\""), "");  // one text in two pieces
    const std::regex entry(
        "\\{\"([^\"]+)\",[^{}]*?L\"(https:[^\"]+)\",\\s*L\"([^\"]+)\",\\s*(\\d+)ull,\\s*\"([0-9a-f]{64})\"");
    size_t n = 0;
    for (auto it = std::sregex_iterator(s.begin(), s.end(), entry); it != std::sregex_iterator(); ++it, ++n) {
        const std::smatch& m = *it;
        const ModelFile* f = find_model(m[1].str());
        CHECK(f && f->url == m[2] && f->name == m[3] && std::to_string(f->bytes) == m[4] && f->sha256 == m[5]);
    }
    CHECK(n == model_files().size() && n == 5);
    CHECK(!find_model("") && !find_model("../x"));
}

TEST(model_download) {
    Fixture x;
    ModelStore store = x.store();
    int verified = 0;
    const LoadProgress count = [&](const char* stage, const std::string&, uint64_t done, uint64_t) {
        verified += std::string(stage) == "verify" && done == 0;
    };
    CHECK(store.get(x.file, x.cancel, count, &x.path).ok() && text_of(x.path) == x.content && verified == 1);
    CHECK(!fs::exists(x.path + ".part"));
    fs::remove_all(x.dir.path / "server");
    CHECK(store.get(x.file, x.cancel, count, &x.path).ok() && verified == 1);  // not read again
    CHECK(x.store().get(x.file, x.cancel, count, &x.path).ok() && verified == 2);
}

TEST(model_download_goes_on) {
    Fixture x;
    fs::create_directories(x.models());
    const fs::path part = x.models() / "x.safetensors.part";
    write(part, x.content.substr(0, 40000));
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).ok() && text_of(x.path) == x.content);
    // a damaged beginning: found by the hash, then fetched whole
    fs::remove(x.path);
    write(part, std::string(40000, 'x'));
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).ok() && text_of(x.path) == x.content);
    // too long
    fs::remove(x.path);
    write(part, x.content + "more");
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).ok() && text_of(x.path) == x.content);
    // complete, but not renamed yet
    fs::rename(x.path, part);
    fs::remove_all(x.dir.path / "server");
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).ok() && text_of(x.path) == x.content);
}

TEST(model_file_replaced_when_wrong) {
    Fixture x;
    fs::create_directories(x.models());
    for (const std::string& s : {std::string("short"), std::string(x.content.size(), 'x')}) {
        write(x.models() / x.file.name, s);
        CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).ok() && text_of(x.path) == x.content);
    }
    ModelStore store = x.store();
    CHECK(store.get(x.file, x.cancel, kQuiet, &x.path).ok());
    write(x.path, std::string(x.content.size() + 1, 'y'));  // changed behind the store's back
    CHECK(store.get(x.file, x.cancel, kQuiet, &x.path).ok() && text_of(x.path) == x.content);
}

TEST(model_download_with_wrong_content) {
    Fixture x;
    write(x.dir.path / "server/x.safetensors", std::string(x.content.size(), 'z'));
    const Status s = x.store().get(x.file, x.cancel, kQuiet, &x.path);
    CHECK(s.code == "download" && !fs::exists(x.path) && !fs::exists(x.path + ".part"));
    write(x.dir.path / "server/x.safetensors", x.content + "z");
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).code == "download" && !fs::exists(x.path));
}

TEST(model_download_cancelled) {
    Fixture x;
    x.cancel.request();
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).code == kCancelled && !fs::exists(x.path));
    Fixture y;  // while curl waits: a named pipe nobody writes to
    fs::remove(y.dir.path / "server/x.safetensors");
    CHECK(std::system(("mkfifo " + (y.dir.path / "server/x.safetensors").string()).c_str()) == 0);
    const LoadProgress stop = [&](const char*, const std::string&, uint64_t, uint64_t) { y.cancel.request(); };
    CHECK(y.store().get(y.file, y.cancel, stop, &y.path).code == kCancelled);
}

// Room is made only from what other models of the table have not finished.
TEST(model_download_disk_full) {
    Fixture x;
    fs::create_directories(x.models());
    const std::string other = model_files()[0].name, third = model_files()[1].name;
    for (const std::string& name :
         {other + ".part", third, std::string("x.safetensors.part"), std::string("mine.part")})
        write(x.models() / name, "abc");
    x.file.bytes = uint64_t(1) << 60;
    const Status s = x.store().get(x.file, x.cancel, kQuiet, &x.path);
    CHECK(s.code == "download" && s.message.find("disk full") != std::string::npos);
    CHECK(!fs::exists(x.models() / (other + ".part")));
    CHECK(fs::exists(x.models() / third) && fs::exists(x.models() / "mine.part") &&
          fs::exists(x.path + ".part"));  // its own: to go on with
    // with room enough nothing goes
    write(x.models() / (other + ".part"), "abc");
    fs::remove(x.path + ".part");
    x.file.bytes = x.content.size();
    CHECK(x.store().get(x.file, x.cancel, kQuiet, &x.path).ok() && fs::exists(x.models() / (other + ".part")));
}

TEST(model_download_waits_for_another) {
    Fixture x;
    fs::create_directories(x.models());
    fs::remove_all(x.dir.path / "server");
    LockFile other((x.models() / ".lock").string());
    CHECK(other.try_lock() == 0);
    int waited = 0;
    const LoadProgress stop = [&](const char*, const std::string&, uint64_t, uint64_t) {
        if (++waited == 3) x.cancel.request();
    };
    CHECK(x.store().get(x.file, x.cancel, stop, &x.path).code == kCancelled && waited == 3);
    // the other one finishes the file
    Cancel cancel;
    std::atomic<bool> waits{false};
    const LoadProgress seen = [&](const char* stage, const std::string&, uint64_t, uint64_t) {
        if (std::string(stage) == "download") waits = true;
    };
    Status s;
    std::thread t([&] { s = x.store().get(x.file, cancel, seen, &x.path); });
    while (!waits) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    write(x.models() / "whole", x.content);
    fs::rename(x.models() / "whole", x.models() / x.file.name);
    ::flock(other.fd(), LOCK_UN);
    t.join();
    CHECK(s.ok());
}

// The curl of a worker that was killed keeps the lock while it can still write.
TEST(model_download_of_a_killed_worker) {
    Fixture x;
    const fs::path pipe = x.dir.path / "server/x.safetensors";
    fs::remove(pipe);
    CHECK(mkfifo(pipe.c_str(), 0600) == 0);
    int ready[2];
    CHECK(::pipe(ready) == 0);
    const pid_t pid = fork();
    if (pid == 0) {
        const LoadProgress tell = [&](const char*, const std::string&, uint64_t, uint64_t) {
            if (::write(ready[1], "x", 1) != 1) _exit(2);
        };
        x.store().get(x.file, x.cancel, tell, &x.path);
        _exit(1);
    }
    char c;
    CHECK(read(ready[0], &c, 1) == 1);  // curl runs
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
    LockFile lock((x.models() / ".lock").string());
    CHECK(lock.try_lock() == EWOULDBLOCK);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    const auto late = [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return std::chrono::steady_clock::now() > until;
    };
    int fd = -1;  // the end of its input ends it
    while ((fd = open(pipe.c_str(), O_WRONLY | O_NONBLOCK)) < 0 && !late()) {}
    close(fd);
    int err = EWOULDBLOCK;
    while ((err = lock.try_lock()) != 0 && !late()) {}
    CHECK(fd >= 0 && err == 0);
    close(ready[0]), close(ready[1]);
}
