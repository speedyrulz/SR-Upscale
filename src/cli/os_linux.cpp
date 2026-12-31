// Linux: see os.h.
#include "os.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common.h"

#include "../app/ResultNames.h"

namespace fs = std::filesystem;
using srup::utf8_from_wide;
using srup::wide_from_utf8;

namespace {

srup_cancel* volatile g_token = nullptr;
extern "C" void on_signal(int) { srup_cancel_request(g_token); }  // (stores an atomic number, nothing else)

bool (*volatile g_stop)() = nullptr;
extern "C" void on_stop_signal(int) {
    if (g_stop) g_stop();
}

// The first of these signals is the handler's, the next one ends the program. One that the program was started to ignore
// (nohup, a job in the background) stays ignored. Null: as at the start.
void handle(std::initializer_list<int> signals, void (*handler)(int)) {
    for (const int s : signals) {
        struct sigaction now {}, a {};
        if (sigaction(s, nullptr, &now) != 0 || now.sa_handler == SIG_IGN) continue;
        a.sa_handler = handler ? handler : SIG_DFL;
        a.sa_flags = SA_RESTART | (handler ? SA_RESETHAND : 0);
        sigemptyset(&a.sa_mask);
        sigaction(s, &a, nullptr);
    }
}

bool digit(wchar_t c) { return c >= L'0' && c <= L'9'; }

// Letters without regard to case, numbers by their value; names that are alike in that by their characters.
bool natural_less(const std::wstring& a, const std::wstring& b) {
    const std::wstring x = srup_app::LowerInvariant(a), y = srup_app::LowerInvariant(b);
    size_t i = 0, j = 0;
    while (i < x.size() && j < y.size()) {
        if (digit(x[i]) && digit(y[j])) {
            while (i < x.size() && x[i] == L'0') ++i;
            while (j < y.size() && y[j] == L'0') ++j;
            size_t m = i, n = j;
            while (m < x.size() && digit(x[m])) ++m;
            while (n < y.size() && digit(y[n])) ++n;
            if (m - i != n - j) return m - i < n - j;
            if (const int c = x.compare(i, m - i, y, j, n - j)) return c < 0;
            i = m, j = n;
        } else if (x[i] != y[j]) {
            return x[i] < y[j];
        } else {
            ++i, ++j;
        }
    }
    if (x.size() - i != y.size() - j) return i == x.size();
    return a < b;
}

[[noreturn]] void cannot(const char* what, const fs::path& out, const std::string& why) {
    throw std::runtime_error(std::string("cannot ") + what + " " + utf8_from_wide(out.wstring()) + ": " + why);
}

}  // namespace

namespace srup_cli {

std::vector<std::string> arguments(int argc, char** argv) { return {argv + (argc > 0), argv + argc}; }

fs::path program_folder() {
    std::error_code ec;
    return fs::read_symlink("/proc/self/exe", ec).parent_path();
}

void cancel_on_ctrl_c(srup_cancel* token) {
    g_token = token;
    handle({SIGINT, SIGTERM}, on_signal);
}

void stop_on_ctrl_c(bool (*stop)()) {
    if (stop) g_stop = stop;
    handle({SIGINT, SIGTERM, SIGHUP}, stop ? on_stop_signal : nullptr);
}

std::set<std::wstring> decodable_extensions() { return {L".png", L".jpg", L".jpeg", L".jpe", L".jfif", L".webp", L".tif", L".tiff"}; }

bool list_folder(const fs::path& dir, std::vector<std::wstring>& files, std::vector<std::wstring>& dirs) {
    const std::unique_ptr<DIR, int (*)(DIR*)> d(opendir(dir.c_str()), closedir);
    if (!d) return false;
    while (const dirent* e = readdir(d.get())) {
        const std::string raw = e->d_name;
        if (raw == "." || raw == "..") continue;
        std::wstring name = wide_from_utf8(raw);
        if (utf8_from_wide(name) != raw) {
            std::fprintf(stderr, "note: %s in %s is left out: its name is not in UTF-8\n", raw.c_str(), utf8_from_wide(dir.wstring()).c_str());
            continue;
        }
        struct stat st {};
        if (fstatat(dirfd(d.get()), e->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;  // gone by now
        if (S_ISDIR(st.st_mode)) dirs.push_back(std::move(name));
        else if (S_ISREG(st.st_mode) || (S_ISLNK(st.st_mode) && fstatat(dirfd(d.get()), e->d_name, &st, 0) == 0 && S_ISREG(st.st_mode)))
            files.push_back(std::move(name));
    }
    std::sort(files.begin(), files.end(), natural_less);
    std::sort(dirs.begin(), dirs.end(), natural_less);
    return true;
}

bool same_name(const std::wstring& a, const std::wstring& b) { return a == b; }

std::wstring path_key(const fs::path& p) {
    std::error_code ec;
    fs::path a = fs::absolute(p, ec);
    if (ec) a = p;
    std::wstring s = a.lexically_normal().wstring();
    while (s.size() > 1 && s.back() == L'/') s.pop_back();
    return s;
}

void probe_output(const fs::path& out) {
    const auto text = [](int e) { return std::system_category().message(e); };
    const int fd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd >= 0) {
        ::close(fd);
        ::unlink(out.c_str());
        return;
    }
    if (errno != EEXIST) cannot("write", out, text(errno));
    // The result replaces the file by its name, so it is the folder that must let it.
    struct stat st {};
    if (::stat(out.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) cannot("replace", out, S_ISDIR(st.st_mode) ? "it is a folder" : "it is not a file");
    if (::access(out.c_str(), W_OK) != 0 && errno == EACCES) cannot("replace", out, "it is read-only");
    const fs::path dir = out.parent_path();
    if (::access(dir.empty() ? "." : dir.c_str(), W_OK | X_OK) != 0) cannot("replace", out, text(errno));
}

std::FILE* create_text_file(const fs::path& p) { return std::fopen(p.c_str(), "w"); }

}  // namespace srup_cli
