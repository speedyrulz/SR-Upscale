// srup-worker: the program on the rented machine (PROTOCOL.md).
// For tests, SRUP_WORKER_BASE_URL in the environment of `serve` is where the model files are downloaded from, under
// their own names (http:// or file://), instead of Hugging Face; their hashes are checked all the same.
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "server.h"

namespace {

constexpr const char* kUsage =
    "usage: srup-worker serve --socket <path> --models <dir> [--contact-file <path>] [--watchdog-file <path>]\n"
    "                   [--device <n>] [--max-pictures <n>] [--max-result-bytes <n>]\n"
    "                   for tests: [--fake] [--fake-tile-ms <n>] [--stall-seconds <n>]\n"
    "       srup-worker connect --socket <path>\n"
    "       srup-worker --version\n";

struct UsageError {};

srup::Server* server = nullptr;
void on_signal(int) { server->stop(); }

template <typename T>
T number(const char* s, T min, T max) {
    T v{};
    const char* end = s + std::strlen(s);
    const auto r = std::from_chars(s, end, v);
    if (r.ec != std::errc() || r.ptr != end || v < min || v > max) throw UsageError();
    return v;
}

int run(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "--version" && argc == 2) {
        std::printf("srup-worker %s\n", SRUP_WORKER_VERSION);
        return 0;
    }
    const bool serve = command == "serve";
    if (!serve && command != "connect") throw UsageError();
    std::string socket, models, contact, watchdog;
    srup::WorkerLimits limits;
    int device = 0, tile_ms = 20;
    bool fake = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (serve && a == "--fake") {
            fake = true;
            continue;
        }
        if (++i >= argc) throw UsageError();
        const char* v = argv[i];
        if (a == "--socket") socket = v;
        else if (!serve) throw UsageError();
        else if (a == "--models") models = v;
        else if (a == "--contact-file") contact = v;
        else if (a == "--watchdog-file") watchdog = v;
        else if (a == "--stall-seconds") limits.stall = std::chrono::seconds(number(v, 1, 86400));
        else if (a == "--device") device = number(v, 0, 1000);
        else if (a == "--fake-tile-ms") tile_ms = number(v, 0, 3600000);
        else if (a == "--max-pictures") limits.pictures = number(v, 1, 10000);
        else if (a == "--max-result-bytes") limits.result_bytes = number<uint64_t>(v, 1, uint64_t(1) << 50);
        else throw UsageError();
    }
    if (socket.empty() || (serve && models.empty() && !fake)) throw UsageError();
    std::signal(SIGPIPE, SIG_IGN);
    if (!serve) return srup::connect_stdio(socket);

#ifdef SRUP_WORKER_ENGINE
    const auto backend = fake ? srup::make_fake_backend(tile_ms) : srup::make_engine_backend(models, device);
#else
    (void)device;
    if (!fake) throw std::runtime_error("this build has no engine; only --fake works");
    const auto backend = srup::make_fake_backend(tile_ms);
#endif
    srup::Server s(socket, contact, *backend, limits, watchdog);
    server = &s;
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
    std::fprintf(stderr, "srup-worker %s: ready%s\n", SRUP_WORKER_VERSION, fake ? " (fake engine)" : "");
    s.run();
    std::signal(SIGTERM, SIG_DFL);
    std::signal(SIGINT, SIG_DFL);
    std::fprintf(stderr, "srup-worker: stopping\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const UsageError&) {
        std::fputs(kUsage, stderr);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "srup-worker: %s\n", e.what());
        return 1;
    }
}
