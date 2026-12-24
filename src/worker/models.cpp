#include "models.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "hash.h"

extern char** environ;

namespace srup {

namespace fs = std::filesystem;

std::span<const ModelFile> model_files() {
    static const ModelFile files[] = {
        {"int8",
         "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/resolve/"
         "6765eaa767918e1745f2c3f3138d00782a05fd65/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
         "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", 4002479920ull,
         "0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084"},
        {"flash-int8",
         "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot/resolve/"
         "b20680de1a5f756a0fa0c4f25683c656460263e2/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
         "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors", 2077009336ull,
         "8f40eb1821cf3391f54a688fa955c701d06cd577b27ac5b191636b6bd85f38d9"},
        {"bf16",
         "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/"
         "124c46dec91d01085e2f13cb791bb8ca04ff5722/transformer/diffusion_pytorch_model.safetensors",
         "Kandinsky-ImageSR-2.0-BF16.safetensors", 7929931224ull,
         "ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af"},
        {"vae",
         "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/"
         "124c46dec91d01085e2f13cb791bb8ca04ff5722/vae/diffusion_pytorch_model.safetensors",
         "Kandinsky-ImageSR-2.0-VAE.safetensors", 167666902ull,
         "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"},
        {"taef1",
         "https://huggingface.co/madebyollin/taef1/resolve/b1b2d00e9e440cfbf3dedb34266864da86016ceb/"
         "diffusion_pytorch_model.safetensors",
         "taef1.safetensors", 9848636ull, "47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d"},
    };
    return files;
}

const ModelFile* find_model(std::string_view id) {
    for (const ModelFile& f : model_files())
        if (f.id == id) return &f;
    return nullptr;
}

ModelStore::Stamp ModelStore::stamp(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return {};
    return {static_cast<uint64_t>(st.st_ino), static_cast<uint64_t>(st.st_size), st.st_mtim.tv_sec, st.st_mtim.tv_nsec};
}

Status ModelStore::verify(const ModelFile& f, const std::string& path, Cancel& cancel, const LoadProgress& progress,
                          bool* good) {
    *good = false;
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> in(std::fopen(path.c_str(), "rbe"), &std::fclose);
    if (!in) return {"download", "cannot read " + f.name + ": " + std::strerror(errno)};
    Sha256 h;
    std::vector<char> buf(4 << 20);
    uint64_t done = 0;
    for (;;) {
        progress("verify", f.name, done, f.bytes);
        if (cancel.requested()) return {kCancelled, ""};
        const size_t n = std::fread(buf.data(), 1, buf.size(), in.get());
        if (n == 0) break;
        h.update(buf.data(), n);
        done += n;
    }
    if (std::ferror(in.get())) return {"download", "cannot read " + f.name};
    *good = done == f.bytes && h.hex() == f.sha256;
    return {};
}

// One or more runs of curl, until the part file has its full size.
Status ModelStore::download(const ModelFile& f, const std::string& part, Cancel& cancel, const LoadProgress& progress) {
    const std::string url = base_url_.empty() ? f.url : base_url_ + "/" + f.name;
    std::vector<const char*> args{"curl",         "-q", "--fail",   "--location",
                                  "--max-redirs", "5",  "--silent", "--show-error"};
    if (base_url_.empty()) args.insert(args.end(), {"--proto", "=https", "--proto-redir", "=https"});
    args.insert(args.end(), {"--connect-timeout", "20", "--speed-limit", "10000", "--speed-time", "60", "--continue-at",
                             "-", "--output", part.c_str(), "--url", url.c_str(), nullptr});

    int exit_code = 0;
    for (int failures = 0; failures < 5;) {
        const uint64_t before = stamp(part).size;
        if (before == f.bytes) return {};
        if (before > f.bytes) unlink(part.c_str());

        posix_spawn_file_actions_t files;
        posix_spawn_file_actions_init(&files);
        posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_addopen(&files, 1, "/dev/null", O_WRONLY, 0);
        pid_t pid = 0;
        const int err = posix_spawnp(&pid, "curl", &files, nullptr, const_cast<char* const*>(args.data()), environ);
        posix_spawn_file_actions_destroy(&files);
        if (err != 0) return {"download", std::string("cannot start curl: ") + std::strerror(err)};

        int st = 0;
        while (waitpid(pid, &st, WNOHANG) == 0) {
            const uint64_t size = stamp(part).size;
            progress("download", f.name, size, f.bytes);
            if (cancel.wait(std::chrono::milliseconds(50)) || size > f.bytes) {
                kill(pid, SIGKILL);  // the part file is good up to where it ends
                waitpid(pid, &st, 0);
                break;
            }
        }
        if (cancel.requested()) return {kCancelled, ""};
        const uint64_t after = stamp(part).size;
        if (after == f.bytes) return {};
        if (after > f.bytes) {
            unlink(part.c_str());
            return {"download", f.name + " is larger than it should be"};
        }
        exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        const bool useless = exit_code == 33 || exit_code == 0;  // the server cannot resume, or its file is short
        if (useless) unlink(part.c_str());
        failures = after > before && !useless ? 0 : failures + 1;
        if (failures > 0 && cancel.wait(std::chrono::seconds(failures))) return {kCancelled, ""};
    }
    return {"download", "download of " + f.name + " failed (curl exit code " + std::to_string(exit_code) + ")"};
}

Status ModelStore::get(const ModelFile& f, Cancel& cancel, const LoadProgress& progress, std::string* path) {
    std::error_code ec;
    fs::create_directories(dir_, ec);
    const std::string file = dir_ + "/" + f.name, part = file + ".part";
    *path = file;
    const Stamp have = stamp(file);
    if (const auto it = verified_.find(file); it != verified_.end() && it->second == have) return {};
    verified_.erase(file);
    bool good = false;
    if (have.size == f.bytes) {
        if (const Status s = verify(f, file, cancel, progress, &good); !s.ok()) return s;
        if (good) {
            verified_[file] = have;
            return {};
        }
    }
    // A wrong hash after going on with an earlier download: once more from the start.
    for (bool again = stamp(part).size > 0;; again = false) {
        if (const Status s = download(f, part, cancel, progress); !s.ok()) return s;
        if (const Status s = verify(f, part, cancel, progress, &good); !s.ok()) return s;
        if (good) break;
        unlink(part.c_str());
        if (!again) return {"download", f.name + " has the wrong SHA-256"};
    }
    if (rename(part.c_str(), file.c_str()) != 0)
        return {"download", "cannot write " + f.name + ": " + std::strerror(errno)};
    verified_[file] = stamp(file);
    return {};
}

}  // namespace srup
