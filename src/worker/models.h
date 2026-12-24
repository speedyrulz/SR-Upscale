// The model files a client may ask for, and their download.
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>

#include "backend.h"

namespace srup {

struct ModelFile {
    std::string id, url, name;  // name: in the models folder
    uint64_t bytes = 0;
    std::string sha256;
};

// The same files as the application's catalogue (src/app/Downloader.cpp); a test compares the two.
std::span<const ModelFile> model_files();
const ModelFile* find_model(std::string_view id);

class ModelStore {
public:
    // base_url: for tests, files come from <base_url>/<name> (any scheme curl knows) instead of their own address
    explicit ModelStore(std::string dir, std::string base_url = {})
        : dir_(std::move(dir)), base_url_(std::move(base_url)) {}

    // The path of the file, its size and hash checked (once, while the file does not change). Downloads it when it is
    // missing or wrong, going on with an earlier partial download.
    Status get(const ModelFile& f, Cancel& cancel, const LoadProgress& progress, std::string* path);

private:
    struct Stamp {
        uint64_t inode = 0, size = 0;
        int64_t sec = 0, nsec = 0;
        bool operator==(const Stamp&) const = default;
    };
    static Stamp stamp(const std::string& path);  // all 0: no such file

    // {} also when the hash is wrong: *good says
    Status verify(const ModelFile& f, const std::string& path, Cancel& cancel, const LoadProgress& progress,
                  bool* good);
    // lock_fd: held by curl too, so that the lock lasts until nothing writes to the part file any more, even when this
    // process is killed
    Status download(const ModelFile& f, const std::string& part, int lock_fd, Cancel& cancel,
                    const LoadProgress& progress);

    std::string dir_, base_url_;
    std::map<std::string, Stamp> verified_;  // by path
};

}  // namespace srup
