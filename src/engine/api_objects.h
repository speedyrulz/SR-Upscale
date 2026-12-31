// The C interface's image and job objects, shared by the files that implement the interface.
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "image_io.h"
#include "job.h"
#include "metadata.h"
#include "srup.h"

namespace srup {

// The part of a path after its last separator, of either kind.
inline std::string file_name_only(const std::string& s) {
    const size_t k = s.find_last_of("/\\");
    return k == std::string::npos ? s : s.substr(k + 1);
}

}  // namespace srup

struct srup_image {
    std::shared_ptr<srup::RgbImage> own = std::make_shared<srup::RgbImage>();  // a job may keep it (srup_job_create_finer)
    srup::RgbImage& img = *own;
    std::string sha256;
    srup::SourceMetadata meta;  // from the file's bytes (srup_image_load only)
    std::filesystem::path path;  // the same
    // srup_image_rgb16: read at the first call; empty when there is nothing better than `img`.
    mutable std::once_flag rgb16_once;
    mutable std::vector<uint16_t> rgb16;
};

struct srup_job {
    std::shared_ptr<srup::Job> job;  // shared: another job may keep parts of this one (srup_job_keep_outside)
};

struct srup_tile {
    srup::SharedTile tile;
};
