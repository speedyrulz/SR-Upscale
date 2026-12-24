// The C interface's image and job objects, shared by the files that implement the interface.
#pragma once

#include <memory>
#include <string>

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
    srup::RgbImage img;
    std::string sha256;
    srup::SourceMetadata meta;  // from the file's bytes (srup_image_load only)
};

struct srup_job {
    std::unique_ptr<srup::Job> job;
};
