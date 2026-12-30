// --small-faces: "Small face fix" of the application for the picture command, over the engine's C interface. Which faces, which windows and how
// they are laid back is the application's own code (src/app/SmallFaces.h); here the windows are drawn, one after another.
#pragma once

#include <string>
#include <vector>

#include "../app/RedEyes.h"
#include "srup.h"

struct SmallFacesJob {
    srup_engine* engine = nullptr;
    srup_job* job = nullptr;            // the upscale, which has run
    const srup_image* photo = nullptr;  // is looked through for faces: the photo as it was read
    const srup_image* input = nullptr;  // what the job is made of: the same, or with its tones recovered, or painted
    int32_t tile_pipeline = 1;
    bool whole = false;  // a test: all of each redrawn window is laid back, not the heads alone
    srup_cancel* cancel = nullptr;
};

// Reads the finder's model file, res\faces\faces-1.safetensors beside the program. Throws std::runtime_error when that is not possible.
void load_face_finder();

// --red-eye: the pupils that a flash has turned red (src/app/RedEyes.h). Loads the finder; throws as that does.
std::vector<srup_app::RedEye> find_red_eyes(const srup_image* photo);

// Rebuilds the small faces in `rgb`, the job's result as W * H * 3 values, and prints one line about it. `json`: for "small_faces" in the record's
// options; `rebuilt`: how many are laid back. The status is that of the engine call that failed, or SRUP_CANCELLED.
srup_status rebuild_small_faces(const SmallFacesJob& in, std::vector<float>& rgb, int W, int H, std::string& json, size_t& rebuilt);
