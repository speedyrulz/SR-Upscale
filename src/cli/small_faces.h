// --small-faces: "Small face fix" of the application for the picture command, over the engine's C interface. Which faces, which windows and how
// they are laid back is the application's own code (src/app/SmallFaces.h), and so are the soft parts at 4x (src/app/SoftSteps.h); here the windows
// and the tiles beside them are made, one after another.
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
    bool upscaled = true;  // the windows are cut from the finished 4x upscale; false, for a test: from the photo, as until 0.5.0
    bool softness = true, grain = true, rows = true, ground = true;  // tests: FaceSteps
    bool shares = false;  // a test: prints how fine each window is, in the upscale and drawn
    bool whole = false;  // a test: all of each redrawn window is laid back, not the heads alone
    bool soft = false;   // at 4x: blurred faces, and the blurred background around them, are kept as soft as the 2x upscale has them
    uint32_t adapter_scales = 0;  // of the upscale adapter that the job has (srup_adapter_info.scales); 0: none
    int32_t device = 0;           // CUDA index: where the soft parts are measured and laid on
    enum class Fails { Never, Tiles, Lay } soft_fails = Fails::Never;  // a test: the soft parts fail there
    srup_cancel* cancel = nullptr;
};

// Reads the finder's model file, res\faces\faces-1.safetensors beside the program. Throws std::runtime_error when that is not possible.
void load_face_finder();

// --red-eye: the pupils that a flash has turned red (src/app/RedEyes.h). Loads the finder; throws as that does.
std::vector<srup_app::RedEye> find_red_eyes(const srup_image* photo);

// Rebuilds the small faces in `rgb`, the job's result as W * H * 3 values, and prints one line about it. `json`: for "small_faces" in the record's
// options; `rebuilt`: how many are laid back. The status is that of the engine call that failed, or SRUP_CANCELLED. When only the soft parts fail,
// a line on stderr says so, and all goes on without them.
srup_status rebuild_small_faces(const SmallFacesJob& in, std::vector<float>& rgb, int W, int H, std::string& json, size_t& rebuilt);
