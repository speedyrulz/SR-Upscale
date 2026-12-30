// "Red eye removal": finds the pupils that a flash has turned red, and makes them dark and neutral again. Only inside faces (FaceFinder.h), and only
// round spots where eyes can be, much redder than the skin of that face. It is done to the photo before anything else, so the upscale is made of
// the photo without them. Plain C++, no graphics card; the same photo gives the same outcome.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "FaceFinder.h"

namespace srup_app
{
    struct JsonValue; // Restore.h

    struct RedEye // in pixels of the photo, where its first pixel covers 0..1
    {
        float x = 0, y = 0, r = 0;
        float low = 0, high = 0; // how red a pixel is (RednessOf): up to `low` it stays as it is, from `high` on it is changed wholly
    };

    // How much of a pixel's red is more than its other channels have, 0 to 1. Values 0 to 1; below `dark` it counts as less.
    float RednessOf(float r, float g, float b, float dark);

    // `rgb`: 8 bits, red first, w * 3 bytes a row. Any thread. In the order of the faces, the left eye of a face first.
    std::vector<RedEye> RedEyesIn(uint8_t const* rgb, int32_t w, int32_t h, std::vector<FaceBox> const& faces);
    // The same with the faces found first, large ones too. false: stopped, or the photo is empty. Throws std::bad_alloc.
    bool FindRedEyes(FaceNet const& net, uint8_t const* rgb, int32_t w, int32_t h, std::vector<RedEye>& found, StopAsked const& stop = {});

    // Takes the red out of them, in place. Every other pixel keeps its value, and so does the light that glints in the eye.
    void FixRedEyes(uint8_t* rgb, int32_t w, int32_t h, std::vector<RedEye> const& eyes);
    void FixRedEyes(float* rgb, int32_t w, int32_t h, std::vector<RedEye> const& eyes); // 0 to 1

    // "options.red_eye" of the record: there when the switch was on, also when there was nothing to fix.
    std::string RedEyeJson(size_t fixed);
    bool RedEyeOn(JsonValue const* options); // `options`: the record's; nullptr: none
}
