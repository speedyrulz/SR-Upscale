// The build switch SRUP_FACE_LAB: whether this build has what is still being worked on for small faces. An MSBuild property here (build-app.cmd
// <configuration> face-lab sets it), a CMake option of the same name for the command-line tool and the tests, off by default.
//
// Off, Small face fix works at 2x, and the panel offers no Restore brush. On, the fix also works at the other scales, where it keeps blurred faces
// soft at 4x and 16x, and the brush is there. Nothing is left out of either build: a result that was saved with faces or strokes of the other one
// still opens with them.
#pragma once

#ifndef SRUP_FACE_LAB
#define SRUP_FACE_LAB 0
#endif

namespace srup_app
{
    inline constexpr bool kFaceLab = SRUP_FACE_LAB != 0;

    // Whether small faces are looked for at this scale (of the job: 4 for the first pass of 16x). At 4x redrawn faces look hardly better.
    constexpr bool FacesAt(int scale) { return scale == 2 || kFaceLab; }
}
