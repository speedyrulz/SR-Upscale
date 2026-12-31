// At which scales Small face fix works.
#pragma once

namespace srup_app
{
    // Whether small faces are looked for at this scale (of the job: 4 for the first pass of 16x).
    constexpr bool FacesAt(int scale) { return scale == 2 || scale == 4; }
}
