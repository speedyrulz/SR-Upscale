// The build switch SRUP_OLD_COLOR: whether this build has the earlier colour methods too, for comparison. An MSBuild property
// here (build-app.cmd <configuration> old-color sets it), a CMake option of the same name for the engine, off by default.
//
// Those methods are: a LoRA adapter that colours the finished upscale, one for faded photos, one for tones, one for the tiles
// (res\adapters\), the colorizers (res\colorize\) and the small models that restore faded colours (res\color\, but for the one
// that tells Auto whether a photo is faded). Without them the Color model list has the colour signals (res\signals\) and the
// styles (res\styles\), and nothing of the others is looked for. What only they use is closed where it begins, with if constexpr,
// so that both settings always compile.
#pragma once

#include <string_view>

#ifndef SRUP_OLD_COLOR
#define SRUP_OLD_COLOR 0
#endif

namespace srup_app
{
    inline constexpr bool kOldColor = SRUP_OLD_COLOR != 0;

    // Whether an id is one of a signal or a style: all of theirs begin so, and no earlier file's does.
    inline bool IsSignalOrStyle(std::string_view id) { return id.starts_with("signal-") || id.starts_with("style-"); }
}
