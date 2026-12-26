// The build switch SRUP_OLD_COLOR (CMakeLists.txt): whether the earlier colour methods are in this build. Those are the
// colouring of the finished upscale (adapter_colorize.h) with every LoRA adapter for it, the LoRA adapters for tones, faded
// photos and the upscale's tiles, and the colourisers (colorize.h). Without them the interface is the same (srup.h, the
// exports): their functions refuse (api_old_color_off.cpp), and their files are refused where adapters are read.
#pragma once

namespace srup {

inline constexpr bool kOldColor = SRUP_OLD_COLOR != 0;

}  // namespace srup
