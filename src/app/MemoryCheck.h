// The memory warnings (UI design 9): the engine's estimate for the chosen checkpoint against the graphics card's
// free memory, and a file's tile cache against the RAM available. Advisory only: the engine's own load and run
// decide (engine API, srup_estimate_memory), so nothing is blocked on these figures.
#pragma once

#include "EngineApi.h"

#include <cstdint>

namespace srup_app
{
    // What this process could still place in the card's dedicated memory (DXGI budget minus usage), for the CUDA
    // device `device`, matched by its adapter LUID. 0 when unknown. Creates no CUDA context.
    uint64_t FreeDeviceMemory(EngineApi const& api, int32_t device);

    // Physical memory available to programs now.
    uint64_t AvailableHostMemory();

    // The RAM, and what programs can still take without swapping: the physical memory available, or what is left of the
    // commit limit when that is less (a small page file). Zeros when unknown.
    struct HostMemory
    {
        uint64_t total = 0, free = 0;
    };
    HostMemory ReadHostMemory();

    // The engine's estimate; false when it has none for these files.
    bool EstimateMemory(EngineApi const& api, srup_file_info const& transformer, srup_file_info const& vae, srup_int8_path int8,
                        srup_attention attention, srup_grid const* grid, srup_memory_estimate& out,
                        srup_adapter_info const* adapter = nullptr);
}
