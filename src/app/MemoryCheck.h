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

    // Memory given up that another thread is still freeing: ReadHostMemory counts it as free already, or the next look would give up more for it.
    class BeingFreed
    {
    public:
        explicit BeingFreed(uint64_t bytes);
        ~BeingFreed();
        BeingFreed(BeingFreed const&) = delete;
        BeingFreed& operator=(BeingFreed const&) = delete;

    private:
        uint64_t m_bytes;
    };

    // What of it stays free for the system and other programs: an eighth of the RAM, at least 2 GB.
    inline uint64_t HostReserve(HostMemory const& m) { return m.total / 8 > (2ull << 30) ? m.total / 8 : 2ull << 30; }

    // The engine's estimate; false when it has none for these files.
    bool EstimateMemory(EngineApi const& api, srup_file_info const& transformer, srup_file_info const& vae, srup_int8_path int8,
                        srup_attention attention, srup_grid const* grid, srup_memory_estimate& out,
                        srup_adapter_info const* adapter = nullptr);
}
