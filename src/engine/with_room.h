// Working memory of a network that runs beside the upscaler, only during a call.
#pragma once

#include "device.h"

namespace srup {

// Runs f, which allocates and works on stream s; when the device has no room for that, once more after the other networks beside the
// upscaler have given back what they keep only to be faster (the upscaler's own such memory: srup_engine_trim, the caller's to ask for).
// No upscaler on this card checks or grows its memory meanwhile (it waits, some hundredths of a second).
template <typename F>
void with_room(int device, cudaStream_t s, F&& f) {
    GrowthGate gate(device);
    SpillGuard spill_guard;  // an allocation over the dedicated-memory budget fails instead of spilling
    try {
        f();
        return;
    } catch (const DeviceOutOfMemory&) {
        cudaStreamSynchronize(s);
        (void)cudaGetLastError();
    }
    trim_others(device);
    f();
}

}  // namespace srup
