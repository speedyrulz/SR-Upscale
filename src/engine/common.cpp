#include "common.h"
#include "cuda_text.h"

#include <algorithm>

namespace srup {

CancelFlag& current_cancel() {
    thread_local CancelFlag f = nullptr;
    return f;
}

LoadMonitor*& current_load_monitor() {
    thread_local LoadMonitor* m = nullptr;
    return m;
}

void load_point(uint64_t bytes) {
    check_cancel(current_cancel());
    LoadMonitor* m = current_load_monitor();
    if (!m) return;
    m->done += bytes;
    if (m->progress && m->total > 0) {
        const double f = std::min(1.0, static_cast<double>(m->done) / static_cast<double>(m->total));
        if (f >= m->reported + 0.01) {
            m->reported = f;
            m->progress(m->user, f);
        }
    }
}

std::string cuda_error_text(cudaError_t e) {
    if (const char* const text = cudaGetErrorString(e); text && *text) return text;
    if (e == cudaErrorInsufficientDriver) return "the NVIDIA driver is missing or too old";
    return "error " + std::to_string(static_cast<int>(e));
}

void throw_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
    const char* const name = cudaGetErrorName(err);
    const std::string msg = std::string("CUDA error ") + (name ? name : std::to_string(static_cast<int>(err))) + " (" + cuda_error_text(err) +
                            ") in " + expr + " at " + file + ":" + std::to_string(line);
    if (err == cudaErrorMemoryAllocation) {
        cudaGetLastError();  // not sticky: clear it so that later launch checks do not report it again
        throw DeviceOutOfMemory(msg);
    }
    throw CudaError(err, msg);
}

}  // namespace srup
