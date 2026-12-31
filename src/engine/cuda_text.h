// The name and the text of a CUDA error. Without an NVIDIA driver cudaGetErrorName and cudaGetErrorString give a null pointer, which no std::string
// takes. (Not in common.h: all kernels include that.)
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace srup {

inline std::string cuda_error_text(cudaError_t e, const char* text) {  // text: what cudaGetErrorString gave
    if (text && *text) return text;
    if (e == cudaErrorInsufficientDriver) return "the NVIDIA driver is missing or too old";
    return "error " + std::to_string(static_cast<int>(e));
}
inline std::string cuda_error_text(cudaError_t e) { return cuda_error_text(e, cudaGetErrorString(e)); }

inline std::string cuda_error_name(cudaError_t e, const char* name) {
    return name && *name ? std::string(name) : std::to_string(static_cast<int>(e));
}
inline std::string cuda_error_name(cudaError_t e) { return cuda_error_name(e, cudaGetErrorName(e)); }

}  // namespace srup
