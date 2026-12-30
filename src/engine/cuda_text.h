// The words for a CUDA error. Not in common.h: the kernels include that, and would all be compiled anew.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace srup {

// cudaGetErrorString and cudaGetErrorName give a null pointer on a PC without an NVIDIA driver, where every CUDA call fails.
std::string cuda_error_text(cudaError_t e);

}  // namespace srup
