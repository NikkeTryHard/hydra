// Shared host-side launch error checking for the public AIVAT API.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace mahcu {

inline void check_aivat_launch(const char* kernel_name) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(kernel_name) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace mahcu
