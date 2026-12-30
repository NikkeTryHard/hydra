// Shared AIVAT block geometry and warp constants.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "mahcu/common.hpp"

namespace mahcu::aivat_detail {

constexpr u32 kFullMask = 0xFFFFFFFFU;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * 32;

constexpr unsigned int kImagBlockThreads = 64U;

}  // namespace mahcu::aivat_detail
