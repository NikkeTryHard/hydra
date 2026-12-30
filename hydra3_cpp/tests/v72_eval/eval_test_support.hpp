#pragma once

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_eval_stats.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v72.hpp"

namespace hydra3::v72::eval_detail {
void launch_v72_eval_apply_agari_cert_0ply(
    const std::uint16_t* tok72_compact,
    const std::int8_t* desc_compact,
    const std::uint32_t* offsets,
    const std::uint8_t* lc,
    float* logits_io,
    int active_n,
    cudaStream_t stream
);
}  // namespace hydra3::v72::eval_detail
