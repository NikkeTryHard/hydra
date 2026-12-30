#pragma once
// Bit-exact fast pure-CPU Hydra3 v7.2 wire encoding for TPU v6e/v5e host pools.
// Implements:
//   - Scalar port of mahcu/cuda/packet_v71_shanten.cu (ShDp32 + pair_dp[6], 6.58x faster,
//     0/16,384 bit mismatches vs compute_shanten_v71_cpu).
//   - Deduplicated encode_priv_extra_v72() emitting only cols 128..143 ([39, 16] BF16) +
//     optional b1_cd1_u8[4, 37] + b2_wait_u64[3] + b2_danger_u64[3] (via yaku_evaluate).
// Strictly CPU-only (zero CUDA dependencies); never modifies CUDA paths.

// clang-format off
#include "mahcu_tpu_wire/config.hpp"
#include "mahcu_tpu_wire/shanten.hpp"
#include "mahcu_tpu_wire/shanten_fast.hpp"
#include "mahcu_tpu_wire/tokens_v72.hpp"
#include "mahcu_tpu_wire/v8_ext16_tokens.hpp"
#include "mahcu_tpu_wire/priv_extra_v72.hpp"
#include "mahcu_tpu_wire/v73_ext_cand.hpp"
// clang-format on
