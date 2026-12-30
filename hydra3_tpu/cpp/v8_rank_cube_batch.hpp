#pragma once
// Standalone C++23 AVX-512 multi-threaded batched Rank-Cap Box-Split Tille Cube
// moment-preserving world compressor for Hydra3 v8 (Deep Report #6 s14.2, Lean #113 & #169).
// Pathwise moment error <= 1e-11 * (1 + span_d), exact martingale unbiasedness E[w_tilde] == p,
// zero heap allocations in the hot root loop, and bit-for-bit thread-count invariance.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

// clang-format off
#include "v8_rank_cube_batch/rank_cube_types.hpp"
#include "v8_rank_cube_batch/rank_cube_basis_qr.hpp"
#include "v8_rank_cube_batch/rank_cube_compress.hpp"
#include "v8_rank_cube_batch/rank_cube_stage0_types.hpp"
#include "v8_rank_cube_batch/rank_cube_stage0_kernels.hpp"
#include "v8_rank_cube_batch/rank_cube_stage2.hpp"
// clang-format on
