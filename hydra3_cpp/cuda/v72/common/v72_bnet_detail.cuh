#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_rl.hpp"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

}  // namespace hydra3::v72

namespace hydra3::v72::bnet_detail {

constexpr Sz kAlign = 32U;
constexpr U32 kFullMask = 0xFFFFFFFFU;
// Max unseen wall + unseen dead wall slots is 83 (initial 69 live + 14 dead - 1 omote dora).
constexpr float kBNetInvMaxRem = 1.0F / 84.0F;

constexpr Sz align_up(Sz n, Sz a) noexcept {
    return (n + a - 1U) / a * a;
}

// 12 Suit-Rank Blocks partitioning all 37 tile faces:
//   0..8: {3 faces each across m,p,s}, 9: {27,28,29,30} winds, 10: {31,32,33} dragons, 11: {34,35,36} red5
__device__ __host__ __forceinline__ int bnet_block_start(int blk) noexcept {
    return (blk <= 9) ? (blk * 3) : ((blk == 10) ? 31 : 34);
}

__device__ __host__ __forceinline__ int bnet_block_len(int blk) noexcept {
    return (blk == 9) ? 4 : 3;
}

__device__ __host__ __forceinline__ int bnet_face37_to_tok34(int f) noexcept {
    return (f < 34) ? f : ((f == 34) ? 4 : ((f == 35) ? 13 : 22));
}

__device__ __host__ __forceinline__ int bnet_face37_block(int f) noexcept {
    if (f < 27) {
        return f / 3;
    }
    if (f < 31) {
        return 9;
    }
    if (f < 34) {
        return 10;
    }
    return 11;
}

__device__ __host__ __forceinline__ int bnet_face37_slot(int f) noexcept {
    return f - bnet_block_start(bnet_face37_block(f));
}

__device__ __forceinline__ U64 bnet_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Mean-pool enc_final [B, 39, W_enc] -> [B, W_enc] with optional conditioning dropout.
struct EncPoolArgs {
    const Bf16* enc_final = nullptr;
    Bf16* out_mean = nullptr;
    int batch = 0;
    int w_enc = 0;
    float drop_p = 0.0F;
    U64 seed = 0ULL;
};

// Gather unpooled zone tokens (35..38: Opp1, Opp2, Opp3, Wall) and tile tokens (0..33)
// from detached enc_final [B, 39, W_enc] with matching conditioning dropout (STACK: 0).
struct BNetSfGatherArgs {
    const Bf16* enc_final = nullptr;  // [B, 39, W_enc]
    Bf16* sf_zones = nullptr;  // [B, 4, W_enc]
    Bf16* sf_tiles = nullptr;  // [B, 34, W_enc]
    int batch = 0;
    int w_enc = 0;
    float drop_p = 0.0F;
    U64 seed = 0ULL;
};

struct BNetSfFwdArgs {
    const float* seat_p = nullptr;  // [B, 4, 16]
    const float* tile_p = nullptr;  // [B, 34, 16]
    const float* bred = nullptr;  // [8] (4 zones x {std, red5})
    float* res_4x37 = nullptr;  // [B, 4, 37]
    int batch = 0;
};

struct BNetSfBwdArgs {
    const float* d_block_logits = nullptr;  // [B*12, 16]
    const float* seat_p = nullptr;  // [B, 4, 16]
    const float* tile_p = nullptr;  // [B, 34, 16]
    float* d_seat_p = nullptr;  // [B, 4, 16]
    float* d_tile_p = nullptr;  // [B, 34, 16]
    float* d_bred_io = nullptr;  // [8]
    int batch = 0;
};

// Build teacher-forced causal prefix features [B, 12, 152] (block s sees ONLY blocks < s!).
struct BuildPrefixArgs {
    const float* tgt_4x37 = nullptr;
    const float* row_sums_4 = nullptr;
    Bf16* ctx_out = nullptr;  // [B*12, 152]
    int batch = 0;
};

// Combine cond [B, D] + ctx_proj [B*12, D] + blk_pos [12, D] -> x0 [B*12, D]
struct CombineTokArgs {
    const Bf16* cond = nullptr;  // [B or 1, D]
    const Bf16* ctx_proj = nullptr;  // [B*seq, D]
    const Bf16* blk_pos = nullptr;  // [12, D]
    Bf16* dst = nullptr;  // [B*seq, D]
    int batch = 0;
    int seq = 0;
    int blk_offset = 0;  // 0 for train (seq=12), s for single-step sampling (seq=1)
    int width = 0;
    bool broadcast_cond = false;
};

// Causal 12-token multi-head self-attention forward (1 warp per (b, h, q_pos), HD=64, STACK: 0).
struct BNetAttnArgs {
    const Bf16* qkv = nullptr;  // [B, 12, 3D]
    Bf16* out = nullptr;  // [B, 12, D]
    float* probs = nullptr;  // [B, H, 12, 12]
    int batch = 0;
    int width = 0;
    int heads = 0;
};

// Uses exact FlashAttention-2 D_q = dot(dO[q], O[q]) identity -> O(S^2) instead of O(S^3)!
struct BNetAttnBwdArgs {
    const Bf16* qkv = nullptr;
    const Bf16* attn_out = nullptr;  // [B, 12, D] saved forward O
    const float* probs = nullptr;  // [B, H, 12, 12]
    const Bf16* d_out = nullptr;  // [B, 12, D]
    Bf16* d_qkv = nullptr;  // [B, 12, 3D]
    int batch = 0;
    int width = 0;
    int heads = 0;
};

// Single-step KV-cached causal attention for sampling block `step_s` (vectorized bfloat162, 128B/warp).
struct BNetStepAttnArgs {
    const Bf16* step_qkv = nullptr;  // [K, 3D]
    Bf16* kv_k = nullptr;  // [K, 12, D]
    Bf16* kv_v = nullptr;  // [K, 12, D]
    Bf16* out = nullptr;  // [K, D]
    int num_worlds = 0;
    int width = 0;
    int heads = 0;
    int step_s = 0;
};

// Fused CombineTok + Layer-0 RMSNorm for sampling (1 warp/row, uint4 vectorized, STACK: 0).
struct BNetCombineRmsArgs {
    const Bf16* cond = nullptr;  // [1 or K, D]
    const Bf16* ctx_proj = nullptr;  // [K, D]
    const Bf16* blk_pos_s = nullptr;  // [D]
    const Bf16* gamma = nullptr;  // [D]
    Bf16* tok_out = nullptr;  // [K, D]
    Bf16* norm_out = nullptr;  // [K, D]
    int rows = 0;
    int width = 0;
    float eps = 1.0e-6F;
    bool broadcast_cond = true;
};

// Fused Residual-Add + RMSNorm for sampling (1 warp/row, 4 warps/CTA, register-cached, STACK: 0).
struct BNetAddRmsArgs {
    Bf16* tok_io = nullptr;  // [K, D] updated in-place: tok += delta
    const Bf16* delta = nullptr;  // [K, D]
    const Bf16* gamma = nullptr;  // [D]
    Bf16* norm_out = nullptr;  // [K, D]
    int rows = 0;
    int width = 0;
    float eps = 1.0e-6F;
};

// Capacity-weighted sequential cross-entropy loss & grad across all 12 blocks [B*12, 16]
// vs target_counts [B, 4, 37], matching the deployed sequential sampler's exact likelihood
// p_z(f) proportional to rem[z] * exp(l_z) (ZERO double-counting of remaining zone capacities!).
struct BNetLossArgs {
    const float* block_logits = nullptr;  // [B*12, 16]
    const float* bias_out = nullptr;  // [16]
    const float* sf_res_4x37 = nullptr;  // optional [B, 4, 37] Seat x Face residual
    const float* tgt_4x37 = nullptr;  // [B, 4, 37]
    const float* row_sums_4 = nullptr;  // [B, 4]
    float* d_block_logits = nullptr;  // [B*12, 16]
    float* d_bias_out_io = nullptr;  // [16]
    float* loss_out2 = nullptr;  // [2] {nll_sum, total_tiles}
    int batch = 0;
};

// Conservation-Exact Sampling Kernel for block `step_s` (1 thread per world, STACK: 0).
// Enforces mathematically:
//   - sum_z world[z, f] == col_sum[f] (exact TileConserved + aka5 caps + SameInfoset)
//   - sum_f world[z, f] == row_sum[z] (exact hand_size for Opp1, Opp2, Opp3, WallBag)
//   - respects optional `forbid_4x37` whenever a non-forbidden zone has remaining capacity > 0.
struct BNetSampleStepArgs {
    const float* step_logits16 = nullptr;  // [K, 16]
    const float* bias_out = nullptr;  // [16]
    const float* sf_res_4x37 = nullptr;  // optional [1 or K, 4, 37] Seat x Face residual
    const float* col_sums_37 = nullptr;  // [1 or K, 37]
    const std::uint8_t* forbid_4x37_opt = nullptr;  // [1 or K, 4, 37]
    Bf16* step_ctx_bf16 = nullptr;  // [K, 152] updated directly in-place (zero pack kernel!)
    float* sample_rem_row = nullptr;  // [K, 4]
    std::uint8_t* worlds_out = nullptr;  // [K, 4, 37]
    const float* d_inv_temp = nullptr;  // [1] dynamic 1/T (CUDA Graph invariant)
    const U64* d_rng_seed = nullptr;  // [1] dynamic RNG seed (CUDA Graph invariant)
    int num_worlds = 0;
    int step_s = 0;
    bool broadcast_state = true;
};

}  // namespace hydra3::v72::bnet_detail
