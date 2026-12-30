#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72_rl_common.cuh"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using detail::ck;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxActV71 = 125;

struct DistillSampleArgs {
    const float* logits = nullptr;
    const std::int8_t* compact_desc = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc_arr = nullptr;
    std::int32_t* actions_out = nullptr;
    int games = 0;
    float inv_tau = 0.0F;
    U64 rng_step = 0ULL;
    U64 rng_seed = 0ULL;
    U32 rng_stream_id = 0U;
};

__global__ void __launch_bounds__(128, 6) v72_compact_dense_desc_kernel(
    const std::int8_t* dense_desc,
    const std::int32_t* event_lens,
    std::int8_t* compact_desc,
    U32* offsets_out,
    std::uint8_t* lc_out,
    U32* d_tc2,
    int games,
    U32 cap_cands
);
__global__ void __launch_bounds__(
    256,
    4
) v72_bf16_u16_to_f32_kernel(const std::uint16_t* src_u16, float* dst_f32, Sz numel);
__global__ void __launch_bounds__(256, 4) v72_unpack_b2_wait_danger_kernel(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games
);
__global__ void __launch_bounds__(
    256,
    4
) v72_teacher_v71_soft_rank4_kernel(const float* teacher_val4c, float* rank4_soft_out, int games);
__global__ void __launch_bounds__(256, 4) v72_teacher_v72_soft_targets_kernel(
    const float* teacher_rank4,
    const float* teacher_valhl,
    float* rank4_soft_out,
    float* hlgauss_out,
    int games
);
__global__ void __launch_bounds__(256, 4) v72_sample_teacher_action_kernel(DistillSampleArgs a);

}  // namespace hydra3::v72
