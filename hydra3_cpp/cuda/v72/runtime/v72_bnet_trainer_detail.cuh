#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxActV71 = 125;

struct BNetCompactArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* ev_lens = nullptr;
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc_and_maxev = nullptr;  // [2]: [0]=total_cands, [1]=max_evlen
    int games = 0;
    U32 cap_cands = 0U;
};

struct BNetOodSampleArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    std::int32_t* actions_out = nullptr;
    int games = 0;
    float inv_temp = 1.0F;
    float ood_eps = 0.12F;
    U64 rng_seed = 0ULL;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_tr_compact_desc_kernel(BNetCompactArgs a);
__global__ void __launch_bounds__(256, 4) v72_bnet_tr_ood_sample_kernel(BNetOodSampleArgs a);
__global__ void __launch_bounds__(32, 1) v72_bnet_tr_accum_nf_kernel(
    const U32* d_nf_flag,
    U32* d_nf_accum
);

inline float cosine_lr_bnet(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total
) noexcept {
    if (step <= warmup && warmup > 0) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const int decay = std::max(1, total - warmup);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - warmup)) / static_cast<float>(decay));
    return base_lr * (min_ratio + (1.0F - min_ratio) * 0.5F * (1.0F + std::cos(3.1415926535F * t)));
}

}  // namespace hydra3::v72
