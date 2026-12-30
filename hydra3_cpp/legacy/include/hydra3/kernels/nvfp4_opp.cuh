#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"

namespace hydra3 {

class CublasLtContext;
class PolicyParams;
class PolicyForwardWorkspace;
class PolicyRunner;
struct ForwardDebugCapture;

namespace detail {

void forward_bf16_model_post_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    bool run_fp8,
    float* out_logits_f32,
    float* out_values_f32,
    cudaStream_t stream,
    ForwardDebugCapture* debug
);

}  // namespace detail

namespace kernels {

// NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) opponent-only inference cache and kernels
// for LeagueRolloutCollector::opp_slot on Blackwell (sm_120+, CUDA >= 12.8).
// Never used on candidate, self-play rollout, anchor_kl, or PolicyTrainer.

inline constexpr float kNvfp4WeightScaleEnc = 32.0f;
inline constexpr float kNvfp4ActScaleEnc = 8.0f;
inline constexpr float kNvfp4Alpha = 1.0f / (kNvfp4WeightScaleEnc * kNvfp4ActScaleEnc);

[[nodiscard]] constexpr std::size_t nvfp4_swizzled_scale_bytes(int outer, int inner) noexcept {
    const std::size_t outer_pad = ((static_cast<std::size_t>(outer) + 127U) / 128U) * 128U;
    const std::size_t inner_pad = ((static_cast<std::size_t>(inner) + 63U) / 64U) * 64U;
    return outer_pad * (inner_pad / 16U);
}

struct Nvfp4OppBlockViews {
    std::uint8_t* qkv_w = nullptr;
    std::uint8_t* sf_qkv_w = nullptr;
    std::uint8_t* attn_out_w = nullptr;
    std::uint8_t* sf_attn_out_w = nullptr;
    std::uint8_t* ff0_w = nullptr;
    std::uint8_t* sf_ff0_w = nullptr;
    std::uint8_t* ff2_w = nullptr;
    std::uint8_t* sf_ff2_w = nullptr;
};

struct Nvfp4OppCache {
    ModelConfig cfg{};
    GpuArena arena;
    std::vector<Nvfp4OppBlockViews> blocks;
    std::uint8_t* act_e2m1 = nullptr;
    std::uint8_t* act_sf = nullptr;
    int max_bs_ch = 0;
    bool active = false;
};

// Runtime check for Blackwell sm_120+ and CUDA >= 12.8 NVFP4 support.
[[nodiscard]] bool nvfp4_opp_available() noexcept;

// Checks alignment (M % 16 == 0, N % 32 == 0, K % 32 == 0) and encoder shape eligibility.
[[nodiscard]] bool nvfp4_opp_shape_supported(const ModelConfig& cfg, int batch) noexcept;

// Quantize row-major BF16 [rows, cols] -> packed E2M1 [rows, cols/2] + Blackwell
// 128x4 swizzled VEC16_UE4M3 block scales [ceil128(rows), ceil4(cols/16)].
// Requires rows > 0, (cols % 32) == 0. Zero-pads out-of-bounds scale bytes.
void launch_quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e2m1,
    std::uint8_t* dst_sf_ue4m3,
    int rows,
    int cols,
    float scale_enc,
    bool apply_gelu,
    cudaStream_t stream
);

// Allocate/resize the opponent NVFP4 weight + activation cache and probe cuBLASLt
// NVFP4 plans for all league buckets. Sets cache->active = false on fallback.
void prepare_league_opp_nvfp4(
    PolicyRunner& runner,
    const PolicyParams& opp_params,
    const std::uint32_t* bucket_b,
    std::uint32_t bucket_count,
    std::unique_ptr<Nvfp4OppCache>& cache,
    cudaStream_t stream
);

// Quantize st.opp_slot encoder weights (qkv_w, attn_out_w, ff0_w, ff2_w) into cache.
void sync_league_opp_nvfp4_weights(
    const PolicyParams& opp_params,
    Nvfp4OppCache* cache,
    cudaStream_t stream
);

// Execute opponent forward pass using NVFP4 encoder GEMMs when cache->active is true
// and shape is supported; falls back cleanly to runner.forward_ragged_bf16 otherwise.
void forward_league_opp_nvfp4(
    PolicyRunner& runner,
    const PolicyParams& opp_params,
    PolicyForwardWorkspace& ws,
    const Nvfp4OppCache* cache,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    float* out_logits_f32,
    float* out_values_f32,
    cudaStream_t stream
);

}  // namespace kernels
}  // namespace hydra3
