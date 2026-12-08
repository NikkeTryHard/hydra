#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

// Opt-in Blackwell sm_120a true block-32 UE8M0 MXFP8 encoder inference/rollout path.
//
// 2026 Frontier MXFP8 Invariants:
// - Universal E4M3 x E4M3 ONLY (NO E5M2, NO RHT, NO forward FP8 stochastic rounding).
// - Strict ceil power-of-2 UE8M0 scales clamped strictly to [1, 253] ([2^-126, 2^+126]);
//   all-zero blocks emit fp8=0x00 and ue8m0=127 (2^0 = 1.0f), NEVER 0x00 or 0xFF.
// - Strict FP32/BF16 boundary: stem, AttnRes, RMSNorms, QK-RMSNorm, SDPA+G1,
//   scorer, critic, and belief heads remain in FP32/BF16; ONLY the 8-block encoder
//   2D linear projections (qgkv_w, attn_out_w, ff0_w, ff2_w) run in block-32 MXFP8.
// - Never reuses legacy v7 kUnitScale (0x7F7F7F7F) kernels.
inline constexpr int kV71Mxfp8BlockSize = 32;
inline constexpr std::uint8_t kV71Mxfp8Ue8m0Min = 1U;
inline constexpr std::uint8_t kV71Mxfp8Ue8m0Max = 253U;
inline constexpr std::uint8_t kV71Mxfp8Ue8m0ZeroBlock = 127U;

// Runtime check: returns true iff the active CUDA device is Blackwell SM 12.0 (cc 12.0)
// AND the binary was compiled with sm_120a support.
[[nodiscard]] bool v71_mxfp8_sm120a_supported(int device = -1) noexcept;

namespace kernels {

struct V71RmsNormQuantConfig {
    int rows = 0;
    int width = 512;
    float eps = 1.0e-5F;
    bool emit_bf16 = false;
};

struct V71RmsNormQuantViews {
    const float* x_f32 = nullptr;
    const float* gamma_f32 = nullptr;
    std::uint8_t* out_e4m3 = nullptr;  // [rows, width]
    std::uint8_t* out_ue8m0 = nullptr;  // [rows, width / 32]
    __nv_bfloat16* out_bf16_opt = nullptr;  // optional [rows, width]
};

struct V71GeluQuantConfig {
    int rows = 0;
    int width = 1408;
};

struct V71GeluQuantViews {
    const __nv_bfloat16* x_bf16 = nullptr;  // [rows, width]
    const float* bias_f32_opt = nullptr;  // optional [width]
    std::uint8_t* out_e4m3 = nullptr;  // [rows, width]
    std::uint8_t* out_ue8m0 = nullptr;  // [rows, width / 32]
};

struct V71QuantF32ToMxfp8Config {
    int rows = 0;
    int cols = 0;
};

struct V71QuantF32ToMxfp8Views {
    const float* src_f32 = nullptr;  // [rows, cols]
    std::uint8_t* dst_e4m3 = nullptr;  // [rows, cols]
    std::uint8_t* dst_ue8m0 = nullptr;  // [rows, cols / 32]
};

// Producer-fused RMSNorm + 1x32 strict-ceil UE8M0 E4M3 quantization (STACK: 0).
void launch_v71_rmsnorm_quant_ue8m0_1x32(
    const V71RmsNormQuantConfig& cfg,
    const V71RmsNormQuantViews& views,
    cudaStream_t stream = nullptr
);

// Producer-fused exact-erff GELU (+ optional FP32 bias) + 1x32 strict-ceil UE8M0 E4M3
// quantization (STACK: 0).
void launch_v71_gelu_erff_quant_ue8m0_1x32(
    const V71GeluQuantConfig& cfg,
    const V71GeluQuantViews& views,
    cudaStream_t stream = nullptr
);

// Row-wise FP32 -> 1x32 strict-ceil UE8M0 E4M3 quantization for encoder weights (STACK: 0).
void launch_v71_quant_f32_to_ue8m0_1x32(
    const V71QuantF32ToMxfp8Config& cfg,
    const V71QuantF32ToMxfp8Views& views,
    cudaStream_t stream = nullptr
);

}  // namespace kernels

// Quantized block-32 UE8M0 E4M3 weight pack for the 8-block encoder's 2D linear layers.
struct V71Mxfp8BlockWeights {
    std::uint8_t* qgkv_e4m3 = nullptr;  // [4W, W]
    std::uint8_t* qgkv_sf = nullptr;  // [4W, W/32]
    std::uint8_t* attn_out_e4m3 = nullptr;  // [W, W]
    std::uint8_t* attn_out_sf = nullptr;  // [W, W/32]
    std::uint8_t* ff0_e4m3 = nullptr;  // [F, W]
    std::uint8_t* ff0_sf = nullptr;  // [F, W/32]
    std::uint8_t* ff2_e4m3 = nullptr;  // [W, F]
    std::uint8_t* ff2_sf = nullptr;  // [W, F/32]
};

class V71Mxfp8WeightPack {
public:
    explicit V71Mxfp8WeightPack(V71ModelConfig cfg);

    // Quantizes encoder 2D weights (qgkv_w, attn_out_w, ff0_w, ff2_w) from FP32 master params
    // using strict-ceil 1x32 UE8M0 E4M3.
    void sync_from_params(const V71PolicyParams& params, cudaStream_t stream = nullptr);

    [[nodiscard]] const V71ModelConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] const V71Mxfp8BlockWeights& block(int idx) const {
        return blocks_.at(static_cast<std::size_t>(idx));
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return arena_.bytes();
    }

private:
    V71ModelConfig cfg_{};
    GpuArena arena_;
    std::vector<V71Mxfp8BlockWeights> blocks_;
};

// Scratch workspace for opt-in sm_120a block-32 MXFP8 encoder forward.
struct V71Mxfp8EncoderWorkspace {
    V71ModelConfig cfg{};
    int max_batch = 0;
    GpuArena arena;
    std::uint8_t* act_e4m3 = nullptr;  // [max_rows, max(W, F)]
    std::uint8_t* act_sf = nullptr;  // [max_rows, max(W, F) / 32]
    __nv_bfloat16* gemm_out_bf16 = nullptr;  // [max_rows, max(4W, F)]
    __nv_bfloat16* bias_ff0_bf16 = nullptr;  // [D, F] (cached per-block BF16 bias optional)

    V71Mxfp8EncoderWorkspace(V71ModelConfig cfg_in, int max_batch_in);

    [[nodiscard]] std::size_t bytes() const noexcept {
        return arena.bytes();
    }
};

// Runs full v7.1 forward using opt-in sm_120a block-32 UE8M0 MXFP8 for the 8-block encoder's
// 2D GEMMs (qgkv, attn_out, ff0, ff2), keeping stem, AttnRes, norms, QK-Norm, SDPA+G1,
// scorer, and PMA-4+SimBaV2 critic strictly in FP32/BF16.
// Falls back cleanly to standard V71PolicyRunner::forward on non-sm_120a devices or
// unaligned small test configs (width % 128 != 0 or ff % 128 != 0).
void v71_forward_mxfp8_sm120a(
    V71PolicyRunner& runner,
    const V71PolicyParams& params,
    const V71Mxfp8WeightPack& pack,
    V71ForwardWorkspace& base_ws,
    V71Mxfp8EncoderWorkspace& mx_ws,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out,
    cudaStream_t stream = nullptr
);

}  // namespace hydra3::v71
