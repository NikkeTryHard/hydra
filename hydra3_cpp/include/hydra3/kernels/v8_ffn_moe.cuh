#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

#include "hydra3/kernels/v8_arch_dispatch.cuh"

namespace hydra3::kernels::v8 {

// Slice 2 (2A sm_120a + portable quant/SwiGLU/AttnRes/MoE; 2B sm_90a WGMMA).
//
// CROSS-ARCH UE8M0 INVARIANT: Every quantizer MUST clamp emitted UE8M0 scale
// bytes strictly to [kV8Ue8m0Min=1, kV8Ue8m0Max=253] ([2^-126, 2^+126]). Both
// `scale = 2^(e-127)` and `inv_scale = 2^(127-e)` remain normal IEEE FP32 even
// under `--ftz=true`. All-zero blocks (e.g., zero-init W_down_phase or padding
// rows) emit fp8=0x00 and ue8m0=127 (or 1), NEVER 0x00 or 0xFF, guaranteeing
// branchless bit-identical decoding across sm_90a and sm_120a hardware.

enum class V8Fp8ElemType : std::uint8_t {
    E4M3 = 0,
    E5M2 = 1,
};

// Supports width in {512, 768, 896} and num_sources <= 5.
// H2 INVARIANT: Kernels MUST guard `col < width` on lanes 16..31 in chunk 3
// for W=896 so OOB lanes never read/write or pollute `sum_sq`/`amax`.
struct BlockAttnResRmsConfig {
    int rows = 0;
    int width = 768;
    int num_sources = 1;
    float rms_eps = 1.0e-6f;
    bool emit_fp8 = true;
    V8Fp8ScaleGranularity scale_mode = V8Fp8ScaleGranularity::Native;
};

struct BlockAttnResRmsFwdViews {
    const __nv_bfloat16* sources[5]{};
    const __nv_bfloat16* attnres_q = nullptr;
    const __nv_bfloat16* rms_gamma = nullptr;
    __nv_bfloat16* res_out = nullptr;
    __nv_bfloat16* norm_bf16_out = nullptr;
    std::uint8_t* norm_fp8_out = nullptr;
    std::uint8_t* norm_ue8m0_scales = nullptr;
    float* alpha_out = nullptr;
    float* rms_inv_src_out = nullptr;
    float* rms_inv_norm_out = nullptr;
};

struct BlockAttnResRmsBwdViews {
    const __nv_bfloat16* d_norm = nullptr;
    const __nv_bfloat16* d_res_skip = nullptr;
    const __nv_bfloat16* sources[5]{};
    const __nv_bfloat16* attnres_q = nullptr;
    const __nv_bfloat16* rms_gamma = nullptr;
    const float* alpha = nullptr;
    const float* rms_inv_src = nullptr;
    const float* rms_inv_norm = nullptr;
    __nv_bfloat16* d_sources_bf16[5]{};
    float* d_attnres_q_f32 = nullptr;
    float* d_rms_gamma_f32 = nullptr;
    bool overwrite_d_sources = true;
};

struct SwiGluQuantConfig {
    int rows = 0;
    int ff = 1536;
    V8Fp8ScaleGranularity scale_mode = V8Fp8ScaleGranularity::Native;
    bool track_gate4_exceedance = false;
};

// On sm_120a Split-K dW, kernels MUST partition strictly by whole BK=64 tiles
// (`tiles_per_split = ceil(total_bk_tiles / split_k)`), NEVER slicing inside a
// 32-element MXFP8 scale block.
struct Fp8GemmConfig {
    int m = 0;
    int n = 0;
    int k = 0;
    V8Fp8ElemType a_type = V8Fp8ElemType::E4M3;
    V8Fp8ElemType b_type = V8Fp8ElemType::E4M3;
    V8Fp8ScaleGranularity scale_mode = V8Fp8ScaleGranularity::Native;
    bool is_dx = false;
    bool accumulate_f32 = false;
    bool deterministic_reduce = true;
    int split_k = 1;
};

struct Fp8GemmViews {
    const std::uint8_t* a_fp8 = nullptr;
    const std::uint8_t* sfa_ue8m0 = nullptr;
    const std::uint8_t* b_fp8 = nullptr;
    const std::uint8_t* sfb_ue8m0 = nullptr;
    const __nv_bfloat16* bias_opt = nullptr;
    void* d_out = nullptr;
    float* splitk_scratch_f32 = nullptr;
    std::uint32_t* gate4_exceed_counter = nullptr;
};

// `transpose_col_out=true` MUST emit zero-padded [cols, ceil_128(rows)] (e.g.
// B_micro=64 -> 2,496 -> 2,560) + col_sf [cols, ceil_128(rows)/128] for 128B-
// aligned sm_90a SWIZZLE_128B TMA. `transpose_col_out=false` zero-pads rows to
// ceil_64(rows) (% 32 == 0) + col_sf [ceil_64(rows)/32, cols] for sm_120a dW.
struct QuantDualConfig {
    int rows = 0;
    int cols = 0;
    V8Fp8ScaleGranularity mode = V8Fp8ScaleGranularity::Native;
    V8Fp8ElemType dst_type = V8Fp8ElemType::E4M3;
    bool transpose_col_out = false;
};

struct QuantDualViews {
    const __nv_bfloat16* src = nullptr;
    std::uint8_t* row_fp8 = nullptr;
    std::uint8_t* row_sf = nullptr;
    std::uint8_t* col_fp8 = nullptr;
    std::uint8_t* col_sf = nullptr;
};

struct DetPhaseMoEConfig {
    int batch = 0;
    int seq_len = 39;
    int width = 768;
    int shared_ff = 1024;
    int expert_ff = 512;
    int num_experts = 4;
};

void launch_v8_block_attnres_rmsnorm_fwd(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsFwdViews& v,
    cudaStream_t stream
);
void launch_v8_block_attnres_rmsnorm_bwd(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsBwdViews& v,
    cudaStream_t stream
);
void launch_v8_swiglu_act_quant_fwd(
    const SwiGluQuantConfig& cfg,
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out_bf16_opt,
    std::uint8_t* out_fp8,
    std::uint8_t* out_ue8m0,
    std::uint32_t* gate4_exceed,
    cudaStream_t stream
);
void launch_v8_swiglu_act_bwd(
    int rows,
    int ff,
    const __nv_bfloat16* d_out,
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* d_gate_up,
    cudaStream_t stream
);
void launch_v8_quant_row_ue8m0(
    int rows,
    int cols,
    V8Fp8ScaleGranularity mode,
    V8Fp8ElemType dst_type,
    const __nv_bfloat16* src,
    std::uint8_t* dst_fp8,
    std::uint8_t* dst_ue8m0,
    cudaStream_t stream
);
void launch_v8_quant_dual_row_col_ue8m0(
    const QuantDualConfig& cfg,
    const QuantDualViews& v,
    cudaStream_t stream
);
void launch_v8_transpose_fp8_w_128x128(
    int n,
    int k,
    const std::uint8_t* w_nk,
    std::uint8_t* wt_kn,
    cudaStream_t stream
);
void launch_v8_fp8_gemm_fwd_or_dx(const Fp8GemmConfig& cfg, const Fp8GemmViews& v, cudaStream_t s);
void launch_v8_fp8_gemm_dw(const Fp8GemmConfig& cfg, const Fp8GemmViews& v, cudaStream_t stream);

// Aligns every expert bucket `e` to `ceil_128(raw_tokens_e)` with explicit
// zero-fill (`expert_offsets_out[0..E] % 128 == 0`; `perm_idx_out` maps only
// real rows) to prevent cross-expert UE8M0 bleed and 128B TMA misalignment.
void launch_v8_det_phasemoe_route_gather(
    const DetPhaseMoEConfig& cfg,
    const std::uint8_t* phase_id_b,
    const __nv_bfloat16* x_in,
    __nv_bfloat16* x_grouped_out,
    std::int32_t* perm_idx_out,
    std::int32_t* expert_offsets_out,
    cudaStream_t stream
);
void launch_v8_fp8_m_grouped_gemm(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
);
void launch_v8_fp8_k_grouped_gemm_dw(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
);
void launch_v8_det_phasemoe_combine_ramp_fwd(
    const DetPhaseMoEConfig& cfg,
    const __nv_bfloat16* y_shared,
    const __nv_bfloat16* y_expert_grouped,
    const std::int32_t* perm_idx,
    const float* turn_ramp_alpha_b,
    __nv_bfloat16* y_out,
    cudaStream_t stream
);
void launch_v8_det_phasemoe_combine_ramp_bwd(
    const DetPhaseMoEConfig& cfg,
    const __nv_bfloat16* d_y,
    const std::int32_t* perm_idx,
    const float* turn_ramp_alpha_b,
    __nv_bfloat16* d_y_shared,
    __nv_bfloat16* d_y_expert_grouped,
    cudaStream_t stream
);

namespace detail {

// Slice 2B Hopper sm_90a WGMMA + TMA + PDL backend hooks.
void launch_v8_fp8_gemm_1d2d_sm90a(const Fp8GemmConfig& cfg, const Fp8GemmViews& v, cudaStream_t s);
void launch_v8_fp8_m_grouped_gemm_1d2d_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
);
void launch_v8_fp8_gemm_1d1d_dw_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
);
void launch_v8_fp8_k_grouped_gemm_1d1d_dw_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
);

// Slice 2A Blackwell sm_120a MXFP8 mma.sync.kind::mxf8f6f4 backend hooks.
void launch_v8_mxfp8_gemm_fwd_dx_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
);
void launch_v8_mxfp8_m_grouped_gemm_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
);
void launch_v8_mxfp8_gemm_dw_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
);
void launch_v8_mxfp8_k_grouped_gemm_dw_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
);

}  // namespace detail

}  // namespace hydra3::kernels::v8
