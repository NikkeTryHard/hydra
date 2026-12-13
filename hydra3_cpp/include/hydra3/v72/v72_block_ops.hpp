#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::v72 {

// Zero-spill BF16/FP32 core primitives for Hydra3 v7.2-54M, v7.2-PrivQCritic, and Stage 1-Distill:
//   - RMSNorm fwd/bwd (supports W=640, W=384, and HD=64 QK-RMSNorm via row stride)
//   - SwiGLU fwd/bwd (silu(gate) * up; supports F=1280 and F=768)
//   - Stem fuse-add (spatial + event_proj + role_emb -> BF16)
//   - Soft-KL temperature distillation loss + exact analytical gradient over ragged legal actions
//     (Stage 1-Distill from frozen 9.83d v7.1.1 Phase-5E EMA teacher -> v7.2-54M student).

struct RmsNormV72Config {
    int rows = 0;
    int width = 640;  // must be multiple of 8
    float eps = 1.0e-6F;
};

struct RmsNormV72FwdViews {
    const __nv_bfloat16* x_in = nullptr;  // [rows, width]
    const __nv_bfloat16* gamma = nullptr;  // [width]
    __nv_bfloat16* y_out = nullptr;  // [rows, width]
    float* rstd_out = nullptr;  // optional [rows]
};

struct RmsNormV72BwdViews {
    const __nv_bfloat16* d_y = nullptr;  // [rows, width]
    const __nv_bfloat16* x_in = nullptr;  // [rows, width]
    const __nv_bfloat16* gamma = nullptr;  // [width]
    const float* rstd = nullptr;  // [rows]
    __nv_bfloat16* d_x_out = nullptr;  // [rows, width]
    float* d_gamma_f32_acc = nullptr;  // [width] accumulated via atomicAdd
};

struct SwiGluV72Config {
    int rows = 0;
    int ff = 1280;  // hidden F; input gate_up is [rows, 2*ff]
};

struct SwiGluV72Views {
    const __nv_bfloat16* gate_up = nullptr;  // [rows, 2*ff] (first ff=gate, second ff=up)
    __nv_bfloat16* out = nullptr;  // fwd: [rows, ff]
    const __nv_bfloat16* d_out = nullptr;  // bwd: [rows, ff]
    __nv_bfloat16* d_gate_up = nullptr;  // bwd: [rows, 2*ff]
};

struct StemFuseV72Config {
    int batch = 0;
    int seq_len = 39;
    int width = 640;  // multiple of 8
};

struct StemFuseV72Views {
    const __nv_bfloat16* spatial_proj = nullptr;  // [B, 39, W]
    const __nv_bfloat16* event_proj = nullptr;  // optional [B, 39, W]
    const __nv_bfloat16* role_emb = nullptr;  // [39, W]
    __nv_bfloat16* out = nullptr;  // [B, 39, W]
};

struct DistillKlV72Config {
    int batch = 0;
    float temperature = 1.5F;  // soft-KL temperature T (1.0..2.0)
    float loss_scale = 1.0F;  // typically 1.0 / batch
};

struct DistillKlV72Views {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const float* teacher_logits = nullptr;  // [total_rows] frozen v7.1.1 Phase-5E EMA logits
    const float* student_logits = nullptr;  // [total_rows] v7.2-54M student logits
    float* d_student_logits = nullptr;  // [total_rows] exact T * (p_S - p_T) * loss_scale
    float* d_metrics_out = nullptr;  // optional [2]: [0]=sum(T^2*KL), [1]=top1_agree_cnt
};

void launch_v72_rmsnorm_fwd(
    const RmsNormV72Config& cfg,
    const RmsNormV72FwdViews& v,
    cudaStream_t stream
);

void launch_v72_rmsnorm_bwd(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
);

void launch_v72_swiglu_fwd(
    const SwiGluV72Config& cfg,
    const SwiGluV72Views& v,
    cudaStream_t stream
);

void launch_v72_swiglu_bwd(
    const SwiGluV72Config& cfg,
    const SwiGluV72Views& v,
    cudaStream_t stream
);

void launch_v72_stem_fuse_add(
    const StemFuseV72Config& cfg,
    const StemFuseV72Views& v,
    cudaStream_t stream
);

void launch_v72_distill_kl_loss_bwd(
    const DistillKlV72Config& cfg,
    const DistillKlV72Views& v,
    cudaStream_t stream
);

}  // namespace hydra3::v72
