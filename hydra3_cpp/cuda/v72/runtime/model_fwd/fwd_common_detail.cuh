#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../v72_gemm_detail.cuh"
#include "hydra3/shared/cd1_belief.cuh"
#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/shared/smolgen_bias.cuh"
#include "hydra3/v72/arch/gh200_evt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_heads.hpp"
#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

[[nodiscard]] inline bool al16_fwd(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

__device__ __forceinline__ float dot_f2x4_u4_fwd(
    float2 x0,
    float2 x1,
    float2 x2,
    float2 x3,
    uint4 wu
) noexcept {
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
    return fmaf(
        x0.x,
        w0.x,
        fmaf(
            x0.y,
            w0.y,
            fmaf(
                x1.x,
                w1.x,
                fmaf(x1.y, w1.y, fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, x3.y * w3.y))))
            )
        )
    );
}

struct CandDirectFwdArgs {
    const float* w_cand_direct_f32 = nullptr;  // [13, 16] FP32
    const Bf16* cand_feat_bf16 = nullptr;  // [TC, 16]
    const std::int8_t* desc_i8 = nullptr;  // [TC, 16]
    float* logits_raw_io = nullptr;  // [TC]
    float* logits_out = nullptr;  // [TC]
    int total_cands = 0;
    float softcap = 18.0F;
};

// M4b CandDirect: adds FP32 uncapped w_cand_direct[kind, :] . cand_feat into logits_raw

struct DistQRepricePerLaneArgs {
    const float* q_rk4_logits = nullptr;
    float* q_out = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const float* lane_lambda = nullptr;
    int batch = 0;
    V72UtilityMode u_mode = V72UtilityMode::TenhouUma;
};

struct DistQRepriceAll4PerLaneArgs {
    const float* q_act = nullptr;
    const float* q_opp_rk4_logits = nullptr;
    float* q4_rel_out = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const float* lane_lambda = nullptr;
    int batch = 0;
    V72UtilityMode u_mode = V72UtilityMode::TenhouUma;
};

struct ExtractSlicesW256Args {
    const Bf16* encoded = nullptr;
    Bf16* tiles_out = nullptr;
    Bf16* seats_out = nullptr;
    Bf16* glob_out = nullptr;
    Bf16* hero_out_opt = nullptr;
    int b0 = 0;
    int bc = 0;
};

struct SmallOutProjFwdArgs {
    const Bf16* x = nullptr;
    const Bf16* w = nullptr;
    const float* bias = nullptr;
    float* y_out = nullptr;
    float* softcap_out_opt = nullptr;
    float softcap = 0.0F;
    int rows = 0;
    int width = 0;
};

// Vectorized 128-bit BF16 small-N output projection (N in {1, 4, 12}) + fused bias (+ optional
// softcap for N=1): replaces Turing cutlass_75_align1 cuBLASLt fallbacks with 100% coalesced
// uint4 loads and SMEM-resident weights (0 safetensors shape changes, STACK: 0).

struct B2FusedFwdArgs {
    const Bf16* tiles = nullptr;
    const Bf16* w_wait = nullptr;
    const float* b_wait = nullptr;
    const Bf16* w_danger = nullptr;
    const float* b_danger = nullptr;
    float* wait_out = nullptr;
    float* danger_out = nullptr;
    const Bf16* w_read_tile = nullptr;
    const float* b_read_tile = nullptr;
    float* read_tile_out = nullptr;
    int batch = 0;
    int width = 0;
};

// Single-pass fused B2a wait + B2b danger (+ optional ReadingTarget tile) forward + bias +
// transpose: shares 1 ws.tiles HBM pass across all 6..9 outputs and kills align1 GEMMs (STACK: 0).

void launch_v72_small_out_proj_fwd_kernel_impl(
    int kN,
    const SmallOutProjFwdArgs& a,
    unsigned int blocks,
    Sz smem_bytes,
    cudaStream_t stream
);

template <int kN>
[[nodiscard]] inline bool try_launch_small_out_proj_fwd(
    const SmallOutProjFwdArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.rows <= 0) {
        return true;
    }
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.x == nullptr || a.w == nullptr ||
        a.y_out == nullptr || !al16_fwd(a.x) || !al16_fwd(a.w)) {
        return false;
    }
    const unsigned int raw_blk = static_cast<unsigned int>((a.rows + 3) / 4);
    const unsigned int blocks = (raw_blk < 1024U) ? raw_blk : 1024U;
    const Sz smem_bytes = static_cast<Sz>(kN) * static_cast<Sz>(a.width) * sizeof(Bf16);
    launch_v72_small_out_proj_fwd_kernel_impl(kN, a, blocks, smem_bytes, stream);
    detail::ck_cuda(cudaGetLastError(), "v72_small_out_proj_fwd");
    return true;
}

inline EventGruWeights make_eg_weights(const V72ModelParams& p) noexcept {
    EventGruWeights eg{};
    eg.emb_table = p.f32.eg_emb_table;
    eg.dw1_w = p.f32.eg_dw1_w;
    eg.dw1_b = p.f32.eg_dw1_b;
    eg.dw2_w = p.f32.eg_dw2_w;
    eg.dw2_b = p.f32.eg_dw2_b;
    eg.gru_wx = p.f32.eg_gru_wx;
    eg.gru_wh = p.f32.eg_gru_wh;
    eg.gru_bx = p.f32.eg_gru_bx;
    eg.gru_bh = p.f32.eg_gru_bh;
    return eg;
}

// Gap #4: Coarse 2048-aligned candidate bucketing on GH200 (keeps small search/eval batches compact
// while collapsing dynamic TC~10k..25k training shapes into a handful of aligned buckets).
[[nodiscard]] inline int gh200_bucket_tc(int tc, int max_cands) noexcept {
    const int step = (tc > 2048) ? 2048 : ((tc > 512) ? 256 : 64);
    const int pad = ((tc + step - 1) / step) * step;
    if (pad <= max_cands) {
        return pad;
    }
    const int pad64 = ((tc + 63) / 64) * 64;
    return (pad64 <= max_cands) ? pad64 : max_cands;
}

[[nodiscard]] inline bool gh200_backbone_graph_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_GH200_BACKBONE_GRAPH");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

[[nodiscard]] inline std::uint32_t float_bits_u32(float v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

struct ScopedFwdGraphCapture {
    cudaStream_t s = nullptr;
    bool active = false;

    explicit ScopedFwdGraphCapture(cudaStream_t stream) noexcept : s(stream) {}

    ~ScopedFwdGraphCapture() {
        if (active && s != nullptr) {
            cudaGraph_t dummy = nullptr;
            (void)cudaStreamEndCapture(s, &dummy);
            if (dummy != nullptr) {
                (void)cudaGraphDestroy(dummy);
            }
            (void)cudaGetLastError();
        }
    }

    ScopedFwdGraphCapture(const ScopedFwdGraphCapture&) = delete;
    ScopedFwdGraphCapture& operator=(const ScopedFwdGraphCapture&) = delete;
};

void launch_add_bias_silu_bf16(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols,
    cudaStream_t stream
);
bool try_launch_b2_fused_fwd(const B2FusedFwdArgs& a, cudaStream_t stream);

__global__ void v72_add_bias_silu_bf16_w256_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows
);
__global__ void v72_add_bias_silu_bf16_vec8_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols
);
__global__ void v72_extract_hero_seat_bf16_kernel(
    const Bf16* seats,
    Bf16* hero_out,
    int batch,
    int width
);
__global__ void v72_extract_opp_seats_bf16_kernel(
    const Bf16* seats,
    Bf16* opp_out,
    int batch,
    int width
);
__global__ void v72_cand_direct_add_softcap_fwd_kernel(CandDirectFwdArgs a);
__global__ void v72_relu_bf16_fwd_kernel(
    const Bf16* __restrict__ x,
    Bf16* __restrict__ out,
    Sz numel
);
__global__ void v72_add_bias_f32_kernel(float* y, const float* bias, int rows, int cols);
__global__ void v72_add_loop_emb_bf16_kernel(
    const Bf16* src,
    const Bf16* loop_emb,
    Bf16* dst,
    int rows,
    int width
);
__global__ void v72_b1_gather_tokens_kernel(
    const Bf16* encoded,
    Bf16* zones_out,
    Bf16* red5_out,
    int batch,
    int width
);
__global__ void v72_b1_pack_tiles37_kernel(
    const float* t34,
    const float* t3,
    float* out37,
    int batch
);
__global__ void v72_extract_slices_w256_gh200_kernel(ExtractSlicesW256Args a);
__global__ void v72_b1_gather_tokens_vec8_kernel(
    const Bf16* __restrict__ encoded,
    Bf16* __restrict__ zones_out,
    Bf16* __restrict__ red5_out,
    int batch,
    int width
);
__global__ void v72_b1_pack_tiles37_vec4_kernel(
    const float* __restrict__ t34,
    const float* __restrict__ t3,
    float* __restrict__ out37,
    int batch
);
__global__ void v72_b2_transpose_bias_kernel(
    const float* in_b34_3,
    const float* bias3,
    float* out_b3_34,
    int batch
);
__global__ void v72_dist_q_rank4_reprice_per_lane_kernel(DistQRepricePerLaneArgs a);
__global__ void v72_dist_q_rank4_reprice_all4_per_lane_kernel(DistQRepriceAll4PerLaneArgs a);
__global__ void v72_dist_q_rank4_reprice_kernel(
    const float* q_rk4_logits,
    float* q_out,
    int total_cands,
    V72PayoffVec payoff
);
__global__ void v72_dist_q_rank4_reprice_all4_kernel(
    const float* q_act,
    const float* q_opp_rk4_logits,
    float* q4_rel_out,
    int total_cands,
    V72PayoffVec payoff
);
__global__ void v72_b1_bilinear_fwd_kernel(
    const float* __restrict__ seat_p,
    const float* __restrict__ tile_p,
    const float* __restrict__ b1_bias,
    float* __restrict__ logits_out,
    int batch
);

}  // namespace hydra3::v72
