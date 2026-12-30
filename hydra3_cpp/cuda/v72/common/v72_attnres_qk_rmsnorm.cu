#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_attnres_qk.hpp"
#include "v72_attnres_qk_detail.cuh"

namespace hydra3::v72 {
using namespace attnres_qk_detail;

// 1. QK-RMSNorm Forward & Backward (HD=64, arbitrary H such as 10 or 6)

__global__ void __launch_bounds__(128, 8) v72_qk_rmsnorm_fwd_kernel(
    QkRmsNormV72Config cfg,
    QkRmsNormV72FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int slice_in_cta = tid >> 3;  // 0..15 (16 heads per CTA)
    const int sub = tid & 7;  // 0..7 (8 bf16 per lane -> 64 dims)
    const Sz slice_idx = static_cast<Sz>(blockIdx.x) * 16U + static_cast<Sz>(slice_in_cta);
    const Sz total_slices = static_cast<Sz>(cfg.rows) * static_cast<Sz>(2 * cfg.heads);
    if (slice_idx >= total_slices) {
        return;
    }

    const Sz two_h = static_cast<Sz>(2 * cfg.heads);
    const Sz row = slice_idx / two_h;
    const int slot = static_cast<int>(slice_idx - row * two_h);
    const bool is_k = (slot >= cfg.heads);
    const int h = is_k ? (slot - cfg.heads) : slot;
    const Sz w = static_cast<Sz>(cfg.heads) * static_cast<Sz>(kHeadDim);
    const Sz col = static_cast<Sz>(h * kHeadDim + sub * 8);

    const Sz src_off = row * (4U * w) + (is_k ? (2U * w) : 0U) + col;
    const uint4 xv = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + src_off);
    const Bf16* gptr = is_k ? v.gamma_k_bf16 : v.gamma_q_bf16;
    const uint4 gv = *reinterpret_cast<const uint4*>(gptr + col);

    const float ss = subwarp8_sum(sum_sq_u4(xv));
    const float rstd = rsqrtf(ss * (1.0F / 64.0F) + cfg.eps);

    Bf16* dst = is_k ? v.k_norm_bf16_out : v.q_norm_bf16_out;
    *reinterpret_cast<uint4*>(dst + row * w + col) = scale_mul_u4(xv, gv, rstd);
    if (sub == 0) {
        float* rdst = is_k ? v.rstd_k_out : v.rstd_q_out;
        if (rdst != nullptr) {
            rdst[row * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)] = rstd;
        }
    }
}

__global__ void __launch_bounds__(128, 8) v72_qk_rmsnorm_bwd_kernel(
    QkRmsNormV72Config cfg,
    QkRmsNormV72BwdViews v
) {
    // grid.x = 2 * heads (0..H-1 = Q, H..2H-1 = K), grid.y = kQkBwdRowSplits
    const int slot = static_cast<int>(blockIdx.x);
    const bool is_k = (slot >= cfg.heads);
    const int h = is_k ? (slot - cfg.heads) : slot;
    const int split = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int row_lane = tid >> 3;  // 0..15 rows processed in parallel per iter
    const int sub = tid & 7;  // 0..7 uint4 chunk within HD=64

    const Sz w = static_cast<Sz>(cfg.heads) * static_cast<Sz>(kHeadDim);
    const Sz col = static_cast<Sz>(h * kHeadDim + sub * 8);
    const Sz qgkv_slot_off = is_k ? (2U * w) : 0U;

    const Bf16* dy_base = is_k ? v.dk_norm_bf16 : v.dq_norm_bf16;
    const Bf16* gptr = is_k ? v.gamma_k_bf16 : v.gamma_q_bf16;
    const float* rstd_base = is_k ? v.rstd_k : v.rstd_q;

    // Keep gamma packed as uint4 (4 regs instead of 8 FP32 regs) to raise occupancy!
    const uint4 gv = *reinterpret_cast<const uint4*>(gptr + col);

    float dg[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    const int rows_per_split = (cfg.rows + kQkBwdRowSplits - 1) / kQkBwdRowSplits;
    const int r_beg = split * rows_per_split;
    const int r_end = (r_beg + rows_per_split < cfg.rows) ? (r_beg + rows_per_split) : cfg.rows;

    auto acc_pair = [&](U32 xu, U32 du, U32 gu, float rstd, float& dg0, float& dg1) -> float {
        const float2 xf = u32_to_f2(xu);
        const float2 df = u32_to_f2(du);
        const float2 gf = u32_to_f2(gu);
        dg0 = fmaf(df.x * xf.x, rstd, dg0);
        dg1 = fmaf(df.y * xf.y, rstd, dg1);
        return fmaf(df.x * gf.x, xf.x, df.y * gf.y * xf.y);
    };
    auto out_pair = [&](U32 xu, U32 du, U32 gu, float rstd, float c) -> U32 {
        const float2 xf = u32_to_f2(xu);
        const float2 df = u32_to_f2(du);
        const float2 gf = u32_to_f2(gu);
        return f2_to_u32(rstd * fmaf(-xf.x, c, df.x * gf.x), rstd * fmaf(-xf.y, c, df.y * gf.y));
    };

    for (int r = r_beg + row_lane; r < r_end; r += 16) {
        const Sz rs = static_cast<Sz>(r);
        const uint4 xv =
            *reinterpret_cast<const uint4*>(v.qgkv_bf16 + rs * (4U * w) + qgkv_slot_off + col);
        const uint4 dyv = *reinterpret_cast<const uint4*>(dy_base + rs * w + col);
        const float rstd = rstd_base[rs * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)];

        float dot = acc_pair(xv.x, dyv.x, gv.x, rstd, dg[0], dg[1]);
        dot += acc_pair(xv.y, dyv.y, gv.y, rstd, dg[2], dg[3]);
        dot += acc_pair(xv.z, dyv.z, gv.z, rstd, dg[4], dg[5]);
        dot += acc_pair(xv.w, dyv.w, gv.w, rstd, dg[6], dg[7]);

        dot = subwarp8_sum(dot);
        const float c = dot * rstd * rstd * (1.0F / 64.0F);
        const uint4 dxv = make_uint4(
            out_pair(xv.x, dyv.x, gv.x, rstd, c),
            out_pair(xv.y, dyv.y, gv.y, rstd, c),
            out_pair(xv.z, dyv.z, gv.z, rstd, c),
            out_pair(xv.w, dyv.w, gv.w, rstd, c)
        );
        *reinterpret_cast<uint4*>(v.dqgkv_bf16_io + rs * (4U * w) + qgkv_slot_off + col) = dxv;
    }

    // Pad stride to 65 to eliminate 16-way SMEM bank conflicts in epilogue reduction.
    __shared__ float s_dg[16][65];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_dg[row_lane][sub * 8 + k] = dg[k];
    }
    __syncthreads();

    float* dg_out = is_k ? v.dgamma_k_f32_io : v.dgamma_q_f32_io;
    if (dg_out != nullptr && tid < kHeadDim) {
        float acc = 0.0F;
#pragma unroll
        for (int rl = 0; rl < 16; ++rl) {
            acc += s_dg[rl][tid];
        }
        atomicAdd(dg_out + static_cast<Sz>(h * kHeadDim + tid), acc);
    }
}

}  // namespace hydra3::v72
