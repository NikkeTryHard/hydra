#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "detail/attn_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/g4/attn_bwd_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

using namespace detail;

#if HYDRA3_SM120A_MXFP8
template <int D, int H, bool kAccBias, bool kGated>
__device__ __forceinline__ void attn_bwd_qkv_fp8_impl(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    const __nv_bfloat16* __restrict__ dout,
    const float* __restrict__ gate_probs,
    const float* __restrict__ lse,
    std::uint8_t* __restrict__ dqkv_fp8,
    float* __restrict__ dqkv_bias_grad_f32,
    const float* __restrict__ d_inv_dqkv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float* __restrict__ dz_out,
    float* __restrict__ d_b_gate_f32,
    float scale
) {
    constexpr int W = H * D;
    constexpr int S = 39;
    constexpr int kPad = 48;
    constexpr int kNTiles = 5;
    constexpr int kHeadU4 = D / 16;  // 2 for D=32, 4 for D=64
    constexpr int kWidthU4 = W / 16;  // 8 for W=128, 32 for W=512
    constexpr int kHeadBfU4 = D / 8;  // 4 for D=32, 8 for D=64
    constexpr int kWidthBfU4 = W / 8;  // 16 for W=128, 64 for W=512
    constexpr int kKSteps = D / 32;  // 1 for D=32, 2 for D=64
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr std::uint32_t kUnitSf = 0x7F7F7F7FU;
    constexpr std::uint32_t kSfaP = 0x77777777U;  // ue8m0(119) = 2^-8
    static_assert((D == 32 && H == 4) || (D == 64 && H == 8), "supported FP8 bwd geometry");

    struct alignas(128) AttnBwdFp8Smem {
        std::uint8_t sq[kPad * D];

        union {
            std::uint8_t sk[kPad * D];
            std::uint8_t sdo[kPad * D];
            std::uint8_t out_u8[kPad * D];
        } s1;

        union {
            std::uint8_t sv[kPad * D];
            std::uint8_t sp[kPad * kPad];  // 48B stride = 12 banks -> conflict-free unswizzled
            std::uint8_t sds[kPad * kPad];
            std::uint8_t out_u8[kPad * D];
        } s2;

        float sb[kAccBias ? 3 : 1][kAccBias ? 3 : 1][kAccBias ? D : 1];
        float smax_do[3];
        float smax_ds[3];
        float s_dbg[kGated ? 3 : 1];
    };

    __shared__ AttnBwdFp8Smem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2;
    const int g_col = lane & 3;
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_u4 = h * kHeadU4;
    const int h_bf_u4 = h * kHeadBfU4;

    const std::size_t qkv_batch_bytes =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * 3 * W);
    const auto* qkv_u4 = reinterpret_cast<const uint4*>(qkv_fp8 + qkv_batch_bytes);
    const auto* do_u4 = reinterpret_cast<const uint4*>(dout) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * kWidthBfU4) +
        static_cast<std::size_t>(h_bf_u4);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Cooperative load of Q, K, V into XOR-swizzled SMEM.
#pragma unroll
    for (int i = tid; i < kPad * kHeadU4; i += 96) {
        const int r = i / kHeadU4;
        const int ch = i & (kHeadU4 - 1);
        const int dst_off = r * D + swiz_fp8_d<D>(r, ch) * 16;
        if (r < S) {
            const std::size_t base = static_cast<std::size_t>(r * 3 * kWidthU4 + h_u4 + ch);
            *reinterpret_cast<uint4*>(smem.sq + dst_off) = qkv_u4[base];
            *reinterpret_cast<uint4*>(smem.s1.sk + dst_off) =
                qkv_u4[base + static_cast<std::size_t>(kWidthU4)];
            *reinterpret_cast<uint4*>(smem.s2.sv + dst_off) =
                qkv_u4[base + static_cast<std::size_t>(2 * kWidthU4)];
        } else {
            *reinterpret_cast<uint4*>(smem.sq + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.s1.sk + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.s2.sv + dst_off) = zero4;
        }
    }

    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;

    // For D=32, prefetch BF16 dO into 8 regs before Barrier 1 (saves 1 barrier).
    // For D=64, defer BF16 dO load until after Q@K^T frees qa[2][4] to keep <= 88R, STACK: 0.
    uint4 do0_pre = zero4;
    uint4 do1_pre = zero4;
    if constexpr (D == 32) {
        do0_pre = (r0 < S) ? do_u4[static_cast<std::size_t>(r0 * kWidthBfU4 + g_col)] : zero4;
        do1_pre = (r1 < S) ? do_u4[static_cast<std::size_t>(r1 * kWidthBfU4 + g_col)] : zero4;
        const float do_wmax = warp_max_attn(fmaxf(amax_bf16x8(do0_pre), amax_bf16x8(do1_pre)));
        if (lane == 0) {
            smem.smax_do[warp] = do_wmax;
        }
    }

    __syncthreads();  // Barrier 1: Q, K, V (and smax_do for D=32) ready

    const float qkv_s = *d_qkv_scale;
    const float scale_log2e = (qkv_s * qkv_s) * scale * kLog2e;
    const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(S);
    // Offset LSE by -8 in log2 space so exp2 directly emits P * 256.0f.
    const float lse0_m8 =
        (r0 < S) ? (lse[lse_base + static_cast<std::size_t>(r0)] * kLog2e - 8.0f) : 0.0f;
    const float lse1_m8 =
        (r1 < S) ? (lse[lse_base + static_cast<std::size_t>(r1)] * kLog2e - 8.0f) : 0.0f;

    // 2. Q @ K^T -> P * 256 via full-rate MXFP8 m16n8k32.
    float p_reg[kNTiles][4];
    const int k_ld_r_off = lane & 7;
    const int k_ld_ch_lo = (lane >> 3) & 1;
    {
        std::uint32_t qa[kKSteps][4];
        const int qr = q_base_r + (lane & 15);
        const int qch_lo = lane >> 4;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            ldmatrix_x4(
                qa[kk][0],
                qa[kk][1],
                qa[kk][2],
                qa[kk][3],
                smem.sq + qr * D + swiz_fp8_d<D>(qr, kk * 2 + qch_lo) * 16
            );
        }
#pragma unroll
        for (int t = 0; t < kNTiles; ++t) {
            p_reg[t][0] = 0.0f;
            p_reg[t][1] = 0.0f;
            p_reg[t][2] = 0.0f;
            p_reg[t][3] = 0.0f;
            const int kr = t * 8 + k_ld_r_off;
#pragma unroll
            for (int kk = 0; kk < kKSteps; ++kk) {
                std::uint32_t b0 = 0U;
                std::uint32_t b1 = 0U;
                ldmatrix_x2(
                    b0,
                    b1,
                    smem.s1.sk + kr * D + swiz_fp8_d<D>(kr, kk * 2 + k_ld_ch_lo) * 16
                );
                mma_mxfp8_m16n8k32_e4m3(
                    p_reg[t][0],
                    p_reg[t][1],
                    p_reg[t][2],
                    p_reg[t][3],
                    qa[kk][0],
                    qa[kk][1],
                    qa[kk][2],
                    qa[kk][3],
                    b0,
                    b1,
                    kUnitSf,
                    kUnitSf
                );
            }
            if (t < 4) {
                p_reg[t][0] = (r0 < S) ? fast_exp2f(p_reg[t][0] * scale_log2e - lse0_m8) : 0.0f;
                p_reg[t][1] = (r0 < S) ? fast_exp2f(p_reg[t][1] * scale_log2e - lse0_m8) : 0.0f;
                p_reg[t][2] = (r1 < S) ? fast_exp2f(p_reg[t][2] * scale_log2e - lse1_m8) : 0.0f;
                p_reg[t][3] = (r1 < S) ? fast_exp2f(p_reg[t][3] * scale_log2e - lse1_m8) : 0.0f;
            } else {
                const int col0 = t * 8 + g_col * 2;
                const int col1 = col0 + 1;
                p_reg[t][0] =
                    (r0 < S && col0 < S) ? fast_exp2f(p_reg[t][0] * scale_log2e - lse0_m8) : 0.0f;
                p_reg[t][1] =
                    (r0 < S && col1 < S) ? fast_exp2f(p_reg[t][1] * scale_log2e - lse0_m8) : 0.0f;
                p_reg[t][2] =
                    (r1 < S && col0 < S) ? fast_exp2f(p_reg[t][2] * scale_log2e - lse1_m8) : 0.0f;
                p_reg[t][3] =
                    (r1 < S && col1 < S) ? fast_exp2f(p_reg[t][3] * scale_log2e - lse1_m8) : 0.0f;
            }
        }
    }

    // 3. Quantize BF16 dY (per-head ue8m0 E4M3) once and compute dP_raw = dY @ V^T.
    uint2 do0_q[kKSteps];
    uint2 do1_q[kKSteps];
    std::uint32_t sfa_do = kUnitSf;
    if constexpr (D == 32) {
        const float do_hmax = fmaxf(smem.smax_do[0], fmaxf(smem.smax_do[1], smem.smax_do[2]));
        std::uint32_t sf_do_u = 127U;
        float inv_do = 0.0f;
        compute_ue8m0_e4m3(do_hmax, sf_do_u, inv_do);
        sfa_do = splat_u8_to_u32(sf_do_u);
        do0_q[0] = quant_bf16x8_to_e4m3x8(do0_pre, inv_do);
        do1_q[0] = quant_bf16x8_to_e4m3x8(do1_pre, inv_do);
    } else {
        (void)do0_pre;
        (void)do1_pre;
        const uint4 d0_0 =
            (r0 < S) ? do_u4[static_cast<std::size_t>(r0 * kWidthBfU4 + g_col)] : zero4;
        const uint4 d1_0 =
            (r1 < S) ? do_u4[static_cast<std::size_t>(r1 * kWidthBfU4 + g_col)] : zero4;
        const uint4 d0_1 =
            (r0 < S) ? do_u4[static_cast<std::size_t>(r0 * kWidthBfU4 + 4 + g_col)] : zero4;
        const uint4 d1_1 =
            (r1 < S) ? do_u4[static_cast<std::size_t>(r1 * kWidthBfU4 + 4 + g_col)] : zero4;
        const float do_wmax = warp_max_attn(fmaxf(
            fmaxf(amax_bf16x8(d0_0), amax_bf16x8(d1_0)),
            fmaxf(amax_bf16x8(d0_1), amax_bf16x8(d1_1))
        ));
        if (lane == 0) {
            smem.smax_do[warp] = do_wmax;
        }
        __syncthreads();  // Barrier 1b (D=64): smax_do ready
        const float do_hmax = fmaxf(smem.smax_do[0], fmaxf(smem.smax_do[1], smem.smax_do[2]));
        std::uint32_t sf_do_u = 127U;
        float inv_do = 0.0f;
        compute_ue8m0_e4m3(do_hmax, sf_do_u, inv_do);
        sfa_do = splat_u8_to_u32(sf_do_u);
        do0_q[0] = quant_bf16x8_to_e4m3x8(d0_0, inv_do);
        do1_q[0] = quant_bf16x8_to_e4m3x8(d1_0, inv_do);
        do0_q[1] = quant_bf16x8_to_e4m3x8(d0_1, inv_do);
        do1_q[1] = quant_bf16x8_to_e4m3x8(d1_1, inv_do);
    }

    float dp_reg[kNTiles][4];
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        dp_reg[t][0] = 0.0f;
        dp_reg[t][1] = 0.0f;
        dp_reg[t][2] = 0.0f;
        dp_reg[t][3] = 0.0f;
    }
    // Outer loop over K-halves keeps A-fragment shuffle registers to 4 regs total.
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        std::uint32_t fa0 = 0U;
        std::uint32_t fa1 = 0U;
        std::uint32_t fa2 = 0U;
        std::uint32_t fa3 = 0U;
        shuffle_e4m3x8_to_m16n8k32_a(lane, do0_q[kk], do1_q[kk], fa0, fa1, fa2, fa3);
#pragma unroll
        for (int t = 0; t < kNTiles; ++t) {
            const int vr = t * 8 + k_ld_r_off;
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            ldmatrix_x2(b0, b1, smem.s2.sv + vr * D + swiz_fp8_d<D>(vr, kk * 2 + k_ld_ch_lo) * 16);
            mma_mxfp8_m16n8k32_e4m3(
                dp_reg[t][0],
                dp_reg[t][1],
                dp_reg[t][2],
                dp_reg[t][3],
                fa0,
                fa1,
                fa2,
                fa3,
                b0,
                b1,
                sfa_do,
                kUnitSf
            );
        }
    }

    float dot0 = 0.0f;
    float dot1 = 0.0f;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        dot0 += p_reg[t][0] * dp_reg[t][0] + p_reg[t][1] * dp_reg[t][1];
        dot1 += p_reg[t][2] * dp_reg[t][2] + p_reg[t][3] * dp_reg[t][3];
    }
    dot0 += __shfl_xor_sync(kFullMask, dot0, 1);
    dot0 += __shfl_xor_sync(kFullMask, dot0, 2);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 1);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 2);
    dot0 *= (1.0f / 256.0f);
    dot1 *= (1.0f / 256.0f);

    // Fused division-free G1 gate backward:
    //   dg_i = <dY_i, (PV)_i> = sum_j P_ij * (dY @ V^T)_ij = dot_raw_i * qkv_s
    //   dz_i = dg_i * g_i * (1 - g_i)
    //   dS_ij = g_i * P_ij * (dP_raw_ij - dot_raw_i),  dV = (diag(g) * P)^T @ dY
    float g0 = 1.0f;
    float g1 = 1.0f;
    if constexpr (kGated) {
        const std::size_t g_batch = static_cast<std::size_t>(b) * static_cast<std::size_t>(S * H);
        g0 = (r0 < S) ? gate_probs[g_batch + static_cast<std::size_t>(r0 * H + h)] : 0.0f;
        g1 = (r1 < S) ? gate_probs[g_batch + static_cast<std::size_t>(r1 * H + h)] : 0.0f;
        float dbg_local = 0.0f;
        if (g_col == 0) {
            if (r0 < S) {
                const float dz0 = (dot0 * qkv_s) * g0 * (1.0f - g0);
                if (dz_out != nullptr) {
                    dz_out[g_batch + static_cast<std::size_t>(r0 * H + h)] = dz0;
                }
                dbg_local += dz0;
            }
            if (r1 < S) {
                const float dz1 = (dot1 * qkv_s) * g1 * (1.0f - g1);
                if (dz_out != nullptr) {
                    dz_out[g_batch + static_cast<std::size_t>(r1 * H + h)] = dz1;
                }
                dbg_local += dz1;
            }
        }
        // Warp-convergent reduction across the 8 g_col == 0 lanes (0,4,8,..,28).
        dbg_local += __shfl_xor_sync(kFullMask, dbg_local, 4);
        dbg_local += __shfl_xor_sync(kFullMask, dbg_local, 8);
        dbg_local += __shfl_xor_sync(kFullMask, dbg_local, 16);
        if (lane == 0) {
            smem.s_dbg[warp] = dbg_local;
        }
    } else {
        (void)gate_probs;
        (void)dz_out;
        (void)d_b_gate_f32;
    }

    float ds_wmax = 0.0f;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        if constexpr (kGated) {
            dp_reg[t][0] = g0 * p_reg[t][0] * (dp_reg[t][0] - dot0);
            dp_reg[t][1] = g0 * p_reg[t][1] * (dp_reg[t][1] - dot0);
            dp_reg[t][2] = g1 * p_reg[t][2] * (dp_reg[t][2] - dot1);
            dp_reg[t][3] = g1 * p_reg[t][3] * (dp_reg[t][3] - dot1);
        } else {
            dp_reg[t][0] = p_reg[t][0] * (dp_reg[t][0] - dot0);
            dp_reg[t][1] = p_reg[t][1] * (dp_reg[t][1] - dot0);
            dp_reg[t][2] = p_reg[t][2] * (dp_reg[t][2] - dot1);
            dp_reg[t][3] = p_reg[t][3] * (dp_reg[t][3] - dot1);
        }
        ds_wmax = fmaxf(
            ds_wmax,
            fmaxf(
                fmaxf(fabsf(dp_reg[t][0]), fabsf(dp_reg[t][1])),
                fmaxf(fabsf(dp_reg[t][2]), fabsf(dp_reg[t][3]))
            )
        );
    }
    ds_wmax = warp_max_attn(ds_wmax);
    if (lane == 0) {
        smem.smax_ds[warp] = ds_wmax;
    }

    // Pack P * 256 (or g * P * 256 when kGated) directly into pa registers.
    std::uint32_t pa00 = 0U;
    std::uint32_t pa01 = 0U;
    std::uint32_t pa02 = 0U;
    std::uint32_t pa03 = 0U;
    std::uint32_t pa10 = 0U;
    std::uint32_t pa11 = 0U;
    pack_5tiles_to_m16n8k32_fp8<kGated>(lane, p_reg, g0, g1, pa00, pa01, pa02, pa03, pa10, pa11);

    __syncthreads();  // Barrier 2: sv dead, smax_ds and s_dbg ready

    if constexpr (kGated) {
        if (tid == 0 && d_b_gate_f32 != nullptr) {
            const float dbg_tot = smem.s_dbg[0] + smem.s_dbg[1] + smem.s_dbg[2];
            if (dbg_tot != 0.0f) {
                atomicAdd(&d_b_gate_f32[h], dbg_tot);
            }
        }
    }

    const float ds_hmax = fmaxf(smem.smax_ds[0], fmaxf(smem.smax_ds[1], smem.smax_ds[2]));
    std::uint32_t sf_ds_u = 127U;
    float inv_ds = 0.0f;
    compute_ue8m0_e4m3(ds_hmax, sf_ds_u, inv_ds);
    const std::uint32_t sfa_ds = splat_u8_to_u32(sf_ds_u);

    std::uint32_t dsa00 = 0U;
    std::uint32_t dsa01 = 0U;
    std::uint32_t dsa02 = 0U;
    std::uint32_t dsa03 = 0U;
    std::uint32_t dsa10 = 0U;
    std::uint32_t dsa11 = 0U;
    pack_5tiles_to_m16n8k32_fp8<
        true>(lane, dp_reg, inv_ds, inv_ds, dsa00, dsa01, dsa02, dsa03, dsa10, dsa11);

    const float dq_k_mult = (qkv_s * qkv_s) * scale * (1.0f / 256.0f);
    const float inv_dqkv = *d_inv_dqkv_scale;
    const float inv_dqk = inv_dqkv * dq_k_mult;
    float local_max_dv = 0.0f;
    float local_max_dqk = 0.0f;

    auto acc_bias = [&](int comp, int col, float o0, float o1, float o2, float o3) {
        if constexpr (kAccBias) {
            float ve = o0 + o2;
            float vo = o1 + o3;
            ve += __shfl_xor_sync(kFullMask, ve, 4);
            ve += __shfl_xor_sync(kFullMask, ve, 8);
            ve += __shfl_xor_sync(kFullMask, ve, 16);
            vo += __shfl_xor_sync(kFullMask, vo, 4);
            vo += __shfl_xor_sync(kFullMask, vo, 8);
            vo += __shfl_xor_sync(kFullMask, vo, 16);
            if (g_row == 0) {
                smem.sb[comp][warp][col] = ve;
                smem.sb[comp][warp][col + 1] = vo;
            }
        } else {
            (void)comp;
            (void)col;
            (void)o0;
            (void)o1;
            (void)o2;
            (void)o3;
        }
    };
    auto stage_tile =
        [&](std::uint8_t* s_u8, int tj, float o0, float o1, float o2, float o3, bool is_dqk) {
            const float m = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
            if (is_dqk) {
                local_max_dqk = fmaxf(local_max_dqk, m);
            } else {
                local_max_dv = fmaxf(local_max_dv, m);
            }
            const float q_inv = is_dqk ? inv_dqk : inv_dqkv;
            const std::uint32_t p01 =
                static_cast<std::uint32_t>(pack_fp8x2_e5m2(o0 * q_inv, o1 * q_inv));
            const std::uint32_t p23 =
                static_cast<std::uint32_t>(pack_fp8x2_e5m2(o2 * q_inv, o3 * q_inv));
            const std::uint32_t peer01 = __shfl_xor_sync(kFullMask, p01, 1);
            const std::uint32_t peer23 = __shfl_xor_sync(kFullMask, p23, 1);
            if ((lane & 1) == 0) {
                const int c_byte = tj * 8 + g_col * 2;
                const int out_ch = c_byte >> 4;
                const int in_ch = c_byte & 15;
                *reinterpret_cast<std::uint32_t*>(
                    s_u8 + r0 * D + swiz_fp8_d<D>(r0, out_ch) * 16 + in_ch
                ) = p01 | (peer01 << 16U);
                *reinterpret_cast<std::uint32_t*>(
                    s_u8 + r1 * D + swiz_fp8_d<D>(r1, out_ch) * 16 + in_ch
                ) = p23 | (peer23 << 16U);
            }
        };
    const std::size_t dqkv_base = qkv_batch_bytes + static_cast<std::size_t>(h * D);
    auto store_comp = [&](const std::uint8_t* s_u8, int comp) {
        __syncwarp();
        auto* dst = dqkv_fp8 + dqkv_base + static_cast<std::size_t>(comp * W);
#pragma unroll
        for (int idx = lane; idx < 16 * kHeadU4; idx += 32) {
            const int r_st = q_base_r + (idx / kHeadU4);
            const int ch_st = idx & (kHeadU4 - 1);
            if (r_st < S) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    s_u8 + r_st * D + swiz_fp8_d<D>(r_st, ch_st) * 16
                );
                *reinterpret_cast<uint4*>(
                    dst + static_cast<std::size_t>(r_st * 3 * W + ch_st * 16)
                ) = v;
            }
        }
    };

    auto run_bwd_gemm_comp = [&](const std::uint8_t* s_b,
                                 std::uint8_t* s_stage,
                                 std::uint32_t a00,
                                 std::uint32_t a01,
                                 std::uint32_t a02,
                                 std::uint32_t a03,
                                 std::uint32_t a10,
                                 std::uint32_t a11,
                                 std::uint32_t sfa,
                                 std::uint32_t sfb,
                                 int comp,
                                 bool is_dqk) {
#pragma unroll 1
        for (int ch = 0; ch < kHeadU4; ++ch) {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
            {
                std::uint32_t b0v = 0U, b1v = 0U, b2v = 0U, b3v = 0U;
                ldmatrix_m16n16_x2_trans_b8(
                    b0v,
                    b1v,
                    b2v,
                    b3v,
                    s_b + lane * D + swiz_fp8_d<D>(lane, ch) * 16
                );
                mma_mxfp8_m16n8k32_e4m3(o0, o1, o2, o3, a00, a01, a02, a03, b0v, b2v, sfa, sfb);
                mma_mxfp8_m16n8k32_e4m3(o4, o5, o6, o7, a00, a01, a02, a03, b1v, b3v, sfa, sfb);
            }
            {
                std::uint32_t b0v = 0U, b1v = 0U;
                const int br = 32 + (lane & 15);
                ldmatrix_m16n16_x1_trans_b8(b0v, b1v, s_b + br * D + swiz_fp8_d<D>(br, ch) * 16);
                mma_mxfp8_m16n8k32_e4m3(o0, o1, o2, o3, a10, a11, 0U, 0U, b0v, 0U, sfa, sfb);
                mma_mxfp8_m16n8k32_e4m3(o4, o5, o6, o7, a10, a11, 0U, 0U, b1v, 0U, sfa, sfb);
            }
            stage_tile(s_stage, ch * 2 + 0, o0, o1, o2, o3, is_dqk);
            stage_tile(s_stage, ch * 2 + 1, o4, o5, o6, o7, is_dqk);
            acc_bias(comp, (ch * 2 + 0) * 8 + g_col * 2, o0, o1, o2, o3);
            acc_bias(comp, (ch * 2 + 1) * 8 + g_col * 2, o4, o5, o6, o7);
        }
        store_comp(s_stage, comp);
    };

    // 4. dQ = dS @ K -> stage in s2, store comp 0.
    run_bwd_gemm_comp(
        smem.s1.sk,
        smem.s2.out_u8,
        dsa00,
        dsa01,
        dsa02,
        dsa03,
        dsa10,
        dsa11,
        sfa_ds,
        kUnitSf,
        0,
        true
    );

    __syncthreads();  // Barrier 3: sk dead, s2 dead

    // Store quantized dY from registers into s1.sdo and stage P (or g*P) into s2.sp.
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const int do_ch = kk * 2 + (g_col >> 1);
        const int do_inch = (g_col & 1) * 8;
        *reinterpret_cast<uint2*>(smem.s1.sdo + r0 * D + swiz_fp8_d<D>(r0, do_ch) * 16 + do_inch) =
            do0_q[kk];
        *reinterpret_cast<uint2*>(smem.s1.sdo + r1 * D + swiz_fp8_d<D>(r1, do_ch) * 16 + do_inch) =
            do1_q[kk];
    }
    const int st_r = q_base_r + (lane & 15);
    const int st_ch = lane >> 4;
    stmatrix_x4(smem.s2.sp + st_r * kPad + st_ch * 16, pa00, pa01, pa02, pa03);
    stmatrix_x2(smem.s2.sp + st_r * kPad + 32, pa10, pa11);

    __syncthreads();  // Barrier 4: sdo and sp ready

    // 5. Load P^T (or (diag(g)*P)^T) and compute dV = P^T @ dY -> stage in s2, store comp 2.
    ldmatrix_m16n16_x2_trans_b8(pa00, pa01, pa02, pa03, smem.s2.sp + lane * kPad + warp * 16);
    ldmatrix_m16n16_x1_trans_b8(pa10, pa11, smem.s2.sp + (32 + (lane & 15)) * kPad + warp * 16);

    __syncthreads();  // Barrier 5: sp dead, s2 free for dV staging

    run_bwd_gemm_comp(
        smem.s1.sdo,
        smem.s2.out_u8,
        pa00,
        pa01,
        pa02,
        pa03,
        pa10,
        pa11,
        kSfaP,
        sfa_do,
        2,
        false
    );

    __syncthreads();  // Barrier 6: sdo dead, s2 dead

    stmatrix_x4(smem.s2.sds + st_r * kPad + st_ch * 16, dsa00, dsa01, dsa02, dsa03);
    stmatrix_x2(smem.s2.sds + st_r * kPad + 32, dsa10, dsa11);

    __syncthreads();  // Barrier 7: sds ready

    // 6. Load dS^T and compute dK = dS^T @ Q -> stage in s1, store comp 1.
    ldmatrix_m16n16_x2_trans_b8(dsa00, dsa01, dsa02, dsa03, smem.s2.sds + lane * kPad + warp * 16);
    ldmatrix_m16n16_x1_trans_b8(dsa10, dsa11, smem.s2.sds + (32 + (lane & 15)) * kPad + warp * 16);
    run_bwd_gemm_comp(
        smem.sq,
        smem.s1.out_u8,
        dsa00,
        dsa01,
        dsa02,
        dsa03,
        dsa10,
        dsa11,
        sfa_ds,
        kUnitSf,
        1,
        true
    );

    // Flush all 3 QKV bias gradient components in parallel via vectorized L2 reduction.
    if constexpr (kAccBias) {
        __syncthreads();
        const float mult = (warp == 2) ? 1.0f : dq_k_mult;
#pragma unroll
        for (int col = lane; col < D; col += 32) {
            const float tot = smem.sb[warp][0][col] + smem.sb[warp][1][col] + smem.sb[warp][2][col];
            const float v = tot * mult;
            const float v_odd = __shfl_xor_sync(kFullMask, v, 1);
            if ((lane & 1) == 0) {
                red_global_add_v2_f32_attn(&dqkv_bias_grad_f32[warp * W + h * D + col], v, v_odd);
            }
        }
    } else {
        (void)dqkv_bias_grad_f32;
    }
    if (d_amax_cur != nullptr) {
        float local_max = fmaxf(local_max_dv, local_max_dqk * dq_k_mult);
        local_max = warp_max_attn(local_max);
        if (lane == 0) {
            atomic_max_amax_u32(d_amax_cur, local_max);
        }
    }
}
#endif

// Blackwell sm_120a FP8-input / FP8-output attention backward kernel for
// H = 4, D = 32, S = 39 (symbol pinned by hydra3_nn_zero_spill).
template <bool kAccBias>
__global__ void __launch_bounds__(96, 8) attn_bwd_qkv_fp8_d32_h4_kernel(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    const __nv_bfloat16* __restrict__ dout,
    const float* __restrict__ lse,
    std::uint8_t* __restrict__ dqkv_fp8,
    float* __restrict__ dqkv_bias_grad_f32,
    const float* __restrict__ d_inv_dqkv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float scale
) {
#if HYDRA3_SM120A_MXFP8
    attn_bwd_qkv_fp8_impl<32, 4, kAccBias, false>(
        qkv_fp8,
        d_qkv_scale,
        dout,
        nullptr,
        lse,
        dqkv_fp8,
        dqkv_bias_grad_f32,
        d_inv_dqkv_scale,
        d_amax_cur,
        nullptr,
        nullptr,
        scale
    );
#else
    (void)qkv_fp8;
    (void)d_qkv_scale;
    (void)dout;
    (void)lse;
    (void)dqkv_fp8;
    (void)dqkv_bias_grad_f32;
    (void)d_inv_dqkv_scale;
    (void)d_amax_cur;
    (void)scale;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

// Blackwell sm_120a FP8-input / FP8-output attention backward kernel for
// D=64/H=8 (and gated D=32/H=4) at S=39 with optional fused division-free G1
// gate backward (11.3 KiB static SMEM for D=64, <= 80R, 8 CTAs/SM, STACK: 0).
template <int D, int H, bool kAccBias, bool kGated>
__global__ void __launch_bounds__(96, 8) attn_bwd_qkv_fp8_g1_kernel(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    const __nv_bfloat16* __restrict__ dout,
    const float* __restrict__ gate_probs,
    const float* __restrict__ lse,
    std::uint8_t* __restrict__ dqkv_fp8,
    float* __restrict__ dqkv_bias_grad_f32,
    const float* __restrict__ d_inv_dqkv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float* __restrict__ dz_out,
    float* __restrict__ d_b_gate_f32,
    float scale
) {
#if HYDRA3_SM120A_MXFP8
    attn_bwd_qkv_fp8_impl<D, H, kAccBias, kGated>(
        qkv_fp8,
        d_qkv_scale,
        dout,
        gate_probs,
        lse,
        dqkv_fp8,
        dqkv_bias_grad_f32,
        d_inv_dqkv_scale,
        d_amax_cur,
        dz_out,
        d_b_gate_f32,
        scale
    );
#else
    (void)qkv_fp8;
    (void)d_qkv_scale;
    (void)dout;
    (void)gate_probs;
    (void)lse;
    (void)dqkv_fp8;
    (void)dqkv_bias_grad_f32;
    (void)d_inv_dqkv_scale;
    (void)d_amax_cur;
    (void)dz_out;
    (void)d_b_gate_f32;
    (void)scale;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

template <int D, int H, bool kAcc, bool kGate>
void dispatch_attn_bwd_fp8_g1(
    unsigned int grid,
    cudaStream_t stream,
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    const __nv_bfloat16* d_y_bf16,
    const float* gate_probs,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    float* dqkv_bias_grad_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* dz_out,
    float* d_b_gate_f32,
    float scale
) {
    attn_bwd_qkv_fp8_g1_kernel<D, H, kAcc, kGate><<<grid, 96, 0, stream>>>(
        qkv_fp8,
        d_qkv_scale,
        d_y_bf16,
        kGate ? gate_probs : nullptr,
        lse,
        dqkv_fp8,
        kAcc ? dqkv_bias_grad_f32 : nullptr,
        d_inv_scale,
        d_amax_cur,
        kGate ? dz_out : nullptr,
        kGate ? d_b_gate_f32 : nullptr,
        scale
    );
}

}  // namespace

void launch_attn_bwd_qkv_fp8_e4m3_g1_to_fp8_e5m2(
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    const __nv_bfloat16* d_y_bf16,
    const float* gate_probs,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* dz_out,
    float* d_b_gate_f32,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32
) {
    if (batch <= 0) {
        return;
    }
    if (!sm120a_ffn_fused_available()) {
        throw std::runtime_error("FP8 QKV attention backward requires sm_120a");
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool acc_bias = (dqkv_bias_grad_f32 != nullptr);
    const bool gated = (gate_probs != nullptr);

    if (query_device_profile().is_g4 && seq_len == 39 && heads == 8 && head_dim == 64) {
        const AttnBwdFp8G4Params g4_p{
            qkv_fp8,
            d_qkv_scale,
            d_y_bf16,
            gate_probs,
            lse,
            dqkv_fp8,
            dqkv_bias_grad_f32,
            d_inv_scale,
            d_amax_cur,
            dz_out,
            d_b_gate_f32,
            batch,
            scale
        };
        if (launch_attn_bwd_qkv_fp8_g1_g4(g4_p, stream)) {
            return;
        }
    }
    using DispatchFn = decltype(&dispatch_attn_bwd_fp8_g1<64, 8, true, true>);
    DispatchFn fn = nullptr;
    if (seq_len == 39 && heads == 8 && head_dim == 64) {
        fn = acc_bias ? (gated ? &dispatch_attn_bwd_fp8_g1<64, 8, true, true>
                               : &dispatch_attn_bwd_fp8_g1<64, 8, true, false>)
                      : (gated ? &dispatch_attn_bwd_fp8_g1<64, 8, false, true>
                               : &dispatch_attn_bwd_fp8_g1<64, 8, false, false>);
    } else if (seq_len == 39 && heads == 4 && head_dim == 32) {
        if (gated) {
            fn = acc_bias ? &dispatch_attn_bwd_fp8_g1<32, 4, true, true>
                          : &dispatch_attn_bwd_fp8_g1<32, 4, false, true>;
        } else {
            auto launch_d32 = [&](auto acc_tag) {
                constexpr bool kAcc = decltype(acc_tag)::value;
                attn_bwd_qkv_fp8_d32_h4_kernel<kAcc><<<grid, 96, 0, stream>>>(
                    qkv_fp8,
                    d_qkv_scale,
                    d_y_bf16,
                    lse,
                    dqkv_fp8,
                    kAcc ? dqkv_bias_grad_f32 : nullptr,
                    d_inv_scale,
                    d_amax_cur,
                    scale
                );
            };
            acc_bias ? launch_d32(std::true_type{}) : launch_d32(std::false_type{});
        }
    } else {
        throw std::invalid_argument("Unsupported FP8-input attention backward geometry");
    }
    if (fn != nullptr) {
        fn(grid,
           stream,
           qkv_fp8,
           d_qkv_scale,
           d_y_bf16,
           gate_probs,
           lse,
           dqkv_fp8,
           dqkv_bias_grad_f32,
           d_inv_scale,
           d_amax_cur,
           dz_out,
           d_b_gate_f32,
           scale);
    }
}

void launch_attn_bwd_qkv_fp8_e4m3_to_fp8_e5m2(
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    const __nv_bfloat16* dout,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32
) {
    launch_attn_bwd_qkv_fp8_e4m3_g1_to_fp8_e5m2(
        qkv_fp8,
        d_qkv_scale,
        dout,
        nullptr,
        lse,
        dqkv_fp8,
        d_inv_scale,
        d_amax_cur,
        nullptr,
        nullptr,
        batch,
        seq_len,
        heads,
        head_dim,
        stream,
        dqkv_bias_grad_f32
    );
}

}  // namespace hydra3::kernels
