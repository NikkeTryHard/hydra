#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using namespace detail;

// Blackwell sm_120a FP8-input / FP8-output attention backward kernel for
// H = 4, D = 32, S = 39. Reads FP8 E4M3 QKV, BF16 dO, and FP32 LSE, runs all
// five backward GEMMs on full-rate MXFP8 m16n8k32 with per-head ue8m0 block
// scaling on dO and dS, and writes FP8 E5M2 dQKV plus optional FP32 bias grads.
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
    constexpr int H = 4;
    constexpr int D = 32;
    constexpr int W = H * D;
    constexpr int S = 39;
    constexpr int kPad = 48;
    constexpr int kNTiles = 5;
    constexpr int kWidthU4 = W / 16;  // 8 uint4s (FP8)
    constexpr int kWidthBfU4 = W / 8;  // 16 uint4s (BF16)
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr std::uint32_t kUnitSf = 0x7F7F7F7FU;
    constexpr std::uint32_t kSfaP = 0x77777777U;  // ue8m0(119) = 2^-8

    auto swiz_fp8 = [](int r, int ch) -> int {
        return ch ^ ((r >> 2) & 1);
    };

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
    };

    __shared__ AttnBwdFp8Smem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2;
    const int g_col = lane & 3;
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh >> 2;
    const int h = bh & 3;
    const int h_u4 = h * 2;
    const int h_bf_u4 = h * 4;

    const std::size_t qkv_batch_bytes =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * 3 * W);
    const auto* qkv_u4 = reinterpret_cast<const uint4*>(qkv_fp8 + qkv_batch_bytes);
    const auto* do_u4 = reinterpret_cast<const uint4*>(dout) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * kWidthBfU4) + h_bf_u4;
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Single-pass load of Q, K, V plus this warp's 16 rows of BF16 dO.
    {
        const int r = tid >> 1;
        const int ch = tid & 1;
        const int dst_off = r * D + swiz_fp8(r, ch) * 16;
        if (r < S) {
            const std::size_t base = static_cast<std::size_t>(r * 3 * kWidthU4 + h_u4 + ch);
            *reinterpret_cast<uint4*>(smem.sq + dst_off) = qkv_u4[base];
            *reinterpret_cast<uint4*>(smem.s1.sk + dst_off) = qkv_u4[base + kWidthU4];
            *reinterpret_cast<uint4*>(smem.s2.sv + dst_off) = qkv_u4[base + 2 * kWidthU4];
        } else {
            *reinterpret_cast<uint4*>(smem.sq + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.s1.sk + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.s2.sv + dst_off) = zero4;
        }
    }

    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;
    const uint4 do0 = (r0 < S) ? do_u4[static_cast<std::size_t>(r0 * kWidthBfU4 + g_col)] : zero4;
    const uint4 do1 = (r1 < S) ? do_u4[static_cast<std::size_t>(r1 * kWidthBfU4 + g_col)] : zero4;
    const float do_wmax = warp_max_attn(fmaxf(amax_bf16x8(do0), amax_bf16x8(do1)));
    if (lane == 0) {
        smem.smax_do[warp] = do_wmax;
    }

    __syncthreads();  // Barrier 1: Q, K, V, smax(dO) ready

    const float qkv_s = *d_qkv_scale;
    const float scale_log2e = (qkv_s * qkv_s) * scale * kLog2e;
    const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(S);
    // Offset LSE by -8 in log2 space so exp2 directly emits P * 256.0f (zero extra FMULs).
    const float lse0_m8 =
        (r0 < S) ? (lse[lse_base + static_cast<std::size_t>(r0)] * kLog2e - 8.0f) : 0.0f;
    const float lse1_m8 =
        (r1 < S) ? (lse[lse_base + static_cast<std::size_t>(r1)] * kLog2e - 8.0f) : 0.0f;

    // 2. Q @ K^T -> P * 256 in 5 MXFP8 MMAs.
    std::uint32_t qa0, qa1, qa2, qa3;
    {
        const int qr = q_base_r + (lane & 15);
        const int qch = lane >> 4;
        ldmatrix_x4(qa0, qa1, qa2, qa3, smem.sq + qr * D + swiz_fp8(qr, qch) * 16);
    }
    float p_reg[kNTiles][4];
    const int k_ld_r_off = lane & 7;
    const int k_ld_ch = (lane >> 3) & 1;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        p_reg[t][0] = 0.0f;
        p_reg[t][1] = 0.0f;
        p_reg[t][2] = 0.0f;
        p_reg[t][3] = 0.0f;
        const int kr = t * 8 + k_ld_r_off;
        std::uint32_t b0, b1;
        ldmatrix_x2(b0, b1, smem.s1.sk + kr * D + swiz_fp8(kr, k_ld_ch) * 16);
        mma_mxfp8_m16n8k32_e4m3(
            p_reg[t][0],
            p_reg[t][1],
            p_reg[t][2],
            p_reg[t][3],
            qa0,
            qa1,
            qa2,
            qa3,
            b0,
            b1,
            kUnitSf,
            kUnitSf
        );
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

    // 3. Quantize dO (per-head ue8m0 E4M3) once and compute dP = dO @ V^T.
    const float do_hmax = fmaxf(smem.smax_do[0], fmaxf(smem.smax_do[1], smem.smax_do[2]));
    std::uint32_t sf_do_u = 127U;
    float inv_do = 0.0f;
    compute_ue8m0_e4m3(do_hmax, sf_do_u, inv_do);
    const std::uint32_t sfa_do = sf_do_u | (sf_do_u << 8U) | (sf_do_u << 16U) | (sf_do_u << 24U);
    const uint2 do0_q = quant_bf16x8_to_e4m3x8(do0, inv_do);
    const uint2 do1_q = quant_bf16x8_to_e4m3x8(do1, inv_do);
    {
        const int src0 = (lane & ~3) | (g_col >> 1);
        const int src1 = (lane & ~3) | 2 | (g_col >> 1);
        const bool odd = (g_col & 1) != 0;
        const std::uint32_t a0_lo = __shfl_sync(kFullMask, do0_q.x, src0);
        const std::uint32_t a0_hi = __shfl_sync(kFullMask, do0_q.y, src0);
        const std::uint32_t a1_lo = __shfl_sync(kFullMask, do1_q.x, src0);
        const std::uint32_t a1_hi = __shfl_sync(kFullMask, do1_q.y, src0);
        const std::uint32_t a2_lo = __shfl_sync(kFullMask, do0_q.x, src1);
        const std::uint32_t a2_hi = __shfl_sync(kFullMask, do0_q.y, src1);
        const std::uint32_t a3_lo = __shfl_sync(kFullMask, do1_q.x, src1);
        const std::uint32_t a3_hi = __shfl_sync(kFullMask, do1_q.y, src1);
        qa0 = odd ? a0_hi : a0_lo;
        qa1 = odd ? a1_hi : a1_lo;
        qa2 = odd ? a2_hi : a2_lo;
        qa3 = odd ? a3_hi : a3_lo;
    }

    float dp_reg[kNTiles][4];
    float dot0 = 0.0f;
    float dot1 = 0.0f;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        dp_reg[t][0] = 0.0f;
        dp_reg[t][1] = 0.0f;
        dp_reg[t][2] = 0.0f;
        dp_reg[t][3] = 0.0f;
        const int vr = t * 8 + k_ld_r_off;
        std::uint32_t b0, b1;
        ldmatrix_x2(b0, b1, smem.s2.sv + vr * D + swiz_fp8(vr, k_ld_ch) * 16);
        mma_mxfp8_m16n8k32_e4m3(
            dp_reg[t][0],
            dp_reg[t][1],
            dp_reg[t][2],
            dp_reg[t][3],
            qa0,
            qa1,
            qa2,
            qa3,
            b0,
            b1,
            sfa_do,
            kUnitSf
        );
        dot0 += p_reg[t][0] * dp_reg[t][0] + p_reg[t][1] * dp_reg[t][1];
        dot1 += p_reg[t][2] * dp_reg[t][2] + p_reg[t][3] * dp_reg[t][3];
    }
    dot0 += __shfl_xor_sync(kFullMask, dot0, 1);
    dot0 += __shfl_xor_sync(kFullMask, dot0, 2);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 1);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 2);
    dot0 *= (1.0f / 256.0f);
    dot1 *= (1.0f / 256.0f);

    float ds_wmax = 0.0f;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        dp_reg[t][0] = p_reg[t][0] * (dp_reg[t][0] - dot0);
        dp_reg[t][1] = p_reg[t][1] * (dp_reg[t][1] - dot0);
        dp_reg[t][2] = p_reg[t][2] * (dp_reg[t][2] - dot1);
        dp_reg[t][3] = p_reg[t][3] * (dp_reg[t][3] - dot1);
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

    // Pack P * 256 directly into pa registers (already prescaled by 256).
    std::uint32_t pa00 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(p_reg[0][0], p_reg[0][1]),
        pack_fp8x2_e4m3(p_reg[1][0], p_reg[1][1])
    );
    std::uint32_t pa01 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(p_reg[0][2], p_reg[0][3]),
        pack_fp8x2_e4m3(p_reg[1][2], p_reg[1][3])
    );
    std::uint32_t pa02 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(p_reg[2][0], p_reg[2][1]),
        pack_fp8x2_e4m3(p_reg[3][0], p_reg[3][1])
    );
    std::uint32_t pa03 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(p_reg[2][2], p_reg[2][3]),
        pack_fp8x2_e4m3(p_reg[3][2], p_reg[3][3])
    );
    std::uint32_t pa10 = pack_p_pair_u32(lane, pack_fp8x2_e4m3(p_reg[4][0], p_reg[4][1]), 0U);
    std::uint32_t pa11 = pack_p_pair_u32(lane, pack_fp8x2_e4m3(p_reg[4][2], p_reg[4][3]), 0U);

    __syncthreads();  // Barrier 2: sv dead, smax(dS) ready

    const float ds_hmax = fmaxf(smem.smax_ds[0], fmaxf(smem.smax_ds[1], smem.smax_ds[2]));
    std::uint32_t sf_ds_u = 127U;
    float inv_ds = 0.0f;
    compute_ue8m0_e4m3(ds_hmax, sf_ds_u, inv_ds);
    const std::uint32_t sfa_ds = sf_ds_u | (sf_ds_u << 8U) | (sf_ds_u << 16U) | (sf_ds_u << 24U);

    std::uint32_t dsa00 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(dp_reg[0][0] * inv_ds, dp_reg[0][1] * inv_ds),
        pack_fp8x2_e4m3(dp_reg[1][0] * inv_ds, dp_reg[1][1] * inv_ds)
    );
    std::uint32_t dsa01 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(dp_reg[0][2] * inv_ds, dp_reg[0][3] * inv_ds),
        pack_fp8x2_e4m3(dp_reg[1][2] * inv_ds, dp_reg[1][3] * inv_ds)
    );
    std::uint32_t dsa02 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(dp_reg[2][0] * inv_ds, dp_reg[2][1] * inv_ds),
        pack_fp8x2_e4m3(dp_reg[3][0] * inv_ds, dp_reg[3][1] * inv_ds)
    );
    std::uint32_t dsa03 = pack_p_pair_u32(
        lane,
        pack_fp8x2_e4m3(dp_reg[2][2] * inv_ds, dp_reg[2][3] * inv_ds),
        pack_fp8x2_e4m3(dp_reg[3][2] * inv_ds, dp_reg[3][3] * inv_ds)
    );
    std::uint32_t dsa10 =
        pack_p_pair_u32(lane, pack_fp8x2_e4m3(dp_reg[4][0] * inv_ds, dp_reg[4][1] * inv_ds), 0U);
    std::uint32_t dsa11 =
        pack_p_pair_u32(lane, pack_fp8x2_e4m3(dp_reg[4][2] * inv_ds, dp_reg[4][3] * inv_ds), 0U);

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
            const std::uint32_t p01 = pack_fp8x2_e5m2(o0 * q_inv, o1 * q_inv);
            const std::uint32_t p23 = pack_fp8x2_e5m2(o2 * q_inv, o3 * q_inv);
            const std::uint32_t peer01 = __shfl_xor_sync(kFullMask, p01, 1);
            const std::uint32_t peer23 = __shfl_xor_sync(kFullMask, p23, 1);
            if ((lane & 1) == 0) {
                const int c_byte = tj * 8 + g_col * 2;
                const int out_ch = c_byte >> 4;
                const int in_ch = c_byte & 15;
                *reinterpret_cast<std::uint32_t*>(
                    s_u8 + r0 * D + swiz_fp8(r0, out_ch) * 16 + in_ch
                ) = p01 | (peer01 << 16U);
                *reinterpret_cast<std::uint32_t*>(
                    s_u8 + r1 * D + swiz_fp8(r1, out_ch) * 16 + in_ch
                ) = p23 | (peer23 << 16U);
            }
        };
    const std::size_t dqkv_base = qkv_batch_bytes + static_cast<std::size_t>(h * D);
    auto store_comp = [&](const std::uint8_t* s_u8, int comp) {
        __syncwarp();
        auto* dst = dqkv_fp8 + dqkv_base + static_cast<std::size_t>(comp * W);
        const int r_st = q_base_r + (lane >> 1);
        const int ch_st = lane & 1;
        if (r_st < S) {
            const uint4 v =
                *reinterpret_cast<const uint4*>(s_u8 + r_st * D + swiz_fp8(r_st, ch_st) * 16);
            *reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(r_st * 3 * W + ch_st * 16)) =
                v;
        }
    };

    // 4. dQ = dS @ K -> stage in s2, store comp 0.
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        {
            std::uint32_t r0k, r1k, r2k, r3k;
            ldmatrix_m16n16_x2_trans_b8(
                r0k,
                r1k,
                r2k,
                r3k,
                smem.s1.sk + lane * D + swiz_fp8(lane, ch) * 16
            );
            mma_mxfp8_m16n8k32_e4m3(
                o0,
                o1,
                o2,
                o3,
                dsa00,
                dsa01,
                dsa02,
                dsa03,
                r0k,
                r2k,
                sfa_ds,
                kUnitSf
            );
            mma_mxfp8_m16n8k32_e4m3(
                o4,
                o5,
                o6,
                o7,
                dsa00,
                dsa01,
                dsa02,
                dsa03,
                r1k,
                r3k,
                sfa_ds,
                kUnitSf
            );
        }
        {
            std::uint32_t r0k, r1k;
            const int kr = 32 + (lane & 15);
            ldmatrix_m16n16_x1_trans_b8(r0k, r1k, smem.s1.sk + kr * D + swiz_fp8(kr, ch) * 16);
            mma_mxfp8_m16n8k32_e4m3(o0, o1, o2, o3, dsa10, dsa11, 0U, 0U, r0k, 0U, sfa_ds, kUnitSf);
            mma_mxfp8_m16n8k32_e4m3(o4, o5, o6, o7, dsa10, dsa11, 0U, 0U, r1k, 0U, sfa_ds, kUnitSf);
        }
        stage_tile(smem.s2.out_u8, ch * 2 + 0, o0, o1, o2, o3, true);
        stage_tile(smem.s2.out_u8, ch * 2 + 1, o4, o5, o6, o7, true);
        acc_bias(0, (ch * 2 + 0) * 8 + g_col * 2, o0, o1, o2, o3);
        acc_bias(0, (ch * 2 + 1) * 8 + g_col * 2, o4, o5, o6, o7);
    }
    store_comp(smem.s2.out_u8, 0);

    __syncthreads();  // Barrier 3: sk dead, s2 dead

    // Store quantized dO from registers into s1.sdo and stage P into s2.sp.
    {
        const int do_ch = g_col >> 1;
        const int do_inch = (g_col & 1) * 8;
        *reinterpret_cast<uint2*>(smem.s1.sdo + r0 * D + swiz_fp8(r0, do_ch) * 16 + do_inch) =
            do0_q;
        *reinterpret_cast<uint2*>(smem.s1.sdo + r1 * D + swiz_fp8(r1, do_ch) * 16 + do_inch) =
            do1_q;
    }
    const int st_r = q_base_r + (lane & 15);
    const int st_ch = lane >> 4;
    stmatrix_x4(smem.s2.sp + st_r * kPad + st_ch * 16, pa00, pa01, pa02, pa03);
    stmatrix_x2(smem.s2.sp + st_r * kPad + 32, pa10, pa11);

    __syncthreads();  // Barrier 4: sdo and sp ready

    // 5. Load P^T via ldmatrix.x2.trans.b8 + ldmatrix.x1.trans.b8 and compute dV = P^T @ dO.
    ldmatrix_m16n16_x2_trans_b8(pa00, pa01, pa02, pa03, smem.s2.sp + lane * kPad + warp * 16);
    ldmatrix_m16n16_x1_trans_b8(pa10, pa11, smem.s2.sp + (32 + (lane & 15)) * kPad + warp * 16);

    __syncthreads();  // Barrier 5: sp dead, s2 free for dV staging

#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        {
            std::uint32_t r0d, r1d, r2d, r3d;
            ldmatrix_m16n16_x2_trans_b8(
                r0d,
                r1d,
                r2d,
                r3d,
                smem.s1.sdo + lane * D + swiz_fp8(lane, ch) * 16
            );
            mma_mxfp8_m16n8k32_e4m3(
                o0,
                o1,
                o2,
                o3,
                pa00,
                pa01,
                pa02,
                pa03,
                r0d,
                r2d,
                kSfaP,
                sfa_do
            );
            mma_mxfp8_m16n8k32_e4m3(
                o4,
                o5,
                o6,
                o7,
                pa00,
                pa01,
                pa02,
                pa03,
                r1d,
                r3d,
                kSfaP,
                sfa_do
            );
        }
        {
            std::uint32_t r0d, r1d;
            const int dr = 32 + (lane & 15);
            ldmatrix_m16n16_x1_trans_b8(r0d, r1d, smem.s1.sdo + dr * D + swiz_fp8(dr, ch) * 16);
            mma_mxfp8_m16n8k32_e4m3(o0, o1, o2, o3, pa10, pa11, 0U, 0U, r0d, 0U, kSfaP, sfa_do);
            mma_mxfp8_m16n8k32_e4m3(o4, o5, o6, o7, pa10, pa11, 0U, 0U, r1d, 0U, kSfaP, sfa_do);
        }
        stage_tile(smem.s2.out_u8, ch * 2 + 0, o0, o1, o2, o3, false);
        stage_tile(smem.s2.out_u8, ch * 2 + 1, o4, o5, o6, o7, false);
        acc_bias(2, (ch * 2 + 0) * 8 + g_col * 2, o0, o1, o2, o3);
        acc_bias(2, (ch * 2 + 1) * 8 + g_col * 2, o4, o5, o6, o7);
    }
    store_comp(smem.s2.out_u8, 2);

    __syncthreads();  // Barrier 6: sdo dead, s2 dead

    stmatrix_x4(smem.s2.sds + st_r * kPad + st_ch * 16, dsa00, dsa01, dsa02, dsa03);
    stmatrix_x2(smem.s2.sds + st_r * kPad + 32, dsa10, dsa11);

    __syncthreads();  // Barrier 7: sds ready

    // 6. Load dS^T and compute dK = dS^T @ Q -> stage in s1, store comp 1.
    ldmatrix_m16n16_x2_trans_b8(dsa00, dsa01, dsa02, dsa03, smem.s2.sds + lane * kPad + warp * 16);
    ldmatrix_m16n16_x1_trans_b8(dsa10, dsa11, smem.s2.sds + (32 + (lane & 15)) * kPad + warp * 16);
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        {
            std::uint32_t r0q, r1q, r2q, r3q;
            ldmatrix_m16n16_x2_trans_b8(
                r0q,
                r1q,
                r2q,
                r3q,
                smem.sq + lane * D + swiz_fp8(lane, ch) * 16
            );
            mma_mxfp8_m16n8k32_e4m3(
                o0,
                o1,
                o2,
                o3,
                dsa00,
                dsa01,
                dsa02,
                dsa03,
                r0q,
                r2q,
                sfa_ds,
                kUnitSf
            );
            mma_mxfp8_m16n8k32_e4m3(
                o4,
                o5,
                o6,
                o7,
                dsa00,
                dsa01,
                dsa02,
                dsa03,
                r1q,
                r3q,
                sfa_ds,
                kUnitSf
            );
        }
        {
            std::uint32_t r0q, r1q;
            const int qr = 32 + (lane & 15);
            ldmatrix_m16n16_x1_trans_b8(r0q, r1q, smem.sq + qr * D + swiz_fp8(qr, ch) * 16);
            mma_mxfp8_m16n8k32_e4m3(o0, o1, o2, o3, dsa10, dsa11, 0U, 0U, r0q, 0U, sfa_ds, kUnitSf);
            mma_mxfp8_m16n8k32_e4m3(o4, o5, o6, o7, dsa10, dsa11, 0U, 0U, r1q, 0U, sfa_ds, kUnitSf);
        }
        stage_tile(smem.s1.out_u8, ch * 2 + 0, o0, o1, o2, o3, true);
        stage_tile(smem.s1.out_u8, ch * 2 + 1, o4, o5, o6, o7, true);
        acc_bias(1, (ch * 2 + 0) * 8 + g_col * 2, o0, o1, o2, o3);
        acc_bias(1, (ch * 2 + 1) * 8 + g_col * 2, o4, o5, o6, o7);
    }
    store_comp(smem.s1.out_u8, 1);

    // Flush all 3 bias gradient components in parallel via vectorized
    // fire-and-forget L2 reduction (halves global atomic pressure vs scalar).
    if constexpr (kAccBias) {
        __syncthreads();
        const float tot = smem.sb[warp][0][lane] + smem.sb[warp][1][lane] + smem.sb[warp][2][lane];
        const float mult = (warp == 2) ? 1.0f : dq_k_mult;
        const float v = tot * mult;
        const float v_odd = __shfl_xor_sync(kFullMask, v, 1);
        if ((lane & 1) == 0) {
            asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n"
                         :
                         : "l"(&dqkv_bias_grad_f32[warp * W + h * D + lane]), "f"(v), "f"(v_odd)
                         : "memory");
        }
    }
    float local_max = fmaxf(local_max_dv, local_max_dqk * dq_k_mult);
    local_max = warp_max_attn(local_max);
    if (lane == 0 && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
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
#endif
}

}  // namespace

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
    if (batch <= 0) {
        return;
    }
    if (seq_len != 39 || heads != 4 || head_dim != 32) {
        throw std::invalid_argument("Unsupported FP8-input attention backward geometry");
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (dqkv_bias_grad_f32 != nullptr) {
        attn_bwd_qkv_fp8_d32_h4_kernel<true><<<grid, 96, 0, stream>>>(
            qkv_fp8,
            d_qkv_scale,
            dout,
            lse,
            dqkv_fp8,
            dqkv_bias_grad_f32,
            d_inv_scale,
            d_amax_cur,
            scale
        );
    } else {
        attn_bwd_qkv_fp8_d32_h4_kernel<false><<<grid, 96, 0, stream>>>(
            qkv_fp8,
            d_qkv_scale,
            dout,
            lse,
            dqkv_fp8,
            nullptr,
            d_inv_scale,
            d_amax_cur,
            scale
        );
    }
}

}  // namespace hydra3::kernels
