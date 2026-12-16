#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "detail/pdl.cuh"
#include "hydra3/kernels/g4/attn_bwd_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

using namespace detail;

#if HYDRA3_SM120A_MXFP8
struct FragA6 {
    std::uint32_t lo[4]{};
    std::uint32_t hi[2]{};
};

__device__ __forceinline__ void mma_e4m3(
    float (&c)[4],
    const std::uint32_t (&a)[4],
    std::uint32_t b0,
    std::uint32_t b1,
    std::uint32_t sfa,
    std::uint32_t sfb
) {
    mma_mxfp8_m16n8k32_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1, sfa, sfb);
}

__device__ __forceinline__ void load_trans_frag_a6(
    FragA6& dst,
    const std::uint8_t* smem_base,
    int lane,
    int warp,
    int pad
) {
    ldmatrix_m16n16_x2_trans_b8(
        dst.lo[0],
        dst.lo[1],
        dst.lo[2],
        dst.lo[3],
        smem_base + lane * pad + warp * 16
    );
    ldmatrix_m16n16_x1_trans_b8(
        dst.hi[0],
        dst.hi[1],
        smem_base + (32 + (lane & 15)) * pad + warp * 16
    );
}
#endif

// G4 Blackwell sm_120a FP8-input / FP8-output attention backward kernel for
// D=64, H=8, S=39 (W=512). Hides streaming Q/K/V loads and Q@K^T behind the
// preceding attn_out_dx tail via PDL, keeps dqkv_fp8 L2-hot via __stwb, and
// defers d_b_gate_f32 to an epilogue red.global.f32.add after pdl_trigger()
// (<= 80R, 8 CTAs/SM, STACK: 0).
template <bool kAccBias, bool kGated>
__global__ void __launch_bounds__(96, 8) attn_bwd_qkv_fp8_g1_g4_kernel(AttnBwdFp8G4Params p) {
#if HYDRA3_SM120A_MXFP8
    constexpr int D = 64, H = 8, W = H * D, S = 39, kPad = 48, kNTiles = 5;
    constexpr int kHeadU4 = D / 16, kWidthU4 = W / 16;
    constexpr int kHeadBfU4 = D / 8, kWidthBfU4 = W / 8, kKSteps = D / 32;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr std::uint32_t kUnitSf = 0x7F7F7F7FU;
    constexpr std::uint32_t kSfaP = 0x77777777U;  // ue8m0(119) = 2^-8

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
        float smax_do[3], smax_ds[3];
        float s_dbg[kGated ? 3 : 1];
    };

    __shared__ AttnBwdFp8Smem smem;

    const std::uint8_t* __restrict__ qkv_fp8 = p.qkv_fp8;
    const __nv_bfloat16* __restrict__ dout = p.dout;
    const float* __restrict__ d_qkv_scale = p.d_qkv_scale;
    const float* __restrict__ gate_probs = p.gate_probs;
    const float* __restrict__ lse = p.lse;
    const float* __restrict__ d_inv_dqkv_scale = p.d_inv_dqkv_scale;
    std::uint8_t* __restrict__ dqkv_fp8 = p.dqkv_fp8;
    float* __restrict__ dqkv_bias_grad_f32 = p.dqkv_bias_grad_f32;
    float* __restrict__ dz_out = p.dz_out;
    float* __restrict__ d_b_gate_f32 = p.d_b_gate_f32;
    std::uint32_t* __restrict__ d_amax_cur = p.d_amax_cur;
    const float scale = p.scale;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g_row = lane >> 2, g_col = lane & 3;
    const int bh = static_cast<int>(blockIdx.x), b = bh / H, h = bh - b * H;
    const int h_u4 = h * kHeadU4, h_bf_u4 = h * kHeadBfU4;

    const std::size_t qkv_batch_bytes =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * 3 * W);
    const auto* qkv_u4 = reinterpret_cast<const uint4*>(qkv_fp8 + qkv_batch_bytes);
    const auto* do_u4 = reinterpret_cast<const uint4*>(dout) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * kWidthBfU4) +
        static_cast<std::size_t>(h_bf_u4);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Cooperative streaming load (__ldcs) of Q, K, V into XOR-swizzled SMEM
    // before pdl_wait() so Q/K/V load + Q@K^T overlap with attn_out_dx tail.
#pragma unroll
    for (int i = tid; i < kPad * kHeadU4; i += 96) {
        const int r = i / kHeadU4;
        const int ch = i & (kHeadU4 - 1);
        const int dst_off = r * D + swiz_fp8_d<D>(r, ch) * 16;
        if (r < S) {
            const std::size_t base = static_cast<std::size_t>(r * 3 * kWidthU4 + h_u4 + ch);
            *reinterpret_cast<uint4*>(smem.sq + dst_off) = __ldcs(&qkv_u4[base]);
            *reinterpret_cast<uint4*>(smem.s1.sk + dst_off) =
                __ldcs(&qkv_u4[base + static_cast<std::size_t>(kWidthU4)]);
            *reinterpret_cast<uint4*>(smem.s2.sv + dst_off) =
                __ldcs(&qkv_u4[base + static_cast<std::size_t>(2 * kWidthU4)]);
        } else {
            *reinterpret_cast<uint4*>(smem.sq + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.s1.sk + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.s2.sv + dst_off) = zero4;
        }
    }

    const int q_base_r = warp * 16, r0 = q_base_r + g_row, r1 = r0 + 8;

    __syncthreads();  // Barrier 1: Q, K, V ready

    const float qkv_s = *d_qkv_scale;
    const float scale_log2e = (qkv_s * qkv_s) * scale * kLog2e;
    const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(S);
    // Offset LSE by -8 in log2 space so exp2 directly emits P * 256.0f.
    const float lse0_m8 =
        (r0 < S) ? (lse[lse_base + static_cast<std::size_t>(r0)] * kLog2e - 8.0f) : 0.0f;
    const float lse1_m8 =
        (r1 < S) ? (lse[lse_base + static_cast<std::size_t>(r1)] * kLog2e - 8.0f) : 0.0f;

    // 2. Q @ K^T -> P * 256 via full-rate MXFP8 m16n8k32 (still before pdl_wait).
    float p_reg[kNTiles][4];
    const int k_ld_r_off = lane & 7, k_ld_ch_lo = (lane >> 3) & 1;
    {
        std::uint32_t qa[kKSteps][4];
        const int qr = q_base_r + (lane & 15), qch_lo = lane >> 4;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            auto& qk = qa[kk];
            const auto* q_ptr = smem.sq + qr * D + swiz_fp8_d<D>(qr, kk * 2 + qch_lo) * 16;
            ldmatrix_x4(qk[0], qk[1], qk[2], qk[3], q_ptr);
        }
#pragma unroll
        for (int t = 0; t < kNTiles; ++t) {
            auto& pr = p_reg[t];
            pr[0] = pr[1] = pr[2] = pr[3] = 0.0f;
            const int kr = t * 8 + k_ld_r_off;
#pragma unroll
            for (int kk = 0; kk < kKSteps; ++kk) {
                std::uint32_t b0 = 0U, b1 = 0U;
                const auto* k_ptr =
                    smem.s1.sk + kr * D + swiz_fp8_d<D>(kr, kk * 2 + k_ld_ch_lo) * 16;
                ldmatrix_x2(b0, b1, k_ptr);
                mma_e4m3(pr, qa[kk], b0, b1, kUnitSf, kUnitSf);
            }
            if (t < 4) {
                pr[0] = (r0 < S) ? fast_exp2f(pr[0] * scale_log2e - lse0_m8) : 0.0f;
                pr[1] = (r0 < S) ? fast_exp2f(pr[1] * scale_log2e - lse0_m8) : 0.0f;
                pr[2] = (r1 < S) ? fast_exp2f(pr[2] * scale_log2e - lse1_m8) : 0.0f;
                pr[3] = (r1 < S) ? fast_exp2f(pr[3] * scale_log2e - lse1_m8) : 0.0f;
            } else {
                const int col0 = t * 8 + g_col * 2, col1 = col0 + 1;
                pr[0] = (r0 < S && col0 < S) ? fast_exp2f(pr[0] * scale_log2e - lse0_m8) : 0.0f;
                pr[1] = (r0 < S && col1 < S) ? fast_exp2f(pr[1] * scale_log2e - lse0_m8) : 0.0f;
                pr[2] = (r1 < S && col0 < S) ? fast_exp2f(pr[2] * scale_log2e - lse1_m8) : 0.0f;
                pr[3] = (r1 < S && col1 < S) ? fast_exp2f(pr[3] * scale_log2e - lse1_m8) : 0.0f;
            }
        }
    }

    // 3. Synchronize with upstream attn_out_dx before reading BF16 dY, then
    // quantize dY (per-head ue8m0 E4M3) and compute dP_raw = dY @ V^T.
    detail::pdl_wait();

    uint2 do0_q[kKSteps], do1_q[kKSteps];
    std::uint32_t sfa_do = kUnitSf;
    {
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
        __syncthreads();  // Barrier 1b: smax_do ready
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
        dp_reg[t][0] = dp_reg[t][1] = dp_reg[t][2] = dp_reg[t][3] = 0.0f;
    }
    // Outer loop over K-halves keeps A-fragment shuffle registers to 4 regs total.
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        std::uint32_t fa[4]{};
        shuffle_e4m3x8_to_m16n8k32_a(lane, do0_q[kk], do1_q[kk], fa[0], fa[1], fa[2], fa[3]);
#pragma unroll
        for (int t = 0; t < kNTiles; ++t) {
            const int vr = t * 8 + k_ld_r_off;
            std::uint32_t b0 = 0U, b1 = 0U;
            ldmatrix_x2(b0, b1, smem.s2.sv + vr * D + swiz_fp8_d<D>(vr, kk * 2 + k_ld_ch_lo) * 16);
            mma_e4m3(dp_reg[t], fa, b0, b1, sfa_do, kUnitSf);
        }
    }

    float dot0 = 0.0f, dot1 = 0.0f;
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

    float g0 = 1.0f, g1 = 1.0f;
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
        auto& dr = dp_reg[t];
        const auto& pr = p_reg[t];
        if constexpr (kGated) {
            dr[0] = g0 * pr[0] * (dr[0] - dot0);
            dr[1] = g0 * pr[1] * (dr[1] - dot0);
            dr[2] = g1 * pr[2] * (dr[2] - dot1);
            dr[3] = g1 * pr[3] * (dr[3] - dot1);
        } else {
            dr[0] = pr[0] * (dr[0] - dot0);
            dr[1] = pr[1] * (dr[1] - dot0);
            dr[2] = pr[2] * (dr[2] - dot1);
            dr[3] = pr[3] * (dr[3] - dot1);
        }
        ds_wmax = fmaxf(
            ds_wmax,
            fmaxf(fmaxf(fabsf(dr[0]), fabsf(dr[1])), fmaxf(fabsf(dr[2]), fabsf(dr[3])))
        );
    }
    ds_wmax = warp_max_attn(ds_wmax);
    if (lane == 0) {
        smem.smax_ds[warp] = ds_wmax;
    }

    FragA6 pa{};
    pack_5tiles_to_m16n8k32_fp8<
        kGated>(lane, p_reg, g0, g1, pa.lo[0], pa.lo[1], pa.lo[2], pa.lo[3], pa.hi[0], pa.hi[1]);

    __syncthreads();  // Barrier 2: sv dead, smax_ds and s_dbg ready (s_dbg deferred to epilogue)

    const float ds_hmax = fmaxf(smem.smax_ds[0], fmaxf(smem.smax_ds[1], smem.smax_ds[2]));
    std::uint32_t sf_ds_u = 127U;
    float inv_ds = 0.0f;
    compute_ue8m0_e4m3(ds_hmax, sf_ds_u, inv_ds);
    const std::uint32_t sfa_ds = splat_u8_to_u32(sf_ds_u);

    FragA6 dsa{};
    pack_5tiles_to_m16n8k32_fp8<true>(
        lane,
        dp_reg,
        inv_ds,
        inv_ds,
        dsa.lo[0],
        dsa.lo[1],
        dsa.lo[2],
        dsa.lo[3],
        dsa.hi[0],
        dsa.hi[1]
    );

    const float dq_k_mult = (qkv_s * qkv_s) * scale * (1.0f / 256.0f);
    const float inv_dqkv = *d_inv_dqkv_scale;
    const float inv_dqk = inv_dqkv * dq_k_mult;
    float local_max_dv = 0.0f, local_max_dqk = 0.0f;

    auto acc_bias = [&]([[maybe_unused]] int comp,
                        [[maybe_unused]] int col,
                        [[maybe_unused]] const float (&o)[4]) {
        if constexpr (kAccBias) {
            float ve = o[0] + o[2], vo = o[1] + o[3];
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
    auto stage_tile = [&](std::uint8_t* s_u8, int tj, const float (&o)[4], bool is_dqk) {
        const float m = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
        if (is_dqk) {
            local_max_dqk = fmaxf(local_max_dqk, m);
        } else {
            local_max_dv = fmaxf(local_max_dv, m);
        }
        const float q_inv = is_dqk ? inv_dqk : inv_dqkv;
        const std::uint32_t p01 =
            static_cast<std::uint32_t>(pack_fp8x2_e5m2(o[0] * q_inv, o[1] * q_inv));
        const std::uint32_t p23 =
            static_cast<std::uint32_t>(pack_fp8x2_e5m2(o[2] * q_inv, o[3] * q_inv));
        const std::uint32_t peer01 = __shfl_xor_sync(kFullMask, p01, 1);
        const std::uint32_t peer23 = __shfl_xor_sync(kFullMask, p23, 1);
        if ((lane & 1) == 0) {
            const int c_byte = tj * 8 + g_col * 2;
            const int out_ch = c_byte >> 4, in_ch = c_byte & 15;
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
                auto* out_ptr = reinterpret_cast<uint4*>(
                    dst + static_cast<std::size_t>(r_st * 3 * W + ch_st * 16)
                );
                __stwb(out_ptr, v);
            }
        }
    };

    auto run_bwd_gemm_comp = [&](const std::uint8_t* s_b,
                                 std::uint8_t* s_stage,
                                 const FragA6& a,
                                 std::uint32_t sfa,
                                 std::uint32_t sfb,
                                 int comp,
                                 bool is_dqk) {
#pragma unroll 1
        for (int ch = 0; ch < kHeadU4; ++ch) {
            float o_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                std::uint32_t b0v = 0U, b1v = 0U, b2v = 0U, b3v = 0U;
                const auto* b_ptr = s_b + lane * D + swiz_fp8_d<D>(lane, ch) * 16;
                ldmatrix_m16n16_x2_trans_b8(b0v, b1v, b2v, b3v, b_ptr);
                mma_e4m3(o_lo, a.lo, b0v, b2v, sfa, sfb);
                mma_e4m3(o_hi, a.lo, b1v, b3v, sfa, sfb);
            }
            {
                std::uint32_t b0v = 0U, b1v = 0U;
                const int br = 32 + (lane & 15);
                ldmatrix_m16n16_x1_trans_b8(b0v, b1v, s_b + br * D + swiz_fp8_d<D>(br, ch) * 16);
                const std::uint32_t a1[4] = {a.hi[0], a.hi[1], 0U, 0U};
                mma_e4m3(o_lo, a1, b0v, 0U, sfa, sfb);
                mma_e4m3(o_hi, a1, b1v, 0U, sfa, sfb);
            }
            stage_tile(s_stage, ch * 2 + 0, o_lo, is_dqk);
            stage_tile(s_stage, ch * 2 + 1, o_hi, is_dqk);
            acc_bias(comp, (ch * 2 + 0) * 8 + g_col * 2, o_lo);
            acc_bias(comp, (ch * 2 + 1) * 8 + g_col * 2, o_hi);
        }
        store_comp(s_stage, comp);
    };

    // 4. dQ = dS @ K -> stage in s2, store comp 0.
    run_bwd_gemm_comp(smem.s1.sk, smem.s2.out_u8, dsa, sfa_ds, kUnitSf, 0, true);

    __syncthreads();  // Barrier 3: sk dead, s2 dead

    // Store quantized dY from registers into s1.sdo and stage P (or g*P) into s2.sp.
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const int do_ch = kk * 2 + (g_col >> 1), do_inch = (g_col & 1) * 8;
        *reinterpret_cast<uint2*>(smem.s1.sdo + r0 * D + swiz_fp8_d<D>(r0, do_ch) * 16 + do_inch) =
            do0_q[kk];
        *reinterpret_cast<uint2*>(smem.s1.sdo + r1 * D + swiz_fp8_d<D>(r1, do_ch) * 16 + do_inch) =
            do1_q[kk];
    }
    const int st_r = q_base_r + (lane & 15), st_ch = lane >> 4;
    stmatrix_x4(smem.s2.sp + st_r * kPad + st_ch * 16, pa.lo[0], pa.lo[1], pa.lo[2], pa.lo[3]);
    stmatrix_x2(smem.s2.sp + st_r * kPad + 32, pa.hi[0], pa.hi[1]);

    __syncthreads();  // Barrier 4: sdo and sp ready

    // 5. Load P^T (or (diag(g)*P)^T) and compute dV = P^T @ dY -> stage in s2, store comp 2.
    load_trans_frag_a6(pa, smem.s2.sp, lane, warp, kPad);

    __syncthreads();  // Barrier 5: sp dead, s2 free for dV staging

    run_bwd_gemm_comp(smem.s1.sdo, smem.s2.out_u8, pa, kSfaP, sfa_do, 2, false);

    __syncthreads();  // Barrier 6: sdo dead, s2 dead

    stmatrix_x4(smem.s2.sds + st_r * kPad + st_ch * 16, dsa.lo[0], dsa.lo[1], dsa.lo[2], dsa.lo[3]);
    stmatrix_x2(smem.s2.sds + st_r * kPad + 32, dsa.hi[0], dsa.hi[1]);

    __syncthreads();  // Barrier 7: sds ready

    // 6. Load dS^T and compute dK = dS^T @ Q -> stage in s1, store comp 1.
    load_trans_frag_a6(dsa, smem.s2.sds, lane, warp, kPad);
    run_bwd_gemm_comp(smem.sq, smem.s1.out_u8, dsa, sfa_ds, kUnitSf, 1, true);

    // Sync all dqkv_fp8 stores and sb writes, then trigger dependent qkv_dx launch
    // before draining bias, gate-bias, and amax epilogue reductions.
    __syncthreads();
    detail::pdl_trigger();

    if constexpr (kAccBias) {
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
    if constexpr (kGated) {
        if (tid == 0 && d_b_gate_f32 != nullptr) {
            const float dbg_tot = smem.s_dbg[0] + smem.s_dbg[1] + smem.s_dbg[2];
            if (dbg_tot != 0.0f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                asm volatile("red.global.f32.add [%0], %1;\n"
                             :
                             : "l"(&d_b_gate_f32[h]), "f"(dbg_tot)
                             : "memory");
#else
                atomicAdd(&d_b_gate_f32[h], dbg_tot);
#endif
            }
        }
    }
    if (d_amax_cur != nullptr) {
        float local_max = fmaxf(local_max_dv, local_max_dqk * dq_k_mult);
        local_max = warp_max_attn(local_max);
        if (lane == 0) {
            atomic_max_amax_u32(d_amax_cur, local_max);
        }
    }
#else
    (void)p;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

}  // namespace

bool launch_attn_bwd_qkv_fp8_g1_g4(const AttnBwdFp8G4Params& p, cudaStream_t stream) {
    if (p.batch <= 0) {
        return true;
    }
    if (!sm120a_ffn_fused_available()) {
        return false;
    }
    auto aligned16 = [](const void* ptr) noexcept {
        return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U;
    };
    auto aligned8_or_null = [](const void* ptr) noexcept {
        return ptr == nullptr || ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U);
    };
    if (p.qkv_fp8 == nullptr || p.d_qkv_scale == nullptr || p.dout == nullptr || p.lse == nullptr ||
        p.dqkv_fp8 == nullptr || p.d_inv_dqkv_scale == nullptr || !aligned16(p.qkv_fp8) ||
        !aligned16(p.dout) || !aligned16(p.dqkv_fp8) || !aligned8_or_null(p.dqkv_bias_grad_f32)) {
        return false;
    }

    const bool acc_bias = (p.dqkv_bias_grad_f32 != nullptr);
    const bool gated = (p.gate_probs != nullptr);
    AttnBwdFp8G4Params launch_p = p;
    if (!acc_bias) {
        launch_p.dqkv_bias_grad_f32 = nullptr;
    }
    if (!gated) {
        launch_p.gate_probs = nullptr;
        launch_p.dz_out = nullptr;
        launch_p.d_b_gate_f32 = nullptr;
    }

    const unsigned int grid = static_cast<unsigned int>(p.batch) * 8U;
    auto* fn = acc_bias ? (gated ? attn_bwd_qkv_fp8_g1_g4_kernel<true, true>
                                 : attn_bwd_qkv_fp8_g1_g4_kernel<true, false>)
                        : (gated ? attn_bwd_qkv_fp8_g1_g4_kernel<false, true>
                                 : attn_bwd_qkv_fp8_g1_g4_kernel<false, false>);
    return detail::launch_kernel_pdl(grid, 96U, 0U, stream, fn, launch_p) == cudaSuccess;
}

}  // namespace hydra3::kernels
