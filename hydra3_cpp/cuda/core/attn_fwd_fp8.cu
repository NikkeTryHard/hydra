#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "detail/pdl.cuh"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

using namespace detail;

#if HYDRA3_SM120A_MXFP8
template <int D, int H, bool kGated>
__device__ __forceinline__ void attn_fwd_qkv_fp8_impl(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    const float* __restrict__ gate_probs,
    std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ lse_out,
    const float* __restrict__ d_inv_out_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float scale
) {
    constexpr int W = H * D;
    constexpr int S = 39;
    constexpr int kPad = 48;
    constexpr int kNTiles = 5;
    constexpr int kHeadU4 = D / 16;  // 2 for D=32, 4 for D=64
    constexpr int kWidthU4 = W / 16;  // 8 for W=128, 32 for W=512
    constexpr int kKSteps = D / 32;  // 1 for D=32, 2 for D=64
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr std::uint32_t kUnitSf = 0x7F7F7F7FU;
    constexpr std::uint32_t kSfaP = 0x77777777U;  // ue8m0(119) = 2^-8, cancelling * 256.0f on P
    static_assert((D == 32 && H == 4) || (D == 64 && H == 8), "supported FP8 attention geometry");

    struct alignas(128) AttnFwdFp8Smem {
        union {
            std::uint8_t sk[kPad * D];
            std::uint8_t s_out[kPad * D];
        } s_ko;

        std::uint8_t sv[kPad * D];
    };

    __shared__ AttnFwdFp8Smem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2;
    const int g_col = lane & 3;
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_u4 = h * kHeadU4;

    const std::size_t qkv_batch_bytes =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S * 3 * W);
    const auto* qkv_u4 = reinterpret_cast<const uint4*>(qkv_fp8 + qkv_batch_bytes);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    if constexpr (D == 64 && H == 8) {
        pdl_wait();
    }

    // 1. Cooperative load of K and V into XOR-swizzled SMEM (1 pass for D=32, 2 for D=64).
#pragma unroll
    for (int i = tid; i < kPad * kHeadU4; i += 96) {
        const int r = i / kHeadU4;
        const int ch = i & (kHeadU4 - 1);
        const int dst_off = r * D + swiz_fp8_d<D>(r, ch) * 16;
        if (r < S) {
            const std::size_t base = static_cast<std::size_t>(r * 3 * kWidthU4 + h_u4 + ch);
            *reinterpret_cast<uint4*>(smem.s_ko.sk + dst_off) =
                qkv_u4[base + static_cast<std::size_t>(kWidthU4)];
            *reinterpret_cast<uint4*>(smem.sv + dst_off) =
                qkv_u4[base + static_cast<std::size_t>(2 * kWidthU4)];
        } else {
            *reinterpret_cast<uint4*>(smem.s_ko.sk + dst_off) = zero4;
            *reinterpret_cast<uint4*>(smem.sv + dst_off) = zero4;
        }
    }

    // 2. Load Q directly into m16n8k32 A-fragment registers (zero shuffles, zero SMEM).
    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;
    const std::uint8_t* q_head = qkv_fp8 + qkv_batch_bytes + static_cast<std::size_t>(h * D);
    std::uint32_t qa[kKSteps][4]{};
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        if (r0 < S) {
            const std::uint8_t* p = q_head + static_cast<std::size_t>(r0 * 3 * W + kk * 32);
            qa[kk][0] = *reinterpret_cast<const std::uint32_t*>(p + g_col * 4);
            qa[kk][2] = *reinterpret_cast<const std::uint32_t*>(p + 16 + g_col * 4);
        }
        if (r1 < S) {
            const std::uint8_t* p = q_head + static_cast<std::size_t>(r1 * 3 * W + kk * 32);
            qa[kk][1] = *reinterpret_cast<const std::uint32_t*>(p + g_col * 4);
            qa[kk][3] = *reinterpret_cast<const std::uint32_t*>(p + 16 + g_col * 4);
        }
    }

    __syncthreads();  // Barrier 1: sk, sv ready

    // 3. Q @ K^T via full-rate MXFP8 m16n8k32 (5 MMAs for D=32, 10 MMAs for D=64).
    float s[kNTiles][4];
    const int k_ld_r_off = lane & 7;
    const int k_ld_ch_lo = (lane >> 3) & 1;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = 0.0f;
        s[t][1] = 0.0f;
        s[t][2] = 0.0f;
        s[t][3] = 0.0f;
        const int kr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int k_ch = kk * 2 + k_ld_ch_lo;
            ldmatrix_x2(b0, b1, smem.s_ko.sk + kr * D + swiz_fp8_d<D>(kr, k_ch) * 16);
            mma_mxfp8_m16n8k32_e4m3(
                s[t][0],
                s[t][1],
                s[t][2],
                s[t][3],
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
    }

    // 4. In-register softmax using hardware MUFU.EX2.
    const float qkv_s = *d_qkv_scale;
    const float scale_log2e = (qkv_s * qkv_s) * scale * kLog2e;
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        if (t < 4) {
            s[t][0] *= scale_log2e;
            s[t][1] *= scale_log2e;
            s[t][2] *= scale_log2e;
            s[t][3] *= scale_log2e;
        } else {
            const int col0 = t * 8 + g_col * 2;
            const int col1 = col0 + 1;
            s[t][0] = (col0 < S) ? (s[t][0] * scale_log2e) : -INFINITY;
            s[t][1] = (col1 < S) ? (s[t][1] * scale_log2e) : -INFINITY;
            s[t][2] = (col0 < S) ? (s[t][2] * scale_log2e) : -INFINITY;
            s[t][3] = (col1 < S) ? (s[t][3] * scale_log2e) : -INFINITY;
        }
        mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
        mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        if (t < 4) {
            s[t][0] = fast_exp2f(s[t][0] - mx0);
            s[t][1] = fast_exp2f(s[t][1] - mx0);
            s[t][2] = fast_exp2f(s[t][2] - mx1);
            s[t][3] = fast_exp2f(s[t][3] - mx1);
        } else {
            const int col0 = t * 8 + g_col * 2;
            const int col1 = col0 + 1;
            s[t][0] = (col0 < S) ? fast_exp2f(s[t][0] - mx0) : 0.0f;
            s[t][1] = (col1 < S) ? fast_exp2f(s[t][1] - mx0) : 0.0f;
            s[t][2] = (col0 < S) ? fast_exp2f(s[t][2] - mx1) : 0.0f;
            s[t][3] = (col1 < S) ? fast_exp2f(s[t][3] - mx1) : 0.0f;
        }
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 += __shfl_xor_sync(kFullMask, sum0, 1);
    sum0 += __shfl_xor_sync(kFullMask, sum0, 2);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 1);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 2);

    if (lse_out != nullptr && g_col == 0) {
        const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(S);
        if (r0 < S) {
            lse_out[lse_base + static_cast<std::size_t>(r0)] = (mx0 + __log2f(sum0)) * kLn2;
        }
        if (r1 < S) {
            lse_out[lse_base + static_cast<std::size_t>(r1)] = (mx1 + __log2f(sum1)) * kLn2;
        }
    }

    const float inv0_256 = __frcp_rn(sum0) * 256.0f;
    const float inv1_256 = __frcp_rn(sum1) * 256.0f;
    std::uint32_t pa00 = 0U;
    std::uint32_t pa01 = 0U;
    std::uint32_t pa02 = 0U;
    std::uint32_t pa03 = 0U;
    std::uint32_t pa10 = 0U;
    std::uint32_t pa11 = 0U;
    pack_5tiles_to_m16n8k32_fp8<
        true>(lane, s, inv0_256, inv1_256, pa00, pa01, pa02, pa03, pa10, pa11);

    // Load optional per-row scalar G1 gate in registers; apply in FP32 epilogue
    // after P @ V so sparse small gates never compress E4M3 P dynamic range.
    float g0 = 1.0f;
    float g1 = 1.0f;
    if constexpr (kGated) {
        const std::size_t g_batch = static_cast<std::size_t>(b) * static_cast<std::size_t>(S * H);
        if (r0 < S) {
            g0 = gate_probs[g_batch + static_cast<std::size_t>(r0 * H + h)];
        }
        if (r1 < S) {
            g1 = gate_probs[g_batch + static_cast<std::size_t>(r1 * H + h)];
        }
    } else {
        (void)gate_probs;
        (void)g0;
        (void)g1;
    }

    __syncthreads();  // Barrier 2: sk dead, safe to reuse as s_out

    // 5. P @ V via ldmatrix.m16n16.{x2,x1}.trans.b8 + full-rate MXFP8 MMAs,
    //    optional FP32 G1 gate multiply, delayed amax tracking, and FP8 E4M3 output.
    const float inv_out_eff = qkv_s * (*d_inv_out_scale);
    float local_max = 0.0f;
#pragma unroll
    for (int ch = 0; ch < kHeadU4; ++ch) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        {
            std::uint32_t r0v = 0U;
            std::uint32_t r1v = 0U;
            std::uint32_t r2v = 0U;
            std::uint32_t r3v = 0U;
            ldmatrix_m16n16_x2_trans_b8(
                r0v,
                r1v,
                r2v,
                r3v,
                smem.sv + lane * D + swiz_fp8_d<D>(lane, ch) * 16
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
                r0v,
                r2v,
                kSfaP,
                kUnitSf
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
                r1v,
                r3v,
                kSfaP,
                kUnitSf
            );
        }
        {
            std::uint32_t r0v = 0U;
            std::uint32_t r1v = 0U;
            const int vr = 32 + (lane & 15);
            ldmatrix_m16n16_x1_trans_b8(r0v, r1v, smem.sv + vr * D + swiz_fp8_d<D>(vr, ch) * 16);
            mma_mxfp8_m16n8k32_e4m3(o0, o1, o2, o3, pa10, pa11, 0U, 0U, r0v, 0U, kSfaP, kUnitSf);
            mma_mxfp8_m16n8k32_e4m3(o4, o5, o6, o7, pa10, pa11, 0U, 0U, r1v, 0U, kSfaP, kUnitSf);
        }
        auto stage_tile = [&](int tj, float a0, float a1, float a2, float a3) {
            if constexpr (kGated) {
                a0 *= g0;
                a1 *= g0;
                a2 *= g1;
                a3 *= g1;
            }
            if (r0 < S) {
                local_max = fmaxf(local_max, fmaxf(fabsf(a0), fabsf(a1)));
            }
            if (r1 < S) {
                local_max = fmaxf(local_max, fmaxf(fabsf(a2), fabsf(a3)));
            }
            const std::uint32_t p01 =
                static_cast<std::uint32_t>(pack_fp8x2_e4m3(a0 * inv_out_eff, a1 * inv_out_eff));
            const std::uint32_t p23 =
                static_cast<std::uint32_t>(pack_fp8x2_e4m3(a2 * inv_out_eff, a3 * inv_out_eff));
            const std::uint32_t peer01 = __shfl_xor_sync(kFullMask, p01, 1);
            const std::uint32_t peer23 = __shfl_xor_sync(kFullMask, p23, 1);
            if ((lane & 1) == 0) {
                const int c_byte = tj * 8 + g_col * 2;
                const int out_ch = c_byte >> 4;
                const int in_ch = c_byte & 15;
                *reinterpret_cast<std::uint32_t*>(
                    smem.s_ko.s_out + r0 * D + swiz_fp8_d<D>(r0, out_ch) * 16 + in_ch
                ) = p01 | (peer01 << 16U);
                *reinterpret_cast<std::uint32_t*>(
                    smem.s_ko.s_out + r1 * D + swiz_fp8_d<D>(r1, out_ch) * 16 + in_ch
                ) = p23 | (peer23 << 16U);
            }
        };
        stage_tile(ch * 2 + 0, o0, o1, o2, o3);
        stage_tile(ch * 2 + 1, o4, o5, o6, o7);
    }

    __syncwarp();
    if constexpr (D == 64 && H == 8) {
        pdl_trigger();
    }
    const std::size_t out_base_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(S * W) +
        static_cast<std::size_t>(h * D);
    auto* dst_u8 = out_fp8 + out_base_off;
#pragma unroll
    for (int idx = lane; idx < 16 * kHeadU4; idx += 32) {
        const int r_st = q_base_r + (idx / kHeadU4);
        const int ch_st = idx & (kHeadU4 - 1);
        if (r_st < S) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                smem.s_ko.s_out + r_st * D + swiz_fp8_d<D>(r_st, ch_st) * 16
            );
            *reinterpret_cast<uint4*>(dst_u8 + static_cast<std::size_t>(r_st * W + ch_st * 16)) = v;
        }
    }
    if (d_amax_cur != nullptr) {
        local_max = warp_max_attn(local_max) * qkv_s;
        if (lane == 0) {
            atomic_max_amax_u32(d_amax_cur, local_max);
        }
    }
}
#endif

// Blackwell sm_120a FP8-input / FP8-output attention forward kernel for
// H = 4, D = 32, SQ = SKV = 39 (symbol pinned by hydra3_nn_zero_spill).
__global__ void __launch_bounds__(96) attn_fwd_qkv_fp8_d32_h4_kernel(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ lse_out,
    const float* __restrict__ d_inv_out_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float scale
) {
#if HYDRA3_SM120A_MXFP8
    attn_fwd_qkv_fp8_impl<32, 4, false>(
        qkv_fp8,
        d_qkv_scale,
        nullptr,
        out_fp8,
        lse_out,
        d_inv_out_scale,
        d_amax_cur,
        scale
    );
#else
    (void)qkv_fp8;
    (void)d_qkv_scale;
    (void)out_fp8;
    (void)lse_out;
    (void)d_inv_out_scale;
    (void)d_amax_cur;
    (void)scale;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

__global__ void __launch_bounds__(96) attn_fwd_qkv_fp8_d32_h4_g1_kernel(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    const float* __restrict__ gate_probs,
    std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ lse_out,
    const float* __restrict__ d_inv_out_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float scale
) {
#if HYDRA3_SM120A_MXFP8
    attn_fwd_qkv_fp8_impl<32, 4, true>(
        qkv_fp8,
        d_qkv_scale,
        gate_probs,
        out_fp8,
        lse_out,
        d_inv_out_scale,
        d_amax_cur,
        scale
    );
#else
    (void)qkv_fp8;
    (void)d_qkv_scale;
    (void)gate_probs;
    (void)out_fp8;
    (void)lse_out;
    (void)d_inv_out_scale;
    (void)d_amax_cur;
    (void)scale;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

// Blackwell sm_120a FP8-input / FP8-output attention forward kernel for
// H = 8, D = 64, S = 39 with optional fused G1 gate epilogue (6 KiB SMEM,
// 10+ CTAs/SM, STACK: 0).
template <bool kGated>
__global__ void __launch_bounds__(96) attn_fwd_qkv_fp8_d64_h8_kernel(
    const std::uint8_t* __restrict__ qkv_fp8,
    const float* __restrict__ d_qkv_scale,
    const float* __restrict__ gate_probs,
    std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ lse_out,
    const float* __restrict__ d_inv_out_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    float scale
) {
#if HYDRA3_SM120A_MXFP8
    attn_fwd_qkv_fp8_impl<64, 8, kGated>(
        qkv_fp8,
        d_qkv_scale,
        gate_probs,
        out_fp8,
        lse_out,
        d_inv_out_scale,
        d_amax_cur,
        scale
    );
#else
    (void)qkv_fp8;
    (void)d_qkv_scale;
    (void)gate_probs;
    (void)out_fp8;
    (void)lse_out;
    (void)d_inv_out_scale;
    (void)d_amax_cur;
    (void)scale;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

}  // namespace

void launch_attn_fwd_qkv_fp8_e4m3_g1_to_fp8_e4m3(
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    const float* gate_probs,
    std::uint8_t* out_fp8,
    float* lse_out,
    const float* d_inv_out_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (!sm120a_ffn_fused_available()) {
        throw std::runtime_error("FP8 QKV attention forward requires sm_120a");
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && heads == 8 && head_dim == 64) {
        if (gate_probs != nullptr) {
            launch_kernel_pdl(
                grid,
                96U,
                0U,
                stream,
                attn_fwd_qkv_fp8_d64_h8_kernel<true>,
                qkv_fp8,
                d_qkv_scale,
                gate_probs,
                out_fp8,
                lse_out,
                d_inv_out_scale,
                d_amax_cur,
                scale
            );
        } else {
            launch_kernel_pdl(
                grid,
                96U,
                0U,
                stream,
                attn_fwd_qkv_fp8_d64_h8_kernel<false>,
                qkv_fp8,
                d_qkv_scale,
                nullptr,
                out_fp8,
                lse_out,
                d_inv_out_scale,
                d_amax_cur,
                scale
            );
        }
    } else if (seq_len == 39 && heads == 4 && head_dim == 32) {
        if (gate_probs != nullptr) {
            attn_fwd_qkv_fp8_d32_h4_g1_kernel<<<grid, 96, 0, stream>>>(
                qkv_fp8,
                d_qkv_scale,
                gate_probs,
                out_fp8,
                lse_out,
                d_inv_out_scale,
                d_amax_cur,
                scale
            );
        } else {
            attn_fwd_qkv_fp8_d32_h4_kernel<<<grid, 96, 0, stream>>>(
                qkv_fp8,
                d_qkv_scale,
                out_fp8,
                lse_out,
                d_inv_out_scale,
                d_amax_cur,
                scale
            );
        }
    } else {
        throw std::invalid_argument("Unsupported FP8-input attention forward geometry");
    }
}

void launch_attn_fwd_qkv_fp8_e4m3_to_fp8_e4m3(
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    std::uint8_t* out_fp8,
    float* lse_out,
    const float* d_inv_out_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    launch_attn_fwd_qkv_fp8_e4m3_g1_to_fp8_e4m3(
        qkv_fp8,
        d_qkv_scale,
        nullptr,
        out_fp8,
        lse_out,
        d_inv_out_scale,
        d_amax_cur,
        batch,
        seq_len,
        heads,
        head_dim,
        stream
    );
}

}  // namespace hydra3::kernels
