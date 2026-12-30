#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "detail/attn_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using namespace detail;

// Register-resident BF16 attention kernel built on PTX mma.sync.m16n8k16,
// ldmatrix, and coalesced 16-byte global transfers for the Hydra3 geometry.
// - One warp handles 16 query rows: three warps (96 threads) for SQ = 39, and one
//   warp (32 threads) for SQ = 16.
// - Only K and V live in shared memory (6.0 KiB for D = 32), leaving enough
//   shared memory for 14 blocks per SM on sm_120.
// - Q loads use 16-byte uint4 transactions transposed inside each 4-lane quad via
//   four butterfly shuffles, and O outputs stage through dead sk for coalesced
//   16-byte uint4 global stores in both BF16 and FP8 E4M3.
template <int D, int SQ, int SKV, bool kSelectedQuery, bool kFp8Out = false, bool kGated = false>
__global__ void __launch_bounds__(((SQ + 15) / 16) * 32) attn_fwd_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const std::uint8_t* __restrict__ query_idx,
    const float* __restrict__ gate_probs,
    void* __restrict__ out_raw,
    float* __restrict__ lse_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int heads,
    float scale
) {
    constexpr int kWarps = (SQ + 15) / 16;
    constexpr int kPadKV = ((SKV + 15) / 16) * 16;  // 48 for SKV=39
    constexpr int kNTiles = (SKV + 7) / 8;  // 5 tiles (cols 0..39) for SKV=39
    constexpr int kKSteps = D / 16;  // 2 for D=32, 4 for D=64
    constexpr int kPVSteps = kPadKV / 16;  // 3 for SKV=39
    constexpr int kOTiles = D / 8;  // 4 for D=32, 8 for D=64
    constexpr int kVecCols = D / 8;  // 8 bf16 per uint4 (4 for D=32, 8 for D=64)
    constexpr int kOutU4Fp8 = D / 16;  // 16 fp8 per uint4 (2 for D=32, 4 for D=64)
    constexpr int kSwizShift = (D == 32) ? 1 : 0;
    constexpr int kSwizMask = kVecCols - 1;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    static_assert((D % 16) == 0 && (D == 32 || D == 64), "D must be 32 or 64");
    static_assert(kNTiles <= 6, "register S buffer sized for SKV <= 48");

    auto swiz_d = [](int r, int c) -> int {
        return c ^ ((r >> kSwizShift) & kSwizMask);
    };

    __shared__ __align__(128) __nv_bfloat16 sk[kPadKV * D];
    __shared__ __align__(128) __nv_bfloat16 sv[kPadKV * D];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2;  // 0..7
    const int g_col = lane & 3;  // 0..3
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const int width = heads * D;
    const int width_vec = heads * kVecCols;
    const int h_vec = h * kVecCols;

    const std::size_t qkv_batch_elems = static_cast<std::size_t>(b) *
        static_cast<std::size_t>(SKV) * static_cast<std::size_t>(3 * width);
    const auto* qkv_v = reinterpret_cast<const uint4*>(qkv + qkv_batch_elems);
    const auto* bias_v = reinterpret_cast<const uint4*>(qkv_bias);
    auto* sk_v = reinterpret_cast<uint4*>(sk);
    auto* sv_v = reinterpret_cast<uint4*>(sv);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Cooperatively load K and V into XOR-swizzled SMEM via 16B uint4 stores
    //    so all subsequent ldmatrix reads are conflict-free.
    for (int i = tid; i < kPadKV * kVecCols; i += kWarps * 32) {
        const int r = i / kVecCols;
        const int c = i & (kVecCols - 1);
        const int dst_i = r * kVecCols + swiz_d(r, c);
        if (r < SKV) {
            const std::size_t base =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width_vec) +
                static_cast<std::size_t>(h_vec + c);
            uint4 kv = qkv_v[base + static_cast<std::size_t>(width_vec)];
            uint4 vv = qkv_v[base + static_cast<std::size_t>(2 * width_vec)];
            if (bias_v != nullptr) {
                kv = add_bf16x8_u4(kv, bias_v[static_cast<std::size_t>(width_vec + h_vec + c)]);
                vv = add_bf16x8_u4(vv, bias_v[static_cast<std::size_t>(2 * width_vec + h_vec + c)]);
            }
            sk_v[dst_i] = kv;
            sv_v[dst_i] = vv;
        } else {
            sk_v[dst_i] = zero4;
            sv_v[dst_i] = zero4;
        }
    }

    // 2. Load this warp's 16 query rows via coalesced 16B uint4 transactions and
    //    transpose into A-fragment registers inside each 4-lane quad, overlapping
    //    the K and V load.
    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;
    const int qr0 = selected_query_row<kSelectedQuery>(query_idx, b, SQ, r0);
    const int qr1 = selected_query_row<kSelectedQuery>(query_idx, b, SQ, r1);

    std::uint32_t qa[kKSteps][4];
#pragma unroll
    for (int half = 0; half < D / 32; ++half) {
        const int vc = h_vec + half * 4 + g_col;
        const uint4 qb = (bias_v != nullptr) ? bias_v[static_cast<std::size_t>(vc)] : zero4;
        uint4 qv0 = zero4;
        if (qr0 >= 0) {
            qv0 = qkv_v
                [static_cast<std::size_t>(qr0) * static_cast<std::size_t>(3 * width_vec) +
                 static_cast<std::size_t>(vc)];
            if (bias_v != nullptr) {
                qv0 = add_bf16x8_u4(qv0, qb);
            }
        }
        uint4 qv1 = zero4;
        if (qr1 >= 0) {
            qv1 = qkv_v
                [static_cast<std::size_t>(qr1) * static_cast<std::size_t>(3 * width_vec) +
                 static_cast<std::size_t>(vc)];
            if (bias_v != nullptr) {
                qv1 = add_bf16x8_u4(qv1, qb);
            }
        }
        transpose_4x4_u32_quad(g_col, qv0.x, qv0.y, qv0.z, qv0.w);
        transpose_4x4_u32_quad(g_col, qv1.x, qv1.y, qv1.z, qv1.w);
        qa[half * 2 + 0][0] = qv0.x;
        qa[half * 2 + 0][1] = qv1.x;
        qa[half * 2 + 0][2] = qv0.y;
        qa[half * 2 + 0][3] = qv1.y;
        qa[half * 2 + 1][0] = qv0.z;
        qa[half * 2 + 1][1] = qv1.z;
        qa[half * 2 + 1][2] = qv0.w;
        qa[half * 2 + 1][3] = qv1.w;
    }
    __syncthreads();

    // 3. Multiply Q by K transpose via ldmatrix.x2 into register-resident FP32
    //    accumulators shaped [kNTiles][4].
    float s[kNTiles][4];
    const int k_ld_r_off = lane & 7;
    const int k_ld_c_off = (lane >> 3) & 1;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = 0.0f;
        s[t][1] = 0.0f;
        s[t][2] = 0.0f;
        s[t][3] = 0.0f;
        const int kr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            std::uint32_t b0, b1;
            const int kc = kk * 2 + k_ld_c_off;
            ldmatrix_x2(b0, b1, sk + kr * D + swiz_d(kr, kc) * 8);
            mma_m16n8k16_bf16(
                s[t][0],
                s[t][1],
                s[t][2],
                s[t][3],
                qa[kk][0],
                qa[kk][1],
                qa[kk][2],
                qa[kk][3],
                b0,
                b1
            );
        }
    }

    // 4. In-register softmax across each 4-lane quad using hardware exp2f.
    const float scale_log2e = scale * kLog2e;
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        if (t * 8 + 7 < SKV) {
            s[t][0] *= scale_log2e;
            s[t][1] *= scale_log2e;
            s[t][2] *= scale_log2e;
            s[t][3] *= scale_log2e;
        } else {
            const int col0 = t * 8 + g_col * 2;
            const int col1 = col0 + 1;
            s[t][0] = (col0 < SKV) ? (s[t][0] * scale_log2e) : -INFINITY;
            s[t][1] = (col1 < SKV) ? (s[t][1] * scale_log2e) : -INFINITY;
            s[t][2] = (col0 < SKV) ? (s[t][2] * scale_log2e) : -INFINITY;
            s[t][3] = (col1 < SKV) ? (s[t][3] * scale_log2e) : -INFINITY;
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
        if (t * 8 + 7 < SKV) {
            s[t][0] = fast_exp2f(s[t][0] - mx0);
            s[t][1] = fast_exp2f(s[t][1] - mx0);
            s[t][2] = fast_exp2f(s[t][2] - mx1);
            s[t][3] = fast_exp2f(s[t][3] - mx1);
        } else {
            const int col0 = t * 8 + g_col * 2;
            const int col1 = col0 + 1;
            s[t][0] = (col0 < SKV) ? fast_exp2f(s[t][0] - mx0) : 0.0f;
            s[t][1] = (col1 < SKV) ? fast_exp2f(s[t][1] - mx0) : 0.0f;
            s[t][2] = (col0 < SKV) ? fast_exp2f(s[t][2] - mx1) : 0.0f;
            s[t][3] = (col1 < SKV) ? fast_exp2f(s[t][3] - mx1) : 0.0f;
        }
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 += __shfl_xor_sync(kFullMask, sum0, 1);
    sum0 += __shfl_xor_sync(kFullMask, sum0, 2);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 1);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 2);

    if (lse_out != nullptr && g_col == 0) {
        const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(SQ);
        if (r0 < SQ) {
            lse_out[lse_base + static_cast<std::size_t>(r0)] = (mx0 + __log2f(sum0)) * kLn2;
        }
        if (r1 < SQ) {
            lse_out[lse_base + static_cast<std::size_t>(r1)] = (mx1 + __log2f(sum1)) * kLn2;
        }
    }

    const float inv0 = __frcp_rn(sum0);
    const float inv1 = __frcp_rn(sum1);

    // Pack normalized P directly into m16n8k16 A-fragments (zero SMEM, zero shuffles!).
    std::uint32_t pa[kPVSteps][4];
#pragma unroll
    for (int kk = 0; kk < kPVSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        pa[kk][0] = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
        pa[kk][1] = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
        if (t1 < kNTiles) {
            pa[kk][2] = pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0);
            pa[kk][3] = pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1);
        } else {
            pa[kk][2] = 0U;
            pa[kk][3] = 0U;
        }
    }

    // Ensure all warps have finished reading sk in Step 3 before reusing sk as a
    // warp-private output staging buffer for coalesced 16B global stores.
    if constexpr (kWarps > 1) {
        __syncthreads();
    } else {
        __syncwarp();
    }

    // 5. Multiply P by V with ldmatrix.x2.trans and mma.sync, optionally apply
    //    G1 per-head scalar gate in FP32, stage into sk, and emit coalesced 16B
    //    uint4 global stores to [B, SQ, H, D].
    float g0 = 1.0f;
    float g1 = 1.0f;
    if constexpr (kGated) {
        const std::size_t g_batch =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(SQ * heads);
        if (r0 < SQ) {
            g0 = gate_probs[g_batch + static_cast<std::size_t>(r0 * heads + h)];
        }
        if (r1 < SQ) {
            g1 = gate_probs[g_batch + static_cast<std::size_t>(r1 * heads + h)];
        }
    } else {
        (void)gate_probs;
        (void)g0;
        (void)g1;
    }

    const std::size_t out_base_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(SQ) *
            static_cast<std::size_t>(width) +
        static_cast<std::size_t>(h * D);
    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;
    auto* s_out_u8 = reinterpret_cast<std::uint8_t*>(sk);

    const int ld_row = lane & 15;  // threads 0..15 supply 16 rows of V for ldmatrix.x2.trans
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kPVSteps; ++kk) {
            std::uint32_t b0, b1;
            const int vr = kk * 16 + ld_row;
            const __nv_bfloat16* v_ptr = sv + vr * D + swiz_d(vr, tj) * 8;
            ldmatrix_x2_trans(b0, b1, v_ptr);
            mma_m16n8k16_bf16(o0, o1, o2, o3, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b0, b1);
        }
        if constexpr (kGated) {
            o0 *= g0;
            o1 *= g0;
            o2 *= g1;
            o3 *= g1;
        }
        if constexpr (kFp8Out) {
            if (r0 < SQ) {
                local_max = fmaxf(local_max, fmaxf(fabsf(o0), fabsf(o1)));
            }
            if (r1 < SQ) {
                local_max = fmaxf(local_max, fmaxf(fabsf(o2), fabsf(o3)));
            }
            const std::uint32_t p01 =
                static_cast<std::uint32_t>(pack_fp8x2_e4m3(o0 * inv_scale, o1 * inv_scale));
            const std::uint32_t p23 =
                static_cast<std::uint32_t>(pack_fp8x2_e4m3(o2 * inv_scale, o3 * inv_scale));
            const std::uint32_t peer01 = __shfl_xor_sync(kFullMask, p01, 1);
            const std::uint32_t peer23 = __shfl_xor_sync(kFullMask, p23, 1);
            if ((lane & 1) == 0) {
                const int c_byte = tj * 8 + g_col * 2;
                const int ch = c_byte >> 4;
                const int in_ch = c_byte & 15;
                *reinterpret_cast<std::uint32_t*>(
                    s_out_u8 + r0 * D + swiz_fp8_d<D>(r0, ch) * 16 + in_ch
                ) = p01 | (peer01 << 16U);
                *reinterpret_cast<std::uint32_t*>(
                    s_out_u8 + r1 * D + swiz_fp8_d<D>(r1, ch) * 16 + in_ch
                ) = p23 | (peer23 << 16U);
            }
        } else {
            *reinterpret_cast<std::uint32_t*>(sk + r0 * D + swiz_d(r0, tj) * 8 + g_col * 2) =
                pack_bf16x2(o0, o1);
            *reinterpret_cast<std::uint32_t*>(sk + r1 * D + swiz_d(r1, tj) * 8 + g_col * 2) =
                pack_bf16x2(o2, o3);
        }
    }

    __syncwarp();
    if constexpr (kFp8Out) {
        auto* dst_u8 = static_cast<std::uint8_t*>(out_raw) + out_base_off;
#pragma unroll
        for (int idx = lane; idx < 16 * kOutU4Fp8; idx += 32) {
            const int r = q_base_r + (idx / kOutU4Fp8);
            const int ch = idx & (kOutU4Fp8 - 1);
            if (r < SQ) {
                const uint4 v =
                    *reinterpret_cast<const uint4*>(s_out_u8 + r * D + swiz_fp8_d<D>(r, ch) * 16);
                *reinterpret_cast<uint4*>(
                    dst_u8 + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(ch * 16)
                ) = v;
            }
        }
        if (d_amax_cur != nullptr) {
            local_max = warp_max_attn(local_max);
            if (lane == 0) {
                atomic_max_amax_u32(d_amax_cur, local_max);
            }
        }
    } else {
        (void)inv_scale;
        (void)local_max;
        (void)s_out_u8;
        (void)d_amax_cur;
        auto* dst_bf16 = static_cast<__nv_bfloat16*>(out_raw) + out_base_off;
#pragma unroll
        for (int idx = lane; idx < 16 * kVecCols; idx += 32) {
            const int r = q_base_r + (idx / kVecCols);
            const int c = idx & (kVecCols - 1);
            if (r < SQ) {
                const uint4 v = *reinterpret_cast<const uint4*>(sk + r * D + swiz_d(r, c) * 8);
                *reinterpret_cast<uint4*>(
                    dst_bf16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(c * 8)
                ) = v;
            }
        }
    }
}

}  // namespace

void launch_attn_fwd_qkv_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* out,
    float* lse_out,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    const __nv_bfloat16* qkv_bias
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && head_dim == 32) {
        attn_fwd_qkv_bf16_kernel<32, 39, 39, false, false, false><<<grid, 96, 0, stream>>>(
            qkv,
            qkv_bias,
            nullptr,
            nullptr,
            out,
            lse_out,
            nullptr,
            nullptr,
            heads,
            scale
        );
    } else if (seq_len == 39 && head_dim == 64) {
        attn_fwd_qkv_bf16_kernel<64, 39, 39, false, false, false><<<grid, 96, 0, stream>>>(
            qkv,
            qkv_bias,
            nullptr,
            nullptr,
            out,
            lse_out,
            nullptr,
            nullptr,
            heads,
            scale
        );
    } else {
        throw std::invalid_argument(
            "Unsupported BF16 attention geometry (S=" + std::to_string(seq_len) +
            ", D=" + std::to_string(head_dim) + ")"
        );
    }
}

void launch_attn_fwd_qkv_bf16_g1_to_fp8_e4m3(
    const __nv_bfloat16* qkv,
    const float* gate_probs,
    std::uint8_t* out_fp8,
    float* lse_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    const __nv_bfloat16* qkv_bias
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool gated = (gate_probs != nullptr);
    if (seq_len == 39 && head_dim == 32) {
        if (gated) {
            attn_fwd_qkv_bf16_kernel<32, 39, 39, false, true, true><<<grid, 96, 0, stream>>>(
                qkv,
                qkv_bias,
                nullptr,
                gate_probs,
                out_fp8,
                lse_out,
                d_inv_scale,
                d_amax_cur,
                heads,
                scale
            );
        } else {
            attn_fwd_qkv_bf16_kernel<32, 39, 39, false, true, false><<<grid, 96, 0, stream>>>(
                qkv,
                qkv_bias,
                nullptr,
                nullptr,
                out_fp8,
                lse_out,
                d_inv_scale,
                d_amax_cur,
                heads,
                scale
            );
        }
    } else if (seq_len == 39 && head_dim == 64) {
        if (gated) {
            attn_fwd_qkv_bf16_kernel<64, 39, 39, false, true, true><<<grid, 96, 0, stream>>>(
                qkv,
                qkv_bias,
                nullptr,
                gate_probs,
                out_fp8,
                lse_out,
                d_inv_scale,
                d_amax_cur,
                heads,
                scale
            );
        } else {
            attn_fwd_qkv_bf16_kernel<64, 39, 39, false, true, false><<<grid, 96, 0, stream>>>(
                qkv,
                qkv_bias,
                nullptr,
                nullptr,
                out_fp8,
                lse_out,
                d_inv_scale,
                d_amax_cur,
                heads,
                scale
            );
        }
    } else {
        throw std::invalid_argument("Unsupported FP8 attention forward geometry");
    }
}

void launch_attn_fwd_qkv_bf16_to_fp8_e4m3(
    const __nv_bfloat16* qkv,
    std::uint8_t* out_fp8,
    float* lse_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    const __nv_bfloat16* qkv_bias
) {
    launch_attn_fwd_qkv_bf16_g1_to_fp8_e4m3(
        qkv,
        nullptr,
        out_fp8,
        lse_out,
        d_inv_scale,
        d_amax_cur,
        batch,
        seq_len,
        heads,
        head_dim,
        stream,
        qkv_bias
    );
}

void launch_attn_fwd_qkv_selected_bf16(
    const __nv_bfloat16* qkv,
    const std::uint8_t* query_idx,
    __nv_bfloat16* out,
    int batch,
    int sq,
    int skv,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (sq == 16 && skv == 39 && head_dim == 32) {
        attn_fwd_qkv_bf16_kernel<32, 16, 39, true, false, false><<<grid, 32, 0, stream>>>(
            qkv,
            nullptr,
            query_idx,
            nullptr,
            out,
            nullptr,
            nullptr,
            nullptr,
            heads,
            scale
        );
    } else if (sq == 16 && skv == 39 && head_dim == 64) {
        attn_fwd_qkv_bf16_kernel<64, 16, 39, true, false, false><<<grid, 32, 0, stream>>>(
            qkv,
            nullptr,
            query_idx,
            nullptr,
            out,
            nullptr,
            nullptr,
            nullptr,
            heads,
            scale
        );
    } else {
        throw std::invalid_argument("Unsupported selected-query BF16 attention geometry");
    }
}

}  // namespace hydra3::kernels
