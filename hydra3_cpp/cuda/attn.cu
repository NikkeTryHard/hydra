#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ std::uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ std::uint32_t add_bf16x2_u32(std::uint32_t a, std::uint32_t b) {
    const __nv_bfloat162 pa = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 pb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162 s = __hadd2(pa, pb);
    return *reinterpret_cast<const std::uint32_t*>(&s);
}

__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
    return make_uint4(
        add_bf16x2_u32(a.x, b.x),
        add_bf16x2_u32(a.y, b.y),
        add_bf16x2_u32(a.z, b.z),
        add_bf16x2_u32(a.w, b.w)
    );
}

template <bool kSelectedQuery>
__device__ __forceinline__ int selected_query_row(
    const std::uint8_t* query_idx,
    int batch_index,
    int seq_len,
    int row
) {
    if (row >= seq_len) {
        return -1;
    }
    if constexpr (kSelectedQuery) {
        const std::size_t base =
            static_cast<std::size_t>(batch_index) * static_cast<std::size_t>(seq_len);
        return static_cast<int>(query_idx[base + static_cast<std::size_t>(row)]);
    }
    return row;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

// Register-resident BF16 attention kernel built on the PTX mma.sync.m16n8k16
// instruction and shaped for the Hydra3 geometry.
// - One warp handles 16 query rows: three warps (96 threads) for SQ = 39, and one
//   warp (32 threads) for SQ = 16.
// - Only K and V live in shared memory. For D = 32 that is 6.1 KiB, which allows
//   16 blocks per SM and full occupancy.
// - Q, the scores S, the in-warp quad-reduced softmax P, and the output O all
//   stay in registers.
// - Nothing round-trips through shared memory between Q times K transpose,
//   softmax, and P times V, because the C fragment and the A fragment are the
//   same registers.
// - Reads the interleaved QKV [B, SKV, 3, H, D] layout and writes O [B, SQ, H, D]
//   directly.
template <int D, int SQ, int SKV, bool kSelectedQuery>
__global__ void __launch_bounds__(((SQ + 15) / 16) * 32) attn_fwd_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const std::uint8_t* __restrict__ query_idx,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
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
    static_assert((D % 16) == 0 && (D == 32 || D == 64), "D must be 32 or 64");
    static_assert(kNTiles <= 6, "register S buffer sized for SKV <= 48");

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

    // 1. Cooperatively load K and V into SMEM using 16B uint4 transactions (only 1 syncthreads!).
    for (int i = tid; i < kPadKV * kVecCols; i += kWarps * 32) {
        const int r = i / kVecCols;
        const int c = i & (kVecCols - 1);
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
            sk_v[i] = kv;
            sv_v[i] = vv;
        } else {
            sk_v[i] = zero4;
            sv_v[i] = zero4;
        }
    }

    // 2. Load this warp's 16 query rows directly into the A-fragment registers,
    //    overlapping the K and V load.
    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;
    const int qr0 = selected_query_row<kSelectedQuery>(query_idx, b, SQ, r0);
    const int qr1 = selected_query_row<kSelectedQuery>(query_idx, b, SQ, r1);

    const __nv_bfloat16* q_base_ptr = qkv + qkv_batch_elems + static_cast<std::size_t>(h * D);
    const __nv_bfloat16* qb_ptr =
        (qkv_bias != nullptr) ? (qkv_bias + static_cast<std::size_t>(h * D)) : nullptr;
    std::uint32_t qa[kKSteps][4];
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const int c0 = kk * 16 + g_col * 2;
        const int c1 = c0 + 8;
        const std::uint32_t qb0 =
            (qb_ptr != nullptr) ? *reinterpret_cast<const std::uint32_t*>(qb_ptr + c0) : 0U;
        const std::uint32_t qb1 =
            (qb_ptr != nullptr) ? *reinterpret_cast<const std::uint32_t*>(qb_ptr + c1) : 0U;
        if (qr0 >= 0) {
            const __nv_bfloat16* row_p =
                q_base_ptr + static_cast<std::size_t>(qr0) * static_cast<std::size_t>(3 * width);
            std::uint32_t q0 = *reinterpret_cast<const std::uint32_t*>(row_p + c0);
            std::uint32_t q2 = *reinterpret_cast<const std::uint32_t*>(row_p + c1);
            if (qb_ptr != nullptr) {
                q0 = add_bf16x2_u32(q0, qb0);
                q2 = add_bf16x2_u32(q2, qb1);
            }
            qa[kk][0] = q0;
            qa[kk][2] = q2;
        } else {
            qa[kk][0] = 0U;
            qa[kk][2] = 0U;
        }
        if (qr1 >= 0) {
            const __nv_bfloat16* row_p =
                q_base_ptr + static_cast<std::size_t>(qr1) * static_cast<std::size_t>(3 * width);
            std::uint32_t q1 = *reinterpret_cast<const std::uint32_t*>(row_p + c0);
            std::uint32_t q3 = *reinterpret_cast<const std::uint32_t*>(row_p + c1);
            if (qb_ptr != nullptr) {
                q1 = add_bf16x2_u32(q1, qb0);
                q3 = add_bf16x2_u32(q3, qb1);
            }
            qa[kk][1] = q1;
            qa[kk][3] = q3;
        } else {
            qa[kk][1] = 0U;
            qa[kk][3] = 0U;
        }
    }
    __syncthreads();

    // 3. Multiply Q by K transpose into fully register-resident FP32 accumulators
    //    shaped [kNTiles][4].
    float s[kNTiles][4];
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = 0.0f;
        s[t][1] = 0.0f;
        s[t][2] = 0.0f;
        s[t][3] = 0.0f;
        const int k_row = t * 8 + g_row;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            const int kc0 = kk * 16 + g_col * 2;
            const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(sk + k_row * D + kc0);
            const std::uint32_t b1 =
                *reinterpret_cast<const std::uint32_t*>(sk + k_row * D + kc0 + 8);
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

    // 4. In-register softmax across each 4-lane quad (rows r0 and r1 independently).
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        const int col0 = t * 8 + g_col * 2;
        const int col1 = col0 + 1;
        s[t][0] = (col0 < SKV) ? (s[t][0] * scale) : -INFINITY;
        s[t][1] = (col1 < SKV) ? (s[t][1] * scale) : -INFINITY;
        s[t][2] = (col0 < SKV) ? (s[t][2] * scale) : -INFINITY;
        s[t][3] = (col1 < SKV) ? (s[t][3] * scale) : -INFINITY;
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
        const int col0 = t * 8 + g_col * 2;
        const int col1 = col0 + 1;
        s[t][0] = (col0 < SKV) ? __expf(s[t][0] - mx0) : 0.0f;
        s[t][1] = (col1 < SKV) ? __expf(s[t][1] - mx0) : 0.0f;
        s[t][2] = (col0 < SKV) ? __expf(s[t][2] - mx1) : 0.0f;
        s[t][3] = (col1 < SKV) ? __expf(s[t][3] - mx1) : 0.0f;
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
            lse_out[lse_base + static_cast<std::size_t>(r0)] = mx0 + __logf(sum0);
        }
        if (r1 < SQ) {
            lse_out[lse_base + static_cast<std::size_t>(r1)] = mx1 + __logf(sum1);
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

    // 5. Multiply P by V with ldmatrix.x2.trans and mma.sync, then store straight
    //    to [B, SQ, H, D].
    __nv_bfloat16* out_base = out +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(SQ) *
            static_cast<std::size_t>(width) +
        static_cast<std::size_t>(h * D);

    const int ld_row = lane & 15;  // threads 0..15 supply 16 rows of V for ldmatrix.x2.trans
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kPVSteps; ++kk) {
            std::uint32_t b0, b1;
            const __nv_bfloat16* v_ptr = sv + (kk * 16 + ld_row) * D + tj * 8;
            ldmatrix_x2_trans(b0, b1, v_ptr);
            mma_m16n8k16_bf16(o0, o1, o2, o3, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b0, b1);
        }
        const int col = tj * 8 + g_col * 2;
        if (r0 < SQ) {
            *reinterpret_cast<std::uint32_t*>(
                out_base + static_cast<std::size_t>(r0) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col)
            ) = pack_bf16x2(o0, o1);
        }
        if (r1 < SQ) {
            *reinterpret_cast<std::uint32_t*>(
                out_base + static_cast<std::size_t>(r1) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col)
            ) = pack_bf16x2(o2, o3);
        }
    }
}

// Exact FP32 reference attention kernel, used for parity checks and gradient checks.
template <int D, int S>
__global__ void __launch_bounds__(128) attn_fwd_qkv_fp32_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    int heads,
    float scale
) {
    __shared__ __align__(128) float sq[S * D];
    __shared__ __align__(128) float sk[S * D];
    __shared__ __align__(128) float sv[S * D];
    __shared__ __align__(128) float sp[S * S];

    const int lane = static_cast<int>(threadIdx.x);
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const int width = heads * D;
    const std::size_t qkv_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
        static_cast<std::size_t>(3 * width);
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(D);

    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        const std::size_t row_base = qkv_base +
            static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width) + h_off +
            static_cast<std::size_t>(c);
        sq[i] = qkv[row_base];
        sk[i] = qkv[row_base + static_cast<std::size_t>(width)];
        sv[i] = qkv[row_base + static_cast<std::size_t>(2 * width)];
    }
    __syncthreads();

    for (int i = lane; i < S * S; i += static_cast<int>(blockDim.x)) {
        const int r = i / S;
        const int c = i - r * S;
        float acc = 0.0f;
        for (int k = 0; k < D; ++k) {
            acc += sq[r * D + k] * sk[c * D + k];
        }
        sp[i] = acc * scale;
    }
    __syncthreads();

    if (lane < S) {
        float* row = sp + lane * S;
        float mx = -INFINITY;
        for (int j = 0; j < S; ++j) {
            mx = fmaxf(mx, row[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < S; ++j) {
            const float e = expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        if (lse_out != nullptr) {
            lse_out
                [static_cast<std::size_t>(bh) * static_cast<std::size_t>(S) +
                 static_cast<std::size_t>(lane)] = mx + logf(sum);
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < S; ++j) {
            row[j] *= inv;
        }
    }
    __syncthreads();

    const std::size_t out_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
            static_cast<std::size_t>(width) +
        h_off;
    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        float acc = 0.0f;
        for (int j = 0; j < S; ++j) {
            acc += sp[r * S + j] * sv[j * D + c];
        }
        out[out_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(c)] = acc;
    }
}

// Register-resident BF16 attention backward pass, built on PTX mma.sync.m16n8k16
// and ldmatrix.
// - Three warps (96 threads) for S = 39, using only 21.5 KiB of shared memory,
//   which allows four blocks per SM on Blackwell, with two barriers.
// - Recomputes P, dP, the quad-reduced rowdot, dS, and dQ entirely in registers,
//   with no shared-memory staging.
// - Reads the interleaved QKV [B, S, 3, H, D], dO [B, S, H, D], and LSE
//   [B, H, S] layouts directly, and writes dQKV [B, S, 3, H, D] directly with
//   coalesced bf16x2 stores.
template <int D, int S, bool kAccBias>
__global__ void __launch_bounds__(((S + 15) / 16) * 32) attn_bwd_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const __nv_bfloat16* __restrict__ dout,
    const float* __restrict__ lse,
    __nv_bfloat16* __restrict__ dqkv,
    float* __restrict__ dqkv_bias_grad_f32,
    int heads,
    float scale
) {
    constexpr int kWarps = (S + 15) / 16;  // 3 for S=39
    constexpr int kPad = kWarps * 16;  // 48
    constexpr int kNTiles = (S + 7) / 8;  // 5 (cols 0..39)
    constexpr int kKSteps = D / 16;  // 2 for D=32, 4 for D=64
    constexpr int kPSteps = kPad / 16;  // 3 for S=39
    constexpr int kOTiles = D / 8;  // 4 for D=32, 8 for D=64
    constexpr int kVecCols = D / 8;  // 4 or 8
    static_assert((D == 32 || D == 64) && kNTiles <= 6, "geometry check");

    __shared__ __align__(128) __nv_bfloat16 sq[kPad * D];
    __shared__ __align__(128) __nv_bfloat16 sk[kPad * D];
    __shared__ __align__(128) __nv_bfloat16 sv[kPad * D];
    __shared__ __align__(128) __nv_bfloat16 sdo[kPad * D];
    __shared__ __align__(128) __nv_bfloat16 sp[kPad * kPad];
    __shared__ __align__(128) __nv_bfloat16 sds[kPad * kPad];
    __shared__ float sb[kAccBias ? 3 : 1][kAccBias ? kWarps : 1][kAccBias ? D : 1];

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

    const std::size_t qkv_batch_elems = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
        static_cast<std::size_t>(3 * width);
    const auto* qkv_v = reinterpret_cast<const uint4*>(qkv + qkv_batch_elems);
    const auto* bias_v = reinterpret_cast<const uint4*>(qkv_bias);
    const auto* do_v = reinterpret_cast<const uint4*>(dout) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
            static_cast<std::size_t>(width_vec) +
        static_cast<std::size_t>(h_vec);
    auto* sq_v = reinterpret_cast<uint4*>(sq);
    auto* sk_v = reinterpret_cast<uint4*>(sk);
    auto* sv_v = reinterpret_cast<uint4*>(sv);
    auto* sdo_v = reinterpret_cast<uint4*>(sdo);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Load Q, K, V, dO into SMEM via 16B uint4 transactions (zero-pad rows S..kPad-1).
    for (int i = tid; i < kPad * kVecCols; i += kWarps * 32) {
        const int r = i / kVecCols;
        const int c = i & (kVecCols - 1);
        if (r < S) {
            const std::size_t base =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width_vec) +
                static_cast<std::size_t>(h_vec + c);
            uint4 qv = qkv_v[base];
            uint4 kv = qkv_v[base + static_cast<std::size_t>(width_vec)];
            uint4 vv = qkv_v[base + static_cast<std::size_t>(2 * width_vec)];
            if (bias_v != nullptr) {
                qv = add_bf16x8_u4(qv, bias_v[static_cast<std::size_t>(h_vec + c)]);
                kv = add_bf16x8_u4(kv, bias_v[static_cast<std::size_t>(width_vec + h_vec + c)]);
                vv = add_bf16x8_u4(vv, bias_v[static_cast<std::size_t>(2 * width_vec + h_vec + c)]);
            }
            sq_v[i] = qv;
            sk_v[i] = kv;
            sv_v[i] = vv;
            sdo_v[i] = do_v
                [static_cast<std::size_t>(r) * static_cast<std::size_t>(width_vec) +
                 static_cast<std::size_t>(c)];
        } else {
            sq_v[i] = zero4;
            sk_v[i] = zero4;
            sv_v[i] = zero4;
            sdo_v[i] = zero4;
        }
    }
    __syncthreads();  // Barrier 1: Q, K, V, dO ready

    const int r0 = warp * 16 + g_row;
    const int r1 = r0 + 8;
    const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(S);
    const float lse0 = (r0 < S) ? lse[lse_base + static_cast<std::size_t>(r0)] : 0.0f;
    const float lse1 = (r1 < S) ? lse[lse_base + static_cast<std::size_t>(r1)] : 0.0f;

    // 2. Phase A, where the warp owns query rows r0 and r1: multiply Q by K
    //    transpose, then keep P in registers and in sp[kPad, kPad].
    std::uint32_t fa[kKSteps][4];
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const int c0 = kk * 16 + g_col * 2;
        fa[kk][0] = *reinterpret_cast<const std::uint32_t*>(sq + r0 * D + c0);
        fa[kk][1] = *reinterpret_cast<const std::uint32_t*>(sq + r1 * D + c0);
        fa[kk][2] = *reinterpret_cast<const std::uint32_t*>(sq + r0 * D + c0 + 8);
        fa[kk][3] = *reinterpret_cast<const std::uint32_t*>(sq + r1 * D + c0 + 8);
    }

    float p_reg[kNTiles][4];
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        p_reg[t][0] = 0.0f;
        p_reg[t][1] = 0.0f;
        p_reg[t][2] = 0.0f;
        p_reg[t][3] = 0.0f;
        const int kr = t * 8 + g_row;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            const int kc = kk * 16 + g_col * 2;
            const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(sk + kr * D + kc);
            const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(sk + kr * D + kc + 8);
            mma_m16n8k16_bf16(
                p_reg[t][0],
                p_reg[t][1],
                p_reg[t][2],
                p_reg[t][3],
                fa[kk][0],
                fa[kk][1],
                fa[kk][2],
                fa[kk][3],
                b0,
                b1
            );
        }
        const int col0 = t * 8 + g_col * 2;
        const int col1 = col0 + 1;
        p_reg[t][0] = (r0 < S && col0 < S) ? __expf(p_reg[t][0] * scale - lse0) : 0.0f;
        p_reg[t][1] = (r0 < S && col1 < S) ? __expf(p_reg[t][1] * scale - lse0) : 0.0f;
        p_reg[t][2] = (r1 < S && col0 < S) ? __expf(p_reg[t][2] * scale - lse1) : 0.0f;
        p_reg[t][3] = (r1 < S && col1 < S) ? __expf(p_reg[t][3] * scale - lse1) : 0.0f;
        *reinterpret_cast<std::uint32_t*>(sp + r0 * kPad + col0) =
            pack_bf16x2(p_reg[t][0], p_reg[t][1]);
        *reinterpret_cast<std::uint32_t*>(sp + r1 * kPad + col0) =
            pack_bf16x2(p_reg[t][2], p_reg[t][3]);
    }
    if constexpr (kNTiles * 8 < kPad) {
        const int pad_c = kNTiles * 8 + g_col * 2;
        *reinterpret_cast<std::uint32_t*>(sp + r0 * kPad + pad_c) = 0U;
        *reinterpret_cast<std::uint32_t*>(sp + r1 * kPad + pad_c) = 0U;
    }

    // 3. Multiply dO by V transpose, reusing the fa registers for dO, and build
    //    the quad-reduced rowdot, the sum of P times dP.
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const int c0 = kk * 16 + g_col * 2;
        fa[kk][0] = *reinterpret_cast<const std::uint32_t*>(sdo + r0 * D + c0);
        fa[kk][1] = *reinterpret_cast<const std::uint32_t*>(sdo + r1 * D + c0);
        fa[kk][2] = *reinterpret_cast<const std::uint32_t*>(sdo + r0 * D + c0 + 8);
        fa[kk][3] = *reinterpret_cast<const std::uint32_t*>(sdo + r1 * D + c0 + 8);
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
        const int vr = t * 8 + g_row;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            const int vc = kk * 16 + g_col * 2;
            const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(sv + vr * D + vc);
            const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(sv + vr * D + vc + 8);
            mma_m16n8k16_bf16(
                dp_reg[t][0],
                dp_reg[t][1],
                dp_reg[t][2],
                dp_reg[t][3],
                fa[kk][0],
                fa[kk][1],
                fa[kk][2],
                fa[kk][3],
                b0,
                b1
            );
        }
        dot0 += p_reg[t][0] * dp_reg[t][0] + p_reg[t][1] * dp_reg[t][1];
        dot1 += p_reg[t][2] * dp_reg[t][2] + p_reg[t][3] * dp_reg[t][3];
    }
    dot0 += __shfl_xor_sync(kFullMask, dot0, 1);
    dot0 += __shfl_xor_sync(kFullMask, dot0, 2);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 1);
    dot1 += __shfl_xor_sync(kFullMask, dot1, 2);

    // 4. Compute dS as P times (dP minus rowdot) times scale. Pack the result
    //    into dsa[kPSteps][4] and also store it in sds[kPad, kPad].
    std::uint32_t dsa[kPSteps][4];
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        const int c0 = t0 * 8 + g_col * 2;
        const std::uint32_t a0 = pack_bf16x2(
            p_reg[t0][0] * (dp_reg[t0][0] - dot0) * scale,
            p_reg[t0][1] * (dp_reg[t0][1] - dot0) * scale
        );
        const std::uint32_t a1 = pack_bf16x2(
            p_reg[t0][2] * (dp_reg[t0][2] - dot1) * scale,
            p_reg[t0][3] * (dp_reg[t0][3] - dot1) * scale
        );
        dsa[kk][0] = a0;
        dsa[kk][1] = a1;
        *reinterpret_cast<std::uint32_t*>(sds + r0 * kPad + c0) = a0;
        *reinterpret_cast<std::uint32_t*>(sds + r1 * kPad + c0) = a1;
        if (t1 < kNTiles) {
            const int c1 = t1 * 8 + g_col * 2;
            const std::uint32_t a2 = pack_bf16x2(
                p_reg[t1][0] * (dp_reg[t1][0] - dot0) * scale,
                p_reg[t1][1] * (dp_reg[t1][1] - dot0) * scale
            );
            const std::uint32_t a3 = pack_bf16x2(
                p_reg[t1][2] * (dp_reg[t1][2] - dot1) * scale,
                p_reg[t1][3] * (dp_reg[t1][3] - dot1) * scale
            );
            dsa[kk][2] = a2;
            dsa[kk][3] = a3;
            *reinterpret_cast<std::uint32_t*>(sds + r0 * kPad + c1) = a2;
            *reinterpret_cast<std::uint32_t*>(sds + r1 * kPad + c1) = a3;
        } else {
            dsa[kk][2] = 0U;
            dsa[kk][3] = 0U;
        }
    }
    if constexpr (kNTiles * 8 < kPad) {
        const int pad_c = kNTiles * 8 + g_col * 2;
        *reinterpret_cast<std::uint32_t*>(sds + r0 * kPad + pad_c) = 0U;
        *reinterpret_cast<std::uint32_t*>(sds + r1 * kPad + pad_c) = 0U;
    }

    auto acc_comp_bias = [&](int comp, int col, float o0, float o1, float o2, float o3) {
        if constexpr (kAccBias) {
            float ve = (r0 < S ? o0 : 0.0f) + (r1 < S ? o2 : 0.0f);
            float vo = (r0 < S ? o1 : 0.0f) + (r1 < S ? o3 : 0.0f);
            ve += __shfl_xor_sync(kFullMask, ve, 4);
            ve += __shfl_xor_sync(kFullMask, ve, 8);
            ve += __shfl_xor_sync(kFullMask, ve, 16);
            vo += __shfl_xor_sync(kFullMask, vo, 4);
            vo += __shfl_xor_sync(kFullMask, vo, 8);
            vo += __shfl_xor_sync(kFullMask, vo, 16);
            if (g_row == 0) {
                sb[comp][warp][col] = ve;
                sb[comp][warp][col + 1] = vo;
            }
        }
    };

    // 5. Multiply dS by K straight from the dsa registers and write the result to
    //    dqkv, component 0.
    __nv_bfloat16* dqkv_base = dqkv + qkv_batch_elems + static_cast<std::size_t>(h * D);
    const int ld_row = lane & 15;
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            std::uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, sk + (kk * 16 + ld_row) * D + tj * 8);
            mma_m16n8k16_bf16(
                o0,
                o1,
                o2,
                o3,
                dsa[kk][0],
                dsa[kk][1],
                dsa[kk][2],
                dsa[kk][3],
                b0,
                b1
            );
        }
        const int col = tj * 8 + g_col * 2;
        if (r0 < S) {
            *reinterpret_cast<std::uint32_t*>(
                dqkv_base + static_cast<std::size_t>(r0) * static_cast<std::size_t>(3 * width) +
                static_cast<std::size_t>(col)
            ) = pack_bf16x2(o0, o1);
        }
        if (r1 < S) {
            *reinterpret_cast<std::uint32_t*>(
                dqkv_base + static_cast<std::size_t>(r1) * static_cast<std::size_t>(3 * width) +
                static_cast<std::size_t>(col)
            ) = pack_bf16x2(o2, o3);
        }
        acc_comp_bias(0, col, o0, o1, o2, o3);
    }

    __syncthreads();  // Barrier 2: sp and sds complete for Phase B

    // 6. Phase B, where the warp owns key and value rows r0 and r1: multiply P
    //    transpose by dO and write to dqkv, component 2.
    const int tr_r = ((lane & 16) >> 1) + (lane & 7);
    const int tr_c = warp * 16 + (lane & 8);
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        ldmatrix_x4_trans(
            dsa[kk][0],
            dsa[kk][1],
            dsa[kk][2],
            dsa[kk][3],
            sp + (kk * 16 + tr_r) * kPad + tr_c
        );
    }
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            std::uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, sdo + (kk * 16 + ld_row) * D + tj * 8);
            mma_m16n8k16_bf16(
                o0,
                o1,
                o2,
                o3,
                dsa[kk][0],
                dsa[kk][1],
                dsa[kk][2],
                dsa[kk][3],
                b0,
                b1
            );
        }
        const int col = tj * 8 + g_col * 2;
        if (r0 < S) {
            *reinterpret_cast<std::uint32_t*>(
                dqkv_base + static_cast<std::size_t>(r0) * static_cast<std::size_t>(3 * width) +
                static_cast<std::size_t>(2 * width + col)
            ) = pack_bf16x2(o0, o1);
        }
        if (r1 < S) {
            *reinterpret_cast<std::uint32_t*>(
                dqkv_base + static_cast<std::size_t>(r1) * static_cast<std::size_t>(3 * width) +
                static_cast<std::size_t>(2 * width + col)
            ) = pack_bf16x2(o2, o3);
        }
        acc_comp_bias(2, col, o0, o1, o2, o3);
    }

    // 7. Multiply dS transpose by Q and write to dqkv, component 1.
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        ldmatrix_x4_trans(
            dsa[kk][0],
            dsa[kk][1],
            dsa[kk][2],
            dsa[kk][3],
            sds + (kk * 16 + tr_r) * kPad + tr_c
        );
    }
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            std::uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, sq + (kk * 16 + ld_row) * D + tj * 8);
            mma_m16n8k16_bf16(
                o0,
                o1,
                o2,
                o3,
                dsa[kk][0],
                dsa[kk][1],
                dsa[kk][2],
                dsa[kk][3],
                b0,
                b1
            );
        }
        const int col = tj * 8 + g_col * 2;
        if (r0 < S) {
            *reinterpret_cast<std::uint32_t*>(
                dqkv_base + static_cast<std::size_t>(r0) * static_cast<std::size_t>(3 * width) +
                static_cast<std::size_t>(width + col)
            ) = pack_bf16x2(o0, o1);
        }
        if (r1 < S) {
            *reinterpret_cast<std::uint32_t*>(
                dqkv_base + static_cast<std::size_t>(r1) * static_cast<std::size_t>(3 * width) +
                static_cast<std::size_t>(width + col)
            ) = pack_bf16x2(o2, o3);
        }
        acc_comp_bias(1, col, o0, o1, o2, o3);
    }

    if constexpr (kAccBias) {
        __syncthreads();
        for (int idx = tid; idx < 3 * D; idx += kWarps * 32) {
            const int comp = idx / D;
            const int col = idx - comp * D;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                tot += sb[comp][w][col];
            }
            atomicAdd(&dqkv_bias_grad_f32[comp * width + h * D + col], tot);
        }
    }
}

// Exact FP32 reference attention backward pass, used for parity checks and
// finite-difference gradient checks.
template <int D, int S>
__global__ void __launch_bounds__(128) attn_bwd_qkv_fp32_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    float* __restrict__ dqkv,
    int heads,
    float scale
) {
    __shared__ __align__(128) float sq[S * D];
    __shared__ __align__(128) float sk[S * D];
    __shared__ __align__(128) float sdo[S * D];
    __shared__ __align__(128) float sp[S * S];
    __shared__ __align__(128) float sds[S * S];
    __shared__ float lse_s[S];

    const int lane = static_cast<int>(threadIdx.x);
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const int width = heads * D;
    const std::size_t qkv_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
        static_cast<std::size_t>(3 * width);
    const std::size_t do_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S) * static_cast<std::size_t>(width);
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(D);

    if (lane < S) {
        lse_s[lane] =
            lse[static_cast<std::size_t>(bh) * static_cast<std::size_t>(S) +
                static_cast<std::size_t>(lane)];
    }
    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        const std::size_t rbase = qkv_base +
            static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width) + h_off +
            static_cast<std::size_t>(c);
        sq[i] = qkv[rbase];
        sk[i] = qkv[rbase + static_cast<std::size_t>(width)];
        sdo[i] = dout
            [do_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) + h_off +
             static_cast<std::size_t>(c)];
    }
    __syncthreads();

    for (int i = lane; i < S * S; i += static_cast<int>(blockDim.x)) {
        const int r = i / S;
        const int c = i - r * S;
        const std::size_t v_row = qkv_base +
            static_cast<std::size_t>(c) * static_cast<std::size_t>(3 * width) +
            static_cast<std::size_t>(2 * width) + h_off;
        float s_acc = 0.0f;
        float dp_acc = 0.0f;
        for (int k = 0; k < D; ++k) {
            s_acc += sq[r * D + k] * sk[c * D + k];
            dp_acc += sdo[r * D + k] * qkv[v_row + static_cast<std::size_t>(k)];
        }
        sp[i] = expf(s_acc * scale - lse_s[r]);
        sds[i] = dp_acc;
    }
    __syncthreads();

    if (lane < S) {
        float dot = 0.0f;
        for (int j = 0; j < S; ++j) {
            dot += sp[lane * S + j] * sds[lane * S + j];
        }
        for (int j = 0; j < S; ++j) {
            sds[lane * S + j] = sp[lane * S + j] * (sds[lane * S + j] - dot) * scale;
        }
    }
    __syncthreads();

    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        float dq = 0.0f;
        float dk = 0.0f;
        float dv = 0.0f;
        for (int j = 0; j < S; ++j) {
            dq += sds[r * S + j] * sk[j * D + c];
            dk += sds[j * S + r] * sq[j * D + c];
            dv += sp[j * S + r] * sdo[j * D + c];
        }
        const std::size_t rbase = qkv_base +
            static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width) + h_off +
            static_cast<std::size_t>(c);
        dqkv[rbase] = dq;
        dqkv[rbase + static_cast<std::size_t>(width)] = dk;
        dqkv[rbase + static_cast<std::size_t>(2 * width)] = dv;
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
        attn_fwd_qkv_bf16_kernel<32, 39, 39, false>
            <<<grid, 96, 0, stream>>>(qkv, qkv_bias, nullptr, out, lse_out, heads, scale);
    } else if (seq_len == 39 && head_dim == 64) {
        attn_fwd_qkv_bf16_kernel<64, 39, 39, false>
            <<<grid, 96, 0, stream>>>(qkv, qkv_bias, nullptr, out, lse_out, heads, scale);
    } else {
        throw std::invalid_argument(
            "Unsupported BF16 attention geometry (S=" + std::to_string(seq_len) +
            ", D=" + std::to_string(head_dim) + ")"
        );
    }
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
        attn_fwd_qkv_bf16_kernel<32, 16, 39, true>
            <<<grid, 32, 0, stream>>>(qkv, nullptr, query_idx, out, nullptr, heads, scale);
    } else if (sq == 16 && skv == 39 && head_dim == 64) {
        attn_fwd_qkv_bf16_kernel<64, 16, 39, true>
            <<<grid, 32, 0, stream>>>(qkv, nullptr, query_idx, out, nullptr, heads, scale);
    } else {
        throw std::invalid_argument("Unsupported selected-query BF16 attention geometry");
    }
}

void launch_attn_fwd_qkv_fp32(
    const float* qkv,
    float* out,
    float* lse_out,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && head_dim == 32) {
        attn_fwd_qkv_fp32_kernel<32, 39><<<grid, 128, 0, stream>>>(qkv, out, lse_out, heads, scale);
    } else if (seq_len == 39 && head_dim == 64) {
        attn_fwd_qkv_fp32_kernel<64, 39><<<grid, 128, 0, stream>>>(qkv, out, lse_out, heads, scale);
    } else {
        throw std::invalid_argument("Unsupported FP32 attention geometry");
    }
}

void launch_attn_bwd_qkv_bf16(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* dout,
    const float* lse,
    __nv_bfloat16* dqkv,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32,
    const __nv_bfloat16* qkv_bias
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && head_dim == 32) {
        if (dqkv_bias_grad_f32 != nullptr) {
            attn_bwd_qkv_bf16_kernel<32, 39, true><<<grid, 96, 0, stream>>>(
                qkv,
                qkv_bias,
                dout,
                lse,
                dqkv,
                dqkv_bias_grad_f32,
                heads,
                scale
            );
        } else {
            attn_bwd_qkv_bf16_kernel<32, 39, false>
                <<<grid, 96, 0, stream>>>(qkv, qkv_bias, dout, lse, dqkv, nullptr, heads, scale);
        }
    } else if (seq_len == 39 && head_dim == 64) {
        if (dqkv_bias_grad_f32 != nullptr) {
            attn_bwd_qkv_bf16_kernel<64, 39, true><<<grid, 96, 0, stream>>>(
                qkv,
                qkv_bias,
                dout,
                lse,
                dqkv,
                dqkv_bias_grad_f32,
                heads,
                scale
            );
        } else {
            attn_bwd_qkv_bf16_kernel<64, 39, false>
                <<<grid, 96, 0, stream>>>(qkv, qkv_bias, dout, lse, dqkv, nullptr, heads, scale);
        }
    } else {
        throw std::invalid_argument("Unsupported BF16 attention backward geometry");
    }
}

void launch_attn_bwd_qkv_fp32(
    const float* qkv,
    const float* dout,
    const float* lse,
    float* dqkv,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && head_dim == 32) {
        attn_bwd_qkv_fp32_kernel<32, 39>
            <<<grid, 128, 0, stream>>>(qkv, dout, lse, dqkv, heads, scale);
    } else if (seq_len == 39 && head_dim == 64) {
        attn_bwd_qkv_fp32_kernel<64, 39>
            <<<grid, 128, 0, stream>>>(qkv, dout, lse, dqkv, heads, scale);
    } else {
        throw std::invalid_argument("Unsupported FP32 attention backward geometry");
    }
}

}  // namespace hydra3::kernels
