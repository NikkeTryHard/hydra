#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "detail/bf16_mma_common.cuh"
#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

__device__ __forceinline__ std::uint32_t pack_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    std::uint32_t u = 0U;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ float2 unpack_bf16x2_f2(std::uint32_t u) {
    __nv_bfloat162 v{};
    std::memcpy(&v, &u, sizeof(v));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ float2 ldg_bf16x2_f2(const __nv_bfloat16* ptr) {
    return __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(ptr)));
}

__device__ __forceinline__ void split_u4_pair(uint4 a, uint4 b, std::uint32_t out[8]) {
    out[0] = a.x;
    out[1] = a.y;
    out[2] = a.z;
    out[3] = a.w;
    out[4] = b.x;
    out[5] = b.y;
    out[6] = b.z;
    out[7] = b.w;
}

__device__ __forceinline__ float reduce_grow_sum(float v) {
    v += __shfl_xor_sync(detail::kScorerFullMask, v, 4);
    v += __shfl_xor_sync(detail::kScorerFullMask, v, 8);
    v += __shfl_xor_sync(detail::kScorerFullMask, v, 16);
    return v;
}

__device__ __forceinline__ float reduce_quad_sum(float v) {
    v += __shfl_xor_sync(detail::kScorerFullMask, v, 1);
    v += __shfl_xor_sync(detail::kScorerFullMask, v, 2);
    return v;
}

// Compute acc[8][4] += sAct_slab[64, 64] @ sW_slot[64, 128] for backward dX = dY @ W.
// sAct_slab is [64 m, 64 k] row-major (128 B/row, swizzle ch ^ (r & 7)), loaded via
// ldmatrix.m8n8.x4. sW_slot is [64 k, 128 n] row-major (256 B/row, swizzle ch ^ (k & 7)),
// transposed in hardware via ldmatrix.m8n8.x4.trans to feed mma.m16n8k16.row.col.
__device__ __forceinline__ void sc_gemm_dx_slab_64x128_k64(
    float acc[8][4],
    std::uint32_t sAct_slab_base,
    std::uint32_t sW_slot_base,
    int warp_m,
    int warp_n_ch,
    int a_lane_r,
    int a_lane_c,
    int bt_lane_k,
    int bt_lane_n_ch
) {
    using detail::sc_ldmatrix_x4;
    using detail::sc_ldmatrix_x4_trans;
    using detail::sc_mma_bf16;

    constexpr int kActRowBytes = 128;  // 64 BF16 = 8 x 16B chunks
    constexpr int kWRowBytes = 256;  // 128 BF16 = 16 x 16B chunks
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k_chunk = ks * 2;
        std::uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
        {
            const int r = warp_m + a_lane_r;
            const int ac = (k_chunk + a_lane_c) ^ (r & 7);
            sc_ldmatrix_x4(
                a0,
                a1,
                a2,
                a3,
                sAct_slab_base + static_cast<std::uint32_t>(r * kActRowBytes + (ac << 4))
            );
        }
        const int k_row = ks * 16 + bt_lane_k;
        const int k_swiz = k_row & 7;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int wc = (warp_n_ch + pair * 2 + bt_lane_n_ch) ^ k_swiz;
            std::uint32_t b00 = 0U, b01 = 0U, b10 = 0U, b11 = 0U;
            sc_ldmatrix_x4_trans(
                b00,
                b01,
                b10,
                b11,
                sW_slot_base + static_cast<std::uint32_t>(k_row * kWRowBytes + (wc << 4))
            );
            sc_mma_bf16(
                acc[pair * 2 + 0][0],
                acc[pair * 2 + 0][1],
                acc[pair * 2 + 0][2],
                acc[pair * 2 + 0][3],
                a0,
                a1,
                a2,
                a3,
                b00,
                b01
            );
            sc_mma_bf16(
                acc[pair * 2 + 1][0],
                acc[pair * 2 + 1][1],
                acc[pair * 2 + 1][2],
                acc[pair * 2 + 1][3],
                a0,
                a1,
                a2,
                a3,
                b10,
                b11
            );
        }
    }
}

// Persistent BF16 Tensor Core backward dX mega-kernel (sm_80+ and sm_120a) for
// ScorerKind::Edit (W=128). Fuses all 10 backward dX, dGELU, LayerNorm backward,
// and 1D parameter gradient ops from d_logits_f32 to d_delta_hid and d_desc_hid
// in a single launch, streaming the 5 BF16 grad tensors for Split-K dW GEMMs.
// Dynamic SMEM: 72 KiB (32 KiB sAct + 32 KiB sW[2] + 2 KiB sLN + 6 KiB sGrad).
__global__ __launch_bounds__(256, 1) void scorer_edit_mlp_bwd_bf16_kernel(
    ScorerEditMlpBwdParams p,
    int M
) {
    using detail::sc_cp_async_cg_16;
    using detail::sc_dgelu_f32;
    using detail::sc_red_global_add_v2_f32;
    using detail::sc_transpose_4x4;

    constexpr int kBM = 64;
    constexpr int kD = 128;
    constexpr int kSlabBytesA = kBM * 128;  // 8 KiB ([64, 64] BF16)
    constexpr int kSlabBytesW = kBM * 256;  // 16 KiB ([64, 128] BF16)

    constexpr int kSlotScore3W = 0;
    constexpr int kSlotScore1B = 1;
    constexpr int kSlotScoreLnW = 2;
    constexpr int kSlotScoreLnB = 3;
    constexpr int kSlotFuse3B = 4;
    constexpr int kSlotFuse1B = 5;
    constexpr int kSlotFuseLnWL = 6;
    constexpr int kSlotFuseLnWR = 7;
    constexpr int kSlotFuseLnBL = 8;
    constexpr int kSlotFuseLnBR = 9;
    constexpr int kSlotDescP2B = 10;
    constexpr int kSlotScore3B = 11;
    constexpr int kGradSmemFloats = 12 * kD;  // 1536 floats = 6 KiB

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sAct = smem_raw;  // 32 KiB (4 x 8 KiB slabs)
    std::uint8_t* sW = sAct + static_cast<std::size_t>(4 * kSlabBytesA);  // 32 KiB (2 x 16 KiB)
    auto* sLN = reinterpret_cast<float*>(sW + static_cast<std::size_t>(2 * kSlabBytesW));  // 2 KiB
    float* sGrad = sLN + 512;  // 6 KiB

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_worker = static_cast<int>(blockIdx.x);
    const int m_stride = static_cast<int>(gridDim.x);
    const int m_tiles = (M + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

#pragma unroll
    for (int i = tid; i < kGradSmemFloats; i += 256) {
        sGrad[i] = 0.0f;
    }
    __syncthreads();

    const auto sAct_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sAct));
    const auto sW_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sW));
    auto* sLeftDy = reinterpret_cast<uint4*>(sAct + static_cast<std::size_t>(2 * kSlabBytesA));
    auto* sTmpL = reinterpret_cast<uint4*>(sW);
    auto* sTmpR = reinterpret_cast<uint4*>(sW + static_cast<std::size_t>(kSlabBytesW));

    const int w_load_c = tid & 15;
    const int w_load_r0 = tid >> 4;
    const int warp_m = (warp >> 1) * 16;
    const int half_n = warp & 1;
    const int warp_n = half_n * 64;
    const int warp_n_ch = half_n * 8;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int bt_lane_k = lane & 15;
    const int bt_lane_n_ch = lane >> 4;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const int g_col = q_id * 2;
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    const std::size_t q_off0 = static_cast<std::size_t>(q_id * 8);
    const std::size_t q_off1 = static_cast<std::size_t>(32 + q_id * 8);

    auto issue_w_dx =
        [&](int slot, const __nv_bfloat16* W_ptr, int N_full, int k_slab, int n_offset) {
            const std::uint32_t dst_base = sW_base + static_cast<std::uint32_t>(slot * kSlabBytesW);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int row_w = w_load_r0 + s * 16;
                const int gk = k_slab * 64 + row_w;
                const int c_swiz = w_load_c ^ (row_w & 7);
                sc_cp_async_cg_16(
                    dst_base + static_cast<std::uint32_t>(row_w * 256 + (c_swiz << 4)),
                    W_ptr + static_cast<std::size_t>(gk) * static_cast<std::size_t>(N_full) +
                        static_cast<std::size_t>(n_offset + w_load_c * 8)
                );
            }
        };

    auto zero_acc = [](float acc_mat[8][4]) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc_mat[ni][0] = 0.0f;
            acc_mat[ni][1] = 0.0f;
            acc_mat[ni][2] = 0.0f;
            acc_mat[ni][3] = 0.0f;
        }
    };

    auto load_row_pair_cs =
        [&](const __nv_bfloat16* src, int gr_row, bool is_valid, uint4& o0, uint4& o1) {
            if (is_valid) {
                const std::size_t off =
                    static_cast<std::size_t>(gr_row) * kD + static_cast<std::size_t>(warp_n);
                o0 = __ldcs(reinterpret_cast<const uint4*>(src + off + q_off0));
                o1 = __ldcs(reinterpret_cast<const uint4*>(src + off + q_off1));
            } else {
                o0 = z4;
                o1 = z4;
            }
        };

    auto load_tr_pair_cs =
        [&](const __nv_bfloat16* src, int gr_row, bool is_valid, uint4& tr0, uint4& tr1) {
            uint4 r0{};
            uint4 r1{};
            load_row_pair_cs(src, gr_row, is_valid, r0, r1);
            tr0 = sc_transpose_4x4(r0, q_id);
            tr1 = sc_transpose_4x4(r1, q_id);
        };

    auto store_slab_pair = [&](int slab, int row_l, uint4 st0, uint4 st1) {
        std::uint8_t* dst = sAct + static_cast<std::size_t>(slab * kSlabBytesA) +
            static_cast<std::size_t>(row_l) * 128U;
        const int sw0 = q_id ^ (row_l & 7);
        const int sw1 = (4 + q_id) ^ (row_l & 7);
        *reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(sw0 << 4)) = st0;
        *reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(sw1 << 4)) = st1;
    };

    auto store_global_row_cs = [&](__nv_bfloat16* dst, int gr_row, uint4 st0, uint4 st1) {
        if (gr_row < M && dst != nullptr) {
            const std::size_t off =
                static_cast<std::size_t>(gr_row) * kD + static_cast<std::size_t>(warp_n);
            __stcs(reinterpret_cast<uint4*>(dst + off + q_off0), st0);
            __stcs(reinterpret_cast<uint4*>(dst + off + q_off1), st1);
        }
    };

    auto emit_strided_row =
        [&](int slab, int row_l, int gr_row, __nv_bfloat16* dst, const std::uint32_t u[8]) {
            const uint4 st0 = sc_transpose_4x4(make_uint4(u[0], u[1], u[2], u[3]), q_id);
            const uint4 st1 = sc_transpose_4x4(make_uint4(u[4], u[5], u[6], u[7]), q_id);
            store_slab_pair(slab, row_l, st0, st1);
            store_global_row_cs(dst, gr_row, st0, st1);
        };

    // Run K=128 (2 slabs) backward dX GEMM: acc = sAct[a_slab0..a_slab0+1] @ W[:, n_offset:+128].
    // Trailing __syncthreads() guarantees sAct[a_slab0..a_slab0+1] and sW[0..1] are free on return.
    auto run_k128_dx_gemm = [&](float acc_mat[8][4],
                                int a_slab0,
                                const __nv_bfloat16* W_ptr,
                                int N_full,
                                int n_offset) {
        zero_acc(acc_mat);
        issue_w_dx(0, W_ptr, N_full, 0, n_offset);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        issue_w_dx(1, W_ptr, N_full, 1, n_offset);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        sc_gemm_dx_slab_64x128_k64(
            acc_mat,
            sAct_base + static_cast<std::uint32_t>(a_slab0 * kSlabBytesA),
            sW_base + 0U,
            warp_m,
            warp_n_ch,
            a_lane_r,
            a_lane_c,
            bt_lane_k,
            bt_lane_n_ch
        );
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        sc_gemm_dx_slab_64x128_k64(
            acc_mat,
            sAct_base + static_cast<std::uint32_t>((a_slab0 + 1) * kSlabBytesA),
            sW_base + static_cast<std::uint32_t>(kSlabBytesW),
            warp_m,
            warp_n_ch,
            a_lane_r,
            a_lane_c,
            bt_lane_k,
            bt_lane_n_ch
        );
        __syncthreads();
    };

    auto flush_sgrad_contig = [&](int grad_slot, const float arr[16]) {
        const int base_lo = grad_slot * kD + warp_n + q_id * 8;
        const int base_hi = base_lo + 32;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v_lo = reduce_grow_sum(arr[j]);
            const float v_hi = reduce_grow_sum(arr[8 + j]);
            if (g_row == 0) {
                atomicAdd(&sGrad[base_lo + j], v_lo);
                atomicAdd(&sGrad[base_hi + j], v_hi);
            }
        }
    };

    auto flush_sgrad_strided = [&](int grad_slot, const float lo_arr[8], const float hi_arr[8]) {
        const int slot_base = grad_slot * kD + warp_n + g_col;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const float v_lo = reduce_grow_sum(lo_arr[ni]);
            const float v_hi = reduce_grow_sum(hi_arr[ni]);
            if (g_row == 0) {
                const int idx = slot_base + ni * 8;
                atomicAdd(&sGrad[idx + 0], v_lo);
                atomicAdd(&sGrad[idx + 1], v_hi);
            }
        }
    };

    auto write_acc_bf16 = [&](const float acc_mat[8][4], __nv_bfloat16* dst_out, int mb_base) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int gr_row = mb_base + warp_m + g_row + sub * 8;
            std::uint32_t out_u[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                out_u[ni] = pack_bf16x2_u32(acc_mat[ni][sub * 2 + 0], acc_mat[ni][sub * 2 + 1]);
            }
            const uint4 st0 =
                sc_transpose_4x4(make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]), q_id);
            const uint4 st1 =
                sc_transpose_4x4(make_uint4(out_u[4], out_u[5], out_u[6], out_u[7]), q_id);
            if (gr_row < M && dst_out != nullptr) {
                const std::size_t off =
                    static_cast<std::size_t>(gr_row) * kD + static_cast<std::size_t>(warp_n);
                *reinterpret_cast<uint4*>(dst_out + off + q_off0) = st0;
                *reinterpret_cast<uint4*>(dst_out + off + q_off1) = st1;
            }
        }
    };

    auto ln_pass1_acc = [&](float acc_mat[8][4],
                            const __nv_bfloat16* x_src,
                            const __nv_bfloat16* gamma_ptr,
                            uint4* s_x_tr,
                            const float mv_row[2],
                            const float rsv_row[2],
                            const float s1_acc[2],
                            const float s2_acc[2],
                            int mb_base,
                            int slot_w,
                            int slot_b) {
        float dg_lo[8]{};
        float dg_hi[8]{};
        float db_lo[8]{};
        float db_hi[8]{};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb_base + r;
            const bool valid = (gr < M);
            uint4 tr0{};
            uint4 tr1{};
            load_tr_pair_cs(x_src, gr, valid, tr0, tr1);
            const std::size_t idx0 = static_cast<std::size_t>((sub * 2 + 0) * 256 + tid);
            const std::size_t idx1 = static_cast<std::size_t>((sub * 2 + 1) * 256 + tid);
            s_x_tr[idx0] = tr0;
            s_x_tr[idx1] = tr1;
            std::uint32_t xu[8];
            split_u4_pair(tr0, tr1, xu);
            const float mv = mv_row[sub];
            const float rsv = rsv_row[sub];
            float s1 = s1_acc[sub];
            float s2 = s2_acc[sub];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 xf = unpack_bf16x2_f2(xu[ni]);
                const float2 gf = ldg_bf16x2_f2(gamma_ptr + c);
                const float xh0 = (xf.x - mv) * rsv;
                const float xh1 = (xf.y - mv) * rsv;
                const float dy0 = valid ? acc_mat[ni][sub * 2 + 0] : 0.0f;
                const float dy1 = valid ? acc_mat[ni][sub * 2 + 1] : 0.0f;
                dg_lo[ni] += dy0 * xh0;
                dg_hi[ni] += dy1 * xh1;
                db_lo[ni] += dy0;
                db_hi[ni] += dy1;
                const float gdy0 = dy0 * gf.x;
                const float gdy1 = dy1 * gf.y;
                acc_mat[ni][sub * 2 + 0] = gdy0;
                acc_mat[ni][sub * 2 + 1] = gdy1;
                s1 += gdy0 + gdy1;
                s2 += gdy0 * xh0 + gdy1 * xh1;
            }
            s1 = reduce_quad_sum(s1);
            s2 = reduce_quad_sum(s2);
            if (q_id == 0) {
                sLN[r * 4 + half_n * 2 + 0] = s1;
                sLN[r * 4 + half_n * 2 + 1] = s2;
            }
        }
        flush_sgrad_strided(slot_w, dg_lo, dg_hi);
        flush_sgrad_strided(slot_b, db_lo, db_hi);
        __syncthreads();
    };

    auto ln_pass2_acc = [&](const float acc_mat[8][4],
                            const uint4* s_x_tr,
                            const float mv_row[2],
                            const float rsv_row[2],
                            float inv_dim,
                            int mb_base,
                            __nv_bfloat16* dst_out,
                            int bias_slot) {
        float db_lo[8]{};
        float db_hi[8]{};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb_base + r;
            const bool valid = (gr < M);
            const float s1 = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * inv_dim;
            const float s2 = (sLN[r * 4 + 1] + sLN[r * 4 + 3]) * inv_dim;
            const float mv = mv_row[sub];
            const float rsv = rsv_row[sub];
            const std::size_t idx0 = static_cast<std::size_t>((sub * 2 + 0) * 256 + tid);
            const std::size_t idx1 = static_cast<std::size_t>((sub * 2 + 1) * 256 + tid);
            std::uint32_t xu[8];
            std::uint32_t out_u[8];
            split_u4_pair(s_x_tr[idx0], s_x_tr[idx1], xu);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const float2 xf = unpack_bf16x2_f2(xu[ni]);
                const float xh0 = (xf.x - mv) * rsv;
                const float xh1 = (xf.y - mv) * rsv;
                const float dx0 = valid ? (rsv * (acc_mat[ni][sub * 2 + 0] - s1 - xh0 * s2)) : 0.0f;
                const float dx1 = valid ? (rsv * (acc_mat[ni][sub * 2 + 1] - s1 - xh1 * s2)) : 0.0f;
                db_lo[ni] += dx0;
                db_hi[ni] += dx1;
                out_u[ni] = pack_bf16x2_u32(dx0, dx1);
            }
            emit_strided_row(2 + half_n, r, gr, dst_out, out_u);
        }
        flush_sgrad_strided(bias_slot, db_lo, db_hi);
        __syncthreads();  // s_x_tr (sW) free and sAct[2..3] visible for next GEMM.
    };

    float acc_score3_b = 0.0f;

    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        const int mb = mt * kBM;

        // Stage 1: dot1_bias_bwd + dgelu_bgrad(score1) -> sAct[0..1] + d_score1_pre_out.
        // Pure contiguous quad layout: zero shuffles and intra-thread in-place safe
        // when d_score1_pre_out aliases score_h1_pre.
        {
            const uint4 w3_r0 = __ldg(
                reinterpret_cast<const uint4*>(
                    p.score3_w + static_cast<std::size_t>(warp_n) + q_off0
                )
            );
            const uint4 w3_r1 = __ldg(
                reinterpret_cast<const uint4*>(
                    p.score3_w + static_cast<std::size_t>(warp_n) + q_off1
                )
            );
            std::uint32_t w3_u[8];
            split_u4_pair(w3_r0, w3_r1, w3_u);
            float w3_acc[16]{};
            float b1_acc[16]{};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int r = warp_m + g_row + sub * 8;
                const int gr = mb + r;
                const bool valid = (gr < M);
                const float gy = valid ? __ldcs(p.d_logits_f32 + gr) : 0.0f;
                if (half_n == 0 && q_id == 0) {
                    acc_score3_b += gy;
                }
                uint4 h1_r0{};
                uint4 h1_r1{};
                uint4 pre_r0{};
                uint4 pre_r1{};
                load_row_pair_cs(p.score_h1, gr, valid, h1_r0, h1_r1);
                load_row_pair_cs(p.score_h1_pre, gr, valid, pre_r0, pre_r1);
                std::uint32_t h1_u[8];
                std::uint32_t pre_u[8];
                std::uint32_t out_u[8];
                split_u4_pair(h1_r0, h1_r1, h1_u);
                split_u4_pair(pre_r0, pre_r1, pre_u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 h1f = unpack_bf16x2_f2(h1_u[j]);
                    const float2 pref = unpack_bf16x2_f2(pre_u[j]);
                    const float2 w3f = unpack_bf16x2_f2(w3_u[j]);
                    w3_acc[j * 2 + 0] += gy * h1f.x;
                    w3_acc[j * 2 + 1] += gy * h1f.y;
                    const float g0 = valid ? (gy * w3f.x * sc_dgelu_f32(pref.x)) : 0.0f;
                    const float g1 = valid ? (gy * w3f.y * sc_dgelu_f32(pref.y)) : 0.0f;
                    b1_acc[j * 2 + 0] += g0;
                    b1_acc[j * 2 + 1] += g1;
                    out_u[j] = pack_bf16x2_u32(g0, g1);
                }
                const uint4 st0 = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
                const uint4 st1 = make_uint4(out_u[4], out_u[5], out_u[6], out_u[7]);
                store_slab_pair(half_n, r, st0, st1);
                store_global_row_cs(p.d_score1_pre_out, gr, st0, st1);
            }
            flush_sgrad_contig(kSlotScore3W, w3_acc);
            flush_sgrad_contig(kSlotScore1B, b1_acc);
        }

        // Stage 2: score1_dx = d_score1_pre (sAct[0..1]) @ score1_w [128, 128].
        float acc[8][4];
        run_k128_dx_gemm(acc, 0, p.score1_w, kD, 0);

        // Stage 3: score_ln_bwd (D=128) -> d_fuse_out in sAct[2..3] + p.d_fuse_out.
        {
            float m_row[2];
            float rs_row[2];
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gr = mb + warp_m + g_row + sub * 8;
                const bool valid = (gr < M);
                m_row[sub] = valid ? __ldcs(p.score_mean + gr) : 0.0f;
                rs_row[sub] = valid ? __ldcs(p.score_rstd + gr) : 0.0f;
            }
            float s1_zero[2] = {0.0f, 0.0f};
            float s2_zero[2] = {0.0f, 0.0f};
            ln_pass1_acc(
                acc,
                p.fuse_out,
                p.score_ln_w,
                sTmpL,
                m_row,
                rs_row,
                s1_zero,
                s2_zero,
                mb,
                kSlotScoreLnW,
                kSlotScoreLnB
            );
            ln_pass2_acc(acc, sTmpL, m_row, rs_row, 1.0f / 128.0f, mb, p.d_fuse_out, kSlotFuse3B);
        }

        // Stage 4: fuse3_dx = d_fuse_out (sAct[2..3]) @ fuse3_w [128, 128].
        run_k128_dx_gemm(acc, 2, p.fuse3_w, kD, 0);

        // Stage 5: dgelu_bgrad(fuse1) -> d_fuse1_pre in sAct[0..1] + p.d_fuse1_pre_out.
        {
            float df1b_lo[8]{};
            float df1b_hi[8]{};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int r = warp_m + g_row + sub * 8;
                const int gr = mb + r;
                const bool valid = (gr < M);
                uint4 pre_t0{};
                uint4 pre_t1{};
                load_tr_pair_cs(p.fuse_h1_pre, gr, valid, pre_t0, pre_t1);
                std::uint32_t pre_u[8];
                std::uint32_t out_u[8];
                split_u4_pair(pre_t0, pre_t1, pre_u);
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const float2 zf = unpack_bf16x2_f2(pre_u[ni]);
                    const float g0 = valid ? (acc[ni][sub * 2 + 0] * sc_dgelu_f32(zf.x)) : 0.0f;
                    const float g1 = valid ? (acc[ni][sub * 2 + 1] * sc_dgelu_f32(zf.y)) : 0.0f;
                    df1b_lo[ni] += g0;
                    df1b_hi[ni] += g1;
                    out_u[ni] = pack_bf16x2_u32(g0, g1);
                }
                emit_strided_row(half_n, r, gr, p.d_fuse1_pre_out, out_u);
            }
            flush_sgrad_strided(kSlotFuse1B, df1b_lo, df1b_hi);
        }

        // Stage 6: fuse1_dx = d_fuse1_pre (sAct[0..1]) @ fuse1_w [128, 256].
        // Stage left 128 cols in sAct[2..3] (sLeftDy) as BF16, then compute right 128 in acc.
        run_k128_dx_gemm(acc, 0, p.fuse1_w, 2 * kD, 0);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            std::uint32_t l_u[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                l_u[ni] = pack_bf16x2_u32(acc[ni][sub * 2 + 0], acc[ni][sub * 2 + 1]);
            }
            sLeftDy[static_cast<std::size_t>((sub * 2 + 0) * 256 + tid)] =
                make_uint4(l_u[0], l_u[1], l_u[2], l_u[3]);
            sLeftDy[static_cast<std::size_t>((sub * 2 + 1) * 256 + tid)] =
                make_uint4(l_u[4], l_u[5], l_u[6], l_u[7]);
        }
        run_k128_dx_gemm(acc, 0, p.fuse1_w, 2 * kD, kD);

        // Stage 7: cat2_ln_bwd (D=256) -> d_priv (sAct[0..1]) and d_pub (sAct[2..3]).
        // Idle sW[0..1] stages transposed priv_out (sTmpL) and pub_out (sTmpR) with zero spills.
        {
            float m_row[2];
            float rs_row[2];
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gr = mb + warp_m + g_row + sub * 8;
                const bool valid = (gr < M);
                m_row[sub] = valid ? __ldcs(p.fuse_mean + gr) : 0.0f;
                rs_row[sub] = valid ? __ldcs(p.fuse_rstd + gr) : 0.0f;
            }
            float s1_row[2] = {0.0f, 0.0f};
            float s2_row[2] = {0.0f, 0.0f};

            // Pass 1 Left (priv_out, cols 0..127).
            {
                float dg_lo[8]{};
                float dg_hi[8]{};
                float db_lo[8]{};
                float db_hi[8]{};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gr = mb + warp_m + g_row + sub * 8;
                    const bool valid = (gr < M);
                    uint4 tr0{};
                    uint4 tr1{};
                    load_tr_pair_cs(p.priv_out, gr, valid, tr0, tr1);
                    const std::size_t idx0 = static_cast<std::size_t>((sub * 2 + 0) * 256 + tid);
                    const std::size_t idx1 = static_cast<std::size_t>((sub * 2 + 1) * 256 + tid);
                    sTmpL[idx0] = tr0;
                    sTmpL[idx1] = tr1;
                    std::uint32_t xu[8];
                    std::uint32_t dyu[8];
                    split_u4_pair(tr0, tr1, xu);
                    split_u4_pair(sLeftDy[idx0], sLeftDy[idx1], dyu);
                    const float mv = m_row[sub];
                    const float rsv = rs_row[sub];
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int c = warp_n + ni * 8 + g_col;
                        const float2 xf = unpack_bf16x2_f2(xu[ni]);
                        const float2 dyf = unpack_bf16x2_f2(dyu[ni]);
                        const float2 gf = ldg_bf16x2_f2(p.fuse_ln_w + c);
                        const float xh0 = (xf.x - mv) * rsv;
                        const float xh1 = (xf.y - mv) * rsv;
                        const float dy0 = valid ? dyf.x : 0.0f;
                        const float dy1 = valid ? dyf.y : 0.0f;
                        dg_lo[ni] += dy0 * xh0;
                        dg_hi[ni] += dy1 * xh1;
                        db_lo[ni] += dy0;
                        db_hi[ni] += dy1;
                        const float gdy0 = dy0 * gf.x;
                        const float gdy1 = dy1 * gf.y;
                        s1_row[sub] += gdy0 + gdy1;
                        s2_row[sub] += gdy0 * xh0 + gdy1 * xh1;
                    }
                }
                flush_sgrad_strided(kSlotFuseLnWL, dg_lo, dg_hi);
                flush_sgrad_strided(kSlotFuseLnBL, db_lo, db_hi);
            }

            // Pass 1 Right (pub_out, cols 128..255).
            ln_pass1_acc(
                acc,
                p.pub_out,
                p.fuse_ln_w + kD,
                sTmpR,
                m_row,
                rs_row,
                s1_row,
                s2_row,
                mb,
                kSlotFuseLnWR,
                kSlotFuseLnBR
            );

            // Pass 2 Left: compute d_priv -> sAct[0..1] + p.d_priv_out.
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int r = warp_m + g_row + sub * 8;
                const int gr = mb + r;
                const bool valid = (gr < M);
                const float s1 = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * (1.0f / 256.0f);
                const float s2 = (sLN[r * 4 + 1] + sLN[r * 4 + 3]) * (1.0f / 256.0f);
                const float mv = m_row[sub];
                const float rsv = rs_row[sub];
                const std::size_t idx0 = static_cast<std::size_t>((sub * 2 + 0) * 256 + tid);
                const std::size_t idx1 = static_cast<std::size_t>((sub * 2 + 1) * 256 + tid);
                std::uint32_t xu[8];
                std::uint32_t dyu[8];
                std::uint32_t out_u[8];
                split_u4_pair(sTmpL[idx0], sTmpL[idx1], xu);
                split_u4_pair(sLeftDy[idx0], sLeftDy[idx1], dyu);
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int c = warp_n + ni * 8 + g_col;
                    const float2 xf = unpack_bf16x2_f2(xu[ni]);
                    const float2 dyf = unpack_bf16x2_f2(dyu[ni]);
                    const float2 gf = ldg_bf16x2_f2(p.fuse_ln_w + c);
                    const float xh0 = (xf.x - mv) * rsv;
                    const float xh1 = (xf.y - mv) * rsv;
                    const float dx0 = valid ? (rsv * (dyf.x * gf.x - s1 - xh0 * s2)) : 0.0f;
                    const float dx1 = valid ? (rsv * (dyf.y * gf.y - s1 - xh1 * s2)) : 0.0f;
                    out_u[ni] = pack_bf16x2_u32(dx0, dx1);
                }
                emit_strided_row(half_n, r, gr, p.d_priv_out, out_u);
            }
            __syncthreads();  // All sLeftDy (sAct[2..3]) reads complete before writing d_pub.

            // Pass 2 Right: compute d_pub -> sAct[2..3] + p.d_pub_out + d_desc_p2_b.
            ln_pass2_acc(acc, sTmpR, m_row, rs_row, 1.0f / 256.0f, mb, p.d_pub_out, kSlotDescP2B);
        }

        // Stage 8a: edit2_dx = d_priv (sAct[0..1]) @ edit2_w [128, 128] -> d_delta_hid.
        run_k128_dx_gemm(acc, 0, p.edit2_w, kD, 0);
        write_acc_bf16(acc, p.d_delta_hid, mb);

        // Stage 8b: desc_p2_dx = d_pub (sAct[2..3]) @ desc_p2_w [128, 128] -> d_desc_hid.
        run_k128_dx_gemm(acc, 2, p.desc_p2_w, kD, 0);
        write_acc_bf16(acc, p.d_desc_hid, mb);
    }

    // Stage 9: Flush per-CTA 1D FP32 gradients once to global memory.
    acc_score3_b = reduce_grow_sum(acc_score3_b);
    if (half_n == 0 && g_row == 0 && q_id == 0) {
        atomicAdd(&sGrad[kSlotScore3B * kD], acc_score3_b);
    }
    __syncthreads();

    auto flush_global_128 = [&](int grad_slot, float* dst) {
        if (dst != nullptr && tid < 64) {
            const int off = grad_slot * kD + tid * 2;
            sc_red_global_add_v2_f32(dst + tid * 2, sGrad[off + 0], sGrad[off + 1]);
        }
    };
    flush_global_128(kSlotScore3W, p.d_score3_w);
    flush_global_128(kSlotScore1B, p.d_score1_b);
    flush_global_128(kSlotScoreLnW, p.d_score_ln_w);
    flush_global_128(kSlotScoreLnB, p.d_score_ln_b);
    flush_global_128(kSlotFuse3B, p.d_fuse3_b);
    flush_global_128(kSlotFuse1B, p.d_fuse1_b);
    if (p.d_fuse_ln_w != nullptr) {
        flush_global_128(kSlotFuseLnWL, p.d_fuse_ln_w);
        flush_global_128(kSlotFuseLnWR, p.d_fuse_ln_w + kD);
    }
    if (p.d_fuse_ln_b != nullptr) {
        flush_global_128(kSlotFuseLnBL, p.d_fuse_ln_b);
        flush_global_128(kSlotFuseLnBR, p.d_fuse_ln_b + kD);
    }
    flush_global_128(kSlotDescP2B, p.d_desc_p2_b);
    if (tid == 0 && p.d_score3_b != nullptr) {
        atomicAdd(p.d_score3_b, sGrad[kSlotScore3B * kD]);
    }
}

}  // namespace

namespace detail {

void ensure_scorer_mlp_bwd_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(scorer_edit_mlp_bwd_bf16_kernel),
            kScorerMlpBwdDynSmemBytes
        );
    });
}

}  // namespace detail

void launch_scorer_edit_mlp_bwd_bf16(
    const ScorerEditMlpBwdParams& params,
    int cand_rows,
    cudaStream_t stream
) {
    if (cand_rows <= 0) {
        return;
    }
    detail::ensure_scorer_mlp_bwd_carveout(stream);
    const int m_tiles = (cand_rows + 63) / 64;
    const int max_ctas = detail::query_sm_count();
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    scorer_edit_mlp_bwd_bf16_kernel<<<
        grid,
        256U,
        static_cast<std::size_t>(detail::kScorerMlpBwdDynSmemBytes),
        stream>>>(params, cand_rows);
}

}  // namespace hydra3::kernels
