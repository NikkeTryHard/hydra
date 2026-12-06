#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "detail/bf16_mma_common.cuh"
#include "detail/mxfp8_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Persistent 8-stage BF16 Tensor Core mega-kernel (sm_80+ and sm_120a) for
// ScorerKind::Edit (W=128). Collapses desc_p2, edit2, cat2_ln, fuse1+GELU,
// fuse3, score_ln, score1+GELU, and score3 (dot1_bias) into a single launch
// with zero intermediate global reads (and zero intermediate writes in rollout).
template <bool kSaveTrain>
__global__ __launch_bounds__(256, 1) void scorer_edit_mlp_fwd_bf16_kernel(
    ScorerEditMlpFwdParams p,
    int M
) {
    using detail::kScorerFullMask;
    using detail::kScorerLnEps;
    using detail::sc_cp_async_cg_16;
    using detail::sc_gelu_pair;
    using detail::sc_gemm_slab_64x128_k64;
    using detail::sc_transpose_4x4;
    constexpr int kBM = 64;
    constexpr int kD = 128;
    constexpr int kSlabBytesA = kBM * 128;  // 8 KiB ([64, 64] BF16)
    constexpr int kSlabBytesW = kD * 128;  // 16 KiB ([128, 64] BF16)

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sAct = smem_raw;  // 4 slabs x 8 KiB = 32 KiB
    std::uint8_t* sW = sAct + 4 * kSlabBytesA;  // 2 slots x 16 KiB = 32 KiB
    auto* sLN = reinterpret_cast<float*>(sW + 2 * kSlabBytesW);  // 2 KiB

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_worker = static_cast<int>(blockIdx.x);
    const int m_stride = static_cast<int>(gridDim.x);
    const int m_tiles = (M + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

    const auto sAct_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sAct));
    const auto sW_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sW));
    const int load_c = tid & 7;  // 0..7 (16B chunk = 8 BF16 within 64 BF16 slab)
    const int load_r0 = tid >> 3;  // 0..31

    auto issue_w = [&](int slot, const __nv_bfloat16* W_ptr, int K_full, int k_slab) {
        const std::uint32_t dst_base = sW_base + static_cast<std::uint32_t>(slot * kSlabBytesW);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int c_swiz = load_c ^ (r & 7);
            sc_cp_async_cg_16(
                dst_base + static_cast<std::uint32_t>(r * 128 + (c_swiz << 4)),
                W_ptr + static_cast<std::size_t>(r) * static_cast<std::size_t>(K_full) +
                    static_cast<std::size_t>(k_slab * 64 + load_c * 8)
            );
        }
    };

    auto issue_a = [&](int slab, const __nv_bfloat16* A_ptr, int mb, int k_slab) {
        const std::uint32_t dst_base = sAct_base + static_cast<std::uint32_t>(slab * kSlabBytesA);
        std::uint8_t* dst_ptr = sAct + slab * kSlabBytesA;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = load_r0 + s * 32;
            const int gr = mb + r;
            const int c_swiz = load_c ^ (r & 7);
            const std::uint32_t off = static_cast<std::uint32_t>(r * 128 + (c_swiz << 4));
            if (gr < M) {
                sc_cp_async_cg_16(
                    dst_base + off,
                    A_ptr + static_cast<std::size_t>(gr) * kD +
                        static_cast<std::size_t>(k_slab * 64 + load_c * 8)
                );
            } else {
                *reinterpret_cast<uint4*>(dst_ptr + off) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    };

    const int warp_m = (warp >> 1) * 16;
    const int half_n = warp & 1;
    const int warp_n = half_n * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const int g_col = q_id * 2;

    auto zero_acc = [](float acc[8][4]) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }
    };

    auto store_slab_pair = [&](int slab, int r, uint4 st0, uint4 st1) {
        std::uint8_t* dst = sAct + slab * kSlabBytesA + r * 128;
        const int sw0 = q_id ^ (r & 7);
        const int sw1 = (4 + q_id) ^ (r & 7);
        *reinterpret_cast<uint4*>(dst + (sw0 << 4)) = st0;
        *reinterpret_cast<uint4*>(dst + (sw1 << 4)) = st1;
    };

    auto store_global_row =
        [&](__nv_bfloat16* dst, int gr, int col_base, int stride, uint4 st0, uint4 st1) {
            if (gr < M && dst != nullptr) {
                const std::size_t off =
                    static_cast<std::size_t>(gr) * static_cast<std::size_t>(stride) +
                    static_cast<std::size_t>(col_base);
                __stcs(reinterpret_cast<uint4*>(dst + off + q_id * 8), st0);
                __stcs(reinterpret_cast<uint4*>(dst + off + 32 + q_id * 8), st1);
            }
        };

    // Run a K=128 (2 slabs) GEMM from sAct[a_slab0..a_slab0+1] @ W^T into acc.
    auto run_k128_gemm = [&](float acc[8][4], int a_slab0, const __nv_bfloat16* W_ptr) {
        zero_acc(acc);
        issue_w(0, W_ptr, kD, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        issue_w(1, W_ptr, kD, 1);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        sc_gemm_slab_64x128_k64(
            acc,
            sAct_base + static_cast<std::uint32_t>((a_slab0 + 0) * kSlabBytesA),
            sW_base + 0U,
            warp_m,
            warp_n,
            a_lane_r,
            a_lane_c,
            b_lane_r,
            b_lane_c
        );
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        sc_gemm_slab_64x128_k64(
            acc,
            sAct_base + static_cast<std::uint32_t>((a_slab0 + 1) * kSlabBytesA),
            sW_base + static_cast<std::uint32_t>(kSlabBytesW),
            warp_m,
            warp_n,
            a_lane_r,
            a_lane_c,
            b_lane_r,
            b_lane_c
        );
    };

    const float score3_b_val = (p.score3_b != nullptr) ? __bfloat162float(__ldg(p.score3_b)) : 0.0f;

    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        const int mb = mt * kBM;

        // 1. Load delta_hid -> sAct[0..1] and desc_hid -> sAct[2..3], plus edit2_w[0].
        issue_a(0, p.delta_hid, mb, 0);
        issue_a(1, p.delta_hid, mb, 1);
        issue_w(0, p.edit2_w, kD, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        issue_a(2, p.desc_hid, mb, 0);
        issue_a(3, p.desc_hid, mb, 1);
        issue_w(1, p.edit2_w, kD, 1);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // Stage 1: priv_out = delta_hid @ edit2_w^T -> keep BF16 in priv_u32[2][8].
        float acc[8][4];
        zero_acc(acc);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        sc_gemm_slab_64x128_k64(
            acc,
            sAct_base + 0U,
            sW_base + 0U,
            warp_m,
            warp_n,
            a_lane_r,
            a_lane_c,
            b_lane_r,
            b_lane_c
        );
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        sc_gemm_slab_64x128_k64(
            acc,
            sAct_base + static_cast<std::uint32_t>(kSlabBytesA),
            sW_base + static_cast<std::uint32_t>(kSlabBytesW),
            warp_m,
            warp_n,
            a_lane_r,
            a_lane_c,
            b_lane_r,
            b_lane_c
        );

        std::uint32_t priv_u32[2][8];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const __nv_bfloat162 pv =
                    __floats2bfloat162_rn(acc[ni][sub * 2 + 0], acc[ni][sub * 2 + 1]);
                std::memcpy(&priv_u32[sub][ni], &pv, sizeof(pv));
            }
            if constexpr (kSaveTrain) {
                const int gr = mb + warp_m + g_row + sub * 8;
                const uint4 st0 = sc_transpose_4x4(
                    make_uint4(
                        priv_u32[sub][0],
                        priv_u32[sub][1],
                        priv_u32[sub][2],
                        priv_u32[sub][3]
                    ),
                    q_id
                );
                const uint4 st1 = sc_transpose_4x4(
                    make_uint4(
                        priv_u32[sub][4],
                        priv_u32[sub][5],
                        priv_u32[sub][6],
                        priv_u32[sub][7]
                    ),
                    q_id
                );
                store_global_row(p.priv_out, gr, warp_n, kD, st0, st1);
            }
        }

        // Stage 2: pub_out = desc_hid (sAct[2..3]) @ desc_p2_w^T + desc_p2_b.
        __syncthreads();
        run_k128_gemm(acc, 2, p.desc_p2_w);

        // Stage 3: fused cat2_ln(priv_out, pub_out) -> fuse_ln in sAct[0..3] (and global).
        std::uint32_t pub_u32[2][8];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 bf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.desc_p2_b + c))
                );
                const __nv_bfloat162 yv =
                    __floats2bfloat162_rn(acc[ni][sub * 2 + 0] + bf.x, acc[ni][sub * 2 + 1] + bf.y);
                std::memcpy(&pub_u32[sub][ni], &yv, sizeof(yv));
                __nv_bfloat162 pv{};
                std::memcpy(&pv, &priv_u32[sub][ni], sizeof(pv));
                const float2 pf = __bfloat1622float2(pv);
                const float2 qf = __bfloat1622float2(yv);
                sum += pf.x + pf.y + qf.x + qf.y;
                sum2 += pf.x * pf.x + pf.y * pf.y + qf.x * qf.x + qf.y * qf.y;
            }
            if constexpr (kSaveTrain) {
                const uint4 st0 = sc_transpose_4x4(
                    make_uint4(pub_u32[sub][0], pub_u32[sub][1], pub_u32[sub][2], pub_u32[sub][3]),
                    q_id
                );
                const uint4 st1 = sc_transpose_4x4(
                    make_uint4(pub_u32[sub][4], pub_u32[sub][5], pub_u32[sub][6], pub_u32[sub][7]),
                    q_id
                );
                store_global_row(p.pub_out, gr, warp_n, kD, st0, st1);
            }
            sum += __shfl_xor_sync(kScorerFullMask, sum, 1);
            sum2 += __shfl_xor_sync(kScorerFullMask, sum2, 1);
            sum += __shfl_xor_sync(kScorerFullMask, sum, 2);
            sum2 += __shfl_xor_sync(kScorerFullMask, sum2, 2);
            if (q_id == 0) {
                sLN[r * 4 + half_n * 2 + 0] = sum;
                sLN[r * 4 + half_n * 2 + 1] = sum2;
            }
        }
        __syncthreads();  // sAct[0..3] dead (all desc_hid reads done) and sLN ready

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const float mean = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * (1.0f / 256.0f);
            const float var =
                fmaxf((sLN[r * 4 + 1] + sLN[r * 4 + 3]) * (1.0f / 256.0f) - mean * mean, 0.0f);
            const float rstd = rsqrtf(var + kScorerLnEps);
            if constexpr (kSaveTrain) {
                if (gr < M && half_n == 0 && q_id == 0) {
                    if (p.fuse_mean != nullptr) {
                        p.fuse_mean[gr] = mean;
                    }
                    if (p.fuse_rstd != nullptr) {
                        p.fuse_rstd[gr] = rstd;
                    }
                }
            }
            std::uint32_t fl_u32[8];
            std::uint32_t fr_u32[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                __nv_bfloat162 pv{};
                __nv_bfloat162 qv{};
                std::memcpy(&pv, &priv_u32[sub][ni], sizeof(pv));
                std::memcpy(&qv, &pub_u32[sub][ni], sizeof(qv));
                const float2 pf = __bfloat1622float2(pv);
                const float2 qf = __bfloat1622float2(qv);
                const float2 gl = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.fuse_ln_w + c))
                );
                const float2 bl = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.fuse_ln_b + c))
                );
                const float2 grw = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.fuse_ln_w + kD + c))
                );
                const float2 brw = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.fuse_ln_b + kD + c))
                );
                const __nv_bfloat162 yl = __floats2bfloat162_rn(
                    (pf.x - mean) * rstd * gl.x + bl.x,
                    (pf.y - mean) * rstd * gl.y + bl.y
                );
                const __nv_bfloat162 yr = __floats2bfloat162_rn(
                    (qf.x - mean) * rstd * grw.x + brw.x,
                    (qf.y - mean) * rstd * grw.y + brw.y
                );
                std::memcpy(&fl_u32[ni], &yl, sizeof(yl));
                std::memcpy(&fr_u32[ni], &yr, sizeof(yr));
            }
            const uint4 l0 =
                sc_transpose_4x4(make_uint4(fl_u32[0], fl_u32[1], fl_u32[2], fl_u32[3]), q_id);
            const uint4 l1 =
                sc_transpose_4x4(make_uint4(fl_u32[4], fl_u32[5], fl_u32[6], fl_u32[7]), q_id);
            const uint4 r0 =
                sc_transpose_4x4(make_uint4(fr_u32[0], fr_u32[1], fr_u32[2], fr_u32[3]), q_id);
            const uint4 r1 =
                sc_transpose_4x4(make_uint4(fr_u32[4], fr_u32[5], fr_u32[6], fr_u32[7]), q_id);
            store_slab_pair(0 + half_n, r, l0, l1);
            store_slab_pair(2 + half_n, r, r0, r1);
            if constexpr (kSaveTrain) {
                store_global_row(p.fuse_ln, gr, warp_n, 2 * kD, l0, l1);
                store_global_row(p.fuse_ln, gr, kD + warp_n, 2 * kD, r0, r1);
            }
        }
        // Overlap fuse1_w[0] load with fuse_ln sync!
        issue_w(0, p.fuse1_w, 2 * kD, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // Stage 4: fuse_h1 = GELU(fuse_ln (sAct[0..3]) @ fuse1_w^T + fuse1_b).
        zero_acc(acc);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < 4) {
                issue_w(slot ^ 1, p.fuse1_w, 2 * kD, ks + 1);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
            sc_gemm_slab_64x128_k64(
                acc,
                sAct_base + static_cast<std::uint32_t>(ks * kSlabBytesA),
                sW_base + static_cast<std::uint32_t>(slot * kSlabBytesW),
                warp_m,
                warp_n,
                a_lane_r,
                a_lane_c,
                b_lane_r,
                b_lane_c
            );
            __syncthreads();
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            std::uint32_t pre_u32[8];
            std::uint32_t act_u32[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 bf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.fuse1_b + c))
                );
                const float p0 = acc[ni][sub * 2 + 0] + bf.x;
                const float p1 = acc[ni][sub * 2 + 1] + bf.y;
                if constexpr (kSaveTrain) {
                    const __nv_bfloat162 pv = __floats2bfloat162_rn(p0, p1);
                    std::memcpy(&pre_u32[ni], &pv, sizeof(pv));
                }
                const float2 gv = sc_gelu_pair(p0, p1);
                const __nv_bfloat162 av = __floats2bfloat162_rn(gv.x, gv.y);
                std::memcpy(&act_u32[ni], &av, sizeof(av));
            }
            if constexpr (kSaveTrain) {
                const uint4 p0 = sc_transpose_4x4(
                    make_uint4(pre_u32[0], pre_u32[1], pre_u32[2], pre_u32[3]),
                    q_id
                );
                const uint4 p1 = sc_transpose_4x4(
                    make_uint4(pre_u32[4], pre_u32[5], pre_u32[6], pre_u32[7]),
                    q_id
                );
                store_global_row(p.fuse_h1_pre, gr, warp_n, kD, p0, p1);
            }
            const uint4 a0 =
                sc_transpose_4x4(make_uint4(act_u32[0], act_u32[1], act_u32[2], act_u32[3]), q_id);
            const uint4 a1 =
                sc_transpose_4x4(make_uint4(act_u32[4], act_u32[5], act_u32[6], act_u32[7]), q_id);
            store_slab_pair(0 + half_n, r, a0, a1);
            if constexpr (kSaveTrain) {
                store_global_row(p.fuse_h1, gr, warp_n, kD, a0, a1);
            }
        }

        // Stage 5: fuse_out = fuse_h1 (sAct[0..1]) @ fuse3_w^T + fuse3_b.
        // Note: run_k128_gemm issues __syncthreads() before reading sAct[0..1]!
        run_k128_gemm(acc, 0, p.fuse3_w);

        // Stage 6: score_ln = LN(fuse_out) -> sAct[2..3] (disjoint from sAct[0..1]!).
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            std::uint32_t fo_u32[8];
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 bf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.fuse3_b + c))
                );
                const __nv_bfloat162 yv =
                    __floats2bfloat162_rn(acc[ni][sub * 2 + 0] + bf.x, acc[ni][sub * 2 + 1] + bf.y);
                if constexpr (kSaveTrain) {
                    std::memcpy(&fo_u32[ni], &yv, sizeof(yv));
                }
                const float2 yf = __bfloat1622float2(yv);
                acc[ni][sub * 2 + 0] = yf.x;
                acc[ni][sub * 2 + 1] = yf.y;
                sum += yf.x + yf.y;
                sum2 += yf.x * yf.x + yf.y * yf.y;
            }
            if constexpr (kSaveTrain) {
                const uint4 st0 =
                    sc_transpose_4x4(make_uint4(fo_u32[0], fo_u32[1], fo_u32[2], fo_u32[3]), q_id);
                const uint4 st1 =
                    sc_transpose_4x4(make_uint4(fo_u32[4], fo_u32[5], fo_u32[6], fo_u32[7]), q_id);
                store_global_row(p.fuse_out, gr, warp_n, kD, st0, st1);
            }
            sum += __shfl_xor_sync(kScorerFullMask, sum, 1);
            sum2 += __shfl_xor_sync(kScorerFullMask, sum2, 1);
            sum += __shfl_xor_sync(kScorerFullMask, sum, 2);
            sum2 += __shfl_xor_sync(kScorerFullMask, sum2, 2);
            if (q_id == 0) {
                sLN[r * 4 + half_n * 2 + 0] = sum;
                sLN[r * 4 + half_n * 2 + 1] = sum2;
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const float mean = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * (1.0f / 128.0f);
            const float var =
                fmaxf((sLN[r * 4 + 1] + sLN[r * 4 + 3]) * (1.0f / 128.0f) - mean * mean, 0.0f);
            const float rstd = rsqrtf(var + kScorerLnEps);
            if constexpr (kSaveTrain) {
                if (gr < M && half_n == 0 && q_id == 0) {
                    if (p.score_mean != nullptr) {
                        p.score_mean[gr] = mean;
                    }
                    if (p.score_rstd != nullptr) {
                        p.score_rstd[gr] = rstd;
                    }
                }
            }
            std::uint32_t sln_u32[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 gw = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.score_ln_w + c))
                );
                const float2 bw = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.score_ln_b + c))
                );
                const __nv_bfloat162 yv = __floats2bfloat162_rn(
                    (acc[ni][sub * 2 + 0] - mean) * rstd * gw.x + bw.x,
                    (acc[ni][sub * 2 + 1] - mean) * rstd * gw.y + bw.y
                );
                std::memcpy(&sln_u32[ni], &yv, sizeof(yv));
            }
            const uint4 st0 =
                sc_transpose_4x4(make_uint4(sln_u32[0], sln_u32[1], sln_u32[2], sln_u32[3]), q_id);
            const uint4 st1 =
                sc_transpose_4x4(make_uint4(sln_u32[4], sln_u32[5], sln_u32[6], sln_u32[7]), q_id);
            store_slab_pair(2 + half_n, r, st0, st1);
            if constexpr (kSaveTrain) {
                store_global_row(p.score_ln, gr, warp_n, kD, st0, st1);
            }
        }

        // Stage 7: score_h1 = GELU(score_ln (sAct[2..3]) @ score1_w^T + score1_b).
        run_k128_gemm(acc, 2, p.score1_w);

        // Stage 8: dot(score_h1, score3_w) + score3_b -> logits_f32.
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            std::uint32_t pre_u32[8];
            std::uint32_t act_u32[8];
            float dot = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 bf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.score1_b + c))
                );
                const float p0 = acc[ni][sub * 2 + 0] + bf.x;
                const float p1 = acc[ni][sub * 2 + 1] + bf.y;
                if constexpr (kSaveTrain) {
                    const __nv_bfloat162 pv = __floats2bfloat162_rn(p0, p1);
                    std::memcpy(&pre_u32[ni], &pv, sizeof(pv));
                }
                const float2 gv = sc_gelu_pair(p0, p1);
                const __nv_bfloat162 av = __floats2bfloat162_rn(gv.x, gv.y);
                if constexpr (kSaveTrain) {
                    std::memcpy(&act_u32[ni], &av, sizeof(av));
                }
                const float2 af = __bfloat1622float2(av);
                const float2 w3 = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.score3_w + c))
                );
                dot += af.x * w3.x + af.y * w3.y;
            }
            if constexpr (kSaveTrain) {
                const uint4 p0 = sc_transpose_4x4(
                    make_uint4(pre_u32[0], pre_u32[1], pre_u32[2], pre_u32[3]),
                    q_id
                );
                const uint4 p1 = sc_transpose_4x4(
                    make_uint4(pre_u32[4], pre_u32[5], pre_u32[6], pre_u32[7]),
                    q_id
                );
                store_global_row(p.score_h1_pre, gr, warp_n, kD, p0, p1);
                const uint4 a0 = sc_transpose_4x4(
                    make_uint4(act_u32[0], act_u32[1], act_u32[2], act_u32[3]),
                    q_id
                );
                const uint4 a1 = sc_transpose_4x4(
                    make_uint4(act_u32[4], act_u32[5], act_u32[6], act_u32[7]),
                    q_id
                );
                store_global_row(p.score_h1, gr, warp_n, kD, a0, a1);
            }
            dot += __shfl_xor_sync(kScorerFullMask, dot, 1);
            dot += __shfl_xor_sync(kScorerFullMask, dot, 2);
            if (q_id == 0) {
                sLN[r * 2 + half_n] = dot;
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            if (gr < M && half_n == 0 && q_id == 0) {
                p.logits_f32[gr] = sLN[r * 2 + 0] + sLN[r * 2 + 1] + score3_b_val;
            }
        }
        __syncthreads();
    }
}

}  // namespace

namespace detail {

void ensure_scorer_mlp_fwd_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(scorer_edit_mlp_fwd_bf16_kernel<true>),
            kScorerMlpDynSmemBytes
        );
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(scorer_edit_mlp_fwd_bf16_kernel<false>),
            kScorerMlpDynSmemBytes
        );
    });
}

}  // namespace detail

void launch_scorer_edit_mlp_fwd_bf16(
    const ScorerEditMlpFwdParams& params,
    int cand_rows,
    bool save_train,
    cudaStream_t stream
) {
    if (cand_rows <= 0) {
        return;
    }
    detail::ensure_scorer_mlp_fwd_carveout(stream);
    const int m_tiles = (cand_rows + 63) / 64;
    const int max_ctas = detail::query_sm_count();
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    if (save_train) {
        scorer_edit_mlp_fwd_bf16_kernel<true>
            <<<grid, 256U, static_cast<std::size_t>(detail::kScorerMlpDynSmemBytes), stream>>>(
                params,
                cand_rows
            );
    } else {
        scorer_edit_mlp_fwd_bf16_kernel<false>
            <<<grid, 256U, static_cast<std::size_t>(detail::kScorerMlpDynSmemBytes), stream>>>(
                params,
                cand_rows
            );
    }
}

}  // namespace hydra3::kernels
