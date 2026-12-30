#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_event_gru_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/common/event_gru_detail.cuh"
#include "v72_gh200_event_gru_bwd_detail.cuh"

namespace hydra3::v72::gh200 {

// Coalesced 4-CTA x 128-thread reduction over CTA-reduced bias_acc[num_rows, 4*kDim] (< 1.5 us).
__global__ void __launch_bounds__(kDim, 4) v72_event_bias_reduce_bwd_gh200_kernel(
    int num_rows,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (blk >= 4 || d >= kDim) {
        return;
    }
    float sum = 0.0F;
    for (int r = 0; r < num_rows; ++r) {
        sum += __ldg(bias_acc + (static_cast<Sz>(r) * 4U + static_cast<Sz>(blk)) * kDim + d);
    }
    const int col = blk * kDim + d;
    if (blk < 2) {
        d_gru_bx[col] += sum;
        d_gru_bh[col] += sum;
    } else if (blk == 2) {
        d_gru_bx[col] += sum;
    } else {
        d_gru_bh[2 * kDim + d] += sum;
    }
}

// Vectorized 128-bit (16 floats -> 2x st.global.v4.u32) FP32->BF16 weight & cache_h cast.
__global__ void __launch_bounds__(256, 4) v72_event_bwd_prep_bf16_gh200_kernel(
    EventBwdPrepBf16Args a
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;

    constexpr Sz kW8 = static_cast<Sz>(kDim * k3) >> 3U;  // 6,144 exact (49,152 / 8)
    for (Sz i = idx; i < kW8; i += stride) {
        const float4 wx0 = __ldg(reinterpret_cast<const float4*>(a.gru_wx) + i * 2U);
        const float4 wx1 = __ldg(reinterpret_cast<const float4*>(a.gru_wx) + i * 2U + 1U);
        const float4 wh0 = __ldg(reinterpret_cast<const float4*>(a.gru_wh) + i * 2U);
        const float4 wh1 = __ldg(reinterpret_cast<const float4*>(a.gru_wh) + i * 2U + 1U);
        ptx::st_global_v4_u32(
            reinterpret_cast<uint4*>(a.wx_bf16) + i,
            make_uint4(
                pack_bf16x2_gh200(wx0.x, wx0.y),
                pack_bf16x2_gh200(wx0.z, wx0.w),
                pack_bf16x2_gh200(wx1.x, wx1.y),
                pack_bf16x2_gh200(wx1.z, wx1.w)
            )
        );
        ptx::st_global_v4_u32(
            reinterpret_cast<uint4*>(a.wh_bf16) + i,
            make_uint4(
                pack_bf16x2_gh200(wh0.x, wh0.y),
                pack_bf16x2_gh200(wh0.z, wh0.w),
                pack_bf16x2_gh200(wh1.x, wh1.y),
                pack_bf16x2_gh200(wh1.z, wh1.w)
            )
        );
    }

    const Sz ch16 = a.cache_h_elems >> 4U;
    for (Sz i = idx; i < ch16; i += stride) {
        const float4* src = reinterpret_cast<const float4*>(a.cache_h) + i * 4U;
        const float4 c0 = __ldg(src + 0U);
        const float4 c1 = __ldg(src + 1U);
        const float4 c2 = __ldg(src + 2U);
        const float4 c3 = __ldg(src + 3U);
        uint4* dst = reinterpret_cast<uint4*>(a.cache_h_bf16) + i * 2U;
        ptx::st_global_v4_u32(
            dst + 0U,
            make_uint4(
                pack_bf16x2_gh200(c0.x, c0.y),
                pack_bf16x2_gh200(c0.z, c0.w),
                pack_bf16x2_gh200(c1.x, c1.y),
                pack_bf16x2_gh200(c1.z, c1.w)
            )
        );
        ptx::st_global_v4_u32(
            dst + 1U,
            make_uint4(
                pack_bf16x2_gh200(c2.x, c2.y),
                pack_bf16x2_gh200(c2.z, c2.w),
                pack_bf16x2_gh200(c3.x, c3.y),
                pack_bf16x2_gh200(c3.z, c3.w)
            )
        );
    }
    const Sz rem_start = (ch16 << 2U);
    const Sz ch4 = a.cache_h_elems >> 2U;
    for (Sz i = rem_start + idx; i < ch4; i += stride) {
        const float4 ch = __ldg(reinterpret_cast<const float4*>(a.cache_h) + i);
        reinterpret_cast<uint2*>(a.cache_h_bf16)[i] =
            make_uint2(pack_bf16x2_gh200(ch.x, ch.y), pack_bf16x2_gh200(ch.z, ch.w));
    }
}

__device__ __forceinline__ void conv_bwd_add_ddw_gh200(
    float (&s_ddw)[12][2][64],
    int row,
    int gtid,
    float2 v
) noexcept {
    atomicAdd(&s_ddw[row][0][gtid], v.x);
    atomicAdd(&s_ddw[row][1][gtid], v.y);
}

// Persistent vectorized (float2/U32) DWConv1d + Embedding backward with ALL 66 embedding rows
// (including all 38 tile rows!) accumulated in conflict-free SMEM (zero in-loop global atomics!),
// single-MUFU shared-sigmoid SiLU derivative, L1 prefetching, and red.global.v4.f32.add epilogue.
__global__ void __launch_bounds__(kConvBwdThreads, 2) v72_event_conv_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const Bf16* __restrict__ dc2_bf16,
    const std::int32_t* __restrict__ len_perm
) {
    alignas(16) __shared__ float s_demb[kEventEmbTotalRows][2][64];  // 33,792 B (0 bank conf)
    alignas(16) __shared__ float s_ddw[12][2][64];  // 6,144 B (0 bank conf)
    alignas(16) __shared__ U32 s_ev_pack[8][kMaxLen];  // 3,072 B -> 42.0 KiB total

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int grp = tid >> 6;  // 0..3
    const int gtid = tid & 63;  // 0..63 (2 channels/thread -> d2 = gtid * 2)
    const int d2 = gtid * 2;

    for (int i = tid; i < kEventEmbTotalRows * 128; i += kConvBwdThreads) {
        s_demb[i >> 7][(i >> 6) & 1][i & 63] = 0.0F;
    }
    for (int i = tid; i < 12 * 128; i += kConvBwdThreads) {
        s_ddw[i >> 7][(i >> 6) & 1][i & 63] = 0.0F;
    }
    __syncthreads();

    const float2 dw1_w0 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 0 * kDim + d2));
    const float2 dw1_w1 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 1 * kDim + d2));
    const float2 dw1_w2 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 2 * kDim + d2));
    const float2 dw1_w3 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 3 * kDim + d2));
    const float2 dw1_w4 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 4 * kDim + d2));
    const float2 dw2_w0 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 0 * kDim + d2));
    const float2 dw2_w1 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 1 * kDim + d2));
    const float2 dw2_w2 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 2 * kDim + d2));
    const float2 dw2_w3 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 3 * kDim + d2));
    const float2 dw2_w4 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 4 * kDim + d2));

    const float2 z2 = make_float2(0.0F, 0.0F);
    float2 acc_dw1_w0 = z2;
    float2 acc_dw1_w1 = z2;
    float2 acc_dw1_w2 = z2;
    float2 acc_dw1_w3 = z2;
    float2 acc_dw1_w4 = z2;
    float2 acc_dw1_b = z2;
    float2 acc_dw2_w0 = z2;
    float2 acc_dw2_w1 = z2;
    float2 acc_dw2_w2 = z2;
    float2 acc_dw2_w3 = z2;
    float2 acc_dw2_w4 = z2;
    float2 acc_dw2_b = z2;

    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz b_stride = static_cast<Sz>(cfg.batch) * kDim;
    const int slot_stride = static_cast<int>(gridDim.x) * kConvBwdGroups;

    for (int slot = static_cast<int>(blockIdx.x) * kConvBwdGroups + grp; slot < cfg.batch;
         slot += slot_stride) {
        const int b = (len_perm != nullptr) ? __ldg(len_perm + slot) : slot;
        const int len_raw = (g.event_lens != nullptr) ? __ldg(g.event_lens + b) : cfg.max_len;
        const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
        if (len <= 0) {
            continue;
        }
        const Sz ev_base = static_cast<Sz>(b) * ev_stride;
        const Sz bd = static_cast<Sz>(b) * kDim + d2;

        for (int t = lane; t < len; t += 32) {
            s_ev_pack[warp][t] =
                pack_conv_ev_gh200(__ldg(g.events_u32 + ev_base + static_cast<Sz>(t)));
        }
        __syncwarp();

        float2 dp2_0 = z2;
        float2 dp2_1 = z2;
        float2 dp2_2 = z2;
        float2 dp2_3 = z2;
        float2 dp1_0 = z2;
        float2 dp1_1 = z2;
        float2 dp1_2 = z2;
        float2 dp1_3 = z2;

        for (int t = len - 1; t >= 0; --t) {
            const Sz td = static_cast<Sz>(t) * b_stride + bd;
            if (t > 0) {
                const Sz td_p = static_cast<Sz>(t - 1) * b_stride + bd;
                ptx::prefetch_global_l1(g.cache_c2 + td_p);
                ptx::prefetch_global_l1(g.cache_c1 + td_p);
                ptx::prefetch_global_l1(g.cache_x0 + td_p);
                ptx::prefetch_global_l1(dc2_bf16 + td_p);
            }
            const float2 p2 = __ldg(reinterpret_cast<const float2*>(g.cache_c2 + td));
            const float2 p1 = __ldg(reinterpret_cast<const float2*>(g.cache_c1 + td));
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(g.cache_x0 + td));
            const float2 dc2 =
                unpack_bf16x2_gh200(__ldg(reinterpret_cast<const U32*>(dc2_bf16 + td)));

            const float2 s2 = make_float2(fast_sigmoid_gh200(p2.x), fast_sigmoid_gh200(p2.y));
            const float2 dp2 = make_float2(
                dc2.x * fast_dsilu_from_sig_gh200(p2.x, s2.x),
                dc2.y * fast_dsilu_from_sig_gh200(p2.y, s2.y)
            );
            acc_dw2_b.x += dp2.x;
            acc_dw2_b.y += dp2.y;
            const float2 dp2_4 = dp2_3;
            dp2_3 = dp2_2;
            dp2_2 = dp2_1;
            dp2_1 = dp2_0;
            dp2_0 = dp2;

            const float2 s1 = make_float2(fast_sigmoid_gh200(p1.x), fast_sigmoid_gh200(p1.y));
            const float2 c1 = make_float2(p1.x * s1.x, p1.y * s1.y);
            acc_dw2_w4.x = fmaf(c1.x, dp2_0.x, acc_dw2_w4.x);
            acc_dw2_w4.y = fmaf(c1.y, dp2_0.y, acc_dw2_w4.y);
            acc_dw2_w3.x = fmaf(c1.x, dp2_1.x, acc_dw2_w3.x);
            acc_dw2_w3.y = fmaf(c1.y, dp2_1.y, acc_dw2_w3.y);
            acc_dw2_w2.x = fmaf(c1.x, dp2_2.x, acc_dw2_w2.x);
            acc_dw2_w2.y = fmaf(c1.y, dp2_2.y, acc_dw2_w2.y);
            acc_dw2_w1.x = fmaf(c1.x, dp2_3.x, acc_dw2_w1.x);
            acc_dw2_w1.y = fmaf(c1.y, dp2_3.y, acc_dw2_w1.y);
            acc_dw2_w0.x = fmaf(c1.x, dp2_4.x, acc_dw2_w0.x);
            acc_dw2_w0.y = fmaf(c1.y, dp2_4.y, acc_dw2_w0.y);

            const float2 dc1 = make_float2(
                fmaf(
                    dw2_w4.x,
                    dp2_0.x,
                    fmaf(
                        dw2_w3.x,
                        dp2_1.x,
                        fmaf(dw2_w2.x, dp2_2.x, fmaf(dw2_w1.x, dp2_3.x, dw2_w0.x * dp2_4.x))
                    )
                ),
                fmaf(
                    dw2_w4.y,
                    dp2_0.y,
                    fmaf(
                        dw2_w3.y,
                        dp2_1.y,
                        fmaf(dw2_w2.y, dp2_2.y, fmaf(dw2_w1.y, dp2_3.y, dw2_w0.y * dp2_4.y))
                    )
                )
            );
            const float2 dp1 = make_float2(
                dc1.x * fast_dsilu_from_sig_gh200(p1.x, s1.x),
                dc1.y * fast_dsilu_from_sig_gh200(p1.y, s1.y)
            );
            acc_dw1_b.x += dp1.x;
            acc_dw1_b.y += dp1.y;
            const float2 dp1_4 = dp1_3;
            dp1_3 = dp1_2;
            dp1_2 = dp1_1;
            dp1_1 = dp1_0;
            dp1_0 = dp1;

            acc_dw1_w4.x = fmaf(x0.x, dp1_0.x, acc_dw1_w4.x);
            acc_dw1_w4.y = fmaf(x0.y, dp1_0.y, acc_dw1_w4.y);
            acc_dw1_w3.x = fmaf(x0.x, dp1_1.x, acc_dw1_w3.x);
            acc_dw1_w3.y = fmaf(x0.y, dp1_1.y, acc_dw1_w3.y);
            acc_dw1_w2.x = fmaf(x0.x, dp1_2.x, acc_dw1_w2.x);
            acc_dw1_w2.y = fmaf(x0.y, dp1_2.y, acc_dw1_w2.y);
            acc_dw1_w1.x = fmaf(x0.x, dp1_3.x, acc_dw1_w1.x);
            acc_dw1_w1.y = fmaf(x0.y, dp1_3.y, acc_dw1_w1.y);
            acc_dw1_w0.x = fmaf(x0.x, dp1_4.x, acc_dw1_w0.x);
            acc_dw1_w0.y = fmaf(x0.y, dp1_4.y, acc_dw1_w0.y);

            const U32 pk = s_ev_pack[warp][t];
            if (pk != 0U) {
                const float2 dx0 = make_float2(
                    fmaf(
                        dw1_w4.x,
                        dp1_0.x,
                        fmaf(
                            dw1_w3.x,
                            dp1_1.x,
                            fmaf(dw1_w2.x, dp1_2.x, fmaf(dw1_w1.x, dp1_3.x, dw1_w0.x * dp1_4.x))
                        )
                    ),
                    fmaf(
                        dw1_w4.y,
                        dp1_0.y,
                        fmaf(
                            dw1_w3.y,
                            dp1_1.y,
                            fmaf(dw1_w2.y, dp1_2.y, fmaf(dw1_w1.y, dp1_3.y, dw1_w0.y * dp1_4.y))
                        )
                    )
                );
                const int r_seat = kOffSeat + static_cast<int>((pk >> 1U) & 3U);
                const int r_kind = kOffKind + static_cast<int>((pk >> 3U) & 15U);
                const int r_tile = kOffTile + static_cast<int>((pk >> 7U) & 63U);
                const int r_turn = kOffTurn + static_cast<int>((pk >> 13U) & 7U);
                const int r_pr = kOffPostRii + static_cast<int>((pk >> 16U) & 1U);
                const int r_cg = kOffChiGeom + static_cast<int>((pk >> 17U) & 3U);
                atomicAdd(&s_demb[r_seat][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_seat][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_kind][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_kind][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_tile][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_tile][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_turn][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_turn][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_pr][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_pr][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_cg][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_cg][1][gtid], dx0.y);
            }
        }
    }

    conv_bwd_add_ddw_gh200(s_ddw, 0, gtid, acc_dw1_w0);
    conv_bwd_add_ddw_gh200(s_ddw, 1, gtid, acc_dw1_w1);
    conv_bwd_add_ddw_gh200(s_ddw, 2, gtid, acc_dw1_w2);
    conv_bwd_add_ddw_gh200(s_ddw, 3, gtid, acc_dw1_w3);
    conv_bwd_add_ddw_gh200(s_ddw, 4, gtid, acc_dw1_w4);
    conv_bwd_add_ddw_gh200(s_ddw, 5, gtid, acc_dw1_b);
    conv_bwd_add_ddw_gh200(s_ddw, 6, gtid, acc_dw2_w0);
    conv_bwd_add_ddw_gh200(s_ddw, 7, gtid, acc_dw2_w1);
    conv_bwd_add_ddw_gh200(s_ddw, 8, gtid, acc_dw2_w2);
    conv_bwd_add_ddw_gh200(s_ddw, 9, gtid, acc_dw2_w3);
    conv_bwd_add_ddw_gh200(s_ddw, 10, gtid, acc_dw2_w4);
    conv_bwd_add_ddw_gh200(s_ddw, 11, gtid, acc_dw2_b);
    __syncthreads();

    const int d4 = lane * 4;
    const int g0 = lane * 2;
    const int g1 = g0 + 1;
    for (int row = warp; row < kEventEmbTotalRows; row += 8) {
        const float v0 = s_demb[row][0][g0];
        const float v1 = s_demb[row][1][g0];
        const float v2 = s_demb[row][0][g1];
        const float v3 = s_demb[row][1][g1];
        if (v0 != 0.0F || v1 != 0.0F || v2 != 0.0F || v3 != 0.0F) {
            ptx::red_global_add_v4_f32(
                g.d_emb_table + static_cast<Sz>(row) * kDim + d4,
                v0,
                v1,
                v2,
                v3
            );
        }
    }
    for (int row = warp; row < 12; row += 8) {
        const float v0 = s_ddw[row][0][g0];
        const float v1 = s_ddw[row][1][g0];
        const float v2 = s_ddw[row][0][g1];
        const float v3 = s_ddw[row][1][g1];
        if (v0 == 0.0F && v1 == 0.0F && v2 == 0.0F && v3 == 0.0F) {
            continue;
        }
        float* dst = nullptr;
        if (row < 5) {
            dst = g.d_dw1_w + static_cast<Sz>(row) * kDim + d4;
        } else if (row == 5) {
            dst = g.d_dw1_b + d4;
        } else if (row < 11) {
            dst = g.d_dw2_w + static_cast<Sz>(row - 6) * kDim + d4;
        } else {
            dst = g.d_dw2_b + d4;
        }
        ptx::red_global_add_v4_f32(dst, v0, v1, v2, v3);
    }
}

}  // namespace hydra3::v72::gh200
