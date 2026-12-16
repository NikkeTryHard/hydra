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

namespace hydra3::v72::gh200 {
namespace {

namespace ptx = hydra3::v72::gh200::detail;
using namespace hydra3::v72::detail;
using namespace hydra3::v72::gh200::event_gru_detail;

// Persistent single-launch 4-game/CTA (8 warps) BF16-MMA Event-GRU Backward + Prescan.
// Keeps 100% of W_h[128, 384] resident (12 K-steps in regs + 12 K-steps in conflict-free uint4
// dynamic SMEM), caches decoded events + seat mean grads in SMEM, keeps bias accumulators in
// registers, and prefetches next-step cache_gates/cache_h/nh_bf16/dout_b across the 24-K-step MMA.
// 2 CTAs/SM across 132 Hopper SMs (16 active warps/SM, 132 KiB SMEM / 124 KiB L1), STACK: 0!
__global__ void __launch_bounds__(kRecThreads, 2) v72_event_gru_rec_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws,
    const Bf16* __restrict__ wh_bf16
) {
    extern __shared__ uint4 dyn_wh_bwd[];  // [kRecBwdSmemKs][kRecWarps][32] = 48 KiB
    alignas(16) __shared__ U32 s_dph_bf2[kRecGames][k3 / 2 + 2];
    alignas(16) __shared__ float s_dh_add[kRecGames][kDim + 4];
    alignas(16) __shared__ float s_dm_seat[kRecGames][4][kDim];
    alignas(16) __shared__ float s_inv_cnt[kRecGames][40];
    alignas(16) __shared__ std::uint16_t s_ev_dec[kRecGames][kMaxLen];
    __shared__ std::int8_t s_cnt[kRecGames][40];
    __shared__ std::int8_t s_last[kRecGames][40];
    alignas(16) __shared__ float s_bhn[kDim];
    __shared__ int s_len[kRecGames];
    __shared__ int s_max_t;

    const int b0 = static_cast<int>(blockIdx.x) * kRecGames;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3
    const int g_idx = warp >> 1;  // 0..3 (2 warps per game)
    const int w_half = warp & 1;  // 0..1
    const int d2 = w_half * 64 + lane * 2;
    const int b_me = b0 + g_idx;
    const bool valid_b = (b_me < cfg.batch);
    const float2 z2 = make_float2(0.0F, 0.0F);

    if (tid < kDim) {
        s_bhn[tid] = w.gru_bh[2 * kDim + tid];
    }
    int my_len = 0;
    if (valid_b) {
        const int lr = (g.event_lens != nullptr) ? g.event_lens[b_me] : cfg.max_len;
        my_len = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
    if (w_half == 0) {
        if (lane == 0) {
            s_len[g_idx] = my_len;
        }
        for (int tok = lane; tok < kToks; tok += 32) {
            s_cnt[g_idx][tok] = 0;
            s_last[g_idx][tok] = -1;
        }
        if (valid_b) {
            for (int t = lane; t < my_len; t += 32) {
                s_ev_dec[g_idx][t] =
                    encode_rec_ev_gh200(__ldg(g.events_u32 + ev_base + static_cast<Sz>(t)));
            }
        }
        __syncwarp();
        if (lane == 0 && valid_b) {
            for (int t = 0; t < my_len; ++t) {
                const std::uint16_t dec = s_ev_dec[g_idx][t];
                if (dec == 0U) {
                    continue;
                }
                const int face = static_cast<int>(dec >> 4U);
                if (face < 34) {
                    s_cnt[g_idx][face] = static_cast<std::int8_t>(s_cnt[g_idx][face] + 1);
                    s_last[g_idx][face] = static_cast<std::int8_t>(t);
                }
                if ((dec & 2U) != 0U) {
                    const int rs = static_cast<int>((dec >> 2U) & 3U);
                    s_cnt[g_idx][34 + rs] = static_cast<std::int8_t>(s_cnt[g_idx][34 + rs] + 1);
                    s_last[g_idx][34 + rs] = static_cast<std::int8_t>(t);
                }
                s_cnt[g_idx][38] = static_cast<std::int8_t>(s_cnt[g_idx][38] + 1);
                s_last[g_idx][38] = static_cast<std::int8_t>(t);
            }
        }
        __syncwarp();
        for (int tok = lane; tok < kToks; tok += 32) {
            const int c = static_cast<int>(s_cnt[g_idx][tok]);
            s_inv_cnt[g_idx][tok] = (c > 0) ? (1.0F / static_cast<float>(c)) : 0.0F;
        }
    }

    const Sz b_sz = static_cast<Sz>(cfg.batch);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    Bf16* dph_bf16 = reinterpret_cast<Bf16*>(ws.d_pre_h);
    const Bf16* nh_bf16 = reinterpret_cast<const Bf16*>(ws.nh_or_dc2);
    if (valid_b) {
        for (int t = my_len; t < cfg.max_len; ++t) {
            const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me)) * k3;
            *reinterpret_cast<U32*>(xg_bf16 + tb3 + d2) = 0U;
            *reinterpret_cast<U32*>(xg_bf16 + tb3 + kDim + d2) = 0U;
            *reinterpret_cast<U32*>(xg_bf16 + tb3 + 2 * kDim + d2) = 0U;
            *reinterpret_cast<U32*>(dph_bf16 + tb3 + d2) = 0U;
            *reinterpret_cast<U32*>(dph_bf16 + tb3 + kDim + d2) = 0U;
            *reinterpret_cast<U32*>(dph_bf16 + tb3 + 2 * kDim + d2) = 0U;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < kRecGames; ++i) {
            if (s_len[i] > mt) {
                mt = s_len[i];
            }
        }
        s_max_t = mt;
    }
    __syncthreads();
    const int max_t = s_max_t;
    if (max_t <= 0) {
        if (valid_b) {
            float* ba = ws.bias_acc + static_cast<Sz>(b_me) * 4U * kDim;
            *reinterpret_cast<float2*>(ba + d2) = z2;
            *reinterpret_cast<float2*>(ba + kDim + d2) = z2;
            *reinterpret_cast<float2*>(ba + 2 * kDim + d2) = z2;
            *reinterpret_cast<float2*>(ba + 3 * kDim + d2) = z2;
        }
        return;
    }

    // Load 100% of W_h[128, 384] BF16 -> 12 K-steps in regs (48 regs) + 12 K-steps in uint4 SMEM.
    U32 wt_reg[kRecBwdRegKs][4];
    const int n_base = warp * 16;
    const U32* wh_u32_r0 =
        reinterpret_cast<const U32*>(wh_bf16 + static_cast<Sz>(n_base + gid) * k3);
    const U32* wh_u32_r1 =
        reinterpret_cast<const U32*>(wh_bf16 + static_cast<Sz>(n_base + gid + 8) * k3);
#pragma unroll
    for (int ks = 0; ks < kRecBwdRegKs; ++ks) {
        const int k2 = ks * 8 + tig;
        wt_reg[ks][0] = __ldg(wh_u32_r0 + k2);
        wt_reg[ks][1] = __ldg(wh_u32_r1 + k2);
        wt_reg[ks][2] = __ldg(wh_u32_r0 + k2 + 4);
        wt_reg[ks][3] = __ldg(wh_u32_r1 + k2 + 4);
    }
#pragma unroll 1
    for (int ts = 0; ts < kRecBwdSmemKs; ++ts) {
        const int k2 = (kRecBwdRegKs + ts) * 8 + tig;
        dyn_wh_bwd[(ts * kRecWarps + warp) * 32 + lane] = make_uint4(
            __ldg(wh_u32_r0 + k2),
            __ldg(wh_u32_r1 + k2),
            __ldg(wh_u32_r0 + k2 + 4),
            __ldg(wh_u32_r1 + k2 + 4)
        );
    }

    const float* dout_b =
        valid_b ? (g.d_out_tokens_2d + static_cast<Sz>(b_me) * kToks * 2U * kDim + d2) : nullptr;
    const float2 bhn2 = *reinterpret_cast<const float2*>(&s_bhn[d2]);
    const int last38 = valid_b ? static_cast<int>(s_last[g_idx][38]) : -1;
    float2 dm38_scaled = z2;
    if (valid_b) {
#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            if (s_cnt[g_idx][34 + rs] > 0) {
                const float inv_c = s_inv_cnt[g_idx][34 + rs];
                const float2 dm =
                    __ldg(reinterpret_cast<const float2*>(dout_b + (34 + rs) * 2 * kDim));
                *reinterpret_cast<float2*>(&s_dm_seat[g_idx][rs][d2]) =
                    make_float2(dm.x * inv_c, dm.y * inv_c);
            } else {
                *reinterpret_cast<float2*>(&s_dm_seat[g_idx][rs][d2]) = z2;
            }
        }
        if (s_cnt[g_idx][38] > 0) {
            const float inv_c38 = s_inv_cnt[g_idx][38];
            const float2 dm38 = __ldg(reinterpret_cast<const float2*>(dout_b + 38 * 2 * kDim));
            dm38_scaled = make_float2(dm38.x * inv_c38, dm38.y * inv_c38);
        }
    }

    float dh0 = 0.0F;
    float dh1 = 0.0F;
    float2 ba0 = z2;
    float2 ba1 = z2;
    float2 ba2 = z2;
    float2 ba3 = z2;
    const int u_idx = w_half * 32 + lane;

    for (int t = max_t - 1; t >= 0; --t) {
        const bool active = valid_b && (t < my_len);
        if (active) {
            const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me);
            const Sz tb3 = tb * k3;
            const float2 rv2 = __ldg(reinterpret_cast<const float2*>(g.cache_gates + tb3 + d2));
            const float2 zv2 =
                __ldg(reinterpret_cast<const float2*>(g.cache_gates + tb3 + kDim + d2));
            const float2 nv2 =
                __ldg(reinterpret_cast<const float2*>(g.cache_gates + tb3 + 2 * kDim + d2));
            float2 hp2 = z2;
            float2 nh2 = z2;
            if (t > 0) {
                const Sz tb_prev = static_cast<Sz>(t - 1) * b_sz + static_cast<Sz>(b_me);
                hp2 = __ldg(reinterpret_cast<const float2*>(g.cache_h + tb_prev * kDim + d2));
                nh2 = unpack_bf16x2_gh200(
                    __ldg(reinterpret_cast<const U32*>(nh_bf16 + tb * kDim + d2))
                );
            }

            const std::uint16_t ev_dec = s_ev_dec[g_idx][t];
            if (ev_dec != 0U) {
                const int face = static_cast<int>(ev_dec >> 4U);
                if (face < 34) {
                    const float inv_c = s_inv_cnt[g_idx][face];
                    const float2 dm =
                        __ldg(reinterpret_cast<const float2*>(dout_b + face * 2 * kDim));
                    dh0 = fmaf(dm.x, inv_c, dh0);
                    dh1 = fmaf(dm.y, inv_c, dh1);
                    if (static_cast<int>(s_last[g_idx][face]) == t) {
                        const float2 dl =
                            __ldg(reinterpret_cast<const float2*>(dout_b + face * 2 * kDim + kDim));
                        dh0 += dl.x;
                        dh1 += dl.y;
                    }
                }
                if ((ev_dec & 2U) != 0U) {
                    const int rs = static_cast<int>((ev_dec >> 2U) & 3U);
                    const float2 dms = *reinterpret_cast<const float2*>(&s_dm_seat[g_idx][rs][d2]);
                    dh0 += dms.x;
                    dh1 += dms.y;
                    if (static_cast<int>(s_last[g_idx][34 + rs]) == t) {
                        const float2 dl = __ldg(
                            reinterpret_cast<const float2*>(dout_b + (34 + rs) * 2 * kDim + kDim)
                        );
                        dh0 += dl.x;
                        dh1 += dl.y;
                    }
                }
                dh0 += dm38_scaled.x;
                dh1 += dm38_scaled.y;
                if (last38 == t) {
                    const float2 dl38 =
                        __ldg(reinterpret_cast<const float2*>(dout_b + 38 * 2 * kDim + kDim));
                    dh0 += dl38.x;
                    dh1 += dl38.y;
                }
            }

            const float dn0 = dh0 * (1.0F - zv2.x);
            const float dn1 = dh1 * (1.0F - zv2.y);
            const float dz0 = dh0 * (hp2.x - nv2.x);
            const float dz1 = dh1 * (hp2.y - nv2.y);
            const float dpn0 = dn0 * (1.0F - nv2.x * nv2.x);
            const float dpn1 = dn1 * (1.0F - nv2.y * nv2.y);
            const float dpr0 = dpn0 * (bhn2.x + nh2.x) * rv2.x * (1.0F - rv2.x);
            const float dpr1 = dpn1 * (bhn2.y + nh2.y) * rv2.y * (1.0F - rv2.y);
            const float dpz0 = dz0 * zv2.x * (1.0F - zv2.x);
            const float dpz1 = dz1 * zv2.y * (1.0F - zv2.y);
            const float dpnh0 = dpn0 * rv2.x;
            const float dpnh1 = dpn1 * rv2.y;
            dh0 *= zv2.x;
            dh1 *= zv2.y;

            ba0.x += dpr0;
            ba0.y += dpr1;
            ba1.x += dpz0;
            ba1.y += dpz1;
            ba2.x += dpn0;
            ba2.y += dpn1;
            ba3.x += dpnh0;
            ba3.y += dpnh1;

            const U32 dpr_u = pack_bf16x2_gh200(dpr0, dpr1);
            const U32 dpz_u = pack_bf16x2_gh200(dpz0, dpz1);
            const U32 dpn_u = pack_bf16x2_gh200(dpn0, dpn1);
            const U32 dpnh_u = pack_bf16x2_gh200(dpnh0, dpnh1);

            *reinterpret_cast<U32*>(xg_bf16 + tb3 + d2) = dpr_u;
            *reinterpret_cast<U32*>(xg_bf16 + tb3 + kDim + d2) = dpz_u;
            *reinterpret_cast<U32*>(xg_bf16 + tb3 + 2 * kDim + d2) = dpn_u;
            *reinterpret_cast<U32*>(dph_bf16 + tb3 + d2) = dpr_u;
            *reinterpret_cast<U32*>(dph_bf16 + tb3 + kDim + d2) = dpz_u;
            *reinterpret_cast<U32*>(dph_bf16 + tb3 + 2 * kDim + d2) = dpnh_u;

            s_dph_bf2[g_idx][u_idx] = dpr_u;
            s_dph_bf2[g_idx][64 + u_idx] = dpz_u;
            s_dph_bf2[g_idx][128 + u_idx] = dpnh_u;
        } else {
            s_dph_bf2[g_idx][u_idx] = 0U;
            s_dph_bf2[g_idx][64 + u_idx] = 0U;
            s_dph_bf2[g_idx][128 + u_idx] = 0U;
        }

        if (t > 0) {
            if (valid_b && (t - 1) < my_len) {
                const Sz tb_p = static_cast<Sz>(t - 1) * b_sz + static_cast<Sz>(b_me);
                const Sz tb3_p = tb_p * k3;
                ptx::prefetch_global_l1(g.cache_gates + tb3_p + d2);
                ptx::prefetch_global_l1(g.cache_gates + tb3_p + kDim + d2);
                ptx::prefetch_global_l1(g.cache_gates + tb3_p + 2 * kDim + d2);
                if (t > 1) {
                    const Sz tb_p2 = static_cast<Sz>(t - 2) * b_sz + static_cast<Sz>(b_me);
                    ptx::prefetch_global_l1(g.cache_h + tb_p2 * kDim + d2);
                    ptx::prefetch_global_l1(nh_bf16 + tb_p * kDim + d2);
                }
                const std::uint16_t ev_p = s_ev_dec[g_idx][t - 1];
                if (ev_p != 0U) {
                    const int face_p = static_cast<int>(ev_p >> 4U);
                    if (face_p < 34) {
                        ptx::prefetch_global_l1(dout_b + face_p * 2 * kDim);
                    }
                }
            }
            __syncthreads();
            float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < kRecBwdRegKs; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 b_lo = (gid < kRecGames) ? s_dph_bf2[gid][k2] : 0U;
                const U32 b_hi = (gid < kRecGames) ? s_dph_bf2[gid][k2 + 4] : 0U;
                mma_m16n8k16_bf16_gh200(
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                    wt_reg[ks][0],
                    wt_reg[ks][1],
                    wt_reg[ks][2],
                    wt_reg[ks][3],
                    b_lo,
                    b_hi
                );
            }
#pragma unroll 1
            for (int ts = 0; ts < kRecBwdSmemKs; ++ts) {
                const int k2 = (kRecBwdRegKs + ts) * 8 + tig;
                const U32 b_lo = (gid < kRecGames) ? s_dph_bf2[gid][k2] : 0U;
                const U32 b_hi = (gid < kRecGames) ? s_dph_bf2[gid][k2 + 4] : 0U;
                const uint4 wt = dyn_wh_bwd[(ts * kRecWarps + warp) * 32 + lane];
                mma_m16n8k16_bf16_gh200(c[0], c[1], c[2], c[3], wt.x, wt.y, wt.z, wt.w, b_lo, b_hi);
            }
            if (tig < 2) {
                const int b_row = tig * 2;
                const int n0 = n_base + gid;
                s_dh_add[b_row][n0] = c[0];
                s_dh_add[b_row + 1][n0] = c[1];
                s_dh_add[b_row][n0 + 8] = c[2];
                s_dh_add[b_row + 1][n0 + 8] = c[3];
            }
            __syncthreads();
            if (active) {
                const float2 da = *reinterpret_cast<const float2*>(&s_dh_add[g_idx][d2]);
                dh0 += da.x;
                dh1 += da.y;
            }
        }
    }

    if (valid_b) {
        float* ba = ws.bias_acc + static_cast<Sz>(b_me) * 4U * kDim;
        *reinterpret_cast<float2*>(ba + d2) = ba0;
        *reinterpret_cast<float2*>(ba + kDim + d2) = ba1;
        *reinterpret_cast<float2*>(ba + 2 * kDim + d2) = ba2;
        *reinterpret_cast<float2*>(ba + 3 * kDim + d2) = ba3;
    }
}

void ensure_event_gru_rec_bwd_smem_gh200() {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ULL) {
        check_cuda(
            cudaFuncSetAttribute(
                v72_event_gru_rec_bwd_gh200_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kRecBwdDynSmemBytes)
            ),
            "v72_event_gru_rec_bwd_gh200_smem"
        );
        (void)cudaFuncSetAttribute(
            v72_event_gru_rec_bwd_gh200_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            60
        );
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

__global__ void __launch_bounds__(256, 4) v72_event_bias_reduce_bwd_gh200_kernel(
    EventGruConfig cfg,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= 4 * kDim) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    float sum = 0.0F;
    for (int b = tid; b < cfg.batch; b += 256) {
        sum += bias_acc[static_cast<Sz>(b) * 4U * kDim + col];
    }
    __shared__ float s_red[256];
    s_red[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (col < 2 * kDim) {
            d_gru_bx[col] += s_red[0];
            d_gru_bh[col] += s_red[0];
        } else if (col < 3 * kDim) {
            d_gru_bx[col] += s_red[0];
        } else {
            d_gru_bh[col - kDim] += s_red[0];
        }
    }
}

struct EventBwdPrepBf16Args {
    const float* gru_wx = nullptr;
    const float* gru_wh = nullptr;
    const float* cache_h = nullptr;
    Bf16* wx_bf16 = nullptr;
    Bf16* wh_bf16 = nullptr;
    Bf16* cache_h_bf16 = nullptr;
    Sz cache_h_elems = 0U;
};

__global__ void __launch_bounds__(256, 4) v72_event_bwd_prep_bf16_gh200_kernel(
    EventBwdPrepBf16Args a
) {
    const Sz idx4 = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz stride4 = static_cast<Sz>(gridDim.x) * 256U;
    constexpr Sz kW4 = static_cast<Sz>(kDim * k3) >> 2U;
    for (Sz i = idx4; i < kW4; i += stride4) {
        const float4 wx = __ldg(reinterpret_cast<const float4*>(a.gru_wx) + i);
        const float4 wh = __ldg(reinterpret_cast<const float4*>(a.gru_wh) + i);
        reinterpret_cast<uint2*>(a.wx_bf16)[i] =
            make_uint2(pack_bf16x2_gh200(wx.x, wx.y), pack_bf16x2_gh200(wx.z, wx.w));
        reinterpret_cast<uint2*>(a.wh_bf16)[i] =
            make_uint2(pack_bf16x2_gh200(wh.x, wh.y), pack_bf16x2_gh200(wh.z, wh.w));
    }
    const Sz ch4 = a.cache_h_elems >> 2U;
    for (Sz i = idx4; i < ch4; i += stride4) {
        const float4 ch = __ldg(reinterpret_cast<const float4*>(a.cache_h) + i);
        reinterpret_cast<uint2*>(a.cache_h_bf16)[i] =
            make_uint2(pack_bf16x2_gh200(ch.x, ch.y), pack_bf16x2_gh200(ch.z, ch.w));
    }
}

__global__ void __launch_bounds__(kDim, 4) v72_event_conv_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const Bf16* __restrict__ dc2_bf16
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }

    constexpr int kHotRows =
        kEventEmbSeat + kEventEmbKind + kEventEmbTurn + kEventEmbPostRii + kEventEmbChiGeom;
    __shared__ float s_hot[kHotRows][kDim];
    for (int row = 0; row < kHotRows; ++row) {
        s_hot[row][d] = 0.0F;
    }

    const int len_raw = (g.event_lens != nullptr) ? g.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz ev_base = static_cast<Sz>(b) * ev_stride;
    const Sz b_stride = static_cast<Sz>(cfg.batch) * kDim;
    const Sz bd = static_cast<Sz>(b) * kDim + d;

    const float dw1_w0 = w.dw1_w[0 * kDim + d];
    const float dw1_w1 = w.dw1_w[1 * kDim + d];
    const float dw1_w2 = w.dw1_w[2 * kDim + d];
    const float dw1_w3 = w.dw1_w[3 * kDim + d];
    const float dw1_w4 = w.dw1_w[4 * kDim + d];
    const float dw2_w0 = w.dw2_w[0 * kDim + d];
    const float dw2_w1 = w.dw2_w[1 * kDim + d];
    const float dw2_w2 = w.dw2_w[2 * kDim + d];
    const float dw2_w3 = w.dw2_w[3 * kDim + d];
    const float dw2_w4 = w.dw2_w[4 * kDim + d];

    float dp2_0 = 0.0F;
    float dp2_1 = 0.0F;
    float dp2_2 = 0.0F;
    float dp2_3 = 0.0F;
    float dp2_4 = 0.0F;
    float dp1_0 = 0.0F;
    float dp1_1 = 0.0F;
    float dp1_2 = 0.0F;
    float dp1_3 = 0.0F;
    float dp1_4 = 0.0F;

    float acc_dw1_w0 = 0.0F;
    float acc_dw1_w1 = 0.0F;
    float acc_dw1_w2 = 0.0F;
    float acc_dw1_w3 = 0.0F;
    float acc_dw1_w4 = 0.0F;
    float acc_dw2_w0 = 0.0F;
    float acc_dw2_w1 = 0.0F;
    float acc_dw2_w2 = 0.0F;
    float acc_dw2_w3 = 0.0F;
    float acc_dw2_w4 = 0.0F;
    float acc_dw1_b = 0.0F;
    float acc_dw2_b = 0.0F;

    for (int t = len - 1; t >= 0; --t) {
        const Sz td = static_cast<Sz>(t) * b_stride + bd;
        const float p2 = g.cache_c2[td];
        const float p1 = g.cache_c1[td];
        const float x0 = g.cache_x0[td];
        const float dc2 = __bfloat162float(dc2_bf16[td]);

        const float dp2 = dc2 * dsilu_from_x(p2);
        acc_dw2_b += dp2;
        dp2_4 = dp2_3;
        dp2_3 = dp2_2;
        dp2_2 = dp2_1;
        dp2_1 = dp2_0;
        dp2_0 = dp2;

        const float c1 = siluf_fast(p1);
        acc_dw2_w4 += c1 * dp2_0;
        acc_dw2_w3 += c1 * dp2_1;
        acc_dw2_w2 += c1 * dp2_2;
        acc_dw2_w1 += c1 * dp2_3;
        acc_dw2_w0 += c1 * dp2_4;

        const float dc1 =
            dw2_w4 * dp2_0 + dw2_w3 * dp2_1 + dw2_w2 * dp2_2 + dw2_w1 * dp2_3 + dw2_w0 * dp2_4;
        const float dp1 = dc1 * dsilu_from_x(p1);
        acc_dw1_b += dp1;
        dp1_4 = dp1_3;
        dp1_3 = dp1_2;
        dp1_2 = dp1_1;
        dp1_1 = dp1_0;
        dp1_0 = dp1;

        acc_dw1_w4 += x0 * dp1_0;
        acc_dw1_w3 += x0 * dp1_1;
        acc_dw1_w2 += x0 * dp1_2;
        acc_dw1_w1 += x0 * dp1_3;
        acc_dw1_w0 += x0 * dp1_4;

        const float dx0 =
            dw1_w4 * dp1_0 + dw1_w3 * dp1_1 + dw1_w2 * dp1_2 + dw1_w1 * dp1_3 + dw1_w0 * dp1_4;

        int rs = 0;
        int kd = 0;
        int t37 = 37;
        int pr = 0;
        int tb = 0;
        int cg = 0;
        unpack_event(g.events_u32[ev_base + static_cast<Sz>(t)], rs, kd, t37, pr, tb, cg);
        if (kd != 0) {
            s_hot[rs][d] += dx0;
            s_hot[4 + kd][d] += dx0;
            s_hot[14 + tb][d] += dx0;
            s_hot[22 + pr][d] += dx0;
            s_hot[24 + cg][d] += dx0;
            atomicAdd(&g.d_emb_table[(kOffTile + t37) * kDim + d], dx0);
        }
    }

    atomicAdd(&g.d_dw1_w[0 * kDim + d], acc_dw1_w0);
    atomicAdd(&g.d_dw1_w[1 * kDim + d], acc_dw1_w1);
    atomicAdd(&g.d_dw1_w[2 * kDim + d], acc_dw1_w2);
    atomicAdd(&g.d_dw1_w[3 * kDim + d], acc_dw1_w3);
    atomicAdd(&g.d_dw1_w[4 * kDim + d], acc_dw1_w4);
    atomicAdd(&g.d_dw2_w[0 * kDim + d], acc_dw2_w0);
    atomicAdd(&g.d_dw2_w[1 * kDim + d], acc_dw2_w1);
    atomicAdd(&g.d_dw2_w[2 * kDim + d], acc_dw2_w2);
    atomicAdd(&g.d_dw2_w[3 * kDim + d], acc_dw2_w3);
    atomicAdd(&g.d_dw2_w[4 * kDim + d], acc_dw2_w4);
    atomicAdd(&g.d_dw1_b[d], acc_dw1_b);
    atomicAdd(&g.d_dw2_b[d], acc_dw2_b);

    for (int r = 0; r < 14; ++r) {
        if (s_hot[r][d] != 0.0F) {
            atomicAdd(&g.d_emb_table[r * kDim + d], s_hot[r][d]);
        }
    }
    for (int r = 0; r < 14; ++r) {
        if (s_hot[14 + r][d] != 0.0F) {
            atomicAdd(&g.d_emb_table[(kOffTurn + r) * kDim + d], s_hot[14 + r][d]);
        }
    }
}

}  // namespace

void launch_v72_event_gru_bwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len > kMaxLen) {
        throw std::invalid_argument("event_gru_bwd_gh200 requires dim=128, conv_k=5, max_len<=72");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_gh200_stream");

    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const Sz bd = static_cast<Sz>(cfg.batch) * kDim;
    const Sz md = static_cast<Sz>(m) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;

    const Bf16* c2_bf16 = reinterpret_cast<const Bf16*>(ws.c2_act);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    Bf16* dph_bf16 = reinterpret_cast<Bf16*>(ws.d_pre_h);
    Bf16* nh_bf16 = reinterpret_cast<Bf16*>(ws.nh_or_dc2);
    Bf16* cache_h_bf16 = nh_bf16 + md;

    ScopedStreamBf16 tmp_w{};
    Bf16* wx_bf16 = nullptr;
    Bf16* wh_bf16 = nullptr;
    if (eg_ws_fits_bf16_weights(cfg)) {
        wx_bf16 = xg_bf16 + 3U * md;
        wh_bf16 = dph_bf16 + 3U * md;
    } else {
        tmp_w.alloc(2U * static_cast<Sz>(kDim * k3), stream);
        wx_bf16 = tmp_w.ptr;
        wh_bf16 = tmp_w.ptr + static_cast<Sz>(kDim * k3);
    }

    const Sz ch_elems =
        (m_prev > 0 && v.cache_h != nullptr) ? (static_cast<Sz>(m_prev) * kDim) : 0U;
    const Sz max_n4 = (ch_elems > static_cast<Sz>(kDim * k3)) ? (ch_elems >> 2U)
                                                              : (static_cast<Sz>(kDim * k3) >> 2U);
    const unsigned int need_b = static_cast<unsigned int>((max_n4 + 255U) / 256U);
    const unsigned int prep_blocks = (need_b < 528U) ? need_b : 528U;
    v72_event_bwd_prep_bf16_gh200_kernel<<<prep_blocks, 256U, 0U, stream>>>(
        {w.gru_wx, w.gru_wh, v.cache_h, wx_bf16, wh_bf16, cache_h_bf16, ch_elems}
    );
    check_cuda(cudaGetLastError(), "v72_event_bwd_prep_bf16_gh200");

    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                kDim,
                m_prev,
                kDim,
                &alpha,
                wh_bf16 + 2 * kDim,
                CUDA_R_16BF,
                k3,
                cache_h_bf16,
                CUDA_R_16BF,
                kDim,
                &beta_zero,
                nh_bf16 + bd,
                CUDA_R_16BF,
                kDim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_nh_bf16"
        );
    }

    ensure_event_gru_rec_bwd_smem_gh200();
    const unsigned int rec_blocks =
        static_cast<unsigned int>((cfg.batch + kRecGames - 1) / kRecGames);
    v72_event_gru_rec_bwd_gh200_kernel<<<rec_blocks, kRecThreads, kRecBwdDynSmemBytes, stream>>>(
        cfg,
        w,
        v,
        ws,
        wh_bf16
    );
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_bwd_gh200");

    v72_event_bias_reduce_bwd_gh200_kernel<<<
        static_cast<unsigned int>(4 * kDim),
        256U,
        0U,
        stream>>>(cfg, ws.bias_acc, v.d_gru_bx, v.d_gru_bh);
    check_cuda(cudaGetLastError(), "v72_event_bias_reduce_bwd_gh200");

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            c2_bf16,
            CUDA_R_16BF,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dwx_bf16"
    );
    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k3,
                kDim,
                m_prev,
                &alpha,
                dph_bf16 + static_cast<Sz>(cfg.batch) * k3,
                CUDA_R_16BF,
                k3,
                cache_h_bf16,
                CUDA_R_16BF,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_dwh_bf16"
        );
    }
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kDim,
            m,
            k3,
            &alpha,
            wx_bf16,
            CUDA_R_16BF,
            k3,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            &beta_zero,
            nh_bf16,
            CUDA_R_16BF,
            kDim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dc2_bf16"
    );

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_bwd_gh200_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, nh_bf16);
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd_gh200");
}

}  // namespace hydra3::v72::gh200
