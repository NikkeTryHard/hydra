#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/config.hpp"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Sz = std::size_t;

constexpr int kBeliefFwdThreads = 256;
constexpr int kBeliefBwdThreads = 128;
constexpr int kBeliefSeatsB1 = 4;
constexpr int kBeliefOpps = 3;
constexpr int kBeliefMaxRank = 128;
constexpr int kBeliefBwdMaxRank = 256;
constexpr int kBeliefBwdWarps = kBeliefBwdThreads / 32;

// Hopper coalesced single-read belief bilinear forward (rank <= 128, multiple of 4):
// 1 CTA (256 threads = 8 warps) per batch row; stages b1_seat[4,R] + b2b_seat[3,R] + biases into
// SMEM in one parallel wave, then each warp reads b1_tile / b2b_tile ONCE via coalesced float4
// and dots against all seats in registers.
__global__ __launch_bounds__(kBeliefFwdThreads, 4) void v71_belief_bilinear_fwd_h100_kernel(
    BeliefV71Config cfg,
    BeliefV71FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    alignas(16) __shared__ float4 s_b1_seat[kBeliefSeatsB1][kBeliefMaxRank / 4];
    alignas(16) __shared__ float4 s_b2b_seat[kBeliefOpps][kBeliefMaxRank / 4];
    __shared__ float s_b1_bias[kBeliefSeatsB1];
    __shared__ float s_b2b_bias;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r4 = cfg.rank >> 2;
    const Sz r4_sz = static_cast<Sz>(r4);
    const float inv_sqrt_r = rsqrtf(static_cast<float>(cfg.rank));
    const bool do_b1 = (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool do_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);

    if (warp < kBeliefSeatsB1) {
        float4 sv = f4_zero();
        if (do_b1 && lane < r4) {
            const auto* s4 = reinterpret_cast<const float4*>(v.b1_seat) +
                (static_cast<Sz>(b) * static_cast<Sz>(kBeliefSeatsB1) + static_cast<Sz>(warp)) *
                    r4_sz;
            sv = __ldg(s4 + lane);
        }
        s_b1_seat[warp][lane] = sv;
    } else if (warp < kBeliefSeatsB1 + kBeliefOpps) {
        const int o = warp - kBeliefSeatsB1;
        float4 sv = f4_zero();
        if (do_b2b && lane < r4) {
            const auto* s4 = reinterpret_cast<const float4*>(v.b2b_seat) +
                (static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) + static_cast<Sz>(o)) * r4_sz;
            sv = __ldg(s4 + lane);
        }
        s_b2b_seat[o][lane] = sv;
    } else {
        if (lane < kBeliefSeatsB1) {
            s_b1_bias[lane] = (v.b1_bias != nullptr) ? v.b1_bias[lane] : 0.0F;
        } else if (lane == kBeliefSeatsB1) {
            s_b2b_bias = (v.b2b_bias != nullptr) ? v.b2b_bias[0] : 0.0F;
        }
    }
    __syncthreads();

    if (do_b1) {
        const float4 bs0 = s_b1_seat[0][lane];
        const float4 bs1 = s_b1_seat[1][lane];
        const float4 bs2 = s_b1_seat[2][lane];
        const float4 bs3 = s_b1_seat[3][lane];
        const float bb0 = s_b1_bias[0];
        const float bb1 = s_b1_bias[1];
        const float bb2 = s_b1_bias[2];
        const float bb3 = s_b1_bias[3];
        const auto* t4 = reinterpret_cast<const float4*>(v.b1_tile) +
            static_cast<Sz>(b) * static_cast<Sz>(kTileFaces) * r4_sz;
        const bool out_al16 = is_al(v.b1_logits_out, 15U);
        const Sz b1_row_base = static_cast<Sz>(b) * static_cast<Sz>(kTileFaces);
        for (int t = warp; t < kTileFaces; t += (kBeliefFwdThreads / 32)) {
            const float4 tv =
                (lane < r4) ? ld_global_cs_f4(t4 + static_cast<Sz>(t) * r4_sz + lane) : f4_zero();
            const float d0 = warp_sum_f32(dot4_f32(tv, bs0));
            const float d1 = warp_sum_f32(dot4_f32(tv, bs1));
            const float d2 = warp_sum_f32(dot4_f32(tv, bs2));
            const float d3 = warp_sum_f32(dot4_f32(tv, bs3));
            if (lane == 0) {
                const float z0 = fmaf(d0, inv_sqrt_r, bb0);
                const float z1 = fmaf(d1, inv_sqrt_r, bb1);
                const float z2 = fmaf(d2, inv_sqrt_r, bb2);
                const float z3 = fmaf(d3, inv_sqrt_r, bb3);
                const Sz o_t = b1_row_base + static_cast<Sz>(t);
                if (out_al16) {
                    reinterpret_cast<float4*>(v.b1_logits_out)[o_t] = make_float4(z0, z1, z2, z3);
                } else {
                    float* dst = v.b1_logits_out + (o_t << 2U);
                    dst[0] = z0;
                    dst[1] = z1;
                    dst[2] = z2;
                    dst[3] = z3;
                }
            }
        }
    }

    if (do_b2b) {
        const float4 os0 = s_b2b_seat[0][lane];
        const float4 os1 = s_b2b_seat[1][lane];
        const float4 os2 = s_b2b_seat[2][lane];
        const float b2b_b = s_b2b_bias;
        const auto* t4 = reinterpret_cast<const float4*>(v.b2b_tile) +
            static_cast<Sz>(b) * static_cast<Sz>(kTileFaces) * r4_sz;
        const Sz b2b_base =
            static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) * static_cast<Sz>(kTileFaces);
        for (int t = warp; t < kTileFaces; t += (kBeliefFwdThreads / 32)) {
            const float4 tv =
                (lane < r4) ? ld_global_cs_f4(t4 + static_cast<Sz>(t) * r4_sz + lane) : f4_zero();
            const float d0 = warp_sum_f32(dot4_f32(tv, os0));
            const float d1 = warp_sum_f32(dot4_f32(tv, os1));
            const float d2 = warp_sum_f32(dot4_f32(tv, os2));
            if (lane == 0) {
                const Sz t_sz = static_cast<Sz>(t);
                v.b2b_logits_out[b2b_base + 0U * static_cast<Sz>(kTileFaces) + t_sz] =
                    fmaf(d0, inv_sqrt_r, b2b_b);
                v.b2b_logits_out[b2b_base + 1U * static_cast<Sz>(kTileFaces) + t_sz] =
                    fmaf(d1, inv_sqrt_r, b2b_b);
                v.b2b_logits_out[b2b_base + 2U * static_cast<Sz>(kTileFaces) + t_sz] =
                    fmaf(d2, inv_sqrt_r, b2b_b);
            }
        }
    }
}

// Hopper coalesced single-read belief bilinear backward (rank <= 256, multiple of 4):
// Grid: (batch, gy) with head = blockIdx.y + head_base (0 = B1, 1 = B2b), Block: 128 threads
// (4 warps). Stages d_logits and seat vectors into SMEM, reads tile vectors ONCE via streaming
// float4, writes d_tile ONCE via float4, accumulates d_seat purely in registers across tiles,
// reduces across 4 warps in SMEM (zero SMEM atomics), and emits 1 vectorized/scalar bias reduction
// per batch row.
__global__ __launch_bounds__(kBeliefBwdThreads, 8) void v71_belief_bilinear_bwd_h100_kernel(
    BeliefV71Config cfg,
    BeliefV71BwdViews v,
    int head_base
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int head = static_cast<int>(blockIdx.y) + head_base;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r4 = cfg.rank >> 2;
    const Sz r4_sz = static_cast<Sz>(r4);
    const float inv_sqrt_r = rsqrtf(static_cast<float>(cfg.rank));
    const Sz tile_base4 = static_cast<Sz>(b) * static_cast<Sz>(kTileFaces) * r4_sz;

    alignas(16) __shared__ float4 s_seat[kBeliefSeatsB1][32];
    alignas(16) __shared__ float4 s_red[kBeliefBwdWarps][kBeliefSeatsB1][32];

    alignas(16) __shared__ union {
        float4 b1[kTileFaces];

        struct {
            float g[kBeliefOpps][kTileFaces];
            float wsum[kBeliefOpps];
        } b2b;
    } s_dl;

    if (head == 0) {
        const bool do_tile = (v.db1_tile != nullptr && v.b1_seat != nullptr);
        const bool do_seat = (v.db1_seat != nullptr && v.b1_tile != nullptr);
        const Sz seat_base4 = static_cast<Sz>(b) * static_cast<Sz>(kBeliefSeatsB1) * r4_sz;

        if (warp == 0) {
            float4 g0 = f4_zero();
            float4 g1 = f4_zero();
            if (v.db1_logits != nullptr) {
                const Sz row_base = static_cast<Sz>(b) * static_cast<Sz>(kTileFaces);
                if (is_al(v.db1_logits, 15U)) {
                    const auto* g4 = reinterpret_cast<const float4*>(v.db1_logits) + row_base;
                    g0 = __ldg(g4 + lane);
                    if (lane < 2) {
                        g1 = __ldg(g4 + 32 + lane);
                    }
                } else {
                    const float* gp0 = v.db1_logits + (row_base + static_cast<Sz>(lane)) * 4U;
                    g0 = make_float4(gp0[0], gp0[1], gp0[2], gp0[3]);
                    if (lane < 2) {
                        const float* gp1 =
                            v.db1_logits + (row_base + 32U + static_cast<Sz>(lane)) * 4U;
                        g1 = make_float4(gp1[0], gp1[1], gp1[2], gp1[3]);
                    }
                }
            }
            s_dl.b1[lane] = f4_scale(g0, inv_sqrt_r);
            if (lane < 2) {
                s_dl.b1[32 + lane] = f4_scale(g1, inv_sqrt_r);
            }
            if (v.db1_bias != nullptr && v.db1_logits != nullptr) {
                const float4 loc = f4_add(g0, g1);
                const float sb0 = warp_sum_f32(loc.x);
                const float sb1 = warp_sum_f32(loc.y);
                const float sb2 = warp_sum_f32(loc.z);
                const float sb3 = warp_sum_f32(loc.w);
                if (lane == 0) {
                    red_v4_nz(v.db1_bias, is_al(v.db1_bias, 15U), sb0, sb1, sb2, sb3);
                }
            }
        }
        if (do_tile) {
            const auto* b1_seat4 = reinterpret_cast<const float4*>(v.b1_seat);
            const Sz s_off = seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(lane);
            s_seat[warp][lane] = (lane < r4) ? __ldg(b1_seat4 + s_off) : f4_zero();
        }
        __syncthreads();

        if (!do_tile && !do_seat) {
            return;
        }
        for (int r4_off = 0; r4_off < r4; r4_off += 32) {
            const int col4 = r4_off + lane;
            const bool lane_ok = (col4 < r4);
            if (r4_off > 0) {
                __syncthreads();
                if (do_tile) {
                    const auto* b1_seat4 = reinterpret_cast<const float4*>(v.b1_seat);
                    const Sz s_off =
                        seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4);
                    s_seat[warp][lane] = lane_ok ? __ldg(b1_seat4 + s_off) : f4_zero();
                    __syncthreads();
                }
            }
            const auto* b1_tile4 = do_seat ? reinterpret_cast<const float4*>(v.b1_tile) : nullptr;
            auto* db1_tile4 = do_tile ? reinterpret_cast<float4*>(v.db1_tile) : nullptr;
            float4 acc0 = f4_zero(), acc1 = f4_zero(), acc2 = f4_zero(), acc3 = f4_zero();
#pragma unroll 1
            for (int t = warp; t < kTileFaces; t += kBeliefBwdWarps) {
                const float4 g = s_dl.b1[t];
                const Sz t_off = tile_base4 + static_cast<Sz>(t) * r4_sz + static_cast<Sz>(col4);
                const float4 tv =
                    (do_seat && lane_ok) ? ld_global_cs_f4(b1_tile4 + t_off) : f4_zero();
                if (do_tile && lane_ok) {
                    float4 dt = f4_scale(s_seat[0][lane], g.x);
                    dt = f4_fma_s(g.y, s_seat[1][lane], dt);
                    dt = f4_fma_s(g.z, s_seat[2][lane], dt);
                    dt = f4_fma_s(g.w, s_seat[3][lane], dt);
                    db1_tile4[t_off] = dt;
                }
                if (do_seat && lane_ok) {
                    acc0 = f4_fma_s(g.x, tv, acc0);
                    acc1 = f4_fma_s(g.y, tv, acc1);
                    acc2 = f4_fma_s(g.z, tv, acc2);
                    acc3 = f4_fma_s(g.w, tv, acc3);
                }
            }
            if (do_seat) {
                s_red[warp][0][lane] = acc0;
                s_red[warp][1][lane] = acc1;
                s_red[warp][2][lane] = acc2;
                s_red[warp][3][lane] = acc3;
                __syncthreads();
                if (lane_ok) {
                    auto* db1_seat4 = reinterpret_cast<float4*>(v.db1_seat);
                    float4 sum = f4_add(s_red[0][warp][lane], s_red[1][warp][lane]);
                    sum = f4_add(sum, s_red[2][warp][lane]);
                    sum = f4_add(sum, s_red[3][warp][lane]);
                    db1_seat4[seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4)] =
                        sum;
                }
            }
        }
        return;
    }

    const bool do_tile = (v.db2b_tile != nullptr && v.b2b_seat != nullptr);
    const bool do_seat = (v.db2b_seat != nullptr && v.b2b_tile != nullptr);
    const Sz seat_base4 = static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) * r4_sz;

    if (warp < kBeliefOpps) {
        float g0 = 0.0F;
        float g1 = 0.0F;
        if (v.db2b_logits != nullptr) {
            const Sz row_base =
                (static_cast<Sz>(b) * static_cast<Sz>(kBeliefOpps) + static_cast<Sz>(warp)) *
                static_cast<Sz>(kTileFaces);
            g0 = __ldg(v.db2b_logits + row_base + static_cast<Sz>(lane));
            if (lane < 2) {
                g1 = __ldg(v.db2b_logits + row_base + 32U + static_cast<Sz>(lane));
            }
        }
        s_dl.b2b.g[warp][lane] = g0 * inv_sqrt_r;
        if (lane < 2) {
            s_dl.b2b.g[warp][32 + lane] = g1 * inv_sqrt_r;
        }
        if (v.db2b_bias != nullptr && v.db2b_logits != nullptr) {
            const float wsum = warp_sum_f32(g0 + g1);
            if (lane == 0) {
                s_dl.b2b.wsum[warp] = wsum;
            }
        }
        if (do_tile) {
            const auto* b2b_seat4 = reinterpret_cast<const float4*>(v.b2b_seat);
            const Sz s_off = seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(lane);
            s_seat[warp][lane] = (lane < r4) ? __ldg(b2b_seat4 + s_off) : f4_zero();
        }
    }
    __syncthreads();

    if (tid == 0 && v.db2b_bias != nullptr && v.db2b_logits != nullptr) {
        const float sum_b = s_dl.b2b.wsum[0] + s_dl.b2b.wsum[1] + s_dl.b2b.wsum[2];
        atomic_add_nz(&v.db2b_bias[0], sum_b);
    }

    if (!do_tile && !do_seat) {
        return;
    }
    for (int r4_off = 0; r4_off < r4; r4_off += 32) {
        const int col4 = r4_off + lane;
        const bool lane_ok = (col4 < r4);
        if (r4_off > 0) {
            __syncthreads();
            if (do_tile) {
                if (warp < kBeliefOpps) {
                    const auto* b2b_seat4 = reinterpret_cast<const float4*>(v.b2b_seat);
                    const Sz s_off =
                        seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4);
                    s_seat[warp][lane] = lane_ok ? __ldg(b2b_seat4 + s_off) : f4_zero();
                }
                __syncthreads();
            }
        }
        const auto* b2b_tile4 = do_seat ? reinterpret_cast<const float4*>(v.b2b_tile) : nullptr;
        auto* db2b_tile4 = do_tile ? reinterpret_cast<float4*>(v.db2b_tile) : nullptr;
        float4 acc0 = f4_zero(), acc1 = f4_zero(), acc2 = f4_zero();
#pragma unroll 1
        for (int t = warp; t < kTileFaces; t += kBeliefBwdWarps) {
            const float g0 = s_dl.b2b.g[0][t];
            const float g1 = s_dl.b2b.g[1][t];
            const float g2 = s_dl.b2b.g[2][t];
            const Sz t_off = tile_base4 + static_cast<Sz>(t) * r4_sz + static_cast<Sz>(col4);
            const float4 tv = (do_seat && lane_ok) ? ld_global_cs_f4(b2b_tile4 + t_off) : f4_zero();
            if (do_tile && lane_ok) {
                float4 dt = f4_scale(s_seat[0][lane], g0);
                dt = f4_fma_s(g1, s_seat[1][lane], dt);
                dt = f4_fma_s(g2, s_seat[2][lane], dt);
                db2b_tile4[t_off] = dt;
            }
            if (do_seat && lane_ok) {
                acc0 = f4_fma_s(g0, tv, acc0);
                acc1 = f4_fma_s(g1, tv, acc1);
                acc2 = f4_fma_s(g2, tv, acc2);
            }
        }
        if (do_seat) {
            s_red[warp][0][lane] = acc0;
            s_red[warp][1][lane] = acc1;
            s_red[warp][2][lane] = acc2;
            __syncthreads();
            if (warp < kBeliefOpps && lane_ok) {
                auto* db2b_seat4 = reinterpret_cast<float4*>(v.db2b_seat);
                float4 sum = f4_add(s_red[0][warp][lane], s_red[1][warp][lane]);
                sum = f4_add(sum, s_red[2][warp][lane]);
                sum = f4_add(sum, s_red[3][warp][lane]);
                db2b_seat4[seat_base4 + static_cast<Sz>(warp) * r4_sz + static_cast<Sz>(col4)] =
                    sum;
            }
        }
    }
}

}  // namespace

bool try_launch_v71_belief_bilinear_fwd_h100(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t stream
) {
    const bool has_b1 =
        (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool has_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);
    const bool b1_ok = !has_b1 || (is_al(v.b1_tile, 15U) && is_al(v.b1_seat, 15U));
    const bool b2b_ok = !has_b2b || (is_al(v.b2b_tile, 15U) && is_al(v.b2b_seat, 15U));
    const bool ok = (cfg.batch > 0) && (cfg.rank > 0) && (cfg.rank <= kBeliefMaxRank) &&
        ((cfg.rank & 3) == 0) && (has_b1 || has_b2b) && b1_ok && b2b_ok;
    if (!ok) {
        return false;
    }
    v71_belief_bilinear_fwd_h100_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kBeliefFwdThreads,
        0U,
        stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_belief_bilinear_bwd_h100(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t stream
) {
    const bool do_b1_tile = (v.db1_tile != nullptr && v.b1_seat != nullptr);
    const bool do_b1_seat = (v.db1_seat != nullptr && v.b1_tile != nullptr);
    const bool do_b1_bias = (v.db1_bias != nullptr && v.db1_logits != nullptr);
    const bool do_b1_any = do_b1_tile || do_b1_seat || do_b1_bias;

    const bool do_b2b_tile = (v.db2b_tile != nullptr && v.b2b_seat != nullptr);
    const bool do_b2b_seat = (v.db2b_seat != nullptr && v.b2b_tile != nullptr);
    const bool do_b2b_bias = (v.db2b_bias != nullptr && v.db2b_logits != nullptr);
    const bool do_b2b_any = do_b2b_tile || do_b2b_seat || do_b2b_bias;

    const bool b1_ok = (!do_b1_tile || (is_al(v.db1_tile, 15U) && is_al(v.b1_seat, 15U))) &&
        (!do_b1_seat || (is_al(v.db1_seat, 15U) && is_al(v.b1_tile, 15U)));
    const bool b2b_ok = (!do_b2b_tile || (is_al(v.db2b_tile, 15U) && is_al(v.b2b_seat, 15U))) &&
        (!do_b2b_seat || (is_al(v.db2b_seat, 15U) && is_al(v.b2b_tile, 15U)));
    const bool ok = (cfg.batch > 0) && (cfg.rank > 0) && (cfg.rank <= kBeliefBwdMaxRank) &&
        ((cfg.rank & 3) == 0) && b1_ok && b2b_ok;
    if (!ok) {
        return false;
    }
    if (!do_b1_any && !do_b2b_any) {
        return true;
    }
    const unsigned int gy = (do_b1_any && do_b2b_any) ? 2U : 1U;
    const int head_base = do_b1_any ? 0 : 1;
    const dim3 grid(static_cast<unsigned int>(cfg.batch), gy);
    v71_belief_bilinear_bwd_h100_kernel<<<grid, kBeliefBwdThreads, 0U, stream>>>(cfg, v, head_base);
    return true;
}

}  // namespace hydra3::v71::kernels
