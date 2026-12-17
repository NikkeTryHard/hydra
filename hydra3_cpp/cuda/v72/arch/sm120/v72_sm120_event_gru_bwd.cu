#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/sm120_opt.hpp"
#include "v72/arch/sm120/detail/sm120_event_gru_common.cuh"
#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::sm120 {
namespace {

using namespace hydra3::v72::detail;
using namespace egru_detail;

// Persistent single-launch BF16-MMA Event-GRU Backward Recurrence + Prescan + Bias Accum.
// Replaces prescan + 2 memsets + up to 143 BPTT loop launches with 1 zero-spill kernel!
__global__ void __launch_bounds__(kRecThreads, 1) v72_event_gru_rec_bwd_sm120_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws
) {
    alignas(16)
        __shared__ U32 s_dph_bf2[16][k3 / 2 + 2];  // 12.4 KB (d_pre_h[16, 384] packed as bf16x2)
    alignas(16) __shared__ float s_dh_add[16][kDim + 4];  // 8.4 KB (d_pre_h @ W_h^T output)
    __shared__ std::int32_t s_cnt[16][40];  // 2.56 KB
    __shared__ std::int32_t s_last[16][40];  // 2.56 KB
    alignas(16) __shared__ float s_bhn[kDim];
    __shared__ int s_len[16];
    __shared__ int s_max_t;

    const int b0 = static_cast<int>(blockIdx.x) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3

    if (tid < kDim) {
        s_bhn[tid] = w.gru_bh[2 * kDim + tid];
    }
    for (int tok = lane; tok < kToks; tok += 32) {
        s_cnt[warp][tok] = 0;
        s_last[warp][tok] = -1;
    }
    const int b_me = b0 + warp;
    const bool valid_b = (b_me < cfg.batch);
    int my_len = 0;
    if (valid_b) {
        const int lr = (g.event_lens != nullptr) ? g.event_lens[b_me] : cfg.max_len;
        my_len = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    if (lane == 0) {
        s_len[warp] = my_len;
    }
    __syncthreads();

    // Fused prescan (1 lane per batch item; max 72 steps -> ~1 us, 0 DRAM cnt/last traffic!)
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    if (lane == 0 && valid_b) {
        const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
        for (int t = 0; t < my_len; ++t) {
            int rs = 0;
            int kd = 0;
            int t37 = 37;
            int pr = 0;
            int tbi = 0;
            int cg = 0;
            unpack_event(g.events_u32[ev_base + static_cast<Sz>(t)], rs, kd, t37, pr, tbi, cg);
            if (kd == 0) {
                continue;
            }
            const int face = tile37_to_face(static_cast<U32>(t37));
            if (face >= 0) {
                s_cnt[warp][face] += 1;
                s_last[warp][face] = t;
            }
            if (kd <= 8) {
                s_cnt[warp][34 + rs] += 1;
                s_last[warp][34 + rs] = t;
            }
            s_cnt[warp][38] += 1;
            s_last[warp][38] = t;
        }
    }
    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (s_len[i] > mt) {
                mt = s_len[i];
            }
        }
        s_max_t = mt;
    }

    // Zero tail d_pre_x & d_pre_h for t in [my_len .. cfg.max_len - 1]
    const int d4 = lane * 4;
    const Sz b_sz = static_cast<Sz>(cfg.batch);
    if (valid_b) {
        const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int t = my_len; t < cfg.max_len; ++t) {
            const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me)) * k3;
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + d4) = z4;
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + kDim + d4) = z4;
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + 2 * kDim + d4) = z4;
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + d4) = z4;
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + kDim + d4) = z4;
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + 2 * kDim + d4) = z4;
        }
    }
    __syncthreads();

    const int max_t = s_max_t;
    if (max_t <= 0) {
        if (valid_b) {
            float* ba = ws.bias_acc + static_cast<Sz>(b_me) * 4U * kDim;
            const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            *reinterpret_cast<float4*>(ba + d4) = z4;
            *reinterpret_cast<float4*>(ba + kDim + d4) = z4;
            *reinterpret_cast<float4*>(ba + 2 * kDim + d4) = z4;
            *reinterpret_cast<float4*>(ba + 3 * kDim + d4) = z4;
        }
        return;
    }

    // Load W_h^T[384, 128] = W_h[n, k]: warp owns 1 N-tile (8 rows n = warp*8 + gid), 24 K-steps!
    // Contiguous along k in W_h -> 100% coalesced L2/DRAM reads into 48 regs/thread!
    U32 wt_reg[24][2];
    const int n_row = warp * 8 + gid;
    const float* wh_row = w.gru_wh + static_cast<Sz>(n_row) * k3;
#pragma unroll
    for (int ks = 0; ks < 24; ++ks) {
        const int k0 = ks * 16 + tig * 2;
        const float2 p0 = *reinterpret_cast<const float2*>(wh_row + k0);
        const float2 p1 = *reinterpret_cast<const float2*>(wh_row + k0 + 8);
        wt_reg[ks][0] = pack_bf16x2_sm120(p0.x, p0.y);
        wt_reg[ks][1] = pack_bf16x2_sm120(p1.x, p1.y);
    }

    const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
    const float* dout_b =
        valid_b ? (g.d_out_tokens_2d + static_cast<Sz>(b_me) * kToks * 2U * kDim + d4) : nullptr;
    const float4 bhn4 = *reinterpret_cast<const float4*>(&s_bhn[d4]);
    const float bhn[4] = {bhn4.x, bhn4.y, bhn4.z, bhn4.w};

    // Preload constant global token 38 mean-grad once into registers (-33% DRAM reads in BPTT!)
    float4 dm38_scaled = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const int last38 = valid_b ? s_last[warp][38] : -1;
    if (valid_b && s_cnt[warp][38] > 0) {
        const float inv_c38 = 1.0F / static_cast<float>(s_cnt[warp][38]);
        const float4 dm38 = *reinterpret_cast<const float4*>(dout_b + 38 * 2 * kDim);
        dm38_scaled =
            make_float4(dm38.x * inv_c38, dm38.y * inv_c38, dm38.z * inv_c38, dm38.w * inv_c38);
    }

    float dh_cur[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float ba_r[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float ba_z[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float ba_n[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float ba_nh[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    for (int t = max_t - 1; t >= 0; --t) {
        const bool active = valid_b && (t < my_len);
        if (active) {
            const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me);
            const Sz tb3 = tb * k3;

            int rs = 0;
            int kd = 0;
            int t37 = 37;
            int pr = 0;
            int tbi = 0;
            int cg = 0;
            unpack_event(
                __ldg(g.events_u32 + ev_base + static_cast<Sz>(t)),
                rs,
                kd,
                t37,
                pr,
                tbi,
                cg
            );
            if (kd != 0) {
                auto add_tok_grad = [&](int tok) {
                    const float inv_c = 1.0F / static_cast<float>(s_cnt[warp][tok]);
                    const float4 dm = *reinterpret_cast<const float4*>(dout_b + tok * 2 * kDim);
                    dh_cur[0] += dm.x * inv_c;
                    dh_cur[1] += dm.y * inv_c;
                    dh_cur[2] += dm.z * inv_c;
                    dh_cur[3] += dm.w * inv_c;
                    if (s_last[warp][tok] == t) {
                        const float4 dl =
                            *reinterpret_cast<const float4*>(dout_b + tok * 2 * kDim + kDim);
                        dh_cur[0] += dl.x;
                        dh_cur[1] += dl.y;
                        dh_cur[2] += dl.z;
                        dh_cur[3] += dl.w;
                    }
                };
                const int face = tile37_to_face(static_cast<U32>(t37));
                if (face >= 0) {
                    add_tok_grad(face);
                }
                if (kd <= 8) {
                    add_tok_grad(34 + rs);
                }
                dh_cur[0] += dm38_scaled.x;
                dh_cur[1] += dm38_scaled.y;
                dh_cur[2] += dm38_scaled.z;
                dh_cur[3] += dm38_scaled.w;
                if (last38 == t) {
                    const float4 dl38 =
                        *reinterpret_cast<const float4*>(dout_b + 38 * 2 * kDim + kDim);
                    dh_cur[0] += dl38.x;
                    dh_cur[1] += dl38.y;
                    dh_cur[2] += dl38.z;
                    dh_cur[3] += dl38.w;
                }
            }

            const float4 rv4 = *reinterpret_cast<const float4*>(g.cache_gates + tb3 + d4);
            const float4 zv4 = *reinterpret_cast<const float4*>(g.cache_gates + tb3 + kDim + d4);
            const float4 nv4 =
                *reinterpret_cast<const float4*>(g.cache_gates + tb3 + 2 * kDim + d4);
            float4 hp4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            float4 nh4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (t > 0) {
                const Sz tb_prev = static_cast<Sz>(t - 1) * b_sz + static_cast<Sz>(b_me);
                hp4 = *reinterpret_cast<const float4*>(g.cache_h + tb_prev * kDim + d4);
                nh4 = *reinterpret_cast<const float4*>(ws.nh_or_dc2 + tb * kDim + d4);
            }

            const float rv[4] = {rv4.x, rv4.y, rv4.z, rv4.w};
            const float zv[4] = {zv4.x, zv4.y, zv4.z, zv4.w};
            const float nv[4] = {nv4.x, nv4.y, nv4.z, nv4.w};
            const float hp[4] = {hp4.x, hp4.y, hp4.z, hp4.w};
            const float nh[4] = {nh4.x, nh4.y, nh4.z, nh4.w};
            float dpr[4];
            float dpz[4];
            float dpn[4];
            float dpnh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float dh = dh_cur[i];
                const float dn = dh * (1.0F - zv[i]);
                const float dz = dh * (hp[i] - nv[i]);
                dpn[i] = dn * (1.0F - nv[i] * nv[i]);
                const float dr = dpn[i] * (bhn[i] + nh[i]);
                dpr[i] = dr * rv[i] * (1.0F - rv[i]);
                dpz[i] = dz * zv[i] * (1.0F - zv[i]);
                dpnh[i] = dpn[i] * rv[i];
                dh_cur[i] = dh * zv[i];
                ba_r[i] += dpr[i];
                ba_z[i] += dpz[i];
                ba_n[i] += dpn[i];
                ba_nh[i] += dpnh[i];
            }

            *reinterpret_cast<float4*>(ws.x_gates + tb3 + d4) =
                make_float4(dpr[0], dpr[1], dpr[2], dpr[3]);
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + kDim + d4) =
                make_float4(dpz[0], dpz[1], dpz[2], dpz[3]);
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + 2 * kDim + d4) =
                make_float4(dpn[0], dpn[1], dpn[2], dpn[3]);
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + d4) =
                make_float4(dpr[0], dpr[1], dpr[2], dpr[3]);
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + kDim + d4) =
                make_float4(dpz[0], dpz[1], dpz[2], dpz[3]);
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + 2 * kDim + d4) =
                make_float4(dpnh[0], dpnh[1], dpnh[2], dpnh[3]);

            s_dph_bf2[warp][lane * 2] = pack_bf16x2_sm120(dpr[0], dpr[1]);
            s_dph_bf2[warp][lane * 2 + 1] = pack_bf16x2_sm120(dpr[2], dpr[3]);
            s_dph_bf2[warp][64 + lane * 2] = pack_bf16x2_sm120(dpz[0], dpz[1]);
            s_dph_bf2[warp][64 + lane * 2 + 1] = pack_bf16x2_sm120(dpz[2], dpz[3]);
            s_dph_bf2[warp][128 + lane * 2] = pack_bf16x2_sm120(dpnh[0], dpnh[1]);
            s_dph_bf2[warp][128 + lane * 2 + 1] = pack_bf16x2_sm120(dpnh[2], dpnh[3]);
        } else {
            s_dph_bf2[warp][lane * 2] = 0U;
            s_dph_bf2[warp][lane * 2 + 1] = 0U;
            s_dph_bf2[warp][64 + lane * 2] = 0U;
            s_dph_bf2[warp][64 + lane * 2 + 1] = 0U;
            s_dph_bf2[warp][128 + lane * 2] = 0U;
            s_dph_bf2[warp][128 + lane * 2 + 1] = 0U;
        }

        if (t > 0) {
            __syncthreads();
            float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < 24; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 a0 = s_dph_bf2[gid][k2];
                const U32 a1 = s_dph_bf2[gid + 8][k2];
                const U32 a2 = s_dph_bf2[gid][k2 + 4];
                const U32 a3 = s_dph_bf2[gid + 8][k2 + 4];
                mma_m16n8k16_bf16_sm120(
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    wt_reg[ks][0],
                    wt_reg[ks][1]
                );
            }
            const int c_col = warp * 8 + tig * 2;
            s_dh_add[gid][c_col] = c[0];
            s_dh_add[gid][c_col + 1] = c[1];
            s_dh_add[gid + 8][c_col] = c[2];
            s_dh_add[gid + 8][c_col + 1] = c[3];
            __syncthreads();
            if (active) {
                const float4 da = *reinterpret_cast<const float4*>(&s_dh_add[warp][d4]);
                dh_cur[0] += da.x;
                dh_cur[1] += da.y;
                dh_cur[2] += da.z;
                dh_cur[3] += da.w;
            }
        }
    }

    if (valid_b) {
        float* ba = ws.bias_acc + static_cast<Sz>(b_me) * 4U * kDim;
        *reinterpret_cast<float4*>(ba + d4) = make_float4(ba_r[0], ba_r[1], ba_r[2], ba_r[3]);
        *reinterpret_cast<float4*>(ba + kDim + d4) =
            make_float4(ba_z[0], ba_z[1], ba_z[2], ba_z[3]);
        *reinterpret_cast<float4*>(ba + 2 * kDim + d4) =
            make_float4(ba_n[0], ba_n[1], ba_n[2], ba_n[3]);
        *reinterpret_cast<float4*>(ba + 3 * kDim + d4) =
            make_float4(ba_nh[0], ba_nh[1], ba_nh[2], ba_nh[3]);
    }
}

__global__ void __launch_bounds__(256, 4) v72_event_bias_reduce_bwd_sm120_kernel(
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

__global__ void __launch_bounds__(kDim, 4) v72_event_conv_bwd_sm120_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const float* __restrict__ d_c2_act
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
        const float dc2 = d_c2_act[td];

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

void launch_v72_event_gru_bwd_sm120(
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
        throw std::invalid_argument("event_gru_bwd_sm120 requires dim=128, conv_k=5, max_len<=72");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_sm120_stream");

    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const Sz bd = static_cast<Sz>(cfg.batch) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;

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
                w.gru_wh + 2 * kDim,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_zero,
                ws.nh_or_dc2 + bd,
                CUDA_R_32F,
                kDim,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_sm120_nh"
        );
    }

    const unsigned int rec_blocks = static_cast<unsigned int>((cfg.batch + 15) / 16);
    v72_event_gru_rec_bwd_sm120_kernel<<<rec_blocks, kRecThreads, 0U, stream>>>(cfg, w, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_bwd_sm120");

    v72_event_bias_reduce_bwd_sm120_kernel<<<
        static_cast<unsigned int>(4 * kDim),
        256U,
        0U,
        stream>>>(cfg, ws.bias_acc, v.d_gru_bx, v.d_gru_bh);
    check_cuda(cudaGetLastError(), "v72_event_bias_reduce_bwd_sm120");

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_sm120_dwx"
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
                ws.d_pre_h + static_cast<Sz>(cfg.batch) * k3,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_sm120_dwh"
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
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            &beta_zero,
            ws.nh_or_dc2,
            CUDA_R_32F,
            kDim,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_sm120_dc2"
    );

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_bwd_sm120_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws.nh_or_dc2);
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd_sm120");
}

}  // namespace hydra3::v72::sm120
