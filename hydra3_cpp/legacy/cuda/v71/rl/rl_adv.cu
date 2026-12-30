#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/rl.hpp"

namespace hydra3::v71::kernels {

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using sz = std::size_t;
using AdvCfg = V71RlAdvConfig;
using AdvVw = V71RlAdvViews;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kAdvThreads = 256, kCrnThreads = 128, kCrnWarps = kCrnThreads / 32;
constexpr int kCrnMaxGroup = 32, kDrWarps = kAdvThreads / 32;
constexpr unsigned int kMaxReduceCtas = 128U;

struct F4 {
    float v0, v1, v2, v3;
};

struct CrnCtx {
    AdvCfg cfg{};
    AdvVw v{};
    int base = 0, seat = 0, g_size = 0, tid = 0;
};

struct CrnSmem {
    float s_sum[kCrnKeyRounds][kCrnMaxGroup];
    int s_cnt[kCrnKeyRounds][kCrnMaxGroup];
    float s_loo[kCrnKeyRounds][kCrnMaxGroup];
    float s_zstats[kCrnWarps][5];
    int s_h_active[kCrnKeyHonba];
    float s_alpha, s_num, s_den;
    int s_block_is_lg;
};

__device__ __forceinline__ float wsum(float x) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        x += __shfl_xor_sync(kFullMask, x, s);
    }
    return x;
}

__device__ __forceinline__ void put_opt(float* p, i32 d, float x) {
    if (p != nullptr) {
        p[d] = x;
    }
}

inline void zero_opt(float* p, sz n, cudaStream_t stream) {
    if (p != nullptr && n > 0U) {
        (void)cudaMemsetAsync(p, 0, n * sizeof(float), stream);
    }
}

__device__ __forceinline__ float utility_f4(F4 p, float lam, bool centered) {
    if (!centered) {
        return 90.0F * p.v0 + 45.0F * p.v1 - 15.0F * lam * p.v3;
    }
    const float sig = fmaxf(sqrtf((lam * lam + 6.0F * lam + 33.0F) * (1.0F / 192.0F)), 1.0e-6F);
    const float wb = (9.0F - lam) * (1.0F / 24.0F);
    return ((1.0F - wb) * p.v0 + (0.5F - wb) * p.v1 - wb * p.v2 + (-lam / 6.0F - wb) * p.v3) / sig;
}

__device__ __forceinline__ float eff_lambda(const AdvCfg& cfg, const AdvVw& v, i32 d) {
    const bool lg = (v.step_flags != nullptr) && ((v.step_flags[d] & kStepFlagIsLeague) != 0U);
    return (cfg.ppo_lambda_lg > 0.0F && lg) ? cfg.ppo_lambda_lg : cfg.ppo_lambda;
}

__device__ __forceinline__ int clamp_u8(const u8* p, i32 d, int cap) {
    const int x = (p != nullptr) ? static_cast<int>(p[d]) : 0;
    return (x < cap) ? x : (cap - 1);
}

__device__ __forceinline__ int crn_key(const AdvVw& v, i32 d) {
    return clamp_u8(v.round_id, d, kCrnKeyRounds) * kCrnKeyHonba +
        clamp_u8(v.honba_id, d, kCrnKeyHonba);
}

__device__ __forceinline__ sz z_slot(int traj, int key) {
    return static_cast<sz>(traj) * static_cast<sz>(kCrnKeyCount) + static_cast<sz>(key);
}

__device__ __forceinline__ bool is_active_dec(const AdvVw& v, i32 d) {
    return (v.legal_count[d] > 1U) &&
        (v.actor_weight_out == nullptr || v.actor_weight_out[d] > 0.0F);
}

__device__ __forceinline__ F4 load_f4(const float* p, i32 d) {
    const sz o = static_cast<sz>(d) * 4U;
    return {p[o], p[o + 1U], p[o + 2U], p[o + 3U]};
}

__device__ __forceinline__ bool load_valid_p4(const float* base, i32 d, F4& out) {
    if (base == nullptr) {
        return false;
    }
    const F4 p = load_f4(base, d);
    if (isfinite(p.v0) && isfinite(p.v1) && isfinite(p.v2) && isfinite(p.v3) &&
        (p.v0 + p.v1 + p.v2 + p.v3) > 0.5F) {
        out = p;
        return true;
    }
    return false;
}

__device__ __forceinline__ F4 load_p_ema(const AdvVw& v, i32 d, F4 qk) {
    if (v.old_value4_logits != nullptr && v.kyoku_start_p4 != nullptr) {
        const F4 dz = load_f4(v.old_value4_logits, d);
        const float z0 = logf(fmaxf(qk.v0, 0.0F) + 1.0e-5F) + dz.v0;
        const float z1 = logf(fmaxf(qk.v1, 0.0F) + 1.0e-5F) + dz.v1;
        const float z2 = logf(fmaxf(qk.v2, 0.0F) + 1.0e-5F) + dz.v2;
        const float z3 = logf(fmaxf(qk.v3, 0.0F) + 1.0e-5F) + dz.v3;
        const float m = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - m), e1 = expf(z1 - m), e2 = expf(z2 - m), e3 = expf(z3 - m);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        return {e0 * inv, e1 * inv, e2 * inv, e3 * inv};
    }
    return (v.old_value4 != nullptr) ? load_f4(v.old_value4, d) : F4{0.25F, 0.25F, 0.25F, 0.25F};
}

__device__ __forceinline__ float style_shaping_step(const AdvCfg& cfg, const AdvVw& v, i32 d) {
    int ck = -1;
    if (v.offsets != nullptr && v.desc_i8 != nullptr && v.chosen_idx != nullptr) {
        const u32 lc = v.legal_count[d];
        const u32 ch = v.chosen_idx[d];
        if (lc > 0U && ch < lc) {
            const sz row = static_cast<sz>(v.offsets[d]) + static_cast<sz>(ch);
            ck = static_cast<int>(v.desc_i8[row * 16U + 1U]);
        }
    }
    const u8 fl = (v.step_flags != nullptr) ? v.step_flags[d] : u8{0U};
    const bool is_call = (ck == 4 || ck == 5 || ck == 6);  // Chi / Pon / Daiminkan
    const bool is_riichi = (ck == 3);  // RiichiDiscard (strictly chosen action)
    const bool opp_r = is_call && ((fl & kStepFlagOppRiichi) != 0U);
    const bool dealt_in = ((fl & kStepFlagDealtIn) != 0U);
    const float raw = (is_call ? cfg.style_call_bonus : 0.0F) +
        (is_riichi ? cfg.style_riichi_bonus : 0.0F) +
        (opp_r ? cfg.style_opp_riichi_call_penalty : 0.0F) +
        (dealt_in ? cfg.style_deal_in_penalty : 0.0F);
    const float bnd = fmaxf(cfg.style_clip_abs, 0.0F);
    return isfinite(raw) ? fminf(fmaxf(raw, -bnd), bnd) : 0.0F;
}

__device__ __forceinline__ float select_beta(const std::array<float, 4>& b, int m) {
    return (m >= 3) ? b[3] : ((m == 2) ? b[2] : ((m == 1) ? b[1] : 0.0F));
}

__device__ __forceinline__ void emit_cov3(float* dst, float c, float z2, float n, int tid) {
    c = wsum(c);
    z2 = wsum(z2);
    n = wsum(n);
    if (tid == 0 && n > 0.0F) {
        atomicAdd(dst, c);
        atomicAdd(dst + 1, z2);
        atomicAdd(dst + 2, n);
    }
}

__device__ __forceinline__ void crn_tile_loo(const CrnCtx& c, int h_tgt, bool accum, CrnSmem& sm) {
    for (int i = c.tid; i < kCrnKeyRounds * kCrnMaxGroup; i += kCrnThreads) {
        const int r = i >> 5, m = i & 31;
        sm.s_sum[r][m] = 0.0F;
        sm.s_cnt[r][m] = 0;
        sm.s_loo[r][m] = 0.0F;
    }
    __syncthreads();
    if (c.tid < c.g_size) {
        i32 d = c.v.traj_head[(c.base + c.tid) * 4 + c.seat];
        for (int s = 0; d >= 0 && d < c.cfg.num_decs && s < c.cfg.num_decs; ++s) {
            if (is_active_dec(c.v, d) && clamp_u8(c.v.honba_id, d, kCrnKeyHonba) == h_tgt) {
                const int r = clamp_u8(c.v.round_id, d, kCrnKeyRounds);
                sm.s_sum[r][c.tid] += c.v.adv_out[d];
                sm.s_cnt[r][c.tid] += 1;
            }
            d = c.v.prev_dec[d];
        }
    }
    __syncthreads();
    if (c.tid < 32) {
        float ln = 0.0F, ld = 0.0F;
        int n_act = 0;
        if (c.tid < kCrnKeyRounds) {
            const int r = c.tid;
            float tot = 0.0F;
            for (int m = 0; m < c.g_size; ++m) {
                if (sm.s_cnt[r][m] > 0) {
                    const float bar = sm.s_sum[r][m] / static_cast<float>(sm.s_cnt[r][m]);
                    sm.s_sum[r][m] = bar;
                    tot += bar;
                    ++n_act;
                }
            }
            if (n_act >= 2) {
                const float inv = 1.0F / static_cast<float>(n_act - 1);
                for (int m = 0; m < c.g_size; ++m) {
                    if (sm.s_cnt[r][m] > 0) {
                        const float bar = sm.s_sum[r][m], mu = (tot - bar) * inv;
                        sm.s_loo[r][m] = mu;
                        ln += bar * mu;
                        ld += mu * mu;
                    }
                }
            }
        }
        if (accum) {
            const float num = wsum(ln), den = wsum(ld);
            const int pair = (__ballot_sync(kFullMask, n_act >= 2) != 0U) ? 1 : 0;
            if (c.tid == 0) {
                sm.s_num += num;
                sm.s_den += den;
                sm.s_h_active[h_tgt] = pair;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void crn_ema_mode_run(const CrnCtx& c, CrnSmem& sm) {
    if (c.tid == 0) {
        sm.s_block_is_lg = 0;
    }
    __syncthreads();
    if (c.tid < c.g_size * 4) {
        const i32 hd = c.v.traj_head[(c.base + (c.tid >> 2)) * 4 + (c.tid & 3)];
        if (hd >= 0 && hd < c.cfg.num_decs && c.v.step_flags != nullptr &&
            (c.v.step_flags[hd] & kStepFlagIsLeague) != 0U) {
            atomicOr(&sm.s_block_is_lg, 1);
        }
    }
    __syncthreads();

    if (c.v.crn_stats_out != nullptr) {
        const int ch = (sm.s_block_is_lg != 0) ? 8 : 0;
        float tz = 0.0F, tz2 = 0.0F;
        int nv = 0;
        for (int m = 0; m < c.g_size; ++m) {
            const int tr = (c.base + m) * 4 + c.seat;
            if (sm.s_block_is_lg != 0 && c.v.traj_head[tr] >= 0) {
                continue;
            }
            const float zm = c.v.crn_kyoku_z[z_slot(tr, c.tid)];
            if (isfinite(zm)) {
                tz += zm;
                tz2 += zm * zm;
                ++nv;
            }
        }
        const float l0 = wsum(tz), l1 = wsum(static_cast<float>(nv)), l2 = wsum(tz2);
        const float l3 = wsum((nv >= 2) ? (tz * tz - tz2) : 0.0F);
        const float l4 = wsum((nv >= 2) ? static_cast<float>(nv * (nv - 1)) : 0.0F);
        const int warp = c.tid >> 5, lane = c.tid & 31;
        if (lane == 0) {
            sm.s_zstats[warp][0] = l0;
            sm.s_zstats[warp][1] = l1;
            sm.s_zstats[warp][2] = l2;
            sm.s_zstats[warp][3] = l3;
            sm.s_zstats[warp][4] = l4;
        }
        __syncthreads();
        if (warp == 0 && lane < 5) {
            float tot = 0.0F;
#pragma unroll
            for (int w = 0; w < kCrnWarps; ++w) {
                tot += sm.s_zstats[w][lane];
            }
            if (tot != 0.0F) {
                atomicAdd(&c.v.crn_stats_out[ch + lane], tot);
            }
        }
    }

    float sc = 0.0F, sz2 = 0.0F, sn = 0.0F, lc = 0.0F, lz2 = 0.0F, ln = 0.0F;
    if (c.tid < c.g_size) {
        i32 d = c.v.traj_head[(c.base + c.tid) * 4 + c.seat];
        int c_key = -1, c_moth = 0;
        float c_zloo = 0.0F;
        for (int s = 0; d >= 0 && d < c.cfg.num_decs && s < c.cfg.num_decs; ++s) {
            if (is_active_dec(c.v, d)) {
                const int key = crn_key(c.v, d);
                if (key != c_key) {
                    c_key = key;
                    int cnt = 0;
                    float sum = 0.0F;
                    for (int j = 0; j < c.g_size; ++j) {
                        if (j != c.tid) {
                            const float zj =
                                c.v.crn_kyoku_z[z_slot((c.base + j) * 4 + c.seat, key)];
                            if (isfinite(zj)) {
                                sum += zj;
                                ++cnt;
                            }
                        }
                    }
                    c_moth = cnt;
                    c_zloo = (cnt > 0) ? (sum / static_cast<float>(cnt)) : 0.0F;
                }
                const float a_pre = c.v.adv_out[d];
                if (c_moth >= 1 && isfinite(a_pre)) {
                    const bool lg = (c.v.step_flags != nullptr) &&
                        ((c.v.step_flags[d] & kStepFlagIsLeague) != 0U);
                    const float beta = lg ? select_beta(c.cfg.crn_beta_lg, c_moth)
                                          : select_beta(c.cfg.crn_beta_sp, c_moth);
                    const float zc = c_zloo - (lg ? c.cfg.crn_mu_lg : c.cfg.crn_mu_sp);
                    (lg ? lc : sc) += a_pre * zc;
                    (lg ? lz2 : sz2) += zc * zc;
                    (lg ? ln : sn) += 1.0F;
                    if (beta > 0.0F) {
                        c.v.adv_out[d] = a_pre - beta * zc;
                    }
                }
            }
            d = c.v.prev_dec[d];
        }
    }

    if (c.tid < 32 && c.v.crn_stats_out != nullptr) {
        emit_cov3(&c.v.crn_stats_out[5], sc, sz2, sn, c.tid);
        emit_cov3(&c.v.crn_stats_out[13], lc, lz2, ln, c.tid);
    }
}

__global__ void __launch_bounds__(kAdvThreads, 4) v71_semi_mdp_gae_grp_kernel(AdvCfg cfg, AdvVw v) {
    const int tid = static_cast<int>(blockIdx.x) * kAdvThreads + static_cast<int>(threadIdx.x);
    if (tid >= cfg.num_games * 4) {
        return;
    }
    i32 d = v.traj_head[tid];
    if (d < 0 || d >= cfg.num_decs) {
        return;
    }

    const u8 rk = v.ranks4[tid];
    const int r = (rk >= 1U && rk <= 4U) ? static_cast<int>(rk - 1U) : 3;
    const F4 g{
        (r == 0) ? 1.0F : 0.0F,
        (r == 1) ? 1.0F : 0.0F,
        (r == 2) ? 1.0F : 0.0F,
        (r == 3) ? 1.0F : 0.0F
    };
    const bool ctr = cfg.use_sigma_sp_centered;
    const float blend = fminf(fmaxf(cfg.grp_blend, 0.0F), 1.0F), inv_b = 1.0F - blend;
    const float gae_disc = cfg.gamma * cfg.gae_lambda;

    F4 kt0{};
    const bool vgrp0 = (blend > 0.0F) && load_valid_p4(v.kyoku_term_p4, d, kt0);
    F4 t = vgrp0 ? F4{inv_b * g.v0 + blend * kt0.v0,
                      inv_b * g.v1 + blend * kt0.v1,
                      inv_b * g.v2 + blend * kt0.v2,
                      inv_b * g.v3 + blend * kt0.v3}
                 : g;
    const bool has_style = (cfg.style_clip_abs > 0.0F) &&
        (cfg.style_call_bonus != 0.0F || cfg.style_riichi_bonus != 0.0F ||
         cfg.style_opp_riichi_call_penalty != 0.0F || cfg.style_deal_in_penalty != 0.0F);
    float v_next = cfg.form_b_delta ? 0.0F : utility_f4(t, eff_lambda(cfg, v, d), ctr);
    float gae = 0.0F, style_gae = 0.0F, kyoku_r = cfg.form_b_delta ? 0.0F : v_next;
    float earliest_dv = 0.0F;
    bool has_next = false, next_rstart = false;
    int next_key = -1, cur_key_crn = crn_key(v, d);

    for (int s = 0; d >= 0 && d < cfg.num_decs && s < cfg.num_decs; ++s) {
        const int cr = (v.round_id != nullptr) ? static_cast<int>(v.round_id[d]) : 0;
        const int cur_key =
            (v.honba_id != nullptr) ? ((cr << 8) | static_cast<int>(v.honba_id[d])) : cr;
        const float lam = eff_lambda(cfg, v, d);
        if (next_key >= 0 && (cur_key != next_key || next_rstart)) {
            if (v.crn_kyoku_z != nullptr && has_next) {
                v.crn_kyoku_z[z_slot(tid, cur_key_crn)] = kyoku_r - earliest_dv;
            }
            cur_key_crn = crn_key(v, d);
            F4 kt{};
            const bool vgrp = (blend > 0.0F) && load_valid_p4(v.kyoku_term_p4, d, kt);
            t = vgrp ? F4{inv_b * g.v0 + blend * kt.v0,
                          inv_b * g.v1 + blend * kt.v1,
                          inv_b * g.v2 + blend * kt.v2,
                          inv_b * g.v3 + blend * kt.v3}
                     : g;
            if (cfg.form_b_delta) {
                v_next = gae = style_gae = kyoku_r = 0.0F;
            } else {
                const float u_t = utility_f4(t, lam, ctr);
                if (vgrp) {
                    gae = 0.0F;
                    v_next = u_t;
                }
                style_gae = 0.0F;
                kyoku_r = u_t;
            }
            earliest_dv = 0.0F;
            has_next = false;
        }

        if (v.ret_v4_out != nullptr) {
            const sz rb = static_cast<sz>(d) * 4U;
            v.ret_v4_out[rb] = t.v0;
            v.ret_v4_out[rb + 1U] = t.v1;
            v.ret_v4_out[rb + 2U] = t.v2;
            v.ret_v4_out[rb + 3U] = t.v3;
        }

        if (has_style) {
            style_gae = style_shaping_step(cfg, v, d) + gae_disc * style_gae;
        }

        if (v.legal_count[d] <= 1U) {
            v.adv_out[d] = 0.0F;
            put_opt(v.actor_weight_out, d, 0.0F);
            put_opt(v.critic_weight_out, d, cfg.form_b_delta ? 0.0F : 1.0F);
        } else {
            float cur_v = 0.0F;
            if (cfg.form_b_delta) {
                F4 qk{0.25F, 0.25F, 0.25F, 0.25F};
                (void)load_valid_p4(v.kyoku_start_p4, d, qk);
                const float u_qk = utility_f4(qk, lam, ctr);
                cur_v = utility_f4(load_p_ema(v, d, qk), lam, ctr) - u_qk;
                if (!has_next) {
                    kyoku_r = utility_f4(t, lam, ctr) - u_qk;
                    gae = kyoku_r - cur_v;
                } else {
                    gae = (cfg.gamma * v_next - cur_v) + gae_disc * gae;
                }
            } else {
                cur_v = (v.old_value4 != nullptr) ? utility_f4(load_f4(v.old_value4, d), lam, ctr)
                                                  : 0.0F;
                gae = (cfg.gamma * v_next - cur_v) + gae_disc * gae;
            }
            v.adv_out[d] = has_style ? (gae + style_gae) : gae;
            put_opt(v.actor_weight_out, d, 1.0F);
            put_opt(v.critic_weight_out, d, 1.0F);
            v_next = cur_v;
            earliest_dv = cur_v;
            has_next = true;
        }

        next_key = cur_key;
        next_rstart = (v.step_flags != nullptr) && ((v.step_flags[d] & kStepFlagRoundStart) != 0U);
        d = v.prev_dec[d];
    }
    if (v.crn_kyoku_z != nullptr && has_next) {
        v.crn_kyoku_z[z_slot(tid, cur_key_crn)] = kyoku_r - earliest_dv;
    }
}

__global__ void __launch_bounds__(kCrnThreads, 4) v71_kyoku_crn_loo_shrink_kernel(
    AdvCfg cfg,
    AdvVw v
) {
    __shared__ CrnSmem sm;
    const int g_step = (cfg.crn_group < kCrnMaxGroup) ? cfg.crn_group : kCrnMaxGroup;
    const int bid = static_cast<int>(blockIdx.x), base = (bid >> 2) * g_step, seat = bid & 3;
    const int rem = cfg.num_games - base, g_size = (rem < g_step) ? rem : g_step;
    if (g_size < 2) {
        return;
    }
    const CrnCtx c{cfg, v, base, seat, g_size, static_cast<int>(threadIdx.x)};
    if (cfg.crn_use_ema_beta && v.crn_kyoku_z != nullptr) {
        crn_ema_mode_run(c, sm);
        return;
    }

    const int h_max = (v.honba_id != nullptr) ? kCrnKeyHonba : 1;
    if (c.tid == 0) {
        sm.s_num = sm.s_den = sm.s_alpha = 0.0F;
    }
    if (c.tid < kCrnKeyHonba) {
        sm.s_h_active[c.tid] = 0;
    }
    __syncthreads();

    for (int h = 0; h < h_max; ++h) {
        crn_tile_loo(c, h, true, sm);
    }
    if (c.tid == 0) {
        sm.s_alpha = (sm.s_den > 1.0e-8F) ? fminf(fmaxf(sm.s_num / sm.s_den, 0.0F), 1.0F) : 0.0F;
    }
    __syncthreads();
    const float alpha = sm.s_alpha;
    if (alpha <= 0.0F) {
        return;
    }

    for (int h = 0; h < h_max; ++h) {
        if (sm.s_h_active[h] == 0) {
            continue;
        }
        if (h_max > 1) {
            crn_tile_loo(c, h, false, sm);
        }
        if (c.tid < g_size) {
            i32 d = v.traj_head[(base + c.tid) * 4 + seat];
            for (int s = 0; d >= 0 && d < cfg.num_decs && s < cfg.num_decs; ++s) {
                if (is_active_dec(v, d) && clamp_u8(v.honba_id, d, kCrnKeyHonba) == h) {
                    v.adv_out[d] -= alpha * sm.s_loo[clamp_u8(v.round_id, d, kCrnKeyRounds)][c.tid];
                }
                d = v.prev_dec[d];
            }
        }
        if (h_max > 1) {
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(
    kAdvThreads,
    4
) v71_dr_grpo_reduce_kernel(AdvCfg cfg, AdvVw v, bool fallback) {
    __shared__ int s_run;
    __shared__ float s_sq[kDrWarps], s_cnt[kDrWarps];
    const int tid = static_cast<int>(threadIdx.x);
    if (fallback) {
        if (tid == 0) {
            s_run = (v.sigma_sp_buf[1] <= 0.0F) ? 1 : 0;
        }
        __syncthreads();
        if (s_run == 0) {
            return;
        }
    }
    const int start = fallback ? tid : (static_cast<int>(blockIdx.x) * kAdvThreads + tid);
    const int stride = fallback ? kAdvThreads : (static_cast<int>(gridDim.x) * kAdvThreads);
    float loc_sq = 0.0F, loc_cnt = 0.0F;
    for (int d = start; d < cfg.num_decs; d += stride) {
        const bool is_lg =
            (v.step_flags != nullptr) && ((v.step_flags[d] & kStepFlagIsLeague) != 0U);
        if ((fallback || !is_lg) && is_active_dec(v, d)) {
            const float a = v.adv_out[d];
            if (isfinite(a)) {
                loc_sq += a * a;
                loc_cnt += 1.0F;
            }
        }
    }
    const int warp = tid >> 5, lane = tid & 31;
    loc_sq = wsum(loc_sq);
    loc_cnt = wsum(loc_cnt);
    if (lane == 0) {
        s_sq[warp] = loc_sq;
        s_cnt[warp] = loc_cnt;
    }
    __syncthreads();
    if (warp == 0 && lane < 2) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kDrWarps; ++w) {
            tot += (lane == 0) ? s_sq[w] : s_cnt[w];
        }
        if (fallback) {
            v.sigma_sp_buf[lane] = tot;
        } else if (tot != 0.0F) {
            atomicAdd(&v.sigma_sp_buf[lane], tot);
        }
    }
}

__global__ void __launch_bounds__(kAdvThreads, 4) v71_dr_grpo_norm_kernel(AdvCfg cfg, AdvVw v) {
    float inv_sigma = 1.0F;
    if (!cfg.use_sigma_sp_centered) {
        const float sum_sq = fmaxf(v.sigma_sp_buf[0], 0.0F), cnt = v.sigma_sp_buf[1];
        const float rms = (cnt > 0.0F) ? sqrtf(sum_sq / cnt) : 0.0F;
        inv_sigma = 1.0F / fmaxf(rms, fmaxf(cfg.sigma_floor, 1.0e-8F));
    }
    const int stride = static_cast<int>(gridDim.x) * kAdvThreads;
    const int d0 = static_cast<int>(blockIdx.x) * kAdvThreads + static_cast<int>(threadIdx.x);
    for (int d = d0; d < cfg.num_decs; d += stride) {
        const float a = (v.legal_count[d] > 1U) ? v.adv_out[d] : 0.0F;
        v.adv_out[d] = isfinite(a) ? (cfg.use_sigma_sp_centered ? a : (a * inv_sigma)) : 0.0F;
    }
}

}  // namespace

void launch_v71_semi_mdp_gae_grp(const AdvCfg& cfg, const AdvVw& views, cudaStream_t stream) {
    if (cfg.num_games <= 0 || cfg.num_decs <= 0 || views.traj_head == nullptr ||
        views.prev_dec == nullptr || views.legal_count == nullptr || views.ranks4 == nullptr ||
        views.adv_out == nullptr) {
        return;
    }
    const auto nd = static_cast<sz>(cfg.num_decs);
    zero_opt(views.adv_out, nd, stream);
    zero_opt(views.actor_weight_out, nd, stream);
    zero_opt(views.critic_weight_out, nd, stream);
    zero_opt(views.ret_v4_out, nd * 4U, stream);
    const auto grid =
        static_cast<unsigned int>((cfg.num_games * 4 + kAdvThreads - 1) / kAdvThreads);
    v71_semi_mdp_gae_grp_kernel<<<grid, kAdvThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_kyoku_crn_loo_shrink(const AdvCfg& cfg, const AdvVw& views, cudaStream_t stream) {
    zero_opt(views.crn_stats_out, 16U, stream);
    if (cfg.crn_group < 2 || cfg.num_games < 2 || cfg.num_decs <= 0 || views.traj_head == nullptr ||
        views.prev_dec == nullptr || views.legal_count == nullptr || views.adv_out == nullptr) {
        return;
    }
    const int g_step = std::min(cfg.crn_group, kCrnMaxGroup);
    const auto grid = static_cast<unsigned int>(((cfg.num_games + g_step - 1) / g_step) * 4);
    v71_kyoku_crn_loo_shrink_kernel<<<grid, kCrnThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_dr_grpo_norm(const AdvCfg& cfg, const AdvVw& views, cudaStream_t stream) {
    if (cfg.num_decs <= 0 || views.adv_out == nullptr || views.legal_count == nullptr ||
        (views.sigma_sp_buf == nullptr && !cfg.use_sigma_sp_centered)) {
        return;
    }
    const auto need = static_cast<unsigned int>((cfg.num_decs + kAdvThreads - 1) / kAdvThreads);
    if (views.sigma_sp_buf != nullptr) {
        zero_opt(views.sigma_sp_buf, 2U, stream);
        const unsigned int red_grid = (need < kMaxReduceCtas) ? need : kMaxReduceCtas;
        v71_dr_grpo_reduce_kernel<<<red_grid, kAdvThreads, 0U, stream>>>(cfg, views, false);
        v71_dr_grpo_reduce_kernel<<<1U, kAdvThreads, 0U, stream>>>(cfg, views, true);
    }
    v71_dr_grpo_norm_kernel<<<(need < 512U) ? need : 512U, kAdvThreads, 0U, stream>>>(cfg, views);
}

}  // namespace hydra3::v71::kernels
