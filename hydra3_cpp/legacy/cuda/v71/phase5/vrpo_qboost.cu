#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/h100_phase5.cuh"
#include "hydra3/v71/phase5.hpp"

namespace hydra3::v71::kernels {

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;
using QCfg = V71VrpoQHeadConfig;
using QVw = V71VrpoQHeadViews;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kVrpoAdvThreads = 128, kQHeadThreads = 64, kQHeadWarps = kQHeadThreads / 32;
constexpr float kDescScale = 1.0F / 32.0F, kMinHuberDelta = 1.0e-6F;

struct F4 {
    float v0, v1, v2, v3;
};

struct Softmax4 {
    float lse;
    F4 p;
};

struct QHeadPrivSmem {
    float warp[4][kQHeadWarps], base[4], hp[4][kVrpoMaxRank];
};

struct QHeadActSmem {
    float ha[4][kVrpoMaxRank];
};

struct QHeadState {
    QCfg c;
    QVw v;
    int rnk;
    float inv_r;
    QHeadActSmem* as;
};

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_store(float& dst, float val, int lane) {
    const float sum = warp_sum_f32(val);
    if (lane == 0) {
        dst = sum;
    }
}

__device__ __forceinline__ void put_opt(float* p, std::int32_t idx, float x) {
    if (p != nullptr) {
        p[idx] = x;
    }
}

__device__ __forceinline__ void store_f4(float* p, F4 x) {
    p[0] = x.v0;
    p[1] = x.v1;
    p[2] = x.v2;
    p[3] = x.v3;
}

inline void zero_opt_f32(float* p, sz count, cudaStream_t stream) {
    if (p != nullptr && count > 0U) {
        static_cast<void>(cudaMemsetAsync(p, 0, count * sizeof(float), stream));
    }
}

inline bool q_head_valid_common(const QCfg& cfg, const QVw& v) {
    return cfg.batch > 0 && cfg.cand_cap > 0 && cfg.priv_dim >= 0 && cfg.act_dim >= 0 &&
        cfg.rank >= 0 && v.offsets != nullptr && v.legal_count != nullptr;
}

// Closed-form Wave 2B centered unit-SP-std utility w_tilde(lambda), or raw Tenhou 10d.
__device__ __forceinline__ F4 vrpo_util_weights4(float lam, bool centered) {
    if (!centered) {
        return {90.0F, 45.0F, 0.0F, -15.0F * lam};
    }
    const float wb = (9.0F - lam) / 24.0F;
    const float var_sp = fmaxf((lam * lam + 6.0F * lam + 33.0F) / 192.0F, 0.0F);
    const float inv_s = 1.0F / fmaxf(sqrtf(var_sp), 1.0e-6F);
    const float u0 = (1.0F - wb) * inv_s, u1 = (0.5F - wb) * inv_s;
    return {u0, u1, -wb * inv_s, (-lam / 6.0F - wb) * inv_s};
}

__device__ __forceinline__ float vrpo_eff_lambda(
    float lam_sp,
    float lam_lg,
    const std::uint8_t* flags,
    int idx
) {
    if (lam_lg >= 0.0F && flags != nullptr && ((flags[idx] & kStepFlagIsLeague) != 0U)) {
        return lam_lg;
    }
    return lam_sp;
}

__device__ __forceinline__ float vrpo_util4(
    float p0,
    float p1,
    float p2,
    float p3,
    float lam,
    bool centered
) {
    const F4 u = vrpo_util_weights4(lam, centered);
    return p0 * u.v0 + p1 * u.v1 + p2 * u.v2 + p3 * u.v3;
}

__device__ __forceinline__ bool load_valid_p4(const float* base, std::int32_t d, F4& out) {
    if (base == nullptr) {
        return false;
    }
    const sz o = static_cast<sz>(d) * 4U;
    const F4 p{base[o], base[o + 1U], base[o + 2U], base[o + 3U]};
    if (isfinite(p.v0) && isfinite(p.v1) && isfinite(p.v2) && isfinite(p.v3) &&
        (p.v0 + p.v1 + p.v2 + p.v3) > 0.5F) {
        out = p;
        return true;
    }
    return false;
}

__device__ __forceinline__ Softmax4 softmax4_regs(F4 z) {
    const float m = fmaxf(fmaxf(z.v0, z.v1), fmaxf(z.v2, z.v3));
    const float e0 = expf(z.v0 - m), e1 = expf(z.v1 - m), e2 = expf(z.v2 - m), e3 = expf(z.v3 - m);
    const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F), inv = 1.0F / se;
    return {m + logf(se), {e0 * inv, e1 * inv, e2 * inv, e3 * inv}};
}

// 2-pass max-subtracted register-only softmax expectation V_exp = sum_k pi_k * Q(s, k).
__device__ __forceinline__ float v_exp_2pass(const float* lp, const float* q, sz base, int lc) {
    float mx = -INFINITY, sq = 0.0F;
    for (int k = 0; k < lc; ++k) {
        const sz idx = base + static_cast<sz>(k);
        const float x = lp[idx];
        mx = isfinite(x) ? fmaxf(mx, x) : mx;
        sq += q[idx];
    }
    if (!isfinite(mx)) {
        return sq / static_cast<float>(lc);
    }
    float se = 0.0F, swq = 0.0F;
    for (int k = 0; k < lc; ++k) {
        const sz idx = base + static_cast<sz>(k);
        const float x = lp[idx], w = isfinite(x) ? expf(x - mx) : 0.0F;
        se += w;
        swq += w * q[idx];
    }
    return (se > 0.0F) ? (swq / se) : (sq / static_cast<float>(lc));
}

__device__ __forceinline__ float desc_dot(const std::int8_t* desc, const float* w, int dim) {
    float sum = 0.0F;
    for (int j = 0; j < dim; ++j) {
        sum += w[j] * (static_cast<float>(desc[j]) * kDescScale);
    }
    return sum;
}

__device__ __forceinline__ QHeadState make_q_state(const QCfg& c, const QVw& v, QHeadActSmem* as) {
    const bool ok = c.rank > 0 && c.priv_dim > 0 && c.act_dim > 0 && v.priv_f32 != nullptr &&
        v.desc_i8 != nullptr && v.u_priv != nullptr && v.u_act != nullptr;
    const int rnk = ok ? ((c.rank < kVrpoMaxRank) ? c.rank : kVrpoMaxRank) : 0;
    return {c, v, rnk, (rnk > 0) ? rsqrtf(static_cast<float>(rnk)) : 0.0F, as};
}

// Cooperatively caches priv linear base + U_priv*priv (and optional U_act*desc for bwd).
__device__ __forceinline__ void load_smem(const QHeadState& s, int b, QHeadPrivSmem& m, sz abase) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const sz pd = static_cast<sz>(s.c.priv_dim), pbase = static_cast<sz>(b) * pd;
    const bool has_wp = s.c.priv_dim > 0 && s.v.priv_f32 != nullptr && s.v.w_priv != nullptr;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float d = 0.0F;
        if (has_wp) {
            const float* wp = s.v.w_priv + static_cast<sz>(r) * pd;
            const float* xp = s.v.priv_f32 + pbase;
            for (int i = tid; i < s.c.priv_dim; i += kQHeadThreads) {
                d += wp[i] * xp[i];
            }
        }
        warp_store(m.warp[r][warp], d, lane);
    }
    if (s.rnk > 0) {
        const sz r_sz = static_cast<sz>(s.c.rank), ad = static_cast<sz>(s.c.act_dim);
        const float* xp = s.v.priv_f32 + pbase;
        const std::int8_t* dp = s.v.desc_i8 + abase;
        for (int rf = warp; rf < 4 * s.rnk; rf += kQHeadWarps) {
            const int r = rf / s.rnk, f = rf - r * s.rnk;
            const sz rf_idx = static_cast<sz>(r) * r_sz + static_cast<sz>(f);
            const float* up = s.v.u_priv + rf_idx * pd;
            float hp = 0.0F, ha = 0.0F;
            for (int i = lane; i < s.c.priv_dim; i += 32) {
                hp += up[i] * xp[i];
            }
            warp_store(m.hp[r][f], hp, lane);
            if (s.as != nullptr) {
                const float* ua = s.v.u_act + rf_idx * ad;
                for (int j = lane; j < s.c.act_dim; j += 32) {
                    ha += ua[j] * (static_cast<float>(dp[j]) * kDescScale);
                }
                warp_store(s.as->ha[r][f], ha, lane);
            }
        }
    }
    __syncthreads();
    if (tid < 4) {
        const float b_r = (s.v.bias != nullptr) ? s.v.bias[tid] : 0.0F;
        const float bl_r = (s.v.base_logits_v4 != nullptr)
            ? s.v.base_logits_v4[static_cast<sz>(b) * 4U + static_cast<sz>(tid)]
            : 0.0F;
        m.base[tid] = (isfinite(bl_r) ? bl_r : 0.0F) + b_r + m.warp[tid][0] + m.warp[tid][1];
    }
    __syncthreads();
}

__device__ __forceinline__ float rank_z(const QHeadState& s, int r, sz ar, const QHeadPrivSmem& m) {
    float z = m.base[r];
    const sz ad = static_cast<sz>(s.c.act_dim);
    const std::int8_t* dp = (s.v.desc_i8 != nullptr) ? (s.v.desc_i8 + ar) : nullptr;
    if (s.c.act_dim > 0 && dp != nullptr && s.v.w_act != nullptr) {
        z += desc_dot(dp, s.v.w_act + static_cast<sz>(r) * ad, s.c.act_dim);
    }
    if (s.rnk > 0) {
        float bil = 0.0F;
        const sz r_off = static_cast<sz>(r) * static_cast<sz>(s.c.rank);
        for (int f = 0; f < s.rnk; ++f) {
            const float ha = (s.as != nullptr)
                ? s.as->ha[r][f]
                : desc_dot(dp, s.v.u_act + (r_off + static_cast<sz>(f)) * ad, s.c.act_dim);
            bil += m.hp[r][f] * ha;
        }
        z += s.inv_r * bil;
    }
    return z;
}

__device__ __forceinline__ F4 q_eval_z4(const QHeadState& s, sz ar, const QHeadPrivSmem& m) {
    const float z0 = rank_z(s, 0, ar, m), z1 = rank_z(s, 1, ar, m);
    const float z2 = rank_z(s, 2, ar, m), z3 = rank_z(s, 3, ar, m);
    return {z0, z1, z2, z3};
}

__device__ __forceinline__ void add4(float* dst, sz dim, sz col, float feat, const float* dz) {
    if (feat == 0.0F) {
        return;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (dz[r] != 0.0F) {
            atomicAdd(&dst[static_cast<sz>(r) * dim + col], dz[r] * feat);
        }
    }
}

}  // namespace

// 1 thread per (game, seat) trajectory; backward linked-list Expected SARSA(lambda) VRPO.
__global__ void __launch_bounds__(kVrpoAdvThreads, 4) v71_vrpo_expected_sarsa_adv_kernel(
    V71VrpoAdvConfig cfg,
    V71VrpoAdvViews views
) {
    if (cfg.num_games <= 0 || cfg.num_decs <= 0 || cfg.cand_cap <= 0) {
        return;
    }
    const int tid = static_cast<int>(blockIdx.x) * kVrpoAdvThreads + static_cast<int>(threadIdx.x);
    float loc_adv = 0.0F, loc_sq = 0.0F, loc_q = 0.0F, loc_cnt = 0.0F;

    std::int32_t d = (tid < cfg.num_games * 4) ? views.traj_head[tid] : -1;
    if (d >= 0 && d < cfg.num_decs) {
        const std::uint8_t raw_rank = views.ranks4[tid];
        const int r0 = (raw_rank >= 1U && raw_rank <= 4U) ? static_cast<int>(raw_rank - 1U) : 3;
        const float g0 = (r0 == 0) ? 1.0F : 0.0F, g1 = (r0 == 1) ? 1.0F : 0.0F;
        const float g2 = (r0 == 2) ? 1.0F : 0.0F, g3 = (r0 == 3) ? 1.0F : 0.0F;
        const float blend = fminf(fmaxf(cfg.grp_blend, 0.0F), 1.0F), inv_b = 1.0F - blend;
        const float gae_disc = cfg.gamma * cfg.gae_lambda;
        const u64 cap_u64 = static_cast<u64>(cfg.cand_cap);
        const float eff_lam =
            vrpo_eff_lambda(cfg.ppo_lambda, cfg.ppo_lambda_lg, views.step_flags, d);
        const float u_game = vrpo_util4(g0, g1, g2, g3, eff_lam, cfg.use_sigma_sp_centered);

        bool has_next = false, next_rstart = false;
        int next_key = -1, steps = 0;
        float u_term = u_game, next_v_exp = 0.0F, td_acc = 0.0F;
        while (d >= 0 && d < cfg.num_decs && steps < cfg.num_decs) {
            const int cr = (views.round_id != nullptr) ? static_cast<int>(views.round_id[d]) : 0;
            const int cur_key = (views.honba_id != nullptr)
                ? ((cr << 8) | static_cast<int>(views.honba_id[d]))
                : cr;
            if (next_key >= 0 && (cur_key != next_key || next_rstart)) {
                F4 kt{};
                if (blend > 0.0F && load_valid_p4(views.kyoku_term_p4, d, kt)) {
                    u_term = vrpo_util4(
                        inv_b * g0 + blend * kt.v0,
                        inv_b * g1 + blend * kt.v1,
                        inv_b * g2 + blend * kt.v2,
                        inv_b * g3 + blend * kt.v3,
                        eff_lam,
                        cfg.use_sigma_sp_centered
                    );
                    has_next = false;
                    next_v_exp = 0.0F;
                    td_acc = 0.0F;
                } else {
                    u_term = u_game;
                }
            }
            const int lc = static_cast<int>(views.legal_count[d]);
            const u32 off = views.offsets[d];
            float v_exp = 0.0F, adv = 0.0F, q_tgt = 0.0F, aw = 0.0F;
            if (lc > 0 && static_cast<u64>(off) + static_cast<u64>(lc) <= cap_u64) {
                const sz cbase = static_cast<sz>(off);
                v_exp = v_exp_2pass(views.actor_cand_logp, views.q_priv_cand, cbase, lc);
                if (lc > 1) {
                    const int ch_raw = static_cast<int>(views.chosen_idx[d]);
                    const sz ch_off = static_cast<sz>((ch_raw < lc) ? ch_raw : (lc - 1));
                    const float q_ch = views.q_priv_cand[cbase + ch_off];
                    td_acc = (!has_next) ? (u_term - q_ch)
                                         : ((cfg.gamma * next_v_exp - q_ch) + gae_disc * td_acc);
                    const float q_adv = q_ch - v_exp;
                    q_tgt = q_ch + td_acc;
                    aw = 1.0F;
                    adv = q_adv + cfg.td_scale * td_acc;
                    loc_adv += adv;
                    loc_sq += adv * adv;
                    loc_q += q_adv;
                    loc_cnt += 1.0F;
                    has_next = true;
                    next_v_exp = v_exp;
                } else {
                    q_tgt = has_next ? (cfg.gamma * next_v_exp + gae_disc * td_acc) : u_term;
                }
            }
            put_opt(views.v_exp_out, d, v_exp);
            put_opt(views.adv_vrpo_out, d, adv);
            put_opt(views.q_target_out, d, q_tgt);
            put_opt(views.actor_weight_out, d, aw);
            next_key = cur_key;
            next_rstart = (views.step_flags != nullptr) &&
                ((views.step_flags[d] & kStepFlagRoundStart) != 0U);
            d = views.prev_dec[d];
            ++steps;
        }
    }
    if (views.d_diag_out != nullptr) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const float w_adv = warp_sum_f32(loc_adv), w_sq = warp_sum_f32(loc_sq);
        const float w_q = warp_sum_f32(loc_q), w_cnt = warp_sum_f32(loc_cnt);
        if (lane == 0 && w_cnt > 0.0F) {
            atomicAdd(&views.d_diag_out[kVrpoDiagSumAdv], w_adv);
            atomicAdd(&views.d_diag_out[kVrpoDiagSumAdvSq], w_sq);
            atomicAdd(&views.d_diag_out[kVrpoDiagSumQAdv], w_q);
            atomicAdd(&views.d_diag_out[kVrpoDiagCountIdx], w_cnt);
        }
    }
}

void launch_v71_vrpo_expected_sarsa_adv(
    const V71VrpoAdvConfig& cfg,
    const V71VrpoAdvViews& views,
    cudaStream_t stream
) {
    zero_opt_f32(views.d_diag_out, static_cast<sz>(kVrpoDiagCount), stream);
    if (cfg.num_decs > 0) {
        const auto nd = static_cast<sz>(cfg.num_decs);
        zero_opt_f32(views.v_exp_out, nd, stream);
        zero_opt_f32(views.adv_vrpo_out, nd, stream);
        zero_opt_f32(views.q_target_out, nd, stream);
        zero_opt_f32(views.actor_weight_out, nd, stream);
    }
    if (cfg.num_games <= 0 || cfg.num_decs <= 0 || cfg.cand_cap <= 0 ||
        views.traj_head == nullptr || views.prev_dec == nullptr || views.offsets == nullptr ||
        views.legal_count == nullptr || views.chosen_idx == nullptr ||
        views.actor_cand_logp == nullptr || views.q_priv_cand == nullptr ||
        views.ranks4 == nullptr) {
        return;
    }
    const auto grid =
        static_cast<unsigned int>((cfg.num_games * 4 + kVrpoAdvThreads - 1) / kVrpoAdvThreads);
    v71_vrpo_expected_sarsa_adv_kernel<<<grid, kVrpoAdvThreads, 0U, stream>>>(cfg, views);
}

// Bilinear low-rank 4-rank Q-head forward: 1 block (64 threads = 2 warps) per decision b.
__global__ void __launch_bounds__(kQHeadThreads, 4) v71_vrpo_q_head_fwd_kernel(
    V71VrpoQHeadConfig cfg,
    V71VrpoQHeadViews views
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch || cfg.cand_cap <= 0) {
        return;
    }
    const int lc = static_cast<int>(views.legal_count[b]);
    const u32 off = views.offsets[b];
    if (lc <= 0 || static_cast<u64>(off) + static_cast<u64>(lc) > static_cast<u64>(cfg.cand_cap)) {
        return;
    }
    __shared__ QHeadPrivSmem smem;
    const QHeadState st = make_q_state(cfg, views, nullptr);
    load_smem(st, b, smem, 0U);

    const int tid = static_cast<int>(threadIdx.x);
    const sz ad = static_cast<sz>(cfg.act_dim);
    for (int k = tid; k < lc; k += kQHeadThreads) {
        const sz cidx = static_cast<sz>(off) + static_cast<sz>(k);
        const F4 z = q_eval_z4(st, cidx * ad, smem);
        const Softmax4 sm = softmax4_regs(z);
        if (views.q_logits_v4_out != nullptr) {
            store_f4(views.q_logits_v4_out + cidx * 4U, z);
        }
        if (views.q_probs_v4_out != nullptr) {
            store_f4(views.q_probs_v4_out + cidx * 4U, sm.p);
        }
        if (views.q_pred_out != nullptr) {
            const F4& p = sm.p;
            const float eff_lam =
                vrpo_eff_lambda(cfg.ppo_lambda, cfg.ppo_lambda_lg, views.step_flags, b);
            views.q_pred_out[cidx] =
                vrpo_util4(p.v0, p.v1, p.v2, p.v3, eff_lam, cfg.use_sigma_sp_centered);
        }
    }
}

void launch_v71_vrpo_q_head_fwd(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream
) {
    if (!q_head_valid_common(cfg, views) ||
        (views.q_pred_out == nullptr && views.q_logits_v4_out == nullptr &&
         views.q_probs_v4_out == nullptr)) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        try_launch_v71_vrpo_q_head_fwd_h100(cfg, views, stream)) {
        return;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch);
    v71_vrpo_q_head_fwd_kernel<<<grid, kQHeadThreads, 0U, stream>>>(cfg, views);
}

// Bilinear low-rank 4-rank Q-head backward: Mode 1 soft-4-class CE, Mode 2 Huber + softmax Jacobian
__global__ void __launch_bounds__(kQHeadThreads, 4) v71_vrpo_q_head_bwd_kernel(
    V71VrpoQHeadConfig cfg,
    V71VrpoQHeadViews views
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch || cfg.cand_cap <= 0) {
        return;
    }
    const int lc = static_cast<int>(views.legal_count[b]);
    const int k_ch = static_cast<int>(views.chosen_idx[b]);
    const u32 off = views.offsets[b];
    const float w_b = (views.weight != nullptr) ? views.weight[b] : 1.0F;
    if (lc <= 0 || k_ch >= lc || !(w_b > 0.0F) ||
        static_cast<u64>(off) + static_cast<u64>(k_ch) >= static_cast<u64>(cfg.cand_cap) ||
        (views.q_target_v4 == nullptr && views.q_target == nullptr)) {
        return;
    }

    __shared__ QHeadPrivSmem smem;
    __shared__ QHeadActSmem act_sm;
    __shared__ float s_dz[4];

    const int tid = static_cast<int>(threadIdx.x);
    const QHeadState st = make_q_state(cfg, views, &act_sm);
    const sz pd = static_cast<sz>(cfg.priv_dim), ad = static_cast<sz>(cfg.act_dim);
    const sz rank_sz = static_cast<sz>(cfg.rank), pbase = static_cast<sz>(b) * pd;
    const sz abase = (static_cast<sz>(off) + static_cast<sz>(k_ch)) * ad;
    load_smem(st, b, smem, abase);

    if (tid == 0) {
        const F4 z = q_eval_z4(st, abase, smem);
        const Softmax4 sm = softmax4_regs(z);
        const F4& p = sm.p;
        const float scale = cfg.loss_scale * w_b;
        float loss_raw = 0.0F;
        F4 dz{0.0F, 0.0F, 0.0F, 0.0F};
        if (views.q_target_v4 != nullptr) {
            const float* tp = views.q_target_v4 + static_cast<sz>(b) * 4U;
            const float t0 = tp[0], t1 = tp[1], t2 = tp[2], t3 = tp[3], l = sm.lse;
            loss_raw = -t0 * (z.v0 - l) - t1 * (z.v1 - l) - t2 * (z.v2 - l) - t3 * (z.v3 - l);
            const float g0 = scale * (p.v0 - t0), g1 = scale * (p.v1 - t1);
            const float g2 = scale * (p.v2 - t2), g3 = scale * (p.v3 - t3);
            dz = {g0, g1, g2, g3};
        } else {
            const float eff_lam =
                vrpo_eff_lambda(cfg.ppo_lambda, cfg.ppo_lambda_lg, views.step_flags, b);
            const F4 u = vrpo_util_weights4(eff_lam, cfg.use_sigma_sp_centered);
            const float qp = p.v0 * u.v0 + p.v1 * u.v1 + p.v2 * u.v2 + p.v3 * u.v3;
            const float err = qp - views.q_target[b], ae = fabsf(err);
            const float dlt = fmaxf(cfg.huber_delta, kMinHuberDelta);
            loss_raw = (ae <= dlt) ? (0.5F * err * err) : (dlt * (ae - 0.5F * dlt));
            const float gq = scale * ((ae <= dlt) ? err : ((err > 0.0F) ? dlt : -dlt));
            const float g0 = gq * p.v0 * (u.v0 - qp), g1 = gq * p.v1 * (u.v1 - qp);
            const float g2 = gq * p.v2 * (u.v2 - qp), g3 = gq * p.v3 * (u.v3 - qp);
            dz = {g0, g1, g2, g3};
        }
        store_f4(s_dz, dz);
        const float loss_b = scale * loss_raw;
        if (views.d_loss_out != nullptr && loss_b != 0.0F) {
            atomicAdd(views.d_loss_out, loss_b);
        }
    }
    __syncthreads();

    if (tid < 4 && views.d_bias != nullptr && s_dz[tid] != 0.0F) {
        atomicAdd(&views.d_bias[tid], s_dz[tid]);
    }
    if (s_dz[0] == 0.0F && s_dz[1] == 0.0F && s_dz[2] == 0.0F && s_dz[3] == 0.0F) {
        return;
    }

    if (cfg.priv_dim > 0 && views.d_w_priv != nullptr && views.priv_f32 != nullptr) {
        const float* xp = views.priv_f32 + pbase;
        for (int i = tid; i < cfg.priv_dim; i += kQHeadThreads) {
            add4(views.d_w_priv, pd, static_cast<sz>(i), xp[i], s_dz);
        }
    }
    if (cfg.act_dim > 0 && views.d_w_act != nullptr && views.desc_i8 != nullptr) {
        const std::int8_t* dp = views.desc_i8 + abase;
        for (int j = tid; j < cfg.act_dim; j += kQHeadThreads) {
            const float a_j = static_cast<float>(dp[j]) * kDescScale;
            add4(views.d_w_act, ad, static_cast<sz>(j), a_j, s_dz);
        }
    }
    if (st.rnk > 0 && (views.d_u_priv != nullptr || views.d_u_act != nullptr)) {
        const int n_fi = st.rnk * cfg.priv_dim, n_fj = st.rnk * cfg.act_dim;
        const float* xp = views.priv_f32 + pbase;
        const std::int8_t* dp = views.desc_i8 + abase;
        for (int r = 0; r < 4; ++r) {
            const float dz_sc = s_dz[r] * st.inv_r;
            if (dz_sc == 0.0F) {
                continue;
            }
            const sz r_off = static_cast<sz>(r) * rank_sz;
            if (views.d_u_priv != nullptr) {
                float* dup = views.d_u_priv + r_off * pd;
                for (int fi = tid; fi < n_fi; fi += kQHeadThreads) {
                    const int f = fi / cfg.priv_dim, i = fi - f * cfg.priv_dim;
                    const float g = dz_sc * act_sm.ha[r][f] * xp[i];
                    if (g != 0.0F) {
                        atomicAdd(&dup[fi], g);
                    }
                }
            }
            if (views.d_u_act != nullptr) {
                float* dua = views.d_u_act + r_off * ad;
                for (int fj = tid; fj < n_fj; fj += kQHeadThreads) {
                    const int f = fj / cfg.act_dim, j = fj - f * cfg.act_dim;
                    const float a_j = static_cast<float>(dp[j]) * kDescScale;
                    const float g = dz_sc * smem.hp[r][f] * a_j;
                    if (g != 0.0F) {
                        atomicAdd(&dua[fj], g);
                    }
                }
            }
        }
    }
}

// Zeroes views.d_loss_out (if non-null); caller zeroes weight grads (d_w_*, d_u_*, d_bias).
void launch_v71_vrpo_q_head_bwd(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream
) {
    zero_opt_f32(views.d_loss_out, 1U, stream);
    if (!q_head_valid_common(cfg, views) || views.chosen_idx == nullptr ||
        (views.q_target_v4 == nullptr && views.q_target == nullptr)) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        try_launch_v71_vrpo_q_head_bwd_h100(cfg, views, stream)) {
        return;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch);
    v71_vrpo_q_head_bwd_kernel<<<grid, kQHeadThreads, 0U, stream>>>(cfg, views);
}

// Zero-overhead epoch recomputation of V_exp(s) = sum_k pi(k|s) * Q_frozen(s, k) (2605.19235 §4.2)
__global__ void __launch_bounds__(kVrpoAdvThreads, 4) v71_vrpo_recompute_v_exp_kernel(
    V71VrpoRecomputeConfig cfg,
    V71VrpoRecomputeViews views
) {
    const int b = static_cast<int>(blockIdx.x) * kVrpoAdvThreads + static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || cfg.cand_cap <= 0) {
        return;
    }
    const int lc = static_cast<int>(views.legal_count[b]);
    const u32 off = views.offsets[b];
    if (lc <= 0 || static_cast<u64>(off) + static_cast<u64>(lc) > static_cast<u64>(cfg.cand_cap)) {
        views.v_exp_out[b] = 0.0F;
        return;
    }
    views.v_exp_out[b] =
        v_exp_2pass(views.actor_cand_logp, views.q_priv_cand, static_cast<sz>(off), lc);
}

void launch_v71_vrpo_recompute_v_exp(
    const V71VrpoRecomputeConfig& cfg,
    const V71VrpoRecomputeViews& views,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.cand_cap <= 0 || views.offsets == nullptr ||
        views.legal_count == nullptr || views.actor_cand_logp == nullptr ||
        views.q_priv_cand == nullptr || views.v_exp_out == nullptr) {
        return;
    }
    const auto grid =
        static_cast<unsigned int>((cfg.batch + kVrpoAdvThreads - 1) / kVrpoAdvThreads);
    v71_vrpo_recompute_v_exp_kernel<<<grid, kVrpoAdvThreads, 0U, stream>>>(cfg, views);
}

__global__ void __launch_bounds__(256, 4) v71_vrpo_build_base_logits_kernel(
    const float* kyoku_start_p4,
    const float* old_value4_logits,
    const float* old_value4,
    float* base_logits_out,
    int batch
) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= batch) {
        return;
    }
    F4 qk{};
    const bool valid_qk = load_valid_p4(kyoku_start_p4, b, qk);
    const sz o = static_cast<sz>(b) * 4U;
    F4 z{0.0F, 0.0F, 0.0F, 0.0F};
    if (old_value4_logits != nullptr) {
        const float d0 = old_value4_logits[o], d1 = old_value4_logits[o + 1U];
        const float d2 = old_value4_logits[o + 2U], d3 = old_value4_logits[o + 3U];
        if (valid_qk) {
            z.v0 = logf(fmaxf(qk.v0, 0.0F) + 1.0e-5F) + (isfinite(d0) ? d0 : 0.0F);
            z.v1 = logf(fmaxf(qk.v1, 0.0F) + 1.0e-5F) + (isfinite(d1) ? d1 : 0.0F);
            z.v2 = logf(fmaxf(qk.v2, 0.0F) + 1.0e-5F) + (isfinite(d2) ? d2 : 0.0F);
            z.v3 = logf(fmaxf(qk.v3, 0.0F) + 1.0e-5F) + (isfinite(d3) ? d3 : 0.0F);
        } else {
            z.v0 = isfinite(d0) ? d0 : 0.0F;
            z.v1 = isfinite(d1) ? d1 : 0.0F;
            z.v2 = isfinite(d2) ? d2 : 0.0F;
            z.v3 = isfinite(d3) ? d3 : 0.0F;
        }
    } else if (old_value4 != nullptr) {
        const float p0 = old_value4[o], p1 = old_value4[o + 1U];
        const float p2 = old_value4[o + 2U], p3 = old_value4[o + 3U];
        z.v0 = logf(fmaxf(isfinite(p0) ? p0 : 0.25F, 0.0F) + 1.0e-5F);
        z.v1 = logf(fmaxf(isfinite(p1) ? p1 : 0.25F, 0.0F) + 1.0e-5F);
        z.v2 = logf(fmaxf(isfinite(p2) ? p2 : 0.25F, 0.0F) + 1.0e-5F);
        z.v3 = logf(fmaxf(isfinite(p3) ? p3 : 0.25F, 0.0F) + 1.0e-5F);
    }
    store_f4(base_logits_out + o, z);
}

void launch_v71_vrpo_build_base_logits(
    const float* kyoku_start_p4,
    const float* old_value4_logits,
    const float* old_value4,
    float* base_logits_out,
    int batch,
    cudaStream_t stream
) {
    if (batch <= 0 || base_logits_out == nullptr) {
        return;
    }
    const auto grid = static_cast<unsigned int>((batch + 255) / 256);
    v71_vrpo_build_base_logits_kernel<<<grid, 256U, 0U, stream>>>(
        kyoku_start_p4,
        old_value4_logits,
        old_value4,
        base_logits_out,
        batch
    );
}

__global__ void __launch_bounds__(256, 4) v71_vrpo_blend_adv_kernel(
    float* adv_io,
    const float* adv_vrpo,
    const std::uint8_t* legal_count,
    float blend_weight,
    int batch
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d >= batch) {
        return;
    }
    if (legal_count != nullptr && legal_count[d] <= 1U) {
        adv_io[d] = 0.0F;
        return;
    }
    const float a0 = isfinite(adv_io[d]) ? adv_io[d] : 0.0F;
    const float a1 = isfinite(adv_vrpo[d]) ? adv_vrpo[d] : a0;
    adv_io[d] = (1.0F - blend_weight) * a0 + blend_weight * a1;
}

void launch_v71_vrpo_blend_adv(
    float* adv_io,
    const float* adv_vrpo,
    const std::uint8_t* legal_count,
    float blend_weight,
    int batch,
    cudaStream_t stream
) {
    if (batch <= 0 || adv_io == nullptr || adv_vrpo == nullptr) {
        return;
    }
    const float w = (blend_weight < 0.0F) ? 0.0F : ((blend_weight > 1.0F) ? 1.0F : blend_weight);
    if (w <= 0.0F) {
        return;
    }
    const auto grid = static_cast<unsigned int>((batch + 255) / 256);
    v71_vrpo_blend_adv_kernel<<<grid, 256U, 0U, stream>>>(adv_io, adv_vrpo, legal_count, w, batch);
}

}  // namespace hydra3::v71::kernels
