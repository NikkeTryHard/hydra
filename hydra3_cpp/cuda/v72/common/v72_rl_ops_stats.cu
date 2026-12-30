#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

__global__ void __launch_bounds__(256, 4) v72_grad_snr_dot4_kernel(RlGradSnrDotArgs a) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    double s_ab = 0.0;
    double s_aa = 0.0;
    double s_bb = 0.0;
    double s_dd = 0.0;
    for (Sz i = static_cast<Sz>(blockIdx.x) * 256U + tid; i < a.numel; i += stride) {
        const double va = static_cast<double>(a.g_a[i]);
        const double vb = static_cast<double>(a.g_b[i]);
        const double d = va - vb;
        s_ab += va * vb;
        s_aa += va * va;
        s_bb += vb * vb;
        s_dd += d * d;
    }
    __shared__ double sh[4][8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_ab += __shfl_xor_sync(kFullMask, s_ab, off);
        s_aa += __shfl_xor_sync(kFullMask, s_aa, off);
        s_bb += __shfl_xor_sync(kFullMask, s_bb, off);
        s_dd += __shfl_xor_sync(kFullMask, s_dd, off);
    }
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5;
        sh[0][w] = s_ab;
        sh[1][w] = s_aa;
        sh[2][w] = s_bb;
        sh[3][w] = s_dd;
    }
    __syncthreads();
    if (tid < 4U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        atomicAdd(a.out_dot4 + tid, tot);
    }
}

__global__ void __launch_bounds__(256, 4) v72_rl_extract_cur_player_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    cur_player_out[g] = static_cast<std::uint8_t>(meta[g].current_player & 3);
}

// ADR-V72-038 VR-2: Unified 21x21 Score-Weighted Lagged-Ridge Gram Accumulator +
// Zero-Bias Imaginary-Deal Inter-Kyoku Value & Scatter Kernels (ALL STACK: 0!)

// 1 warp (32 threads) per game: lanes 0..K-1 (K=20 or 21) track the exact backward Semi-MDP trace
// of delta_ch[c] in registers (ZERO stack arrays!), subtract dot(w_lag_cur, X_t) to recover the
// exact un-VR2'd target (or DR residual), and accumulate actor score-variance-weighted FP64 Gram.
__global__ void __launch_bounds__(kThreads, 2) v72_aivat_rl_accum_gram_kernel(RlAivatGramArgs a) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
    if (g >= a.games) {
        return;
    }

    const int K = (a.num_channels > 0 && a.num_channels <= kV72Vr2RidgeDim) ? a.num_channels
                                                                            : kV72AivatChannels;
    const Sz ku = static_cast<Sz>(K);

    __shared__ double s_xtx[kWarpsPerBlk][kV72Vr2RidgeDim][kV72Vr2RidgeDim];
    __shared__ double s_xty[kWarpsPerBlk][kV72Vr2RidgeDim];
    __shared__ double s_cnt[kWarpsPerBlk];

    if (lane < K) {
        for (int j = 0; j < K; ++j) {
            s_xtx[warp_in_blk][lane][j] = 0.0;
        }
        s_xty[warp_in_blk][lane] = 0.0;
    }
    if (lane == 0) {
        s_cnt[warp_in_blk] = 0.0;
    }

    const Sz b = static_cast<Sz>(a.games);
    const float w_c = (lane < K && a.w_lag20_cur != nullptr) ? a.w_lag20_cur[lane] : 0.0F;
    const float decay = a.gamma * a.gae_lambda;
    float tr0 = 0.0F;
    float tr1 = 0.0F;
    float tr2 = 0.0F;
    float tr3 = 0.0F;
    float ar0 = 0.0F;
    float ar1 = 0.0F;
    float ar2 = 0.0F;
    float ar3 = 0.0F;

    for (int t = a.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const bool is_valid = (a.valid_tb == nullptr) || (a.valid_tb[idx] != 0U);
        if (!is_valid) {
            continue;
        }
        const bool is_term = (a.term_done_tb != nullptr) && (a.term_done_tb[idx] != 0U);
        if (is_term) {
            tr0 = 0.0F;
            tr1 = 0.0F;
            tr2 = 0.0F;
            tr3 = 0.0F;
            ar0 = 0.0F;
            ar1 = 0.0F;
            ar2 = 0.0F;
            ar3 = 0.0F;
        }
        const int act = static_cast<int>(a.actor_seat_tb[idx]) & 3;
        float x_c = 0.0F;
        if (lane < K) {
            const Sz base = idx * 4U * ku;
            ar0 += a.delta_ch_tb4x20[base + 0U * ku + static_cast<Sz>(lane)];
            ar1 += a.delta_ch_tb4x20[base + 1U * ku + static_cast<Sz>(lane)];
            ar2 += a.delta_ch_tb4x20[base + 2U * ku + static_cast<Sz>(lane)];
            ar3 += a.delta_ch_tb4x20[base + 3U * ku + static_cast<Sz>(lane)];
            const float cur_ar = (act == 0) ? ar0 : ((act == 1) ? ar1 : ((act == 2) ? ar2 : ar3));
            const float cur_tr = (act == 0) ? tr0 : ((act == 1) ? tr1 : ((act == 2) ? tr2 : tr3));
            x_c = cur_ar + decay * cur_tr;
            if (act == 0) {
                tr0 = x_c;
                ar0 = 0.0F;
            } else if (act == 1) {
                tr1 = x_c;
                ar1 = 0.0F;
            } else if (act == 2) {
                tr2 = x_c;
                ar2 = 0.0F;
            } else {
                tr3 = x_c;
                ar3 = 0.0F;
            }
        }
        const float aivat_trace = warp_sum(w_c * x_c);
        const bool is_hero = (a.hero_mask_tb == nullptr) || (a.hero_mask_tb[idx] != 0U);
        const double omega =
            (a.score_wt_tb != nullptr) ? static_cast<double>(fmaxf(0.0F, a.score_wt_tb[idx])) : 1.0;
        if (is_hero && omega > 0.0) {
            float target_adv = a.adv_out_tb[idx] - aivat_trace;
            if (a.q_chosen_tb != nullptr && a.v_exp_tb != nullptr && a.dr_alpha_q > 0.0F) {
                const int cat =
                    (a.cat_win_tb != nullptr) ? static_cast<int>(a.cat_win_tb[idx] & 3U) : 0;
                const float w_q =
                    a.dr_use_cstar ? fminf(a.dr_alpha_q, a.dr_cstar_cat[cat]) : a.dr_alpha_q;
                if (w_q > 0.0F) {
                    float a_q_ch = a.q_chosen_tb[idx] - a.v_exp_tb[idx];
                    if (a.dr_adv_clip > 0.0F) {
                        a_q_ch = fminf(a.dr_adv_clip, fmaxf(-a.dr_adv_clip, a_q_ch));
                    }
                    target_adv -= w_q * a_q_ch;
                }
            }
            const double w_xd = (lane < K) ? (omega * static_cast<double>(x_c)) : 0.0;
            for (int j = 0; j < K; ++j) {
                const float xj = __shfl_sync(kFullMask, x_c, j);
                if (lane < K) {
                    s_xtx[warp_in_blk][lane][j] += w_xd * static_cast<double>(xj);
                }
            }
            if (lane < K) {
                s_xty[warp_in_blk][lane] += w_xd * static_cast<double>(-target_adv);
            }
            if (lane == 0) {
                s_cnt[warp_in_blk] += omega;
            }
        }
    }

    if (lane < K) {
        for (int j = 0; j < K; ++j) {
            const double v_ij = s_xtx[warp_in_blk][lane][j];
            if (v_ij != 0.0) {
                atomicAdd(a.out_gram421 + lane * K + j, v_ij);
            }
        }
        const double v_y = s_xty[warp_in_blk][lane];
        if (v_y != 0.0) {
            atomicAdd(a.out_gram421 + K * K + lane, v_y);
        }
    }
    if (lane == 0 && s_cnt[warp_in_blk] > 0.0) {
        atomicAdd(a.out_gram421 + K * K + K, s_cnt[warp_in_blk]);
    }
}

__global__ void __launch_bounds__(256, 4) v72_imag_deal_stamp_lambda_kernel(
    RlImagDealStampLambdaArgs a
) {
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= a.count) {
        return;
    }
    const int g = a.kd_g[k];
    const int raw_lid = static_cast<int>(a.lane_lid_b[g]);
    const int lid = (raw_lid < 0) ? 0 : ((raw_lid > 4) ? 4 : raw_lid);
    const float lnorm = fminf(1.5F, fmaxf(0.0F, a.lane_lambda_b[g] * (1.0F / 12.0F)));
    const std::uint16_t one_u16 = __bfloat16_as_ushort(__float2bfloat16(1.0F));
    const std::uint16_t zero_u16 = __bfloat16_as_ushort(__float2bfloat16(0.0F));
    const std::uint16_t val_u16 = __bfloat16_as_ushort(__float2bfloat16(lnorm));
    std::uint16_t* r_priv = a.tok_priv_bf16 +
        (static_cast<Sz>(k) * static_cast<Sz>(kV72SeqLen) + 38U) *
            static_cast<Sz>(kV72PrivWireWidth);
    // Zero-all then indexed store avoids nvcc/ptxas 12.9 sm_90a VIMNMX.RELU predicate clobber.
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        r_priv[81 + i] = zero_u16;
    }
    r_priv[81 + lid] = one_u16;
    r_priv[86] = val_u16;
}

__global__ void __launch_bounds__(256, 4) v72_imag_deal_accum_val_kernel(RlImagDealAccumValArgs a) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= a.chunk) {
        return;
    }
    const int k = a.offset + i;
    const int dealer = static_cast<int>(a.kd_dealer[k]) & 3;
    const bool has_lane_lam = (a.lane_lambda_b != nullptr);
    const float lam = has_lane_lam ? a.lane_lambda_b[a.kd_g[k]] : a.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);
    const float* lg_base = a.rank4_logits + static_cast<Sz>(i) * 16U;
#pragma unroll
    for (int rel = 0; rel < 4; ++rel) {
        const float* lg = lg_base + static_cast<Sz>(rel) * 4U;
        const float m = fmaxf(fmaxf(lg[0], lg[1]), fmaxf(lg[2], lg[3]));
        const float e0 = expf(lg[0] - m);
        const float e1 = expf(lg[1] - m);
        const float e2 = expf(lg[2] - m);
        const float e3 = expf(lg[3] - m);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-12F);
        const float val = (e0 * pv.u[0] + e1 * pv.u[1] + e2 * pv.u[2] + e3 * pv.u[3]) * inv;
        const int abs_p = (dealer + rel) & 3;
        const Sz out_idx = static_cast<Sz>(k) * 4U + static_cast<Sz>(abs_p);
        if (a.is_real) {
            a.v_real_out[out_idx] = val;
        } else {
            a.v_imag_sum_io[out_idx] += val;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_imag_deal_scatter_cv_kernel(
    RlImagDealScatterCvArgs a
) {
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= a.count || a.imag_m <= 0) {
        return;
    }
    const int t = a.kd_t[k];
    const int g = a.kd_g[k];
    const float inv_m = 1.0F / static_cast<float>(a.imag_m);
    const float w_ch20 = (a.w_lag21_opt != nullptr)
        ? a.w_lag21_opt[kV72AivatChannels]
        : (static_cast<float>(a.imag_m) / static_cast<float>(a.imag_m + 1));
    const Sz src4 = static_cast<Sz>(k) * 4U;
    const Sz tb = static_cast<Sz>(t) * static_cast<Sz>(a.games) + static_cast<Sz>(g);
    const Sz dst4 = tb * 4U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float raw_cv = a.gamma *
            (a.v_imag_sum[src4 + static_cast<Sz>(p)] * inv_m - a.v_real[src4 + static_cast<Sz>(p)]);
        if (a.delta_ch_tb4x21_io != nullptr) {
            const Sz ch_idx = (tb * 4U + static_cast<Sz>(p)) * static_cast<Sz>(kV72Vr2RidgeDim) +
                static_cast<Sz>(kV72AivatChannels);
            a.delta_ch_tb4x21_io[ch_idx] += raw_cv;
        }
        if (a.chance_cv4_tb_io != nullptr) {
            a.chance_cv4_tb_io[dst4 + static_cast<Sz>(p)] += w_ch20 * raw_cv;
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ema_update_f32_kernel(Sz numel, const float* src_f32, float* ema_f32, float beta) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float one_m_b = 1.0F - beta;
    if (idx + 4U <= numel) {
        const float4 s = *reinterpret_cast<const float4*>(src_f32 + idx);
        float4 e = *reinterpret_cast<const float4*>(ema_f32 + idx);
        e.x = beta * e.x + one_m_b * s.x;
        e.y = beta * e.y + one_m_b * s.y;
        e.z = beta * e.z + one_m_b * s.z;
        e.w = beta * e.w + one_m_b * s.w;
        *reinterpret_cast<float4*>(ema_f32 + idx) = e;
    } else {
        for (Sz k = 0U; k < 4U && (idx + k) < numel; ++k) {
            ema_f32[idx + k] = beta * ema_f32[idx + k] + one_m_b * src_f32[idx + k];
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_mask_tv_heldout_critic_targets_kernel(
    int horizon,
    int games,
    float* rank4_soft_tb16,
    float* hlgauss_mask_tb,
    bool do_tv_heldout,
    const std::uint8_t* hero_mask_tb,
    std::uint8_t* chosen_idx_tb
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = horizon * games;
    if (idx >= total) {
        return;
    }
    const int g = idx % games;
    const bool is_tv_ho = do_tv_heldout && rl_tv_is_heldout_lane(g, games);
    const bool is_nonhero = (hero_mask_tb != nullptr) && (hero_mask_tb[idx] == 0U);
    if (!is_tv_ho && !is_nonhero) {
        return;
    }
    if (hlgauss_mask_tb != nullptr) {
        hlgauss_mask_tb[idx] = 0.0F;
    }
    if (rank4_soft_tb16 != nullptr) {
        float* dst = rank4_soft_tb16 + static_cast<Sz>(idx) * 16U;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            dst[k] = 0.0F;
        }
    }
    if (chosen_idx_tb != nullptr && is_nonhero) {
        chosen_idx_tb[idx] = 255U;
    }
}

__global__ void __launch_bounds__(256, 4) v72_mask_nonhero_actor_aux_kernel(
    RlMaskNonHeroActorAuxArgs a
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = a.horizon * a.games;
    if (idx >= total || a.hero_mask_tb == nullptr || a.hero_mask_tb[idx] != 0U) {
        return;
    }
    const Sz idx_u = static_cast<Sz>(idx);
    if (a.b1_rows_tb4 != nullptr) {
        float* r = a.b1_rows_tb4 + idx_u * 4U;
        r[0] = r[1] = r[2] = r[3] = 0.0F;
    }
    if (a.b1_cols_tb37 != nullptr) {
        float* c = a.b1_cols_tb37 + idx_u * 37U;
        for (int k = 0; k < 37; ++k) {
            c[k] = 0.0F;
        }
    }
    if (a.b1_counts_tb148 != nullptr) {
        float* t = a.b1_counts_tb148 + idx_u * 148U;
        for (int k = 0; k < 148; ++k) {
            t[k] = 0.0F;
        }
    }
    if (a.b2_wait_tb102 != nullptr) {
        float* bw = a.b2_wait_tb102 + idx_u * 102U;
        for (int k = 0; k < 102; ++k) {
            bw[k] = -1.0F;
        }
    }
    if (a.b2_danger_tb102 != nullptr) {
        float* bd = a.b2_danger_tb102 + idx_u * 102U;
        for (int k = 0; k < 102; ++k) {
            bd[k] = -1.0F;
        }
    }
    if (a.rank4_soft_tb16 != nullptr) {
        float* rk = a.rank4_soft_tb16 + idx_u * 16U;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            rk[k] = 0.0F;
        }
    }
    if (a.hlgauss_mask_tb != nullptr) {
        a.hlgauss_mask_tb[idx] = 0.0F;
    }
}

__global__ void __launch_bounds__(256, 4) v72_count_hero_per_tick_kernel(CountHeroPerTickArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint8_t* row = a.hero_mask_tb + static_cast<Sz>(t) * static_cast<Sz>(a.games);
    U32 cnt = 0U;
    for (int g = tid; g < a.games; g += 256) {
        cnt += (row[g] != 0U) ? 1U : 0U;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cnt += __shfl_down_sync(kFullMask, cnt, off);
    }
    __shared__ U32 s_warp[8];
    if ((tid & 31) == 0) {
        s_warp[tid >> 5] = cnt;
    }
    __syncthreads();
    if (tid == 0) {
        a.hero_cnt_t_out[t] = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4] +
            s_warp[5] + s_warp[6] + s_warp[7];
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_accum_decoupled_cstar_kernel(
    RlDecoupledCstarArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    const int total = a.horizon * a.games;
    if (idx >= total) {
        return;
    }
    if ((a.valid_tb != nullptr && a.valid_tb[idx] == 0U) ||
        (a.hero_mask_tb != nullptr && a.hero_mask_tb[idx] == 0U)) {
        return;
    }
    const int lc = static_cast<int>(a.lc_tb[idx]);
    const int chosen = static_cast<int>(a.chosen_idx_tb[idx]);
    if (lc < 2 || chosen < 0 || chosen >= lc) {
        return;
    }
    const int t = idx / a.games;
    const int g = idx - t * a.games;
    const Sz cand_base =
        static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets_tb[idx]);

    float old_p_sum = 0.0F;
    float q_weighted = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float p = expf(a.old_logp_tc[cand_base + static_cast<Sz>(k)]);
        old_p_sum += p;
        q_weighted += p * a.q_priv_tc[cand_base + static_cast<Sz>(k)];
    }
    old_p_sum = warp_sum(old_p_sum);
    q_weighted = warp_sum(q_weighted);
    const float inv_p_sum = (old_p_sum > 1.0e-30F) ? (1.0F / old_p_sum) : 0.0F;
    const float b_q = q_weighted * inv_p_sum;

    // Action-independent V_state baseline eliminates the +0.50 pure-noise PrivQ c* bias.
    float v_state = 0.0F;
    if (a.v_rk4_act_tb4 != nullptr) {
        const bool has_lane_lam = (a.lane_lambda_b != nullptr);
        const float lam = has_lane_lam ? a.lane_lambda_b[g] : a.uma_lambda;
        const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);
        const float* vr = a.v_rk4_act_tb4 + static_cast<Sz>(idx) * 4U;
        v_state = vr[0] * pv.u[0] + vr[1] * pv.u[1] + vr[2] * pv.u[2] + vr[3] * pv.u[3];
    }
    const float a_scale = (a.adv_scale > 0.0F) ? a.adv_scale : 1.0F;
    const float adv_state = (a.adv_tb[idx] + a.v_exp_tb[idx] - v_state) * a_scale;

    float sum_g_cv = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float p = expf(a.old_logp_tc[cand_base + static_cast<Sz>(k)]) * inv_p_sum;
        float a_q = (a.q_priv_tc[cand_base + static_cast<Sz>(k)] - b_q) * a_scale;
        if (a.adv_clip > 0.0F) {
            a_q = fminf(a.adv_clip, fmaxf(-a.adv_clip, a_q));
        }
        float g_cv_lp = -p * a_q;
        if (k == chosen) {
            g_cv_lp += a_q;
        }
        sum_g_cv += g_cv_lp;
    }
    sum_g_cv = warp_sum(sum_g_cv);

    float dot_neg_uv = 0.0F;
    float dot_vv = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float p = expf(a.old_logp_tc[cand_base + static_cast<Sz>(k)]) * inv_p_sum;
        float a_q = (a.q_priv_tc[cand_base + static_cast<Sz>(k)] - b_q) * a_scale;
        if (a.adv_clip > 0.0F) {
            a_q = fminf(a.adv_clip, fmaxf(-a.adv_clip, a_q));
        }
        float g_cv_lp = -p * a_q;
        if (k == chosen) {
            g_cv_lp += a_q;
        }
        const float u_est = -adv_state * (((k == chosen) ? 1.0F : 0.0F) - p);
        const float v_a = g_cv_lp - p * sum_g_cv;
        dot_neg_uv += (-u_est) * v_a;
        dot_vv += v_a * v_a;
    }
    dot_neg_uv = warp_sum(dot_neg_uv);
    dot_vv = warp_sum(dot_vv);

    if (lane == 0) {
        const int cat = (a.cat_win_tb != nullptr) ? static_cast<int>(a.cat_win_tb[idx] & 3U) : 0;
        atomicAdd(&a.cstar_stats8_out[cat], dot_neg_uv);
        atomicAdd(&a.cstar_stats8_out[4 + cat], dot_vv);
    }
}

}  // namespace hydra3::v72
