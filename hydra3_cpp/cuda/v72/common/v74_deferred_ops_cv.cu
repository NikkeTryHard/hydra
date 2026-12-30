#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v74_deferred_ops.hpp"
#include "v74_deferred_ops_detail.cuh"

namespace hydra3::v72 {
using namespace v74_detail;

__global__ void __launch_bounds__(kThreads, 6) v74_vr3_opp_cv_4cat_kernel(Vr3OppCv4CatArgs a) {
    const int tid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int g = tid >> 2;
    const int c = tid & 3;
    const bool active_g = (g < a.games);

    const float raw_w = sel4(c, a.w_opp_cat4[0], a.w_opp_cat4[1], a.w_opp_cat4[2], a.w_opp_cat4[3]);
    const float w_c = a.clamp_weights_01 ? fminf(1.0F, fmaxf(0.0F, raw_w)) : raw_w;
    const float eff_gamma = fminf(1.0F, fmaxf(0.0F, a.gamma_chance));
    const float decay = a.gamma * a.gae_lambda;
    const bool use_vgrp = (a.vgrp_keep < 0.999999F);
    const bool use_c_inter = (!use_vgrp) && (fabsf(a.c_inter - 1.0F) > 1.0e-6F);
    const bool use_rel = (a.v_exp4_rel_tb != nullptr && a.q_chosen4_rel_tb != nullptr);
    const bool use_abs = (!use_rel) && (a.opp_diff_abs_tb4 != nullptr);
    const Sz b_sz = static_cast<Sz>(a.games);

    Reg4 tr{};
    Reg4 ar{};
    for (int t = a.horizon - 1; t >= 0; --t) {
        float contrib = 0.0F;
        bool write_adv = false;
        Sz idx = 0U;

        if (active_g) {
            idx = static_cast<Sz>(t) * b_sz + static_cast<Sz>(g);
            if (a.valid_tb != nullptr && a.valid_tb[idx] == 0U) {
                if (a.opp_trace_out_tb4 != nullptr) {
                    a.opp_trace_out_tb4[idx * 4U + static_cast<Sz>(c)] = 0.0F;
                }
            } else {
                const bool is_term = (a.term_done_tb != nullptr) && (a.term_done_tb[idx] != 0U);
                const bool is_kyoku = (a.kyoku_done_tb != nullptr) && (a.kyoku_done_tb[idx] != 0U);
                apply_kyoku_boundary(
                    is_term,
                    is_kyoku,
                    use_vgrp,
                    use_c_inter,
                    a.vgrp_keep,
                    a.c_inter,
                    tr,
                    ar
                );
                const int act = static_cast<int>(a.actor_seat_tb[idx]) & 3;
                const int step_cat =
                    (a.cat_win_tb != nullptr) ? (static_cast<int>(a.cat_win_tb[idx]) & 3) : 0;
                const bool lc_ok = (a.legal_count_tb == nullptr) || (a.legal_count_tb[idx] >= 2U);
                if (step_cat == c && lc_ok) {
                    const Sz base4 = idx * 4U;
                    if (use_rel) {
                        const float r1 =
                            a.v_exp4_rel_tb[base4 + 1U] - a.q_chosen4_rel_tb[base4 + 1U];
                        const float r2 =
                            a.v_exp4_rel_tb[base4 + 2U] - a.q_chosen4_rel_tb[base4 + 2U];
                        const float r3 =
                            a.v_exp4_rel_tb[base4 + 3U] - a.q_chosen4_rel_tb[base4 + 3U];
                        ar.add(
                            (act == 0) ? 0.0F : ((act == 3) ? r1 : ((act == 2) ? r2 : r3)),
                            (act == 1) ? 0.0F : ((act == 0) ? r1 : ((act == 3) ? r2 : r3)),
                            (act == 2) ? 0.0F : ((act == 1) ? r1 : ((act == 0) ? r2 : r3)),
                            (act == 3) ? 0.0F : ((act == 2) ? r1 : ((act == 1) ? r2 : r3))
                        );
                    } else if (use_abs) {
                        ar.add(
                            (act == 0) ? 0.0F : a.opp_diff_abs_tb4[base4 + 0U],
                            (act == 1) ? 0.0F : a.opp_diff_abs_tb4[base4 + 1U],
                            (act == 2) ? 0.0F : a.opp_diff_abs_tb4[base4 + 2U],
                            (act == 3) ? 0.0F : a.opp_diff_abs_tb4[base4 + 3U]
                        );
                    }
                }
                const float x_c = ar.get(act) + decay * tr.get(act);
                tr.set(act, x_c);
                ar.set(act, 0.0F);
                if (a.opp_trace_out_tb4 != nullptr) {
                    a.opp_trace_out_tb4[idx * 4U + static_cast<Sz>(c)] = x_c;
                }
                contrib = w_c * x_c;
                write_adv = (c == 0) && (a.adv_io_tb != nullptr) &&
                    ((a.hero_mask_tb == nullptr) || (a.hero_mask_tb[idx] != 0U));
            }
        }
        contrib += __shfl_xor_sync(kFullMask, contrib, 1);
        contrib += __shfl_xor_sync(kFullMask, contrib, 2);
        if (write_adv) {
            a.adv_io_tb[idx] += eff_gamma * contrib;
        }
    }
}

__global__ void __launch_bounds__(kThreads, 6) v74_draw_cv37_trace_kernel(Vr3DrawCv37TraceArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch) {
        return;
    }
    const Sz b_sz = static_cast<Sz>(b);
    const int obs = static_cast<int>(a.obs_tile37_b[b]);
    const int seat = static_cast<int>(a.draw_seat_b[b]);
    float p0 = 0.0F;
    float p1 = 0.0F;
    Reg4 m{};
    if (!draw_cv37_wall_mean(
            a.d_hat_b37_4,
            a.u37_b37,
            obs,
            seat,
            a.draw_valid_b[b],
            b_sz,
            lane,
            p0,
            p1,
            m
        )) {
        if (lane < 4 && a.delta_out_b4 != nullptr) {
            a.delta_out_b4[b_sz * 4U + static_cast<Sz>(lane)] = 0.0F;
        }
        if (lane < 8 && a.split_own_opp_out_b4x2 != nullptr) {
            a.split_own_opp_out_b4x2[b_sz * 8U + static_cast<Sz>(lane)] = 0.0F;
        }
        return;
    }
    if (lane < 4) {
        const Sz obs_off = (b_sz * static_cast<Sz>(kV74DrawCvTiles) + static_cast<Sz>(obs)) * 4U;
        const int s_act =
            (a.actor_seat_b != nullptr) ? (static_cast<int>(a.actor_seat_b[b]) & 3) : 0;
        const int rel = (a.actor_seat_b != nullptr) ? ((lane - s_act) & 3) : lane;
        const float val = a.d_hat_b37_4[obs_off + static_cast<Sz>(rel)] - m.get(rel);
        if (a.delta_out_b4 != nullptr) {
            a.delta_out_b4[b_sz * 4U + static_cast<Sz>(lane)] = val;
        }
        if (a.split_own_opp_out_b4x2 != nullptr) {
            const bool is_own = (lane == seat);
            const Sz out_off = (b_sz * 4U + static_cast<Sz>(lane)) * 2U;
            a.split_own_opp_out_b4x2[out_off + 0U] = is_own ? val : 0.0F;
            a.split_own_opp_out_b4x2[out_off + 1U] = is_own ? 0.0F : val;
        }
    }
}

__global__ void __launch_bounds__(kThreads, 6) v74_draw_cv37_loss_bwd_kernel(
    Vr3DrawCv37LossBwdArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch) {
        return;
    }
    const Sz b_sz = static_cast<Sz>(b);
    const Sz d_base = b_sz * static_cast<Sz>(kV74DrawCvTiles) * 4U;
    const Sz off0 = d_base + static_cast<Sz>(lane) * 4U;
    const Sz off1 = d_base + static_cast<Sz>(lane + 32) * 4U;
    const int obs = static_cast<int>(a.obs_tile37_b[b]);
    const int seat = static_cast<int>(a.draw_seat_b[b]);
    float p0 = 0.0F;
    float p1 = 0.0F;
    Reg4 m{};
    if (!draw_cv37_wall_mean(
            a.d_hat_b37_4,
            a.u37_b37,
            obs,
            seat,
            a.draw_valid_b[b],
            b_sz,
            lane,
            p0,
            p1,
            m
        )) {
        for (Sz r = 0U; r < 4U; ++r) {
            a.d_d_hat_out[off0 + r] = 0.0F;
            if (lane < 5) {
                a.d_d_hat_out[off1 + r] = 0.0F;
            }
        }
        return;
    }

    const Sz obs_off = d_base + static_cast<Sz>(obs) * 4U;
    const Sz t_off = b_sz * 4U;
    const float e0 = (a.d_hat_b37_4[obs_off + 0U] - m.v0) - a.target_dv4_b4[t_off + 0U];
    const float e1 = (a.d_hat_b37_4[obs_off + 1U] - m.v1) - a.target_dv4_b4[t_off + 1U];
    const float e2 = (a.d_hat_b37_4[obs_off + 2U] - m.v2) - a.target_dv4_b4[t_off + 2U];
    const float e3 = (a.d_hat_b37_4[obs_off + 3U] - m.v3) - a.target_dv4_b4[t_off + 3U];
    const float sc = a.weight * a.loss_scale;
    const float sc_q = 0.25F * sc;
    const float gw = fmaxf(a.gauge_weight, 0.0F);
    const float g0 = huber_grad(e0, a.huber_delta);
    const float g1 = huber_grad(e1, a.huber_delta);
    const float g2 = huber_grad(e2, a.huber_delta);
    const float g3 = huber_grad(e3, a.huber_delta);
    const float ind0 = (lane == obs) ? 1.0F : 0.0F;
    a.d_d_hat_out[off0 + 0U] = sc_q * (g0 * (ind0 - p0) + gw * m.v0 * p0);
    a.d_d_hat_out[off0 + 1U] = sc_q * (g1 * (ind0 - p0) + gw * m.v1 * p0);
    a.d_d_hat_out[off0 + 2U] = sc_q * (g2 * (ind0 - p0) + gw * m.v2 * p0);
    a.d_d_hat_out[off0 + 3U] = sc_q * (g3 * (ind0 - p0) + gw * m.v3 * p0);
    if (lane < 5) {
        const float ind1 = ((lane + 32) == obs) ? 1.0F : 0.0F;
        a.d_d_hat_out[off1 + 0U] = sc_q * (g0 * (ind1 - p1) + gw * m.v0 * p1);
        a.d_d_hat_out[off1 + 1U] = sc_q * (g1 * (ind1 - p1) + gw * m.v1 * p1);
        a.d_d_hat_out[off1 + 2U] = sc_q * (g2 * (ind1 - p1) + gw * m.v2 * p1);
        a.d_d_hat_out[off1 + 3U] = sc_q * (g3 * (ind1 - p1) + gw * m.v3 * p1);
    }
    if (lane == 0 && a.loss_out2 != nullptr) {
        const float l_main = 0.25F *
            (huber_loss(e0, a.huber_delta) + huber_loss(e1, a.huber_delta) +
             huber_loss(e2, a.huber_delta) + huber_loss(e3, a.huber_delta));
        const float l_gauge = gw * 0.125F * (m.v0 * m.v0 + m.v1 * m.v1 + m.v2 * m.v2 + m.v3 * m.v3);
        atomicAdd(&a.loss_out2[0], sc * (l_main + l_gauge));
        atomicAdd(&a.loss_out2[1], 1.0F);
    }
}

}  // namespace hydra3::v72
