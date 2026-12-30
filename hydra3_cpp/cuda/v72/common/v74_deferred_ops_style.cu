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

__global__ void __launch_bounds__(256, 4) v74_multi_util_payoffs_kernel(A4MultiUtilPayoffArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const bool do_sample = (a.reset_mask_opt == nullptr) || (a.reset_mask_opt[g] != 0U);
    const Sz g_sz = static_cast<Sz>(g);
    std::uint8_t lane_pid = 0U;
    if (!a.per_seat) {
        if (a.profile_id_in != nullptr) {
            lane_pid = a.profile_id_in[g];
        } else if (do_sample) {
            const float u = philox_uniform_open(
                0xA400U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            lane_pid = sample_util_profile(u, a.profile_probs);
        } else if (a.profile_id_out != nullptr) {
            lane_pid = a.profile_id_out[g];
        }
        if (a.profile_id_out != nullptr) {
            a.profile_id_out[g] = lane_pid;
        }
    }
    for (int s = 0; s < 4; ++s) {
        std::uint8_t pid = lane_pid;
        if (a.per_seat) {
            const Sz ps_idx = g_sz * 4U + static_cast<Sz>(s);
            if (a.profile_id_in != nullptr) {
                pid = a.profile_id_in[ps_idx];
            } else if (do_sample) {
                const float u = philox_uniform_open(
                    static_cast<U32>(0xA400 + s),
                    static_cast<U32>(g),
                    a.rng_step,
                    a.rng_stream_id,
                    a.rng_seed
                );
                pid = sample_util_profile(u, a.profile_probs);
            } else if (a.profile_id_out != nullptr) {
                pid = a.profile_id_out[ps_idx];
            }
            if (a.profile_id_out != nullptr) {
                a.profile_id_out[ps_idx] = pid;
            }
        }
        const V72PayoffVec pv =
            v74_util_profile_payoff(static_cast<V74UtilProfile>(pid), a.uma_lambda);
        if (a.u4_out_b4x4 != nullptr) {
            const Sz off = (g_sz * 4U + static_cast<Sz>(s)) * 4U;
            a.u4_out_b4x4[off + 0U] = pv.u[0];
            a.u4_out_b4x4[off + 1U] = pv.u[1];
            a.u4_out_b4x4[off + 2U] = pv.u[2];
            a.u4_out_b4x4[off + 3U] = pv.u[3];
        }
        if (s == 0 && a.u4_lane_out_b4 != nullptr) {
            a.u4_lane_out_b4[g_sz * 4U + 0U] = pv.u[0];
            a.u4_lane_out_b4[g_sz * 4U + 1U] = pv.u[1];
            a.u4_lane_out_b4[g_sz * 4U + 2U] = pv.u[2];
            a.u4_lane_out_b4[g_sz * 4U + 3U] = pv.u[3];
        }
        if (a.term_rank4_abs_opt != nullptr && a.term_payoff_out_b4 != nullptr) {
            const int rk = static_cast<int>(a.term_rank4_abs_opt[g_sz * 4U + static_cast<Sz>(s)]);
            const int rk_c = (rk > 3) ? 3 : rk;
            a.term_payoff_out_b4[g_sz * 4U + static_cast<Sz>(s)] =
                sel4(rk_c, pv.u[0], pv.u[1], pv.u[2], pv.u[3]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v74_style_shaping_step_kernel(StyleShapingBonusArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= a.horizon * a.games || a.bonus4_out_tb4 == nullptr) {
        return;
    }
    const Sz u_idx = static_cast<Sz>(idx);
    const Sz base4 = u_idx * 4U;
    const Reg4 b = (a.valid_tb == nullptr || a.valid_tb[u_idx] != 0U)
        ? compute_step_style_bonus4(a, base4)
        : Reg4{};
    a.bonus4_out_tb4[base4 + 0U] = b.v0;
    a.bonus4_out_tb4[base4 + 1U] = b.v1;
    a.bonus4_out_tb4[base4 + 2U] = b.v2;
    a.bonus4_out_tb4[base4 + 3U] = b.v3;
}

__global__ void __launch_bounds__(kThreads, 6) v74_style_shaping_trace_kernel(
    StyleShapingBonusArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const Sz b_sz = static_cast<Sz>(a.games);
    const float gl = a.gamma * a.gae_lambda;
    const bool use_vgrp = (a.vgrp_keep < 0.999999F);
    const bool use_c_inter = (!use_vgrp) && (fabsf(a.c_inter - 1.0F) > 1.0e-6F);
    Reg4 gae{};
    Reg4 ar{};
    for (int t = a.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b_sz + static_cast<Sz>(g);
        const Sz base4 = idx * 4U;
        if (a.valid_tb != nullptr && a.valid_tb[idx] == 0U) {
            if (a.bonus4_out_tb4 != nullptr) {
                for (Sz r = 0U; r < 4U; ++r) {
                    a.bonus4_out_tb4[base4 + r] = 0.0F;
                }
            }
            if (a.adv_bonus_out_tb != nullptr) {
                a.adv_bonus_out_tb[idx] = 0.0F;
            }
            continue;
        }
        const bool is_term = (a.term_done_tb != nullptr) && (a.term_done_tb[idx] != 0U);
        const bool is_kyoku = (a.kyoku_done_tb != nullptr) && (a.kyoku_done_tb[idx] != 0U);
        apply_kyoku_boundary(
            is_term,
            is_kyoku,
            use_vgrp,
            use_c_inter,
            a.vgrp_keep,
            a.c_inter,
            gae,
            ar
        );
        const Reg4 b = compute_step_style_bonus4(a, base4);
        if (a.bonus4_out_tb4 != nullptr) {
            a.bonus4_out_tb4[base4 + 0U] = b.v0;
            a.bonus4_out_tb4[base4 + 1U] = b.v1;
            a.bonus4_out_tb4[base4 + 2U] = b.v2;
            a.bonus4_out_tb4[base4 + 3U] = b.v3;
        }
        ar.add(b.v0, b.v1, b.v2, b.v3);
        const int act = static_cast<int>(a.actor_seat_tb[idx]) & 3;
        const float trace = ar.get(act) + gl * gae.get(act);
        gae.set(act, trace);
        ar.set(act, 0.0F);
        if (a.adv_bonus_out_tb != nullptr) {
            a.adv_bonus_out_tb[idx] = trace;
        }
        if (a.adv_io_tb != nullptr && (a.hero_mask_tb == nullptr || a.hero_mask_tb[idx] != 0U)) {
            a.adv_io_tb[idx] += trace;
        }
    }
}

}  // namespace hydra3::v72
