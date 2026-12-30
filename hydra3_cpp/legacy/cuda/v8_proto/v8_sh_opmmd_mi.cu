#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_swar_48b_common.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr int kOpMmdThreads = 128;
constexpr int kMaxModelsWarp = 32;

__device__ __forceinline__ float om_warp_sum_f32(float val) noexcept {
    for (int off = 16; off >= 1; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, off);
    }
    return val;
}

__device__ __forceinline__ float om_warp_max_f32(float val) noexcept {
    for (int off = 16; off >= 1; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, off));
    }
    return val;
}

__device__ __forceinline__ void opmmd_mirror_step(
    int n,
    const float* pi_cur,
    const float* prior,
    const float* grad,
    float sign,
    float eta,
    float kl_reg,
    float* pi_out
) noexcept {
    const float denom = 1.0f + eta * kl_reg;
    float max_l = -1.0e30f;
    for (int i = 0; i < n; ++i) {
        const float lp = logf(fmaxf(pi_cur[i], 1.0e-12f));
        const float lt = logf(fmaxf(prior[i], 1.0e-12f));
        const float z = (lp + eta * kl_reg * lt + sign * eta * grad[i]) / denom;
        pi_out[i] = z;
        max_l = fmaxf(max_l, z);
    }
    float z_sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        pi_out[i] = expf(pi_out[i] - max_l);
        z_sum += pi_out[i];
    }
    const float inv_z = 1.0f / fmaxf(z_sum, 1.0e-30f);
    for (int i = 0; i < n; ++i) {
        pi_out[i] *= inv_z;
    }
}

}  // namespace

// Kernel 9: SMEM 8x8 Joint Sequence-Form SH-OPMMD-VR / Local No-Swap-CE / 2-Fold Cross-Fit.
// 1 CTA (128 threads) per subgame, ~1,120 B SMEM (<= 5,120 B cap), <= 48 regs, STACK: 0!
__global__ __launch_bounds__(kOpMmdThreads, 8) void v8_sh_opmmd_vr_noswap_ce_kernel(
    ShOpmmdConfig cfg,
    ShOpmmdViews views
) {
    __shared__ float s_pay[kShOpmmdMaxActions * kShOpmmdMaxActions];
    __shared__ float s_fold0[kShOpmmdMaxActions * kShOpmmdMaxActions];
    __shared__ float s_fold1[kShOpmmdMaxActions * kShOpmmdMaxActions];
    __shared__ float s_prior_a[kShOpmmdMaxActions];
    __shared__ float s_prior_c[kShOpmmdMaxActions];
    __shared__ float s_pi_a[kShOpmmdMaxActions];
    __shared__ float s_pi_c[kShOpmmdMaxActions];
    __shared__ float s_mid_a[kShOpmmdMaxActions];
    __shared__ float s_mid_c[kShOpmmdMaxActions];
    __shared__ float s_avg_a[kShOpmmdMaxActions];
    __shared__ float s_avg_c[kShOpmmdMaxActions];
    __shared__ float s_ga[kShOpmmdMaxActions];
    __shared__ float s_gc[kShOpmmdMaxActions];

    detail::pdl_wait_dependents();
    const int sg = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (sg >= cfg.num_subgames) {
        return;
    }

    const int na = (cfg.num_actions_a > kShOpmmdMaxActions)
        ? kShOpmmdMaxActions
        : ((cfg.num_actions_a > 0) ? cfg.num_actions_a : 1);
    const int nc = (cfg.num_actions_c > kShOpmmdMaxActions)
        ? kShOpmmdMaxActions
        : ((cfg.num_actions_c > 0) ? cfg.num_actions_c : 1);
    const int ac_stride = cfg.num_actions_a * cfg.num_actions_c;
    const std::size_t pay_base = static_cast<std::size_t>(sg) * static_cast<std::size_t>(ac_stride);

    // Load payoff matrix (plus optional fold-1 particle split and VR Layer-0 Q control variate).
    const bool use_2fold = cfg.cross_fit_2fold && (views.payoff_fold1_ac_opt != nullptr);
    if (tid < na * nc) {
        const int a = tid / nc;
        const int c = tid - a * nc;
        const std::size_t idx = pay_base + static_cast<std::size_t>(a * cfg.num_actions_c + c);
        float u0 = views.payoff_ac[idx];
        float u1 = use_2fold ? views.payoff_fold1_ac_opt[idx] : u0;
        if (views.control_variate_opt != nullptr) {
            const float cv = views.control_variate_opt[idx];
            u0 = 0.5f * (u0 + cv);
            u1 = 0.5f * (u1 + cv);
        }
        s_fold0[a * kShOpmmdMaxActions + c] = u0;
        s_fold1[a * kShOpmmdMaxActions + c] = u1;
        s_pay[a * kShOpmmdMaxActions + c] = use_2fold ? (0.5f * (u0 + u1)) : u0;
    }

    // Load & normalize priors into SMEM.
    if (tid == 0) {
        float sa = 0.0f;
        for (int a = 0; a < na; ++a) {
            const float pa = (views.prior_a != nullptr)
                ? fmaxf(
                      views.prior_a
                          [static_cast<std::size_t>(sg) *
                               static_cast<std::size_t>(cfg.num_actions_a) +
                           static_cast<std::size_t>(a)],
                      1.0e-7f
                  )
                : 1.0f;
            s_prior_a[a] = pa;
            sa += pa;
        }
        const float inv_sa = 1.0f / fmaxf(sa, 1.0e-30f);
        for (int a = 0; a < na; ++a) {
            s_prior_a[a] *= inv_sa;
            s_pi_a[a] = s_prior_a[a];
            s_avg_a[a] = 0.0f;
        }

        float sc = 0.0f;
        for (int c = 0; c < nc; ++c) {
            const float pc = (views.prior_c != nullptr)
                ? fmaxf(
                      views.prior_c
                          [static_cast<std::size_t>(sg) *
                               static_cast<std::size_t>(cfg.num_actions_c) +
                           static_cast<std::size_t>(c)],
                      1.0e-7f
                  )
                : 1.0f;
            s_prior_c[c] = pc;
            sc += pc;
        }
        const float inv_sc = 1.0f / fmaxf(sc, 1.0e-30f);
        for (int c = 0; c < nc; ++c) {
            s_prior_c[c] *= inv_sc;
            s_pi_c[c] = s_prior_c[c];
            s_avg_c[c] = 0.0f;
        }
    }
    __syncthreads();

    // Optimistic Extragradient Magnetic Mirror Descent (OP-MMD) inside SMEM.
    // When payoff_fold1_ac_opt is supplied with cross_fit_2fold=true, alternate genuine
    // 2-fold particle-split payoff matrices; otherwise evaluate unmodified s_pay.
    const int n_iters = (cfg.num_iters > 0) ? cfg.num_iters : 1;
    const float eta = fmaxf(cfg.eta, 1.0e-4f);
    const float kl_reg = fmaxf(cfg.kl_reg, 0.0f);

    if (tid == 0) {
        float w_tot = 0.0f;
        for (int it = 0; it < n_iters; ++it) {
            const float* u_mat = use_2fold ? (((it & 1) == 0) ? s_fold0 : s_fold1) : s_pay;

            // Step 1: gradients at (pi_a, pi_c) -> midpoint (mid_a, mid_c).
            for (int a = 0; a < na; ++a) {
                float ga = 0.0f;
                for (int c = 0; c < nc; ++c) {
                    ga += u_mat[a * kShOpmmdMaxActions + c] * s_pi_c[c];
                }
                s_ga[a] = ga;
            }
            for (int c = 0; c < nc; ++c) {
                float gc = 0.0f;
                for (int a = 0; a < na; ++a) {
                    gc += u_mat[a * kShOpmmdMaxActions + c] * s_pi_a[a];
                }
                s_gc[c] = gc;
            }
            opmmd_mirror_step(na, s_pi_a, s_prior_a, s_ga, +1.0f, eta, kl_reg, s_mid_a);
            opmmd_mirror_step(nc, s_pi_c, s_prior_c, s_gc, -1.0f, eta, kl_reg, s_mid_c);

            // Step 2: optimistic extragradient at midpoint (mid_a, mid_c) -> next (pi_a, pi_c).
            for (int a = 0; a < na; ++a) {
                float ga = 0.0f;
                for (int c = 0; c < nc; ++c) {
                    ga += u_mat[a * kShOpmmdMaxActions + c] * s_mid_c[c];
                }
                s_ga[a] = ga;
            }
            for (int c = 0; c < nc; ++c) {
                float gc = 0.0f;
                for (int a = 0; a < na; ++a) {
                    gc += u_mat[a * kShOpmmdMaxActions + c] * s_mid_a[a];
                }
                s_gc[c] = gc;
            }
            opmmd_mirror_step(na, s_pi_a, s_prior_a, s_ga, +1.0f, eta, kl_reg, s_pi_a);
            opmmd_mirror_step(nc, s_pi_c, s_prior_c, s_gc, -1.0f, eta, kl_reg, s_pi_c);

            const float w_it = static_cast<float>(it + 1);
            w_tot += w_it;
            for (int a = 0; a < na; ++a) {
                s_avg_a[a] += w_it * s_mid_a[a];
            }
            for (int c = 0; c < nc; ++c) {
                s_avg_c[c] += w_it * s_mid_c[c];
            }
        }

        const float inv_w = 1.0f / fmaxf(w_tot, 1.0e-30f);
        for (int a = 0; a < na; ++a) {
            s_avg_a[a] *= inv_w;
        }
        for (int c = 0; c < nc; ++c) {
            s_avg_c[c] *= inv_w;
        }

        // Exact final value + local Blum-Mansour swap regret against s_avg_c.
        float best_ev = -1.0e30f;
        float val = 0.0f;
        for (int a = 0; a < na; ++a) {
            float ev_a = 0.0f;
            for (int c = 0; c < nc; ++c) {
                ev_a += s_pay[a * kShOpmmdMaxActions + c] * s_avg_c[c];
            }
            s_ga[a] = ev_a;
            best_ev = fmaxf(best_ev, ev_a);
            val += s_avg_a[a] * ev_a;
        }
        float swap_reg = 0.0f;
        for (int a = 0; a < na; ++a) {
            swap_reg += s_avg_a[a] * fmaxf(0.0f, best_ev - s_ga[a]);
        }

        if (views.value_out != nullptr) {
            views.value_out[sg] = val;
        }
        if (views.swap_regret_out != nullptr) {
            views.swap_regret_out[sg] = swap_reg;
        }
    }
    __syncthreads();

    if (tid < na && views.policy_a_out != nullptr) {
        views.policy_a_out
            [static_cast<std::size_t>(sg) * static_cast<std::size_t>(cfg.num_actions_a) +
             static_cast<std::size_t>(tid)] = s_avg_a[tid];
    }
    if (tid < nc && views.policy_c_out != nullptr) {
        views.policy_c_out
            [static_cast<std::size_t>(sg) * static_cast<std::size_t>(cfg.num_actions_c) +
             static_cast<std::size_t>(tid)] = s_avg_c[tid];
    }
    detail::pdl_launch_dependents();
}

// Kernel 10: Blahut-Arimoto Minimax-KL Mutual-Information Pooling (Anti-Reverse-Tell).
// 1 warp per node (4 nodes per 128-thread CTA) -> EXACT 0 B SMEM, <= 32 regs, STACK: 0!
__global__ __launch_bounds__(kOpMmdThreads, 10) void v8_blahut_arimoto_mi_pool_kernel(
    BlahutMiConfig cfg,
    BlahutMiViews views
) {
    detail::pdl_wait_dependents();
    const int wid = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int node = static_cast<int>(blockIdx.x) * 4 + wid;
    if (node >= cfg.num_nodes || cfg.num_models <= 0 || cfg.num_actions <= 0) {
        return;
    }

    const int n_m = (cfg.num_models > kMaxModelsWarp) ? kMaxModelsWarp : cfg.num_models;
    const int n_a = (cfg.num_actions > kShOpmmdMaxActions) ? kShOpmmdMaxActions : cfg.num_actions;
    const float eps = fmaxf(cfg.eps, 1.0e-12f);
    const std::size_t w_base =
        static_cast<std::size_t>(node) * static_cast<std::size_t>(cfg.num_models);
    const std::size_t p_base = static_cast<std::size_t>(node) *
        static_cast<std::size_t>(cfg.num_models) * static_cast<std::size_t>(cfg.num_actions);

    // Lane m in [0..n_m-1] owns model weight w_m; lane a in [0..n_a-1] owns pooled q_a.
    float w_m = 0.0f;
    if (lane < n_m) {
        w_m = (views.model_weights_m != nullptr)
            ? fmaxf(views.model_weights_m[w_base + static_cast<std::size_t>(lane)], eps)
            : 1.0f;
    }
    const float w_sum0 = fmaxf(om_warp_sum_f32(w_m), 1.0e-30f);
    if (lane < n_m) {
        w_m /= w_sum0;
    }

    float q_a = 0.0f;
    const int iters = (cfg.num_iters >= 0) ? cfg.num_iters : 0;
    for (int it = 0; it <= iters; ++it) {
        // Compute marginal pooled policy q_a = sum_m w_m * p_m(a) for lane < n_a.
        float q_acc = 0.0f;
        for (int m = 0; m < n_m; ++m) {
            const float wm = __shfl_sync(0xFFFFFFFFU, w_m, m);
            if (lane < n_a) {
                const std::size_t idx =
                    p_base + static_cast<std::size_t>(m * cfg.num_actions + lane);
                q_acc += wm * fmaxf(views.model_policies_ma[idx], 0.0f);
            }
        }
        const float q_sum = fmaxf(om_warp_sum_f32((lane < n_a) ? q_acc : 0.0f), 1.0e-30f);
        q_a = (lane < n_a) ? (q_acc / q_sum) : 0.0f;

        if (it == iters) {
            break;
        }

        // Compute KL(p_m || q) for lane m < n_m and apply Blahut-Arimoto multiplicative step.
        float kl_m = 0.0f;
        for (int a = 0; a < n_a; ++a) {
            const float qa = fmaxf(__shfl_sync(0xFFFFFFFFU, q_a, a), eps);
            if (lane < n_m) {
                const std::size_t idx =
                    p_base + static_cast<std::size_t>(lane * cfg.num_actions + a);
                const float pma = fmaxf(views.model_policies_ma[idx], 0.0f);
                if (pma > eps) {
                    kl_m += pma * logf(pma / qa);
                }
            }
        }
        const float max_kl = om_warp_max_f32((lane < n_m) ? kl_m : -1.0e30f);
        float w_next = (lane < n_m) ? (w_m * expf(kl_m - max_kl)) : 0.0f;
        const float w_norm = fmaxf(om_warp_sum_f32(w_next), 1.0e-30f);
        if (lane < n_m) {
            w_m = w_next / w_norm;
        }
    }

    // Final exact mutual information I(M; A) = sum_m w_m * KL(p_m || q) in nats.
    float kl_final = 0.0f;
    for (int a = 0; a < n_a; ++a) {
        const float qa = fmaxf(__shfl_sync(0xFFFFFFFFU, q_a, a), eps);
        if (lane < n_m) {
            const std::size_t idx = p_base + static_cast<std::size_t>(lane * cfg.num_actions + a);
            const float pma = fmaxf(views.model_policies_ma[idx], 0.0f);
            if (pma > eps) {
                kl_final += pma * logf(pma / qa);
            }
        }
    }
    const float mi_nats = fmaxf(om_warp_sum_f32((lane < n_m) ? (w_m * kl_final) : 0.0f), 0.0f);

    if (lane < n_a && views.pooled_policy_out != nullptr) {
        views.pooled_policy_out
            [static_cast<std::size_t>(node) * static_cast<std::size_t>(cfg.num_actions) +
             static_cast<std::size_t>(lane)] = q_a;
    }
    if (lane == 0 && views.mi_nats_out != nullptr) {
        views.mi_nats_out[node] = mi_nats;
    }
    detail::pdl_launch_dependents();
}

void launch_v8_sh_opmmd_vr_noswap_ce(
    const ShOpmmdConfig& c,
    const ShOpmmdViews& v,
    cudaStream_t s
) {
    if (c.num_subgames <= 0 || c.num_actions_a <= 0 || c.num_actions_c <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(c.num_subgames);
    v8_sh_opmmd_vr_noswap_ce_kernel<<<blocks, kOpMmdThreads, 0, s>>>(c, v);
}

void launch_v8_blahut_arimoto_mi_pool(
    const BlahutMiConfig& c,
    const BlahutMiViews& v,
    cudaStream_t s
) {
    if (c.num_nodes <= 0 || c.num_models <= 0 || c.num_actions <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((c.num_nodes + 3) / 4);
    v8_blahut_arimoto_mi_pool_kernel<<<blocks, kOpMmdThreads, 0, s>>>(c, v);
}

}  // namespace hydra3::kernels::v8
