#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::finalize_fork_diag(
    const std::uint8_t* h_fv,
    const std::uint8_t* h_fu,
    const float* h_ga,
    const float* h_gb,
    const float* h_ca,
    const float* h_cb,
    const float* h_da,
    const float* h_db
) {
    double u_xy = 0.0;
    double u_xx = 0.0;
    int u_valid = 0;
    int u_sign_ok = 0;
    int s_valid = 0;
    int s_sign_ok = 0;
    double du_xy = 0.0;
    double du_xx = 0.0;
    int du_sign_ok = 0;
    int ds_sign_ok = 0;
    double d_mse_sum = 0.0;
    const bool has_reg = (regret_active && h_da != nullptr && h_db != nullptr);
    for (int fi = 0; fi < num_forks; ++fi) {
        if (h_fv[static_cast<Sz>(fi)] == 0U) {
            continue;
        }
        const double dg =
            static_cast<double>(h_gb[static_cast<Sz>(fi)] - h_ga[static_cast<Sz>(fi)]);
        const double dc =
            static_cast<double>(h_cb[static_cast<Sz>(fi)] - h_ca[static_cast<Sz>(fi)]);
        const bool sign_ok = (dg >= 0.0 && dc >= 0.0) || (dg < 0.0 && dc < 0.0);
        const double dd = has_reg
            ? static_cast<double>(h_db[static_cast<Sz>(fi)] - h_da[static_cast<Sz>(fi)])
            : 0.0;
        const bool d_sign_ok = (dg >= 0.0 && dd >= 0.0) || (dg < 0.0 && dd < 0.0);
        d_mse_sum += (dd - dg) * (dd - dg);
        if (h_fu[static_cast<Sz>(fi)] != 0U) {
            ++u_valid;
            u_xy += dg * dc;
            u_xx += dc * dc;
            if (sign_ok) {
                ++u_sign_ok;
            }
            du_xy += dg * dd;
            du_xx += dd * dd;
            if (d_sign_ok) {
                ++du_sign_ok;
            }
            if (has_reg) {
                regret_pool.push(dd, dg);
            }
        } else {
            ++s_valid;
            if (sign_ok) {
                ++s_sign_ok;
            }
            if (d_sign_ok) {
                ++ds_sign_ok;
            }
        }
    }
    const int n_valid = u_valid + s_valid;
    gen_fork_unif_valid = u_valid;
    gen_fork_strat_valid = s_valid;
    if (n_valid > 0) {
        summary.fork_pairs_run += static_cast<U64>(n_valid);
        gen_valid_forks_per_mdec =
            1.0e6F * static_cast<float>(n_valid) / static_cast<float>(std::max(1, B * T));
        summary.last_valid_forks_per_mdec = gen_valid_forks_per_mdec;
        if (has_reg) {
            gen_regret_pair_mse = static_cast<float>(d_mse_sum / static_cast<double>(n_valid));
            summary.last_regret_pair_mse = gen_regret_pair_mse;
        }
    }
    // Calibration metrics strictly from the unbiased uniform fork subset!
    if (u_valid > 0) {
        const double mean_xx = u_xx / static_cast<double>(u_valid);
        const float sign_acc = static_cast<float>(u_sign_ok) / static_cast<float>(u_valid);
        if (!has_fork_stats) {
            ema_fork_sign = sign_acc;
            has_fork_stats = true;
        } else {
            ema_fork_sign = 0.85F * ema_fork_sign + 0.15F * sign_acc;
        }
        if (mean_xx > 1.0e-5) {
            const float slope = static_cast<float>(std::clamp(u_xy / u_xx, -5.0, 5.0));
            if (!has_fork_slope) {
                ema_fork_slope = slope;
                has_fork_slope = true;
            } else {
                ema_fork_slope = 0.85F * ema_fork_slope + 0.15F * slope;
            }
        }
        summary.last_fork_gap_slope = ema_fork_slope;
        summary.last_fork_sign_acc = ema_fork_sign;
        if (has_reg) {
            const float d_sacc = static_cast<float>(du_sign_ok) / static_cast<float>(u_valid);
            if (!has_regret_stats) {
                ema_regret_sign = d_sacc;
                has_regret_stats = true;
            } else {
                ema_regret_sign = 0.85F * ema_regret_sign + 0.15F * d_sacc;
            }
            if ((du_xx / static_cast<double>(u_valid)) > 1.0e-5) {
                const float d_slp = static_cast<float>(std::clamp(du_xy / du_xx, -5.0, 5.0));
                if (!has_regret_slope) {
                    ema_regret_slope = d_slp;
                    has_regret_slope = true;
                } else {
                    ema_regret_slope = 0.85F * ema_regret_slope + 0.15F * d_slp;
                }
            }
            summary.last_regret_sign_acc = ema_regret_sign;
            summary.last_regret_gap_slope = ema_regret_slope;
            gen_regret_pool = regret_pool.compute();
            summary.last_regret_pool_n = gen_regret_pool.n;
            summary.last_regret_pred_rms = gen_regret_pool.pred_rms;
            summary.last_regret_pool_slope = gen_regret_pool.slope;
            summary.last_regret_pool_slope_se = gen_regret_pool.slope_se;
            summary.last_regret_pool_corr = gen_regret_pool.corr;
            summary.last_regret_pool_sign_acc = gen_regret_pool.sign_acc;
        }
    }
    if (s_valid > 0) {
        const float s_acc = static_cast<float>(s_sign_ok) / static_cast<float>(s_valid);
        if (has_reg) {
            const float ds_acc = static_cast<float>(ds_sign_ok) / static_cast<float>(s_valid);
            if (!has_regret_strat_stats) {
                ema_regret_strat_sign = ds_acc;
                has_regret_strat_stats = true;
            } else {
                ema_regret_strat_sign = 0.85F * ema_regret_strat_sign + 0.15F * ds_acc;
            }
            summary.last_regret_strat_sign_acc = ema_regret_strat_sign;
        }
        if (!has_strat_fork_stats) {
            ema_strat_fork_sign = s_acc;
            has_strat_fork_stats = true;
        } else {
            ema_strat_fork_sign = 0.85F * ema_strat_fork_sign + 0.15F * s_acc;
        }
        summary.last_strat_fork_sign_acc = ema_strat_fork_sign;
    }
}

}  // namespace hydra3::v72::rl
