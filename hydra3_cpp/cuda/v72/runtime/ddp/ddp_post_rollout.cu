#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::post_rollout_reduce_and_calibrate() {
    session_decisions += static_cast<U64>(B) * static_cast<U64>(T) * static_cast<U64>(W);
    summary.total_decisions = base_decisions + session_decisions;
    if (all_gh200 && num_forks > 0) {
        const Sz nfu = static_cast<Sz>(num_forks);
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            if (!rk.gh_fork_pending) {
                continue;
            }
            ck(cudaSetDevice(rk.dev), "ddp gh fk dev");
            ck(cudaEventSynchronize(rk.gh_fork_ev), "ddp gh fk ev sync");
            const std::uint8_t* h_fv = rk.gh_fork_u8_pin;
            const std::uint8_t* h_fu = rk.gh_fork_u8_pin + nfu;
            const float* h_ga = rk.gh_fork_f32_pin;
            const float* h_gb = rk.gh_fork_f32_pin + nfu;
            const float* h_ca = rk.gh_fork_f32_pin + 2U * nfu;
            const float* h_cb = rk.gh_fork_f32_pin + 3U * nfu;
            const float* h_da = rk.gh_fork_has_regret ? (rk.gh_fork_f32_pin + 4U * nfu) : nullptr;
            const float* h_db = rk.gh_fork_has_regret ? (rk.gh_fork_f32_pin + 5U * nfu) : nullptr;
            for (int fi = 0; fi < num_forks; ++fi) {
                if (h_fv[static_cast<Sz>(fi)] == 0U) {
                    continue;
                }
                const double dg =
                    static_cast<double>(h_gb[static_cast<Sz>(fi)] - h_ga[static_cast<Sz>(fi)]);
                const double dc =
                    static_cast<double>(h_cb[static_cast<Sz>(fi)] - h_ca[static_cast<Sz>(fi)]);
                const bool sign_ok = (dg >= 0.0 && dc >= 0.0) || (dg < 0.0 && dc < 0.0);
                const double dd = (rk.gh_fork_has_regret && h_da != nullptr)
                    ? static_cast<double>(h_db[static_cast<Sz>(fi)] - h_da[static_cast<Sz>(fi)])
                    : 0.0;
                const bool d_sign_ok = (dg >= 0.0 && dd >= 0.0) || (dg < 0.0 && dd < 0.0);
                rk.regret_mse_sum += (dd - dg) * (dd - dg);
                if (h_fu[static_cast<Sz>(fi)] != 0U) {
                    ++rk.fork_u_valid;
                    rk.fork_s_xy += dg * dc;
                    rk.fork_s_xx += dc * dc;
                    if (sign_ok) {
                        ++rk.fork_u_sign_ok;
                    }
                    rk.regret_s_xy += dg * dd;
                    rk.regret_s_xx += dd * dd;
                    if (d_sign_ok) {
                        ++rk.regret_u_sign_ok;
                    }
                    if (rk.gh_fork_has_regret && h_da != nullptr) {
                        rk.regret_u_dd.push_back(dd);
                        rk.regret_u_dg.push_back(dg);
                    }
                } else {
                    ++rk.fork_s_valid;
                    if (sign_ok) {
                        ++rk.fork_s_sign_ok;
                    }
                    if (d_sign_ok) {
                        ++rk.regret_s_sign_ok;
                    }
                }
            }
            rk.gh_fork_pending = false;
        }
    }
    if (num_forks > 0) {
        double tot_xy = 0.0;
        double tot_xx = 0.0;
        int tot_u_valid = 0;
        int tot_u_sign_ok = 0;
        int tot_s_valid = 0;
        int tot_s_sign_ok = 0;
        double tot_d_xy = 0.0;
        double tot_d_xx = 0.0;
        double tot_d_mse = 0.0;
        int tot_du_sign_ok = 0;
        int tot_ds_sign_ok = 0;
        for (int r = 0; r < W; ++r) {
            tot_xy += ranks[static_cast<Sz>(r)]->fork_s_xy;
            tot_xx += ranks[static_cast<Sz>(r)]->fork_s_xx;
            tot_u_valid += ranks[static_cast<Sz>(r)]->fork_u_valid;
            tot_u_sign_ok += ranks[static_cast<Sz>(r)]->fork_u_sign_ok;
            tot_s_valid += ranks[static_cast<Sz>(r)]->fork_s_valid;
            tot_s_sign_ok += ranks[static_cast<Sz>(r)]->fork_s_sign_ok;
            tot_d_xy += ranks[static_cast<Sz>(r)]->regret_s_xy;
            tot_d_xx += ranks[static_cast<Sz>(r)]->regret_s_xx;
            tot_d_mse += ranks[static_cast<Sz>(r)]->regret_mse_sum;
            tot_du_sign_ok += ranks[static_cast<Sz>(r)]->regret_u_sign_ok;
            tot_ds_sign_ok += ranks[static_cast<Sz>(r)]->regret_s_sign_ok;
            const auto& r_dd = ranks[static_cast<Sz>(r)]->regret_u_dd;
            const auto& r_dg = ranks[static_cast<Sz>(r)]->regret_u_dg;
            for (Sz ui = 0U; ui < r_dd.size(); ++ui) {
                regret_pool.push(r_dd[ui], r_dg[ui]);
            }
        }
        const int tot_valid = tot_u_valid + tot_s_valid;
        gen_fork_unif_valid = tot_u_valid;
        gen_fork_strat_valid = tot_s_valid;
        if (tot_valid > 0) {
            summary.fork_pairs_run += static_cast<U64>(tot_valid);
            gen_valid_forks_per_mdec =
                1.0e6F * static_cast<float>(tot_valid) / static_cast<float>(std::max(1, W * B * T));
            summary.last_valid_forks_per_mdec = gen_valid_forks_per_mdec;
            if (regret_active) {
                gen_regret_pair_mse =
                    static_cast<float>(tot_d_mse / static_cast<double>(tot_valid));
                summary.last_regret_pair_mse = gen_regret_pair_mse;
            }
        }
        if (tot_u_valid > 0) {
            const double mean_xx = tot_xx / static_cast<double>(tot_u_valid);
            const float sign_acc =
                static_cast<float>(tot_u_sign_ok) / static_cast<float>(tot_u_valid);
            if (!has_fork_stats) {
                ema_fork_sign = sign_acc;
                has_fork_stats = true;
            } else {
                ema_fork_sign = 0.85F * ema_fork_sign + 0.15F * sign_acc;
            }
            if (mean_xx > 1.0e-5) {
                const float slope = static_cast<float>(std::clamp(tot_xy / tot_xx, -5.0, 5.0));
                if (!has_fork_slope) {
                    ema_fork_slope = slope;
                    has_fork_slope = true;
                } else {
                    ema_fork_slope = 0.85F * ema_fork_slope + 0.15F * slope;
                }
            }
            summary.last_fork_gap_slope = ema_fork_slope;
            summary.last_fork_sign_acc = ema_fork_sign;
            if (regret_active) {
                const float d_sacc =
                    static_cast<float>(tot_du_sign_ok) / static_cast<float>(tot_u_valid);
                if (!has_regret_stats) {
                    ema_regret_sign = d_sacc;
                    has_regret_stats = true;
                } else {
                    ema_regret_sign = 0.85F * ema_regret_sign + 0.15F * d_sacc;
                }
                if ((tot_d_xx / static_cast<double>(tot_u_valid)) > 1.0e-5) {
                    const float d_slp =
                        static_cast<float>(std::clamp(tot_d_xy / tot_d_xx, -5.0, 5.0));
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
        if (tot_s_valid > 0) {
            const float s_acc = static_cast<float>(tot_s_sign_ok) / static_cast<float>(tot_s_valid);
            if (!has_strat_fork_stats) {
                ema_strat_fork_sign = s_acc;
                has_strat_fork_stats = true;
            } else {
                ema_strat_fork_sign = 0.85F * ema_strat_fork_sign + 0.15F * s_acc;
            }
            summary.last_strat_fork_sign_acc = ema_strat_fork_sign;
            if (regret_active) {
                const float ds_acc =
                    static_cast<float>(tot_ds_sign_ok) / static_cast<float>(tot_s_valid);
                if (!has_regret_strat_stats) {
                    ema_regret_strat_sign = ds_acc;
                    has_regret_strat_stats = true;
                } else {
                    ema_regret_strat_sign = 0.85F * ema_regret_strat_sign + 0.15F * ds_acc;
                }
                summary.last_regret_strat_sign_acc = ema_regret_strat_sign;
            }
        }
    }
    critic_calibrated = (num_forks > 0)
        ? (summary.fork_pairs_run >= 128ULL && has_fork_stats && has_fork_slope &&
           ema_fork_slope >= 0.25F && ema_fork_sign >= cfg.calib_min_sign)
        : true;
    // Unify DDP calibration schedule with single-GPU v72_rl_trainer.cu ({+0.02, -0.02, true}).
    if (critic_only) {
        live_alpha_q = 0.0F;
    } else if (cfg.gate_alpha_q_on_calib && num_forks > 0) {
        if (critic_calibrated) {
            live_alpha_q = std::min(target_alpha_q, live_alpha_q + 0.02F);
        } else {
            live_alpha_q = std::max(0.0F, live_alpha_q - 0.02F);
        }
    } else {
        live_alpha_q = target_alpha_q;
    }
    alpha_q = live_alpha_q;

    // BC->EMA KL weight transfer (holds beta_ema + beta_bc const, matching single-GPU PPO).
    max_bc_transfer = std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F);
    if (!critic_only) {
        if (cfg.kl_bc_decay_gens > 0) {
            const float step_tr = max_bc_transfer / static_cast<float>(cfg.kl_bc_decay_gens);
            if (!cfg.bc_transfer_to_ema || critic_calibrated) {
                bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + step_tr);
            }
        } else if (cfg.bc_transfer_to_ema && rl_gen > cfg.alpha_q_warmup_gens) {
            if (critic_calibrated) {
                bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + 0.02F);
            } else {
                bc_transfer_frac = std::max(0.0F, bc_transfer_frac - 0.02F);
            }
        }
    }
    eff_kl_bc = want_bc_fwd ? (cfg.kl_bc_beta * (1.0F - bc_transfer_frac)) : 0.0F;
    eff_kl_ema = cur_kl_ema_base + cfg.kl_bc_beta * bc_transfer_frac;
    summary.last_eff_kl_bc = eff_kl_bc;
    rollout_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
            .count();
}

}  // namespace hydra3::v72::ddp
