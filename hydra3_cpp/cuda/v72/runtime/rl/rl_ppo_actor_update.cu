#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::run_actor_update() {
    for (int ep = 0; !critic_only && ep < cfg.ppo_epochs; ++ep) {
        const std::vector<int> actor_perm =
            build_tick_perm(actor_mb_t, num_mb_actor, ep + 1, pack2_enabled);
        for (int t0 = 0; t0 < T; t0 += actor_mb_t) {
            const int t1 = std::min(T, t0 + actor_mb_t);
            const int n_mb = t1 - t0;
            const float inv_mb = 1.0F / static_cast<float>(n_mb * cur_accum_denom);
            if (start_accum) {
                actor.zero_grad(stream);
            }

            actor_minibatch(ep, t0, t1, actor_perm, inv_mb);

            // Capture ep0_init_kl BEFORE first optimizer update of this gen!
            if (ep == 0 && t0 == 0) {
                if (use_gh200) {
                    ck(cudaMemcpyAsync(
                           gh_sync.h_ep0_pin,
                           rb.reg_metrics6,
                           6U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "gh200 d2h ep0 kl");
                    ck(cudaEventRecord(gh_sync.ep0_ev, stream), "gh200 rec ep0 kl");
                    gh200_ep0_pending = true;
                } else {
                    ck(cudaMemcpyAsync(
                           rb.h_metrics_pinned,
                           rb.reg_metrics6,
                           6U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "d2h ep0 kl");
                    ck(cudaStreamSynchronize(stream), "sync ep0 kl");
                    const float n_act = std::max(1.0F, rb.h_metrics_pinned[4]);
                    gen_ep0_kl = rb.h_metrics_pinned[3] / n_act;
                    summary.max_ep0_init_kl =
                        std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
                }
            }

            if (do_opt_step) {
                ++actor_opt_step;
                if (use_actor_gpa && actor_gpa_tmp.ptr != nullptr) {
                    ck(cudaMemcpyAsync(
                           actor_gpa_tmp.ptr,
                           actor.master_f32,
                           actor.total_numel * sizeof(float),
                           cudaMemcpyDeviceToDevice,
                           stream
                       ),
                       "rl gpa snap y_old");
                }
                if (cfg.use_muon) {
                    V72OptConfig ocfg{};
                    ocfg.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
                    ocfg.lr_adamw = cur_actor_lr;
                    ocfg.muon_wd = use_actor_gpa ? 0.0F : cfg.muon_wd;
                    ocfg.adam_wd = use_actor_gpa ? 0.0F : cfg.adam_wd;
                    ocfg.max_grad_norm = cfg.max_grad_norm;
                    ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                    ocfg.l2_init_wd = use_actor_gpa ? 0.0F : cfg.actor_l2_init_wd;
                    ocfg.skip_simbav2_proj = use_actor_gpa;
                    ocfg.step_idx = actor_opt_step;
                    apply_muon_recipe_cfg(cfg, ocfg);
                    v72_model_optimizer_step(actor, opt_actor_muon, ws_actor, ocfg, stream);
                    if (use_actor_gpa) {
                        const bool use_muon_l2i =
                            (cfg.actor_l2_init_wd > 0.0F && actor.init_f32 != nullptr);
                        const bool use_muon_bc_anc =
                            (!use_muon_l2i && need_bc_anchor_wd && actor_bc.master_f32 != nullptr);
                        const float* gpa_anc = use_muon_l2i
                            ? actor.init_f32
                            : (use_muon_bc_anc ? actor_bc.master_f32 : nullptr);
                        const float gpa_l2i_wd = use_muon_l2i
                            ? cfg.actor_l2_init_wd
                            : (use_muon_bc_anc ? cfg.actor_anchor_wd : 0.0F);
                        apply_rl_smooth_gpa_step(
                            actor,
                            actor_gpa_z.ptr,
                            actor_gpa_tmp.ptr,
                            gpa_anc,
                            opt_actor_muon.nonfinite_dev,
                            nullptr,
                            cfg,
                            cur_actor_lr,
                            cfg.adam_wd,
                            gpa_l2i_wd,
                            cur_v73_lr_mult,
                            stream
                        );
                    }
                } else {
                    const bool use_a_l2i =
                        (!need_bc_anchor_wd && cfg.actor_l2_init_wd > 0.0F &&
                         actor.init_f32 != nullptr);
                    const float eff_actor_wd = need_bc_anchor_wd
                        ? cfg.actor_anchor_wd
                        : (use_a_l2i ? cfg.actor_l2_init_wd : cfg.adam_wd);
                    const float* eff_actor_anc = need_bc_anchor_wd
                        ? actor_bc.master_f32
                        : (use_a_l2i ? actor.init_f32 : nullptr);
                    rl_adam_step_model(
                        actor,
                        opt_actor,
                        use_actor_gpa ? nullptr : eff_actor_anc,
                        cur_actor_lr,
                        use_actor_gpa ? 0.0F : eff_actor_wd,
                        cfg.max_grad_norm,
                        actor_opt_step,
                        stream,
                        cfg.adam_beta2,
                        cfg.cautious_adamw,
                        cfg.cautious_wd,
                        use_actor_gpa
                    );
                    if (use_actor_gpa) {
                        const float gpa_adam_wd = need_bc_anchor_wd ? 0.0F : cfg.adam_wd;
                        const float gpa_l2i_wd = need_bc_anchor_wd
                            ? cfg.actor_anchor_wd
                            : (use_a_l2i ? cfg.actor_l2_init_wd : 0.0F);
                        apply_rl_smooth_gpa_step(
                            actor,
                            actor_gpa_z.ptr,
                            actor_gpa_tmp.ptr,
                            eff_actor_anc,
                            opt_actor.nonfinite,
                            opt_actor.wd_mask,
                            cfg,
                            cur_actor_lr,
                            gpa_adam_wd,
                            gpa_l2i_wd,
                            cur_v73_lr_mult,
                            stream
                        );
                    }
                }
                if (!use_actor_gpa && acfg.enable_s3_equiv) {
                    v72_project_s3_equiv(actor, stream);
                }
            }
        }
    }
    ppo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppo0)
                 .count();
}

void RlPpoRun::finish_actor_and_cstar() {
    // [P1-2b] Snapshot lagged prev_cstar_cat BEFORE update_tether_eb_cstar so VR-2 Gram
    // matches the exact cstar_cat that all_actions_qpriv used during this gen's actor epochs!
    const float prev_cstar_cat[4] = {cstar_cat[0], cstar_cat[1], cstar_cat[2], cstar_cat[3]};
    // VR-1D Strictly Lagged TETHER Empirical-Bayes Precision Shrinkage of c*_kappa
    if (!critic_only && cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr) {
        if (use_gh200) {
            ck(cudaEventSynchronize(gh_sync.cstar_ev), "gh200 sync cstar8");
        } else {
            ck(cudaMemcpyAsync(
                   rb.h_cstar_pinned,
                   rb.cstar_stats8,
                   8U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h cstar8");
            ck(cudaStreamSynchronize(stream), "sync cstar8");
        }
        update_tether_eb_cstar(
            rb.h_cstar_pinned,
            ema_cstar_num,
            ema_cstar_den,
            has_cstar_ema,
            cstar_cat
        );
        for (int k = 0; k < 4; ++k) {
            summary.last_cstar[k] = cstar_cat[k];
        }
    }
    // [P0-4] Update lagged cstar_opp = clamp(-Cov(adv_raw, opp_cv_unit)/Var, 0, 1)
    if (qboost4_active && rb.cstar_opp_ev != nullptr) {
        ck(cudaEventSynchronize(rb.cstar_opp_ev), "rl sync csopp");
        const double* s5 = rb.h_cstar_opp5;
        if (s5[4] > 1.0) {
            const double cov = s5[2] - (s5[0] * s5[1]) / s5[4];
            const double var_z = std::max(0.0, s5[3] - (s5[1] * s5[1]) / s5[4]);
            if (var_z > 1.0e-12) {
                if (!has_cstar_opp_ema) {
                    ema_cstar_opp_num = -cov;
                    ema_cstar_opp_den = var_z;
                    has_cstar_opp_ema = true;
                } else {
                    ema_cstar_opp_num = 0.85 * ema_cstar_opp_num + 0.15 * (-cov);
                    ema_cstar_opp_den = 0.85 * ema_cstar_opp_den + 0.15 * var_z;
                }
                if (ema_cstar_opp_den > 1.0e-12) {
                    cstar_opp = std::clamp(
                        static_cast<float>(ema_cstar_opp_num / ema_cstar_opp_den),
                        0.0F,
                        1.0F
                    );
                }
            }
        }
    }

    // Read final epoch reg metrics + Stage-2B critical search-distill state count
    sd_gen_states = 0U;
    if (run_sd_gen) {
        ck(cudaMemcpyAsync(
               rb.h_sd_pinned,
               rb.sd_count,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h sd");
        ck(cudaStreamSynchronize(stream), "sync sd");
        sd_gen_states = *rb.h_sd_pinned;
        summary.search_distill_states += static_cast<U64>(sd_gen_states);
    }
    want_log =
        (gen == start_gen || gen == cfg.gens || (cfg.log_every > 0 && (gen % cfg.log_every) == 0));
    if (!critic_only) {
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned,
               rb.reg_metrics6,
               6U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h reg");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 6,
               rb.rl_loss2,
               2U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h rll2");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 15,
               rb.ppo_diag6,
               6U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h ppod6");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 21,
               actor_gn_base + 4,
               4U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h agn4");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 31,
               rb.actor_loss7,
               7U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h actl7");
        ck(cudaMemcpyAsync(
               rb.h_sd_pinned + 12,
               actor_nf_ptr,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h anf");
    } else {
        rb.h_sd_pinned[12] = 0U;
    }
    // VR-2 Unified 21x21 Score-Weighted Lagged Correlation-Cholesky Ridge accumulation
    // (strictly AFTER actor updates finish; fits actual DR residual when DR is active!).
    if (vr2_active) {
        ck(cudaMemsetAsync(
               rb.aivat_gram463,
               0,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
               stream
           ),
           "rl zero vr2 gram");
        RlAivatGramArgs ga{};
        ga.actor_seat_tb = rb.actor_seat;
        ga.valid_tb = rb.valid_step;
        ga.term_done_tb = rb.term_done;
        ga.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
        ga.delta_ch_tb4x20 = rb.aivat_delta_ch;
        ga.adv_out_tb = rb.adv;
        ga.w_lag20_cur = rb.aivat_w_lag;
        ga.out_gram421 = rb.aivat_gram463;
        ga.horizon = T;
        ga.games = B;
        ga.gamma = eff_gamma;
        ga.gae_lambda = cfg.gae_lambda;
        ga.num_channels = kV72Vr2RidgeDim;
        ga.score_wt_tb = rb.score_wt;
        const float dr_q_eff = alpha_q * (1.0F - eff_regret_dr_blend);
        if (cfg.dr_control_variate && !critic_only && dr_q_eff > 1.0e-6F) {
            ga.q_chosen_tb = rb.q_chosen;
            ga.v_exp_tb = rb.v_exp;
            ga.cat_win_tb = rb.cat_win;
            ga.dr_alpha_q = dr_q_eff;
            ga.dr_adv_clip = cfg.adv_clip;
            ga.dr_use_cstar = cfg.adaptive_dr_cstar;
            for (int k = 0; k < 4; ++k) {
                ga.dr_cstar_cat[k] =
                    std::min(alpha_q, prev_cstar_cat[k]) * (1.0F - eff_regret_dr_blend);
            }
        }
        launch_v72_aivat_rl_accum_gram(ga, stream);
        ck(cudaMemcpyAsync(
               rb.h_aivat_gram_pinned,
               rb.aivat_gram463,
               static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "rl d2h vr2 gram");
        ck(cudaEventRecord(rb.aivat_gram_ev, stream), "rl rec vr2 ev");
    }
}

}  // namespace hydra3::v72::rl
