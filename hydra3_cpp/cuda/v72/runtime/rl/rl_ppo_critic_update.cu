#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::run_critic_update() {
    // 3. Stem-Privileged 4-Seat Q-Critic Update (ADR-027 Guarded CautiousAdamW)
    t_cr0 = std::chrono::steady_clock::now();
    ck(cudaMemsetAsync(rb.critic_loss7, 0, 7U * sizeof(float), stream), "zero crloss7");
    ck(cudaMemsetAsync(rb.replay_loss7, 0, 7U * sizeof(float), stream), "zero rplloss7");
    if (want_log) {
        ck(cudaMemsetAsync(rb.critic_ev_stats6, 0, 6U * sizeof(double), stream), "zero cev6");
        launch_v72_critic_ev_stats(
            T * B,
            rb.v_exp,
            rb.ret,
            rb.valid_step,
            rb.critic_ev_stats6,
            stream,
            has_league ? rb.hero_mask : nullptr
        );
        ck(cudaMemsetAsync(rb.stage_critic_ev15, 0, 15U * sizeof(double), stream), "zero scev15");
        {
            const int n_tb = T * B;
            const unsigned int sx_blks =
                static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
            if (sx_blks > 0U) {
                launch_v72_rl_stage_critic_ev(
                    {rb.v_exp,
                     rb.ret,
                     rb.valid_step,
                     rb.round_id,
                     rb.stage_critic_ev15,
                     n_tb,
                     has_league ? rb.hero_mask : nullptr},
                    stream
                );
                ck(cudaGetLastError(), "rl stage_critic_ev");
            }
        }
        ck(cudaMemsetAsync(rb.cat_ent_stats8, 0, 8U * sizeof(double), stream), "zero cent8");
        {
            const int n_tb = T * B;
            const unsigned int ce_blks = static_cast<unsigned int>((n_tb + 3) / 4);
            if (ce_blks > 0U) {
                launch_v72_rl_cat_entropy(
                    {rb.old_logp,
                     rb.offsets,
                     rb.lc,
                     rb.cat_win,
                     rb.valid_step,
                     has_league ? rb.hero_mask : nullptr,
                     rb.cat_ent_stats8,
                     T,
                     B,
                     rb.cap_cands},
                    stream
                );
                ck(cudaGetLastError(), "rl cat_entropy");
            }
        }
    }
    // Held-out 1/8 TV split + league hero_mask isolation: mask held-out & non-hero opponent
    // turns out of BOTH Online TD AND Replay Ring critic targets (runs strictly AFTER actor!).
    if (tv_ring.enabled() || has_league) {
        launch_v72_mask_tv_heldout_critic_targets(
            T,
            B,
            rb.rank4_soft_tgt,
            rb.hlgauss_mask,
            stream,
            tv_ring.enabled(),
            has_league ? rb.hero_mask : nullptr,
            has_league ? rb.chosen_idx : nullptr
        );
    }
    if (replay_ring.cap_waves > 0) {
        replay_ring.push_wave(
            {rb.tok_priv,
             rb.events_u32,
             rb.event_lens,
             rb.desc_compact,
             rb.offsets,
             rb.lc,
             rb.chosen_idx,
             rb.ret,
             rb.rank4_soft_tgt,
             rb.hlgauss_tgt,
             rb.hlgauss_mask,
             is_v73 ? rb.tok_ext : nullptr,
             is_v73 ? rb.cand_feat_c : nullptr},
            tc_per_t,
            ev_per_t,
            stream
        );
    }
    // G1-TV: Read split verified training/calib ring cursors + overflow once per gen.
    tv_active_this_gen = false;
    if (tv_ring.enabled() && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
        U32 h_tv_cur = 0U;
        U32 h_tv_gen = 0U;
        U32 h_tv_cal = 0U;
        U32 h_tv_ovf = 0U;
        if (use_gh200) {
            ck(cudaEventSynchronize(gh_sync.tv_ready_ev), "gh200 tv ev sync");
            h_tv_cur = gh_sync.h_tv_pin[0];
            h_tv_gen = gh_sync.h_tv_pin[1];
            h_tv_cal = gh_sync.h_tv_pin[2];
            h_tv_ovf = gh_sync.h_tv_pin[3];
        } else {
            ck(cudaMemcpyAsync(
                   &h_tv_cur,
                   tv_ring.d_write_cursor,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "tv d2h cur");
            ck(cudaMemcpyAsync(
                   &h_tv_gen,
                   tv_ring.d_gen_verified,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "tv d2h gen");
            ck(cudaMemcpyAsync(
                   &h_tv_cal,
                   tv_ring.d_calib_cursor,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "tv d2h cal");
            ck(cudaMemcpyAsync(
                   &h_tv_ovf,
                   tv_ring.d_pend_overflow,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "tv d2h ovf");
            ck(cudaStreamSynchronize(stream), "tv d2h sync");
        }
        gen_tv_verified = h_tv_gen;
        gen_tv_overflow = h_tv_ovf;
        summary.tv_verified_total = static_cast<U64>(h_tv_cur) + static_cast<U64>(h_tv_cal);
        summary.tv_pend_overflow = static_cast<U64>(h_tv_ovf);
        gen_tv_ring_fill = std::min<int>(tv_ring.cap, static_cast<int>(h_tv_cur));
        gen_tv_calib_fill = std::min<int>(tv_ring.calib_cap, static_cast<int>(h_tv_cal));
        const int tv_min_fill = (cfg.tv_min_fill > 0)
            ? std::min(tv_ring.cap, std::max(tv_ring.batch_tv, cfg.tv_min_fill))
            : std::min(tv_ring.cap, std::max(tv_ring.batch_tv, std::min(2048, tv_ring.cap / 4)));
        tv_active_this_gen = (gen_tv_ring_fill >= tv_min_fill);
        if (tv_active_this_gen) {
            ck(cudaMemsetAsync(tv_ring.mb_loss7, 0, 7U * sizeof(float), stream), "tv zero loss7");
        }
    }
    skip_ro_critic = (cfg.critic_rollout_weight <= 0.0F && tv_active_this_gen);
    eff_ro_w = tv_active_this_gen ? std::max(0.0F, cfg.critic_rollout_weight) : 1.0F;
    tv_mb_runs_this_gen = 0;
    tv_rk4_base = std::max(cfg.rank4_weight, 1.0F);
    tv_scale = cfg.tv_critic_weight / static_cast<float>(std::max(1, cfg.tv_critic_passes));
    for (int ep = 0; ep < cfg.critic_epochs; ++ep) {
        const std::vector<int> critic_perm =
            build_tick_perm(critic_mb_t, num_mb_critic, 1000 + ep + 1, pack2_enabled);
        for (int t0 = 0; t0 < T; t0 += critic_mb_t) {
            const int t1 = std::min(T, t0 + critic_mb_t);
            const float inv_mb = 1.0F / static_cast<float>(t1 - t0);
            const bool run_tv_here =
                tv_active_this_gen && (cfg.tv_every_mb || (ep == 0 && t0 == 0));
            bool mb_has_fork = false;
            if (ep == 0 && fork_ran_this_gen && (cfg.fork_pair_weight > 0.0F || regret_active)) {
                for (int fidx = t0; fidx < t1; ++fidx) {
                    if (step_has_fork[static_cast<Sz>(critic_perm[static_cast<Sz>(fidx)])]) {
                        mb_has_fork = true;
                        break;
                    }
                }
            }
            if (skip_ro_critic && !run_tv_here && !mb_has_fork) {
                continue;
            }
            privq.zero_grad(stream);
            if (!skip_ro_critic || mb_has_fork) {
                critic_online_mb(ep, t0, t1, critic_perm, inv_mb);
            }
            // G1-TV-CAD: run TV passes 1x/gen by default, or every critic mb when tv_every_mb
            if (run_tv_here) {
                critic_tv_pass();
            }
            step_critic_optimizer();
        }
    }
    critic_replay_passes();
}

void RlPpoRun::critic_tv_pass() {
    ++tv_opt_steps_total;
    ++tv_mb_runs_this_gen;
    const bool pure_vhead_tv_step =
        (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F && !qboost4_active);
    for (int tp = 0; tp < cfg.tv_critic_passes; ++tp) {
        ++rng_tick;
        RlTvGatherArgs ga{};
        ga.ring_tok_priv = tv_ring.ring_tok_priv;
        ga.ring_events = tv_ring.ring_events;
        ga.ring_event_lens = tv_ring.ring_event_lens;
        ga.ring_desc16 = tv_ring.ring_desc16;
        ga.ring_rank4_rel = tv_ring.ring_rank4_rel;
        ga.ring_hero_u = tv_ring.ring_hero_u;
        ga.ring_lambda = tv_ring.ring_lambda;
        ga.out_tok_priv = tv_ring.mb_tok_priv;
        ga.out_events = tv_ring.mb_events;
        ga.out_event_lens = tv_ring.mb_event_lens;
        ga.out_desc16 = tv_ring.mb_desc16;
        ga.out_offsets = tv_ring.mb_offsets;
        ga.out_lc = tv_ring.mb_lc;
        ga.out_rank4_hard = tv_ring.mb_rank4_hard;
        ga.out_q_tgt = tv_ring.mb_q_tgt;
        ga.out_q_mask = tv_ring.mb_q_mask;
        ga.out_q_rk4_soft = tv_ring.mb_q_rk4_soft;
        ga.out_q_rk4_opp_soft = qboost4_active ? rb.tv_q_rk4_opp_mb : nullptr;
        ga.out_lambda = tv_ring.mb_lambda;
        ga.batch_tv = tv_ring.batch_tv;
        ga.filled_verified = gen_tv_ring_fill;
        ga.ring_cap = tv_ring.cap;
        ga.default_lambda = cfg.uma_lambda;
        ga.rng_seed = cfg.seed;
        ga.rng_step = rng_tick;
        ga.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvGather, 0, 0);
        launch_v72_tv_gather_minibatch_v73(ga, tv_ring.gather_v73_ext(false), stream);
        V72ForwardInput fin_tv{};
        fin_tv.batch = tv_ring.batch_tv;
        fin_tv.total_cands = pure_vhead_tv_step ? 0 : tv_ring.batch_tv;
        fin_tv.tokens_bf16 = reinterpret_cast<const Bf16*>(tv_ring.mb_tok_priv);
        if (tv_ring.mb_tok_ext != nullptr) {
            fin_tv.tok_ext_bf16 = reinterpret_cast<const Bf16*>(tv_ring.mb_tok_ext);
        }
        if (!pure_vhead_tv_step && tv_ring.mb_cand_feat16 != nullptr) {
            fin_tv.cand_feat_bf16 = reinterpret_cast<const Bf16*>(tv_ring.mb_cand_feat16);
        }
        fin_tv.desc_i8 = pure_vhead_tv_step ? nullptr : tv_ring.mb_desc16;
        fin_tv.offsets = pure_vhead_tv_step ? nullptr : tv_ring.mb_offsets;
        fin_tv.legal_count = pure_vhead_tv_step ? nullptr : tv_ring.mb_lc;
        fin_tv.events_u32 = qcfg.enable_event_gru ? tv_ring.mb_events : nullptr;
        fin_tv.event_lens = qcfg.enable_event_gru ? tv_ring.mb_event_lens : nullptr;
        fin_tv.event_seq_len = qcfg.enable_event_gru ? tv_ring.max_events : 0;
        fin_tv.event_stride = qcfg.enable_event_gru ? tv_ring.max_events : 0;
        fin_tv.q_payoff = payoff_vec;
        if constexpr (requires { fin_tv.q_lane_lambda_opt; }) {
            fin_tv.q_lane_lambda_opt = cfg.multi_lambda ? tv_ring.mb_lambda : nullptr;
            fin_tv.q_utility_mode = cfg.utility_mode;
        }
        V72ForwardOutput fout_tv{};
        v72_model_forward(privq, ws_privq, fin_tv, fout_tv, true, stream);

        V72LossTargets qtgt_tv{};
        qtgt_tv.q_targets = pure_vhead_tv_step ? nullptr : tv_ring.mb_q_tgt;
        qtgt_tv.q_mask = pure_vhead_tv_step ? nullptr : tv_ring.mb_q_mask;
        qtgt_tv.q_weight = (cfg.q_mse_weight <= 0.0F)
            ? 0.0F
            : ((cfg.dist_q_rank4 ? cfg.q_mse_weight : 1.0F) * tv_scale);
        qtgt_tv.q_huber_delta = cfg.q_huber_delta;
        qtgt_tv.q_rank4_soft_targets =
            (cfg.dist_q_rank4 && !pure_vhead_tv_step) ? tv_ring.mb_q_rk4_soft : nullptr;
        qtgt_tv.q_rank4_mask =
            (cfg.dist_q_rank4 && !pure_vhead_tv_step) ? tv_ring.mb_q_mask : nullptr;
        qtgt_tv.q_rank4_weight = cfg.dist_q_rank4 ? (cfg.q_rk4_weight * tv_scale) : 0.0F;
        qtgt_tv.q_rank4_opp_soft_targets = qboost4_active ? rb.tv_q_rk4_opp_mb : nullptr;
        qtgt_tv.q_rank4_opp_mask = qboost4_active ? tv_ring.mb_q_mask : nullptr;
        qtgt_tv.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
        qtgt_tv.rank4_targets = tv_ring.mb_rank4_hard;
        qtgt_tv.rank4_weight = tv_rk4_base * tv_scale;
        qtgt_tv.hlgauss_weight = 0.0F;
        if constexpr (requires { qtgt_tv.q_lane_lambda_opt; }) {
            qtgt_tv.q_lane_lambda_opt = cfg.multi_lambda ? tv_ring.mb_lambda : nullptr;
            qtgt_tv.q_utility_mode = cfg.utility_mode;
        }
        v72_model_backward_and_loss(privq, ws_privq, fin_tv, qtgt_tv, tv_ring.mb_loss7, stream);
    }
}

void RlPpoRun::step_critic_optimizer() {
    ++privq_opt_step;
    if (cfg.use_muon) {
        V72OptConfig ocfg{};
        ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
        ocfg.lr_adamw = cur_critic_lr;
        ocfg.muon_wd = (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
        ocfg.adam_wd = cfg.critic_wd;
        ocfg.max_grad_norm = cfg.max_grad_norm;
        ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
        ocfg.l2_init_wd = cfg.critic_l2_init_wd;
        ocfg.step_idx = privq_opt_step;
        apply_muon_recipe_cfg(cfg, ocfg);
        v72_model_optimizer_step(privq, opt_privq_muon, ws_privq, ocfg, stream);
    } else {
        const bool use_q_l2i = (cfg.critic_l2_init_wd > 0.0F && privq.init_f32 != nullptr);
        rl_adam_step_model(
            privq,
            opt_privq,
            use_q_l2i ? privq.init_f32 : nullptr,
            cur_critic_lr,
            use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
            cfg.max_grad_norm,
            privq_opt_step,
            stream,
            cfg.adam_beta2,
            cfg.cautious_adamw,
            cfg.cautious_wd
        );
    }
    if (qcfg.enable_s3_equiv) {
        v72_project_s3_equiv(privq, stream);
    }
}

}  // namespace hydra3::v72::rl
