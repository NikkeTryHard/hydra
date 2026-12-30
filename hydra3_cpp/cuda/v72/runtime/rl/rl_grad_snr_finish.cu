#include "rl_grad_snr.cuh"

namespace hydra3::v72::rl {

void GradSnrRun::run_half(
    mahcu::CudaBatch& cur_batch,
    mahcu::AivatLaneState* cur_aivat_states,
    U64 base_seed,
    U64& ep_ctr,
    U32 stream_salt,
    bool compute_grad,
    bool accum_cstar,
    bool need_gae,
    bool accum_aivat
) {
    rollout_half(cur_batch, cur_aivat_states, base_seed, ep_ctr, stream_salt);
    if (!compute_grad && !need_gae) {
        return;
    }
    sweeps_half();
    const bool used_unif_boot = bootstrap_half(cur_batch);
    finish_half(base_seed, compute_grad, accum_cstar, accum_aivat, used_unif_boot);
}

void GradSnrRun::finish_half(
    U64 base_seed,
    bool compute_grad,
    bool accum_cstar,
    bool accum_aivat,
    bool used_unif_boot
) {
    if (cfg.imag_deal_m > 0) {
        ++rng_tick;
        wave_imag_deal_n += run_imag_deal_cv_pass(
            {imag_batch.get(),
             &rb,
             &privq_ema,
             &ws_privq,
             &ecfg,
             payoff_vec,
             cfg.uma_lambda,
             cfg.utility_mode,
             false,
             B_half,
             cfg.imag_deal_m,
             eff_gamma,
             base_seed ^ 0x1A6DEA1ULL,
             rng_tick,
             cfg.imag_deal_anti},
            stream
        );
    }
    launch_v72_gae_4seat_semimdp(
        {T,
         B_half,
         eff_gamma,
         cfg.gae_lambda,
         cfg.uma_lambda,
         cfg.utility_mode,
         cfg.use_q_boost,
         qboost4_active,
         qboost4_active ? alpha_q_eval : 0.0F},
        {rb.actor_seat,
         rb.valid_step,
         rb.rewards4,
         rb.ds4_pts,
         rb.term_done,
         rb.kyoku_done,
         rb.term_rank4_abs,
         rb.v_exp,
         rb.boot_rank4_abs,
         nullptr,
         rb.adv,
         rb.ret,
         rb.rank4_soft_tgt,
         rb.hlgauss_tgt,
         rb.hlgauss_mask,
         cfg.use_q_boost ? rb.q_chosen : nullptr,
         rb.v_rk4_act,
         used_unif_boot ? rb.boot_v_exp_abs : nullptr,
         qboost4_active ? rb.v_exp4_rel : nullptr,
         qboost4_active ? rb.q_chosen4_rel : nullptr,
         (cfg.aivat_in_rl || cfg.imag_deal_m > 0) ? rb.chance_cv4 : nullptr,
         nullptr,
         nullptr,
         rb.lc},
        stream
    );
    if (accum_aivat && vr2_active) {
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
        ga.games = B_half;
        ga.gamma = eff_gamma;
        ga.gae_lambda = cfg.gae_lambda;
        ga.num_channels = kV72Vr2RidgeDim;
        ga.score_wt_tb = rb.score_wt;
        if (cfg.dr_control_variate && alpha_q_eval > 1.0e-6F) {
            ga.q_chosen_tb = rb.q_chosen;
            ga.v_exp_tb = rb.v_exp;
            ga.cat_win_tb = rb.cat_win;
            ga.dr_alpha_q = alpha_q_eval;
            ga.dr_adv_clip = cfg.adv_clip;
            ga.dr_use_cstar = cfg.adaptive_dr_cstar;
            for (int k = 0; k < 4; ++k) {
                ga.dr_cstar_cat[k] = std::min(alpha_q_eval, cstar_cat[k]);
            }
        }
        launch_v72_aivat_rl_accum_gram(ga, stream);
    }
    if (accum_cstar && cfg.dr_control_variate && rb.cstar_stats8 != nullptr) {
        RlDecoupledCstarArgs dca{};
        dca.offsets_tb = rb.offsets;
        dca.lc_tb = rb.lc;
        dca.chosen_idx_tb = rb.chosen_idx;
        dca.cat_win_tb = rb.cat_win;
        dca.valid_tb = rb.valid_step;
        dca.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
        dca.old_logp_tc = rb.old_logp;
        dca.q_priv_tc = rb.q_priv;
        dca.adv_tb = rb.adv;
        dca.v_exp_tb = rb.v_exp;
        dca.v_rk4_act_tb4 = rb.v_rk4_act;
        dca.lane_lambda_b = nullptr;
        dca.cstar_stats8_out = rb.cstar_stats8;
        dca.horizon = T;
        dca.games = B_half;
        dca.cap_cands = static_cast<U32>(rb.cap_cands);
        dca.uma_lambda = cfg.uma_lambda;
        dca.utility_mode = cfg.utility_mode;
        dca.adv_clip = cfg.adv_clip;
        dca.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
        launch_v72_accum_decoupled_cstar(dca, stream);
    }
    if (!compute_grad) {
        return;
    }

    // Pure Actor Policy Gradient backward pass (all trainable actor params, aux weights=0!)
    actor.zero_grad(stream);
    ck(cudaMemsetAsync(rb.reg_metrics6, 0, 6U * sizeof(float), stream), "snr zero regm6");
    if (has_league) {
        launch_v72_count_hero_per_tick(rb.hero_mask, T, B_half, rb.hero_cnt_t_dev, stream);
        ck(cudaMemcpyAsync(
               rb.h_hero_cnt_t,
               rb.hero_cnt_t_dev,
               static_cast<Sz>(T) * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h hero_cnt");
        ck(cudaStreamSynchronize(stream), "snr sync hero_cnt");
    }
    const float inv_t_snr = 1.0F / static_cast<float>(T);
    for (int t = 0; t < T; ++t) {
        const Sz tu = static_cast<Sz>(t);
        const int tc = tc_per_t[tu];
        if (tc <= 0) {
            continue;
        }
        const float dec_scale = has_league
            ? (inv_t_snr / static_cast<float>(std::max<U32>(1U, rb.h_hero_cnt_t[tu])))
            : (1.0F / static_cast<float>(T * B_half));
        const int max_ev = ev_per_t[tu];
        V72ForwardInput fin_a{};
        fin_a.batch = B_half;
        fin_a.total_cands = tc;
        fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
            rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
        );
        if (acfg.is_v73_wire()) {
            fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
            );
        }
        fin_a.desc_i8 = rb.desc_compact + tu * ccu * 16U;
        fin_a.offsets = rb.offsets + tu * bu;
        fin_a.legal_count = rb.lc + tu * bu;
        fin_a.events_u32 =
            (acfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
        fin_a.event_lens =
            (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
        fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
        fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
        fin_a.skip_value_head = true;
        fin_a.skip_belief_heads = true;
        fin_a.skip_q_pub_head = true;
        V72ForwardOutput fout_a{};
        v72_model_forward(actor, ws_actor, fin_a, fout_a, true, stream);
        const std::uint8_t* hmask_ptr = has_league ? (rb.hero_mask + tu * bu) : nullptr;
        AllActionsQPrivConfig qpcfg{};
        qpcfg.batch = B_half;
        qpcfg.alpha_q = alpha_q_eval;
        qpcfg.adv_clip = cfg.adv_clip;
        qpcfg.clip_lo = cfg.clip_lo;
        qpcfg.clip_hi = cfg.clip_hi;
        qpcfg.dual_clip = cfg.dual_clip;
        qpcfg.loss_scale = dec_scale;
        qpcfg.dr_control_variate = cfg.dr_control_variate;
        qpcfg.live_vpi = cfg.live_vpi && (alpha_q_eval > 0.0F || cfg.use_q_boost);
        qpcfg.kuba_baseline = cfg.kuba_baseline;
        qpcfg.adaptive_cstar = cfg.adaptive_dr_cstar && (alpha_q_eval > 0.0F);
        qpcfg.is_on_policy_ep0 = true;
        qpcfg.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
        qpcfg.dr_p_gate_p0 = cfg.dr_p_gate_p0;
        qpcfg.use_hbspo = cfg.use_hbspo;
        qpcfg.hbspo_eps_mult = cfg.hbspo_eps_mult;
        qpcfg.hbspo_r_max = cfg.hbspo_r_max;
        for (int k = 0; k < 4; ++k) {
            qpcfg.cstar_cat[k] = std::min(alpha_q_eval, cstar_cat[k]);
        }
        launch_v72_all_actions_qpriv_loss(
            qpcfg,
            {fin_a.offsets,
             fin_a.legal_count,
             rb.chosen_idx + tu * bu,
             fout_a.action_logits,
             rb.old_logp + tu * ccu,
             rb.q_priv + tu * ccu,
             rb.adv + tu * bu,
             rb.d_logits_ext,
             nullptr,
             nullptr,
             hmask_ptr,
             rb.cat_win + tu * bu,
             nullptr},
            stream
        );
        RlRegV72Config rcfg{};
        rcfg.batch = B_half;
        rcfg.kl_ema_beta = cfg.kl_ema_beta;
        rcfg.kl_ema_forward = cfg.kl_ema_forward;
        rcfg.kl_bc_beta = need_bc_kl ? cfg.kl_bc_beta : 0.0F;
        rcfg.kl_old_beta = cfg.kl_old_beta;
        rcfg.kl_unif_beta = cfg.kl_unif_beta;
        rcfg.ent_alpha0 *= cfg.ent_scale;
        rcfg.ent_alpha1 *= cfg.ent_scale;
        rcfg.ent_alpha2 *= cfg.ent_scale;
        rcfg.ent_alpha3 *= cfg.ent_scale;
        for (int k = 0; k < 4; ++k) {
            rcfg.kl_unif_fwd_w[k] = cfg.kl_unif_fwd_w[k];
        }
        rcfg.kl_riichi_dama_beta = cfg.kl_riichi_dama_beta;
        rcfg.p_dama_target = cfg.p_dama_target;
        rcfg.kl_riichi_dama_one_sided = cfg.kl_riichi_dama_one_sided;
        rcfg.loss_scale = dec_scale;
        launch_v72_rl_reg_loss_bwd(
            rcfg,
            {fin_a.offsets,
             fin_a.legal_count,
             rb.cat_win + tu * bu,
             fout_a.action_logits,
             rb.old_logp + tu * ccu,
             (cfg.kl_ema_beta > 0.0F) ? (rb.ema_logp + tu * ccu) : nullptr,
             need_bc_kl ? (rb.bc_logp + tu * ccu) : nullptr,
             rb.d_logits_ext,
             rb.reg_metrics6,
             hmask_ptr,
             fin_a.desc_i8,
             fin_a.tokens_bf16},
            stream
        );
        if (has_league) {
            launch_v72_rl_mask_nonhero_dlogits(
                {fin_a.offsets, fin_a.legal_count, rb.hero_mask + tu * bu, rb.d_logits_ext, B_half},
                stream
            );
            ck(cudaGetLastError(), "snr mask nonhero");
        }
        V72LossTargets tgt{};
        tgt.external_d_logits_f32 = rb.d_logits_ext;
        tgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        v72_model_backward_and_loss(actor, ws_actor, fin_a, tgt, nullptr, stream);
    }
}

void GradSnrRun::update_cstar_ema() {
    if (!cfg.adaptive_dr_cstar || rb.cstar_stats8 == nullptr) {
        return;
    }
    ck(cudaMemcpyAsync(
           rb.h_cstar_pinned,
           rb.cstar_stats8,
           8U * sizeof(float),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "snr d2h cstar");
    ck(cudaStreamSynchronize(stream), "snr sync cstar");
    update_tether_eb_cstar(
        rb.h_cstar_pinned,
        ema_cstar_num,
        ema_cstar_den,
        has_cstar_ema,
        cstar_cat
    );
}

}  // namespace hydra3::v72::rl
