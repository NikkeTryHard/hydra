#include "rl_grad_snr.cuh"

namespace hydra3::v72::rl {

void GradSnrRun::ref_sweep(const V72ModelParams& ref_m, float* dst_lp) {
    for (int t = 0; t < T; ++t) {
        const Sz tu = static_cast<Sz>(t);
        const int tc0 = tc_per_t[tu];
        if (tc0 <= 0) {
            continue;
        }
        const int max_ev = ev_per_t[tu];
        V72ForwardInput fin_r{};
        fin_r.batch = B_half;
        fin_r.total_cands = tc0;
        fin_r.tokens_bf16 = reinterpret_cast<const Bf16*>(
            rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
        );
        if (acfg.is_v73_wire()) {
            fin_r.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_r.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
            );
        }
        fin_r.desc_i8 = rb.desc_compact + tu * ccu * 16U;
        fin_r.offsets = rb.offsets + tu * bu;
        fin_r.legal_count = rb.lc + tu * bu;
        fin_r.events_u32 =
            (acfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
        fin_r.event_lens =
            (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
        fin_r.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
        fin_r.event_stride = acfg.enable_event_gru ? ev_stride : 0;
        fin_r.skip_value_head = true;
        fin_r.skip_belief_heads = true;
        fin_r.skip_q_pub_head = true;
        V72ForwardOutput fout_r{};
        v72_model_forward(ref_m, ws_actor, fin_r, fout_r, false, stream);
        launch_v72_logsoftmax_sample(
            {B_half, 0.0F, 0ULL},
            {fout_r.action_logits,
             nullptr,
             fin_r.offsets,
             fin_r.legal_count,
             dst_lp + tu * ccu,
             nullptr,
             nullptr,
             nullptr,
             nullptr},
            stream
        );
    }
}

void GradSnrRun::sweeps_half() {
    const float* beh_base = has_league ? rb.beh_logp : rb.old_logp;
    // Sweep 1: PrivQ EMA
    const bool pure_v_priv_snr =
        (!cfg.use_q_boost && cfg.alpha_q_start <= 0.0F && cfg.alpha_q_end <= 0.0F &&
         !cfg.dr_control_variate && !cfg.kuba_baseline && cfg.q_rk4_weight <= 0.0F &&
         cfg.q_mse_weight <= 0.0F && !cfg.qboost_4seat);
    for (int t = 0; t < T; ++t) {
        const Sz tu = static_cast<Sz>(t);
        const int tc0 = tc_per_t[tu];
        if (tc0 <= 0) {
            continue;
        }
        const int max_ev = ev_per_t[tu];
        V72ForwardInput fin_q{};
        fin_q.batch = B_half;
        fin_q.total_cands = pure_v_priv_snr ? 0 : tc0;
        fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
            rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
        );
        if (qcfg.is_v73_wire()) {
            fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_q.cand_feat_bf16 = pure_v_priv_snr
                ? nullptr
                : reinterpret_cast<const Bf16*>(
                      rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                  );
        }
        fin_q.desc_i8 = pure_v_priv_snr ? nullptr : (rb.desc_compact + tu * ccu * 16U);
        fin_q.offsets = pure_v_priv_snr ? nullptr : (rb.offsets + tu * bu);
        fin_q.legal_count = pure_v_priv_snr ? nullptr : (rb.lc + tu * bu);
        fin_q.events_u32 =
            (qcfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
        fin_q.event_lens =
            (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
        fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
        fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
        fin_q.skip_value_head = false;
        fin_q.q_payoff = payoff_vec;
        V72ForwardOutput fout_q{};
        v72_model_forward(privq_ema, ws_privq, fin_q, fout_q, false, stream);
        launch_v72_extract_act_rank4_probs(
            B_half,
            fout_q.rank4_logits,
            rb.v_rk4_act + tu * bu * 4U,
            stream
        );
        if (!pure_v_priv_snr) {
            ck(cudaMemcpyAsync(
                   rb.q_priv + tu * ccu,
                   fout_q.action_logits,
                   static_cast<Sz>(tc0) * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "snr cpy q");
        }
        if (cfg.use_q_boost) {
            launch_v72_compute_v_exp(
                B_half,
                {fin_q.offsets,
                 fin_q.legal_count,
                 beh_base + tu * ccu,
                 rb.q_priv + tu * ccu,
                 rb.v_exp + tu * bu,
                 rb.chosen_idx + tu * bu,
                 rb.q_chosen + tu * bu,
                 qboost4_active ? fout_q.action_q4_rel : nullptr,
                 qboost4_active ? (rb.v_exp4_rel + tu * bu * 4U) : nullptr,
                 qboost4_active ? (rb.q_chosen4_rel + tu * bu * 4U) : nullptr},
                stream
            );
        } else {
            launch_v72_compute_v_state_from_rk4(
                B_half,
                rb.v_rk4_act + tu * bu * 4U,
                nullptr,
                cfg.utility_mode,
                cfg.uma_lambda,
                rb.v_exp + tu * bu,
                stream
            );
        }
    }
    if (cfg.kl_ema_beta > 0.0F) {
        ref_sweep(actor_ema, rb.ema_logp);
    }
    if (need_bc_kl) {
        ref_sweep(actor_bc, rb.bc_logp);
    }
}

}  // namespace hydra3::v72::rl
