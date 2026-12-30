#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::privq_sweep() {
    const Sz bu = static_cast<Sz>(B);
    const Sz ccu = static_cast<Sz>(rb.cap_cands);

    // Sweep 1: Frozen PrivQCritic EMA contiguously across ALL T rollout steps
    const bool run_sd_planned =
        (!critic_only && cfg.search_distill_every > 0 && (rl_gen % cfg.search_distill_every) == 0 &&
         cfg.search_distill_weight > 0.0F);
    const bool pure_v_priv_sweep =
        (!cfg.use_q_boost && cfg.alpha_q_start <= 0.0F && cfg.alpha_q_end <= 0.0F &&
         !cfg.dr_control_variate && !cfg.kuba_baseline && eff_qpub_w <= 0.0F && !regret_active &&
         cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F && !cfg.qboost_4seat &&
         num_forks <= 0 && !run_sd_planned);
    const float* beh_base = has_league ? rb.beh_logp : rb.old_logp;
    for (int t = 0; t < T;) {
        const Sz tu = static_cast<Sz>(t);
        const int tc0 = tc_per_t[tu];
        if (tc0 <= 0) {
            ++t;
            continue;
        }
        const bool can_pair = pack2_enabled && (t + 1 < T) && (tc_per_t[tu + 1U] > 0) &&
            (tc0 + tc_per_t[tu + 1U] <= 2 * cap_cands);
        if (can_pair) {
            const int tc1 = tc_per_t[tu + 1U];
            const int tc_eff = tc0 + tc1;
            const int b_eff = 2 * B;
            const int max_ev = std::max(ev_per_t[tu], ev_per_t[tu + 1U]);
            if (!pure_v_priv_sweep) {
                pack_pair_offsets(
                    B,
                    static_cast<U32>(tc0),
                    rb.offsets + tu * bu,
                    rb.offsets + (tu + 1U) * bu,
                    rb.pack_offsets
                );
                pack_pair_cands(
                    static_cast<U32>(tc0),
                    static_cast<U32>(tc1),
                    rb.desc_compact + tu * ccu * 16U,
                    rb.desc_compact + (tu + 1U) * ccu * 16U,
                    rb.pack_desc,
                    beh_base + tu * ccu,
                    beh_base + (tu + 1U) * ccu,
                    rb.pack_old_logp,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr
                );
                if (qcfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                    constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                    ck(cudaMemcpyAsync(
                           rb.pack_cand_feat,
                           rb.cand_feat_c + tu * ccu * kCfCols,
                           static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToDevice,
                           stream
                       ),
                       "rl pack qcf0");
                    ck(cudaMemcpyAsync(
                           rb.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                           rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                           static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToDevice,
                           stream
                       ),
                       "rl pack qcf1");
                }
            }
            V72ForwardInput fin_q{};
            fin_q.batch = b_eff;
            fin_q.total_cands = pure_v_priv_sweep ? 0 : tc_eff;
            fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (qcfg.is_v73_wire()) {
                fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_q.cand_feat_bf16 =
                    pure_v_priv_sweep ? nullptr : reinterpret_cast<const Bf16*>(rb.pack_cand_feat);
            }
            fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : rb.pack_desc;
            fin_q.offsets = pure_v_priv_sweep ? nullptr : rb.pack_offsets;
            fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rb.lc + tu * bu);
            fin_q.events_u32 =
                (qcfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
            fin_q.event_lens =
                (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
            fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
            fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_q.skip_value_head = false;
            fin_q.emit_regret_head = regret_active;
            fin_q.q_payoff = payoff_vec;
            if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                fin_q.q_utility_mode = cfg.utility_mode;
            }
            V72ForwardOutput fout_q{};
            v72_model_forward(privq_ema, ws_privq, fin_q, fout_q, false, stream);
            launch_v72_extract_act_rank4_probs(
                b_eff,
                fout_q.rank4_logits,
                rb.v_rk4_act + tu * bu * 4U,
                stream
            );
            if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                launch_v72_extract_q_rank4_probs_bf16(
                    {fout_q.q_rank4_logits,
                     rb.priv_q_rk4_bf16 + tu * ccu * 4U,
                     rb.priv_q_rk4_bf16 + (tu + 1U) * ccu * 4U,
                     tc0,
                     tc1},
                    stream
                );
            }
            if (eff_vh_priv_beta > 0.0F) {
                launch_v72_extract_priv_vh_probs_bf16(
                    {fout_q.rank4_logits,
                     fout_q.hlgauss_logits,
                     rb.priv_v_rk4_bf16 + tu * bu * 16U,
                     rb.priv_v_hlg_bf16 + tu * bu * static_cast<Sz>(acfg.hl_gauss_bins),
                     b_eff,
                     acfg.hl_gauss_bins},
                    stream
                );
            }
            if (!pure_v_priv_sweep) {
                unpack_pair_f32(
                    static_cast<U32>(tc0),
                    static_cast<U32>(tc1),
                    fout_q.action_logits,
                    rb.q_priv + tu * ccu,
                    rb.q_priv + (tu + 1U) * ccu
                );
                if (regret_active && fout_q.regret_logits != nullptr) {
                    unpack_pair_f32(
                        static_cast<U32>(tc0),
                        static_cast<U32>(tc1),
                        fout_q.regret_logits,
                        rb.regret_priv + tu * ccu,
                        rb.regret_priv + (tu + 1U) * ccu
                    );
                }
            }
            if (cfg.use_q_boost) {
                launch_v72_compute_v_exp(
                    b_eff,
                    {rb.pack_offsets,
                     rb.lc + tu * bu,
                     rb.pack_old_logp,
                     fout_q.action_logits,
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
                    b_eff,
                    rb.v_rk4_act + tu * bu * 4U,
                    cfg.multi_lambda ? rb.lane_lambda : nullptr,
                    cfg.utility_mode,
                    cfg.uma_lambda,
                    rb.v_exp + tu * bu,
                    stream
                );
            }
            t += 2;
        } else {
            const int max_ev = ev_per_t[tu];
            V72ForwardInput fin_q{};
            fin_q.batch = B;
            fin_q.total_cands = pure_v_priv_sweep ? 0 : tc0;
            fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (qcfg.is_v73_wire()) {
                fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_q.cand_feat_bf16 = pure_v_priv_sweep
                    ? nullptr
                    : reinterpret_cast<const Bf16*>(
                          rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                      );
            }
            fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : (rb.desc_compact + tu * ccu * 16U);
            fin_q.offsets = pure_v_priv_sweep ? nullptr : (rb.offsets + tu * bu);
            fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rb.lc + tu * bu);
            fin_q.events_u32 =
                (qcfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
            fin_q.event_lens =
                (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
            fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
            fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_q.skip_value_head = false;
            fin_q.emit_regret_head = regret_active;
            fin_q.q_payoff = payoff_vec;
            if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                fin_q.q_utility_mode = cfg.utility_mode;
            }
            V72ForwardOutput fout_q{};
            v72_model_forward(privq_ema, ws_privq, fin_q, fout_q, false, stream);
            launch_v72_extract_act_rank4_probs(
                B,
                fout_q.rank4_logits,
                rb.v_rk4_act + tu * bu * 4U,
                stream
            );
            if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                launch_v72_extract_q_rank4_probs_bf16(
                    {fout_q.q_rank4_logits, rb.priv_q_rk4_bf16 + tu * ccu * 4U, nullptr, tc0, 0},
                    stream
                );
            }
            if (eff_vh_priv_beta > 0.0F) {
                launch_v72_extract_priv_vh_probs_bf16(
                    {fout_q.rank4_logits,
                     fout_q.hlgauss_logits,
                     rb.priv_v_rk4_bf16 + tu * bu * 16U,
                     rb.priv_v_hlg_bf16 + tu * bu * static_cast<Sz>(acfg.hl_gauss_bins),
                     B,
                     acfg.hl_gauss_bins},
                    stream
                );
            }
            if (!pure_v_priv_sweep) {
                ck(cudaMemcpyAsync(
                       rb.q_priv + tu * ccu,
                       fout_q.action_logits,
                       static_cast<Sz>(tc0) * sizeof(float),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "copy q_priv sweep");
                if (regret_active && fout_q.regret_logits != nullptr) {
                    ck(cudaMemcpyAsync(
                           rb.regret_priv + tu * ccu,
                           fout_q.regret_logits,
                           static_cast<Sz>(tc0) * sizeof(float),
                           cudaMemcpyDeviceToDevice,
                           stream
                       ),
                       "copy regret_priv sweep");
                }
            }
            if (cfg.use_q_boost) {
                launch_v72_compute_v_exp(
                    B,
                    {rb.offsets + tu * bu,
                     rb.lc + tu * bu,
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
                    B,
                    rb.v_rk4_act + tu * bu * 4U,
                    cfg.multi_lambda ? rb.lane_lambda : nullptr,
                    cfg.utility_mode,
                    cfg.uma_lambda,
                    rb.v_exp + tu * bu,
                    stream
                );
            }
            ++t;
        }
    }
}

void RlPpoRun::actor_ref_sweep(
    const V72ModelParams& ref_model,
    float* dst_logp_buf,
    float* pack_tmp_buf
) {
    const Sz bu = static_cast<Sz>(B);
    const Sz ccu = static_cast<Sz>(rb.cap_cands);
    for (int t = 0; t < T;) {
        const Sz tu = static_cast<Sz>(t);
        const int tc0 = tc_per_t[tu];
        if (tc0 <= 0) {
            ++t;
            continue;
        }
        const bool can_pair = pack2_enabled && (t + 1 < T) && (tc_per_t[tu + 1U] > 0) &&
            (tc0 + tc_per_t[tu + 1U] <= 2 * cap_cands);
        if (can_pair) {
            const int tc1 = tc_per_t[tu + 1U];
            const int tc_eff = tc0 + tc1;
            const int b_eff = 2 * B;
            const int max_ev = std::max(ev_per_t[tu], ev_per_t[tu + 1U]);
            pack_pair_offsets(
                B,
                static_cast<U32>(tc0),
                rb.offsets + tu * bu,
                rb.offsets + (tu + 1U) * bu,
                rb.pack_offsets
            );
            pack_pair_cands(
                static_cast<U32>(tc0),
                static_cast<U32>(tc1),
                rb.desc_compact + tu * ccu * 16U,
                rb.desc_compact + (tu + 1U) * ccu * 16U,
                rb.pack_desc,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr
            );
            if (acfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                ck(cudaMemcpyAsync(
                       rb.pack_cand_feat,
                       rb.cand_feat_c + tu * ccu * kCfCols,
                       static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack rcf0");
                ck(cudaMemcpyAsync(
                       rb.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                       rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                       static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack rcf1");
            }
            V72ForwardInput fin_anc{};
            fin_anc.batch = b_eff;
            fin_anc.total_cands = tc_eff;
            fin_anc.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
            );
            if (acfg.is_v73_wire()) {
                fin_anc.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_anc.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rb.pack_cand_feat);
            }
            fin_anc.desc_i8 = rb.pack_desc;
            fin_anc.offsets = rb.pack_offsets;
            fin_anc.legal_count = rb.lc + tu * bu;
            fin_anc.events_u32 =
                (acfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
            fin_anc.event_lens =
                (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
            fin_anc.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_anc.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_anc.skip_value_head = true;
            fin_anc.skip_belief_heads = true;
            fin_anc.skip_q_pub_head = true;
            V72ForwardOutput fout_a{};
            v72_model_forward(ref_model, ws_actor, fin_anc, fout_a, false, stream);
            launch_v72_logsoftmax_sample(
                {b_eff, 0.0F, 0ULL},
                {fout_a.action_logits,
                 nullptr,
                 rb.pack_offsets,
                 rb.lc + tu * bu,
                 pack_tmp_buf,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                stream
            );
            unpack_pair_f32(
                static_cast<U32>(tc0),
                static_cast<U32>(tc1),
                pack_tmp_buf,
                dst_logp_buf + tu * ccu,
                dst_logp_buf + (tu + 1U) * ccu
            );
            t += 2;
        } else {
            const int max_ev = ev_per_t[tu];
            V72ForwardInput fin_anc{};
            fin_anc.batch = B;
            fin_anc.total_cands = tc0;
            fin_anc.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
            );
            if (acfg.is_v73_wire()) {
                fin_anc.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_anc.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                    rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
                );
            }
            fin_anc.desc_i8 = rb.desc_compact + tu * ccu * 16U;
            fin_anc.offsets = rb.offsets + tu * bu;
            fin_anc.legal_count = rb.lc + tu * bu;
            fin_anc.events_u32 =
                (acfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
            fin_anc.event_lens =
                (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
            fin_anc.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_anc.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_anc.skip_value_head = true;
            fin_anc.skip_belief_heads = true;
            fin_anc.skip_q_pub_head = true;
            V72ForwardOutput fout_a{};
            v72_model_forward(ref_model, ws_actor, fin_anc, fout_a, false, stream);
            launch_v72_logsoftmax_sample(
                {B, 0.0F, 0ULL},
                {fout_a.action_logits,
                 nullptr,
                 rb.offsets + tu * bu,
                 rb.lc + tu * bu,
                 dst_logp_buf + tu * ccu,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                stream
            );
            ++t;
        }
    }
}

void RlPpoRun::run_post_rollout_sweeps() {
    privq_sweep();
    tv_capture_and_blend();
    fork_rollout();
    if (!critic_only) {
        actor_ref_sweep(actor_ema, rb.ema_logp, rb.pack_ema_logp);
        if (want_bc_fwd) {
            actor_ref_sweep(actor_bc, rb.bc_logp, rb.pack_bc_logp);
        }
    }
}

}  // namespace hydra3::v72::rl
