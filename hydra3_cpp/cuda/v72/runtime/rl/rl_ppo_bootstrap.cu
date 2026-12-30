#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::run_bootstrap_and_gae() {
    batch->extract_lane_rollout_meta_async(rb.meta_post, B, stream);
    const bool eff_unify_trunc = cfg.unify_trunc_head && cfg.use_q_boost;
    bool used_unif_boot = false;
    {
        const bool boot_any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
        mahcu::PacketV72DenseViews bpv{};
        bpv.tok_v71_bf16 = rb.tok71_tmp;
        bpv.desc_i8 = rb.desc_dense_tmp;
        bpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
        bpv.tok_v72_priv_bf16 = rb.boot_priv_tmp;
        bpv.events_u32 = boot_any_eg ? rb.boot_ev_tmp : nullptr;
        bpv.event_lens = boot_any_eg ? rb.boot_evl_tmp : nullptr;
        const bool gh200_boot_early = (use_gh200 && eff_unify_trunc);
        if (is_v73) {
            bpv.tok_ext_bf16 = rb.boot_tok_ext;
            bpv.cand_feat_bf16 = eff_unify_trunc
                ? (gh200_boot_early ? rb.boot_cand_feat_c : rb.cand_feat_d)
                : nullptr;
        }
        bpv.max_events = ev_stride;
        bpv.enable_s3_equiv = acfg.enable_s3_equiv || qcfg.enable_s3_equiv;
        if (gh200_boot_early) {
            bpv.compact_desc_i8 = rb.boot_desc_c;
            bpv.compact_offsets = rb.boot_offs;
            bpv.compact_lc = rb.boot_lc;
            bpv.d_tc2_out = rb.d_tc_tmp;
            bpv.h_tc2_pinned = rb.h_tc_pinned;
            bpv.tc2_ready_event = gh_sync.tc_ev;
            bpv.compact_cap_cands = rb.cap_cands;
        }
        batch->encode_packet_v72_dense_async(bpv, stream);
        if (cfg.multi_lambda) {
            launch_v72_rl_stamp_lambda(
                {rb.boot_pub_tmp, rb.boot_priv_tmp, rb.lane_lid, rb.lane_lambda, B},
                stream
            );
            ck(cudaGetLastError(), "rl boot stamp lambda");
        }
        int boot_tc = 0;
        int boot_ev = boot_any_eg ? ev_stride : 0;
        if (eff_unify_trunc) {
            if (gh200_boot_early) {
                ck(cudaEventSynchronize(gh_sync.tc_ev), "gh200 rl boot sync");
            } else {
                ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "rl boot ztc");
                launch_v72_rl_compact_desc(
                    {rb.desc_dense_tmp,
                     boot_any_eg ? rb.boot_evl_tmp : nullptr,
                     rb.boot_desc_c,
                     rb.boot_offs,
                     rb.boot_lc,
                     rb.d_tc_tmp,
                     B,
                     rb.cap_cands,
                     is_v73 ? rb.cand_feat_d : nullptr,
                     is_v73 ? rb.boot_cand_feat_c : nullptr},
                    stream
                );
                ck(cudaGetLastError(), "rl boot compact");
                ck(cudaMemcpyAsync(
                       rb.h_tc_pinned,
                       rb.d_tc_tmp,
                       2U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "rl boot d2h");
                ck(cudaStreamSynchronize(stream), "rl boot sync");
            }
            boot_tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
            boot_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
        }
        if (eff_unify_trunc && boot_tc > 0) {
            const float inv_tau_b = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
            V72ForwardInput fin_ba{};
            fin_ba.batch = B;
            fin_ba.total_cands = boot_tc;
            fin_ba.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_pub_tmp);
            if (acfg.is_v73_wire()) {
                fin_ba.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                fin_ba.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rb.boot_cand_feat_c);
            }
            fin_ba.desc_i8 = rb.boot_desc_c;
            fin_ba.offsets = rb.boot_offs;
            fin_ba.legal_count = rb.boot_lc;
            fin_ba.events_u32 = (acfg.enable_event_gru && boot_ev > 0) ? rb.boot_ev_tmp : nullptr;
            fin_ba.event_lens = (acfg.enable_event_gru && boot_ev > 0) ? rb.boot_evl_tmp : nullptr;
            fin_ba.event_seq_len = acfg.enable_event_gru ? boot_ev : 0;
            fin_ba.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_ba.skip_value_head = true;
            fin_ba.skip_belief_heads = true;
            fin_ba.skip_q_pub_head = true;
            if (has_league && rb.use_league_slice) {
                RlLeagueSlicePackArgs lpa{};
                lpa.desc_compact_in = rb.boot_desc_c;
                lpa.cand_feat_in = acfg.is_v73_wire() ? rb.boot_cand_feat_c : nullptr;
                lpa.offsets_in = rb.boot_offs;
                lpa.lc_in = rb.boot_lc;
                lpa.opp_desc_out = rb.opp_desc_c;
                lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rb.opp_cand_feat_c : nullptr;
                lpa.opp_offsets_out = rb.opp_offsets;
                lpa.d_tc_opp_out = rb.d_tc_opp;
                lpa.slice_start = rb.league_slice_start;
                lpa.slice_len = rb.league_slice_len;
                lpa.opp_cap_cands = rb.opp_cap_cands;
                launch_v72_league_slice_pack_cands(lpa, stream);
                ck(cudaMemcpyAsync(
                       rb.h_tc_opp_pin,
                       rb.d_tc_opp,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "rl boot d2h tc_opp");
                ck(cudaEventRecord(rb.league_tc_ev, stream), "rl boot rec league_tc_ev");
            }
            V72ForwardOutput fout_ba{};
            v72_model_forward(actor, ws_actor, fin_ba, fout_ba, false, stream);
            launch_v72_logsoftmax_sample(
                {B, inv_tau_b, 0ULL},
                {fout_ba.action_logits,
                 nullptr,
                 rb.boot_offs,
                 rb.boot_lc,
                 rb.boot_beh_logp,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                stream
            );
            if (has_league) {
                const int n_lm = static_cast<int>(league_models.size());
                if (rb.use_league_slice) {
                    ck(cudaEventSynchronize(rb.league_tc_ev), "rl boot sync league_tc_ev");
                    const int tc_opp =
                        static_cast<int>(std::min<U32>(*rb.h_tc_opp_pin, rb.opp_cap_cands));
                    if (tc_opp > 0) {
                        const V72ForwardInput fin_bo = make_league_slice_fwd_input(
                            fin_ba,
                            rb.league_slice_start,
                            rb.league_slice_len,
                            tc_opp,
                            ev_s,
                            rb.opp_desc_c,
                            rb.opp_cand_feat_c,
                            rb.opp_offsets,
                            acfg.is_v73_wire()
                        );
                        for (int m = 0; m < n_lm; ++m) {
                            V72ForwardOutput fout_lg{};
                            v72_model_forward(
                                *league_models[static_cast<Sz>(m)],
                                *ws_league,
                                fin_bo,
                                fout_lg,
                                false,
                                stream
                            );
                            launch_v72_logsoftmax_sample(
                                {rb.league_slice_len, inv_tau_b, 0ULL},
                                {fout_lg.action_logits,
                                 nullptr,
                                 rb.opp_offsets,
                                 rb.boot_lc + static_cast<Sz>(rb.league_slice_start),
                                 rb.opp_logp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr},
                                stream
                            );
                            launch_v72_rl_league_merge_slice(
                                {rb.meta_post,
                                 rb.opp_seat_model,
                                 rb.boot_offs,
                                 rb.boot_lc,
                                 rb.boot_beh_logp,
                                 rb.opp_logp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 rb.boot_beh_logp,
                                 nullptr,
                                 B,
                                 m,
                                 m},
                                rb.opp_offsets,
                                rb.league_slice_start,
                                stream
                            );
                        }
                    }
                } else {
                    for (int m = 0; m < n_lm; ++m) {
                        V72ForwardOutput fout_lg{};
                        v72_model_forward(
                            *league_models[static_cast<Sz>(m)],
                            *ws_league,
                            fin_ba,
                            fout_lg,
                            false,
                            stream
                        );
                        launch_v72_logsoftmax_sample(
                            {B, inv_tau_b, 0ULL},
                            {fout_lg.action_logits,
                             nullptr,
                             rb.boot_offs,
                             rb.boot_lc,
                             rb.opp_logp_tmp,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            stream
                        );
                        launch_v72_rl_league_merge_slice(
                            {rb.meta_post,
                             rb.opp_seat_model,
                             rb.boot_offs,
                             rb.boot_lc,
                             rb.boot_beh_logp,
                             rb.opp_logp_tmp,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             rb.boot_beh_logp,
                             nullptr,
                             B,
                             m,
                             m},
                            nullptr,
                            0,
                            stream
                        );
                    }
                }
            }
        }
        V72ForwardInput fin_b{};
        fin_b.batch = B;
        fin_b.total_cands = (eff_unify_trunc && boot_tc > 0) ? boot_tc : 0;
        fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_priv_tmp);
        if (qcfg.is_v73_wire()) {
            fin_b.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
            fin_b.cand_feat_bf16 = (eff_unify_trunc && boot_tc > 0)
                ? reinterpret_cast<const Bf16*>(rb.boot_cand_feat_c)
                : nullptr;
        }
        fin_b.desc_i8 = (eff_unify_trunc && boot_tc > 0) ? rb.boot_desc_c : nullptr;
        fin_b.offsets = (eff_unify_trunc && boot_tc > 0) ? rb.boot_offs : nullptr;
        fin_b.legal_count = (eff_unify_trunc && boot_tc > 0) ? rb.boot_lc : nullptr;
        fin_b.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
        fin_b.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
        fin_b.event_seq_len = qcfg.enable_event_gru ? (eff_unify_trunc ? boot_ev : ev_stride) : 0;
        fin_b.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
        fin_b.skip_belief_heads = true;
        fin_b.q_payoff = payoff_vec;
        if constexpr (requires { fin_b.q_lane_lambda_opt; }) {
            fin_b.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
            fin_b.q_utility_mode = cfg.utility_mode;
        }
        V72ForwardOutput fout_b{};
        v72_model_forward(privq_ema, ws_privq, fin_b, fout_b, false, stream);
        launch_v72_extract_cur_player(rb.meta_post, rb.boot_cur_player, B, stream);
        launch_v72_extract_boot_rank4_probs(
            B,
            fout_b.rank4_logits,
            rb.boot_cur_player,
            rb.boot_rank4_abs,
            stream
        );
        if (eff_unify_trunc && boot_tc > 0 && fout_b.action_logits != nullptr) {
            launch_v72_compute_boot_v_exp4(
                {rb.boot_offs,
                 rb.boot_lc,
                 rb.boot_cur_player,
                 rb.boot_beh_logp,
                 fout_b.action_logits,
                 nullptr,  // Keep non-acting seats on trained V_state (avoids cold-start w_q_rank4_opp==0 corruption)
                 rb.boot_rank4_abs,
                 cfg.multi_lambda ? rb.lane_lambda : nullptr,
                 rb.boot_v_exp_abs,
                 B,
                 cfg.uma_lambda,
                 cfg.utility_mode},
                stream
            );
            used_unif_boot = true;
        }
    }
    if (cfg.imag_deal_m > 0) {
        ++rng_tick;
        gen_imag_deal_n = run_imag_deal_cv_pass(
            {imag_batch.get(),
             &rb,
             &privq_ema,
             &ws_privq,
             &ecfg,
             payoff_vec,
             cfg.uma_lambda,
             cfg.utility_mode,
             cfg.multi_lambda,
             B,
             cfg.imag_deal_m,
             eff_gamma,
             cfg.seed ^ 0x1A6DEA1ULL,
             rng_tick,
             cfg.imag_deal_anti,
             use_gh200 ? gh_sync.kd_cnt_ev : nullptr},
            stream
        );
        summary.last_imag_deal_n = gen_imag_deal_n;
    }
    launch_v72_gae_4seat_semimdp(
        {T,
         B,
         eff_gamma,
         cfg.gae_lambda,
         cfg.uma_lambda,
         cfg.utility_mode,
         cfg.use_q_boost,
         qboost4_active,
         cur_opp_cv_scale},
        {rb.actor_seat,
         rb.valid_step,
         rb.rewards4,
         rb.ds4_pts,
         rb.term_done,
         rb.kyoku_done,
         rb.term_rank4_abs,
         rb.v_exp,
         rb.boot_rank4_abs,
         cfg.multi_lambda ? rb.lane_lambda : nullptr,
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
         qboost4_active ? rb.adv_raw : nullptr,
         qboost4_active ? rb.opp_cv_unit : nullptr,
         rb.lc},
        stream
    );
    if (qboost4_active && rb.cstar_opp_stats5 != nullptr) {
        ck(cudaMemsetAsync(rb.cstar_opp_stats5, 0, 5U * sizeof(double), stream), "rl zcsopp");
        const int n_tb = T * B;
        const unsigned int blks = static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
        if (blks > 0U) {
            launch_v72_rl_cstar_opp_stats(
                {rb.adv_raw,
                 rb.opp_cv_unit,
                 rb.valid_step,
                 has_league ? rb.hero_mask : nullptr,
                 rb.cstar_opp_stats5,
                 n_tb},
                stream
            );
            ck(cudaGetLastError(), "rl cstar_opp_stats");
        }
        ck(cudaMemcpyAsync(
               rb.h_cstar_opp5,
               rb.cstar_opp_stats5,
               5U * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "rl d2h csopp");
        ck(cudaEventRecord(rb.cstar_opp_ev, stream), "rl rec csopp");
    }

    if (use_gh200 && gh200_fork_pending) {
        ck(cudaEventSynchronize(gh_sync.fork_d2h_ev), "gh200 fork ev sync");
        const Sz nfu = static_cast<Sz>(num_forks);
        finalize_fork_diag(
            gh_sync.h_fork_u8_pin,
            gh_sync.h_fork_u8_pin + nfu,
            gh_sync.h_fork_f32_pin,
            gh_sync.h_fork_f32_pin + nfu,
            gh_sync.h_fork_f32_pin + 2U * nfu,
            gh_sync.h_fork_f32_pin + 3U * nfu,
            gh200_fork_has_regret ? (gh_sync.h_fork_f32_pin + 4U * nfu) : nullptr,
            gh200_fork_has_regret ? (gh_sync.h_fork_f32_pin + 5U * nfu) : nullptr
        );
        gh200_fork_pending = false;
    }
}

}  // namespace hydra3::v72::rl
