#include "rl_grad_snr.cuh"

namespace hydra3::v72::rl {

bool GradSnrRun::bootstrap_half(mahcu::CudaBatch& cur_batch) {
    cur_batch.extract_lane_rollout_meta_async(rb.meta_post, B_half, stream);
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
        if (is_v73) {
            bpv.tok_ext_bf16 = rb.boot_tok_ext;
            bpv.cand_feat_bf16 = eff_unify_trunc ? rb.cand_feat_d : nullptr;
        }
        bpv.max_events = ev_stride;
        bpv.enable_s3_equiv = acfg.enable_s3_equiv || qcfg.enable_s3_equiv;
        cur_batch.encode_packet_v72_dense_async(bpv, stream);
        int boot_tc = 0;
        int boot_ev = boot_any_eg ? ev_stride : 0;
        if (eff_unify_trunc) {
            ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "snr boot ztc");
            launch_v72_rl_compact_desc(
                {rb.desc_dense_tmp,
                 boot_any_eg ? rb.boot_evl_tmp : nullptr,
                 rb.boot_desc_c,
                 rb.boot_offs,
                 rb.boot_lc,
                 rb.d_tc_tmp,
                 B_half,
                 rb.cap_cands,
                 is_v73 ? rb.cand_feat_d : nullptr,
                 is_v73 ? rb.boot_cand_feat_c : nullptr},
                stream
            );
            ck(cudaGetLastError(), "snr boot compact");
            ck(cudaMemcpyAsync(
                   rb.h_tc_pinned,
                   rb.d_tc_tmp,
                   2U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "snr boot d2h");
            ck(cudaStreamSynchronize(stream), "snr boot sync");
            boot_tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
            boot_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
        }
        if (eff_unify_trunc && boot_tc > 0) {
            V72ForwardInput fin_ba{};
            fin_ba.batch = B_half;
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
                   "snr boot d2h tc_opp");
                ck(cudaEventRecord(rb.league_tc_ev, stream), "snr boot rec league_tc_ev");
            }
            V72ForwardOutput fout_ba{};
            v72_model_forward(actor, ws_actor, fin_ba, fout_ba, false, stream);
            launch_v72_logsoftmax_sample(
                {B_half, inv_tau, 0ULL},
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
                    ck(cudaEventSynchronize(rb.league_tc_ev), "snr boot sync league_tc_ev");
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
                                {rb.league_slice_len, inv_tau, 0ULL},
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
                                 B_half,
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
                            {B_half, inv_tau, 0ULL},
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
                             B_half,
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
        fin_b.batch = B_half;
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
        V72ForwardOutput fout_b{};
        v72_model_forward(privq_ema, ws_privq, fin_b, fout_b, false, stream);
        launch_v72_extract_cur_player(rb.meta_post, rb.boot_cur_player, B_half, stream);
        launch_v72_extract_boot_rank4_probs(
            B_half,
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
                 nullptr,
                 rb.boot_v_exp_abs,
                 B_half,
                 cfg.uma_lambda,
                 cfg.utility_mode},
                stream
            );
            used_unif_boot = true;
        }
    }
    return used_unif_boot;
}

}  // namespace hydra3::v72::rl
