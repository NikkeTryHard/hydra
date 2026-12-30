#include "rl_grad_snr.cuh"

namespace hydra3::v72::rl {

void GradSnrRun::rollout_half(
    mahcu::CudaBatch& cur_batch,
    mahcu::AivatLaneState* cur_aivat_states,
    U64 base_seed,
    U64& ep_ctr,
    U32 stream_salt
) {
    if (vr2_active) {
        ck(cudaMemsetAsync(rb.chance_cv4, 0, static_cast<Sz>(T) * bu * 4U * sizeof(float), stream),
           "snr zero cv4");
        ck(cudaMemsetAsync(
               rb.aivat_delta_ch,
               0,
               static_cast<Sz>(T) * bu * 4U * static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               stream
           ),
           "snr zero delta21");
    }
    if (cfg.imag_deal_m > 0) {
        ck(cudaMemsetAsync(rb.kd_cnt, 0, sizeof(U32), stream), "snr zero kd_cnt");
    }
    for (int t = 0; t < T; ++t) {
        const Sz tu = static_cast<Sz>(t);
        auto* pub_t = rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats);
        auto* priv_t = rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats);
        auto* ev_t = rb.events_u32 + tu * bu * ev_s;
        auto* evl_t = rb.event_lens + tu * bu;
        auto* desc_t = rb.desc_compact + tu * ccu * 16U;
        auto* off_t = rb.offsets + tu * bu;
        auto* lc_t = rb.lc + tu * bu;
        cur_batch.extract_lane_rollout_meta_async(rb.meta_pre, B_half, stream);
        const bool any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = rb.tok71_tmp;
        pv.desc_i8 = rb.desc_dense_tmp;
        pv.tok_v72_pub_bf16 = pub_t;
        pv.events_u32 = any_eg ? ev_t : nullptr;
        pv.event_lens = any_eg ? evl_t : nullptr;
        pv.tok_v72_priv_bf16 = priv_t;
        if (is_v73) {
            pv.tok_ext_bf16 = rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
            pv.cand_feat_bf16 = rb.cand_feat_d;
        }
        pv.max_events = ev_stride;
        pv.enable_s3_equiv = acfg.enable_s3_equiv;
        cur_batch.encode_packet_v72_dense_async(pv, stream);
        ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "snr zero tc2");
        launch_v72_rl_compact_desc(
            {rb.desc_dense_tmp,
             any_eg ? evl_t : nullptr,
             desc_t,
             off_t,
             lc_t,
             rb.d_tc_tmp,
             B_half,
             rb.cap_cands,
             is_v73 ? rb.cand_feat_d : nullptr,
             is_v73 ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)) : nullptr},
            stream
        );
        ck(cudaGetLastError(), "snr compact desc");
        ck(cudaMemcpyAsync(
               rb.h_tc_pinned,
               rb.d_tc_tmp,
               2U * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "snr d2h tc2");
        ck(cudaStreamSynchronize(stream), "snr sync tc2");
        const int tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
        const int max_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
        tc_per_t[tu] = tc;
        ev_per_t[tu] = max_ev;
        if (tc <= 0) {
            ck(cudaMemsetAsync(rb.valid_step + tu * bu, 0, bu, stream), "snr zero valid tc0");
            cur_batch.reset_with_epoch_async(next_seed(base_seed, ep_ctr), stream);
            if (cfg.aivat_in_rl) {
                mahcu::aivat_rl_sync_reset_lanes_async(
                    cur_batch,
                    cur_aivat_states,
                    nullptr,
                    stream
                );
            }
            continue;
        }
        V72ForwardInput fin_a{};
        fin_a.batch = B_half;
        fin_a.total_cands = tc;
        fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(pub_t);
        if (acfg.is_v73_wire()) {
            fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols)
            );
        }
        fin_a.desc_i8 = desc_t;
        fin_a.offsets = off_t;
        fin_a.legal_count = lc_t;
        fin_a.events_u32 = (acfg.enable_event_gru && max_ev > 0) ? ev_t : nullptr;
        fin_a.event_lens = (acfg.enable_event_gru && max_ev > 0) ? evl_t : nullptr;
        fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
        fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
        fin_a.skip_value_head = true;
        fin_a.skip_belief_heads = true;
        fin_a.skip_q_pub_head = true;
        if (has_league && rb.use_league_slice) {
            RlLeagueSlicePackArgs lpa{};
            lpa.desc_compact_in = desc_t;
            lpa.cand_feat_in = acfg.is_v73_wire()
                ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                : nullptr;
            lpa.offsets_in = off_t;
            lpa.lc_in = lc_t;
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
               "snr d2h tc_opp");
            ck(cudaEventRecord(rb.league_tc_ev, stream), "snr rec league_tc_ev");
        }
        V72ForwardOutput fout_a{};
        v72_model_forward(actor, ws_actor, fin_a, fout_a, false, stream);
        ++rng_tick;
        launch_v72_logsoftmax_sample(
            {B_half, inv_tau, rng_tick, base_seed, stream_salt},
            {fout_a.action_logits,
             desc_t,
             off_t,
             lc_t,
             rb.old_logp + tu * ccu,
             rb.chosen_idx + tu * bu,
             rb.actions_tmp,
             rb.cat_win + tu * bu,
             nullptr,
             (rb.score_wt != nullptr) ? (rb.score_wt + tu * bu) : nullptr,
             nullptr,
             nullptr,
             fin_a.tokens_bf16},
            stream
        );
        if (has_league) {
            const int n_lm = static_cast<int>(league_models.size());
            if (rb.use_league_slice) {
                ck(cudaEventSynchronize(rb.league_tc_ev), "snr sync league_tc_ev");
                const int tc_opp =
                    static_cast<int>(std::min<U32>(*rb.h_tc_opp_pin, rb.opp_cap_cands));
                if (tc_opp <= 0) {
                    launch_v72_rl_league_merge_slice(
                        {rb.meta_pre,
                         rb.opp_seat_model,
                         off_t,
                         lc_t,
                         rb.old_logp + tu * ccu,
                         nullptr,
                         nullptr,
                         nullptr,
                         rb.actions_tmp,
                         rb.chosen_idx + tu * bu,
                         rb.beh_logp + tu * ccu,
                         rb.hero_mask + tu * bu,
                         B_half,
                         0,
                         0},
                        rb.opp_offsets,
                        rb.league_slice_start,
                        stream
                    );
                } else {
                    const V72ForwardInput fin_opp = make_league_slice_fwd_input(
                        fin_a,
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
                            fin_opp,
                            fout_lg,
                            false,
                            stream
                        );
                        ++rng_tick;
                        launch_v72_logsoftmax_sample(
                            {rb.league_slice_len,
                             inv_tau,
                             rng_tick,
                             base_seed,
                             stream_salt + static_cast<U32>(m + 1)},
                            {fout_lg.action_logits,
                             rb.opp_desc_c,
                             rb.opp_offsets,
                             lc_t + static_cast<Sz>(rb.league_slice_start),
                             rb.opp_logp_tmp,
                             rb.opp_chosen_idx_tmp,
                             rb.opp_actions_tmp,
                             nullptr},
                            stream
                        );
                        launch_v72_rl_league_merge_slice(
                            {rb.meta_pre,
                             rb.opp_seat_model,
                             off_t,
                             lc_t,
                             rb.old_logp + tu * ccu,
                             rb.opp_logp_tmp,
                             rb.opp_chosen_idx_tmp,
                             rb.opp_actions_tmp,
                             rb.actions_tmp,
                             rb.chosen_idx + tu * bu,
                             rb.beh_logp + tu * ccu,
                             rb.hero_mask + tu * bu,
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
                        fin_a,
                        fout_lg,
                        false,
                        stream
                    );
                    ++rng_tick;
                    launch_v72_logsoftmax_sample(
                        {B_half,
                         inv_tau,
                         rng_tick,
                         base_seed,
                         stream_salt + static_cast<U32>(m + 1)},
                        {fout_lg.action_logits,
                         desc_t,
                         off_t,
                         lc_t,
                         rb.opp_logp_tmp,
                         rb.opp_chosen_idx_tmp,
                         rb.opp_actions_tmp,
                         nullptr},
                        stream
                    );
                    launch_v72_rl_league_merge_slice(
                        {rb.meta_pre,
                         rb.opp_seat_model,
                         off_t,
                         lc_t,
                         rb.old_logp + tu * ccu,
                         rb.opp_logp_tmp,
                         rb.opp_chosen_idx_tmp,
                         rb.opp_actions_tmp,
                         rb.actions_tmp,
                         rb.chosen_idx + tu * bu,
                         rb.beh_logp + tu * ccu,
                         rb.hero_mask + tu * bu,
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
        if (cfg.aivat_in_rl) {
            for (int s = 0; s < 4; ++s) {
                cur_batch.aivat_pre_action_ura_async(
                    rb.actions_tmp,
                    cur_aivat_states + static_cast<Sz>(s) * bu,
                    stream
                );
            }
        }
        cur_batch.step_cohort_async(rb.actions_tmp, stream, true);
        cur_batch.extract_lane_rollout_meta_async(rb.meta_post, B_half, stream);
        launch_v72_rl_reward_delta4(
            {rb.meta_pre,
             rb.meta_post,
             nullptr,
             rb.actor_seat + tu * bu,
             rb.valid_step + tu * bu,
             rb.rewards4 + tu * bu * 4U,
             rb.ds4_pts + tu * bu * 4U,
             rb.term_done + tu * bu,
             rb.kyoku_done + tu * bu,
             rb.term_rank4_abs + tu * bu * 4U,
             nullptr,
             B_half,
             cfg.uma_lambda,
             cfg.utility_mode,
             cfg.score_shaping_weight,
             nullptr},
            stream
        );
        ck(cudaGetLastError(), "snr reward delta4");
        if (cfg.aivat_in_rl) {
            cur_batch.aivat_observe_post_step_4seat_async({cur_aivat_states, B_half}, stream);
            mahcu::aivat_rl_extract_step_delta_async(
                {cur_aivat_states,
                 rb.aivat_w_lag,
                 rb.aivat_delta_ch + tu * bu * 4U * static_cast<Sz>(kV72Vr2RidgeDim),
                 rb.chance_cv4 + tu * bu * 4U,
                 rb.valid_step + tu * bu,
                 B_half,
                 kV72Vr2RidgeDim},
                stream
            );
        }
        if (cfg.imag_deal_m > 0) {
            mahcu::imag_deal_capture_step_async(
                cur_batch,
                *imag_batch,
                {rb.valid_step + tu * bu,
                 rb.kyoku_done + tu * bu,
                 rb.term_done + tu * bu,
                 rb.kd_t,
                 rb.kd_g,
                 rb.kd_dealer,
                 rb.kd_cnt,
                 t,
                 rb.imag_cap},
                stream
            );
        }
        cur_batch.reset_done_lanes_async(next_seed(base_seed, ep_ctr), stream);
        if (cfg.aivat_in_rl) {
            mahcu::aivat_rl_sync_reset_lanes_async(
                cur_batch,
                cur_aivat_states,
                rb.term_done + tu * bu,
                stream
            );
        }
    }
}

}  // namespace hydra3::v72::rl
