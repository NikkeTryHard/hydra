#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::rollout_generation() {
    if (vr2_active) {
        ck(cudaMemsetAsync(
               rb.chance_cv4,
               0,
               static_cast<Sz>(T) * static_cast<Sz>(B) * 4U * sizeof(float),
               stream
           ),
           "rl zero cv4");
        ck(cudaMemsetAsync(
               rb.aivat_delta_ch,
               0,
               static_cast<Sz>(T) * static_cast<Sz>(B) * 4U * static_cast<Sz>(kV72Vr2RidgeDim) *
                   sizeof(float),
               stream
           ),
           "rl zero delta21");
    }
    if (cfg.imag_deal_m > 0) {
        ck(cudaMemsetAsync(rb.kd_cnt, 0, sizeof(U32), stream), "rl zero kd_cnt");
    }
    for (int t = 0; t < T; ++t) {
        const Sz tu = static_cast<Sz>(t);
        const Sz bu = static_cast<Sz>(B);
        const Sz ccu = static_cast<Sz>(rb.cap_cands);

        auto* pub_t = rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats);
        auto* priv_t = rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats);
        auto* ev_t = rb.events_u32 + tu * bu * ev_s;
        auto* evl_t = rb.event_lens + tu * bu;
        auto* desc_t = rb.desc_compact + tu * ccu * 16U;
        auto* off_t = rb.offsets + tu * bu;
        auto* lc_t = rb.lc + tu * bu;
        auto* b1c_t = rb.b1_counts + tu * bu * 148U;
        auto* b1r_t = rb.b1_rows + tu * bu * 4U;
        auto* b1k_t = rb.b1_cols + tu * bu * 37U;
        auto* b2w_t = rb.b2_wait + tu * bu * 102U;
        auto* b2d_t = rb.b2_danger + tu * bu * 102U;

        batch->extract_lane_rollout_meta_async(rb.meta_pre, B, stream);

        const bool any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = rb.tok71_tmp;
        pv.desc_i8 = rb.desc_dense_tmp;
        pv.tok_v72_pub_bf16 = pub_t;
        pv.events_u32 = any_eg ? ev_t : nullptr;
        pv.event_lens = any_eg ? evl_t : nullptr;
        pv.tok_v72_priv_bf16 = priv_t;
        pv.b1_cd1_4x37 = b1c_t;
        pv.b1_row_sums_4 = b1r_t;
        pv.b1_col_sums_37 = b1k_t;
        pv.b2_wait_u64 = rb.b2_wait_u64_tmp;
        pv.b2_danger_u64 = rb.b2_danger_u64_tmp;
        if (is_v73) {
            pv.tok_ext_bf16 = rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
            pv.cand_feat_bf16 = use_gh200
                ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                : rb.cand_feat_d;
        }
        if (use_reading_target) {
            pv.reading_opp_f32 = rb.reading_opp + tu * bu * 3U * static_cast<Sz>(kV73ReadingOppDim);
            pv.reading_tile_f32 =
                rb.reading_tile + tu * bu * 34U * static_cast<Sz>(kV73ReadingTileDim);
        }
        pv.max_events = ev_stride;
        pv.enable_s3_equiv = acfg.enable_s3_equiv;
        if (use_gh200) {
            pv.compact_desc_i8 = desc_t;
            pv.compact_offsets = off_t;
            pv.compact_lc = lc_t;
            pv.d_tc2_out = rb.d_tc_tmp;
            pv.h_tc2_pinned = rb.h_tc_pinned;
            pv.tc2_ready_event = gh_sync.tc_ev;
            pv.compact_cap_cands = rb.cap_cands;
        }
        batch->encode_packet_v72_dense_async(pv, stream);
        if (cfg.multi_lambda) {
            launch_v72_rl_stamp_lambda({pub_t, priv_t, rb.lane_lid, rb.lane_lambda, B}, stream);
            ck(cudaGetLastError(), "rl stamp lambda");
        }

        if (use_gh200) {
            launch_v72_rl_unpack_b2(
                rb.b2_wait_u64_tmp,
                rb.b2_danger_u64_tmp,
                b2w_t,
                b2d_t,
                B,
                stream
            );
            ck(cudaGetLastError(), "rl unpack b2");
            ck(cudaEventSynchronize(gh_sync.tc_ev), "gh200 sync tc2");
        } else {
            ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "rl zero tc2");
            launch_v72_rl_compact_desc(
                {rb.desc_dense_tmp,
                 any_eg ? evl_t : nullptr,
                 desc_t,
                 off_t,
                 lc_t,
                 rb.d_tc_tmp,
                 B,
                 rb.cap_cands,
                 is_v73 ? rb.cand_feat_d : nullptr,
                 is_v73 ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
                        : nullptr},
                stream
            );
            ck(cudaGetLastError(), "rl compact desc");
            launch_v72_rl_unpack_b2(
                rb.b2_wait_u64_tmp,
                rb.b2_danger_u64_tmp,
                b2w_t,
                b2d_t,
                B,
                stream
            );
            ck(cudaGetLastError(), "rl unpack b2");

            ck(cudaMemcpyAsync(
                   rb.h_tc_pinned,
                   rb.d_tc_tmp,
                   2U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "rl d2h tc2");
            ck(cudaStreamSynchronize(stream), "rl sync tc2");
        }
        const int tc = static_cast<int>(std::min<U32>(rb.h_tc_pinned[0], rb.cap_cands));
        const int max_ev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
        tc_per_t[tu] = tc;
        ev_per_t[tu] = max_ev;

        if (tc <= 0) {
            ck(cudaMemsetAsync(rb.valid_step + tu * bu, 0, bu, stream), "rl zero valid tc0");
            if (has_league) {
                ck(cudaMemsetAsync(rb.hero_mask + tu * bu, 0, bu, stream), "rl zero hmask tc0");
            }
            batch->reset_with_epoch_async(next_epoch_seed(), stream);
            if (cfg.aivat_in_rl) {
                mahcu::aivat_rl_sync_reset_lanes_async(*batch, rb.aivat_states, nullptr, stream);
            }
            continue;
        }

        V72ForwardInput fin_a{};
        fin_a.batch = B;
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
        fin_a.cd1_row_sums_4 = b1r_t;
        fin_a.cd1_col_sums_37 = b1k_t;

        // Current actor forward -> old_logp + sample chosen action
        V72ForwardOutput fout_a{};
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
               "rl d2h tc_opp");
            ck(cudaEventRecord(rb.league_tc_ev, stream), "rl rec league_tc_ev");
        }
        v72_model_forward(actor, ws_actor, fin_a, fout_a, false, stream);
        ++rng_tick;
        const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
        launch_v72_logsoftmax_sample(
            {B, inv_tau, rng_tick, cfg.seed, make_v72_rng_stream(V72RngDomain::ActorRollout, 0, 0)},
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

        // Phase-4 Heterogeneous Per-Seat League: run each opponent model & merge non-hero seats
        // (records executed action, candidate index, and actual behavior log-probs for critic/V_exp!)
        if (has_league) {
            const int n_lm = static_cast<int>(league_models.size());
            if (rb.use_league_slice) {
                ck(cudaEventSynchronize(rb.league_tc_ev), "rl sync league_tc_ev");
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
                         B,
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
                             cfg.seed,
                             make_v72_rng_stream(V72RngDomain::LeagueOpponent, 0, m + 1)},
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
                V72ForwardInput fin_anc = fin_a;
                fin_anc.skip_value_head = true;
                fin_anc.skip_belief_heads = true;
                fin_anc.skip_q_pub_head = true;
                for (int m = 0; m < n_lm; ++m) {
                    V72ForwardOutput fout_lg{};
                    v72_model_forward(
                        *league_models[static_cast<Sz>(m)],
                        *ws_league,
                        fin_anc,
                        fout_lg,
                        false,
                        stream
                    );
                    ++rng_tick;
                    launch_v72_logsoftmax_sample(
                        {B,
                         inv_tau,
                         rng_tick,
                         cfg.seed,
                         make_v72_rng_stream(V72RngDomain::LeagueOpponent, 0, m + 1)},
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

        // Rollout-wide zero-sync counterfactual fork snapshot: at each Philox-randomized wave
        // timestep, select disjoint uniform-calibration + strategic-prioritized lanes and
        // snapshot paired worlds into fork_batch. The actual 2*F rollout runs once after Sweep 1
        // so PrivQCritic EMA stays 100% L2-resident across all T steps without inline breaks!
        if (num_forks > 0 && fork_wave_at_t[tu] >= 0) {
            const auto t_fk0 = std::chrono::steady_clock::now();
            const int w = fork_wave_at_t[tu];
            const int w_cnt = wave_unif[static_cast<Sz>(w)] + wave_strat[static_cast<Sz>(w)];
            ++rng_tick;
            RlForkSelectWaveArgs fwa{};
            fwa.meta_pre = rb.meta_pre;
            fwa.lc = lc_t;
            fwa.cat_win = rb.cat_win + tu * bu;
            fwa.scratch_keys_b = rb.fork_keys_b;
            fwa.fork_src_lane = rb.fork_src_lane;
            fwa.fork_src_t = rb.fork_src_t;
            fwa.fork_is_unif = rb.fork_is_unif;
            fwa.games = B;
            fwa.cur_t = t;
            fwa.slot_base = wave_base[static_cast<Sz>(w)];
            fwa.n_unif = wave_unif[static_cast<Sz>(w)];
            fwa.n_strat = wave_strat[static_cast<Sz>(w)];
            fwa.rng_seed = cfg.seed;
            fwa.rng_step = rng_tick;
            fwa.rng_stream_id = make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 1);
            fwa.hero_mask = has_league ? (rb.hero_mask + tu * bu) : nullptr;
            fwa.mask_tv_heldout = tv_ring.enabled();
            launch_v72_fork_select_wave(fwa, stream);
            const U64 fork_pair_seed_base = mahcu::mix_u64(
                cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
                static_cast<U64>(0xF02C5EED0000ULL)
            );
            fork_batch->copy_indexed_pairs_from_async(
                *batch,
                rb.fork_src_lane + wave_base[static_cast<Sz>(w)],
                w_cnt,
                wave_base[static_cast<Sz>(w)],
                num_forks,
                stream,
                fork_pair_seed_base
            );
            fork_ran_this_gen = true;
            fork_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fk0)
                    .count();
        }

        if (tv_ring.enabled()) {
            ck(cudaMemcpyAsync(
                   tv_ring.meta_pre_tb + tu * bu,
                   rb.meta_pre,
                   bu * sizeof(mahcu::LaneRolloutMeta),
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "tv cpy meta_pre");
        }

        // Step MahCu environment, record all 4 seats' rewards/ranks in real point units,
        // and immediately reset any newly terminated lanes to fresh unique deals (0 zombies!).
        if (cfg.aivat_in_rl) {
            for (int s = 0; s < 4; ++s) {
                batch->aivat_pre_action_ura_async(
                    rb.actions_tmp,
                    rb.aivat_states + static_cast<Sz>(s) * bu,
                    stream
                );
            }
        }
        batch->step_cohort_async(rb.actions_tmp, stream, true);
        batch->extract_lane_rollout_meta_async(rb.meta_post, B, stream);
        launch_v72_rl_reward_delta4(
            {rb.meta_pre,
             rb.meta_post,
             cfg.multi_lambda ? rb.lane_lambda : nullptr,
             rb.actor_seat + tu * bu,
             rb.valid_step + tu * bu,
             rb.rewards4 + tu * bu * 4U,
             rb.ds4_pts + tu * bu * 4U,
             rb.term_done + tu * bu,
             rb.kyoku_done + tu * bu,
             rb.term_rank4_abs + tu * bu * 4U,
             rb.game_stats4,
             B,
             cfg.uma_lambda,
             cfg.utility_mode,
             cfg.score_shaping_weight,
             rb.round_id + tu * bu},
            stream
        );
        ck(cudaGetLastError(), "rl reward delta4");
        if (cfg.aivat_in_rl) {
            batch->aivat_observe_post_step_4seat_async({rb.aivat_states, B}, stream);
            mahcu::aivat_rl_extract_step_delta_async(
                {rb.aivat_states,
                 rb.aivat_w_lag,
                 rb.aivat_delta_ch + tu * bu * 4U * static_cast<Sz>(kV72Vr2RidgeDim),
                 rb.chance_cv4 + tu * bu * 4U,
                 rb.valid_step + tu * bu,
                 B,
                 kV72Vr2RidgeDim},
                stream
            );
        }
        if (cfg.imag_deal_m > 0) {
            mahcu::imag_deal_capture_step_async(
                *batch,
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
        batch->reset_done_lanes_async(next_epoch_seed(), stream);
        if (cfg.aivat_in_rl) {
            mahcu::aivat_rl_sync_reset_lanes_async(
                *batch,
                rb.aivat_states,
                rb.term_done + tu * bu,
                stream
            );
        }
        session_decisions += static_cast<U64>(B);
        summary.total_decisions = base_decisions + session_decisions;
    }
}

void RlPpoRun::post_rollout_stats() {
    if (use_gh200 && cfg.imag_deal_m > 0) {
        ck(cudaMemcpyAsync(
               rb.h_kd_cnt_pinned,
               rb.kd_cnt,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "gh200 imag d2h kd_cnt");
        ck(cudaEventRecord(gh_sync.kd_cnt_ev, stream), "gh200 rec kd_cnt");
    }
    launch_v72_accum_hero_style_stats(
        {rb.desc_compact,
         rb.offsets,
         rb.lc,
         rb.chosen_idx,
         rb.cat_win,
         rb.valid_step,
         has_league ? rb.hero_mask : nullptr,
         rb.style_stats7,
         T,
         B,
         rb.cap_cands},
        stream
    );
    if (has_league) {
        launch_v72_count_hero_per_tick(rb.hero_mask, T, B, rb.hero_cnt_t_dev, stream);
        ck(cudaMemcpyAsync(
               rb.h_hero_cnt_t,
               rb.hero_cnt_t_dev,
               static_cast<Sz>(T) * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "rl d2h hero_cnt");
        ck(cudaEventRecord(rb.hero_cnt_ev, stream), "rl rec hero_cnt_ev");
    }
}

}  // namespace hydra3::v72::rl
