#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::rollout_rank_pre_and_steps(int gen, int r, RlRank& rk) {
    rk.fork_s_xy = 0.0;
    rk.fork_s_xx = 0.0;
    rk.fork_u_valid = 0;
    rk.fork_u_sign_ok = 0;
    rk.fork_s_valid = 0;
    rk.fork_s_sign_ok = 0;
    rk.regret_s_xy = 0.0;
    rk.regret_s_xx = 0.0;
    rk.regret_mse_sum = 0.0;
    rk.regret_u_sign_ok = 0;
    rk.regret_s_sign_ok = 0;
    rk.regret_u_dd.clear();
    rk.regret_u_dg.clear();
    rk.fork_ran = false;
    rk.gh_fork_pending = false;
    rk.gh_fork_has_regret = false;
    ck(cudaMemsetAsync(rk.style7, 0, 7U * sizeof(U32), rk.stream), "ddp zero st7");
    if (gen == start_gen) {
        ck(cudaMemsetAsync(rk.game4, 0, 4U * sizeof(U32), rk.stream), "ddp zero gm4");
    }
    rk.gen_imag_deal_n = 0;
    if (vr2_active) {
        ck(cudaMemsetAsync(rk.chance_cv4, 0, t_sz * b * 4U * sizeof(float), rk.stream),
           "ddp zero cv4");
        ck(cudaMemsetAsync(
               rk.aivat_delta_ch,
               0,
               t_sz * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               rk.stream
           ),
           "ddp zero delta21");
    }
    if (cfg.imag_deal_m > 0) {
        ck(cudaMemsetAsync(rk.kd_cnt, 0, sizeof(U32), rk.stream), "ddp zero kd_cnt");
    }
    const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
    const bool any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
    for (int t = 0; t < T; ++t) {
        const Sz tu = static_cast<Sz>(t);
        rk.batch->extract_lane_rollout_meta_async(rk.m_pre, B, rk.stream);
        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = rk.tok71;
        pv.desc_i8 = rk.desc_d;
        pv.tok_v72_pub_bf16 = rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats);
        pv.events_u32 = any_eg ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
        pv.event_lens = any_eg ? (rk.evl + tu * b) : nullptr;
        pv.tok_v72_priv_bf16 = rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats);
        pv.b1_cd1_4x37 = rk.b1c + tu * b * 148U;
        pv.b1_row_sums_4 = rk.b1r + tu * b * 4U;
        pv.b1_col_sums_37 = rk.b1k + tu * b * 37U;
        pv.b2_wait_u64 = rk.b2_wait_u64;
        pv.b2_danger_u64 = rk.b2_danger_u64;
        if (is_v73) {
            pv.tok_ext_bf16 = rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
            pv.cand_feat_bf16 = rk.use_gh200
                ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                : rk.cand_feat_d;
        }
        if (use_reading_target) {
            pv.reading_opp_f32 = rk.reading_opp + tu * b * 3U * static_cast<Sz>(kV73ReadingOppDim);
            pv.reading_tile_f32 =
                rk.reading_tile + tu * b * 34U * static_cast<Sz>(kV73ReadingTileDim);
        }
        pv.max_events = ev_stride;
        pv.enable_s3_equiv = acfg.enable_s3_equiv;
        if (rk.use_gh200) {
            pv.compact_desc_i8 = rk.desc_c + tu * cc * 16U;
            pv.compact_offsets = rk.offs + tu * b;
            pv.compact_lc = rk.lc + tu * b;
            pv.d_tc2_out = rk.d_tc;
            pv.h_tc2_pinned = rk.h_tc;
            pv.tc2_ready_event = rk.gh_tc_ev;
            pv.compact_cap_cands = cap_cands;
        }
        rk.batch->encode_packet_v72_dense_async(pv, rk.stream);
        if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
            ck(launch_v72_ddp_stamp_lambda(
                   {pv.tok_v72_pub_bf16, pv.tok_v72_priv_bf16, rk.lane_lid, rk.lane_lambda, B},
                   rk.stream
               ),
               "ddp stamp lambda");
        }

        if (rk.use_gh200) {
            ck(launch_v72_ddp_unpack_b2_wait_danger(
                   rk.b2_wait_u64,
                   rk.b2_danger_u64,
                   rk.b2w + tu * b * 102U,
                   rk.b2d + tu * b * 102U,
                   B,
                   rk.stream
               ),
               "ddp rl unpack b2");
            ck(cudaEventSynchronize(rk.gh_tc_ev), "ddp gh sync tc2");
        } else {
            ck(cudaMemsetAsync(rk.d_tc, 0, 2U * sizeof(U32), rk.stream), "ddp rl tc0");
            ck(launch_v72_ddp_compact_desc(
                   {rk.desc_d,
                    any_eg ? (rk.evl + tu * b) : nullptr,
                    rk.desc_c + tu * cc * 16U,
                    rk.offs + tu * b,
                    rk.lc + tu * b,
                    rk.d_tc,
                    B,
                    cap_cands,
                    is_v73 ? rk.cand_feat_d : nullptr,
                    is_v73 ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                           : nullptr},
                   rk.stream
               ),
               "ddp rl compact desc");
            ck(launch_v72_ddp_unpack_b2_wait_danger(
                   rk.b2_wait_u64,
                   rk.b2_danger_u64,
                   rk.b2w + tu * b * 102U,
                   rk.b2d + tu * b * 102U,
                   B,
                   rk.stream
               ),
               "ddp rl unpack b2");
            ck(cudaMemcpyAsync(
                   rk.h_tc,
                   rk.d_tc,
                   2U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "tc2");
            ck(cudaStreamSynchronize(rk.stream), "sync tc2");
        }
        const int tc = static_cast<int>(std::min<U32>(rk.h_tc[0], cap_cands));
        const int max_ev = std::min<int>(ev_stride, static_cast<int>(rk.h_tc[1]));
        rk.tc_t[tu] = tc;
        rk.ev_t[tu] = max_ev;
        if (tc <= 0) {
            ck(cudaMemsetAsync(rk.valid_step + tu * b, 0, b, rk.stream), "ddp zero valid tc0");
            if (has_league) {
                ck(cudaMemsetAsync(rk.hero_mask + tu * b, 0, b, rk.stream), "ddp zero hmask tc0");
            }
            rk.batch->reset_with_epoch_async(rk.next_epoch_seed(), rk.stream);
            if (cfg.aivat_in_rl) {
                mahcu::aivat_rl_sync_reset_lanes_async(
                    *rk.batch,
                    rk.aivat_states,
                    nullptr,
                    rk.stream
                );
            }
            continue;
        }

        V72ForwardInput fin_a{};
        fin_a.batch = B;
        fin_a.total_cands = tc;
        fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
            rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
        );
        if (acfg.is_v73_wire()) {
            fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols)
            );
        }
        fin_a.desc_i8 = rk.desc_c + tu * cc * 16U;
        fin_a.offsets = rk.offs + tu * b;
        fin_a.legal_count = rk.lc + tu * b;
        fin_a.events_u32 =
            (acfg.enable_event_gru && max_ev > 0) ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
        fin_a.event_lens = (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
        fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
        fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
        fin_a.cd1_row_sums_4 = rk.b1r + tu * b * 4U;
        fin_a.cd1_col_sums_37 = rk.b1k + tu * b * 37U;
        fin_a.skip_value_head = true;
        fin_a.skip_belief_heads = true;
        fin_a.skip_q_pub_head = true;
        if (has_league && rk.use_league_slice) {
            RlLeagueSlicePackArgs lpa{};
            lpa.desc_compact_in = fin_a.desc_i8;
            lpa.cand_feat_in = acfg.is_v73_wire()
                ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                : nullptr;
            lpa.offsets_in = fin_a.offsets;
            lpa.lc_in = fin_a.legal_count;
            lpa.opp_desc_out = rk.opp_desc_c;
            lpa.opp_cand_feat_out = acfg.is_v73_wire() ? rk.opp_cand_feat_c : nullptr;
            lpa.opp_offsets_out = rk.opp_offsets;
            lpa.d_tc_opp_out = rk.d_tc_opp;
            lpa.slice_start = rk.league_slice_start;
            lpa.slice_len = rk.league_slice_len;
            lpa.opp_cap_cands = rk.opp_cap_cands;
            launch_v72_league_slice_pack_cands(lpa, rk.stream);
            ck(cudaMemcpyAsync(
                   rk.h_tc_opp_pin,
                   rk.d_tc_opp,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp d2h tc_opp");
            ck(cudaEventRecord(rk.league_tc_ev, rk.stream), "ddp rec league_tc_ev");
        }

        V72ForwardOutput fout_a{};
        v72_model_forward(rk.actor, rk.ws_a, fin_a, fout_a, false, rk.stream);
        ++rk.rng;
        launch_v72_logsoftmax_sample(
            {B, inv_tau, rk.rng, cfg.seed, make_v72_rng_stream(V72RngDomain::ActorRollout, r, 0)},
            {fout_a.action_logits,
             fin_a.desc_i8,
             fin_a.offsets,
             fin_a.legal_count,
             rk.old_lp + tu * cc,
             rk.ch + tu * b,
             rk.acts,
             rk.cw + tu * b,
             nullptr,
             (rk.score_wt != nullptr) ? (rk.score_wt + tu * b) : nullptr,
             nullptr,
             nullptr,
             fin_a.tokens_bf16},
            rk.stream
        );
        if (has_league) {
            const int n_lm = static_cast<int>(rk.league_models.size());
            if (rk.use_league_slice) {
                ck(cudaEventSynchronize(rk.league_tc_ev), "ddp sync league_tc_ev");
                const int tc_opp =
                    static_cast<int>(std::min<U32>(*rk.h_tc_opp_pin, rk.opp_cap_cands));
                if (tc_opp <= 0) {
                    launch_v72_ddp_league_merge_slice(
                        {rk.m_pre,
                         rk.opp_seat_model,
                         fin_a.offsets,
                         fin_a.legal_count,
                         rk.old_lp + tu * cc,
                         nullptr,
                         nullptr,
                         nullptr,
                         rk.acts,
                         rk.ch + tu * b,
                         rk.beh_lp + tu * cc,
                         rk.hero_mask + tu * b,
                         B,
                         0,
                         0},
                        rk.opp_offsets,
                        rk.league_slice_start,
                        rk.stream
                    );
                } else {
                    const V72ForwardInput fin_opp = make_ddp_league_slice_fwd_input(
                        fin_a,
                        rk.league_slice_start,
                        rk.league_slice_len,
                        tc_opp,
                        ev_s,
                        rk.opp_desc_c,
                        rk.opp_cand_feat_c,
                        rk.opp_offsets,
                        acfg.is_v73_wire()
                    );
                    for (int m = 0; m < n_lm; ++m) {
                        V72ForwardOutput fout_o{};
                        v72_model_forward(
                            *rk.league_models[static_cast<Sz>(m)],
                            *rk.ws_league,
                            fin_opp,
                            fout_o,
                            false,
                            rk.stream
                        );
                        ++rk.rng;
                        launch_v72_logsoftmax_sample(
                            {rk.league_slice_len,
                             inv_tau,
                             rk.rng,
                             cfg.seed,
                             make_v72_rng_stream(V72RngDomain::LeagueOpponent, r, m + 1)},
                            {fout_o.action_logits,
                             rk.opp_desc_c,
                             rk.opp_offsets,
                             fin_a.legal_count + static_cast<Sz>(rk.league_slice_start),
                             rk.opp_lp_tmp,
                             rk.opp_ch_tmp,
                             rk.opp_actions_tmp,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                        launch_v72_ddp_league_merge_slice(
                            {rk.m_pre,
                             rk.opp_seat_model,
                             fin_a.offsets,
                             fin_a.legal_count,
                             rk.old_lp + tu * cc,
                             rk.opp_lp_tmp,
                             rk.opp_ch_tmp,
                             rk.opp_actions_tmp,
                             rk.acts,
                             rk.ch + tu * b,
                             rk.beh_lp + tu * cc,
                             rk.hero_mask + tu * b,
                             B,
                             m,
                             m},
                            rk.opp_offsets,
                            rk.league_slice_start,
                            rk.stream
                        );
                    }
                }
            } else {
                for (int m = 0; m < n_lm; ++m) {
                    V72ForwardOutput fout_o{};
                    v72_model_forward(
                        *rk.league_models[static_cast<Sz>(m)],
                        *rk.ws_league,
                        fin_a,
                        fout_o,
                        false,
                        rk.stream
                    );
                    ++rk.rng;
                    launch_v72_logsoftmax_sample(
                        {B,
                         inv_tau,
                         rk.rng,
                         cfg.seed,
                         make_v72_rng_stream(V72RngDomain::LeagueOpponent, r, m + 1)},
                        {fout_o.action_logits,
                         fin_a.desc_i8,
                         fin_a.offsets,
                         fin_a.legal_count,
                         rk.opp_lp_tmp,
                         rk.opp_ch_tmp,
                         rk.opp_actions_tmp,
                         nullptr,
                         nullptr},
                        rk.stream
                    );
                    launch_v72_ddp_league_merge_slice(
                        {rk.m_pre,
                         rk.opp_seat_model,
                         fin_a.offsets,
                         fin_a.legal_count,
                         rk.old_lp + tu * cc,
                         rk.opp_lp_tmp,
                         rk.opp_ch_tmp,
                         rk.opp_actions_tmp,
                         rk.acts,
                         rk.ch + tu * b,
                         rk.beh_lp + tu * cc,
                         rk.hero_mask + tu * b,
                         B,
                         m,
                         m},
                        nullptr,
                        0,
                        rk.stream
                    );
                }
            }
        }
        // Zero-sync wave snapshot across rollout (batched 2*F fork rollout runs after
        // Sweep 1 so PrivQCritic EMA stays 100% L2-resident across all T steps!)
        if (num_forks > 0 && fork_wave_at_t[tu] >= 0) {
            const auto t_fk0 = std::chrono::steady_clock::now();
            const int w = fork_wave_at_t[tu];
            const int w_cnt = wave_unif[static_cast<Sz>(w)] + wave_strat[static_cast<Sz>(w)];
            ++rk.rng;
            RlForkSelectWaveArgs fwa{};
            fwa.meta_pre = rk.m_pre;
            fwa.lc = fin_a.legal_count;
            fwa.cat_win = rk.cw + tu * b;
            fwa.scratch_keys_b = rk.fork_keys_b;
            fwa.fork_src_lane = rk.fork_src_lane;
            fwa.fork_src_t = rk.fork_src_t;
            fwa.fork_is_unif = rk.fork_is_unif;
            fwa.games = B;
            fwa.cur_t = t;
            fwa.slot_base = wave_base[static_cast<Sz>(w)];
            fwa.n_unif = wave_unif[static_cast<Sz>(w)];
            fwa.n_strat = wave_strat[static_cast<Sz>(w)];
            fwa.rng_seed = cfg.seed;
            fwa.rng_step = rk.rng;
            fwa.rng_stream_id = make_v72_rng_stream(V72RngDomain::ForkAlt, r, 1);
            fwa.hero_mask = has_league ? (rk.hero_mask + tu * b) : nullptr;
            fwa.mask_tv_heldout = rk.tv_ring.enabled();
            launch_v72_fork_select_wave(fwa, rk.stream);
            const U64 fork_pair_seed_base = mahcu::mix_u64(
                rk.base_seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
                (static_cast<U64>(r) << 48U) ^ static_cast<U64>(0xF02C5EED0000ULL)
            );
            rk.fork_batch->copy_indexed_pairs_from_async(
                *rk.batch,
                rk.fork_src_lane + wave_base[static_cast<Sz>(w)],
                w_cnt,
                wave_base[static_cast<Sz>(w)],
                num_forks,
                rk.stream,
                fork_pair_seed_base
            );
            rk.fork_ran = true;
            if (r == 0) {
                fork_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_fk0
                )
                               .count();
            }
        }
        if (rk.tv_ring.enabled()) {
            ck(cudaMemcpyAsync(
                   rk.tv_ring.meta_pre_tb + tu * b,
                   rk.m_pre,
                   b * sizeof(mahcu::LaneRolloutMeta),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp tv meta_pre");
        }
        if (cfg.aivat_in_rl) {
            for (int s = 0; s < 4; ++s) {
                rk.batch->aivat_pre_action_ura_async(
                    rk.acts,
                    rk.aivat_states + static_cast<Sz>(s) * b,
                    rk.stream
                );
            }
        }
        rk.batch->step_cohort_async(rk.acts, rk.stream, true);
        rk.batch->extract_lane_rollout_meta_async(rk.m_post, B, rk.stream);
        ck(launch_v72_ddp_reward_delta4(
               {rk.m_pre,
                rk.m_post,
                rk.actor_seat + tu * b,
                rk.valid_step + tu * b,
                rk.rew4 + tu * b * 4U,
                rk.ds4_pts + tu * b * 4U,
                rk.term_done + tu * b,
                rk.kyoku_done + tu * b,
                rk.term_rk4_abs + tu * b * 4U,
                rk.game4,
                B,
                cfg.uma_lambda,
                cfg.utility_mode,
                cfg.score_shaping_weight,
                rk.round_id + tu * b,
                cfg.multi_lambda ? rk.lane_lambda : nullptr},
               rk.stream
           ),
           "ddp rl reward delta4");
        if (cfg.aivat_in_rl) {
            rk.batch->aivat_observe_post_step_4seat_async({rk.aivat_states, B}, rk.stream);
            mahcu::aivat_rl_extract_step_delta_async(
                {rk.aivat_states,
                 rk.aivat_w_lag,
                 rk.aivat_delta_ch + tu * b * 4U * static_cast<Sz>(kV72Vr2RidgeDim),
                 rk.chance_cv4 + tu * b * 4U,
                 rk.valid_step + tu * b,
                 B,
                 kV72Vr2RidgeDim},
                rk.stream
            );
        }
        if (cfg.imag_deal_m > 0) {
            mahcu::imag_deal_capture_step_async(
                *rk.batch,
                *rk.imag_batch,
                {rk.valid_step + tu * b,
                 rk.kyoku_done + tu * b,
                 rk.term_done + tu * b,
                 rk.kd_t,
                 rk.kd_g,
                 rk.kd_dealer,
                 rk.kd_cnt,
                 t,
                 rk.imag_cap},
                rk.stream
            );
        }
        rk.batch->reset_done_lanes_async(rk.next_epoch_seed(), rk.stream);
        if (cfg.aivat_in_rl) {
            mahcu::aivat_rl_sync_reset_lanes_async(
                *rk.batch,
                rk.aivat_states,
                rk.term_done + tu * b,
                rk.stream
            );
        }
    }
    if (rk.use_gh200 && cfg.imag_deal_m > 0 && rk.imag_batch != nullptr && rk.imag_cap > 0) {
        ck(cudaMemcpyAsync(
               rk.h_kd_cnt_pin,
               rk.kd_cnt,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               rk.stream
           ),
           "ddp gh imag d2h kd_cnt");
        ck(cudaEventRecord(rk.gh_kd_cnt_ev, rk.stream), "ddp gh rec kd_cnt");
    }
    launch_v72_accum_hero_style_stats(
        {rk.desc_c,
         rk.offs,
         rk.lc,
         rk.ch,
         rk.cw,
         rk.valid_step,
         has_league ? rk.hero_mask : nullptr,
         rk.style7,
         T,
         B,
         cap_cands},
        rk.stream
    );
    if (has_league) {
        launch_v72_count_hero_per_tick(rk.hero_mask, T, B, rk.hero_cnt_t_dev, rk.stream);
        ck(cudaMemcpyAsync(
               rk.h_hero_cnt_t,
               rk.hero_cnt_t_dev,
               t_sz * sizeof(U32),
               cudaMemcpyDeviceToHost,
               rk.stream
           ),
           "ddp d2h hero_cnt");
        ck(cudaEventRecord(rk.hero_cnt_ev, rk.stream), "ddp rec hero_cnt_ev");
    }
}

}  // namespace hydra3::v72::ddp
