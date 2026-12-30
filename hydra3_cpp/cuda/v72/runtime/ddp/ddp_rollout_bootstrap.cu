#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::rollout_rank_bootstrap(RlRank& rk) {
    const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
    if (!critic_only) {
        run_ddp_ref_sweep(rk, rk.actor_ema, rk.ema_lp);
        if (want_bc_fwd) {
            run_ddp_ref_sweep(rk, rk.actor_bc, rk.bc_lp);
        }
    }
    // Post-horizon PrivQCritic EMA forward -> exact 4-seat truncation bootstrap
    // (VR-1C unify_trunc_head evaluates Q_scorer V_exp at t=T to eliminate head mismatch!)
    rk.batch->extract_lane_rollout_meta_async(rk.m_post, B, rk.stream);
    const bool eff_unify_trunc = cfg.unify_trunc_head && cfg.use_q_boost;
    bool used_unif_boot = false;
    {
        const bool boot_any_eg = acfg.enable_event_gru || qcfg.enable_event_gru;
        mahcu::PacketV72DenseViews bpv{};
        bpv.tok_v71_bf16 = rk.tok71;
        bpv.desc_i8 = rk.desc_d;
        bpv.tok_v72_pub_bf16 = rk.boot_pub;
        bpv.tok_v72_priv_bf16 = rk.boot_priv;
        bpv.events_u32 = boot_any_eg ? rk.boot_ev : nullptr;
        bpv.event_lens = boot_any_eg ? rk.boot_evl : nullptr;
        const bool gh200_boot_early = (rk.use_gh200 && eff_unify_trunc);
        if (is_v73) {
            bpv.tok_ext_bf16 = rk.boot_tok_ext;
            bpv.cand_feat_bf16 = eff_unify_trunc
                ? (gh200_boot_early ? rk.boot_cand_feat_c : rk.cand_feat_d)
                : nullptr;
        }
        bpv.max_events = ev_stride;
        bpv.enable_s3_equiv = acfg.enable_s3_equiv || qcfg.enable_s3_equiv;
        if (gh200_boot_early) {
            bpv.compact_desc_i8 = rk.boot_desc_c;
            bpv.compact_offsets = rk.boot_offs;
            bpv.compact_lc = rk.boot_lc;
            bpv.d_tc2_out = rk.d_tc;
            bpv.h_tc2_pinned = rk.h_tc;
            bpv.tc2_ready_event = rk.gh_tc_ev;
            bpv.compact_cap_cands = cap_cands;
        }
        rk.batch->encode_packet_v72_dense_async(bpv, rk.stream);
        if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
            ck(launch_v72_ddp_stamp_lambda(
                   {rk.boot_pub, rk.boot_priv, rk.lane_lid, rk.lane_lambda, B},
                   rk.stream
               ),
               "ddp boot stamp lambda");
        }
        int boot_tc = 0;
        int boot_ev = boot_any_eg ? ev_stride : 0;
        if (eff_unify_trunc) {
            if (gh200_boot_early) {
                ck(cudaEventSynchronize(rk.gh_tc_ev), "ddp gh boot sync");
            } else {
                ck(cudaMemsetAsync(rk.d_tc, 0, 2U * sizeof(U32), rk.stream), "ddp boot ztc");
                ck(launch_v72_ddp_compact_desc(
                       {rk.desc_d,
                        boot_any_eg ? rk.boot_evl : nullptr,
                        rk.boot_desc_c,
                        rk.boot_offs,
                        rk.boot_lc,
                        rk.d_tc,
                        B,
                        cap_cands,
                        is_v73 ? rk.cand_feat_d : nullptr,
                        is_v73 ? rk.boot_cand_feat_c : nullptr},
                       rk.stream
                   ),
                   "ddp boot compact");
                ck(cudaMemcpyAsync(
                       rk.h_tc,
                       rk.d_tc,
                       2U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp boot d2h");
                ck(cudaStreamSynchronize(rk.stream), "ddp boot sync");
            }
            boot_tc = static_cast<int>(std::min<U32>(rk.h_tc[0], cap_cands));
            boot_ev = std::min<int>(ev_stride, static_cast<int>(rk.h_tc[1]));
        }
        if (eff_unify_trunc && boot_tc > 0) {
            V72ForwardInput fin_ba{};
            fin_ba.batch = B;
            fin_ba.total_cands = boot_tc;
            fin_ba.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_pub);
            if (acfg.is_v73_wire()) {
                fin_ba.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
                fin_ba.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rk.boot_cand_feat_c);
            }
            fin_ba.desc_i8 = rk.boot_desc_c;
            fin_ba.offsets = rk.boot_offs;
            fin_ba.legal_count = rk.boot_lc;
            fin_ba.events_u32 = (acfg.enable_event_gru && boot_ev > 0) ? rk.boot_ev : nullptr;
            fin_ba.event_lens = (acfg.enable_event_gru && boot_ev > 0) ? rk.boot_evl : nullptr;
            fin_ba.event_seq_len = acfg.enable_event_gru ? boot_ev : 0;
            fin_ba.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_ba.skip_value_head = true;
            fin_ba.skip_belief_heads = true;
            fin_ba.skip_q_pub_head = true;
            if (has_league && rk.use_league_slice) {
                RlLeagueSlicePackArgs lpa{};
                lpa.desc_compact_in = rk.boot_desc_c;
                lpa.cand_feat_in = acfg.is_v73_wire() ? rk.boot_cand_feat_c : nullptr;
                lpa.offsets_in = rk.boot_offs;
                lpa.lc_in = rk.boot_lc;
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
                   "ddp boot d2h tc_opp");
                ck(cudaEventRecord(rk.league_tc_ev, rk.stream), "ddp boot rec league_tc_ev");
            }
            V72ForwardOutput fout_ba{};
            v72_model_forward(rk.actor, rk.ws_a, fin_ba, fout_ba, false, rk.stream);
            launch_v72_logsoftmax_sample(
                {B, inv_tau, 0ULL},
                {fout_ba.action_logits,
                 nullptr,
                 rk.boot_offs,
                 rk.boot_lc,
                 rk.boot_beh_lp,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                rk.stream
            );
            if (has_league) {
                const int n_lm = static_cast<int>(rk.league_models.size());
                if (rk.use_league_slice) {
                    ck(cudaEventSynchronize(rk.league_tc_ev), "ddp boot sync league_tc_ev");
                    const int tc_opp =
                        static_cast<int>(std::min<U32>(*rk.h_tc_opp_pin, rk.opp_cap_cands));
                    if (tc_opp > 0) {
                        const V72ForwardInput fin_bo = make_ddp_league_slice_fwd_input(
                            fin_ba,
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
                            V72ForwardOutput fout_lg{};
                            v72_model_forward(
                                *rk.league_models[static_cast<Sz>(m)],
                                *rk.ws_league,
                                fin_bo,
                                fout_lg,
                                false,
                                rk.stream
                            );
                            launch_v72_logsoftmax_sample(
                                {rk.league_slice_len, inv_tau, 0ULL},
                                {fout_lg.action_logits,
                                 nullptr,
                                 rk.opp_offsets,
                                 rk.boot_lc + static_cast<Sz>(rk.league_slice_start),
                                 rk.opp_lp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr},
                                rk.stream
                            );
                            launch_v72_ddp_league_merge_slice(
                                {rk.m_post,
                                 rk.opp_seat_model,
                                 rk.boot_offs,
                                 rk.boot_lc,
                                 rk.boot_beh_lp,
                                 rk.opp_lp_tmp,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 rk.boot_beh_lp,
                                 nullptr,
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
                        V72ForwardOutput fout_lg{};
                        v72_model_forward(
                            *rk.league_models[static_cast<Sz>(m)],
                            *rk.ws_league,
                            fin_ba,
                            fout_lg,
                            false,
                            rk.stream
                        );
                        launch_v72_logsoftmax_sample(
                            {B, inv_tau, 0ULL},
                            {fout_lg.action_logits,
                             nullptr,
                             rk.boot_offs,
                             rk.boot_lc,
                             rk.opp_lp_tmp,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr},
                            rk.stream
                        );
                        launch_v72_ddp_league_merge_slice(
                            {rk.m_post,
                             rk.opp_seat_model,
                             rk.boot_offs,
                             rk.boot_lc,
                             rk.boot_beh_lp,
                             rk.opp_lp_tmp,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             rk.boot_beh_lp,
                             nullptr,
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
        }
        V72ForwardInput fin_b{};
        fin_b.batch = B;
        fin_b.total_cands = (eff_unify_trunc && boot_tc > 0) ? boot_tc : 0;
        fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_priv);
        if (qcfg.is_v73_wire()) {
            fin_b.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
            fin_b.cand_feat_bf16 = (eff_unify_trunc && boot_tc > 0)
                ? reinterpret_cast<const Bf16*>(rk.boot_cand_feat_c)
                : nullptr;
        }
        fin_b.desc_i8 = (eff_unify_trunc && boot_tc > 0) ? rk.boot_desc_c : nullptr;
        fin_b.offsets = (eff_unify_trunc && boot_tc > 0) ? rk.boot_offs : nullptr;
        fin_b.legal_count = (eff_unify_trunc && boot_tc > 0) ? rk.boot_lc : nullptr;
        fin_b.events_u32 = qcfg.enable_event_gru ? rk.boot_ev : nullptr;
        fin_b.event_lens = qcfg.enable_event_gru ? rk.boot_evl : nullptr;
        fin_b.event_seq_len = qcfg.enable_event_gru ? (eff_unify_trunc ? boot_ev : ev_stride) : 0;
        fin_b.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
        fin_b.skip_belief_heads = true;
        fin_b.q_payoff = payoff_vec;
        if constexpr (requires { fin_b.q_lane_lambda_opt; }) {
            fin_b.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
            fin_b.q_utility_mode = cfg.utility_mode;
        }
        V72ForwardOutput fout_b{};
        v72_model_forward(rk.privq_ema, rk.ws_q, fin_b, fout_b, false, rk.stream);
        ck(launch_v72_ddp_extract_cur_player(rk.m_post, rk.boot_cur_p, B, rk.stream),
           "ddp extract cur player");
        launch_v72_extract_boot_rank4_probs(
            B,
            fout_b.rank4_logits,
            rk.boot_cur_p,
            rk.boot_rk4_abs,
            rk.stream
        );
        if (eff_unify_trunc && boot_tc > 0 && fout_b.action_logits != nullptr) {
            launch_v72_compute_boot_v_exp4(
                {rk.boot_offs,
                 rk.boot_lc,
                 rk.boot_cur_p,
                 rk.boot_beh_lp,
                 fout_b.action_logits,
                 nullptr,  // Keep non-acting seats on trained V_state (avoids cold-start w_q_rank4_opp==0 corruption)
                 rk.boot_rk4_abs,
                 cfg.multi_lambda ? rk.lane_lambda : nullptr,
                 rk.boot_v_exp_abs,
                 B,
                 cfg.uma_lambda,
                 cfg.utility_mode},
                rk.stream
            );
            used_unif_boot = true;
        }
    }
    if (cfg.imag_deal_m > 0 && rk.imag_batch != nullptr && rk.imag_cap > 0) {
        if (rk.use_gh200) {
            ck(cudaEventSynchronize(rk.gh_kd_cnt_ev), "ddp gh imag sync kd_cnt");
        } else {
            ck(cudaMemcpyAsync(
                   rk.h_kd_cnt_pin,
                   rk.kd_cnt,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp imag d2h cnt");
            ck(cudaStreamSynchronize(rk.stream), "ddp imag sync cnt");
        }
        const int n_kd = std::min<int>(static_cast<int>(*rk.h_kd_cnt_pin), rk.imag_cap);
        rk.gen_imag_deal_n = n_kd;
        if (n_kd > 0) {
            ck(cudaMemsetAsync(
                   rk.imag_v_sum,
                   0,
                   static_cast<Sz>(n_kd) * 4U * sizeof(float),
                   rk.stream
               ),
               "ddp imag zero sum");
            mahcu::PacketV72DenseViews ipv{};
            ipv.tok_v71_bf16 = rk.imag_tok71;
            ipv.desc_i8 = rk.imag_desc_dense;
            ipv.tok_v72_pub_bf16 = rk.imag_tok_pub;
            ipv.tok_v72_priv_bf16 = rk.imag_tok_priv;
            if (qcfg.is_v73_wire()) {
                ipv.tok_ext_bf16 = rk.imag_tok_ext;
            }
            ipv.max_events = ev_stride;
            ipv.enable_s3_equiv = qcfg.enable_s3_equiv;
            const int chunk_max = std::max(1, std::min(rk.ws_q.max_batch, 2048));
            auto eval_im = [&](bool is_real) {
                rk.imag_batch->encode_packet_v72_dense_async(ipv, rk.stream, n_kd);
                if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
                    launch_v72_imag_deal_stamp_lambda(
                        {rk.imag_tok_priv, rk.kd_g, rk.lane_lid, rk.lane_lambda, n_kd},
                        rk.stream
                    );
                }
                for (int off = 0; off < n_kd; off += chunk_max) {
                    const int chunk = std::min(chunk_max, n_kd - off);
                    const int pad_b = pick_imag_pad_batch_ddp(chunk, chunk_max, rk.imag_cap - off);
                    if (pad_b > chunk) {
                        const Sz pad_rows = static_cast<Sz>(pad_b - chunk);
                        const Sz tail_off = static_cast<Sz>(off + chunk);
                        ck(cudaMemsetAsync(
                               rk.imag_tok_priv + tail_off * static_cast<Sz>(kV72PrivWireFloats),
                               0,
                               pad_rows * static_cast<Sz>(kV72PrivWireFloats) *
                                   sizeof(std::uint16_t),
                               rk.stream
                           ),
                           "ddp imag zero pad tok_priv");
                        if (qcfg.is_v73_wire() && rk.imag_tok_ext != nullptr) {
                            ck(cudaMemsetAsync(
                                   rk.imag_tok_ext +
                                       tail_off * static_cast<Sz>(kV72SeqLen * kV73TokExtCols),
                                   0,
                                   pad_rows * static_cast<Sz>(kV72SeqLen * kV73TokExtCols) *
                                       sizeof(std::uint16_t),
                                   rk.stream
                               ),
                               "ddp imag zero pad tok_ext");
                        }
                    }
                    V72ForwardInput fin_im{};
                    fin_im.batch = pad_b;
                    fin_im.total_cands = 0;
                    fin_im.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rk.imag_tok_priv +
                        static_cast<Sz>(off) * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire()) {
                        fin_im.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rk.imag_tok_ext +
                            static_cast<Sz>(off) * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                    }
                    fin_im.events_u32 = nullptr;
                    fin_im.event_lens = nullptr;
                    fin_im.event_seq_len = 0;
                    fin_im.event_stride = 0;
                    fin_im.skip_value_head = false;
                    fin_im.skip_belief_heads = true;
                    fin_im.q_payoff = payoff_vec;
                    V72ForwardOutput fout_im{};
                    v72_model_forward(rk.privq_ema, rk.ws_q, fin_im, fout_im, false, rk.stream);
                    launch_v72_imag_deal_accum_val(
                        {fout_im.rank4_logits,
                         rk.kd_dealer,
                         rk.kd_g,
                         cfg.multi_lambda ? rk.lane_lambda : nullptr,
                         rk.imag_v_real,
                         rk.imag_v_sum,
                         off,
                         chunk,
                         cfg.uma_lambda,
                         cfg.utility_mode,
                         is_real},
                        rk.stream
                    );
                }
            };
            ++rk.rng;
            eval_im(true);
            for (int m = 1; m <= cfg.imag_deal_m; ++m) {
                mahcu::imag_deal_reshuffle_async(
                    *rk.imag_batch,
                    {n_kd,
                     mahcu::mix_u64(rk.base_seed ^ 0x1A6DEA1ULL),
                     rk.rng,
                     static_cast<U32>(m),
                     rk.ecfg.rules.enable_ura_dora,
                     rk.ecfg.rules.enable_special_abortive_draw,
                     cfg.imag_deal_anti},
                    rk.stream
                );
                eval_im(false);
            }
            launch_v72_imag_deal_scatter_cv(
                {rk.kd_t,
                 rk.kd_g,
                 rk.imag_v_real,
                 rk.imag_v_sum,
                 rk.chance_cv4,
                 n_kd,
                 B,
                 cfg.imag_deal_m,
                 eff_gamma,
                 rk.aivat_delta_ch,
                 rk.aivat_w_lag},
                rk.stream
            );
        }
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
        {rk.actor_seat,
         rk.valid_step,
         rk.rew4,
         rk.ds4_pts,
         rk.term_done,
         rk.kyoku_done,
         rk.term_rk4_abs,
         rk.ve,
         rk.boot_rk4_abs,
         cfg.multi_lambda ? rk.lane_lambda : nullptr,
         rk.adv,
         rk.ret,
         rk.rk4_soft,
         rk.hlg,
         rk.hlg_mask,
         cfg.use_q_boost ? rk.q_ch : nullptr,
         rk.v_rk4_act,
         used_unif_boot ? rk.boot_v_exp_abs : nullptr,
         qboost4_active ? rk.v_exp4_rel : nullptr,
         qboost4_active ? rk.q_ch4_rel : nullptr,
         (cfg.aivat_in_rl || cfg.imag_deal_m > 0) ? rk.chance_cv4 : nullptr,
         qboost4_active ? rk.adv_raw : nullptr,
         qboost4_active ? rk.opp_cv_unit : nullptr,
         rk.lc},
        rk.stream
    );
    if (qboost4_active && rk.cstar_opp_stats5 != nullptr) {
        ck(cudaMemsetAsync(rk.cstar_opp_stats5, 0, 5U * sizeof(double), rk.stream), "ddp zcsopp");
        const int n_tb = T * B;
        const unsigned int blks = static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
        if (blks > 0U) {
            ck(launch_v72_ddp_cstar_opp_stats(
                   {rk.adv_raw,
                    rk.opp_cv_unit,
                    rk.valid_step,
                    has_league ? rk.hero_mask : nullptr,
                    rk.cstar_opp_stats5,
                    n_tb},
                   blks,
                   rk.stream
               ),
               "ddp cstar_opp_stats");
        }
        ck(cudaMemcpyAsync(
               rk.h_cstar_opp5,
               rk.cstar_opp_stats5,
               5U * sizeof(double),
               cudaMemcpyDeviceToHost,
               rk.stream
           ),
           "ddp d2h csopp");
        ck(cudaEventRecord(rk.cstar_opp_ev, rk.stream), "ddp rec csopp");
    }
}

}  // namespace hydra3::v72::ddp
