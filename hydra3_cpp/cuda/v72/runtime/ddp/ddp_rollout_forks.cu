#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::rollout_rank_forks(int r, RlRank& rk) {
    const float* beh_base = has_league ? rk.beh_lp : rk.old_lp;
    if (rk.fork_ran) {
        const auto t_fk0 = std::chrono::steady_clock::now();
        const int f2 = 2 * num_forks;
        ++rk.rng;
        launch_v72_fork_sample_alt(
            {rk.actor_seat,
             rk.valid_step,
             nullptr,
             rk.desc_c,
             rk.offs,
             rk.lc,
             rk.ch,
             beh_base,
             rk.qp,
             rk.fork_src_lane,
             rk.fork_src_t,
             rk.fork_valid,
             rk.fork_alt_idx,
             rk.fork_alt_qprob,
             rk.fork_root_seat,
             rk.fork_c_a,
             rk.fork_c_b,
             rk.fork_actions_2f,
             rk.fork_done_2f,
             rk.fork_acc_r_2f,
             rk.fork_steps_2f,
             0,
             num_forks,
             B,
             cap_cands,
             cfg.seed,
             rk.rng,
             make_v72_rng_stream(V72RngDomain::ForkAlt, r, 0)},
            rk.stream
        );
        float gpow = 1.0F;
        const bool gh200_nosync_fork = (rk.use_gh200 && f2 * 64 <= rk.ws_a.max_cands);
        for (int fh = 0; fh < cfg.fork_horizon; ++fh) {
            rk.fork_batch->extract_lane_rollout_meta_async(rk.fork_meta_pre, f2, rk.stream);
            if (fh > 0) {
                mahcu::PacketV72DenseViews fpv{};
                fpv.tok_v71_bf16 = rk.tok71;
                fpv.desc_i8 = rk.desc_d;
                fpv.tok_v72_pub_bf16 = rk.boot_pub;
                fpv.events_u32 = acfg.enable_event_gru ? rk.boot_ev : nullptr;
                fpv.event_lens = acfg.enable_event_gru ? rk.boot_evl : nullptr;
                if (acfg.is_v73_wire()) {
                    fpv.tok_ext_bf16 = rk.boot_tok_ext;
                    fpv.cand_feat_bf16 = rk.cand_feat_d;
                }
                fpv.max_events = ev_stride;
                fpv.enable_s3_equiv = acfg.enable_s3_equiv;
                rk.fork_batch->encode_packet_v72_dense_async(fpv, rk.stream);
                if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
                    ck(launch_v72_ddp_stamp_lambda(
                           {rk.boot_pub,
                            nullptr,
                            rk.lane_lid,
                            rk.lane_lambda,
                            f2,
                            rk.fork_src_lane,
                            num_forks,
                            B},
                           rk.stream
                       ),
                       "ddp fk stamp lambda");
                }
                int ftc = f2 * 64;
                int fev = acfg.enable_event_gru ? ev_stride : 0;
                if (gh200_nosync_fork) {
                    ck(cudaMemsetAsync(rk.d_tc, 0, sizeof(U32), rk.stream), "ddp fk ztc");
                    ck(launch_v72_ddp_compact_desc(
                           {rk.desc_d,
                            nullptr,
                            rk.fork_desc_c,
                            rk.fork_offs,
                            rk.fork_lc,
                            rk.d_tc,
                            f2,
                            static_cast<U32>(f2) * 64U,
                            acfg.is_v73_wire() ? rk.cand_feat_d : nullptr,
                            acfg.is_v73_wire() ? rk.fork_cand_feat_c : nullptr},
                           rk.stream
                       ),
                       "ddp fk compact");
                } else {
                    ck(cudaMemsetAsync(rk.d_tc, 0, 2U * sizeof(U32), rk.stream), "ddp fk ztc");
                    ck(launch_v72_ddp_compact_desc(
                           {rk.desc_d,
                            acfg.enable_event_gru ? rk.boot_evl : nullptr,
                            rk.fork_desc_c,
                            rk.fork_offs,
                            rk.fork_lc,
                            rk.d_tc,
                            f2,
                            static_cast<U32>(f2) * 64U,
                            acfg.is_v73_wire() ? rk.cand_feat_d : nullptr,
                            acfg.is_v73_wire() ? rk.fork_cand_feat_c : nullptr},
                           rk.stream
                       ),
                       "ddp fk compact");
                    ck(cudaMemcpyAsync(
                           rk.h_tc,
                           rk.d_tc,
                           2U * sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           rk.stream
                       ),
                       "ddp fk tc");
                    ck(cudaStreamSynchronize(rk.stream), "ddp fk tc sync");
                    ftc = static_cast<int>(std::min<U32>(rk.h_tc[0], static_cast<U32>(f2) * 64U));
                    fev = std::min<int>(ev_stride, static_cast<int>(rk.h_tc[1]));
                    if (ftc <= 0) {
                        break;
                    }
                }
                V72ForwardInput fin_f{};
                fin_f.batch = f2;
                fin_f.total_cands = ftc;
                fin_f.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_pub);
                if (acfg.is_v73_wire()) {
                    fin_f.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
                    fin_f.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rk.fork_cand_feat_c);
                }
                fin_f.desc_i8 = rk.fork_desc_c;
                fin_f.offsets = rk.fork_offs;
                fin_f.legal_count = rk.fork_lc;
                fin_f.events_u32 = (acfg.enable_event_gru && fev > 0) ? rk.boot_ev : nullptr;
                fin_f.event_lens = (acfg.enable_event_gru && fev > 0) ? rk.boot_evl : nullptr;
                fin_f.event_seq_len = acfg.enable_event_gru ? fev : 0;
                fin_f.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                fin_f.skip_value_head = true;
                fin_f.skip_belief_heads = true;
                fin_f.skip_q_pub_head = true;
                V72ForwardOutput fout_f{};
                v72_model_forward(rk.actor_ema, rk.ws_a, fin_f, fout_f, false, rk.stream);
                launch_v72_logsoftmax_sample(
                    {f2, 0.0F, 0ULL},
                    {fout_f.action_logits,
                     rk.fork_desc_c,
                     rk.fork_offs,
                     rk.fork_lc,
                     nullptr,
                     nullptr,
                     rk.fork_actions_2f,
                     nullptr,
                     nullptr},
                    rk.stream
                );
            }
            rk.fork_batch->step_cohort_async(rk.fork_actions_2f, rk.stream, true);
            rk.fork_batch->extract_lane_rollout_meta_async(rk.fork_meta_post, f2, rk.stream);
            launch_v72_fork_step_accum(
                {rk.fork_meta_pre,
                 rk.fork_meta_post,
                 rk.fork_root_seat,
                 rk.fork_done_2f,
                 rk.fork_acc_r_2f,
                 rk.fork_steps_2f,
                 rk.fork_term_rk4_2f,
                 num_forks,
                 gpow,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.score_shaping_weight,
                 cfg.multi_lambda ? rk.lane_lambda : nullptr,
                 rk.fork_src_lane},
                rk.stream
            );
            gpow *= eff_gamma;
        }
        mahcu::PacketV72DenseViews fpv{};
        fpv.tok_v71_bf16 = rk.tok71;
        fpv.desc_i8 = rk.desc_d;
        fpv.tok_v72_pub_bf16 = rk.boot_pub;
        fpv.tok_v72_priv_bf16 = rk.boot_priv;
        fpv.events_u32 = qcfg.enable_event_gru ? rk.boot_ev : nullptr;
        fpv.event_lens = qcfg.enable_event_gru ? rk.boot_evl : nullptr;
        if (qcfg.is_v73_wire()) {
            fpv.tok_ext_bf16 = rk.boot_tok_ext;
        }
        fpv.max_events = ev_stride;
        fpv.enable_s3_equiv = qcfg.enable_s3_equiv;
        rk.fork_batch->encode_packet_v72_dense_async(fpv, rk.stream);
        if (cfg.multi_lambda && rk.lane_lid != nullptr && rk.lane_lambda != nullptr) {
            ck(launch_v72_ddp_stamp_lambda(
                   {nullptr,
                    rk.boot_priv,
                    rk.lane_lid,
                    rk.lane_lambda,
                    f2,
                    rk.fork_src_lane,
                    num_forks,
                    B},
                   rk.stream
               ),
               "ddp fkb stamp lambda");
        }
        V72ForwardInput fin_fb{};
        fin_fb.batch = f2;
        fin_fb.total_cands = 0;
        fin_fb.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.boot_priv);
        if (qcfg.is_v73_wire()) {
            fin_fb.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rk.boot_tok_ext);
        }
        fin_fb.events_u32 = qcfg.enable_event_gru ? rk.boot_ev : nullptr;
        fin_fb.event_lens = qcfg.enable_event_gru ? rk.boot_evl : nullptr;
        fin_fb.event_seq_len = qcfg.enable_event_gru ? ev_stride : 0;
        fin_fb.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
        fin_fb.skip_belief_heads = true;
        fin_fb.q_payoff = payoff_vec;
        V72ForwardOutput fout_fb{};
        v72_model_forward(rk.privq_ema, rk.ws_q, fin_fb, fout_fb, false, rk.stream);
        launch_v72_extract_cur_player(rk.fork_meta_post, rk.fork_cur_p, f2, rk.stream);
        launch_v72_extract_boot_rank4_probs(
            f2,
            fout_fb.rank4_logits,
            rk.fork_cur_p,
            rk.fork_boot_rk4,
            rk.stream
        );
        launch_v72_fork_finalize_returns(
            {rk.fork_root_seat,
             rk.fork_done_2f,
             rk.fork_acc_r_2f,
             rk.fork_steps_2f,
             rk.fork_term_rk4_2f,
             rk.fork_boot_rk4,
             rk.fork_g_a,
             rk.fork_g_b,
             rk.fork_rk4_a,
             rk.fork_rk4_b,
             num_forks,
             eff_gamma,
             cfg.uma_lambda,
             cfg.utility_mode,
             cfg.multi_lambda ? rk.lane_lambda : nullptr,
             rk.fork_src_lane},
            rk.stream
        );
        const bool has_reg_fk = (regret_active && rk.fork_d_a != nullptr);
        if (has_reg_fk) {
            launch_v72_fork_extract_regret(
                {rk.offs,
                 rk.lc,
                 rk.ch,
                 rk.regret_priv,
                 rk.fork_src_lane,
                 rk.fork_src_t,
                 rk.fork_valid,
                 rk.fork_alt_idx,
                 rk.fork_d_a,
                 rk.fork_d_b,
                 num_forks,
                 B,
                 cap_cands},
                rk.stream
            );
        }
        if (all_gh200) {
            const Sz nfu = static_cast<Sz>(num_forks);
            std::uint8_t* p_fv = rk.gh_fork_u8_pin;
            std::uint8_t* p_fu = rk.gh_fork_u8_pin + nfu;
            float* p_ga = rk.gh_fork_f32_pin;
            float* p_gb = rk.gh_fork_f32_pin + nfu;
            float* p_ca = rk.gh_fork_f32_pin + 2U * nfu;
            float* p_cb = rk.gh_fork_f32_pin + 3U * nfu;
            float* p_da = rk.gh_fork_f32_pin + 4U * nfu;
            float* p_db = rk.gh_fork_f32_pin + 5U * nfu;
            ck(cudaMemcpyAsync(p_fv, rk.fork_valid, nfu, cudaMemcpyDeviceToHost, rk.stream),
               "ddp fk v");
            ck(cudaMemcpyAsync(p_fu, rk.fork_is_unif, nfu, cudaMemcpyDeviceToHost, rk.stream),
               "ddp fk u");
            ck(cudaMemcpyAsync(p_ga, rk.fork_g_a, nfu * 4U, cudaMemcpyDeviceToHost, rk.stream),
               "ddp fk ga");
            ck(cudaMemcpyAsync(p_gb, rk.fork_g_b, nfu * 4U, cudaMemcpyDeviceToHost, rk.stream),
               "ddp fk gb");
            ck(cudaMemcpyAsync(p_ca, rk.fork_c_a, nfu * 4U, cudaMemcpyDeviceToHost, rk.stream),
               "ddp fk ca");
            ck(cudaMemcpyAsync(p_cb, rk.fork_c_b, nfu * 4U, cudaMemcpyDeviceToHost, rk.stream),
               "ddp fk cb");
            if (has_reg_fk) {
                ck(cudaMemcpyAsync(p_da, rk.fork_d_a, nfu * 4U, cudaMemcpyDeviceToHost, rk.stream),
                   "ddp fk da");
                ck(cudaMemcpyAsync(p_db, rk.fork_d_b, nfu * 4U, cudaMemcpyDeviceToHost, rk.stream),
                   "ddp fk db");
            }
            ck(cudaEventRecord(rk.gh_fork_ev, rk.stream), "ddp gh fk ev");
            rk.gh_fork_pending = true;
            rk.gh_fork_has_regret = has_reg_fk;
        } else {
            std::vector<std::uint8_t> h_fv(static_cast<Sz>(num_forks), 0U);
            std::vector<std::uint8_t> h_fu(static_cast<Sz>(num_forks), 0U);
            std::vector<float> h_ga(static_cast<Sz>(num_forks), 0.0F);
            std::vector<float> h_gb(static_cast<Sz>(num_forks), 0.0F);
            std::vector<float> h_ca(static_cast<Sz>(num_forks), 0.0F);
            std::vector<float> h_cb(static_cast<Sz>(num_forks), 0.0F);
            std::vector<float> h_da;
            std::vector<float> h_db;
            if (has_reg_fk) {
                h_da.assign(static_cast<Sz>(num_forks), 0.0F);
                h_db.assign(static_cast<Sz>(num_forks), 0.0F);
            }
            ck(cudaMemcpyAsync(
                   h_fv.data(),
                   rk.fork_valid,
                   static_cast<Sz>(num_forks),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp fk v");
            ck(cudaMemcpyAsync(
                   h_fu.data(),
                   rk.fork_is_unif,
                   static_cast<Sz>(num_forks),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp fk u");
            ck(cudaMemcpyAsync(
                   h_ga.data(),
                   rk.fork_g_a,
                   static_cast<Sz>(num_forks) * 4U,
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp fk ga");
            ck(cudaMemcpyAsync(
                   h_gb.data(),
                   rk.fork_g_b,
                   static_cast<Sz>(num_forks) * 4U,
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp fk gb");
            ck(cudaMemcpyAsync(
                   h_ca.data(),
                   rk.fork_c_a,
                   static_cast<Sz>(num_forks) * 4U,
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp fk ca");
            ck(cudaMemcpyAsync(
                   h_cb.data(),
                   rk.fork_c_b,
                   static_cast<Sz>(num_forks) * 4U,
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp fk cb");
            if (has_reg_fk) {
                ck(cudaMemcpyAsync(
                       h_da.data(),
                       rk.fork_d_a,
                       static_cast<Sz>(num_forks) * 4U,
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp fk da");
                ck(cudaMemcpyAsync(
                       h_db.data(),
                       rk.fork_d_b,
                       static_cast<Sz>(num_forks) * 4U,
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp fk db");
            }
            ck(cudaStreamSynchronize(rk.stream), "ddp fk sync");
            for (int fi = 0; fi < num_forks; ++fi) {
                if (h_fv[static_cast<Sz>(fi)] == 0U) {
                    continue;
                }
                const double dg =
                    static_cast<double>(h_gb[static_cast<Sz>(fi)] - h_ga[static_cast<Sz>(fi)]);
                const double dc =
                    static_cast<double>(h_cb[static_cast<Sz>(fi)] - h_ca[static_cast<Sz>(fi)]);
                const bool sign_ok = (dg >= 0.0 && dc >= 0.0) || (dg < 0.0 && dc < 0.0);
                const double dd = (has_reg_fk && !h_da.empty())
                    ? static_cast<double>(h_db[static_cast<Sz>(fi)] - h_da[static_cast<Sz>(fi)])
                    : 0.0;
                const bool d_sign_ok = (dg >= 0.0 && dd >= 0.0) || (dg < 0.0 && dd < 0.0);
                rk.regret_mse_sum += (dd - dg) * (dd - dg);
                if (h_fu[static_cast<Sz>(fi)] != 0U) {
                    ++rk.fork_u_valid;
                    rk.fork_s_xy += dg * dc;
                    rk.fork_s_xx += dc * dc;
                    if (sign_ok) {
                        ++rk.fork_u_sign_ok;
                    }
                    rk.regret_s_xy += dg * dd;
                    rk.regret_s_xx += dd * dd;
                    if (d_sign_ok) {
                        ++rk.regret_u_sign_ok;
                    }
                    if (has_reg_fk && !h_da.empty()) {
                        rk.regret_u_dd.push_back(dd);
                        rk.regret_u_dg.push_back(dg);
                    }
                } else {
                    ++rk.fork_s_valid;
                    if (sign_ok) {
                        ++rk.fork_s_sign_ok;
                    }
                    if (d_sign_ok) {
                        ++rk.regret_s_sign_ok;
                    }
                }
            }
        }
        if (r == 0) {
            fork_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fk0)
                    .count();
        }
    }
}

}  // namespace hydra3::v72::ddp
