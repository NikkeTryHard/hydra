#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::tv_capture_and_blend() {
    const Sz ccu = static_cast<Sz>(rb.cap_cands);
    if (tv_ring.enabled()) {
        detail::V72TvRolloutInput tv_in{};
        tv_in.tok_priv_tb = rb.tok_priv;
        tv_in.tok_ext_tb = is_v73 ? rb.tok_ext : nullptr;
        tv_in.events_tb = qcfg.enable_event_gru ? rb.events_u32 : nullptr;
        tv_in.event_lens_tb = qcfg.enable_event_gru ? rb.event_lens : nullptr;
        tv_in.desc_compact_tc = rb.desc_compact;
        tv_in.cand_feat_tc = is_v73 ? rb.cand_feat_c : nullptr;
        tv_in.offsets_tb = rb.offsets;
        tv_in.lc_tb = rb.lc;
        tv_in.chosen_idx_tb = rb.chosen_idx;
        tv_in.cat_win_tb = rb.cat_win;
        tv_in.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
        tv_in.term_done_tb = rb.term_done;
        tv_in.term_rank4_abs_tb = rb.term_rank4_abs;
        tv_in.lane_lambda_b = cfg.multi_lambda ? rb.lane_lambda : nullptr;
        tv_in.horizon = T;
        tv_in.cap_cands = static_cast<U32>(ccu);
        tv_in.c_tv = cfg.tv_c_scale;
        tv_in.p_calib = cfg.tv_p_calib;
        tv_in.uma_lambda = cfg.uma_lambda;
        tv_in.utility_mode = cfg.utility_mode;
        tv_in.rng_seed = cfg.seed;
        tv_in.rng_step_base = rng_tick + 1ULL;
        tv_in.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, 0, 0);
        tv_in.uniform_train = cfg.tv_uniform_train;
        tv_in.has_multi_lambda = cfg.multi_lambda;
        tv_in.reset_gen_verified = true;
        rng_tick += static_cast<U64>(T);
        tv_ring.capture_and_commit_rollout_batched(tv_in, stream);
        if (use_gh200 && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
            ck(cudaMemcpyAsync(
                   gh_sync.h_tv_pin,
                   tv_ring.d_write_cursor,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "gh200 tv d2h cur");
            ck(cudaMemcpyAsync(
                   gh_sync.h_tv_pin + 1,
                   tv_ring.d_gen_verified,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "gh200 tv d2h gen");
            ck(cudaMemcpyAsync(
                   gh_sync.h_tv_pin + 2,
                   tv_ring.d_calib_cursor,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "gh200 tv d2h cal");
            ck(cudaMemcpyAsync(
                   gh_sync.h_tv_pin + 3,
                   tv_ring.d_pend_overflow,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "gh200 tv d2h ovf");
            ck(cudaEventRecord(gh_sync.tv_ready_ev, stream), "gh200 tv rec");
        }
    }
    if (regret_active && rb.dr_blend_buf != nullptr) {
        launch_v72_blend_f32(
            {rb.q_priv,
             rb.regret_priv,
             rb.dr_blend_buf,
             static_cast<int>(static_cast<Sz>(T) * ccu),
             eff_regret_dr_blend},
            stream
        );
    }
}

void RlPpoRun::fork_rollout() {
    const float* beh_base = has_league ? rb.beh_logp : rb.old_logp;
    if (fork_ran_this_gen) {
        const auto t_fk0 = std::chrono::steady_clock::now();
        const int f2 = 2 * num_forks;
        ++rng_tick;
        launch_v72_fork_sample_alt(
            {rb.actor_seat,
             rb.valid_step,
             nullptr,
             rb.desc_compact,
             rb.offsets,
             rb.lc,
             rb.chosen_idx,
             beh_base,
             rb.q_priv,
             rb.fork_src_lane,
             rb.fork_src_t,
             rb.fork_valid,
             rb.fork_alt_idx,
             rb.fork_alt_qprob,
             rb.fork_root_seat,
             rb.fork_c_a,
             rb.fork_c_b,
             rb.fork_actions_2f,
             rb.fork_done_2f,
             rb.fork_acc_r_2f,
             rb.fork_steps_2f,
             0,
             num_forks,
             B,
             static_cast<U32>(rb.cap_cands),
             cfg.seed,
             rng_tick,
             make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 0)},
            stream
        );
        float gpow = 1.0F;
        const bool gh200_nosync_fork = (use_gh200 && f2 * 64 <= ws_actor.max_cands);
        for (int fh = 0; fh < cfg.fork_horizon; ++fh) {
            fork_batch->extract_lane_rollout_meta_async(rb.fork_meta_pre, f2, stream);
            if (fh > 0) {
                mahcu::PacketV72DenseViews fpv{};
                fpv.tok_v71_bf16 = rb.tok71_tmp;
                fpv.desc_i8 = rb.desc_dense_tmp;
                fpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
                fpv.events_u32 = acfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
                fpv.event_lens = acfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
                if (acfg.is_v73_wire()) {
                    fpv.tok_ext_bf16 = rb.boot_tok_ext;
                    fpv.cand_feat_bf16 = gh200_nosync_fork ? rb.fork_cand_feat_c : rb.cand_feat_d;
                }
                fpv.max_events = ev_stride;
                fpv.enable_s3_equiv = acfg.enable_s3_equiv;
                if (gh200_nosync_fork) {
                    fpv.compact_desc_i8 = rb.fork_desc_c;
                    fpv.compact_offsets = rb.fork_offs;
                    fpv.compact_lc = rb.fork_lc;
                    fpv.d_tc2_out = rb.d_tc_tmp;
                    fpv.compact_cap_cands = static_cast<U32>(f2) * 64U;
                }
                fork_batch->encode_packet_v72_dense_async(fpv, stream);
                if (cfg.multi_lambda) {
                    launch_v72_rl_stamp_lambda(
                        {rb.boot_pub_tmp,
                         nullptr,
                         rb.lane_lid,
                         rb.lane_lambda,
                         f2,
                         rb.fork_src_lane,
                         num_forks,
                         B},
                        stream
                    );
                    ck(cudaGetLastError(), "rl fork stamp lambda pub");
                }
                int ftc = f2 * 64;
                int fev = acfg.enable_event_gru ? ev_stride : 0;
                if (!gh200_nosync_fork) {
                    ck(cudaMemsetAsync(rb.d_tc_tmp, 0, 2U * sizeof(U32), stream), "fork ztc");
                    launch_v72_rl_compact_desc(
                        {rb.desc_dense_tmp,
                         acfg.enable_event_gru ? rb.boot_evl_tmp : nullptr,
                         rb.fork_desc_c,
                         rb.fork_offs,
                         rb.fork_lc,
                         rb.d_tc_tmp,
                         f2,
                         static_cast<U32>(f2) * 64U,
                         acfg.is_v73_wire() ? rb.cand_feat_d : nullptr,
                         acfg.is_v73_wire() ? rb.fork_cand_feat_c : nullptr},
                        stream
                    );
                    ck(cudaGetLastError(), "rl fork compact");
                    ck(cudaMemcpyAsync(
                           rb.h_tc_pinned,
                           rb.d_tc_tmp,
                           2U * sizeof(U32),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "fork tc d2h");
                    ck(cudaStreamSynchronize(stream), "fork tc sync");
                    ftc = static_cast<int>(
                        std::min<U32>(rb.h_tc_pinned[0], static_cast<U32>(f2) * 64U)
                    );
                    fev = std::min<int>(ev_stride, static_cast<int>(rb.h_tc_pinned[1]));
                    if (ftc <= 0) {
                        break;
                    }
                }
                V72ForwardInput fin_f{};
                fin_f.batch = f2;
                fin_f.total_cands = ftc;
                fin_f.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_pub_tmp);
                if (acfg.is_v73_wire()) {
                    fin_f.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
                    fin_f.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rb.fork_cand_feat_c);
                }
                fin_f.desc_i8 = rb.fork_desc_c;
                fin_f.offsets = rb.fork_offs;
                fin_f.legal_count = rb.fork_lc;
                fin_f.events_u32 = (acfg.enable_event_gru && fev > 0) ? rb.boot_ev_tmp : nullptr;
                fin_f.event_lens = (acfg.enable_event_gru && fev > 0) ? rb.boot_evl_tmp : nullptr;
                fin_f.event_seq_len = acfg.enable_event_gru ? fev : 0;
                fin_f.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                fin_f.skip_value_head = true;
                fin_f.skip_belief_heads = true;
                fin_f.skip_q_pub_head = true;
                V72ForwardOutput fout_f{};
                v72_model_forward(actor_ema, ws_actor, fin_f, fout_f, false, stream);
                launch_v72_logsoftmax_sample(
                    {f2, 0.0F, 0ULL},  // greedy CRN continuation (0 action-sampling noise!)
                    {fout_f.action_logits,
                     rb.fork_desc_c,
                     rb.fork_offs,
                     rb.fork_lc,
                     nullptr,
                     nullptr,
                     rb.fork_actions_2f,
                     nullptr},
                    stream
                );
            }
            fork_batch->step_cohort_async(rb.fork_actions_2f, stream, true);
            fork_batch->extract_lane_rollout_meta_async(rb.fork_meta_post, f2, stream);
            launch_v72_fork_step_accum(
                {rb.fork_meta_pre,
                 rb.fork_meta_post,
                 rb.fork_root_seat,
                 rb.fork_done_2f,
                 rb.fork_acc_r_2f,
                 rb.fork_steps_2f,
                 rb.fork_term_rk4_2f,
                 num_forks,
                 gpow,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.score_shaping_weight,
                 cfg.multi_lambda ? rb.lane_lambda : nullptr,
                 rb.fork_src_lane},
                stream
            );
            gpow *= eff_gamma;
        }
        {
            mahcu::PacketV72DenseViews fpv{};
            fpv.tok_v71_bf16 = rb.tok71_tmp;
            fpv.desc_i8 = rb.desc_dense_tmp;
            fpv.tok_v72_pub_bf16 = rb.boot_pub_tmp;
            fpv.tok_v72_priv_bf16 = rb.boot_priv_tmp;
            fpv.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
            fpv.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
            if (qcfg.is_v73_wire()) {
                fpv.tok_ext_bf16 = rb.boot_tok_ext;
            }
            fpv.max_events = ev_stride;
            fpv.enable_s3_equiv = qcfg.enable_s3_equiv;
            fork_batch->encode_packet_v72_dense_async(fpv, stream);
            if (cfg.multi_lambda) {
                launch_v72_rl_stamp_lambda(
                    {rb.boot_pub_tmp,
                     rb.boot_priv_tmp,
                     rb.lane_lid,
                     rb.lane_lambda,
                     f2,
                     rb.fork_src_lane,
                     num_forks,
                     B},
                    stream
                );
                ck(cudaGetLastError(), "rl fork stamp lambda boot");
            }
            V72ForwardInput fin_fb{};
            fin_fb.batch = f2;
            fin_fb.total_cands = 0;
            fin_fb.tokens_bf16 = reinterpret_cast<const Bf16*>(rb.boot_priv_tmp);
            if (qcfg.is_v73_wire()) {
                fin_fb.tok_ext_bf16 = reinterpret_cast<const Bf16*>(rb.boot_tok_ext);
            }
            fin_fb.events_u32 = qcfg.enable_event_gru ? rb.boot_ev_tmp : nullptr;
            fin_fb.event_lens = qcfg.enable_event_gru ? rb.boot_evl_tmp : nullptr;
            fin_fb.event_seq_len = qcfg.enable_event_gru ? ev_stride : 0;
            fin_fb.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_fb.skip_belief_heads = true;
            fin_fb.q_payoff = payoff_vec;
            V72ForwardOutput fout_fb{};
            v72_model_forward(privq_ema, ws_privq, fin_fb, fout_fb, false, stream);
            launch_v72_extract_cur_player(rb.fork_meta_post, rb.fork_cur_p, f2, stream);
            launch_v72_extract_boot_rank4_probs(
                f2,
                fout_fb.rank4_logits,
                rb.fork_cur_p,
                rb.fork_boot_rk4,
                stream
            );
            launch_v72_fork_finalize_returns(
                {rb.fork_root_seat,
                 rb.fork_done_2f,
                 rb.fork_acc_r_2f,
                 rb.fork_steps_2f,
                 rb.fork_term_rk4_2f,
                 rb.fork_boot_rk4,
                 rb.fork_g_a,
                 rb.fork_g_b,
                 rb.fork_rk4_a,
                 rb.fork_rk4_b,
                 num_forks,
                 eff_gamma,
                 cfg.uma_lambda,
                 cfg.utility_mode,
                 cfg.multi_lambda ? rb.lane_lambda : nullptr,
                 rb.fork_src_lane},
                stream
            );
            const bool has_reg_fk = (regret_active && rb.fork_d_a != nullptr);
            if (has_reg_fk) {
                launch_v72_fork_extract_regret(
                    {rb.offsets,
                     rb.lc,
                     rb.chosen_idx,
                     rb.regret_priv,
                     rb.fork_src_lane,
                     rb.fork_src_t,
                     rb.fork_valid,
                     rb.fork_alt_idx,
                     rb.fork_d_a,
                     rb.fork_d_b,
                     num_forks,
                     B,
                     static_cast<U32>(rb.cap_cands)},
                    stream
                );
            }
            if (use_gh200) {
                const Sz nfu = static_cast<Sz>(num_forks);
                std::uint8_t* p_fv = gh_sync.h_fork_u8_pin;
                std::uint8_t* p_fu = gh_sync.h_fork_u8_pin + nfu;
                float* p_ga = gh_sync.h_fork_f32_pin;
                float* p_gb = gh_sync.h_fork_f32_pin + nfu;
                float* p_ca = gh_sync.h_fork_f32_pin + 2U * nfu;
                float* p_cb = gh_sync.h_fork_f32_pin + 3U * nfu;
                float* p_da = gh_sync.h_fork_f32_pin + 4U * nfu;
                float* p_db = gh_sync.h_fork_f32_pin + 5U * nfu;
                ck(cudaMemcpyAsync(p_fv, rb.fork_valid, nfu, cudaMemcpyDeviceToHost, stream),
                   "fork d2h v");
                ck(cudaMemcpyAsync(p_fu, rb.fork_is_unif, nfu, cudaMemcpyDeviceToHost, stream),
                   "fork d2h u");
                ck(cudaMemcpyAsync(p_ga, rb.fork_g_a, nfu * 4U, cudaMemcpyDeviceToHost, stream),
                   "fork d2h ga");
                ck(cudaMemcpyAsync(p_gb, rb.fork_g_b, nfu * 4U, cudaMemcpyDeviceToHost, stream),
                   "fork d2h gb");
                ck(cudaMemcpyAsync(p_ca, rb.fork_c_a, nfu * 4U, cudaMemcpyDeviceToHost, stream),
                   "fork d2h ca");
                ck(cudaMemcpyAsync(p_cb, rb.fork_c_b, nfu * 4U, cudaMemcpyDeviceToHost, stream),
                   "fork d2h cb");
                if (has_reg_fk) {
                    ck(cudaMemcpyAsync(p_da, rb.fork_d_a, nfu * 4U, cudaMemcpyDeviceToHost, stream),
                       "fork d2h da");
                    ck(cudaMemcpyAsync(p_db, rb.fork_d_b, nfu * 4U, cudaMemcpyDeviceToHost, stream),
                       "fork d2h db");
                }
                ck(cudaEventRecord(gh_sync.fork_d2h_ev, stream), "gh200 fork ev");
                gh200_fork_pending = true;
                gh200_fork_has_regret = has_reg_fk;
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
                       rb.fork_valid,
                       static_cast<Sz>(num_forks),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "fork d2h v");
                ck(cudaMemcpyAsync(
                       h_fu.data(),
                       rb.fork_is_unif,
                       static_cast<Sz>(num_forks),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "fork d2h u");
                ck(cudaMemcpyAsync(
                       h_ga.data(),
                       rb.fork_g_a,
                       static_cast<Sz>(num_forks) * 4U,
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "fork d2h ga");
                ck(cudaMemcpyAsync(
                       h_gb.data(),
                       rb.fork_g_b,
                       static_cast<Sz>(num_forks) * 4U,
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "fork d2h gb");
                ck(cudaMemcpyAsync(
                       h_ca.data(),
                       rb.fork_c_a,
                       static_cast<Sz>(num_forks) * 4U,
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "fork d2h ca");
                ck(cudaMemcpyAsync(
                       h_cb.data(),
                       rb.fork_c_b,
                       static_cast<Sz>(num_forks) * 4U,
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "fork d2h cb");
                if (has_reg_fk) {
                    ck(cudaMemcpyAsync(
                           h_da.data(),
                           rb.fork_d_a,
                           static_cast<Sz>(num_forks) * 4U,
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "fork d2h da");
                    ck(cudaMemcpyAsync(
                           h_db.data(),
                           rb.fork_d_b,
                           static_cast<Sz>(num_forks) * 4U,
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "fork d2h db");
                }
                ck(cudaStreamSynchronize(stream), "fork d2h sync");
                finalize_fork_diag(
                    h_fv.data(),
                    h_fu.data(),
                    h_ga.data(),
                    h_gb.data(),
                    h_ca.data(),
                    h_cb.data(),
                    h_da.empty() ? nullptr : h_da.data(),
                    h_db.empty() ? nullptr : h_db.data()
                );
            }
        }
        fork_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fk0)
                .count();
    }
}

}  // namespace hydra3::v72::rl
