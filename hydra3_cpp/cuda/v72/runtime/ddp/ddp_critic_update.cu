#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::run_critic_epochs(int gen) {
    for (int ep = 0; ep < cfg.critic_epochs; ++ep) {
        const std::vector<int> critic_perm =
            build_tick_perm(gen, critic_mb_t, num_mb_critic, 1000 + ep + 1, all_pack2);
        for (int t0 = 0; t0 < T; t0 += critic_mb_t) {
            const int t1 = std::min(T, t0 + critic_mb_t);
            const float inv_mb_w = inv_w / static_cast<float>(t1 - t0);
            const bool run_tv_here =
                tv_active_this_gen && (cfg.tv_every_mb || (ep == 0 && t0 == 0));
            bool mb_has_fork = false;
            if (ep == 0 && any_rank_fork_ran && (cfg.fork_pair_weight > 0.0F || regret_active)) {
                for (int fidx = t0; fidx < t1; ++fidx) {
                    if (step_has_fork[static_cast<Sz>(critic_perm[static_cast<Sz>(fidx)])]) {
                        mb_has_fork = true;
                        break;
                    }
                }
            }
            // All W ranks share identical host-computed skip_ro_critic, run_tv_here, and
            // mb_has_fork (tv_active_this_gen uses cross-rank min_fill >= tv_min_fill), so
            // every rank takes the exact same continue / AllReduce / optimizer step decision.
            if (skip_ro_critic && !run_tv_here && !mb_has_fork) {
                continue;
            }
            if (run_tv_here) {
                ++tv_opt_steps_total;
                ++tv_mb_runs_this_gen;
            }
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                rk.privq.zero_grad(rk.stream);
                if (!skip_ro_critic || mb_has_fork) {
                    for (int idx = t0; idx < t1;) {
                        const int t = critic_perm[static_cast<Sz>(idx)];
                        const Sz tu = static_cast<Sz>(t);
                        const int tc = rk.tc_t[tu];
                        if (tc <= 0) {
                            ++idx;
                            continue;
                        }
                        const bool pair2 = rk.pack2_enabled && (idx + 1 < t1) &&
                            (critic_perm[static_cast<Sz>(idx + 1)] == t + 1) &&
                            (rk.tc_t[tu + 1U] > 0) &&
                            (tc + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
                        const bool use_fork_pair = (ep == 0) && rk.fork_ran &&
                            (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
                        if (skip_ro_critic && !use_fork_pair) {
                            idx += pair2 ? 2 : 1;
                            continue;
                        }
                        const bool pure_vhead_ro_step =
                            (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F &&
                             !use_fork_pair && !regret_active && !qboost4_active);
                        const int b_eff = pair2 ? (2 * B) : B;
                        const int tc_eff = pair2 ? (tc + rk.tc_t[tu + 1U]) : tc;
                        const float w_mult = pair2 ? 2.0F : 1.0F;
                        const std::int8_t* desc_ptr = rk.desc_c + tu * cc * 16U;
                        const U32* off_ptr = rk.offs + tu * b;
                        const float* beh_src_q = has_league ? rk.beh_lp : rk.old_lp;
                        const float* beh_ptr_q = regret_active ? (beh_src_q + tu * cc) : nullptr;
                        const std::uint16_t* cf_ptr = qcfg.is_v73_wire()
                            ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                            : nullptr;
                        if (pair2 && !pure_vhead_ro_step) {
                            const U32 u_tc0 = static_cast<U32>(tc);
                            const U32 u_tc1 = static_cast<U32>(rk.tc_t[tu + 1U]);
                            gh200::launch_v72_gh200_pack_pair_offsets(
                                {B, u_tc0},
                                {rk.offs + tu * b, rk.offs + (tu + 1U) * b, rk.pack_offsets},
                                rk.stream
                            );
                            gh200::launch_v72_gh200_pack_pair_cands(
                                {u_tc0, u_tc1},
                                {rk.desc_c + tu * cc * 16U,
                                 rk.desc_c + (tu + 1U) * cc * 16U,
                                 rk.pack_desc,
                                 regret_active ? (beh_src_q + tu * cc) : nullptr,
                                 regret_active ? (beh_src_q + (tu + 1U) * cc) : nullptr,
                                 regret_active ? rk.pack_old_lp : nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 nullptr},
                                rk.stream
                            );
                            if (qcfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                                ck(cudaMemcpyAsync(
                                       rk.pack_cand_feat,
                                       rk.cand_feat_c + tu * cc * kCfCols,
                                       static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp pack ccf0");
                                ck(cudaMemcpyAsync(
                                       rk.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                       rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                                       static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice,
                                       rk.stream
                                   ),
                                   "ddp pack ccf1");
                                cf_ptr = rk.pack_cand_feat;
                            }
                            desc_ptr = rk.pack_desc;
                            off_ptr = rk.pack_offsets;
                            beh_ptr_q = regret_active ? rk.pack_old_lp : nullptr;
                        }
                        const int max_ev =
                            pair2 ? std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]) : rk.ev_t[tu];
                        V72ForwardInput fin_q{};
                        fin_q.batch = b_eff;
                        fin_q.total_cands = pure_vhead_ro_step ? 0 : tc_eff;
                        fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats)
                        );
                        if (qcfg.is_v73_wire()) {
                            fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                                rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                            );
                            fin_q.cand_feat_bf16 = pure_vhead_ro_step
                                ? nullptr
                                : reinterpret_cast<const Bf16*>(cf_ptr);
                        }
                        fin_q.desc_i8 = pure_vhead_ro_step ? nullptr : desc_ptr;
                        fin_q.offsets = pure_vhead_ro_step ? nullptr : off_ptr;
                        fin_q.legal_count = pure_vhead_ro_step ? nullptr : (rk.lc + tu * b);
                        fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                            ? (rk.ev_u32 + tu * b * ev_s)
                            : nullptr;
                        fin_q.event_lens =
                            (qcfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                        fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                        fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
                        fin_q.emit_regret_head = regret_active;
                        fin_q.q_payoff = payoff_vec;
                        if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                            fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                            fin_q.q_utility_mode = cfg.utility_mode;
                        }
                        V72ForwardOutput fout_q{};
                        v72_model_forward(rk.privq, rk.ws_q, fin_q, fout_q, true, rk.stream);
                        if (!pure_vhead_ro_step) {
                            if (!gh200_skip_q_tgt_memset) {
                                ck(cudaMemsetAsync(
                                       rk.qt_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       rk.stream
                                   ),
                                   "qt");
                            }
                            ck(cudaMemsetAsync(
                                   rk.qm_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   rk.stream
                               ),
                               "qm");
                            if (cfg.dist_q_rank4) {
                                if (!gh200_skip_q_tgt_memset) {
                                    ck(cudaMemsetAsync(
                                           rk.qrk4_t_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 16U,
                                           rk.stream
                                       ),
                                       "qrt");
                                }
                                ck(cudaMemsetAsync(
                                       rk.qrk4_m_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       rk.stream
                                   ),
                                   "qrm");
                                if (qboost4_active) {
                                    if (!gh200_skip_q_tgt_memset) {
                                        ck(cudaMemsetAsync(
                                               rk.qrk4_opp_t_mb,
                                               0,
                                               static_cast<Sz>(tc_eff) * 48U,
                                               rk.stream
                                           ),
                                           "qrot");
                                    }
                                    ck(cudaMemsetAsync(
                                           rk.qrk4_opp_m_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 4U,
                                           rk.stream
                                       ),
                                       "qrom");
                                }
                            }
                            launch_v72_scatter_chosen_q_targets(
                                b_eff,
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 rk.ch + tu * b,
                                 rk.ret + tu * b,
                                 rk.qt_mb,
                                 rk.qm_mb,
                                 cfg.dist_q_rank4 ? (rk.rk4_soft + tu * b * 16U) : nullptr,
                                 cfg.dist_q_rank4 ? rk.qrk4_t_mb : nullptr,
                                 cfg.dist_q_rank4 ? rk.qrk4_m_mb : nullptr,
                                 qboost4_active ? rk.qrk4_opp_t_mb : nullptr,
                                 qboost4_active ? rk.qrk4_opp_m_mb : nullptr,
                                 B,
                                 rk.tv_ring.enabled(),
                                 has_league ? (rk.hero_mask + tu * b) : nullptr},
                                rk.stream
                            );
                        }
                        if (use_fork_pair) {
                            ck(cudaMemsetAsync(
                                   rk.q_pair_grad_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * sizeof(float),
                                   rk.stream
                               ),
                               "ddp zero q_pair_grad");
                            launch_v72_fork_scatter_critic_pair(
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 rk.ch + tu * b,
                                 rk.fork_valid,
                                 rk.fork_alt_idx,
                                 rk.fork_g_a,
                                 rk.fork_g_b,
                                 rk.fork_rk4_b,
                                 fout_q.action_logits,
                                 rk.qt_mb,
                                 rk.qm_mb,
                                 cfg.dist_q_rank4 ? rk.qrk4_t_mb : nullptr,
                                 cfg.dist_q_rank4 ? rk.qrk4_m_mb : nullptr,
                                 rk.q_pair_grad_mb,
                                 rk.fork_src_lane,
                                 rk.fork_src_t,
                                 0,
                                 num_forks,
                                 t,
                                 pair2 ? (t + 1) : -1,
                                 B,
                                 cfg.fork_pair_weight * inv_w,
                                 num_mb_critic,
                                 rk.tv_ring.enabled()},
                                rk.stream
                            );
                        }
                        if (regret_active && fout_q.regret_logits != nullptr) {
                            launch_v72_regret_gauge_grad(
                                {fin_q.offsets,
                                 fin_q.legal_count,
                                 beh_ptr_q,
                                 fout_q.regret_logits,
                                 rk.regret_grad_mb,
                                 b_eff,
                                 cfg.regret_gauge_weight * inv_mb_w * w_mult,
                                 B,
                                 rk.tv_ring.enabled(),
                                 has_league ? (rk.hero_mask + tu * b) : nullptr},
                                rk.stream
                            );
                            if (use_fork_pair) {
                                launch_v72_fork_scatter_regret_pair(
                                    {fin_q.offsets,
                                     fin_q.legal_count,
                                     rk.ch + tu * b,
                                     rk.fork_valid,
                                     rk.fork_alt_idx,
                                     rk.fork_g_a,
                                     rk.fork_g_b,
                                     fout_q.regret_logits,
                                     rk.regret_grad_mb,
                                     nullptr,
                                     rk.fork_src_lane,
                                     rk.fork_src_t,
                                     num_forks,
                                     t,
                                     pair2 ? (t + 1) : -1,
                                     B,
                                     cfg.regret_weight * inv_w,
                                     cfg.regret_huber_delta,
                                     num_mb_critic,
                                     rk.tv_ring.enabled()},
                                    rk.stream
                                );
                            }
                        }
                        V72LossTargets qt{};
                        qt.q_targets = pure_vhead_ro_step ? nullptr : rk.qt_mb;
                        qt.q_mask = pure_vhead_ro_step ? nullptr : rk.qm_mb;
                        qt.q_weight = (cfg.q_mse_weight <= 0.0F)
                            ? 0.0F
                            : ((cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_mb_w) : inv_mb_w) *
                               w_mult * eff_ro_w);
                        qt.q_huber_delta = cfg.q_huber_delta;
                        qt.q_rank4_soft_targets =
                            (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rk.qrk4_t_mb : nullptr;
                        qt.q_rank4_mask =
                            (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rk.qrk4_m_mb : nullptr;
                        qt.q_rank4_weight = cfg.dist_q_rank4
                            ? (cfg.q_rk4_weight * inv_mb_w * w_mult * eff_ro_w)
                            : 0.0F;
                        qt.q_rank4_opp_soft_targets = qboost4_active ? rk.qrk4_opp_t_mb : nullptr;
                        qt.q_rank4_opp_mask = qboost4_active ? rk.qrk4_opp_m_mb : nullptr;
                        qt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                        qt.q_pair_grad_in = use_fork_pair ? rk.q_pair_grad_mb : nullptr;
                        qt.regret_grad_in = (regret_active && fout_q.regret_logits != nullptr)
                            ? rk.regret_grad_mb
                            : nullptr;
                        qt.rank4_soft_targets = rk.rk4_soft + tu * b * 16U;
                        qt.rank4_weight =
                            std::max(cfg.rank4_weight, 1.0F) * inv_mb_w * w_mult * eff_ro_w;
                        qt.hlgauss_targets = rk.hlg + tu * b;
                        qt.hlgauss_mask = rk.hlg_mask + tu * b;
                        qt.hlgauss_weight = cfg.hlgauss_weight * inv_mb_w * w_mult * eff_ro_w;
                        if constexpr (requires { qt.q_lane_lambda_opt; }) {
                            qt.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                            qt.q_utility_mode = cfg.utility_mode;
                        }
                        v72_model_backward_and_loss(
                            rk.privq,
                            rk.ws_q,
                            fin_q,
                            qt,
                            rk.cl7,
                            rk.stream
                        );
                        idx += pair2 ? 2 : 1;
                    }
                }
                // G1-TV-CAD: run TV passes 1x/gen by default, or every critic mb when tv_every_mb
                if (run_tv_here) {
                    const bool pure_vhead_tv_step =
                        (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F && !qboost4_active);
                    for (int tp = 0; tp < cfg.tv_critic_passes; ++tp) {
                        ++rk.rng;
                        RlTvGatherArgs ga{};
                        ga.ring_tok_priv = rk.tv_ring.ring_tok_priv;
                        ga.ring_events = rk.tv_ring.ring_events;
                        ga.ring_event_lens = rk.tv_ring.ring_event_lens;
                        ga.ring_desc16 = rk.tv_ring.ring_desc16;
                        ga.ring_rank4_rel = rk.tv_ring.ring_rank4_rel;
                        ga.ring_hero_u = rk.tv_ring.ring_hero_u;
                        ga.ring_lambda = rk.tv_ring.ring_lambda;
                        ga.out_tok_priv = rk.tv_ring.mb_tok_priv;
                        ga.out_events = rk.tv_ring.mb_events;
                        ga.out_event_lens = rk.tv_ring.mb_event_lens;
                        ga.out_desc16 = rk.tv_ring.mb_desc16;
                        ga.out_offsets = rk.tv_ring.mb_offsets;
                        ga.out_lc = rk.tv_ring.mb_lc;
                        ga.out_rank4_hard = rk.tv_ring.mb_rank4_hard;
                        ga.out_q_tgt = rk.tv_ring.mb_q_tgt;
                        ga.out_q_mask = rk.tv_ring.mb_q_mask;
                        ga.out_q_rk4_soft = rk.tv_ring.mb_q_rk4_soft;
                        ga.out_q_rk4_opp_soft = qboost4_active ? rk.tv_qrk4_opp_mb : nullptr;
                        ga.out_lambda = rk.tv_ring.mb_lambda;
                        ga.batch_tv = rk.tv_ring.batch_tv;
                        ga.filled_verified = tv_rank_fills[static_cast<Sz>(r)];
                        ga.ring_cap = rk.tv_ring.cap;
                        ga.default_lambda = cfg.uma_lambda;
                        ga.rng_seed = cfg.seed;
                        ga.rng_step = rk.rng;
                        ga.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvGather, r, 0);
                        launch_v72_tv_gather_minibatch_v73(
                            ga,
                            rk.tv_ring.gather_v73_ext(false),
                            rk.stream
                        );
                        V72ForwardInput fin_tv{};
                        fin_tv.batch = rk.tv_ring.batch_tv;
                        fin_tv.total_cands = pure_vhead_tv_step ? 0 : rk.tv_ring.batch_tv;
                        fin_tv.tokens_bf16 = reinterpret_cast<const Bf16*>(rk.tv_ring.mb_tok_priv);
                        if (rk.tv_ring.mb_tok_ext != nullptr) {
                            fin_tv.tok_ext_bf16 =
                                reinterpret_cast<const Bf16*>(rk.tv_ring.mb_tok_ext);
                        }
                        if (!pure_vhead_tv_step && rk.tv_ring.mb_cand_feat16 != nullptr) {
                            fin_tv.cand_feat_bf16 =
                                reinterpret_cast<const Bf16*>(rk.tv_ring.mb_cand_feat16);
                        }
                        fin_tv.desc_i8 = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_desc16;
                        fin_tv.offsets = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_offsets;
                        fin_tv.legal_count = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_lc;
                        fin_tv.events_u32 = qcfg.enable_event_gru ? rk.tv_ring.mb_events : nullptr;
                        fin_tv.event_lens =
                            qcfg.enable_event_gru ? rk.tv_ring.mb_event_lens : nullptr;
                        fin_tv.event_seq_len = qcfg.enable_event_gru ? rk.tv_ring.max_events : 0;
                        fin_tv.event_stride = qcfg.enable_event_gru ? rk.tv_ring.max_events : 0;
                        fin_tv.q_payoff = payoff_vec;
                        if constexpr (requires { fin_tv.q_lane_lambda_opt; }) {
                            fin_tv.q_lane_lambda_opt =
                                cfg.multi_lambda ? rk.tv_ring.mb_lambda : nullptr;
                            fin_tv.q_utility_mode = cfg.utility_mode;
                        }
                        V72ForwardOutput fout_tv{};
                        v72_model_forward(rk.privq, rk.ws_q, fin_tv, fout_tv, true, rk.stream);

                        V72LossTargets qt_tv{};
                        qt_tv.q_targets = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_q_tgt;
                        qt_tv.q_mask = pure_vhead_tv_step ? nullptr : rk.tv_ring.mb_q_mask;
                        qt_tv.q_weight = (cfg.q_mse_weight <= 0.0F)
                            ? 0.0F
                            : ((cfg.dist_q_rank4 ? cfg.q_mse_weight : 1.0F) * tv_scale_w);
                        qt_tv.q_huber_delta = cfg.q_huber_delta;
                        qt_tv.q_rank4_soft_targets = (cfg.dist_q_rank4 && !pure_vhead_tv_step)
                            ? rk.tv_ring.mb_q_rk4_soft
                            : nullptr;
                        qt_tv.q_rank4_mask = (cfg.dist_q_rank4 && !pure_vhead_tv_step)
                            ? rk.tv_ring.mb_q_mask
                            : nullptr;
                        qt_tv.q_rank4_weight =
                            cfg.dist_q_rank4 ? (cfg.q_rk4_weight * tv_scale_w) : 0.0F;
                        qt_tv.q_rank4_opp_soft_targets =
                            qboost4_active ? rk.tv_qrk4_opp_mb : nullptr;
                        qt_tv.q_rank4_opp_mask = qboost4_active ? rk.tv_ring.mb_q_mask : nullptr;
                        qt_tv.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                        qt_tv.rank4_targets = rk.tv_ring.mb_rank4_hard;
                        qt_tv.rank4_weight = tv_rk4_base * tv_scale_w;
                        qt_tv.hlgauss_weight = 0.0F;
                        if constexpr (requires { qt_tv.q_lane_lambda_opt; }) {
                            qt_tv.q_lane_lambda_opt =
                                cfg.multi_lambda ? rk.tv_ring.mb_lambda : nullptr;
                            qt_tv.q_utility_mode = cfg.utility_mode;
                        }
                        v72_model_backward_and_loss(
                            rk.privq,
                            rk.ws_q,
                            fin_tv,
                            qt_tv,
                            rk.tv_ring.mb_loss7,
                            rk.stream
                        );
                    }
                }
            });
            ddp.allreduce_sum_f32(q_gbufs, q_numel, streams);
            ++q_step;
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                if (cfg.use_muon) {
                    V72OptConfig ocfg{};
                    ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
                    ocfg.lr_adamw = cur_critic_lr;
                    ocfg.muon_wd = (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
                    ocfg.adam_wd = cfg.critic_wd;
                    ocfg.max_grad_norm = cfg.max_grad_norm;
                    ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                    ocfg.l2_init_wd = cfg.critic_l2_init_wd;
                    ocfg.step_idx = q_step;
                    apply_muon_recipe_cfg_ddp(cfg, ocfg);
                    v72_model_optimizer_step(rk.privq, rk.opt_q_muon, rk.ws_q, ocfg, rk.stream);
                } else {
                    const bool use_q_l2i =
                        (cfg.critic_l2_init_wd > 0.0F && rk.privq.init_f32 != nullptr);
                    step_adam(
                        rk.privq,
                        rk.qm,
                        rk.qv,
                        rk.qgn,
                        rk.qnf,
                        rk.q_wd_mask,
                        use_q_l2i ? rk.privq.init_f32 : nullptr,
                        cur_critic_lr,
                        use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
                        cfg.max_grad_norm,
                        q_step,
                        rk.stream
                    );
                }
                if (qcfg.enable_s3_equiv) {
                    v72_project_s3_equiv(rk.privq, rk.stream);
                }
            });
        }
    }
    // Optional Asymmetric PrivQCritic Shuffled Replay Passes across all W GPUs
}

}  // namespace hydra3::v72::ddp
