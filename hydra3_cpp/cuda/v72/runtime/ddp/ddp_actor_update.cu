#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::run_actor_epochs(int gen) {
    for (int ep = 0; !critic_only && ep < cfg.ppo_epochs; ++ep) {
        const std::vector<int> actor_perm =
            build_tick_perm(gen, actor_mb_t, num_mb_actor, ep + 1, all_pack2);
        for (int t0 = 0; t0 < T; t0 += actor_mb_t) {
            const int t1 = std::min(T, t0 + actor_mb_t);
            const float inv_mb_w = inv_w / static_cast<float>((t1 - t0) * cur_accum_denom);
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                if (start_accum) {
                    rk.actor.zero_grad(rk.stream);
                }
                for (int idx = t0; idx < t1;) {
                    const int t = actor_perm[static_cast<Sz>(idx)];
                    const Sz tu = static_cast<Sz>(t);
                    const int tc = rk.tc_t[tu];
                    if (tc <= 0) {
                        ++idx;
                        continue;
                    }
                    const bool pair2 = rk.pack2_enabled && (idx + 1 < t1) &&
                        (actor_perm[static_cast<Sz>(idx + 1)] == t + 1) && (rk.tc_t[tu + 1U] > 0) &&
                        (tc + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
                    const int b_eff = pair2 ? (2 * B) : B;
                    const int tc_eff = pair2 ? (tc + rk.tc_t[tu + 1U]) : tc;
                    const float w_mult = pair2 ? 2.0F : 1.0F;
                    const std::int8_t* desc_ptr = rk.desc_c + tu * cc * 16U;
                    const U32* off_ptr = rk.offs + tu * b;
                    const float* old_ptr = rk.old_lp + tu * cc;
                    const float* ema_ptr = rk.ema_lp + tu * cc;
                    const float* bc_ptr = want_bc_fwd ? (rk.bc_lp + tu * cc) : nullptr;
                    const float* dr_src = (eff_regret_dr_blend >= 0.999F)
                        ? rk.regret_priv
                        : ((eff_regret_dr_blend > 0.0F && rk.dr_blend_buf != nullptr)
                               ? rk.dr_blend_buf
                               : rk.qp);
                    const float* qp_ptr = dr_src + tu * cc;
                    const std::uint16_t* cf_ptr = acfg.is_v73_wire()
                        ? (rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols))
                        : nullptr;
                    if (pair2) {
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
                             rk.old_lp + tu * cc,
                             rk.old_lp + (tu + 1U) * cc,
                             rk.pack_old_lp,
                             rk.ema_lp + tu * cc,
                             rk.ema_lp + (tu + 1U) * cc,
                             rk.pack_ema_lp,
                             want_bc_fwd ? (rk.bc_lp + tu * cc) : nullptr,
                             want_bc_fwd ? (rk.bc_lp + (tu + 1U) * cc) : nullptr,
                             want_bc_fwd ? rk.pack_bc_lp : nullptr,
                             dr_src + tu * cc,
                             dr_src + (tu + 1U) * cc,
                             rk.pack_qp},
                            rk.stream
                        );
                        if (acfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat,
                                   rk.cand_feat_c + tu * cc * kCfCols,
                                   static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack acf0");
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                   rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                                   static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack acf1");
                            cf_ptr = rk.pack_cand_feat;
                        }
                        desc_ptr = rk.pack_desc;
                        off_ptr = rk.pack_offsets;
                        old_ptr = rk.pack_old_lp;
                        ema_ptr = rk.pack_ema_lp;
                        bc_ptr = want_bc_fwd ? rk.pack_bc_lp : nullptr;
                        qp_ptr = rk.pack_qp;
                    }
                    const int max_ev =
                        pair2 ? std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]) : rk.ev_t[tu];
                    V72ForwardInput fin_a{};
                    fin_a.batch = b_eff;
                    fin_a.total_cands = tc_eff;
                    fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
                    );
                    if (acfg.is_v73_wire()) {
                        fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(cf_ptr);
                    }
                    fin_a.desc_i8 = desc_ptr;
                    fin_a.offsets = off_ptr;
                    fin_a.legal_count = rk.lc + tu * b;
                    fin_a.events_u32 = (acfg.enable_event_gru && max_ev > 0)
                        ? (rk.ev_u32 + tu * b * ev_s)
                        : nullptr;
                    fin_a.event_lens =
                        (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
                    fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
                    fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
                    fin_a.cd1_row_sums_4 = rk.b1r + tu * b * 4U;
                    fin_a.cd1_col_sums_37 = rk.b1k + tu * b * 37U;
                    fin_a.skip_value_head = eff_skip_actor_vh;
                    fin_a.skip_q_pub_head = !(eff_qpub_w > 0.0F);
                    V72ForwardOutput fout_a{};
                    v72_model_forward(rk.actor, rk.ws_a, fin_a, fout_a, true, rk.stream);
                    // P1-20: normalize league PG & KL by max(n_hero, 1) matching B1/B2 & TPU rl_loss.py
                    // (preserves bit-exact self-play inv_mb_w / B when !has_league).
                    const float ds = has_league
                        ? ((inv_mb_w * w_mult) /
                           static_cast<float>(std::max<U32>(
                               1U,
                               rk.h_hero_cnt_t[tu] + (pair2 ? rk.h_hero_cnt_t[tu + 1U] : 0U)
                           )))
                        : (inv_mb_w / static_cast<float>(B));
                    const std::uint8_t* hmask_ptr = has_league ? (rk.hero_mask + tu * b) : nullptr;
                    AllActionsQPrivConfig qpcfg{};
                    qpcfg.batch = b_eff;
                    qpcfg.alpha_q = alpha_q;
                    qpcfg.adv_clip = cfg.adv_clip;
                    qpcfg.clip_lo = cur_clip_lo;
                    qpcfg.clip_hi = cur_clip_hi;
                    qpcfg.dual_clip = cfg.dual_clip;
                    qpcfg.loss_scale = ds;
                    qpcfg.dr_control_variate = cfg.dr_control_variate;
                    qpcfg.live_vpi = cfg.live_vpi && (alpha_q > 0.0F || cfg.use_q_boost);
                    qpcfg.kuba_baseline = cfg.kuba_baseline;
                    qpcfg.adaptive_cstar = cfg.adaptive_dr_cstar && (alpha_q > 0.0F);
                    qpcfg.is_on_policy_ep0 = (ep == 0 && t0 == 0);
                    qpcfg.adv_scale =
                        (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
                    qpcfg.dr_p_gate_p0 = cfg.dr_p_gate_p0;
                    qpcfg.use_hbspo = cfg.use_hbspo;
                    qpcfg.hbspo_eps_mult = cfg.hbspo_eps_mult;
                    qpcfg.hbspo_r_max = cfg.hbspo_r_max;
                    for (int k = 0; k < 4; ++k) {
                        qpcfg.cstar_cat[k] = std::min(alpha_q, cstar_cat[k]);
                    }
                    launch_v72_all_actions_qpriv_loss(
                        qpcfg,
                        {fin_a.offsets,
                         fin_a.legal_count,
                         rk.ch + tu * b,
                         fout_a.action_logits,
                         old_ptr,
                         qp_ptr,
                         rk.adv + tu * b,
                         rk.dl_ext,
                         rk.rll2,
                         rk.ppod6,
                         hmask_ptr,
                         rk.cw + tu * b,
                         nullptr},
                        rk.stream
                    );
                    RlRegV72Config rc{};
                    rc.batch = b_eff;
                    rc.kl_ema_beta = eff_kl_ema;
                    rc.kl_ema_forward = cfg.kl_ema_forward;
                    rc.kl_bc_beta = eff_kl_bc;
                    rc.kl_old_beta = cfg.kl_old_beta;
                    rc.kl_unif_beta = cur_kl_unif;
                    rc.ent_alpha0 *= cur_ent_scale;
                    rc.ent_alpha1 *= cur_ent_scale;
                    rc.ent_alpha2 *= cur_ent_scale;
                    rc.ent_alpha3 *= cur_ent_scale;
                    for (int k = 0; k < 4; ++k) {
                        rc.kl_unif_fwd_w[k] = cfg.kl_unif_fwd_w[k] * cur_kl_unif_fwd_scale;
                    }
                    rc.kl_riichi_dama_beta = cfg.kl_riichi_dama_beta;
                    rc.p_dama_target = cfg.p_dama_target;
                    rc.kl_riichi_dama_one_sided = cfg.kl_riichi_dama_one_sided;
                    rc.loss_scale = ds;
                    launch_v72_rl_reg_loss_bwd(
                        rc,
                        {fin_a.offsets,
                         fin_a.legal_count,
                         rk.cw + tu * b,
                         fout_a.action_logits,
                         old_ptr,
                         ema_ptr,
                         bc_ptr,
                         rk.dl_ext,
                         rk.reg6,
                         hmask_ptr,
                         fin_a.desc_i8,
                         fin_a.tokens_bf16},
                        rk.stream
                    );
                    const bool actor_step_fork =
                        rk.fork_ran && (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
                    if (!cfg.dr_control_variate && cfg.fork_apply_dr_contrast && actor_step_fork &&
                        alpha_q > 0.0F) {
                        const float rho_fork =
                            static_cast<float>(num_forks) / static_cast<float>(std::max(1, B * T));
                        launch_v72_sparse_contrast_bwd(
                            {num_forks,
                             0,
                             1.0F / std::max(rho_fork, 1.0e-4F),
                             alpha_q * ds,
                             10.0F,
                             t,
                             pair2 ? (t + 1) : -1,
                             B},
                            {fin_a.offsets,
                             fin_a.legal_count,
                             fout_a.action_logits,
                             rk.fork_valid,
                             rk.fork_alt_idx,
                             rk.fork_alt_qprob,
                             rk.fork_g_a,
                             rk.fork_g_b,
                             rk.fork_c_a,
                             rk.fork_c_b,
                             rk.dl_ext,
                             rk.fork_src_lane,
                             rk.fork_src_t},
                            rk.stream
                        );
                    }
                    if (has_league) {
                        ck(launch_v72_ddp_mask_nonhero_dlogits(
                               {fin_a.offsets,
                                fin_a.legal_count,
                                rk.hero_mask + tu * b,
                                rk.dl_ext,
                                b_eff},
                               rk.stream
                           ),
                           "ddp mask nonhero");
                    }
                    if (use_cand_target) {
                        ck(cudaMemsetAsync(
                               rk.cand_target_mb,
                               0,
                               static_cast<Sz>(tc_eff) * static_cast<Sz>(kV73CandTargetDim) *
                                   sizeof(float),
                               rk.stream
                           ),
                           "ddp zct");
                        ck(cudaMemsetAsync(
                               rk.cand_target_mask_mb,
                               0,
                               static_cast<Sz>(tc_eff) * sizeof(float),
                               rk.stream
                           ),
                           "ddp zctm");
                        ck(launch_v72_ddp_scatter_cand_target(
                               {fin_a.offsets,
                                fin_a.legal_count,
                                rk.ch + tu * b,
                                rk.hlg + tu * b,
                                rk.hlg_mask + tu * b,
                                hmask_ptr,
                                rk.cand_target_mb,
                                rk.cand_target_mask_mb,
                                b_eff},
                               rk.stream
                           ),
                           "ddp scatter cand_target");
                    }
                    V72LossTargets tgt{};
                    tgt.external_d_logits_f32 = rk.dl_ext;
                    if (eff_qpub_w > 0.0F && fout_a.actor_q_pub_rank4_logits != nullptr &&
                        rk.priv_q_rk4_bf16 != nullptr && rk.d_q_pub_mb != nullptr) {
                        const Bf16* qpub_priv_ptr = rk.priv_q_rk4_bf16 + tu * cc * 4U;
                        if (pair2 && rk.pack_priv_q_rk4_bf16 != nullptr) {
                            const Sz tc0_u = static_cast<Sz>(tc);
                            const Sz tc1_u = static_cast<Sz>(rk.tc_t[tu + 1U]);
                            ck(cudaMemcpyAsync(
                                   rk.pack_priv_q_rk4_bf16,
                                   rk.priv_q_rk4_bf16 + tu * cc * 4U,
                                   tc0_u * 4U * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack qpub0");
                            ck(cudaMemcpyAsync(
                                   rk.pack_priv_q_rk4_bf16 + tc0_u * 4U,
                                   rk.priv_q_rk4_bf16 + (tu + 1U) * cc * 4U,
                                   tc1_u * 4U * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp pack qpub1");
                            qpub_priv_ptr = rk.pack_priv_q_rk4_bf16;
                        }
                        launch_v72_q_pub_rank4_distill_bwd(
                            {fin_a.offsets,
                             fin_a.legal_count,
                             hmask_ptr,
                             old_ptr,
                             fout_a.actor_q_pub_rank4_logits,
                             qpub_priv_ptr,
                             rk.d_q_pub_mb,
                             nullptr,
                             b_eff,
                             eff_qpub_w,
                             cfg.actor_qpub_p0,
                             ds},
                            rk.stream
                        );
                        tgt.d_actor_q_pub_rank4_logits = rk.d_q_pub_mb;
                    }
                    if (!eff_skip_actor_vh) {
                        if (eff_vh_priv_beta > 0.0F && rk.priv_v_rk4_bf16 != nullptr &&
                            rk.actor_rk4_blend_mb != nullptr) {
                            launch_v72_blend_actor_vh_rank4(
                                {rk.rk4_soft + tu * b * 16U,
                                 rk.priv_v_rk4_bf16 + tu * b * 16U,
                                 hmask_ptr,
                                 rk.actor_rk4_blend_mb,
                                 b_eff,
                                 eff_vh_priv_beta},
                                rk.stream
                            );
                            tgt.rank4_soft_targets = rk.actor_rk4_blend_mb;
                        } else {
                            tgt.rank4_soft_targets = rk.rk4_soft + tu * b * 16U;
                        }
                        tgt.rank4_weight = eff_actor_rk4_w * inv_mb_w * w_mult;
                        tgt.hlgauss_targets = rk.hlg + tu * b;
                        tgt.hlgauss_mask = rk.hlg_mask + tu * b;
                        tgt.hlgauss_weight = eff_actor_hlg_w * inv_mb_w * w_mult;
                        if (eff_vh_hlg_beta > 0.0F && rk.priv_v_hlg_bf16 != nullptr) {
                            tgt.hlgauss_soft_blend_bf16 =
                                rk.priv_v_hlg_bf16 + tu * b * static_cast<Sz>(acfg.hl_gauss_bins);
                            tgt.hlgauss_soft_blend_beta = eff_vh_hlg_beta;
                        }
                    }
                    tgt.b1_target_counts = rk.b1c + tu * b * 148U;
                    tgt.b1_weight = cfg.b1_weight * inv_mb_w * w_mult;
                    tgt.b2_wait_targets = rk.b2w + tu * b * 102U;
                    tgt.b2_wait_weight = cfg.b2_weight * inv_mb_w * w_mult;
                    tgt.b2_danger_targets = rk.b2d + tu * b * 102U;
                    tgt.b2_danger_weight = cfg.b2_weight * inv_mb_w * w_mult;
                    tgt.b2_pos_weight = cfg.b2_pos_weight;
                    if (use_cand_target) {
                        tgt.cand_target_targets = rk.cand_target_mb;
                        tgt.cand_target_mask = rk.cand_target_mask_mb;
                        tgt.cand_target_weight = cfg.cand_target_weight * inv_mb_w * w_mult;
                        tgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
                    }
                    if (use_reading_target && cur_reading_target_w > 0.0F) {
                        tgt.read_opp_targets =
                            rk.reading_opp + tu * b * 3U * static_cast<Sz>(kV73ReadingOppDim);
                        tgt.read_tile_targets =
                            rk.reading_tile + tu * b * 34U * static_cast<Sz>(kV73ReadingTileDim);
                        tgt.read_target_weight = cur_reading_target_w * inv_mb_w * w_mult;
                    }
                    v72_model_backward_and_loss(rk.actor, rk.ws_a, fin_a, tgt, rk.al7, rk.stream);
                    idx += pair2 ? 2 : 1;
                }
            });
            if (ep == 0 && t0 == 0) {
                auto& r0 = *ranks[0];
                ck(cudaSetDevice(r0.dev), "ep0 dev");
                if (all_gh200) {
                    ck(cudaMemcpyAsync(
                           r0.gh_ep0_pin,
                           r0.reg6,
                           24U,
                           cudaMemcpyDeviceToHost,
                           r0.stream
                       ),
                       "ddp gh ep0");
                    ck(cudaEventRecord(r0.gh_ep0_ev, r0.stream), "ddp gh ep0 rec");
                    gh200_ep0_pending = true;
                } else {
                    ck(cudaMemcpyAsync(r0.h_m16, r0.reg6, 24U, cudaMemcpyDeviceToHost, r0.stream),
                       "ep0");
                    ck(cudaStreamSynchronize(r0.stream), "ep0 sync");
                    gen_ep0_kl = r0.h_m16[3] / std::max(1.0F, r0.h_m16[4]);
                    summary.max_ep0_init_kl =
                        std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
                }
            }
            if (do_opt_step) {
                ddp.allreduce_sum_f32(a_gbufs, a_numel, streams);
                ++a_step;
                run_ranks(devs, test_same_gpu, [&](int r) {
                    auto& rk = *ranks[static_cast<Sz>(r)];
                    if (use_actor_gpa && rk.actor_gpa_tmp_f32 != nullptr) {
                        ck(cudaMemcpyAsync(
                               rk.actor_gpa_tmp_f32,
                               rk.actor.master_f32,
                               a_numel * sizeof(float),
                               cudaMemcpyDeviceToDevice,
                               rk.stream
                           ),
                           "ddp gpa snap y_old");
                    }
                    if (cfg.use_muon) {
                        V72OptConfig ocfg{};
                        ocfg.lr_muon = cur_actor_lr * cfg.muon_lr_ratio;
                        ocfg.lr_adamw = cur_actor_lr;
                        ocfg.muon_wd = use_actor_gpa ? 0.0F : cfg.muon_wd;
                        ocfg.adam_wd = use_actor_gpa ? 0.0F : cfg.adam_wd;
                        ocfg.max_grad_norm = cfg.max_grad_norm;
                        ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                        ocfg.l2_init_wd = use_actor_gpa ? 0.0F : cfg.actor_l2_init_wd;
                        ocfg.skip_simbav2_proj = use_actor_gpa;
                        ocfg.step_idx = a_step;
                        apply_muon_recipe_cfg_ddp(cfg, ocfg);
                        v72_model_optimizer_step(rk.actor, rk.opt_a_muon, rk.ws_a, ocfg, rk.stream);
                        if (use_actor_gpa) {
                            const bool use_muon_l2i =
                                (cfg.actor_l2_init_wd > 0.0F && rk.actor.init_f32 != nullptr);
                            const bool use_muon_bc_anc =
                                (!use_muon_l2i && need_bc_anchor_wd &&
                                 rk.actor_bc.master_f32 != nullptr);
                            const float* gpa_anc = use_muon_l2i
                                ? rk.actor.init_f32
                                : (use_muon_bc_anc ? rk.actor_bc.master_f32 : nullptr);
                            const float gpa_l2i_wd = use_muon_l2i
                                ? cfg.actor_l2_init_wd
                                : (use_muon_bc_anc ? cfg.actor_anchor_wd : 0.0F);
                            apply_ddp_smooth_gpa_step(
                                rk.actor,
                                rk.actor_gpa_z_f32,
                                rk.actor_gpa_tmp_f32,
                                gpa_anc,
                                rk.opt_a_muon.nonfinite_dev,
                                nullptr,
                                cfg,
                                cur_actor_lr,
                                cfg.adam_wd,
                                gpa_l2i_wd,
                                cur_v73_lr_mult,
                                rk.stream
                            );
                        }
                    } else {
                        const bool use_a_l2i =
                            (!need_bc_anchor_wd && cfg.actor_l2_init_wd > 0.0F &&
                             rk.actor.init_f32 != nullptr);
                        const float eff_actor_wd = need_bc_anchor_wd
                            ? cfg.actor_anchor_wd
                            : (use_a_l2i ? cfg.actor_l2_init_wd : cfg.adam_wd);
                        const float* eff_actor_anc = need_bc_anchor_wd
                            ? rk.actor_bc.master_f32
                            : (use_a_l2i ? rk.actor.init_f32 : nullptr);
                        step_adam(
                            rk.actor,
                            rk.am,
                            rk.av,
                            rk.agn,
                            rk.anf,
                            rk.a_wd_mask,
                            use_actor_gpa ? nullptr : eff_actor_anc,
                            cur_actor_lr,
                            use_actor_gpa ? 0.0F : eff_actor_wd,
                            cfg.max_grad_norm,
                            a_step,
                            rk.stream,
                            use_actor_gpa
                        );
                        if (use_actor_gpa) {
                            const float gpa_adam_wd = need_bc_anchor_wd ? 0.0F : cfg.adam_wd;
                            const float gpa_l2i_wd = need_bc_anchor_wd
                                ? cfg.actor_anchor_wd
                                : (use_a_l2i ? cfg.actor_l2_init_wd : 0.0F);
                            apply_ddp_smooth_gpa_step(
                                rk.actor,
                                rk.actor_gpa_z_f32,
                                rk.actor_gpa_tmp_f32,
                                eff_actor_anc,
                                rk.anf,
                                rk.a_wd_mask,
                                cfg,
                                cur_actor_lr,
                                gpa_adam_wd,
                                gpa_l2i_wd,
                                cur_v73_lr_mult,
                                rk.stream
                            );
                        }
                    }
                    if (!use_actor_gpa && acfg.enable_s3_equiv) {
                        v72_project_s3_equiv(rk.actor, rk.stream);
                    }
                });
            }
        }
    }
}

}  // namespace hydra3::v72::ddp
