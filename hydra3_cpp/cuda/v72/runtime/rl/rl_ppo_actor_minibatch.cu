#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::actor_minibatch(
    int ep,
    int t0,
    int t1,
    const std::vector<int>& actor_perm,
    float inv_mb
) {
    for (int idx = t0; idx < t1;) {
        const int t = actor_perm[static_cast<Sz>(idx)];
        const Sz tu = static_cast<Sz>(t);
        const Sz bu = static_cast<Sz>(B);
        const Sz ccu = static_cast<Sz>(rb.cap_cands);
        const int tc = tc_per_t[tu];
        if (tc <= 0) {
            ++idx;
            continue;
        }
        const bool pair2 = pack2_enabled && (idx + 1 < t1) &&
            (actor_perm[static_cast<Sz>(idx + 1)] == t + 1) && (tc_per_t[tu + 1U] > 0) &&
            !run_sd_gen && (tc + tc_per_t[tu + 1U] <= 2 * cap_cands);

        const int b_eff = pair2 ? (2 * B) : B;
        const int tc_eff = pair2 ? (tc + tc_per_t[tu + 1U]) : tc;
        const float w_mult = pair2 ? 2.0F : 1.0F;
        const std::int8_t* desc_ptr = rb.desc_compact + tu * ccu * 16U;
        const U32* off_ptr = rb.offsets + tu * bu;
        const float* old_ptr = rb.old_logp + tu * ccu;
        const float* ema_ptr = rb.ema_logp + tu * ccu;
        const float* bc_ptr = want_bc_fwd ? (rb.bc_logp + tu * ccu) : nullptr;
        const float* dr_src = (eff_regret_dr_blend >= 0.999F)
            ? rb.regret_priv
            : ((eff_regret_dr_blend > 0.0F && rb.dr_blend_buf != nullptr) ? rb.dr_blend_buf
                                                                          : rb.q_priv);
        const float* qp_ptr = dr_src + tu * ccu;
        const std::uint16_t* cf_ptr = acfg.is_v73_wire()
            ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
            : nullptr;

        if (pair2) {
            const U32 u_tc0 = static_cast<U32>(tc);
            const U32 u_tc1 = static_cast<U32>(tc_per_t[tu + 1U]);
            pack_pair_offsets(
                B,
                u_tc0,
                rb.offsets + tu * bu,
                rb.offsets + (tu + 1U) * bu,
                rb.pack_offsets
            );
            pack_pair_cands(
                u_tc0,
                u_tc1,
                rb.desc_compact + tu * ccu * 16U,
                rb.desc_compact + (tu + 1U) * ccu * 16U,
                rb.pack_desc,
                rb.old_logp + tu * ccu,
                rb.old_logp + (tu + 1U) * ccu,
                rb.pack_old_logp,
                rb.ema_logp + tu * ccu,
                rb.ema_logp + (tu + 1U) * ccu,
                rb.pack_ema_logp,
                want_bc_fwd ? (rb.bc_logp + tu * ccu) : nullptr,
                want_bc_fwd ? (rb.bc_logp + (tu + 1U) * ccu) : nullptr,
                want_bc_fwd ? rb.pack_bc_logp : nullptr,
                dr_src + tu * ccu,
                dr_src + (tu + 1U) * ccu,
                rb.pack_q_priv
            );
            if (acfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                ck(cudaMemcpyAsync(
                       rb.pack_cand_feat,
                       rb.cand_feat_c + tu * ccu * kCfCols,
                       static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack acf0");
                ck(cudaMemcpyAsync(
                       rb.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                       rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                       static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack acf1");
                cf_ptr = rb.pack_cand_feat;
            }
            desc_ptr = rb.pack_desc;
            off_ptr = rb.pack_offsets;
            old_ptr = rb.pack_old_logp;
            ema_ptr = rb.pack_ema_logp;
            bc_ptr = want_bc_fwd ? rb.pack_bc_logp : nullptr;
            qp_ptr = rb.pack_q_priv;
        }

        V72ForwardInput fin_a{};
        fin_a.batch = b_eff;
        fin_a.total_cands = tc_eff;
        fin_a.tokens_bf16 = reinterpret_cast<const Bf16*>(
            rb.tok_pub + tu * bu * static_cast<Sz>(kV72PublicWireFloats)
        );
        if (acfg.is_v73_wire()) {
            fin_a.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_a.cand_feat_bf16 = reinterpret_cast<const Bf16*>(cf_ptr);
        }
        fin_a.desc_i8 = desc_ptr;
        fin_a.offsets = off_ptr;
        fin_a.legal_count = rb.lc + tu * bu;
        const int max_ev = pair2 ? std::max(ev_per_t[tu], ev_per_t[tu + 1U]) : ev_per_t[tu];
        fin_a.events_u32 =
            (acfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
        fin_a.event_lens =
            (acfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
        fin_a.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
        fin_a.event_stride = acfg.enable_event_gru ? ev_stride : 0;
        fin_a.cd1_row_sums_4 = rb.b1_rows + tu * bu * 4U;
        fin_a.cd1_col_sums_37 = rb.b1_cols + tu * bu * 37U;
        fin_a.skip_value_head = eff_skip_actor_vh;
        fin_a.skip_q_pub_head = !(eff_qpub_w > 0.0F);

        V72ForwardOutput fout_a{};
        v72_model_forward(actor, ws_actor, fin_a, fout_a, true, stream);

        // P1-20: normalize league PG & KL by max(n_hero, 1) matching B1/B2 & TPU rl_loss.py
        // (preserves bit-exact self-play inv_mb / B when !has_league).
        const float dec_scale = has_league
            ? ((inv_mb * w_mult) /
               static_cast<float>(
                   std::max<U32>(1U, rb.h_hero_cnt_t[tu] + (pair2 ? rb.h_hero_cnt_t[tu + 1U] : 0U))
               ))
            : (inv_mb / static_cast<float>(B));
        const std::uint8_t* hmask_ptr = has_league ? (rb.hero_mask + tu * bu) : nullptr;
        AllActionsQPrivConfig qpcfg{};
        qpcfg.batch = b_eff;
        qpcfg.alpha_q = alpha_q;
        qpcfg.adv_clip = cfg.adv_clip;
        qpcfg.clip_lo = cur_clip_lo;
        qpcfg.clip_hi = cur_clip_hi;
        qpcfg.dual_clip = cfg.dual_clip;
        qpcfg.loss_scale = dec_scale;
        qpcfg.dr_control_variate = cfg.dr_control_variate;
        qpcfg.live_vpi = cfg.live_vpi && (alpha_q > 0.0F || cfg.use_q_boost);
        qpcfg.kuba_baseline = cfg.kuba_baseline;
        qpcfg.adaptive_cstar = cfg.adaptive_dr_cstar && (alpha_q > 0.0F);
        qpcfg.is_on_policy_ep0 = (ep == 0 && t0 == 0);
        qpcfg.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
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
             rb.chosen_idx + tu * bu,
             fout_a.action_logits,
             old_ptr,
             qp_ptr,
             rb.adv + tu * bu,
             rb.d_logits_ext,
             rb.rl_loss2,
             rb.ppo_diag6,
             hmask_ptr,
             rb.cat_win + tu * bu,
             nullptr},
            stream
        );

        RlRegV72Config rcfg{};
        rcfg.batch = b_eff;
        rcfg.kl_ema_beta = eff_kl_ema;
        rcfg.kl_ema_forward = cfg.kl_ema_forward;
        rcfg.kl_bc_beta = eff_kl_bc;
        rcfg.kl_old_beta = cfg.kl_old_beta;
        rcfg.kl_unif_beta = cur_kl_unif;
        rcfg.ent_alpha0 *= cur_ent_scale;
        rcfg.ent_alpha1 *= cur_ent_scale;
        rcfg.ent_alpha2 *= cur_ent_scale;
        rcfg.ent_alpha3 *= cur_ent_scale;
        for (int k = 0; k < 4; ++k) {
            rcfg.kl_unif_fwd_w[k] = cfg.kl_unif_fwd_w[k] * cur_kl_unif_fwd_scale;
        }
        rcfg.kl_riichi_dama_beta = cfg.kl_riichi_dama_beta;
        rcfg.p_dama_target = cfg.p_dama_target;
        rcfg.kl_riichi_dama_one_sided = cfg.kl_riichi_dama_one_sided;
        rcfg.loss_scale = dec_scale;
        launch_v72_rl_reg_loss_bwd(
            rcfg,
            {fin_a.offsets,
             fin_a.legal_count,
             rb.cat_win + tu * bu,
             fout_a.action_logits,
             old_ptr,
             ema_ptr,
             bc_ptr,
             rb.d_logits_ext,
             rb.reg_metrics6,
             hmask_ptr,
             fin_a.desc_i8,
             fin_a.tokens_bf16},
            stream
        );

        // Optional Theorem F2 Doubly-Robust 1-Alt Sparse Counterfactual Contrast
        // (Skipped when dr_control_variate is enabled so factual residual isn't double-corrected.)
        const bool actor_step_fork =
            fork_ran_this_gen && (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
        if (!cfg.dr_control_variate && cfg.fork_apply_dr_contrast && actor_step_fork &&
            alpha_q > 0.0F) {
            const float rho_fork =
                static_cast<float>(num_forks) / static_cast<float>(std::max(1, B * T));
            launch_v72_sparse_contrast_bwd(
                {num_forks,
                 0,
                 1.0F / std::max(rho_fork, 1.0e-4F),
                 alpha_q * dec_scale,
                 10.0F,
                 t,
                 pair2 ? (t + 1) : -1,
                 B},
                {fin_a.offsets,
                 fin_a.legal_count,
                 fout_a.action_logits,
                 rb.fork_valid,
                 rb.fork_alt_idx,
                 rb.fork_alt_qprob,
                 rb.fork_g_a,
                 rb.fork_g_b,
                 rb.fork_c_a,
                 rb.fork_c_b,
                 rb.d_logits_ext,
                 rb.fork_src_lane,
                 rb.fork_src_t},
                stream
            );
        }

        // Stage-2B Unbiased Public-Entropy Selection + Privileged Reverse-KL
        // (Exact optimum = belief-pooled p_* without strategy fusion!)
        if (!pair2 && run_sd_gen) {
            ck(cudaMemsetAsync(rb.voi_stats3, 0, 3U * sizeof(float), stream), "z ent");
            launch_v72_public_entropy_stats(
                B,
                {fin_a.offsets,
                 fin_a.legal_count,
                 has_league ? (rb.hero_mask + tu * bu) : nullptr,
                 rb.old_logp + tu * ccu,
                 rb.voi_tmp,
                 rb.voi_stats3},
                stream
            );
            launch_v72_stage2b_revkl_bwd(
                {B,
                 sd_z_cut,
                 1.0F / std::max(cfg.search_distill_tau, 1.0e-4F),
                 cfg.search_distill_weight * dec_scale,
                 sd_stride},
                {fin_a.offsets,
                 fin_a.legal_count,
                 has_league ? (rb.hero_mask + tu * bu) : nullptr,
                 fout_a.action_logits,
                 rb.old_logp + tu * ccu,
                 rb.q_priv + tu * ccu,
                 rb.voi_tmp,
                 rb.voi_stats3,
                 rb.d_logits_ext,
                 (ep == 0) ? rb.sd_count : nullptr},
                stream
            );
        }

        // Phase-4 Heterogeneous League: mask non-hero opponent turns out of actor PG
        if (has_league) {
            launch_v72_rl_mask_nonhero_dlogits(
                {fin_a.offsets, fin_a.legal_count, rb.hero_mask + tu * bu, rb.d_logits_ext, b_eff},
                stream
            );
            ck(cudaGetLastError(), "rl mask nonhero");
        }

        if (use_cand_target) {
            ck(cudaMemsetAsync(
                   rb.cand_target_mb,
                   0,
                   static_cast<Sz>(tc_eff) * static_cast<Sz>(kV73CandTargetDim) * sizeof(float),
                   stream
               ),
               "rl zct");
            ck(cudaMemsetAsync(
                   rb.cand_target_mask_mb,
                   0,
                   static_cast<Sz>(tc_eff) * sizeof(float),
                   stream
               ),
               "rl zctm");
            launch_v72_rl_scatter_cand_target(
                {fin_a.offsets,
                 fin_a.legal_count,
                 rb.chosen_idx + tu * bu,
                 rb.hlgauss_tgt + tu * bu,
                 rb.hlgauss_mask + tu * bu,
                 hmask_ptr,
                 rb.cand_target_mb,
                 rb.cand_target_mask_mb,
                 b_eff},
                stream
            );
            ck(cudaGetLastError(), "rl scatter cand_target");
        }

        V72LossTargets tgt{};
        tgt.external_d_logits_f32 = rb.d_logits_ext;
        if (eff_qpub_w > 0.0F && fout_a.actor_q_pub_rank4_logits != nullptr &&
            rb.priv_q_rk4_bf16 != nullptr && rb.d_q_pub_mb != nullptr) {
            const Bf16* qpub_priv_ptr = rb.priv_q_rk4_bf16 + tu * ccu * 4U;
            if (pair2 && rb.pack_priv_q_rk4_bf16 != nullptr) {
                const Sz tc0_u = static_cast<Sz>(tc);
                const Sz tc1_u = static_cast<Sz>(tc_per_t[tu + 1U]);
                ck(cudaMemcpyAsync(
                       rb.pack_priv_q_rk4_bf16,
                       rb.priv_q_rk4_bf16 + tu * ccu * 4U,
                       tc0_u * 4U * sizeof(Bf16),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack qpub0");
                ck(cudaMemcpyAsync(
                       rb.pack_priv_q_rk4_bf16 + tc0_u * 4U,
                       rb.priv_q_rk4_bf16 + (tu + 1U) * ccu * 4U,
                       tc1_u * 4U * sizeof(Bf16),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack qpub1");
                qpub_priv_ptr = rb.pack_priv_q_rk4_bf16;
            }
            launch_v72_q_pub_rank4_distill_bwd(
                {fin_a.offsets,
                 fin_a.legal_count,
                 hmask_ptr,
                 old_ptr,
                 fout_a.actor_q_pub_rank4_logits,
                 qpub_priv_ptr,
                 rb.d_q_pub_mb,
                 nullptr,
                 b_eff,
                 eff_qpub_w,
                 cfg.actor_qpub_p0,
                 dec_scale},
                stream
            );
            tgt.d_actor_q_pub_rank4_logits = rb.d_q_pub_mb;
        }
        if (!eff_skip_actor_vh) {
            if (eff_vh_priv_beta > 0.0F && rb.priv_v_rk4_bf16 != nullptr &&
                rb.actor_rk4_blend_mb != nullptr) {
                launch_v72_blend_actor_vh_rank4(
                    {rb.rank4_soft_tgt + tu * bu * 16U,
                     rb.priv_v_rk4_bf16 + tu * bu * 16U,
                     hmask_ptr,
                     rb.actor_rk4_blend_mb,
                     b_eff,
                     eff_vh_priv_beta},
                    stream
                );
                tgt.rank4_soft_targets = rb.actor_rk4_blend_mb;
            } else {
                tgt.rank4_soft_targets = rb.rank4_soft_tgt + tu * bu * 16U;
            }
            tgt.rank4_weight = eff_actor_rk4_w * inv_mb * w_mult;
            tgt.hlgauss_targets = rb.hlgauss_tgt + tu * bu;
            tgt.hlgauss_mask = rb.hlgauss_mask + tu * bu;
            tgt.hlgauss_weight = eff_actor_hlg_w * inv_mb * w_mult;
            if (eff_vh_hlg_beta > 0.0F && rb.priv_v_hlg_bf16 != nullptr) {
                tgt.hlgauss_soft_blend_bf16 =
                    rb.priv_v_hlg_bf16 + tu * bu * static_cast<Sz>(acfg.hl_gauss_bins);
                tgt.hlgauss_soft_blend_beta = eff_vh_hlg_beta;
            }
        }
        tgt.b1_target_counts = rb.b1_counts + tu * bu * 148U;
        tgt.b1_weight = cfg.b1_weight * inv_mb * w_mult;
        tgt.b2_wait_targets = rb.b2_wait + tu * bu * 102U;
        tgt.b2_wait_weight = cfg.b2_weight * inv_mb * w_mult;
        tgt.b2_danger_targets = rb.b2_danger + tu * bu * 102U;
        tgt.b2_danger_weight = cfg.b2_weight * inv_mb * w_mult;
        tgt.b2_pos_weight = cfg.b2_pos_weight;
        if (use_cand_target) {
            tgt.cand_target_targets = rb.cand_target_mb;
            tgt.cand_target_mask = rb.cand_target_mask_mb;
            tgt.cand_target_weight = cfg.cand_target_weight * inv_mb * w_mult;
            tgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
        }
        if (use_reading_target && cur_reading_target_w > 0.0F) {
            tgt.read_opp_targets =
                rb.reading_opp + tu * bu * 3U * static_cast<Sz>(kV73ReadingOppDim);
            tgt.read_tile_targets =
                rb.reading_tile + tu * bu * 34U * static_cast<Sz>(kV73ReadingTileDim);
            tgt.read_target_weight = cur_reading_target_w * inv_mb * w_mult;
        }
        v72_model_backward_and_loss(actor, ws_actor, fin_a, tgt, rb.actor_loss7, stream);
        idx += pair2 ? 2 : 1;
    }
}

}  // namespace hydra3::v72::rl
