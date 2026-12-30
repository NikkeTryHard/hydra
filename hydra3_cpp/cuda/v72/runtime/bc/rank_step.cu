#include "v72_bc_trainer_context.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

void step_adam_bc(
    V72ModelParams& mdl,
    float* m,
    float* v,
    float* gn,
    U32* nf,
    const std::uint8_t* wd_mask,
    float lr,
    float wd,
    float beta2,
    float max_grad_norm,
    U64 step_idx,
    cudaStream_t s
) {
    ck(cudaMemsetAsync(gn, 0, 4U * sizeof(float), s), "bc adam zero gn");
    ck(cudaMemsetAsync(nf, 0, sizeof(U32), s), "bc adam zero nf");
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        mdl.grad_f32,
        0U,
        mdl.muon_numel,
        mdl.total_numel,
        mdl.total_numel,
        gn,
        nf,
        s
    );
    v72_accum_opt_gen_stats(gn, nf, s);
    RlAdamWAnchorConfig ac{};
    ac.numel = mdl.total_numel;
    ac.lr = lr;
    ac.beta2 = beta2;
    ac.anchor_wd = wd;
    ac.max_grad_norm = max_grad_norm;
    const float st = static_cast<float>(std::max<U64>(1ULL, step_idx));
    ac.bc1_inv = 1.0F / (1.0F - std::pow(0.9F, st));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(beta2, st));
    launch_v72_rl_cautious_adamw_anchor(
        ac,
        {mdl.master_f32, mdl.weight_bf16, nullptr, m, v, mdl.grad_f32, gn, nf, wd_mask},
        s
    );
    const int width = mdl.cfg.width;
    hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
        width,
        width,
        mdl.f32.w_sb1,
        mdl.bf16.w_sb1,
        1.0e-6F,
        s,
        nf
    );
    hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
        width,
        width,
        mdl.f32.w_sb2,
        mdl.bf16.w_sb2,
        1.0e-6F,
        s,
        nf
    );
    if (mdl.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(mdl, s);
    }
}

void BcTrainerContext::zero_rank_grads() {
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        rk.actor.zero_grad(rk.stream);
        if (cfg.train_privq) {
            rk.privq.zero_grad(rk.stream);
        }
        ck(cudaMemsetAsync(rk.d_ce_stats7, 0, 7U * sizeof(float), rk.stream), "bc zero ce_stats");
        ck(cudaMemsetAsync(rk.d_al7, 0, 7U * sizeof(float), rk.stream), "bc zero al7");
        ck(cudaMemsetAsync(rk.d_ql7, 0, 7U * sizeof(float), rk.stream), "bc zero ql7");
    });
}

void BcTrainerContext::sync_slot_meta(int cur_slot) {
    for (int r = 0; r < W; ++r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        auto& sl = rk.slots[cur_slot];
        ck(cudaSetDevice(rk.dev), "bc sync tc2 dev");
        ck(cudaEventSynchronize(sl.tc2_ready_ev), "bc sync tc2");
        tc_r[static_cast<Sz>(r)] = static_cast<int>(std::min<U32>(sl.h_tc2_pin[0], rk.cap_cands));
        evlen_r[static_cast<Sz>(r)] =
            std::min<int>(rk.ev_stride, static_cast<int>(sl.h_tc2_pin[1]));
    }
}

void BcTrainerContext::run_rank_microbatch_step(int cur_slot) {
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        auto& sl = rk.slots[cur_slot];
        ck(cudaStreamWaitEvent(rk.stream, sl.encode_done_ev, 0), "bc wait encode_done");

        const int tc = tc_r[static_cast<Sz>(r)];
        const int evlen = evlen_r[static_cast<Sz>(r)];
        if (tc > 0) {
            // 1. Actor Forward + BC CE Loss + Backward
            V72ForwardInput ain{};
            ain.batch = B;
            ain.total_cands = tc;
            ain.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_pub);
            ain.tok_ext_bf16 =
                acfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.tok_ext) : nullptr;
            ain.cand_feat_bf16 =
                acfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.cand_feat_c) : nullptr;
            ain.desc_i8 = sl.desc_compact;
            ain.offsets = sl.offsets;
            ain.legal_count = sl.lc;
            ain.events_u32 = (acfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
            ain.event_lens = (acfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
            ain.event_seq_len = acfg.enable_event_gru ? evlen : 0;
            ain.event_stride = acfg.enable_event_gru ? rk.ev_stride : 0;
            ain.cd1_row_sums_4 = rk.need_b1 ? sl.b1_rows : nullptr;
            ain.cd1_col_sums_37 = rk.need_b1 ? sl.b1_cols : nullptr;
            ain.skip_value_head =
                (cfg.actor_rank4_weight <= 0.0F && cfg.actor_hlgauss_weight <= 0.0F);
            ain.skip_belief_heads = (!rk.need_b1 && !rk.need_b2 && !rk.need_reading);
            ain.skip_q_pub_head = true;

            V72ForwardOutput aout{};
            v72_model_forward(rk.actor, rk.ws_a, ain, aout, true, rk.stream);

            launch_ce_loss_bwd_impl(
                {aout.action_logits,
                 sl.desc_compact,
                 sl.offsets,
                 sl.lc,
                 sl.d_chosen_idx,
                 sl.d_forced,
                 sl.d_actor_weight,
                 rk.d_logits,
                 rk.d_ce_stats7,
                 B,
                 tc,
                 cfg.label_smoothing,
                 inv_ga_w},
                rk.stream
            );

            V72LossTargets atgt{};
            atgt.external_d_logits_f32 = rk.d_logits;
            atgt.distill_weight = 0.0F;
            atgt.rank4_targets = (cfg.actor_rank4_weight > 0.0F) ? sl.d_rank4_rel : nullptr;
            atgt.rank4_weight = cfg.actor_rank4_weight * inv_ga_w;
            atgt.hlgauss_targets =
                (cfg.actor_hlgauss_weight > 0.0F) ? sl.d_kyoku_delta_pts : nullptr;
            atgt.hlgauss_mask = (cfg.actor_hlgauss_weight > 0.0F) ? sl.d_hlgauss_mask : nullptr;
            atgt.hlgauss_weight = cfg.actor_hlgauss_weight * inv_ga_w;
            atgt.b1_target_counts = rk.need_b1 ? sl.b1_counts : nullptr;
            atgt.b1_weight = rk.need_b1 ? (cfg.b1_weight * inv_ga_w) : 0.0F;
            atgt.b2_wait_targets = rk.need_b2 ? sl.b2_wait : nullptr;
            atgt.b2_danger_targets = rk.need_b2 ? sl.b2_danger : nullptr;
            atgt.b2_wait_weight = rk.need_b2 ? (cfg.b2_weight * inv_ga_w) : 0.0F;
            atgt.b2_danger_weight = rk.need_b2 ? (cfg.b2_weight * inv_ga_w) : 0.0F;
            atgt.b2_pos_weight = cfg.b2_pos_weight;
            if (rk.need_cand_target) {
                atgt.cand_target_targets = sl.d_cand_target;
                atgt.cand_target_mask = sl.d_cand_target_mask;
                atgt.cand_target_weight = cfg.cand_target_weight * inv_ga_w;
                atgt.cand_target_stop_grad = cfg.cand_target_stop_grad;
            }
            if (rk.need_reading) {
                atgt.read_opp_targets = sl.reading_opp;
                atgt.read_tile_targets = sl.reading_tile;
                atgt.read_target_weight = cfg.read_target_weight * inv_ga_w;
            }
            v72_model_backward_and_loss(rk.actor, rk.ws_a, ain, atgt, rk.d_al7, rk.stream);

            // 2. PrivQCritic Forward + Distributional Rank4 / Utility Q + ValueHead BWD
            if (cfg.train_privq) {
                V72ForwardInput qin{};
                qin.batch = B;
                qin.total_cands = rk.need_privq_q ? tc : 0;
                qin.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_priv);
                qin.tok_ext_bf16 =
                    qcfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.tok_ext) : nullptr;
                qin.cand_feat_bf16 = (rk.need_privq_q && qcfg.is_v73_wire())
                    ? reinterpret_cast<const Bf16*>(sl.cand_feat_c)
                    : nullptr;
                qin.desc_i8 = rk.need_privq_q ? sl.desc_compact : nullptr;
                qin.offsets = rk.need_privq_q ? sl.offsets : nullptr;
                qin.legal_count = rk.need_privq_q ? sl.lc : nullptr;
                qin.events_u32 = (qcfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
                qin.event_lens = (qcfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
                qin.event_seq_len = qcfg.enable_event_gru ? evlen : 0;
                qin.event_stride = qcfg.enable_event_gru ? rk.ev_stride : 0;
                qin.skip_value_head =
                    (cfg.critic_rank4_weight <= 0.0F && cfg.critic_hlgauss_weight <= 0.0F);
                qin.skip_belief_heads = true;
                qin.skip_q_pub_head = true;
                qin.q_payoff = payoff;
                qin.q_utility_mode = cfg.utility_mode;

                V72ForwardOutput qout{};
                v72_model_forward(rk.privq, rk.ws_q, qin, qout, true, rk.stream);

                V72LossTargets qtgt{};
                qtgt.distill_weight = 0.0F;
                qtgt.b1_weight = 0.0F;
                qtgt.b2_wait_weight = 0.0F;
                qtgt.b2_danger_weight = 0.0F;
                if (qcfg.enable_dist_q_rank4 && cfg.q_rk4_weight > 0.0F) {
                    qtgt.q_rank4_soft_targets = sl.d_q_rk4_soft;
                    qtgt.q_rank4_mask = sl.d_q_rk4_mask;
                    qtgt.q_rank4_weight = cfg.q_rk4_weight * inv_ga_w;
                    if (rk.qboost_4seat) {
                        qtgt.q_rank4_opp_soft_targets = sl.d_q_rk4_opp_soft;
                        qtgt.q_rank4_opp_mask = sl.d_q_rk4_opp_mask;
                    }
                }
                if (cfg.q_mse_weight > 0.0F) {
                    qtgt.q_targets = sl.d_q_targets;
                    qtgt.q_mask = sl.d_q_mask;
                    qtgt.q_weight = cfg.q_mse_weight * inv_ga_w;
                    qtgt.q_huber_delta = cfg.q_huber_delta;
                    qtgt.fix_qmse_jacobian = true;
                }
                qtgt.rank4_targets = (cfg.critic_rank4_weight > 0.0F) ? sl.d_rank4_rel : nullptr;
                qtgt.rank4_weight = cfg.critic_rank4_weight * inv_ga_w;
                qtgt.hlgauss_targets =
                    (cfg.critic_hlgauss_weight > 0.0F) ? sl.d_kyoku_delta_pts : nullptr;
                qtgt.hlgauss_mask =
                    (cfg.critic_hlgauss_weight > 0.0F) ? sl.d_hlgauss_mask : nullptr;
                qtgt.hlgauss_weight = cfg.critic_hlgauss_weight * inv_ga_w;
                qtgt.q_utility_mode = cfg.utility_mode;

                v72_model_backward_and_loss(rk.privq, rk.ws_q, qin, qtgt, rk.d_ql7, rk.stream);
            }
        }

        ck(cudaEventRecord(sl.consume_done_ev, rk.stream), "bc rec consume_done");
        sl.consume_pending = true;
    });
}

void BcTrainerContext::optimizer_step() {
    // 3. AllReduce summed FP32 gradients across all W ranks
    if (use_ddp && W > 1) {
        ddp.allreduce_sum_f32(a_gbufs, a_numel, streams);
        if (cfg.train_privq) {
            ddp.allreduce_sum_f32(q_gbufs, q_numel, streams);
        }
    }

    ++step;
    cur_a_lr = wsd_lr_bc(
        cfg.actor_lr,
        cfg.lr_min_ratio,
        cfg.warmup_frac,
        cfg.wsd_stable_frac,
        step,
        sched_total_steps
    );
    cur_q_lr = wsd_lr_bc(
        cfg.critic_lr,
        cfg.lr_min_ratio,
        cfg.warmup_frac,
        cfg.wsd_stable_frac,
        step,
        sched_total_steps
    );

    // 4. Optimizer step (MuonV72 + AdamW + automatic S3-equiv projection) + EMA update
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        if (cfg.use_muon) {
            V72OptConfig a_ocfg{};
            a_ocfg.lr_adamw = cur_a_lr;
            a_ocfg.lr_muon = cur_a_lr * cfg.muon_lr_ratio;
            a_ocfg.muon_wd = cfg.muon_wd;
            a_ocfg.adam_wd = cfg.adam_wd;
            a_ocfg.adam_beta2 = cfg.adam_beta2;
            a_ocfg.max_grad_norm = cfg.max_grad_norm;
            a_ocfg.bf16_ns = cfg.bf16_ns;
            a_ocfg.ns_mode = cfg.ns_mode;
            a_ocfg.step_idx = static_cast<int>(step);
            v72_model_optimizer_step(rk.actor, rk.opt_a, rk.ws_a, a_ocfg, rk.stream);
        } else {
            step_adam_bc(
                rk.actor,
                rk.am,
                rk.av,
                rk.agn,
                rk.anf,
                rk.a_wd_mask,
                cur_a_lr,
                cfg.adam_wd,
                cfg.adam_beta2,
                cfg.max_grad_norm,
                step,
                rk.stream
            );
        }
        rk.actor.update_ema(cfg.ema_beta, rk.stream);

        if (cfg.train_privq) {
            if (cfg.use_muon) {
                V72OptConfig q_ocfg{};
                q_ocfg.lr_adamw = cur_q_lr;
                q_ocfg.lr_muon = cur_q_lr * cfg.muon_lr_ratio;
                q_ocfg.muon_wd = cfg.critic_muon_wd;
                q_ocfg.adam_wd = cfg.critic_wd;
                q_ocfg.adam_beta2 = cfg.adam_beta2;
                q_ocfg.max_grad_norm = cfg.max_grad_norm;
                q_ocfg.bf16_ns = cfg.bf16_ns;
                q_ocfg.ns_mode = cfg.ns_mode;
                q_ocfg.step_idx = static_cast<int>(step);
                v72_model_optimizer_step(rk.privq, rk.opt_q, rk.ws_q, q_ocfg, rk.stream);
            } else {
                step_adam_bc(
                    rk.privq,
                    rk.qm,
                    rk.qv,
                    rk.qgn,
                    rk.qnf,
                    rk.q_wd_mask,
                    cur_q_lr,
                    cfg.critic_wd,
                    cfg.adam_beta2,
                    cfg.max_grad_norm,
                    step,
                    rk.stream
                );
            }
            rk.privq.update_ema(cfg.privq_ema_beta, rk.stream);
        }
    });
}

#endif

}  // namespace hydra3::v72
