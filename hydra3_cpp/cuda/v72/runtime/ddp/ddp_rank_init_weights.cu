#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::init_rank_weights() {
    // Reduce hardware/packing capabilities across ALL ranks so every rank executes identical
    // packed-batch and replay microbatch counts (fixes V72-13 ranks[0]-only pack2 check).
    all_gh200 = true;
    all_pack2 = true;
    for (int r = 0; r < W; ++r) {
        all_gh200 = all_gh200 && ranks[static_cast<Sz>(r)]->use_gh200;
        all_pack2 = all_pack2 && ranks[static_cast<Sz>(r)]->pack2_enabled;
    }
    for (int r = 0; r < W; ++r) {
        ranks[static_cast<Sz>(r)]->pack2_enabled = all_pack2;
    }
    // V72-DEF-7 masked-slot NaN safety contract: skipping cudaMemsetAsync on qt_mb,
    // qrk4_t_mb, and qrk4_opp_t_mb is ONLY valid for dist_q_rank4 (w_q_rank4 != nullptr),
    // where v72_dist_q_rank4_loss_bwd_kernel and v72_dist_q_rank4_opp_ce_bwd_kernel branch on
    // mask > 0.0F BEFORE reading target memory so stale/NaN/Inf values in masked slots never
    // taint losses or gradients. Never enable for non-distributional v72_cand_mse_loss_bwd_kernel.
    gh200_skip_q_tgt_memset =
        (all_gh200 && cfg.dist_q_rank4 && qcfg.enable_dist_q_rank4 &&
         ranks[0]->privq.bf16.w_q_rank4 != nullptr);

    a_numel = ranks[0]->actor.total_numel;
    q_numel = ranks[0]->privq.total_numel;
    a_wbufs.assign(static_cast<Sz>(W), nullptr);
    q_wbufs.assign(static_cast<Sz>(W), nullptr);
    a_emabufs.assign(static_cast<Sz>(W), nullptr);
    q_emabufs.assign(static_cast<Sz>(W), nullptr);
    a_gbufs.assign(static_cast<Sz>(W), nullptr);
    q_gbufs.assign(static_cast<Sz>(W), nullptr);
    streams.assign(static_cast<Sz>(W), nullptr);
    for (int r = 0; r < W; ++r) {
        a_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.master_f32;
        q_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.master_f32;
        a_emabufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.ema_f32;
        q_emabufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.ema_f32;
        a_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.grad_f32;
        q_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.grad_f32;
        streams[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->stream;
    }

    ddp.broadcast_bytes(a_wbufs, a_numel * sizeof(float), 0, streams);
    ddp.broadcast_bytes(q_wbufs, q_numel * sizeof(float), 0, streams);
    has_actor_ema_ckpt = !cfg.init_actor_ema_ckpt.empty();
    has_privq_ema_ckpt = !cfg.init_privq_ema_ckpt.empty();
    if (has_actor_ema_ckpt) {
        ddp.broadcast_bytes(a_emabufs, a_numel * sizeof(float), 0, streams);
    }
    if (has_privq_ema_ckpt) {
        ddp.broadcast_bytes(q_emabufs, q_numel * sizeof(float), 0, streams);
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        if (acfg.enable_s3_equiv) {
            v72_project_s3_equiv(rk.actor, rk.stream);
        }
        if (qcfg.enable_s3_equiv) {
            v72_project_s3_equiv(rk.privq, rk.stream);
        }
        if constexpr (requires { rk.actor.refresh_hyperball_radii(rk.stream); }) {
            rk.actor.refresh_hyperball_radii(rk.stream);
            rk.privq.refresh_hyperball_radii(rk.stream);
        }
        rk.actor.sync_bf16_from_f32(rk.stream);
        rk.privq.sync_bf16_from_f32(rk.stream);
        if (cfg.actor_l2_init_wd > 0.0F) {
            rk.actor.snapshot_init_f32(rk.stream);
        }
        if (cfg.critic_l2_init_wd > 0.0F) {
            rk.privq.snapshot_init_f32(rk.stream);
        }
        if (use_actor_gpa && rk.actor_gpa_z_f32 != nullptr) {
            ck(cudaMemcpyAsync(
                   rk.actor_gpa_z_f32,
                   rk.actor.master_f32,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp init a_gpa_z");
        }
        if (!has_actor_ema_ckpt) {
            ck(cudaMemcpyAsync(
                   rk.actor.ema_f32,
                   rk.actor.master_f32,
                   a_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "a ema");
        }
        if (r == 0 && cfg.eval_ema_beta > 0.0F) {
            ck(cudaMalloc(&rk.eval_ema_f32, a_numel * sizeof(float)), "ddp eval_ema malloc");
            ck(cudaMemcpyAsync(
                   rk.eval_ema_f32,
                   has_actor_ema_ckpt ? rk.actor.ema_f32 : rk.actor.master_f32,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp eval_ema init");
            if (!cfg.init_actor_eval_ema_ckpt.empty()) {
                ck(cudaStreamSynchronize(rk.stream), "ddp sync before init actor eval ema");
                EvalEmaSaveGuardDdp eval_ema_load_guard(rk.actor, rk.eval_ema_f32);
                rk.actor.load_safetensors(cfg.init_actor_eval_ema_ckpt, true);
            }
        }
        if (r == 0 && cfg.enable_edm2_ema) {
            ck(cudaMalloc(&rk.actor_edm2_0_f32, a_numel * sizeof(float)), "ddp edm2_0 malloc");
            ck(cudaMalloc(&rk.actor_edm2_1_f32, a_numel * sizeof(float)), "ddp edm2_1 malloc");
            const float* edm2_src = has_actor_ema_ckpt ? rk.actor.ema_f32 : rk.actor.master_f32;
            ck(cudaMemcpyAsync(
                   rk.actor_edm2_0_f32,
                   edm2_src,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp edm2_0 init");
            ck(cudaMemcpyAsync(
                   rk.actor_edm2_1_f32,
                   edm2_src,
                   a_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "ddp edm2_1 init");
            if (!cfg.init_actor_edm2_0_ckpt.empty()) {
                ck(cudaStreamSynchronize(rk.stream), "ddp sync before init edm2_0");
                EvalEmaSaveGuardDdp guard0(rk.actor, rk.actor_edm2_0_f32);
                rk.actor.load_safetensors(cfg.init_actor_edm2_0_ckpt, true);
            }
            if (!cfg.init_actor_edm2_1_ckpt.empty()) {
                ck(cudaStreamSynchronize(rk.stream), "ddp sync before init edm2_1");
                EvalEmaSaveGuardDdp guard1(rk.actor, rk.actor_edm2_1_f32);
                rk.actor.load_safetensors(cfg.init_actor_edm2_1_ckpt, true);
            }
        }
        if (need_actor_bc) {
            ck(cudaMemcpyAsync(
                   rk.actor_bc.master_f32,
                   rk.actor.master_f32,
                   a_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "a bc");
            rk.actor_bc.sync_bf16_from_f32(rk.stream);
        }
        ck(cudaMemcpyAsync(
               rk.actor_ema.master_f32,
               rk.actor.ema_f32,
               a_numel * 4U,
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "a ec");
        rk.actor_ema.sync_bf16_from_f32(rk.stream);
        if (!has_privq_ema_ckpt) {
            ck(cudaMemcpyAsync(
                   rk.privq.ema_f32,
                   rk.privq.master_f32,
                   q_numel * 4U,
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "q ema");
        }
        ck(cudaMemcpyAsync(
               rk.privq_ema.master_f32,
               rk.privq.ema_f32,
               q_numel * 4U,
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "q ec");
        rk.privq_ema.sync_bf16_from_f32(rk.stream);
        ck(cudaStreamSynchronize(rk.stream), "ddp rl init sync");
    });
    if (cfg.critic_l2_init_wd > 0.0F) {
        if (!cfg.init_privq_init_ckpt.empty()) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp privq init load dev");
            ranks[0]->privq.load_init_safetensors(cfg.init_privq_init_ckpt);
            std::vector<void*> q_init_bufs(static_cast<Sz>(W), nullptr);
            for (int r = 0; r < W; ++r) {
                q_init_bufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.init_f32;
            }
            ddp.broadcast_bytes(q_init_bufs, q_numel * sizeof(float), 0, streams);
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream),
                   "ddp privq init bcast sync");
            });
        } else if (start_gen == 1) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp privq init save dev");
            V72CkptMetaInfo minfo{};
            minfo.arch = resolve_ddp_critic_arch_name(cfg);
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = qcfg.wire_width;
            minfo.wire_version = qcfg.wire_version;
            minfo.max_events = qcfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = qcfg.enable_event_gru;
            minfo.enable_s3_equiv = qcfg.enable_s3_equiv;
            minfo.directed_graph_bias = qcfg.directed_graph_bias;
            minfo.enable_cand_direct = qcfg.enable_cand_direct;
            minfo.ema_kind = "privq_init";
            const auto meta_qi = build_v72_ckpt_metadata(minfo);
            ranks[0]->privq.save_init_safetensors(
                cfg.out_dir + "/privq.init.safetensors",
                &meta_qi
            );
        }
    }
    if (cfg.actor_l2_init_wd > 0.0F) {
        if (!cfg.init_actor_init_ckpt.empty()) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp actor init load dev");
            ranks[0]->actor.load_init_safetensors(cfg.init_actor_init_ckpt);
            std::vector<void*> a_init_bufs(static_cast<Sz>(W), nullptr);
            for (int r = 0; r < W; ++r) {
                a_init_bufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.init_f32;
            }
            ddp.broadcast_bytes(a_init_bufs, a_numel * sizeof(float), 0, streams);
            run_ranks(devs, test_same_gpu, [&](int r) {
                ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream),
                   "ddp actor init bcast sync");
            });
        } else if (start_gen == 1) {
            ck(cudaSetDevice(ranks[0]->dev), "ddp actor init save dev");
            V72CkptMetaInfo minfo{};
            minfo.arch = cfg.arch;
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = acfg.wire_width;
            minfo.wire_version = acfg.wire_version;
            minfo.max_events = acfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = acfg.enable_event_gru;
            minfo.enable_s3_equiv = acfg.enable_s3_equiv;
            minfo.directed_graph_bias = acfg.directed_graph_bias;
            minfo.enable_cand_direct = acfg.enable_cand_direct;
            minfo.ema_kind = "actor_init";
            const auto meta_ai = build_v72_ckpt_metadata(minfo);
            ranks[0]->actor.save_init_safetensors(
                cfg.out_dir + "/actor.init.safetensors",
                &meta_ai
            );
        }
    }
}

}  // namespace hydra3::v72::ddp
