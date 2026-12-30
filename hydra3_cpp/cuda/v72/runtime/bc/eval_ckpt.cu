#include "v72_bc_trainer_context.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

void BcTrainerContext::log_and_maybe_validate(
    int ep,
    int actual_mbs,
    bool want_log,
    bool want_val
) {
    if (want_log || actual_mbs < ga) {
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rk.dev), "bc log dev");
            ck(cudaMemcpyAsync(
                   rk.h_ce_stats_pin,
                   rk.d_ce_stats7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "bc d2h ce");
            ck(cudaMemcpyAsync(
                   rk.h_al7_pin,
                   rk.d_al7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "bc d2h al7");
            ck(cudaMemcpyAsync(
                   rk.h_ql7_pin,
                   rk.d_ql7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "bc d2h ql7");
            ck(cudaMemcpyAsync(
                   rk.h_mismatch_pin,
                   rk.d_mismatch,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "bc d2h mismatch");
            const float* agn_src = cfg.use_muon ? rk.opt_a.grad_norm_sq_dev : rk.agn;
            ck(cudaMemcpyAsync(
                   rk.h_gn_pin + 0,
                   agn_src,
                   sizeof(float),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "bc d2h agn");
            if (cfg.train_privq) {
                const float* qgn_src = cfg.use_muon ? rk.opt_q.grad_norm_sq_dev : rk.qgn;
                ck(cudaMemcpyAsync(
                       rk.h_gn_pin + 1,
                       qgn_src,
                       sizeof(float),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "bc d2h qgn");
            } else {
                rk.h_gn_pin[1] = 0.0F;
            }
        }

        double ce_sum = 0.0;
        double top1_sum = 0.0;
        double top3_sum = 0.0;
        double ent_sum = 0.0;
        double w_sum = 0.0;
        double al7_sum[7] = {};
        double ql7_sum[7] = {};
        U64 cum_mm = 0ULL;
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rk.dev), "bc log sync dev");
            ck(cudaStreamSynchronize(rk.stream), "bc log sync");
            ce_sum += static_cast<double>(rk.h_ce_stats_pin[0]);
            top1_sum += static_cast<double>(rk.h_ce_stats_pin[1]);
            top3_sum += static_cast<double>(rk.h_ce_stats_pin[2]);
            ent_sum += static_cast<double>(rk.h_ce_stats_pin[3]);
            w_sum += static_cast<double>(rk.h_ce_stats_pin[4]);
            for (int k = 0; k < 7; ++k) {
                al7_sum[k] += static_cast<double>(rk.h_al7_pin[k]);
                ql7_sum[k] += static_cast<double>(rk.h_ql7_pin[k]);
            }
            cum_mm += static_cast<U64>(rk.h_mismatch_pin[0]);
        }
        ck(cudaSetDevice(ranks[0]->dev), "bc log restore dev");

        const U64 delta_mm = (cum_mm >= prev_cum_mm) ? (cum_mm - prev_cum_mm) : 0ULL;
        prev_cum_mm = cum_mm;
        summary.action_mismatches = cum_mm;
        const double mb_scale =
            (actual_mbs < ga) ? (static_cast<double>(ga) / static_cast<double>(actual_mbs)) : 1.0;
        const double train_ce = (w_sum > 0.0) ? (ce_sum / w_sum) : 0.0;
        const double train_top1 = (w_sum > 0.0) ? (top1_sum / w_sum) : 0.0;
        const double train_top3 = (w_sum > 0.0) ? (top3_sum / w_sum) : 0.0;
        const double train_ent = (w_sum > 0.0) ? (ent_sum / w_sum) : 0.0;
        const double train_q_ce =
            (cfg.train_privq && qcfg.enable_dist_q_rank4 && cfg.q_rk4_weight > 0.0F)
            ? (ql7_sum[4] * mb_scale / static_cast<double>(cfg.q_rk4_weight))
            : 0.0;
        const double train_v_ce = (cfg.train_privq && cfg.critic_rank4_weight > 0.0F)
            ? (ql7_sum[2] * mb_scale / static_cast<double>(cfg.critic_rank4_weight))
            : ((cfg.actor_rank4_weight > 0.0F)
                   ? (al7_sum[2] * mb_scale / static_cast<double>(cfg.actor_rank4_weight))
                   : 0.0);
        const double train_b1 = (cfg.b1_weight > 0.0F)
            ? (al7_sum[4] * mb_scale / static_cast<double>(cfg.b1_weight))
            : 0.0;
        const double train_b2 = (cfg.b2_weight > 0.0F)
            ? (0.5 * (al7_sum[5] + al7_sum[6]) * mb_scale / static_cast<double>(cfg.b2_weight))
            : 0.0;
        const double mm_rate = (decs_since_log > 0ULL)
            ? (static_cast<double>(delta_mm) / static_cast<double>(decs_since_log))
            : 0.0;
        decs_since_log = 0ULL;
        const double actor_gn =
            std::sqrt(std::max(0.0, static_cast<double>(ranks[0]->h_gn_pin[0])));
        const double critic_gn =
            std::sqrt(std::max(0.0, static_cast<double>(ranks[0]->h_gn_pin[1])));

        summary.last_train_ce = train_ce;
        summary.last_train_top1 = train_top1;
        summary.last_train_q_ce = train_q_ce;

        ValMetrics vm{};
        if (want_val) {
            vm = run_bc_val_eval(
                *ranks[0],
                manifest.ptr,
                cfg,
                acfg,
                qcfg,
                dummy_state,
                tables_owner.view,
                *host_pool
            );
            if (vm.ran) {
                if (!has_val || vm.ce < summary.best_val_ce) {
                    has_val = true;
                    summary.best_val_ce = vm.ce;
                    summary.best_val_top1 = vm.top1;
                    const auto bmeta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
                        acfg,
                        a_arch_name,
                        cfg.utility_mode,
                        step,
                        summary.decisions_seen,
                        true,
                        "best"
                    ));
                    const std::string p = cfg.out_dir + "/actor.best.safetensors";
                    ranks[0]->actor.save_safetensors(p, true, &bmeta);
                    summary.best_actor_ckpt = p;
                }
                const double critic_val_metric =
                    (qcfg.enable_dist_q_rank4 && cfg.q_rk4_weight > 0.0F) ? vm.q_ce : vm.v_ce;
                if (cfg.train_privq && critic_val_metric > 0.0 &&
                    (!has_best_q || critic_val_metric < summary.best_val_q_ce)) {
                    has_best_q = true;
                    summary.best_val_q_ce = critic_val_metric;
                    const auto qmeta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
                        qcfg,
                        q_arch_name,
                        cfg.utility_mode,
                        step,
                        summary.decisions_seen,
                        true,
                        "best"
                    ));
                    const std::string qp = cfg.out_dir + "/privq.best.safetensors";
                    ranks[0]->privq.save_safetensors(qp, true, &qmeta);
                    summary.best_privq_ckpt = qp;
                }
            }
        }

        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        summary.decisions_per_sec =
            (sec > 1.0e-6) ? (static_cast<double>(summary.decisions_seen) / sec) : 0.0;

        if (want_log) {
            std::printf(
                "[bc-v72 ep=%d step=%llu] dec=%llu (%.0f dec/s) ce=%.4f top1=%.3f "
                "top3=%.3f ent=%.3f q_ce=%.4f v_ce=%.4f b1=%.4f b2=%.4f mm=%.5f "
                "gn=%.2f/%.2f lr=%.2e",
                ep,
                static_cast<unsigned long long>(step),
                static_cast<unsigned long long>(summary.decisions_seen),
                summary.decisions_per_sec,
                train_ce,
                train_top1,
                train_top3,
                train_ent,
                train_q_ce,
                train_v_ce,
                train_b1,
                train_b2,
                mm_rate,
                actor_gn,
                critic_gn,
                static_cast<double>(cur_a_lr)
            );
            if (vm.ran) {
                std::printf(
                    " | val_ce=%.4f val_top1=%.3f val_q_ce=%.4f val_v_ce=%.4f",
                    vm.ce,
                    vm.top1,
                    vm.q_ce,
                    vm.v_ce
                );
            }
            std::printf("\n");
            std::fflush(stdout);

            if (logf) {
                logf << "{\"step\":" << step << ",\"epoch\":" << ep
                     << ",\"decisions\":" << summary.decisions_seen
                     << ",\"decisions_per_sec\":" << summary.decisions_per_sec
                     << ",\"train_ce\":" << train_ce << ",\"train_top1\":" << train_top1
                     << ",\"train_top3\":" << train_top3 << ",\"train_ent\":" << train_ent
                     << ",\"train_q_ce\":" << train_q_ce << ",\"train_v_ce\":" << train_v_ce
                     << ",\"train_b1\":" << train_b1 << ",\"train_b2\":" << train_b2
                     << ",\"action_mismatch_rate\":" << mm_rate
                     << ",\"actor_grad_norm\":" << actor_gn
                     << ",\"critic_grad_norm\":" << critic_gn;
                if (vm.ran) {
                    logf << ",\"val_ce\":" << vm.ce << ",\"val_top1\":" << vm.top1
                         << ",\"val_q_ce\":" << vm.q_ce << ",\"val_v_ce\":" << vm.v_ce;
                } else {
                    logf << ",\"val_ce\":null,\"val_top1\":null,\"val_q_ce\":null,"
                            "\"val_v_ce\":null";
                }
                logf << "}\n";
                logf.flush();
            }
        }
    }
}

V72CkptMetaInfo make_bc_ckpt_meta(
    const V72ModelConfig& mcfg,
    const std::string& arch_name,
    V72UtilityMode umode,
    U64 step,
    U64 total_decisions,
    bool is_ema,
    const char* ema_kind
) {
    V72CkptMetaInfo info{};
    info.arch = arch_name;
    info.utility_mode = v72_utility_mode_name(umode);
    info.gen = static_cast<int>(step);
    info.total_decisions = total_decisions;
    info.wire_cols = mcfg.wire_width;
    info.wire_version = mcfg.wire_version;
    info.max_events = mcfg.effective_max_events();
    info.is_ema = is_ema;
    info.privq_factorization_a = mcfg.is_priv_qcritic ? mcfg.privq_factorization_a : false;
    info.enable_event_gru = mcfg.enable_event_gru;
    info.enable_s3_equiv = mcfg.enable_s3_equiv;
    info.directed_graph_bias = mcfg.directed_graph_bias;
    info.enable_cand_direct = mcfg.enable_cand_direct;
    info.ema_kind = ema_kind;
    return info;
}

void save_bc_latest_and_ema(
    const BcRankCtx& r0,
    const V72BcConfig& cfg,
    const std::string& a_arch,
    const std::string& q_arch,
    U64 step,
    U64 decisions_seen
) {
    ck(cudaSetDevice(r0.dev), "bc save setDevice");
    ck(cudaStreamSynchronize(r0.stream), "bc save sync");

    const auto a_lat_meta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
        r0.actor.cfg,
        a_arch,
        cfg.utility_mode,
        step,
        decisions_seen,
        false,
        "latest"
    ));
    const auto a_ema_meta = build_v72_ckpt_metadata(
        make_bc_ckpt_meta(r0.actor.cfg, a_arch, cfg.utility_mode, step, decisions_seen, true, "ema")
    );
    r0.actor.save_safetensors(cfg.out_dir + "/actor.latest.safetensors", false, &a_lat_meta);
    r0.actor.save_safetensors(cfg.out_dir + "/actor.ema.safetensors", true, &a_ema_meta);

    if (cfg.train_privq) {
        const auto q_lat_meta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
            r0.privq.cfg,
            q_arch,
            cfg.utility_mode,
            step,
            decisions_seen,
            false,
            "latest"
        ));
        const auto q_ema_meta = build_v72_ckpt_metadata(make_bc_ckpt_meta(
            r0.privq.cfg,
            q_arch,
            cfg.utility_mode,
            step,
            decisions_seen,
            true,
            "ema"
        ));
        r0.privq.save_safetensors(cfg.out_dir + "/privq.latest.safetensors", false, &q_lat_meta);
        r0.privq.save_safetensors(cfg.out_dir + "/privq.ema.safetensors", true, &q_ema_meta);
    }
}

#endif

}  // namespace hydra3::v72
