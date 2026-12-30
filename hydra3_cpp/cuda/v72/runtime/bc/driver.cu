#include "v72_bc_trainer_context.cuh"

namespace hydra3::v72 {

#ifndef HYDRA3_HAS_BC_RUST

V72BcSummary run_v72_bc_ddp(const V72BcConfig& cfg) {
    (void)cfg;
    throw std::runtime_error("bc-v72 requires HYDRA3_ENABLE_BC_RUST=ON");
}

#else

BcTrainerContext::BcTrainerContext(const V72BcConfig& c) : cfg(c) {
    if (cfg.batch_size <= 0) {
        throw std::invalid_argument("run_v72_bc_ddp: batch_size must be > 0");
    }
    if (cfg.grad_accum <= 0) {
        throw std::invalid_argument("run_v72_bc_ddp: grad_accum must be > 0");
    }
    if (cfg.out_dir.empty()) {
        throw std::invalid_argument("run_v72_bc_ddp: out_dir must be non-empty");
    }
    std::filesystem::create_directories(cfg.out_dir);

    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_bc_ddp: load_tables failed: " + tbl_err);
    }

    cargs = resolve_corpus_dirs(cfg);
    manifest.reset(h3_bc_index_corpus_filtered(
        cargs.root_dir.c_str(),
        cfg.seed,
        0U,
        cfg.manifest_cache.empty() ? nullptr : cfg.manifest_cache.c_str(),
        cargs.allow_dirs_csv.empty() ? nullptr : cargs.allow_dirs_csv.c_str(),
        cargs.val_dirs_csv.empty() ? nullptr : cargs.val_dirs_csv.c_str(),
        cfg.tenhou_00a9_only ? 1 : 0,
        &msum
    ));
    if (manifest.ptr == nullptr) {
        throw std::runtime_error(
            std::string("run_v72_bc_ddp: h3_bc_index_corpus_filtered failed: ") + h3_bc_last_error()
        );
    }
    if (msum.train_count == 0U) {
        throw std::runtime_error("run_v72_bc_ddp: corpus manifest contains 0 training games");
    }

    W = std::max(1, cfg.gpus);
    devs.assign(static_cast<Sz>(W), 0);
    if (!cfg.test_same_gpu) {
        int visible = 0;
        ck(cudaGetDeviceCount(&visible), "bc getDeviceCount");
        if (W > visible) {
            throw std::invalid_argument(
                "run_v72_bc_ddp: requested gpus=" + std::to_string(W) +
                " exceeds visible CUDA devices=" + std::to_string(visible)
            );
        }
        for (int r = 0; r < W; ++r) {
            devs[static_cast<Sz>(r)] = r;
        }
    }

    use_ddp = (W > 1) || cfg.test_same_gpu;
    if (use_ddp) {
        if (cfg.test_same_gpu) {
            ddp.init_test_host_only(devs);
        } else {
            ddp.init(devs, {}, 0);
        }
    }

    acfg = cfg.actor_cfg;
    acfg.is_priv_qcritic = false;
    acfg.wire_width = kV72PublicWireWidth;
    if (cfg.cand_target_weight > 0.0F) {
        acfg.enable_cand_target = true;
    }
    if (cfg.read_target_weight > 0.0F) {
        acfg.enable_reading_heads = true;
    }

    qcfg = cfg.privq_cfg.is_priv_qcritic ? cfg.privq_cfg : v72_make_priv_qcritic_for(acfg);
    qcfg.is_priv_qcritic = true;
    qcfg.wire_width = kV72PrivWireWidth;
    qcfg.privq_factorization_a = true;
    if (cfg.q_rk4_weight > 0.0F || cfg.qboost_4seat) {
        qcfg.enable_dist_q_rank4 = true;
    }

    a_arch_name = infer_arch_name(acfg);
    q_arch_name = infer_arch_name(qcfg);

    ranks.resize(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        ranks[static_cast<Sz>(r)] = std::make_unique<BcRankCtx>();
    }
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        ranks[static_cast<Sz>(r)]
            ->init(r, devs[static_cast<Sz>(r)], cfg, acfg, qcfg, tables_owner.view);
    });

    // Rank-0 checkpoint warm-start (Actor + optional PrivQCritic).
    {
        auto& r0 = *ranks[0];
        ck(cudaSetDevice(r0.dev), "bc r0 init setDevice");
        if (!cfg.init_actor_ckpt.empty()) {
            r0.actor.load_safetensors(cfg.init_actor_ckpt, false);
        }
        if (cfg.train_privq) {
            if (!cfg.init_privq_ckpt.empty()) {
                r0.privq.load_safetensors(cfg.init_privq_ckpt, false);
            } else if (!cfg.init_actor_ckpt.empty()) {
                r0.privq.init_privq_from_actor(r0.actor, r0.stream);
            }
        }
        if (acfg.enable_s3_equiv) {
            v72_project_s3_equiv(r0.actor, r0.stream);
        }
        if (cfg.train_privq && qcfg.enable_s3_equiv) {
            v72_project_s3_equiv(r0.privq, r0.stream);
        }
        ck(cudaStreamSynchronize(r0.stream), "bc r0 init sync");
    }

    a_numel = ranks[0]->actor.total_numel;
    q_numel = cfg.train_privq ? ranks[0]->privq.total_numel : 0U;
    a_wbufs.resize(static_cast<Sz>(W));
    a_gbufs.resize(static_cast<Sz>(W));
    q_wbufs.resize(static_cast<Sz>(W));
    q_gbufs.resize(static_cast<Sz>(W));
    streams.resize(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        a_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.master_f32;
        a_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->actor.grad_f32;
        if (cfg.train_privq) {
            q_wbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.master_f32;
            q_gbufs[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->privq.grad_f32;
        }
        streams[static_cast<Sz>(r)] = ranks[static_cast<Sz>(r)]->stream;
    }

    if (use_ddp && W > 1) {
        ddp.broadcast_bytes(a_wbufs, a_numel * sizeof(float), 0, streams);
        if (cfg.train_privq) {
            ddp.broadcast_bytes(q_wbufs, q_numel * sizeof(float), 0, streams);
        }
    }
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        rk.actor.refresh_hyperball_radii(rk.stream);
        rk.actor.sync_bf16_from_f32(rk.stream);
        ck(cudaMemcpyAsync(
               rk.actor.ema_f32,
               rk.actor.master_f32,
               a_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "bc init actor ema");
        if (cfg.train_privq) {
            rk.privq.refresh_hyperball_radii(rk.stream);
            rk.privq.sync_bf16_from_f32(rk.stream);
            ck(cudaMemcpyAsync(
                   rk.privq.ema_f32,
                   rk.privq.master_f32,
                   q_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   rk.stream
               ),
               "bc init privq ema");
        }
        ck(cudaStreamSynchronize(rk.stream), "bc init sync");
    });

    // Valid dummy state for tail padding so upload_states_async always receives full B lanes.
    {
        mahcu::u32 dummy_deal = 0U;
        mahcu::EngineConfig dcfg{};
        dcfg.fused_riichi = true;
        mahcu::reset_with_seed(
            tables_owner.view,
            dummy_state,
            cfg.seed ^ 0xD00DULL,
            dummy_deal,
            dcfg
        );
    }

    B = cfg.batch_size;
    ga = cfg.grad_accum;
    global_mb = static_cast<Sz>(W) * static_cast<Sz>(B);
    inv_ga_w = 1.0F / (static_cast<float>(ga) * static_cast<float>(W));
    payoff = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    hw_cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    host_pool_threads = cfg.test_same_gpu ? std::min(4, hw_cpus) : std::min(32, hw_cpus);
    host_pool = std::make_unique<BcHostPool>(host_pool_threads);

    n_epochs = std::max(1, cfg.epochs);
    // Measured 2024-2026 Tenhou Houou + Majsoul Throne mean yield is ~620 raw decisions/game.
    est_epoch_decs = static_cast<U64>(msum.train_count) * 620ULL;
    est_total_steps = std::max<U64>(
        1ULL,
        (est_epoch_decs * static_cast<U64>(n_epochs)) /
            std::max<U64>(1ULL, static_cast<U64>(global_mb) * static_cast<U64>(ga))
    );
    sched_total_steps = (cfg.max_steps > 0ULL) ? cfg.max_steps : est_total_steps;

    eff_chunk_dec = std::max<Sz>(static_cast<Sz>(std::max(1, cfg.chunk_decisions)), global_mb);
    eff_reservoir = std::min<Sz>(
        static_cast<Sz>(std::max(0, cfg.reservoir_decisions)),
        static_cast<Sz>(msum.train_count) * 512U
    );

    logf.open(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[bc-v72-ddp] backend=%s gpus=%d actor=%s(%zu) privq=%s(%zu) B=%d ga=%d epochs=%d "
        "train_games=%zu val_games=%zu util=%s muon=%d\n",
        use_ddp ? ddp.backend_name() : "single-gpu",
        W,
        a_arch_name.c_str(),
        a_numel,
        cfg.train_privq ? q_arch_name.c_str() : "off",
        q_numel,
        B,
        ga,
        n_epochs,
        msum.train_count,
        msum.val_count,
        v72_utility_mode_name(cfg.utility_mode),
        cfg.use_muon ? 1 : 0
    );
    std::fflush(stdout);

    summary.best_val_ce = std::numeric_limits<double>::infinity();
    summary.best_val_q_ce = std::numeric_limits<double>::infinity();

    t_start = std::chrono::steady_clock::now();

    mb_raw.reserve(global_mb);
    primed_r_cnt.assign(static_cast<Sz>(W), 0);
    tc_r.assign(static_cast<Sz>(W), 0);
    evlen_r.assign(static_cast<Sz>(W), 0);
}

V72BcSummary BcTrainerContext::finalize() {
    run_ranks(devs, cfg.test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        ck(cudaStreamSynchronize(rk.enc_stream), "bc end enc sync");
        ck(cudaMemcpyAsync(
               rk.h_mismatch_pin,
               rk.d_mismatch,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               rk.stream
           ),
           "bc end d2h mm");
        ck(cudaStreamSynchronize(rk.stream), "bc end sync");
    });
    {
        U64 final_mm = 0ULL;
        for (int r = 0; r < W; ++r) {
            final_mm += static_cast<U64>(ranks[static_cast<Sz>(r)]->h_mismatch_pin[0]);
        }
        summary.action_mismatches = final_mm;
    }

    // Record exact multi-rank lockstep parity when testing DDP on 1 GPU.
    if (W > 1 && cfg.test_same_gpu) {
        auto compare_buf = [&](const float* b0, const float* br, Sz n, int d0, int dr) {
            std::vector<float> h0(n);
            std::vector<float> hr(n);
            ck(cudaSetDevice(d0), "bc cmp d0");
            ck(cudaMemcpy(h0.data(), b0, n * sizeof(float), cudaMemcpyDeviceToHost), "bc cmp h0");
            ck(cudaSetDevice(dr), "bc cmp dr");
            ck(cudaMemcpy(hr.data(), br, n * sizeof(float), cudaMemcpyDeviceToHost), "bc cmp hr");
            double mx = 0.0;
            for (Sz i = 0U; i < n; ++i) {
                const double diff =
                    std::fabs(static_cast<double>(h0[i]) - static_cast<double>(hr[i]));
                if (diff > mx) {
                    mx = diff;
                }
            }
            return std::pair<double, bool>{
                mx,
                std::memcmp(h0.data(), hr.data(), n * sizeof(float)) == 0
            };
        };

        double max_diff = 0.0;
        bool all_bit_eq = true;
        for (int r = 1; r < W; ++r) {
            const auto [da, ba] = compare_buf(
                ranks[0]->actor.master_f32,
                ranks[static_cast<Sz>(r)]->actor.master_f32,
                a_numel,
                ranks[0]->dev,
                ranks[static_cast<Sz>(r)]->dev
            );
            max_diff = std::max(max_diff, da);
            all_bit_eq = all_bit_eq && ba;
            const auto [dae, bae] = compare_buf(
                ranks[0]->actor.ema_f32,
                ranks[static_cast<Sz>(r)]->actor.ema_f32,
                a_numel,
                ranks[0]->dev,
                ranks[static_cast<Sz>(r)]->dev
            );
            max_diff = std::max(max_diff, dae);
            all_bit_eq = all_bit_eq && bae;
            if (cfg.train_privq) {
                const auto [dq, bq] = compare_buf(
                    ranks[0]->privq.master_f32,
                    ranks[static_cast<Sz>(r)]->privq.master_f32,
                    q_numel,
                    ranks[0]->dev,
                    ranks[static_cast<Sz>(r)]->dev
                );
                max_diff = std::max(max_diff, dq);
                all_bit_eq = all_bit_eq && bq;
                const auto [dqe, bqe] = compare_buf(
                    ranks[0]->privq.ema_f32,
                    ranks[static_cast<Sz>(r)]->privq.ema_f32,
                    q_numel,
                    ranks[0]->dev,
                    ranks[static_cast<Sz>(r)]->dev
                );
                max_diff = std::max(max_diff, dqe);
                all_bit_eq = all_bit_eq && bqe;
            }
        }
        g_last_ddp_max_abs_diff.store(max_diff, std::memory_order_relaxed);
        g_last_ddp_bit_identical.store(all_bit_eq, std::memory_order_relaxed);
    }

    if (!has_val) {
        summary.best_val_ce = 0.0;
    }
    if (!has_best_q) {
        summary.best_val_q_ce = 0.0;
    }

    const double total_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    summary.decisions_per_sec =
        (total_sec > 1.0e-6) ? (static_cast<double>(summary.decisions_seen) / total_sec) : 0.0;

    save_bc_latest_and_ema(
        *ranks[0],
        cfg,
        a_arch_name,
        q_arch_name,
        summary.steps_done,
        summary.decisions_seen
    );
    summary.final_actor_ckpt = cfg.out_dir + "/actor.ema.safetensors";
    if (cfg.train_privq) {
        summary.final_privq_ckpt = cfg.out_dir + "/privq.ema.safetensors";
    }
    return summary;
}

V72BcSummary run_v72_bc_ddp(const V72BcConfig& cfg) {
    BcTrainerContext ctx(cfg);
    for (int ep = 0; ep < ctx.n_epochs && !ctx.stop_requested; ++ep) {
        BcEpochStream ep_stream(
            ctx.manifest.ptr,
            cfg,
            ep,
            ctx.global_mb,
            ctx.eff_chunk_dec,
            ctx.eff_reservoir
        );
        if (cfg.max_steps == 0ULL || ctx.step < cfg.max_steps) {
            (void)ep_stream.prime_next_batch(ctx, 0);
        }
        for (;;) {
            if (cfg.max_steps > 0ULL && ctx.step >= cfg.max_steps) {
                ctx.stop_requested = true;
                break;
            }
            if (!ep_stream.has_primed) {
                if (!ep_stream.prime_next_batch(ctx, 0)) {
                    break;
                }
            }

            int actual_mbs = 0;
            U64 step_decs = 0ULL;
            int last_consumed_slot = 0;
            ctx.zero_rank_grads();
            for (int mb = 0; mb < ctx.ga; ++mb) {
                if (!ep_stream.has_primed) {
                    break;
                }
                const int cur_slot = ep_stream.primed_slot;
                const Sz cur_got = ep_stream.primed_got;
                ep_stream.has_primed = false;
                last_consumed_slot = cur_slot;
                ++actual_mbs;
                step_decs += static_cast<U64>(cur_got);
                ctx.sync_slot_meta(cur_slot);
                ctx.run_rank_microbatch_step(cur_slot);
                if (mb + 1 < ctx.ga) {
                    (void)ep_stream.prime_next_batch(ctx, cur_slot ^ 1);
                }
            }
            if (actual_mbs == 0) {
                break;
            }
            ctx.optimizer_step();
            ctx.summary.steps_done = ctx.step;
            ctx.summary.decisions_seen += step_decs;
            ctx.decs_since_log += step_decs;

            const bool is_last = (cfg.max_steps > 0ULL && ctx.step >= cfg.max_steps);
            const bool want_val =
                (ctx.msum.val_count > 0U && cfg.val_every > 0ULL &&
                 ((ctx.step % cfg.val_every) == 0ULL || is_last));
            const bool want_log =
                (ctx.step == 1ULL || is_last || want_val ||
                 (cfg.log_every > 0ULL && (ctx.step % cfg.log_every) == 0ULL));
            const bool want_save = (cfg.save_every > 0ULL && (ctx.step % cfg.save_every) == 0ULL);

            if (actual_mbs == ctx.ga && !is_last && !want_log && !want_val && !want_save) {
                (void)ep_stream.prime_next_batch(ctx, last_consumed_slot ^ 1);
            }
            ctx.log_and_maybe_validate(ep, actual_mbs, want_log, want_val);
            if (want_save) {
                save_bc_latest_and_ema(
                    *ctx.ranks[0],
                    cfg,
                    ctx.a_arch_name,
                    ctx.q_arch_name,
                    ctx.step,
                    ctx.summary.decisions_seen
                );
            }
            if (actual_mbs < ctx.ga) {
                break;
            }
        }
    }
    return ctx.finalize();
}

#endif

}  // namespace hydra3::v72
