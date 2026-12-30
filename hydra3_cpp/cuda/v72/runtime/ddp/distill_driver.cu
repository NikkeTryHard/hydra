#include "distill_internal.hpp"

namespace hydra3::v72::ddp {

V72DistillSummary run_stage1_distill_ddp(const V72DistillConfig& cfg, bool test_same_gpu) {
    const int W = std::max(1, cfg.gpus);
    if (W == 1 && !test_same_gpu) {
        return run_v72_stage1_distill(cfg);
    }
    if (cfg.teacher_type == "v72") {
        throw std::invalid_argument(
            "run_v72_stage1_distill_ddp: teacher_type=v72 is only supported on gpus=1"
        );
    }
    std::filesystem::create_directories(cfg.out_dir);

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage1_distill_ddp: load_tables failed: " + tbl_err);
    }
    const V72ModelConfig mcfg = make_distill_cfg_ddp(cfg);

    std::vector<int> devs(static_cast<Sz>(W), 0);
    if (!test_same_gpu) {
        for (int r = 0; r < W; ++r) {
            devs[static_cast<Sz>(r)] = r;
        }
    }

    hydra3::v71::V71DdpCollective ddp;
    if (test_same_gpu) {
        ddp.init_test_host_only(devs);
    } else {
        ddp.init(devs, {}, 0);  // auto-max NV6 bandwidth (override via HYDRA3_NCCL_CTAS)
    }

    std::vector<std::unique_ptr<DistillRankCtx>> ctxs(static_cast<Sz>(W));
    for (int r = 0; r < W; ++r) {
        ctxs[static_cast<Sz>(r)] = std::make_unique<DistillRankCtx>();
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        ctxs[static_cast<Sz>(r)]->init(r, devs[static_cast<Sz>(r)], cfg, mcfg, tables_owner.view);
    });

    std::vector<void*> weight_bufs(static_cast<Sz>(W));
    std::vector<float*> grad_bufs(static_cast<Sz>(W));
    std::vector<cudaStream_t> streams(static_cast<Sz>(W));
    const Sz total_numel = ctxs[0]->student.total_numel;
    for (int r = 0; r < W; ++r) {
        weight_bufs[static_cast<Sz>(r)] = ctxs[static_cast<Sz>(r)]->student.master_f32;
        grad_bufs[static_cast<Sz>(r)] = ctxs[static_cast<Sz>(r)]->student.grad_f32;
        streams[static_cast<Sz>(r)] = ctxs[static_cast<Sz>(r)]->stream;
    }

    // Broadcast rank 0 initial weights -> all ranks so every rank starts bit-identical
    ddp.broadcast_bytes(weight_bufs, total_numel * sizeof(float), 0, streams);
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& c = *ctxs[static_cast<Sz>(r)];
        c.student.refresh_hyperball_radii(c.stream);
        c.student.sync_bf16_from_f32(c.stream);
        ck(cudaMemcpyAsync(
               c.student.ema_f32,
               c.student.master_f32,
               total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               c.stream
           ),
           "ddp sync init ema");
        ck(cudaStreamSynchronize(c.stream), "ddp init sync");
    });

    const int B = cfg.games;
    const float inv_ga_w = 1.0F / (static_cast<float>(cfg.grad_accum) * static_cast<float>(W));
    const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;

    const int dist_ev_stride = mcfg.effective_max_events();
    auto encode_and_teacher = [&](DistillRankCtx& c, int& out_tc, int& out_evlen, bool full_v72) {
        if (full_v72) {
            mahcu::PacketV72DenseViews pv{};
            pv.tok_v71_bf16 = c.tok71_bf16;
            pv.desc_i8 = c.desc_dense;
            pv.tok_v72_pub_bf16 = c.tok72_pub;
            pv.events_u32 = mcfg.enable_event_gru ? c.events_u32 : nullptr;
            pv.event_lens = mcfg.enable_event_gru ? c.ev_lens : nullptr;
            pv.tok_v72_priv_bf16 = mcfg.is_priv_qcritic ? c.tok72_priv : nullptr;
            pv.b1_cd1_4x37 = c.b1_counts;
            pv.b1_row_sums_4 = c.b1_rows;
            pv.b1_col_sums_37 = c.b1_cols;
            pv.b2_wait_u64 = c.b2_wait_u64;
            pv.b2_danger_u64 = c.b2_danger_u64;
            pv.max_events = dist_ev_stride;
            pv.enable_s3_equiv = mcfg.enable_s3_equiv;
            c.batch->encode_packet_v72_dense_async(pv, c.stream);
        } else {
            mahcu::PacketV71DenseViews v71v{};
            v71v.tokens_bf16 = c.tok71_bf16;
            v71v.desc_i8 = c.desc_dense;
            c.batch->encode_packet_v71_dense_async(v71v, c.stream);
        }
        ck(cudaMemsetAsync(c.d_tc, 0, 2U * sizeof(U32), c.stream), "ddp zero tc");
        ck(launch_v72_ddp_compact_desc(
               {c.desc_dense,
                (full_v72 && mcfg.enable_event_gru) ? c.ev_lens : nullptr,
                c.desc_compact,
                c.offsets,
                c.lc,
                c.d_tc,
                B,
                c.cap_cands},
               c.stream
           ),
           "ddp dist compact desc");
        const Sz n71 = static_cast<Sz>(B) * 39U * 64U;
        ck(launch_v72_ddp_bf16_to_f32(c.tok71_bf16, c.tok71_f32, n71, c.stream),
           "ddp dist bf16_to_f32");
        if (full_v72) {
            ck(launch_v72_ddp_unpack_b2_wait_danger(
                   c.b2_wait_u64,
                   c.b2_danger_u64,
                   c.b2_wait,
                   c.b2_danger,
                   B,
                   c.stream
               ),
               "ddp dist unpack b2");
        }
        ck(cudaMemcpyAsync(c.h_tc_pin, c.d_tc, 2U * sizeof(U32), cudaMemcpyDeviceToHost, c.stream),
           "ddp d2h tc2");
        ck(cudaStreamSynchronize(c.stream), "ddp sync tc2");
        out_tc = static_cast<int>(std::min<U32>(c.h_tc_pin[0], c.cap_cands));
        out_evlen = std::min<int>(dist_ev_stride, static_cast<int>(c.h_tc_pin[1]));
        if (out_tc <= 0) {
            return;
        }
        hydra3::v71::V71ForwardInputs tin{};
        tin.tokens_f32 = c.tok71_f32;
        tin.desc_i8 = c.desc_compact;
        tin.offsets = c.offsets;
        tin.legal_count = c.lc;
        tin.batch = B;
        tin.total_cands = out_tc;
        tin.cand_cap = out_tc;
        tin.run_value_hl = false;  // v7.1 public actors never train critic.out_hl
        tin.run_belief_b12 = false;
        tin.run_belief_b3 = false;
        tin.expect_backward = false;
        tin.run_critic = full_v72;
        hydra3::v71::V71ForwardOutputs tout{};
        tout.logits_out = c.t_logits;
        tout.value_4c_out = full_v72 ? c.t_v4c : nullptr;
        tout.value_hl_out = nullptr;
        c.teacher_runner->forward(*c.teacher, *c.teacher_ws, tin, tout, c.stream);
        if (full_v72) {
            ck(launch_v72_ddp_teacher_soft_rank4(c.t_v4c, c.rank4_soft_tgt, B, c.stream),
               "ddp dist teacher soft rank4");
        }
    };

    // Warmup all ranks in parallel
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& c = *ctxs[static_cast<Sz>(r)];
        for (int w = 0; w < cfg.warmup_ticks; ++w) {
            int tc = 0;
            int dummy_ev = 0;
            encode_and_teacher(c, tc, dummy_ev, false);
            if (tc <= 0) {
                c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                continue;
            }
            ++c.rng_tick;
            launch_v72_logsoftmax_sample(
                {B,
                 inv_tau,
                 c.rng_tick,
                 cfg.seed,
                 make_v72_rng_stream(V72RngDomain::DistillTeacher, r, 0)},
                {c.t_logits, c.desc_compact, c.offsets, c.lc, nullptr, nullptr, c.actions, nullptr},
                c.stream
            );
            c.batch->step_cohort_async(c.actions, c.stream, true);
            c.batch->reset_done_lanes_async(c.next_epoch_seed(), c.stream);
            ++c.tick_count;
        }
    });

    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[distill-v72-ddp] backend=%s gpus=%d arch=%s params=%zu games/gpu=%d grad_accum=%d "
        "steps=%d\n",
        ddp.backend_name(),
        W,
        cfg.arch.c_str(),
        total_numel,
        B,
        cfg.grad_accum,
        cfg.steps
    );

    V72DistillSummary summary{};
    const auto t_start = std::chrono::steady_clock::now();

    for (int step = 1; step <= cfg.steps; ++step) {
        // 1. Parallel forward + backward across all W ranks (each scales loss by 1/(grad_accum*W))
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& c = *ctxs[static_cast<Sz>(r)];
            c.student.zero_grad(c.stream);
            ck(cudaMemsetAsync(c.loss7, 0, 7U * sizeof(float), c.stream), "ddp zero l7");
            for (int mb = 0; mb < cfg.grad_accum; ++mb) {
                if (cfg.reset_every_ticks > 0 && c.tick_count >= cfg.reset_every_ticks) {
                    c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                    c.tick_count = 0;
                }
                int tc = 0;
                int active_evlen = 0;
                encode_and_teacher(c, tc, active_evlen, true);
                if (tc <= 0) {
                    c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                    c.tick_count = 0;
                    encode_and_teacher(c, tc, active_evlen, true);
                }
                V72ForwardInput fin{};
                fin.batch = B;
                fin.total_cands = tc;
                fin.tokens_bf16 = reinterpret_cast<const Bf16*>(
                    mcfg.is_priv_qcritic ? c.tok72_priv : c.tok72_pub
                );
                fin.desc_i8 = c.desc_compact;
                fin.offsets = c.offsets;
                fin.legal_count = c.lc;
                fin.events_u32 =
                    (mcfg.enable_event_gru && active_evlen > 0) ? c.events_u32 : nullptr;
                fin.event_lens = (mcfg.enable_event_gru && active_evlen > 0) ? c.ev_lens : nullptr;
                fin.event_seq_len = mcfg.enable_event_gru ? active_evlen : 0;
                fin.event_stride = mcfg.enable_event_gru ? dist_ev_stride : 0;
                fin.cd1_row_sums_4 = c.b1_rows;
                fin.cd1_col_sums_37 = c.b1_cols;

                V72ForwardOutput fout{};
                v72_model_forward(c.student, c.ws, fin, fout, true, c.stream);

                V72LossTargets tgt{};
                if (!mcfg.is_priv_qcritic) {
                    tgt.teacher_logits = c.t_logits;
                    tgt.distill_temp = cfg.distill_temp;
                    tgt.distill_weight = inv_ga_w;
                    tgt.b1_target_counts = c.b1_counts;
                    tgt.b1_weight = cfg.b1_weight * inv_ga_w;
                    tgt.b2_wait_targets = c.b2_wait;
                    tgt.b2_wait_weight = cfg.b2_weight * inv_ga_w;
                    tgt.b2_danger_targets = c.b2_danger;
                    tgt.b2_danger_weight = cfg.b2_weight * inv_ga_w;
                } else {
                    tgt.q_targets = c.t_logits;
                    tgt.q_weight = inv_ga_w;
                }
                tgt.rank4_soft_targets = c.rank4_soft_tgt;
                tgt.rank4_weight = cfg.rank4_weight * inv_ga_w;
                tgt.hlgauss_targets = nullptr;
                tgt.hlgauss_weight = 0.0F;
                v72_model_backward_and_loss(c.student, c.ws, fin, tgt, c.loss7, c.stream);

                for (int rs = 0; rs < cfg.rollout_stride; ++rs) {
                    if (rs > 0) {
                        int tc2 = 0;
                        int dummy_ev = 0;
                        encode_and_teacher(c, tc2, dummy_ev, false);
                        if (tc2 <= 0) {
                            c.batch->reset_with_epoch_async(c.next_epoch_seed(), c.stream);
                            c.tick_count = 0;
                            break;
                        }
                    }
                    ++c.rng_tick;
                    launch_v72_logsoftmax_sample(
                        {B,
                         inv_tau,
                         c.rng_tick,
                         cfg.seed,
                         make_v72_rng_stream(V72RngDomain::DistillTeacher, r, 0)},
                        {c.t_logits,
                         c.desc_compact,
                         c.offsets,
                         c.lc,
                         nullptr,
                         nullptr,
                         c.actions,
                         nullptr},
                        c.stream
                    );
                    c.batch->step_cohort_async(c.actions, c.stream, true);
                    c.batch->reset_done_lanes_async(c.next_epoch_seed(), c.stream);
                    ++c.tick_count;
                }
            }
        });

        // 2. Async NCCL AllReduceSum of averaged FP32 gradients across all W GPUs
        ddp.allreduce_sum_f32(grad_bufs, total_numel, streams);

        // 3. Synchronized deterministic optimizer + EMA step on every rank
        V72OptConfig ocfg{};
        ocfg.lr_muon =
            cosine_lr_ddp(cfg.lr_muon, cfg.min_lr_ratio, step, cfg.warmup_steps, cfg.steps);
        ocfg.lr_adamw =
            cosine_lr_ddp(cfg.lr_adamw, cfg.min_lr_ratio, step, cfg.warmup_steps, cfg.steps);
        ocfg.max_grad_norm = cfg.max_grad_norm;
        ocfg.bf16_ns = cfg.bf16_ns;
        ocfg.step_idx = step;
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& c = *ctxs[static_cast<Sz>(r)];
            v72_model_optimizer_step(c.student, c.opt, c.ws, ocfg, c.stream);
            c.student.update_ema(cfg.ema_beta, c.stream);
        });

        summary.total_states +=
            static_cast<U64>(B) * static_cast<U64>(cfg.grad_accum) * static_cast<U64>(W);
        summary.steps_done = step;

        const bool want_log =
            (step == 1 || step == cfg.steps || (cfg.log_every > 0 && (step % cfg.log_every) == 0));
        if (want_log) {
            for (int r = 0; r < W; ++r) {
                auto& cr = *ctxs[static_cast<Sz>(r)];
                ck(cudaSetDevice(cr.dev), "ddp log dev");
                ck(cudaMemcpyAsync(
                       cr.h_loss_pin,
                       cr.loss7,
                       7U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       cr.stream
                   ),
                   "ddp d2h loss");
            }
            double loss7_sum[7] = {};
            for (int r = 0; r < W; ++r) {
                auto& cr = *ctxs[static_cast<Sz>(r)];
                ck(cudaSetDevice(cr.dev), "ddp log sync dev");
                ck(cudaStreamSynchronize(cr.stream), "ddp sync log");
                for (int k = 0; k < 7; ++k) {
                    loss7_sum[k] += static_cast<double>(cr.h_loss_pin[k]);
                }
            }
            ck(cudaSetDevice(ctxs[0]->dev), "ddp log restore dev");
            // Each rank scales per-microbatch distill/Q losses by inv_ga_w = 1 / (grad_accum * W),
            // so summing loss7[0] across all W ranks yields the exact global mean KL.
            // Slot 1 stores raw agreement count for actor distill (divided by W * B * grad_accum)
            // and inv_ga_w-weighted MSE for PrivQCritic distill (summed across W ranks).
            const float kl = static_cast<float>(loss7_sum[0]);
            const float agree = mcfg.is_priv_qcritic
                ? static_cast<float>(loss7_sum[1])
                : static_cast<float>(
                      loss7_sum[1] /
                      static_cast<double>(
                          static_cast<Sz>(W) * static_cast<Sz>(B) * static_cast<Sz>(cfg.grad_accum)
                      )
                  );
            if (step == 1) {
                summary.first_kl = kl;
                summary.first_agree = agree;
            }
            summary.last_kl = kl;
            summary.last_agree = agree;
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            summary.states_per_sec =
                (sec > 1.0e-6) ? (static_cast<double>(summary.total_states) / sec) : 0.0;
            std::printf(
                "[ddp step %4d/%d] kl=%.4f agree=%.3f lr_m=%.2e %.0f st/s (%dxGPU)\n",
                step,
                cfg.steps,
                kl,
                agree,
                ocfg.lr_muon,
                summary.states_per_sec,
                W
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"step\":" << step << ",\"gpus\":" << W
                     << ",\"states\":" << summary.total_states << ",\"kl\":" << kl
                     << ",\"agree\":" << agree << ",\"lr_muon\":" << ocfg.lr_muon
                     << ",\"states_per_sec\":" << summary.states_per_sec << "}\n";
                logf.flush();
            }
        }
        if (cfg.save_every > 0 && (step % cfg.save_every) == 0) {
            ck(cudaSetDevice(ctxs[0]->dev), "ddp save dev");
            ck(cudaStreamSynchronize(ctxs[0]->stream), "ddp sync save");
            V72CkptMetaInfo minfo{};
            minfo.arch = cfg.arch;
            minfo.utility_mode = "distill";
            minfo.gen = step;
            minfo.total_decisions = summary.total_states;
            minfo.wire_cols = mcfg.wire_width;
            minfo.privq_factorization_a = false;
            minfo.is_ema = false;
            minfo.ema_kind = "latest";
            const auto meta_lat = build_v72_ckpt_metadata(minfo);
            ctxs[0]
                ->student.save_safetensors(cfg.out_dir + "/latest.safetensors", false, &meta_lat);
            minfo.is_ema = true;
            minfo.ema_kind = "ema";
            const auto meta_ema = build_v72_ckpt_metadata(minfo);
            ctxs[0]->student.save_safetensors(
                cfg.out_dir + "/latest.ema.safetensors",
                true,
                &meta_ema
            );
        }
    }

    run_ranks(devs, test_same_gpu, [&](int r) {
        ck(cudaStreamSynchronize(ctxs[static_cast<Sz>(r)]->stream), "ddp end sync");
    });
    ck(cudaSetDevice(ctxs[0]->dev), "ddp end dev");
    {
        V72CkptMetaInfo minfo{};
        minfo.arch = cfg.arch;
        minfo.utility_mode = "distill";
        minfo.gen = summary.steps_done;
        minfo.total_decisions = summary.total_states;
        minfo.wire_cols = mcfg.wire_width;
        minfo.privq_factorization_a = false;
        minfo.is_ema = false;
        minfo.ema_kind = "latest";
        const auto meta_lat = build_v72_ckpt_metadata(minfo);
        ctxs[0]->student.save_safetensors(cfg.out_dir + "/latest.safetensors", false, &meta_lat);
        minfo.is_ema = true;
        minfo.ema_kind = "ema";
        const auto meta_ema = build_v72_ckpt_metadata(minfo);
        ctxs[0]->student.save_safetensors(cfg.out_dir + "/latest.ema.safetensors", true, &meta_ema);
    }
    return summary;
}

}  // namespace hydra3::v72::ddp
