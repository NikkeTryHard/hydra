#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/wall.hpp"
#include "v72_distill_buffers.cuh"
#include "v72_distill_detail.cuh"
#include "v72_rl_common.cuh"

namespace hydra3::v72 {

V72DistillSummary run_v72_stage1_distill(const V72DistillConfig& cfg) {
    if (cfg.games <= 0 || cfg.steps <= 0 || cfg.grad_accum <= 0) {
        throw std::invalid_argument("run_v72_stage1_distill: games/steps/grad_accum must be > 0");
    }
    std::filesystem::create_directories(cfg.out_dir);

    // 1. Load MahCu lookup tables & spin up GPU self-play cohort
    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage1_distill: load_tables failed: " + tbl_err);
    }
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, cfg.games, cfg.seed, false);

    // 2. Load frozen teacher (v7.1.1 Champion for Stage 1 OR v7.2-54M for Phase 4 v7.2-Fast distill)
    const bool teacher_is_v72 = (cfg.teacher_type == "v72");
    const int B = cfg.games;
    const int cap_cands = B * 64;

    std::unique_ptr<hydra3::v71::V71PolicyParams> teacher71;
    std::unique_ptr<hydra3::v71::V71ForwardWorkspace> teacher71_ws;
    hydra3::v71::V71PolicyRunner teacher_runner;

    V72ModelConfig t72_cfg{};
    std::unique_ptr<V72ModelParams> teacher72;
    std::unique_ptr<V72ModelWorkspace> teacher72_ws;

    if (!teacher_is_v72) {
        const auto t_prec = cfg.teacher_fp32 ? hydra3::v71::PrecisionMode::Fp32
                                             : hydra3::v71::PrecisionMode::Bf16Sr;
        if (cfg.teacher_ckpt == "__synthetic__") {
            hydra3::v71::V71ModelConfig tcfg{};
            teacher71 = std::make_unique<hydra3::v71::V71PolicyParams>(tcfg, t_prec);
            teacher71->init_seeded(cfg.seed + 17ULL);
            if (t_prec == hydra3::v71::PrecisionMode::Bf16Sr) {
                teacher71->sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
            }
        } else {
            if (cfg.teacher_ckpt.empty()) {
                throw std::invalid_argument("run_v72_stage1_distill: --teacher is required");
            }
            teacher71 = hydra3::v71::load_v71_checkpoint_new(cfg.teacher_ckpt, t_prec);
        }
        teacher71_ws = std::make_unique<hydra3::v71::V71ForwardWorkspace>(
            teacher71->config(),
            B,
            cap_cands,
            t_prec,
            t_prec == hydra3::v71::PrecisionMode::Bf16Sr
        );
    } else {
        t72_cfg = v72_actor_config_from_name(cfg.teacher_arch);
        teacher72 = std::make_unique<V72ModelParams>();
        teacher72->allocate_and_init(t72_cfg, cfg.seed + 17ULL, false);
        if (!cfg.teacher_ckpt.empty() && cfg.teacher_ckpt != "__synthetic__") {
            teacher72->load_safetensors(cfg.teacher_ckpt, false);
        }
        teacher72_ws = std::make_unique<V72ModelWorkspace>();
        teacher72_ws->allocate(t72_cfg, B, cap_cands, true);
    }

    // 3. Allocate v7.2 student model, workspace, optimizer
    const V72ModelConfig mcfg = detail::make_v72_distill_model_cfg(cfg);
    V72ModelParams student;
    student.allocate_and_init(mcfg, cfg.seed + 101ULL, true);
    if (!cfg.resume_ckpt.empty()) {
        student.load_safetensors(cfg.resume_ckpt, false);
    }
    V72ModelWorkspace ws;
    ws.allocate(mcfg, B, cap_cands);
    V72OptState opt;
    opt.allocate(student);

    DistillBuffers buf;
    buf.allocate(B, mcfg.is_priv_qcritic);
    detail::ScopedCudaStream stream_guard;
    stream_guard.create("distill stream");
    const cudaStream_t stream = stream_guard.get();
    // Synchronize the active stream before destroying stream_guard and freeing pinned host buffers.
    detail::ScopedStreamSyncGuard stream_sync_guard(stream);

    U64 reset_epoch = 1ULL;
    auto next_epoch_seed = [&]() noexcept -> U64 {
        const U64 e = reset_epoch++;
        return mahcu::mix_u64(
            mahcu::mix_u64(cfg.seed) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0xD1571110ULL)
        );
    };
    auto reset_cohort = [&]() {
        batch.reset_with_epoch_async(next_epoch_seed(), stream);
    };
    reset_cohort();

    const bool need_events = mcfg.enable_event_gru || (teacher_is_v72 && t72_cfg.enable_event_gru);
    const float* active_teacher_logits = buf.teacher_logits;
    int active_evlen = 0;
    U64 rng_tick = 0ULL;
    auto encode_and_teacher_fwd = [&](int& out_tc, bool full_v72) {
        if (full_v72 || teacher_is_v72) {
            mahcu::PacketV72DenseViews pv{};
            pv.tok_v71_bf16 = buf.tok71_bf16;
            pv.desc_i8 = buf.desc_dense;
            pv.tok_v72_pub_bf16 = buf.tok72_pub_bf16;
            pv.events_u32 = need_events ? buf.events_u32 : nullptr;
            pv.event_lens = need_events ? buf.event_lens : nullptr;
            pv.tok_v72_priv_bf16 =
                (full_v72 && mcfg.is_priv_qcritic) ? buf.tok72_priv_bf16 : nullptr;
            pv.b1_cd1_4x37 = full_v72 ? buf.b1_counts : nullptr;
            pv.b1_row_sums_4 = full_v72 ? buf.b1_rows : nullptr;
            pv.b1_col_sums_37 = full_v72 ? buf.b1_cols : nullptr;
            pv.b2_wait_u64 = full_v72 ? buf.b2_wait_u64 : nullptr;
            pv.b2_danger_u64 = full_v72 ? buf.b2_danger_u64 : nullptr;
            batch.encode_packet_v72_dense_async(pv, stream);
        } else {
            mahcu::PacketV71DenseViews v71v{};
            v71v.tokens_bf16 = buf.tok71_bf16;
            v71v.desc_i8 = buf.desc_dense;
            batch.encode_packet_v71_dense_async(v71v, stream);
        }

        ck(cudaMemsetAsync(buf.d_total_cands, 0, 2U * sizeof(U32), stream), "zero tc2");
        const unsigned int blk_comp = static_cast<unsigned int>((B + 3) / 4);
        v72_compact_dense_desc_kernel<<<blk_comp, 128U, 0U, stream>>>(
            buf.desc_dense,
            ((full_v72 || teacher_is_v72) && need_events) ? buf.event_lens : nullptr,
            buf.desc_compact,
            buf.offsets,
            buf.lc,
            buf.d_total_cands,
            B,
            buf.cap_cands
        );

        if (!teacher_is_v72) {
            const Sz n71 = static_cast<Sz>(B) * 39U * 64U;
            v72_bf16_u16_to_f32_kernel<<<
                static_cast<unsigned int>(((n71 + 7U) / 8U + 255U) / 256U),
                256U,
                0U,
                stream>>>(buf.tok71_bf16, buf.tok71_f32, n71);
        }
        if (full_v72) {
            v72_unpack_b2_wait_danger_kernel<<<
                static_cast<unsigned int>((B * 102 + 255) / 256),
                256U,
                0U,
                stream>>>(buf.b2_wait_u64, buf.b2_danger_u64, buf.b2_wait, buf.b2_danger, B);
        }

        ck(cudaMemcpyAsync(
               buf.h_tc_pinned,
               buf.d_total_cands,
               2U * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h tc2");
        ck(cudaStreamSynchronize(stream), "sync tc2");
        out_tc = static_cast<int>(std::min<U32>(buf.h_tc_pinned[0], buf.cap_cands));
        active_evlen = std::min<int>(kV72MaxEvents, static_cast<int>(buf.h_tc_pinned[1]));
        if (out_tc <= 0) {
            return;
        }

        if (!teacher_is_v72) {
            hydra3::v71::V71ForwardInputs tin{};
            tin.tokens_f32 = buf.tok71_f32;
            tin.desc_i8 = buf.desc_compact;
            tin.offsets = buf.offsets;
            tin.legal_count = buf.lc;
            tin.batch = B;
            tin.total_cands = out_tc;
            tin.cand_cap = out_tc;
            tin.run_value_hl = false;  // v7.1 public actors never train critic.out_hl
            tin.run_belief_b12 = false;
            tin.run_belief_b3 = false;
            tin.expect_backward = false;
            tin.run_critic = full_v72;

            hydra3::v71::V71ForwardOutputs tout{};
            tout.logits_out = buf.teacher_logits;
            tout.value_4c_out = full_v72 ? buf.teacher_val4c : nullptr;
            tout.value_hl_out = nullptr;
            teacher_runner.forward(*teacher71, *teacher71_ws, tin, tout, stream);
            active_teacher_logits = buf.teacher_logits;

            if (full_v72) {
                v72_teacher_v71_soft_rank4_kernel<<<
                    static_cast<unsigned int>((B + 255) / 256),
                    256U,
                    0U,
                    stream>>>(buf.teacher_val4c, buf.rank4_soft_tgt, B);
            }
        } else {
            V72ForwardInput tin72{};
            tin72.batch = B;
            tin72.total_cands = out_tc;
            tin72.tokens_bf16 = reinterpret_cast<const Bf16*>(buf.tok72_pub_bf16);
            tin72.desc_i8 = buf.desc_compact;
            tin72.offsets = buf.offsets;
            tin72.legal_count = buf.lc;
            tin72.events_u32 =
                (t72_cfg.enable_event_gru && active_evlen > 0) ? buf.events_u32 : nullptr;
            tin72.event_lens =
                (t72_cfg.enable_event_gru && active_evlen > 0) ? buf.event_lens : nullptr;
            tin72.event_seq_len = t72_cfg.enable_event_gru ? active_evlen : 0;
            tin72.event_stride = t72_cfg.enable_event_gru ? kV72MaxEvents : 0;
            tin72.skip_value_head = !full_v72;
            tin72.skip_belief_heads = true;
            V72ForwardOutput tout72{};
            v72_model_forward(*teacher72, *teacher72_ws, tin72, tout72, false, stream);
            active_teacher_logits = tout72.action_logits;
            if (full_v72) {
                v72_teacher_v72_soft_targets_kernel<<<
                    static_cast<unsigned int>((B + 255) / 256),
                    256U,
                    0U,
                    stream>>>(
                    tout72.rank4_logits,
                    tout72.hlgauss_logits,
                    buf.rank4_soft_tgt,
                    buf.hlgauss_tgt,
                    B
                );
            }
        }
    };

    auto step_env = [&]() {
        ++rng_tick;
        const float inv_tau = (cfg.rollout_temp > 1.0e-4F) ? (1.0F / cfg.rollout_temp) : 0.0F;
        v72_sample_teacher_action_kernel<<<
            static_cast<unsigned int>((B + 255) / 256),
            256U,
            0U,
            stream>>>(
            {active_teacher_logits,
             buf.desc_compact,
             buf.offsets,
             buf.lc,
             buf.actions,
             B,
             inv_tau,
             rng_tick,
             cfg.seed,
             make_v72_rng_stream(V72RngDomain::DistillTeacher, 0, 0)}
        );
        batch.step_cohort_async(buf.actions, stream, true);
        batch.reset_done_lanes_async(next_epoch_seed(), stream);
    };

    // Warmup rollout ticks so initial batch spans diverse board turns
    int tick_count = 0;
    for (int w = 0; w < cfg.warmup_ticks; ++w) {
        int tc = 0;
        encode_and_teacher_fwd(tc, false);
        if (tc <= 0) {
            reset_cohort();
            continue;
        }
        step_env();
        ++tick_count;
    }

    std::ofstream logf(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[distill-v72] arch=%s params=%zu games=%d grad_accum=%d steps=%d T=%.2f\n",
        cfg.arch.c_str(),
        student.total_numel,
        B,
        cfg.grad_accum,
        cfg.steps,
        cfg.distill_temp
    );

    V72DistillSummary summary{};
    const auto t_start = std::chrono::steady_clock::now();
    auto save_distill_ckpts = [&](int save_step) {
        V72CkptMetaInfo minfo{};
        minfo.arch = cfg.arch;
        minfo.utility_mode = "distill";
        minfo.gen = save_step;
        minfo.total_decisions = summary.total_states;
        minfo.wire_cols = mcfg.wire_width;
        minfo.privq_factorization_a = false;
        minfo.is_ema = false;
        const auto meta_latest = build_v72_ckpt_metadata(minfo);
        student.save_safetensors(cfg.out_dir + "/latest.safetensors", false, &meta_latest);
        minfo.is_ema = true;
        const auto meta_ema = build_v72_ckpt_metadata(minfo);
        student.save_safetensors(cfg.out_dir + "/latest.ema.safetensors", true, &meta_ema);
    };

    for (int step = 1; step <= cfg.steps; ++step) {
        student.zero_grad(stream);
        ck(cudaMemsetAsync(buf.loss_slots7, 0, 7U * sizeof(float), stream), "zero loss slots");

        const float inv_ga = 1.0F / static_cast<float>(cfg.grad_accum);
        for (int mb = 0; mb < cfg.grad_accum; ++mb) {
            if (cfg.reset_every_ticks > 0 && tick_count >= cfg.reset_every_ticks) {
                reset_cohort();
                tick_count = 0;
            }
            int tc = 0;
            encode_and_teacher_fwd(tc, true);
            if (tc <= 0) {
                reset_cohort();
                tick_count = 0;
                encode_and_teacher_fwd(tc, true);
            }

            V72ForwardInput fin{};
            fin.batch = B;
            fin.total_cands = tc;
            fin.tokens_bf16 = reinterpret_cast<const Bf16*>(
                mcfg.is_priv_qcritic ? buf.tok72_priv_bf16 : buf.tok72_pub_bf16
            );
            fin.desc_i8 = buf.desc_compact;
            fin.offsets = buf.offsets;
            fin.legal_count = buf.lc;
            fin.events_u32 = (mcfg.enable_event_gru && active_evlen > 0) ? buf.events_u32 : nullptr;
            fin.event_lens = (mcfg.enable_event_gru && active_evlen > 0) ? buf.event_lens : nullptr;
            fin.event_seq_len = mcfg.enable_event_gru ? active_evlen : 0;
            fin.event_stride = mcfg.enable_event_gru ? kV72MaxEvents : 0;
            fin.cd1_row_sums_4 = buf.b1_rows;
            fin.cd1_col_sums_37 = buf.b1_cols;

            V72ForwardOutput fout{};
            v72_model_forward(student, ws, fin, fout, true, stream);

            V72LossTargets tgt{};
            if (!mcfg.is_priv_qcritic) {
                tgt.teacher_logits = active_teacher_logits;
                tgt.distill_temp = cfg.distill_temp;
                tgt.distill_weight = inv_ga;
                tgt.b1_target_counts = buf.b1_counts;
                tgt.b1_weight = cfg.b1_weight * inv_ga;
                tgt.b2_wait_targets = buf.b2_wait;
                tgt.b2_wait_weight = cfg.b2_weight * inv_ga;
                tgt.b2_danger_targets = buf.b2_danger;
                tgt.b2_danger_weight = cfg.b2_weight * inv_ga;
            } else {
                tgt.q_targets = active_teacher_logits;
                tgt.q_weight = inv_ga;
            }
            tgt.rank4_soft_targets = buf.rank4_soft_tgt;
            tgt.rank4_weight = cfg.rank4_weight * inv_ga;
            tgt.hlgauss_targets = teacher_is_v72 ? buf.hlgauss_tgt : nullptr;
            tgt.hlgauss_weight = teacher_is_v72 ? (cfg.hlgauss_weight * inv_ga) : 0.0F;

            v72_model_backward_and_loss(student, ws, fin, tgt, buf.loss_slots7, stream);
            summary.total_states += static_cast<U64>(B);

            // Advance cohort by rollout_stride turns (fast v7.1-only policy forward on r > 0)
            for (int r = 0; r < cfg.rollout_stride; ++r) {
                if (r > 0) {
                    int tc2 = 0;
                    encode_and_teacher_fwd(tc2, false);
                    if (tc2 <= 0) {
                        reset_cohort();
                        tick_count = 0;
                        break;
                    }
                }
                step_env();
                ++tick_count;
            }
        }

        V72OptConfig ocfg{};
        ocfg.lr_muon = detail::rl_scheduled_lr(
            cfg.lr_muon,
            cfg.min_lr_ratio,
            step,
            cfg.warmup_steps,
            cfg.steps
        );
        ocfg.lr_adamw = detail::rl_scheduled_lr(
            cfg.lr_adamw,
            cfg.min_lr_ratio,
            step,
            cfg.warmup_steps,
            cfg.steps
        );
        ocfg.max_grad_norm = cfg.max_grad_norm;
        ocfg.bf16_ns = cfg.bf16_ns;
        ocfg.step_idx = step;
        v72_model_optimizer_step(student, opt, ws, ocfg, stream);
        student.update_ema(cfg.ema_beta, stream);
        summary.steps_done = step;

        const bool want_log =
            (step == 1 || step == cfg.steps || (cfg.log_every > 0 && (step % cfg.log_every) == 0));
        if (want_log) {
            ck(cudaMemcpyAsync(
                   buf.h_loss_pinned,
                   buf.loss_slots7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h losses");
            ck(cudaMemcpyAsync(
                   buf.h_gnorm_pinned,
                   opt.grad_norm_sq_dev,
                   4U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h gnorm");
            ck(cudaMemcpyAsync(
                   buf.h_nf_pinned,
                   opt.nonfinite_dev,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "d2h nf");
            ck(cudaStreamSynchronize(stream), "sync log");
            const float* ls = buf.h_loss_pinned;
            const float gnorm_tot = std::sqrt(std::max(0.0F, buf.h_gnorm_pinned[0]));
            const float gnorm_muon = std::sqrt(std::max(0.0F, buf.h_gnorm_pinned[1]));
            const float gnorm_adam = std::sqrt(std::max(0.0F, buf.h_gnorm_pinned[2]));
            const U32 nf_flag = *buf.h_nf_pinned;
            const float states_in_step = static_cast<float>(B * cfg.grad_accum);
            // ls[0] is already averaged over B*grad_accum via loss_scale = inv_ga / B
            const float kl = ls[0];
            const float agree = mcfg.is_priv_qcritic ? ls[1] : (ls[1] / states_in_step);
            const float rk4_denom = cfg.rank4_weight * (teacher_is_v72 ? 1.0F : 0.25F);
            const float rk4 = (rk4_denom > 0.0F) ? (ls[2] / rk4_denom) : 0.0F;
            const float b2w = (cfg.b2_weight > 0.0F) ? (ls[5] / cfg.b2_weight) : 0.0F;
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
                "[step %4d/%d] kl=%.4f agree=%.3f rk4=%.4f b2=%.4f gn=%.3g(m=%.2g,a=%.2g) nf=%u "
                "lr_m=%.2e %.0f st/s\n",
                step,
                cfg.steps,
                kl,
                agree,
                rk4,
                b2w,
                gnorm_tot,
                gnorm_muon,
                gnorm_adam,
                nf_flag,
                ocfg.lr_muon,
                summary.states_per_sec
            );
            std::fflush(stdout);
            if (logf) {
                logf << "{\"step\":" << step << ",\"states\":" << summary.total_states
                     << ",\"kl\":" << kl << ",\"agree\":" << agree << ",\"rk4\":" << rk4
                     << ",\"b2w\":" << b2w << ",\"gnorm\":" << gnorm_tot
                     << ",\"gnorm_muon\":" << gnorm_muon << ",\"gnorm_adam\":" << gnorm_adam
                     << ",\"nf\":" << nf_flag << ",\"lr_muon\":" << ocfg.lr_muon
                     << ",\"states_per_sec\":" << summary.states_per_sec << "}\n";
                logf.flush();
            }
        }

        if (cfg.save_every > 0 && (step % cfg.save_every) == 0) {
            ck(cudaStreamSynchronize(stream), "sync save");
            save_distill_ckpts(step);
        }
    }

    ck(cudaStreamSynchronize(stream), "sync end");
    save_distill_ckpts(summary.steps_done);
    return summary;
}

}  // namespace hydra3::v72
