#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "detail/l2_persist.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3 {

void PolicyTrainer::step_optimizer_bf16(
    PolicyParams& params,
    PolicyOptimState& optim,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    bool critic_only
) {
    kernels::launch_gradnorm_and_adamw_vec4(
        params.fp32_base(),
        optim.m_base(),
        optim.v_base(),
        optim.grad_base(),
        params.bf16_base(),
        optim.padded_numel(),
        opt_cfg.lr,
        opt_cfg.beta1,
        opt_cfg.beta2,
        opt_cfg.eps,
        opt_cfg.weight_decay,
        opt_cfg.max_grad_norm,
        optim.d_sum_sq(),
        optim.d_step_nonfinite(),
        optim.d_epoch_nonfinite(),
        optim.d_step_t(),
        stream,
        opt_cfg.min_lr,
        opt_cfg.warmup_steps,
        opt_cfg.total_steps,
        critic_only ? params.critic_param_offset() : 0U
    );
    if (critic_only) {
        return;
    }
    // Refresh the packed role table and scorer views directly from the updated
    // BF16 base weights.
    const auto& ids = params.ids();
    const auto& cfg = params.config();
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const bool fork_role =
        (aux_stream_ != nullptr) && (ev_fork_ != nullptr) && (ev_join_ != nullptr);
    if (fork_role) {
        cuda_check(cudaEventRecord(ev_fork_, stream), "opt role fork record");
        cuda_check(cudaStreamWaitEvent(aux_stream_, ev_fork_, 0), "opt role fork wait");
    }
    kernels::launch_build_role_table_bf16(
        params.bf16(ids.role_suit),
        params.bf16(ids.role_rank),
        params.bf16(ids.role_honor),
        params.bf16(ids.role_seat),
        params.bf16(ids.role_match),
        const_cast<__nv_bfloat16*>(params.role_table_bf16()),
        cfg.width,
        fork_role ? aux_stream_ : stream
    );
    kernels::launch_pack_scorer_weights_bf16(
        params.bf16(ids.desc_p0_w),
        params.bf16(ids.desc_kind),
        params.bf16(ids.desc_null_seat),
        params.bf16(ids.desc_null_tile),
        is_edit ? params.bf16(ids.edit0_w) : nullptr,
        is_edit,
        cfg.width,
        params.packed_bf16(),
        stream
    );
    if (use_fp8_) {
        params.sync_fp8_weights(stream);
    }
    if (fork_role) {
        cuda_check(cudaEventRecord(ev_join_, aux_stream_), "opt role join record");
        cuda_check(cudaStreamWaitEvent(stream, ev_join_, 0), "opt role join wait");
    }
}

void PolicyTrainer::step_optimizer_fp32(
    PolicyParams& params,
    PolicyOptimState& optim,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    bool critic_only
) {
    kernels::launch_gradnorm_and_adamw_vec4(
        params.fp32_base(),
        optim.m_base(),
        optim.v_base(),
        optim.grad_base(),
        params.bf16_base(),
        optim.padded_numel(),
        opt_cfg.lr,
        opt_cfg.beta1,
        opt_cfg.beta2,
        opt_cfg.eps,
        opt_cfg.weight_decay,
        opt_cfg.max_grad_norm,
        optim.d_sum_sq(),
        optim.d_step_nonfinite(),
        optim.d_epoch_nonfinite(),
        optim.d_step_t(),
        stream,
        opt_cfg.min_lr,
        opt_cfg.warmup_steps,
        opt_cfg.total_steps,
        critic_only ? params.critic_param_offset() : 0U
    );
    if (critic_only) {
        return;
    }
    params.sync_fp32_derived(stream);
}

TrainStepMetrics PolicyTrainer::download_metrics(
    const PolicyTrainWorkspace& ws,
    cudaStream_t stream
) {
    float h[6]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    cuda_check(
        cudaMemcpyAsync(h, ws.d_metrics6, sizeof(h), cudaMemcpyDeviceToHost, stream),
        "download_metrics memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_metrics sync");
    return TrainStepMetrics{h[0], h[1], h[2], h[3], h[4], h[5]};
}

// Minibatch trainer built on CUDA Graphs.

GraphedMinibatchTrainer::GraphedMinibatchTrainer(
    const ModelConfig& cfg,
    int batch_size,
    int cand_cap,
    bool enable_fp8
)
    : cfg_(cfg),
      batch_size_(batch_size),
      cand_cap_(cand_cap),
      ws_(cfg, batch_size, cand_cap, false, enable_fp8) {
    // Three 256-aligned candidate buckets for the Tensor Core GEMMs:
    // - Tier 0 holds 8,448 rows, which is 33 blocks of 256, and catches about 98% of
    //   trained-policy minibatches, whose mean is around 8,038.
    // - Tier 1 holds 9,216 rows, which is 36 blocks of 256, and catches more than
    //   99.9% of untrained-policy minibatches, whose mean is around 8,725.
    // - Tier 2 holds 12,288 rows, which is 48 blocks of 256, and handles outliers
    //   beyond 22 standard deviations with no drops.
    const auto align256 = [](int v) {
        return ((v + 255) / 256) * 256;
    };
    const int t0 = std::min(cand_cap_, align256(std::max(batch_size_ * 8 + batch_size_ / 4, 1024)));
    const int t1 = std::min(cand_cap_, align256(std::max(batch_size_ * 9, t0)));
    tier_caps_ = {t0, t1, cand_cap_};

    const auto B = static_cast<std::size_t>(batch_size_);
    const auto N = static_cast<std::size_t>(cand_cap_);
    const std::size_t tok_elems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

    ArenaPlanner p;
    const std::size_t o_cur = p.reserve<std::uint32_t>(1U);
    const std::size_t o_tok = p.reserve<std::uint16_t>(B * tok_elems);
    const std::size_t o_desc = p.reserve<std::int8_t>(N * static_cast<std::size_t>(kActionWidth));
    const std::size_t o_off = p.reserve<std::uint32_t>(B);
    const std::size_t o_lc = p.reserve<std::uint8_t>(B);
    const std::size_t o_ch = p.reserve<std::uint8_t>(B);
    const std::size_t o_tgt = p.reserve<float>(B);
    const std::size_t o_olp = p.reserve<float>(B);
    const std::size_t o_oval = p.reserve<float>(B);
    const std::size_t o_adv = p.reserve<float>(B);
    const std::size_t o_aw = p.reserve<float>(B);
    const std::size_t o_cw = p.reserve<float>(B);
    const std::size_t o_cnt = p.reserve<std::uint32_t>(1U);
    const std::size_t o_em = p.reserve<float>(6U);
    const std::size_t o_ea = p.reserve<std::uint64_t>(1U);

    mb_arena_.allocate(p.total_bytes(256U));
    mb_arena_.zero_async(nullptr);

    d_mb_cursor_ = mb_arena_.at<std::uint32_t>(o_cur);
    mb_dst_.tokens = mb_arena_.at<std::uint16_t>(o_tok);
    mb_dst_.desc_i8 = mb_arena_.at<std::int8_t>(o_desc);
    mb_dst_.offsets = mb_arena_.at<std::uint32_t>(o_off);
    mb_dst_.legal_count = mb_arena_.at<std::uint8_t>(o_lc);
    mb_dst_.chosen_idx = mb_arena_.at<std::uint8_t>(o_ch);
    mb_dst_.target = mb_arena_.at<float>(o_tgt);
    mb_dst_.old_logp = mb_arena_.at<float>(o_olp);
    mb_dst_.old_value = mb_arena_.at<float>(o_oval);
    mb_dst_.d_total_cands = mb_arena_.at<std::uint32_t>(o_cnt);
    mb_dst_.adv = mb_arena_.at<float>(o_adv);
    mb_dst_.actor_weight = mb_arena_.at<float>(o_aw);
    mb_dst_.critic_weight = mb_arena_.at<float>(o_cw);
    d_epoch_metrics6_ = mb_arena_.at<float>(o_em);
    d_epoch_actor_rows_ = mb_arena_.at<std::uint64_t>(o_ea);
    ensure_perm_capacity(2U * 1024U * 1024U);
    cuda_check(
        cudaStreamCreateWithFlags(&own_stream_, cudaStreamNonBlocking),
        "GraphedMinibatchTrainer stream create"
    );
}

GraphedMinibatchTrainer::~GraphedMinibatchTrainer() {
    destroy_graphs();
    if (d_perm_ != nullptr) {
        (void)cudaFree(d_perm_);
        d_perm_ = nullptr;
        d_perm_cap_ = 0U;
    }
    if (own_stream_ != nullptr) {
        (void)cudaStreamDestroy(own_stream_);
        own_stream_ = nullptr;
    }
}

void GraphedMinibatchTrainer::destroy_slot(int slot_idx) noexcept {
    auto& slot = graph_slots_[static_cast<std::size_t>(slot_idx)];
    for (int t = 0; t < kTiers; ++t) {
        if (slot.graphs[static_cast<std::size_t>(t)] != nullptr) {
            (void)cudaGraphExecDestroy(slot.graphs[static_cast<std::size_t>(t)]);
            slot.graphs[static_cast<std::size_t>(t)] = nullptr;
        }
    }
    slot.cap_archive = nullptr;
}

void GraphedMinibatchTrainer::destroy_graphs() noexcept {
    for (int s = 0; s < kArchiveSlots; ++s) {
        destroy_slot(s);
    }
    next_evict_slot_ = 0;
    cap_params_ = nullptr;
    cap_perm_ = nullptr;
}

void GraphedMinibatchTrainer::ensure_perm_capacity(std::size_t count) {
    if (count <= d_perm_cap_) {
        return;
    }
    if (d_perm_ != nullptr) {
        (void)cudaFree(d_perm_);
        d_perm_ = nullptr;
        d_perm_cap_ = 0U;
    }
    cuda_check(cudaMalloc(&d_perm_, count * sizeof(std::uint32_t)), "epoch perm cudaMalloc");
    d_perm_cap_ = count;
}

GraphedMinibatchTrainer::EpochStats GraphedMinibatchTrainer::run_epoch_bf16(
    PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainer& trainer,
    const kernels::ArchiveGatherSrc& archive,
    const std::uint32_t* h_perm,
    int total_decisions,
    const PpoConfig& ppo_cfg,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    const std::uint8_t* h_legal_count,
    bool include_tail
) {
    if (total_decisions <= 0) {
        return EpochStats{};
    }
    const int num_full_mb = total_decisions / batch_size_;
    const int tail_n = include_tail ? (total_decisions - num_full_mb * batch_size_) : 0;
    if (num_full_mb <= 0 && tail_n <= 0) {
        return EpochStats{};
    }
    if (stream == nullptr) {
        stream = own_stream_;
    }

    const int upload_n = num_full_mb * batch_size_ + tail_n;
    ensure_perm_capacity(static_cast<std::size_t>(upload_n));

    const bool use_tiers = (h_legal_count != nullptr && tier_caps_[0] < cand_cap_);
    const bool bc_no_critic = !ppo_cfg.run_critic();
    if (num_full_mb > 0) {
        trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[2], stream, bc_no_critic);
        if (use_tiers) {
            trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[0], stream, bc_no_critic);
            if (tier_caps_[1] != tier_caps_[0] && tier_caps_[1] != tier_caps_[2]) {
                trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[1], stream, bc_no_critic);
            }
        }
    }

    const bool has_adv = (archive.adv != nullptr);
    const bool has_aw = (archive.actor_weight != nullptr);
    const bool has_cw = (archive.critic_weight != nullptr);
    auto capture_tier = [&](int tier_cands) -> cudaGraphExec_t {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "train_graph begin capture"
        );
        kernels::launch_gather_minibatch_bf16(
            archive,
            d_perm_,
            mb_dst_,
            batch_size_,
            tier_cands,
            stream,
            d_mb_cursor_
        );
        trainer.forward_backward_bf16(
            params,
            optim,
            ws_,
            reinterpret_cast<const __nv_bfloat16*>(mb_dst_.tokens),
            mb_dst_.desc_i8,
            mb_dst_.offsets,
            mb_dst_.legal_count,
            mb_dst_.chosen_idx,
            mb_dst_.target,
            mb_dst_.old_logp,
            mb_dst_.old_value,
            batch_size_,
            tier_cands,
            ppo_cfg,
            stream,
            has_adv ? mb_dst_.adv : nullptr,
            has_aw ? mb_dst_.actor_weight : nullptr,
            has_cw ? mb_dst_.critic_weight : nullptr
        );
        kernels::launch_accum_epoch_metrics(
            ws_.d_metrics6,
            ws_.d_actor_rows,
            d_epoch_metrics6_,
            d_epoch_actor_rows_,
            stream,
            d_mb_cursor_
        );
        trainer.step_optimizer_bf16(params, optim, opt_cfg, stream, ppo_cfg.critic_only);
        cuda_check(cudaStreamEndCapture(stream, &graph), "train_graph end capture");
        detail::apply_l2_persist_window(graph, ws_.l2_persist_base, ws_.l2_persist_bytes);
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "train_graph instantiate");
        (void)cudaGraphDestroy(graph);
        return exec;
    };

    if (cap_params_ != params.bf16_base() || cap_perm_ != d_perm_ || cap_lr_ != opt_cfg.lr ||
        cap_min_lr_ != opt_cfg.min_lr || cap_warmup_ != opt_cfg.warmup_steps ||
        cap_total_steps_ != opt_cfg.total_steps || cap_bc_ != ppo_cfg.bc_mode ||
        cap_run_critic_ != ppo_cfg.run_critic() || cap_critic_only_ != ppo_cfg.critic_only ||
        cap_chord_ != ppo_cfg.chord_parabolic || cap_fp8_ != trainer.use_fp8() ||
        cap_has_adv_ != has_adv || cap_has_aw_ != has_aw || cap_has_cw_ != has_cw ||
        cap_lambda_ != ppo_cfg.ppo_lambda) {
        destroy_graphs();
        cap_params_ = params.bf16_base();
        cap_perm_ = d_perm_;
        cap_lr_ = opt_cfg.lr;
        cap_min_lr_ = opt_cfg.min_lr;
        cap_warmup_ = opt_cfg.warmup_steps;
        cap_total_steps_ = opt_cfg.total_steps;
        cap_bc_ = ppo_cfg.bc_mode;
        cap_run_critic_ = ppo_cfg.run_critic();
        cap_critic_only_ = ppo_cfg.critic_only;
        cap_chord_ = ppo_cfg.chord_parabolic;
        cap_fp8_ = trainer.use_fp8();
        cap_has_adv_ = has_adv;
        cap_has_aw_ = has_aw;
        cap_has_cw_ = has_cw;
        cap_lambda_ = ppo_cfg.ppo_lambda;
    }

    int slot_idx = -1;
    const void* arch_tok_base = archive.token_base();
    if (num_full_mb > 0) {
        for (int s = 0; s < kArchiveSlots; ++s) {
            if (graph_slots_[static_cast<std::size_t>(s)].cap_archive == arch_tok_base) {
                slot_idx = s;
                break;
            }
        }
        if (slot_idx < 0) {
            for (int s = 0; s < kArchiveSlots; ++s) {
                if (graph_slots_[static_cast<std::size_t>(s)].cap_archive == nullptr) {
                    slot_idx = s;
                    break;
                }
            }
            if (slot_idx < 0) {
                slot_idx = next_evict_slot_;
                next_evict_slot_ = (next_evict_slot_ + 1) % kArchiveSlots;
            }
        }
        auto& slot = graph_slots_[static_cast<std::size_t>(slot_idx)];
        if (slot.cap_archive != arch_tok_base || slot.graphs[2] == nullptr ||
            (use_tiers && slot.graphs[0] == nullptr)) {
            destroy_slot(slot_idx);
            slot.graphs[2] = capture_tier(tier_caps_[2]);
            if (use_tiers) {
                slot.graphs[0] = capture_tier(tier_caps_[0]);
                if (tier_caps_[1] != tier_caps_[0] && tier_caps_[1] != tier_caps_[2]) {
                    slot.graphs[1] = capture_tier(tier_caps_[1]);
                }
            }
            slot.cap_archive = arch_tok_base;
        }
    }

    // Start the permutation upload and the counter resets asynchronously, then
    // build the CPU tier schedule while the host-to-device copy is still running.
    const std::size_t perm_bytes = static_cast<std::size_t>(upload_n) * sizeof(std::uint32_t);
    cuda_check(
        cudaMemcpyAsync(d_perm_, h_perm, perm_bytes, cudaMemcpyHostToDevice, stream),
        "epoch perm H2D"
    );
    cuda_check(cudaMemsetAsync(d_mb_cursor_, 0, sizeof(std::uint32_t), stream), "zero mb cursor");
    optim.reset_epoch_nonfinite_async(stream);
    cuda_check(
        cudaMemsetAsync(d_epoch_metrics6_, 0, 6U * sizeof(float), stream),
        "zero epoch metrics6"
    );
    cuda_check(
        cudaMemsetAsync(d_epoch_actor_rows_, 0, sizeof(std::uint64_t), stream),
        "zero epoch actor_rows"
    );

    const auto& active_graphs =
        graph_slots_[static_cast<std::size_t>(std::max(slot_idx, 0))].graphs;
    std::vector<std::uint8_t> mb_tier(static_cast<std::size_t>(num_full_mb), 2U);
    if (use_tiers) {
        for (int mb = 0; mb < num_full_mb; ++mb) {
            int sum_c = 0;
            const std::size_t base =
                static_cast<std::size_t>(mb) * static_cast<std::size_t>(batch_size_);
            for (int i = 0; i < batch_size_; ++i) {
                sum_c +=
                    static_cast<int>(h_legal_count[h_perm[base + static_cast<std::size_t>(i)]]);
            }
            if (sum_c <= tier_caps_[0]) {
                mb_tier[static_cast<std::size_t>(mb)] = 0U;
            } else if (sum_c <= tier_caps_[1]) {
                mb_tier[static_cast<std::size_t>(mb)] = (active_graphs[1] != nullptr) ? 1U : 2U;
            } else {
                mb_tier[static_cast<std::size_t>(mb)] = 2U;
            }
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int mb = 0; mb < num_full_mb; ++mb) {
        cudaGraphExec_t exec = active_graphs[mb_tier[static_cast<std::size_t>(mb)]];
        cuda_check(cudaGraphLaunch(exec, stream), "launch train_graph");
    }

    int total_mb = num_full_mb;
    if (tail_n > 0) {
        int tail_cands = cand_cap_;
        if (h_legal_count != nullptr) {
            int sum_c = 0;
            const std::size_t base =
                static_cast<std::size_t>(num_full_mb) * static_cast<std::size_t>(batch_size_);
            for (int i = 0; i < tail_n; ++i) {
                sum_c +=
                    static_cast<int>(h_legal_count[h_perm[base + static_cast<std::size_t>(i)]]);
            }
            tail_cands = std::min(cand_cap_, std::max(sum_c, 1));
        }
        const std::uint32_t* d_tail_idx =
            d_perm_ + static_cast<std::size_t>(num_full_mb) * static_cast<std::size_t>(batch_size_);

        struct FastProbeGuard {
            CublasLtContext& ctx;

            explicit FastProbeGuard(CublasLtContext& c) noexcept : ctx(c) {
                ctx.set_fast_probe(true);
            }

            ~FastProbeGuard() {
                ctx.set_fast_probe(false);
            }

            FastProbeGuard(const FastProbeGuard&) = delete;
            FastProbeGuard& operator=(const FastProbeGuard&) = delete;
            FastProbeGuard(FastProbeGuard&&) = delete;
            FastProbeGuard& operator=(FastProbeGuard&&) = delete;
        } fast_guard(trainer.cublas());

        kernels::launch_gather_minibatch_bf16(
            archive,
            d_tail_idx,
            mb_dst_,
            tail_n,
            tail_cands,
            stream
        );
        trainer.forward_backward_bf16(
            params,
            optim,
            ws_,
            reinterpret_cast<const __nv_bfloat16*>(mb_dst_.tokens),
            mb_dst_.desc_i8,
            mb_dst_.offsets,
            mb_dst_.legal_count,
            mb_dst_.chosen_idx,
            mb_dst_.target,
            mb_dst_.old_logp,
            mb_dst_.old_value,
            tail_n,
            tail_cands,
            ppo_cfg,
            stream,
            has_adv ? mb_dst_.adv : nullptr,
            has_aw ? mb_dst_.actor_weight : nullptr,
            has_cw ? mb_dst_.critic_weight : nullptr
        );
        kernels::launch_accum_epoch_metrics(
            ws_.d_metrics6,
            ws_.d_actor_rows,
            d_epoch_metrics6_,
            d_epoch_actor_rows_,
            stream,
            d_mb_cursor_
        );
        trainer.step_optimizer_bf16(params, optim, opt_cfg, stream, ppo_cfg.critic_only);
        ++total_mb;
    }

    float h_m[6]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::uint64_t h_actor_rows = 0U;
    std::uint32_t h_nonfinite = 0U;
    cuda_check(
        cudaMemcpyAsync(h_m, d_epoch_metrics6_, sizeof(h_m), cudaMemcpyDeviceToHost, stream),
        "download epoch metrics6"
    );
    cuda_check(
        cudaMemcpyAsync(
            &h_actor_rows,
            d_epoch_actor_rows_,
            sizeof(h_actor_rows),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "download epoch actor_rows"
    );
    cuda_check(
        cudaMemcpyAsync(
            &h_nonfinite,
            optim.d_epoch_nonfinite(),
            sizeof(h_nonfinite),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "download epoch nonfinite"
    );
    cuda_check(cudaStreamSynchronize(stream), "epoch sync");
    const auto t1 = std::chrono::steady_clock::now();

    EpochStats st{};
    st.minibatches = total_mb;
    st.decisions_processed = static_cast<std::uint64_t>(upload_n);
    st.trainable_decisions = h_actor_rows;
    st.nonfinite_skips = h_nonfinite;
    if (h_actor_rows > 0U) {
        const double inv_a = 1.0 / static_cast<double>(h_actor_rows);
        st.policy_loss = static_cast<double>(h_m[1]) * inv_a;
        st.entropy = static_cast<double>(h_m[2]) * inv_a;
        st.approx_kl = static_cast<double>(h_m[4]) * inv_a;
        st.clip_fraction = static_cast<double>(h_m[5]) * inv_a;
    }
    if (st.decisions_processed > 0U) {
        st.value_loss = static_cast<double>(h_m[3]) / static_cast<double>(st.decisions_processed);
    }
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.dec_per_sec = static_cast<double>(st.decisions_processed) / (st.elapsed_ms * 1e-3);
    return st;
}

}  // namespace hydra3
