#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "detail/l2_persist.hpp"
#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/slot_layout.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3 {

namespace detail {

void set_defer_scorer_unpack_for_capture(bool defer_unpack, bool acc_shared) noexcept;

void finalize_scorer_shared_grads(
    const PolicyParams& params,
    PolicyOptimState& optim,
    const PolicyTrainWorkspace& ws,
    cudaStream_t stream
);

}  // namespace detail

namespace {

__global__ void pack_epoch_summary_kernel(
    const float* __restrict__ d_epoch_metrics6,
    const float* __restrict__ d_epoch_grad_stats,
    const float* __restrict__ d_epoch_first_mb,
    const float* __restrict__ d_epoch_exact_kl,
    const float* __restrict__ d_sum_sq,
    const std::uint32_t* __restrict__ d_epoch_nonfinite,
    const std::uint32_t* __restrict__ d_step_t,
    const std::uint64_t* __restrict__ d_epoch_actor_rows,
    GraphedMinibatchTrainer::EpochSummaryBuf* __restrict__ out
) {
    const auto* src_m = reinterpret_cast<const std::uint32_t*>(d_epoch_metrics6);
    auto* dst_m = reinterpret_cast<std::uint32_t*>(out->metrics6);
#pragma unroll
    for (std::size_t i = 0U; i < slot_idx(LossMetricSlot::Count); ++i) {
        dst_m[i] = src_m[i];
    }
#pragma unroll
    for (std::size_t i = 0U; i < slot_idx(EpochGradStatSlot::Total); ++i) {
        out->grad_stats7[i] = d_epoch_grad_stats[i];
    }
    out->first_mb_kl2[0] = d_epoch_first_mb[0];
    out->first_mb_kl2[1] = d_epoch_first_mb[1];
#pragma unroll
    for (std::size_t i = 0U; i < slot_idx(ExactKlStatSlot::Count); ++i) {
        out->exact_kl_stats4[i] = d_epoch_exact_kl[i];
    }
    out->last_sum_sq = *d_sum_sq;
    out->nonfinite = *d_epoch_nonfinite;
    out->opt_step = *d_step_t;
    out->actor_rows = *d_epoch_actor_rows;
}

float decode_ratio_min_bits(float raw) noexcept {
    const auto enc = std::bit_cast<std::uint32_t>(raw);
    return (enc > 0U && enc <= kRatioMinEncBias) ? std::bit_cast<float>(kRatioMinEncBias - enc)
                                                 : 0.0f;
}

bool archive_ptrs_equal(
    const kernels::ArchiveGatherSrc& a,
    const kernels::ArchiveGatherSrc& b
) noexcept {
    return (a.tokens == b.tokens) && (a.tokens_packed == b.tokens_packed) &&
        (a.desc_i8 == b.desc_i8) && (a.offsets == b.offsets) && (a.legal_count == b.legal_count) &&
        (a.chosen_idx == b.chosen_idx) && (a.target == b.target) && (a.old_logp == b.old_logp) &&
        (a.old_value == b.old_value) && (a.adv == b.adv) && (a.actor_weight == b.actor_weight) &&
        (a.critic_weight == b.critic_weight) && (a.anchor_cand_logp == b.anchor_cand_logp);
}

void launch_policy_adamw(
    PolicyParams& params,
    PolicyOptimState& optim,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    bool critic_only,
    float grad_scale_override,
    const float* d_opt_dyn = nullptr,
    float* d_epoch_grad_stats = nullptr
) {
    const float grad_scale = (grad_scale_override > 0.0f)
        ? grad_scale_override
        : (1.0f / static_cast<float>(std::max(opt_cfg.grad_accum, 1)));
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
        critic_only ? params.critic_param_offset() : 0U,
        grad_scale,
        d_opt_dyn,
        d_epoch_grad_stats,
        critic_only ? nullptr : optim.d_sum_sq_parts(),
        critic_only ? 0U : params.actor_param_offset(),
        critic_only ? 0U : params.critic_param_offset(),
        opt_cfg.enc_lr_scale,
        opt_cfg.anchor_wd,
        opt_cfg.d_anchor_fp32,
        opt_cfg.selective_wd ? optim.wd_mask() : nullptr
    );
}

}  // namespace

void PolicyTrainer::step_optimizer_bf16(
    PolicyParams& params,
    PolicyOptimState& optim,
    const OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    bool critic_only,
    float grad_scale_override,
    const float* d_opt_dyn,
    float* d_epoch_grad_stats
) {
    launch_policy_adamw(
        params,
        optim,
        opt_cfg,
        stream,
        critic_only,
        grad_scale_override,
        d_opt_dyn,
        d_epoch_grad_stats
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
    bool critic_only,
    float grad_scale_override
) {
    launch_policy_adamw(params, optim, opt_cfg, stream, critic_only, grad_scale_override);
    if (critic_only) {
        return;
    }
    params.sync_fp32_derived(stream);
}

TrainStepMetrics PolicyTrainer::download_metrics(
    const PolicyTrainWorkspace& ws,
    cudaStream_t stream
) {
    using L = LossMetricSlot;
    float h[slot_idx(L::Count)]{};
    cuda_check(
        cudaMemcpyAsync(h, ws.d_metrics6, sizeof(h), cudaMemcpyDeviceToHost, stream),
        "download_metrics memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_metrics sync");
    return TrainStepMetrics{
        h[slot_idx(L::TotalLoss)],
        h[slot_idx(L::PolicyLoss)],
        h[slot_idx(L::Entropy)],
        h[slot_idx(L::ValueLoss)],
        h[slot_idx(L::ApproxKl)],
        h[slot_idx(L::ClipFrac)],
        h[slot_idx(L::ClipHiFrac)],
        h[slot_idx(L::ClipLoFrac)],
        h[slot_idx(L::RatioMax)],
        decode_ratio_min_bits(h[slot_idx(L::RatioMin)]),
    };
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
    // Three 256-aligned candidate buckets (trained mean ~8k, untrained ~8.7k, cap 12k+).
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
    const std::size_t o_cur = p.reserve<std::uint32_t>(1U, 64U);
    const std::size_t o_em = p.reserve<float>(slot_idx(LossMetricSlot::Count), 16U);
    const std::size_t o_egs = p.reserve<float>(slot_idx(EpochGradStatSlot::Total), 16U);
    const std::size_t o_fmb = p.reserve<float>(2U, 16U);
    const std::size_t o_eek = p.reserve<float>(slot_idx(ExactKlStatSlot::Count), 16U);
    const std::size_t o_ea = p.reserve<std::uint64_t>(1U, 16U);
    const std::size_t o_ez_end = p.total_bytes(64U);
    const std::size_t o_dyn = p.reserve<float>(5U, 64U);
    const std::size_t o_sum = p.reserve<EpochSummaryBuf>(1U, 64U);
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
    const std::size_t o_ancc = p.reserve<__half>(N);
    const std::size_t o_cnt = p.reserve<std::uint32_t>(1U);

    mb_arena_.allocate(p.total_bytes(256U));
    mb_arena_.zero_async(nullptr);

    d_epoch_zero_base_ = mb_arena_.at<std::byte>(o_cur);
    epoch_zero_bytes_ = o_ez_end - o_cur;
    d_mb_cursor_ = mb_arena_.at<std::uint32_t>(o_cur);
    d_epoch_metrics6_ = mb_arena_.at<float>(o_em);
    d_epoch_grad_stats_ = mb_arena_.at<float>(o_egs);
    d_epoch_first_mb_ = mb_arena_.at<float>(o_fmb);
    d_epoch_exact_kl_ = mb_arena_.at<float>(o_eek);
    d_epoch_actor_rows_ = mb_arena_.at<std::uint64_t>(o_ea);
    d_opt_dyn_ = mb_arena_.at<float>(o_dyn);
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    d_total_decisions_ = reinterpret_cast<std::uint32_t*>(d_opt_dyn_ + 3);
    d_anchor_kl_coef_ = d_opt_dyn_ + 4;
    d_epoch_summary_ = mb_arena_.at<EpochSummaryBuf>(o_sum);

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
    mb_dst_.anchor_cand_logp = mb_arena_.at<__half>(o_ancc);

    void* pinned_raw = nullptr;
    cuda_check(cudaMallocHost(&pinned_raw, sizeof(EpochPinnedHost)), "epoch pinned cudaMallocHost");
    h_pinned_ = static_cast<EpochPinnedHost*>(pinned_raw);
    *h_pinned_ = EpochPinnedHost{};

    ensure_perm_capacity(query_device_profile().init_perm_cap);
    int least_pri = 0;
    int greatest_pri = 0;
    cuda_check(
        cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
        "GraphedMinibatchTrainer stream priority range"
    );
    const int train_pri = main_train_stream_priority(least_pri, greatest_pri);
    cuda_check(
        cudaStreamCreateWithPriority(&own_stream_, cudaStreamNonBlocking, train_pri),
        "GraphedMinibatchTrainer stream create"
    );
}

GraphedMinibatchTrainer::~GraphedMinibatchTrainer() {
    destroy_graphs();
    if (h_pinned_ != nullptr) {
        (void)cudaFreeHost(h_pinned_);
        h_pinned_ = nullptr;
    }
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
    auto destroy_exec = [](cudaGraphExec_t& e) noexcept {
        if (e != nullptr) {
            (void)cudaGraphExecDestroy(e);
            e = nullptr;
        }
    };
    for (int t = 0; t < kTiers; ++t) {
        destroy_exec(slot.graphs[static_cast<std::size_t>(t)]);
        destroy_exec(slot.acc_graphs[static_cast<std::size_t>(t)]);
    }
    destroy_exec(slot.opt_graph);
    slot.cap_arch = kernels::ArchiveGatherSrc{};
    slot.cap_optim_grad = nullptr;
    slot.cap_optim_m = nullptr;
    slot.cap_optim_v = nullptr;
}

void GraphedMinibatchTrainer::destroy_graphs() noexcept {
    for (int s = 0; s < kArchiveSlots; ++s) {
        destroy_slot(s);
    }
    next_evict_slot_ = 0;
    cap_params_ = nullptr;
    cap_trainer_ = nullptr;
    cap_perm_ = nullptr;
}

void GraphedMinibatchTrainer::ensure_perm_capacity(std::size_t count) {
    if (count <= d_perm_cap_) {
        return;
    }
    const std::size_t next_cap = std::max(count, d_perm_cap_ * 2U);
    if (d_perm_ != nullptr) {
        (void)cudaFree(d_perm_);
        d_perm_ = nullptr;
        d_perm_cap_ = 0U;
    }
    cuda_check(cudaMalloc(&d_perm_, next_cap * sizeof(std::uint32_t)), "epoch perm cudaMalloc");
    d_perm_cap_ = next_cap;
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
    const bool has_work = (num_full_mb > 0) || (tail_n > 0);
    if (has_work) {
        trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[2], stream, bc_no_critic);
        if (use_tiers) {
            trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[0], stream, bc_no_critic);
            if (tier_caps_[1] != tier_caps_[0] && tier_caps_[1] != tier_caps_[2]) {
                trainer.prepare_bf16(cfg_, batch_size_, tier_caps_[1], stream, bc_no_critic);
            }
        }
    }

    const int ga = std::max(opt_cfg.grad_accum, 1);
    const bool has_adv = (archive.adv != nullptr);
    const bool has_anchor_cand = (archive.anchor_cand_logp != nullptr);
    const bool run_fp8 = trainer.use_fp8() && ((cfg_.width % 16) == 0) &&
        ((batch_size_ % 16) == 0) && ((cfg_.ff % 16) == 0);
    const bool run_qkv_fp8 = detail::should_use_qkv_fp8(cfg_, run_fp8);
    const bool run_mxfp8_fused = run_qkv_fp8 && (cfg_.heads == 4) && (cfg_.head_dim() == 32) &&
        !cfg_.gated_attn && (cfg_.width == 128) && (cfg_.ff > 0) && ((cfg_.ff % 128) == 0) &&
        !cfg_.attn_res && kernels::mxfp8_fused_gemm_available();
    const bool overwrite_enc_dw = !ppo_cfg.critic_only && !run_mxfp8_fused && (cfg_.depth > 0);
    const bool defer_scorer_unpack = (ga > 1) && !ppo_cfg.critic_only && (cfg_.width != 128);

    auto run_opt_step = [&]() {
        trainer.step_optimizer_bf16(
            params,
            optim,
            opt_cfg,
            stream,
            ppo_cfg.critic_only,
            0.0f,
            d_opt_dyn_,
            d_epoch_grad_stats_
        );
    };
    auto capture_tier = [&](int tier_cands, bool zero_grads, bool with_opt) -> cudaGraphExec_t {
        struct WsCaptureGuard {
            PolicyTrainWorkspace& ws;

            WsCaptureGuard(
                PolicyTrainWorkspace& w,
                CublasLtContext* aux,
                bool overwrite_c0,
                bool defer_unpack,
                bool acc_shared,
                const float* anchor_kl_ptr
            )
                : ws(w) {
                ws.cublas_aux_ptr = aux;
                ws.overwrite_enc_dw_on_c0 = overwrite_c0;
                ws.d_anchor_kl_coef_ptr = anchor_kl_ptr;
                detail::set_defer_scorer_unpack_for_capture(defer_unpack, acc_shared);
            }

            ~WsCaptureGuard() {
                ws.cublas_aux_ptr = nullptr;
                ws.overwrite_enc_dw_on_c0 = false;
                ws.d_anchor_kl_coef_ptr = nullptr;
                detail::set_defer_scorer_unpack_for_capture(false, false);
            }

            WsCaptureGuard(const WsCaptureGuard&) = delete;
            WsCaptureGuard& operator=(const WsCaptureGuard&) = delete;
        } ws_guard(
            ws_,
            &trainer.cublas_aux(),
            zero_grads && overwrite_enc_dw,
            defer_scorer_unpack,
            defer_scorer_unpack && !zero_grads,
            d_anchor_kl_coef_
        );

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
            d_mb_cursor_,
            d_total_decisions_
        );
        if (zero_grads) {
            if (ppo_cfg.critic_only) {
                optim.zero_grads_range_async(params.critic_param_offset(), stream);
            } else if (overwrite_enc_dw) {
                optim.zero_non_enc_dw_grads_async(params, stream);
            } else {
                optim.zero_grads_async(stream);
            }
        }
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
            mb_dst_.actor_weight,
            mb_dst_.critic_weight,
            false,
            has_anchor_cand ? mb_dst_.anchor_cand_logp : nullptr
        );
        kernels::launch_accum_epoch_metrics(
            ws_.d_metrics6,
            ws_.d_actor_rows,
            d_epoch_metrics6_,
            d_epoch_actor_rows_,
            stream,
            d_mb_cursor_,
            d_epoch_first_mb_,
            ws_.d_exact_kl_sum,
            d_epoch_exact_kl_
        );
        if (with_opt) {
            run_opt_step();
        }
        cuda_check(cudaStreamEndCapture(stream, &graph), "train_graph end capture");
        detail::apply_l2_persist_window(graph, ws_.l2_persist_base, ws_.l2_persist_bytes);
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "train_graph instantiate");
        (void)cudaGraphDestroy(graph);
        return exec;
    };
    auto capture_opt = [&]() -> cudaGraphExec_t {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "opt_graph begin capture"
        );
        if (defer_scorer_unpack) {
            detail::finalize_scorer_shared_grads(params, optim, ws_, stream);
        }
        run_opt_step();
        cuda_check(cudaStreamEndCapture(stream, &graph), "opt_graph end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "opt_graph instantiate");
        (void)cudaGraphDestroy(graph);
        return exec;
    };

    const float eff_lambda = (ppo_cfg.bc_mode || has_adv) ? 0.0F : ppo_cfg.ppo_lambda;
    if (cap_params_ != params.bf16_base() || cap_trainer_ != &trainer || cap_perm_ != d_perm_ ||
        cap_fp8_ != trainer.use_fp8()) {
        destroy_graphs();
        cap_params_ = params.bf16_base();
        cap_trainer_ = &trainer;
        cap_perm_ = d_perm_;
        cap_fp8_ = trainer.use_fp8();
    }

    int arch_slot = -1;
    const void* arch_tok_base = archive.token_base();
    if (has_work) {
        int free_slot = -1;
        for (int s = 0; s < kArchiveSlots; ++s) {
            const void* tok = graph_slots_[static_cast<std::size_t>(s)].cap_arch.token_base();
            if (tok == arch_tok_base) {
                arch_slot = s;
                break;
            }
            if (tok == nullptr && free_slot < 0) {
                free_slot = s;
            }
        }
        if (arch_slot < 0) {
            arch_slot = (free_slot >= 0) ? free_slot : next_evict_slot_;
            if (free_slot < 0) {
                next_evict_slot_ = (next_evict_slot_ + 1) % kArchiveSlots;
            }
        }
        auto& slot = graph_slots_[static_cast<std::size_t>(arch_slot)];
        const bool need_acc = (ga > 1);
        const bool slot_cfg_changed = !archive_ptrs_equal(slot.cap_arch, archive) ||
            (slot.cap_optim_grad != optim.grad_base()) || (slot.cap_optim_m != optim.m_base()) ||
            (slot.cap_optim_v != optim.v_base()) || (slot.cap_warmup != opt_cfg.warmup_steps) ||
            (slot.cap_total_steps != opt_cfg.total_steps) || (slot.cap_grad_accum != ga) ||
            (slot.cap_bc != ppo_cfg.bc_mode) || (slot.cap_run_critic != ppo_cfg.run_critic()) ||
            (slot.cap_critic_only != ppo_cfg.critic_only) ||
            (slot.cap_chord != ppo_cfg.chord_parabolic) || (slot.cap_has_adv != has_adv) ||
            (slot.cap_lambda != eff_lambda) || (slot.cap_clip != ppo_cfg.clip) ||
            (slot.cap_value_coef != ppo_cfg.value_coef) ||
            (slot.cap_entropy_coef != ppo_cfg.entropy_coef) || (slot.cap_beta1 != opt_cfg.beta1) ||
            (slot.cap_beta2 != opt_cfg.beta2) || (slot.cap_eps != opt_cfg.eps) ||
            (slot.cap_weight_decay != opt_cfg.weight_decay) ||
            (slot.cap_max_grad_norm != opt_cfg.max_grad_norm) ||
            (slot.cap_detach_critic_enc != ppo_cfg.detach_critic_encoder) ||
            (slot.cap_enc_lr_scale != opt_cfg.enc_lr_scale) ||
            (slot.cap_anchor_wd != opt_cfg.anchor_wd) ||
            (slot.cap_anchor_fp32 != opt_cfg.d_anchor_fp32) ||
            (slot.cap_selective_wd != opt_cfg.selective_wd) ||
            (slot.cap_anchor_kl_mode != ppo_cfg.anchor_kl_mode);
        if (slot_cfg_changed || slot.graphs[2] == nullptr ||
            (use_tiers && slot.graphs[0] == nullptr) ||
            (need_acc && (slot.acc_graphs[2] == nullptr || slot.opt_graph == nullptr))) {
            destroy_slot(arch_slot);
            auto cap_slot = [&](int t) {
                const auto tu = static_cast<std::size_t>(t);
                slot.graphs[tu] = capture_tier(tier_caps_[tu], true, !need_acc);
                if (need_acc) {
                    slot.acc_graphs[tu] = capture_tier(tier_caps_[tu], false, false);
                }
            };
            cap_slot(2);
            if (use_tiers) {
                cap_slot(0);
                if (tier_caps_[1] != tier_caps_[0] && tier_caps_[1] != tier_caps_[2]) {
                    cap_slot(1);
                }
            }
            if (need_acc) {
                slot.opt_graph = capture_opt();
            }
            slot.cap_arch = archive;
            slot.cap_optim_grad = optim.grad_base();
            slot.cap_optim_m = optim.m_base();
            slot.cap_optim_v = optim.v_base();
            slot.cap_warmup = opt_cfg.warmup_steps;
            slot.cap_total_steps = opt_cfg.total_steps;
            slot.cap_grad_accum = ga;
            slot.cap_bc = ppo_cfg.bc_mode;
            slot.cap_run_critic = ppo_cfg.run_critic();
            slot.cap_critic_only = ppo_cfg.critic_only;
            slot.cap_chord = ppo_cfg.chord_parabolic;
            slot.cap_has_adv = has_adv;
            slot.cap_lambda = eff_lambda;
            slot.cap_clip = ppo_cfg.clip;
            slot.cap_value_coef = ppo_cfg.value_coef;
            slot.cap_entropy_coef = ppo_cfg.entropy_coef;
            slot.cap_beta1 = opt_cfg.beta1;
            slot.cap_beta2 = opt_cfg.beta2;
            slot.cap_eps = opt_cfg.eps;
            slot.cap_weight_decay = opt_cfg.weight_decay;
            slot.cap_max_grad_norm = opt_cfg.max_grad_norm;
            slot.cap_detach_critic_enc = ppo_cfg.detach_critic_encoder;
            slot.cap_enc_lr_scale = opt_cfg.enc_lr_scale;
            slot.cap_anchor_wd = opt_cfg.anchor_wd;
            slot.cap_anchor_fp32 = opt_cfg.d_anchor_fp32;
            slot.cap_selective_wd = opt_cfg.selective_wd;
            slot.cap_anchor_kl_mode = ppo_cfg.anchor_kl_mode;
        }
    }

    // Start the permutation upload, dynamic opt scalars, and counter resets
    // asynchronously, then build the CPU tier schedule while H2D runs.
    const std::size_t perm_bytes = static_cast<std::size_t>(upload_n) * sizeof(std::uint32_t);
    cuda_check(
        cudaMemcpyAsync(d_perm_, h_perm, perm_bytes, cudaMemcpyHostToDevice, stream),
        "epoch perm H2D"
    );
    const float full_gs = 1.0f / static_cast<float>(ga);
    h_pinned_->opt_dyn_full[0] = opt_cfg.lr;
    h_pinned_->opt_dyn_full[1] = opt_cfg.min_lr;
    h_pinned_->opt_dyn_full[2] = full_gs;
    h_pinned_->total_decisions = static_cast<std::uint32_t>(upload_n);
    h_pinned_->anchor_kl_coef = ppo_cfg.anchor_kl_coef;
    static_assert(
        offsetof(EpochPinnedHost, total_decisions) ==
        offsetof(EpochPinnedHost, opt_dyn_full) + 3U * sizeof(float)
    );
    static_assert(
        offsetof(EpochPinnedHost, anchor_kl_coef) ==
        offsetof(EpochPinnedHost, opt_dyn_full) + 4U * sizeof(float)
    );
    cuda_check(
        cudaMemcpyAsync(
            d_opt_dyn_,
            h_pinned_->opt_dyn_full,
            5U * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ),
        "epoch opt_dyn H2D"
    );
    cuda_check(
        cudaMemsetAsync(d_epoch_zero_base_, 0, epoch_zero_bytes_, stream),
        "zero epoch counters"
    );
    optim.reset_epoch_nonfinite_async(stream);

    const auto& active_slot = graph_slots_[static_cast<std::size_t>(std::max(arch_slot, 0))];
    auto pick_tier = [&](int sum_c) -> std::uint8_t {
        if (sum_c <= tier_caps_[0]) {
            return 0U;
        }
        if (sum_c <= tier_caps_[1]) {
            return (active_slot.graphs[1] != nullptr) ? 1U : 2U;
        }
        return 2U;
    };
    auto tier_for_range = [&](std::size_t base, int count) -> std::uint8_t {
        int sum_c = 0;
        for (int i = 0; i < count; ++i) {
            sum_c += static_cast<int>(h_legal_count[h_perm[base + static_cast<std::size_t>(i)]]);
        }
        return pick_tier(sum_c);
    };
    std::vector<std::uint8_t> mb_tier(static_cast<std::size_t>(num_full_mb), 2U);
    if (use_tiers) {
        for (int mb = 0; mb < num_full_mb; ++mb) {
            const std::size_t base =
                static_cast<std::size_t>(mb) * static_cast<std::size_t>(batch_size_);
            mb_tier[static_cast<std::size_t>(mb)] = tier_for_range(base, batch_size_);
        }
    }

    if (ws_.l2_persist_base != nullptr && ws_.l2_persist_bytes > 0U) {
        int dev = 0;
        int persist_max = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev) ==
                cudaSuccess &&
            persist_max > 0) {
            const std::size_t lim =
                std::min(ws_.l2_persist_bytes, static_cast<std::size_t>(persist_max) / 2U);
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim);
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    int opt_steps = (ga == 1) ? num_full_mb : (num_full_mb / ga);
    int pending_micros = (ga == 1) ? 0 : (num_full_mb % ga);
    float last_step_grad_scale = full_gs;
    for (int mb = 0; mb < num_full_mb; ++mb) {
        const auto tier = mb_tier[static_cast<std::size_t>(mb)];
        const int micro = (ga == 1) ? 0 : (mb % ga);
        cudaGraphExec_t exec =
            (micro == 0) ? active_slot.graphs[tier] : active_slot.acc_graphs[tier];
        cuda_check(cudaGraphLaunch(exec, stream), "launch train_graph");
        if (ga > 1 && micro == ga - 1) {
            cuda_check(cudaGraphLaunch(active_slot.opt_graph, stream), "launch opt_graph");
        }
    }

    auto upload_tail_dyn = [&](float gs, const char* label) {
        h_pinned_->opt_dyn_tail[0] = opt_cfg.lr;
        h_pinned_->opt_dyn_tail[1] = opt_cfg.min_lr;
        h_pinned_->opt_dyn_tail[2] = gs;
        cuda_check(
            cudaMemcpyAsync(
                d_opt_dyn_,
                h_pinned_->opt_dyn_tail,
                3U * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ),
            label
        );
    };
    if (tail_n > 0) {
        const std::size_t tail_base =
            static_cast<std::size_t>(num_full_mb) * static_cast<std::size_t>(batch_size_);
        const std::uint8_t tail_tier = use_tiers ? tier_for_range(tail_base, tail_n) : 2U;
        const float eff_micros = static_cast<float>(pending_micros) +
            static_cast<float>(tail_n) / static_cast<float>(batch_size_);
        const float tail_gs = 1.0f / eff_micros;
        if (ga == 1) {
            upload_tail_dyn(tail_gs, "tail opt_dyn H2D");
            cuda_check(cudaGraphLaunch(active_slot.graphs[tail_tier], stream), "launch tail_graph");
        } else {
            cudaGraphExec_t tail_exec = (pending_micros == 0) ? active_slot.graphs[tail_tier]
                                                              : active_slot.acc_graphs[tail_tier];
            cuda_check(cudaGraphLaunch(tail_exec, stream), "launch tail_graph");
            upload_tail_dyn(tail_gs, "tail opt_dyn H2D");
            cuda_check(cudaGraphLaunch(active_slot.opt_graph, stream), "launch tail opt_graph");
        }
        last_step_grad_scale = tail_gs;
        pending_micros = 0;
        ++opt_steps;
    } else if (pending_micros > 0) {
        const float rem_gs = 1.0f / static_cast<float>(pending_micros);
        upload_tail_dyn(rem_gs, "rem opt_dyn H2D");
        cuda_check(cudaGraphLaunch(active_slot.opt_graph, stream), "launch rem opt_graph");
        last_step_grad_scale = rem_gs;
        pending_micros = 0;
        ++opt_steps;
    }

    pack_epoch_summary_kernel<<<1U, 1U, 0, stream>>>(
        d_epoch_metrics6_,
        d_epoch_grad_stats_,
        d_epoch_first_mb_,
        d_epoch_exact_kl_,
        optim.d_sum_sq(),
        optim.d_epoch_nonfinite(),
        optim.d_step_t(),
        d_epoch_actor_rows_,
        d_epoch_summary_
    );
    cuda_check(
        cudaMemcpyAsync(
            &h_pinned_->summary,
            d_epoch_summary_,
            sizeof(EpochSummaryBuf),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "download epoch summary"
    );
    cuda_check(cudaStreamSynchronize(stream), "epoch sync");
    detail::reset_l2_persist();
    const auto t1 = std::chrono::steady_clock::now();

    const EpochSummaryBuf& s = h_pinned_->summary;
    using G = EpochGradStatSlot;
    using L = LossMetricSlot;
    using K = ExactKlStatSlot;
    EpochStats st{};
    st.minibatches = opt_steps;
    st.decisions_processed = static_cast<std::uint64_t>(upload_n);
    st.trainable_decisions = s.actor_rows;
    st.nonfinite_skips = s.nonfinite;
    st.last_grad_norm = std::sqrt(std::max(0.0f, s.last_sum_sq)) * last_step_grad_scale;
    const double gn_steps = static_cast<double>(s.grad_stats7[slot_idx(G::Count)]);
    if (gn_steps > 0.0) {
        st.grad_norm_mean = static_cast<double>(s.grad_stats7[slot_idx(G::Sum)]) / gn_steps;
        st.grad_norm_max = static_cast<double>(s.grad_stats7[slot_idx(G::Max)]);
        st.grad_clip_frac = static_cast<double>(s.grad_stats7[slot_idx(G::Clipped)]) / gn_steps;
        st.grad_norm_enc_mean = static_cast<double>(s.grad_stats7[slot_idx(G::EncSum)]) / gn_steps;
        st.grad_norm_actor_mean =
            static_cast<double>(s.grad_stats7[slot_idx(G::ActorSum)]) / gn_steps;
        st.grad_norm_critic_mean =
            static_cast<double>(s.grad_stats7[slot_idx(G::CriticSum)]) / gn_steps;
    }
    if (s.first_mb_kl2[1] > 0.0f) {
        st.first_mb_kl =
            static_cast<double>(s.first_mb_kl2[0]) / static_cast<double>(s.first_mb_kl2[1]);
    }
    st.opt_step = s.opt_step;
    if (s.actor_rows > 0U) {
        const double inv_a = 1.0 / static_cast<double>(s.actor_rows);
        st.policy_loss = static_cast<double>(s.metrics6[slot_idx(L::PolicyLoss)]) * inv_a;
        st.entropy = static_cast<double>(s.metrics6[slot_idx(L::Entropy)]) * inv_a;
        st.approx_kl = static_cast<double>(s.metrics6[slot_idx(L::ApproxKl)]) * inv_a;
        st.clip_fraction = static_cast<double>(s.metrics6[slot_idx(L::ClipFrac)]) * inv_a;
        st.clip_hi_fraction = static_cast<double>(s.metrics6[slot_idx(L::ClipHiFrac)]) * inv_a;
        st.clip_lo_fraction = static_cast<double>(s.metrics6[slot_idx(L::ClipLoFrac)]) * inv_a;
        st.ratio_max = static_cast<double>(s.metrics6[slot_idx(L::RatioMax)]);
        st.ratio_min =
            static_cast<double>(decode_ratio_min_bits(s.metrics6[slot_idx(L::RatioMin)]));
        st.exact_anchor_kl = static_cast<double>(s.exact_kl_stats4[slot_idx(K::Sum)]) * inv_a;
        st.exact_anchor_kl_gt01 = static_cast<double>(s.exact_kl_stats4[slot_idx(K::Gt01)]) * inv_a;
        st.exact_anchor_kl_gt05 = static_cast<double>(s.exact_kl_stats4[slot_idx(K::Gt05)]) * inv_a;
        st.exact_anchor_kl_max = static_cast<double>(s.exact_kl_stats4[slot_idx(K::Max)]);
    }
    if (st.decisions_processed > 0U) {
        st.value_loss = static_cast<double>(s.metrics6[slot_idx(L::ValueLoss)]) /
            static_cast<double>(st.decisions_processed);
    }
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.dec_per_sec = static_cast<double>(st.decisions_processed) / (st.elapsed_ms * 1e-3);
    return st;
}

}  // namespace hydra3
