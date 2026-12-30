#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace detail {

void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_a != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const auto n_dy = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, n_dy, false, 0ULL, 0U, s);
        }
        constexpr auto kDt = GemmDtype::BF16_OUT_FP32;
        constexpr auto kEp = GemmEpilogue::Default;
        const GemmKey key{a.m, a.k, a.n, kDt, false, false, kEp, a.accumulate};
        a.cublas->gemm(key, a.bf16_a, a.w_bf16, a.out_f32, nullptr, nullptr, s);
        return;
    }
    if (a.mode == PrecisionMode::Tf32) {
        a.cublas->linear_bwd_dx_tf32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    } else {
        a.cublas->linear_bwd_dx_fp32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    }
}

void v71_linear_bwd_dw(const V71BwdLinearArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool has_x_bf16 = (a.x_bf16 != nullptr) || (a.bf16_b != nullptr);
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.bf16_a != nullptr) && has_x_bf16 &&
        ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const auto n_dy = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, n_dy, false, 0ULL, 0U, s);
        }
        const __nv_bfloat16* x_ptr = a.x_bf16;
        if (x_ptr == nullptr) {
            const auto n_x = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.k);
            kernels::launch_v71_cast_f32_to_bf16(a.x_or_w_f32, a.bf16_b, n_x, false, 0ULL, 0U, s);
            x_ptr = a.bf16_b;
        }
        a.cublas
            ->linear_bwd_dw_bf16_f32(a.m, a.n, a.k, a.bf16_a, x_ptr, a.out_f32, a.accumulate, s);
        return;
    }
    if (a.mode == PrecisionMode::Tf32) {
        a.cublas->linear_bwd_dw_tf32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    } else {
        a.cublas->linear_bwd_dw_fp32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, a.accumulate, s);
    }
}

}  // namespace detail

namespace {

[[nodiscard]] float lr_for_group(const V71OptimConfig& cfg, LrGroup grp) noexcept {
    return (grp == LrGroup::Encoder) ? cfg.lr_enc
                                     : ((grp == LrGroup::Scorer) ? cfg.lr_scorer : cfg.lr_critic);
}

void finalize_accumulated_step(
    V71PolicyTrainer& trainer,
    V71PolicyParams& params,
    V71OptimState& optim,
    const V71OptimConfig& opt_cfg,
    const V71PolicyParams* anchor_params,
    int& accum_count,
    V71MinibatchStepStats& stats,
    cudaStream_t stream
) {
    if (accum_count <= 0) {
        return;
    }
    V71OptimConfig step_cfg = opt_cfg;
    if (accum_count > 1) {
        const float inv_accum = 1.0F / static_cast<float>(accum_count);
        if (hydra3::query_device_profile().is_h100) {
            step_cfg.grad_scale = opt_cfg.grad_scale * inv_accum;
        } else {
            detail::v71_scale_f32_inplace(
                optim.grad_base(),
                params.total_numel(),
                inv_accum,
                stream
            );
        }
    }

    const std::uint32_t prev_step = optim.step();
    trainer.optimizer_step(params, optim, step_cfg, anchor_params, stream);

    float h_norm_sq = 0.0F;
    std::uint32_t h_nonfinite = 0U;
    constexpr auto kD2H = cudaMemcpyDeviceToHost;
    auto* d_nsq = optim.grad_norm_sq();
    auto* d_nf = optim.nonfinite_flag();
    cuda_check(cudaMemcpyAsync(&h_norm_sq, d_nsq, sizeof(float), kD2H, stream), "nsq");
    cuda_check(cudaMemcpyAsync(&h_nonfinite, d_nf, sizeof(std::uint32_t), kD2H, stream), "nf");
    cuda_check(cudaStreamSynchronize(stream), "V71GraphedMinibatchTrainer step sync");

    if (h_nonfinite != 0U || !std::isfinite(h_norm_sq)) {
        // Sticky-NaN quarantine: roll back step counter and clear poisoned gradients.
        optim.set_step(prev_step);
        optim.zero_grad(stream);
        stats.skipped_nonfinite = true;
        stats.stepped = false;
        stats.grad_norm = 0.0F;
        stats.opt_step = prev_step;
    } else {
        stats.skipped_nonfinite = false;
        stats.stepped = true;
        stats.grad_norm = std::sqrt(std::max(h_norm_sq, 0.0F));
        stats.opt_step = optim.step();
    }
    accum_count = 0;
}

}  // namespace

void V71PolicyTrainer::ensure_aux_ready() {
    const hydra3::DeviceProfile& prof = hydra3::query_device_profile();
    if (!prof.is_g4) {
        return;
    }
    try {
        if (!aux_cublas_) {
            const std::size_t aux_ws =
                std::min<std::size_t>(prof.cublas_ws_bytes, std::size_t{64U} * 1024U * 1024U);
            aux_cublas_ = std::make_unique<CublasLtContext>(aux_ws, allow_inplace_reduction_);
        }
        if (aux_stream_ == nullptr) {
            int least_pri = 0;
            int greatest_pri = 0;
            cuda_check(
                cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
                "V71PolicyTrainer::ensure_aux_ready stream priority range"
            );
            const int aux_pri = aux_train_stream_priority(least_pri, greatest_pri);
            cuda_check(
                cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_pri),
                "V71PolicyTrainer::ensure_aux_ready create aux_stream"
            );
        }
        for (int i = 0; i < 4; ++i) {
            if (ev_dy_ready_[i] == nullptr) {
                cuda_check(
                    cudaEventCreateWithFlags(&ev_dy_ready_[i], cudaEventDisableTiming),
                    "V71PolicyTrainer::ensure_aux_ready create ev_dy_ready"
                );
            }
            if (ev_dw_free_[i] == nullptr) {
                cuda_check(
                    cudaEventCreateWithFlags(&ev_dw_free_[i], cudaEventDisableTiming),
                    "V71PolicyTrainer::ensure_aux_ready create ev_dw_free"
                );
            }
        }
    } catch (...) {
        release_aux_resources();
        throw;
    }
}

void V71PolicyTrainer::optimizer_step(
    V71PolicyParams& params,
    V71OptimState& optim,
    const V71OptimConfig& opt_cfg,
    const V71PolicyParams* anchor_params,
    cudaStream_t stream
) {
    const std::size_t total = params.total_numel();
    if (total == 0U) {
        return;
    }
    if (opt_cfg.kind == OptimizerKind::MuonClipPion && opt_cfg.anchor_wd > 0.0F &&
        anchor_params != nullptr) {
        throw std::invalid_argument(
            "MuonClipPion does not support anchor_wd > 0 (use CautiousAdamW or set anchor_wd = 0)"
        );
    }
    kernels::launch_v71_grad_norm_sq(
        optim.grad_base(),
        total,
        optim.grad_norm_sq(),
        optim.nonfinite_flag(),
        stream,
        opt_cfg.grad_scale
    );
    optim.inc_step();

    const bool fair_sr = (params.precision() == PrecisionMode::Bf16Sr);
    const float* anchor_base = (anchor_params != nullptr) ? anchor_params->f32_base() : nullptr;

    auto run_adamw_span = [&](std::size_t off, std::size_t count) {
        if (count == 0U) {
            return;
        }
        const kernels::CautiousAdamWConfig acfg{
            count,
            optim.step(),
            opt_cfg.lr_enc,
            opt_cfg.lr_scorer,
            opt_cfg.lr_critic,
            opt_cfg.beta1,
            opt_cfg.beta2,
            opt_cfg.eps,
            opt_cfg.weight_decay,
            opt_cfg.anchor_wd,
            opt_cfg.max_grad_norm,
            opt_cfg.cautious,
            fair_sr,
            opt_cfg.sr_seed ^ static_cast<std::uint64_t>(off),
            opt_cfg.weight_decay_critic,
            opt_cfg.norm_wd,
            opt_cfg.cautious_wd,
            opt_cfg.grad_scale
        };
        const bool use_meta_spans = (off == 0U) && (count == total) &&
            (optim.meta_spans() != nullptr) && (optim.num_meta_spans() > 0);
        const kernels::CautiousAdamWViews av{
            params.f32_base() + off,
            (params.bf16_base() != nullptr) ? (params.bf16_base() + off) : nullptr,
            optim.grad_base() + off,
            optim.m_base() + off,
            optim.v_base() + off,
            (anchor_base != nullptr) ? (anchor_base + off) : nullptr,
            params.apply_wd_mask() + off,
            params.lr_group_id() + off,
            optim.grad_norm_sq(),
            optim.nonfinite_flag(),
            use_meta_spans ? optim.meta_spans() : nullptr,
            use_meta_spans ? optim.num_meta_spans() : 0
        };
        kernels::launch_v71_cautious_adamw_step(acfg, av, stream);
    };

    if (opt_cfg.kind == OptimizerKind::CautiousAdamW) {
        run_adamw_span(0U, total);
    } else {
        const auto& specs = params.specs();
        std::size_t span_start = 0U;
        std::size_t span_len = 0U;
        for (std::size_t i = 0U; i < specs.size(); ++i) {
            const auto& sp = specs[i];
            if (!sp.is_2d_muon || sp.shape.size() != 2U) {
                if (span_len == 0U) {
                    span_start = sp.offset_elems;
                }
                span_len += sp.numel;
                continue;
            }
            if (span_len > 0U) {
                run_adamw_span(span_start, span_len);
                span_len = 0U;
            }
            const int id = static_cast<int>(i);
            const float grp_wd =
                (sp.lr_group == LrGroup::Critic && opt_cfg.weight_decay_critic >= 0.0F)
                ? opt_cfg.weight_decay_critic
                : opt_cfg.weight_decay;
            const kernels::MuonPionConfig mcfg{
                static_cast<int>(sp.shape[0]),
                static_cast<int>(sp.shape[1]),
                5,
                lr_for_group(opt_cfg, sp.lr_group),
                opt_cfg.beta1,
                sp.apply_wd ? grp_wd : 0.0F,
                0.2F,
                opt_cfg.cautious,
                fair_sr,
                opt_cfg.sr_seed ^ static_cast<std::uint64_t>(i),
                optim.step(),
                opt_cfg.grad_scale
            };
            const kernels::MuonPionViews mv{
                params.f32_ptr(id),
                params.bf16_ptr(id),
                optim.grad_ptr(params, id),
                optim.m_base() + sp.offset_elems,
                optim.muon_scratch(),
                optim.grad_norm_sq(),
                opt_cfg.max_grad_norm,
                optim.nonfinite_flag()
            };
            kernels::launch_v71_muon_pion_step(mcfg, mv, stream);
        }
        if (span_len > 0U) {
            run_adamw_span(span_start, span_len);
        }
    }

    // Post-step unit-L2 row projection for SimBaV2 weight matrices (both AdamW and Muon).
    if (opt_cfg.lr_critic > 0.0F) {
        const int w_dim = params.config().width;
        const auto& ids = params.ids();
        const bool dual_h100 = hydra3::query_device_profile().is_h100 && (ids.simba_w1 >= 0) &&
            (ids.simba_w2 >= 0) &&
            kernels::try_launch_v71_simbav2_weight_l2_proj_dual_h100(
                                   {w_dim, w_dim, 1.0e-8F},
                                   {params.f32_ptr(ids.simba_w1),
                                    params.bf16_ptr(ids.simba_w1),
                                    optim.grad_ptr(params, ids.simba_w1),
                                    params.f32_ptr(ids.simba_w2),
                                    params.bf16_ptr(ids.simba_w2),
                                    optim.grad_ptr(params, ids.simba_w2),
                                    optim.nonfinite_flag()},
                                   stream
            );
        if (!dual_h100) {
            const kernels::SimBaV2WeightProjConfig pcfg{w_dim, w_dim, 1.0e-8F};
            for (const int id : {ids.simba_w1, ids.simba_w2}) {
                if (id >= 0) {
                    const kernels::SimBaV2WeightProjViews pv{
                        params.f32_ptr(id),
                        params.bf16_ptr(id),
                        optim.nonfinite_flag(),
                        optim.grad_ptr(params, id)
                    };
                    kernels::launch_v71_simbav2_weight_l2_proj(pcfg, pv, stream);
                }
            }
        }
    }
}

V71GraphedMinibatchTrainer::V71GraphedMinibatchTrainer(
    V71PolicyTrainer& trainer,
    V71TrainWorkspace& ws,
    V71OptimState& optim
)
    : trainer_(&trainer), ws_(&ws), optim_(&optim) {}

V71MinibatchStepStats V71GraphedMinibatchTrainer::run_microbatch(
    V71PolicyParams& params,
    const V71ForwardInputs& in,
    const V71BackwardGrads& grads,
    const V71OptimConfig& opt_cfg,
    int micro_idx,
    bool force_step,
    const V71PolicyParams* anchor_params,
    cudaStream_t stream
) {
    (void)micro_idx;
    V71MinibatchStepStats stats{};
    stats.opt_step = optim_->step();
    const int target_accum = std::max(opt_cfg.grad_accum, 1);

    auto finish = [&]() {
        finalize_accumulated_step(
            *trainer_,
            params,
            *optim_,
            opt_cfg,
            anchor_params,
            accum_count_,
            stats,
            stream
        );
    };

    if (in.batch <= 0) {
        if (force_step && accum_count_ > 0) {
            finish();
        }
        return stats;
    }

    const int cap_limit = std::min(in.cand_cap, ws_->max_cands);
    const bool cand_overflow = (in.total_cands > cap_limit) || (in.cand_cap > ws_->max_cands);
    const bool batch_overflow = (in.batch > ws_->max_batch);
    if (cand_overflow || batch_overflow) {
        const int over = cand_overflow ? std::max(1, in.total_cands - cap_limit) : 1;
        stats.cand_overflow_count = static_cast<std::uint32_t>(over);
        if (force_step && accum_count_ > 0) {
            finish();
        }
        return stats;
    }

    if (grads.zero_grad_first) {
        accum_count_ = 0;
    }
    V71BackwardGrads mb_grads = grads;
    mb_grads.zero_grad_first = (accum_count_ == 0);

    trainer_->forward(params, *ws_, in, stream);
    trainer_->backward(params, *ws_, *optim_, in, mb_grads, stream);
    ++accum_count_;

    if (accum_count_ >= target_accum || force_step) {
        finish();
    }
    return stats;
}

}  // namespace hydra3::v71
