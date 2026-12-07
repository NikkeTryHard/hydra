#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/arena.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace detail {

struct V71LinearFwdArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode precision = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* x_f32 = nullptr;
    const float* w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    const float* bias_f32 = nullptr;
    float* y_f32 = nullptr;
    __nv_bfloat16* bf16_x = nullptr;
    bool accumulate = false;
};

void v71_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t s);
void v71_linear_fwd(const V71LinearFwdArgs& a, cudaStream_t s);

void v71_linear_fwd_precast_bf16(const V71LinearFwdArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool can_bf16 = (a.precision == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_x != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (can_bf16) {
        const GemmKey key{
            a.m,
            a.n,
            a.k,
            GemmDtype::BF16_OUT_FP32,
            false,
            true,
            GemmEpilogue::Default,
            a.accumulate
        };
        a.cublas->gemm(key, a.bf16_x, a.w_bf16, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
        return;
    }
    v71_linear_fwd(a, s);
}

struct V71BwdLinearArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode mode = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* dy = nullptr;
    const float* x_or_w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    float* out_f32 = nullptr;
    __nv_bfloat16* bf16_a = nullptr;
    __nv_bfloat16* bf16_b = nullptr;
    bool accumulate = false;
    bool dy_already_bf16 = false;
};

void v71_linear_bwd_dx(const V71BwdLinearArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_a != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const std::size_t dy_elems =
                static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, dy_elems, false, 0ULL, 0U, s);
        }
        const GemmKey key{
            a.m,
            a.k,
            a.n,
            GemmDtype::BF16_OUT_FP32,
            false,
            false,
            GemmEpilogue::Default,
            a.accumulate
        };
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
    const bool bf16 = (a.mode == PrecisionMode::Bf16Sr) && (a.bf16_a != nullptr) &&
        (a.bf16_b != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (bf16) {
        if (!a.dy_already_bf16) {
            const std::size_t dy_elems =
                static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n);
            kernels::launch_v71_cast_f32_to_bf16(a.dy, a.bf16_a, dy_elems, false, 0ULL, 0U, s);
        }
        const std::size_t x_elems = static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.k);
        kernels::launch_v71_cast_f32_to_bf16(a.x_or_w_f32, a.bf16_b, x_elems, false, 0ULL, 0U, s);
        a.cublas->linear_bwd_dw_bf16_f32(a.m, a.n, a.k, a.bf16_a, a.bf16_b, a.out_f32, true, s);
        return;
    }
    if (a.mode == PrecisionMode::Tf32) {
        a.cublas->linear_bwd_dw_tf32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, true, s);
    } else {
        a.cublas->linear_bwd_dw_fp32(a.m, a.n, a.k, a.dy, a.x_or_w_f32, a.out_f32, true, s);
    }
}

namespace {

constexpr int kAuxGradThreads = 256;

__global__ void __launch_bounds__(kAuxGradThreads, 4) v71_bias_bwd_accum_kernel(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    int rows,
    int cols
) {
    const int col = static_cast<int>(blockIdx.x) * kAuxGradThreads + static_cast<int>(threadIdx.x);
    if (col >= cols) {
        return;
    }
    const auto cols_sz = static_cast<std::size_t>(cols);
    const auto col_sz = static_cast<std::size_t>(col);
    float acc = 0.0F;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        acc += dy[static_cast<std::size_t>(r) * cols_sz + col_sz];
    }
    if (acc != 0.0F) {
        atomicAdd(dbias + col, acc);
    }
}

}  // namespace

void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || dy == nullptr || dbias == nullptr) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>((cols + kAuxGradThreads - 1) / kAuxGradThreads),
        static_cast<unsigned int>(std::min(rows, 64))
    );
    v71_bias_bwd_accum_kernel<<<grid, kAuxGradThreads, 0U, s>>>(dy, dbias, rows, cols);
}

}  // namespace detail

namespace {

constexpr int kLoopThreads = 256;
constexpr unsigned int kMaxLoopBlocks = 1024U;

__global__ void __launch_bounds__(
    kLoopThreads,
    4
) v71_scale_f32_kernel(float* __restrict__ data, std::size_t numel, float scale) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < numel; i += stride) {
        data[i] *= scale;
    }
}

void scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s) {
    if (data == nullptr || numel == 0U || scale == 1.0F) {
        return;
    }
    const std::size_t need = (numel + static_cast<std::size_t>(kLoopThreads) - 1U) /
        static_cast<std::size_t>(kLoopThreads);
    const unsigned int grid =
        static_cast<unsigned int>(std::min<std::size_t>(need, kMaxLoopBlocks));
    v71_scale_f32_kernel<<<grid, kLoopThreads, 0U, s>>>(data, numel, scale);
}

[[nodiscard]] float lr_for_group(const V71OptimConfig& cfg, LrGroup grp) noexcept {
    if (grp == LrGroup::Encoder) {
        return cfg.lr_enc;
    }
    if (grp == LrGroup::Scorer) {
        return cfg.lr_scorer;
    }
    return cfg.lr_critic;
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
    if (accum_count > 1) {
        scale_f32_inplace(
            optim.grad_base(),
            params.total_numel(),
            1.0F / static_cast<float>(accum_count),
            stream
        );
    }

    const std::uint32_t prev_step = optim.step();
    trainer.optimizer_step(params, optim, opt_cfg, anchor_params, stream);

    float h_norm_sq = 0.0F;
    std::uint32_t h_nonfinite = 0U;
    cuda_check(
        cudaMemcpyAsync(
            &h_norm_sq,
            optim.grad_norm_sq(),
            sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "V71GraphedMinibatchTrainer read grad_norm_sq"
    );
    cuda_check(
        cudaMemcpyAsync(
            &h_nonfinite,
            optim.nonfinite_flag(),
            sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "V71GraphedMinibatchTrainer read nonfinite_flag"
    );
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
    kernels::launch_v71_grad_norm_sq(
        optim.grad_base(),
        total,
        optim.grad_norm_sq(),
        optim.nonfinite_flag(),
        stream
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
            opt_cfg.sr_seed ^ static_cast<std::uint64_t>(off)
        };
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
            optim.nonfinite_flag()
        };
        kernels::launch_v71_cautious_adamw_step(acfg, av, stream);
    };

    if (opt_cfg.kind == OptimizerKind::CautiousAdamW) {
        run_adamw_span(0U, total);
        return;
    }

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
        const kernels::MuonPionConfig mcfg{
            static_cast<int>(sp.shape[0]),
            static_cast<int>(sp.shape[1]),
            5,
            lr_for_group(opt_cfg, sp.lr_group),
            opt_cfg.beta1,
            sp.apply_wd ? opt_cfg.weight_decay : 0.0F,
            0.2F,
            opt_cfg.cautious,
            fair_sr,
            opt_cfg.sr_seed ^ static_cast<std::uint64_t>(i),
            optim.step()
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

    if (in.batch <= 0) {
        if (force_step && accum_count_ > 0) {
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
    }
    return stats;
}

}  // namespace hydra3::v71
