#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>

#include "hydra3/arena.hpp"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace {

constexpr std::size_t kMaxCachedGraphsH100 = 24U;
constexpr int kMaxSplitStages = static_cast<int>(kMaxDdpSplitStages);

__global__ void v71_set_scalar_f32_kernel(float* dst, float val) {
    *dst = val;
}

struct BucketChoice {
    int idx = 4;
    int cap = 0;
};

[[nodiscard]] BucketChoice select_bucket_h100(int batch, int actual_cands, int max_cands) noexcept {
    const int cap_max = std::max(max_cands, 0);
    const auto b64 = static_cast<std::int64_t>(batch);
    const auto cap64 = static_cast<std::int64_t>(cap_max);
    const std::array<int, 4U> buckets{
        static_cast<int>(std::min<std::int64_t>(b64 * 8, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 10, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 12, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 16, cap64)),
    };
    for (int i = 0; i < 4; ++i) {
        const int c = buckets[static_cast<std::size_t>(i)];
        if (c >= actual_cands) {
            return {i, c};
        }
    }
    return {4, cap_max};
}

struct EncRangeKey {
    int block_hi = -1;
    int block_lo = 0;
    bool run_final_norm = true;
    bool run_stem = true;

    [[nodiscard]] bool operator==(const EncRangeKey&) const noexcept = default;
};

struct GraphKey {
    int bucket_idx = 0;
    int bucket_cap = 0;
    int batch = 0;
    int crit_batch_cap = 0;
    bool is_split = false;
    int num_stages = 1;
    std::array<EncRangeKey, kMaxDdpSplitStages - 1U> enc_ranges{};
    bool zero_grad_first = false;
    bool has_belief = false;
    bool detach_critic_enc = false;
    std::uint32_t value_coef_bits = 0U;
    std::uint32_t w_b1_bits = 0U;
    std::uint32_t w_b2a_bits = 0U;
    std::uint32_t w_b2b_bits = 0U;
    std::uint32_t w_b3_hl_bits = 0U;
    std::uint32_t w_b3_cls_bits = 0U;
    std::array<const void*, 25U> ptrs{};

    [[nodiscard]] bool operator==(const GraphKey&) const noexcept = default;
};

[[nodiscard]] GraphKey make_graph_key(
    const V71BcGraphMicroArgs& a,
    const BucketChoice& bucket,
    const V71DdpStagePlan* plan
) noexcept {
    const bool is_split = (plan != nullptr);
    const bool use_crit = (a.crit_batch_cap > 0) && (a.crit_active_idx != nullptr);
    const int eff_crit_cap = use_crit ? a.crit_batch_cap : 0;
    const void* const eff_crit_idx = use_crit ? a.crit_active_idx : nullptr;
    std::array<EncRangeKey, kMaxDdpSplitStages - 1U> rngs{};
    if (is_split) {
        const int n_enc = std::clamp(plan->num_stages - 1, 0, kMaxSplitStages - 1);
        for (int i = 0; i < n_enc; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const V71EncBwdRange& r = plan->enc_ranges[iu];
            rngs[iu] = EncRangeKey{r.block_hi, r.block_lo, r.run_final_norm, r.run_stem};
        }
    }
    return GraphKey{
        bucket.idx,
        bucket.cap,
        a.batch,
        eff_crit_cap,
        is_split,
        is_split ? plan->num_stages : 1,
        rngs,
        a.zero_grad_first,
        a.has_belief,
        a.detach_critic_enc,
        std::bit_cast<std::uint32_t>(a.value_coef),
        std::bit_cast<std::uint32_t>(a.w_b1),
        std::bit_cast<std::uint32_t>(a.w_b2a),
        std::bit_cast<std::uint32_t>(a.w_b2b),
        std::bit_cast<std::uint32_t>(a.w_b3_hl),
        std::bit_cast<std::uint32_t>(a.w_b3_cls),
        {a.params,  a.trainer,  a.tws,      a.optim,     a.tok,  a.desc,  a.off,
         a.lc,      a.ch,       a.st4,      a.aw,        a.b1,   a.b2a,   a.b2b,
         a.b3d,     a.b3c,      a.d_logits, a.d_val4,    a.d_b1, a.d_b2a, a.d_b2b,
         a.d_b3_hl, a.d_b3_cls, a.d_losses, eff_crit_idx},
    };
}

[[nodiscard]] V71ForwardInputs make_fwd_inputs(
    const V71BcGraphMicroArgs& args,
    int total_cands,
    int cand_cap
) noexcept {
    const V71ModelConfig& cfg = args.params->config();
    const bool eff_belief = args.has_belief && !cfg.is_priv_critic && cfg.enable_belief_heads;
    const bool use_b12 = eff_belief && (args.w_b1 > 0.0F || args.w_b2a > 0.0F || args.w_b2b > 0.0F);
    const bool use_hl = eff_belief && (args.w_b3_hl > 0.0F) && (args.b3d != nullptr);
    const bool use_b3c = eff_belief && (args.w_b3_cls > 0.0F) && (args.b3c != nullptr);
    const bool use_crit = (args.crit_batch_cap > 0) && (args.crit_active_idx != nullptr);

    // Dead-forward-head gating: BC never uses value_hl; skip unused belief heads too.
    return V71ForwardInputs{
        args.tok,
        args.desc,
        args.off,
        args.lc,
        nullptr,
        args.batch,
        total_cands,
        cand_cap,
        false,
        use_b12,
        use_hl || use_b3c,
        use_crit ? args.crit_active_idx : nullptr,
        use_crit ? args.crit_active_count : 0,
        use_crit ? args.crit_batch_cap : 0,
    };
}

[[nodiscard]] bool execute_stage0_heads(
    const V71BcGraphMicroArgs& args,
    const V71ForwardInputs& fi,
    const float* d_label_smoothing,
    cudaStream_t stream
) {
    const V71PolicyParams& params = *args.params;
    const V71ModelConfig& cfg = params.config();
    V71TrainWorkspace& tws = *args.tws;
    const int b = args.batch;

    args.trainer->forward(params, tws, fi, stream);

    const bool eff_belief = args.has_belief && !cfg.is_priv_critic && cfg.enable_belief_heads;
    const bool use_b12 = eff_belief && (args.w_b1 > 0.0F || args.w_b2a > 0.0F || args.w_b2b > 0.0F);
    const bool use_hl = eff_belief && (args.w_b3_hl > 0.0F) && (args.b3d != nullptr);
    const bool use_b3c = eff_belief && (args.w_b3_cls > 0.0F) && (args.b3c != nullptr);

    kernels::BcV71LossConfig lcfg{};
    lcfg.batch = b;
    lcfg.total_cands = fi.total_cands;
    lcfg.cand_cap = fi.cand_cap;
    lcfg.value_coef = args.value_coef;
    lcfg.label_smoothing = args.label_smoothing;
    lcfg.w_b3_cls = args.w_b3_cls;
    lcfg.b3_classes = cfg.b3_outcome_classes;
    const kernels::BcV71LossViews lv{
        tws.logits,
        args.desc,
        args.off,
        args.lc,
        args.ch,
        args.aw,
        tws.value_4c,
        args.st4,
        use_b3c ? tws.b3_cls_logits : nullptr,
        use_b3c ? args.b3c : nullptr,
        args.d_logits,
        (args.value_coef > 0.0F) ? args.d_val4 : nullptr,
        use_b3c ? args.d_b3_cls : nullptr,
        args.d_losses,
        d_label_smoothing,
    };
    kernels::launch_v71_bc_loss_bwd(lcfg, lv, stream);

    if (use_b12) {
        const kernels::BeliefV71Config bcfg{
            b,
            cfg.belief_rank,
            args.w_b1,
            args.w_b2a,
            args.w_b2b,
            args.w_b3_hl,
            args.w_b3_cls,
            cfg.hl_gauss_bins,
            cfg.b3_outcome_classes,
        };
        const kernels::BeliefV71LossViews blv{
            tws.b1_logits,
            args.b1,
            tws.b2a_logits,
            args.b2a,
            tws.b2b_logits,
            args.b2b,
            nullptr,
            (args.w_b1 > 0.0F) ? args.d_b1 : nullptr,
            (args.w_b2a > 0.0F) ? args.d_b2a : nullptr,
            (args.w_b2b > 0.0F) ? args.d_b2b : nullptr,
            (args.d_losses != nullptr) ? (args.d_losses + 6) : nullptr,
        };
        kernels::launch_v71_belief_loss_bwd(bcfg, blv, stream);
    } else if (args.d_losses != nullptr) {
        cuda_check(
            cudaMemsetAsync(args.d_losses + 6, 0, 3U * sizeof(float), stream),
            "v71_bc_graph_h100 zero b12"
        );
    }

    if (args.d_losses != nullptr) {
        cuda_check(
            cudaMemsetAsync(args.d_losses + 9, 0, sizeof(float), stream),
            "v71_bc_graph_h100 zero hl"
        );
    }
    if (use_hl) {
        kernels::launch_v71_hl_gauss_loss_bwd(
            {b, cfg.hl_gauss_bins, -1.0F, 1.0F, 0.075F, args.w_b3_hl},
            {tws.b3_hl_logits,
             args.b3d,
             nullptr,
             args.d_b3_hl,
             (args.d_losses != nullptr) ? (args.d_losses + 9) : nullptr,
             nullptr},
            stream
        );
    }

    const V71BackwardGrads bg{
        args.d_logits,
        (args.value_coef > 0.0F) ? args.d_val4 : nullptr,
        nullptr,
        (eff_belief && args.w_b1 > 0.0F) ? args.d_b1 : nullptr,
        (eff_belief && args.w_b2a > 0.0F) ? args.d_b2a : nullptr,
        (eff_belief && args.w_b2b > 0.0F) ? args.d_b2b : nullptr,
        use_hl ? args.d_b3_hl : nullptr,
        use_b3c ? args.d_b3_cls : nullptr,
        args.detach_critic_enc,
        args.zero_grad_first,
    };
    return args.trainer->backward_heads(params, tws, *args.optim, fi, bg, stream);
}

void record_stage_event(const cudaEvent_t* stage_evs, int k, cudaStream_t stream) {
    if (stage_evs != nullptr && stage_evs[k] != nullptr) {
        cuda_check(cudaEventRecord(stage_evs[k], stream), "v71_bc_graph_h100 rec stage ev");
    }
}

void finish_split_remaining_eager(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan& plan,
    const V71ForwardInputs& fi,
    int start_stage,
    bool has_enc_grad,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream
) {
    for (int k = start_stage; k < plan.num_stages; ++k) {
        if (has_enc_grad) {
            args.trainer->backward_encoder_range(
                *args.params,
                *args.tws,
                *args.optim,
                fi,
                plan.enc_ranges[static_cast<std::size_t>(k - 1)],
                stream
            );
        }
        record_stage_event(stage_evs, k, stream);
    }
}

void execute_eager_any(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan* plan,
    int total_cands,
    int cand_cap,
    const float* d_label_smoothing,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream
) {
    const V71ForwardInputs fi = make_fwd_inputs(args, total_cands, cand_cap);
    const bool has_enc_grad = execute_stage0_heads(args, fi, d_label_smoothing, stream);
    if (plan == nullptr) {
        if (has_enc_grad) {
            args.trainer->backward_encoder_range(
                *args.params,
                *args.tws,
                *args.optim,
                fi,
                V71EncBwdRange{-1, 0, true, true},
                stream
            );
        }
        return;
    }
    record_stage_event(stage_evs, 0, stream);
    finish_split_remaining_eager(args, *plan, fi, 1, has_enc_grad, stage_evs, stream);
}

template <typename Fn>
[[nodiscard]] bool try_capture_single_stage(
    cudaStream_t stream,
    Fn&& body,
    cudaGraphExec_t& out_exec,
    cudaError_t& out_err
) {
    out_exec = nullptr;
    out_err = cudaSuccess;
    const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (begin_err != cudaSuccess) {
        out_err = begin_err;
        (void)cudaGetLastError();
        return false;
    }
    bool seq_ok = true;
    try {
        body();
    } catch (...) {
        seq_ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
    const cudaError_t sticky_err = cudaGetLastError();
    if (!seq_ok || end_err != cudaSuccess || sticky_err != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
        out_err = (sticky_err != cudaSuccess)
            ? sticky_err
            : ((end_err != cudaSuccess) ? end_err : cudaErrorUnknown);
        (void)cudaGetLastError();
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    cudaError_t inst_err =
        cudaGraphInstantiate(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
    if (inst_err != cudaSuccess) {
        (void)cudaGetLastError();
        exec = nullptr;
        inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
    }
    (void)cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || exec == nullptr) {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
        out_err = (inst_err != cudaSuccess) ? inst_err : cudaErrorUnknown;
        (void)cudaGetLastError();
        return false;
    }
    out_exec = exec;
    return true;
}

enum class CaptureStatus : std::uint8_t {
    Succeeded = 0,
    FailedBeforeLaunch = 1,
    FailedMidwayRecovered = 2,
};

struct CaptureResult {
    CaptureStatus status = CaptureStatus::FailedBeforeLaunch;
    bool has_enc_grad = false;
    bool dw_overwrite_active = false;
    cudaError_t err = cudaSuccess;
    int fail_stage = 0;
};

void destroy_exec_array(std::array<cudaGraphExec_t, kMaxDdpSplitStages>& execs) noexcept {
    for (cudaGraphExec_t& ex : execs) {
        if (ex != nullptr) {
            (void)cudaGraphExecDestroy(ex);
            ex = nullptr;
        }
    }
}

[[nodiscard]] CaptureResult try_capture_and_launch_any(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan* plan,
    int bucket_cap,
    const float* d_label_smoothing,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream,
    std::array<cudaGraphExec_t, kMaxDdpSplitStages>& out_execs
) {
    out_execs.fill(nullptr);
    CaptureResult res{};

    if (plan == nullptr) {
        const bool ok = try_capture_single_stage(
            stream,
            [&]() {
                execute_eager_any(
                    args,
                    nullptr,
                    bucket_cap,
                    bucket_cap,
                    d_label_smoothing,
                    nullptr,
                    stream
                );
            },
            out_execs[0],
            res.err
        );
        const cudaError_t launch_err = ok ? cudaGraphLaunch(out_execs[0], stream) : res.err;
        if (!ok || launch_err != cudaSuccess) {
            if (ok) {
                res.err = launch_err;
            }
            res.fail_stage = 0;
            destroy_exec_array(out_execs);
            (void)cudaGetLastError();
            res.status = CaptureStatus::FailedBeforeLaunch;
            return res;
        }
        res.status = CaptureStatus::Succeeded;
        return res;
    }

    const V71ForwardInputs fi = make_fwd_inputs(args, bucket_cap, bucket_cap);
    bool has_enc_grad = false;
    const bool cap0_ok = try_capture_single_stage(
        stream,
        [&]() {
            has_enc_grad = execute_stage0_heads(args, fi, d_label_smoothing, stream);
        },
        out_execs[0],
        res.err
    );
    const cudaError_t launch0_err = cap0_ok ? cudaGraphLaunch(out_execs[0], stream) : res.err;
    if (!cap0_ok || launch0_err != cudaSuccess) {
        if (cap0_ok) {
            res.err = launch0_err;
        }
        res.fail_stage = 0;
        destroy_exec_array(out_execs);
        (void)cudaGetLastError();
        res.status = CaptureStatus::FailedBeforeLaunch;
        return res;
    }
    const bool dw_overwrite_active = args.tws->h100_dw_overwrite_active;
    record_stage_event(stage_evs, 0, stream);

    for (int k = 1; k < plan->num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        if (!has_enc_grad) {
            record_stage_event(stage_evs, k, stream);
            continue;
        }
        const V71EncBwdRange range = plan->enc_ranges[static_cast<std::size_t>(k - 1)];
        const bool cap_ok = try_capture_single_stage(
            stream,
            [&]() {
                args.trainer->backward_encoder_range(
                    *args.params,
                    *args.tws,
                    *args.optim,
                    fi,
                    range,
                    stream
                );
            },
            out_execs[ku],
            res.err
        );
        const cudaError_t launch_err = cap_ok ? cudaGraphLaunch(out_execs[ku], stream) : res.err;
        if (!cap_ok || launch_err != cudaSuccess) {
            if (cap_ok) {
                res.err = launch_err;
            }
            res.fail_stage = k;
            (void)cudaGetLastError();
            (void)cudaStreamSynchronize(stream);
            destroy_exec_array(out_execs);
            args.tws->h100_dw_overwrite_active = dw_overwrite_active;
            finish_split_remaining_eager(args, *plan, fi, k, has_enc_grad, stage_evs, stream);
            res.status = CaptureStatus::FailedMidwayRecovered;
            return res;
        }
        record_stage_event(stage_evs, k, stream);
    }

    res.status = CaptureStatus::Succeeded;
    res.has_enc_grad = has_enc_grad;
    res.dw_overwrite_active = dw_overwrite_active;
    return res;
}

void verify_stage_plan_partition(const V71DdpStagePlan& plan, std::size_t total_numel) {
    std::array<V71DdpBucketSpan, kMaxDdpSplitStages * 2U> spans{};
    std::size_t count = 0U;
    for (int k = 0; k < plan.num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const int n_sp = plan.bucket_spans[ku];
        if (n_sp < 1 || n_sp > 2) {
            throw std::logic_error("make_v71_ddp_stage_plan: invalid bucket span count");
        }
        for (int j = 0; j < n_sp; ++j) {
            const V71DdpBucketSpan sp = plan.buckets[ku][static_cast<std::size_t>(j)];
            if (sp.numel > 0U) {
                if (count >= spans.size()) {
                    throw std::logic_error("make_v71_ddp_stage_plan: bucket span count overflow");
                }
                spans[count++] = sp;
            }
        }
    }
    for (std::size_t i = 1U; i < count; ++i) {
        const V71DdpBucketSpan key = spans[i];
        std::size_t pos = i;
        while (pos > 0U && spans[pos - 1U].off_elems > key.off_elems) {
            spans[pos] = spans[pos - 1U];
            --pos;
        }
        spans[pos] = key;
    }
    std::size_t cursor = 0U;
    for (std::size_t i = 0U; i < count; ++i) {
        if (spans[i].off_elems != cursor) {
            throw std::logic_error("make_v71_ddp_stage_plan: non-contiguous or overlapping bucket");
        }
        cursor += spans[i].numel;
    }
    if (cursor != total_numel) {
        throw std::logic_error("make_v71_ddp_stage_plan: bucket union != total_numel");
    }
}

}  // namespace

V71DdpStagePlan make_v71_ddp_stage_plan(const V71PolicyParams& params) {
    const V71ModelConfig& cfg = params.config();
    const V71ParamIds& ids = params.ids();
    const auto& specs = params.specs();
    const std::size_t total = params.total_numel();
    const int depth = cfg.depth;
    if (depth <= 0 || ids.pma_q < 0 || ids.attnres_q < 0 ||
        static_cast<int>(ids.blocks.size()) != depth) {
        throw std::invalid_argument("make_v71_ddp_stage_plan: invalid V71PolicyParams layout");
    }

    auto off_of = [&](int id) noexcept -> std::size_t {
        return specs[static_cast<std::size_t>(id)].offset_elems;
    };
    const std::size_t off_ar = off_of(ids.attnres_q);
    const std::size_t off_pma = off_of(ids.pma_q);

    V71DdpStagePlan plan{};
    plan.buckets[0][0] = V71DdpBucketSpan{off_pma, total - off_pma};
    plan.bucket_spans[0] = 1;

    const auto set_stage = [&](int idx, V71EncBwdRange rng, std::size_t lo, std::size_t hi) {
        const auto iu = static_cast<std::size_t>(idx);
        plan.enc_ranges[iu - 1U] = rng;
        plan.buckets[iu][0] = V71DdpBucketSpan{lo, hi - lo};
        plan.bucket_spans[iu] = 1;
    };
    const auto set_final = [&](int idx, V71EncBwdRange rng, std::size_t end_a) {
        const auto iu = static_cast<std::size_t>(idx);
        plan.enc_ranges[iu - 1U] = rng;
        plan.buckets[iu][0] = V71DdpBucketSpan{0U, end_a};
        plan.buckets[iu][1] = V71DdpBucketSpan{off_ar, off_pma - off_ar};
        plan.bucket_spans[iu] = 2;
    };

    if (depth == 8) {
        const std::size_t off_b6 = off_of(ids.blocks[6U].norm_attn);
        const std::size_t off_b4 = off_of(ids.blocks[4U].norm_attn);
        const std::size_t off_b2 = off_of(ids.blocks[2U].norm_attn);
        const std::size_t off_b1 = off_of(ids.blocks[1U].norm_attn);
        const std::size_t off_b0 = off_of(ids.blocks[0U].norm_attn);
        plan.num_stages = 7;
        set_stage(1, V71EncBwdRange{7, 6, true, false}, off_b6, off_ar);
        set_stage(2, V71EncBwdRange{5, 4, false, false}, off_b4, off_b6);
        set_stage(3, V71EncBwdRange{3, 2, false, false}, off_b2, off_b4);
        set_stage(4, V71EncBwdRange{1, 1, false, false}, off_b1, off_b2);
        set_stage(5, V71EncBwdRange{0, 0, false, false}, off_b0, off_b1);
        // block_hi = 0, block_lo = 1 skips the block loop (block_hi < 0 maps to depth - 1)
        // and runs only the Stem + AttnRes/final_norm tail bucket (251.9 KB).
        set_final(6, V71EncBwdRange{0, 1, false, true}, off_b0);
    } else if (depth >= 2) {
        const std::size_t off_b1 = off_of(ids.blocks[1U].norm_attn);
        plan.num_stages = 3;
        set_stage(1, V71EncBwdRange{depth - 1, 1, true, false}, off_b1, off_ar);
        set_final(2, V71EncBwdRange{0, 0, false, true}, off_b1);
    } else {
        plan.num_stages = 2;
        set_final(1, V71EncBwdRange{0, 0, true, true}, off_ar);
    }

    verify_stage_plan_partition(plan, total);
    return plan;
}

struct V71BcGraphRunnerH100::Impl {
    struct Entry {
        GraphKey key{};
        std::array<cudaGraphExec_t, kMaxDdpSplitStages> execs{};
        int num_stages = 1;
        bool has_enc_grad = true;
        bool dw_overwrite_active = false;
        std::uint64_t last_used = 0U;
        bool occupied = false;
        bool warmed_up = false;
        bool has_captured = false;
    };

    std::array<Entry, kMaxCachedGraphsH100> entries{};
    std::uint64_t tick = 0U;
    std::uint64_t graph_replays = 0U;
    std::uint64_t eager_fallbacks = 0U;
    const float* zeroed_edit_in = nullptr;
    const float* zeroed_desc_in = nullptr;
    const __nv_bfloat16* zeroed_edit_in_bf16 = nullptr;
    const __nv_bfloat16* zeroed_desc_in_bf16 = nullptr;
    int zeroed_max_cands = 0;
    float* d_label_smoothing = nullptr;
    std::uint32_t last_ls_bits = 0U;
    cudaStream_t last_ls_stream = nullptr;
    bool ls_initialized = false;
    bool capture_disabled = false;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    ~Impl() noexcept {
        clear_graphs();
        if (d_label_smoothing != nullptr) {
            (void)cudaFree(d_label_smoothing);
            d_label_smoothing = nullptr;
        }
    }

    void reset_scorer_zeroed() noexcept {
        zeroed_edit_in = nullptr;
        zeroed_desc_in = nullptr;
        zeroed_edit_in_bf16 = nullptr;
        zeroed_desc_in_bf16 = nullptr;
        zeroed_max_cands = 0;
    }

    void clear_graphs() noexcept {
        for (Entry& e : entries) {
            destroy_exec_array(e.execs);
            e = Entry{};
        }
        reset_scorer_zeroed();
        ls_initialized = false;
        last_ls_stream = nullptr;
        capture_disabled = false;
    }

    void ensure_label_smoothing(float ls, cudaStream_t stream) {
        if (d_label_smoothing == nullptr) {
            cuda_check(
                cudaMalloc(reinterpret_cast<void**>(&d_label_smoothing), sizeof(float)),
                "v71_bc_graph_h100 alloc d_label_smoothing"
            );
        }
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(ls);
        if (ls_initialized && bits == last_ls_bits && stream == last_ls_stream) {
            return;
        }
        // Zero-sync async device update: eliminates host-GPU drain during Phase 1B WSD decay.
        v71_set_scalar_f32_kernel<<<1U, 1U, 0U, stream>>>(d_label_smoothing, ls);
        cuda_check(cudaGetLastError(), "v71_bc_graph_h100 set label_smoothing");
        ls_initialized = true;
        last_ls_bits = bits;
        last_ls_stream = stream;
    }

    void ensure_scorer_zeroed(const V71BcGraphMicroArgs& args, cudaStream_t stream) {
        const V71TrainWorkspace& tws = *args.tws;
        if (tws.edit_in == zeroed_edit_in && tws.desc_in == zeroed_desc_in &&
            tws.edit_in_bf16 == zeroed_edit_in_bf16 && tws.desc_in_bf16 == zeroed_desc_in_bf16 &&
            tws.max_cands == zeroed_max_cands) {
            return;
        }
        const auto w = static_cast<std::size_t>(args.params->config().width);
        const auto mc = static_cast<std::size_t>(std::max(tws.max_cands, 0));
        const std::array<std::pair<void*, std::size_t>, 4U> bufs{{
            {tws.edit_in, mc * 6U * w * sizeof(float)},
            {tws.desc_in, mc * 4U * w * sizeof(float)},
            {tws.edit_in_bf16, mc * 6U * w * sizeof(__nv_bfloat16)},
            {tws.desc_in_bf16, mc * 4U * w * sizeof(__nv_bfloat16)},
        }};
        for (const auto& [p, bytes] : bufs) {
            if (p != nullptr && bytes > 0U) {
                cuda_check(cudaMemsetAsync(p, 0, bytes, stream), "v71_bc_graph_h100 zero scorer");
            }
        }
        zeroed_edit_in = tws.edit_in;
        zeroed_desc_in = tws.desc_in;
        zeroed_edit_in_bf16 = tws.edit_in_bf16;
        zeroed_desc_in_bf16 = tws.desc_in_bf16;
        zeroed_max_cands = tws.max_cands;
    }

    [[nodiscard]] Entry* find_entry(const GraphKey& key) noexcept {
        for (Entry& e : entries) {
            if (e.occupied && e.key == key) {
                return &e;
            }
        }
        return nullptr;
    }

    [[nodiscard]] Entry& alloc_slot(cudaStream_t stream) noexcept {
        std::size_t victim = 0U;
        for (std::size_t i = 0U; i < entries.size(); ++i) {
            if (!entries[i].occupied) {
                return entries[i];
            }
            if (entries[i].last_used < entries[victim].last_used) {
                victim = i;
            }
        }
        Entry& slot = entries[victim];
        if (slot.has_captured) {
            (void)cudaStreamSynchronize(stream);
            destroy_exec_array(slot.execs);
        }
        slot = Entry{};
        return slot;
    }

    void disable_capture(const char* phase, int stage, int total_stages, cudaError_t err) noexcept {
        if (!capture_disabled) {
            std::fprintf(
                stderr,
                "[hydra3] V71BcGraphRunnerH100 disabling CUDA graph capture: "
                "%s failed at stage %d/%d (%d: %s)\n",
                phase,
                stage,
                total_stages,
                static_cast<int>(err),
                cudaGetErrorString(err)
            );
            capture_disabled = true;
        }
    }

    [[nodiscard]] bool can_capture_on_stream(cudaStream_t stream) const noexcept {
        if (capture_disabled || stream == nullptr) {
            return false;
        }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return cap_status == cudaStreamCaptureStatusNone;
    }

    void run_impl(
        const V71BcGraphMicroArgs& args,
        const V71DdpStagePlan* plan,
        const cudaEvent_t* stage_evs,
        cudaStream_t stream
    ) {
        if (plan != nullptr && (plan->num_stages <= 0 || plan->num_stages > kMaxSplitStages)) {
            throw std::invalid_argument("V71BcGraphRunnerH100::run_microbatch_split invalid plan");
        }
        if (args.batch <= 0 || args.params == nullptr || args.trainer == nullptr ||
            args.tws == nullptr || args.optim == nullptr) {
            if (plan != nullptr) {
                for (int k = 0; k < plan->num_stages; ++k) {
                    record_stage_event(stage_evs, k, stream);
                }
            }
            return;
        }

        const int eff_max_cands = std::min(args.max_cands, args.tws->max_cands);
        const bool overflow = (args.batch > args.tws->max_batch) ||
            (args.max_cands > args.tws->max_cands) || (args.actual_cands < 0) ||
            (args.actual_cands > eff_max_cands) || (eff_max_cands < 0);
        if (overflow) {
            const int cap = std::max(eff_max_cands, 0);
            const int tc = std::clamp(args.actual_cands, 0, cap);
            execute_eager_any(args, plan, tc, cap, nullptr, stage_evs, stream);
            ++eager_fallbacks;
            return;
        }
        if (!can_capture_on_stream(stream)) {
            execute_eager_any(
                args,
                plan,
                args.actual_cands,
                eff_max_cands,
                nullptr,
                stage_evs,
                stream
            );
            ++eager_fallbacks;
            return;
        }

        ensure_scorer_zeroed(args, stream);
        ensure_label_smoothing(args.label_smoothing, stream);

        const BucketChoice bucket =
            select_bucket_h100(args.batch, args.actual_cands, eff_max_cands);
        const GraphKey key = make_graph_key(args, bucket, plan);
        Entry* hit = find_entry(key);
        if (hit != nullptr && hit->has_captured) {
            hit->last_used = ++tick;
            for (int k = 0; k < hit->num_stages; ++k) {
                cudaGraphExec_t ex = hit->execs[static_cast<std::size_t>(k)];
                const cudaError_t launch_err =
                    (ex != nullptr) ? cudaGraphLaunch(ex, stream) : cudaSuccess;
                if (launch_err != cudaSuccess) {
                    (void)cudaGetLastError();
                    (void)cudaStreamSynchronize(stream);
                    const bool had_enc = hit->has_enc_grad;
                    const bool had_dw_overwrite = hit->dw_overwrite_active;
                    const int total_stages = hit->num_stages;
                    destroy_exec_array(hit->execs);
                    hit->has_captured = false;
                    hit->occupied = false;
                    disable_capture("replay launch", k, total_stages, launch_err);
                    if (k == 0 || plan == nullptr) {
                        execute_eager_any(
                            args,
                            plan,
                            args.actual_cands,
                            eff_max_cands,
                            nullptr,
                            stage_evs,
                            stream
                        );
                    } else {
                        args.tws->h100_dw_overwrite_active = had_dw_overwrite;
                        const V71ForwardInputs fi = make_fwd_inputs(args, bucket.cap, bucket.cap);
                        finish_split_remaining_eager(
                            args,
                            *plan,
                            fi,
                            k,
                            had_enc,
                            stage_evs,
                            stream
                        );
                    }
                    ++eager_fallbacks;
                    return;
                }
                if (plan != nullptr) {
                    record_stage_event(stage_evs, k, stream);
                }
            }
            ++graph_replays;
            return;
        }

        if (hit != nullptr && hit->warmed_up) {
            std::array<cudaGraphExec_t, kMaxDdpSplitStages> execs{};
            const CaptureResult cap_res = try_capture_and_launch_any(
                args,
                plan,
                bucket.cap,
                d_label_smoothing,
                stage_evs,
                stream,
                execs
            );
            if (cap_res.status == CaptureStatus::Succeeded) {
                hit->execs = execs;
                hit->num_stages = (plan != nullptr) ? plan->num_stages : 1;
                hit->has_enc_grad = cap_res.has_enc_grad;
                hit->dw_overwrite_active = cap_res.dw_overwrite_active;
                hit->has_captured = true;
                hit->last_used = ++tick;
                ++graph_replays;
                return;
            }
            disable_capture(
                "capture/launch",
                cap_res.fail_stage,
                (plan != nullptr) ? plan->num_stages : 1,
                cap_res.err
            );
            if (cap_res.status == CaptureStatus::FailedBeforeLaunch) {
                execute_eager_any(
                    args,
                    plan,
                    args.actual_cands,
                    eff_max_cands,
                    nullptr,
                    stage_evs,
                    stream
                );
            }
            ++eager_fallbacks;
            return;
        }

        Entry& slot = alloc_slot(stream);
        slot.key = key;
        slot.num_stages = (plan != nullptr) ? plan->num_stages : 1;
        slot.occupied = true;
        slot.warmed_up = true;
        slot.last_used = ++tick;
        execute_eager_any(args, plan, bucket.cap, bucket.cap, d_label_smoothing, stage_evs, stream);
        ++eager_fallbacks;
    }
};

V71BcGraphRunnerH100::V71BcGraphRunnerH100() : impl_(std::make_unique<Impl>()) {}

V71BcGraphRunnerH100::~V71BcGraphRunnerH100() {
    invalidate();
}

void V71BcGraphRunnerH100::invalidate() {
    if (impl_) {
        impl_->clear_graphs();
    }
}

void V71BcGraphRunnerH100::reset_scorer_zeroed() noexcept {
    if (impl_) {
        impl_->reset_scorer_zeroed();
    }
}

std::uint64_t V71BcGraphRunnerH100::graph_replays() const noexcept {
    return impl_ ? impl_->graph_replays : 0U;
}

std::uint64_t V71BcGraphRunnerH100::eager_fallbacks() const noexcept {
    return impl_ ? impl_->eager_fallbacks : 0U;
}

void V71BcGraphRunnerH100::run_microbatch(const V71BcGraphMicroArgs& args, cudaStream_t stream) {
    impl_->run_impl(args, nullptr, nullptr, stream);
}

void V71BcGraphRunnerH100::run_microbatch_split(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan& plan,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream
) {
    impl_->run_impl(args, &plan, stage_evs, stream);
}

}  // namespace hydra3::v71
