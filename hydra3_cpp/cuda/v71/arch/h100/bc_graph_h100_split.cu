#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/arena.hpp"
#include "v71/arch/h100/detail/bc_graph_h100_internal.hpp"

namespace hydra3::v71 {

namespace {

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

void execute_split_eager(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan& plan,
    int total_cands,
    int cand_cap,
    const float* d_label_smoothing,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream
) {
    const V71ForwardInputs fi = bc_graph_h100_detail::make_fwd_inputs(args, total_cands, cand_cap);
    const bool has_enc_grad =
        bc_graph_h100_detail::execute_stage0_heads(args, fi, d_label_smoothing, stream);
    record_stage_event(stage_evs, 0, stream);
    finish_split_remaining_eager(args, plan, fi, 1, has_enc_grad, stage_evs, stream);
}

[[nodiscard]] CaptureResult capture_split_entry(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan& plan,
    int bucket_cap,
    const float* d_label_smoothing,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream,
    std::array<cudaGraphExec_t, kMaxDdpSplitStages>& out_execs
) {
    out_execs.fill(nullptr);
    CaptureResult res{};

    const V71ForwardInputs fi = bc_graph_h100_detail::make_fwd_inputs(args, bucket_cap, bucket_cap);
    bool has_enc_grad = false;
    const bool cap0_ok = bc_graph_h100_detail::try_capture_single_stage(
        stream,
        [&]() {
            has_enc_grad =
                bc_graph_h100_detail::execute_stage0_heads(args, fi, d_label_smoothing, stream);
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
        bc_graph_h100_detail::destroy_exec_array(out_execs);
        (void)cudaGetLastError();
        res.status = CaptureStatus::FailedBeforeLaunch;
        return res;
    }
    const bool dw_overwrite_active = args.tws->h100_dw_overwrite_active;
    record_stage_event(stage_evs, 0, stream);

    for (int k = 1; k < plan.num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        if (!has_enc_grad) {
            record_stage_event(stage_evs, k, stream);
            continue;
        }
        const V71EncBwdRange range = plan.enc_ranges[static_cast<std::size_t>(k - 1)];
        const bool cap_ok = bc_graph_h100_detail::try_capture_single_stage(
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
            bc_graph_h100_detail::destroy_exec_array(out_execs);
            args.tws->h100_dw_overwrite_active = dw_overwrite_active;
            finish_split_remaining_eager(args, plan, fi, k, has_enc_grad, stage_evs, stream);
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

}  // namespace

void V71BcGraphRunnerH100::Impl::run_split(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan& plan,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream
) {
    if (plan.num_stages <= 0 || plan.num_stages > bc_graph_h100_detail::kMaxSplitStages) {
        throw std::invalid_argument("V71BcGraphRunnerH100::run_microbatch_split invalid plan");
    }
    if (args.batch <= 0 || args.params == nullptr || args.trainer == nullptr ||
        args.tws == nullptr || args.optim == nullptr) {
        for (int k = 0; k < plan.num_stages; ++k) {
            record_stage_event(stage_evs, k, stream);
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
        execute_split_eager(args, plan, tc, cap, nullptr, stage_evs, stream);
        ++eager_fallbacks;
        return;
    }
    if (!can_capture_on_stream(stream)) {
        execute_split_eager(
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

    const auto bucket =
        bc_graph_h100_detail::select_bucket_h100(args.batch, args.actual_cands, eff_max_cands);
    const auto key = bc_graph_h100_detail::make_graph_key(args, bucket, &plan);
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
                bc_graph_h100_detail::destroy_exec_array(hit->execs);
                hit->has_captured = false;
                hit->occupied = false;
                disable_capture("replay launch", k, total_stages, launch_err);
                if (k == 0) {
                    execute_split_eager(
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
                    const V71ForwardInputs fi =
                        bc_graph_h100_detail::make_fwd_inputs(args, bucket.cap, bucket.cap);
                    finish_split_remaining_eager(args, plan, fi, k, had_enc, stage_evs, stream);
                }
                ++eager_fallbacks;
                return;
            }
            record_stage_event(stage_evs, k, stream);
        }
        ++graph_replays;
        return;
    }

    if (hit != nullptr && hit->warmed_up) {
        std::array<cudaGraphExec_t, kMaxDdpSplitStages> execs{};
        const CaptureResult cap_res = capture_split_entry(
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
            hit->num_stages = plan.num_stages;
            hit->has_enc_grad = cap_res.has_enc_grad;
            hit->dw_overwrite_active = cap_res.dw_overwrite_active;
            hit->has_captured = true;
            hit->last_used = ++tick;
            ++graph_replays;
            return;
        }
        disable_capture("capture/launch", cap_res.fail_stage, plan.num_stages, cap_res.err);
        if (cap_res.status == CaptureStatus::FailedBeforeLaunch) {
            execute_split_eager(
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
    slot.num_stages = plan.num_stages;
    slot.occupied = true;
    slot.warmed_up = true;
    slot.last_used = ++tick;
    execute_split_eager(args, plan, bucket.cap, bucket.cap, d_label_smoothing, stage_evs, stream);
    ++eager_fallbacks;
}

void V71BcGraphRunnerH100::run_microbatch_split(
    const V71BcGraphMicroArgs& args,
    const V71DdpStagePlan& plan,
    const cudaEvent_t* stage_evs,
    cudaStream_t stream
) {
    impl_->run_split(args, plan, stage_evs, stream);
}

}  // namespace hydra3::v71
