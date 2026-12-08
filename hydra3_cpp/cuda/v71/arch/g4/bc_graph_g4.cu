#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71 {

namespace {

constexpr std::size_t kMaxCachedGraphs = 16U;

struct BucketChoice {
    int idx = 3;
    int cap = 0;
};

[[nodiscard]] BucketChoice select_bucket(int batch, int actual_cands, int max_cands) noexcept {
    const int cap_max = std::max(max_cands, 0);
    const auto b64 = static_cast<std::int64_t>(batch);
    const auto cap64 = static_cast<std::int64_t>(cap_max);
    const std::array<int, 4U> buckets{
        static_cast<int>(std::min<std::int64_t>(b64 * 12, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 16, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 24, cap64)),
        cap_max,
    };
    for (int i = 0; i < 4; ++i) {
        const int c = buckets[static_cast<std::size_t>(i)];
        if (c >= actual_cands) {
            return {i, c};
        }
    }
    return {3, cap_max};
}

struct GraphKey {
    int bucket_idx = 0;
    int bucket_cap = 0;
    int batch = 0;
    bool zero_grad_first = false;
    bool has_belief = false;
    bool detach_critic_enc = false;
    std::uint32_t value_coef_bits = 0U;
    std::uint32_t w_b1_bits = 0U;
    std::uint32_t w_b2a_bits = 0U;
    std::uint32_t w_b2b_bits = 0U;
    std::uint32_t w_b3_hl_bits = 0U;
    std::uint32_t w_b3_cls_bits = 0U;
    const void* params_ptr = nullptr;
    const void* trainer_ptr = nullptr;
    const void* tws_ptr = nullptr;
    const void* optim_ptr = nullptr;
    const void* tok_ptr = nullptr;
    const void* desc_ptr = nullptr;
    const void* off_ptr = nullptr;
    const void* lc_ptr = nullptr;
    const void* ch_ptr = nullptr;
    const void* st4_ptr = nullptr;
    const void* aw_ptr = nullptr;
    const void* b1_ptr = nullptr;
    const void* b2a_ptr = nullptr;
    const void* b2b_ptr = nullptr;
    const void* b3d_ptr = nullptr;
    const void* b3c_ptr = nullptr;
    const void* d_logits_ptr = nullptr;
    const void* d_val4_ptr = nullptr;
    const void* d_b1_ptr = nullptr;
    const void* d_b2a_ptr = nullptr;
    const void* d_b2b_ptr = nullptr;
    const void* d_b3_hl_ptr = nullptr;
    const void* d_b3_cls_ptr = nullptr;
    const void* d_losses_ptr = nullptr;

    [[nodiscard]] bool operator==(const GraphKey&) const noexcept = default;
};

[[nodiscard]] GraphKey make_graph_key(
    const V71BcGraphMicroArgs& a,
    const BucketChoice& bucket
) noexcept {
    return GraphKey{
        bucket.idx,
        bucket.cap,
        a.batch,
        a.zero_grad_first,
        a.has_belief,
        a.detach_critic_enc,
        std::bit_cast<std::uint32_t>(a.value_coef),
        std::bit_cast<std::uint32_t>(a.w_b1),
        std::bit_cast<std::uint32_t>(a.w_b2a),
        std::bit_cast<std::uint32_t>(a.w_b2b),
        std::bit_cast<std::uint32_t>(a.w_b3_hl),
        std::bit_cast<std::uint32_t>(a.w_b3_cls),
        a.params,
        a.trainer,
        a.tws,
        a.optim,
        a.tok,
        a.desc,
        a.off,
        a.lc,
        a.ch,
        a.st4,
        a.aw,
        a.b1,
        a.b2a,
        a.b2b,
        a.b3d,
        a.b3c,
        a.d_logits,
        a.d_val4,
        a.d_b1,
        a.d_b2a,
        a.d_b2b,
        a.d_b3_hl,
        a.d_b3_cls,
        a.d_losses,
    };
}

void execute_sequence(
    const V71BcGraphMicroArgs& args,
    int total_cands,
    int cand_cap,
    const float* d_label_smoothing,
    cudaStream_t stream
) {
    const V71PolicyParams& params = *args.params;
    const V71ModelConfig& cfg = params.config();
    V71TrainWorkspace& tws = *args.tws;
    const int b = args.batch;

    const V71ForwardInputs fi{
        args.tok,
        args.desc,
        args.off,
        args.lc,
        nullptr,
        b,
        total_cands,
        cand_cap,
    };
    args.trainer->forward(params, tws, fi, stream);

    const bool eff_belief = args.has_belief && !cfg.is_priv_critic && cfg.enable_belief_heads;
    const bool use_b12 = eff_belief && (args.w_b1 > 0.0F || args.w_b2a > 0.0F || args.w_b2b > 0.0F);
    const bool use_hl = eff_belief && (args.w_b3_hl > 0.0F) && (args.b3d != nullptr);
    const bool use_b3c = eff_belief && (args.w_b3_cls > 0.0F) && (args.b3c != nullptr);

    kernels::BcV71LossConfig lcfg{};
    lcfg.batch = b;
    lcfg.total_cands = total_cands;
    lcfg.cand_cap = cand_cap;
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
            "v71_bc_graph_g4 zero b12"
        );
    }

    if (args.d_losses != nullptr) {
        cuda_check(
            cudaMemsetAsync(args.d_losses + 9, 0, sizeof(float), stream),
            "v71_bc_graph_g4 zero hl"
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
    args.trainer->backward(params, tws, *args.optim, fi, bg, stream);
}

[[nodiscard]] bool try_capture_and_launch(
    const V71BcGraphMicroArgs& args,
    int bucket_cap,
    const float* d_label_smoothing,
    cudaStream_t stream,
    cudaGraphExec_t& out_exec
) {
    out_exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    bool seq_ok = true;
    try {
        execute_sequence(args, bucket_cap, bucket_cap, d_label_smoothing, stream);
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
        (void)cudaGetLastError();
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
    (void)cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || exec == nullptr) {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
        (void)cudaGetLastError();
        return false;
    }
    if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGetLastError();
        return false;
    }
    out_exec = exec;
    return true;
}

}  // namespace

struct V71BcGraphRunnerG4::Impl {
    struct Entry {
        GraphKey key{};
        cudaGraphExec_t exec = nullptr;
        std::uint64_t last_used = 0U;
        bool occupied = false;
        bool warmed_up = false;
    };

    std::array<Entry, kMaxCachedGraphs> entries{};
    std::uint64_t tick = 0U;
    std::uint64_t graph_replays = 0U;
    std::uint64_t eager_fallbacks = 0U;
    const float* zeroed_edit_in = nullptr;
    const float* zeroed_desc_in = nullptr;
    const __nv_bfloat16* zeroed_edit_in_bf16 = nullptr;
    const __nv_bfloat16* zeroed_desc_in_bf16 = nullptr;
    int zeroed_max_cands = 0;
    float* d_label_smoothing = nullptr;
    float* h_ls = nullptr;
    cudaEvent_t ls_copy_done = nullptr;
    std::uint32_t last_ls_bits = 0U;
    cudaStream_t last_ls_stream = nullptr;
    bool ls_initialized = false;
    bool ls_copy_recorded = false;
    bool capture_disabled = false;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    ~Impl() noexcept {
        clear_graphs();
        if (ls_copy_done != nullptr) {
            if (ls_copy_recorded) {
                (void)cudaEventSynchronize(ls_copy_done);
            }
            (void)cudaEventDestroy(ls_copy_done);
            ls_copy_done = nullptr;
        }
        if (h_ls != nullptr) {
            (void)cudaFreeHost(h_ls);
            h_ls = nullptr;
        }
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
            if (e.exec != nullptr) {
                (void)cudaGraphExecDestroy(e.exec);
            }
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
                "v71_bc_graph_g4 alloc d_label_smoothing"
            );
        }
        if (h_ls == nullptr) {
            cuda_check(
                cudaHostAlloc(reinterpret_cast<void**>(&h_ls), sizeof(float), cudaHostAllocDefault),
                "v71_bc_graph_g4 alloc h_ls"
            );
        }
        if (ls_copy_done == nullptr) {
            cuda_check(
                cudaEventCreateWithFlags(&ls_copy_done, cudaEventDisableTiming),
                "v71_bc_graph_g4 create ls_copy_done"
            );
        }
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(ls);
        if (ls_initialized && bits == last_ls_bits && stream == last_ls_stream) {
            return;
        }
        if (ls_copy_recorded) {
            cuda_check(cudaEventSynchronize(ls_copy_done), "v71_bc_graph_g4 wait ls copy");
        }
        *h_ls = ls;
        cuda_check(
            cudaMemcpyAsync(d_label_smoothing, h_ls, sizeof(float), cudaMemcpyHostToDevice, stream),
            "v71_bc_graph_g4 h2d label_smoothing"
        );
        cuda_check(cudaEventRecord(ls_copy_done, stream), "v71_bc_graph_g4 rec ls copy");
        ls_copy_recorded = true;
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
        auto zero_buf = [&](void* p, std::size_t bytes, const char* tag) {
            if (p != nullptr && bytes > 0U) {
                cuda_check(cudaMemsetAsync(p, 0, bytes, stream), tag);
            }
        };
        zero_buf(tws.edit_in, mc * 6U * w * sizeof(float), "v71_bc_graph_g4 zero edit_in");
        zero_buf(tws.desc_in, mc * 4U * w * sizeof(float), "v71_bc_graph_g4 zero desc_in");
        zero_buf(
            tws.edit_in_bf16,
            mc * 6U * w * sizeof(__nv_bfloat16),
            "v71_bc_graph_g4 zero edit_in_bf16"
        );
        zero_buf(
            tws.desc_in_bf16,
            mc * 4U * w * sizeof(__nv_bfloat16),
            "v71_bc_graph_g4 zero desc_in_bf16"
        );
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
        if (slot.exec != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaGraphExecDestroy(slot.exec);
            slot.exec = nullptr;
        }
        slot = Entry{};
        return slot;
    }
};

V71BcGraphRunnerG4::V71BcGraphRunnerG4() : impl_(std::make_unique<Impl>()) {}

V71BcGraphRunnerG4::~V71BcGraphRunnerG4() {
    invalidate();
}

void V71BcGraphRunnerG4::invalidate() {
    if (impl_) {
        impl_->clear_graphs();
    }
}

void V71BcGraphRunnerG4::reset_scorer_zeroed() noexcept {
    if (impl_) {
        impl_->reset_scorer_zeroed();
    }
}

std::uint64_t V71BcGraphRunnerG4::graph_replays() const noexcept {
    return impl_ ? impl_->graph_replays : 0U;
}

std::uint64_t V71BcGraphRunnerG4::eager_fallbacks() const noexcept {
    return impl_ ? impl_->eager_fallbacks : 0U;
}

void V71BcGraphRunnerG4::run_microbatch(const V71BcGraphMicroArgs& args, cudaStream_t stream) {
    if (args.batch <= 0 || args.params == nullptr || args.trainer == nullptr ||
        args.tws == nullptr || args.optim == nullptr) {
        return;
    }
    const int eff_max_cands = std::min(args.max_cands, args.tws->max_cands);
    const bool overflow = (args.batch > args.tws->max_batch) ||
        (args.max_cands > args.tws->max_cands) || (args.actual_cands < 0) ||
        (args.actual_cands > eff_max_cands) || (eff_max_cands < 0);
    if (overflow) {
        const int cap = std::max(eff_max_cands, 0);
        const int tc = std::clamp(args.actual_cands, 0, cap);
        execute_sequence(args, tc, cap, nullptr, stream);
        ++impl_->eager_fallbacks;
        return;
    }

    if (impl_->capture_disabled || stream == nullptr) {
        execute_sequence(args, args.actual_cands, eff_max_cands, nullptr, stream);
        ++impl_->eager_fallbacks;
        return;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
        (void)cudaGetLastError();
        execute_sequence(args, args.actual_cands, eff_max_cands, nullptr, stream);
        ++impl_->eager_fallbacks;
        return;
    }
    if (cap_status != cudaStreamCaptureStatusNone) {
        execute_sequence(args, args.actual_cands, eff_max_cands, nullptr, stream);
        ++impl_->eager_fallbacks;
        return;
    }

    // Zero padded scorer rows once before any bucketed warmup/capture so rows
    // [actual_cands, bucket_cap) stay finite and produce identically 0.0f grads.
    impl_->ensure_scorer_zeroed(args, stream);
    // Update the device label_smoothing scalar outside the graph so WSD decay
    // hits 100% CUDA Graph cache hits without recapturing or evicting entries.
    impl_->ensure_label_smoothing(args.label_smoothing, stream);

    const BucketChoice bucket = select_bucket(args.batch, args.actual_cands, eff_max_cands);
    const GraphKey key = make_graph_key(args, bucket);
    Impl::Entry* hit = impl_->find_entry(key);
    if (hit != nullptr && hit->exec != nullptr) {
        hit->last_used = ++impl_->tick;
        if (cudaGraphLaunch(hit->exec, stream) == cudaSuccess) {
            ++impl_->graph_replays;
            return;
        }
        (void)cudaGraphExecDestroy(hit->exec);
        hit->exec = nullptr;
        hit->occupied = false;
        (void)cudaGetLastError();
        impl_->capture_disabled = true;
        execute_sequence(args, args.actual_cands, eff_max_cands, nullptr, stream);
        ++impl_->eager_fallbacks;
        return;
    }

    if (hit != nullptr && hit->warmed_up) {
        cudaGraphExec_t exec = nullptr;
        if (try_capture_and_launch(args, bucket.cap, impl_->d_label_smoothing, stream, exec)) {
            hit->exec = exec;
            hit->last_used = ++impl_->tick;
            ++impl_->graph_replays;
            return;
        }
        impl_->capture_disabled = true;
        execute_sequence(args, args.actual_cands, eff_max_cands, nullptr, stream);
        ++impl_->eager_fallbacks;
        return;
    }

    Impl::Entry& slot = impl_->alloc_slot(stream);
    slot.key = key;
    slot.exec = nullptr;
    slot.occupied = true;
    slot.warmed_up = true;
    slot.last_used = ++impl_->tick;
    // First-seen key: run 1 eager warmup pass at bucket.cap so cuBLASLt caches
    // all plans before the next call enters stream capture.
    execute_sequence(args, bucket.cap, bucket.cap, impl_->d_label_smoothing, stream);
    ++impl_->eager_fallbacks;
}

namespace detail {

void run_v71_bc_microbatch_eager(const V71BcGraphMicroArgs& args, cudaStream_t stream) {
    execute_sequence(args, args.actual_cands, args.max_cands, nullptr, stream);
}

}  // namespace detail

}  // namespace hydra3::v71
