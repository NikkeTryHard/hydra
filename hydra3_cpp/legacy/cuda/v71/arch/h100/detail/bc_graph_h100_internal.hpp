#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace bc_graph_h100_detail {

inline constexpr std::size_t kMaxCachedGraphsH100 = 24U;
inline constexpr int kMaxSplitStages = static_cast<int>(kMaxDdpSplitStages);

struct BucketChoice {
    int idx = 4;
    int cap = 0;
};

struct EncRangeKey {
    int block_hi = -1;
    int block_lo = 0;
    bool run_final_norm = true;
    bool run_stem = true;
    bool run_ffn = true;
    bool run_attn = true;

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

inline void destroy_exec_array(std::array<cudaGraphExec_t, kMaxDdpSplitStages>& execs) noexcept {
    for (cudaGraphExec_t& ex : execs) {
        if (ex != nullptr) {
            (void)cudaGraphExecDestroy(ex);
            ex = nullptr;
        }
    }
}

[[nodiscard]] inline BucketChoice select_bucket_h100(
    int batch,
    int actual_cands,
    int max_cands
) noexcept {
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

[[nodiscard]] GraphKey make_graph_key(
    const V71BcGraphMicroArgs& a,
    const BucketChoice& bucket,
    const V71DdpStagePlan* plan
) noexcept;

[[nodiscard]] V71ForwardInputs make_fwd_inputs(
    const V71BcGraphMicroArgs& args,
    int total_cands,
    int cand_cap
) noexcept;

[[nodiscard]] bool execute_stage0_heads(
    const V71BcGraphMicroArgs& args,
    const V71ForwardInputs& fi,
    const float* d_label_smoothing,
    cudaStream_t stream
);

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

}  // namespace bc_graph_h100_detail

struct V71BcGraphRunnerH100::Impl {
    struct Entry {
        bc_graph_h100_detail::GraphKey key{};
        std::array<cudaGraphExec_t, kMaxDdpSplitStages> execs{};
        int num_stages = 1;
        bool has_enc_grad = true;
        bool dw_overwrite_active = false;
        std::uint64_t last_used = 0U;
        bool occupied = false;
        bool warmed_up = false;
        bool has_captured = false;
    };

    std::array<Entry, bc_graph_h100_detail::kMaxCachedGraphsH100> entries{};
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
    ~Impl() noexcept;

    void reset_scorer_zeroed() noexcept {
        zeroed_edit_in = nullptr;
        zeroed_desc_in = nullptr;
        zeroed_edit_in_bf16 = nullptr;
        zeroed_desc_in_bf16 = nullptr;
        zeroed_max_cands = 0;
    }

    [[nodiscard]] Entry* find_entry(const bc_graph_h100_detail::GraphKey& key) noexcept {
        for (Entry& e : entries) {
            if (e.occupied && e.key == key) {
                return &e;
            }
        }
        return nullptr;
    }

    void clear_graphs() noexcept;
    void ensure_label_smoothing(float ls, cudaStream_t stream);
    void ensure_scorer_zeroed(const V71BcGraphMicroArgs& args, cudaStream_t stream);
    [[nodiscard]] Entry& alloc_slot(cudaStream_t stream) noexcept;
    void disable_capture(const char* phase, int stage, int total_stages, cudaError_t err) noexcept;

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

    void run_unified(const V71BcGraphMicroArgs& args, cudaStream_t stream);
    void run_split(
        const V71BcGraphMicroArgs& args,
        const V71DdpStagePlan& plan,
        const cudaEvent_t* stage_evs,
        cudaStream_t stream
    );
};

}  // namespace hydra3::v71
