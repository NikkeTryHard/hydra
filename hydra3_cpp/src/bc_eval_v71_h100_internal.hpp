#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"
#include "v71_bc_eval_metrics.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

inline constexpr int kValB = 512;
inline constexpr int kValCandCap = 8192;
inline constexpr int kProbeSpanB = 64;
inline constexpr int kProbeH100B = 128;
inline constexpr std::size_t kProbeMaxDecs = 16384U;
inline constexpr std::size_t kG1MaxDecs = 1024U;
inline constexpr std::size_t kProbeBufCap = 1024U;
inline constexpr std::size_t kMaxFlushSpans = 16U;

struct ProbeSpan {
    std::size_t src_pos = 0U;
    std::size_t np = 0U;
    std::size_t buf_row = 0U;
};

struct H100EvalGpuBufs {
    std::array<GpuChunkSlot, 2> slots{};
    GpuArena arena;
    std::array<std::uint8_t*, 2> c_rank{nullptr, nullptr};
    std::uint32_t* d_idx = nullptr;
    std::uint32_t* d_g1_idx = nullptr;
    float* d_probe_tok = nullptr;
    float* d_probe_enc = nullptr;
    std::uint8_t* mb_ch = nullptr;
    std::uint32_t* d_meta = nullptr;
    float* d_g1 = nullptr;
    float* d_probe_all = nullptr;
    double* d_acc = nullptr;
    bool has_belief = false;

    template <typename Fn>
    void visit(const V71ModelConfig& cfg, std::size_t cc, const Fn& f) {
        const auto mb = static_cast<std::size_t>(kValB);
        const auto tok_w =
            static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(cfg.width);
        const auto g1n =
            static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(cfg.heads) * 4U;
        f(c_rank[0], cc, true);
        f(c_rank[1], cc, true);
        f(d_idx, cc, true);
        f(d_g1_idx, kG1MaxDecs, true);
        f(d_probe_tok, static_cast<std::size_t>(kProbeH100B) * kTokElemsV71, true);
        f(d_probe_enc, kProbeBufCap * tok_w, has_belief);
        f(mb_ch, mb, true);
        f(d_meta, 2U, true);
        f(d_acc, kernels::kBcV71MetricsFloats, true);
        f(d_g1, g1n, true);
        f(d_probe_all, kMaxFlushSpans * 10U, has_belief);
    }

    void init(const V71ModelConfig& cfg, std::size_t cc, std::size_t ac, cudaStream_t s);
};

struct H100ValContext {
    const V71PolicyParams* ep = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71SharedForwardWorkspace* sh_ws = nullptr;
    V71RolloutGraphRunner* gr_run = nullptr;
    V71TrainWorkspace* tws = nullptr;
    V71PolicyTrainer* tr = nullptr;
    const H100EvalGpuBufs* g = nullptr;
    ProbeAccum* acc = nullptr;
    cli::PinnedBuffer<std::uint32_t>* h_g1_idx = nullptr;
    cli::PinnedBuffer<float>* h_g1 = nullptr;
    cli::PinnedBuffer<float>* h_probe_all = nullptr;
    cli::PinnedBuffer<float>* h_b2l = nullptr;
    cli::PinnedBuffer<float>* h_b3l = nullptr;
    cudaStream_t s = nullptr;
};

// Per-rank H100 validation runtime bundle shared by single-GPU and multi-GPU paths.
struct H100ValRuntime {
    V71SharedForwardWorkspace sh_ws;
    V71RolloutGraphRunner gr_run;
    V71TrainWorkspace tws;
    V71PolicyTrainer tr;
    H100EvalGpuBufs g{};
    cli::PinnedBuffer<std::uint32_t> h_g1_idx;
    cli::PinnedBuffer<float> h_g1;
    cli::PinnedBuffer<float> h_probe_all;
    cli::PinnedBuffer<float> h_b2l;
    cli::PinnedBuffer<float> h_b3l;

    H100ValRuntime(
        const V71ModelConfig& cfg,
        PrecisionMode prec,
        std::size_t cc,
        std::size_t ac,
        cudaStream_t comp_s
    );

    [[nodiscard]] H100ValContext make_context(
        const V71PolicyParams* ep,
        V71PolicyRunner* runner,
        ProbeAccum* acc,
        cudaStream_t comp_s
    ) noexcept {
        return H100ValContext{
            ep,
            runner,
            &sh_ws,
            &gr_run,
            &tws,
            &tr,
            &g,
            acc,
            &h_g1_idx,
            &h_g1,
            &h_probe_all,
            &h_b2l,
            &h_b3l,
            comp_s
        };
    }
};

struct H100ValStreams {
    CudaStreamGuard own_compute_s;
    cudaStream_t comp_s = nullptr;
    CudaStreamGuard h2d_s{0};
    CudaStreamGuard canary_s{0};
    CudaEventGuard eval_copy_done;
    std::array<CudaEventGuard, 2> h2d_done{};
    std::array<CudaEventGuard, 2> comp_done{};
    StreamSyncGuard exit_sync;
    StreamSyncGuard canary_exit_sync;

    explicit H100ValStreams(cudaStream_t ext_stream)
        : comp_s(
              (ext_stream == nullptr || ext_stream == cudaStreamLegacy)
                  ? (own_compute_s.create(0), own_compute_s.s)
                  : ext_stream
          ),
          exit_sync(comp_s, h2d_s.s),
          canary_exit_sync(canary_s.s, nullptr) {}

    void upload_slot(
        const H100EvalGpuBufs& g,
        std::size_t idx,
        const H3BcV71ChunkDst& dst,
        const H3BcChunkMeta& cm
    ) const {
        g.slots[idx].upload_async(dst, cm, h2d_s.s);
        cp_async(g.c_rank[idx], dst.final_rank_u8, cm.decisions, cudaMemcpyHostToDevice, h2d_s.s);
        cuda_check(cudaEventRecord(h2d_done[idx].ev, h2d_s.s), "h100 val rec h2d");
    }

    [[nodiscard]] std::array<double, kernels::kBcV71MetricsFloats> download_metrics(
        const H100EvalGpuBufs& g,
        const char* sync_label
    ) const {
        cli::PinnedBuffer<double> h_acc_pin(kernels::kBcV71MetricsFloats);
        cp_async(
            h_acc_pin.data(),
            g.d_acc,
            kernels::kBcV71MetricsFloats * sizeof(double),
            cudaMemcpyDeviceToHost,
            comp_s
        );
        cuda_check(cudaStreamSynchronize(comp_s), sync_label);
        std::array<double, kernels::kBcV71MetricsFloats> out{};
        std::copy_n(h_acc_pin.data(), out.size(), out.begin());
        return out;
    }
};

[[nodiscard]] const V71PolicyParams* prepare_eval_params_precision(
    const V71PolicyParams& params,
    PrecisionMode eval_precision,
    cudaStream_t stream,
    std::unique_ptr<V71PolicyParams>& eval_copy
);

[[nodiscard]] std::vector<ProbeSpan> build_probe_spans(
    std::size_t n_decs,
    std::size_t max_decs,
    std::size_t already_probed
);

[[nodiscard]] inline H3BcV71StreamOpts make_val_stream_opts(
    const V71BcOptions& opt,
    std::size_t cc,
    std::size_t ac,
    const std::string& assets_s
) noexcept {
    H3BcV71StreamOpts so{};
    so.use_val = 1;
    so.chunk_decisions = cc;
    so.max_action_rows = ac;
    so.num_workers = opt.num_workers;
    so.has_shuffle_seed = 1;
    so.shuffle_seed = derive_seed(opt.seed, "bc_v71/val", 0ULL);
    so.grp_lambda_mc = 1.0F;
    so.assets_dir_or_null = assets_s.empty() ? nullptr : assets_s.c_str();
    so.actor_weight_min = 1.0F;
    so.actor_weight_max = 1.0F;
    so.critic_subsample_kyoku = 0;
    return so;
}

void eval_chunk_v71_h100(
    const H3BcV71ChunkDst& host,
    const H3BcChunkMeta& cm,
    std::size_t slot_idx,
    std::size_t max_decs,
    const H100ValContext& ctx,
    std::size_t& seen,
    const std::vector<ProbeSpan>* prebuilt_spans = nullptr,
    std::size_t explicit_use_n = 0U,
    std::size_t g1_start_override = std::numeric_limits<std::size_t>::max()
);

}  // namespace hydra3::v71::bc_detail

#endif
