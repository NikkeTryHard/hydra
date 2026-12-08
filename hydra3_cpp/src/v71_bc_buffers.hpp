#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

struct V71BcGraphMicroArgs;

namespace bc_detail {

inline constexpr std::size_t kTokElemsV71 =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

inline void cp_async(
    void* d,
    const void* src,
    std::size_t bytes,
    cudaMemcpyKind k,
    cudaStream_t s
) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(d, src, bytes, k, s), "v71 bc memcpy");
    }
}

struct CudaStreamGuard {
    cudaStream_t s = nullptr;

    CudaStreamGuard() = default;

    explicit CudaStreamGuard(int pri) {
        create(pri);
    }

    void create(int pri) {
        if (s == nullptr) {
            cuda_check(
                cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, pri),
                "v71 bc stream"
            );
        }
    }

    ~CudaStreamGuard() {
        if (s != nullptr) {
            (void)cudaStreamDestroy(s);
        }
    }

    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
    CudaStreamGuard(CudaStreamGuard&&) = delete;
    CudaStreamGuard& operator=(CudaStreamGuard&&) = delete;
};

struct StreamSyncGuard {
    cudaStream_t primary = nullptr;
    cudaStream_t secondary = nullptr;

    StreamSyncGuard(cudaStream_t a, cudaStream_t b) noexcept : primary(a), secondary(b) {}

    ~StreamSyncGuard() {
        if (primary != nullptr) {
            (void)cudaStreamSynchronize(primary);
        }
        if (secondary != nullptr && secondary != primary) {
            (void)cudaStreamSynchronize(secondary);
        }
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;

    CudaEventGuard() {
        cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "v71 bc event");
    }

    ~CudaEventGuard() {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
    }

    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;
    CudaEventGuard(CudaEventGuard&&) = delete;
    CudaEventGuard& operator=(CudaEventGuard&&) = delete;
};

#ifdef HYDRA3_HAS_BC_RUST

struct ManifestDel {
    void operator()(H3BcManifest* m) const noexcept {
        if (m != nullptr) {
            h3_bc_manifest_free(m);
        }
    }
};

struct StreamDel {
    void operator()(H3BcV71Stream* s) const noexcept {
        if (s != nullptr) {
            h3_bc_v71_stream_cancel(s);
            h3_bc_v71_stream_close(s);
        }
    }
};

struct V71PinnedChunk {
    std::unique_ptr<cli::PinnedBuffer<std::byte>> buf;
    H3BcV71ChunkDst dst{};

    template <typename Fn>
    void visit(std::size_t d, std::size_t a, const Fn& f) {
        f(dst.tokens_bf16, dst.tokens_cap_u16, d * kTokElemsV71);
        f(dst.actions_i8, dst.actions_cap_i8, a * kActionWidth);
        f(dst.offsets_u32, dst.offsets_cap, d);
        f(dst.legal_u8, dst.legal_cap, d);
        f(dst.chosen_u8, dst.chosen_cap, d);
        f(dst.soft_target4_f32, dst.soft_target4_cap, d * 4U);
        f(dst.final_rank_u8, dst.final_rank_cap, d);
        f(dst.actor_weight_f32, dst.actor_weight_cap, d);
        f(dst.forced_u8, dst.forced_cap, d);
        f(dst.b1_owner_u8, dst.b1_owner_cap, d * kTileFaces);
        f(dst.b2a_tenpai_u8, dst.b2a_tenpai_cap, d * 3U);
        f(dst.b2b_waits_u64, dst.b2b_waits_cap, d * 3U);
        f(dst.b3_delta_f32, dst.b3_delta_cap, d);
        f(dst.b3_outcome_u8, dst.b3_outcome_cap, d);
    }

    V71PinnedChunk(std::size_t d, std::size_t a) {
        ArenaPlanner p;
        std::array<std::size_t, 14U> offs{};
        std::size_t k = 0U;
        visit(d, a, [&](auto*& ptr, std::size_t& cap, std::size_t n) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            cap = n;
            offs[k++] = p.reserve<T>(n, 64U);
        });
        buf = std::make_unique<cli::PinnedBuffer<std::byte>>(p.total_bytes(64U));
        k = 0U;
        visit(d, a, [&](auto*& ptr, std::size_t&, std::size_t) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            ptr = reinterpret_cast<T*>(buf->data() + offs[k++]);
        });
    }
};

struct GpuChunkSlot {
    GpuArena arena;
    std::uint16_t* tok = nullptr;
    std::int8_t* act = nullptr;
    std::uint32_t* off = nullptr;
    std::uint8_t* lc = nullptr;
    std::uint8_t* ch = nullptr;
    float* st4 = nullptr;
    float* aw = nullptr;
    std::uint8_t* b1 = nullptr;
    std::uint8_t* b2a = nullptr;
    std::uint64_t* b2b = nullptr;
    float* b3d = nullptr;
    std::uint8_t* b3c = nullptr;
    bool has_belief = false;

    template <typename Fn>
    void visit(std::size_t d, std::size_t a, const Fn& f) {
        const bool hb = has_belief;
        f(tok, d * kTokElemsV71, true);
        f(act, a * kActionWidth, true);
        f(off, d, true);
        f(lc, d, true);
        f(ch, d, true);
        f(st4, d * 4U, true);
        f(aw, d, true);
        f(b1, d * kTileFaces, hb);
        f(b2a, d * 3U, hb);
        f(b2b, d * 3U, hb);
        f(b3d, d, hb);
        f(b3c, d, hb);
    }

    void init(std::size_t d, std::size_t a, bool belief) {
        has_belief = belief;
        ArenaPlanner p;
        std::array<std::size_t, 12U> offs{};
        std::size_t k = 0U;
        visit(d, a, [&](auto*& ptr, std::size_t n, bool on) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            offs[k++] = (on && n > 0U) ? p.reserve<T>(n, 64U) : 0U;
        });
        arena.allocate(p.total_bytes(256U));
        k = 0U;
        visit(d, a, [&](auto*& ptr, std::size_t n, bool on) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            const std::size_t o = offs[k++];
            ptr = (on && n > 0U) ? arena.at<T>(o) : nullptr;
        });
    }

    void upload_async(const H3BcV71ChunkDst& h, const H3BcChunkMeta& m, cudaStream_t s) const {
        const std::size_t d = m.decisions;
        cp_async(tok, h.tokens_bf16, d * kTokElemsV71 * 2U, cudaMemcpyHostToDevice, s);
        cp_async(act, h.actions_i8, m.action_rows * kActionWidth, cudaMemcpyHostToDevice, s);
        cp_async(off, h.offsets_u32, d * 4U, cudaMemcpyHostToDevice, s);
        cp_async(lc, h.legal_u8, d, cudaMemcpyHostToDevice, s);
        cp_async(ch, h.chosen_u8, d, cudaMemcpyHostToDevice, s);
        cp_async(st4, h.soft_target4_f32, d * 16U, cudaMemcpyHostToDevice, s);
        cp_async(aw, h.actor_weight_f32, d * 4U, cudaMemcpyHostToDevice, s);
        if (has_belief) {
            cp_async(b1, h.b1_owner_u8, d * 34U, cudaMemcpyHostToDevice, s);
            cp_async(b2a, h.b2a_tenpai_u8, d * 3U, cudaMemcpyHostToDevice, s);
            cp_async(b2b, h.b2b_waits_u64, d * 24U, cudaMemcpyHostToDevice, s);
            cp_async(b3d, h.b3_delta_f32, d * 4U, cudaMemcpyHostToDevice, s);
            cp_async(b3c, h.b3_outcome_u8, d, cudaMemcpyHostToDevice, s);
        }
    }
};

struct MbGpuBufs {
    GpuArena arena;
    std::uint32_t *perm = nullptr, *off = nullptr, *meta = nullptr;
    std::int8_t* desc = nullptr;
    std::uint8_t *lc = nullptr, *ch = nullptr, *b1 = nullptr, *b2a = nullptr, *b3c = nullptr;
    std::uint64_t* b2b = nullptr;
    float *tok = nullptr, *st4 = nullptr, *aw = nullptr, *b3d = nullptr;
    float *d_logits = nullptr, *d_val4 = nullptr, *d_b1 = nullptr, *d_b2a = nullptr;
    float *d_b2b = nullptr, *d_b3_hl = nullptr, *d_b3_cls = nullptr, *d_losses = nullptr;
    bool has_belief = false;

    template <typename Fn>
    void visit(const V71ModelConfig& cfg, std::size_t cc, int mb_i, int mc_i, const Fn& f) {
        const auto mb = static_cast<std::size_t>(mb_i);
        const auto mc = static_cast<std::size_t>(mc_i);
        const bool hb = has_belief;
        f(perm, cc, true);
        f(tok, mb * kTokElemsV71, true);
        f(desc, mc * kActionWidth, true);
        f(off, mb, true);
        f(lc, mb, true);
        f(ch, mb, true);
        f(st4, mb * 4U, true);
        f(aw, mb, true);
        f(b1, mb * kTileFaces, hb);
        f(b2a, mb * 3U, hb);
        f(b2b, mb * 3U, hb);
        f(b3d, mb, hb);
        f(b3c, mb, hb);
        f(meta, 2U, true);
        f(d_logits, mc, true);
        f(d_val4, mb * 4U, true);
        f(d_b1, mb * 34U * 4U, hb);
        f(d_b2a, mb * 3U, hb);
        f(d_b2b, mb * 3U * 34U, hb);
        f(d_b3_hl, mb * static_cast<std::size_t>(cfg.hl_gauss_bins), hb);
        f(d_b3_cls, mb * static_cast<std::size_t>(cfg.b3_outcome_classes), hb);
        f(d_losses, 10U, true);
    }

    void init(const V71ModelConfig& cfg, std::size_t cc, int mb, int mc, cudaStream_t s) {
        has_belief = (!cfg.is_priv_critic && cfg.enable_belief_heads);
        ArenaPlanner p;
        std::array<std::size_t, 22U> offs{};
        std::size_t k = 0U;
        visit(cfg, cc, mb, mc, [&](auto*& ptr, std::size_t n, bool on) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            offs[k++] = (on && n > 0U) ? p.reserve<T>(n, 64U) : 0U;
        });
        arena.allocate(p.total_bytes(256U));
        arena.zero_async(s);
        k = 0U;
        visit(cfg, cc, mb, mc, [&](auto*& ptr, std::size_t n, bool on) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            const std::size_t o = offs[k++];
            ptr = (on && n > 0U) ? arena.at<T>(o) : nullptr;
        });
    }
};

struct ChunkMetrics {
    double ce_sum = 0.0, ent_sum = 0.0, aw_sum = 0.0, val_sum = 0.0;
    double b1_sum = 0.0, b2a_sum = 0.0, b2b_sum = 0.0, b3_hl_sum = 0.0, b3_cls_sum = 0.0;
    double b_sum = 0.0, gn_sum = 0.0, gn_max = 0.0, last_lr = 0.0;
    std::uint32_t steps = 0U, clipped_steps = 0U, skips = 0U, overflows = 0U;
    std::size_t games_skipped = 0U;
};

struct BcRunState {
    V71CheckpointMeta base_meta{};
    V71BcStateJson cursor{};
    V71LrScheduleConfig lr_cfg{};
    V71OptimConfig opt_cfg{};
    std::uint64_t total_steps = 0U, total_skips = 0U, total_overflows = 0U;
    std::size_t chunks_this_run = 0U, last_eval_chunk = 0U;
    bool has_eval = false, hit_limit = false;
};

struct TrainCtx {
    const V71BcOptions* opt = nullptr;
    const H3BcManifest* manifest = nullptr;
    V71PolicyParams* params = nullptr;
    V71OptimState* optim = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71TrainWorkspace* tws = nullptr;
    V71PolicyTrainer* trainer = nullptr;
    const MbGpuBufs* mb = nullptr;
    cli::PinnedBuffer<std::uint32_t>* h_perm = nullptr;
    cli::PinnedBuffer<float>* h_lring = nullptr;
    cli::PinnedBuffer<float>* h_gn_sq = nullptr;
    cli::PinnedBuffer<std::uint32_t>* h_nf = nullptr;
    cli::PinnedBuffer<std::uint32_t>* h_ov = nullptr;
    BcRunState* rs = nullptr;
    cudaStream_t train_s = nullptr;
    cudaStream_t h2d_s = nullptr;
    bool has_val = false;
    bool async_h2d_ring = false;
};

struct BcStreamStrings {
    std::string assets;
    std::string grp;
    std::string player_weights;

    explicit BcStreamStrings(const V71BcOptions& opt)
        : assets(opt.assets_dir.string()),
          grp(opt.grp_weights_path.string()),
          player_weights(opt.player_weights_path.string()) {}
};

struct BcMicroStepMeta {
    int batch = 0;
    int total_cands = 0;
    int cand_cap = 0;
    float label_smoothing = 0.0F;
    bool zero_grad_first = false;
    const std::uint16_t* d_crit_idx = nullptr;
    int crit_active_count = 0;
    int crit_batch_cap = 0;
};

struct PrefetchOutcome {
    H3BcChunkMeta cm{};
    int rc = 0;
    bool uploaded = false;
    bool cuda_err = false;
    std::string err;
};

[[nodiscard]] inline const char* opt_name(OptimizerKind k) noexcept {
    return (k == OptimizerKind::MuonClipPion) ? "muon" : "adamw";
}

[[nodiscard]] inline const char* sched_name(LrScheduleKind k) noexcept {
    return (k == LrScheduleKind::Cosine) ? "cosine" : "wsd";
}

[[nodiscard]] inline kernels::BcV71GatherViews make_bc_gather_views(
    const MbGpuBufs& mb,
    const GpuChunkSlot& gpu,
    std::size_t pos
) noexcept {
    return kernels::BcV71GatherViews{mb.perm + pos, gpu.tok, gpu.act,    gpu.off, gpu.lc,  gpu.ch,
                                     gpu.st4,       gpu.aw,  gpu.b1,     gpu.b2a, gpu.b2b, gpu.b3d,
                                     gpu.b3c,       mb.tok,  mb.desc,    mb.off,  mb.lc,   mb.ch,
                                     mb.st4,        mb.aw,   mb.b1,      mb.b2a,  mb.b2b,  mb.b3d,
                                     mb.b3c,        mb.meta, mb.meta + 1};
}

[[nodiscard]] std::string format_argv_json(const std::vector<std::string>& args);

[[nodiscard]] V71CheckpointMeta make_save_meta(
    const BcRunState& rs,
    const V71PolicyParams& params,
    const V71OptimState* optim,
    bool save_opt
);

[[nodiscard]] BcRunState init_bc_run_state(
    V71BcOptions& opt,
    const std::vector<std::string>& args,
    const V71CheckpointMeta& loaded_meta
);

[[nodiscard]] std::unique_ptr<H3BcManifest, ManifestDel> open_bc_manifest_and_validate(
    V71BcOptions& opt,
    const BcRunState& rs,
    H3BcManifestSummary& msum
);

[[nodiscard]] H3BcV71StreamOpts make_bc_v71_stream_opts(
    const V71BcOptions& opt,
    const BcStreamStrings& strs,
    std::size_t chunk_decs,
    std::size_t act_cap,
    std::size_t ep,
    bool is_resume_ep
) noexcept;

[[nodiscard]] V71BcGraphMicroArgs make_bc_graph_micro_args(
    V71PolicyParams* params,
    V71PolicyTrainer* trainer,
    V71TrainWorkspace* tws,
    V71OptimState* optim,
    const MbGpuBufs& mb,
    const V71BcOptions& opt,
    const BcMicroStepMeta& meta
) noexcept;

void print_bc_start_json(
    const V71BcOptions& opt,
    const BcRunState& rs,
    std::uint32_t opt_step,
    const H3BcManifestSummary& msum
);

void print_bc_chunk_json(
    const BcRunState& rs,
    const ChunkMetrics& m,
    std::uint32_t opt_step,
    std::size_t decs,
    double ms
);

void print_bc_done_json(
    const V71BcOptions& opt,
    const BcRunState& rs,
    std::uint32_t opt_step,
    double ms
);

void save_bc_ckpt(const TrainCtx& ctx, const std::filesystem::path& path, bool with_opt);
void save_bc_step_snapshot(const TrainCtx& ctx);
void run_and_record_bc_eval(const TrainCtx& ctx);

void run_prefetch_and_h2d(
    H3BcV71Stream* st,
    H3BcV71ChunkDst* h_dst,
    const GpuChunkSlot* g_slot,
    cudaStream_t h2d_s,
    cudaEvent_t wait_chunk_done,
    cudaEvent_t rec_h2d_done,
    int dev_id,
    PrefetchOutcome& out
) noexcept;

[[nodiscard]] int parse_env_int_clamped(const char* name, int lo, int hi, int fallback) noexcept;

void run_bc_v71_ddp(
    const V71BcOptions& opt,
    const H3BcManifest* manifest,
    V71PolicyParams& rank0_params,
    V71OptimState& rank0_optim,
    V71PolicyRunner& rank0_runner,
    BcRunState& rs,
    const std::vector<int>& device_ids,
    bool has_val
);

[[nodiscard]] inline bool h100_bc_eval_fast_enabled() noexcept {
    const char* const env = std::getenv("HYDRA3_H100_BC_EVAL_FAST");
    return (env == nullptr) || (env[0] != '0');
}

[[nodiscard]] V71BcEvalResult run_v71_bc_validation_mjai_h100(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
);

#endif

[[nodiscard]] inline bool should_dispatch_v71_bc(const std::vector<std::string>& args) {
    static constexpr std::array<std::string_view, 16U> kBool = {
        "--resume",
        "--reset-cursor",
        "--allow-cold-opt",
        "--reset-best",
        "--eval-at-start",
        "--eval-only",
        "--tenhou-00a9-only",
        "--telemetry",
        "-v",
        "--verbose",
        "--no-cautious",
        "--cautious",
        "--cautious-wd",
        "--no-cautious-wd",
        "--detach-critic-enc",
        "--critic-subsample-kyoku",
    };
    int pos = 0;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--v71") {
            return true;
        }
        if (a.starts_with('-')) {
            i += (std::ranges::find(kBool, a) == kBool.end()) ? 1U : 0U;
        } else if (++pos == 2 && is_v71_checkpoint(a)) {
            return true;
        }
    }
    return false;
}

}  // namespace bc_detail
}  // namespace hydra3::v71
