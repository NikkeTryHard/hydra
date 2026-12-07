#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71::bc_detail {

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
    void visit(std::size_t d, std::size_t a, Fn&& f) {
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
    void visit(std::size_t d, std::size_t a, Fn&& f) {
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
    void visit(const V71ModelConfig& cfg, std::size_t cc, int mb_i, int mc_i, Fn&& f) {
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

[[nodiscard]] inline const char* opt_name(OptimizerKind k) noexcept {
    return (k == OptimizerKind::MuonClipPion) ? "muon" : "adamw";
}

[[nodiscard]] inline const char* sched_name(LrScheduleKind k) noexcept {
    return (k == LrScheduleKind::Cosine) ? "cosine" : "wsd";
}

[[nodiscard]] inline std::string format_argv_json(const std::vector<std::string>& args) {
    std::string out = "[";
    for (std::size_t i = 0U; i < args.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += cli::json_escape(args[i]);
    }
    out.push_back(']');
    return out;
}

[[nodiscard]] inline V71CheckpointMeta make_save_meta(
    const BcRunState& rs,
    const V71PolicyParams& params,
    const V71OptimState* optim,
    bool save_opt
) {
    V71CheckpointMeta m = rs.base_meta;
    m.config = params.config();
    m.updates =
        (optim != nullptr) ? static_cast<std::uint64_t>(optim->step()) : rs.base_meta.updates;
    m.opt_step = (optim != nullptr) ? optim->step() : rs.base_meta.opt_step;
    m.has_optimizer = save_opt;
    m.bc_state_json = format_v71_bc_state_json(rs.cursor);
    return m;
}

inline void print_bc_start_json(
    const V71BcOptions& opt,
    const BcRunState& rs,
    std::uint32_t opt_step,
    const H3BcManifestSummary& msum
) {
    const BuildInfo& bi = get_build_info();
    std::print(
        R"({{"event":"bc_start","arch":"v7.1","precision":"{}","eval_precision":"{}","optimizer":"{}","lr_schedule":"{}","init":{},"out":{},"resume":{},"eval_only":{},"opt_step":{},"epoch":{},"chunk_idx":{},"start_game":{},"start_decision":{},"train_files":{},"val_files":{},"minibatch":{},"grad_accum":{},"num_gpus":{})",
        precision_mode_name(opt.precision),
        precision_mode_name(opt.eval_precision),
        opt_name(opt.optimizer),
        sched_name(opt.lr_schedule),
        cli::json_escape(opt.init_path.string()),
        cli::json_escape(opt.out_path.string()),
        opt.resume,
        opt.eval_only,
        opt_step,
        rs.cursor.epoch,
        rs.cursor.chunk_idx,
        opt.start_game,
        opt.start_decision,
        msum.train_count,
        msum.val_count,
        opt.minibatch,
        opt.grad_accum,
        opt.num_gpus
    );
    std::print(
        R"(,"lr":{:.8g},"min_lr":{:.8g},"beta1":{:.4f},"beta2":{:.4f},"eps":{:.3e},"weight_decay":{:.5f},"max_grad_norm":{:.3f},"cautious":{},"warmup_steps":{},"stable_steps":{},"total_steps":{},"snapshot_every_steps":{},"label_smoothing":{:.5f},"label_smoothing_end":{:.5f},"value_coef":{:.4f})",
        opt.lr,
        opt.min_lr,
        opt.beta1,
        opt.beta2,
        opt.eps,
        opt.weight_decay,
        opt.max_grad_norm,
        opt.cautious,
        opt.warmup_steps,
        opt.stable_steps,
        rs.lr_cfg.total_steps,
        opt.snapshot_every_steps,
        opt.label_smoothing,
        opt.label_smoothing_end,
        opt.value_coef
    );
    std::print(
        R"(,"critic_lr_scale":{:.4f},"critic_wd":{:.5f},"norm_wd":{:.5f},"cautious_wd":{},"detach_critic_enc":{},"critic_subsample_kyoku":{})",
        opt.critic_lr_scale,
        opt.critic_wd,
        opt.norm_wd,
        opt.cautious_wd,
        opt.detach_critic_enc,
        opt.critic_subsample_kyoku
    );
    std::println(
        R"(,"grp_lambda_mc":{:.3f},"actor_weight_min":{:.3f},"actor_weight_max":{:.3f},"w_b1":{:.3f},"w_b2a":{:.3f},"w_b2b":{:.3f},"w_b3_hl":{:.3f},"w_b3_cls":{:.3f},"augment":{},"reservoir_decisions":{},"git_sha":{},"git_dirty":{},"binary_sha256":{},"parent_ckpt_sha256":{}}})",
        opt.grp_lambda_mc,
        opt.actor_weight_min,
        opt.actor_weight_max,
        opt.w_b1,
        opt.w_b2a,
        opt.w_b2b,
        opt.w_b3_hl,
        opt.w_b3_cls,
        opt.augment_mode,
        opt.reservoir_decisions,
        cli::json_escape(bi.git_sha != nullptr ? bi.git_sha : "unknown"),
        bi.git_dirty,
        cli::json_escape(compute_self_binary_sha256()),
        cli::json_escape(rs.base_meta.parent_ckpt_sha256)
    );
    (void)std::fflush(stdout);
}

inline void print_bc_chunk_json(
    const BcRunState& rs,
    const ChunkMetrics& m,
    std::uint32_t opt_step,
    std::size_t decs,
    double ms
) {
    const auto div = [](double n, double d) {
        return (d > 0.0) ? (n / d) : 0.0;
    };
    const double dps = (ms > 0.0) ? (static_cast<double>(decs) / (ms * 1e-3)) : 0.0;
    const auto st = static_cast<double>(m.steps);
    std::println(
        R"({{"event":"bc_chunk","epoch":{},"chunk":{},"opt_step":{},"decisions":{},"decisions_seen":{},"games_skipped":{},"steps":{},"skips":{},"overflows":{},"lr":{:.8g},"grad_norm":{:.5f},"grad_norm_max":{:.5f},"grad_clip_frac":{:.4f},"ce":{:.6f},"entropy":{:.6f},"val_loss":{:.6f},"b1_loss":{:.6f},"b2a_loss":{:.6f},"b2b_loss":{:.6f},"b3_hl_loss":{:.6f},"b3_cls_loss":{:.6f},"chunk_ms":{:.2f},"dec_per_s":{:.0f}}})",
        rs.cursor.epoch,
        rs.cursor.chunk_idx,
        opt_step,
        decs,
        rs.cursor.decisions_seen,
        m.games_skipped,
        m.steps,
        m.skips,
        m.overflows,
        m.last_lr,
        div(m.gn_sum, st),
        m.gn_max,
        div(static_cast<double>(m.clipped_steps), st),
        div(m.ce_sum, m.aw_sum),
        div(m.ent_sum, m.aw_sum),
        div(m.val_sum, m.b_sum),
        div(m.b1_sum, m.b_sum),
        div(m.b2a_sum, m.b_sum),
        div(m.b2b_sum, m.b_sum),
        div(m.b3_hl_sum, m.b_sum),
        div(m.b3_cls_sum, m.b_sum),
        ms,
        dps
    );
    (void)std::fflush(stdout);
}

inline void print_bc_done_json(
    const V71BcOptions& opt,
    const BcRunState& rs,
    std::uint32_t opt_step,
    double ms
) {
    std::println(
        R"({{"event":"bc_done","checkpoint":{},"opt_step":{},"chunks":{},"decisions_seen":{},"steps_this_run":{},"skips":{},"overflows":{},"best_val_ce":{:.6f},"elapsed_ms":{:.2f}}})",
        cli::json_escape(opt.out_path.string()),
        opt_step,
        rs.cursor.chunk_idx,
        rs.cursor.decisions_seen,
        rs.total_steps,
        rs.total_skips,
        rs.total_overflows,
        rs.cursor.has_best_val_ce ? rs.cursor.best_val_ce : 0.0,
        ms
    );
    (void)std::fflush(stdout);
}

[[nodiscard]] inline BcRunState init_bc_run_state(
    V71BcOptions& opt,
    const std::vector<std::string>& args,
    const V71CheckpointMeta& loaded_meta
) {
    BcRunState rs{};
    rs.base_meta = loaded_meta;
    rs.base_meta.has_rng = true;
    rs.base_meta.rng_seed = opt.seed;
    rs.base_meta.precision = precision_mode_name(opt.precision);
    rs.base_meta.parent_ckpt_path = opt.init_path.string();
    rs.base_meta.parent_ckpt_sha256 = compute_file_sha256(opt.init_path);
    rs.base_meta.cli_argv_json = format_argv_json(args);
    rs.base_meta.phase_idx = opt.resume ? (loaded_meta.phase_idx + 1U) : 0U;
    rs.base_meta.lineage_json = append_resume_lineage_json(
        loaded_meta.lineage_json,
        rs.base_meta.phase_idx,
        loaded_meta.updates,
        rs.base_meta.parent_ckpt_sha256
    );
    if (opt.resume && !loaded_meta.bc_state_json.empty()) {
        rs.cursor = parse_v71_bc_state_json(loaded_meta.bc_state_json);
        if (opt.reset_cursor) {
            rs.cursor.epoch = 0U;
            rs.cursor.next_game_cursor = 0U;
            rs.cursor.next_decision_offset = 0U;
        } else {
            if (!opt.start_game_set) {
                opt.start_game = rs.cursor.next_game_cursor;
            }
            if (!opt.start_decision_set) {
                opt.start_decision = rs.cursor.next_decision_offset;
            }
        }
        if (opt.reset_best) {
            rs.cursor.has_best_val_ce = false;
            rs.cursor.best_val_ce = 1e30;
        }
    }
    rs.lr_cfg = {
        opt.lr_schedule,
        opt.lr,
        opt.min_lr,
        opt.warmup_steps,
        opt.stable_steps,
        (opt.total_steps > 0U) ? opt.total_steps : opt.max_steps
    };
    rs.opt_cfg.kind = opt.optimizer;
    rs.opt_cfg.beta1 = opt.beta1;
    rs.opt_cfg.beta2 = opt.beta2;
    rs.opt_cfg.eps = opt.eps;
    rs.opt_cfg.weight_decay = opt.weight_decay;
    rs.opt_cfg.weight_decay_critic = opt.critic_wd;
    rs.opt_cfg.norm_wd = opt.norm_wd;
    rs.opt_cfg.max_grad_norm = opt.max_grad_norm;
    rs.opt_cfg.grad_accum = opt.grad_accum;
    rs.opt_cfg.cautious = opt.cautious;
    rs.opt_cfg.cautious_wd = opt.cautious_wd;
    rs.opt_cfg.sr_seed = derive_seed(opt.seed, "bc_v71/sr", 0ULL);
    return rs;
}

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

}  // namespace hydra3::v71::bc_detail
