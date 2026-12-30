#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
#include <numbers>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/slot_layout.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

double compute_effective_lr(const hydra3::OptimizerConfig& opt_cfg, std::uint32_t step) noexcept {
    const auto lr = static_cast<double>(opt_cfg.lr);
    const auto min_lr = static_cast<double>(opt_cfg.min_lr);
    const std::uint32_t eff_step = (step > 0U) ? step : 1U;
    if (opt_cfg.warmup_steps > 0U && eff_step <= opt_cfg.warmup_steps) {
        return lr * (static_cast<double>(eff_step) / static_cast<double>(opt_cfg.warmup_steps));
    }
    if (opt_cfg.total_steps > opt_cfg.warmup_steps) {
        const double prog = std::clamp(
            static_cast<double>(eff_step - opt_cfg.warmup_steps) /
                static_cast<double>(opt_cfg.total_steps - opt_cfg.warmup_steps),
            0.0,
            1.0
        );
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + std::cos(std::numbers::pi * prog));
    }
    return lr;
}

BcOptions parse_bc_options(const std::vector<std::string>& args) {
    BcOptions opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto sz_u64 = [&](const char* f) {
            return static_cast<std::size_t>(parse_u64(require_arg(args, i, f), f));
        };
        auto u32_arg = [&](const char* f) {
            return static_cast<std::uint32_t>(parse_u64(require_arg(args, i, f), f));
        };
        auto pos_int = [&](const char* f) {
            return parse_pos_int(require_arg(args, i, f), f);
        };
        if (a == "--epochs") {
            opt.epochs = pos_int("--epochs");
        } else if (a == "--minibatch") {
            opt.minibatch = pos_int("--minibatch");
        } else if (a == "--grad-accum") {
            opt.grad_accum = pos_int("--grad-accum");
        } else if (a == "--lr") {
            opt.lr = parse_pos_float(require_arg(args, i, "--lr"), "--lr");
        } else if (a == "--min-lr") {
            opt.min_lr = parse_nonneg_float(require_arg(args, i, "--min-lr"), "--min-lr");
        } else if (a == "--warmup-steps") {
            opt.warmup_steps = u32_arg("--warmup-steps");
        } else if (a == "--total-steps") {
            opt.total_steps = u32_arg("--total-steps");
        } else if (a == "--precision") {
            opt.use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else if (a == "--seed") {
            opt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--chunk-decisions") {
            opt.chunk_decisions = static_cast<std::size_t>(pos_int("--chunk-decisions"));
        } else if (a == "--workers") {
            opt.num_workers = sz_u64("--workers");
        } else if (a == "--start-game") {
            opt.start_game = sz_u64("--start-game");
            opt.start_game_set = true;
        } else if (a == "--start-decision") {
            opt.start_decision = sz_u64("--start-decision");
            opt.start_decision_set = true;
        } else if (a == "--resume") {
            opt.resume = true;
        } else if (a == "--reset-best") {
            opt.reset_best = true;
        } else if (a == "--eval-at-start") {
            opt.eval_at_start = true;
        } else if (a == "--val-games") {
            opt.val_games = sz_u64("--val-games");
        } else if (a == "--val-decisions") {
            opt.val_decisions = sz_u64("--val-decisions");
        } else if (a == "--eval-every-chunks") {
            opt.eval_every_chunks = sz_u64("--eval-every-chunks");
        } else if (a == "--save-every-chunks") {
            opt.save_every_chunks = sz_u64("--save-every-chunks");
        } else if (a == "--snapshot-dir") {
            opt.snapshot_dir = require_arg(args, i, "--snapshot-dir");
        } else if (a == "--snapshot-every-chunks") {
            opt.snapshot_every_chunks = sz_u64("--snapshot-every-chunks");
        } else if (a == "--max-chunks") {
            opt.max_chunks = sz_u64("--max-chunks");
        } else if (a == "--best-out") {
            opt.best_out_path = require_arg(args, i, "--best-out");
        } else if (a == "--manifest") {
            opt.manifest_path = require_arg(args, i, "--manifest");
        } else if (a == "--dirs") {
            opt.dirs_csv = std::string(require_arg(args, i, "--dirs"));
        } else if (a == "--val-dirs") {
            opt.val_dirs_csv = std::string(require_arg(args, i, "--val-dirs"));
        } else if (a == "--tenhou-00a9-only") {
            opt.tenhou_00a9_only = true;
        } else if (a == "--value-coef") {
            opt.value_coef =
                parse_nonneg_float(require_arg(args, i, "--value-coef"), "--value-coef");
        } else if (a == "--telemetry") {
            opt.telemetry = true;
        } else if (a == "-v" || a == "--verbose") {
            opt.verbose = true;
            opt.telemetry = true;
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown bc option: " + std::string(a));
        } else if (opt.source_path.empty()) {
            opt.source_path = a;
        } else if (opt.init_path.empty()) {
            opt.init_path = a;
        } else if (opt.out_path.empty()) {
            opt.out_path = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (opt.source_path.empty() || opt.init_path.empty() || opt.out_path.empty()) {
        throw std::invalid_argument("bc requires <source> <init.safetensors> <out.safetensors>");
    }
    return opt;
}

#ifdef HYDRA3_HAS_BC_RUST
namespace {

void compute_prf(double tp, double fp, double fn, double& prec, double& rec, double& f1) noexcept {
    prec = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    rec = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    f1 = (prec + rec > 0.0) ? (2.0 * prec * rec / (prec + rec)) : 0.0;
}

struct BcStreamGuard {
    H3BcStream* s = nullptr;

    explicit BcStreamGuard(H3BcStream* ptr) noexcept : s(ptr) {}

    ~BcStreamGuard() {
        if (s != nullptr) {
            h3_bc_stream_cancel(s);
            h3_bc_stream_close(s);
            s = nullptr;
        }
    }

    BcStreamGuard(const BcStreamGuard&) = delete;
    BcStreamGuard& operator=(const BcStreamGuard&) = delete;
    BcStreamGuard(BcStreamGuard&&) = delete;
    BcStreamGuard& operator=(BcStreamGuard&&) = delete;
};

struct ValGpuState {
    hydra3::kernels::ArchiveGatherSrc arch{};
    hydra3::kernels::MinibatchDst mb{};
    std::uint16_t* d_ctok = nullptr;
    std::int8_t* d_cact = nullptr;
    std::uint32_t* d_coff = nullptr;
    std::uint8_t* d_clc = nullptr;
    std::uint8_t* d_cch = nullptr;
    float* d_ctgt = nullptr;
    std::uint32_t* d_idx = nullptr;
    float* d_log = nullptr;
    float* d_val = nullptr;
    double* d_m29 = nullptr;
    std::size_t tok_elems = 0U;
};

struct ValHostChunk {
    PinnedBuffer<std::uint16_t> h_tok;
    PinnedBuffer<std::int8_t> h_act;
    PinnedBuffer<std::uint32_t> h_off;
    PinnedBuffer<std::uint8_t> h_lc;
    PinnedBuffer<std::uint8_t> h_ch;
    PinnedBuffer<float> h_tgt;
    PinnedBuffer<std::uint8_t> h_frc;

    ValHostChunk(std::size_t chunk_cap, std::size_t max_act_cap, std::size_t tok_elems)
        : h_tok(chunk_cap * tok_elems),
          h_act(max_act_cap * hydra3::kActionWidth),
          h_off(chunk_cap),
          h_lc(chunk_cap),
          h_ch(chunk_cap),
          h_tgt(chunk_cap),
          h_frc(chunk_cap) {}

    [[nodiscard]] H3BcChunkDst view() const noexcept {
        return {
            h_tok.data(),
            h_tok.size(),
            h_act.data(),
            h_act.size(),
            h_off.data(),
            h_off.size(),
            h_lc.data(),
            h_lc.size(),
            h_ch.data(),
            h_ch.size(),
            h_tgt.data(),
            h_tgt.size(),
            h_frc.data(),
            h_frc.size(),
        };
    }
};

void upload_val_chunk_h2d(
    const H3BcChunkDst& host,
    const H3BcChunkMeta& cm,
    const ValGpuState& st,
    cudaStream_t stream
) {
    auto h2d = [&](void* dst, const void* src, std::size_t bytes, const char* what) {
        hydra3::cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), what);
    };
    h2d(st.d_ctok,
        host.tokens_bf16,
        cm.decisions * st.tok_elems * sizeof(std::uint16_t),
        "val tok H2D");
    h2d(st.d_cact, host.actions_i8, cm.action_rows * hydra3::kActionWidth, "val act H2D");
    h2d(st.d_coff, host.offsets_u32, cm.decisions * sizeof(std::uint32_t), "val off H2D");
    h2d(st.d_clc, host.legal_u8, cm.decisions, "val lc H2D");
    h2d(st.d_cch, host.chosen_u8, cm.decisions, "val ch H2D");
    h2d(st.d_ctgt, host.targets_f32, cm.decisions * sizeof(float), "val tgt H2D");
}

}  // namespace

struct BcValCache::Impl {
    static constexpr int kValB = 1024;
    static constexpr int kValCandCap = 16384;
    static constexpr std::array<int, 3> kValTiers{8704, 11264, kValCandCap};

    std::size_t chunk_cap = 0U;
    std::size_t max_act_cap = 0U;
    std::array<std::unique_ptr<ValHostChunk>, 2> h_chunks;
    std::unique_ptr<PinnedBuffer<double>> h_m29;
    hydra3::GpuArena dev_arena;
    std::unique_ptr<hydra3::PolicyForwardWorkspace> ws;
    ValGpuState st{};
    std::array<cudaGraphExec_t, 3> fwd_graphs{nullptr, nullptr, nullptr};
    const void* cap_params = nullptr;
    const void* cap_tok = nullptr;
    bool cap_fp8 = false;
    int cap_critic_classes = 0;

    Impl() = default;

    ~Impl() {
        destroy_graphs();
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    void destroy_graphs() noexcept {
        for (cudaGraphExec_t& g : fwd_graphs) {
            if (g != nullptr) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }

    void ensure(
        const hydra3::PolicyParams& params,
        const hydra3::PolicyRunner& runner,
        std::size_t want_chunk_cap,
        cudaStream_t stream
    ) {
        const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
            static_cast<std::size_t>(hydra3::kTokenWidth);
        const int critic_classes = params.config().critic_classes;
        const bool realloc_bufs = (want_chunk_cap > chunk_cap) ||
            (critic_classes != cap_critic_classes) || (h_m29 == nullptr);
        if (realloc_bufs) {
            destroy_graphs();
            chunk_cap = std::max(want_chunk_cap, chunk_cap);
            max_act_cap = chunk_cap * 12U;
            h_chunks[0] = std::make_unique<ValHostChunk>(chunk_cap, max_act_cap, tok_elems);
            h_chunks[1] = std::make_unique<ValHostChunk>(chunk_cap, max_act_cap, tok_elems);
            h_m29 = std::make_unique<PinnedBuffer<double>>(hydra3::kernels::kBcRichMetricsCount);

            hydra3::ArenaPlanner p;
            const std::size_t o_ctok = p.reserve<std::uint16_t>(chunk_cap * tok_elems);
            const std::size_t o_cact = p.reserve<std::int8_t>(max_act_cap * hydra3::kActionWidth);
            const std::size_t o_coff = p.reserve<std::uint32_t>(chunk_cap);
            const std::size_t o_clc = p.reserve<std::uint8_t>(chunk_cap);
            const std::size_t o_cch = p.reserve<std::uint8_t>(chunk_cap);
            const std::size_t o_ctgt = p.reserve<float>(chunk_cap);
            const std::size_t o_midx = p.reserve<std::uint32_t>(chunk_cap);
            const auto mb_u = static_cast<std::size_t>(kValB);
            const auto mc_u = static_cast<std::size_t>(kValCandCap);
            const std::size_t o_mtok = p.reserve<std::uint16_t>(mb_u * tok_elems);
            const std::size_t o_mact = p.reserve<std::int8_t>(mc_u * hydra3::kActionWidth);
            const std::size_t o_moff = p.reserve<std::uint32_t>(mb_u);
            const std::size_t o_mlc = p.reserve<std::uint8_t>(mb_u);
            const std::size_t o_mch = p.reserve<std::uint8_t>(mb_u);
            const std::size_t o_mtgt = p.reserve<float>(mb_u);
            const std::size_t o_mcnt = p.reserve<std::uint32_t>(1U);
            const std::size_t o_log = p.reserve<float>(mc_u);
            const std::size_t o_val =
                p.reserve<float>(mb_u * static_cast<std::size_t>(critic_classes));
            const std::size_t o_m29 = p.reserve<double>(hydra3::kernels::kBcRichMetricsCount);

            dev_arena.allocate(p.total_bytes(256U));
            dev_arena.zero_async(stream);

            st = ValGpuState{};
            st.d_ctok = dev_arena.at<std::uint16_t>(o_ctok);
            st.d_cact = dev_arena.at<std::int8_t>(o_cact);
            st.d_coff = dev_arena.at<std::uint32_t>(o_coff);
            st.d_clc = dev_arena.at<std::uint8_t>(o_clc);
            st.d_cch = dev_arena.at<std::uint8_t>(o_cch);
            st.d_ctgt = dev_arena.at<float>(o_ctgt);
            st.arch.tokens = st.d_ctok;
            st.arch.desc_i8 = st.d_cact;
            st.arch.offsets = st.d_coff;
            st.arch.legal_count = st.d_clc;
            st.arch.chosen_idx = st.d_cch;
            st.arch.target = st.d_ctgt;
            st.mb.tokens = dev_arena.at<std::uint16_t>(o_mtok);
            st.mb.desc_i8 = dev_arena.at<std::int8_t>(o_mact);
            st.mb.offsets = dev_arena.at<std::uint32_t>(o_moff);
            st.mb.legal_count = dev_arena.at<std::uint8_t>(o_mlc);
            st.mb.chosen_idx = dev_arena.at<std::uint8_t>(o_mch);
            st.mb.target = dev_arena.at<float>(o_mtgt);
            st.mb.d_total_cands = dev_arena.at<std::uint32_t>(o_mcnt);
            st.d_idx = dev_arena.at<std::uint32_t>(o_midx);
            st.d_log = dev_arena.at<float>(o_log);
            st.d_val = dev_arena.at<float>(o_val);
            st.d_m29 = dev_arena.at<double>(o_m29);
            st.tok_elems = tok_elems;

            PinnedBuffer<std::uint32_t> h_idx(chunk_cap);
            std::iota(h_idx.data(), h_idx.data() + chunk_cap, 0U);
            hydra3::cuda_check(
                cudaMemcpyAsync(
                    st.d_idx,
                    h_idx.data(),
                    chunk_cap * sizeof(std::uint32_t),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "val idx H2D"
            );
            hydra3::cuda_check(cudaStreamSynchronize(stream), "val idx sync");
        }
        if (ws == nullptr || cap_params != params.bf16_base() || cap_fp8 != runner.use_fp8() ||
            cap_critic_classes != critic_classes || cap_tok != st.mb.tokens) {
            destroy_graphs();
            ws = std::make_unique<hydra3::PolicyForwardWorkspace>(
                params.config(),
                kValB,
                kValCandCap,
                false
            );
            hydra3::cuda_check(cudaStreamSynchronize(nullptr), "val ws init sync");
            cap_params = params.bf16_base();
            cap_tok = st.mb.tokens;
            cap_fp8 = runner.use_fp8();
            cap_critic_classes = critic_classes;
        }
        hydra3::cuda_check(
            cudaMemsetAsync(
                st.d_m29,
                0,
                hydra3::kernels::kBcRichMetricsCount * sizeof(double),
                stream
            ),
            "val zero metrics"
        );
    }

    void run_fwd_tier(
        std::size_t tier_idx,
        const hydra3::PolicyParams& params,
        hydra3::PolicyRunner& runner,
        cudaStream_t stream
    ) {
        const int a_buck = kValTiers[tier_idx];
        if (fwd_graphs[tier_idx] == nullptr) {
            runner.prepare_bf16(params.config(), kValB, a_buck, stream);
            cudaGraph_t g = nullptr;
            hydra3::cuda_check(
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                "val fwd capture begin"
            );
            runner.forward_ragged_bf16(
                params,
                *ws,
                reinterpret_cast<const __nv_bfloat16*>(st.mb.tokens),
                st.mb.desc_i8,
                st.mb.offsets,
                st.mb.legal_count,
                kValB,
                a_buck,
                st.d_log,
                st.d_val,
                stream
            );
            hydra3::cuda_check(cudaStreamEndCapture(stream, &g), "val fwd capture end");
            hydra3::cuda_check(
                cudaGraphInstantiate(&fwd_graphs[tier_idx], g, 0),
                "val fwd instantiate"
            );
            (void)cudaGraphDestroy(g);
        }
        hydra3::cuda_check(cudaGraphLaunch(fwd_graphs[tier_idx], stream), "val fwd launch");
    }
};

BcValCache::BcValCache() : impl_(std::make_unique<Impl>()) {}

BcValCache::~BcValCache() = default;

namespace {

void eval_val_chunk_gpu(
    const H3BcChunkDst& host,
    const H3BcChunkMeta& cm,
    std::size_t max_decisions,
    BcValCache::Impl& cache,
    const hydra3::PolicyParams& params,
    hydra3::PolicyRunner& runner,
    std::size_t& seen,
    cudaStream_t stream
) {
    const ValGpuState& st = cache.st;
    upload_val_chunk_h2d(host, cm, st, stream);
    std::size_t pos = 0U;
    while (pos < cm.decisions && seen < max_decisions) {
        const std::size_t cap_left = max_decisions - seen;
        const std::size_t max_sub = std::min(
            {static_cast<std::size_t>(BcValCache::Impl::kValB), cm.decisions - pos, cap_left}
        );
        std::size_t n_sub = 0U;
        std::size_t sum_a = 0U;
        while (n_sub < max_sub) {
            const auto lc = static_cast<std::size_t>(host.legal_u8[pos + n_sub]);
            if (n_sub > 0U &&
                sum_a + lc > static_cast<std::size_t>(BcValCache::Impl::kValCandCap)) {
                break;
            }
            sum_a += lc;
            ++n_sub;
        }
        if (n_sub == 0U) {
            break;
        }
        const int n_i = static_cast<int>(n_sub);
        hydra3::kernels::launch_gather_minibatch_bf16(
            st.arch,
            st.d_idx + pos,
            st.mb,
            n_i,
            BcValCache::Impl::kValCandCap,
            stream
        );
        if (n_i < BcValCache::Impl::kValB) {
            hydra3::cuda_check(
                cudaMemsetAsync(
                    st.mb.legal_count + n_i,
                    0,
                    static_cast<std::size_t>(BcValCache::Impl::kValB - n_i),
                    stream
                ),
                "val zero tail lc"
            );
        }
        std::size_t tier_idx = BcValCache::Impl::kValTiers.size() - 1U;
        for (std::size_t t = 0U; t < BcValCache::Impl::kValTiers.size(); ++t) {
            if (std::cmp_less_equal(sum_a, BcValCache::Impl::kValTiers[t])) {
                tier_idx = t;
                break;
            }
        }
        cache.run_fwd_tier(tier_idx, params, runner, stream);
        hydra3::kernels::launch_bc_eval_metrics_rich(
            st.d_log,
            st.d_val,
            st.mb.desc_i8,
            st.mb.offsets,
            st.mb.legal_count,
            st.mb.chosen_idx,
            st.mb.target,
            n_i,
            params.config().critic_classes,
            st.d_m29,
            stream
        );
        pos += n_sub;
        seen += n_sub;
    }
    hydra3::cuda_check(cudaStreamSynchronize(stream), "val chunk sync");
}

}  // namespace

BcEvalResult run_bc_validation_mjai(
    const H3BcManifest* manifest,
    const hydra3::PolicyParams& params,
    hydra3::PolicyRunner& runner,
    int /*minibatch*/,
    std::size_t max_decisions,
    std::size_t num_workers,
    std::uint64_t seed,
    cudaStream_t stream,
    BcValCache* cache
) {
    BcEvalResult res{};
    if (manifest == nullptr || max_decisions == 0U) {
        return res;
    }

    const auto t0 = Clock::now();
    hydra3::reset_persisting_l2_cache();
    const std::size_t chunk_cap = std::min<std::size_t>(max_decisions, 16384U);
    BcValCache local_cache;
    BcValCache::Impl& ci = (cache != nullptr) ? cache->impl() : local_cache.impl();
    ci.ensure(params, runner, chunk_cap, stream);

    const std::uint64_t val_seed = hydra3::derive_seed(seed, "bc/val", 0ULL);
    H3BcStream* raw_st = h3_bc_stream_open(
        manifest,
        1,
        chunk_cap,
        chunk_cap * 12U,
        num_workers,
        0U,
        0U,
        1,
        val_seed
    );
    if (raw_st == nullptr) {
        throw std::runtime_error(
            std::string("h3_bc_stream_open (val) failed: ") + h3_bc_last_error()
        );
    }
    const BcStreamGuard guard(raw_st);

    const std::array<H3BcChunkDst, 2> dsts{ci.h_chunks[0]->view(), ci.h_chunks[1]->view()};
    std::size_t cur = 0U;
    H3BcChunkMeta cur_cm{};
    int cur_rc = h3_bc_stream_next(raw_st, &dsts[cur], &cur_cm);
    if (cur_rc < 0) {
        throw std::runtime_error(
            std::string("h3_bc_stream_next (val) failed: ") + h3_bc_last_error()
        );
    }

    std::size_t seen = 0U;
    while (cur_rc > 0 && cur_cm.decisions > 0U && seen < max_decisions) {
        const std::size_t next_slot = 1U - cur;
        H3BcChunkMeta next_cm{};
        int next_rc = 0;
        std::string next_err;
        std::jthread prefetch;
        const bool want_next = (seen + cur_cm.decisions) < max_decisions;
        if (want_next) {
            prefetch = std::jthread([&] {
                next_rc = h3_bc_stream_next(raw_st, &dsts[next_slot], &next_cm);
                if (next_rc < 0) {
                    next_err = h3_bc_last_error();
                }
            });
        }
        eval_val_chunk_gpu(dsts[cur], cur_cm, max_decisions, ci, params, runner, seen, stream);
        if (prefetch.joinable()) {
            prefetch.join();
        }
        if (!want_next) {
            break;
        }
        if (next_rc < 0) {
            throw std::runtime_error("h3_bc_stream_next (val) failed: " + next_err);
        }
        cur = next_slot;
        cur_cm = next_cm;
        cur_rc = next_rc;
    }

    double* h_m29 = ci.h_m29->data();
    hydra3::cuda_check(
        cudaMemcpyAsync(
            h_m29,
            ci.st.d_m29,
            hydra3::kernels::kBcRichMetricsCount * sizeof(double),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "val copy metrics"
    );
    hydra3::cuda_check(cudaStreamSynchronize(stream), "val sync metrics");
    hydra3::reset_persisting_l2_cache();
    const auto t1 = Clock::now();

    using B = hydra3::BcRichMetricSlot;
    const auto n_act = static_cast<std::uint64_t>(std::llround(h_m29[slot_idx(B::AllCount)]));
    const auto n_disc = static_cast<std::uint64_t>(std::llround(h_m29[slot_idx(B::DiscardCount)]));
    const auto n_call = static_cast<std::uint64_t>(std::llround(h_m29[slot_idx(B::CallCount)]));
    const auto n_riichi = static_cast<std::uint64_t>(std::llround(h_m29[slot_idx(B::RiichiCount)]));
    const auto n_tot = static_cast<std::uint64_t>(std::llround(h_m29[slot_idx(B::ValCount)]));
    if (n_tot == 0U) {
        throw std::runtime_error(
            "run_bc_validation_mjai produced 0 validation decisions (check --val-bc-dirs / "
            "manifest val_paths)"
        );
    }
    res.decisions = n_tot;
    res.trainable = n_act;
    res.discard_n = n_disc;
    res.call_n = n_call;
    res.riichi_n = n_riichi;
    if (n_act > 0U) {
        const double inv_a = 1.0 / static_cast<double>(n_act);
        res.ce_loss = h_m29[slot_idx(B::AllCe)] * inv_a;
        res.top1_acc = h_m29[slot_idx(B::AllTop1)] * inv_a;
        res.top3_acc = h_m29[slot_idx(B::AllTop3)] * inv_a;
        res.entropy = h_m29[slot_idx(B::AllEntropy)] * inv_a;
        res.mean_conf = h_m29[slot_idx(B::LogitMaxProb)] * inv_a;
        res.logit_std = h_m29[slot_idx(B::LogitStd)] * inv_a;
        res.logit_range = h_m29[slot_idx(B::LogitRange)] * inv_a;
    }
    if (n_disc > 0U) {
        const double inv_d = 1.0 / static_cast<double>(n_disc);
        res.discard_ce = h_m29[slot_idx(B::DiscardCe)] * inv_d;
        res.discard_top1 = h_m29[slot_idx(B::DiscardTop1)] * inv_d;
        res.discard_top3 = h_m29[slot_idx(B::DiscardTop3)] * inv_d;
    }
    if (n_call > 0U) {
        const double inv_c = 1.0 / static_cast<double>(n_call);
        res.call_ce = h_m29[slot_idx(B::CallCe)] * inv_c;
        res.call_top1 = h_m29[slot_idx(B::CallTop1)] * inv_c;
        const double tp = h_m29[slot_idx(B::CallTp)];
        const double fp = h_m29[slot_idx(B::CallFp)];
        const double fn = h_m29[slot_idx(B::CallFn)];
        compute_prf(tp, fp, fn, res.call_prec, res.call_rec, res.call_f1);
    }
    if (n_riichi > 0U) {
        const double inv_r = 1.0 / static_cast<double>(n_riichi);
        res.riichi_ce = h_m29[slot_idx(B::RiichiCe)] * inv_r;
        res.riichi_top1 = h_m29[slot_idx(B::RiichiTop1)] * inv_r;
        const double tp = h_m29[slot_idx(B::RiichiTp)];
        const double fp = h_m29[slot_idx(B::RiichiFp)];
        const double fn = h_m29[slot_idx(B::RiichiFn)];
        compute_prf(tp, fp, fn, res.riichi_prec, res.riichi_rec, res.riichi_f1);
    }
    if (n_tot > 0U) {
        const double inv_t = 1.0 / static_cast<double>(n_tot);
        res.value_loss = h_m29[slot_idx(B::ValLoss)] * inv_t;
        res.value_brier = h_m29[slot_idx(B::ValBrier)] * inv_t;
        res.value_top1 = h_m29[slot_idx(B::ValTop1)] * inv_t;
        for (std::size_t c = 0U; c < 4U; ++c) {
            res.value_p_mean[c] = h_m29[slot_idx(B::ValP1) + c] * inv_t;
        }
    }
    res.elapsed_ms = elapsed_ms(t0, t1);
    return res;
}

namespace {

void save_bc_checkpoint(
    const std::filesystem::path& dst_path,
    const hydra3::PolicyParams& params,
    const hydra3::PolicyOptimState& optim,
    const hydra3::OptimizerConfig& opt_cfg,
    const BcEvalHook& hook,
    const BcRunStats& stats,
    cudaStream_t stream
) {
    hydra3::CheckpointMeta meta{};
    meta.config = params.config();
    meta.updates = hook.base_updates + 1U;
    meta.has_optimizer = true;
    meta.opt_cfg = opt_cfg;
    meta.has_rng = true;
    meta.rng_seed = hook.seed;
    meta.bc_state_json = hydra3::format_bc_state_json(
        hydra3::BcStateJson{
            hook.last_next_game,
            hook.last_next_dec,
            stats.best_val_ce,
            stats.resume_chunk_offset + stats.chunks_done,
            stats.best_val_ce < 1e20,
        }
    );
    hydra3::save_checkpoint_v2(dst_path, params, &optim, meta, stream);
}

}  // namespace

void maybe_eval_and_save_bc_mjai(
    const H3BcManifest* manifest,
    const BcEvalHook& hook,
    hydra3::PolicyParams& params,
    hydra3::PolicyOptimState& optim,
    hydra3::PolicyRunner& val_runner,
    const hydra3::OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    BcRunStats& stats
) {
    const bool periodic_save = !hook.eval_only_now && !hook.force_eval &&
        (stats.chunks_done > 0U) && (hook.save_every_chunks > 0U) &&
        ((stats.chunks_done % hook.save_every_chunks) == 0U);
    if (periodic_save) {
        save_bc_checkpoint(hook.out_path, params, optim, opt_cfg, hook, stats, stream);
    }
    const bool periodic_snap = !hook.eval_only_now && !hook.force_eval &&
        (stats.chunks_done > 0U) && !hook.snapshot_dir.empty() &&
        (hook.snapshot_every_chunks > 0U) &&
        ((stats.chunks_done % hook.snapshot_every_chunks) == 0U);
    if (periodic_snap) {
        const std::filesystem::path snap_path =
            hook.snapshot_dir / std::format("ckpt_step{:09d}.safetensors", stats.opt_step);
        save_bc_checkpoint(snap_path, params, optim, opt_cfg, hook, stats, stream);
    }

    const bool do_eval = hook.has_val_split && (hook.val_decisions > 0U) &&
        (hook.eval_only_now || hook.force_eval ||
         ((stats.chunks_done > 0U) && (hook.eval_every_chunks > 0U) &&
          ((stats.chunks_done % hook.eval_every_chunks) == 0U)));
    if (!do_eval) {
        return;
    }

    const BcEvalResult ev = run_bc_validation_mjai(
        manifest,
        params,
        val_runner,
        hook.minibatch,
        hook.val_decisions,
        hook.num_workers,
        hook.seed,
        stream
    );
    stats.last_val = ev;
    stats.has_val = true;
    bool is_best = false;
    if (ev.trainable > 0U && ev.ce_loss < stats.best_val_ce) {
        stats.best_val_ce = ev.ce_loss;
        is_best = true;
        if (!hook.best_out_path.empty() &&
            (!hook.eval_only_now || !std::filesystem::exists(hook.best_out_path))) {
            save_bc_checkpoint(hook.best_out_path, params, optim, opt_cfg, hook, stats, stream);
        }
    }
    if (!hook.force_eval) {
        const std::size_t global_chunk = stats.resume_chunk_offset + stats.chunks_done;
        const double train_ce = (stats.win_trainable > 0U)
            ? (stats.win_ce_sum / static_cast<double>(stats.win_trainable))
            : 0.0;
        const double train_ent = (stats.win_trainable > 0U)
            ? (stats.win_ent_sum / static_cast<double>(stats.win_trainable))
            : 0.0;
        const double train_vl = (stats.win_decisions > 0U)
            ? (stats.win_val_sum / static_cast<double>(stats.win_decisions))
            : 0.0;
        const double train_dps = (stats.win_train_ms > 0.0)
            ? (static_cast<double>(stats.win_decisions) / (stats.win_train_ms * 1e-3))
            : 0.0;
        const double ce_gap = (stats.win_trainable > 0U) ? (ev.ce_loss - train_ce) : 0.0;
        const double epoch_pct = (stats.train_games_total > 0U)
            ? (100.0 * static_cast<double>(hook.last_next_game) /
               static_cast<double>(stats.train_games_total))
            : 0.0;
        const double eff_lr = compute_effective_lr(opt_cfg, stats.opt_step);
        std::println(
            R"({{"event":"bc_eval","chunk":{},"decisions":{},"updates":{},"opt_step":{},"game_cursor":{},"train_games":{},"epoch_pct":{:.4f},"eff_lr":{:.8g},"grad_norm":{:.6f},"nonfinite_skips":{},"train_dec_per_s":{:.0f},"train_ce":{:.6f},"train_entropy":{:.6f},"train_value_loss":{:.6f},"val_decisions":{},"val_ce":{:.6f},"ce_gap":{:.6f},"val_top1":{:.6f},"val_top3":{:.6f},"val_entropy":{:.6f},"val_discard_ce":{:.6f},"val_discard_top1":{:.6f},"val_discard_top3":{:.6f},"val_discard_n":{},"val_call_ce":{:.6f},"val_call_top1":{:.6f},"val_call_prec":{:.6f},"val_call_rec":{:.6f},"val_call_f1":{:.6f},"val_call_n":{},"val_riichi_ce":{:.6f},"val_riichi_top1":{:.6f},"val_riichi_prec":{:.6f},"val_riichi_rec":{:.6f},"val_riichi_f1":{:.6f},"val_riichi_n":{},"val_value_loss":{:.6f},"val_brier":{:.6f},"val_value_top1":{:.6f},"val_p_mean":[{:.5f},{:.5f},{:.5f},{:.5f}],"best_val_ce":{:.6f},"is_best":{},"val_ms":{:.2f}}})",
            global_chunk,
            stats.total_decisions,
            stats.total_updates,
            stats.opt_step,
            hook.last_next_game,
            stats.train_games_total,
            epoch_pct,
            eff_lr,
            stats.last_grad_norm,
            stats.win_skips,
            train_dps,
            train_ce,
            train_ent,
            train_vl,
            ev.decisions,
            ev.ce_loss,
            ce_gap,
            ev.top1_acc,
            ev.top3_acc,
            ev.entropy,
            ev.discard_ce,
            ev.discard_top1,
            ev.discard_top3,
            ev.discard_n,
            ev.call_ce,
            ev.call_top1,
            ev.call_prec,
            ev.call_rec,
            ev.call_f1,
            ev.call_n,
            ev.riichi_ce,
            ev.riichi_top1,
            ev.riichi_prec,
            ev.riichi_rec,
            ev.riichi_f1,
            ev.riichi_n,
            ev.value_loss,
            ev.value_brier,
            ev.value_top1,
            ev.value_p_mean[0],
            ev.value_p_mean[1],
            ev.value_p_mean[2],
            ev.value_p_mean[3],
            stats.best_val_ce,
            is_best ? "true" : "false",
            ev.elapsed_ms
        );
        (void)std::fflush(stdout);
        stats.win_ce_sum = 0.0;
        stats.win_ent_sum = 0.0;
        stats.win_val_sum = 0.0;
        stats.win_train_ms = 0.0;
        stats.win_decisions = 0U;
        stats.win_trainable = 0U;
        stats.win_skips = 0U;
    }
}
#else
struct BcValCache::Impl {};

BcValCache::BcValCache() : impl_(std::make_unique<Impl>()) {}

BcValCache::~BcValCache() = default;

BcEvalResult run_bc_validation_mjai(
    const H3BcManifest* /*manifest*/,
    const hydra3::PolicyParams& /*params*/,
    hydra3::PolicyRunner& /*runner*/,
    int /*minibatch*/,
    std::size_t /*max_decisions*/,
    std::size_t /*num_workers*/,
    std::uint64_t /*seed*/,
    cudaStream_t /*stream*/,
    BcValCache* /*cache*/
) {
    throw std::runtime_error("MJAI validation requires HYDRA3_ENABLE_BC_RUST=ON (libhydra3_bc.a)");
}

void maybe_eval_and_save_bc_mjai(
    const H3BcManifest* /*manifest*/,
    const BcEvalHook& /*hook*/,
    hydra3::PolicyParams& /*params*/,
    hydra3::PolicyOptimState& /*optim*/,
    hydra3::PolicyRunner& /*val_runner*/,
    const hydra3::OptimizerConfig& /*opt_cfg*/,
    cudaStream_t /*stream*/,
    BcRunStats& /*stats*/
) {}
#endif

}  // namespace hydra3::cli
