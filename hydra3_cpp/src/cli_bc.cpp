#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/trainer.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

namespace {

struct BcOptions {
    std::filesystem::path source_path;
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path best_out_path;
    std::filesystem::path manifest_path;
    std::string dirs_csv;
    std::string val_dirs_csv;
    std::uint64_t seed = 1ULL;
    std::size_t chunk_decisions = 65536U;
    std::size_t num_workers = 0U;
    std::size_t start_game = 0U;
    std::size_t start_decision = 0U;
    std::size_t val_games = 0U;
    std::size_t val_decisions = 0U;
    std::size_t eval_every_chunks = 0U;
    std::size_t save_every_chunks = 0U;
    std::size_t max_chunks = 0U;
    int epochs = 1;
    int minibatch = 1024;
    float lr = 3e-4F;
    float min_lr = 0.0F;
    float value_coef = 0.5F;
    std::uint32_t warmup_steps = 0U;
    std::uint32_t total_steps = 0U;
    bool tenhou_00a9_only = false;
    bool use_fp8 = false;
    bool telemetry = false;
    bool verbose = false;
};

BcOptions parse_bc_options(const std::vector<std::string>& args) {
    BcOptions opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--epochs") {
            opt.epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            opt.minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
        } else if (a == "--lr") {
            opt.lr = parse_pos_float(require_arg(args, i, "--lr"), "--lr");
        } else if (a == "--min-lr") {
            opt.min_lr = parse_nonneg_float(require_arg(args, i, "--min-lr"), "--min-lr");
        } else if (a == "--warmup-steps") {
            opt.warmup_steps = static_cast<std::uint32_t>(
                parse_u64(require_arg(args, i, "--warmup-steps"), "--warmup-steps")
            );
        } else if (a == "--total-steps") {
            opt.total_steps = static_cast<std::uint32_t>(
                parse_u64(require_arg(args, i, "--total-steps"), "--total-steps")
            );
        } else if (a == "--precision") {
            opt.use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else if (a == "--seed") {
            opt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--chunk-decisions") {
            opt.chunk_decisions = static_cast<std::size_t>(
                parse_pos_int(require_arg(args, i, "--chunk-decisions"), "--chunk-decisions")
            );
        } else if (a == "--workers") {
            opt.num_workers =
                static_cast<std::size_t>(parse_u64(require_arg(args, i, "--workers"), "--workers"));
        } else if (a == "--start-game") {
            opt.start_game = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--start-game"), "--start-game")
            );
        } else if (a == "--start-decision") {
            opt.start_decision = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--start-decision"), "--start-decision")
            );
        } else if (a == "--val-games") {
            opt.val_games = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--val-games"), "--val-games")
            );
        } else if (a == "--val-decisions") {
            opt.val_decisions = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--val-decisions"), "--val-decisions")
            );
        } else if (a == "--eval-every-chunks") {
            opt.eval_every_chunks = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--eval-every-chunks"), "--eval-every-chunks")
            );
        } else if (a == "--save-every-chunks") {
            opt.save_every_chunks = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--save-every-chunks"), "--save-every-chunks")
            );
        } else if (a == "--max-chunks") {
            opt.max_chunks = static_cast<std::size_t>(
                parse_u64(require_arg(args, i, "--max-chunks"), "--max-chunks")
            );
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

void run_bc_h3corp(
    const BcOptions& opt,
    hydra3::PolicyParams& params,
    hydra3::PolicyOptimState& optim,
    hydra3::PolicyTrainer& trainer,
    hydra3::GraphedMinibatchTrainer& mb_trainer,
    const hydra3::PpoConfig& ppo_cfg,
    const hydra3::OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    BcRunStats& stats
) {
    hydra3::GpuArena corp_arena;
    hydra3::H3CorpGpuViews corp_views{};
    std::vector<std::uint8_t> h_lc;
    hydra3::H3CorpHeader hdr{};
    const bool train_critic = ppo_cfg.run_critic();
    hydra3::read_h3corp_to_gpu(
        opt.source_path,
        corp_arena,
        corp_views,
        &h_lc,
        nullptr,
        &hdr,
        stream,
        true,
        /*skip_aux_gpu=*/!train_critic
    );
    const int n_dec = static_cast<int>(hdr.num_decisions);
    hydra3::kernels::ArchiveGatherSrc gather{};
    gather.tokens = corp_views.tokens;
    gather.desc_i8 = corp_views.desc_i8;
    gather.offsets = corp_views.offsets;
    gather.legal_count = corp_views.legal_count;
    gather.chosen_idx = corp_views.chosen_idx;
    gather.target = train_critic ? corp_views.target : nullptr;
    gather.old_logp = nullptr;
    gather.old_value = nullptr;

    PinnedBuffer<std::uint32_t> h_perm(static_cast<std::size_t>(n_dec));
    std::iota(h_perm.data(), h_perm.data() + h_perm.size(), 0U);
    for (int ep = 0; ep < opt.epochs; ++ep) {
        const std::uint64_t shuf_seed =
            hydra3::derive_seed(opt.seed, "bc/minibatch", static_cast<std::uint64_t>(ep));
        fast_shuffle_u32(h_perm.data(), h_perm.size(), shuf_seed);
        const auto st = mb_trainer.run_epoch_bf16(
            params,
            optim,
            trainer,
            gather,
            h_perm.data(),
            n_dec,
            ppo_cfg,
            opt_cfg,
            stream,
            h_lc.data(),
            /*include_tail=*/true
        );
        stats.sum_ce += st.policy_loss * static_cast<double>(st.trainable_decisions);
        stats.sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
        stats.sum_val += st.value_loss * static_cast<double>(st.decisions_processed);
        stats.total_decisions += st.decisions_processed;
        stats.total_trainable += st.trainable_decisions;
        stats.total_updates += st.minibatches;
        stats.total_skips += st.nonfinite_skips;
    }
}

#ifdef HYDRA3_HAS_BC_RUST
struct ManifestGuard {
    H3BcManifest* m = nullptr;

    explicit ManifestGuard(H3BcManifest* ptr) noexcept : m(ptr) {}

    ~ManifestGuard() {
        h3_bc_manifest_free(m);
    }

    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;
    ManifestGuard(ManifestGuard&&) = delete;
    ManifestGuard& operator=(ManifestGuard&&) = delete;
};

// Double-buffered pinned host staging slots filled by background prefetch thread.
struct PinnedChunkSlot {
    PinnedBuffer<std::uint16_t> tokens;
    PinnedBuffer<std::int8_t> actions;
    PinnedBuffer<std::uint32_t> offsets;
    PinnedBuffer<std::uint8_t> legal;
    PinnedBuffer<std::uint8_t> chosen;
    PinnedBuffer<float> targets;
    PinnedBuffer<std::uint8_t> forced;
    H3BcChunkMeta meta{};
    bool ready = false;
    bool eof = false;
    std::string error;

    PinnedChunkSlot(std::size_t decs, std::size_t acts, std::size_t tok_e)
        : tokens(decs * tok_e),
          actions(acts * hydra3::kActionWidth),
          offsets(decs),
          legal(decs),
          chosen(decs),
          targets(decs),
          forced(decs) {}

    [[nodiscard]] H3BcChunkDst dst() const noexcept {
        return H3BcChunkDst{
            tokens.data(),
            tokens.size(),
            actions.data(),
            actions.size(),
            offsets.data(),
            offsets.size(),
            legal.data(),
            legal.size(),
            chosen.data(),
            chosen.size(),
            targets.data(),
            targets.size(),
            forced.data(),
            forced.size(),
        };
    }
};

struct H2dGuard {
    cudaStream_t s = nullptr;
    std::array<cudaEvent_t, 2>* evs = nullptr;

    H2dGuard(cudaStream_t in_stream, std::array<cudaEvent_t, 2>* in_events) noexcept
        : s(in_stream), evs(in_events) {}

    H2dGuard(const H2dGuard&) = delete;
    H2dGuard& operator=(const H2dGuard&) = delete;
    H2dGuard(H2dGuard&&) = delete;
    H2dGuard& operator=(H2dGuard&&) = delete;

    ~H2dGuard() {
        if (s != nullptr) {
            (void)cudaStreamSynchronize(s);
            (void)cudaStreamDestroy(s);
        }
        if (evs != nullptr) {
            for (auto& e : *evs) {
                if (e != nullptr) {
                    (void)cudaEventDestroy(e);
                }
            }
        }
    }
};

struct BcGpuStaging {
    std::size_t tok_elems = 0U;
    std::size_t o_tok = 0U;
    std::size_t o_desc = 0U;
    std::size_t o_off = 0U;
    std::size_t o_lc = 0U;
    std::size_t o_ch = 0U;
    std::size_t o_tgt = 0U;
    std::array<hydra3::GpuArena, 2> chunk_gpu;
    std::array<hydra3::kernels::ArchiveGatherSrc, 2> gathers{};
    cudaStream_t h2d_stream = nullptr;
    std::array<cudaEvent_t, 2> h2d_done{nullptr, nullptr};

    void enqueue_h2d(std::size_t idx, const PinnedChunkSlot& slot) const {
        const H3BcChunkMeta cm = slot.meta;
        const std::size_t n_act = cm.action_rows;
        hydra3::cuda_check(
            cudaMemcpyAsync(
                chunk_gpu[idx].at<std::uint16_t>(o_tok),
                slot.tokens.data(),
                cm.decisions * tok_elems * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice,
                h2d_stream
            ),
            "bc tokens H2D"
        );
        hydra3::cuda_check(
            cudaMemcpyAsync(
                chunk_gpu[idx].at<std::int8_t>(o_desc),
                slot.actions.data(),
                n_act * hydra3::kActionWidth,
                cudaMemcpyHostToDevice,
                h2d_stream
            ),
            "bc actions H2D"
        );
        hydra3::cuda_check(
            cudaMemcpyAsync(
                chunk_gpu[idx].at<std::uint32_t>(o_off),
                slot.offsets.data(),
                cm.decisions * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice,
                h2d_stream
            ),
            "bc offsets H2D"
        );
        hydra3::cuda_check(
            cudaMemcpyAsync(
                chunk_gpu[idx].at<std::uint8_t>(o_lc),
                slot.legal.data(),
                cm.decisions,
                cudaMemcpyHostToDevice,
                h2d_stream
            ),
            "bc legal H2D"
        );
        hydra3::cuda_check(
            cudaMemcpyAsync(
                chunk_gpu[idx].at<std::uint8_t>(o_ch),
                slot.chosen.data(),
                cm.decisions,
                cudaMemcpyHostToDevice,
                h2d_stream
            ),
            "bc chosen H2D"
        );
        if (gathers[idx].target != nullptr) {
            hydra3::cuda_check(
                cudaMemcpyAsync(
                    chunk_gpu[idx].at<float>(o_tgt),
                    slot.targets.data(),
                    cm.decisions * sizeof(float),
                    cudaMemcpyHostToDevice,
                    h2d_stream
                ),
                "bc targets H2D"
            );
        }
        hydra3::cuda_check(cudaEventRecord(h2d_done[idx], h2d_stream), "bc h2d event record");
    }
};

BcEvalHook make_bc_eval_hook(
    const BcOptions& opt,
    bool has_val_split,
    std::uint64_t base_updates,
    std::size_t last_next_game,
    std::size_t last_next_dec,
    bool force_eval
) {
    BcEvalHook hook{};
    hook.out_path = opt.out_path;
    hook.best_out_path = opt.best_out_path;
    hook.val_decisions = opt.val_decisions;
    hook.eval_every_chunks = opt.eval_every_chunks;
    hook.save_every_chunks = opt.save_every_chunks;
    hook.num_workers = opt.num_workers;
    hook.seed = opt.seed;
    hook.base_updates = base_updates;
    hook.last_next_game = last_next_game;
    hook.last_next_dec = last_next_dec;
    hook.minibatch = opt.minibatch;
    hook.has_val_split = has_val_split;
    hook.force_eval = force_eval;
    return hook;
}

struct BcEpochContext {
    const H3BcManifest* manifest = nullptr;
    const H3BcManifestSummary* msum = nullptr;
    const BcOptions* opt = nullptr;
    std::size_t max_act_rows = 0U;
    std::array<std::unique_ptr<PinnedChunkSlot>, 2>* slots = nullptr;
    const BcGpuStaging* staging = nullptr;
    const PinnedBuffer<std::uint32_t>* h_perm = nullptr;
    hydra3::PolicyParams* params = nullptr;
    hydra3::PolicyOptimState* optim = nullptr;
    hydra3::PolicyTrainer* trainer = nullptr;
    hydra3::GraphedMinibatchTrainer* mb_trainer = nullptr;
    hydra3::PolicyRunner* val_runner = nullptr;
    const hydra3::PpoConfig* ppo_cfg = nullptr;
    const hydra3::OptimizerConfig* opt_cfg = nullptr;
    std::uint64_t base_updates = 0U;
    cudaStream_t stream = nullptr;
    BcRunStats* stats = nullptr;
    std::size_t* last_next_game = nullptr;
    std::size_t* last_next_dec = nullptr;
};

void run_bc_mjai_epoch(int ep, BcEpochContext& ctx) {
    const BcOptions& opt = *ctx.opt;
    BcRunStats& stats = *ctx.stats;
    auto& slots = *ctx.slots;
    if (opt.max_chunks > 0U && stats.chunks_done >= opt.max_chunks) {
        return;
    }
    const std::size_t ep_start_game = (ep == 0) ? opt.start_game : 0U;
    const std::size_t ep_start_dec = (ep == 0) ? opt.start_decision : 0U;
    const std::uint64_t shuf_seed =
        hydra3::derive_seed(opt.seed, "bc/epoch_order", static_cast<std::uint64_t>(ep));
    H3BcStream* bc_stream = h3_bc_stream_open(
        ctx.manifest,
        0,
        opt.chunk_decisions,
        ctx.max_act_rows,
        opt.num_workers,
        ep_start_game,
        ep_start_dec,
        1,
        shuf_seed
    );
    if (bc_stream == nullptr) {
        throw std::runtime_error(std::string("h3_bc_stream_open failed: ") + h3_bc_last_error());
    }

    std::mutex mu;
    std::condition_variable cv;
    bool abort_prefetch = false;
    for (const auto& sl : slots) {
        sl->ready = false;
        sl->eof = false;
        sl->error.clear();
    }

    std::thread prefetch([&] {
        std::size_t sidx = 0U;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] {
                    return abort_prefetch || !slots[sidx]->ready;
                });
                if (abort_prefetch) {
                    return;
                }
            }
            const H3BcChunkDst d = slots[sidx]->dst();
            H3BcChunkMeta cm{};
            const int rc = h3_bc_stream_next(bc_stream, &d, &cm);
            {
                std::scoped_lock lk(mu);
                slots[sidx]->meta = cm;
                if (rc < 0) {
                    slots[sidx]->error = h3_bc_last_error();
                    slots[sidx]->ready = true;
                    cv.notify_all();
                    return;
                }
                if (rc == 0) {
                    slots[sidx]->eof = true;
                    slots[sidx]->ready = true;
                    cv.notify_all();
                    return;
                }
                slots[sidx]->ready = true;
            }
            cv.notify_all();
            sidx ^= 1U;
        }
    });

    try {
        std::size_t sidx = 0U;
        std::uint64_t chunk_idx = 0U;
        std::array<bool, 2> h2d_inflight{false, false};
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] {
                    return slots[sidx]->ready;
                });
            }
            if (!slots[sidx]->error.empty()) {
                throw std::runtime_error("h3_bc_stream_next failed: " + slots[sidx]->error);
            }
            if (slots[sidx]->eof) {
                break;
            }
            if (!h2d_inflight[sidx]) {
                ctx.staging->enqueue_h2d(sidx, *slots[sidx]);
                h2d_inflight[sidx] = true;
            }
            hydra3::cuda_check(
                cudaStreamWaitEvent(ctx.stream, ctx.staging->h2d_done[sidx], 0U),
                "bc wait h2d event"
            );

            // If the next host slot is already ready, overlap its H2D
            // upload with the current chunk's GPU training epoch.
            const std::size_t next_idx = sidx ^ 1U;
            {
                std::scoped_lock lk(mu);
                if (!h2d_inflight[next_idx] && slots[next_idx]->ready && !slots[next_idx]->eof &&
                    slots[next_idx]->error.empty()) {
                    ctx.staging->enqueue_h2d(next_idx, *slots[next_idx]);
                    h2d_inflight[next_idx] = true;
                }
            }

            const H3BcChunkMeta cm = slots[sidx]->meta;
            const int n_dec = static_cast<int>(cm.decisions);
            std::iota(ctx.h_perm->data(), ctx.h_perm->data() + cm.decisions, 0U);
            const std::uint64_t mb_seed =
                hydra3::derive_seed(shuf_seed, "bc/chunk_shuffle", chunk_idx++);
            fast_shuffle_u32(ctx.h_perm->data(), cm.decisions, mb_seed);

            const auto st = ctx.mb_trainer->run_epoch_bf16(
                *ctx.params,
                *ctx.optim,
                *ctx.trainer,
                ctx.staging->gathers[sidx],
                ctx.h_perm->data(),
                n_dec,
                *ctx.ppo_cfg,
                *ctx.opt_cfg,
                ctx.stream,
                slots[sidx]->legal.data(),
                /*include_tail=*/true
            );
            h2d_inflight[sidx] = false;

            stats.sum_ce += st.policy_loss * static_cast<double>(st.trainable_decisions);
            stats.sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
            stats.sum_val += st.value_loss * static_cast<double>(st.decisions_processed);
            stats.total_decisions += st.decisions_processed;
            stats.total_trainable += st.trainable_decisions;
            stats.total_updates += st.minibatches;
            stats.total_skips += st.nonfinite_skips;
            stats.chunks_done += 1U;
            *ctx.last_next_game = cm.next_game_cursor;
            *ctx.last_next_dec = cm.next_decision_offset;

            maybe_eval_and_save_bc_mjai(
                ctx.manifest,
                make_bc_eval_hook(
                    opt,
                    ctx.msum->val_count > 0U,
                    ctx.base_updates,
                    *ctx.last_next_game,
                    *ctx.last_next_dec,
                    false
                ),
                *ctx.params,
                *ctx.optim,
                *ctx.val_runner,
                *ctx.opt_cfg,
                ctx.stream,
                stats
            );

            {
                std::scoped_lock lk(mu);
                slots[sidx]->ready = false;
            }
            cv.notify_all();
            sidx = next_idx;
            if (opt.max_chunks > 0U && stats.chunks_done >= opt.max_chunks) {
                break;
            }
        }
        hydra3::cuda_check(cudaStreamSynchronize(ctx.staging->h2d_stream), "bc drain h2d stream");
        {
            std::scoped_lock lk(mu);
            abort_prefetch = true;
        }
        cv.notify_all();
        h3_bc_stream_cancel(bc_stream);
        prefetch.join();
        h3_bc_stream_close(bc_stream);
    } catch (...) {
        {
            std::scoped_lock lk(mu);
            abort_prefetch = true;
        }
        cv.notify_all();
        h3_bc_stream_cancel(bc_stream);
        if (prefetch.joinable()) {
            prefetch.join();
        }
        h3_bc_stream_close(bc_stream);
        throw;
    }
}

void run_bc_mjai_dir(
    const BcOptions& opt,
    hydra3::PolicyParams& params,
    hydra3::PolicyOptimState& optim,
    hydra3::PolicyTrainer& trainer,
    hydra3::GraphedMinibatchTrainer& mb_trainer,
    const hydra3::PpoConfig& ppo_cfg,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t base_updates,
    cudaStream_t stream,
    BcRunStats& stats
) {
    const std::size_t max_act_rows = opt.chunk_decisions * 12U;
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    H3BcManifestSummary msum{};
    const std::string root_str = opt.source_path.string();
    const std::string man_str = opt.manifest_path.string();
    H3BcManifest* manifest = h3_bc_index_corpus_filtered(
        root_str.c_str(),
        opt.seed,
        opt.val_games,
        opt.manifest_path.empty() ? nullptr : man_str.c_str(),
        opt.dirs_csv.empty() ? nullptr : opt.dirs_csv.c_str(),
        opt.val_dirs_csv.empty() ? nullptr : opt.val_dirs_csv.c_str(),
        opt.tenhou_00a9_only ? 1 : 0,
        &msum
    );
    if (manifest == nullptr) {
        throw std::runtime_error(
            std::string("h3_bc_index_corpus_filtered failed: ") + h3_bc_last_error()
        );
    }
    const ManifestGuard mguard{manifest};

    std::array<std::unique_ptr<PinnedChunkSlot>, 2> slots{
        std::make_unique<PinnedChunkSlot>(opt.chunk_decisions, max_act_rows, tok_elems),
        std::make_unique<PinnedChunkSlot>(opt.chunk_decisions, max_act_rows, tok_elems),
    };

    // Double-buffered GPU staging arenas and dedicated H2D copy stream so
    // the next chunk uploads while the current chunk trains on `stream`.
    const bool train_critic = ppo_cfg.run_critic();
    BcGpuStaging staging{};
    staging.tok_elems = tok_elems;
    hydra3::ArenaPlanner p;
    staging.o_tok = p.reserve<std::uint16_t>(opt.chunk_decisions * tok_elems);
    staging.o_desc = p.reserve<std::int8_t>(max_act_rows * hydra3::kActionWidth);
    staging.o_off = p.reserve<std::uint32_t>(opt.chunk_decisions);
    staging.o_lc = p.reserve<std::uint8_t>(opt.chunk_decisions);
    staging.o_ch = p.reserve<std::uint8_t>(opt.chunk_decisions);
    if (train_critic) {
        staging.o_tgt = p.reserve<float>(opt.chunk_decisions);
    }
    const std::size_t chunk_gpu_bytes = p.total_bytes(256U);

    for (std::size_t i = 0U; i < 2U; ++i) {
        staging.chunk_gpu[i].allocate(chunk_gpu_bytes);
        staging.gathers[i].tokens = staging.chunk_gpu[i].at<std::uint16_t>(staging.o_tok);
        staging.gathers[i].desc_i8 = staging.chunk_gpu[i].at<std::int8_t>(staging.o_desc);
        staging.gathers[i].offsets = staging.chunk_gpu[i].at<std::uint32_t>(staging.o_off);
        staging.gathers[i].legal_count = staging.chunk_gpu[i].at<std::uint8_t>(staging.o_lc);
        staging.gathers[i].chosen_idx = staging.chunk_gpu[i].at<std::uint8_t>(staging.o_ch);
        staging.gathers[i].target =
            train_critic ? staging.chunk_gpu[i].at<float>(staging.o_tgt) : nullptr;
        staging.gathers[i].old_logp = nullptr;
        staging.gathers[i].old_value = nullptr;
    }

    hydra3::cuda_check(
        cudaStreamCreateWithFlags(&staging.h2d_stream, cudaStreamNonBlocking),
        "bc h2d stream create"
    );
    for (std::size_t i = 0U; i < 2U; ++i) {
        hydra3::cuda_check(
            cudaEventCreateWithFlags(&staging.h2d_done[i], cudaEventDisableTiming),
            "bc h2d event create"
        );
    }
    const H2dGuard h2d_guard(staging.h2d_stream, &staging.h2d_done);

    hydra3::PolicyRunner val_runner(32U * 1024U * 1024U, false, opt.use_fp8);
    PinnedBuffer<std::uint32_t> h_perm(opt.chunk_decisions);
    std::size_t last_next_game = opt.start_game;
    std::size_t last_next_dec = opt.start_decision;

    BcEpochContext epoch_ctx{
        manifest,     &msum,  &opt,     max_act_rows,    &slots,         &staging, &h_perm,
        &params,      &optim, &trainer, &mb_trainer,     &val_runner,    &ppo_cfg, &opt_cfg,
        base_updates, stream, &stats,   &last_next_game, &last_next_dec,
    };

    for (int ep = 0; ep < opt.epochs; ++ep) {
        if (opt.max_chunks > 0U && stats.chunks_done >= opt.max_chunks) {
            break;
        }
        run_bc_mjai_epoch(ep, epoch_ctx);
    }
    if (!stats.has_val || opt.eval_every_chunks == 0U ||
        (stats.chunks_done % opt.eval_every_chunks) != 0U) {
        maybe_eval_and_save_bc_mjai(
            manifest,
            make_bc_eval_hook(
                opt,
                msum.val_count > 0U,
                base_updates,
                last_next_game,
                last_next_dec,
                true
            ),
            params,
            optim,
            val_runner,
            opt_cfg,
            stream,
            stats
        );
    }
    stats.bc_state_json = std::format(
        R"({{"next_game_cursor":{},"next_decision_offset":{}}})",
        last_next_game,
        last_next_dec
    );
}
#endif

}  // namespace

int cmd_bc(const std::vector<std::string>& args) {
    const BcOptions opt = parse_bc_options(args);

    const hydra3::CheckpointMeta init_meta = hydra3::read_checkpoint_meta(opt.init_path);
    hydra3::PolicyParams params(init_meta.config);
    hydra3::PolicyOptimState optim(params);
    hydra3::CheckpointMeta loaded_meta{};
    hydra3::load_checkpoint_v2(opt.init_path, params, &optim, &loaded_meta);

    hydra3::OptimizerConfig opt_cfg =
        loaded_meta.has_optimizer ? loaded_meta.opt_cfg : hydra3::OptimizerConfig{};
    opt_cfg.lr = opt.lr;
    opt_cfg.min_lr = opt.min_lr;
    opt_cfg.warmup_steps = opt.warmup_steps;
    opt_cfg.total_steps = opt.total_steps;
    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = true;
    ppo_cfg.value_coef = opt.value_coef;
    ppo_cfg.train_value_in_bc = (opt.value_coef > 0.0F);

    hydra3::PolicyTrainer trainer(32U * 1024U * 1024U, opt.use_fp8);
    const int cand_cap = std::max(opt.minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer
        mb_trainer(init_meta.config, opt.minibatch, cand_cap, opt.use_fp8);

    cudaStream_t stream = nullptr;
    hydra3::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bc stream");
    auto cleanup_stream = [&] noexcept {
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    };

    try {
        hydra3::HardwareSampler hw_sampler(loaded_meta.updates, opt.verbose);
        const auto t0 = Clock::now();
        BcRunStats stats{};

        if (std::filesystem::is_regular_file(opt.source_path)) {
            run_bc_h3corp(opt, params, optim, trainer, mb_trainer, ppo_cfg, opt_cfg, stream, stats);
        } else if (std::filesystem::is_directory(opt.source_path)) {
#ifdef HYDRA3_HAS_BC_RUST
            run_bc_mjai_dir(
                opt,
                params,
                optim,
                trainer,
                mb_trainer,
                ppo_cfg,
                opt_cfg,
                loaded_meta.updates,
                stream,
                stats
            );
#else
            throw std::runtime_error(
                "Directory MJAI BC requires HYDRA3_ENABLE_BC_RUST=ON (libhydra3_bc.a)"
            );
#endif
        } else {
            throw std::runtime_error("BC source not found: " + opt.source_path.string());
        }

        const auto t1 = Clock::now();
        hydra3::CheckpointMeta save_meta{};
        save_meta.config = init_meta.config;
        save_meta.updates = loaded_meta.updates + 1U;
        save_meta.has_optimizer = true;
        save_meta.opt_cfg = opt_cfg;
        save_meta.has_rng = true;
        save_meta.rng_seed = opt.seed;
        save_meta.bc_state_json = stats.bc_state_json;
        hydra3::save_checkpoint_v2(opt.out_path, params, &optim, save_meta, stream);
        hw_sampler.stop();

        const double ce = (stats.total_trainable > 0U)
            ? (stats.sum_ce / static_cast<double>(stats.total_trainable))
            : 0.0;
        const double ent = (stats.total_trainable > 0U)
            ? (stats.sum_ent / static_cast<double>(stats.total_trainable))
            : 0.0;
        const double val_loss = (stats.total_decisions > 0U)
            ? (stats.sum_val / static_cast<double>(stats.total_decisions))
            : 0.0;
        const double ms = elapsed_ms(t0, t1);
        std::print(
            R"({{"checkpoint":{},"decisions":{},"trainable_decisions":{},"updates":{},"ce_loss":{:.6f},"entropy":{:.6f},"value_loss":{:.6f},"nonfinite_skips":{})",
            json_escape(opt.out_path.string()),
            stats.total_decisions,
            stats.total_trainable,
            stats.total_updates,
            ce,
            ent,
            val_loss,
            stats.total_skips
        );
        if (stats.has_val) {
            std::print(
                R"(,"val_decisions":{},"val_ce":{:.6f},"val_top1":{:.6f},"val_entropy":{:.6f},"val_value_loss":{:.6f},"val_brier":{:.6f})",
                stats.last_val.decisions,
                stats.last_val.ce_loss,
                stats.last_val.top1_acc,
                stats.last_val.entropy,
                stats.last_val.value_loss,
                stats.last_val.value_brier
            );
        }
        if (opt.telemetry) {
            std::print(
                R"(,"telemetry":{{"elapsed_ms":{:.2f},"dec_per_s":{:.0f}}})",
                ms,
                static_cast<double>(stats.total_decisions) / (ms * 1e-3)
            );
        }
        std::println("}}");
    } catch (...) {
        cleanup_stream();
        throw;
    }
    cleanup_stream();
    return 0;
}

}  // namespace hydra3::cli
