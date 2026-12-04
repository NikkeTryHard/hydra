#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

#ifdef HYDRA3_HAS_BC_RUST
namespace {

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
    const hydra3::PolicyParams* params = nullptr;
    hydra3::PolicyRunner* runner = nullptr;
    hydra3::PolicyForwardWorkspace* ws = nullptr;
    hydra3::kernels::ArchiveGatherSrc arch{};
    hydra3::kernels::MinibatchDst mb{};
    std::uint16_t* d_ctok = nullptr;
    std::int8_t* d_cact = nullptr;
    std::uint32_t* d_coff = nullptr;
    std::uint8_t* d_clc = nullptr;
    std::uint8_t* d_cch = nullptr;
    float* d_ctgt = nullptr;
    const std::uint32_t* d_idx = nullptr;
    float* d_log = nullptr;
    float* d_val = nullptr;
    double* d_m7 = nullptr;
    std::size_t tok_elems = 0U;
    int mb_size = 0;
    int mb_cand_cap = 0;
};

void upload_val_chunk_h2d(
    const H3BcChunkDst& host,
    const H3BcChunkMeta& cm,
    const ValGpuState& st,
    cudaStream_t stream
) {
    hydra3::cuda_check(
        cudaMemcpyAsync(
            st.d_ctok,
            host.tokens_bf16,
            cm.decisions * st.tok_elems * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "val tok H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            st.d_cact,
            host.actions_i8,
            cm.action_rows * hydra3::kActionWidth,
            cudaMemcpyHostToDevice,
            stream
        ),
        "val act H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            st.d_coff,
            host.offsets_u32,
            cm.decisions * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "val off H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(st.d_clc, host.legal_u8, cm.decisions, cudaMemcpyHostToDevice, stream),
        "val lc H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(st.d_cch, host.chosen_u8, cm.decisions, cudaMemcpyHostToDevice, stream),
        "val ch H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            st.d_ctgt,
            host.targets_f32,
            cm.decisions * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ),
        "val tgt H2D"
    );
}

void eval_val_chunk_gpu(
    const H3BcChunkDst& host,
    const H3BcChunkMeta& cm,
    std::size_t max_decisions,
    ValGpuState& st,
    std::size_t& seen,
    cudaStream_t stream
) {
    upload_val_chunk_h2d(host, cm, st, stream);
    std::size_t pos = 0U;
    while (pos < cm.decisions && seen < max_decisions) {
        const std::size_t cap_left = max_decisions - seen;
        const std::size_t max_sub =
            std::min({static_cast<std::size_t>(st.mb_size), cm.decisions - pos, cap_left});
        std::size_t n_sub = 0U;
        std::size_t sum_a = 0U;
        while (n_sub < max_sub) {
            const auto lc = static_cast<std::size_t>(host.legal_u8[pos + n_sub]);
            if (n_sub > 0U && sum_a + lc > static_cast<std::size_t>(st.mb_cand_cap)) {
                break;
            }
            sum_a += lc;
            ++n_sub;
        }
        if (n_sub == 0U) {
            break;
        }
        hydra3::kernels::launch_gather_minibatch_bf16(
            st.arch,
            st.d_idx + pos,
            st.mb,
            static_cast<int>(n_sub),
            st.mb_cand_cap,
            stream
        );
        const int n_i = static_cast<int>(n_sub);
        const int b_pad = ((std::max(n_i, 16) + 15) / 16) * 16;
        if (b_pad > n_i) {
            hydra3::cuda_check(
                cudaMemsetAsync(
                    st.mb.legal_count + n_i,
                    0,
                    static_cast<std::size_t>(b_pad - n_i),
                    stream
                ),
                "val zero tail lc"
            );
        }
        const int a_raw = std::max(static_cast<int>(sum_a), 1);
        const int a_buck = std::min(((a_raw + 511) / 512) * 512, st.mb_cand_cap);
        st.runner->forward_ragged_bf16(
            *st.params,
            *st.ws,
            reinterpret_cast<const __nv_bfloat16*>(st.mb.tokens),
            st.mb.desc_i8,
            st.mb.offsets,
            st.mb.legal_count,
            b_pad,
            a_buck,
            st.d_log,
            st.d_val,
            stream
        );
        hydra3::kernels::launch_bc_eval_metrics(
            st.d_log,
            st.d_val,
            st.mb.offsets,
            st.mb.legal_count,
            st.mb.chosen_idx,
            st.mb.target,
            n_i,
            st.params->config().critic_classes,
            st.d_m7,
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
    int minibatch,
    std::size_t max_decisions,
    std::size_t num_workers,
    std::uint64_t seed,
    cudaStream_t stream
) {
    BcEvalResult res{};
    if (manifest == nullptr || max_decisions == 0U) {
        return res;
    }

    const auto t0 = Clock::now();
    const std::size_t chunk_cap = std::min<std::size_t>(max_decisions, 16384U);
    const std::size_t max_act_cap = chunk_cap * 12U;
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    const int mb_size = ((std::max(minibatch, 16) + 15) / 16) * 16;
    const int mb_cand_cap = std::max(mb_size * 12, 2048);

    PinnedBuffer<std::uint16_t> h_tok(chunk_cap * tok_elems);
    PinnedBuffer<std::int8_t> h_act(max_act_cap * hydra3::kActionWidth);
    PinnedBuffer<std::uint32_t> h_off(chunk_cap);
    PinnedBuffer<std::uint8_t> h_lc(chunk_cap);
    PinnedBuffer<std::uint8_t> h_ch(chunk_cap);
    PinnedBuffer<float> h_tgt(chunk_cap);
    PinnedBuffer<std::uint8_t> h_frc(chunk_cap);
    PinnedBuffer<std::uint32_t> h_idx(chunk_cap);
    std::iota(h_idx.data(), h_idx.data() + chunk_cap, 0U);

    const H3BcChunkDst dst_buf{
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

    hydra3::ArenaPlanner p;
    const std::size_t o_ctok = p.reserve<std::uint16_t>(chunk_cap * tok_elems);
    const std::size_t o_cact = p.reserve<std::int8_t>(max_act_cap * hydra3::kActionWidth);
    const std::size_t o_coff = p.reserve<std::uint32_t>(chunk_cap);
    const std::size_t o_clc = p.reserve<std::uint8_t>(chunk_cap);
    const std::size_t o_cch = p.reserve<std::uint8_t>(chunk_cap);
    const std::size_t o_ctgt = p.reserve<float>(chunk_cap);
    const auto mb_u = static_cast<std::size_t>(mb_size);
    const auto mc_u = static_cast<std::size_t>(mb_cand_cap);
    const std::size_t o_midx = p.reserve<std::uint32_t>(chunk_cap);
    const std::size_t o_mtok = p.reserve<std::uint16_t>(mb_u * tok_elems);
    const std::size_t o_mact = p.reserve<std::int8_t>(mc_u * hydra3::kActionWidth);
    const std::size_t o_moff = p.reserve<std::uint32_t>(mb_u);
    const std::size_t o_mlc = p.reserve<std::uint8_t>(mb_u);
    const std::size_t o_mch = p.reserve<std::uint8_t>(mb_u);
    const std::size_t o_mtgt = p.reserve<float>(mb_u);
    const std::size_t o_mcnt = p.reserve<std::uint32_t>(1U);
    const std::size_t o_log = p.reserve<float>(mc_u);
    const std::size_t o_val =
        p.reserve<float>(mb_u * static_cast<std::size_t>(params.config().critic_classes));
    const std::size_t o_m7 = p.reserve<double>(7U);

    hydra3::GpuArena dev_arena(p.total_bytes(256U));
    dev_arena.zero_async(stream);

    auto* d_idx = dev_arena.at<std::uint32_t>(o_midx);
    hydra3::cuda_check(
        cudaMemcpyAsync(
            d_idx,
            h_idx.data(),
            chunk_cap * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "val idx H2D"
    );

    hydra3::PolicyForwardWorkspace ws(params.config(), mb_size, mb_cand_cap, false);
    ValGpuState state{};
    state.params = &params;
    state.runner = &runner;
    state.ws = &ws;
    state.d_ctok = dev_arena.at<std::uint16_t>(o_ctok);
    state.d_cact = dev_arena.at<std::int8_t>(o_cact);
    state.d_coff = dev_arena.at<std::uint32_t>(o_coff);
    state.d_clc = dev_arena.at<std::uint8_t>(o_clc);
    state.d_cch = dev_arena.at<std::uint8_t>(o_cch);
    state.d_ctgt = dev_arena.at<float>(o_ctgt);
    state.arch.tokens = state.d_ctok;
    state.arch.desc_i8 = state.d_cact;
    state.arch.offsets = state.d_coff;
    state.arch.legal_count = state.d_clc;
    state.arch.chosen_idx = state.d_cch;
    state.arch.target = state.d_ctgt;
    state.mb.tokens = dev_arena.at<std::uint16_t>(o_mtok);
    state.mb.desc_i8 = dev_arena.at<std::int8_t>(o_mact);
    state.mb.offsets = dev_arena.at<std::uint32_t>(o_moff);
    state.mb.legal_count = dev_arena.at<std::uint8_t>(o_mlc);
    state.mb.chosen_idx = dev_arena.at<std::uint8_t>(o_mch);
    state.mb.target = dev_arena.at<float>(o_mtgt);
    state.mb.d_total_cands = dev_arena.at<std::uint32_t>(o_mcnt);
    state.d_idx = d_idx;
    state.d_log = dev_arena.at<float>(o_log);
    state.d_val = dev_arena.at<float>(o_val);
    state.d_m7 = dev_arena.at<double>(o_m7);
    state.tok_elems = tok_elems;
    state.mb_size = mb_size;
    state.mb_cand_cap = mb_cand_cap;

    const std::uint64_t val_seed = hydra3::derive_seed(seed, "bc/val", 0ULL);
    H3BcStream* raw_st =
        h3_bc_stream_open(manifest, 1, chunk_cap, max_act_cap, num_workers, 0U, 0U, 1, val_seed);
    if (raw_st == nullptr) {
        throw std::runtime_error(
            std::string("h3_bc_stream_open (val) failed: ") + h3_bc_last_error()
        );
    }
    const BcStreamGuard guard(raw_st);

    std::size_t seen = 0U;
    while (seen < max_decisions) {
        H3BcChunkMeta cm{};
        const int rc = h3_bc_stream_next(raw_st, &dst_buf, &cm);
        if (rc < 0) {
            throw std::runtime_error(
                std::string("h3_bc_stream_next (val) failed: ") + h3_bc_last_error()
            );
        }
        if (rc == 0 || cm.decisions == 0U) {
            break;
        }
        eval_val_chunk_gpu(dst_buf, cm, max_decisions, state, seen, stream);
    }

    std::array<double, 7> h_m7{};
    hydra3::cuda_check(
        cudaMemcpyAsync(h_m7.data(), state.d_m7, sizeof(h_m7), cudaMemcpyDeviceToHost, stream),
        "val copy metrics"
    );
    hydra3::cuda_check(cudaStreamSynchronize(stream), "val sync metrics");
    const auto t1 = Clock::now();

    const auto n_act = static_cast<std::uint64_t>(std::llround(h_m7[5]));
    const auto n_tot = static_cast<std::uint64_t>(std::llround(h_m7[6]));
    res.decisions = n_tot;
    res.trainable = n_act;
    if (n_act > 0U) {
        const double inv_a = 1.0 / static_cast<double>(n_act);
        res.ce_loss = h_m7[0] * inv_a;
        res.top1_acc = h_m7[1] * inv_a;
        res.entropy = h_m7[2] * inv_a;
    }
    if (n_tot > 0U) {
        const double inv_t = 1.0 / static_cast<double>(n_tot);
        res.value_loss = h_m7[3] * inv_t;
        res.value_brier = h_m7[4] * inv_t;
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
    cudaStream_t stream
) {
    hydra3::CheckpointMeta meta{};
    meta.config = params.config();
    meta.updates = hook.base_updates + 1U;
    meta.has_optimizer = true;
    meta.opt_cfg = opt_cfg;
    meta.has_rng = true;
    meta.rng_seed = hook.seed;
    meta.bc_state_json = std::format(
        R"({{"next_game_cursor":{},"next_decision_offset":{}}})",
        hook.last_next_game,
        hook.last_next_dec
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
    const bool periodic_save = !hook.force_eval && hook.save_every_chunks > 0U &&
        (stats.chunks_done % hook.save_every_chunks) == 0U;
    if (periodic_save) {
        save_bc_checkpoint(hook.out_path, params, optim, opt_cfg, hook, stream);
    }

    const bool do_eval = hook.has_val_split && (hook.val_decisions > 0U) &&
        (hook.force_eval ||
         (hook.eval_every_chunks > 0U && (stats.chunks_done % hook.eval_every_chunks) == 0U));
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
        hook.seed + stats.chunks_done,
        stream
    );
    stats.last_val = ev;
    stats.has_val = true;
    bool is_best = false;
    if (ev.trainable > 0U && ev.ce_loss < stats.best_val_ce) {
        stats.best_val_ce = ev.ce_loss;
        is_best = true;
        if (!hook.best_out_path.empty()) {
            save_bc_checkpoint(hook.best_out_path, params, optim, opt_cfg, hook, stream);
        }
    }
    if (!hook.force_eval) {
        std::println(
            R"({{"event":"bc_eval","chunk":{},"decisions":{},"updates":{},"val_decisions":{},"val_ce":{:.6f},"val_top1":{:.6f},"val_entropy":{:.6f},"val_value_loss":{:.6f},"val_brier":{:.6f},"is_best":{},"val_ms":{:.2f}}})",
            stats.chunks_done,
            stats.total_decisions,
            stats.total_updates,
            ev.decisions,
            ev.ce_loss,
            ev.top1_acc,
            ev.entropy,
            ev.value_loss,
            ev.value_brier,
            is_best ? "true" : "false",
            ev.elapsed_ms
        );
        (void)std::fflush(stdout);
    }
}
#else
BcEvalResult run_bc_validation_mjai(
    const H3BcManifest* /*manifest*/,
    const hydra3::PolicyParams& /*params*/,
    hydra3::PolicyRunner& /*runner*/,
    int /*minibatch*/,
    std::size_t /*max_decisions*/,
    std::size_t /*num_workers*/,
    std::uint64_t /*seed*/,
    cudaStream_t /*stream*/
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
