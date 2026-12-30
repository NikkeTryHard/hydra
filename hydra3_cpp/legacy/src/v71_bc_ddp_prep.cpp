#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_ddp_state.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

namespace {

[[nodiscard]] bool same_gpu_arch(int dev_a, int dev_b) noexcept {
    int maj_a = 0;
    int min_a = 0;
    int sm_a = 0;
    int maj_b = 0;
    int min_b = 0;
    int sm_b = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&maj_a, cudaDevAttrComputeCapabilityMajor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_a, cudaDevAttrComputeCapabilityMinor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_a, cudaDevAttrMultiProcessorCount, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&maj_b, cudaDevAttrComputeCapabilityMajor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_b, cudaDevAttrComputeCapabilityMinor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_b, cudaDevAttrMultiProcessorCount, dev_b) == cudaSuccess);
    if (!ok) {
        (void)cudaGetLastError();
        return false;
    }
    return (maj_a == maj_b) && (min_a == min_b) && (sm_a == sm_b);
}

void upload_rank_chunk_async(
    const RankState& r,
    const H3BcV71ChunkDst& host_dst,
    const H3BcChunkMeta& cm,
    std::size_t slot,
    bool wait_gpu_done
) {
    cuda_check(cudaSetDevice(r.dev_id), "v71 bc ddp h2d set dev");
    if (wait_gpu_done) {
        cuda_check(
            cudaStreamWaitEvent(r.h2d_s, r.ev_chunk_done[slot]->ev, 0U),
            "v71 bc ddp wait chunk nxt"
        );
    }
    r.g_chunks[slot].upload_async(host_dst, cm, r.h2d_s);
    if (r.crit_compact_enabled && r.crit_idx_used[slot] > 0U &&
        r.d_chunk_crit_idx[slot] != nullptr && r.h_crit_idx[slot] != nullptr) {
        cp_async(
            r.d_chunk_crit_idx[slot],
            r.h_crit_idx[slot]->data(),
            r.crit_idx_used[slot] * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
            r.h2d_s
        );
    }
    cuda_check(cudaEventRecord(r.ev_h2d_done[slot]->ev, r.h2d_s), "v71 bc ddp rec h2d");
}

void build_chunk_step_plan(
    const DdpShared& sh,
    const H3BcV71ChunkDst& host,
    const std::uint32_t* perm,
    std::size_t n_dec,
    std::vector<DdpStepPlan>& out_steps
) {
    out_steps.clear();
    const std::size_t world = sh.ranks.size();
    const auto mb_u = static_cast<std::size_t>(sh.opt->minibatch);
    const auto ga_u = static_cast<std::size_t>(sh.opt->grad_accum);
    const std::size_t step_stride = world * mb_u * ga_u;
    const auto cap_u = static_cast<std::size_t>(sh.cand_cap);

    auto sum_cands = [&](std::size_t pos, std::size_t cnt) noexcept -> int {
        std::size_t s = 0U;
        for (std::size_t i = 0U; i < cnt; ++i) {
            s += static_cast<std::size_t>(host.legal_u8[perm[pos + i]]);
        }
        return static_cast<int>(std::min<std::size_t>(s, cap_u));
    };

    for (std::size_t step_pos = 0U; step_pos < n_dec; step_pos += step_stride) {
        const std::size_t rem = std::min(step_stride, n_dec - step_pos);
        DdpStepPlan sp{};
        sp.per_rank.resize(world);
        sp.step_decs = rem;

        if (rem == step_stride) {
            for (std::size_t r = 0U; r < world; ++r) {
                sp.per_rank[r].reserve(ga_u);
                const std::size_t r_base = step_pos + r * ga_u * mb_u;
                for (std::size_t a = 0U; a < ga_u; ++a) {
                    const std::size_t p = r_base + a * mb_u;
                    sp.per_rank[r].push_back({p, sh.opt->minibatch, sum_cands(p, mb_u), 0U, 0, 0});
                }
            }
            sp.total_mbs = static_cast<int>(world * ga_u);
        } else {
            const std::size_t base = rem / world;
            const std::size_t extra = rem % world;
            std::size_t cursor = step_pos;
            for (std::size_t r = 0U; r < world; ++r) {
                std::size_t left = base + ((r < extra) ? 1U : 0U);
                while (left > 0U) {
                    const std::size_t b = std::min(mb_u, left);
                    sp.per_rank[r].push_back(
                        {cursor, static_cast<int>(b), sum_cands(cursor, b), 0U, 0, 0}
                    );
                    ++sp.total_mbs;
                    cursor += b;
                    left -= b;
                }
            }
        }
        out_steps.push_back(std::move(sp));
    }
}

}  // namespace

bool prepare_chunk_slot(
    DdpShared& sh,
    std::size_t slot,
    std::size_t chunk_idx,
    const H3BcChunkMeta& cm,
    bool wait_gpu_done,
    bool do_h2d
) {
    const std::size_t n_dec = cm.decisions;
    std::uint32_t* const perm = sh.h_perm[slot]->data();
    std::iota(perm, perm + n_dec, 0U);
    const std::uint64_t pseed =
        derive_seed(sh.opt->seed, "bc_v71/perm", static_cast<std::uint64_t>(chunk_idx));
    cli::fast_shuffle_u32(perm, n_dec, pseed);

    const H3BcV71ChunkDst& full_dst = sh.h_chunks[slot]->dst;
    build_chunk_step_plan(sh, full_dst, perm, n_dec, sh.prep[slot].steps);
    sh.prep[slot].cm = cm;
    sh.prep[slot].ready = true;

    if (!do_h2d || n_dec == 0U) {
        if (n_dec > 0U) {
            for (std::size_t r_idx = 0U; r_idx < sh.ranks.size(); ++r_idx) {
                fill_rank_crit_idx_unsharded(sh, r_idx, slot);
            }
        }
        return false;
    }

    if (sh.sharded_h2d) {
        const std::size_t world = sh.ranks.size();
        std::vector<std::string> errs(world);
        auto pack_and_upload = [&](std::size_t r_idx) noexcept {
            try {
                RankState& r = sh.ranks[r_idx];
                pack_rank_chunk_slice(sh, r_idx, slot, cm);
                upload_rank_chunk_async(
                    r,
                    r.h_rank_chunks[slot]->dst,
                    r.rank_cm[slot],
                    slot,
                    wait_gpu_done
                );
            } catch (const std::exception& e) {
                errs[r_idx] = e.what();
            } catch (...) {
                errs[r_idx] = "unknown ddp sharded h2d error";
            }
        };
        {
            std::vector<std::jthread> pool;
            pool.reserve(world - 1U);
            for (std::size_t r = 1U; r < world; ++r) {
                pool.emplace_back(pack_and_upload, r);
            }
            pack_and_upload(0U);
        }
        for (const std::string& err : errs) {
            if (!err.empty()) {
                throw std::runtime_error(err);
            }
        }
        return true;
    }

    for (std::size_t r_idx = 0U; r_idx < sh.ranks.size(); ++r_idx) {
        fill_rank_crit_idx_unsharded(sh, r_idx, slot);
        upload_rank_chunk_async(sh.ranks[r_idx], full_dst, cm, slot, wait_gpu_done);
    }
    return true;
}

void wait_prefetch_slot_ready_r0(DdpShared& sh, std::size_t nxt) {
    if (sh.async_h2d_ring && sh.h2d_pending[nxt]) {
        for (const RankState& r : sh.ranks) {
            cuda_check(cudaSetDevice(r.dev_id), "ddp wait h2d nxt dev");
            cuda_check(cudaEventSynchronize(r.ev_h2d_done[nxt]->ev), "ddp wait h2d");
        }
        sh.h2d_pending[nxt] = false;
    }
    if (!sh.sharded_h2d && sh.async_h2d_ring && sh.gpu_pending[nxt]) {
        for (const RankState& r : sh.ranks) {
            cuda_check(cudaSetDevice(r.dev_id), "ddp wait chunk nxt dev");
            cuda_check(cudaEventSynchronize(r.ev_chunk_done[nxt]->ev), "ddp wait chunk nxt perm");
        }
    }
    cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev before pf");
}

void run_prefetch_all_ranks(
    H3BcV71Stream* st,
    DdpShared& sh,
    std::size_t nxt,
    std::size_t nxt_chunk_idx,
    bool wait_gpu_done,
    DdpPrefetchOutcome& out
) noexcept {
    out.rc = h3_bc_v71_stream_next(st, &sh.h_chunks[nxt]->dst, &out.cm);
    if (out.rc < 0) {
        out.err = h3_bc_last_error();
        return;
    }
    if (out.rc == 0 || out.cm.decisions == 0U) {
        return;
    }
    try {
        out.uploaded =
            prepare_chunk_slot(sh, nxt, nxt_chunk_idx, out.cm, wait_gpu_done, sh.async_h2d_ring);
    } catch (const std::exception& e) {
        out.err = e.what();
        out.cuda_err = true;
    } catch (...) {
        out.err = "unknown ddp async prefetch error";
        out.cuda_err = true;
    }
}

void prewarm_and_broadcast_cublas_plans(DdpShared& sh, std::size_t slot, const H3BcChunkMeta& cm) {
    const std::size_t cur_slot = slot;
    const H3BcChunkMeta& cur_cm = cm;
    if (sh.ranks.empty() || sh.prep[cur_slot].steps.empty() ||
        sh.prep[cur_slot].steps[0].per_rank.empty() ||
        sh.prep[cur_slot].steps[0].per_rank[0].empty()) {
        return;
    }
    RankState& r0 = sh.ranks[0];
    const MicroSlice& sl = sh.prep[cur_slot].steps[0].per_rank[0][0];
    if (sl.batch <= 0 || r0.trainer == nullptr || r0.tws == nullptr || r0.params == nullptr ||
        r0.optim == nullptr) {
        return;
    }

    const V71BcOptions& opt = *sh.opt;
    const V71PolicyParams& params = *r0.params;
    const V71ModelConfig& cfg = params.config();
    cuda_check(cudaSetDevice(r0.dev_id), "ddp prewarm set dev");
    cudaStream_t s = r0.train_s;

    const std::size_t g_idx = sh.async_h2d_ring ? cur_slot : 0U;
    const GpuChunkSlot& gpu = r0.g_chunks[g_idx];
    if (!sh.async_h2d_ring || !sh.h2d_pending[cur_slot]) {
        gpu.upload_async(sh.h_chunks[cur_slot]->dst, cur_cm, s);
    } else {
        cuda_check(cudaStreamWaitEvent(s, r0.ev_h2d_done[cur_slot]->ev, 0U), "ddp prewarm h2d");
    }
    if (!sh.sharded_h2d) {
        cp_async(
            r0.mb.perm,
            sh.h_perm[cur_slot]->data(),
            cur_cm.decisions * 4U,
            cudaMemcpyHostToDevice,
            s
        );
    }
    cuda_check(
        cudaMemsetAsync(r0.mb.meta, 0, 2U * sizeof(std::uint32_t), s),
        "ddp prewarm zero meta"
    );

    const MbGpuBufs& mb = r0.mb;
    const kernels::BcV71GatherViews gv = make_bc_gather_views(mb, gpu, sl.pos);
    kernels::launch_v71_bc_gather_minibatch(
        {sl.batch, static_cast<int>(kTokElemsV71), sh.cand_cap},
        gv,
        s
    );

    const auto w_sz = static_cast<std::size_t>(cfg.width);
    const auto mc_sz = static_cast<std::size_t>(std::max(r0.tws->max_cands, 0));
    const std::array<std::pair<void*, std::size_t>, 4U> sc_bufs{{
        {r0.tws->edit_in, mc_sz * 6U * w_sz * sizeof(float)},
        {r0.tws->desc_in, mc_sz * 4U * w_sz * sizeof(float)},
        {r0.tws->edit_in_bf16, mc_sz * 6U * w_sz * sizeof(__nv_bfloat16)},
        {r0.tws->desc_in_bf16, mc_sz * 4U * w_sz * sizeof(__nv_bfloat16)},
    }};
    for (const auto& [ptr, bytes] : sc_bufs) {
        if (ptr != nullptr && bytes > 0U) {
            cuda_check(cudaMemsetAsync(ptr, 0, bytes, s), "ddp prewarm zero scorer");
        }
    }

    std::vector<int> crit_caps;
    crit_caps.push_back(0);
    if (r0.crit_compact_enabled && r0.d_crit_idx != nullptr && r0.tws->crit_compact_cap > 0) {
        constexpr std::array<int, 3U> kCritBuckets{64, 128, 256};
        for (const int cb : kCritBuckets) {
            if (cb < sl.batch && cb <= r0.tws->crit_compact_cap) {
                crit_caps.push_back(cb);
            }
        }
        std::vector<std::uint16_t> h_dummy_crit(
            static_cast<std::size_t>(r0.tws->crit_compact_cap),
            0xFFFFU
        );
        if (!h_dummy_crit.empty()) {
            h_dummy_crit.front() = 0U;
        }
        cp_async(
            r0.d_crit_idx,
            h_dummy_crit.data(),
            h_dummy_crit.size() * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
            s
        );
        cuda_check(cudaStreamSynchronize(s), "ddp prewarm dummy crit sync");
    }

    const int max_c = std::min(sh.cand_cap, r0.tws->max_cands);
    const auto b64 = static_cast<std::int64_t>(sl.batch);
    const auto cap64 = static_cast<std::int64_t>(std::max(max_c, 0));
    std::vector<int> cand_caps;
    constexpr std::array<int, 4U> kCandMults{8, 10, 12, 16};
    for (const int mult : kCandMults) {
        const int c = static_cast<int>(std::min<std::int64_t>(b64 * mult, cap64));
        if (c > 0 && std::ranges::find(cand_caps, c) == cand_caps.end()) {
            cand_caps.push_back(c);
        }
    }
    if (cand_caps.empty()) {
        cand_caps.push_back(std::max(max_c, 0));
    }

    const bool eff_belief = mb.has_belief && !cfg.is_priv_critic && cfg.enable_belief_heads;
    const bool use_b12 = eff_belief && (opt.w_b1 > 0.0F || opt.w_b2a > 0.0F || opt.w_b2b > 0.0F);
    const bool use_hl = eff_belief && (opt.w_b3_hl > 0.0F) && (mb.b3d != nullptr);
    const bool use_b3c = eff_belief && (opt.w_b3_cls > 0.0F) && (mb.b3c != nullptr);

    const std::size_t min_passes = (opt.grad_accum > 1) ? 2U : 1U;
    const std::size_t n_passes = std::max({cand_caps.size(), crit_caps.size(), min_passes});
    for (std::size_t pi = 0U; pi < n_passes; ++pi) {
        const int c_cap = cand_caps[std::min(pi, cand_caps.size() - 1U)];
        const int tc = std::min(sl.total_cands, c_cap);
        const int crit_cap = crit_caps[std::min(pi, crit_caps.size() - 1U)];
        const bool use_crit = (crit_cap > 0) && (r0.d_crit_idx != nullptr);
        const V71ForwardInputs fi{
            mb.tok,
            mb.desc,
            mb.off,
            mb.lc,
            nullptr,
            sl.batch,
            tc,
            c_cap,
            false,
            use_b12,
            use_hl || use_b3c,
            use_crit ? r0.d_crit_idx : nullptr,
            use_crit ? 1 : 0,
            use_crit ? crit_cap : 0,
        };
        const V71BackwardGrads bg{
            mb.d_logits,
            (opt.value_coef > 0.0F) ? mb.d_val4 : nullptr,
            nullptr,
            (eff_belief && opt.w_b1 > 0.0F) ? mb.d_b1 : nullptr,
            (eff_belief && opt.w_b2a > 0.0F) ? mb.d_b2a : nullptr,
            (eff_belief && opt.w_b2b > 0.0F) ? mb.d_b2b : nullptr,
            use_hl ? mb.d_b3_hl : nullptr,
            use_b3c ? mb.d_b3_cls : nullptr,
            opt.detach_critic_enc,
            pi == 0U,
        };
        r0.trainer->forward(params, *r0.tws, fi, s);
        const bool has_enc = r0.trainer->backward_heads(params, *r0.tws, *r0.optim, fi, bg, s);
        const bool need_enc = has_enc && (pi == 0U || (pi == 1U && opt.grad_accum > 1));
        if (need_enc) {
            r0.trainer->backward_encoder_range(
                params,
                *r0.tws,
                *r0.optim,
                fi,
                V71EncBwdRange{-1, 0, true, true},
                s
            );
        } else {
            r0.tws->h100_dw_overwrite_active = false;
        }
    }

    r0.tws->d_enc_h_prezeroed = false;
    r0.tws->h100_dw_overwrite_active = false;
    r0.optim->zero_grad(s);
    cuda_check(
        cudaMemsetAsync(r0.mb.meta, 0, 2U * sizeof(std::uint32_t), s),
        "ddp prewarm clr meta"
    );
    if (r0.graph_h100 != nullptr) {
        r0.graph_h100->reset_scorer_zeroed();
    } else if (r0.graph_g4 != nullptr) {
        r0.graph_g4->reset_scorer_zeroed();
    }
    cuda_check(cudaStreamSynchronize(s), "ddp prewarm r0 sync");
    if (r0.trainer->aux_stream() != nullptr) {
        cuda_check(cudaStreamSynchronize(r0.trainer->aux_stream()), "ddp prewarm r0 aux sync");
    }

    for (std::size_t r = 1U; r < sh.ranks.size(); ++r) {
        if (!same_gpu_arch(r0.dev_id, sh.ranks[r].dev_id)) {
            continue;
        }
        cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp copy plan set dev");
        sh.ranks[r].trainer->cublas().copy_plan_cache_from(r0.trainer->cublas());
        if (sh.ranks[r].trainer->aux_cublas() != nullptr && r0.trainer->aux_cublas() != nullptr) {
            sh.ranks[r].trainer->aux_cublas()->copy_plan_cache_from(*r0.trainer->aux_cublas());
        }
    }
    cuda_check(cudaSetDevice(r0.dev_id), "ddp prewarm restore r0 dev");
}

void save_ckpt_r0(const DdpShared& sh, const std::filesystem::path& path, bool with_opt) {
    const RankState& r0 = sh.ranks[0];
    cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp save set dev");
    V71OptimState* opt_arg = with_opt ? r0.optim : nullptr;
    const V71CheckpointMeta meta = make_save_meta(*sh.rs, *r0.params, r0.optim, with_opt);
    save_v71_checkpoint(path, *r0.params, opt_arg, meta, r0.train_s);
}

void save_step_snapshot_r0(const DdpShared& sh, std::uint32_t step) {
    const V71BcOptions& opt = *sh.opt;
    if (opt.snapshot_every_steps == 0U || opt.snapshot_dir.empty() || step == 0U ||
        (step % opt.snapshot_every_steps) != 0U) {
        return;
    }
    std::filesystem::create_directories(opt.snapshot_dir);
    save_ckpt_r0(sh, opt.snapshot_dir / std::format("step_{:06d}.safetensors", step), false);
}

void run_and_record_eval_r0(DdpShared& sh) {
    const V71BcOptions& opt = *sh.opt;
    const RankState& r0 = sh.ranks[0];
    BcRunState& rs = *sh.rs;
    cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp eval set dev");
    bool use_multi_h100 = (sh.dev_prof != nullptr) && sh.dev_prof->is_h100 &&
        (sh.ranks.size() > 1U) && h100_bc_eval_fast_enabled();
    for (std::size_t r = 1U; use_multi_h100 && r < sh.ranks.size(); ++r) {
        if (!same_gpu_arch(r0.dev_id, sh.ranks[r].dev_id)) {
            use_multi_h100 = false;
        }
    }
    V71BcEvalResult val{};
    if (use_multi_h100) {
        broadcast_model_state(sh, 0, false);
        for (const RankState& r : sh.ranks) {
            cuda_check(cudaSetDevice(r.dev_id), "v71 bc ddp eval sync dev");
            cuda_check(cudaStreamSynchronize(r.train_s), "v71 bc ddp eval sync");
        }
        cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp eval restore r0");
        std::vector<const V71PolicyParams*> params_vec;
        std::vector<V71PolicyRunner*> runners_vec;
        params_vec.reserve(sh.ranks.size());
        runners_vec.reserve(sh.ranks.size());
        const std::size_t eval_ws = sh.dev_prof->cublas_ws_bytes;
        for (std::size_t r = 0U; r < sh.ranks.size(); ++r) {
            params_vec.push_back(sh.ranks[r].params);
            if (r == 0U) {
                runners_vec.push_back(sh.r0_runner);
            } else {
                if (!sh.ranks[r].eval_runner) {
                    cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "v71 bc ddp eval runner dev");
                    sh.ranks[r].eval_runner = std::make_unique<V71PolicyRunner>(eval_ws, false);
                    sh.ranks[r].eval_runner->cublas().copy_plan_cache_from(sh.r0_runner->cublas());
                }
                runners_vec.push_back(sh.ranks[r].eval_runner.get());
            }
        }
        cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp eval restore r0 pre");
        val = run_v71_bc_validation_mjai_h100_multi_gpu(
            sh.manifest,
            params_vec,
            runners_vec,
            sh.devs,
            opt,
            sh.train_streams
        );
        cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp eval restore r0 post");
    } else {
        val = run_v71_bc_validation_mjai(sh.manifest, *r0.params, *sh.r0_runner, opt, r0.train_s);
    }
    const bool is_best = (!rs.cursor.has_best_val_ce || val.ce_loss < rs.cursor.best_val_ce);
    if (is_best) {
        rs.cursor.best_val_ce = val.ce_loss;
        rs.cursor.has_best_val_ce = true;
    }
    rs.has_eval = true;
    rs.last_eval_chunk = rs.cursor.chunk_idx;
    print_v71_bc_val_json(
        val,
        r0.optim->step(),
        rs.cursor.chunk_idx,
        rs.cursor.decisions_seen,
        is_best
    );
    if (is_best && !opt.best_out_path.empty()) {
        save_ckpt_r0(sh, opt.best_out_path, true);
    }
}

void finalize_chunk_r0(DdpShared& sh, PendingChunkClose& chunk, std::uint32_t opt_step) {
    BcRunState& rs = *sh.rs;
    std::uint32_t total_ov = 0U;
    for (const RankState& r : sh.ranks) {
        total_ov += r.h_ov[chunk.ov_slot]->data()[0];
    }
    chunk.metrics.overflows = total_ov;
    chunk.metrics.games_skipped = chunk.cm.games_skipped;
    rs.total_overflows += total_ov;
    if (total_ov > 0U) {
        std::println(
            stderr,
            "WARN: v7.1 BC DDP chunk {} overflows={} cap={}",
            rs.cursor.chunk_idx + 1U,
            total_ov,
            sh.cand_cap
        );
        (void)std::fflush(stderr);
    }
    ++rs.cursor.chunk_idx;
    ++rs.chunks_this_run;
    rs.cursor.decisions_seen += static_cast<std::uint64_t>(chunk.trained_decs);
    rs.cursor.next_game_cursor = chunk.cm.next_game_cursor;
    rs.cursor.next_decision_offset = chunk.cm.next_decision_offset;
    const double ms = cli::elapsed_ms(chunk.ct0, cli::Clock::now());
    print_bc_chunk_json(rs, chunk.metrics, opt_step, chunk.trained_decs, ms);
    if (sh.opt->max_chunks > 0U && rs.chunks_this_run >= sh.opt->max_chunks) {
        rs.hit_limit = true;
    }
}

}  // namespace hydra3::v71::bc_detail

#endif
