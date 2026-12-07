#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"
#include "v71_bc_ddp_state.hpp"

namespace hydra3::v71 {

namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
void run_v71_bc_microbatch_eager(const V71BcGraphMicroArgs& args, cudaStream_t s);
}  // namespace detail

#ifdef HYDRA3_HAS_BC_RUST

namespace bc_detail {

namespace {

using cli::Clock;
using cli::PinnedBuffer;

constexpr std::uint32_t kWeightSyncEverySteps = 128U;
constexpr std::uint32_t kMomentSyncEverySteps = 512U;

void print_ddp_init_json(const V71DdpCollective& coll) {
    std::string dev_json = "[";
    const auto ids = coll.device_ids();
    for (std::size_t i = 0U; i < ids.size(); ++i) {
        if (i > 0U) {
            dev_json.push_back(',');
        }
        dev_json += std::to_string(ids[i]);
    }
    dev_json.push_back(']');
    std::println(
        R"({{"event":"bc_ddp_init","world_size":{},"backend":"{}","nccl_version":{},"devices":{}}})",
        coll.world_size(),
        coll.backend_name(),
        coll.nccl_version(),
        dev_json
    );
    (void)std::fflush(stdout);
}

void save_ckpt_r0(const DdpShared& sh, const std::filesystem::path& path, bool with_opt) {
    const RankState& r0 = sh.ranks[0];
    cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp save set dev");
    V71OptimState* opt_arg = with_opt ? r0.optim : nullptr;
    const V71CheckpointMeta meta = make_save_meta(*sh.rs, *r0.params, r0.optim, with_opt);
    save_v71_checkpoint(path, *r0.params, opt_arg, meta, r0.train_s);
}

void save_step_snapshot_r0(const DdpShared& sh) {
    const V71BcOptions& opt = *sh.opt;
    const std::uint32_t step = sh.ranks[0].optim->step();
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
    const V71BcEvalResult val =
        run_v71_bc_validation_mjai(sh.manifest, *r0.params, *sh.r0_runner, opt, r0.train_s);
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

void broadcast_model_state(DdpShared& sh, int root, bool include_moments) {
    const std::size_t numel = sh.ranks[0].params->total_numel();
    sh.coll.broadcast_bytes(sh.f32_ptrs, numel * sizeof(float), root, sh.train_streams);
    if (sh.ranks[0].params->bf16_base() != nullptr) {
        sh.coll
            .broadcast_bytes(sh.bf16_ptrs, numel * sizeof(__nv_bfloat16), root, sh.train_streams);
    }
    if (include_moments) {
        sh.coll.broadcast_bytes(sh.m_ptrs, numel * sizeof(float), root, sh.train_streams);
        sh.coll.broadcast_bytes(sh.v_ptrs, numel * sizeof(float), root, sh.train_streams);
    }
}

void build_chunk_step_plan(
    const DdpShared& sh,
    const H3BcV71ChunkDst& host,
    std::size_t n_dec,
    std::vector<DdpStepPlan>& out_steps
) {
    out_steps.clear();
    const std::size_t world = sh.ranks.size();
    const auto mb_u = static_cast<std::size_t>(sh.opt->minibatch);
    const auto ga_u = static_cast<std::size_t>(sh.opt->grad_accum);
    const std::size_t step_stride = world * mb_u * ga_u;
    const std::uint32_t* const perm = sh.h_perm->data();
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
                    sp.per_rank[r].push_back({p, sh.opt->minibatch, sum_cands(p, mb_u)});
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
                    sp.per_rank[r].push_back({cursor, static_cast<int>(b), sum_cands(cursor, b)});
                    ++sp.total_mbs;
                    cursor += b;
                    left -= b;
                }
            }
        }
        out_steps.push_back(std::move(sp));
    }
}

void run_rank_microbatch(
    RankState& rs_dev,
    const DdpShared& sh,
    const GpuChunkSlot& gpu,
    const MicroSlice& sl,
    int accum
) {
    const V71BcOptions& opt = *sh.opt;
    const MbGpuBufs& mb = rs_dev.mb;
    const int cand_cap = sh.cand_cap;
    cudaStream_t s = rs_dev.train_s;

    const kernels::BcV71GatherViews gv{
        mb.perm + sl.pos, gpu.tok, gpu.act, gpu.off, gpu.lc,  gpu.ch,     gpu.st4,
        gpu.aw,           gpu.b1,  gpu.b2a, gpu.b2b, gpu.b3d, gpu.b3c,    mb.tok,
        mb.desc,          mb.off,  mb.lc,   mb.ch,   mb.st4,  mb.aw,      mb.b1,
        mb.b2a,           mb.b2b,  mb.b3d,  mb.b3c,  mb.meta, mb.meta + 1
    };
    kernels::launch_v71_bc_gather_minibatch(
        {sl.batch, static_cast<int>(kTokElemsV71), cand_cap},
        gv,
        s
    );

    const float ls = compute_v71_label_smoothing(
        opt.label_smoothing,
        opt.label_smoothing_end,
        rs_dev.optim->step() + 1U,
        opt.warmup_steps,
        opt.stable_steps,
        sh.rs->lr_cfg.total_steps
    );
    const V71BcGraphMicroArgs ga{
        rs_dev.params,
        rs_dev.trainer.get(),
        rs_dev.tws.get(),
        rs_dev.optim,
        mb.tok,
        mb.desc,
        mb.off,
        mb.lc,
        mb.ch,
        mb.st4,
        mb.aw,
        mb.b1,
        mb.b2a,
        mb.b2b,
        mb.b3d,
        mb.b3c,
        mb.d_logits,
        mb.d_val4,
        mb.d_b1,
        mb.d_b2a,
        mb.d_b2b,
        mb.d_b3_hl,
        mb.d_b3_cls,
        mb.d_losses,
        sl.batch,
        sl.total_cands,
        cand_cap,
        mb.has_belief,
        accum == 0,
        opt.value_coef,
        ls,
        opt.w_b1,
        opt.w_b2a,
        opt.w_b2b,
        opt.w_b3_hl,
        opt.w_b3_cls,
        opt.detach_critic_enc,
    };
    if (rs_dev.graph_g4 != nullptr) {
        rs_dev.graph_g4->run_microbatch(ga, s);
    } else {
        detail::run_v71_bc_microbatch_eager(ga, s);
    }
    float* ldst = rs_dev.h_lring->data() + static_cast<std::size_t>(accum) * 10U;
    cp_async(ldst, mb.d_losses, 40U, cudaMemcpyDeviceToHost, s);
}

void run_prefetch_all_ranks(
    H3BcV71Stream* st,
    H3BcV71ChunkDst* h_dst,
    const DdpShared& sh,
    std::size_t nxt,
    bool wait_gpu_done,
    DdpPrefetchOutcome& out
) noexcept {
    out.rc = h3_bc_v71_stream_next(st, h_dst, &out.cm);
    if (out.rc < 0) {
        out.err = h3_bc_last_error();
        return;
    }
    if (!sh.async_h2d_ring || out.rc == 0 || out.cm.decisions == 0U) {
        return;
    }
    try {
        for (const RankState& r : sh.ranks) {
            cuda_check(cudaSetDevice(r.dev_id), "v71 bc ddp h2d set dev");
            if (wait_gpu_done) {
                cuda_check(
                    cudaStreamWaitEvent(r.h2d_s, r.ev_chunk_done[nxt]->ev, 0U),
                    "v71 bc ddp wait chunk nxt"
                );
            }
            r.g_chunks[nxt].upload_async(*h_dst, out.cm, r.h2d_s);
            cuda_check(cudaEventRecord(r.ev_h2d_done[nxt]->ev, r.h2d_s), "v71 bc ddp rec h2d");
        }
        out.uploaded = true;
    } catch (const std::exception& e) {
        out.err = e.what();
        out.cuda_err = true;
    } catch (...) {
        out.err = "unknown ddp async h2d error";
        out.cuda_err = true;
    }
}

void finish_step_coordinator(DdpShared& sh, const DdpStepPlan& sp, double lr_now, bool use_hl) {
    const V71BcOptions& opt = *sh.opt;
    const RankState& r0 = sh.ranks[0];
    bool any_nf = false;
    bool any_ok = false;
    int clean_root = -1;
    for (std::size_t rk = 0U; rk < sh.ranks.size(); ++rk) {
        const float gsq = sh.ranks[rk].h_gn_sq->data()[0];
        const std::uint32_t nf = sh.ranks[rk].h_nf->data()[0];
        if ((nf != 0U) || !std::isfinite(gsq)) {
            any_nf = true;
        } else {
            any_ok = true;
            if (clean_root < 0) {
                clean_root = static_cast<int>(rk);
            }
        }
    }
    sh.step_dec.any_nf = any_nf;
    sh.step_dec.stop_chunk = false;
    sh.chunk_trained_decs += sp.step_decs;
    if (any_nf) {
        if (any_ok && clean_root >= 0) {
            broadcast_model_state(sh, clean_root, true);
            cuda_check(cudaSetDevice(r0.dev_id), "ddp r0 restore dev after nf bcast");
        }
        ++sh.chunk_metrics.skips;
        ++sh.rs->total_skips;
        return;
    }

    const double gn = std::sqrt(std::max(0.0, static_cast<double>(r0.h_gn_sq->data()[0])));
    const auto mg = static_cast<double>(opt.max_grad_norm);
    sh.chunk_metrics.gn_sum += gn;
    sh.chunk_metrics.gn_max = std::max(sh.chunk_metrics.gn_max, gn);
    sh.chunk_metrics.clipped_steps += (mg > 0.0 && gn > mg) ? 1U : 0U;
    sh.chunk_metrics.last_lr = lr_now;
    ++sh.chunk_metrics.steps;
    ++sh.rs->total_steps;
    for (std::size_t rk = 0U; rk < sh.ranks.size(); ++rk) {
        const std::size_t n_mb = sp.per_rank[rk].size();
        for (std::size_t k = 0U; k < n_mb; ++k) {
            const float* row = sh.ranks[rk].h_lring->data() + k * 10U;
            const auto bw = static_cast<double>(row[5]);
            sh.chunk_metrics.ce_sum += static_cast<double>(row[0]);
            sh.chunk_metrics.ent_sum += static_cast<double>(row[1]);
            sh.chunk_metrics.aw_sum += static_cast<double>(row[4]);
            sh.chunk_metrics.val_sum += bw * static_cast<double>(row[2]);
            sh.chunk_metrics.b3_cls_sum += bw * static_cast<double>(row[3]);
            sh.chunk_metrics.b1_sum += bw * static_cast<double>(row[6]);
            sh.chunk_metrics.b2a_sum += bw * static_cast<double>(row[7]);
            sh.chunk_metrics.b2b_sum += bw * static_cast<double>(row[8]);
            if (use_hl) {
                sh.chunk_metrics.b3_hl_sum +=
                    bw * (static_cast<double>(row[9]) / static_cast<double>(opt.w_b3_hl));
            }
            sh.chunk_metrics.b_sum += bw;
        }
    }
    const std::uint32_t cur_step = r0.optim->step();
    if ((cur_step % kWeightSyncEverySteps) == 0U) {
        broadcast_model_state(sh, 0, (cur_step % kMomentSyncEverySteps) == 0U);
        cuda_check(cudaSetDevice(r0.dev_id), "ddp r0 restore dev after sync");
    }
    save_step_snapshot_r0(sh);
    if (opt.max_steps > 0U && cur_step >= opt.max_steps) {
        sh.rs->hit_limit = true;
        sh.step_dec.stop_chunk = true;
    }
}

void rank_execute_chunk(DdpShared& sh, std::size_t r_idx) {
    RankState& me = sh.ranks[r_idx];
    const DdpChunkWork& w = sh.work;
    const std::size_t g_idx = sh.async_h2d_ring ? w.cur_slot : 0U;
    const GpuChunkSlot& gpu = me.g_chunks[g_idx];
    cudaStream_t s = me.train_s;
    cuda_check(cudaSetDevice(me.dev_id), "v71 bc ddp chunk set dev");

    if (w.need_upload_cur) {
        gpu.upload_async(sh.h_chunks[w.cur_slot]->dst, w.cm, s);
    } else if (sh.async_h2d_ring) {
        cuda_check(cudaStreamWaitEvent(s, me.ev_h2d_done[w.cur_slot]->ev, 0U), "ddp wait h2d");
    }
    cp_async(me.mb.perm, sh.h_perm->data(), w.n_dec * 4U, cudaMemcpyHostToDevice, s);
    cuda_check(cudaMemsetAsync(me.mb.meta + 1, 0, sizeof(std::uint32_t), s), "ddp zero ov");

    V71OptimConfig local_opt = sh.rs->opt_cfg;
    const std::size_t total_numel = me.params->total_numel();
    const bool use_hl = me.mb.has_belief && (sh.opt->w_b3_hl > 0.0F);

    for (const DdpStepPlan& sp : w.steps) {
        const auto& my_mbs = sp.per_rank[r_idx];
        if (my_mbs.empty()) {
            me.optim->zero_grad(s);
        } else {
            for (std::size_t a = 0U; a < my_mbs.size(); ++a) {
                run_rank_microbatch(me, sh, gpu, my_mbs[a], static_cast<int>(a));
            }
        }

        sh.bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        if (r_idx == 0U) {
            sh.coll.allreduce_sum_f32(sh.grad_ptrs, total_numel, sh.train_streams);
            cuda_check(cudaSetDevice(me.dev_id), "ddp r0 restore dev after ar");
        }

        sh.bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        if (sp.total_mbs > 1) {
            const float inv = 1.0F / static_cast<float>(sp.total_mbs);
            detail::v71_bc_scale_f32_inplace(me.optim->grad_base(), total_numel, inv, s);
        }
        const std::uint32_t prev_step = me.optim->step();
        const double lr_now = compute_v71_lr(sh.rs->lr_cfg, prev_step + 1U);
        local_opt.lr_enc = static_cast<float>(lr_now);
        local_opt.lr_scorer = static_cast<float>(lr_now);
        local_opt.lr_critic =
            static_cast<float>(lr_now * static_cast<double>(sh.opt->critic_lr_scale));
        me.trainer->optimizer_step(*me.params, *me.optim, local_opt, nullptr, s);

        cp_async(me.h_gn_sq->data(), me.optim->grad_norm_sq(), 4U, cudaMemcpyDeviceToHost, s);
        cp_async(me.h_nf->data(), me.optim->nonfinite_flag(), 4U, cudaMemcpyDeviceToHost, s);
        cuda_check(cudaStreamSynchronize(s), "v71 bc ddp step sync");

        sh.bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        if (r_idx == 0U) {
            finish_step_coordinator(sh, sp, lr_now, use_hl);
        }

        sh.bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        if (sh.step_dec.any_nf) {
            me.optim->set_step(prev_step);
            me.optim->zero_grad(s);
            if (me.graph_g4 != nullptr) {
                me.graph_g4->reset_scorer_zeroed();
            }
        }
        if (sh.step_dec.stop_chunk) {
            break;
        }
    }

    if (sh.async_h2d_ring) {
        cuda_check(cudaEventRecord(me.ev_chunk_done[w.cur_slot]->ev, s), "ddp rec chunk done");
    }
    cp_async(me.h_ov->data(), me.mb.meta + 1, 4U, cudaMemcpyDeviceToHost, s);
    cuda_check(cudaStreamSynchronize(s), "v71 bc ddp chunk ov sync");
    sh.bar->arrive_and_wait();
}

void worker_rank_main(DdpShared& sh, std::size_t r_idx, const V71ModelConfig& cfg) {
    BarrierDropGuard drop_guard(*sh.bar);
    try {
        sh.ranks[r_idx].init(
            static_cast<int>(r_idx),
            sh.devs[r_idx],
            cfg,
            *sh.opt,
            *sh.dev_prof,
            sh.async_h2d_ring,
            sh.cand_cap,
            sh.chunk_decs,
            sh.act_cap,
            nullptr,
            nullptr
        );
        sh.bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        sh.bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        for (;;) {
            sh.bar->arrive_and_wait();
            if (sh.has_failed() || sh.work.stop) {
                break;
            }
            rank_execute_chunk(sh, r_idx);
            if (sh.has_failed()) {
                break;
            }
        }
        drop_guard.disarm();
    } catch (...) {
        sh.record_exception(std::current_exception());
    }
}

void run_rank0_epochs(DdpShared& sh) {
    const V71BcOptions& opt = *sh.opt;
    BcRunState& rs = *sh.rs;
    const std::string assets_s = opt.assets_dir.string();
    const std::string grp_s = opt.grp_weights_path.string();
    const std::string pw_s = opt.player_weights_path.string();
    const auto cstr = [](const std::string& x) noexcept {
        return x.empty() ? nullptr : x.c_str();
    };

    for (std::size_t ep = rs.cursor.epoch; std::cmp_less(ep, opt.epochs) && !rs.hit_limit; ++ep) {
        rs.cursor.epoch = ep;
        H3BcV71StreamOpts so{};
        so.chunk_decisions = sh.chunk_decs;
        so.max_action_rows = sh.act_cap;
        so.num_workers = opt.num_workers;
        so.start_game = (rs.chunks_this_run == 0U) ? opt.start_game : 0U;
        so.start_decision = (rs.chunks_this_run == 0U) ? opt.start_decision : 0U;
        so.has_shuffle_seed = 1;
        so.shuffle_seed = derive_seed(opt.seed, "bc_v71/epoch", static_cast<std::uint64_t>(ep));
        so.reservoir_decisions = opt.reservoir_decisions;
        so.augment_mode = opt.augment_mode;
        so.grp_lambda_mc = opt.grp_lambda_mc;
        so.assets_dir_or_null = cstr(assets_s);
        so.grp_weights_path_or_null = cstr(grp_s);
        so.player_weights_path_or_null = cstr(pw_s);
        so.actor_weight_min = opt.actor_weight_min;
        so.actor_weight_max = opt.actor_weight_max;
        so.critic_subsample_kyoku = opt.critic_subsample_kyoku ? 1 : 0;

        std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(sh.manifest, &so));
        if (!st) {
            throw std::runtime_error(std::string("h3_bc_v71_stream_open: ") + h3_bc_last_error());
        }
        std::size_t cur = 0U;
        H3BcChunkMeta cur_cm{};
        int cur_rc = h3_bc_v71_stream_next(st.get(), &sh.h_chunks[cur]->dst, &cur_cm);
        if (cur_rc < 0) {
            throw std::runtime_error(std::string("h3_bc_v71_stream_next: ") + h3_bc_last_error());
        }
        sh.h2d_pending = {false, false};
        sh.gpu_pending = {false, false};

        while (cur_rc > 0 && cur_cm.decisions > 0U && !rs.hit_limit) {
            const auto ct0 = Clock::now();
            const std::size_t nxt = 1U - cur;
            const bool want_nxt =
                (opt.max_chunks == 0U || (rs.chunks_this_run + 1U) < opt.max_chunks);
            DdpPrefetchOutcome nxt_out{};
            std::jthread pf;
            if (want_nxt) {
                if (sh.async_h2d_ring && sh.h2d_pending[nxt]) {
                    for (const RankState& r : sh.ranks) {
                        cuda_check(cudaSetDevice(r.dev_id), "ddp wait h2d nxt dev");
                        cuda_check(cudaEventSynchronize(r.ev_h2d_done[nxt]->ev), "ddp wait h2d");
                    }
                    sh.h2d_pending[nxt] = false;
                }
                const bool wait_gpu = sh.async_h2d_ring && sh.gpu_pending[nxt];
                pf = std::jthread([&, nxt, wait_gpu] {
                    run_prefetch_all_ranks(
                        st.get(),
                        &sh.h_chunks[nxt]->dst,
                        sh,
                        nxt,
                        wait_gpu,
                        nxt_out
                    );
                });
            }

            const std::size_t n_dec = cur_cm.decisions;
            std::iota(sh.h_perm->data(), sh.h_perm->data() + n_dec, 0U);
            const std::uint64_t pseed = derive_seed(
                opt.seed,
                "bc_v71/perm",
                static_cast<std::uint64_t>(rs.cursor.chunk_idx)
            );
            cli::fast_shuffle_u32(sh.h_perm->data(), n_dec, pseed);

            sh.work.stop = false;
            sh.work.cur_slot = cur;
            sh.work.n_dec = n_dec;
            sh.work.cm = cur_cm;
            sh.work.need_upload_cur = !sh.async_h2d_ring || !sh.h2d_pending[cur];
            build_chunk_step_plan(sh, sh.h_chunks[cur]->dst, n_dec, sh.work.steps);
            sh.chunk_metrics = ChunkMetrics{};
            sh.chunk_trained_decs = 0U;

            sh.bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            rank_execute_chunk(sh, 0U);
            if (sh.has_failed()) {
                return;
            }
            if (sh.async_h2d_ring) {
                sh.gpu_pending[cur] = true;
            }
            if (pf.joinable()) {
                pf.join();
            }
            if (nxt_out.uploaded) {
                sh.h2d_pending[nxt] = true;
            }

            std::uint32_t total_ov = 0U;
            for (const RankState& r : sh.ranks) {
                total_ov += r.h_ov->data()[0];
            }
            sh.chunk_metrics.overflows = total_ov;
            sh.chunk_metrics.games_skipped = cur_cm.games_skipped;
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
            rs.cursor.decisions_seen += static_cast<std::uint64_t>(sh.chunk_trained_decs);
            rs.cursor.next_game_cursor = cur_cm.next_game_cursor;
            rs.cursor.next_decision_offset = cur_cm.next_decision_offset;
            const double ms = cli::elapsed_ms(ct0, Clock::now());
            print_bc_chunk_json(
                rs,
                sh.chunk_metrics,
                sh.ranks[0].optim->step(),
                sh.chunk_trained_decs,
                ms
            );

            if (opt.max_chunks > 0U && rs.chunks_this_run >= opt.max_chunks) {
                rs.hit_limit = true;
            }
            if (nxt_out.cuda_err) {
                throw std::runtime_error("v71 bc ddp async h2d: " + nxt_out.err);
            }
            if (!rs.hit_limit && want_nxt && nxt_out.rc < 0) {
                throw std::runtime_error("h3_bc_v71_stream_next: " + nxt_out.err);
            }
            if (sh.has_val && opt.eval_every_chunks > 0U &&
                (rs.cursor.chunk_idx % opt.eval_every_chunks) == 0U) {
                run_and_record_eval_r0(sh);
            }
            if (opt.save_every_chunks > 0U && (rs.cursor.chunk_idx % opt.save_every_chunks) == 0U) {
                save_ckpt_r0(sh, opt.out_path, true);
            }
            cur = nxt;
            cur_cm = nxt_out.cm;
            cur_rc = nxt_out.rc;
        }
        if (sh.async_h2d_ring) {
            for (const RankState& r : sh.ranks) {
                cuda_check(cudaSetDevice(r.dev_id), "ddp epoch h2d sync dev");
                cuda_check(cudaStreamSynchronize(r.h2d_s), "ddp epoch h2d sync");
            }
        }
        if (!rs.hit_limit) {
            rs.cursor.epoch = ep + 1U;
            rs.cursor.next_game_cursor = 0U;
            rs.cursor.next_decision_offset = 0U;
        }
    }
}

}  // namespace

void run_bc_v71_ddp(
    const V71BcOptions& opt,
    const H3BcManifest* manifest,
    V71PolicyParams& rank0_params,
    V71OptimState& rank0_optim,
    V71PolicyRunner& rank0_runner,
    BcRunState& rs,
    const std::vector<int>& device_ids,
    bool has_val
) {
    if (device_ids.size() < 2U) {
        throw std::invalid_argument("run_bc_v71_ddp requires >= 2 devices");
    }
    const DeviceProfile& prof = query_device_profile();
    const V71ModelConfig& cfg = rank0_params.config();
    const std::size_t world = device_ids.size();

    DdpShared sh{};
    sh.opt = &opt;
    sh.manifest = manifest;
    sh.r0_runner = &rank0_runner;
    sh.rs = &rs;
    sh.dev_prof = &prof;
    sh.devs = device_ids;
    sh.cand_cap = std::max(opt.minibatch * 16, 4096);
    sh.chunk_decs = opt.chunk_decisions;
    sh.act_cap = sh.chunk_decs * 16U;
    sh.has_val = has_val;
    sh.async_h2d_ring = prof.is_g4 && (prof.total_vram_bytes >= (std::size_t{32U} << 30U));
    sh.ranks.resize(world);
    sh.bar = std::make_unique<std::barrier<>>(static_cast<std::ptrdiff_t>(world));

    sh.h_chunks[0] = std::make_unique<V71PinnedChunk>(sh.chunk_decs, sh.act_cap);
    sh.h_chunks[1] = std::make_unique<V71PinnedChunk>(sh.chunk_decs, sh.act_cap);
    sh.h_perm = std::make_unique<PinnedBuffer<std::uint32_t>>(sh.chunk_decs);

    sh.coll.init(device_ids);
    print_ddp_init_json(sh.coll);

    std::vector<std::jthread> workers;
    workers.reserve(world - 1U);
    for (std::size_t r = 1U; r < world; ++r) {
        workers.emplace_back(worker_rank_main, std::ref(sh), r, cfg);
    }

    {
        BarrierDropGuard drop_guard(*sh.bar);
        try {
            sh.ranks[0].init(
                0,
                device_ids[0],
                cfg,
                opt,
                prof,
                sh.async_h2d_ring,
                sh.cand_cap,
                sh.chunk_decs,
                sh.act_cap,
                &rank0_params,
                &rank0_optim
            );
            sh.bar->arrive_and_wait();
            if (!sh.has_failed()) {
                sh.train_streams.resize(world);
                sh.grad_ptrs.resize(world);
                sh.f32_ptrs.resize(world);
                sh.bf16_ptrs.resize(world);
                sh.m_ptrs.resize(world);
                sh.v_ptrs.resize(world);
                for (std::size_t r = 0U; r < world; ++r) {
                    sh.train_streams[r] = sh.ranks[r].train_s;
                    sh.grad_ptrs[r] = sh.ranks[r].optim->grad_base();
                    sh.f32_ptrs[r] = sh.ranks[r].params->f32_base();
                    sh.bf16_ptrs[r] = sh.ranks[r].params->bf16_base();
                    sh.m_ptrs[r] = sh.ranks[r].optim->m_base();
                    sh.v_ptrs[r] = sh.ranks[r].optim->v_base();
                    if (r > 0U) {
                        sh.ranks[r].optim->set_step(rank0_optim.step());
                    }
                }
                broadcast_model_state(sh, 0, true);
                for (std::size_t r = 0U; r < world; ++r) {
                    cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp init bcast dev");
                    cuda_check(cudaStreamSynchronize(sh.ranks[r].train_s), "ddp init bcast sync");
                }
                cuda_check(cudaSetDevice(device_ids[0]), "ddp r0 restore dev");
                sh.bar->arrive_and_wait();
            }
            if (!sh.has_failed()) {
                run_rank0_epochs(sh);
            }
            if (!sh.has_failed()) {
                sh.work.stop = true;
                sh.bar->arrive_and_wait();
                drop_guard.disarm();
            }
        } catch (...) {
            sh.record_exception(std::current_exception());
        }
    }

    workers.clear();
    for (std::size_t r = 0U; r < world; ++r) {
        sh.ranks[r].teardown();
    }
    (void)cudaSetDevice(device_ids[0]);

    if (sh.first_err != nullptr) {
        std::rethrow_exception(sh.first_err);
    }
}

}  // namespace bc_detail

#endif

}  // namespace hydra3::v71
