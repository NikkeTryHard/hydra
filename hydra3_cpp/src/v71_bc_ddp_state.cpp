#include "v71_bc_ddp_state.hpp"

#include <cuda_runtime.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "v71_bc_crit_bucket.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

namespace {

void spin_barrier_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

void store_crit_compact_slice(
    const std::array<std::uint16_t, static_cast<std::size_t>(kMaxCritBucketH100)>& tmp_idx,
    int crit_active,
    int crit_lim,
    std::uint16_t* crit_buf,
    std::size_t crit_buf_cap,
    std::size_t& crit_cursor,
    MicroSlice& sl
) noexcept {
    const int cap =
        (crit_buf != nullptr) ? select_crit_bucket_h100(crit_active, sl.batch, crit_lim) : 0;
    if (cap <= 0 || (crit_cursor + static_cast<std::size_t>(cap)) > crit_buf_cap) {
        sl.crit_idx_off = 0U;
        sl.crit_active_count = 0;
        sl.crit_batch_cap = 0;
        return;
    }
    std::uint16_t* const out_idx = crit_buf + crit_cursor;
    if (crit_active > 0) {
        std::memcpy(
            out_idx,
            tmp_idx.data(),
            static_cast<std::size_t>(crit_active) * sizeof(std::uint16_t)
        );
    }
    for (int j = crit_active; j < cap; ++j) {
        out_idx[static_cast<std::size_t>(j)] = 0xFFFFU;
    }
    sl.crit_idx_off = crit_cursor;
    sl.crit_active_count = crit_active;
    sl.crit_batch_cap = cap;
    crit_cursor += static_cast<std::size_t>(cap);
}

}  // namespace

void SpinBarrier::arrive_and_wait() noexcept {
    const std::uint32_t my_phase = phase_.load(std::memory_order_relaxed);
    bool last = false;
    std::uint64_t cur = count_state_.load(std::memory_order_acquire);
    for (;;) {
        const auto exp = static_cast<std::uint32_t>(cur >> 32U);
        const auto rem = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
        const std::uint32_t next_rem = (rem > 1U) ? (rem - 1U) : exp;
        const std::uint64_t next =
            (static_cast<std::uint64_t>(exp) << 32U) | static_cast<std::uint64_t>(next_rem);
        if (count_state_.compare_exchange_weak(
                cur,
                next,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            )) {
            last = (rem <= 1U);
            break;
        }
    }
    if (last) {
        phase_.store(my_phase + 1U, std::memory_order_release);
        phase_.notify_all();
        return;
    }
    constexpr int kSpinIters = 64000;
    for (int i = 0; i < kSpinIters; ++i) {
        if (phase_.load(std::memory_order_acquire) != my_phase) {
            return;
        }
        spin_barrier_relax();
    }
    while (phase_.load(std::memory_order_acquire) == my_phase) {
        phase_.wait(my_phase, std::memory_order_acquire);
    }
}

void SpinBarrier::arrive_and_drop() noexcept {
    const std::uint32_t my_phase = phase_.load(std::memory_order_relaxed);
    bool last = false;
    std::uint64_t cur = count_state_.load(std::memory_order_acquire);
    for (;;) {
        const auto exp = static_cast<std::uint32_t>(cur >> 32U);
        const auto rem = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
        const std::uint32_t next_exp = (exp > 0U) ? (exp - 1U) : 0U;
        const std::uint32_t next_rem = (rem > 1U) ? (rem - 1U) : next_exp;
        const std::uint64_t next =
            (static_cast<std::uint64_t>(next_exp) << 32U) | static_cast<std::uint64_t>(next_rem);
        if (count_state_.compare_exchange_weak(
                cur,
                next,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            )) {
            last = (rem == 1U);
            break;
        }
    }
    if (last) {
        phase_.store(my_phase + 1U, std::memory_order_release);
        phase_.notify_all();
    }
}

void RankState::init(
    const DdpShared& sh,
    int rank_in,
    const V71ModelConfig& cfg,
    V71PolicyParams* r0_params,
    V71OptimState* r0_optim
) {
    const V71BcOptions& opt = *sh.opt;
    const DeviceProfile& prof = *sh.dev_prof;
    const int cand_cap = sh.cand_cap;
    const std::size_t rank_chunk_decs = sh.rank_chunk_decs;
    const std::size_t act_cap = sh.act_cap;
    rank = rank_in;
    dev_id = sh.devs[static_cast<std::size_t>(rank_in)];
    async_h2d_ring = sh.async_h2d_ring;
    sharded_h2d = sh.sharded_h2d;
    cuda_check(cudaSetDevice(dev_id), "v71 bc ddp set device");

    int lp = 0;
    int gp = 0;
    cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "v71 bc ddp pri");
    train_st.create(main_train_stream_priority(lp, gp));
    train_s = train_st.s;
    nccl_st.create(gp);
    nccl_s = nccl_st.s;
    if (async_h2d_ring) {
        h2d_st.create(lp);
        h2d_s = h2d_st.s;
    } else {
        h2d_s = train_s;
    }

    if (rank == 0) {
        params = r0_params;
        optim = r0_optim;
        owns_params = false;
    } else {
        owned_params = std::make_unique<V71PolicyParams>(cfg, opt.precision);
        owned_optim = std::make_unique<V71OptimState>(*owned_params);
        params = owned_params.get();
        optim = owned_optim.get();
        owns_params = true;
    }

    tws = std::make_unique<V71TrainWorkspace>(cfg, opt.minibatch, cand_cap, opt.precision);
    trainer = std::make_unique<V71PolicyTrainer>(prof.cublas_ws_bytes, true);
    if (prof.is_h100 && opt.precision == PrecisionMode::Bf16Sr) {
        graph_h100 = std::make_unique<V71BcGraphRunnerH100>();
    } else if (prof.is_g4 && opt.precision == PrecisionMode::Bf16Sr) {
        graph_g4 = std::make_unique<V71BcGraphRunnerG4>();
    }

    crit_compact_enabled = prof.is_h100 && (graph_h100 != nullptr) && opt.critic_subsample_kyoku &&
        !cfg.is_priv_critic && (tws->crit_compact_cap > 0) && (rank_chunk_decs > 0U);
    if (crit_compact_enabled) {
        const auto cap_u = static_cast<std::size_t>(tws->crit_compact_cap);
        ArenaPlanner cp;
        const std::size_t o_cur = cp.reserve<std::uint16_t>(cap_u, 64U);
        const std::size_t o_c0 = cp.reserve<std::uint16_t>(rank_chunk_decs, 64U);
        const std::size_t o_c1 =
            async_h2d_ring ? cp.reserve<std::uint16_t>(rank_chunk_decs, 64U) : 0U;
        crit_idx_arena.allocate(cp.total_bytes(256U));
        crit_idx_arena.zero_async(train_s);
        d_crit_idx = crit_idx_arena.at<std::uint16_t>(o_cur);
        d_chunk_crit_idx[0] = crit_idx_arena.at<std::uint16_t>(o_c0);
        d_chunk_crit_idx[1] =
            async_h2d_ring ? crit_idx_arena.at<std::uint16_t>(o_c1) : d_chunk_crit_idx[0];
        crit_idx_used = {0U, 0U};
        h_crit_idx[0] = std::make_unique<cli::PinnedBuffer<std::uint16_t>>(rank_chunk_decs);
        h_crit_idx[1] = std::make_unique<cli::PinnedBuffer<std::uint16_t>>(rank_chunk_decs);
    }

    mb.init(cfg, rank_chunk_decs, opt.minibatch, cand_cap, train_s);
    if (sharded_h2d && rank_chunk_decs > 0U) {
        std::vector<std::uint32_t> id_perm(rank_chunk_decs);
        std::ranges::iota(id_perm, 0U);
        cp_async(
            mb.perm,
            id_perm.data(),
            rank_chunk_decs * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            train_s
        );
        cuda_check(cudaStreamSynchronize(train_s), "v71 bc ddp init id perm sync");
        h_rank_chunks[0] = std::make_unique<V71PinnedChunk>(rank_chunk_decs, act_cap);
        h_rank_chunks[1] = std::make_unique<V71PinnedChunk>(rank_chunk_decs, act_cap);
    }

    g_chunks[0].init(rank_chunk_decs, act_cap, mb.has_belief);
    if (async_h2d_ring) {
        g_chunks[1].init(rank_chunk_decs, act_cap, mb.has_belief);
    }
    const auto lring_elems = static_cast<std::size_t>(opt.grad_accum) * 10U;
    for (std::size_t slot = 0U; slot < 2U; ++slot) {
        ev_h2d_done[slot] = std::make_unique<CudaEventGuard>();
        ev_chunk_done[slot] = std::make_unique<CudaEventGuard>();
        ev_ar_done[slot] = std::make_unique<CudaEventGuard>();
        ev_step_done[slot] = std::make_unique<CudaEventGuard>();
        for (std::size_t k = 0U; k < kMaxDdpSplitStages; ++k) {
            ev_stage[slot][k] = std::make_unique<CudaEventGuard>();
        }
        h_lring[slot] = std::make_unique<cli::PinnedBuffer<float>>(lring_elems);
        h_gn_sq[slot] = std::make_unique<cli::PinnedBuffer<float>>(1U);
        h_nf[slot] = std::make_unique<cli::PinnedBuffer<std::uint32_t>>(1U);
        h_ov[slot] = std::make_unique<cli::PinnedBuffer<std::uint32_t>>(1U);
    }
    pipe = RankPipeState{};
    cuda_check(cudaStreamSynchronize(train_s), "v71 bc ddp rank init sync");
}

void RankState::teardown() noexcept {
    (void)cudaSetDevice(dev_id);
    if (train_s != nullptr) {
        (void)cudaStreamSynchronize(train_s);
    }
    if (nccl_s != nullptr) {
        (void)cudaStreamSynchronize(nccl_s);
    }
    if (h2d_s != nullptr && h2d_s != train_s) {
        (void)cudaStreamSynchronize(h2d_s);
    }
    graph_h100.reset();
    graph_g4.reset();
    eval_runner.reset();
    trainer.reset();
    tws.reset();
    for (std::size_t slot = 0U; slot < 2U; ++slot) {
        ev_h2d_done[slot].reset();
        ev_chunk_done[slot].reset();
        ev_ar_done[slot].reset();
        ev_step_done[slot].reset();
        for (std::size_t k = 0U; k < kMaxDdpSplitStages; ++k) {
            ev_stage[slot][k].reset();
        }
        h_lring[slot].reset();
        h_gn_sq[slot].reset();
        h_nf[slot].reset();
        h_ov[slot].reset();
        h_rank_chunks[slot].reset();
        h_crit_idx[slot].reset();
    }
    crit_idx_arena = GpuArena{};
    d_crit_idx = nullptr;
    d_chunk_crit_idx = {nullptr, nullptr};
    crit_idx_used = {0U, 0U};
    crit_compact_enabled = false;
    pipe = RankPipeState{};
    g_chunks[0] = GpuChunkSlot{};
    g_chunks[1] = GpuChunkSlot{};
    mb = MbGpuBufs{};
    owned_optim.reset();
    owned_params.reset();
    params = nullptr;
    optim = nullptr;
    train_s = nullptr;
    h2d_s = nullptr;
    nccl_s = nullptr;
}

void DdpShared::record_exception(std::exception_ptr ep) noexcept {
    const std::scoped_lock lock(err_mu);
    if (first_err == nullptr) {
        first_err = std::move(ep);
    }
    failed.store(true, std::memory_order_release);
}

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

void init_ddp_shared_streams_and_bcast(DdpShared& sh, std::uint32_t rank0_step) {
    const std::size_t world = sh.ranks.size();
    sh.train_streams.resize(world);
    sh.nccl_streams.resize(world);
    sh.grad_ptrs.resize(world);
    sh.f32_ptrs.resize(world);
    sh.m_ptrs.resize(world);
    sh.v_ptrs.resize(world);
    for (std::size_t r = 0U; r < world; ++r) {
        sh.train_streams[r] = sh.ranks[r].train_s;
        sh.nccl_streams[r] = sh.ranks[r].nccl_s;
        sh.grad_ptrs[r] = sh.ranks[r].optim->grad_base();
        sh.f32_ptrs[r] = sh.ranks[r].params->f32_base();
        sh.m_ptrs[r] = sh.ranks[r].optim->m_base();
        sh.v_ptrs[r] = sh.ranks[r].optim->v_base();
        if (r > 0U) {
            sh.ranks[r].optim->set_step(rank0_step);
        }
        cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp init aux dev");
        sh.ranks[r].trainer->ensure_aux_ready();
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ddp r0 restore dev before bcast");
    broadcast_model_state(sh, 0, true);
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp init bcast dev");
        cuda_check(cudaStreamSynchronize(sh.ranks[r].train_s), "ddp init bcast sync");
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ddp r0 restore dev");
}

void broadcast_model_state(DdpShared& sh, int root, bool include_moments) {
    const std::size_t numel = sh.ranks[0].params->total_numel();
    sh.coll.broadcast_bytes(sh.f32_ptrs, numel * sizeof(float), root, sh.train_streams);
    if (include_moments) {
        sh.coll.broadcast_bytes(sh.m_ptrs, numel * sizeof(float), root, sh.train_streams);
        sh.coll.broadcast_bytes(sh.v_ptrs, numel * sizeof(float), root, sh.train_streams);
    }
    // Derive BF16 shadow weights locally from synced FP32 (~40 us HBM vs 1.27 ms PCIe bcast).
    if (sh.ranks[0].params->bf16_base() != nullptr) {
        for (const RankState& r : sh.ranks) {
            cuda_check(cudaSetDevice(r.dev_id), "ddp bcast sync bf16 set dev");
            r.params->sync_bf16_from_f32(false, 0ULL, 0U, r.train_s);
        }
        cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp bcast sync bf16 restore dev");
    }
}

void enqueue_overlapped_allreduce_all_ranks(DdpShared& sh, std::size_t slot, bool use_split) {
    const std::size_t world = sh.ranks.size();
    if (!use_split) {
        sh.coll
            .allreduce_sum_f32(sh.grad_ptrs, sh.ranks[0].params->total_numel(), sh.train_streams);
        cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev after ar");
        return;
    }

    const V71DdpStagePlan& plan = sh.stage_plan;
    for (int k = 0; k < plan.num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        for (std::size_t r = 0U; r < world; ++r) {
            cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp split ar wait dev");
            cuda_check(
                cudaStreamWaitEvent(sh.nccl_streams[r], sh.ranks[r].ev_stage[slot][ku]->ev, 0U),
                "ddp split ar wait stage"
            );
        }
        const int n_sp = plan.bucket_spans[ku];
        std::array<V71DdpBucketSpec, 2U> specs{};
        for (int j = 0; j < n_sp; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const V71DdpBucketSpan& bs = plan.buckets[ku][ju];
            specs[ju] = V71DdpBucketSpec{bs.off_elems, bs.numel};
        }
        sh.coll.allreduce_bucket_sum_f32(
            sh.grad_ptrs,
            std::span<const V71DdpBucketSpec>(specs.data(), static_cast<std::size_t>(n_sp)),
            sh.nccl_streams
        );
    }
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp split ar rec dev");
        cuda_check(
            cudaEventRecord(sh.ranks[r].ev_ar_done[slot]->ev, sh.nccl_streams[r]),
            "ddp split ar rec done"
        );
    }
    cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev after split ar");
}

void reset_rank_after_nonfinite(RankState& me, std::uint32_t rollback_step) {
    me.optim->set_step(rollback_step);
    me.optim->zero_grad(me.train_s);
    if (me.graph_h100 != nullptr) {
        me.graph_h100->reset_scorer_zeroed();
    } else if (me.graph_g4 != nullptr) {
        me.graph_g4->reset_scorer_zeroed();
    }
}

void fill_rank_crit_idx_unsharded(DdpShared& sh, std::size_t r_idx, std::size_t slot) noexcept {
    RankState& r = sh.ranks[r_idx];
    if (!r.crit_compact_enabled || r.h_crit_idx[slot] == nullptr) {
        r.crit_idx_used[slot] = 0U;
        return;
    }
    const H3BcV71ChunkDst& src = sh.h_chunks[slot]->dst;
    const std::uint32_t* const perm = sh.h_perm[slot]->data();
    std::vector<DdpStepPlan>& steps = sh.prep[slot].steps;
    const int crit_lim = r.tws->crit_compact_cap;
    std::uint16_t* const crit_buf = r.h_crit_idx[slot]->data();
    const std::size_t crit_buf_cap = r.h_crit_idx[slot]->size();
    std::size_t crit_cursor = 0U;
    std::array<std::uint16_t, static_cast<std::size_t>(kMaxCritBucketH100)> tmp_idx{};

    for (DdpStepPlan& sp : steps) {
        for (MicroSlice& sl : sp.per_rank[r_idx]) {
            int crit_active = 0;
            for (int i = 0; i < sl.batch; ++i) {
                const auto sd =
                    static_cast<std::size_t>(perm[sl.pos + static_cast<std::size_t>(i)]);
                if (src.soft_target4_f32[sd * 4U] >= 0.0F) {
                    if (crit_active < kMaxCritBucketH100) {
                        tmp_idx[static_cast<std::size_t>(crit_active)] =
                            static_cast<std::uint16_t>(i);
                    }
                    ++crit_active;
                }
            }
            store_crit_compact_slice(
                tmp_idx,
                crit_active,
                crit_lim,
                crit_buf,
                crit_buf_cap,
                crit_cursor,
                sl
            );
        }
    }
    r.crit_idx_used[slot] = crit_cursor;
}

void pack_rank_chunk_slice(
    DdpShared& sh,
    std::size_t r_idx,
    std::size_t slot,
    const H3BcChunkMeta& cm
) {
    RankState& r = sh.ranks[r_idx];
    const H3BcV71ChunkDst& src = sh.h_chunks[slot]->dst;
    const std::uint32_t* const perm = sh.h_perm[slot]->data();
    std::vector<DdpStepPlan>& steps = sh.prep[slot].steps;
    H3BcV71ChunkDst& dst = r.h_rank_chunks[slot]->dst;
    const bool has_belief = r.mb.has_belief;
    const bool do_crit = r.crit_compact_enabled && (r.h_crit_idx[slot] != nullptr);
    const int crit_lim = do_crit ? r.tws->crit_compact_cap : 0;
    std::uint16_t* const crit_buf = do_crit ? r.h_crit_idx[slot]->data() : nullptr;
    const std::size_t crit_buf_cap = do_crit ? r.h_crit_idx[slot]->size() : 0U;
    std::size_t crit_cursor = 0U;
    std::array<std::uint16_t, static_cast<std::size_t>(kMaxCritBucketH100)> tmp_idx{};

    const std::size_t max_decs = dst.legal_cap;
    const std::size_t max_acts = dst.actions_cap_i8 / static_cast<std::size_t>(kActionWidth);
    std::size_t dst_d = 0U;
    std::size_t dst_act = 0U;

    for (DdpStepPlan& sp : steps) {
        for (MicroSlice& sl : sp.per_rank[r_idx]) {
            const std::size_t new_pos = dst_d;
            int crit_active = 0;
            for (int i = 0; i < sl.batch; ++i) {
                const auto sd =
                    static_cast<std::size_t>(perm[sl.pos + static_cast<std::size_t>(i)]);
                const auto lc = static_cast<std::size_t>(src.legal_u8[sd]);
                if (dst_d >= max_decs || (dst_act + lc) > max_acts) {
                    throw std::runtime_error("v71 bc ddp sharded H2D slice capacity exceeded");
                }
                if (do_crit && src.soft_target4_f32[sd * 4U] >= 0.0F) {
                    if (crit_active < kMaxCritBucketH100) {
                        tmp_idx[static_cast<std::size_t>(crit_active)] =
                            static_cast<std::uint16_t>(i);
                    }
                    ++crit_active;
                }
                std::memcpy(
                    dst.tokens_bf16 + dst_d * kTokElemsV71,
                    src.tokens_bf16 + sd * kTokElemsV71,
                    kTokElemsV71 * sizeof(std::uint16_t)
                );
                dst.offsets_u32[dst_d] = static_cast<std::uint32_t>(dst_act);
                if (lc > 0U) {
                    const auto src_off = static_cast<std::size_t>(src.offsets_u32[sd]);
                    std::memcpy(
                        dst.actions_i8 + dst_act * static_cast<std::size_t>(kActionWidth),
                        src.actions_i8 + src_off * static_cast<std::size_t>(kActionWidth),
                        lc * static_cast<std::size_t>(kActionWidth)
                    );
                    dst_act += lc;
                }
                dst.legal_u8[dst_d] = src.legal_u8[sd];
                dst.chosen_u8[dst_d] = src.chosen_u8[sd];
                std::memcpy(
                    dst.soft_target4_f32 + dst_d * 4U,
                    src.soft_target4_f32 + sd * 4U,
                    4U * sizeof(float)
                );
                dst.final_rank_u8[dst_d] = src.final_rank_u8[sd];
                dst.actor_weight_f32[dst_d] = src.actor_weight_f32[sd];
                dst.forced_u8[dst_d] = src.forced_u8[sd];
                if (has_belief) {
                    std::memcpy(
                        dst.b1_owner_u8 + dst_d * static_cast<std::size_t>(kTileFaces),
                        src.b1_owner_u8 + sd * static_cast<std::size_t>(kTileFaces),
                        static_cast<std::size_t>(kTileFaces)
                    );
                    std::memcpy(dst.b2a_tenpai_u8 + dst_d * 3U, src.b2a_tenpai_u8 + sd * 3U, 3U);
                    std::memcpy(
                        dst.b2b_waits_u64 + dst_d * 3U,
                        src.b2b_waits_u64 + sd * 3U,
                        3U * sizeof(std::uint64_t)
                    );
                    dst.b3_delta_f32[dst_d] = src.b3_delta_f32[sd];
                    dst.b3_outcome_u8[dst_d] = src.b3_outcome_u8[sd];
                }
                ++dst_d;
            }
            sl.pos = new_pos;
            store_crit_compact_slice(
                tmp_idx,
                crit_active,
                crit_lim,
                crit_buf,
                crit_buf_cap,
                crit_cursor,
                sl
            );
        }
    }

    H3BcChunkMeta rcm = cm;
    rcm.decisions = dst_d;
    rcm.action_rows = dst_act;
    r.rank_cm[slot] = rcm;
    r.crit_idx_used[slot] = crit_cursor;
}

}  // namespace hydra3::v71::bc_detail

#endif
