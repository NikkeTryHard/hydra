#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

struct MicroSlice {
    std::size_t pos = 0U;
    int batch = 0;
    int total_cands = 0;
};

struct DdpStepPlan {
    std::vector<std::vector<MicroSlice>> per_rank;
    int total_mbs = 0;
    std::size_t step_decs = 0U;
};

struct RankState {
    int rank = 0;
    int dev_id = 0;
    bool owns_params = false;
    bool async_h2d_ring = false;

    V71PolicyParams* params = nullptr;
    V71OptimState* optim = nullptr;
    std::unique_ptr<V71PolicyParams> owned_params;
    std::unique_ptr<V71OptimState> owned_optim;

    CudaStreamGuard train_st;
    CudaStreamGuard h2d_st;
    cudaStream_t train_s = nullptr;
    cudaStream_t h2d_s = nullptr;

    std::unique_ptr<V71TrainWorkspace> tws;
    std::unique_ptr<V71PolicyTrainer> trainer;
    std::unique_ptr<V71BcGraphRunnerG4> graph_g4;
    MbGpuBufs mb;
    std::array<GpuChunkSlot, 2> g_chunks{};
    std::array<std::unique_ptr<CudaEventGuard>, 2> ev_h2d_done{};
    std::array<std::unique_ptr<CudaEventGuard>, 2> ev_chunk_done{};

    std::unique_ptr<cli::PinnedBuffer<float>> h_lring;
    std::unique_ptr<cli::PinnedBuffer<float>> h_gn_sq;
    std::unique_ptr<cli::PinnedBuffer<std::uint32_t>> h_nf;
    std::unique_ptr<cli::PinnedBuffer<std::uint32_t>> h_ov;

    void init(
        int rank_in,
        int dev_in,
        const V71ModelConfig& cfg,
        const V71BcOptions& opt,
        const DeviceProfile& prof,
        bool async_ring,
        int cand_cap,
        std::size_t chunk_decs,
        std::size_t act_cap,
        V71PolicyParams* r0_params,
        V71OptimState* r0_optim
    ) {
        rank = rank_in;
        dev_id = dev_in;
        async_h2d_ring = async_ring;
        cuda_check(cudaSetDevice(dev_id), "v71 bc ddp set device");

        int lp = 0;
        int gp = 0;
        cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "v71 bc ddp pri");
        train_st.create(main_train_stream_priority(lp, gp));
        train_s = train_st.s;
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
        if (prof.is_g4 && opt.precision == PrecisionMode::Bf16Sr) {
            graph_g4 = std::make_unique<V71BcGraphRunnerG4>();
        }
        mb.init(cfg, chunk_decs, opt.minibatch, cand_cap, train_s);
        g_chunks[0].init(chunk_decs, act_cap, mb.has_belief);
        if (async_h2d_ring) {
            g_chunks[1].init(chunk_decs, act_cap, mb.has_belief);
        }
        ev_h2d_done[0] = std::make_unique<CudaEventGuard>();
        ev_h2d_done[1] = std::make_unique<CudaEventGuard>();
        ev_chunk_done[0] = std::make_unique<CudaEventGuard>();
        ev_chunk_done[1] = std::make_unique<CudaEventGuard>();

        h_lring = std::make_unique<cli::PinnedBuffer<float>>(
            static_cast<std::size_t>(opt.grad_accum) * 10U
        );
        h_gn_sq = std::make_unique<cli::PinnedBuffer<float>>(1U);
        h_nf = std::make_unique<cli::PinnedBuffer<std::uint32_t>>(1U);
        h_ov = std::make_unique<cli::PinnedBuffer<std::uint32_t>>(1U);
        cuda_check(cudaStreamSynchronize(train_s), "v71 bc ddp rank init sync");
    }

    void teardown() noexcept {
        (void)cudaSetDevice(dev_id);
        if (train_s != nullptr) {
            (void)cudaStreamSynchronize(train_s);
        }
        if (h2d_s != nullptr && h2d_s != train_s) {
            (void)cudaStreamSynchronize(h2d_s);
        }
        graph_g4.reset();
        trainer.reset();
        tws.reset();
        ev_h2d_done[0].reset();
        ev_h2d_done[1].reset();
        ev_chunk_done[0].reset();
        ev_chunk_done[1].reset();
        g_chunks[0] = GpuChunkSlot{};
        g_chunks[1] = GpuChunkSlot{};
        mb = MbGpuBufs{};
        h_lring.reset();
        h_gn_sq.reset();
        h_nf.reset();
        h_ov.reset();
        owned_optim.reset();
        owned_params.reset();
        params = nullptr;
        optim = nullptr;
        train_s = nullptr;
        h2d_s = nullptr;
    }
};

struct BarrierDropGuard {
    std::barrier<>* bar = nullptr;
    bool armed = true;

    explicit BarrierDropGuard(std::barrier<>& b) noexcept : bar(&b) {}

    ~BarrierDropGuard() noexcept {
        if (armed && bar != nullptr) {
            bar->arrive_and_drop();
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    BarrierDropGuard(const BarrierDropGuard&) = delete;
    BarrierDropGuard& operator=(const BarrierDropGuard&) = delete;
};

struct DdpPrefetchOutcome {
    H3BcChunkMeta cm{};
    int rc = 0;
    bool uploaded = false;
    bool cuda_err = false;
    std::string err;
};

struct DdpChunkWork {
    bool stop = false;
    bool need_upload_cur = false;
    std::size_t cur_slot = 0U;
    std::size_t n_dec = 0U;
    H3BcChunkMeta cm{};
    std::vector<DdpStepPlan> steps;
};

struct DdpStepDecision {
    bool any_nf = false;
    bool stop_chunk = false;
};

struct DdpShared {
    const V71BcOptions* opt = nullptr;
    const H3BcManifest* manifest = nullptr;
    V71PolicyRunner* r0_runner = nullptr;
    BcRunState* rs = nullptr;
    const DeviceProfile* dev_prof = nullptr;
    std::vector<int> devs;
    int cand_cap = 4096;
    std::size_t chunk_decs = 0U;
    std::size_t act_cap = 0U;
    bool has_val = false;
    bool async_h2d_ring = false;

    V71DdpCollective coll;
    std::deque<RankState> ranks;
    std::vector<cudaStream_t> train_streams;
    std::vector<float*> grad_ptrs;
    std::vector<void*> f32_ptrs;
    std::vector<void*> bf16_ptrs;
    std::vector<void*> m_ptrs;
    std::vector<void*> v_ptrs;

    std::array<std::unique_ptr<V71PinnedChunk>, 2> h_chunks{};
    std::unique_ptr<cli::PinnedBuffer<std::uint32_t>> h_perm;
    std::array<bool, 2> h2d_pending{false, false};
    std::array<bool, 2> gpu_pending{false, false};

    DdpChunkWork work{};
    DdpStepDecision step_dec{};
    ChunkMetrics chunk_metrics{};
    std::size_t chunk_trained_decs = 0U;

    std::unique_ptr<std::barrier<>> bar;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;

    void record_exception(std::exception_ptr ep) noexcept {
        std::lock_guard<std::mutex> lock(err_mu);
        if (first_err == nullptr) {
            first_err = ep;
        }
        failed.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool has_failed() const noexcept {
        return failed.load(std::memory_order_acquire);
    }
};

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

}  // namespace hydra3::v71::bc_detail

#endif
