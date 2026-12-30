#pragma once

#include <chrono>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "v72_bc_detail.cuh"
#include "v72_bc_host_pool.cuh"
#include "v72_bc_prefetch.cuh"
#include "v72_bc_rank_ctx.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

struct BcTrainerContext {
    const V72BcConfig& cfg;

    mahcu::TableSet tables_owner{};
    ResolvedCorpusArgs cargs{};
    H3BcManifestSummary msum{};
    ManifestGuard manifest;
    int W = 0;
    std::vector<int> devs;
    bool use_ddp = false;
    hydra3::v71::V71DdpCollective ddp;
    V72ModelConfig acfg{};
    V72ModelConfig qcfg{};
    std::string a_arch_name;
    std::string q_arch_name;
    std::vector<std::unique_ptr<BcRankCtx>> ranks;
    Sz a_numel = 0U;
    Sz q_numel = 0U;
    std::vector<void*> a_wbufs;
    std::vector<float*> a_gbufs;
    std::vector<void*> q_wbufs;
    std::vector<float*> q_gbufs;
    std::vector<cudaStream_t> streams;
    mahcu::State dummy_state{};
    int B = 0;
    int ga = 0;
    Sz global_mb = 0U;
    float inv_ga_w = 0.0F;
    V72PayoffVec payoff{};
    int hw_cpus = 0;
    int host_pool_threads = 0;
    std::unique_ptr<BcHostPool> host_pool;
    int n_epochs = 0;
    U64 est_epoch_decs = 0ULL;
    U64 est_total_steps = 0ULL;
    U64 sched_total_steps = 0ULL;
    Sz eff_chunk_dec = 0U;
    Sz eff_reservoir = 0U;
    std::ofstream logf;
    V72BcSummary summary{};
    bool has_val = false;
    bool has_best_q = false;
    std::chrono::steady_clock::time_point t_start{};
    U64 step = 0ULL;
    U64 prev_cum_mm = 0ULL;
    U64 decs_since_log = 0ULL;
    bool stop_requested = false;
    std::vector<H3BcV72RawDecision> mb_raw;
    std::vector<int> primed_r_cnt;
    std::vector<int> tc_r;
    std::vector<int> evlen_r;
    float cur_a_lr = 0.0F;
    float cur_q_lr = 0.0F;

    explicit BcTrainerContext(const V72BcConfig& c);

    void zero_rank_grads();
    void sync_slot_meta(int cur_slot);
    void run_rank_microbatch_step(int cur_slot);
    void optimizer_step();
    void log_and_maybe_validate(int ep, int actual_mbs, bool want_log, bool want_val);
    V72BcSummary finalize();
};

#endif

}  // namespace hydra3::v72
