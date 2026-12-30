#pragma once

#include "rl_internal.cuh"

namespace hydra3::v72::rl {

struct SnrBufGuard {
    float* ga = nullptr;
    double* d4 = nullptr;

    SnrBufGuard() = default;
    SnrBufGuard(const SnrBufGuard&) = delete;
    SnrBufGuard& operator=(const SnrBufGuard&) = delete;

    ~SnrBufGuard() {
        if (ga != nullptr) {
            (void)cudaFree(ga);
        }
        if (d4 != nullptr) {
            (void)cudaFree(d4);
        }
    }
};

struct GradSnrRun {
    explicit GradSnrRun(const V72RlConfig& cfg_in) : cfg(cfg_in) {}

    const V72RlConfig& cfg;
    std::unique_ptr<mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA> fact_guard;
    mahcu::TableSet tables_owner{};
    mahcu::EngineConfig ecfg{};
    int K = 0;
    int B_half = 0;
    int T = 0;
    Sz bu = 0U;
    int cap_cands = 0;
    Sz ccu = 0U;
    U64 seed_a = 0ULL;
    U64 seed_b = 0ULL;
    V72ModelConfig acfg{};
    V72ModelConfig qcfg{};
    bool is_v73 = false;
    int ev_stride = 0;
    Sz ev_s = 0U;
    bool qboost4_active = false;
    V72PayoffVec payoff_vec{};
    bool has_actor_ckpt = false;
    bool is_scratch = false;
    bool need_bc_kl = false;

    std::unique_ptr<mahcu::CudaBatch> batch_a;
    std::unique_ptr<mahcu::CudaBatch> batch_b;
    V72ModelParams actor;
    V72ModelParams actor_bc;
    V72ModelParams actor_ema;
    V72ModelParams privq;
    V72ModelParams privq_ema;
    std::unique_ptr<ScopedCudaStream> stream_guard;
    cudaStream_t stream = nullptr;
    V72ModelWorkspace ws_actor;
    V72ModelWorkspace ws_privq;
    RlRolloutArena rb;
    std::unique_ptr<mahcu::CudaBatch> imag_batch;
    std::vector<std::unique_ptr<V72ModelParams>> league_models;
    std::vector<std::uint8_t> league_slot_model;
    std::unique_ptr<V72ModelWorkspace> ws_league;
    bool has_league = false;
    float* d_grad_a = nullptr;
    double* d_dot4 = nullptr;
    SnrBufGuard snr_guard;
    std::unique_ptr<ScopedStreamSyncGuard> stream_sync_guard;

    U64 ep_a = 1ULL;
    U64 ep_b = 1ULL;
    float eff_gamma = 1.0F;
    float inv_tau = 0.0F;
    float alpha_q_eval = 0.0F;
    float cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    double ema_cstar_num[4] = {0.0, 0.0, 0.0, 0.0};
    double ema_cstar_den[4] = {0.0, 0.0, 0.0, 0.0};
    bool has_cstar_ema[4] = {false, false, false, false};
    float aivat_w_l2 = 0.0F;
    int wave_imag_deal_n = 0;
    int last_imag_deal_n = 0;
    std::vector<int> tc_per_t;
    std::vector<int> ev_per_t;
    U64 rng_tick = 0ULL;
    bool vr2_active = false;
    float init_w_ch20 = 0.0F;

    V72RlSummary execute();

    U64 next_seed(U64 base, U64& ep_ctr);
    void update_cstar_ema();

private:
    void setup();
    void run_half(
        mahcu::CudaBatch& cur_batch,
        mahcu::AivatLaneState* cur_aivat_states,
        U64 base_seed,
        U64& ep_ctr,
        U32 stream_salt,
        bool compute_grad,
        bool accum_cstar,
        bool need_gae,
        bool accum_aivat
    );
    void rollout_half(
        mahcu::CudaBatch& cur_batch,
        mahcu::AivatLaneState* cur_aivat_states,
        U64 base_seed,
        U64& ep_ctr,
        U32 stream_salt
    );
    void sweeps_half();
    void ref_sweep(const V72ModelParams& ref_m, float* dst_lp);
    bool bootstrap_half(mahcu::CudaBatch& cur_batch);
    void finish_half(
        U64 base_seed,
        bool compute_grad,
        bool accum_cstar,
        bool accum_aivat,
        bool used_unif_boot
    );
};

}  // namespace hydra3::v72::rl
