#pragma once

#include "rl_internal.cuh"

namespace hydra3::v72::rl {

struct RlPpoRun {
    RlPpoRun(const V72RlConfig& cfg_in, int start_gen_in) : cfg(cfg_in), start_gen(start_gen_in) {}

    const V72RlConfig& cfg;
    int start_gen = 1;

    mahcu::TableSet tables_owner{};
    mahcu::EngineConfig ecfg{};
    std::unique_ptr<mahcu::CudaBatch> batch;
    V72ModelConfig acfg{};
    V72ModelConfig qcfg{};
    bool use_actor_gpa = false;
    bool is_v73 = false;
    int ev_stride = 0;
    Sz ev_s = 0U;
    bool use_cand_target = false;
    bool use_actor_qpub = false;
    bool use_reading_target = false;
    float eff_actor_rk4_w = 0.0F;
    float eff_actor_hlg_w = 0.0F;
    bool has_explicit_actor_vh = false;
    bool eff_skip_actor_vh = false;
    bool use_actor_vh_priv = false;
    double edm2_gamma0 = 0.0;
    double edm2_gamma1 = 0.0;
    std::string edm2_key0;
    std::string edm2_key1;
    bool qboost4_active = false;
    V72PayoffVec payoff_vec{};
    bool has_actor_ckpt = false;
    bool is_scratch = false;
    bool need_bc_kl = false;
    bool need_bc_anchor_wd = false;
    bool need_actor_bc = false;

    V72ModelParams actor;
    V72ModelParams actor_bc;
    V72ModelParams actor_ema;
    V72ModelParams privq;
    V72ModelParams privq_ema;
    std::unique_ptr<ScopedCudaStream> stream_guard;
    cudaStream_t stream = nullptr;
    U64 reset_epoch = 0ULL;
    DevF32Buf actor_eval_ema;
    DevF32Buf actor_edm2_0;
    DevF32Buf actor_edm2_1;
    DevF32Buf actor_gpa_z;
    DevF32Buf actor_gpa_tmp;

    int B = 0;
    int T = 0;
    int cap_cands = 0;
    bool use_sm120 = false;
    bool use_gh200 = false;
    bool pack2_enabled = false;
    int pack_mult = 1;
    V72ModelWorkspace ws_actor;
    V72ModelWorkspace ws_privq;
    RlAdamState opt_actor;
    RlAdamState opt_privq;
    V72OptState opt_actor_muon;
    V72OptState opt_privq_muon;
    const float* actor_gn_base = nullptr;
    const U32* actor_nf_ptr = nullptr;
    const float* privq_gn_base = nullptr;
    const U32* privq_nf_ptr = nullptr;
    int r_accum = 1;

    RlRolloutArena rb;
    detail::V72CriticReplayRing replay_ring;
    int num_forks = 0;
    std::unique_ptr<mahcu::CudaBatch> fork_batch;
    bool regret_active = false;
    float eff_regret_dr_blend = 0.0F;
    Gh200RlSyncState gh_sync;
    bool gh200_skip_q_tgt_memset = false;
    detail::V72TerminalCriticRing tv_ring;
    std::unique_ptr<mahcu::CudaBatch> imag_batch;
    std::vector<std::unique_ptr<V72ModelParams>> league_models;
    std::vector<std::uint8_t> league_slot_model;
    std::unique_ptr<V72ModelWorkspace> ws_league;
    bool has_league = false;
    std::unique_ptr<ScopedStreamSyncGuard> stream_sync_guard;

    float eff_gamma = 1.0F;
    std::vector<int> tc_per_t;
    std::vector<int> ev_per_t;
    std::ofstream logf;
    V72RlSummary summary{};
    std::chrono::steady_clock::time_point t_start{};
    std::chrono::steady_clock::time_point t_gen0{};
    std::chrono::steady_clock::time_point t_ppo0{};
    std::chrono::steady_clock::time_point t_cr0{};
    int total_rl_gens = 1;
    int actor_opt_step = 0;
    int privq_opt_step = 0;
    U64 base_decisions = 0ULL;
    U64 session_decisions = 0ULL;
    std::string resolved_critic_arch;
    int edm2_step = 0;
    int last_saved_gen = -1;
    int last_edm2_snap_gen = -1;
    U64 hanchans_total = 0ULL;
    U64 kyokus_total = 0ULL;
    U64 rng_tick = 0ULL;
    float bc_transfer_frac = 0.0F;
    float live_alpha_q = 0.0F;
    float cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    double ema_cstar_num[4] = {0.0, 0.0, 0.0, 0.0};
    double ema_cstar_den[4] = {0.0, 0.0, 0.0, 0.0};
    bool has_cstar_ema[4] = {false, false, false, false};
    float cstar_opp = 0.0F;
    double ema_cstar_opp_num = 0.0;
    double ema_cstar_opp_den = 0.0;
    bool has_cstar_opp_ema = false;
    bool vr2_active = false;
    float init_w_ch20 = 0.0F;
    double ema_aivat_gram[kV72Vr2GramDoubles]{};
    bool has_aivat_gram = false;
    float last_aivat_w_l2 = 0.0F;
    int gen_imag_deal_n = 0;
    float ema_fork_slope = 0.0F;
    float ema_fork_sign = 0.5F;
    float ema_strat_fork_sign = 0.5F;
    bool has_fork_stats = false;
    bool has_fork_slope = false;
    bool has_strat_fork_stats = false;
    float ema_regret_slope = 0.0F;
    float ema_regret_sign = 0.5F;
    float ema_regret_strat_sign = 0.5F;
    bool has_regret_stats = false;
    bool has_regret_slope = false;
    bool has_regret_strat_stats = false;
    float gen_regret_pair_mse = 0.0F;
    detail::V72PooledRegretCalib regret_pool;
    detail::V72PooledCalibStats gen_regret_pool{};
    U32 gen_tv_verified = 0U;
    int gen_tv_ring_fill = 0;
    int gen_tv_calib_fill = 0;
    U32 gen_tv_overflow = 0U;
    float gen_tv_q_loss_total = 0.0F;
    float gen_tv_q_mse = 0.0F;
    float gen_tv_q_act_rk4_ce = 0.0F;
    float gen_tv_rk4_ce = 0.0F;
    std::int64_t tv_opt_steps_total = 0;
    detail::V72TvUniformEval gen_tv_unif{};
    std::vector<float> win_gen_ms;
    std::vector<float> win_agn;
    std::vector<float> win_cgn;
    std::vector<float> win_clip;
    int critic_lr_warmup = 0;
    bool gpa_warmup_synced = false;

    int gen = 0;
    bool critic_only = false;
    int rl_gen = 1;
    float cur_actor_lr = 0.0F;
    float actor_lr_ratio = 1.0F;
    float cur_critic_lr = 0.0F;
    float cur_clip_lo = 0.0F;
    float cur_clip_hi = 0.0F;
    float cur_ent_scale = 0.0F;
    float cur_kl_unif = 0.0F;
    float cur_kl_unif_fwd_scale = 1.0F;
    float cur_kl_ema_base = 0.0F;
    float cur_reading_target_w = 0.0F;
    float cur_v73_lr_mult = 1.0F;
    float eff_qpub_w = 0.0F;
    float eff_vh_priv_beta = 0.0F;
    float eff_vh_hlg_beta = 0.0F;
    float cur_ema_beta = 0.0F;
    float target_alpha_q = 0.0F;
    float gae_alpha_q = 0.0F;
    float cur_opp_cv_scale = 0.0F;
    float alpha_q = 0.0F;
    std::vector<int> fork_wave_at_t;
    std::vector<int> wave_base;
    std::vector<int> wave_unif;
    std::vector<int> wave_strat;
    std::vector<bool> step_has_fork;
    bool fork_ran_this_gen = false;
    int gen_fork_unif_valid = 0;
    int gen_fork_strat_valid = 0;
    float gen_valid_forks_per_mdec = 0.0F;
    bool want_bc_fwd = false;
    double fork_ms = 0.0;
    bool gh200_fork_pending = false;
    bool gh200_fork_has_regret = false;
    float eff_kl_bc = 0.0F;
    float eff_kl_ema = 0.0F;
    double rollout_ms = 0.0;
    double ppo_ms = 0.0;
    double critic_ms = 0.0;
    int r_accum_eff = 1;
    bool start_accum = true;
    bool do_opt_step = true;
    int win_start_rl = 1;
    int win_end_rl = 1;
    int cur_accum_denom = 1;
    int base_mb_t = 1;
    int actor_mb_t = 1;
    int critic_mb_t = 1;
    int num_mb_actor = 1;
    int num_mb_critic = 1;
    float act_div = 1.0F;
    float gen_ep0_kl = 0.0F;
    bool gh200_ep0_pending = false;
    float gen_kl_ema = 0.0F;
    float gen_kl_bc = 0.0F;
    float gen_ent = 0.0F;
    float gen_approx_kl = 0.0F;
    float gen_win_legal_rate = 0.0F;
    bool run_sd_gen = false;
    float sd_frac = 0.0F;
    float sd_z_cut = 0.0F;
    int sd_stride = 1;
    U32 sd_gen_states = 0U;
    bool want_log = false;
    bool tv_active_this_gen = false;
    bool skip_ro_critic = false;
    float eff_ro_w = 1.0F;
    int tv_mb_runs_this_gen = 0;
    float tv_rk4_base = 1.0F;
    float tv_scale = 1.0F;
    bool replay_ran_this_gen = false;
    bool gh200_tv_loss_queued = false;

    V72RlSummary execute();
    void setup_models();
    void setup_resources();
    void setup_boot();
    void begin_generation();
    void rollout_generation();
    void post_rollout_stats();
    void run_post_rollout_sweeps();
    void privq_sweep();
    void tv_capture_and_blend();
    void fork_rollout();
    void actor_ref_sweep(const V72ModelParams& ref_model, float* dst_logp_buf, float* pack_tmp_buf);
    void run_bootstrap_and_gae();
    void prepare_actor_phase();
    void run_actor_update();
    void actor_minibatch(int ep, int t0, int t1, const std::vector<int>& actor_perm, float inv_mb);
    void finish_actor_and_cstar();
    void run_critic_update();
    void critic_online_mb(
        int ep,
        int t0,
        int t1,
        const std::vector<int>& critic_perm,
        float inv_mb
    );
    void critic_tv_pass();
    void step_critic_optimizer();
    void critic_replay_passes();
    void post_critic_update();
    void emit_generation_log();
    void finalize_fork_diag(
        const std::uint8_t* h_fv,
        const std::uint8_t* h_fu,
        const float* h_ga,
        const float* h_gb,
        const float* h_ca,
        const float* h_cb,
        const float* h_da,
        const float* h_db
    );
    std::map<std::string, std::string> make_ckpt_meta(
        bool is_privq,
        bool is_ema_ckpt,
        const std::string& ema_kind,
        float edm2_sigma_rel,
        int save_gen
    );
    void save_rl_edm2_step_snaps(int save_gen);
    void save_rl_checkpoints(int save_gen);
    void emit_preempt_flush(int flush_gen);
    U64 next_epoch_seed();
    void reset_gen_gn_max(V72OptState& opt_m, RlAdamState& opt_a);
    void reset_nonfinite_accum(V72OptState& opt_m, RlAdamState& opt_a);
    void pack_pair_offsets(int b_sz, U32 tc0_v, const U32* o0, const U32* o1, U32* o_out);
    void pack_pair_cands(
        U32 tc0_v,
        U32 tc1_v,
        const std::int8_t* d0,
        const std::int8_t* d1,
        std::int8_t* dout,
        const float* old0,
        const float* old1,
        float* old_out,
        const float* ema0,
        const float* ema1,
        float* ema_out,
        const float* bc0,
        const float* bc1,
        float* bc_out,
        const float* qp0,
        const float* qp1,
        float* qp_out
    );
    void unpack_pair_f32(U32 tc0_v, U32 tc1_v, const float* src, float* d0, float* d1);
    std::vector<int> build_tick_perm(int mb_t, int num_mb, int salt, bool allow_pack2_units);
};

}  // namespace hydra3::v72::rl
