#pragma once

#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

struct DdpStage2aRunner {
    DdpStage2aRunner(const V72RlConfig& c, bool same) : cfg(c), test_same_gpu(same) {}

    const V72RlConfig& cfg;
    bool test_same_gpu = false;

    int W = 0;
    int r_accum = 0;
    int start_gen = 0;
    std::unique_ptr<ScopedDdpSigusr1Guard> sigusr1_guard;
    mahcu::TableSet tables_owner;
    std::string tbl_err;
    V72ModelConfig acfg;
    V72ModelConfig qcfg;
    bool use_actor_gpa = false;
    bool is_v73 = false;
    int ev_stride = 0;
    Sz ev_s = 0;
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
    V72PayoffVec payoff_vec;
    bool has_actor_ckpt = false;
    bool is_scratch = false;
    bool need_bc_kl = false;
    bool need_bc_anchor_wd = false;
    bool need_actor_bc = false;
    std::vector<int> devs;
    hydra3::v71::V71DdpCollective ddp;
    int B = 0;
    int T = 0;
    Sz b = 0;
    Sz t_sz = 0;
    U32 cap_cands = 0U;
    Sz cc = 0;
    int max_forks = 0;
    int num_forks = 0;
    std::vector<std::unique_ptr<RlRank>> ranks;
    bool all_gh200 = false;
    bool all_pack2 = false;
    bool gh200_skip_q_tgt_memset = false;
    Sz a_numel = 0;
    Sz q_numel = 0;
    std::vector<void*> a_wbufs;
    std::vector<void*> q_wbufs;
    std::vector<void*> a_emabufs;
    std::vector<void*> q_emabufs;
    std::vector<float*> a_gbufs;
    std::vector<float*> q_gbufs;
    std::vector<cudaStream_t> streams;
    bool has_actor_ema_ckpt = false;
    bool has_privq_ema_ckpt = false;
    float eff_gamma = 0.0F;
    std::ofstream logf;
    bool has_league = false;
    V72RlSummary summary;
    std::chrono::steady_clock::time_point t_start;
    int base_mb_t = 0;
    int total_rl_gens = 0;
    float inv_w = 0.0F;
    int a_step = 0;
    int q_step = 0;
    U64 base_decisions = 0ULL;
    U64 session_decisions = 0ULL;
    std::string resolved_critic_arch;
    int edm2_step = 0;
    int last_saved_gen = -1;
    int last_edm2_snap_gen = -1;
    U64 hc_total = 0ULL;
    U64 ky_total = 0ULL;
    float bc_transfer_frac = 0.0F;
    float live_alpha_q = 0.0F;
    bool regret_active = false;
    float eff_regret_dr_blend = 0.0F;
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
    int critic_lr_warmup = 0;
    bool gpa_warmup_synced = false;

    std::chrono::steady_clock::time_point t_gen0;
    bool critic_only = false;
    int rl_gen = 0;
    float cur_actor_lr = 0.0F;
    float actor_lr_ratio = 0.0F;
    float cur_critic_lr = 0.0F;
    int w_ref = 0;
    float clip_min = 0.0F;
    float cur_clip_lo = 0.0F;
    float cur_clip_hi = 0.0F;
    float tau_e = 0.0F;
    float cos_e = 0.0F;
    float cur_ent_scale = 0.0F;
    float cur_kl_unif = 0.0F;
    float cur_kl_unif_fwd_scale = 0.0F;
    float cur_kl_ema_base = 0.0F;
    float reading_w_start = 0.0F;
    float cur_reading_target_w = 0.0F;
    float cur_v73_lr_mult = 0.0F;
    int qpub_start_gen = 0;
    float eff_qpub_w = 0.0F;
    float eff_vh_priv_beta = 0.0F;
    float eff_vh_hlg_beta = 0.0F;
    float cur_ema_beta = 0.0F;
    float frac = 0.0F;
    float target_alpha_q = 0.0F;
    float gae_alpha_q = 0.0F;
    float cur_opp_cv_scale = 0.0F;
    std::vector<int> fork_wave_at_t;
    std::vector<int> wave_base;
    std::vector<int> wave_unif;
    std::vector<int> wave_strat;
    std::vector<bool> step_has_fork;
    double fork_ms = 0.0;
    int gen_fork_unif_valid = 0;
    int gen_fork_strat_valid = 0;
    float gen_valid_forks_per_mdec = 0.0F;
    bool want_bc_fwd = false;
    float gen_ep0_kl = 0.0F;
    bool gh200_ep0_pending = false;
    bool critic_calibrated = false;
    float alpha_q = 0.0F;
    float max_bc_transfer = 0.0F;
    float eff_kl_bc = 0.0F;
    float eff_kl_ema = 0.0F;
    double rollout_ms = 0.0;
    std::chrono::steady_clock::time_point t_ppo0;
    int r_accum_eff = 0;
    bool start_accum = false;
    bool do_opt_step = false;
    int win_start_rl = 0;
    int win_end_rl = 0;
    int cur_accum_denom = 0;
    int actor_mb_t = 0;
    int critic_mb_t = 0;
    int num_mb_actor = 0;
    int num_mb_critic = 0;
    float act_div = 0.0F;
    bool want_log = false;
    double ppo_ms = 0.0;
    std::vector<int> tv_rank_fills;
    std::vector<int> tv_rank_calib_fills;
    bool tv_active_this_gen = false;
    bool skip_ro_critic = false;
    float eff_ro_w = 0.0F;
    bool any_rank_fork_ran = false;
    int tv_mb_runs_this_gen = 0;
    float tv_rk4_base = 0.0F;
    float tv_scale_w = 0.0F;
    std::chrono::steady_clock::time_point t_cr0;
    bool replay_ran_this_gen = false;
    bool gh200_tv_loss_queued = false;
    double critic_ms = 0.0;
    float eff_privq_ema = 0.0F;
    bool sync_actor_ref = false;
    bool do_edm2_update = false;
    float edm2_b0 = 0.0F;
    float edm2_b1 = 0.0F;

    double g_reg6[6]{};
    double g_rll2[2]{};
    double g_ppod6[6]{};
    double g_cl7[7]{};
    double g_al7[7]{};
    double g_rcl7[7]{};
    double g_cev6[6]{};
    double g_stage_ev15[15]{};
    double g_cat_ent8[8]{};
    U64 g_style7[7]{};
    U64 g_game4[4]{};
    float g_max_agn_sq = 0.0F;
    float g_max_agn_a_sq = 0.0F;
    float g_max_agn_b_sq = 0.0F;
    float g_max_cgn_sq = 0.0F;
    float g_max_cgn_a_sq = 0.0F;
    float g_max_cgn_b_sq = 0.0F;
    U64 g_actor_nf = 0ULL;
    U64 g_critic_nf = 0ULL;

    V72RlSummary run();
    void setup_prologue();
    void init_ranks();
    void init_rank_weights();
    void setup_runtime();
    DdpOptPtrs make_rank0_opt_ptrs();
    std::map<std::string, std::string> make_ddp_ckpt_meta(
        bool is_privq,
        bool is_ema_ckpt,
        const std::string& ema_kind,
        float edm2_sigma_rel,
        int save_gen
    );
    void save_ddp_edm2_step_snaps(int save_gen);
    void save_ddp_rl_checkpoints(int save_gen);
    void step_adam(
        V72ModelParams& mdl,
        float* m,
        float* v,
        float* gn,
        U32* nf,
        const std::uint8_t* wd_mask,
        const float* anc,
        float lr,
        float wd,
        float clip,
        int st,
        cudaStream_t s,
        bool skip_simbav2_proj = false
    );
    std::vector<int> build_tick_perm(
        int gen,
        int mb_t,
        int num_mb,
        int salt,
        bool allow_pack2_units
    );
    void run_ddp_ref_sweep(RlRank& rk, const V72ModelParams& ref_m, float* dst_lp);
    void begin_generation(int gen);
    void rollout_rank(int gen, int r);
    void rollout_rank_pre_and_steps(int gen, int r, RlRank& rk);
    void rollout_rank_privq_sweep(RlRank& rk);
    void rollout_rank_tv_and_dr(int r, RlRank& rk);
    void rollout_rank_forks(int r, RlRank& rk);
    void rollout_rank_bootstrap(RlRank& rk);
    void post_rollout_reduce_and_calibrate();
    void prepare_actor_update(int gen);
    void prepare_critic_epochs();
    void run_actor_epochs(int gen);
    void update_cstar_and_vr2();
    void run_critic_epochs(int gen);
    void run_critic_replay(int gen);
    void sync_ema_and_finalize_gen(int gen);
    void accumulate_log_stats();
    void emit_gen_metrics(int gen);
    bool end_generation(int gen);
    bool run_generation(int gen);
};

}  // namespace hydra3::v72::ddp
