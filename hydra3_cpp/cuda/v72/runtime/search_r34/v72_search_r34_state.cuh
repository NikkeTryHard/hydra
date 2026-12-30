#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

struct R34PinStage {
    V72OorasuState oorasu{};
    mahcu::DealInTable34 dealin34{};
    float rows4[4]{};
    float cols37[37]{};
    std::uint8_t forbid[4 * 37]{};
    std::int8_t desc_d[kMaxAct * 16]{};
    std::int8_t desc_c[kMaxAct * 16]{};
    std::int32_t evl = 0;
    float q_in[kMaxAct]{};
    float actor_in[kMaxAct]{};
    float q_out[kMaxAct]{};
    float sigma_out[kMaxAct]{};
    float meta4[4]{};
    std::int32_t cands[16]{};
};

static_assert(sizeof(R34PinStage) <= 16384U, "R34PinStage fits in 16KB pinned slab");

struct SearchR34Run {
    int& max_worlds_;
    int& max_roll_lanes_;
    mahcu::Tables& host_tables_view_;
    V72ModelConfig& fast_cfg_;
    V72SearchEngine& base_;
    std::unique_ptr<mahcu::CudaBatch>& batch_root1_;
    std::unique_ptr<mahcu::CudaBatch>& batch_worlds_;
    std::unique_ptr<mahcu::CudaBatch>& batch_roll_;
    V72ModelWorkspace& ws_fast_;
    V72ModelWorkspace& ws_leaf_q_;
    std::uint16_t*& d_root_tok71_;
    std::uint16_t*& d_root_tok72_;
    std::int8_t*& d_root_desc_d_;
    std::int8_t*& d_root_desc_c_;
    std::uint32_t*& d_root_ev_;
    std::int32_t*& d_root_evl_;
    float*& d_root_rows4_;
    float*& d_root_cols37_;
    std::uint8_t*& d_root_forbid_;
    float*& d_root_eq_logits_;
    std::uint8_t*& d_opp_hands_;
    std::uint8_t*& d_opp_aka_;
    std::uint8_t*& d_wall_bag_;
    std::uint8_t*& d_wall_aka_;
    std::uint64_t*& d_world_seeds_;
    int*& d_world_perm_;
    std::uint8_t*& h_world_valid_pin_;
    mahcu::DealInTable34*& d_dealin34_;
    V72OorasuState*& d_oorasu_;
    float*& d_r3_q_in_;
    float*& d_r3_actor_in_;
    float*& d_r3_q_out_;
    float*& d_r3_sigma_out_;
    float*& d_r3_meta_out_;
    std::uint16_t*& d_roll_tok71_;
    std::uint16_t*& d_roll_tok72_;
    std::uint16_t*& d_roll_priv_;
    std::int8_t*& d_roll_desc_d_;
    std::int8_t*& d_roll_desc_c_;
    std::uint32_t*& d_roll_offs_;
    std::uint8_t*& d_roll_lc_;
    std::uint32_t*& d_roll_tc2_;
    std::uint32_t*& d_roll_ev_;
    std::int32_t*& d_roll_evl_;
    std::int32_t*& d_roll_acts_;
    std::int32_t*& d_cand_mahcu_;
    mahcu::LaneRolloutMeta*& d_roll_meta_;
    std::uint16_t*& d_latched_priv_;
    mahcu::LaneRolloutMeta*& d_latched_meta_;
    std::uint32_t*& d_latched_ev_;
    std::int32_t*& d_latched_evl_;
    std::uint8_t*& d_lane_latched_;
    std::uint8_t*& d_roll_done_;
    int*& d_roll_world_orig_;
    std::uint32_t*& d_latch_cnt_;
    float*& d_leaf_util_;
    float*& d_bayes_ll_;
    float*& d_bayes_w_;
    float*& d_bayes_meta2_;
    std::int32_t*& d_bayes_tgt_act_;
    int*& d_bayes_world_idx_;
    std::uint32_t*& h_tc2_pin_;
    std::uint32_t*& h_latch_cnt_pin_;
    float*& h_leaf_util_pin_;
    float*& h_q_kxa_pin_;
    float*& h_bayes_w_pin_;
    float*& h_bayes_meta2_pin_;
    std::uint8_t*& h_worlds_pin_;
    const V72ModelParams& actor;
    const V72ModelParams* privq_opt = nullptr;
    const BNetV72Params* bnet_opt = nullptr;
    const V72ModelParams* fast_opt = nullptr;
    const mahcu::State& root_state;
    const V72SearchR34Config& cfg;
    cudaStream_t stream = nullptr;
    R34PinStage& stg;

    bool is_oorasu = false;
    int A = 0;
    int cand_mahcu_all[kMaxAct]{};
    int ron_idx = -1;
    int tsumo_idx = -1;
    V72PayoffVec payoff_vec{};
    int hero_seat_i = 0;
    Scores4 root_sc4{};
    U32 root_iw_pack = 0U;
    int root_hero_rank = 0;
    int root_opp_riichi_cnt = 0;
    V72SearchStateInput st_in{};
    int root_ev_len = 0;
    const float* d_eq_root_opt = nullptr;
    int cert_top_idx = -1;
    int cert_bottom_idx = -1;
    int K = 0;
    int K_eff = 0;
    V72SearchMode base_mode = V72SearchMode::Rung0;
    const int* d_valid_perm = nullptr;
    std::vector<int> valid_worlds;
    bool bayes_reweighted = false;
    bool q_kxa_downloaded = false;
    V72SearchR34Result res{};
    int worlds_valid_reported = 0;
    mahcu::BeliefWorldInjectViews iv{};
    float eff_tau = 0.0F;
    const V72ModelParams* rollout_model = nullptr;
    float eff_beta = 0.0F;
    float eff_tb = 0.0F;
    bool use_tau = false;
    float w_pi_r4 = 0.0F;
    float w_eq_r4 = 0.0F;
    float inv_eff_tau = 0.0F;
    int prior_best = 0;
    float mp = 0.0F;
    float best_unmasked_l = 0.0F;
    float me = 0.0F;
    float sp = 0.0F;
    float se_eq = 0.0F;
    float lzp = 0.0F;
    float lze = 0.0F;
    std::vector<float> log_pi;
    bool use_cv = false;
    std::vector<double> q_cheap_mean;
    std::vector<int> surv;
    int m0 = 0;
    int D = 0;
    float inv_ft = 0.0F;
    bool use_strat = false;
    std::vector<int> strat_of;
    std::vector<int> world_perm_compact;
    std::vector<int> world_perm_orig;
    int strat_n1 = 0;
    bool use_kyoku_latch = false;
    int root_round_i = 0;
    int root_honba_i = 0;
    bool flat_single_wave = false;
    float eff_sparta_z = 0.0F;
    int total_rounds_est = 1;
    int world_cursor = 0;
    int round_idx = 0;
    double last_prior_se = 0.0;
    float last_prior_z_raw = 0.0F;

    SearchR34Run(
        int& max_worlds__in,
        int& max_roll_lanes__in,
        mahcu::Tables& host_tables_view__in,
        V72ModelConfig& fast_cfg__in,
        V72SearchEngine& base__in,
        std::unique_ptr<mahcu::CudaBatch>& batch_root1__in,
        std::unique_ptr<mahcu::CudaBatch>& batch_worlds__in,
        std::unique_ptr<mahcu::CudaBatch>& batch_roll__in,
        V72ModelWorkspace& ws_fast__in,
        V72ModelWorkspace& ws_leaf_q__in,
        std::uint16_t*& d_root_tok71__in,
        std::uint16_t*& d_root_tok72__in,
        std::int8_t*& d_root_desc_d__in,
        std::int8_t*& d_root_desc_c__in,
        std::uint32_t*& d_root_ev__in,
        std::int32_t*& d_root_evl__in,
        float*& d_root_rows4__in,
        float*& d_root_cols37__in,
        std::uint8_t*& d_root_forbid__in,
        float*& d_root_eq_logits__in,
        std::uint8_t*& d_opp_hands__in,
        std::uint8_t*& d_opp_aka__in,
        std::uint8_t*& d_wall_bag__in,
        std::uint8_t*& d_wall_aka__in,
        std::uint64_t*& d_world_seeds__in,
        int*& d_world_perm__in,
        std::uint8_t*& h_world_valid_pin__in,
        mahcu::DealInTable34*& d_dealin34__in,
        V72OorasuState*& d_oorasu__in,
        float*& d_r3_q_in__in,
        float*& d_r3_actor_in__in,
        float*& d_r3_q_out__in,
        float*& d_r3_sigma_out__in,
        float*& d_r3_meta_out__in,
        std::uint16_t*& d_roll_tok71__in,
        std::uint16_t*& d_roll_tok72__in,
        std::uint16_t*& d_roll_priv__in,
        std::int8_t*& d_roll_desc_d__in,
        std::int8_t*& d_roll_desc_c__in,
        std::uint32_t*& d_roll_offs__in,
        std::uint8_t*& d_roll_lc__in,
        std::uint32_t*& d_roll_tc2__in,
        std::uint32_t*& d_roll_ev__in,
        std::int32_t*& d_roll_evl__in,
        std::int32_t*& d_roll_acts__in,
        std::int32_t*& d_cand_mahcu__in,
        mahcu::LaneRolloutMeta*& d_roll_meta__in,
        std::uint16_t*& d_latched_priv__in,
        mahcu::LaneRolloutMeta*& d_latched_meta__in,
        std::uint32_t*& d_latched_ev__in,
        std::int32_t*& d_latched_evl__in,
        std::uint8_t*& d_lane_latched__in,
        std::uint8_t*& d_roll_done__in,
        int*& d_roll_world_orig__in,
        std::uint32_t*& d_latch_cnt__in,
        float*& d_leaf_util__in,
        float*& d_bayes_ll__in,
        float*& d_bayes_w__in,
        float*& d_bayes_meta2__in,
        std::int32_t*& d_bayes_tgt_act__in,
        int*& d_bayes_world_idx__in,
        std::uint32_t*& h_tc2_pin__in,
        std::uint32_t*& h_latch_cnt_pin__in,
        float*& h_leaf_util_pin__in,
        float*& h_q_kxa_pin__in,
        float*& h_bayes_w_pin__in,
        float*& h_bayes_meta2_pin__in,
        std::uint8_t*& h_worlds_pin__in,
        const V72ModelParams& actor_in,
        const V72ModelParams* privq_opt_in,
        const BNetV72Params* bnet_opt_in,
        const V72ModelParams* fast_opt_in,
        const mahcu::State& root_state_in,
        const V72SearchR34Config& cfg_in,
        cudaStream_t stream_in,
        R34PinStage& stg_in
    );

    void prepare_root_workspace();
    void fill_override_diag(
        V72SearchR34Result& out_res,
        int chall_idx_arg,
        int worlds_valid_arg,
        int worlds_total_arg,
        int r_depth_arg,
        float tau_arg,
        bool has_r3,
        bool has_r4,
        float paired_se_arg,
        float paired_z_raw_arg
    );
    bool cfg_matches_fast(const V72ModelConfig& rc) noexcept;
    void detect_agari_cert_indices();
    void apply_cert_bottom_mask(V72SearchR34Result& out_res);
    bool try_cert_top_early(V72SearchR34Result& out);
    bool try_voi_shortcuts(V72SearchR34Result& out);
    void run_base_search();
    void init_world_tracking();
    void run_bayes_reweight();
    void compact_invalid_worlds();
    bool run_rung3_oorasu();
    void prepare_rollout_plan();
    void run_rollout_wave(
        const std::vector<int>& cand_list,
        int w_off,
        int kr,
        int policy_tilt,
        const int* wave_world_orig
    );
    void run_halving();
    V72SearchR34Result finalize_selection();
};

}  // namespace hydra3::v72
