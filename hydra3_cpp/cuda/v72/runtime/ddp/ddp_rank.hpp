#pragma once

namespace hydra3::v72::ddp {
struct RlRank {
    RlRank() = default;
    RlRank(const RlRank&) = delete;
    RlRank& operator=(const RlRank&) = delete;

    int dev = 0;
    cudaStream_t stream = nullptr;
    std::unique_ptr<mahcu::CudaBatch> batch;
    std::unique_ptr<mahcu::CudaBatch> fork_batch;
    V72ModelParams actor, actor_bc, actor_ema, privq, privq_ema;
    V72ModelWorkspace ws_a, ws_q;
    std::vector<std::unique_ptr<V72ModelParams>> league_models;
    std::unique_ptr<V72ModelWorkspace> ws_league;
    detail::V72CriticReplayRing replay_ring;
    detail::V72TerminalCriticRing tv_ring;
    V72OptState opt_a_muon, opt_q_muon;
    std::uint8_t *opp_seat_model = nullptr, *hero_mask = nullptr, *opp_ch_tmp = nullptr;
    U32 *hero_cnt_t_dev = nullptr, *h_hero_cnt_t = nullptr;
    cudaEvent_t hero_cnt_ev = nullptr;
    std::int32_t* opp_actions_tmp = nullptr;
    float *opp_lp_tmp = nullptr, *beh_lp = nullptr;
    int league_slice_start = 0;
    int league_slice_len = 0;
    bool use_league_slice = false;
    U32 opp_cap_cands = 0U;
    std::int8_t* opp_desc_c = nullptr;
    std::uint16_t* opp_cand_feat_c = nullptr;
    U32 *opp_offsets = nullptr, *d_tc_opp = nullptr, *h_tc_opp_pin = nullptr;
    cudaEvent_t league_tc_ev = nullptr;
    // Optional per-rank counterfactual fork buffers (allocated iff num_forks > 0)
    float* fork_keys_b = nullptr;
    int *fork_src_lane = nullptr, *fork_src_t = nullptr;
    std::uint8_t *fork_is_unif = nullptr, *fork_valid = nullptr, *fork_alt_idx = nullptr,
                 *fork_root_seat = nullptr;
    std::uint8_t *fork_done_2f = nullptr, *fork_steps_2f = nullptr, *fork_lc = nullptr,
                 *fork_cur_p = nullptr;
    float *fork_alt_qprob = nullptr, *fork_c_a = nullptr, *fork_c_b = nullptr;
    float *fork_acc_r_2f = nullptr, *fork_term_rk4_2f = nullptr, *fork_boot_rk4 = nullptr;
    float *fork_g_a = nullptr, *fork_g_b = nullptr, *fork_rk4_a = nullptr, *fork_rk4_b = nullptr;
    float* q_pair_grad_mb = nullptr;
    float *regret_priv = nullptr, *regret_grad_mb = nullptr, *dr_blend_buf = nullptr;
    float *fork_d_a = nullptr, *fork_d_b = nullptr;
    std::int32_t* fork_actions_2f = nullptr;
    std::int8_t* fork_desc_c = nullptr;
    U32* fork_offs = nullptr;
    mahcu::LaneRolloutMeta *fork_meta_pre = nullptr, *fork_meta_post = nullptr;
    double fork_s_xy = 0.0, fork_s_xx = 0.0;
    int fork_u_valid = 0, fork_u_sign_ok = 0;
    int fork_s_valid = 0, fork_s_sign_ok = 0;
    double regret_s_xy = 0.0, regret_s_xx = 0.0, regret_mse_sum = 0.0;
    int regret_u_sign_ok = 0, regret_s_sign_ok = 0;
    std::vector<double> regret_u_dd;
    std::vector<double> regret_u_dg;
    bool fork_ran = false;
    float *am = nullptr, *av = nullptr, *agn = nullptr;
    float *qm = nullptr, *qv = nullptr, *qgn = nullptr;
    U32 *anf = nullptr, *qnf = nullptr;
    std::uint8_t *a_wd_mask = nullptr, *q_wd_mask = nullptr;
    // Single-tick rollout buffers ([T, ...])
    std::uint16_t *tok71 = nullptr, *tok_pub = nullptr, *tok_priv = nullptr;
    std::uint16_t *tok_ext = nullptr, *boot_tok_ext = nullptr;
    std::uint16_t *cand_feat_d = nullptr, *cand_feat_c = nullptr;
    std::uint16_t *boot_cand_feat_c = nullptr, *fork_cand_feat_c = nullptr;
    std::uint16_t* pack_cand_feat = nullptr;
    std::uint16_t *boot_pub = nullptr, *boot_priv = nullptr;
    std::int8_t *desc_d = nullptr, *desc_c = nullptr;
    U32 *offs = nullptr, *d_tc = nullptr, *ev_u32 = nullptr, *boot_ev = nullptr;
    std::uint8_t *lc = nullptr, *ch = nullptr, *cw = nullptr;
    std::uint8_t *actor_seat = nullptr, *valid_step = nullptr, *round_id = nullptr;
    std::uint8_t* term_done = nullptr;
    std::uint8_t *kyoku_done = nullptr, *term_rk4_abs = nullptr, *boot_cur_p = nullptr;
    std::int32_t *evl = nullptr, *boot_evl = nullptr, *acts = nullptr;
    U64 *b2_wait_u64 = nullptr, *b2_danger_u64 = nullptr;
    mahcu::LaneRolloutMeta *m_pre = nullptr, *m_post = nullptr;
    float *old_lp = nullptr, *ema_lp = nullptr, *bc_lp = nullptr, *qp = nullptr;
    float *ve = nullptr, *q_ch = nullptr, *v_rk4_act = nullptr, *rew4 = nullptr, *ds4_pts = nullptr;
    float *adv = nullptr, *ret = nullptr;
    float *boot_rk4_abs = nullptr, *rk4_soft = nullptr, *hlg = nullptr, *hlg_mask = nullptr;
    float *b1c = nullptr, *b1r = nullptr, *b1k = nullptr, *b2w = nullptr, *b2d = nullptr;
    float *reading_opp = nullptr, *reading_tile = nullptr;
    float *cand_target_mb = nullptr, *cand_target_mask_mb = nullptr;
    float *dl_ext = nullptr, *qt_mb = nullptr, *qm_mb = nullptr;
    float *qrk4_t_mb = nullptr, *qrk4_m_mb = nullptr;
    // ADR-V72-038 Tier-1 VR optional buffers (allocated iff corresponding flag enabled)
    float *v_exp4_rel = nullptr, *q_ch4_rel = nullptr;
    float *adv_raw = nullptr, *opp_cv_unit = nullptr;
    double *cstar_opp_stats5 = nullptr, *h_cstar_opp5 = nullptr;
    cudaEvent_t cstar_opp_ev = nullptr;
    float *qrk4_opp_t_mb = nullptr, *qrk4_opp_m_mb = nullptr, *tv_qrk4_opp_mb = nullptr;
    std::int8_t* boot_desc_c = nullptr;
    U32* boot_offs = nullptr;
    std::uint8_t* boot_lc = nullptr;
    float *boot_beh_lp = nullptr, *boot_v_exp_abs = nullptr;
    float *cstar_stats8 = nullptr, *h_cstar8 = nullptr;
    // ADR-V72-038 Tier-2 VR optional buffers (allocated iff aivat_in_rl or imag_deal_m > 0)
    float* chance_cv4 = nullptr;
    float* score_wt = nullptr;
    mahcu::AivatLaneState* aivat_states = nullptr;
    float* aivat_delta_ch = nullptr;
    float* aivat_w_lag = nullptr;
    double* aivat_gram463 = nullptr;
    double* h_aivat_gram_pin = nullptr;
    float* h_aivat_w_pin = nullptr;
    cudaEvent_t aivat_gram_ev = nullptr;
    float* eval_ema_f32 = nullptr;
    float* actor_edm2_0_f32 = nullptr;
    float* actor_edm2_1_f32 = nullptr;
    float* actor_gpa_z_f32 = nullptr;
    float* actor_gpa_tmp_f32 = nullptr;
    Bf16* priv_q_rk4_bf16 = nullptr;
    Bf16* pack_priv_q_rk4_bf16 = nullptr;
    float* d_q_pub_mb = nullptr;
    Bf16* priv_v_rk4_bf16 = nullptr;
    Bf16* priv_v_hlg_bf16 = nullptr;
    float* actor_rk4_blend_mb = nullptr;
    std::uint8_t* lane_lid = nullptr;
    float* lane_lambda = nullptr;
    std::unique_ptr<mahcu::CudaBatch> imag_batch;
    int imag_cap = 0;
    int gen_imag_deal_n = 0;
    int *kd_t = nullptr, *kd_g = nullptr;
    std::uint8_t* kd_dealer = nullptr;
    U32 *kd_cnt = nullptr, *h_kd_cnt_pin = nullptr;
    std::uint16_t *imag_tok71 = nullptr, *imag_tok_pub = nullptr, *imag_tok_priv = nullptr;
    std::uint16_t* imag_tok_ext = nullptr;
    std::int8_t* imag_desc_dense = nullptr;
    float *imag_v_real = nullptr, *imag_v_sum = nullptr;
    mahcu::EngineConfig ecfg{};
    bool pack2_enabled = false;
    U32* pack_offsets = nullptr;
    std::int8_t* pack_desc = nullptr;
    float *pack_old_lp = nullptr, *pack_ema_lp = nullptr, *pack_bc_lp = nullptr;
    float *pack_qp = nullptr, *pack_tmp_lp = nullptr;
    float *rll2 = nullptr, *ppod6 = nullptr, *reg6 = nullptr, *cl7 = nullptr;
    float *al7 = nullptr, *replay_cl7 = nullptr;
    double *critic_ev6 = nullptr, *ema_rd2 = nullptr;
    double *stage_critic_ev15 = nullptr, *cat_ent_stats8 = nullptr, *eg_norm_stats3 = nullptr;
    U32 *style7 = nullptr, *game4 = nullptr;
    U32* h_tc = nullptr;
    float* h_m16 = nullptr;
    U32* h_u16 = nullptr;
    double* h_diag_f64 = nullptr;
    bool use_gh200 = false;
    bool gh_fork_pending = false;
    bool gh_fork_has_regret = false;
    cudaEvent_t gh_tc_ev = nullptr;
    cudaEvent_t gh_fork_ev = nullptr;
    cudaEvent_t gh_tv_ev = nullptr;
    cudaEvent_t gh_ep0_ev = nullptr;
    cudaEvent_t gh_kd_cnt_ev = nullptr;
    float* gh_ep0_pin = nullptr;
    U32* gh_tv_pin = nullptr;
    float* gh_tv_loss_pin = nullptr;
    std::uint8_t* gh_fork_u8_pin = nullptr;
    float* gh_fork_f32_pin = nullptr;
    U32 cap_cands = 0U;
    U64 rng = 0ULL;
    U64 base_seed = 0ULL;
    U64 reset_epoch = 1ULL;
    std::vector<int> tc_t;
    std::vector<int> ev_t;

    U64 next_epoch_seed() noexcept {
        const U64 e = reset_epoch++;
        return mahcu::mix_u64(
            mahcu::mix_u64(base_seed) ^
            mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0xDD72C001ULL)
        );
    }

    ~RlRank();
};

}  // namespace hydra3::v72::ddp
