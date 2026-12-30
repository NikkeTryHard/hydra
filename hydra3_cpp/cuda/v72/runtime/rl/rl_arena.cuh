#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "rl_types.cuh"

namespace hydra3::v72::rl {

struct RlRolloutArena {
    RlRolloutArena() = default;
    RlRolloutArena(const RlRolloutArena&) = delete;
    RlRolloutArena& operator=(const RlRolloutArena&) = delete;
    ~RlRolloutArena();

    int T = 0;
    int B = 0;
    U32 cap_cands = 0U;

    // Temporary dense encoding scratch (per-step)
    std::uint16_t* tok71_tmp = nullptr;
    std::int8_t* desc_dense_tmp = nullptr;
    U64* b2_wait_u64_tmp = nullptr;
    U64* b2_danger_u64_tmp = nullptr;
    std::uint16_t* boot_pub_tmp = nullptr;
    std::uint16_t* boot_priv_tmp = nullptr;
    U32* boot_ev_tmp = nullptr;
    std::int32_t* boot_evl_tmp = nullptr;
    std::uint8_t* boot_cur_player = nullptr;
    float* boot_rank4_abs = nullptr;  // [B, 4, 4]
    U32* d_tc_tmp = nullptr;
    std::int32_t* actions_tmp = nullptr;
    mahcu::LaneRolloutMeta* meta_pre = nullptr;
    mahcu::LaneRolloutMeta* meta_post = nullptr;

    // [T, ...] rollout trajectory storage
    int ev_stride = kV72MaxEvents;
    bool is_v73 = false;
    std::uint16_t* tok_pub = nullptr;  // [T, B, 39, 128]
    std::uint16_t* tok_priv = nullptr;  // [T, B, 39, 144]
    std::uint16_t* tok_ext = nullptr;  // [T, B, 39, 16] (wire v7)
    std::uint16_t* boot_tok_ext = nullptr;  // [B, 39, 16] (wire v7)
    std::uint16_t* cand_feat_d = nullptr;  // [B, 125, 16] (wire v7)
    std::uint16_t* cand_feat_c = nullptr;  // [T, cap_cands, 16] (wire v7)
    std::uint16_t* boot_cand_feat_c = nullptr;  // [cap_cands, 16] (wire v7 + unify_trunc)
    std::uint16_t* fork_cand_feat_c = nullptr;  // [2F * 64, 16] (wire v7 + forks)
    std::uint16_t* pack_cand_feat = nullptr;  // [pack_mult * cap_cands, 16] (wire v7 + pack2)
    U32* events_u32 = nullptr;  // [T, B, ev_stride]
    std::int32_t* event_lens = nullptr;  // [T, B]
    std::int8_t* desc_compact = nullptr;  // [T, cap_cands, 16]
    U32* offsets = nullptr;  // [T, B]
    std::uint8_t* lc = nullptr;  // [T, B]
    float* old_logp = nullptr;  // [T, cap_cands]
    float* ema_logp = nullptr;  // [T, cap_cands]
    float* bc_logp = nullptr;  // [T, cap_cands]
    float* q_priv = nullptr;  // [T, cap_cands]
    std::uint8_t* chosen_idx = nullptr;  // [T, B]
    std::uint8_t* cat_win = nullptr;  // [T, B]
    float* v_exp = nullptr;  // [T, B]
    float* q_chosen = nullptr;  // [T, B]
    float* v_rk4_act =
        nullptr;  // [T, B, 4] acting-seat (rel=0) rank4 probs from privq_ema Q_priv_ema(w_t, A_t) for Fan & Farina Q-boosting
    std::uint8_t* actor_seat = nullptr;  // [T, B]
    std::uint8_t* valid_step = nullptr;  // [T, B]
    std::uint8_t* round_id = nullptr;  // [T, B] pre-step round index (0..3 E, 4..6 S, 7+ S4)
    float* rewards4 = nullptr;  // [T, B, 4]
    float* ds4_pts = nullptr;  // [T, B, 4]
    std::uint8_t* term_done = nullptr;  // [T, B]
    std::uint8_t* kyoku_done = nullptr;  // [T, B]
    std::uint8_t* term_rank4_abs = nullptr;  // [T, B, 4]
    float* adv = nullptr;  // [T, B]
    float* ret = nullptr;  // [T, B]
    float* b1_counts = nullptr;  // [T, B, 148]
    float* b1_rows = nullptr;  // [T, B, 4]
    float* b1_cols = nullptr;  // [T, B, 37]
    float* b2_wait = nullptr;  // [T, B, 102]
    float* b2_danger = nullptr;  // [T, B, 102]
    float* reading_opp = nullptr;  // [T, B, 3, 8]
    float* reading_tile = nullptr;  // [T, B, 34, 3]
    float* cand_target_mb = nullptr;  // [pack_mult * cap_cands, 4]
    float* cand_target_mask_mb = nullptr;  // [pack_mult * cap_cands]
    Bf16* priv_q_rk4_bf16 = nullptr;  // [T, cap_cands, 4] (ABC-1b)
    Bf16* pack_priv_q_rk4_bf16 = nullptr;  // [2 * cap_cands, 4] (ABC-1b pack2)
    float* d_q_pub_mb = nullptr;  // [pack_mult * cap_cands, 4] (ABC-1b)
    Bf16* priv_v_rk4_bf16 = nullptr;  // [T, B, 16] (ABC-2)
    Bf16* priv_v_hlg_bf16 = nullptr;  // [T, B, hl_bins] (ABC-2)
    float* actor_rk4_blend_mb = nullptr;  // [pack_mult * B, 16] (ABC-2)
    float* rank4_soft_tgt = nullptr;  // [T, B, 4, 4]
    float* hlgauss_tgt = nullptr;  // [T, B]
    float* hlgauss_mask = nullptr;  // [T, B]

    // Per-minibatch training scratch
    int pack_mult = 1;
    U32* pack_offsets = nullptr;  // [pack_mult * B] (sm_120 K=2 packing)
    std::int8_t* pack_desc = nullptr;  // [pack_mult * cap_cands, 16]
    float* pack_old_logp = nullptr;  // [pack_mult * cap_cands]
    float* pack_ema_logp = nullptr;  // [pack_mult * cap_cands]
    float* pack_bc_logp = nullptr;  // [pack_mult * cap_cands]
    float* pack_q_priv = nullptr;  // [pack_mult * cap_cands]
    float* d_logits_ext = nullptr;  // [pack_mult * cap_cands]
    float* q_tgt_mb = nullptr;  // [pack_mult * cap_cands]
    float* q_mask_mb = nullptr;  // [pack_mult * cap_cands]
    float* q_rk4_tgt_mb = nullptr;  // [pack_mult * cap_cands, 4]
    float* q_rk4_mask_mb = nullptr;  // [pack_mult * cap_cands]
    float* q_pair_grad_mb = nullptr;  // [pack_mult * cap_cands]
    float* regret_priv = nullptr;  // [T, cap_cands] (allocated iff regret_head && dist_q_rank4)
    float* regret_grad_mb = nullptr;  // [pack_mult * cap_cands] (iff regret_active)
    float* regret_metrics2 = nullptr;  // [2] {sum_pair_mse, cnt} (iff regret_active)
    float* dr_blend_buf = nullptr;  // [T, cap_cands] (iff 0 < regret_dr_blend < 1)
    float* fork_d_a = nullptr;  // [F] (iff regret_active && F > 0)
    float* fork_d_b = nullptr;  // [F] (iff regret_active && F > 0)
    float* rl_loss2 = nullptr;  // [2]
    float* ppo_diag6 = nullptr;  // [6] {clip, dual_clip, n_valid, adv, adv2, rdev}
    float* reg_metrics6 = nullptr;  // [6]
    float* actor_loss7 = nullptr;  // [7]
    float* critic_loss7 = nullptr;  // [7]
    float* replay_loss7 = nullptr;  // [7]
    double* critic_ev_stats6 = nullptr;  // [6]
    double* ema_rel_diff2 = nullptr;  // [2]
    double* stage_critic_ev15 = nullptr;  // [15] 3 stages (east/south/s4) x {sy, sy2, se, se2, cnt}
    double* cat_ent_stats8 = nullptr;  // [8] 4-cat action entropies {sum_ent[0..3], cnt[0..3]}
    double* eg_norm_stats3 = nullptr;  // [3] Event-GRU weight L2^2 {dw12, wx, wh}
    U32* style_stats7 =
        nullptr;  // [7] {dec, win_ch, riichi_ch, meld_ch, meld_opp, riichi_opp, win_opp}
    U32* game_stats4 = nullptr;  // [4] {hanchans, kyokus, ron_dealins, tsumo_wins}

    // Counterfactual 1-alternative fork buffers (allocated when F > 0)
    int fork_cap = 0;
    float* fork_keys_b = nullptr;  // [B] wave selection priority keys
    int* fork_src_lane = nullptr;  // [F] selected lane index in [0..B-1]
    int* fork_src_t = nullptr;  // [F] selected rollout timestep in [0..T-1]
    std::uint8_t* fork_is_unif = nullptr;  // [F] 1 = uniform calibration, 0 = strategic
    std::uint8_t* fork_valid = nullptr;  // [F]
    std::uint8_t* fork_alt_idx = nullptr;  // [F]
    float* fork_alt_qprob = nullptr;  // [F]
    std::uint8_t* fork_root_seat = nullptr;  // [F]
    float* fork_c_a = nullptr;  // [F]
    float* fork_c_b = nullptr;  // [F]
    float* fork_g_a = nullptr;  // [F]
    float* fork_g_b = nullptr;  // [F]
    float* fork_rk4_a = nullptr;  // [F, 4]
    float* fork_rk4_b = nullptr;  // [F, 4]
    std::int32_t* fork_actions_2f = nullptr;  // [2F]
    std::uint8_t* fork_done_2f = nullptr;  // [2F]
    float* fork_acc_r_2f = nullptr;  // [2F]
    std::uint8_t* fork_steps_2f = nullptr;  // [2F]
    float* fork_term_rk4_2f = nullptr;  // [2F, 4]
    mahcu::LaneRolloutMeta* fork_meta_pre = nullptr;  // [2F]
    mahcu::LaneRolloutMeta* fork_meta_post = nullptr;  // [2F]
    std::uint8_t* fork_cur_p = nullptr;  // [2F]
    float* fork_boot_rk4 = nullptr;  // [2F, 4, 4]
    std::int8_t* fork_desc_c = nullptr;  // [2F * 64, 16]
    U32* fork_offs = nullptr;  // [2F]
    std::uint8_t* fork_lc = nullptr;  // [2F]

    // Stage-2B / 2C / Phase-4 auxiliary device buffers
    std::uint8_t* lane_lid = nullptr;  // [B]
    float* lane_lambda = nullptr;  // [B]
    std::uint8_t* opp_seat_model = nullptr;  // [B, 4]
    std::int32_t* opp_actions_tmp = nullptr;  // [B]
    std::uint8_t* opp_chosen_idx_tmp = nullptr;  // [B] (allocated iff has_league)
    float* opp_logp_tmp = nullptr;  // [cap_cands] (allocated iff has_league)
    float* beh_logp = nullptr;  // [T, cap_cands] actual behavior logp (allocated iff has_league)
    std::uint8_t* hero_mask = nullptr;  // [T, B]
    U32* hero_cnt_t_dev = nullptr;  // [T] (allocated iff has_league)
    U32* h_hero_cnt_t = nullptr;  // [T] pinned host copy (allocated iff has_league)
    cudaEvent_t hero_cnt_ev = nullptr;
    int league_slice_start = 0;
    int league_slice_len = 0;
    bool use_league_slice = false;
    U32 opp_cap_cands = 0U;
    std::int8_t* opp_desc_c = nullptr;  // [opp_cap_cands, 16] (trailing-slice league)
    std::uint16_t* opp_cand_feat_c = nullptr;  // [opp_cap_cands, 16] (wire v7 trailing-slice)
    U32* opp_offsets = nullptr;  // [league_slice_len] (trailing-slice league)
    U32* d_tc_opp = nullptr;  // [1] (trailing-slice league)
    U32* h_tc_opp_pin = nullptr;  // [1] pinned host copy (trailing-slice league)
    cudaEvent_t league_tc_ev = nullptr;
    float* voi_tmp = nullptr;  // [B]
    float* voi_stats3 = nullptr;  // [3]
    U32* sd_count = nullptr;  // [1]

    // ADR-V72-038 Tier-1 VR optional buffers (allocated ONLY when corresponding flag is enabled!)
    float* v_exp4_rel = nullptr;  // [T, B, 4] (qboost_4seat)
    float* q_chosen4_rel = nullptr;  // [T, B, 4] (qboost_4seat)
    float* adv_raw = nullptr;  // [T, B] (qboost_4seat [P0-4])
    float* opp_cv_unit = nullptr;  // [T, B] (qboost_4seat [P0-4])
    double* cstar_opp_stats5 = nullptr;  // [5] (qboost_4seat [P0-4])
    double* h_cstar_opp5 = nullptr;  // [5] pinned host (qboost_4seat [P0-4])
    cudaEvent_t cstar_opp_ev = nullptr;
    float* q_rk4_opp_tgt_mb = nullptr;  // [pack_mult * cap_cands, 12] (qboost_4seat)
    float* q_rk4_opp_mask_mb = nullptr;  // [pack_mult * cap_cands] (qboost_4seat)
    float* tv_q_rk4_opp_mb = nullptr;  // [tv_batch_sz, 12] (qboost_4seat && tv_ring)
    std::int8_t* boot_desc_c = nullptr;  // [cap_cands, 16] (unify_trunc_head)
    U32* boot_offs = nullptr;  // [B] (unify_trunc_head)
    std::uint8_t* boot_lc = nullptr;  // [B] (unify_trunc_head)
    float* boot_beh_logp = nullptr;  // [cap_cands] (unify_trunc_head)
    float* boot_v_exp_abs = nullptr;  // [B, 4] (unify_trunc_head)
    float* cstar_stats8 = nullptr;  // [8] (adaptive_dr_cstar)
    float* h_cstar_pinned = nullptr;  // [8] host pinned (adaptive_dr_cstar)

    // ADR-V72-038 Tier-2 VR optional buffers (allocated ONLY when aivat_in_rl or imag_deal_m > 0!)
    float* chance_cv4 = nullptr;  // [T, B, 4] combined actor-only zero-mean chance CV
    float* score_wt = nullptr;  // [T, B] VR2-2 actor score variance (1 - sum p^2)
    mahcu::AivatLaneState* aivat_states = nullptr;  // [4 * B] seat-major Tier-0++ AIVAT states
    mahcu::AivatLaneState* aivat_states_b = nullptr;  // [4 * B] 2nd batch for bench-grad-snr
    float* aivat_delta_ch = nullptr;  // [T, B, 4, 21] unified VR-2 step chance deltas (ch20=imag)
    float* aivat_w_lag = nullptr;  // [21] device lagged correlation-ridge weights
    double* aivat_gram463 = nullptr;  // [463] FP64 21x21 Gram + 21 RHS + sum_omega
    double* h_aivat_gram_pinned = nullptr;  // [463] pinned host copy
    float* h_aivat_w_pinned = nullptr;  // [21] pinned host copy for async H2D
    cudaEvent_t aivat_gram_ev = nullptr;

    int imag_cap = 0;
    int* kd_t = nullptr;  // [imag_cap]
    int* kd_g = nullptr;  // [imag_cap]
    std::uint8_t* kd_dealer = nullptr;  // [imag_cap]
    U32* kd_cnt = nullptr;  // [1]
    U32* h_kd_cnt_pinned = nullptr;  // [1] pinned host copy
    std::uint16_t* imag_tok71 = nullptr;  // [imag_cap, 39, 64]
    std::int8_t* imag_desc_dense = nullptr;  // [imag_cap, 125, 16]
    std::uint16_t* imag_tok_pub = nullptr;  // [imag_cap, 39, 128]
    std::uint16_t* imag_tok_priv = nullptr;  // [imag_cap, 39, 144]
    std::uint16_t* imag_tok_ext = nullptr;  // [imag_cap, 39, 16] (wire v7)
    float* imag_v_real = nullptr;  // [imag_cap, 4]
    float* imag_v_sum = nullptr;  // [imag_cap, 4]

    // Pinned host telemetry buffers
    U32* h_tc_pinned = nullptr;
    float* h_metrics_pinned =
        nullptr;  // [56] reg6 + loss2 + cr7 + diag6 + agn5 + cgn5 + act7 + b1 + rpl7 + pad
    U32* h_sd_pinned = nullptr;  // [20] sd1 + style7 + game4 + nf2 + pad
    double* h_diag_f64_pinned =
        nullptr;  // [34] critic_ev6 + ema_rel_diff2 + stage_ev15 + cat_ent8 + eg_norm3

    void allocate(
        int horizon,
        int games,
        int pmult = 1,
        bool alloc_bc_logp = true,
        int ev_s_in = kV72MaxEvents,
        bool wire_v7 = false,
        bool alloc_reading = false,
        bool alloc_cand_target = false,
        bool alloc_actor_qpub = false,
        bool alloc_actor_vh_priv = false,
        int hl_bins = 21
    );
    void allocate_league(int slice_start = 0, int slice_len = 0, U32 opp_cap = 0U);
    void allocate_vr(bool qboost4, bool unify_trunc, bool adaptive_cstar, int tv_batch_sz);
    void allocate_vr2(bool aivat_in_rl, bool dual_aivat_batch, int imag_cap_in);
    void allocate_regret(int num_f, bool need_blend);
    void allocate_forks(int num_f, int games_b);
};

}  // namespace hydra3::v72::rl
