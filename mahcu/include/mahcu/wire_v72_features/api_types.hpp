
#pragma once

namespace mahcu {

struct OfferedWinV72In {
    std::int32_t scores_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int actor = 0;
    int dealer = 0;
    int round_num = 0;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    bool can_ron = false;
    bool can_tsumo = false;
    int ron_target_seat = -1;
    int fan_raw = 0;
    int fu_raw = 30;
    int obs_ura_k = 0;
    bool actor_riichi = false;
    bool actor_ippatsu = false;
    bool actor_double_riichi = false;
    bool after_kan = false;
    bool robbing_kan = false;
    bool is_haitei = false;
    bool pure_first_turn = false;
    bool pao_active = false;
    int num_ura_slots = 0;
    AgariCertRuleParams cert_rules{};
};

struct OfferedWinV72Out {
    float seat34_112_han_norm = 0.0F;
    float seat34_113_pts_norm = 0.0F;
    float seat34_114_post_rank = 0.0F;
    float seat34_115_rank_gain = 0.0F;
    float match38_112_ends_game = 0.0F;
    float match38_113_escapes_4th = 0.0F;
    float match38_114_is_cert_bottom = 0.0F;
    float match38_115_wins_1st = 0.0F;
    float match38_116_still_4th_ends = 0.0F;
};

struct DamaScoreCtxV72 {
    std::int32_t scores_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int actor = 0;
    int dealer = 0;
    int round_num = 0;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    int unseen_total = 1;
    AgariCertRuleParams cert_rules{};
};

struct DamaWaitV72Out {
    float dama_yaku_live_frac = 0.0F;
    float dama_han_live_avg = 0.0F;
    float riichi_han_live_avg = 0.0F;
    float dama_ron_avg_rank_gain = 0.0F;
    float dama_tsumo_avg_rank_gain = 0.0F;
    float riichi_minus_dama_rank_gain = 0.0F;
    float dama_win_ends_game_frac = 0.0F;
    float dama_win_still_4th_ends_frac = 0.0F;
    float riichi_stick_rank_risk = 0.0F;
    float hit_within_1_draw = 0.0F;
    float hit_within_3_draws = 0.0F;
    float eff_ron_rank_gain_rel[3] = {};
    float dama_ron_rank_gain_rel[3] = {};
};

struct RyukyokuV72In {
    std::int32_t scores_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int actor = 0;
    int dealer = 0;
    int round_num = 0;
    AgariCertRuleParams cert_rules{};
};

struct RyukyokuV72Out {
    float match38_118_tenpai_1v3_gain = 0.0F;
    float match38_119_tenpai_2v2_gain = 0.0F;
    float match38_120_tenpai_3v1_gain = 0.0F;
    float match38_121_noten_1v3_loss = 0.0F;
    float match38_122_noten_2v2_loss = 0.0F;
    float match38_123_noten_3v1_loss = 0.0F;
    float match38_124_noten_ends_4th = 0.0F;
    float match38_125_noten_locks_1st_ends = 0.0F;
    float opp0_noten_drops_below_hero = 0.0F;
    float opp0_tenpai_passes_hero = 0.0F;
    float opp0_is_dealer_renchan_risk = 0.0F;
    float opp1_noten_drops_below_hero = 0.0F;
    float opp1_tenpai_passes_hero = 0.0F;
    float opp1_is_dealer_renchan_risk = 0.0F;
    float opp2_noten_drops_below_hero = 0.0F;
    float opp2_tenpai_passes_hero = 0.0F;
    float opp2_is_dealer_renchan_risk = 0.0F;
};

struct ClaimLookaheadV72In {
    int actor = 0;
    int last_player = -1;
    int target = -1;
    int actor_mc = 0;
    int round_wind = 0;
    int seat_wind = 0;
    bool use_red_fives = true;
    bool single_double_yakuman = false;
    bool can_pon = false;
    bool can_pon_red = false;
    bool can_chi_l = false;
    bool can_chi_l_red = false;
    bool can_chi_m = false;
    bool can_chi_m_red = false;
    bool can_chi_r = false;
    bool can_chi_r_red = false;
};

struct ClaimSlotV72Out {
    float shanten_gain = 0.0F;
    float best_ukeire_norm = 0.0F;
    float yaku_ready = 0.0F;
};

struct ClaimLookaheadV72Out {
    ClaimSlotV72Out slot0{};  // Pon
    ClaimSlotV72Out slot1{};  // Chi-L
    ClaimSlotV72Out slot2{};  // Chi-M
    ClaimSlotV72Out slot3{};  // Chi-R
    int best_pon_d = -1;
    int best_chi_d = -1;
    u64 best_pon_mask = 0ULL;
    u64 best_chi_mask = 0ULL;
    u64 slot_best_mask[4] = {};
    float slot_opt_safety[4] = {};
    float slot_min_exit_risk[4] = {};
};

MAHCU_HD inline float v72_clamp_f32(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

}  // namespace mahcu
