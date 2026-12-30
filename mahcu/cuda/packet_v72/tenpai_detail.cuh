// Warp-cooperative lane-0 setup for the v7.2 stage-2B tenpai/dama/yaku kernel.
#pragma once

#include <cuda_runtime.h>

#include "common_detail.cuh"
#include "stage2b_detail.cuh"

namespace mahcu::cuda_detail {

template <bool kFromFast>
__device__ __forceinline__ void init_v72_stage2b_lane0(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    const PacketV72Config& cfg,
    int game,
    const u16* src71,
    u16* dst72,
    Stage2BWarpScratch& ws
) noexcept {
    // Public observer view: cols 112..127 stay strictly 0.0F (already zeroed by extend kernel).
    bool act_ok = (src71[38 * kTokenWidthV71 + 63] == 0U);
    bool can_tsumo = false;
    bool can_ron = false;
    bool can_pon = false;
    bool can_pon_red = false;
    bool can_chi_l = false;
    bool can_chi_l_red = false;
    bool can_chi_m = false;
    bool can_chi_m_red = false;
    bool can_chi_r = false;
    bool can_chi_r_red = false;
    int claim_target = -1;
    int actor = 0;
    bool actor_rii = false;
    u32 f0 = 0U;
    u32 f1 = 0U;
    u32 rp = 0U;

    if (act_ok) {
        if constexpr (kFromFast) {
            (void)states;
            rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            if (((rp >> 28U) & 3U) != 0U) {
                act_ok = false;
            } else {
                const u32 m2 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask2)];
                can_tsumo = ((m2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U;
                can_ron = ((m2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U;
                can_pon = ((m2 >> static_cast<u32>(kActionPon - 64)) & 1U) != 0U;
                can_pon_red = ((m2 >> static_cast<u32>(kActionPonRed - 64)) & 1U) != 0U;
                can_chi_l = ((m2 >> static_cast<u32>(kActionChiL - 64)) & 1U) != 0U;
                can_chi_l_red = ((m2 >> static_cast<u32>(kActionChiLRed - 64)) & 1U) != 0U;
                can_chi_m = ((m2 >> static_cast<u32>(kActionChiM - 64)) & 1U) != 0U;
                can_chi_m_red = ((m2 >> static_cast<u32>(kActionChiMRed - 64)) & 1U) != 0U;
                can_chi_r = ((m2 >> static_cast<u32>(kActionChiR - 64)) & 1U) != 0U;
                can_chi_r_red = ((m2 >> static_cast<u32>(kActionChiRRed - 64)) & 1U) != 0U;
                f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
                f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
                actor = static_cast<int>((f1 >> 8U) & 3U);
                claim_target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                actor_rii = ((f0 >> static_cast<u32>(actor)) & 1U) != 0U;
            }
        } else {
            (void)batch;
            const State& st_g = states[game];
            if (st_g.terminated != 0 || st_g.truncated != 0) {
                act_ok = false;
            } else {
                can_tsumo = (st_g.legal_action_mask[kActionTsumo] != 0U);
                can_ron = (st_g.legal_action_mask[kActionRon] != 0U);
                can_pon = (st_g.legal_action_mask[kActionPon] != 0U);
                can_pon_red = (st_g.legal_action_mask[kActionPonRed] != 0U);
                can_chi_l = (st_g.legal_action_mask[kActionChiL] != 0U);
                can_chi_l_red = (st_g.legal_action_mask[kActionChiLRed] != 0U);
                can_chi_m = (st_g.legal_action_mask[kActionChiM] != 0U);
                can_chi_m_red = (st_g.legal_action_mask[kActionChiMRed] != 0U);
                can_chi_r = (st_g.legal_action_mask[kActionChiR] != 0U);
                can_chi_r_red = (st_g.legal_action_mask[kActionChiRRed] != 0U);
                claim_target = static_cast<int>(st_g.round.target);
                actor = static_cast<int>(st_g.current_player) & 3;
                actor_rii = (st_g.players.riichi[actor] != 0);
            }
        }
    }

    u8 has_work = 0U;
    if (act_ok) {
        // Stage 2B+ Ryukyoku Tenpai-vs-Noten placement swing (runs for all active !public_view
        // games so v72_wire_extend_public stays STACK:0).
        RyukyokuV72In ry_in{};
        int ry_rlim = 7;
        int lp = -1;
        if constexpr (kFromFast) {
            const fast::ColdMeta& cm = batch.cold[game];
            ry_in.scores_pts[0] = static_cast<std::int32_t>(cm.score[0]) * 100;
            ry_in.scores_pts[1] = static_cast<std::int32_t>(cm.score[1]) * 100;
            ry_in.scores_pts[2] = static_cast<std::int32_t>(cm.score[2]) * 100;
            ry_in.scores_pts[3] = static_cast<std::int32_t>(cm.score[3]) * 100;
            ry_in.init_wind[0] = static_cast<std::uint8_t>(cm.init_wind[0] & 3);
            ry_in.init_wind[1] = static_cast<std::uint8_t>(cm.init_wind[1] & 3);
            ry_in.init_wind[2] = static_cast<std::uint8_t>(cm.init_wind[2] & 3);
            ry_in.init_wind[3] = static_cast<std::uint8_t>(cm.init_wind[3] & 3);
            ry_in.dealer = static_cast<int>((f1 >> 10U) & 3U);
            ry_in.round_num = static_cast<int>(cm.round);
            ry_rlim = static_cast<int>(cm.round_limit);
            lp = static_cast<int>((f1 >> 12U) & 7U) - 1;
        } else {
            const State& st_g = states[game];
            ry_in.scores_pts[0] = static_cast<std::int32_t>(st_g.round.score[0]) * 100;
            ry_in.scores_pts[1] = static_cast<std::int32_t>(st_g.round.score[1]) * 100;
            ry_in.scores_pts[2] = static_cast<std::int32_t>(st_g.round.score[2]) * 100;
            ry_in.scores_pts[3] = static_cast<std::int32_t>(st_g.round.score[3]) * 100;
            ry_in.init_wind[0] = static_cast<std::uint8_t>(st_g.round.init_wind[0] & 3);
            ry_in.init_wind[1] = static_cast<std::uint8_t>(st_g.round.init_wind[1] & 3);
            ry_in.init_wind[2] = static_cast<std::uint8_t>(st_g.round.init_wind[2] & 3);
            ry_in.init_wind[3] = static_cast<std::uint8_t>(st_g.round.init_wind[3] & 3);
            ry_in.dealer = static_cast<int>(st_g.round.dealer) & 3;
            ry_in.round_num = static_cast<int>(st_g.round.round);
            ry_rlim = static_cast<int>(st_g.round.round_limit);
            lp = static_cast<int>(st_g.round.last_player);
        }
        ry_in.actor = actor;
        ry_in.cert_rules =
            agari_cert_rules_from_rule_config(cfg.rules, ry_rlim, kTargetScore * 100);
        const RyukyokuV72Out ry = compute_v72_ryukyoku_swing(ry_in);
        u16* const r38 = dst72 + 38 * kTokenWidthV72;
        r38[118] = f2bf(ry.match38_118_tenpai_1v3_gain);
        r38[119] = f2bf(ry.match38_119_tenpai_2v2_gain);
        r38[120] = f2bf(ry.match38_120_tenpai_3v1_gain);
        r38[121] = f2bf(ry.match38_121_noten_1v3_loss);
        r38[122] = f2bf(ry.match38_122_noten_2v2_loss);
        r38[123] = f2bf(ry.match38_123_noten_3v1_loss);
        r38[124] = f2bf(ry.match38_124_noten_ends_4th);
        r38[125] = f2bf(ry.match38_125_noten_locks_1st_ends);
        u16* const r35 = dst72 + 35 * kTokenWidthV72;
        r35[112] = f2bf(ry.opp0_noten_drops_below_hero);
        r35[113] = f2bf(ry.opp0_tenpai_passes_hero);
        r35[114] = f2bf(ry.opp0_is_dealer_renchan_risk);
        u16* const r36 = dst72 + 36 * kTokenWidthV72;
        r36[112] = f2bf(ry.opp1_noten_drops_below_hero);
        r36[113] = f2bf(ry.opp1_tenpai_passes_hero);
        r36[114] = f2bf(ry.opp1_is_dealer_renchan_risk);
        u16* const r37 = dst72 + 37 * kTokenWidthV72;
        r37[112] = f2bf(ry.opp2_noten_drops_below_hero);
        r37[113] = f2bf(ry.opp2_tenpai_passes_hero);
        r37[114] = f2bf(ry.opp2_is_dealer_renchan_risk);

        const bool need_win = can_ron || can_tsumo;
        const bool any_claim = can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
            can_chi_m_red || can_chi_r || can_chi_r_red;
        const bool need_claim = any_claim && claim_target >= 0 &&
            claim_target < kTileTypesWithRed && cfg.tables.valid();
        const bool check_tenpai = !actor_rii && cfg.tables.valid() &&
            (src71[38 * kTokenWidthV71 + 56] != 0U || src71[38 * kTokenWidthV71 + 46] != 0U ||
             src71[38 * kTokenWidthV71 + 47] != 0U);

        if (need_win || need_claim || check_tenpai) {
            has_work = 1U;
            u32 fl = 0U;
            if (actor_rii) {
                fl |= kS2bFlagActorRii;
            }
            if (can_tsumo) {
                fl |= kS2bFlagCanTsumo;
            }
            if (can_ron) {
                fl |= kS2bFlagCanRon;
            }
            if (can_pon) {
                fl |= kS2bFlagCanPon;
            }
            if (can_pon_red) {
                fl |= kS2bFlagCanPonRed;
            }
            if (can_chi_l) {
                fl |= kS2bFlagCanChiL;
            }
            if (can_chi_l_red) {
                fl |= kS2bFlagCanChiLRed;
            }
            if (can_chi_m) {
                fl |= kS2bFlagCanChiM;
            }
            if (can_chi_m_red) {
                fl |= kS2bFlagCanChiMRed;
            }
            if (can_chi_r) {
                fl |= kS2bFlagCanChiR;
            }
            if (can_chi_r_red) {
                fl |= kS2bFlagCanChiRRed;
            }
            if (need_win) {
                fl |= kS2bFlagNeedWin;
            }
            if (need_claim) {
                fl |= kS2bFlagNeedClaim;
            }
            if (check_tenpai) {
                fl |= kS2bFlagCheckTenpai;
            }
            ws.flags = fl;
            ws.f0 = f0;
            ws.f1 = f1;
            ws.rp = rp;
            ws.actor = actor;
            ws.round_idx = ry_in.round_num;
            ws.claim_target = claim_target;
            ws.last_player = lp;
        }
    }
    ws.has_work = has_work;
}

}  // namespace mahcu::cuda_detail
