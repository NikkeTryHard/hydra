#pragma once

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_stage2b_dama_and_claim(
    V72EncodeContext& c,
    const AgariCertRuleParams& cert_rules,
    int actor_mc,
    const int* live_or_unseen,
    int unseen_total
) {
    using namespace token_wire_detail;
    using namespace v71_detail;

    const Tables& tables = *c.tables;
    const State& state = *c.state;
    const RuleConfig& rules = *c.rules;
    const int actor = c.actor;
    const int dealer = c.dealer;
    const int round_idx = c.round_idx;
    const int round_wind = c.round_wind;
    const int wall_rem = c.wall_rem;
    const u16* base64 = c.base64;
    auto put = [&](int row, int col, float v) {
        c.put(row, col, v);
    };

    // 4c. Per-discard / 13-tile-wait Dama-vs-Riichi yaku & placement utility + 4d. Claim lookahead.
    u64 tenpai_disc_mask = 0ULL;
    u64 own_wait_mask = 0ULL;
    if (state.players.riichi[actor] == 0 && tables.valid()) {
        for (int f = 0; f < kTileTypes; ++f) {
            const u16* r71 = base64 + f * kTokenWidthV71;
            if (r71[23] != 0U) {
                tenpai_disc_mask |= 1ULL << static_cast<u32>(f);
            }
            if (r71[16] != 0U) {
                own_wait_mask |= 1ULL << static_cast<u32>(f);
            }
        }
    }
    const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);

    const bool can_pon = (state.legal_action_mask[kActionPon] != 0U);
    const bool can_pon_red = (state.legal_action_mask[kActionPonRed] != 0U);
    const bool can_chi_l = (state.legal_action_mask[kActionChiL] != 0U);
    const bool can_chi_l_red = (state.legal_action_mask[kActionChiLRed] != 0U);
    const bool can_chi_m = (state.legal_action_mask[kActionChiM] != 0U);
    const bool can_chi_m_red = (state.legal_action_mask[kActionChiMRed] != 0U);
    const bool can_chi_r = (state.legal_action_mask[kActionChiR] != 0U);
    const bool can_chi_r_red = (state.legal_action_mask[kActionChiRRed] != 0U);
    const bool any_claim = can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
        can_chi_m_red || can_chi_r || can_chi_r_red;
    const int claim_target = static_cast<int>(state.round.target);
    const bool need_claim = any_claim && claim_target >= 0 && claim_target < kTileTypesWithRed &&
        actor_mc < kMaxMelds && tables.valid();

    if (need_dama || need_claim) {
        i8 omote_dora[kTileTypes] = {};
        for (int d = 0; d < kMaxDoraIndicators; ++d) {
            const int di = static_cast<int>(state.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                ++omote_dora[v72_detail::dora_next_face(to_tile_type(di))];
            }
        }
        i8 h37[kTileTypesWithRed];
        for (int f = 0; f < kTileTypesWithRed; ++f) {
            h37[f] = state.players.hand_with_red[actor][f];
        }
        const bool actor_concealed = (state.players.is_hand_concealed[actor] != 0);
        const int actor_sw = static_cast<int>(state.round.seat_wind[actor]) & 3;

        if (need_dama) {
            DamaScoreCtxV72 sctx{};
            for (int p = 0; p < kPlayers; ++p) {
                sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            sctx.actor = actor;
            sctx.dealer = dealer;
            sctx.round_num = round_idx;
            sctx.honba = static_cast<int>(state.round.honba);
            sctx.kyotaku = static_cast<int>(state.round.kyotaku);
            sctx.live_wall = wall_rem;
            sctx.unseen_total = unseen_total;
            sctx.cert_rules = cert_rules;

            auto emit_dama_row = [&](int row_idx, const DamaWaitV72Out& dw) {
                put(row_idx, 112, dw.dama_yaku_live_frac);
                put(row_idx, 113, dw.dama_han_live_avg);
                put(row_idx, 114, dw.riichi_han_live_avg);
                put(row_idx, 115, dw.dama_ron_avg_rank_gain);
                put(row_idx, 116, dw.dama_tsumo_avg_rank_gain);
                put(row_idx, 117, dw.riichi_minus_dama_rank_gain);
                put(row_idx, 118, dw.dama_win_ends_game_frac);
                put(row_idx, 119, dw.dama_win_still_4th_ends_frac);
                put(row_idx, 120, dw.riichi_stick_rank_risk);
                put(row_idx, 121, dw.hit_within_1_draw);
                put(row_idx, 122, dw.hit_within_3_draws);
            };

            float best_dama_han = 0.0F;
            if (tenpai_disc_mask != 0ULL) {
                // Discard node (concealed or open): remove one copy of face `d` using the
                // deterministic red-5 convention (black 5 first if held, else red 5).
                u64 rem = tenpai_disc_mask;
                while (rem != 0ULL) {
                    const int d = __builtin_ctzll(rem);
                    rem &= (rem - 1ULL);
                    const int rm_idx = (is_five_type(d) && h37[d] <= 0) ? to_red(d) : d;
                    if (h37[rm_idx] <= 0) {
                        continue;
                    }
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                    const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                        tables,
                        h37,
                        state.players.melds[actor],
                        actor_mc,
                        actor_concealed,
                        wm,
                        live_or_unseen,
                        round_wind,
                        actor_sw,
                        omote_dora,
                        rules.use_red_fives,
                        rules.enable_single_double_yakuman,
                        &sctx
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                    emit_dama_row(d, dw);
                    if (dw.dama_han_live_avg > best_dama_han) {
                        best_dama_han = dw.dama_han_live_avg;
                    }
                }
            } else {
                // 13-tile claim/non-discard node: unit yaku weight preserves 4th-copy Ron yaku
                // (seen[w] == 4) while live_or_unseen drives true 0/u..4/u draw probabilities.
                u64 rem = own_wait_mask;
                while (rem != 0ULL) {
                    const int w = __builtin_ctzll(rem);
                    rem &= (rem - 1ULL);
                    const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                        tables,
                        h37,
                        state.players.melds[actor],
                        actor_mc,
                        actor_concealed,
                        1ULL << static_cast<u32>(w),
                        live_or_unseen,
                        round_wind,
                        actor_sw,
                        omote_dora,
                        rules.use_red_fives,
                        rules.enable_single_double_yakuman,
                        &sctx,
                        true
                    );
                    emit_dama_row(w, dw);
                    if (dw.dama_han_live_avg > best_dama_han) {
                        best_dama_han = dw.dama_han_live_avg;
                    }
                }
            }
            put(38, 117, best_dama_han);
        }

        if (need_claim) {
            ClaimLookaheadV72In cl_in{};
            cl_in.actor = actor;
            cl_in.last_player = static_cast<int>(state.round.last_player);
            cl_in.target = claim_target;
            cl_in.actor_mc = actor_mc;
            cl_in.round_wind = round_wind;
            cl_in.seat_wind = actor_sw;
            cl_in.use_red_fives = rules.use_red_fives;
            cl_in.single_double_yakuman = rules.enable_single_double_yakuman;
            cl_in.can_pon = can_pon;
            cl_in.can_pon_red = can_pon_red;
            cl_in.can_chi_l = can_chi_l;
            cl_in.can_chi_l_red = can_chi_l_red;
            cl_in.can_chi_m = can_chi_m;
            cl_in.can_chi_m_red = can_chi_m_red;
            cl_in.can_chi_r = can_chi_r;
            cl_in.can_chi_r_red = can_chi_r_red;

            u16 cl_melds[kMaxMelds];
            u8 cl_tile_uke[kTileTypes];
            const ClaimLookaheadV72Out cl = compute_v72_claim_lookahead(
                tables,
                cl_in,
                h37,
                state.players.melds[actor],
                cl_melds,
                live_or_unseen,
                omote_dora,
                cl_tile_uke
            );
            put(34, 116, cl.slot0.shanten_gain);
            put(34, 117, cl.slot0.best_ukeire_norm);
            put(34, 118, cl.slot0.yaku_ready);
            put(34, 119, cl.slot1.shanten_gain);
            put(34, 120, cl.slot1.best_ukeire_norm);
            put(34, 121, cl.slot1.yaku_ready);
            put(34, 122, cl.slot2.shanten_gain);
            put(34, 123, cl.slot2.best_ukeire_norm);
            put(34, 124, cl.slot2.yaku_ready);
            put(34, 125, cl.slot3.shanten_gain);
            put(34, 126, cl.slot3.best_ukeire_norm);
            put(34, 127, cl.slot3.yaku_ready);
            u64 pm = cl.best_pon_mask;
            while (pm != 0ULL) {
                const int f = stage2b_detail::ctz64(pm);
                pm &= (pm - 1ULL);
                if (f >= 0 && f < kTileTypes) {
                    put(f, 123, 1.0F);
                }
            }
            u64 cm = cl.best_chi_mask;
            while (cm != 0ULL) {
                const int f = stage2b_detail::ctz64(cm);
                cm &= (cm - 1ULL);
                if (f >= 0 && f < kTileTypes) {
                    put(f, 124, 1.0F);
                }
            }
            for (int f = 0; f < kTileTypes; ++f) {
                if (cl_tile_uke[f] > 0U) {
                    put(f,
                        125,
                        v72_clamp_f32(
                            static_cast<float>(cl_tile_uke[f]) * (1.0F / 32.0F),
                            0.0F,
                            2.0F
                        ));
                }
            }
        }
    }
}

}  // namespace mahcu
