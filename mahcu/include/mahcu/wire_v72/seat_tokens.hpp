#pragma once

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_seat_tokens(V72EncodeContext& c) {
    using namespace token_wire_detail;
    using namespace v71_detail;

    const State& state = *c.state;
    const int actor = c.actor;
    const int dealer = c.dealer;
    const int round_wind = c.round_wind;
    const u16* base64 = c.base64;
    auto put = [&](int row, int col, float v) {
        c.put(row, col, v);
    };
    auto& seat_tsumo_streak = c.seat_tsumo_streak;
    auto& seat_post_call_streak = c.seat_post_call_streak;
    auto& seat_post_riichi_push = c.seat_post_riichi_push;
    auto& seat_red5_disc_cnt = c.seat_red5_disc_cnt;
    auto& suit_disc_cnt = c.suit_disc_cnt;
    auto& open_mc = c.open_mc;
    auto& riichi_disc_slot = c.riichi_disc_slot;
    auto& pc_tsumo_streak = c.pc_tsumo_streak;
    auto& riichi_step = c.riichi_step;
    auto& genbutsu_full = c.genbutsu_full;
    auto& has_pf_ted = c.has_pf_ted;
    const bool hero_is_tenpai_now = c.hero_is_tenpai_now;

    const int wall_rem = c.wall_rem = clamp_int(
        static_cast<int>(state.round.next_deck_ix) - static_cast<int>(state.round.last_deck_ix) + 1,
        0,
        70
    );
    const int next_draw_seat = (state.round.target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    const int hero_draws_left = c.hero_draws_left =
        (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm = c.hero_draws_norm =
        clampf(fdiv_exact(static_cast<float>(hero_draws_left), 18.0F), 0.0F, 1.0F);

    // 2. Seat tokens 34..37: cols 61..111.
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int row = kTileTypes + rel;
        const int p = (actor + rel) % kPlayers;
        const float ts_norm = clampf(static_cast<float>(seat_tsumo_streak[p]) / 18.0F, 0.0F, 1.0F);
        const float pc_norm =
            clampf(static_cast<float>(seat_post_call_streak[p]) / 18.0F, 0.0F, 1.0F);
        put(row, 61, ts_norm);
        put(row, 62, pc_norm);
        put(row, 63, clampf(static_cast<float>(seat_post_riichi_push[p]) / 6.0F, 0.0F, 1.0F));
        put(row, 64, clampf(static_cast<float>(seat_red5_disc_cnt[p]) / 3.0F, 0.0F, 1.0F));

        // Cols 65..88: 4 compact melds x 6 features {kind, suit, rank, has_aka5, from_rel, is_outside}.
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        int yakuhai_melds = 0;
        int dw_yakuhai_han = 0;
        bool tanyao_possible = true;
        int suit_mask = 0;
        bool has_honor_meld = false;
        int n_chi = 0;
        int n_pon_kan = 0;
        int chi_pos_sum = 0;
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mc || meld_is_empty(state.players.melds[p][m])) {
                continue;
            }
            const u16 mw = state.players.melds[p][m];
            const int tf = meld_target_type(mw);
            const bool is_chi_m = meld_is_chi(mw);
            const float kind_v = is_chi_m
                ? 0.25F
                : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool has_red = meld_contains_red(mw);
            const int src = meld_src(mw);
            const bool out_m = meld_has_outside(mw);
            put(row, c0 + 0, kind_v);
            put(row, c0 + 1, static_cast<float>(suit) / 3.0F);
            put(row, c0 + 2, static_cast<float>(rank) / 8.0F);
            put(row, c0 + 3, has_red ? 1.0F : 0.0F);
            put(row, c0 + 4, static_cast<float>(src) / 3.0F);
            put(row, c0 + 5, out_m ? 1.0F : 0.0F);
            if (out_m) {
                tanyao_possible = false;
            }
            if (suit < 3) {
                suit_mask |= (1 << suit);
            } else {
                has_honor_meld = true;
            }
            if (is_chi_m) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pon_kan;
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == round_wind || (tf - 27) == p_sw))) {
                ++yakuhai_melds;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yakuhai_han;
            } else if (tf >= 27 && tf < 31) {
                if ((tf - 27) == round_wind) {
                    ++dw_yakuhai_han;
                }
                if ((tf - 27) == p_sw) {
                    ++dw_yakuhai_han;
                }
            }
        }
        // Cols 89..95: open-yaku indicators.
        put(row, 89, clampf(static_cast<float>(yakuhai_melds) * 0.25F, 0.0F, 1.0F));
        put(row, 90, (mc > 0 && tanyao_possible) ? 1.0F : 0.0F);
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        put(row, 91, (mc > 0 && n_suits == 1) ? 1.0F : 0.0F);
        put(row,
            92,
            (mc > 0 && n_suits == 1 && yakuhai_melds == 0 && !tanyao_possible) ? 1.0F : 0.0F);
        put(row, 93, clampf(static_cast<float>(mc) * 0.25F, 0.0F, 1.0F));
        put(row, 94, state.players.riichi[p] ? 1.0F : 0.0F);
        put(row, 95, state.players.is_hand_concealed[p] ? 1.0F : 0.0F);

        // Shared open-flush / toitoi signals for both Hero (rel==0) and Opponents (rel>=1).
        const int omc = open_mc[p];
        const int dcp = static_cast<int>(state.players.discard_counts[p]);
        const int suited_discs = suit_disc_cnt[p][0] + suit_disc_cnt[p][1] + suit_disc_cnt[p][2];
        float other_suit_ratio = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            int keep_cnt = 0;
            if (n_suits == 1) {
                const int ts = ((suit_mask & 1) != 0) ? 0 : (((suit_mask & 2) != 0) ? 1 : 2);
                keep_cnt = suit_disc_cnt[p][ts];
            } else {
                keep_cnt = suit_disc_cnt[p][0];
                if (suit_disc_cnt[p][1] < keep_cnt) {
                    keep_cnt = suit_disc_cnt[p][1];
                }
                if (suit_disc_cnt[p][2] < keep_cnt) {
                    keep_cnt = suit_disc_cnt[p][2];
                }
            }
            other_suit_ratio =
                fdiv_exact(static_cast<float>(suited_discs - keep_cnt), static_cast<float>(dcp));
        }
        const float chinitsu_sig =
            ((omc >= 2 && n_suits == 1 && !has_honor_meld) ||
             (omc >= 1 && n_suits == 1 && !has_honor_meld && other_suit_ratio >= 0.70F))
            ? 1.0F
            : 0.0F;
        const float honitsu_sig =
            ((omc >= 2 && n_suits == 1 && has_honor_meld) ||
             (omc >= 1 && has_honor_meld && n_suits <= 1 && other_suit_ratio >= 0.65F))
            ? 1.0F
            : 0.0F;
        const float toitoi_sig =
            (omc >= 1 && n_chi == 0 && (omc >= 2 || n_pon_kan >= 1)) ? 1.0F : 0.0F;
        const float pc_tsumo_norm = omc > 0
            ? clampf(fdiv_exact(static_cast<float>(pc_tsumo_streak[p]), 12.0F), 0.0F, 1.0F)
            : 0.0F;
        const float dw_yak_norm = clampf(static_cast<float>(dw_yakuhai_han) * 0.25F, 0.0F, 1.0F);

        if (rel == 0) {
            // Hero Seat Row 34 cols 96..111.
            const int hrk =
                v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, actor);
            float gap_ahead = 0.0F;
            float gap_behind = 0.0F;
            for (int q = 0; q < kPlayers; ++q) {
                const int qr =
                    v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, q);
                if (hrk > 0 && qr == hrk - 1) {
                    gap_ahead = clampf(
                        fdiv_exact(
                            static_cast<float>(state.round.score[q] - state.round.score[actor]),
                            300.0F
                        ),
                        0.0F,
                        1.0F
                    );
                }
                if (hrk < 3 && qr == hrk + 1) {
                    gap_behind = clampf(
                        fdiv_exact(
                            static_cast<float>(state.round.score[actor] - state.round.score[q]),
                            300.0F
                        ),
                        0.0F,
                        1.0F
                    );
                }
            }
            const float hero_live_w = clampf(
                v72_detail::bf16_bits_to_float(base64[38 * kTokenWidthV71 + 55]),
                0.0F,
                1.0F
            );
            const bool hero_fur = (base64[34 * kTokenWidthV71 + 53] != 0U) ||
                (base64[34 * kTokenWidthV71 + 54] != 0U) ||
                (base64[34 * kTokenWidthV71 + 55] != 0U);
            put(row, 96, hero_draws_norm);
            put(row, 97, fdiv_exact(static_cast<float>(hrk), 3.0F));
            put(row, 98, gap_ahead);
            put(row, 99, gap_behind);
            put(row, 100, hero_live_w);
            put(row, 101, pc_tsumo_norm);
            put(row, 102, dw_yak_norm);
            put(row, 103, chinitsu_sig);
            put(row, 104, honitsu_sig);
            put(row, 105, toitoi_sig);
            put(row, 106, hero_is_tenpai_now ? 1.0F : 0.0F);
            put(row, 107, hero_fur ? 1.0F : 0.0F);
        } else {
            // Opponent Seat Rows 35..37 cols 96..111.
            const int o = rel - 1;
            const auto sl = v72_detail::compute_score_ladder(
                state.round.score,
                state.round.init_wind,
                dealer,
                static_cast<int>(state.round.kyotaku),
                static_cast<int>(state.round.honba),
                actor,
                p
            );
            put(row, 96, fdiv_exact(static_cast<float>(sl.by_direct_ron), 13.0F));
            put(row, 97, fdiv_exact(static_cast<float>(sl.by_other_ron), 13.0F));
            put(row, 98, fdiv_exact(static_cast<float>(sl.by_tsumo), 13.0F));
            put(row, 99, fdiv_exact(static_cast<float>(sl.passed_by_ron), 13.0F));
            put(row, 100, fdiv_exact(static_cast<float>(sl.passed_by_tsumo), 13.0F));

            const int rslot = riichi_disc_slot[p];
            const bool r_ok = state.players.riichi[p] && rslot >= 0;
            put(row,
                101,
                r_ok ? clampf(fdiv_exact(static_cast<float>(rslot + 1), 18.0F), 0.0F, 1.0F) : 0.0F);
            put(row,
                102,
                r_ok ? (river_is_tsumogiri(state.players.river[p][rslot]) ? -1.0F : 1.0F) : 0.0F);
            put(row,
                103,
                (state.players.riichi[p] && riichi_step[p] >= 0)
                    ? clampf(
                          fdiv_exact(static_cast<float>(c.rstep - riichi_step[p]), 72.0F),
                          0.0F,
                          1.0F
                      )
                    : 0.0F);
            const int gcnt = v72_detail::popcnt64_v72(genbutsu_full[o] & 0x3FFFFFFFFULL);
            put(row, 104, fdiv_exact(static_cast<float>(gcnt), 34.0F));
            put(row, 105, pc_tsumo_norm);
            put(row, 106, dw_yak_norm);
            put(row, 107, chinitsu_sig);
            put(row, 108, honitsu_sig);
            put(row, 109, toitoi_sig);
            put(row,
                110,
                n_chi > 0
                    ? fdiv_exact(static_cast<float>(chi_pos_sum), 3.0F * static_cast<float>(n_chi))
                    : 0.0F);
            put(row, 111, (omc > 0 && has_pf_ted[p] != 0U) ? 1.0F : 0.0F);
        }
    }
}

}  // namespace mahcu
