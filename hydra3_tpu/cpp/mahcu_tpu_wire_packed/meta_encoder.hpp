#pragma once
#include "tile_words_encoder.hpp"

namespace hydra3::tpu_host {

namespace tok_packed_detail {

inline void encode_meta_match_row(
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    const RiverHistPacked& rh,
    bool public_view,
    const int order[kPlayers],
    const int rank_of[kPlayers],
    float hero_draws_norm,
    u16* m
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const int actor = ctx.actor;
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int rlim = static_cast<int>(state.round.round_limit);
    const int wall_rem =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    int tot_kan = 0;
    int p_kan = 0;
    int tot_meld = 0;
    int n_riichi = 0;
    int n_open_callers = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(state.players.n_kan[p]);
        p_kan += state.players.n_kan[p] > 0 ? 1 : 0;
        tot_meld += static_cast<int>(state.players.meld_counts[p]);
        n_riichi += state.players.riichi[p] ? 1 : 0;
        n_open_callers += rh.open_mc[p] > 0 ? 1 : 0;
    }
    int doras_seen = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        doras_seen += static_cast<int>(ctx.tiles_seen[f]) * static_cast<int>(ctx.dora_mult[f]);
    }
    for (int r = 0; r < 3; ++r) {
        doras_seen += (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(r)) & 1U) ? 1 : 0;
    }
    const int actor_pts = state.round.score[actor] * 100;
    const int s1_pts = state.round.score[order[0]] * 100;
    const int s4_pts = state.round.score[order[3]] * 100;
    const int ar = rank_of[actor] - 1;
    const int s_abv = ar > 0 ? state.round.score[order[ar - 1]] * 100 : actor_pts;
    const int s_blw = ar < 3 ? state.round.score[order[ar + 1]] * 100 : actor_pts;
    const int tbonus = static_cast<int>(state.round.kyotaku) * 1000 + state.round.honba * 300;
    const bool is_dlr = actor == dealer;

    m[round_wind < 2 ? round_wind : 2] = kBf16One;
    m[3 + (round_idx & 3)] = kBf16One;
    m[7] = bf16(clampf(fdiv_exact(flt(round_idx), flt(rlim > 0 ? rlim : 1)), 0.0F, 1.5F));
    m[8] = bf16_b(rlim >= 7);
    m[9] = bf16_b(round_idx == rlim);
    m[10] = bf16_b(round_idx > rlim);
    m[11] = bf16_b(round_idx >= rlim + 4);
    m[12] = bf16(clampf(flt(state.round.honba) * 0.125F, 0.0F, 2.0F));
    m[13] = bf16(clampf(flt(state.round.kyotaku) * 0.25F, 0.0F, 2.5F));
    m[14] = bf16(clampf(flt(tbonus) * (1.0F / 4096.0F), 0.0F, 4.0F));
    m[15] = bf16(fdiv_exact(flt(wall_rem), 70.0F));
    m[16] = bf16_b(wall_rem < 4);
    m[17] = bf16_b(wall_rem == 0 && !state.round.can_after_kan);
    m[18] = bf16_b(state.round.can_after_kan != 0);
    m[19] = bf16_b(tot_meld == 0 && state.players.discard_counts[actor] == 0 && wall_rem >= 66);
    m[20] = bf16(flt(tot_kan) * 0.25F);
    m[21] = bf16_b(tot_kan == 4 && p_kan >= 2);
    if (ctx.active) {
        const int ph =
            (ctx.is_discard_node || (!public_view && state.legal_action_mask[kActionTsumo] != 0U))
            ? 22
            : (state.round.kan_declared ? 24 : 23);
        m[ph] = kBf16One;
    }
    m[25] = bf16(flt(n_riichi) * 0.25F);
    m[26] = bf16(fdiv_exact(flt(ctx.dora_count), 5.0F));
    m[27] = bf16(clampf(fdiv_exact(flt(ctx.dora_count * 4 + 3 - doras_seen), 23.0F), 0.0F, 1.0F));
    m[28] = bf16(clampf(flt(actor_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
    m[29] = bf16(clampf(flt(actor_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
    m[30] = bf16(clampf(flt(s1_pts - 30000) * (1.0F / 8192.0F), -3.0F, 6.0F));
    m[31] = bf16_b(s1_pts >= 30000);
    m[32] = bf16(clampf(flt(s4_pts) * (1.0F / 8192.0F), -1.0F, 3.0F));
    m[33] = bf16(clampf(flt(s1_pts - s4_pts) * (1.0F / 32768.0F), 0.0F, 3.0F));
    m[34] = bf16(clampf(flt(s1_pts - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[35] = bf16(clampf(flt(s1_pts - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[36] = bf16(clampf(flt(s_abv - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[37] = bf16(clampf(flt(s_abv - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[38] = bf16(clampf(flt(actor_pts - s_blw) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[39] = bf16(clampf(flt(actor_pts - s_blw) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[40] = bf16(clampf(flt(actor_pts - s4_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[41] = bf16(clampf(flt(actor_pts - s4_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[42] = bf16_b(ar > 0 && (s_abv - actor_pts) <= 1000 + tbonus);
    m[43] = bf16_b(ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 12000 : 8000) + tbonus);
    m[44] = bf16_b(ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 18000 : 12000) + tbonus);
    m[45] = bf16_b(ar < 3 && (actor_pts - s4_pts) <= 8000);
    if (!public_view) {
        m[46 + clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1] = kBf16One;
        m[54] = bf16(fmin_f32(1.5F, flt(sh.max_best_ukeire) * (1.0F / 32.0F)));
        m[55] = bf16(fmin_f32(1.5F, flt(sh.best_tenpai_wait_live) * (1.0F / 16.0F)));
        m[56] = bf16_b(ctx.is_discard_node && sh.riichi_tenpai_mask != 0ULL);
        m[57] = bf16_b(ctx.is_discard_node && sh.has_clean_tenpai != 0U);
    }
    const int target = static_cast<int>(state.round.target);
    m[58] = bf16_b(!ctx.is_discard_node && ctx.active && target >= 0 && is_red_tile_id(target));
    m[59] = bf16_b(rules.enable_kiriage_mangan);
    m[60] = bf16_b(rules.enable_west_round);
    m[61] = bf16_b(rules.enable_tobi);
    m[62] = bf16_b(rules.enable_agariyame);
    m[63] = bf16_b(public_view);

    float rv12[kRuleVector12Width];
    float rv5[kRuleVectorExt5Width];
    encode_rule_vector_12(rules, meta.rule_meta, rv12);
    encode_rule_vector_ext5(rules, rv5);
    for (int i = 0; i < kRuleVector12Width; ++i) {
        m[64 + i] = bf16(rv12[i]);
    }
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        m[76 + i] = bf16(rv5[i]);
    }
    m[81 + clamp_int(meta.lambda_id, 0, kLambdaChoicesV72 - 1)] = kBf16One;
    m[86] = bf16(clampf(meta.lambda_val / 12.0F, 0.0F, 1.5F));
    m[87] = bf16(meta.rule_meta.era_year_norm);
    m[88] = bf16(meta.rule_meta.lobby_skill_tier);
    m[89] = bf16(flt(wall_rem) / 70.0F);
    m[90] = bf16(clampf(flt(state.round.kyotaku) / 8.0F, 0.0F, 1.0F));

    int max_opp_omc = 0;
    int opp_rii_cnt = 0;
    int min_opp_rt = 999;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        max_opp_omc = std::max(max_opp_omc, rh.open_mc[op]);
        if (state.players.riichi[op]) {
            ++opp_rii_cnt;
            if (ctx.riichi_disc_slot[op] >= 0 && ctx.riichi_disc_slot[op] < min_opp_rt) {
                min_opp_rt = ctx.riichi_disc_slot[op];
            }
        }
    }
    const i32 sc0 = state.round.score[order[0]];
    const i32 sc1 = state.round.score[order[1]];
    const i32 sc2 = state.round.score[order[2]];
    const i32 sc3 = state.round.score[order[3]];
    m[96] = bf16(hero_draws_norm);
    m[97] = bf16_b(rules.enable_west_round && round_idx >= 7 && sc0 < 300);
    m[98] = bf16_b(rules.enable_agariyame && round_idx >= 7 && (rank_of[dealer] - 1) == 0);
    m[99] = bf16(flt(n_open_callers) * 0.25F);
    m[100] = bf16(clampf(flt(max_opp_omc) * 0.25F, 0.0F, 1.0F));
    m[101] = bf16(fdiv_exact(flt(opp_rii_cnt), 3.0F));
    m[102] = bf16_b(opp_rii_cnt > 0);
    m[103] = min_opp_rt < 999 ? bf16(clampf(fdiv_exact(flt(min_opp_rt + 1), 18.0F), 0.0F, 1.0F))
                              : kBf16Zero;
    m[104] = bf16_b(state.round.kan_declared != 0 || state.round.can_after_kan != 0);
    m[105] = bf16(clampf(flt(tot_kan) * 0.25F, 0.0F, 1.0F));
    m[106] = bf16(clampf(fdiv_exact(flt(sc0 - sc3), 300.0F), 0.0F, 2.0F));
    m[107] = bf16_b(round_idx >= 7);
    m[108] = bf16_b(round_idx >= 4);
    m[109] = bf16_b(round_idx >= 7 && (sc2 - sc3) <= 80);
    m[110] = bf16_b(round_idx >= 7 && (sc0 - sc1) <= 80);
}

inline void encode_meta_v72_seats(
    const State& state,
    const v71_detail::ContextV71& ctx,
    const RiverHistPacked& rh,
    bool hero_is_tenpai_now,
    const int order[kPlayers],
    const int rank_of[kPlayers],
    float hero_draws_norm,
    u16* meta_u16,
    v72_detail::ScoreLadderGrades sl_opp_out[3]
) noexcept {
    using namespace v71_detail;
    const int actor = ctx.actor;
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    const int ar = rank_of[actor] - 1;

    for (int rel = 0; rel < kPlayers; ++rel) {
        u16* const r = meta_u16 + static_cast<std::size_t>(rel) * kTpuTokenWidthV72;
        const int p = (actor + rel) & 3;
        r[61] = bf16(clampf(flt(rh.seat_tsumo_streak[p]) / 18.0F, 0.0F, 1.0F));
        r[62] = bf16(clampf(flt(rh.seat_post_call_streak[p]) / 18.0F, 0.0F, 1.0F));
        r[63] = bf16(clampf(flt(rh.seat_post_riichi_push[p]) / 6.0F, 0.0F, 1.0F));
        r[64] = bf16(clampf(flt(rh.seat_red5_disc_cnt[p]) / 3.0F, 0.0F, 1.0F));

        const int mc = static_cast<int>(state.players.meld_counts[p]);
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        int yak_m = 0;
        int dw_yak = 0;
        bool tanyao_ok = true;
        int suit_mask = 0;
        bool has_hon_m = false;
        int n_chi = 0;
        int n_pk = 0;
        int chi_pos_sum = 0;
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const bool is_cm = meld_is_chi(mw);
            const float kind_v =
                is_cm ? 0.25F : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool out_m = meld_has_outside(mw);
            const int c0 = 65 + m * 6;
            r[c0 + 0] = bf16(kind_v);
            r[c0 + 1] = bf16(flt(suit) / 3.0F);
            r[c0 + 2] = bf16(flt(rank) / 8.0F);
            r[c0 + 3] = bf16_b(meld_contains_red(mw));
            r[c0 + 4] = bf16(flt(meld_src(mw)) / 3.0F);
            r[c0 + 5] = bf16_b(out_m);
            tanyao_ok = tanyao_ok && !out_m;
            if (suit < 3) {
                suit_mask |= (1 << suit);
            } else {
                has_hon_m = true;
            }
            if (is_cm) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pk;
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == round_wind || (tf - 27) == p_sw))) {
                ++yak_m;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yak;
            } else if (tf >= 27 && tf < 31) {
                dw_yak +=
                    static_cast<int>((tf - 27) == round_wind) + static_cast<int>((tf - 27) == p_sw);
            }
        }
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        r[89] = bf16(clampf(flt(yak_m) * 0.25F, 0.0F, 1.0F));
        r[90] = bf16_b(mc > 0 && tanyao_ok);
        r[91] = bf16_b(mc > 0 && n_suits == 1);
        r[92] = bf16_b(mc > 0 && n_suits == 1 && yak_m == 0 && !tanyao_ok);
        r[93] = bf16(clampf(flt(mc) * 0.25F, 0.0F, 1.0F));
        r[94] = bf16_b(state.players.riichi[p] != 0);
        r[95] = bf16_b(state.players.is_hand_concealed[p] != 0);

        const int omc = rh.open_mc[p];
        const int dcp = static_cast<int>(state.players.discard_counts[p]);
        const int s_discs =
            ctx.suit_disc_cnt[p][0] + ctx.suit_disc_cnt[p][1] + ctx.suit_disc_cnt[p][2];
        float other_r = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            const int keep = (n_suits == 1)
                ? ctx.suit_disc_cnt[p]
                                   [((suit_mask & 1) != 0) ? 0 : (((suit_mask & 2) != 0) ? 1 : 2)]
                : std::min(
                      {ctx.suit_disc_cnt[p][0], ctx.suit_disc_cnt[p][1], ctx.suit_disc_cnt[p][2]}
                  );
            other_r = fdiv_exact(flt(s_discs - keep), flt(dcp));
        }
        const bool chin = (omc >= 2 && n_suits == 1 && !has_hon_m) ||
            (omc >= 1 && n_suits == 1 && !has_hon_m && other_r >= 0.70F);
        const bool hon = (omc >= 2 && n_suits == 1 && has_hon_m) ||
            (omc >= 1 && has_hon_m && n_suits <= 1 && other_r >= 0.65F);
        const bool toi = omc >= 1 && n_chi == 0 && (omc >= 2 || n_pk >= 1);
        const float pc_n =
            omc > 0 ? clampf(fdiv_exact(flt(rh.pc_tsumo_streak[p]), 12.0F), 0.0F, 1.0F) : 0.0F;
        const float dw_y = clampf(flt(dw_yak) * 0.25F, 0.0F, 1.0F);

        if (rel == 0) {
            const int d_a =
                ar > 0 ? (state.round.score[order[ar - 1]] - state.round.score[actor]) : 0;
            const int d_b =
                ar < 3 ? (state.round.score[actor] - state.round.score[order[ar + 1]]) : 0;
            const float h_lw = clampf(
                v72_detail::bf16_bits_to_float(meta_u16[4 * kTpuTokenWidthV72 + 55]),
                0.0F,
                1.0F
            );
            r[96] = bf16(hero_draws_norm);
            r[97] = bf16(fdiv_exact(flt(ar), 3.0F));
            r[98] = ar > 0 ? bf16(clampf(fdiv_exact(flt(d_a), 300.0F), 0.0F, 1.0F)) : kBf16Zero;
            r[99] = ar < 3 ? bf16(clampf(fdiv_exact(flt(d_b), 300.0F), 0.0F, 1.0F)) : kBf16Zero;
            r[100] = bf16(h_lw);
            r[101] = bf16(pc_n);
            r[102] = bf16(dw_y);
            r[103] = bf16_b(chin);
            r[104] = bf16_b(hon);
            r[105] = bf16_b(toi);
            r[106] = bf16_b(hero_is_tenpai_now);
            r[107] = bf16_b((meta_u16[53] != 0U) || (meta_u16[54] != 0U) || (meta_u16[55] != 0U));
        } else {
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
            sl_opp_out[o] = sl;
            r[96] = bf16(fdiv_exact(flt(sl.by_direct_ron), 13.0F));
            r[97] = bf16(fdiv_exact(flt(sl.by_other_ron), 13.0F));
            r[98] = bf16(fdiv_exact(flt(sl.by_tsumo), 13.0F));
            r[99] = bf16(fdiv_exact(flt(sl.passed_by_ron), 13.0F));
            r[100] = bf16(fdiv_exact(flt(sl.passed_by_tsumo), 13.0F));
            const int rslot = ctx.riichi_disc_slot[p];
            const bool r_ok = state.players.riichi[p] && rslot >= 0;
            r[101] = r_ok ? bf16(clampf(fdiv_exact(flt(rslot + 1), 18.0F), 0.0F, 1.0F)) : kBf16Zero;
            r[102] = r_ok ? bf16(river_is_tsumogiri(state.players.river[p][rslot]) ? -1.0F : 1.0F)
                          : kBf16Zero;
            const bool r_st = state.players.riichi[p] && rh.riichi_step[p] >= 0;
            r[103] = r_st
                ? bf16(clampf(fdiv_exact(flt(rh.rstep - rh.riichi_step[p]), 72.0F), 0.0F, 1.0F))
                : kBf16Zero;
            const int gcnt = v72_detail::popcnt64_v72(rh.genbutsu_full[o] & kMask34);
            r[104] = bf16(fdiv_exact(flt(gcnt), 34.0F));
            r[105] = bf16(pc_n);
            r[106] = bf16(dw_y);
            r[107] = bf16_b(chin);
            r[108] = bf16_b(hon);
            r[109] = bf16_b(toi);
            r[110] = n_chi > 0 ? bf16(fdiv_exact(flt(chi_pos_sum), 3.0F * flt(n_chi))) : kBf16Zero;
            r[111] = bf16_b(omc > 0 && rh.has_pf_ted[p] != 0U);
        }
    }
}

}  // namespace tok_packed_detail

}  // namespace hydra3::tpu_host
