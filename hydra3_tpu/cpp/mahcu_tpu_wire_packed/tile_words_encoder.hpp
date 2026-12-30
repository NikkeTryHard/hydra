#pragma once
#include "river_scan.hpp"

namespace hydra3::tpu_host {

namespace tok_packed_detail {

inline void encode_tile_words_0_to_108(
    const State& state,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    const RiverHistPacked& rh,
    const int seen[kTileTypes],
    u64 dora_mask,
    bool public_view,
    bool want_v8_opp_danger,
    u32* out_tok_tile_u32,
    TilePassOut& tpo
) noexcept {
    using namespace token_wire_detail;
    const int actor = ctx.actor;
    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    const int actor_sw = static_cast<int>(state.round.seat_wind[actor]);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const int target_face = tile_face(target);
    const int s0 = actor;
    const int s1 = (actor + 1) & 3;
    const int s2 = (actor + 2) & 3;
    const int s3 = (actor + 3) & 3;
    const int dc0 = static_cast<int>(state.players.discard_counts[s0]);
    const int dc1 = static_cast<int>(state.players.discard_counts[s1]);
    const int dc2 = static_cast<int>(state.players.discard_counts[s2]);
    const int dc3 = static_cast<int>(state.players.discard_counts[s3]);

    for (int f = 0; f < kTileTypes; ++f) {
        const u64 fbit = 1ULL << static_cast<u32>(f);
        const int hc = public_view ? 0 : static_cast<int>(state.players.hand[actor][f]);
        const bool own_red = !public_view && is_five_face(f) &&
            (((ctx.own_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U);
        const bool drawn_f = ctx.drawn_present && ctx.drawn_face == f;
        const bool pub_red =
            is_five_face(f) && (((ctx.pub_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U);
        const u32 yak = (f >= 31) ? 1U
                                  : ((f >= 27) ? (static_cast<u32>((f - 27) == round_wind) +
                                                  static_cast<u32>((f - 27) == actor_sw))
                                               : 0U);
        const bool disc_legal = !public_view && ctx.active &&
            (state.legal_action_mask[f] != 0U ||
             (is_five_face(f) && state.legal_action_mask[red_tile(f)] != 0U) ||
             (drawn_f && state.legal_action_mask[kActionTsumogiri] != 0U));
        const bool held_disc = !public_view && ctx.is_discard_node && hc > 0;
        const bool c16 = !public_view && ((sh.is_own_wait_mask & fbit) != 0ULL);
        const bool c23 = held_disc && ((sh.riichi_tenpai_mask & fbit) != 0ULL);
        const u32 c18 = held_disc ? static_cast<u32>(clamp_int(7 - sh.d_min[f], 0, 7)) : 0U;
        if (c16 || c18 == 7U) {
            tpo.hero_is_tenpai_now = true;
        }
        if (c23) {
            tpo.tenpai_disc_mask |= fbit;
        }
        if (c16) {
            tpo.own_wait_mask |= fbit;
        }

        const u32 w0 = 1U | (static_cast<u32>(seen[f]) << 1U) |
            (static_cast<u32>(held_disc ? sh.ukeire_live[f] : 0U) << 4U) | (c18 << 12U) |
            bit_u(c16, 15U) | bit_u(held_disc && sh.d_min[f] == sh.min_d_sh, 16U) |
            bit_u(rh.opp_post_call_disc[0][f] != 0U, 17U) |
            bit_u(rh.opp_post_call_disc[1][f] != 0U, 18U) |
            bit_u(rh.opp_post_call_disc[2][f] != 0U, 19U) |
            (static_cast<u32>(clamp_int(hc, 0, 4)) << 20U) |
            (static_cast<u32>(clamp_int(ctx.dora_mult[f], 0, 5)) << 23U) |
            (static_cast<u32>(clamp_int(ctx.dora_ind_cnt[f], 0, 5)) << 26U) | (yak << 29U) |
            bit_u(own_red, 31U);

        const bool max_uke = held_disc && sh.d_min[f] == sh.min_d_sh && sh.max_best_ukeire > 0U &&
            sh.ukeire_live[f] == sh.max_best_ukeire;
        const u32 w1 = bit_u(drawn_f, 0U) | bit_u(drawn_f && ctx.drawn_red, 1U) |
            bit_u(pub_red, 2U) |
            bit_u(!ctx.is_discard_node && ctx.active && target >= 0 && target_face == f, 3U) |
            bit_u(held_disc && !disc_legal, 4U) |
            bit_u((ctx.own_disc_mask[actor] & fbit) != 0ULL, 5U) | bit_u(disc_legal, 6U) |
            bit_u(!public_view && ((sh.is_effective_mask & fbit) != 0ULL), 7U) | bit_u(c23, 8U) |
            bit_u(max_uke, 9U) |
            bit_u(held_disc && ((sh.disc_tenpai_furiten_mask & fbit) != 0ULL), 10U) |
            bit_u((ctx.genbutsu[s1] & fbit) != 0ULL, 11U) |
            bit_u(ctx.riichi_decl_face[s1] == f, 12U) | bit_u(ctx.last_tedashi_face[s1] == f, 13U) |
            bit_u((ctx.genbutsu[s2] & fbit) != 0ULL, 14U) |
            bit_u(ctx.riichi_decl_face[s2] == f, 15U) | bit_u(ctx.last_tedashi_face[s2] == f, 16U) |
            bit_u((ctx.genbutsu[s3] & fbit) != 0ULL, 17U) |
            bit_u(ctx.riichi_decl_face[s3] == f, 18U) | bit_u(ctx.last_tedashi_face[s3] == f, 19U) |
            bit_u((ctx.meld_kind_flags[f] & 1U) != 0U, 20U) |
            bit_u((ctx.meld_kind_flags[f] & 2U) != 0U, 21U) |
            bit_u((ctx.meld_kind_flags[f] & 4U) != 0U, 22U) |
            bit_u((ctx.meld_kind_flags[f] & 8U) != 0U, 23U) | bit_u(ctx.meld_was_called[f], 24U) |
            bit_u(ctx.meld_called_tsumo[f], 25U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s0)) & 1U) != 0U, 26U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s1)) & 1U) != 0U, 27U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s2)) & 1U) != 0U, 28U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s3)) & 1U) != 0U, 29U) |
            bit_u(rh.opp_disc_red5[0][f] != 0U, 30U) | bit_u(rh.opp_disc_red5[1][f] != 0U, 31U);

        bool no_ch = false;
        bool one_ch = false;
        u32 pf_cnt = 0U;
        if (f < 27) {
            const int r = f % 9;
            if (r <= 2 || r >= 6) {
                int k_min = 4;
                if (r >= 2) {
                    k_min = std::min(k_min, std::max(seen[f - 2], seen[f - 1]));
                }
                if (r >= 1 && r <= 7) {
                    k_min = std::min(k_min, std::max(seen[f - 1], seen[f + 1]));
                }
                if (r <= 6) {
                    k_min = std::min(k_min, std::max(seen[f + 1], seen[f + 2]));
                }
                no_ch = (k_min >= 4);
                one_ch = (k_min == 3);
            }
            u64 adj_m = 0ULL;
            if (r >= 2) {
                adj_m |= 1ULL << static_cast<u32>(f - 2);
            }
            if (r >= 1) {
                adj_m |= 1ULL << static_cast<u32>(f - 1);
            }
            if (r <= 7) {
                adj_m |= 1ULL << static_cast<u32>(f + 1);
            }
            if (r <= 6) {
                adj_m |= 1ULL << static_cast<u32>(f + 2);
            }
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (rh.open_mc[op] > 0 && (rh.pf_ted_mask[op] & adj_m) != 0ULL) {
                    ++pf_cnt;
                }
            }
        }

        const u32 c19 = held_disc ? static_cast<u32>(clamp_int(7 - sh.d_norm[f], 0, 7)) : 0U;
        const u32 c20 = (held_disc && actor_mc == 0)
            ? static_cast<u32>(clamp_int(7 - sh.d_pairs[f], 0, 7))
            : 0U;
        const u32 c21 =
            (held_disc && actor_mc == 0) ? static_cast<u32>(clamp_int(7 - sh.d_orph[f], 0, 7)) : 0U;
        const u32 c25 = held_disc ? static_cast<u32>(clamp_int(sh.ukeire_kinds[f], 0, 16)) : 0U;
        u32 w2 = bit_u(rh.opp_disc_red5[2][f] != 0U, 0U) |
            bit_u((rh.passed_mask[0] & fbit) != 0ULL, 7U) |
            bit_u((rh.passed_mask[1] & fbit) != 0ULL, 8U) |
            bit_u((rh.passed_mask[2] & fbit) != 0ULL, 9U) | bit_u(no_ch, 10U) | bit_u(one_ch, 11U) |
            bit_u((rh.early_soto_mask & fbit) != 0ULL, 12U) | (c19 << 15U) | (c20 << 18U) |
            (c21 << 21U) | (c25 << 24U) | (adj_kabe_q4(f, seen) << 29U);
        for (int o = 0; o < 3; ++o) {
            const int rf = rh.opp_riichi_decl_face[o];
            if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                const int rr = rf % 9;
                const int fr = f % 9;
                const int diff = fr - rr;
                if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                    w2 |= 1U << static_cast<u32>(1 + 2 * o);
                }
                if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                    w2 |= 1U << static_cast<u32>(2 + 2 * o);
                }
            }
        }

        u32 dprox = 0U;
        if ((dora_mask & fbit) != 0ULL) {
            dprox = 2U;
        } else if (f < 27) {
            const int r = f % 9;
            if ((r > 0 && ((dora_mask >> static_cast<u32>(f - 1)) & 1ULL) != 0ULL) ||
                (r < 8 && ((dora_mask >> static_cast<u32>(f + 1)) & 1ULL) != 0ULL)) {
                dprox = 1U;
            }
        }
        const u32 w3 = suji_code(ctx.genbutsu[s1], f) | (suji_code(ctx.genbutsu[s2], f) << 2U) |
            (suji_code(ctx.genbutsu[s3], f) << 4U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s0][f], 0, 4)) << 6U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s1][f], 0, 4)) << 9U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s2][f], 0, 4)) << 12U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s3][f], 0, 4)) << 15U) |
            (static_cast<u32>(clamp_int(rh.opp_disc_cnt[0][f], 0, 4)) << 18U) |
            (static_cast<u32>(clamp_int(rh.opp_disc_cnt[1][f], 0, 4)) << 21U) |
            (static_cast<u32>(clamp_int(rh.opp_disc_cnt[2][f], 0, 4)) << 24U) | (pf_cnt << 27U) |
            (dprox << 29U);

        const u32 uc0 = static_cast<u32>(
            clamp_int(rh.uncalled_pon_cnt[0][f] + rh.uncalled_chi_cnt[0][f], 0, 4)
        );
        const u32 uc1 = static_cast<u32>(
            clamp_int(rh.uncalled_pon_cnt[1][f] + rh.uncalled_chi_cnt[1][f], 0, 4)
        );
        const u32 uc2 = static_cast<u32>(
            clamp_int(rh.uncalled_pon_cnt[2][f] + rh.uncalled_chi_cnt[2][f], 0, 4)
        );
        const u32 c62 = held_disc ? static_cast<u32>(clamp_int(sh.ukeire_dora[f], 0, 16)) : 0U;
        const u32 w4 = static_cast<u32>(clamp_int(rh.opp_post_riichi_ted[0][f], 0, 4)) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_tsumo[0][f], 0, 4)) << 3U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_ted[1][f], 0, 4)) << 6U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_tsumo[1][f], 0, 4)) << 9U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_ted[2][f], 0, 4)) << 12U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_tsumo[2][f], 0, 4)) << 15U) |
            (uc0 << 18U) | (uc1 << 21U) | (uc2 << 24U) | (c62 << 27U);

        const auto fs_code = [&](int o) noexcept -> u32 {
            const int fs = rh.opp_first_slot[o][f];
            return (fs >= 0) ? static_cast<u32>(clamp_int(18 - fs, 0, 18)) : 0U;
        };
        const u32 w5 = fs_code(0) | (fs_code(1) << 5U) | (fs_code(2) << 10U) |
            (static_cast<u32>(rh.uncalled_rec_i[0][f]) << 15U) |
            (static_cast<u32>(rh.uncalled_rec_i[1][f]) << 20U) |
            (static_cast<u32>(rh.uncalled_rec_i[2][f]) << 25U);

        const u32 w6 = turn_recency_code(dc1, ctx.last_disc_slot[s1][f]) |
            (turn_recency_code(dc1, ctx.last_ted_slot[s1][f]) << 6U) |
            (turn_recency_code(dc2, ctx.last_disc_slot[s2][f]) << 12U) |
            (turn_recency_code(dc2, ctx.last_ted_slot[s2][f]) << 18U) |
            (turn_recency_code(dc3, ctx.last_disc_slot[s3][f]) << 24U);

        float max_suji_d = 0.0F;
        const bool stash_v8 = want_v8_opp_danger && (state.players.hand[actor][f] > 0);
        for (int o = 0; o < 3; ++o) {
            const bool opp_act = ((rh.active_threat_mask >> static_cast<u32>(o)) & 1U) != 0U;
            if (!opp_act && !stash_v8) {
                continue;
            }
            const float d = v8_opp_tile_suji_danger(f, rh.genbutsu_full[o], seen[f]);
            if (stash_v8) {
                tpo.opp_danger[o][f] = d;
            }
            if (opp_act && d > max_suji_d) {
                max_suji_d = d;
            }
        }
        tpo.tile_danger34[f] = max_suji_d;
        const u32 c60 = (ctx.meld_max_call_pos[f] > 0)
            ? static_cast<u32>(clamp_int(ctx.cur_step - ctx.meld_max_call_pos[f], 0, 255) + 1)
            : 0U;
        const u32 w7 = turn_recency_code(dc3, ctx.last_ted_slot[s3][f]) |
            (turn_recency_code(dc0, ctx.last_disc_slot[s0][f]) << 6U) | (c60 << 12U) |
            (col108_code(max_suji_d) << 21U);

        const u32 words[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
        for (int w = 0; w < 8; ++w) {
            out_tok_tile_u32[tok_tile_word_index(w, f)] = words[w];
        }
    }
}

inline void encode_meta_v71_seats(
    const State& state,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    bool public_view,
    const int rank_of[kPlayers],
    u16* meta_u16
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const int actor = ctx.actor;
    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    const int actor_pts = state.round.score[actor] * 100;
    const bool any_call = state.legal_action_mask[kActionPon] != 0U ||
        state.legal_action_mask[kActionPonRed] != 0U ||
        state.legal_action_mask[kActionOpenKan] != 0U ||
        any_action_legal(state, kActionChiL, kActionChiRRed) ||
        any_action_legal(state, kTileTypesWithRed, kActionTsumogiri - 1);
    bool any_rii = false;
    if (!public_view && ctx.active && state.legal_action_mask[kActionRiichi] != 0U) {
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            if (state.legal_action_mask[t37] != 0U &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL) {
                any_rii = true;
                break;
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (!any_rii && state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 &&
            ld < kTileTypesWithRed &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            any_rii = true;
        }
    }

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int seat = (actor + rel) & 3;
        u16* const r = meta_u16 + static_cast<std::size_t>(rel) * kTpuTokenWidthV72;
        const int s_pts = state.round.score[seat] * 100;
        const int dcnt = static_cast<int>(state.players.discard_counts[seat]);
        const int dden = dcnt > 0 ? dcnt : 1;
        r[rel] = kBf16One;
        r[4 + (static_cast<int>(state.round.seat_wind[seat]) & 3)] = kBf16One;
        r[8 + (static_cast<int>(state.round.init_wind[seat]) & 3)] = kBf16One;
        r[12] = bf16(clampf(fdiv_exact(flt(s_pts), 100000.0F), -0.5F, 1.5F));
        r[13] = bf16(clampf(flt(s_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        r[14] = bf16(clampf(flt(s_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        r[15] = bf16(clampf(flt(s_pts - actor_pts) * (1.0F / 8192.0F), -8.0F, 8.0F));
        r[16] = bf16(clampf(flt(s_pts - actor_pts) * (1.0F / 2048.0F), -1.0F, 1.0F));
        r[17] = bf16(clampf(flt(s_pts) * (1.0F / 8192.0F), -1.0F, 1.0F));
        r[18] = bf16_b(s_pts >= 30000);
        r[19] = bf16_b(s_pts < 1000);
        r[20 + (rank_of[seat] - 1)] = kBf16One;
        r[24] = bf16_b(rel != 0 && state.round.init_wind[seat] < state.round.init_wind[actor]);
        r[25] = bf16_b(static_cast<int>(state.round.seat_wind[seat]) == round_wind);
        r[26] = bf16_b(state.players.riichi[seat] != 0);
        r[27] = bf16_b(state.players.riichi_declared[seat] != 0);
        r[28] = bf16_b(state.players.double_riichi[seat] != 0);
        r[29] = bf16_b(state.players.ippatsu[seat] != 0);
        r[30] = bf16_b(ctx.riichi_tile_called[seat]);
        r[31] = bf16_b(state.players.is_hand_concealed[seat] != 0);
        r[32] = bf16(flt(state.players.meld_counts[seat]) * 0.25F);
        r[33] = bf16(flt(state.players.meld_counts[seat] - ctx.ankan_cnt[seat]) * 0.25F);
        r[34] = bf16(flt(state.players.n_kan[seat]) * 0.25F);
        r[35] = bf16(fmin_f32(2.0F, flt(ctx.doras_owned[seat]) * 0.125F));
        r[36] = bf16(fdiv_exact(flt(ctx.aka_owned[seat]), 3.0F));
        r[37] = bf16(fdiv_exact(flt(dcnt), 24.0F));
        r[38] = bf16(fdiv_exact(flt(ctx.tedashi_cnt[seat]), flt(dden)));
        if (state.players.riichi[seat] && ctx.riichi_disc_slot[seat] >= 0) {
            const int r_age = clamp_int(dcnt - 1 - ctx.riichi_disc_slot[seat], 0, 18);
            r[39] = bf16(fdiv_exact(flt(r_age), 18.0F));
        }
        r[40] = bf16_b(static_cast<int>(state.round.last_player) == seat);
        r[41] = bf16_b(ctx.last_disc_tedashi[seat]);
        r[42] = bf16_b(ctx.last_disc_dora[seat]);
        if (ctx.last_public[seat] > 0) {
            r[43] = kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_public[seat], 0, 255)];
        }
        if (ctx.last_call[seat] > 0) {
            r[44] = kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_call[seat], 0, 255)];
        }
        for (int g = 0; g < 4; ++g) {
            r[45 + g] = bf16(fdiv_exact(flt(ctx.suit_disc_cnt[seat][g]), flt(dden)));
        }
        r[49] = bf16_b(ctx.melds_all_tanyao[seat]);
        r[50] = bf16_b(ctx.melds_has_yakuhai[seat]);
        r[51] = bf16_b(ctx.melds_single_suit[seat]);
        if (rel != 0 && !public_view) {
            int gh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                if (((ctx.genbutsu[seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    gh += static_cast<int>(state.players.hand[actor][f]);
                }
            }
            r[52] = bf16(fdiv_exact(flt(gh), 14.0F));
        }
        if (rel == 0 && !public_view) {
            const bool fur_p = state.players.furiten_by_pass[actor] != 0;
            const bool act_r = state.players.riichi[actor] != 0;
            const bool can_win = state.legal_action_mask[kActionTsumo] != 0U ||
                state.legal_action_mask[kActionRon] != 0U;
            r[53] = bf16_b(state.players.furiten_by_discard[actor] != 0);
            r[54] = bf16_b(fur_p && !act_r);
            r[55] = bf16_b(fur_p && act_r);
            r[56] = bf16_b(ctx.active && can_win);
            r[57] = bf16_b(any_rii);
            r[58] = bf16_b(ctx.active && state.legal_action_mask[kActionKyuushu] != 0U);
            r[59] = bf16_b(ctx.active && any_call);
        }
        r[60] = bf16_b(ctx.nagashi_intact[seat]);
    }
}

}  // namespace tok_packed_detail

}  // namespace hydra3::tpu_host
