#pragma once

namespace mahcu {

inline void encode_actor_tokens_v71(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    bool public_view,
    u16* out_bf16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    ContextV71 ctx;
    prepare_context_v71(state, public_view, ctx);
    ShantenOutV71 sh;
    compute_shanten_v71_cpu(tables, state, ctx, public_view, sh);
    if (shanten_out_opt != nullptr) {
        *shanten_out_opt = sh;
    }

    auto put = [&](int row, int col, float v) {
        out_bf16[row * kTokenWidthV71 + col] = float_to_bfloat16_bits(v);
    };
    auto put_u16 = [&](int row, int col, u16 b) {
        out_bf16[row * kTokenWidthV71 + col] = b;
    };
    std::memset(out_bf16, 0, static_cast<std::size_t>(kTokenFloatsV71) * sizeof(u16));

    const int actor = ctx.actor;
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int actor_sw = static_cast<int>(state.round.seat_wind[actor]);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const int target_face = tile_face(target);

    for (int f = 0; f < kTileTypes; ++f) {
        const int hc = public_view ? 0 : static_cast<int>(state.players.hand[actor][f]);
        const bool own_red =
            !public_view && is_five_face(f) && ((ctx.own_red_mask >> static_cast<u32>(f / 9)) & 1U);
        const bool drawn_f = ctx.drawn_present && ctx.drawn_face == f;
        const int seen = static_cast<int>(ctx.tiles_seen[f]);
        const bool pub_red =
            is_five_face(f) && ((ctx.pub_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U;
        float yakuhai = 0.0F;
        if (f >= 31) {
            yakuhai = 0.5F;
        } else if (f >= 27) {
            const int w = f - 27;
            if (w == round_wind) {
                yakuhai += 0.5F;
            }
            if (w == actor_sw) {
                yakuhai += 0.5F;
            }
        }
        const bool disc_legal = !public_view && ctx.active &&
            (state.legal_action_mask[f] != 0U ||
             (is_five_face(f) && state.legal_action_mask[red_tile(f)] != 0U) ||
             (drawn_f && state.legal_action_mask[kActionTsumogiri] != 0U));
        const bool held_disc = !public_view && ctx.is_discard_node && hc > 0;

        put(f, 0, static_cast<float>(hc));
        put(f, 1, own_red ? 1.0F : 0.0F);
        put(f, 2, drawn_f ? 1.0F : 0.0F);
        put(f, 3, (drawn_f && ctx.drawn_red) ? 1.0F : 0.0F);
        put(f, 4, static_cast<float>(seen) * 0.25F);
        put(f, 5, static_cast<float>(4 - seen) * 0.25F);
        put(f, 6, pub_red ? 1.0F : 0.0F);
        put(f, 7, fmin_f32(1.25F, static_cast<float>(ctx.dora_mult[f]) * 0.25F));
        put(f, 8, static_cast<float>(ctx.dora_ind_cnt[f]) * 0.25F);
        put(f, 9, yakuhai);
        put(f,
            10,
            (!ctx.is_discard_node && ctx.active && target >= 0 && target_face == f) ? 1.0F : 0.0F);
        put(f, 11, (held_disc && !disc_legal) ? 1.0F : 0.0F);
        put(f, 12, seen == 4 ? 1.0F : 0.0F);
        put(f, 13, seen == 3 ? 1.0F : 0.0F);
        put(f,
            14,
            ((ctx.own_disc_mask[actor] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        put(f, 15, disc_legal ? 1.0F : 0.0F);
        put(f,
            16,
            (!public_view && ((sh.is_own_wait_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        put(f,
            17,
            (!public_view && ((sh.is_effective_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        if (held_disc) {
            const int bm = 7 - static_cast<int>(sh.d_min[f]);
            const int bn = 7 - static_cast<int>(sh.d_norm[f]);
            put(f, 18, fdiv_exact(static_cast<float>(bm > 0 ? bm : 0), 7.0F));
            put(f, 19, fdiv_exact(static_cast<float>(bn > 0 ? bn : 0), 7.0F));
            if (actor_mc == 0) {
                const int bp = 7 - static_cast<int>(sh.d_pairs[f]);
                const int bo = 7 - static_cast<int>(sh.d_orph[f]);
                put(f, 20, fdiv_exact(static_cast<float>(bp > 0 ? bp : 0), 7.0F));
                put(f, 21, fdiv_exact(static_cast<float>(bo > 0 ? bo : 0), 7.0F));
            }
            put(f, 22, sh.d_min[f] == sh.min_d_sh ? 1.0F : 0.0F);
            put(f,
                23,
                ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            put(f, 24, fmin_f32(1.5F, static_cast<float>(sh.ukeire_live[f]) * (1.0F / 32.0F)));
            put(f, 25, fmin_f32(1.0F, static_cast<float>(sh.ukeire_kinds[f]) * (1.0F / 16.0F)));
            put(f,
                26,
                (sh.d_min[f] == sh.min_d_sh && sh.max_best_ukeire > 0U &&
                 sh.ukeire_live[f] == sh.max_best_ukeire)
                    ? 1.0F
                    : 0.0F);
            put(f,
                27,
                ((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F
                                                                                      : 0.0F);
            put(f, 62, fmin_f32(2.0F, static_cast<float>(sh.ukeire_dora[f]) * 0.125F));
            const int du = sh.max_best_ukeire > 0U ? static_cast<int>(sh.max_best_ukeire) : 1;
            put(f,
                63,
                fmin_f32(
                    1.5F,
                    fdiv_exact(static_cast<float>(sh.ukeire_live[f]), static_cast<float>(du))
                ));
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            const int c0 = 28 + (rel - 1) * 6;
            const int dcnt = static_cast<int>(state.players.discard_counts[opp]);
            put(f,
                c0 + 0,
                ((ctx.genbutsu[opp] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            put(f, c0 + 1, suji_value(ctx.genbutsu[opp], f));
            if (ctx.last_disc_slot[opp][f] != 0xFFU) {
                put_u16(
                    f,
                    c0 + 2,
                    kRecencyTurnLut
                        [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_disc_slot[opp][f]), 0, 31)]
                );
            }
            if (ctx.last_ted_slot[opp][f] != 0xFFU) {
                put_u16(
                    f,
                    c0 + 3,
                    kRecencyTurnLut
                        [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_ted_slot[opp][f]), 0, 31)]
                );
            }
            put(f, c0 + 4, ctx.riichi_decl_face[opp] == f ? 1.0F : 0.0F);
            put(f, c0 + 5, ctx.last_tedashi_face[opp] == f ? 1.0F : 0.0F);
        }
        for (int rel = 0; rel < kPlayers; ++rel) {
            const int seat = (actor + rel) & 3;
            put(f, 46 + rel, static_cast<float>(ctx.meld_cnt_seat[seat][f]) * 0.25F);
            put(f,
                56 + rel,
                ((ctx.meld_src_abs_mask[f] >> static_cast<u32>(seat)) & 1U) != 0U ? 1.0F : 0.0F);
        }
        put(f, 50, (ctx.meld_kind_flags[f] & 1U) != 0U ? 1.0F : 0.0F);
        put(f, 51, (ctx.meld_kind_flags[f] & 2U) != 0U ? 1.0F : 0.0F);
        put(f, 52, (ctx.meld_kind_flags[f] & 4U) != 0U ? 1.0F : 0.0F);
        put(f, 53, (ctx.meld_kind_flags[f] & 8U) != 0U ? 1.0F : 0.0F);
        put(f, 54, ctx.meld_was_called[f] ? 1.0F : 0.0F);
        put(f, 55, ctx.meld_called_tsumo[f] ? 1.0F : 0.0F);
        if (ctx.meld_max_call_pos[f] > 0) {
            put_u16(
                f,
                60,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.meld_max_call_pos[f], 0, 255)]
            );
        }
        if (ctx.last_disc_slot[actor][f] != 0xFFU) {
            const int dcnt = static_cast<int>(state.players.discard_counts[actor]);
            put_u16(
                f,
                61,
                kRecencyTurnLut
                    [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_disc_slot[actor][f]), 0, 31)]
            );
        }
    }

    int order[kPlayers];
    rank_order(state.round, order);
    int rank_of[kPlayers] = {};
    for (int r = 0; r < kPlayers; ++r) {
        rank_of[order[r]] = r + 1;
    }

    const int actor_pts = state.round.score[actor] * 100;
    const bool any_call = state.legal_action_mask[kActionPon] != 0U ||
        state.legal_action_mask[kActionPonRed] != 0U ||
        state.legal_action_mask[kActionOpenKan] != 0U ||
        any_action_legal(state, kActionChiL, kActionChiRRed) ||
        any_action_legal(state, kTileTypesWithRed, kActionTsumogiri - 1);
    bool any_riichi_v71 = false;
    if (!public_view && ctx.active && state.legal_action_mask[kActionRiichi] != 0U) {
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            if (state.legal_action_mask[t37] != 0U &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL) {
                any_riichi_v71 = true;
                break;
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (!any_riichi_v71 && state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 &&
            ld < kTileTypesWithRed &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            any_riichi_v71 = true;
        }
    }
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int seat = (actor + rel) & 3;
        const int row = 34 + rel;
        const int s_pts = state.round.score[seat] * 100;
        const int dcnt = static_cast<int>(state.players.discard_counts[seat]);
        const int dden = dcnt > 0 ? dcnt : 1;
        put(row, rel, 1.0F);
        put(row, 4 + (static_cast<int>(state.round.seat_wind[seat]) & 3), 1.0F);
        put(row, 8 + (static_cast<int>(state.round.init_wind[seat]) & 3), 1.0F);
        put(row, 12, clampf(fdiv_exact(static_cast<float>(s_pts), 100000.0F), -0.5F, 1.5F));
        put(row, 13, clampf(static_cast<float>(s_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        put(row, 14, clampf(static_cast<float>(s_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        put(row, 15, clampf(static_cast<float>(s_pts - actor_pts) * (1.0F / 8192.0F), -8.0F, 8.0F));
        put(row, 16, clampf(static_cast<float>(s_pts - actor_pts) * (1.0F / 2048.0F), -1.0F, 1.0F));
        put(row, 17, clampf(static_cast<float>(s_pts) * (1.0F / 8192.0F), -1.0F, 1.0F));
        put(row, 18, s_pts >= 30000 ? 1.0F : 0.0F);
        put(row, 19, s_pts < 1000 ? 1.0F : 0.0F);
        put(row, 20 + (rank_of[seat] - 1), 1.0F);
        put(row,
            24,
            (rel != 0 && state.round.init_wind[seat] < state.round.init_wind[actor]) ? 1.0F : 0.0F);
        put(row, 25, static_cast<int>(state.round.seat_wind[seat]) == round_wind ? 1.0F : 0.0F);
        put(row, 26, state.players.riichi[seat] ? 1.0F : 0.0F);
        put(row, 27, state.players.riichi_declared[seat] ? 1.0F : 0.0F);
        put(row, 28, state.players.double_riichi[seat] ? 1.0F : 0.0F);
        put(row, 29, state.players.ippatsu[seat] ? 1.0F : 0.0F);
        put(row, 30, ctx.riichi_tile_called[seat] ? 1.0F : 0.0F);
        put(row, 31, state.players.is_hand_concealed[seat] ? 1.0F : 0.0F);
        put(row, 32, static_cast<float>(state.players.meld_counts[seat]) * 0.25F);
        put(row,
            33,
            static_cast<float>(
                static_cast<int>(state.players.meld_counts[seat]) - ctx.ankan_cnt[seat]
            ) * 0.25F);
        put(row, 34, static_cast<float>(state.players.n_kan[seat]) * 0.25F);
        put(row, 35, fmin_f32(2.0F, static_cast<float>(ctx.doras_owned[seat]) * 0.125F));
        put(row, 36, fdiv_exact(static_cast<float>(ctx.aka_owned[seat]), 3.0F));
        put(row, 37, fdiv_exact(static_cast<float>(dcnt), 24.0F));
        put(row,
            38,
            fdiv_exact(static_cast<float>(ctx.tedashi_cnt[seat]), static_cast<float>(dden)));
        if (state.players.riichi[seat] && ctx.riichi_disc_slot[seat] >= 0) {
            put(row,
                39,
                fdiv_exact(
                    static_cast<float>(clamp_int(dcnt - 1 - ctx.riichi_disc_slot[seat], 0, 18)),
                    18.0F
                ));
        }
        put(row, 40, static_cast<int>(state.round.last_player) == seat ? 1.0F : 0.0F);
        put(row, 41, ctx.last_disc_tedashi[seat] ? 1.0F : 0.0F);
        put(row, 42, ctx.last_disc_dora[seat] ? 1.0F : 0.0F);
        if (ctx.last_public[seat] > 0) {
            put_u16(
                row,
                43,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_public[seat], 0, 255)]
            );
        }
        if (ctx.last_call[seat] > 0) {
            put_u16(
                row,
                44,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_call[seat], 0, 255)]
            );
        }
        for (int g = 0; g < 4; ++g) {
            put(
                row,
                45 + g,
                fdiv_exact(static_cast<float>(ctx.suit_disc_cnt[seat][g]), static_cast<float>(dden))
            );
        }
        put(row, 49, ctx.melds_all_tanyao[seat] ? 1.0F : 0.0F);
        put(row, 50, ctx.melds_has_yakuhai[seat] ? 1.0F : 0.0F);
        put(row, 51, ctx.melds_single_suit[seat] ? 1.0F : 0.0F);
        if (rel != 0 && !public_view) {
            int gh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                gh += (((ctx.genbutsu[seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL)
                    ? static_cast<int>(state.players.hand[actor][f])
                    : 0;
            }
            put(row, 52, fdiv_exact(static_cast<float>(gh), 14.0F));
        }
        if (rel == 0 && !public_view) {
            put(row, 53, state.players.furiten_by_discard[actor] ? 1.0F : 0.0F);
            put(row,
                54,
                (state.players.furiten_by_pass[actor] && !state.players.riichi[actor]) ? 1.0F
                                                                                       : 0.0F);
            put(row,
                55,
                (state.players.furiten_by_pass[actor] && state.players.riichi[actor]) ? 1.0F
                                                                                      : 0.0F);
            put(row,
                56,
                (ctx.active &&
                 (state.legal_action_mask[kActionTsumo] != 0U ||
                  state.legal_action_mask[kActionRon] != 0U))
                    ? 1.0F
                    : 0.0F);
            put(row, 57, any_riichi_v71 ? 1.0F : 0.0F);
            put(row,
                58,
                (ctx.active && state.legal_action_mask[kActionKyuushu] != 0U) ? 1.0F : 0.0F);
            put(row, 59, (ctx.active && any_call) ? 1.0F : 0.0F);
        }
        put(row, 60, ctx.nagashi_intact[seat] ? 1.0F : 0.0F);
    }

    const int mrow = 38;
    const int rlim = static_cast<int>(state.round.round_limit);
    const int live_wall =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    int tot_kan = 0;
    int p_kan = 0;
    int tot_meld = 0;
    int n_riichi = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(state.players.n_kan[p]);
        p_kan += state.players.n_kan[p] > 0 ? 1 : 0;
        tot_meld += static_cast<int>(state.players.meld_counts[p]);
        n_riichi += state.players.riichi[p] ? 1 : 0;
    }
    int doras_seen = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        doras_seen += static_cast<int>(ctx.tiles_seen[f]) * static_cast<int>(ctx.dora_mult[f]);
    }
    for (int r = 0; r < 3; ++r) {
        doras_seen += (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(r)) & 1U) ? 1 : 0;
    }
    const int s1_pts = state.round.score[order[0]] * 100;
    const int s4_pts = state.round.score[order[3]] * 100;
    const int ar = rank_of[actor] - 1;
    const int s_abv = ar > 0 ? state.round.score[order[ar - 1]] * 100 : actor_pts;
    const int s_blw = ar < 3 ? state.round.score[order[ar + 1]] * 100 : actor_pts;
    const int tbonus = static_cast<int>(state.round.kyotaku) * 1000 + state.round.honba * 300;
    const bool is_dlr = actor == static_cast<int>(state.round.dealer);

    put(mrow, round_wind < 2 ? round_wind : 2, 1.0F);
    put(mrow, 3 + (round_idx & 3), 1.0F);
    put(mrow,
        7,
        clampf(
            fdiv_exact(static_cast<float>(round_idx), static_cast<float>(rlim > 0 ? rlim : 1)),
            0.0F,
            1.5F
        ));
    put(mrow, 8, rlim >= 7 ? 1.0F : 0.0F);
    put(mrow, 9, round_idx == rlim ? 1.0F : 0.0F);
    put(mrow, 10, round_idx > rlim ? 1.0F : 0.0F);
    put(mrow, 11, round_idx >= rlim + 4 ? 1.0F : 0.0F);
    put(mrow, 12, clampf(static_cast<float>(state.round.honba) * 0.125F, 0.0F, 2.0F));
    put(mrow, 13, clampf(static_cast<float>(state.round.kyotaku) * 0.25F, 0.0F, 2.5F));
    put(mrow, 14, clampf(static_cast<float>(tbonus) * (1.0F / 4096.0F), 0.0F, 4.0F));
    put(mrow, 15, fdiv_exact(static_cast<float>(live_wall), 70.0F));
    put(mrow, 16, live_wall < 4 ? 1.0F : 0.0F);
    put(mrow, 17, (live_wall == 0 && !state.round.can_after_kan) ? 1.0F : 0.0F);
    put(mrow, 18, state.round.can_after_kan ? 1.0F : 0.0F);
    put(mrow,
        19,
        (tot_meld == 0 && state.players.discard_counts[actor] == 0 && live_wall >= 66) ? 1.0F
                                                                                       : 0.0F);
    put(mrow, 20, static_cast<float>(tot_kan) * 0.25F);
    put(mrow, 21, (tot_kan == 4 && p_kan >= 2) ? 1.0F : 0.0F);
    if (ctx.active) {
        const int ph =
            (ctx.is_discard_node || (!public_view && state.legal_action_mask[kActionTsumo] != 0U))
            ? 22
            : (state.round.kan_declared ? 24 : 23);
        put(mrow, ph, 1.0F);
    }
    put(mrow, 25, static_cast<float>(n_riichi) * 0.25F);
    put(mrow, 26, fdiv_exact(static_cast<float>(ctx.dora_count), 5.0F));
    put(mrow,
        27,
        clampf(
            fdiv_exact(static_cast<float>(ctx.dora_count * 4 + 3 - doras_seen), 23.0F),
            0.0F,
            1.0F
        ));
    put(mrow, 28, clampf(static_cast<float>(actor_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
    put(mrow, 29, clampf(static_cast<float>(actor_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
    put(mrow, 30, clampf(static_cast<float>(s1_pts - 30000) * (1.0F / 8192.0F), -3.0F, 6.0F));
    put(mrow, 31, s1_pts >= 30000 ? 1.0F : 0.0F);
    put(mrow, 32, clampf(static_cast<float>(s4_pts) * (1.0F / 8192.0F), -1.0F, 3.0F));
    put(mrow, 33, clampf(static_cast<float>(s1_pts - s4_pts) * (1.0F / 32768.0F), 0.0F, 3.0F));
    put(mrow, 34, clampf(static_cast<float>(s1_pts - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 35, clampf(static_cast<float>(s1_pts - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 36, clampf(static_cast<float>(s_abv - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 37, clampf(static_cast<float>(s_abv - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 38, clampf(static_cast<float>(actor_pts - s_blw) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 39, clampf(static_cast<float>(actor_pts - s_blw) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 40, clampf(static_cast<float>(actor_pts - s4_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 41, clampf(static_cast<float>(actor_pts - s4_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 42, (ar > 0 && (s_abv - actor_pts) <= 1000 + tbonus) ? 1.0F : 0.0F);
    put(mrow,
        43,
        (ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 12000 : 8000) + tbonus) ? 1.0F : 0.0F);
    put(mrow,
        44,
        (ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 18000 : 12000) + tbonus) ? 1.0F : 0.0F);
    put(mrow, 45, (ar < 3 && (actor_pts - s4_pts) <= 8000) ? 1.0F : 0.0F);
    if (!public_view) {
        put(mrow, 46 + clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1, 1.0F);
        put(mrow, 54, fmin_f32(1.5F, static_cast<float>(sh.max_best_ukeire) * (1.0F / 32.0F)));
        put(mrow,
            55,
            fmin_f32(1.5F, static_cast<float>(sh.best_tenpai_wait_live) * (1.0F / 16.0F)));
        put(mrow, 56, (ctx.is_discard_node && sh.riichi_tenpai_mask != 0ULL) ? 1.0F : 0.0F);
        put(mrow, 57, (ctx.is_discard_node && sh.has_clean_tenpai != 0U) ? 1.0F : 0.0F);
    }
    put(mrow,
        58,
        (!ctx.is_discard_node && ctx.active && target >= 0 && is_red_tile_id(target)) ? 1.0F
                                                                                      : 0.0F);
    put(mrow, 59, rules.enable_kiriage_mangan ? 1.0F : 0.0F);
    put(mrow, 60, rules.enable_west_round ? 1.0F : 0.0F);
    put(mrow, 61, rules.enable_tobi ? 1.0F : 0.0F);
    put(mrow, 62, rules.enable_agariyame ? 1.0F : 0.0F);
    put(mrow, 63, public_view ? 1.0F : 0.0F);
}

}  // namespace mahcu
