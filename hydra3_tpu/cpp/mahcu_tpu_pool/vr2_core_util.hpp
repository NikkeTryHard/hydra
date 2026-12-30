#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline int compute_live_wall(const State& s) noexcept {
    return clamp_int(
        static_cast<int>(s.round.next_deck_ix) - static_cast<int>(s.round.last_deck_ix) + 1,
        0,
        70
    );
}

// Exact parity with CUDA v72_rl_trainer.cu:417 / v72_ddp.cu:436 (TPU-DEF-1):
// post_live_wall > pre_live_wall catches rare kyoku boundaries even if (round, honba) repeat.
inline bool detect_kyoku_boundary(
    bool term_done,
    int pre_round,
    int pre_honba,
    int pre_live_wall,
    int post_round,
    int post_honba,
    int post_live_wall
) noexcept {
    return term_done || (post_round != pre_round) || (post_honba != pre_honba) ||
        (post_live_wall > pre_live_wall);
}

inline void refresh_pending_next_draw_yaku(
    const Tables& tables,
    const RuleConfig& rules,
    State& s,
    int next_drawer,
    int draw_ix
) noexcept {
    const int new_next_tile =
        (draw_ix >= 0 && draw_ix < kPhysicalTiles) ? static_cast<int>(s.round.deck[draw_ix]) : -1;
    const int new_next_type = (new_next_tile >= 0 && new_next_tile < kTileTypesWithRed)
        ? to_tile_type(new_next_tile)
        : -1;
    if (new_next_type >= 0 && s.players.can_win[next_drawer][new_next_type] != 0) {
        i8 state_indicators[kMaxDoraIndicators];
        i8 state_ura[kMaxDoraIndicators];
        dora_indicators_for_state(s, state_indicators, state_ura);
        i8 tsumo_rows[2][kTileTypes] = {};
        dora_rows(rules, state_indicators, state_ura, tsumo_rows);
        i8 tsumo_dora[kTileTypes];
        select_dora(tsumo_rows, s.players.riichi[next_drawer] != 0, tsumo_dora);
        const YakuValue tsumo =
            judge_hand(tables, s, rules, next_drawer, false, new_next_tile, tsumo_dora);
        s.players.has_yaku[next_drawer][kWinNextDraw] = tsumo.has_yaku ? 1 : 0;
        s.players.fan[next_drawer][kWinNextDraw] = tsumo.fan;
        s.players.fu[next_drawer][kWinNextDraw] = tsumo.fu;
    } else {
        s.players.has_yaku[next_drawer][kWinNextDraw] = 0;
        s.players.fan[next_drawer][kWinNextDraw] = 0;
        s.players.fu[next_drawer][kWinNextDraw] = 0;
    }
}

// Convert a live linear-wall State (per_seat_queues == 0) into call-resilient per-seat draw queues
// when cloning into a counterfactual fork cohort (exact parity with mahcu/cuda/search_primitives.cu).
inline void enable_per_seat_queues_on_state(
    const Tables& tables,
    const RuleConfig& rules,
    State& s
) noexcept {
    if (s.terminated || s.round.per_seat_queues != 0U) {
        return;
    }
    const int next_ix = static_cast<int>(s.round.next_deck_ix);
    if (next_ix < kDeadWallTiles - 1 || next_ix > kFirstDrawIndex) {
        return;
    }
    for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
        s.round.deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
    }
    const int d = kFirstDrawIndex - next_ix;
    const int dealer = static_cast<int>(s.round.dealer) & 3;
    for (int p = 0; p < kPlayers; ++p) {
        const int rel = (p - dealer) & 3;
        s.round.seat_draw_cnt[p] = static_cast<u8>((d - rel + 3) >> 2);
    }
    s.round.per_seat_queues = 1U;

    // If claims are pending after a discard, refresh next_drawer's kWinNextDraw yaku lookahead
    // whenever an earlier call shifted phase so peek_seat_draw_ix != linear next_ix.
    if (s.round.target >= 0 && !s.round.kan_declared && s.round.last_player >= 0) {
        const int next_drawer = next_seat(static_cast<int>(s.round.last_player));
        const int new_next_ix = peek_seat_draw_ix(
            s.round.deck,
            s.round.seat_draw_cnt,
            dealer,
            next_drawer,
            static_cast<int>(s.round.last_deck_ix)
        );
        if (new_next_ix != next_ix) {
            refresh_pending_next_draw_yaku(tables, rules, s, next_drawer, new_next_ix);
        }
    }
}

// Uniformly permute all unseen current-hand deck slots (live wall U unseen dead wall, including
// unseen ura/kan-dora indicators and undrawn rinshan tiles) while keeping all 4 hands, rivers,
// melds, revealed omote dora indicators, and drawn rinshan tiles untouched. Refreshes
// ura_dora_indicators and any pending kWinNextDraw / Riichi kWinCurrentTile lookahead caches.
inline void resample_unseen_wall_on_state(
    const Tables& tables,
    const RuleConfig& rules,
    State& s,
    u64 seed
) noexcept {
    if (s.terminated) {
        return;
    }
    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(s.players.n_kan[p]);
    }
    tot_kan = clamp_int(tot_kan, 0, kMaxKansPerRound);
    const int n_kan_doras = static_cast<int>(s.round.n_kan_doras);
    const int next_ix = clamp_int(static_cast<int>(s.round.next_deck_ix), -1, kPhysicalTiles - 1);
    const bool psq = (s.round.per_seat_queues != 0U);
    const int hi_c = psq ? kFirstDrawIndex : next_ix;

    int unseen_slots[kPhysicalTiles];
    int n_unseen = 0;
    for (int ix = 0; ix <= hi_c; ++ix) {
        const bool drn =
            psq && ix >= kDeadWallTiles && static_cast<u8>(s.round.deck[ix]) == kDrawnDeckSentinel;
        if (!drn && deck_slot_is_unseen(ix, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
            unseen_slots[n_unseen++] = ix;
        }
    }
    if (n_unseen <= 1) {
        return;
    }

    mahcu::WallRng rng{mahcu::mix_u64(seed ^ 0x517CC1B727220A95ULL)};
    for (int i = n_unseen - 1; i > 0; --i) {
        const u32 j = mahcu::rng_below(rng, static_cast<u32>(i + 1));
        const int si = unseen_slots[i];
        const int sj = unseen_slots[static_cast<int>(j)];
        const i8 tmp = s.round.deck[si];
        s.round.deck[si] = s.round.deck[sj];
        s.round.deck[sj] = tmp;
    }

    const int n_rev = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int uix = kFirstDoraIndicatorIndex - 1 - 2 * d;
        s.round.ura_dora_indicators[d] = (d < n_rev && rules.enable_ura_dora && uix >= 0)
            ? s.round.deck[uix]
            : static_cast<i8>(-1);
    }

    i8 state_indicators[kMaxDoraIndicators];
    i8 state_ura[kMaxDoraIndicators];
    dora_indicators_for_state(s, state_indicators, state_ura);
    i8 dora_mat[2][kTileTypes] = {};
    dora_rows(rules, state_indicators, state_ura, dora_mat);

    if (s.round.target >= 0 && !s.round.kan_declared && s.round.last_player >= 0) {
        const int last_p = static_cast<int>(s.round.last_player);
        const int next_drawer = next_seat(last_p);
        const int draw_ix = psq ? peek_seat_draw_ix(
                                      s.round.deck,
                                      s.round.seat_draw_cnt,
                                      static_cast<int>(s.round.dealer) & 3,
                                      next_drawer,
                                      static_cast<int>(s.round.last_deck_ix)
                                  )
                                : static_cast<int>(s.round.next_deck_ix);
        refresh_pending_next_draw_yaku(tables, rules, s, next_drawer, draw_ix);
        if (rules.enable_ura_dora) {
            i8 riichi_dora[kTileTypes];
            select_dora(dora_mat, true, riichi_dora);
            const int tgt = static_cast<int>(s.round.target);
            for (int p = 0; p < kPlayers; ++p) {
                if (p != last_p && s.players.riichi[p] != 0 &&
                    s.players.legal_action_mask[p][kActionRon] != 0) {
                    const YakuValue ron = judge_hand(tables, s, rules, p, true, tgt, riichi_dora);
                    s.players.has_yaku[p][kWinCurrentTile] = ron.has_yaku ? 1 : 0;
                    s.players.fan[p][kWinCurrentTile] = ron.fan;
                    s.players.fu[p][kWinCurrentTile] = ron.fu;
                }
            }
        }
    } else if (s.round.kan_declared != 0 && s.round.last_player >= 0) {
        const int kan_p = static_cast<int>(s.round.last_player);
        const int rinshan_ix = kRinshanIndex + tot_kan;
        const int rinshan_tile = (rinshan_ix >= 0 && rinshan_ix < kDeadWallTiles)
            ? static_cast<int>(s.round.deck[rinshan_ix])
            : -1;
        if (rinshan_tile >= 0 && rinshan_tile < kTileTypesWithRed &&
            hand_can_ron(tables, s.players.hand_with_red[kan_p], rinshan_tile)) {
            i8 tsumo_dora[kTileTypes];
            select_dora(dora_mat, s.players.riichi[kan_p] != 0, tsumo_dora);
            const YakuValue tsumo =
                judge_hand(tables, s, rules, kan_p, false, rinshan_tile, tsumo_dora);
            s.players.has_yaku[kan_p][kWinNextDraw] = tsumo.has_yaku ? 1 : 0;
            s.players.fan[kan_p][kWinNextDraw] = tsumo.fan;
            s.players.fu[kan_p][kWinNextDraw] = tsumo.fu;
        } else {
            s.players.has_yaku[kan_p][kWinNextDraw] = 0;
            s.players.fan[kan_p][kWinNextDraw] = 0;
            s.players.fu[kan_p][kWinNextDraw] = 0;
        }
        if (rules.enable_ura_dora && s.round.target >= 0) {
            i8 riichi_dora[kTileTypes];
            select_dora(dora_mat, true, riichi_dora);
            const int tgt = static_cast<int>(s.round.target);
            for (int p = 0; p < kPlayers; ++p) {
                if (p != kan_p && s.players.riichi[p] != 0 &&
                    s.players.legal_action_mask[p][kActionRon] != 0 &&
                    s.players.fu[p][kWinCurrentTile] > 0) {
                    const YakuValue ron = judge_hand(tables, s, rules, p, true, tgt, riichi_dora);
                    s.players.has_yaku[p][kWinCurrentTile] = ron.has_yaku ? 1 : 0;
                    s.players.fan[p][kWinCurrentTile] = ron.fan;
                    s.players.fu[p][kWinCurrentTile] = ron.fu;
                }
            }
        }
    } else if (rules.enable_ura_dora && s.round.target < 0 && !s.round.kan_declared) {
        const int cur = static_cast<int>(s.current_player);
        const int ld = static_cast<int>(s.round.last_draw);
        if (cur >= 0 && cur < kPlayers && s.players.riichi[cur] != 0 &&
            s.players.legal_action_mask[cur][kActionTsumo] != 0 && ld >= 0 &&
            ld < kTileTypesWithRed && s.players.hand_with_red[cur][ld] > 0) {
            i8 h13[kTileTypesWithRed];
            for (int f = 0; f < kTileTypesWithRed; ++f) {
                h13[f] = s.players.hand_with_red[cur][f];
            }
            h13[ld] = static_cast<i8>(h13[ld] - 1);
            i8 tsumo_dora[kTileTypes];
            select_dora(dora_mat, true, tsumo_dora);
            const YakuValue tsumo = yaku_evaluate(
                tables,
                h13,
                s.players.melds[cur],
                s.players.meld_counts[cur],
                ld,
                true,
                false,
                s.round.round / kPlayers,
                s.round.seat_wind[cur],
                tsumo_dora,
                rules.use_red_fives,
                nullptr,
                rules.enable_single_double_yakuman
            );
            s.players.has_yaku[cur][kWinCurrentTile] = tsumo.has_yaku ? 1 : 0;
            s.players.fan[cur][kWinCurrentTile] = tsumo.fan;
            s.players.fu[cur][kWinCurrentTile] = tsumo.fu;
        }
    }
}

inline int dora_next_face(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31) {
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    }
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

struct Util3 {
    float u7d;
    float umr;
    float upl;
};

inline int rem_dealer_turns(int next_r, int iw_p) noexcept {
    if (next_r >= 8) {
        return 0;
    }
    const int rem_r = 8 - next_r;
    const int offset = (iw_p - (next_r & 3)) & 3;
    return (rem_r >> 2) + ((offset < (rem_r & 3)) ? 1 : 0);
}

inline Util3 eval_score_util_cpu(
    const i32 sc[4],
    const i8 iw[4],
    int round_idx,
    int oya,
    bool dealer_cont,
    int hero
) noexcept {
    const bool tobi = (sc[0] < 0) || (sc[1] < 0) || (sc[2] < 0) || (sc[3] < 0);
    int best_sc = sc[0];
    for (int p = 1; p < 4; ++p) {
        if (sc[p] > best_sc) {
            best_sc = sc[p];
        }
    }
    const int sh = sc[hero];
    const int ih = static_cast<int>(iw[hero]);
    const int so = sc[oya];
    const int io = static_cast<int>(iw[oya]);
    int hero_rk = 0;
    int oya_rk = 0;
    for (int p = 0; p < 4; ++p) {
        const int sp = sc[p];
        const int ip = static_cast<int>(iw[p]);
        if (sp > sh || (sp == sh && ip < ih)) {
            ++hero_rk;
        }
        if (sp > so || (sp == so && ip < io)) {
            ++oya_rk;
        }
    }

    const bool final_r = (round_idx >= 7);
    const bool deal_pass = (!dealer_cont) || (oya_rk == 0);
    const bool ended =
        tobi || (round_idx >= 11 && !dealer_cont) || (final_r && deal_pass && best_sc >= 300);

    if (ended) {
        const float u7 =
            (hero_rk == 0) ? 90.0F : ((hero_rk == 1) ? 45.0F : ((hero_rk == 2) ? 0.0F : -135.0F));
        const float um = static_cast<float>(hero_rk + 1);
        const float up = (hero_rk == 0)
            ? 0.75F
            : ((hero_rk == 1) ? (5.0F / 12.0F)
                              : ((hero_rk == 2) ? (-1.0F / 12.0F) : (-13.0F / 12.0F)));
        return {u7, um, up};
    }

    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = std::fmax(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (44.0F * std::sqrt(rem));
    const float eff_h = static_cast<float>(sh + 14 * rem_dealer_turns(next_r, ih));
    float p0 = 1.0F;
    float p1 = 0.0F;
    float p2 = 0.0F;
    float p3 = 0.0F;
    for (int q = 0; q < 4; ++q) {
        if (q == hero) {
            continue;
        }
        const int iq = static_cast<int>(iw[q]);
        const float eff_q = static_cast<float>(sc[q] + 14 * rem_dealer_turns(next_r, iq));
        const float z = (eff_q - eff_h) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
        const float p_behind = 1.0F / (1.0F + std::exp(-z));
        const float p_ahead = 1.0F - p_behind;
        p3 = p3 * p_ahead + p2 * p_behind;
        p2 = p2 * p_ahead + p1 * p_behind;
        p1 = p1 * p_ahead + p0 * p_behind;
        p0 = p0 * p_ahead;
    }
    return {
        p0 * 90.0F + p1 * 45.0F - p3 * 135.0F,
        p0 * 1.0F + p1 * 2.0F + p2 * 3.0F + p3 * 4.0F,
        p0 * 0.75F + p1 * (5.0F / 12.0F) - p2 * (1.0F / 12.0F) - p3 * (13.0F / 12.0F),
    };
}

// Analytical Plackett-Luce score utility priced under an arbitrary active A4 u4[4] payoff profile.
inline float eval_score_util_u4_cpu(
    const i32 sc[4],
    const i8 iw[4],
    int round_idx,
    int oya,
    bool dealer_cont,
    int hero,
    const float u4[4]
) noexcept {
    const bool tobi = (sc[0] < 0) || (sc[1] < 0) || (sc[2] < 0) || (sc[3] < 0);
    int best_sc = sc[0];
    for (int p = 1; p < 4; ++p) {
        if (sc[p] > best_sc) {
            best_sc = sc[p];
        }
    }
    const int sh = sc[hero];
    const int ih = static_cast<int>(iw[hero]);
    const int so = sc[oya];
    const int io = static_cast<int>(iw[oya]);
    int hero_rk = 0;
    int oya_rk = 0;
    for (int p = 0; p < 4; ++p) {
        const int sp = sc[p];
        const int ip = static_cast<int>(iw[p]);
        if (sp > sh || (sp == sh && ip < ih)) {
            ++hero_rk;
        }
        if (sp > so || (sp == so && ip < io)) {
            ++oya_rk;
        }
    }
    const bool final_r = (round_idx >= 7);
    const bool deal_pass = (!dealer_cont) || (oya_rk == 0);
    const bool ended =
        tobi || (round_idx >= 11 && !dealer_cont) || (final_r && deal_pass && best_sc >= 300);
    if (ended) {
        return u4[hero_rk];
    }

    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = std::fmax(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (44.0F * std::sqrt(rem));
    const float eff_h = static_cast<float>(sh + 14 * rem_dealer_turns(next_r, ih));
    float p0 = 1.0F;
    float p1 = 0.0F;
    float p2 = 0.0F;
    float p3 = 0.0F;
    for (int q = 0; q < 4; ++q) {
        if (q == hero) {
            continue;
        }
        const int iq = static_cast<int>(iw[q]);
        const float eff_q = static_cast<float>(sc[q] + 14 * rem_dealer_turns(next_r, iq));
        const float z = (eff_q - eff_h) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
        const float p_behind = 1.0F / (1.0F + std::exp(-z));
        const float p_ahead = 1.0F - p_behind;
        p3 = p3 * p_ahead + p2 * p_behind;
        p2 = p2 * p_ahead + p1 * p_behind;
        p1 = p1 * p_ahead + p0 * p_behind;
        p0 = p0 * p_ahead;
    }
    return p0 * u4[0] + p1 * u4[1] + p2 * u4[2] + p3 * u4[3];
}

struct AivatV28Config {
    const hydra3::vgrp::H3Grp2Mlp* vgrp = nullptr;
    hydra3::vgrp::RuleParams vgrp_rules{};
    float u4_per_seat[4][4] = {
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
    };
    u32 u4_bits[4][4] = {};
    u32 vgrp_gen = 0U;
    bool use_red_fives = true;

    void refresh_u4_bits() noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_bits[s][r] = std::bit_cast<u32>(u4_per_seat[s][r]);
            }
        }
    }

    void set_uniform_u4(const float u4[4]) noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_per_seat[s][r] = u4[r];
            }
        }
        refresh_u4_bits();
    }

    void set_per_seat_u4(const float u4_4x4[4][4]) noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_per_seat[s][r] = u4_4x4[s][r];
            }
        }
        refresh_u4_bits();
    }
};

inline hydra3::vgrp::RuleParams vgrp_rules_from_rule_config(
    const RuleConfig& rules,
    int round_limit = 7
) noexcept {
    hydra3::vgrp::RuleParams rp{};
    rp.west_round_enabled = rules.enable_west_round;
    rp.agariyame_enabled = rules.enable_agariyame;
    rp.tobi_enabled = rules.enable_tobi;
    rp.round_limit = (round_limit >= 0) ? round_limit : 0;
    rp.target_score = kTargetScore * 100;
    rp.sudden_death_rounds = kSuddenDeathRounds;
    return rp;
}

inline void eval_v28_post_win_u4(
    const i32 sc_win100[4],
    const i8 init_wind[4],
    int round_i,
    int oya,
    bool dealer_cont,
    int next_honba,
    int next_kyo,
    const AivatV28Config& cfg,
    float out_v4[4]
) noexcept {
    if (cfg.vgrp != nullptr && cfg.vgrp->is_loaded()) {
        i32 sc_pts[4];
        u8 iw_u8[4];
        for (int p = 0; p < 4; ++p) {
            sc_pts[p] = sc_win100[p] * 100;
            iw_u8[p] = static_cast<u8>(init_wind[p] & 3);
        }
        cfg.vgrp->eval_post_kyoku_per_seat_u4(
            sc_pts,
            iw_u8,
            oya,
            round_i,
            dealer_cont,
            next_honba,
            next_kyo,
            cfg.u4_per_seat,
            out_v4,
            cfg.vgrp_rules
        );
        return;
    }
    for (int hero = 0; hero < kPlayers; ++hero) {
        out_v4[hero] = eval_score_util_u4_cpu(
            sc_win100,
            init_wind,
            round_i,
            oya,
            dealer_cont,
            hero,
            cfg.u4_per_seat[hero]
        );
    }
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
