#pragma once

#include "v73_ext_cand_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE bool EncodeV73ExtAndCandFeatWork::stage2() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    bool opp_flush_sig[3] = {};
    int opp_n_suits[3] = {};
    u8 opp_target_suit_mask[3] = {};
    bool opp_has_honor_meld[3] = {};

    int n_opp_1m_or_r = 0;
    bool any_opp_1m_threat = false;
    u32 active_opp_danger_mask = 0U;

    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        const int mc = clamp_int(static_cast<int>(state.players.meld_counts[op]), 0, kMaxMelds);
        const int p_sw = static_cast<int>(state.round.seat_wind[op]) & 3;
        const auto ms_op = v73_detail::summarize_melds_v73(
            state.players.melds[op],
            mc,
            round_wind,
            p_sw,
            omote_dora,
            rules.use_red_fives
        );
        const int omc = open_mc[op];
        const bool is_rii = (state.players.riichi[op] != 0);
        if (is_rii || omc >= 2) {
            ++n_opp_threat;
        }
        if (is_rii || omc >= 1) {
            ++n_opp_1m_or_r;
            active_opp_danger_mask |= 1U << static_cast<u32>(o);
        }
        const bool is_1m = (!is_rii && omc == 1);
        if (is_1m) {
            any_opp_1m_threat = true;
        }

        const int n_suits = std::popcount(ms_op.suit_mask & 7U);
        opp_n_suits[o] = n_suits;
        opp_has_honor_meld[o] = ms_op.has_honor;
        const int dcp = static_cast<int>(state.players.discard_counts[op]);
        const int suited_discs = suit_disc_cnt[op][0] + suit_disc_cnt[op][1] + suit_disc_cnt[op][2];
        float other_suit_ratio = 0.0F;
        u8 tmask = 0U;
        if (n_suits == 1) {
            tmask = static_cast<u8>(ms_op.suit_mask & 7U);
            const int ts =
                ((ms_op.suit_mask & 1U) != 0U) ? 0 : (((ms_op.suit_mask & 2U) != 0U) ? 1 : 2);
            if (dcp > 0) {
                other_suit_ratio = fdiv_exact(
                    static_cast<float>(suited_discs - suit_disc_cnt[op][ts]),
                    static_cast<float>(dcp)
                );
            }
        } else if (n_suits == 0) {
            const int min_sd = std::min(
                suit_disc_cnt[op][0],
                std::min(suit_disc_cnt[op][1], suit_disc_cnt[op][2])
            );
            tmask = static_cast<u8>(
                ((suit_disc_cnt[op][0] == min_sd) ? 1U : 0U) |
                ((suit_disc_cnt[op][1] == min_sd) ? 2U : 0U) |
                ((suit_disc_cnt[op][2] == min_sd) ? 4U : 0U)
            );
            if (dcp > 0) {
                other_suit_ratio =
                    fdiv_exact(static_cast<float>(suited_discs - min_sd), static_cast<float>(dcp));
            }
        }
        opp_target_suit_mask[o] = tmask;
        const bool flush_s = (omc >= 1 && n_suits <= 1 && (omc >= 2 || other_suit_ratio >= 0.65F));
        opp_flush_sig[o] = flush_s;
        const bool tanyao_s = (omc >= 1 && !ms_op.any_outside && ms_op.yakuhai_han == 0);
        const bool yakuhai_s = (omc >= 1 && ms_op.yakuhai_han >= 1);

        int min_open_han = 0;
        if (omc >= 1) {
            const int y_floor = (flush_s && !ms_op.has_honor && n_suits == 1)
                ? 5
                : (flush_s ? 2 : ((ms_op.yakuhai_han == 0) ? 1 : 0));
            min_open_han = ms_op.meld_omote_dora + ms_op.meld_aka + ms_op.yakuhai_han + y_floor;
        } else if (is_rii) {
            min_open_han = 1 + ms_op.meld_omote_dora + ms_op.meld_aka;
        }
        const float opp_speed = is_rii
            ? 1.0F
            : ((omc >= 1) ? clampf(
                                0.22F * static_cast<float>(omc) + 0.03F * static_cast<float>(dcp) +
                                    (pc_tsumo_streak[op] >= 2 ? 0.10F : 0.0F),
                                0.0F,
                                0.95F
                            )
                          : clampf(0.035F * static_cast<float>(std::max(0, dcp - 4)), 0.0F, 0.65F));

        const auto& sl = sl_opp[o];
        const int rslot = riichi_disc_slot[op];
        const int row_o = 35 + o;
        put_ext(row_o, 0, is_1m ? 1.0F : 0.0F);
        put_ext(row_o, 1, (is_rii || omc >= 1) ? 1.0F : 0.0F);
        put_ext(
            row_o,
            2,
            clampf(static_cast<float>(ms_op.meld_omote_dora + ms_op.meld_aka) * 0.125F, 0.0F, 1.5F)
        );
        put_ext(row_o, 3, clampf(static_cast<float>(min_open_han) * 0.125F, 0.0F, 1.5F));
        put_ext(row_o, 4, opp_speed);
        if (hero_held_mask != 0ULL) {
            int gh_cnt = 0;
            int sh_cnt = 0;
            const u64 gm_o = genbutsu_full[o];
            u64 hm = hero_held_mask;
            while (hm != 0ULL) {
                const int f = std::countr_zero(hm);
                hm &= hm - 1ULL;
                const int hc = static_cast<int>(state.players.hand[actor][f]);
                const u64 fbit = 1ULL << static_cast<u32>(f);
                if ((gm_o & fbit) != 0ULL) {
                    gh_cnt += hc;
                    sh_cnt += hc;
                } else if (v73_detail::tile_danger_1opp(f, gm_o, seen[f]) <= 0.25F) {
                    sh_cnt += hc;
                }
            }
            put_ext(row_o, 5, clampf(fdiv_exact(static_cast<float>(gh_cnt), 14.0F), 0.0F, 1.0F));
            put_ext(row_o, 6, clampf(fdiv_exact(static_cast<float>(sh_cnt), 14.0F), 0.0F, 1.0F));
        }
        put_ext(row_o, 7, flush_s ? 1.0F : 0.0F);
        put_ext(row_o, 8, tanyao_s ? 1.0F : 0.0F);
        put_ext(row_o, 9, yakuhai_s ? 1.0F : 0.0F);
        put_ext(row_o, 10, (is_rii && rslot >= 0 && rslot < 6) ? 1.0F : 0.0F);
        put_ext(row_o, 11, (is_rii && rslot >= 12) ? 1.0F : 0.0F);
        put_ext(
            row_o,
            12,
            (op == dealer && (is_rii || omc >= 1 || seat_post_riichi_push[op] >= 1)) ? 1.0F : 0.0F
        );
        put_ext(row_o, 13, (sl.passed_by_ron >= 7 || sl.passed_by_tsumo >= 7) ? 1.0F : 0.0F);
        put_ext(row_o, 14, (sl.passed_by_ron >= 8 || sl.passed_by_tsumo >= 8) ? 1.0F : 0.0F);
        put_ext(
            row_o,
            15,
            clampf(fdiv_exact(static_cast<float>(seat_post_call_ted[op]), 6.0F), 0.0F, 1.0F)
        );
    }

    // 4. Tile rows 0..33 public 1-meld + Riichi danger columns (cols 3..6).
    // Short-circuits completely when no opponent has Riichi or an open meld (~55% of steps!).

    if (active_opp_danger_mask != 0U) {
        for (int f = 0; f < kTileTypes; ++f) {
            const u64 fbit = 1ULL << static_cast<u32>(f);
            const u32 suit_bit = (f < 27) ? (1U << static_cast<u32>(f / 9)) : 0U;
            float max_d1 = 0.0F;
            float sum_d1 = 0.0F;
            float flush_d1 = 0.0F;
            u32 omask = active_opp_danger_mask;
            while (omask != 0U) {
                const int o = std::countr_zero(omask);
                omask &= omask - 1U;
                const int op = (actor + 1 + o) & 3;
                const float d_o = v73_detail::tile_danger_1opp(f, genbutsu_full[o], seen[f]);
                if (d_o > max_d1) {
                    max_d1 = d_o;
                }
                sum_d1 += d_o;
                if (open_mc[op] >= 1 && opp_flush_sig[o] && d_o > 0.0F) {
                    if (opp_n_suits[o] == 1) {
                        if ((f < 27 &&
                             ((static_cast<u32>(opp_target_suit_mask[o]) & suit_bit) != 0U)) ||
                            (f >= 27 && opp_has_honor_meld[o])) {
                            if (d_o > flush_d1) {
                                flush_d1 = d_o;
                            }
                        }
                    } else if (opp_n_suits[o] == 0 && opp_has_honor_meld[o]) {
                        if (f >= 27 ||
                            (f < 27 &&
                             ((static_cast<u32>(opp_target_suit_mask[o]) & suit_bit) != 0U))) {
                            const float fd = 0.75F * d_o;
                            if (fd > flush_d1) {
                                flush_d1 = fd;
                            }
                        }
                    }
                }
            }
            max_danger_1meld[f] = max_d1;
            if (max_d1 <= 0.0F) {
                continue;
            }

            float dora_prox = 0.0F;
            if ((dora_mask & fbit) != 0ULL) {
                dora_prox = 1.0F;
            } else if (f < 27) {
                const int r = f % 9;
                const bool lo =
                    (r > 0) && ((dora_mask & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
                const bool hi =
                    (r < 8) && ((dora_mask & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
                if (lo || hi) {
                    dora_prox = 0.5F;
                }
            }
            if (rules.use_red_fives && is_five_type(f) &&
                ((pub_red_mask >> static_cast<u32>(kGroupOf34[static_cast<std::size_t>(f)])) &
                 1U) == 0U &&
                dora_prox < 0.5F) {
                dora_prox = 0.5F;
            }

            put_ext(f, 3, max_d1);
            put_ext(f, 4, clampf(fdiv_exact(sum_d1, 3.0F), 0.0F, 1.0F));
            put_ext(f, 5, flush_d1);
            put_ext(f, 6, clampf(max_d1 * dora_prox, 0.0F, 1.0F));
        }
    }

    // 5. Match row 38 public summary & reversal grades (cols 2, 3, 9..15).
    const int actor_pts = static_cast<int>(state.round.score[actor]) * 100;
    const int s4_pts = static_cast<int>(state.round.score[order[3]]) * 100;
    auto min_pass_grade = [&](int tgt_seat) noexcept -> int {
        const int o = (tgt_seat - actor + 3) & 3;
        const auto& sl = sl_opp[o];
        return (sl.by_other_ron < sl.by_tsumo) ? sl.by_other_ron : sl.by_tsumo;
    };
    const int g_ahead = (hero_rank > 0) ? min_pass_grade(order[hero_rank - 1]) : 0;
    const int g_first = (hero_rank > 0) ? min_pass_grade(order[0]) : 0;
    const int g_escape4 = (hero_rank == 3) ? min_pass_grade(order[2]) : 0;

    put_ext(38, 2, clampf(fdiv_exact(static_cast<float>(n_opp_1m_or_r), 3.0F), 0.0F, 1.0F));
    put_ext(38, 3, any_opp_1m_threat ? 1.0F : 0.0F);
    put_ext(38, 9, clampf(fdiv_exact(static_cast<float>(g_ahead), 13.0F), 0.0F, 1.0F));
    put_ext(38, 10, clampf(fdiv_exact(static_cast<float>(g_first), 13.0F), 0.0F, 1.0F));
    put_ext(38, 11, clampf(fdiv_exact(static_cast<float>(g_escape4), 13.0F), 0.0F, 1.0F));
    put_ext(
        38,
        12,
        (hero_rank < 3)
            ? clampf(fdiv_exact(static_cast<float>(actor_pts - s4_pts), 16000.0F), 0.0F, 3.0F)
            : 0.0F
    );
    put_ext(38, 13, (round_idx >= rlim && hero_rank == 0) ? 1.0F : 0.0F);
    put_ext(
        38,
        14,
        (round_idx >= rlim && hero_rank < 3 && (actor_pts - s4_pts) <= 12000) ? 1.0F : 0.0F
    );
    put_ext(38, 15, clampf(fdiv_exact(static_cast<float>(ev_len_v73), 96.0F), 0.0F, 1.0F));

    if (public_view || !active) {
        return false;
    }

    // 6. Hand-private Hero Seat Row 34 (16-family Miai dp_distance) & Match 38 cols 4..5.
    // Build BaseYakuDistCtx ONCE; yields hero_yd, hero_dora, hero_aka, and O(1) post-discard deltas.

    std::memcpy(h37, state.players.hand_with_red[actor], sizeof(h37));
    cur_melds = state.players.melds[actor];

    v73_fast::build_base_yaku_dist_ctx(
        h37,
        cur_melds,
        actor_mc,
        actor_concealed,
        live_or_unseen,
        round_wind,
        actor_sw,
        omote_dora,
        rules.use_red_fives,
        hero_yd_ctx
    );
    hero_dora = hero_yd_ctx.hand_omote_dora + hero_yd_ctx.ms.meld_omote_dora;
    hero_aka = hero_yd_ctx.hand_aka + hero_yd_ctx.ms.meld_aka;
    is_discard_node = (target < 0 && !state.round.kan_declared);
    YakuDist16V73 hero_yd = hero_yd_ctx.base_yd;
    if (tables.valid()) {
        const int hero_base_sh =
            is_discard_node ? static_cast<int>(sh.min_d_sh) : static_cast<int>(sh.full_sh);
        clamp_yaku_dist_to_shanten_v73(
            hero_yd,
            tables,
            h37,
            cur_melds,
            actor_mc,
            hero_base_sh > 0 ? hero_base_sh : 0
        );
    }
    auto d6 = [](u8 dist) noexcept -> float {
        return clampf(fdiv_exact(static_cast<float>(6 - static_cast<int>(dist)), 6.0F), 0.0F, 1.0F);
    };
    put_ext(34, 0, d6(hero_yd.yakuhai));
    put_ext(34, 1, d6(hero_yd.tanyao));
    put_ext(34, 2, d6(hero_yd.pinfu));
    put_ext(34, 3, d6(hero_yd.iipeikou));
    put_ext(34, 4, d6(hero_yd.toitoi));
    put_ext(34, 5, d6(hero_yd.sanankou));
    put_ext(34, 6, d6(hero_yd.sanshoku));
    put_ext(34, 7, d6(hero_yd.ittsu));
    put_ext(34, 8, d6(hero_yd.chanta));
    put_ext(34, 9, d6(hero_yd.junchan));
    put_ext(34, 10, d6(hero_yd.honroutou));
    put_ext(34, 11, d6(hero_yd.honitsu));
    put_ext(34, 12, d6(hero_yd.chinitsu));
    put_ext(34, 13, d6(hero_yd.chiitoi));
    put_ext(34, 14, d6(hero_yd.shousangen));
    put_ext(34, 15, d6(hero_yd.kokushi_yakuman));

    put_ext(38, 4, clampf(static_cast<float>(hero_dora + hero_aka) * 0.125F, 0.0F, 2.0F));
    put_ext(38, 5, open_yaku_readiness_v73(hero_yd));

    // 13-tile claim-turn delta=+1 target tile yaku readiness & est-han (O(1), S3-equivariant).
    if (!is_discard_node && out_tok_ext_39x16 != nullptr && target >= 0 &&
        target < kTileTypesWithRed) {
        const int tf = to_tile_type(target);
        if (tf >= 0 && tf < kTileTypes) {
            h37[target] = static_cast<i8>(h37[target] + 1);
            YakuDist16V73 yd_plus = compute_yaku_dist16_v73(
                h37,
                cur_melds,
                actor_mc,
                actor_concealed,
                live_or_unseen,
                round_wind,
                actor_sw
            );
            if (tables.valid()) {
                clamp_yaku_dist_to_shanten_v73(yd_plus, tables, h37, cur_melds, actor_mc, -1);
            }
            h37[target] = static_cast<i8>(h37[target] - 1);
            auto d4 = [](int dist) noexcept -> float {
                return clampf(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F);
            };
            const int d_hon =
                std::min(static_cast<int>(yd_plus.honitsu), static_cast<int>(yd_plus.chinitsu));
            const int d_ss =
                std::min(static_cast<int>(yd_plus.sanshoku), static_cast<int>(yd_plus.ittsu));
            const int d_ch = std::min(
                static_cast<int>(yd_plus.chanta),
                std::min(static_cast<int>(yd_plus.junchan), static_cast<int>(yd_plus.honroutou))
            );
            const int d_pf =
                std::min(static_cast<int>(yd_plus.pinfu), static_cast<int>(yd_plus.iipeikou));
            const int post_dora_t = hero_dora + static_cast<int>(omote_dora[tf]);
            const int post_aka_t =
                hero_aka + ((rules.use_red_fives && is_red_tile(target)) ? 1 : 0);
            const int est_h_t =
                post_dora_t + post_aka_t + best_likely_yaku_han_v73(yd_plus, actor_concealed);

            put_ext(tf, 7, d4(static_cast<int>(yd_plus.tanyao)));
            put_ext(tf, 8, d4(d_hon));
            put_ext(tf, 9, d4(static_cast<int>(yd_plus.toitoi)));
            put_ext(tf, 10, d4(d_ss));
            put_ext(tf, 11, d4(d_ch));
            put_ext(tf, 12, actor_concealed ? d4(d_pf) : 0.0F);
            put_ext(tf, 13, open_yaku_readiness_v73(yd_plus));
            put_ext(tf, 14, clampf(static_cast<float>(est_h_t) * 0.125F, 0.0F, 1.5F));
        }
    }

    // Fast leaf/imag_deals path when legal_count == 0 (or desc_bk == nullptr):
    // skips cf_ctx, Ryukyoku, OfferedWin, CandFeatFastPrecomp, post_disc_dist[34], and
    // disc_ev_buf[37] completely while keeping tok_ext 100% bit-exact and cand_feat strictly zero.
    if (!do_cand) {
        if (out_tok_ext_39x16 == nullptr || !is_discard_node) {
            return false;
        }
        auto d4 = [](int dist) noexcept -> float {
            return clampf(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F);
        };
        bool has_tenpai_ev = false;
        float best_tenpai_ev = -2.0F;
        float min_tenpai_ev = 2.0F;
        DamaScoreCtxV72 sctx_lazy{};
        bool sctx_lazy_init = false;
        u64 hm = hero_held_mask;
        while (hm != 0ULL) {
            const int f = std::countr_zero(hm);
            hm &= hm - 1ULL;
            const int rm_idx = (is_five_type(f) && h37[f] <= 0) ? to_red(f) : f;
            if (h37[rm_idx] <= 0) {
                continue;
            }
            YakuDist16V73 yd = v73_fast::eval_yaku_dist_after_remove(hero_yd_ctx, f);
            if (tables.valid()) {
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                clamp_yaku_dist_to_shanten_v73(
                    yd,
                    tables,
                    h37,
                    cur_melds,
                    actor_mc,
                    std::max(0, static_cast<int>(sh.d_min[f]))
                );
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
            }
            const int d_hon = std::min(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
            const int d_ss = std::min(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
            const int d_ch = std::min(
                static_cast<int>(yd.chanta),
                std::min(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
            );
            const int d_pf = std::min(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
            const int post_dora_f = std::max(0, hero_dora - static_cast<int>(omote_dora[f]));
            const int post_aka_f =
                std::max(0, hero_aka - ((rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0));
            const int est_h_f =
                post_dora_f + post_aka_f + best_likely_yaku_han_v73(yd, actor_concealed);

            put_ext(f, 7, d4(static_cast<int>(yd.tanyao)));
            put_ext(f, 8, d4(d_hon));
            put_ext(f, 9, d4(static_cast<int>(yd.toitoi)));
            put_ext(f, 10, d4(d_ss));
            put_ext(f, 11, d4(d_ch));
            put_ext(f, 12, actor_concealed ? d4(d_pf) : 0.0F);
            put_ext(f, 13, open_yaku_readiness_v73(yd));
            put_ext(f, 14, clampf(static_cast<float>(est_h_f) * 0.125F, 0.0F, 1.5F));

            if (actor_concealed && !actor_riichi && tables.valid() &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                const u64 f_bit = 1ULL << static_cast<u32>(f);
                DamaRiichiEvV73Out ev{};
                if (use_shared_seen && ((v73_shared_opt->tenpai_ev_mask & f_bit) != 0ULL) &&
                    v73_shared_opt->tenpai_ev_rm_idx[f] == static_cast<u8>(rm_idx)) {
                    ev = v73_shared_opt->tenpai_ev[f];
                } else {
                    if (!sctx_lazy_init) {
                        for (int p = 0; p < kPlayers; ++p) {
                            sctx_lazy.scores_pts[p] =
                                static_cast<std::int32_t>(state.round.score[p]) * 100;
                            sctx_lazy.init_wind[p] =
                                static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
                        }
                        sctx_lazy.actor = actor;
                        sctx_lazy.dealer = dealer;
                        sctx_lazy.round_num = round_idx;
                        sctx_lazy.honba = static_cast<int>(state.round.honba);
                        sctx_lazy.kyotaku = static_cast<int>(state.round.kyotaku);
                        sctx_lazy.live_wall = wall_rem;
                        sctx_lazy.unseen_total = unseen_total;
                        sctx_lazy.cert_rules =
                            agari_cert_rules_from_rule_config(rules, rlim, kTargetScore * 100);
                        sctx_lazy_init = true;
                    }
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                    const bool fur_d =
                        (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL);
                    ev = compute_v73_dama_riichi_ev(
                        tables,
                        h37,
                        cur_melds,
                        actor_mc,
                        true,
                        wm,
                        live_or_unseen,
                        round_wind,
                        actor_sw,
                        omote_dora,
                        rules.use_red_fives,
                        rules.enable_single_double_yakuman,
                        sctx_lazy,
                        hero_draws_left,
                        fur_d,
                        n_opp_threat
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                }
                put_ext(f, 0, ev.delta_ev_rii_minus_dama);
                put_ext(f, 1, ev.p_win_d);
                put_ext(f, 2, ev.p_win_r);
                if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama > best_tenpai_ev) {
                    best_tenpai_ev = ev.delta_ev_rii_minus_dama;
                }
                if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama < min_tenpai_ev) {
                    min_tenpai_ev = ev.delta_ev_rii_minus_dama;
                }
                has_tenpai_ev = true;
            }
        }
        if (has_tenpai_ev) {
            put_ext(38, 0, best_tenpai_ev);
            put_ext(38, 1, (min_tenpai_ev < -0.02F) ? 1.0F : 0.0F);
        }
        return false;
    }

    // 7. Build shared score / offered-win / Ryukyoku context (strictly omote-only, 0% ura leak).
    cert_rules = agari_cert_rules_from_rule_config(rules, rlim, kTargetScore * 100);

    for (int p = 0; p < kPlayers; ++p) {
        cf_ctx.sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
        cf_ctx.sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
    }
    cf_ctx.sctx.actor = actor;
    cf_ctx.sctx.dealer = dealer;
    cf_ctx.sctx.round_num = round_idx;
    cf_ctx.sctx.honba = static_cast<int>(state.round.honba);
    cf_ctx.sctx.kyotaku = static_cast<int>(state.round.kyotaku);
    cf_ctx.sctx.live_wall = wall_rem;
    cf_ctx.sctx.unseen_total = unseen_total;
    cf_ctx.sctx.cert_rules = cert_rules;
    cf_ctx.round_wind = round_wind;
    cf_ctx.seat_wind = actor_sw;
    cf_ctx.actor_mc = actor_mc;
    cf_ctx.actor_concealed = actor_concealed;
    cf_ctx.actor_riichi = actor_riichi;
    cf_ctx.permanent_pass_furiten = (state.players.furiten_by_pass[actor] != 0 && actor_riichi);
    return true;
}

}  // namespace hydra3::tpu_host
