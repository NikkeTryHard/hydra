#pragma once

#include "tokens_v72_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE void EncodeActorTokensV72Work::stage3() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    if (v73_shared_opt != nullptr) {
        for (int d = n_dora; d < kMaxDoraIndicators; ++d) {
            if (state.round.dora_indicators[d] >= 0) {
                dora_match_v73 = false;
                break;
            }
        }
    }

    const auto& own_disc_mask = ctx.own_disc_mask;
    const auto& riichi_disc_slot = ctx.riichi_disc_slot;
    const auto& suit_disc_cnt = ctx.suit_disc_cnt;

    for (int p = 0; p < kPlayers; ++p) {
        if (open_mc[p] == 0) {
            pc_tsumo_streak[p] = 0;
            has_pf_ted[p] = 0U;
            pf_ted_mask[p] = 0ULL;
        }
    }

    u64 genbutsu_full[3] = {};

    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        genbutsu_full[o] = own_disc_mask[op] |
            (state.players.riichi[op] ? post_riichi_disc[op] : 0ULL) | passed_mask[o];
        if (state.players.riichi[op] || open_mc[op] >= 2) {
            active_threat_mask |= 1U << static_cast<u32>(o);
        }
    }

    want_v8_opp_danger =
        (out_v8_ext_bf16 != nullptr) && !public_view && ctx.active && ctx.is_discard_node;

    for (int f = 0; f < kTileTypes; ++f) {
        const u64 fbit = 1ULL << static_cast<u32>(f);
        for (int o = 0; o < 3; ++o) {
            put(f, 96 + o, (passed_mask[o] & fbit) != 0ULL ? 1.0F : 0.0F);
        }

        float adj_kabe = 0.0F;
        float no_chance = 0.0F;
        float one_chance = 0.0F;
        if (f < 27) {
            const int r = f % 9;
            int n_sh = 0;
            int sum_sc = 0;
            if (r >= 2) {
                ++n_sh;
                const int s1 = seen[f - 2];
                const int s2 = seen[f - 1];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            if (r <= 6) {
                ++n_sh;
                const int s1 = seen[f + 1];
                const int s2 = seen[f + 2];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            adj_kabe = fdiv_exact(static_cast<float>(sum_sc), static_cast<float>(2 * n_sh));
            if (r <= 2 || r >= 6) {
                int k_min = 4;
                if (r >= 2) {
                    const int s_lo = seen[f - 2];
                    const int s_hi = seen[f - 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r >= 1 && r <= 7) {
                    const int s_lo = seen[f - 1];
                    const int s_hi = seen[f + 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r <= 6) {
                    const int s_lo = seen[f + 1];
                    const int s_hi = seen[f + 2];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                no_chance = (k_min >= 4) ? 1.0F : 0.0F;
                one_chance = (k_min == 3) ? 1.0F : 0.0F;
            }
        } else {
            adj_kabe = (seen[f] >= 3) ? 1.0F : ((seen[f] == 2) ? 0.5F : 0.0F);
        }
        put(f, 99, adj_kabe);
        put(f, 100, no_chance);
        put(f, 101, one_chance);
        put(f, 102, (early_soto_mask & fbit) != 0ULL ? 1.0F : 0.0F);

        float pf_danger = 0.0F;
        if (f < 27) {
            const int r = f % 9;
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
            int pf_cnt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (open_mc[op] > 0 && (pf_ted_mask[op] & adj_m) != 0ULL) {
                    ++pf_cnt;
                }
            }
            pf_danger = fdiv_exact(static_cast<float>(pf_cnt), 3.0F);
        }
        put(f, 103, pf_danger);

        const u16* r71 = out_bf16 + static_cast<std::size_t>(f) * kTpuTokenWidthV72;
        float v104 = 0.0F;
        if (r71[16] != 0U && seen[f] < 4) {
            v104 = 1.0F;
        } else if (r71[24] != 0U) {
            if (r71[18] == bf_sh0) {
                v104 = 1.0F;
            } else if (r71[18] == bf_sh1) {
                v104 = 0.5F;
            }
        }
        put(f, 104, v104);
        out_bf16[f * kTpuTokenWidthV72 + 105] = r71[22];
        put(f, 106, clampf(v72_detail::bf16_bits_to_float(r71[24]), 0.0F, 1.0F));

        float dora_prox = 0.0F;
        if ((dora_mask & fbit) != 0ULL) {
            dora_prox = 1.0F;
        } else if (f < 27) {
            const int r = f % 9;
            const bool lo = (r > 0) && ((dora_mask & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
            const bool hi = (r < 8) && ((dora_mask & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
            if (lo || hi) {
                dora_prox = 0.5F;
            }
        }
        put(f, 107, dora_prox);

        float max_suji_d = 0.0F;
        const bool stash_v8_opp = want_v8_opp_danger && (state.players.hand[actor][f] > 0);
        for (int o = 0; o < 3; ++o) {
            const bool opp_active = ((active_threat_mask >> static_cast<u32>(o)) & 1U) != 0U;
            if (!opp_active && !stash_v8_opp) {
                continue;
            }
            const float d = v8_opp_tile_suji_danger(f, genbutsu_full[o], seen[f]);
            if (stash_v8_opp) {
                opp_danger[o][f] = d;
            }
            if (opp_active && d > max_suji_d) {
                max_suji_d = d;
            }
        }
        tile_danger34[f] = max_suji_d;
        put(f, 108, max_suji_d);
    }

    const int next_draw_seat = (state.round.target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm =
        clampf(fdiv_exact(static_cast<float>(hero_draws_left), 18.0F), 0.0F, 1.0F);

    v72_detail::ScoreLadderGrades sl_opp_cache[3] = {};
    int hero_rank_v73 = 0;
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int row = kTileTypes + rel;
        const int p = (actor + rel) % kPlayers;
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        int dw_yakuhai_han = 0;
        int suit_mask = 0;
        bool has_honor_meld = false;
        int n_chi = 0;
        int n_pon_kan = 0;
        int chi_pos_sum = 0;
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const bool is_chi_m = meld_is_chi(mw);
            if (tf < 27) {
                suit_mask |= (1 << (tf / 9));
            } else {
                has_honor_meld = true;
            }
            if (is_chi_m) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pon_kan;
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
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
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
            const int hrk = rank_of[actor] - 1;
            hero_rank_v73 = hrk;
            const float gap_ahead = (hrk > 0)
                ? clampf(
                      fdiv_exact(
                          static_cast<float>(
                              state.round.score[order[hrk - 1]] - state.round.score[actor]
                          ),
                          300.0F
                      ),
                      0.0F,
                      1.0F
                  )
                : 0.0F;
            const float gap_behind = (hrk < 3)
                ? clampf(
                      fdiv_exact(
                          static_cast<float>(
                              state.round.score[actor] - state.round.score[order[hrk + 1]]
                          ),
                          300.0F
                      ),
                      0.0F,
                      1.0F
                  )
                : 0.0F;
            const float hero_live_w = clampf(
                v72_detail::bf16_bits_to_float(out_bf16[38 * kTpuTokenWidthV72 + 55]),
                0.0F,
                1.0F
            );
            const bool hero_fur = (out_bf16[34 * kTpuTokenWidthV72 + 53] != 0U) ||
                (out_bf16[34 * kTpuTokenWidthV72 + 54] != 0U) ||
                (out_bf16[34 * kTpuTokenWidthV72 + 55] != 0U);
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
            sl_opp_cache[o] = sl;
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
                          fdiv_exact(static_cast<float>(rstep - riichi_step[p]), 72.0F),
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

    i32 sc_sorted[4] = {};
    const int dealer_rank = rank_of[dealer] - 1;
    int n_open_callers = 0;
    int total_kans = 0;
    for (int p = 0; p < kPlayers; ++p) {
        sc_sorted[p] = state.round.score[order[p]];
        if (open_mc[p] > 0) {
            ++n_open_callers;
        }
        total_kans += static_cast<int>(state.players.n_kan[p]);
    }
    int max_opp_omc = 0;
    int opp_rii_cnt = 0;
    int min_opp_rt_slot = 999;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        if (open_mc[op] > max_opp_omc) {
            max_opp_omc = open_mc[op];
        }
        if (state.players.riichi[op]) {
            ++opp_rii_cnt;
            if (riichi_disc_slot[op] >= 0 && riichi_disc_slot[op] < min_opp_rt_slot) {
                min_opp_rt_slot = riichi_disc_slot[op];
            }
        }
    }
    put(38, 96, hero_draws_norm);
    put(38, 97, (rules.enable_west_round && round_idx >= 7 && sc_sorted[0] < 300) ? 1.0F : 0.0F);
    put(38, 98, (rules.enable_agariyame && round_idx >= 7 && dealer_rank == 0) ? 1.0F : 0.0F);
    put(38, 99, static_cast<float>(n_open_callers) * 0.25F);
    put(38, 100, clampf(static_cast<float>(max_opp_omc) * 0.25F, 0.0F, 1.0F));
    put(38, 101, fdiv_exact(static_cast<float>(opp_rii_cnt), 3.0F));
    put(38, 102, opp_rii_cnt > 0 ? 1.0F : 0.0F);
    put(38,
        103,
        min_opp_rt_slot < 999
            ? clampf(fdiv_exact(static_cast<float>(min_opp_rt_slot + 1), 18.0F), 0.0F, 1.0F)
            : 0.0F);
    put(38, 104, (state.round.kan_declared || state.round.can_after_kan) ? 1.0F : 0.0F);
    put(38, 105, clampf(static_cast<float>(total_kans) * 0.25F, 0.0F, 1.0F));
    put(38,
        106,
        clampf(fdiv_exact(static_cast<float>(sc_sorted[0] - sc_sorted[3]), 300.0F), 0.0F, 2.0F));
    put(38, 107, round_idx >= 7 ? 1.0F : 0.0F);
    put(38, 108, round_idx >= 4 ? 1.0F : 0.0F);
    put(38, 109, (round_idx >= 7 && (sc_sorted[2] - sc_sorted[3]) <= 80) ? 1.0F : 0.0F);
    put(38, 110, (round_idx >= 7 && (sc_sorted[0] - sc_sorted[1]) <= 80) ? 1.0F : 0.0F);

    if (v73_shared_opt != nullptr) {
        v73_shared_opt->valid = true;
        v73_shared_opt->public_view = public_view;
        v73_shared_opt->seen_exact = dora_match_v73;
        v73_shared_opt->has_ryukyoku = false;
        v73_shared_opt->has_offered_win = false;
        v73_shared_opt->actor = actor;
        v73_shared_opt->pub_red_mask =
            rules.use_red_fives ? static_cast<u32>(ctx.pub_red_mask) : 0U;
        v73_shared_opt->dora_mask = dora_mask;
        std::memcpy(v73_shared_opt->seen, seen, sizeof(seen));
        std::memcpy(v73_shared_opt->omote_dora, omote_dora_n, sizeof(omote_dora_n));
        std::memcpy(v73_shared_opt->passed_mask, passed_mask, sizeof(passed_mask));
        std::memcpy(v73_shared_opt->post_riichi_disc, post_riichi_disc, sizeof(post_riichi_disc));
        std::memcpy(v73_shared_opt->pc_tsumo_streak, pc_tsumo_streak, sizeof(pc_tsumo_streak));
        std::memcpy(v73_shared_opt->first_pr_slot, first_pr_slot, sizeof(first_pr_slot));
        std::memcpy(
            v73_shared_opt->own_disc_mask,
            own_disc_mask,
            sizeof(v73_shared_opt->own_disc_mask)
        );
        std::memcpy(
            v73_shared_opt->riichi_disc_slot,
            riichi_disc_slot,
            sizeof(v73_shared_opt->riichi_disc_slot)
        );
        std::memcpy(
            v73_shared_opt->suit_disc_cnt,
            suit_disc_cnt,
            sizeof(v73_shared_opt->suit_disc_cnt)
        );
        std::memcpy(
            v73_shared_opt->seat_post_riichi_push,
            seat_post_riichi_push,
            sizeof(seat_post_riichi_push)
        );
        std::memcpy(v73_shared_opt->open_mc, open_mc, sizeof(open_mc));
        std::memcpy(v73_shared_opt->genbutsu_full, genbutsu_full, sizeof(genbutsu_full));
        std::memcpy(v73_shared_opt->sl_opp, sl_opp_cache, sizeof(sl_opp_cache));
        std::memcpy(v73_shared_opt->order, order, sizeof(order));
        v73_shared_opt->hero_rank = hero_rank_v73;
        v73_shared_opt->tenpai_ev_mask = 0ULL;
    }

    // Stage 2B / 2B+ (wire_version=6, cols 112..127): leak-free offered-win, Dama-vs-Riichi
    // placement utility, Ryukyoku tenpai-vs-noten swing, and 13-tile post-call lookahead.
    // Bit-exact mirror of mahcu::encode_actor_tokens_v72; strictly zeroed on public_view or terminal.
}

}  // namespace hydra3::tpu_host
