#include "v73_wire_ext_cpu_ref_builder.hpp"

void V73CpuRefBuilder::compute_opponents() {
    const mahcu::State& st = *st_;
    const mahcu::RuleConfig& rules = *rules_;
    int& ref_ev_len = *ref_ev_len_;

    for (int f = 0; f < 34; ++f) {
        seen[f] = mahcu::clamp_int(seen[f] + static_cast<int>(st.players.hand[actor][f]), 0, 4);
    }
    unseen_total = 0;
    for (int f = 0; f < 34; ++f) {
        live_cnt[f] = mahcu::clamp_int(4 - seen[f], 0, 4);
        unseen_total += live_cnt[f];
    }
    int seat_pc_ted[4] = {};
    mahcu::u8 seat_opened[4] = {};
    for (int stp = 0; stp < rstep; ++stp) {
        const int a = static_cast<int>(st.round.action_history[0][stp]);
        if (a < 0 || a >= 4) {
            continue;
        }
        const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(st.round.action_history[2][stp]);
        if (act >= mahcu::kActionPon && act <= mahcu::kActionChiRRed) {
            seat_opened[a] = 1U;
        } else if (seat_opened[a] != 0U && act >= 0 && act < 37 && tg != 1) {
            ++seat_pc_ted[a];
        }
    }

    mahcu::u64 genbutsu_full[3] = {};
    mahcu::v72_detail::ScoreLadderGrades sl_opp[3] = {};
    bool opp_flush_sig[3] = {};
    int opp_n_suits[3] = {};
    mahcu::u8 opp_tmask[3] = {};
    bool opp_has_hon[3] = {};
    n_opp_threat = 0;
    int n_opp_1m_or_r = 0;
    bool any_opp_1m = false;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        genbutsu_full[o] =
            own_disc_mask[op] | (st.players.riichi[op] ? post_rii_disc[op] : 0ULL) | passed_mask[o];
        sl_opp[o] = mahcu::v72_detail::compute_score_ladder(
            st.round.score,
            st.round.init_wind,
            dealer,
            static_cast<int>(st.round.kyotaku),
            static_cast<int>(st.round.honba),
            actor,
            op
        );
        const auto ms_op = mahcu::v73_detail::summarize_melds_v73(
            st.players.melds[op],
            static_cast<int>(st.players.meld_counts[op]),
            round_wind,
            static_cast<int>(st.round.seat_wind[op]) & 3,
            omote_dora,
            rules.use_red_fives
        );
        const bool is_r = (st.players.riichi[op] != 0);
        const int omc = open_mc[op];
        if (is_r || omc >= 2) {
            ++n_opp_threat;
        }
        if (is_r || omc >= 1) {
            ++n_opp_1m_or_r;
        }
        if (!is_r && omc == 1) {
            any_opp_1m = true;
        }
        const int ns = __builtin_popcount(ms_op.suit_mask & 7U);
        opp_n_suits[o] = ns;
        opp_has_hon[o] = ms_op.has_honor;
        const int dcp = static_cast<int>(st.players.discard_counts[op]);
        const int sd_tot = suit_disc_cnt[op][0] + suit_disc_cnt[op][1] + suit_disc_cnt[op][2];
        float osr = 0.0F;
        mahcu::u8 tm = 0U;
        if (ns == 1) {
            tm = static_cast<mahcu::u8>(ms_op.suit_mask & 7U);
            const int ts_s =
                ((ms_op.suit_mask & 1U) != 0U) ? 0 : (((ms_op.suit_mask & 2U) != 0U) ? 1 : 2);
            if (dcp > 0) {
                osr =
                    static_cast<float>(sd_tot - suit_disc_cnt[op][ts_s]) / static_cast<float>(dcp);
            }
        } else if (ns == 0) {
            const int msd = std::min(
                suit_disc_cnt[op][0],
                std::min(suit_disc_cnt[op][1], suit_disc_cnt[op][2])
            );
            tm = static_cast<mahcu::u8>(
                ((suit_disc_cnt[op][0] == msd) ? 1U : 0U) |
                ((suit_disc_cnt[op][1] == msd) ? 2U : 0U) |
                ((suit_disc_cnt[op][2] == msd) ? 4U : 0U)
            );
            if (dcp > 0) {
                osr = static_cast<float>(sd_tot - msd) / static_cast<float>(dcp);
            }
        }
        opp_tmask[o] = tm;
        const bool flush_s = (omc >= 1 && ns <= 1 && (omc >= 2 || osr >= 0.65F));
        opp_flush_sig[o] = flush_s;
        int min_h = 0;
        if (omc >= 1) {
            const int yf = (flush_s && !ms_op.has_honor && ns == 1)
                ? 5
                : (flush_s ? 2 : ((ms_op.yakuhai_han == 0) ? 1 : 0));
            min_h = ms_op.meld_omote_dora + ms_op.meld_aka + ms_op.yakuhai_han + yf;
        } else if (is_r) {
            min_h = 1 + ms_op.meld_omote_dora + ms_op.meld_aka;
        }
        const float spd = is_r
            ? 1.0F
            : ((omc >= 1)
                   ? std::min(
                         0.95F,
                         std::max(
                             0.0F,
                             0.22F * static_cast<float>(omc) + 0.03F * static_cast<float>(dcp) +
                                 (pc_tsumo_streak[op] >= 2 ? 0.10F : 0.0F)
                         )
                     )
                   : std::min(
                         0.65F,
                         std::max(0.0F, 0.035F * static_cast<float>(std::max(0, dcp - 4)))
                     ));
        put_ext(35 + o, 0, (!is_r && omc == 1) ? 1.0F : 0.0F);
        put_ext(35 + o, 1, (is_r || omc >= 1) ? 1.0F : 0.0F);
        put_ext(
            35 + o,
            2,
            std::min(1.5F, static_cast<float>(ms_op.meld_omote_dora + ms_op.meld_aka) * 0.125F)
        );
        put_ext(35 + o, 3, std::min(1.5F, static_cast<float>(min_h) * 0.125F));
        put_ext(35 + o, 4, spd);
        if (active) {
            int gh = 0;
            int shc = 0;
            for (int f = 0; f < 34; ++f) {
                const int hc = static_cast<int>(st.players.hand[actor][f]);
                if (hc <= 0) {
                    continue;
                }
                if (((genbutsu_full[o] >> static_cast<mahcu::u32>(f)) & 1ULL) != 0ULL) {
                    gh += hc;
                    shc += hc;
                } else if (
                    mahcu::v73_detail::tile_danger_1opp(f, genbutsu_full[o], seen[f]) <= 0.25F
                ) {
                    shc += hc;
                }
            }
            put_ext(35 + o, 5, clamp01(static_cast<float>(gh) / 14.0F));
            put_ext(35 + o, 6, clamp01(static_cast<float>(shc) / 14.0F));
        }
        put_ext(35 + o, 7, flush_s ? 1.0F : 0.0F);
        put_ext(
            35 + o,
            8,
            (omc >= 1 && !ms_op.any_outside && ms_op.yakuhai_han == 0) ? 1.0F : 0.0F
        );
        put_ext(35 + o, 9, (omc >= 1 && ms_op.yakuhai_han >= 1) ? 1.0F : 0.0F);
        put_ext(
            35 + o,
            10,
            (is_r && riichi_disc_slot[op] >= 0 && riichi_disc_slot[op] < 6) ? 1.0F : 0.0F
        );
        put_ext(35 + o, 11, (is_r && riichi_disc_slot[op] >= 12) ? 1.0F : 0.0F);
        put_ext(
            35 + o,
            12,
            (op == dealer && (is_r || omc >= 1 || seat_pr_push[op] >= 1)) ? 1.0F : 0.0F
        );
        put_ext(
            35 + o,
            13,
            (sl_opp[o].passed_by_ron >= 7 || sl_opp[o].passed_by_tsumo >= 7) ? 1.0F : 0.0F
        );
        put_ext(
            35 + o,
            14,
            (sl_opp[o].passed_by_ron >= 8 || sl_opp[o].passed_by_tsumo >= 8) ? 1.0F : 0.0F
        );
        put_ext(35 + o, 15, clamp01(static_cast<float>(seat_pc_ted[op]) / 6.0F));
    }

    std::memset(max_d1_arr, 0, sizeof(max_d1_arr));
    for (int f = 0; f < 34; ++f) {
        const mahcu::u64 fbit = 1ULL << static_cast<mahcu::u32>(f);
        const mahcu::u32 sbit = (f < 27) ? (1U << static_cast<mahcu::u32>(f / 9)) : 0U;
        float md1 = 0.0F;
        float sd1 = 0.0F;
        float fd1 = 0.0F;
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            if (!st.players.riichi[op] && open_mc[op] == 0) {
                continue;
            }
            const float d_o = mahcu::v73_detail::tile_danger_1opp(f, genbutsu_full[o], seen[f]);
            md1 = std::max(md1, d_o);
            sd1 += d_o;
            if (open_mc[op] >= 1 && opp_flush_sig[o] && d_o > 0.0F) {
                if (opp_n_suits[o] == 1) {
                    if ((f < 27 && ((static_cast<mahcu::u32>(opp_tmask[o]) & sbit) != 0U)) ||
                        (f >= 27 && opp_has_hon[o])) {
                        fd1 = std::max(fd1, d_o);
                    }
                } else if (opp_n_suits[o] == 0 && opp_has_hon[o]) {
                    if (f >= 27 ||
                        (f < 27 && ((static_cast<mahcu::u32>(opp_tmask[o]) & sbit) != 0U))) {
                        fd1 = std::max(fd1, 0.75F * d_o);
                    }
                }
            }
        }
        max_d1_arr[f] = md1;
        if (md1 > 0.0F) {
            float dp = 0.0F;
            if ((dora_mask & fbit) != 0ULL) {
                dp = 1.0F;
            } else if (f < 27) {
                const int r = f % 9;
                if ((r > 0 && ((dora_mask & (1ULL << static_cast<mahcu::u32>(f - 1))) != 0ULL)) ||
                    (r < 8 && ((dora_mask & (1ULL << static_cast<mahcu::u32>(f + 1))) != 0ULL))) {
                    dp = 0.5F;
                }
            }
            if (rules.use_red_fives && mahcu::is_five_type(f) &&
                ((pub_red_mask >> static_cast<mahcu::u32>(f / 9)) & 1U) == 0U && dp < 0.5F) {
                dp = 0.5F;
            }
            put_ext(f, 3, md1);
            put_ext(f, 4, clamp01(sd1 / 3.0F));
            put_ext(f, 5, fd1);
            put_ext(f, 6, clamp01(md1 * dp));
        }
    }

    int order[4] = {};
    int hero_rank = 0;
    for (int p = 0; p < 4; ++p) {
        const int rk = mahcu::v72_detail::seat_rank_exact(st.round.score, st.round.init_wind, p);
        order[rk] = p;
        if (p == actor) {
            hero_rank = rk;
        }
    }
    auto min_pg = [&](int seat_t) {
        const int o = (seat_t - actor + 3) & 3;
        return std::min(sl_opp[o].by_other_ron, sl_opp[o].by_tsumo);
    };
    const int g_ahead = (hero_rank > 0) ? min_pg(order[hero_rank - 1]) : 0;
    const int g_first = (hero_rank > 0) ? min_pg(order[0]) : 0;
    const int g_esc4 = (hero_rank == 3) ? min_pg(order[2]) : 0;
    const int act_pts = static_cast<int>(st.round.score[actor]) * 100;
    const int s4_pts = static_cast<int>(st.round.score[order[3]]) * 100;
    put_ext(38, 2, clamp01(static_cast<float>(n_opp_1m_or_r) / 3.0F));
    put_ext(38, 3, any_opp_1m ? 1.0F : 0.0F);
    put_ext(38, 9, clamp01(static_cast<float>(g_ahead) / 13.0F));
    put_ext(38, 10, clamp01(static_cast<float>(g_first) / 13.0F));
    put_ext(38, 11, clamp01(static_cast<float>(g_esc4) / 13.0F));
    put_ext(
        38,
        12,
        (hero_rank < 3)
            ? std::min(3.0F, std::max(0.0F, static_cast<float>(act_pts - s4_pts) / 16000.0F))
            : 0.0F
    );
    put_ext(38, 13, (round_idx >= rlim && hero_rank == 0) ? 1.0F : 0.0F);
    put_ext(
        38,
        14,
        (round_idx >= rlim && hero_rank < 3 && (act_pts - s4_pts) <= 12000) ? 1.0F : 0.0F
    );
    put_ext(38, 15, clamp01(static_cast<float>(ref_ev_len) / 96.0F));
}
