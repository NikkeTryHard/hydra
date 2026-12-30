#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave30_open_atodzuke_coverage_no_argmax_pruning(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 16, 2);
    const RuleConfig& rules = sp.rules();
    const Tables& tb = sp.tables();
    static constexpr i8 kZeroDora[kTileTypes] = {};

    // Part 30a: Deep Report #3 sec.4 exact open-Ittsuu adversarial counterexample.
    // Open Chi(123m) + Chi(456m) (rc_o = 7), concealed supply 79m 234p 66s + 8m + 7m + 9m,
    // adversarial B1/B2 strongly preferring 7m over 8m. Verify exact 79m 234p 66s -> wait 8m
    // receives strictly positive hits (>= 1 / 256), with 100% conservation, shanten == 0,
    // and valid open Ittsuu yaku.
    int hits_ittsuu_8m = 0;
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.players.meld_counts[1] = 2;
        st.players.is_hand_concealed[1] = false;
        st.players.melds[1][0] = meld_make(kActionChiL, 0, 3);  // 123m
        st.players.melds[1][1] = meld_make(kActionChiL, 3, 3);  // 456m

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        const belief_detail::OpenYakuMeta& oy = meta.opp_yaku[0];
        if (oy.guaranteed_yaku || oy.open_chow_mask != ((1U << 0U) | (1U << 3U))) {
            std::fprintf(
                stderr,
                "FAIL[30a]: unexpected oy guaranteed=%d chow_mask=0x%x\n",
                oy.guaranteed_yaku ? 1 : 0,
                oy.open_chow_mask
            );
            return false;
        }

        int ru_init[37] = {};
        ru_init[6] = 2;  // 7m (79m + extra 7m)
        ru_init[7] = 1;  // 8m
        ru_init[8] = 2;  // 9m (79m + extra 9m)
        ru_init[10] = 1;  // 2p
        ru_init[11] = 1;  // 3p
        ru_init[12] = 1;  // 4p
        ru_init[23] = 2;  // 6s6s

        float wb1[37];
        std::fill_n(wb1, 37, 0.20F);
        wb1[6] = 0.90F;  // 7m
        wb1[7] = 0.05F;  // 8m
        wb1[8] = 0.10F;  // 9m

        float wp[34];
        std::fill_n(wp, 34, 0.001F);
        wp[6] = 0.40F;  // 7m
        wp[7] = 0.02F;  // 8m
        wp[8] = 0.02F;  // 9m

        // Sanity-verify adversarial setup: 7m is strictly the single-wait argmax, yet all three
        // feasible missing tiles (7m, 8m, 9m) are retained in the atodzuke candidate's miss_mask.
        belief_detail::OpenTplBuilder b_chk{};
        if (!belief_detail::init_open_tpl_builder(b_chk, 7, 0ULL, wb1, wp, ru_init)) {
            std::fprintf(stderr, "FAIL[30a]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_ittsuu_and_sanshoku_chi_cands(b_chk, oy);
        const float sc_7m = std::exp((b_chk.log_bf[7] + b_chk.log_bf[8]) * 0.5F) *
            (0.15F + 2.0F * wp[6] * b_chk.inv_tot_m2);
        const float sc_8m = std::exp((b_chk.log_bf[6] + b_chk.log_bf[8]) * 0.5F) *
            (0.15F + 2.0F * wp[7] * b_chk.inv_tot_m2);
        const float sc_9m = std::exp((b_chk.log_bf[6] + b_chk.log_bf[7]) * 0.5F) *
            (0.15F + 2.0F * wp[8] * b_chk.inv_tot_m2);
        bool saw_full_mask = false;
        for (int i = 0; i < b_chk.n_cands; ++i) {
            if (b_chk.cands[i].miss_mask == ((1ULL << 6U) | (1ULL << 7U) | (1ULL << 8U))) {
                saw_full_mask = true;
            }
        }
        if (!(sc_7m > sc_8m && sc_7m > sc_9m) || !saw_full_mask) {
            std::fprintf(
                stderr,
                "FAIL[30a]: setup invariant failed sc=(%.4f,%.4f,%.4f) full_mask=%d\n",
                sc_7m,
                sc_8m,
                sc_9m,
                saw_full_mask ? 1 : 0
            );
            return false;
        }

        for (int tr = 0; tr < 256; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            u64 rng = 0x30A00001ULL + static_cast<u64>(tr) * 97ULL;
            if (!belief_detail::sample_open_yaku_constructive_tenpai(
                    &tb,
                    st,
                    rules,
                    1,
                    oy,
                    7,
                    0ULL,
                    wb1,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    out_wf
                )) {
                std::fprintf(stderr, "FAIL[30a]: sampler failed tr=%d\n", tr);
                return false;
            }
            int tot_w = 0;
            for (int t = 0; t < 37; ++t) {
                if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                    std::fprintf(stderr, "FAIL[30a]: conservation failed tr=%d t=%d\n", tr, t);
                    return false;
                }
                tot_w += static_cast<int>(w_o[t]);
            }
            u8 h34[34] = {};
            belief_detail::fold34(w_o, h34);
            const int sh = belief_detail::shanten_u8(tb, h34, 2);
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (tot_w != 7 || sh != 0 || out_wf < 0 || out_wf >= 34 ||
                ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[30a]: invalid tenpai tr=%d tot=%d sh=%d wf=%d cw=0x%llx\n",
                    tr,
                    tot_w,
                    sh,
                    out_wf,
                    static_cast<unsigned long long>(cw)
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w_o[t]);
            }
            mahcu::YakuBreakdown bd{};
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                tb,
                h37,
                st.players.melds[1],
                st.players.meld_counts[1],
                out_wf,
                false,
                true,
                0,
                1,
                kZeroDora,
                rules.use_red_fives,
                &bd,
                rules.enable_single_double_yakuman
            );
            if (!yv.has_yaku || bd.yaku[mahcu::kYakuPureStraight] == 0U) {
                std::fprintf(
                    stderr,
                    "FAIL[30a]: missing open Ittsuu yaku tr=%d has_yaku=%d\n",
                    tr,
                    yv.has_yaku ? 1 : 0
                );
                return false;
            }
            if (w_o[6] == 1U && w_o[7] == 0U && w_o[8] == 1U && w_o[10] == 1U && w_o[11] == 1U &&
                w_o[12] == 1U && w_o[23] == 2U && out_wf == 7) {
                ++hits_ittsuu_8m;
            }
        }
        if (hits_ittsuu_8m < 1) {
            std::fprintf(stderr, "FAIL[30a]: 0/256 hits for non-argmax 79m 234p 66s -> wait 8m\n");
            return false;
        }
    }

    // Part 30b: Sanshoku-Chi (km = 2, rc_o = 10) with adversarial wait preference on rank 0 (1p)
    // over rank 1 (2p / 2s). Verify BOTH non-argmax rank-1 completions (2p in group 0 and 2s in
    // group 1) receive strictly positive hits across 256 trials with 100% conservation + yaku.
    int hits_chi_2p = 0;
    int hits_chi_2s = 0;
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.players.meld_counts[1] = 1;
        st.players.is_hand_concealed[1] = false;
        st.players.melds[1][0] = meld_make(kActionChiL, 0, 3);  // 123m

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        const belief_detail::OpenYakuMeta& oy = meta.opp_yaku[0];

        int ru_init[37] = {};
        ru_init[9] = 1;  // 1p
        ru_init[10] = 1;  // 2p
        ru_init[11] = 1;  // 3p
        ru_init[18] = 1;  // 1s
        ru_init[19] = 1;  // 2s
        ru_init[20] = 1;  // 3s
        ru_init[13] = 1;  // 5p
        ru_init[14] = 1;  // 6p
        ru_init[15] = 1;  // 7p
        ru_init[23] = 2;  // 6s6s

        float wb1[37];
        std::fill_n(wb1, 37, 0.20F);
        wb1[9] = 0.90F;  // 1p (rank 0 preferred)
        wb1[10] = 0.05F;  // 2p (rank 1 suppressed)
        wb1[19] = 0.05F;  // 2s (rank 1 suppressed)

        float wp[34];
        std::fill_n(wp, 34, 0.005F);
        wp[9] = 0.45F;  // 1p
        wp[10] = 0.02F;  // 2p
        wp[19] = 0.02F;  // 2s

        belief_detail::OpenTplBuilder b_chk{};
        if (!belief_detail::init_open_tpl_builder(b_chk, 10, 0ULL, wb1, wp, ru_init)) {
            std::fprintf(stderr, "FAIL[30b]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_ittsuu_and_sanshoku_chi_cands(b_chk, oy);
        const u64 exp_chi_mask = (1ULL << 9U) | (1ULL << 10U) | (1ULL << 11U) | (1ULL << 18U) |
            (1ULL << 19U) | (1ULL << 20U);
        bool saw_chi_mask = false;
        for (int i = 0; i < b_chk.n_cands; ++i) {
            if (b_chk.cands[i].miss_mask == exp_chi_mask) {
                saw_chi_mask = true;
            }
        }
        if (!saw_chi_mask) {
            std::fprintf(stderr, "FAIL[30b]: missing full 6-wait Sanshoku-Chi miss_mask\n");
            return false;
        }

        for (int tr = 0; tr < 256; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            u64 rng = 0x30B00001ULL + static_cast<u64>(tr) * 101ULL;
            if (!belief_detail::sample_open_yaku_constructive_tenpai(
                    &tb,
                    st,
                    rules,
                    1,
                    oy,
                    10,
                    0ULL,
                    wb1,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    out_wf
                )) {
                std::fprintf(stderr, "FAIL[30b]: sampler failed tr=%d\n", tr);
                return false;
            }
            int tot_w = 0;
            for (int t = 0; t < 37; ++t) {
                if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                    std::fprintf(stderr, "FAIL[30b]: conservation failed tr=%d t=%d\n", tr, t);
                    return false;
                }
                tot_w += static_cast<int>(w_o[t]);
            }
            u8 h34[34] = {};
            belief_detail::fold34(w_o, h34);
            const int sh = belief_detail::shanten_u8(tb, h34, 1);
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (tot_w != 10 || sh != 0 || out_wf < 0 || out_wf >= 34 ||
                ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[30b]: invalid tenpai tr=%d tot=%d sh=%d wf=%d\n",
                    tr,
                    tot_w,
                    sh,
                    out_wf
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w_o[t]);
            }
            mahcu::YakuBreakdown bd{};
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                tb,
                h37,
                st.players.melds[1],
                st.players.meld_counts[1],
                out_wf,
                false,
                true,
                0,
                1,
                kZeroDora,
                rules.use_red_fives,
                &bd,
                rules.enable_single_double_yakuman
            );
            if (!yv.has_yaku || bd.yaku[mahcu::kYakuMixedTripleChis] == 0U) {
                std::fprintf(stderr, "FAIL[30b]: missing Sanshoku-Doujun tr=%d\n", tr);
                return false;
            }
            if (w_o[10] == 0U && out_wf == 10) {
                ++hits_chi_2p;
            }
            if (w_o[19] == 0U && out_wf == 19) {
                ++hits_chi_2s;
            }
        }
        if (hits_chi_2p < 1 || hits_chi_2s < 1) {
            std::fprintf(
                stderr,
                "FAIL[30b]: non-argmax Sanshoku-Chi hits too low (2p=%d, 2s=%d)\n",
                hits_chi_2p,
                hits_chi_2s
            );
            return false;
        }
    }

    // Part 30c: Sanshoku-Pon (km = 2, rc_o = 10) with adversarial triplet preference on suit 0
    // (1m) over suit 1 (1p). Verify BOTH completions (1m and non-argmax 1p) receive strictly
    // positive hits across 256 trials with 100% conservation, shanten == 0, and Triple-Pons yaku.
    int hits_pon_1m = 0;
    int hits_pon_1p = 0;
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.players.meld_counts[1] = 1;
        st.players.is_hand_concealed[1] = false;
        st.players.melds[1][0] = meld_make(kActionPon, 18, 1);  // Pon 1s

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        const belief_detail::OpenYakuMeta& oy = meta.opp_yaku[0];

        int ru_init[37] = {};
        ru_init[0] = 3;  // 111m
        ru_init[9] = 3;  // 111p
        ru_init[12] = 1;  // 4p
        ru_init[13] = 1;  // 5p
        ru_init[14] = 1;  // 6p
        ru_init[22] = 2;  // 5s5s

        float wb1[37];
        std::fill_n(wb1, 37, 0.20F);
        wb1[0] = 0.90F;  // 1m (suit 0 preferred)
        wb1[9] = 0.05F;  // 1p (suit 1 suppressed)

        float wp[34];
        std::fill_n(wp, 34, 0.005F);
        wp[0] = 0.45F;  // 1m
        wp[9] = 0.02F;  // 1p

        belief_detail::OpenTplBuilder b_chk{};
        if (!belief_detail::init_open_tpl_builder(b_chk, 10, 0ULL, wb1, wp, ru_init)) {
            std::fprintf(stderr, "FAIL[30c]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_sanshoku_pon_cands(b_chk, oy);
        const u64 exp_pon_mask = (1ULL << 0U) | (1ULL << 9U);
        bool saw_pon_mask = false;
        for (int i = 0; i < b_chk.n_cands; ++i) {
            if (b_chk.cands[i].miss_mask == exp_pon_mask) {
                saw_pon_mask = true;
            }
        }
        if (!saw_pon_mask) {
            std::fprintf(stderr, "FAIL[30c]: missing full 2-wait Sanshoku-Pon miss_mask\n");
            return false;
        }

        for (int tr = 0; tr < 256; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            u64 rng = 0x30C00001ULL + static_cast<u64>(tr) * 103ULL;
            if (!belief_detail::sample_open_yaku_constructive_tenpai(
                    &tb,
                    st,
                    rules,
                    1,
                    oy,
                    10,
                    0ULL,
                    wb1,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    out_wf
                )) {
                std::fprintf(stderr, "FAIL[30c]: sampler failed tr=%d\n", tr);
                return false;
            }
            int tot_w = 0;
            for (int t = 0; t < 37; ++t) {
                if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                    std::fprintf(stderr, "FAIL[30c]: conservation failed tr=%d t=%d\n", tr, t);
                    return false;
                }
                tot_w += static_cast<int>(w_o[t]);
            }
            u8 h34[34] = {};
            belief_detail::fold34(w_o, h34);
            const int sh = belief_detail::shanten_u8(tb, h34, 1);
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (tot_w != 10 || sh != 0 || out_wf < 0 || out_wf >= 34 ||
                ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[30c]: invalid tenpai tr=%d tot=%d sh=%d wf=%d\n",
                    tr,
                    tot_w,
                    sh,
                    out_wf
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w_o[t]);
            }
            mahcu::YakuBreakdown bd{};
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                tb,
                h37,
                st.players.melds[1],
                st.players.meld_counts[1],
                out_wf,
                false,
                true,
                0,
                1,
                kZeroDora,
                rules.use_red_fives,
                &bd,
                rules.enable_single_double_yakuman
            );
            if (!yv.has_yaku || bd.yaku[mahcu::kYakuTriplePons] == 0U) {
                std::fprintf(stderr, "FAIL[30c]: missing Sanshoku-Doukou tr=%d\n", tr);
                return false;
            }
            if (w_o[0] == 2U && w_o[9] == 3U && out_wf == 0) {
                ++hits_pon_1m;
            }
            if (w_o[0] == 3U && w_o[9] == 2U && out_wf == 9) {
                ++hits_pon_1p;
            }
        }
        if (hits_pon_1m < 1 || hits_pon_1p < 1) {
            std::fprintf(
                stderr,
                "FAIL[30c]: Sanshoku-Pon hits too low (1m=%d, 1p=%d)\n",
                hits_pon_1m,
                hits_pon_1p
            );
            return false;
        }
    }

    std::printf(
        "[TEST 30] Wave-30B open atodzuke proportional missing-tile coverage (Ittsuu 8m=%d/256, "
        "Sanshoku-Chi 2p=%d/256 2s=%d/256, Sanshoku-Pon 1m=%d/256 1p=%d/256) OK\n",
        hits_ittsuu_8m,
        hits_chi_2p,
        hits_chi_2s,
        hits_pon_1m,
        hits_pon_1p
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
