#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave18_wave21a_wave22b_regressions(const Tables& tb, const RuleConfig& rules) {
    static constexpr i8 kZeroDora[kTileTypes] = {};

    // Part 28d: Wave-21A / Wave-22B regression coverage for km == 3 (rc_o == 10) in T9
    // Sanshoku-Chi and T10 Sanshoku-Pon, OpenTplBuilder 64-entry capacity, pow_b1 underflow
    // re-flooring, and standalone verify_yaku guard.
    {
        float wb1_u[37];
        std::fill_n(wb1_u, 37, 1.0F);
        float wp_u[34];
        std::fill_n(wp_u, 34, 1.0F / 34.0F);

        // 28d-sanshoku-chi-km3: South seat, East round, exposed Pon(5m) (open_chow_mask == 0,
        // guaranteed_yaku == false), rc_o == 10, unseen supply 123m 123p 12s 6p6p (+ 3s).
        State st_chi{};
        reset_state(st_chi);
        st_chi.current_player = 0;
        st_chi.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st_chi.round.seat_wind[p] = static_cast<i8>(p);
        }
        st_chi.players.meld_counts[1] = 1;
        st_chi.players.is_hand_concealed[1] = false;
        st_chi.players.melds[1][0] = meld_make(kActionPon, 4, 1);
        belief_detail::BeliefGameMeta meta_chi{};
        belief_detail::build_belief_game_meta(st_chi, rules, nullptr, nullptr, meta_chi);
        const belief_detail::OpenYakuMeta& oy_chi = meta_chi.opp_yaku[0];
        if (oy_chi.open_chow_mask != 0U || oy_chi.guaranteed_yaku) {
            std::fprintf(
                stderr,
                "FAIL[28d-sanshoku-chi-km3]: unexpected open_chow_mask=0x%x guaranteed=%d\n",
                oy_chi.open_chow_mask,
                oy_chi.guaranteed_yaku ? 1 : 0
            );
            return false;
        }

        // Verify OpenTplBuilder retains >32 candidates (up to 64) without truncating T9/T10.
        int ru_full[37] = {};
        for (int f = 0; f < 34; ++f) {
            ru_full[f] = 3;
        }
        belief_detail::OpenTplBuilder b_cap{};
        if (!belief_detail::init_open_tpl_builder(b_cap, 10, 0ULL, wb1_u, wp_u, ru_full)) {
            std::fprintf(stderr, "FAIL[28d-cap]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_mask_cands(b_cap, oy_chi);
        belief_detail::add_open_yakuhai_cands(b_cap, oy_chi);
        belief_detail::add_open_ittsuu_and_sanshoku_chi_cands(b_cap, oy_chi);
        belief_detail::add_open_sanshoku_pon_cands(b_cap, oy_chi);
        if (b_cap.n_cands <= 32 || b_cap.n_cands > belief_detail::OpenTplBuilder::kMaxCands) {
            std::fprintf(
                stderr,
                "FAIL[28d-cap]: expected >32 and <=%d cands, got %d\n",
                belief_detail::OpenTplBuilder::kMaxCands,
                b_cap.n_cands
            );
            return false;
        }

        for (int mode = 0; mode < 2; ++mode) {
            int ru_init[37] = {};
            ru_init[0] = 1;
            ru_init[1] = 1;
            ru_init[2] = 1;
            ru_init[9] = 1;
            ru_init[10] = 1;
            ru_init[11] = 1;
            ru_init[18] = 1;
            ru_init[19] = 1;
            ru_init[20] = (mode == 0) ? 1 : 0;  // mode 0: +3s (complete/atodzuke); mode 1: 3s wait
            ru_init[14] = 2;  // 6p6p
            for (int tr = 0; tr < 16; ++tr) {
                int ru_loc[37];
                std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
                u8 w_o[37] = {};
                int out_wf = -1;
                u64 rng = 0x28D1000ULL + static_cast<u64>(mode) * 100ULL + static_cast<u64>(tr);
                if (!belief_detail::sample_open_yaku_constructive_tenpai(
                        &tb,
                        st_chi,
                        rules,
                        1,
                        oy_chi,
                        10,
                        0ULL,
                        wb1_u,
                        wp_u,
                        ru_loc,
                        w_o,
                        rng,
                        out_wf
                    )) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-chi-km3]: sampler failed mode=%d tr=%d\n",
                        mode,
                        tr
                    );
                    return false;
                }
                int tot_w = 0;
                for (int t = 0; t < 37; ++t) {
                    if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                        std::fprintf(
                            stderr,
                            "FAIL[28d-sanshoku-chi-km3]: conservation mode=%d tr=%d t=%d\n",
                            mode,
                            tr,
                            t
                        );
                        return false;
                    }
                    tot_w += static_cast<int>(w_o[t]);
                }
                const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
                if (tot_w != 10 || out_wf < 0 || out_wf >= 34 ||
                    ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL ||
                    (mode == 1 && out_wf != 20)) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-chi-km3]: invalid tenpai mode=%d tr=%d tot=%d wf=%d "
                        "cw=0x%llx\n",
                        mode,
                        tr,
                        tot_w,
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
                    st_chi.players.melds[1],
                    st_chi.players.meld_counts[1],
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
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-chi-km3]: missing Sanshoku-Doujun mode=%d tr=%d "
                        "has_yaku=%d\n",
                        mode,
                        tr,
                        yv.has_yaku ? 1 : 0
                    );
                    return false;
                }
            }
        }

        // 28d-sanshoku-pon-km3: South seat, East round, exposed Chi(456m) (open_pung_mask == 0,
        // guaranteed_yaku == false), rc_o == 10, unseen supply 111m 111p 11s 5p5p (+ 1s).
        State st_pon{};
        reset_state(st_pon);
        st_pon.current_player = 0;
        st_pon.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st_pon.round.seat_wind[p] = static_cast<i8>(p);
        }
        st_pon.players.meld_counts[1] = 1;
        st_pon.players.is_hand_concealed[1] = false;
        st_pon.players.melds[1][0] = meld_make(kActionChiL, 3, 3);
        belief_detail::BeliefGameMeta meta_pon{};
        belief_detail::build_belief_game_meta(st_pon, rules, nullptr, nullptr, meta_pon);
        const belief_detail::OpenYakuMeta& oy_pon = meta_pon.opp_yaku[0];
        if (oy_pon.open_pung_mask != 0U || oy_pon.guaranteed_yaku) {
            std::fprintf(
                stderr,
                "FAIL[28d-sanshoku-pon-km3]: unexpected open_pung_mask=0x%x guaranteed=%d\n",
                oy_pon.open_pung_mask,
                oy_pon.guaranteed_yaku ? 1 : 0
            );
            return false;
        }

        for (int mode = 0; mode < 2; ++mode) {
            int ru_init[37] = {};
            ru_init[0] = 3;  // 111m
            ru_init[9] = 3;  // 111p
            ru_init[18] = (mode == 0) ? 3 : 2;  // mode 0: 11s+1s; mode 1: 11s (atodzuke wait 1s)
            ru_init[13] = 2;  // 5p5p
            for (int tr = 0; tr < 16; ++tr) {
                int ru_loc[37];
                std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
                u8 w_o[37] = {};
                int out_wf = -1;
                u64 rng = 0x28D2000ULL + static_cast<u64>(mode) * 100ULL + static_cast<u64>(tr);
                if (!belief_detail::sample_open_yaku_constructive_tenpai(
                        &tb,
                        st_pon,
                        rules,
                        1,
                        oy_pon,
                        10,
                        0ULL,
                        wb1_u,
                        wp_u,
                        ru_loc,
                        w_o,
                        rng,
                        out_wf
                    )) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-pon-km3]: sampler failed mode=%d tr=%d\n",
                        mode,
                        tr
                    );
                    return false;
                }
                int tot_w = 0;
                for (int t = 0; t < 37; ++t) {
                    if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                        std::fprintf(
                            stderr,
                            "FAIL[28d-sanshoku-pon-km3]: conservation mode=%d tr=%d t=%d\n",
                            mode,
                            tr,
                            t
                        );
                        return false;
                    }
                    tot_w += static_cast<int>(w_o[t]);
                }
                const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
                if (tot_w != 10 || out_wf < 0 || out_wf >= 34 ||
                    ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL ||
                    (mode == 1 && out_wf != 18)) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-pon-km3]: invalid tenpai mode=%d tr=%d tot=%d wf=%d "
                        "cw=0x%llx\n",
                        mode,
                        tr,
                        tot_w,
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
                    st_pon.players.melds[1],
                    st_pon.players.meld_counts[1],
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
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-pon-km3]: missing Sanshoku-Doukou mode=%d tr=%d "
                        "has_yaku=%d\n",
                        mode,
                        tr,
                        yv.has_yaku ? 1 : 0
                    );
                    return false;
                }
            }
        }

        // Verify pow_b1 underflow re-flooring (def_inv_t=4.0F with b1=1e-12F) stays conserved.
        belief_detail::BeliefGameMeta meta_pow{};
        for (int t = 0; t < 20; ++t) {
            meta_pow.unseen_37[t] = 2;
        }
        meta_pow.zone_sz[0] = 13;
        meta_pow.zone_sz[1] = 13;
        meta_pow.zone_sz[2] = 0;
        meta_pow.zone_sz[3] = 14;
        float b1_tiny[4 * 37];
        std::fill_n(b1_tiny, 4 * 37, 1.0e-12F);
        u8 w4_pow[4][37] = {};
        belief_detail::sample_one_conserved_world_raw(
            meta_pow,
            b1_tiny,
            nullptr,
            0x28D3000ULL,
            0,
            true,
            4.0F,
            0.0F,
            w4_pow
        );
        if (!belief_detail::check_world_conserved(w4_pow, meta_pow.unseen_37, meta_pow.zone_sz)) {
            std::fprintf(stderr, "FAIL[28d-pow]: conservation failed under pow_b1 underflow\n");
            return false;
        }

        // Verify standalone verify_yaku=true with root_opt=nullptr still enforces wf in cw.
        u64 rng_vy = 0x28D4000ULL;
        for (int tr = 0; tr < 16; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_full, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            if (!belief_detail::sample_constructive_tenpai_hand(
                    &tb,
                    13,
                    0ULL,
                    wb1_u,
                    wp_u,
                    ru_loc,
                    w_o,
                    rng_vy,
                    out_wf,
                    belief_detail::ConstructiveFilter{},
                    nullptr,
                    nullptr,
                    -1,
                    true
                )) {
                std::fprintf(
                    stderr,
                    "FAIL[28d-vy]: standalone verify_yaku=true failed tr=%d\n",
                    tr
                );
                return false;
            }
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (out_wf < 0 || out_wf >= 34 || ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[28d-vy]: out_wf=%d not in cw=0x%llx tr=%d\n",
                    out_wf,
                    static_cast<unsigned long long>(cw),
                    tr
                );
                return false;
            }
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
