#include "tests/ext_mortal_host/host_tests.hpp"

namespace hydra3_tpu_tests::ext_mortal_host {

bool test_opening_hands_and_mask(const Tables& tables) {
    MortalThreadCache cache;
    std::vector<float> obs_nchw(static_cast<std::size_t>(kMortalObsFloats));
    u8 mask46[kMortalActSpace] = {};

    EngineConfig ecfg{};
    ecfg.rules = RuleConfig::tenhou_houou();
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;

    for (int g = 0; g < 64; ++g) {
        State st{};
        u32 deal = 0U;
        reset_with_seed(tables, st, 91000ULL + static_cast<u64>(g) * 97ULL, deal, ecfg);
        encode_mortal_single(st, tables, cache, obs_nchw.data(), mask46, false, false);

        for (int i = 0; i < kMortalObsFloats; ++i) {
            if (!std::isfinite(obs_nchw[static_cast<std::size_t>(i)])) {
                std::fprintf(stderr, "FAIL[TEST 1]: non-finite obs at g=%d idx=%d\n", g, i);
                return false;
            }
        }

        // Tehai thermometer ch 0..3 must sum to 14 on opening dealer turn.
        float tehai_sum = 0.0F;
        for (int c = 0; c < 4; ++c) {
            for (int f = 0; f < kMortalLen; ++f) {
                tehai_sum += obs_at_nchw(obs_nchw, c, f);
            }
        }
        if (std::fabs(tehai_sum - 14.0F) > 1.0e-5F) {
            std::fprintf(stderr, "FAIL[TEST 1]: tehai sum=%.1f != 14 at g=%d\n", tehai_sum, g);
            return false;
        }

        // Rank one-hot (ch 15..18), kyoku one-hot (ch 19..22), shanten one-hot (ch 862..868).
        float rk_sum = 0.0F;
        float ky_sum = 0.0F;
        float sh_sum = 0.0F;
        for (int c = 15; c <= 18; ++c) {
            rk_sum += obs_at_nchw(obs_nchw, c, 0);
        }
        for (int c = 19; c <= 22; ++c) {
            ky_sum += obs_at_nchw(obs_nchw, c, 0);
        }
        for (int c = 862; c <= 868; ++c) {
            sh_sum += obs_at_nchw(obs_nchw, c, 0);
        }
        if (std::fabs(rk_sum - 1.0F) > 1.0e-5F || std::fabs(ky_sum - 1.0F) > 1.0e-5F ||
            std::fabs(sh_sum - 1.0F) > 1.0e-5F) {
            std::fprintf(
                stderr,
                "FAIL[TEST 1]: one-hot sums rk=%.1f ky=%.1f sh=%.1f at g=%d\n",
                rk_sum,
                ky_sum,
                sh_sum,
                g
            );
            return false;
        }

        // Mask46 consistency with mahcu::State legal_action_mask.
        int legal_disc_cnt = 0;
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            if (mask46[t] != 0U) {
                ++legal_disc_cnt;
                const bool ok = (st.legal_action_mask[t] != 0U) ||
                    (t == static_cast<int>(st.round.last_draw) &&
                     st.legal_action_mask[kActionTsumogiri] != 0U);
                if (!ok) {
                    std::fprintf(stderr, "FAIL[TEST 1]: illegal mask46[%d]=1 at g=%d\n", t, g);
                    return false;
                }
            }
        }
        if (legal_disc_cnt <= 0) {
            std::fprintf(stderr, "FAIL[TEST 1]: zero legal discards in mask46 at g=%d\n", g);
            return false;
        }
        if ((mask46[37] != 0U) != (st.legal_action_mask[kActionRiichi] != 0U) ||
            (mask46[43] != 0U) != (st.legal_action_mask[kActionTsumo] != 0U) ||
            (mask46[44] != 0U) != (st.legal_action_mask[kActionKyuushu] != 0U) ||
            mask46[45] != 0U) {
            std::fprintf(stderr, "FAIL[TEST 1]: special action mask46 mismatch at g=%d\n", g);
            return false;
        }
    }
    std::printf("[TEST 1] Opening hand obs + mask46 consistency across 64 seeded games: OK\n");
    return true;
}

bool test_nlc_vs_nchw_transpose(const Tables& tables) {
    MortalThreadCache cache;
    std::vector<float> obs_nchw(static_cast<std::size_t>(kMortalObsFloats));
    std::vector<float> obs_nlc(static_cast<std::size_t>(kMortalObsFloats));
    u8 mask_nchw[kMortalActSpace] = {};
    u8 mask_nlc[kMortalActSpace] = {};

    EngineConfig ecfg{};
    ecfg.rules = RuleConfig::tenhou_houou();
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;

    State st{};
    u32 deal = 0U;
    reset_with_seed(tables, st, 424242ULL, deal, ecfg);

    for (int step = 0; step < 48; ++step) {
        if (st.terminated) {
            reset_with_seed(tables, st, 424242ULL + static_cast<u64>(step), deal, ecfg);
        }
        const bool kan_sel = (step % 11 == 0);
        encode_mortal_single(st, tables, cache, obs_nchw.data(), mask_nchw, kan_sel, false);
        encode_mortal_single(st, tables, cache, obs_nlc.data(), mask_nlc, kan_sel, true);

        if (std::memcmp(mask_nchw, mask_nlc, kMortalActSpace) != 0) {
            std::fprintf(stderr, "FAIL[TEST 2]: mask46 differs between NLC/NCHW step=%d\n", step);
            return false;
        }
        for (int ch = 0; ch < kMortalInCh; ++ch) {
            for (int col = 0; col < kMortalLen; ++col) {
                const float a = obs_at_nchw(obs_nchw, ch, col);
                const float b = obs_at_nlc(obs_nlc, ch, col);
                if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 2]: transpose mismatch step=%d ch=%d col=%d nchw=%g nlc=%g\n",
                        step,
                        ch,
                        col,
                        a,
                        b
                    );
                    return false;
                }
            }
        }
        int chosen = 0;
        for (int a = 0; a < kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                chosen = a;
                break;
            }
        }
        step_with_seed(tables, st, chosen, 424242ULL, deal, ecfg);
    }
    std::printf("[TEST 2] Bit-exact NLC [34,1012] vs NCHW [1012,34] transpose (48 steps): OK\n");
    return true;
}

bool test_quick_eval_bypass(const Tables& tables) {
    // Forced single tsumogiri discard (e.g. post-Riichi).
    State st = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 22, 22, 27},
        27,
        32
    );
    std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
    std::memset(st.players.legal_action_mask[0], 0, sizeof(st.players.legal_action_mask[0]));
    st.players.riichi[0] = true;
    st.players.riichi_declared[0] = true;
    st.legal_action_mask[kActionTsumogiri] = 1U;
    st.players.legal_action_mask[0][kActionTsumogiri] = 1U;

    const int qa_on = mortal_try_quick_eval(st, true);
    const int qa_off = mortal_try_quick_eval(st, false);
    if (qa_on != kActionTsumogiri || qa_off != -1) {
        std::fprintf(
            stderr,
            "FAIL[TEST 3]: forced tsumogiri qa_on=%d (exp %d) qa_off=%d (exp -1)\n",
            qa_on,
            kActionTsumogiri,
            qa_off
        );
        return false;
    }

    // If Tsumo is also legal, quick-eval MUST NOT bypass.
    st.legal_action_mask[kActionTsumo] = 1U;
    if (mortal_try_quick_eval(st, true) != -1) {
        std::fprintf(stderr, "FAIL[TEST 3]: bypassed when Tsumo was also legal\n");
        return false;
    }

    // Non-decision Dummy state must always bypass to kActionDummy.
    std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
    st.legal_action_mask[kActionDummy] = 1U;
    if (mortal_try_quick_eval(st, true) != kActionDummy ||
        mortal_try_quick_eval(st, false) != kActionDummy) {
        std::fprintf(stderr, "FAIL[TEST 3]: non-decision kActionDummy bypass failed\n");
        return false;
    }

    // Opening hand with multiple discards must not bypass.
    State multi = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 22, 22, 27},
        27,
        60
    );
    if (mortal_try_quick_eval(multi, true) != -1) {
        std::fprintf(stderr, "FAIL[TEST 3]: multi-discard state incorrectly bypassed\n");
        return false;
    }

    std::printf("[TEST 3] Quick-eval forced tsumogiri & non-decision bypass: OK\n");
    return true;
}

bool test_sp_ev_channels(const Tables& tables) {
    MortalThreadCache cache;
    std::vector<float> obs(static_cast<std::size_t>(kMortalObsFloats));
    u8 mask46[kMortalActSpace] = {};

    // Case A: Tenpai (shanten=0 after discarding 1z=27): 123m 456m 789p 23s 55s + 1z -> waits 14s
    const State st_tp = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 22, 22, 27},
        27,
        40
    );
    encode_mortal_single(st_tp, tables, cache, obs.data(), mask46, false, false);
    const float ev_tp_100k = obs_at_nchw(obs, 889, 0);
    const float ev_tp_30k = obs_at_nchw(obs, 890, 0);
    const float tp0_east = obs_at_nchw(obs, 961, 27);
    const float wp0_east = obs_at_nchw(obs, 978, 27);
    const float ev0_east = obs_at_nchw(obs, 995, 27);
    const float wait_1s = obs_at_nchw(obs, 891 + 27, 18);
    const float wait_4s = obs_at_nchw(obs, 891 + 27, 21);
    if (!(ev_tp_100k > 0.0F && std::isfinite(ev_tp_100k) && ev_tp_30k > 0.0F &&
          std::fabs(tp0_east - 1.0F) < 1.0e-6F && wp0_east > 0.0F && wp0_east <= 1.0F &&
          std::fabs(ev0_east - 1.0F) < 1.0e-6F && wait_1s == 1.0F && wait_4s == 1.0F)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 4A]: tenpai SP channels bad: ev100k=%g ev30k=%g tp=%g wp=%g ev=%g w1s=%g "
            "w4s=%g\n",
            ev_tp_100k,
            ev_tp_30k,
            tp0_east,
            wp0_east,
            ev0_east,
            wait_1s,
            wait_4s
        );
        return false;
    }

    // Case B: 1-shanten hand (123m 456m 78p 23s 55s 1z 2z), live_wall=40 (T=10).
    const State st_1sh = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 19, 20, 22, 22, 27, 28},
        28,
        40
    );
    encode_mortal_single(st_1sh, tables, cache, obs.data(), mask46, false, false);
    const float ev_1sh = obs_at_nchw(obs, 889, 0);
    const float tp0_1sh = obs_at_nchw(obs, 961, 27);
    const float wp0_1sh = obs_at_nchw(obs, 978, 27);
    const float ev0_1sh = obs_at_nchw(obs, 995, 27);
    if (!(ev_1sh > 0.0F && std::isfinite(ev_1sh) && tp0_1sh > 0.0F && tp0_1sh <= 1.0F &&
          wp0_1sh > 0.0F && wp0_1sh <= tp0_1sh + 1.0e-5F && ev0_1sh > 0.0F && ev0_1sh <= 1.0F)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 4B]: 1-shanten SP channels bad: ev=%g tp=%g wp=%g evn=%g\n",
            ev_1sh,
            tp0_1sh,
            wp0_1sh,
            ev0_1sh
        );
        return false;
    }

    // Case C: Pass-4A exact pruning T == cur_sh == 1 (live_wall=4 -> T=1): tp > 0, wp == 0, ev == 0.
    const State st_1sh_t1 = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 19, 20, 22, 22, 27, 28},
        28,
        4
    );
    encode_mortal_single(st_1sh_t1, tables, cache, obs.data(), mask46, false, false);
    if (!(obs_at_nchw(obs, 961, 27) > 0.0F && obs_at_nchw(obs, 978, 27) == 0.0F &&
          obs_at_nchw(obs, 889, 0) == 0.0F)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 4C]: T==cur_sh==1 pruning mismatch: tp=%g wp=%g ev=%g\n",
            obs_at_nchw(obs, 961, 27),
            obs_at_nchw(obs, 978, 27),
            obs_at_nchw(obs, 889, 0)
        );
        return false;
    }

    // Case D: Pass-4A exact pruning cur_sh == 2, T == 1 (live_wall=4): tp/wp/ev == 0, ukeire kept.
    const State st_2sh_t1 = make_crafted_discard_state(
        tables,
        {0, 1, 2, 4, 5, 15, 16, 19, 20, 22, 22, 27, 28, 29},
        29,
        4
    );
    encode_mortal_single(st_2sh_t1, tables, cache, obs.data(), mask46, false, false);
    float uk_sum = 0.0F;
    for (int f = 0; f < kMortalLen; ++f) {
        uk_sum += obs_at_nchw(obs, 891 + 27, f);
    }
    if (!(obs_at_nchw(obs, 889, 0) == 0.0F && obs_at_nchw(obs, 961, 27) == 0.0F && uk_sum > 0.0F)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 4D]: T<cur_sh==2 pruning mismatch: ev=%g tp=%g uk_sum=%g\n",
            obs_at_nchw(obs, 889, 0),
            obs_at_nchw(obs, 961, 27),
            uk_sum
        );
        return false;
    }

    std::printf(
        "[TEST 4] SP EV channels + Pass-4A pruning OK | tenpai_ev=%.0f | 1sh_ev=%.0f | "
        "1sh_tp=%.3f\n",
        ev_tp_100k * 100000.0F,
        ev_1sh * 100000.0F,
        tp0_1sh
    );
    return true;
}

}  // namespace hydra3_tpu_tests::ext_mortal_host
