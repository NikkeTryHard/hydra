// Standalone pure-CPU verification test for Hydra3 v7.2 Mortal v4 (`0308`) TPU host encoder:
//   1. Opening-hand obs shape, finiteness, tehai/rank/kyoku/shanten planes, and mask46 consistency.
//   2. Exact bit-for-bit transpose identity between nlc_layout=true [34, 1012] and false [1012, 34].
//   3. Quick-eval bypass for forced tsumogiri and non-decision states.
//   4. SP EV/tp/wp/ukeire channels on tenpai, 1-shanten, 2-shanten, and Pass-4A T<=cur_sh pruning.
//   5. Pass-1 decode, rule_based_agari_guard (with/without Tables), Step-2 Riichi, Pass-2 kan.
//   6. Multi-threaded MortalBatchEncoder vs single-threaded encode_mortal_single bit-exact parity.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "ext_mortal_tpu.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/round.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using hydra3::tpu_ext::encode_mortal_single;
using hydra3::tpu_ext::kMortalActSpace;
using hydra3::tpu_ext::kMortalInCh;
using hydra3::tpu_ext::kMortalLen;
using hydra3::tpu_ext::kMortalObsFloats;
using hydra3::tpu_ext::mortal_decode_pass1;
using hydra3::tpu_ext::mortal_decode_pass2_kan;
using hydra3::tpu_ext::mortal_decode_step2_riichi;
using hydra3::tpu_ext::mortal_try_quick_eval;
using hydra3::tpu_ext::MortalBatchEncoder;
using hydra3::tpu_ext::MortalDecodeResult;
using hydra3::tpu_ext::MortalThreadCache;

using mahcu::EngineConfig;
using mahcu::i8;
using mahcu::kActionDummy;
using mahcu::kActionKyuushu;
using mahcu::kActionPass;
using mahcu::kActionRiichi;
using mahcu::kActionRiichiDiscardFirst;
using mahcu::kActionRiichiTsumogiri;
using mahcu::kActionRon;
using mahcu::kActionTsumo;
using mahcu::kActionTsumogiri;
using mahcu::kMaxActions;
using mahcu::kTileTypes;
using mahcu::kTileTypesWithRed;
using mahcu::kWinCurrentTile;
using mahcu::load_tables;
using mahcu::reset_state;
using mahcu::reset_with_seed;
using mahcu::RuleConfig;
using mahcu::set_player_hand;
using mahcu::State;
using mahcu::step_with_seed;
using mahcu::Tables;
using mahcu::TableSet;
using mahcu::u32;
using mahcu::u64;
using mahcu::u8;

float obs_at_nchw(const std::vector<float>& obs, int ch, int col) noexcept {
    return obs
        [static_cast<std::size_t>(ch) * static_cast<std::size_t>(kMortalLen) +
         static_cast<std::size_t>(col)];
}

float obs_at_nlc(const std::vector<float>& obs, int ch, int col) noexcept {
    return obs
        [static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalInCh) +
         static_cast<std::size_t>(ch)];
}

State make_crafted_discard_state(
    const Tables& tables,
    const std::vector<int>& tiles37,
    int last_draw,
    int live_wall_tiles
) {
    State st{};
    reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.round = 0;
    st.round.dora_indicators[0] = 0;  // 1m indicator -> 2m dora
    st.round.n_kan_doras = 0;
    st.round.last_deck_ix = 14;
    st.round.next_deck_ix = 14 + live_wall_tiles - 1;
    st.round.last_draw = static_cast<i8>(last_draw);
    st.round.target = -1;
    st.round.last_player = -1;

    i8 h37[kTileTypesWithRed] = {};
    for (int t : tiles37) {
        ++h37[t];
    }
    set_player_hand(st.players, 0, h37);

    // Pre-draw 13-tile waits for can_win.
    i8 pre37[kTileTypesWithRed] = {};
    std::memcpy(pre37, h37, sizeof(pre37));
    if (last_draw >= 0 && last_draw < kTileTypesWithRed && pre37[last_draw] > 0) {
        --pre37[last_draw];
    }
    mahcu::hand_can_win_all(tables, pre37, st.players.can_win[0]);

    for (int t = 0; t < kTileTypesWithRed; ++t) {
        if (h37[t] > 0) {
            st.legal_action_mask[t] = 1U;
            st.players.legal_action_mask[0][t] = 1U;
        }
    }
    st.legal_action_mask[kActionTsumogiri] = 1U;
    st.players.legal_action_mask[0][kActionTsumogiri] = 1U;
    return st;
}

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

bool test_decode_agari_guard_and_pass2(const Tables& tables) {
    // 5A. South-4, non-dealer, 4th place, 1-han 30-fu Ron (1000 pts) leaves hero in 4th -> reject!
    State st_ag =
        make_crafted_discard_state(tables, {1, 2, 3, 4, 5, 6, 10, 11, 12, 19, 20, 22, 22}, -1, 20);
    st_ag.current_player = 1;
    st_ag.round.dealer = 0;
    st_ag.round.round = 7;  // South-4 (All-Last)
    st_ag.round.seat_wind[1] = 1;
    st_ag.round.score[0] = 400;  // 40000 (stays >= 30000 even after paying 8000 Mangan)
    st_ag.round.score[1] = 100;  // 10000 (4th)
    st_ag.round.score[2] = 260;  // 26000
    st_ag.round.score[3] = 240;  // 24000
    st_ag.round.target = 21;  // 4s -> Tanyao + Pinfu + Sanshoku + Dora = 5-han Mangan (8000 pts)
    st_ag.round.last_player = 0;
    i8 h_p1[kTileTypesWithRed] = {};
    for (int t : {1, 2, 3, 4, 5, 6, 10, 11, 12, 19, 20, 22, 22}) {
        ++h_p1[t];
    }
    set_player_hand(st_ag.players, 1, h_p1);
    st_ag.players.has_yaku[1][kWinCurrentTile] = true;
    st_ag.players.fan[1][kWinCurrentTile] = 5;  // Matches exact 5-han Mangan (8000 -> still 4th)
    st_ag.players.fu[1][kWinCurrentTile] = 30;
    std::memset(st_ag.legal_action_mask, 0, sizeof(st_ag.legal_action_mask));
    std::memset(st_ag.players.legal_action_mask[1], 0, sizeof(st_ag.players.legal_action_mask[1]));
    st_ag.legal_action_mask[kActionRon] = 1U;
    st_ag.legal_action_mask[kActionPass] = 1U;
    st_ag.players.legal_action_mask[1][kActionRon] = 1U;
    st_ag.players.legal_action_mask[1][kActionPass] = 1U;

    float q46[kMortalActSpace];
    u8 mask46[kMortalActSpace] = {};
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[43] = 1U;
    mask46[45] = 1U;
    q46[43] = 5.0F;
    q46[45] = 1.0F;

    const MortalDecodeResult ag_tbl = mortal_decode_pass1(st_ag, q46, mask46, true, &tables);
    const MortalDecodeResult ag_notbl = mortal_decode_pass1(st_ag, q46, mask46, true, nullptr);
    const MortalDecodeResult ag_off = mortal_decode_pass1(st_ag, q46, mask46, false, &tables);
    if (ag_tbl.mahcu_action != kActionPass || ag_notbl.mahcu_action != kActionPass ||
        ag_off.mahcu_action != kActionRon) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5A]: agari_guard tbl=%d notbl=%d off=%d\n",
            ag_tbl.mahcu_action,
            ag_notbl.mahcu_action,
            ag_off.mahcu_action
        );
        return false;
    }

    // 5A2. When winning escapes 4th place (25000 + 3900 = 28900 > 27000), agari_guard ALLOWS Ron!
    st_ag.round.score[1] = 250;
    const MortalDecodeResult ag_ok_tbl = mortal_decode_pass1(st_ag, q46, mask46, true, &tables);
    const MortalDecodeResult ag_ok_notbl = mortal_decode_pass1(st_ag, q46, mask46, true, nullptr);
    if (ag_ok_tbl.mahcu_action != kActionRon || ag_ok_notbl.mahcu_action != kActionRon) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5A2]: agari_guard escape-4th tbl=%d notbl=%d\n",
            ag_ok_tbl.mahcu_action,
            ag_ok_notbl.mahcu_action
        );
        return false;
    }

    // 5B0. Single-discard Riichi hand (123m 456m 789p 23s 55s + 1z): directly emits fused 124!
    State st_r1 = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 22, 22, 27},
        27,
        40
    );
    st_r1.legal_action_mask[kActionRiichi] = 1U;
    st_r1.players.legal_action_mask[0][kActionRiichi] = 1U;
    std::memset(mask46, 0, sizeof(mask46));
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[37] = 1U;
    mask46[27] = 1U;
    q46[37] = 10.0F;
    q46[27] = 1.0F;
    const MortalDecodeResult r1_tbl = mortal_decode_pass1(st_r1, q46, mask46, true, &tables);
    const MortalDecodeResult r1_notbl = mortal_decode_pass1(st_r1, q46, mask46, true, nullptr);
    if (r1_tbl.needs_step2_riichi || r1_notbl.needs_step2_riichi ||
        r1_tbl.mahcu_action != kActionRiichiTsumogiri ||
        r1_notbl.mahcu_action != kActionRiichiTsumogiri) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5B0]: single-discard Riichi tbl=%d notbl=%d\n",
            r1_tbl.mahcu_action,
            r1_notbl.mahcu_action
        );
        return false;
    }

    // 5B. Multi-discard Riichi hand: 123m 456m 789p 234s 55s -> discarding 2s(19) OR 5s(22) tenpai!
    State st_r2 = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 21, 22, 22},
        22,
        40
    );
    st_r2.legal_action_mask[kActionRiichi] = 1U;
    st_r2.players.legal_action_mask[0][kActionRiichi] = 1U;
    std::memset(mask46, 0, sizeof(mask46));
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[37] = 1U;
    mask46[19] = 1U;
    mask46[22] = 1U;
    q46[37] = 10.0F;
    q46[19] = 1.0F;
    q46[22] = 2.0F;

    const MortalDecodeResult r2_tbl = mortal_decode_pass1(st_r2, q46, mask46, true, &tables);
    const MortalDecodeResult r2_notbl = mortal_decode_pass1(st_r2, q46, mask46, true, nullptr);
    if (!r2_tbl.needs_step2_riichi || !r2_notbl.needs_step2_riichi) {
        std::fprintf(stderr, "FAIL[TEST 5B]: expected needs_step2_riichi=true\n");
        return false;
    }

    // Encode Step-2 Riichi via MortalBatchEncoder::prepare_pass2_batch and decode fused action.
    MortalBatchEncoder enc(2);
    const int p2_lanes[1] = {0};
    const u8 p2_is_kan[1] = {0U};
    std::vector<float> obs_p2(static_cast<std::size_t>(kMortalObsFloats));
    u8 mask_p2[kMortalActSpace] = {};
    enc.prepare_pass2_batch(&st_r2, tables, p2_lanes, p2_is_kan, 1, false, obs_p2.data(), mask_p2);
    if (obs_at_nchw(obs_p2, 878, 0) != 1.0F || obs_at_nchw(obs_p2, 879, 0) != 0.0F ||
        mask_p2[19] != 1U || mask_p2[22] != 1U || mask_p2[37] != 0U) {
        std::fprintf(stderr, "FAIL[TEST 5B]: Step-2 Riichi obs/mask mutation mismatch\n");
        return false;
    }
    q46[19] = 3.0F;
    q46[22] = 8.0F;  // last_draw == 22 -> kActionRiichiTsumogiri (124)
    const int r_act_tsumo = mortal_decode_step2_riichi(st_r2, q46, mask_p2);
    q46[19] = 9.0F;  // tedashi 2s(19) -> 87 + 19 = 106
    const int r_act_ted = mortal_decode_step2_riichi(st_r2, q46, mask_p2);
    if (r_act_tsumo != kActionRiichiTsumogiri || r_act_ted != (kActionRiichiDiscardFirst + 19)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5B]: Step-2 Riichi decode tsumo=%d ted=%d\n",
            r_act_tsumo,
            r_act_ted
        );
        return false;
    }

    // 5C. Multi-candidate self-kan -> Pass-2 kan_select.
    State st_k2 = make_crafted_discard_state(
        tables,
        {0, 0, 0, 0, 9, 9, 9, 9, 18, 19, 20, 27, 27, 28},
        28,
        40
    );
    st_k2.legal_action_mask[37 + 0] = 1U;
    st_k2.legal_action_mask[37 + 9] = 1U;
    st_k2.players.legal_action_mask[0][37 + 0] = 1U;
    st_k2.players.legal_action_mask[0][37 + 9] = 1U;
    std::memset(mask46, 0, sizeof(mask46));
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[42] = 1U;
    q46[42] = 7.0F;
    const MortalDecodeResult k2_res = mortal_decode_pass1(st_k2, q46, mask46, true, &tables);
    if (!k2_res.needs_pass2_kan) {
        std::fprintf(stderr, "FAIL[TEST 5C]: expected needs_pass2_kan=true\n");
        return false;
    }
    const u8 p2_kan_flag[1] = {1U};
    enc.prepare_pass2_batch(
        &st_k2,
        tables,
        p2_lanes,
        p2_kan_flag,
        1,
        false,
        obs_p2.data(),
        mask_p2
    );
    if (obs_at_nchw(obs_p2, 870, 0) != 1.0F || mask_p2[0] != 1U || mask_p2[9] != 1U ||
        mask_p2[42] != 0U) {
        std::fprintf(stderr, "FAIL[TEST 5C]: Pass-2 kan obs/mask mismatch\n");
        return false;
    }
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    q46[0] = 2.0F;
    q46[9] = 6.0F;
    if (mortal_decode_pass2_kan(st_k2, q46, mask_p2) != (37 + 9)) {
        std::fprintf(stderr, "FAIL[TEST 5C]: Pass-2 kan decode mismatch\n");
        return false;
    }

    std::printf("[TEST 5] Pass-1 agari_guard + Step-2 Riichi + Pass-2 kan_select: OK\n");
    return true;
}

bool test_multithreaded_batch_parity(const Tables& tables) {
    constexpr int kN = 48;
    EngineConfig ecfg{};
    ecfg.rules = RuleConfig::tenhou_houou();
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;

    std::vector<State> states(kN);
    std::vector<int> active_lanes(kN);
    for (int g = 0; g < kN; ++g) {
        u32 deal = 0U;
        reset_with_seed(tables, states[g], 777000ULL + static_cast<u64>(g) * 131ULL, deal, ecfg);
        const int n_steps = (g % 17);
        for (int s = 0; s < n_steps && !states[g].terminated; ++s) {
            int act = 0;
            for (int a = 0; a < kMaxActions; ++a) {
                if (states[g].legal_action_mask[a] != 0U) {
                    act = a;
                    break;
                }
            }
            step_with_seed(tables, states[g], act, 777000ULL + static_cast<u64>(g), deal, ecfg);
        }
        if (g % 8 == 3) {
            // Force a quick-eval tsumogiri lane inside the mixed batch.
            std::memset(states[g].legal_action_mask, 0, sizeof(states[g].legal_action_mask));
            states[g].legal_action_mask[kActionTsumogiri] = 1U;
            states[g].round.target = -1;
            if (states[g].round.last_draw < 0) {
                states[g].round.last_draw = 0;
            }
        }
        active_lanes[g] = g;
    }

    MortalBatchEncoder enc(4);
    MortalThreadCache ref_cache;
    for (const bool nlc : {true, false}) {
        std::vector<int> nn_lanes(kN, -1);
        std::vector<int> quick_actions(kN, -2);
        std::vector<float> batch_obs(
            static_cast<std::size_t>(kN) * static_cast<std::size_t>(kMortalObsFloats)
        );
        std::vector<u8> batch_mask(
            static_cast<std::size_t>(kN) * static_cast<std::size_t>(kMortalActSpace)
        );

        const int n_nn = enc.prepare_pass1_batch(
            states.data(),
            tables,
            active_lanes.data(),
            kN,
            true,
            nlc,
            nn_lanes.data(),
            batch_obs.data(),
            batch_mask.data(),
            quick_actions.data()
        );

        int expected_nn = 0;
        std::vector<float> ref_obs(static_cast<std::size_t>(kMortalObsFloats));
        u8 ref_mask[kMortalActSpace] = {};
        for (int i = 0; i < kN; ++i) {
            const int qa = mortal_try_quick_eval(states[i], true);
            if (qa >= 0) {
                if (quick_actions[i] != qa) {
                    std::fprintf(stderr, "FAIL[TEST 6]: quick_actions[%d] mismatch\n", i);
                    return false;
                }
            } else {
                if (quick_actions[i] != -1 || nn_lanes[expected_nn] != i) {
                    std::fprintf(stderr, "FAIL[TEST 6]: nn_lanes compaction mismatch at %d\n", i);
                    return false;
                }
                encode_mortal_single(
                    states[i],
                    tables,
                    ref_cache,
                    ref_obs.data(),
                    ref_mask,
                    false,
                    nlc
                );
                const float* got_obs = batch_obs.data() +
                    static_cast<std::size_t>(expected_nn) *
                        static_cast<std::size_t>(kMortalObsFloats);
                const u8* got_mask = batch_mask.data() +
                    static_cast<std::size_t>(expected_nn) *
                        static_cast<std::size_t>(kMortalActSpace);
                if (std::memcmp(got_obs, ref_obs.data(), ref_obs.size() * sizeof(float)) != 0 ||
                    std::memcmp(got_mask, ref_mask, kMortalActSpace) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 6]: MT vs ST obs/mask mismatch at g=%d nlc=%d\n",
                        i,
                        nlc ? 1 : 0
                    );
                    return false;
                }
                ++expected_nn;
            }
        }
        if (n_nn != expected_nn || expected_nn == kN) {
            std::fprintf(
                stderr,
                "FAIL[TEST 6]: n_nn=%d expected_nn=%d kN=%d\n",
                n_nn,
                expected_nn,
                kN
            );
            return false;
        }
    }

    std::printf(
        "[TEST 6] Multi-threaded MortalBatchEncoder vs single-thread bit-exact parity: OK\n"
    );
    return true;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    TableSet tset{};
    std::string err;
    if (!load_tables(tables_dir, tset, err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), err.c_str());
        return 1;
    }
    const Tables& tables = tset.view;

    if (!test_opening_hands_and_mask(tables)) {
        return 1;
    }
    if (!test_nlc_vs_nchw_transpose(tables)) {
        return 1;
    }
    if (!test_quick_eval_bypass(tables)) {
        return 1;
    }
    if (!test_sp_ev_channels(tables)) {
        return 1;
    }
    if (!test_decode_agari_guard_and_pass2(tables)) {
        return 1;
    }
    if (!test_multithreaded_batch_parity(tables)) {
        return 1;
    }

    std::printf("ALL Mortal v4 TPU host tests PASSED!\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", e.what());
    return 1;
}
