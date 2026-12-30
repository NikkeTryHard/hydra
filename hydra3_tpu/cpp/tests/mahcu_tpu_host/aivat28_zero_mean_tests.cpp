#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_vr3_aivat28_zero_mean_and_rollout(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        // 29. VR-3 AIVAT-28: exact zero-mean over all 37 outcomes (< 1e-6), Red-5 signal,
        //     genbutsu-vs-Riichi signal, shanten-neutral dora/ukeire/wait-width signals,
        //     AivatScoreUtilCache invalidation on honba/kyotaku/u4, and legacy delta20 parity
        {
            // Build deterministic H3Grp2Mlp with realistic O(1) logit weights sensitive to scores/honba/kyotaku
            std::vector<float> flat29(hydra3::vgrp::kPayloadFloats, 0.0F);
            for (std::size_t i = 0U; i < flat29.size(); ++i) {
                const float x = static_cast<float>((static_cast<int>(i * 97U + 31U) % 201) - 100);
                flat29[i] = x * 0.012F;
            }
            hydra3::vgrp::H3Grp2Mlp vgrp29;
            vgrp29.set_flat_weights(flat29.data(), flat29.size());

            vr2_detail::AivatV28Config cfg_v28{};
            cfg_v28.vgrp = &vgrp29;
            cfg_v28.vgrp_rules = vr2_detail::vgrp_rules_from_rule_config(pool.rules(), 7);
            cfg_v28.use_red_fives = true;
            cfg_v28.vgrp_gen = 1U;
            cfg_v28.refresh_u4_bits();

            auto set_hand_from_counts = [&](State& st, int p, const i8 h37[kTileTypesWithRed]) {
                std::memcpy(st.players.hand_with_red[p], h37, kTileTypesWithRed);
                for (int f = 0; f < kTileTypes; ++f) {
                    st.players.hand[p][f] = h37[f];
                }
                st.players.hand[p][4] = static_cast<i8>(st.players.hand[p][4] + h37[34]);
                st.players.hand[p][13] = static_cast<i8>(st.players.hand[p][13] + h37[35]);
                st.players.hand[p][22] = static_cast<i8>(st.players.hand[p][22] + h37[36]);
                bool cw[kTileTypes] = {};
                hand_can_win_all(pool.tables(), st.players.hand_with_red[p], cw);
                for (int f = 0; f < kTileTypes; ++f) {
                    st.players.can_win[p][f] = cw[f];
                }
            };

            auto verify_exact_zero_mean_37 = [&](const State& pre_st,
                                                 const vr2_detail::AivatV28Config& cfg,
                                                 const char* label,
                                                 double out_max_abs[kAivat28Channels]) -> bool {
                // Compute exact pre-draw 37-tile unseen multiset U[0..36] (obs = -1)
                u8 u37_pre[kTileTypesWithRed] = {};
                const int tot_u =
                    vr2_detail::compute_draw_u37_post_step(pre_st, pool.rules(), -1, u37_pre);
                if (tot_u <= 0) {
                    std::fprintf(stderr, "FAIL: TEST 29 (%s) empty unseen pool!\n", label);
                    return false;
                }
                const int actor = static_cast<int>(pre_st.current_player) & 3;
                double wsum[4][kAivat28Channels] = {};
                for (int c = 0; c < kAivat28Channels; ++c) {
                    out_max_abs[c] = 0.0;
                }
                for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
                    if (u37_pre[t37] == 0U) {
                        continue;
                    }
                    State s_post = pre_st;
                    const int f34 = to_tile_type(t37);
                    ++s_post.players.hand_with_red[actor][t37];
                    ++s_post.players.hand[actor][f34];
                    s_post.round.last_draw = static_cast<i8>(t37);
                    s_post.round.target = -1;
                    s_post.round.draw_next = false;

                    AivatLaneState av4[4]{};
                    vr2_detail::sync_aivat_lane_state(s_post, 1U, av4);
                    for (int p = 0; p < 4; ++p) {
                        av4[p].last_draw_key = 0xFFFFFFFFU;
                    }
                    float d28[4][kAivat28Channels] = {};
                    u8 u37_chk[kTileTypesWithRed] = {};
                    bool u37_ok = false;
                    vr2_detail::aivat_observe_post_step_4p(
                        pool.tables(),
                        s_post,
                        1U,
                        av4,
                        nullptr,
                        nullptr,
                        &cfg,
                        d28,
                        nullptr,
                        u37_chk,
                        &u37_ok
                    );
                    if (!u37_ok || std::memcmp(u37_chk, u37_pre, kTileTypesWithRed) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: TEST 29 (%s) U_k[0..36] mismatch on draw t37=%d!\n",
                            label,
                            t37
                        );
                        return false;
                    }
                    const double prob =
                        static_cast<double>(u37_pre[t37]) / static_cast<double>(tot_u);
                    for (int h = 0; h < 4; ++h) {
                        for (int c = 0; c < kAivat28Channels; ++c) {
                            if (!std::isfinite(d28[h][c])) {
                                std::fprintf(
                                    stderr,
                                    "FAIL: TEST 29 (%s) non-finite d28[h=%d][c=%d] on t37=%d!\n",
                                    label,
                                    h,
                                    c,
                                    t37
                                );
                                return false;
                            }
                            wsum[h][c] += prob * static_cast<double>(d28[h][c]);
                            out_max_abs[c] =
                                std::max(out_max_abs[c], std::fabs(static_cast<double>(d28[h][c])));
                        }
                    }
                }
                double worst = 0.0;
                int worst_c = -1;
                for (int h = 0; h < 4; ++h) {
                    for (int c = 0; c < kAivat28Channels; ++c) {
                        if (std::fabs(wsum[h][c]) > worst) {
                            worst = std::fabs(wsum[h][c]);
                            worst_c = c;
                        }
                    }
                }
                if (worst >= 1.0e-6) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 29 (%s) zero-mean violation worst=%.3e on ch=%d!\n",
                        label,
                        worst,
                        worst_c
                    );
                    return false;
                }
                return true;
            };

            // 29a-1. 1-shanten state with active Riichi opponent (genbutsu + suji), unseen red-5s,
            //        omote dora, and shanten-neutral shape upgrades
            State s29_sh1{};
            reset_state(s29_sh1);
            s29_sh1.current_player = 0;
            s29_sh1.round.dealer = 0;
            s29_sh1.round.round = 6;
            s29_sh1.round.honba = 1;
            s29_sh1.round.kyotaku = 1;
            s29_sh1.round.next_deck_ix = 45;
            s29_sh1.round.last_deck_ix = 14;
            s29_sh1.round.dora_indicators[0] = 27;  // East -> South (28) is omote dora
            s29_sh1.players.is_hand_concealed[0] = true;
            i8 h0_sh1[kTileTypesWithRed] = {};
            // 1-shanten: 123m 45p 78s 22m 56m + floating 9m (13 tiles)
            h0_sh1[0] = 1;
            h0_sh1[1] = 3;
            h0_sh1[2] = 1;
            h0_sh1[4] = 1;
            h0_sh1[5] = 1;
            h0_sh1[8] = 1;
            h0_sh1[12] = 1;
            h0_sh1[13] = 1;
            h0_sh1[24] = 1;
            h0_sh1[25] = 1;
            h0_sh1[31] = 1;
            set_hand_from_counts(s29_sh1, 0, h0_sh1);
            // Seat 1 is in Riichi waiting on 3s (20), having discarded 1p (9) & 4p (12) -> 9,12 genbutsu, 15 suji!
            s29_sh1.players.riichi[1] = true;
            s29_sh1.players.is_hand_concealed[1] = true;
            s29_sh1.players.river[1][0] = river_pack_discard(9, false, false);
            s29_sh1.players.river[1][1] = river_pack_discard(12, true, false);
            s29_sh1.players.discard_counts[1] = 2;
            i8 h1_tp[kTileTypesWithRed] = {};
            h1_tp[18] = 1;
            h1_tp[19] = 1;
            h1_tp[21] = 3;
            h1_tp[22] = 3;
            h1_tp[23] = 3;
            h1_tp[32] = 2;
            set_hand_from_counts(s29_sh1, 1, h1_tp);

            double max_sh1[kAivat28Channels] = {};
            if (!verify_exact_zero_mean_37(s29_sh1, cfg_v28, "sh1-riichi-vgrp", max_sh1)) {
                return 1;
            }
            if (max_sh1[kAivat28OwnRed5] <= 1.0e-3 || max_sh1[kAivat28OppRed5] <= 1.0e-3 ||
                max_sh1[kAivat28OwnDoraKeep] <= 1.0e-3 || max_sh1[kAivat28OwnUkeireImp] <= 1.0e-3 ||
                max_sh1[kAivat28OwnSafeDraw] <= 1.0e-3 || max_sh1[kAivat28OppSafeDraw] <= 1.0e-3 ||
                max_sh1[kAivat28OwnSujiSafeDraw] <= 1.0e-3) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 29a-1 expected non-zero signals (red5=%.4f dk=%.4f uk=%.4f "
                    "safe=%.4f suji=%.4f)\n",
                    max_sh1[kAivat28OwnRed5],
                    max_sh1[kAivat28OwnDoraKeep],
                    max_sh1[kAivat28OwnUkeireImp],
                    max_sh1[kAivat28OwnSafeDraw],
                    max_sh1[kAivat28OwnSujiSafeDraw]
                );
                return 1;
            }

            // 29a-2. Dama tenpai state (sh0 == 0 && !actor_rii) verifying OwnTsumoUtil + OwnWaitWidth
            State s29_tp{};
            reset_state(s29_tp);
            s29_tp.current_player = 0;
            s29_tp.round.dealer = 0;
            s29_tp.round.round = 4;
            s29_tp.round.next_deck_ix = 40;
            s29_tp.round.last_deck_ix = 14;
            s29_tp.round.dora_indicators[0] = 0;  // 1m -> 2m (1) dora
            s29_tp.players.is_hand_concealed[0] = true;
            i8 h0_tp[kTileTypesWithRed] = {};
            // Kanchan wait on 2m (1): 1m 3m + 567p + 234s + 789s + 55p (13 tiles); drawing 4m upgrades to 2m-5m ryanmen!
            h0_tp[0] = 1;
            h0_tp[2] = 1;
            h0_tp[13] = 3;
            h0_tp[14] = 1;
            h0_tp[15] = 1;
            h0_tp[19] = 1;
            h0_tp[20] = 1;
            h0_tp[21] = 1;
            h0_tp[24] = 1;
            h0_tp[25] = 1;
            h0_tp[26] = 1;
            set_hand_from_counts(s29_tp, 0, h0_tp);
            double max_tp[kAivat28Channels] = {};
            if (!verify_exact_zero_mean_37(s29_tp, cfg_v28, "dama-tenpai-waitwidth", max_tp)) {
                return 1;
            }
            if (max_tp[kAivat28OwnTsumoUtil] <= 1.0e-3 || max_tp[kAivat28OwnWaitWidth] <= 1.0e-3) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 29a-2 expected non-zero TsumoUtil (%.4f) & WaitWidth (%.4f)\n",
                    max_tp[kAivat28OwnTsumoUtil],
                    max_tp[kAivat28OwnWaitWidth]
                );
                return 1;
            }

            // 29b. AivatScoreUtilCache invalidation on honba, kyotaku, and u4 changes!
            vr2_detail::AivatScoreUtilCache ucache{};
            State s29_c = s29_sh1;
            ++s29_c.players.hand_with_red[0][34];
            ++s29_c.players.hand[0][4];
            s29_c.round.last_draw = 34;
            auto run_cache_probe = [&](State& st, const vr2_detail::AivatV28Config& c) {
                AivatLaneState av[4]{};
                vr2_detail::sync_aivat_lane_state(st, 1U, av);
                for (int p = 0; p < 4; ++p) {
                    av[p].last_draw_key = 0xFFFFFFFFU;
                }
                float d28[4][kAivat28Channels] = {};
                vr2_detail::aivat_observe_post_step_4p(
                    pool.tables(),
                    st,
                    1U,
                    av,
                    &ucache,
                    nullptr,
                    &c,
                    d28
                );
            };
            run_cache_probe(s29_c, cfg_v28);
            const float bv0 = ucache.base_vgrp[0];
            const i32 hb0 = ucache.honba;
            const i8 ky0 = ucache.kyotaku;
            // Change ONLY honba (keep score, round, oya, init_wind identical!)
            s29_c.round.honba = 4;
            run_cache_probe(s29_c, cfg_v28);
            const float bv_honba = ucache.base_vgrp[0];
            if (ucache.honba != 4 || std::fabs(bv_honba - bv0) <= 1.0e-7F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 29b cache did not invalidate on honba change (%d->%d, bv "
                    "%.6f->%.6f)\n",
                    hb0,
                    ucache.honba,
                    static_cast<double>(bv0),
                    static_cast<double>(bv_honba)
                );
                return 1;
            }
            // Change ONLY kyotaku!
            s29_c.round.kyotaku = 3;
            run_cache_probe(s29_c, cfg_v28);
            const float bv_kyo = ucache.base_vgrp[0];
            if (ucache.kyotaku != 3 || std::fabs(bv_kyo - bv_honba) <= 1.0e-7F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 29b cache did not invalidate on kyotaku change (%d->%d, bv "
                    "%.6f->%.6f)\n",
                    static_cast<int>(ky0),
                    static_cast<int>(ucache.kyotaku),
                    static_cast<double>(bv_honba),
                    static_cast<double>(bv_kyo)
                );
                return 1;
            }
            // Change ONLY u4 payoff vector (Arena -> Avoid-4th)!
            vr2_detail::AivatV28Config cfg_avoid4 = cfg_v28;
            const float avoid4[4] = {0.0F, 0.0F, 0.0F, -1.0F};
            cfg_avoid4.set_uniform_u4(avoid4);
            run_cache_probe(s29_c, cfg_avoid4);
            const float bv_u4 = ucache.base_vgrp[0];
            if (std::fabs(bv_u4 - bv_kyo) <= 1.0e-4F ||
                std::memcmp(ucache.u4_bits, cfg_avoid4.u4_bits, sizeof(ucache.u4_bits)) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 29b cache did not invalidate on u4 change (bv %.6f->%.6f)\n",
                    static_cast<double>(bv_kyo),
                    static_cast<double>(bv_u4)
                );
                return 1;
            }

            // 29c. End-to-end MahCuTpuPool set_aivat_v28(true) rollout + bit-exact delta20 non-regression
            constexpr int B29 = 64;
            MahCuTpuPool p29_base(tables_dir, B29, 1, 4, 777888ULL, 0, 16, true, 1, true, true);
            MahCuTpuPool p29_v28(tables_dir, B29, 1, 4, 777888ULL, 0, 16, true, 1, true, true);
            p29_v28.set_aivat_v28(true);
            if (p29_base.aivat_v28() || p29_base.buffers(0).aivat_delta28.ptr != nullptr ||
                !p29_v28.aivat_v28() || p29_v28.buffers(0).aivat_delta28.ptr == nullptr) {
                std::fprintf(stderr, "FAIL: TEST 29c aivat_v28 slab allocation check failed!\n");
                return 1;
            }
            p29_base.reset_cohort(0, false, true);
            p29_v28.reset_cohort(0, false, true);
            std::vector<i32> a29(B29, 0);
            int delta20_diff = 0;
            int v28_nf = 0;
            int v28_tele_err = 0;
            int v28_hc = 0;
            std::vector<double> step_s28(
                static_cast<std::size_t>(B29) * 4U * static_cast<std::size_t>(kAivat28Channels),
                0.0
            );
            std::vector<double> kyoku_s28(step_s28.size(), 0.0);
            for (int step = 0; step < 900; ++step) {
                const auto& bb = p29_base.buffers(0);
                const auto& bv = p29_v28.buffers(0);
                for (int g = 0; g < B29; ++g) {
                    const int lc = bb.legal_counts.ptr[g];
                    a29[g] = (lc > 0) ? bb.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)] : 0;
                }
                p29_base.step_and_encode(0, a29.data(), false, true, true, false, true);
                p29_v28.step_and_encode(0, a29.data(), false, true, true, false, true);
                if (std::memcmp(
                        bb.aivat_step_delta.ptr,
                        bv.aivat_step_delta.ptr,
                        static_cast<std::size_t>(B29) * 4U * kAivatChannels * sizeof(float)
                    ) != 0) {
                    ++delta20_diff;
                }
                for (int g = 0; g < B29; ++g) {
                    const bool kd = bv.kyoku_done.ptr[g] != 0U;
                    const bool td = bv.term_done.ptr[g] != 0U;
                    const std::size_t base = static_cast<std::size_t>(g) * 4U *
                        static_cast<std::size_t>(kAivat28Channels);
                    for (std::size_t k = 0; k < 4U * kAivat28Channels; ++k) {
                        const float sv = bv.aivat_delta28.ptr[base + k];
                        const float kv = bv.aivat_kyoku_ch28.ptr[base + k];
                        if (!std::isfinite(sv) || !std::isfinite(kv)) {
                            ++v28_nf;
                        }
                        step_s28[base + k] += static_cast<double>(sv);
                        kyoku_s28[base + k] += static_cast<double>(kv);
                        if (!kd && kv != 0.0F) {
                            ++v28_tele_err;
                        }
                    }
                    if (td) {
                        ++v28_hc;
                        for (std::size_t k = 0; k < 4U * kAivat28Channels; ++k) {
                            if (std::fabs(step_s28[base + k] - kyoku_s28[base + k]) > 1.0e-3) {
                                ++v28_tele_err;
                            }
                            step_s28[base + k] = 0.0;
                            kyoku_s28[base + k] = 0.0;
                        }
                    }
                }
            }
            if (delta20_diff != 0 || v28_nf != 0 || v28_tele_err != 0 || v28_hc == 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 29c rollout check failed (d20_diff=%d nf=%d tele=%d hc=%d)\n",
                    delta20_diff,
                    v28_nf,
                    v28_tele_err,
                    v28_hc
                );
                return 1;
            }
            std::printf(
                "[TEST 29] VR-3 AIVAT-28 OK (37-outcome exact zero-mean <1e-6, Red5/Safe/Suji/"
                "DoraKeep/Ukeire/WaitWidth non-zero, cache invalidates on honba/kyotaku/u4, "
                "delta20 0-diff, hanchans=%d tele_err=0)\n",
                v28_hc
            );
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
