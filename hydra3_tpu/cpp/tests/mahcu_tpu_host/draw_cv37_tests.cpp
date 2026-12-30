#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_vr3_draw_cv37_unseen_accounting(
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
        // 30. VR-3 DrawCV-37 exact U_k[0..36]: sum(U_k) == unseen + 1, U_k[obs] >= 1, red-5 accounting
        //     on hands/melds/rivers/dora incl. Ankan simultaneous kan-dora + rinshan, use_red_fives=false,
        //     per_seat_queues=1, and draw_is_new == 0 on claim turns / kyoku_done / term_done
        {
            // 30a. Synthetic exact red-5 accounting across hands, rivers, melds, and Ankan kan-dora
            State s30{};
            reset_state(s30);
            s30.current_player = 0;
            s30.round.dealer = 0;
            s30.round.n_kan_doras =
                1;  // Ankan simultaneously flipped dora_indicators[1] == 0m (34)!
            s30.round.dora_indicators[0] = 0;  // 1m
            s30.round.dora_indicators[1] = 34;  // 0m (red 5m) revealed as Ankan kan-dora!
            // Seat 0 drew black 5m (4) as rinshan tile; holds 1 black 5m (drawn) + 12 other tiles
            s30.players.hand_with_red[0][4] = 1;
            s30.players.hand[0][4] = 1;
            // Seat 1 has red 5p (35) in hand
            s30.players.hand_with_red[1][35] = 1;
            s30.players.hand[1][13] = 1;
            // Seat 2 discarded red 5s (36) unclaimed in river
            s30.players.river[2][0] = river_pack_discard(36, false, false);
            s30.players.discard_counts[2] = 1;
            // Seat 3 has black 5p Pon meld (3 copies of 5p, NO red!)
            s30.players.melds[3][0] = meld_make(kActionPon, 13, 1);
            s30.players.meld_counts[3] = 1;

            u8 u37_s30[kTileTypesWithRed] = {};
            const int sum30 = vr2_detail::compute_draw_u37_post_step(s30, pool.rules(), 4, u37_s30);
            // Visible tiles at k: dora(2: 1m, 0m) + hand0(1: 5m) + hand1(1: 0p) + river2(1: 0s) + meld3(3: 5p) = 8
            // unseen_at_k = 136 - 8 = 128 => sum(U_k) = 129!
            // 5m: 0m is in dora[1], 1 black 5m drawn -> unseen_at_k has 2 black 5m + 0 red -> +1 obs(4) => u37[4]=3, u37[34]=0!
            // 5p: 0p in hand1 + 3 black 5p in meld3 -> 0 unseen! u37[13]=0, u37[35]=0!
            // 5s: 0s in river2 -> 3 black 5s unseen! u37[22]=3, u37[36]=0!
            if (sum30 != 129 || u37_s30[4] != 3U || u37_s30[34] != 0U || u37_s30[13] != 0U ||
                u37_s30[35] != 0U || u37_s30[22] != 3U || u37_s30[36] != 0U) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 30a Ankan+red5 U_k check failed (sum=%d 5m=%u/%u 5p=%u/%u "
                    "5s=%u/%u)\n",
                    sum30,
                    static_cast<unsigned>(u37_s30[4]),
                    static_cast<unsigned>(u37_s30[34]),
                    static_cast<unsigned>(u37_s30[13]),
                    static_cast<unsigned>(u37_s30[35]),
                    static_cast<unsigned>(u37_s30[22]),
                    static_cast<unsigned>(u37_s30[36])
                );
                return 1;
            }
            // Test meld_contains_red (PonRed on 5s) + unseen 0m drawn as obs_tile37 = 34
            State s30b{};
            reset_state(s30b);
            s30b.round.dora_indicators[0] = 0;
            s30b.players.hand_with_red[0][34] = 1;  // drew 0m!
            s30b.players.hand[0][4] = 1;
            s30b.players.melds[2][0] = meld_make(kActionPonRed, 22, 1);  // red 5s in meld!
            s30b.players.meld_counts[2] = 1;
            u8 u37_s30b[kTileTypesWithRed] = {};
            const int sum30b =
                vr2_detail::compute_draw_u37_post_step(s30b, pool.rules(), 34, u37_s30b);
            // Visible = 1 (dora) + 1 (0m) + 3 (5s meld) = 5 -> unseen_at_k = 131 -> sum = 132!
            // 5m: 3 black unseen + obs(0m) restored -> u37[4]=3, u37[34]=1!
            // 5p: all 4 unseen -> u37[13]=3, u37[35]=1!
            // 5s: 1 black unseen (0s in meld) -> u37[22]=1, u37[36]=0!
            if (sum30b != 132 || u37_s30b[4] != 3U || u37_s30b[34] != 1U || u37_s30b[13] != 3U ||
                u37_s30b[35] != 1U || u37_s30b[22] != 1U || u37_s30b[36] != 0U) {
                std::fprintf(stderr, "FAIL: TEST 30a-2 meld_contains_red + obs=0m check failed!\n");
                return 1;
            }
            // Test use_red_fives == false
            RuleConfig no_red_rules = pool.rules();
            no_red_rules.use_red_fives = false;
            u8 u37_nored[kTileTypesWithRed] = {};
            const int sum_nr =
                vr2_detail::compute_draw_u37_post_step(s30b, no_red_rules, 4, u37_nored);
            if (sum_nr != 132 || u37_nored[34] != 0U || u37_nored[35] != 0U ||
                u37_nored[36] != 0U || u37_nored[4] != 4U || u37_nored[13] != 4U) {
                std::fprintf(stderr, "FAIL: TEST 30a-3 use_red_fives=false check failed!\n");
                return 1;
            }

            // 30b. Live rollout verification against physical s.round.deck[] ground truth (normal,
            //      rinshan/Ankan, claims, kyoku_done, term_done) + per_seat_queues=1 fork verification
            auto compute_gt_u37_from_deck = [](const State& s, int obs_t37, u8 gt[37]) -> int {
                std::memset(gt, 0, kTileTypesWithRed);
                const int n_dora = std::min(
                    1 + clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 4),
                    kMaxDoraIndicators
                );
                const int total_kans = clamp_int(
                    static_cast<int>(s.players.n_kan[0]) + static_cast<int>(s.players.n_kan[1]) +
                        static_cast<int>(s.players.n_kan[2]) + static_cast<int>(s.players.n_kan[3]),
                    0,
                    kMaxKansPerRound
                );
                const int hi_ix = (s.round.per_seat_queues != 0U)
                    ? kFirstDrawIndex
                    : static_cast<int>(s.round.next_deck_ix);
                const int hi_c = std::min(hi_ix, kPhysicalTiles - 1);
                auto add_slot = [&](int ix) {
                    const int t = static_cast<int>(s.round.deck[ix]);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        ++gt[t];
                    }
                };
                for (int ix = 0; ix <= 8 && ix <= hi_c; ix += 2) {
                    add_slot(ix);
                }
                const int odd_hi = std::min(hi_c, kFirstDoraIndicatorIndex - 2 * n_dora);
                for (int ix = 1; ix <= odd_hi; ix += 2) {
                    add_slot(ix);
                }
                const int rin_hi = std::min(hi_c, kDeadWallTiles - 1);
                for (int ix = kRinshanIndex + total_kans; ix <= rin_hi; ++ix) {
                    add_slot(ix);
                }
                for (int ix = kDeadWallTiles; ix <= hi_c; ++ix) {
                    add_slot(ix);
                }
                int unseen_cnt = 0;
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    unseen_cnt += static_cast<int>(gt[t]);
                }
                if (obs_t37 >= 0 && obs_t37 < kTileTypesWithRed) {
                    ++gt[obs_t37];
                }
                return unseen_cnt;
            };

            // TrackC P0-2: DrawCV-37 must throw std::logic_error when privq_factorization_a == false.
            {
                MahCuTpuPool
                    dcv_no_fa(tables_dir, 16, 1, 2, 20263738ULL, 0, 16, false, 1, true, true);
                if (!expect_throws<std::logic_error>(
                        [&]() {
                            dcv_no_fa.set_emit_draw_cv37(true);
                        },
                        "TEST 30b set_emit_draw_cv37 requires privq_factorization_a=true"
                    )) {
                    return 1;
                }
            }

            constexpr int B30 = 128;
            MahCuTpuPool dcv_pool(tables_dir, B30, 2, 8, 20263737ULL, 0, 16, true, 1, true, true);
            dcv_pool.set_aivat_v28(true);
            dcv_pool.set_emit_draw_cv37(true);
            if (!dcv_pool.emit_draw_cv37() || dcv_pool.buffers(0).draw_u37_u8.ptr == nullptr) {
                std::fprintf(stderr, "FAIL: TEST 30b set_emit_draw_cv37 failed!\n");
                return 1;
            }
            dcv_pool.reset_cohort(0, false, true);

            u64 n_draws = 0;
            u64 n_rinshan = 0;
            u64 n_claims = 0;
            u64 n_kd_seen = 0;
            u64 n_td_seen = 0;
            int dcv_errs = 0;
            std::vector<i32> a30(B30, 0);
            const auto& bf30 = dcv_pool.buffers(0);
            for (int step = 0; step < 900; ++step) {
                for (int g = 0; g < B30; ++g) {
                    const State& s = dcv_pool.state(0, g);
                    int act = -1;
                    if (s.legal_action_mask[kActionTsumo] != 0U) {
                        act = kActionTsumo;
                    } else if (s.legal_action_mask[kActionRon] != 0U) {
                        act = kActionRon;
                    } else if (s.legal_action_mask[kActionOpenKan] != 0U) {
                        act = kActionOpenKan;
                    } else {
                        const int lc = bf30.legal_counts.ptr[g];
                        for (int i = 0; i < lc; ++i) {
                            const i32 cand = bf30.cand_action_id_bk.ptr[g * 32 + i];
                            if (is_self_kan_action(cand)) {
                                act = cand;
                                break;
                            }
                        }
                        if (act < 0) {
                            act = (lc > 0) ? bf30.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)]
                                           : 0;
                        }
                    }
                    a30[g] = act;
                }
                dcv_pool.step_and_encode(0, a30.data(), false, true, true, false, true);
                for (int g = 0; g < B30; ++g) {
                    const State& s = dcv_pool.state(0, g);
                    const bool kd = bf30.kyoku_done.ptr[g] != 0U;
                    const bool td = bf30.term_done.ptr[g] != 0U;
                    const bool is_new = bf30.draw_is_new.ptr[g] != 0U;
                    const int obs = static_cast<int>(bf30.draw_obs_tile37.ptr[g]);
                    const u8* u37_row = bf30.draw_u37_u8.ptr + static_cast<std::size_t>(g) * 37U;
                    int sum_u = 0;
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        sum_u += static_cast<int>(u37_row[t]);
                    }
                    if (kd || td) {
                        if (kd) {
                            ++n_kd_seen;
                        }
                        if (td) {
                            ++n_td_seen;
                        }
                        if (is_new || obs != -1 || sum_u != 0) {
                            ++dcv_errs;
                        }
                    } else if (s.round.target >= 0) {
                        ++n_claims;
                        if (is_new || obs != -1 || sum_u != 0) {
                            ++dcv_errs;
                        }
                    } else if (is_new) {
                        ++n_draws;
                        if (bf30.draw_is_rinshan.ptr[g] != 0U) {
                            ++n_rinshan;
                        }
                        if (obs != static_cast<int>(s.round.last_draw) ||
                            static_cast<int>(bf30.draw_seat.ptr[g]) !=
                                (static_cast<int>(s.current_player) & 3) ||
                            obs < 0 || obs >= kTileTypesWithRed || u37_row[obs] < 1U) {
                            ++dcv_errs;
                        } else {
                            u8 gt[kTileTypesWithRed];
                            const int unseen_k = compute_gt_u37_from_deck(s, obs, gt);
                            if (sum_u != unseen_k + 1 ||
                                std::memcmp(u37_row, gt, kTileTypesWithRed) != 0) {
                                ++dcv_errs;
                            }
                        }
                    } else {
                        if (obs != -1 || sum_u != 0) {
                            ++dcv_errs;
                        }
                    }
                }
            }

            // Also test per_seat_queues=1 cohort (cloned CRN forks)
            dcv_pool.clear_fork_snaps();
            std::vector<i32> snap_idx(B30 / 2);
            for (int i = 0; i < B30 / 2; ++i) {
                snap_idx[static_cast<std::size_t>(i)] = i;
            }
            dcv_pool.save_fork_snaps(0, snap_idx.data(), 0, B30 / 2, 0);
            dcv_pool.materialize_crn_forks(1, B30 / 2, 0xF00DCAFEULL, false, 0, true, 1);
            u64 n_ps_draws = 0;
            const auto& bf30_ps = dcv_pool.buffers(1);
            for (int step = 0; step < 80; ++step) {
                for (int g = 0; g < B30; ++g) {
                    const int lc = bf30_ps.legal_counts.ptr[g];
                    a30[g] =
                        (lc > 0) ? bf30_ps.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)] : 0;
                }
                dcv_pool.step_and_encode(1, a30.data(), false, false, true, false, true);
                for (int g = 0; g < B30; ++g) {
                    const State& s = dcv_pool.state(1, g);
                    const bool kd = bf30_ps.kyoku_done.ptr[g] != 0U;
                    const bool td = bf30_ps.term_done.ptr[g] != 0U;
                    const bool is_new = bf30_ps.draw_is_new.ptr[g] != 0U;
                    const int obs = static_cast<int>(bf30_ps.draw_obs_tile37.ptr[g]);
                    const u8* u37_row = bf30_ps.draw_u37_u8.ptr + static_cast<std::size_t>(g) * 37U;
                    if (is_new) {
                        ++n_ps_draws;
                        if (kd || td || s.terminated || obs < 0 || obs >= kTileTypesWithRed ||
                            u37_row[obs] < 1U) {
                            ++dcv_errs;
                        } else {
                            u8 gt[kTileTypesWithRed];
                            const int unseen_k = compute_gt_u37_from_deck(s, obs, gt);
                            int sum_u = 0;
                            for (int t = 0; t < kTileTypesWithRed; ++t) {
                                sum_u += static_cast<int>(u37_row[t]);
                            }
                            if (sum_u != unseen_k + 1 ||
                                std::memcmp(u37_row, gt, kTileTypesWithRed) != 0) {
                                ++dcv_errs;
                            }
                        }
                    }
                }
            }

            std::printf(
                "[TEST 30] VR-3 DrawCV-37 U_k[0..36] OK: draws=%llu rinshan=%llu claims=%llu "
                "kd=%llu td=%llu ps_draws=%llu errs=%d (0-diff vs physical deck[]!)\n",
                static_cast<unsigned long long>(n_draws),
                static_cast<unsigned long long>(n_rinshan),
                static_cast<unsigned long long>(n_claims),
                static_cast<unsigned long long>(n_kd_seen),
                static_cast<unsigned long long>(n_td_seen),
                static_cast<unsigned long long>(n_ps_draws),
                dcv_errs
            );
            if (dcv_errs != 0 || n_draws < 1000U || n_claims == 0U || n_kd_seen == 0U ||
                n_td_seen == 0U || n_ps_draws < 100U) {
                std::fprintf(stderr, "FAIL: TEST 30 DrawCV-37 verification failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
