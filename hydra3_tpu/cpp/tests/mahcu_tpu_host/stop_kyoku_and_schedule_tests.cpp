#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_layer2_stop_at_kyoku_freeze(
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
        // 6. Bet #1 Layer-2 stop_at_kyoku=true freeze verification (both kyoku_done && !term_done and term_done)
        {
            pool.reset_cohort(2, false);
            // Advance cohort 2 with stop_at_kyoku=false first for 700 ticks so we have a mix of mid-hanchan and South-4 states
            for (int step = 0; step < 700; ++step) {
                const auto& bf2 = pool.buffers(2);
                std::vector<i32> sacts(B, 0);
                for (int g = 0; g < B; ++g) {
                    const int lc = bf2.legal_counts.ptr[g];
                    sacts[g] = (lc > 0) ? bf2.cand_action_id_bk.ptr[g * 32] : 0;
                }
                pool.step_and_encode(2, sacts.data(), false, true, true, false);
            }
            // Snapshot all B lanes and materialize 256 pairs into cohort 2 so fork_frozen starts clean=0
            std::vector<i32> all_idx(B / 2);
            for (int i = 0; i < B / 2; ++i) {
                all_idx[i] = i;
            }
            pool.clear_fork_snaps();
            pool.save_fork_snaps(2, all_idx.data(), 0, B / 2, 300);
            pool.materialize_crn_forks(2, B / 2, 0xFACEB00CULL, false, 0, true);

            std::vector<u8> frozen_seen(B, 0U);
            std::vector<u8> frozen_is_term(B, 0U);
            std::vector<State> saved_state(B);
            std::vector<u16> saved_pub(
                static_cast<std::size_t>(B) * static_cast<std::size_t>(kTpuTokenFloatsV72),
                0U
            );
            std::vector<u16> saved_pad128(static_cast<std::size_t>(B) * 39U * 128U, 0U);
            std::vector<u32> saved_ev(static_cast<std::size_t>(B) * 72U, 0U);
            std::vector<i32> saved_el(B, -1);
            std::vector<i32> saved_lc(B, -1);
            std::vector<i32> saved_seat(B, -1);
            std::vector<i32> saved_scores(static_cast<std::size_t>(B) * 4U, 0);

            int kyoku_only_freezes = 0;
            int term_freezes = 0;
            int freeze_violations = 0;
            for (int step = 0; step < 200; ++step) {
                const auto& bf2 = pool.buffers(2);
                std::vector<i32> kacts(B, 0);
                for (int g = 0; g < B; ++g) {
                    if (bf2.fork_frozen.ptr[g] != 0U) {
                        // Deliberately pass a non-zero action to frozen lanes to prove they are never stepped
                        kacts[g] = 5;
                    } else {
                        const int lc = bf2.legal_counts.ptr[g];
                        kacts[g] = (lc > 0) ? bf2.cand_action_id_bk.ptr[g * 32] : 0;
                    }
                }
                pool.step_and_encode(2, kacts.data(), false, false, true, true);

                for (int g = 0; g < B; ++g) {
                    if (frozen_seen[g] != 0U) {
                        // Must stay frozen with one-shot flags zeroed and post-kyoku buffers untouched
                        if (bf2.fork_frozen.ptr[g] != 1U || bf2.kyoku_done.ptr[g] != 0U ||
                            bf2.term_done.ptr[g] != 0U || bf2.step_call_opp.ptr[g] != 0U ||
                            bf2.step_call_chosen.ptr[g] != 0U || bf2.step_riichi_opp.ptr[g] != 0U ||
                            bf2.step_riichi_ch.ptr[g] != 0U || bf2.step_win_legal.ptr[g] != 0U ||
                            bf2.step_win_chosen.ptr[g] != 0U || bf2.step_ron.ptr[g] != 0U ||
                            bf2.step_tsumo.ptr[g] != 0U) {
                            ++freeze_violations;
                        }
                        for (int p = 0; p < 4; ++p) {
                            if (bf2.ds4_pts.ptr[g * 4 + p] != 0.0F) {
                                ++freeze_violations;
                            }
                        }
                        if (std::memcmp(&pool.state(2, g), &saved_state[g], sizeof(State)) != 0) {
                            ++freeze_violations;
                        }
                        if (frozen_is_term[g] == 0U) {
                            const std::size_t gu = static_cast<std::size_t>(g);
                            if (bf2.is_terminated.ptr[g] != 0U ||
                                bf2.event_lens.ptr[g] != saved_el[g] ||
                                bf2.legal_counts.ptr[g] != saved_lc[g] ||
                                bf2.actor_seat.ptr[g] != saved_seat[g] ||
                                std::memcmp(
                                    bf2.scores4.ptr + gu * 4U,
                                    saved_scores.data() + gu * 4U,
                                    4U * sizeof(i32)
                                ) != 0 ||
                                std::memcmp(
                                    bf2.tok_pub.ptr +
                                        gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                    saved_pub.data() +
                                        gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                                ) != 0 ||
                                std::memcmp(
                                    bf2.tok_pub_pad128.ptr + gu * 39U * 128U,
                                    saved_pad128.data() + gu * 39U * 128U,
                                    39U * 128U * sizeof(u16)
                                ) != 0 ||
                                std::memcmp(
                                    bf2.events_u32.ptr + gu * 72U,
                                    saved_ev.data() + gu * 72U,
                                    72U * sizeof(u32)
                                ) != 0) {
                                ++freeze_violations;
                            }
                        }
                    } else if (bf2.kyoku_done.ptr[g] != 0U || bf2.term_done.ptr[g] != 0U) {
                        if (bf2.fork_frozen.ptr[g] != 1U) {
                            ++freeze_violations;
                        }
                        frozen_seen[g] = 1U;
                        frozen_is_term[g] = bf2.term_done.ptr[g];
                        saved_state[g] = pool.state(2, g);
                        if (bf2.term_done.ptr[g] == 0U) {
                            ++kyoku_only_freezes;
                            const std::size_t gu = static_cast<std::size_t>(g);
                            // B-1b pre-deal kyoku freeze: scores/round/dealer/honba/kyotaku preserved,
                            // kyoku k+1 private hands/wall/dora/ura scrubbed, event_lens==0, legal_counts==0.
                            bool scrubbed_ok =
                                (saved_state[g].round.round_step == 0 &&
                                 saved_state[g].round.last_draw == -1 &&
                                 bf2.event_lens.ptr[g] == 0 && bf2.is_terminated.ptr[g] == 0U &&
                                 bf2.legal_counts.ptr[g] == 0);
                            for (int p = 0; p < kPlayers && scrubbed_ok; ++p) {
                                for (int f = 0; f < kTileTypes; ++f) {
                                    if (saved_state[g].players.hand[p][f] != 0) {
                                        scrubbed_ok = false;
                                        break;
                                    }
                                }
                                for (int f = 0; f < kTileTypesWithRed; ++f) {
                                    if (saved_state[g].players.hand_with_red[p][f] != 0) {
                                        scrubbed_ok = false;
                                        break;
                                    }
                                }
                            }
                            for (int ix = 0; ix < kPhysicalTiles && scrubbed_ok; ++ix) {
                                if (saved_state[g].round.deck[ix] != -1) {
                                    scrubbed_ok = false;
                                }
                            }
                            for (int d = 0; d < kMaxDoraIndicators && scrubbed_ok; ++d) {
                                if (saved_state[g].round.dora_indicators[d] != -1 ||
                                    saved_state[g].round.ura_dora_indicators[d] != -1) {
                                    scrubbed_ok = false;
                                }
                            }
                            for (int e = 0; e < 72 && scrubbed_ok; ++e) {
                                if (bf2.events_u32.ptr[gu * 72U + static_cast<std::size_t>(e)] !=
                                    0U) {
                                    scrubbed_ok = false;
                                }
                            }
                            for (int p = 0; p < 4 && scrubbed_ok; ++p) {
                                if (bf2.scores4.ptr[gu * 4U + static_cast<std::size_t>(p)] !=
                                    saved_state[g].round.score[p]) {
                                    scrubbed_ok = false;
                                }
                            }
                            // Public tokens must match encode_actor_tokens_v72(..., public_view=true) bit-exact
                            encode_actor_tokens_v72(
                                pool.tables(),
                                saved_state[g],
                                pool.rules(),
                                pool.meta(),
                                true,
                                ref_pub.data()
                            );
                            const u16* got_pub =
                                bf2.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72);
                            const int cmp_pub_cols_6 = std::min(kTokenWidthV72, kTpuTokenWidthV72);
                            for (int r = 0; r < 39 && scrubbed_ok; ++r) {
                                if (std::memcmp(
                                        got_pub + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                                        ref_pub.data() +
                                            static_cast<std::size_t>(r) * kTokenWidthV72,
                                        static_cast<std::size_t>(cmp_pub_cols_6) * sizeof(u16)
                                    ) != 0) {
                                    scrubbed_ok = false;
                                }
                            }
                            if (!scrubbed_ok) {
                                ++freeze_violations;
                            }
                            saved_el[g] = bf2.event_lens.ptr[g];
                            saved_lc[g] = bf2.legal_counts.ptr[g];
                            saved_seat[g] = bf2.actor_seat.ptr[g];
                            std::memcpy(
                                saved_scores.data() + gu * 4U,
                                bf2.scores4.ptr + gu * 4U,
                                4U * sizeof(i32)
                            );
                            std::memcpy(
                                saved_pub.data() +
                                    gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                bf2.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                            );
                            std::memcpy(
                                saved_pad128.data() + gu * 39U * 128U,
                                bf2.tok_pub_pad128.ptr + gu * 39U * 128U,
                                39U * 128U * sizeof(u16)
                            );
                            std::memcpy(
                                saved_ev.data() + gu * 72U,
                                bf2.events_u32.ptr + gu * 72U,
                                72U * sizeof(u32)
                            );
                        } else {
                            ++term_freezes;
                            if (bf2.is_terminated.ptr[g] != 1U) {
                                ++freeze_violations;
                            }
                        }
                    }
                }
            }
            // Dirty priv buffers to 0xFF and verify encode_priv_only strictly zeroes frozen kyoku-end rows
            // (zero kyoku k+1 deal leakage into PrivQ bootstrap!) while encoding any active rows bit-exact.
            std::memset(
                pool.buffers(2).priv_extra.ptr,
                0xFF,
                static_cast<std::size_t>(B) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
            );
            std::memset(
                pool.buffers(2).b1_cd1_u8.ptr,
                0xFF,
                static_cast<std::size_t>(B) * 4U * 37U
            );
            pool.encode_priv_only(2);
            int post_kyoku_priv_mm = 0;
            const auto& bf2_end = pool.buffers(2);
            const std::vector<u16> zero_ext(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            const std::vector<u8> zero_b1(4U * 37U, 0U);
            const int cmp_ext_cols_6 = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
            for (int g = 0; g < B; ++g) {
                const std::size_t gu = static_cast<std::size_t>(g);
                const u16* got_ext = bf2_end.priv_extra.ptr +
                    gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                if (frozen_seen[g] != 0U && frozen_is_term[g] == 0U) {
                    if (std::memcmp(
                            got_ext,
                            zero_ext.data(),
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            bf2_end.b1_cd1_u8.ptr + gu * 4U * 37U,
                            zero_b1.data(),
                            4U * 37U
                        ) != 0 ||
                        bf2_end.b2_wait_u64.ptr[gu * 3U + 0U] != 0ULL ||
                        bf2_end.b2_wait_u64.ptr[gu * 3U + 1U] != 0ULL ||
                        bf2_end.b2_wait_u64.ptr[gu * 3U + 2U] != 0ULL ||
                        bf2_end.b2_danger_u64.ptr[gu * 3U + 0U] != 0ULL ||
                        bf2_end.b2_danger_u64.ptr[gu * 3U + 1U] != 0ULL ||
                        bf2_end.b2_danger_u64.ptr[gu * 3U + 2U] != 0ULL) {
                        ++post_kyoku_priv_mm;
                    }
                } else if (frozen_seen[g] == 0U && !pool.state(2, g).terminated) {
                    encode_priv_tokens_v72(
                        pool.tables(),
                        pool.state(2, g),
                        pool.rules(),
                        pool.meta(),
                        ref_priv.data()
                    );
                    for (int r = 0; r < 39; ++r) {
                        if (std::memcmp(
                                got_ext + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                                ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                    kTokenWidthV72,
                                static_cast<std::size_t>(cmp_ext_cols_6) * sizeof(u16)
                            ) != 0) {
                            ++post_kyoku_priv_mm;
                            break;
                        }
                    }
                }
            }
            // Seed-invariance proof for B-1b: materialize the same root snapshot with two DIFFERENT
            // kyoku k+1 continuation seeds and step identically until kyoku_done -> frozen pre-deal
            // tok_pub, priv_extra, events_u32, scores4 MUST be 100% bit-exact identical!
            int k1_seed_leak = 0;
            {
                MahCuTpuPool inv_a(tables_dir, B, 3, 4, 91000ULL, 0, 16);
                MahCuTpuPool inv_b(tables_dir, B, 3, 4, 91000ULL, 0, 16);
                inv_a.reset_cohort(0, false);
                inv_b.reset_cohort(0, false);
                std::vector<i32> sel1(1, 0);
                inv_a.save_fork_snaps(0, sel1.data(), 0, 1, 0);
                inv_b.save_fork_snaps(0, sel1.data(), 0, 1, 0);
                inv_a.materialize_crn_forks(2, 1, 0x1111222233334444ULL, false, 0, true);
                inv_b.materialize_crn_forks(2, 1, 0x9999AAAABBBBCCCCULL, false, 0, true);
                bool hit_kd = false;
                for (int stp = 0; stp < 200; ++stp) {
                    const auto& bfa = inv_a.buffers(2);
                    if (bfa.fork_frozen.ptr[0] != 0U) {
                        hit_kd = (bfa.is_terminated.ptr[0] == 0U);
                        break;
                    }
                    std::vector<i32> ia(B, 0);
                    ia[0] = (bfa.legal_counts.ptr[0] > 0) ? bfa.cand_action_id_bk.ptr[0] : 0;
                    inv_a.step_and_encode(2, ia.data(), false, false, true, true);
                    inv_b.step_and_encode(2, ia.data(), false, false, true, true);
                }
                inv_a.encode_priv_only(2);
                inv_b.encode_priv_only(2);
                const auto& bfa = inv_a.buffers(2);
                const auto& bfb = inv_b.buffers(2);
                if (!hit_kd ||
                    std::memcmp(
                        bfa.tok_pub.ptr,
                        bfb.tok_pub.ptr,
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        bfa.priv_extra.ptr,
                        bfb.priv_extra.ptr,
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    ) != 0 ||
                    std::memcmp(bfa.scores4.ptr, bfb.scores4.ptr, 4U * sizeof(i32)) != 0 ||
                    bfa.event_lens.ptr[0] != 0 || bfb.event_lens.ptr[0] != 0) {
                    ++k1_seed_leak;
                }
            }
            std::printf(
                "[TEST 6] stop_at_kyoku=true pre-deal freeze (B-1b): kyoku_only=%d | term=%d | "
                "violations=%d | post_kyoku_priv_mm=%d | k1_seed_leak=%d\n",
                kyoku_only_freezes,
                term_freezes,
                freeze_violations,
                post_kyoku_priv_mm,
                k1_seed_leak
            );
            if (kyoku_only_freezes < 100 || term_freezes == 0 || freeze_violations != 0 ||
                post_kyoku_priv_mm != 0 || k1_seed_leak != 0) {
                std::fprintf(stderr, "FAIL: stop_at_kyoku pre-deal freeze verification failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_black_called_aka5_meld_red_flag(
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
        // 8. P0 Wire Fix: meld_contains_red(mw) for black-called aka5 melds (PonRed / ChiLRed / black Pon)
        {
            State st = pool.state(0, 0);
            const int p0 = static_cast<int>(st.current_player);
            st.players.meld_counts[p0] = 3;
            // Meld 0: PonRed on black 5m (target_is_red=false, contains_red=true)
            st.players.melds[p0][0] = meld_make(kActionPonRed, 4, 1);
            // Meld 1: ChiLRed on black 4m (4[5r]6m: target_is_red=false, contains_red=true)
            st.players.melds[p0][1] = meld_make(kActionChiLRed, 3, 3);
            // Meld 2: Black-only Pon on black 5p (target_is_red=false, contains_red=false)
            st.players.melds[p0][2] = meld_make(kActionPon, 13, 2);
            st.players.is_hand_concealed[p0] = 0;

            if (meld_target_is_red(st.players.melds[p0][0]) ||
                !meld_contains_red(st.players.melds[p0][0]) ||
                meld_target_is_red(st.players.melds[p0][1]) ||
                !meld_contains_red(st.players.melds[p0][1]) ||
                meld_contains_red(st.players.melds[p0][2])) {
                std::fprintf(stderr, "FAIL: test meld predicates unexpected!\n");
                return 1;
            }

            std::vector<u16> tok(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            encode_actor_tokens_v72_fast(
                pool.tables(),
                st,
                pool.rules(),
                pool.meta(),
                false,
                tok.data()
            );
            const u16 one_bf16 = static_cast<u16>(0x3F80U);
            const u16 zero_bf16 = static_cast<u16>(0x0000U);
            const int row0 = kTileTypes + 0;  // rel=0 is current_player p0
            const u16 got_m0 =
                tok[static_cast<std::size_t>(row0 * kTpuTokenWidthV72 + 65 + 0 * 6 + 3)];
            const u16 got_m1 =
                tok[static_cast<std::size_t>(row0 * kTpuTokenWidthV72 + 65 + 1 * 6 + 3)];
            const u16 got_m2 =
                tok[static_cast<std::size_t>(row0 * kTpuTokenWidthV72 + 65 + 2 * 6 + 3)];
            std::printf(
                "[TEST 8] meld_contains_red wire parity: PonRed=0x%04x ChiLRed=0x%04x "
                "BlackPon=0x%04x\n",
                static_cast<unsigned>(got_m0),
                static_cast<unsigned>(got_m1),
                static_cast<unsigned>(got_m2)
            );
            if (got_m0 != one_bf16 || got_m1 != one_bf16 || got_m2 != zero_bf16) {
                std::fprintf(stderr, "FAIL: meld has_aka5 wire encoding mismatch!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_tpu_def1_live_wall_kyoku_boundary(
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
        // 17. TPU-DEF-1 live_wall kyoku-boundary detection + verified ds4_pts 100-pt contract
        {
            // 17a. Synthetic edge case: identical (round, honba), live_wall increases -> MUST trigger!
            const bool same_rh_lw_jump =
                vr2_detail::detect_kyoku_boundary(false, 3, 2, 12, 3, 2, 69);
            const bool same_rh_lw_same =
                vr2_detail::detect_kyoku_boundary(false, 3, 2, 40, 3, 2, 40);
            const bool same_rh_lw_drop =
                vr2_detail::detect_kyoku_boundary(false, 3, 2, 40, 3, 2, 39);
            const bool diff_honba_turn1 =
                vr2_detail::detect_kyoku_boundary(false, 0, 0, 69, 0, 1, 69);
            if (!same_rh_lw_jump || same_rh_lw_same || same_rh_lw_drop || !diff_honba_turn1) {
                std::fprintf(stderr, "FAIL: TEST 17a detect_kyoku_boundary unit check failed!\n");
                return 1;
            }

            // 17b. Real rollout: 0 mid-kyoku live_wall increases + ds4_pts matches raw 100-pt score delta
            constexpr int BD = 128;
            MahCuTpuPool def_pool(tables_dir, BD, 1, 4, 555666ULL, 0, 16);
            def_pool.reset_cohort(0, false, true);
            const auto& bfd = def_pool.buffers(0);
            int mid_kyoku_lw_inc = 0;
            int kyoku_lw_inc_seen = 0;
            int ds4_mismatch = 0;
            int ds4_nonzero_seen = 0;
            std::vector<i32> dacts(BD, 0);
            std::vector<int> pre_lw(BD, 0);
            std::vector<i32> pre_sc(static_cast<std::size_t>(BD) * 4U, 0);
            for (int step = 0; step < 200; ++step) {
                for (int g = 0; g < BD; ++g) {
                    const State& s = def_pool.state(0, g);
                    pre_lw[g] = vr2_detail::compute_live_wall(s);
                    for (int p = 0; p < 4; ++p) {
                        pre_sc[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] =
                            s.round.score[p];
                    }
                    const int lc = bfd.legal_counts.ptr[g];
                    dacts[g] = (lc > 0) ? bfd.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
                }
                def_pool.step_and_encode(0, dacts.data(), false, false, true, false);
                for (int g = 0; g < BD; ++g) {
                    const State& s = def_pool.state(0, g);
                    const int post_lw = vr2_detail::compute_live_wall(s);
                    const bool kd = bfd.kyoku_done.ptr[g] != 0U;
                    const bool td = bfd.term_done.ptr[g] != 0U;
                    if (!kd && post_lw > pre_lw[g]) {
                        ++mid_kyoku_lw_inc;
                    }
                    if (kd && !td && post_lw > pre_lw[g]) {
                        ++kyoku_lw_inc_seen;
                    }
                    if (bfd.is_terminated.ptr[g] == 0U || td) {
                        for (int p = 0; p < 4; ++p) {
                            const float exp_ds = static_cast<float>(
                                s.round.score[p] -
                                pre_sc
                                    [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)]
                            );
                            const float got_ds = bfd.ds4_pts.ptr[g * 4 + p];
                            if (got_ds != exp_ds) {
                                ++ds4_mismatch;
                            }
                            if (got_ds != 0.0F) {
                                ++ds4_nonzero_seen;
                            }
                        }
                    }
                }
            }
            std::printf(
                "[TEST 17] TPU-DEF-1 live_wall boundary + ds4_pts contract OK: mid_lw_inc=%d "
                "kd_lw_inc=%d ds4_mm=%d ds4_nz=%d (DS4_PTS_RAW_POINTS=%d UNIT=%.1f)\n",
                mid_kyoku_lw_inc,
                kyoku_lw_inc_seen,
                ds4_mismatch,
                ds4_nonzero_seen,
                kDs4PtsRawPoints ? 1 : 0,
                static_cast<double>(kDs4PtsUnitPts)
            );
            if (mid_kyoku_lw_inc != 0 || kyoku_lw_inc_seen == 0 || ds4_mismatch != 0 ||
                ds4_nonzero_seen == 0 || kDs4PtsRawPoints || kDs4PtsUnitPts != 100.0F) {
                std::fprintf(stderr, "FAIL: TEST 17 TPU-DEF-1 / ds4_pts check failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
