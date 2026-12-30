#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

namespace {

int count_unseen_multiset(
    const State& s,
    const RuleConfig& rules,
    std::array<int, kTileTypesWithRed>& out_hist
) noexcept {
    out_hist.fill(0);
    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(s.players.n_kan[p]);
    }
    tot_kan = clamp_int(tot_kan, 0, kMaxKansPerRound);
    const int n_kan_doras = static_cast<int>(s.round.n_kan_doras);
    const int next_ix = clamp_int(static_cast<int>(s.round.next_deck_ix), -1, kPhysicalTiles - 1);
    const bool psq = (s.round.per_seat_queues != 0U);
    const int hi_c = psq ? kFirstDrawIndex : next_ix;
    int total = 0;
    for (int ix = 0; ix <= hi_c; ++ix) {
        const bool drn =
            psq && ix >= kDeadWallTiles && static_cast<u8>(s.round.deck[ix]) == kDrawnDeckSentinel;
        if (!drn && deck_slot_is_unseen(ix, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
            const int t = static_cast<int>(s.round.deck[ix]);
            if (t >= 0 && t < kTileTypesWithRed) {
                ++out_hist[static_cast<std::size_t>(t)];
                ++total;
            }
        }
    }
    return total;
}

bool public_obs_equal(
    const CohortBuffers& a,
    int ga,
    const CohortBuffers& b,
    int gb,
    int max_ev
) noexcept {
    if (a.legal_counts.ptr[ga] != b.legal_counts.ptr[gb] ||
        a.event_lens.ptr[ga] != b.event_lens.ptr[gb]) {
        return false;
    }
    const std::size_t pub_off_a =
        static_cast<std::size_t>(ga) * static_cast<std::size_t>(kTpuTokenFloatsV72);
    const std::size_t pub_off_b =
        static_cast<std::size_t>(gb) * static_cast<std::size_t>(kTpuTokenFloatsV72);
    if (std::memcmp(
            a.tok_pub.ptr + pub_off_a,
            b.tok_pub.ptr + pub_off_b,
            static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
        ) != 0) {
        return false;
    }
    const std::size_t ev_off_a = static_cast<std::size_t>(ga) * static_cast<std::size_t>(max_ev);
    const std::size_t ev_off_b = static_cast<std::size_t>(gb) * static_cast<std::size_t>(max_ev);
    if (std::memcmp(
            a.events_u32.ptr + ev_off_a,
            b.events_u32.ptr + ev_off_b,
            static_cast<std::size_t>(max_ev) * sizeof(u32)
        ) != 0) {
        return false;
    }
    const std::size_t d_off_a = static_cast<std::size_t>(ga) * 32U * 16U;
    const std::size_t d_off_b = static_cast<std::size_t>(gb) * 32U * 16U;
    return std::memcmp(a.desc_bk.ptr + d_off_a, b.desc_bk.ptr + d_off_b, 32U * 16U) == 0;
}

}  // namespace

bool test_resample_unseen_wall_crn_forks(const std::string& tables_dir) {
    constexpr int B = 128;
    constexpr int n_roots = 16;
    constexpr int k_walls = 4;
    MahCuTpuPool pool(tables_dir, B, 3, 4, 20261229ULL, 0, 16);
    pool.reset_cohort(0, false);

    // Advance cohort 0 into mid-hand states with discards, melds, claims, and riichi.
    std::vector<i32> acts(static_cast<std::size_t>(B), 0);
    for (int step = 0; step < 36; ++step) {
        const auto& bf0 = pool.buffers(0);
        for (int g = 0; g < B; ++g) {
            const int lc = bf0.legal_counts.ptr[g];
            if (lc > 0) {
                const int pick = (step + g) % lc;
                acts[static_cast<std::size_t>(g)] =
                    bf0.cand_action_id_bk.ptr[static_cast<std::size_t>(g) * 32U + pick];
            } else {
                acts[static_cast<std::size_t>(g)] = 0;
            }
        }
        pool.step_and_encode(0, acts.data(), false, true, true, false, false, false);
    }

    std::vector<i32> snap_src(static_cast<std::size_t>(n_roots));
    for (int i = 0; i < n_roots; ++i) {
        snap_src[static_cast<std::size_t>(i)] = i * 4;
    }
    pool.clear_fork_snaps();
    pool.save_fork_snaps(0, snap_src.data(), 0, n_roots, 36);

    // Test both per_seat_draw_queues = 0 (linear wall) and 1 (per-seat queues).
    int pub_mm = 0;
    int hand_mm = 0;
    int dora_mm = 0;
    int ura_sync_mm = 0;
    int multiset_mm = 0;
    int crn_pair_mm = 0;
    int distinct_walls = 0;
    int distinct_uras = 0;
    int term_pairs = 0;

    std::vector<i32> idx_k4(static_cast<std::size_t>(n_roots * k_walls));
    for (int r = 0; r < n_roots; ++r) {
        for (int w = 0; w < k_walls; ++w) {
            idx_k4[static_cast<std::size_t>(r * k_walls + w)] = r;
        }
    }

    for (int psq_mode = 0; psq_mode <= 1; ++psq_mode) {
        // Cohort 1: baseline unresampled forks; Cohort 2: K=4 resampled forks (2 CRN arms each).
        pool.materialize_crn_forks_indexed(
            1,
            idx_k4.data(),
            n_roots * k_walls,
            2,
            777001ULL + static_cast<u64>(psq_mode) * 1000ULL,
            false,
            true,
            psq_mode,
            false,
            false
        );
        pool.materialize_crn_forks_indexed(
            2,
            idx_k4.data(),
            n_roots * k_walls,
            2,
            777001ULL + static_cast<u64>(psq_mode) * 1000ULL,
            false,
            true,
            psq_mode,
            false,
            true
        );

        const auto& bf1 = pool.buffers(1);
        const auto& bf2 = pool.buffers(2);
        const int mev = pool.max_events();

        for (int r = 0; r < n_roots; ++r) {
            const int base_lane0 = (r * k_walls) * 2;
            const State& ref_st = pool.state(1, base_lane0);
            std::array<int, kTileTypesWithRed> ref_hist{};
            const int ref_unseen = count_unseen_multiset(ref_st, pool.rules(), ref_hist);

            for (int w = 0; w < k_walls; ++w) {
                const int d0 = (r * k_walls + w) * 2;
                const int d1 = d0 + 1;
                const State& s0 = pool.state(2, d0);
                const State& s1 = pool.state(2, d1);

                // Paired CRN arms must start bit-identical.
                if (std::memcmp(&s0, &s1, sizeof(State)) != 0) {
                    ++crn_pair_mm;
                }
                // Public observation must stay bit-identical to unresampled baseline.
                if (!public_obs_equal(bf1, d0, bf2, d0, mev)) {
                    ++pub_mm;
                }
                // All 4 hands, rivers, melds, and revealed omote dora must stay untouched.
                for (int p = 0; p < kPlayers; ++p) {
                    if (std::memcmp(
                            ref_st.players.hand_with_red[p],
                            s0.players.hand_with_red[p],
                            kTileTypesWithRed
                        ) != 0 ||
                        ref_st.players.discard_counts[p] != s0.players.discard_counts[p] ||
                        ref_st.players.meld_counts[p] != s0.players.meld_counts[p]) {
                        ++hand_mm;
                    }
                }
                if (std::memcmp(
                        ref_st.round.dora_indicators,
                        s0.round.dora_indicators,
                        kMaxDoraIndicators
                    ) != 0) {
                    ++dora_mm;
                }
                // Ura dora indicators must stay synchronized with deck[kFirstDoraIndicatorIndex-1-2d].
                const int n_rev = revealed_omote_dora_count(
                    static_cast<int>(s0.round.n_kan_doras),
                    pool.rules().enable_kan_dora
                );
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int uix = kFirstDoraIndicatorIndex - 1 - 2 * d;
                    const i8 expect_u = (d < n_rev && pool.rules().enable_ura_dora && uix >= 0)
                        ? s0.round.deck[uix]
                        : static_cast<i8>(-1);
                    if (s0.round.ura_dora_indicators[d] != expect_u) {
                        ++ura_sync_mm;
                    }
                }
                // Exact unseen multiset conservation.
                std::array<int, kTileTypesWithRed> res_hist{};
                const int res_unseen = count_unseen_multiset(s0, pool.rules(), res_hist);
                if (res_unseen != ref_unseen || res_hist != ref_hist) {
                    ++multiset_mm;
                }
                if (w > 0) {
                    const State& prev_w = pool.state(2, (r * k_walls + w - 1) * 2);
                    if (std::memcmp(prev_w.round.deck, s0.round.deck, kPhysicalTiles) != 0) {
                        ++distinct_walls;
                    }
                    if (prev_w.round.ura_dora_indicators[0] != s0.round.ura_dora_indicators[0]) {
                        ++distinct_uras;
                    }
                }
            }
        }

        // Verify a == b CRN replay identity across full continuations under resample_unseen_wall.
        std::vector<i32> fork_acts(static_cast<std::size_t>(B), 0);
        for (int step = 0; step < 600; ++step) {
            const auto& cur_bf = pool.buffers(2);
            int alive = 0;
            for (int p = 0; p < n_roots * k_walls; ++p) {
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                if (cur_bf.is_terminated.ptr[d0] != cur_bf.is_terminated.ptr[d1]) {
                    ++crn_pair_mm;
                }
                if (cur_bf.is_terminated.ptr[d0] == 0U) {
                    ++alive;
                    const int lc0 = cur_bf.legal_counts.ptr[d0];
                    const int lc1 = cur_bf.legal_counts.ptr[d1];
                    if (lc0 != lc1) {
                        ++crn_pair_mm;
                    }
                    const int a0 = (lc0 > 0)
                        ? cur_bf.cand_action_id_bk.ptr[static_cast<std::size_t>(d0) * 32U]
                        : 0;
                    fork_acts[static_cast<std::size_t>(d0)] = a0;
                    fork_acts[static_cast<std::size_t>(d1)] = a0;
                } else {
                    fork_acts[static_cast<std::size_t>(d0)] = 0;
                    fork_acts[static_cast<std::size_t>(d1)] = 0;
                }
            }
            if (alive == 0) {
                break;
            }
            pool.step_and_encode(2, fork_acts.data(), false, false, true, false, false, false);
        }
        const auto& end_bf = pool.buffers(2);
        for (int p = 0; p < n_roots * k_walls; ++p) {
            const int d0 = 2 * p;
            const int d1 = 2 * p + 1;
            if (end_bf.is_terminated.ptr[d0] != 0U && end_bf.is_terminated.ptr[d1] != 0U) {
                ++term_pairs;
                for (int seat = 0; seat < 4; ++seat) {
                    if (end_bf.term_rank4.ptr[d0 * 4 + seat] !=
                        end_bf.term_rank4.ptr[d1 * 4 + seat]) {
                        ++crn_pair_mm;
                    }
                }
            }
            const State& s0 = pool.state(2, d0);
            const State& s1 = pool.state(2, d1);
            if (std::memcmp(s0.round.score, s1.round.score, sizeof(s0.round.score)) != 0) {
                ++crn_pair_mm;
            }
        }
    }

    // Also verify clone_crn_pairs and materialize_crn_forks expose resample_unseen_wall cleanly.
    pool.clone_crn_pairs(0, 1, snap_src.data(), n_roots, 888001ULL, true, 1, true);
    pool.materialize_crn_forks(2, n_roots, 888001ULL, false, 0, true, 1, false, true);
    for (int p = 0; p < n_roots; ++p) {
        const State& sc = pool.state(1, 2 * p);
        const State& sm = pool.state(2, 2 * p);
        if (std::memcmp(&sc, &sm, sizeof(State)) != 0) {
            ++crn_pair_mm;
        }
    }

    std::printf(
        "[TEST 45] resample_unseen_wall CRN forks OK: pub_mm=%d hand_mm=%d dora_mm=%d "
        "ura_sync_mm=%d multiset_mm=%d crn_pair_mm=%d distinct_walls=%d distinct_uras=%d "
        "term_pairs=%d\n",
        pub_mm,
        hand_mm,
        dora_mm,
        ura_sync_mm,
        multiset_mm,
        crn_pair_mm,
        distinct_walls,
        distinct_uras,
        term_pairs
    );
    if (pub_mm != 0 || hand_mm != 0 || dora_mm != 0 || ura_sync_mm != 0 || multiset_mm != 0 ||
        crn_pair_mm != 0 || distinct_walls == 0 || distinct_uras == 0) {
        std::fprintf(stderr, "FAIL: TEST 45 resample_unseen_wall CRN forks check failed!\n");
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
