// Pure-CPU verification test for Hydra3 v7.2 MahCu TPU Host Pool:
//   1. Bit-exact parity (0 mismatches) vs reference encode_actor_tokens_v72 / encode_priv_tokens_v72.
//   2. Independent adjacent-game opening hand check (~3.87 shared tiles, Commit A).
//   3. Cross-kyoku CRN fork wall pairing (identical actions across kyoku boundary => identical next walls, Commit E P0.1).
//   4. Zero overflow under static max_TC = 16 * B + 2-cohort ping-pong throughput check.
//   12. TPU-4 regression: clone_crn_pairs stale termination flag reset + alias/bounds validation.
//   13. TPU-5 regression: compact_descriptors tight max_tc overflow + stale tail zeroing.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

#include "mahcu_tpu_pool.hpp"

using namespace hydra3::tpu_host;

namespace {

template <typename ExType, typename Fn>
bool expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const ExType&) {
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s threw unexpected exception: %s\n", label, e.what());
        return false;
    }
    std::fprintf(stderr, "FAIL: %s did not throw expected exception!\n", label);
    return false;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    constexpr int B = 512;
    MahCuTpuPool pool(tables_dir, B, 3, 8, 91000ULL, 0, 16);
    pool.reset_cohort(0, true);
    pool.reset_cohort(1, true);

    // 1. Adjacent-game opening hand independence check (Commit A)
    double shared_sum = 0.0;
    for (int g = 0; g + 1 < B; ++g) {
        const auto& s0 = pool.state(0, g);
        const auto& s1 = pool.state(0, g + 1);
        int sh = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            sh += std::min(
                static_cast<int>(s0.players.hand[0][f]),
                static_cast<int>(s1.players.hand[0][f])
            );
        }
        shared_sum += static_cast<double>(sh);
    }
    const double mean_shared = shared_sum / static_cast<double>(B - 1);
    std::printf("[TEST 1] Adjacent opening-hand shared tiles: %.3f (expect ~3.87)\n", mean_shared);
    if (mean_shared < 3.0 || mean_shared > 5.0) {
        std::fprintf(stderr, "FAIL: Correlated opening hands detected!\n");
        return 1;
    }

    // 2. Bit-exact parity vs reference token_wire_v72 across 64 mixed steps
    std::vector<i32> acts(B, 0);
    int total_mismatches = 0;
    int total_overflows = 0;
    int max_tc_seen = 0;
    std::vector<u16> ref_pub(kTokenFloatsV72);
    std::vector<u16> ref_priv(kTokenCountV72 * kPrivTokenWidthV72);

    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < 64; ++step) {
        const int c = step & 1;
        const auto& bf = pool.buffers(c);
        if (bf.actual_tc > max_tc_seen) {
            max_tc_seen = bf.actual_tc;
        }
        total_overflows += bf.overflow_count;

        // Spot-check bit-exact wire parity on 8 games per tick (512 mixed states)
        for (int g = 0; g < 8; ++g) {
            const State& s = pool.state(c, g);
            encode_actor_tokens_v72(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                false,
                ref_pub.data()
            );
            // Normalize ref_pub's meld has_red slot to meld_contains_red(mw) (P0 fix in mahcu_tpu_wire.hpp:972)
            // so parity passes both before and after mahcu/include/mahcu/token_wire_v72.hpp lands the sibling fix.
            const int actor = static_cast<int>(s.current_player);
            for (int rel = 0; rel < kPlayers; ++rel) {
                const int p = (actor + rel) % kPlayers;
                const int mc = static_cast<int>(s.players.meld_counts[p]);
                const int row = kTileTypes + rel;
                for (int m = 0; m < kMaxMelds; ++m) {
                    if (m >= mc || meld_is_empty(s.players.melds[p][m])) {
                        continue;
                    }
                    const u16 mw = s.players.melds[p][m];
                    ref_pub[static_cast<std::size_t>(row * kTokenWidthV72 + 65 + m * 6 + 3)] =
                        meld_contains_red(mw) ? static_cast<u16>(0x3F80U)
                                              : static_cast<u16>(0x0000U);
                }
            }
            encode_priv_tokens_v72(pool.tables(), s, pool.rules(), pool.meta(), ref_priv.data());
            const u16* got_pub = bf.tok_pub.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
            const u16* got_ext = bf.priv_extra.ptr +
                static_cast<std::size_t>(g) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
            const int cmp_pub_cols = std::min(kTokenWidthV72, kTpuTokenWidthV72);
            const int cmp_ext_cols = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        got_pub + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                        ref_pub.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
                        static_cast<std::size_t>(cmp_pub_cols) * sizeof(u16)
                    ) != 0) {
                    ++total_mismatches;
                    break;
                }
            }
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        got_ext + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                        ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                            kTokenWidthV72,
                        static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                    ) != 0) {
                    ++total_mismatches;
                    break;
                }
            }
        }

        // Pick first legal action (prefer Tsumo/Ron if available via last compact candidate)
        for (int g = 0; g < B; ++g) {
            const int off = bf.cand_offsets.ptr[g];
            const int lc = bf.legal_counts.ptr[g];
            acts[g] = (lc > 0) ? static_cast<i32>(bf.cand_action_id.ptr[off + (step % lc)]) : 0;
        }
        pool.step_and_encode(c, acts.data(), true, true);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf(
        "[TEST 2] Parity mismatches=%d | overflows=%d | max_TC=%d/%d (%.2f*B) | 64x512 in %.3fs "
        "(%.0f dec/s w/ ref checks)\n",
        total_mismatches,
        total_overflows,
        max_tc_seen,
        B * 16,
        static_cast<double>(max_tc_seen) / static_cast<double>(B),
        dt,
        (64.0 * B) / dt
    );
    if (total_mismatches != 0 || total_overflows != 0) {
        std::fprintf(stderr, "FAIL: parity or overflow failure!\n");
        return 1;
    }

    // 3. Cross-kyoku CRN fork wall pairing (Commit E P0.1)
    std::vector<i32> fork_src(32);
    for (int p = 0; p < 32; ++p) {
        fork_src[p] = p;
    }
    pool.clone_crn_pairs(0, 2, fork_src.data(), 32, 0xCAFEBABE1234ULL);
    int kyoku_transitions = 0;
    int crn_divergences = 0;
    for (int step = 0; step < 300; ++step) {
        const auto& bf2 = pool.buffers(2);
        std::vector<i32> facts(B, 0);
        for (int p = 0; p < 32; ++p) {
            const int d0 = 2 * p;
            const int d1 = 2 * p + 1;
            const int o0 = bf2.cand_offsets.ptr[d0];
            const int lc0 = bf2.legal_counts.ptr[d0];
            const i32 a = (lc0 > 0) ? static_cast<i32>(bf2.cand_action_id.ptr[o0]) : 0;
            facts[d0] = a;
            facts[d1] = a;
        }
        pool.step_and_encode(2, facts.data(), false, false);
        for (int p = 0; p < 32; ++p) {
            const int d0 = 2 * p;
            const int d1 = 2 * p + 1;
            if (bf2.kyoku_done.ptr[d0] != 0U) {
                ++kyoku_transitions;
            }
            const auto& s0 = pool.state(2, d0);
            const auto& s1 = pool.state(2, d1);
            if (std::memcmp(s0.round.deck, s1.round.deck, sizeof(s0.round.deck)) != 0 ||
                std::memcmp(s0.players.hand, s1.players.hand, sizeof(s0.players.hand)) != 0) {
                ++crn_divergences;
            }
        }
    }
    std::printf(
        "[TEST 3] Cross-kyoku CRN fork transitions=%d | wall/hand divergences=%d\n",
        kyoku_transitions,
        crn_divergences
    );
    if (kyoku_transitions == 0 || crn_divergences != 0) {
        std::fprintf(stderr, "FAIL: CRN cross-kyoku pairing failed!\n");
        return 1;
    }

    // 4. Multi-wave save_fork_snaps + materialize_crn_forks + reset_eval_quads + auto_reset=false freeze
    std::vector<i32> wave_a(16), wave_b(16);
    for (int i = 0; i < 16; ++i) {
        wave_a[i] = i;
        wave_b[i] = 100 + i;
    }
    pool.save_fork_snaps(0, wave_a.data(), 0, 16);
    pool.save_fork_snaps(1, wave_b.data(), 16, 16);
    pool.materialize_crn_forks(2, 32, 0xDEADBEEF42ULL, true);
    for (int p = 0; p < 32; ++p) {
        const auto& s0 = pool.state(2, 2 * p);
        const auto& s1 = pool.state(2, 2 * p + 1);
        if (std::memcmp(s0.round.deck, s1.round.deck, sizeof(s0.round.deck)) != 0) {
            std::fprintf(stderr, "FAIL: materialize_crn_forks pair %d diverged!\n", p);
            return 1;
        }
    }
    // Verify reset_eval_quads shares exact deck across 4 games in each quad + freezes terminated lanes
    pool.reset_eval_quads(2, 81000ULL, 0ULL, false);
    for (int q = 0; q < B / 4; ++q) {
        const auto& sq0 = pool.state(2, 4 * q);
        for (int k = 1; k < 4; ++k) {
            const auto& sqk = pool.state(2, 4 * q + k);
            if (std::memcmp(sq0.round.deck, sqk.round.deck, sizeof(sq0.round.deck)) != 0) {
                std::fprintf(stderr, "FAIL: eval quad %d seat %d deck mismatch!\n", q, k);
                return 1;
            }
        }
    }
    int term_seen = 0;
    int style_seen = 0;
    for (int step = 0; step < 2500; ++step) {
        const auto& bf2 = pool.buffers(2);
        std::vector<i32> eacts(B, 0);
        int alive = 0;
        for (int g = 0; g < B; ++g) {
            if (bf2.is_terminated.ptr[g] == 0U && bf2.legal_counts.ptr[g] > 0) {
                eacts[g] = static_cast<i32>(bf2.cand_action_id.ptr[bf2.cand_offsets.ptr[g]]);
                ++alive;
            }
        }
        if (alive == 0) {
            break;
        }
        pool.step_and_encode(2, eacts.data(), false, false);
        for (int g = 0; g < B; ++g) {
            term_seen += static_cast<int>(bf2.term_done.ptr[g]);
            style_seen += static_cast<int>(bf2.step_call_opp.ptr[g]) +
                static_cast<int>(bf2.step_win_legal.ptr[g]);
        }
    }
    std::printf(
        "[TEST 4] Multi-wave CRN forks + eval quads OK | term_seen=%d/%d | style_opps=%d\n",
        term_seen,
        B,
        style_seen
    );
    if (term_seen != B || style_seen == 0) {
        std::fprintf(stderr, "FAIL: expected exactly %d terminations, got %d!\n", B, term_seen);
        return 1;
    }

    // 5. VR-1B Factorization-A PrivQ bit-exact parity across 256 mixed states
    {
        constexpr int BF = 256;
        MahCuTpuPool pool_fa(tables_dir, BF, 2, 8, 77777ULL, 0, 16, true);
        MahCuTpuPool pool_leg(tables_dir, BF, 2, 8, 77777ULL, 0, 16, false);
        if (!pool_fa.privq_factorization_a() || pool_leg.privq_factorization_a()) {
            std::fprintf(stderr, "FAIL: privq_factorization_a constructor flag mismatch!\n");
            return 1;
        }
        pool_fa.reset_cohort(0, true);
        pool_leg.reset_cohort(0, true);

        std::vector<i32> fa_acts(BF, 0);
        for (int step = 0; step < 30; ++step) {
            const auto& bfa = pool_fa.buffers(0);
            for (int g = 0; g < BF; ++g) {
                const int off = bfa.cand_offsets.ptr[g];
                const int lc = bfa.legal_counts.ptr[g];
                fa_acts[g] =
                    (lc > 0) ? static_cast<i32>(bfa.cand_action_id.ptr[off + (step % lc)]) : 0;
            }
            pool_fa.step_and_encode(0, fa_acts.data(), true, true);
            pool_leg.step_and_encode(0, fa_acts.data(), true, true);
        }

        V72EncodeMeta meta_fa = pool_fa.meta();
        V72EncodeMeta meta_leg = pool_leg.meta();
        if (!meta_fa.privq_factorization_a || meta_leg.privq_factorization_a) {
            std::fprintf(stderr, "FAIL: V72EncodeMeta privq_factorization_a mismatch!\n");
            return 1;
        }

        int fa_mismatches = 0;
        int leg_mismatches = 0;
        int ura_nonzero = 0;
        int fa_vs_leg_diffs = 0;
        const auto& bfa = pool_fa.buffers(0);
        const auto& bleg = pool_leg.buffers(0);
        const int cmp_ext_cols = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
        for (int g = 0; g < BF; ++g) {
            const State& s_fa = pool_fa.state(0, g);
            const State& s_leg = pool_leg.state(0, g);
            encode_priv_tokens_v72(
                pool_fa.tables(),
                s_fa,
                pool_fa.rules(),
                meta_fa,
                ref_priv.data()
            );
            const u16* got_fa = bfa.priv_extra.ptr +
                static_cast<std::size_t>(g) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        got_fa + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                        ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                            kTokenWidthV72,
                        static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                    ) != 0) {
                    ++fa_mismatches;
                    break;
                }
            }
            for (int f = 0; f < kTileTypes; ++f) {
                if (got_fa[f * kTpuPrivExtraColsV72 + 7] != 0U) {
                    ++ura_nonzero;
                }
            }
            for (int o = 0; o < 3; ++o) {
                if (got_fa[(35 + o) * kTpuPrivExtraColsV72 + 6] != 0U) {
                    ++ura_nonzero;
                }
            }

            encode_priv_tokens_v72(
                pool_leg.tables(),
                s_leg,
                pool_leg.rules(),
                meta_leg,
                ref_priv.data()
            );
            const u16* got_leg = bleg.priv_extra.ptr +
                static_cast<std::size_t>(g) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        got_leg + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                        ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                            kTokenWidthV72,
                        static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                    ) != 0) {
                    ++leg_mismatches;
                    break;
                }
            }
            if (std::memcmp(
                    got_fa,
                    got_leg,
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
                ) != 0) {
                ++fa_vs_leg_diffs;
            }
        }

        // Also verify encode_priv_only forwards meta_.privq_factorization_a identically
        std::memset(
            pool_fa.buffers(0).priv_extra.ptr,
            0xFF,
            static_cast<std::size_t>(BF) *
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        pool_fa.encode_priv_only(0);
        int fa_only_mismatches = 0;
        for (int g = 0; g < BF; ++g) {
            const State& s_fa = pool_fa.state(0, g);
            encode_priv_tokens_v72(
                pool_fa.tables(),
                s_fa,
                pool_fa.rules(),
                meta_fa,
                ref_priv.data()
            );
            const u16* got_fa = bfa.priv_extra.ptr +
                static_cast<std::size_t>(g) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        got_fa + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                        ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                            kTokenWidthV72,
                        static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                    ) != 0) {
                    ++fa_only_mismatches;
                    break;
                }
            }
        }

        std::printf(
            "[TEST 5] VR-1B Factorization-A parity (256 states): fa_mm=%d | fa_only_mm=%d | "
            "leg_mm=%d | ura_nz=%d | fa_vs_leg_diffs=%d/256\n",
            fa_mismatches,
            fa_only_mismatches,
            leg_mismatches,
            ura_nonzero,
            fa_vs_leg_diffs
        );
        if (fa_mismatches != 0 || fa_only_mismatches != 0 || leg_mismatches != 0 ||
            ura_nonzero != 0 || fa_vs_leg_diffs == 0) {
            std::fprintf(stderr, "FAIL: VR-1B Factorization-A parity check failed!\n");
            return 1;
        }
    }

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
                                bf2.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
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
                        PublicEventV72 ev_chk[kMaxEventsV72];
                        const int expected_ev_len =
                            encode_public_events_v72(saved_state[g], ev_chk);
                        // Fresh post-kyoku state has round_step==0 and event_lens==1 (single opening kPubEvDoraReveal)
                        if (saved_state[g].round.round_step != 0 ||
                            bf2.event_lens.ptr[g] != expected_ev_len ||
                            bf2.event_lens.ptr[g] != 1 || ev_chk[0].kind != kPubEvDoraReveal ||
                            bf2.is_terminated.ptr[g] != 0U || bf2.legal_counts.ptr[g] <= 0) {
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
                            saved_pub.data() + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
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
        // Verify encode_priv_only produces exact PrivQ tokens for frozen post-kyoku states
        pool.encode_priv_only(2);
        int post_kyoku_priv_mm = 0;
        const auto& bf2_end = pool.buffers(2);
        const int cmp_ext_cols_6 = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
        for (int g = 0; g < B; ++g) {
            if (frozen_seen[g] != 0U && frozen_is_term[g] == 0U) {
                encode_priv_tokens_v72(
                    pool.tables(),
                    pool.state(2, g),
                    pool.rules(),
                    pool.meta(),
                    ref_priv.data()
                );
                const u16* got_ext = bf2_end.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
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
        std::printf(
            "[TEST 6] stop_at_kyoku=true freeze: kyoku_only=%d | term=%d | violations=%d | "
            "post_kyoku_priv_mm=%d\n",
            kyoku_only_freezes,
            term_freezes,
            freeze_violations,
            post_kyoku_priv_mm
        );
        if (kyoku_only_freezes < 100 || term_freezes == 0 || freeze_violations != 0 ||
            post_kyoku_priv_mm != 0) {
            std::fprintf(stderr, "FAIL: stop_at_kyoku freeze verification failed!\n");
            return 1;
        }
    }

    // 7. Bet #2 ASI oversampled candidates (1200 snaps) + get_fork_snap_live_walls +
    //    materialize_crn_forks_indexed (k_branches=2 and k_branches=3)
    {
        pool.clear_fork_snaps();
        if (pool.fork_snap_count() != 0) {
            std::fprintf(stderr, "FAIL: clear_fork_snaps did not zero count!\n");
            return 1;
        }
        // Stage 4 waves x 300 candidates = 1200 snapshots across cohorts 0 & 1 at varying live walls
        constexpr int kWaveN = 300;
        constexpr int kTotalSnaps = 4 * kWaveN;
        std::vector<i32> expected_lw(kTotalSnaps, 0);
        std::vector<i32> expected_cohort(kTotalSnaps, 0);
        std::vector<i32> expected_gid(kTotalSnaps, 0);
        std::vector<i32> expected_tick(kTotalSnaps, 0);
        std::vector<State> expected_states(kTotalSnaps);

        std::vector<i32> wave_sel(kWaveN);
        for (int w = 0; w < 4; ++w) {
            const int c = w & 1;
            // Advance cohort by a few steps so live wall counts vary across waves
            for (int s = 0; s < 7; ++s) {
                const auto& bfc = pool.buffers(c);
                std::vector<i32> wacts(B, 0);
                for (int g = 0; g < B; ++g) {
                    const int lc = bfc.legal_counts.ptr[g];
                    wacts[g] = (lc > 0) ? bfc.cand_action_id_bk.ptr[g * 32] : 0;
                }
                pool.step_and_encode(c, wacts.data(), false, true, true, false);
            }
            const int dst_off = w * kWaveN;
            const int tick_id = 100 + w * 7;
            for (int i = 0; i < kWaveN; ++i) {
                const int gid = (i * 3 + w * 11) % B;
                wave_sel[i] = gid;
                const State& st = pool.state(c, gid);
                expected_states[dst_off + i] = st;
                expected_lw[dst_off + i] = static_cast<i32>(clamp_int(
                    static_cast<int>(st.round.next_deck_ix) -
                        static_cast<int>(st.round.last_deck_ix) + 1,
                    0,
                    70
                ));
                expected_cohort[dst_off + i] = c;
                expected_gid[dst_off + i] = gid;
                expected_tick[dst_off + i] = tick_id;
            }
            pool.save_fork_snaps(c, wave_sel.data(), dst_off, kWaveN, tick_id);
        }

        if (pool.fork_snap_count() != kTotalSnaps) {
            std::fprintf(
                stderr,
                "FAIL: expected %d buffered snapshots, got %d!\n",
                kTotalSnaps,
                pool.fork_snap_count()
            );
            return 1;
        }
        const auto t_lw0 = std::chrono::steady_clock::now();
        const std::vector<i32> got_lw = pool.get_fork_snap_live_walls();
        const double lw_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lw0)
                .count();
        const auto& got_meta = pool.fork_snap_meta();
        if (static_cast<int>(got_lw.size()) != kTotalSnaps ||
            static_cast<int>(got_meta.size()) != kTotalSnaps * 4) {
            std::fprintf(stderr, "FAIL: snapshot live_wall/meta size mismatch!\n");
            return 1;
        }
        int lw_mm = 0;
        for (int i = 0; i < kTotalSnaps; ++i) {
            if (got_lw[i] != expected_lw[i] || got_meta[i * 4 + 0] != expected_cohort[i] ||
                got_meta[i * 4 + 1] != expected_gid[i] || got_meta[i * 4 + 2] != expected_tick[i] ||
                got_meta[i * 4 + 3] != expected_lw[i]) {
                ++lw_mm;
            }
        }
        if (lw_mm != 0) {
            std::fprintf(stderr, "FAIL: get_fork_snap_live_walls/meta had %d mismatches!\n", lw_mm);
            return 1;
        }

        auto verify_indexed_k = [&](int k_branches, int n_roots, u64 seed_base) -> bool {
            std::vector<i32> idx(n_roots);
            for (int i = 0; i < n_roots; ++i) {
                idx[i] = (kTotalSnaps - 1 - i * 7) % kTotalSnaps;
                if (idx[i] < 0) {
                    idx[i] += kTotalSnaps;
                }
            }
            // Deliberately dirty fork_frozen on cohort 2 first to prove materialize clears all lanes
            std::memset(pool.buffers(2).fork_frozen.ptr, 1, static_cast<std::size_t>(B));

            pool.materialize_crn_forks_indexed(
                2,
                idx.data(),
                n_roots,
                k_branches,
                seed_base,
                true,
                false
            );
            const auto& bf2 = pool.buffers(2);

            for (int g = 0; g < B; ++g) {
                if (bf2.fork_frozen.ptr[g] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL: k=%d fork_frozen[%d] not cleared!\n",
                        k_branches,
                        g
                    );
                    return false;
                }
            }
            for (int i = 0; i < n_roots; ++i) {
                const int lane0 = i * k_branches;
                const std::size_t l0 = static_cast<std::size_t>(lane0);
                if (std::memcmp(&pool.state(2, lane0), &expected_states[idx[i]], sizeof(State)) !=
                    0) {
                    std::fprintf(
                        stderr,
                        "FAIL: k=%d root %d state mismatch vs snapshot!\n",
                        k_branches,
                        i
                    );
                    return false;
                }
                for (int b = 1; b < k_branches; ++b) {
                    const int lane = lane0 + b;
                    const std::size_t lu = static_cast<std::size_t>(lane);
                    if (std::memcmp(&pool.state(2, lane0), &pool.state(2, lane), sizeof(State)) !=
                            0 ||
                        bf2.actor_seat.ptr[l0] != bf2.actor_seat.ptr[lu] ||
                        bf2.event_lens.ptr[l0] != bf2.event_lens.ptr[lu] ||
                        bf2.legal_counts.ptr[l0] != bf2.legal_counts.ptr[lu] ||
                        std::memcmp(
                            bf2.scores4.ptr + l0 * 4U,
                            bf2.scores4.ptr + lu * 4U,
                            4U * sizeof(i32)
                        ) != 0 ||
                        std::memcmp(
                            bf2.tok_pub.ptr + l0 * static_cast<std::size_t>(kTpuTokenFloatsV72),
                            bf2.tok_pub.ptr + lu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                            static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            bf2.tok_pub_pad128.ptr + l0 * 39U * 128U,
                            bf2.tok_pub_pad128.ptr + lu * 39U * 128U,
                            39U * 128U * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            bf2.priv_extra.ptr +
                                l0 *
                                    static_cast<std::size_t>(
                                        kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                    ),
                            bf2.priv_extra.ptr +
                                lu *
                                    static_cast<std::size_t>(
                                        kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                    ),
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            bf2.events_u32.ptr + l0 * 72U,
                            bf2.events_u32.ptr + lu * 72U,
                            72U * sizeof(u32)
                        ) != 0 ||
                        std::memcmp(
                            bf2.desc_bk.ptr + l0 * 32U * 16U,
                            bf2.desc_bk.ptr + lu * 32U * 16U,
                            32U * 16U
                        ) != 0 ||
                        std::memcmp(
                            bf2.cand_action_id_bk.ptr + l0 * 32U,
                            bf2.cand_action_id_bk.ptr + lu * 32U,
                            32U * sizeof(i32)
                        ) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: k=%d root %d branch %d encoded obs mismatch!\n",
                            k_branches,
                            i,
                            b
                        );
                        return false;
                    }
                }
            }
            for (int g = n_roots * k_branches; g < B; ++g) {
                if (bf2.is_terminated.ptr[g] != 1U || bf2.legal_counts.ptr[g] != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: k=%d unused lane %d not terminated!\n",
                        k_branches,
                        g
                    );
                    return false;
                }
            }
            // Step all k_branches identically across kyoku boundaries to prove locked CRN seed
            int k_kyoku_trans = 0;
            int k_div = 0;
            for (int step = 0; step < 220; ++step) {
                std::vector<i32> kacts(B, 0);
                for (int i = 0; i < n_roots; ++i) {
                    const int l0 = i * k_branches;
                    const int lc0 = bf2.legal_counts.ptr[l0];
                    const i32 a = (lc0 > 0) ? bf2.cand_action_id_bk.ptr[l0 * 32] : 0;
                    for (int b = 0; b < k_branches; ++b) {
                        kacts[l0 + b] = a;
                    }
                }
                pool.step_and_encode(2, kacts.data(), false, false, true, false);
                for (int i = 0; i < n_roots; ++i) {
                    const int l0 = i * k_branches;
                    if (bf2.kyoku_done.ptr[l0] != 0U) {
                        ++k_kyoku_trans;
                    }
                    const State& s0 = pool.state(2, l0);
                    for (int b = 1; b < k_branches; ++b) {
                        const State& sb = pool.state(2, l0 + b);
                        if (std::memcmp(s0.round.deck, sb.round.deck, sizeof(s0.round.deck)) != 0 ||
                            std::memcmp(
                                s0.players.hand,
                                sb.players.hand,
                                sizeof(s0.players.hand)
                            ) != 0) {
                            ++k_div;
                        }
                    }
                }
            }
            std::printf(
                "[TEST 7.%d] Indexed CRN forks (k=%d, N=%d/%d snaps): kyoku_trans=%d | "
                "divergences=%d\n",
                k_branches,
                k_branches,
                n_roots,
                kTotalSnaps,
                k_kyoku_trans,
                k_div
            );
            return k_kyoku_trans > 0 && k_div == 0;
        };

        if (!verify_indexed_k(2, 64, 0x11223344ULL) || !verify_indexed_k(3, 128, 0x55667788ULL)) {
            return 1;
        }

        // Verify bounds checks throw on OOB index or N * k_branches > B
        bool caught_cap = false;
        try {
            std::vector<i32> too_many(200, 0);
            pool.materialize_crn_forks_indexed(2, too_many.data(), 200, 3, 1ULL);
        } catch (const std::invalid_argument&) {
            caught_cap = true;
        }
        bool caught_oob = false;
        try {
            i32 bad_idx[2] = {0, kTotalSnaps};
            pool.materialize_crn_forks_indexed(2, bad_idx, 2, 2, 1ULL);
        } catch (const std::out_of_range&) {
            caught_oob = true;
        }
        bool caught_neg = false;
        try {
            i32 neg_idx[2] = {-1, 0};
            pool.materialize_crn_forks_indexed(2, neg_idx, 2, 2, 1ULL);
        } catch (const std::out_of_range&) {
            caught_neg = true;
        }
        std::printf(
            "[TEST 7] ASI snaps=%d | live_wall_query=%.4fms | bounds_checks=(%d,%d,%d)\n",
            kTotalSnaps,
            lw_ms,
            caught_cap ? 1 : 0,
            caught_oob ? 1 : 0,
            caught_neg ? 1 : 0
        );
        if (!caught_cap || !caught_oob || !caught_neg) {
            std::fprintf(stderr, "FAIL: materialize_crn_forks_indexed bounds check failed!\n");
            return 1;
        }
    }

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
        const u16 got_m0 = tok[static_cast<std::size_t>(row0 * kTpuTokenWidthV72 + 65 + 0 * 6 + 3)];
        const u16 got_m1 = tok[static_cast<std::size_t>(row0 * kTpuTokenWidthV72 + 65 + 1 * 6 + 3)];
        const u16 got_m2 = tok[static_cast<std::size_t>(row0 * kTpuTokenWidthV72 + 65 + 2 * 6 + 3)];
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

    // 9. P0 Pillar: crn_group=4 shared quad wall seed, rotated starting dealer, and auto-reset parity
    {
        constexpr int BC = 128;
        MahCuTpuPool crn_pool(tables_dir, BC, 2, 4, 424242ULL, 0, 16, false, 4);
        if (crn_pool.crn_group() != 4) {
            std::fprintf(stderr, "FAIL: crn_group() property != 4\n");
            return 1;
        }
        crn_pool.reset_cohort(0, false);
        const auto& bfc = crn_pool.buffers(0);
        for (int q = 0; q < BC / 4; ++q) {
            const int g0 = 4 * q;
            const auto& s0 = crn_pool.state(0, g0);
            const u64 seed0 = bfc.game_wall_seed.ptr[g0];
            const int d0 = bfc.init_dealer.ptr[g0];
            if (d0 != static_cast<int>(s0.round.dealer) || bfc.quad_gen.ptr[g0] != 1) {
                std::fprintf(
                    stderr,
                    "FAIL: crn_group=4 quad %d init_dealer/quad_gen mismatch!\n",
                    q
                );
                return 1;
            }
            for (int k = 1; k < 4; ++k) {
                const int gk = g0 + k;
                const auto& sk = crn_pool.state(0, gk);
                if (bfc.game_wall_seed.ptr[gk] != seed0 ||
                    std::memcmp(s0.round.deck, sk.round.deck, sizeof(s0.round.deck)) != 0 ||
                    bfc.init_dealer.ptr[gk] != ((d0 + k) & 3) ||
                    static_cast<int>(sk.round.dealer) != ((d0 + k) & 3)) {
                    std::fprintf(
                        stderr,
                        "FAIL: crn_group=4 quad %d lane %d wall/dealer mismatch!\n",
                        q,
                        k
                    );
                    return 1;
                }
            }
        }
        // Adjacent quads must still have independent walls
        double adj_q_shared = 0.0;
        for (int q = 0; q + 1 < BC / 4; ++q) {
            const auto& sq0 = crn_pool.state(0, 4 * q);
            const auto& sq1 = crn_pool.state(0, 4 * (q + 1));
            int sh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                sh += std::min(
                    static_cast<int>(sq0.players.hand[0][f]),
                    static_cast<int>(sq1.players.hand[0][f])
                );
            }
            adj_q_shared += static_cast<double>(sh);
        }
        const double mean_q_shared = adj_q_shared / static_cast<double>(BC / 4 - 1);
        // Step until multiple quads complete hanchan 1 and auto-reset into quad_gen == 2
        std::vector<i32> cacts(BC, 0);
        int gen2_checked = 0;
        std::vector<u64> seen_gen2_seed(static_cast<std::size_t>(BC / 4), 0ULL);
        for (int step = 0; step < 2000 && gen2_checked < 64; ++step) {
            for (int g = 0; g < BC; ++g) {
                const int lc = bfc.legal_counts.ptr[g];
                cacts[g] = (lc > 0) ? bfc.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
            }
            crn_pool.step_and_encode(0, cacts.data(), false, true, true);
            for (int q = 0; q < BC / 4; ++q) {
                for (int k = 0; k < 4; ++k) {
                    const int gk = 4 * q + k;
                    if (bfc.quad_gen.ptr[gk] == 2) {
                        if (seen_gen2_seed[q] == 0ULL) {
                            seen_gen2_seed[q] = bfc.game_wall_seed.ptr[gk];
                        } else if (seen_gen2_seed[q] != bfc.game_wall_seed.ptr[gk]) {
                            std::fprintf(
                                stderr,
                                "FAIL: crn_group=4 quad %d gen=2 seed mismatch!\n",
                                q
                            );
                            return 1;
                        }
                        ++gen2_checked;
                    }
                }
            }
        }
        std::printf(
            "[TEST 9] crn_group=4 OK: adj_quad_shared=%.3f | gen2_seed_checks=%d\n",
            mean_q_shared,
            gen2_checked
        );
        if (mean_q_shared < 2.5 || mean_q_shared > 5.5 || gen2_checked == 0) {
            std::fprintf(stderr, "FAIL: crn_group=4 independence or auto-reset check failed!\n");
            return 1;
        }
    }

    // 10. W-01 P0 Chankan hand_with_red[op] safety & CUDA eval_quad_seed parity
    {
        State st = pool.state(0, 0);
        st.current_player = 0;
        st.round.kan_declared = 1;
        st.round.last_player =
            3;  // highest seat index: hand[3] + 3 bytes would read past hand[3][33]!
        std::memset(st.players.hand[3], 0, sizeof(st.players.hand[3]));
        std::memset(st.players.hand_with_red[3], 0, sizeof(st.players.hand_with_red[3]));
        // Set up a valid 13-tile tenpai hand for seat 3 waiting on 1m (face 0) with red 5m in hand_with_red[3][34]=1
        st.players.hand[3][0] = 1;  // single 1m waiting for pair
        st.players.hand[3][1] = 3;
        st.players.hand[3][2] = 3;
        st.players.hand[3][3] = 3;
        st.players.hand[3][4] = 3;
        for (int f = 0; f < kTileTypes; ++f) {
            st.players.hand_with_red[3][f] = st.players.hand[3][f];
        }
        st.players.hand_with_red[3][4] = 2;
        st.players.hand_with_red[3][34] = 1;  // red 5m
        st.players.meld_counts[3] = 0;
        std::vector<u16> priv_ex(
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0U
        );
        std::vector<u8> b1(4U * 37U, 0U);
        u64 b2w[3] = {};
        u64 b2d[3] = {};
        encode_priv_extra_v72(
            pool.tables(),
            st,
            priv_ex.data(),
            b1.data(),
            b2w,
            b2d,
            &pool.rules(),
            false
        );
        // Seat 3 is rel opp o=2 from actor=0; waiting on 1m (bit 0) -> priv_ex[0*16 + 4 + 2] == 1.0F (0x3f80)
        const u16 got_wait = priv_ex[0U * static_cast<std::size_t>(kTpuPrivExtraColsV72) + 6U];
        if (got_wait != static_cast<u16>(0x3F80U)) {
            std::fprintf(
                stderr,
                "FAIL: Chankan hand_with_red wait encoding mismatch: 0x%04x\n",
                got_wait
            );
            return 1;
        }
        // Verify eval_quad_seed parity: indep_dir_seeds=true gives distinct seeds for swap_seats=false vs true
        pool.reset_eval_quads(2, 81000ULL, 0ULL, false, true, false, true);
        const u64 s_1v3 = pool.buffers(2).game_wall_seed.ptr[0];
        pool.reset_eval_quads(2, 81000ULL, 0ULL, false, true, true, true);
        const u64 s_3v1 = pool.buffers(2).game_wall_seed.ptr[0];
        pool.reset_eval_quads(2, 81000ULL, 0ULL, false, true, true, false);
        const u64 s_coupled = pool.buffers(2).game_wall_seed.ptr[0];
        const u64 exp_1v3 = lane_seed(mix_u64(81000ULL ^ 0x00000000E7A172D1ULL), 1);
        const u64 exp_3v1 = lane_seed(mix_u64(81000ULL ^ 0x3F1B72D19E3779B9ULL), 1);
        std::printf(
            "[TEST 10] W-01 Chankan hand_with_red OK (0x%04x) | eval_quad_seed CUDA parity OK "
            "(1v3!=3v1: %d)\n",
            static_cast<unsigned>(got_wait),
            (s_1v3 != s_3v1) ? 1 : 0
        );
        if (s_1v3 != exp_1v3 || s_3v1 != exp_3v1 || s_coupled != exp_1v3 || s_1v3 == s_3v1) {
            std::fprintf(stderr, "FAIL: eval_quad_seed CUDA parity failed!\n");
            return 1;
        }
    }

    // 11. [39, 112] Public & [39, 128] Privileged Wire Expansion: ScoreLadder, PASSED_THIS_CYCLE,
    //     Kabe/Sotogawa/Suji-Danger, pad128 zero cols 112..127, and Fact-A safety of extra 8..15
    {
        auto bf16_to_f32 = [](u16 b) -> float {
            const u32 u = static_cast<u32>(b) << 16U;
            float f = 0.0F;
            std::memcpy(&f, &u, sizeof(float));
            return f;
        };

        // 11a. ScoreLadder exact grades (direct ron, other ron, tsumo, passed_by_ron, passed_by_tsumo)
        RoundState rd{};
        rd.dealer = 1;  // seat 1 is dealer
        rd.kyotaku = 1;  // +1000
        rd.honba = 1;  // +300 ron / +400 tsumo swing
        for (int p = 0; p < 4; ++p) {
            rd.init_wind[p] = static_cast<i8>(p);
        }
        rd.score[0] = 200;  // 20000 (non-dealer, init_wind=0)
        rd.score[1] = 280;  // 28000 (dealer, init_wind=1): gap_ho = 8000 (tb=0 since 0<1)
        rd.score[2] =
            200;  // 20000 (tied with hero, init_wind=2): hero ahead by tie-break -> grade 0!
        rd.score[3] = 950;  // 95000 (non-dealer): huge gap -> other_ron > 64000 -> grade 13!

        const auto g01 = v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 0, 1);
        // gap_ho = 8000.
        // BY_DIRECT_RON: req = (8000 - 1000 - 600 + 1)/2 = 3200 -> grade 3 (non-dealer tbl[3]=3200)
        // BY_OTHER_RON:  req = 8000 - 1000 - 300 = 6700 -> grade 7 (non-dealer tbl[7]=8000)
        // BY_TSUMO (non-dealer vs dealer): 2*ceil100(2B) + 2*ceil100(B) + 1400 >= 8000 -> g=5
        // PASSED_BY_RON / PASSED_BY_TSUMO: seat 1 already ahead of seat 0 -> 0, 0
        if (g01.by_direct_ron != 3 || g01.by_other_ron != 7 || g01.by_tsumo != 5 ||
            g01.passed_by_ron != 0 || g01.passed_by_tsumo != 0) {
            std::fprintf(
                stderr,
                "FAIL: ScoreLadder g01 mismatch: got (%d,%d,%d,%d,%d), expected (3,7,5,0,0)\n",
                g01.by_direct_ron,
                g01.by_other_ron,
                g01.by_tsumo,
                g01.passed_by_ron,
                g01.passed_by_tsumo
            );
            return 1;
        }
        const auto g02 = v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 0, 2);
        // Hero ahead of seat 2 via init_wind tie-break (0 < 2): g02[0..2] == 0;
        // seat 2 gap_oh=100, kyotaku=1000 -> req_ron=0 -> grade 0, tsumo -> grade 1
        if (g02.by_direct_ron != 0 || g02.by_other_ron != 0 || g02.by_tsumo != 0 ||
            g02.passed_by_ron != 0 || g02.passed_by_tsumo != 1) {
            std::fprintf(
                stderr,
                "FAIL: ScoreLadder tie-break g02 mismatch: got (%d,%d,%d,%d,%d), expected "
                "(0,0,0,0,1)\n",
                g02.by_direct_ron,
                g02.by_other_ron,
                g02.by_tsumo,
                g02.passed_by_ron,
                g02.passed_by_tsumo
            );
            return 1;
        }
        const auto g03 = v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 0, 3);
        // gap_ho = 75000 -> BY_OTHER_RON req = 73700 > 64000 -> grade 13!
        if (g03.by_other_ron != 13) {
            std::fprintf(
                stderr,
                "FAIL: ScoreLadder unreachable g03.by_other_ron=%d (expected 13)\n",
                g03.by_other_ron
            );
            return 1;
        }

        // 11b. PASSED_THIS_CYCLE + Kabe + Early Sotogawa + Dora Proximity + Suji Danger synthetic check
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 7;  // South-4 (All-Last)
        st.round.round_limit = 7;
        st.round.dealer = 0;
        st.round.dora_indicators[0] = 3;  // 4m indicator -> 5m (face 4) is dora!
        st.round.score[0] = 240;
        st.round.score[1] = 260;
        st.round.score[2] = 250;
        st.round.score[3] = 250;
        // Build rivers & action_history:
        // Step 0: seat 1 discards 4m (face 3) -> early sotogawa marks 1m,2m,3m!
        // Step 1: seat 2 discards 9p (face 17)
        // Step 2: seat 3 discards 6s (face 23) -> early sotogawa marks 7s,8s,9s!
        // Step 3: seat 0 discards 2p (face 10)
        // Step 4: seat 1 discards 8m (face 7) (seat 1 stops here -> seat 1 passed ONLY nothing after step 4? No, step 5 is after!)
        // Step 5: seat 2 discards 7p (face 15) (passed by seat 1 & seat 3, NOT seat 2!)
        // Step 6: seat 3 discards 3s (face 20) (passed by seat 1 & seat 2, NOT seat 3!)
        // Add 4 copies of 2m (face 1) to public rivers so 1m (face 0) has NO_CHANCE_OUTER_KABE=1.0!
        auto push_disc = [&](int p, int tile37, bool tsumo, bool rii) {
            const int slot = static_cast<int>(st.players.discard_counts[p]);
            st.players.river[p][slot] = river_pack_discard(tile37, tsumo, rii);
            st.players.discard_counts[p] = static_cast<i8>(slot + 1);
            const int stp = st.round.round_step++;
            st.round.action_history[0][stp] = static_cast<i8>(p);
            st.round.action_history[1][stp] = static_cast<i8>(tile37);
            st.round.action_history[2][stp] = static_cast<i8>(tsumo ? 1 : 0);
        };
        push_disc(0, 1, false, false);  // 2m #1
        push_disc(1, 1, false, false);  // 2m #2
        push_disc(2, 1, false, false);  // 2m #3
        push_disc(3, 1, false, false);  // 2m #4 -> pub_cnt[1] == 4!
        push_disc(1, 3, false, false);  // seat 1 early 4m -> sotogawa 1m,2m,3m
        push_disc(2, 17, false, false);  // seat 2 9p
        push_disc(3, 23, false, false);  // seat 3 early 6s -> sotogawa 7s,8s,9s
        push_disc(0, 10, false, false);  // hero 2p
        push_disc(1, 7, false, true);  // seat 1 riichi decl 8m (tedashi!)
        st.players.riichi[1] = true;
        push_disc(
            2,
            15,
            true,
            false
        );  // seat 2 7p -> passed_this_cycle for opp0(seat1) & opp2(seat3)
        push_disc(
            3,
            20,
            false,
            false
        );  // seat 3 3s -> passed_this_cycle for opp0(seat1) & opp1(seat2)

        std::vector<u16> tok112(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        encode_actor_tokens_v72_fast(
            pool.tables(),
            st,
            pool.rules(),
            pool.meta(),
            false,
            tok112.data()
        );
        auto at112 = [&](int r, int c) -> float {
            return bf16_to_f32(tok112[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]);
        };
        // PASSED_THIS_CYCLE:
        // opp0 (seat 1, col 96): 7p(15)=1, 3s(20)=1, 8m(7)=0 (own discard), 2p(10)=0 (before seat 1's discard)
        // opp1 (seat 2, col 97): 3s(20)=1, 7p(15)=0 (own discard)
        // opp2 (seat 3, col 98): 3s(20)=0 (own discard), 7p(15)=0 (before seat 3's discard)
        if (at112(15, 96) != 1.0F || at112(20, 96) != 1.0F || at112(7, 96) != 0.0F ||
            at112(10, 96) != 0.0F || at112(20, 97) != 1.0F || at112(15, 97) != 0.0F ||
            at112(20, 98) != 0.0F || at112(15, 98) != 0.0F) {
            std::fprintf(stderr, "FAIL: PASSED_THIS_CYCLE mismatch!\n");
            return 1;
        }
        // NO_CHANCE_OUTER_KABE on 1m (face 0, neighbor 2m has pub_cnt=4)
        if (at112(0, 100) != 1.0F || at112(0, 101) != 0.0F) {
            std::fprintf(stderr, "FAIL: NO_CHANCE_OUTER_KABE on 1m failed!\n");
            return 1;
        }
        // EARLY_SOTOGAWA: 1m(0)=1, 3m(2)=1, 4m(3)=0, 8s(25)=1, 6s(23)=0
        if (at112(0, 102) != 1.0F || at112(2, 102) != 1.0F || at112(3, 102) != 0.0F ||
            at112(25, 102) != 1.0F || at112(23, 102) != 0.0F) {
            std::fprintf(stderr, "FAIL: EARLY_SOTOGAWA mismatch!\n");
            return 1;
        }
        // TILE_DORA_PROXIMITY: 5m(4)=1.0, 4m(3)=0.5, 6m(5)=0.5, 1m(0)=0.0
        if (at112(4, 107) != 1.0F || at112(3, 107) != 0.5F || at112(5, 107) != 0.5F ||
            at112(0, 107) != 0.0F) {
            std::fprintf(stderr, "FAIL: TILE_DORA_PROXIMITY mismatch!\n");
            return 1;
        }
        // OPP_SUJI_DANGER_MAX (seat 1 is riichi with 8m(7) & 4m(3) & 2m(1) in river):
        //   8m(7) -> genbutsu -> 0.0; 7p(15) -> passed_this_cycle -> 0.0;
        //   1m(0) -> suji of 4m(3) -> 0.25; 5m(4) -> half-suji of 2m(1) & 8m(7) -> BOTH safe -> 0.25;
        //   6m(5) -> neither 3m nor 9m safe -> live 1.0!
        if (at112(7, 108) != 0.0F || at112(15, 108) != 0.0F || at112(0, 108) != 0.25F ||
            at112(4, 108) != 0.25F || at112(5, 108) != 1.0F) {
            std::fprintf(stderr, "FAIL: OPP_SUJI_DANGER_MAX mismatch!\n");
            return 1;
        }
        // Opp0 (seat 1, row 35) riichi decl is tedashi -> col 102 == +1.0F; west_extension_possible (row 38, col 97) == 1.0F
        if (at112(35, 102) != 1.0F || at112(38, 97) != 1.0F || at112(38, 107) != 1.0F ||
            at112(38, 108) != 1.0F) {
            std::fprintf(stderr, "FAIL: Seat/Match extended cols mismatch!\n");
            return 1;
        }

        // 11c. Verify tok_pub_pad128 mirror + zero cols 112..127 & Fact-A invariance of priv_extra 8..15
        const auto& bf0 = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const u16* tp = bf0.tok_pub.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
            const u16* t128 = bf0.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        t128 + static_cast<std::size_t>(r) * 128U,
                        tp + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                        static_cast<std::size_t>(kTpuTokenWidthV72) * sizeof(u16)
                    ) != 0) {
                    std::fprintf(stderr, "FAIL: tok_pub_pad128[:, :112] mismatch vs tok_pub!\n");
                    return 1;
                }
                for (int c = kTpuTokenWidthV72; c < 128; ++c) {
                    if (t128[static_cast<std::size_t>(r) * 128U + static_cast<std::size_t>(c)] !=
                        0U) {
                        std::fprintf(stderr, "FAIL: tok_pub_pad128 col %d non-zero!\n", c);
                        return 1;
                    }
                }
            }
        }
        // Fact-A invariance test: changing face-down ura_dora_indicators must leave ALL 16 priv_extra cols bit-exact!
        State s_fa1 = pool.state(0, 0);
        State s_fa2 = s_fa1;
        for (int d = 0; d < kMaxDoraIndicators; ++d) {
            s_fa2.round.ura_dora_indicators[d] = static_cast<i8>((d * 7 + 5) % 34);
        }
        std::vector<u16> pe1(
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0U
        );
        std::vector<u16> pe2(
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0U
        );
        encode_priv_extra_v72(
            pool.tables(),
            s_fa1,
            pe1.data(),
            nullptr,
            nullptr,
            nullptr,
            &pool.rules(),
            true
        );
        encode_priv_extra_v72(
            pool.tables(),
            s_fa2,
            pe2.data(),
            nullptr,
            nullptr,
            nullptr,
            &pool.rules(),
            true
        );
        if (std::memcmp(pe1.data(), pe2.data(), pe1.size() * sizeof(u16)) != 0) {
            std::fprintf(
                stderr,
                "FAIL: Fact-A priv_extra[0..15] leaked face-down ura_dora_indicators!\n"
            );
            return 1;
        }
        std::printf(
            "[TEST 11] [39,112]/[39,128] Wire OK: ScoreLadder + PASSED_THIS_CYCLE + "
            "Kabe/Sotogawa/Suji + pad128[112..127]==0 + Fact-A 16-col invariance!\n"
        );
    }

    // 12. TPU-4 regression: clone_crn_pairs clears stale termination/done flags and enforces alias/bounds guards
    {
        auto& bf2 = pool.buffers(2);
        // Freeze all cohort 2 lanes first, then seed stale term_done/kyoku_done flags.
        pool.clone_crn_pairs(0, 2, nullptr, 0, 1ULL);
        if (bf2.is_terminated.ptr[0] != 1U || bf2.is_terminated.ptr[1] != 1U) {
            std::fprintf(stderr, "FAIL: expected terminated cohort 2 lanes before TEST 12!\n");
            return 1;
        }
        for (int g = 0; g < 12; ++g) {
            bf2.term_done.ptr[g] = 1U;
            bf2.kyoku_done.ptr[g] = 1U;
        }
        std::vector<i32> t4_src = {0, 1, 2, 3};
        pool.clone_crn_pairs(0, 2, t4_src.data(), 4, 0x11223344ULL);
        for (int d = 0; d < 8; ++d) {
            if (pool.state(2, d).terminated || bf2.is_terminated.ptr[d] != 0U ||
                bf2.term_done.ptr[d] != 0U || bf2.kyoku_done.ptr[d] != 0U ||
                bf2.legal_counts.ptr[d] <= 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TPU-4 cloned lane %d has stale flags (state_term=%d is_term=%u "
                    "term_done=%u kyoku_done=%u lc=%d)\n",
                    d,
                    pool.state(2, d).terminated ? 1 : 0,
                    static_cast<unsigned>(bf2.is_terminated.ptr[d]),
                    static_cast<unsigned>(bf2.term_done.ptr[d]),
                    static_cast<unsigned>(bf2.kyoku_done.ptr[d]),
                    bf2.legal_counts.ptr[d]
                );
                return 1;
            }
        }
        for (int g = 8; g < B; ++g) {
            if (!pool.state(2, g).terminated || bf2.is_terminated.ptr[g] != 1U ||
                bf2.term_done.ptr[g] != 0U || bf2.kyoku_done.ptr[g] != 0U ||
                bf2.legal_counts.ptr[g] != 0) {
                std::fprintf(stderr, "FAIL: TPU-4 unused lane %d not cleanly frozen!\n", g);
                return 1;
            }
        }
        std::vector<i32> t4_acts(B, 0);
        for (int d = 0; d < 8; ++d) {
            t4_acts[d] = static_cast<i32>(bf2.cand_action_id.ptr[bf2.cand_offsets.ptr[d]]);
        }
        const int tc_after_step = pool.step_and_encode(2, t4_acts.data(), false, false);
        if (tc_after_step <= 0) {
            std::fprintf(
                stderr,
                "FAIL: TPU-4 cloned live lanes did not produce legal actions after step!\n"
            );
            return 1;
        }

        const i32 bad_neg[1] = {-1};
        const i32 bad_hi[1] = {B};
        bool bounds_ok = true;
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.clone_crn_pairs(0, 0, t4_src.data(), 1, 1ULL);
            },
            "clone_crn_pairs src==dst"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.clone_crn_pairs(-1, 2, t4_src.data(), 1, 1ULL);
            },
            "clone_crn_pairs src<0"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.clone_crn_pairs(0, 3, t4_src.data(), 1, 1ULL);
            },
            "clone_crn_pairs dst>=C"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.clone_crn_pairs(0, 2, t4_src.data(), -1, 1ULL);
            },
            "clone_crn_pairs num_pairs<0"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.clone_crn_pairs(0, 2, t4_src.data(), B / 2 + 1, 1ULL);
            },
            "clone_crn_pairs 2*num_pairs>B"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.clone_crn_pairs(0, 2, nullptr, 1, 1ULL);
            },
            "clone_crn_pairs null src_indices"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.clone_crn_pairs(0, 2, bad_neg, 1, 1ULL);
            },
            "clone_crn_pairs sg<0"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.clone_crn_pairs(0, 2, bad_hi, 1, 1ULL);
            },
            "clone_crn_pairs sg>=B"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.save_fork_snaps(-1, t4_src.data(), 0, 1);
            },
            "save_fork_snaps cohort<0"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.save_fork_snaps(0, t4_src.data(), -1, 1);
            },
            "save_fork_snaps dst_offset<0"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.save_fork_snaps(0, t4_src.data(), 0, -1);
            },
            "save_fork_snaps count<0"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                pool.save_fork_snaps(0, nullptr, 0, 1);
            },
            "save_fork_snaps null src_indices"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.save_fork_snaps(0, bad_neg, 0, 1);
            },
            "save_fork_snaps sg<0"
        );
        bounds_ok &= expect_throws<std::out_of_range>(
            [&] {
                pool.save_fork_snaps(0, bad_hi, 0, 1);
            },
            "save_fork_snaps sg>=B"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                MahCuTpuPool bad_b(tables_dir, 0, 2, 1, 1ULL, 0, 16);
            },
            "ctor batch<=0"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                MahCuTpuPool bad_c(tables_dir, 8, 0, 1, 1ULL, 0, 16);
            },
            "ctor num_cohorts<=0"
        );
        bounds_ok &= expect_throws<std::invalid_argument>(
            [&] {
                MahCuTpuPool bad_tc(tables_dir, 8, 2, 1, 1ULL, 0, 0);
            },
            "ctor tc_mult<=0"
        );
        if (!bounds_ok) {
            return 1;
        }
        std::printf("[TEST 12] TPU-4 clone_crn_pairs reset & alias/bounds guards OK\n");
    }

    // 13. TPU-5 regression: compact_descriptors overflow keeps offsets in [0, max_tc] & zeroes stale tail
    {
        constexpr int kTightB = 8;
        constexpr int kTightMult = 4;
        MahCuTpuPool tight_pool(tables_dir, kTightB, 1, 2, 77777ULL, 0, kTightMult);
        auto& tbf = tight_pool.buffers(0);
        std::memset(tbf.desc_compact.ptr, 0x5A, static_cast<std::size_t>(tbf.max_tc) * 16U);
        std::memset(tbf.cand_action_id.ptr, 0x5A, static_cast<std::size_t>(tbf.max_tc));
        for (int i = 0; i < tbf.max_tc; ++i) {
            tbf.cand_game_id.ptr[i] = -7;
        }
        tight_pool.reset_cohort(0, false);

        int written = 0;
        for (int g = 0; g < kTightB; ++g) {
            const int off = tbf.cand_offsets.ptr[g];
            const int lc = tbf.legal_counts.ptr[g];
            if (off < 0 || off > tbf.max_tc || lc < 0 || off + lc > tbf.max_tc) {
                std::fprintf(
                    stderr,
                    "FAIL: TPU-5 Case A OOB offset/count for g=%d (off=%d lc=%d max_tc=%d)\n",
                    g,
                    off,
                    lc,
                    tbf.max_tc
                );
                return 1;
            }
            for (int k = 0; k < lc; ++k) {
                if (tbf.cand_game_id.ptr[off + k] != g) {
                    std::fprintf(
                        stderr,
                        "FAIL: TPU-5 Case A wrong cand_game_id at slot %d\n",
                        off + k
                    );
                    return 1;
                }
            }
            if (lc == 0) {
                const i8* bk = tbf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U;
                for (std::size_t b = 0; b < 32U * 16U; ++b) {
                    if (bk[b] != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: TPU-5 Case A non-zero desc_bk on dropped game %d\n",
                            g
                        );
                        return 1;
                    }
                }
            }
            written += lc;
        }
        if (tbf.overflow_count <= 0 || tbf.actual_tc <= tbf.max_tc || written <= 0 ||
            written >= tbf.max_tc) {
            std::fprintf(
                stderr,
                "FAIL: TPU-5 Case A expected partial overflow (overflows=%d actual_tc=%d "
                "written=%d max_tc=%d)\n",
                tbf.overflow_count,
                tbf.actual_tc,
                written,
                tbf.max_tc
            );
            return 1;
        }
        for (int i = written; i < tbf.max_tc; ++i) {
            if (tbf.cand_game_id.ptr[i] != kTightB || tbf.cand_action_id.ptr[i] != 0U) {
                std::fprintf(
                    stderr,
                    "FAIL: TPU-5 Case A stale tail slot %d (gid=%d aid=%u)\n",
                    i,
                    tbf.cand_game_id.ptr[i],
                    static_cast<unsigned>(tbf.cand_action_id.ptr[i])
                );
                return 1;
            }
            for (int b = 0; b < 16; ++b) {
                if (tbf.desc_compact.ptr[static_cast<std::size_t>(i) * 16U + b] != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: TPU-5 Case A stale desc_compact tail at slot %d\n",
                        i
                    );
                    return 1;
                }
            }
        }

        MahCuTpuPool zero_pool(tables_dir, kTightB, 1, 2, 77777ULL, 0, 1);
        auto& zbf = zero_pool.buffers(0);
        std::memset(zbf.desc_compact.ptr, 0x3C, static_cast<std::size_t>(zbf.max_tc) * 16U);
        std::memset(zbf.cand_action_id.ptr, 0x3C, static_cast<std::size_t>(zbf.max_tc));
        for (int i = 0; i < zbf.max_tc; ++i) {
            zbf.cand_game_id.ptr[i] = -9;
        }
        zero_pool.reset_cohort(0, false);
        if (zbf.overflow_count != kTightB || zbf.actual_tc <= zbf.max_tc) {
            std::fprintf(
                stderr,
                "FAIL: TPU-5 Case B expected %d overflows, got %d\n",
                kTightB,
                zbf.overflow_count
            );
            return 1;
        }
        for (int g = 0; g < kTightB; ++g) {
            if (zbf.cand_offsets.ptr[g] != 0 || zbf.legal_counts.ptr[g] != 0) {
                std::fprintf(stderr, "FAIL: TPU-5 Case B non-zero offset/lc for g=%d\n", g);
                return 1;
            }
        }
        for (int i = 0; i < zbf.max_tc; ++i) {
            if (zbf.cand_game_id.ptr[i] != kTightB || zbf.cand_action_id.ptr[i] != 0U) {
                std::fprintf(stderr, "FAIL: TPU-5 Case B stale slot %d not cleared\n", i);
                return 1;
            }
            for (int b = 0; b < 16; ++b) {
                if (zbf.desc_compact.ptr[static_cast<std::size_t>(i) * 16U + b] != 0) {
                    std::fprintf(stderr, "FAIL: TPU-5 Case B stale desc_compact at slot %d\n", i);
                    return 1;
                }
            }
        }
        std::printf(
            "[TEST 13] TPU-5 compact_descriptors overflow OK | CaseA written=%d/%d overflows=%d "
            "actual_tc=%d | CaseB overflows=%d/%d\n",
            written,
            tbf.max_tc,
            tbf.overflow_count,
            tbf.actual_tc,
            zbf.overflow_count,
            kTightB
        );
    }

    std::printf("ALL MAHCU TPU HOST TESTS PASSED!\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", ex.what());
    return 1;
}
