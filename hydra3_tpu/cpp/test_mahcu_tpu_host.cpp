// Pure-CPU verification test for Hydra3 v7.2 MahCu TPU Host Pool:
//   1. Bit-exact parity (0 mismatches) vs reference encode_actor_tokens_v72 / encode_priv_tokens_v72.
//   2. Independent adjacent-game opening hand check (~3.87 shared tiles, Commit A).
//   3. Cross-kyoku CRN fork wall pairing (identical actions across kyoku boundary => identical next walls, Commit E P0.1).
//   4. Zero overflow under static max_TC = 16 * B + 2-cohort ping-pong throughput check.
//   12. TPU-4 regression: clone_crn_pairs stale termination flag reset + alias/bounds validation.
//   13. TPU-5 regression: compact_descriptors tight max_tc overflow + stale tail zeroing.
//   14. Per-seat draw queues: 100.00% Chi/Pon non-caller draw-sync on forks & 0 main-cohort drift.
//   15. VR-2 20-channel AIVAT: finiteness, zero-mean check, telescoping conservation, exact Ura/Kan.
//   16. VR-2 materialize_imag_deals & rollout capture: 136-tile conservation + bit-exact PrivQ wire.
//   17. TPU-DEF-1 live_wall kyoku-boundary detection + verified ds4_pts 100-pt unit contract.
//   18. B-2a same-turn ippatsu push + Pon-desynchronized river + dealer-order fallback parity.
//   19. B-2b opponent open/closed melds dora, ura-dora, and red-5 parity (fact_a=false & true).
//   20. B-2c strictly public Ryuuiisou guard v72_s3_full_perm_allowed (zero hidden-hand leak).
//   21. TPU-DEF-3 WorkPool::busy_ fail-fast nested & concurrent reentrancy guard.
//   35. Wave-52A fused pack+stage (flat_u32, split-BF16, 3opp, step_encode_and_pack) + C++ TV uniform_into parity.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "ext_eval_pool_tpu.hpp"
#include "mahcu_tpu_belief_search.hpp"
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

int t34_perm_face(int f, const int pi[3]) noexcept {
    return (f >= 0 && f < 27) ? (pi[f / 9] * 9 + (f % 9)) : f;
}

int t34_perm_t37(int t, const int pi[3]) noexcept {
    if (t >= 0 && t < 27) {
        return t34_perm_face(t, pi);
    }
    if (t >= 34 && t < 37) {
        return 34 + pi[t - 34];
    }
    return t;
}

int t34_perm_act(int a, const int pi[3]) noexcept {
    if (a >= 0 && a < 37) {
        return t34_perm_t37(a, pi);
    }
    if (a >= 37 && a < 71) {
        return 37 + t34_perm_face(a - 37, pi);
    }
    if (a >= 87 && a < 124) {
        return 87 + t34_perm_t37(a - 87, pi);
    }
    return a;
}

u16 t34_perm_meld(u16 mw, const int pi[3]) noexcept {
    if (meld_is_empty(mw)) {
        return mw;
    }
    const int act = meld_action(mw);
    const int tgt = meld_target_tile(mw);
    const int src = meld_src(mw);
    return meld_make(t34_perm_act(act, pi), t34_perm_t37(tgt, pi), src);
}

u16 t34_perm_river(u16 rv, const int pi[3]) noexcept {
    if (rv == kEmptyRiver) {
        return rv;
    }
    const int t = static_cast<int>(rv & kRiverTileMask);
    return static_cast<u16>((rv & ~kRiverTileMask) | static_cast<u16>(t34_perm_t37(t, pi)));
}

State t34_perm_state_full(const State& src, const int pi[3]) noexcept {
    State dst = src;
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    for (int a = 0; a < kMaxActions; ++a) {
        if (src.legal_action_mask[a] != 0U) {
            dst.legal_action_mask[t34_perm_act(a, pi)] = src.legal_action_mask[a];
        }
    }
    for (int p = 0; p < kPlayers; ++p) {
        i8 h37[kTileTypesWithRed] = {};
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[t34_perm_t37(t, pi)] = src.players.hand_with_red[p][t];
        }
        set_player_hand(dst.players, p, h37);
        std::memset(dst.players.legal_action_mask[p], 0, kMaxActions);
        for (int a = 0; a < kMaxActions; ++a) {
            if (src.players.legal_action_mask[p][a] != 0U) {
                dst.players.legal_action_mask[p][t34_perm_act(a, pi)] =
                    src.players.legal_action_mask[p][a];
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            dst.players.can_win[p][t34_perm_face(f, pi)] = src.players.can_win[p][f];
            dst.players.pon[p][t34_perm_face(f, pi)] = src.players.pon[p][f];
        }
        for (int m = 0; m < kMaxMelds; ++m) {
            dst.players.melds[p][m] = t34_perm_meld(src.players.melds[p][m], pi);
        }
        for (int s = 0; s < kMaxRiverTiles; ++s) {
            dst.players.river[p][s] = t34_perm_river(src.players.river[p][s], pi);
        }
    }
    const int rstep = std::min<int>(src.round.round_step, kActionHistoryLength);
    for (int hi = 0; hi < rstep; ++hi) {
        if (src.round.action_history[0][hi] >= 0) {
            const int ea = static_cast<int>(src.round.action_history[1][hi]) & 0x7F;
            dst.round.action_history[1][hi] = static_cast<i8>(t34_perm_act(ea, pi));
        }
    }
    for (int ix = 0; ix < kPhysicalTiles; ++ix) {
        const int t = static_cast<int>(src.round.deck[ix]);
        if (t >= 0 && t < kTileTypesWithRed) {
            dst.round.deck[ix] = static_cast<i8>(t34_perm_t37(t, pi));
        }
    }
    if (src.round.last_draw >= 0 && src.round.last_draw < kTileTypesWithRed) {
        dst.round.last_draw = static_cast<i8>(t34_perm_t37(src.round.last_draw, pi));
    }
    if (src.round.target >= 0 && src.round.target < kTileTypesWithRed) {
        dst.round.target = static_cast<i8>(t34_perm_t37(src.round.target, pi));
    }
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        if (src.round.dora_indicators[d] >= 0 && src.round.dora_indicators[d] < kTileTypesWithRed) {
            dst.round.dora_indicators[d] =
                static_cast<i8>(t34_perm_t37(src.round.dora_indicators[d], pi));
        }
        if (src.round.ura_dora_indicators[d] >= 0 &&
            src.round.ura_dora_indicators[d] < kTileTypesWithRed) {
            dst.round.ura_dora_indicators[d] =
                static_cast<i8>(t34_perm_t37(src.round.ura_dora_indicators[d], pi));
        }
    }
    return dst;
}

void t34_set_hand_tiles(State& st, int p, const std::vector<int>& tiles) noexcept {
    i8 h[kTileTypesWithRed] = {};
    for (const int t : tiles) {
        ++h[t];
    }
    set_player_hand(st.players, p, h);
}

int ext_test_pick_det_cand_idx(
    const mahcu::State& st,
    const std::int32_t* cand_actions,
    int lc
) noexcept {
    if (lc <= 1) {
        return 0;
    }
    for (int i = 0; i < lc; ++i) {
        if (cand_actions[i] == mahcu::kActionTsumo || cand_actions[i] == mahcu::kActionRon) {
            return i;
        }
    }
    return (static_cast<int>(st.round.round_step) + (static_cast<int>(st.current_player) & 3)) % lc;
}

bool test_ext_eval_mixed_seat_patterns(const std::string& tables_dir) {
    using hydra3::tpu_ext::ext_eval_quad_seed;
    using hydra3::tpu_ext::ExtCohort;
    using hydra3::tpu_ext::ExtEvalPool;
    using hydra3::tpu_ext::ExtOppKind;
    using hydra3::tpu_ext::MixedGameRecord;

    constexpr int kB = 12;
    ExtEvalPool pool(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        false,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );

    const std::array<std::array<std::uint8_t, 4>, 3> bad_pat_o = {
        {{{1U, 2U, 1U, 1U}}, {{0U, 1U, 2U, 1U}}, {{0U, 1U, 1U, 2U}}}
    };
    const std::array<std::array<std::uint8_t, 4>, 3> bad_pat_ab = {
        {{{0U, 0U, 1U, 1U}}, {{0U, 1U, 2U, 1U}}, {{0U, 1U, 1U, 2U}}}
    };
    const std::array<std::array<std::uint8_t, 4>, 3> bad_pat_hi = {
        {{{0U, 3U, 1U, 1U}}, {{0U, 1U, 2U, 1U}}, {{0U, 1U, 1U, 2U}}}
    };
    const std::array<std::array<std::uint8_t, 4>, 3> pats = {
        {{{0U, 2U, 1U, 1U}}, {{0U, 1U, 2U, 1U}}, {{0U, 1U, 1U, 2U}}}
    };

    if (!expect_throws<std::invalid_argument>(
            [&]() {
                pool.set_mixed_seat_patterns(true, bad_pat_o, kTpuWireVersionV8, true);
            },
            "mixed_seat_patterns rel[0]!=0"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                pool.set_mixed_seat_patterns(true, bad_pat_ab, kTpuWireVersionV8, true);
            },
            "mixed_seat_patterns rel[1]==0"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                pool.set_mixed_seat_patterns(true, bad_pat_hi, kTpuWireVersionV8, true);
            },
            "mixed_seat_patterns rel[1]==3"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                pool.set_mixed_seat_patterns(true, pats, 9, true);
            },
            "mixed_seat_patterns wire_version==9"
        )) {
        return false;
    }

    pool.set_mixed_seat_patterns(true, pats, kTpuWireVersionV8, true);
    if (!pool.mixed_mode() || pool.hero_b_wire_version() != kTpuWireVersionV8 ||
        pool.cohort(0).hero_tok_ext.ptr == nullptr) {
        std::fprintf(stderr, "FAIL[TEST 38]: mixed mode state or hero_tok_ext alloc mismatch\n");
        return false;
    }

    pool.reset_ext_eval(91000ULL, kB, false, true, true, "v72");
    {
        const ExtCohort& coh = pool.cohort(0);
        for (int g = 0; g < kB; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const int q = coh.lane_quad[gu];
            const int s = coh.lane_seat[gu];
            if (q < 0 || q >= 3 || s < 0 || s >= 4) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 38]: invalid quad=%d seat=%d on lane %d\n",
                    q,
                    s,
                    g
                );
                return false;
            }
            const int pat_idx = q % 3;
            for (int rel = 0; rel < 4; ++rel) {
                const auto phys = static_cast<std::size_t>((s + rel) & 3);
                if (coh.lane_seat_policy[gu][phys] !=
                    pats[static_cast<std::size_t>(pat_idx)][static_cast<std::size_t>(rel)]) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 38]: lane %d (q=%d,s=%d) seat_policy mismatch at rel=%d\n",
                        g,
                        q,
                        s,
                        rel
                    );
                    return false;
                }
            }
            const std::uint64_t want_seed = ext_eval_quad_seed(91000ULL, q + 1, true, true);
            if (coh.seeds[gu] != want_seed) {
                std::fprintf(stderr, "FAIL[TEST 38]: lane %d CRN swap seed mismatch\n", g);
                return false;
            }
        }
    }

    const std::vector<int> buckets = {kB};
    pool.prepare_cohort_initial(0, buckets, buckets);
    int seen_pol1 = 0;
    int seen_pol2 = 0;
    int seen_b_ext_nz = 0;
    int a_ext_dirty = 0;
    int route_mm = 0;
    std::vector<std::int32_t> h_idx(kB, 0);
    std::vector<std::int32_t> o_idx(kB, 0);
    int ticks = 0;
    for (; ticks < 8000; ++ticks) {
        const ExtCohort& coh = pool.cohort(0);
        if (coh.cohort_done) {
            break;
        }
        if (coh.hero_slot_policy.size() != static_cast<std::size_t>(coh.n_hero)) {
            ++route_mm;
            break;
        }
        for (int slot = 0; slot < coh.n_hero; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.hero_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            const int cur = static_cast<int>(coh.states[gu].current_player) & 3;
            const std::uint8_t pol = coh.hero_slot_policy[su];
            const std::uint8_t exp_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
            if (pol != exp_pol || (pol != 1U && pol != 2U)) {
                ++route_mm;
            }
            const mahcu::u16* ext_row =
                coh.hero_tok_ext.ptr + su * static_cast<std::size_t>(kTpuTokExtFloatsV73);
            bool any_nz = false;
            for (int k = 0; k < kTpuTokExtFloatsV73; ++k) {
                if (ext_row[k] != 0U) {
                    any_nz = true;
                    break;
                }
            }
            if (pol == 1U) {
                ++seen_pol1;
                if (any_nz) {
                    ++a_ext_dirty;
                }
            } else {
                ++seen_pol2;
                if (any_nz) {
                    ++seen_b_ext_nz;
                }
            }
            const int lc = coh.hero_legal_counts.ptr[su];
            h_idx[su] = ext_test_pick_det_cand_idx(
                coh.states[gu],
                coh.hero_cand_actions.data() + su * 32U,
                lc
            );
        }
        for (int slot = 0; slot < coh.n_opp; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.opp_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            const int cur = static_cast<int>(coh.states[gu].current_player) & 3;
            if (coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)] != 0U ||
                cur != coh.lane_seat[gu]) {
                ++route_mm;
            }
            const int lc = coh.opp_v72_legal_counts.ptr[su];
            o_idx[su] = ext_test_pick_det_cand_idx(
                coh.states[gu],
                coh.opp_v72_cand_actions.data() + su * 32U,
                lc
            );
        }
        pool.step_and_prepare_indexed(
            0,
            ExtOppKind::kV72,
            h_idx.data(),
            coh.n_hero,
            o_idx.data(),
            coh.n_opp,
            buckets,
            buckets
        );
    }

    const std::vector<MixedGameRecord> recs = pool.get_mixed_game_records();
    int rec_mm = 0;
    unsigned int seen_qs_mask = 0U;
    for (const MixedGameRecord& r : recs) {
        if (r.quad < 0 || r.quad >= 3 || r.seat_o >= 4U) {
            ++rec_mm;
            continue;
        }
        seen_qs_mask |= (1U << static_cast<unsigned int>(r.quad * 4 + static_cast<int>(r.seat_o)));
        const int pat_idx = r.quad % 3;
        for (int rel = 0; rel < 4; ++rel) {
            const auto phys = static_cast<std::size_t>((static_cast<int>(r.seat_o) + rel) & 3);
            if (r.seat_policy[phys] !=
                pats[static_cast<std::size_t>(pat_idx)][static_cast<std::size_t>(rel)]) {
                ++rec_mm;
            }
        }
        unsigned int rmask = 0U;
        std::int32_t score_sum = 0;
        for (int p = 0; p < 4; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            if (r.rank4[pu] >= 4U) {
                ++rec_mm;
            } else {
                rmask |= (1U << static_cast<unsigned int>(r.rank4[pu]));
            }
            score_sum += r.score4[pu];
        }
        if (rmask != 0xFU) {
            ++rec_mm;
        }
        for (int p = 0; p < 4; ++p) {
            for (int q = 0; q < 4; ++q) {
                if (r.score4[static_cast<std::size_t>(p)] > r.score4[static_cast<std::size_t>(q)] &&
                    r.rank4[static_cast<std::size_t>(p)] >= r.rank4[static_cast<std::size_t>(q)]) {
                    ++rec_mm;
                }
            }
        }
        if (score_sum > 100000 || score_sum < 60000 || (score_sum % 1000) != 0) {
            ++rec_mm;
        }
        for (float v : r.cv_o) {
            if (!std::isfinite(v)) {
                ++rec_mm;
            }
        }
    }

    // Verify Mortal Phase-1/Phase-2 split path carries `p1_pre_hero_policy` -> `hero_slot_policy`.
    int mortal_split_mm = 0;
    {
        constexpr int kBM = 4;
        ExtEvalPool mpool(
            tables_dir,
            kBM,
            1,
            2,
            "mortal0308",
            false,
            false,
            mahcu::kWireVersionV72,
            mahcu::kWireVersionV72
        );
        mpool.set_mixed_seat_patterns(true, pats, kTpuWireVersionV8, true);
        mpool.reset_ext_eval(91000ULL, kBM, false, true, false, "mortal0308");
        const std::vector<int> mb = {kBM};
        mpool.prepare_cohort_initial(0, mb, mb);
        std::vector<std::int32_t> mh(kBM, 0);
        std::vector<std::int32_t> mp1(kBM, 0);
        std::vector<std::int32_t> mp2(kBM, 0);
        for (int t = 0; t < 12; ++t) {
            const ExtCohort& mc = mpool.cohort(0);
            if (mc.cohort_done) {
                break;
            }
            if (mc.hero_slot_policy.size() != static_cast<std::size_t>(mc.n_hero)) {
                ++mortal_split_mm;
                break;
            }
            for (int slot = 0; slot < mc.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = mc.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const int cur = static_cast<int>(mc.states[gu].current_player) & 3;
                if (mc.hero_slot_policy[su] !=
                    mc.lane_seat_policy[gu][static_cast<std::size_t>(cur)]) {
                    ++mortal_split_mm;
                }
                mh[su] = 0;
            }
            for (int slot = 0; slot < mc.n_opp; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const std::uint8_t* m46 = mc.mortal_mask46.ptr +
                    su * static_cast<std::size_t>(hydra3::tpu_ext::kMortalActSpace);
                std::int32_t act = 45;
                for (int k = 0; k < hydra3::tpu_ext::kMortalActSpace; ++k) {
                    if (m46[k] != 0U) {
                        act = k;
                        break;
                    }
                }
                mp1[su] = act;
            }
            const int n_p2 = mpool.find_mortal_pass2_lanes(0, mp1.data(), nullptr, mc.n_opp);
            if (n_p2 > 0) {
                (void)mpool.encode_mortal_pass2_batch(0, mb);
                for (int i = 0; i < n_p2; ++i) {
                    mp2[static_cast<std::size_t>(i)] = 0;
                }
            }
            mpool.step_mortal_phase1_nonp2(0, mh.data(), mc.n_hero, mp1.data(), nullptr, mc.n_opp);
            mpool.step_mortal_phase2_finish(0, mp2.data(), nullptr, n_p2, mb, mb);
        }
    }

    std::printf(
        "[TEST 38] ExtEvalPool mixed_seat_patterns (wire6 A + wire8 B) OK: "
        "recs=%zu/12 ticks=%d pol1=%d pol2=%d b_ext_nz=%d a_ext_dirty=%d "
        "route_mm=%d rec_mm=%d mortal_split_mm=%d\n",
        recs.size(),
        ticks,
        seen_pol1,
        seen_pol2,
        seen_b_ext_nz,
        a_ext_dirty,
        route_mm,
        rec_mm,
        mortal_split_mm
    );
    if (!pool.cohort(0).cohort_done || recs.size() != static_cast<std::size_t>(kB) ||
        seen_qs_mask != 0xFFFU || seen_pol1 == 0 || seen_pol2 == 0 || seen_b_ext_nz == 0 ||
        a_ext_dirty != 0 || route_mm != 0 || rec_mm != 0 || mortal_split_mm != 0) {
        std::fprintf(stderr, "FAIL[TEST 38]: mixed_seat_patterns verification failed!\n");
        return false;
    }
    return true;
}

bool test_ext_eval_hanchan_snap_exact_resume(const std::string& tables_dir) {
    using hydra3::tpu_ext::ExtCohort;
    using hydra3::tpu_ext::ExtCohortTerminalResults;
    using hydra3::tpu_ext::ExtEvalPool;
    using hydra3::tpu_ext::ExtOppKind;

    constexpr int kB = 8;
    constexpr int kSnapTick = 15;
    ExtEvalPool pool(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        false,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );
    pool.reset_ext_eval(77777ULL, kB, true, true, false, "v72");
    const std::vector<int> buckets = {kB};
    pool.prepare_cohort_initial(0, buckets, buckets);

    std::array<std::int32_t, kB> lanes8 = {0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::int32_t, kB> snap_ids8 = {0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::int32_t, kB> snap_quad{};
    std::array<std::int32_t, kB> snap_dir{};
    std::array<std::int32_t, kB> snap_seat{};
    std::array<std::int32_t, kB> tick15_forced_act{};
    tick15_forced_act.fill(-1);
    bool snapped = false;

    auto run_to_done = [&](bool capture_at_snap_tick) -> int {
        std::vector<std::int32_t> h_idx(kB, 0);
        std::vector<std::int32_t> o_idx(kB, 0);
        int t = 0;
        for (; t < 8000; ++t) {
            const ExtCohort& coh = pool.cohort(0);
            if (coh.cohort_done) {
                break;
            }
            const bool do_snap = capture_at_snap_tick && (t == kSnapTick);
            if (do_snap) {
                for (int g = 0; g < kB; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    snap_quad[gu] = coh.lane_quad[gu];
                    snap_dir[gu] = coh.lane_dir[gu];
                    snap_seat[gu] = coh.lane_seat[gu];
                    tick15_forced_act[gu] = coh.lane_action[gu];
                }
                pool.save_hanchan_snaps(0, lanes8.data(), snap_ids8.data(), kB);
                snapped = true;
            }
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const int lc = coh.hero_legal_counts.ptr[su];
                const int ci = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.hero_cand_actions.data() + su * 32U,
                    lc
                );
                h_idx[su] = ci;
                if (do_snap && lc > 0) {
                    tick15_forced_act[gu] =
                        coh.hero_cand_actions[su * 32U + static_cast<std::size_t>(ci)];
                }
            }
            for (int slot = 0; slot < coh.n_opp; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.opp_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const int lc = coh.opp_v72_legal_counts.ptr[su];
                const int ci = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.opp_v72_cand_actions.data() + su * 32U,
                    lc
                );
                o_idx[su] = ci;
                if (do_snap && lc > 0) {
                    tick15_forced_act[gu] =
                        coh.opp_v72_cand_actions[su * 32U + static_cast<std::size_t>(ci)];
                }
            }
            pool.step_and_prepare_indexed(
                0,
                ExtOppKind::kV72,
                h_idx.data(),
                coh.n_hero,
                o_idx.data(),
                coh.n_opp,
                buckets,
                buckets
            );
        }
        return t;
    };

    const int base_ticks = run_to_done(true);
    if (!snapped || !pool.cohort(0).cohort_done) {
        std::fprintf(
            stderr,
            "FAIL[TEST 39]: baseline did not finish cleanly (snapped=%d ticks=%d)\n",
            static_cast<int>(snapped),
            base_ticks
        );
        return false;
    }
    const ExtCohortTerminalResults base_res = pool.get_cohort_terminal_results(0);
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (base_res.terminated[gu] != 1U || base_res.lane_step_count[gu] <= kSnapTick) {
            std::fprintf(
                stderr,
                "FAIL[TEST 39]: baseline lane %d invalid terminal state (term=%u steps=%d)\n",
                g,
                static_cast<unsigned int>(base_res.terminated[gu]),
                base_res.lane_step_count[gu]
            );
            return false;
        }
    }

    // Resume A: exact restore of all 8 snapshots without forced first action.
    pool.load_hanchan_snaps(0, snap_ids8.data(), kB, nullptr, 0, kB, kB);
    if (!pool.disable_refill()) {
        std::fprintf(
            stderr,
            "FAIL[TEST 39]: disable_refill not enabled after load_hanchan_snaps\n"
        );
        return false;
    }
    const int res_a_ticks = run_to_done(false);
    const ExtCohortTerminalResults res_a = pool.get_cohort_terminal_results(0);
    int exact_a = 0;
    int meta_mm = 0;
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        bool match = (res_a.terminated[gu] == 1U && res_a.lane_step_count[gu] > 0);
        for (int p = 0; p < 4; ++p) {
            const auto idx = gu * 4U + static_cast<std::size_t>(p);
            if (res_a.rank4[idx] != base_res.rank4[idx] ||
                res_a.score4[idx] != base_res.score4[idx]) {
                match = false;
            }
        }
        if (match) {
            ++exact_a;
        }
        if (res_a.lane_quad[gu] != snap_quad[gu] || res_a.lane_dir[gu] != snap_dir[gu] ||
            res_a.lane_seat[gu] != snap_seat[gu]) {
            ++meta_mm;
        }
    }

    // Resume B: exact restore with `force_first_actions` matching tick-15 baseline actions.
    pool.load_hanchan_snaps(0, snap_ids8.data(), kB, tick15_forced_act.data(), kB, kB, kB);
    const int res_b_ticks = run_to_done(false);
    const ExtCohortTerminalResults res_b = pool.get_cohort_terminal_results(0);
    int exact_b = 0;
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        bool match = (res_b.terminated[gu] == 1U && res_b.lane_step_count[gu] > 0);
        for (int p = 0; p < 4; ++p) {
            const auto idx = gu * 4U + static_cast<std::size_t>(p);
            if (res_b.rank4[idx] != base_res.rank4[idx] ||
                res_b.score4[idx] != base_res.score4[idx]) {
                match = false;
            }
        }
        if (match) {
            ++exact_b;
        }
    }

    // Resume C: partial batch (count = 4 < B = 8) ensures inactive tail lanes [4..7] stay idle.
    pool.load_hanchan_snaps(0, snap_ids8.data(), 4, nullptr, 0, 4, 4);
    (void)run_to_done(false);
    const ExtCohortTerminalResults res_c = pool.get_cohort_terminal_results(0);
    int exact_c = 0;
    int tail_mm = 0;
    for (int g = 0; g < 4; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        bool match = (res_c.terminated[gu] == 1U && res_c.lane_step_count[gu] > 0);
        for (int p = 0; p < 4; ++p) {
            const auto idx = gu * 4U + static_cast<std::size_t>(p);
            if (res_c.rank4[idx] != base_res.rank4[idx] ||
                res_c.score4[idx] != base_res.score4[idx]) {
                match = false;
            }
        }
        if (match) {
            ++exact_c;
        }
    }
    for (int g = 4; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (res_c.terminated[gu] != 1U || res_c.lane_quad[gu] != -1 ||
            res_c.lane_step_count[gu] != 0) {
            ++tail_mm;
        }
    }

    pool.clear_hanchan_snaps();
    const bool clear_throws = expect_throws<std::out_of_range>(
        [&]() {
            pool.load_hanchan_snaps(0, snap_ids8.data(), 1, nullptr, 0, kB, kB);
        },
        "load_hanchan_snaps after clear_hanchan_snaps"
    );

    // Verify `epsilon_force_max_bucket` forces early-kyoku low-event Epsilon-760 cohorts
    // (c0 > 0, c1 == 0, c2 == 0) onto Bucket 2 with zero straggler split.
    const bool eps_fmb_default = pool.epsilon_force_max_bucket();
    pool.reset_ext_eval(77777ULL, kB, true, true, false, "epsilon760", -1, 1);
    pool.prepare_cohort_initial(0, buckets, buckets);
    const int eps_n_opp_dyn = pool.cohort(0).n_opp;
    const int eps_b_dyn = pool.cohort(0).eps_active_bucket;
    pool.set_epsilon_force_max_bucket(true);
    pool.reset_ext_eval(77777ULL, kB, true, true, false, "epsilon760", -1, 1);
    pool.prepare_cohort_initial(0, buckets, buckets);
    const ExtCohort& eps_coh = pool.cohort(0);
    const bool eps_fmb_ok = !eps_fmb_default && pool.epsilon_force_max_bucket() &&
        eps_n_opp_dyn > 0 && eps_b_dyn == 0 && eps_coh.n_opp > 0 &&
        eps_coh.eps_active_bucket == 2 && eps_coh.n_opp_strag == 0 &&
        eps_coh.eps_strag_bucket == -1 && eps_coh.n_opp_main == eps_coh.n_opp;

    std::printf(
        "[TEST 39] ExtEvalPool hanchan_snap_exact_resume OK: "
        "exact_resume=%d/8 exact_forced=%d/8 partial4=%d/4 tail_mm=%d meta_mm=%d "
        "ticks=(base=%d,resA=%d,resB=%d) eps_fmb=(dyn=%d,forced=%d,n_opp=%d,strag=%d,sb=%d)\n",
        exact_a,
        exact_b,
        exact_c,
        tail_mm,
        meta_mm,
        base_ticks,
        res_a_ticks,
        res_b_ticks,
        eps_b_dyn,
        eps_coh.eps_active_bucket,
        eps_coh.n_opp,
        eps_coh.n_opp_strag,
        eps_coh.eps_strag_bucket
    );
    if (exact_a != kB || exact_b != kB || exact_c != 4 || tail_mm != 0 || meta_mm != 0 ||
        pool.hanchan_snap_count() != 0 || !clear_throws || !eps_fmb_ok) {
        std::fprintf(stderr, "FAIL[TEST 39]: hanchan_snap_exact_resume check failed!\n");
        return false;
    }
    return true;
}

bool test_search_slot_leaf_util4_invariants(const std::string& tables_dir) {
    constexpr int kCap = 128;
    constexpr int kG = 4;
    constexpr int kM = 2;
    constexpr int kK = 4;
    constexpr int kTotal = kG * kM * kK;
    constexpr int kEffBucket = 64;

    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x136C4C454146ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.18F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat.data(), flat.size());

    BeliefSearchPool sp(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    sp.set_vgrp(vgrp);
    const Tables& tables = sp.tables();
    const RuleConfig rules = sp.rules();

    const auto& bk_init = sp.slot_bank(0);
    if (bk_init.leaf_util4.count != static_cast<std::size_t>(kCap) * 4U) {
        std::fprintf(
            stderr,
            "FAIL[TEST 40]: leaf_util4.count=%zu expected=%zu\n",
            bk_init.leaf_util4.count,
            static_cast<std::size_t>(kCap) * 4U
        );
        return false;
    }
    for (std::size_t i = 0U; i < bk_init.leaf_util4.count; ++i) {
        if (bk_init.leaf_util4.ptr[i] != 0.0F) {
            std::fprintf(stderr, "FAIL[TEST 40]: non-zero initial leaf_util4[%zu]\n", i);
            return false;
        }
    }

    // Collect 4 distinct real root states with distinct hero seats {0, 1, 2, 3} and asymmetric scores
    // so every hero-relative seat rotation (hero + rel) & 3 produces distinct utilities.
    MahCuTpuPool seed_pool(tables_dir, 32, 1, 2, 0x136C0001ULL, 0, 16);
    seed_pool.reset_cohort(0, true);
    std::array<State, kG> roots{};
    std::array<bool, kG> have_seat{false, false, false, false};
    std::vector<i32> step_acts(32, 0);
    for (int tick = 0; tick < 64 && !(have_seat[0] && have_seat[1] && have_seat[2] && have_seat[3]);
         ++tick) {
        const CohortBuffers& cb = seed_pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const State& st = seed_pool.state(0, g);
            const int seat = st.current_player & 3;
            const int lc = cb.legal_counts.ptr[g];
            if (!have_seat[static_cast<std::size_t>(seat)] && !st.terminated && !st.truncated &&
                lc >= kM) {
                State copy = st;
                copy.round.score[0] = 350;
                copy.round.score[1] = 270;
                copy.round.score[2] = 220;
                copy.round.score[3] = 160;
                roots[static_cast<std::size_t>(seat)] = copy;
                have_seat[static_cast<std::size_t>(seat)] = true;
            }
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? cb.cand_action_id_bk.ptr[g * 32 + (tick % lc)] : 0;
        }
        (void)seed_pool.step_and_encode(0, step_acts.data(), true, true, true);
    }
    if (!(have_seat[0] && have_seat[1] && have_seat[2] && have_seat[3])) {
        std::fprintf(stderr, "FAIL[TEST 40]: failed to gather all 4 hero-seat roots\n");
        return false;
    }

    std::vector<u8> worlds(static_cast<std::size_t>(kG * kK) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(kG * kK), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(kG * kM), -1);
    for (int g = 0; g < kG; ++g) {
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            kK,
            0x136C1000ULL + static_cast<u64>(g),
            1.35F,
            0,
            rules
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * kK) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(kK) * 148U
        );
        int found = 0;
        for (int a = 0; a < kMaxActions && found < kM; ++a) {
            if (roots[static_cast<std::size_t>(g)].legal_action_mask[a] != 0U) {
                cand_acts[static_cast<std::size_t>(g * kM + found)] = a;
                ++found;
            }
        }
        if (found < kM) {
            std::fprintf(stderr, "FAIL[TEST 40]: root %d had < %d legal actions\n", g, kM);
            return false;
        }
    }
    // Mark one (g, k) world invalid to verify invalid-lane zeroing alongside active/padded/tail.
    wvalid[1U * static_cast<std::size_t>(kK) + 2U] = 0U;

    const float arena_centered[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    const float arena_raw[4] = {1.0F, 0.6F, 0.0F, -1.2F};
    const std::array<const float*, 3> payoffs = {
        kDefaultPayoffPl120,
        arena_centered,
        arena_raw,
    };

    auto check_slot_leaf_util4 =
        [&](const SearchSlotBank& bk, int n_lanes, const float pf[4], const char* tag) -> bool {
        const float pf_sum = pf[0] + pf[1] + pf[2] + pf[3];
        for (int lane = 0; lane < bk.capacity; ++lane) {
            const auto lu = static_cast<std::size_t>(lane);
            const float u0 = bk.leaf_util.ptr[lu];
            const float* u4 = bk.leaf_util4.ptr + lu * 4U;
            if (std::memcmp(&u4[0], &u0, sizeof(float)) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 40 %s]: lane=%d leaf_util4[0]=%.8f != leaf_util=%.8f\n",
                    tag,
                    lane,
                    static_cast<double>(u4[0]),
                    static_cast<double>(u0)
                );
                return false;
            }
            if (lane >= n_lanes || (bk.active.ptr[lu] == 0U && bk.latched.ptr[lu] == 0U)) {
                for (int rel = 0; rel < 4; ++rel) {
                    if (u4[rel] != 0.0F) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 40 %s]: inactive lane=%d rel=%d stale leaf_util4=%.8f\n",
                            tag,
                            lane,
                            rel,
                            static_cast<double>(u4[rel])
                        );
                        return false;
                    }
                }
                continue;
            }
            float sum4 = 0.0F;
            for (int rel = 0; rel < 4; ++rel) {
                if (!std::isfinite(u4[rel])) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 40 %s]: lane=%d rel=%d non-finite leaf_util4\n",
                        tag,
                        lane,
                        rel
                    );
                    return false;
                }
                sum4 += u4[rel];
            }
            if (std::fabs(sum4 - pf_sum) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 40 %s]: lane=%d sum4=%.7f != pf_sum=%.7f\n",
                    tag,
                    lane,
                    static_cast<double>(sum4),
                    static_cast<double>(pf_sum)
                );
                return false;
            }
            if (bk.active.ptr[lu] != 0U) {
                const int hero = bk.root_seat.ptr[lu] & 3;
                const State& s = bk.states[lu];
                const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                    rules,
                    static_cast<int>(s.round.round_limit),
                    kTargetScore * 100
                );
                const GrpEvalResult ref = vgrp.eval_state(s, pf, lane_cr);
                for (int rel = 0; rel < 4; ++rel) {
                    const float exp_u = ref.util[(hero + rel) & 3];
                    if (std::memcmp(&u4[rel], &exp_u, sizeof(float)) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 40 %s]: open lane=%d hero=%d rel=%d got=%.7f exp=%.7f\n",
                            tag,
                            lane,
                            hero,
                            rel,
                            static_cast<double>(u4[rel]),
                            static_cast<double>(exp_u)
                        );
                        return false;
                    }
                }
            }
        }
        return true;
    };

    // Part A: load_stage2_wave + eval_open_leaves_vgrp + step_wave kyoku-end latch across all 3
    // payoff vectors (Pl120 zero-sum, Arena centered zero-sum, Arena raw constant-sum=0.4).
    int latched_total = 0;
    int open_total = 0;
    for (std::size_t pi = 0U; pi < payoffs.size(); ++pi) {
        const float* pf = payoffs[pi];
        Stage2WaveInput in{};
        in.root_states = roots.data();
        in.G = kG;
        in.m = kM;
        in.K = kK;
        in.worlds_g_k_4x37 = worlds.data();
        in.cand_actions_g_m = cand_acts.data();
        in.world_valid_g_k = wvalid.data();
        in.wave_seed = 0x136C2000ULL + static_cast<u64>(pi);
        in.payoff = pf;

        int n_act = sp.load_stage2_wave(0, in, kEffBucket);
        const auto& bk = sp.slot_bank(0);
        const int n_eval0 = sp.eval_open_leaves_vgrp(0, pf);
        if (n_eval0 != n_act || n_act <= 0) {
            std::fprintf(stderr, "FAIL[TEST 40]: unexpected n_eval0=%d n_act=%d\n", n_eval0, n_act);
            return false;
        }
        if (!check_slot_leaf_util4(bk, kTotal, pf, "open_wave")) {
            return false;
        }
        std::vector<i32> roll_acts(static_cast<std::size_t>(kTotal), 0);
        int latched_here = 0;
        for (int ply = 0; ply < 96 && n_act > 0; ++ply) {
            for (int lane = 0; lane < kTotal; ++lane) {
                const int lc = bk.legal_counts.ptr[lane];
                roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
            }
            n_act = sp.step_wave(0, roll_acts.data(), true, pf);
            latched_here = 0;
            for (int lane = 0; lane < kTotal; ++lane) {
                latched_here += (bk.latched.ptr[lane] != 0U) ? 1 : 0;
            }
            if (latched_here > 0 && n_act > 0) {
                break;
            }
        }
        (void)sp.eval_open_leaves_vgrp(0, pf);
        if (latched_here <= 0 || !check_slot_leaf_util4(bk, kTotal, pf, "latched_wave")) {
            std::fprintf(
                stderr,
                "FAIL[TEST 40]: latched wave check failed (lat=%d)\n",
                latched_here
            );
            return false;
        }
        latched_total += latched_here;
        open_total += n_act;
    }

    // Part B: Exact South-4 terminal verification (hero=3, distinct scores => exact rank payoffs
    // for all 4 hero-relative seats) AND load_stage2_wave_ragged + compact_mode step_wave_and_pack.
    {
        State s4_root = roots[3];
        s4_root.round.round = 7;
        s4_root.round.round_limit = 7;
        s4_root.round.score[0] = 380;
        s4_root.round.score[1] = 270;
        s4_root.round.score[2] = 210;
        s4_root.round.score[3] = 140;
        const auto sw4 = sample_conserved_worlds_b1_b2(
            tables,
            s4_root,
            nullptr,
            nullptr,
            kK,
            0x136C3000ULL,
            1.35F,
            0,
            rules
        );
        int s4_act = -1;
        for (int a = 0; a < kMaxActions; ++a) {
            if (s4_root.legal_action_mask[a] != 0U) {
                s4_act = a;
                break;
            }
        }
        const i32 pair_root[2] = {0, 0};
        const i32 pair_act[2] = {s4_act, s4_act};
        const u8 v_all[kK] = {1U, 1U, 1U, 1U};
        Stage2WaveRaggedInput rin{};
        rin.root_states = &s4_root;
        rin.G = 1;
        rin.K = kK;
        rin.n_pairs = 2;
        rin.worlds_g_k_4x37 = sw4.worlds_4x37.data();
        rin.pair_root_idx = pair_root;
        rin.pair_cand_actions = pair_act;
        rin.world_valid_g_k = v_all;
        rin.wave_seed = 0x136C3001ULL;
        rin.payoff = arena_centered;

        // Reload slot 0 (which held 32 populated lanes above) with only 8 lanes & bucket 16:
        // proves load_stage2_wave_ragged zeroes stale tail lanes [8..128) cleanly!
        int n_act = sp.load_stage2_wave_ragged(0, rin, 16);
        const auto& bk = sp.slot_bank(0);
        const int buckets[3] = {4, 8, 16};
        std::vector<i32> c_acts(16, 0);
        for (int ply = 0; ply < 256 && n_act > 0; ++ply) {
            const int nc = bk.n_compacted;
            for (int i = 0; i < nc; ++i) {
                c_acts[static_cast<std::size_t>(i)] = 0;
            }
            const StepAndPackResult sr = sp.step_wave_and_pack_pub(
                0,
                c_acts.data(),
                nc,
                true,
                buckets,
                3,
                arena_centered,
                true
            );
            n_act = sr.n_active;
        }
        if (n_act > 0) {
            (void)sp.eval_open_leaves_vgrp(0, arena_centered);
        }
        int term_cnt = 0;
        for (int lane = 0; lane < 8; ++lane) {
            const auto lu = static_cast<std::size_t>(lane);
            if (bk.latched_term.ptr[lu] != 0U) {
                ++term_cnt;
                const State& st = bk.states[lu];
                const int hero = bk.root_seat.ptr[lu] & 3;
                u8 iw[4];
                for (int p = 0; p < 4; ++p) {
                    iw[p] = static_cast<u8>(st.round.init_wind[p] & 3);
                }
                const u32 iwp = agari_pack_init_wind(iw);
                const i32 sc[4] = {
                    st.round.score[0] * 100,
                    st.round.score[1] * 100,
                    st.round.score[2] * 100,
                    st.round.score[3] * 100,
                };
                for (int rel = 0; rel < 4; ++rel) {
                    const int rk =
                        agari_compute_rank(sc[0], sc[1], sc[2], sc[3], iwp, (hero + rel) & 3);
                    const float exp_u = arena_centered[rk];
                    const float got_u = bk.leaf_util4.ptr[lu * 4U + static_cast<std::size_t>(rel)];
                    if (std::memcmp(&got_u, &exp_u, sizeof(float)) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 40 term]: lane=%d rel=%d got=%.7f exp=%.7f\n",
                            lane,
                            rel,
                            static_cast<double>(got_u),
                            static_cast<double>(exp_u)
                        );
                        return false;
                    }
                }
            }
        }
        if (term_cnt <= 0 || !check_slot_leaf_util4(bk, 8, arena_centered, "s4_ragged_term")) {
            std::fprintf(
                stderr,
                "FAIL[TEST 40]: South-4 terminal/ragged check failed (term=%d)\n",
                term_cnt
            );
            return false;
        }
    }

    // Part C: Analytical Riichi ura-dora Rao-Blackwellization path (`try_eval_riichi_ura_rb`)
    // with non-zero Hero seat (hero = 2): verify all 4 hero-relative seats match brute-force
    // unseen-deck expectation to <= 1e-5, bit-exact leaf_util4[0] == leaf_util, and sum == 0.0.
    {
        constexpr int kRbHero = 2;
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, 0x136C4000ULL, 1U, wslot);
        State rb_root{};
        reset_with_dealer(tables, rb_root, kRbHero, wslot.round, ecfg_lin);
        rb_root.current_player = kRbHero;
        rb_root.round.dealer = 1;
        const i32 rb_sc[4] = {310, 260, 240, 190};
        for (int p = 0; p < kPlayers; ++p) {
            rb_root.round.seat_wind[p] = static_cast<i8>((p - 1 + kPlayers) % kPlayers);
            rb_root.round.score[p] = rb_sc[p];
        }
        rb_root.round.round = 2;
        rb_root.round.round_limit = 7;
        rb_root.round.honba = 1;
        rb_root.round.kyotaku = 1;
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            rb_root.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            rb_root.players.discard_counts[p] = 1;
        }
        rb_root.round.next_deck_ix = kFirstDrawIndex - 5;
        rb_root.round.dora_indicators[0] = 27;
        rb_root.round.deck[kFirstDoraIndicatorIndex] = 27;
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16, 16};
        for (int t : tiles14) {
            ++h37[t];
        }
        set_player_hand(rb_root.players, kRbHero, h37);
        rb_root.round.last_draw = 16;
        rb_root.players.riichi[kRbHero] = true;
        rb_root.players.is_hand_concealed[kRbHero] = true;
        clear_mask(rb_root.legal_action_mask);
        clear_mask(rb_root.players.legal_action_mask[kRbHero]);
        rb_root.legal_action_mask[kActionTsumo] = 1U;
        rb_root.players.legal_action_mask[kRbHero][kActionTsumo] = 1U;

        const auto sw_rb = sample_conserved_worlds_b1_b2(
            tables,
            rb_root,
            nullptr,
            nullptr,
            1,
            0x136C4001ULL,
            1.35F,
            0,
            rules
        );
        constexpr u64 kRbWaveSeed = 0x136C4002ULL;
        const u64 wseed = splitmix64(kRbWaveSeed ^ splitmix64(0x574F524C44ULL));
        const u64 cseed = splitmix64(kRbWaveSeed ^ splitmix64(0xC0271E5EEDULL));
        State s_inj = rb_root;
        if (!inject_world_into_state_cpu(
                tables,
                rules,
                s_inj,
                kRbHero,
                sw_rb.worlds_4x37.data(),
                wseed,
                true
            )) {
            std::fprintf(stderr, "FAIL[TEST 40 rb]: inject_world_into_state_cpu failed\n");
            return false;
        }
        EngineConfig ecfg_ref{};
        ecfg_ref.rules = rules;
        ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;
        ecfg_ref.auto_round_end = true;
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules, 7, kTargetScore * 100);
        double bf_u4[4] = {};
        int n_unseen = 0;
        for (int ix = 0; ix <= kFirstDrawIndex; ++ix) {
            const bool drn =
                ix >= kDeadWallTiles && static_cast<u8>(s_inj.round.deck[ix]) == kDrawnDeckSentinel;
            if (drn || !deck_slot_is_unseen(ix, kFirstDrawIndex, 0, 0, rules.enable_kan_dora)) {
                continue;
            }
            const i8 u_tile = s_inj.round.deck[ix];
            State s_bf = s_inj;
            s_bf.round.ura_dora_indicators[0] = u_tile;
            s_bf.round.deck[kFirstDoraIndicatorIndex - 1] = u_tile;
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            i8 drows[2][kTileTypes] = {};
            dora_indicators_for_state(s_bf, ind, ura);
            dora_rows(rules, ind, ura, drows);
            i8 dora[kTileTypes];
            select_dora(drows, true, dora);
            i8 h_pre[kTileTypesWithRed];
            std::memcpy(h_pre, s_bf.players.hand_with_red[kRbHero], kTileTypesWithRed);
            --h_pre[16];
            const YakuValue yv =
                belief_detail::eval_seat_yaku(tables, rules, s_bf, kRbHero, h_pre, 16, false, dora);
            s_bf.players.has_yaku[kRbHero][kWinCurrentTile] = yv.has_yaku;
            s_bf.players.fan[kRbHero][kWinCurrentTile] = yv.fan;
            s_bf.players.fu[kRbHero][kWinCurrentTile] = yv.fu;
            u32 deal = 1U;
            step_with_seed(tables, s_bf, kActionTsumo, cseed, deal, ecfg_ref);
            const GrpEvalResult ev = vgrp.eval_state(s_bf, kDefaultPayoffPl120, lane_cr);
            for (int rel = 0; rel < 4; ++rel) {
                bf_u4[rel] += static_cast<double>(ev.util[(kRbHero + rel) & 3]);
            }
            ++n_unseen;
        }
        const u8 v1[1] = {1U};
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput rbin{};
        rbin.root_states = &rb_root;
        rbin.G = 1;
        rbin.m = 1;
        rbin.K = 1;
        rbin.worlds_g_k_4x37 = sw_rb.worlds_4x37.data();
        rbin.cand_actions_g_m = cand_tsumo;
        rbin.world_valid_g_k = v1;
        rbin.wave_seed = kRbWaveSeed;
        rbin.payoff = kDefaultPayoffPl120;
        const int n_rb = sp.load_stage2_wave(1, rbin, 1);
        const auto& bk1 = sp.slot_bank(1);
        if (n_rb != 0 || bk1.latched.ptr[0] != 1U ||
            !check_slot_leaf_util4(bk1, 1, kDefaultPayoffPl120, "rb_ura_hero2")) {
            std::fprintf(stderr, "FAIL[TEST 40 rb]: Riichi ura-RB latch/util4 check failed\n");
            return false;
        }
        for (int rel = 0; rel < 4; ++rel) {
            const float exp_u = static_cast<float>(bf_u4[rel] / static_cast<double>(n_unseen));
            const float got_u = bk1.leaf_util4.ptr[rel];
            if (std::fabs(got_u - exp_u) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 40 rb]: hero=2 rel=%d got=%.7f bf=%.7f\n",
                    rel,
                    static_cast<double>(got_u),
                    static_cast<double>(exp_u)
                );
                return false;
            }
        }
    }

    std::printf(
        "[TEST 40] SearchSlotBank leaf_util4 hero-relative bit-exact & constant-sum invariants OK "
        "(latched=%d open=%d, open+latch+s4-term+compact+rb-ura-hero2)\n",
        latched_total,
        open_total
    );
    return true;
}

bool test_step_defaults_and_scaled_threads_parity(const std::string& tables_dir) {
    static_assert(BeliefSearchPool::kStepSerialMaxWork == 48);
    constexpr int kCap = 128;
    constexpr int kMtThreads = 16;

    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x141C574550ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.18F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat.data(), flat.size());

    BeliefSearchPool sp_ref(tables_dir, kCap, 1, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    BeliefSearchPool
        sp_mt(tables_dir, kCap, kMtThreads, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    sp_ref.set_vgrp(vgrp);
    sp_mt.set_vgrp(vgrp);

    // Verify kStepSerialMaxWork=48 and worker-capping chunk sizes on 16-thread pool.
    if (sp_mt.step_chunk_for_work(1) != 1 || sp_mt.step_chunk_for_work(24) != 24 ||
        sp_mt.step_chunk_for_work(48) != 48 || sp_mt.step_chunk_for_work(49) != 13 ||
        sp_mt.step_chunk_for_work(128) != 16) {
        std::fprintf(
            stderr,
            "FAIL[TEST 41]: unexpected step_chunk_for_work=(%d,%d,%d,%d,%d)\n",
            sp_mt.step_chunk_for_work(1),
            sp_mt.step_chunk_for_work(24),
            sp_mt.step_chunk_for_work(48),
            sp_mt.step_chunk_for_work(49),
            sp_mt.step_chunk_for_work(128)
        );
        return false;
    }

    // Fail-closed checks before configure_step_defaults and invalid default inputs.
    const float custom_pf[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    const float nan_pf[4] = {std::numeric_limits<float>::quiet_NaN(), 0.5F, -0.1F, -1.3F};
    const float inf_pf[4] = {0.9F, std::numeric_limits<float>::infinity(), -0.1F, -1.3F};
    const std::vector<int> valid_buckets = {16, 32, 48, 64, 128};
    const i32 dummy_act[1] = {0};
    if (!expect_throws<std::logic_error>(
            [&] {
                (void)sp_mt.step_wave_and_pack_pub_fast(0, dummy_act, 1);
            },
            "TEST 41 unconfigured step_wave_and_pack_pub_fast"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({}, custom_pf);
            },
            "TEST 41 empty buckets"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({0, 64}, custom_pf);
            },
            "TEST 41 zero bucket"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({64, 32}, custom_pf);
            },
            "TEST 41 unsorted buckets"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({64, 64}, custom_pf);
            },
            "TEST 41 duplicate buckets"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults(valid_buckets, nan_pf);
            },
            "TEST 41 NaN payoff"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults(valid_buckets, inf_pf);
            },
            "TEST 41 Inf payoff"
        )) {
        return false;
    }
    if (!sp_mt.cached_step_buckets().empty()) {
        std::fprintf(stderr, "FAIL[TEST 41]: invalid configure_step_defaults mutated cache\n");
        return false;
    }
    sp_mt.configure_step_defaults(valid_buckets, custom_pf);
    if (sp_mt.cached_step_buckets() != valid_buckets ||
        std::memcmp(sp_mt.cached_step_payoff(), custom_pf, 4U * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL[TEST 41]: cached step defaults mismatch\n");
        return false;
    }
    // Strong exception safety: subsequent invalid call preserves prior valid defaults.
    if (!expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({128, 64}, nan_pf);
            },
            "TEST 41 strong exception safety"
        ) ||
        sp_mt.cached_step_buckets() != valid_buckets ||
        std::memcmp(sp_mt.cached_step_payoff(), custom_pf, 4U * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL[TEST 41]: failed configure_step_defaults corrupted cache\n");
        return false;
    }

    // Gather a real East-1 opening root state and a discard action so all nw lanes start active.
    MahCuTpuPool seed_pool(tables_dir, 16, 1, 2, 0x141C0001ULL, 0, 16);
    seed_pool.reset_cohort(0, true);
    State root = seed_pool.state(0, 0);
    int root_act = -1;
    for (int a = 0; a < 34; ++a) {
        if (root.legal_action_mask[a] != 0U) {
            root_act = a;
            break;
        }
    }
    if (root_act < 0) {
        std::fprintf(stderr, "FAIL[TEST 41]: no legal discard on opening root\n");
        return false;
    }

    const auto sw = sample_conserved_worlds_b1_b2(
        sp_ref.tables(),
        root,
        nullptr,
        nullptr,
        kCap,
        0x141C1000ULL,
        1.35F,
        0,
        sp_ref.rules()
    );
    std::vector<u8> wvalid(static_cast<std::size_t>(kCap), 1U);

    auto compare_slot_state = [&](const SearchSlotBank& a,
                                  const SearchSlotBank& b,
                                  int nw,
                                  int ply,
                                  const char* tag) -> bool {
        if (a.n_active != b.n_active || a.active_pub_bucket != b.active_pub_bucket ||
            a.n_compacted != b.n_compacted || a.compact_mode != b.compact_mode) {
            std::fprintf(
                stderr,
                "FAIL[TEST 41 %s nw=%d ply=%d]: meta mismatch (%d,%d,%d,%d) vs (%d,%d,%d,%d)\n",
                tag,
                nw,
                ply,
                a.n_active,
                a.active_pub_bucket,
                a.n_compacted,
                a.compact_mode ? 1 : 0,
                b.n_active,
                b.active_pub_bucket,
                b.n_compacted,
                b.compact_mode ? 1 : 0
            );
            return false;
        }
        if (std::memcmp(a.leaf_util.ptr, b.leaf_util.ptr, static_cast<std::size_t>(kCap) * 4U) !=
                0 ||
            std::memcmp(a.leaf_util4.ptr, b.leaf_util4.ptr, static_cast<std::size_t>(kCap) * 16U) !=
                0 ||
            std::memcmp(a.leaf_rank4.ptr, b.leaf_rank4.ptr, static_cast<std::size_t>(kCap) * 16U) !=
                0 ||
            std::memcmp(a.active.ptr, b.active.ptr, static_cast<std::size_t>(kCap)) != 0 ||
            std::memcmp(a.latched.ptr, b.latched.ptr, static_cast<std::size_t>(kCap)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[TEST 41 %s nw=%d ply=%d]: leaf/active/latched bit mismatch\n",
                tag,
                nw,
                ply
            );
            return false;
        }
        return true;
    };

    const std::array<int, 5> work_sizes = {1, 24, 48, 49, 128};
    int total_plies_checked = 0;
    for (const int nw : work_sizes) {
        int init_b = kCap;
        for (const int b : valid_buckets) {
            if (b >= nw) {
                init_b = b;
                break;
            }
        }
        const i32 pair_root[1] = {0};
        const i32 pair_act[1] = {root_act};
        Stage2WaveRaggedInput rin{};
        rin.root_states = &root;
        rin.G = 1;
        rin.K = nw;
        rin.n_pairs = 1;
        rin.worlds_g_k_4x37 = sw.worlds_4x37.data();
        rin.pair_root_idx = pair_root;
        rin.pair_cand_actions = pair_act;
        rin.world_valid_g_k = wvalid.data();
        rin.wave_seed = 0x141C2000ULL + static_cast<u64>(nw);
        rin.payoff = custom_pf;

        // Slot 0: step_wave_and_pack_pub (1T) vs step_wave_and_pack_pub_fast (16T, compact=true).
        const int n_ref0 = sp_ref.load_stage2_wave_ragged(0, rin, init_b, true);
        const int n_mt0 = sp_mt.load_stage2_wave_ragged(0, rin, init_b, true);
        if (n_ref0 != nw || n_mt0 != nw) {
            std::fprintf(
                stderr,
                "FAIL[TEST 41 nw=%d]: expected all %d lanes active at ply 0 (got ref=%d mt=%d)\n",
                nw,
                nw,
                n_ref0,
                n_mt0
            );
            return false;
        }
        std::vector<i32> acts(static_cast<std::size_t>(kCap), 0);
        int n_act = nw;
        for (int ply = 0; ply < 16 && n_act > 0; ++ply) {
            const auto& bk_ref = sp_ref.slot_bank(0);
            const auto& bk_mt = sp_mt.slot_bank(0);
            const int nc = bk_ref.n_compacted;
            const FlatPartBuffer* fb_cur =
                (bk_ref.cur_pub_buf != nullptr) ? bk_ref.cur_pub_buf : &bk_ref.flat_pub;
            const auto* lc_cur = reinterpret_cast<const i32*>(
                fb_cur->flat_u32.ptr + fb_cur->layout.meta_i32.start +
                static_cast<std::size_t>(fb_cur->layout.b_maj)
            );
            for (int i = 0; i < nc; ++i) {
                const int lc = lc_cur[static_cast<std::size_t>(i)];
                acts[static_cast<std::size_t>(i)] = (lc > 0) ? ((ply + i) % lc) : 0;
            }
            const StepAndPackResult r_ref = sp_ref.step_wave_and_pack_pub(
                0,
                acts.data(),
                nc,
                true,
                valid_buckets.data(),
                static_cast<int>(valid_buckets.size()),
                custom_pf,
                true
            );
            const StepAndPackResult r_mt =
                sp_mt.step_wave_and_pack_pub_fast(0, acts.data(), nc, true, true, true);
            if (r_ref.n_active != r_mt.n_active || r_ref.bucket != r_mt.bucket ||
                r_ref.is_indexed != r_mt.is_indexed) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 41 fast nw=%d ply=%d]: result mismatch (%d,%d,%d) vs (%d,%d,%d)\n",
                    nw,
                    ply,
                    r_ref.n_active,
                    r_ref.bucket,
                    r_ref.is_indexed ? 1 : 0,
                    r_mt.n_active,
                    r_mt.bucket,
                    r_mt.is_indexed ? 1 : 0
                );
                return false;
            }
            if (r_ref.n_active > 0) {
                if (r_ref.flat_buf == nullptr || r_mt.flat_buf == nullptr ||
                    r_ref.flat_buf->layout.total_words != r_mt.flat_buf->layout.total_words ||
                    std::memcmp(
                        r_ref.flat_buf->flat_u32.ptr,
                        r_mt.flat_buf->flat_u32.ptr,
                        r_ref.flat_buf->layout.total_words * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 41 fast nw=%d ply=%d]: flat_u32 bit mismatch\n",
                        nw,
                        ply
                    );
                    return false;
                }
            }
            if (!compare_slot_state(bk_ref, bk_mt, nw, ply, "fast_compact")) {
                return false;
            }
            n_act = r_ref.n_active;
            ++total_plies_checked;
        }

        // Slot 1: step_wave_and_pack_pub_fast(compact_mode=false) + step_wave parity (1T vs 16T).
        (void)sp_ref.load_stage2_wave_ragged(1, rin, init_b, true);
        (void)sp_mt.load_stage2_wave_ragged(1, rin, init_b, true);
        for (int i = 0; i < nw; ++i) {
            const int lc = sp_ref.slot_bank(1).legal_counts.ptr[i];
            acts[static_cast<std::size_t>(i)] = (lc > 0) ? (i % lc) : 0;
        }
        const StepAndPackResult r_nc_ref =
            sp_ref.step_wave_and_pack_pub(1, acts.data(), nw, true, &init_b, 1, custom_pf, true);
        const StepAndPackResult r_nc_mt =
            sp_mt.step_wave_and_pack_pub_fast(1, acts.data(), nw, false, true, true);
        if (r_nc_ref.n_active != r_nc_mt.n_active || r_nc_ref.bucket != r_nc_mt.bucket ||
            sp_mt.slot_bank(1).compact_mode ||
            (r_nc_ref.n_active > 0 &&
             (r_nc_ref.flat_buf == nullptr || r_nc_mt.flat_buf == nullptr ||
              std::memcmp(
                  r_nc_ref.flat_buf->flat_u32.ptr,
                  r_nc_mt.flat_buf->flat_u32.ptr,
                  r_nc_ref.flat_buf->layout.total_words * sizeof(u32)
              ) != 0)) ||
            !compare_slot_state(sp_ref.slot_bank(1), sp_mt.slot_bank(1), nw, 0, "fast_nocompact")) {
            std::fprintf(stderr, "FAIL[TEST 41 nw=%d]: compact_mode=false parity failed\n", nw);
            return false;
        }

        (void)sp_ref.load_stage2_wave_ragged(1, rin, init_b, true);
        (void)sp_mt.load_stage2_wave_ragged(1, rin, init_b, true);
        const int w_ref = sp_ref.step_wave(1, acts.data(), true, custom_pf, false, true);
        const int w_mt = sp_mt.step_wave(1, acts.data(), true, custom_pf, false, true);
        if (w_ref != w_mt ||
            std::memcmp(
                sp_ref.slot_bank(1).flat_pub.flat_u32.ptr,
                sp_mt.slot_bank(1).flat_pub.flat_u32.ptr,
                sp_ref.slot_bank(1).flat_pub.layout.total_words * sizeof(u32)
            ) != 0 ||
            !compare_slot_state(sp_ref.slot_bank(1), sp_mt.slot_bank(1), nw, 0, "step_wave")) {
            std::fprintf(stderr, "FAIL[TEST 41 nw=%d]: step_wave 1T vs 16T parity failed\n", nw);
            return false;
        }
    }

    std::printf(
        "[TEST 41] Wave-141C configure_step_defaults + kStepSerialMaxWork=48 + scaled threads "
        "bit-exact parity OK (n_work in {1,24,48,49,128}, plies=%d)\n",
        total_plies_checked
    );
    return true;
}

bool test_wave143a_fix_c_primitives(const std::string& tables_dir) {
    using hydra3::tpu_ext::ExtCohort;
    using hydra3::tpu_ext::ExtEvalPool;
    using hydra3::tpu_ext::ExtHarvestResult;
    using hydra3::tpu_ext::ExtOppKind;

    // Part A: ExtEvalPool hard-root pausing (1..8 ticks), all-paused non-deadlock guard,
    // unpause_lanes_with_actions, and get_hero_root_uids determinism/uniqueness.
    constexpr int kB = 8;
    constexpr u64 kEvalSeed = 84301ULL;
    const std::vector<int> buckets = {kB};
    ExtEvalPool pool_base(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        true,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );
    pool_base.reset_ext_eval(kEvalSeed, kB, false, true, false, "v72");
    pool_base.prepare_cohort_initial(0, buckets, buckets);

    std::vector<u64> base_uids;
    std::vector<std::int32_t> h_idx(kB, 0);
    std::vector<std::int32_t> o_idx(kB, 0);
    std::vector<std::int32_t> h_slots(kB, 0);
    std::vector<u64> uid_buf(kB, 0ULL);
    for (int t = 0; t < 12000; ++t) {
        const ExtCohort& coh = pool_base.cohort(0);
        if (coh.cohort_done) {
            break;
        }
        if (coh.n_hero > 0) {
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                h_slots[static_cast<std::size_t>(slot)] = slot;
            }
            pool_base.get_hero_root_uids(0, h_slots.data(), coh.n_hero, uid_buf.data());
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const u64 exp_uid = (static_cast<u64>(coh.lane_quad[gu]) << 24U) |
                    (static_cast<u64>(coh.lane_dir[gu] & 1) << 23U) |
                    (static_cast<u64>(coh.lane_seat[gu] & 3) << 20U) |
                    (static_cast<u64>(coh.lane_step_count[gu]) & 0xFFFFFULL);
                if (uid_buf[su] != exp_uid) {
                    std::fprintf(stderr, "FAIL[TEST 42a]: root_uid bit-packing mismatch\n");
                    return false;
                }
                base_uids.push_back(uid_buf[su]);
                const int lc = coh.hero_legal_counts.ptr[su];
                h_idx[su] = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.hero_cand_actions.data() + su * 32U,
                    lc
                );
            }
        }
        for (int slot = 0; slot < coh.n_opp; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.opp_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            const int lc = coh.opp_v72_legal_counts.ptr[su];
            o_idx[su] = ext_test_pick_det_cand_idx(
                coh.states[gu],
                coh.opp_v72_cand_actions.data() + su * 32U,
                lc
            );
        }
        pool_base.step_and_prepare_indexed(
            0,
            ExtOppKind::kV72,
            h_idx.data(),
            coh.n_hero,
            o_idx.data(),
            coh.n_opp,
            buckets,
            buckets
        );
    }
    if (!pool_base.cohort(0).cohort_done || base_uids.empty()) {
        std::fprintf(stderr, "FAIL[TEST 42a]: baseline ExtEvalPool did not finish cleanly\n");
        return false;
    }
    const ExtHarvestResult base_harv = pool_base.get_finished_quad_aivat_and_combat();
    std::array<mahcu::State, kB> base_final_states{};
    for (int g = 0; g < kB; ++g) {
        base_final_states[static_cast<std::size_t>(g)] =
            pool_base.cohort(0).states[static_cast<std::size_t>(g)];
    }
    std::sort(base_uids.begin(), base_uids.end());
    for (std::size_t i = 1U; i < base_uids.size(); ++i) {
        if (base_uids[i] == base_uids[i - 1U]) {
            std::fprintf(stderr, "FAIL[TEST 42a]: duplicate root_uid detected\n");
            return false;
        }
    }

    ExtEvalPool pool_p(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        true,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );
    pool_p.reset_ext_eval(kEvalSeed, kB, false, true, false, "v72");
    pool_p.prepare_cohort_initial(0, buckets, buckets);

    std::vector<u64> paused_uids;
    std::array<int, kB> pause_rem{};
    std::array<std::int32_t, kB> paused_act{};
    paused_act.fill(-1);
    bool tested_error_guards = false;
    bool in_all_pause_phase = false;
    bool tested_all_paused = false;
    int total_pauses = 0;
    int max_hold_seen = 0;

    for (int t = 0; t < 24000; ++t) {
        const ExtCohort& coh = pool_p.cohort(0);
        if (coh.cohort_done) {
            break;
        }
        if (!tested_error_guards && coh.n_hero > 0) {
            const std::int32_t bad_slot = coh.n_hero;
            u64 tmp_u = 0ULL;
            const std::int32_t lane0 = coh.hero_nn_lanes[0];
            const std::int32_t act0 = 0;
            const std::int32_t oob_lane = kB;
            if (!expect_throws<std::out_of_range>(
                    [&] {
                        pool_p.get_hero_root_uids(0, &bad_slot, 1, &tmp_u);
                    },
                    "TEST 42a get_hero_root_uids OOB"
                ) ||
                !expect_throws<std::invalid_argument>(
                    [&] {
                        pool_p.unpause_lanes_with_actions(0, &lane0, &act0, 1);
                    },
                    "TEST 42a unpause non-paused lane"
                ) ||
                !expect_throws<std::out_of_range>(
                    [&] {
                        pool_p.unpause_lanes_with_actions(0, &oob_lane, &act0, 1);
                    },
                    "TEST 42a unpause OOB lane"
                )) {
                return false;
            }
            tested_error_guards = true;
        }
        if (!tested_all_paused && !in_all_pause_phase && t >= 12 && coh.n_hero > 0) {
            in_all_pause_phase = true;
        }

        // All-paused tick check (proves prepare_cohort_loop_locked exits cleanly with 0 deadlock).
        if (coh.n_hero == 0 && coh.n_opp == 0 && coh.n_paused > 0) {
            if (coh.n_quick_bypass != 0 || coh.n_paused != coh.n_alive) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 42a]: unexpected all-paused state (qb=%d paused=%d alive=%d)\n",
                    coh.n_quick_bypass,
                    coh.n_paused,
                    coh.n_alive
                );
                return false;
            }
            std::vector<std::int32_t> ulanes;
            std::vector<std::int32_t> uacts;
            for (int g = 0; g < kB; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (coh.lane_paused[gu] != 0U) {
                    ulanes.push_back(g);
                    uacts.push_back(paused_act[gu]);
                    pause_rem[gu] = 0;
                    paused_act[gu] = -1;
                }
            }
            if (!tested_all_paused && ulanes.size() >= 1U) {
                const std::int32_t dup_l[2] = {ulanes[0], ulanes[0]};
                const std::int32_t dup_a[2] = {uacts[0], uacts[0]};
                const std::int32_t neg_a = -1;
                if (!expect_throws<std::invalid_argument>(
                        [&] {
                            pool_p.unpause_lanes_with_actions(0, dup_l, dup_a, 2);
                        },
                        "TEST 42a unpause duplicate lane"
                    ) ||
                    !expect_throws<std::invalid_argument>(
                        [&] {
                            pool_p.unpause_lanes_with_actions(0, &ulanes[0], &neg_a, 1);
                        },
                        "TEST 42a unpause negative action"
                    )) {
                    return false;
                }
                tested_all_paused = true;
                in_all_pause_phase = false;
            }
            pool_p.unpause_lanes_with_actions(
                0,
                ulanes.data(),
                uacts.data(),
                static_cast<int>(ulanes.size())
            );
            pool_p.step_and_prepare_indexed(
                0,
                ExtOppKind::kV72,
                nullptr,
                0,
                nullptr,
                0,
                buckets,
                buckets,
                true
            );
            continue;
        }

        // Release paused lanes whose 1..8 tick hold expired (unless collecting an all-paused tick).
        if (!in_all_pause_phase) {
            std::vector<std::int32_t> ulanes;
            std::vector<std::int32_t> uacts;
            for (int g = 0; g < kB; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (coh.lane_paused[gu] != 0U) {
                    if (pause_rem[gu] > 0) {
                        --pause_rem[gu];
                    }
                    if (pause_rem[gu] <= 0) {
                        ulanes.push_back(g);
                        uacts.push_back(paused_act[gu]);
                        paused_act[gu] = -1;
                    }
                }
            }
            if (!ulanes.empty()) {
                pool_p.unpause_lanes_with_actions(
                    0,
                    ulanes.data(),
                    uacts.data(),
                    static_cast<int>(ulanes.size())
                );
            }
        }

        if (coh.n_hero > 0) {
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                h_slots[static_cast<std::size_t>(slot)] = slot;
            }
            pool_p.get_hero_root_uids(0, h_slots.data(), coh.n_hero, uid_buf.data());
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                paused_uids.push_back(uid_buf[su]);
                const int lc = coh.hero_legal_counts.ptr[su];
                const int ci = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.hero_cand_actions.data() + su * 32U,
                    lc
                );
                const bool want_pause = in_all_pause_phase || (((g + t) % 3) == 0);
                if (want_pause && lc > 0) {
                    const int hold = 1 + ((g + t) % 8);
                    h_idx[su] = -1;
                    paused_act[gu] = coh.hero_cand_actions[su * 32U + static_cast<std::size_t>(ci)];
                    pause_rem[gu] = hold;
                    ++total_pauses;
                    max_hold_seen = std::max(max_hold_seen, hold);
                } else {
                    h_idx[su] = ci;
                }
            }
        }
        for (int slot = 0; slot < coh.n_opp; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.opp_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            const int lc = coh.opp_v72_legal_counts.ptr[su];
            o_idx[su] = ext_test_pick_det_cand_idx(
                coh.states[gu],
                coh.opp_v72_cand_actions.data() + su * 32U,
                lc
            );
        }
        pool_p.step_and_prepare_indexed(
            0,
            ExtOppKind::kV72,
            h_idx.data(),
            coh.n_hero,
            o_idx.data(),
            coh.n_opp,
            buckets,
            buckets,
            true
        );
    }

    if (!pool_p.cohort(0).cohort_done || !tested_error_guards || !tested_all_paused ||
        total_pauses <= 0 || max_hold_seen < 8) {
        std::fprintf(
            stderr,
            "FAIL[TEST 42a]: paused run incomplete (done=%d guards=%d allp=%d cnt=%d maxh=%d)\n",
            pool_p.cohort(0).cohort_done ? 1 : 0,
            tested_error_guards ? 1 : 0,
            tested_all_paused ? 1 : 0,
            total_pauses,
            max_hold_seen
        );
        return false;
    }

    const ExtHarvestResult p_harv = pool_p.get_finished_quad_aivat_and_combat();
    if (p_harv.games_finished != base_harv.games_finished ||
        p_harv.n_quads_1v3 != base_harv.n_quads_1v3 || p_harv.combat_1v3 != base_harv.combat_1v3 ||
        p_harv.combat_3v1 != base_harv.combat_3v1 ||
        p_harv.quads_1v3_p.size() != base_harv.quads_1v3_p.size() ||
        p_harv.quads_1v3_score.size() != base_harv.quads_1v3_score.size() ||
        p_harv.quads_1v3_cv.size() != base_harv.quads_1v3_cv.size() ||
        std::memcmp(
            p_harv.quads_1v3_p.data(),
            base_harv.quads_1v3_p.data(),
            base_harv.quads_1v3_p.size() * sizeof(double)
        ) != 0 ||
        std::memcmp(
            p_harv.quads_1v3_score.data(),
            base_harv.quads_1v3_score.data(),
            base_harv.quads_1v3_score.size() * sizeof(double)
        ) != 0 ||
        std::memcmp(
            p_harv.quads_1v3_cv.data(),
            base_harv.quads_1v3_cv.data(),
            base_harv.quads_1v3_cv.size() * sizeof(double)
        ) != 0) {
        std::fprintf(stderr, "FAIL[TEST 42a]: harvest qseats/combat bit mismatch vs baseline\n");
        return false;
    }
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (std::memcmp(
                &pool_p.cohort(0).states[gu],
                &base_final_states[gu],
                sizeof(mahcu::State)
            ) != 0) {
            std::fprintf(stderr, "FAIL[TEST 42a]: lane %d final State bit mismatch\n", g);
            return false;
        }
    }
    std::sort(paused_uids.begin(), paused_uids.end());
    if (paused_uids != base_uids) {
        std::fprintf(stderr, "FAIL[TEST 42a]: paused root_uid multiset diverged from baseline\n");
        return false;
    }

    // Mortal split-step pause/unpause smoke verification (phase1_nonp2 + phase2_finish).
    {
        constexpr int kBm = 4;
        const std::vector<int> mb = {kBm};
        ExtEvalPool mp(
            tables_dir,
            kBm,
            1,
            2,
            "mortal0308",
            false,
            true,
            mahcu::kWireVersionV72,
            mahcu::kWireVersionV72
        );
        mp.reset_ext_eval(84302ULL, kBm, false, true, false, "mortal0308");
        mp.prepare_cohort_initial(0, mb, mb);
        std::vector<std::int32_t> mh(kBm, -1);
        std::vector<std::int32_t> mp1(kBm, 0);
        std::vector<std::int32_t> mp2(kBm, 0);
        bool saw_mortal_pause = false;
        for (int t = 0; t < 24 && !mp.cohort(0).cohort_done; ++t) {
            const ExtCohort& mc = mp.cohort(0);
            if (mc.n_paused > 0) {
                saw_mortal_pause = true;
                std::vector<std::int32_t> ul;
                std::vector<std::int32_t> ua;
                for (int g = 0; g < kBm; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    if (mc.lane_paused[gu] != 0U) {
                        ul.push_back(g);
                        int a_leg = 0;
                        for (int a = 0; a < kMaxActions; ++a) {
                            if (mc.states[gu].legal_action_mask[a] != 0U) {
                                a_leg = a;
                                break;
                            }
                        }
                        ua.push_back(a_leg);
                    }
                }
                mp.unpause_lanes_with_actions(0, ul.data(), ua.data(), static_cast<int>(ul.size()));
            }
            for (int s = 0; s < mc.n_opp; ++s) {
                const auto su = static_cast<std::size_t>(s);
                const std::uint8_t* m46 = mc.mortal_mask46.ptr + su * 46U;
                mp1[su] = 0;
                for (int a = 0; a < 46; ++a) {
                    if (m46[a] != 0U) {
                        mp1[su] = a;
                        break;
                    }
                }
            }
            if (mc.n_opp > 0) {
                (void)mp.check_mortal_pass2(0, mp1.data(), nullptr, mc.n_opp, mb);
            }
            std::fill(mh.begin(), mh.end(), -1);
            mp.step_mortal_phase1_nonp2(
                0,
                mh.data(),
                mc.n_hero,
                mp1.data(),
                nullptr,
                mc.n_opp,
                true
            );
            const int np2 = mp.cohort(0).n_pass2;
            for (int i = 0; i < np2; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const std::uint8_t* m46 = mp.cohort(0).p2_mask46.ptr + iu * 46U;
                mp2[iu] = 0;
                for (int a = 0; a < 46; ++a) {
                    if (m46[a] != 0U) {
                        mp2[iu] = a;
                        break;
                    }
                }
            }
            mp.step_mortal_phase2_finish(0, mp2.data(), nullptr, np2, mb, mb);
        }
        if (!saw_mortal_pause) {
            std::fprintf(stderr, "FAIL[TEST 42a]: Mortal split-step never observed paused lane\n");
            return false;
        }
    }

    // Part B: BeliefSearchPool num_slots=9 + root_active_cnt + pop_finished_roots mid-wave
    // harvest 0-ULP diff vs end-of-wave readout.
    static_assert(BeliefSearchPool::kMaxSlots == 12);
    if (!expect_throws<std::invalid_argument>(
            [&] {
                BeliefSearchPool bad13(
                    tables_dir,
                    64,
                    2,
                    RuleConfig::tenhou_houou(),
                    kWireVersionV72,
                    BeliefSearchPool::kMaxSlots + 1
                );
                (void)bad13;
            },
            "TEST 42b num_slots=13"
        )) {
        return false;
    }

    constexpr int kCap = 64;
    constexpr int kG = 4;
    constexpr int kK = 8;
    constexpr int kTotal = kG * kK;
    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x143A524F4F54ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.18F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat.data(), flat.size());

    BeliefSearchPool sp_mid(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 9);
    BeliefSearchPool sp_ref(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    if (sp_mid.num_slots() != 9) {
        std::fprintf(stderr, "FAIL[TEST 42b]: expected num_slots=9, got %d\n", sp_mid.num_slots());
        return false;
    }
    sp_mid.set_vgrp(vgrp);
    sp_ref.set_vgrp(vgrp);
    const std::vector<int> s_buckets = {16, 32, 64};
    const float pf[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    sp_mid.configure_step_defaults(s_buckets, pf);

    // Root 0: immediate ply-0 Tsumo latch; Roots 1..3: real states at staggered ticks (45, 22, 0).
    std::array<State, kG> roots{};
    std::array<i32, kG> root_acts{};
    {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = sp_mid.rules();
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(sp_mid.tables(), sp_mid.rules(), 0x143A4000ULL, 1U, wslot);
        State rb_root{};
        reset_with_dealer(sp_mid.tables(), rb_root, 0, wslot.round, ecfg_lin);
        rb_root.current_player = 0;
        rb_root.round.dealer = 1;
        rb_root.round.round = 2;
        rb_root.round.round_limit = 7;
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            rb_root.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            rb_root.players.discard_counts[p] = 1;
        }
        rb_root.round.next_deck_ix = kFirstDrawIndex - 5;
        rb_root.round.dora_indicators[0] = 27;
        rb_root.round.deck[kFirstDoraIndicatorIndex] = 27;
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16, 16};
        for (int tile : tiles14) {
            ++h37[tile];
        }
        set_player_hand(rb_root.players, 0, h37);
        rb_root.round.last_draw = 16;
        rb_root.players.riichi[0] = true;
        rb_root.players.is_hand_concealed[0] = true;
        clear_mask(rb_root.legal_action_mask);
        clear_mask(rb_root.players.legal_action_mask[0]);
        rb_root.legal_action_mask[kActionTsumo] = 1U;
        rb_root.players.legal_action_mask[0][kActionTsumo] = 1U;
        roots[0] = rb_root;
        root_acts[0] = kActionTsumo;
    }
    MahCuTpuPool seed_pool(tables_dir, 16, 1, 2, 0x143A0001ULL, 0, 16);
    seed_pool.reset_cohort(0, true);
    std::vector<i32> step_a(16, 0);
    const std::array<int, 3> capture_ticks = {0, 22, 45};
    std::array<bool, 3> captured{false, false, false};
    for (int tick = 0; tick <= 48; ++tick) {
        const CohortBuffers& cb = seed_pool.buffers(0);
        for (int ci = 0; ci < 3; ++ci) {
            if (!captured[static_cast<std::size_t>(ci)] &&
                tick >= capture_ticks[static_cast<std::size_t>(ci)]) {
                for (int g = 0; g < 16; ++g) {
                    const State& st = seed_pool.state(0, g);
                    if (!st.terminated && !st.truncated && st.round.round < st.round.round_limit) {
                        int fa = -1;
                        for (int a = 0; a < 34; ++a) {
                            if (st.legal_action_mask[a] != 0U) {
                                fa = a;
                                break;
                            }
                        }
                        if (fa >= 0) {
                            roots[static_cast<std::size_t>(3 - ci)] = st;
                            root_acts[static_cast<std::size_t>(3 - ci)] = fa;
                            captured[static_cast<std::size_t>(ci)] = true;
                            break;
                        }
                    }
                }
            }
        }
        for (int g = 0; g < 16; ++g) {
            const int lc = cb.legal_counts.ptr[g];
            step_a[static_cast<std::size_t>(g)] =
                (lc > 0) ? cb.cand_action_id_bk.ptr[g * 32 + (tick % lc)] : 0;
        }
        (void)seed_pool.step_and_encode(0, step_a.data(), true, true, true);
    }
    if (!(captured[0] && captured[1] && captured[2])) {
        std::fprintf(stderr, "FAIL[TEST 42b]: failed to gather staggered roots\n");
        return false;
    }

    std::vector<u8> worlds(static_cast<std::size_t>(kTotal) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(kTotal), 1U);
    for (int g = 0; g < kG; ++g) {
        const auto sw = sample_conserved_worlds_b1_b2(
            sp_mid.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            kK,
            0x143A1000ULL + static_cast<u64>(g),
            1.35F,
            0,
            sp_mid.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * kK) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(kK) * 148U
        );
    }
    const std::array<i32, kG> pair_root = {0, 1, 2, 3};
    Stage2WaveRaggedInput rin{};
    rin.root_states = roots.data();
    rin.G = kG;
    rin.K = kK;
    rin.n_pairs = kG;
    rin.worlds_g_k_4x37 = worlds.data();
    rin.pair_root_idx = pair_root.data();
    rin.pair_cand_actions = root_acts.data();
    rin.world_valid_g_k = wvalid.data();
    rin.wave_seed = 0x143A2000ULL;
    rin.payoff = pf;

    constexpr int kSlot = 8;  // 9th slot!
    int n_mid = sp_mid.load_stage2_wave_ragged(kSlot, rin, 32, true);
    int n_ref = sp_ref.load_stage2_wave_ragged(0, rin, 32, true);
    if (n_mid != n_ref || n_mid <= 0) {
        std::fprintf(stderr, "FAIL[TEST 42b]: load mismatch n_mid=%d n_ref=%d\n", n_mid, n_ref);
        return false;
    }

    std::vector<float> mid_u(static_cast<std::size_t>(kTotal), 0.0F);
    std::vector<float> mid_u4(static_cast<std::size_t>(kTotal) * 4U, 0.0F);
    std::array<int, kG> emit_cnt{};
    int mid_wave_harvests = 0;

    auto harvest_roots = [&](const std::vector<i32>& done_roots, bool is_mid_wave) -> bool {
        const auto& bk = sp_mid.slot_bank(kSlot);
        for (const i32 r : done_roots) {
            if (r < 0 || r >= kG) {
                std::fprintf(stderr, "FAIL[TEST 42b]: out-of-range done root %d\n", r);
                return false;
            }
            const auto ru = static_cast<std::size_t>(r);
            ++emit_cnt[ru];
            if (bk.root_active_cnt[ru] != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 42b]: emitted root %d still has active_cnt=%d\n",
                    r,
                    bk.root_active_cnt[ru]
                );
                return false;
            }
            for (int k = 0; k < kK; ++k) {
                const auto lu = static_cast<std::size_t>(r * kK + k);
                if (bk.active.ptr[lu] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 42b]: done root %d lane %d still active\n",
                        r,
                        k
                    );
                    return false;
                }
                mid_u[lu] = bk.leaf_util.ptr[lu];
                std::memcpy(
                    mid_u4.data() + lu * 4U,
                    bk.leaf_util4.ptr + lu * 4U,
                    4U * sizeof(float)
                );
            }
            if (is_mid_wave) {
                ++mid_wave_harvests;
            }
        }
        return true;
    };

    const std::vector<i32> ply0_done = sp_mid.pop_finished_roots(kSlot);
    if (std::find(ply0_done.begin(), ply0_done.end(), 0) == ply0_done.end()) {
        std::fprintf(stderr, "FAIL[TEST 42b]: ply-0 latched root 0 not emitted after load\n");
        return false;
    }
    if (!harvest_roots(ply0_done, true) || !sp_mid.pop_finished_roots(kSlot).empty()) {
        return false;
    }

    std::vector<i32> c_acts(static_cast<std::size_t>(kCap), 0);
    for (int ply = 0; ply < 256 && n_mid > 0; ++ply) {
        const auto& bk_ref = sp_ref.slot_bank(0);
        const int nc = bk_ref.n_compacted;
        const FlatPartBuffer* fb_cur =
            (bk_ref.cur_pub_buf != nullptr) ? bk_ref.cur_pub_buf : &bk_ref.flat_pub;
        const auto* lc_cur = reinterpret_cast<const i32*>(
            fb_cur->flat_u32.ptr + fb_cur->layout.meta_i32.start +
            static_cast<std::size_t>(fb_cur->layout.b_maj)
        );
        for (int i = 0; i < nc; ++i) {
            const int lc = lc_cur[static_cast<std::size_t>(i)];
            c_acts[static_cast<std::size_t>(i)] = (lc > 0) ? ((ply + i) % lc) : 0;
        }
        const StepAndPackResult r_mid =
            sp_mid.step_wave_and_pack_pub_fast(kSlot, c_acts.data(), nc, true, true, true);
        const StepAndPackResult r_ref = sp_ref.step_wave_and_pack_pub(
            0,
            c_acts.data(),
            nc,
            true,
            s_buckets.data(),
            static_cast<int>(s_buckets.size()),
            pf,
            true
        );
        if (r_mid.n_active != r_ref.n_active || r_mid.bucket != r_ref.bucket) {
            std::fprintf(stderr, "FAIL[TEST 42b]: ply=%d step mismatch\n", ply);
            return false;
        }
        n_mid = r_mid.n_active;
        n_ref = r_ref.n_active;
        if (r_mid.n_newly_done_roots > 0) {
            const std::vector<i32> done = sp_mid.pop_finished_roots(kSlot);
            if (static_cast<int>(done.size()) != r_mid.n_newly_done_roots ||
                !harvest_roots(done, n_mid > 0) || !sp_mid.pop_finished_roots(kSlot).empty()) {
                return false;
            }
        }
    }
    if (n_mid != 0 || n_ref != 0) {
        std::fprintf(stderr, "FAIL[TEST 42b]: wave did not finish within 256 plies\n");
        return false;
    }
    for (int r = 0; r < kG; ++r) {
        if (emit_cnt[static_cast<std::size_t>(r)] != 1) {
            std::fprintf(
                stderr,
                "FAIL[TEST 42b]: root %d emit_cnt=%d (expected 1)\n",
                r,
                emit_cnt[static_cast<std::size_t>(r)]
            );
            return false;
        }
    }
    if (mid_wave_harvests < 2) {
        std::fprintf(
            stderr,
            "FAIL[TEST 42b]: expected >=2 mid-wave root harvests, got %d\n",
            mid_wave_harvests
        );
        return false;
    }
    const auto& bk_ref_end = sp_ref.slot_bank(0);
    if (std::memcmp(
            mid_u.data(),
            bk_ref_end.leaf_util.ptr,
            static_cast<std::size_t>(kTotal) * sizeof(float)
        ) != 0 ||
        std::memcmp(
            mid_u4.data(),
            bk_ref_end.leaf_util4.ptr,
            static_cast<std::size_t>(kTotal) * 4U * sizeof(float)
        ) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 42b]: mid-wave harvested leaf_util/leaf_util4 diverged from end-of-wave\n"
        );
        return false;
    }

    std::printf(
        "[TEST 42] Wave-143A ExtEvalPool pause/unpause(0-bit qseats/combat/State, pauses=%d "
        "max_hold=%d) + root_uid(%zu unique) + BeliefSearchPool(slots=9, mid_harvest=%d, 0-ULP) "
        "OK\n",
        total_pauses,
        max_hold_seen,
        base_uids.size(),
        mid_wave_harvests
    );
    return true;
}

bool test_wave145d_packed_tok_pub_wiring(const std::string& tables_dir) {
    // 1. Cleanly reject unsupported wire_version == 7 when packed_tok_pub == true.
    if (!expect_throws<std::invalid_argument>(
            [&]() {
                BeliefSearchPool
                    bad_sp(tables_dir, 64, 2, RuleConfig::tenhou_houou(), kWireVersionV73, 2, true);
            },
            "TEST 43 BeliefSearchPool v7 packed_tok_pub=true"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                MahCuTpuPool bad_p(
                    tables_dir,
                    64,
                    1,
                    2,
                    1ULL,
                    0,
                    16,
                    false,
                    1,
                    true,
                    false,
                    kWireVersionV73,
                    true
                );
            },
            "TEST 43 MahCuTpuPool v7 packed_tok_pub=true"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_part_layout(64, 0, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_part_layout v7 packed"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_part4_layout(32, 16, 8, 8, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_part4_layout v7 packed"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_raw_k_layout(1, 64, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_raw_k_layout v7 packed"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&]() {
                (void)compute_flat_boot_layout(64, kWireVersionV73, true);
            },
            "TEST 43 compute_flat_boot_layout v7 packed"
        )) {
        return false;
    }

    auto verify_flat_pub_parity = [](const FlatPartBuffer& fb_ref,
                                     const FlatPartBuffer& fb_pk,
                                     int bucket,
                                     bool check_ext,
                                     const char* tag) -> bool {
        const auto& Lr = fb_ref.layout;
        const auto& Lp = fb_pk.layout;
        if (Lr.packed_tok_pub || !Lp.packed_tok_pub || Lr.b_maj != bucket || Lp.b_maj != bucket ||
            Lr.b_min != 0 || Lp.b_min != 0 || Lp.wire_version != Lr.wire_version) {
            std::fprintf(stderr, "FAIL[TEST 43 %s]: layout header mismatch\n", tag);
            return false;
        }
        const std::size_t s_tail = Lp.split_tail_u32();
        if (Lp.maj_tok_meta_u16.start != 0U || Lp.maj_tok_meta_u16.end > s_tail ||
            Lp.maj_tok_tile_u32.start != s_tail || (check_ext && Lp.maj_tok_ext_u16.end > s_tail)) {
            std::fprintf(
                stderr,
                "FAIL[TEST 43 %s]: split-BF16 prefix/tail invariant failed\n",
                tag
            );
            return false;
        }
        const u32* br = fb_ref.flat_u32.ptr;
        const u32* bp = fb_pk.flat_u32.ptr;
        const auto* ref_tok = reinterpret_cast<const u16*>(br + Lr.maj_tok_u16.start);
        const auto* pk_meta = reinterpret_cast<const u16*>(bp + Lp.maj_tok_meta_u16.start);
        const u32* pk_tile = bp + Lp.maj_tok_tile_u32.start;
        const std::size_t evu = static_cast<std::size_t>(Lr.max_events);
        const auto bu = static_cast<std::size_t>(bucket);

        u16 unpacked[kTpuTokenFloatsV72];
        for (int i = 0; i < bucket; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            unpack_actor_tokens_v72_packed_ref(
                pk_tile + iu * static_cast<std::size_t>(kTokTileU32Words),
                pk_meta + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                unpacked,
                false
            );
            if (std::memcmp(
                    unpacked,
                    ref_tok + iu * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_pub bit mismatch at lane=%d\n", tag, i);
                return false;
            }
            if (check_ext &&
                std::memcmp(
                    bp + Lp.maj_tok_ext_u16.start +
                        iu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    br + Lr.maj_tok_ext_u16.start +
                        iu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_ext bit mismatch at lane=%d\n", tag, i);
                return false;
            }
            if (std::memcmp(
                    bp + Lp.maj_ev_u32.start + iu * evu,
                    br + Lr.maj_ev_u32.start + iu * evu,
                    evu * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    bp + Lp.maj_desc_bk_i8.start + iu * 32U * 4U,
                    br + Lr.maj_desc_bk_i8.start + iu * 32U * 4U,
                    32U * 16U
                ) != 0 ||
                bp[Lp.meta_i32.start + iu] != br[Lr.meta_i32.start + iu] ||
                bp[Lp.meta_i32.start + bu + iu] != br[Lr.meta_i32.start + bu + iu]) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 43 %s]: ev/desc/meta bit mismatch at lane=%d\n",
                    tag,
                    i
                );
                return false;
            }
        }
        return true;
    };

    // 2. BeliefSearchPool packed_tok_pub=true vs false (wire_version=6, 40 plies + dirty_maj + boot).
    constexpr int kCap = 128;
    constexpr int kG = 4;
    constexpr int kM = 3;
    constexpr int kK = 8;
    constexpr int kTotal = kG * kM * kK;  // 96 active + 32 zero-padded in 128-lane bucket
    std::vector<float> flat_w(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat_w.size(); ++i) {
        const u64 h = splitmix64(0x145D0001ULL + static_cast<u64>(i));
        flat_w[i] = (static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F) * 0.15F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat_w.data(), flat_w.size());

    BeliefSearchPool
        sp_ref(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 2, false);
    BeliefSearchPool
        sp_pk(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 2, true);
    if (sp_ref.packed_tok_pub() || !sp_pk.packed_tok_pub()) {
        std::fprintf(stderr, "FAIL[TEST 43]: BeliefSearchPool packed_tok_pub() getter mismatch\n");
        return false;
    }
    sp_ref.set_vgrp(vgrp);
    sp_pk.set_vgrp(vgrp);

    const std::size_t ref_tw_init = sp_ref.slot_bank(0).flat_pub.layout.total_words;
    const std::size_t pk_tw_init = sp_pk.slot_bank(0).flat_pub.layout.total_words;
    const double sp_ratio = static_cast<double>(ref_tw_init) / static_cast<double>(pk_tw_init);
    if (sp_ratio < 2.90 || sp_ratio > 3.05 ||
        sp_pk.slot_bank(0).flat_pub.flat_u32.count != pk_tw_init) {
        std::fprintf(
            stderr,
            "FAIL[TEST 43]: BeliefSearchPool total_words ratio=%.3f (ref=%zu pk=%zu)\n",
            sp_ratio,
            ref_tw_init,
            pk_tw_init
        );
        return false;
    }

    // Gather 4 mid-round roots with >= 3 legal discard candidates.
    MahCuTpuPool seed_p(tables_dir, 16, 1, 2, 0x145D1000ULL, 0, 16);
    seed_p.reset_cohort(0, false, true);
    std::vector<i32> s_acts(16, 0);
    for (int stp = 0; stp < 18; ++stp) {
        const auto& bf = seed_p.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            s_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((stp + g) % std::min(lc, 32))] : 0;
        }
        seed_p.step_and_encode(0, s_acts.data(), false, true, true);
    }
    std::vector<State> roots(kG);
    std::vector<i32> cands(kG * kM, -1);
    std::vector<u8> worlds(static_cast<std::size_t>(kG * kK) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(kG * kK), 1U);
    int found_g = 0;
    for (int g = 0; g < 16 && found_g < kG; ++g) {
        const State& st = seed_p.state(0, g);
        if (st.terminated) {
            continue;
        }
        std::vector<i32> legal_d;
        for (int a = 0; a < 34; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                legal_d.push_back(a);
            }
        }
        if (static_cast<int>(legal_d.size()) < kM) {
            continue;
        }
        roots[static_cast<std::size_t>(found_g)] = st;
        for (int mi = 0; mi < kM; ++mi) {
            cands[static_cast<std::size_t>(found_g * kM + mi)] =
                legal_d[static_cast<std::size_t>(mi)];
        }
        const auto sw = sample_conserved_worlds_b1_b2(
            sp_ref.tables(),
            st,
            nullptr,
            nullptr,
            kK,
            0x145D2000ULL + static_cast<u64>(found_g),
            1.35F,
            0,
            sp_ref.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(found_g * kK) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(kK) * 148U
        );
        ++found_g;
    }
    if (found_g != kG) {
        std::fprintf(stderr, "FAIL[TEST 43]: failed to gather %d roots\n", kG);
        return false;
    }

    const std::vector<int> s2_buckets = {16, 32, 64, 96, 128};
    sp_ref.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);
    sp_pk.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);

    auto load_pair = [&](u64 wave_seed) -> bool {
        Stage2WaveInput in{};
        in.root_states = roots.data();
        in.G = kG;
        in.m = kM;
        in.K = kK;
        in.worlds_g_k_4x37 = worlds.data();
        in.cand_actions_g_m = cands.data();
        in.world_valid_g_k = wvalid.data();
        in.wave_seed = wave_seed;
        in.payoff = kDefaultPayoffPl120;
        const int nr = sp_ref.load_stage2_wave(0, in, kCap, true);
        const int np = sp_pk.load_stage2_wave(0, in, kCap, true);
        if (nr != np || nr <= 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: load_stage2_wave mismatch nr=%d np=%d\n", nr, np);
            return false;
        }
        return verify_flat_pub_parity(
            sp_ref.pack_slot_flat_pub_u32(0, kCap),
            sp_pk.pack_slot_flat_pub_u32(0, kCap),
            kCap,
            false,
            "sp_ply0"
        );
    };

    if (!load_pair(0x145D3000ULL)) {
        return false;
    }

    // Exercise pack_slot_flat_pub_indexed_u32 shrinking dirty_maj (50 -> 11) + pack_slot_flat_boot_u32.
    {
        std::vector<i32> idx50(50);
        for (int i = 0; i < 50; ++i) {
            idx50[static_cast<std::size_t>(i)] = (i * 2) % kTotal;
        }
        if (!verify_flat_pub_parity(
                sp_ref.pack_slot_flat_pub_indexed_u32(0, idx50.data(), 50, 64),
                sp_pk.pack_slot_flat_pub_indexed_u32(0, idx50.data(), 50, 64),
                64,
                false,
                "sp_idx50"
            )) {
            return false;
        }
        std::vector<i32> idx11(11);
        for (int i = 0; i < 11; ++i) {
            idx11[static_cast<std::size_t>(i)] = i * 7;
        }
        if (!verify_flat_pub_parity(
                sp_ref.pack_slot_flat_pub_indexed_u32(0, idx11.data(), 11, 64),
                sp_pk.pack_slot_flat_pub_indexed_u32(0, idx11.data(), 11, 64),
                64,
                false,
                "sp_idx11_dirty_shrink"
            )) {
            return false;
        }
        sp_ref.encode_open_leaves_priv(0);
        sp_pk.encode_open_leaves_priv(0);
        const FlatBootBuffer& br = sp_ref.pack_slot_flat_boot_u32(0, 64);
        const FlatBootBuffer& bp = sp_pk.pack_slot_flat_boot_u32(0, 64);
        if (!bp.layout.packed_tok_pub ||
            bp.layout.tok_tile_u32.start != bp.layout.split_tail_u32()) {
            std::fprintf(stderr, "FAIL[TEST 43]: FlatBootBuffer packed layout mismatch\n");
            return false;
        }
        const auto* r_tok =
            reinterpret_cast<const u16*>(br.flat_u32.ptr + br.layout.tok_pub_u16.start);
        const auto* p_meta =
            reinterpret_cast<const u16*>(bp.flat_u32.ptr + bp.layout.tok_meta_u16.start);
        const u32* p_tile = bp.flat_u32.ptr + bp.layout.tok_tile_u32.start;
        u16 unp[kTpuTokenFloatsV72];
        for (int i = 0; i < 64; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            unpack_actor_tokens_v72_packed_ref(
                p_tile + iu * static_cast<std::size_t>(kTokTileU32Words),
                p_meta + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                unp,
                false
            );
            if (std::memcmp(
                    unp,
                    r_tok + iu * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43]: FlatBootBuffer tok_pub mismatch at %d\n", i);
                return false;
            }
        }
        if (std::memcmp(
                bp.flat_u32.ptr + bp.layout.priv_extra_u16.start,
                br.flat_u32.ptr + br.layout.priv_extra_u16.start,
                64U * 39U * 16U * sizeof(u16)
            ) != 0 ||
            std::memcmp(
                bp.flat_u32.ptr + bp.layout.ev_u32.start,
                br.flat_u32.ptr + br.layout.ev_u32.start,
                64U * static_cast<std::size_t>(br.layout.max_events) * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                bp.flat_u32.ptr + bp.layout.meta_i32.start,
                br.flat_u32.ptr + br.layout.meta_i32.start,
                128U * sizeof(u32)
            ) != 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: FlatBootBuffer priv/ev/meta mismatch\n");
            return false;
        }
    }

    std::vector<i32> sp_acts(static_cast<std::size_t>(kCap), 0);
    int sp_bucket_drops = 0;
    int sp_reloads = 0;
    for (int ply = 0; ply < 40; ++ply) {
        if (sp_ref.slot_bank(0).n_active <= 0) {
            ++sp_reloads;
            if (!load_pair(0x145D3000ULL + static_cast<u64>(sp_reloads) * 17ULL)) {
                return false;
            }
        }
        const auto& bkr = sp_ref.slot_bank(0);
        const int nc = bkr.n_compacted;
        const int prev_b = bkr.active_pub_bucket;
        const FlatPartBuffer* cur_fb =
            (bkr.cur_pub_buf != nullptr) ? bkr.cur_pub_buf : &bkr.flat_pub;
        const auto* lc_p = reinterpret_cast<const i32*>(
            cur_fb->flat_u32.ptr + cur_fb->layout.meta_i32.start +
            static_cast<std::size_t>(cur_fb->layout.b_maj)
        );
        for (int i = 0; i < nc; ++i) {
            const int lc = lc_p[static_cast<std::size_t>(i)];
            sp_acts[static_cast<std::size_t>(i)] = (lc > 0) ? ((ply * 3 + i) % lc) : 0;
        }
        const StepAndPackResult rr =
            sp_ref.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
        const StepAndPackResult rp =
            sp_pk.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
        if (rr.n_active != rp.n_active || rr.bucket != rp.bucket) {
            std::fprintf(
                stderr,
                "FAIL[TEST 43]: ply=%d step result mismatch (%d,%d) vs (%d,%d)\n",
                ply,
                rr.n_active,
                rr.bucket,
                rp.n_active,
                rp.bucket
            );
            return false;
        }
        if (rr.n_active > 0) {
            if (rr.bucket < prev_b) {
                ++sp_bucket_drops;
            }
            if (!verify_flat_pub_parity(
                    *rr.flat_buf,
                    *rp.flat_buf,
                    rr.bucket,
                    false,
                    "sp_ply_loop"
                )) {
                return false;
            }
        }
        const auto& bk_a = sp_ref.slot_bank(0);
        const auto& bk_b = sp_pk.slot_bank(0);
        if (std::memcmp(bk_a.active.ptr, bk_b.active.ptr, static_cast<std::size_t>(kCap)) != 0 ||
            std::memcmp(bk_a.latched.ptr, bk_b.latched.ptr, static_cast<std::size_t>(kCap)) != 0 ||
            std::memcmp(
                bk_a.leaf_util.ptr,
                bk_b.leaf_util.ptr,
                static_cast<std::size_t>(kCap) * sizeof(float)
            ) != 0 ||
            std::memcmp(
                bk_a.leaf_util4.ptr,
                bk_b.leaf_util4.ptr,
                static_cast<std::size_t>(kCap) * 4U * sizeof(float)
            ) != 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: ply=%d active/latched/leaf_util mismatch\n", ply);
            return false;
        }
    }

    // Wire v8 spot check on BeliefSearchPool (4 plies, verifying tok_ext in BF16 prefix).
    {
        BeliefSearchPool
            sp8_ref(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kTpuWireVersionV8, 1, false);
        BeliefSearchPool
            sp8_pk(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kTpuWireVersionV8, 1, true);
        sp8_ref.set_vgrp(vgrp);
        sp8_pk.set_vgrp(vgrp);
        sp8_ref.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);
        sp8_pk.configure_step_defaults(s2_buckets, kDefaultPayoffPl120);
        Stage2WaveInput in8{};
        in8.root_states = roots.data();
        in8.G = kG;
        in8.m = kM;
        in8.K = kK;
        in8.worlds_g_k_4x37 = worlds.data();
        in8.cand_actions_g_m = cands.data();
        in8.world_valid_g_k = wvalid.data();
        in8.wave_seed = 0x145D8000ULL;
        in8.payoff = kDefaultPayoffPl120;
        (void)sp8_ref.load_stage2_wave(0, in8, kCap, true);
        (void)sp8_pk.load_stage2_wave(0, in8, kCap, true);
        if (!verify_flat_pub_parity(
                sp8_ref.pack_slot_flat_pub_u32(0, kCap),
                sp8_pk.pack_slot_flat_pub_u32(0, kCap),
                kCap,
                true,
                "sp_v8_ply0"
            )) {
            return false;
        }
        for (int ply = 0; ply < 4 && sp8_ref.slot_bank(0).n_active > 0; ++ply) {
            const int nc = sp8_ref.slot_bank(0).n_compacted;
            std::fill_n(sp_acts.data(), static_cast<std::size_t>(nc), 0);
            const StepAndPackResult rr =
                sp8_ref.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
            const StepAndPackResult rp =
                sp8_pk.step_wave_and_pack_pub_fast(0, sp_acts.data(), nc, true, true, true);
            if (rr.n_active != rp.n_active || rr.bucket != rp.bucket) {
                std::fprintf(stderr, "FAIL[TEST 43]: v8 BeliefSearchPool step mismatch\n");
                return false;
            }
            if (rr.n_active > 0 &&
                !verify_flat_pub_parity(*rr.flat_buf, *rp.flat_buf, rr.bucket, true, "sp_v8")) {
                return false;
            }
        }
    }

    // 3. MahCuTpuPool packed_tok_pub=true vs false (wire_version=6, B=64, 20 steps, raw1_u32 split
    //    + TvHostRingBridge::capture_uniform_direct + raw_k staging + flat_part split + wire v8).
    constexpr int kB = 64;
    MahCuTpuPool p_ref(
        tables_dir,
        kB,
        2,
        4,
        0x145D4000ULL,
        0,
        16,
        true,
        1,
        true,
        false,
        kWireVersionV72,
        false
    );
    MahCuTpuPool p_pk(
        tables_dir,
        kB,
        2,
        4,
        0x145D4000ULL,
        0,
        16,
        true,
        1,
        true,
        false,
        kWireVersionV72,
        true
    );
    if (p_ref.packed_tok_pub() || !p_pk.packed_tok_pub()) {
        std::fprintf(stderr, "FAIL[TEST 43]: MahCuTpuPool packed_tok_pub() getter mismatch\n");
        return false;
    }
    p_ref.reset_cohort(0, true, true);
    p_pk.reset_cohort(0, true, true);
    p_ref.init_raw_k_staging(4, 1);
    p_pk.init_raw_k_staging(4, 1);

    const FlatRawKLayout& r1_ref = p_ref.buffers(0).raw1_layout;
    const FlatRawKLayout& r1_pk = p_pk.buffers(0).raw1_layout;
    const std::size_t r1_s_tail = r1_pk.split_tail_u32();
    if (!r1_pk.packed_tok_pub || r1_ref.packed_tok_pub || r1_pk.tok_meta_u16.start != 0U ||
        r1_pk.tok_meta_u16.end > r1_pk.priv_extra_u16.start ||
        r1_pk.priv_extra_u16.end > r1_s_tail || r1_pk.tok_tile_u32.start != r1_s_tail ||
        r1_pk.tok_tile_u32.end > r1_pk.events_u32.start ||
        r1_pk.b1_cd1_u8.start < r1_pk.legal_counts.end ||
        r1_pk.lean_total_words() > r1_pk.actor_seat.start ||
        r1_pk.tok_meta_u16.end * 7U > r1_ref.tok_pub_pad128_u16.end) {
        std::fprintf(
            stderr,
            "FAIL[TEST 43]: raw1_layout split/lean/compression invariant failed "
            "(ref_tw=%zu pk_tw=%zu s_tail=%zu meta_end=%zu tile_start=%zu)\n",
            r1_ref.total_words,
            r1_pk.total_words,
            r1_s_tail,
            r1_pk.tok_meta_u16.end,
            r1_pk.tok_tile_u32.start
        );
        return false;
    }

    auto verify_raw_flat_parity = [](const u32* raw_ref,
                                     const FlatRawKLayout& Lr,
                                     const u32* raw_pk,
                                     const FlatRawKLayout& Lp,
                                     int n_rows,
                                     bool check_ext,
                                     const char* tag) -> bool {
        const std::size_t s_tail = Lp.split_tail_u32();
        const auto* bf16_pk = reinterpret_cast<const u16*>(raw_pk);
        const u32* tail_pk = raw_pk + s_tail;
        const auto* ref_tok = reinterpret_cast<const u16*>(raw_ref + Lr.tok_pub_pad128_u16.start);
        const std::size_t evu = static_cast<std::size_t>(Lr.max_events);
        const std::size_t meta_bf_off = Lp.tok_meta_u16.start * 2U;
        const std::size_t priv_bf_off = Lp.priv_extra_u16.start * 2U;
        const std::size_t ext_bf_off = Lp.tok_ext_u16.start * 2U;
        const std::size_t tile_t_off = Lp.tok_tile_u32.start - s_tail;
        const std::size_t ev_t_off = Lp.events_u32.start - s_tail;
        const std::size_t el_t_off = Lp.event_lens.start - s_tail;
        const std::size_t db_t_off = Lp.desc_bk.start - s_tail;
        const std::size_t lc_t_off = Lp.legal_counts.start - s_tail;
        const std::size_t b1_t_off = Lp.b1_cd1_u8.start - s_tail;
        const std::size_t b2w_t_off = Lp.b2_wait_u32.start - s_tail;
        const std::size_t b2d_t_off = Lp.b2_danger_u32.start - s_tail;
        const std::size_t seat_t_off = Lp.actor_seat.start - s_tail;

        u16 unpacked[kTpuTokenFloatsV72];
        for (int g = 0; g < n_rows; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            unpack_actor_tokens_v72_packed_ref(
                tail_pk + tile_t_off + gu * static_cast<std::size_t>(kTokTileU32Words),
                bf16_pk + meta_bf_off + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                unpacked,
                false
            );
            if (std::memcmp(
                    unpacked,
                    ref_tok + gu * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_pub mismatch row=%d\n", tag, g);
                return false;
            }
            if (std::memcmp(
                    bf16_pk + priv_bf_off + gu * 39U * 16U,
                    reinterpret_cast<const u16*>(raw_ref + Lr.priv_extra_u16.start) +
                        gu * 39U * 16U,
                    39U * 16U * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: priv_extra mismatch row=%d\n", tag, g);
                return false;
            }
            if (check_ext &&
                std::memcmp(
                    bf16_pk + ext_bf_off + gu * static_cast<std::size_t>(kTpuTokExtFloatsV8),
                    reinterpret_cast<const u16*>(raw_ref + Lr.tok_ext_u16.start) +
                        gu * static_cast<std::size_t>(kTpuTokExtFloatsV8),
                    static_cast<std::size_t>(kTpuTokExtFloatsV8) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tok_ext mismatch row=%d\n", tag, g);
                return false;
            }
            if (std::memcmp(
                    tail_pk + ev_t_off + gu * evu,
                    raw_ref + Lr.events_u32.start + gu * evu,
                    evu * sizeof(u32)
                ) != 0 ||
                tail_pk[el_t_off + gu] != raw_ref[Lr.event_lens.start + gu] ||
                std::memcmp(
                    tail_pk + db_t_off + gu * 32U * 4U,
                    raw_ref + Lr.desc_bk.start + gu * 32U * 4U,
                    32U * 16U
                ) != 0 ||
                tail_pk[lc_t_off + gu] != raw_ref[Lr.legal_counts.start + gu] ||
                std::memcmp(
                    tail_pk + b1_t_off + gu * 37U,
                    raw_ref + Lr.b1_cd1_u8.start + gu * 37U,
                    4U * 37U
                ) != 0 ||
                std::memcmp(
                    tail_pk + b2w_t_off + gu * 6U,
                    raw_ref + Lr.b2_wait_u32.start + gu * 6U,
                    6U * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    tail_pk + b2d_t_off + gu * 6U,
                    raw_ref + Lr.b2_danger_u32.start + gu * 6U,
                    6U * sizeof(u32)
                ) != 0 ||
                tail_pk[seat_t_off + gu] != raw_ref[Lr.actor_seat.start + gu]) {
                std::fprintf(stderr, "FAIL[TEST 43 %s]: tail fields mismatch row=%d\n", tag, g);
                return false;
            }
        }
        return true;
    };

    // Pending pools for TvHostRingBridge::capture_uniform_direct 0-bit parity.
    constexpr int kTvCap = 512;

    struct TvPoolStore {
        std::vector<u16> tok_pub;
        std::vector<u16> priv_extra;
        std::vector<u32> events;
        std::vector<i32> event_lens;
        std::vector<i8> ch_desc;
        std::vector<i8> seat;
        std::vector<float> weight;
        std::vector<float> u4;
        TvPendingPoolPointers ptrs{};

        void init(int cap, int mev) {
            const auto cu = static_cast<std::size_t>(cap);
            tok_pub.assign(cu * static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            priv_extra.assign(cu * 39U * 16U, 0U);
            events.assign(cu * static_cast<std::size_t>(mev), 0U);
            event_lens.assign(cu, 0);
            ch_desc.assign(cu * 16U, 0);
            seat.assign(cu, 0);
            weight.assign(cu, 0.0F);
            u4.assign(cu * 4U, 0.0F);
            ptrs.cap = cap;
            ptrs.max_events = mev;
            ptrs.tok_pub = tok_pub.data();
            ptrs.priv_extra = priv_extra.data();
            ptrs.events = events.data();
            ptrs.event_lens = event_lens.data();
            ptrs.ch_desc = ch_desc.data();
            ptrs.seat = seat.data();
            ptrs.weight = weight.data();
            ptrs.u4 = u4.data();
        }
    };

    TvPoolStore store_ref;
    TvPoolStore store_pk;
    store_ref.init(kTvCap, kMaxEventsV72);
    store_pk.init(kTvCap, kMaxEventsV72);
    TvHostRingBridge tv_ref;
    TvHostRingBridge tv_pk;
    tv_ref.bind_pending_pool(store_ref.ptrs);
    tv_pk.bind_pending_pool(store_pk.ptrs);

    std::vector<i32> free_slots(static_cast<std::size_t>(kTvCap));
    for (int i = 0; i < kTvCap; ++i) {
        free_slots[static_cast<std::size_t>(i)] = i;
    }
    int free_head = 0;
    int total_tv_captured = 0;
    std::vector<i32> ch_local(kB, 0);
    std::vector<i32> step_acts(kB, 0);
    std::vector<i32> out_gids_ref(kB, -1);
    std::vector<i32> out_gids_pk(kB, -1);
    std::vector<i32> out_slots_ref(kB, -1);
    std::vector<i32> out_slots_pk(kB, -1);

    for (int step = 0; step < 20; ++step) {
        const auto& bfr = p_ref.buffers(0);
        const auto& bfp = p_pk.buffers(0);
        if (!verify_raw_flat_parity(
                bfr.raw1_u32.ptr,
                bfr.raw1_layout,
                bfp.raw1_u32.ptr,
                bfp.raw1_layout,
                kB,
                false,
                "pool_raw1"
            )) {
            return false;
        }
        if (std::memcmp(bfr.tv_weight_f32.ptr, bfp.tv_weight_f32.ptr, kB * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL[TEST 43]: step=%d tv_weight_f32 mismatch\n", step);
            return false;
        }
        for (int g = 0; g < kB; ++g) {
            const int lc = bfr.legal_counts.ptr[g];
            const int ch = (lc > 0) ? ((step * 5 + g) % std::min(lc, 32)) : 0;
            ch_local[static_cast<std::size_t>(g)] = ch;
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bfr.cand_action_id_bk.ptr[g * 32 + ch] : 0;
        }
        if (step < 4) {
            p_ref.stage_raw_tick(0, 0, step, 4, false);
            p_pk.stage_raw_tick(0, 0, step, 4, false);
        }
        const int n_free = kTvCap - free_head;
        if (n_free >= kB) {
            TvDirectCaptureArgs ca_r{};
            ca_r.cohort = 0;
            ca_r.c_tv = 0.20F;
            ca_r.p_calib = 0.20F;
            ca_r.crn_group = 1;
            ca_r.total_lanes = kB;
            ca_r.step_seed = 0x145D6000ULL + static_cast<u64>(step);
            ca_r.ch_local = ch_local.data();
            ca_r.free_slots = free_slots.data() + free_head;
            ca_r.n_free_avail = n_free;
            ca_r.out_gids = out_gids_ref.data();
            ca_r.out_used_slots = out_slots_ref.data();
            ca_r.out_cap = kB;
            TvDirectCaptureArgs ca_p = ca_r;
            ca_p.out_gids = out_gids_pk.data();
            ca_p.out_used_slots = out_slots_pk.data();
            const int nr = ((step & 1) == 0) ? tv_ref.capture_uniform_direct(p_ref, ca_r)
                                             : tv_ref.capture_direct(p_ref, ca_r);
            const int np = ((step & 1) == 0) ? tv_pk.capture_uniform_direct(p_pk, ca_p)
                                             : tv_pk.capture_direct(p_pk, ca_p);
            if (nr != np || nr < 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 43]: step=%d TV capture count mismatch nr=%d np=%d\n",
                    step,
                    nr,
                    np
                );
                return false;
            }
            if (nr > 0 &&
                (std::memcmp(
                     out_gids_ref.data(),
                     out_gids_pk.data(),
                     static_cast<std::size_t>(nr) * sizeof(i32)
                 ) != 0 ||
                 std::memcmp(
                     out_slots_ref.data(),
                     out_slots_pk.data(),
                     static_cast<std::size_t>(nr) * sizeof(i32)
                 ) != 0)) {
                std::fprintf(stderr, "FAIL[TEST 43]: step=%d TV gids/slots mismatch\n", step);
                return false;
            }
            free_head += nr;
            total_tv_captured += nr;
        }
        p_ref.step_and_encode(0, step_acts.data(), true, true, true);
        p_pk.step_and_encode(0, step_acts.data(), true, true, true);
    }

    if (total_tv_captured <= 0 || store_ref.tok_pub != store_pk.tok_pub ||
        store_ref.priv_extra != store_pk.priv_extra || store_ref.events != store_pk.events ||
        store_ref.event_lens != store_pk.event_lens || store_ref.ch_desc != store_pk.ch_desc ||
        store_ref.seat != store_pk.seat || store_ref.weight != store_pk.weight ||
        store_ref.u4 != store_pk.u4) {
        std::fprintf(
            stderr,
            "FAIL[TEST 43]: TvHostRingBridge pending pool bit mismatch (captured=%d)\n",
            total_tv_captured
        );
        return false;
    }

    // Verify 4-tick staged raw_k_buffer(0) bit-exact parity.
    if (!verify_raw_flat_parity(
            p_ref.raw_k_buffer(0).flat_u32.ptr,
            p_ref.raw_k_buffer(0).layout,
            p_pk.raw_k_buffer(0).flat_u32.ptr,
            p_pk.raw_k_buffer(0).layout,
            4 * kB,
            false,
            "pool_raw_k4"
        )) {
        return false;
    }

    // Verify 2-bucket league step_encode_and_pack_flat_split works identically on packed pool.
    {
        std::vector<u8> seat_min(kB, 0U);
        for (int g = 0; g < kB; ++g) {
            seat_min[static_cast<std::size_t>(g)] = ((g & 3) == 0) ? 1U : 0U;
        }
        const auto& bfr = p_ref.buffers(0);
        for (int g = 0; g < kB; ++g) {
            const int lc = bfr.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bfr.cand_action_id_bk.ptr[g * 32] : 0;
        }
        const StepEncodeOpts opts{true, true, true, false, false, true, false};
        const StepPackFlatSplitResult sr = p_ref.step_encode_and_pack_flat_split(
            0,
            step_acts.data(),
            seat_min.data(),
            false,
            56,
            24,
            opts
        );
        const StepPackFlatSplitResult sp = p_pk.step_encode_and_pack_flat_split(
            0,
            step_acts.data(),
            seat_min.data(),
            false,
            56,
            24,
            opts
        );
        if (sr.actual_tc != sp.actual_tc || sr.view.fb->last_n_maj != sp.view.fb->last_n_maj ||
            sr.view.fb->last_n_min != sp.view.fb->last_n_min ||
            !sp.view.fb->layout.packed_tok_pub ||
            sp.view.bf16_u16_len != sp.view.fb->layout.split_tail_u32() * 2U) {
            std::fprintf(stderr, "FAIL[TEST 43]: 2-bucket league packed split metadata mismatch\n");
            return false;
        }
        const auto& Lr = sr.view.fb->layout;
        const auto& Lp = sp.view.fb->layout;
        const u32* br = sr.view.fb->flat_u32.ptr;
        const u32* bp = sp.view.fb->flat_u32.ptr;
        u16 unp[kTpuTokenFloatsV72];
        for (int j = 0; j < 56; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            unpack_actor_tokens_v72_packed_ref(
                bp + Lp.maj_tok_tile_u32.start + ju * static_cast<std::size_t>(kTokTileU32Words),
                reinterpret_cast<const u16*>(bp + Lp.maj_tok_meta_u16.start) +
                    ju * static_cast<std::size_t>(kTokMetaU16Elems),
                unp,
                false
            );
            if (std::memcmp(
                    unp,
                    reinterpret_cast<const u16*>(br + Lr.maj_tok_u16.start) + ju * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43]: league maj packed mismatch j=%d\n", j);
                return false;
            }
        }
        for (int j = 0; j < 24; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            unpack_actor_tokens_v72_packed_ref(
                bp + Lp.min_tok_tile_u32.start + ju * static_cast<std::size_t>(kTokTileU32Words),
                reinterpret_cast<const u16*>(bp + Lp.min_tok_meta_u16.start) +
                    ju * static_cast<std::size_t>(kTokMetaU16Elems),
                unp,
                false
            );
            if (std::memcmp(
                    unp,
                    reinterpret_cast<const u16*>(br + Lr.min_tok_u16.start) + ju * 39U * 128U,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 43]: league min packed mismatch j=%d\n", j);
                return false;
            }
        }
    }

    // Wire v8 spot check on MahCuTpuPool (4 steps, verifying tok_ext in BF16 prefix).
    {
        MahCuTpuPool p8_ref(
            tables_dir,
            16,
            1,
            2,
            0x145D9000ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kTpuWireVersionV8,
            false
        );
        MahCuTpuPool p8_pk(
            tables_dir,
            16,
            1,
            2,
            0x145D9000ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kTpuWireVersionV8,
            true
        );
        p8_ref.reset_cohort(0, true, true);
        p8_pk.reset_cohort(0, true, true);
        if (p8_pk.buffers(0).raw1_layout.tok_ext_u16.end >
            p8_pk.buffers(0).raw1_layout.split_tail_u32()) {
            std::fprintf(stderr, "FAIL[TEST 43]: v8 tok_ext_u16 crossed split_tail_u32\n");
            return false;
        }
        std::vector<i32> a8(16, 0);
        for (int stp = 0; stp < 4; ++stp) {
            if (!verify_raw_flat_parity(
                    p8_ref.buffers(0).raw1_u32.ptr,
                    p8_ref.buffers(0).raw1_layout,
                    p8_pk.buffers(0).raw1_u32.ptr,
                    p8_pk.buffers(0).raw1_layout,
                    16,
                    true,
                    "pool_v8"
                )) {
                return false;
            }
            const auto& bf = p8_ref.buffers(0);
            for (int g = 0; g < 16; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                a8[static_cast<std::size_t>(g)] = (lc > 0)
                    ? bf.cand_action_id_bk.ptr[g * 32 + ((stp + g) % std::min(lc, 32))]
                    : 0;
            }
            p8_ref.step_and_encode(0, a8.data(), true, true, true);
            p8_pk.step_and_encode(0, a8.data(), true, true, true);
        }
    }

    std::printf(
        "[TEST 43] Wave-145D packed_tok_pub wiring OK: "
        "BeliefSearchPool(40p, 0-bit, tw=%zu->%zu %.2fx, bdrops=%d, v6+v8+boot+idx) + "
        "MahCuTpuPool(B=64x20, 0-bit raw1+rawK4+league+v8, tw=%zu->%zu, TV_captured=%d 0-bit)\n",
        ref_tw_init,
        pk_tw_init,
        sp_ratio,
        sp_bucket_drops,
        r1_ref.total_words,
        r1_pk.total_words,
        total_tv_captured
    );
    return true;
}

bool test_wave146f_packed_tv_bridge(const std::string& tables_dir) {
    struct TvPendingStore {
        int cap = 0;
        int mev = 0;
        bool packed = false;
        bool with_ext = false;
        std::vector<u16> tok_pub;
        std::vector<u32> tok_tile;
        std::vector<u16> tok_meta;
        std::vector<u16> priv_extra;
        std::vector<u32> events;
        std::vector<i32> event_lens;
        std::vector<i8> ch_desc;
        std::vector<i8> seat;
        std::vector<float> weight;
        std::vector<float> u4;
        std::vector<u16> tok_ext;

        void init(int c, int max_ev, bool is_packed, bool has_ext, u8 fill_byte = 0U) {
            cap = c;
            mev = max_ev;
            packed = is_packed;
            with_ext = has_ext;
            const auto cu = static_cast<std::size_t>(c);
            tok_pub.assign(
                is_packed ? 0U : (cu * static_cast<std::size_t>(kTpuTokenFloatsV72)),
                0U
            );
            tok_tile.assign(is_packed ? (cu * static_cast<std::size_t>(kTokTileU32Words)) : 0U, 0U);
            tok_meta.assign(is_packed ? (cu * static_cast<std::size_t>(kTokMetaU16Elems)) : 0U, 0U);
            priv_extra.assign(cu * 39U * 16U, 0U);
            events.assign(cu * static_cast<std::size_t>(max_ev), 0U);
            event_lens.assign(cu, 0);
            ch_desc.assign(cu * 16U, 0);
            seat.assign(cu, 0);
            weight.assign(cu, 0.0F);
            u4.assign(cu * 4U, 0.0F);
            tok_ext.assign(has_ext ? (cu * static_cast<std::size_t>(kTpuTokExtFloatsV73)) : 0U, 0U);
            if (fill_byte != 0U) {
                auto fill_vec = [fill_byte](auto& v) {
                    if (!v.empty()) {
                        std::memset(v.data(), fill_byte, v.size() * sizeof(v[0]));
                    }
                };
                fill_vec(tok_pub);
                fill_vec(tok_tile);
                fill_vec(tok_meta);
                fill_vec(priv_extra);
                fill_vec(events);
                fill_vec(event_lens);
                fill_vec(ch_desc);
                fill_vec(seat);
                fill_vec(weight);
                fill_vec(u4);
                fill_vec(tok_ext);
            }
        }

        void grow(int new_cap) {
            if (new_cap <= cap) {
                return;
            }
            const auto nu = static_cast<std::size_t>(new_cap);
            if (packed) {
                tok_tile.resize(nu * static_cast<std::size_t>(kTokTileU32Words), 0U);
                tok_meta.resize(nu * static_cast<std::size_t>(kTokMetaU16Elems), 0U);
            } else {
                tok_pub.resize(nu * static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            }
            priv_extra.resize(nu * 39U * 16U, 0U);
            events.resize(nu * static_cast<std::size_t>(mev), 0U);
            event_lens.resize(nu, 0);
            ch_desc.resize(nu * 16U, 0);
            seat.resize(nu, 0);
            weight.resize(nu, 0.0F);
            u4.resize(nu * 4U, 0.0F);
            if (with_ext) {
                tok_ext.resize(nu * static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            }
            cap = new_cap;
        }

        TvPendingPoolPointers ptrs() noexcept {
            TvPendingPoolPointers p{};
            p.cap = cap;
            p.max_events = mev;
            p.tok_pub = packed ? nullptr : tok_pub.data();
            p.tok_tile_u32 = packed ? tok_tile.data() : nullptr;
            p.tok_meta_u16 = packed ? tok_meta.data() : nullptr;
            p.packed_tok_pub = packed;
            p.priv_extra = priv_extra.data();
            p.events = events.data();
            p.event_lens = event_lens.data();
            p.ch_desc = ch_desc.data();
            p.seat = seat.data();
            p.weight = weight.data();
            p.u4 = u4.data();
            p.tok_ext = with_ext ? tok_ext.data() : nullptr;
            return p;
        }
    };

    struct TvRingStore {
        int cap = 0;
        int mev = 0;
        bool packed = false;
        bool with_ext = false;
        std::vector<u16> tok_pub;
        std::vector<u32> tok_tile;
        std::vector<u16> tok_meta;
        std::vector<u16> priv_extra;
        std::vector<u32> events;
        std::vector<i32> event_lens;
        std::vector<i8> ch_desc;
        std::vector<float> ret;
        std::vector<float> rk4;
        std::vector<i8> seat;
        std::vector<i8> rank4;
        std::vector<float> weight;
        std::vector<float> u4;
        std::vector<u16> tok_ext;

        void init(int c, int max_ev, bool is_packed, bool has_ext) {
            cap = c;
            mev = max_ev;
            packed = is_packed;
            with_ext = has_ext;
            const auto cu = static_cast<std::size_t>(c);
            tok_pub.assign(
                is_packed ? 0U : (cu * static_cast<std::size_t>(kTpuTokenFloatsV72)),
                0U
            );
            tok_tile.assign(is_packed ? (cu * static_cast<std::size_t>(kTokTileU32Words)) : 0U, 0U);
            tok_meta.assign(is_packed ? (cu * static_cast<std::size_t>(kTokMetaU16Elems)) : 0U, 0U);
            priv_extra.assign(cu * 39U * 16U, 0U);
            events.assign(cu * static_cast<std::size_t>(max_ev), 0U);
            event_lens.assign(cu, 0);
            ch_desc.assign(cu * 16U, 0);
            ret.assign(cu, 0.0F);
            rk4.assign(cu * 16U, 0.0F);
            seat.assign(cu, 0);
            rank4.assign(cu * 4U, 0);
            weight.assign(cu, 0.0F);
            u4.assign(cu * 4U, 0.0F);
            tok_ext.assign(has_ext ? (cu * static_cast<std::size_t>(kTpuTokExtFloatsV73)) : 0U, 0U);
        }

        TvVerifiedRingPointers ptrs() noexcept {
            TvVerifiedRingPointers r{};
            r.cap = cap;
            r.max_events = mev;
            r.tok_pub = packed ? nullptr : tok_pub.data();
            r.tok_tile_u32 = packed ? tok_tile.data() : nullptr;
            r.tok_meta_u16 = packed ? tok_meta.data() : nullptr;
            r.packed_tok_pub = packed;
            r.priv_extra = priv_extra.data();
            r.events = events.data();
            r.event_lens = event_lens.data();
            r.ch_desc = ch_desc.data();
            r.ret = ret.data();
            r.rk4 = rk4.data();
            r.seat = seat.data();
            r.rank4 = rank4.data();
            r.weight = weight.data();
            r.u4 = u4.data();
            r.tok_ext = with_ext ? tok_ext.data() : nullptr;
            return r;
        }
    };

    auto verify_ring_parity =
        [](const TvRingStore& unp, const TvRingStore& pk, const char* tag) -> bool {
        if (unp.cap != pk.cap || unp.mev != pk.mev || unp.priv_extra != pk.priv_extra ||
            unp.events != pk.events || unp.event_lens != pk.event_lens ||
            unp.ch_desc != pk.ch_desc || unp.ret != pk.ret || unp.rk4 != pk.rk4 ||
            unp.seat != pk.seat || unp.rank4 != pk.rank4 || unp.weight != pk.weight ||
            unp.u4 != pk.u4 || unp.tok_ext != pk.tok_ext) {
            std::fprintf(
                stderr,
                "FAIL[TEST 44 %s]: verified ring metadata/payload mismatch\n",
                tag
            );
            return false;
        }
        u16 dec[kTpuTokenFloatsV72];
        for (int i = 0; i < pk.cap; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            unpack_actor_tokens_v72_packed_ref(
                pk.tok_tile.data() + iu * static_cast<std::size_t>(kTokTileU32Words),
                pk.tok_meta.data() + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                dec,
                false
            );
            if (std::memcmp(
                    dec,
                    unp.tok_pub.data() + iu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[TEST 44 %s]: tok_pub unpack mismatch at %d\n", tag, i);
                return false;
            }
        }
        return true;
    };

    // 1. Packed-to-packed TvHostRingBridge 0-bit parity on BOTH wire_version=6 and wire_version=8.
    constexpr int kB = 64;
    const std::array<int, 2> wire_versions = {kWireVersionV72, kTpuWireVersionV8};
    const float mu_table[3 * 4] = {
        0.75F,
        5.0F / 12.0F,
        -1.0F / 12.0F,
        -13.0F / 12.0F,
        1.00F,
        0.25F,
        -0.25F,
        -1.00F,
        0.60F,
        0.30F,
        0.00F,
        -0.90F,
    };
    std::vector<i32> u4_seat_prof(static_cast<std::size_t>(kB) * 4U, 0);
    for (int g = 0; g < kB; ++g) {
        for (int s = 0; s < 4; ++s) {
            u4_seat_prof[static_cast<std::size_t>(g * 4 + s)] = (g + s) % 3;
        }
    }

    int total_v6_cap = 0;
    int total_v8_cap = 0;
    for (const int wv : wire_versions) {
        const bool has_ext = wire_has_tok_ext(wv);
        const int mev = max_events_for_wire(wv);
        const u64 seed = 0x146F0000ULL + static_cast<u64>(wv) * 97ULL;
        MahCuTpuPool p_ref(tables_dir, kB, 1, 4, seed, 0, 16, true, 1, true, false, wv, false);
        MahCuTpuPool p_pk(tables_dir, kB, 1, 4, seed, 0, 16, true, 1, true, false, wv, true);
        p_ref.reset_cohort(0, true, true);
        p_pk.reset_cohort(0, true, true);

        // Advance 2 ticks so rivers, melds, and v8 tok_ext have rich non-zero features.
        std::vector<i32> warm_acts(kB, 0);
        for (int w = 0; w < 2; ++w) {
            const auto& bf = p_ref.buffers(0);
            for (int g = 0; g < kB; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                warm_acts[static_cast<std::size_t>(g)] =
                    (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((w + g) % std::min(lc, 32))] : 0;
            }
            p_ref.step_and_encode(0, warm_acts.data(), true, true, true);
            p_pk.step_and_encode(0, warm_acts.data(), true, true, true);
        }

        // 1a. Verify -1 exhaustion returns cleanly with ZERO partial mutations, then grow+rebind.
        TvPendingStore pend_pk;
        TvPendingStore pend_unp;
        pend_pk.init(64, mev, true, has_ext, 0xA5U);
        TvPendingStore pend_pk_snap = pend_pk;
        pend_unp.init(256, mev, false, has_ext, 0U);

        TvRingStore v_pk;
        TvRingStore u_pk;
        TvRingStore v_unp;
        TvRingStore u_unp;
        constexpr int kVCap = 24;
        constexpr int kUCap = 16;
        v_pk.init(kVCap, mev, true, has_ext);
        u_pk.init(kUCap, mev, true, has_ext);
        v_unp.init(kVCap, mev, false, has_ext);
        u_unp.init(kUCap, mev, false, has_ext);

        TvHostRingBridge br_pk;
        TvHostRingBridge br_unp;
        if (br_pk.is_packed_tok_pub() || br_unp.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44]: unbound bridge reported is_packed_tok_pub=true\n");
            return false;
        }
        br_pk.bind_pending_pool(pend_pk.ptrs());
        br_pk.bind_verified_rings(v_pk.ptrs(), u_pk.ptrs());
        br_unp.bind_pending_pool(pend_unp.ptrs());
        br_unp.bind_verified_rings(v_unp.ptrs(), u_unp.ptrs());
        if (!br_pk.is_packed_tok_pub() || br_unp.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44]: is_packed_tok_pub() state mismatch\n");
            return false;
        }

        std::vector<i32> ch_local(kB, 0);
        {
            const auto& bf = p_ref.buffers(0);
            for (int g = 0; g < kB; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                ch_local[static_cast<std::size_t>(g)] = (lc > 0) ? (g % std::min(lc, 32)) : 0;
            }
        }
        std::vector<i32> tiny_free = {3};
        std::vector<i32> out_gids_pk(kB, -1);
        std::vector<i32> out_slots_pk(kB, -1);
        TvDirectCaptureArgs exh_args{};
        exh_args.cohort = 0;
        exh_args.c_tv = 0.50F;
        exh_args.p_calib = 0.50F;
        exh_args.crn_group = 1;
        exh_args.total_lanes = kB;
        exh_args.step_seed = 0x146F1000ULL + static_cast<u64>(wv);
        exh_args.ch_local = ch_local.data();
        exh_args.free_slots = tiny_free.data();
        exh_args.n_free_avail = 1;
        exh_args.out_gids = out_gids_pk.data();
        exh_args.out_used_slots = out_slots_pk.data();
        exh_args.out_cap = kB;
        exh_args.u4_seat_prof = u4_seat_prof.data();
        exh_args.mu_u4_table = mu_table;
        exh_args.mu_k = 3;
        const int exh_rc = br_pk.capture_uniform_direct(p_pk, exh_args);
        if (exh_rc != -1 || pend_pk.tok_tile != pend_pk_snap.tok_tile ||
            pend_pk.tok_meta != pend_pk_snap.tok_meta ||
            pend_pk.priv_extra != pend_pk_snap.priv_extra ||
            pend_pk.events != pend_pk_snap.events ||
            pend_pk.event_lens != pend_pk_snap.event_lens ||
            pend_pk.ch_desc != pend_pk_snap.ch_desc || pend_pk.seat != pend_pk_snap.seat ||
            pend_pk.weight != pend_pk_snap.weight || pend_pk.u4 != pend_pk_snap.u4 ||
            pend_pk.tok_ext != pend_pk_snap.tok_ext) {
            std::fprintf(
                stderr,
                "FAIL[TEST 44 wv=%d]: exhaustion rc=%d or mutated pending pool!\n",
                wv,
                exh_rc
            );
            return false;
        }

        // Grow + rebind pending pool cleanly to 256 slots (zero-initialized).
        pend_pk.init(64, mev, true, has_ext, 0U);
        pend_pk.grow(256);
        br_pk.bind_pending_pool(pend_pk.ptrs());
        if (br_pk.pool_cap() != 256 || !br_pk.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44 wv=%d]: grow+rebind failed\n", wv);
            return false;
        }

        // 1b. Run 6 steps capturing into both bridges + comparing vs select_tv_uniform_into.
        std::vector<i32> free_slots(256);
        for (int i = 0; i < 256; ++i) {
            free_slots[static_cast<std::size_t>(i)] = i;
        }
        int free_head = 0;
        std::vector<i32> all_slots;
        std::vector<i32> out_gids_unp(kB, -1);
        std::vector<i32> out_slots_unp(kB, -1);
        std::vector<i32> step_acts(kB, 0);

        std::vector<i32> sel_gid(kB, -1);
        std::vector<u32> sel_tile(static_cast<std::size_t>(kB * kTokTileU32Words), 0U);
        std::vector<u16> sel_meta(static_cast<std::size_t>(kB * kTokMetaU16Elems), 0U);
        std::vector<u16> sel_priv(static_cast<std::size_t>(kB * 39 * 16), 0U);
        std::vector<u32> sel_ev(static_cast<std::size_t>(kB * mev), 0U);
        std::vector<i32> sel_el(kB, 0);
        std::vector<i8> sel_desc(static_cast<std::size_t>(kB * 16), 0);
        std::vector<i8> sel_seat(kB, 0);
        std::vector<float> sel_w(kB, 0.0F);
        std::vector<u16> sel_ext(
            has_ext ? static_cast<std::size_t>(kB * kTpuTokExtFloatsV73) : 0U,
            0U
        );

        for (int step = 0; step < 6; ++step) {
            const auto& bf = p_ref.buffers(0);
            for (int g = 0; g < kB; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                const int ch = (lc > 0) ? ((step * 3 + g) % std::min(lc, 32)) : 0;
                ch_local[static_cast<std::size_t>(g)] = ch;
                step_acts[static_cast<std::size_t>(g)] =
                    (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ch] : 0;
            }
            const u64 sseed = 0x146F2000ULL + static_cast<u64>(wv * 100 + step);
            TvDirectCaptureArgs ca_pk{};
            ca_pk.cohort = 0;
            ca_pk.c_tv = 0.25F;
            ca_pk.p_calib = 0.25F;
            ca_pk.crn_group = 1;
            ca_pk.total_lanes = kB;
            ca_pk.step_seed = sseed;
            ca_pk.ch_local = ch_local.data();
            ca_pk.free_slots = free_slots.data() + free_head;
            ca_pk.n_free_avail = 256 - free_head;
            ca_pk.out_gids = out_gids_pk.data();
            ca_pk.out_used_slots = out_slots_pk.data();
            ca_pk.out_cap = kB;
            ca_pk.u4_seat_prof = u4_seat_prof.data();
            ca_pk.mu_u4_table = mu_table;
            ca_pk.mu_k = 3;
            TvDirectCaptureArgs ca_unp = ca_pk;
            ca_unp.out_gids = out_gids_unp.data();
            ca_unp.out_used_slots = out_slots_unp.data();

            const int n_pk = br_pk.capture_uniform_direct(p_pk, ca_pk);
            const int n_unp = br_unp.capture_uniform_direct(p_ref, ca_unp);

            TvCaptureParams sp_prm{};
            sp_prm.c_tv = 0.25F;
            sp_prm.p_calib = 0.25F;
            sp_prm.crn_group = 1;
            sp_prm.total_lanes = kB;
            sp_prm.step_seed = sseed;
            TvCaptureOutBufs sp_out{};
            sp_out.capacity = kB;
            sp_out.out_game_id = sel_gid.data();
            sp_out.ch_local = ch_local.data();
            sp_out.out_tok_tile_u32 = sel_tile.data();
            sp_out.out_tok_meta_u16 = sel_meta.data();
            sp_out.out_priv_extra = sel_priv.data();
            sp_out.out_events = sel_ev.data();
            sp_out.out_event_lens = sel_el.data();
            sp_out.out_ch_desc = sel_desc.data();
            sp_out.out_seat_i8 = sel_seat.data();
            sp_out.out_weight = sel_w.data();
            sp_out.out_tok_ext = has_ext ? sel_ext.data() : nullptr;
            const int n_sel = p_pk.select_tv_uniform_into(0, sp_prm, sp_out);

            if (n_pk != n_unp || n_pk != n_sel || n_pk < 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 44 wv=%d step=%d]: count mismatch pk=%d unp=%d sel=%d\n",
                    wv,
                    step,
                    n_pk,
                    n_unp,
                    n_sel
                );
                return false;
            }
            u16 dec[kTpuTokenFloatsV72];
            for (int k = 0; k < n_pk; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                const auto su = static_cast<std::size_t>(out_slots_pk[ku]);
                if (out_gids_pk[ku] != out_gids_unp[ku] || out_gids_pk[ku] != sel_gid[ku] ||
                    out_slots_pk[ku] != out_slots_unp[ku]) {
                    std::fprintf(stderr, "FAIL[TEST 44 wv=%d]: gid/slot mismatch\n", wv);
                    return false;
                }
                if (std::memcmp(
                        pend_pk.tok_tile.data() + su * static_cast<std::size_t>(kTokTileU32Words),
                        sel_tile.data() + ku * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.tok_meta.data() + su * static_cast<std::size_t>(kTokMetaU16Elems),
                        sel_meta.data() + ku * static_cast<std::size_t>(kTokMetaU16Elems),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.priv_extra.data() + su * 39U * 16U,
                        sel_priv.data() + ku * 39U * 16U,
                        39U * 16U * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.events.data() + su * static_cast<std::size_t>(mev),
                        sel_ev.data() + ku * static_cast<std::size_t>(mev),
                        static_cast<std::size_t>(mev) * sizeof(u32)
                    ) != 0 ||
                    pend_pk.event_lens[su] != sel_el[ku] ||
                    std::memcmp(
                        pend_pk.ch_desc.data() + su * 16U,
                        sel_desc.data() + ku * 16U,
                        16U
                    ) != 0 ||
                    pend_pk.seat[su] != sel_seat[ku] || pend_pk.weight[su] != sel_w[ku] ||
                    (has_ext &&
                     std::memcmp(
                         pend_pk.tok_ext.data() +
                             su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                         sel_ext.data() + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                         static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                     ) != 0)) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 44 wv=%d]: bridge vs select_tv_uniform_into mismatch\n",
                        wv
                    );
                    return false;
                }
                unpack_actor_tokens_v72_packed_ref(
                    pend_pk.tok_tile.data() + su * static_cast<std::size_t>(kTokTileU32Words),
                    pend_pk.tok_meta.data() + su * static_cast<std::size_t>(kTokMetaU16Elems),
                    dec,
                    false
                );
                if (std::memcmp(
                        dec,
                        pend_unp.tok_pub.data() + su * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        pend_pk.u4.data() + su * 4U,
                        pend_unp.u4.data() + su * 4U,
                        4U * sizeof(float)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 44 wv=%d]: packed vs unpacked pending pool mismatch\n",
                        wv
                    );
                    return false;
                }
                all_slots.push_back(out_slots_pk[ku]);
            }
            free_head += n_pk;
            p_ref.step_and_encode(0, step_acts.data(), true, true, true);
            p_pk.step_and_encode(0, step_acts.data(), true, true, true);
        }

        const int n_all = static_cast<int>(all_slots.size());
        if (n_all <= kVCap) {
            std::fprintf(
                stderr,
                "FAIL[TEST 44 wv=%d]: expected >%d captures for wrap-around, got %d\n",
                wv,
                kVCap,
                n_all
            );
            return false;
        }
        if (wv == kWireVersionV72) {
            total_v6_cap = n_all;
        } else {
            total_v8_cap = n_all;
        }

        std::vector<i8> r4_all(static_cast<std::size_t>(n_all) * 4U, 0);
        for (int k = 0; k < n_all; ++k) {
            for (int p = 0; p < 4; ++p) {
                r4_all[static_cast<std::size_t>(k * 4 + p)] = static_cast<i8>((p + k) & 3);
            }
        }

        // 1c. Commit to v_ring with wrap-around (n_all > kVCap, dst_start_ptr = 17).
        const int wv_pk =
            br_pk.commit_slots_direct(all_slots.data(), nullptr, n_all, false, r4_all.data(), 17);
        const int wv_unp =
            br_unp.commit_slots_direct(all_slots.data(), nullptr, n_all, false, r4_all.data(), 17);
        if (wv_pk != kVCap || wv_unp != kVCap || !verify_ring_parity(v_unp, v_pk, "v_ring_wrap")) {
            return false;
        }

        // 1d. Commit 12 rows to u_ring using explicit non-sequential dst_indices.
        constexpr int kNU = 12;
        const std::array<i32, kNU> u_dst = {15, 2, 11, 0, 9, 4, 14, 7, 1, 13, 6, 3};
        const int wu_pk =
            br_pk.commit_slots_direct(all_slots.data(), u_dst.data(), kNU, true, r4_all.data(), -1);
        const int wu_unp =
            br_unp
                .commit_slots_direct(all_slots.data(), u_dst.data(), kNU, true, r4_all.data(), -1);
        if (wu_pk != kNU || wu_unp != kNU || !verify_ring_parity(u_unp, u_pk, "u_ring_explicit")) {
            return false;
        }

        br_pk.unbind();
        if (br_pk.is_pool_bound() || br_pk.is_rings_bound() || br_pk.is_packed_tok_pub()) {
            std::fprintf(stderr, "FAIL[TEST 44 wv=%d]: unbind did not reset bridge state\n", wv);
            return false;
        }
    }

    // 2. All negative C++ guards (std::invalid_argument / std::logic_error).
    {
        MahCuTpuPool p_unp(
            tables_dir,
            16,
            1,
            2,
            0x146F9000ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kWireVersionV72,
            false
        );
        p_unp.reset_cohort(0, true, true);

        TvPendingStore pend_pk;
        TvPendingStore pend_unp;
        pend_pk.init(16, kMaxEventsV72, true, false);
        pend_unp.init(16, kMaxEventsV72, false, false);
        TvRingStore r_pk;
        TvRingStore r_unp;
        r_pk.init(16, kMaxEventsV72, true, false);
        r_unp.init(16, kMaxEventsV72, false, false);

        // Guard 1: packed bind_pending_pool missing tok_tile_u32 / tok_meta_u16.
        TvHostRingBridge br_guard;
        TvPendingPoolPointers bad_pend = pend_pk.ptrs();
        bad_pend.tok_tile_u32 = nullptr;
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    br_guard.bind_pending_pool(bad_pend);
                },
                "TEST 44 guard1 packed bind_pending_pool null tok_tile"
            )) {
            return false;
        }

        // Guard 2: bind_verified_rings with v_ring.packed_tok_pub != u_ring.packed_tok_pub.
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    br_guard.bind_verified_rings(r_pk.ptrs(), r_unp.ptrs());
                },
                "TEST 44 guard2 v_ring vs u_ring packed mismatch"
            )) {
            return false;
        }

        // Guard 3: bind_verified_rings packed mismatch with bound pending pool (and vice versa).
        br_guard.bind_pending_pool(pend_pk.ptrs());
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    br_guard.bind_verified_rings(r_unp.ptrs(), r_unp.ptrs());
                },
                "TEST 44 guard3a rings vs bound pending pool packed mismatch"
            )) {
            return false;
        }
        TvHostRingBridge br_rings_first;
        br_rings_first.bind_verified_rings(r_pk.ptrs(), r_pk.ptrs());
        if (!br_rings_first.is_packed_tok_pub() ||
            !expect_throws<std::invalid_argument>(
                [&]() {
                    br_rings_first.bind_pending_pool(pend_unp.ptrs());
                },
                "TEST 44 guard3b pending pool vs bound rings packed mismatch"
            )) {
            return false;
        }

        // Guard 4: capture_uniform_direct packed pending pool with unpacked MahCuTpuPool.
        std::vector<i32> ch16(16, 0);
        std::vector<i32> free16(16, 0);
        std::vector<i32> g16(16, 0);
        std::vector<i32> s16(16, 0);
        TvDirectCaptureArgs bad_cap{};
        bad_cap.cohort = 0;
        bad_cap.c_tv = 0.5F;
        bad_cap.p_calib = 0.5F;
        bad_cap.crn_group = 1;
        bad_cap.total_lanes = 16;
        bad_cap.step_seed = 1ULL;
        bad_cap.ch_local = ch16.data();
        bad_cap.free_slots = free16.data();
        bad_cap.n_free_avail = 16;
        bad_cap.out_gids = g16.data();
        bad_cap.out_used_slots = s16.data();
        bad_cap.out_cap = 16;
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    (void)br_guard.capture_uniform_direct(p_unp, bad_cap);
                },
                "TEST 44 guard4 packed pending pool vs unpacked MahCuTpuPool"
            )) {
            return false;
        }

        // Guard 5: select_tv_capture_into packed outputs on unpacked MahCuTpuPool + unbound commit.
        std::vector<u32> tile16(static_cast<std::size_t>(16 * kTokTileU32Words), 0U);
        TvCaptureParams prm{};
        prm.c_tv = 0.5F;
        prm.p_calib = 0.5F;
        prm.crn_group = 1;
        prm.total_lanes = 16;
        prm.step_seed = 1ULL;
        TvCaptureOutBufs out_bad{};
        out_bad.capacity = 16;
        out_bad.out_game_id = g16.data();
        out_bad.out_tok_tile_u32 = tile16.data();
        std::vector<i8> r4_1(4, 0);
        if (!expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_unp.select_tv_capture_into(0, prm, out_bad);
                },
                "TEST 44 guard5a select_tv_capture_into packed out on unpacked pool"
            ) ||
            !expect_throws<std::logic_error>(
                [&]() {
                    (void)br_guard
                        .commit_slots_direct(free16.data(), nullptr, 1, false, r4_1.data(), 0);
                },
                "TEST 44 guard5b commit_slots_direct without bound rings"
            )) {
            return false;
        }
    }

    std::printf(
        "[TEST 44] Wave-146F native packed TvHostRingBridge + AVX-512 256B copy OK: "
        "v6(cap=%d,0-bit) v8(cap=%d,0-bit) + exhaustion-retry + wrap/explicit/u4_prof + 5 guards\n",
        total_v6_cap,
        total_v8_cap
    );
    return true;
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
                        // B-1b pre-deal kyoku freeze: scores/round/dealer/honba/kyotaku preserved,
                        // kyoku k+1 private hands/wall/dora/ura scrubbed, event_lens==0, legal_counts==0.
                        bool scrubbed_ok =
                            (saved_state[g].round.round_step == 0 &&
                             saved_state[g].round.last_draw == -1 && bf2.event_lens.ptr[g] == 0 &&
                             bf2.is_terminated.ptr[g] == 0U && bf2.legal_counts.ptr[g] == 0);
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
                            if (bf2.events_u32.ptr[gu * 72U + static_cast<std::size_t>(e)] != 0U) {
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
                                    ref_pub.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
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
        // Dirty priv buffers to 0xFF and verify encode_priv_only strictly zeroes frozen kyoku-end rows
        // (zero kyoku k+1 deal leakage into PrivQ bootstrap!) while encoding any active rows bit-exact.
        std::memset(
            pool.buffers(2).priv_extra.ptr,
            0xFF,
            static_cast<std::size_t>(B) *
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        std::memset(pool.buffers(2).b1_cd1_u8.ptr, 0xFF, static_cast<std::size_t>(B) * 4U * 37U);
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
                    std::memcmp(bf2_end.b1_cd1_u8.ptr + gu * 4U * 37U, zero_b1.data(), 4U * 37U) !=
                        0 ||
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
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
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
                State exp_st = expected_states[idx[i]];
                vr2_detail::enable_per_seat_queues_on_state(pool.tables(), pool.rules(), exp_st);
                if (pool.state(2, lane0).round.per_seat_queues != 1U ||
                    std::memcmp(&pool.state(2, lane0), &exp_st, sizeof(State)) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: k=%d root %d state mismatch vs per-seat-converted snapshot!\n",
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
                    bfc.init_dealer.ptr[gk] != d0 || static_cast<int>(sk.round.dealer) != d0) {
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

    // 11. [39, 128] Public & [39, 144] Privileged Wire Expansion: ScoreLadder, PASSED_THIS_CYCLE,
    //     Kabe/Sotogawa/Suji-Danger, pad128 full 128-col mirror, and Fact-A safety of extra 8..15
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
        // seat 2 gap_oh=100 > 0, kyotaku=1000 >= gap -> MUST return grade 1 (any minimum Ron/Tsumo),
        // never grade 0 ("already ahead")!
        if (g02.by_direct_ron != 0 || g02.by_other_ron != 0 || g02.by_tsumo != 0 ||
            g02.passed_by_ron != 1 || g02.passed_by_tsumo != 1) {
            std::fprintf(
                stderr,
                "FAIL: ScoreLadder tie-break g02 mismatch: got (%d,%d,%d,%d,%d), expected "
                "(0,0,0,1,1)\n",
                g02.by_direct_ron,
                g02.by_other_ron,
                g02.by_tsumo,
                g02.passed_by_ron,
                g02.passed_by_tsumo
            );
            return 1;
        }
        // Trailing with kyotaku/honba >= gap_ho MUST return grade 1 (never 0) for direct & other Ron!
        const auto g20 = v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 2, 0);
        if (g20.by_direct_ron != 1 || g20.by_other_ron != 1 || g20.by_tsumo != 1 ||
            g20.passed_by_ron != 0 || g20.passed_by_tsumo != 0) {
            std::fprintf(
                stderr,
                "FAIL: ScoreLadder trailing-with-kyotaku g20 mismatch: got (%d,%d,%d,%d,%d), "
                "expected (1,1,1,0,0)\n",
                g20.by_direct_ron,
                g20.by_other_ron,
                g20.by_tsumo,
                g20.passed_by_ron,
                g20.passed_by_tsumo
            );
            return 1;
        }
        // passed_by_ron MUST compute side-Ron (not direct-Ron): Hero=0 (30,000) ahead of non-dealer
        // Opp=2 (22,000), dealer=1, kyotaku=0, honba=0 -> gap_oh=8100 -> side-Ron req=8100 -> grade 8
        // (12000 haneman; old direct-Ron bug returned grade 5 for req=4050!).
        const i32 sc_side[4] = {300, 250, 220, 230};
        const auto g_side = v72_detail::compute_score_ladder(sc_side, rd.init_wind, 1, 0, 0, 0, 2);
        if (g_side.by_direct_ron != 0 || g_side.by_other_ron != 0 || g_side.by_tsumo != 0 ||
            g_side.passed_by_ron != 8) {
            std::fprintf(
                stderr,
                "FAIL: ScoreLadder side-Ron passed_by_ron mismatch: got (%d,%d,%d,%d), expected "
                "(0,0,0,8)\n",
                g_side.by_direct_ron,
                g_side.by_other_ron,
                g_side.by_tsumo,
                g_side.passed_by_ron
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
        // EARLY_SOTOGAWA (restricted to threatening opponents: riichi || open_mc >= 2):
        // seat 1 is in Riichi (early 4m -> 1m(0)=1, 3m(2)=1, 4m(3)=0);
        // seat 3 is non-threatening (early 6s -> 8s(25)=0, 6s(23)=0).
        if (at112(0, 102) != 1.0F || at112(2, 102) != 1.0F || at112(3, 102) != 0.0F ||
            at112(25, 102) != 0.0F || at112(23, 102) != 0.0F) {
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

        // 11c. Verify tok_pub_pad128 matches tok_pub across ALL 128 cols + reserved cols==0 & Fact-A invariance
        static_assert(kTpuTokenWidthV72 == 128, "TEST 11c expects 128-wide public wire");
        const auto& bf0 = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const u16* tp = bf0.tok_pub.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
            const u16* t128 = bf0.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
            if (std::memcmp(t128, tp, 39U * 128U * sizeof(u16)) != 0) {
                std::fprintf(stderr, "FAIL: tok_pub_pad128[:, :128] mismatch vs tok_pub!\n");
                return 1;
            }
            for (int r = 0; r < 39; ++r) {
                const int zero_c0 = (r < 34) ? 126 : ((r == 34) ? 128 : ((r < 38) ? 115 : 126));
                for (int c = zero_c0; c < 128; ++c) {
                    if (t128[static_cast<std::size_t>(r) * 128U + static_cast<std::size_t>(c)] !=
                        0U) {
                        std::fprintf(
                            stderr,
                            "FAIL: tok_pub_pad128 reserved row=%d col=%d non-zero!\n",
                            r,
                            c
                        );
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
            "[TEST 11] [39,128]/[39,144] Wire OK: ScoreLadder + PASSED_THIS_CYCLE + "
            "Kabe/Sotogawa/Suji + pad128==tok_pub (128 cols) + Fact-A 16-col invariance!\n"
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

    // 14. Per-seat draw queues on CRN fork cohorts: 100.00% Chi/Pon non-caller draw-sync +
    //     zero alteration on main rollout cohorts (0..1 keep per_seat_queues == 0)
    {
        constexpr int BP = 512;
        MahCuTpuPool ps_pool(tables_dir, BP, 4, 8, 20261216ULL, 0, 16, true, 1, true, false);
        if (!ps_pool.fork_per_seat_draw_queues() || ps_pool.enable_aivat_vr2()) {
            std::fprintf(stderr, "FAIL: TEST 14 default constructor flags unexpected!\n");
            return 1;
        }
        ps_pool.reset_cohort(0, false, true);
        ps_pool.reset_cohort(1, false, true);
        for (int g = 0; g < BP; ++g) {
            if (ps_pool.state(0, g).round.per_seat_queues != 0U ||
                ps_pool.state(1, g).round.per_seat_queues != 0U) {
                std::fprintf(stderr, "FAIL: TEST 14 main cohort %d has per_seat_queues != 0!\n", g);
                return 1;
            }
        }

        // Collect >= 128 Chi and >= 128 Pon fork root snapshots from linear main cohort 0
        constexpr int kTargetPerKind = 128;
        std::vector<int> snap_call_act;
        std::vector<u8> snap_is_pon;
        std::vector<int> snap_caller;
        ps_pool.clear_fork_snaps();
        int n_chi_snaps = 0;
        int n_pon_snaps = 0;
        std::vector<i32> pacts(BP, 0);
        for (int step = 0;
             step < 300 && (n_chi_snaps < kTargetPerKind || n_pon_snaps < kTargetPerKind);
             ++step) {
            const auto& bf0 = ps_pool.buffers(0);
            std::vector<i32> cap_gids;
            for (int g = 0; g < BP; ++g) {
                const State& st = ps_pool.state(0, g);
                if (st.round.per_seat_queues != 0U) {
                    std::fprintf(stderr, "FAIL: TEST 14 main cohort drifted to per_seat=1!\n");
                    return 1;
                }
                if (!st.terminated && st.round.next_deck_ix >= st.round.last_deck_ix + 24 &&
                    st.legal_action_mask[kActionPass] != 0U) {
                    int pon_a = -1;
                    if (st.legal_action_mask[kActionPon] != 0U) {
                        pon_a = kActionPon;
                    } else if (st.legal_action_mask[kActionPonRed] != 0U) {
                        pon_a = kActionPonRed;
                    }
                    int chi_a = -1;
                    for (int a = kActionChiL; a <= kActionChiRRed; ++a) {
                        if (st.legal_action_mask[a] != 0U) {
                            chi_a = a;
                            break;
                        }
                    }
                    if (pon_a >= 0 && n_pon_snaps < kTargetPerKind) {
                        cap_gids.push_back(g);
                        snap_call_act.push_back(pon_a);
                        snap_is_pon.push_back(1U);
                        snap_caller.push_back(static_cast<int>(st.current_player));
                        ++n_pon_snaps;
                    } else if (chi_a >= 0 && n_chi_snaps < kTargetPerKind) {
                        cap_gids.push_back(g);
                        snap_call_act.push_back(chi_a);
                        snap_is_pon.push_back(0U);
                        snap_caller.push_back(static_cast<int>(st.current_player));
                        ++n_chi_snaps;
                    }
                }
                // Main cohort plays Pass/Tsumogiri/discard to keep wall clean and generate calls
                int a = 0;
                if (st.legal_action_mask[kActionPass] != 0U) {
                    a = kActionPass;
                } else if (st.legal_action_mask[kActionTsumogiri] != 0U) {
                    a = kActionTsumogiri;
                } else {
                    const int lc = bf0.legal_counts.ptr[g];
                    a = (lc > 0) ? bf0.cand_action_id_bk.ptr[g * 32] : 0;
                }
                pacts[g] = a;
            }
            if (!cap_gids.empty()) {
                ps_pool.save_fork_snaps(
                    0,
                    cap_gids.data(),
                    ps_pool.fork_snap_count(),
                    static_cast<int>(cap_gids.size()),
                    step
                );
            }
            ps_pool.step_and_encode(0, pacts.data(), false, true, true, false);
        }

        const int n_forks = std::min(static_cast<int>(snap_call_act.size()), BP / 2);
        if (n_chi_snaps < kTargetPerKind || n_pon_snaps < kTargetPerKind) {
            std::fprintf(
                stderr,
                "FAIL: TEST 14 insufficient chi/pon snapshots (%d/%d)\n",
                n_chi_snaps,
                n_pon_snaps
            );
            return 1;
        }

        struct SyncMeasure {
            u64 chi_draws = 0;
            u64 chi_matches = 0;
            u64 pon_draws = 0;
            u64 pon_matches = 0;
        };

        auto run_fork_sync = [&](int ps_override) -> SyncMeasure {
            ps_pool.materialize_crn_forks(2, n_forks, 0x99887766ULL, false, 0, true, ps_override);
            for (int p = 0; p < n_forks; ++p) {
                const u8 exp_ps = (ps_override == 0) ? 0U : 1U;
                if (ps_pool.state(2, 2 * p).round.per_seat_queues != exp_ps ||
                    ps_pool.state(2, 2 * p + 1).round.per_seat_queues != exp_ps) {
                    std::fprintf(stderr, "FAIL: TEST 14 unexpected fork per_seat_queues flag!\n");
                    std::exit(1);
                }
            }
            std::vector<std::vector<int>> draws_call(static_cast<std::size_t>(n_forks) * 4U);
            std::vector<std::vector<int>> draws_pass(static_cast<std::size_t>(n_forks) * 4U);
            std::vector<int> prev_nd(static_cast<std::size_t>(2 * n_forks), 0);
            for (int l = 0; l < 2 * n_forks; ++l) {
                prev_nd[static_cast<std::size_t>(l)] = ps_pool.state(2, l).round.next_deck_ix;
            }
            std::vector<i32> facts(BP, 0);
            for (int s = 0; s < 28; ++s) {
                if (s == 0) {
                    for (int p = 0; p < n_forks; ++p) {
                        facts[2 * p] = snap_call_act[static_cast<std::size_t>(p)];
                        facts[2 * p + 1] = kActionPass;
                    }
                } else {
                    for (int l = 0; l < 2 * n_forks; ++l) {
                        const State& st = ps_pool.state(2, l);
                        int a = kActionDummy;
                        if (st.legal_action_mask[kActionPass] != 0U) {
                            a = kActionPass;
                        } else if (st.legal_action_mask[kActionTsumogiri] != 0U) {
                            a = kActionTsumogiri;
                        } else {
                            for (int t = 0; t < kTileTypesWithRed; ++t) {
                                if (st.legal_action_mask[t] != 0U) {
                                    a = t;
                                    break;
                                }
                            }
                            if (a == kActionDummy) {
                                for (int t = 0; t < kMaxActions; ++t) {
                                    if (st.legal_action_mask[t] != 0U) {
                                        a = t;
                                        break;
                                    }
                                }
                            }
                        }
                        facts[l] = a;
                    }
                }
                ps_pool.step_and_encode(2, facts.data(), false, false, true, false);
                for (int p = 0; p < n_forks; ++p) {
                    const int lc = 2 * p;
                    const int lp = 2 * p + 1;
                    const State& sc = ps_pool.state(2, lc);
                    const State& sp = ps_pool.state(2, lp);
                    if (!sc.round.terminated_round &&
                        sc.round.next_deck_ix == prev_nd[static_cast<std::size_t>(lc)] - 1 &&
                        sc.round.last_draw >= 0) {
                        draws_call
                            [static_cast<std::size_t>(p) * 4U +
                             static_cast<std::size_t>(sc.current_player)]
                                .push_back(static_cast<int>(sc.round.last_draw));
                    }
                    if (!sp.round.terminated_round &&
                        sp.round.next_deck_ix == prev_nd[static_cast<std::size_t>(lp)] - 1 &&
                        sp.round.last_draw >= 0) {
                        draws_pass
                            [static_cast<std::size_t>(p) * 4U +
                             static_cast<std::size_t>(sp.current_player)]
                                .push_back(static_cast<int>(sp.round.last_draw));
                    }
                    prev_nd[static_cast<std::size_t>(lc)] = sc.round.next_deck_ix;
                    prev_nd[static_cast<std::size_t>(lp)] = sp.round.next_deck_ix;
                }
            }
            SyncMeasure sm{};
            for (int p = 0; p < n_forks; ++p) {
                const int caller = snap_caller[static_cast<std::size_t>(p)];
                const bool is_pon = snap_is_pon[static_cast<std::size_t>(p)] != 0U;
                for (int seat = 0; seat < 4; ++seat) {
                    if (seat == caller) {
                        continue;
                    }
                    const auto& dc = draws_call
                        [static_cast<std::size_t>(p) * 4U + static_cast<std::size_t>(seat)];
                    const auto& dp = draws_pass
                        [static_cast<std::size_t>(p) * 4U + static_cast<std::size_t>(seat)];
                    const std::size_t k = std::min(dc.size(), dp.size());
                    for (std::size_t j = 0; j < k; ++j) {
                        if (is_pon) {
                            ++sm.pon_draws;
                            if (dc[j] == dp[j]) {
                                ++sm.pon_matches;
                            }
                        } else {
                            ++sm.chi_draws;
                            if (dc[j] == dp[j]) {
                                ++sm.chi_matches;
                            }
                        }
                    }
                }
            }
            return sm;
        };

        const SyncMeasure lin = run_fork_sync(0);
        const SyncMeasure ps = run_fork_sync(-1);
        const double lin_chi = (lin.chi_draws > 0U)
            ? 100.0 * static_cast<double>(lin.chi_matches) / lin.chi_draws
            : 0.0;
        const double lin_pon = (lin.pon_draws > 0U)
            ? 100.0 * static_cast<double>(lin.pon_matches) / lin.pon_draws
            : 0.0;
        const double ps_chi =
            (ps.chi_draws > 0U) ? 100.0 * static_cast<double>(ps.chi_matches) / ps.chi_draws : 0.0;
        const double ps_pon =
            (ps.pon_draws > 0U) ? 100.0 * static_cast<double>(ps.pon_matches) / ps.pon_draws : 0.0;
        std::printf(
            "[TEST 14] Per-seat fork draw-sync (n=%d): linear(chi=%.2f%% pon=%.2f%%) -> "
            "per_seat(chi=%.2f%% [%llu/%llu] pon=%.2f%% [%llu/%llu])\n",
            n_forks,
            lin_chi,
            lin_pon,
            ps_chi,
            static_cast<unsigned long long>(ps.chi_matches),
            static_cast<unsigned long long>(ps.chi_draws),
            ps_pon,
            static_cast<unsigned long long>(ps.pon_matches),
            static_cast<unsigned long long>(ps.pon_draws)
        );
        if (ps.chi_draws == 0U || ps.pon_draws == 0U || ps.chi_matches != ps.chi_draws ||
            ps.pon_matches != ps.pon_draws || lin_chi > 10.0 || lin_pon > 10.0) {
            std::fprintf(stderr, "FAIL: TEST 14 per-seat Chi/Pon draw-sync verification failed!\n");
            return 1;
        }
    }

    // 15. VR-2 20-channel AIVAT: zero overhead when disabled, finiteness, zero-mean martingale
    //     check, exact telescoping step==kyoku conservation, and synthetic Ura-Dora DP check
    {
        // 15a. Disabled path allocates zero AIVAT slabs
        if (pool.enable_aivat_vr2() || pool.buffers(0).aivat_step_delta.ptr != nullptr ||
            pool.buffers(0).aivat_kyoku_ch20.ptr != nullptr) {
            std::fprintf(stderr, "FAIL: TEST 15a default pool allocated AIVAT buffers!\n");
            return 1;
        }

        // 15b. Enabled pool over 256 games x 900 steps (~230k decisions, >2,500 kyokus, >150 hanchans)
        constexpr int BA = 256;
        constexpr int kStepsA = 900;
        MahCuTpuPool av_pool(tables_dir, BA, 2, 8, 31415926ULL, 0, 16, true, 1, true, true);
        if (!av_pool.enable_aivat_vr2() || av_pool.buffers(0).aivat_step_delta.ptr == nullptr ||
            av_pool.buffers(0).aivat_kyoku_ch20.ptr == nullptr) {
            std::fprintf(stderr, "FAIL: TEST 15b enable_aivat_vr2 pool missing AIVAT slabs!\n");
            return 1;
        }
        av_pool.reset_cohort(0, false, true);
        const auto& bfa = av_pool.buffers(0);

        std::vector<double> hanchan_step_sum(
            static_cast<std::size_t>(BA) * 4U * static_cast<std::size_t>(kAivatChannels),
            0.0
        );
        std::vector<double> hanchan_kyoku_sum(
            static_cast<std::size_t>(BA) * 4U * static_cast<std::size_t>(kAivatChannels),
            0.0
        );
        double ch_sum[kAivatChannels] = {};
        double ch_sq[kAivatChannels] = {};
        u64 ch_n_samples = 0;
        int nonfinite = 0;
        int non_kd_dirty = 0;
        int tele_mismatches = 0;
        int kyokus_done = 0;
        int hanchans_done = 0;

        std::vector<i32> aacts(BA, 0);
        for (int step = 0; step < kStepsA; ++step) {
            for (int g = 0; g < BA; ++g) {
                const State& s = av_pool.state(0, g);
                // Always take Tsumo/Ron/Riichi when legal so ura/tsumo/forced-DI channels fire richly
                int act = -1;
                if (s.legal_action_mask[kActionTsumo] != 0U) {
                    act = kActionTsumo;
                } else if (s.legal_action_mask[kActionRon] != 0U) {
                    act = kActionRon;
                } else if (s.legal_action_mask[kActionRiichi] != 0U) {
                    const int lc = bfa.legal_counts.ptr[g];
                    for (int i = 0; i < lc; ++i) {
                        const i32 cand = bfa.cand_action_id_bk.ptr[g * 32 + i];
                        if (is_fused_riichi_action(cand)) {
                            act = cand;
                            break;
                        }
                    }
                }
                if (act < 0) {
                    const int lc = bfa.legal_counts.ptr[g];
                    act = (lc > 0) ? bfa.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)] : 0;
                }
                aacts[g] = act;
            }
            av_pool.step_and_encode(0, aacts.data(), false, true, true, false, true);

            for (int g = 0; g < BA; ++g) {
                const bool kd = bfa.kyoku_done.ptr[g] != 0U;
                const bool td = bfa.term_done.ptr[g] != 0U;
                if (kd) {
                    ++kyokus_done;
                }
                const std::size_t base =
                    static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivatChannels);
                for (int seat = 0; seat < 4; ++seat) {
                    for (int c = 0; c < kAivatChannels; ++c) {
                        const std::size_t idx = base +
                            static_cast<std::size_t>(seat) * kAivatChannels +
                            static_cast<std::size_t>(c);
                        const float sv = bfa.aivat_step_delta.ptr[idx];
                        const float kv = bfa.aivat_kyoku_ch20.ptr[idx];
                        if (!std::isfinite(sv) || !std::isfinite(kv)) {
                            ++nonfinite;
                        }
                        if (!kd && kv != 0.0F) {
                            ++non_kd_dirty;
                        }
                        hanchan_step_sum[idx] += static_cast<double>(sv);
                        hanchan_kyoku_sum[idx] += static_cast<double>(kv);
                        if (kd) {
                            ch_sum[c] += static_cast<double>(kv);
                            ch_sq[c] += static_cast<double>(kv) * static_cast<double>(kv);
                        }
                    }
                    if (kd) {
                        ++ch_n_samples;
                    }
                }
                if (td) {
                    ++hanchans_done;
                    for (int seat = 0; seat < 4; ++seat) {
                        for (int c = 0; c < kAivatChannels; ++c) {
                            const std::size_t idx = base +
                                static_cast<std::size_t>(seat) * kAivatChannels +
                                static_cast<std::size_t>(c);
                            if (std::fabs(hanchan_step_sum[idx] - hanchan_kyoku_sum[idx]) > 1e-3) {
                                ++tele_mismatches;
                            }
                            hanchan_step_sum[idx] = 0.0;
                            hanchan_kyoku_sum[idx] = 0.0;
                        }
                    }
                }
            }
        }

        int active_channels = 0;
        double max_abs_z = 0.0;
        int worst_ch = -1;
        for (int c = 0; c < kAivatChannels; ++c) {
            const double n = static_cast<double>(ch_n_samples);
            const double mean = (n > 0.0) ? (ch_sum[c] / n) : 0.0;
            const double var = (n > 1.0) ? std::max(0.0, ch_sq[c] / n - mean * mean) : 0.0;
            if (var > 1e-12) {
                ++active_channels;
                const double se = std::sqrt(var / n);
                const double z = std::fabs(mean) / se;
                if (z > max_abs_z) {
                    max_abs_z = z;
                    worst_ch = c;
                }
            }
        }

        // 15c. Synthetic exact Ura-Dora DP test: riichi tsumo with 4 copies of a dora face
        //      gives strictly non-zero E[U] - U(obs) across Ura7d/UraMr/UraPl
        State us{};
        reset_state(us);
        us.current_player = 0;
        us.round.dealer = 0;
        us.round.round = 4;
        us.round.dora_indicators[0] = 0;  // 1m indicator
        us.round.ura_dora_indicators[0] = 1;  // 2m ura indicator -> 3m (face 2) is ura dora!
        us.players.riichi[0] = true;
        us.players.is_hand_concealed[0] = true;
        us.players.hand[0][2] = 3;  // three 3m -> 3 ura hits on observed ura!
        us.players.hand[0][5] = 3;
        us.players.hand[0][6] = 3;
        us.players.hand[0][7] = 3;
        us.players.hand[0][8] = 2;
        for (int f = 0; f < kTileTypes; ++f) {
            us.players.hand_with_red[0][f] = us.players.hand[0][f];
        }
        us.round.last_draw = 8;
        us.players.fan[0][kWinCurrentTile] = 6;  // 3 base fan + 3 observed ura
        us.players.fu[0][kWinCurrentTile] = 40;
        us.legal_action_mask[kActionTsumo] = 1U;
        AivatLaneState uav[4]{};
        vr2_detail::sync_aivat_lane_state(us, 1U, uav);
        vr2_detail::aivat_pre_action_ura_4p(us, 1U, kActionTsumo, uav);
        // Seat 0 got +3 lucky ura hits -> E[U] - U(obs) MUST be strictly negative for seat 0!
        const bool ura_sign_ok = (uav[0].accum[kAivatUra7d] < -0.5F) &&
            (uav[0].accum[kAivatUraPl] < -0.005F) && (uav[1].accum[kAivatUra7d] > 0.1F);

        // 15d. Synthetic Forced-DI (ch 12/13/14) + Kan-Dora (ch 17) exact sign check
        State fd{};
        reset_state(fd);
        fd.current_player = 0;  // seat 0 in riichi just drew seat 1's winning tile 1m (face 0)!
        fd.round.dealer = 0;
        fd.round.round = 4;
        fd.round.next_deck_ix = 40;
        fd.round.last_deck_ix = 14;
        fd.round.dora_indicators[0] = 3;  // 4m indicator -> 5m dora
        fd.round.dora_indicators[1] = 27;  // East kan-dora -> South (face 28) is kan-dora!
        fd.round.n_kan_doras = 1;
        fd.round.last_draw = 0;  // 1m
        fd.round.target = -1;
        fd.round.draw_next = false;
        fd.players.riichi[0] = true;
        fd.players.is_hand_concealed[0] = true;
        fd.players.hand[0][0] = 1;  // drawn 1m
        fd.players.hand[0][28] = 3;  // three South -> lucky kan-dora hit for seat 0!
        fd.players.hand[0][10] = 3;
        fd.players.hand[0][11] = 3;
        fd.players.hand[0][12] = 3;
        fd.players.hand[0][14] = 1;
        for (int f = 0; f < kTileTypes; ++f) {
            fd.players.hand_with_red[0][f] = fd.players.hand[0][f];
        }
        // Seat 1 is in riichi waiting on 1m (face 0) for a valid hand
        fd.players.riichi[1] = true;
        fd.players.is_hand_concealed[1] = true;
        fd.players.hand[1][0] = 1;
        fd.players.hand[1][1] = 3;
        fd.players.hand[1][2] = 3;
        fd.players.hand[1][3] = 3;
        fd.players.hand[1][4] = 3;
        for (int f = 0; f < kTileTypes; ++f) {
            fd.players.hand_with_red[1][f] = fd.players.hand[1][f];
        }
        fd.players.can_win[1][0] = true;
        AivatLaneState fav[4]{};
        vr2_detail::sync_aivat_lane_state(fd, 1U, fav);
        // Roll back last_n_kan_doras=0 and last_draw_key so both kan-dora and draw fire!
        for (int seat = 0; seat < 4; ++seat) {
            fav[seat].last_n_kan_doras = 0U;
            fav[seat].last_draw_key = 0xFFFFFFFFU;
        }
        vr2_detail::aivat_observe_post_step_4p(av_pool.tables(), fd, 1U, fav);
        // Seat 0 drew seat 1's winning tile while in riichi -> unlucky for seat 0 (+), lucky for seat 1 (-),
        // and non-zero for bystanders (seat 2/3, OppForcedToOther); kan-dora 3x South is lucky for seat 0 (-)!
        const bool fdi_kan_ok = (fav[0].accum[kAivatOwnForcedDi] > 1.0F) &&
            (fav[1].accum[kAivatOppForcedToSelf] < -1.0F) &&
            (std::fabs(fav[2].accum[kAivatOppForcedToOther]) > 0.1F) &&
            (fav[0].accum[kAivatKanDora] < -0.5F);

        std::printf(
            "[TEST 15] VR-2 20ch AIVAT: kyokus=%d hanchans=%d active=%d/20 max|z|=%.2f(ch%d) "
            "nf=%d nonkd=%d tele_mm=%d ura_dp_ok=%d fdi_kan_ok=%d\n",
            kyokus_done,
            hanchans_done,
            active_channels,
            max_abs_z,
            worst_ch,
            nonfinite,
            non_kd_dirty,
            tele_mismatches,
            ura_sign_ok ? 1 : 0,
            fdi_kan_ok ? 1 : 0
        );
        if (nonfinite != 0 || non_kd_dirty != 0 || tele_mismatches != 0 || hanchans_done == 0 ||
            active_channels < 16 || max_abs_z > 4.5 || !ura_sign_ok || !fdi_kan_ok) {
            std::fprintf(stderr, "FAIL: TEST 15 VR-2 20-channel AIVAT verification failed!\n");
            return 1;
        }
    }

    // 16. VR-2 materialize_imag_deals + capture_imag_deals + materialize_captured_imag_deals:
    //     exact 136-tile conservation, exact pre-deal match preservation, and bit-exact PrivQ wire
    {
        constexpr int BI = 128;
        MahCuTpuPool im_pool(tables_dir, BI, 2, 8, 99112233ULL, 0, 16, true, 1, true, true);
        im_pool.reset_cohort(0, true, true);
        im_pool.reset_cohort(1, true, true);
        im_pool.clear_imag_deals();

        int total_cap = 0;
        int immediate_n_imag = 0;
        int conservation_errs = 0;
        int context_errs = 0;
        int wire_errs = 0;
        int dup_deal_errs = 0;
        std::vector<u16> ref_ipub(kTokenFloatsV72);
        std::vector<u16> ref_ipriv(kTokenCountV72 * kPrivTokenWidthV72);
        const int cmp_pub = std::min(kTokenWidthV72, kTpuTokenWidthV72);
        const int cmp_ext = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);

        auto verify_imag_batch =
            [&](const ImagDealBatch& ib, int expected_m, bool expected_real) -> bool {
            const int stride = expected_m + (expected_real ? 1 : 0);
            if (ib.n_imag != ib.n_kyoku * stride) {
                return false;
            }
            for (int row = 0; row < ib.n_imag; ++row) {
                const State& st = ib.states[static_cast<std::size_t>(row)];
                // 1) Exact 136-tile conservation across 4 hands + remaining wall/dead-wall
                int cnt37[kTileTypesWithRed] = {};
                int cnt34[kTileTypes] = {};
                int total_tiles = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    int p_sum = 0;
                    for (int f = 0; f < kTileTypesWithRed; ++f) {
                        const int c = static_cast<int>(st.players.hand_with_red[p][f]);
                        if (c < 0) {
                            ++conservation_errs;
                        }
                        cnt37[f] += c;
                        cnt34[to_tile_type(f)] += c;
                        p_sum += c;
                    }
                    const int exp_hand = (p == static_cast<int>(st.round.dealer)) ? 14 : 13;
                    if (p_sum != exp_hand) {
                        ++conservation_errs;
                    }
                    total_tiles += p_sum;
                }
                const int hi_ix =
                    (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : st.round.next_deck_ix;
                for (int ix = 0; ix <= hi_ix; ++ix) {
                    const int t = static_cast<int>(st.round.deck[ix]);
                    if (st.round.per_seat_queues != 0U &&
                        t == static_cast<int>(kDrawnDeckSentinel)) {
                        continue;
                    }
                    if (t < 0 || t >= kTileTypesWithRed) {
                        ++conservation_errs;
                        continue;
                    }
                    ++cnt37[t];
                    ++cnt34[to_tile_type(t)];
                    ++total_tiles;
                }
                if (total_tiles != kPhysicalTiles || cnt37[34] != 1 || cnt37[35] != 1 ||
                    cnt37[36] != 1 || cnt37[4] != 3 || cnt37[13] != 3 || cnt37[22] != 3) {
                    ++conservation_errs;
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    if (cnt34[f] != 4) {
                        ++conservation_errs;
                    }
                }
                if (static_cast<int>(st.current_player) != ib.seat_ids.ptr[row] ||
                    static_cast<int>(st.round.dealer) != ib.seat_ids.ptr[row] ||
                    ib.event_lens.ptr[row] != 1) {
                    ++context_errs;
                }

                // 2) Bit-exact wire parity vs reference token_wire_v72 (Fact-A) + pad128 zero check
                if (row < 32) {
                    encode_actor_tokens_v72(
                        im_pool.tables(),
                        st,
                        im_pool.rules(),
                        im_pool.meta(),
                        false,
                        ref_ipub.data()
                    );
                    encode_priv_tokens_v72(
                        im_pool.tables(),
                        st,
                        im_pool.rules(),
                        im_pool.meta(),
                        ref_ipriv.data()
                    );
                    const std::size_t ru = static_cast<std::size_t>(row);
                    const u16* gp =
                        ib.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
                    const u16* gp128 = ib.tok_pub_pad128_u16.ptr + ru * 39U * 128U;
                    const u16* ge = ib.priv_extra_u16.ptr +
                        ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                    for (int r = 0; r < 39; ++r) {
                        if (std::memcmp(
                                gp + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                                ref_ipub.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
                                static_cast<std::size_t>(cmp_pub) * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                gp128 + static_cast<std::size_t>(r) * 128U,
                                gp + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                                static_cast<std::size_t>(kTpuTokenWidthV72) * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                ge + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                                ref_ipriv.data() +
                                    static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                    kTokenWidthV72,
                                static_cast<std::size_t>(cmp_ext) * sizeof(u16)
                            ) != 0) {
                            ++wire_errs;
                            break;
                        }
                    }
                }
            }
            // Verify distinct reshuffles within each kyoku group & identical pre-deal match fields
            for (int k = 0; k < ib.n_kyoku; ++k) {
                const int r0 = k * stride;
                const State& s0 = ib.states[static_cast<std::size_t>(r0)];
                for (int d = 1; d < stride; ++d) {
                    const State& sd_st = ib.states[static_cast<std::size_t>(r0 + d)];
                    if (std::memcmp(s0.round.score, sd_st.round.score, sizeof(s0.round.score)) !=
                            0 ||
                        std::memcmp(
                            s0.round.init_wind,
                            sd_st.round.init_wind,
                            sizeof(s0.round.init_wind)
                        ) != 0 ||
                        std::memcmp(
                            s0.round.seat_wind,
                            sd_st.round.seat_wind,
                            sizeof(s0.round.seat_wind)
                        ) != 0 ||
                        s0.round.round != sd_st.round.round ||
                        s0.round.dealer != sd_st.round.dealer ||
                        s0.round.honba != sd_st.round.honba ||
                        s0.round.kyotaku != sd_st.round.kyotaku) {
                        ++context_errs;
                    }
                    if (std::memcmp(s0.round.deck, sd_st.round.deck, sizeof(s0.round.deck)) == 0) {
                        ++dup_deal_errs;
                    }
                }
            }
            return true;
        };

        std::vector<i32> iacts(BI, 0);
        for (int step = 0; step < 260; ++step) {
            const int c = step & 1;
            const auto& bfi = im_pool.buffers(c);
            for (int g = 0; g < BI; ++g) {
                const int lc = bfi.legal_counts.ptr[g];
                iacts[g] = (lc > 0) ? bfi.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
            }
            im_pool.step_and_encode(c, iacts.data(), false, true, true, false, true);
            const int cap = im_pool.capture_imag_deals(c, step);
            total_cap += cap;
            if (cap > 0 && immediate_n_imag == 0) {
                auto imm = im_pool.materialize_imag_deals(c, 4, 0xCAFE1234ULL, false, true, true);
                immediate_n_imag = imm->n_imag;
                if (!verify_imag_batch(*imm, 4, false)) {
                    std::fprintf(stderr, "FAIL: TEST 16 immediate batch shape mismatch!\n");
                    return 1;
                }
            }
        }
        const auto& cap_batch =
            im_pool.materialize_captured_imag_deals(4, 0xBEEF5678ULL, true, true);
        if (!verify_imag_batch(cap_batch, 4, true)) {
            std::fprintf(stderr, "FAIL: TEST 16 captured batch shape mismatch!\n");
            return 1;
        }
        std::printf(
            "[TEST 16] VR-2 materialize_imag_deals OK: imm_n=%d cap_kyoku=%d cap_rows=%d | "
            "cons_err=%d ctx_err=%d wire_err=%d dup_err=%d\n",
            immediate_n_imag,
            total_cap,
            cap_batch.n_imag,
            conservation_errs,
            context_errs,
            wire_errs,
            dup_deal_errs
        );
        if (immediate_n_imag <= 0 || total_cap < 32 || cap_batch.n_imag != total_cap * 5 ||
            conservation_errs != 0 || context_errs != 0 || wire_errs != 0 || dup_deal_errs != 0) {
            std::fprintf(stderr, "FAIL: TEST 16 materialize_imag_deals verification failed!\n");
            return 1;
        }
    }

    // 17. TPU-DEF-1 live_wall kyoku-boundary detection + verified ds4_pts 100-pt contract
    {
        // 17a. Synthetic edge case: identical (round, honba), live_wall increases -> MUST trigger!
        const bool same_rh_lw_jump = vr2_detail::detect_kyoku_boundary(false, 3, 2, 12, 3, 2, 69);
        const bool same_rh_lw_same = vr2_detail::detect_kyoku_boundary(false, 3, 2, 40, 3, 2, 40);
        const bool same_rh_lw_drop = vr2_detail::detect_kyoku_boundary(false, 3, 2, 40, 3, 2, 39);
        const bool diff_honba_turn1 = vr2_detail::detect_kyoku_boundary(false, 0, 0, 69, 0, 1, 69);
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
                            pre_sc[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)]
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

    // 18. B-2a same-turn ippatsu push + Pon-desynchronized river + dealer-order fallback parity
    {
        auto check_pub_parity =
            [&](const State& st, std::vector<u16>& out_ref, std::vector<u16>& out_tpu) {
                out_ref.assign(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                out_tpu.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                encode_actor_tokens_v72(
                    pool.tables(),
                    st,
                    pool.rules(),
                    pool.meta(),
                    false,
                    out_ref.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    st,
                    pool.rules(),
                    pool.meta(),
                    false,
                    out_tpu.data()
                );
                const int cmp_cols = std::min(kTokenWidthV72, kTpuTokenWidthV72);
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            out_ref.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
                            out_tpu.data() + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                            static_cast<std::size_t>(cmp_cols) * sizeof(u16)
                        ) != 0) {
                        return false;
                    }
                }
                return true;
            };

        auto append_disc = [](State& st, int p, int tile, bool tsumo, bool riichi) {
            const int slot = static_cast<int>(st.players.discard_counts[p]);
            st.players.river[p][slot] = river_pack_discard(tile, tsumo, riichi);
            st.players.discard_counts[p] = static_cast<i8>(slot + 1);
            const int h = st.round.round_step++;
            st.round.action_history[0][h] = static_cast<i8>(p);
            st.round.action_history[1][h] = static_cast<i8>(tile);
            st.round.action_history[2][h] = static_cast<i8>(tsumo ? 1 : 0);
        };
        auto append_riichi = [](State& st, int p) {
            const int h = st.round.round_step++;
            st.round.action_history[0][h] = static_cast<i8>(p);
            st.round.action_history[1][h] = static_cast<i8>(kActionRiichi);
            st.round.action_history[2][h] = -1;
            st.players.riichi[p] = true;
        };

        // 18a. Same-turn ippatsu push: turn 2 seat 0 discards pre-riichi (slot 2), seat 1 declares
        // Riichi + discards (slot 2), seat 2 tedashi-discards 5m (slot 2, SAME-TURN IPPATSU PUSH!),
        // seat 3 tsumogiri-discards 6m (slot 2, SAME-TURN IPPATSU TSUMOGIRI!).
        State st_ipp{};
        reset_state(st_ipp);
        st_ipp.current_player = 0;
        st_ipp.round.dealer = 0;
        st_ipp.round.dora_indicators[0] = 0;
        for (int s = 0; s < 2; ++s) {
            for (int p = 0; p < kPlayers; ++p) {
                append_disc(st_ipp, p, 27 + p, false, false);
            }
        }
        append_disc(st_ipp, 0, 1, false, false);  // seat 0 slot 2: pre-riichi
        append_riichi(st_ipp, 1);
        append_disc(st_ipp, 1, 2, false, true);  // seat 1 slot 2: riichi declaration (excluded)
        append_disc(
            st_ipp,
            2,
            4,
            false,
            false
        );  // seat 2 slot 2: same-turn ippatsu tedashi push (5m)
        append_disc(st_ipp, 3, 5, true, false);  // seat 3 slot 2: same-turn ippatsu tsumogiri (6m)

        std::vector<u16> p_ref;
        std::vector<u16> p_tpu;
        const bool par_18a = check_pub_parity(st_ipp, p_ref, p_tpu);
        const u16 bf_0 = token_wire_detail::float_to_bfloat16_bits(0.0F);
        const u16 bf_1_6 = token_wire_detail::float_to_bfloat16_bits(1.0F / 6.0F);
        const u16 bf_025 = token_wire_detail::float_to_bfloat16_bits(0.25F);
        // Seat rows: actor=0 -> row 34=seat0, 35=seat1, 36=seat2, 37=seat3; col 63 = post_riichi_push/6
        // Tile rows: opp o=0(seat1), o=1(seat2), o=2(seat3); cols 70+2*o (ted), 71+2*o (tsumo)
        const bool ok_18a = par_18a && p_ref[34 * kTokenWidthV72 + 63] == bf_0 &&
            p_ref[35 * kTokenWidthV72 + 63] == bf_0 && p_ref[36 * kTokenWidthV72 + 63] == bf_1_6 &&
            p_ref[37 * kTokenWidthV72 + 63] == bf_0 &&
            p_ref[4 * kTokenWidthV72 + 72] == bf_025 &&  // opp1 (seat 2) tedashi 5m post-riichi
            p_ref[5 * kTokenWidthV72 + 75] == bf_025 &&  // opp2 (seat 3) tsumogiri 6m post-riichi
            p_ref[2 * kTokenWidthV72 + 70] == bf_0;  // opp0 (seat 1) own riichi decl excluded

        // 18b. Pon-desynchronized rivers: seat 0 already has 4 discards (slot 0..3) BEFORE seat 1's
        // riichi at slot 2, while seat 2 was skipped earlier and has only 1 discard before riichi ->
        // seat 2's post-riichi push lands at slot 1 (< 2!), yet MUST still be counted while seat 0's
        // pre-riichi slot 3 (> 2!) MUST NOT be counted!
        State st_desync{};
        reset_state(st_desync);
        st_desync.current_player = 0;
        st_desync.round.dealer = 0;
        st_desync.round.dora_indicators[0] = 0;
        append_disc(st_desync, 0, 27, false, false);  // seat 0 slot 0
        append_disc(st_desync, 1, 28, false, false);  // seat 1 slot 0
        append_disc(st_desync, 0, 29, false, false);  // seat 0 slot 1 (extra via Pon)
        append_disc(st_desync, 1, 30, false, false);  // seat 1 slot 1
        append_disc(st_desync, 0, 31, false, false);  // seat 0 slot 2
        append_disc(st_desync, 0, 32, false, false);  // seat 0 slot 3 (pre-riichi, s=3 > 2!)
        append_disc(st_desync, 2, 33, false, false);  // seat 2 slot 0 (pre-riichi)
        append_riichi(st_desync, 1);
        append_disc(st_desync, 1, 3, false, true);  // seat 1 slot 2 (riichi decl)
        append_disc(st_desync, 2, 6, false, false);  // seat 2 slot 1 (post-riichi push at s=1 < 2!)
        const bool par_18b = check_pub_parity(st_desync, p_ref, p_tpu);
        const bool ok_18b = par_18b &&
            p_ref[34 * kTokenWidthV72 + 63] == bf_0 &&  // seat 0 slot 3 NOT falsely counted!
            p_ref[35 * kTokenWidthV72 + 63] == bf_0 &&
            p_ref[36 * kTokenWidthV72 + 63] == bf_1_6 &&  // seat 2 slot 1 (<2) IS counted!
            p_ref[6 * kTokenWidthV72 + 72] == bf_025;

        // 18c. Synthetic state with round_step==0 (no action_history): dealer-order fallback MUST
        // capture same-turn ippatsu push for seats after riichi seat in dealer order.
        State st_syn{};
        reset_state(st_syn);
        st_syn.current_player = 0;
        st_syn.round.dealer = 0;
        st_syn.round.dora_indicators[0] = 0;
        st_syn.round.round_step = 0;
        for (int p = 0; p < kPlayers; ++p) {
            st_syn.players.discard_counts[p] = 3;
            st_syn.players.river[p][0] = river_pack_discard(27, false, false);
            st_syn.players.river[p][1] = river_pack_discard(28, false, false);
        }
        st_syn.players.river[0][2] = river_pack_discard(1, false, false);  // before seat 1
        st_syn.players.river[1][2] = river_pack_discard(2, false, true);  // riichi decl
        st_syn.players.river[2][2] = river_pack_discard(7, false, false);  // same-turn push (8m)
        st_syn.players.river[3][2] = river_pack_discard(8, true, false);  // same-turn tsumo (9m)
        st_syn.players.riichi[1] = true;
        const bool par_18c = check_pub_parity(st_syn, p_ref, p_tpu);
        const bool ok_18c = par_18c && p_ref[34 * kTokenWidthV72 + 63] == bf_0 &&
            p_ref[35 * kTokenWidthV72 + 63] == bf_0 && p_ref[36 * kTokenWidthV72 + 63] == bf_1_6 &&
            p_ref[37 * kTokenWidthV72 + 63] == bf_0 && p_ref[7 * kTokenWidthV72 + 72] == bf_025 &&
            p_ref[8 * kTokenWidthV72 + 75] == bf_025;

        // 18d. P1 #13 hero_draws_left on discard vs claim turns (next_draw_seat = (actor+1)&3 on
        // discard turns): wall_rem=3 on discard -> 0 draws left (old bug gave 1!), wall_rem=4 -> 1;
        // claim turn as shimocha with wall_rem=1 -> 1 draw left, as toimen with wall_rem=1 -> 0.
        auto check_hero_draws =
            [&](int wall_rem_v, int actor_v, int target_v, int last_p_v, int exp_d) {
                State sd{};
                reset_state(sd);
                sd.current_player = static_cast<i8>(actor_v);
                sd.round.dealer = 0;
                sd.round.dora_indicators[0] = 0;
                sd.round.last_deck_ix = kDeadWallTiles;
                sd.round.next_deck_ix = kDeadWallTiles + wall_rem_v - 1;
                sd.round.target = static_cast<i8>(target_v);
                sd.round.last_player = static_cast<i8>(last_p_v);
                std::vector<u16> r1, t1;
                if (!check_pub_parity(sd, r1, t1)) {
                    return false;
                }
                const u16 exp_bf = token_wire_detail::float_to_bfloat16_bits(
                    v71_detail::clampf(static_cast<float>(exp_d) / 18.0F, 0.0F, 1.0F)
                );
                return r1[34 * kTokenWidthV72 + 96] == exp_bf &&
                    r1[38 * kTokenWidthV72 + 96] == exp_bf;
            };
        const bool ok_18d = check_hero_draws(0, 0, -1, -1, 0) &&
            check_hero_draws(1, 0, -1, -1, 0) && check_hero_draws(2, 0, -1, -1, 0) &&
            check_hero_draws(3, 0, -1, -1, 0) && check_hero_draws(4, 0, -1, -1, 1) &&
            check_hero_draws(7, 2, -1, -1, 1) && check_hero_draws(8, 2, -1, -1, 2) &&
            check_hero_draws(1, 1, 5, 0, 1) && check_hero_draws(1, 2, 5, 0, 0) &&
            check_hero_draws(2, 2, 5, 0, 1);

        std::printf(
            "[TEST 18] B-2a same-turn ippatsu push & desync + P1#13 hero_draws_left parity: "
            "18a=%d 18b=%d 18c=%d 18d=%d\n",
            ok_18a ? 1 : 0,
            ok_18b ? 1 : 0,
            ok_18c ? 1 : 0,
            ok_18d ? 1 : 0
        );
        if (!ok_18a || !ok_18b || !ok_18c || !ok_18d) {
            std::fprintf(stderr, "FAIL: TEST 18 B-2a / hero_draws_left check failed!\n");
            return 1;
        }
    }

    // 19. B-2b opponent open/closed melds dora, ura-dora, and red-5 parity (fact_a=false & true)
    {
        State st_md{};
        reset_state(st_md);
        st_md.current_player = 0;
        st_md.round.dealer = 0;
        st_md.round.dora_indicators[0] = 0;  // 1m -> dora = 2m (face 1)
        st_md.round.ura_dora_indicators[0] = 12;  // 4p -> ura = 5p (face 13)
        st_md.round.n_kan_doras = 0;
        // Seat 1 (opp o=0 -> row 35):
        //   Concealed hand: 1x 2m (1 omote dora) + 3x 1s (0 dora), 0 concealed red-5s.
        //   Meld 0: Pon 2m (face 1) -> +3 omote dora.
        //   Meld 1: ChiLRed on 4p (face 12 -> 4p,5p(red),6p) -> +1 ura dora (5p), +1 red-5.
        //   Meld 2: Ankan 5m (face 4, src=0, act=kTileTypesWithRed+4) -> +1 red-5.
        // Expected totals: opp_dora = 1 + 3 = 4, opp_red = 0 + 1 + 1 = 2, opp_ura = 1 (0 under fact_a).
        st_md.players.hand[1][1] = 1;
        st_md.players.hand_with_red[1][1] = 1;
        st_md.players.hand[1][18] = 3;
        st_md.players.hand_with_red[1][18] = 3;
        st_md.players.melds[1][0] = meld_make(kActionPon, 1, 3);
        st_md.players.melds[1][1] = meld_make(kActionChiLRed, 12, 3);
        st_md.players.melds[1][2] = meld_make(kTileTypesWithRed + 4, 4, 0);
        st_md.players.meld_counts[1] = 3;
        st_md.players.is_hand_concealed[1] = false;

        int mm_b2b = 0;
        for (int fa = 0; fa < 2; ++fa) {
            V72EncodeMeta m = pool.meta();
            m.privq_factorization_a = (fa != 0);
            std::vector<u16> ref_p(static_cast<std::size_t>(kPrivTokenFloatsV72), 0U);
            std::vector<u16> tpu_ext(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            encode_priv_tokens_v72(pool.tables(), st_md, pool.rules(), m, ref_p.data());
            encode_priv_extra_v72(
                pool.tables(),
                st_md,
                tpu_ext.data(),
                nullptr,
                nullptr,
                nullptr,
                &pool.rules(),
                m.privq_factorization_a
            );
            const int cmp_ext = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
            for (int r = 0; r < 39; ++r) {
                if (std::memcmp(
                        tpu_ext.data() + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                        ref_p.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                            kTokenWidthV72,
                        static_cast<std::size_t>(cmp_ext) * sizeof(u16)
                    ) != 0) {
                    ++mm_b2b;
                }
            }
            const u16 exp_red = token_wire_detail::float_to_bfloat16_bits(2.0F / 3.0F);
            const u16 exp_dora = token_wire_detail::float_to_bfloat16_bits(4.0F * 0.125F);
            const u16 exp_ura =
                token_wire_detail::float_to_bfloat16_bits(fa != 0 ? 0.0F : (1.0F * 0.125F));
            const u16 exp_dr = token_wire_detail::float_to_bfloat16_bits(6.0F * 0.125F);
            const u16* r35_ext = tpu_ext.data() + 35U * kTpuPrivExtraColsV72;
            if (r35_ext[4] != exp_red || r35_ext[5] != exp_dora || r35_ext[6] != exp_ura ||
                r35_ext[11] != exp_dr) {
                ++mm_b2b;
            }
        }
        std::printf("[TEST 19] B-2b opp_dora/ura/red open melds parity: mismatches=%d\n", mm_b2b);
        if (mm_b2b != 0) {
            std::fprintf(stderr, "FAIL: TEST 19 B-2b opp_dora/ura/red open melds check failed!\n");
            return 1;
        }
    }

    // 20. B-2c strictly public Ryuuiisou guard v72_s3_full_perm_allowed (zero hidden-hand leak)
    {
        State st_g{};
        reset_state(st_g);
        st_g.current_player = 0;
        const bool base_ok = v72_s3_full_perm_allowed(st_g);

        // Stuff 12 green tiles into opponent seat 1's HIDDEN hand -> MUST NOT affect result!
        st_g.players.hand[1][19] = 4;  // 2s
        st_g.players.hand[1][20] = 4;  // 3s
        st_g.players.hand[1][32] = 4;  // Hatsu
        const bool hidden_opp_no_leak = v72_s3_full_perm_allowed(st_g);

        // 6 green tiles in HERO seat 0's hand -> MUST restrict (false)!
        st_g.players.hand[0][19] = 3;
        st_g.players.hand[0][20] = 3;
        const bool hero_blocked = !v72_s3_full_perm_allowed(st_g);
        st_g.players.hand[0][19] = 0;
        st_g.players.hand[0][20] = 0;

        // 2 green public melds (6 green tiles) on opponent seat 2 -> MUST restrict (false)!
        st_g.players.melds[2][0] = meld_make(kActionPon, 19, 3);  // Pon 2s (3 green)
        st_g.players.melds[2][1] = meld_make(kActionPon, 32, 3);  // Pon Hatsu (3 green)
        st_g.players.meld_counts[2] = 2;
        const bool opp_2meld_blocked = !v72_s3_full_perm_allowed(st_g);
        st_g.players.meld_counts[2] = 0;
        st_g.players.melds[2][0] = kEmptyMeld;
        st_g.players.melds[2][1] = kEmptyMeld;

        // 1 pure-green meld + 6 exclusively non-green river discards on opponent seat 3 -> false;
        // once seat 3 discards a green tile (2s) into their river -> true!
        st_g.players.melds[3][0] = meld_make(kActionPon, 32, 3);  // Pon Hatsu (3 green)
        st_g.players.meld_counts[3] = 1;
        for (int s = 0; s < 6; ++s) {
            st_g.players.river[3][s] = river_pack_discard(s, false, false);  // 1m..6m (non-green)
        }
        st_g.players.discard_counts[3] = 6;
        const bool opp_river_tell_blocked = !v72_s3_full_perm_allowed(st_g);
        st_g.players.river[3][6] = river_pack_discard(19, false, false);  // 2s (green discard)
        st_g.players.discard_counts[3] = 7;
        const bool opp_green_disc_unblocked = v72_s3_full_perm_allowed(st_g);

        std::printf(
            "[TEST 20] B-2c public v72_s3_full_perm_allowed: base=%d no_leak=%d hero=%d "
            "opp2m=%d tell=%d unblock=%d\n",
            base_ok ? 1 : 0,
            hidden_opp_no_leak ? 1 : 0,
            hero_blocked ? 1 : 0,
            opp_2meld_blocked ? 1 : 0,
            opp_river_tell_blocked ? 1 : 0,
            opp_green_disc_unblocked ? 1 : 0
        );
        if (!base_ok || !hidden_opp_no_leak || !hero_blocked || !opp_2meld_blocked ||
            !opp_river_tell_blocked || !opp_green_disc_unblocked) {
            std::fprintf(stderr, "FAIL: TEST 20 B-2c public Ryuuiisou guard check failed!\n");
            return 1;
        }
    }

    // 21. TPU-DEF-3 WorkPool::busy_ fail-fast nested & concurrent reentrancy guard
    {
        WorkPool wp_single(1);
        bool single_nested_threw = false;
        wp_single.parallel_for_dynamic(8, 8, [&](int, int) {
            single_nested_threw = expect_throws<std::logic_error>(
                [&] {
                    wp_single.parallel_for_dynamic(4, 4, [&](int, int) {});
                },
                "WorkPool(1) nested reentrancy"
            );
        });

        WorkPool wp(4);
        std::atomic<int> nested_throws{0};
        wp.parallel_for_dynamic(64, 4, [&](int lo, int) {
            if (lo == 0) {
                if (expect_throws<std::logic_error>(
                        [&] {
                            wp.parallel_for_dynamic(8, 4, [&](int, int) {});
                        },
                        "WorkPool(4) nested reentrancy"
                    )) {
                    nested_throws.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });

        std::atomic<bool> in_outer{false};
        std::atomic<bool> release_outer{false};
        std::thread outer_thr([&] {
            wp.parallel_for_dynamic(64, 8, [&](int lo, int) {
                if (lo == 0) {
                    in_outer.store(true, std::memory_order_release);
                    while (!release_outer.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
            });
        });
        while (!in_outer.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        const bool concurrent_threw = expect_throws<std::logic_error>(
            [&] {
                wp.parallel_for_dynamic(16, 4, [&](int, int) {});
            },
            "WorkPool(4) concurrent reentrancy"
        );
        release_outer.store(true, std::memory_order_release);
        outer_thr.join();

        // Subsequent call after outer finishes must succeed (RAII released busy_ cleanly)
        std::atomic<int> post_sum{0};
        wp.parallel_for_dynamic(32, 4, [&](int lo, int hi) {
            post_sum.fetch_add(hi - lo, std::memory_order_relaxed);
        });
        const bool post_ok = (post_sum.load() == 32);

        std::printf(
            "[TEST 21] TPU-DEF-3 WorkPool::busy_ guard: single_nested=%d multi_nested=%d "
            "concurrent=%d post_ok=%d\n",
            single_nested_threw ? 1 : 0,
            nested_throws.load(),
            concurrent_threw ? 1 : 0,
            post_ok ? 1 : 0
        );
        if (!single_nested_threw || nested_throws.load() != 1 || !concurrent_threw || !post_ok) {
            std::fprintf(stderr, "FAIL: TEST 21 TPU-DEF-3 WorkPool::busy_ guard failed!\n");
            return 1;
        }
    }

    // 22. Pre-Launch Bug Gate regression suite: P0-R2B-02, P1-02, P1-03, P1-16, P1-30
    {
        auto bf16_to_f32 = [](u16 b) -> float {
            const u32 u = static_cast<u32>(b) << 16U;
            float f = 0.0F;
            std::memcpy(&f, &u, sizeof(float));
            return f;
        };

        // 22a. P0-R2B-02: peek_seat_draw_ix Kan last_deck_ix clamp + !fact_a wall_bag sum == wall_rem
        {
            i8 deck[kPhysicalTiles];
            for (int i = 0; i < kPhysicalTiles; ++i) {
                deck[i] = static_cast<i8>(i % kTileTypes);
            }
            for (int ix = 16; ix <= 82; ++ix) {
                deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
            }
            deck[14] = 0;
            deck[15] = 1;
            deck[83] = 2;
            const u8 cnt4[4] =
                {0U, 17U, 0U, 0U};  // primary for seat 1 (dealer=0): 83-(68+1)=14 < 16
            const int ix_live = peek_seat_draw_ix(deck, cnt4, 0, 1, 16);
            deck[83] = static_cast<i8>(kDrawnDeckSentinel);
            const int ix_exhaust = peek_seat_draw_ix(deck, cnt4, 0, 1, 16);
            if (ix_live != 83 || ix_exhaust != 15) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 22a peek_seat_draw_ix Kan clamp got (%d, %d), expected (83, 15)\n",
                    ix_live,
                    ix_exhaust
                );
                return 1;
            }

            // !fact_a wall_bag under per_seat_queues=1, n_kan=4 (ld=18, nd=18 -> wall_rem=1),
            // where [14..17] were drawn prior to Kans leaving 5 undrawn tiles in [18..83].
            State sw{};
            reset_state(sw);
            sw.round.per_seat_queues = 1U;
            sw.round.last_deck_ix = 18;
            sw.round.next_deck_ix = 18;
            sw.players.n_kan[0] = 4;
            for (int ix = 14; ix <= 83; ++ix) {
                sw.round.deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
            }
            // Leave 5 undrawn slots in [18..83]; only the highest 1 (wall_rem=1) may enter wall_bag.
            sw.round.deck[18] = 0;
            sw.round.deck[20] = 1;
            sw.round.deck[25] = 2;
            sw.round.deck[30] = 3;
            sw.round.deck[80] = 4;
            V72EncodeMeta meta_no_fa = pool.meta();
            meta_no_fa.privq_factorization_a = false;
            std::vector<u16> ref_priv(static_cast<std::size_t>(kPrivTokenFloatsV72), 0U);
            std::vector<u16> tpu_ext(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            encode_priv_tokens_v72(pool.tables(), sw, pool.rules(), meta_no_fa, ref_priv.data());
            encode_priv_extra_v72(
                pool.tables(),
                sw,
                tpu_ext.data(),
                nullptr,
                nullptr,
                nullptr,
                &pool.rules(),
                false
            );
            float bag_sum = 0.0F;
            for (int f = 0; f < kTileTypes; ++f) {
                bag_sum +=
                    bf16_to_f32(tpu_ext[static_cast<std::size_t>(f * kTpuPrivExtraColsV72 + 3)]) *
                    4.0F;
            }
            bool priv_parity = true;
            for (int r = 0; r < kTpuTokenCountV72; ++r) {
                if (std::memcmp(
                        tpu_ext.data() + static_cast<std::size_t>(r * kTpuPrivExtraColsV72),
                        ref_priv.data() +
                            static_cast<std::size_t>(r * kPrivTokenWidthV72 + kTokenWidthV72),
                        static_cast<std::size_t>(kTpuPrivExtraColsV72) * sizeof(u16)
                    ) != 0) {
                    priv_parity = false;
                    break;
                }
            }
            if (bag_sum != 1.0F || !priv_parity) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 22a !fact_a wall_bag sum=%.2f (expected 1.0) parity=%d\n",
                    bag_sum,
                    priv_parity ? 1 : 0
                );
                return 1;
            }
        }

        // 22b. P1-02: Claim-window PASSED_THIS_CYCLE (downstream Ron seat) + is_self_kan_action
        {
            auto push_act = [](State& s, int p, int act, int tg) {
                const int stp = s.round.round_step++;
                s.round.action_history[0][stp] = static_cast<i8>(p);
                s.round.action_history[1][stp] = static_cast<i8>(act);
                s.round.action_history[2][stp] = static_cast<i8>(tg);
            };
            auto push_disc_s = [&](State& s, int p, int tile37, bool tsumo, bool rii) {
                const int slot = static_cast<int>(s.players.discard_counts[p]);
                s.players.river[p][slot] = river_pack_discard(tile37, tsumo, rii);
                s.players.discard_counts[p] = static_cast<i8>(slot + 1);
                push_act(s, p, tile37, tsumo ? 1 : 0);
            };

            // Claim window: last_player=0 discards 5m(4), actor=2 (Hero), seat 1 strictly between,
            // seat 3 downstream & in Riichi (can still Ron/Double-Ron 5m!).
            State sc{};
            reset_state(sc);
            sc.current_player = 2;
            sc.round.last_player = 0;
            sc.round.target = 4;
            sc.round.kan_declared = false;
            push_act(sc, 3, kActionRiichi, -1);
            push_disc_s(sc, 3, 27, false, true);
            sc.players.riichi[3] = true;
            push_disc_s(sc, 0, 4, false, false);

            std::vector<u16> ref_p(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            std::vector<u16> tpu_p(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            encode_actor_tokens_v72(
                pool.tables(),
                sc,
                pool.rules(),
                pool.meta(),
                false,
                ref_p.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                sc,
                pool.rules(),
                pool.meta(),
                false,
                tpu_p.data()
            );
            auto atc = [&](int r, int c) -> float {
                return bf16_to_f32(tpu_p[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]);
            };
            // Relative to actor=2: o=0 is seat 3 (downstream), o=1 is seat 0 (discarder), o=2 is seat 1 (between)
            const bool claim_ok = (atc(4, 96) == 0.0F) && (atc(4, 97) == 0.0F) &&
                (atc(4, 98) == 1.0F) && (atc(4, 108) == 1.0F) &&
                (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
            if (!claim_ok) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 22b claim-window PASSED_THIS_CYCLE failed (c96=%.2f c97=%.2f "
                    "c98=%.2f c108=%.2f)\n",
                    atc(4, 96),
                    atc(4, 97),
                    atc(4, 98),
                    atc(4, 108)
                );
                return 1;
            }

            // Self-kan action (Ankan 3m = kTileTypesWithRed + 2) must terminate BOTH:
            // (a) passed_mask immediately on the Chankan turn (before any post-kan discard), and
            // (b) pc_tsumo_streak after a post-kan tsumogiri so pre-kan tsumogiris do not leak.
            State sk_ch{};
            reset_state(sk_ch);
            sk_ch.current_player = 0;
            sk_ch.round.last_player = 1;
            sk_ch.round.target = 2;
            sk_ch.round.kan_declared = true;
            push_disc_s(sk_ch, 2, 26, false, false);  // pre-kan discard by seat 2 (must NOT leak!)
            push_act(sk_ch, 1, kTileTypesWithRed + 2, -1);  // seat 1 Ankan 3m
            encode_actor_tokens_v72(
                pool.tables(),
                sk_ch,
                pool.rules(),
                pool.meta(),
                false,
                ref_p.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                sk_ch,
                pool.rules(),
                pool.meta(),
                false,
                tpu_p.data()
            );
            const bool chankan_ok = (atc(26, 96) == 0.0F) &&
                (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
            if (!chankan_ok) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 22b self-kan Chankan passed_mask leaked (c96_9s=%.2f)\n",
                    atc(26, 96)
                );
                return 1;
            }

            State sk{};
            reset_state(sk);
            sk.current_player = 0;
            sk.players.melds[1][0] = meld_make(kActionPon, 27, 3);
            sk.players.meld_counts[1] = 1;
            push_disc_s(sk, 1, 9, true, false);  // pre-kan tsumogiri (must NOT leak!)
            push_disc_s(sk, 2, 26, false, false);
            push_act(sk, 1, kTileTypesWithRed + 2, -1);  // seat 1 Ankan 3m
            push_disc_s(sk, 1, 15, true, false);  // 1 post-kan tsumogiri
            encode_actor_tokens_v72(
                pool.tables(),
                sk,
                pool.rules(),
                pool.meta(),
                false,
                ref_p.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                sk,
                pool.rules(),
                pool.meta(),
                false,
                tpu_p.data()
            );
            const float exp_streak =
                bf16_to_f32(token_wire_detail::float_to_bfloat16_bits(1.0F / 12.0F));
            const bool kan_ok = (atc(26, 96) == 0.0F) && (atc(35, 105) == exp_streak) &&
                (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
            if (!kan_ok) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 22b self-kan streak reset failed (c96_9s=%.2f streak=%.4f "
                    "exp=%.4f)\n",
                    atc(26, 96),
                    atc(35, 105),
                    exp_streak
                );
                return 1;
            }
        }

        // 22c. P1-03: Honor danger scaling, 1/9/3/7 Kabe, and threatening-only Early Sotogawa
        {
            auto push_disc_k = [](State& s, int p, int tile37) {
                const int slot = static_cast<int>(s.players.discard_counts[p]);
                s.players.river[p][slot] = river_pack_discard(tile37, false, false);
                s.players.discard_counts[p] = static_cast<i8>(slot + 1);
                const int stp = s.round.round_step++;
                s.round.action_history[0][stp] = static_cast<i8>(p);
                s.round.action_history[1][stp] = static_cast<i8>(tile37);
                s.round.action_history[2][stp] = 0;
            };
            State sk{};
            reset_state(sk);
            sk.current_player = 0;
            sk.players.riichi[1] =
                true;  // threatening seat 1 (has empty river -> honors not genbutsu)
            // Place honors in Hero's hand + seat 2 river (not seat 1's river):
            // 27 (East): seen=4 -> 0.0; 28 (South): seen=3 -> 0.15; 29 (West): seen=2 -> 0.5; 30 (North): seen=1 -> 1.0
            sk.players.hand[0][27] = 4;
            sk.players.hand_with_red[0][27] = 4;
            sk.players.hand[0][28] = 3;
            sk.players.hand_with_red[0][28] = 3;
            sk.players.hand[0][29] = 2;
            sk.players.hand_with_red[0][29] = 2;
            sk.players.hand[0][30] = 1;
            sk.players.hand_with_red[0][30] = 1;
            // 1/9/3/7 Kabe:
            //   4x 3m (face 2) -> 1m (face 0) NO_CHANCE via max(seen[1], seen[2])==4!
            //   3x 7s (face 24) -> 9s (face 26) ONE_CHANCE via max(seen[25], seen[24])==3!
            //   4x 4p (face 12) alone -> 3p (face 11) STILL live 1p-2p penchan -> NO_CHANCE=0, ONE_CHANCE=0!
            sk.players.hand[0][2] = 4;
            sk.players.hand_with_red[0][2] = 4;
            for (int i = 0; i < 3; ++i) {
                push_disc_k(sk, 2, 24);
            }
            for (int i = 0; i < 4; ++i) {
                push_disc_k(sk, 3, 12);
            }
            // Non-threatening seat 2 early 6s (23) -> 7s/8s/9s sotogawa must stay 0.0!
            push_disc_k(sk, 2, 23);

            std::vector<u16> ref_p(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            std::vector<u16> tpu_p(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            encode_actor_tokens_v72(
                pool.tables(),
                sk,
                pool.rules(),
                pool.meta(),
                false,
                ref_p.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                sk,
                pool.rules(),
                pool.meta(),
                false,
                tpu_p.data()
            );
            auto atk = [&](int r, int c) -> float {
                return bf16_to_f32(tpu_p[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]);
            };
            const float bf_015 = bf16_to_f32(token_wire_detail::float_to_bfloat16_bits(0.15F));
            const bool k1_ok = (atk(27, 108) == 0.0F) && (atk(28, 108) == bf_015) &&
                (atk(29, 108) == 0.5F) && (atk(30, 108) == 1.0F) && (atk(0, 100) == 1.0F) &&
                (atk(0, 101) == 0.0F) && (atk(26, 100) == 0.0F) && (atk(26, 101) == 1.0F) &&
                (atk(11, 100) == 0.0F) && (atk(11, 101) == 0.0F) && (atk(25, 102) == 0.0F) &&
                (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
            if (!k1_ok) {
                std::fprintf(stderr, "FAIL: TEST 22c P1-03 phase-1 check failed!\n");
                return 1;
            }
            // Now block 1p-2p penchan (4x 1p in river) AND make seat 2 threatening (2 open melds):
            // 3p (11) becomes NO_CHANCE=1.0 and 8s (25) EARLY_SOTOGAWA becomes 1.0!
            for (int i = 0; i < 4; ++i) {
                push_disc_k(sk, 3, 9);
            }
            sk.players.melds[2][0] = meld_make(kActionPon, 31, 3);
            sk.players.melds[2][1] = meld_make(kActionPon, 32, 3);
            sk.players.meld_counts[2] = 2;
            encode_actor_tokens_v72(
                pool.tables(),
                sk,
                pool.rules(),
                pool.meta(),
                false,
                ref_p.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                sk,
                pool.rules(),
                pool.meta(),
                false,
                tpu_p.data()
            );
            const bool k2_ok = (atk(11, 100) == 1.0F) && (atk(11, 101) == 0.0F) &&
                (atk(25, 102) == 1.0F) &&
                (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
            if (!k2_ok) {
                std::fprintf(stderr, "FAIL: TEST 22c P1-03 phase-2 check failed!\n");
                return 1;
            }
        }

        // 22d. P1-30 (no_red_4p 5-tile Ankan + b1_cd1) & P1-16 (AlignedSlab shared_ptr lifetime)
        {
            i8 h37[kTileTypesWithRed] = {};
            h37[4] = 4;  // 4 black 5m, 0 red 5m (no_red_4p)
            if (!hand_can_closed_kan(h37, 4)) {
                std::fprintf(stderr, "FAIL: TEST 22d no_red_4p hand_can_closed_kan(5m) false!\n");
                return 1;
            }
            hand_closed_kan(h37, 4);
            if (h37[4] != 0 || h37[34] != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 22d no_red_4p hand_closed_kan corrupted counts (%d, %d)\n",
                    static_cast<int>(h37[4]),
                    static_cast<int>(h37[34])
                );
                return 1;
            }

            State snr{};
            reset_state(snr);
            RuleConfig nr_rules = pool.rules();
            nr_rules.use_red_fives = false;
            std::vector<u16> nr_ext(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            std::vector<u8> b1_cd1(4U * 37U, 0xFFU);
            encode_priv_extra_v72(
                pool.tables(),
                snr,
                nr_ext.data(),
                b1_cd1.data(),
                nullptr,
                nullptr,
                &nr_rules,
                true
            );
            bool nr_ok = (b1_cd1[3 * 37 + 4] == 4U) && (b1_cd1[3 * 37 + 13] == 4U) &&
                (b1_cd1[3 * 37 + 22] == 4U);
            for (int z = 0; z < 4; ++z) {
                for (int r = 34; r < 37; ++r) {
                    if (b1_cd1[static_cast<std::size_t>(z * 37 + r)] != 0U) {
                        nr_ok = false;
                    }
                }
            }
            if (!nr_ok) {
                std::fprintf(stderr, "FAIL: TEST 22d no_red_4p b1_cd1 hallucinated red-5s!\n");
                return 1;
            }

            AlignedSlab<u32> slab(16U);
            slab.ptr[0] = 0xDEADBEEFU;
            std::shared_ptr<void> hold = slab.owner;
            const u32* old_ptr = slab.ptr;
            slab.allocate(2048U);  // force reallocation
            slab.reset();
            if (!hold || hold.use_count() != 1L || *old_ptr != 0xDEADBEEFU) {
                std::fprintf(stderr, "FAIL: TEST 22d AlignedSlab shared_ptr lifetime failed!\n");
                return 1;
            }
        }

        std::printf(
            "[TEST 22] Pre-Launch Bug Gate OK: P0-R2B-02 + P1-02 + P1-03 + P1-16 + P1-30!\n"
        );
    }

    // 23. Stage 2B (wire_version=6, 128-wide Public / 144-wide PrivQ): bit-exact 39x128 parity,
    //     South-4 CertBottom / CertTop / ends_game, zero face-down ura-dora leakage, and
    //     per-discard / 13-tile claim-wait dama-yaku exactness.
    {
        static_assert(kWireVersionV72 == 6, "Stage 2B requires kWireVersionV72 == 6");
        static_assert(kTpuTokenWidthV72 == 128, "Stage 2B requires 128-wide public wire");
        static_assert(kTpuPrivTokenWidthV72 == 144, "Stage 2B requires 144-wide priv wire");

        auto set_hand_tiles = [](State& s, int p, const std::vector<int>& tiles37) {
            std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
            std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
            for (int t : tiles37) {
                ++s.players.hand_with_red[p][t];
                ++s.players.hand[p][to_tile_type(t)];
            }
        };

        auto encode_and_check_parity =
            [&](const State& s, bool pub_view, std::vector<u16>& out_tpu, const char* tag) -> bool {
            std::vector<u16> out_ref(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            out_tpu.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            encode_actor_tokens_v72(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                out_ref.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                out_tpu.data()
            );
            if (std::memcmp(
                    out_ref.data(),
                    out_tpu.data(),
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL: TEST 23 (%s) 39x128 parity mismatch vs ref!\n", tag);
                return false;
            }
            for (int r = 0; r < 39; ++r) {
                const int zero_c0 =
                    pub_view ? 112 : ((r < 34) ? 126 : ((r == 34) ? 128 : ((r < 38) ? 115 : 126)));
                for (int c = zero_c0; c < 128; ++c) {
                    if (out_tpu[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)] != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL: TEST 23 (%s) non-zero reserved/pub col r=%d c=%d!\n",
                            tag,
                            r,
                            c
                        );
                        return false;
                    }
                }
            }
            return true;
        };

        auto at128 = [](const std::vector<u16>& tok, int r, int c) -> float {
            return v72_detail::bf16_bits_to_float(
                tok[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]
            );
        };

        // 23a. South-4 Tsumo CertBottom (4th-place game-ending Tsumo with live_wall > 0)
        {
            State st{};
            reset_state(st);
            st.current_player = 0;
            st.round.round = 7;
            st.round.round_limit = 7;
            st.round.dealer = 3;
            st.round.score[0] = 120;
            st.round.score[1] = 260;
            st.round.score[2] = 310;
            st.round.score[3] = 310;
            st.round.dora_indicators[0] = 27;
            st.round.next_deck_ix = kDeadWallTiles + 19;  // live_wall = 20
            st.players.riichi[0] = false;
            st.players.fan[0][kWinCurrentTile] = 2;
            st.players.fu[0][kWinCurrentTile] = 30;
            st.legal_action_mask[kActionTsumo] = 1;

            std::vector<u16> tok;
            if (!encode_and_check_parity(st, false, tok, "23a-cert-bottom")) {
                return 1;
            }
            const bool ok_23a = (at128(tok, 34, 112) == 0.25F) && (at128(tok, 34, 113) == 0.125F) &&
                (at128(tok, 34, 114) == 1.0F) && (at128(tok, 34, 115) == 0.0F) &&
                (at128(tok, 38, 112) == 1.0F) && (at128(tok, 38, 113) == 0.0F) &&
                (at128(tok, 38, 114) == 1.0F) && (at128(tok, 38, 115) == 0.0F) &&
                (at128(tok, 38, 116) == 1.0F);
            if (!ok_23a) {
                std::fprintf(stderr, "FAIL: TEST 23a South-4 CertBottom values mismatch!\n");
                return 1;
            }

            // 23b. South-4 Mangan Tsumo escaping 4th to 1st (wins_1st=1, escapes_4th=1, cert_bottom=0)
            st.round.score[0] = 240;
            st.round.score[1] = 250;
            st.round.score[2] = 255;
            st.round.score[3] = 255;
            st.players.fan[0][kWinCurrentTile] = 4;
            st.players.fu[0][kWinCurrentTile] = 40;
            if (!encode_and_check_parity(st, false, tok, "23b-wins-1st")) {
                return 1;
            }
            const bool ok_23b = (at128(tok, 34, 112) == 0.5F) && (at128(tok, 34, 113) == 0.5F) &&
                (at128(tok, 34, 114) == 0.0F) && (at128(tok, 34, 115) == 1.0F) &&
                (at128(tok, 38, 112) == 1.0F) && (at128(tok, 38, 113) == 1.0F) &&
                (at128(tok, 38, 114) == 0.0F) && (at128(tok, 38, 115) == 1.0F) &&
                (at128(tok, 38, 116) == 0.0F);
            if (!ok_23b) {
                std::fprintf(stderr, "FAIL: TEST 23b South-4 wins_1st values mismatch!\n");
                return 1;
            }

            // 23b2. Tenhou (allow_double_ron=true) South-4 4th-place non-Riichi Ron must still
            // set Match[38, 116] (still_4th_ends=1.0), while keeping Match[38, 115] (wins_1st=0.0)
            // conservative on a 1st-place Ron.
            State st_ron{};
            reset_state(st_ron);
            st_ron.current_player = 0;
            st_ron.round.round = 7;
            st_ron.round.round_limit = 7;
            st_ron.round.dealer = 3;
            st_ron.round.last_player = 1;
            st_ron.round.target = 0;
            st_ron.round.score[0] = 120;
            st_ron.round.score[1] = 260;
            st_ron.round.score[2] = 310;
            st_ron.round.score[3] = 310;
            st_ron.round.dora_indicators[0] = 27;
            st_ron.round.next_deck_ix = kDeadWallTiles + 19;
            st_ron.players.riichi[0] = false;
            st_ron.players.fan[0][kWinCurrentTile] = 2;
            st_ron.players.fu[0][kWinCurrentTile] = 30;
            st_ron.legal_action_mask[kActionRon] = 1;
            if (!encode_and_check_parity(st_ron, false, tok, "23b2-tenhou-ron-still4th")) {
                return 1;
            }
            if (at128(tok, 38, 112) != 1.0F || at128(tok, 38, 113) != 0.0F ||
                at128(tok, 38, 114) != 0.0F || at128(tok, 38, 115) != 0.0F ||
                at128(tok, 38, 116) != 1.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 23b2 Tenhou South-4 4th-place Ron still_4th_ends mismatch!\n"
                );
                return 1;
            }
            st_ron.round.score[0] = 240;
            st_ron.round.score[1] = 250;
            st_ron.round.score[2] = 255;
            st_ron.round.score[3] = 255;
            st_ron.players.fan[0][kWinCurrentTile] = 4;
            st_ron.players.fu[0][kWinCurrentTile] = 40;
            if (!encode_and_check_parity(st_ron, false, tok, "23b2-tenhou-ron-wins1st")) {
                return 1;
            }
            if (at128(tok, 38, 112) != 1.0F || at128(tok, 38, 113) != 1.0F ||
                at128(tok, 38, 115) != 0.0F || at128(tok, 38, 116) != 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 23b2 Tenhou South-4 1st-place Ron wins_1st must stay "
                    "conservative!\n"
                );
                return 1;
            }
        }

        // 23c. Zero face-down ura-dora leakage on Riichi Ron when flipping ura_dora_indicators
        {
            auto make_riichi_ron_state = [&](i8 ura_ind) -> State {
                State s{};
                reset_state(s);
                s.current_player = 0;
                s.round.round = 0;
                s.round.dealer = 0;
                s.round.last_player = 1;
                s.round.target = 0;  // 1m Ron
                s.round.dora_indicators[0] = 10;  // 2p -> omote dora 3p (1 copy in hand)
                s.round.ura_dora_indicators[0] = ura_ind;
                s.round.next_deck_ix = kDeadWallTiles + 30;
                // 13-tile concealed hand waiting on 1m/4m/7m (Ittsuu 2 + Riichi 1 + Pinfu 1 + 1 omote dora = 5 han)
                set_hand_tiles(s, 0, {0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12});
                s.players.riichi[0] = true;
                s.players.is_hand_concealed[0] = true;
                s.players.river[1][0] =
                    river_pack_discard(0, false, false);  // 1m discard by seat 1
                s.players.discard_counts[1] = 1;
                s.legal_action_mask[kActionRon] = 1;

                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                dora_indicators_for_state(s, ind, ura);
                i8 rows[2][kTileTypes] = {};
                dora_rows(pool.rules(), ind, ura, rows);
                i8 dora_sel[kTileTypes] = {};
                select_dora(rows, true, dora_sel);
                const YakuValue yv =
                    judge_hand(pool.tables(), s, pool.rules(), 0, true, 0, dora_sel);
                s.players.has_yaku[0][kWinCurrentTile] = yv.has_yaku;
                s.players.fan[0][kWinCurrentTile] = yv.fan;
                s.players.fu[0][kWinCurrentTile] = yv.fu;
                return s;
            };
            const State su0 = make_riichi_ron_state(27);  // ura=South (0 hits -> fan_raw=4)
            const State su3 = make_riichi_ron_state(8);  // ura=1m (3 hits -> fan_raw=7)
            if (su3.players.fan[0][kWinCurrentTile] != su0.players.fan[0][kWinCurrentTile] + 3) {
                std::fprintf(stderr, "FAIL: TEST 23c setup expected +3 ura dora delta!\n");
                return 1;
            }
            std::vector<u16> tok_u0;
            std::vector<u16> tok_u3;
            std::vector<u16> tok_pub;
            if (!encode_and_check_parity(su0, false, tok_u0, "23c-ura0") ||
                !encode_and_check_parity(su3, false, tok_u3, "23c-ura3") ||
                !encode_and_check_parity(su3, true, tok_pub, "23c-public-view")) {
                return 1;
            }
            if (std::memcmp(
                    tok_u0.data(),
                    tok_u3.data(),
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 23c face-down ura_dora_indicators leaked into public wire!\n"
                );
                return 1;
            }
            if (at128(tok_u0, 34, 112) != 0.625F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 23c expected pre-ura 5 han (0.625F), got %.4f!\n",
                    static_cast<double>(at128(tok_u0, 34, 112))
                );
                return 1;
            }
        }

        // 23d. Dama-yaku exactness: Pinfu+Tanyao vs No-Yaku vs Open Yakuhai vs 13-tile claim (seen=4)
        {
            // Case 1: Concealed 14-tile Pinfu+Tanyao (discard 9s=26 -> waits 3s/6s, 2 han dama / 3 han riichi)
            State sd1{};
            reset_state(sd1);
            sd1.current_player = 0;
            sd1.round.round = 0;
            sd1.round.dealer = 0;
            sd1.round.dora_indicators[0] = 27;
            sd1.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand_tiles(sd1, 0, {1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 14, 21, 22, 26});
            sd1.legal_action_mask[26] = 1;
            std::vector<u16> tok;
            if (!encode_and_check_parity(sd1, false, tok, "23d-pinfu-tanyao")) {
                return 1;
            }
            if (at128(tok, 26, 112) != 1.0F || at128(tok, 26, 113) != 0.25F ||
                at128(tok, 26, 114) != 0.375F || at128(tok, 38, 117) != 0.25F) {
                std::fprintf(stderr, "FAIL: TEST 23d Pinfu+Tanyao dama-yaku mismatch!\n");
                return 1;
            }

            // Case 2: Concealed 14-tile No-Yaku (discard North=30 -> kanchan 79s waiting 8s, 0 dama / 1 riichi)
            State sd2{};
            reset_state(sd2);
            sd2.current_player = 0;
            sd2.round.round = 0;
            sd2.round.dealer = 0;
            sd2.round.dora_indicators[0] = 27;
            sd2.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand_tiles(sd2, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
            sd2.legal_action_mask[30] = 1;
            if (!encode_and_check_parity(sd2, false, tok, "23d-no-yaku")) {
                return 1;
            }
            if (at128(tok, 30, 112) != 0.0F || at128(tok, 30, 113) != 0.0F ||
                at128(tok, 30, 114) != 0.125F || at128(tok, 38, 117) != 0.0F) {
                std::fprintf(stderr, "FAIL: TEST 23d No-Yaku dama-yaku mismatch!\n");
                return 1;
            }

            // Case 3: Open hand Yakuhai Pon (Haku=31, discard 9m=8 -> 1 han dama, 0 riichi)
            State sd3{};
            reset_state(sd3);
            sd3.current_player = 0;
            sd3.round.round = 0;
            sd3.round.dealer = 0;
            sd3.round.dora_indicators[0] = 27;
            sd3.round.next_deck_ix = kDeadWallTiles + 40;
            sd3.players.melds[0][0] = meld_make(kActionPon, 31, 1);
            sd3.players.meld_counts[0] = 1;
            sd3.players.is_hand_concealed[0] = false;
            set_hand_tiles(sd3, 0, {0, 1, 2, 12, 13, 14, 19, 19, 24, 25, 8});
            sd3.legal_action_mask[8] = 1;
            if (!encode_and_check_parity(sd3, false, tok, "23d-open-yakuhai")) {
                return 1;
            }
            if (at128(tok, 8, 112) != 1.0F || at128(tok, 8, 113) != 0.125F ||
                at128(tok, 8, 114) != 0.0F || at128(tok, 38, 117) != 0.125F) {
                std::fprintf(stderr, "FAIL: TEST 23d Open Yakuhai dama-yaku mismatch!\n");
                return 1;
            }

            // Case 4: 13-tile claim node with 4th-copy Ron wait (seen[3s=20] == 4 -> still exact 1/0 yaku & han)
            State sd4{};
            reset_state(sd4);
            sd4.current_player = 0;
            sd4.round.round = 0;
            sd4.round.dealer = 0;
            sd4.round.dora_indicators[0] = 27;
            sd4.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand_tiles(sd4, 0, {1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 14, 21, 22});
            for (int i = 0; i < 4; ++i) {
                sd4.players.river[1][i] = river_pack_discard(20, false, false);  // 4x 3s visible
            }
            sd4.players.discard_counts[1] = 4;
            sd4.legal_action_mask[kActionPass] = 1;
            if (!encode_and_check_parity(sd4, false, tok, "23d-claim-seen4")) {
                return 1;
            }
            if (at128(tok, 20, 112) != 1.0F || at128(tok, 20, 113) != 0.25F ||
                at128(tok, 20, 114) != 0.375F || at128(tok, 23, 112) != 1.0F ||
                at128(tok, 23, 113) != 0.25F || at128(tok, 23, 114) != 0.375F ||
                at128(tok, 38, 117) != 0.25F) {
                std::fprintf(stderr, "FAIL: TEST 23d 13-tile claim-wait dama-yaku mismatch!\n");
                return 1;
            }
        }

        std::printf(
            "[TEST 23] Stage 2B 128-Wide Wire OK: 39x128 parity + CertBottom/CertTop + "
            "0%% ura leakage + Pinfu/Tanyao/Yakuhai/No-Yaku/Claim4 dama-yaku!\n"
        );
    }

    // 24. Stage 2B+ (wire_version=6, zero-ABI free slots): 100% bit-exact 39x128 CPU vs TPU host
    //     parity across seeded claim nodes, tenpai discard nodes, and South-4 Ryukyoku nodes.
    {
        auto set_hand24 = [](State& s, int p, const std::vector<int>& tiles37) {
            std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
            std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
            for (int t : tiles37) {
                ++s.players.hand_with_red[p][t];
                ++s.players.hand[p][to_tile_type(t)];
            }
        };
        auto check_parity24 =
            [&](const State& s, bool pub_view, std::vector<u16>& out_tpu, const char* tag) -> bool {
            std::vector<u16> out_ref(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            out_tpu.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            encode_actor_tokens_v72(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                out_ref.data()
            );
            encode_actor_tokens_v72_fast(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                out_tpu.data()
            );
            int mismatches = 0;
            for (int i = 0; i < kTpuTokenFloatsV72; ++i) {
                if (out_ref[static_cast<std::size_t>(i)] != out_tpu[static_cast<std::size_t>(i)]) {
                    if (mismatches < 4) {
                        std::fprintf(
                            stderr,
                            "FAIL: TEST 24 (%s) mismatch r=%d c=%d ref=0x%04x tpu=0x%04x\n",
                            tag,
                            i / kTpuTokenWidthV72,
                            i % kTpuTokenWidthV72,
                            static_cast<unsigned int>(out_ref[static_cast<std::size_t>(i)]),
                            static_cast<unsigned int>(out_tpu[static_cast<std::size_t>(i)])
                        );
                    }
                    ++mismatches;
                }
            }
            if (mismatches > 0) {
                return false;
            }
            if (pub_view) {
                for (int r = 0; r < kTpuTokenCountV72; ++r) {
                    for (int c = 112; c < kTpuTokenWidthV72; ++c) {
                        if (out_tpu[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)] != 0U) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 24 (%s) public_view non-zero r=%d c=%d\n",
                                tag,
                                r,
                                c
                            );
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        auto at24 = [](const std::vector<u16>& tok, int r, int c) -> float {
            return v72_detail::bf16_bits_to_float(
                tok[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]
            );
        };

        // 24a. Seeded rollout parity across 48 games hitting real Pon/Chi claims, tenpai, South-4.
        std::mt19937 rng24(20261218U);
        int claim_nodes_seen = 0;
        int tenpai_nodes_seen = 0;
        int ryuk_s4_nodes_seen = 0;
        const EngineConfig ecfg24{};
        for (int g = 0; g < 48; ++g) {
            u8 deck_order[kPhysicalTiles];
            for (int i = 0; i < kPhysicalTiles; ++i) {
                deck_order[i] = static_cast<u8>(i);
            }
            std::shuffle(deck_order, deck_order + kPhysicalTiles, rng24);
            PreparedRound prep{};
            prepare_round_assets(pool.tables(), pool.rules(), deck_order, prep);
            State st{};
            reset_with_dealer(pool.tables(), st, g & 3, prep, ecfg24);
            st.round.round = static_cast<i8>((g % 3 == 0) ? 7 : (g % 8));
            st.round.round_limit = 7;
            st.round.honba = g % 3;
            st.round.kyotaku = static_cast<i8>(g % 2);
            for (int p = 0; p < kPlayers; ++p) {
                st.round.score[p] = 220 + ((g * 29 + p * 53) % 160);
            }
            const int max_steps = 40 + (g % 45);
            for (int s = 0; s < max_steps && !st.terminated && !st.round.terminated_round; ++s) {
                const bool is_claim = (st.legal_action_mask[kActionPon] != 0U) ||
                    (st.legal_action_mask[kActionPonRed] != 0U) ||
                    (st.legal_action_mask[kActionChiL] != 0U) ||
                    (st.legal_action_mask[kActionChiLRed] != 0U) ||
                    (st.legal_action_mask[kActionChiM] != 0U) ||
                    (st.legal_action_mask[kActionChiMRed] != 0U) ||
                    (st.legal_action_mask[kActionChiR] != 0U) ||
                    (st.legal_action_mask[kActionChiRRed] != 0U);
                const bool sample_step = is_claim || (s == max_steps - 1) || ((s % 13) == 0);
                if (sample_step) {
                    std::vector<u16> tok;
                    if (!check_parity24(st, false, tok, "24a-rollout")) {
                        return 1;
                    }
                    if (is_claim) {
                        ++claim_nodes_seen;
                        std::vector<u16> tok_pub;
                        if (!check_parity24(st, true, tok_pub, "24a-claim-pub")) {
                            return 1;
                        }
                    }
                    if (st.round.round >= 7) {
                        ++ryuk_s4_nodes_seen;
                    }
                    for (int f = 0; f < kTileTypes; ++f) {
                        if (at24(tok, f, 121) > 0.0F) {
                            ++tenpai_nodes_seen;
                            break;
                        }
                    }
                }
                std::vector<int> leg;
                for (int a = 0; a < kMaxActions; ++a) {
                    if (st.legal_action_mask[a] != 0U) {
                        leg.push_back(a);
                    }
                }
                if (leg.empty()) {
                    break;
                }
                int chosen = leg[rng24() % leg.size()];
                if (is_claim && (g & 1) == 0 && st.legal_action_mask[kActionPass] != 0U) {
                    chosen = kActionPass;
                }
                step(pool.tables(), st, chosen, prep, ecfg24);
            }
        }
        if (claim_nodes_seen == 0 || ryuk_s4_nodes_seen == 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 24a insufficient node coverage (claims=%d tenpai=%d s4=%d)\n",
                claim_nodes_seen,
                tenpai_nodes_seen,
                ryuk_s4_nodes_seen
            );
            return 1;
        }

        // 24b. Explicit deterministic claim + tenpai + South-4 Ryukyoku sanity & bit-exact parity.
        {
            State sc{};
            reset_state(sc);
            sc.current_player = 0;
            sc.round.dealer = 3;
            sc.round.round = 7;
            sc.round.round_limit = 7;
            sc.round.last_player = 3;
            sc.round.target = 1;  // 2m
            sc.round.dora_indicators[0] = 27;
            sc.round.score[0] = 360;  // Safe 1st -> noten_locks_1st_ends == 1.0!
            sc.round.score[1] = 310;
            sc.round.score[2] = 200;
            sc.round.score[3] = 130;  // Dealer in South-4 -> opp2 renchan risk == 1.0!
            set_hand24(sc, 0, {2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 23, 24, 24});
            sc.players.river[3][0] = river_pack_discard(1, false, false);
            sc.players.discard_counts[3] = 1;
            sc.legal_action_mask[kActionChiL] = 1;
            sc.legal_action_mask[kActionPass] = 1;
            std::vector<u16> tok;
            std::vector<u16> tok_pub;
            if (!check_parity24(sc, false, tok, "24b-chi-ryuk") ||
                !check_parity24(sc, true, tok_pub, "24b-chi-ryuk-pub")) {
                return 1;
            }
            if (at24(tok, 38, 125) != 1.0F || at24(tok, 37, 114) != 1.0F ||
                std::fabs(at24(tok, 34, 121) - 0.6F) > 1e-2F || at24(tok, 4, 124) != 0.0F) {
                std::fprintf(stderr, "FAIL: TEST 24b deterministic Stage 2B+ values mismatch!\n");
                return 1;
            }
        }

        std::printf(
            "[TEST 24] Stage 2B+ Zero-ABI 39x128 Parity OK (claims=%d tenpai=%d s4=%d, "
            "0 mismatches, public_view 112..127 strictly zero)!\n",
            claim_nodes_seen,
            tenpai_nodes_seen,
            ryuk_s4_nodes_seen
        );
    }

    // 25. Stage S4 (wire_version=7, Zero-Init v7.3) Gate G2 Host Wire, Flat Slab & Zero-Leak Suite
    {
        auto set_hand25 = [](State& s, int p, const std::vector<int>& tiles37) {
            std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
            std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
            for (int t : tiles37) {
                ++s.players.hand_with_red[p][t];
                ++s.players.hand[p][to_tile_type(t)];
            }
        };
        auto bf16_f = [](u16 b) -> float {
            return v72_detail::bf16_bits_to_float(b);
        };
        auto encode_v73_state = [&](const State& s,
                                    bool pub_view,
                                    std::vector<u16>& tok128,
                                    std::vector<u16>& tok_ext,
                                    std::vector<u16>& cand_feat,
                                    std::vector<i8>& desc_bk,
                                    int& out_lc) {
            tok128.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            tok_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            cand_feat.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            desc_bk.assign(32U * 16U, 0);
            ShantenOutV71 sh{};
            encode_actor_tokens_v72_fast(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                tok128.data(),
                &sh
            );
            PublicEventV72 ev96[kMaxEventsV73];
            const int ev_len = encode_public_events_v73(s, ev96);
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
            out_lc = std::min(std::max(raw_lc, 0), 32);
            if (out_lc > 0) {
                std::memcpy(desc_bk.data(), d_tmp, static_cast<std::size_t>(out_lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                sh,
                desc_bk.data(),
                out_lc,
                ev_len,
                pub_view,
                tok_ext.data(),
                cand_feat.data()
            );
        };
        auto find_cand_slot = [](const std::vector<i8>& desc_bk, int lc, int action_id) -> int {
            for (int k = 0; k < lc; ++k) {
                if (static_cast<int>(static_cast<u8>(desc_bk[static_cast<std::size_t>(k) * 16U])) ==
                    action_id) {
                    return k;
                }
            }
            return -1;
        };
        auto ext_at = [&](const std::vector<u16>& ext, int r, int c) -> float {
            return bf16_f(ext[static_cast<std::size_t>(r * kTpuTokExtColsV73 + c)]);
        };
        auto cf_at = [&](const std::vector<u16>& cf, int k, int c) -> float {
            return bf16_f(cf[static_cast<std::size_t>(k * kTpuCandFeatColsV73 + c)]);
        };

        // 25a. wire_v6 invariance + v7 split-BF16 prefix layout + pool rollout finite check
        {
            static_assert(kWireVersionV72 == 6 && kMaxEventsV72 == 72);
            static_assert(kWireVersionV73 == 7 && kMaxEventsV73 == 96);
            static_assert(kTokExtColsV73 == 16 && kCandFeatColsV73 == 16);

            const FlatRawKLayout rk6 = compute_flat_raw_k_layout(4, 64, 6);
            const FlatRawKLayout rk6_def = compute_flat_raw_k_layout(4, 64);
            const FlatRawKLayout rk7 = compute_flat_raw_k_layout(4, 64, 7);
            if (rk6.total_words != rk6_def.total_words ||
                rk6.events_u32.start != rk6_def.events_u32.start ||
                rk7.tok_pub_pad128_u16.end > rk7.priv_extra_u16.start ||
                rk7.priv_extra_u16.end > rk7.tok_ext_u16.start ||
                rk7.tok_ext_u16.end > rk7.cand_feat_u16.start ||
                rk7.cand_feat_u16.end > rk7.events_u32.start ||
                (rk7.events_u32.end - rk7.events_u32.start) < 4U * 64U * 96U) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25a FlatRawKLayout v6/v7 split-BF16 layout invalid!\n"
                );
                return 1;
            }
            const FlatPartLayout fp7 = compute_flat_part_layout(48, 16, 7);
            const FlatPart4Layout fp4_7 = compute_flat_part4_layout(16, 16, 16, 16, 7);
            if (fp7.min_cand_feat_u16.end > fp7.maj_ev_u32.start ||
                fp4_7.cand_feat_u16[3].end > fp4_7.ev_u32[0].start) {
                std::fprintf(stderr, "FAIL: TEST 25a FlatPart/FlatPart4 v7 BF16 prefix invalid!\n");
                return 1;
            }

            constexpr int BV = 64;
            MahCuTpuPool p6(tables_dir, BV, 2, 4, 20261220ULL, 0, 16, true, 1, true, false, 6);
            MahCuTpuPool p7(tables_dir, BV, 2, 4, 20261220ULL, 0, 16, true, 1, true, false, 7);
            if (p6.wire_version() != 6 || p6.max_events() != 72 || p7.wire_version() != 7 ||
                p7.max_events() != 96) {
                std::fprintf(stderr, "FAIL: TEST 25a pool wire_version/max_events mismatch!\n");
                return 1;
            }
            p6.reset_cohort(0, true, true);
            p7.reset_cohort(0, true, true);
            p7.init_raw_k_staging(4, 2);
            int v6_v7_mm = 0;
            int v7_nonfinite = 0;
            std::vector<i32> vacts(BV, 0);
            for (int stp = 0; stp < 24; ++stp) {
                const auto& b6 = p6.buffers(0);
                const auto& b7 = p7.buffers(0);
                if (std::memcmp(
                        b6.tok_pub.ptr,
                        b7.tok_pub.ptr,
                        static_cast<std::size_t>(BV * kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        b6.priv_extra.ptr,
                        b7.priv_extra.ptr,
                        static_cast<std::size_t>(BV * kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        b6.desc_bk.ptr,
                        b7.desc_bk.ptr,
                        static_cast<std::size_t>(BV) * 32U * 16U
                    ) != 0) {
                    ++v6_v7_mm;
                }
                for (int g = 0; g < BV; ++g) {
                    const int el6 = b6.event_lens.ptr[g];
                    const int el7 = b7.event_lens.ptr[g];
                    if (el6 < 72 &&
                        (el7 != el6 ||
                         std::memcmp(
                             b6.events_u32.ptr + static_cast<std::size_t>(g) * 72U,
                             b7.events_u32.ptr + static_cast<std::size_t>(g) * 96U,
                             static_cast<std::size_t>(el6) * sizeof(u32)
                         ) != 0)) {
                        ++v6_v7_mm;
                    }
                    const u16* ext_g =
                        b7.tok_ext.ptr + static_cast<std::size_t>(g * kTpuTokExtFloatsV73);
                    const u16* cf_g =
                        b7.cand_feat.ptr + static_cast<std::size_t>(g * kTpuCandFeatFloatsV73);
                    for (int i = 0; i < kTpuTokExtFloatsV73; ++i) {
                        if (!std::isfinite(bf16_f(ext_g[i]))) {
                            ++v7_nonfinite;
                        }
                    }
                    for (int i = 0; i < kTpuCandFeatFloatsV73; ++i) {
                        if (!std::isfinite(bf16_f(cf_g[i]))) {
                            ++v7_nonfinite;
                        }
                    }
                    const int lc = b6.legal_counts.ptr[g];
                    vacts[g] = (lc > 0) ? b6.cand_action_id_bk.ptr[g * 32 + (stp % lc)] : 0;
                }
                if (stp < 4) {
                    p7.stage_raw_tick(0, 0, stp, 4);
                }
                p6.step_and_encode(0, vacts.data(), true, true, true);
                p7.step_and_encode(0, vacts.data(), true, true, true);
            }
            // Exercise v7 flat partition packers and imag deals
            std::vector<u8> um(BV, 0U);
            std::vector<u8> b4(BV, 0U);
            for (int g = 0; g < BV; ++g) {
                um[g] = static_cast<u8>((g & 3) == 0 ? 1U : 0U);
                b4[g] = static_cast<u8>(g & 3);
            }
            const auto& fpb7 = p7.pack_rollout_step_flat_u32(0, um.data(), 48, 16);
            const auto& fp4b7 = p7.pack_rollout_step_flat_3opp_u32(0, b4.data(), 16, 16, 16, 16);
            auto ib7 = p7.materialize_imag_deals(0, 2, 12345ULL, true, false, false);
            if (v6_v7_mm != 0 || v7_nonfinite != 0 || fpb7.last_overflow || fp4b7.last_overflow ||
                ib7->wire_version != 7 || ib7->max_events != 96) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25a v6/v7 pool invariance failed (mm=%d nf=%d)!\n",
                    v6_v7_mm,
                    v7_nonfinite
                );
                return 1;
            }
        }

        // 25b. Pon vs PonRed, ChiL/M/R vs ChiL/M/R-Red, Daiminkan, Ankan, Kakan
        {
            // Pon vs PonRed + Daiminkan on target=5m(4)
            State sp{};
            reset_state(sp);
            sp.current_player = 0;
            sp.round.dealer = 1;
            sp.round.last_player = 1;
            sp.round.target = 4;  // black 5m
            sp.round.dora_indicators[0] = 27;
            sp.round.next_deck_ix = kDeadWallTiles + 40;
            // 23,24 = 67s -> waits 5s(22) & 8s(25), 100% pure Tanyao waits (dama_yaku_live_frac == 1.0)!
            set_hand25(sp, 0, {4, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24});
            sp.legal_action_mask[kActionPon] = 1;
            sp.legal_action_mask[kActionPonRed] = 1;
            sp.legal_action_mask[kActionOpenKan] = 1;
            sp.legal_action_mask[kActionPass] = 1;

            std::vector<u16> tok128, ext, cf;
            std::vector<i8> dbk;
            int lc = 0;
            encode_v73_state(sp, false, tok128, ext, cf, dbk, lc);
            const int k_pon = find_cand_slot(dbk, lc, kActionPon);
            const int k_ponr = find_cand_slot(dbk, lc, kActionPonRed);
            const int k_okan = find_cand_slot(dbk, lc, kActionOpenKan);
            if (k_pon < 0 || k_ponr < 0 || k_okan < 0 || cf_at(cf, k_pon, 14) != 0.0F ||
                cf_at(cf, k_ponr, 14) != 1.0F || cf_at(cf, k_okan, 0) != 1.0F ||
                cf_at(cf, k_okan, 4) != 1.0F || cf_at(cf, k_okan, 7) <= 0.3F ||
                cf_at(cf, k_okan, 8) <= 0.0F || cf_at(cf, k_okan, 14) != 1.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25b Pon vs PonRed / Daiminkan check failed (k=%d,%d,%d "
                    "pon14=%.2f ponr14=%.2f okan[0,4,7,8,14]=%.2f,%.2f,%.2f,%.3f,%.2f)!\n",
                    k_pon,
                    k_ponr,
                    k_okan,
                    k_pon >= 0 ? static_cast<double>(cf_at(cf, k_pon, 14)) : -9.0,
                    k_ponr >= 0 ? static_cast<double>(cf_at(cf, k_ponr, 14)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 0)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 4)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 7)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 8)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 14)) : -9.0
                );
                return 1;
            }

            // ChiL vs ChiLRed, ChiM vs ChiMRed, ChiR vs ChiRRed:
            // Leftover 5m is optimal discard -> *Red keeps 0m in meld, black Chi discards 0m!
            auto check_chi_pair = [&](int tgt_tile,
                                      const std::vector<int>& h_tiles,
                                      int act_blk,
                                      int act_red,
                                      const char* label) -> bool {
                State sc{};
                reset_state(sc);
                sc.current_player = 0;
                sc.round.dealer = 3;
                sc.round.last_player = 3;
                sc.round.target = static_cast<i8>(tgt_tile);
                sc.round.dora_indicators[0] = 27;
                sc.round.next_deck_ix = kDeadWallTiles + 40;
                set_hand25(sc, 0, h_tiles);
                sc.legal_action_mask[act_blk] = 1;
                sc.legal_action_mask[act_red] = 1;
                sc.legal_action_mask[kActionPass] = 1;
                encode_v73_state(sc, false, tok128, ext, cf, dbk, lc);
                const int kb = find_cand_slot(dbk, lc, act_blk);
                const int kr = find_cand_slot(dbk, lc, act_red);
                if (kb < 0 || kr < 0) {
                    std::fprintf(stderr, "FAIL: TEST 25b %s missing cand slot!\n", label);
                    return false;
                }
                const bool ok = (cf_at(cf, kr, 7) > cf_at(cf, kb, 7) + 0.25F) &&
                    (cf_at(cf, kr, 14) == 1.0F && cf_at(cf, kb, 14) == 0.0F) &&
                    (cf_at(cf, kr, 5) > cf_at(cf, kb, 5) + 0.05F) &&
                    (cf_at(cf, kr, 8) > cf_at(cf, kb, 8) + 0.01F);
                if (!ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 25b %s diff failed (aka %.3f vs %.3f, red5 %.1f vs %.1f, "
                        "han %.3f vs %.3f, pts %.3f vs %.3f)\n",
                        label,
                        static_cast<double>(cf_at(cf, kr, 7)),
                        static_cast<double>(cf_at(cf, kb, 7)),
                        static_cast<double>(cf_at(cf, kr, 14)),
                        static_cast<double>(cf_at(cf, kb, 14)),
                        static_cast<double>(cf_at(cf, kr, 5)),
                        static_cast<double>(cf_at(cf, kb, 5)),
                        static_cast<double>(cf_at(cf, kr, 8)),
                        static_cast<double>(cf_at(cf, kb, 8))
                    );
                }
                return ok;
            };
            if (!check_chi_pair(
                    2,
                    {3, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24},
                    kActionChiL,
                    kActionChiLRed,
                    "ChiL/ChiLRed"
                ) ||
                !check_chi_pair(
                    3,
                    {2, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24},
                    kActionChiM,
                    kActionChiMRed,
                    "ChiM/ChiMRed"
                ) ||
                !check_chi_pair(
                    5,
                    {3, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24},
                    kActionChiR,
                    kActionChiRRed,
                    "ChiR/ChiRRed"
                )) {
                return 1;
            }

            // Ankan & Kakan
            State sa{};
            reset_state(sa);
            sa.current_player = 0;
            sa.round.dealer = 0;
            sa.round.dora_indicators[0] = 27;
            sa.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sa, 0, {4, 4, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24});
            sa.legal_action_mask[kTileTypesWithRed + 4] = 1;
            sa.legal_action_mask[4] = 1;
            encode_v73_state(sa, false, tok128, ext, cf, dbk, lc);
            const int k_ank = find_cand_slot(dbk, lc, kTileTypesWithRed + 4);
            if (k_ank < 0 || cf_at(cf, k_ank, 0) != 1.0F || cf_at(cf, k_ank, 12) != 1.0F ||
                cf_at(cf, k_ank, 7) <= 0.3F || cf_at(cf, k_ank, 14) != 1.0F ||
                cf_at(cf, k_ank, 11) != 1.0F) {
                std::fprintf(stderr, "FAIL: TEST 25b Ankan cand_feat check failed!\n");
                return 1;
            }

            State sk{};
            reset_state(sk);
            sk.current_player = 0;
            sk.round.dealer = 0;
            sk.round.dora_indicators[0] = 27;
            sk.round.next_deck_ix = kDeadWallTiles + 40;
            sk.players.melds[0][0] = meld_make(kActionPon, 4, 1);
            sk.players.meld_counts[0] = 1;
            sk.players.is_hand_concealed[0] = false;
            sk.players.pon[0][4] = 1;
            sk.players.riichi[1] = true;  // Opp1 in Riichi -> Kakan of live 5m has Chankan risk!
            set_hand25(sk, 0, {34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24});
            sk.legal_action_mask[kTileTypesWithRed + 4] = 1;
            sk.legal_action_mask[34] = 1;
            encode_v73_state(sk, false, tok128, ext, cf, dbk, lc);
            const int k_kak = find_cand_slot(dbk, lc, kTileTypesWithRed + 4);
            if (k_kak < 0 || cf_at(cf, k_kak, 0) != 1.0F || cf_at(cf, k_kak, 12) != 0.0F ||
                cf_at(cf, k_kak, 7) <= 0.3F || cf_at(cf, k_kak, 14) != 1.0F ||
                cf_at(cf, k_kak, 11) >= 0.5F) {
                std::fprintf(stderr, "FAIL: TEST 25b Kakan cand_feat check failed!\n");
                return 1;
            }
        }

        // 25c. 10-family open-yaku readiness on non-tenpai open hands (Toitoi/Sanshoku/Ittsu/Chanta/1-sh Tanyao)
        {
            auto check_open_ready = [&](u16 meld0,
                                        const std::vector<int>& h10,
                                        bool expect_pos,
                                        const char* label) -> bool {
                State so{};
                reset_state(so);
                so.current_player = 0;
                so.round.dealer = 1;
                so.round.last_player = 1;
                so.round.target = 27;
                so.round.dora_indicators[0] = 27;
                so.round.next_deck_ix = kDeadWallTiles + 40;
                so.players.melds[0][0] = meld0;
                so.players.meld_counts[0] = 1;
                so.players.is_hand_concealed[0] = false;
                set_hand25(so, 0, h10);
                so.legal_action_mask[kActionPass] = 1;
                std::vector<u16> tok128, ext, cf;
                std::vector<i8> dbk;
                int lc = 0;
                encode_v73_state(so, false, tok128, ext, cf, dbk, lc);
                const int kp = find_cand_slot(dbk, lc, kActionPass);
                if (kp < 0) {
                    return false;
                }
                const float yr = cf_at(cf, kp, 4);
                const float sh_n = cf_at(cf, kp, 0);
                // Must be non-tenpai (sh_n < 1.0F -> post_sh >= 1).
                const bool ok = (sh_n < 0.99F) && (expect_pos ? (yr >= 0.40F) : (yr == 0.0F));
                if (!ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 25c open-yaku %s failed (sh_n=%.3f yaku_ready=%.3f)\n",
                        label,
                        static_cast<double>(sh_n),
                        static_cast<double>(yr)
                    );
                }
                return ok;
            };
            // Toitoi: Pon(1m=0) + 999p + 22s + 55s + East,East + 3m (10 tiles, 1-shanten Toitoi)
            if (!check_open_ready(
                    meld_make(kActionPon, 0, 1),
                    {17, 17, 17, 19, 19, 22, 22, 27, 27, 2},
                    true,
                    "Toitoi"
                )) {
                return 1;
            }
            // Sanshoku: ChiL(123m) + 123p + 12s + 5p,8p,9p,5s,7s (10 tiles, 1-away Sanshoku)
            if (!check_open_ready(
                    meld_make(kActionChiL, 0, 3),
                    {9, 10, 11, 18, 19, 13, 16, 17, 22, 24},
                    true,
                    "Sanshoku"
                )) {
                return 1;
            }
            // Ittsu: ChiL(123m) + 456m + 78m + 2p,5p,8p,3s,6s (10 tiles, 1-away Ittsu)
            if (!check_open_ready(
                    meld_make(kActionChiL, 0, 3),
                    {3, 4, 5, 6, 7, 10, 13, 16, 20, 23},
                    true,
                    "Ittsu"
                )) {
                return 1;
            }
            // Chanta: ChiL(123m) + 789m + 123p + 99s + South(guest),5s (10 tiles, 1-away Chanta)
            if (!check_open_ready(
                    meld_make(kActionChiL, 0, 3),
                    {6, 7, 8, 9, 10, 11, 26, 26, 28, 22},
                    true,
                    "Chanta"
                )) {
                return 1;
            }
            // 1-shanten Tanyao: ChiL(234m) + 345p + 67p + 34s + 66s + 9m (1 terminal floating!)
            if (!check_open_ready(
                    meld_make(kActionChiL, 1, 3),
                    {11, 12, 13, 14, 15, 20, 21, 23, 23, 8},
                    true,
                    "1-shanten-Tanyao"
                )) {
                return 1;
            }
            // Blocked open hand: ChiL(456m) + mixed suits + 4 terminals/guest winds -> 0.0!
            if (!check_open_ready(
                    meld_make(kActionChiL, 3, 3),
                    {0, 8, 9, 17, 18, 26, 28, 29, 30, 13},
                    false,
                    "Blocked-No-Yaku"
                )) {
                return 1;
            }
        }

        // 25d. Unconditional signed_dama_vs_rii_ev produces BOTH signs
        {
            // Negative case: South-4 1st place Mangan Dama + opp Riichi threat
            State sd_neg{};
            reset_state(sd_neg);
            sd_neg.current_player = 0;
            sd_neg.round.round = 7;
            sd_neg.round.round_limit = 7;
            sd_neg.round.dealer = 1;
            sd_neg.round.score[0] = 360;
            sd_neg.round.score[1] = 300;
            sd_neg.round.score[2] = 200;
            sd_neg.round.score[3] = 140;
            sd_neg.round.dora_indicators[0] = 13;  // 5p -> 6p(14) is dora (2 copies in hand!)
            sd_neg.round.next_deck_ix = kDeadWallTiles + 24;
            sd_neg.players.riichi[1] = true;
            // Discard 9s(26) -> 234m 406m 234p 66p 45s: Pinfu(1)+Tanyao(1)+Aka(1)+2xDora(2) = 5 han Mangan Dama!
            set_hand25(sd_neg, 0, {1, 2, 3, 3, 34, 5, 10, 11, 12, 14, 14, 21, 22, 26});
            sd_neg.legal_action_mask[26] = 1;
            sd_neg.legal_action_mask[kActionRiichi] = 1;

            std::vector<u16> tok128, ext, cf;
            std::vector<i8> dbk;
            int lc = 0;
            encode_v73_state(sd_neg, false, tok128, ext, cf, dbk, lc);
            const int k_dama = find_cand_slot(dbk, lc, 26);
            const int k_rii = find_cand_slot(dbk, lc, kActionRiichiDiscardFirst + 26);
            if (k_dama < 0 || k_rii < 0 || ext_at(ext, 26, 0) >= -0.02F ||
                ext_at(ext, 38, 1) != 1.0F || cf_at(cf, k_rii, 15) >= -0.02F ||
                cf_at(cf, k_dama, 15) <= 0.02F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25d Oorasu-1st Mangan Dama EV not negative (ext=%.4f flag=%.1f "
                    "rii=%.4f dama=%.4f)\n",
                    static_cast<double>(ext_at(ext, 26, 0)),
                    static_cast<double>(ext_at(ext, 38, 1)),
                    static_cast<double>(cf_at(cf, k_rii, 15)),
                    static_cast<double>(cf_at(cf, k_dama, 15))
                );
                return 1;
            }

            // Positive case: East-1 trailing in 4th, zero-yaku tenpai, no threats
            State sd_pos{};
            reset_state(sd_pos);
            sd_pos.current_player = 0;
            sd_pos.round.round = 0;
            sd_pos.round.dealer = 0;
            sd_pos.round.score[0] = 240;
            sd_pos.round.score[1] = 255;
            sd_pos.round.score[2] = 255;
            sd_pos.round.score[3] = 250;
            sd_pos.round.dora_indicators[0] = 27;
            sd_pos.round.next_deck_ix = kDeadWallTiles + 48;
            set_hand25(sd_pos, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
            sd_pos.legal_action_mask[30] = 1;
            sd_pos.legal_action_mask[kActionRiichi] = 1;

            encode_v73_state(sd_pos, false, tok128, ext, cf, dbk, lc);
            const int kp_dama = find_cand_slot(dbk, lc, 30);
            const int kp_rii = find_cand_slot(dbk, lc, kActionRiichiDiscardFirst + 30);
            if (kp_dama < 0 || kp_rii < 0 || ext_at(ext, 30, 0) <= 0.02F ||
                ext_at(ext, 38, 1) != 0.0F || cf_at(cf, kp_rii, 15) <= 0.02F ||
                cf_at(cf, kp_dama, 15) >= -0.02F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25d Zero-Yaku tenpai EV not positive (ext=%.4f rii=%.4f "
                    "dama=%.4f)\n",
                    static_cast<double>(ext_at(ext, 30, 0)),
                    static_cast<double>(cf_at(cf, kp_rii, 15)),
                    static_cast<double>(cf_at(cf, kp_dama, 15))
                );
                return 1;
            }
        }

        // 25e. max_suji_danger_1meld catches 1-meld callers (open_mc == 1) while v7.2 col 108 stays 0
        {
            State s1m{};
            reset_state(s1m);
            s1m.current_player = 0;
            s1m.round.dealer = 0;
            s1m.round.dora_indicators[0] = 27;
            s1m.round.next_deck_ix = kDeadWallTiles + 40;
            s1m.players.melds[1][0] = meld_make(kActionPon, 31, 1);
            s1m.players.meld_counts[1] = 1;
            s1m.players.is_hand_concealed[1] = false;
            s1m.players.river[1][0] =
                river_pack_discard(3, false, false);  // 4m genbutsu -> 1m suji
            s1m.players.discard_counts[1] = 1;
            set_hand25(s1m, 0, {0, 1, 2, 3, 5, 6, 10, 11, 12, 14, 14, 21, 22, 26});
            s1m.legal_action_mask[3] = 1;
            s1m.legal_action_mask[5] = 1;

            std::vector<u16> tok128, ext, cf;
            std::vector<i8> dbk;
            int lc = 0;
            encode_v73_state(s1m, false, tok128, ext, cf, dbk, lc);
            const float v72_col108_live = bf16_f(tok128[static_cast<std::size_t>(5 * 128 + 108)]);
            const int k_safe = find_cand_slot(dbk, lc, 3);
            const int k_live = find_cand_slot(dbk, lc, 5);
            if (v72_col108_live != 0.0F || ext_at(ext, 3, 3) != 0.0F ||
                ext_at(ext, 0, 3) != 0.25F || ext_at(ext, 5, 3) != 1.0F ||
                ext_at(ext, 5, 4) < 0.30F || ext_at(ext, 35, 0) != 1.0F ||
                ext_at(ext, 38, 3) != 1.0F || k_safe < 0 || k_live < 0 ||
                cf_at(cf, k_safe, 11) != 1.0F || cf_at(cf, k_live, 11) != 0.0F) {
                std::fprintf(stderr, "FAIL: TEST 25e 1-meld suji danger check failed!\n");
                return 1;
            }
        }

        // 25f. encode_public_events_v73 captures 73..96 events without truncating first-row discards
        //      and matches encode_public_events_v72 bit-exact for ev_len <= 72
        {
            State sev{};
            reset_state(sev);
            sev.current_player = 0;
            sev.round.dealer = 0;
            sev.round.dora_indicators[0] = 5;
            for (int stp = 0; stp < 88; ++stp) {
                sev.round.action_history[0][stp] = static_cast<i8>(stp & 3);
                sev.round.action_history[1][stp] = static_cast<i8>(stp % 34);
                sev.round.action_history[2][stp] = static_cast<i8>(stp & 1);
            }
            sev.round.round_step = 88;  // 1 dora + 88 discards = 89 events (> 72, <= 96)

            PublicEventV72 ev72[kMaxEventsV72];
            PublicEventV72 ev96[kMaxEventsV73];
            const int n72 = encode_public_events_v72(sev, ev72);
            const int n96 = encode_public_events_v73(sev, ev96);
            bool zero_tail = true;
            for (int i = n96; i < kMaxEventsV73; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev96[i], sizeof(u32));
                if (bits != 0U) {
                    zero_tail = false;
                }
            }
            if (n72 != 72 || n96 != 89 || ev96[0].kind != kPubEvDoraReveal ||
                ev96[0].tile37 != 5U || ev96[1].tile37 != 0U ||
                ev96[88].tile37 != static_cast<u32>(87 % 34) || ev72[1].tile37 == 0U ||
                !zero_tail) {
                std::fprintf(stderr, "FAIL: TEST 25f v73 89-event capture check failed!\n");
                return 1;
            }

            // Parity check for ev_len <= 72
            sev.round.round_step = 59;  // 1 dora + 59 discards = 60 events
            const int m72 = encode_public_events_v72(sev, ev72);
            const int m96 = encode_public_events_v73(sev, ev96);
            bool zero_pad96 = true;
            for (int i = m96; i < kMaxEventsV73; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev96[i], sizeof(u32));
                if (bits != 0U) {
                    zero_pad96 = false;
                }
            }
            if (m72 != 60 || m96 != 60 ||
                std::memcmp(ev72, ev96, static_cast<std::size_t>(m72) * sizeof(PublicEventV72)) !=
                    0 ||
                !zero_pad96) {
                std::fprintf(stderr, "FAIL: TEST 25f v73 <=72 parity check failed!\n");
                return 1;
            }
        }

        // 25g. Zero hidden-hand/wall/ura leakage on public_view == true and zero opp/wall/ura leak on false
        {
            State slk1{};
            reset_state(slk1);
            slk1.current_player = 0;
            slk1.round.round = 4;
            slk1.round.dealer = 1;
            slk1.round.last_player = 1;
            slk1.round.target = 4;
            slk1.round.dora_indicators[0] = 3;
            slk1.round.ura_dora_indicators[0] = 8;
            slk1.round.next_deck_ix = kDeadWallTiles + 30;
            set_hand25(slk1, 0, {4, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 24, 25});
            set_hand25(slk1, 1, {0, 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 27, 27});
            slk1.players.melds[2][0] = meld_make(kActionPon, 32, 1);
            slk1.players.meld_counts[2] = 1;
            slk1.players.is_hand_concealed[2] = false;
            slk1.players.river[1][0] = river_pack_discard(4, false, false);
            slk1.players.discard_counts[1] = 1;
            slk1.legal_action_mask[kActionPon] = 1;
            slk1.legal_action_mask[kActionPonRed] = 1;
            slk1.legal_action_mask[kActionPass] = 1;

            State slk2 = slk1;
            // Mutate opponents' hands, deck, and face-down ura_dora_indicators
            set_hand25(slk2, 1, {18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30});
            slk2.round.ura_dora_indicators[0] = 15;
            for (int ix = 0; ix < kPhysicalTiles; ++ix) {
                slk2.round.deck[ix] = static_cast<i8>((ix * 7 + 3) % 34);
            }

            std::vector<u16> t1, e1, c1, t2, e2, c2;
            std::vector<i8> d1, d2;
            int lc1 = 0;
            int lc2 = 0;
            encode_v73_state(slk1, false, t1, e1, c1, d1, lc1);
            encode_v73_state(slk2, false, t2, e2, c2, d2, lc2);
            if (e1 != e2 || c1 != c2) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25g public_view=false leaked opp hand/deck/ura!\n"
                );
                return 1;
            }

            // Now also mutate Hero's concealed hand and verify public_view == true is 100% invariant & cand_feat == 0
            State slk3 = slk2;
            set_hand25(slk3, 0, {0, 1, 2, 7, 8, 9, 17, 18, 26, 27, 28, 29, 30});
            std::vector<u16> tp1, ep1, cp1, tp3, ep3, cp3;
            encode_v73_state(slk1, true, tp1, ep1, cp1, d1, lc1);
            encode_v73_state(slk3, true, tp3, ep3, cp3, d2, lc2);
            bool cp_all_zero = true;
            for (u16 v : cp1) {
                if (v != 0U) {
                    cp_all_zero = false;
                }
            }
            for (u16 v : cp3) {
                if (v != 0U) {
                    cp_all_zero = false;
                }
            }
            if (ep1 != ep3 || !cp_all_zero) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25g public_view=true leaked hidden hand/wall or non-zero "
                    "cand_feat!\n"
                );
                return 1;
            }
        }

        // 25h. Bucket A v7.3 feature fixes (P1-1, P1-3a, P1-3b, P1-4)
        {
            std::vector<u16> tok128;
            std::vector<u16> ext;
            std::vector<u16> cf;
            std::vector<i8> dbk;
            int lc = 0;

            // (a) P1-1: Open Pon(5p) has yakuless 6-live discard (2m, idx 1) before yaku-preserving
            // 3-live Tanyao discard (9s, idx 26). Normal play picks 9s (c4_yaku_ready_all > 0.5);
            // late-wall Keishiki (live_wall <= 12) reverts to higher-ukeire 2m (6 live).
            State sp1{};
            reset_state(sp1);
            sp1.current_player = 0;
            sp1.round.dealer = 1;
            sp1.round.last_player = 1;
            sp1.round.target = 13;  // black 5p
            sp1.round.dora_indicators[0] = 27;
            sp1.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sp1, 0, {1, 10, 11, 12, 13, 13, 19, 20, 21, 23, 24, 25, 26});
            sp1.legal_action_mask[kActionPon] = 1;
            sp1.legal_action_mask[kActionPass] = 1;
            encode_v73_state(sp1, false, tok128, ext, cf, dbk, lc);
            const int k_pon1 = find_cand_slot(dbk, lc, kActionPon);
            if (k_pon1 < 0 || cf_at(cf, k_pon1, 0) != 1.0F || cf_at(cf, k_pon1, 4) <= 0.5F ||
                cf_at(cf, k_pon1, 2) >= 0.12F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(a) P1-1 yaku-preserving post-call discard failed "
                    "(k=%d sh=%.3f uk=%.4f yr=%.3f)\n",
                    k_pon1,
                    k_pon1 >= 0 ? static_cast<double>(cf_at(cf, k_pon1, 0)) : -9.0,
                    k_pon1 >= 0 ? static_cast<double>(cf_at(cf, k_pon1, 2)) : -9.0,
                    k_pon1 >= 0 ? static_cast<double>(cf_at(cf, k_pon1, 4)) : -9.0
                );
                return 1;
            }
            sp1.round.next_deck_ix = kDeadWallTiles + 5;  // live_wall == 6 <= 12
            encode_v73_state(sp1, false, tok128, ext, cf, dbk, lc);
            const int k_pon1_kei = find_cand_slot(dbk, lc, kActionPon);
            if (k_pon1_kei < 0 || cf_at(cf, k_pon1_kei, 2) <= 0.15F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(a) P1-1 Keishiki late-wall ukeire preference failed "
                    "(uk=%.4f)\n",
                    k_pon1_kei >= 0 ? static_cast<double>(cf_at(cf, k_pon1_kei, 2)) : -9.0
                );
                return 1;
            }
            // Non-furiten yaku-ready discard (3 live) beats furiten yaku-ready discard (5 live).
            State sp1f{};
            reset_state(sp1f);
            sp1f.current_player = 0;
            sp1f.round.dealer = 1;
            sp1f.round.last_player = 1;
            sp1f.round.target = 13;  // black 5p
            sp1f.round.dora_indicators[0] = 27;
            sp1f.round.next_deck_ix = kDeadWallTiles + 40;
            sp1f.players.river[0][0] = river_pack_discard(20, false, false);  // 3s -> furiten
            sp1f.players.discard_counts[0] = 1;
            set_hand25(sp1f, 0, {1, 10, 11, 12, 13, 13, 14, 15, 16, 20, 21, 22, 23});
            sp1f.legal_action_mask[kActionPon] = 1;
            sp1f.legal_action_mask[kActionPass] = 1;
            encode_v73_state(sp1f, false, tok128, ext, cf, dbk, lc);
            const int k_pon1f = find_cand_slot(dbk, lc, kActionPon);
            if (k_pon1f < 0 || cf_at(cf, k_pon1f, 4) <= 0.5F || cf_at(cf, k_pon1f, 10) != 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(a) P1-1 non-furiten post-call preference failed "
                    "(yr=%.3f fur=%.2f)\n",
                    k_pon1f >= 0 ? static_cast<double>(cf_at(cf, k_pon1f, 4)) : -9.0,
                    k_pon1f >= 0 ? static_cast<double>(cf_at(cf, k_pon1f, 10)) : -9.0
                );
                return 1;
            }

            // (b) P1-3a: locked_yaku_han_v73 on all-terminal/honor hand does NOT double-count
            // chanta/junchan + honroutou.
            i8 h_hon[kTileTypesWithRed] = {};
            h_hon[8] = 3;  // 999m
            h_hon[9] = 2;  // 11p
            h_hon[26] = 2;  // 99s
            h_hon[29] = 2;  // WW (guest)
            h_hon[30] = 1;  // N (guest)
            u16 m_hon[kMaxMelds] = {
                meld_make(kActionPon, 0, 1),
                kEmptyMeld,
                kEmptyMeld,
                kEmptyMeld,
            };
            const YakuDist16V73 yd_hon =
                compute_yaku_dist16_v73(h_hon, m_hon, 1, false, nullptr, 0, 1);
            YakuDist16V73 yd_all_term{};
            yd_all_term.honroutou = 0U;
            yd_all_term.junchan = 0U;
            yd_all_term.chanta = 0U;
            if (yd_hon.honroutou != 0U || yd_hon.chanta != 0U ||
                locked_yaku_han_v73(yd_hon, false) != 2 || locked_yaku_han_v73(yd_hon, true) != 2 ||
                locked_yaku_han_v73(yd_all_term, false) != 2 ||
                locked_yaku_han_v73(yd_all_term, true) != 2) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(b) P1-3a honroutou/junchan/chanta mutex failed "
                    "(hon=%u ch=%u open=%d conc=%d term_open=%d term_conc=%d)\n",
                    static_cast<unsigned>(yd_hon.honroutou),
                    static_cast<unsigned>(yd_hon.chanta),
                    locked_yaku_han_v73(yd_hon, false),
                    locked_yaku_han_v73(yd_hon, true),
                    locked_yaku_han_v73(yd_all_term, false),
                    locked_yaku_han_v73(yd_all_term, true)
                );
                return 1;
            }

            // (c) P1-3b: post_sh == 1 Chinitsu hand reflects > 1 yaku han in c5_han_min across
            // Discard, Pass, and Call (0 dora, 0 aka -> old 1-han floor gave 0.125).
            State sch_d{};
            reset_state(sch_d);
            sch_d.current_player = 0;
            sch_d.round.dealer = 1;
            sch_d.round.dora_indicators[0] = 27;  // South dora -> 0 dora in hand
            sch_d.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sch_d, 0, {0, 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 8, 9, 30});
            sch_d.legal_action_mask[30] = 1;
            encode_v73_state(sch_d, false, tok128, ext, cf, dbk, lc);
            const int k_ch_d = find_cand_slot(dbk, lc, 30);

            State sch_c{};
            reset_state(sch_c);
            sch_c.current_player = 0;
            sch_c.round.dealer = 1;
            sch_c.round.last_player = 1;
            sch_c.round.target = 0;  // 1m
            sch_c.round.dora_indicators[0] = 27;
            sch_c.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sch_c, 0, {0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 8, 9, 18});
            sch_c.legal_action_mask[kActionPon] = 1;
            sch_c.legal_action_mask[kActionPass] = 1;
            std::vector<u16> tok128_c;
            std::vector<u16> ext_c;
            std::vector<u16> cf_c;
            std::vector<i8> dbk_c;
            int lc_c = 0;
            encode_v73_state(sch_c, false, tok128_c, ext_c, cf_c, dbk_c, lc_c);
            const int k_ch_p = find_cand_slot(dbk_c, lc_c, kActionPass);
            const int k_ch_pon = find_cand_slot(dbk_c, lc_c, kActionPon);
            if (k_ch_d < 0 || k_ch_p < 0 || k_ch_pon < 0 || cf_at(cf, k_ch_d, 0) >= 0.99F ||
                cf_at(cf_c, k_ch_p, 0) >= 0.99F || cf_at(cf_c, k_ch_pon, 0) >= 0.99F ||
                cf_at(cf, k_ch_d, 5) < 0.5F || cf_at(cf_c, k_ch_p, 5) < 0.5F ||
                cf_at(cf_c, k_ch_pon, 5) < 0.5F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(c) P1-3b 1-shanten Chinitsu c5_han_min failed "
                    "(disc[0,5]=%.3f,%.3f pass[0,5]=%.3f,%.3f pon[0,5]=%.3f,%.3f)\n",
                    k_ch_d >= 0 ? static_cast<double>(cf_at(cf, k_ch_d, 0)) : -9.0,
                    k_ch_d >= 0 ? static_cast<double>(cf_at(cf, k_ch_d, 5)) : -9.0,
                    k_ch_p >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_p, 0)) : -9.0,
                    k_ch_p >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_p, 5)) : -9.0,
                    k_ch_pon >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_pon, 0)) : -9.0,
                    k_ch_pon >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_pon, 5)) : -9.0
                );
                return 1;
            }

            // (d) P1-4: live_wall <= 12 Keishiki Call & Discard c13_reversal_tier match Pass's
            // Ryukyoku scale for both tenpai (col 119) and noten (col 122).
            State sk_call{};
            reset_state(sk_call);
            sk_call.current_player = 0;
            sk_call.round.dealer = 1;
            sk_call.round.last_player = 3;
            sk_call.round.target = 13;  // 5p
            sk_call.round.score[0] = 250;
            sk_call.round.score[1] = 255;
            sk_call.round.score[2] = 245;
            sk_call.round.score[3] = 250;
            sk_call.round.dora_indicators[0] = 27;
            sk_call.round.next_deck_ix = kDeadWallTiles + 5;  // live_wall == 6 <= 12
            set_hand25(sk_call, 0, {0, 1, 2, 10, 11, 12, 13, 13, 19, 20, 21, 24, 30});
            sk_call.legal_action_mask[kActionPon] = 1;  // tenpai
            sk_call.legal_action_mask[kActionChiR] = 1;  // noten
            sk_call.legal_action_mask[kActionPass] = 1;  // noten
            encode_v73_state(sk_call, false, tok128, ext, cf, dbk, lc);
            const float ry_tp = bf16_f(tok128[static_cast<std::size_t>(38 * 128 + 119)]);
            const float ry_nt = bf16_f(tok128[static_cast<std::size_t>(38 * 128 + 122)]);
            const int k_kpon = find_cand_slot(dbk, lc, kActionPon);
            const int k_kchi = find_cand_slot(dbk, lc, kActionChiR);
            const int k_kpass = find_cand_slot(dbk, lc, kActionPass);

            State sk_pass_tp = sk_call;
            std::memset(sk_pass_tp.legal_action_mask, 0, sizeof(sk_pass_tp.legal_action_mask));
            set_hand25(sk_pass_tp, 0, {0, 1, 2, 10, 11, 12, 13, 13, 13, 19, 20, 21, 24});
            sk_pass_tp.legal_action_mask[kActionPass] = 1;  // tenpai
            std::vector<u16> tok128_p;
            std::vector<u16> ext_p;
            std::vector<u16> cf_p;
            std::vector<i8> dbk_p;
            int lc_p = 0;
            encode_v73_state(sk_pass_tp, false, tok128_p, ext_p, cf_p, dbk_p, lc_p);
            const int k_kpass_tp = find_cand_slot(dbk_p, lc_p, kActionPass);

            State sk_disc{};
            reset_state(sk_disc);
            sk_disc.current_player = 0;
            sk_disc.round.dealer = 1;
            sk_disc.round.score[0] = 250;
            sk_disc.round.score[1] = 255;
            sk_disc.round.score[2] = 245;
            sk_disc.round.score[3] = 250;
            sk_disc.round.dora_indicators[0] = 27;
            sk_disc.round.next_deck_ix = kDeadWallTiles + 5;  // live_wall == 6 <= 12
            set_hand25(sk_disc, 0, {0, 1, 2, 10, 11, 12, 13, 13, 13, 19, 20, 21, 24, 30});
            sk_disc.legal_action_mask[30] = 1;  // tenpai discard
            sk_disc.legal_action_mask[0] = 1;  // noten discard
            std::vector<u16> tok128_d;
            std::vector<u16> ext_d;
            std::vector<u16> cf_d;
            std::vector<i8> dbk_d;
            int lc_d = 0;
            encode_v73_state(sk_disc, false, tok128_d, ext_d, cf_d, dbk_d, lc_d);
            const int k_kd_tp = find_cand_slot(dbk_d, lc_d, 30);
            const int k_kd_nt = find_cand_slot(dbk_d, lc_d, 0);

            if (ry_tp <= 0.1F || ry_nt >= -0.1F || k_kpon < 0 || k_kchi < 0 || k_kpass < 0 ||
                k_kpass_tp < 0 || k_kd_tp < 0 || k_kd_nt < 0 || cf_at(cf, k_kpon, 13) != ry_tp ||
                cf_at(cf_p, k_kpass_tp, 13) != ry_tp || cf_at(cf_d, k_kd_tp, 13) != ry_tp ||
                cf_at(cf, k_kchi, 13) != ry_nt || cf_at(cf, k_kpass, 13) != ry_nt ||
                cf_at(cf_d, k_kd_nt, 13) != ry_nt) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(d) P1-4 Keishiki Ryukyoku c13 parity failed "
                    "(ry=%.4f/%.4f pon=%.4f pass_tp=%.4f disc_tp=%.4f chi=%.4f pass_nt=%.4f "
                    "disc_nt=%.4f)\n",
                    static_cast<double>(ry_tp),
                    static_cast<double>(ry_nt),
                    k_kpon >= 0 ? static_cast<double>(cf_at(cf, k_kpon, 13)) : -9.0,
                    k_kpass_tp >= 0 ? static_cast<double>(cf_at(cf_p, k_kpass_tp, 13)) : -9.0,
                    k_kd_tp >= 0 ? static_cast<double>(cf_at(cf_d, k_kd_tp, 13)) : -9.0,
                    k_kchi >= 0 ? static_cast<double>(cf_at(cf, k_kchi, 13)) : -9.0,
                    k_kpass >= 0 ? static_cast<double>(cf_at(cf, k_kpass, 13)) : -9.0,
                    k_kd_nt >= 0 ? static_cast<double>(cf_at(cf_d, k_kd_nt, 13)) : -9.0
                );
                return 1;
            }
        }

        std::printf(
            "[TEST 25] Stage S4 Zero-Init v7.3 Gate G2 Suite OK (v6 invariance + split-BF16 "
            "layout + Pon/Chi*Red + Daiminkan/Ankan/Kakan + 10-family open yaku + signed EV both "
            "signs + 1-meld danger + T=96 events + 0%% leakage + Bucket A P1-1/3/4 + 0 NaN/Inf)!\n"
        );
    }

    // 26. S_3 suit-equivariance of v7.3 tok_ext flush_d1 (col 5) for tied & non-tied honor melds
    {
        auto set_hand26 = [](State& s, int p, const std::vector<int>& tiles37) {
            std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
            std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
            for (int t : tiles37) {
                ++s.players.hand_with_red[p][t];
                ++s.players.hand[p][to_tile_type(t)];
            }
        };
        auto perm_face34 = [](int f, const int perm[3]) -> int {
            return (f >= 0 && f < 27) ? (perm[f / 9] * 9 + (f % 9)) : f;
        };
        auto perm_tile37 = [](int t, const int perm[3]) -> int {
            if (t >= 0 && t < 27) {
                return perm[t / 9] * 9 + (t % 9);
            }
            if (t >= 34 && t <= 36) {
                return 34 + perm[t - 34];
            }
            return t;
        };
        auto permute_state_suits = [&](const State& src, const int perm[3]) -> State {
            State dst = src;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (src.round.dora_indicators[d] >= 0) {
                    dst.round.dora_indicators[d] =
                        static_cast<i8>(perm_tile37(src.round.dora_indicators[d], perm));
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                std::memset(dst.players.hand[p], 0, sizeof(dst.players.hand[p]));
                std::memset(dst.players.hand_with_red[p], 0, sizeof(dst.players.hand_with_red[p]));
                for (int f = 0; f < kTileTypes; ++f) {
                    dst.players.hand[p][perm_face34(f, perm)] = src.players.hand[p][f];
                }
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    dst.players.hand_with_red[p][perm_tile37(t, perm)] =
                        src.players.hand_with_red[p][t];
                }
                const int dc = static_cast<int>(src.players.discard_counts[p]);
                for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                    const u16 rv = src.players.river[p][s];
                    const int rt = river_tile(rv);
                    if (rt >= 0) {
                        dst.players.river[p][s] = static_cast<u16>(
                            (rv & static_cast<u16>(~kRiverTileMask)) |
                            (static_cast<u16>(perm_tile37(rt, perm)) & kRiverTileMask)
                        );
                    }
                }
                const int mc = static_cast<int>(src.players.meld_counts[p]);
                for (int m = 0; m < mc && m < kMaxMelds; ++m) {
                    const u16 mw = src.players.melds[p][m];
                    if (!meld_is_empty(mw)) {
                        int act = meld_action(mw);
                        if (is_self_kan_action(act)) {
                            act = kTileTypesWithRed + perm_face34(act - kTileTypesWithRed, perm);
                        }
                        dst.players.melds[p][m] =
                            meld_make(act, perm_tile37(meld_target_tile(mw), perm), meld_src(mw));
                    }
                }
            }
            std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                if (src.legal_action_mask[t] != 0U) {
                    dst.legal_action_mask[perm_tile37(t, perm)] = src.legal_action_mask[t];
                }
            }
            return dst;
        };
        auto encode_ext26 = [&](const State& s, bool pub_view, std::vector<u16>& out_ext) {
            std::vector<u16> tok128(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            out_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            std::vector<u16> cf(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            std::vector<i8> desc_bk(32U * 16U, 0);
            ShantenOutV71 sh{};
            encode_actor_tokens_v72_fast(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                tok128.data(),
                &sh
            );
            PublicEventV72 ev96[kMaxEventsV73];
            const int ev_len = encode_public_events_v73(s, ev96);
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
            const int lc = std::min(std::max(raw_lc, 0), 32);
            if (lc > 0) {
                std::memcpy(desc_bk.data(), d_tmp, static_cast<std::size_t>(lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                sh,
                desc_bk.data(),
                lc,
                ev_len,
                pub_view,
                out_ext.data(),
                cf.data()
            );
        };
        auto ext_at26 = [](const std::vector<u16>& ext, int r, int c) -> float {
            return v72_detail::bf16_bits_to_float(
                ext[static_cast<std::size_t>(r * kTpuTokExtColsV73 + c)]
            );
        };
        auto verify_s3_equiv = [&](const State& base_st, bool pub_view, const char* label) -> bool {
            static constexpr int kPerms[6][3] = {
                {0, 1, 2},
                {1, 0, 2},
                {0, 2, 1},
                {2, 1, 0},
                {1, 2, 0},
                {2, 0, 1},
            };
            std::vector<u16> ext_base;
            encode_ext26(base_st, pub_view, ext_base);
            for (int pi = 1; pi < 6; ++pi) {
                const State ps = permute_state_suits(base_st, kPerms[pi]);
                std::vector<u16> ext_p;
                encode_ext26(ps, pub_view, ext_p);
                for (int f = 0; f < kTileTypes; ++f) {
                    const int pf = perm_face34(f, kPerms[pi]);
                    for (int c = 0; c < kTpuTokExtColsV73; ++c) {
                        const float v_base = ext_at26(ext_base, f, c);
                        const float v_perm = ext_at26(ext_p, pf, c);
                        if (v_base != v_perm) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 26 S_3 equivariance %s (pub=%d perm=%d f=%d->%d "
                                "c=%d base=%.6f perm=%.6f)\n",
                                label,
                                pub_view ? 1 : 0,
                                pi,
                                f,
                                pf,
                                c,
                                static_cast<double>(v_base),
                                static_cast<double>(v_perm)
                            );
                            return false;
                        }
                    }
                }
                for (int r = kTileTypes; r < kTpuTokenCountV72; ++r) {
                    for (int c = 0; c < kTpuTokExtColsV73; ++c) {
                        const float v_base = ext_at26(ext_base, r, c);
                        const float v_perm = ext_at26(ext_p, r, c);
                        if (v_base != v_perm) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 26 S_3 seat/match invariance %s (pub=%d perm=%d "
                                "r=%d c=%d base=%.6f perm=%.6f)\n",
                                label,
                                pub_view ? 1 : 0,
                                pi,
                                r,
                                c,
                                static_cast<double>(v_base),
                                static_cast<double>(v_perm)
                            );
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        const std::vector<int> hero_tiles = {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 27, 30};
        auto init_base26 = [&](State& st) {
            reset_state(st);
            st.current_player = 0;
            st.round.dealer = 0;
            st.round.dora_indicators[0] = 27;  // East -> South dora (suit-neutral)
            st.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand26(st, 0, hero_tiles);
            for (int t : hero_tiles) {
                st.legal_action_mask[t] = 1;
            }
        };

        // 26a. Honor meld (Pon Haku) + tied min suited discards (0 Man, 0 Pin, 4 Sou):
        //      other_suit_ratio = 4/4 >= 0.65 -> flush_s == true; BOTH Man & Pin get flush_d1 > 0
        //      with exact equality and full 6-perm S_3 equivariance (0.0F diff).
        State st_tie{};
        init_base26(st_tie);
        st_tie.players.melds[1][0] = meld_make(kActionPon, 31, 0);  // Pon Haku
        st_tie.players.meld_counts[1] = 1;
        st_tie.players.is_hand_concealed[1] = false;
        const int sou_discs[4] = {18, 20, 24, 26};  // 1s, 3s, 7s, 9s
        for (int s = 0; s < 4; ++s) {
            st_tie.players.river[1][s] = river_pack_discard(sou_discs[s], false, false);
        }
        st_tie.players.discard_counts[1] = 4;

        std::vector<u16> ext_tie;
        encode_ext26(st_tie, false, ext_tie);
        if (ext_at26(ext_tie, 35, 7) != 1.0F || ext_at26(ext_tie, 4, 5) <= 0.0F ||
            ext_at26(ext_tie, 4, 5) != ext_at26(ext_tie, 13, 5) ||
            ext_at26(ext_tie, 22, 5) != 0.0F || ext_at26(ext_tie, 32, 5) <= 0.0F) {
            std::fprintf(
                stderr,
                "FAIL: TEST 26a tied honor-meld flush_d1 failed (sig=%.1f 5m=%.4f 5p=%.4f "
                "5s=%.4f hatsu=%.4f)\n",
                static_cast<double>(ext_at26(ext_tie, 35, 7)),
                static_cast<double>(ext_at26(ext_tie, 4, 5)),
                static_cast<double>(ext_at26(ext_tie, 13, 5)),
                static_cast<double>(ext_at26(ext_tie, 22, 5)),
                static_cast<double>(ext_at26(ext_tie, 32, 5))
            );
            return 1;
        }
        for (int r = 0; r < 9; ++r) {
            if (ext_at26(ext_tie, r, 5) <= 0.0F ||
                ext_at26(ext_tie, r, 5) != ext_at26(ext_tie, 9 + r, 5) ||
                ext_at26(ext_tie, 18 + r, 5) != 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 26a rank %d tied Man/Pin/Sou flush_d1 failed (%.4f/%.4f/%.4f)\n",
                    r,
                    static_cast<double>(ext_at26(ext_tie, r, 5)),
                    static_cast<double>(ext_at26(ext_tie, 9 + r, 5)),
                    static_cast<double>(ext_at26(ext_tie, 18 + r, 5))
                );
                return 1;
            }
        }
        if (!verify_s3_equiv(st_tie, false, "26a-tied-honor") ||
            !verify_s3_equiv(st_tie, true, "26a-tied-honor")) {
            return 1;
        }

        // 26a2. 3-way tie: 2 honor melds (Pon Haku + Pon Hatsu), 0 discards -> ALL 3 suits equal > 0.
        State st_tie3{};
        init_base26(st_tie3);
        st_tie3.players.melds[1][0] = meld_make(kActionPon, 31, 0);
        st_tie3.players.melds[1][1] = meld_make(kActionPon, 32, 0);
        st_tie3.players.meld_counts[1] = 2;
        st_tie3.players.is_hand_concealed[1] = false;
        std::vector<u16> ext_tie3;
        encode_ext26(st_tie3, false, ext_tie3);
        if (ext_at26(ext_tie3, 35, 7) != 1.0F || ext_at26(ext_tie3, 4, 5) <= 0.0F ||
            ext_at26(ext_tie3, 4, 5) != ext_at26(ext_tie3, 13, 5) ||
            ext_at26(ext_tie3, 4, 5) != ext_at26(ext_tie3, 22, 5)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 26a2 3-way tied honor-meld flush_d1 failed (5m=%.4f 5p=%.4f 5s=%.4f)\n",
                static_cast<double>(ext_at26(ext_tie3, 4, 5)),
                static_cast<double>(ext_at26(ext_tie3, 13, 5)),
                static_cast<double>(ext_at26(ext_tie3, 22, 5))
            );
            return 1;
        }

        // 26b. Strictly unique minimum suit (0 Pin, 2 Man, 4 Sou): ONLY Pin (+ honors) gets > 0.
        State st_uniq{};
        init_base26(st_uniq);
        st_uniq.players.melds[1][0] = meld_make(kActionPon, 31, 0);  // Pon Haku
        st_uniq.players.meld_counts[1] = 1;
        st_uniq.players.is_hand_concealed[1] = false;
        const int uniq_discs[6] = {0, 8, 18, 20, 24, 26};  // 2 Man, 0 Pin, 4 Sou
        for (int s = 0; s < 6; ++s) {
            st_uniq.players.river[1][s] = river_pack_discard(uniq_discs[s], false, false);
        }
        st_uniq.players.discard_counts[1] = 6;

        std::vector<u16> ext_uniq;
        encode_ext26(st_uniq, false, ext_uniq);
        if (ext_at26(ext_uniq, 35, 7) != 1.0F || ext_at26(ext_uniq, 32, 5) <= 0.0F) {
            std::fprintf(stderr, "FAIL: TEST 26b unique-min flush_s / honor check failed!\n");
            return 1;
        }
        for (int r = 0; r < 9; ++r) {
            if (ext_at26(ext_uniq, r, 5) != 0.0F || ext_at26(ext_uniq, 9 + r, 5) <= 0.0F ||
                ext_at26(ext_uniq, 18 + r, 5) != 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 26b rank %d unique-min Pin flush_d1 failed (m=%.4f p=%.4f "
                    "s=%.4f)\n",
                    r,
                    static_cast<double>(ext_at26(ext_uniq, r, 5)),
                    static_cast<double>(ext_at26(ext_uniq, 9 + r, 5)),
                    static_cast<double>(ext_at26(ext_uniq, 18 + r, 5))
                );
                return 1;
            }
        }
        if (!verify_s3_equiv(st_uniq, false, "26b-unique-min")) {
            return 1;
        }

        // 26c. Suited 1-meld (Pon 5p, n_suits == 1, no honor meld): ONLY Pin gets flush_d1 == 1.0.
        State st_1s{};
        init_base26(st_1s);
        st_1s.players.melds[1][0] = meld_make(kActionPon, 13, 0);  // Pon 5p
        st_1s.players.meld_counts[1] = 1;
        st_1s.players.is_hand_concealed[1] = false;
        for (int s = 0; s < 4; ++s) {
            st_1s.players.river[1][s] = river_pack_discard(sou_discs[s], false, false);
        }
        st_1s.players.discard_counts[1] = 4;

        std::vector<u16> ext_1s;
        encode_ext26(st_1s, false, ext_1s);
        for (int r = 0; r < 9; ++r) {
            if (ext_at26(ext_1s, r, 5) != 0.0F || ext_at26(ext_1s, 9 + r, 5) != 1.0F ||
                ext_at26(ext_1s, 18 + r, 5) != 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 26c rank %d suited 1-meld flush_d1 failed (m=%.4f p=%.4f s=%.4f)\n",
                    r,
                    static_cast<double>(ext_at26(ext_1s, r, 5)),
                    static_cast<double>(ext_at26(ext_1s, 9 + r, 5)),
                    static_cast<double>(ext_at26(ext_1s, 18 + r, 5))
                );
                return 1;
            }
        }
        if (ext_at26(ext_1s, 32, 5) != 0.0F || !verify_s3_equiv(st_1s, false, "26c-suited-1meld")) {
            std::fprintf(stderr, "FAIL: TEST 26c suited 1-meld honor/S_3 check failed!\n");
            return 1;
        }

        std::printf(
            "[TEST 26] S_3 suit-equivariance tok_ext flush_d1 OK (2-way & 3-way tied honor melds "
            "+ all 6 S_3 perms 0.0F diff + unique-min non-tied + suited 1-meld non-regression)!\n"
        );
    }

    // 27. Standalone hydra3::vgrp::H3Grp2Mlp: 91,772B ABI round-trip, AVX-512 forward,
    //     Layer-0 terminal, Oorasu cliff Jacobian, and per-seat active A4 u4 pricing
    {
        std::vector<float> flat(hydra3::vgrp::kPayloadFloats, 0.0F);
        for (std::size_t i = 0U; i < flat.size(); ++i) {
            const float x = static_cast<float>((static_cast<int>(i * 73U + 19U) % 201) - 100);
            flat[i] = x * 0.0005F;
        }
        hydra3::vgrp::H3Grp2Mlp mlp;
        mlp.set_flat_weights(flat.data(), flat.size());
        const auto raw_bytes = mlp.save_bytes();
        if (raw_bytes.size() != hydra3::vgrp::kTotalBytes || raw_bytes.size() != 91772U ||
            std::memcmp(raw_bytes.data(), hydra3::vgrp::kMagic, 8U) != 0) {
            std::fprintf(stderr, "FAIL: TEST 27 H3Grp2Mlp binary header/size mismatch!\n");
            return 1;
        }
        hydra3::vgrp::H3Grp2Mlp mlp2;
        mlp2.load_bytes(raw_bytes.data(), raw_bytes.size());
        if (!mlp2.is_loaded()) {
            std::fprintf(stderr, "FAIL: TEST 27 H3Grp2Mlp load_bytes failed!\n");
            return 1;
        }

        const i32 sc_mid[4] = {28000, 26000, 24000, 22000};
        const u8 iw[4] = {0U, 1U, 2U, 3U};
        const hydra3::vgrp::RuleParams rp{};
        const auto res_mid = mlp2.eval_post_kyoku(
            sc_mid,
            iw,
            0,
            2,
            false,
            0,
            0,
            hydra3::vgrp::kDefaultPayoffPl120,
            rp
        );
        if (res_mid.ended) {
            std::fprintf(stderr, "FAIL: TEST 27 East-3 unexpectedly marked ended!\n");
            return 1;
        }
        for (int p = 0; p < 4; ++p) {
            float rsum = 0.0F;
            float csum = 0.0F;
            for (int r = 0; r < 4; ++r) {
                rsum += res_mid.probs[p][r];
                csum += res_mid.probs[r][p];
            }
            if (std::fabs(rsum - 1.0F) > 1.0e-5F || std::fabs(csum - 1.0F) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 27 doubly-stochastic check failed (rsum=%.6f csum=%.6f)\n",
                    static_cast<double>(rsum),
                    static_cast<double>(csum)
                );
                return 1;
            }
        }

        // Oorasu South-4 cliff vs safe blowout Jacobian sensitivity
        const i32 sc_cliff[4] = {31000, 29000, 20500, 19500};
        const i32 sc_safe[4] = {65000, 15000, 10000, 10000};
        float v_cliff[4] = {};
        float dv_cliff[4] = {};
        float v_safe[4] = {};
        float dv_safe[4] = {};
        mlp2.eval_vgrp_u4_and_jacobian(
            7,
            0,
            0,
            sc_cliff,
            hydra3::vgrp::kDefaultPayoffPl120,
            v_cliff,
            dv_cliff,
            iw,
            3,
            rp
        );
        mlp2.eval_vgrp_u4_and_jacobian(
            7,
            0,
            0,
            sc_safe,
            hydra3::vgrp::kDefaultPayoffPl120,
            v_safe,
            dv_safe,
            iw,
            3,
            rp
        );
        for (int s = 0; s < 4; ++s) {
            if (!std::isfinite(v_cliff[s]) || !std::isfinite(dv_cliff[s]) ||
                !std::isfinite(v_safe[s]) || !std::isfinite(dv_safe[s]) || dv_cliff[s] < 0.0F ||
                dv_safe[s] < 0.0F) {
                std::fprintf(stderr, "FAIL: TEST 27 non-finite/negative Jacobian!\n");
                return 1;
            }
        }
        if (!(dv_cliff[0] > dv_safe[0] + 1.0e-6F)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 27 Oorasu cliff seat-0 dv (%.6e) must exceed safe blowout (%.6e)\n",
                static_cast<double>(dv_cliff[0]),
                static_cast<double>(dv_safe[0])
            );
            return 1;
        }

        // Per-seat active A4 u4 payoff pricing (Arena vs Avoid-4th on identical scores)
        const i32 sc_eq[4] = {25000, 25000, 25000, 25000};
        const float u4_mix[4][4] = {
            {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
            {0.0F, 0.0F, 0.0F, -1.0F},
            {1.0F, 0.0F, 0.0F, 0.0F},
            {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        };
        float v_mix[4] = {};
        float dv_mix[4] = {};
        mlp2.eval_vgrp_u4_per_seat_and_jacobian(0, 0, 0, sc_eq, u4_mix, v_mix, dv_mix, iw, 0, rp);
        if (!(v_mix[1] < -0.05F && v_mix[2] > 0.05F && std::fabs(v_mix[0] - v_mix[1]) > 0.10F)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 27 per-seat A4 u4 pricing failed (v=%.4f, %.4f, %.4f, %.4f)\n",
                static_cast<double>(v_mix[0]),
                static_cast<double>(v_mix[1]),
                static_cast<double>(v_mix[2]),
                static_cast<double>(v_mix[3])
            );
            return 1;
        }
        std::printf(
            "[TEST 27] Standalone H3Grp2Mlp OK (91,772B ABI, doubly-stochastic, Oorasu cliff "
            "dv=%.2e vs safe=%.2e, per-seat A4 u4 v=[%.3f,%.3f,%.3f,%.3f])\n",
            static_cast<double>(dv_cliff[0]),
            static_cast<double>(dv_safe[0]),
            static_cast<double>(v_mix[0]),
            static_cast<double>(v_mix[1]),
            static_cast<double>(v_mix[2]),
            static_cast<double>(v_mix[3])
        );
    }

    // 28. VR-3 ImagDeal-Anti M=8: bit-exact 0-overlap physical disjointness between paired
    //     (2j, 2j+1) starting hands + dora indicators (53 + 2 vs 53 + 2), valid 136-tile multiset,
    //     and per_seat_queues=1 preservation
    {
        constexpr int B_ANTI = 64;
        MahCuTpuPool anti_pool(tables_dir, B_ANTI, 1, 4, 20261222ULL, 0, 16, true, 1, true, false);
        anti_pool.set_imag_deal_anti(true);
        if (!anti_pool.imag_deal_anti()) {
            std::fprintf(stderr, "FAIL: TEST 28 set_imag_deal_anti getter mismatch!\n");
            return 1;
        }
        anti_pool.reset_cohort(0, false, true);
        anti_pool.clear_imag_deals();
        std::vector<i32> acts_anti(B_ANTI, 0);
        const auto& bfa_i = anti_pool.buffers(0);
        for (int step = 0; step < 220 && anti_pool.imag_deal_snap_count() < 16; ++step) {
            for (int g = 0; g < B_ANTI; ++g) {
                const int lc = bfa_i.legal_counts.ptr[g];
                acts_anti[g] = (lc > 0) ? bfa_i.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
            }
            anti_pool.step_and_encode(0, acts_anti.data(), false, true, true, false, false);
            anti_pool.capture_imag_deals(0, step);
        }
        const auto& ib = anti_pool.materialize_captured_imag_deals(8, 0xA171C0DEULL, true, true);
        if (ib.n_kyoku < 8 || ib.n_imag != ib.n_kyoku * 9) {
            std::fprintf(
                stderr,
                "FAIL: TEST 28 captured kyoku=%d n_imag=%d invalid!\n",
                ib.n_kyoku,
                ib.n_imag
            );
            return 1;
        }

        auto check_anti_pair = [&](const State& sa, const State& sb) -> bool {
            // 1) Exact 136-tile multiset conservation on both deals
            for (const State* sp : {&sa, &sb}) {
                int c37[kTileTypesWithRed] = {};
                int c34[kTileTypes] = {};
                int tot = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    int ph = 0;
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        const int c = static_cast<int>(sp->players.hand_with_red[p][t]);
                        if (c < 0) {
                            return false;
                        }
                        c37[t] += c;
                        c34[to_tile_type(t)] += c;
                        ph += c;
                    }
                    if (ph != ((p == static_cast<int>(sp->round.dealer)) ? 14 : 13)) {
                        return false;
                    }
                    tot += ph;
                }
                const int hi_ix =
                    (sp->round.per_seat_queues != 0U) ? kFirstDrawIndex : sp->round.next_deck_ix;
                for (int ix = 0; ix <= hi_ix; ++ix) {
                    const int t = static_cast<int>(sp->round.deck[ix]);
                    if (sp->round.per_seat_queues != 0U &&
                        t == static_cast<int>(kDrawnDeckSentinel)) {
                        continue;
                    }
                    if (t < 0 || t >= kTileTypesWithRed) {
                        return false;
                    }
                    ++c37[t];
                    ++c34[to_tile_type(t)];
                    ++tot;
                }
                if (tot != kPhysicalTiles || c37[34] != 1 || c37[35] != 1 || c37[36] != 1 ||
                    c37[4] != 3 || c37[13] != 3 || c37[22] != 3) {
                    return false;
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    if (c34[f] != 4) {
                        return false;
                    }
                }
            }
            // 2) Bit-exact 0-overlap physical disjointness:
            //    sb's {ura(8), dora(9)} U hands+dealer_draw([83..135]) MUST equal
            //    sa's deck[{76, 77} U [15..67]], which is strictly disjoint from sa's
            //    {8, 9} U [83..135] (53 + 2 vs 53 + 2 = 110 <= 136)!
            if (sb.round.dora_indicators[0] != sa.round.deck[77] ||
                sb.round.ura_dora_indicators[0] != sa.round.deck[76] ||
                sa.round.dora_indicators[0] != sb.round.deck[77] ||
                sa.round.ura_dora_indicators[0] != sb.round.deck[76]) {
                return false;
            }
            int hands_b[kTileTypesWithRed] = {};
            int slice_a[kTileTypesWithRed] = {};
            int hands_a[kTileTypesWithRed] = {};
            int slice_b[kTileTypesWithRed] = {};
            for (int p = 0; p < kPlayers; ++p) {
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    hands_a[t] += static_cast<int>(sa.players.hand_with_red[p][t]);
                    hands_b[t] += static_cast<int>(sb.players.hand_with_red[p][t]);
                }
            }
            for (int ix = 15; ix <= 67; ++ix) {
                ++slice_a[static_cast<int>(sa.round.deck[ix])];
                ++slice_b[static_cast<int>(sb.round.deck[ix])];
            }
            if (std::memcmp(hands_b, slice_a, sizeof(hands_b)) != 0 ||
                std::memcmp(hands_a, slice_b, sizeof(hands_a)) != 0) {
                return false;
            }
            // Combined 55+55 opening multiset must never exceed 136-tile physical capacity
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                int ca = hands_a[t] + ((sa.round.dora_indicators[0] == t) ? 1 : 0) +
                    ((sa.round.ura_dora_indicators[0] == t) ? 1 : 0);
                int cb = hands_b[t] + ((sb.round.dora_indicators[0] == t) ? 1 : 0) +
                    ((sb.round.ura_dora_indicators[0] == t) ? 1 : 0);
                const int cap = (t >= 34) ? 1 : ((t == 4 || t == 13 || t == 22) ? 3 : 4);
                if (ca + cb > cap) {
                    return false;
                }
            }
            return true;
        };

        int pairs_checked = 0;
        for (int k = 0; k < ib.n_kyoku; ++k) {
            const int base = k * 9;
            for (int j = 0; j < 4; ++j) {
                const State& sa = ib.states[static_cast<std::size_t>(base + 1 + 2 * j)];
                const State& sb = ib.states[static_cast<std::size_t>(base + 1 + 2 * j + 1)];
                if (!check_anti_pair(sa, sb)) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 28 antithetic pair check failed (k=%d, j=%d)!\n",
                        k,
                        j
                    );
                    return 1;
                }
                ++pairs_checked;
            }
        }

        // Also verify per_seat_queues=1 preservation under 68-swap antithetic reshuffle
        State ps_real = ib.states[0];
        ps_real.round.per_seat_queues = 1U;
        State ps_a{};
        State ps_b{};
        vr2_detail::reshuffle_opening_deal_state(
            anti_pool.tables(),
            anti_pool.rules(),
            ps_real,
            0x51525354ULL,
            7ULL,
            0,
            1U,
            ps_a,
            true
        );
        vr2_detail::reshuffle_opening_deal_state(
            anti_pool.tables(),
            anti_pool.rules(),
            ps_real,
            0x51525354ULL,
            7ULL,
            0,
            2U,
            ps_b,
            true
        );
        const int ps_d = static_cast<int>(ps_real.round.dealer) & 3;
        if (ps_a.round.per_seat_queues != 1U || ps_b.round.per_seat_queues != 1U ||
            ps_a.round.deck[kFirstDrawIndex] != static_cast<i8>(kDrawnDeckSentinel) ||
            ps_b.round.deck[kFirstDrawIndex] != static_cast<i8>(kDrawnDeckSentinel) ||
            ps_a.round.seat_draw_cnt[ps_d] != 1U || ps_b.round.seat_draw_cnt[ps_d] != 1U ||
            !check_anti_pair(ps_a, ps_b)) {
            std::fprintf(stderr, "FAIL: TEST 28 per_seat_queues=1 antithetic check failed!\n");
            return 1;
        }
        std::printf(
            "[TEST 28] VR-3 ImagDeal-Anti M=8 OK (kyokus=%d pairs=%d bit-exact 0-overlap "
            "53+2 vs 53+2 disjointness + per_seat_queues=1 preserved!)\n",
            ib.n_kyoku,
            pairs_checked
        );
    }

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
                const double prob = static_cast<double>(u37_pre[t37]) / static_cast<double>(tot_u);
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
                "FAIL: TEST 29b cache did not invalidate on honba change (%d->%d, bv %.6f->%.6f)\n",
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
                const std::size_t base =
                    static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivat28Channels);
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

    // 30. VR-3 DrawCV-37 exact U_k[0..36]: sum(U_k) == unseen + 1, U_k[obs] >= 1, red-5 accounting
    //     on hands/melds/rivers/dora incl. Ankan simultaneous kan-dora + rinshan, use_red_fives=false,
    //     per_seat_queues=1, and draw_is_new == 0 on claim turns / kyoku_done / term_done
    {
        // 30a. Synthetic exact red-5 accounting across hands, rivers, melds, and Ankan kan-dora
        State s30{};
        reset_state(s30);
        s30.current_player = 0;
        s30.round.dealer = 0;
        s30.round.n_kan_doras = 1;  // Ankan simultaneously flipped dora_indicators[1] == 0m (34)!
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
                "FAIL: TEST 30a Ankan+red5 U_k check failed (sum=%d 5m=%u/%u 5p=%u/%u 5s=%u/%u)\n",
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
        const int sum30b = vr2_detail::compute_draw_u37_post_step(s30b, pool.rules(), 34, u37_s30b);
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
        const int sum_nr = vr2_detail::compute_draw_u37_post_step(s30b, no_red_rules, 4, u37_nored);
        if (sum_nr != 132 || u37_nored[34] != 0U || u37_nored[35] != 0U || u37_nored[36] != 0U ||
            u37_nored[4] != 4U || u37_nored[13] != 4U) {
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
            MahCuTpuPool dcv_no_fa(tables_dir, 16, 1, 2, 20263738ULL, 0, 16, false, 1, true, true);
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
                        act = (lc > 0) ? bf30.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)] : 0;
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
                a30[g] = (lc > 0) ? bf30_ps.cand_action_id_bk.ptr[g * 32 + ((step + g) % lc)] : 0;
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

    // 31. Gate (a): Randomized Information-Set Leak Fuzzer (test_infoset_leak_fuzzer)
    {
        const auto& tables = pool.tables();
        const RuleConfig rules = pool.rules();
        V72EncodeMeta meta_fa = pool.meta();
        meta_fa.privq_factorization_a = true;

        auto harvest_live_states = [&](int target_n, u64 hseed) -> std::vector<State> {
            constexpr int BH = 128;
            MahCuTpuPool
                hpool(tables_dir, BH, 1, 8, hseed, 0, 16, true, 1, true, false, kWireVersionV73);
            hpool.reset_cohort(0, false, true);
            const auto& hbf = hpool.buffers(0);
            std::vector<State> out;
            out.reserve(static_cast<std::size_t>(target_n));
            std::vector<i32> acts(BH, 0);
            int n_disc = 0;
            int n_claim = 0;
            int n_rii = 0;
            int n_kan = 0;
            int n_win = 0;
            int n_oorasu = 0;
            for (int step = 0; step < 320 && static_cast<int>(out.size()) < target_n; ++step) {
                for (int g = 0; g < BH && static_cast<int>(out.size()) < target_n; ++g) {
                    const State& st = hpool.state(0, g);
                    if (!st.terminated && step >= 12) {
                        const int act_p = static_cast<int>(st.current_player) & 3;
                        const bool is_claim = (st.round.target >= 0);
                        const bool has_win = (st.legal_action_mask[kActionTsumo] != 0U) ||
                            (st.legal_action_mask[kActionRon] != 0U);
                        const bool is_rii = (st.players.riichi[act_p] != 0) ||
                            (st.players.riichi[0] != 0) || (st.players.riichi[1] != 0) ||
                            (st.players.riichi[2] != 0) || (st.players.riichi[3] != 0);
                        const bool has_kan = (st.players.n_kan[0] + st.players.n_kan[1] +
                                              st.players.n_kan[2] + st.players.n_kan[3]) > 0;
                        const bool is_oor = (st.round.round >= 7);
                        const bool interesting = (has_win && n_win < target_n / 4) ||
                            (is_claim && n_claim < target_n / 3) ||
                            (has_kan && n_kan < target_n / 6) ||
                            (is_oor && n_oorasu < target_n / 6) ||
                            (is_rii && n_rii < target_n / 3) ||
                            (((step * 13 + g) % 17) == 0 && n_disc < target_n);
                        if (interesting) {
                            out.push_back(st);
                            if (has_win) {
                                ++n_win;
                            }
                            if (is_claim) {
                                ++n_claim;
                            } else {
                                ++n_disc;
                            }
                            if (is_rii) {
                                ++n_rii;
                            }
                            if (has_kan) {
                                ++n_kan;
                            }
                            if (is_oor) {
                                ++n_oorasu;
                            }
                        }
                    }
                }
                for (int g = 0; g < BH; ++g) {
                    const State& st = hpool.state(0, g);
                    const int lc = hbf.legal_counts.ptr[g];
                    const i32* cids = hbf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
                    i32 pick = (lc > 0) ? cids[(step * 7 + g * 3) % lc] : 0;
                    if (st.legal_action_mask[kActionTsumo] != 0U && ((step + g) & 1) == 0) {
                        pick = kActionTsumo;
                    } else if (st.legal_action_mask[kActionRon] != 0U && ((step + g) & 1) == 0) {
                        pick = kActionRon;
                    } else {
                        for (int i = 0; i < lc && i < 32; ++i) {
                            const i32 a = cids[i];
                            if (is_fused_riichi_action(a) || a == kActionOpenKan ||
                                is_self_kan_action(a) || a == kActionPon || a == kActionPonRed ||
                                is_chi_action(a)) {
                                if (((step + g + i) % 3) == 0) {
                                    pick = a;
                                    break;
                                }
                            }
                        }
                    }
                    acts[static_cast<std::size_t>(g)] = pick;
                }
                hpool.step_and_encode(0, acts.data(), false, true, true, false, false);
            }
            return out;
        };

        auto count_hero_ura_hits = [&](const State& s) -> int {
            const int actor = static_cast<int>(s.current_player) & 3;
            const int actor_mc = static_cast<int>(s.players.meld_counts[actor]);
            int hero_full[kTileTypes];
            for (int f = 0; f < kTileTypes; ++f) {
                hero_full[f] = static_cast<int>(s.players.hand[actor][f]);
            }
            v72_detail::v72_add_melds_face34(s.players.melds[actor], actor_mc, hero_full);
            const bool can_tsumo = (s.legal_action_mask[kActionTsumo] != 0U);
            const int tgt = static_cast<int>(s.round.target);
            if (!can_tsumo && tgt >= 0 && tgt < kTileTypesWithRed) {
                ++hero_full[to_tile_type(tgt)];
            }
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            dora_indicators_for_state(s, ind, ura);
            int hits = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (ind[d] >= 0 && ind[d] < kTileTypesWithRed && ura[d] >= 0 &&
                    ura[d] < kTileTypesWithRed) {
                    hits += hero_full[v72_detail::dora_next_face(to_tile_type(ura[d]))];
                }
            }
            return hits;
        };

        auto collect_unseen_slots = [&](const State& s, std::vector<int>& slots_out) {
            slots_out.clear();
            int tot_kan = 0;
            for (int p = 0; p < kPlayers; ++p) {
                tot_kan += static_cast<int>(s.players.n_kan[p]);
            }
            tot_kan = std::min(tot_kan, kMaxKansPerRound);
            const int n_kan_doras = static_cast<int>(s.round.n_kan_doras);
            const int next_ix = clamp_int(s.round.next_deck_ix, -1, kPhysicalTiles - 1);
            const bool psq = (s.round.per_seat_queues != 0U);
            const int hi_c = psq ? kFirstDrawIndex : next_ix;
            for (int ix = 0; ix <= hi_c; ++ix) {
                const bool drn = psq && ix >= kDeadWallTiles &&
                    static_cast<u8>(s.round.deck[ix]) == kDrawnDeckSentinel;
                if (!drn &&
                    deck_slot_is_unseen(ix, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
                    slots_out.push_back(ix);
                }
            }
        };

        struct EncodedBundle {
            std::vector<u16> tok_pub;
            std::vector<u16> tok_pub_ref;
            std::vector<u16> tok_ext;
            std::vector<u16> tok_ext_nocand;
            std::vector<u16> cand_feat;
            std::vector<u32> events_u32;
            int ev_len = 0;
            std::vector<i8> desc_bk;
            int lc = 0;
            std::vector<u16> priv_extra;
            std::vector<u16> priv_ref;
            std::vector<u8> b1;
            u64 b2_wait[3] = {};
            u64 b2_danger[3] = {};
        };

        auto encode_bundle = [&](const State& s, EncodedBundle& eb) {
            eb.tok_pub.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            eb.tok_pub_ref.assign(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            eb.tok_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            eb.tok_ext_nocand.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            eb.cand_feat.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            eb.events_u32.assign(static_cast<std::size_t>(kMaxEventsV73), 0U);
            eb.desc_bk.assign(32U * 16U, 0);
            eb.priv_extra.assign(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            eb.priv_ref.assign(static_cast<std::size_t>(kPrivTokenFloatsV72), 0U);
            eb.b1.assign(4U * 37U, 0U);

            ShantenOutV71 sh{};
            V72SharedForV73 sh_v73{};
            encode_actor_tokens_v72_fast(
                tables,
                s,
                rules,
                meta_fa,
                false,
                eb.tok_pub.data(),
                &sh,
                &sh_v73
            );
            encode_actor_tokens_v72(tables, s, rules, meta_fa, false, eb.tok_pub_ref.data());
            PublicEventV72 ev96[kMaxEventsV73];
            eb.ev_len = encode_public_events_v73(s, ev96);
            std::memcpy(
                eb.events_u32.data(),
                ev96,
                static_cast<std::size_t>(kMaxEventsV73) * sizeof(u32)
            );
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
            eb.lc = std::min(std::max(raw_lc, 0), 32);
            if (eb.lc > 0) {
                std::memcpy(eb.desc_bk.data(), d_tmp, static_cast<std::size_t>(eb.lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                tables,
                s,
                rules,
                meta_fa,
                sh,
                eb.desc_bk.data(),
                eb.lc,
                eb.ev_len,
                false,
                eb.tok_ext.data(),
                eb.cand_feat.data(),
                &sh_v73
            );
            encode_v73_ext_and_cand_feat(
                tables,
                s,
                rules,
                meta_fa,
                sh,
                nullptr,
                0,
                eb.ev_len,
                false,
                eb.tok_ext_nocand.data(),
                nullptr,
                &sh_v73
            );
            encode_priv_extra_v72(
                tables,
                s,
                eb.priv_extra.data(),
                eb.b1.data(),
                eb.b2_wait,
                eb.b2_danger,
                &rules,
                true
            );
            encode_priv_tokens_v72(tables, s, rules, meta_fa, eb.priv_ref.data());
        };

        std::vector<State> snaps = harvest_live_states(320, 20263131ULL);
        // Add an explicit Oorasu Riichi Tsumo snapshot to guarantee ura-subtraction fuzzing.
        {
            State st_oor{};
            reset_state(st_oor);
            st_oor.current_player = 0;
            st_oor.round.dealer = 3;
            st_oor.round.round = 7;
            st_oor.round.round_limit = 7;
            st_oor.round.next_deck_ix = 40;
            st_oor.round.last_deck_ix = 14;
            st_oor.round.score[0] = 150;
            st_oor.round.score[1] = 260;
            st_oor.round.score[2] = 280;
            st_oor.round.score[3] = 310;
            st_oor.round.dora_indicators[0] = 0;
            st_oor.round.ura_dora_indicators[0] = 23;
            st_oor.round.deck[kFirstDoraIndicatorIndex] = 0;
            st_oor.round.deck[kFirstDoraIndicatorIndex - 1] = 23;
            i8 h0[kTileTypesWithRed] = {};
            for (int t : {1, 2, 3, 10, 11, 12, 14, 15, 16, 19, 20, 21, 24, 24}) {
                ++h0[t];
            }
            set_player_hand(st_oor.players, 0, h0);
            i8 h_op[kTileTypesWithRed] = {};
            for (int t : {0, 0, 4, 5, 6, 7, 8, 9, 13, 17, 18, 22, 26}) {
                ++h_op[t];
            }
            for (int op = 1; op < 4; ++op) {
                set_player_hand(st_oor.players, op, h_op);
            }
            for (int ix = 0; ix <= 40; ++ix) {
                if (ix != kFirstDoraIndicatorIndex && ix != kFirstDoraIndicatorIndex - 1) {
                    st_oor.round.deck[ix] = static_cast<i8>(ix % 34);
                }
            }
            st_oor.players.riichi[0] = true;
            st_oor.legal_action_mask[kActionTsumogiri] = 1U;
            st_oor.legal_action_mask[kActionTsumo] = 1U;
            st_oor.players.legal_action_mask[0][kActionTsumogiri] = 1U;
            st_oor.players.legal_action_mask[0][kActionTsumo] = 1U;
            st_oor.players.has_yaku[0][kWinCurrentTile] = true;
            st_oor.players.fan[0][kWinCurrentTile] = 5;
            st_oor.players.fu[0][kWinCurrentTile] = 20;
            snaps.push_back(st_oor);
        }

        std::mt19937_64 rng31(0xA1B2C3D4E5F60718ULL);
        int leak_errs = 0;
        int wall_leak_errs = 0;
        std::vector<int> unseen_slots;
        std::vector<i8> tile_pool;
        for (std::size_t si = 0; si < snaps.size(); ++si) {
            const State& st = snaps[si];
            const int actor = static_cast<int>(st.current_player) & 3;
            collect_unseen_slots(st, unseen_slots);

            EncodedBundle b_orig{};
            encode_bundle(st, b_orig);

            // Check 1: Full unseen-tile scramble (opp hands + live wall + dead wall + ura + rinshan).
            State st_scr = st;
            tile_pool.clear();
            int opp_sz[3] = {};
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                int cnt = 0;
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    for (int c = 0; c < static_cast<int>(st.players.hand_with_red[op][t]); ++c) {
                        tile_pool.push_back(static_cast<i8>(t));
                        ++cnt;
                    }
                }
                opp_sz[o] = cnt;
            }
            for (int ix : unseen_slots) {
                tile_pool.push_back(st.round.deck[ix]);
            }
            std::shuffle(tile_pool.begin(), tile_pool.end(), rng31);
            std::size_t pos = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                i8 h37_op[kTileTypesWithRed] = {};
                for (int j = 0; j < opp_sz[o] && pos < tile_pool.size(); ++j, ++pos) {
                    const int t = static_cast<int>(tile_pool[pos]);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        ++h37_op[t];
                    }
                }
                set_player_hand(st_scr.players, op, h37_op);
                hand_can_win_all(
                    tables,
                    st_scr.players.hand_with_red[op],
                    st_scr.players.can_win[op]
                );
            }
            for (int ix : unseen_slots) {
                if (pos < tile_pool.size()) {
                    st_scr.round.deck[ix] = tile_pool[pos++];
                }
            }
            const int n_dora = revealed_omote_dora_count(
                static_cast<int>(st_scr.round.n_kan_doras),
                rules.enable_kan_dora
            );
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int uix = kFirstDoraIndicatorIndex - 1 - 2 * d;
                st_scr.round.ura_dora_indicators[d] =
                    (d < n_dora && rules.enable_ura_dora && uix >= 0) ? st_scr.round.deck[uix]
                                                                      : static_cast<i8>(-1);
            }
            if ((st.legal_action_mask[kActionTsumo] != 0U ||
                 st.legal_action_mask[kActionRon] != 0U) &&
                st.players.riichi[actor] != 0 && st.players.fu[actor][kWinCurrentTile] > 0) {
                const int old_u = count_hero_ura_hits(st);
                const int new_u = count_hero_ura_hits(st_scr);
                st_scr.players.fan[actor][kWinCurrentTile] =
                    std::max(1, st.players.fan[actor][kWinCurrentTile] + (new_u - old_u));
            }

            EncodedBundle b_scr{};
            encode_bundle(st_scr, b_scr);
            if (b_orig.tok_pub != b_scr.tok_pub || b_orig.tok_pub_ref != b_scr.tok_pub_ref ||
                b_orig.tok_ext != b_scr.tok_ext || b_orig.tok_ext_nocand != b_scr.tok_ext_nocand ||
                b_orig.cand_feat != b_scr.cand_feat || b_orig.ev_len != b_scr.ev_len ||
                b_orig.events_u32 != b_scr.events_u32 || b_orig.lc != b_scr.lc ||
                b_orig.desc_bk != b_scr.desc_bk ||
                std::memcmp(
                    st.legal_action_mask,
                    st_scr.legal_action_mask,
                    sizeof(st.legal_action_mask)
                ) != 0) {
                ++leak_errs;
            }

            // Check 2: Factorization-A live-wall vs dead-wall/ura/rinshan partition scramble.
            State st_wall = st;
            tile_pool.clear();
            for (int ix : unseen_slots) {
                tile_pool.push_back(st.round.deck[ix]);
            }
            std::shuffle(tile_pool.begin(), tile_pool.end(), rng31);
            for (std::size_t j = 0; j < unseen_slots.size(); ++j) {
                st_wall.round.deck[unseen_slots[j]] = tile_pool[j];
            }
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int uix = kFirstDoraIndicatorIndex - 1 - 2 * d;
                st_wall.round.ura_dora_indicators[d] =
                    (d < n_dora && rules.enable_ura_dora && uix >= 0) ? st_wall.round.deck[uix]
                                                                      : static_cast<i8>(-1);
            }
            if ((st.legal_action_mask[kActionTsumo] != 0U ||
                 st.legal_action_mask[kActionRon] != 0U) &&
                st.players.riichi[actor] != 0 && st.players.fu[actor][kWinCurrentTile] > 0) {
                const int old_u = count_hero_ura_hits(st);
                const int new_u = count_hero_ura_hits(st_wall);
                st_wall.players.fan[actor][kWinCurrentTile] =
                    std::max(1, st.players.fan[actor][kWinCurrentTile] + (new_u - old_u));
            }
            EncodedBundle b_wall{};
            encode_bundle(st_wall, b_wall);
            if (b_orig.priv_extra != b_wall.priv_extra || b_orig.b1 != b_wall.b1 ||
                std::memcmp(b_orig.b2_wait, b_wall.b2_wait, sizeof(b_orig.b2_wait)) != 0 ||
                std::memcmp(b_orig.b2_danger, b_wall.b2_danger, sizeof(b_orig.b2_danger)) != 0 ||
                b_orig.priv_ref != b_wall.priv_ref) {
                if (wall_leak_errs < 3) {
                    std::fprintf(
                        stderr,
                        "  [TEST 31] wall leak snap=%zu: pe=%d b1=%d b2w=%d b2d=%d pref=%d\n",
                        si,
                        int(b_orig.priv_extra != b_wall.priv_extra),
                        int(b_orig.b1 != b_wall.b1),
                        int(std::memcmp(b_orig.b2_wait, b_wall.b2_wait, sizeof(b_orig.b2_wait)) !=
                            0),
                        int(std::memcmp(
                                b_orig.b2_danger,
                                b_wall.b2_danger,
                                sizeof(b_orig.b2_danger)
                            ) != 0),
                        int(b_orig.priv_ref != b_wall.priv_ref)
                    );
                }
                ++wall_leak_errs;
            }
        }

        std::printf(
            "[TEST 31] Gate(a) InfoSet & Fact-A Leak Fuzzer OK: snaps=%zu pub_leaks=%d "
            "fact_a_wall_leaks=%d\n",
            snaps.size(),
            leak_errs,
            wall_leak_errs
        );
        if (snaps.size() < 256U || leak_errs != 0 || wall_leak_errs != 0) {
            std::fprintf(stderr, "FAIL: TEST 31 Gate(a) leak fuzzer failed!\n");
            return 1;
        }
    }

    // 32. Gate (c): Raw-State S_3 6-Permutation Equivariance & TPU<->Ref Parity Fuzzer
    {
        const auto& tables = pool.tables();
        const RuleConfig rules = pool.rules();
        V72EncodeMeta meta_fa = pool.meta();
        meta_fa.privq_factorization_a = true;

        auto p_face = [](int f, const int pi[3]) -> int {
            return (f >= 0 && f < 27) ? (pi[f / 9] * 9 + (f % 9)) : f;
        };
        auto p_t37 = [&](int t, const int pi[3]) -> int {
            if (t >= 0 && t < 27) {
                return p_face(t, pi);
            }
            if (t >= 34 && t < 37) {
                return 34 + pi[t - 34];
            }
            return t;
        };
        auto p_act = [&](int a, const int pi[3]) -> int {
            if (a >= 0 && a < 37) {
                return p_t37(a, pi);
            }
            if (a >= 37 && a < 71) {
                return 37 + p_face(a - 37, pi);
            }
            if (a >= 87 && a < 124) {
                return 87 + p_t37(a - 87, pi);
            }
            return a;
        };
        auto p_meld = [&](u16 mw, const int pi[3]) -> u16 {
            if (meld_is_empty(mw)) {
                return mw;
            }
            const int act = meld_action(mw);
            const int tgt = meld_target_tile(mw);
            const int src = meld_src(mw);
            return meld_make(p_act(act, pi), p_t37(tgt, pi), src);
        };
        auto p_river = [&](u16 rv, const int pi[3]) -> u16 {
            if (rv == kEmptyRiver) {
                return rv;
            }
            const int t = static_cast<int>(rv & kRiverTileMask);
            return static_cast<u16>((rv & ~kRiverTileMask) | static_cast<u16>(p_t37(t, pi)));
        };
        auto perm_state_full = [&](const State& src, const int pi[3]) -> State {
            State dst = src;
            std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
            for (int a = 0; a < kMaxActions; ++a) {
                if (src.legal_action_mask[a] != 0U) {
                    dst.legal_action_mask[p_act(a, pi)] = src.legal_action_mask[a];
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                i8 h37[kTileTypesWithRed] = {};
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    h37[p_t37(t, pi)] = src.players.hand_with_red[p][t];
                }
                set_player_hand(dst.players, p, h37);
                std::memset(dst.players.legal_action_mask[p], 0, kMaxActions);
                for (int a = 0; a < kMaxActions; ++a) {
                    if (src.players.legal_action_mask[p][a] != 0U) {
                        dst.players.legal_action_mask[p][p_act(a, pi)] =
                            src.players.legal_action_mask[p][a];
                    }
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    dst.players.can_win[p][p_face(f, pi)] = src.players.can_win[p][f];
                    dst.players.pon[p][p_face(f, pi)] = src.players.pon[p][f];
                }
                for (int m = 0; m < kMaxMelds; ++m) {
                    dst.players.melds[p][m] = p_meld(src.players.melds[p][m], pi);
                }
                for (int s = 0; s < kMaxRiverTiles; ++s) {
                    dst.players.river[p][s] = p_river(src.players.river[p][s], pi);
                }
            }
            const int rstep = std::min<int>(src.round.round_step, kActionHistoryLength);
            for (int hi = 0; hi < rstep; ++hi) {
                if (src.round.action_history[0][hi] >= 0) {
                    const int ea = static_cast<int>(src.round.action_history[1][hi]) & 0x7F;
                    dst.round.action_history[1][hi] = static_cast<i8>(p_act(ea, pi));
                }
            }
            for (int ix = 0; ix < kPhysicalTiles; ++ix) {
                const int t = static_cast<int>(src.round.deck[ix]);
                if (t >= 0 && t < kTileTypesWithRed) {
                    dst.round.deck[ix] = static_cast<i8>(p_t37(t, pi));
                }
            }
            if (src.round.last_draw >= 0 && src.round.last_draw < kTileTypesWithRed) {
                dst.round.last_draw = static_cast<i8>(p_t37(src.round.last_draw, pi));
            }
            if (src.round.target >= 0 && src.round.target < kTileTypesWithRed) {
                dst.round.target = static_cast<i8>(p_t37(src.round.target, pi));
            }
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (src.round.dora_indicators[d] >= 0 &&
                    src.round.dora_indicators[d] < kTileTypesWithRed) {
                    dst.round.dora_indicators[d] =
                        static_cast<i8>(p_t37(src.round.dora_indicators[d], pi));
                }
                if (src.round.ura_dora_indicators[d] >= 0 &&
                    src.round.ura_dora_indicators[d] < kTileTypesWithRed) {
                    dst.round.ura_dora_indicators[d] =
                        static_cast<i8>(p_t37(src.round.ura_dora_indicators[d], pi));
                }
            }
            return dst;
        };

        auto sanitize_s3_tok_pub = [](std::vector<u16>& tok) {
            constexpr u16 kHalfBf = 0x3F00U;
            for (int f = 0; f < 27; ++f) {
                tok[static_cast<std::size_t>(f * kTpuTokenWidthV72 + 95)] = 0U;
            }
            for (int rel = 0; rel < 4; ++rel) {
                u16* const r =
                    tok.data() + static_cast<std::size_t>((34 + rel) * kTpuTokenWidthV72);
                float vals[3] = {
                    v72_detail::bf16_bits_to_float(r[45]),
                    v72_detail::bf16_bits_to_float(r[46]),
                    v72_detail::bf16_bits_to_float(r[47]),
                };
                std::sort(vals, vals + 3);
                r[45] = token_wire_detail::float_to_bfloat16_bits(vals[0]);
                r[46] = token_wire_detail::float_to_bfloat16_bits(vals[1]);
                r[47] = token_wire_detail::float_to_bfloat16_bits(vals[2]);
                for (int m = 0; m < kMaxMelds; ++m) {
                    const int mk_col = 65 + m * 6;
                    const int ms_col = 66 + m * 6;
                    if (v72_detail::bf16_bits_to_float(r[mk_col]) > 0.0F) {
                        const int s_idx = clamp_int(
                            static_cast<int>(
                                std::rint(v72_detail::bf16_bits_to_float(r[ms_col]) * 3.0F)
                            ),
                            0,
                            3
                        );
                        if (s_idx < 3) {
                            r[ms_col] = kHalfBf;
                        }
                    }
                }
            }
        };

        auto perm_pub_event = [&](u32 w, const int pi[3]) -> u32 {
            const u32 kind = (w >> 2U) & 0xFU;
            u32 t37 = (w >> 6U) & 0x3FU;
            u32 mlo = (w >> 16U) & 0x3FU;
            if (kind >= 1U && kind <= 9U && t37 < 37U) {
                t37 = static_cast<u32>(p_t37(static_cast<int>(t37), pi));
            }
            if (kind >= 3U && kind <= 7U && mlo < 34U) {
                mlo = static_cast<u32>(p_face(static_cast<int>(mlo), pi));
            }
            return (w & ~((0x3FU << 6U) | (0x3FU << 16U))) | (t37 << 6U) | (mlo << 16U);
        };

        // Build 4 deterministic synthetic stress states + harvest 192 live states.
        std::vector<State> s3_states;
        auto make_syn_hand = [](State& st, int p, const std::vector<int>& tiles) {
            i8 h[kTileTypesWithRed] = {};
            for (int t : tiles) {
                ++h[t];
            }
            set_player_hand(st.players, p, h);
        };
        auto init_syn_claim = [&](State& st, int tgt, int lp, int dora_ind, int act) {
            reset_state(st);
            st.current_player = 0;
            st.round.dealer = 0;
            st.round.last_player = static_cast<i8>(lp);
            st.round.target = static_cast<i8>(tgt);
            st.round.dora_indicators[0] = static_cast<i8>(dora_ind);
            st.round.next_deck_ix = kDeadWallTiles + 40;
            st.players.river[lp][0] = river_pack_discard(tgt, false, false);
            st.players.discard_counts[lp] = 1;
            st.legal_action_mask[act] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            st.players.legal_action_mask[0][act] = 1U;
            st.players.legal_action_mask[0][kActionPass] = 1U;
            for (int ix = 0; ix < kPhysicalTiles; ++ix) {
                st.round.deck[ix] = static_cast<i8>(ix % 34);
            }
        };

        // (1) Tied Pon tenpai discards 1m(0) vs 1p(9) -> multi-hot col 123 & tok_ext[:, 15]
        State syn_pon_tie{};
        init_syn_claim(syn_pon_tie, 31, 1, 27, kActionPon);
        make_syn_hand(syn_pon_tie, 0, {31, 31, 27, 27, 27, 29, 29, 29, 24, 25, 26, 0, 9});
        s3_states.push_back(syn_pon_tie);

        // (2) Tied Chi-L tenpai discards 9p(17) vs 9s(26) -> multi-hot col 124 & tok_ext[:, 15]
        State syn_chi_tie{};
        init_syn_claim(syn_chi_tie, 0, 3, 27, kActionChiL);
        make_syn_hand(syn_chi_tie, 0, {1, 2, 31, 31, 31, 27, 27, 27, 29, 29, 29, 17, 26});
        s3_states.push_back(syn_chi_tie);

        // (3) Dora-in-one-suit Pon tie: 1m(0) is dora (ind 9m=8), 1p(9) non-dora -> MUST keep 1m
        State syn_dora_tie{};
        init_syn_claim(syn_dora_tie, 31, 1, 8, kActionPon);
        make_syn_hand(syn_dora_tie, 0, {31, 31, 27, 27, 27, 29, 29, 29, 24, 25, 26, 0, 9});
        s3_states.push_back(syn_dora_tie);

        // (4) Omote-dora vs red-5 1-shanten tie: 0m(34) aka vs 5p(13) dora (ind 4p=12) -> tie-avg c6/c7
        State syn_dora_aka_tie{};
        init_syn_claim(syn_dora_aka_tie, 31, 1, 12, kActionPon);
        make_syn_hand(syn_dora_aka_tie, 0, {31, 31, 27, 27, 27, 28, 28, 29, 29, 30, 30, 34, 13});
        s3_states.push_back(syn_dora_aka_tie);

        // (5) 3-way tied non-tenpai Pon discards 1m(0), 1p(9), 1s(18)
        State syn_pon_3tie{};
        init_syn_claim(syn_pon_3tie, 31, 1, 27, kActionPon);
        make_syn_hand(syn_pon_3tie, 0, {31, 31, 27, 27, 27, 29, 29, 29, 30, 30, 0, 9, 18});
        s3_states.push_back(syn_pon_3tie);

        // Harvest 192 live diverse states
        {
            constexpr int BS3 = 96;
            MahCuTpuPool s3pool(
                tables_dir,
                BS3,
                1,
                8,
                20263232ULL,
                0,
                16,
                true,
                1,
                true,
                false,
                kWireVersionV73
            );
            s3pool.reset_cohort(0, false, true);
            const auto& sbf = s3pool.buffers(0);
            std::vector<i32> acts(BS3, 0);
            for (int step = 0; step < 260 && s3_states.size() < 197U; ++step) {
                for (int g = 0; g < BS3 && s3_states.size() < 197U; ++g) {
                    const State& st = s3pool.state(0, g);
                    if (!st.terminated && step >= 10 &&
                        (st.round.target >= 0 || ((step * 11 + g) % 19) == 0)) {
                        s3_states.push_back(st);
                    }
                }
                for (int g = 0; g < BS3; ++g) {
                    const int lc = sbf.legal_counts.ptr[g];
                    const i32* cids = sbf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
                    i32 pick = (lc > 0) ? cids[(step * 5 + g * 7) % lc] : 0;
                    for (int i = 0; i < lc && i < 32; ++i) {
                        const i32 a = cids[i];
                        if ((a == kActionPon || a == kActionPonRed || is_chi_action(a) ||
                             is_fused_riichi_action(a)) &&
                            ((step + g + i) % 3) == 0) {
                            pick = a;
                            break;
                        }
                    }
                    acts[static_cast<std::size_t>(g)] = pick;
                }
                s3pool.step_and_encode(0, acts.data(), false, true, true, false, false);
            }
        }

        static constexpr int kS3Perms6[6][3] = {
            {0, 1, 2},
            {1, 0, 2},
            {0, 2, 1},
            {2, 1, 0},
            {1, 2, 0},
            {2, 0, 1},
        };
        const u16 bf1_s3 = token_wire_detail::float_to_bfloat16_bits(1.0F);
        int s3_pub_errs = 0;
        int s3_ext_errs = 0;
        int s3_cf_errs = 0;
        int s3_ev_errs = 0;
        int s3_priv_errs = 0;
        int ref_pub_errs = 0;
        int ref_ext_errs = 0;
        int ref_cf_errs = 0;
        int s3_checked = 0;

        auto enc_s3 = [&](const State& s,
                          std::vector<u16>& tok,
                          std::vector<u16>& ext,
                          std::vector<u16>& ext_nc,
                          std::vector<u16>& cf,
                          std::vector<i8>& dbk,
                          int& lc,
                          std::vector<u32>& ev_u32,
                          int& ev_len,
                          std::vector<u16>& priv,
                          ShantenOutV71& sh_out) {
            tok.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            ext_nc.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            cf.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            dbk.assign(32U * 16U, 0);
            ev_u32.assign(static_cast<std::size_t>(kMaxEventsV73), 0U);
            priv.assign(static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72), 0U);
            V72SharedForV73 sh_v73{};
            encode_actor_tokens_v72_fast(
                tables,
                s,
                rules,
                meta_fa,
                false,
                tok.data(),
                &sh_out,
                &sh_v73
            );
            PublicEventV72 ev96[kMaxEventsV73];
            ev_len = encode_public_events_v73(s, ev96);
            std::memcpy(ev_u32.data(), ev96, static_cast<std::size_t>(kMaxEventsV73) * sizeof(u32));
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh_out.riichi_tenpai_mask, nullptr, d_tmp);
            lc = std::min(std::max(raw_lc, 0), 32);
            if (lc > 0) {
                std::memcpy(dbk.data(), d_tmp, static_cast<std::size_t>(lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                tables,
                s,
                rules,
                meta_fa,
                sh_out,
                dbk.data(),
                lc,
                ev_len,
                false,
                ext.data(),
                cf.data(),
                &sh_v73
            );
            encode_v73_ext_and_cand_feat(
                tables,
                s,
                rules,
                meta_fa,
                sh_out,
                nullptr,
                0,
                ev_len,
                false,
                ext_nc.data(),
                nullptr,
                &sh_v73
            );
            encode_priv_extra_v72(tables, s, priv.data(), nullptr, nullptr, nullptr, &rules, true);
        };

        for (std::size_t si = 0; si < s3_states.size(); ++si) {
            const State& st = s3_states[si];
            std::vector<u16> tok0, ext0, ext0_nc, cf0, priv0;
            std::vector<i8> dbk0;
            std::vector<u32> ev0;
            int lc0 = 0;
            int evl0 = 0;
            ShantenOutV71 sh0{};
            enc_s3(st, tok0, ext0, ext0_nc, cf0, dbk0, lc0, ev0, evl0, priv0, sh0);

            // Synthetic tie/dora semantics assertions on states 0..4
            if (si == 0U) {
                if (tok0[0 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    tok0[9 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    ext0[0 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != ext0[9 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_pon_tie multi-hot check failed!\n");
                    return 1;
                }
            } else if (si == 1U) {
                if (tok0[17 * kTpuTokenWidthV72 + 124] != bf1_s3 ||
                    tok0[26 * kTpuTokenWidthV72 + 124] != bf1_s3 ||
                    ext0[17 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[17 * kTpuTokExtColsV73 + 15] != ext0[26 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_chi_tie multi-hot check failed!\n");
                    return 1;
                }
            } else if (si == 2U) {
                // Dora 1m(0) MUST be kept -> 1p(9) discarded exclusively -> col 15 set only on 9.
                if (ext0[9 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != 0U) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_dora_tie failed to keep dora 1m!\n");
                    return 1;
                }
            } else if (si == 3U) {
                // 0m(34 -> face 4) vs 5p(13) dora/aka tie -> BOTH marked in tok_ext[:, 15].
                if (ext0[4 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[4 * kTpuTokExtColsV73 + 15] != ext0[13 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_dora_aka_tie check failed!\n");
                    return 1;
                }
            } else if (si == 4U) {
                // 3-way tie on 1m(0), 1p(9), 1s(18).
                if (tok0[0 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    tok0[9 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    tok0[18 * kTpuTokenWidthV72 + 123] != bf1_s3 ||
                    ext0[0 * kTpuTokExtColsV73 + 15] == 0U ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != ext0[9 * kTpuTokExtColsV73 + 15] ||
                    ext0[0 * kTpuTokExtColsV73 + 15] != ext0[18 * kTpuTokExtColsV73 + 15]) {
                    std::fprintf(stderr, "FAIL: TEST 32 syn_pon_3tie check failed!\n");
                    return 1;
                }
            }

            // (A) TPU <-> Reference parity: tok_pub (cols 0..127) and tok_ext[0..33, 7..14] clamped!
            std::vector<u16> tok_ref(static_cast<std::size_t>(kTokenFloatsV72), 0U);
            encode_actor_tokens_v72(tables, st, rules, meta_fa, false, tok_ref.data());
            if (tok0 != tok_ref) {
                ++ref_pub_errs;
            }
            if (st.round.target < 0 && !st.round.kan_declared) {
                const int actor = static_cast<int>(st.current_player) & 3;
                const int actor_mc = static_cast<int>(st.players.meld_counts[actor]);
                const bool actor_conc = (st.players.is_hand_concealed[actor] != 0);
                const int rw = (static_cast<int>(st.round.round) / 4) & 3;
                const int sw = static_cast<int>(st.round.seat_wind[actor]) & 3;
                i8 h37[kTileTypesWithRed];
                std::memcpy(h37, st.players.hand_with_red[actor], kTileTypesWithRed);
                i8 om_dora[kTileTypes] = {};
                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                dora_indicators_for_state(st, ind, ura);
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                        ++om_dora[v72_detail::dora_next_face(to_tile_type(ind[d]))];
                    }
                }
                int live_cnt[kTileTypes];
                {
                    int seen34[kTileTypes] = {};
                    for (int f = 0; f < kTileTypes; ++f) {
                        seen34[f] += static_cast<int>(st.players.hand[actor][f]);
                    }
                    for (int d = 0; d < kMaxDoraIndicators; ++d) {
                        if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                            ++seen34[to_tile_type(ind[d])];
                        }
                    }
                    for (int p = 0; p < kPlayers; ++p) {
                        const int dc = std::min<int>(
                            static_cast<int>(st.players.discard_counts[p]),
                            kMaxRiverTiles
                        );
                        for (int s = 0; s < dc; ++s) {
                            const u16 e = st.players.river[p][s];
                            if (e != kEmptyRiver && !river_is_called_away(e)) {
                                const int t = river_tile(e);
                                if (t >= 0 && t < kTileTypesWithRed) {
                                    ++seen34[to_tile_type(t)];
                                }
                            }
                        }
                        v72_detail::v72_add_melds_face34(
                            st.players.melds[p],
                            static_cast<int>(st.players.meld_counts[p]),
                            seen34
                        );
                    }
                    for (int f = 0; f < kTileTypes; ++f) {
                        live_cnt[f] = std::max(0, 4 - seen34[f]);
                    }
                }
                const auto ms_ref = v73_detail::summarize_melds_v73(
                    st.players.melds[actor],
                    actor_mc,
                    rw,
                    sw,
                    om_dora,
                    rules.use_red_fives
                );
                const int hdora =
                    v73_detail::count_hand_omote_dora(h37, om_dora) + ms_ref.meld_omote_dora;
                const int haka =
                    v73_detail::count_hand_aka(h37, rules.use_red_fives) + ms_ref.meld_aka;
                auto d4_bf = [](int dist) -> u16 {
                    return token_wire_detail::float_to_bfloat16_bits(
                        v72_clamp_f32(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F)
                    );
                };
                for (int f = 0; f < kTileTypes; ++f) {
                    if (stage2b_detail::h37_face_cnt(h37, f) <= 0) {
                        continue;
                    }
                    const int rm_idx = (is_five_type(f) && h37[f] <= 0) ? to_red(f) : f;
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    YakuDist16V73 yd_ref = compute_yaku_dist16_v73(
                        h37,
                        st.players.melds[actor],
                        actor_mc,
                        actor_conc,
                        live_cnt,
                        rw,
                        sw
                    );
                    clamp_yaku_dist_to_shanten_v73(
                        yd_ref,
                        tables,
                        h37,
                        st.players.melds[actor],
                        actor_mc,
                        std::max(0, static_cast<int>(sh0.d_min[f]))
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                    const int d_hon = std::min(
                        static_cast<int>(yd_ref.honitsu),
                        static_cast<int>(yd_ref.chinitsu)
                    );
                    const int d_ss =
                        std::min(static_cast<int>(yd_ref.sanshoku), static_cast<int>(yd_ref.ittsu));
                    const int d_ch = std::min(
                        static_cast<int>(yd_ref.chanta),
                        std::min(
                            static_cast<int>(yd_ref.junchan),
                            static_cast<int>(yd_ref.honroutou)
                        )
                    );
                    const int d_pf =
                        std::min(static_cast<int>(yd_ref.pinfu), static_cast<int>(yd_ref.iipeikou));
                    const int est_h = std::max(0, hdora - static_cast<int>(om_dora[f])) +
                        std::max(0, haka - ((rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0)) +
                        best_likely_yaku_han_v73(yd_ref, actor_conc);
                    const u16 exp8[8] = {
                        d4_bf(static_cast<int>(yd_ref.tanyao)),
                        d4_bf(d_hon),
                        d4_bf(static_cast<int>(yd_ref.toitoi)),
                        d4_bf(d_ss),
                        d4_bf(d_ch),
                        actor_conc ? d4_bf(d_pf) : static_cast<u16>(0U),
                        token_wire_detail::float_to_bfloat16_bits(open_yaku_readiness_v73(yd_ref)),
                        token_wire_detail::float_to_bfloat16_bits(
                            v72_clamp_f32(static_cast<float>(est_h) * 0.125F, 0.0F, 1.5F)
                        ),
                    };
                    const u16* got_c =
                        ext0.data() + static_cast<std::size_t>(f * kTpuTokExtColsV73 + 7);
                    const u16* got_nc =
                        ext0_nc.data() + static_cast<std::size_t>(f * kTpuTokExtColsV73 + 7);
                    if (std::memcmp(got_c, exp8, sizeof(exp8)) != 0 ||
                        std::memcmp(got_nc, exp8, sizeof(exp8)) != 0) {
                        ++ref_ext_errs;
                    }
                }
            }

            // (B) Raw-state 6-perm S_3 equivariance (skipping Ryuuiisou-restricted states).
            if (!v72_s3_full_perm_allowed(st)) {
                continue;
            }
            ++s3_checked;
            std::vector<u16> tok0_san = tok0;
            sanitize_s3_tok_pub(tok0_san);

            for (int pi = 1; pi < 6; ++pi) {
                const State st_p = perm_state_full(st, kS3Perms6[pi]);
                std::vector<u16> tok_p, ext_p, ext_p_nc, cf_p, priv_p;
                std::vector<i8> dbk_p;
                std::vector<u32> ev_p;
                int lc_p = 0;
                int evl_p = 0;
                ShantenOutV71 sh_p{};
                enc_s3(st_p, tok_p, ext_p, ext_p_nc, cf_p, dbk_p, lc_p, ev_p, evl_p, priv_p, sh_p);
                sanitize_s3_tok_pub(tok_p);

                for (int r = 0; r < kTpuTokenCountV72; ++r) {
                    const int pr = (r < 27) ? p_face(r, kS3Perms6[pi]) : r;
                    if (std::memcmp(
                            tok0_san.data() + static_cast<std::size_t>(r * kTpuTokenWidthV72),
                            tok_p.data() + static_cast<std::size_t>(pr * kTpuTokenWidthV72),
                            static_cast<std::size_t>(kTpuTokenWidthV72) * sizeof(u16)
                        ) != 0) {
                        ++s3_pub_errs;
                    }
                    if (std::memcmp(
                            ext0.data() + static_cast<std::size_t>(r * kTpuTokExtColsV73),
                            ext_p.data() + static_cast<std::size_t>(pr * kTpuTokExtColsV73),
                            static_cast<std::size_t>(kTpuTokExtColsV73) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            ext0_nc.data() + static_cast<std::size_t>(r * kTpuTokExtColsV73),
                            ext_p_nc.data() + static_cast<std::size_t>(pr * kTpuTokExtColsV73),
                            static_cast<std::size_t>(kTpuTokExtColsV73) * sizeof(u16)
                        ) != 0) {
                        ++s3_ext_errs;
                    }
                    if (std::memcmp(
                            priv0.data() + static_cast<std::size_t>(r * kTpuPrivExtraColsV72),
                            priv_p.data() + static_cast<std::size_t>(pr * kTpuPrivExtraColsV72),
                            static_cast<std::size_t>(kTpuPrivExtraColsV72) * sizeof(u16)
                        ) != 0) {
                        ++s3_priv_errs;
                    }
                }
                if (evl0 != evl_p) {
                    ++s3_ev_errs;
                } else {
                    for (int ei = 0; ei < evl0; ++ei) {
                        if (perm_pub_event(ev0[static_cast<std::size_t>(ei)], kS3Perms6[pi]) !=
                            ev_p[static_cast<std::size_t>(ei)]) {
                            ++s3_ev_errs;
                        }
                    }
                }
                if (lc0 != lc_p) {
                    ++s3_cf_errs;
                } else {
                    for (int k0 = 0; k0 < lc0; ++k0) {
                        const int aid0 = static_cast<int>(dbk0[static_cast<std::size_t>(k0 * 16)]);
                        const int want_aid = p_act(aid0, kS3Perms6[pi]);
                        int kp = -1;
                        for (int j = 0; j < lc_p; ++j) {
                            if (static_cast<int>(dbk_p[static_cast<std::size_t>(j * 16)]) ==
                                want_aid) {
                                kp = j;
                                break;
                            }
                        }
                        if (kp < 0 ||
                            std::memcmp(
                                cf0.data() + static_cast<std::size_t>(k0 * kTpuCandFeatColsV73),
                                cf_p.data() + static_cast<std::size_t>(kp * kTpuCandFeatColsV73),
                                static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
                            ) != 0) {
                            ++s3_cf_errs;
                        }
                    }
                }
            }
        }

        // Also check TPU cand_feat vs reference compute_v73_cand_feat_for_action on synthetic ties.
        for (std::size_t si = 0; si < 5U; ++si) {
            const State& st = s3_states[si];
            std::vector<u16> tok0, ext0, ext0_nc, cf0, priv0;
            std::vector<i8> dbk0;
            std::vector<u32> ev0;
            int lc0 = 0;
            int evl0 = 0;
            ShantenOutV71 sh0{};
            enc_s3(st, tok0, ext0, ext0_nc, cf0, dbk0, lc0, ev0, evl0, priv0, sh0);
            const int actor = static_cast<int>(st.current_player) & 3;
            const int actor_mc = static_cast<int>(st.players.meld_counts[actor]);
            const int rw = (static_cast<int>(st.round.round) / 4) & 3;
            const int sw = static_cast<int>(st.round.seat_wind[actor]) & 3;
            i8 h37[kTileTypesWithRed];
            std::memcpy(h37, st.players.hand_with_red[actor], kTileTypesWithRed);
            u16 m_scr[kMaxMelds];
            for (int m = 0; m < kMaxMelds; ++m) {
                m_scr[m] = (m < actor_mc) ? st.players.melds[actor][m] : kEmptyMeld;
            }
            i8 om_dora[kTileTypes] = {};
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            dora_indicators_for_state(st, ind, ura);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                    ++om_dora[v72_detail::dora_next_face(to_tile_type(ind[d]))];
                }
            }
            int live_cnt[kTileTypes];
            int seen34[kTileTypes] = {};
            for (int f = 0; f < kTileTypes; ++f) {
                seen34[f] += static_cast<int>(st.players.hand[actor][f]);
            }
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                if (ind[d] >= 0 && ind[d] < kTileTypesWithRed) {
                    ++seen34[to_tile_type(ind[d])];
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                const int dc =
                    std::min<int>(static_cast<int>(st.players.discard_counts[p]), kMaxRiverTiles);
                for (int s = 0; s < dc; ++s) {
                    const u16 e = st.players.river[p][s];
                    if (e != kEmptyRiver && !river_is_called_away(e)) {
                        const int t = river_tile(e);
                        if (t >= 0 && t < kTileTypesWithRed) {
                            ++seen34[to_tile_type(t)];
                        }
                    }
                }
            }
            int unseen_tot = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                live_cnt[f] = std::max(0, 4 - seen34[f]);
                unseen_tot += live_cnt[f];
            }
            const int wall_rem = clamp_int(
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1,
                0,
                70
            );
            CandFeatV73Ctx cf_ctx{};
            for (int p = 0; p < kPlayers; ++p) {
                cf_ctx.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                cf_ctx.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
            }
            cf_ctx.sctx.actor = actor;
            cf_ctx.sctx.dealer = static_cast<int>(st.round.dealer) & 3;
            cf_ctx.sctx.round_num = static_cast<int>(st.round.round);
            cf_ctx.sctx.honba = static_cast<int>(st.round.honba);
            cf_ctx.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
            cf_ctx.sctx.live_wall = wall_rem;
            cf_ctx.sctx.unseen_total = std::max(1, unseen_tot);
            cf_ctx.sctx.cert_rules = agari_cert_rules_from_rule_config(
                rules,
                static_cast<int>(st.round.round_limit),
                kTargetScore * 100
            );
            cf_ctx.round_wind = rw;
            cf_ctx.seat_wind = sw;
            cf_ctx.actor_mc = actor_mc;
            cf_ctx.actor_concealed = (st.players.is_hand_concealed[actor] != 0);
            cf_ctx.actor_riichi = (st.players.riichi[actor] != 0);
            cf_ctx.use_red_fives = rules.use_red_fives;
            cf_ctx.single_double_yakuman = rules.enable_single_double_yakuman;
            cf_ctx.base_sh = static_cast<int>(sh0.full_sh);
            cf_ctx.base_uk = static_cast<int>(sh0.max_best_ukeire);
            cf_ctx.target = static_cast<int>(st.round.target);
            cf_ctx.last_player = static_cast<int>(st.round.last_player);
            cf_ctx.last_draw = static_cast<int>(st.round.last_draw);
            cf_ctx.hero_draws_left = std::max(1, (wall_rem + 3) / 4);
            RyukyokuV72In ry_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ry_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
                ry_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
            }
            ry_in.actor = actor;
            ry_in.dealer = cf_ctx.sctx.dealer;
            ry_in.round_num = cf_ctx.sctx.round_num;
            ry_in.cert_rules = cf_ctx.sctx.cert_rules;
            cf_ctx.ryukyoku = compute_v72_ryukyoku_swing(ry_in);
            const float zero_danger[kTileTypes] = {};
            for (int k = 0; k < lc0; ++k) {
                const i8* row = dbk0.data() + static_cast<std::size_t>(k * 16);
                const CandFeatV73Out r_cfo = compute_v73_cand_feat_for_action(
                    tables,
                    cf_ctx,
                    static_cast<int>(row[0]),
                    static_cast<int>(row[1]),
                    static_cast<int>(row[3]),
                    static_cast<int>(row[4]),
                    h37,
                    st.players.melds[actor],
                    m_scr,
                    live_cnt,
                    om_dora,
                    zero_danger,
                    sh0,
                    nullptr,
                    nullptr,
                    nullptr
                );
                const float r_cols[16] = {
                    r_cfo.c0_shanten,
                    r_cfo.c1_d_sh,
                    r_cfo.c2_ukeire,
                    r_cfo.c3_d_uk,
                    r_cfo.c4_yaku_ready_all,
                    r_cfo.c5_han_min,
                    r_cfo.c6_dora,
                    r_cfo.c7_aka,
                    r_cfo.c8_exp_win_pts,
                    r_cfo.c9_waits,
                    r_cfo.c10_furiten,
                    r_cfo.c11_best_disc_safety,
                    r_cfo.c12_menzen_kept,
                    r_cfo.c13_reversal_tier,
                    r_cfo.c14_red5_call,
                    r_cfo.c15_signed_dama_vs_rii_ev,
                };
                for (int c = 0; c < 16; ++c) {
                    const u16 exp_b = token_wire_detail::float_to_bfloat16_bits(r_cols[c]);
                    if (cf0[static_cast<std::size_t>(k * 16 + c)] != exp_b) {
                        ++ref_cf_errs;
                    }
                }
            }
        }

        std::printf(
            "[TEST 32] Gate(c) S_3 6-Perm & TPU<->Ref Parity OK: checked=%d pub=%d ext=%d "
            "cf=%d ev=%d priv=%d ref_pub=%d ref_ext=%d ref_cf=%d\n",
            s3_checked,
            s3_pub_errs,
            s3_ext_errs,
            s3_cf_errs,
            s3_ev_errs,
            s3_priv_errs,
            ref_pub_errs,
            ref_ext_errs,
            ref_cf_errs
        );
        if (s3_checked < 128 || s3_pub_errs != 0 || s3_ext_errs != 0 || s3_cf_errs != 0 ||
            s3_ev_errs != 0 || s3_priv_errs != 0 || ref_pub_errs != 0 || ref_ext_errs != 0 ||
            ref_cf_errs != 0) {
            std::fprintf(stderr, "FAIL: TEST 32 Gate(c) S_3 equivariance / ref parity failed!\n");
            return 1;
        }
    }

    // 33. ADR-V8-SEPARATE-PERF-KERNELS Phase-2A: encode_belief=false skips b1/b2 target scanning
    // while keeping tok_pub, tok_ext, cand_feat, priv_extra, events, event_lens, cand_desc,
    // legal_counts, rewards, dones, and AIVAT 0-byte bit-exact across wire_version 6 and 7.
    {
        constexpr int B33 = 64;
        constexpr int kSteps33 = 40;
        int total_mm33 = 0;
        int total_b_nonzero33 = 0;
        int total_a_b1_nonzero33 = 0;
        const std::vector<u8> zero_b1_all(static_cast<std::size_t>(B33) * 4U * 37U, 0U);
        const std::vector<u64> zero_b2_all(static_cast<std::size_t>(B33) * 3U, 0ULL);

        for (const int wv : {kWireVersionV72, kWireVersionV73}) {
            const u64 seed33 = 20261226ULL + static_cast<u64>(wv) * 97ULL;
            const bool fact_a33 = (wv >= kWireVersionV73);
            MahCuTpuPool pool_a(tables_dir, B33, 1, 4, seed33, 0, 16, fact_a33, 1, true, true, wv);
            MahCuTpuPool pool_b(tables_dir, B33, 1, 4, seed33, 0, 16, fact_a33, 1, true, true, wv);
            pool_a.reset_cohort(0, true, false, true);
            pool_b.reset_cohort(0, true, false, false);
            pool_b.init_raw_k_staging(4, 1);

            std::mt19937_64 rng33(0xB1B20000ULL ^ static_cast<u64>(wv));
            std::vector<i32> acts33(static_cast<std::size_t>(B33), 0);
            const std::size_t bu33 = static_cast<std::size_t>(B33);
            const std::size_t evu33 = static_cast<std::size_t>(pool_a.max_events());
            const std::size_t aivat_bytes33 =
                bu33 * 4U * static_cast<std::size_t>(kAivatChannels) * sizeof(float);

            auto check_parity = [&](int stp) {
                const auto& ba = pool_a.buffers(0);
                const auto& bb = pool_b.buffers(0);
                if (std::memcmp(
                        ba.tok_pub.ptr,
                        bb.tok_pub.ptr,
                        bu33 * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0) {
                    ++total_mm33;
                }
                if (wv >= kWireVersionV73) {
                    if (std::memcmp(
                            ba.tok_ext.ptr,
                            bb.tok_ext.ptr,
                            bu33 * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            ba.cand_feat.ptr,
                            bb.cand_feat.ptr,
                            bu33 * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        ) != 0) {
                        ++total_mm33;
                    }
                }
                if (std::memcmp(
                        ba.priv_extra.ptr,
                        bb.priv_extra.ptr,
                        bu33 * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    ) != 0 ||
                    std::memcmp(ba.events_u32.ptr, bb.events_u32.ptr, bu33 * evu33 * sizeof(u32)) !=
                        0 ||
                    std::memcmp(ba.event_lens.ptr, bb.event_lens.ptr, bu33 * sizeof(i32)) != 0 ||
                    std::memcmp(ba.desc_bk.ptr, bb.desc_bk.ptr, bu33 * 32U * 16U) != 0 ||
                    std::memcmp(
                        ba.cand_action_id_bk.ptr,
                        bb.cand_action_id_bk.ptr,
                        bu33 * 32U * sizeof(i32)
                    ) != 0 ||
                    ba.actual_tc != bb.actual_tc ||
                    (ba.actual_tc > 0 &&
                     std::memcmp(
                         ba.desc_compact.ptr,
                         bb.desc_compact.ptr,
                         static_cast<std::size_t>(ba.actual_tc) * 16U
                     ) != 0) ||
                    std::memcmp(ba.legal_counts.ptr, bb.legal_counts.ptr, bu33 * sizeof(i32)) !=
                        0 ||
                    std::memcmp(ba.rewards4.ptr, bb.rewards4.ptr, bu33 * 4U * sizeof(float)) != 0 ||
                    std::memcmp(ba.ds4_pts.ptr, bb.ds4_pts.ptr, bu33 * 4U * sizeof(float)) != 0 ||
                    std::memcmp(ba.scores4.ptr, bb.scores4.ptr, bu33 * 4U * sizeof(i32)) != 0 ||
                    std::memcmp(ba.term_rank4.ptr, bb.term_rank4.ptr, bu33 * 4U * sizeof(i8)) !=
                        0 ||
                    std::memcmp(ba.term_done.ptr, bb.term_done.ptr, bu33) != 0 ||
                    std::memcmp(ba.kyoku_done.ptr, bb.kyoku_done.ptr, bu33) != 0 ||
                    std::memcmp(ba.is_terminated.ptr, bb.is_terminated.ptr, bu33) != 0 ||
                    std::memcmp(ba.aivat_step_delta.ptr, bb.aivat_step_delta.ptr, aivat_bytes33) !=
                        0 ||
                    std::memcmp(ba.aivat_kyoku_ch20.ptr, bb.aivat_kyoku_ch20.ptr, aivat_bytes33) !=
                        0) {
                    ++total_mm33;
                }
                if (std::memcmp(bb.b1_cd1_u8.ptr, zero_b1_all.data(), bu33 * 4U * 37U) != 0 ||
                    std::memcmp(bb.b2_wait_u64.ptr, zero_b2_all.data(), bu33 * 3U * sizeof(u64)) !=
                        0 ||
                    std::memcmp(
                        bb.b2_danger_u64.ptr,
                        zero_b2_all.data(),
                        bu33 * 3U * sizeof(u64)
                    ) != 0) {
                    ++total_b_nonzero33;
                }
                if (std::memcmp(ba.b1_cd1_u8.ptr, zero_b1_all.data(), bu33 * 4U * 37U) != 0) {
                    ++total_a_b1_nonzero33;
                }
                if (stp < 4) {
                    pool_b.stage_raw_tick(0, 0, stp, 4);
                }
            };

            check_parity(0);
            for (int stp = 0; stp < kSteps33; ++stp) {
                const auto& ba = pool_a.buffers(0);
                for (int g = 0; g < B33; ++g) {
                    const int lc = std::min(ba.legal_counts.ptr[g], 32);
                    const int pick =
                        (lc > 0) ? static_cast<int>(rng33() % static_cast<u64>(lc)) : 0;
                    acts33[static_cast<std::size_t>(g)] =
                        (lc > 0) ? ba.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                }
                pool_a.step_and_encode(0, acts33.data(), true, true, false, false, true, true);
                pool_b.step_and_encode(0, acts33.data(), true, true, false, false, true, false);
                check_parity(stp + 1);
            }

            // Also verify encode_priv_only(..., encode_belief=false) matches priv_extra bit-exact
            // while leaving b1/b2 untouched.
            const std::size_t priv_bytes33 = bu33 *
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16);
            std::memset(pool_a.buffers(0).priv_extra.ptr, 0xFF, priv_bytes33);
            std::memset(pool_b.buffers(0).priv_extra.ptr, 0xFF, priv_bytes33);
            pool_a.encode_priv_only(0, true);
            pool_b.encode_priv_only(0, false);
            if (std::memcmp(
                    pool_a.buffers(0).priv_extra.ptr,
                    pool_b.buffers(0).priv_extra.ptr,
                    priv_bytes33
                ) != 0) {
                ++total_mm33;
            }
            if (std::memcmp(pool_b.buffers(0).b1_cd1_u8.ptr, zero_b1_all.data(), bu33 * 4U * 37U) !=
                    0 ||
                std::memcmp(
                    pool_b.buffers(0).b2_wait_u64.ptr,
                    zero_b2_all.data(),
                    bu33 * 3U * sizeof(u64)
                ) != 0 ||
                std::memcmp(
                    pool_b.buffers(0).b2_danger_u64.ptr,
                    zero_b2_all.data(),
                    bu33 * 3U * sizeof(u64)
                ) != 0) {
                ++total_b_nonzero33;
            }
        }

        std::printf(
            "[TEST 33] encode_belief=false bit-exact parity (v6+v7, B=%d, %d steps): "
            "mismatches=%d b_belief_nonzero=%d a_b1_nonzero_checks=%d\n",
            B33,
            kSteps33,
            total_mm33,
            total_b_nonzero33,
            total_a_b1_nonzero33
        );
        if (total_mm33 != 0 || total_b_nonzero33 != 0 ||
            total_a_b1_nonzero33 < 2 * (kSteps33 + 1)) {
            std::fprintf(stderr, "FAIL: TEST 33 encode_belief=false parity check failed!\n");
            return 1;
        }
    }

    // 34. Deep Report #5 Breakthroughs A+B+C (wire_version=8 / v6_ext16):
    //   (a) v6 & v7 0-byte bit-exact parity + ron_rank_gain_per_opp bit-exactness,
    //   (b) v8 == v6 on tok_pub & events (max_events=72, cand_feat=0) + non-zero tok_ext [39,16],
    //   (c) Breakthrough A: 4th-place 20,000 vs 3rd-place 27,000 3,900-pt Ron X_{d,third} > X_{d,first},
    //   (d) Breakthrough B: equal-efficiency Chi-L vs Chi-R tie split via S_a, R_a & cols 13..15,
    //   (e) Breakthrough C: singleton vs pair safe-exit reversibility D_J(d) & retained genbutsu,
    //   (f) Gate(a) public-view & hidden-state zero-leak + Gate(c) S_3 6-perm equivariance on v8.
    {
        static_assert(kTpuWireVersionV8 == 8 && kTpuMaxEventsV8 == 72 && kTpuV8ExtWidth == 16);
        TableSet ts34;
        std::string err34;
        if (!load_tables(tables_dir, ts34, err34)) {
            std::fprintf(stderr, "FAIL: TEST 34 load_tables failed: %s\n", err34.c_str());
            return 1;
        }
        const Tables& tbl34 = ts34.view;
        const RuleConfig rules34 = RuleConfig::tenhou_houou();
        V72EncodeMeta meta34{};
        meta34.privq_factorization_a = true;

        // (a) Verify ron_rank_gain_per_opp bit-exactness vs ron_avg_rank_gain + v6/v7 parity.
        {
            const std::uint8_t iw_arr[4] = {0U, 1U, 2U, 3U};
            const std::uint32_t iw_p = agari_pack_init_wind(iw_arr);
            const std::int32_t sc_cases[4][4] = {
                {20000, 27000, 29000, 34000},
                {25000, 25000, 25000, 25000},
                {12000, 19800, 31000, 37200},
                {38000, 32000, 21000, 9000},
            };
            for (int ci = 0; ci < 4; ++ci) {
                for (int hero = 0; hero < 4; ++hero) {
                    const int pre_rk = agari_compute_rank(
                        sc_cases[ci][0],
                        sc_cases[ci][1],
                        sc_cases[ci][2],
                        sc_cases[ci][3],
                        iw_p,
                        hero
                    );
                    for (const int bp : {240, 480, 960, 2000}) {
                        float rel3[3] = {};
                        const float avg_new = stage2b_detail::ron_rank_gain_per_opp(
                            sc_cases[ci][0],
                            sc_cases[ci][1],
                            sc_cases[ci][2],
                            sc_cases[ci][3],
                            iw_p,
                            hero,
                            hero == 0,
                            pre_rk,
                            bp,
                            300,
                            1000,
                            rel3
                        );
                        const float avg_old = stage2b_detail::ron_avg_rank_gain(
                            sc_cases[ci][0],
                            sc_cases[ci][1],
                            sc_cases[ci][2],
                            sc_cases[ci][3],
                            iw_p,
                            hero,
                            hero == 0,
                            pre_rk,
                            bp,
                            300,
                            1000
                        );
                        if (std::memcmp(&avg_new, &avg_old, sizeof(float)) != 0) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 34a ron_rank_gain_per_opp avg mismatch!\n"
                            );
                            return 1;
                        }
                    }
                }
            }
            if (!expect_throws<std::invalid_argument>(
                    [&]() {
                        (void)validate_wire_version(5);
                    },
                    "validate_wire_version(5)"
                ) ||
                !expect_throws<std::invalid_argument>(
                    [&]() {
                        (void)validate_wire_version(9);
                    },
                    "validate_wire_version(9)"
                )) {
                return 1;
            }
            if (validate_wire_version(kTpuWireVersionV8) != 8 ||
                max_events_for_wire(kWireVersionV72) != 72 ||
                max_events_for_wire(kWireVersionV73) != 96 ||
                max_events_for_wire(kTpuWireVersionV8) != 72) {
                std::fprintf(stderr, "FAIL: TEST 34a wire version/max_events contract failed!\n");
                return 1;
            }
        }

        // (a)+(b) Multi-step pool parity across v6, v7, and v8 (v6_ext16).
        constexpr int B34 = 64;
        constexpr int kSteps34 = 40;
        const u64 seed34 = 20264040ULL;
        MahCuTpuPool
            p6(tables_dir, B34, 1, 4, seed34, 0, 16, true, 1, true, false, kWireVersionV72);
        MahCuTpuPool
            p7(tables_dir, B34, 1, 4, seed34, 0, 16, true, 1, true, false, kWireVersionV73);
        MahCuTpuPool
            p8(tables_dir, B34, 1, 4, seed34, 0, 16, true, 1, true, false, kTpuWireVersionV8);
        if (p6.wire_version() != 6 || p6.max_events() != 72 ||
            p6.buffers(0).tok_ext.ptr != nullptr || p6.buffers(0).cand_feat.ptr != nullptr ||
            p7.wire_version() != 7 || p7.max_events() != 96 ||
            p7.buffers(0).tok_ext.ptr == nullptr || p7.buffers(0).cand_feat.ptr == nullptr ||
            p8.wire_version() != 8 || p8.max_events() != 72 ||
            p8.buffers(0).tok_ext.ptr == nullptr || p8.buffers(0).cand_feat.ptr != nullptr) {
            std::fprintf(stderr, "FAIL: TEST 34b pool wire_version/slab allocation mismatch!\n");
            return 1;
        }
        {
            const FlatPartLayout lp8 = compute_flat_part_layout(48, 16, kTpuWireVersionV8);
            const FlatPart4Layout lp48 =
                compute_flat_part4_layout(16, 16, 16, 16, kTpuWireVersionV8);
            const FlatRawKLayout lrk8 = compute_flat_raw_k_layout(4, B34, kTpuWireVersionV8);
            if (lp8.max_events != 72 || lp8.maj_tok_ext_u16.end <= lp8.maj_tok_ext_u16.start ||
                lp8.min_tok_ext_u16.end <= lp8.min_tok_ext_u16.start ||
                lp8.maj_cand_feat_u16.end != lp8.maj_cand_feat_u16.start ||
                lp8.min_cand_feat_u16.end != lp8.min_cand_feat_u16.start || lp48.max_events != 72 ||
                lp48.tok_ext_u16[0].end <= lp48.tok_ext_u16[0].start ||
                lp48.cand_feat_u16[0].end != lp48.cand_feat_u16[0].start || lrk8.max_events != 72 ||
                lrk8.tok_ext_u16.end <= lrk8.tok_ext_u16.start ||
                lrk8.tok_ext_u16.end > lrk8.events_u32.start ||
                lrk8.cand_feat_u16.end != lrk8.cand_feat_u16.start) {
                std::fprintf(stderr, "FAIL: TEST 34b flat layout contract for v8 failed!\n");
                return 1;
            }
        }

        p6.reset_cohort(0, true);
        p7.reset_cohort(0, true);
        p8.reset_cohort(0, true);
        p8.init_raw_k_staging(4, 1);

        int v6_v8_mm = 0;
        int v6_v7_pub_mm = 0;
        int v7_ext_ref_mm = 0;
        int v8_ext_nonzero = 0;
        int v8_tail_row_nz = 0;
        std::mt19937_64 rng34(0x80804040ULL);
        std::vector<i32> acts34(static_cast<std::size_t>(B34), 0);
        std::vector<State> live_v8_states;
        live_v8_states.reserve(200U);
        const std::size_t bu34 = static_cast<std::size_t>(B34);

        for (int stp = 0; stp <= kSteps34; ++stp) {
            const auto& b6 = p6.buffers(0);
            const auto& b7 = p7.buffers(0);
            const auto& b8 = p8.buffers(0);
            if (std::memcmp(
                    b6.tok_pub.ptr,
                    b8.tok_pub.ptr,
                    bu34 * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    b6.events_u32.ptr,
                    b8.events_u32.ptr,
                    bu34 * static_cast<std::size_t>(kMaxEventsV72) * sizeof(u32)
                ) != 0 ||
                std::memcmp(b6.event_lens.ptr, b8.event_lens.ptr, bu34 * sizeof(i32)) != 0 ||
                std::memcmp(b6.desc_bk.ptr, b8.desc_bk.ptr, bu34 * 32U * 16U) != 0 ||
                std::memcmp(b6.legal_counts.ptr, b8.legal_counts.ptr, bu34 * sizeof(i32)) != 0 ||
                std::memcmp(
                    b6.priv_extra.ptr,
                    b8.priv_extra.ptr,
                    bu34 * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                        sizeof(u16)
                ) != 0) {
                ++v6_v8_mm;
            }
            if (std::memcmp(
                    b6.tok_pub.ptr,
                    b7.tok_pub.ptr,
                    bu34 * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0 ||
                std::memcmp(b6.desc_bk.ptr, b7.desc_bk.ptr, bu34 * 32U * 16U) != 0) {
                ++v6_v7_pub_mm;
            }
            if (stp == 10 || stp == 25) {
                std::vector<u16> ref_pub34(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                std::vector<u16> ref_ext34(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
                std::vector<u16> ref_cf34(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
                for (int g = 0; g < 8; ++g) {
                    const State& stg = p7.state(0, g);
                    ShantenOutV71 shg{};
                    V72SharedForV73 shv73{};
                    encode_actor_tokens_v72_fast(
                        tbl34,
                        stg,
                        rules34,
                        meta34,
                        false,
                        ref_pub34.data(),
                        &shg,
                        &shv73
                    );
                    encode_v73_ext_and_cand_feat(
                        tbl34,
                        stg,
                        rules34,
                        meta34,
                        shg,
                        b7.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U,
                        std::min(std::max(b7.legal_counts.ptr[g], 0), 32),
                        b7.event_lens.ptr[g],
                        false,
                        ref_ext34.data(),
                        ref_cf34.data(),
                        &shv73
                    );
                    if (std::memcmp(
                            ref_ext34.data(),
                            b7.tok_ext.ptr +
                                static_cast<std::size_t>(g) *
                                    static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            ref_cf34.data(),
                            b7.cand_feat.ptr +
                                static_cast<std::size_t>(g) *
                                    static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        ) != 0) {
                        ++v7_ext_ref_mm;
                    }
                }
            }
            for (int g = 0; g < B34; ++g) {
                const u16* ext_g = b8.tok_ext.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokExtFloatsV8);
                for (int r = 0; r < 35; ++r) {
                    for (int c = 0; c < kTpuV8ExtWidth; ++c) {
                        if (ext_g[r * kTpuV8ExtWidth + c] != 0U) {
                            ++v8_ext_nonzero;
                        }
                    }
                }
                for (int r = 35; r < kTpuTokenCountV72; ++r) {
                    for (int c = 0; c < kTpuV8ExtWidth; ++c) {
                        if (ext_g[r * kTpuV8ExtWidth + c] != 0U) {
                            ++v8_tail_row_nz;
                        }
                    }
                }
                if (stp >= 8 && live_v8_states.size() < 160U && !p8.state(0, g).terminated &&
                    (p8.state(0, g).round.target >= 0 || ((stp * 13 + g) % 17) == 0)) {
                    live_v8_states.push_back(p8.state(0, g));
                }
            }
            if (stp < 4) {
                p8.stage_raw_tick(0, 0, stp, 4);
            }
            if (stp == 12) {
                std::vector<u8> um(bu34, 0U);
                std::vector<u8> bid(bu34, 0U);
                for (int g = 0; g < B34; ++g) {
                    um[static_cast<std::size_t>(g)] = ((g & 3) == 0) ? 1U : 0U;
                    bid[static_cast<std::size_t>(g)] = static_cast<u8>(g & 3);
                }
                const bool fits_p8 = p8.pack_partitioned_step(0, um.data(), 48, 16);
                const FlatPartBuffer& fb8 = p8.pack_rollout_step_flat_u32(0, um.data(), 48, 16);
                const FlatPart4Buffer& fb48 =
                    p8.pack_rollout_step_flat_3opp_u32(0, bid.data(), 16, 16, 16, 16);
                auto ib8 = p8.materialize_imag_deals(0, 2, 3434ULL, true, false, false);
                if (!fits_p8 || fb8.last_overflow || fb48.last_overflow ||
                    ib8->wire_version != kTpuWireVersionV8 || ib8->max_events != 72 ||
                    ib8->tok_ext_u16.ptr == nullptr) {
                    std::fprintf(stderr, "FAIL: TEST 34b v8 pack/flat/imag path failed!\n");
                    return 1;
                }
            }
            if (stp == kSteps34) {
                break;
            }
            for (int g = 0; g < B34; ++g) {
                const int lc = std::min(b6.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng34() % static_cast<u64>(lc)) : 0;
                acts34[static_cast<std::size_t>(g)] =
                    (lc > 0) ? b6.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            p6.step_and_encode(0, acts34.data(), true, true, false, false, true);
            p7.step_and_encode(0, acts34.data(), true, true, false, false, true);
            p8.step_and_encode(0, acts34.data(), true, true, false, false, true);
        }

        if (v6_v8_mm != 0 || v6_v7_pub_mm != 0 || v7_ext_ref_mm != 0 || v8_ext_nonzero <= 0 ||
            v8_tail_row_nz != 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34b parity check failed: v6_v8_mm=%d v6_v7_pub_mm=%d "
                "v7_ext_ref_mm=%d v8_ext_nz=%d tail_nz=%d\n",
                v6_v8_mm,
                v6_v7_pub_mm,
                v7_ext_ref_mm,
                v8_ext_nonzero,
                v8_tail_row_nz
            );
            return 1;
        }

        // (c) Breakthrough A unit check: 4th-place 20,000 vs 3rd-place 27,000 3,900-pt Ron
        // proves X_{d, third} > X_{d, first} (escaping 4th vs staying 4th).
        State st_a{};
        reset_state(st_a);
        st_a.current_player = 0;
        st_a.round.dealer = 1;
        st_a.round.round = 7;
        st_a.round.round_limit = 8;
        st_a.round.honba = 0;
        st_a.round.kyotaku = 0;
        for (int p = 0; p < kPlayers; ++p) {
            st_a.round.init_wind[p] = static_cast<i8>(p);
            st_a.players.is_hand_concealed[p] = 1;
        }
        calc_wind(1, st_a.round.seat_wind);
        st_a.round.score[0] = 200;  // Hero: 20,000 (4th)
        st_a.round.score[1] = 270;  // Shimo (o=0): 27,000 (3rd)
        st_a.round.score[2] = 290;  // Toimen (o=1): 29,000 (2nd)
        st_a.round.score[3] = 340;  // Kami (o=2): 34,000 (1st)
        st_a.round.next_deck_ix = kDeadWallTiles + 32;
        st_a.round.last_deck_ix = kDeadWallTiles;
        st_a.round.target = -1;
        st_a.round.last_draw = 26;
        st_a.round.dora_indicators[0] = 0;  // 1m -> 2m (1) is dora
        // 234m 567p 678p 34s 66s + 9s -> discard 9s(26): waits 2s(19)/5s(22) are both strictly
        // Pinfu+Tanyao+1dora = 3 han 30 fu = 3900 (no Sanshoku on 2s).
        const std::vector<int> hand_a = {1, 2, 3, 13, 14, 15, 14, 15, 16, 20, 21, 23, 23, 26};
        t34_set_hand_tiles(st_a, 0, hand_a);
        for (const int t : hand_a) {
            st_a.legal_action_mask[t] = 1U;
            st_a.players.legal_action_mask[0][t] = 1U;
        }
        for (int ix = 0; ix < kPhysicalTiles; ++ix) {
            st_a.round.deck[ix] = static_cast<i8>(ix % 34);
        }
        std::vector<u16> tok_a(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_a(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_a, rules34, meta34, false, tok_a.data(), ext_a.data());
        const float x_third = v72_detail::bf16_bits_to_float(ext_a[26 * kTpuV8ExtWidth + 0]);
        const float x_second = v72_detail::bf16_bits_to_float(ext_a[26 * kTpuV8ExtWidth + 1]);
        const float x_first = v72_detail::bf16_bits_to_float(ext_a[26 * kTpuV8ExtWidth + 2]);
        if (!(x_third > 0.30F && x_second == 0.0F && x_first == 0.0F && x_third > x_first)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34c Breakthrough A payer-conditioned check failed: "
                "x_third=%.4f x_second=%.4f x_first=%.4f\n",
                static_cast<double>(x_third),
                static_cast<double>(x_second),
                static_cast<double>(x_first)
            );
            return 1;
        }
        // Also check Riichi-only tenpai (no Dama yaku) gets non-zero eff_ron_rank_gain_rel via
        // Riichi fallback while dama_ron_rank_gain_rel stays 0.
        {
            State st_ar = st_a;
            // 123m 234p 678p 34s 99s + 9p -> discard 9p(17): kanchan/ryanmen? 123m 234p 678p
            // 13s 99s (no pinfu, no tanyao, no yakuhai) waiting on 2s(19) with 2 dora (2m=1?
            // Use 2p=10 dora ind 1p=9 -> 2p is dora, plus 6p? 2 han Riichi+dora=2000? Use
            // 2 dora on 2p+2p or 3 han Riichi+2dora=3900: ind 1p(9) & 1p(9) -> 2 dora on 2p).
            st_ar.round.dora_indicators[0] = 9;
            st_ar.round.dora_indicators[1] = 9;
            st_ar.round.n_kan_doras = 1;
            const std::vector<int> hand_ar = {0, 1, 2, 10, 11, 12, 14, 15, 16, 18, 20, 26, 26, 17};
            t34_set_hand_tiles(st_ar, 0, hand_ar);
            std::memset(st_ar.legal_action_mask, 0, sizeof(st_ar.legal_action_mask));
            std::memset(st_ar.players.legal_action_mask[0], 0, kMaxActions);
            for (const int t : hand_ar) {
                st_ar.legal_action_mask[t] = 1U;
                st_ar.players.legal_action_mask[0][t] = 1U;
            }
            std::vector<u16> tok_ar(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            std::vector<u16> ext_ar(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
            encode_v8_ext16_tokens(
                tbl34,
                st_ar,
                rules34,
                meta34,
                false,
                tok_ar.data(),
                ext_ar.data()
            );
            const float xr_third = v72_detail::bf16_bits_to_float(ext_ar[17 * kTpuV8ExtWidth + 0]);
            const float xr_first = v72_detail::bf16_bits_to_float(ext_ar[17 * kTpuV8ExtWidth + 2]);
            const float dama_avg =
                v72_detail::bf16_bits_to_float(tok_ar[17 * kTpuTokenWidthV72 + 115]);
            if (!(dama_avg == 0.0F && xr_third > 0.30F && xr_first == 0.0F)) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 34c Riichi-only Breakthrough A fallback failed: "
                    "dama_avg=%.4f xr_third=%.4f xr_first=%.4f\n",
                    static_cast<double>(dama_avg),
                    static_cast<double>(xr_third),
                    static_cast<double>(xr_first)
                );
                return 1;
            }
        }

        // (d) Breakthrough B unit check: equal-efficiency Chi-L vs Chi-R tie on 4m(3) where
        // Chi-L optimal discard is genbutsu 2m(1) (S_1=1.0, R_1=0.0) while Chi-R optimal discard
        // is musuji 6m(5) (S_3=0.0, R_3=0.15 > R_1), and un-unioned cols 13 vs 15 distinguish them.
        State st_b{};
        reset_state(st_b);
        st_b.current_player = 0;
        st_b.round.dealer = 0;
        st_b.round.last_player = 3;
        st_b.round.target = 3;  // 4m discarded by Kamicha (seat 3)
        st_b.round.dora_indicators[0] = 27;
        st_b.round.next_deck_ix = kDeadWallTiles + 40;
        st_b.round.last_deck_ix = kDeadWallTiles;
        for (int p = 0; p < kPlayers; ++p) {
            st_b.round.init_wind[p] = static_cast<i8>(p);
            st_b.players.is_hand_concealed[p] = 1;
        }
        calc_wind(0, st_b.round.seat_wind);
        // Toimen (seat 2, o=1) is in Riichi with 2m(1) in river -> 2m is genbutsu, 6m is musuji.
        st_b.players.riichi[2] = 1;
        st_b.players.river[2][0] = river_pack_discard(1, false, true);
        st_b.players.discard_counts[2] = 1;
        // Shimo (seat 1, not threatening) discarded 2m(1), 6m(5), 6m(5) so seen[2m]==2 and
        // seen[6m]==2 -> after Chi-L(456m) throwing 2m(1) uniquely maximizes ukeire (3m tanki=3
        // vs 2m tanki=1), and after Chi-R(234m) throwing 6m(5) uniquely maximizes ukeire (5m=3).
        st_b.players.river[1][0] = river_pack_discard(1, false, false);
        st_b.players.river[1][1] = river_pack_discard(5, false, false);
        st_b.players.river[1][2] = river_pack_discard(5, false, false);
        st_b.players.discard_counts[1] = 3;
        // Kamicha (seat 3) discarded target 4m(3).
        st_b.players.river[3][0] = river_pack_discard(3, false, false);
        st_b.players.discard_counts[3] = 1;
        // 2m 3m 5m 6m + 234p + 234s + 678s (Tanyao, 13 tiles; all 3 closed melds are sequences
        // so neither orientation breaks a triplet -> strict 2m vs 6m tie on ClaimSlotKeyV72).
        const std::vector<int> hand_b = {1, 2, 4, 5, 10, 11, 12, 19, 20, 21, 23, 24, 25};
        t34_set_hand_tiles(st_b, 0, hand_b);
        st_b.legal_action_mask[kActionChiL] = 1U;
        st_b.legal_action_mask[kActionChiR] = 1U;
        st_b.legal_action_mask[kActionPass] = 1U;
        st_b.players.legal_action_mask[0][kActionChiL] = 1U;
        st_b.players.legal_action_mask[0][kActionChiR] = 1U;
        st_b.players.legal_action_mask[0][kActionPass] = 1U;
        for (int ix = 0; ix < kPhysicalTiles; ++ix) {
            st_b.round.deck[ix] = static_cast<i8>(ix % 34);
        }
        std::vector<u16> tok_b(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_b(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_b, rules34, meta34, false, tok_b.data(), ext_b.data());
        const float s_chil = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 1]);
        const float s_chir = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 3]);
        const float r_chil = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 5]);
        const float r_chir = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 7]);
        const u16 bf1_34 = token_wire_detail::float_to_bfloat16_bits(1.0F);
        // Verify legacy v6 unioned col 124 has BOTH 2m(1) and 6m(5) set, while v8 un-unioned
        // cols 13 (Chi-L) and 15 (Chi-R) separate them cleanly AND S_1 > S_3, R_1 < R_3!
        if (tok_b[1 * kTpuTokenWidthV72 + 124] != bf1_34 ||
            tok_b[5 * kTpuTokenWidthV72 + 124] != bf1_34 ||
            ext_b[1 * kTpuV8ExtWidth + 13] != bf1_34 || ext_b[5 * kTpuV8ExtWidth + 13] != 0U ||
            ext_b[5 * kTpuV8ExtWidth + 15] != bf1_34 || ext_b[1 * kTpuV8ExtWidth + 15] != 0U ||
            !(s_chil > 0.99F && s_chir == 0.0F && r_chil == 0.0F && r_chir > 0.10F)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34d Breakthrough B Chi-L vs Chi-R risk check failed: "
                "s_chil=%.3f s_chir=%.3f r_chil=%.3f r_chir=%.3f\n",
                static_cast<double>(s_chil),
                static_cast<double>(s_chir),
                static_cast<double>(r_chil),
                static_cast<double>(r_chir)
            );
            return 1;
        }

        // (e) Breakthrough C unit check: singleton safe exit D_J(safe) > 0, D_J(other) == 0;
        // pair of safe exits D_J(safe) == 0; retained exact-genbutsu count matches.
        State st_c1{};
        reset_state(st_c1);
        st_c1.current_player = 0;
        st_c1.round.dealer = 0;
        st_c1.round.next_deck_ix = kDeadWallTiles + 36;
        st_c1.round.last_deck_ix = kDeadWallTiles;
        st_c1.round.target = -1;
        st_c1.round.last_draw = 0;
        st_c1.round.dora_indicators[0] = 27;
        for (int p = 0; p < kPlayers; ++p) {
            st_c1.round.init_wind[p] = static_cast<i8>(p);
            st_c1.players.is_hand_concealed[p] = 1;
        }
        calc_wind(0, st_c1.round.seat_wind);
        // Shimo (seat 1, o=0, J=1) in Riichi with 1m(0) in river (genbutsu); avoid 4m(3) suji.
        st_c1.players.riichi[1] = 1;
        st_c1.players.river[1][0] = river_pack_discard(0, false, true);
        st_c1.players.discard_counts[1] = 1;
        const std::vector<int> hand_c1 = {0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15};
        t34_set_hand_tiles(st_c1, 0, hand_c1);
        for (const int t : hand_c1) {
            st_c1.legal_action_mask[t] = 1U;
            st_c1.players.legal_action_mask[0][t] = 1U;
        }
        for (int ix = 0; ix < kPhysicalTiles; ++ix) {
            st_c1.round.deck[ix] = static_cast<i8>(ix % 34);
        }
        std::vector<u16> tok_c1(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_c1(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_c1, rules34, meta34, false, tok_c1.data(), ext_c1.data());
        const float d1_safe = v72_detail::bf16_bits_to_float(ext_c1[0 * kTpuV8ExtWidth + 3]);
        const float d1_other = v72_detail::bf16_bits_to_float(ext_c1[1 * kTpuV8ExtWidth + 3]);
        const float g_safe1 = v72_detail::bf16_bits_to_float(ext_c1[0 * kTpuV8ExtWidth + 10]);
        const float g_other1 = v72_detail::bf16_bits_to_float(ext_c1[1 * kTpuV8ExtWidth + 10]);
        const float min1_j1 = v72_detail::bf16_bits_to_float(ext_c1[34 * kTpuV8ExtWidth + 8]);
        const float min1_act = v72_detail::bf16_bits_to_float(ext_c1[34 * kTpuV8ExtWidth + 15]);

        State st_c2 = st_c1;
        const std::vector<int> hand_c2 = {0, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14};
        t34_set_hand_tiles(st_c2, 0, hand_c2);
        std::memset(st_c2.legal_action_mask, 0, sizeof(st_c2.legal_action_mask));
        std::memset(st_c2.players.legal_action_mask[0], 0, kMaxActions);
        for (const int t : hand_c2) {
            st_c2.legal_action_mask[t] = 1U;
            st_c2.players.legal_action_mask[0][t] = 1U;
        }
        std::vector<u16> tok_c2(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_c2(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_c2, rules34, meta34, false, tok_c2.data(), ext_c2.data());
        const float d1_pair = v72_detail::bf16_bits_to_float(ext_c2[0 * kTpuV8ExtWidth + 3]);
        const float g_safe2 = v72_detail::bf16_bits_to_float(ext_c2[0 * kTpuV8ExtWidth + 10]);
        const float g_other2 = v72_detail::bf16_bits_to_float(ext_c2[1 * kTpuV8ExtWidth + 10]);
        if (!(d1_safe > 0.99F && d1_other == 0.0F && g_safe1 == 0.0F && g_other1 > 0.05F &&
              min1_j1 == 0.0F && min1_act == 0.0F && d1_pair == 0.0F && g_safe2 > 0.05F &&
              g_other2 > g_safe2)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34e Breakthrough C reversibility check failed: "
                "d1_safe=%.3f d1_other=%.3f d1_pair=%.3f g1=(%.3f,%.3f) g2=(%.3f,%.3f)\n",
                static_cast<double>(d1_safe),
                static_cast<double>(d1_other),
                static_cast<double>(d1_pair),
                static_cast<double>(g_safe1),
                static_cast<double>(g_other1),
                static_cast<double>(g_safe2),
                static_cast<double>(g_other2)
            );
            return 1;
        }

        // (f) Gate(a) Public-View & Hidden-State Zero-Leak + Gate(c) S_3 6-Perm Equivariance on v8.
        live_v8_states.push_back(st_a);
        live_v8_states.push_back(st_b);
        live_v8_states.push_back(st_c1);
        live_v8_states.push_back(st_c2);

        static constexpr int kS3Perms34[6][3] = {
            {0, 1, 2},
            {1, 0, 2},
            {0, 2, 1},
            {2, 1, 0},
            {1, 2, 0},
            {2, 0, 1},
        };
        int v8_pub_leaks = 0;
        int v8_hidden_leaks = 0;
        int v8_s3_checked = 0;
        int v8_s3_errs = 0;
        std::vector<u16> tok_0(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_0(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        std::vector<u16> tok_mut(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_mut(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        std::vector<u16> tok_p(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_p(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);

        for (std::size_t si = 0; si < live_v8_states.size(); ++si) {
            const State& st = live_v8_states[si];
            // Public-view zero-leak check (fill ext_mut with non-zero sentinel before call).
            std::fill(ext_mut.begin(), ext_mut.end(), static_cast<u16>(0x3F80U));
            encode_v8_ext16_tokens(
                tbl34,
                st,
                rules34,
                meta34,
                true,
                tok_mut.data(),
                ext_mut.data()
            );
            for (const u16 b : ext_mut) {
                if (b != 0U) {
                    ++v8_pub_leaks;
                }
            }

            // Full actor encode + hidden-state mutation invariance check.
            encode_v8_ext16_tokens(tbl34, st, rules34, meta34, false, tok_0.data(), ext_0.data());
            State st_hid = st;
            const int act_s = static_cast<int>(st_hid.current_player) & 3;
            for (int p = 0; p < kPlayers; ++p) {
                if (p != act_s) {
                    i8 bogus[kTileTypesWithRed] = {};
                    bogus[27] = 4;
                    bogus[28] = 4;
                    bogus[29] = 4;
                    bogus[30] = 1;
                    set_player_hand(st_hid.players, p, bogus);
                }
            }
            for (int ix = 0; ix < kPhysicalTiles; ++ix) {
                st_hid.round.deck[ix] = static_cast<i8>((ix * 7 + 3) % 34);
            }
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                st_hid.round.ura_dora_indicators[d] = static_cast<i8>((d * 5 + 11) % 34);
            }
            encode_v8_ext16_tokens(
                tbl34,
                st_hid,
                rules34,
                meta34,
                false,
                tok_mut.data(),
                ext_mut.data()
            );
            if (ext_0 != ext_mut) {
                ++v8_hidden_leaks;
            }

            // Gate(c) S_3 6-permutation equivariance (skipping Ryuuiisou-restricted states).
            if (!v72_s3_full_perm_allowed(st)) {
                continue;
            }
            ++v8_s3_checked;
            for (int pi = 1; pi < 6; ++pi) {
                const State st_perm = t34_perm_state_full(st, kS3Perms34[pi]);
                encode_v8_ext16_tokens(
                    tbl34,
                    st_perm,
                    rules34,
                    meta34,
                    false,
                    tok_p.data(),
                    ext_p.data()
                );
                for (int r = 0; r < kTpuTokenCountV72; ++r) {
                    const int pr = (r < 27) ? t34_perm_face(r, kS3Perms34[pi]) : r;
                    if (std::memcmp(
                            ext_0.data() + static_cast<std::size_t>(r * kTpuV8ExtWidth),
                            ext_p.data() + static_cast<std::size_t>(pr * kTpuV8ExtWidth),
                            static_cast<std::size_t>(kTpuV8ExtWidth) * sizeof(u16)
                        ) != 0) {
                        ++v8_s3_errs;
                    }
                }
            }
        }

        std::printf(
            "[TEST 34] wire_version=8 (v6_ext16 Breakthroughs A+B+C) OK: "
            "v6_v8_mm=%d v8_ext_nz=%d A=(%.3f>%.3f) B=(S=%.2f/%.2f,R=%.2f/%.2f) "
            "C=(D=%.2f/%.2f/%.2f) pub_leaks=%d hid_leaks=%d s3_checked=%d s3_errs=%d\n",
            v6_v8_mm,
            v8_ext_nonzero,
            static_cast<double>(x_third),
            static_cast<double>(x_first),
            static_cast<double>(s_chil),
            static_cast<double>(s_chir),
            static_cast<double>(r_chil),
            static_cast<double>(r_chir),
            static_cast<double>(d1_safe),
            static_cast<double>(d1_other),
            static_cast<double>(d1_pair),
            v8_pub_leaks,
            v8_hidden_leaks,
            v8_s3_checked,
            v8_s3_errs
        );
        if (v8_pub_leaks != 0 || v8_hidden_leaks != 0 || v8_s3_checked < 128 || v8_s3_errs != 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34f Gate(a)/Gate(c) check failed: pub_leaks=%d hid_leaks=%d "
                "s3_checked=%d s3_errs=%d\n",
                v8_pub_leaks,
                v8_hidden_leaks,
                v8_s3_checked,
                v8_s3_errs
            );
            return 1;
        }
    }

    // 35. Wave-52A fused single-barrier pack+stage (2-bucket, 4-bucket 3opp, split-BF16,
    // step_encode_and_pack_flat_*) and zero-allocation C++ select_tv_uniform_into parity.
    {
        constexpr int B35 = 128;
        constexpr int K35 = 4;
        constexpr int kBMaj = 120;
        constexpr int kBMin = 40;
        const std::size_t bu35 = static_cast<std::size_t>(B35);

        MahCuTpuPool
            p_ref(tables_dir, B35, 1, 8, 3535ULL, 0, 16, true, 1, true, false, kWireVersionV73);
        MahCuTpuPool
            p_fus(tables_dir, B35, 1, 8, 3535ULL, 0, 16, true, 1, true, false, kWireVersionV73);
        p_ref.reset_cohort(0, true, true);
        p_fus.reset_cohort(0, true, true);
        p_ref.init_raw_k_staging(K35, 6);
        p_fus.init_raw_k_staging(K35, 6);

        const FlatRawKLayout rk_l = compute_flat_raw_k_layout(K35, B35, kWireVersionV73);
        std::vector<u32> manual_full(rk_l.total_words, 0U);
        std::vector<u32> manual_lean(rk_l.lean_total_words(), 0U);
        const std::size_t evu = static_cast<std::size_t>(rk_l.max_events);

        auto manual_stage_tick = [&](const CohortBuffers& bf, int tick, bool lean) {
            u32* dst = lean ? manual_lean.data() : manual_full.data();
            const std::size_t tb = static_cast<std::size_t>(tick) * bu35;
            for (std::size_t g = 0; g < bu35; ++g) {
                const std::size_t dg = tb + g;
                std::memcpy(
                    dst + rk_l.tok_pub_pad128_u16.start + dg * 39U * 64U,
                    bf.tok_pub_pad128.ptr + g * 39U * 128U,
                    39U * 128U * sizeof(u16)
                );
                std::memcpy(
                    dst + rk_l.priv_extra_u16.start +
                        dg * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                    bf.priv_extra.ptr +
                        g * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
                );
                std::memcpy(
                    dst + rk_l.tok_ext_u16.start +
                        dg * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    bf.tok_ext.ptr + g * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
                std::memcpy(
                    dst + rk_l.cand_feat_u16.start +
                        dg * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    bf.cand_feat.ptr + g * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
                std::memcpy(
                    dst + rk_l.events_u32.start + dg * evu,
                    bf.events_u32.ptr + g * evu,
                    evu * sizeof(u32)
                );
                dst[rk_l.event_lens.start + dg] = static_cast<u32>(bf.event_lens.ptr[g]);
                std::memcpy(
                    dst + rk_l.desc_bk.start + dg * 32U * 4U,
                    bf.desc_bk.ptr + g * 32U * 16U,
                    32U * 16U
                );
                dst[rk_l.legal_counts.start + dg] = static_cast<u32>(bf.legal_counts.ptr[g]);
                if (!lean) {
                    std::memcpy(
                        dst + rk_l.b1_cd1_u8.start + dg * 37U,
                        bf.b1_cd1_u8.ptr + g * 4U * 37U,
                        4U * 37U
                    );
                    std::memcpy(
                        dst + rk_l.b2_wait_u32.start + dg * 6U,
                        bf.b2_wait_u64.ptr + g * 3U,
                        3U * sizeof(u64)
                    );
                    std::memcpy(
                        dst + rk_l.b2_danger_u32.start + dg * 6U,
                        bf.b2_danger_u64.ptr + g * 3U,
                        3U * sizeof(u64)
                    );
                    dst[rk_l.actor_seat.start + dg] = static_cast<u32>(bf.actor_seat.ptr[g]);
                } else {
                    dst[rk_l.lean_actor_seat_start() + dg] = static_cast<u32>(bf.actor_seat.ptr[g]);
                }
            }
        };

        std::mt19937_64 rng35(35001ULL);
        const int minor_mods[K35] = {4, 7, 5, 11};
        int pack_mm = 0;
        int split_mm = 0;
        int pack4_mm = 0;
        int comb_mm = 0;

        for (int t = 0; t < K35; ++t) {
            const CohortBuffers& br = p_ref.buffers(0);
            std::vector<u8> um(bu35, 0U);
            std::vector<u8> bid4(bu35, 0U);
            for (int g = 0; g < B35; ++g) {
                um[static_cast<std::size_t>(g)] = ((g + t) % minor_mods[t] == 0) ? 1U : 0U;
                if (g < 4) {
                    bid4[static_cast<std::size_t>(g)] = 255U;  // Straggler lanes still staged!
                } else {
                    bid4[static_cast<std::size_t>(g)] = static_cast<u8>((g + t) & 3);
                }
            }

            // Reference: separate pack_rollout_step_flat_u32 + manual raw_k copy
            const FlatPartBuffer& fb_ref =
                p_ref.pack_rollout_step_flat_u32(0, um.data(), kBMaj, kBMin);
            manual_stage_tick(br, t, false);
            manual_stage_tick(br, t, true);

            // Fused 2-bucket flat_u32 (slot 0 full) + split-BF16 (slot 1 lean)
            std::vector<i32> comb_u32(bu35, -1);
            std::vector<i32> comb_spl(bu35, -1);
            const FlatPartBuffer& fb_fus = p_fus.pack_and_stage_flat_u32(
                0,
                um.data(),
                kBMaj,
                kBMin,
                RawKStageSpec{0, t, K35, false},
                comb_u32.data()
            );
            const FlatPartSplitView sv_fus = p_fus.pack_and_stage_flat_split(
                0,
                um.data(),
                kBMaj,
                kBMin,
                RawKStageSpec{1, t, K35, true},
                comb_spl.data()
            );

            if (fb_ref.last_overflow || fb_fus.last_overflow ||
                fb_fus.last_n_maj != fb_ref.last_n_maj || fb_fus.last_n_min != fb_ref.last_n_min ||
                std::memcmp(
                    fb_fus.flat_u32.ptr,
                    fb_ref.flat_u32.ptr,
                    fb_ref.layout.total_words * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    fb_fus.maj_gids.ptr,
                    fb_ref.maj_gids.ptr,
                    static_cast<std::size_t>(kBMaj) * sizeof(i32)
                ) != 0 ||
                std::memcmp(
                    fb_fus.min_gids.ptr,
                    fb_ref.min_gids.ptr,
                    static_cast<std::size_t>(kBMin) * sizeof(i32)
                ) != 0) {
                ++pack_mm;
            }

            const std::size_t s_tail = fb_ref.layout.split_tail_u32();
            if (sv_fus.bf16_u16_len != s_tail * 2U ||
                sv_fus.tail_u32_len != fb_ref.layout.total_words - s_tail ||
                std::memcmp(sv_fus.bf16_u16, fb_ref.flat_u32.ptr, s_tail * sizeof(u32)) != 0 ||
                std::memcmp(
                    sv_fus.tail_u32,
                    fb_ref.flat_u32.ptr + s_tail,
                    (fb_ref.layout.total_words - s_tail) * sizeof(u32)
                ) != 0) {
                ++split_mm;
            }

            std::vector<i32> comb_ref(bu35, -1);
            for (int j = 0; j < fb_ref.last_n_maj; ++j) {
                comb_ref[static_cast<std::size_t>(fb_ref.maj_gids.ptr[j])] = static_cast<i32>(j);
            }
            for (int j = 0; j < fb_ref.last_n_min; ++j) {
                comb_ref[static_cast<std::size_t>(fb_ref.min_gids.ptr[j])] =
                    static_cast<i32>(kBMaj + j);
            }
            if (comb_u32 != comb_ref || comb_spl != comb_ref) {
                ++comb_mm;
            }

            // Fused 4-bucket 3-opp split-BF16 + stragglers (slot 2 full)
            const FlatPart4Buffer& fb4_ref =
                p_ref.pack_rollout_step_flat_3opp_u32(0, bid4.data(), 36, 36, 36, 36);
            std::vector<i32> comb4_fus(bu35, -1);
            const FlatPart4SplitView sv4_fus = p_fus.pack_and_stage_flat_3opp_split(
                0,
                bid4.data(),
                36,
                36,
                36,
                36,
                RawKStageSpec{2, t, K35, false},
                comb4_fus.data()
            );
            const std::size_t s_tail4 = fb4_ref.layout.split_tail_u32();
            if (fb4_ref.last_overflow || sv4_fus.fb->last_overflow ||
                sv4_fus.bf16_u16_len != s_tail4 * 2U ||
                sv4_fus.tail_u32_len != fb4_ref.layout.total_words - s_tail4 ||
                std::memcmp(sv4_fus.bf16_u16, fb4_ref.flat_u32.ptr, s_tail4 * sizeof(u32)) != 0 ||
                std::memcmp(
                    sv4_fus.tail_u32,
                    fb4_ref.flat_u32.ptr + s_tail4,
                    (fb4_ref.layout.total_words - s_tail4) * sizeof(u32)
                ) != 0 ||
                std::memcmp(sv4_fus.fb->counts.ptr, fb4_ref.counts.ptr, 4U * sizeof(i32)) != 0) {
                ++pack4_mm;
            }
            std::vector<i32> comb4_ref(bu35, 0);
            const int bo4[4] = {0, 36, 72, 108};
            for (int k = 0; k < 4; ++k) {
                for (int j = 0; j < fb4_ref.last_counts[k]; ++j) {
                    comb4_ref[static_cast<std::size_t>(fb4_ref.gids[k].ptr[j])] =
                        static_cast<i32>(bo4[k] + j);
                }
            }
            if (comb4_fus != comb4_ref) {
                ++comb_mm;
            }

            // Overflow fallback: raw_k slot 3 MUST still be staged cleanly on overflow=true
            const FlatPartBuffer& fb_ovf = p_fus.pack_and_stage_flat_u32(
                0,
                um.data(),
                1,
                1,
                RawKStageSpec{3, t, K35, false},
                nullptr
            );
            if (!fb_ovf.last_overflow) {
                ++pack_mm;
            }

            if (t + 1 < K35) {
                std::vector<i32> acts35(bu35, 0);
                for (int g = 0; g < B35; ++g) {
                    const int lc = std::min(br.legal_counts.ptr[g], 32);
                    const int pick =
                        (lc > 0) ? static_cast<int>(rng35() % static_cast<u64>(lc)) : 0;
                    acts35[static_cast<std::size_t>(g)] =
                        (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                }
                p_ref.step_and_encode(0, acts35.data(), true, true, true, false, true, true);
                p_fus.step_and_encode(0, acts35.data(), true, true, true, false, true, true);
            }
        }

        const RawKFlatBuffer& rk0 = p_fus.raw_k_buffer(0);
        const RawKFlatBuffer& rk1 = p_fus.raw_k_buffer(1);
        const RawKFlatBuffer& rk2 = p_fus.raw_k_buffer(2);
        const RawKFlatBuffer& rk3 = p_fus.raw_k_buffer(3);
        const int rk_full_mm =
            (std::memcmp(rk0.flat_u32.ptr, manual_full.data(), rk_l.total_words * sizeof(u32)) != 0)
            ? 1
            : 0;
        const int rk_lean_mm = (std::memcmp(
                                    rk1.flat_u32.ptr,
                                    manual_lean.data(),
                                    rk_l.lean_total_words() * sizeof(u32)
                                ) != 0)
            ? 1
            : 0;
        const int rk_3opp_mm =
            (std::memcmp(rk2.flat_u32.ptr, manual_full.data(), rk_l.total_words * sizeof(u32)) != 0)
            ? 1
            : 0;
        const int rk_ovf_mm =
            (std::memcmp(rk3.flat_u32.ptr, manual_full.data(), rk_l.total_words * sizeof(u32)) != 0)
            ? 1
            : 0;

        // Also verify step_encode_and_pack_flat_u32 (per_seat_mask) and
        // step_encode_and_pack_flat_split (single-barrier direct_maj) 0-byte parity!
        int step_pack_mm = 0;
        {
            const CohortBuffers& br = p_ref.buffers(0);
            std::vector<i32> acts_sp(bu35, 0);
            for (int g = 0; g < B35; ++g) {
                const int lc = std::min(br.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng35() % static_cast<u64>(lc)) : 0;
                acts_sp[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            std::vector<u8> seat_minor(bu35 * 4U, 0U);
            for (int g = 0; g < B35; ++g) {
                seat_minor[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(g & 3)] = 1U;
            }
            const int tc_ref1 =
                p_ref.step_and_encode(0, acts_sp.data(), true, true, true, false, true, true);
            std::vector<u8> um_post(bu35, 0U);
            for (int g = 0; g < B35; ++g) {
                const int st_g = static_cast<int>(p_ref.buffers(0).actor_seat.ptr[g]) & 3;
                um_post[static_cast<std::size_t>(g)] =
                    seat_minor[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(st_g)];
            }
            const FlatPartBuffer& fb_r1 =
                p_ref.pack_rollout_step_flat_u32(0, um_post.data(), kBMaj, kBMin);
            p_ref.stage_raw_tick(0, 4, 0, K35, true);

            std::vector<i32> comb_sp(bu35, -1);
            const StepPackFlatResult sp1 = p_fus.step_encode_and_pack_flat_u32(
                0,
                acts_sp.data(),
                seat_minor.data(),
                true,
                kBMaj,
                kBMin,
                StepEncodeOpts{true, true, true, false, true, true},
                RawKStageSpec{4, 0, K35, true},
                comb_sp.data()
            );
            std::vector<i32> comb_sp_ref(bu35, -1);
            for (int j = 0; j < fb_r1.last_n_maj; ++j) {
                comb_sp_ref[static_cast<std::size_t>(fb_r1.maj_gids.ptr[j])] = static_cast<i32>(j);
            }
            for (int j = 0; j < fb_r1.last_n_min; ++j) {
                comb_sp_ref[static_cast<std::size_t>(fb_r1.min_gids.ptr[j])] =
                    static_cast<i32>(kBMaj + j);
            }
            if (sp1.actual_tc != tc_ref1 || sp1.fb->last_overflow != fb_r1.last_overflow ||
                comb_sp != comb_sp_ref ||
                std::memcmp(
                    sp1.fb->flat_u32.ptr,
                    fb_r1.flat_u32.ptr,
                    fb_r1.layout.total_words * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    p_fus.raw_k_buffer(4).flat_u32.ptr,
                    p_ref.raw_k_buffer(4).flat_u32.ptr,
                    rk_l.lean_total_words() * sizeof(u32)
                ) != 0) {
                ++step_pack_mm;
            }

            // Direct-maj single-barrier split-BF16 step + pack + stage (b_maj=128, b_min=0)
            for (int g = 0; g < B35; ++g) {
                const int lc = std::min(p_ref.buffers(0).legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng35() % static_cast<u64>(lc)) : 0;
                acts_sp[static_cast<std::size_t>(g)] =
                    (lc > 0) ? p_ref.buffers(0).cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const int tc_ref2 =
                p_ref.step_and_encode(0, acts_sp.data(), true, true, true, false, true, true);
            const FlatPartBuffer& fb_r2 = p_ref.pack_slice_actor_flat_u32(0, B35);
            p_ref.stage_raw_tick(0, 5, 1, K35, false);

            const StepPackFlatSplitResult sp2 = p_fus.step_encode_and_pack_flat_split(
                0,
                acts_sp.data(),
                nullptr,
                false,
                B35,
                0,
                StepEncodeOpts{true, true, true, false, true, true},
                RawKStageSpec{5, 1, K35, false},
                nullptr
            );
            const std::size_t st2 = fb_r2.layout.split_tail_u32();
            if (sp2.actual_tc != tc_ref2 || sp2.view.fb->last_overflow ||
                sp2.view.bf16_u16_len != st2 * 2U ||
                std::memcmp(sp2.view.bf16_u16, fb_r2.flat_u32.ptr, st2 * sizeof(u32)) != 0 ||
                std::memcmp(
                    sp2.view.tail_u32,
                    fb_r2.flat_u32.ptr + st2,
                    (fb_r2.layout.total_words - st2) * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    p_fus.raw_k_buffer(5).flat_u32.ptr,
                    p_ref.raw_k_buffer(5).flat_u32.ptr,
                    rk_l.total_words * sizeof(u32)
                ) != 0) {
                ++step_pack_mm;
            }
        }

        // (b) C++ select_tv_uniform_into & select_tv_capture(uniform_train=true/false) parity
        int tv_mm = 0;
        int tv_total_sel = 0;
        {
            const CohortBuffers& bf = p_fus.buffers(0);
            std::vector<u8> hmask(bu35, 1U);
            std::vector<i32> ch_loc(bu35, 0);
            for (int g = 0; g < B35; ++g) {
                hmask[static_cast<std::size_t>(g)] = ((g % 5) == 0) ? 0U : 1U;
                const int lc = std::max(1, std::min(bf.legal_counts.ptr[g], 32));
                ch_loc[static_cast<std::size_t>(g)] = g % lc;
            }

            std::vector<i32> out_gid(bu35, -1);
            std::vector<u16> out_tok(bu35 * static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            std::vector<u16> out_priv(
                bu35 * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            std::vector<u32> out_ev(bu35 * evu, 0U);
            std::vector<i32> out_el(bu35, -1);
            std::vector<i8> out_desc(bu35 * 16U, 0);
            std::vector<i8> out_seat8(bu35, -1);
            std::vector<i32> out_seat32(bu35, -1);
            std::vector<float> out_w(bu35, -1.0F);
            std::vector<u16> out_ext(bu35 * static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            std::vector<u16> out_cf(bu35 * static_cast<std::size_t>(kTpuCandFeatColsV73), 0U);

            TvCaptureOutBufs bufs{};
            bufs.capacity = B35;
            bufs.out_game_id = out_gid.data();
            bufs.ch_local = ch_loc.data();
            bufs.out_tok_pub = out_tok.data();
            bufs.out_priv_extra = out_priv.data();
            bufs.out_events = out_ev.data();
            bufs.out_event_lens = out_el.data();
            bufs.out_ch_desc = out_desc.data();
            bufs.out_seat_i8 = out_seat8.data();
            bufs.out_seat_i32 = out_seat32.data();
            bufs.out_weight = out_w.data();
            bufs.out_tok_ext = out_ext.data();
            bufs.out_ch_cand_feat = out_cf.data();

            for (int mode = 0; mode < 4; ++mode) {
                const bool uniform = (mode < 2);
                const int crn_g = ((mode & 1) == 0) ? 4 : 1;
                const float c_tv = 0.25F;
                const float p_cal = 0.15F;
                const int tot_lanes = B35 * 2;
                const u64 seed_m = 0xCAFEBABE12345678ULL + static_cast<u64>(mode) * 997ULL;
                const u8* hm_ptr = ((mode & 1) == 0) ? hmask.data() : nullptr;

                // Exact reference selection formula
                std::vector<i32> ref_idx;
                std::vector<float> ref_w;
                for (int g = 0; g < B35; ++g) {
                    if (bf.legal_counts.ptr[g] < 2) {
                        continue;
                    }
                    if (hm_ptr != nullptr && hm_ptr[g] == 0U) {
                        continue;
                    }
                    const bool is_ho = (crn_g == 4) ? (((g >> 2) & 7) == 0) : ((g & 7) == 0);
                    const float w_t = uniform ? 1.0F : bf.tv_weight_f32.ptr[g];
                    const float p_t = is_ho ? p_cal : std::min(1.0F, c_tv * w_t);
                    u64 z = seed_m + (static_cast<u64>(g) + 1ULL) * 0x9E3779B97F4A7C15ULL;
                    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
                    z = z ^ (z >> 31U);
                    const float u = static_cast<float>(z >> 40U) * (1.0F / 16777216.0F);
                    if (u < p_t) {
                        ref_idx.push_back(static_cast<i32>(g));
                        ref_w.push_back(w_t);
                    }
                }

                const std::vector<i32> vec_idx = p_fus.select_tv_capture(
                    0,
                    c_tv,
                    p_cal,
                    crn_g,
                    tot_lanes,
                    seed_m,
                    hm_ptr,
                    uniform
                );
                TvCaptureParams tp{};
                tp.c_tv = c_tv;
                tp.p_calib = p_cal;
                tp.crn_group = crn_g;
                tp.total_lanes = tot_lanes;
                tp.step_seed = seed_m;
                tp.hero_mask = hm_ptr;
                tp.uniform_train = uniform;
                const int n_sel = uniform ? p_fus.select_tv_uniform_into(0, tp, bufs)
                                          : p_fus.select_tv_capture_into(0, tp, bufs);

                if (vec_idx != ref_idx || n_sel != static_cast<int>(ref_idx.size())) {
                    ++tv_mm;
                    continue;
                }
                tv_total_sel += n_sel;
                for (int k = 0; k < n_sel; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const int g = ref_idx[ku];
                    const std::size_t gu = static_cast<std::size_t>(g);
                    const std::size_t chu = static_cast<std::size_t>(ch_loc[gu]);
                    if (out_gid[ku] != g || out_w[ku] != ref_w[ku] ||
                        out_el[ku] != bf.event_lens.ptr[gu] ||
                        out_seat8[ku] != static_cast<i8>(bf.actor_seat.ptr[gu]) ||
                        out_seat32[ku] != bf.actor_seat.ptr[gu] ||
                        std::memcmp(
                            out_tok.data() + ku * static_cast<std::size_t>(kTpuTokenFloatsV72),
                            bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                            static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            out_priv.data() +
                                ku *
                                    static_cast<std::size_t>(
                                        kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                    ),
                            bf.priv_extra.ptr +
                                gu *
                                    static_cast<std::size_t>(
                                        kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                    ),
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            out_ev.data() + ku * evu,
                            bf.events_u32.ptr + gu * evu,
                            evu * sizeof(u32)
                        ) != 0 ||
                        std::memcmp(
                            out_desc.data() + ku * 16U,
                            bf.desc_bk.ptr + (gu * 32U + chu) * 16U,
                            16U
                        ) != 0 ||
                        std::memcmp(
                            out_ext.data() + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            out_cf.data() + ku * static_cast<std::size_t>(kTpuCandFeatColsV73),
                            bf.cand_feat.ptr +
                                (gu * 32U + chu) * static_cast<std::size_t>(kTpuCandFeatColsV73),
                            static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
                        ) != 0) {
                        ++tv_mm;
                    }
                }
            }

            // Fail-closed guards: capacity overflow & missing/OOB ch_local
            TvCaptureParams tp_all{};
            tp_all.c_tv = 1.0F;
            tp_all.p_calib = 1.0F;
            tp_all.crn_group = 4;
            tp_all.total_lanes = B35;
            tp_all.step_seed = 42ULL;
            tp_all.uniform_train = true;
            TvCaptureOutBufs tiny_bufs = bufs;
            tiny_bufs.capacity = 1;
            const bool cap_ok = expect_throws<std::length_error>(
                [&]() {
                    (void)p_fus.select_tv_uniform_into(0, tp_all, tiny_bufs);
                },
                "TEST 35 select_tv_uniform_into tiny capacity"
            );
            TvCaptureOutBufs no_ch_bufs = bufs;
            no_ch_bufs.ch_local = nullptr;
            const bool noch_ok = expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_fus.select_tv_uniform_into(0, tp_all, no_ch_bufs);
                },
                "TEST 35 select_tv_uniform_into missing ch_local"
            );
            std::vector<i32> bad_ch(bu35, 32);
            TvCaptureOutBufs bad_ch_bufs = bufs;
            bad_ch_bufs.ch_local = bad_ch.data();
            const bool oobch_ok = expect_throws<std::out_of_range>(
                [&]() {
                    (void)p_fus.select_tv_uniform_into(0, tp_all, bad_ch_bufs);
                },
                "TEST 35 select_tv_uniform_into OOB ch_local"
            );
            if (!cap_ok || !noch_ok || !oobch_ok) {
                ++tv_mm;
            }
        }

        std::printf(
            "[TEST 35] Wave-52A fused pack+stage & TV uniform_into OK: "
            "pack_mm=%d split_mm=%d pack4_mm=%d comb_mm=%d rk=(%d,%d,%d,%d) "
            "step_pack_mm=%d tv_mm=%d tv_sel=%d\n",
            pack_mm,
            split_mm,
            pack4_mm,
            comb_mm,
            rk_full_mm,
            rk_lean_mm,
            rk_3opp_mm,
            rk_ovf_mm,
            step_pack_mm,
            tv_mm,
            tv_total_sel
        );
        if (pack_mm != 0 || split_mm != 0 || pack4_mm != 0 || comb_mm != 0 || rk_full_mm != 0 ||
            rk_lean_mm != 0 || rk_3opp_mm != 0 || rk_ovf_mm != 0 || step_pack_mm != 0 ||
            tv_mm != 0 || tv_total_sel == 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 35 Wave-52A parity check failed! "
                "pack=%d split=%d pack4=%d comb=%d rk=(%d,%d,%d,%d) step_pack=%d tv=%d sel=%d\n",
                pack_mm,
                split_mm,
                pack4_mm,
                comb_mm,
                rk_full_mm,
                rk_lean_mm,
                rk_3opp_mm,
                rk_ovf_mm,
                step_pack_mm,
                tv_mm,
                tv_total_sel
            );
            return 1;
        }
    }

    // TEST 36: Wave-57A (W57-3 TRUE 1-barrier 2-phase league step_encode_and_pack_flat_split
    //          + ch_local_input + replacement_seat_is_minor + StepStatsOut telemetry, AND
    //          W57-2 TvHostRingBridge 1-copy direct capture + commit + -1 retry parity)
    {
        constexpr int B36 = 128;
        constexpr int kBMaj36 = 120;
        constexpr int kBMin36 = 48;
        constexpr int K36 = 16;
        constexpr int kThreads36 = 12;
        const std::size_t bu36 = static_cast<std::size_t>(B36);
        const std::size_t evu36 = static_cast<std::size_t>(kMaxEventsV73);

        MahCuTpuPool p_ref(
            tables_dir,
            B36,
            1,
            kThreads36,
            0x57575757ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );
        MahCuTpuPool p_fus(
            tables_dir,
            B36,
            1,
            kThreads36,
            0x57575757ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );
        p_ref.reset_cohort(0, true);
        p_fus.reset_cohort(0, true);

        // Position all 128 lanes in South-4 so ticks 56..71 hit real kyoku_done & term_done waves
        // (exercising replacement_seat_is_minor, hero_kyoku/fuuro/dama/dealin, and hero_s1..s4).
        std::vector<i32> spec_rnd(bu36, 7);
        std::vector<i32> spec_hb(bu36, 0);
        std::vector<i32> spec_kyo(bu36, 0);
        std::vector<i32> spec_sc(bu36 * 4U, 0);
        std::vector<i32> spec_dlr(bu36, 0);
        std::vector<u64> spec_sd(bu36, 0ULL);
        for (int g = 0; g < B36; ++g) {
            const std::size_t gu = static_cast<std::size_t>(g);
            spec_dlr[gu] = g & 3;
            spec_sd[gu] = 0x57A00000ULL + static_cast<u64>(g) * 0x9E3779B97F4A7C15ULL;
            spec_sc[gu * 4U + 0U] = 2000;
            spec_sc[gu * 4U + 1U] = 33000;
            spec_sc[gu * 4U + 2U] = 33000;
            spec_sc[gu * 4U + 3U] = 32000;
        }
        MahCuTpuPool::KyokuSpecArrays kspecs{};
        kspecs.round_idx = spec_rnd.data();
        kspecs.honba = spec_hb.data();
        kspecs.riichi_sticks = spec_kyo.data();
        kspecs.scores_4 = spec_sc.data();
        kspecs.init_dealer = spec_dlr.data();
        kspecs.seeds = spec_sd.data();
        kspecs.scores_in_pts = true;
        p_ref.reset_cohort_from_kyoku_specs(0, kspecs, true, true);
        p_fus.reset_cohort_from_kyoku_specs(0, kspecs, true, true);

        p_ref.init_raw_k_staging(K36, 4);
        p_fus.init_raw_k_staging(K36, 4);
        const FlatRawKLayout rk_l36 = compute_flat_raw_k_layout(K36, B36, kWireVersionV73);

        std::mt19937_64 rng36(0x5757C0DEULL);
        // Identical 80-tick warmup so the 16 parity ticks land squarely across kyoku/hanchan ends.
        std::vector<i32> warm_acts(bu36, 0);
        for (int w = 0; w < 80; ++w) {
            const CohortBuffers& br = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int lc = std::min(br.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng36() % static_cast<u64>(lc)) : 0;
                warm_acts[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            (void)p_ref.step_and_encode(0, warm_acts.data(), true, true, true, false, false, true);
            (void)p_fus.step_and_encode(0, warm_acts.data(), true, true, true, false, false, true);
        }

        // (a) 16 ticks of TRUE 1-barrier 2-phase league step_encode_and_pack_flat_split parity
        //     with per_seat_mask=true, replacement_seat_is_minor, ch_local_input=true, and stats.
        std::vector<u8> seat_minor(bu36 * 4U, 0U);
        std::vector<u8> repl_minor(bu36 * 4U, 0U);
        std::vector<u8> hero_mask(bu36 * 4U, 1U);
        for (int g = 0; g < B36; ++g) {
            const int opp_seat = g & 3;
            const int repl_opp = (g + 2) & 3;
            for (int p = 0; p < 4; ++p) {
                const std::size_t idx =
                    static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p);
                seat_minor[idx] = (p == opp_seat) ? 1U : 0U;
                repl_minor[idx] = (p == repl_opp) ? 1U : 0U;
                hero_mask[idx] = (seat_minor[idx] == 0U) ? 1U : 0U;
            }
        }

        int split_mm = 0;
        int rk_mm = 0;
        int gids_mm = 0;
        int comb_mm = 0;
        int stats_mm = 0;
        int ovf_mm = 0;
        int exc_mm = 0;
        u32 total_kyoku_36 = 0U;
        u32 total_term_36 = 0U;
        u32 total_ev_trunc_36 = 0U;

        std::vector<i32> acts_ext(bu36, 0);
        std::vector<i32> acts_ch(bu36, 0);
        std::vector<u8> um_post_ref(bu36, 0U);
        std::vector<i32> comb_ref(bu36, -1);
        std::vector<i32> comb_fus(bu36, -1);

        for (int t = 0; t < K36; ++t) {
            const CohortBuffers& br_pre = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng36() % static_cast<u64>(lc)) : 0;
                acts_ch[static_cast<std::size_t>(g)] = pick;
                acts_ext[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const bool use_ch_local = ((t & 1) == 0);
            const bool skip_belief = ((t & 2) != 0);
            const int rk_slot = skip_belief ? 1 : 0;

            // Reference: separate step_and_encode + manual replacement mask + pack_and_stage_flat_split
            const int tc_ref =
                p_ref.step_and_encode(0, acts_ext.data(), true, true, true, false, false, true);
            const CohortBuffers& br = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int st_g = static_cast<int>(br.actor_seat.ptr[g]) & 3;
                const bool td_g = (br.term_done.ptr[g] != 0U);
                const u8* m_g = td_g ? repl_minor.data() : seat_minor.data();
                um_post_ref[static_cast<std::size_t>(g)] =
                    m_g[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(st_g)];
            }
            std::fill(comb_ref.begin(), comb_ref.end(), -1);
            const FlatPartSplitView ref_sp = p_ref.pack_and_stage_flat_split(
                0,
                um_post_ref.data(),
                kBMaj36,
                kBMin36,
                RawKStageSpec{rk_slot, t, K36, skip_belief},
                comb_ref.data()
            );

            // Reference 26-counter StepStatsOut (exact mirror of _accumulate_hero_kyoku_outcomes)
            StepStatsOut ref_st{};
            ref_st.call_opp = br.step_stats_u32.ptr[0];
            ref_st.call_ch = br.step_stats_u32.ptr[1];
            ref_st.riichi_opp = br.step_stats_u32.ptr[2];
            ref_st.riichi_ch = br.step_stats_u32.ptr[3];
            ref_st.win_legal = br.step_stats_u32.ptr[4];
            ref_st.win_ch = br.step_stats_u32.ptr[5];
            ref_st.ron = br.step_stats_u32.ptr[6];
            ref_st.tsumo = br.step_stats_u32.ptr[7];
            ref_st.kyoku_done = br.step_stats_u32.ptr[8];
            ref_st.term_done = br.step_stats_u32.ptr[9];
            for (int g = 0; g < B36; ++g) {
                if (br.event_lens.ptr[g] >= kMaxEventsV73) {
                    ++ref_st.ev_trunc_cnt;
                }
                const int pre_s = static_cast<int>(br.prev_actor_seat.ptr[g]) & 3;
                const bool pre_h =
                    hero_mask[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(pre_s)] !=
                    0U;
                if (pre_h) {
                    ref_st.hero_riichi_decl += br.step_riichi_ch.ptr[g];
                    ref_st.hero_wins += br.step_win_chosen.ptr[g];
                    ref_st.hero_ron += br.step_ron.ptr[g];
                    ref_st.hero_tsumo += br.step_tsumo.ptr[g];
                    ref_st.hero_call_ch += br.step_call_chosen.ptr[g];
                }
                if (br.kyoku_done.ptr[g] != 0U) {
                    int n_pos = 0;
                    int n_neg = 0;
                    int n_h = 0;
                    for (int p = 0; p < 4; ++p) {
                        const bool is_h =
                            hero_mask
                                [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                            0U;
                        const float d = br.ds4_pts.ptr[g * 4 + p];
                        if (d > 0.0F) {
                            ++n_pos;
                        } else if (d < 0.0F) {
                            ++n_neg;
                        }
                        if (is_h) {
                            ++n_h;
                            if (((br.kyoku_open_mask.ptr[g] >> p) & 1U) != 0U) {
                                ++ref_st.hero_fuuro;
                            }
                            if (br.kyoku_dama_win_mask.ptr[g * 4 + p] != 0U) {
                                ++ref_st.hero_dama_wins;
                            }
                            if (br.kyoku_open_win_mask.ptr[g * 4 + p] != 0U) {
                                ++ref_st.hero_open_wins;
                            }
                        }
                    }
                    ref_st.hero_kyoku += static_cast<u32>(n_h);
                    const bool ron_b = (br.step_ron.ptr[g] != 0U);
                    const bool is_ron_settle =
                        (n_neg == 1) && ((n_pos == 1) || (n_pos == 2) || (n_pos == 3 && ron_b));
                    if (is_ron_settle) {
                        for (int p = 0; p < 4; ++p) {
                            const bool is_h = hero_mask
                                                  [static_cast<std::size_t>(g) * 4U +
                                                   static_cast<std::size_t>(p)] != 0U;
                            if (is_h && br.ds4_pts.ptr[g * 4 + p] < 0.0F) {
                                ref_st.hero_dealin_x4 += 4U;
                            }
                        }
                    } else if (ron_b && n_pos == 0 && n_neg == 0) {
                        ref_st.hero_dealin_x4 += static_cast<u32>(n_h);
                    }
                }
                if (br.term_done.ptr[g] != 0U) {
                    for (int p = 0; p < 4; ++p) {
                        const bool is_h =
                            hero_mask
                                [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                            0U;
                        if (is_h) {
                            ++ref_st.hero_term_seats;
                            const int rk = static_cast<int>(br.term_rank4.ptr[g * 4 + p]);
                            if (rk == 0) {
                                ++ref_st.hero_s1;
                            } else if (rk == 1) {
                                ++ref_st.hero_s2;
                            } else if (rk == 2) {
                                ++ref_st.hero_s3;
                            } else if (rk == 3) {
                                ++ref_st.hero_s4;
                            }
                        }
                    }
                }
            }
            total_kyoku_36 += ref_st.kyoku_done;
            total_term_36 += ref_st.term_done;
            total_ev_trunc_36 += ref_st.ev_trunc_cnt;

            // Fused TRUE 1-barrier 2-phase league step_encode_and_pack_flat_split
            std::fill(comb_fus.begin(), comb_fus.end(), -1);
            StepStatsOut fus_st{};
            const StepEncodeOpts opts36{true, true, true, false, false, true, use_ch_local};
            const StepPackFlatSplitResult fus_res = p_fus.step_encode_and_pack_flat_split(
                0,
                use_ch_local ? acts_ch.data() : acts_ext.data(),
                seat_minor.data(),
                true,
                kBMaj36,
                kBMin36,
                opts36,
                RawKStageSpec{rk_slot, t, K36, skip_belief},
                comb_fus.data(),
                repl_minor.data(),
                hero_mask.data(),
                &fus_st
            );

            if (fus_res.actual_tc != tc_ref ||
                fus_res.view.fb->last_overflow != ref_sp.fb->last_overflow ||
                fus_res.view.fb->last_n_maj != ref_sp.fb->last_n_maj ||
                fus_res.view.fb->last_n_min != ref_sp.fb->last_n_min ||
                fus_res.view.bf16_u16_len != ref_sp.bf16_u16_len ||
                fus_res.view.tail_u32_len != ref_sp.tail_u32_len) {
                ++split_mm;
            } else if (!ref_sp.fb->last_overflow) {
                if (std::memcmp(
                        fus_res.view.bf16_u16,
                        ref_sp.bf16_u16,
                        ref_sp.bf16_u16_len * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        fus_res.view.tail_u32,
                        ref_sp.tail_u32,
                        ref_sp.tail_u32_len * sizeof(u32)
                    ) != 0) {
                    ++split_mm;
                }
                if (std::memcmp(
                        fus_res.view.fb->maj_gids.ptr,
                        ref_sp.fb->maj_gids.ptr,
                        static_cast<std::size_t>(kBMaj36) * sizeof(i32)
                    ) != 0 ||
                    std::memcmp(
                        fus_res.view.fb->min_gids.ptr,
                        ref_sp.fb->min_gids.ptr,
                        static_cast<std::size_t>(kBMin36) * sizeof(i32)
                    ) != 0) {
                    ++gids_mm;
                }
                if (comb_fus != comb_ref) {
                    ++comb_mm;
                }
            }

            u32 ref_u32[kStepStatsExtCount] = {};
            u32 fus_u32[kStepStatsExtCount] = {};
            ref_st.store_to_u32(ref_u32);
            fus_st.store_to_u32(fus_u32);
            if (std::memcmp(ref_u32, fus_u32, sizeof(ref_u32)) != 0 ||
                std::memcmp(ref_u32, p_fus.buffers(0).step_stats_ext_u32.ptr, sizeof(ref_u32)) !=
                    0) {
                ++stats_mm;
            }

            // Apply terminal seat replacement persistently for subsequent ticks (mirrors trainer.py).
            for (int g = 0; g < B36; ++g) {
                if (br.term_done.ptr[g] != 0U) {
                    for (int p = 0; p < 4; ++p) {
                        const std::size_t idx =
                            static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p);
                        seat_minor[idx] = repl_minor[idx];
                        hero_mask[idx] = (seat_minor[idx] == 0U) ? 1U : 0U;
                        repl_minor[idx] = ((p == ((g + t + 1) & 3)) ? 1U : 0U);
                    }
                }
            }
        }

        // Verify both full (slot 0) and lean (slot 1) raw_k slabs are 0-byte identical!
        if (std::memcmp(
                p_fus.raw_k_buffer(0).flat_u32.ptr,
                p_ref.raw_k_buffer(0).flat_u32.ptr,
                rk_l36.total_words * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                p_fus.raw_k_buffer(1).flat_u32.ptr,
                p_ref.raw_k_buffer(1).flat_u32.ptr,
                rk_l36.lean_total_words() * sizeof(u32)
            ) != 0) {
            ++rk_mm;
        }

        // Overflow fallback check on 2-phase league path (b_maj=4, b_min=4)
        {
            const CohortBuffers& br_pre = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng36() % static_cast<u64>(lc)) : 0;
                acts_ch[static_cast<std::size_t>(g)] = pick;
                acts_ext[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const int tc_ref_ovf =
                p_ref.step_and_encode(0, acts_ext.data(), true, true, true, false, false, true);
            p_ref.stage_raw_tick(0, 2, 0, K36, false);
            int ref_nmaj = 0;
            int ref_nmin = 0;
            for (int g = 0; g < B36; ++g) {
                const int s_g = static_cast<int>(p_ref.buffers(0).actor_seat.ptr[g]) & 3;
                const u8* m_g = (p_ref.buffers(0).term_done.ptr[g] != 0U) ? repl_minor.data()
                                                                          : seat_minor.data();
                if (m_g[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(s_g)] == 0U) {
                    ++ref_nmaj;
                } else {
                    ++ref_nmin;
                }
            }
            std::fill(comb_fus.begin(), comb_fus.end(), -77);
            const StepPackFlatSplitResult fus_ovf = p_fus.step_encode_and_pack_flat_split(
                0,
                acts_ch.data(),
                seat_minor.data(),
                true,
                4,
                4,
                StepEncodeOpts{true, true, true, false, false, true, true},
                RawKStageSpec{2, 0, K36, false},
                comb_fus.data(),
                repl_minor.data(),
                hero_mask.data(),
                nullptr
            );
            bool comb_untouched = true;
            for (i32 v : comb_fus) {
                if (v != -77) {
                    comb_untouched = false;
                    break;
                }
            }
            if (fus_ovf.actual_tc != tc_ref_ovf || !fus_ovf.view.fb->last_overflow ||
                fus_ovf.view.fb->last_n_maj != ref_nmaj ||
                fus_ovf.view.fb->last_n_min != ref_nmin || !comb_untouched ||
                std::memcmp(
                    p_fus.raw_k_buffer(2).flat_u32.ptr,
                    p_ref.raw_k_buffer(2).flat_u32.ptr,
                    rk_l36.total_words * sizeof(u32)
                ) != 0) {
                ++ovf_mm;
            }
        }

        // Exception safety on 12-thread 2-phase in-pool barrier (must throw cleanly, 0 deadlock!)
        {
            std::vector<i32> bad_ch(bu36, 0);
            bad_ch[73] = 32;  // OOB local candidate index
            const bool threw_oob = expect_throws<std::out_of_range>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_split(
                        0,
                        bad_ch.data(),
                        seat_minor.data(),
                        true,
                        kBMaj36,
                        kBMin36,
                        StepEncodeOpts{true, true, true, false, false, true, true},
                        RawKStageSpec{},
                        nullptr,
                        repl_minor.data(),
                        hero_mask.data(),
                        nullptr
                    );
                },
                "TEST 36 2-phase league OOB ch_local exception safety"
            );
            // Verify WorkPool remains 100% healthy after an exception!
            std::vector<i32> ok_ch(bu36, 0);
            const StepPackFlatSplitResult after_res = p_fus.step_encode_and_pack_flat_split(
                0,
                ok_ch.data(),
                seat_minor.data(),
                true,
                kBMaj36,
                kBMin36,
                StepEncodeOpts{true, true, true, false, false, true, true},
                RawKStageSpec{},
                nullptr,
                nullptr,
                hero_mask.data(),
                nullptr
            );
            if (!threw_oob || after_res.actual_tc <= 0) {
                ++exc_mm;
            }
        }

        // (b) TvHostRingBridge direct 1-copy capture + commit + free-slot exhaustion (-1) retry
        //     0-byte parity vs select_tv_uniform_into + reference ring commit!
        int bridge_mm = 0;
        int bridge_sel_total = 0;
        {
            const CohortBuffers& bf = p_ref.buffers(0);
            std::vector<u8> tv_hmask(bu36, 1U);
            std::vector<i32> tv_ch_loc(bu36, 0);
            std::vector<float> tv_u4_act(bu36 * 4U, 0.0F);
            for (int g = 0; g < B36; ++g) {
                const std::size_t gu = static_cast<std::size_t>(g);
                tv_hmask[gu] = ((g % 7) == 0) ? 0U : 1U;
                const int lc = std::max(1, std::min(bf.legal_counts.ptr[g], 32));
                tv_ch_loc[gu] = g % lc;
                tv_u4_act[gu * 4U + 0U] = 0.80F + 0.001F * static_cast<float>(g);
                tv_u4_act[gu * 4U + 1U] = 0.30F;
                tv_u4_act[gu * 4U + 2U] = -0.20F;
                tv_u4_act[gu * 4U + 3U] = -0.90F - 0.001F * static_cast<float>(g);
            }

            constexpr std::size_t kTokF = static_cast<std::size_t>(kTpuTokenFloatsV72);
            constexpr std::size_t kPrivF =
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
            constexpr std::size_t kExtF = static_cast<std::size_t>(kTpuTokExtFloatsV73);
            constexpr std::size_t kCfF = static_cast<std::size_t>(kTpuCandFeatColsV73);

            const float custom_u4[4] = {1.0F, 0.25F, -0.35F, -0.90F};
            TvHostRingBridge bridge(custom_u4);

            // Start with tiny pending pool (cap = 2) to force free-slot exhaustion (-1) retry!
            struct PoolStorage {
                int cap = 0;
                std::vector<u16> tok;
                std::vector<u16> priv;
                std::vector<u32> ev;
                std::vector<i32> el;
                std::vector<i8> desc;
                std::vector<i8> seat;
                std::vector<float> weight;
                std::vector<float> u4;
                std::vector<u16> ext;
                std::vector<u16> cf;

                void alloc(int c, std::size_t evu) {
                    cap = c;
                    const std::size_t cu = static_cast<std::size_t>(c);
                    tok.assign(cu * kTokF, 0xA5A5U);
                    priv.assign(cu * kPrivF, 0x5A5AU);
                    ev.assign(cu * evu, 0xDEADBEEFU);
                    el.assign(cu, -9);
                    desc.assign(cu * 16U, -7);
                    seat.assign(cu, -3);
                    weight.assign(cu, -1.0F);
                    u4.assign(cu * 4U, -2.0F);
                    ext.assign(cu * kExtF, 0x3C3CU);
                    cf.assign(cu * kCfF, 0xC3C3U);
                }

                TvPendingPoolPointers ptrs(int max_ev) {
                    TvPendingPoolPointers p{};
                    p.cap = cap;
                    p.max_events = max_ev;
                    p.tok_pub = tok.data();
                    p.priv_extra = priv.data();
                    p.events = ev.data();
                    p.event_lens = el.data();
                    p.ch_desc = desc.data();
                    p.seat = seat.data();
                    p.weight = weight.data();
                    p.u4 = u4.data();
                    p.tok_ext = ext.data();
                    p.ch_cand_feat = cf.data();
                    return p;
                }
            };

            struct RingStorage {
                int cap = 0;
                std::vector<u16> tok;
                std::vector<u16> priv;
                std::vector<u32> ev;
                std::vector<i32> el;
                std::vector<i8> desc;
                std::vector<float> ret;
                std::vector<float> rk4;
                std::vector<i8> seat;
                std::vector<i8> rank4;
                std::vector<float> weight;
                std::vector<float> u4;
                std::vector<u16> ext;
                std::vector<u16> cf;

                void alloc(int c, std::size_t evu) {
                    cap = c;
                    const std::size_t cu = static_cast<std::size_t>(c);
                    tok.assign(cu * kTokF, 0U);
                    priv.assign(cu * kPrivF, 0U);
                    ev.assign(cu * evu, 0U);
                    el.assign(cu, 0);
                    desc.assign(cu * 16U, 0);
                    ret.assign(cu, 0.0F);
                    rk4.assign(cu * 16U, 0.0F);
                    seat.assign(cu, 0);
                    rank4.assign(cu * 4U, 0);
                    weight.assign(cu, 0.0F);
                    u4.assign(cu * 4U, 0.0F);
                    ext.assign(cu * kExtF, 0U);
                    cf.assign(cu * kCfF, 0U);
                }

                TvVerifiedRingPointers ptrs(int max_ev) {
                    TvVerifiedRingPointers r{};
                    r.cap = cap;
                    r.max_events = max_ev;
                    r.tok_pub = tok.data();
                    r.priv_extra = priv.data();
                    r.events = ev.data();
                    r.event_lens = el.data();
                    r.ch_desc = desc.data();
                    r.ret = ret.data();
                    r.rk4 = rk4.data();
                    r.seat = seat.data();
                    r.rank4 = rank4.data();
                    r.weight = weight.data();
                    r.u4 = u4.data();
                    r.tok_ext = ext.data();
                    r.ch_cand_feat = cf.data();
                    return r;
                }
            };

            PoolStorage tiny_pool;
            tiny_pool.alloc(2, evu36);
            bridge.bind_pending_pool(tiny_pool.ptrs(kMaxEventsV73));

            const std::vector<i32> tiny_free = {1, 0};
            std::vector<i32> out_gids(bu36, -99);
            std::vector<i32> out_slots(bu36, -99);
            const u64 tv_seed = 0x57B1D9E001234567ULL;

            TvDirectCaptureArgs tiny_args{};
            tiny_args.cohort = 0;
            tiny_args.c_tv = 0.45F;
            tiny_args.p_calib = 0.40F;
            tiny_args.crn_group = 4;
            tiny_args.total_lanes = B36 * 2;
            tiny_args.step_seed = tv_seed;
            tiny_args.hero_mask = tv_hmask.data();
            tiny_args.ch_local = tv_ch_loc.data();
            tiny_args.u4_act = tv_u4_act.data();
            tiny_args.free_slots = tiny_free.data();
            tiny_args.n_free_avail = 2;
            tiny_args.out_gids = out_gids.data();
            tiny_args.out_used_slots = out_slots.data();
            tiny_args.out_cap = B36;
            tiny_args.uniform_train = true;

            const int rc_exhaust = bridge.capture_uniform_direct(p_ref, tiny_args);
            // Must return -1 with ZERO mutations to tiny_pool or out_gids/out_slots!
            if (rc_exhaust != -1 || out_gids[0] != -99 || out_slots[0] != -99 ||
                tiny_pool.el[0] != -9 || tiny_pool.el[1] != -9) {
                ++bridge_mm;
            }

            // Grow pending pool to 256, rebind, and retry with the EXACT same seed!
            PoolStorage big_pool;
            big_pool.alloc(256, evu36);
            bridge.bind_pending_pool(big_pool.ptrs(kMaxEventsV73));

            RingStorage v_ring;
            RingStorage u_ring;
            v_ring.alloc(24, evu36);
            u_ring.alloc(12, evu36);
            bridge.bind_verified_rings(
                v_ring.ptrs(kMaxEventsV73),
                u_ring.ptrs(kMaxEventsV73),
                custom_u4
            );

            // Reference scratch capture via select_tv_uniform_into
            std::vector<i32> ref_gid(bu36, -1);
            std::vector<u16> ref_tok(bu36 * kTokF, 0U);
            std::vector<u16> ref_priv(bu36 * kPrivF, 0U);
            std::vector<u32> ref_ev(bu36 * evu36, 0U);
            std::vector<i32> ref_el(bu36, -1);
            std::vector<i8> ref_desc(bu36 * 16U, 0);
            std::vector<i8> ref_seat(bu36, -1);
            std::vector<float> ref_w(bu36, -1.0F);
            std::vector<u16> ref_ext(bu36 * kExtF, 0U);
            std::vector<u16> ref_cf(bu36 * kCfF, 0U);

            TvCaptureOutBufs ref_out{};
            ref_out.capacity = B36;
            ref_out.out_game_id = ref_gid.data();
            ref_out.ch_local = tv_ch_loc.data();
            ref_out.out_tok_pub = ref_tok.data();
            ref_out.out_priv_extra = ref_priv.data();
            ref_out.out_events = ref_ev.data();
            ref_out.out_event_lens = ref_el.data();
            ref_out.out_ch_desc = ref_desc.data();
            ref_out.out_seat_i8 = ref_seat.data();
            ref_out.out_weight = ref_w.data();
            ref_out.out_tok_ext = ref_ext.data();
            ref_out.out_ch_cand_feat = ref_cf.data();

            TvCaptureParams ref_tp{};
            ref_tp.c_tv = 0.45F;
            ref_tp.p_calib = 0.40F;
            ref_tp.crn_group = 4;
            ref_tp.total_lanes = B36 * 2;
            ref_tp.step_seed = tv_seed;
            ref_tp.hero_mask = tv_hmask.data();
            ref_tp.uniform_train = true;
            const int ref_n_sel = p_ref.select_tv_uniform_into(0, ref_tp, ref_out);

            // Non-trivial scattered free slot list (reversed/strided) to verify indirect slot writes
            std::vector<i32> big_free(256, 0);
            for (int i = 0; i < 256; ++i) {
                big_free[static_cast<std::size_t>(i)] = (i * 37 + 11) & 255;
            }
            TvDirectCaptureArgs retry_args = tiny_args;
            retry_args.free_slots = big_free.data();
            retry_args.n_free_avail = 256;
            retry_args.pop_from_back = false;
            const int dir_n_sel = bridge.capture_uniform_direct(p_ref, retry_args);
            bridge_sel_total = dir_n_sel;

            if (dir_n_sel != ref_n_sel || dir_n_sel < 6) {
                ++bridge_mm;
            } else {
                for (int k = 0; k < dir_n_sel; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const int g = ref_gid[ku];
                    const std::size_t gu = static_cast<std::size_t>(g);
                    const i32 sl = out_slots[ku];
                    const std::size_t su = static_cast<std::size_t>(sl);
                    if (out_gids[ku] != g || sl != big_free[ku] || big_pool.el[su] != ref_el[ku] ||
                        big_pool.seat[su] != ref_seat[ku] || big_pool.weight[su] != ref_w[ku] ||
                        std::memcmp(
                            big_pool.tok.data() + su * kTokF,
                            ref_tok.data() + ku * kTokF,
                            kTokF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            big_pool.priv.data() + su * kPrivF,
                            ref_priv.data() + ku * kPrivF,
                            kPrivF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            big_pool.ev.data() + su * evu36,
                            ref_ev.data() + ku * evu36,
                            evu36 * sizeof(u32)
                        ) != 0 ||
                        std::memcmp(
                            big_pool.desc.data() + su * 16U,
                            ref_desc.data() + ku * 16U,
                            16U
                        ) != 0 ||
                        std::memcmp(
                            big_pool.ext.data() + su * kExtF,
                            ref_ext.data() + ku * kExtF,
                            kExtF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            big_pool.cf.data() + su * kCfF,
                            ref_cf.data() + ku * kCfF,
                            kCfF * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            big_pool.u4.data() + su * 4U,
                            tv_u4_act.data() + gu * 4U,
                            4U * sizeof(float)
                        ) != 0) {
                        ++bridge_mm;
                    }
                }

                // Split selected rows into train (v_*) with wrap-around dst_start_ptr AND
                // calib (u_*) with explicit dst_indices, verifying 0-byte parity on every tensor!
                std::vector<i32> tr_src;
                std::vector<i32> tr_ref_k;
                std::vector<i8> tr_rk4;
                std::vector<i32> cal_src;
                std::vector<i32> cal_dst;
                std::vector<i32> cal_ref_k;
                std::vector<i8> cal_rk4;
                const i8 perms[4][4] = {{0, 1, 2, 3}, {2, 0, 3, 1}, {3, 2, 1, 0}, {1, 3, 0, 2}};

                for (int k = 0; k < dir_n_sel; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const i8* perm = perms[k & 3];
                    if ((k % 3) == 0 && static_cast<int>(cal_src.size()) < u_ring.cap) {
                        cal_src.push_back(out_slots[ku]);
                        cal_dst.push_back(u_ring.cap - 1 - static_cast<int>(cal_dst.size()));
                        cal_ref_k.push_back(k);
                        for (int p = 0; p < 4; ++p) {
                            cal_rk4.push_back(perm[p]);
                        }
                    } else if (static_cast<int>(tr_src.size()) < 10) {
                        tr_src.push_back(out_slots[ku]);
                        tr_ref_k.push_back(k);
                        for (int p = 0; p < 4; ++p) {
                            tr_rk4.push_back(perm[p]);
                        }
                    }
                }

                const int v_start = v_ring.cap - 3;  // forces wrap-around across ring boundary!
                const int n_v_wr = bridge.commit_slots_direct(
                    tr_src.data(),
                    nullptr,
                    static_cast<int>(tr_src.size()),
                    false,
                    tr_rk4.data(),
                    v_start
                );
                const int n_u_wr = bridge.commit_slots_direct(
                    cal_src.data(),
                    cal_dst.data(),
                    static_cast<int>(cal_src.size()),
                    true,
                    cal_rk4.data(),
                    -1
                );
                if (n_v_wr != static_cast<int>(tr_src.size()) ||
                    n_u_wr != static_cast<int>(cal_src.size())) {
                    ++bridge_mm;
                }

                auto verify_committed = [&](const RingStorage& rs,
                                            const std::vector<i32>& ref_ks,
                                            const std::vector<i8>& rk4s,
                                            const std::vector<i32>& dsts) {
                    for (std::size_t i = 0; i < ref_ks.size(); ++i) {
                        const std::size_t ku = static_cast<std::size_t>(ref_ks[i]);
                        const std::size_t gu = static_cast<std::size_t>(ref_gid[ku]);
                        const std::size_t du = static_cast<std::size_t>(dsts[i]);
                        const int seat = static_cast<int>(ref_seat[ku]) & 3;
                        const i8* r4 = rk4s.data() + i * 4U;
                        float exp_rk4[16] = {};
                        for (int j = 0; j < 4; ++j) {
                            const int rel = static_cast<int>(r4[(seat + j) & 3]);
                            exp_rk4[j * 4 + rel] = 1.0F;
                        }
                        const float exp_ret =
                            tv_u4_act[gu * 4U + static_cast<std::size_t>(r4[seat])];

                        if (rs.el[du] != ref_el[ku] || rs.seat[du] != ref_seat[ku] ||
                            rs.weight[du] != ref_w[ku] || rs.ret[du] != exp_ret ||
                            std::memcmp(rs.rank4.data() + du * 4U, r4, 4U) != 0 ||
                            std::memcmp(rs.rk4.data() + du * 16U, exp_rk4, sizeof(exp_rk4)) != 0 ||
                            std::memcmp(
                                rs.u4.data() + du * 4U,
                                tv_u4_act.data() + gu * 4U,
                                4U * sizeof(float)
                            ) != 0 ||
                            std::memcmp(
                                rs.tok.data() + du * kTokF,
                                ref_tok.data() + ku * kTokF,
                                kTokF * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                rs.priv.data() + du * kPrivF,
                                ref_priv.data() + ku * kPrivF,
                                kPrivF * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                rs.ev.data() + du * evu36,
                                ref_ev.data() + ku * evu36,
                                evu36 * sizeof(u32)
                            ) != 0 ||
                            std::memcmp(
                                rs.desc.data() + du * 16U,
                                ref_desc.data() + ku * 16U,
                                16U
                            ) != 0 ||
                            std::memcmp(
                                rs.ext.data() + du * kExtF,
                                ref_ext.data() + ku * kExtF,
                                kExtF * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                rs.cf.data() + du * kCfF,
                                ref_cf.data() + ku * kCfF,
                                kCfF * sizeof(u16)
                            ) != 0) {
                            ++bridge_mm;
                        }
                    }
                };

                std::vector<i32> tr_dsts(tr_src.size(), 0);
                for (std::size_t i = 0; i < tr_src.size(); ++i) {
                    tr_dsts[i] = (v_start + static_cast<int>(i)) % v_ring.cap;
                }
                verify_committed(v_ring, tr_ref_k, tr_rk4, tr_dsts);
                verify_committed(u_ring, cal_ref_k, cal_rk4, cal_dst);
            }
        }

        std::printf(
            "[TEST 36] Wave-57A 2-phase league & TvHostRingBridge OK: "
            "split_mm=%d rk_mm=%d gids_mm=%d comb_mm=%d stats_mm=%d ovf_mm=%d exc_mm=%d "
            "bridge_mm=%d kyoku=%u term=%u ev_trunc=%u tv_sel=%d\n",
            split_mm,
            rk_mm,
            gids_mm,
            comb_mm,
            stats_mm,
            ovf_mm,
            exc_mm,
            bridge_mm,
            total_kyoku_36,
            total_term_36,
            total_ev_trunc_36,
            bridge_sel_total
        );
        if (split_mm != 0 || rk_mm != 0 || gids_mm != 0 || comb_mm != 0 || stats_mm != 0 ||
            ovf_mm != 0 || exc_mm != 0 || bridge_mm != 0 || total_kyoku_36 == 0U ||
            total_term_36 == 0U || bridge_sel_total == 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 36 Wave-57A check failed! "
                "split=%d rk=%d gids=%d comb=%d stats=%d ovf=%d exc=%d bridge=%d "
                "kyoku=%u term=%u tv_sel=%d\n",
                split_mm,
                rk_mm,
                gids_mm,
                comb_mm,
                stats_mm,
                ovf_mm,
                exc_mm,
                bridge_mm,
                total_kyoku_36,
                total_term_36,
                bridge_sel_total
            );
            return 1;
        }
    }

    // TEST 37: Wave-64A single-barrier 2-phase 4-bucket (3-opp) step_encode_and_pack_flat_3opp_split
    //          bit-for-bit parity vs 2-barrier (step_and_encode + pack_and_stage_flat_3opp_split)
    //          across all 4 distinct-opponent bucket regimes, terminal replacement, ch_local_input,
    //          26-counter StepStatsOut, staged raw_k (bf16 + tail_u32), and WorkPool::set_rollout_spin_us.
    {
        constexpr int B37 = 128;
        constexpr int C37 = 2;
        constexpr int kThreads37 = 4;
        constexpr int K37 = 16;
        constexpr int kBH37 = 80;
        constexpr int kBO0_37 = 48;
        constexpr int kBO1_37 = 48;
        constexpr int kBO2_37 = 48;
        const int b_caps37[4] = {kBH37, kBO0_37, kBO1_37, kBO2_37};
        const std::size_t bu37 = static_cast<std::size_t>(B37);
        const std::array<i32, 3> def_pal37{11, 22, 33};

        MahCuTpuPool p_ref(
            tables_dir,
            B37,
            C37,
            kThreads37,
            0x64A64A64ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );
        MahCuTpuPool p_fus(
            tables_dir,
            B37,
            C37,
            kThreads37,
            0x64A64A64ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );

        // Verify WorkPool::set_rollout_spin_us default & clamping contract before the rollout loop.
        int spin_mm = 0;
        if (p_fus.rollout_spin_us() != 0 || p_ref.rollout_spin_us() != 0) {
            ++spin_mm;
        }
        p_fus.set_rollout_spin_us(-25);
        if (p_fus.rollout_spin_us() != 0) {
            ++spin_mm;
        }
        p_fus.set_rollout_spin_us(99999);
        if (p_fus.rollout_spin_us() != 5000) {
            ++spin_mm;
        }
        p_fus.set_rollout_spin_us(0);
        if (p_fus.rollout_spin_us() != 0) {
            ++spin_mm;
        }

        // Position both cohorts in South-4 with 80 warmup ticks so hanchans terminate cleanly
        // across the parity window (exercising replacement_seat_opp_slot on real term_done waves).
        std::vector<i32> spec_rnd(bu37, 7);
        std::vector<i32> spec_hb(bu37, 0);
        std::vector<i32> spec_kyo(bu37, 0);
        std::vector<i32> spec_sc(bu37 * 4U, 0);
        std::vector<i32> spec_dlr(bu37, 0);
        std::vector<u64> spec_sd(bu37, 0ULL);
        for (int c = 0; c < C37; ++c) {
            p_ref.reset_cohort(c, true);
            p_fus.reset_cohort(c, true);
            for (int g = 0; g < B37; ++g) {
                const std::size_t gu = static_cast<std::size_t>(g);
                spec_dlr[gu] = (g + c) & 3;
                spec_sd[gu] = 0x64A00000ULL + static_cast<u64>(c) * 0x100000ULL +
                    static_cast<u64>(g) * 0x9E3779B97F4A7C15ULL;
                spec_sc[gu * 4U + 0U] = 2000;
                spec_sc[gu * 4U + 1U] = 33000;
                spec_sc[gu * 4U + 2U] = 33000;
                spec_sc[gu * 4U + 3U] = 32000;
            }
            MahCuTpuPool::KyokuSpecArrays kspecs{};
            kspecs.round_idx = spec_rnd.data();
            kspecs.honba = spec_hb.data();
            kspecs.riichi_sticks = spec_kyo.data();
            kspecs.scores_4 = spec_sc.data();
            kspecs.init_dealer = spec_dlr.data();
            kspecs.seeds = spec_sd.data();
            kspecs.scores_in_pts = true;
            p_ref.reset_cohort_from_kyoku_specs(c, kspecs, true, true);
            p_fus.reset_cohort_from_kyoku_specs(c, kspecs, true, true);
        }

        p_ref.init_raw_k_staging(K37, 4);
        p_fus.init_raw_k_staging(K37, 4);
        const FlatRawKLayout rk_l37 = compute_flat_raw_k_layout(K37, B37, kWireVersionV73);

        std::mt19937_64 rng37(0x64A5C0DEULL);
        std::vector<i32> warm_acts(bu37, 0);
        for (int c = 0; c < C37; ++c) {
            for (int w = 0; w < 80; ++w) {
                const CohortBuffers& br = p_ref.buffers(c);
                for (int g = 0; g < B37; ++g) {
                    const int lc = std::min(br.legal_counts.ptr[g], 32);
                    const int pick =
                        (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                    warm_acts[static_cast<std::size_t>(g)] =
                        (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                }
                (void)p_ref
                    .step_and_encode(c, warm_acts.data(), true, true, true, false, false, true);
                (void)p_fus
                    .step_and_encode(c, warm_acts.data(), true, true, true, false, false, true);
            }
        }

        // Exact 2-barrier reference bucketizer mirroring run_prefix_sum_4 / Python _try_pack_flat_part_3opp_host.
        struct RefOppSlotCount37 {
            i32 sk = 0;
            int cnt = 0;
        };

        struct RefRoute37 {
            std::array<i32, 3> b_slots{0, 0, 0};
            int n_strag = 0;
            int n_distinct = 0;
            int counts[4] = {0, 0, 0, 0};
            bool overflow = false;
        };

        auto compute_ref_3opp_route = [&](const CohortBuffers& bf_cur,
                                          const i32* seat_ptr,
                                          const i32* repl_ptr,
                                          const std::array<i32, 3>& def_pal,
                                          const int caps[4],
                                          std::vector<u8>& out_bid,
                                          std::vector<i32>& out_ss) -> RefRoute37 {
            std::vector<RefOppSlotCount37> dist;
            for (int g = 0; g < B37; ++g) {
                const i32* active =
                    (repl_ptr != nullptr && bf_cur.term_done.ptr[g] != 0U) ? repl_ptr : seat_ptr;
                const int seat = static_cast<int>(bf_cur.actor_seat.ptr[g]) & 3;
                const i32 sk =
                    active[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(seat)];
                out_ss[static_cast<std::size_t>(g)] = sk;
                if (sk == -1) {
                    continue;
                }
                bool found = false;
                for (auto& e : dist) {
                    if (e.sk == sk) {
                        ++e.cnt;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    dist.push_back(RefOppSlotCount37{sk, 1});
                }
            }
            std::sort(
                dist.begin(),
                dist.end(),
                [](const RefOppSlotCount37& a, const RefOppSlotCount37& b) noexcept {
                    return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.sk > b.sk);
                }
            );
            RefRoute37 r{};
            r.n_distinct = static_cast<int>(dist.size());
            r.b_slots = def_pal;
            if (r.n_distinct == 1) {
                r.b_slots = {dist[0].sk, dist[0].sk, dist[0].sk};
            } else if (r.n_distinct == 2) {
                r.b_slots = {dist[0].sk, dist[1].sk, dist[0].sk};
            } else if (r.n_distinct >= 3) {
                r.b_slots = {dist[0].sk, dist[1].sk, dist[2].sk};
            }
            int m0 = 0;
            for (int g = 0; g < B37; ++g) {
                const i32 sk = out_ss[static_cast<std::size_t>(g)];
                u8 bid = 0U;
                if (sk == -1) {
                    ++r.counts[0];
                    bid = 0U;
                } else if (r.n_distinct == 1) {
                    const int bk = 1 + (m0 % 3);
                    ++m0;
                    if (r.counts[bk] < caps[bk]) {
                        ++r.counts[bk];
                        bid = static_cast<u8>(bk);
                    } else {
                        bid = 255U;
                        ++r.n_strag;
                    }
                } else if (r.n_distinct == 2) {
                    if (sk == r.b_slots[0]) {
                        const int bk = ((m0 & 1) == 0) ? 1 : 3;
                        ++m0;
                        if (r.counts[bk] < caps[bk]) {
                            ++r.counts[bk];
                            bid = static_cast<u8>(bk);
                        } else {
                            bid = 255U;
                            ++r.n_strag;
                        }
                    } else {
                        if (r.counts[2] < caps[2]) {
                            ++r.counts[2];
                            bid = 2U;
                        } else {
                            bid = 255U;
                            ++r.n_strag;
                        }
                    }
                } else {
                    int bk = -1;
                    if (sk == r.b_slots[0]) {
                        bk = 1;
                    } else if (sk == r.b_slots[1]) {
                        bk = 2;
                    } else if (sk == r.b_slots[2]) {
                        bk = 3;
                    }
                    if (bk > 0 && r.counts[bk] < caps[bk]) {
                        ++r.counts[bk];
                        bid = static_cast<u8>(bk);
                    } else {
                        bid = 255U;
                        ++r.n_strag;
                    }
                }
                out_bid[static_cast<std::size_t>(g)] = bid;
            }
            r.overflow = (r.counts[0] > caps[0]) || (r.counts[1] > caps[1]) ||
                (r.counts[2] > caps[2]) || (r.counts[3] > caps[3]);
            return r;
        };

        auto fill_regime_slots = [&](int regime,
                                     int cohort,
                                     std::vector<i32>& seat_slots,
                                     std::vector<i32>& repl_slots,
                                     std::vector<u8>& hmask) {
            static constexpr i32 kRegD[4] = {1, 4, 8, 12};
            for (int g = 0; g < B37; ++g) {
                const int h = (g + cohort) & 3;
                const int rh = (h + 2) & 3;
                const std::size_t base = static_cast<std::size_t>(g) * 4U;
                i32 opp3[3] = {7, 7, 7};
                i32 ropp3[3] = {7, 7, 7};
                if (regime == 0) {
                    // Regime A: 1 distinct opp slot (0::3, 1::3, 2::3 across buckets 1..3)
                    opp3[0] = 7;
                    opp3[1] = 7;
                    opp3[2] = 7;
                    ropp3[0] = 7;
                    ropp3[1] = 7;
                    ropp3[2] = 7;
                } else if (regime == 1) {
                    // Regime B: 2 distinct opp slots (top0 splits 0::2, 1::2 across b1 & b3; top1 -> b2)
                    opp3[0] = 3;
                    opp3[1] = 5;
                    opp3[2] = 3;
                    ropp3[0] = 5;
                    ropp3[1] = 3;
                    ropp3[2] = 3;
                } else if (regime == 2) {
                    // Regime C: 3 distinct opp slots (exact 1:1 mapping to buckets 1..3)
                    opp3[0] = 2;
                    opp3[1] = 6;
                    opp3[2] = 9;
                    ropp3[0] = 9;
                    ropp3[1] = 2;
                    ropp3[2] = 6;
                } else {
                    // Regime D: 4 distinct opp slots (triggers n_strag > 0 straggler bucket 255)
                    const int skip0 = (g + cohort) & 3;
                    const int skip1 = (g + cohort + 1) & 3;
                    int k0 = 0;
                    int k1 = 0;
                    for (int s = 0; s < 4; ++s) {
                        if (s != skip0) {
                            opp3[k0++] = kRegD[s];
                        }
                        if (s != skip1) {
                            ropp3[k1++] = kRegD[s];
                        }
                    }
                }
                int oi = 0;
                int roi = 0;
                for (int p = 0; p < 4; ++p) {
                    if (p == h) {
                        seat_slots[base + static_cast<std::size_t>(p)] = -1;
                        hmask[base + static_cast<std::size_t>(p)] = 1U;
                    } else {
                        seat_slots[base + static_cast<std::size_t>(p)] = opp3[oi++];
                        hmask[base + static_cast<std::size_t>(p)] = 0U;
                    }
                    if (p == rh) {
                        repl_slots[base + static_cast<std::size_t>(p)] = -1;
                    } else {
                        repl_slots[base + static_cast<std::size_t>(p)] = ropp3[roi++];
                    }
                }
            }
        };

        std::array<std::vector<i32>, C37> seat_slots37;
        std::array<std::vector<i32>, C37> repl_slots37;
        std::array<std::vector<u8>, C37> hero_mask37;
        for (int c = 0; c < C37; ++c) {
            seat_slots37[static_cast<std::size_t>(c)].assign(bu37 * 4U, -1);
            repl_slots37[static_cast<std::size_t>(c)].assign(bu37 * 4U, -1);
            hero_mask37[static_cast<std::size_t>(c)].assign(bu37 * 4U, 0U);
        }

        std::vector<i32> acts_ext37(bu37, 0);
        std::vector<i32> acts_ch37(bu37, 0);
        std::vector<u8> ref_bid37(bu37, 0U);
        std::vector<i32> ref_ss37(bu37, 0);
        std::vector<u8> fus_bid37(bu37, 0U);
        std::vector<i32> fus_ss37(bu37, 0);
        std::vector<i32> comb_ref37(bu37, -1);
        std::vector<i32> comb_fus37(bu37, -1);

        int split_mm = 0;
        int gids_mm = 0;
        int comb_mm = 0;
        int rk_mm = 0;
        int stats_mm = 0;
        int ovf_mm = 0;
        int exc_mm = 0;
        int seen_regime[4] = {0, 0, 0, 0};
        u32 term_cnt37 = 0U;
        u32 kyoku_cnt37 = 0U;
        u32 ev_trunc_total37 = 0U;
        int n_strag_total37 = 0;

        // Enable adaptive rollout spin during the tight multi-cohort parity loop.
        p_fus.set_rollout_spin_us(200);
        if (p_fus.rollout_spin_us() != 200) {
            ++spin_mm;
        }

        for (int tick = 0; tick < C37 * K37; ++tick) {
            const int c = tick & 1;
            const std::size_t cu = static_cast<std::size_t>(c);
            const int tk = tick >> 1;
            const int regime = (tk >> 2) & 3;
            const bool skip_belief = (c == 1);
            const int rk_slot = c;
            const bool use_ch_local = ((tk & 3) != 3);

            if ((tk & 3) == 0) {
                fill_regime_slots(regime, c, seat_slots37[cu], repl_slots37[cu], hero_mask37[cu]);
            }

            const CohortBuffers& br_pre = p_ref.buffers(c);
            for (int g = 0; g < B37; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                acts_ch37[static_cast<std::size_t>(g)] = pick;
                acts_ext37[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }

            // 2-barrier reference: step_and_encode + bucketize + pack_and_stage_flat_3opp_split
            StepStatsOut ref_st{};
            const int tc_ref = p_ref.step_and_encode(
                c,
                acts_ext37.data(),
                true,
                true,
                true,
                false,
                false,
                true,
                false,
                hero_mask37[cu].data(),
                &ref_st
            );
            const CohortBuffers& br = p_ref.buffers(c);
            u32 manual_ev_trunc = 0U;
            for (int g = 0; g < B37; ++g) {
                if (br.event_lens.ptr[g] >= kMaxEventsV73) {
                    ++manual_ev_trunc;
                }
            }
            const RefRoute37 rr = compute_ref_3opp_route(
                br,
                seat_slots37[cu].data(),
                repl_slots37[cu].data(),
                def_pal37,
                b_caps37,
                ref_bid37,
                ref_ss37
            );
            if (rr.n_distinct >= 1) {
                ++seen_regime[std::min(rr.n_distinct, 4) - 1];
            }
            std::fill(comb_ref37.begin(), comb_ref37.end(), -1);
            const FlatPart4SplitView ref_sp = p_ref.pack_and_stage_flat_3opp_split(
                c,
                ref_bid37.data(),
                kBH37,
                kBO0_37,
                kBO1_37,
                kBO2_37,
                RawKStageSpec{rk_slot, tk, K37, skip_belief},
                comb_ref37.data()
            );

            // 1-barrier fused: step_encode_and_pack_flat_3opp_split
            std::fill(comb_fus37.begin(), comb_fus37.end(), -1);
            std::fill(fus_bid37.begin(), fus_bid37.end(), 99U);
            std::fill(fus_ss37.begin(), fus_ss37.end(), -99);
            StepStatsOut fus_st{};
            StepPack3OppArgs args37{};
            args37.actions_ext = use_ch_local ? acts_ch37.data() : acts_ext37.data();
            args37.seat_opp_slot = seat_slots37[cu].data();
            args37.replacement_seat_opp_slot = repl_slots37[cu].data();
            args37.default_palette = def_pal37;
            args37.b_h = kBH37;
            args37.b_o0 = kBO0_37;
            args37.b_o1 = kBO1_37;
            args37.b_o2 = kBO2_37;
            args37.step_opts = StepEncodeOpts{true, true, true, false, false, true, use_ch_local};
            args37.stage = RawKStageSpec{rk_slot, tk, K37, skip_belief};
            args37.comb_out = comb_fus37.data();
            args37.hero_seat_mask = hero_mask37[cu].data();
            args37.out_stats = &fus_st;
            args37.out_bucket_id_u8 = fus_bid37.data();
            args37.out_seat_slot_i32 = fus_ss37.data();

            const StepPackFlat4SplitResult fus_res =
                p_fus.step_encode_and_pack_flat_3opp_split(c, args37);

            // Bit-exact comparison across all outputs.
            if (fus_res.actual_tc != tc_ref ||
                fus_res.view.fb->last_overflow != ref_sp.fb->last_overflow ||
                fus_res.view.fb->last_overflow != rr.overflow ||
                fus_res.view.fb->last_n_alive != ref_sp.fb->last_n_alive ||
                fus_res.b_slots != rr.b_slots || fus_res.n_strag != rr.n_strag ||
                std::memcmp(fus_res.view.fb->counts.ptr, ref_sp.fb->counts.ptr, 4U * sizeof(i32)) !=
                    0 ||
                fus_res.view.bf16_u16_len != ref_sp.bf16_u16_len ||
                fus_res.view.tail_u32_len != ref_sp.tail_u32_len) {
                ++split_mm;
            } else if (!ref_sp.fb->last_overflow) {
                if (std::memcmp(
                        fus_res.view.bf16_u16,
                        ref_sp.bf16_u16,
                        ref_sp.bf16_u16_len * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        fus_res.view.tail_u32,
                        ref_sp.tail_u32,
                        ref_sp.tail_u32_len * sizeof(u32)
                    ) != 0) {
                    ++split_mm;
                }
                if (comb_fus37 != comb_ref37) {
                    ++comb_mm;
                }
            }

            if (fus_bid37 != ref_bid37 || fus_ss37 != ref_ss37) {
                ++gids_mm;
            }
            for (int k = 0; k < 4; ++k) {
                if (fus_res.view.fb->last_counts[k] != ref_sp.fb->last_counts[k] ||
                    fus_res.view.fb->last_counts[k] != rr.counts[k] ||
                    std::memcmp(
                        fus_res.view.fb->gids[k].ptr,
                        ref_sp.fb->gids[k].ptr,
                        static_cast<std::size_t>(b_caps37[k]) * sizeof(i32)
                    ) != 0) {
                    ++gids_mm;
                }
            }

            u32 ref_u32[kStepStatsExtCount] = {};
            u32 fus_u32[kStepStatsExtCount] = {};
            ref_st.store_to_u32(ref_u32);
            fus_st.store_to_u32(fus_u32);
            if (std::memcmp(ref_u32, fus_u32, sizeof(ref_u32)) != 0 ||
                std::memcmp(ref_u32, p_fus.buffers(c).step_stats_ext_u32.ptr, sizeof(ref_u32)) !=
                    0 ||
                std::memcmp(ref_u32, p_ref.buffers(c).step_stats_ext_u32.ptr, sizeof(ref_u32)) !=
                    0 ||
                std::memcmp(ref_u32, p_fus.buffers(c).step_stats_u32.ptr, 10U * sizeof(u32)) != 0 ||
                fus_st.ev_trunc_cnt != manual_ev_trunc || ref_st.ev_trunc_cnt != manual_ev_trunc) {
                ++stats_mm;
            }

            term_cnt37 += fus_st.term_done;
            kyoku_cnt37 += fus_st.kyoku_done;
            ev_trunc_total37 += fus_st.ev_trunc_cnt;
            n_strag_total37 += fus_res.n_strag;

            // Persist terminal seat replacements within the regime (mirrors trainer.py).
            for (int g = 0; g < B37; ++g) {
                if (br.term_done.ptr[g] != 0U) {
                    const std::size_t base = static_cast<std::size_t>(g) * 4U;
                    for (int p = 0; p < 4; ++p) {
                        const std::size_t idx = base + static_cast<std::size_t>(p);
                        seat_slots37[cu][idx] = repl_slots37[cu][idx];
                        hero_mask37[cu][idx] = (seat_slots37[cu][idx] == -1) ? 1U : 0U;
                    }
                    const i32 saved0 = repl_slots37[cu][base];
                    repl_slots37[cu][base] = repl_slots37[cu][base + 1U];
                    repl_slots37[cu][base + 1U] = repl_slots37[cu][base + 2U];
                    repl_slots37[cu][base + 2U] = repl_slots37[cu][base + 3U];
                    repl_slots37[cu][base + 3U] = saved0;
                }
            }
        }

        // Disable adaptive rollout spin after the loop and verify exact reset to 0.
        p_fus.set_rollout_spin_us(0);
        if (p_fus.rollout_spin_us() != 0) {
            ++spin_mm;
        }

        // Verify staged raw_k buffers (both bf16 prefix & tail_u32 suffix) for full (slot 0)
        // and lean (slot 1) cohorts are 0-byte identical across all 16 ticks (including stragglers).
        const std::size_t rk_split37 = rk_l37.split_tail_u32();
        const std::size_t rk_tail_full37 = rk_l37.total_words - rk_split37;
        const std::size_t rk_tail_lean37 = rk_l37.lean_total_words() - rk_split37;
        if (std::memcmp(
                reinterpret_cast<const u16*>(p_fus.raw_k_buffer(0).flat_u32.ptr),
                reinterpret_cast<const u16*>(p_ref.raw_k_buffer(0).flat_u32.ptr),
                rk_split37 * 2U * sizeof(u16)
            ) != 0 ||
            std::memcmp(
                p_fus.raw_k_buffer(0).flat_u32.ptr + rk_split37,
                p_ref.raw_k_buffer(0).flat_u32.ptr + rk_split37,
                rk_tail_full37 * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                reinterpret_cast<const u16*>(p_fus.raw_k_buffer(1).flat_u32.ptr),
                reinterpret_cast<const u16*>(p_ref.raw_k_buffer(1).flat_u32.ptr),
                rk_split37 * 2U * sizeof(u16)
            ) != 0 ||
            std::memcmp(
                p_fus.raw_k_buffer(1).flat_u32.ptr + rk_split37,
                p_ref.raw_k_buffer(1).flat_u32.ptr + rk_split37,
                rk_tail_lean37 * sizeof(u32)
            ) != 0) {
            ++rk_mm;
        }

        // Edge checks: (a) n_distinct == 0 default_palette preservation, (b) hero-bucket overflow
        // fallback (raw_k slot 2 staged cleanly, comb_out untouched), and (c) exception safety.
        {
            const CohortBuffers& br_pre = p_ref.buffers(0);
            for (int g = 0; g < B37; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                acts_ch37[static_cast<std::size_t>(g)] = pick;
                acts_ext37[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            std::vector<i32> all_hero_slots(bu37 * 4U, -1);
            std::vector<u8> all_hero_mask(bu37 * 4U, 1U);
            const int tc_ref_z = p_ref.step_and_encode(
                0,
                acts_ext37.data(),
                true,
                true,
                true,
                false,
                false,
                true,
                false,
                all_hero_mask.data(),
                nullptr
            );
            const int caps_z[4] = {B37, 8, 8, 8};
            const RefRoute37 rr_z = compute_ref_3opp_route(
                p_ref.buffers(0),
                all_hero_slots.data(),
                nullptr,
                def_pal37,
                caps_z,
                ref_bid37,
                ref_ss37
            );
            std::fill(comb_ref37.begin(), comb_ref37.end(), -1);
            const FlatPart4SplitView ref_sp_z = p_ref.pack_and_stage_flat_3opp_split(
                0,
                ref_bid37.data(),
                B37,
                8,
                8,
                8,
                RawKStageSpec{},
                comb_ref37.data()
            );
            std::fill(comb_fus37.begin(), comb_fus37.end(), -1);
            StepPack3OppArgs args_z{};
            args_z.actions_ext = acts_ch37.data();
            args_z.seat_opp_slot = all_hero_slots.data();
            args_z.default_palette = def_pal37;
            args_z.b_h = B37;
            args_z.b_o0 = 8;
            args_z.b_o1 = 8;
            args_z.b_o2 = 8;
            args_z.step_opts = StepEncodeOpts{true, true, true, false, false, true, true};
            args_z.comb_out = comb_fus37.data();
            args_z.hero_seat_mask = all_hero_mask.data();
            args_z.out_bucket_id_u8 = fus_bid37.data();
            args_z.out_seat_slot_i32 = fus_ss37.data();
            const StepPackFlat4SplitResult fus_z =
                p_fus.step_encode_and_pack_flat_3opp_split(0, args_z);
            if (fus_z.actual_tc != tc_ref_z || fus_z.view.fb->last_overflow ||
                fus_z.b_slots != def_pal37 || fus_z.n_strag != 0 || rr_z.n_distinct != 0 ||
                fus_z.view.fb->last_counts[0] != B37 || fus_bid37 != ref_bid37 ||
                fus_ss37 != ref_ss37 || comb_fus37 != comb_ref37 ||
                std::memcmp(
                    fus_z.view.bf16_u16,
                    ref_sp_z.bf16_u16,
                    ref_sp_z.bf16_u16_len * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    fus_z.view.tail_u32,
                    ref_sp_z.tail_u32,
                    ref_sp_z.tail_u32_len * sizeof(u32)
                ) != 0) {
                ++ovf_mm;
            }

            // Hero-bucket overflow check (b_h = 4) with raw_k slot 2 staged cleanly.
            const CohortBuffers& br_ovf = p_ref.buffers(0);
            for (int g = 0; g < B37; ++g) {
                const int lc = std::min(br_ovf.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                acts_ch37[static_cast<std::size_t>(g)] = pick;
                acts_ext37[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_ovf.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const int tc_ref_ovf =
                p_ref.step_and_encode(0, acts_ext37.data(), true, true, true, false, false, true);
            const int caps_ovf[4] = {4, 16, 16, 16};
            const RefRoute37 rr_ovf = compute_ref_3opp_route(
                p_ref.buffers(0),
                seat_slots37[0].data(),
                repl_slots37[0].data(),
                def_pal37,
                caps_ovf,
                ref_bid37,
                ref_ss37
            );
            const FlatPart4SplitView ref_sp_ovf = p_ref.pack_and_stage_flat_3opp_split(
                0,
                ref_bid37.data(),
                4,
                16,
                16,
                16,
                RawKStageSpec{2, 0, K37, false},
                nullptr
            );
            std::fill(comb_fus37.begin(), comb_fus37.end(), -77);
            StepPack3OppArgs args_ovf{};
            args_ovf.actions_ext = acts_ch37.data();
            args_ovf.seat_opp_slot = seat_slots37[0].data();
            args_ovf.replacement_seat_opp_slot = repl_slots37[0].data();
            args_ovf.default_palette = def_pal37;
            args_ovf.b_h = 4;
            args_ovf.b_o0 = 16;
            args_ovf.b_o1 = 16;
            args_ovf.b_o2 = 16;
            args_ovf.step_opts = StepEncodeOpts{true, true, true, false, false, true, true};
            args_ovf.stage = RawKStageSpec{2, 0, K37, false};
            args_ovf.comb_out = comb_fus37.data();
            args_ovf.hero_seat_mask = hero_mask37[0].data();
            args_ovf.out_bucket_id_u8 = fus_bid37.data();
            args_ovf.out_seat_slot_i32 = fus_ss37.data();
            const StepPackFlat4SplitResult fus_ovf =
                p_fus.step_encode_and_pack_flat_3opp_split(0, args_ovf);
            bool comb_untouched = true;
            for (i32 v : comb_fus37) {
                if (v != -77) {
                    comb_untouched = false;
                    break;
                }
            }
            if (fus_ovf.actual_tc != tc_ref_ovf || !fus_ovf.view.fb->last_overflow ||
                !ref_sp_ovf.fb->last_overflow || fus_ovf.b_slots != rr_ovf.b_slots ||
                fus_ovf.n_strag != rr_ovf.n_strag || fus_bid37 != ref_bid37 ||
                fus_ss37 != ref_ss37 || !comb_untouched ||
                std::memcmp(
                    fus_ovf.view.fb->counts.ptr,
                    ref_sp_ovf.fb->counts.ptr,
                    4U * sizeof(i32)
                ) != 0 ||
                std::memcmp(
                    p_fus.raw_k_buffer(2).flat_u32.ptr,
                    p_ref.raw_k_buffer(2).flat_u32.ptr,
                    rk_l37.total_words * sizeof(u32)
                ) != 0) {
                ++ovf_mm;
            }

            // Exception safety: null args & OOB ch_local on 2-phase 3-opp barrier (0 deadlock).
            StepPack3OppArgs bad_null_act{};
            bad_null_act.seat_opp_slot = seat_slots37[0].data();
            const bool threw_null_act = expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_3opp_split(0, bad_null_act);
                },
                "TEST 37 3-opp null actions_ext"
            );
            StepPack3OppArgs bad_null_slot{};
            bad_null_slot.actions_ext = acts_ch37.data();
            const bool threw_null_slot = expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_3opp_split(0, bad_null_slot);
                },
                "TEST 37 3-opp null seat_opp_slot"
            );
            std::vector<i32> bad_ch37(bu37, 0);
            bad_ch37[73] = 32;
            StepPack3OppArgs bad_oob{};
            bad_oob.actions_ext = bad_ch37.data();
            bad_oob.seat_opp_slot = seat_slots37[0].data();
            bad_oob.replacement_seat_opp_slot = repl_slots37[0].data();
            bad_oob.default_palette = def_pal37;
            bad_oob.b_h = kBH37;
            bad_oob.b_o0 = kBO0_37;
            bad_oob.b_o1 = kBO1_37;
            bad_oob.b_o2 = kBO2_37;
            bad_oob.step_opts = StepEncodeOpts{true, true, true, false, false, true, true};
            bad_oob.hero_seat_mask = hero_mask37[0].data();
            const bool threw_oob = expect_throws<std::out_of_range>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_3opp_split(0, bad_oob);
                },
                "TEST 37 3-opp OOB ch_local exception safety"
            );
            std::vector<i32> ok_ch37(bu37, 0);
            StepPack3OppArgs ok_after = bad_oob;
            ok_after.actions_ext = ok_ch37.data();
            const StepPackFlat4SplitResult after_res =
                p_fus.step_encode_and_pack_flat_3opp_split(0, ok_after);
            if (!threw_null_act || !threw_null_slot || !threw_oob || after_res.actual_tc <= 0) {
                ++exc_mm;
            }
        }

        std::printf(
            "[TEST 37] Wave-64A 1-barrier 3-opp split & rollout_spin_us OK: "
            "split_mm=%d gids_mm=%d comb_mm=%d rk_mm=%d stats_mm=%d spin_mm=%d "
            "ovf_mm=%d exc_mm=%d regimes=(%d,%d,%d,%d) kyoku=%u term=%u "
            "n_strag=%d ev_trunc=%u\n",
            split_mm,
            gids_mm,
            comb_mm,
            rk_mm,
            stats_mm,
            spin_mm,
            ovf_mm,
            exc_mm,
            seen_regime[0],
            seen_regime[1],
            seen_regime[2],
            seen_regime[3],
            kyoku_cnt37,
            term_cnt37,
            n_strag_total37,
            ev_trunc_total37
        );
        if (split_mm != 0 || gids_mm != 0 || comb_mm != 0 || rk_mm != 0 || stats_mm != 0 ||
            spin_mm != 0 || ovf_mm != 0 || exc_mm != 0 || seen_regime[0] == 0 ||
            seen_regime[1] == 0 || seen_regime[2] == 0 || seen_regime[3] == 0 || term_cnt37 == 0U ||
            n_strag_total37 == 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 37 Wave-64A 3-opp check failed! "
                "split=%d gids=%d comb=%d rk=%d stats=%d spin=%d ovf=%d exc=%d "
                "regimes=(%d,%d,%d,%d) term=%u n_strag=%d\n",
                split_mm,
                gids_mm,
                comb_mm,
                rk_mm,
                stats_mm,
                spin_mm,
                ovf_mm,
                exc_mm,
                seen_regime[0],
                seen_regime[1],
                seen_regime[2],
                seen_regime[3],
                term_cnt37,
                n_strag_total37
            );
            return 1;
        }
    }

    if (!test_ext_eval_mixed_seat_patterns(tables_dir)) {
        return 1;
    }
    if (!test_ext_eval_hanchan_snap_exact_resume(tables_dir)) {
        return 1;
    }
    if (!test_search_slot_leaf_util4_invariants(tables_dir)) {
        return 1;
    }
    if (!test_step_defaults_and_scaled_threads_parity(tables_dir)) {
        return 1;
    }
    if (!test_wave143a_fix_c_primitives(tables_dir)) {
        return 1;
    }
    if (!test_wave145d_packed_tok_pub_wiring(tables_dir)) {
        return 1;
    }
    if (!test_wave146f_packed_tv_bridge(tables_dir)) {
        return 1;
    }

    std::printf("ALL MAHCU TPU HOST TESTS PASSED!\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", ex.what());
    return 1;
}
