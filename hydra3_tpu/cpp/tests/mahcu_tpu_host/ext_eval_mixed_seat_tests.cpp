#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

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

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
