#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_nwm_b2_cal_and_batch_conservation(const std::string& tables_dir) {
    // Part 25a: Lean Theorems #2-#6: 4-wait ready hand q = [0.25, 0.25, 0.25, 0.25].
    // NWM sum recovers exact p_tenpai == 1.0F (and normalized conditional waits summing to 1.0F,
    // skipping calibrate_b2_prob bias), whereas legacy noisy-OR yields 1 - 0.75^4 == 0.68359375F.
    {
        float q4[34] = {};
        q4[1] = 0.25F;
        q4[4] = 0.25F;
        q4[7] = 0.25F;
        q4[12] = 0.25F;

        float cal_nwm[34] = {};
        const float p_nwm = belief_detail::compute_b2_cal_row(q4, 0.0F, cal_nwm, true);
        float sum_nwm = 0.0F;
        for (int f = 0; f < 34; ++f) {
            sum_nwm += cal_nwm[f];
        }
        if (!approx(p_nwm, 1.0F, 1.0e-6F) || !approx(sum_nwm, 1.0F, 1.0e-6F) ||
            !approx(cal_nwm[1], 0.25F, 1.0e-6F) || !approx(cal_nwm[4], 0.25F, 1.0e-6F) ||
            !approx(cal_nwm[7], 0.25F, 1.0e-6F) || !approx(cal_nwm[12], 0.25F, 1.0e-6F)) {
            std::fprintf(stderr, "FAIL[25a]: NWM 4-wait p_tenpai=%.6f sum=%.6f\n", p_nwm, sum_nwm);
            return false;
        }

        // NWM skips calibrate_b2_prob bias even when a non-zero legacy bias is passed.
        float cal_nwm_bias[34] = {};
        const float p_nwm_bias =
            belief_detail::compute_b2_cal_row(q4, -1.38629436F, cal_nwm_bias, true);
        if (!approx(p_nwm_bias, 1.0F, 1.0e-6F) ||
            std::memcmp(cal_nwm, cal_nwm_bias, sizeof(cal_nwm)) != 0) {
            std::fprintf(stderr, "FAIL[25a]: NWM did not skip calibrate_b2_prob bias\n");
            return false;
        }

        // Partial readiness q = [0.10, 0.20] -> p_tenpai == 0.30F, conditional [1/3, 2/3].
        float q_part[34] = {};
        q_part[2] = 0.10F;
        q_part[5] = 0.20F;
        float cal_part[34] = {};
        const float p_part = belief_detail::compute_b2_cal_row(q_part, 0.0F, cal_part, true);
        if (!approx(p_part, 0.30F, 1.0e-6F) || !approx(cal_part[2], 1.0F / 3.0F, 1.0e-5F) ||
            !approx(cal_part[5], 2.0F / 3.0F, 1.0e-5F)) {
            std::fprintf(
                stderr,
                "FAIL[25a]: NWM partial readiness p=%.6f c2=%.6f c5=%.6f\n",
                p_part,
                cal_part[2],
                cal_part[5]
            );
            return false;
        }

        // Legacy b2_is_nwm=false exhibits Weierstrass underestimation 1 - 0.75^4 == 0.68359375F
        // and stays bit-exact identical to the 3-argument default call.
        float cal_leg[34] = {};
        float cal_def[34] = {};
        const float p_leg = belief_detail::compute_b2_cal_row(q4, 0.0F, cal_leg, false);
        const float p_def = belief_detail::compute_b2_cal_row(q4, 0.0F, cal_def);
        const float expected_weier = 1.0F - 0.75F * 0.75F * 0.75F * 0.75F;
        if (!approx(p_leg, expected_weier, 1.0e-6F) || p_leg != p_def ||
            std::memcmp(cal_leg, cal_def, sizeof(cal_leg)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[25a]: legacy noisy-OR mismatch got=%.6f exp=%.6f\n",
                p_leg,
                expected_weier
            );
            return false;
        }
    }

    // Part 25b & 25c: 0-byte legacy parity for b2_is_nwm=false + full 37-tile & red-5
    // conservation for b2_is_nwm=true in sample_conserved_worlds_b1_b2_batch, plus direct
    // non-Riichi NWM p_tenpai checks (no <0.08F hard-skip, no m>=3 prior table override).
    BeliefSearchPool sp(tables_dir, 64, 4);
    const Tables& tb = sp.tables();
    const RuleConfig& rules = sp.rules();

    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20262501ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int step = 0; step < 36; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            step_acts[static_cast<std::size_t>(g)] = (lc > 0) ? aids[(step + g) % lc] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    std::vector<State> roots;
    for (int g = 0; g < 16 && roots.size() < 4U; ++g) {
        const State& st = pool.state(0, g);
        if (!st.terminated && st.round.target < 0) {
            roots.push_back(st);
        }
    }
    if (roots.size() < 4U) {
        std::fprintf(stderr, "FAIL[25b]: collected only %zu roots\n", roots.size());
        return false;
    }

    const int G = static_cast<int>(roots.size());
    constexpr int K = 32;
    std::vector<float> b1_g(static_cast<std::size_t>(G) * 148U, 0.25F);
    std::vector<float> b2_nwm(static_cast<std::size_t>(G) * 102U, 0.0F);
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        for (int o = 0; o < 3; ++o) {
            float* row = b2_nwm.data() + gu * 102U + static_cast<std::size_t>(o) * 34U;
            // Normalized 4-wait NWM mass summing to 0.80F (<= 1.0F).
            row[(g * 3 + o * 5 + 1) % 34] = 0.20F;
            row[(g * 3 + o * 5 + 4) % 34] = 0.20F;
            row[(g * 3 + o * 5 + 7) % 34] = 0.20F;
            row[(g * 3 + o * 5 + 13) % 34] = 0.20F;
        }
    }

    SampleWorldsBatchOpts opts_def{};
    opts_def.seed = 0x25B0001ULL;
    opts_def.defensive_count = 4;
    opts_def.b2_logit_bias = -1.38629436F;
    const SampleWorldsBatchResult res_def = sample_conserved_worlds_b1_b2_batch(
        sp,
        roots.data(),
        G,
        b1_g.data(),
        b2_nwm.data(),
        K,
        opts_def
    );

    SampleWorldsBatchOpts opts_false = opts_def;
    opts_false.b2_is_nwm = false;
    const SampleWorldsBatchResult res_false = sample_conserved_worlds_b1_b2_batch(
        sp,
        roots.data(),
        G,
        b1_g.data(),
        b2_nwm.data(),
        K,
        opts_false,
        nullptr,
        false,
        false
    );
    const std::size_t w_bytes = static_cast<std::size_t>(G) * static_cast<std::size_t>(K) * 148U;
    const std::size_t gk_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    if (res_def.raw_riichi_invalid != res_false.raw_riichi_invalid ||
        std::memcmp(res_def.worlds_4x37.ptr, res_false.worlds_4x37.ptr, w_bytes) != 0 ||
        std::memcmp(res_def.world_valid.ptr, res_false.world_valid.ptr, gk_u) != 0 ||
        std::memcmp(res_def.log_lik_delta.ptr, res_false.log_lik_delta.ptr, gk_u * sizeof(float)) !=
            0) {
        std::fprintf(stderr, "FAIL[25b]: b2_is_nwm=false drifted from legacy output\n");
        return false;
    }

    for (bool use_con : {false, true}) {
        SampleWorldsBatchOpts opts_nwm = opts_def;
        opts_nwm.b2_logit_bias = 0.0F;
        opts_nwm.constructive_tenpai = use_con;
        opts_nwm.b2_is_nwm = true;
        const SampleWorldsBatchResult res_nwm = sample_conserved_worlds_b1_b2_batch(
            sp,
            roots.data(),
            G,
            b1_g.data(),
            b2_nwm.data(),
            K,
            opts_nwm
        );
        for (int g = 0; g < G; ++g) {
            int exp_u[37];
            int exp_z[4];
            for (int t = 0; t < 37; ++t) {
                exp_u[t] = res_nwm.unseen_37.ptr[g * 37 + t];
            }
            for (int z = 0; z < 4; ++z) {
                exp_z[z] = res_nwm.zone_sz.ptr[g * 4 + z];
            }
            for (int k = 0; k < K; ++k) {
                u8 w4[4][37];
                std::memcpy(
                    w4,
                    res_nwm.worlds_4x37.ptr + static_cast<std::size_t>(g * K + k) * 148U,
                    148U
                );
                if (!belief_detail::check_world_conserved(w4, exp_u, exp_z)) {
                    std::fprintf(
                        stderr,
                        "FAIL[25c]: NWM batch conservation failed con=%d g=%d k=%d\n",
                        use_con ? 1 : 0,
                        g,
                        k
                    );
                    return false;
                }
            }
        }
    }

    // Verify NWM removes the <0.08F hard-skip on non-Riichi 0-meld seats AND respects p_tenpai
    // directly at m>=3 (instead of forcing the hand-coded >=0.68 prior table).
    {
        belief_detail::BeliefGameMeta meta_low{};
        belief_detail::build_belief_game_meta(roots[0], rules, nullptr, b1_g.data(), meta_low);
        meta_low.riichi_mask = 0;
        meta_low.opp_melds[0] = 0;
        meta_low.opp_disc_cnt[0] = 3;
        meta_low.genb[0] = 0ULL;

        float b2_low[3 * 34] = {};
        b2_low[0] = 0.05F;  // < 0.08F legacy hard-skip threshold!
        int found_kw = -1;
        for (int kw = 0; kw < 256; ++kw) {
            if (belief_detail::non_riichi_tenpai_u01(0x25C001ULL, kw, 0) < 0.05F) {
                found_kw = kw;
                break;
            }
        }
        if (found_kw < 0) {
            std::fprintf(stderr, "FAIL[25c]: could not find u01 < 0.05 draw\n");
            return false;
        }
        u8 w_nwm[4][37] = {};
        u8 w_leg[4][37] = {};
        i8 sw_nwm[3] = {-1, -1, -1};
        i8 sw_leg[3] = {-1, -1, -1};
        belief_detail::sample_one_conserved_world_raw(
            meta_low,
            b1_g.data(),
            b2_low,
            0x25C001ULL,
            found_kw,
            false,
            1.0F,
            0.0F,
            w_nwm,
            sw_nwm,
            &tb,
            false,
            true
        );
        belief_detail::sample_one_conserved_world_raw(
            meta_low,
            b1_g.data(),
            b2_low,
            0x25C001ULL,
            found_kw,
            false,
            1.0F,
            0.0F,
            w_leg,
            sw_leg,
            &tb,
            false,
            false
        );
        if (sw_nwm[0] != 0 || sw_leg[0] != -1 ||
            !belief_detail::check_world_conserved(w_nwm, meta_low.unseen_37, meta_low.zone_sz)) {
            std::fprintf(
                stderr,
                "FAIL[25c]: NWM <0.08F skip check failed (nwm=%d leg=%d)\n",
                static_cast<int>(sw_nwm[0]),
                static_cast<int>(sw_leg[0])
            );
            return false;
        }

        // m>=3 with NWM p_tenpai=0.0F must NOT force tenpai via the legacy >=0.68 table.
        belief_detail::BeliefGameMeta meta_m3 = meta_low;
        meta_m3.opp_melds[0] = 3;
        meta_m3.opp_disc_cnt[0] = 12;
        float b2_zero[3 * 34] = {};
        u8 w_m3_nwm[4][37] = {};
        i8 sw_m3_nwm[3] = {-1, -1, -1};
        belief_detail::sample_one_conserved_world_raw(
            meta_m3,
            b1_g.data(),
            b2_zero,
            0x25C002ULL,
            0,
            false,
            1.0F,
            0.0F,
            w_m3_nwm,
            sw_m3_nwm,
            &tb,
            false,
            true
        );
        if (sw_m3_nwm[0] != -1) {
            std::fprintf(
                stderr,
                "FAIL[25c]: NWM m>=3 with p_tenpai=0 unexpectedly seeded wait=%d\n",
                static_cast<int>(sw_m3_nwm[0])
            );
            return false;
        }
    }

    std::printf(
        "[TEST 25] NWM b2_is_nwm exact sum (1.0 vs Weierstrass 0.6836), 0-byte legacy parity, "
        "37-tile/red-5 batch conservation, and direct non-Riichi p_tenpai OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
