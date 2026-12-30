#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave14_sinkhorn_and_last_copy(const Tables& tb) {
    // Part 26b: 13D P1-1 + P2-1 gauge-invariant wb1 Sinkhorn fixed-point & 12-iter convergence,
    // plus 13D P1-2 zero +ln(2) 5m bias in repair_riichi_world_swar.
    {
        int ru[37];
        int ru_sum = 0;
        for (int t = 0; t < 37; ++t) {
            ru[t] = (t < 24) ? 3 : ((t < 34) ? 2 : 1);
            ru_sum += ru[t];
        }
        ru[0] += 98 - ru_sum;  // sum == 98 == 13 + 13 + 13 + 59
        const int rc[4] = {13, 13, 13, 59};
        float p_sk[4][37];
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                const u64 h = splitmix64(0x26B001ULL + static_cast<u64>(z * 37 + t));
                const float lg =
                    (static_cast<float>((h >> 40U) & 0xFFFFFFU) * (1.0F / 16777216.0F) - 0.5F) *
                    4.0F;
                p_sk[z][t] = std::exp(lg);
            }
        }
        // Converge reference joint matrix P_sk with 100 iterations.
        for (int it = 0; it < 100; ++it) {
            for (int t = 0; t < 37; ++t) {
                const float cs = p_sk[0][t] + p_sk[1][t] + p_sk[2][t] + p_sk[3][t];
                const float sc = static_cast<float>(ru[t]) / cs;
                for (int z = 0; z < 4; ++z) {
                    p_sk[z][t] *= sc;
                }
            }
            for (int z = 0; z < 4; ++z) {
                float rs = 0.0F;
                for (int t = 0; t < 37; ++t) {
                    rs += p_sk[z][t];
                }
                const float sc = static_cast<float>(rc[z]) / rs;
                for (int t = 0; t < 37; ++t) {
                    p_sk[z][t] *= sc;
                }
            }
        }
        float b1_zt[4][37];
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                b1_zt[z][t] = p_sk[z][t] / static_cast<float>(ru[t]);
            }
        }
        float q[4][37];
        belief_detail::sinkhorn_6_4x37(ru, rc, b1_zt, q);
        float max_fp_err = 0.0F;
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                max_fp_err = std::max(max_fp_err, std::fabs(q[z][t] - p_sk[z][t]));
            }
        }
        if (max_fp_err > 1.0e-4F) {
            std::fprintf(stderr, "FAIL[26b]: Sinkhorn fixed-point err=%.3e\n", max_fp_err);
            return false;
        }
        // Remove a 13-tile constructive Riichi hand from zone 0 and verify 12-iter convergence.
        int ru2[37];
        std::memcpy(ru2, ru, sizeof(ru2));
        int left = 13;
        for (int t = 0; t < 37 && left > 0; ++t) {
            const int take = std::min(left, std::min(ru2[t], 2));
            ru2[t] -= take;
            left -= take;
        }
        const int rc2[4] = {0, 13, 13, 59};
        float q2[4][37];
        belief_detail::sinkhorn_6_4x37(ru2, rc2, b1_zt, q2);
        float max_col_err = 0.0F;
        float max_row_err = 0.0F;
        for (int t = 0; t < 37; ++t) {
            const float cs = q2[0][t] + q2[1][t] + q2[2][t] + q2[3][t];
            max_col_err = std::max(max_col_err, std::fabs(cs - static_cast<float>(ru2[t])));
        }
        for (int z = 0; z < 4; ++z) {
            float rs = 0.0F;
            for (int t = 0; t < 37; ++t) {
                rs += q2[z][t];
            }
            max_row_err = std::max(max_row_err, std::fabs(rs - static_cast<float>(rc2[z])));
        }
        if (max_col_err >= 5.0e-4F || max_row_err >= 5.0e-4F) {
            std::fprintf(
                stderr,
                "FAIL[26b]: 12-iter Sinkhorn residual col=%.3e row=%.3e\n",
                max_col_err,
                max_row_err
            );
            return false;
        }

        // Verify sample_one_conserved_world_raw preserves gauge-invariant p(z|t) without /rc[z].
        belief_detail::BeliefGameMeta meta_sk{};
        std::memcpy(meta_sk.unseen_37, ru, sizeof(ru));
        std::memcpy(meta_sk.zone_sz, rc, sizeof(rc));
        float b1_flat[4 * 37];
        std::memcpy(b1_flat, b1_zt, sizeof(b1_flat));
        int t_best = 0;
        float best_p0 = -1.0F;
        for (int t = 0; t < 37; ++t) {
            if (ru[t] >= 2 && b1_zt[0][t] > best_p0) {
                best_p0 = b1_zt[0][t];
                t_best = t;
            }
        }
        double emp_z0 = 0.0;
        constexpr int kNSamp = 256;
        for (int kw = 0; kw < kNSamp; ++kw) {
            u8 ws[4][37] = {};
            belief_detail::sample_one_conserved_world_raw(
                meta_sk,
                b1_flat,
                nullptr,
                0x26B777ULL,
                kw,
                false,
                1.0F,
                0.0F,
                ws
            );
            if (!belief_detail::check_world_conserved(ws, ru, rc)) {
                std::fprintf(stderr, "FAIL[26b]: sample_one_conserved_world_raw conservation\n");
                return false;
            }
            emp_z0 += static_cast<double>(ws[0][t_best]);
        }
        const double mean_z0 = emp_z0 / static_cast<double>(kNSamp);
        const double exp_z0 = static_cast<double>(p_sk[0][t_best]);
        if (std::fabs(mean_z0 - exp_z0) > 0.35) {
            std::fprintf(
                stderr,
                "FAIL[26b]: gauge-invariant wb1 empirical drift mean=%.3f exp=%.3f (t=%d)\n",
                mean_z0,
                exp_z0,
                t_best
            );
            return false;
        }

        // Verify repair_riichi_world_swar has zero +ln(2) bias toward 5m (black+red) vs 3s.
        u8 w4_sym[4][37] = {};
        // 1-shanten hand: 123p + 789p + East x2 + 4m 6m (needs 5m=4) + 2s 4s (needs 3s=20) + Haku.
        const int h_sym[13] = {9, 10, 11, 15, 16, 17, 27, 27, 3, 5, 19, 21, 31};
        for (int t : h_sym) {
            ++w4_sym[0][t];
        }
        // Wall holds 2x black 5m (4) + 1x red 5m (34) == 3 copies, AND 3x 3s (20) == 3 copies.
        w4_sym[3][4] = 2U;
        w4_sym[3][34] = 1U;
        w4_sym[3][20] = 3U;
        float b1_sym[4 * 37];
        std::fill_n(b1_sym, 4 * 37, 0.05F);
        b1_sym[4] = 0.20F;
        b1_sym[34] = 0.20F;
        b1_sym[20] = 0.20F;
        const u64 genb0[3] = {0ULL, 0ULL, 0ULL};
        int cnt_5m = 0;
        int cnt_3s = 0;
        for (int kw = 0; kw < 200; ++kw) {
            u8 w4_cur[4][37];
            std::memcpy(w4_cur, w4_sym, sizeof(w4_cur));
            if (!belief_detail::repair_riichi_world_swar(
                    tb,
                    w4_cur,
                    1,
                    genb0,
                    0x26B999ULL,
                    kw,
                    b1_sym,
                    nullptr,
                    1.0F,
                    0.0F
                )) {
                std::fprintf(stderr, "FAIL[26b-5m]: repair_riichi_world_swar failed kw=%d\n", kw);
                return false;
            }
            const int has_5m = static_cast<int>(w4_cur[0][4]) + static_cast<int>(w4_cur[0][34]);
            const int has_3s = static_cast<int>(w4_cur[0][20]);
            cnt_5m += (has_5m > 0) ? 1 : 0;
            cnt_3s += (has_3s > 0) ? 1 : 0;
        }
        if (cnt_5m < 70 || cnt_5m > 130 || cnt_5m + cnt_3s != 200) {
            std::fprintf(
                stderr,
                "FAIL[26b-5m]: +ln(2) 5m bias detected (5m=%d 3s=%d / 200)\n",
                cnt_5m,
                cnt_3s
            );
            return false;
        }
    }

    // Part 26c: Wave-12A constructive tenpai must NOT apply 10x penalty when cf == 0.
    {
        int ru_base[37] = {};
        for (int f = 0; f < 34; ++f) {
            ru_base[f] = 3;
        }
        ru_base[3] = 0;  // Hero holds all 4 copies of 4m -> cf == 0, ryanmen 23m/56m feasible!
        float wb1_u[37];
        std::fill_n(wb1_u, 37, 1.0F);
        float wp[34] = {};
        wp[3] = 0.5F;  // 4m (cf == 0)
        wp[12] = 0.5F;  // 4p (cf == 3)
        int cnt_4m = 0;
        int cnt_ok = 0;
        u64 rng = 0x26C123456789ULL;
        for (int i = 0; i < 300; ++i) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_base, sizeof(ru_loc));
            u8 w_o[37] = {};
            int wf = -1;
            if (belief_detail::sample_constructive_tenpai_hand(
                    &tb,
                    13,
                    0ULL,
                    wb1_u,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    wf
                )) {
                ++cnt_ok;
                if (wf == 3) {
                    ++cnt_4m;
                }
            }
        }
        if (cnt_ok < 270 || cnt_4m < 105) {
            std::fprintf(
                stderr,
                "FAIL[26c]: constructive last-copy 4m downweighted (4m=%d / ok=%d)\n",
                cnt_4m,
                cnt_ok
            );
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
