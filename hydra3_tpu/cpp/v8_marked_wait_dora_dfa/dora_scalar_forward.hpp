#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail_v8_mwd {

// Non-owning view of unrescaled 4-dora forward buffers exported by MarkedDoraWorkspace
// (when delta_red == 0) so MarkedWaitPartitionWorkspace can recover exact scalar forward
// buffers via d=0..3 marginalization with zero duplicate suit/Pair-DAG forward passes.
struct DoraScalarForwardExport {
    bool valid = false;
    int rc_o = 0;
    bool include_copy_mult = true;
    u64 genbutsu_mask = 0ULL;
    u64 req_eff_mask = 0ULL;
    double log_scale_base = 0.0;
    const TargetPairDag* external_dags = nullptr;
    int n_target = 0;
    bool nontarget_uses_fast[4] = {};
    std::array<u8, kTileFaces> avail_clamped{};
    std::array<double, kTileFaces> theta{};
    const u8* eff_cap = nullptr;
    const double (*w0)[5] = nullptr;
    const double (*w1)[5] = nullptr;
    const DoraVec* nontarget_f[4] = {};
    const DoraVec* target_fwd_dora[4] = {};
    u32 target_n_states[4] = {};
};

inline constexpr std::size_t kGroupDpStride =
    static_cast<std::size_t>(kMarkedNumLiveAgg) * static_cast<std::size_t>(kMaxConcealed + 1);

// Evaluates the 4-group Standard U Chiitoitsu inter-group DP from 4 per-group terminal slices.
inline double eval_group_dp_from_terms(
    const MarkedGenbutsuAutomaton& aut,
    const double* const z_terms[4],
    int rc_o,
    bool allow_chii,
    double* out_group_dp
) noexcept {
    constexpr std::size_t kTCols = static_cast<std::size_t>(kMaxConcealed + 1);
    auto gdp_at = [&](int g, int agg, int t) noexcept -> double& {
        return out_group_dp
            [static_cast<std::size_t>(g) * kGroupDpStride + static_cast<std::size_t>(agg) * kTCols +
             static_cast<std::size_t>(t)];
    };
    std::memset(out_group_dp, 0, sizeof(double) * 5U * kGroupDpStride);
    const int cmode = allow_chii ? 1 : 0;
    gdp_at(0, allow_chii ? 0 : 3, 0) = 1.0;

    for (int g = 0; g < 4; ++g) {
        const double* const z_g = z_terms[g];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o]
                                  : aut.honor().layer_tot_end[kHonorFaces][rc_o];

        u8 active_q[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > 0.0) {
                active_q[n_active++] = static_cast<u8>(q);
            }
        }
        if (n_active == 0U) {
            return 0.0;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o; ++t) {
                const double base = gdp_at(g, static_cast<int>(agg), t);
                if (base == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kMarkedAggBothDead) {
                        gdp_at(g + 1, static_cast<int>(nagg), nt) += base * z_g[q];
                    }
                }
            }
        }
    }

    double z_sc = 0.0;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii)) {
            z_sc += gdp_at(4, static_cast<int>(agg), rc_o);
        }
    }
    return z_sc;
}

// Fast 2-row ping-pong version of eval_group_dp_from_terms when intermediate layers are not needed.
inline double eval_group_dp_scalar_only(
    const MarkedGenbutsuAutomaton& aut,
    const double* const z_terms[4],
    int rc_o,
    bool allow_chii
) noexcept {
    double dp[2][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
    const int cmode = allow_chii ? 1 : 0;
    dp[0][allow_chii ? 0U : 3U][0] = 1.0;

    for (int g = 0; g < 4; ++g) {
        const auto cur = static_cast<std::size_t>(g & 1);
        const auto nxt = static_cast<std::size_t>((g + 1) & 1);
        std::memset(dp[nxt], 0, sizeof(dp[nxt]));

        const double* const z_g = z_terms[g];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o]
                                  : aut.honor().layer_tot_end[kHonorFaces][rc_o];

        u8 active_q[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > 0.0) {
                active_q[n_active++] = static_cast<u8>(q);
            }
        }
        if (n_active == 0U) {
            return 0.0;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o; ++t) {
                const double base = dp[cur][agg][t];
                if (base == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kMarkedAggBothDead) {
                        dp[nxt][nagg][nt] += base * z_g[q];
                    }
                }
            }
        }
    }

    double z_sc = 0.0;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii)) {
            z_sc += dp[0][agg][rc_o];
        }
    }
    return z_sc;
}

// Computes exact Kokushi weights for all 157 shapes under base genbutsu mask G.
inline double compute_kokushi_weights_base(
    const u8 eff_cap[kTileFaces],
    const double b_pow[kTileFaces][5],
    u64 g_mask,
    double out_koku_w[kKokushiShapes]
) noexcept {
    std::memset(out_koku_w, 0, sizeof(double) * kKokushiShapes);
    int zero_cnt = 0;
    int missing_idx = -1;
    double w1[13] = {};
    for (int i = 0; i < 13; ++i) {
        const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
        if (eff_cap[f] == 0U || b_pow[f][1] <= 0.0) {
            ++zero_cnt;
            missing_idx = i;
        } else {
            w1[i] = b_pow[f][1];
        }
    }
    if (zero_cnt >= 2) {
        return 0.0;
    }

    double total = 0.0;
    if (zero_cnt == 1) {
        const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(missing_idx)];
        if (((g_mask >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
            return 0.0;
        }
        double pref[14];
        double suff[14];
        pref[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref[i + 1] = pref[i] * ((i == missing_idx) ? 1.0 : w1[i]);
        }
        suff[13] = 1.0;
        for (int i = 12; i >= 0; --i) {
            suff[i] = suff[i + 1] * ((i == missing_idx) ? 1.0 : w1[i]);
        }
        for (int p = 0; p < 13; ++p) {
            if (p == missing_idx) {
                continue;
            }
            const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap[pf] >= 2U && b_pow[pf][2] > 0.0) {
                const int p_slot = (p < missing_idx) ? p : (p - 1);
                const double w = pref[p] * suff[p + 1] * b_pow[pf][2];
                out_koku_w[1 + missing_idx * 12 + p_slot] = w;
                total += w;
            }
        }
        return total;
    }

    if ((g_mask & kOrphanBitMask) == 0ULL) {
        double prod_all = 1.0;
        for (int i = 0; i < 13; ++i) {
            prod_all *= w1[i];
        }
        out_koku_w[0] = prod_all;
        total += prod_all;
    }

    for (int m = 0; m < 13; ++m) {
        const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
        if (((g_mask >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
            continue;
        }
        double pref[14];
        double suff[14];
        pref[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref[i + 1] = pref[i] * ((i == m) ? 1.0 : w1[i]);
        }
        suff[13] = 1.0;
        for (int i = 12; i >= 0; --i) {
            suff[i] = suff[i + 1] * ((i == m) ? 1.0 : w1[i]);
        }
        int p_slot = 0;
        for (int p = 0; p < 13; ++p) {
            if (p == m) {
                continue;
            }
            const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap[pf] >= 2U && b_pow[pf][2] > 0.0) {
                const double w = pref[p] * suff[p + 1] * b_pow[pf][2];
                out_koku_w[1 + m * 12 + p_slot] = w;
                total += w;
            }
            ++p_slot;
        }
    }
    return total;
}

inline void accumulate_kokushi_marginals(
    const double koku_w[kKokushiShapes],
    double inv_z,
    double out_e_cnt[kTileFaces]
) noexcept {
    double koku_e[13] = {};
    const double q0 = koku_w[0] * inv_z;
    if (q0 > 0.0) {
        for (int i = 0; i < 13; ++i) {
            koku_e[i] += q0;
        }
    }
    for (int m = 0; m < 13; ++m) {
        double row_sum = 0.0;
        for (int p_slot = 0; p_slot < 12; ++p_slot) {
            const double q_mp = koku_w[1 + m * 12 + p_slot] * inv_z;
            if (q_mp == 0.0) {
                continue;
            }
            const int p = (p_slot < m) ? p_slot : (p_slot + 1);
            row_sum += q_mp;
            koku_e[p] += q_mp;
        }
        if (row_sum > 0.0) {
            for (int i = 0; i < 13; ++i) {
                if (i != m) {
                    koku_e[i] += row_sum;
                }
            }
        }
    }
    for (int i = 0; i < 13; ++i) {
        out_e_cnt[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] += koku_e[i];
    }
}

inline void sample_kokushi_from_weights(
    const double koku_w[kKokushiShapes],
    double z_koku,
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) noexcept {
    std::memset(out_h34, 0, kTileFaces);
    const int chosen = hydra3::v8_dfa::detail::sample_discrete(koku_w, kKokushiShapes, z_koku, rng);
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb += std::log(koku_w[chosen]) - std::log(z_koku);
    }
    if (chosen == 0) {
        for (int i = 0; i < 13; ++i) {
            out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = 1U;
        }
        return;
    }
    const int idx = chosen - 1;
    const int m = idx / 12;
    const int p_slot = idx % 12;
    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
    for (int i = 0; i < 13; ++i) {
        if (i != m) {
            out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = (i == p) ? 2U : 1U;
        }
    }
}

inline double dora_pred_sum(const DoraVec& fp, int cur_dg, int del) noexcept {
    if (cur_dg < 3) {
        return (del <= cur_dg) ? fp[static_cast<std::size_t>(cur_dg - del)] : 0.0;
    }
    if (del == 0) {
        return fp[3];
    }
    if (del == 1) {
        return fp[2] + fp[3];
    }
    if (del == 2) {
        return fp[1] + fp[2] + fp[3];
    }
    return fp[0] + fp[1] + fp[2] + fp[3];
}

// 4-state saturating dora forward DP over a single MarkedLayeredDfaTable.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void forward_dora_table(
    const hydra3::v8_joint_dfa::
        MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    u16 group_g_mask,
    int rc_o,
    DoraVec* f_buf
) noexcept {
    f_buf[0] = DoraVec{{1.0, 0.0, 0.0, 0.0}};
    for (int r = 0; r < kLayers; ++r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 curr_off = tbl.layer_off[r + 1];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        auto* const curr = f_buf + curr_off;
        std::fill_n(curr, static_cast<std::size_t>(curr_end), DoraVec{{0.0, 0.0, 0.0, 0.0}});
        const auto* const prev = f_buf + prev_off;
        const int cap = static_cast<int>(eff_cap[r]);
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const bool has_w1 = (w1_r[1] > 0.0 || w1_r[2] > 0.0 || w1_r[3] > 0.0 || w1_r[4] > 0.0);
        const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);

        for (u16 u = 0U; u < prev_end; ++u) {
            const double fu0 = prev[u][0];
            const double fu1 = prev[u][1];
            const double fu2 = prev[u][2];
            const double fu3 = prev[u][3];
            if (fu0 == 0.0 && fu1 == 0.0 && fu2 == 0.0 && fu3 == 0.0) {
                continue;
            }
            const double s23 = fu2 + fu3;
            const double s123 = fu1 + s23;
            const double s0123 = fu0 + s123;
            alignas(32) const double sh[4][4] = {
                {fu0, fu1, fu2, fu3},
                {0.0, fu0, fu1, s23},
                {0.0, 0.0, fu0, s123},
                {0.0, 0.0, 0.0, s0123},
            };
            const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u16* const row = tbl.fwd[prev_off + u][g];
            for (int c = 0; c <= cmax; ++c) {
                const u16 v = row[c];
                if (v == kMarkedDeadState) {
                    continue;
                }
                double* const dst = curr[v].data();
                const double wt0 = w0_r[c];
                if (wt0 > 0.0) {
                    assert(std::isfinite(wt0));
                    const double* const sv = sh[d0_r[c]];
                    for (int d = 0; d < kNumDoraStates; ++d) {
                        dst[d] += sv[d] * wt0;
                    }
                }
                if (has_w1) {
                    const double wt1 = w1_r[c];
                    if (wt1 > 0.0) {
                        assert(std::isfinite(wt1));
                        const double* const sv = sh[d1_r[c]];
                        for (int d = 0; d < kNumDoraStates; ++d) {
                            dst[d] += sv[d] * wt1;
                        }
                    }
                }
            }
        }
    }
}
}  // namespace detail_v8_mwd
}  // namespace hydra3::v8_joint_dfa
