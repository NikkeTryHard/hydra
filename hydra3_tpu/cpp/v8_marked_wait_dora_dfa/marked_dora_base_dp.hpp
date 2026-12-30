#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedDoraWorkspace::run_base_tropical_max_dp(
    const MarkedGenbutsuAutomaton& aut,
    u8 out_usable_cap[kTileFaces],
    double& out_max_log_w
) {
    double log_w0[kTileFaces][5];
    double log_w1[kTileFaces][5];
    u8 d0_u[kTileFaces][5];
    u8 d1_u[kTileFaces][5];
    build_unscaled_log_weights(log_w0, log_w1, d0_u, d1_u);

    double log_w_max[kTileFaces][5];
    u8 eff_orig[kTileFaces] = {};
    for (int t = 0; t < kTileFaces; ++t) {
        log_w_max[t][0] = 0.0;
        u8 mc = 0U;
        for (int c = 1; c <= 4; ++c) {
            const double m = (log_w0[t][c] > log_w1[t][c]) ? log_w0[t][c] : log_w1[t][c];
            log_w_max[t][c] = m;
            if (m > detail_v8_mwd::kNegInf) {
                mc = static_cast<u8>(c);
            }
        }
        eff_orig[t] = mc;
    }

    std::vector<double> sf(static_cast<std::size_t>(3U * kMarkedSuitStateCap));
    double hf[kMarkedHonorStateCap];
    for (int m = 0; m < 3; ++m) {
        aut.suit().forward_tropical_max(
            eff_orig + m * 9,
            log_w_max + m * 9,
            detail_v8_mwd::group_mask(genbutsu_mask_, m),
            rc_o_,
            sf.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap
        );
    }
    aut.honor().forward_tropical_max(
        eff_orig + 27,
        log_w_max + 27,
        detail_v8_mwd::group_mask(genbutsu_mask_, 3),
        rc_o_,
        hf
    );

    const int cmode = allow_chii_ ? 1 : 0;
    double gdp[5][kMarkedNumLiveAgg][kMaxConcealed + 1];
    for (int g = 0; g < 5; ++g) {
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            for (int t = 0; t <= rc_o_; ++t) {
                gdp[g][agg][t] = detail_v8_mwd::kNegInf;
            }
        }
    }
    gdp[0][allow_chii_ ? 0U : 3U][0] = 0.0;

    for (int g = 0; g < 4; ++g) {
        const double* const z_g = (g < 3)
            ? (sf.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap +
               aut.suit().layer_off[kSuitRanks])
            : (hf + aut.honor().layer_off[kHonorFaces]);
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                  : aut.honor().layer_tot_end[kHonorFaces][rc_o_];
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii_ && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o_; ++t) {
                const double base = gdp[g][agg][t];
                if (base == detail_v8_mwd::kNegInf) {
                    continue;
                }
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kMarkedAggBothDead) {
                        const double cand = base + z_g[q];
                        if (cand > gdp[g + 1][nagg][nt]) {
                            gdp[g + 1][nagg][nt] = cand;
                        }
                    }
                }
            }
        }
    }

    double max_sc = detail_v8_mwd::kNegInf;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
            gdp[4][agg][rc_o_] > max_sc) {
            max_sc = gdp[4][agg][rc_o_];
        }
    }

    double max_koku = detail_v8_mwd::kNegInf;
    bool koku_13_live = false;
    bool koku_m_live[13] = {};
    if (allow_koku_) {
        int zero_cnt = 0;
        int missing = -1;
        for (int i = 0; i < 13; ++i) {
            if (eff_orig[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                ++zero_cnt;
                missing = i;
            }
        }
        if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
            double s0 = 0.0;
            for (int i = 0; i < 13; ++i) {
                s0 += log_w_max[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
            }
            koku_13_live = true;
            max_koku = s0;
        }
        if (zero_cnt <= 1) {
            for (int m = 0; m < 13; ++m) {
                if (zero_cnt == 1 && m != missing) {
                    continue;
                }
                const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                    continue;
                }
                for (int p = 0; p < 13; ++p) {
                    if (p == m) {
                        continue;
                    }
                    const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                    if (eff_orig[pf] >= 2U) {
                        double s = log_w_max[pf][2];
                        for (int j = 0; j < 13; ++j) {
                            if (j != m && j != p) {
                                s += log_w_max
                                    [hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(j)]][1];
                            }
                        }
                        koku_m_live[m] = true;
                        if (s > max_koku) {
                            max_koku = s;
                        }
                    }
                }
            }
        }
    }

    out_max_log_w = (max_sc > max_koku) ? max_sc : max_koku;
    if (!std::isfinite(out_max_log_w)) {
        return false;
    }

    std::memset(out_usable_cap, 0, kTileFaces);
    if (max_sc > detail_v8_mwd::kNegInf) {
        bool grp_live[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                gdp[4][agg][rc_o_] > detail_v8_mwd::kNegInf) {
                grp_live[4][agg][rc_o_] = true;
            }
        }
        bool term_live[4][kMarkedSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const double* const z_g = (g < 3)
                ? (sf.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap +
                   aut.suit().layer_off[kSuitRanks])
                : (hf + aut.honor().layer_off[kHonorFaces]);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : aut.honor().layer_tot_end[kHonorFaces][rc_o_];
            for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                    continue;
                }
                for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                    if (!grp_live[g + 1][cur_agg][cur_t]) {
                        continue;
                    }
                    for (u16 q = 0U; q < q_end; ++q) {
                        if (z_g[q] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        const int prev_t = cur_t - static_cast<int>(ti.tot);
                        if (prev_t < 0) {
                            break;
                        }
                        u64 mask = aut.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                        while (mask != 0ULL) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1ULL);
                            if (gdp[g][pa][prev_t] > detail_v8_mwd::kNegInf) {
                                grp_live[g][pa][prev_t] = true;
                                term_live[g][q] = true;
                            }
                        }
                    }
                }
            }
        }
        for (int m = 0; m < 3; ++m) {
            aut.suit().backward_usable_caps(
                eff_orig + m * 9,
                sf.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap,
                term_live[m],
                detail_v8_mwd::group_mask(genbutsu_mask_, m),
                rc_o_,
                out_usable_cap + m * 9
            );
        }
        aut.honor().backward_usable_caps(
            eff_orig + 27,
            hf,
            term_live[3],
            detail_v8_mwd::group_mask(genbutsu_mask_, 3),
            rc_o_,
            out_usable_cap + 27
        );
    }

    if (max_koku > detail_v8_mwd::kNegInf) {
        if (koku_13_live) {
            for (int i = 0; i < 13; ++i) {
                const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                if (out_usable_cap[f] < 1U) {
                    out_usable_cap[f] = 1U;
                }
            }
        }
        for (int m = 0; m < 13; ++m) {
            if (!koku_m_live[m]) {
                continue;
            }
            for (int i = 0; i < 13; ++i) {
                if (i == m) {
                    continue;
                }
                const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                const u8 c_need = (eff_orig[f] >= 2U) ? 2U : 1U;
                if (c_need > out_usable_cap[f]) {
                    out_usable_cap[f] = c_need;
                }
            }
        }
    }
    return true;
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void MarkedDoraWorkspace::forward_tropical_dora_table(
    const hydra3::v8_joint_dfa::
        MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    const u8* cap_grp,
    const double (*lw0)[5],
    const double (*lw1)[5],
    const u8 (*d0_u)[5],
    const u8 (*d1_u)[5],
    u16 gm,
    int rc_o,
    detail_v8_mwd::DoraVec* f_buf
) noexcept {
    constexpr detail_v8_mwd::DoraVec kNegVec = {{
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
    }};
    f_buf[0] = detail_v8_mwd::DoraVec{
        {0.0, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf}
    };
    for (int r = 0; r < kLayers; ++r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 curr_off = tbl.layer_off[r + 1];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        detail_v8_mwd::DoraVec* const curr = f_buf + curr_off;
        for (u16 v = 0U; v < curr_end; ++v) {
            curr[v] = kNegVec;
        }
        const detail_v8_mwd::DoraVec* const prev = f_buf + prev_off;
        const int cap = static_cast<int>(cap_grp[r]);
        const int g = static_cast<int>((gm >> static_cast<unsigned>(r)) & 1U);
        for (u16 u = 0U; u < prev_end; ++u) {
            const auto& fu = prev[u];
            if (fu[0] == detail_v8_mwd::kNegInf && fu[1] == detail_v8_mwd::kNegInf &&
                fu[2] == detail_v8_mwd::kNegInf && fu[3] == detail_v8_mwd::kNegInf) {
                continue;
            }
            const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u16* const row = tbl.fwd[prev_off + u][g];
            for (int c = 0; c <= cmax; ++c) {
                const u16 v = row[c];
                if (v == kMarkedDeadState) {
                    continue;
                }
                if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d0_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                            const int nd = detail_v8_mwd::sat3_add(d, del);
                            const double cand = fu[static_cast<std::size_t>(d)] + lw0[r][c];
                            if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                curr[v][static_cast<std::size_t>(nd)] = cand;
                            }
                        }
                    }
                }
                if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d1_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                            const int nd = detail_v8_mwd::sat3_add(d, del);
                            const double cand = fu[static_cast<std::size_t>(d)] + lw1[r][c];
                            if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                curr[v][static_cast<std::size_t>(nd)] = cand;
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void MarkedDoraWorkspace::forward_tropical_dora_fast_table(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* cap_grp,
    const double (*lw0)[5],
    const double (*lw1)[5],
    const u8 (*d0_u)[5],
    const u8 (*d1_u)[5],
    int rc_o,
    detail_v8_mwd::DoraVec* f_buf
) noexcept {
    constexpr detail_v8_mwd::DoraVec kNegVec = {{
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
    }};
    f_buf[0] = detail_v8_mwd::DoraVec{
        {0.0, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf}
    };
    for (int r = 0; r < kLayers; ++r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 curr_off = tbl.layer_off[r + 1];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        detail_v8_mwd::DoraVec* const curr = f_buf + curr_off;
        for (u16 v = 0U; v < curr_end; ++v) {
            curr[v] = kNegVec;
        }
        const detail_v8_mwd::DoraVec* const prev = f_buf + prev_off;
        const int cap = static_cast<int>(cap_grp[r]);
        for (u16 u = 0U; u < prev_end; ++u) {
            const auto& fu = prev[u];
            if (fu[0] == detail_v8_mwd::kNegInf && fu[1] == detail_v8_mwd::kNegInf &&
                fu[2] == detail_v8_mwd::kNegInf && fu[3] == detail_v8_mwd::kNegInf) {
                continue;
            }
            const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u8* const row = tbl.fwd[prev_off + u];
            for (int c = 0; c <= cmax; ++c) {
                const u8 v = row[c];
                if (v == hydra3::v8_dfa::kDeadState) {
                    continue;
                }
                if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d0_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                            const int nd = detail_v8_mwd::sat3_add(d, del);
                            const double cand = fu[static_cast<std::size_t>(d)] + lw0[r][c];
                            if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                curr[v][static_cast<std::size_t>(nd)] = cand;
                            }
                        }
                    }
                }
                if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d1_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                            const int nd = detail_v8_mwd::sat3_add(d, del);
                            const double cand = fu[static_cast<std::size_t>(d)] + lw1[r][c];
                            if (cand > curr[v][static_cast<std::size_t>(nd)]) {
                                curr[v][static_cast<std::size_t>(nd)] = cand;
                            }
                        }
                    }
                }
            }
        }
    }
}
}  // namespace hydra3::v8_joint_dfa
