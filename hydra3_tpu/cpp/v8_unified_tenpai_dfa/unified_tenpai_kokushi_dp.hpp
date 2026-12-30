#pragma once

namespace hydra3::v8_dfa {
inline void UnifiedTenpaiDfaWorkspace::run_kokushi_dp() noexcept {
    int zero_cnt = 0;
    int missing_idx = -1;
    double w1[13];
    for (int i = 0; i < 13; ++i) {
        const int f = kOrphanFaces[static_cast<std::size_t>(i)];
        if (eff_cap_[f] == 0U || b_pow_[f][1] <= 0.0) {
            ++zero_cnt;
            missing_idx = i;
            w1[i] = 0.0;
        } else {
            w1[i] = b_pow_[f][1];
        }
    }
    if (zero_cnt >= 2) {
        z_koku_hat_ = 0.0;
        return;
    }
    std::memset(koku_w_, 0, sizeof(koku_w_));
    double total = 0.0;
    if (zero_cnt == 1) {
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
            const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap_[pf] >= 2U && b_pow_[pf][2] > 0.0) {
                const int p_slot = (p < missing_idx) ? p : (p - 1);
                const double w = pref[p] * suff[p + 1] * b_pow_[pf][2];
                koku_w_[1 + missing_idx * 12 + p_slot] = w;
                total += w;
            }
        }
        z_koku_hat_ = total;
        return;
    }

    double pref_all[14];
    pref_all[0] = 1.0;
    for (int i = 0; i < 13; ++i) {
        pref_all[i + 1] = pref_all[i] * w1[i];
    }
    koku_w_[0] = pref_all[13];
    total += pref_all[13];

    for (int m = 0; m < 13; ++m) {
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
            const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap_[pf] >= 2U && b_pow_[pf][2] > 0.0) {
                const double w = pref[p] * suff[p + 1] * b_pow_[pf][2];
                koku_w_[1 + m * 12 + p_slot] = w;
                total += w;
            }
            ++p_slot;
        }
    }
    z_koku_hat_ = total;
}

inline void UnifiedTenpaiDfaWorkspace::sample_kokushi(
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    std::memset(out_h34, 0, kTileFaces);
    const int chosen = detail::sample_discrete(koku_w_, kKokushiShapes, z_koku_hat_, rng);
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb += std::log(koku_w_[chosen]) - std::log(z_koku_hat_);
    }
    if (chosen == 0) {
        for (int i = 0; i < 13; ++i) {
            out_h34[kOrphanFaces[static_cast<std::size_t>(i)]] = 1U;
        }
        return;
    }
    const int idx = chosen - 1;
    const int m = idx / 12;
    const int p_slot = idx % 12;
    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
    for (int i = 0; i < 13; ++i) {
        if (i != m) {
            out_h34[kOrphanFaces[static_cast<std::size_t>(i)]] = (i == p) ? 2U : 1U;
        }
    }
}

inline void UnifiedTenpaiDfaWorkspace::sample_group_terminals(
    const UnifiedTenpaiAutomaton& dfa,
    u64& rng,
    u8 out_q[4],
    double* out_log_q_fb
) const noexcept {
    const int cmode = allow_special_ ? 1 : 0;
    double final_w[kNumLiveAgg] = {};
    double total_final = 0.0;
    for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
        const double w =
            detail::is_agg_accepting(agg, allow_special_) ? group_dp_[4][agg][rc_o_] : 0.0;
        final_w[agg] = w;
        total_final += w;
    }
    u8 cur_agg = static_cast<u8>(detail::sample_discrete(final_w, kNumLiveAgg, total_final, rng));
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb += std::log(final_w[cur_agg]) - std::log(total_final);
    }

    int cur_t = rc_o_;
    for (int g = 3; g >= 0; --g) {
        const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                          : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
        const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
        const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][cur_t]
                                  : dfa.honor().layer_tot_end[kHonorFaces][cur_t];

        u8 cand_pa[kMaxGroupCands] = {};
        u8 cand_q[kMaxGroupCands] = {};
        double cand_w[kMaxGroupCands] = {};
        int n_cand = 0;
        double total_in = 0.0;
        for (u16 q = 0U; q < q_end; ++q) {
            const double zq = z_g[q];
            if (zq == 0.0) {
                continue;
            }
            const TermInfo ti = terms[q];
            const int prev_t = cur_t - static_cast<int>(ti.tot);
            u32 mask = dfa.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
            while (mask != 0U) {
                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                mask &= (mask - 1U);
                const double w = group_dp_[g][pa][prev_t] * zq;
                if (w > 0.0) {
                    cand_pa[n_cand] = static_cast<u8>(pa);
                    cand_q[n_cand] = static_cast<u8>(q);
                    cand_w[n_cand] = w;
                    ++n_cand;
                    total_in += w;
                }
            }
        }
        const int ci = detail::sample_discrete(cand_w, n_cand, total_in, rng);
        out_q[g] = cand_q[ci];
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(cand_w[ci]) - std::log(total_in);
        }
        cur_agg = cand_pa[ci];
        cur_t -= static_cast<int>(terms[out_q[g]].tot);
    }
}
}  // namespace hydra3::v8_dfa
