#pragma once

namespace hydra3::v8_joint_dfa {
inline void MarkedGenbutsuWorkspace::sample_group_terminals(
    const MarkedGenbutsuAutomaton& dfa,
    u64& rng,
    u8 out_q[4],
    double* out_log_q_fb
) const noexcept {
    const int cmode = allow_chii_ ? 1 : 0;
    double final_w[kMarkedNumLiveAgg] = {};
    double total_final = 0.0;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        const double w =
            detail::is_marked_agg_accepting(agg, allow_chii_) ? group_dp_[4][agg][rc_o_] : 0.0;
        final_w[agg] = w;
        total_final += w;
    }
    u8 cur_agg = static_cast<u8>(
        hydra3::v8_dfa::detail::sample_discrete(final_w, kMarkedNumLiveAgg, total_final, rng)
    );
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb += std::log(final_w[cur_agg]) - std::log(total_final);
    }

    int cur_t = rc_o_;
    for (int g = 3; g >= 0; --g) {
        const bool is_fast = group_uses_fast_[g];
        const double* const z_g = grp_term_ptr(g);
        const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
        const u16 q_end = group_term_end(dfa, g, cur_t);

        u8 cand_pa[kMarkedMaxGroupCands] = {};
        u8 cand_q[kMarkedMaxGroupCands] = {};
        double cand_w[kMarkedMaxGroupCands] = {};
        int n_cand = 0;
        double total_in = 0.0;
        for (u16 q = 0U; q < q_end; ++q) {
            const double zq = z_g[q];
            if (zq == 0.0) {
                continue;
            }
            const hydra3::v8_dfa::TermInfo ti = terms[q];
            const int prev_t = cur_t - static_cast<int>(ti.tot);
            const u8 scls = is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
            const u8 ccls = is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
            u64 mask = dfa.rev_agg_mask(cmode, cur_agg, scls, ccls);
            while (mask != 0ULL) {
                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                mask &= (mask - 1ULL);
                const double w = group_dp_[g][pa][prev_t] * zq;
                if (w > 0.0) {
                    assert(n_cand < kMarkedMaxGroupCands);
                    cand_pa[n_cand] = static_cast<u8>(pa);
                    cand_q[n_cand] = static_cast<u8>(q);
                    cand_w[n_cand] = w;
                    ++n_cand;
                    total_in += w;
                }
            }
        }
        const int ci = hydra3::v8_dfa::detail::sample_discrete(cand_w, n_cand, total_in, rng);
        out_q[g] = cand_q[ci];
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(cand_w[ci]) - std::log(total_in);
        }
        cur_agg = cand_pa[ci];
        cur_t -= static_cast<int>(terms[out_q[g]].tot);
    }
}

inline constexpr int kHalfSuitLeftCount = 625;
inline constexpr int kHalfSuitRightCount = 3125;

struct HalfSuitEntry {
    u16 c0 = 0U;
    u16 c1 = 0U;
    u16 w0 = 0U;
    u16 w1 = 0U;
};

static_assert(sizeof(HalfSuitEntry) == 8U, "HalfSuitEntry must be a 64-bit record");

struct SuitWitnessResult {
    bool has_complete_0 = false;
    bool has_complete_1 = false;
    bool has_any_wait_0 = false;
    bool has_any_wait_1 = false;
    bool has_forb_wait_0 = false;
    bool has_forb_wait_1 = false;
    u8 std_cls = kMStdDead;
};
}  // namespace hydra3::v8_joint_dfa
