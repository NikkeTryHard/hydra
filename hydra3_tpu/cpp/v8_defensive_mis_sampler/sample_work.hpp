#pragma once

#include "config.hpp"

#ifndef HYDRA3_TPU_ALWAYS_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_TPU_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HYDRA3_TPU_ALWAYS_INLINE inline
#endif
#endif

namespace hydra3::v8_joint_dfa {

struct SampleSeatDefensiveMisWork {
    const UnifiedTenpaiDfa& fast_dfa;
    const MarkedGenbutsuAutomaton& marked_aut;
    const Joint3SeatSpec& spec;
    const DefensiveMisConfig& cfg;
    DefensiveMisWorkspace& ws;
    u64& rng;
    std::vector<DefensiveMisSample>& out_samples;
    DefensiveMisBatchSummary& out_summary;
    int k_tot = 0;
    std::size_t u0 = 0;
    std::size_t u1 = 0;
    std::size_t u2 = 0;
    const SeatSpec& s0_tilted;
    double log_a0_c = 0.0;
    u8 eff_red_mask3 = 0U;
    u64 g_mask = 0ULL;
    u64 req_eff = 0ULL;
    bool is_two_branch_mix = false;
    double q_e1 = 0.0;
    double q_v1 = 0.0;
    double p_e = 0.0;
    double p_v = 0.0;
    int k0 = 0;
    int k1 = 0;

    SampleSeatDefensiveMisWork(
        const UnifiedTenpaiDfa& fast_dfa_,
        const MarkedGenbutsuAutomaton& marked_aut_,
        const Joint3SeatSpec& spec_,
        const DefensiveMisConfig& cfg_,
        DefensiveMisWorkspace& ws_,
        u64& rng_,
        std::vector<DefensiveMisSample>& out_samples_,
        DefensiveMisBatchSummary& out_summary_
    )
        : fast_dfa(fast_dfa_),
          marked_aut(marked_aut_),
          spec(spec_),
          cfg(cfg_),
          ws(ws_),
          rng(rng_),
          out_samples(out_samples_),
          out_summary(out_summary_),
          s0_tilted(ws_.scarcity_plan.seat0_tilted) {}

    HYDRA3_TPU_ALWAYS_INLINE bool stage1();
    HYDRA3_TPU_ALWAYS_INLINE bool stage2();
};

}  // namespace hydra3::v8_joint_dfa
