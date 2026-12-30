#pragma once
#include "config.hpp"

// clang-format off
#include "v8_defensive_mis_sampler/sample_work.hpp"
#include "v8_defensive_mis_sampler/sample_setup_scarcity.hpp"
#include "v8_defensive_mis_sampler/sample_slot_draw.hpp"
// clang-format on

namespace hydra3::v8_joint_dfa {

inline bool sample_3seat_defensive_mis_batch(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    DefensiveMisWorkspace& ws,
    u64& rng,
    std::vector<DefensiveMisSample>& out_samples,
    DefensiveMisBatchSummary& out_summary
) {
    SampleSeatDefensiveMisWork
        work(fast_dfa, marked_aut, spec, cfg, ws, rng, out_samples, out_summary);
    if (!work.stage1()) {
        return false;
    }
    return work.stage2();
}

}  // namespace hydra3::v8_joint_dfa
