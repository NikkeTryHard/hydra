#pragma once

#include "nb_common.hpp"
#include "v8_defensive_mis_sampler.hpp"

namespace hydra3::tpu_nb {

struct ThreadLocalDefensiveMisState {
    hydra3::v8_joint_dfa::DefensiveMisWorkspace mis_ws{};
    std::vector<hydra3::v8_joint_dfa::DefensiveMisSample> samples{};
};

inline ThreadLocalDefensiveMisState& get_tls_defensive_mis_state() {
    thread_local std::unique_ptr<ThreadLocalDefensiveMisState> state;
    if (!state) {
        state = std::make_unique<ThreadLocalDefensiveMisState>();
    }
    return *state;
}

}  // namespace hydra3::tpu_nb
