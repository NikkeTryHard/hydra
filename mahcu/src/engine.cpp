// Host batch engine. This is the CPU reference path and the place where the
// Python binding meets the rule core; the CUDA kernel links against the same
// headers and is kept behaviourally identical.
#include <cstddef>
#include <vector>

#include "mahcu/batch.hpp"
#include "mahcu/common.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace mahcu {

BatchEngine::BatchEngine(const Tables& tables, EngineConfig config, std::size_t games)
    : tables_(tables), config_(config), states_(games) {}

std::size_t BatchEngine::size() const {
    return states_.size();
}

void BatchEngine::reset(const u8* physical_ids, const int* dealers) {
    for (std::size_t game = 0; game < states_.size(); ++game) {
        PreparedRound prepared{};
        prepare_round_assets(
            tables_,
            config_.rules,
            physical_ids + game * kPhysicalTiles,
            prepared
        );
        reset_with_dealer(tables_, states_[game], dealers[game], prepared, config_);
    }
}

void BatchEngine::step(const i32* actions, const u8* next_physical_ids) {
    for (std::size_t game = 0; game < states_.size(); ++game) {
        PreparedRound next{};
        prepare_round_assets(
            tables_,
            config_.rules,
            next_physical_ids + game * kPhysicalTiles,
            next
        );
        mahcu::step(tables_, states_[game], actions[game], next, config_);
    }
}

void BatchEngine::observe(Observation* out) const {
    for (std::size_t game = 0; game < states_.size(); ++game) {
        mahcu::observe(tables_, states_[game], out[game]);
    }
}

const State& BatchEngine::state(std::size_t game) const {
    return states_[game];
}

State& BatchEngine::state(std::size_t game) {
    return states_[game];
}

const EngineConfig& BatchEngine::config() const {
    return config_;
}

const Tables& BatchEngine::tables() const {
    return tables_;
}

}  // namespace mahcu
