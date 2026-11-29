// Host batch engine: CPU reference and the convenience wrapper used by tests
// and benchmarks. The CUDA path keeps its states in device memory instead.
#pragma once

#include "h3sim/common.hpp"
#include "h3sim/engine.hpp"
#include "h3sim/observation.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables.hpp"

#include <cstddef>
#include <vector>

namespace h3sim {

class BatchEngine {
  public:
    BatchEngine(const Tables &tables, EngineConfig config, std::size_t games);
    [[nodiscard]] std::size_t size() const;
    void reset(const u8 *physical_ids, const int *dealers);
    void step(const i32 *actions, const u8 *next_physical_ids);
    void observe(Observation *out) const;
    [[nodiscard]] const State &state(std::size_t game) const;
    State &state(std::size_t game);
    [[nodiscard]] const EngineConfig &config() const;
    [[nodiscard]] const Tables &tables() const;

  private:
    Tables tables_;
    EngineConfig config_;
    std::vector<State> states_;
};

} // namespace h3sim
