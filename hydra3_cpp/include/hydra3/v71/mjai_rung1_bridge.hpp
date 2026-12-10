#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

// Parses a Rung-1 search CLI flag for `hydra3 mjai-serve` (same flag names as `hydra3 eval`).
// Advances `idx` when consuming an argument value and returns true if the flag was recognized.
[[nodiscard]] bool parse_mjai_rung1_flag(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71Rung1SearchConfig& cfg,
    std::string& priv_ckpt_out
);

#ifdef HYDRA3_HAS_BC_RUST
// Reconstructs a zero-leakage `mahcu::State` (hero private hand + all public table state;
// opponent hidden hands left empty for Rung-1 belief sampling) from Rust `H3MjaiPublicState`.
[[nodiscard]] mahcu::State mahcu_state_from_mjai_public(
    const H3MjaiPublicState& pub,
    const mahcu::Tables& tables
) noexcept;
#endif

}  // namespace hydra3::v71
