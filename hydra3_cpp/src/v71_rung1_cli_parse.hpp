#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/v71/rung1_search.hpp"

namespace hydra3::v71 {

void append_v71_csv_paths(std::string_view csv, std::vector<std::string>& out);

// Shared Rung-1 CLI flag parser used by both `eval-v71` and `mjai-serve` (--rung1-search).
// Accepts signed floats where sentinel negatives are defined (e.g. --search-minimax-opp-tol -1).
[[nodiscard]] bool parse_v71_rung1_flag(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71Rung1SearchConfig& cfg,
    std::string& priv_ckpt_out
);

}  // namespace hydra3::v71
