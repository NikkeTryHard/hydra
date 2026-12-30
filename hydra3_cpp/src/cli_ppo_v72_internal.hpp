#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rl.hpp"

namespace hydra3::v72::cli_ppo_v72_detail {

void print_ppo_v72_usage();

bool parse_ppo_opt_hyper_flags(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

bool parse_ppo_core_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

bool parse_ppo_frontier_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

bool parse_ppo_vr_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

std::vector<float> parse_csv_floats(const std::string& flag, const std::string& csv, std::size_t n);

bool parse_ppo_v73_arch_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

bool parse_ppo_v73_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

bool parse_ppo_wave4_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
);

}  // namespace hydra3::v72::cli_ppo_v72_detail
