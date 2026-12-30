#include "v71_rung1_cli_parse.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace hydra3::v71 {
namespace {

std::string_view need_val(
    const std::vector<std::string>& args,
    std::size_t& idx,
    std::string_view fl
) {
    if (idx + 1U >= args.size()) {
        throw std::invalid_argument("missing value for " + std::string(fl));
    }
    return args[++idx];
}

int parse_int(std::string_view sv, std::string_view fl) {
    int out = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    if (sv.empty() || ec != std::errc{} || ptr != sv.data() + sv.size()) {
        throw std::invalid_argument(
            "invalid integer for " + std::string(fl) + ": " + std::string(sv)
        );
    }
    return out;
}

float parse_flt(std::string_view sv, std::string_view fl) {
    try {
        std::size_t used = 0U;
        const std::string s(sv);
        const float v = std::stof(s, &used);
        if (used != s.size() || !std::isfinite(v)) {
            throw std::invalid_argument("trailing or non-finite chars");
        }
        return v;
    } catch (...) {
        throw std::invalid_argument(
            "invalid float for " + std::string(fl) + ": " + std::string(sv)
        );
    }
}

bool parse_rung1_budget_and_model_flag(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71Rung1SearchConfig& cfg,
    std::string& priv_ckpt_out
) {
    const std::string_view a = args[idx];
    if (a == "--rung1-search") {
        cfg.enabled = true;
    } else if (a == "--priv-ckpt") {
        priv_ckpt_out = std::string(need_val(args, idx, a));
    } else if (a == "--vrpo-q-ckpt") {
        cfg.vrpo_q_ckpt = std::string(need_val(args, idx, a));
    } else if (a == "--search-vrpo-weight") {
        cfg.vrpo_q_weight = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-plies") {
        cfg.max_orbit_plies = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-hero-turns") {
        cfg.search_hero_turns = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-s2-hero-turns") {
        cfg.stage2_hero_turns = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-s2-plies") {
        cfg.stage2_max_plies = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-anytime-rounds") {
        cfg.anytime_rounds = std::max(1, parse_int(need_val(args, idx, a), a));
    } else if (a == "--search-budget-ms") {
        cfg.budget_ms = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sir-mix") {
        cfg.sir_prior_mix = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-magnet-ckpt") {
        cfg.magnet_ckpt = std::string(need_val(args, idx, a));
    } else if (a == "--search-magnet-alpha") {
        cfg.magnet_alpha = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-risk-beta") {
        cfg.risk_beta = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sepot-styles") {
        cfg.enable_sepot_styles = true;
    } else if (a == "--search-crn-opp-groups") {
        cfg.crn_opp_groups = true;
    } else if (a == "--search-sepot-bias") {
        cfg.sepot_bias = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-s1-multi-opp") {
        cfg.stage1_multi_opp = true;
    } else if (a == "--search-sh-plies") {
        cfg.stage1_max_plies = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-abd-hero-matrix") {
        cfg.enable_abd_hero_matrix = true;
    } else if (a == "--search-riichi-exact-settle") {
        cfg.riichi_exact_settle = true;
    } else if (a == "--search-no-riichi-upgrade") {
        cfg.no_riichi_upgrade = true;
    } else if (a == "--search-minimax-opp-tol") {
        cfg.minimax_opp_tol = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-mixed-opp-seats") {
        cfg.mixed_opp_seats = true;
    } else {
        return false;
    }
    return true;
}

bool parse_rung1_sampling_and_gate_flag(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71Rung1SearchConfig& cfg
) {
    const std::string_view a = args[idx];
    if (a == "--search-hero-cont-ckpts") {
        append_v71_csv_paths(need_val(args, idx, a), cfg.hero_cont_ckpts);
    } else if (a == "--search-obscuro-purify") {
        cfg.obscuro_purify = true;
    } else if (a == "--search-opp-ckpts") {
        append_v71_csv_paths(need_val(args, idx, a), cfg.opp_ckpts);
    } else if (a == "--search-exact-endgame-wall") {
        cfg.exact_endgame_wall = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-sh-worlds") {
        cfg.stage1_worlds = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-sh-cands") {
        cfg.stage1_candidates = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-sh-z") {
        cfg.stage1_ucb_z = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sh-gap") {
        cfg.stage1_logit_gap = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sir-riichi") {
        cfg.enable_sir_riichi = true;
    } else if (a == "--search-sir-tedashi") {
        cfg.enable_sir_tedashi = true;
    } else if (a == "--search-mcmc-steps") {
        cfg.mcmc_steps = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-mcmc-tedashi") {
        cfg.mcmc_tedashi = true;
    } else if (a == "--search-mcmc-anchor") {
        cfg.mcmc_anchor_frac = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-riichi-only") {
        cfg.riichi_only = true;
    } else if (a == "--search-public-leaf-blend") {
        cfg.public_leaf_blend = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-opp-temp") {
        cfg.rollout_opp_temp = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-tactical-only") {
        cfg.tactical_only = true;
    } else if (a == "--search-worlds") {
        cfg.num_worlds = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-cands") {
        cfg.max_candidates = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-voi") {
        cfg.voi_z_thresh = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-tau") {
        cfg.tau_search = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-margin") {
        cfg.sparta_margin_pt = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-z") {
        cfg.sparta_z = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-no-rollout") {
        cfg.enable_1orbit_rollout = false;
    } else if (a == "--search-no-sashikomi") {
        cfg.enable_oorasu_sashikomi = false;
    } else {
        return false;
    }
    return true;
}

}  // namespace

void append_v71_csv_paths(std::string_view csv, std::vector<std::string>& out) {
    std::size_t pos = 0U;
    while (pos < csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::string_view tok =
            (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!tok.empty()) {
            out.emplace_back(tok);
        }
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }
}

bool parse_v71_rung1_flag(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71Rung1SearchConfig& cfg,
    std::string& priv_ckpt_out
) {
    return parse_rung1_budget_and_model_flag(args, idx, cfg, priv_ckpt_out) ||
        parse_rung1_sampling_and_gate_flag(args, idx, cfg);
}

}  // namespace hydra3::v71
