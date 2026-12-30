#include <algorithm>
#include <cmath>
#include <cstdint>

#include "cli_mjai_v72_internal.hpp"

namespace hydra3::v72::mjai_v72_detail {

#ifdef HYDRA3_HAS_BC_RUST

void MjaiV72Server::reset_slot(std::uint32_t slot, std::uint8_t pid) {
    if (static_cast<std::size_t>(slot) >= slots_.size()) {
        slots_.resize(static_cast<std::size_t>(slot) + 1U, kUnsetSeat);
    }
    if (static_cast<std::size_t>(slot) >= slot_pon_hist_.size()) {
        slot_pon_hist_.resize(static_cast<std::size_t>(slot) + 1U);
    }
    if (h3_mjai_session_reset_game(session_, slot, pid) != 0) {
        throw std::runtime_error(h3_bc_last_error());
    }
    slots_[slot] = pid;
    slot_pon_hist_[slot].reset();
}

V72PonderConfig MjaiV72Server::make_ponder_cfg(const RiichiDevClockV72* clk, bool is_oorasu) {
    V72PonderConfig pcfg{};
    pcfg.rules = opt_.rules;
    int eff_r = std::clamp(opt_.search_rung, 0, 4);
    int eff_w = opt_.search_worlds;
    int eff_screen = opt_.screen_worlds;
    int eff_confirm = opt_.confirm_worlds;
    bool eff_portfolio = opt_.policy_portfolio;

    // Bank-aware RiichiDev clock budget allocator (3s grace + 15s bank, Frontier §5.1):
    //   D_work = max(0, min(5000, deadline_ms, grace_ms + bank_ms) - reserve_ms)
    if (opt_.bank_aware || (clk != nullptr && clk->present)) {
        const int grace = (clk != nullptr && clk->present) ? clk->grace_ms : 3000;
        const int bank = (clk != nullptr && clk->present) ? clk->bank_ms : last_bank_ms_;
        const int dl = (clk != nullptr && clk->present) ? clk->deadline_ms : (grace + bank);
        const int d_work = std::max(
            0,
            std::min({5000, dl, grace + bank}) - static_cast<int>(std::lround(reserve_ms_))
        );
        if (d_work < 60) {
            eff_r = 0;  // Emergency Rung-0 (<2 ms) guarantees zero timeouts!
            eff_screen = 0;
            eff_confirm = 0;
            eff_portfolio = false;
        } else if (d_work < 400) {
            eff_r = std::min(eff_r, 2);
            eff_w = std::min(eff_w, 64);
            eff_screen = 0;
            eff_confirm = 0;
            eff_portfolio = false;
        } else if ((!is_oorasu && bank < 5000) || (is_oorasu && bank < 1500)) {
            // Conserve low bank for Oorasu / high-stakes decisions; stay well inside 3s grace.
            eff_confirm = 0;
            eff_portfolio = false;
        }
    }

    if (opt_.search_ataraxos_core) {
        v72_apply_ataraxos_core_defaults(pcfg.search);
    }
    pcfg.search.rung = static_cast<V72Rung>(eff_r);
    pcfg.search.num_worlds = eff_w;
    pcfg.search.init_shortlist = opt_.search_shortlist;
    pcfg.search.rollout_depth = opt_.search_depth;
    pcfg.search.rollout_to_kyoku_end = opt_.search_kyoku_end;
    pcfg.search.max_rollout_lanes = opt_.rollout_lanes;
    pcfg.search.tau = opt_.search_tau;
    pcfg.search.oorasu_tau = opt_.search_oorasu_tau;
    pcfg.search.dealin_blend = opt_.search_dealin_blend;
    pcfg.search.voi_skip_prob = opt_.search_voi_skip;
    pcfg.search.use_sparta_guard = opt_.search_sparta_guard;
    pcfg.search.sparta_z = opt_.search_sparta_z;
    pcfg.search.use_control_variate = opt_.search_control_variate;
    pcfg.search.uma_lambda = opt_.uma_lambda;
    pcfg.search.utility_mode = opt_.utility_mode;
    pcfg.search.screen_worlds = eff_screen;
    pcfg.search.confirm_worlds = eff_confirm;
    pcfg.search.enable_policy_portfolio = eff_portfolio;
    pcfg.search.privq_factorization_a = opt_.privq_factorization_a;
    pcfg.search.enable_agari_certified = opt_.agari_certified;
    pcfg.search.enable_bayes_reweight = opt_.search_bayes_reweight;
    pcfg.search.bayes_ess_floor = opt_.search_bayes_ess_floor;
    pcfg.search.bayes_eps_opp = opt_.search_bayes_eps_opp;
    pcfg.search.bayes_max_events = opt_.search_bayes_max_events;
    pcfg.search.rng_seed =
        opt_.seed ^ ((++turn_seq_) * static_cast<std::uint64_t>(0x9E3779B97F4A7C15ULL));
    pcfg.max_callable_candidates = opt_.ponder_max_calls;
    pcfg.max_draw_candidates = opt_.ponder_max_draws;
    pcfg.enable_background_thread = (opt_.search_rung >= 5);
    return pcfg;
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
