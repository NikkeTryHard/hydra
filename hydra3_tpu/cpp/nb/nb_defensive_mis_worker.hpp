#pragma once

#include "mahcu_tpu_belief_search.hpp"
#include "nb_common.hpp"
#include "nb_defensive_mis_common.hpp"
#include "nb_dfa_common.hpp"
#include "nb_parse_wtrue.hpp"
#include "v8_defensive_mis_sampler.hpp"

namespace hydra3::tpu_nb {

inline bool relax_one_step_mis(
    hydra3::v8_joint_dfa::Joint3SeatSpec& spec,
    const bool (&is_rii)[kJointDfaOpps],
    const std::array<double, kJointDfaFaces> (&theta_bag)[kJointDfaOpps],
    std::int64_t& loc_fallback,
    bool& riichi_dropped
) noexcept {
    for (int pass = 0; pass < 2; ++pass) {
        const bool target_rii = (pass == 1);
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (spec.seats[su].tenpai_required && is_rii[s] == target_rii &&
                spec.seats[su].genbutsu_mask != 0ULL) {
                spec.seats[su].genbutsu_mask = 0ULL;
                ++loc_fallback;
                return true;
            }
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        const bool target_rii = (pass == 1);
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (spec.seats[su].tenpai_required && is_rii[s] == target_rii) {
                spec.seats[su].tenpai_required = false;
                spec.seats[su].use_tenpai_mixture = false;
                spec.seats[su].genbutsu_mask = 0ULL;
                spec.seats[su].theta = theta_bag[s];
                ++loc_fallback;
                if (target_rii) {
                    riichi_dropped = true;
                }
                return true;
            }
        }
    }
    for (int s = 0; s < kJointDfaOpps; ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (spec.seats[su].use_tenpai_mixture) {
            spec.seats[su].use_tenpai_mixture = false;
            spec.seats[su].tenpai_required = false;
            spec.seats[su].genbutsu_mask = 0ULL;
            spec.seats[su].theta = theta_bag[s];
            ++loc_fallback;
            return true;
        }
    }
    return false;
}

struct DefensiveMisWorldsBatchWorker {
    const mahcu::State* roots = nullptr;
    const mahcu::RuleConfig* rules = nullptr;
    const float* b1_ptr = nullptr;
    const float* b2_ptr = nullptr;
    const std::uint8_t* gb_ptr = nullptr;
    const std::uint64_t* req_masks_ptr = nullptr;
    const std::uint64_t* root_seeds_ptr = nullptr;
    const int* root_order_ptr = nullptr;
    const std::uint8_t* w_true_ptr = nullptr;
    std::size_t w_true_width = 0U;
    std::size_t w_true_stride = 0U;
    std::uint8_t* out_worlds = nullptr;
    std::uint8_t* out_valid = nullptr;
    double* out_log_w_mis = nullptr;
    double* out_log_w_base = nullptr;
    std::uint8_t* out_branch_id = nullptr;
    std::uint8_t* out_in_e = nullptr;
    std::uint8_t* out_in_v = nullptr;
    double* out_p_e = nullptr;
    double* out_p_v = nullptr;
    std::int32_t* out_target_seat = nullptr;
    std::uint64_t* out_eff_g_mask = nullptr;
    double* out_lam = nullptr;
    double* out_w_true_log_w_base = nullptr;
    double* out_w_true_log_w_mis = nullptr;
    std::uint8_t* out_w_true_valid = nullptr;
    std::uint8_t* out_w_true_in_e = nullptr;
    std::uint8_t* out_w_true_in_v = nullptr;
    std::atomic<std::int64_t>* dead_end_total = nullptr;
    std::atomic<std::int64_t>* fallback_total = nullptr;
    std::atomic<std::int64_t>* raw_riichi_invalid_total = nullptr;
    int k_ordinary = 128;
    int k_marked_ron = 32;
    int k_marked_hv = 32;
    int K = 192;
    std::uint64_t seed = 0ULL;
    float b2_logit_bias = 0.0F;
    bool b2_is_nwm = false;
    double alpha_bag = 0.9785;
    double alpha_tenpai = 0.4271;
    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    bool use_a2_mixture = true;
    double scarcity_delta = 0.25;
    bool non_riichi_genbutsu = true;

    void run_root(
        int g,
        ThreadLocalDefensiveMisState& tls,
        const hydra3::v8_dfa::UnifiedTenpaiAutomaton& fast_dfa,
        const hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton& marked_aut,
        std::int64_t& loc_dead_ends,
        std::int64_t& loc_fallback,
        std::int64_t& loc_raw_riichi_invalid
    ) const;

    void operator()(int lo, int hi) const {
        ThreadLocalDefensiveMisState& tls = get_tls_defensive_mis_state();
        const auto& fast_dfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        const auto& marked_aut = hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        std::int64_t loc_dead_ends = 0;
        std::int64_t loc_fallback = 0;
        std::int64_t loc_raw_riichi_invalid = 0;
        for (int wi = lo; wi < hi; ++wi) {
            const int g = (root_order_ptr != nullptr) ? root_order_ptr[wi] : wi;
            run_root(
                g,
                tls,
                fast_dfa,
                marked_aut,
                loc_dead_ends,
                loc_fallback,
                loc_raw_riichi_invalid
            );
        }
        dead_end_total->fetch_add(loc_dead_ends, std::memory_order_relaxed);
        fallback_total->fetch_add(loc_fallback, std::memory_order_relaxed);
        raw_riichi_invalid_total->fetch_add(loc_raw_riichi_invalid, std::memory_order_relaxed);
    }
};

}  // namespace hydra3::tpu_nb
