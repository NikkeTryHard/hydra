#pragma once

#include "mahcu_tpu_belief_search.hpp"
#include "nb_common.hpp"
#include "nb_dfa_common.hpp"
#include "nb_joint_dfa_worker.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_state.hpp"
#include "nb_parse_wtrue.hpp"
#include "nb_views.hpp"
#include "v8_joint_dfa_sampler.hpp"

namespace hydra3::tpu_nb {

inline nb::dict sample_joint_dfa_worlds_batch_py(
    hydra3::tpu_host::BeliefSearchPool& sp,
    const nb::object& state_bytes_list,
    const nb::object& b1_probs,
    const nb::object& b2_probs,
    int K,
    std::uint64_t seed,
    const nb::object& genbutsu_3x34,
    float b2_logit_bias,
    bool b2_is_nwm,
    double alpha_bag,
    double alpha_tenpai,
    const nb::object& beta_bag_34,
    const nb::object& beta_tenpai_34,
    const std::string& mode,
    int burn_in,
    int n_chains,
    double delta,
    bool non_riichi_genbutsu,
    const nb::object& w_true_u8
) {
    const std::vector<mahcu::State> roots =
        parse_state_bytes_list(state_bytes_list, "sample_joint_dfa_worlds_batch");
    const int G = static_cast<int>(roots.size());
    const auto gu = static_cast<std::size_t>(G);

    if (K < 0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: K must be >= 0");
    }
    if (burn_in < 0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: burn_in must be >= 0");
    }
    if (n_chains <= 0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: n_chains must be > 0");
    }
    if (!std::isfinite(delta) || delta <= 0.0 || delta > 1.0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: delta must be in (0, 1]");
    }
    if (!std::isfinite(b2_logit_bias) || !std::isfinite(alpha_bag) ||
        !std::isfinite(alpha_tenpai)) {
        throw std::invalid_argument(
            "sample_joint_dfa_worlds_batch: b2_logit_bias, alpha_bag, and alpha_tenpai must be "
            "finite"
        );
    }
    JointDfaBatchMode batch_mode = JointDfaBatchMode::kImh;
    if (mode == "scarcity_imh") {
        batch_mode = JointDfaBatchMode::kImh;
    } else if (mode == "scarcity_seq") {
        batch_mode = JointDfaBatchMode::kSeq;
    } else if (mode == "besag_clifford_imh") {
        batch_mode = JointDfaBatchMode::kBesagCliffordImh;
    } else {
        throw std::invalid_argument(
            "sample_joint_dfa_worlds_batch: unsupported mode '" + mode +
            "' (expected 'scarcity_imh', 'scarcity_seq', or 'besag_clifford_imh')"
        );
    }

    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2, h_gb, h_w_true;
    const float* p_b1 = parse_opt_f32_flat(b1_probs, gu * 148U, "b1_probs", h_b1);
    const float* p_b2 = parse_opt_f32_flat(b2_probs, gu * 102U, "b2_probs", h_b2);
    const std::uint8_t* p_gb = parse_opt_u8_flat(genbutsu_3x34, gu * 102U, "genbutsu_3x34", h_gb);
    const ParsedWTrueU8 parsed_w_true =
        parse_opt_w_true_u8(w_true_u8, G, "sample_joint_dfa_worlds_batch", h_w_true);
    if (batch_mode == JointDfaBatchMode::kBesagCliffordImh && !parsed_w_true.present) {
        throw std::invalid_argument("mode='besag_clifford_imh' requires w_true_u8.");
    }

    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    parse_opt_f64_34(beta_bag_34, "beta_bag_34", beta_bag);
    parse_opt_f64_34(beta_tenpai_34, "beta_tenpai_34", beta_tenpai);

    const auto ku = static_cast<std::size_t>(K);
    const std::size_t gk = gu * ku;
    auto worlds_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 148U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto log_w_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto acc_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    std::unique_ptr<double[]> w_true_log_w_base_buf;
    std::unique_ptr<std::uint8_t[]> w_true_valid_buf;
    if (parsed_w_true.present) {
        w_true_log_w_base_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
        w_true_valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    }

    std::atomic<std::int64_t> fallback_total{0};
    std::atomic<std::int64_t> active_modes_total{0};
    std::atomic<std::int64_t> raw_riichi_invalid_total{0};

    if (G > 0 && K > 0) {
        JointDfaWorldsBatchWorker worker{};
        worker.roots = roots.data();
        worker.rules = &sp.rules();
        worker.b1_ptr = p_b1;
        worker.b2_ptr = p_b2;
        worker.gb_ptr = p_gb;
        if (parsed_w_true.present) {
            worker.w_true_ptr = parsed_w_true.ptr;
            worker.w_true_width = parsed_w_true.width;
            worker.w_true_stride = parsed_w_true.stride;
            worker.out_w_true_log_w_base = w_true_log_w_base_buf.get();
            worker.out_w_true_valid = w_true_valid_buf.get();
        }
        worker.out_worlds = worlds_buf.get();
        worker.out_valid = valid_buf.get();
        worker.out_log_weight = log_w_buf.get();
        worker.out_accept_rate = acc_buf.get();
        worker.fallback_total = &fallback_total;
        worker.active_modes_total = &active_modes_total;
        worker.raw_riichi_invalid_total = &raw_riichi_invalid_total;
        worker.K = K;
        worker.seed = seed;
        worker.b2_logit_bias = b2_logit_bias;
        worker.b2_is_nwm = b2_is_nwm;
        worker.alpha_bag = alpha_bag;
        worker.alpha_tenpai = alpha_tenpai;
        worker.beta_bag = beta_bag;
        worker.beta_tenpai = beta_tenpai;
        worker.batch_mode = batch_mode;
        worker.burn_in = burn_in;
        worker.n_chains = n_chains;
        worker.delta = delta;
        worker.non_riichi_genbutsu = non_riichi_genbutsu;

        nb::gil_scoped_release release;
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        (void)hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
        if (sp.num_threads() <= 1 || G <= 1) {
            worker(0, G);
        } else {
            sp.pool().parallel_for_dynamic(G, 1, worker);
        }
    }

    nb::dict out;
    out["worlds_4x37"] = wrap_owned_nd(worlds_buf, {gu, ku, 4U, 37U});
    out["world_valid"] = wrap_owned_nd(valid_buf, {gu, ku});
    out["log_weight_f64"] = wrap_owned_nd(log_w_buf, {gu, ku});
    out["accept_rate_f64"] = wrap_owned_nd(acc_buf, {gu});
    if (parsed_w_true.present) {
        out["w_true_log_w_base_f64"] = wrap_owned_nd(w_true_log_w_base_buf, {gu});
        out["w_true_valid_u8"] = wrap_owned_nd(w_true_valid_buf, {gu});
    }
    out["fallback_count"] = nb::int_(fallback_total.load(std::memory_order_relaxed));
    out["active_modes_total"] = nb::int_(active_modes_total.load(std::memory_order_relaxed));
    out["raw_riichi_invalid"] = nb::int_(raw_riichi_invalid_total.load(std::memory_order_relaxed));
    return out;
}

}  // namespace hydra3::tpu_nb
