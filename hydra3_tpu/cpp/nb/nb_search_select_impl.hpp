#pragma once

#include "nb_common.hpp"
#include "nb_search_select_helpers.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

inline nb::tuple select_halving_survivors_batch_f64_py(
    SearchSelF64_2D log_pi,
    SearchSelF64_3D q_acc,
    SearchSelF64_2D weights,
    SearchSelI32_2D surv_in,
    SearchSelI32_1D surv_cnt,
    SearchSelI32_1D k_used,
    const nb::object& q_opps_acc,
    const nb::object& cv_mean,
    const nb::object& cv_worlds,
    double tau,
    double prior_kl_floor,
    double mp_pikl_leak_weight,
    double margin_gate_tau_m,
    int keep_k,
    bool pin_incumbent,
    int num_threads
) {
    static constexpr const char* kFn = "select_halving_survivors_batch_f64";
    if (!std::isfinite(tau) || tau < 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": tau must be finite and >= 0");
    }
    if (!std::isfinite(prior_kl_floor) || prior_kl_floor > 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": prior_kl_floor must be finite and <= 0");
    }
    if (!std::isfinite(mp_pikl_leak_weight) || mp_pikl_leak_weight < 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": mp_pikl_leak_weight must be finite and >= 0"
        );
    }
    if (!std::isfinite(margin_gate_tau_m)) {
        throw std::invalid_argument(std::string(kFn) + ": margin_gate_tau_m must be finite");
    }
    if (mp_pikl_leak_weight > 0.0 && margin_gate_tau_m >= 0.0) {
        throw std::invalid_argument(
            std::string(kFn) +
            ": mp_pikl_leak_weight (> 0) and margin_gate_tau_m (>= 0) are mutually exclusive"
        );
    }
    if (keep_k < 1) {
        throw std::invalid_argument(std::string(kFn) + ": keep_k must be >= 1");
    }
    if (num_threads < 0) {
        throw std::invalid_argument(std::string(kFn) + ": num_threads must be >= 0");
    }

    ParsedSearchSelectHolders hold{};
    const bool need_opps = (mp_pikl_leak_weight > 0.0) || (margin_gate_tau_m >= 0.0);
    const auto view = parse_search_select_view(
        log_pi,
        q_acc,
        weights,
        surv_in,
        surv_cnt,
        k_used,
        q_opps_acc,
        cv_mean,
        cv_worlds,
        nb::none(),
        need_opps,
        kFn,
        hold
    );

    const std::size_t gu = log_pi.shape(0);
    const std::size_t mu = log_pi.shape(1);
    auto surv_out_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu * mu));
    auto surv_cnt_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));
    if (gu > 0U && mu == 0U) {
        std::fill_n(surv_cnt_buf.get(), gu, std::int32_t{0});
    } else if (gu > 0U) {
        hydra3::tpu::v8::SearchSelectConfig cfg{};
        cfg.tau = tau;
        cfg.prior_kl_floor = prior_kl_floor;
        cfg.mp_pikl_leak_weight = mp_pikl_leak_weight;
        cfg.margin_gate_tau_m = margin_gate_tau_m;
        cfg.keep_k = keep_k;
        cfg.pin_incumbent = pin_incumbent;

        nb::gil_scoped_release release;
        hydra3::tpu::v8::select_halving_survivors_batch_f64(
            view,
            cfg,
            surv_out_buf.get(),
            surv_cnt_buf.get(),
            num_threads
        );
    }
    return nb::make_tuple(wrap_owned_nd(surv_out_buf, {gu, mu}), wrap_owned_nd(surv_cnt_buf, {gu}));
}

inline nb::dict select_final_actions_batch_f64_py(
    SearchSelF64_2D log_pi,
    SearchSelF64_3D q_acc,
    SearchSelF64_2D weights,
    SearchSelI32_2D surv_in,
    SearchSelI32_1D surv_cnt,
    SearchSelI32_1D k_used,
    const nb::object& q_opps_acc,
    const nb::object& cv_mean,
    const nb::object& cv_worlds,
    const nb::object& root_seeds,
    double tau,
    double prior_kl_floor,
    double mp_pikl_tau,
    double mp_pikl_leak_weight,
    double margin_gate_tau_m,
    double ggse_eps,
    bool mp_pikl_deterministic,
    int num_threads
) {
    static constexpr const char* kFn = "select_final_actions_batch_f64";
    if (!std::isfinite(tau) || tau < 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": tau must be finite and >= 0");
    }
    if (!std::isfinite(prior_kl_floor) || prior_kl_floor > 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": prior_kl_floor must be finite and <= 0");
    }
    if (!std::isfinite(mp_pikl_tau) || mp_pikl_tau < 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": mp_pikl_tau must be finite and >= 0");
    }
    if (!std::isfinite(mp_pikl_leak_weight) || mp_pikl_leak_weight < 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": mp_pikl_leak_weight must be finite and >= 0"
        );
    }
    if (!std::isfinite(margin_gate_tau_m)) {
        throw std::invalid_argument(std::string(kFn) + ": margin_gate_tau_m must be finite");
    }
    if (!std::isfinite(ggse_eps) || ggse_eps < 0.0 || ggse_eps > 1.0) {
        throw std::invalid_argument(std::string(kFn) + ": ggse_eps must be finite in [0, 1]");
    }
    if (mp_pikl_tau > 0.0 && margin_gate_tau_m >= 0.0) {
        throw std::invalid_argument(
            std::string(kFn) +
            ": mp_pikl_tau (> 0) and margin_gate_tau_m (>= 0) are mutually exclusive"
        );
    }
    if (mp_pikl_leak_weight > 0.0 && mp_pikl_tau <= 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": mp_pikl_leak_weight > 0 requires mp_pikl_tau > 0"
        );
    }
    if (num_threads < 0) {
        throw std::invalid_argument(std::string(kFn) + ": num_threads must be >= 0");
    }

    ParsedSearchSelectHolders hold{};
    const bool need_opps = (mp_pikl_leak_weight > 0.0) || (margin_gate_tau_m >= 0.0);
    const auto view = parse_search_select_view(
        log_pi,
        q_acc,
        weights,
        surv_in,
        surv_cnt,
        k_used,
        q_opps_acc,
        cv_mean,
        cv_worlds,
        root_seeds,
        need_opps,
        kFn,
        hold
    );

    const std::size_t gu = log_pi.shape(0);
    auto pos_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));
    auto ess_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto jensen_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto se_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto kl_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto leak_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto blk_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    auto flip_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    if (gu > 0U) {
        hydra3::tpu::v8::SearchSelectConfig cfg{};
        cfg.tau = tau;
        cfg.prior_kl_floor = prior_kl_floor;
        cfg.mp_pikl_tau = mp_pikl_tau;
        cfg.mp_pikl_leak_weight = mp_pikl_leak_weight;
        cfg.margin_gate_tau_m = margin_gate_tau_m;
        cfg.ggse_eps = ggse_eps;
        cfg.mp_pikl_deterministic = mp_pikl_deterministic;

        hydra3::tpu::v8::SearchFinalSelectOut out{};
        out.chosen_cand_pos = pos_buf.get();
        out.ess_ratio = ess_buf.get();
        out.jensen_gap = jensen_buf.get();
        out.crn_se = se_buf.get();
        out.kl_div = kl_buf.get();
        out.chosen_leakage = leak_buf.get();
        out.margin_blocked = blk_buf.get();
        out.stoch_flipped = flip_buf.get();

        nb::gil_scoped_release release;
        hydra3::tpu::v8::select_final_actions_batch_f64(view, cfg, out, num_threads);
    }

    nb::dict res;
    res["chosen_cand_pos"] = wrap_owned_nd(pos_buf, {gu});
    res["ess_ratio"] = wrap_owned_nd(ess_buf, {gu});
    res["jensen_gap"] = wrap_owned_nd(jensen_buf, {gu});
    res["crn_se"] = wrap_owned_nd(se_buf, {gu});
    res["kl_div"] = wrap_owned_nd(kl_buf, {gu});
    res["chosen_leakage"] = wrap_owned_nd(leak_buf, {gu});
    res["margin_blocked"] = wrap_owned_nd(blk_buf, {gu});
    res["stoch_flipped"] = wrap_owned_nd(flip_buf, {gu});
    return res;
}

}  // namespace hydra3::tpu_nb
