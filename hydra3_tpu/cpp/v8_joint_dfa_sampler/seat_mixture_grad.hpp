#pragma once

namespace hydra3::v8_joint_dfa {
inline bool SeatModelWorkspace::compute_face_marginals_mixture(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (out_e_cnt == nullptr || !std::isfinite(mix_log_z_total_)) {
        return false;
    }
    if (!mix_spec_.mix_shared_theta) {
        if (!mix_tenpai_valid_) {
            return bag_ws_.compute_face_marginals(out_e_cnt);
        }
        if (!mix_bag_valid_) {
            return compute_tenpai_sub_marginals(out_e_cnt);
        }
        double e_bag[kTileFaces] = {};
        double e_t[kTileFaces] = {};
        if (!bag_ws_.compute_face_marginals(e_bag) || !compute_tenpai_sub_marginals(e_t)) {
            return false;
        }
        const double pi_0 = std::exp((mix_spec_.mix_b0 + mix_log_z_bag_) - mix_log_z_total_);
        const double pi_1 = std::exp((mix_spec_.mix_b1 + mix_log_z_tenpai_) - mix_log_z_total_);
        for (int f = 0; f < kTileFaces; ++f) {
            out_e_cnt[f] = pi_0 * e_bag[f] + pi_1 * e_t[f];
        }
        return true;
    }
    if (!mix_tenpai_valid_ || mix_spec_.mix_b1 == 0.0) {
        return bag_ws_.compute_face_marginals(out_e_cnt);
    }
    double e_bag[kTileFaces] = {};
    double e_t[kTileFaces] = {};
    if (!bag_ws_.compute_face_marginals(e_bag) || !compute_tenpai_sub_marginals(e_t)) {
        return false;
    }
    if (mix_spec_.mix_b1 > 0.0) {
        const double w_bag = std::exp(mix_log_z_bag_ - mix_log_z_total_);
        const double w_bonus = std::exp(
            detail::log_expm1_pos(mix_spec_.mix_b1) + mix_log_z_tenpai_ - mix_log_z_total_
        );
        for (int f = 0; f < kTileFaces; ++f) {
            out_e_cnt[f] = w_bag * e_bag[f] + w_bonus * e_t[f];
        }
        return true;
    }
    if ((mix_log_z_tenpai_ - mix_log_z_bag_) >= detail::kSharedNegZeroNonTenpaiTol) {
        for (int f = 0; f < kTileFaces; ++f) {
            out_e_cnt[f] = e_t[f];
        }
        return true;
    }
    const double w_bag = std::exp(mix_log_z_bag_ - mix_log_z_total_);
    const double one_minus_eb =
        std::isfinite(mix_spec_.mix_b1) ? (-std::expm1(mix_spec_.mix_b1)) : 1.0;
    const double w_neg = one_minus_eb * std::exp(mix_log_z_tenpai_ - mix_log_z_total_);
    for (int f = 0; f < kTileFaces; ++f) {
        const double val = w_bag * e_bag[f] - w_neg * e_t[f];
        out_e_cnt[f] = (val > 0.0) ? val : 0.0;
    }
    return true;
}

// Exact single-seat mixture pseudolikelihood loss & analytical gradients (Report #6 §4.1-§4.2):
//   - Two-branch: grad_b0 = pi_0 - rho_0, grad_b1 = pi_1 - rho_1,
//                 grad_theta0 = pi_0 * E_bag[H] - rho_0 * h*,
//                 grad_theta1 = pi_1 * E_T[H] - rho_1 * h*.
//   - Shared-theta: grad_b0 = 0, grad_b1 = P(T | r) - 1_{T(h*)},
//                   grad_theta0 = E_mix[H] - h*, grad_theta1 = 0.
struct SeatMixturePlGrad {
    double nll = 0.0;
    double pi_tenpai_branch = 0.0;
    double rho_tenpai_branch = 0.0;
    double grad_b0 = 0.0;
    double grad_b1 = 0.0;
    std::array<double, kTileFaces> grad_theta0{};
    std::array<double, kTileFaces> grad_theta1{};
    bool valid = false;
};

inline bool eval_seat_mixture_pl_grad(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const SeatSpec& seat,
    const u8 r34[kTileFaces],
    const u8 h_true34[kTileFaces],
    SeatModelWorkspace& ws,
    SeatMixturePlGrad& out
) {
    out = SeatMixturePlGrad{};
    if (r34 == nullptr || h_true34 == nullptr) {
        return false;
    }
    if (!ws.prepare_with_automata(fast_dfa, marked_aut, seat, r34, true)) {
        return false;
    }
    const double log_q = ws.eval_log_q(h_true34);
    if (!std::isfinite(log_q)) {
        return false;
    }
    out.nll = -log_q;

    if (seat.use_tenpai_mixture && !seat.mix_shared_theta) {
        const double lzt = ws.log_z_total();
        const double pi_0 =
            ws.mix_bag_valid() ? std::exp((seat.mix_b0 + ws.mix_log_z_bag()) - lzt) : 0.0;
        const double pi_1 =
            ws.mix_tenpai_valid() ? std::exp((seat.mix_b1 + ws.mix_log_z_tenpai()) - lzt) : 0.0;

        const bool is_t = HalfSuitGenbutsuWitness::global().accepts(
            h_true34,
            seat.rc_o,
            seat.genbutsu_mask,
            seat.allow_chiitoi,
            seat.allow_kokushi
        );
        const double dot0 = detail::dot_theta_hand(seat.theta, h_true34);
        const double term0 = (std::isfinite(seat.mix_b0) && std::isfinite(dot0))
            ? (seat.mix_b0 + dot0)
            : detail::kNegInf;
        const double dot1 =
            is_t ? detail::dot_theta_hand(seat.theta_tenpai, h_true34) : detail::kNegInf;
        const double term1 = (is_t && std::isfinite(seat.mix_b1) && std::isfinite(dot1))
            ? (seat.mix_b1 + dot1)
            : detail::kNegInf;
        const double log_a = detail::logaddexp(term0, term1);
        const double rho_0 = std::isfinite(term0) ? std::exp(term0 - log_a) : 0.0;
        const double rho_1 = std::isfinite(term1) ? std::exp(term1 - log_a) : 0.0;

        double e_bag[kTileFaces] = {};
        double e_tenpai[kTileFaces] = {};
        if (ws.mix_bag_valid() && !ws.compute_mix_bag_marginals(e_bag)) {
            return false;
        }
        if (ws.mix_tenpai_valid() && !ws.compute_mix_tenpai_marginals(e_tenpai)) {
            return false;
        }
        out.pi_tenpai_branch = pi_1;
        out.rho_tenpai_branch = rho_1;
        out.grad_b0 = pi_0 - rho_0;
        out.grad_b1 = pi_1 - rho_1;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const double hf = static_cast<double>(h_true34[f]);
            out.grad_theta0[fi] = pi_0 * e_bag[f] - rho_0 * hf;
            out.grad_theta1[fi] = pi_1 * e_tenpai[f] - rho_1 * hf;
        }
        out.valid = true;
        return true;
    }

    if (seat.use_tenpai_mixture && seat.mix_shared_theta) {
        const bool is_t = HalfSuitGenbutsuWitness::global().accepts(
            h_true34,
            seat.rc_o,
            seat.genbutsu_mask,
            seat.allow_chiitoi,
            seat.allow_kokushi
        );
        double p_t = 0.0;
        if (ws.mix_tenpai_valid() && std::isfinite(seat.mix_b1)) {
            if (seat.mix_b1 < 0.0 && ws.mix_bag_valid() &&
                (ws.mix_log_z_tenpai() - ws.mix_log_z_bag()) >=
                    detail::kSharedNegZeroNonTenpaiTol) {
                p_t = 1.0;
            } else {
                p_t = std::exp((seat.mix_b1 + ws.mix_log_z_tenpai()) - ws.log_z_total());
                if (p_t < 0.0) {
                    p_t = 0.0;
                } else if (p_t > 1.0) {
                    p_t = 1.0;
                }
            }
        }
        double e_mix[kTileFaces] = {};
        if (!ws.compute_face_marginals(e_mix)) {
            return false;
        }
        out.pi_tenpai_branch = p_t;
        out.rho_tenpai_branch = is_t ? 1.0 : 0.0;
        out.grad_b0 = 0.0;
        out.grad_b1 = p_t - (is_t ? 1.0 : 0.0);
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            out.grad_theta0[fi] = e_mix[f] - static_cast<double>(h_true34[f]);
            out.grad_theta1[fi] = 0.0;
        }
        out.valid = true;
        return true;
    }

    double e_cnt[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_cnt)) {
        return false;
    }
    out.pi_tenpai_branch = seat.tenpai_required ? 1.0 : 0.0;
    out.rho_tenpai_branch = seat.tenpai_required ? 1.0 : 0.0;
    out.grad_b0 = 0.0;
    out.grad_b1 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        out.grad_theta0[fi] = e_cnt[f] - static_cast<double>(h_true34[f]);
        out.grad_theta1[fi] = 0.0;
    }
    out.valid = true;
    return true;
}
}  // namespace hydra3::v8_joint_dfa
