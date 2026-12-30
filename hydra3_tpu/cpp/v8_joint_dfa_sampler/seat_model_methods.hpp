#pragma once

namespace hydra3::v8_joint_dfa {
inline double SeatModelWorkspace::log_z_total() const noexcept {
    if (mode_ == kModeBag) {
        return bag_ws_.log_z_total();
    }
    if (mode_ == kModeFastTenpai) {
        const double lz = fast_ws_.log_z_total();
        return std::isfinite(lz) ? (lz + static_cast<double>(rc_o_) * theta_shift_)
                                 : detail::kNegInf;
    }
    if (mode_ == kModeMarkedTenpai) {
        return marked_ws_.log_z_total();
    }
    if (mode_ == kModeMixture) {
        return mix_log_z_total_;
    }
    return detail::kNegInf;
}

inline bool SeatModelWorkspace::sample(
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    if (mode_ == kModeBag) {
        return bag_ws_.sample(rng, out_h34, out_log_q_fb);
    }
    if (mode_ == kModeFastTenpai) {
        return fast_ws_.sample(*fast_dfa_, rng, out_h34, out_log_q_fb);
    }
    if (mode_ == kModeMarkedTenpai) {
        return marked_ws_.sample(*marked_aut_, rng, out_h34, out_log_q_fb);
    }
    if (mode_ == kModeMixture) {
        return sample_mixture(rng, out_h34, out_log_q_fb);
    }
    return false;
}

inline double SeatModelWorkspace::eval_log_q(const u8 h34[kTileFaces]) const noexcept {
    if (mode_ == kModeBag) {
        return bag_ws_.eval_log_q(h34);
    }
    if (mode_ == kModeFastTenpai) {
        return fast_ws_.eval_log_q(*fast_dfa_, h34);
    }
    if (mode_ == kModeMarkedTenpai) {
        return marked_ws_.eval_log_q(*marked_aut_, h34);
    }
    if (mode_ == kModeMixture) {
        return eval_log_q_mixture(h34);
    }
    return detail::kNegInf;
}

inline bool SeatModelWorkspace::compute_face_marginals(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (mode_ == kModeBag) {
        return bag_ws_.compute_face_marginals(out_e_cnt);
    }
    if (mode_ == kModeFastTenpai) {
        return fast_ws_.compute_face_marginals(*fast_dfa_, out_e_cnt);
    }
    if (mode_ == kModeMarkedTenpai) {
        return marked_ws_.compute_face_marginals(*marked_aut_, out_e_cnt);
    }
    if (mode_ == kModeMixture) {
        return compute_face_marginals_mixture(out_e_cnt);
    }
    return false;
}
}  // namespace hydra3::v8_joint_dfa
