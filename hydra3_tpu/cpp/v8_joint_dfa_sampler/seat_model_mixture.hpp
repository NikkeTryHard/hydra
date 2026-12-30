#pragma once

namespace hydra3::v8_joint_dfa {

inline bool SeatModelWorkspace::is_mixture_mode() const noexcept {
    return mode_ == kModeMixture;
}

inline bool SeatModelWorkspace::mix_bag_valid() const noexcept {
    return mode_ == kModeMixture && mix_bag_valid_;
}

inline bool SeatModelWorkspace::mix_tenpai_valid() const noexcept {
    return mode_ == kModeMixture && mix_tenpai_valid_;
}

inline double SeatModelWorkspace::mix_log_z_bag() const noexcept {
    return (mode_ == kModeMixture && mix_bag_valid_) ? mix_log_z_bag_ : detail::kNegInf;
}

inline double SeatModelWorkspace::mix_log_z_tenpai() const noexcept {
    return (mode_ == kModeMixture && mix_tenpai_valid_) ? mix_log_z_tenpai_ : detail::kNegInf;
}

inline bool SeatModelWorkspace::compute_mix_bag_marginals(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (mode_ != kModeMixture || !mix_bag_valid_) {
        return false;
    }
    return bag_ws_.compute_face_marginals(out_e_cnt);
}

inline bool SeatModelWorkspace::compute_mix_tenpai_marginals(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (mode_ != kModeMixture || !mix_tenpai_valid_) {
        return false;
    }
    return compute_tenpai_sub_marginals(out_e_cnt);
}

inline bool SeatModelWorkspace::prepare_mixture(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const SeatSpec& spec,
    const u8 avail34[kTileFaces],
    bool include_copy_multiplicity
) {
    if (spec.rc_o < 0 || spec.rc_o > kMaxConcealed || !detail::is_valid_bias(spec.mix_b1)) {
        return false;
    }
    if (!spec.mix_shared_theta &&
        (!detail::is_valid_bias(spec.mix_b0) || !detail::is_valid_theta_array(spec.theta_tenpai))) {
        return false;
    }

    mix_spec_ = spec;
    mix_include_copy_mult_ = include_copy_multiplicity;
    for (int t = 0; t < kTileFaces; ++t) {
        mix_avail_[t] = (avail34[t] > 4U) ? 4U : avail34[t];
    }

    if (spec.mix_shared_theta || std::isfinite(spec.mix_b0)) {
        if (bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity)) {
            mix_bag_valid_ = true;
            mix_log_z_bag_ = bag_ws_.log_z_total();
        }
    }

    const bool want_tenpai = hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o) &&
        (spec.mix_shared_theta ? mix_bag_valid_ : std::isfinite(spec.mix_b1));
    if (want_tenpai) {
        const std::array<double, kTileFaces>& theta_t =
            spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
        const bool use_fast = (spec.genbutsu_mask == 0ULL) &&
            (spec.rc_o != 13 || (spec.allow_chiitoi && spec.allow_kokushi)) &&
            !detail::theta_span_exceeds_odds_range(theta_t, avail34);
        if (use_fast) {
            double shifted_odds[kTileFaces] = {};
            double shift = 0.0;
            if (detail::shift_theta_to_odds(theta_t, avail34, shifted_odds, shift) &&
                fast_ws_.prepare(
                    fast_dfa,
                    spec.rc_o,
                    avail34,
                    shifted_odds,
                    include_copy_multiplicity
                )) {
                const double lz = fast_ws_.log_z_total() + static_cast<double>(spec.rc_o) * shift;
                if (std::isfinite(lz)) {
                    mix_tenpai_valid_ = true;
                    mix_tenpai_submode_ = kModeFastTenpai;
                    theta_shift_ = shift;
                    mix_log_z_tenpai_ = lz;
                }
            }
        } else if (
            marked_ws_.prepare(
                marked_aut,
                spec.rc_o,
                avail34,
                theta_t,
                spec.genbutsu_mask,
                spec.allow_chiitoi,
                spec.allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            )
        ) {
            const double lz = marked_ws_.log_z_total();
            if (std::isfinite(lz)) {
                mix_tenpai_valid_ = true;
                mix_tenpai_submode_ = kModeMarkedTenpai;
                mix_log_z_tenpai_ = lz;
            }
        }
    }

    if (!spec.mix_shared_theta) {
        const double lt0 = mix_bag_valid_ ? (spec.mix_b0 + mix_log_z_bag_) : detail::kNegInf;
        const double lt1 = mix_tenpai_valid_ ? (spec.mix_b1 + mix_log_z_tenpai_) : detail::kNegInf;
        mix_log_z_total_ = detail::logaddexp(lt0, lt1);
    } else {
        if (!mix_bag_valid_) {
            return false;
        }
        if (!mix_tenpai_valid_ || spec.mix_b1 == 0.0) {
            mix_log_z_total_ = mix_log_z_bag_;
        } else if (spec.mix_b1 > 0.0) {
            mix_log_z_total_ = detail::logaddexp(
                mix_log_z_bag_,
                detail::log_expm1_pos(spec.mix_b1) + mix_log_z_tenpai_
            );
        } else {
            const double diff = mix_log_z_tenpai_ - mix_log_z_bag_;
            if (diff >= detail::kSharedNegZeroNonTenpaiTol) {
                mix_log_z_total_ = std::isfinite(spec.mix_b1) ? (mix_log_z_tenpai_ + spec.mix_b1)
                                                              : detail::kNegInf;
            } else {
                const double log_z_nontenpai = mix_log_z_bag_ + std::log(-std::expm1(diff));
                const double log_z_tenpai_scaled = std::isfinite(spec.mix_b1)
                    ? (mix_log_z_tenpai_ + spec.mix_b1)
                    : detail::kNegInf;
                mix_log_z_total_ = detail::logaddexp(log_z_nontenpai, log_z_tenpai_scaled);
            }
        }
    }
    if (!std::isfinite(mix_log_z_total_)) {
        return false;
    }
    mode_ = kModeMixture;
    rc_o_ = spec.rc_o;
    return true;
}

inline bool SeatModelWorkspace::matches_root_cache(
    const SeatSpec& spec,
    bool include_copy_multiplicity,
    const SeatRootDpCache& cache
) noexcept {
    if (!cache.valid || cache.rc_o != spec.rc_o || cache.genbutsu_mask != spec.genbutsu_mask ||
        cache.allow_chiitoi != spec.allow_chiitoi || cache.allow_kokushi != spec.allow_kokushi ||
        cache.include_copy_mult != include_copy_multiplicity ||
        std::memcmp(&spec.mix_b1, &cache.mix_b1, sizeof(double)) != 0 ||
        std::memcmp(spec.theta.data(), cache.theta.data(), sizeof(double) * kTileFaces) != 0 ||
        std::memcmp(
            spec.theta_tenpai.data(),
            cache.theta_tenpai.data(),
            sizeof(double) * kTileFaces
        ) != 0) {
        return false;
    }
    if (spec.use_tenpai_mixture) {
        return cache.mode == kModeMixture && cache.mix_shared_theta == spec.mix_shared_theta;
    }
    if (!spec.tenpai_required) {
        return cache.mode == kModeBag;
    }
    return (cache.mode == kModeFastTenpai) || (cache.mode == kModeMarkedTenpai);
}

inline bool SeatModelWorkspace::prepare_mixture_with_root_cache(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const SeatSpec& spec,
    const u8 avail34[kTileFaces],
    bool include_copy_multiplicity,
    const SeatRootDpCache& cache
) {
    if (!matches_root_cache(spec, include_copy_multiplicity, cache) || avail34 == nullptr) {
        return prepare_with_automata(
            fast_dfa,
            marked_aut,
            spec,
            avail34,
            include_copy_multiplicity
        );
    }
    if (spec.rc_o < 0 || spec.rc_o > kMaxConcealed || !detail::is_valid_bias(spec.mix_b1)) {
        return false;
    }
    if (!spec.mix_shared_theta &&
        (!detail::is_valid_bias(spec.mix_b0) || !detail::is_valid_theta_array(spec.theta_tenpai))) {
        return false;
    }

    mix_spec_ = spec;
    mix_include_copy_mult_ = include_copy_multiplicity;
    bool is_subset_of_root = true;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
        mix_avail_[t] = a;
        if (a > cache.root_avail[t]) {
            is_subset_of_root = false;
        }
    }

    if (spec.mix_shared_theta || std::isfinite(spec.mix_b0)) {
        const bool bag_ok = cache.has_bag
            ? bag_ws_.prepare_from_root_cache(
                  spec.rc_o,
                  avail34,
                  spec.theta,
                  include_copy_multiplicity,
                  cache.bag
              )
            : bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity);
        if (bag_ok) {
            mix_bag_valid_ = true;
            mix_log_z_bag_ = bag_ws_.log_z_total();
        }
    }

    const bool skip_empty_tenpai = is_subset_of_root && cache.tenpai_provably_empty;
    const bool want_tenpai = !skip_empty_tenpai &&
        hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o) &&
        (spec.mix_shared_theta ? mix_bag_valid_ : std::isfinite(spec.mix_b1));
    if (want_tenpai) {
        const std::array<double, kTileFaces>& theta_t =
            spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
        if (cache.has_tenpai) {
            if (marked_ws_.prepare_from_root_cache(
                    marked_aut,
                    fast_dfa,
                    spec.rc_o,
                    avail34,
                    theta_t,
                    spec.genbutsu_mask,
                    spec.allow_chiitoi,
                    spec.allow_kokushi,
                    include_copy_multiplicity,
                    cache.tenpai
                )) {
                const double lz = marked_ws_.log_z_total();
                if (std::isfinite(lz)) {
                    mix_tenpai_valid_ = true;
                    mix_tenpai_submode_ = kModeMarkedTenpai;
                    mix_log_z_tenpai_ = lz;
                }
            }
        } else if (
            marked_ws_.prepare(
                marked_aut,
                spec.rc_o,
                avail34,
                theta_t,
                spec.genbutsu_mask,
                spec.allow_chiitoi,
                spec.allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            )
        ) {
            const double lz = marked_ws_.log_z_total();
            if (std::isfinite(lz)) {
                mix_tenpai_valid_ = true;
                mix_tenpai_submode_ = kModeMarkedTenpai;
                mix_log_z_tenpai_ = lz;
            }
        }
    }

    if (!spec.mix_shared_theta) {
        const double lt0 = mix_bag_valid_ ? (spec.mix_b0 + mix_log_z_bag_) : detail::kNegInf;
        const double lt1 = mix_tenpai_valid_ ? (spec.mix_b1 + mix_log_z_tenpai_) : detail::kNegInf;
        mix_log_z_total_ = detail::logaddexp(lt0, lt1);
    } else {
        if (!mix_bag_valid_) {
            return false;
        }
        if (!mix_tenpai_valid_ || spec.mix_b1 == 0.0) {
            mix_log_z_total_ = mix_log_z_bag_;
        } else if (spec.mix_b1 > 0.0) {
            mix_log_z_total_ = detail::logaddexp(
                mix_log_z_bag_,
                detail::log_expm1_pos(spec.mix_b1) + mix_log_z_tenpai_
            );
        } else {
            const double diff = mix_log_z_tenpai_ - mix_log_z_bag_;
            if (diff >= detail::kSharedNegZeroNonTenpaiTol) {
                mix_log_z_total_ = std::isfinite(spec.mix_b1) ? (mix_log_z_tenpai_ + spec.mix_b1)
                                                              : detail::kNegInf;
            } else {
                const double log_z_nontenpai = mix_log_z_bag_ + std::log(-std::expm1(diff));
                const double log_z_tenpai_scaled = std::isfinite(spec.mix_b1)
                    ? (mix_log_z_tenpai_ + spec.mix_b1)
                    : detail::kNegInf;
                mix_log_z_total_ = detail::logaddexp(log_z_nontenpai, log_z_tenpai_scaled);
            }
        }
    }
    if (!std::isfinite(mix_log_z_total_)) {
        return false;
    }
    mode_ = kModeMixture;
    rc_o_ = spec.rc_o;
    return true;
}

inline bool SeatModelWorkspace::sample_tenpai_sub(u64& rng, u8 out_h34[kTileFaces]) const noexcept {
    if (mix_tenpai_submode_ == kModeFastTenpai) {
        return fast_ws_.sample(*fast_dfa_, rng, out_h34, nullptr);
    }
    if (mix_tenpai_submode_ == kModeMarkedTenpai) {
        return marked_ws_.sample(*marked_aut_, rng, out_h34, nullptr);
    }
    return false;
}

inline bool SeatModelWorkspace::compute_tenpai_sub_marginals(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (mix_tenpai_submode_ == kModeFastTenpai) {
        return fast_ws_.compute_face_marginals(*fast_dfa_, out_e_cnt);
    }
    if (mix_tenpai_submode_ == kModeMarkedTenpai) {
        return marked_ws_.compute_face_marginals(*marked_aut_, out_e_cnt);
    }
    return false;
}

inline double SeatModelWorkspace::eval_log_q_mixture(const u8 h34[kTileFaces]) const noexcept {
    if (h34 == nullptr || !std::isfinite(mix_log_z_total_)) {
        return detail::kNegInf;
    }
    int tot = 0;
    double log_mult = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 c = h34[t];
        if (c > mix_avail_[t]) {
            return detail::kNegInf;
        }
        tot += static_cast<int>(c);
        if (mix_include_copy_mult_ && c > 0U) {
            log_mult += hydra3::v8_dfa::detail::kLogBinom[mix_avail_[t]][c];
        }
    }
    if (tot != rc_o_) {
        return detail::kNegInf;
    }
    const double lp = seat_log_potential(mix_spec_, h34);
    if (!std::isfinite(lp)) {
        return detail::kNegInf;
    }
    return lp + log_mult - mix_log_z_total_;
}

inline bool SeatModelWorkspace::sample_mixture(
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    if (out_h34 == nullptr || !std::isfinite(mix_log_z_total_)) {
        return false;
    }
    bool ok = false;
    if (!mix_spec_.mix_shared_theta) {
        if (!mix_tenpai_valid_) {
            ok = bag_ws_.sample(rng, out_h34, nullptr);
        } else if (!mix_bag_valid_) {
            ok = sample_tenpai_sub(rng, out_h34);
        } else {
            const double pi_1 = std::exp((mix_spec_.mix_b1 + mix_log_z_tenpai_) - mix_log_z_total_);
            const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
            ok = (u < pi_1) ? sample_tenpai_sub(rng, out_h34)
                            : bag_ws_.sample(rng, out_h34, nullptr);
        }
    } else if (mix_spec_.mix_b1 >= 0.0) {
        if (!mix_tenpai_valid_ || mix_spec_.mix_b1 == 0.0) {
            ok = bag_ws_.sample(rng, out_h34, nullptr);
        } else {
            const double p_bonus = std::exp(
                detail::log_expm1_pos(mix_spec_.mix_b1) + mix_log_z_tenpai_ - mix_log_z_total_
            );
            const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
            ok = (u < p_bonus) ? sample_tenpai_sub(rng, out_h34)
                               : bag_ws_.sample(rng, out_h34, nullptr);
        }
    } else {
        if (!mix_tenpai_valid_) {
            ok = bag_ws_.sample(rng, out_h34, nullptr);
        } else if ((mix_log_z_tenpai_ - mix_log_z_bag_) >= detail::kSharedNegZeroNonTenpaiTol) {
            ok = sample_tenpai_sub(rng, out_h34);
        } else {
            const double keep_prob =
                std::isfinite(mix_spec_.mix_b1) ? std::exp(mix_spec_.mix_b1) : 0.0;
            constexpr int kMaxNegRetries = 1000000;
            for (int att = 0; att < kMaxNegRetries; ++att) {
                if (!bag_ws_.sample(rng, out_h34, nullptr)) {
                    return false;
                }
                const bool is_t = HalfSuitGenbutsuWitness::global().accepts(
                    out_h34,
                    mix_spec_.rc_o,
                    mix_spec_.genbutsu_mask,
                    mix_spec_.allow_chiitoi,
                    mix_spec_.allow_kokushi
                );
                if (!is_t ||
                    (keep_prob > 0.0 && hydra3::v8_dfa::detail::uniform_unit(rng) < keep_prob)) {
                    ok = true;
                    break;
                }
            }
        }
    }
    if (!ok) {
        return false;
    }
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb = eval_log_q_mixture(out_h34);
    }
    return true;
}
}  // namespace hydra3::v8_joint_dfa
