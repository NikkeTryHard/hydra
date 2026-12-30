#pragma once

namespace hydra3::v8_joint_dfa {

// Exact log-potential log a_i(h) for standard bag/tenpai seats and Primitive A2 additive
// Bag+Tenpai mixtures (Report #6 section 4.1-4.2):
//   - Standard bag/tenpai: theta^T h (with T(h) gate if tenpai_required),
//   - Shared-theta mixture: theta^T h + mix_b1 * 1_{T(h)},
//   - Two-branch mixture: logaddexp(mix_b0 + theta^T h, mix_b1 + theta_tenpai^T h) if T(h)
//                         else mix_b0 + theta^T h.
// Returns -inf if h34 violates tile counts/size or structural/support constraints.
inline double seat_log_potential(const SeatSpec& s, const u8 h34[kTileFaces]) noexcept {
    if (h34 == nullptr || s.rc_o < 0 || s.rc_o > kMaxConcealed) {
        return detail::kNegInf;
    }
    if (!detail::is_valid_theta_array(s.theta)) {
        return detail::kNegInf;
    }
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        if (h34[t] > 4U) {
            return detail::kNegInf;
        }
        tot += static_cast<int>(h34[t]);
    }
    if (tot != s.rc_o) {
        return detail::kNegInf;
    }
    if (s.use_tenpai_mixture) {
        if (!detail::is_valid_bias(s.mix_b1)) {
            return detail::kNegInf;
        }
        const bool is_t =
            HalfSuitGenbutsuWitness::global()
                .accepts(h34, s.rc_o, s.genbutsu_mask, s.allow_chiitoi, s.allow_kokushi);
        if (s.mix_shared_theta) {
            const double dot0 = detail::dot_theta_hand(s.theta, h34);
            if (!std::isfinite(dot0)) {
                return detail::kNegInf;
            }
            if (!is_t) {
                return dot0;
            }
            return std::isfinite(s.mix_b1) ? (dot0 + s.mix_b1) : detail::kNegInf;
        }
        if (!detail::is_valid_bias(s.mix_b0) || !detail::is_valid_theta_array(s.theta_tenpai)) {
            return detail::kNegInf;
        }
        const double dot0 = detail::dot_theta_hand(s.theta, h34);
        const double term0 =
            (std::isfinite(s.mix_b0) && std::isfinite(dot0)) ? (s.mix_b0 + dot0) : detail::kNegInf;
        if (!is_t) {
            return term0;
        }
        const double dot1 = detail::dot_theta_hand(s.theta_tenpai, h34);
        const double term1 =
            (std::isfinite(s.mix_b1) && std::isfinite(dot1)) ? (s.mix_b1 + dot1) : detail::kNegInf;
        return detail::logaddexp(term0, term1);
    }
    const double dot0 = detail::dot_theta_hand(s.theta, h34);
    if (!std::isfinite(dot0)) {
        return detail::kNegInf;
    }
    if (!s.tenpai_required) {
        return dot0;
    }
    if (!HalfSuitGenbutsuWitness::global()
             .accepts(h34, s.rc_o, s.genbutsu_mask, s.allow_chiitoi, s.allow_kokushi)) {
        return detail::kNegInf;
    }
    return dot0;
}

inline bool seat_accepts(const SeatSpec& spec, const u8 h34[kTileFaces]) noexcept {
    return std::isfinite(seat_log_potential(spec, h34));
}

struct SeatRootDpCache {
    bool valid = false;
    bool has_bag = false;
    bool has_tenpai = false;
    bool tenpai_provably_empty = false;
    int mode = 0;
    int rc_o = 0;
    u64 genbutsu_mask = 0ULL;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;
    bool mix_shared_theta = true;
    bool include_copy_mult = true;
    double mix_b1 = 0.0;
    std::array<double, kTileFaces> theta{};
    std::array<double, kTileFaces> theta_tenpai{};
    u8 root_avail[kTileFaces] = {};
    BagRootDpCache bag{};
    MarkedRootDpCache tenpai{};
};

// Unified single-seat workspace automatically dispatching to:
//   - UnconstrainedBagWorkspace when !use_tenpai_mixture && !tenpai_required,
//   - fast 22.09 KiB UnifiedTenpaiDfaWorkspace when tenpai_required without genbutsu/toggles,
//   - MarkedGenbutsuWorkspace when genbutsu_mask != 0 or custom chiitoi/kokushi toggles
//     (automatically using L1-resident UnifiedTenpaiAutomaton per group with group_g_mask == 0),
//   - exact additive Bag+Tenpai mixture (kModeMixture, Report #6 section 4) when use_tenpai_mixture.
class SeatModelWorkspace {
public:
    bool prepare(
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity = true
    );

    void capture_root_cache(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 root_avail34[kTileFaces],
        bool include_copy_multiplicity,
        SeatRootDpCache& cache
    );

    bool prepare_with_root_cache(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity,
        const SeatRootDpCache& cache
    );

    bool prepare_with_automata(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity = true
    );

    bool has_valid_hand() const noexcept;

    double log_z_total() const noexcept;

    bool sample(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb = nullptr) const noexcept;

    double eval_log_q(const u8 h34[kTileFaces]) const noexcept;

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept;

    bool is_mixture_mode() const noexcept;

    bool mix_bag_valid() const noexcept;

    bool mix_tenpai_valid() const noexcept;

    double mix_log_z_bag() const noexcept;

    double mix_log_z_tenpai() const noexcept;

    bool compute_mix_bag_marginals(double out_e_cnt[kTileFaces]) const noexcept;

    bool compute_mix_tenpai_marginals(double out_e_cnt[kTileFaces]) const noexcept;

private:
    static constexpr int kModeNone = 0;
    static constexpr int kModeBag = 1;
    static constexpr int kModeFastTenpai = 2;
    static constexpr int kModeMarkedTenpai = 3;
    static constexpr int kModeMixture = 4;

    bool prepare_mixture(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity
    );

    static bool matches_root_cache(
        const SeatSpec& spec,
        bool include_copy_multiplicity,
        const SeatRootDpCache& cache
    ) noexcept;

    bool prepare_mixture_with_root_cache(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity,
        const SeatRootDpCache& cache
    );

    bool sample_tenpai_sub(u64& rng, u8 out_h34[kTileFaces]) const noexcept;

    bool compute_tenpai_sub_marginals(double out_e_cnt[kTileFaces]) const noexcept;

    double eval_log_q_mixture(const u8 h34[kTileFaces]) const noexcept;

    bool sample_mixture(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb) const noexcept;

    bool compute_face_marginals_mixture(double out_e_cnt[kTileFaces]) const noexcept;

    int mode_ = kModeNone;
    int rc_o_ = 0;
    double theta_shift_ = 0.0;
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const MarkedGenbutsuAutomaton* marked_aut_ = nullptr;
    SeatSpec mix_spec_{};
    u8 mix_avail_[kTileFaces] = {};
    bool mix_include_copy_mult_ = true;
    bool mix_bag_valid_ = false;
    bool mix_tenpai_valid_ = false;
    int mix_tenpai_submode_ = kModeNone;
    double mix_log_z_bag_ = detail::kNegInf;
    double mix_log_z_tenpai_ = detail::kNegInf;
    double mix_log_z_total_ = detail::kNegInf;
    UnconstrainedBagWorkspace bag_ws_{};
    hydra3::v8_dfa::UnifiedTenpaiDfaWorkspace fast_ws_{};
    MarkedGenbutsuWorkspace marked_ws_{};
};

inline bool SeatModelWorkspace::prepare(
    const SeatSpec& spec,
    const u8 avail34[kTileFaces],
    bool include_copy_multiplicity
) {
    return prepare_with_automata(
        UnifiedTenpaiDfa::global(),
        MarkedGenbutsuAutomaton::global(),
        spec,
        avail34,
        include_copy_multiplicity
    );
}

inline void SeatModelWorkspace::capture_root_cache(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const SeatSpec& spec,
    const u8 root_avail34[kTileFaces],
    bool include_copy_multiplicity,
    SeatRootDpCache& cache
) {
    cache.valid = false;
    cache.has_bag = false;
    cache.has_tenpai = false;
    cache.tenpai_provably_empty = false;
    cache.bag.valid = false;
    cache.tenpai.valid = false;
    const bool mode_matches_spec = spec.use_tenpai_mixture
        ? (mode_ == kModeMixture)
        : (!spec.tenpai_required ? (mode_ == kModeBag)
                                 : (mode_ == kModeFastTenpai || mode_ == kModeMarkedTenpai));
    if (mode_ == kModeNone || !mode_matches_spec || root_avail34 == nullptr) {
        return;
    }
    cache.mode = mode_;
    cache.rc_o = spec.rc_o;
    cache.genbutsu_mask = spec.genbutsu_mask;
    cache.allow_chiitoi = spec.allow_chiitoi;
    cache.allow_kokushi = spec.allow_kokushi;
    cache.mix_shared_theta = spec.mix_shared_theta;
    cache.include_copy_mult = include_copy_multiplicity;
    cache.mix_b1 = spec.mix_b1;
    cache.theta = spec.theta;
    cache.theta_tenpai = spec.theta_tenpai;
    for (int t = 0; t < kTileFaces; ++t) {
        cache.root_avail[t] = (root_avail34[t] > 4U) ? 4U : root_avail34[t];
    }

    if (mode_ == kModeBag) {
        bag_ws_.capture_root_cache(cache.bag);
        cache.has_bag = cache.bag.valid;
        cache.valid = cache.has_bag;
        return;
    }
    if (mode_ == kModeMarkedTenpai) {
        marked_ws_.capture_root_cache(cache.tenpai);
        cache.has_tenpai = cache.tenpai.valid;
        cache.valid = cache.has_tenpai;
        return;
    }
    if (mode_ == kModeFastTenpai) {
        if (marked_ws_.prepare(
                marked_aut,
                spec.rc_o,
                root_avail34,
                spec.theta,
                spec.genbutsu_mask,
                spec.allow_chiitoi,
                spec.allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            )) {
            marked_ws_.capture_root_cache(cache.tenpai);
            cache.has_tenpai = cache.tenpai.valid;
        }
        cache.valid = cache.has_tenpai;
        return;
    }
    if (mode_ == kModeMixture) {
        if (mix_bag_valid_) {
            bag_ws_.capture_root_cache(cache.bag);
            cache.has_bag = cache.bag.valid;
        }
        if (mix_tenpai_valid_) {
            if (mix_tenpai_submode_ == kModeMarkedTenpai) {
                marked_ws_.capture_root_cache(cache.tenpai);
                cache.has_tenpai = cache.tenpai.valid;
            } else if (mix_tenpai_submode_ == kModeFastTenpai) {
                const std::array<double, kTileFaces>& theta_t =
                    spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
                if (marked_ws_.prepare(
                        marked_aut,
                        spec.rc_o,
                        root_avail34,
                        theta_t,
                        spec.genbutsu_mask,
                        spec.allow_chiitoi,
                        spec.allow_kokushi,
                        include_copy_multiplicity,
                        &fast_dfa
                    )) {
                    marked_ws_.capture_root_cache(cache.tenpai);
                    cache.has_tenpai = cache.tenpai.valid;
                }
            }
        } else if (std::isfinite(spec.mix_b1) && hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o)) {
            const std::array<double, kTileFaces>& theta_t =
                spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
            bool theta_reasonable = true;
            for (int t = 0; t < kTileFaces; ++t) {
                const double th = theta_t[static_cast<std::size_t>(t)];
                if (std::isfinite(th) && std::fabs(th) >= 1.0e6) {
                    theta_reasonable = false;
                    break;
                }
            }
            if (theta_reasonable) {
                cache.tenpai_provably_empty = true;
            }
        }
        cache.valid = cache.has_bag || cache.has_tenpai || cache.tenpai_provably_empty;
    }
}

inline bool SeatModelWorkspace::prepare_with_root_cache(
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
    mode_ = kModeNone;
    rc_o_ = 0;
    theta_shift_ = 0.0;
    fast_dfa_ = &fast_dfa;
    marked_aut_ = &marked_aut;
    mix_bag_valid_ = false;
    mix_tenpai_valid_ = false;
    mix_tenpai_submode_ = kModeNone;
    mix_log_z_bag_ = detail::kNegInf;
    mix_log_z_tenpai_ = detail::kNegInf;
    mix_log_z_total_ = detail::kNegInf;

    if (!detail::is_valid_theta_array(spec.theta)) {
        return false;
    }
    if (spec.use_tenpai_mixture) {
        return prepare_mixture_with_root_cache(
            fast_dfa,
            marked_aut,
            spec,
            avail34,
            include_copy_multiplicity,
            cache
        );
    }
    if (!spec.tenpai_required) {
        const bool ok = cache.has_bag
            ? bag_ws_.prepare_from_root_cache(
                  spec.rc_o,
                  avail34,
                  spec.theta,
                  include_copy_multiplicity,
                  cache.bag
              )
            : bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity);
        if (!ok) {
            return false;
        }
        mode_ = kModeBag;
        rc_o_ = spec.rc_o;
        return true;
    }
    if (!hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o)) {
        return false;
    }
    if (cache.has_tenpai) {
        if (!marked_ws_.prepare_from_root_cache(
                marked_aut,
                fast_dfa,
                spec.rc_o,
                avail34,
                spec.theta,
                spec.genbutsu_mask,
                spec.allow_chiitoi,
                spec.allow_kokushi,
                include_copy_multiplicity,
                cache.tenpai
            )) {
            return false;
        }
        mode_ = kModeMarkedTenpai;
        rc_o_ = spec.rc_o;
        return true;
    }
    return prepare_with_automata(fast_dfa, marked_aut, spec, avail34, include_copy_multiplicity);
}

inline bool SeatModelWorkspace::prepare_with_automata(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const SeatSpec& spec,
    const u8 avail34[kTileFaces],
    bool include_copy_multiplicity
) {
    mode_ = kModeNone;
    rc_o_ = 0;
    theta_shift_ = 0.0;
    fast_dfa_ = &fast_dfa;
    marked_aut_ = &marked_aut;
    mix_bag_valid_ = false;
    mix_tenpai_valid_ = false;
    mix_tenpai_submode_ = kModeNone;
    mix_log_z_bag_ = detail::kNegInf;
    mix_log_z_tenpai_ = detail::kNegInf;
    mix_log_z_total_ = detail::kNegInf;

    if (avail34 == nullptr || !detail::is_valid_theta_array(spec.theta)) {
        return false;
    }
    if (spec.use_tenpai_mixture) {
        return prepare_mixture(fast_dfa, marked_aut, spec, avail34, include_copy_multiplicity);
    }
    if (!spec.tenpai_required) {
        if (!bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity)) {
            return false;
        }
        mode_ = kModeBag;
        rc_o_ = spec.rc_o;
        return true;
    }
    if (!hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o)) {
        return false;
    }
    const bool use_fast = (spec.genbutsu_mask == 0ULL) &&
        (spec.rc_o != 13 || (spec.allow_chiitoi && spec.allow_kokushi)) &&
        !detail::theta_span_exceeds_odds_range(spec.theta, avail34);
    if (use_fast) {
        double shifted_odds[kTileFaces] = {};
        double shift = 0.0;
        if (!detail::shift_theta_to_odds(spec.theta, avail34, shifted_odds, shift)) {
            return false;
        }
        if (!fast_ws_
                 .prepare(fast_dfa, spec.rc_o, avail34, shifted_odds, include_copy_multiplicity)) {
            return false;
        }
        const double lz = fast_ws_.log_z_total();
        if (!std::isfinite(lz + static_cast<double>(spec.rc_o) * shift)) {
            return false;
        }
        mode_ = kModeFastTenpai;
        rc_o_ = spec.rc_o;
        theta_shift_ = shift;
        return true;
    }
    if (!marked_ws_.prepare(
            marked_aut,
            spec.rc_o,
            avail34,
            spec.theta,
            spec.genbutsu_mask,
            spec.allow_chiitoi,
            spec.allow_kokushi,
            include_copy_multiplicity,
            &fast_dfa
        )) {
        return false;
    }
    mode_ = kModeMarkedTenpai;
    rc_o_ = spec.rc_o;
    return true;
}

inline bool SeatModelWorkspace::has_valid_hand() const noexcept {
    if (mode_ == kModeBag) {
        return bag_ws_.has_valid_hand();
    }
    if (mode_ == kModeFastTenpai) {
        return fast_ws_.has_valid_hand();
    }
    if (mode_ == kModeMarkedTenpai) {
        return marked_ws_.has_valid_hand();
    }
    if (mode_ == kModeMixture) {
        return std::isfinite(mix_log_z_total_);
    }
    return false;
}
}  // namespace hydra3::v8_joint_dfa
