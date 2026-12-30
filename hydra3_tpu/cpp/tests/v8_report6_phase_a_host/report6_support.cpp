#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

double dot_theta_arr(
    const std::array<double, kTileFaces>& theta,
    const std::array<u8, kTileFaces>& h34
) noexcept {
    double s = 0.0;
    for (std::size_t f = 0U; f < kTileFaces; ++f) {
        const u8 c = h34[f];
        if (c > 0U) {
            const double th = theta[f];
            if (!std::isfinite(th)) {
                return detail::kNegInf;
            }
            s += static_cast<double>(c) * th;
        }
    }
    return s;
}

double dot_theta(const std::array<double, kTileFaces>& theta, const u8 h34[kTileFaces]) noexcept {
    double s = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const u8 c = h34[f];
        if (c > 0U) {
            const double th = theta[static_cast<std::size_t>(f)];
            if (!std::isfinite(th)) {
                return detail::kNegInf;
            }
            s += static_cast<double>(c) * th;
        }
    }
    return s;
}

double hand_log_mult(
    const u8 avail34[kTileFaces],
    const u8 h34[kTileFaces],
    bool include_copy_mult
) noexcept {
    if (!include_copy_mult) {
        return 0.0;
    }
    double s = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        if (h34[f] > avail34[f] || avail34[f] > 4U) {
            return detail::kNegInf;
        }
        s += kLogBinom[avail34[f]][h34[f]];
    }
    return s;
}

int hand_dora_37(
    const u8 h34[kTileFaces],
    const u8 dora_mult34[kTileFaces],
    u8 d_meld,
    u8 red_mask3
) noexcept {
    int d = static_cast<int>(d_meld) + std::popcount(static_cast<unsigned>(red_mask3 & 7U));
    for (int f = 0; f < kTileFaces; ++f) {
        d += static_cast<int>(h34[f]) * static_cast<int>(dora_mult34[f]);
    }
    return d;
}

bool red_mask_valid_for_hand(
    const u8 avail34[kTileFaces],
    const u8 h34[kTileFaces],
    u8 red_unseen_mask3,
    u8 red_mask3
) noexcept {
    if ((red_mask3 & ~7U) != 0U) {
        return false;
    }
    if ((red_mask3 & ~red_unseen_mask3) != 0U) {
        return false;
    }
    for (int m = 0; m < 3; ++m) {
        const int f5 = kRedFace34[m];
        const bool unseen =
            (((red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U) && (avail34[f5] > 0U);
        const bool has_red = ((red_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U;
        if (has_red) {
            if (!unseen || h34[f5] == 0U) {
                return false;
            }
        } else if (unseen && h34[f5] >= avail34[f5]) {
            return false;
        }
    }
    return true;
}

// Computes exact unnormalized 37-tile weight for (h34, red_mask3) matching MarkedDoraWorkspace:
// at each unseen red-5 face f with supply r and hand count x, non-red branch multiplies by
// (1 - x/r) and red branch multiplies by (x/r) * exp(delta_red).
double single_seat_37_weight(
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    const u8 h34[kTileFaces],
    u8 red_unseen_mask3,
    u8 red_mask3,
    bool include_copy_mult,
    double delta_red
) noexcept {
    if (!red_mask_valid_for_hand(avail34, h34, red_unseen_mask3, red_mask3)) {
        return 0.0;
    }
    const double lp = dot_theta(theta, h34);
    if (!std::isfinite(lp)) {
        return 0.0;
    }
    double w = std::exp(lp + hand_log_mult(avail34, h34, include_copy_mult));
    const double exp_dr = std::exp(delta_red);
    for (int m = 0; m < 3; ++m) {
        const int f5 = kRedFace34[m];
        const u8 r = avail34[f5];
        if (((red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) == 0U || r == 0U) {
            continue;
        }
        const double x = static_cast<double>(h34[f5]);
        const double rd = static_cast<double>(r);
        const bool has_red = ((red_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U;
        if (has_red) {
            w *= (x / rd) * exp_dr;
        } else {
            w *= (1.0 - x / rd);
        }
    }
    return w;
}

bool hand_within_supply(
    const u8 supply34[kTileFaces],
    const u8 h34[kTileFaces],
    int rc_o
) noexcept {
    int tot = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        if (h34[f] > supply34[f] || h34[f] > 4U) {
            return false;
        }
        tot += static_cast<int>(h34[f]);
    }
    return tot == rc_o;
}

double seat_mixture_log_a(
    const HalfSuitGenbutsuWitness& witness,
    const SeatSpec& spec,
    const u8 h34[kTileFaces],
    bool* out_is_tenpai
) noexcept {
    const bool is_t =
        witness.accepts(h34, spec.rc_o, spec.genbutsu_mask, spec.allow_chiitoi, spec.allow_kokushi);
    if (out_is_tenpai != nullptr) {
        *out_is_tenpai = is_t;
    }
    if (!spec.use_tenpai_mixture) {
        if (spec.tenpai_required && !is_t) {
            return detail::kNegInf;
        }
        return dot_theta(spec.theta, h34);
    }
    if (spec.mix_shared_theta) {
        const double lp = dot_theta(spec.theta, h34);
        if (!std::isfinite(lp)) {
            return detail::kNegInf;
        }
        return lp + (is_t ? spec.mix_b1 : 0.0);
    }
    const double lp0 = dot_theta(spec.theta, h34);
    const double log_a0 = std::isfinite(lp0) ? (spec.mix_b0 + lp0) : detail::kNegInf;
    if (!is_t) {
        return log_a0;
    }
    const double lp1 = dot_theta(spec.theta_tenpai, h34);
    const double log_a1 = std::isfinite(lp1) ? (spec.mix_b1 + lp1) : detail::kNegInf;
    return detail::logaddexp(log_a0, log_a1);
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
