// Standalone C++23 exhaustive integer-count enumeration and Monte Carlo verification suite for
// Deep Report #6 Phase A (A2 additive bag+tenpai mixture, A3 exact 2-action 4-cell marked-wait
// partitions & zero-rejection forced-wait sampling/danger gradient, A4 4-state saturating dora
// DFA + exchangeable red-5 split, and A5 3-seat 128/32/32 defensive MIS balance heuristic):
//   Test 1: A2 additive bag+tenpai mixture (shared-theta b>0 & b<0, and 2-branch) vs exhaustive
//           enumeration: log_z_total, point-by-point eval_log_q, face marginals, Theorem 92
//           scarcity ratio, empirical TV, and central FD verification of eval_seat_mixture_pl_grad.
//   Test 2: A3 exact 2-action 4-cell marked-wait partition vs enumeration: same-suit & cross-suit
//           (f, g), edge cases (f in G, g in G, f == g), open rc_o in {4, 7, 10}, and closed
//           rc_o = 13 with Chiitoi + Kokushi + Ryanpeikou overlap.
//   Test 3: A3 zero-rejection forced-wait sampling (single face, asymmetric cell, multi-suit
//           shortlist union): 50,000 samples/case, 0% rejection/invalid, point-by-point log_q_fb
//           & enumeration parity (< 1e-12), empirical TV (< 0.015), and central FD danger gradient.
//   Test 4: A3 near-cancellation stress guard (sharp theta with prob_forced ~ 1e-9..1e-13,
//           extreme underflow, and impossible wait): zero NaN/Inf, zero invalid hands emitted.
//   Test 5: A4 4-state saturating dora DFA + exchangeable red-5 split vs 37-tile enumeration
//           across d_meld in {0, 1, 2}, delta_red in {0.0, 0.4}, multi-dora, open & closed Kokushi.
//   Test 6: A4 zero-rejection forced-wait high-dora sampling (h34, red_mask3): 50,000 samples,
//           100% wait on A, 100% dora_37 >= 3, 100% red occupancy, < 1e-12 log_q parity, TV < 0.015.
//   Test 7: A5 3-seat 128/32/32 defensive MIS exact balance heuristic & unbiased unnormalized
//           integrals (I_tot, I_E, I_V) on conserved 3-seat supply with non-zero dead-end rate
//           across pure-tenpai and A2 mixture target_seat (200 batches, 3.5 SE unbiasedness gate).
//   Test 8: A5 realistic 34-face 13-tile 3-seat 128/32/32 benchmark & zero-V auto-collapse check.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#include "v8_defensive_mis_sampler.hpp"

namespace {

using namespace hydra3::v8_joint_dfa;
using hydra3::v8_dfa::detail::kLogBinom;
using hydra3::v8_dfa::detail::splitmix64_next;

inline constexpr int kRedFace34[3] = {4, 13, 22};

struct Hand34Key {
    std::array<u8, kTileFaces> h{};

    bool operator==(const Hand34Key& o) const noexcept {
        return h == o.h;
    }
};

struct Hand34KeyHash {
    std::size_t operator()(const Hand34Key& k) const noexcept {
        u64 x = 0x9E3779B97F4A7C15ULL;
        for (int f = 0; f < kTileFaces; ++f) {
            const u8 c = k.h[static_cast<std::size_t>(f)];
            if (c != 0U) {
                const u64 tag = (static_cast<u64>(f) << 3U) | static_cast<u64>(c);
                x ^= tag + 0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
            }
        }
        return static_cast<std::size_t>(x);
    }
};

struct Hand37Key {
    std::array<u8, kTileFaces> h{};
    u8 red_mask3 = 0U;

    bool operator==(const Hand37Key& o) const noexcept {
        return red_mask3 == o.red_mask3 && h == o.h;
    }
};

struct Hand37KeyHash {
    std::size_t operator()(const Hand37Key& k) const noexcept {
        u64 x = Hand34KeyHash{}(Hand34Key{k.h});
        x ^= static_cast<u64>(k.red_mask3) + 0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
        return static_cast<std::size_t>(x);
    }
};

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

struct SupplyEnumCtx {
    const u8* supply = nullptr;
    int active_faces[kTileFaces] = {};
    int suffix_cap[kTileFaces + 1] = {};
    int n_active = 0;
    std::array<u8, kTileFaces> cur{};
};

template <typename Callback>
void enum_supply_rec(SupplyEnumCtx& ctx, int idx, int rem, Callback&& cb) {
    if (rem == 0) {
        cb(ctx.cur);
        return;
    }
    if (idx == ctx.n_active || rem > ctx.suffix_cap[idx]) {
        return;
    }
    const int face = ctx.active_faces[idx];
    const auto fi = static_cast<std::size_t>(face);
    const int max_c = std::min(static_cast<int>(ctx.supply[face]), rem);
    for (int c = 0; c <= max_c; ++c) {
        if (rem - c <= ctx.suffix_cap[idx + 1]) {
            ctx.cur[fi] = static_cast<u8>(c);
            enum_supply_rec(ctx, idx + 1, rem - c, cb);
        }
    }
    ctx.cur[fi] = 0U;
}

template <typename Callback>
void for_each_hand_on_supply(const u8 supply34[kTileFaces], int rc_o, Callback&& cb) {
    SupplyEnumCtx ctx;
    ctx.supply = supply34;
    for (int f = 0; f < kTileFaces; ++f) {
        if (supply34[f] > 0U) {
            ctx.active_faces[ctx.n_active++] = f;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(supply34[ctx.active_faces[i]]);
    }
    if (rc_o <= ctx.suffix_cap[0]) {
        enum_supply_rec(ctx, 0, rc_o, cb);
    }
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
    bool* out_is_tenpai = nullptr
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

bool run_a2_mixture_case(
    const char* name,
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const SeatSpec& spec,
    const std::array<u8, kTileFaces>& supply,
    u64& rng
) {
    struct EnumHand {
        std::array<u8, kTileFaces> h{};
        bool is_tenpai = false;
        double log_w = 0.0;
        double w = 0.0;
        double exact_p = 0.0;
    };

    std::vector<EnumHand> hands;
    std::unordered_map<Hand34Key, std::size_t, Hand34KeyHash> hand_idx;
    double z_enum = 0.0;
    double z_bag_enum = 0.0;
    double z_t_enum = 0.0;
    int tenpai_cnt = 0;
    int non_tenpai_cnt = 0;
    int first_tenpai_idx = -1;
    int first_non_tenpai_idx = -1;

    for_each_hand_on_supply(supply.data(), spec.rc_o, [&](const std::array<u8, kTileFaces>& h) {
        bool is_t = false;
        const double log_a = seat_mixture_log_a(witness, spec, h.data(), &is_t);
        if (!std::isfinite(log_a)) {
            return;
        }
        const double lm = hand_log_mult(supply.data(), h.data(), true);
        const double lw = lm + log_a;
        const double w = std::exp(lw);
        if (is_t) {
            if (first_tenpai_idx < 0) {
                first_tenpai_idx = static_cast<int>(hands.size());
            }
            ++tenpai_cnt;
        } else {
            if (first_non_tenpai_idx < 0) {
                first_non_tenpai_idx = static_cast<int>(hands.size());
            }
            ++non_tenpai_cnt;
        }
        const double lp0 = dot_theta(spec.theta, h.data());
        if (std::isfinite(lp0)) {
            z_bag_enum += std::exp(lm + lp0);
        }
        if (is_t) {
            const double lpt = spec.mix_shared_theta ? lp0 : dot_theta(spec.theta_tenpai, h.data());
            if (std::isfinite(lpt)) {
                z_t_enum += std::exp(lm + lpt);
            }
        }
        hand_idx.emplace(Hand34Key{h}, hands.size());
        hands.push_back(EnumHand{h, is_t, lw, w, 0.0});
        z_enum += w;
    });

    if (tenpai_cnt == 0 || non_tenpai_cnt == 0 || z_enum <= 0.0) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: need both tenpai (%d) and non-tenpai (%d) hands\n",
            name,
            tenpai_cnt,
            non_tenpai_cnt
        );
        return false;
    }

    const double expected_z_formula = spec.mix_shared_theta
        ? (z_bag_enum + (std::exp(spec.mix_b1) - 1.0) * z_t_enum)
        : (std::exp(spec.mix_b0) * z_bag_enum + std::exp(spec.mix_b1) * z_t_enum);
    if (std::fabs(z_enum - expected_z_formula) / z_enum > 1.0e-12) {
        std::fprintf(stderr, "FAIL[1/%s]: enumerated mixture Z formula mismatch\n", name);
        return false;
    }

    const double log_z_enum = std::log(z_enum);
    std::array<double, kTileFaces> enum_marg{};
    for (EnumHand& eh : hands) {
        eh.exact_p = eh.w / z_enum;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            enum_marg[fi] += eh.exact_p * static_cast<double>(eh.h[fi]);
        }
    }

    SeatModelWorkspace ws;
    if (!ws.prepare(spec, supply.data(), true) || !ws.has_valid_hand()) {
        std::fprintf(stderr, "FAIL[1/%s]: SeatModelWorkspace::prepare failed\n", name);
        return false;
    }
    const double log_z_err = std::fabs(ws.log_z_total() - log_z_enum);
    if (log_z_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: log_z_total mismatch got=%.15f enum=%.15f err=%.3e\n",
            name,
            ws.log_z_total(),
            log_z_enum,
            log_z_err
        );
        return false;
    }

    double max_logq_err = 0.0;
    for (const EnumHand& eh : hands) {
        const double lq = ws.eval_log_q(eh.h.data());
        const double err = std::fabs(lq - (eh.log_w - log_z_enum));
        if (!std::isfinite(lq) || err > max_logq_err) {
            max_logq_err = err;
        }
    }
    if (max_logq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: point-by-point eval_log_q max_err=%.3e > 1e-12\n",
            name,
            max_logq_err
        );
        return false;
    }

    double got_marg[kTileFaces] = {};
    if (!ws.compute_face_marginals(got_marg)) {
        std::fprintf(stderr, "FAIL[1/%s]: compute_face_marginals failed\n", name);
        return false;
    }
    double max_marg_err = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const double err = std::fabs(got_marg[f] - enum_marg[static_cast<std::size_t>(f)]);
        if (err > max_marg_err) {
            max_marg_err = err;
        }
    }
    if (max_marg_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: compute_face_marginals max_err=%.3e > 1e-12\n",
            name,
            max_marg_err
        );
        return false;
    }

    // Theorem 92 exact scarcity ratio: Z(r - e_f) / Z(r) == 1 - mu_f(r) / r_f.
    double max_scarcity_err = 0.0;
    SeatModelWorkspace ws_sub;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (supply[fi] == 0U) {
            continue;
        }
        std::array<u8, kTileFaces> r_minus = supply;
        r_minus[fi] = static_cast<u8>(r_minus[fi] - 1U);
        const double rhs = 1.0 - got_marg[f] / static_cast<double>(supply[fi]);
        double lhs = 0.0;
        if (ws_sub.prepare(spec, r_minus.data(), true) && ws_sub.has_valid_hand()) {
            lhs = std::exp(ws_sub.log_z_total() - ws.log_z_total());
        }
        const double err = std::fabs(lhs - rhs);
        if (err > max_scarcity_err) {
            max_scarcity_err = err;
        }
    }
    if (max_scarcity_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: Theorem 92 scarcity ratio max_err=%.3e > 1e-12\n",
            name,
            max_scarcity_err
        );
        return false;
    }

    // Sampling check: 20,000 draws verify log_q_fb identity (< 1e-12) and empirical TV (< 0.02).
    constexpr int kSamples = 20000;
    std::vector<u64> counts(hands.size(), 0ULL);
    for (int s = 0; s < kSamples; ++s) {
        std::array<u8, kTileFaces> h{};
        double log_q_fb = 0.0;
        if (!ws.sample(rng, h.data(), &log_q_fb)) {
            std::fprintf(stderr, "FAIL[1/%s]: ws.sample failed at s=%d\n", name, s);
            return false;
        }
        const auto it = hand_idx.find(Hand34Key{h});
        if (it == hand_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: ws.sample emitted out-of-support hand\n", name);
            return false;
        }
        const double lq_eval = ws.eval_log_q(h.data());
        if (std::fabs(log_q_fb - lq_eval) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: sample log_q_fb=%.15f != eval_log_q=%.15f\n",
                name,
                log_q_fb,
                lq_eval
            );
            return false;
        }
        ++counts[it->second];
    }
    double tv = 0.0;
    double expected_tv = 0.0;
    double emp_tenpai = 0.0;
    double exact_tenpai = 0.0;
    constexpr double kInvSqrtTwoPi = 0.3989422804014327;
    for (std::size_t i = 0U; i < hands.size(); ++i) {
        const double p = hands[i].exact_p;
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
        tv += 0.5 * std::fabs(emp - p);
        expected_tv +=
            kInvSqrtTwoPi * std::sqrt(std::max(0.0, p * (1.0 - p)) / static_cast<double>(kSamples));
        if (hands[i].is_tenpai) {
            emp_tenpai += emp;
            exact_tenpai += p;
        }
    }
    const double tv_limit = std::max(0.02, expected_tv + 0.015);
    const double tenpai_se = std::sqrt(
        std::max(1.0e-12, exact_tenpai * (1.0 - exact_tenpai)) / static_cast<double>(kSamples)
    );
    if (tv > tv_limit || std::fabs(emp_tenpai - exact_tenpai) > 4.0 * tenpai_se) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: M=%zu empirical TV=%.5f (E[TV]=%.5f lim=%.5f) "
            "tenpai(emp=%.5f exact=%.5f se=%.5f)\n",
            name,
            hands.size(),
            tv,
            expected_tv,
            tv_limit,
            emp_tenpai,
            exact_tenpai,
            tenpai_se
        );
        return false;
    }

    // Central FD verification of eval_seat_mixture_pl_grad on BOTH a tenpai and a non-tenpai hand.
    const int obs_indices[2] = {first_tenpai_idx, first_non_tenpai_idx};
    double max_fd_err = 0.0;
    constexpr double kEps = 1.0e-6;
    for (int oi = 0; oi < 2; ++oi) {
        const EnumHand& obs = hands[static_cast<std::size_t>(obs_indices[oi])];
        SeatMixturePlGrad g{};
        if (!eval_seat_mixture_pl_grad(
                fast_dfa,
                marked_aut,
                spec,
                supply.data(),
                obs.h.data(),
                ws,
                g
            ) ||
            !g.valid) {
            std::fprintf(stderr, "FAIL[1/%s]: eval_seat_mixture_pl_grad failed\n", name);
            return false;
        }
        const double expected_nll = -(obs.log_w - log_z_enum);
        if (std::fabs(g.nll - expected_nll) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: PL nll mismatch got=%.15f exp=%.15f\n",
                name,
                g.nll,
                expected_nll
            );
            return false;
        }
        if (spec.mix_shared_theta) {
            const double exp_pi = (std::exp(spec.mix_b1) * z_t_enum) / z_enum;
            const double exp_rho = obs.is_tenpai ? 1.0 : 0.0;
            if (std::fabs(g.pi_tenpai_branch - exp_pi) > 1.0e-12 ||
                std::fabs(g.rho_tenpai_branch - exp_rho) > 1.0e-12 ||
                std::fabs(g.grad_b0) > 1.0e-12) {
                std::fprintf(
                    stderr,
                    "FAIL[1/%s]: shared-theta pi/rho/grad_b0 mismatch pi=%.12f(%.12f) "
                    "rho=%.12f(%.12f) gb0=%.3e\n",
                    name,
                    g.pi_tenpai_branch,
                    exp_pi,
                    g.rho_tenpai_branch,
                    exp_rho,
                    g.grad_b0
                );
                return false;
            }
        } else {
            const double exp_pi = (std::exp(spec.mix_b1) * z_t_enum) / z_enum;
            const double a0 = std::exp(spec.mix_b0 + dot_theta_arr(spec.theta, obs.h));
            const double a1 = obs.is_tenpai
                ? std::exp(spec.mix_b1 + dot_theta_arr(spec.theta_tenpai, obs.h))
                : 0.0;
            const double exp_rho = a1 / (a0 + a1);
            if (std::fabs(g.pi_tenpai_branch - exp_pi) > 1.0e-12 ||
                std::fabs(g.rho_tenpai_branch - exp_rho) > 1.0e-12 ||
                std::fabs(g.grad_b0 + g.grad_b1) > 1.0e-12) {
                std::fprintf(stderr, "FAIL[1/%s]: 2-branch pi/rho/grad_b sum mismatch\n", name);
                return false;
            }
        }

        auto eval_nll_only = [&](const SeatSpec& sp) -> double {
            SeatMixturePlGrad tmp{};
            if (!eval_seat_mixture_pl_grad(
                    fast_dfa,
                    marked_aut,
                    sp,
                    supply.data(),
                    obs.h.data(),
                    ws,
                    tmp
                ) ||
                !tmp.valid) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return tmp.nll;
        };

        auto check_fd = [&](double analytic, const SeatSpec& sp_p, const SeatSpec& sp_m) -> bool {
            const double fd = (eval_nll_only(sp_p) - eval_nll_only(sp_m)) / (2.0 * kEps);
            const double err = std::fabs(analytic - fd);
            if (!std::isfinite(fd) || err > max_fd_err) {
                max_fd_err = err;
            }
            return std::isfinite(fd) && err < 1.0e-7;
        };

        {
            SeatSpec sp_p = spec;
            SeatSpec sp_m = spec;
            sp_p.mix_b0 += kEps;
            sp_m.mix_b0 -= kEps;
            if (!check_fd(g.grad_b0, sp_p, sp_m)) {
                std::fprintf(stderr, "FAIL[1/%s]: grad_b0 FD mismatch\n", name);
                return false;
            }
        }
        {
            SeatSpec sp_p = spec;
            SeatSpec sp_m = spec;
            sp_p.mix_b1 += kEps;
            sp_m.mix_b1 -= kEps;
            if (!check_fd(g.grad_b1, sp_p, sp_m)) {
                std::fprintf(stderr, "FAIL[1/%s]: grad_b1 FD mismatch\n", name);
                return false;
            }
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (supply[fi] == 0U) {
                continue;
            }
            SeatSpec sp_p = spec;
            SeatSpec sp_m = spec;
            sp_p.theta[fi] += kEps;
            sp_m.theta[fi] -= kEps;
            if (!check_fd(g.grad_theta0[fi], sp_p, sp_m)) {
                std::fprintf(stderr, "FAIL[1/%s]: grad_theta0[%d] FD mismatch\n", name, f);
                return false;
            }
            if (!spec.mix_shared_theta) {
                SeatSpec sp1_p = spec;
                SeatSpec sp1_m = spec;
                sp1_p.theta_tenpai[fi] += kEps;
                sp1_m.theta_tenpai[fi] -= kEps;
                if (!check_fd(g.grad_theta1[fi], sp1_p, sp1_m)) {
                    std::fprintf(stderr, "FAIL[1/%s]: grad_theta1[%d] FD mismatch\n", name, f);
                    return false;
                }
            }
        }
    }

    std::printf(
        "  [1/%s] hands=%zu (T=%d, NT=%d) logZ_err=%.2e logQ_err=%.2e marg_err=%.2e "
        "scarcity_err=%.2e fd_err=%.2e TV=%.4f OK\n",
        name,
        hands.size(),
        tenpai_cnt,
        non_tenpai_cnt,
        log_z_err,
        max_logq_err,
        max_marg_err,
        max_scarcity_err,
        max_fd_err,
        tv
    );
    return true;
}

bool test_1_a2_additive_mixture(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[0] = 3U;
    supply[1] = 3U;
    supply[2] = 3U;
    supply[3] = 2U;
    supply[9] = 3U;
    supply[10] = 2U;
    supply[11] = 2U;
    supply[27] = 3U;

    std::array<double, kTileFaces> th0{};
    th0[0] = 0.25;
    th0[1] = -0.15;
    th0[2] = 0.40;
    th0[3] = -0.30;
    th0[9] = 0.10;
    th0[10] = 0.35;
    th0[11] = -0.20;
    th0[27] = 0.22;

    std::array<double, kTileFaces> th1{};
    th1[0] = -0.18;
    th1[1] = 0.45;
    th1[2] = -0.12;
    th1[3] = 0.33;
    th1[9] = 0.28;
    th1[10] = -0.25;
    th1[11] = 0.19;
    th1[27] = -0.40;

    // 1a: Shared-theta with positive structural tenpai bonus (b > 0), fast tenpai branch (G = 0).
    SeatSpec s_pos{};
    s_pos.rc_o = 7;
    s_pos.tenpai_required = false;
    s_pos.use_tenpai_mixture = true;
    s_pos.mix_shared_theta = true;
    s_pos.mix_b0 = 0.0;
    s_pos.mix_b1 = 1.35;
    s_pos.theta = th0;
    s_pos.genbutsu_mask = 0ULL;
    if (!run_a2_mixture_case(
            "shared_b_pos_fast",
            fast_dfa,
            marked_aut,
            witness,
            s_pos,
            supply,
            rng
        )) {
        return false;
    }

    // 1b: Shared-theta with negative structural tenpai bonus (b < 0), marked genbutsu branch.
    SeatSpec s_neg = s_pos;
    s_neg.mix_b1 = -1.75;
    s_neg.genbutsu_mask = (1ULL << 0U);
    if (!run_a2_mixture_case(
            "shared_b_neg_marked",
            fast_dfa,
            marked_aut,
            witness,
            s_neg,
            supply,
            rng
        )) {
        return false;
    }

    // 1c: Two-branch distinct-theta mixture (G = 0).
    SeatSpec s_2b{};
    s_2b.rc_o = 7;
    s_2b.tenpai_required = false;
    s_2b.use_tenpai_mixture = true;
    s_2b.mix_shared_theta = false;
    s_2b.mix_b0 = -0.35;
    s_2b.mix_b1 = 0.85;
    s_2b.theta = th0;
    s_2b.theta_tenpai = th1;
    s_2b.genbutsu_mask = 0ULL;
    if (!run_a2_mixture_case("two_branch_fast", fast_dfa, marked_aut, witness, s_2b, supply, rng)) {
        return false;
    }

    // 1d: Two-branch distinct-theta mixture with marked genbutsu exclusion.
    SeatSpec s_2b_m = s_2b;
    s_2b_m.genbutsu_mask = (1ULL << 0U) | (1ULL << 27U);
    if (!run_a2_mixture_case(
            "two_branch_marked",
            fast_dfa,
            marked_aut,
            witness,
            s_2b_m,
            supply,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 1] A2 additive bag+tenpai mixture (shared b>0/b<0 & 2-branch) OK\n");
    return true;
}

bool run_a3_four_cell_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    int face_f,
    int face_g,
    bool allow_chii,
    bool allow_koku,
    bool require_all_four_pos
) {
    const u64 mask_f = 1ULL << static_cast<unsigned>(face_f);
    const u64 mask_g = 1ULL << static_cast<unsigned>(face_g);

    double z_00_e = 0.0;
    double z_fn_gn_e = 0.0;
    double z_fp_gn_e = 0.0;
    double z_fn_gp_e = 0.0;
    double z_fp_gp_e = 0.0;
    int n_acc = 0;

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku)) {
            return;
        }
        const double lp = dot_theta(theta, h.data());
        if (!std::isfinite(lp)) {
            return;
        }
        const double w = std::exp(lp + hand_log_mult(supply.data(), h.data(), true));
        const bool wf =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | mask_f, allow_chii, allow_koku);
        const bool wg =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | mask_g, allow_chii, allow_koku);
        z_00_e += w;
        if (!wf && !wg) {
            z_fn_gn_e += w;
        } else if (wf && !wg) {
            z_fp_gn_e += w;
        } else if (!wf && wg) {
            z_fn_gp_e += w;
        } else {
            z_fp_gp_e += w;
        }
        ++n_acc;
    });

    if (n_acc == 0 || z_00_e <= 0.0) {
        std::fprintf(stderr, "FAIL[2/%s]: enumerated 0 base hands\n", name);
        return false;
    }
    if (require_all_four_pos &&
        !(z_fn_gn_e > 0.0 && z_fp_gn_e > 0.0 && z_fn_gp_e > 0.0 && z_fp_gp_e > 0.0)) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: expected all 4 cells positive (%.3e, %.3e, %.3e, %.3e)\n",
            name,
            z_fn_gn_e,
            z_fp_gn_e,
            z_fn_gp_e,
            z_fp_gp_e
        );
        return false;
    }

    const double p00 = z_fn_gn_e / z_00_e;
    const double p10 = z_fp_gn_e / z_00_e;
    const double p01 = z_fn_gp_e / z_00_e;
    const double p11 = z_fp_gp_e / z_00_e;

    MarkedWaitPartitionWorkspace ws;
    TwoActionFourCellResult res{};
    if (!ws.compute_two_action_4cell(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            face_f,
            face_g,
            res,
            allow_chii,
            allow_koku,
            true
        ) ||
        !res.valid) {
        std::fprintf(stderr, "FAIL[2/%s]: compute_two_action_4cell failed\n", name);
        return false;
    }

    const double e00 = std::fabs(res.p_fn_gn - p00);
    const double e10 = std::fabs(res.p_fp_gn - p10);
    const double e01 = std::fabs(res.p_fn_gp - p01);
    const double e11 = std::fabs(res.p_fp_gp - p11);
    const double esum = std::fabs((res.p_fn_gn + res.p_fp_gn + res.p_fn_gp + res.p_fp_gp) - 1.0);
    const double max_e = std::max({e00, e10, e01, e11, esum});
    if (max_e > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: 4-cell mismatch max_err=%.3e got=(%.12f,%.12f,%.12f,%.12f) "
            "enum=(%.12f,%.12f,%.12f,%.12f)\n",
            name,
            max_e,
            res.p_fn_gn,
            res.p_fp_gn,
            res.p_fn_gp,
            res.p_fp_gp,
            p00,
            p10,
            p01,
            p11
        );
        return false;
    }

    if (res.z_00 <= 0.0 || std::fabs(res.z_fn_gn / res.z_00 - res.p_fn_gn) > 1.0e-12 ||
        std::fabs(res.z_fp_gn / res.z_00 - res.p_fp_gn) > 1.0e-12 ||
        std::fabs(res.z_fn_gp / res.z_00 - res.p_fn_gp) > 1.0e-12 ||
        std::fabs(res.z_fp_gp / res.z_00 - res.p_fp_gp) > 1.0e-12) {
        std::fprintf(stderr, "FAIL[2/%s]: z-cell/p-cell internal inconsistency\n", name);
        return false;
    }

    if ((genbutsu_mask & mask_f) != 0ULL && (res.p_fp_gn != 0.0 || res.p_fp_gp != 0.0)) {
        std::fprintf(stderr, "FAIL[2/%s]: f in G must yield zero f+ probability\n", name);
        return false;
    }
    if ((genbutsu_mask & mask_g) != 0ULL && (res.p_fn_gp != 0.0 || res.p_fp_gp != 0.0)) {
        std::fprintf(stderr, "FAIL[2/%s]: g in G must yield zero g+ probability\n", name);
        return false;
    }
    if (face_f == face_g && (res.p_fp_gn != 0.0 || res.p_fn_gp != 0.0)) {
        std::fprintf(stderr, "FAIL[2/%s]: f == g must yield zero asymmetric cells\n", name);
        return false;
    }

    std::printf(
        "  [2/%s] n=%d p=(%.4f,%.4f,%.4f,%.4f) max_err=%.2e OK\n",
        name,
        n_acc,
        res.p_fn_gn,
        res.p_fp_gn,
        res.p_fn_gp,
        res.p_fp_gp,
        max_e
    );
    return true;
}

bool test_2_a3_two_action_four_cell(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness
) {
    std::array<double, kTileFaces> th{};
    for (int f = 0; f < kTileFaces; ++f) {
        th[static_cast<std::size_t>(f)] = 0.17 * std::sin(static_cast<double>(f + 1) * 1.13);
    }

    // 2a: Same-suit (f = 1m, g = 4m), rc_o = 7.
    std::array<u8, kTileFaces> sup_same{};
    sup_same[0] = 3U;
    sup_same[1] = 3U;
    sup_same[2] = 3U;
    sup_same[3] = 3U;
    sup_same[4] = 3U;
    sup_same[5] = 3U;
    sup_same[27] = 2U;
    if (!run_a3_four_cell_case(
            "same_suit_rc7",
            marked_aut,
            witness,
            sup_same,
            7,
            th,
            (1ULL << 27U),
            0,
            3,
            true,
            true,
            true
        )) {
        return false;
    }

    // 2b: Cross-suit (f = 1m, g = 1p), rc_o = 7, plus edge cases f in G, g in G, f == g.
    std::array<u8, kTileFaces> sup_cross{};
    sup_cross[0] = 3U;
    sup_cross[1] = 3U;
    sup_cross[2] = 3U;
    sup_cross[9] = 3U;
    sup_cross[10] = 3U;
    sup_cross[11] = 3U;
    sup_cross[27] = 3U;
    if (!run_a3_four_cell_case(
            "cross_suit_rc7",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 27U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "edge_f_in_G",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 0U) | (1ULL << 27U),
            0,
            9,
            true,
            true,
            false
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "edge_g_in_G",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 9U) | (1ULL << 27U),
            0,
            9,
            true,
            true,
            false
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "edge_f_eq_g",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 27U),
            0,
            0,
            true,
            true,
            false
        )) {
        return false;
    }

    // 2c: Open rc_o = 4 and rc_o = 10.
    std::array<u8, kTileFaces> sup_open{};
    sup_open[0] = 3U;
    sup_open[1] = 3U;
    sup_open[2] = 3U;
    sup_open[3] = 2U;
    sup_open[9] = 3U;
    sup_open[10] = 3U;
    sup_open[11] = 3U;
    sup_open[27] = 2U;
    if (!run_a3_four_cell_case(
            "open_rc4",
            marked_aut,
            witness,
            sup_open,
            4,
            th,
            (1ULL << 2U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "open_rc10",
            marked_aut,
            witness,
            sup_open,
            10,
            th,
            (1ULL << 27U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }

    // 2d: Closed rc_o = 13 with Ryanpeikou/Chiitoi overlap.
    std::array<u8, kTileFaces> sup_ryan{};
    sup_ryan[0] = 2U;
    sup_ryan[1] = 2U;
    sup_ryan[2] = 2U;
    sup_ryan[3] = 2U;
    sup_ryan[9] = 2U;
    sup_ryan[10] = 2U;
    sup_ryan[11] = 2U;
    sup_ryan[12] = 2U;
    if (!run_a3_four_cell_case(
            "closed_rc13_ryanpeikou_chii",
            marked_aut,
            witness,
            sup_ryan,
            13,
            th,
            (1ULL << 13U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }

    // 2e: Closed rc_o = 13 with Standard + Chiitoi + Kokushi (both 13-wait and 1-wait).
    std::array<u8, kTileFaces> sup_ck{};
    sup_ck[0] = 2U;
    sup_ck[1] = 2U;
    sup_ck[2] = 2U;
    sup_ck[8] = 3U;
    sup_ck[9] = 3U;
    sup_ck[17] = 2U;
    sup_ck[18] = 2U;
    sup_ck[26] = 2U;
    for (int h = 27; h < 34; ++h) {
        sup_ck[static_cast<std::size_t>(h)] = 1U;
    }
    if (!run_a3_four_cell_case(
            "closed_rc13_std_chii_koku",
            marked_aut,
            witness,
            sup_ck,
            13,
            th,
            (1ULL << 2U),
            9,
            27,
            true,
            true,
            true
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "closed_rc13_koku_only_toggles",
            marked_aut,
            witness,
            sup_ck,
            13,
            th,
            (1ULL << 2U),
            9,
            27,
            false,
            true,
            true
        )) {
        return false;
    }

    std::printf("[TEST 2] A3 exact 2-action 4-cell marked-wait partitions OK\n");
    return true;
}

bool run_a3_forced_sampling_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    bool allow_chii,
    bool allow_koku,
    u64& rng
) {
    struct ForcedHand {
        std::array<u8, kTileFaces> h{};
        double log_w = 0.0;
        double w = 0.0;
        double exact_p = 0.0;
    };

    std::vector<ForcedHand> forced_hands;
    std::unordered_map<Hand34Key, std::size_t, Hand34KeyHash> forced_idx;
    std::array<u8, kTileFaces> non_forced_example{};
    bool has_non_forced = false;

    double z_base_e = 0.0;
    double z_forced_e = 0.0;
    std::array<double, kTileFaces> e_base{};
    std::array<double, kTileFaces> e_forced{};

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku)) {
            return;
        }
        const double lp = dot_theta(theta, h.data());
        if (!std::isfinite(lp)) {
            return;
        }
        const double lw = lp + hand_log_mult(supply.data(), h.data(), true);
        const double w = std::exp(lw);
        z_base_e += w;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            e_base[fi] += w * static_cast<double>(h[fi]);
        }
        const bool waits_req =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, allow_chii, allow_koku);
        if (waits_req) {
            forced_idx.emplace(Hand34Key{h}, forced_hands.size());
            forced_hands.push_back(ForcedHand{h, lw, w, 0.0});
            z_forced_e += w;
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                e_forced[fi] += w * static_cast<double>(h[fi]);
            }
        } else if (!has_non_forced) {
            non_forced_example = h;
            has_non_forced = true;
        }
    });

    if (forced_hands.empty() || z_forced_e <= 0.0 || z_base_e <= 0.0) {
        std::fprintf(stderr, "FAIL[3/%s]: enumerated 0 forced hands\n", name);
        return false;
    }
    const double log_z_base_e = std::log(z_base_e);
    const double log_z_forced_e = std::log(z_forced_e);
    for (ForcedHand& fh : forced_hands) {
        fh.exact_p = fh.w / z_forced_e;
    }

    MarkedWaitPartitionWorkspace ws;
    if (!ws.prepare_forced_wait(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            req_wait_mask,
            allow_chii,
            allow_koku,
            true
        ) ||
        !ws.has_forced_hand()) {
        std::fprintf(stderr, "FAIL[3/%s]: prepare_forced_wait failed\n", name);
        return false;
    }

    const double err_zb = std::fabs(ws.log_z_base() - log_z_base_e);
    const double err_zf = std::fabs(ws.log_z_forced() - log_z_forced_e);
    const double err_pf = std::fabs(ws.prob_forced() - (z_forced_e / z_base_e));
    if (err_zb > 1.0e-12 || err_zf > 1.0e-12 || err_pf > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: partition mismatch zb=%.3e zf=%.3e pf=%.3e\n",
            name,
            err_zb,
            err_zf,
            err_pf
        );
        return false;
    }

    double max_eval_err = 0.0;
    for (const ForcedHand& fh : forced_hands) {
        const double lq = ws.eval_log_q_forced(marked_aut, fh.h.data());
        const double err = std::fabs(lq - (fh.log_w - log_z_forced_e));
        if (!std::isfinite(lq) || err > max_eval_err) {
            max_eval_err = err;
        }
    }
    if (max_eval_err > 1.0e-12) {
        std::fprintf(stderr, "FAIL[3/%s]: eval_log_q_forced max_err=%.3e\n", name, max_eval_err);
        return false;
    }
    if (has_non_forced &&
        std::isfinite(ws.eval_log_q_forced(marked_aut, non_forced_example.data()))) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: eval_log_q_forced returned finite for non-forced hand\n",
            name
        );
        return false;
    }

    // 50,000 zero-rejection samples.
    constexpr int kSamples = 50000;
    std::vector<u64> counts(forced_hands.size(), 0ULL);
    double max_sample_lq_err = 0.0;
    for (int s = 0; s < kSamples; ++s) {
        std::array<u8, kTileFaces> h{};
        double log_q_fb = 0.0;
        if (!ws.sample_forced(marked_aut, rng, h.data(), &log_q_fb)) {
            std::fprintf(stderr, "FAIL[3/%s]: sample_forced rejected at s=%d\n", name, s);
            return false;
        }
        if (!hand_within_supply(supply.data(), h.data(), rc_o) ||
            !witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku) ||
            witness
                .accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, allow_chii, allow_koku)) {
            std::fprintf(
                stderr,
                "FAIL[3/%s]: sample_forced emitted invalid hand at s=%d\n",
                name,
                s
            );
            return false;
        }
        const auto it = forced_idx.find(Hand34Key{h});
        if (it == forced_idx.end()) {
            std::fprintf(stderr, "FAIL[3/%s]: sample_forced emitted unenumerated hand\n", name);
            return false;
        }
        const double lq_eval = ws.eval_log_q_forced(marked_aut, h.data());
        const double lq_enum = forced_hands[it->second].log_w - log_z_forced_e;
        const double err = std::max(std::fabs(log_q_fb - lq_eval), std::fabs(lq_eval - lq_enum));
        if (!std::isfinite(log_q_fb) || err > max_sample_lq_err) {
            max_sample_lq_err = err;
        }
        ++counts[it->second];
    }
    if (max_sample_lq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: sample_forced log_q_fb max_err=%.3e\n",
            name,
            max_sample_lq_err
        );
        return false;
    }

    double tv = 0.0;
    double expected_tv = 0.0;
    constexpr double kInvSqrtTwoPi = 0.3989422804014327;
    for (std::size_t i = 0U; i < forced_hands.size(); ++i) {
        const double p = forced_hands[i].exact_p;
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
        tv += 0.5 * std::fabs(emp - p);
        expected_tv +=
            kInvSqrtTwoPi * std::sqrt(std::max(0.0, p * (1.0 - p)) / static_cast<double>(kSamples));
    }
    const double tv_limit = std::max(0.015, expected_tv + 0.012);
    if (tv > tv_limit) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: M=%zu empirical TV=%.5f (E[TV]=%.5f lim=%.5f)\n",
            name,
            forced_hands.size(),
            tv,
            expected_tv,
            tv_limit
        );
        return false;
    }

    // Exact danger gradient: grad_theta log p_f = E[H | A] - E[H], checked vs enum & central FD.
    double grad_pf[kTileFaces] = {};
    if (!ws.compute_forced_danger_grad(marked_aut, grad_pf)) {
        std::fprintf(stderr, "FAIL[3/%s]: compute_forced_danger_grad failed\n", name);
        return false;
    }
    double max_grad_enum_err = 0.0;
    double max_grad_fd_err = 0.0;
    double grad_sum = 0.0;
    constexpr double kEps = 1.0e-6;
    MarkedWaitPartitionWorkspace ws_fd;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        grad_sum += grad_pf[f];
        const double enum_g = (e_forced[fi] / z_forced_e) - (e_base[fi] / z_base_e);
        const double ge = std::fabs(grad_pf[f] - enum_g);
        if (ge > max_grad_enum_err) {
            max_grad_enum_err = ge;
        }
        if (supply[fi] == 0U) {
            continue;
        }
        std::array<double, kTileFaces> th_p = theta;
        std::array<double, kTileFaces> th_m = theta;
        th_p[fi] += kEps;
        th_m[fi] -= kEps;
        if (!ws_fd.prepare_forced_wait(
                marked_aut,
                rc_o,
                supply.data(),
                th_p,
                genbutsu_mask,
                req_wait_mask,
                allow_chii,
                allow_koku,
                true
            )) {
            std::fprintf(stderr, "FAIL[3/%s]: FD +eps prepare failed on face %d\n", name, f);
            return false;
        }
        const double lpf_p = ws_fd.log_z_forced() - ws_fd.log_z_base();
        if (!ws_fd.prepare_forced_wait(
                marked_aut,
                rc_o,
                supply.data(),
                th_m,
                genbutsu_mask,
                req_wait_mask,
                allow_chii,
                allow_koku,
                true
            )) {
            std::fprintf(stderr, "FAIL[3/%s]: FD -eps prepare failed on face %d\n", name, f);
            return false;
        }
        const double lpf_m = ws_fd.log_z_forced() - ws_fd.log_z_base();
        const double fd = (lpf_p - lpf_m) / (2.0 * kEps);
        const double fe = std::fabs(grad_pf[f] - fd);
        if (!std::isfinite(fd) || fe > max_grad_fd_err) {
            max_grad_fd_err = fe;
        }
    }
    if (max_grad_enum_err > 1.0e-12 || max_grad_fd_err > 1.0e-7 || std::fabs(grad_sum) > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: danger grad mismatch enum_err=%.3e fd_err=%.3e sum=%.3e\n",
            name,
            max_grad_enum_err,
            max_grad_fd_err,
            grad_sum
        );
        return false;
    }

    std::printf(
        "  [3/%s] forced=%zu pf=%.4f lq_err=%.2e TV=%.4f grad_enum=%.2e grad_fd=%.2e OK\n",
        name,
        forced_hands.size(),
        ws.prob_forced(),
        max_sample_lq_err,
        tv,
        max_grad_enum_err,
        max_grad_fd_err
    );
    return true;
}

bool test_3_a3_forced_wait_sampling_and_grad(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[0] = 3U;
    supply[1] = 3U;
    supply[2] = 3U;
    supply[9] = 3U;
    supply[10] = 3U;
    supply[11] = 3U;
    supply[27] = 3U;
    supply[28] = 2U;

    std::array<double, kTileFaces> th{};
    th[0] = 0.30;
    th[1] = -0.22;
    th[2] = 0.15;
    th[9] = -0.18;
    th[10] = 0.42;
    th[11] = 0.08;
    th[27] = -0.31;
    th[28] = 0.27;

    // 3a: Single-face forced wait A = {1m}.
    if (!run_a3_forced_sampling_case(
            "single_face",
            marked_aut,
            witness,
            supply,
            7,
            th,
            (1ULL << 28U),
            (1ULL << 0U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // 3b: Asymmetric cell G' = G | {1p}, A = {1m} (exact f+ g- conditional law).
    if (!run_a3_forced_sampling_case(
            "asym_cell_fp_gn",
            marked_aut,
            witness,
            supply,
            7,
            th,
            (1ULL << 28U) | (1ULL << 9U),
            (1ULL << 0U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // 3c: Multi-suit shortlist union A = {1m, 1p, E}.
    if (!run_a3_forced_sampling_case(
            "multi_suit_shortlist",
            marked_aut,
            witness,
            supply,
            7,
            th,
            (1ULL << 28U),
            (1ULL << 0U) | (1ULL << 9U) | (1ULL << 27U),
            true,
            true,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 3] A3 zero-rejection forced-wait sampling & exact danger gradient OK\n");
    return true;
}

bool test_4_a3_near_cancellation_stress(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[0] = 2U;
    supply[1] = 2U;
    supply[2] = 2U;
    supply[3] = 2U;
    supply[9] = 3U;
    supply[10] = 3U;
    supply[11] = 3U;
    supply[27] = 3U;

    const u64 g_mask = (1ULL << 27U);
    const u64 a_mask = (1ULL << 0U);
    constexpr int kRcO = 7;

    // 4a: Sharp theta with tiny prob_forced (~1e-9 .. 1e-13).
    std::array<double, kTileFaces> th_sharp{};
    th_sharp[0] = -21.0;
    th_sharp[1] = -21.0;
    th_sharp[2] = -21.0;
    th_sharp[3] = -21.0;
    th_sharp[9] = 2.5;
    th_sharp[10] = 2.5;
    th_sharp[11] = 2.5;
    th_sharp[27] = 2.5;

    MarkedWaitPartitionWorkspace ws;
    const bool ok_sharp = ws.prepare_forced_wait(
        marked_aut,
        kRcO,
        supply.data(),
        th_sharp,
        g_mask,
        a_mask,
        true,
        true,
        true
    );
    if (!ok_sharp) {
        std::fprintf(
            stderr,
            "FAIL[4/sharp]: prepare_forced_wait returned false on base-feasible case\n"
        );
        return false;
    }
    const double pf_sharp = ws.prob_forced();
    if (std::isnan(pf_sharp) || std::isinf(pf_sharp) || pf_sharp < 0.0 || pf_sharp > 1.0 ||
        std::isnan(ws.log_z_base()) || std::isnan(ws.log_z_forced())) {
        std::fprintf(
            stderr,
            "FAIL[4/sharp]: NaN/Inf in sharp cancellation regime pf=%.3e\n",
            pf_sharp
        );
        return false;
    }
    if (pf_sharp <= 1.0e-14 || pf_sharp >= 1.0e-7) {
        std::fprintf(
            stderr,
            "FAIL[4/sharp]: expected tiny prob_forced in (1e-14, 1e-7), got %.3e\n",
            pf_sharp
        );
        return false;
    }
    if (ws.has_forced_hand()) {
        for (int s = 0; s < 2000; ++s) {
            std::array<u8, kTileFaces> h{};
            double lq = 0.0;
            if (!ws.sample_forced(marked_aut, rng, h.data(), &lq)) {
                std::fprintf(
                    stderr,
                    "FAIL[4/sharp]: sample_forced failed when has_forced_hand=true\n"
                );
                return false;
            }
            if (!std::isfinite(lq) || !hand_within_supply(supply.data(), h.data(), kRcO) ||
                !witness.accepts(h.data(), kRcO, g_mask, true, true) ||
                witness.accepts(h.data(), kRcO, g_mask | a_mask, true, true)) {
                std::fprintf(stderr, "FAIL[4/sharp]: emitted invalid hand in near-cancellation\n");
                return false;
            }
        }
    }

    // 4b: Extreme subtraction underflow (prob_forced ~ 1e-20 < DBL_EPSILON).
    std::array<double, kTileFaces> th_ext = th_sharp;
    th_ext[0] = -42.0;
    th_ext[1] = -42.0;
    th_ext[2] = -42.0;
    th_ext[3] = -42.0;
    ws.prepare_forced_wait(
        marked_aut,
        kRcO,
        supply.data(),
        th_ext,
        g_mask,
        a_mask,
        true,
        true,
        true
    );
    const bool extreme_has = ws.has_forced_hand();
    if (std::isnan(ws.prob_forced()) || std::isinf(ws.prob_forced()) || ws.prob_forced() < 0.0 ||
        ws.prob_forced() > 1.0 || std::isnan(ws.log_z_base()) || std::isnan(ws.log_z_forced())) {
        std::fprintf(stderr, "FAIL[4/extreme]: NaN/Inf on extreme cancellation\n");
        return false;
    }
    if (extreme_has) {
        for (int s = 0; s < 256; ++s) {
            std::array<u8, kTileFaces> h{};
            double lq = 0.0;
            if (ws.sample_forced(marked_aut, rng, h.data(), &lq)) {
                if (!std::isfinite(lq) || !hand_within_supply(supply.data(), h.data(), kRcO) ||
                    !witness.accepts(h.data(), kRcO, g_mask, true, true) ||
                    witness.accepts(h.data(), kRcO, g_mask | a_mask, true, true)) {
                    std::fprintf(stderr, "FAIL[4/extreme]: emitted invalid hand\n");
                    return false;
                }
            }
        }
    } else {
        std::array<u8, kTileFaces> h{};
        if (ws.sample_forced(marked_aut, rng, h.data(), nullptr)) {
            std::fprintf(
                stderr,
                "FAIL[4/extreme]: sample_forced succeeded when has_forced_hand=false\n"
            );
            return false;
        }
    }

    // 4c: Impossible forced wait (A subset of G).
    ws.prepare_forced_wait(
        marked_aut,
        kRcO,
        supply.data(),
        th_sharp,
        g_mask,
        g_mask,
        true,
        true,
        true
    );
    if (ws.has_forced_hand() || ws.prob_forced() != 0.0 || std::isnan(ws.log_z_forced())) {
        std::fprintf(stderr, "FAIL[4/impossible]: A subset G did not report empty forced set\n");
        return false;
    }

    std::printf(
        "[TEST 4] A3 near-cancellation stress guard (sharp pf=%.3e, extreme_has=%d) OK\n",
        pf_sharp,
        extreme_has ? 1 : 0
    );
    return true;
}

bool run_a4_dora_enum_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3,
    double delta_red,
    bool allow_chii,
    bool allow_koku
) {
    double z_enum_d[4] = {0.0, 0.0, 0.0, 0.0};
    double z_enum_tot = 0.0;
    double z_enum_hv = 0.0;
    int states_cnt = 0;
    int hv_states_cnt = 0;

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku)) {
            return;
        }
        const bool waits_a =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, allow_chii, allow_koku);
        for (u8 rm = 0U; rm < 8U; ++rm) {
            if ((rm & ~red_unseen_mask3) != 0U) {
                continue;
            }
            const double w = single_seat_37_weight(
                supply.data(),
                theta,
                h.data(),
                red_unseen_mask3,
                rm,
                true,
                delta_red
            );
            if (w <= 0.0) {
                continue;
            }
            const int d = std::min(3, hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm));
            z_enum_d[d] += w;
            z_enum_tot += w;
            ++states_cnt;
            if (waits_a && d == 3) {
                z_enum_hv += w;
                ++hv_states_cnt;
            }
        }
    });

    if (states_cnt == 0 || z_enum_tot <= 0.0 || hv_states_cnt == 0) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: empty enumeration states=%d hv=%d\n",
            name,
            states_cnt,
            hv_states_cnt
        );
        return false;
    }

    MarkedDoraWorkspace dws;
    if (!dws.prepare_forced_wait_hv(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            req_wait_mask,
            dora_mult34.data(),
            d_meld,
            red_unseen_mask3,
            allow_chii,
            allow_koku,
            true,
            delta_red
        ) ||
        !dws.has_forced_hv_hand()) {
        std::fprintf(stderr, "FAIL[5/%s]: prepare_forced_wait_hv failed\n", name);
        return false;
    }

    double z4[4] = {};
    dws.z_dora_buckets_base(z4);
    double max_bucket_err = 0.0;
    double sum_z4 = 0.0;
    for (int d = 0; d < 4; ++d) {
        sum_z4 += z4[d];
        const double err = std::fabs(z4[d] - z_enum_d[d]) / z_enum_tot;
        if (err > max_bucket_err) {
            max_bucket_err = err;
        }
    }
    const double z_base_got = std::exp(dws.log_z_base_total());
    const double sum_err = std::fabs(sum_z4 - z_base_got) / z_enum_tot;
    const double lzb_err = std::fabs(dws.log_z_base_total() - std::log(z_enum_tot));
    const double lzhv_err = std::fabs(dws.log_z_forced_hv() - std::log(z_enum_hv));
    const double phv_err = std::fabs(dws.prob_forced_hv() - (z_enum_hv / z_enum_tot));

    if (max_bucket_err > 1.0e-12 || sum_err > 1.0e-12 || lzb_err > 1.0e-12 || lzhv_err > 1.0e-12 ||
        phv_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: dora enum mismatch bkt=%.3e sum=%.3e lzb=%.3e lzhv=%.3e phv=%.3e\n",
            name,
            max_bucket_err,
            sum_err,
            lzb_err,
            lzhv_err,
            phv_err
        );
        return false;
    }

    if (delta_red == 0.0) {
        MarkedWaitPartitionWorkspace w34;
        if (!w34.prepare_forced_wait(
                marked_aut,
                rc_o,
                supply.data(),
                theta,
                genbutsu_mask,
                req_wait_mask,
                allow_chii,
                allow_koku,
                true
            ) ||
            std::fabs(dws.log_z_base_total() - w34.log_z_base()) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[5/%s]: delta_red=0 base partition mismatch vs 34-face marked DFA\n",
                name
            );
            return false;
        }
    }

    std::printf(
        "  [5/%s] states=%d hv=%d prob_hv=%.4f bkt_err=%.2e sum_err=%.2e phv_err=%.2e OK\n",
        name,
        states_cnt,
        hv_states_cnt,
        dws.prob_forced_hv(),
        max_bucket_err,
        sum_err,
        phv_err
    );
    return true;
}

bool test_5_a4_dora_dfa_vs_37_enum(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness
) {
    // 5a: Reduced rc_o = 7 supply with 2 unseen red-5s (0m + 0p) & multi-dora indicators.
    std::array<u8, kTileFaces> supply{};
    supply[2] = 2U;
    supply[3] = 3U;
    supply[4] = 3U;
    supply[5] = 2U;
    supply[11] = 2U;
    supply[12] = 3U;
    supply[13] = 3U;
    supply[27] = 2U;

    std::array<double, kTileFaces> th{};
    th[2] = 0.12;
    th[3] = -0.25;
    th[4] = 0.35;
    th[5] = -0.10;
    th[11] = 0.20;
    th[12] = -0.18;
    th[13] = 0.28;
    th[27] = -0.15;

    std::array<u8, kTileFaces> dora{};
    dora[3] = 2U;
    dora[4] = 1U;
    dora[12] = 1U;
    dora[13] = 1U;

    const u64 g_mask = (1ULL << 27U);
    const u64 a_mask = (1ULL << 2U) | (1ULL << 11U);
    const u8 red_unseen = 3U;  // 0m (bit 0) and 0p (bit 1)

    const u8 melds[3] = {0U, 1U, 2U};
    const double deltas[2] = {0.0, 0.4};
    for (u8 dm : melds) {
        for (double dr : deltas) {
            char label[64];
            std::snprintf(label, sizeof(label), "rc7_dm%u_dr%.1f", static_cast<unsigned>(dm), dr);
            if (!run_a4_dora_enum_case(
                    label,
                    marked_aut,
                    witness,
                    supply,
                    7,
                    th,
                    g_mask,
                    a_mask,
                    dora,
                    dm,
                    red_unseen,
                    dr,
                    true,
                    true
                )) {
                return false;
            }
        }
    }

    // 5b: Closed rc_o = 13 Kokushi + Chiitoi + red-5 dora check.
    std::array<u8, kTileFaces> sup_ck{};
    sup_ck[0] = 2U;
    sup_ck[4] = 2U;
    sup_ck[8] = 2U;
    sup_ck[9] = 2U;
    sup_ck[17] = 2U;
    sup_ck[18] = 2U;
    sup_ck[26] = 2U;
    for (int h = 27; h < 34; ++h) {
        sup_ck[static_cast<std::size_t>(h)] = 1U;
    }
    std::array<double, kTileFaces> th_ck{};
    for (int f = 0; f < kTileFaces; ++f) {
        th_ck[static_cast<std::size_t>(f)] = 0.14 * std::cos(static_cast<double>(f + 1));
    }
    std::array<u8, kTileFaces> dora_ck{};
    dora_ck[0] = 1U;
    dora_ck[4] = 1U;
    dora_ck[27] = 1U;
    if (!run_a4_dora_enum_case(
            "rc13_koku_chii_dr0.0",
            marked_aut,
            witness,
            sup_ck,
            13,
            th_ck,
            (1ULL << 33U),
            (1ULL << 27U) | (1ULL << 4U),
            dora_ck,
            1U,
            1U,
            0.0,
            true,
            true
        )) {
        return false;
    }
    if (!run_a4_dora_enum_case(
            "rc13_koku_chii_dr0.4",
            marked_aut,
            witness,
            sup_ck,
            13,
            th_ck,
            (1ULL << 33U),
            (1ULL << 27U) | (1ULL << 4U),
            dora_ck,
            1U,
            1U,
            0.4,
            true,
            true
        )) {
        return false;
    }

    std::printf("[TEST 5] A4 4-state saturating dora DFA + red-5 split vs 37-tile enum OK\n");
    return true;
}

bool run_a4_forced_hv_sampling_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3,
    double delta_red,
    u64& rng
) {
    struct HvState {
        Hand37Key key{};
        double log_w = 0.0;
        double w = 0.0;
        double exact_p = 0.0;
    };

    std::vector<HvState> hv_states;
    std::unordered_map<Hand37Key, std::size_t, Hand37KeyHash> hv_idx;
    double z_hv_e = 0.0;
    Hand37Key invalid_low_dora{};
    bool has_low_dora = false;

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, true, true)) {
            return;
        }
        const bool waits_a =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, true, true);
        if (!waits_a) {
            return;
        }
        for (u8 rm = 0U; rm < 8U; ++rm) {
            if ((rm & ~red_unseen_mask3) != 0U) {
                continue;
            }
            const double w = single_seat_37_weight(
                supply.data(),
                theta,
                h.data(),
                red_unseen_mask3,
                rm,
                true,
                delta_red
            );
            if (w <= 0.0) {
                continue;
            }
            const int d = hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm);
            if (d >= 3) {
                const Hand37Key key{h, rm};
                hv_idx.emplace(key, hv_states.size());
                hv_states.push_back(HvState{key, std::log(w), w, 0.0});
                z_hv_e += w;
            } else if (!has_low_dora) {
                invalid_low_dora = Hand37Key{h, rm};
                has_low_dora = true;
            }
        }
    });

    if (hv_states.empty() || z_hv_e <= 0.0) {
        std::fprintf(stderr, "FAIL[6/%s]: enumerated 0 HV states\n", name);
        return false;
    }
    const double log_z_hv_e = std::log(z_hv_e);
    for (HvState& st : hv_states) {
        st.exact_p = st.w / z_hv_e;
    }

    MarkedDoraWorkspace dws;
    if (!dws.prepare_forced_wait_hv(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            req_wait_mask,
            dora_mult34.data(),
            d_meld,
            red_unseen_mask3,
            true,
            true,
            true,
            delta_red
        ) ||
        !dws.has_forced_hv_hand()) {
        std::fprintf(stderr, "FAIL[6/%s]: prepare_forced_wait_hv failed\n", name);
        return false;
    }

    double max_eval_err = 0.0;
    for (const HvState& st : hv_states) {
        const double lq = dws.eval_log_q_forced_hv(marked_aut, st.key.h.data(), st.key.red_mask3);
        const double err = std::fabs(lq - (st.log_w - log_z_hv_e));
        if (!std::isfinite(lq) || err > max_eval_err) {
            max_eval_err = err;
        }
    }
    if (max_eval_err > 1.0e-12) {
        std::fprintf(stderr, "FAIL[6/%s]: eval_log_q_forced_hv max_err=%.3e\n", name, max_eval_err);
        return false;
    }
    if (has_low_dora &&
        std::isfinite(dws.eval_log_q_forced_hv(
            marked_aut,
            invalid_low_dora.h.data(),
            invalid_low_dora.red_mask3
        ))) {
        std::fprintf(stderr, "FAIL[6/%s]: eval_log_q_forced_hv finite for dora<3 hand\n", name);
        return false;
    }

    constexpr int kSamples = 50000;
    std::vector<u64> counts(hv_states.size(), 0ULL);
    double max_sample_lq_err = 0.0;
    for (int s = 0; s < kSamples; ++s) {
        std::array<u8, kTileFaces> h{};
        u8 rm = 0U;
        double log_q_fb = 0.0;
        if (!dws.sample_forced_hv(marked_aut, rng, h.data(), rm, &log_q_fb)) {
            std::fprintf(stderr, "FAIL[6/%s]: sample_forced_hv rejected at s=%d\n", name, s);
            return false;
        }
        if (!hand_within_supply(supply.data(), h.data(), rc_o) ||
            !red_mask_valid_for_hand(supply.data(), h.data(), red_unseen_mask3, rm) ||
            !witness.accepts(h.data(), rc_o, genbutsu_mask, true, true) ||
            witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, true, true) ||
            hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm) < 3) {
            std::fprintf(
                stderr,
                "FAIL[6/%s]: sample_forced_hv violated invariant at s=%d (rm=%u, dora=%d)\n",
                name,
                s,
                static_cast<unsigned>(rm),
                hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm)
            );
            return false;
        }
        const auto it = hv_idx.find(Hand37Key{h, rm});
        if (it == hv_idx.end()) {
            std::fprintf(stderr, "FAIL[6/%s]: sample_forced_hv emitted unenumerated state\n", name);
            return false;
        }
        const double lq_eval = dws.eval_log_q_forced_hv(marked_aut, h.data(), rm);
        const double lq_enum = hv_states[it->second].log_w - log_z_hv_e;
        const double err = std::max(std::fabs(log_q_fb - lq_eval), std::fabs(lq_eval - lq_enum));
        if (!std::isfinite(log_q_fb) || err > max_sample_lq_err) {
            max_sample_lq_err = err;
        }
        ++counts[it->second];
    }
    if (max_sample_lq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[6/%s]: sample_forced_hv log_q_fb max_err=%.3e\n",
            name,
            max_sample_lq_err
        );
        return false;
    }

    double tv = 0.0;
    double expected_tv = 0.0;
    constexpr double kInvSqrtTwoPi = 0.3989422804014327;
    for (std::size_t i = 0U; i < hv_states.size(); ++i) {
        const double p = hv_states[i].exact_p;
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
        tv += 0.5 * std::fabs(emp - p);
        expected_tv +=
            kInvSqrtTwoPi * std::sqrt(std::max(0.0, p * (1.0 - p)) / static_cast<double>(kSamples));
    }
    const double tv_limit = std::max(0.015, expected_tv + 0.012);
    if (tv > tv_limit) {
        std::fprintf(
            stderr,
            "FAIL[6/%s]: M=%zu empirical TV=%.5f (E[TV]=%.5f lim=%.5f)\n",
            name,
            hv_states.size(),
            tv,
            expected_tv,
            tv_limit
        );
        return false;
    }

    std::printf(
        "  [6/%s] hv_states=%zu lq_err=%.2e TV=%.4f OK\n",
        name,
        hv_states.size(),
        max_sample_lq_err,
        tv
    );
    return true;
}

bool test_6_a4_forced_hv_sampling(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[2] = 2U;
    supply[3] = 3U;
    supply[4] = 3U;
    supply[5] = 2U;
    supply[11] = 2U;
    supply[12] = 3U;
    supply[13] = 3U;
    supply[27] = 2U;

    std::array<double, kTileFaces> th{};
    th[2] = 0.12;
    th[3] = -0.25;
    th[4] = 0.35;
    th[5] = -0.10;
    th[11] = 0.20;
    th[12] = -0.18;
    th[13] = 0.28;
    th[27] = -0.15;

    std::array<u8, kTileFaces> dora{};
    dora[3] = 1U;
    dora[4] = 1U;
    dora[12] = 1U;
    dora[13] = 1U;

    const u64 g_mask = (1ULL << 27U);
    const u64 a_mask = (1ULL << 2U) | (1ULL << 11U);
    const u8 red_unseen = 3U;

    if (!run_a4_forced_hv_sampling_case(
            "dr0.0",
            marked_aut,
            witness,
            supply,
            7,
            th,
            g_mask,
            a_mask,
            dora,
            0U,
            red_unseen,
            0.0,
            rng
        )) {
        return false;
    }
    if (!run_a4_forced_hv_sampling_case(
            "dr0.4",
            marked_aut,
            witness,
            supply,
            7,
            th,
            g_mask,
            a_mask,
            dora,
            0U,
            red_unseen,
            0.4,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 6] A4 zero-rejection forced-wait high-dora sampling OK\n");
    return true;
}

bool check_mis_sample_conserved_37(
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const HalfSuitGenbutsuWitness& witness,
    const DefensiveMisSample& s,
    bool& out_exact_in_e,
    bool& out_exact_in_v
) noexcept {
    // 1. Check 34-face conservation & seat hand sizes + predicates.
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int tot = static_cast<int>(s.hands34[0][f]) + static_cast<int>(s.hands34[1][f]) +
            static_cast<int>(s.hands34[2][f]) + static_cast<int>(s.wall34[f]);
        if (tot != static_cast<int>(spec.supply[fi])) {
            return false;
        }
    }
    for (int i = 0; i < kOpponents; ++i) {
        const SeatSpec& sp = spec.seats[static_cast<std::size_t>(i)];
        int sum = 0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (s.hands34[i][f] > 4U) {
                return false;
            }
            sum += static_cast<int>(s.hands34[i][f]);
        }
        if (sum != sp.rc_o) {
            return false;
        }
        if (!sp.use_tenpai_mixture && sp.tenpai_required) {
            if (!witness.accepts(
                    s.hands34[i],
                    sp.rc_o,
                    sp.genbutsu_mask,
                    sp.allow_chiitoi,
                    sp.allow_kokushi
                )) {
                return false;
            }
        }
    }

    // 2. Check 37-tile consistency with 34-face counts & exact unseen red-5 conservation.
    for (int i = 0; i < kOpponents; ++i) {
        for (int f = 0; f < kTileFaces; ++f) {
            int red_idx = -1;
            if (f == 4) {
                red_idx = 34;
            } else if (f == 13) {
                red_idx = 35;
            } else if (f == 22) {
                red_idx = 36;
            }
            const u8 folded =
                static_cast<u8>(s.hands37[i][f] + ((red_idx >= 0) ? s.hands37[i][red_idx] : 0U));
            if (folded != s.hands34[i][f]) {
                return false;
            }
        }
    }
    for (int f = 0; f < kTileFaces; ++f) {
        int red_idx = -1;
        if (f == 4) {
            red_idx = 34;
        } else if (f == 13) {
            red_idx = 35;
        } else if (f == 22) {
            red_idx = 36;
        }
        const u8 folded = static_cast<u8>(s.wall37[f] + ((red_idx >= 0) ? s.wall37[red_idx] : 0U));
        if (folded != s.wall34[f]) {
            return false;
        }
    }
    for (int m = 0; m < 3; ++m) {
        const int f5 = kRedFace34[m];
        const int r37 = 34 + m;
        const int exp_red = ((((cfg.red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U) &&
                             (spec.supply[static_cast<std::size_t>(f5)] > 0U))
            ? 1
            : 0;
        const int got_red = static_cast<int>(s.hands37[0][r37]) +
            static_cast<int>(s.hands37[1][r37]) + static_cast<int>(s.hands37[2][r37]) +
            static_cast<int>(s.wall37[r37]);
        if (got_red != exp_red) {
            return false;
        }
        const int exp_black = static_cast<int>(spec.supply[static_cast<std::size_t>(f5)]) - exp_red;
        const int got_black = static_cast<int>(s.hands37[0][f5]) +
            static_cast<int>(s.hands37[1][f5]) + static_cast<int>(s.hands37[2][f5]) +
            static_cast<int>(s.wall37[f5]);
        if (got_black != exp_black) {
            return false;
        }
    }

    // 3. Recompute exact event indicators in_e and in_v for target_seat.
    const int ts = cfg.target_seat;
    const SeatSpec& tsp = spec.seats[static_cast<std::size_t>(ts)];
    out_exact_in_e = witness.accepts(
                         s.hands34[ts],
                         tsp.rc_o,
                         tsp.genbutsu_mask,
                         tsp.allow_chiitoi,
                         tsp.allow_kokushi
                     ) &&
        !witness.accepts(
            s.hands34[ts],
            tsp.rc_o,
            tsp.genbutsu_mask | cfg.req_wait_mask,
            tsp.allow_chiitoi,
            tsp.allow_kokushi
        );
    const u8 ts_rm = static_cast<u8>(
        (s.hands37[ts][34] != 0U ? 1U : 0U) | (s.hands37[ts][35] != 0U ? 2U : 0U) |
        (s.hands37[ts][36] != 0U ? 4U : 0U)
    );
    const int d_ts = hand_dora_37(s.hands34[ts], cfg.dora_mult34.data(), cfg.d_meld, ts_rm);
    out_exact_in_v = out_exact_in_e && (d_ts >= 3);
    return true;
}

void enumerate_3seat_37_integrals(
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const HalfSuitGenbutsuWitness& witness,
    double& out_i_tot,
    double& out_i_e,
    double& out_i_v,
    u64& out_worlds34
) {
    out_i_tot = 0.0;
    out_i_e = 0.0;
    out_i_v = 0.0;
    out_worlds34 = 0ULL;

    struct SeatCand {
        std::array<u8, kTileFaces> h{};
        double log_a = 0.0;
    };

    auto enum_seat_cands = [&](int si, const u8 sup[kTileFaces]) {
        std::vector<SeatCand> out;
        const SeatSpec& sp = spec.seats[static_cast<std::size_t>(si)];
        for_each_hand_on_supply(sup, sp.rc_o, [&](const std::array<u8, kTileFaces>& h) {
            const double la = seat_mixture_log_a(witness, sp, h.data());
            if (std::isfinite(la)) {
                out.push_back(SeatCand{h, la});
            }
        });
        return out;
    };

    const auto c0 = enum_seat_cands(0, spec.supply.data());
    const int ts = cfg.target_seat;
    const SeatSpec& tsp = spec.seats[static_cast<std::size_t>(ts)];

    for (const SeatCand& s0 : c0) {
        std::array<u8, kTileFaces> r1{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - s0.h[fi]);
        }
        const auto c1 = enum_seat_cands(1, r1.data());
        for (const SeatCand& s1 : c1) {
            std::array<u8, kTileFaces> r2{};
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                r2[fi] = static_cast<u8>(r1[fi] - s1.h[fi]);
            }
            const auto c2 = enum_seat_cands(2, r2.data());
            for (const SeatCand& s2 : c2) {
                std::array<u8, kTileFaces> w{};
                double log_mult = 0.0;
                for (int f = 0; f < kTileFaces; ++f) {
                    const auto fi = static_cast<std::size_t>(f);
                    const u8 cf = spec.supply[fi];
                    w[fi] = static_cast<u8>(r2[fi] - s2.h[fi]);
                    log_mult += detail::kLogFact[cf] - detail::kLogFact[w[fi]] -
                        detail::kLogFact[s0.h[fi]] - detail::kLogFact[s1.h[fi]] -
                        detail::kLogFact[s2.h[fi]];
                }
                const double gamma34 = std::exp(log_mult + s0.log_a + s1.log_a + s2.log_a);
                ++out_worlds34;
                out_i_tot += gamma34;

                const std::array<u8, kTileFaces>& h_ts =
                    (ts == 0) ? s0.h : ((ts == 1) ? s1.h : s2.h);
                const bool in_e = witness.accepts(
                                      h_ts.data(),
                                      tsp.rc_o,
                                      tsp.genbutsu_mask,
                                      tsp.allow_chiitoi,
                                      tsp.allow_kokushi
                                  ) &&
                    !witness.accepts(
                        h_ts.data(),
                        tsp.rc_o,
                        tsp.genbutsu_mask | cfg.req_wait_mask,
                        tsp.allow_chiitoi,
                        tsp.allow_kokushi
                    );
                if (!in_e) {
                    continue;
                }
                out_i_e += gamma34;

                // Exact exchangeable red-5 probability for target_seat across all 3 suits.
                for (u8 rm = 0U; rm < 8U; ++rm) {
                    if ((rm & ~cfg.red_unseen_mask3) != 0U) {
                        continue;
                    }
                    double p_rm = 1.0;
                    for (int m = 0; m < 3; ++m) {
                        const int f5 = kRedFace34[m];
                        const u8 cf5 = spec.supply[static_cast<std::size_t>(f5)];
                        if (((cfg.red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) == 0U ||
                            cf5 == 0U) {
                            continue;
                        }
                        const double p_ts =
                            static_cast<double>(h_ts[static_cast<std::size_t>(f5)]) /
                            static_cast<double>(cf5);
                        const bool has_r = ((rm >> static_cast<unsigned>(m)) & 1U) != 0U;
                        p_rm *= has_r ? p_ts : (1.0 - p_ts);
                    }
                    if (p_rm <= 0.0) {
                        continue;
                    }
                    if (hand_dora_37(h_ts.data(), cfg.dora_mult34.data(), cfg.d_meld, rm) >= 3) {
                        out_i_v += gamma34 * p_rm;
                    }
                }
            }
        }
    }
}

bool run_a5_mis_unbiased_case(
    const char* name,
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    u64& rng
) {
    double i_tot = 0.0;
    double i_e = 0.0;
    double i_v = 0.0;
    u64 worlds34 = 0ULL;
    enumerate_3seat_37_integrals(spec, cfg, witness, i_tot, i_e, i_v, worlds34);
    if (worlds34 == 0ULL || i_tot <= 0.0 || i_e <= 0.0 || i_v <= 0.0 || !(i_v < i_e) ||
        !(i_e < i_tot)) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: degenerate 3-seat enumeration worlds=%llu I=(%.3e,%.3e,%.3e)\n",
            name,
            static_cast<unsigned long long>(worlds34),
            i_tot,
            i_e,
            i_v
        );
        return false;
    }

    constexpr int kBatches = 200;
    std::vector<double> est_tot(kBatches, 0.0);
    std::vector<double> est_e(kBatches, 0.0);
    std::vector<double> est_v(kBatches, 0.0);
    DefensiveMisWorkspace ws;
    std::vector<DefensiveMisSample> samples;
    u64 total_valid = 0ULL;
    u64 total_dead = 0ULL;
    double max_ratio_err = 0.0;
    double max_logw_err = 0.0;

    for (int b = 0; b < kBatches; ++b) {
        DefensiveMisBatchSummary sum{};
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                sum
            ) ||
            !sum.ok) {
            std::fprintf(stderr, "FAIL[7/%s]: MIS batch %d failed\n", name, b);
            return false;
        }
        const int k_tot = sum.k_eff[0] + sum.k_eff[1] + sum.k_eff[2];
        if (k_tot <= 0 || static_cast<int>(samples.size()) != k_tot ||
            sum.valid_count + sum.dead_end_count != k_tot || sum.k_eff[1] <= 0 ||
            sum.k_eff[2] <= 0) {
            std::fprintf(
                stderr,
                "FAIL[7/%s]: batch %d count mismatch k_tot=%d samples=%zu valid=%d dead=%d\n",
                name,
                b,
                k_tot,
                samples.size(),
                sum.valid_count,
                sum.dead_end_count
            );
            return false;
        }
        total_valid += static_cast<u64>(sum.valid_count);
        total_dead += static_cast<u64>(sum.dead_end_count);

        double bt = 0.0;
        double be = 0.0;
        double bv = 0.0;
        for (const DefensiveMisSample& s : samples) {
            if (!s.valid) {
                if (std::isfinite(s.log_w_mis)) {
                    std::fprintf(
                        stderr,
                        "FAIL[7/%s]: dead-end sample has finite log_w_mis\n",
                        name
                    );
                    return false;
                }
                continue;
            }
            bool exact_e = false;
            bool exact_v = false;
            if (!check_mis_sample_conserved_37(spec, cfg, witness, s, exact_e, exact_v)) {
                std::fprintf(stderr, "FAIL[7/%s]: 37-tile conservation/legality violation\n", name);
                return false;
            }
            if (s.in_e != exact_e || s.in_v != exact_v) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: event flag mismatch in_e=%d(%d) in_v=%d(%d)\n",
                    name,
                    s.in_e ? 1 : 0,
                    exact_e ? 1 : 0,
                    s.in_v ? 1 : 0,
                    exact_v ? 1 : 0
                );
                return false;
            }
            if ((s.branch_id == 1U && !s.in_e) || (s.branch_id == 2U && !s.in_v)) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: targeted branch %u violated forced event\n",
                    name,
                    static_cast<unsigned>(s.branch_id)
                );
                return false;
            }
            if (s.ratio_rmix_over_r0 < sum.lam[0] - 1.0e-12) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: defensive bound violated ratio=%.12f < lam0=%.12f\n",
                    name,
                    s.ratio_rmix_over_r0,
                    sum.lam[0]
                );
                return false;
            }
            const double exp_ratio = sum.lam[0] +
                ((s.in_e && sum.k_eff[1] > 0) ? (sum.lam[1] / sum.p_e) : 0.0) +
                ((s.in_v && sum.k_eff[2] > 0) ? (sum.lam[2] / sum.p_v) : 0.0);
            const double rerr = std::fabs(s.ratio_rmix_over_r0 - exp_ratio);
            if (rerr > max_ratio_err) {
                max_ratio_err = rerr;
            }
            const double exp_lw = s.log_w_base - std::log(s.ratio_rmix_over_r0);
            const double lwerr = std::fabs(s.log_w_mis - exp_lw);
            if (!std::isfinite(s.log_w_mis) || lwerr > max_logw_err) {
                max_logw_err = lwerr;
            }

            const double w = std::exp(s.log_w_mis);
            bt += w;
            if (s.in_e) {
                be += w;
            }
            if (s.in_v) {
                bv += w;
            }
        }
        const double inv_k = 1.0 / static_cast<double>(k_tot);
        est_tot[static_cast<std::size_t>(b)] = bt * inv_k;
        est_e[static_cast<std::size_t>(b)] = be * inv_k;
        est_v[static_cast<std::size_t>(b)] = bv * inv_k;
    }

    if (total_dead == 0ULL) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: expected non-zero dead-end count to test zero-retry rule\n",
            name
        );
        return false;
    }
    if (max_ratio_err > 1.0e-12 || max_logw_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: MIS identity mismatch ratio_err=%.3e logw_err=%.3e\n",
            name,
            max_ratio_err,
            max_logw_err
        );
        return false;
    }

    auto mean_se = [](const std::vector<double>& v, double& out_mean, double& out_se) {
        double s = 0.0;
        for (double x : v) {
            s += x;
        }
        out_mean = s / static_cast<double>(v.size());
        double var = 0.0;
        for (double x : v) {
            const double d = x - out_mean;
            var += d * d;
        }
        var /= static_cast<double>(v.size() - 1U);
        out_se = std::sqrt(var / static_cast<double>(v.size()));
    };

    double m_tot = 0.0;
    double se_tot = 0.0;
    double m_e = 0.0;
    double se_e = 0.0;
    double m_v = 0.0;
    double se_v = 0.0;
    mean_se(est_tot, m_tot, se_tot);
    mean_se(est_e, m_e, se_e);
    mean_se(est_v, m_v, se_v);

    const double z_tot = std::fabs(m_tot - i_tot) / se_tot;
    const double z_e = std::fabs(m_e - i_e) / se_e;
    const double z_v = std::fabs(m_v - i_v) / se_v;
    if (!(se_tot > 0.0 && se_e > 0.0 && se_v > 0.0) || z_tot > 3.5 || z_e > 3.5 || z_v > 3.5) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: unbiasedness gate failed z=(%.2f, %.2f, %.2f) "
            "est=(%.4e,%.4e,%.4e) true=(%.4e,%.4e,%.4e)\n",
            name,
            z_tot,
            z_e,
            z_v,
            m_tot,
            m_e,
            m_v,
            i_tot,
            i_e,
            i_v
        );
        return false;
    }

    std::printf(
        "  [7/%s] worlds34=%llu valid=%llu dead=%llu z=(%.2f,%.2f,%.2f) ratio_err=%.2e "
        "logw_err=%.2e OK\n",
        name,
        static_cast<unsigned long long>(worlds34),
        static_cast<unsigned long long>(total_valid),
        static_cast<unsigned long long>(total_dead),
        z_tot,
        z_e,
        z_v,
        max_ratio_err,
        max_logw_err
    );
    return true;
}

bool test_7_a5_defensive_mis_unbiasedness(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    // 8-face 14-tile supply (rc_o = 4, 4, 4, wall = 2): guaranteed sequential dead-ends at seat 2
    // when seats 0+1 consume 4m/5m/6m leaving only honor singletons.
    Joint3SeatSpec spec{};
    spec.supply[3] = 2U;
    spec.supply[4] = 2U;
    spec.supply[5] = 2U;
    spec.supply[27] = 2U;
    spec.supply[28] = 2U;
    spec.supply[29] = 2U;
    spec.supply[30] = 1U;
    spec.supply[31] = 1U;

    for (int i = 0; i < kOpponents; ++i) {
        SeatSpec& sp = spec.seats[static_cast<std::size_t>(i)];
        sp.rc_o = 4;
        sp.tenpai_required = true;
        sp.allow_chiitoi = true;
        sp.allow_kokushi = true;
        for (int f = 0; f < kTileFaces; ++f) {
            sp.theta[static_cast<std::size_t>(f)] =
                0.18 * std::sin(static_cast<double>((i + 1) * (f + 2)));
        }
    }
    spec.seats[0].genbutsu_mask = (1ULL << 27U);

    DefensiveMisConfig cfg{};
    cfg.target_seat = 0;
    cfg.req_wait_mask = (1ULL << 4U) | (1ULL << 28U);
    cfg.dora_mult34[4] = 1U;
    cfg.dora_mult34[28] = 1U;
    cfg.d_meld = 0U;
    cfg.red_unseen_mask3 = 1U;  // red 0m flips 4m5m6m+S between E\V (2 dora) and V (3 dora)
    cfg.k_ordinary = 128;
    cfg.k_marked_ron = 32;
    cfg.k_marked_hv = 32;
    cfg.scarcity_delta = 0.25;

    // 7a: Pure-tenpai target_seat.
    if (!run_a5_mis_unbiased_case("pure_tenpai", fast_dfa, marked_aut, witness, spec, cfg, rng)) {
        return false;
    }

    // 7b: A2 shared-theta mixture target_seat.
    Joint3SeatSpec spec_mix = spec;
    spec_mix.seats[0].tenpai_required = false;
    spec_mix.seats[0].use_tenpai_mixture = true;
    spec_mix.seats[0].mix_shared_theta = true;
    spec_mix.seats[0].mix_b0 = 0.0;
    spec_mix.seats[0].mix_b1 = 0.85;
    if (!run_a5_mis_unbiased_case(
            "a2_shared_mixture",
            fast_dfa,
            marked_aut,
            witness,
            spec_mix,
            cfg,
            rng
        )) {
        return false;
    }

    // 7c: A2 two-branch distinct-theta mixture target_seat.
    Joint3SeatSpec spec_2b = spec_mix;
    spec_2b.seats[0].mix_shared_theta = false;
    spec_2b.seats[0].mix_b0 = -0.30;
    spec_2b.seats[0].mix_b1 = 0.75;
    for (int f = 0; f < kTileFaces; ++f) {
        spec_2b.seats[0].theta_tenpai[static_cast<std::size_t>(f)] =
            0.24 * std::cos(static_cast<double>(f + 5));
    }
    if (!run_a5_mis_unbiased_case(
            "a2_two_branch_mixture",
            fast_dfa,
            marked_aut,
            witness,
            spec_2b,
            cfg,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 7] A5 3-seat 128/32/32 defensive MIS balance heuristic & unbiasedness OK\n");
    return true;
}

bool test_8_a5_realistic_13tile_benchmark_and_collapse(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    // Realistic late-game 34-face unseen supply (72 unseen tiles, rc_o = 13/13/13, 33 wall tiles).
    static constexpr u8 kLateSupply[kTileFaces] = {
        2, 2, 3, 2, 3, 2, 2, 2, 2,  // man (5m = 3 incl 0m)
        2, 3, 2, 3, 3, 2, 2, 2, 1,  // pin (5p = 3 incl 0p)
        2, 2, 3, 2, 3, 2, 3, 2, 1,  // sou (5s = 3 incl 0s)
        2, 2, 2, 2, 2, 1, 1,  // honors
    };

    Joint3SeatSpec spec{};
    for (int f = 0; f < kTileFaces; ++f) {
        spec.supply[static_cast<std::size_t>(f)] = kLateSupply[f];
    }
    for (int i = 0; i < kOpponents; ++i) {
        SeatSpec& sp = spec.seats[static_cast<std::size_t>(i)];
        sp.rc_o = 13;
        sp.allow_chiitoi = true;
        sp.allow_kokushi = true;
        for (int f = 0; f < kTileFaces; ++f) {
            sp.theta[static_cast<std::size_t>(f)] =
                0.22 * std::cos(static_cast<double>((i + 1) * (f + 3)) * 0.71);
        }
    }
    // Seat 0: Riichi target with 5 genbutsu discards.
    spec.seats[0].tenpai_required = true;
    spec.seats[0].genbutsu_mask =
        (1ULL << 0U) | (1ULL << 8U) | (1ULL << 27U) | (1ULL << 32U) | (1ULL << 33U);
    // Seat 1: Non-Riichi A2 mixture opponent.
    spec.seats[1].tenpai_required = false;
    spec.seats[1].use_tenpai_mixture = true;
    spec.seats[1].mix_shared_theta = true;
    spec.seats[1].mix_b0 = 0.0;
    spec.seats[1].mix_b1 = 0.50;
    spec.seats[1].genbutsu_mask = (1ULL << 17U) | (1ULL << 26U);
    // Seat 2: Unconstrained bag opponent.
    spec.seats[2].tenpai_required = false;

    DefensiveMisWorkspace ws;
    std::vector<DefensiveMisSample> samples;

    // 8a: Zero-V auto-collapse check (zero dora indicators, zero unseen reds, d_meld = 0).
    {
        DefensiveMisConfig cfg_zero_v{};
        cfg_zero_v.target_seat = 0;
        cfg_zero_v.req_wait_mask = (1ULL << 3U) | (1ULL << 12U) | (1ULL << 21U);
        cfg_zero_v.d_meld = 0U;
        cfg_zero_v.red_unseen_mask3 = 0U;
        cfg_zero_v.k_ordinary = 128;
        cfg_zero_v.k_marked_ron = 32;
        cfg_zero_v.k_marked_hv = 32;
        cfg_zero_v.scarcity_delta = 0.25;

        DefensiveMisBatchSummary sum{};
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg_zero_v,
                ws,
                rng,
                samples,
                sum
            ) ||
            !sum.ok) {
            std::fprintf(stderr, "FAIL[8a]: zero-V auto-collapse batch failed\n");
            return false;
        }
        if (sum.k_eff[2] != 0 || sum.lam[2] != 0.0 || sum.p_v != 0.0 ||
            std::fabs((sum.lam[0] + sum.lam[1] + sum.lam[2]) - 1.0) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[8a]: zero-V did not auto-collapse cleanly k_eff=(%d,%d,%d) "
                "lam=(%.4f,%.4f,%.4f) p_v=%.3e\n",
                sum.k_eff[0],
                sum.k_eff[1],
                sum.k_eff[2],
                sum.lam[0],
                sum.lam[1],
                sum.lam[2],
                sum.p_v
            );
            return false;
        }
        for (const DefensiveMisSample& s : samples) {
            if (s.branch_id == 2U) {
                std::fprintf(stderr, "FAIL[8a]: emitted branch 2 sample despite zero-V collapse\n");
                return false;
            }
            if (!s.valid) {
                continue;
            }
            bool exact_e = false;
            bool exact_v = false;
            if (!check_mis_sample_conserved_37(spec, cfg_zero_v, witness, s, exact_e, exact_v) ||
                s.in_e != exact_e || s.in_v || exact_v) {
                std::fprintf(stderr, "FAIL[8a]: conservation/furiten/V error in zero-V collapse\n");
                return false;
            }
        }
        std::printf(
            "  [8a/zero_V_collapse] k_eff=(%d,%d,%d) lam=(%.3f,%.3f,%.3f) valid=%d/%zu OK\n",
            sum.k_eff[0],
            sum.k_eff[1],
            sum.k_eff[2],
            sum.lam[0],
            sum.lam[1],
            sum.lam[2],
            sum.valid_count,
            samples.size()
        );
    }

    // 8b: Full realistic 13-tile 3-seat 128/32/32 benchmark.
    DefensiveMisConfig cfg{};
    cfg.target_seat = 0;
    cfg.req_wait_mask = (1ULL << 3U) | (1ULL << 12U) | (1ULL << 21U);
    cfg.dora_mult34[4] = 1U;
    cfg.dora_mult34[13] = 1U;
    cfg.d_meld = 0U;
    cfg.red_unseen_mask3 = 7U;
    cfg.k_ordinary = 128;
    cfg.k_marked_ron = 32;
    cfg.k_marked_hv = 32;
    cfg.scarcity_delta = 0.25;

    // Warmup 2 roots.
    for (int w = 0; w < 2; ++w) {
        DefensiveMisBatchSummary warm{};
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                warm
            ) ||
            !warm.ok) {
            std::fprintf(stderr, "FAIL[8b]: warmup root %d failed\n", w);
            return false;
        }
    }

    // Verify 10 full roots for 0 conservation errors and 0 furiten/event violations.
    constexpr int kVerifyRoots = 10;
    u64 valid_tot = 0ULL;
    u64 dead_tot = 0ULL;
    DefensiveMisBatchSummary last_sum{};
    for (int r = 0; r < kVerifyRoots; ++r) {
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                last_sum
            ) ||
            !last_sum.ok) {
            std::fprintf(stderr, "FAIL[8b]: verify root %d failed\n", r);
            return false;
        }
        valid_tot += static_cast<u64>(last_sum.valid_count);
        dead_tot += static_cast<u64>(last_sum.dead_end_count);
        for (const DefensiveMisSample& s : samples) {
            if (!s.valid) {
                continue;
            }
            bool exact_e = false;
            bool exact_v = false;
            if (!check_mis_sample_conserved_37(spec, cfg, witness, s, exact_e, exact_v) ||
                s.in_e != exact_e || s.in_v != exact_v || (s.branch_id == 1U && !s.in_e) ||
                (s.branch_id == 2U && !s.in_v) ||
                s.ratio_rmix_over_r0 < last_sum.lam[0] - 1.0e-12 || !std::isfinite(s.log_w_mis)) {
                std::fprintf(
                    stderr,
                    "FAIL[8b]: invariant violation on realistic 13-tile root %d\n",
                    r
                );
                return false;
            }
        }
    }

    // Pure untimed-overhead benchmark over 20 roots.
    constexpr int kBenchRoots = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kBenchRoots; ++r) {
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                last_sum
            ) ||
            !last_sum.ok) {
            std::fprintf(stderr, "FAIL[8b]: bench root %d failed\n", r);
            return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_root = std::chrono::duration<double, std::micro>(t1 - t0).count() /
        static_cast<double>(kBenchRoots);

    if (last_sum.k_eff[1] != 32 || last_sum.k_eff[2] != 32 || valid_tot == 0ULL) {
        std::fprintf(stderr, "FAIL[8b]: expected active 128/32/32 branches on realistic supply\n");
        return false;
    }

    std::printf(
        "[TEST 8] A5 realistic 13-tile 3-seat 128/32/32 bench: %.1f us/root "
        "(valid=%llu, dead=%llu, p_e=%.4f, p_v=%.4f, k_eff=%d/%d/%d) OK\n",
        us_per_root,
        static_cast<unsigned long long>(valid_tot),
        static_cast<unsigned long long>(dead_tot),
        last_sum.p_e,
        last_sum.p_v,
        last_sum.k_eff[0],
        last_sum.k_eff[1],
        last_sum.k_eff[2]
    );
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const UnifiedTenpaiDfa& fast_dfa = UnifiedTenpaiDfa::global();
    const MarkedGenbutsuAutomaton& marked_aut = MarkedGenbutsuAutomaton::global();
    const HalfSuitGenbutsuWitness& witness = HalfSuitGenbutsuWitness::global();

    u64 rng = 0x5245504F52543641ULL;
    (void)splitmix64_next(rng);

    const auto t_start = std::chrono::steady_clock::now();
    if (!test_1_a2_additive_mixture(fast_dfa, marked_aut, witness, rng) ||
        !test_2_a3_two_action_four_cell(marked_aut, witness) ||
        !test_3_a3_forced_wait_sampling_and_grad(marked_aut, witness, rng) ||
        !test_4_a3_near_cancellation_stress(marked_aut, witness, rng) ||
        !test_5_a4_dora_dfa_vs_37_enum(marked_aut, witness) ||
        !test_6_a4_forced_hv_sampling(marked_aut, witness, rng) ||
        !test_7_a5_defensive_mis_unbiasedness(fast_dfa, marked_aut, witness, rng) ||
        !test_8_a5_realistic_13tile_benchmark_and_collapse(fast_dfa, marked_aut, witness, rng)) {
        return 1;
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::printf("ALL REPORT #6 PHASE A HOST VERIFICATION TESTS PASSED (%.1f ms)\n", total_ms);
    return 0;
}
