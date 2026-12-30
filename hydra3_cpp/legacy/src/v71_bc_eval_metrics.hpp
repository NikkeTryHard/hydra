#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::bc_detail {

struct ProbeAccum {
    std::array<double, 5> bsum{};
    double bw = 0.0;
    std::vector<double> g1_s;
    std::vector<double> g1_s2;
    std::size_t g1_n = 0U;
    std::size_t probed = 0U;
    std::array<std::uint64_t, 256> b2_pos{};
    std::array<std::uint64_t, 256> b2_neg{};
    double b3_n = 0.0;
    double b3_yt = 0.0;
    double b3_yt2 = 0.0;
    double b3_err = 0.0;
    double b3_err2 = 0.0;
};

inline void compute_prf(
    double tp,
    double fp,
    double fn,
    double& pr,
    double& rc,
    double& f1
) noexcept {
    pr = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    rc = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    f1 = (pr + rc > 0.0) ? (2.0 * pr * rc / (pr + rc)) : 0.0;
}

inline void accumulate_belief_probe_span(
    ProbeAccum& acc,
    std::size_t np,
    std::size_t bins,
    const float* hp,
    const float* b2l,
    const std::uint8_t* b2t,
    const float* b3l,
    const float* b3d
) noexcept {
    const auto w = static_cast<double>(np);
    for (std::size_t i = 0U; i < 4U; ++i) {
        acc.bsum[i] += w * static_cast<double>(hp[i]);
    }
    acc.bsum[4] += w * static_cast<double>(hp[7]);
    acc.bw += w;
    for (std::size_t i = 0U; i < np * 3U; ++i) {
        if (b2t[i] <= 1U) {
            const double p = 1.0 / (1.0 + std::exp(-static_cast<double>(b2l[i])));
            const auto bin =
                static_cast<std::size_t>(std::clamp<long>(std::lround(p * 255.0), 0L, 255L));
            ++(b2t[i] == 1U ? acc.b2_pos[bin] : acc.b2_neg[bin]);
        }
    }
    for (std::size_t i = 0U; i < np && bins > 0U; ++i) {
        const float* row = b3l + i * bins;
        const float mx = *std::max_element(row, row + bins);
        double se = 0.0;
        double ev = 0.0;
        for (std::size_t k = 0U; k < bins; ++k) {
            const double ex = std::exp(static_cast<double>(row[k] - mx));
            const double c =
                -1.0 + (2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(bins));
            se += ex;
            ev += ex * c;
        }
        const double pred = (se > 0.0) ? (ev / se) : 0.0;
        const auto yt = static_cast<double>(b3d[i]);
        const double err = pred - yt;
        acc.b3_n += 1.0;
        acc.b3_yt += yt;
        acc.b3_yt2 += yt * yt;
        acc.b3_err += err;
        acc.b3_err2 += err * err;
    }
}

inline void merge_probe_accum(ProbeAccum& dst, const ProbeAccum& src) noexcept {
    for (std::size_t i = 0U; i < dst.bsum.size(); ++i) {
        dst.bsum[i] += src.bsum[i];
    }
    dst.bw += src.bw;
    for (std::size_t i = 0U; i < dst.g1_s.size() && i < src.g1_s.size(); ++i) {
        dst.g1_s[i] += src.g1_s[i];
        dst.g1_s2[i] += src.g1_s2[i];
    }
    dst.g1_n += src.g1_n;
    dst.probed += src.probed;
    for (std::size_t b = 0U; b < 256U; ++b) {
        dst.b2_pos[b] += src.b2_pos[b];
        dst.b2_neg[b] += src.b2_neg[b];
    }
    dst.b3_n += src.b3_n;
    dst.b3_yt += src.b3_yt;
    dst.b3_yt2 += src.b3_yt2;
    dst.b3_err += src.b3_err;
    dst.b3_err2 += src.b3_err2;
}

inline void copy_weight_canaries(const V71BcEvalResult& src, V71BcEvalResult& dst) noexcept {
    dst.ln_gamma_min = src.ln_gamma_min;
    dst.ln_gamma_max = src.ln_gamma_max;
    dst.attnres_q_max_abs = src.attnres_q_max_abs;
    dst.w2d_rms = src.w2d_rms;
    dst.w2d_max_rms = src.w2d_max_rms;
    dst.w2d_enc_l2 = src.w2d_enc_l2;
    dst.w2d_scorer_l2 = src.w2d_scorer_l2;
    dst.w2d_critic_l2 = src.w2d_critic_l2;
    dst.w2d_belief_l2 = src.w2d_belief_l2;
}

inline void finalize_bc_eval(
    const std::array<double, kernels::kBcV71MetricsFloats>& m,
    const ProbeAccum& acc,
    const V71ModelConfig& cfg,
    V71BcEvalResult& r
) noexcept {
    r.decisions = static_cast<std::uint64_t>(std::llround(m[0]));
    r.trainable = static_cast<std::uint64_t>(std::llround(m[1]));
    r.discard_n = static_cast<std::uint64_t>(std::llround(m[6]));
    r.call_n = static_cast<std::uint64_t>(std::llround(m[10]));
    r.riichi_n = static_cast<std::uint64_t>(std::llround(m[16]));
    r.logit_max_abs = m[31];
    if (r.trainable > 0U) {
        const double inv = 1.0 / static_cast<double>(r.trainable);
        r.ce_loss = m[2] * inv;
        r.top1_acc = m[3] * inv;
        r.top3_acc = m[4] * inv;
        r.entropy = m[5] * inv;
        r.mean_conf = m[29] * inv;
        r.logit_std = m[30] * inv;
        r.overconf = r.mean_conf - r.top1_acc;
    }
    if (r.discard_n > 0U) {
        const double inv = 1.0 / static_cast<double>(r.discard_n);
        r.discard_ce = m[7] * inv;
        r.discard_top1 = m[8] * inv;
        r.discard_top3 = m[9] * inv;
    }
    if (r.call_n > 0U) {
        const double inv = 1.0 / static_cast<double>(r.call_n);
        r.call_ce = m[11] * inv;
        r.call_top1 = m[12] * inv;
        compute_prf(m[13], m[14], m[15], r.call_prec, r.call_rec, r.call_f1);
    }
    if (r.riichi_n > 0U) {
        const double inv = 1.0 / static_cast<double>(r.riichi_n);
        r.riichi_ce = m[17] * inv;
        r.riichi_top1 = m[18] * inv;
        compute_prf(m[19], m[20], m[21], r.riichi_prec, r.riichi_rec, r.riichi_f1);
    }
    if (r.decisions > 0U) {
        const double inv = 1.0 / static_cast<double>(r.decisions);
        r.value_loss = m[22] * inv;
        r.value_brier = m[23] * inv;
        r.value_top1 = m[24] * inv;
        for (std::size_t c = 0U; c < 4U; ++c) {
            r.value_p_mean[c] = m[25U + c] * inv;
        }
    }
    if (acc.bw > 0.0) {
        const double inv = 1.0 / acc.bw;
        r.b1_loss = acc.bsum[0] * inv;
        r.b2a_loss = acc.bsum[1] * inv;
        r.b2b_loss = acc.bsum[2] * inv;
        r.b3_hl_loss = acc.bsum[3] * inv;
        r.b3_cls_loss = acc.bsum[4] * inv;
    }
    if (acc.g1_n > 0U && !acc.g1_s.empty()) {
        const double den =
            static_cast<double>(acc.g1_n) * kTokenCount * static_cast<double>(cfg.head_dim());
        double mn_sd = std::numeric_limits<double>::infinity();
        double mn_mu = std::numeric_limits<double>::infinity();
        double mx_mu = -std::numeric_limits<double>::infinity();
        int dead = 0;
        for (std::size_t i = 0U; i < acc.g1_s.size(); ++i) {
            const double mu = acc.g1_s[i] / den;
            const double sd = std::sqrt(std::max(0.0, acc.g1_s2[i] / den - mu * mu));
            mn_sd = std::min(mn_sd, sd);
            mn_mu = std::min(mn_mu, mu);
            mx_mu = std::max(mx_mu, mu);
            dead += (sd < 0.01 || mu < 0.05 || mu > 0.95) ? 1 : 0;
        }
        r.g1_min_head_std = mn_sd;
        r.g1_min_head_mean = mn_mu;
        r.g1_max_head_mean = mx_mu;
        r.g1_dead_heads = dead;
    }
    double tot_pos = 0.0;
    double tot_neg = 0.0;
    for (std::size_t b = 0U; b < 256U; ++b) {
        tot_pos += static_cast<double>(acc.b2_pos[b]);
        tot_neg += static_cast<double>(acc.b2_neg[b]);
    }
    if (tot_pos > 0.0 && tot_neg > 0.0) {
        double cum_neg = 0.0;
        double auc = 0.0;
        for (std::size_t b = 0U; b < 256U; ++b) {
            const auto p = static_cast<double>(acc.b2_pos[b]);
            const auto n = static_cast<double>(acc.b2_neg[b]);
            auc += p * (cum_neg + 0.5 * n);
            cum_neg += n;
        }
        r.b2_tenpai_auroc = auc / (tot_pos * tot_neg);
    }
    if (acc.b3_n > 1.0) {
        const double inv = 1.0 / acc.b3_n;
        const double vt = std::max(acc.b3_yt2 * inv - (acc.b3_yt * inv) * (acc.b3_yt * inv), 1e-12);
        const double ve =
            std::max(acc.b3_err2 * inv - (acc.b3_err * inv) * (acc.b3_err * inv), 0.0);
        r.b3_hlgauss_ev = 1.0 - ve / vt;
    }
}

}  // namespace hydra3::v71::bc_detail
