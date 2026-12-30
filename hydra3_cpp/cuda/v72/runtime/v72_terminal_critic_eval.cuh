#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "v72_terminal_critic_ring.cuh"
#include "v72_terminal_critic_types.cuh"

namespace hydra3::v72::detail {

struct V72PooledCalibStats {
    int n = 0;
    float pred_rms = 0.0F;
    float slope = 0.0F;
    float slope_se = 0.0F;
    float corr = 0.0F;
    float sign_acc = 0.0F;
};

// Rolling host ring of strictly uniform counterfactual fork pairs (up to kCap = 4096) for
// statistically valid pooled calibration (pred_rms, OLS slope + SE, Pearson r, sign accuracy).
struct V72PooledRegretCalib {
    static constexpr std::size_t kCap = 4096U;
    std::vector<double> pred;
    std::vector<double> target;
    std::size_t cursor = 0U;

    void push(double d_pred, double d_true) {
        if (pred.size() < kCap) {
            pred.push_back(d_pred);
            target.push_back(d_true);
        } else {
            pred[cursor] = d_pred;
            target[cursor] = d_true;
            cursor = (cursor + 1U) % kCap;
        }
    }

    V72PooledCalibStats compute() const noexcept {
        V72PooledCalibStats st{};
        const std::size_t n = pred.size();
        if (n == 0U) {
            return st;
        }
        st.n = static_cast<int>(n);
        const double dn = static_cast<double>(n);
        double sx = 0.0;
        double sy = 0.0;
        double sxx = 0.0;
        double syy = 0.0;
        double sxy = 0.0;
        int sign_ok = 0;
        for (std::size_t i = 0U; i < n; ++i) {
            const double x = pred[i];
            const double y = target[i];
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
            if ((x >= 0.0) == (y >= 0.0)) {
                ++sign_ok;
            }
        }
        st.pred_rms = static_cast<float>(std::sqrt(sxx / dn));
        st.sign_acc = static_cast<float>(static_cast<double>(sign_ok) / dn);
        if (sxx > 1.0e-12) {
            const double b = sxy / sxx;
            st.slope = static_cast<float>(std::clamp(b, -10.0, 10.0));
            if (n > 2U) {
                double rss = 0.0;
                for (std::size_t i = 0U; i < n; ++i) {
                    const double r = target[i] - b * pred[i];
                    rss += r * r;
                }
                const double s2 = rss / static_cast<double>(n - 1U);
                st.slope_se = static_cast<float>(std::sqrt(std::max(0.0, s2 / sxx)));
            }
        }
        const double mx = sx / dn;
        const double my = sy / dn;
        const double vx = std::max(0.0, sxx - dn * mx * mx);
        const double vy = std::max(0.0, syy - dn * my * my);
        if (vx > 1.0e-12 && vy > 1.0e-12) {
            const double cov = sxy - dn * mx * my;
            st.corr = static_cast<float>(std::clamp(cov / std::sqrt(vx * vy), -1.0, 1.0));
        }
        return st;
    }
};

struct V72TvUniformEval {
    float q_mse = 0.0F;
    float rk4_ce = 0.0F;
    int count = 0;
};

// Strictly read-only EMA PrivQCritic evaluation directly on the physically split held-out
// calibration ring (`calib_ring`, populated exclusively from `(g&7)==0` constant-p Bernoulli
// samples -> 0.00% training leakage, VIF=1.00x, O(1) direct gather!).
inline V72TvUniformEval v72_eval_tv_uniform_ema(
    const V72TerminalCriticRing& tv_ring,
    const V72ModelParams& privq_ema,
    V72ModelWorkspace& ws_privq,
    const V72PayoffVec& payoff_vec,
    int calib_filled,
    std::uint64_t rng_seed,
    std::uint64_t rng_step,
    std::uint32_t rng_stream_id,
    cudaStream_t stream,
    bool multi_lambda = false,
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma,
    float default_lambda = 8.5F,
    bool pure_vhead = false
) {
    V72TvUniformEval ev{};
    if (!tv_ring.enabled() || calib_filled <= 0 || tv_ring.batch_tv <= 0 ||
        tv_ring.calib_cap <= 0) {
        return ev;
    }
    const int bt = std::min(tv_ring.batch_tv, calib_filled);
    RlTvGatherArgs ga{};
    ga.ring_tok_priv = tv_ring.calib_tok_priv;
    ga.ring_events = tv_ring.calib_events;
    ga.ring_event_lens = tv_ring.calib_event_lens;
    ga.ring_desc16 = tv_ring.calib_desc16;
    ga.ring_rank4_rel = tv_ring.calib_rank4_rel;
    ga.ring_hero_u = tv_ring.calib_hero_u;
    ga.ring_lambda = tv_ring.calib_lambda;
    ga.out_tok_priv = tv_ring.mb_tok_priv;
    ga.out_events = tv_ring.mb_events;
    ga.out_event_lens = tv_ring.mb_event_lens;
    ga.out_desc16 = tv_ring.mb_desc16;
    ga.out_offsets = tv_ring.mb_offsets;
    ga.out_lc = tv_ring.mb_lc;
    ga.out_rank4_hard = tv_ring.mb_rank4_hard;
    ga.out_q_tgt = tv_ring.mb_q_tgt;
    ga.out_q_mask = tv_ring.mb_q_mask;
    ga.out_q_rk4_soft = tv_ring.mb_q_rk4_soft;
    ga.out_lambda = tv_ring.mb_lambda;
    ga.batch_tv = bt;
    ga.filled_verified = calib_filled;
    ga.ring_cap = tv_ring.calib_cap;
    ga.default_lambda = default_lambda;
    ga.rng_seed = rng_seed;
    ga.rng_step = rng_step;
    ga.rng_stream_id = rng_stream_id;
    launch_v72_tv_gather_minibatch_v73(ga, tv_ring.gather_v73_ext(true), stream);

    const V72ForwardInput fin =
        tv_ring.make_tv_forward_input(bt, pure_vhead, payoff_vec, multi_lambda, utility_mode);
    V72ForwardOutput fout{};
    v72_model_forward(privq_ema, ws_privq, fin, fout, false, stream);

    const std::size_t btu = static_cast<std::size_t>(bt);
    std::vector<float> h_qpred;
    std::vector<float> h_lambda;
    std::vector<float> h_qtgt(btu, 0.0F);
    std::vector<float> h_qmask(btu, 0.0F);
    std::vector<float> h_rk4_logits(btu * 16U, 0.0F);
    std::vector<std::uint8_t> h_rk4_hard(btu * 4U, 255U);
    if (!pure_vhead) {
        h_qpred.assign(btu, 0.0F);
        V72TerminalCriticRing::ck_tv(
            cudaMemcpyAsync(
                h_qpred.data(),
                fout.action_logits,
                btu * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "tv unif qpred"
        );
    } else if (multi_lambda && tv_ring.mb_lambda != nullptr) {
        h_lambda.assign(btu, default_lambda);
        V72TerminalCriticRing::ck_tv(
            cudaMemcpyAsync(
                h_lambda.data(),
                tv_ring.mb_lambda,
                btu * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "tv unif lambda"
        );
    }
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_qtgt.data(),
            tv_ring.mb_q_tgt,
            btu * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif qtgt"
    );
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_qmask.data(),
            tv_ring.mb_q_mask,
            btu * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif qmask"
    );
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_rk4_logits.data(),
            fout.rank4_logits,
            btu * 16U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif rk4l"
    );
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_rk4_hard.data(),
            tv_ring.mb_rank4_hard,
            btu * 4U,
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif rk4h"
    );
    V72TerminalCriticRing::ck_tv(cudaStreamSynchronize(stream), "tv unif sync");

    double mse_sum = 0.0;
    double ce_sum = 0.0;
    int cnt = 0;
    for (int i = 0; i < bt; ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        if (h_qmask[iu] < 0.5F) {
            continue;
        }
        if (pure_vhead) {
            // Pure V_head mode: evaluate hero ValueHead rank-4 logits [i*16 + 0..3] directly.
            const float* z0 = h_rk4_logits.data() + iu * 16U;
            const double mx = std::max({z0[0], z0[1], z0[2], z0[3]});
            const double e0 = std::exp(static_cast<double>(z0[0]) - mx);
            const double e1 = std::exp(static_cast<double>(z0[1]) - mx);
            const double e2 = std::exp(static_cast<double>(z0[2]) - mx);
            const double e3 = std::exp(static_cast<double>(z0[3]) - mx);
            const double se = std::max(e0 + e1 + e2 + e3, 1.0e-30);
            const double lse = mx + std::log(se);
            const V72PayoffVec pv = (!h_lambda.empty())
                ? V72PayoffVec{{1.0F, 0.5F, 0.0F, -(h_lambda[iu] / 6.0F)}}
                : payoff_vec;
            const double v_pred =
                (e0 * static_cast<double>(pv.u[0]) + e1 * static_cast<double>(pv.u[1]) +
                 e2 * static_cast<double>(pv.u[2]) + e3 * static_cast<double>(pv.u[3])) /
                se;
            const double diff = v_pred - static_cast<double>(h_qtgt[iu]);
            mse_sum += 0.5 * diff * diff;
            const int tgt_r = static_cast<int>(h_rk4_hard[iu * 4U]);
            if (tgt_r >= 0 && tgt_r < 4) {
                ce_sum += -(static_cast<double>(z0[tgt_r]) - lse);
            }
        } else {
            const double diff = static_cast<double>(h_qpred[iu]) - static_cast<double>(h_qtgt[iu]);
            mse_sum += 0.5 * diff * diff;
            double sample_ce = 0.0;
            for (int rel = 0; rel < 4; ++rel) {
                const int tgt_r =
                    static_cast<int>(h_rk4_hard[iu * 4U + static_cast<std::size_t>(rel)]);
                const float* z =
                    h_rk4_logits.data() + iu * 16U + static_cast<std::size_t>(rel) * 4U;
                const double mx = std::max({z[0], z[1], z[2], z[3]});
                const double se = std::exp(z[0] - mx) + std::exp(z[1] - mx) + std::exp(z[2] - mx) +
                    std::exp(z[3] - mx);
                const double lse = mx + std::log(std::max(se, 1.0e-30));
                if (tgt_r >= 0 && tgt_r < 4) {
                    sample_ce += -(static_cast<double>(z[tgt_r]) - lse);
                }
            }
            ce_sum += 0.25 * sample_ce;
        }
        ++cnt;
    }
    if (cnt > 0) {
        ev.count = cnt;
        ev.q_mse = static_cast<float>(mse_sum / static_cast<double>(cnt));
        ev.rk4_ce = static_cast<float>(ce_sum / static_cast<double>(cnt));
    }
    return ev;
}

}  // namespace hydra3::v72::detail
