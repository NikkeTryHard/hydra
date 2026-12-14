// On-GPU Delayed Terminal-Verified Critic Ring (`G1-TV`) for Zero-Bootstrap PrivQCritic Training.
// Captures per-lane pending snapshots (slot 0 strictly uniform calibration + slots 1..S-1
// priority-weighted critical & actor-critic disagreement decisions) during normal 64-step self-play
// rollouts, then stamps exact ground-truth 4-seat final placements whenever a hanchan finishes
// (zero extra simulation rollouts). Shared cleanly by both `v72_rl_trainer.cu` and `v72_ddp.cu`.
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/search_primitives.hpp"

namespace hydra3::v72::detail {
namespace {

struct V72TerminalCriticRing {
    using U32 = std::uint32_t;
    using Sz = std::size_t;

    int B = 0;
    int T = 0;
    int S = 0;
    int cap = 0;
    int batch_tv = 0;
    bool has_eg = false;
    bool has_dist_q = false;

    // Captured per-step rollout meta [T, B] for post-Sweep-1 capture (has full Q_priv!)
    mahcu::LaneRolloutMeta* meta_pre_tb = nullptr;  // [T * B]

    // Pending per-lane snapshots [B, S, ...]
    std::uint16_t* pend_tok_priv = nullptr;  // [B * S, 39 * 104]
    U32* pend_events = nullptr;  // [B * S, 72] (if has_eg)
    std::int32_t* pend_event_lens = nullptr;  // [B * S] (if has_eg)
    std::int8_t* pend_desc16 = nullptr;  // [B * S, 16]
    std::uint8_t* pend_seat = nullptr;  // [B * S]
    std::uint8_t* pend_unif_flag = nullptr;  // [B * S]
    std::uint8_t* pend_valid = nullptr;  // [B * S]
    float* pend_prio_key = nullptr;  // [B * S]
    U32* lane_unif_seen = nullptr;  // [B]

    // Verified terminal-stamped ring [cap, ...]
    std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39 * 104]
    U32* ring_events = nullptr;  // [cap, 72] (if has_eg)
    std::int32_t* ring_event_lens = nullptr;  // [cap] (if has_eg)
    std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4]
    float* ring_hero_u = nullptr;  // [cap]
    std::uint8_t* ring_unif_flag = nullptr;  // [cap]
    U32* d_write_cursor = nullptr;  // [1]
    U32* d_gen_verified = nullptr;  // [1]

    // Contiguous gathered lc=1 minibatch scratch [batch_tv, ...]
    std::uint16_t* mb_tok_priv = nullptr;  // [batch_tv, 39 * 104]
    U32* mb_events = nullptr;  // [batch_tv, 72] (if has_eg)
    std::int32_t* mb_event_lens = nullptr;  // [batch_tv] (if has_eg)
    std::int8_t* mb_desc16 = nullptr;  // [batch_tv, 16]
    U32* mb_offsets = nullptr;  // [batch_tv]
    std::uint8_t* mb_lc = nullptr;  // [batch_tv]
    std::uint8_t* mb_rank4_hard = nullptr;  // [batch_tv, 4]
    float* mb_q_tgt = nullptr;  // [batch_tv]
    float* mb_q_mask = nullptr;  // [batch_tv]
    float* mb_q_rk4_soft = nullptr;  // [batch_tv, 4] (if has_dist_q)
    std::uint8_t* mb_unif_flag = nullptr;  // [batch_tv]
    float* mb_loss7 = nullptr;  // [7]

    static void ck_tv(cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    void allocate(
        int games,
        int horizon,
        int slots_per_game,
        int ring_cap,
        bool enable_eg,
        bool enable_dist_q,
        cudaStream_t stream
    ) {
        release();
        if (games <= 0 || horizon <= 0 || slots_per_game <= 0 || ring_cap <= 0) {
            return;
        }
        B = games;
        T = horizon;
        S = slots_per_game;
        cap = ring_cap;
        batch_tv = std::min(games, 1024);
        has_eg = enable_eg;
        has_dist_q = enable_dist_q;

        const Sz tb = static_cast<Sz>(T) * static_cast<Sz>(B);
        const Sz bs = static_cast<Sz>(B) * static_cast<Sz>(S);
        const Sz cu = static_cast<Sz>(cap);
        const Sz bt = static_cast<Sz>(batch_tv);
        auto mal = [](auto*& p, Sz n, const char* tag) {
            ck_tv(cudaMalloc(&p, n * sizeof(*p)), tag);
        };

        mal(meta_pre_tb, tb, "tv meta_pre_tb");

        mal(pend_tok_priv, bs * 39U * 104U, "tv pend_tok");
        if (has_eg) {
            mal(pend_events, bs * 72U, "tv pend_ev");
            mal(pend_event_lens, bs, "tv pend_evl");
        }
        mal(pend_desc16, bs * 16U, "tv pend_desc");
        mal(pend_seat, bs, "tv pend_seat");
        mal(pend_unif_flag, bs, "tv pend_unif");
        mal(pend_valid, bs, "tv pend_valid");
        mal(pend_prio_key, bs, "tv pend_key");
        mal(lane_unif_seen, static_cast<Sz>(B), "tv lane_seen");

        mal(ring_tok_priv, cu * 39U * 104U, "tv ring_tok");
        if (has_eg) {
            mal(ring_events, cu * 72U, "tv ring_ev");
            mal(ring_event_lens, cu, "tv ring_evl");
        }
        mal(ring_desc16, cu * 16U, "tv ring_desc");
        mal(ring_rank4_rel, cu * 4U, "tv ring_rk4");
        mal(ring_hero_u, cu, "tv ring_u");
        mal(ring_unif_flag, cu, "tv ring_unif");
        mal(d_write_cursor, 1U, "tv cursor");
        mal(d_gen_verified, 1U, "tv gver");

        mal(mb_tok_priv, bt * 39U * 104U, "tv mb_tok");
        if (has_eg) {
            mal(mb_events, bt * 72U, "tv mb_ev");
            mal(mb_event_lens, bt, "tv mb_evl");
        }
        mal(mb_desc16, bt * 16U, "tv mb_desc");
        mal(mb_offsets, bt, "tv mb_off");
        mal(mb_lc, bt, "tv mb_lc");
        mal(mb_rank4_hard, bt * 4U, "tv mb_rk4");
        mal(mb_q_tgt, bt, "tv mb_qtgt");
        mal(mb_q_mask, bt, "tv mb_qmask");
        if (has_dist_q) {
            mal(mb_q_rk4_soft, bt * 4U, "tv mb_qrk4");
        }
        mal(mb_unif_flag, bt, "tv mb_unif");
        mal(mb_loss7, 7U, "tv mb_loss7");

        ck_tv(cudaMemsetAsync(pend_valid, 0, bs, stream), "tv zero pend_valid");
        ck_tv(
            cudaMemsetAsync(lane_unif_seen, 0, static_cast<Sz>(B) * sizeof(U32), stream),
            "tv zero seen"
        );
        ck_tv(cudaMemsetAsync(d_write_cursor, 0, sizeof(U32), stream), "tv zero cursor");
        ck_tv(cudaMemsetAsync(d_gen_verified, 0, sizeof(U32), stream), "tv zero gver");
        std::vector<float> init_keys(bs, 1.0e30F);
        ck_tv(
            cudaMemcpyAsync(
                pend_prio_key,
                init_keys.data(),
                bs * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init keys"
        );
        ck_tv(cudaStreamSynchronize(stream), "tv init sync");
    }

    void release() noexcept {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(meta_pre_tb);
        fr(pend_tok_priv);
        fr(pend_events);
        fr(pend_event_lens);
        fr(pend_desc16);
        fr(pend_seat);
        fr(pend_unif_flag);
        fr(pend_valid);
        fr(pend_prio_key);
        fr(lane_unif_seen);
        fr(ring_tok_priv);
        fr(ring_events);
        fr(ring_event_lens);
        fr(ring_desc16);
        fr(ring_rank4_rel);
        fr(ring_hero_u);
        fr(ring_unif_flag);
        fr(d_write_cursor);
        fr(d_gen_verified);
        fr(mb_tok_priv);
        fr(mb_events);
        fr(mb_event_lens);
        fr(mb_desc16);
        fr(mb_offsets);
        fr(mb_lc);
        fr(mb_rank4_hard);
        fr(mb_q_tgt);
        fr(mb_q_mask);
        fr(mb_q_rk4_soft);
        fr(mb_unif_flag);
        fr(mb_loss7);
        B = 0;
        S = 0;
        cap = 0;
        batch_tv = 0;
    }

    ~V72TerminalCriticRing() {
        release();
    }

    V72TerminalCriticRing() = default;
    V72TerminalCriticRing(const V72TerminalCriticRing&) = delete;
    V72TerminalCriticRing& operator=(const V72TerminalCriticRing&) = delete;

    bool enabled() const noexcept {
        return S > 0 && cap > 0;
    }
};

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

// Strictly read-only EMA PrivQCritic evaluation on uniform (slot-0) terminal-verified samples,
// separating unbiased population terminal calibration from priority-weighted G1-TV training loss.
inline V72TvUniformEval v72_eval_tv_uniform_ema(
    const V72TerminalCriticRing& tv_ring,
    const V72ModelParams& privq_ema,
    V72ModelWorkspace& ws_privq,
    const V72PayoffVec& payoff_vec,
    int filled,
    std::uint64_t rng_seed,
    std::uint64_t rng_step,
    std::uint32_t rng_stream_id,
    cudaStream_t stream
) {
    V72TvUniformEval ev{};
    if (!tv_ring.enabled() || filled <= 0 || tv_ring.batch_tv <= 0) {
        return ev;
    }
    const int bt = tv_ring.batch_tv;
    launch_v72_tv_gather_minibatch(
        {tv_ring.ring_tok_priv,
         tv_ring.ring_events,
         tv_ring.ring_event_lens,
         tv_ring.ring_desc16,
         tv_ring.ring_rank4_rel,
         tv_ring.ring_hero_u,
         tv_ring.mb_tok_priv,
         tv_ring.mb_events,
         tv_ring.mb_event_lens,
         tv_ring.mb_desc16,
         tv_ring.mb_offsets,
         tv_ring.mb_lc,
         tv_ring.mb_rank4_hard,
         tv_ring.mb_q_tgt,
         tv_ring.mb_q_mask,
         tv_ring.mb_q_rk4_soft,
         tv_ring.ring_unif_flag,
         tv_ring.mb_unif_flag,
         true,
         bt,
         filled,
         tv_ring.cap,
         rng_seed,
         rng_step,
         rng_stream_id},
        stream
    );
    V72ForwardInput fin{};
    fin.batch = bt;
    fin.total_cands = bt;
    fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(tv_ring.mb_tok_priv);
    fin.desc_i8 = tv_ring.mb_desc16;
    fin.offsets = tv_ring.mb_offsets;
    fin.legal_count = tv_ring.mb_lc;
    fin.events_u32 = tv_ring.has_eg ? tv_ring.mb_events : nullptr;
    fin.event_lens = tv_ring.has_eg ? tv_ring.mb_event_lens : nullptr;
    fin.event_seq_len = tv_ring.has_eg ? kV72MaxEvents : 0;
    fin.event_stride = tv_ring.has_eg ? kV72MaxEvents : 0;
    fin.skip_value_head = false;
    fin.skip_belief_heads = true;
    fin.q_payoff = payoff_vec;
    V72ForwardOutput fout{};
    v72_model_forward(privq_ema, ws_privq, fin, fout, false, stream);

    const std::size_t btu = static_cast<std::size_t>(bt);
    std::vector<float> h_qpred(btu, 0.0F);
    std::vector<float> h_qtgt(btu, 0.0F);
    std::vector<float> h_rk4_logits(btu * 16U, 0.0F);
    std::vector<std::uint8_t> h_rk4_hard(btu * 4U, 0U);
    std::vector<std::uint8_t> h_unif(btu, 0U);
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
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(h_unif.data(), tv_ring.mb_unif_flag, btu, cudaMemcpyDeviceToHost, stream),
        "tv unif flg"
    );
    V72TerminalCriticRing::ck_tv(cudaStreamSynchronize(stream), "tv unif sync");

    double mse_sum = 0.0;
    double ce_sum = 0.0;
    int cnt = 0;
    for (int i = 0; i < bt; ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        if (h_unif[iu] == 0U) {
            continue;
        }
        const double diff = static_cast<double>(h_qpred[iu]) - static_cast<double>(h_qtgt[iu]);
        mse_sum += 0.5 * diff * diff;
        double sample_ce = 0.0;
        for (int rel = 0; rel < 4; ++rel) {
            const int tgt_r = static_cast<int>(h_rk4_hard[iu * 4U + static_cast<std::size_t>(rel)]);
            const float* z = h_rk4_logits.data() + iu * 16U + static_cast<std::size_t>(rel) * 4U;
            const double mx = std::max({z[0], z[1], z[2], z[3]});
            const double se = std::exp(z[0] - mx) + std::exp(z[1] - mx) + std::exp(z[2] - mx) +
                std::exp(z[3] - mx);
            const double lse = mx + std::log(std::max(se, 1.0e-30));
            if (tgt_r >= 0 && tgt_r < 4) {
                sample_ce += -(static_cast<double>(z[tgt_r]) - lse);
            }
        }
        ce_sum += 0.25 * sample_ce;
        ++cnt;
    }
    if (cnt > 0) {
        ev.count = cnt;
        ev.q_mse = static_cast<float>(mse_sum / static_cast<double>(cnt));
        ev.rk4_ce = static_cast<float>(ce_sum / static_cast<double>(cnt));
    }
    return ev;
}

}  // namespace
}  // namespace hydra3::v72::detail
