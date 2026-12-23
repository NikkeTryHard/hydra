// On-GPU Delayed Terminal-Verified Critic Ring (`G1-TV`) for Zero-Bootstrap PrivQCritic Training.
// Lock-free flat global pending pool (zero per-lane cap truncation bias) + horizon-independent
// stratified Bernoulli capture + physically split `train_ring` ((g&7)!=0) and `calib_ring`
// ((g&7)==0) for 0.00% held-out leakage and direct O(1) gather.
// Shared cleanly by both `v72_rl_trainer.cu` and `v72_ddp.cu`.
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/search_primitives.hpp"

namespace hydra3::v72 {

// Wire v7 (v7.3-Mini) sidecar extensions for G1-TV capture/commit/gather kernels (STACK: 0).
struct RlTvV73CaptureExt {
    const std::uint16_t* tok_ext_b = nullptr;  // optional [B, 39, 16]
    const std::uint16_t* cand_feat_c = nullptr;  // optional [cap_cands, 16]
    std::uint16_t* pend_tok_ext = nullptr;  // optional [pend_cap, 39, 16]
    std::uint16_t* pend_cand_feat16 = nullptr;  // optional [pend_cap, 16]
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
};

struct RlTvV73CommitExt {
    const std::uint16_t* pend_tok_ext = nullptr;  // optional [pend_cap, 39, 16]
    const std::uint16_t* pend_cand_feat16 = nullptr;  // optional [pend_cap, 16]
    std::uint16_t* ring_tok_ext = nullptr;  // optional [ring_cap, 39, 16]
    std::uint16_t* ring_cand_feat16 = nullptr;  // optional [ring_cap, 16]
    std::uint16_t* calib_tok_ext = nullptr;  // optional [calib_cap, 39, 16]
    std::uint16_t* calib_cand_feat16 = nullptr;  // optional [calib_cap, 16]
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
};

struct RlTvV73GatherExt {
    const std::uint16_t* ring_tok_ext = nullptr;  // optional [cap, 39, 16]
    const std::uint16_t* ring_cand_feat16 = nullptr;  // optional [cap, 16]
    std::uint16_t* out_tok_ext = nullptr;  // optional [B_tv, 39, 16]
    std::uint16_t* out_cand_feat16 = nullptr;  // optional [B_tv, 16]
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
};

void launch_v72_tv_capture_step_v73(
    const RlTvCaptureArgs& a,
    const RlTvV73CaptureExt& ext,
    cudaStream_t stream
);
void launch_v72_tv_commit_completed_v73(
    const RlTvCommitArgs& a,
    const RlTvV73CommitExt& ext,
    cudaStream_t stream
);
void launch_v72_tv_gather_minibatch_v73(
    const RlTvGatherArgs& a,
    const RlTvV73GatherExt& ext,
    cudaStream_t stream
);

}  // namespace hydra3::v72

namespace hydra3::v72::detail {

struct V72TerminalCriticRing {
    using U32 = std::uint32_t;
    using Sz = std::size_t;

    int B = 0;
    int T = 0;
    int S = 0;  // >0 enables G1-TV
    int train_pend_cap = 0;  // training pending pool capacity (>= max(32*B, 8192))
    int calib_pend_cap = 0;  // held-out pending pool capacity (>= max(8*(B/8), 2048))
    int pend_cap = 0;  // total flat pending pool capacity (train_pend_cap + calib_pend_cap)
    int cap = 0;  // train_ring capacity
    int calib_cap = 0;  // calib_ring capacity
    int batch_tv = 0;
    bool has_eg = false;
    bool has_dist_q = false;
    int wire_version = 6;
    int max_events = kV72MaxEvents;

    // Captured per-step rollout meta [T, B] for post-Sweep-1 capture (has full Q_priv!)
    mahcu::LaneRolloutMeta* meta_pre_tb = nullptr;  // [T * B]

    // Lock-free flat global pending pool [pend_cap, ...] + per-lane linked list
    std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39 * 144]
    std::uint16_t* pend_tok_ext = nullptr;  // [pend_cap, 39 * 16] (if wire_version >= 7)
    U32* pend_events = nullptr;  // [pend_cap, max_events] (if has_eg)
    std::int32_t* pend_event_lens = nullptr;  // [pend_cap] (if has_eg)
    std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    std::uint16_t* pend_cand_feat16 = nullptr;  // [pend_cap, 16] (if wire_version >= 7)
    std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    float* pend_lambda = nullptr;  // [pend_cap] R-01 per-decision uma_lambda
    int* pend_head = nullptr;  // [B] linked-list head (-1 = empty)
    int* pend_next = nullptr;  // [pend_cap] linked-list next (-1 = tail)
    int* train_free_stack = nullptr;  // [train_pend_cap] lock-free training slot stack
    int* d_train_free_top = nullptr;  // [1] training stack top in [0..train_pend_cap]
    int* calib_free_stack = nullptr;  // [calib_pend_cap] lock-free held-out slot stack
    int* d_calib_free_top = nullptr;  // [1] held-out stack top in [0..calib_pend_cap]
    U32* d_pend_overflow = nullptr;  // [1] overflow alert counter

    // Split verified training ring [cap, ...] (strictly training lanes (g&7)!=0)
    std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39 * 144]
    std::uint16_t* ring_tok_ext = nullptr;  // [cap, 39 * 16] (if wire_version >= 7)
    U32* ring_events = nullptr;  // [cap, max_events] (if has_eg)
    std::int32_t* ring_event_lens = nullptr;  // [cap] (if has_eg)
    std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    std::uint16_t* ring_cand_feat16 = nullptr;  // [cap, 16] (if wire_version >= 7)
    std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4]
    float* ring_hero_u = nullptr;  // [cap]
    float* ring_lambda = nullptr;  // [cap]
    U32* d_write_cursor = nullptr;  // [1] train_ring atomic cursor
    U32* d_gen_verified = nullptr;  // [1] per-gen train+calib verified count

    // Split verified held-out calibration ring [calib_cap, ...] (strictly (g&7)==0; 0% leakage!)
    std::uint16_t* calib_tok_priv = nullptr;  // [calib_cap, 39 * 144]
    std::uint16_t* calib_tok_ext = nullptr;  // [calib_cap, 39 * 16] (if wire_version >= 7)
    U32* calib_events = nullptr;  // [calib_cap, max_events] (if has_eg)
    std::int32_t* calib_event_lens = nullptr;  // [calib_cap] (if has_eg)
    std::int8_t* calib_desc16 = nullptr;  // [calib_cap, 16]
    std::uint16_t* calib_cand_feat16 = nullptr;  // [calib_cap, 16] (if wire_version >= 7)
    std::uint8_t* calib_rank4_rel = nullptr;  // [calib_cap, 4]
    float* calib_hero_u = nullptr;  // [calib_cap]
    float* calib_lambda = nullptr;  // [calib_cap]
    U32* d_calib_cursor = nullptr;  // [1] calib_ring atomic cursor

    // Contiguous gathered lc=1 minibatch scratch [batch_tv, ...]
    std::uint16_t* mb_tok_priv = nullptr;  // [batch_tv, 39 * 144]
    std::uint16_t* mb_tok_ext = nullptr;  // [batch_tv, 39 * 16] (if wire_version >= 7)
    U32* mb_events = nullptr;  // [batch_tv, max_events] (if has_eg)
    std::int32_t* mb_event_lens = nullptr;  // [batch_tv] (if has_eg)
    std::int8_t* mb_desc16 = nullptr;  // [batch_tv, 16]
    std::uint16_t* mb_cand_feat16 = nullptr;  // [batch_tv, 16] (if wire_version >= 7)
    U32* mb_offsets = nullptr;  // [batch_tv]
    std::uint8_t* mb_lc = nullptr;  // [batch_tv]
    std::uint8_t* mb_rank4_hard = nullptr;  // [batch_tv, 4]
    float* mb_q_tgt = nullptr;  // [batch_tv]
    float* mb_q_mask = nullptr;  // [batch_tv]
    float* mb_q_rk4_soft = nullptr;  // [batch_tv, 4] (if has_dist_q)
    float* mb_lambda = nullptr;  // [batch_tv]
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
        cudaStream_t stream,
        int wire_ver = 6,
        int max_ev = 0
    ) {
        release();
        if (games <= 0 || horizon <= 0 || slots_per_game <= 0 || ring_cap <= 0) {
            return;
        }
        B = games;
        T = horizon;
        S = slots_per_game;
        train_pend_cap = std::max(32 * games, 8192);
        calib_pend_cap = std::max(8 * (games / 8), 2048);
        pend_cap = train_pend_cap + calib_pend_cap;
        cap = ring_cap;
        calib_cap = (ring_cap >= 2048) ? std::max(ring_cap / 4, 2048) : std::max(ring_cap / 2, 256);
        batch_tv = std::min(games, 1024);
        has_eg = enable_eg;
        has_dist_q = enable_dist_q;
        wire_version = (wire_ver >= 7) ? wire_ver : 6;
        max_events = (max_ev > 0) ? max_ev : ((wire_version >= 7) ? kV73MaxEvents : kV72MaxEvents);

        const Sz tb = static_cast<Sz>(T) * static_cast<Sz>(B);
        const Sz tpc = static_cast<Sz>(train_pend_cap);
        const Sz cpc = static_cast<Sz>(calib_pend_cap);
        const Sz pc = static_cast<Sz>(pend_cap);
        const Sz cu = static_cast<Sz>(cap);
        const Sz ccu = static_cast<Sz>(calib_cap);
        const Sz bt = static_cast<Sz>(batch_tv);
        const Sz ev_s = static_cast<Sz>(max_events);
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
        auto mal = [](auto*& p, Sz n, const char* tag) {
            ck_tv(cudaMalloc(&p, n * sizeof(*p)), tag);
        };

        mal(meta_pre_tb, tb, "tv meta_pre_tb");

        mal(pend_tok_priv, pc * static_cast<Sz>(kV72PrivWireFloats), "tv pend_tok");
        if (wire_version >= 7) {
            mal(pend_tok_ext, pc * kExtFloats, "tv pend_tok_ext");
            mal(pend_cand_feat16, pc * kCfCols, "tv pend_cf");
        }
        if (has_eg) {
            mal(pend_events, pc * ev_s, "tv pend_ev");
            mal(pend_event_lens, pc, "tv pend_evl");
        }
        mal(pend_desc16, pc * 16U, "tv pend_desc");
        mal(pend_seat, pc, "tv pend_seat");
        mal(pend_lambda, pc, "tv pend_lam");
        mal(pend_head, static_cast<Sz>(B), "tv pend_head");
        mal(pend_next, pc, "tv pend_next");
        mal(train_free_stack, tpc, "tv train_free_stack");
        mal(d_train_free_top, 1U, "tv train_free_top");
        mal(calib_free_stack, cpc, "tv calib_free_stack");
        mal(d_calib_free_top, 1U, "tv calib_free_top");
        mal(d_pend_overflow, 1U, "tv pend_ovf");

        mal(ring_tok_priv, cu * static_cast<Sz>(kV72PrivWireFloats), "tv ring_tok");
        if (wire_version >= 7) {
            mal(ring_tok_ext, cu * kExtFloats, "tv ring_tok_ext");
            mal(ring_cand_feat16, cu * kCfCols, "tv ring_cf");
        }
        if (has_eg) {
            mal(ring_events, cu * ev_s, "tv ring_ev");
            mal(ring_event_lens, cu, "tv ring_evl");
        }
        mal(ring_desc16, cu * 16U, "tv ring_desc");
        mal(ring_rank4_rel, cu * 4U, "tv ring_rk4");
        mal(ring_hero_u, cu, "tv ring_u");
        mal(ring_lambda, cu, "tv ring_lam");
        mal(d_write_cursor, 1U, "tv cursor");
        mal(d_gen_verified, 1U, "tv gver");

        mal(calib_tok_priv, ccu * static_cast<Sz>(kV72PrivWireFloats), "tv calib_tok");
        if (wire_version >= 7) {
            mal(calib_tok_ext, ccu * kExtFloats, "tv calib_tok_ext");
            mal(calib_cand_feat16, ccu * kCfCols, "tv calib_cf");
        }
        if (has_eg) {
            mal(calib_events, ccu * ev_s, "tv calib_ev");
            mal(calib_event_lens, ccu, "tv calib_evl");
        }
        mal(calib_desc16, ccu * 16U, "tv calib_desc");
        mal(calib_rank4_rel, ccu * 4U, "tv calib_rk4");
        mal(calib_hero_u, ccu, "tv calib_u");
        mal(calib_lambda, ccu, "tv calib_lam");
        mal(d_calib_cursor, 1U, "tv ccursor");

        mal(mb_tok_priv, bt * static_cast<Sz>(kV72PrivWireFloats), "tv mb_tok");
        if (wire_version >= 7) {
            mal(mb_tok_ext, bt * kExtFloats, "tv mb_tok_ext");
            mal(mb_cand_feat16, bt * kCfCols, "tv mb_cf");
        }
        if (has_eg) {
            mal(mb_events, bt * ev_s, "tv mb_ev");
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
        mal(mb_lambda, bt, "tv mb_lam");
        mal(mb_loss7, 7U, "tv mb_loss7");

        std::vector<int> init_head(static_cast<Sz>(B), -1);
        std::vector<int> init_next(pc, -1);
        std::vector<int> init_train_stack(tpc, 0);
        std::iota(init_train_stack.begin(), init_train_stack.end(), 0);
        std::vector<int> init_calib_stack(cpc, 0);
        std::iota(init_calib_stack.begin(), init_calib_stack.end(), train_pend_cap);
        ck_tv(
            cudaMemcpyAsync(
                pend_head,
                init_head.data(),
                init_head.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init head"
        );
        ck_tv(
            cudaMemcpyAsync(
                pend_next,
                init_next.data(),
                init_next.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init next"
        );
        ck_tv(
            cudaMemcpyAsync(
                train_free_stack,
                init_train_stack.data(),
                init_train_stack.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init train stack"
        );
        ck_tv(
            cudaMemcpyAsync(
                d_train_free_top,
                &train_pend_cap,
                sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init train top"
        );
        ck_tv(
            cudaMemcpyAsync(
                calib_free_stack,
                init_calib_stack.data(),
                init_calib_stack.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init calib stack"
        );
        ck_tv(
            cudaMemcpyAsync(
                d_calib_free_top,
                &calib_pend_cap,
                sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init calib top"
        );
        ck_tv(cudaMemsetAsync(d_pend_overflow, 0, sizeof(U32), stream), "tv zero ovf");
        ck_tv(cudaMemsetAsync(d_write_cursor, 0, sizeof(U32), stream), "tv zero cursor");
        ck_tv(cudaMemsetAsync(d_gen_verified, 0, sizeof(U32), stream), "tv zero gver");
        ck_tv(cudaMemsetAsync(d_calib_cursor, 0, sizeof(U32), stream), "tv zero ccursor");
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
        fr(pend_tok_ext);
        fr(pend_events);
        fr(pend_event_lens);
        fr(pend_desc16);
        fr(pend_cand_feat16);
        fr(pend_seat);
        fr(pend_lambda);
        fr(pend_head);
        fr(pend_next);
        fr(train_free_stack);
        fr(d_train_free_top);
        fr(calib_free_stack);
        fr(d_calib_free_top);
        fr(d_pend_overflow);
        fr(ring_tok_priv);
        fr(ring_tok_ext);
        fr(ring_events);
        fr(ring_event_lens);
        fr(ring_desc16);
        fr(ring_cand_feat16);
        fr(ring_rank4_rel);
        fr(ring_hero_u);
        fr(ring_lambda);
        fr(d_write_cursor);
        fr(d_gen_verified);
        fr(calib_tok_priv);
        fr(calib_tok_ext);
        fr(calib_events);
        fr(calib_event_lens);
        fr(calib_desc16);
        fr(calib_cand_feat16);
        fr(calib_rank4_rel);
        fr(calib_hero_u);
        fr(calib_lambda);
        fr(d_calib_cursor);
        fr(mb_tok_priv);
        fr(mb_tok_ext);
        fr(mb_events);
        fr(mb_event_lens);
        fr(mb_desc16);
        fr(mb_cand_feat16);
        fr(mb_offsets);
        fr(mb_lc);
        fr(mb_rank4_hard);
        fr(mb_q_tgt);
        fr(mb_q_mask);
        fr(mb_q_rk4_soft);
        fr(mb_lambda);
        fr(mb_loss7);
        B = 0;
        S = 0;
        train_pend_cap = 0;
        calib_pend_cap = 0;
        pend_cap = 0;
        cap = 0;
        calib_cap = 0;
        batch_tv = 0;
        wire_version = 6;
        max_events = kV72MaxEvents;
    }

    ~V72TerminalCriticRing() {
        release();
    }

    V72TerminalCriticRing() = default;
    V72TerminalCriticRing(const V72TerminalCriticRing&) = delete;
    V72TerminalCriticRing& operator=(const V72TerminalCriticRing&) = delete;

    bool enabled() const noexcept {
        return S > 0 && cap > 0 && pend_cap > 0;
    }

    bool is_v73() const noexcept {
        return wire_version >= 7;
    }

    RlTvV73CaptureExt capture_v73_ext(
        const std::uint16_t* tok_ext_b,
        const std::uint16_t* cand_feat_c
    ) const noexcept {
        return {tok_ext_b, cand_feat_c, pend_tok_ext, pend_cand_feat16, max_events};
    }

    RlTvV73CommitExt commit_v73_ext() const noexcept {
        return {
            pend_tok_ext,
            pend_cand_feat16,
            ring_tok_ext,
            ring_cand_feat16,
            calib_tok_ext,
            calib_cand_feat16,
            max_events
        };
    }

    RlTvV73GatherExt gather_v73_ext(bool from_calib = false) const noexcept {
        return {
            from_calib ? calib_tok_ext : ring_tok_ext,
            from_calib ? calib_cand_feat16 : ring_cand_feat16,
            mb_tok_ext,
            mb_cand_feat16,
            max_events
        };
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
    float default_lambda = 8.5F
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

    V72ForwardInput fin{};
    fin.batch = bt;
    fin.total_cands = bt;
    fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(tv_ring.mb_tok_priv);
    fin.tok_ext_bf16 = (tv_ring.mb_tok_ext != nullptr)
        ? reinterpret_cast<const __nv_bfloat16*>(tv_ring.mb_tok_ext)
        : nullptr;
    fin.cand_feat_bf16 = (tv_ring.mb_cand_feat16 != nullptr)
        ? reinterpret_cast<const __nv_bfloat16*>(tv_ring.mb_cand_feat16)
        : nullptr;
    fin.desc_i8 = tv_ring.mb_desc16;
    fin.offsets = tv_ring.mb_offsets;
    fin.legal_count = tv_ring.mb_lc;
    fin.events_u32 = tv_ring.has_eg ? tv_ring.mb_events : nullptr;
    fin.event_lens = tv_ring.has_eg ? tv_ring.mb_event_lens : nullptr;
    fin.event_seq_len = tv_ring.has_eg ? tv_ring.max_events : 0;
    fin.event_stride = tv_ring.has_eg ? tv_ring.max_events : 0;
    fin.skip_value_head = false;
    fin.skip_belief_heads = true;
    fin.q_payoff = payoff_vec;
    if constexpr (requires { fin.q_lane_lambda_opt; }) {
        fin.q_lane_lambda_opt = multi_lambda ? tv_ring.mb_lambda : nullptr;
    }
    if constexpr (requires { fin.q_utility_mode; }) {
        fin.q_utility_mode = utility_mode;
    }
    V72ForwardOutput fout{};
    v72_model_forward(privq_ema, ws_privq, fin, fout, false, stream);

    const std::size_t btu = static_cast<std::size_t>(bt);
    std::vector<float> h_qpred(btu, 0.0F);
    std::vector<float> h_qtgt(btu, 0.0F);
    std::vector<float> h_qmask(btu, 0.0F);
    std::vector<float> h_rk4_logits(btu * 16U, 0.0F);
    std::vector<std::uint8_t> h_rk4_hard(btu * 4U, 255U);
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

}  // namespace hydra3::v72::detail
