// On-GPU Delayed Terminal-Verified Critic Ring (`G1-TV`) for Zero-Bootstrap PrivQCritic Training.
// Captures per-lane pending snapshots (slot 0 strictly uniform calibration + slots 1..S-1
// priority-weighted critical & actor-critic disagreement decisions) during normal 64-step self-play
// rollouts, then stamps exact ground-truth 4-seat final placements whenever a hanchan finishes
// (zero extra simulation rollouts). Shared cleanly by both `v72_rl_trainer.cu` and `v72_ddp.cu`.
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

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

}  // namespace
}  // namespace hydra3::v72::detail
