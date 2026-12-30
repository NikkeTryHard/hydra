#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "v72_terminal_critic_ring.cuh"
#include "v72_terminal_critic_types.cuh"

namespace hydra3::v72::detail {

inline void V72TerminalCriticRing::ck_tv(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline void V72TerminalCriticRing::release() noexcept {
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
    fr(batch_stage_t_seat);
    fr(batch_commit_jobs);
    fr(batch_save_jobs);
    fr(d_batch_job_counts);
    B = 0;
    T = 0;
    S = 0;
    train_pend_cap = 0;
    calib_pend_cap = 0;
    pend_cap = 0;
    cap = 0;
    calib_cap = 0;
    batch_tv = 0;
    max_commit_jobs = 0;
    max_save_jobs = 0;
    wire_version = 6;
    max_events = kV72MaxEvents;
}

inline V72TerminalCriticRing::~V72TerminalCriticRing() {
    release();
}

inline bool V72TerminalCriticRing::enabled() const noexcept {
    return S > 0 && cap > 0 && pend_cap > 0;
}

inline bool V72TerminalCriticRing::is_v73() const noexcept {
    return wire_version >= 7;
}

inline RlTvV73CaptureExt V72TerminalCriticRing::capture_v73_ext(
    const std::uint16_t* tok_ext_b,
    const std::uint16_t* cand_feat_c
) const noexcept {
    return {tok_ext_b, cand_feat_c, pend_tok_ext, pend_cand_feat16, max_events};
}

inline RlTvV73CommitExt V72TerminalCriticRing::commit_v73_ext() const noexcept {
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

inline RlTvV73GatherExt V72TerminalCriticRing::gather_v73_ext(bool from_calib) const noexcept {
    return {
        from_calib ? calib_tok_ext : ring_tok_ext,
        from_calib ? calib_cand_feat16 : ring_cand_feat16,
        mb_tok_ext,
        mb_cand_feat16,
        max_events
    };
}

inline void V72TerminalCriticRing::allocate(
    int games,
    int horizon,
    int slots_per_game,
    int ring_cap,
    bool enable_eg,
    bool enable_dist_q,
    cudaStream_t stream,
    int wire_ver,
    int max_ev,
    int tv_batch_override
) {
    release();
    if (games <= 0 || horizon <= 0 || slots_per_game <= 0 || ring_cap <= 0) {
        return;
    }
    B = games;
    T = horizon;
    S = slots_per_game;
    const int calib_lanes = std::max(1, games / 8);
    train_pend_cap = std::max(slots_per_game * games, std::max(32 * games, 8192));
    calib_pend_cap =
        std::max(std::max(1, slots_per_game / 2) * calib_lanes, std::max(8 * calib_lanes, 2048));
    pend_cap = train_pend_cap + calib_pend_cap;
    cap = ring_cap;
    calib_cap = (ring_cap >= 2048) ? std::max(ring_cap / 4, 2048) : std::max(ring_cap / 2, 256);
    batch_tv =
        (tv_batch_override > 0) ? std::min(tv_batch_override, ring_cap) : std::min(games, 1024);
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

    max_save_jobs = static_cast<int>(tb);
    max_commit_jobs = pend_cap + max_save_jobs;
    mal(batch_stage_t_seat, tb, "tv batch_stage");
    mal(batch_commit_jobs, static_cast<Sz>(max_commit_jobs), "tv batch_cjobs");
    mal(batch_save_jobs, static_cast<Sz>(max_save_jobs), "tv batch_sjobs");
    mal(d_batch_job_counts, 4U, "tv batch_jcnt");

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
    ck_tv(cudaMemsetAsync(d_batch_job_counts, 0, 4U * sizeof(U32), stream), "tv zero jcnt");
    ck_tv(cudaStreamSynchronize(stream), "tv init sync");
}

}  // namespace hydra3::v72::detail
