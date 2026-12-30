#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>

#include "v72_terminal_critic_ring.cuh"
#include "v72_terminal_critic_types.cuh"

namespace hydra3::v72::detail {

inline void V72TerminalCriticRing::capture_and_commit_rollout_batched(
    const V72TvRolloutInput& in,
    cudaStream_t stream
) {
    if (!enabled()) {
        return;
    }
    const int eff_horizon = (in.horizon > 0) ? in.horizon : T;
    if (eff_horizon <= 0) {
        return;
    }
    if (eff_horizon > T) {
        throw std::invalid_argument(
            "V72TerminalCriticRing::capture_and_commit_rollout_batched: horizon exceeds T"
        );
    }
    if (in.reset_gen_verified && d_gen_verified != nullptr) {
        ck_tv(cudaMemsetAsync(d_gen_verified, 0, sizeof(U32), stream), "tv batch zero gver");
    }

    RlTvBatchedConfig bcfg{};
    bcfg.games = B;
    bcfg.horizon = eff_horizon;
    bcfg.cap_cands = in.cap_cands;
    bcfg.pend_cap = pend_cap;
    bcfg.calib_pend_cap = calib_pend_cap;
    bcfg.ring_cap = cap;
    bcfg.calib_cap = calib_cap;
    bcfg.max_events = max_events;
    bcfg.max_commit_jobs = max_commit_jobs;
    bcfg.max_save_jobs = max_save_jobs;
    bcfg.c_tv = in.c_tv;
    bcfg.p_calib = in.p_calib;
    bcfg.default_lambda = in.uma_lambda;
    bcfg.uma_lambda = in.uma_lambda;
    bcfg.utility_mode = in.utility_mode;
    bcfg.rng_seed = in.rng_seed;
    bcfg.rng_step_base = in.rng_step_base;
    bcfg.rng_stream_id = in.rng_stream_id;
    bcfg.uniform_train = in.uniform_train;
    bcfg.has_multi_lambda = in.has_multi_lambda;

    RlTvBatchedViews bv{};
    bv.tok_priv_tb = in.tok_priv_tb;
    bv.tok_ext_tb = is_v73() ? in.tok_ext_tb : nullptr;
    bv.events_tb = has_eg ? in.events_tb : nullptr;
    bv.event_lens_tb = has_eg ? in.event_lens_tb : nullptr;
    bv.desc_compact_tc = in.desc_compact_tc;
    bv.cand_feat_tc = is_v73() ? in.cand_feat_tc : nullptr;
    bv.offsets_tb = in.offsets_tb;
    bv.lc_tb = in.lc_tb;
    bv.chosen_idx_tb = in.chosen_idx_tb;
    bv.cat_win_tb = in.cat_win_tb;
    bv.meta_pre_tb = (in.meta_pre_tb_opt != nullptr) ? in.meta_pre_tb_opt : meta_pre_tb;
    bv.valid_step_tb = in.valid_step_tb;
    bv.hero_mask_tb = in.hero_mask_tb;
    bv.term_done_tb = in.term_done_tb;
    bv.term_rank4_abs_tb = in.term_rank4_abs_tb;
    bv.lane_lambda_b = in.lane_lambda_b;

    bv.pend_tok_priv = pend_tok_priv;
    bv.pend_tok_ext = pend_tok_ext;
    bv.pend_events = pend_events;
    bv.pend_event_lens = pend_event_lens;
    bv.pend_desc16 = pend_desc16;
    bv.pend_cand_feat16 = pend_cand_feat16;
    bv.pend_seat = pend_seat;
    bv.pend_lambda = pend_lambda;
    bv.pend_head = pend_head;
    bv.pend_next = pend_next;
    bv.free_stack = train_free_stack;
    bv.d_free_top = d_train_free_top;
    bv.calib_free_stack = calib_free_stack;
    bv.d_calib_free_top = d_calib_free_top;
    bv.d_pend_overflow = d_pend_overflow;

    bv.ring_tok_priv = ring_tok_priv;
    bv.ring_tok_ext = ring_tok_ext;
    bv.ring_events = ring_events;
    bv.ring_event_lens = ring_event_lens;
    bv.ring_desc16 = ring_desc16;
    bv.ring_cand_feat16 = ring_cand_feat16;
    bv.ring_rank4_rel = ring_rank4_rel;
    bv.ring_hero_u = ring_hero_u;
    bv.ring_lambda = ring_lambda;
    bv.ring_write_cursor = d_write_cursor;

    bv.calib_tok_priv = calib_tok_priv;
    bv.calib_tok_ext = calib_tok_ext;
    bv.calib_events = calib_events;
    bv.calib_event_lens = calib_event_lens;
    bv.calib_desc16 = calib_desc16;
    bv.calib_cand_feat16 = calib_cand_feat16;
    bv.calib_rank4_rel = calib_rank4_rel;
    bv.calib_hero_u = calib_hero_u;
    bv.calib_lambda = calib_lambda;
    bv.calib_write_cursor = d_calib_cursor;
    bv.gen_verified_cnt = d_gen_verified;

    bv.stage_t_seat = batch_stage_t_seat;
    bv.commit_jobs = batch_commit_jobs;
    bv.save_jobs = batch_save_jobs;
    bv.d_job_counts = d_batch_job_counts;

    launch_v72_tv_capture_and_commit_batched(bcfg, bv, stream);
}

inline V72ForwardInput V72TerminalCriticRing::make_tv_forward_input(
    int batch_size,
    bool pure_vhead,
    const V72PayoffVec& payoff_vec,
    bool multi_lambda,
    V72UtilityMode utility_mode
) const noexcept {
    const bool need_scorer = !pure_vhead;
    V72ForwardInput fin{};
    fin.batch = batch_size;
    fin.total_cands = need_scorer ? batch_size : 0;
    fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(mb_tok_priv);
    fin.tok_ext_bf16 =
        (mb_tok_ext != nullptr) ? reinterpret_cast<const __nv_bfloat16*>(mb_tok_ext) : nullptr;
    fin.cand_feat_bf16 = (need_scorer && mb_cand_feat16 != nullptr)
        ? reinterpret_cast<const __nv_bfloat16*>(mb_cand_feat16)
        : nullptr;
    fin.desc_i8 = need_scorer ? mb_desc16 : nullptr;
    fin.offsets = need_scorer ? mb_offsets : nullptr;
    fin.legal_count = need_scorer ? mb_lc : nullptr;
    fin.events_u32 = has_eg ? mb_events : nullptr;
    fin.event_lens = has_eg ? mb_event_lens : nullptr;
    fin.event_seq_len = has_eg ? max_events : 0;
    fin.event_stride = has_eg ? max_events : 0;
    fin.skip_value_head = false;
    fin.skip_belief_heads = true;
    fin.skip_q_pub_head = true;
    fin.q_payoff = payoff_vec;
    if constexpr (requires { fin.q_lane_lambda_opt; }) {
        fin.q_lane_lambda_opt = multi_lambda ? mb_lambda : nullptr;
    }
    if constexpr (requires { fin.q_utility_mode; }) {
        fin.q_utility_mode = utility_mode;
    }
    return fin;
}

// Runs 1 terminal-verified critic gather + forward + backward pass, skipping EditScorer
// completely whenever q_rk4_weight <= 0 && q_mse_weight <= 0 (pure V_head mode).

inline void V72TerminalCriticRing::train_minibatch_step(
    V72ModelParams& privq,
    V72ModelWorkspace& ws_privq,
    const V72TvTrainStepConfig& tcfg,
    cudaStream_t stream
) const {
    if (!enabled() || tcfg.filled_verified <= 0 || batch_tv <= 0) {
        return;
    }
    const bool pure_vhead = (tcfg.q_rk4_weight <= 0.0F && tcfg.q_mse_weight <= 0.0F);
    RlTvGatherArgs ga{};
    ga.ring_tok_priv = ring_tok_priv;
    ga.ring_events = ring_events;
    ga.ring_event_lens = ring_event_lens;
    ga.ring_desc16 = ring_desc16;
    ga.ring_rank4_rel = ring_rank4_rel;
    ga.ring_hero_u = ring_hero_u;
    ga.ring_lambda = ring_lambda;
    ga.out_tok_priv = mb_tok_priv;
    ga.out_events = mb_events;
    ga.out_event_lens = mb_event_lens;
    ga.out_desc16 = mb_desc16;
    ga.out_offsets = mb_offsets;
    ga.out_lc = mb_lc;
    ga.out_rank4_hard = mb_rank4_hard;
    ga.out_q_tgt = mb_q_tgt;
    ga.out_q_mask = mb_q_mask;
    ga.out_q_rk4_soft = mb_q_rk4_soft;
    ga.out_q_rk4_opp_soft = (!pure_vhead && tcfg.qboost4_active) ? tcfg.q_rk4_opp_mb_opt : nullptr;
    ga.out_lambda = mb_lambda;
    ga.batch_tv = batch_tv;
    ga.filled_verified = tcfg.filled_verified;
    ga.ring_cap = cap;
    ga.default_lambda = tcfg.uma_lambda;
    ga.rng_seed = tcfg.rng_seed;
    ga.rng_step = tcfg.rng_step;
    ga.rng_stream_id = tcfg.rng_stream_id;
    launch_v72_tv_gather_minibatch_v73(ga, gather_v73_ext(false), stream);

    const V72ForwardInput fin_tv = make_tv_forward_input(
        batch_tv,
        pure_vhead,
        tcfg.payoff_vec,
        tcfg.multi_lambda,
        tcfg.utility_mode
    );
    V72ForwardOutput fout_tv{};
    v72_model_forward(privq, ws_privq, fin_tv, fout_tv, true, stream);

    V72LossTargets qtgt_tv{};
    if (!pure_vhead) {
        qtgt_tv.q_targets = mb_q_tgt;
        qtgt_tv.q_mask = mb_q_mask;
        qtgt_tv.q_weight = (tcfg.q_mse_weight <= 0.0F)
            ? 0.0F
            : ((tcfg.dist_q_rank4 ? tcfg.q_mse_weight : 1.0F) * tcfg.tv_scale);
        qtgt_tv.q_huber_delta = tcfg.q_huber_delta;
        qtgt_tv.q_rank4_soft_targets = tcfg.dist_q_rank4 ? mb_q_rk4_soft : nullptr;
        qtgt_tv.q_rank4_mask = tcfg.dist_q_rank4 ? mb_q_mask : nullptr;
        qtgt_tv.q_rank4_weight = tcfg.dist_q_rank4 ? (tcfg.q_rk4_weight * tcfg.tv_scale) : 0.0F;
        qtgt_tv.q_rank4_opp_soft_targets = tcfg.qboost4_active ? tcfg.q_rk4_opp_mb_opt : nullptr;
        qtgt_tv.q_rank4_opp_mask = tcfg.qboost4_active ? mb_q_mask : nullptr;
        qtgt_tv.fix_qmse_jacobian = tcfg.fix_qmse_jacobian;
    }
    qtgt_tv.rank4_targets = mb_rank4_hard;
    qtgt_tv.rank4_weight = tcfg.rank4_weight * tcfg.tv_scale;
    qtgt_tv.hlgauss_weight = 0.0F;
    if constexpr (requires { qtgt_tv.q_lane_lambda_opt; }) {
        qtgt_tv.q_lane_lambda_opt = tcfg.multi_lambda ? mb_lambda : nullptr;
        qtgt_tv.q_utility_mode = tcfg.utility_mode;
    }
    v72_model_backward_and_loss(privq, ws_privq, fin_tv, qtgt_tv, mb_loss7, stream);
}

}  // namespace hydra3::v72::detail
