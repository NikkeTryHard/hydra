#include "v72_bc_detail.cuh"
#include "v72_bc_test_api.cuh"

namespace hydra3::v72 {

namespace bc_test {

void launch_ce_loss_bwd(const CeLossTestArgs& a, cudaStream_t stream) {
    V72BcCeArgs k{};
    k.logits = a.logits;
    k.desc_compact = a.desc_compact;
    k.offsets = a.offsets;
    k.lc = a.lc;
    k.chosen_idx = a.chosen_idx;
    k.forced = a.forced;
    k.actor_weight = a.actor_weight;
    k.d_logits_out = a.d_logits_out;
    k.stats_out7 = a.stats_out7;
    k.batch = a.batch;
    k.cand_cap = a.cand_cap;
    k.label_smoothing = a.label_smoothing;
    k.grad_scale = a.grad_scale;
    launch_ce_loss_bwd_impl(k, stream);
}

void launch_match_chosen(const MatchChosenTestArgs& a, cudaStream_t stream) {
    V72BcMatchArgs k{};
    k.desc_compact = a.desc_compact;
    k.offsets = a.offsets;
    k.lc = a.lc;
    k.chosen_action_id = a.chosen_action_id;
    k.term_ranks4_abs = a.term_ranks4_abs;
    k.actor_seat = a.actor_seat;
    k.critic_keep = a.critic_keep;
    k.chosen_idx_out = a.chosen_idx_out;
    k.rank4_rel_out = a.rank4_rel_out;
    k.hlgauss_mask_out = a.hlgauss_mask_out;
    k.mismatch_count = a.mismatch_count;
    k.batch = a.batch;
    launch_match_chosen_impl(k, stream);
}

void launch_scatter_q_targets(const ScatterQTestArgs& a, cudaStream_t stream) {
    V72BcQScatterArgs k{};
    k.offsets = a.offsets;
    k.lc = a.lc;
    k.chosen_idx = a.chosen_idx;
    k.critic_keep = a.critic_keep;
    k.rank4_rel = a.rank4_rel;
    k.kyoku_delta_pts = a.kyoku_delta_pts;
    k.q_rank4_soft_targets = a.q_rank4_soft_targets;
    k.q_rank4_mask = a.q_rank4_mask;
    k.q_targets = a.q_targets;
    k.q_mask = a.q_mask;
    k.q_rank4_opp_soft_targets = a.q_rank4_opp_soft_targets;
    k.q_rank4_opp_mask = a.q_rank4_opp_mask;
    k.cand_target_out = a.cand_target_out;
    k.cand_target_mask_out = a.cand_target_mask_out;
    k.payoff = a.payoff;
    k.batch = a.batch;
    launch_scatter_q_targets_impl(k, stream);
}

double last_ddp_max_abs_diff() noexcept {
    return g_last_ddp_max_abs_diff.load(std::memory_order_relaxed);
}

bool last_ddp_ranks_bit_identical() noexcept {
    return g_last_ddp_bit_identical.load(std::memory_order_relaxed);
}

}  // namespace bc_test

}  // namespace hydra3::v72
