"""Fast pure-CPU pytest suite for Phase 4C Design-C TPU Search & K=1 Online OPD.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_search_opd_tpu.py
"""

from __future__ import annotations

try:
    from _search_opd_tpu_disagree_zmin_sparta_guard import (
        test_w5a_s1_disagree_z_min_and_p2_guard_exemptions_and_cli,
        test_w6c_sparta_ev_guard_vs_welch_antifilter,
    )
    from _search_opd_tpu_dynamic_shortlist_and_stage0_cap import (
        test_w5a_dynamic_shortlist_and_grouped_rollout,
        test_w5a_stage0_high_conf_cap_and_cert_bottom_unconditional,
    )
    from _search_opd_tpu_host_stage2_post_np import test_w6c_host_stage2_post_np_parity
    from _search_opd_tpu_masks_ess_and_opd_skew_kl import (
        test_completed_q_positive_support_and_cert_bottom_mask,
        test_ess_bayes_weights_valid_mask_and_ess_floor,
        test_hard_turn_mask_public_invariance_and_triggers,
        test_opd_skew_kl_loss_grad_finite_diff_padded_and_revival,
        test_theorem_g4_jensen_gap_nonneg_and_strict_on_disagreement,
    )
    from _search_opd_tpu_oorasu_gate_and_pass1c_infonce import (
        test_bucket_b_oorasu_contest_gate_ht_bypass_and_pass1c_infonce,
    )
    from _search_opd_tpu_pathb_v73_vpub_shards_guards import (
        test_pathb_v73_vpub_infonce_opd_shards_and_guards,
    )
    from _search_opd_tpu_pathb_vpub_vgrp_infonce_shards import (
        test_s1_pathb_p1_1_p1_2_p0_3_vpub_vgrp_infonce_and_opd_shards,
    )
    from _search_opd_tpu_r3b_logaddexp_replay_and_defaults import (
        test_r3b_replay_logger_11_search_fields_and_dir_split,
        test_r3b_speed_defaults_and_e1_e3_safe_skip,
        test_r3b_twin_logaddexp_mass_conservation_and_prior_pinning,
    )
    from _search_opd_tpu_rank2_rank3_infonce_hybrid_guards import (
        test_rank2_infonce_unique_pps_ht_unbiased_and_ess_floor,
        test_rank3_hybrid_sparta_z_min_and_risky_di_guard_parity,
    )
    from _search_opd_tpu_shift_invariant_q_and_skip_stage1 import (
        test_s1_shift_invariant_completed_q_and_skip_stage1,
    )
    from _search_opd_tpu_sol_fix_async_vpub_and_device_put import (
        test_sol_fix4_async_vpub_cleanup_overlap_and_parity,
        test_sol_fix5_zeros_ban_dev_single_device_put_parity,
    )
    from _search_opd_tpu_sol_fix_infonce_pad_and_wave_packing import (
        test_sol_fix1_infonce_bucket_pad_and_zero_eager_pad,
        test_sol_fix2_ragged_stage2_wave_packing_and_paused_lanes,
    )
    from _search_opd_tpu_stage1_broadcast_actor_hook_and_s0c import (
        test_actor_minibatch_loss_opd_hook_parity_and_1ply_trainer,
        test_s0c_eq_logits_fail_fast_and_stage1_ban,
        test_stage1_privq_broadcast_exact_parity_and_eval_cli,
    )
    from _search_opd_tpu_tactical_compaction_and_s1_guard import (
        test_s1_opd_p0_1_guard_reject_reverts_sigma_star_and_w_surp,
        test_w6c_tactical_only_and_h6_active_compaction_parity,
    )
    from _search_opd_tpu_twin_mass_epistemic_floor_and_cert import (
        test_s0c_epistemic_floor_and_4way_safety_guard,
        test_s0c_k1_gt_k2_mfmc_cv_variance_reduction_and_latched_blend,
        test_s0c_twin_mass_merge_shortlist_dedup_and_sashikomi,
        test_s0c_ura_certified_certbottom_and_lw3_keiten_routing,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_disagree_zmin_sparta_guard import (
        test_w5a_s1_disagree_z_min_and_p2_guard_exemptions_and_cli,
        test_w6c_sparta_ev_guard_vs_welch_antifilter,
    )
    from tests._search_opd_tpu_dynamic_shortlist_and_stage0_cap import (
        test_w5a_dynamic_shortlist_and_grouped_rollout,
        test_w5a_stage0_high_conf_cap_and_cert_bottom_unconditional,
    )
    from tests._search_opd_tpu_host_stage2_post_np import test_w6c_host_stage2_post_np_parity
    from tests._search_opd_tpu_masks_ess_and_opd_skew_kl import (
        test_completed_q_positive_support_and_cert_bottom_mask,
        test_ess_bayes_weights_valid_mask_and_ess_floor,
        test_hard_turn_mask_public_invariance_and_triggers,
        test_opd_skew_kl_loss_grad_finite_diff_padded_and_revival,
        test_theorem_g4_jensen_gap_nonneg_and_strict_on_disagreement,
    )
    from tests._search_opd_tpu_oorasu_gate_and_pass1c_infonce import (
        test_bucket_b_oorasu_contest_gate_ht_bypass_and_pass1c_infonce,
    )
    from tests._search_opd_tpu_pathb_v73_vpub_shards_guards import (
        test_pathb_v73_vpub_infonce_opd_shards_and_guards,
    )
    from tests._search_opd_tpu_pathb_vpub_vgrp_infonce_shards import (
        test_s1_pathb_p1_1_p1_2_p0_3_vpub_vgrp_infonce_and_opd_shards,
    )
    from tests._search_opd_tpu_r3b_logaddexp_replay_and_defaults import (
        test_r3b_replay_logger_11_search_fields_and_dir_split,
        test_r3b_speed_defaults_and_e1_e3_safe_skip,
        test_r3b_twin_logaddexp_mass_conservation_and_prior_pinning,
    )
    from tests._search_opd_tpu_rank2_rank3_infonce_hybrid_guards import (
        test_rank2_infonce_unique_pps_ht_unbiased_and_ess_floor,
        test_rank3_hybrid_sparta_z_min_and_risky_di_guard_parity,
    )
    from tests._search_opd_tpu_shift_invariant_q_and_skip_stage1 import (
        test_s1_shift_invariant_completed_q_and_skip_stage1,
    )
    from tests._search_opd_tpu_sol_fix_async_vpub_and_device_put import (
        test_sol_fix4_async_vpub_cleanup_overlap_and_parity,
        test_sol_fix5_zeros_ban_dev_single_device_put_parity,
    )
    from tests._search_opd_tpu_sol_fix_infonce_pad_and_wave_packing import (
        test_sol_fix1_infonce_bucket_pad_and_zero_eager_pad,
        test_sol_fix2_ragged_stage2_wave_packing_and_paused_lanes,
    )
    from tests._search_opd_tpu_stage1_broadcast_actor_hook_and_s0c import (
        test_actor_minibatch_loss_opd_hook_parity_and_1ply_trainer,
        test_s0c_eq_logits_fail_fast_and_stage1_ban,
        test_stage1_privq_broadcast_exact_parity_and_eval_cli,
    )
    from tests._search_opd_tpu_tactical_compaction_and_s1_guard import (
        test_s1_opd_p0_1_guard_reject_reverts_sigma_star_and_w_surp,
        test_w6c_tactical_only_and_h6_active_compaction_parity,
    )
    from tests._search_opd_tpu_twin_mass_epistemic_floor_and_cert import (
        test_s0c_epistemic_floor_and_4way_safety_guard,
        test_s0c_k1_gt_k2_mfmc_cv_variance_reduction_and_latched_blend,
        test_s0c_twin_mass_merge_shortlist_dedup_and_sashikomi,
        test_s0c_ura_certified_certbottom_and_lw3_keiten_routing,
    )


def main() -> int:
    tests = [
        test_hard_turn_mask_public_invariance_and_triggers,
        test_ess_bayes_weights_valid_mask_and_ess_floor,
        test_theorem_g4_jensen_gap_nonneg_and_strict_on_disagreement,
        test_completed_q_positive_support_and_cert_bottom_mask,
        test_opd_skew_kl_loss_grad_finite_diff_padded_and_revival,
        test_stage1_privq_broadcast_exact_parity_and_eval_cli,
        test_s0c_eq_logits_fail_fast_and_stage1_ban,
        test_s0c_twin_mass_merge_shortlist_dedup_and_sashikomi,
        test_s0c_epistemic_floor_and_4way_safety_guard,
        test_s0c_k1_gt_k2_mfmc_cv_variance_reduction_and_latched_blend,
        test_s0c_ura_certified_certbottom_and_lw3_keiten_routing,
        test_r3b_twin_logaddexp_mass_conservation_and_prior_pinning,
        test_r3b_replay_logger_11_search_fields_and_dir_split,
        test_r3b_speed_defaults_and_e1_e3_safe_skip,
        test_w5a_dynamic_shortlist_and_grouped_rollout,
        test_w5a_stage0_high_conf_cap_and_cert_bottom_unconditional,
        test_w5a_s1_disagree_z_min_and_p2_guard_exemptions_and_cli,
        test_w6c_sparta_ev_guard_vs_welch_antifilter,
        test_w6c_host_stage2_post_np_parity,
        test_w6c_tactical_only_and_h6_active_compaction_parity,
        test_s1_opd_p0_1_guard_reject_reverts_sigma_star_and_w_surp,
        test_s1_shift_invariant_completed_q_and_skip_stage1,
        test_s1_pathb_p1_1_p1_2_p0_3_vpub_vgrp_infonce_and_opd_shards,
        test_sol_fix1_infonce_bucket_pad_and_zero_eager_pad,
        test_sol_fix2_ragged_stage2_wave_packing_and_paused_lanes,
        test_sol_fix4_async_vpub_cleanup_overlap_and_parity,
        test_sol_fix5_zeros_ban_dev_single_device_put_parity,
        test_pathb_v73_vpub_infonce_opd_shards_and_guards,
        test_rank2_infonce_unique_pps_ht_unbiased_and_ess_floor,
        test_rank3_hybrid_sparta_z_min_and_risky_di_guard_parity,
        test_bucket_b_oorasu_contest_gate_ht_bypass_and_pass1c_infonce,
        test_actor_minibatch_loss_opd_hook_parity_and_1ply_trainer,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
