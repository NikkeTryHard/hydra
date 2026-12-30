"""Pure-CPU unit tests for `hydra3_v8/blind_fork_eval.py`."""

from __future__ import annotations

try:
    from test_blind_fork_eval_config_and_dep_phys import (
        test_wave18_blind_fork_config_plumbing,
        test_wave20_blind_fork_validation_and_oracle_b2_danger_parity,
        test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows,
        test_wave27a_condition_worlds_on_truth_mask_all_three_modes,
        test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails,
    )
    from test_blind_fork_eval_crn_and_kfold import (
        test_wave30a_grouped_kfold_zero_quad_leakage,
        test_wave30a_immutable_root_crn_telescoping,
    )
    from test_blind_fork_eval_portfolio_and_shortlist import (
        test_symmetric_eval_portfolio_and_arm_order_independence,
        test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask,
        test_wave14_shortlist_proposal_capacity_stages_ot_bound,
        test_wave16_lean_conformance_resample_capacity_and_seb_guard,
    )
    from test_blind_fork_eval_sampling_and_weights import (
        test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se,
        test_nwm_decode_danger_bias_and_w_true_valid_denominator,
        test_shared_deal_quad_cluster_id_and_se_capture,
        test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion,
        test_valid_true_filtering_across_coverage_danger_and_high_value_ron,
    )
    from test_blind_fork_eval_stage0_decomposition import (
        test_wave27a_diagnose_gap_stage0_and_telescopic_end_to_end,
        test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample,
    )
    from test_blind_fork_eval_stats_and_calibration import (
        test_cli_argparse_seed_guard_and_vmem_helper,
        test_fit_infonce_safebayes_calibration_recovery_and_masking,
        test_match_clustered_delta_stats_exact,
        test_proposal_coverage_and_shortlist_danger_calibration,
        test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor,
    )
    from test_blind_fork_eval_telemetry_and_cube_compress import (
        test_wave30a_zero_ply_telemetry_integrity,
        test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests.test_blind_fork_eval_config_and_dep_phys import (
        test_wave18_blind_fork_config_plumbing,
        test_wave20_blind_fork_validation_and_oracle_b2_danger_parity,
        test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows,
        test_wave27a_condition_worlds_on_truth_mask_all_three_modes,
        test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails,
    )
    from hydra3_v8.tests.test_blind_fork_eval_crn_and_kfold import (
        test_wave30a_grouped_kfold_zero_quad_leakage,
        test_wave30a_immutable_root_crn_telescoping,
    )
    from hydra3_v8.tests.test_blind_fork_eval_portfolio_and_shortlist import (
        test_symmetric_eval_portfolio_and_arm_order_independence,
        test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask,
        test_wave14_shortlist_proposal_capacity_stages_ot_bound,
        test_wave16_lean_conformance_resample_capacity_and_seb_guard,
    )
    from hydra3_v8.tests.test_blind_fork_eval_sampling_and_weights import (
        test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se,
        test_nwm_decode_danger_bias_and_w_true_valid_denominator,
        test_shared_deal_quad_cluster_id_and_se_capture,
        test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion,
        test_valid_true_filtering_across_coverage_danger_and_high_value_ron,
    )
    from hydra3_v8.tests.test_blind_fork_eval_stage0_decomposition import (
        test_wave27a_diagnose_gap_stage0_and_telescopic_end_to_end,
        test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample,
    )
    from hydra3_v8.tests.test_blind_fork_eval_stats_and_calibration import (
        test_cli_argparse_seed_guard_and_vmem_helper,
        test_fit_infonce_safebayes_calibration_recovery_and_masking,
        test_match_clustered_delta_stats_exact,
        test_proposal_coverage_and_shortlist_danger_calibration,
        test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor,
    )
    from hydra3_v8.tests.test_blind_fork_eval_telemetry_and_cube_compress import (
        test_wave30a_zero_ply_telemetry_integrity,
        test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork,
    )


_EXPORTED_TESTS = (
    test_match_clustered_delta_stats_exact,
    test_proposal_coverage_and_shortlist_danger_calibration,
    test_fit_infonce_safebayes_calibration_recovery_and_masking,
    test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor,
    test_cli_argparse_seed_guard_and_vmem_helper,
    test_nwm_decode_danger_bias_and_w_true_valid_denominator,
    test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion,
    test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se,
    test_shared_deal_quad_cluster_id_and_se_capture,
    test_valid_true_filtering_across_coverage_danger_and_high_value_ron,
    test_symmetric_eval_portfolio_and_arm_order_independence,
    test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask,
    test_wave14_shortlist_proposal_capacity_stages_ot_bound,
    test_wave16_lean_conformance_resample_capacity_and_seb_guard,
    test_wave18_blind_fork_config_plumbing,
    test_wave20_blind_fork_validation_and_oracle_b2_danger_parity,
    test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows,
    test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails,
    test_wave27a_condition_worlds_on_truth_mask_all_three_modes,
    test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample,
    test_wave27a_diagnose_gap_stage0_and_telescopic_end_to_end,
    test_wave30a_immutable_root_crn_telescoping,
    test_wave30a_grouped_kfold_zero_quad_leakage,
    test_wave30a_zero_ply_telemetry_integrity,
    test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork,
)


def _run_all_if_direct() -> int:
    for fn in (
        test_match_clustered_delta_stats_exact,
        test_proposal_coverage_and_shortlist_danger_calibration,
        test_fit_infonce_safebayes_calibration_recovery_and_masking,
        test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor,
        test_nwm_decode_danger_bias_and_w_true_valid_denominator,
        test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion,
        test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se,
        test_shared_deal_quad_cluster_id_and_se_capture,
        test_valid_true_filtering_across_coverage_danger_and_high_value_ron,
        test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask,
        test_wave14_shortlist_proposal_capacity_stages_ot_bound,
        test_wave16_lean_conformance_resample_capacity_and_seb_guard,
        test_wave18_blind_fork_config_plumbing,
        test_wave20_blind_fork_validation_and_oracle_b2_danger_parity,
        test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows,
        test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails,
        test_wave27a_condition_worlds_on_truth_mask_all_three_modes,
        test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample,
        test_wave30a_immutable_root_crn_telescoping,
        test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork,
    ):
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all_if_direct())
