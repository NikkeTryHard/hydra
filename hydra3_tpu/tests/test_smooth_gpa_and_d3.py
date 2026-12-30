"""Fast CPU unit tests for Wave-4 Smooth GPA (MRG-2), D3 Oorasu Replay, D2 ema_beta ramp, and MRG-0 EDM2 pruning."""

from __future__ import annotations

try:
    from _smooth_gpa_d3_algebra_guards_and_ema_schedule import (
        test_d3_archive_heldout_exclusion_scores_in_pts_fresh_seeds_and_u4_prof,
        test_d3_crn_group_4_guard,
        test_draw_cv37_region_b_lr_mult_and_l2_init_exempt,
        test_dynamic_ema_beta_ramp_schedule,
        test_mrg0_edm2_step_snapshot_ring_pruning,
        test_recover_gpa_primal_x_reprojects_simbav2_nap_cap_and_s3,
        test_smooth_gpa_eq12_exact_displacement_algebra,
        test_smooth_gpa_has_nf_freezes_both_y_and_z,
        test_smooth_gpa_hyperball_guard,
        test_smooth_gpa_nap_gamma_decay_on_both_y_and_z,
        test_smooth_gpa_zero_overhead_when_off,
    )
    from _smooth_gpa_d3_cross_module_abi_and_cli import (
        test_train_tpu_cli_wave4_flags,
        test_vr3_draw_cv37_and_otb_cross_module_abi,
    )
except ModuleNotFoundError:
    from tests._smooth_gpa_d3_algebra_guards_and_ema_schedule import (
        test_d3_archive_heldout_exclusion_scores_in_pts_fresh_seeds_and_u4_prof,
        test_d3_crn_group_4_guard,
        test_draw_cv37_region_b_lr_mult_and_l2_init_exempt,
        test_dynamic_ema_beta_ramp_schedule,
        test_mrg0_edm2_step_snapshot_ring_pruning,
        test_recover_gpa_primal_x_reprojects_simbav2_nap_cap_and_s3,
        test_smooth_gpa_eq12_exact_displacement_algebra,
        test_smooth_gpa_has_nf_freezes_both_y_and_z,
        test_smooth_gpa_hyperball_guard,
        test_smooth_gpa_nap_gamma_decay_on_both_y_and_z,
        test_smooth_gpa_zero_overhead_when_off,
    )
    from tests._smooth_gpa_d3_cross_module_abi_and_cli import (
        test_train_tpu_cli_wave4_flags,
        test_vr3_draw_cv37_and_otb_cross_module_abi,
    )


if __name__ == "__main__":
    tests = [
        test_smooth_gpa_zero_overhead_when_off,
        test_smooth_gpa_hyperball_guard,
        test_smooth_gpa_eq12_exact_displacement_algebra,
        test_smooth_gpa_has_nf_freezes_both_y_and_z,
        test_smooth_gpa_nap_gamma_decay_on_both_y_and_z,
        test_recover_gpa_primal_x_reprojects_simbav2_nap_cap_and_s3,
        test_draw_cv37_region_b_lr_mult_and_l2_init_exempt,
        test_dynamic_ema_beta_ramp_schedule,
        test_d3_crn_group_4_guard,
        test_d3_archive_heldout_exclusion_scores_in_pts_fresh_seeds_and_u4_prof,
        test_mrg0_edm2_step_snapshot_ring_pruning,
        test_vr3_draw_cv37_and_otb_cross_module_abi,
        test_train_tpu_cli_wave4_flags,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} PASSED", flush=True)
