"""Pure-CPU unit tests for Breakthrough #1: Frozen-Trunk 3-Arm Belief Probe (34-Logit NWM)."""

from __future__ import annotations

try:
    from test_belief_probe_v8_nwm_scoring_and_calibration import (
        test_frozen_trunk_probe_convergence_metadata_and_seed_guards,
        test_multipolicy_stream_action_id_mapping_and_burn_in,
        test_nwm_bayes_optimum_pop_a_vs_pop_b_and_bce_failure,
        test_nwm_proper_scoring_decomposition_exact_grad_and_high_bits,
        test_stratified_calibration_helper_exactness_and_summary,
        test_wave20_open_meld_col33_and_atomic_report_write,
    )
    from test_belief_probe_v8_tier_head import (
        test_tier_head_anchored_softmax_exact_grad_and_param_budget,
        test_tier_head_beats_factored_baseline_on_report2_wait_value_correlation,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests.test_belief_probe_v8_nwm_scoring_and_calibration import (
        test_frozen_trunk_probe_convergence_metadata_and_seed_guards,
        test_multipolicy_stream_action_id_mapping_and_burn_in,
        test_nwm_bayes_optimum_pop_a_vs_pop_b_and_bce_failure,
        test_nwm_proper_scoring_decomposition_exact_grad_and_high_bits,
        test_stratified_calibration_helper_exactness_and_summary,
        test_wave20_open_meld_col33_and_atomic_report_write,
    )
    from hydra3_v8.tests.test_belief_probe_v8_tier_head import (
        test_tier_head_anchored_softmax_exact_grad_and_param_budget,
        test_tier_head_beats_factored_baseline_on_report2_wait_value_correlation,
    )


_EXPORTED_TESTS = (
    test_nwm_bayes_optimum_pop_a_vs_pop_b_and_bce_failure,
    test_nwm_proper_scoring_decomposition_exact_grad_and_high_bits,
    test_frozen_trunk_probe_convergence_metadata_and_seed_guards,
    test_stratified_calibration_helper_exactness_and_summary,
    test_multipolicy_stream_action_id_mapping_and_burn_in,
    test_wave20_open_meld_col33_and_atomic_report_write,
    test_tier_head_anchored_softmax_exact_grad_and_param_budget,
    test_tier_head_beats_factored_baseline_on_report2_wait_value_correlation,
)


def main() -> int:
    for fn in _EXPORTED_TESTS:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
