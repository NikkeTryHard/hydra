from __future__ import annotations

try:
    from _matched_league_sampling_resume_exposure_and_selfplay import (
        test_legacy_checkpoint_resume_recomputes_cohort_palette_probs,
        test_live_exposure_telemetry_exact_mixes_and_zero_double_dilution,
        test_pure_4v0_selfplay_no_exposure_warning_and_backward_compat,
        test_solo_exposure_dilution_warning_threshold_and_once_guard,
        test_train_tpu_v72_new_stage_eval_ema_and_static_weights_wiring,
    )
    from _matched_league_sampling_waterfill_and_asymmetric_3opp import (
        test_asymmetric_3opp_bucket_caps_and_overflow_rate,
        test_asymmetric_3opp_sibling_bucket_spill_zero_spurious_stragglers,
        test_asymmetric_flat_part4_cpp_and_jax_3opp_rollout_compat,
        test_pure_tv_refill_guard_skips_critic_mb_fn_when_tv_inactive,
        test_waterfill_pps_palette_invariants_all_k_and_skewed_simplexes,
        test_weighted_table_sampling_exact_marginals_hom_and_mix,
    )
except ModuleNotFoundError:
    from tests._matched_league_sampling_resume_exposure_and_selfplay import (
        test_legacy_checkpoint_resume_recomputes_cohort_palette_probs,
        test_live_exposure_telemetry_exact_mixes_and_zero_double_dilution,
        test_pure_4v0_selfplay_no_exposure_warning_and_backward_compat,
        test_solo_exposure_dilution_warning_threshold_and_once_guard,
        test_train_tpu_v72_new_stage_eval_ema_and_static_weights_wiring,
    )
    from tests._matched_league_sampling_waterfill_and_asymmetric_3opp import (
        test_asymmetric_3opp_bucket_caps_and_overflow_rate,
        test_asymmetric_3opp_sibling_bucket_spill_zero_spurious_stragglers,
        test_asymmetric_flat_part4_cpp_and_jax_3opp_rollout_compat,
        test_pure_tv_refill_guard_skips_critic_mb_fn_when_tv_inactive,
        test_waterfill_pps_palette_invariants_all_k_and_skewed_simplexes,
        test_weighted_table_sampling_exact_marginals_hom_and_mix,
    )


__all__ = [
    "test_asymmetric_3opp_bucket_caps_and_overflow_rate",
    "test_asymmetric_3opp_sibling_bucket_spill_zero_spurious_stragglers",
    "test_asymmetric_flat_part4_cpp_and_jax_3opp_rollout_compat",
    "test_legacy_checkpoint_resume_recomputes_cohort_palette_probs",
    "test_live_exposure_telemetry_exact_mixes_and_zero_double_dilution",
    "test_pure_4v0_selfplay_no_exposure_warning_and_backward_compat",
    "test_pure_tv_refill_guard_skips_critic_mb_fn_when_tv_inactive",
    "test_solo_exposure_dilution_warning_threshold_and_once_guard",
    "test_train_tpu_v72_new_stage_eval_ema_and_static_weights_wiring",
    "test_waterfill_pps_palette_invariants_all_k_and_skewed_simplexes",
    "test_weighted_table_sampling_exact_marginals_hom_and_mix",
]
