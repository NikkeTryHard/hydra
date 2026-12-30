"""Unit tests for Hydra3 v8 Clean Minimal God-Equation Search Engine.

Zero external test-runner dependency: runs directly via
`python3 -u hydra3_v8/tests/test_search_v8_tpu.py` and stays 100% pytest-compatible.
"""

from __future__ import annotations

try:
    from search_v8.test_anti_gridlock_mp_pikl_ggse import (
        test_wave136d_3v1_anti_gridlock_mp_pikl_margin_gate_ggse,
    )
    from search_v8.test_asympcs_adaptive_k import (
        test_asympcs_paired_crn_adaptive_k_early_stop_and_safety,
    )
    from search_v8.test_cpp_coalesce_async_aliasing import (
        test_wave148e_cpp_coalesce_async_aliasing_and_live_jax_parity,
    )
    from search_v8.test_cpp_root_gate_batch import (
        test_wave148h_cpp_root_gate_batch_wiring_and_parity,
    )
    from search_v8.test_cpp_search_select_batch import (
        test_wave148g_cpp_search_select_batch_wiring_and_parity,
    )
    from search_v8.test_defensive_mis_and_rank_cube_wiring import (
        test_wave66b_report6_defensive_mis_and_rank_cube_wiring,
    )
    from search_v8.test_dep_phys_residual_apply import (
        test_wave27a_apply_dep_phys_residual_noop_clamp_ess_guard_and_runtime_wiring,
    )
    from search_v8.test_desc_u32_and_sinkhorn import (
        test_wave9_direct_desc_u32_parity_qb4_and_zero_i8_stablehlo,
        test_wave14_b1_sinkhorn_gauge_invariance_and_edge_cases,
    )
    from search_v8.test_discard_collapse_and_sqmc_resampling import (
        test_danger_sorted_sqmc_unbiasedness_variance_reduction_and_threat_keys,
        test_infonce_warmup_uses_bfloat16_not_float32,
        test_p2_1_crn_se_eliminated_prior_and_fallback_denominator,
        test_same_tile_discard_twin_collapse_and_false_hard_turn_suppression,
    )
    from search_v8.test_engine_cube_compress_seq_halving import (
        test_wave32b_engine_cube_compress_seq_halving_end_to_end,
    )
    from search_v8.test_engine_portfolio_and_buckets import (
        test_engine_portfolio_crn_and_open_leaf_vgrp_fallback,
        test_midpoint_buckets_and_model_grouped_balanced_waves,
    )
    from search_v8.test_fused_group_step_cpp_coalesce import (
        test_wave148e_fused_group_step_cpp_coalesce_and_dead_work_parity,
    )
    from search_v8.test_fused_p3_jit_const_args import (
        test_wave141b_fused_p3_single_jit_and_const_args_parity,
    )
    from search_v8.test_fused_step_pack_parity import (
        test_three_slot_fused_step_pack_parity_and_compaction,
    )
    from search_v8.test_god_equation_and_seq_halving import (
        test_cli_cleanliness_zero_legacy_flags_and_portfolio_crn_invariance,
        test_god_equation_arithmetic_kl_anchor_crn_and_strategy_fusion,
        test_seq_halving_exact_crn_pairing_and_survival,
        test_vgrp_fail_fast_missing_and_corrupt,
    )
    from search_v8.test_hard_gate_threat_only import test_wave120a_hard_gate_threat_only_and_b2_thr
    from search_v8.test_infonce_buckets_and_dep_phys_extract import (
        test_wave24_rank4_infonce_buckets_vectorized_threat_resample_and_concurrent_physics,
        test_wave24_rank5_ext_eval_pool_thread_cap,
        test_wave27a_extract_dep_phys_6d_exact_bits_bounds_and_edges,
    )
    from search_v8.test_infonce_static_indexed_gather import (
        test_wave46a_infonce_static_indexed_gather_bit_exact_and_zero_eager_recompiles,
    )
    from search_v8.test_joint_dfa_lpl_wiring import test_wave61b_stage7_joint_dfa_lpl_wiring
    from search_v8.test_lean_conformance_and_kokushi import (
        test_wave16_lean_conformance_sinkhorn_mis_safebayes_threat_and_bonferroni,
        test_wave18_b2_danger_fallback_and_zero_risk_injection,
        test_wave18_extract_zero_risk_and_kokushi_guard,
    )
    from search_v8.test_merged_cohort_parity import (
        test_wave31a_merged_cohort_search_bit_exact_parity,
    )
    from search_v8.test_merged_mis_and_hard_root_accum import (
        test_wave143c_merged_mis_1call_and_hard_root_accum_parity,
    )
    from search_v8.test_mp_pikl_deterministic_mode import (
        test_wave143c_mp_pikl_deterministic_mode_vs_sampled,
    )
    from search_v8.test_multislot_tail_coalescing import (
        test_wave120a_win1b_multislot_tail_coalescing_bit_exact_parity,
    )
    from search_v8.test_oorasu_kl_guard_and_cube_compress import (
        test_wave31a_oorasu_4th_must_push_kl_guard,
        test_wave32b_cube_compress_sample_hard_worlds_moments_and_noop,
    )
    from search_v8.test_packed_tok_pub_rollout import (
        test_wave145e_packed_tok_pub_rollout_and_p3_fused_0ulp_parity,
    )
    from search_v8.test_per_root_s1_s2_overlap import (
        test_wave143c_per_root_s1_s2_overlap_0ulp_parity,
    )
    from search_v8.test_precollect_and_agari_certified_gate import (
        test_agari_certified_root_gate_and_summary_json,
        test_fix2a_precollect_threaded_no_double_collect_and_parity,
    )
    from search_v8.test_s4w_segregation_and_tail_buckets import (
        test_wave24_rank2_s4w_segregation_and_cross_stage_overlap_parity,
        test_wave24_rank3_tail_buckets_alignment_and_async_h2d_policy,
    )
    from search_v8.test_s4w_wave_schedule_parity import (
        test_wave46a_s4w_first_6slot_wave_schedule_bit_exact_parity,
    )
    from search_v8.test_safe_shortlist_and_ataraxos_kl_floor import (
        test_wave6b_ataraxos_prior_kl_floor,
        test_wave6b_inject_safe_shortlist,
    )
    from search_v8.test_safebayes_furiten_and_seams import (
        test_wave14_safebayes_furiten_interp_tsumogiri_twin_fused_riichi_bonferroni_and_seams,
    )
    from search_v8.test_safebayes_riichi_tempering import (
        test_safebayes_riichi_tempering_ess_bisection_multi_riichi_and_pipeline,
    )
    from search_v8.test_single_buffer_rollout_jit import (
        test_wave120a_win3c_single_buffer_u32_rollout_jit_0ulp_parity,
    )
    from search_v8.test_sqmc_vdc_and_wave6_slots import (
        test_p0_1_sqmc_dyadic_van_der_corput_prefix_unbiasedness,
        test_p1_2_safebayes_target_k_worlds_no_shutoff_under_infonce,
        test_p1_3_asympcs_bounded_range_variance_floor,
        test_p1_4_twin_collapse_logaddexp_mass_preservation,
        test_wave5a_randomly_shifted_van_der_corput_prefix_stratification,
        test_wave6a_four_slot_default_and_small_bucket_inline_h2d,
        test_wave6b_threat_aware_gate,
    )
    from search_v8.test_stratify_red5_and_safebayes_ess import (
        test_wave18_collapse_red5_dominated_and_oorasu_guard,
        test_wave18_stratify_defensive_two_pass_dedup_and_backfill,
        test_wave20_safebayes_ess_floor_and_policy_only_sb_jit,
        test_wave22_safebayes_nonfinite_lls_masked_to_neginf_and_excluded_from_resample,
        test_wave24_rank1_defaults_and_small_games_cohort_cap,
    )
    from search_v8.test_subset_rng_and_s4w_wave_split import (
        test_wave114b_subset_rng_mixing_and_unpadded_mixed_sentinel,
        test_wave120a_win1a_s4w_no_split_and_no_e1_s4w_merge,
    )
    from search_v8.test_v8_retro_s7_seams import test_wave69a_wire_v8_retro_s7_seams
except ModuleNotFoundError:
    from hydra3_v8.tests.search_v8.test_anti_gridlock_mp_pikl_ggse import (
        test_wave136d_3v1_anti_gridlock_mp_pikl_margin_gate_ggse,
    )
    from hydra3_v8.tests.search_v8.test_asympcs_adaptive_k import (
        test_asympcs_paired_crn_adaptive_k_early_stop_and_safety,
    )
    from hydra3_v8.tests.search_v8.test_cpp_coalesce_async_aliasing import (
        test_wave148e_cpp_coalesce_async_aliasing_and_live_jax_parity,
    )
    from hydra3_v8.tests.search_v8.test_cpp_root_gate_batch import (
        test_wave148h_cpp_root_gate_batch_wiring_and_parity,
    )
    from hydra3_v8.tests.search_v8.test_cpp_search_select_batch import (
        test_wave148g_cpp_search_select_batch_wiring_and_parity,
    )
    from hydra3_v8.tests.search_v8.test_defensive_mis_and_rank_cube_wiring import (
        test_wave66b_report6_defensive_mis_and_rank_cube_wiring,
    )
    from hydra3_v8.tests.search_v8.test_dep_phys_residual_apply import (
        test_wave27a_apply_dep_phys_residual_noop_clamp_ess_guard_and_runtime_wiring,
    )
    from hydra3_v8.tests.search_v8.test_desc_u32_and_sinkhorn import (
        test_wave9_direct_desc_u32_parity_qb4_and_zero_i8_stablehlo,
        test_wave14_b1_sinkhorn_gauge_invariance_and_edge_cases,
    )
    from hydra3_v8.tests.search_v8.test_discard_collapse_and_sqmc_resampling import (
        test_danger_sorted_sqmc_unbiasedness_variance_reduction_and_threat_keys,
        test_infonce_warmup_uses_bfloat16_not_float32,
        test_p2_1_crn_se_eliminated_prior_and_fallback_denominator,
        test_same_tile_discard_twin_collapse_and_false_hard_turn_suppression,
    )
    from hydra3_v8.tests.search_v8.test_engine_cube_compress_seq_halving import (
        test_wave32b_engine_cube_compress_seq_halving_end_to_end,
    )
    from hydra3_v8.tests.search_v8.test_engine_portfolio_and_buckets import (
        test_engine_portfolio_crn_and_open_leaf_vgrp_fallback,
        test_midpoint_buckets_and_model_grouped_balanced_waves,
    )
    from hydra3_v8.tests.search_v8.test_fused_group_step_cpp_coalesce import (
        test_wave148e_fused_group_step_cpp_coalesce_and_dead_work_parity,
    )
    from hydra3_v8.tests.search_v8.test_fused_p3_jit_const_args import (
        test_wave141b_fused_p3_single_jit_and_const_args_parity,
    )
    from hydra3_v8.tests.search_v8.test_fused_step_pack_parity import (
        test_three_slot_fused_step_pack_parity_and_compaction,
    )
    from hydra3_v8.tests.search_v8.test_god_equation_and_seq_halving import (
        test_cli_cleanliness_zero_legacy_flags_and_portfolio_crn_invariance,
        test_god_equation_arithmetic_kl_anchor_crn_and_strategy_fusion,
        test_seq_halving_exact_crn_pairing_and_survival,
        test_vgrp_fail_fast_missing_and_corrupt,
    )
    from hydra3_v8.tests.search_v8.test_hard_gate_threat_only import (
        test_wave120a_hard_gate_threat_only_and_b2_thr,
    )
    from hydra3_v8.tests.search_v8.test_infonce_buckets_and_dep_phys_extract import (
        test_wave24_rank4_infonce_buckets_vectorized_threat_resample_and_concurrent_physics,
        test_wave24_rank5_ext_eval_pool_thread_cap,
        test_wave27a_extract_dep_phys_6d_exact_bits_bounds_and_edges,
    )
    from hydra3_v8.tests.search_v8.test_infonce_static_indexed_gather import (
        test_wave46a_infonce_static_indexed_gather_bit_exact_and_zero_eager_recompiles,
    )
    from hydra3_v8.tests.search_v8.test_joint_dfa_lpl_wiring import (
        test_wave61b_stage7_joint_dfa_lpl_wiring,
    )
    from hydra3_v8.tests.search_v8.test_lean_conformance_and_kokushi import (
        test_wave16_lean_conformance_sinkhorn_mis_safebayes_threat_and_bonferroni,
        test_wave18_b2_danger_fallback_and_zero_risk_injection,
        test_wave18_extract_zero_risk_and_kokushi_guard,
    )
    from hydra3_v8.tests.search_v8.test_merged_cohort_parity import (
        test_wave31a_merged_cohort_search_bit_exact_parity,
    )
    from hydra3_v8.tests.search_v8.test_merged_mis_and_hard_root_accum import (
        test_wave143c_merged_mis_1call_and_hard_root_accum_parity,
    )
    from hydra3_v8.tests.search_v8.test_mp_pikl_deterministic_mode import (
        test_wave143c_mp_pikl_deterministic_mode_vs_sampled,
    )
    from hydra3_v8.tests.search_v8.test_multislot_tail_coalescing import (
        test_wave120a_win1b_multislot_tail_coalescing_bit_exact_parity,
    )
    from hydra3_v8.tests.search_v8.test_oorasu_kl_guard_and_cube_compress import (
        test_wave31a_oorasu_4th_must_push_kl_guard,
        test_wave32b_cube_compress_sample_hard_worlds_moments_and_noop,
    )
    from hydra3_v8.tests.search_v8.test_packed_tok_pub_rollout import (
        test_wave145e_packed_tok_pub_rollout_and_p3_fused_0ulp_parity,
    )
    from hydra3_v8.tests.search_v8.test_per_root_s1_s2_overlap import (
        test_wave143c_per_root_s1_s2_overlap_0ulp_parity,
    )
    from hydra3_v8.tests.search_v8.test_precollect_and_agari_certified_gate import (
        test_agari_certified_root_gate_and_summary_json,
        test_fix2a_precollect_threaded_no_double_collect_and_parity,
    )
    from hydra3_v8.tests.search_v8.test_s4w_segregation_and_tail_buckets import (
        test_wave24_rank2_s4w_segregation_and_cross_stage_overlap_parity,
        test_wave24_rank3_tail_buckets_alignment_and_async_h2d_policy,
    )
    from hydra3_v8.tests.search_v8.test_s4w_wave_schedule_parity import (
        test_wave46a_s4w_first_6slot_wave_schedule_bit_exact_parity,
    )
    from hydra3_v8.tests.search_v8.test_safe_shortlist_and_ataraxos_kl_floor import (
        test_wave6b_ataraxos_prior_kl_floor,
        test_wave6b_inject_safe_shortlist,
    )
    from hydra3_v8.tests.search_v8.test_safebayes_furiten_and_seams import (
        test_wave14_safebayes_furiten_interp_tsumogiri_twin_fused_riichi_bonferroni_and_seams,
    )
    from hydra3_v8.tests.search_v8.test_safebayes_riichi_tempering import (
        test_safebayes_riichi_tempering_ess_bisection_multi_riichi_and_pipeline,
    )
    from hydra3_v8.tests.search_v8.test_single_buffer_rollout_jit import (
        test_wave120a_win3c_single_buffer_u32_rollout_jit_0ulp_parity,
    )
    from hydra3_v8.tests.search_v8.test_sqmc_vdc_and_wave6_slots import (
        test_p0_1_sqmc_dyadic_van_der_corput_prefix_unbiasedness,
        test_p1_2_safebayes_target_k_worlds_no_shutoff_under_infonce,
        test_p1_3_asympcs_bounded_range_variance_floor,
        test_p1_4_twin_collapse_logaddexp_mass_preservation,
        test_wave5a_randomly_shifted_van_der_corput_prefix_stratification,
        test_wave6a_four_slot_default_and_small_bucket_inline_h2d,
        test_wave6b_threat_aware_gate,
    )
    from hydra3_v8.tests.search_v8.test_stratify_red5_and_safebayes_ess import (
        test_wave18_collapse_red5_dominated_and_oorasu_guard,
        test_wave18_stratify_defensive_two_pass_dedup_and_backfill,
        test_wave20_safebayes_ess_floor_and_policy_only_sb_jit,
        test_wave22_safebayes_nonfinite_lls_masked_to_neginf_and_excluded_from_resample,
        test_wave24_rank1_defaults_and_small_games_cohort_cap,
    )
    from hydra3_v8.tests.search_v8.test_subset_rng_and_s4w_wave_split import (
        test_wave114b_subset_rng_mixing_and_unpadded_mixed_sentinel,
        test_wave120a_win1a_s4w_no_split_and_no_e1_s4w_merge,
    )
    from hydra3_v8.tests.search_v8.test_v8_retro_s7_seams import test_wave69a_wire_v8_retro_s7_seams


_EXPORTED_TESTS = (
    test_god_equation_arithmetic_kl_anchor_crn_and_strategy_fusion,
    test_seq_halving_exact_crn_pairing_and_survival,
    test_vgrp_fail_fast_missing_and_corrupt,
    test_cli_cleanliness_zero_legacy_flags_and_portfolio_crn_invariance,
    test_engine_portfolio_crn_and_open_leaf_vgrp_fallback,
    test_midpoint_buckets_and_model_grouped_balanced_waves,
    test_three_slot_fused_step_pack_parity_and_compaction,
    test_fix2a_precollect_threaded_no_double_collect_and_parity,
    test_agari_certified_root_gate_and_summary_json,
    test_same_tile_discard_twin_collapse_and_false_hard_turn_suppression,
    test_infonce_warmup_uses_bfloat16_not_float32,
    test_p2_1_crn_se_eliminated_prior_and_fallback_denominator,
    test_danger_sorted_sqmc_unbiasedness_variance_reduction_and_threat_keys,
    test_asympcs_paired_crn_adaptive_k_early_stop_and_safety,
    test_safebayes_riichi_tempering_ess_bisection_multi_riichi_and_pipeline,
    test_p0_1_sqmc_dyadic_van_der_corput_prefix_unbiasedness,
    test_p1_2_safebayes_target_k_worlds_no_shutoff_under_infonce,
    test_p1_3_asympcs_bounded_range_variance_floor,
    test_p1_4_twin_collapse_logaddexp_mass_preservation,
    test_wave6a_four_slot_default_and_small_bucket_inline_h2d,
    test_wave5a_randomly_shifted_van_der_corput_prefix_stratification,
    test_wave6b_threat_aware_gate,
    test_wave6b_inject_safe_shortlist,
    test_wave6b_ataraxos_prior_kl_floor,
    test_wave9_direct_desc_u32_parity_qb4_and_zero_i8_stablehlo,
    test_wave14_b1_sinkhorn_gauge_invariance_and_edge_cases,
    test_wave14_safebayes_furiten_interp_tsumogiri_twin_fused_riichi_bonferroni_and_seams,
    test_wave16_lean_conformance_sinkhorn_mis_safebayes_threat_and_bonferroni,
    test_wave18_extract_zero_risk_and_kokushi_guard,
    test_wave18_b2_danger_fallback_and_zero_risk_injection,
    test_wave18_stratify_defensive_two_pass_dedup_and_backfill,
    test_wave18_collapse_red5_dominated_and_oorasu_guard,
    test_wave20_safebayes_ess_floor_and_policy_only_sb_jit,
    test_wave22_safebayes_nonfinite_lls_masked_to_neginf_and_excluded_from_resample,
    test_wave24_rank1_defaults_and_small_games_cohort_cap,
    test_wave24_rank2_s4w_segregation_and_cross_stage_overlap_parity,
    test_wave24_rank3_tail_buckets_alignment_and_async_h2d_policy,
    test_wave24_rank4_infonce_buckets_vectorized_threat_resample_and_concurrent_physics,
    test_wave24_rank5_ext_eval_pool_thread_cap,
    test_wave27a_extract_dep_phys_6d_exact_bits_bounds_and_edges,
    test_wave27a_apply_dep_phys_residual_noop_clamp_ess_guard_and_runtime_wiring,
    test_wave31a_merged_cohort_search_bit_exact_parity,
    test_wave31a_oorasu_4th_must_push_kl_guard,
    test_wave32b_cube_compress_sample_hard_worlds_moments_and_noop,
    test_wave32b_engine_cube_compress_seq_halving_end_to_end,
    test_wave46a_infonce_static_indexed_gather_bit_exact_and_zero_eager_recompiles,
    test_wave46a_s4w_first_6slot_wave_schedule_bit_exact_parity,
    test_wave61b_stage7_joint_dfa_lpl_wiring,
    test_wave66b_report6_defensive_mis_and_rank_cube_wiring,
    test_wave69a_wire_v8_retro_s7_seams,
    test_wave114b_subset_rng_mixing_and_unpadded_mixed_sentinel,
    test_wave120a_win1a_s4w_no_split_and_no_e1_s4w_merge,
    test_wave120a_win1b_multislot_tail_coalescing_bit_exact_parity,
    test_wave120a_hard_gate_threat_only_and_b2_thr,
    test_wave120a_win3c_single_buffer_u32_rollout_jit_0ulp_parity,
    test_wave136d_3v1_anti_gridlock_mp_pikl_margin_gate_ggse,
    test_wave141b_fused_p3_single_jit_and_const_args_parity,
    test_wave143c_mp_pikl_deterministic_mode_vs_sampled,
    test_wave143c_per_root_s1_s2_overlap_0ulp_parity,
    test_wave143c_merged_mis_1call_and_hard_root_accum_parity,
    test_wave145e_packed_tok_pub_rollout_and_p3_fused_0ulp_parity,
    test_wave148e_fused_group_step_cpp_coalesce_and_dead_work_parity,
    test_wave148e_cpp_coalesce_async_aliasing_and_live_jax_parity,
    test_wave148g_cpp_search_select_batch_wiring_and_parity,
    test_wave148h_cpp_root_gate_batch_wiring_and_parity,
)


def main() -> int:
    for fn in _EXPORTED_TESTS:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(_EXPORTED_TESTS)} TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
