from __future__ import annotations

try:
    from _eval_ext_tail_merge_hard_root_accum_and_flush import (
        test_epsilon760_search_cold_warmup_cut_vs_zero_ply,
        test_hard_root_accum_all_paused_forces_immediate_flush,
        test_hard_root_accum_exit_flush_on_transient_unmerge_spike,
        test_hard_root_accum_legacy_disabled_and_replay_untouched,
        test_hard_root_accum_lockstep_and_single_cohort_parity,
        test_search_merged_opp_1152_headroom_and_hero_bucket_alignment,
    )
    from _eval_ext_tail_merge_lockstep_and_bucket_guards import (
        test_early_tail_merge_1024_search_vs_256_zero_ply,
        test_early_tail_merge_2048_search_enforces_max_bucket_guards,
        test_n_hero_sum_guards_lockstep_entry_and_continuation,
        test_pingpong_drain_into_transient_spike_resumes_lockstep,
        test_resolve_tail_merge_alive_cap_modes,
        test_structural_incompatibility_permanently_disables_tail_merge,
        test_transient_n_opp_spike_falls_back_once_and_resumes,
    )
    from _eval_ext_tail_merge_pl120_quad_and_merge_parity import (
        test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity,
        test_per_direction_quad_pl120_export_and_identities,
        test_per_direction_quad_pl120_report8_gate_integration,
    )
except ModuleNotFoundError:
    from tests._eval_ext_tail_merge_hard_root_accum_and_flush import (
        test_epsilon760_search_cold_warmup_cut_vs_zero_ply,
        test_hard_root_accum_all_paused_forces_immediate_flush,
        test_hard_root_accum_exit_flush_on_transient_unmerge_spike,
        test_hard_root_accum_legacy_disabled_and_replay_untouched,
        test_hard_root_accum_lockstep_and_single_cohort_parity,
        test_search_merged_opp_1152_headroom_and_hero_bucket_alignment,
    )
    from tests._eval_ext_tail_merge_lockstep_and_bucket_guards import (
        test_early_tail_merge_1024_search_vs_256_zero_ply,
        test_early_tail_merge_2048_search_enforces_max_bucket_guards,
        test_n_hero_sum_guards_lockstep_entry_and_continuation,
        test_pingpong_drain_into_transient_spike_resumes_lockstep,
        test_resolve_tail_merge_alive_cap_modes,
        test_structural_incompatibility_permanently_disables_tail_merge,
        test_transient_n_opp_spike_falls_back_once_and_resumes,
    )
    from tests._eval_ext_tail_merge_pl120_quad_and_merge_parity import (
        test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity,
        test_per_direction_quad_pl120_export_and_identities,
        test_per_direction_quad_pl120_report8_gate_integration,
    )


__all__ = [
    "test_early_tail_merge_1024_search_vs_256_zero_ply",
    "test_early_tail_merge_2048_search_enforces_max_bucket_guards",
    "test_epsilon760_search_cold_warmup_cut_vs_zero_ply",
    "test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity",
    "test_hard_root_accum_all_paused_forces_immediate_flush",
    "test_hard_root_accum_exit_flush_on_transient_unmerge_spike",
    "test_hard_root_accum_legacy_disabled_and_replay_untouched",
    "test_hard_root_accum_lockstep_and_single_cohort_parity",
    "test_n_hero_sum_guards_lockstep_entry_and_continuation",
    "test_per_direction_quad_pl120_export_and_identities",
    "test_per_direction_quad_pl120_report8_gate_integration",
    "test_pingpong_drain_into_transient_spike_resumes_lockstep",
    "test_resolve_tail_merge_alive_cap_modes",
    "test_search_merged_opp_1152_headroom_and_hero_bucket_alignment",
    "test_structural_incompatibility_permanently_disables_tail_merge",
    "test_transient_n_opp_spike_falls_back_once_and_resumes",
]


if __name__ == "__main__":
    for _fn in (
        test_resolve_tail_merge_alive_cap_modes,
        test_early_tail_merge_1024_search_vs_256_zero_ply,
        test_early_tail_merge_2048_search_enforces_max_bucket_guards,
        test_transient_n_opp_spike_falls_back_once_and_resumes,
        test_structural_incompatibility_permanently_disables_tail_merge,
        test_n_hero_sum_guards_lockstep_entry_and_continuation,
        test_pingpong_drain_into_transient_spike_resumes_lockstep,
        test_per_direction_quad_pl120_export_and_identities,
        test_per_direction_quad_pl120_report8_gate_integration,
        test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity,
        test_epsilon760_search_cold_warmup_cut_vs_zero_ply,
        test_search_merged_opp_1152_headroom_and_hero_bucket_alignment,
        test_hard_root_accum_lockstep_and_single_cohort_parity,
        test_hard_root_accum_exit_flush_on_transient_unmerge_spike,
        test_hard_root_accum_all_paused_forces_immediate_flush,
        test_hard_root_accum_legacy_disabled_and_replay_untouched,
    ):
        _fn()
        print(f"[PASS] {_fn.__name__}")
