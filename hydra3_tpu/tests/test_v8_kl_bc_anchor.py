"""Unit tests for Hydra v8 Gate 2A Power-Law Annealed Frozen-BC Reverse-KL Anchor."""

from __future__ import annotations

try:
    from _v8_kl_bc_anchor_first_moments_projection_and_adv_clip import (
        test_boot_rp_tot_constant_sum_hyperplane_projection,
        test_periodic_ref_reset_snapshots_actor_p_and_zeros_first_moments,
        test_rl_loss_adv_clip_pg_denom_and_simbav2_wd_exemption,
    )
    from _v8_kl_bc_anchor_frozen_bc_ema_and_resume import (
        test_frozen_bc_routing_and_independent_ema_updates,
        test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock,
        test_resume_bundle_preserves_frozen_kl_ref,
    )
    from _v8_kl_bc_anchor_ref_reset_schedule_and_shuffle import (
        test_generation_schedule_honors_kl_ema_g0_directly,
        test_new_stage_rejects_stale_non_frozen_kl_ref,
        test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence,
        test_shuffled_minibatch_permutation_and_averaged_actor_aux,
    )
    from _v8_kl_bc_anchor_schedule_g0_and_startup_guards import (
        test_fail_closed_startup_guards,
        test_power_law_schedule_g0_exact_values_and_legacy_parity,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_first_moments_projection_and_adv_clip import (
        test_boot_rp_tot_constant_sum_hyperplane_projection,
        test_periodic_ref_reset_snapshots_actor_p_and_zeros_first_moments,
        test_rl_loss_adv_clip_pg_denom_and_simbav2_wd_exemption,
    )
    from tests._v8_kl_bc_anchor_frozen_bc_ema_and_resume import (
        test_frozen_bc_routing_and_independent_ema_updates,
        test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock,
        test_resume_bundle_preserves_frozen_kl_ref,
    )
    from tests._v8_kl_bc_anchor_ref_reset_schedule_and_shuffle import (
        test_generation_schedule_honors_kl_ema_g0_directly,
        test_new_stage_rejects_stale_non_frozen_kl_ref,
        test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence,
        test_shuffled_minibatch_permutation_and_averaged_actor_aux,
    )
    from tests._v8_kl_bc_anchor_schedule_g0_and_startup_guards import (
        test_fail_closed_startup_guards,
        test_power_law_schedule_g0_exact_values_and_legacy_parity,
    )


if __name__ == "__main__":
    for fn in (
        test_power_law_schedule_g0_exact_values_and_legacy_parity,
        test_fail_closed_startup_guards,
        test_frozen_bc_routing_and_independent_ema_updates,
        test_resume_bundle_preserves_frozen_kl_ref,
        test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock,
        test_new_stage_rejects_stale_non_frozen_kl_ref,
        test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence,
        test_generation_schedule_honors_kl_ema_g0_directly,
        test_shuffled_minibatch_permutation_and_averaged_actor_aux,
        test_periodic_ref_reset_snapshots_actor_p_and_zeros_first_moments,
        test_boot_rp_tot_constant_sum_hyperplane_projection,
        test_rl_loss_adv_clip_pg_denom_and_simbav2_wd_exemption,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print("ALL 12/12 GATE-2A + WAVE-6 RL MATH & SCHEDULE TESTS PASSED", flush=True)
