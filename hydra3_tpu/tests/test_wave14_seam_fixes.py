"""Unit tests for Wave-14 Fixer D surgical TPU RL/BC/Search/Config seam fixes."""

from __future__ import annotations

try:
    from _wave14_seam_fixes_kl_guard_ema_and_cfg_compat import (
        test_check_alerts_kl_ema_frozen_bc_thresholds,
        test_league_anchor_cfg_compat_fail_closed,
        test_nap_w_out_cap_per_tile_readout,
        test_optim_zero_grad_scorer_wd_protection,
        test_ref_reset_every_forward_kl_guard,
        test_standalone_init_eval_ema_preserves_warmed_steps,
    )
    from _wave14_seam_fixes_rl_model_cfg_and_retro_dispatch import (
        test_model_strict_retro_event_pool_dispatch,
        test_resolve_rl_model_configs_auto_syncs_init_actor_meta,
    )
    from _wave14_seam_fixes_vr2_pfsp_retro_and_birkhoff import (
        test_b1_sinkhorn_probs_marginals_and_gauge_invariance,
        test_bc_critic_perm24_flag_and_loss,
        test_infer_model_cfg_from_ckpt_reads_logit_softcap,
        test_kickstart_l_ks_uses_pg_denom_under_skip_bh,
        test_pfsp_opp_mass_returns_mass_to_live_selfplay,
        test_privq_factorization_a_resume_and_bc_guard,
        test_ref_reset_every_clock_anchor_new_stage_and_critic_warmup,
        test_retro_event_pool_stage1_broadcast_uses_retro_op_and_tags_cached_callables,
        test_seam13e_b2_meta_preset_defaults_and_eval_ema_warmup,
        test_search_opd_fused_riichi_twin_collapse,
        test_vr2_forced_turn_lc_le_1_passthrough,
    )
except ModuleNotFoundError:
    from tests._wave14_seam_fixes_kl_guard_ema_and_cfg_compat import (
        test_check_alerts_kl_ema_frozen_bc_thresholds,
        test_league_anchor_cfg_compat_fail_closed,
        test_nap_w_out_cap_per_tile_readout,
        test_optim_zero_grad_scorer_wd_protection,
        test_ref_reset_every_forward_kl_guard,
        test_standalone_init_eval_ema_preserves_warmed_steps,
    )
    from tests._wave14_seam_fixes_rl_model_cfg_and_retro_dispatch import (
        test_model_strict_retro_event_pool_dispatch,
        test_resolve_rl_model_configs_auto_syncs_init_actor_meta,
    )
    from tests._wave14_seam_fixes_vr2_pfsp_retro_and_birkhoff import (
        test_b1_sinkhorn_probs_marginals_and_gauge_invariance,
        test_bc_critic_perm24_flag_and_loss,
        test_infer_model_cfg_from_ckpt_reads_logit_softcap,
        test_kickstart_l_ks_uses_pg_denom_under_skip_bh,
        test_pfsp_opp_mass_returns_mass_to_live_selfplay,
        test_privq_factorization_a_resume_and_bc_guard,
        test_ref_reset_every_clock_anchor_new_stage_and_critic_warmup,
        test_retro_event_pool_stage1_broadcast_uses_retro_op_and_tags_cached_callables,
        test_seam13e_b2_meta_preset_defaults_and_eval_ema_warmup,
        test_search_opd_fused_riichi_twin_collapse,
        test_vr2_forced_turn_lc_le_1_passthrough,
    )


def main() -> None:
    tests = [
        test_vr2_forced_turn_lc_le_1_passthrough,
        test_ref_reset_every_clock_anchor_new_stage_and_critic_warmup,
        test_pfsp_opp_mass_returns_mass_to_live_selfplay,
        test_retro_event_pool_stage1_broadcast_uses_retro_op_and_tags_cached_callables,
        test_infer_model_cfg_from_ckpt_reads_logit_softcap,
        test_search_opd_fused_riichi_twin_collapse,
        test_privq_factorization_a_resume_and_bc_guard,
        test_bc_critic_perm24_flag_and_loss,
        test_b1_sinkhorn_probs_marginals_and_gauge_invariance,
        test_kickstart_l_ks_uses_pg_denom_under_skip_bh,
        test_seam13e_b2_meta_preset_defaults_and_eval_ema_warmup,
        test_ref_reset_every_forward_kl_guard,
        test_check_alerts_kl_ema_frozen_bc_thresholds,
        test_standalone_init_eval_ema_preserves_warmed_steps,
        test_league_anchor_cfg_compat_fail_closed,
        test_optim_zero_grad_scorer_wd_protection,
        test_nap_w_out_cap_per_tile_readout,
        test_resolve_rl_model_configs_auto_syncs_init_actor_meta,
        test_model_strict_retro_event_pool_dispatch,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} Wave-14 Fixer D tests passed!", flush=True)


if __name__ == "__main__":
    main()
