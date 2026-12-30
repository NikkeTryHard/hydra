"""Fast CPU-only unit tests for Stage-1 Zero-Added-Parameter RL & Pure Zero-RL Safety Guards.

Covers:
  1. V72RlConfig & train_tpu_v72 CLI defaults, bounds, and mutual-exclusion guards.
  2. Bit-exact default-off parity for CISPO (cispo_weight=0.0) across dense [B, 32] & ragged [TC].
  3. Exact CISPO gradient identity (including nonzero gradient on clipped large-ratio transitions
     where standard PPO clips to 0.0, value alignment at ratio == 1.0, convex blend, DR parity,
     explicit cispo_eps_lo/hi overrides, and masked/padded -inf safety).
  4. Split signed/unsigned clip_frac_low & clip_frac_high telemetry consistency + bit-identical
     clip_frac under PPO/DAPO and CISPO.
  5. NaP DEFAULT_READOUT_KEYS (w_q_rank4*), exclude_prefixes (frozen belief./critic. untouched
     even under shrink_beta > 0), readout_max_norm=None safety, and trainer state export/restore
     + donated JIT projection.
  6. Decoupled-GAE gae_lambda_critic pass-through and Pure Zero-RL --from-scratch guards
     ("none"/"null" normalization, early-gen entropy_explosion ceiling 2.80, critic_divergence
     min gen 100).
"""

from __future__ import annotations

try:
    from _stage1_zeroparam_rl_config_cli_and_split_clip import (
        test_cispo_default_off_parity_gradient_identity_and_dr,
        test_config_and_cli_defaults_and_validation,
        test_nap_readout_keys_exclude_prefixes_and_trainer_state_roundtrip,
        test_split_clip_frac_low_and_high_telemetry_consistency,
    )
    from _stage1_zeroparam_rl_decoupled_gae_and_audit import (
        test_decoupled_gae_lambda_critic_and_pure_zerorl_safety_guards,
        test_wave135c_hostile_audit_regressions,
    )
    from _stage1_zeroparam_rl_singular_clip_and_trainer_hook import (
        test_singular_clip_default_off_5m_clean_kappa_and_trainer_hook,
    )
except ModuleNotFoundError:
    from tests._stage1_zeroparam_rl_config_cli_and_split_clip import (
        test_cispo_default_off_parity_gradient_identity_and_dr,
        test_config_and_cli_defaults_and_validation,
        test_nap_readout_keys_exclude_prefixes_and_trainer_state_roundtrip,
        test_split_clip_frac_low_and_high_telemetry_consistency,
    )
    from tests._stage1_zeroparam_rl_decoupled_gae_and_audit import (
        test_decoupled_gae_lambda_critic_and_pure_zerorl_safety_guards,
        test_wave135c_hostile_audit_regressions,
    )
    from tests._stage1_zeroparam_rl_singular_clip_and_trainer_hook import (
        test_singular_clip_default_off_5m_clean_kappa_and_trainer_hook,
    )


def main() -> None:
    test_config_and_cli_defaults_and_validation()
    test_cispo_default_off_parity_gradient_identity_and_dr()
    test_split_clip_frac_low_and_high_telemetry_consistency()
    test_nap_readout_keys_exclude_prefixes_and_trainer_state_roundtrip()
    test_decoupled_gae_lambda_critic_and_pure_zerorl_safety_guards()
    test_wave135c_hostile_audit_regressions()
    test_singular_clip_default_off_5m_clean_kappa_and_trainer_hook()
    print("PASS test_stage1_zeroparam_rl: all 7 Stage-1 unit tests passed")


if __name__ == "__main__":
    main()
