"""Unit tests for the opt-in KL-Cov / Clip-Cov surgical entropy-collapse guard (arXiv:2505.22617).

Fast CPU-only verification covering:
  1. V72RlConfig opt-in defaults, mode validation ("clip_cov" | "ema" | "old"), strict bound
     validation (including clip_cov coef <= 1.0 and fail-fast on mode="old" under locked
     ppo_epochs=1, num_minibatches=1), plus actor_minibatch_loss fail-closed on ema_logp=None.
  2. Bit-exact zero-diff parity (atol=0, rtol=0) AND strict absence of kl_cov_* aux keys when
     disabled (kl_cov_frac=0.0 or kl_cov_coef=0.0) across dense [B, 32] and ragged [max_TC].
  3. Exact top-k positive-covariance selection weights strictly over valid_mask: zero leakage from
     padded/NaN/Inf tokens, negative-cov exclusion, fractional weight scaling when
     frac * n_valid < 1.0 (sum(top_weight) / n_valid == frac with zero small-batch overshoot),
     permutation invariance, and upfront shape validation.
  4. Genuine on-policy (theta == theta_old, ppo_epochs=1, num_minibatches=1) verification proving:
     - "old" raises ValueError in V72RlConfig;
     - "clip_cov" and "ema" both produce strictly nonzero, selective gradient damping on top-cov
       tokens while leaving low/negative-covariance token gradients untouched (dense + ragged).
  5. Zero NaN/Inf forward and gradient values under n_valid == 0, all-negative covariance,
     exact positive/zero ties, extreme uncapped logits, and explicit valid-action old_lp/ema_lp
     == -inf double-where regression inside actor_minibatch_loss.
  6. Multi-minibatch "old" mode selective gradient damping vs global entropy bonus, linear scaling
     in kl_cov_coef, and dense vs ragged parity.
  7. Static-shape jax.jit compilation across varying dynamic n_valid counts for all 3 modes.
"""

from __future__ import annotations

try:
    from _kl_cov_guard_cli_wiring_and_trainer_ema import (
        test_train_tpu_v72_cli_and_rl_cfg_wiring,
        test_trainer_ema_gate_and_aux_aggregation,
    )
    from _kl_cov_guard_config_bounds_and_cov_clip import (
        test_bit_exact_disabled_parity,
        test_config_defaults_and_bounds,
        test_on_policy_theta_eq_old_clip_cov_and_ema,
        test_selection_weights_top_k_fractional_and_shape_validation,
    )
    from _kl_cov_guard_edge_grads_and_jit_shapes import (
        test_edge_cases_zero_nan_inf_grads_and_neg_inf_double_where,
        test_jax_jit_static_shape_compilation,
        test_selective_gradient_damping_old_mode_multi_mb,
    )
except ModuleNotFoundError:
    from tests._kl_cov_guard_cli_wiring_and_trainer_ema import (
        test_train_tpu_v72_cli_and_rl_cfg_wiring,
        test_trainer_ema_gate_and_aux_aggregation,
    )
    from tests._kl_cov_guard_config_bounds_and_cov_clip import (
        test_bit_exact_disabled_parity,
        test_config_defaults_and_bounds,
        test_on_policy_theta_eq_old_clip_cov_and_ema,
        test_selection_weights_top_k_fractional_and_shape_validation,
    )
    from tests._kl_cov_guard_edge_grads_and_jit_shapes import (
        test_edge_cases_zero_nan_inf_grads_and_neg_inf_double_where,
        test_jax_jit_static_shape_compilation,
        test_selective_gradient_damping_old_mode_multi_mb,
    )


def main() -> None:
    tests = [
        test_config_defaults_and_bounds,
        test_bit_exact_disabled_parity,
        test_selection_weights_top_k_fractional_and_shape_validation,
        test_on_policy_theta_eq_old_clip_cov_and_ema,
        test_edge_cases_zero_nan_inf_grads_and_neg_inf_double_where,
        test_selective_gradient_damping_old_mode_multi_mb,
        test_jax_jit_static_shape_compilation,
        test_train_tpu_v72_cli_and_rl_cfg_wiring,
        test_trainer_ema_gate_and_aux_aggregation,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} KL-COV GUARD TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
