"""Unit tests for Opt-In Standalone 24-Perm Birkhoff Joint-CE Pure-V Critic (`--critic-perm24`)."""

from __future__ import annotations

try:
    from _critic_perm24_birkhoff_math_and_loss_gradients import (
        test_birkhoff_doubly_stochastic_and_constant_sum,
        test_privq_loss_perm24_gradients_convergence_and_soft_fallback,
        test_s4_ranks4_perm_index_bijection_matches_vgrp,
    )
    from _critic_perm24_birkhoff_safetensors_cli_and_disabled import (
        test_safetensors_roundtrip_infer_cfg_boot_val_and_cli,
        test_zero_regression_when_critic_perm24_false,
    )
except ModuleNotFoundError:
    from tests._critic_perm24_birkhoff_math_and_loss_gradients import (
        test_birkhoff_doubly_stochastic_and_constant_sum,
        test_privq_loss_perm24_gradients_convergence_and_soft_fallback,
        test_s4_ranks4_perm_index_bijection_matches_vgrp,
    )
    from tests._critic_perm24_birkhoff_safetensors_cli_and_disabled import (
        test_safetensors_roundtrip_infer_cfg_boot_val_and_cli,
        test_zero_regression_when_critic_perm24_false,
    )


def main() -> None:
    test_birkhoff_doubly_stochastic_and_constant_sum()
    test_s4_ranks4_perm_index_bijection_matches_vgrp()
    test_privq_loss_perm24_gradients_convergence_and_soft_fallback()
    test_safetensors_roundtrip_infer_cfg_boot_val_and_cli()
    test_zero_regression_when_critic_perm24_false()
    print("ALL 5 test_critic_perm24_birkhoff tests PASSED!")


if __name__ == "__main__":
    main()
