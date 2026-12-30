"""Gate G4 CPU verification suite for Stage S4 Zero-Init v7.3 (wire_version=7)."""

from __future__ import annotations

try:
    from _s4_v73_zero_init_config_wire_and_symmetry import (
        test_config_param_delta_and_hyperball_guard,
        test_one_step_symmetry_breaking_and_lr_mult,
        test_wire_v6_to_v7_zero_init_exact_parity,
    )
    from _s4_v73_zero_init_privq_buffers_and_scratch import (
        test_buffers_opd_shards_and_trainer_v7_upgrade,
        test_privq_allk_chosen_parity_and_chi_geom,
        test_v73_scratch_init_opt_in,
    )
except ModuleNotFoundError:
    from tests._s4_v73_zero_init_config_wire_and_symmetry import (
        test_config_param_delta_and_hyperball_guard,
        test_one_step_symmetry_breaking_and_lr_mult,
        test_wire_v6_to_v7_zero_init_exact_parity,
    )
    from tests._s4_v73_zero_init_privq_buffers_and_scratch import (
        test_buffers_opd_shards_and_trainer_v7_upgrade,
        test_privq_allk_chosen_parity_and_chi_geom,
        test_v73_scratch_init_opt_in,
    )


def main() -> int:
    tests = (
        test_config_param_delta_and_hyperball_guard,
        test_wire_v6_to_v7_zero_init_exact_parity,
        test_one_step_symmetry_breaking_and_lr_mult,
        test_privq_allk_chosen_parity_and_chi_geom,
        test_buffers_opd_shards_and_trainer_v7_upgrade,
        test_v73_scratch_init_opt_in,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} Gate G4 v7.3 zero-init tests PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
