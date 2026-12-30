"""Unit tests for Wave-146C Multi-Eval Continuous Refill Queue (`hydra3_v8/eval_queue_tpu.py`).

Verifies Mode A (multi-opponent), Mode B (multi-variant search sweep, same-seed & different-seed),
immediate per-job retirement + pool release, global pause deadlock prevention, `_MultiPoolRouter`,
`_merge_opp_preps_many`, CLI/spec validation, and real C++ `_mahcu_tpu_ext.ExtEvalPool` parity.
"""

from __future__ import annotations

try:
    from test_eval_queue_tpu_audit_regressions import test_wave136a_audit_regressions
    from test_eval_queue_tpu_modes_and_router import (
        test_eval_job_spec_and_cli_validation,
        test_mode_a_bit_exact_parity_and_telemetry_isolation,
        test_mode_b_bit_exact_parity_same_and_different_seeds,
        test_multi_pool_router_and_merge_opp_preps_many,
    )
    from test_eval_queue_tpu_pool_retirement import (
        test_immediate_job0_retirement_pool_release_and_pause_deadlock_guard,
        test_real_cpp_ext_eval_pool_mode_a_and_mode_b_parity,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests.test_eval_queue_tpu_audit_regressions import (
        test_wave136a_audit_regressions,
    )
    from hydra3_v8.tests.test_eval_queue_tpu_modes_and_router import (
        test_eval_job_spec_and_cli_validation,
        test_mode_a_bit_exact_parity_and_telemetry_isolation,
        test_mode_b_bit_exact_parity_same_and_different_seeds,
        test_multi_pool_router_and_merge_opp_preps_many,
    )
    from hydra3_v8.tests.test_eval_queue_tpu_pool_retirement import (
        test_immediate_job0_retirement_pool_release_and_pause_deadlock_guard,
        test_real_cpp_ext_eval_pool_mode_a_and_mode_b_parity,
    )


_EXPORTED_TESTS = (
    test_eval_job_spec_and_cli_validation,
    test_multi_pool_router_and_merge_opp_preps_many,
    test_mode_a_bit_exact_parity_and_telemetry_isolation,
    test_mode_b_bit_exact_parity_same_and_different_seeds,
    test_immediate_job0_retirement_pool_release_and_pause_deadlock_guard,
    test_real_cpp_ext_eval_pool_mode_a_and_mode_b_parity,
    test_wave136a_audit_regressions,
)


def main() -> int:
    for fn in (
        test_eval_job_spec_and_cli_validation,
        test_multi_pool_router_and_merge_opp_preps_many,
        test_mode_a_bit_exact_parity_and_telemetry_isolation,
        test_mode_b_bit_exact_parity_same_and_different_seeds,
        test_immediate_job0_retirement_pool_release_and_pause_deadlock_guard,
        test_wave136a_audit_regressions,
        test_real_cpp_ext_eval_pool_mode_a_and_mode_b_parity,
    ):
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(_EXPORTED_TESTS)} TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
