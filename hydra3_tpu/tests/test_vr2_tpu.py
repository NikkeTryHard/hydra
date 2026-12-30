"""Fast CPU verification suite for TPU VR-2 21x21 AIVAT + imag_deal_m + Per-Seat Fork wiring.

Also validates Gap Auditor fixes:
- Scale-invariant 21x21 Correlation-Cholesky ridge vs naive isotropic ridge on 1000x scale ratios
- Zero-bias martingale property & out-of-sample variance reduction
- Strategy Fusion Theorem G6/CF1 guard rejecting hidden-world adv_spread_filter_q > 0
- Clean --wave9-vr-pack (no broken kuba_baseline / fork_triangle_k3 / fork_asi_ppi)
- 1/3 CE scale on q_rank4_opp and live regret_logits supervision in privq_minibatch_loss
- End-to-end 3-gen CPU smoke test, resume_bundle exact round-trip, and zero XLA recompiles
"""

from __future__ import annotations

try:
    from _vr2_tpu_common import _try_load_native_mext
    from _vr2_tpu_correlation_martingale_and_gap_auditor import (
        test_gap_auditor_guards_and_heads,
        test_vr2_correlation_cholesky_heterogeneous_scale,
        test_vr2_martingale_zero_bias_and_variance_drop,
    )
    from _vr2_tpu_pool_compat_disabled_and_end_to_end import (
        test_pool_compat_old_and_new_so,
        test_reprice_q_rank4_and_q4_rel_multi_utility_parity,
        test_vr2_disabled_zero_overhead_invariants,
        test_vr2_end_to_end_3gen_smoke_and_zero_recompiles,
    )
except ModuleNotFoundError:
    from tests._vr2_tpu_common import _try_load_native_mext
    from tests._vr2_tpu_correlation_martingale_and_gap_auditor import (
        test_gap_auditor_guards_and_heads,
        test_vr2_correlation_cholesky_heterogeneous_scale,
        test_vr2_martingale_zero_bias_and_variance_drop,
    )
    from tests._vr2_tpu_pool_compat_disabled_and_end_to_end import (
        test_pool_compat_old_and_new_so,
        test_reprice_q_rank4_and_q4_rel_multi_utility_parity,
        test_vr2_disabled_zero_overhead_invariants,
        test_vr2_end_to_end_3gen_smoke_and_zero_recompiles,
    )


if __name__ == "__main__":
    import time

    _t0 = time.perf_counter()
    for _fn in (
        test_vr2_correlation_cholesky_heterogeneous_scale,
        test_vr2_martingale_zero_bias_and_variance_drop,
        test_gap_auditor_guards_and_heads,
        test_pool_compat_old_and_new_so,
        test_vr2_disabled_zero_overhead_invariants,
        test_vr2_end_to_end_3gen_smoke_and_zero_recompiles,
        test_reprice_q_rank4_and_q4_rel_multi_utility_parity,
    ):
        _ts = time.perf_counter()
        _fn()
        print(f"[PASS] {_fn.__name__} ({time.perf_counter() - _ts:.2f}s)", flush=True)
    _mode = "NATIVE _mahcu_tpu_ext" if _try_load_native_mext() is not None else "SYNTHETIC fallback"
    print(f"ALL 7 VR-2 TPU TESTS PASSED ({_mode}) in {time.perf_counter() - _t0:.2f}s!", flush=True)
