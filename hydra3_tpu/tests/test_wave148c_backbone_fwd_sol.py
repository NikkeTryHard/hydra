"""CPU + offline TPU v6e MLIR verification for Wave-148C FWD SOL (`rollout_6l` & `bvt_1x6_fwd`).

Verifies all Wave-148C zero-math-change upgrades across `rollout_mini_noar.py` and
`backbone_mini_noar.py` (with `bvt_2x3_bwd` untouched):
1. Exact physical VMEM budgets (`rollout_6l` Dual-1024 `30.44 MiB <= 35 MiB`, Dual-512 `20.88 MiB`;
   `bvt_1x6_fwd` Dual-1024 `56.19 MiB <= 60 MiB`, Dual-512 `33.75 MiB`; `bvt_2x3_bwd` `43.38 MiB`).
2. 2-half `(64, 128)` online softmax exact numerical parity (`<= 1e-6` FP32) vs single-pass softmax
   under both `-1e9` finite masks and adversarial `-inf` padding rows `117..127` (zero NaNs).
3. Real Pallas `interpret=True` (`detect_races=True`) race-free execution on Dual-1024 (`n_sb=16`,
   `sb_c=8`) and Dual-512 (`n_sb=8`, `sb_c=4`) for both `rollout_mini_noar` and `backbone_mini_noar`
   (`split_half=True`), verifying `0` races and bit-exact `0.0` parity between Dual-1024 and Dual-512.
4. Full 6-layer `5m_clean` E2E parity across `n_sb in {8, 16, 24, 32}` for both `rollout_mini_noar`
   and `backbone_mini_noar` (`1x6L` FWD + untouched `2x3L` BWD) with `HYDRA3_FWD_DUAL1024=1` vs `0`
   vs pure-JAX reference (`y_sb`, `h_out_sb`, `lse`, `dX`, and all 55 `dW` leaves).
5. Offline TPU `v6 lite` `jax.export` MLIR lowering for `rollout_6l` (`B=512` `n_sb=176`, `B=2048`
   `n_sb=688`, `B=256` `n_sb=88`, and `HYDRA3_FWD_DUAL1024=0`) and `bvt_1x6_fwd` + `2x3L` BWD
   (`B=2048` `n_sb=688` at `W=256` and `W=384` `fast12m`).
"""

from __future__ import annotations

import time

try:
    from _wave148c_backbone_fwd_sol_offline_mlir_exports import test_5_offline_tpu_v6e_mlir_exports
    from _wave148c_backbone_fwd_sol_vmem_softmax_and_pallas import (
        test_1_exact_vmem_budgets,
        test_2_online_softmax_2half_exactness,
        test_3_pallas_interpret_detect_races_dual1024_and_dual512,
        test_4_e2e_6l_fwd_and_2x3_bwd_parity_all_nsb,
    )
except ModuleNotFoundError:
    from tests._wave148c_backbone_fwd_sol_offline_mlir_exports import (
        test_5_offline_tpu_v6e_mlir_exports,
    )
    from tests._wave148c_backbone_fwd_sol_vmem_softmax_and_pallas import (
        test_1_exact_vmem_budgets,
        test_2_online_softmax_2half_exactness,
        test_3_pallas_interpret_detect_races_dual1024_and_dual512,
        test_4_e2e_6l_fwd_and_2x3_bwd_parity_all_nsb,
    )


def main() -> int:
    t0 = time.perf_counter()
    test_1_exact_vmem_budgets()
    test_2_online_softmax_2half_exactness()
    test_3_pallas_interpret_detect_races_dual1024_and_dual512()
    test_4_e2e_6l_fwd_and_2x3_bwd_parity_all_nsb()
    test_5_offline_tpu_v6e_mlir_exports()
    print(f"ALL 5/5 Wave-148C FWD SOL tests PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
