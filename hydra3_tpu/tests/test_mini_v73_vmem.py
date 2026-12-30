"""Standalone CPU verification suite for Hydra 7.3-Mini vertical VMEM backbone gates.

Verifies all Hydra 7.3-Mini presets (`5m`, `5m_clean`, `6m`, `4m`, `4m_nogru`) alongside
canonical presets (`21m`, `14m`, `fast12m`) across:
1. Exact parameter counts, `infer_preset_from_ckpt` round-trip, `supports_vertical_vmem_backbone`,
   dynamic `_backbone_s01_keys(cfg)`, and `EvalInferParams`/`RolloutInferParams`/`BootValInferParams`
   packing with `enable_attn_res=False` and `enable_event_gru=False`.
2. Forward parity (`XLA` vs `tier2` Pallas `interpret=True`, both direct `rollout_mega_6l` and
   full `can_tiled_sb` `forward_model`) across `action_logits`, `q_rank4_logits`, `b1_logits`,
   `b2_wait_logits`, `b2_danger_logits`, `rank4_logits`, and `hlgauss_logits` for all 5 mini
   presets (`wire_version=7`, Actor & PrivQ), plus backward gradient parity (`XLA` vs
   `backbone_vert_train` Pallas `interpret=True`) across `5m`, `5m_clean`, `4m`, `4m_nogru`
   (including hoisted stack/unstack and `privq_fork_pair_loss` `can_tiled_sb`).
3. Asymmetric 2-generation `Hydra3TpuTrainer` smoke (`5m_clean` Actor + `4m` PrivQ, `wire_version=7`,
   `batch_per_cohort=8`, `horizon=8`) verifying zero NaNs, finite loss, and non-zero parameter
   updates on both asymmetric networks, plus `tier2` gate activation checks.
"""

from __future__ import annotations

import sys
import time

try:
    from _mini_v73_vmem_asymmetric_trainer_smoke import test_asymmetric_mini_trainer_2gen_smoke
    from _mini_v73_vmem_fast12m_scaling_and_mlir import (
        test_fast12m_v6_clean_scaling_arm_parity_and_mlir,
    )
    from _mini_v73_vmem_presets_ckpt_and_rollout_parity import (
        test_mini_presets_and_ckpt_inference,
        test_rollout_mega_and_bvt_parity_all_mini_presets,
    )
except ModuleNotFoundError:
    from tests._mini_v73_vmem_asymmetric_trainer_smoke import (
        test_asymmetric_mini_trainer_2gen_smoke,
    )
    from tests._mini_v73_vmem_fast12m_scaling_and_mlir import (
        test_fast12m_v6_clean_scaling_arm_parity_and_mlir,
    )
    from tests._mini_v73_vmem_presets_ckpt_and_rollout_parity import (
        test_mini_presets_and_ckpt_inference,
        test_rollout_mega_and_bvt_parity_all_mini_presets,
    )


def main() -> int:
    t0 = time.perf_counter()
    only_fast12m = "--only-fast12m" in sys.argv[1:]
    tests = (
        (test_fast12m_v6_clean_scaling_arm_parity_and_mlir,)
        if only_fast12m
        else (
            test_mini_presets_and_ckpt_inference,
            test_rollout_mega_and_bvt_parity_all_mini_presets,
            test_asymmetric_mini_trainer_2gen_smoke,
            test_fast12m_v6_clean_scaling_arm_parity_and_mlir,
        )
    )
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"ALL {len(tests)}/{len(tests)} Hydra 7.3-Mini VMEM tests PASSED "
        f"in {time.perf_counter() - t0:.2f}s!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
