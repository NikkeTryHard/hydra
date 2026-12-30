"""Fast Wave-9 VR-1 / Bet #1 (4D Δp + K=3 + Kyoku-Stop) / Bet #2 (ASI/PPI) Verification Suite.

Runs strictly on local CPU (`JAX_PLATFORMS=cpu`, < 20s, zero GPU):
1. Madow Systematic PPS unbiasedness (5,000 draws on M=512, P=128): exact fixed size 128,
   strict distinctness, empirical inclusion probabilities within 3 SE, HT IPW mean unbiased (< 0.5%).
2. Full tiny end-to-end `Hydra3TpuTrainer` 3-gen smoke with ALL Wave-9 flags ON on real C++
   `MahCuTpuPool(..., privq_factorization_a=True)` + Default Wave-8.5C OFF comparison + CLI parse.
3. Offline TPU v6e (`AbstractMesh("TPU v6 lite")`) StableHLO hygiene audit of production `14m`
   `tier2` `fork_grad_fn` (K=3, P=168, B_f=256, zero-copy `enc_sb`, 0 `[168,39,384]`, 0 scatter,
   1 shared backbone + 3 `edit_scorer_chosen_sb_vmem`) + HLO scatter-free verification on
   `sweep_and_gae_full` (VR-1C `unify_trunc_head` + `S_spread`) and `actor_mb_step_fn`
   (VR-1A/B/D + `S_spread`). Pass `--full-tpu-export` to also export `sweep_and_gae_full` &
   `actor_mb_step_fn` via TPU v6e Mosaic (~35s total).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
if str(_TPU_PKG_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT / "scripts"))


try:
    from _wave9_vr1_bet12_madow_pps_and_e2e_cli import (
        test_1_madow_systematic_pps_unbiasedness,
        test_2_tiny_end_to_end_wave9_and_cli,
    )
    from _wave9_vr1_bet12_offline_hlo_hygiene import test_3_offline_tpu_v6e_hlo_hygiene
except ModuleNotFoundError:
    from tests._wave9_vr1_bet12_madow_pps_and_e2e_cli import (
        test_1_madow_systematic_pps_unbiasedness,
        test_2_tiny_end_to_end_wave9_and_cli,
    )
    from tests._wave9_vr1_bet12_offline_hlo_hygiene import test_3_offline_tpu_v6e_hlo_hygiene


if __name__ == "__main__":
    full_flag = "--full-tpu-export" in sys.argv
    t_all = time.perf_counter()
    test_1_madow_systematic_pps_unbiasedness()
    test_2_tiny_end_to_end_wave9_and_cli()
    test_3_offline_tpu_v6e_hlo_hygiene(full_export=full_flag)
    print(f"\nALL WAVE-9 VR-1 / BET #1 & #2 TESTS PASSED in {time.perf_counter() - t_all:.2f}s!")
