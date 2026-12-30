"""Wave-8.5 Zero-Copy Trainer & Eval Parity, Recompile-Zero, and TPU v6e HLO Audit Suite.

Validates all 4 XProf-proven Wave-8.5 fixes strictly on local CPU (`JAX_PLATFORMS=cpu`, zero GPU):
1. `critic_mb_step_fn` (`trainer.py`):
   - Hoisted single-pass `[B_micro, ...]` TV gather outside `lax.fori_loop` + unconditional
     `_fetch_replay_batch` + `jnp.where(is_tv, t, r)` inside loop.
   - Exact gradient/param/aux parity across `tv_active in {False, True}` x `fork in {False, True}`
     plus `tv_critic_passes > 1` separate-TV fallback.
   - Offline TPU v6e StableHLO + XLA HLO proof: ZERO `conditional` / `stablehlo.case` inside
     `stablehlo.while`, ZERO capture of `crit_slab` in any `case`/`conditional`, and EXACTLY 1
     `backbone_vert_train` F+B call site.
2. `_sweep_and_gae_impl` (`trainer.py`):
   - Static compile-time `run_actor_ema` (`full` vs `no_ema`), direct full `B_micro` `actor_ema`
     (eliminates `B=1536`, `cond.5.clone.5`, `argsort`, 386 SparseCore `OFFLOAD_GATHER`, scatter),
     and pure-VPU masked-select for `q_ch_m`, `ch_desc_m`, and `boot_rp_tot`.
   - Exact numerical parity for `need_actor_ema in {True, False}` on real `MahCuTpuPool` batches.
   - Offline TPU v6e StableHLO proof: `case == 0`, `sort == 0`, `scatter == 0`, zero `1536` shapes,
     and zero `gather` inside the `lax.scan` sweep body.
3. Zero-gather rollout pack (`trainer.py`):
   - Host-staged double-buffered `[K, Bc, ...]` -> `stack_and_pack_raw_groups_fn` bit-exact parity
     (`0.0` diff on every leaf) vs legacy `stack_and_pack_part_rollout_fn`.
   - Offline TPU v6e StableHLO proof: `gather == 0`, `scatter == 0`, `while == 0`, `case == 0`.
4. `warmup_compile` 0-recompile proof across Gen 1 (critic-only `no_ema`) and Gens 2-3 (RL `full`),
   covering `stack_and_pack_raw_groups_fn`, `_sweep_and_gae_impl`, `_slab_update_slot_jit`,
   `rollout_step_league_part_compact_fn`, `actor_mb_step_fn`, `critic_mb_step_fn`, and fork JITs.
5. `eval_tpu.py` dead-game tail compaction (`n_alive <= 128 -> (108, 48)` when `B >= 256`) +
   packed-metadata H2D + parallel `warmup_eval_jits`:
   - 100% bit-exact game results, `arena_pl120`, `quad_pl120_net`, `rank_rates`, and combat stats
     vs `enable_tail_compact=False` on real C++ `MahCuTpuPool(B=256)` (512 full hanchans).
   - Skewed-survivor overflow safety (`n_maj=120, n_min=8`; `n_maj=10, n_min=118`; `n_maj=0`; `n_min=0`).
   - Offline TPU v6e StableHLO audit of both full `(512 -> 432/180)` and tail `(128 -> 108/48)` JITs.

Run with:
    PYTHONPATH=/home/cachybtw/tmp/build_mahcu_tpu_w8a:/home/cachybtw/dev/hydra3/hydra3_tpu \
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 -u hydra3_tpu/tests/test_wave85_trainer_eval.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


try:
    from _wave85_trainer_eval_agari_certified_greedy_mask import (
        test_6_agari_certified_greedy_masking,
    )
    from _wave85_trainer_eval_critic_mb_step_zero_copy import (
        test_1_critic_mb_step_zero_copy_tv_parity_and_hlo,
    )
    from _wave85_trainer_eval_sweep_gae_and_rollout_pack import (
        test_2_sweep_and_gae_static_ema_parity_and_hlo,
        test_3_zero_gather_rollout_pack_parity_and_hlo,
    )
    from _wave85_trainer_eval_warmup_compile_and_tail_compaction import (
        test_4_warmup_compile_zero_gen1_recompile,
        test_5_eval_tpu_tail_compaction_bit_exact_and_warmup,
    )
except ModuleNotFoundError:
    from tests._wave85_trainer_eval_agari_certified_greedy_mask import (
        test_6_agari_certified_greedy_masking,
    )
    from tests._wave85_trainer_eval_critic_mb_step_zero_copy import (
        test_1_critic_mb_step_zero_copy_tv_parity_and_hlo,
    )
    from tests._wave85_trainer_eval_sweep_gae_and_rollout_pack import (
        test_2_sweep_and_gae_static_ema_parity_and_hlo,
        test_3_zero_gather_rollout_pack_parity_and_hlo,
    )
    from tests._wave85_trainer_eval_warmup_compile_and_tail_compaction import (
        test_4_warmup_compile_zero_gen1_recompile,
        test_5_eval_tpu_tail_compaction_bit_exact_and_warmup,
    )


if __name__ == "__main__":
    test_1_critic_mb_step_zero_copy_tv_parity_and_hlo()
    test_2_sweep_and_gae_static_ema_parity_and_hlo()
    test_3_zero_gather_rollout_pack_parity_and_hlo()
    test_4_warmup_compile_zero_gen1_recompile()
    test_5_eval_tpu_tail_compaction_bit_exact_and_warmup()
    test_6_agari_certified_greedy_masking()
    print("\nALL WAVE-8.5 ZERO-COPY TRAINER & EVAL TESTS + TPU V6E HLO AUDITS PASSED!")
