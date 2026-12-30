"""Wave-144C TPU Training Pipeline SOL parity & unit tests (fast CPU JAX, <15s).

Verifies all 3 Wave-144C zero-math-change SOL optimizations:
  1. Async `_tv_worker` (`_FastSerialWorker`) offload for `capture_uniform_direct` +
     `commit_terminals`: FIFO ordering, exception propagation, cohort-locked zero-race
     barrier, and exact 0-bit parity vs synchronous capture (standard + multi-utility + E2E).
  2. Lean `raw1_selfplay` stripping dead `b1/b2` slabs (`-196 B/lane`, `-51.4 MB/gen`):
     slice bounds across wire v6/v7/v8, `actor_seat` preservation, negative safety guard,
     and E2E pure self-play 0-bit parity.
  3. Wider `K_pipe` (`HYDRA3_PIPE_K=4/8` with `T % K_pipe == 0` & `B_pipe <= 2048` guard) +
     post-rollout compacted `actor_ema` for league runs (`eff_opp_frac >= 0.15`): routing
     matrix, compact vs rollout `pipe_actor_ema` parity, wider `K_pipe` parity, and rare
     compaction-overflow full-scan (`post_actor_ema_groups=-1`) fallback parity.
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_w144c_boot import _REPO_ROOT, _TPU_EXT_DIR
from tests._h3_w144c_common import (
    _ASSETS_DIR,
    Any,
    Hydra3TpuTrainer,
    Iterator,
    TerminalVerifiedRing,
    V72ModelConfig,
    V72RlConfig,
    _FastSerialWorker,
    _flat_raw_k_split_bounds,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _make_lean_raw1_slices,
    contextlib,
    crit_slab_out_shardings,
    init_model_params,
    jax,
    jnp,
    make_initial_train_state,
    mext,
    np,
    os,
    tempfile,
    time,
    unpack_tok_pub_packed_jax,
)
from tests._wave144c_trainer_async_tv_worker_and_raw1_slices import (
    _env_override,
    _FinalTickTerminalPoolProxy,
    _make_pool,
    _max_tree_abs_diff,
    _ReadOnlyRaw1PoolProxy,
    _reset_trainer_gen_state,
    _tiny_cfgs,
    test_1_async_tv_worker_ordering_exceptions_and_parity,
    test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity,
)
from tests._wave144c_trainer_pipe_k_ema_and_tv_min_fill import (
    test_3_pipe_k_and_league_post_rollout_compacted_actor_ema,
    test_4_tv_min_fill_transition_gen_and_post_rollout_exception_drain,
    test_5_wave147e_donated_raw1_ring_format_and_warmup,
)
from tests._wave144c_trainer_preshuffled_tv_ring import (
    test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling,
)

__all__ = [
    "_ASSETS_DIR",
    "_REPO_ROOT",
    "_TPU_EXT_DIR",
    "Any",
    "Hydra3TpuTrainer",
    "Iterator",
    "Path",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_FastSerialWorker",
    "_FinalTickTerminalPoolProxy",
    "_ReadOnlyRaw1PoolProxy",
    "_env_override",
    "_flat_raw_k_split_bounds",
    "_flat_slice_span",
    "_flat_slice_start",
    "_flat_total_words",
    "_make_lean_raw1_slices",
    "_make_pool",
    "_max_tree_abs_diff",
    "_reset_trainer_gen_state",
    "_tiny_cfgs",
    "contextlib",
    "crit_slab_out_shardings",
    "init_model_params",
    "jax",
    "jnp",
    "main",
    "make_initial_train_state",
    "mext",
    "np",
    "os",
    "sys",
    "tempfile",
    "test_1_async_tv_worker_ordering_exceptions_and_parity",
    "test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity",
    "test_3_pipe_k_and_league_post_rollout_compacted_actor_ema",
    "test_4_tv_min_fill_transition_gen_and_post_rollout_exception_drain",
    "test_5_wave147e_donated_raw1_ring_format_and_warmup",
    "test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling",
    "time",
    "unpack_tok_pub_packed_jax",
]


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_1_async_tv_worker_ordering_exceptions_and_parity,
        test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity,
        test_3_pipe_k_and_league_post_rollout_compacted_actor_ema,
        test_4_tv_min_fill_transition_gen_and_post_rollout_exception_drain,
        test_5_wave147e_donated_raw1_ring_format_and_warmup,
        test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling,
    ):
        ts = time.perf_counter()
        fn()
        print(f"  -> {fn.__name__} took {time.perf_counter() - ts:.2f}s")
    print(f"ALL WAVE-144C + WAVE-147E TRAINER SOL TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
