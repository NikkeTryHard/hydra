"""Wave-52B Python/TPU SOL bit-exact parity tests (fast CPU JAX, <10s, zero Pallas compile).

Verifies all 5 Wave-52B bit-exact optimizations:
  (a) K_pipe=4 vs K_pipe=16 micro-chunk pipelined sweep split-and-concat exact parity (0.00e+00),
      plus post-rollout pipe enqueue ordering, 6 host micro-timers, & warmup_compile lowering.
  (b) compact_partition_sizes(128, 0.1625) == (120, 48) Dual-512 tile alignment + overflow fallback.
  (c) 1-opp fast-path active slot detection vs np.unique across n_frz in {0, 1, 64, 128}
      and cached _is_cpu_device / _put_one / _put_tuple isolation.
  (d) Per-chunk pre-unpartitioned both_lp vs legacy 2,048-buffer stack_and_pack exact 0.00e+00 parity.
  (e) Decoupled _stage_worker + _raw_h2d_exec 2-slot double-buffer isolation under artificial H2D delay.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

from tests._wave52_sol_jax_utils import (
    PUBLIC_WIRE_WIDTH,
    Any,
    Hydra3TpuTrainer,
    V72RlConfig,
    _choose_n_sub_6g_all_k,
    _make_raw_k_slices,
    _MockFlatRawKPool,
    _put_one,
    jax,
    jnp,
    np,
    time,
)
from tests._wave52_sol_kpipe_parity import (
    _fast_cfgs,
    _fill_raw_k_slab,
    _StampedFlatRawKPool,
    test_a_k_pipe_4_vs_16_bit_exact_parity,
)
from tests._wave52_sol_parity_compact_partition_and_staging import (
    _LegacyFlatPoolProxy,
    test_b_compact_partition_sizes_120_and_overflow_fallback,
    test_c_one_opp_fast_path_and_is_cpu_cache,
    test_d_chunked_unpart_both_lp_bit_exact_parity,
    test_e_double_buffer_staging_slot_isolation,
)
from tests._wave52_sol_parity_config_and_kernel_utils import (
    PRIV_EXTRA_COLS,
    TerminalVerifiedRing,
    V72ModelConfig,
    _choose_fused_bt,
    _make_lean_raw_k_slices,
    _make_part_slices,
    _put_tuple,
    compact_partition_sizes,
    init_model_params,
)
from tests._wave52_sol_parity_cpp_fused_pack_and_tv import (
    test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity,
)
from tests._wave52_sol_parity_trainer_utils import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    _active_opp_slots_tick,
    _build_raw_k_slot_views,
    _flat_raw_k_split_bounds,
    _is_cpu_device,
    _put_raw_step,
    make_initial_train_state,
)

__all__ = [
    "CAND_FEAT_COLS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "TOK_EXT_COLS_V73",
    "Any",
    "Hydra3TpuTrainer",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "_LegacyFlatPoolProxy",
    "_MockFlatRawKPool",
    "_StampedFlatRawKPool",
    "_active_opp_slots_tick",
    "_build_raw_k_slot_views",
    "_choose_fused_bt",
    "_choose_n_sub_6g_all_k",
    "_fast_cfgs",
    "_fill_raw_k_slab",
    "_flat_raw_k_split_bounds",
    "_is_cpu_device",
    "_make_lean_raw_k_slices",
    "_make_part_slices",
    "_make_raw_k_slices",
    "_put_one",
    "_put_raw_step",
    "_put_tuple",
    "compact_partition_sizes",
    "init_model_params",
    "jax",
    "jnp",
    "main",
    "make_initial_train_state",
    "np",
    "os",
    "test_a_k_pipe_4_vs_16_bit_exact_parity",
    "test_b_compact_partition_sizes_120_and_overflow_fallback",
    "test_c_one_opp_fast_path_and_is_cpu_cache",
    "test_d_chunked_unpart_both_lp_bit_exact_parity",
    "test_e_double_buffer_staging_slot_isolation",
    "test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity",
    "time",
]


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_a_k_pipe_4_vs_16_bit_exact_parity,
        test_b_compact_partition_sizes_120_and_overflow_fallback,
        test_c_one_opp_fast_path_and_is_cpu_cache,
        test_d_chunked_unpart_both_lp_bit_exact_parity,
        test_e_double_buffer_staging_slot_isolation,
        test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity,
    ):
        ts = time.perf_counter()
        fn()
        print(f"  -> {fn.__name__} took {time.perf_counter() - ts:.2f}s")
    print(f"ALL WAVE-52B/53A SOL PARITY TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
