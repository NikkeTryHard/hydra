"""Wave-28B Phase-2A RL Lossless Throughput-Maxer pure-CPU parity tests.

Verifies all 4 bit-exact optimizations in `hydra3_tpu/trainer.py`:
1. Dynamic `_ema_compact_groups` sizing from `_league_eff_opp_frac` (zero overflow at
   Phase-2A `0.70,0.10,0.05,0.15` -> `eff_opp_frac=0.1625`, safe guards on tiny `n_groups`).
2. Dead `b1_cd1` / `b2_wait` / `b2_danger` host staging & H2D skip (`51.4 MB/gen`) when
   `b1_weight == 0 and b2_weight == 0` with bit-identical actor/critic updates.
3. Cyclic GC guard disabling GC throughout the rollout tick loop and always restoring
   original GC state (enabled or disabled) even on exception.
4. Async staggered per-group (`K`) pipelined `privq_ema` + `actor_kl_ref` sweep matching
   post-rollout sweep bit-for-bit on `v_state`, `ema_logp`, GAE advantages, and updated weights.
"""

from __future__ import annotations

try:
    from _wave28_rl_perf_common import (
        CAND_FEAT_COLS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        TOK_EXT_COLS_V73,
        _align128,
        _build_ema_compact_indices,
        _build_raw_k_slot_views,
        _compute_ema_compact_groups,
        _flat_raw_k_split_bounds,
        _make_lean_raw_k_slices,
        _make_part_slices,
        _make_raw_k_slices,
        _MockFlatRawKPool,
        _suspend_cyclic_gc,
        _tiny_cfgs,
        _unpack_flat_raw_k_split_bf16,
    )
    from _wave28_rl_perf_ema_compact_and_gc_guard import (
        test_1_ema_compact_groups_sizing_and_zero_overflow,
        test_2_dead_belief_staging_skip_and_bit_exact_updates,
        test_3_gc_guard_disables_during_rollout_and_restores_on_exception,
    )
    from _wave28_rl_perf_pipelined_group_sweep import (
        test_4_pipelined_per_group_sweep_bit_exact_parity,
    )
except ModuleNotFoundError:
    from tests._wave28_rl_perf_common import (
        CAND_FEAT_COLS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        TOK_EXT_COLS_V73,
        _align128,
        _build_ema_compact_indices,
        _build_raw_k_slot_views,
        _compute_ema_compact_groups,
        _flat_raw_k_split_bounds,
        _make_lean_raw_k_slices,
        _make_part_slices,
        _make_raw_k_slices,
        _MockFlatRawKPool,
        _suspend_cyclic_gc,
        _tiny_cfgs,
        _unpack_flat_raw_k_split_bf16,
    )
    from tests._wave28_rl_perf_ema_compact_and_gc_guard import (
        test_1_ema_compact_groups_sizing_and_zero_overflow,
        test_2_dead_belief_staging_skip_and_bit_exact_updates,
        test_3_gc_guard_disables_during_rollout_and_restores_on_exception,
    )
    from tests._wave28_rl_perf_pipelined_group_sweep import (
        test_4_pipelined_per_group_sweep_bit_exact_parity,
    )

__all__ = [
    "CAND_FEAT_COLS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "TOK_EXT_COLS_V73",
    "_MockFlatRawKPool",
    "_align128",
    "_build_ema_compact_indices",
    "_build_raw_k_slot_views",
    "_compute_ema_compact_groups",
    "_flat_raw_k_split_bounds",
    "_make_lean_raw_k_slices",
    "_make_part_slices",
    "_make_raw_k_slices",
    "_suspend_cyclic_gc",
    "_tiny_cfgs",
    "_unpack_flat_raw_k_split_bf16",
    "test_1_ema_compact_groups_sizing_and_zero_overflow",
    "test_2_dead_belief_staging_skip_and_bit_exact_updates",
    "test_3_gc_guard_disables_during_rollout_and_restores_on_exception",
    "test_4_pipelined_per_group_sweep_bit_exact_parity",
]


def main() -> None:
    test_1_ema_compact_groups_sizing_and_zero_overflow()
    print("[PASS] test_1_ema_compact_groups_sizing_and_zero_overflow")
    test_2_dead_belief_staging_skip_and_bit_exact_updates()
    print("[PASS] test_2_dead_belief_staging_skip_and_bit_exact_updates")
    test_3_gc_guard_disables_during_rollout_and_restores_on_exception()
    print("[PASS] test_3_gc_guard_disables_during_rollout_and_restores_on_exception")
    test_4_pipelined_per_group_sweep_bit_exact_parity()
    print("[PASS] test_4_pipelined_per_group_sweep_bit_exact_parity")
    print("ALL WAVE-28B RL PERF PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
