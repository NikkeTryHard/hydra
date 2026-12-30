"""Wave-144B / Wave-147D unit, parity, early-exit, length-sort & TPU v6e Mosaic/VMEM tests.

Verifies:
1. Tile selection, `_CACHED_FUSED_OPS` cache-key isolation across `HYDRA3_EVENT_GRU_DUAL256` and
   `HYDRA3_EVENT_GRU_SORT_LENS` `1 <-> 0` toggles (without clearing the cache), and factory-time
   `dual256`/`sort_lens` pinning across rollout/train/search shapes, preserving `_choose_bt <= 256`
   and the `W=512, T=96` VMEM lock.
2. Exact VMEM budgets & offline `TPU v6 lite` Mosaic MLIR lowering (zero scatter, zero mixed
   F32xBF16 matmul, zero illegal i1 ops, `B=2048, W=256, T=72` FWD `-19.06 MiB` VMEM drop
   `43.18 -> 24.12 MiB` rollout / `52.18 -> 33.12 MiB` train, BWD `<= 52 MiB / 92 MiB`).
3. Numerical FWD + BWD parity across `tile_max_len in {0, 1, 17, 72}` and `B in {256, 512}`:
   - Part A standalone time-major GRU (`make_event_gru_vmem_tb_op`: `dX`, `dW`, `db` vs pure-JAX scan)
   - Part B fused Event-GRU (`event_gru_fused_vmem`: all 10 standard + 12 `retro_residual` param grads
     vs `model.event_gru_forward`), including exact `0.0` output/grads at `tile_max_len == 0` and
     Dual-256 vs Single-256 bit-exact FWD toggle equivalence without clearing `_CACHED_FUSED_OPS`.
4. Wave-147D intra-Event-GRU local length sort + direct indexed HBM DMA + `t_chunks` scatter skip
   on `B=1024` (`n_b=2`) across empty (`0`), short (`1..24`), medium (`25..48`), and full (`49..72`)
   skewed Mahjong `event_lens`, verifying `0.0` (`0-ULP`) FWD parity, `<= 1e-5` BWD `dW/db` parity,
   and `0` races under `detect_races=True`.

Set `WAVE144B_DETECT_RACES=1` to force `detect_races=True` in Tests 3-4 as well, and
`WAVE144B_FULL_CPU=1` to include extra `B=256`/`max_len=72`/`retro_residual`/`retro_event_pool` sweeps.
"""

from __future__ import annotations

try:
    from _wave144b_event_gru_dual256_common import time
    from _wave144b_event_gru_dual256_tb_fwd_bwd_and_hbm_sort import (
        test_3_tb_gru_fwd_bwd_parity_early_exit_and_dual256,
        test_4_fused_event_gru_dual256_and_early_exit_parity,
        test_5_wave147d_local_length_sort_indexed_hbm_and_tchunks_skip,
    )
    from _wave144b_event_gru_dual256_tile_selection_and_vmem import (
        test_1_tile_selection_and_env_toggle,
        test_2_vmem_budget_and_tpu_v6e_mosaic_lowering,
    )
except ModuleNotFoundError:
    from tests._wave144b_event_gru_dual256_common import time
    from tests._wave144b_event_gru_dual256_tb_fwd_bwd_and_hbm_sort import (
        test_3_tb_gru_fwd_bwd_parity_early_exit_and_dual256,
        test_4_fused_event_gru_dual256_and_early_exit_parity,
        test_5_wave147d_local_length_sort_indexed_hbm_and_tchunks_skip,
    )
    from tests._wave144b_event_gru_dual256_tile_selection_and_vmem import (
        test_1_tile_selection_and_env_toggle,
        test_2_vmem_budget_and_tpu_v6e_mosaic_lowering,
    )


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_1_tile_selection_and_env_toggle()
    test_2_vmem_budget_and_tpu_v6e_mosaic_lowering()
    test_3_tb_gru_fwd_bwd_parity_early_exit_and_dual256()
    test_4_fused_event_gru_dual256_and_early_exit_parity()
    test_5_wave147d_local_length_sort_indexed_hbm_and_tchunks_skip()
    print(f"\n[ALL PASS] test_wave144b_event_gru_dual256 ({time.perf_counter() - t0:.2f}s)")
