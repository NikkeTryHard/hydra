"""Gate G3 verification suite for Stage S4 (Zero-Init v7.3) Pallas Mosaic VMEM kernels.

Covers all 3 Track-2 kernels on CPU (`JAX_PLATFORMS=cpu`) under `interpret=True`
(`detect_races=True`) plus full production (`W=512, B=2048`) programmatic VMEM budget
and offline TPU v6e (`TPU v6 lite`) `jax.export` Mosaic MLIR verification:
1. EditScorer B1 (`edit_scorer_vmem.py`): `all_k_sb`, `all_k_7g`, `chosen_sb`, `chosen_7g`
   with `scorer.w_hero_seat`, `scorer.chi_geom_emb` (rows 35..37), and `scorer.w_cand_feat`.
2. Split-Stem B2 (`stem_pack_3g_vmem.py`): Actor (`128+16`) and PrivQ (`128+16+16`)
   with `stem.w_ext` and zero outer HBM concat.
3. Event-GRU B3 (`event_gru_vmem.py`): `T=72` & `T=96` (`384`-row 3-game scatter +
   2-half `(48, 128)` VREG-safe sub-tiling) across `ev_len in {0, 1, 72, 85, 96}`.
"""

from __future__ import annotations

try:
    from _s4_v73_kernels_common import time
    from _s4_v73_kernels_edit_scorer_all4_parity import (
        test_b1_edit_scorer_v73_all4_kernels_parity_and_zero_init,
    )
    from _s4_v73_kernels_split_stem_and_event_gru import (
        test_b2_split_stem_v73_actor_and_privq_parity_and_zero_init,
        test_b3_event_gru_t96_parity_and_zero_pad_invariance,
    )
    from _s4_v73_kernels_vmem_budget_and_mosaic_export import (
        test_production_vmem_budgets_and_offline_mosaic_tpu_v6e_export,
    )
except ModuleNotFoundError:
    from tests._s4_v73_kernels_common import time
    from tests._s4_v73_kernels_edit_scorer_all4_parity import (
        test_b1_edit_scorer_v73_all4_kernels_parity_and_zero_init,
    )
    from tests._s4_v73_kernels_split_stem_and_event_gru import (
        test_b2_split_stem_v73_actor_and_privq_parity_and_zero_init,
        test_b3_event_gru_t96_parity_and_zero_pad_invariance,
    )
    from tests._s4_v73_kernels_vmem_budget_and_mosaic_export import (
        test_production_vmem_budgets_and_offline_mosaic_tpu_v6e_export,
    )


if __name__ == "__main__":
    t_all = time.perf_counter()
    for _fn in (
        test_b1_edit_scorer_v73_all4_kernels_parity_and_zero_init,
        test_b2_split_stem_v73_actor_and_privq_parity_and_zero_init,
        test_b3_event_gru_t96_parity_and_zero_pad_invariance,
        test_production_vmem_budgets_and_offline_mosaic_tpu_v6e_export,
    ):
        t0 = time.perf_counter()
        _fn()
        print(f"  -> {_fn.__name__} done in {time.perf_counter() - t0:.2f}s")
    print(
        f"\nALL STAGE S4 (v7.3) PALLAS VMEM KERNEL TESTS PASSED in {time.perf_counter() - t_all:.2f}s!"
    )
