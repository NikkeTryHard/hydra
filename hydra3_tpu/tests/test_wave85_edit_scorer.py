"""Wave-8.5 SOL EditScorer Verification Suite: Parity, Race Detection & Mosaic TPU v6e MLIR Audit.

Verifies all 4 MLIR/XProf-proven Wave-8.5 optimizations in `edit_scorer_vmem.py`:
1. Zero `w2d_buf` & 128x less VPU descriptor decoding (`desc_ref [4, 2*n_sb, 128]` -> 3 compact `u32`
   words + `(128, 128)` XLU transpose overlapped with MXU gathers).
2. Zero 32-VREG register spills: ALL Layer-1/Layer-2 SiLU Fwd & Bwd epilogues tiled strictly to
   `(64, 128)`, `dsilu` cached in-place (50% fewer SFU `exp`/`div` ops in Bwd), and `db_mid`
   accumulated in registers (written once per tile).
3. Zero mixed `F32 x BF16` `tpu.matmul` ops (including direct `_pallas` calls with `f32` `w_head_8`).
4. Zero `scf.for` fences in All-K Fwd & Bwd, fused `[N, 2*W] @ [2*W, W]` `tpe` / `dwtpe` / `dtiles`,
   and optimal adaptive `bg=56` (`B >= 256`, 37 tiles at `B=2048`) vs `bg=28` (`B < 256`, 7 tiles at
   `B=180`).

Run strictly on CPU so local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu PYTHONPATH=hydra3_tpu:/home/cachybtw/tmp/pydeps_w8a \\
        python3 -m pytest -s hydra3_tpu/tests/test_wave85_edit_scorer.py
"""

from __future__ import annotations

try:
    from _wave85_edit_scorer_chosen_and_mosaic_mlir import (
        test_chosen_vmem_wave85_parity,
        test_mosaic_tpu_v6e_wave85_mlir_audit,
    )
    from _wave85_edit_scorer_tile_selection_and_all_k_parity import (
        test_adaptive_tile_size_selection,
        test_all_k_vmem_wave85_full_parity,
    )
except ModuleNotFoundError:
    from tests._wave85_edit_scorer_chosen_and_mosaic_mlir import (
        test_chosen_vmem_wave85_parity,
        test_mosaic_tpu_v6e_wave85_mlir_audit,
    )
    from tests._wave85_edit_scorer_tile_selection_and_all_k_parity import (
        test_adaptive_tile_size_selection,
        test_all_k_vmem_wave85_full_parity,
    )


if __name__ == "__main__":
    test_adaptive_tile_size_selection()
    test_all_k_vmem_wave85_full_parity()
    test_chosen_vmem_wave85_parity()
    test_mosaic_tpu_v6e_wave85_mlir_audit()
    print("ALL WAVE-8.5 EDITSCORER SOL PARITY & MOSAIC TPU v6e MLIR TESTS PASSED!")
