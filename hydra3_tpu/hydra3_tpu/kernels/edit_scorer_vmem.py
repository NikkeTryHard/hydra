"""Wave-8.5 SOL: 7-Game-Packed VMEM Pallas EditScorer for TPU v6e-1 Trillium.

Upgrades Wave-8 Rank 2 (`edit_scorer_vmem.py`) to close all 4 MLIR/XProf-proven bottlenecks:
1. Eliminates `2.0 MiB` `w2d_buf` & `128x` redundant bitmask decoding: decodes ALL candidates ONCE
   directly on compact `desc_ref [4, 2*n_sb, 128]` into 3 compact `u32` words (`fb`, `cnt_pack`,
   `idx_pack` -> `12-24 KiB` VMEM), expanding each sub-block via proven `(128, 128)` XLU transpose
   overlapped with MXU gathers.
2. Eradicates ALL 32-VREG register spills: sub-tiles every Layer-1 / Layer-2 SiLU Fwd & Bwd
   epilogue strictly to `(64, 128)` (`8` VREGs -> peak `<= 20` VREGs) and accumulates `db_mid` in
   registers (written once per tile instead of `12-24x` VMEM RMW).
3. Enforces pure native BF16 MXU matmuls everywhere (explicit `mat_dtype` cast on `whead_ref` and
   all weight inputs -> zero mixed `F32 x BF16` `tpu.matmul`).
4. Removes ALL `scf.for` (`lax.fori_loop`) fences in All-K Fwd & Bwd (Python-unrolled software-
   pipelined sub-blocks for full VPU/XLU || MXU overlap), fuses `w_tp` + `w_te` into a single
   `[2*W, W]` (`[768, 384]`, 100% MXU-width-aligned) projection for Fwd, `dwtpe`, and ONE-GEMM
   `dtiles`, and adapts tile size `bg = 56` (`n_sb = 8`) for `B >= 256` vs `bg = 28` (`n_sb = 4`)
   for `B < 256` (`37` tiles at `B = 2048` with `1.2%` padding, halving all `dW` VMEM RMWs).
"""

from __future__ import annotations

from hydra3_tpu.kernels.arch.v6e.edit_scorer import _ES_ALIASES, _ES_ALL, _ES_MODULES
from hydra3_tpu.kernels.arch.v6e.edit_scorer._facade import make_facade

__all__ = list(_ES_ALL)

make_facade(globals(), modules=_ES_MODULES, aliases=_ES_ALIASES)
