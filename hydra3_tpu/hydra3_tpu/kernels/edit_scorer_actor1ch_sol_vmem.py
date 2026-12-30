"""Wave-149B TPU v6e SOL VMEM Actor 1-Ch EditScorer (`-41..49 ms/gen`, 0% math change).

Dedicated fast path for `5m_clean` / v7.2 1-channel scalar Actor (`has_v73=False`,
`use_q_rank4=False`, `use_actor_q_pub=False`, `fp32_matmul=False`, `n_sb % 8 == 0`):
1. `K=16` split (`lo: k=0..15`, `hi: k=16..31`) + SMEM `@pl.when(has_hi != 0)`: halves
   XLU transposes (`24 -> 12`), VPU expand, and Layer-2 work on ~91% of tiles.
2. Folds all 35 `shared_35` rows into the 37 already-dead zero rows of `t0 [256, W]`
   (`11` in `tpe_left[117..127]`, `24` in `tpe_right[34..38, 73..77, 112..125]`): deletes
   `a_sh` (FWD & BWD), `dsh` (BWD), and `msh_buf` completely (`-31.74 GF pad256/mb`).
3. `[W, n_cand_half]` Layer-2 layout + lane-local VPU `w_out` head & 1-ch HBM output:
   deletes `3.1%`-fill `head`/`dwhead`/`dh2` MXU matmuls (`-25.98 GF`) and `h2`/`dsilu_v` VMEM.
4. Training-only `_fwd` saves `(h1_lo_t, dsilu_a_lo)` (`33.8 MB` at `B=2048`): eliminates
   100% of Phase-1 FWD remat on `lo` in BWD (`0` extra HBM on rollout/pipe primal).
"""

from __future__ import annotations

from hydra3_tpu.kernels.arch.v6e.edit_scorer import _SOL_ALIASES, _SOL_ALL, _SOL_MODULES
from hydra3_tpu.kernels.arch.v6e.edit_scorer._facade import make_facade

__all__ = list(_SOL_ALL)

make_facade(globals(), modules=_SOL_MODULES, aliases=_SOL_ALIASES)
