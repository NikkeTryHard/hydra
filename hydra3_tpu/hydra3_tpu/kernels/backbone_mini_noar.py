"""Dedicated `depth in (4, 6), enable_attn_res=False` Vertical Pallas VMEM Training Backbone.

Physically separated from `backbone_vert_train.py` (`D=6, enable_attn_res=True`) so legacy `14m`/`21m`
kernels remain 100% untouched while Mini / `fast*` (`enable_attn_res=False`) models get a dedicated,
zero-AttnRes vertical Pallas VMEM training kernel:
- Supports `cfg.depth in (4, 6)` and any even head count `H` with `head_dim == 64`
  (`W = H * 64`, `W % 128 == 0`, `F % 128 == 0`, `F >= W`), including full 2-slot VPU || MXU
  pipelined Attention BWD for `H=4` (`n_pairs == 2`), `H=6` (`n_pairs == 3`), and `H=8`
  (`n_pairs == 4`).
- Plain pre-norm residual math (100% gradient parity with XLA `model.py` when `enable_attn_res=False`):
  `h = h + attn(rmsnorm(h, g_pa))`, `h = h + ffn(rmsnorm(h, g_pf))`, and on the last stage
  `out = rmsnorm(h, final_norm.gamma)`.
- Zero AttnRes overhead: no `qar_t_all`/`qar_mat_all` weight leaves or gradient accumulators,
  no `r0/r4/r8` history stack, no `xin_t`/`logits_cache`/`rstd_cache` scratch, and only ONE
  streaming gradient tensor (`dh`) passed between adjacent backward stages.
- For `5m_clean` (`D=6, W=256, F=512, H=4`, `n_sb >= 8`):
  - Default fast path (`HYDRA3_MINI_NOAR_DUAL512_BWD=1`, `HYDRA3_FWD_DUAL1024=1`):
    * `1x6L` Phase-Shifted (`ATTN(A) || FFN(B)`) FWD with 1-pair attention scratch, 2-half
      `(64, 128)` online softmax + hoisted `bht_r` + direct LSE write (zero `lse_list`), fused
      `_mxu_wo`/`_mxu_wdn` residual-add + next-RMSNorm Pass-1, and `(32, 128)` SwiGLU/gate:
      - Dual-1024 (`sb_c=8, m_c=1024, m_tile=2048 = 16` SBs, `56.19 MiB` explicit VMEM `<= 60 MiB`)
        when `HYDRA3_FWD_DUAL1024=1` and `n_sb >= 16` and `n_sb % 16 == 0` (`B=2048 -> 688` SBs),
        writing split-half `[n_tiles_fwd, 2, 12, W, 512]` / `[n_tiles_fwd, 2, W, 512]` /
        `[n_tiles_fwd, 2, 6, 4, H_pad, 128]` that zero-copy reshape directly into `2x3L` BWD.
      - Improved Dual-512 (`sb_c=4, m_c=512, m_tile=1024 = 8` SBs, `33.75 MiB` explicit VMEM) for
        `n_sb % 16 != 0` or `HYDRA3_FWD_DUAL1024=0`.
    * `2x3L` Dual-512 ping-pong BWD (`43.38 MiB` peak explicit VMEM on S1, `42.19 MiB` on S0):
      base-pointer-disjoint Cohort A (`512A`) || Cohort B (`512B`) VPU || MXU interleaving across
      FFN BWD, 2-pair Attention BWD, and 4/5 cross-layer bridges with zero-copy `BlockSpec` reads
      from `1x6L` FWD outputs.
  - Instant A/B overrides via env vars or kwargs (`dual512_bwd`, `fwd_stage_depth`,
    `bwd_stage_depth`, `fwd_dual1024`):
    * `HYDRA3_FWD_DUAL1024=0`: force improved Dual-512 `1x6L` FWD (`33.75 MiB`).
    * `HYDRA3_MINI_NOAR_DUAL512_BWD=0`: original `3x2L` FWD + `3x2L` Single-512 BWD baseline.
    * `HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH=6`: `1x6L` Dual-512 BWD (`68.69 MiB` explicit VMEM).
    * `HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH=2`: `3x2L` Dual-512 BWD (`34.94 MiB` explicit VMEM).
    * `HYDRA3_MINI_NOAR_FWD_STAGE_DEPTH=3`: `2x3L` Dual-512 FWD (`20.94 MiB` explicit VMEM).
- All other shapes (`4m`, `4m_nogru`, `6m`, `fast12m`, and `n_sb < 8`) seamlessly use the existing
  `n_stages = depth // 2` Dual-512 FWD + zero-copy Single-512 (`grid=(n_tiles, 2)`) BWD path.
"""

from __future__ import annotations

from .arch.v6e.backbone._facade import setup as _setup

_setup(
    __name__,
    (
        "mini_common",
        "mini_fwd_helpers",
        "mini_fwd_single",
        "mini_fwd_dual1024",
        "mini_fwd_dispatch",
        "mini_bwd_attn",
        "mini_bwd_ffn",
        "mini_bwd_kernel2l",
        "mini_bwd_stage",
        "mini_bwd_dual512",
        "mini_bwd_dual512_kernel",
        "mini_ops",
        "mini_public",
    ),
    [
        "StackedMiniNoArBackboneWeights",
        "backbone_mini_noar",
        "backbone_mini_noar_prestacked",
        "backbone_mini_noar_prestacked_sb",
        "estimate_mini_noar_vmem_mib",
        "make_backbone_mini_noar_op",
        "pack_mini_backbone_train_weights",
        "unpack_mini_backbone_train_grads",
    ],
)
