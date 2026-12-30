"""Kernel 1 (Wave-7 SOL): Zero-XLU Transposed 2-SB Dual-Head [256,256] MXU Attention + Fused Block-AttnRes + ResAdd.

Wave-7 TPU v6e hardware upgrades over Wave-5/6:
- ZERO XLU Cross-Lane Reductions inside Attention Fwd & Bwd (`54/L -> 0/L`!):
  * Transposes `[128_tok, 128_2h]` -> `[128_2h, 128_tok]` in BF16 (4-cycle v6e XLU!) and computes
    `q_sq`, `k_sq`, `D`, `qdot`, `kdot` along `axis=0` (sublanes) via pure intra-lane VPU `vadd`
    — ZERO `m0`/`m1` masked cross-lane reductions!
  * Computes transposed scores `S_T = k_mat^T @ q_mat` (`[256_key, 256_query]`) so even Softmax
    `max` and `sum` reduce along `axis=0` (sublanes, SplashAttention pattern) — ZERO XLU in Fwd
    AND ZERO XLU in Bwd!
  * Accumulates `dgq_t` / `dgk_t` into tiny `[W, 128]` FP32 VMEM scratch (192 KiB each) for ZERO
    XLU reductions during QK-RMSNorm backward!
- M=256 2-SB Dual-Head `[256, 256] @ [256, 256]` MXU Pairing (eliminates the `M=128` 1-MXU
  weight-load bubble AND K=128 underfill across ALL 8 F+B attention dots -> 2.0-4.0x Attn MXU!):
  * Pairs 2 disjoint 3-game `[128, 128]` superblocks `(sb_a, sb_b)` x 2 heads `(h0, h1)` into
    exact `(M=256, K=256, N=256)` 100%-filled systolic tiles with ZERO wasted output elements in
    `QK^T` and `dP^T`, and independent dual-MXU pairs `(dV || dP^T)` and `(dQ_n || dK_n)`.
  * Never holds a `[128, 256]` (32-VREG) FP32 tensor live: processes `[128, 128]` (`16`-VREG)
    quadrant softmax and `[64, 128]` (`8`-VREG) half-quadrant `dS` -> peak <= 24 VREGs, ZERO spills!
- Zero-Spill `m_sub=256` (`v_ar=32`) AttnRes/RMSNorm with on-demand `s_refs[k]` reload and
  pre-summed `3x128` W=384 chunks (3.0x fewer XLU ops in AttnRes/RMSNorm!).
- Folds the 11-token `117/128` `dy` pad-mask directly INSIDE `_attn3_fused_ar_bwd_pallas`
  (removing the standalone XLA `dy` HBM copy = 810 MB/step saved!).
- Python-unrolled `pair_sb`, `p`, and `W`-chunk loops (no `lax.fori_loop` barriers!) so Mosaic
  TPU LLO software-pipelines VPU + dual-MXU + DMA.
- Zero-duplicate-VMEM `dW` flush (`memory_space=pltpu.HBM` + `pltpu.make_async_copy`).
"""

from __future__ import annotations

import importlib
from typing import Any

_IMPL_NAME = "hydra3_tpu.kernels.arch.v6e.attn_s39"
_impl: Any = None


def _load() -> Any:
    global _impl
    if _impl is None:
        mod = importlib.import_module(_IMPL_NAME)
        _impl = mod
        for name, value in vars(mod).items():
            if not name.startswith("__"):
                globals().setdefault(name, value)
    return _impl


def __getattr__(name: str) -> Any:
    mod = _load()
    try:
        value = getattr(mod, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_load())))
