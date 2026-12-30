"""Standalone unit tests for Frontier Unlock #2 Part 1 (4-seat QBoost model & 24-ch VMEM kernel).

Verifies:
1. Zero-init invariant: `init_model_params(..., enable_qboost_4seat=True)` produces identically
   zero `q_opp_rank4_logits`, exact uniform `[0.25, 0.25, 0.25, 0.25]` softmax, action-invariant
   `q4_rel[..., 1:4]`, and identically zero `E[Q - V_exp]` across opponent seats (v6 & v7.3).
2. Non-zero random weights parity: XLA `edit_scorer_forward` vs Pallas `interpret=True`
   `edit_scorer_all_k_vmem` (both 7-game `encoded` and zero-copy 6-game `enc_sb`, plus
   `edit_scorer_all_k_qboost4_vmem`) across `wire_version=6` and `wire_version=7` and
   `tiny (W=128)`, `14m (W=384)`, and `21m (W=512)` dims, exact illegal-slot zero masking,
   and exact invariance of `action_logits`/`q_rank4_logits` vs `enable_qboost_4seat=False`.
3. `reprice_q4_rel_from_rank4` analytical math verification against FP64 NumPy softmax dot
   products for PL120 `[1.0, 0.6, 0.0, -1.2]`, Tenhou 7d `[90, 45, 0, -135]`, and mean-rank
   weights, checking canonical `[..., 3, 4]` and flat `[..., 12]` layouts, channel order,
   `valid_mask`, per-lane weights, and numerical stability.
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_qb4_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_qb4_common import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    ParamsDict,
    V72ModelConfig,
    _bf16,
    _f32,
    edit_scorer_all_k_qboost4_vmem,
    edit_scorer_all_k_vmem,
    edit_scorer_forward,
    forward_model,
    init_model_params,
    jax,
    jnp,
    lax,
    make_edit_scorer_vmem_ops,
    np,
    os,
    payoff_vector,
    reprice_q4_rel_from_rank4,
    time,
)
from tests._qboost4_model_xla_pallas_and_reprice_rank4 import (
    test_nonzero_xla_vs_pallas_parity,
    test_reprice_q4_rel_from_rank4_math,
)
from tests._qboost4_model_zero_init_and_helpers import (
    _make_privq_cfg,
    _make_rich_candidates,
    _make_scorer_params_nonzero,
    _max_abs,
    _pack_enc_3g_sb,
    test_zero_init_invariant,
)

__all__ = [
    "CAND_FEAT_COLS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "ParamsDict",
    "Path",
    "V72ModelConfig",
    "_bf16",
    "_f32",
    "_make_privq_cfg",
    "_make_rich_candidates",
    "_make_scorer_params_nonzero",
    "_max_abs",
    "_pack_enc_3g_sb",
    "edit_scorer_all_k_qboost4_vmem",
    "edit_scorer_all_k_vmem",
    "edit_scorer_forward",
    "forward_model",
    "init_model_params",
    "jax",
    "jnp",
    "lax",
    "main",
    "make_edit_scorer_vmem_ops",
    "np",
    "os",
    "payoff_vector",
    "reprice_q4_rel_from_rank4",
    "sys",
    "test_nonzero_xla_vs_pallas_parity",
    "test_reprice_q4_rel_from_rank4_math",
    "test_zero_init_invariant",
    "time",
]


def main() -> None:
    test_zero_init_invariant()
    test_nonzero_xla_vs_pallas_parity()
    test_reprice_q4_rel_from_rank4_math()
    print("[ALL PASS] test_qboost4_model")


if __name__ == "__main__":
    main()
