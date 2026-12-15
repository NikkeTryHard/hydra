"""Clean hardware-gated kernel dispatch for Tier-1 (XLA), Tier-1.5, and Tier-2 Wave-5/6 Pallas TPU."""

from __future__ import annotations

from typing import Any

from ..config import KernelBackend, build_edge_type_39x39
from .attn_s39_packed import (
    make_attn3_fused_ar_op,
    make_attn_s39_packed_op,
    make_attn_s39_prepacked_op,
    pack_games_3_3d,
    pack_games_6_3d,
    unpack_games_3_3d,
    unpack_games_6_3d,
)
from .attnres_fused import make_attnres_fused_op
from .event_gru_vmem import make_event_gru_vmem_op, make_event_gru_vmem_tb_op
from .ffn_selremat import make_ffn_fused_ar_op, make_ffn_selremat_op
from .rollout_mega_6l import make_rollout_mega_6l_op


def make_kernel_ops(
    backend: KernelBackend,
    *,
    interpret: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (train_kernel_ops, rollout_kernel_ops) for the requested tier.

    - "xla"    : Pure JAX/XLA Tier-1 baseline.
    - "tier15" : Wave-5/6 fused Block-AttnRes + 3-game Dual-Head Attention (`attn3_fused_ar`)
                 + fused Block-AttnRes + SwiGLU SelRemat (`ffn_fused_ar`) + K3C `attnres`
                 (for `sub_fin`) + legacy standalone ops for backwards compatibility;
                 Kernel 3B (3-game Dual-Head 6-Layer Vertical VMEM Rollout Mega with
                 `.pack_weights`) for inference.
    - "tier2"  : Tier-1.5 + Kernel 2 (VMEM-Pinned Native Time-Major 72-Step Chunked Event-GRU
                 `event_gru_tb` + legacy `event_gru_recurrence`).
    """
    if backend == "xla":
        return {}, {}
    edge_np = build_edge_type_39x39()
    train_ops: dict[str, Any] = {
        # Wave-5/6 SOL fused training kernels
        "attn3_fused_ar": make_attn3_fused_ar_op(edge_np, interpret=interpret),
        "ffn_fused_ar": make_ffn_fused_ar_op(interpret=interpret),
        "pack_games_3": pack_games_3_3d,
        "unpack_games_3": unpack_games_3_3d,
        "attnres": make_attnres_fused_op(interpret=interpret),
        # Legacy backwards-compatible standalone operators
        "ffn_swiglu": make_ffn_selremat_op(interpret=interpret),
        "attn_s39": make_attn_s39_packed_op(edge_np, interpret=interpret),
        "attn_s39_prepacked": make_attn_s39_prepacked_op(edge_np, interpret=interpret),
        "pack_games_6": pack_games_6_3d,
        "unpack_games_6": unpack_games_6_3d,
    }
    rollout_ops: dict[str, Any] = {
        "rollout_mega_6l": make_rollout_mega_6l_op(edge_np, interpret=interpret),
    }
    if backend == "tier2":
        gru_tb_op = make_event_gru_vmem_tb_op(interpret=interpret)
        gru_op = make_event_gru_vmem_op(interpret=interpret)
        train_ops["event_gru_tb"] = gru_tb_op
        rollout_ops["event_gru_tb"] = gru_tb_op
        train_ops["event_gru_recurrence"] = gru_op
        rollout_ops["event_gru_recurrence"] = gru_op
    elif backend != "tier15":
        raise ValueError(f"Unknown kernel backend: {backend!r}")
    return train_ops, rollout_ops
