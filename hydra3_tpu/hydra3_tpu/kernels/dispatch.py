"""Clean hardware-gated kernel dispatch for Tier-1 (XLA), Tier-1.5, and Tier-2 Pallas TPU."""

from __future__ import annotations

from typing import Any

from ..config import KernelBackend, build_edge_type_39x39
from .attn_s39_packed import (
    make_attn_s39_packed_op,
    make_attn_s39_prepacked_op,
    pack_games_6_3d,
    unpack_games_6_3d,
)
from .attnres_fused import make_attnres_fused_op
from .event_gru_vmem import make_event_gru_vmem_op
from .ffn_selremat import make_ffn_selremat_op
from .rollout_mega_6l import make_rollout_mega_6l_op


def make_kernel_ops(
    backend: KernelBackend,
    *,
    interpret: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (train_kernel_ops, rollout_kernel_ops) for the requested tier.

    - "xla"    : Pure JAX/XLA Tier-1 baseline.
    - "tier15" : Kernel 3 (FFN SelRemat) + Kernel 1 (6-Game S=39 Attn SelRemat,
                 pre-packed zero-copy backbone) + Kernel 3C (Zero-Stack Block-AttnRes)
                 for training; Kernel 3B (6-Layer Vertical VMEM Rollout Mega) for inference.
    - "tier2"  : Tier-1.5 + Kernel 2 (VMEM-Pinned 72-Step Chunked Event-GRU).
    """
    if backend == "xla":
        return {}, {}
    edge_np = build_edge_type_39x39()
    train_ops: dict[str, Any] = {
        "ffn_swiglu": make_ffn_selremat_op(interpret=interpret),
        "attn_s39": make_attn_s39_packed_op(edge_np, interpret=interpret),
        "attn_s39_prepacked": make_attn_s39_prepacked_op(edge_np, interpret=interpret),
        "pack_games_6": pack_games_6_3d,
        "unpack_games_6": unpack_games_6_3d,
        "attnres": make_attnres_fused_op(interpret=interpret),
    }
    rollout_ops: dict[str, Any] = {
        "rollout_mega_6l": make_rollout_mega_6l_op(edge_np, interpret=interpret),
    }
    if backend == "tier2":
        gru_op = make_event_gru_vmem_op(interpret=interpret)
        train_ops["event_gru_recurrence"] = gru_op
        rollout_ops["event_gru_recurrence"] = gru_op
    elif backend != "tier15":
        raise ValueError(f"Unknown kernel backend: {backend!r}")
    return train_ops, rollout_ops
