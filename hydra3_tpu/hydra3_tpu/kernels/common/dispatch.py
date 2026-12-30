"""Clean hardware-gated kernel dispatch for Tier-1 (XLA), Tier-1.5, and Tier-2 Wave-8 Pallas TPU."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from ...config import KernelBackend, build_edge_type_39x39, build_edge_type_39x39_directed


@dataclass(frozen=True)
class KernelOps:
    """Typed view of active Pallas Mosaic TPU kernel operators."""

    backbone_vert_fn: Callable[..., Any] | None = None
    attn3_fused_ar: Callable[..., Any] | None = None
    ffn_fused_ar: Callable[..., Any] | None = None
    attnres: Callable[..., Any] | None = None
    rollout_mega_6l: Callable[..., Any] | None = None
    event_gru_fused: Callable[..., Any] | None = None
    event_gru_tb: Callable[..., Any] | None = None
    event_gru_recurrence: Callable[..., Any] | None = None
    edit_scorer_all_k: Callable[..., Any] | None = None
    edit_scorer_chosen: Callable[..., Any] | None = None
    edit_scorer_gather: Callable[..., Any] | None = None
    stem_pack_3g: Callable[..., Any] | None = None
    stem_pack_3g_packed: Callable[..., Any] | None = None
    event_gru_stem_packed: Callable[..., Any] | None = None
    use_tiled_enc_sb: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.backbone_vert_fn is not None:
            out["backbone_vert_train"] = self.backbone_vert_fn
            out["backbone_vert_fn"] = self.backbone_vert_fn
        if self.attn3_fused_ar is not None:
            out["attn3_fused_ar"] = self.attn3_fused_ar
        if self.ffn_fused_ar is not None:
            out["ffn_fused_ar"] = self.ffn_fused_ar
        if self.attnres is not None:
            out["attnres"] = self.attnres
        if self.rollout_mega_6l is not None:
            out["rollout_mega_6l"] = self.rollout_mega_6l
        if self.event_gru_fused is not None:
            out["event_gru_fused"] = self.event_gru_fused
        if self.event_gru_tb is not None:
            out["event_gru_tb"] = self.event_gru_tb
        if self.event_gru_recurrence is not None:
            out["event_gru_recurrence"] = self.event_gru_recurrence
        if self.edit_scorer_all_k is not None:
            out["edit_scorer_all_k"] = self.edit_scorer_all_k
        if self.edit_scorer_chosen is not None:
            out["edit_scorer_chosen"] = self.edit_scorer_chosen
        if self.edit_scorer_gather is not None:
            out["edit_scorer_gather"] = self.edit_scorer_gather
        if self.stem_pack_3g is not None:
            out["stem_pack_3g"] = self.stem_pack_3g
        if self.stem_pack_3g_packed is not None:
            out["stem_pack_3g_packed"] = self.stem_pack_3g_packed
        if self.event_gru_stem_packed is not None:
            out["event_gru_stem_packed"] = self.event_gru_stem_packed
        if self.use_tiled_enc_sb:
            out["use_tiled_enc_sb"] = True
        return out


def make_kernel_ops(
    backend: KernelBackend,
    *,
    interpret: bool = False,
    directed_graph_bias: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (train_kernel_ops, rollout_kernel_ops) for the requested tier.

    - "xla"    : Pure JAX/XLA Tier-1 baseline.
    - "tier15" : Wave-7 Zero-XLU 2-SB Dual-Head 2x3L Vertical Training Backbone
                 (`backbone_vert_train` / `backbone_vert_fn`) + per-layer Wave-7 Zero-XLU
                 fused Block-AttnRes Attention (`attn3_fused_ar`) & Zero-Spill SwiGLU
                 SelRemat (`ffn_fused_ar`) + K3C `attnres` + legacy standalone ops;
                 Kernel 3B (Wave-7 Zero-XLU 2-SB 6-Layer Vertical VMEM Rollout Mega with
                 `.pack_weights`) for inference.
    - "tier2"  : Tier-1.5 + Kernel 2 (Wave-8 paired 3-game Dual-MXU Event-GRU `event_gru_fused`
                 + `event_gru_tb` + legacy `event_gru_recurrence`) + Wave-8 Option-A 7-Game-Packed
                 VMEM Pallas EditScorer (`edit_scorer_all_k` / `edit_scorer_chosen`; opt-in legacy
                 fallback via `HYDRA3_TPU_LEGACY_EDIT_SC=1`).
    """
    if backend == "xla":
        return {}, {}
    if backend not in ("tier15", "tier2"):
        raise ValueError(f"Unknown kernel backend: {backend!r}")

    from ..attn_s39_packed import (
        make_attn3_fused_ar_op,
        make_attn_s39_packed_op,
        make_attn_s39_prepacked_op,
        pack_games_3_3d,
        pack_games_6_3d,
        unpack_games_3_3d,
        unpack_games_6_3d,
    )
    from ..attnres_fused import make_attnres_fused_op
    from ..backbone_vert_train import make_backbone_vert_train_op
    from ..ffn_selremat import make_ffn_fused_ar_op, make_ffn_selremat_op
    from ..rollout_mega_6l import make_rollout_mega_6l_op

    edge_np = build_edge_type_39x39_directed() if directed_graph_bias else build_edge_type_39x39()
    vert_op = make_backbone_vert_train_op(edge_np, interpret=interpret)
    train_ops: dict[str, Any] = {
        # Wave-8 Rank 1: 2x3L vertical multi-layer training backbone (m_tile=512, vmem_limit=92 MiB)
        "backbone_vert_train": vert_op,
        "backbone_vert_fn": vert_op,
        # Wave-7 Rank 1: Zero-XLU 2-SB Dual-Head fused per-layer training kernels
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
        "_interpret": bool(interpret),
    }
    rollout_ops: dict[str, Any] = {
        "rollout_mega_6l": make_rollout_mega_6l_op(edge_np, interpret=interpret),
        "_interpret": bool(interpret),
    }
    if backend == "tier2":
        from ..event_gru_vmem import (
            make_event_gru_fused_vmem_op,
            make_event_gru_vmem_op,
            make_event_gru_vmem_tb_op,
        )

        gru_fused_op = make_event_gru_fused_vmem_op(interpret=interpret)
        gru_tb_op = make_event_gru_vmem_tb_op(interpret=interpret)
        gru_op = make_event_gru_vmem_op(interpret=interpret)
        train_ops["event_gru_fused"] = gru_fused_op
        rollout_ops["event_gru_fused"] = gru_fused_op
        train_ops["event_gru_tb"] = gru_tb_op
        rollout_ops["event_gru_tb"] = gru_tb_op
        train_ops["event_gru_recurrence"] = gru_op
        rollout_ops["event_gru_recurrence"] = gru_op
        if os.environ.get("HYDRA3_TPU_LEGACY_EDIT_SC", "0") == "1":
            from ..edit_scorer_sc import make_edit_scorer_ops

            es_ops = make_edit_scorer_ops(compact_mult=16)
        else:
            from ..edit_scorer_vmem import make_edit_scorer_vmem_ops

            es_ops = make_edit_scorer_vmem_ops(interpret=interpret)
        train_ops.update(es_ops)
        rollout_ops.update(es_ops)
        use_tiled_enc_sb = os.environ.get("HYDRA3_TPU_NO_TILED_ENC_SB", "0") != "1"
        train_ops["use_tiled_enc_sb"] = use_tiled_enc_sb
        rollout_ops["use_tiled_enc_sb"] = use_tiled_enc_sb
        if os.environ.get("HYDRA3_TPU_NO_STEM_PACK_3G", "0") != "1":
            try:
                from .. import stem_pack_3g_vmem as _stem_mod
            except ImportError:
                _stem_mod = None
            if _stem_mod is not None:
                stem_fn = getattr(_stem_mod, "stem_pack_3g_vmem", None)
                if stem_fn is not None:
                    stem_op = partial(stem_fn, interpret=interpret)
                    train_ops["stem_pack_3g"] = stem_op
                    rollout_ops["stem_pack_3g"] = stem_op
            if os.environ.get("HYDRA3_TPU_NO_STEM_PACK_3G_PACKED", "0") != "1":
                try:
                    from .. import stem_pack_3g_packed_vmem as _stem_packed_mod
                except ImportError:
                    _stem_packed_mod = None
                if _stem_packed_mod is not None:
                    stem_packed_fn = getattr(_stem_packed_mod, "stem_pack_3g_packed_vmem", None)
                    if stem_packed_fn is not None:
                        stem_packed_op = partial(stem_packed_fn, interpret=interpret)
                        train_ops["stem_pack_3g_packed"] = stem_packed_op
                        rollout_ops["stem_pack_3g_packed"] = stem_packed_op
            if os.environ.get("HYDRA3_TPU_NO_EVENT_GRU_STEM_PACKED", "0") != "1":
                try:
                    from .. import event_gru_stem_packed_vmem as _eg_stem_mod
                except ImportError:
                    _eg_stem_mod = None
                if _eg_stem_mod is not None:
                    eg_stem_fn = getattr(_eg_stem_mod, "event_gru_stem_packed_vmem", None)
                    if eg_stem_fn is not None:
                        eg_stem_op = partial(eg_stem_fn, interpret=interpret)
                        train_ops["event_gru_stem_packed"] = eg_stem_op
                        rollout_ops["event_gru_stem_packed"] = eg_stem_op
    return train_ops, rollout_ops
