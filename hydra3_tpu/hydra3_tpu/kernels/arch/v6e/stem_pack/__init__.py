"""v6e (92 MiB VMEM) packed 3-game stem Pallas kernel package."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN, V72ModelConfig

from .common import (
    PACKED_FEAT_LUT_ROWS,
    PACKED_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    unpack_tok_pub_packed_jax,
)
from .packed_op import (
    _select_sb_per_tile,
    _stem_pack_3g_packed_op,
    estimate_stem_pack_3g_packed_vmem_mib,
)


def _as_u16_tokens(x: jax.Array) -> jax.Array:
    """Zero-copy view of BF16/U16 tokens as `uint16` for zero-cost `custom_vjp` boundary."""
    if x.dtype == jnp.uint16:
        return x
    bf = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    return lax.bitcast_convert_type(bf, jnp.uint16)


def stem_pack_3g_packed_vmem(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    tok_tile_u32: jax.Array,  # [B, 384] uint32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16/u16
    eg_proj_40: jax.Array | None = None,  # [B_pad, 40, W] or [B, 39, W] bf16
    *,
    tokens_priv_extra_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 or None
    tokens_ext_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 or None
    s3_zero_suited_green: bool = False,
    align_sb: int | None = None,
    bg_override: int | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, int, int]:
    """Fused VMEM `TokPubPacked` Unpack + Split-Stem + Event-GRU Add + RMSNorm + 3-game SB Pack."""
    B, n_tile_cols = tok_tile_u32.shape
    assert n_tile_cols == TOK_TILE_U32_COLS, (
        f"Expected tok_tile_u32 shape [B, {TOK_TILE_U32_COLS}], got {tok_tile_u32.shape}"
    )
    assert tok_meta_bf16.shape == (B, TOK_META_ROWS, 128), (
        f"Expected tok_meta_bf16 shape {(B, TOK_META_ROWS, 128)}, got {tok_meta_bf16.shape}"
    )
    W = cfg.width
    assert W % 128 == 0, f"Width W={W} must be divisible by 128"
    stem_w = params["stem.w"]
    pos_emb = params["stem.pos_emb"]
    gamma = params["stem.gamma"]
    assert stem_w.shape[0] == W and pos_emb.shape == (SEQ_LEN, W) and gamma.shape == (W,)

    if tokens_priv_extra_bf16 is not None:
        assert tokens_priv_extra_bf16.shape[0] == B and tokens_priv_extra_bf16.shape[1] == SEQ_LEN
        k_priv = tokens_priv_extra_bf16.shape[2]
        k_pub = stem_w.shape[1] - k_priv
        assert k_pub <= 128, f"k_pub={k_pub} > 128"
        priv_u16 = _as_u16_tokens(tokens_priv_extra_bf16)
    else:
        k_priv = 0
        k_pub = stem_w.shape[1]
        assert k_pub <= 128, f"k_pub={k_pub} > 128"
        priv_u16 = None

    if tokens_ext_bf16 is not None and ("stem.w_ext" in params):
        assert tokens_ext_bf16.shape[0] == B and tokens_ext_bf16.shape[1] == SEQ_LEN
        k_ext = tokens_ext_bf16.shape[2]
        w_ext = params["stem.w_ext"]
        assert w_ext.shape == (W, k_ext), f"stem.w_ext shape {w_ext.shape} != {(W, k_ext)}"
        ext_u16 = _as_u16_tokens(tokens_ext_bf16)
    else:
        k_ext = 0
        w_ext = None
        ext_u16 = None

    has_eg = eg_proj_40 is not None
    S_eg = 0
    if has_eg:
        assert eg_proj_40 is not None
        assert (
            eg_proj_40.shape[0] >= B
            and eg_proj_40.shape[1] in (SEQ_LEN, 40)
            and eg_proj_40.shape[2] == W
        )
        S_eg = int(eg_proj_40.shape[1])

    tok_tile_u32_c = tok_tile_u32.astype(jnp.uint32)
    tok_meta_u16 = _as_u16_tokens(tok_meta_bf16)
    align_eff = (8 if B >= 24 else (4 if B >= 12 else 2)) if align_sb is None else int(align_sb)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_eff - 1) // align_eff) * align_eff

    sb_fwd = _select_sb_per_tile(
        B=B,
        n_sb=n_sb,
        W=W,
        has_eg=has_eg,
        S_eg=S_eg,
        has_priv=priv_u16 is not None,
        k_priv=k_priv,
        has_ext=ext_u16 is not None,
        k_ext=k_ext,
        is_bwd=False,
        bg_override=bg_override,
    )
    sb_bwd = _select_sb_per_tile(
        B=B,
        n_sb=n_sb,
        W=W,
        has_eg=has_eg,
        S_eg=S_eg,
        has_priv=priv_u16 is not None,
        k_priv=k_priv,
        has_ext=ext_u16 is not None,
        k_ext=k_ext,
        is_bwd=True,
        bg_override=bg_override,
    )

    r0_sb = _stem_pack_3g_packed_op(
        stem_w,
        pos_emb,
        gamma,
        eg_proj_40,
        w_ext,
        tok_tile_u32_c,
        tok_meta_u16,
        priv_u16,
        ext_u16,
        n_sb,
        sb_fwd,
        sb_bwd,
        W,
        k_pub,
        k_priv,
        k_ext,
        float(cfg.rms_eps),
        bool(s3_zero_suited_green),
        bool(interpret),
        lp_scheduler,
    )
    return r0_sb, n_sb, B


stem_pack_3g_packed_vmem_op = stem_pack_3g_packed_vmem


__all__ = [
    "PACKED_FEAT_LUT_ROWS",
    "PACKED_LUT_ROWS",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "estimate_stem_pack_3g_packed_vmem_mib",
    "stem_pack_3g_packed_vmem",
    "stem_pack_3g_packed_vmem_op",
    "unpack_tok_pub_packed_jax",
]
