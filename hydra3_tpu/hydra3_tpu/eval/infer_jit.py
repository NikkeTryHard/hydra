"""JIT dual-greedy rollout step builders for H2H eval."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..config import V72ModelConfig, wire_has_tok_ext
from ..model import ParamsDict, forward_model
from .weight_pack import (
    _EVAL_JIT_CACHE,
    EvalInferParams,
    _flat_slices_cache_key,
    _rkops_cache_key,
    _select_greedy_with_opt_agari_cert,
    eval_infer_params_to_dict,
    unpack_flat_part_u32,
    unpack_flat_part_v73_u32,
)


def _get_dual_greedy_step_part_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    b_maj: int,
    b_min: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Wave-8 host-partitioned dual greedy step (ZERO lax.cond, ZERO argsort, ZERO TPU gather_fusion)."""
    B = int(batch_size)
    BM = int(b_maj)
    BN = int(b_min)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    key: tuple[Any, ...] = (
        "part",
        maj_cfg,
        B,
        BM,
        BN,
        maj_ops_key,
        platform,
        cert_maj,
        cert_min,
    )
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj

    @jax.jit
    def _dual_greedy_step_part(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok_pad128_u16: jax.Array,
        maj_ev: jax.Array,
        maj_el: jax.Array,
        maj_desc_bk: jax.Array,
        maj_lcs: jax.Array,
        min_tok_pad128_u16: jax.Array,
        min_ev: jax.Array,
        min_el: jax.Array,
        min_desc_bk: jax.Array,
        min_lcs: jax.Array,
        inv_slot: jax.Array,
        use_minor_u8: jax.Array,
    ) -> jax.Array:
        ma_logits = forward_model(
            major_p,
            maj_cfg,
            maj_tok_pad128_u16,
            events_u32=maj_ev,
            event_lens=maj_el,
            desc_bk=maj_desc_bk,
            legal_counts=maj_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            min_cfg,
            min_tok_pad128_u16,
            events_u32=min_ev,
            event_lens=min_el,
            desc_bk=min_desc_bk,
            legal_counts=min_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        ch_maj = _select_greedy_with_opt_agari_cert(
            ma_logits, maj_desc_bk, maj_lcs, maj_tok_pad128_u16, apply_cert=cert_maj
        )
        ch_min = _select_greedy_with_opt_agari_cert(
            mi_logits, min_desc_bk, min_lcs, min_tok_pad128_u16, apply_cert=cert_min
        )
        both_ch = jnp.concatenate([ch_maj, ch_min], axis=0)
        comb_slot = jnp.where(
            use_minor_u8 != 0,
            inv_slot.astype(jnp.int32) + jnp.int32(BM),
            inv_slot.astype(jnp.int32),
        )
        return both_ch[comb_slot]

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_part
    return _dual_greedy_step_part


def _get_dual_greedy_step_part_packed_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    b_maj: int,
    b_min: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    concat_pair: bool = False,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Wave-8.5 packed-metadata dual greedy step (cuts `device_put` arrays from 12 -> 7 or 4!).

    Packs all 6 tiny 1D int32 vectors (`maj_el, maj_lcs, min_el, min_lcs, inv_slot, use_minor`)
    into ONE contiguous `meta_i32 [2*BM + 2*BN + 2*B]` buffer. When `concat_pair=True` (tail
    bucket), `maj` and `min` tensors are concatenated along axis 0 (`[BM+BN, ...]`) so each step
    issues ONLY 4 `device_put` calls (`-67%` Python/PJRT dispatch overhead!).
    """
    B = int(batch_size)
    BM = int(b_maj)
    BN = int(b_min)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    mode = "part_packed_cat" if concat_pair else "part_packed"
    key: tuple[Any, ...] = (
        mode,
        maj_cfg,
        B,
        BM,
        BN,
        maj_ops_key,
        platform,
        cert_maj,
        cert_min,
    )
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj
    o_maj_lc = BM
    o_min_el = 2 * BM
    o_min_lc = 2 * BM + BN
    o_inv = 2 * BM + 2 * BN
    o_use = o_inv + B

    def _run_dual(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok: jax.Array,
        maj_ev: jax.Array,
        maj_desc: jax.Array,
        min_tok: jax.Array,
        min_ev: jax.Array,
        min_desc: jax.Array,
        meta_i32: jax.Array,
    ) -> jax.Array:
        maj_el = meta_i32[0:o_maj_lc]
        maj_lcs = meta_i32[o_maj_lc:o_min_el]
        min_el = meta_i32[o_min_el:o_min_lc]
        min_lcs = meta_i32[o_min_lc:o_inv]
        inv_slot = meta_i32[o_inv:o_use]
        use_minor = meta_i32[o_use : o_use + B]

        ma_logits = forward_model(
            major_p,
            maj_cfg,
            maj_tok,
            events_u32=maj_ev,
            event_lens=maj_el,
            desc_bk=maj_desc,
            legal_counts=maj_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            min_cfg,
            min_tok,
            events_u32=min_ev,
            event_lens=min_el,
            desc_bk=min_desc,
            legal_counts=min_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        ch_maj = _select_greedy_with_opt_agari_cert(
            ma_logits, maj_desc, maj_lcs, maj_tok, apply_cert=cert_maj
        )
        ch_min = _select_greedy_with_opt_agari_cert(
            mi_logits, min_desc, min_lcs, min_tok, apply_cert=cert_min
        )
        both_ch = jnp.concatenate([ch_maj, ch_min], axis=0)
        comb_slot = jnp.where(use_minor != 0, inv_slot + jnp.int32(BM), inv_slot)
        return both_ch[comb_slot]

    if concat_pair:

        @jax.jit
        def _dual_greedy_step_tail_packed(
            major_p: ParamsDict,
            minor_p: ParamsDict,
            both_tok_pad128_u16: jax.Array,
            both_ev: jax.Array,
            both_desc_bk: jax.Array,
            meta_i32: jax.Array,
        ) -> jax.Array:
            return _run_dual(
                major_p,
                minor_p,
                both_tok_pad128_u16[:BM],
                both_ev[:BM],
                both_desc_bk[:BM],
                both_tok_pad128_u16[BM:],
                both_ev[BM:],
                both_desc_bk[BM:],
                meta_i32,
            )

        _EVAL_JIT_CACHE[key] = _dual_greedy_step_tail_packed
        return _dual_greedy_step_tail_packed

    @jax.jit
    def _dual_greedy_step_part_packed(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok_pad128_u16: jax.Array,
        maj_ev: jax.Array,
        maj_desc_bk: jax.Array,
        min_tok_pad128_u16: jax.Array,
        min_ev: jax.Array,
        min_desc_bk: jax.Array,
        meta_i32: jax.Array,
    ) -> jax.Array:
        return _run_dual(
            major_p,
            minor_p,
            maj_tok_pad128_u16,
            maj_ev,
            maj_desc_bk,
            min_tok_pad128_u16,
            min_ev,
            min_desc_bk,
            meta_i32,
        )

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_part_packed
    return _dual_greedy_step_part_packed


def _get_dual_greedy_step_flat_u32_fn(
    actor_cfg: V72ModelConfig,
    b_maj: int,
    b_min: int,
    slices: dict[str, Any],
    rkops: dict[str, Any],
    platform: str,
    *,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Wave-8.5C Flat 1D uint32 + Slim EvalInferParams dual greedy step (1 H2D, 1 D2H!).

    Accepts ONE flat 1D `uint32` vector (`flat_u32`) + two slim `EvalInferParams` NamedTuples
    (34 leaves each vs 127-leaf dicts), unpacks via `unpack_flat_part_u32` (zero PJRT 2D/3D CPU
    transposes!), and returns ONE concatenated `[b_maj + b_min]` int32 action vector
    `[maj_act | min_act]` for a single tiny D2H transfer per step (~2.4 KiB full / ~0.6 KiB tail).
    """
    BM = int(b_maj)
    BN = int(b_min)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    slices_frozen = dict(slices)
    key: tuple[Any, ...] = (
        "flat_u32",
        maj_cfg,
        BM,
        BN,
        _flat_slices_cache_key(slices_frozen),
        maj_ops_key,
        platform,
        cert_maj,
        cert_min,
    )
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj
    pool_wire_v = max(int(maj_cfg.wire_version), int(min_cfg.wire_version))

    @jax.jit
    def _dual_greedy_step_flat_u32(
        major_inf: EvalInferParams,
        minor_inf: EvalInferParams,
        flat_u32: jax.Array,
    ) -> jax.Array:
        (
            maj_tok,
            maj_ev,
            maj_el,
            maj_desc,
            maj_lc,
            min_tok,
            min_ev,
            min_el,
            min_desc,
            min_lc,
        ) = unpack_flat_part_u32(flat_u32, BM, BN, slices_frozen, wire_version=pool_wire_v)
        maj_ext, min_ext, maj_cf, min_cf = (
            unpack_flat_part_v73_u32(flat_u32, BM, BN, slices_frozen)
            if wire_has_tok_ext(pool_wire_v)
            else (None, None, None, None)
        )
        major_p = eval_infer_params_to_dict(major_inf)
        minor_p = eval_infer_params_to_dict(minor_inf)

        ma_logits = forward_model(
            major_p,
            maj_cfg,
            maj_tok,
            tokens_ext_bf16=maj_ext if maj_cfg.has_tok_ext else None,
            events_u32=(
                maj_ev[:, : maj_cfg.max_events] if maj_ev.shape[1] != maj_cfg.max_events else maj_ev
            ),
            event_lens=maj_el,
            desc_bk=maj_desc,
            cand_feat_bf16=maj_cf if maj_cfg.has_cand_feat else None,
            legal_counts=maj_lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            min_cfg,
            min_tok,
            tokens_ext_bf16=min_ext if min_cfg.has_tok_ext else None,
            events_u32=(
                min_ev[:, : min_cfg.max_events] if min_ev.shape[1] != min_cfg.max_events else min_ev
            ),
            event_lens=min_el,
            desc_bk=min_desc,
            cand_feat_bf16=min_cf if min_cfg.has_cand_feat else None,
            legal_counts=min_lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        ch_maj = _select_greedy_with_opt_agari_cert(
            ma_logits, maj_desc, maj_lc, maj_tok, apply_cert=cert_maj
        )
        ch_min = _select_greedy_with_opt_agari_cert(
            mi_logits, min_desc, min_lc, min_tok, apply_cert=cert_min
        )
        return jnp.concatenate([ch_maj, ch_min], axis=0)

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_flat_u32
    return _dual_greedy_step_flat_u32


def _get_dual_greedy_step_full_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    use_desc_bk: bool,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Lazy full-batch dual greedy fallback (rare `<3e-7` host-partition overflow or small `B < 64`)."""
    B = int(batch_size)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    mode = "full_bk" if use_desc_bk else "full_legacy"
    key: tuple[Any, ...] = (mode, maj_cfg, B, maj_ops_key, platform, cert_maj, cert_min)
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj

    if use_desc_bk:

        @jax.jit
        def _dual_greedy_step_full_bk(
            major_p: ParamsDict,
            minor_p: ParamsDict,
            tok_pad128_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc_bk: jax.Array,
            lcs: jax.Array,
            use_minor: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            ma_o = forward_model(
                major_p,
                maj_cfg,
                tok_pad128_u16,
                tokens_ext_bf16=tok_ext_u16 if maj_cfg.has_tok_ext else None,
                events_u32=(
                    ev[:, : maj_cfg.max_events] if ev.shape[1] != maj_cfg.max_events else ev
                ),
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_u16 if maj_cfg.has_cand_feat else None,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=rkops_maj,
            )
            mi_o = forward_model(
                minor_p,
                min_cfg,
                tok_pad128_u16,
                tokens_ext_bf16=tok_ext_u16 if min_cfg.has_tok_ext else None,
                events_u32=(
                    ev[:, : min_cfg.max_events] if ev.shape[1] != min_cfg.max_events else ev
                ),
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_u16 if min_cfg.has_cand_feat else None,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=rkops_min,
            )
            assert ma_o.action_logits is not None and mi_o.action_logits is not None
            if cert_maj or cert_min:
                ch_maj = _select_greedy_with_opt_agari_cert(
                    ma_o.action_logits, desc_bk, lcs, tok_pad128_u16, apply_cert=cert_maj
                )
                ch_min = _select_greedy_with_opt_agari_cert(
                    mi_o.action_logits, desc_bk, lcs, tok_pad128_u16, apply_cert=cert_min
                )
                return jnp.where(use_minor, ch_min, ch_maj)
            logits = jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            return jnp.argmax(jnp.where(valid_bk, logits, -1.0e30), axis=-1).astype(jnp.int32)

        _EVAL_JIT_CACHE[key] = _dual_greedy_step_full_bk
        return _dual_greedy_step_full_bk

    @jax.jit
    def _dual_greedy_step_full_legacy(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        desc: jax.Array,
        gid: jax.Array,
        offs: jax.Array,
        lcs: jax.Array,
        use_minor: jax.Array,
    ) -> jax.Array:
        ma_o = forward_model(
            major_p,
            maj_cfg,
            tok_u16,
            events_u32=ev[:, : maj_cfg.max_events] if ev.shape[1] != maj_cfg.max_events else ev,
            event_lens=el,
            desc_i8=desc,
            cand_game_id=gid,
            cand_offsets=offs,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        )
        mi_o = forward_model(
            minor_p,
            min_cfg,
            tok_u16,
            events_u32=ev[:, : min_cfg.max_events] if ev.shape[1] != min_cfg.max_events else ev,
            event_lens=el,
            desc_i8=desc,
            cand_game_id=gid,
            cand_offsets=offs,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        )
        assert ma_o.action_logits is not None and mi_o.action_logits is not None
        if cert_maj or cert_min:
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            flat_idx = jnp.minimum(offs.astype(jnp.int32)[:, None] + slot_k, desc.shape[0] - 1)
            desc_bk_leg = desc[flat_idx]
            ch_maj = _select_greedy_with_opt_agari_cert(
                ma_o.action_logits, desc_bk_leg, lcs, tok_u16, apply_cert=cert_maj
            )
            ch_min = _select_greedy_with_opt_agari_cert(
                mi_o.action_logits, desc_bk_leg, lcs, tok_u16, apply_cert=cert_min
            )
            return jnp.where(use_minor, ch_min, ch_maj)
        logits = jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
        return jnp.argmax(jnp.where(valid_bk, logits, -1.0e30), axis=-1).astype(jnp.int32)

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_full_legacy
    return _dual_greedy_step_full_legacy
