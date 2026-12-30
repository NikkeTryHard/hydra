"""JIT getters for fork packet packing kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
)
from ..eval_tpu import (
    _flat_slice_max_events,
    _flat_slice_start,
    _flat_slices_cache_key,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS,
)
from ..model import ParamsDict, forward_model
from .infer_params import (
    _as_params_dict,
)
from .packets import (
    PackedRolloutGroup,
)
from .raw_unpack_k_views import (
    _flat_raw_k_split_bounds,
    _flat_raw_k_v73_bf16_bounds,
    _unpack_bf16_col16_steps,
    _unpack_desc_bk_from_u32_flat,
)
from .raw_unpack_split import (
    _unpack_flat_slice_actor_u32,
    _unpack_flat_slice_actor_v73_u32,
)
from .raw_views import (
    RolloutInferParams,
    _is_packed_raw_slices,
)


class _JitPackForkGettersMixin:
    def _get_pack_store_raw1_k_fn(
        self, raw1_slices: dict[str, Any], *, keep_priv_extra: bool
    ) -> Any:
        """Donated K-step raw1 unpack + in-place ring store (0 post-rollout pack, 1x unpack)."""
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        wire_v = self._wire_version
        skip_bt = self._skip_belief_targets
        keep_priv = bool(keep_priv_extra)
        key = (
            "pack_store_raw1_k",
            wire_v,
            _flat_slices_cache_key(raw1_slices),
            bool(skip_bt),
            keep_priv,
        )
        fn = self._raw1_ring_store_cache.get(key)
        if fn is not None:
            return fn

        slices_frozen = dict(raw1_slices)
        is_packed = _is_packed_raw_slices(slices_frozen)
        max_ev = _flat_slice_max_events(slices_frozen, wire_v)
        _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices_frozen, Bc)
        has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(
            slices_frozen, Bc
        )
        s_tok_bf = s_tok * 2
        s_priv_bf = s_priv * 2
        s_ext_bf = s_ext * 2
        s_cf_bf = s_cf * 2
        is_pad128 = (not is_packed) and (n_tok_bf == (Bc * 39 * 128))
        s_tile = (_flat_slice_start(slices_frozen, "tok_tile_u32") - s_tail) if is_packed else 0
        s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
        s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
        dbk_key = "desc_bk" if "desc_bk" in slices_frozen else "desc_bk_i8"
        s_dbk = _flat_slice_start(slices_frozen, dbk_key) - s_tail
        s_lc = _flat_slice_start(slices_frozen, "legal_counts") - s_tail
        s_b1 = 0 if skip_bt else (_flat_slice_start(slices_frozen, "b1_cd1_u8") - s_tail)
        s_b2w = 0 if skip_bt else (_flat_slice_start(slices_frozen, "b2_wait_u32") - s_tail)
        s_b2d = 0 if skip_bt else (_flat_slice_start(slices_frozen, "b2_danger_u32") - s_tail)
        s_seat = _flat_slice_start(slices_frozen, "actor_seat") - s_tail

        base_pkts_s = self._pkts_all_packed_out_s if is_packed else self._pkts_all_out_s
        ring_pkts_s = base_pkts_s if keep_priv else base_pkts_s._replace(priv_extra_bf16=None)
        if not has_ext and ring_pkts_s.tok_ext_bf16 is not None:
            ring_pkts_s = ring_pkts_s._replace(tok_ext_bf16=None)
        if not has_cf and ring_pkts_s.cand_feat_bf16 is not None:
            ring_pkts_s = ring_pkts_s._replace(cand_feat_bf16=None)

        @jax.jit(donate_argnums=(0, 1, 2), out_shardings=(ring_pkts_s, None, None, None, None))
        def pack_store_raw1_k_fn(
            pkts_ring: PackedRolloutGroup,
            ch_ring: jax.Array,
            old_ring: jax.Array,
            bf16_k: tuple[jax.Array, ...],
            tail_k: tuple[jax.Array, ...],
            ch_k: tuple[jax.Array, ...],
            old_k: tuple[jax.Array, ...],
            g_idx_d: jax.Array,
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, PackedRolloutGroup, jax.Array]:
            tok_bf: jax.Array | None
            tok_meta_bf: jax.Array | None = None
            if is_packed:
                tok_bf = None
                tok_meta_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, _TOK_META_ROWS, 128)
                        for g in bf16_k
                    ],
                    axis=0,
                ).reshape(B_micro, _TOK_META_ROWS, 128)
            elif is_pad128:
                tok_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, 128)[
                            :, :, :PUBLIC_WIRE_WIDTH
                        ]
                        for g in bf16_k
                    ],
                    axis=0,
                ).reshape(B_micro, 39, PUBLIC_WIRE_WIDTH)
            else:
                tok_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, PUBLIC_WIRE_WIDTH)
                        for g in bf16_k
                    ],
                    axis=0,
                ).reshape(B_micro, 39, PUBLIC_WIRE_WIDTH)

            priv_bf_1 = _unpack_bf16_col16_steps(
                bf16_k, s_priv_bf, n_priv_bf, 1, B_micro, 39, PRIV_EXTRA_COLS
            )
            priv_bf = priv_bf_1[0]
            tok_ext_bf_1: jax.Array | None = (
                _unpack_bf16_col16_steps(
                    bf16_k, s_ext_bf, n_ext_bf, 1, B_micro, 39, TOK_EXT_COLS_V73
                )
                if has_ext
                else None
            )
            tok_ext_bf = tok_ext_bf_1[0] if tok_ext_bf_1 is not None else None
            cand_feat_bf_1: jax.Array | None = (
                _unpack_bf16_col16_steps(
                    bf16_k, s_cf_bf, n_cf_bf, 1, B_micro, 32, CAND_FEAT_COLS_V73
                )
                if has_cf
                else None
            )
            cand_feat_bf = cand_feat_bf_1[0] if cand_feat_bf_1 is not None else None

            tail_stack = jnp.stack(tail_k, axis=0)
            tok_tile_u32: jax.Array | None = (
                tail_stack[:, s_tile : s_tile + Bc * _TOK_TILE_U32_COLS].reshape(
                    B_micro, _TOK_TILE_U32_COLS
                )
                if is_packed
                else None
            )
            events_u32 = tail_stack[:, s_ev : s_ev + Bc * max_ev].reshape(B_micro, max_ev)
            event_lens = lax.bitcast_convert_type(
                tail_stack[:, s_el : s_el + Bc], jnp.int32
            ).reshape(B_micro)
            desc_bk_1 = _unpack_desc_bk_from_u32_flat(
                tail_stack[:, s_dbk : s_dbk + (Bc * 32 * 16) // 4], 1, B_micro
            )
            desc_bk = desc_bk_1[0]
            legal_counts = lax.bitcast_convert_type(
                tail_stack[:, s_lc : s_lc + Bc], jnp.int32
            ).reshape(B_micro)
            actor_seat = lax.bitcast_convert_type(
                tail_stack[:, s_seat : s_seat + Bc], jnp.int32
            ).reshape(B_micro)
            ch_grp = jnp.stack(ch_k, axis=0).reshape(B_micro).astype(jnp.int32)
            old_grp = jnp.stack(old_k, axis=0).reshape(B_micro, 32)

            if skip_bt:
                b1_ring = pkts_ring.b1_cd1_u8
                b2w_ring = pkts_ring.b2_wait_u32
                b2d_ring = pkts_ring.b2_danger_u32
            else:
                b1_grp = lax.bitcast_convert_type(
                    tail_stack[:, s_b1 : s_b1 + Bc * 37], jnp.uint8
                ).reshape(B_micro, 4, 37)
                b2w_grp = tail_stack[:, s_b2w : s_b2w + Bc * 6].reshape(B_micro, 3, 2)
                b2d_grp = tail_stack[:, s_b2d : s_b2d + Bc * 6].reshape(B_micro, 3, 2)
                b1_ring = lax.dynamic_update_slice_in_dim(
                    pkts_ring.b1_cd1_u8, b1_grp[None], g_idx_d, axis=0
                )
                b2w_ring = lax.dynamic_update_slice_in_dim(
                    pkts_ring.b2_wait_u32, b2w_grp[None], g_idx_d, axis=0
                )
                b2d_ring = lax.dynamic_update_slice_in_dim(
                    pkts_ring.b2_danger_u32, b2d_grp[None], g_idx_d, axis=0
                )

            pkts_ring_new = PackedRolloutGroup(
                tok_pub_bf16=(
                    None
                    if (is_packed or pkts_ring.tok_pub_bf16 is None or tok_bf is None)
                    else lax.dynamic_update_slice_in_dim(
                        pkts_ring.tok_pub_bf16, tok_bf[None], g_idx_d, axis=0
                    )
                ),
                priv_extra_bf16=(
                    lax.dynamic_update_slice_in_dim(
                        pkts_ring.priv_extra_bf16, priv_bf_1, g_idx_d, axis=0
                    )
                    if (keep_priv and pkts_ring.priv_extra_bf16 is not None)
                    else None
                ),
                events_u32=lax.dynamic_update_slice_in_dim(
                    pkts_ring.events_u32, events_u32[None], g_idx_d, axis=0
                ),
                event_lens=lax.dynamic_update_slice_in_dim(
                    pkts_ring.event_lens, event_lens[None], g_idx_d, axis=0
                ),
                desc_bk=lax.dynamic_update_slice_in_dim(
                    pkts_ring.desc_bk, desc_bk_1, g_idx_d, axis=0
                ),
                legal_counts=lax.dynamic_update_slice_in_dim(
                    pkts_ring.legal_counts, legal_counts[None], g_idx_d, axis=0
                ),
                b1_cd1_u8=b1_ring,
                b2_wait_u32=b2w_ring,
                b2_danger_u32=b2d_ring,
                actor_seat=lax.dynamic_update_slice_in_dim(
                    pkts_ring.actor_seat, actor_seat[None], g_idx_d, axis=0
                ),
                tok_ext_bf16=(
                    lax.dynamic_update_slice_in_dim(
                        pkts_ring.tok_ext_bf16, tok_ext_bf_1, g_idx_d, axis=0
                    )
                    if (has_ext and pkts_ring.tok_ext_bf16 is not None and tok_ext_bf_1 is not None)
                    else None
                ),
                cand_feat_bf16=(
                    lax.dynamic_update_slice_in_dim(
                        pkts_ring.cand_feat_bf16, cand_feat_bf_1, g_idx_d, axis=0
                    )
                    if (
                        has_cf
                        and pkts_ring.cand_feat_bf16 is not None
                        and cand_feat_bf_1 is not None
                    )
                    else None
                ),
                tok_tile_u32=(
                    lax.dynamic_update_slice_in_dim(
                        pkts_ring.tok_tile_u32, tok_tile_u32[None], g_idx_d, axis=0
                    )
                    if (
                        is_packed
                        and pkts_ring.tok_tile_u32 is not None
                        and tok_tile_u32 is not None
                    )
                    else None
                ),
                tok_meta_bf16=(
                    lax.dynamic_update_slice_in_dim(
                        pkts_ring.tok_meta_bf16, tok_meta_bf[None], g_idx_d, axis=0
                    )
                    if (
                        is_packed
                        and pkts_ring.tok_meta_bf16 is not None
                        and tok_meta_bf is not None
                    )
                    else None
                ),
            )
            ch_ring_new = lax.dynamic_update_slice_in_dim(ch_ring, ch_grp[None], g_idx_d, axis=0)
            old_ring_new = lax.dynamic_update_slice_in_dim(old_ring, old_grp[None], g_idx_d, axis=0)
            z_b1 = jnp.zeros((1, 1, 1), dtype=jnp.uint8)
            z_b2 = jnp.zeros((1, 1, 1), dtype=jnp.uint32)
            pkt_grp_nopriv = PackedRolloutGroup(
                tok_pub_bf16=tok_bf,
                priv_extra_bf16=None,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                b1_cd1_u8=z_b1,
                b2_wait_u32=z_b2,
                b2_danger_u32=z_b2,
                actor_seat=actor_seat,
                tok_ext_bf16=tok_ext_bf,
                cand_feat_bf16=cand_feat_bf,
                tok_tile_u32=tok_tile_u32,
                tok_meta_bf16=tok_meta_bf,
            )
            return pkts_ring_new, ch_ring_new, old_ring_new, pkt_grp_nopriv, priv_bf

        self._raw1_ring_store_cache[key] = pack_store_raw1_k_fn
        return pack_store_raw1_k_fn

    def _get_fork_actor_step_flat_u32_fn(self, slices: dict[str, Any], b_len: int) -> Any:
        """Flat 1D uint32 single-policy greedy fork actor step (1 H2D, 0 XlaLinearize, returns ch_local)."""
        wire_v = self._wire_version
        s_key = (wire_v, _flat_slices_cache_key(slices), int(b_len))
        fn = self._flat_fork_actor_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        BM = int(b_len)
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit
        def fork_actor_step_flat_u32_fn(
            actor_ema: RolloutInferParams | ParamsDict,
            flat_u32: jax.Array,
            ban_rii_lane: jax.Array | None = None,
        ) -> jax.Array:
            tok_p128, ev, el, desc_bk, lcs = _unpack_flat_slice_actor_u32(
                flat_u32, BM, slices_frozen, wire_version=wire_v
            )
            tok_ext, cand_feat = (
                _unpack_flat_slice_actor_v73_u32(flat_u32, BM, slices_frozen)
                if has_tok_ext
                else (None, None)
            )
            out = forward_model(
                _as_params_dict(actor_ema),
                actor_cfg,
                tok_p128,
                tokens_ext_bf16=tok_ext,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            if ban_rii_lane is not None:
                is_rii_cand = (desc_bk[:, :, 1].astype(jnp.int32) == 3) | (
                    desc_bk[:, :, 6].astype(jnp.int32) > 0
                )
                no_rii = valid_bk & (~(ban_rii_lane.astype(jnp.bool_)[:, None] & is_rii_cand))
                eff_mask = jnp.where(jnp.any(no_rii, axis=-1, keepdims=True), no_rii, valid_bk)
            else:
                eff_mask = valid_bk
            masked = jnp.where(eff_mask, out.action_logits, -1.0e30)
            return jnp.argmax(masked, axis=-1).astype(jnp.int32)

        self._flat_fork_actor_jit_cache[s_key] = fork_actor_step_flat_u32_fn
        return fork_actor_step_flat_u32_fn
