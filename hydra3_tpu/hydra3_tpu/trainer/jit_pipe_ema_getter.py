"""JIT getter for pipelined actor EMA kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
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
from .packets import (
    PackedRolloutGroup,
    RolloutRawStep,
    _pkt_tokens_args,
)
from .raw_unpack_k import (
    _unpack_one_flat_raw_k_split_bf16,
    _unpack_one_flat_raw_k_u32,
)
from .raw_unpack_k_views import (
    _flat_raw_k_split_bounds,
    _flat_raw_k_v73_bf16_bounds,
)
from .raw_views import (
    _is_packed_raw_slices,
)


class _JitPipeEmaGetterMixin:
    def _get_pipe_actor_ema_group_fn(
        self, mode: str, slices: dict[str, Any] | None = None, *, k_pipe: int | None = None
    ) -> Any:
        """Single-group `actor_kl_ref` forward JIT overlapped asynchronously behind rollout."""
        wire_v = self._wire_version
        K_eff = self.pack_steps if k_pipe is None else int(k_pipe)
        s_key = (
            "pipe_actor_ema",
            mode,
            wire_v,
            K_eff,
            _flat_slices_cache_key(slices) if slices is not None else None,
        )
        fn = self._pipe_sweep_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        skip_q_pub_kw = self._skip_q_pub_kw
        Bc = self.rl_cfg.batch_per_cohort
        B_micro = K_eff * Bc
        slices_frozen = dict(slices) if slices is not None else {}

        def _eval_actor_ema_one(
            actor_ema: ParamsDict,
            tok_bf: jax.Array | None,
            tok_ext_bf: jax.Array | None,
            cand_feat_bf: jax.Array | None,
            events_u32: jax.Array,
            event_lens: jax.Array,
            desc_bk: jax.Array | None,
            legal_counts: jax.Array,
            hero_m: jax.Array,
            *,
            tokens_packed: tuple[jax.Array, jax.Array] | None = None,
            desc_u32: jax.Array | None = None,
        ) -> jax.Array:
            a_out = forward_model(
                actor_ema,
                actor_cfg,
                tok_bf,
                tokens_packed=tokens_packed,
                tokens_ext_bf16=tok_ext_bf,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=desc_bk,
                desc_u32=desc_u32,
                cand_feat_bf16=cand_feat_bf,
                legal_counts=legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert a_out.action_logits is not None
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            lc_i32 = legal_counts.astype(jnp.int32)
            valid_bk = slot_k < lc_i32[:, None]
            active_b = (lc_i32 >= 2) & hero_m.astype(jnp.bool_)
            ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
            lp = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
            return jnp.where(active_b[:, None], lp, 0.0)

        if mode == "flat_split_bf16":

            @jax.jit
            def _pipe_actor_split_fn(
                actor_ema: ParamsDict,
                bf16_g: jax.Array,
                tail_g: jax.Array,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_item, _, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, _ = (
                    _unpack_one_flat_raw_k_split_bf16(
                        bf16_g,
                        tail_g,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        need_priv=False,
                        need_actor=True,
                    )
                )
                assert desc_bk is not None and lc is not None
                is_pk_item = isinstance(tok_item, tuple)
                return _eval_actor_ema_one(
                    actor_ema,
                    None if is_pk_item else tok_item,
                    tok_ext_bf,
                    cand_feat_bf,
                    ev,
                    el,
                    desc_bk,
                    lc,
                    hero_m,
                    tokens_packed=tok_item if is_pk_item else None,
                )

            fn = _pipe_actor_split_fn
        elif mode == "flat_u32":

            @jax.jit
            def _pipe_actor_u32_fn(
                actor_ema: ParamsDict,
                raw_g: jax.Array,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_item, _, tok_ext_bf, cand_feat_bf, ev, el, desc_bk, lc, _ = (
                    _unpack_one_flat_raw_k_u32(
                        raw_g,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        need_priv=False,
                        need_actor=True,
                    )
                )
                assert desc_bk is not None and lc is not None
                is_pk_item = isinstance(tok_item, tuple)
                return _eval_actor_ema_one(
                    actor_ema,
                    None if is_pk_item else tok_item,
                    tok_ext_bf,
                    cand_feat_bf,
                    ev,
                    el,
                    desc_bk,
                    lc,
                    hero_m,
                    tokens_packed=tok_item if is_pk_item else None,
                )

            fn = _pipe_actor_u32_fn
        elif mode == "raw_step_group":

            @jax.jit
            def _pipe_actor_grp_fn(
                actor_ema: ParamsDict,
                grp: RolloutRawStep,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_bf = lax.bitcast_convert_type(
                    grp.tok_pub_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
                )
                tok_ext_bf = (
                    lax.bitcast_convert_type(grp.tok_ext_u16, jnp.bfloat16)
                    if grp.tok_ext_u16 is not None
                    else None
                )
                cand_feat_bf = (
                    lax.bitcast_convert_type(grp.cand_feat_u16, jnp.bfloat16)
                    if grp.cand_feat_u16 is not None
                    else None
                )
                return _eval_actor_ema_one(
                    actor_ema,
                    tok_bf,
                    tok_ext_bf,
                    cand_feat_bf,
                    grp.events_u32,
                    grp.event_lens,
                    grp.desc_bk,
                    grp.legal_counts,
                    hero_m,
                )

            fn = _pipe_actor_grp_fn
        elif mode == "raw1_selfplay":
            max_ev = _flat_slice_max_events(slices_frozen, wire_v)
            is_packed_r1 = _is_packed_raw_slices(slices_frozen)
            _, s_tok, n_tok_bf, _, _, s_tail = _flat_raw_k_split_bounds(slices_frozen, Bc)
            has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(
                slices_frozen, Bc
            )
            s_tok_bf = s_tok * 2
            s_ext_bf = s_ext * 2
            s_cf_bf = s_cf * 2
            is_pad128 = (not is_packed_r1) and (n_tok_bf == (Bc * 39 * 128))
            s_tile = (
                (_flat_slice_start(slices_frozen, "tok_tile_u32") - s_tail) if is_packed_r1 else 0
            )
            s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
            s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
            dbk_key = "desc_bk" if "desc_bk" in slices_frozen else "desc_bk_i8"
            s_dbk = _flat_slice_start(slices_frozen, dbk_key) - s_tail
            s_lc = _flat_slice_start(slices_frozen, "legal_counts") - s_tail

            @jax.jit
            def _pipe_actor_raw1_fn(
                actor_ema: ParamsDict,
                bf16_k: tuple[jax.Array, ...],
                tail_k: tuple[jax.Array, ...],
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_ext_bf = (
                    jnp.stack(
                        [
                            g[s_ext_bf : s_ext_bf + n_ext_bf].reshape(Bc, 39, TOK_EXT_COLS_V73)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 39, TOK_EXT_COLS_V73)
                    if has_ext
                    else None
                )
                cand_feat_bf = (
                    jnp.stack(
                        [
                            g[s_cf_bf : s_cf_bf + n_cf_bf].reshape(Bc, 32, CAND_FEAT_COLS_V73)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, 32, CAND_FEAT_COLS_V73)
                    if has_cf
                    else None
                )
                tail_stack = jnp.stack(tail_k, axis=0)
                ev = tail_stack[:, s_ev : s_ev + Bc * max_ev].reshape(B_micro, max_ev)
                el = lax.bitcast_convert_type(tail_stack[:, s_el : s_el + Bc], jnp.int32).reshape(
                    B_micro
                )
                desc_u32 = tail_stack[:, s_dbk : s_dbk + (Bc * 32 * 4)].reshape(B_micro, 32, 4)
                lc = lax.bitcast_convert_type(tail_stack[:, s_lc : s_lc + Bc], jnp.int32).reshape(
                    B_micro
                )
                if is_packed_r1:
                    tok_meta_bf = jnp.stack(
                        [
                            g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, _TOK_META_ROWS, 128)
                            for g in bf16_k
                        ],
                        axis=0,
                    ).reshape(B_micro, _TOK_META_ROWS, 128)
                    tok_tile_u32 = tail_stack[:, s_tile : s_tile + Bc * _TOK_TILE_U32_COLS].reshape(
                        B_micro, _TOK_TILE_U32_COLS
                    )
                    return _eval_actor_ema_one(
                        actor_ema,
                        None,
                        tok_ext_bf,
                        cand_feat_bf,
                        ev,
                        el,
                        None,
                        lc,
                        hero_m,
                        tokens_packed=(tok_tile_u32, tok_meta_bf),
                        desc_u32=desc_u32,
                    )
                if is_pad128:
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
                return _eval_actor_ema_one(
                    actor_ema,
                    tok_bf,
                    tok_ext_bf,
                    cand_feat_bf,
                    ev,
                    el,
                    None,
                    lc,
                    hero_m,
                    desc_u32=desc_u32,
                )

            fn = _pipe_actor_raw1_fn
        elif mode == "pkt_group":

            @jax.jit
            def _pipe_actor_pkt_fn(
                actor_ema: ParamsDict,
                pkt_grp: PackedRolloutGroup,
                hero_m: jax.Array,
            ) -> jax.Array:
                tok_bf, tok_pk = _pkt_tokens_args(pkt_grp)
                return _eval_actor_ema_one(
                    actor_ema,
                    tok_bf,
                    pkt_grp.tok_ext_bf16,
                    pkt_grp.cand_feat_bf16,
                    pkt_grp.events_u32,
                    pkt_grp.event_lens,
                    pkt_grp.desc_bk,
                    pkt_grp.legal_counts,
                    hero_m,
                    tokens_packed=tok_pk,
                )

            fn = _pipe_actor_pkt_fn
        else:
            raise ValueError(f"Unsupported pipelined actor_ema sweep mode: {mode!r}")

        self._pipe_sweep_jit_cache[s_key] = fn
        return fn
