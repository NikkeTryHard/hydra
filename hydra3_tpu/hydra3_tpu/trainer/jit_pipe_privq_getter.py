"""JIT getter for pipelined PrivQ sweep kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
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
from .misc_helpers import (
    _project_v4_constant_sum,
)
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


class _JitPipePrivqGetterMixin:
    def _get_pipe_privq_group_fn(
        self, mode: str, slices: dict[str, Any] | None = None, *, k_pipe: int | None = None
    ) -> Any:
        """Single-group pure-V `privq_ema` forward JIT overlapped asynchronously behind rollout."""
        wire_v = self._wire_version
        K_eff = self.pack_steps if k_pipe is None else int(k_pipe)
        s_key = (
            "pipe_privq",
            mode,
            wire_v,
            K_eff,
            _flat_slices_cache_key(slices) if slices is not None else None,
        )
        fn = self._pipe_sweep_jit_cache.get(s_key)
        if fn is not None:
            return fn

        privq_cfg = self.privq_cfg
        rkops = self.rollout_kernel_ops
        u4 = self.u4
        use_mu = self._use_multi_utility
        mu_u4_tbl = self._mu_u4_table_d
        use_actor_vh_priv = self._use_actor_vh_priv
        Bc = self.rl_cfg.batch_per_cohort
        B_micro = K_eff * Bc
        slices_frozen = dict(slices) if slices is not None else {}

        def _eval_privq_one(
            privq_ema: ParamsDict,
            tok_bf: jax.Array | None,
            priv_bf: jax.Array,
            tok_ext_bf: jax.Array | None,
            events_u32: jax.Array,
            event_lens: jax.Array,
            actor_seat: jax.Array,
            prof_seat_m: jax.Array | None,
            *,
            tokens_packed: tuple[jax.Array, jax.Array] | None = None,
        ) -> Any:
            u4_rel4_m: jax.Array = u4
            if use_mu and (prof_seat_m is not None) and (mu_u4_tbl is not None):
                u4_seat_m = mu_u4_tbl[prof_seat_m]
                seat_m = actor_seat.astype(jnp.int32) & 3
                b_ar_m = jnp.arange(B_micro, dtype=jnp.int32)
                rel4_abs_m = (seat_m[:, None] + jnp.arange(4, dtype=jnp.int32)[None, :]) & 3
                u4_rel4_m = u4_seat_m[b_ar_m[:, None], rel4_abs_m]
            q_out = forward_model(
                privq_ema,
                privq_cfg,
                tok_bf,
                tokens_packed=tokens_packed,
                tokens_priv_extra_bf16=priv_bf,
                tokens_ext_bf16=tok_ext_bf,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=None,
                cand_feat_bf16=None,
                legal_counts=None,
                return_dense_bk=False,
                u4=None,
                skip_value_head=False,
                skip_belief_heads=True,
                skip_encoded_output=True,
                kernel_ops=rkops,
            )
            assert q_out.rank4_logits is not None
            rk4_probs_m = jax.nn.softmax(q_out.rank4_logits.astype(jnp.float32), axis=-1)
            v_state_m = _project_v4_constant_sum(
                rk4_probs_m,
                u4_rel4_m,
                u4_rel4_m if u4_rel4_m.ndim >= 2 else None,
            )[:, 0]
            if use_actor_vh_priv:
                assert q_out.hlgauss_logits is not None
                pv_rk4 = rk4_probs_m.astype(jnp.bfloat16)
                pv_hlg = jax.nn.softmax(q_out.hlgauss_logits.astype(jnp.float32), axis=-1).astype(
                    jnp.bfloat16
                )
                return v_state_m, pv_rk4, pv_hlg
            return v_state_m

        if mode == "flat_split_bf16":

            @jax.jit
            def _pipe_privq_split_fn(
                privq_ema: ParamsDict,
                bf16_g: jax.Array,
                tail_g: jax.Array,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_item, priv_bf, tok_ext_bf, _, ev, el, _, _, seat = (
                    _unpack_one_flat_raw_k_split_bf16(
                        bf16_g,
                        tail_g,
                        B_micro,
                        slices_frozen,
                        wire_version=wire_v,
                        need_priv=True,
                        need_actor=False,
                    )
                )
                assert priv_bf is not None and seat is not None
                is_pk_item = isinstance(tok_item, tuple)
                return _eval_privq_one(
                    privq_ema,
                    None if is_pk_item else tok_item,
                    priv_bf,
                    tok_ext_bf,
                    ev,
                    el,
                    seat,
                    prof_seat_m,
                    tokens_packed=tok_item if is_pk_item else None,
                )

            fn = _pipe_privq_split_fn
        elif mode == "flat_u32":

            @jax.jit
            def _pipe_privq_u32_fn(
                privq_ema: ParamsDict,
                raw_g: jax.Array,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_item, priv_bf, tok_ext_bf, _, ev, el, _, _, seat = _unpack_one_flat_raw_k_u32(
                    raw_g,
                    B_micro,
                    slices_frozen,
                    wire_version=wire_v,
                    need_priv=True,
                    need_actor=False,
                )
                assert priv_bf is not None and seat is not None
                is_pk_item = isinstance(tok_item, tuple)
                return _eval_privq_one(
                    privq_ema,
                    None if is_pk_item else tok_item,
                    priv_bf,
                    tok_ext_bf,
                    ev,
                    el,
                    seat,
                    prof_seat_m,
                    tokens_packed=tok_item if is_pk_item else None,
                )

            fn = _pipe_privq_u32_fn
        elif mode == "raw_step_group":

            @jax.jit
            def _pipe_privq_grp_fn(
                privq_ema: ParamsDict,
                grp: RolloutRawStep,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_bf = lax.bitcast_convert_type(
                    grp.tok_pub_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
                )
                priv_bf = lax.bitcast_convert_type(grp.priv_extra_u16, jnp.bfloat16)
                tok_ext_bf = (
                    lax.bitcast_convert_type(grp.tok_ext_u16, jnp.bfloat16)
                    if grp.tok_ext_u16 is not None
                    else None
                )
                return _eval_privq_one(
                    privq_ema,
                    tok_bf,
                    priv_bf,
                    tok_ext_bf,
                    grp.events_u32,
                    grp.event_lens,
                    grp.actor_seat,
                    prof_seat_m,
                )

            fn = _pipe_privq_grp_fn
        elif mode == "raw1_selfplay":
            max_ev = _flat_slice_max_events(slices_frozen, wire_v)
            is_packed_r1 = _is_packed_raw_slices(slices_frozen)
            _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(
                slices_frozen, Bc
            )
            has_ext, s_ext, n_ext_bf, _, _, _ = _flat_raw_k_v73_bf16_bounds(slices_frozen, Bc)
            s_tok_bf = s_tok * 2
            s_priv_bf = s_priv * 2
            s_ext_bf = s_ext * 2
            is_pad128 = (not is_packed_r1) and (n_tok_bf == (Bc * 39 * 128))
            s_tile = (
                (_flat_slice_start(slices_frozen, "tok_tile_u32") - s_tail) if is_packed_r1 else 0
            )
            s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
            s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
            s_seat = _flat_slice_start(slices_frozen, "actor_seat") - s_tail

            @jax.jit
            def _pipe_privq_raw1_fn(
                privq_ema: ParamsDict,
                bf16_k: tuple[jax.Array, ...],
                tail_k: tuple[jax.Array, ...],
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                priv_bf = jnp.stack(
                    [
                        g[s_priv_bf : s_priv_bf + n_priv_bf].reshape(Bc, 39, PRIV_EXTRA_COLS)
                        for g in bf16_k
                    ],
                    axis=0,
                ).reshape(B_micro, 39, PRIV_EXTRA_COLS)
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
                tail_stack = jnp.stack(tail_k, axis=0)
                ev = tail_stack[:, s_ev : s_ev + Bc * max_ev].reshape(B_micro, max_ev)
                el = lax.bitcast_convert_type(tail_stack[:, s_el : s_el + Bc], jnp.int32).reshape(
                    B_micro
                )
                seat = lax.bitcast_convert_type(
                    tail_stack[:, s_seat : s_seat + Bc], jnp.int32
                ).reshape(B_micro)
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
                    return _eval_privq_one(
                        privq_ema,
                        None,
                        priv_bf,
                        tok_ext_bf,
                        ev,
                        el,
                        seat,
                        prof_seat_m,
                        tokens_packed=(tok_tile_u32, tok_meta_bf),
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
                return _eval_privq_one(
                    privq_ema, tok_bf, priv_bf, tok_ext_bf, ev, el, seat, prof_seat_m
                )

            fn = _pipe_privq_raw1_fn
        elif mode == "pkt_group":

            @jax.jit
            def _pipe_privq_pkt_fn(
                privq_ema: ParamsDict,
                pkt_grp: PackedRolloutGroup,
                priv_bf: jax.Array,
                prof_seat_m: jax.Array | None = None,
            ) -> Any:
                tok_bf, tok_pk = _pkt_tokens_args(pkt_grp)
                return _eval_privq_one(
                    privq_ema,
                    tok_bf,
                    priv_bf,
                    pkt_grp.tok_ext_bf16,
                    pkt_grp.events_u32,
                    pkt_grp.event_lens,
                    pkt_grp.actor_seat,
                    prof_seat_m,
                    tokens_packed=tok_pk,
                )

            fn = _pipe_privq_pkt_fn
        else:
            raise ValueError(f"Unsupported pipelined privq sweep mode: {mode!r}")

        self._pipe_sweep_jit_cache[s_key] = fn
        return fn
