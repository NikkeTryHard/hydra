"""Stage-1/Stage-2 forward JIT builders for OPD hybrid targets."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, SEQ_LEN
from ...eval_tpu import _EVENT_GRU_KEYS
from ...model import ParamsDict, event_gru_forward, forward_model
from ...search_opd_tpu import make_stage1_privq_broadcast_fn
from ..infer_params import BootValInferParams, _as_params_dict
from ..raw_views import RolloutInferParams


def ensure_opd_stage1_fn(self: Any, k_worlds: int) -> None:
    if self._opd_stage1_fn is None:
        if self._has_tok_ext:
            qcfg_s1 = self.privq_cfg
            ro_ops_s1 = dict(self.rollout_kernel_ops)
            u4_s1 = self.u4
            kw_s1 = int(k_worlds)

            @jax.jit
            def _stage1_privq_broadcast_v73(
                privq_params: RolloutInferParams | ParamsDict,
                tok_pub_g: jax.Array,
                events_u32_g: jax.Array,
                event_lens_g: jax.Array,
                desc_bk_g: jax.Array,
                legal_counts_g: jax.Array,
                priv_extra_wave: jax.Array,
                tok_ext_g: jax.Array | None = None,
                cand_feat_g: jax.Array | None = None,
            ) -> jax.Array:
                p_dict = _as_params_dict(privq_params)
                g_roots = int(tok_pub_g.shape[0])
                priv_flat = priv_extra_wave.reshape(g_roots * kw_s1, SEQ_LEN, PRIV_EXTRA_COLS)
                ops_bcast = dict(ro_ops_s1)
                ev_pass: jax.Array | None = None
                el_pass: jax.Array | None = None
                if qcfg_s1.enable_event_gru:
                    want_res = bool(qcfg_s1.retro_event_residual)
                    want_retro = bool(qcfg_s1.retro_event_pool) and (not want_res)
                    eg_args: tuple[Any, ...] = (events_u32_g, event_lens_g) + tuple(
                        p_dict[k] for k in _EVENT_GRU_KEYS
                    )
                    if want_res:
                        eg_args = (
                            *eg_args,
                            p_dict["event_gru.retro_alpha"],
                            p_dict["event_gru.w_censor"],
                        )
                    from ...model import _select_event_gru_fused_40_op

                    eg_op_40 = _select_event_gru_fused_40_op(
                        ro_ops_s1, want_retro=want_retro, want_retro_residual=want_res
                    )
                    if eg_op_40 is not None:
                        eg_g_40 = eg_op_40(*eg_args)[:g_roots]
                    else:
                        eg_g_39 = event_gru_forward(
                            p_dict,
                            events_u32_g,
                            event_lens_g,
                            custom_gru_fn=ro_ops_s1.get("event_gru_recurrence"),
                            custom_gru_tb_fn=ro_ops_s1.get("event_gru_tb"),
                            custom_gru_fused_fn=ro_ops_s1.get("event_gru_fused"),
                            retro_event_pool=want_retro,
                            retro_event_residual=want_res,
                        )
                        z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                        eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
                    eg_wave_40 = jnp.repeat(eg_g_40, kw_s1, axis=0)
                    eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
                    from ...search_opd_tpu import _CachedEventGruOp

                    bcast_40 = _CachedEventGruOp(
                        eg_wave_40,
                        retro_event_pool=want_retro,
                        retro_residual=want_res,
                    )
                    bcast_39 = _CachedEventGruOp(
                        eg_wave_39,
                        retro_event_pool=want_retro,
                        retro_residual=want_res,
                        padded_40=bcast_40,
                    )
                    ops_bcast["event_gru_fused_40"] = bcast_40
                    ops_bcast["event_gru_fused"] = bcast_39
                    ev_pass, el_pass = events_u32_g, event_lens_g
                out = forward_model(
                    p_dict,
                    qcfg_s1,
                    jnp.repeat(tok_pub_g[:, :, :PUBLIC_WIRE_WIDTH], kw_s1, axis=0),
                    tokens_priv_extra_bf16=priv_flat,
                    tokens_ext_bf16=(
                        jnp.repeat(tok_ext_g, kw_s1, axis=0) if tok_ext_g is not None else None
                    ),
                    events_u32=ev_pass,
                    event_lens=el_pass,
                    desc_bk=jnp.repeat(desc_bk_g, kw_s1, axis=0),
                    cand_feat_bf16=(
                        jnp.repeat(cand_feat_g, kw_s1, axis=0) if cand_feat_g is not None else None
                    ),
                    legal_counts=jnp.repeat(legal_counts_g, kw_s1, axis=0),
                    return_dense_bk=True,
                    u4=u4_s1,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=ops_bcast,
                )
                assert out.action_logits is not None
                return out.action_logits.astype(jnp.float32).reshape(g_roots, kw_s1, 32)

            self._opd_stage1_fn = _stage1_privq_broadcast_v73
        else:
            self._opd_stage1_fn = make_stage1_privq_broadcast_fn(
                self.privq_cfg,
                num_worlds=k_worlds,
                kernel_ops=self.rollout_kernel_ops,
                u4=self.u4,
            )


def ensure_opd_stage2_actor_fn(self: Any) -> None:
    if self._opd_stage2_actor_fn is None:
        acfg_loc = self.actor_cfg
        ro_ops_loc = self.rollout_kernel_ops

        @jax.jit
        def _opd_s2_actor(
            actor_inf: RolloutInferParams,
            tok_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            db_i8: jax.Array,
            lc_i32: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            out = forward_model(
                _as_params_dict(actor_inf),
                acfg_loc,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                ),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=db_i8,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if cand_feat_u16 is not None
                    else None
                ),
                legal_counts=lc_i32,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=ro_ops_loc,
            )
            assert out.action_logits is not None
            valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_i32[:, None]
            return jnp.argmax(
                jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30), axis=-1
            ).astype(jnp.int32)

        self._opd_stage2_actor_fn = _opd_s2_actor


def ensure_opd_stage2_boot_fn(self: Any) -> None:
    if self._opd_stage2_boot_fn is None:
        qcfg_loc = self.privq_cfg
        ro_ops_loc = self.rollout_kernel_ops
        u4_loc = self.u4

        @jax.jit
        def _opd_s2_boot(
            qboot_inf: BootValInferParams,
            tok_u16: jax.Array,
            priv_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            rel_seat_i32: jax.Array,
            tok_ext_u16: jax.Array | None = None,
        ) -> jax.Array:
            out = forward_model(
                _as_params_dict(qboot_inf),
                qcfg_loc,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                ),
                events_u32=ev_u32,
                event_lens=el_i32,
                skip_belief_heads=True,
                kernel_ops=ro_ops_loc,
            )
            assert out.rank4_logits is not None
            rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
            idx = jnp.arange(rel_seat_i32.shape[0], dtype=jnp.int32)
            return jnp.einsum("nr,r->n", rp[idx, rel_seat_i32 & 3], u4_loc)

        self._opd_stage2_boot_fn = _opd_s2_boot
