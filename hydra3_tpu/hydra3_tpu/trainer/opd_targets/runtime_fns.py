"""Search-pool setup and actor/belief JIT builders for OPD hybrid targets."""

from __future__ import annotations

import math
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...model import ParamsDict, forward_model


def ensure_opd_search_pool(self: Any, mext: Any, rl_cfg: Any, pool_bs: int) -> None:
    if self._opd_search_pool is None or self._opd_search_pool.batch_size < pool_bs:
        t_dir = self._tables_dir or "mahcu/assets"
        n_thr = max(4, min(32, os.cpu_count() or 8))
        if self._has_tok_ext:
            self._opd_search_pool = mext.BeliefSearchPool(
                t_dir, batch_size=pool_bs, num_threads=n_thr, wire_version=self._wire_version
            )
        else:
            self._opd_search_pool = mext.BeliefSearchPool(
                t_dir, batch_size=pool_bs, num_threads=n_thr
            )
        if rl_cfg.vgrp_ckpt:
            if not hasattr(self._opd_search_pool, "load_vgrp"):
                raise RuntimeError(
                    f"opd_mode='hybrid_4ply' with vgrp_ckpt={rl_cfg.vgrp_ckpt!r} requires "
                    "BeliefSearchPool.load_vgrp support in _mahcu_tpu_ext."
                )
            try:
                self._opd_search_pool.load_vgrp(rl_cfg.vgrp_ckpt)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Failed to load vgrp_ckpt={rl_cfg.vgrp_ckpt!r} into BeliefSearchPool "
                    f"for opd_mode={self._opd_mode!r}: {exc}"
                ) from exc


def ensure_opd_actor_belief_fn(
    self: Any,
    actor_belief_params: ParamsDict | None,
) -> None:
    if self._opd_actor_belief_fn is None and actor_belief_params is not None:
        acfg_loc = self.actor_cfg
        enc_ops_loc = {**self.rollout_kernel_ops, "use_tiled_enc_sb": True}

        @jax.jit
        def _opd_actor_belief(
            actor_p: ParamsDict,
            tok_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            row_s: jax.Array,
            col_s: jax.Array,
            tok_ext_u16: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
            ext_bf = (
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            )
            out = forward_model(
                actor_p,
                acfg_loc,
                tok_bf,
                tokens_ext_bf16=ext_bf,
                events_u32=ev_u32,
                event_lens=el_i32,
                cd1_row_sums=row_s.astype(jnp.float32),
                cd1_col_sums=col_s.astype(jnp.float32),
                skip_value_head=True,
                skip_belief_heads=False,
                kernel_ops=enc_ops_loc,
            )
            assert out.b1_probs is not None and out.b2_wait_logits is not None
            enc_out = out.encoded
            if enc_out.shape[1] != 39:
                enc_out = enc_out[:, : 3 * 39, :].reshape(-1, 39, enc_out.shape[-1])[
                    : tok_bf.shape[0]
                ]
            b2_wl = out.b2_wait_logits.astype(jnp.float32)
            col_f = col_s.astype(jnp.float32)
            b1_p = jnp.where(
                col_f[:, None, :] > jnp.float32(0.0),
                out.b1_probs.astype(jnp.float32) / jnp.maximum(col_f[:, None, :], jnp.float32(1.0)),
                jnp.float32(0.25),
            )
            return (
                enc_out,
                b1_p,
                b2_wl,
                jax.nn.sigmoid(b2_wl),
            )

        self._opd_actor_belief_fn = _opd_actor_belief


def ensure_opd_bnet_sample_fn(self: Any, k_worlds: int, def_cnt: int) -> None:
    if (
        self._opd_bnet_sample_fn is None
        and self._bnet_params is not None
        and self._bnet_cfg is not None
    ):
        from ...bnet_tpu import bnet_v73_log_prob, bnet_v73_sample_worlds

        bcfg_loc = self._bnet_cfg
        k_w_loc = k_worlds
        def_c_loc = def_cnt

        @jax.jit
        def _opd_bnet_sample(
            bnet_p: ParamsDict,
            enc_w: jax.Array,
            b2_wl_w: jax.Array,
            tok_u16_w: jax.Array,
            row_s_w: jax.Array,
            col_s_w: jax.Array,
            rii_mask_w: jax.Array,
            rng_key: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            tok_f = lax.bitcast_convert_type(tok_u16_w, jnp.bfloat16).astype(jnp.float32)
            opp_rii_tok = tok_f[:, 35:38, 94] > 0.5
            opp_rii_cpp = (
                (rii_mask_w[:, None] >> jnp.arange(3, dtype=jnp.int32)[None, :]) & 1
            ) != 0
            opp_rii = opp_rii_tok | opp_rii_cpp
            gb_base = (
                jnp.stack([tok_f[:, 0:34, 28], tok_f[:, 0:34, 34], tok_f[:, 0:34, 40]], axis=1)
                > 0.5
            )
            gb_pass = jnp.swapaxes(tok_f[:, 0:34, 96:99], 1, 2) > 0.5
            genbutsu = gb_base | gb_pass
            exhausted = tok_f[:, 0:34, 12] > 0.5
            g_b = enc_w.shape[0]

            def _rep(x: jax.Array, rep_n: int) -> jax.Array:
                return x if rep_n == 1 else jnp.repeat(x, rep_n, axis=0)

            if def_c_loc > 0:
                k_main = k_w_loc - def_c_loc
                k1, k2 = jax.random.split(rng_key, 2)
                s_main = bnet_v73_sample_worlds(
                    bnet_p,
                    bcfg_loc,
                    k1,
                    enc_w,
                    row_s_w,
                    col_s_w,
                    num_worlds_per_state=k_main,
                    b2_wait_logits=b2_wl_w,
                    opp_riichi=opp_rii,
                    genbutsu_mask=genbutsu,
                    exhausted_mask=exhausted,
                    temperature=1.0,
                    wait_temperature=1.0,
                )
                s_def = bnet_v73_sample_worlds(
                    bnet_p,
                    bcfg_loc,
                    k2,
                    enc_w,
                    row_s_w,
                    col_s_w,
                    num_worlds_per_state=def_c_loc,
                    b2_wait_logits=b2_wl_w,
                    opp_riichi=opp_rii,
                    genbutsu_mask=genbutsu,
                    exhausted_mask=exhausted,
                    temperature=1.35,
                    wait_temperature=1.35,
                )
                lp_main_tdef = bnet_v73_log_prob(
                    bnet_p,
                    bcfg_loc,
                    _rep(enc_w, k_main),
                    s_main.worlds,
                    s_main.wait_u,
                    _rep(row_s_w, k_main),
                    _rep(col_s_w, k_main),
                    b2_wait_logits=_rep(b2_wl_w, k_main),
                    opp_riichi=_rep(opp_rii, k_main),
                    genbutsu_mask=_rep(genbutsu, k_main),
                    exhausted_mask=_rep(exhausted, k_main),
                    temperature=1.35,
                    wait_temperature=1.35,
                ).log_prob
                lp_def_t1 = bnet_v73_log_prob(
                    bnet_p,
                    bcfg_loc,
                    _rep(enc_w, def_c_loc),
                    s_def.worlds,
                    s_def.wait_u,
                    _rep(row_s_w, def_c_loc),
                    _rep(col_s_w, def_c_loc),
                    b2_wait_logits=_rep(b2_wl_w, def_c_loc),
                    opp_riichi=_rep(opp_rii, def_c_loc),
                    genbutsu_mask=_rep(genbutsu, def_c_loc),
                    exhausted_mask=_rep(exhausted, def_c_loc),
                    temperature=1.0,
                    wait_temperature=1.0,
                ).log_prob
                worlds_gk = jnp.concatenate(
                    [
                        s_main.worlds.reshape(g_b, k_main, 4, 37),
                        s_def.worlds.reshape(g_b, def_c_loc, 4, 37),
                    ],
                    axis=1,
                )
                lp_t1 = jnp.concatenate(
                    [
                        s_main.log_prob.reshape(g_b, k_main),
                        lp_def_t1.reshape(g_b, def_c_loc),
                    ],
                    axis=1,
                )
                lp_tdef = jnp.concatenate(
                    [
                        lp_main_tdef.reshape(g_b, k_main),
                        s_def.log_prob.reshape(g_b, def_c_loc),
                    ],
                    axis=1,
                )
                log_w_main = jnp.float32(math.log(float(k_main) / float(k_w_loc)))
                log_w_def = jnp.float32(math.log(float(def_c_loc) / float(k_w_loc)))
                lp_mix = jnp.logaddexp(log_w_main + lp_t1, log_w_def + lp_tdef)
                ll_delta = jnp.where(
                    jnp.isfinite(lp_t1) & jnp.isfinite(lp_mix),
                    lp_t1 - lp_mix,
                    jnp.float32(0.0),
                )
            else:
                samp = bnet_v73_sample_worlds(
                    bnet_p,
                    bcfg_loc,
                    rng_key,
                    enc_w,
                    row_s_w,
                    col_s_w,
                    num_worlds_per_state=k_w_loc,
                    b2_wait_logits=b2_wl_w,
                    opp_riichi=opp_rii,
                    genbutsu_mask=genbutsu,
                    exhausted_mask=exhausted,
                    temperature=1.0,
                    wait_temperature=1.0,
                )
                worlds_gk = samp.worlds.reshape(g_b, k_w_loc, 4, 37)
                ll_delta = jnp.zeros((g_b, k_w_loc), dtype=jnp.float32)

            w_ok = (
                jnp.all(jnp.sum(worlds_gk, axis=-1) == row_s_w[:, None, :], axis=-1)
                & jnp.all(jnp.sum(worlds_gk, axis=-2) == col_s_w[:, None, :], axis=-1)
                & jnp.isfinite(ll_delta)
            )
            return worlds_gk.astype(jnp.uint8), w_ok.astype(jnp.uint8), ll_delta

        self._opd_bnet_sample_fn = _opd_bnet_sample
