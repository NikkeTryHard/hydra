"""Static-shape search JIT construction (actor, Stage-2, boot, V_pub, Stage-1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def _build_search_jits(
    cfg: Any,
    *,
    wire_v: int,
    is_v73: bool,
    skip_s1_eval: bool,
    hero_cfg: Any,
    hero_fwd_p: Any,
    s2_actor_cfg: Any,
    privq_cfg: Any,
    privq_rkops: dict[str, Any],
    vpub_cfg: Any,
    vpub_rkops: dict[str, Any],
    rkops: dict[str, Any],
    u4_d: Any,
    tap_stage_km1: int | None,
    use_loop_kl_exit: bool,
    use_bnet: bool,
    use_infonce: bool,
    sh: Any,
) -> tuple[Any, ...]:
    from dataclasses import replace

    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, SEQ_LEN
    from hydra3_tpu.eval_tpu import _EVENT_GRU_KEYS, eval_infer_params_to_dict
    from hydra3_tpu.model import (
        _apply_cand_direct_post_vmem,
        _fn_accepts_kwarg,
        backbone_forward,
        edit_scorer_forward,
        event_gru_forward,
        forward_model,
    )
    from hydra3_tpu.search_opd_tpu import make_stage1_privq_broadcast_fn
    from hydra3_tpu.trainer import boot_val_infer_params_to_dict
    from jax import lax

    from hydra3_v8.eval_search.compat import b1_sinkhorn_probs_from_logits
    from hydra3_v8.eval_search.constants import (
        _DESC_COL_DECLARE_RIICHI,
        _DESC_COL_KIND,
        _KIND_RIICHI_DISCARD,
    )
    from hydra3_v8.eval_search.planning import _unpack_encoded_b39

    class _TapRolloutMegaProxy:
        """Zero-copy trace-time proxy capturing `tap_sb` from `rollout_mega_6l.run_prestacked_sb`."""

        def __init__(self, orig: Any, stage_idx: int, sink: list[jax.Array]) -> None:
            self._orig = orig
            self._stage_idx = int(stage_idx)
            self._sink = sink

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig, name)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._orig(*args, **kwargs)

        def run_prestacked_sb(self, sw: Any, c: Any, r0_sb: jax.Array, **kwargs: Any) -> jax.Array:
            res = self._orig.run_prestacked_sb(
                sw, c, r0_sb, tap_stages=(self._stage_idx,), **kwargs
            )
            if isinstance(res, tuple) and len(res) == 2:
                enc_sb, tap_tup = res
                if isinstance(tap_tup, (tuple, list)) and len(tap_tup) > 0:
                    self._sink.append(tap_tup[0])
                elif tap_tup is not None:
                    self._sink.append(tap_tup)
                return enc_sb
            return res

    @jax.jit
    def _hero_fwd_jit(
        h_params: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        tok_ext_bf = (
            lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16) if tok_ext_u16 is not None else None
        )
        cf_bf = (
            lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
            if cand_feat_u16 is not None
            else None
        )
        b_sz = tok_bf.shape[0]
        fwd_extra_kw: dict[str, Any] = {}
        eff_h_ops = rkops
        tap_sink: list[jax.Array] = []
        if use_loop_kl_exit:
            assert tap_stage_km1 is not None
            if _fn_accepts_kwarg(forward_model, "tap_stage"):
                fwd_extra_kw["tap_stage"] = tap_stage_km1
            else:
                rm_op = rkops.get("rollout_mega_6l")
                if (
                    rm_op is not None
                    and hasattr(rm_op, "run_prestacked_sb")
                    and _fn_accepts_kwarg(rm_op.run_prestacked_sb, "tap_stages")
                ):
                    eff_h_ops = dict(rkops)
                    eff_h_ops["rollout_mega_6l"] = _TapRolloutMegaProxy(
                        rm_op, tap_stage_km1, tap_sink
                    )
        out = forward_model(
            h_params,
            hero_cfg,
            tok_bf,
            tokens_ext_bf16=tok_ext_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=eff_h_ops,
            **fwd_extra_kw,
        )
        assert out.action_logits is not None
        lg_k = out.action_logits.astype(jnp.float32)
        res: dict[str, jax.Array] = {"action_logits": lg_k}
        if use_loop_kl_exit:
            assert tap_stage_km1 is not None
            tap_raw: jax.Array | None = getattr(out, "loop_tap", None)
            if tap_raw is None:
                tap_raw = getattr(out, "tap_encoded", None)
            if tap_raw is None and tap_sink:
                tap_raw = tap_sink[0]
            if tap_raw is None and _fn_accepts_kwarg(backbone_forward, "tap_stage"):
                bb_tap = backbone_forward(
                    h_params,
                    hero_cfg,
                    tok_bf,
                    events_u32=ev,
                    event_lens=el,
                    tokens_ext_bf16=tok_ext_bf,
                    kernel_ops=rkops,
                    tap_stage=tap_stage_km1,
                )
                if isinstance(bb_tap, tuple) and len(bb_tap) == 2:
                    tap_raw = bb_tap[1]
            if tap_raw is not None:
                # Both `rollout_mega_6l` and `backbone_forward` return final-normed true
                # `with_rec_loops(K-1)` `enc_tap` directly (no duplicate final RMSNorm).
                tap_norm = tap_raw
                all_k_fn = rkops.get("edit_scorer_all_k")
                has_v73_sc = (
                    ("scorer.w_hero_seat" in h_params)
                    or ("scorer.chi_geom_emb" in h_params)
                    or ("scorer.w_cand_feat" in h_params)
                )
                ak_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "cand_feat_bf16")
                ak_qp = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "skip_q_pub_head")
                use_ak = (all_k_fn is not None) and (
                    (not (has_v73_sc or cf_bf is not None)) or ak_v73
                )
                use_cd_v = (
                    (not hero_cfg.is_priv_qcritic)
                    and ("scorer.w_cand_direct" in h_params)
                    and (cf_bf is not None)
                )
                cfg_ak = replace(hero_cfg, logit_softcap=0.0) if use_cd_v else hero_cfg
                if (
                    int(tap_norm.shape[1]) != SEQ_LEN
                    and use_ak
                    and all_k_fn is not None
                    and _fn_accepts_kwarg(all_k_fn, "enc_sb")
                ):
                    ak_kw: dict[str, Any] = {}
                    if ak_v73 and cf_bf is not None:
                        ak_kw["cand_feat_bf16"] = cf_bf
                    if ak_qp:
                        ak_kw["skip_q_pub_head"] = True
                    lg_km1_raw, _, _ = all_k_fn(
                        h_params,
                        cfg_ak,
                        None,
                        None,
                        None,
                        desc_bk=db,
                        legal_counts=lc,
                        return_dense_bk=True,
                        enc_sb=tap_norm,
                        orig_B=b_sz,
                        **ak_kw,
                    )
                    if use_cd_v:
                        assert cf_bf is not None
                        lg_km1_raw = _apply_cand_direct_post_vmem(
                            h_params,
                            hero_cfg,
                            lg_km1_raw,
                            desc_bk=db,
                            desc_i8=None,
                            cand_game_id=None,
                            cand_offsets=None,
                            legal_counts=lc,
                            cand_feat_bf16=cf_bf,
                            batch_size=b_sz,
                        )
                else:
                    tap_b39 = _unpack_encoded_b39(tap_norm, b_sz)
                    lg_km1_raw, _, _ = edit_scorer_forward(
                        h_params,
                        hero_cfg,
                        tap_b39,
                        None,
                        None,
                        desc_bk=db,
                        cand_feat_bf16=cf_bf,
                        legal_counts=lc,
                        return_dense_bk=True,
                        skip_q_pub_head=True,
                        custom_gather_fn=rkops.get("edit_scorer_gather"),
                    )
                lg_km1 = lg_km1_raw.astype(jnp.float32)
                valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc.astype(jnp.int32)[:, None]
                lp_k = jnp.where(
                    valid_bk,
                    jax.nn.log_softmax(jnp.where(valid_bk, lg_k, jnp.float32(-1.0e30)), axis=-1),
                    jnp.float32(-1.0e30),
                )
                lp_km1 = jnp.where(
                    valid_bk,
                    jax.nn.log_softmax(jnp.where(valid_bk, lg_km1, jnp.float32(-1.0e30)), axis=-1),
                    jnp.float32(-1.0e30),
                )
                pi_k = jnp.where(valid_bk, jnp.exp(lp_k), jnp.float32(0.0))
                res["d_kl_root"] = jnp.maximum(
                    jnp.sum(jnp.where(valid_bk, pi_k * (lp_k - lp_km1), jnp.float32(0.0)), axis=-1),
                    jnp.float32(0.0),
                )
            else:
                res["d_kl_root"] = jnp.zeros((b_sz,), dtype=jnp.float32)
        if use_bnet:
            if out.b2_wait_logits is not None:
                res["b2_wait_logits"] = out.b2_wait_logits.astype(jnp.float32)
            res["encoded"] = _unpack_encoded_b39(out.encoded, b_sz)
        else:
            if out.b1_logits is not None:
                res["b1_probs"] = b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf)
            if out.b2_wait_logits is not None:
                res["b2_wait_probs"] = jax.nn.sigmoid(out.b2_wait_logits.astype(jnp.float32))
            if use_infonce:
                res["encoded"] = _unpack_encoded_b39(out.encoded, b_sz)
        return res

    @jax.jit
    def _s2_actor_jit(
        h_inf: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        ban_rii: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> jax.Array:
        lc_safe = jnp.maximum(lc.astype(jnp.int32), jnp.int32(1))
        out = forward_model(
            eval_infer_params_to_dict(h_inf),
            s2_actor_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=(
                lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                if cand_feat_u16 is not None
                else None
            ),
            legal_counts=lc_safe,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
        is_rii_a = (db[:, :, _DESC_COL_KIND] == jnp.int8(_KIND_RIICHI_DISCARD)) | (
            db[:, :, _DESC_COL_DECLARE_RIICHI] > jnp.int8(0)
        )
        non_rii_ok = valid & (~is_rii_a)
        apply_ban = ban_rii.astype(jnp.bool_) & jnp.any(non_rii_ok, axis=-1)
        eff_valid = jnp.where(apply_ban[:, None], non_rii_ok, valid)
        return jnp.argmax(
            jnp.where(eff_valid, out.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)),
            axis=-1,
        ).astype(jnp.int32)

    @jax.jit
    def _s2_boot_jit(
        qb_inf: Any,
        tok_u16: jax.Array,
        priv_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        rel_hero: jax.Array,
        tok_ext_u16: jax.Array | None = None,
    ) -> jax.Array:
        out = forward_model(
            boot_val_infer_params_to_dict(qb_inf),
            privq_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            skip_belief_heads=True,
            kernel_ops=privq_rkops,
        )
        assert out.rank4_logits is not None
        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        idx = jnp.arange(rel_hero.shape[0], dtype=jnp.int32)
        return jnp.einsum("nr,r->n", rp[idx, rel_hero & 3], u4_d)

    @jax.jit
    def _s2_vpub_jit(
        vp_inf: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        tok_ext_u16: jax.Array | None = None,
    ) -> jax.Array:
        out = forward_model(
            boot_val_infer_params_to_dict(vp_inf),
            vpub_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            kernel_ops=vpub_rkops,
        )
        assert out.rank4_logits is not None
        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        return jnp.einsum("nsr,r->ns", rp, u4_d)

    def _actor_fwd_wrapper(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        tok_ext: np.ndarray | None = None,
        cand_feat: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if tok_ext is not None and cand_feat is not None:
            args_d = jax.device_put((tok, ev, el, db, lc, tok_ext, cand_feat), sh)
            return _hero_fwd_jit(hero_fwd_p, *args_d)
        tok_d, ev_d, el_d, db_d, lc_d = jax.device_put((tok, ev, el, db, lc), sh)
        return _hero_fwd_jit(hero_fwd_p, tok_d, ev_d, el_d, db_d, lc_d)

    k1_w_cfg = cfg.resolved_k1_worlds()
    k2_w_cfg = int(cfg.k_worlds)
    k1_s1_cfg = 1 if (cfg.oracle_belief and not skip_s1_eval) else k1_w_cfg
    if skip_s1_eval:
        stage1_fn: Callable[..., Any] | None = None
    elif is_v73:
        ro_ops_s1 = dict(privq_rkops)

        @jax.jit
        def _stage1_privq_v73_fn(
            q_inf: Any,
            tok_pub_g: jax.Array,
            ev_g: jax.Array,
            el_g: jax.Array,
            desc_g: jax.Array,
            lc_g: jax.Array,
            priv_wave: jax.Array,
            tok_ext_g: jax.Array | None = None,
            cand_feat_g: jax.Array | None = None,
        ) -> jax.Array:
            p_dict = eval_infer_params_to_dict(q_inf) if not isinstance(q_inf, dict) else q_inf
            g_roots = int(tok_pub_g.shape[0])
            priv_flat = priv_wave.reshape(g_roots * k1_s1_cfg, SEQ_LEN, PRIV_EXTRA_COLS)
            ops_bcast = dict(ro_ops_s1)
            ev_pass: jax.Array | None = None
            el_pass: jax.Array | None = None
            if privq_cfg.enable_event_gru:
                eg_args = (ev_g, el_g) + tuple(p_dict[k] for k in _EVENT_GRU_KEYS)
                want_retro = bool(privq_cfg.retro_event_pool)
                eg_f = ro_ops_s1.get("event_gru_fused")
                eg_f_eff = (
                    eg_f.retro
                    if (want_retro and eg_f is not None and hasattr(eg_f, "retro"))
                    else eg_f
                )
                eg_op_40: Any = None
                if "event_gru_fused_40" in ro_ops_s1:
                    cand_40 = ro_ops_s1["event_gru_fused_40"]
                    if bool(getattr(cand_40, "retro_event_pool", False)) == want_retro:
                        eg_op_40 = cand_40
                    elif want_retro and hasattr(cand_40, "retro"):
                        cand_r = cand_40.retro
                        if bool(getattr(cand_r, "retro_event_pool", False)) == want_retro:
                            eg_op_40 = cand_r
                if (
                    eg_op_40 is None
                    and eg_f_eff is not None
                    and bool(getattr(eg_f_eff, "retro_event_pool", False)) == want_retro
                    and hasattr(eg_f_eff, "padded_40")
                ):
                    eg_op_40 = eg_f_eff.padded_40
                if eg_op_40 is not None:
                    eg_g_40 = eg_op_40(*eg_args)[:g_roots]
                else:
                    eg_f_fwd = (
                        eg_f_eff
                        if (
                            eg_f_eff is not None
                            and bool(getattr(eg_f_eff, "retro_event_pool", False)) == want_retro
                        )
                        else None
                    )
                    eg_g_39 = event_gru_forward(
                        p_dict,
                        ev_g,
                        el_g,
                        custom_gru_fn=ro_ops_s1.get("event_gru_recurrence"),
                        custom_gru_tb_fn=ro_ops_s1.get("event_gru_tb"),
                        custom_gru_fused_fn=eg_f_fwd,
                        retro_event_pool=want_retro,
                    )
                    z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                    eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
                eg_wave_40 = jnp.repeat(eg_g_40, k1_s1_cfg, axis=0)
                eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
                from hydra3_tpu.search_opd_tpu import _CachedEventGruOp

                bcast_40 = _CachedEventGruOp(eg_wave_40, retro_event_pool=want_retro)
                bcast_39 = _CachedEventGruOp(
                    eg_wave_39, retro_event_pool=want_retro, padded_40=bcast_40
                )
                ops_bcast["event_gru_fused_40"] = bcast_40
                ops_bcast["event_gru_fused"] = bcast_39
                ev_pass, el_pass = ev_g, el_g
            out = forward_model(
                p_dict,
                privq_cfg,
                jnp.repeat(tok_pub_g[:, :, :PUBLIC_WIRE_WIDTH], k1_s1_cfg, axis=0),
                tokens_priv_extra_bf16=priv_flat,
                tokens_ext_bf16=(
                    jnp.repeat(tok_ext_g, k1_s1_cfg, axis=0) if tok_ext_g is not None else None
                ),
                events_u32=ev_pass,
                event_lens=el_pass,
                desc_bk=jnp.repeat(desc_g, k1_s1_cfg, axis=0),
                cand_feat_bf16=(
                    jnp.repeat(cand_feat_g, k1_s1_cfg, axis=0) if cand_feat_g is not None else None
                ),
                legal_counts=jnp.repeat(lc_g, k1_s1_cfg, axis=0),
                return_dense_bk=True,
                u4=u4_d,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=ops_bcast,
            )
            assert out.action_logits is not None
            return out.action_logits.astype(jnp.float32).reshape(g_roots, k1_s1_cfg, 32)

        stage1_fn = _stage1_privq_v73_fn
    else:
        stage1_fn = make_stage1_privq_broadcast_fn(
            privq_cfg, num_worlds=k1_s1_cfg, kernel_ops=privq_rkops, u4=u4_d
        )
    return (
        _hero_fwd_jit,
        _s2_actor_jit,
        _s2_boot_jit,
        _s2_vpub_jit,
        _actor_fwd_wrapper,
        stage1_fn,
        k1_w_cfg,
        k2_w_cfg,
        k1_s1_cfg,
    )
