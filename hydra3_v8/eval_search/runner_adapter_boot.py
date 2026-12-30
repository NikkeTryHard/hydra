"""Boot flat JIT construction and native adapter assembly."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from hydra3_v8.eval_search.search_inputs import AdapterBootInputs


def _build_adapter_with_boot(
    cfg: Any,
    *,
    is_v73: bool,
    wire_v: int,
    max_ev: int,
    hero_cfg: Any,
    sh: Any,
    is_cpu: bool,
    need_privq_boot: bool,
    s2_cap: int,
    s2_buckets: tuple[int, ...],
    s2_actor_inf: Any,
    style_infs: list[Any],
    vpub_boot: Any,
    privq_boot: Any,
    u4_np: np.ndarray,
    pool_obj: Any,
    sp_cpp: Any,
    vgrp_mlp: Any,
    s2_actor_flat_words: dict[int, int],
    s2_boot_flat_words: dict[int, int],
    s2_actor_flat_jits: dict[int, Any],
    s2_boot_flat_jits: dict[int, Any],
    s2_vpub_flat_jits: dict[int, Any],
    s2_pub_split_specs: dict[int, Any],
    s2_boot_split_specs: dict[int, Any],
    s2_actor_cfg: Any,
    s2_boot_jit: Any,
    s2_vpub_jit: Any,
    bnet_sample_jit: Any,
    bnet_params: Any,
    infonce_score_jit: Any,
    infonce_params: Any,
    use_infonce: bool,
    ic_use_physics: bool,
    s2_actor_jit: Any,
    mext: Any,
    fbs_fn: Any,
    privq_cfg: Any,
    privq_rkops: dict[str, Any],
    vpub_cfg: Any,
    vpub_rkops: dict[str, Any],
    rkops: dict[str, Any],
    u4_d: Any,
) -> tuple[Any, Any]:
    return _build_adapter_with_boot_impl(
        AdapterBootInputs(
            cfg=cfg,
            is_v73=is_v73,
            wire_v=wire_v,
            max_ev=max_ev,
            hero_cfg=hero_cfg,
            sh=sh,
            is_cpu=is_cpu,
            need_privq_boot=need_privq_boot,
            s2_cap=s2_cap,
            s2_buckets=s2_buckets,
            s2_actor_inf=s2_actor_inf,
            style_infs=style_infs,
            vpub_boot=vpub_boot,
            privq_boot=privq_boot,
            u4_np=u4_np,
            pool_obj=pool_obj,
            sp_cpp=sp_cpp,
            vgrp_mlp=vgrp_mlp,
            s2_actor_flat_words=s2_actor_flat_words,
            s2_boot_flat_words=s2_boot_flat_words,
            s2_actor_flat_jits=s2_actor_flat_jits,
            s2_boot_flat_jits=s2_boot_flat_jits,
            s2_vpub_flat_jits=s2_vpub_flat_jits,
            s2_pub_split_specs=s2_pub_split_specs,
            s2_boot_split_specs=s2_boot_split_specs,
            s2_actor_cfg=s2_actor_cfg,
            s2_boot_jit=s2_boot_jit,
            s2_vpub_jit=s2_vpub_jit,
            bnet_sample_jit=bnet_sample_jit,
            bnet_params=bnet_params,
            infonce_score_jit=infonce_score_jit,
            infonce_params=infonce_params,
            use_infonce=use_infonce,
            ic_use_physics=ic_use_physics,
            s2_actor_jit=s2_actor_jit,
            mext=mext,
            fbs_fn=fbs_fn,
            privq_cfg=privq_cfg,
            privq_rkops=privq_rkops,
            vpub_cfg=vpub_cfg,
            vpub_rkops=vpub_rkops,
            rkops=rkops,
            u4_d=u4_d,
        )
    )


def _build_adapter_with_boot_impl(inputs: AdapterBootInputs) -> tuple[Any, Any]:
    cfg = inputs.cfg
    is_v73 = inputs.is_v73
    wire_v = inputs.wire_v
    max_ev = inputs.max_ev
    sh = inputs.sh
    is_cpu = inputs.is_cpu
    need_privq_boot = inputs.need_privq_boot
    s2_cap = inputs.s2_cap
    s2_buckets = inputs.s2_buckets
    s2_actor_inf = inputs.s2_actor_inf
    style_infs = inputs.style_infs
    vpub_boot = inputs.vpub_boot
    privq_boot = inputs.privq_boot
    u4_np = inputs.u4_np
    pool_obj = inputs.pool_obj
    sp_cpp = inputs.sp_cpp
    vgrp_mlp = inputs.vgrp_mlp
    s2_boot_flat_words = inputs.s2_boot_flat_words
    s2_actor_flat_jits = inputs.s2_actor_flat_jits
    s2_boot_flat_jits = inputs.s2_boot_flat_jits
    s2_vpub_flat_jits = inputs.s2_vpub_flat_jits
    s2_pub_split_specs = inputs.s2_pub_split_specs
    s2_boot_split_specs = inputs.s2_boot_split_specs
    s2_boot_jit = inputs.s2_boot_jit
    s2_vpub_jit = inputs.s2_vpub_jit
    bnet_sample_jit = inputs.bnet_sample_jit
    bnet_params = inputs.bnet_params
    infonce_score_jit = inputs.infonce_score_jit
    infonce_params = inputs.infonce_params
    use_infonce = inputs.use_infonce
    ic_use_physics = inputs.ic_use_physics
    s2_actor_jit = inputs.s2_actor_jit
    mext = inputs.mext
    fbs_fn = inputs.fbs_fn
    privq_cfg = inputs.privq_cfg
    privq_rkops = inputs.privq_rkops
    u4_d = inputs.u4_d
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import TOK_EXT_COLS_V73
    from hydra3_tpu.eval_tpu import _call_slices_fn, _flat_slice_span
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.trainer import boot_val_infer_params_to_dict
    from jax import lax

    from hydra3_v8.eval_search.adapter import NativeBeliefSearchAdapter as _BaseAdapter
    from hydra3_v8.eval_search.compat import resolve_patchable

    NativeBeliefSearchAdapter = resolve_patchable("NativeBeliefSearchAdapter", _BaseAdapter)
    from hydra3_v8.eval_search.host_waves import _FlatBootSplitSpec
    from hydra3_v8.eval_search.planning import _flat_slice_start

    _s2_actor_jit = s2_actor_jit
    _s2_boot_jit = s2_boot_jit
    _s2_vpub_jit = s2_vpub_jit
    if fbs_fn is not None and need_privq_boot:
        for b_sz in s2_buckets:
            if b_sz < 16:
                continue
            b_slices = _call_slices_fn(fbs_fn, b_sz, wire_version=wire_v)
            total_boot_u32 = int(b_slices["total_words"][1])
            s2_boot_flat_words[b_sz] = total_boot_u32
            s_tp = _flat_slice_start(b_slices, "tok_pub_u16")
            s_pe = _flat_slice_start(b_slices, "priv_extra_u16")
            n_tok_b = (b_sz * 39 * 128) // 2
            n_priv_b = (b_sz * 39 * 16) // 2
            n_ext_b = (b_sz * 39 * TOK_EXT_COLS_V73) // 2
            s_bext = (
                _flat_slice_start(b_slices, "tok_ext_u16")
                if (is_v73 and _flat_slice_span(b_slices, "tok_ext_u16") >= n_ext_b)
                else -1
            )
            s_ev = _flat_slice_start(b_slices, "ev_u32")
            s_mt = _flat_slice_start(b_slices, "meta_i32")
            s_tail_boot = min(s_ev, s_mt)
            can_split_boot = (
                s_tp >= 0
                and (s_tp + n_tok_b) <= s_tail_boot
                and s_pe >= 0
                and (s_pe + n_priv_b) <= s_tail_boot
                and (s_bext < 0 or (s_bext + n_ext_b) <= s_tail_boot)
                and s_tail_boot < total_boot_u32
                and (s_ev + b_sz * max_ev) <= total_boot_u32
                and (s_mt + 2 * b_sz) <= total_boot_u32
            )
            if can_split_boot:
                boot_spec = _FlatBootSplitSpec(
                    b_loc=b_sz,
                    tp=s_tp,
                    pe=s_pe,
                    bext_s=s_bext,
                    n_ext_u32=n_ext_b,
                    ev=s_ev,
                    max_ev=max_ev,
                    meta=s_mt,
                    s_tail=s_tail_boot,
                    total_words=total_boot_u32,
                )
                s2_boot_split_specs[b_sz] = boot_spec

                def _make_boot_split_b(spec: _FlatBootSplitSpec) -> Callable[..., Any]:
                    b_loc = spec.b_loc
                    ev_cols = spec.max_ev
                    tp_bf = spec.tp * 2
                    n_tok_bf = b_loc * 39 * 128
                    pe_bf = spec.pe * 2
                    n_priv_bf = b_loc * 39 * 16
                    bext_bf = spec.bext_s * 2 if spec.bext_s >= 0 else -1
                    n_ext_bf = spec.n_ext_u32 * 2
                    ev_rel = spec.ev - spec.s_tail
                    meta_rel = spec.meta - spec.s_tail

                    @jax.jit
                    def _fn(qb_inf: Any, bf16_1d: jax.Array, tail_u32: jax.Array) -> jax.Array:
                        tok_bf = bf16_1d[tp_bf : tp_bf + n_tok_bf].reshape(b_loc, 39, 128)
                        priv_bf = bf16_1d[pe_bf : pe_bf + n_priv_bf].reshape(b_loc, 39, 16)
                        ext_bf = (
                            bf16_1d[bext_bf : bext_bf + n_ext_bf].reshape(
                                b_loc, 39, TOK_EXT_COLS_V73
                            )
                            if bext_bf >= 0
                            else None
                        )
                        ev_u = tail_u32[ev_rel : ev_rel + b_loc * ev_cols].reshape(b_loc, ev_cols)
                        meta_i = lax.bitcast_convert_type(
                            tail_u32[meta_rel : meta_rel + 2 * b_loc], jnp.int32
                        )
                        el_i = meta_i[0:b_loc]
                        rh_i = meta_i[b_loc : 2 * b_loc]
                        out = forward_model(
                            boot_val_infer_params_to_dict(qb_inf),
                            privq_cfg,
                            tok_bf,
                            tokens_priv_extra_bf16=priv_bf,
                            tokens_ext_bf16=ext_bf,
                            events_u32=ev_u,
                            event_lens=el_i,
                            skip_belief_heads=True,
                            kernel_ops=privq_rkops,
                        )
                        assert out.rank4_logits is not None
                        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                        idx = jnp.arange(b_loc, dtype=jnp.int32)
                        return jnp.einsum("nr,r->n", rp[idx, rh_i & 3], u4_d)

                    return _fn

                s2_boot_flat_jits[b_sz] = _make_boot_split_b(boot_spec)
            else:

                def _make_boot_flat_b(
                    b_loc: int, tp: int, pe: int, bext_s: int, ev: int, meta: int
                ) -> Callable[..., Any]:
                    @jax.jit
                    def _fn(qb_inf: Any, flat_u32: jax.Array) -> jax.Array:
                        tok_bf = lax.bitcast_convert_type(
                            flat_u32[tp : tp + (b_loc * 39 * 128) // 2], jnp.bfloat16
                        ).reshape(b_loc, 39, 128)
                        priv_bf = lax.bitcast_convert_type(
                            flat_u32[pe : pe + (b_loc * 39 * 16) // 2], jnp.bfloat16
                        ).reshape(b_loc, 39, 16)
                        ext_bf = (
                            lax.bitcast_convert_type(
                                flat_u32[bext_s : bext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2],
                                jnp.bfloat16,
                            ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                            if bext_s >= 0
                            else None
                        )
                        ev_u = flat_u32[ev : ev + b_loc * max_ev].reshape(b_loc, max_ev)
                        meta_i = lax.bitcast_convert_type(
                            flat_u32[meta : meta + 2 * b_loc], jnp.int32
                        )
                        el_i = meta_i[0:b_loc]
                        rh_i = meta_i[b_loc : 2 * b_loc]
                        out = forward_model(
                            boot_val_infer_params_to_dict(qb_inf),
                            privq_cfg,
                            tok_bf,
                            tokens_priv_extra_bf16=priv_bf,
                            tokens_ext_bf16=ext_bf,
                            events_u32=ev_u,
                            event_lens=el_i,
                            skip_belief_heads=True,
                            kernel_ops=privq_rkops,
                        )
                        assert out.rank4_logits is not None
                        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                        idx = jnp.arange(b_loc, dtype=jnp.int32)
                        return jnp.einsum("nr,r->n", rp[idx, rh_i & 3], u4_d)

                    return _fn

                s2_boot_flat_jits[b_sz] = _make_boot_flat_b(b_sz, s_tp, s_pe, s_bext, s_ev, s_mt)

    adapter = NativeBeliefSearchAdapter(
        mext,
        pool_obj,
        sp_cpp,
        stage2_actor_fn=_s2_actor_jit,
        stage2_actor_flat_jits=s2_actor_flat_jits,
        stage2_boot_flat_jits=s2_boot_flat_jits,
        stage2_boot_fn=_s2_boot_jit if need_privq_boot else None,
        stage2_vpub_fn=_s2_vpub_jit if cfg.open_leaf_mode == "vpub_actor" else None,
        stage2_vpub_flat_jits=s2_vpub_flat_jits,
        stage2_pub_split_specs=s2_pub_split_specs,
        stage2_boot_split_specs=s2_boot_split_specs,
        vpub_params=vpub_boot,
        actor_params=s2_actor_inf,
        style_actor_params=style_infs,
        rollout_style_mode=cfg.rollout_style_mode,
        rollout_style_all_seats=bool(cfg.rollout_style_all_seats),
        privq_boot_params=privq_boot,
        payoff=u4_np,
        sharding=sh,
        s2_cap=s2_cap,
        s2_buckets=s2_buckets,
        seed=int(cfg.seed),
        bnet_sample_fn=bnet_sample_jit,
        bnet_params=bnet_params,
        infonce_score_fn=infonce_score_jit if use_infonce else None,
        infonce_params=infonce_params if use_infonce else None,
        k_prop=int(cfg.k_prop),
        infonce_temp=float(cfg.infonce_temp),
        infonce_unique_pps=bool(cfg.infonce_unique_pps),
        infonce_min_ess_frac=float(cfg.infonce_min_ess_frac),
        infonce_use_physics=ic_use_physics if use_infonce else False,
        vgrp_oracle=vgrp_mlp,
        open_leaf_mode=cfg.open_leaf_mode,
        oracle_belief=bool(cfg.oracle_belief),
        compact_active_lanes=bool(cfg.compact_active_lanes),
        is_cpu_platform=is_cpu,
    )
    return adapter, vgrp_mlp
