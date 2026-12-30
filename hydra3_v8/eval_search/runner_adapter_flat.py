"""Flat actor / V_pub JIT construction for the native belief search adapter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _build_flat_actor_jits(
    cfg: Any,
    *,
    is_v73: bool,
    wire_v: int,
    hero_cfg: Any,
    s2_cap: int,
    s2_buckets: tuple[int, ...],
    max_ev: int,
    s2_actor_cfg: Any,
    s2_actor_inf: Any,
    privq_cfg: Any,
    privq_rkops: dict[str, Any],
    vpub_cfg: Any,
    vpub_rkops: dict[str, Any],
    rkops: dict[str, Any],
    u4_d: Any,
    pool_obj: Any,
) -> tuple[Any, ...]:
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73
    from hydra3_tpu.eval_tpu import (
        _call_slices_fn,
        _flat_slice_span,
        eval_infer_params_to_dict,
    )
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.trainer import boot_val_infer_params_to_dict
    from jax import lax

    from hydra3_v8.eval_search.bank_io import _resolve_vgrp_ckpt_path
    from hydra3_v8.eval_search.constants import (
        _DESC_COL_DECLARE_RIICHI,
        _DESC_COL_KIND,
        _KIND_RIICHI_DISCARD,
    )
    from hydra3_v8.eval_search.host_waves import _FlatBootSplitSpec, _FlatPubSplitSpec
    from hydra3_v8.eval_search.planning import (
        _flat_slice_start,
        _resolve_belief_search_threads,
    )

    s2_actor_flat_words: dict[int, int] = {}
    s2_boot_flat_words: dict[int, int] = {}
    import _mahcu_tpu_ext as mext

    if getattr(mext, "BeliefSearchPool", None) is None:
        raise RuntimeError("`_mahcu_tpu_ext.BeliefSearchPool` missing in this build.")
    n_thr = _resolve_belief_search_threads(int(cfg.num_threads))
    if is_v73:
        sp_cpp = mext.BeliefSearchPool(
            cfg.tables_dir, batch_size=max(512, s2_cap), num_threads=n_thr, wire_version=wire_v
        )
    else:
        sp_cpp = mext.BeliefSearchPool(
            cfg.tables_dir, batch_size=max(512, s2_cap), num_threads=n_thr
        )
    vgrp_path = _resolve_vgrp_ckpt_path(cfg.vgrp_ckpt, hero_cfg.preset)
    vgrp_mlp: Any = None
    if vgrp_path:
        if hasattr(sp_cpp, "load_vgrp"):
            sp_cpp.load_vgrp(vgrp_path)
            print(f"[eval-search-tpu] loaded V_GRP H3GRP2: {vgrp_path}", flush=True)
            vgrp_mlp = vgrp_path
        h3grp_cls = getattr(mext, "H3Grp2Mlp", None)
        if h3grp_cls is not None:
            vgrp_mlp = h3grp_cls()
            vgrp_mlp.load_file(vgrp_path)
    elif cfg.open_leaf_mode == "vgrp_only":
        raise RuntimeError(
            "--open-leaf-mode vgrp_only requires --vgrp-ckpt or auto-detected "
            "v7/v7.2/assets/vgrp_h3grp2*.bin"
        )
    s2_actor_flat_jits: dict[int, Callable[..., Any]] = {}
    s2_boot_flat_jits: dict[int, Callable[..., Any]] = {}
    s2_vpub_flat_jits: dict[int, Callable[..., Any]] = {}
    s2_pub_split_specs: dict[int, _FlatPubSplitSpec] = {}
    s2_boot_split_specs: dict[int, _FlatBootSplitSpec] = {}
    fps_fn = getattr(mext, "flat_part_slices", None)
    fbs_fn = getattr(mext, "flat_boot_slices", None)
    if fps_fn is not None:
        for b_sz in s2_buckets:
            if b_sz < 16:
                continue
            b_slices = _call_slices_fn(fps_fn, b_sz, 0, wire_version=wire_v)
            total_pub_u32 = int(b_slices["total_words"][1])
            s2_actor_flat_words[b_sz] = total_pub_u32
            s_mt = _flat_slice_start(b_slices, "maj_tok_u16")
            n_tok_s2 = (b_sz * 39 * 128) // 2
            n_ext_s2 = (b_sz * 39 * TOK_EXT_COLS_V73) // 2
            n_cf_s2 = (b_sz * 32 * CAND_FEAT_COLS_V73) // 2
            s_mext = (
                _flat_slice_start(b_slices, "maj_tok_ext_u16")
                if (is_v73 and _flat_slice_span(b_slices, "maj_tok_ext_u16") >= n_ext_s2)
                else -1
            )
            s_mcf = (
                _flat_slice_start(b_slices, "maj_cand_feat_u16")
                if (is_v73 and _flat_slice_span(b_slices, "maj_cand_feat_u16") >= n_cf_s2)
                else -1
            )
            s_me = _flat_slice_start(b_slices, "maj_ev_u32")
            s_md = _flat_slice_start(b_slices, "maj_desc_bk_i8")
            s_meta = _flat_slice_start(b_slices, "meta_i32")
            s_tail_pub = min(s_me, s_md, s_meta)
            vpub_bf16_end = (
                max(s_mt + n_tok_s2, s_mext + n_ext_s2) if s_mext >= 0 else (s_mt + n_tok_s2)
            )
            can_split_pub = (
                s_mt >= 0
                and (s_mt + n_tok_s2) <= s_tail_pub
                and (s_mext < 0 or (s_mext + n_ext_s2) <= s_tail_pub)
                and (s_mcf < 0 or (s_mcf + n_cf_s2) <= s_tail_pub)
                and s_tail_pub < total_pub_u32
                and (s_me + b_sz * max_ev) <= total_pub_u32
                and (s_md + (b_sz * 32 * 16) // 4) <= total_pub_u32
                and (s_meta + 2 * b_sz) <= total_pub_u32
            )
            if can_split_pub:
                pub_spec = _FlatPubSplitSpec(
                    b_loc=b_sz,
                    mt=s_mt,
                    mext_s=s_mext,
                    n_ext_u32=n_ext_s2,
                    mcf_s=s_mcf,
                    n_cf_u32=n_cf_s2,
                    me=s_me,
                    max_ev=max_ev,
                    md=s_md,
                    meta=s_meta,
                    s_tail=s_tail_pub,
                    total_words=total_pub_u32,
                    vpub_bf16_end=vpub_bf16_end,
                )
                s2_pub_split_specs[b_sz] = pub_spec

                def _make_actor_split_b(spec: _FlatPubSplitSpec) -> Callable[..., Any]:
                    b_loc = spec.b_loc
                    ev_cols = spec.max_ev
                    mt_bf = spec.mt * 2
                    n_tok_bf = b_loc * 39 * 128
                    mext_bf = spec.mext_s * 2 if spec.mext_s >= 0 else -1
                    n_ext_bf = spec.n_ext_u32 * 2
                    mcf_bf = spec.mcf_s * 2 if spec.mcf_s >= 0 else -1
                    n_cf_bf = spec.n_cf_u32 * 2
                    me_rel = spec.me - spec.s_tail
                    md_rel = spec.md - spec.s_tail
                    meta_rel = spec.meta - spec.s_tail

                    @jax.jit
                    def _fn(
                        h_inf: Any,
                        ban_rii: jax.Array,
                        bf16_1d: jax.Array,
                        tail_u32: jax.Array,
                    ) -> jax.Array:
                        tok_bf = bf16_1d[mt_bf : mt_bf + n_tok_bf].reshape(b_loc, 39, 128)
                        ext_bf = (
                            bf16_1d[mext_bf : mext_bf + n_ext_bf].reshape(
                                b_loc, 39, TOK_EXT_COLS_V73
                            )
                            if mext_bf >= 0
                            else None
                        )
                        cf_bf = (
                            bf16_1d[mcf_bf : mcf_bf + n_cf_bf].reshape(
                                b_loc, 32, CAND_FEAT_COLS_V73
                            )
                            if mcf_bf >= 0
                            else None
                        )
                        ev_u = tail_u32[me_rel : me_rel + b_loc * ev_cols].reshape(b_loc, ev_cols)
                        db_i = lax.bitcast_convert_type(
                            tail_u32[md_rel : md_rel + (b_loc * 32 * 16) // 4], jnp.int8
                        ).reshape(b_loc, 32, 16)
                        meta_i = lax.bitcast_convert_type(
                            tail_u32[meta_rel : meta_rel + 2 * b_loc], jnp.int32
                        )
                        el_i = meta_i[0:b_loc]
                        lc_safe = jnp.maximum(meta_i[b_loc : 2 * b_loc], jnp.int32(1))
                        out = forward_model(
                            eval_infer_params_to_dict(h_inf),
                            s2_actor_cfg,
                            tok_bf,
                            tokens_ext_bf16=ext_bf,
                            events_u32=ev_u,
                            event_lens=el_i,
                            desc_bk=db_i,
                            cand_feat_bf16=cf_bf,
                            legal_counts=lc_safe,
                            return_dense_bk=True,
                            skip_value_head=True,
                            skip_belief_heads=True,
                            kernel_ops=rkops,
                        )
                        assert out.action_logits is not None
                        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
                        is_rii_a = (
                            db_i[:, :, _DESC_COL_KIND] == jnp.int8(_KIND_RIICHI_DISCARD)
                        ) | (db_i[:, :, _DESC_COL_DECLARE_RIICHI] > jnp.int8(0))
                        non_rii_ok = valid & (~is_rii_a)
                        apply_ban = ban_rii.astype(jnp.bool_) & jnp.any(non_rii_ok, axis=-1)
                        eff_valid = jnp.where(apply_ban[:, None], non_rii_ok, valid)
                        return jnp.argmax(
                            jnp.where(
                                eff_valid,
                                out.action_logits.astype(jnp.float32),
                                jnp.float32(-1.0e30),
                            ),
                            axis=-1,
                        ).astype(jnp.int32)

                    return _fn

                s2_actor_flat_jits[b_sz] = _make_actor_split_b(pub_spec)

                if cfg.open_leaf_mode == "vpub_actor":

                    def _make_vpub_split_b(spec: _FlatPubSplitSpec) -> Callable[..., Any]:
                        b_loc = spec.b_loc
                        ev_cols = spec.max_ev
                        mt_bf = spec.mt * 2
                        n_tok_bf = b_loc * 39 * 128
                        mext_bf = spec.mext_s * 2 if spec.mext_s >= 0 else -1
                        n_ext_bf = spec.n_ext_u32 * 2

                        @jax.jit
                        def _fn(
                            vp_inf: Any,
                            vpub_bf16_1d: jax.Array,
                            ev_u32_1d: jax.Array,
                            el_i32_1d: jax.Array,
                        ) -> jax.Array:
                            tok_bf = vpub_bf16_1d[mt_bf : mt_bf + n_tok_bf].reshape(b_loc, 39, 128)
                            ext_bf = (
                                vpub_bf16_1d[mext_bf : mext_bf + n_ext_bf].reshape(
                                    b_loc, 39, TOK_EXT_COLS_V73
                                )
                                if mext_bf >= 0
                                else None
                            )
                            ev_u = ev_u32_1d.reshape(b_loc, ev_cols)
                            out = forward_model(
                                boot_val_infer_params_to_dict(vp_inf),
                                vpub_cfg,
                                tok_bf,
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i32_1d,
                                skip_value_head=False,
                                skip_belief_heads=True,
                                kernel_ops=vpub_rkops,
                            )
                            assert out.rank4_logits is not None
                            rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                            return jnp.einsum("nsr,r->ns", rp, u4_d)

                        return _fn

                    s2_vpub_flat_jits[b_sz] = _make_vpub_split_b(pub_spec)
            else:

                def _make_actor_flat_b(
                    b_loc: int,
                    mt: int,
                    mext_s: int,
                    mcf_s: int,
                    me: int,
                    md: int,
                    meta: int,
                ) -> Callable[..., Any]:
                    @jax.jit
                    def _fn(h_inf: Any, flat_u32: jax.Array, ban_rii: jax.Array) -> jax.Array:
                        tok_bf = lax.bitcast_convert_type(
                            flat_u32[mt : mt + (b_loc * 39 * 128) // 2], jnp.bfloat16
                        ).reshape(b_loc, 39, 128)
                        ext_bf = (
                            lax.bitcast_convert_type(
                                flat_u32[mext_s : mext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2],
                                jnp.bfloat16,
                            ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                            if mext_s >= 0
                            else None
                        )
                        cf_bf = (
                            lax.bitcast_convert_type(
                                flat_u32[mcf_s : mcf_s + (b_loc * 32 * CAND_FEAT_COLS_V73) // 2],
                                jnp.bfloat16,
                            ).reshape(b_loc, 32, CAND_FEAT_COLS_V73)
                            if mcf_s >= 0
                            else None
                        )
                        ev_u = flat_u32[me : me + b_loc * max_ev].reshape(b_loc, max_ev)
                        db_i = lax.bitcast_convert_type(
                            flat_u32[md : md + (b_loc * 32 * 16) // 4], jnp.int8
                        ).reshape(b_loc, 32, 16)
                        meta_i = lax.bitcast_convert_type(
                            flat_u32[meta : meta + 2 * b_loc], jnp.int32
                        )
                        el_i = meta_i[0:b_loc]
                        lc_safe = jnp.maximum(meta_i[b_loc : 2 * b_loc], jnp.int32(1))
                        out = forward_model(
                            eval_infer_params_to_dict(h_inf),
                            s2_actor_cfg,
                            tok_bf,
                            tokens_ext_bf16=ext_bf,
                            events_u32=ev_u,
                            event_lens=el_i,
                            desc_bk=db_i,
                            cand_feat_bf16=cf_bf,
                            legal_counts=lc_safe,
                            return_dense_bk=True,
                            skip_value_head=True,
                            skip_belief_heads=True,
                            kernel_ops=rkops,
                        )
                        assert out.action_logits is not None
                        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
                        is_rii_a = (
                            db_i[:, :, _DESC_COL_KIND] == jnp.int8(_KIND_RIICHI_DISCARD)
                        ) | (db_i[:, :, _DESC_COL_DECLARE_RIICHI] > jnp.int8(0))
                        non_rii_ok = valid & (~is_rii_a)
                        apply_ban = ban_rii.astype(jnp.bool_) & jnp.any(non_rii_ok, axis=-1)
                        eff_valid = jnp.where(apply_ban[:, None], non_rii_ok, valid)
                        return jnp.argmax(
                            jnp.where(
                                eff_valid,
                                out.action_logits.astype(jnp.float32),
                                jnp.float32(-1.0e30),
                            ),
                            axis=-1,
                        ).astype(jnp.int32)

                    return _fn

                s2_actor_flat_jits[b_sz] = _make_actor_flat_b(
                    b_sz, s_mt, s_mext, s_mcf, s_me, s_md, s_meta
                )

                if cfg.open_leaf_mode == "vpub_actor":

                    def _make_vpub_flat_b(
                        b_loc: int, mt: int, mext_s: int, me: int, meta: int
                    ) -> Callable[..., Any]:
                        @jax.jit
                        def _fn(vp_inf: Any, flat_u32: jax.Array) -> jax.Array:
                            tok_bf = lax.bitcast_convert_type(
                                flat_u32[mt : mt + (b_loc * 39 * 128) // 2], jnp.bfloat16
                            ).reshape(b_loc, 39, 128)
                            ext_bf = (
                                lax.bitcast_convert_type(
                                    flat_u32[
                                        mext_s : mext_s + (b_loc * 39 * TOK_EXT_COLS_V73) // 2
                                    ],
                                    jnp.bfloat16,
                                ).reshape(b_loc, 39, TOK_EXT_COLS_V73)
                                if mext_s >= 0
                                else None
                            )
                            ev_u = flat_u32[me : me + b_loc * max_ev].reshape(b_loc, max_ev)
                            el_i = lax.bitcast_convert_type(
                                flat_u32[meta : meta + b_loc], jnp.int32
                            )
                            out = forward_model(
                                boot_val_infer_params_to_dict(vp_inf),
                                vpub_cfg,
                                tok_bf,
                                tokens_ext_bf16=ext_bf,
                                events_u32=ev_u,
                                event_lens=el_i,
                                skip_value_head=False,
                                skip_belief_heads=True,
                                kernel_ops=vpub_rkops,
                            )
                            assert out.rank4_logits is not None
                            rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
                            return jnp.einsum("nsr,r->ns", rp, u4_d)

                        return _fn

                    s2_vpub_flat_jits[b_sz] = _make_vpub_flat_b(b_sz, s_mt, s_mext, s_me, s_meta)
    return (
        pool_obj,
        sp_cpp,
        vgrp_mlp,
        s2_actor_flat_words,
        s2_boot_flat_words,
        s2_actor_flat_jits,
        s2_boot_flat_jits,
        s2_vpub_flat_jits,
        s2_pub_split_specs,
        s2_boot_split_specs,
        fbs_fn,
        mext,
    )
