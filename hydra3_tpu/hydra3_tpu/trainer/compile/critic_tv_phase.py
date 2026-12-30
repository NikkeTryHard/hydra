from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS


def _critic_tv_phase(
    *,
    B_micro: Any,
    _eval_crit_loss: Any,
    _fetch_replay_batch: Any,
    _maybe_s3_permute_batch: Any,
    _stack_bb: Any,
    _unstack_bb: Any,
    b_sub_tv: Any,
    bb_vert_op: Any,
    can_hoist_crit_eff: Any,
    crit_is_packed: Any,
    crit_ro_w_cfg: Any,
    crit_slab: Any,
    has_draw_cv37_step: Any,
    inv_ncrit: Any,
    max_ev: Any,
    n_crit_mb: Any,
    n_sub_tv: Any,
    privq_bb_keys: Any,
    privq_cfg: Any,
    privq_params: Any,
    rep_aux_init: Any,
    tv_active: Any,
    tv_aux_init: Any,
    tv_fill: Any,
    tv_n_passes: Any,
    tv_ring: Any,
    tv_rng_key: Any,
    tv_weight: Any,
    u4: Any,
    use_contig_tv: Any,
    use_unified_tv: Any,
    z0: Any,
) -> tuple[Any, Any, Any]:
    if use_unified_tv:
        assert tv_ring is not None
        tv_off = 1 if crit_is_packed else 0
        has_tv_ext = bool(
            privq_cfg.has_tok_ext and len(tv_ring) >= (8 + tv_off) and tv_ring[7 + tv_off].ndim == 3
        )
        has_tv_cf = bool(
            privq_cfg.has_cand_feat
            and len(tv_ring) >= (9 + tv_off)
            and tv_ring[8 + tv_off].ndim == 2
            and int(tv_ring[8 + tv_off].shape[-1]) == CAND_FEAT_COLS_V73
        )
        tv_u4_idx = 7 + tv_off + int(has_tv_ext) + int(has_tv_cf)
        has_tv_u4 = bool(len(tv_ring) > tv_u4_idx)

        def _zero_dcv_tv():
            if not has_draw_cv37_step:
                return None
            return (
                jnp.full((B_micro,), -1, dtype=jnp.int8),
                jnp.zeros((B_micro, 37), dtype=jnp.uint8),
                jnp.zeros((B_micro,), dtype=jnp.uint8),
                jnp.zeros((B_micro,), dtype=jnp.bool_),
                jnp.zeros((B_micro, 4), dtype=jnp.float32),
            )

        def _fetch_tv_batch_once(_):
            zeros_b = jnp.zeros((B_micro,), dtype=jnp.float32)
            if use_contig_tv:
                n_pages = jnp.maximum(tv_fill // jnp.int32(b_sub_tv), jnp.int32(1))
                starts = jax.random.randint(
                    tv_rng_key,
                    shape=(n_sub_tv,),
                    minval=0,
                    maxval=n_pages,
                    dtype=jnp.int32,
                ) * jnp.int32(b_sub_tv)

                def _pick(arr: jax.Array) -> jax.Array:
                    if n_sub_tv == 1:
                        return lax.dynamic_slice_in_dim(arr, starts[0], b_sub_tv, axis=0)
                    return jnp.concatenate(
                        [
                            lax.dynamic_slice_in_dim(arr, starts[j], b_sub_tv, axis=0)
                            for j in range(n_sub_tv)
                        ],
                        axis=0,
                    )

                tv_tok_item: Any = (
                    (_pick(tv_ring[0]), _pick(tv_ring[1])) if crit_is_packed else _pick(tv_ring[0])
                )
                return (
                    tv_tok_item,
                    _pick(tv_ring[1 + tv_off]),
                    _pick(tv_ring[2 + tv_off]),
                    _pick(tv_ring[3 + tv_off]),
                    _pick(tv_ring[4 + tv_off]),
                    _pick(tv_ring[5 + tv_off]),
                    _pick(tv_ring[6 + tv_off]),
                    zeros_b,
                    zeros_b,
                    _pick(tv_ring[7 + tv_off]) if has_tv_ext else None,
                    _pick(tv_ring[8 + tv_off]) if has_tv_cf else None,
                    _pick(tv_ring[tv_u4_idx]) if has_tv_u4 else None,
                    _zero_dcv_tv(),
                )
            r_idx = jax.random.randint(
                tv_rng_key,
                shape=(B_micro,),
                minval=0,
                maxval=jnp.maximum(tv_fill, 1),
                dtype=jnp.int32,
            )
            tv_tok_item = (
                (tv_ring[0][r_idx], tv_ring[1][r_idx]) if crit_is_packed else tv_ring[0][r_idx]
            )
            return (
                tv_tok_item,
                tv_ring[1 + tv_off][r_idx],
                tv_ring[2 + tv_off][r_idx],
                tv_ring[3 + tv_off][r_idx],
                tv_ring[4 + tv_off][r_idx],
                tv_ring[5 + tv_off][r_idx],
                tv_ring[6 + tv_off][r_idx],
                zeros_b,
                zeros_b,
                tv_ring[7 + tv_off][r_idx] if has_tv_ext else None,
                tv_ring[8 + tv_off][r_idx] if has_tv_cf else None,
                tv_ring[tv_u4_idx][r_idx] if has_tv_u4 else None,
                _zero_dcv_tv(),
            )

        def _zero_tv_batch(_):
            zeros_b = jnp.zeros((B_micro,), dtype=jnp.float32)
            tv_tok_zero: Any = (
                (
                    jnp.zeros((B_micro, _TOK_TILE_U32_COLS), dtype=tv_ring[0].dtype),
                    jnp.zeros(
                        (B_micro, _TOK_META_ROWS, PUBLIC_WIRE_WIDTH),
                        dtype=tv_ring[1].dtype,
                    ),
                )
                if crit_is_packed
                else jnp.zeros((B_micro, 39, PUBLIC_WIRE_WIDTH), dtype=tv_ring[0].dtype)
            )
            return (
                tv_tok_zero,
                jnp.zeros((B_micro, 39, PRIV_EXTRA_COLS), dtype=tv_ring[1 + tv_off].dtype),
                jnp.zeros((B_micro, max_ev), dtype=tv_ring[2 + tv_off].dtype),
                jnp.zeros((B_micro,), dtype=tv_ring[3 + tv_off].dtype),
                jnp.zeros((B_micro, 16), dtype=tv_ring[4 + tv_off].dtype),
                jnp.zeros((B_micro,), dtype=tv_ring[5 + tv_off].dtype),
                jnp.zeros((B_micro, 4, 4), dtype=tv_ring[6 + tv_off].dtype),
                zeros_b,
                zeros_b,
                (
                    jnp.zeros(
                        (B_micro, 39, TOK_EXT_COLS_V73),
                        dtype=tv_ring[7 + tv_off].dtype,
                    )
                    if has_tv_ext
                    else None
                ),
                (
                    jnp.zeros(
                        (B_micro, CAND_FEAT_COLS_V73),
                        dtype=tv_ring[8 + tv_off].dtype,
                    )
                    if has_tv_cf
                    else None
                ),
                (jnp.broadcast_to(u4[None, :], (B_micro, 4)) if has_tv_u4 else None),
                _zero_dcv_tv(),
            )

        # Pre-slice ONE [B_micro, ...] TV batch strictly OUTSIDE lax.fori_loop so
        # crit_slab NEVER enters lax.cond (zero 2.074 GiB slab copies inside while.7!).
        n_tv_eff = jnp.where(
            tv_active & (tv_n_passes > 0) & (tv_fill > 0), jnp.int32(1), jnp.int32(0)
        )
        tv_batch = lax.cond(n_tv_eff > 0, _fetch_tv_batch_once, _zero_tv_batch, None)
        total_iters = jnp.int32(n_crit_mb) + n_tv_eff
        crit_ro_w_eff = (
            jnp.float32(0.0)
            if crit_ro_w_cfg <= 0.0
            else jnp.where(n_tv_eff > 0, jnp.float32(crit_ro_w_cfg), jnp.float32(1.0))
        )
        start_i = jnp.int32(n_crit_mb) if crit_ro_w_cfg <= 0.0 else jnp.int32(0)

        if crit_slab is None:
            batch_t_tv = _maybe_s3_permute_batch(tv_batch, jnp.int32(n_crit_mb))
            (_, aux_tv), grads_tv = jax.value_and_grad(
                lambda p: _eval_crit_loss(p, batch_t_tv), has_aux=True
            )(privq_params)
            eff_tv_scale = jnp.where(n_tv_eff > 0, tv_weight, z0)
            g_acc_flat = jax.tree.map(lambda g: g * eff_tv_scale, grads_tv)
            rep_sum = rep_aux_init
            tv_sum = {
                "tv_q_mse": jnp.where(n_tv_eff > 0, aux_tv["q_mse"], z0),
                "tv_q_rk4_ce": jnp.where(n_tv_eff > 0, aux_tv["q_act_rk4_ce"], z0),
                "tv_v_rk4_ce": jnp.where(n_tv_eff > 0, aux_tv["v_rk4_ce"], z0),
                "tv_critic_ev": jnp.where(n_tv_eff > 0, aux_tv["critic_ev"], z0),
                "tv_critic_bias": jnp.where(n_tv_eff > 0, aux_tv["critic_bias"], z0),
            }
        elif can_hoist_crit_eff:
            assert bb_vert_op is not None
            sw_q = _stack_bb(privq_params, privq_cfg)
            nbb_q = {k: v for k, v in privq_params.items() if k not in privq_bb_keys}

            def _fori_body_hoisted(i: jax.Array, carry):
                g_acc, rep_s, tv_s = carry
                is_tv = i >= jnp.int32(n_crit_mb)
                rep_batch = _fetch_replay_batch(jnp.minimum(i, jnp.int32(n_crit_mb - 1)))
                batch_t = _maybe_s3_permute_batch(
                    jax.tree.map(lambda t, r: jnp.where(is_tv, t, r), tv_batch, rep_batch),
                    i,
                )

                def _loss_fn(sw_arg, nbb_arg):
                    return _eval_crit_loss({**nbb_arg, "_stacked_backbone_w": sw_arg}, batch_t)

                (_, aux), (g_sw, g_nbb) = jax.value_and_grad(
                    _loss_fn, argnums=(0, 1), has_aux=True
                )(sw_q, nbb_q)
                scale = jnp.where(is_tv, tv_weight, inv_ncrit * crit_ro_w_eff)
                g_sw_new = jax.tree.map(lambda a, g: a + g * scale, g_acc[0], g_sw)
                g_nbb_new = jax.tree.map(lambda a, g: a + g * scale, g_acc[1], g_nbb)
                rep_new = jax.tree.map(lambda s, x: s + jnp.where(is_tv, z0, x), rep_s, aux)
                tv_new = {
                    "tv_q_mse": tv_s["tv_q_mse"] + jnp.where(is_tv, aux["q_mse"], z0),
                    "tv_q_rk4_ce": tv_s["tv_q_rk4_ce"] + jnp.where(is_tv, aux["q_act_rk4_ce"], z0),
                    "tv_v_rk4_ce": tv_s["tv_v_rk4_ce"] + jnp.where(is_tv, aux["v_rk4_ce"], z0),
                    "tv_critic_ev": tv_s["tv_critic_ev"] + jnp.where(is_tv, aux["critic_ev"], z0),
                    "tv_critic_bias": tv_s["tv_critic_bias"]
                    + jnp.where(is_tv, aux["critic_bias"], z0),
                }
                return (g_sw_new, g_nbb_new), rep_new, tv_new

            g_init_h = (
                jax.tree.map(jnp.zeros_like, sw_q),
                jax.tree.map(jnp.zeros_like, nbb_q),
            )
            (g_sw_acc, g_nbb_acc), rep_sum, tv_sum = lax.fori_loop(
                start_i,
                total_iters,
                _fori_body_hoisted,
                (g_init_h, rep_aux_init, tv_aux_init),
            )
            g_bb_q = _unstack_bb(g_sw_acc, privq_cfg)
            if len(g_bb_q) != len(privq_bb_keys):
                g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
            g_acc_flat = {**g_nbb_acc, **g_bb_q}
        else:

            def _fori_body_plain(i: jax.Array, carry):
                g_acc, rep_s, tv_s = carry
                is_tv = i >= jnp.int32(n_crit_mb)
                rep_batch = _fetch_replay_batch(jnp.minimum(i, jnp.int32(n_crit_mb - 1)))
                batch_t = _maybe_s3_permute_batch(
                    jax.tree.map(lambda t, r: jnp.where(is_tv, t, r), tv_batch, rep_batch),
                    i,
                )
                (_, aux), grads = jax.value_and_grad(
                    lambda p: _eval_crit_loss(p, batch_t), has_aux=True
                )(privq_params)
                scale = jnp.where(is_tv, tv_weight, inv_ncrit * crit_ro_w_eff)
                g_new = jax.tree.map(lambda a, g: a + g * scale, g_acc, grads)
                rep_new = jax.tree.map(lambda s, x: s + jnp.where(is_tv, z0, x), rep_s, aux)
                tv_new = {
                    "tv_q_mse": tv_s["tv_q_mse"] + jnp.where(is_tv, aux["q_mse"], z0),
                    "tv_q_rk4_ce": tv_s["tv_q_rk4_ce"] + jnp.where(is_tv, aux["q_act_rk4_ce"], z0),
                    "tv_v_rk4_ce": tv_s["tv_v_rk4_ce"] + jnp.where(is_tv, aux["v_rk4_ce"], z0),
                    "tv_critic_ev": tv_s["tv_critic_ev"] + jnp.where(is_tv, aux["critic_ev"], z0),
                    "tv_critic_bias": tv_s["tv_critic_bias"]
                    + jnp.where(is_tv, aux["critic_bias"], z0),
                }
                return g_new, rep_new, tv_new

            g_init = jax.tree.map(jnp.zeros_like, privq_params)
            g_acc_flat, rep_sum, tv_sum = lax.fori_loop(
                start_i,
                total_iters,
                _fori_body_plain,
                (g_init, rep_aux_init, tv_aux_init),
            )

        mb_aux = jax.tree.map(lambda s: s * inv_ncrit, rep_sum)
        inv_tv = jnp.where(
            n_tv_eff > 0,
            jnp.float32(1.0) / jnp.maximum(n_tv_eff.astype(jnp.float32), jnp.float32(1.0)),
            z0,
        )
        tv_aux = jax.tree.map(lambda s: s * inv_tv, tv_sum)
    else:
        crit_ro_w_sep = (
            jnp.float32(0.0)
            if crit_ro_w_cfg <= 0.0
            else jnp.where(tv_active, jnp.float32(crit_ro_w_cfg), jnp.float32(1.0))
        )
        eff_inv_ncrit = inv_ncrit * crit_ro_w_sep

        def _run_sep_ro(_):
            if can_hoist_crit_eff:
                assert bb_vert_op is not None
                sw_q = _stack_bb(privq_params, privq_cfg)
                nbb_q = {k: v for k, v in privq_params.items() if k not in privq_bb_keys}

                def _scan_body_hoisted(g_acc, idx_i: jax.Array):
                    batch_t = _maybe_s3_permute_batch(_fetch_replay_batch(idx_i), idx_i)

                    def _loss_fn(sw_arg, nbb_arg):
                        return _eval_crit_loss({**nbb_arg, "_stacked_backbone_w": sw_arg}, batch_t)

                    (_, aux), (g_sw, g_nbb) = jax.value_and_grad(
                        _loss_fn, argnums=(0, 1), has_aux=True
                    )(sw_q, nbb_q)
                    g_sw_new = jax.tree.map(lambda a, g: a + g * eff_inv_ncrit, g_acc[0], g_sw)
                    g_nbb_new = jax.tree.map(lambda a, g: a + g * eff_inv_ncrit, g_acc[1], g_nbb)
                    return (g_sw_new, g_nbb_new), aux

                g_init_h = (
                    jax.tree.map(jnp.zeros_like, sw_q),
                    jax.tree.map(jnp.zeros_like, nbb_q),
                )
                (g_sw_acc, g_nbb_acc), aux_stack = lax.scan(
                    _scan_body_hoisted, g_init_h, jnp.arange(n_crit_mb, dtype=jnp.int32)
                )
                g_bb_q = _unstack_bb(g_sw_acc, privq_cfg)
                if len(g_bb_q) != len(privq_bb_keys):
                    g_bb_q = {k: g_bb_q[k] for k in privq_bb_keys}
                g_flat_out = {**g_nbb_acc, **g_bb_q}
            else:

                def _scan_body_plain(g_acc, idx_i: jax.Array):
                    batch_t = _maybe_s3_permute_batch(_fetch_replay_batch(idx_i), idx_i)
                    (_, aux), grads = jax.value_and_grad(
                        lambda p: _eval_crit_loss(p, batch_t), has_aux=True
                    )(privq_params)
                    g_new = jax.tree.map(lambda a, g: a + g * eff_inv_ncrit, g_acc, grads)
                    return g_new, aux

                g_init = jax.tree.map(jnp.zeros_like, privq_params)
                g_flat_out, aux_stack = lax.scan(
                    _scan_body_plain, g_init, jnp.arange(n_crit_mb, dtype=jnp.int32)
                )
            return g_flat_out, jax.tree.map(lambda x: jnp.mean(x, axis=0), aux_stack)

        if crit_slab is None:
            g_acc_flat = jax.tree.map(jnp.zeros_like, privq_params)
            mb_aux = rep_aux_init
        elif crit_ro_w_cfg <= 0.0:
            skip_ro_sep = jnp.bool_(True)
            g_acc_flat, mb_aux = lax.cond(
                skip_ro_sep,
                lambda _: (
                    jax.tree.map(jnp.zeros_like, privq_params),
                    rep_aux_init,
                ),
                _run_sep_ro,
                None,
            )
        else:
            g_acc_flat, mb_aux = _run_sep_ro(None)
        tv_aux = {}
    return g_acc_flat, mb_aux, tv_aux
