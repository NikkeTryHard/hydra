from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import payoff_vector
from hydra3_tpu.rl_loss import (
    GaeOutputs,
    _barrel_left_roll_axis1_4,
    _barrel_right_roll_last4,
    _gather_seat4_f32,
    compute_draw_cv37_trace,
    compute_semimdp_gae,
    compute_vr2_trace_and_gram,
    sample_gumbel_actions_dense_bk,
)
from jax import export as jax_export
from jax import lax


def _ref_compute_semimdp_gae_gather(
    *,
    actor_seat: jax.Array,
    rewards4: jax.Array,
    ds4_pts: jax.Array,
    term_done: jax.Array,
    kyoku_done: jax.Array,
    term_rank4_abs: jax.Array,
    v_exp: jax.Array,
    q_chosen: jax.Array,
    boot_rp_abs: jax.Array,
    u4: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array | None = None,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array | None = None,
    v_exp4_rel: jax.Array | None = None,
    q_chosen4_rel: jax.Array | None = None,
    opp_cv_scale: float | jax.Array = 1.0,
    u4_seat_b44: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_opp_cv_trace: bool = False,
) -> GaeOutputs | tuple[GaeOutputs, jax.Array]:
    """Pre-Wave-147B gather-based reference implementation of `compute_semimdp_gae`."""
    B = actor_seat.shape[1]
    u4_f = u4.astype(jnp.float32)
    u4_eff = u4_seat_b44.astype(jnp.float32) if u4_seat_b44 is not None else u4_f[None, None, :]
    use_vgrp = (kyoku_vgrp_rp_abs is not None) and (float(vgrp_blend) > 0.0)
    use_is_trace = q_beh_is_ratio is not None
    use_qb4 = (v_exp4_rel is not None) and (q_chosen4_rel is not None)
    use_lc_skip = legal_counts is not None
    opp_cv_s: jax.Array | None = jnp.asarray(opp_cv_scale, dtype=jnp.float32) if use_qb4 else None
    vgrp_b = float(min(max(vgrp_blend, 0.0), 1.0))
    use_c_inter = (not use_vgrp) and (gae_lam_inter is not None)
    c_inter: jax.Array | None = (
        jnp.asarray(gae_lam_inter, dtype=jnp.float32) / jnp.float32(max(float(gae_lambda), 1.0e-6))
        if use_c_inter
        else None
    )
    if boot_v_exp_abs is not None:
        init_nv = boot_v_exp_abs.astype(jnp.float32)
    else:
        init_nv = jnp.sum(boot_rp_abs * u4_eff, axis=-1)
    init_carry_base = (
        jnp.zeros((B, 4), dtype=jnp.float32),
        jnp.zeros((B, 4), dtype=jnp.float32),
        init_nv,
        jnp.zeros((B, 4), dtype=jnp.float32),
        boot_rp_abs.astype(jnp.float32),
        jnp.zeros((B, 4), dtype=jnp.float32),
        jnp.zeros((B, 4), dtype=jnp.bool_),
        jnp.ones((B, 4), dtype=jnp.float32),
    )
    init_carry: tuple[jax.Array, ...] = (
        init_carry_base
        + (
            jnp.zeros((B, 4), dtype=jnp.float32),
            jnp.zeros((B, 4), dtype=jnp.float32),
        )
        if use_qb4
        else init_carry_base
    )

    b_idx = jnp.arange(B, dtype=jnp.int32)
    rel_offs = jnp.arange(4, dtype=jnp.int32)[None, :]

    def _rev_step(carry: tuple[jax.Array, ...], xs: tuple[jax.Array, ...]):
        if use_qb4:
            gae_a, gae_c, nv, ar, rp, kp, kres, c_next, opp_cv_ar, opp_cv_gae = carry
        else:
            gae_a, gae_c, nv, ar, rp, kp, kres, c_next = carry
            opp_cv_ar = None
            opp_cv_gae = None
        s_t, rew_t, ds_t, tdone_t, kdone_t, trk_t, v_t, q_t = xs[:8]
        xs_idx = 8
        if use_vgrp:
            vgrp_rp_t = xs[xs_idx]
            xs_idx += 1
        else:
            vgrp_rp_t = None
        if use_is_trace:
            is_rat_t = xs[xs_idx]
            xs_idx += 1
        else:
            is_rat_t = None
        if use_qb4:
            ve4_t = xs[xs_idx]
            qc4_t = xs[xs_idx + 1]
            xs_idx += 2
        else:
            ve4_t = None
            qc4_t = None
        if use_lc_skip:
            lc_t = xs[xs_idx]
            is_forced = lc_t.astype(jnp.int32) <= 1
        else:
            is_forced = None

        td_b = tdone_t[:, None]
        gae_a = jnp.where(td_b, 0.0, gae_a)
        gae_c = jnp.where(td_b, 0.0, gae_c)
        nv = jnp.where(td_b, 0.0, nv)
        ar = jnp.where(td_b, 0.0, ar)
        if use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None):
            opp_cv_ar = jnp.where(td_b, 0.0, opp_cv_ar)
            opp_cv_gae = jnp.where(td_b, 0.0, opp_cv_gae)
        if use_is_trace:
            c_next = jnp.where(td_b, jnp.float32(1.0), c_next)
        term_oh = jax.nn.one_hot(jnp.clip(trk_t, 0, 3), 4, dtype=jnp.float32)
        rp = jnp.where(td_b[:, :, None], term_oh, rp)

        is_kyoku = (tdone_t | kdone_t)[:, None]
        kp = jnp.where(is_kyoku, 0.0, kp)
        kres = jnp.where(is_kyoku, True, kres)
        if use_vgrp and (vgrp_rp_t is not None):
            kd_only = (kdone_t & (~tdone_t))[:, None]
            vgrp_rp_f = vgrp_rp_t.astype(jnp.float32)
            kd_vgrp = kd_only & (jnp.sum(vgrp_rp_f, axis=(-1, -2)) > 0.5)[:, None]
            vgrp_u = jnp.sum(vgrp_rp_f * u4_eff, axis=-1)
            gae_a = jnp.where(kd_vgrp, (1.0 - vgrp_b) * gae_a, gae_a)
            gae_c = jnp.where(kd_vgrp, (1.0 - vgrp_b) * gae_c, gae_c)
            nv = jnp.where(kd_vgrp, (1.0 - vgrp_b) * nv + vgrp_b * vgrp_u, nv)
            ar = jnp.where(kd_vgrp, (1.0 - vgrp_b) * ar, ar)
            if use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None):
                opp_cv_ar = jnp.where(kd_vgrp, (1.0 - vgrp_b) * opp_cv_ar, opp_cv_ar)
                opp_cv_gae = jnp.where(kd_vgrp, (1.0 - vgrp_b) * opp_cv_gae, opp_cv_gae)
            rp = jnp.where(kd_vgrp[:, :, None], (1.0 - vgrp_b) * rp + vgrp_b * vgrp_rp_f, rp)
        elif c_inter is not None:
            kd_only = (kdone_t & (~tdone_t))[:, None]
            gae_a = jnp.where(kd_only, c_inter * gae_a, gae_a)
            if use_qb4 and (opp_cv_gae is not None):
                opp_cv_gae = jnp.where(kd_only, c_inter * opp_cv_gae, opp_cv_gae)

        ar = ar + rew_t
        kp = kp + ds_t

        ar_s = ar[b_idx, s_t]
        nv_s = nv[b_idx, s_t]
        gae_a_s = gae_a[b_idx, s_t]
        gae_c_s = gae_c[b_idx, s_t]
        if use_is_trace:
            c_next_s = c_next[b_idx, s_t]
            gae_a_eff = c_next_s * gae_a_s
            gae_c_eff = c_next_s * gae_c_s
        else:
            c_next_s = None
            gae_a_eff = gae_a_s
            gae_c_eff = gae_c_s

        if use_q_boost:
            delta_plus = ar_s + gamma * nv_s - q_t
            trace_a = delta_plus + (gamma * gae_lambda) * gae_a_eff
            trace_c = delta_plus + (gamma * gae_lambda_critic) * gae_c_eff
            adv_t = (q_t - v_t) + trace_a
            ret_t = q_t + trace_c
        else:
            delta = ar_s + gamma * nv_s - v_t
            trace_a = delta + (gamma * gae_lambda) * gae_a_eff
            trace_c = delta + (gamma * gae_lambda_critic) * gae_c_eff
            adv_t = trace_a
            ret_t = trace_c + v_t

        seat_mask = jax.nn.one_hot(s_t, 4, dtype=jnp.bool_)
        if is_forced is not None:
            adv_t = jnp.where(is_forced, jnp.float32(0.0), adv_t)
            ret_t = jnp.where(
                is_forced,
                ar_s + gamma * nv_s + (gamma * gae_lambda_critic) * gae_c_eff,
                ret_t,
            )
            seat_mask = seat_mask & (~is_forced[:, None])
        gae_a = jnp.where(seat_mask, trace_a[:, None], gae_a)
        gae_c = jnp.where(seat_mask, trace_c[:, None], gae_c)
        ar = jnp.where(seat_mask, 0.0, ar)
        nv = jnp.where(seat_mask, v_t[:, None], nv)
        if use_is_trace and (is_rat_t is not None):
            c_t = jnp.minimum(
                jnp.float32(1.0), jnp.maximum(is_rat_t.astype(jnp.float32), jnp.float32(0.0))
            )
            c_next = jnp.where(seat_mask, c_t[:, None], c_next)

        opp_trace_unit: jax.Array | None = None
        if (
            use_qb4
            and (opp_cv_ar is not None)
            and (opp_cv_gae is not None)
            and (ve4_t is not None)
            and (qc4_t is not None)
            and (opp_cv_s is not None)
        ):
            opp_cv_ar_s = opp_cv_ar[b_idx, s_t]
            opp_cv_gae_s = opp_cv_gae[b_idx, s_t]
            opp_cv_gae_eff = (c_next_s * opp_cv_gae_s) if (c_next_s is not None) else opp_cv_gae_s
            opp_trace_unit = opp_cv_ar_s + (gamma * gae_lambda) * opp_cv_gae_eff
            if is_forced is not None:
                opp_trace_unit = jnp.where(is_forced, jnp.float32(0.0), opp_trace_unit)
            adv_t = adv_t + opp_cv_s * opp_trace_unit
            opp_cv_ar = jnp.where(seat_mask, 0.0, opp_cv_ar)
            opp_cv_gae = jnp.where(seat_mask, opp_trace_unit[:, None], opp_cv_gae)

            valid_seat = (s_t >= 0) & (s_t < 4)
            if is_forced is not None:
                valid_seat = valid_seat & (~is_forced)
            s_safe = jnp.where(valid_seat, s_t & 3, 0)
            opp_mask4 = jnp.asarray((0.0, 1.0, 1.0, 1.0), dtype=jnp.float32)[None, :]
            d_rel4_unit = (qc4_t.astype(jnp.float32) - ve4_t.astype(jnp.float32)) * opp_mask4
            d_rel4_unit = jnp.where(valid_seat[:, None], d_rel4_unit, jnp.float32(0.0))
            rel_for_abs = (rel_offs - s_safe[:, None]) & 3
            d_abs4_unit = d_rel4_unit[b_idx[:, None], rel_for_abs]
            opp_cv_ar = opp_cv_ar - d_abs4_unit

        abs_for_rel = (s_t[:, None] + rel_offs) & 3
        rk4_rel = rp[b_idx[:, None], abs_for_rel]
        hlg_tgt = kp[b_idx, s_t]
        hlg_mask = kres[b_idx, s_t].astype(jnp.float32)

        next_carry: tuple[jax.Array, ...] = (
            (gae_a, gae_c, nv, ar, rp, kp, kres, c_next, opp_cv_ar, opp_cv_gae)
            if (use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None))
            else (gae_a, gae_c, nv, ar, rp, kp, kres, c_next)
        )
        if return_opp_cv_trace and (opp_trace_unit is not None):
            return next_carry, (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask, opp_trace_unit)
        return next_carry, (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask)

    scan_xs_list: list[jax.Array] = [
        actor_seat,
        rewards4,
        ds4_pts,
        term_done,
        kyoku_done,
        term_rank4_abs,
        v_exp,
        q_chosen,
    ]
    if use_vgrp:
        assert kyoku_vgrp_rp_abs is not None
        scan_xs_list.append(kyoku_vgrp_rp_abs)
    if use_is_trace:
        assert q_beh_is_ratio is not None
        scan_xs_list.append(q_beh_is_ratio)
    if use_qb4:
        assert v_exp4_rel is not None and q_chosen4_rel is not None
        scan_xs_list.append(v_exp4_rel)
        scan_xs_list.append(q_chosen4_rel)
    if use_lc_skip:
        assert legal_counts is not None
        scan_xs_list.append(legal_counts)
    _, scan_out = lax.scan(_rev_step, init_carry, tuple(scan_xs_list), reverse=True)
    if return_opp_cv_trace and use_qb4:
        adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask, opp_cv_unit_tb = scan_out
        return (
            GaeOutputs(
                adv_td=adv_td,
                returns=returns,
                rank4_soft_tgt=rank4_soft_tgt,
                hlgauss_tgt=hlgauss_tgt,
                hlgauss_mask=hlgauss_mask,
            ),
            opp_cv_unit_tb,
        )
    adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask = scan_out
    gae_out = GaeOutputs(
        adv_td=adv_td,
        returns=returns,
        rank4_soft_tgt=rank4_soft_tgt,
        hlgauss_tgt=hlgauss_tgt,
        hlgauss_mask=hlgauss_mask,
    )
    if return_opp_cv_trace:
        return gae_out, jnp.zeros_like(adv_td)
    return gae_out


def _make_gae_fixture(T: int = 24, B: int = 12, seed: int = 14701) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)

    actor_seat_np = rng.integers(0, 4, size=(T, B), dtype=np.int32)
    term_done_np = np.zeros((T, B), dtype=np.bool_)
    kyoku_done_np = np.zeros((T, B), dtype=np.bool_)
    # Mix early kyoku resets, terminal resets, simultaneous td & kd, and truncated vs terminal tails.
    kyoku_done_np[4, :] = True
    kyoku_done_np[9, ::2] = True
    term_done_np[9, 1::2] = True
    kyoku_done_np[14, :] = True
    term_done_np[14, ::3] = True
    kyoku_done_np[19, 1::2] = True
    term_done_np[T - 1, : B // 2] = False
    term_done_np[T - 1, B // 2 :] = True

    term_rk4_np = np.zeros((T, B, 4), dtype=np.int32)
    for t in range(T):
        for b in range(B):
            term_rk4_np[t, b] = rng.permutation(4).astype(np.int32)
    ds4_np = rng.normal(0.0, 2800.0, size=(T, B, 4)).astype(np.float32)
    rewards4_np = np.where(
        term_done_np[..., None],
        u4_np[term_rk4_np],
        rng.normal(0.0, 0.02, size=(T, B, 4)).astype(np.float32),
    )

    v_exp_np = rng.normal(0.04, 0.40, size=(T, B)).astype(np.float32)
    q_ch_np = v_exp_np + rng.normal(0.0, 0.22, size=(T, B)).astype(np.float32)
    v_exp4_np = rng.normal(0.0, 0.35, size=(T, B, 4)).astype(np.float32)
    q_ch4_np = v_exp4_np + rng.normal(0.0, 0.25, size=(T, B, 4)).astype(np.float32)
    v_exp4_np[:, :, 0] = v_exp_np
    q_ch4_np[:, :, 0] = q_ch_np

    boot_raw = rng.uniform(0.05, 1.0, size=(B, 4, 4)).astype(np.float32)
    boot_rp_np = boot_raw / np.sum(boot_raw, axis=-1, keepdims=True)
    boot_v_np = rng.normal(0.0, 0.5, size=(B, 4)).astype(np.float32)

    vgrp_raw = rng.uniform(0.05, 1.0, size=(T, B, 4, 4)).astype(np.float32)
    vgrp_norm = vgrp_raw / np.sum(vgrp_raw, axis=-1, keepdims=True)
    # Leave some kyoku_done rows as all-zeros to exercise the kd_vgrp active-row guard.
    vgrp_active_mask = (kyoku_done_np & (~term_done_np)) & (
        (np.arange(T)[:, None] + np.arange(B)[None, :]) % 3 != 0
    )
    vgrp_rp_np = np.where(vgrp_active_mask[..., None, None], vgrp_norm, np.float32(0.0))

    u4_b44_np = np.broadcast_to(u4_np[None, None, :], (B, 4, 4)).copy()
    u4_b44_np += rng.normal(0.0, 0.15, size=(B, 4, 4)).astype(np.float32)

    is_ratio_np = rng.choice(
        np.array([-0.1, 0.0, 0.25, 0.7, 1.0, 1.8, 3.0], dtype=np.float32), size=(T, B)
    )
    lc_np = rng.choice(np.array([1, 1, 2, 5, 14], dtype=np.int32), size=(T, B))

    return {
        "actor_seat": jnp.asarray(actor_seat_np),
        "rewards4": jnp.asarray(rewards4_np),
        "ds4_pts": jnp.asarray(ds4_np),
        "term_done": jnp.asarray(term_done_np),
        "kyoku_done": jnp.asarray(kyoku_done_np),
        "term_rank4_abs": jnp.asarray(term_rk4_np),
        "v_exp": jnp.asarray(v_exp_np),
        "q_chosen": jnp.asarray(q_ch_np),
        "boot_rp_abs": jnp.asarray(boot_rp_np),
        "u4": jnp.asarray(u4_np),
        "boot_v_exp_abs": jnp.asarray(boot_v_np),
        "kyoku_vgrp_rp_abs": jnp.asarray(vgrp_rp_np),
        "q_beh_is_ratio": jnp.asarray(is_ratio_np),
        "v_exp4_rel": jnp.asarray(v_exp4_np),
        "q_chosen4_rel": jnp.asarray(q_ch4_np),
        "u4_seat_b44": jnp.asarray(u4_b44_np),
        "legal_counts": jnp.asarray(lc_np),
    }


def _assert_bit_exact_gae(label: str, got: Any, ref: Any) -> None:
    if isinstance(ref, tuple) and not isinstance(ref, GaeOutputs):
        got_gae, got_opp = got
        ref_gae, ref_opp = ref
        _assert_bit_exact_gae(label, got_gae, ref_gae)
        diff_opp = float(jnp.max(jnp.abs(got_opp - ref_opp)))
        assert diff_opp == 0.0, f"{label}.opp_cv_unit_tb max_abs={diff_opp:.3e} (expected 0.0)"
        return
    for name, g_arr, r_arr in zip(
        ("adv_td", "returns", "rank4_soft_tgt", "hlgauss_tgt", "hlgauss_mask"), got, ref
    ):
        diff = float(jnp.max(jnp.abs(g_arr - r_arr)))
        assert diff == 0.0, f"{label}.{name} max_abs={diff:.3e} (expected 0.0)"


__all__ = [
    "Any",
    "GaeOutputs",
    "_assert_bit_exact_gae",
    "_barrel_left_roll_axis1_4",
    "_barrel_right_roll_last4",
    "_gather_seat4_f32",
    "_make_gae_fixture",
    "_ref_compute_semimdp_gae_gather",
    "compute_draw_cv37_trace",
    "compute_semimdp_gae",
    "compute_vr2_trace_and_gram",
    "jax",
    "jax_export",
    "jnp",
    "lax",
    "np",
    "os",
    "payoff_vector",
    "sample_gumbel_actions_dense_bk",
    "time",
]
