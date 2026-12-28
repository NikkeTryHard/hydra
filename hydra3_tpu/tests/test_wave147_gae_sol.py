"""Wave-147B CPU verification suite: Zero-SparseCore pure-VPU GAE & opt-in zero-gather Gumbel.

Verifies:
1. Bit-exact (0.000e+00 max abs diff) parity of pure-VPU `compute_semimdp_gae` against the
   original gather-based reference across every feature combination (Q-Boost on/off, Decoupled
   critic lambda, `gae_lam_inter`, `V_GRP` full/half/masked, `boot_v_exp_abs`, per-seat
   `u4_seat_b44`, V-trace `q_beh_is_ratio`, 4-seat Q-Boost + `return_opp_cv_trace`, forced
   `legal_counts <= 1` skip, and out-of-range/negative `actor_seat` edge cases).
2. NaN/Inf isolation in `_gather_seat4_f32` and `_barrel_left_roll_axis1_4` (unselected seats
   containing NaN/Inf never contaminate selected seats).
3. Zero `gather(` and zero `scatter(` in both lowered HLO and TPU StableHLO across
   `compute_semimdp_gae` (base, full-feature, c_inter), `compute_vr2_trace_and_gram` (V_GRP),
   and `compute_draw_cv37_trace` (actor-relative rotation).
4. `sample_gumbel_actions_dense_bk(..., compute_chosen_logp=False)`: 0 mismatches in
   `chosen_local`, `chosen_flat`, and `logp_bk` vs `compute_chosen_logp=True`, exact zeros
   for `chosen_logp`, and 0 `gather(` / 0 `scatter(` in lowered HLO & TPU StableHLO.
"""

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


def test_1_semimdp_gae_bit_exact_all_combinations() -> None:
    t0 = time.perf_counter()
    fx = _make_gae_fixture(T=24, B=12, seed=14701)
    base_kw: dict[str, Any] = {
        k: fx[k]
        for k in (
            "actor_seat",
            "rewards4",
            "ds4_pts",
            "term_done",
            "kyoku_done",
            "term_rank4_abs",
            "v_exp",
            "q_chosen",
            "boot_rp_abs",
            "u4",
        )
    }

    configs: list[tuple[str, dict[str, Any]]] = [
        ("base_qboost", {"gamma": 0.99, "gae_lambda": 0.95, "gae_lambda_critic": 1.0}),
        (
            "no_qboost_decoupled_critic",
            {"gamma": 1.0, "gae_lambda": 0.92, "gae_lambda_critic": 0.98, "use_q_boost": False},
        ),
        (
            "gae_lam_inter_050",
            {"gamma": 0.99, "gae_lambda": 0.95, "gae_lam_inter": 0.50, "use_q_boost": True},
        ),
        (
            "gae_lam_inter_000_no_qboost",
            {"gamma": 1.0, "gae_lambda": 0.95, "gae_lam_inter": 0.0, "use_q_boost": False},
        ),
        (
            "vgrp_full",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "kyoku_vgrp_rp_abs": fx["kyoku_vgrp_rp_abs"],
                "vgrp_blend": 1.0,
            },
        ),
        (
            "vgrp_half_boot_v_multi_u4",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "gae_lambda_critic": 0.97,
                "boot_v_exp_abs": fx["boot_v_exp_abs"],
                "kyoku_vgrp_rp_abs": fx["kyoku_vgrp_rp_abs"],
                "vgrp_blend": 0.5,
                "u4_seat_b44": fx["u4_seat_b44"],
            },
        ),
        (
            "vtrace_is_ratio",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "q_beh_is_ratio": fx["q_beh_is_ratio"],
            },
        ),
        (
            "qb4_c_inter_lc_skip_trace",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "gae_lam_inter": 0.50,
                "v_exp4_rel": fx["v_exp4_rel"],
                "q_chosen4_rel": fx["q_chosen4_rel"],
                "opp_cv_scale": 0.73,
                "legal_counts": fx["legal_counts"],
                "return_opp_cv_trace": True,
            },
        ),
        (
            "all_features_on",
            {
                "gamma": 0.985,
                "gae_lambda": 0.94,
                "gae_lambda_critic": 0.99,
                "use_q_boost": True,
                "boot_v_exp_abs": fx["boot_v_exp_abs"],
                "kyoku_vgrp_rp_abs": fx["kyoku_vgrp_rp_abs"],
                "vgrp_blend": 0.65,
                "q_beh_is_ratio": fx["q_beh_is_ratio"],
                "v_exp4_rel": fx["v_exp4_rel"],
                "q_chosen4_rel": fx["q_chosen4_rel"],
                "opp_cv_scale": 0.82,
                "u4_seat_b44": fx["u4_seat_b44"],
                "legal_counts": fx["legal_counts"],
                "return_opp_cv_trace": True,
            },
        ),
    ]

    for label, extra in configs:
        kw = {**base_kw, **extra}
        got = compute_semimdp_gae(**kw)
        ref = _ref_compute_semimdp_gae_gather(**kw)
        _assert_bit_exact_gae(label, got, ref)

    # Edge actor_seat values (negative, out-of-range, int8 dtype) with full qb4 + vtrace + lc_skip
    edge_seats = jnp.asarray(
        np.resize(np.array([-5, -2, -1, 0, 1, 2, 3, 4, 7], dtype=np.int32), (24, 12))
    )
    for dt_name, seat_arr in (("edge_i32", edge_seats), ("edge_i8", edge_seats.astype(jnp.int8))):
        kw_edge = {
            **base_kw,
            "actor_seat": seat_arr,
            "q_beh_is_ratio": fx["q_beh_is_ratio"],
            "v_exp4_rel": fx["v_exp4_rel"],
            "q_chosen4_rel": fx["q_chosen4_rel"],
            "opp_cv_scale": 0.6,
            "legal_counts": fx["legal_counts"],
            "return_opp_cv_trace": True,
        }
        _assert_bit_exact_gae(
            dt_name, compute_semimdp_gae(**kw_edge), _ref_compute_semimdp_gae_gather(**kw_edge)
        )

    print(
        f"[PASS] 1. compute_semimdp_gae 0.000e+00 bit-exact parity across {len(configs) + 2} "
        f"modes (incl. edge s_t) [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_nan_isolation_and_roll_primitives() -> None:
    t0 = time.perf_counter()
    # Unselected seats with NaN / +/-Inf must NEVER contaminate the selected seat!
    arr = jnp.array(
        [
            [1.25, jnp.nan, jnp.inf, -jnp.inf],
            [jnp.nan, -2.5, jnp.inf, jnp.nan],
            [jnp.inf, -jnp.inf, 3.75, jnp.nan],
            [jnp.nan, jnp.inf, -jnp.inf, 0.5],
        ],
        dtype=jnp.float32,
    )
    s_t = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    m_s_bool = jnp.arange(4, dtype=jnp.int32)[None, :] == s_t[:, None]
    got = _gather_seat4_f32(arr, m_s_bool)
    expected = jnp.array([1.25, -2.5, 3.75, 0.5], dtype=jnp.float32)
    assert jnp.all(jnp.isfinite(got)), f"Non-finite leak in _gather_seat4_f32: {got}"
    assert float(jnp.max(jnp.abs(got - expected))) == 0.0

    # Verify both barrel rolls across all signed ints [-6..7]
    s_all = jnp.arange(-6, 8, dtype=jnp.int32)
    B = int(s_all.shape[0])
    b_idx = jnp.arange(B, dtype=jnp.int32)
    rel_offs = jnp.arange(4, dtype=jnp.int32)[None, :]
    rp = jnp.arange(B * 16, dtype=jnp.float32).reshape(B, 4, 4)
    got_l = _barrel_left_roll_axis1_4(rp, s_all)
    ref_l = rp[b_idx[:, None], (s_all[:, None] + rel_offs) & 3]
    assert jnp.array_equal(got_l, ref_l)

    d_rel = jnp.arange(B * 4, dtype=jnp.float32).reshape(B, 4)
    got_r = _barrel_right_roll_last4(d_rel, s_all)
    ref_r = d_rel[b_idx[:, None], (rel_offs - s_all[:, None]) & 3]
    assert jnp.array_equal(got_r, ref_r)
    print(f"[PASS] 2. NaN/Inf isolation & barrel roll primitives [{time.perf_counter() - t0:.2f}s]")


def test_3_hlo_zero_gather_zero_scatter_proof() -> None:
    t0 = time.perf_counter()
    T, B = 512, 128

    def _sd(sh: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(sh, dt)

    base_args = (
        _sd((T, B), jnp.int32),
        _sd((T, B, 4), jnp.float32),
        _sd((T, B, 4), jnp.float32),
        _sd((T, B), jnp.bool_),
        _sd((T, B), jnp.bool_),
        _sd((T, B, 4), jnp.int32),
        _sd((T, B), jnp.float32),
        _sd((T, B), jnp.float32),
        _sd((B, 4, 4), jnp.float32),
        _sd((4,), jnp.float32),
    )

    def _assert_zero_gs(name: str, fn: Any, args: tuple[Any, ...]) -> None:
        hlo = jax.jit(fn).lower(*args).as_text("hlo")
        shlo = jax_export.export(jax.jit(fn), platforms=("tpu",))(*args).mlir_module()
        g_hlo = hlo.count("gather(")
        s_hlo = hlo.count("scatter(")
        g_shlo = shlo.count("stablehlo.gather")
        s_shlo = shlo.count("stablehlo.scatter")
        assert g_hlo == 0 and s_hlo == 0, f"{name}: HLO had gather={g_hlo}, scatter={s_hlo}"
        assert g_shlo == 0 and s_shlo == 0, (
            f"{name}: TPU StableHLO had stablehlo.gather={g_shlo}, stablehlo.scatter={s_shlo}"
        )

    _assert_zero_gs(
        "compute_semimdp_gae(base)",
        lambda a, r, d, td, kd, tr, ve, qc, br, u4: compute_semimdp_gae(
            actor_seat=a,
            rewards4=r,
            ds4_pts=d,
            term_done=td,
            kyoku_done=kd,
            term_rank4_abs=tr,
            v_exp=ve,
            q_chosen=qc,
            boot_rp_abs=br,
            u4=u4,
        ),
        base_args,
    )

    full_args = base_args + (
        _sd((B, 4), jnp.float32),
        _sd((T, B, 4, 4), jnp.float32),
        _sd((T, B), jnp.float32),
        _sd((T, B, 4), jnp.float32),
        _sd((T, B, 4), jnp.float32),
        _sd((B, 4, 4), jnp.float32),
        _sd((T, B), jnp.int32),
    )
    _assert_zero_gs(
        "compute_semimdp_gae(all_features)",
        lambda a, r, d, td, kd, tr, ve, qc, br, u4, bv, vr, isr, ve4, qc4, u44, lc: (
            compute_semimdp_gae(
                actor_seat=a,
                rewards4=r,
                ds4_pts=d,
                term_done=td,
                kyoku_done=kd,
                term_rank4_abs=tr,
                v_exp=ve,
                q_chosen=qc,
                boot_rp_abs=br,
                u4=u4,
                boot_v_exp_abs=bv,
                kyoku_vgrp_rp_abs=vr,
                vgrp_blend=0.7,
                q_beh_is_ratio=isr,
                v_exp4_rel=ve4,
                q_chosen4_rel=qc4,
                u4_seat_b44=u44,
                legal_counts=lc,
                return_opp_cv_trace=True,
            )
        ),
        full_args,
    )

    _assert_zero_gs(
        "compute_semimdp_gae(c_inter+no_qboost)",
        lambda a, r, d, td, kd, tr, ve, qc, br, u4: compute_semimdp_gae(
            actor_seat=a,
            rewards4=r,
            ds4_pts=d,
            term_done=td,
            kyoku_done=kd,
            term_rank4_abs=tr,
            v_exp=ve,
            q_chosen=qc,
            boot_rp_abs=br,
            u4=u4,
            gae_lam_inter=0.5,
            use_q_boost=False,
        ),
        base_args,
    )

    # Sibling scan & rotation helpers in rl_loss.py: also 0 gather / 0 scatter!
    _assert_zero_gs(
        "compute_vr2_trace_and_gram(vgrp)",
        lambda adv, s, td, kd, dch, wl, h, lc, desc, olp, qp, ch, vr: compute_vr2_trace_and_gram(
            adv_raw_tb=adv,
            actor_seat_tb=s,
            term_done_tb=td,
            kyoku_done_tb=kd,
            delta_ch_tb=dch,
            w_lag=wl,
            hero_tb=h,
            legal_counts_tb=lc,
            desc_bk_tb=desc,
            old_lp_tb=olp,
            q_priv_tb=qp,
            ch_local_tb=ch,
            use_vgrp=True,
            vgrp_blend=0.5,
            kyoku_vgrp_rp_abs=vr,
        ),
        (
            _sd((64, B), jnp.float32),
            _sd((64, B), jnp.int32),
            _sd((64, B), jnp.bool_),
            _sd((64, B), jnp.bool_),
            _sd((64, B, 4, 28), jnp.float32),
            _sd((28,), jnp.float32),
            _sd((64, B), jnp.bool_),
            _sd((64, B), jnp.int32),
            _sd((64, B, 32, 16), jnp.int8),
            _sd((64, B, 32), jnp.float32),
            _sd((64, B, 32), jnp.float32),
            _sd((64, B), jnp.int32),
            _sd((64, B, 4, 4), jnp.float32),
        ),
    )

    _assert_zero_gs(
        "compute_draw_cv37_trace(actor_seat_b)",
        lambda dh, ot, u37, ds, dv, act: compute_draw_cv37_trace(
            dh, ot, u37, ds, dv, actor_seat_b=act
        ),
        (
            _sd((B, 37, 4), jnp.float32),
            _sd((B,), jnp.int32),
            _sd((B, 37), jnp.float32),
            _sd((B,), jnp.int32),
            _sd((B,), jnp.bool_),
            _sd((B,), jnp.int32),
        ),
    )

    print(
        "[PASS] 3. HLO + TPU StableHLO proof: 0 gather & 0 scatter across GAE/VR2/DrawCV37 "
        f"[{time.perf_counter() - t0:.2f}s]"
    )


def test_4_gumbel_dense_bk_opt_in_zero_gather() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(14702)
    B, K = 128, 32
    logits = jnp.asarray(rng.normal(0.0, 1.5, size=(B, K)).astype(np.float32))
    lc = jnp.asarray(rng.choice(np.array([1, 2, 3, 7, 14, 32], dtype=np.int32), size=(B,)))
    offs = jnp.asarray(np.cumsum(np.concatenate([[0], np.asarray(lc[:-1])]), dtype=np.int32))
    rk = jax.random.PRNGKey(20261228)

    for temp in (1.0, 0.7, 1.35):
        for cand_offs in (None, offs):
            ch_l_t, ch_f_t, lp_t, ch_lp_t = sample_gumbel_actions_dense_bk(
                rk, logits, cand_offs, lc, temperature=temp
            )
            ch_l_f, ch_f_f, lp_f, ch_lp_f = sample_gumbel_actions_dense_bk(
                rk, logits, cand_offs, lc, temperature=temp, compute_chosen_logp=False
            )
            assert jnp.array_equal(ch_l_t, ch_l_f), f"chosen_local mismatch at temp={temp}"
            assert jnp.array_equal(ch_f_t, ch_f_f), f"chosen_flat mismatch at temp={temp}"
            assert jnp.array_equal(lp_t, lp_f), f"logp_bk mismatch at temp={temp}"
            # Default compute_chosen_logp=True matches exact indexed logp_bk
            ref_lp = lp_t[jnp.arange(B, dtype=jnp.int32), ch_l_t]
            assert float(jnp.max(jnp.abs(ch_lp_t - ref_lp))) == 0.0
            # Opt-in compute_chosen_logp=False returns exact float32 zeros
            assert ch_lp_f.shape == (B,) and ch_lp_f.dtype == jnp.float32
            assert float(jnp.max(jnp.abs(ch_lp_f))) == 0.0

    # HLO & TPU StableHLO verification: 0 gather / 0 scatter when compute_chosen_logp=False
    logits_sd = jax.ShapeDtypeStruct((B, K), jnp.float32)
    lc_sd = jax.ShapeDtypeStruct((B,), jnp.int32)

    fn_true = jax.jit(
        lambda k, lg, l: sample_gumbel_actions_dense_bk(k, lg, None, l, compute_chosen_logp=True)
    )
    fn_false = jax.jit(
        lambda k, lg, l: sample_gumbel_actions_dense_bk(k, lg, None, l, compute_chosen_logp=False)
    )

    hlo_true = fn_true.lower(rk, logits_sd, lc_sd).as_text("hlo")
    hlo_false = fn_false.lower(rk, logits_sd, lc_sd).as_text("hlo")
    shlo_false = jax_export.export(fn_false, platforms=("tpu",))(rk, logits_sd, lc_sd).mlir_module()

    assert hlo_true.count("gather(") == 1
    assert hlo_false.count("gather(") == 0 and hlo_false.count("scatter(") == 0
    assert shlo_false.count("stablehlo.gather") == 0 and shlo_false.count("stablehlo.scatter") == 0

    print(
        "[PASS] 4. sample_gumbel_actions_dense_bk(compute_chosen_logp=False): 0 mismatches, "
        f"0 gather/scatter in HLO & TPU StableHLO [{time.perf_counter() - t0:.2f}s]"
    )


def test_5_sibling_vr2_vgrp_and_draw_cv37_bit_exact() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(14703)
    B = 16
    d_hat = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 37, 4)).astype(np.float32))
    obs_t = jnp.asarray(rng.integers(0, 37, size=(B,), dtype=np.int32))
    u37 = jnp.asarray(rng.integers(0, 4, size=(B, 37)).astype(np.float32))
    d_seat = jnp.asarray(rng.integers(0, 4, size=(B,), dtype=np.int32))
    d_valid = jnp.asarray(rng.integers(0, 2, size=(B,)).astype(np.bool_))
    act_seat = jnp.asarray(rng.integers(0, 4, size=(B,), dtype=np.int32))

    # Compare compute_draw_cv37_trace(..., actor_seat_b=act_seat) against explicit take_along_axis
    unrot = compute_draw_cv37_trace(d_hat, obs_t, u37, d_seat, d_valid, actor_seat_b=None)
    got_rot = compute_draw_cv37_trace(d_hat, obs_t, u37, d_seat, d_valid, actor_seat_b=act_seat)
    rel_for_abs = (jnp.arange(4, dtype=jnp.int32) - (act_seat & 3)[:, None]) & 3
    ref_rot = jnp.take_along_axis(unrot, rel_for_abs, axis=-1)
    assert float(jnp.max(jnp.abs(got_rot - ref_rot))) == 0.0

    # Verify compute_vr2_trace_and_gram with V_GRP matches hand-verified post_start_col masking
    T = 10
    adv_raw = jnp.asarray(rng.normal(0.0, 0.4, size=(T, B)).astype(np.float32))
    seat_tb = jnp.asarray(rng.integers(0, 4, size=(T, B), dtype=np.int32))
    td = jnp.zeros((T, B), dtype=jnp.bool_).at[8, 0].set(True)
    kd = jnp.zeros((T, B), dtype=jnp.bool_).at[4, :].set(True).at[8, :].set(True)
    dch = jnp.asarray(rng.normal(0.0, 0.2, size=(T, B, 4, 28)).astype(np.float32))
    w_lag = jnp.asarray(rng.normal(0.0, 0.1, size=(28,)).astype(np.float32))
    hero = jnp.ones((T, B), dtype=jnp.bool_)
    lc = jnp.full((T, B), 6, dtype=jnp.int32)
    desc = jnp.zeros((T, B, 32, 16), dtype=jnp.int8)
    old_lp = jnp.full((T, B, 32), -1.0e30, dtype=jnp.float32).at[:, :, :6].set(np.log(1.0 / 6.0))
    q_priv = jnp.zeros((T, B, 32), dtype=jnp.float32)
    ch_loc = jnp.zeros((T, B), dtype=jnp.int32)
    vgrp_rp = jnp.zeros((T, B, 4, 4), dtype=jnp.float32).at[4, :, :, :].set(0.25)

    # Compare vgrp_blend=1.0 scaling: at t=4 (kd & ~td & active vgrp_rp), cols 1..27 are zeroed
    # while col 0 (pre-step ura-dora) is preserved identically.
    dch_masked = dch.at[4, :, :, 1:28].set(0.0)
    out_vgrp = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td,
        kyoku_done_tb=kd,
        delta_ch_tb=dch,
        w_lag=w_lag,
        hero_tb=hero,
        legal_counts_tb=lc,
        desc_bk_tb=desc,
        old_lp_tb=old_lp,
        q_priv_tb=q_priv,
        ch_local_tb=ch_loc,
        use_vgrp=True,
        vgrp_blend=1.0,
        kyoku_vgrp_rp_abs=vgrp_rp,
    )
    out_premasked = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td,
        kyoku_done_tb=kd,
        delta_ch_tb=dch_masked,
        w_lag=w_lag,
        hero_tb=hero,
        legal_counts_tb=lc,
        desc_bk_tb=desc,
        old_lp_tb=old_lp,
        q_priv_tb=q_priv,
        ch_local_tb=ch_loc,
        use_vgrp=True,
        vgrp_blend=1.0,
        kyoku_vgrp_rp_abs=vgrp_rp,
    )
    for arr_a, arr_b in zip(out_vgrp, out_premasked):
        assert float(jnp.max(jnp.abs(arr_a - arr_b))) == 0.0
    print(f"[PASS] 5. Sibling DrawCV-37 & VR-2 V_GRP parity [{time.perf_counter() - t0:.2f}s]")


if __name__ == "__main__":
    test_1_semimdp_gae_bit_exact_all_combinations()
    test_2_nan_isolation_and_roll_primitives()
    test_3_hlo_zero_gather_zero_scatter_proof()
    test_4_gumbel_dense_bk_opt_in_zero_gather()
    test_5_sibling_vr2_vgrp_and_draw_cv37_bit_exact()
    print("[ALL PASS] Wave-147B pure-VPU GAE + zero-gather Gumbel suite!")
