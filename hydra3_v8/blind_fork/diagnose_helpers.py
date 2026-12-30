"""Defensive-MIS/joint-DFA truth sampling and calibration offset helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from hydra3_v8.joint_dfa_proposal import split_defensive_mis_budget


def _compute_weighted_dealin_batch(
    mext: Any,
    sp: Any,
    sb_c: list[bytes],
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    seed_c: int,
    u4: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact weighted deal-in stats without resampling away non-uniform world weights."""
    g_cnt = len(sb_c)
    w_arr = np.asarray(worlds, dtype=np.uint8)
    wv_arr = np.asarray(wv, dtype=np.uint8)
    wt_arr = np.asarray(weights, dtype=np.float64)
    vb = (wv_arr > 0) & np.isfinite(wt_arr) & (wt_arr > 0.0)
    any_v = np.any(vb, axis=-1, keepdims=True)
    w_max = np.max(np.where(vb, wt_arr, -np.inf), axis=-1, keepdims=True)
    w_min = np.min(np.where(vb, wt_arr, np.inf), axis=-1, keepdims=True)
    has_nonunif = bool(np.any(any_v & ((w_max - w_min) > 1.0e-6 * np.maximum(np.abs(w_max), 1.0))))
    if not has_nonunif:
        inj = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_c,
            np.ascontiguousarray(w_arr, dtype=np.uint8),
            np.ascontiguousarray(wv_arr, dtype=np.uint8),
            seed=seed_c,
            payoff=u4,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=False,
        )
        return (
            np.asarray(inj["deal_in_prob"], dtype=np.float32),
            np.asarray(inj["expected_ron_pts"], dtype=np.float32),
            np.asarray(inj["ron_util_delta"], dtype=np.float32),
            np.asarray(inj["ron_util_delta_red5"], dtype=np.float32),
        )

    pw_out = np.zeros((g_cnt, 34), dtype=np.float64)
    pts_num = np.zeros((g_cnt, 34), dtype=np.float64)
    du_out = np.zeros((g_cnt, 34), dtype=np.float64)
    dur5_out = np.zeros((g_cnt, 3), dtype=np.float64)
    g_ids, k_ids = np.nonzero(vb)
    if g_ids.size == 0:
        return (
            pw_out.astype(np.float32),
            pts_num.astype(np.float32),
            du_out.astype(np.float32),
            dur5_out.astype(np.float32),
        )
    w_sums = np.sum(np.where(vb, wt_arr, 0.0), axis=1)
    p_norm = wt_arr[g_ids, k_ids] / np.maximum(w_sums[g_ids], 1.0e-30)
    sb_flat = [sb_c[int(g)] for g in g_ids.tolist()]
    w_flat = np.ascontiguousarray(w_arr[g_ids, k_ids][:, None, :, :], dtype=np.uint8)
    wv_flat = np.ones((int(g_ids.size), 1), dtype=np.uint8)
    inj = mext.inject_worlds_priv_extra_and_dealin_batch(
        sp,
        sb_flat,
        w_flat,
        wv_flat,
        seed=seed_c,
        payoff=u4,
        compute_dealin=True,
        compute_ron_util=True,
        encode_priv_extra=False,
    )
    di_f = np.asarray(inj["deal_in_prob"], dtype=np.float64)
    pts_f = np.asarray(inj["expected_ron_pts"], dtype=np.float64)
    du_f = np.asarray(inj["ron_util_delta"], dtype=np.float64)
    dur5_f = np.asarray(inj["ron_util_delta_red5"], dtype=np.float64)
    np.add.at(pw_out, g_ids, p_norm[:, None] * di_f)
    np.add.at(pts_num, g_ids, p_norm[:, None] * di_f * pts_f)
    np.add.at(du_out, g_ids, p_norm[:, None] * du_f)
    np.add.at(dur5_out, g_ids, p_norm[:, None] * dur5_f)
    spw_out = np.where(pw_out > 1.0e-12, pts_num / np.maximum(pw_out, 1.0e-12), 0.0)
    return (
        pw_out.astype(np.float32),
        spw_out.astype(np.float32),
        du_out.astype(np.float32),
        dur5_out.astype(np.float32),
    )


def _recover_dep_phys_scale_np(
    base_lw: np.ndarray, dep_lw: np.ndarray, wv: np.ndarray, delta_bank: np.ndarray
) -> np.ndarray:
    """Recover exact per-root `c_star in [0, 1]` applied by `apply_dep_phys_residual_np`."""
    g_cnt = int(base_lw.shape[0])
    c_star = np.ones((g_cnt,), dtype=np.float64)
    vb = (np.asarray(wv) > 0) & np.isfinite(base_lw) & np.isfinite(dep_lw)
    diff = dep_lw - base_lw
    for g in range(g_cnt):
        vi = np.flatnonzero(vb[g])
        if vi.size < 2:
            c_star[g] = 0.0
            continue
        d_v = delta_bank[g, vi]
        abs_d = np.abs(d_v)
        idx_m = int(np.argmax(abs_d))
        if float(abs_d[idx_m]) > 1.0e-12:
            c_star[g] = float(np.clip(diff[g, vi[idx_m]] / d_v[idx_m], 0.0, 1.0))
    return c_star


def _decode_defensive_mis_true_events(
    phys_true_u32: np.ndarray,
    genbutsu_3x34: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    target_seat: np.ndarray,
    *,
    eff_g_mask_u64: np.ndarray | None = None,
    wt_lw_base: np.ndarray | None = None,
    wt_lw_mis: np.ndarray | None = None,
    wt_valid: np.ndarray | None = None,
    lam_f64: np.ndarray | None = None,
    p_e_f64: np.ndarray | None = None,
    p_v_f64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode exact `(in_e_true, in_v_true)` booleans `[G]` matching `v8_defensive_mis_sampler.hpp`."""
    pt = np.asarray(phys_true_u32, dtype=np.uint32)
    g_n = int(pt.shape[0])
    if g_n == 0:
        empty = np.zeros((0,), dtype=bool)
        return empty, empty.copy()
    t_seat = np.clip(np.asarray(target_seat, dtype=np.int32).reshape(g_n), 0, 2)
    rows = np.arange(g_n, dtype=np.int32)
    mask34 = np.uint64((1 << 34) - 1)
    req_mask = np.zeros((g_n,), dtype=np.uint64)
    if shortlist_tile_faces is not None:
        sf = np.asarray(shortlist_tile_faces, dtype=np.int32)
        if sf.ndim == 1:
            sf = sf[:, None]
        for col in range(int(sf.shape[1])):
            fc = sf[:, col]
            ok = (fc >= 0) & (fc < 34)
            req_mask = np.where(
                ok, req_mask | (np.uint64(1) << np.where(ok, fc, 0).astype(np.uint64)), req_mask
            )
    if eff_g_mask_u64 is not None:
        g_mask = np.asarray(eff_g_mask_u64, dtype=np.uint64).reshape(g_n) & mask34
    elif genbutsu_3x34 is not None:
        gb_s = np.asarray(genbutsu_3x34, dtype=np.uint8)[rows, t_seat]
        shifts34 = np.arange(34, dtype=np.uint64)
        g_mask = np.sum((gb_s > 0).astype(np.uint64) << shifts34[None, :], axis=-1) & mask34
    else:
        g_mask = np.zeros((g_n,), dtype=np.uint64)
    req_eff = (req_mask & mask34) & ((~g_mask) & mask34)
    p_s = pt[rows, t_seat, :]
    cw = p_s[:, 0].astype(np.uint64) | (
        (p_s[:, 2].astype(np.uint64) & np.uint64(3)) << np.uint64(32)
    )
    dora_red = (p_s[:, 2] >> np.uint32(24)) & np.uint32(0xFF)
    in_e = (req_eff != 0) & (cw != 0) & ((cw & g_mask) == 0) & ((cw & req_eff) != 0)
    in_v = in_e & (dora_red >= np.uint32(3))

    # Refine against exact C++ ratio = exp(w_true_log_w_base - w_true_log_w_mis) when available.
    if (
        wt_lw_base is not None
        and wt_lw_mis is not None
        and lam_f64 is not None
        and p_e_f64 is not None
        and p_v_f64 is not None
    ):
        wb_a = np.asarray(wt_lw_base, dtype=np.float64).reshape(g_n)
        wm_a = np.asarray(wt_lw_mis, dtype=np.float64).reshape(g_n)
        wv_a = (
            np.ones((g_n,), dtype=bool)
            if wt_valid is None
            else (np.asarray(wt_valid).reshape(g_n) > 0)
        )
        lam_a = np.asarray(lam_f64, dtype=np.float64).reshape(g_n, 3)
        pe_a = np.asarray(p_e_f64, dtype=np.float64).reshape(g_n)
        pv_a = np.asarray(p_v_f64, dtype=np.float64).reshape(g_n)
        for g in range(g_n):
            if not (bool(wv_a[g]) and math.isfinite(wb_a[g]) and math.isfinite(wm_a[g])):
                continue
            d_log = float(wb_a[g] - wm_a[g])
            if abs(d_log) > 500.0:
                continue
            rc = math.exp(d_log)
            l0, l1, l2 = float(lam_a[g, 0]), float(lam_a[g, 1]), float(lam_a[g, 2])
            pe, pv = float(pe_a[g]), float(pv_a[g])
            has1 = l1 > 0.0 and pe > 0.0
            has2 = l2 > 0.0 and pv > 0.0
            r00 = l0
            r10 = l0 + (l1 / pe if has1 else 0.0)
            r11 = r10 + (l2 / pv if has2 else 0.0)
            if has2 and abs(rc - r11) <= 1.0e-6 * max(1.0, r11):
                in_e[g] = True
                in_v[g] = True
            elif has1 and abs(rc - r10) <= 1.0e-6 * max(1.0, r10):
                in_e[g] = True
                in_v[g] = False
            elif abs(rc - r00) <= 1.0e-6 * max(1.0, r00):
                if has1:
                    in_e[g] = False
                if has2:
                    in_v[g] = False
    return in_e, in_v


def _sample_defensive_mis_with_truth(
    mext: Any,
    sp: Any,
    sb_c: list[bytes],
    b1_in: np.ndarray | None,
    b2_in: np.ndarray | None,
    sl_for_mis: np.ndarray | None,
    *,
    k_sample: int,
    seed: int,
    genbutsu_3x34: np.ndarray | None,
    b2_logit_bias: float,
    b2_is_nwm: bool,
    lpl: Any,
    w_true_c: np.ndarray,
) -> dict[str, Any]:
    """Call `mext.sample_defensive_mis_worlds_batch` with `w_true_u8` for exact symmetric `log_w_mis`."""
    k_ord, k_ron, k_hv = split_defensive_mis_budget(int(k_sample))
    beta_bag = (
        None if lpl.beta_bag_34 is None else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
    )
    beta_ten = (
        None
        if lpl.beta_tenpai_34 is None
        else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
    )
    b1_arr = None if b1_in is None else np.ascontiguousarray(b1_in, dtype=np.float32)
    b2_arr = None if b2_in is None else np.ascontiguousarray(b2_in, dtype=np.float32)
    sl_in = None if sl_for_mis is None else np.ascontiguousarray(sl_for_mis, dtype=np.int32)
    gb_in = None if genbutsu_3x34 is None else np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
    wt_in = np.ascontiguousarray(w_true_c, dtype=np.uint8)
    kw: dict[str, Any] = {
        "k_ordinary": k_ord,
        "k_marked_ron": k_ron,
        "k_marked_hv": k_hv,
        "seed": int(seed),
        "genbutsu_3x34": gb_in,
        "b2_logit_bias": 0.0 if b2_is_nwm else float(b2_logit_bias),
        "b2_is_nwm": bool(b2_is_nwm),
        "alpha_bag": float(lpl.alpha_bag),
        "alpha_tenpai": float(lpl.alpha_tenpai),
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_ten,
        "use_a2_mixture": True,
        "scarcity_delta": 0.25,
        "non_riichi_genbutsu": True,
        "w_true_u8": wt_in,
    }
    try:
        return dict(mext.sample_defensive_mis_worlds_batch(sp, sb_c, b1_arr, b2_arr, sl_in, **kw))
    except TypeError:
        kw.pop("w_true_u8", None)
        return dict(mext.sample_defensive_mis_worlds_batch(sp, sb_c, b1_arr, b2_arr, sl_in, **kw))


def _sample_joint_dfa_with_truth(
    mext: Any,
    sp: Any,
    sb_c: list[bytes],
    b1_in: np.ndarray | None,
    b2_in: np.ndarray | None,
    *,
    k_sample: int,
    seed: int,
    genbutsu_3x34: np.ndarray | None,
    b2_logit_bias: float,
    b2_is_nwm: bool,
    lpl: Any,
    mode: str,
    w_true_c: np.ndarray,
) -> dict[str, Any]:
    """Call `mext.sample_joint_dfa_worlds_batch` with `w_true_u8` for exact `w_true_log_w_base`."""
    beta_bag = (
        None if lpl.beta_bag_34 is None else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
    )
    beta_ten = (
        None
        if lpl.beta_tenpai_34 is None
        else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
    )
    b1_arr = None if b1_in is None else np.ascontiguousarray(b1_in, dtype=np.float32)
    b2_arr = None if b2_in is None else np.ascontiguousarray(b2_in, dtype=np.float32)
    gb_in = None if genbutsu_3x34 is None else np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
    j_kw: dict[str, Any] = {
        "K": int(k_sample),
        "seed": int(seed),
        "genbutsu_3x34": gb_in,
        "b2_logit_bias": 0.0 if b2_is_nwm else float(b2_logit_bias),
        "b2_is_nwm": bool(b2_is_nwm),
        "alpha_bag": float(lpl.alpha_bag),
        "alpha_tenpai": float(lpl.alpha_tenpai),
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_ten,
        "mode": str(mode),
        "burn_in": 8,
        "n_chains": 16,
        "delta": 0.25,
        "non_riichi_genbutsu": True,
        "w_true_u8": np.ascontiguousarray(w_true_c, dtype=np.uint8),
    }
    try:
        return dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_arr, b2_arr, **j_kw))
    except TypeError:
        j_kw.pop("w_true_u8", None)
        return dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_arr, b2_arr, **j_kw))


def _median_center_offset_row(
    o0: float, ok: np.ndarray, valid_neg: np.ndarray
) -> tuple[float, np.ndarray]:
    """Median-center `[o0, ok[valid_neg]]` in float64; mark non-finite valid slots as NaN."""
    ok_arr = np.asarray(ok, dtype=np.float64)
    v_neg = np.asarray(valid_neg, dtype=bool)
    neg_fin = v_neg & np.isfinite(ok_arr)
    vals = (
        np.concatenate(([float(o0)], ok_arr[neg_fin]))
        if bool(np.any(neg_fin))
        else np.array([float(o0)], dtype=np.float64)
    )
    anchor = float(np.median(vals))
    out_k = np.where(v_neg, np.nan, 0.0)
    if bool(np.any(neg_fin)):
        out_k[neg_fin] = ok_arr[neg_fin] - anchor
    return float(o0) - anchor, out_k


def _build_calibrate_base_offset_chunk(
    sw: Mapping[str, Any],
    *,
    prop_mode: str,
    jdfa_mode: str,
    ic_offset_mode: str,
    wvp: np.ndarray,
    phys_true_u32: np.ndarray | None = None,
    genbutsu_3x34: np.ndarray | None = None,
    sl_faces: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray, str]:
    """Assemble symmetric per-root median-centered `base_offset [G, 1 + K]` f64 for `calibrate-sb`.

    Matches `compute_defensive_mis_symmetric_log_offset` / `compute_joint_dfa_seq_symmetric_log_offset`
    (Lean Theorem #111) and `_runtime.py` deployment offsets identically:
      - `defensive_mis` + `log_w_mis_exact` (default): `log_w_mis` on both `H*` and `H_k`.
      - `defensive_mis` + `ratio_only` (legacy): `log_w_mis - log_w_base` on both `H*` and `H_k`.
      - `joint_dfa_lpl/scarcity_seq` (non-`ratio_only`): `log_weight_f64` / `w_true_log_w_base_f64`.
      - `legacy` / `constructive` / other modes: `None` (`base_offset_mode="none"`).

    Roots with C++ `w_true_valid_u8 == 0` or non-finite true offset get symmetric `0.0` AND
    `true_valid[g] = False` so `run_calibrate_sb` excludes them cleanly from NLL/DCL fits.
    """
    wv_b = np.asarray(wvp, dtype=np.uint8) > 0
    g_ch, k_neg = int(wv_b.shape[0]), int(wv_b.shape[1])
    true_valid = np.ones((g_ch,), dtype=bool)
    if prop_mode == "defensive_mis":
        base_out = np.zeros((g_ch, 1 + k_neg), dtype=np.float64)
        if "log_w_mis_f64" not in sw:
            return base_out, true_valid, "zero_fallback_missing_w_true"
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64).reshape(g_ch, k_neg)
        lw_base = (
            np.asarray(sw["log_w_base_f64"], dtype=np.float64).reshape(g_ch, k_neg)
            if "log_w_base_f64" in sw
            else None
        )
        wt_lwm = (
            np.asarray(sw["w_true_log_w_mis_f64"], dtype=np.float64).reshape(g_ch)
            if "w_true_log_w_mis_f64" in sw
            else None
        )
        wt_lwb = (
            np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64).reshape(g_ch)
            if "w_true_log_w_base_f64" in sw
            else None
        )
        wt_val = (
            (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8).reshape(g_ch) > 0)
            if "w_true_valid_u8" in sw
            else None
        )
        if ic_offset_mode == "ratio_only":
            if lw_base is None:
                return base_out, true_valid, "zero_fallback_missing_w_true"
            with np.errstate(invalid="ignore"):
                ok_neg = np.where(
                    wv_b & np.isfinite(lw_mis) & np.isfinite(lw_base), lw_mis - lw_base, np.nan
                )
            if wt_lwm is not None and wt_lwb is not None:
                with np.errstate(invalid="ignore"):
                    o0_arr = wt_lwm - wt_lwb
                wt_ok = (
                    (np.ones((g_ch,), dtype=bool) if wt_val is None else wt_val)
                    & np.isfinite(wt_lwm)
                    & np.isfinite(wt_lwb)
                    & np.isfinite(o0_arr)
                )
                true_valid = wt_ok
                for g in range(g_ch):
                    if not bool(wt_ok[g]):
                        continue
                    base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                        float(o0_arr[g]), ok_neg[g], wv_b[g]
                    )
                return base_out, true_valid, "ratio_only"
            if (
                phys_true_u32 is not None
                and "p_e_f64" in sw
                and "p_v_f64" in sw
                and "target_seat_i32" in sw
                and ("lam_f64" in sw or "branch_id_u8" in sw)
            ):
                p_e = np.asarray(sw["p_e_f64"], dtype=np.float64).reshape(g_ch)
                p_v = np.asarray(sw["p_v_f64"], dtype=np.float64).reshape(g_ch)
                t_seat = np.asarray(sw["target_seat_i32"], dtype=np.int32).reshape(g_ch)
                eff_gm = (
                    np.asarray(sw["eff_g_mask_u64"], dtype=np.uint64).reshape(g_ch)
                    if "eff_g_mask_u64" in sw
                    else None
                )
                if "lam_f64" in sw:
                    lam_a = np.asarray(sw["lam_f64"], dtype=np.float64).reshape(g_ch, 3)
                else:
                    bid = np.asarray(sw["branch_id_u8"], dtype=np.uint8).reshape(g_ch, k_neg)
                    k_eff_m = np.stack(
                        [
                            np.sum(bid == 0, axis=1),
                            np.sum(bid == 1, axis=1),
                            np.sum(bid == 2, axis=1),
                        ],
                        axis=-1,
                    ).astype(np.float64)
                    lam_a = k_eff_m / np.maximum(np.sum(k_eff_m, axis=-1, keepdims=True), 1.0)
                in_e_t, in_v_t = _decode_defensive_mis_true_events(
                    phys_true_u32,
                    genbutsu_3x34,
                    sl_faces,
                    t_seat,
                    eff_g_mask_u64=eff_gm,
                )
                ratio_t = (
                    lam_a[:, 0]
                    + np.where(
                        in_e_t & (lam_a[:, 1] > 0.0) & (p_e > 0.0),
                        lam_a[:, 1] / np.maximum(p_e, 1.0e-300),
                        0.0,
                    )
                    + np.where(
                        in_v_t & (lam_a[:, 2] > 0.0) & (p_v > 0.0),
                        lam_a[:, 2] / np.maximum(p_v, 1.0e-300),
                        0.0,
                    )
                )
                ok_r = np.isfinite(ratio_t) & (ratio_t > 0.0)
                o0_arr = np.where(ok_r, -np.log(np.where(ok_r, ratio_t, 1.0)), np.nan)
                true_valid = ok_r
                for g in range(g_ch):
                    if not bool(ok_r[g]):
                        continue
                    base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                        float(o0_arr[g]), ok_neg[g], wv_b[g]
                    )
                return base_out, true_valid, "ratio_only"
            return base_out, true_valid, "zero_fallback_missing_w_true"

        if wt_lwm is not None:
            wt_ok = (np.ones((g_ch,), dtype=bool) if wt_val is None else wt_val) & np.isfinite(
                wt_lwm
            )
            true_valid = wt_ok
            for g in range(g_ch):
                if not bool(wt_ok[g]):
                    continue
                base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                    float(wt_lwm[g]), lw_mis[g], wv_b[g]
                )
            return base_out, true_valid, "log_w_mis_exact"
        return base_out, true_valid, "zero_fallback_missing_w_true"

    if (
        prop_mode == "joint_dfa_lpl"
        and jdfa_mode == "scarcity_seq"
        and ic_offset_mode != "ratio_only"
    ):
        base_out = np.zeros((g_ch, 1 + k_neg), dtype=np.float64)
        if "w_true_log_w_base_f64" in sw and "log_weight_f64" in sw:
            wt_lwb = np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64).reshape(g_ch)
            neg_lw = np.asarray(sw["log_weight_f64"], dtype=np.float64).reshape(g_ch, k_neg)
            wt_val = (
                (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8).reshape(g_ch) > 0)
                if "w_true_valid_u8" in sw
                else None
            )
            wt_ok = (np.ones((g_ch,), dtype=bool) if wt_val is None else wt_val) & np.isfinite(
                wt_lwb
            )
            true_valid = wt_ok
            for g in range(g_ch):
                if not bool(wt_ok[g]):
                    continue
                base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                    float(wt_lwb[g]), neg_lw[g], wv_b[g]
                )
            return base_out, true_valid, "log_w_base_exact"
        return base_out, true_valid, "zero_fallback_missing_w_true"

    return None, true_valid, "none"
