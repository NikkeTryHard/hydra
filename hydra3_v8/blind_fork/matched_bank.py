"""Matched-bank calibration decomposition across strata."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8.blind_fork.calibration import _softmax_valid_weights_np
from hydra3_v8.blind_fork.common import _DISC_KINDS, decode_world_physics_masks
from hydra3_v8.blind_fork.settlement_metrics import (
    _clustered_mean_se_np,
    _extract_dealer_and_honba_from_tok,
    _extract_hero_ron_pts_per_pair_np,
)


def compute_matched_bank_calibration_decomp(
    *,
    phys_bank_u32: np.ndarray,
    phys_true_u32: np.ndarray,
    scores_bank: np.ndarray,
    score_true: np.ndarray,
    world_valid: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    valid_true: np.ndarray | None = None,
    branch_id_u8: np.ndarray | None = None,
    p_e_f64: np.ndarray | None = None,
    p_v_f64: np.ndarray | None = None,
    in_e_true: np.ndarray | None = None,
    in_v_true: np.ndarray | None = None,
    tok_pub: np.ndarray | None = None,
    ron_pts_bank: np.ndarray | None = None,
    ron_pts_true: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    seed: int = 20261227,
    slot_replace_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Report #6.1 (#7) §4 exact matched-bank calibration decomposition (`B` vs `B^+`).

    Separates total deployment calibration error into:
      `total_err = E[f_hat(B) - f(X*)]`
                 `= protocol_err + calib_err`
      where `protocol_err = E[f_hat(B) - f_hat(B^+)]` is the finite-`N` SNIS protocol effect
      (`-Cov_B(Z_B*, f_hat(B))`) and `calib_err = E[f_hat(B^+) - f(X*)]` is the conditional
      posterior calibration error that vanishes identically under the exact posterior.

    Constructs `B^+` by inserting `X*` into a slot `j*` chosen via exact Neal responsibility
    `[k0, k1 * 1_E(X*) / p_E, k2 * 1_V(X*) / p_V]` for `defensive_mis` (using each root's
    realized `k_eff` from `branch_id_u8`, retaining dead-end slots under the sampling law), or
    uniformly from `0..N-1` for i.i.d. proposals.
    """
    pb = np.asarray(phys_bank_u32, dtype=np.uint32)
    if pb.ndim != 4 or pb.shape[2:] != (3, 4):
        raise ValueError(f"phys_bank_u32 must have shape (G, N, 3, 4), got {pb.shape}")
    g_tot, n_bank = int(pb.shape[0]), int(pb.shape[1])
    pt = np.asarray(phys_true_u32, dtype=np.uint32)
    pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
    if pt.ndim != 3 or pt.shape != (g_tot, 3, 4):
        raise ValueError(f"phys_true_u32 must have shape ({g_tot}, 3, 4), got {pt.shape}")
    sb = np.asarray(scores_bank, dtype=np.float64)
    st = np.asarray(score_true, dtype=np.float64).reshape(-1)
    wv = np.asarray(world_valid, dtype=np.uint8)
    if sb.shape != (g_tot, n_bank) or wv.shape != (g_tot, n_bank):
        raise ValueError(
            f"scores_bank {sb.shape} and world_valid {wv.shape} must have shape {(g_tot, n_bank)}"
        )
    if st.shape != (g_tot,):
        raise ValueError(f"score_true shape {st.shape} != ({g_tot},)")
    db = np.asarray(desc_bk, dtype=np.int32)
    if db.ndim != 3 or int(db.shape[0]) != g_tot:
        raise ValueError(f"desc_bk must be 3D with leading dim {g_tot}, got {db.shape}")
    if len(cand_slots) != g_tot:
        raise ValueError(f"cand_slots length {len(cand_slots)} != {g_tot}")

    vt_in = (
        np.ones((g_tot,), dtype=bool)
        if valid_true is None
        else (np.asarray(valid_true).reshape(-1) > 0)
    )
    if vt_in.shape != (g_tot,):
        raise ValueError(f"valid_true shape {vt_in.shape} != ({g_tot},)")

    cids_all = (
        np.arange(g_tot, dtype=np.int64)
        if cluster_ids is None
        else np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
    )
    if cids_all.shape != (g_tot,):
        raise ValueError(f"cluster_ids shape {cids_all.shape} != ({g_tot},)")

    is_mis = branch_id_u8 is not None
    bid_all: np.ndarray | None = None
    pe_all: np.ndarray | None = None
    pv_all: np.ndarray | None = None
    ine_all: np.ndarray | None = None
    inv_all: np.ndarray | None = None
    if is_mis:
        bid_all = np.asarray(branch_id_u8, dtype=np.uint8)
        if bid_all.shape != (g_tot, n_bank):
            raise ValueError(f"branch_id_u8 shape {bid_all.shape} != {(g_tot, n_bank)}")
        if p_e_f64 is None or p_v_f64 is None or in_e_true is None or in_v_true is None:
            raise ValueError(
                "defensive_mis matched-bank decomposition requires p_e_f64, p_v_f64, "
                "in_e_true, and in_v_true when branch_id_u8 is provided"
            )
        pe_all = np.asarray(p_e_f64, dtype=np.float64).reshape(-1)
        pv_all = np.asarray(p_v_f64, dtype=np.float64).reshape(-1)
        ine_all = np.asarray(in_e_true).reshape(-1) > 0
        inv_all = np.asarray(in_v_true).reshape(-1) > 0
        if (
            pe_all.shape != (g_tot,)
            or pv_all.shape != (g_tot,)
            or ine_all.shape != (g_tot,)
            or inv_all.shape != (g_tot,)
        ):
            raise ValueError("p_e_f64, p_v_f64, in_e_true, in_v_true must have shape (G,)")

    if (ron_pts_bank is None) != (ron_pts_true is None):
        raise ValueError("ron_pts_bank and ron_pts_true must either both be provided or both None")
    rpts_b_all: np.ndarray | None = None
    rpts_t_all: np.ndarray | None = None
    if ron_pts_bank is not None and ron_pts_true is not None:
        rpts_b_all = np.asarray(ron_pts_bank, dtype=np.float64)
        rpts_t_all = np.asarray(ron_pts_true, dtype=np.float64)
        if rpts_b_all.shape != (g_tot, n_bank, 34) or rpts_t_all.shape != (g_tot, 34):
            raise ValueError(
                f"Expected ron_pts_bank ({g_tot}, {n_bank}, 34) and ron_pts_true ({g_tot}, 34), "
                f"got {rpts_b_all.shape} and {rpts_t_all.shape}"
            )

    slot_ov_all: np.ndarray | None = None
    if slot_replace_idx is not None:
        slot_ov_all = np.asarray(slot_replace_idx, dtype=np.int64).reshape(-1)
        if slot_ov_all.shape != (g_tot,):
            raise ValueError(f"slot_replace_idx shape {slot_ov_all.shape} != ({g_tot},)")
        if g_tot > 0 and (
            int(np.min(slot_ov_all)) < 0 or int(np.max(slot_ov_all)) >= max(n_bank, 1)
        ):
            raise ValueError(f"slot_replace_idx entries must lie in [0, {n_bank - 1}]")

    vt_ok = vt_in & np.isfinite(st)
    vb_all = (wv > 0) & np.isfinite(sb)
    has_bank = np.any(vb_all, axis=1) if n_bank > 0 else np.zeros((g_tot,), dtype=bool)
    keep = vt_ok & has_bank
    keep_idx = np.flatnonzero(keep)
    g_k = int(keep_idx.size)
    n_drop_true = int(np.sum(~vt_ok))
    n_drop_empty = int(np.sum(vt_ok & (~has_bank)))
    mode_s = "defensive_mis" if is_mis else "iid"

    if g_k == 0 or n_bank == 0:
        return {
            "mode": mode_s,
            "k_bank": n_bank,
            "seed": int(seed),
            "n_roots_total": g_tot,
            "n_roots_valid": 0,
            "n_roots_dropped_invalid_true": n_drop_true,
            "n_roots_dropped_empty_bank": n_drop_empty,
            "n_pairs": 0,
            "n_roots_with_shortlist": 0,
            "n_clusters": 0,
            "z_b_diagnostics": {},
            "slot_replacement": {},
            "moments": {},
            "conditional_ratios": {},
        }

    pb_k = pb[keep_idx]
    pt_k = pt[keep_idx]
    sb_k = sb[keep_idx]
    st_k = st[keep_idx]
    vb_k = vb_all[keep_idx]
    db_k = db[keep_idx]
    cids_k = cids_all[keep_idx]
    cands_k = [cand_slots[int(i)] for i in keep_idx.tolist()]
    tok_k = None if tok_pub is None else np.asarray(tok_pub)[keep_idx]
    rpts_b_k = None if rpts_b_all is None else rpts_b_all[keep_idx]
    rpts_t_k = None if rpts_t_all is None else rpts_t_all[keep_idx]

    # Select replacement slot j* per kept root (exact Neal branch responsibility or i.i.d.).
    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
    j_star = np.zeros((g_k,), dtype=np.int64)
    branch_counts_sel = [0, 0, 0]
    resp_sum = np.zeros((3,), dtype=np.float64)
    if slot_ov_all is not None:
        j_star = slot_ov_all[keep_idx].copy()
        if is_mis:
            assert bid_all is not None
            bid_k = bid_all[keep_idx]
            for i in range(g_k):
                b_sel = int(bid_k[i, int(j_star[i])])
                if 0 <= b_sel < 3:
                    branch_counts_sel[b_sel] += 1
    elif is_mis:
        assert (
            bid_all is not None
            and pe_all is not None
            and pv_all is not None
            and ine_all is not None
            and inv_all is not None
        )
        bid_k = bid_all[keep_idx]
        pe_k, pv_k = pe_all[keep_idx], pv_all[keep_idx]
        ine_k, inv_k = ine_all[keep_idx], inv_all[keep_idx]
        for i in range(g_k):
            b_row = bid_k[i]
            slots_by_b = (
                np.flatnonzero(b_row == 0),
                np.flatnonzero(b_row == 1),
                np.flatnonzero(b_row == 2),
            )
            k0 = int(slots_by_b[0].size)
            k1 = int(slots_by_b[1].size)
            k2 = int(slots_by_b[2].size)
            r0 = float(k0)
            r1 = (
                (float(k1) / float(pe_k[i]))
                if (bool(ine_k[i]) and k1 > 0 and float(pe_k[i]) > 0.0 and math.isfinite(pe_k[i]))
                else 0.0
            )
            r2 = (
                (float(k2) / float(pv_k[i]))
                if (bool(inv_k[i]) and k2 > 0 and float(pv_k[i]) > 0.0 and math.isfinite(pv_k[i]))
                else 0.0
            )
            r_tot = r0 + r1 + r2
            if r_tot > 0.0 and math.isfinite(r_tot):
                probs = np.array([r0 / r_tot, r1 / r_tot, r2 / r_tot], dtype=np.float64)
                resp_sum += probs
                u_b = float(rng.random())
                if u_b < probs[0] and k0 > 0:
                    b_sel = 0
                elif u_b < probs[0] + probs[1] and k1 > 0:
                    b_sel = 1
                elif k2 > 0:
                    b_sel = 2
                elif k1 > 0:
                    b_sel = 1
                else:
                    b_sel = 0
                b_slots = slots_by_b[b_sel]
                j_star[i] = int(b_slots[int(rng.integers(0, int(b_slots.size)))])
                branch_counts_sel[b_sel] += 1
            else:
                j_star[i] = int(rng.integers(0, n_bank))
    else:
        j_star = rng.integers(0, n_bank, size=g_k, dtype=np.int64)

    rows_k = np.arange(g_k, dtype=np.int64)
    n_replaced_invalid = int(np.sum(~vb_k[rows_k, j_star]))

    # Recompute normalized self-normalized weights on B and truth-inserted B^+ with zero cancellation.
    w_b = _softmax_valid_weights_np(sb_k, vb_k)
    sb_plus = sb_k.copy()
    vb_plus = vb_k.copy()
    sb_plus[rows_k, j_star] = st_k
    vb_plus[rows_k, j_star] = True
    w_b_plus = _softmax_valid_weights_np(sb_plus, vb_plus)

    # Empirical unnormalized-weight proxy Z_B_rel = Z_B / mean(Z_B) (overflow-safe global shift).
    mx_b = np.max(np.where(vb_k, sb_k, -np.inf), axis=1)
    ex_b = np.where(
        vb_k, np.exp(np.maximum(np.where(vb_k, sb_k - mx_b[:, None], -700.0), -700.0)), 0.0
    )
    log_z_b = mx_b + np.log(np.maximum(np.sum(ex_b, axis=1), 1.0e-300)) - math.log(float(n_bank))
    log_z_ref = float(np.max(log_z_b))
    z_shifted = np.exp(np.maximum(log_z_b - log_z_ref, -700.0))
    z_rel_root = z_shifted / max(float(np.mean(z_shifted)), 1.0e-300)
    z_rel_ess_frac = 1.0 / max(float(np.mean(z_rel_root * z_rel_root)), 1.0e-30)
    ess_b = 1.0 / np.maximum(np.sum(w_b * w_b, axis=1), 1.0e-30)
    ess_bp = 1.0 / np.maximum(np.sum(w_b_plus * w_b_plus, axis=1), 1.0e-30)

    def _summarize_moment(
        unit: str,
        obs_g: np.ndarray,
        f_bank: np.ndarray,
        f_true: np.ndarray,
    ) -> dict[str, Any]:
        n_obs = int(obs_g.size)
        if n_obs == 0:
            return {
                "unit": unit,
                "n_obs": 0,
                "n_clusters": 0,
                "mean_B": 0.0,
                "mean_B_plus": 0.0,
                "mean_true": 0.0,
                "total_err": 0.0,
                "total_se": 0.0,
                "total_z": 0.0,
                "protocol_err": 0.0,
                "protocol_se": 0.0,
                "protocol_z": 0.0,
                "calib_err": 0.0,
                "calib_se": 0.0,
                "calib_z": 0.0,
                "conservation_err": 0.0,
                "neg_cov_z_f": 0.0,
            }
        obs_rows = np.arange(n_obs, dtype=np.int64)
        fb = np.asarray(f_bank, dtype=np.float64)
        ft = np.asarray(f_true, dtype=np.float64).reshape(n_obs)
        fp = fb.copy()
        fp[obs_rows, j_star[obs_g]] = ft
        fh_b = np.sum(w_b[obs_g] * fb, axis=1)
        fh_bp = np.sum(w_b_plus[obs_g] * fp, axis=1)
        c_obs = cids_k[obs_g]

        mean_b = float(np.mean(fh_b))
        mean_bp = float(np.mean(fh_bp))
        mean_t = float(np.mean(ft))
        tot_err, tot_se, n_cl = _clustered_mean_se_np(fh_b - ft, c_obs)
        pro_err, pro_se, _ = _clustered_mean_se_np(fh_b - fh_bp, c_obs)
        cal_err, cal_se, _ = _clustered_mean_se_np(fh_bp - ft, c_obs)

        z_obs = z_shifted[obs_g]
        z_obs_rel = z_obs / max(float(np.mean(z_obs)), 1.0e-300)
        neg_cov_z_f = float(-np.mean((z_obs_rel - 1.0) * (fh_b - mean_b)))
        return {
            "unit": unit,
            "n_obs": n_obs,
            "n_clusters": n_cl,
            "mean_B": mean_b,
            "mean_B_plus": mean_bp,
            "mean_true": mean_t,
            "total_err": tot_err,
            "total_se": tot_se,
            "total_z": (tot_err / tot_se) if tot_se > 1.0e-15 else 0.0,
            "protocol_err": pro_err,
            "protocol_se": pro_se,
            "protocol_z": (pro_err / pro_se) if pro_se > 1.0e-15 else 0.0,
            "calib_err": cal_err,
            "calib_se": cal_se,
            "calib_z": (cal_err / cal_se) if cal_se > 1.0e-15 else 0.0,
            "conservation_err": abs(tot_err - (pro_err + cal_err)),
            "neg_cov_z_f": neg_cov_z_f,
        }

    # Decode physics masks once for all kept roots.
    _, lr_b, ten_b, _ = decode_world_physics_masks(pb_k)
    _, lr_t, ten_t, _ = decode_world_physics_masks(pt_k)
    dora_b = (pb_k[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
    dora_t = (pt_k[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
    lr_hv_b = np.where(dora_b >= np.uint32(3), lr_b, np.uint64(0))
    lr_hv_t = np.where(dora_t >= np.uint32(3), lr_t, np.uint64(0))
    any_lr_b = lr_b[..., 0] | lr_b[..., 1] | lr_b[..., 2]
    any_lr_t = lr_t[..., 0] | lr_t[..., 1] | lr_t[..., 2]
    any_hv_b = lr_hv_b[..., 0] | lr_hv_b[..., 1] | lr_hv_b[..., 2]
    any_hv_t = lr_hv_t[..., 0] | lr_hv_t[..., 1] | lr_hv_t[..., 2]

    pairs: list[tuple[int, int]] = []
    root_sl_masks = np.zeros((g_k,), dtype=np.uint64)
    for i, slots in enumerate(cands_k):
        for sl in np.asarray(slots, dtype=np.int32).tolist():
            face = int(db_k[i, sl, rt.DESC_COL_PRIMARY_FACE])
            if int(db_k[i, sl, rt.DESC_COL_KIND]) in _DISC_KINDS and 0 <= face < 34:
                pairs.append((i, face))
                root_sl_masks[i] |= np.uint64(1) << np.uint64(face)

    n_pairs = len(pairs)
    g_p = np.asarray([p[0] for p in pairs], dtype=np.int64)
    f_p = np.asarray([p[1] for p in pairs], dtype=np.int64)
    bits_p = np.uint64(1) << f_p.astype(np.uint64)

    moments: dict[str, dict[str, Any]] = {}
    if n_pairs > 0:
        lr_pair_b = ((any_lr_b[g_p] & bits_p[:, None]) != 0).astype(np.float64)
        lr_pair_t = ((any_lr_t[g_p] & bits_p) != 0).astype(np.float64)
        hv_pair_b = ((any_hv_b[g_p] & bits_p[:, None]) != 0).astype(np.float64)
        hv_pair_t = ((any_hv_t[g_p] & bits_p) != 0).astype(np.float64)
        if rpts_b_k is not None and rpts_t_k is not None:
            pts_pair_b = rpts_b_k[g_p, :, f_p]
            pts_pair_t = rpts_t_k[g_p, f_p]
        else:
            opp_dlr, honba = _extract_dealer_and_honba_from_tok(tok_k, g_k)
            pts_pair_b = _extract_hero_ron_pts_per_pair_np(pb_k, g_p, f_p, opp_dlr, honba)
            pts_pair_t = _extract_hero_ron_pts_per_pair_np(pt_k, g_p, f_p, opp_dlr, honba)
    else:
        lr_pair_b = np.zeros((0, n_bank), dtype=np.float64)
        lr_pair_t = np.zeros((0,), dtype=np.float64)
        hv_pair_b = np.zeros((0, n_bank), dtype=np.float64)
        hv_pair_t = np.zeros((0,), dtype=np.float64)
        pts_pair_b = np.zeros((0, n_bank), dtype=np.float64)
        pts_pair_t = np.zeros((0,), dtype=np.float64)

    moments["legal_ron"] = _summarize_moment("shortlist_discard_pair", g_p, lr_pair_b, lr_pair_t)
    moments["high_value_ron"] = _summarize_moment(
        "shortlist_discard_pair", g_p, hv_pair_b, hv_pair_t
    )
    moments["ron_pts"] = _summarize_moment("shortlist_discard_pair", g_p, pts_pair_b, pts_pair_t)

    sl_roots = np.flatnonzero(root_sl_masks != 0).astype(np.int64)
    if sl_roots.size > 0:
        any_sl_b = ((any_lr_b[sl_roots] & root_sl_masks[sl_roots, None]) != 0).astype(np.float64)
        any_sl_t = ((any_lr_t[sl_roots] & root_sl_masks[sl_roots]) != 0).astype(np.float64)
    else:
        any_sl_b = np.zeros((0, n_bank), dtype=np.float64)
        any_sl_t = np.zeros((0,), dtype=np.float64)
    moments["any_opp_ron"] = _summarize_moment("root_with_shortlist", sl_roots, any_sl_b, any_sl_t)

    # Opponent structural tenpai per opponent seat (G_k * 3 observations, clustered by root/quad).
    ten_g = np.repeat(rows_k, 3)
    ten_bank_obs = np.swapaxes(ten_b, 1, 2).reshape(g_k * 3, n_bank).astype(np.float64)
    ten_true_obs = ten_t.reshape(g_k * 3).astype(np.float64)
    moments["opp_tenpai"] = _summarize_moment("opponent_seat", ten_g, ten_bank_obs, ten_true_obs)

    def _cond_ratio_block(num_key: str, den_key: str) -> dict[str, Any]:
        nm, dn = moments[num_key], moments[den_key]
        nb, nbp, nt = nm["mean_B"], nm["mean_B_plus"], nm["mean_true"]
        db_m, dbp_m, dt_m = dn["mean_B"], dn["mean_B_plus"], dn["mean_true"]
        rb_v = (nb / db_m) if db_m > 1.0e-15 else 0.0
        rbp_v = (nbp / dbp_m) if dbp_m > 1.0e-15 else 0.0
        rt_v = (nt / dt_m) if dt_m > 1.0e-15 else 0.0
        tot_r = rb_v - rt_v
        pro_r = rb_v - rbp_v
        cal_r = rbp_v - rt_v
        return {
            "numerator": num_key,
            "denominator": den_key,
            "num_mean_B": nb,
            "num_mean_B_plus": nbp,
            "num_mean_true": nt,
            "den_mean_B": db_m,
            "den_mean_B_plus": dbp_m,
            "den_mean_true": dt_m,
            "ratio_B": rb_v,
            "ratio_B_plus": rbp_v,
            "ratio_true": rt_v,
            "total_err": tot_r,
            "protocol_err": pro_r,
            "calib_err": cal_r,
            "conservation_err": abs(tot_r - (pro_r + cal_r)),
        }

    cond_ratios = {
        "high_value_share_given_ron": _cond_ratio_block("high_value_ron", "legal_ron"),
        "cond_sev_pts_given_ron": _cond_ratio_block("ron_pts", "legal_ron"),
    }
    slot_info: dict[str, Any] = {"n_replaced_invalid_slots": n_replaced_invalid}
    if is_mis:
        slot_info["branch_counts"] = branch_counts_sel
        slot_info["branch_fracs"] = [float(c) / float(g_k) for c in branch_counts_sel]
        slot_info["mean_resp"] = [float(x) / float(g_k) for x in resp_sum.tolist()]

    return {
        "mode": mode_s,
        "k_bank": n_bank,
        "seed": int(seed),
        "n_roots_total": g_tot,
        "n_roots_valid": g_k,
        "n_roots_dropped_invalid_true": n_drop_true,
        "n_roots_dropped_empty_bank": n_drop_empty,
        "n_pairs": n_pairs,
        "n_roots_with_shortlist": int(sl_roots.size),
        "n_clusters": int(np.unique(cids_k).size),
        "z_b_diagnostics": {
            "log_z_b_std": float(np.std(log_z_b)),
            "z_b_rel_ess_frac": float(z_rel_ess_frac),
            "mean_bank_ess": float(np.mean(ess_b)),
            "mean_bank_plus_ess": float(np.mean(ess_bp)),
        },
        "slot_replacement": slot_info,
        "moments": moments,
        "conditional_ratios": cond_ratios,
    }
