"""Stage-0 settlement/reversal metrics and exact SNIS covariance identity."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8.blind_fork.common import _DISC_KINDS, _RED5_FACE_TO_SUIT, decode_world_physics_masks
from hydra3_v8.blind_fork.settlement import _decompose_settlement_metric, _reversal_stats_for_roots


def compute_stage0_settlement_and_reversal_metrics(
    *,
    p_true_34: np.ndarray,
    s_pts_true_34: np.ndarray,
    du_true_34: np.ndarray,
    p_worlds_34: np.ndarray,
    s_pts_worlds_34: np.ndarray,
    du_worlds_34: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    is_threat: np.ndarray,
    du_true_red5_3: np.ndarray | None = None,
    du_worlds_red5_3: np.ndarray | None = None,
    b2_danger_probs: np.ndarray | None = None,
    valid_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Zero-rollout Stage-0 settlement MSE decomposition (`pts` & `V_GRP`) + reversal rates.

    Uses `inject_worlds_priv_extra_and_dealin_batch` outputs on `w_true[:, None]` vs worlds:
    `expected_ron_pts` is conditional `E[S_pts | Ron]` (`D_f^{pts} = deal_in_prob * expected_ron_pts`),
    while `ron_util_delta` (`<= 0` on deal-in) is unconditional (`D_f^{V_GRP} = -ron_util_delta`).
    """
    g_cnt = len(cand_slots)
    pt = np.asarray(p_true_34, dtype=np.float64)
    spt = np.asarray(s_pts_true_34, dtype=np.float64)
    dut = np.asarray(du_true_34, dtype=np.float64)
    pw = np.asarray(p_worlds_34, dtype=np.float64)
    spw = np.asarray(s_pts_worlds_34, dtype=np.float64)
    duw = np.asarray(du_worlds_34, dtype=np.float64)
    db = np.asarray(desc_bk, dtype=np.int32)
    thr = np.asarray(is_threat, dtype=bool).reshape(-1)
    if thr.shape[0] != g_cnt:
        raise ValueError(f"is_threat length {thr.shape[0]} != G={g_cnt}")
    vt = (
        np.ones(g_cnt, dtype=bool)
        if valid_true is None
        else (np.asarray(valid_true).reshape(-1) > 0)
    )
    if vt.shape[0] != g_cnt:
        raise ValueError(f"valid_true length {vt.shape[0]} != G={g_cnt}")
    dut_r5 = None if du_true_red5_3 is None else np.asarray(du_true_red5_3, dtype=np.float64)
    duw_r5 = None if du_worlds_red5_3 is None else np.asarray(du_worlds_red5_3, dtype=np.float64)
    b2d = None
    if b2_danger_probs is not None:
        b2_raw = np.clip(np.asarray(b2_danger_probs, dtype=np.float64), 0.0, 1.0)
        b2d = (1.0 - np.prod(1.0 - b2_raw, axis=1)) if b2_raw.ndim == 3 else b2_raw

    y_l, spt_l, dpt_l, svt_l, dvt_l = [], [], [], [], []
    pw_l, spw_l, dpw_l, svw_l, dvw_l = [], [], [], [], []
    r_dvt, r_dpt, r_pw, r_b2, r_dvw, r_dpw = [], [], [], [], [], []

    for g, slots in enumerate(cand_slots):
        if not bool(vt[g]):
            continue
        seen_fr: set[tuple[int, int]] = set()
        g_dvt, g_dpt, g_pw, g_b2, g_dvw, g_dpw = [], [], [], [], [], []
        for sl in np.asarray(slots, dtype=np.int32).tolist():
            kind = int(db[g, sl, rt.DESC_COL_KIND])
            face = int(db[g, sl, rt.DESC_COL_PRIMARY_FACE])
            red = (
                int(db[g, sl, rt.DESC_COL_PRIMARY_RED])
                if db.shape[-1] > rt.DESC_COL_PRIMARY_RED
                else 0
            )
            if kind not in _DISC_KINDS or not (0 <= face < 34):
                continue
            key_fr = (face, 1 if red == 1 else 0)
            if key_fr in seen_fr:
                continue
            seen_fr.add(key_fr)
            sr = _RED5_FACE_TO_SUIT.get(face, -1) if key_fr[1] == 1 else -1

            p_t_i = float(pt[g, face])
            s_pt_i = float(spt[g, face])
            d_pt_i = p_t_i * s_pt_i
            du_t_i = (
                float(dut_r5[g, sr]) if (sr >= 0 and dut_r5 is not None) else float(dut[g, face])
            )
            d_vt_i = -du_t_i
            s_vt_i = (d_vt_i / p_t_i) if p_t_i > 1.0e-12 else 0.0

            p_w_i = float(pw[g, face])
            s_pw_i = float(spw[g, face])
            d_pw_i = p_w_i * s_pw_i
            du_w_i = (
                float(duw_r5[g, sr]) if (sr >= 0 and duw_r5 is not None) else float(duw[g, face])
            )
            d_vw_i = -du_w_i
            s_vw_i = (d_vw_i / p_w_i) if p_w_i > 1.0e-12 else 0.0

            y_l.append(p_t_i)
            spt_l.append(s_pt_i)
            dpt_l.append(d_pt_i)
            svt_l.append(s_vt_i)
            dvt_l.append(d_vt_i)
            pw_l.append(p_w_i)
            spw_l.append(s_pw_i)
            dpw_l.append(d_pw_i)
            svw_l.append(s_vw_i)
            dvw_l.append(d_vw_i)

            g_dvt.append(d_vt_i)
            g_dpt.append(d_pt_i)
            g_pw.append(p_w_i)
            g_dvw.append(d_vw_i)
            g_dpw.append(d_pw_i)
            if b2d is not None:
                g_b2.append(float(b2d[g, face]))

        if bool(thr[g]) and len(g_dvt) >= 2:
            r_dvt.append(np.asarray(g_dvt, dtype=np.float64))
            r_dpt.append(np.asarray(g_dpt, dtype=np.float64))
            r_pw.append(np.asarray(g_pw, dtype=np.float64))
            r_dvw.append(np.asarray(g_dvw, dtype=np.float64))
            r_dpw.append(np.asarray(g_dpw, dtype=np.float64))
            if b2d is not None:
                r_b2.append(np.asarray(g_b2, dtype=np.float64))

    y_a = np.asarray(y_l, dtype=np.float64)
    pw_a = np.asarray(pw_l, dtype=np.float64)
    pts_dec = _decompose_settlement_metric(
        y_a,
        np.asarray(spt_l, dtype=np.float64),
        np.asarray(dpt_l, dtype=np.float64),
        pw_a,
        np.asarray(spw_l, dtype=np.float64),
        np.asarray(dpw_l, dtype=np.float64),
    )
    vgrp_dec = _decompose_settlement_metric(
        y_a,
        np.asarray(svt_l, dtype=np.float64),
        np.asarray(dvt_l, dtype=np.float64),
        pw_a,
        np.asarray(svw_l, dtype=np.float64),
        np.asarray(dvw_l, dtype=np.float64),
    )
    revs: dict[str, Any] = {
        "n_threat_roots_ge2": len(r_dvt),
        "true_vgrp_vs_p_worlds": _reversal_stats_for_roots(r_dvt, r_pw, 1.0e-9),
        "true_vgrp_vs_worlds_vgrp": _reversal_stats_for_roots(r_dvt, r_dvw, 1.0e-9),
        "true_pts_vs_p_worlds": _reversal_stats_for_roots(r_dpt, r_pw, 1.0e-6),
        "true_pts_vs_worlds_pts": _reversal_stats_for_roots(r_dpt, r_dpw, 1.0e-6),
        "worlds_vgrp_vs_p_worlds": _reversal_stats_for_roots(r_dvw, r_pw, 1.0e-9),
        "worlds_pts_vs_p_worlds": _reversal_stats_for_roots(r_dpw, r_pw, 1.0e-6),
    }
    if b2d is not None:
        revs["true_vgrp_vs_b2_danger"] = _reversal_stats_for_roots(r_dvt, r_b2, 1.0e-9)
        revs["true_pts_vs_b2_danger"] = _reversal_stats_for_roots(r_dpt, r_b2, 1.0e-6)
        revs["worlds_vgrp_vs_b2_danger"] = _reversal_stats_for_roots(r_dvw, r_b2, 1.0e-9)
        revs["worlds_pts_vs_b2_danger"] = _reversal_stats_for_roots(r_dpw, r_b2, 1.0e-6)
    return {
        "n_valid_roots": int(np.sum(vt)),
        "pts": pts_dec,
        "vgrp": vgrp_dec,
        "reversals": revs,
    }


def _clustered_mean_se_np(vals: np.ndarray, cluster_ids: np.ndarray) -> tuple[float, float, int]:
    """Exact sample mean and Taylor-linearized cluster-robust SE over possibly unequal clusters."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    c = np.asarray(cluster_ids).reshape(-1)
    if v.shape[0] != c.shape[0]:
        raise ValueError(f"vals ({v.shape[0]}) and cluster_ids ({c.shape[0]}) length mismatch")
    n = int(v.size)
    if n == 0:
        return 0.0, 0.0, 0
    mu = float(np.mean(v))
    _, inv = np.unique(c, return_inverse=True)
    n_cl = int(np.max(inv)) + 1
    if n_cl <= 1:
        return mu, 0.0, n_cl
    resid = np.bincount(inv, weights=v, minlength=n_cl) - (
        np.bincount(inv, minlength=n_cl).astype(np.float64) * mu
    )
    se = math.sqrt(max(0.0, (n_cl / float(n_cl - 1)) * float(np.sum(resid * resid)))) / float(n)
    return mu, se, n_cl


def _bf16_u16_to_f32_local(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


def _extract_dealer_and_honba_from_tok(
    tok_pub: np.ndarray | None, g_cnt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `opp_is_dealer [G, 3]` bool and `honba [G]` f64 from public tokens (or defaults)."""
    opp_is_dealer = np.zeros((g_cnt, 3), dtype=bool)
    honba = np.zeros((g_cnt,), dtype=np.float64)
    if tok_pub is None or g_cnt == 0:
        return opp_is_dealer, honba
    tok = np.asarray(tok_pub)
    if tok.ndim == 3 and int(tok.shape[0]) == g_cnt:
        t_rows, t_cols = int(tok.shape[1]), int(tok.shape[2])
        if t_rows >= 38 and t_cols > 4:
            opp_is_dealer = _bf16_u16_to_f32_local(tok[:, 35:38, 4]) > 0.5
        if t_rows > 38 and t_cols > 12:
            honba = np.rint(
                np.maximum(_bf16_u16_to_f32_local(tok[:, 38, 12]).astype(np.float64) * 8.0, 0.0)
            )
    return opp_is_dealer, honba


def _extract_hero_ron_pts_per_pair_np(
    phys_u32: np.ndarray,
    g_idx: np.ndarray,
    faces: np.ndarray,
    opp_is_dealer: np.ndarray,
    honba: np.ndarray,
) -> np.ndarray:
    """Compute exact hero settlement point loss per shortlist discard pair from packed `phys_u32`.

    Supports both bank physics `(G, N, 3, 4)` -> `(P, N)` and true physics `(G, 3, 4)` -> `(P,)`.
    Uses `w3` packed mean base points `((w3 >> 14) & 0x3FF) * 10`, dealer 6x vs non-dealer 4x
    ceil-100 payment, multi-Ron summation, and `300 * honba` when any opponent has legal Ron.
    """
    pu = np.asarray(phys_u32, dtype=np.uint32)
    bits = np.uint64(1) << np.asarray(faces, dtype=np.uint64)
    _, lr, _, _ = decode_world_physics_masks(pu)
    bp_i64 = ((pu[..., 3] >> np.uint32(14)) & np.uint32(0x3FF)).astype(np.int64) * 10
    if pu.ndim == 4:
        mult_i64 = np.where(opp_is_dealer[:, None, :], 6, 4).astype(np.int64)
        seat_pts = (((bp_i64 * mult_i64 + 99) // 100) * 100).astype(np.float64)
        lr_p = lr[g_idx]
        hit_p = (lr_p & bits[:, None, None]) != 0
        any_ron = np.any(hit_p, axis=2)
        base_pay = np.sum(np.where(hit_p, seat_pts[g_idx], 0.0), axis=2)
        return base_pay + np.where(any_ron, (300.0 * honba[g_idx])[:, None], 0.0)
    if pu.ndim == 3:
        mult_i64 = np.where(opp_is_dealer, 6, 4).astype(np.int64)
        seat_pts = (((bp_i64 * mult_i64 + 99) // 100) * 100).astype(np.float64)
        lr_p = lr[g_idx]
        hit_p = (lr_p & bits[:, None]) != 0
        any_ron = np.any(hit_p, axis=1)
        base_pay = np.sum(np.where(hit_p, seat_pts[g_idx], 0.0), axis=1)
        return base_pay + np.where(any_ron, 300.0 * honba[g_idx], 0.0)
    raise ValueError(f"Expected 3D or 4D phys_u32, got shape {pu.shape}")


def _enum_weak_compositions(total: int, n_parts: int) -> list[tuple[int, ...]]:
    """Enumerate all `n_parts`-tuples of non-negative integers summing to `total`."""
    if n_parts <= 0:
        return [()] if total == 0 else []
    if n_parts == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for head in range(total + 1):
        for tail in _enum_weak_compositions(total - head, n_parts - 1):
            out.append((head, *tail))
    return out


def exact_snis_covariance_identity(
    p_star: np.ndarray,
    r_branches: np.ndarray,
    branch_counts: Sequence[int] | np.ndarray,
    f_vals: np.ndarray,
    *,
    w_model: np.ndarray | None = None,
    max_compositions: int = 200_000,
) -> dict[str, Any]:
    """Exact finite-`N` enumeration of Report #6.1 (#7) §4.1–§4.2 `B` vs `B^+` SNIS identities.

    Given discrete target distribution `p_star [S]`, branch proposal laws `r_branches [B, S]`,
    deterministic branch quotas `branch_counts [B]` (`N = sum_b k_b >= 1`), scalar moment
    `f_vals [S]`, and optional unnormalized model weights `w_model [S]` (defaulting to exact
    density ratio `w*(x) = p*(x) / q(x)` with `q = (1/N) sum_b k_b r_b`), exactly enumerates
    all bank multisets `B` and truth-inserted Neal conditional ensembles `B^+` to verify:
      - `total_err == protocol_err + calib_err` identically;
      - under exact `w*`, `calib_err = E[f_hat(B^+) - f(X*)] == 0` for EVERY finite `N >= 1`;
      - `protocol_err = E[f_hat(B) - f_hat(B^+)] == -Cov_B(Z_B*, f_hat(B))` identically.
    """
    ps = np.asarray(p_star, dtype=np.float64).reshape(-1)
    fv = np.asarray(f_vals, dtype=np.float64).reshape(-1)
    n_states = int(ps.shape[0])
    if n_states == 0 or fv.shape != (n_states,):
        raise ValueError(f"p_star {ps.shape} and f_vals {fv.shape} must be non-empty matching 1D")
    if (not bool(np.all(np.isfinite(ps)))) or bool(np.any(ps < 0.0)):
        raise ValueError("p_star must be finite and >= 0.0")
    if not math.isclose(float(np.sum(ps)), 1.0, abs_tol=1.0e-9):
        raise ValueError(f"p_star must sum to 1.0, got {float(np.sum(ps))}")
    if not bool(np.all(np.isfinite(fv))):
        raise ValueError("f_vals must be finite")

    rb = np.asarray(r_branches, dtype=np.float64)
    if rb.ndim == 1:
        rb = rb[None, :]
    if rb.ndim != 2 or rb.shape[1] != n_states:
        raise ValueError(f"r_branches must have shape (B, {n_states}), got {rb.shape}")
    kc = np.asarray(branch_counts, dtype=np.int64).reshape(-1)
    n_branches = int(rb.shape[0])
    if kc.shape != (n_branches,) or bool(np.any(kc < 0)):
        raise ValueError(f"branch_counts must be {n_branches} non-negative ints, got {kc!r}")
    k_tot = int(np.sum(kc))
    if k_tot <= 0:
        raise ValueError("sum(branch_counts) must be >= 1")
    for b in range(n_branches):
        if int(kc[b]) > 0:
            if (not bool(np.all(np.isfinite(rb[b])))) or bool(np.any(rb[b] < 0.0)):
                raise ValueError(f"r_branches[{b}] must be finite and >= 0.0")
            if not math.isclose(float(np.sum(rb[b])), 1.0, abs_tol=1.0e-9):
                raise ValueError(f"Active r_branches[{b}] must sum to 1.0")

    q_mix = np.sum((kc.astype(np.float64) / float(k_tot))[:, None] * rb, axis=0)
    if bool(np.any((ps > 0.0) & (q_mix <= 0.0))):
        raise ValueError("Absolute continuity violated: p_star > 0 where mixture q_mix == 0")
    w_star = np.where(q_mix > 0.0, ps / np.maximum(q_mix, 1.0e-300), 0.0)
    if w_model is None:
        w_eff = w_star.copy()
    else:
        w_eff = np.asarray(w_model, dtype=np.float64).reshape(-1)
        if w_eff.shape != (n_states,) or (not bool(np.all(np.isfinite(w_eff)))):
            raise ValueError(f"w_model must be finite shape ({n_states},), got {w_eff.shape}")
        if bool(np.any(w_eff < 0.0)):
            raise ValueError("w_model must be >= 0.0")

    active_b = [b for b in range(n_branches) if int(kc[b]) > 0]
    branch_comps: list[list[tuple[tuple[int, ...], float]]] = []
    tot_cards = 1
    for b in active_b:
        kb = int(kc[b])
        sup_s = [s for s in range(n_states) if rb[b, s] > 0.0]
        comps_b = _enum_weak_compositions(kb, len(sup_s))
        tot_cards *= len(comps_b)
        if tot_cards > int(max_compositions):
            raise ValueError(
                f"Enumeration size {tot_cards} exceeds max_compositions={max_compositions}"
            )
        log_kb_fact = math.lgamma(kb + 1)
        entries_b: list[tuple[tuple[int, ...], float]] = []
        for c_sub in comps_b:
            full_c = [0] * n_states
            log_p = log_kb_fact
            for idx_s, cnt in zip(sup_s, c_sub):
                full_c[idx_s] = cnt
                if cnt > 0:
                    log_p += cnt * math.log(float(rb[b, idx_s])) - math.lgamma(cnt + 1)
            entries_b.append((tuple(full_c), math.exp(log_p)))
        branch_comps.append(entries_b)

    # Exact Neal conditional branch responsibilities rho[b, x] = k_b r_b(x) / (N q_mix(x)).
    rho_bx = np.zeros((len(active_b), n_states), dtype=np.float64)
    for bi, b in enumerate(active_b):
        rho_bx[bi] = np.where(
            q_mix > 0.0,
            (float(kc[b]) * rb[b]) / np.maximum(float(k_tot) * q_mix, 1.0e-300),
            0.0,
        )

    import itertools

    mean_b = 0.0
    mean_b_plus = 0.0
    e_z_eff = 0.0
    e_z_eff_f = 0.0
    e_z_star = 0.0
    e_z_star_f = 0.0
    prob_sum = 0.0
    n_comps = 0
    inv_n = 1.0 / float(k_tot)

    for prod_item in itertools.product(*branch_comps):
        n_comps += 1
        p_bank = 1.0
        n_vec = np.zeros(n_states, dtype=np.int64)
        c_mat: list[tuple[int, ...]] = []
        for c_b, pb in prod_item:
            p_bank *= pb
            c_mat.append(c_b)
            n_vec += np.asarray(c_b, dtype=np.int64)
        prob_sum += p_bank

        w_sum_b = float(np.dot(n_vec, w_eff))
        wf_sum_b = float(np.dot(n_vec, w_eff * fv))
        f_hat_b = (wf_sum_b / w_sum_b) if w_sum_b > 0.0 else 0.0
        z_eff_b = w_sum_b * inv_n
        z_star_b = float(np.dot(n_vec, w_star)) * inv_n

        mean_b += p_bank * f_hat_b
        e_z_eff += p_bank * z_eff_b
        e_z_eff_f += p_bank * z_eff_b * f_hat_b
        e_z_star += p_bank * z_star_b
        e_z_star_f += p_bank * z_star_b * f_hat_b

        # Exact conditional expectation E[f_hat(B^+) | B] over X* ~ p_star and Neal slot j*.
        e_f_plus_given_b = 0.0
        for x in range(n_states):
            px = float(ps[x])
            if px <= 0.0:
                continue
            wx = float(w_eff[x])
            wfx = wx * float(fv[x])
            for bi, b in enumerate(active_b):
                rho = float(rho_bx[bi, x])
                if rho <= 0.0:
                    continue
                inv_kb = 1.0 / float(kc[b])
                c_b = c_mat[bi]
                for y in range(n_states):
                    cy = c_b[y]
                    if cy <= 0:
                        continue
                    w_sum_p = w_sum_b - float(w_eff[y]) + wx
                    wf_sum_p = wf_sum_b - float(w_eff[y] * fv[y]) + wfx
                    f_hat_p = (wf_sum_p / w_sum_p) if w_sum_p > 0.0 else 0.0
                    e_f_plus_given_b += px * rho * (float(cy) * inv_kb) * f_hat_p
        mean_b_plus += p_bank * e_f_plus_given_b

    mean_true = float(np.dot(ps, fv))
    total_err = mean_b - mean_true
    protocol_err = mean_b - mean_b_plus
    calib_err = mean_b_plus - mean_true
    cov_z_f = e_z_eff_f - e_z_eff * mean_b
    cov_z_rel_f = (cov_z_f / e_z_eff) if e_z_eff > 0.0 else 0.0
    cov_z_star_f = e_z_star_f - e_z_star * mean_b
    return {
        "k_total": k_tot,
        "n_states": n_states,
        "n_compositions": n_comps,
        "prob_sum": prob_sum,
        "q_mix": [float(x) for x in q_mix.tolist()],
        "mean_B": mean_b,
        "mean_B_plus": mean_b_plus,
        "mean_true": mean_true,
        "total_err": total_err,
        "protocol_err": protocol_err,
        "calib_err": calib_err,
        "conservation_err": abs(total_err - (protocol_err + calib_err)),
        "e_z_b": e_z_eff,
        "e_z_star": e_z_star,
        "cov_z_f": cov_z_f,
        "neg_cov_z_f": -cov_z_f,
        "cov_z_rel_f": cov_z_rel_f,
        "neg_cov_z_rel_f": -cov_z_rel_f,
        "cov_z_star_f": cov_z_star_f,
        "neg_cov_z_star_f": -cov_z_star_f,
        "snis_identity_err": abs(total_err - (-cov_z_f)),
        "protocol_cov_star_err": abs(protocol_err - (-cov_z_star_f)),
    }
