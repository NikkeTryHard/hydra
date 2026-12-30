"""AIVAT ridge scoring, Student-t intervals, and quad summary statistics."""

from __future__ import annotations

import math

import numpy as np

from hydra3_tpu.ext.eval_ext.combat_metrics import EvalMetricsBlock
from hydra3_tpu.ext.eval_ext.config import (
    AIVAT_CHANNELS,
    AIVAT_MIN_QUADS_PER_DIR,
    K_HOTELLING_BIAS_FAIL_P,
    K_MR_W,
    K_PL_NORM_W,
    K_PL_RAW_W,
    K_PT7D_W,
    K_PT9D_W,
    K_RIDGE_GAMMAS,
    K_Z95,
    EvalAivatFitDiag,
)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for `I_x(a, b)` (`v72_eval_stats_aivat.cpp:17-60`)."""
    tiny = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        dm = float(m)
        m2 = 2.0 * dm
        aa = dm * (b - dm) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3.0e-12:
            break
    return h


def reg_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta `I_x(a, b)` accurate to `< 1e-11` (`v72_eval_stats_aivat.cpp`)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def student_t_two_sided_tail(t: float, df: float) -> float:
    if t <= 0.0:
        return 1.0
    x = df / (df + t * t)
    return reg_incomplete_beta(x, 0.5 * df, 0.5)


def student_t_pdf(t: float, df: float) -> float:
    log_c = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    return math.exp(log_c - 0.5 * (df + 1.0) * math.log1p((t * t) / df))


def student_t_crit95(df: float) -> float:
    """Exact two-sided 95% Student-t critical value (`v72_eval_stats.cpp:271-319`)."""
    if not (df > 0.0) or not math.isfinite(df) or df > 1.0e6:
        return K_Z95
    if abs(df - 1.0) < 1.0e-12:
        return 12.706204736432095
    lo = K_Z95
    hi = 12.706205 if df >= 1.0 else 1000.0
    while student_t_two_sided_tail(hi, df) > 0.05 and hi < 1.0e8:
        hi *= 2.0
    z = K_Z95
    z2 = z * z
    inv_df = 1.0 / df
    g1 = (z2 + 1.0) * z * 0.25
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    t = z + inv_df * (g1 + inv_df * (g2 + inv_df * g3))
    if math.isnan(t) or t <= lo or t >= hi:
        t = 0.5 * (lo + hi)
    for _ in range(24):
        f = student_t_two_sided_tail(t, df) - 0.05
        if abs(f) < 1.0e-12:
            break
        if f > 0.0:
            lo = t
        else:
            hi = t
        deriv = -2.0 * student_t_pdf(t, df)
        next_t = 0.5 * (lo + hi)
        if abs(deriv) > 1.0e-15:
            cand = t - f / deriv
            if lo < cand < hi:
                next_t = cand
        step = abs(next_t - t)
        t = next_t
        if step < 1.0e-11:
            break
    return t


def asymp_cs95_multiplier(n_quads: float) -> float:
    """Waudby-Smith et al. (2024) Robbins normal-mixture 95% AsympCS (`v72_eval_stats.cpp:321`)."""
    if not (n_quads > 1.0) or not math.isfinite(n_quads):
        return K_Z95
    alpha = 0.05
    q_opt = 256.0
    neg2_log_a = -2.0 * math.log(alpha)
    rho_sq = (neg2_log_a + math.log1p(neg2_log_a)) / q_opt
    q_rho2 = n_quads * rho_sq
    m_cs = math.sqrt(2.0 * (1.0 + 1.0 / q_rho2) * math.log(math.sqrt(q_rho2 + 1.0) / alpha))
    return max(m_cs, student_t_crit95(n_quads - 1.0))


def _quad_form_4(g: np.ndarray, cov: np.ndarray) -> float:
    return max(0.0, float(g @ cov @ g))


def _compute_mean_and_cov4(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nq = int(rates.shape[0])
    if nq == 0:
        return np.zeros(4, dtype=np.float64), np.zeros((4, 4), dtype=np.float64)
    p_mean = np.mean(rates, axis=0)
    if nq <= 1:
        return p_mean, np.zeros((4, 4), dtype=np.float64)
    diff = rates - p_mean[None, :]
    cov_mean = (diff.T @ diff) / float((nq - 1) * nq)
    return p_mean, cov_mean


def _welch_df(
    w: np.ndarray,
    cov1: np.ndarray,
    df1: float,
    cov3: np.ndarray,
    df3: float,
) -> float:
    v1 = _quad_form_4(w, cov1)
    v3 = _quad_form_4(w, cov3)
    denom = ((v1 * v1) / df1 if df1 > 0.0 else 0.0) + ((v3 * v3) / df3 if df3 > 0.0 else 0.0)
    if denom <= 1.0e-30:
        return max(1.0, df1 + df3)
    s = v1 + v3
    return max(1.0, (s * s) / denom)


def _populate_metrics_from_mean_cov(
    p_mean: np.ndarray,
    cov_mean: np.ndarray,
    df_pl: float,
    df_7d: float,
    df_9d: float,
    df_mr: float,
    n_quads_cs: float,
    quantile_rates: np.ndarray,
    mean_score: float,
    uma_lambda: float,
) -> EvalMetricsBlock:
    out = EvalMetricsBlock()
    nq = int(quantile_rates.shape[0])
    out.quads_completed = nq
    out.games_completed = nq * 4
    out.mean_score = float(mean_score)
    if nq == 0:
        return out

    out.rank_rates = [float(p_mean[i]) for i in range(4)]
    pt_uma_w = np.array([90.0, 45.0, 0.0, -15.0 * float(uma_lambda)], dtype=np.float64)

    out.mean_rank = float(K_MR_W @ p_mean)
    out.mean_rank_se = math.sqrt(_quad_form_4(K_MR_W, cov_mean))
    out.mean_pt = float(pt_uma_w @ p_mean)
    out.mean_pt_se = math.sqrt(_quad_form_4(pt_uma_w, cov_mean))
    out.pt_7d = float(K_PT7D_W @ p_mean)
    out.pt_7d_se = math.sqrt(_quad_form_4(K_PT7D_W, cov_mean))
    out.pt_9d = float(K_PT9D_W @ p_mean)
    out.pt_9d_rel = out.pt_9d + 7.5
    out.pt_9d_se = math.sqrt(_quad_form_4(K_PT9D_W, cov_mean))
    out.arena_pl_norm = float(K_PL_NORM_W @ p_mean)
    out.arena_pl_norm_se = math.sqrt(_quad_form_4(K_PL_NORM_W, cov_mean))
    out.arena_pl_raw = float(K_PL_RAW_W @ p_mean)
    out.arena_pl_raw_se = math.sqrt(_quad_form_4(K_PL_RAW_W, cov_mean))

    t_pl = student_t_crit95(df_pl)
    t_7d = student_t_crit95(df_7d)
    t_9d = student_t_crit95(df_9d)
    t_mr = student_t_crit95(df_mr)
    out.arena_pl_raw_ci95_lo = out.arena_pl_raw - t_pl * out.arena_pl_raw_se
    out.arena_pl_raw_ci95_hi = out.arena_pl_raw + t_pl * out.arena_pl_raw_se
    m_cs = max(asymp_cs95_multiplier(n_quads_cs), t_pl)
    out.arena_pl120_cs95_lo = 120.0 * (out.arena_pl_raw - m_cs * out.arena_pl_raw_se)
    out.arena_pl120_cs95_hi = 120.0 * (out.arena_pl_raw + m_cs * out.arena_pl_raw_se)
    out.pt_7d_ci95_lo = out.pt_7d - t_7d * out.pt_7d_se
    out.pt_7d_ci95_hi = out.pt_7d + t_7d * out.pt_7d_se
    out.pt_9d_rel_ci95_lo = out.pt_9d_rel - t_9d * out.pt_9d_se
    out.pt_9d_rel_ci95_hi = out.pt_9d_rel + t_9d * out.pt_9d_se
    out.mean_rank_ci95_lo = out.mean_rank - t_mr * out.mean_rank_se
    out.mean_rank_ci95_hi = out.mean_rank + t_mr * out.mean_rank_se

    def _quantiles(w: np.ndarray) -> tuple[float, float]:
        vals = np.sort(quantile_rates @ w)
        i05 = min(nq - 1, math.floor(0.05 * float(nq - 1)))
        i95 = min(nq - 1, math.ceil(0.95 * float(nq - 1)))
        return float(vals[i05]), float(vals[i95])

    out.arena_pl_raw_p05, out.arena_pl_raw_p95 = _quantiles(K_PL_RAW_W)
    out.pt_7d_p05, out.pt_7d_p95 = _quantiles(K_PT7D_W)
    out.mean_rank_p05, out.mean_rank_p95 = _quantiles(K_MR_W)

    if p_mean[3] > 1.0e-9:
        inv_p4 = 1.0 / float(p_mean[3])
        out.stable_dan_houou = (6.0 * float(p_mean[0]) + 3.0 * float(p_mean[1])) * inv_p4 - 2.0
        gh = np.array(
            [6.0 * inv_p4, 3.0 * inv_p4, 0.0, -(out.stable_dan_houou + 2.0) * inv_p4],
            dtype=np.float64,
        )
        out.stable_dan_houou_se = math.sqrt(_quad_form_4(gh, cov_mean))

        out.stable_dan_tokujou = (5.0 * float(p_mean[0]) + 2.0 * float(p_mean[1])) * inv_p4 - 2.0
        gt = np.array(
            [5.0 * inv_p4, 2.0 * inv_p4, 0.0, -(out.stable_dan_tokujou + 2.0) * inv_p4],
            dtype=np.float64,
        )
        out.stable_dan_tokujou_se = math.sqrt(_quad_form_4(gt, cov_mean))
    else:
        out.stable_dan_houou = 0.0
        out.stable_dan_houou_se = 0.0
        out.stable_dan_tokujou = 0.0
        out.stable_dan_tokujou_se = 0.0
    return out


def _compute_metrics_from_rates(
    rates: np.ndarray,
    mean_score: float,
    uma_lambda: float,
) -> EvalMetricsBlock:
    p_mean, cov_mean = _compute_mean_and_cov4(rates)
    nq = float(rates.shape[0])
    df = max(0.0, nq - 1.0)
    return _populate_metrics_from_mean_cov(
        p_mean, cov_mean, df, df, df, df, nq, rates, mean_score, uma_lambda
    )


def _compute_pl_oof_ss(raw_rates: np.ndarray, adj_rates: np.ndarray) -> tuple[float, float]:
    nq = min(int(raw_rates.shape[0]), int(adj_rates.shape[0]))
    if nq < 2:
        return 0.0, 0.0
    raw_pl = raw_rates[:nq] @ K_PL_RAW_W
    adj_pl = adj_rates[:nq] @ K_PL_RAW_W
    raw_mean = float(np.mean(raw_pl))
    sst = float(np.sum((raw_pl - raw_mean) ** 2))
    sse = float(np.sum((adj_pl - raw_mean) ** 2))
    return sst, sse


def _compute_pl_delta_stats(adj_rates: np.ndarray, raw_rates: np.ndarray) -> tuple[float, float]:
    nq = min(int(adj_rates.shape[0]), int(raw_rates.shape[0]))
    if nq == 0:
        return 0.0, 0.0
    delta = (adj_rates[:nq] - raw_rates[:nq]) @ K_PL_RAW_W
    mean_d = float(np.mean(delta))
    if nq <= 1:
        return mean_d, 0.0
    var_mean = float(np.sum((delta - mean_d) ** 2)) / float((nq - 1) * nq)
    return mean_d, var_mean


def compute_zero_bias_diagnostics(cv_mat: np.ndarray, out: EvalMetricsBlock) -> None:
    """Exact 20-ch zero-mean z-audit + Hotelling T^2 (`v72_eval_stats_aivat.cpp:334-442`)."""
    nq = int(cv_mat.shape[0])
    if nq < 4:
        return
    dn = float(nq)
    act_cols: list[int] = []
    means: list[float] = []
    stds: list[float] = []
    for c in range(AIVAT_CHANNELS):
        col = cv_mat[:, c]
        m = float(np.mean(col))
        sd = float(np.sqrt(np.sum((col - m) ** 2) / (dn - 1.0)))
        se = sd / math.sqrt(dn)
        if sd > 1.0e-5 and se > 1.0e-7:
            out.aivat_active_channels += 1
            z = m / se
            out.aivat_channel_z[c] = z
            az = abs(z)
            if az > out.aivat_max_abs_z:
                out.aivat_max_abs_z = az
                out.aivat_worst_channel = c
            act_cols.append(c)
            means.append(m)
            stds.append(sd)

    p = len(act_cols)
    if p > 0 and nq >= p + 2:
        m_arr = np.asarray(means, dtype=np.float64)
        inv_sd = 1.0 / np.asarray(stds, dtype=np.float64)
        z_mat = (cv_mat[:, act_cols] - m_arr[None, :]) * inv_sd[None, :]
        corr = (z_mat.T @ z_mat) / (dn - 1.0)
        corr[np.diag_indices(p)] += 1.0e-4
        v = m_arr * inv_sd
        try:
            l_chol = np.linalg.cholesky(corr)
            y = np.linalg.solve(l_chol, v)
            w = np.linalg.solve(l_chol.T, y)
            quad_v = float(v @ w)
            t2 = max(0.0, dn * quad_v)
            out.aivat_hotelling_t2 = t2
            d1 = float(p)
            d2 = dn - d1
            f_stat = (d2 / (d1 * (dn - 1.0))) * t2
            if f_stat > 0.0:
                out.aivat_hotelling_p = reg_incomplete_beta(
                    d2 / (d2 + d1 * f_stat), 0.5 * d2, 0.5 * d1
                )
            else:
                out.aivat_hotelling_p = 1.0
        except np.linalg.LinAlgError:
            pass


def _fit_fold_ridge_with_lambda(
    p_mat: np.ndarray,
    cv_mat: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[float, list[int], np.ndarray, np.ndarray | None]:
    """Exact Sherman-Morrison LOO-PRESS simplex-preserving ridge (`v72_eval_stats_aivat.cpp:165`)."""
    n_tr = int(train_idx.size)
    if n_tr < 8:
        return -1.0, [], np.empty(0, dtype=np.float64), None

    dn_tr = float(n_tr)
    y_tr = p_mat[train_idx]  # [n_tr, 4]
    cv_tr = cv_mat[train_idx]  # [n_tr, 20]
    y_mean = np.mean(y_tr, axis=0)
    yc = y_tr - y_mean[None, :]
    y_pl = yc @ K_PL_RAW_W
    sse_null = float(np.sum(y_pl * y_pl))

    rms = np.sqrt(np.mean(cv_tr * cv_tr, axis=0))
    active_cols = [c for c in range(AIVAT_CHANNELS) if float(rms[c]) > 1.0e-9]
    k = len(active_cols)
    if k == 0:
        return -1.0, [], np.empty(0, dtype=np.float64), None

    invs = 1.0 / rms[active_cols]
    x_mat = cv_tr[:, active_cols] * invs[None, :]  # [n_tr, k]
    xtx = x_mat.T @ x_mat  # [k, k]
    xty = x_mat.T @ yc  # [k, 4]
    eye_k = np.eye(k, dtype=np.float64)

    best_lambda = -1.0
    best_press = sse_null
    for gamma in K_RIDGE_GAMMAS:
        lam = gamma * dn_tr
        a_mat = xtx + lam * eye_k
        try:
            l_chol = np.linalg.cholesky(a_mat)
        except np.linalg.LinAlgError:
            continue
        # Solve (L L^T) b = xty and (L L^T) inv_a = I
        b_work = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, xty))
        b_pl = b_work @ K_PL_RAW_W
        inv_l = np.linalg.solve(l_chol, eye_k)
        inv_a = np.linalg.solve(l_chol.T, inv_l)

        pred = x_mat @ b_pl
        hii = np.sum((x_mat @ inv_a) * x_mat, axis=1)
        denom = 1.0 - hii
        if bool(np.any(denom <= 1.0e-3)):
            continue
        loo_err = (y_pl - pred) / denom
        press = float(np.sum(loo_err * loo_err))
        if press < best_press:
            best_press = press
            best_lambda = lam

    if best_lambda < 0.0:
        return -1.0, active_cols, invs, np.zeros((k, 4), dtype=np.float64)

    a_best = xtx + best_lambda * eye_k
    try:
        l_best = np.linalg.cholesky(a_best)
        beta = np.linalg.solve(l_best.T, np.linalg.solve(l_best, xty))
    except np.linalg.LinAlgError:
        return -1.0, active_cols, invs, None
    return best_lambda, active_cols, invs, beta


def summarize_eval_quads_with_diag(
    p_mat: np.ndarray,
    scores: np.ndarray,
    cv_mat: np.ndarray,
    *,
    uma_lambda: float = 8.5,
    use_aivat: bool = True,
) -> tuple[EvalMetricsBlock, np.ndarray, EvalAivatFitDiag]:
    """Exact 1:1 port of `hydra3::v72::summarize_eval_quads_with_diag` (`v72_eval_stats.cpp:337`)."""
    p_arr = np.asarray(p_mat, dtype=np.float64).reshape(-1, 4)
    sc_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    cv_arr = np.asarray(cv_mat, dtype=np.float64).reshape(-1, AIVAT_CHANNELS)
    nq = int(p_arr.shape[0])
    diag = EvalAivatFitDiag()
    if nq == 0:
        return EvalMetricsBlock(), np.empty((0, 4), dtype=np.float64), diag

    mean_score = float(np.mean(sc_arr)) if sc_arr.size > 0 else 25000.0
    raw = _compute_metrics_from_rates(p_arr, mean_score, uma_lambda)
    out = _compute_metrics_from_rates(p_arr, mean_score, uma_lambda)
    out.raw_mean_rank = raw.mean_rank
    out.raw_mean_rank_se = raw.mean_rank_se
    out.raw_pt_7d = raw.pt_7d
    out.raw_pt_7d_se = raw.pt_7d_se
    out.raw_arena_pl_raw = raw.arena_pl_raw
    out.raw_arena_pl_raw_se = raw.arena_pl_raw_se
    out.raw_rank_rates = list(raw.rank_rates)

    if use_aivat:
        compute_zero_bias_diagnostics(cv_arr, out)

    if (not use_aivat) or (nq < AIVAT_MIN_QUADS_PER_DIR) or (out.aivat_active_channels == 0):
        return out, p_arr.copy(), diag

    if out.aivat_hotelling_p < K_HOTELLING_BIAS_FAIL_P:
        return out, p_arr.copy(), diag

    k_folds = 8 if nq >= 32 else (4 if nq >= 16 else 2)
    adj_rates = p_arr.copy()
    all_idx = np.arange(nq, dtype=np.int64)
    lambda_sum = 0.0
    lambda_cnt = 0
    for f in range(k_folds):
        train_idx = all_idx[(all_idx % k_folds) != f]
        test_idx = all_idx[(all_idx % k_folds) == f]
        fold_lam, cols, invs, beta = _fit_fold_ridge_with_lambda(p_arr, cv_arr, train_idx)
        if beta is None:
            return out, p_arr.copy(), diag
        if fold_lam >= 0.0:
            lambda_sum += fold_lam
            lambda_cnt += 1
        x_test = cv_arr[test_idx][:, cols] * invs[None, :]
        adj_rates[test_idx] -= x_test @ beta

    adj = _compute_metrics_from_rates(adj_rates, mean_score, uma_lambda)
    adj.aivat_applied = True
    adj.aivat_k_folds = k_folds
    adj.aivat_active_channels = out.aivat_active_channels
    adj.aivat_worst_channel = out.aivat_worst_channel
    adj.aivat_max_abs_z = out.aivat_max_abs_z
    adj.aivat_channel_z = list(out.aivat_channel_z)
    adj.aivat_hotelling_t2 = out.aivat_hotelling_t2
    adj.aivat_hotelling_p = out.aivat_hotelling_p

    d_mean, d_var = _compute_pl_delta_stats(adj_rates, p_arr)
    d_se = math.sqrt(max(0.0, d_var))
    adj.aivat_hausman_z = (d_mean / d_se) if d_se > 1.0e-12 else 0.0

    adj.raw_mean_rank = raw.mean_rank
    adj.raw_mean_rank_se = raw.mean_rank_se
    adj.raw_pt_7d = raw.pt_7d
    adj.raw_pt_7d_se = raw.pt_7d_se
    adj.raw_arena_pl_raw = raw.arena_pl_raw
    adj.raw_arena_pl_raw_se = raw.arena_pl_raw_se
    adj.raw_rank_rates = list(raw.rank_rates)
    if adj.arena_pl_raw_se > 1.0e-12 and raw.arena_pl_raw_se > 1.0e-12:
        ratio = raw.arena_pl_raw_se / adj.arena_pl_raw_se
        adj.aivat_vr_factor = ratio * ratio
    else:
        adj.aivat_vr_factor = 1.0

    sst, sse = _compute_pl_oof_ss(p_arr, adj_rates)
    diag.oof_r2 = (1.0 - sse / sst) if sst > 1.0e-18 else 0.0
    diag.best_lambda = (lambda_sum / float(lambda_cnt)) if lambda_cnt > 0 else -1.0
    return adj, adj_rates, diag
