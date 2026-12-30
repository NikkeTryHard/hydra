"""Bidirectional quad combiner and ClearML-compatible JSON summary assembly."""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _compute_mean_and_cov4,
    _compute_metrics_from_rates,
    _compute_pl_delta_stats,
    _compute_pl_oof_ss,
    _populate_metrics_from_mean_cov,
    _welch_df,
    summarize_eval_quads_with_diag,
)
from hydra3_tpu.ext.eval_ext.combat_metrics import (
    EvalCombatCounts,
    EvalMetricsBlock,
    combat_counts_to_dict,
    decompose_pl120_thresholds,
)
from hydra3_tpu.ext.eval_ext.config import (
    AIVAT_CHANNELS,
    K_HOTELLING_BIAS_FAIL_P,
    K_MR_W,
    K_PL_RAW_W,
    K_PT7D_W,
    K_PT9D_W,
    EvalAivatFitDiag,
    ExtEvalConfig,
)


def _combine_bidirectional_quads_with_dir_rates(
    p_1v3: np.ndarray,
    score_1v3: np.ndarray,
    cv_1v3: np.ndarray,
    p_3v1_opp: np.ndarray,
    score_3v1_opp: np.ndarray,
    cv_3v1_opp: np.ndarray,
    *,
    uma_lambda: float = 8.5,
    use_aivat: bool = True,
    indep_directions: bool = True,
) -> tuple[
    EvalMetricsBlock,
    EvalMetricsBlock,
    EvalMetricsBlock,
    np.ndarray,
    np.ndarray,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
    np.ndarray,
    np.ndarray,
]:
    """Bidirectional combiner returning per-direction adjusted quad rates alongside net metrics."""
    r1_raw = np.asarray(p_1v3, dtype=np.float64).reshape(-1, 4)
    r3_raw = np.asarray(p_3v1_opp, dtype=np.float64).reshape(-1, 4)
    sc1 = np.asarray(score_1v3, dtype=np.float64).reshape(-1)
    sc3 = np.asarray(score_3v1_opp, dtype=np.float64).reshape(-1)

    s1, adj_1v3_dir, d1_diag = summarize_eval_quads_with_diag(
        r1_raw, sc1, cv_1v3, uma_lambda=uma_lambda, use_aivat=use_aivat
    )
    s3, adj_3v1_dir, d3_diag = summarize_eval_quads_with_diag(
        r3_raw, sc3, cv_3v1_opp, uma_lambda=uma_lambda, use_aivat=use_aivat
    )

    adj_1v3 = adj_1v3_dir
    adj_3v1 = adj_3v1_dir
    min_hotelling_p = min(s1.aivat_hotelling_p, s3.aivat_hotelling_p)
    bias_tripped = use_aivat and (min_hotelling_p < K_HOTELLING_BIAS_FAIL_P)
    if bias_tripped:
        adj_1v3 = r1_raw.copy()
        adj_3v1 = r3_raw.copy()

    n1 = int(r1_raw.shape[0])
    n3 = int(r3_raw.shape[0])
    nq = min(int(adj_1v3.shape[0]), int(adj_3v1.shape[0]))
    raw_sym = 0.25 + 0.5 * (r1_raw[:nq] - r3_raw[:nq])
    adj_sym = 0.25 + 0.5 * (adj_1v3[:nq] - adj_3v1[:nq])
    mean_score = float(np.mean(25000.0 + 0.5 * (sc1[:nq] - sc3[:nq]))) if nq > 0 else 25000.0

    def _summarize_indep(r1: np.ndarray, r3: np.ndarray, q_rates: np.ndarray) -> EvalMetricsBlock:
        m1, c1 = _compute_mean_and_cov4(r1)
        m3, c3 = _compute_mean_and_cov4(r3)
        m_net = 0.25 + 0.5 * (m1 - m3)
        c_net = 0.25 * (c1 + c3)
        df1 = max(0.0, float(r1.shape[0]) - 1.0)
        df3 = max(0.0, float(r3.shape[0]) - 1.0)
        return _populate_metrics_from_mean_cov(
            m_net,
            c_net,
            _welch_df(K_PL_RAW_W, c1, df1, c3, df3),
            _welch_df(K_PT7D_W, c1, df1, c3, df3),
            _welch_df(K_PT9D_W, c1, df1, c3, df3),
            _welch_df(K_MR_W, c1, df1, c3, df3),
            float(nq),
            q_rates,
            mean_score,
            uma_lambda,
        )

    if indep_directions and n1 > 0 and n3 > 0:
        raw_net = _summarize_indep(r1_raw, r3_raw, raw_sym)
        net = _summarize_indep(adj_1v3, adj_3v1, adj_sym)
    else:
        raw_net = _compute_metrics_from_rates(raw_sym, mean_score, uma_lambda)
        net = _compute_metrics_from_rates(adj_sym, mean_score, uma_lambda)

    net.quads_completed = s1.quads_completed + s3.quads_completed
    net.games_completed = s1.games_completed + s3.games_completed
    net.aivat_applied = (not bias_tripped) and (s1.aivat_applied or s3.aivat_applied)
    net.aivat_k_folds = max(s1.aivat_k_folds, s3.aivat_k_folds) if net.aivat_applied else 0
    net.aivat_active_channels = max(s1.aivat_active_channels, s3.aivat_active_channels)
    if s1.aivat_max_abs_z >= s3.aivat_max_abs_z:
        net.aivat_max_abs_z = s1.aivat_max_abs_z
        net.aivat_worst_channel = s1.aivat_worst_channel
    else:
        net.aivat_max_abs_z = s3.aivat_max_abs_z
        net.aivat_worst_channel = s3.aivat_worst_channel
    net.aivat_channel_z = [
        s1.aivat_channel_z[c]
        if abs(s1.aivat_channel_z[c]) >= abs(s3.aivat_channel_z[c])
        else s3.aivat_channel_z[c]
        for c in range(AIVAT_CHANNELS)
    ]
    net.aivat_hotelling_p = min_hotelling_p
    net.aivat_hotelling_t2 = (
        s1.aivat_hotelling_t2
        if s1.aivat_hotelling_p <= s3.aivat_hotelling_p
        else s3.aivat_hotelling_t2
    )
    if net.aivat_applied:
        if indep_directions:
            dm1, dv1 = _compute_pl_delta_stats(adj_1v3, r1_raw)
            dm3, dv3 = _compute_pl_delta_stats(adj_3v1, r3_raw)
            d_mean = 0.5 * (dm1 - dm3)
            d_se = 0.5 * math.sqrt(max(0.0, dv1 + dv3))
            net.aivat_hausman_z = (d_mean / d_se) if d_se > 1.0e-12 else 0.0
        else:
            d_mean, d_var = _compute_pl_delta_stats(adj_sym, raw_sym)
            d_se = math.sqrt(max(0.0, d_var))
            net.aivat_hausman_z = (d_mean / d_se) if d_se > 1.0e-12 else 0.0
    else:
        net.aivat_hausman_z = 0.0

    net.raw_mean_rank = raw_net.mean_rank
    net.raw_mean_rank_se = raw_net.mean_rank_se
    net.raw_pt_7d = raw_net.pt_7d
    net.raw_pt_7d_se = raw_net.pt_7d_se
    net.raw_arena_pl_raw = raw_net.arena_pl_raw
    net.raw_arena_pl_raw_se = raw_net.arena_pl_raw_se
    net.raw_rank_rates = list(raw_net.rank_rates)
    if net.arena_pl_raw_se > 1.0e-12 and raw_net.arena_pl_raw_se > 1.0e-12:
        ratio = raw_net.arena_pl_raw_se / net.arena_pl_raw_se
        net.aivat_vr_factor = ratio * ratio
    else:
        net.aivat_vr_factor = 1.0

    net_diag = EvalAivatFitDiag()
    if net.aivat_applied:
        if d1_diag.best_lambda >= 0.0 and d3_diag.best_lambda >= 0.0:
            net_diag.best_lambda = 0.5 * (d1_diag.best_lambda + d3_diag.best_lambda)
        elif d1_diag.best_lambda >= 0.0:
            net_diag.best_lambda = d1_diag.best_lambda
        elif d3_diag.best_lambda >= 0.0:
            net_diag.best_lambda = d3_diag.best_lambda
        if indep_directions:
            sst1, sse1 = _compute_pl_oof_ss(r1_raw, adj_1v3)
            sst3, sse3 = _compute_pl_oof_ss(r3_raw, adj_3v1)
            sst = sst1 + sst3
            net_diag.oof_r2 = (1.0 - (sse1 + sse3) / sst) if sst > 1.0e-18 else 0.0
        else:
            sst, sse = _compute_pl_oof_ss(raw_sym, adj_sym)
            net_diag.oof_r2 = (1.0 - sse / sst) if sst > 1.0e-18 else 0.0
    return (
        net,
        s1,
        s3,
        adj_sym,
        raw_sym,
        net_diag,
        d1_diag,
        d3_diag,
        adj_1v3_dir,
        adj_3v1_dir,
    )


def combine_bidirectional_quads_with_diag(
    p_1v3: np.ndarray,
    score_1v3: np.ndarray,
    cv_1v3: np.ndarray,
    p_3v1_opp: np.ndarray,
    score_3v1_opp: np.ndarray,
    cv_3v1_opp: np.ndarray,
    *,
    uma_lambda: float = 8.5,
    use_aivat: bool = True,
    indep_directions: bool = True,
) -> tuple[
    EvalMetricsBlock,
    EvalMetricsBlock,
    EvalMetricsBlock,
    np.ndarray,
    np.ndarray,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
    EvalAivatFitDiag,
]:
    """Exact 1:1 port of `combine_bidirectional_quads_with_diag` (`v72_eval_stats.cpp:511`)."""
    net, s1, s3, adj_sym, raw_sym, net_diag, d1_diag, d3_diag, _, _ = (
        _combine_bidirectional_quads_with_dir_rates(
            p_1v3,
            score_1v3,
            cv_1v3,
            p_3v1_opp,
            score_3v1_opp,
            cv_3v1_opp,
            uma_lambda=uma_lambda,
            use_aivat=use_aivat,
            indep_directions=indep_directions,
        )
    )
    return net, s1, s3, adj_sym, raw_sym, net_diag, d1_diag, d3_diag


def build_eval_json_summary(
    cfg: ExtEvalConfig,
    *,
    quads_1v3_p: np.ndarray,
    quads_1v3_score: np.ndarray,
    quads_1v3_cv: np.ndarray,
    quads_3v1_p: np.ndarray,
    quads_3v1_score: np.ndarray,
    quads_3v1_cv: np.ndarray,
    combat_1v3: EvalCombatCounts,
    combat_3v1: EvalCombatCounts,
    eval_wall_s: float,
    games_timed_out: int = 0,
    eff_batch_games: int = 0,
    tpu_chip: str = "unknown",
    nn_buckets: Sequence[int] = (),
) -> dict[str, Any]:
    """Assemble exact CUDA `eval-v72` + ClearML-compatible JSON summary dictionary."""
    opp_prec_out, opp_fp32_out = cfg.resolve_opp_prec()
    combat_all = combat_1v3 + combat_3v1
    c1_dict = combat_counts_to_dict(combat_1v3)
    c3_dict = combat_counts_to_dict(combat_3v1)
    call_dict = combat_counts_to_dict(combat_all)

    pl120_w = 120.0 * K_PL_RAW_W
    r1_arr = np.asarray(quads_1v3_p, dtype=np.float64).reshape(-1, 4)

    if cfg.bidirectional:
        net, s1, s3, adj_net, raw_net, net_diag, d1_diag, d3_diag, adj_1v3, adj_3v1 = (
            _combine_bidirectional_quads_with_dir_rates(
                quads_1v3_p,
                quads_1v3_score,
                quads_1v3_cv,
                quads_3v1_p,
                quads_3v1_score,
                quads_3v1_cv,
                uma_lambda=cfg.uma_lambda,
                use_aivat=cfg.use_aivat,
                indep_directions=cfg.indep_dir_seeds,
            )
        )
        r3_arr = np.asarray(quads_3v1_p, dtype=np.float64).reshape(-1, 4)
        quad_pl120_net = [float(x) for x in (adj_net @ pl120_w)]
        quad_raw_pl120_net = [float(x) for x in (raw_net @ pl120_w)]
        quad_pl120_1v3 = [float(x) for x in (adj_1v3 @ pl120_w)]
        quad_raw_pl120_1v3 = [float(x) for x in (r1_arr @ pl120_w)]
        quad_pl120_3v1_opp = [float(x) for x in (adj_3v1 @ pl120_w)]
        quad_raw_pl120_3v1_opp = [float(x) for x in (r3_arr @ pl120_w)]
    else:
        net, adj_1v3, net_diag = summarize_eval_quads_with_diag(
            quads_1v3_p,
            quads_1v3_score,
            quads_1v3_cv,
            uma_lambda=cfg.uma_lambda,
            use_aivat=cfg.use_aivat,
        )
        s1 = net
        s3 = EvalMetricsBlock()
        d1_diag = net_diag
        d3_diag = EvalAivatFitDiag()
        quad_pl120_net = [float(x) for x in (adj_1v3 @ pl120_w)]
        quad_raw_pl120_net = [float(x) for x in (r1_arr @ pl120_w)]
        quad_pl120_1v3 = list(quad_pl120_net)
        quad_raw_pl120_1v3 = list(quad_raw_pl120_net)
        quad_pl120_3v1_opp = []
        quad_raw_pl120_3v1_opp = []

    wall_s = max(float(eval_wall_s), 1.0e-9)
    gps = float(net.games_completed) / wall_s
    pl120 = 120.0 * net.arena_pl_raw
    pl120_se = 120.0 * net.arena_pl_raw_se
    pl120_decomp = decompose_pl120_thresholds(net.rank_rates)
    raw_pl120_decomp = decompose_pl120_thresholds(net.raw_rank_rates)

    rec: dict[str, Any] = {
        "backend": "tpu",
        "tpu_chip": str(tpu_chip),
        "cand_type": str(cfg.cand_type),
        "cand_arch": str(cfg.cand_arch),
        "cand_prec": str(cfg.cand_prec),
        "cand_temp": float(cfg.cand_temp),
        "cand_wire_version": int(cfg.cand_wire_version),
        "cand_ckpt": str(cfg.cand_ckpt),
        "opp_type": str(cfg.opp_type),
        "opp_prec": str(opp_prec_out),
        "opp_fp32": bool(opp_fp32_out),
        "opp_temp": float(cfg.opp_temp),
        "opp_wire_version": int(cfg.opp_wire_version),
        "opp_ckpt": str(cfg.opp_ckpt),
        "continuous_refill": True,
        "eff_batch_games": int(eff_batch_games or cfg.cohort_batch * 2),
        "cohort_batch": int(cfg.cohort_batch),
        "nn_buckets": [int(x) for x in nn_buckets],
        "fused_v72_mirror": False,
        "utility_mode": str(cfg.utility_mode),
        "seed": int(cfg.seed),
        "search_rung": 0,
        "search_worlds": 0,
        "search_depth": 0,
        "search_tau": 0.0,
        "bidirectional": bool(cfg.bidirectional),
        "indep_dir_seeds": bool(cfg.indep_dir_seeds),
        "use_aivat": bool(cfg.use_aivat),
        "agari_certified": bool(cfg.enable_agari_certified),
        "games": int(cfg.games),
        "games_completed": int(net.games_completed),
        "games_timed_out": int(games_timed_out),
        "quads_completed": int(net.quads_completed),
        "wall_sec": float(eval_wall_s),
        "eval_wall_s": float(eval_wall_s),
        "games_per_sec": float(gps),
        "mean_rank": float(net.mean_rank),
        "mean_rank_se": float(net.mean_rank_se),
        "mean_pt": float(net.mean_pt),
        "mean_pt_se": float(net.mean_pt_se),
        "pt_7d": float(net.pt_7d),
        "pt_7d_se": float(net.pt_7d_se),
        "pt_9d": float(net.pt_9d),
        "pt_9d_rel": float(net.pt_9d_rel),
        "pt_9d_se": float(net.pt_9d_se),
        "stable_dan_houou": float(net.stable_dan_houou),
        "stable_dan_houou_se": float(net.stable_dan_houou_se),
        "stable_dan_tokujou": float(net.stable_dan_tokujou),
        "stable_dan_tokujou_se": float(net.stable_dan_tokujou_se),
        "arena_pl_norm": float(net.arena_pl_norm),
        "arena_pl_norm_se": float(net.arena_pl_norm_se),
        "arena_pl_raw": float(net.arena_pl_raw),
        "arena_pl_raw_se": float(net.arena_pl_raw_se),
        "arena_pl120": float(pl120),
        "arena_pl120_se": float(pl120_se),
        "aivat_arena_pl120": float(pl120),
        "aivat_arena_pl120_se": float(pl120_se),
        "arena_pl_raw_ci95_lo": float(net.arena_pl_raw_ci95_lo),
        "arena_pl_raw_ci95_hi": float(net.arena_pl_raw_ci95_hi),
        "arena_pl120_cs95_lo": float(net.arena_pl120_cs95_lo),
        "arena_pl120_cs95_hi": float(net.arena_pl120_cs95_hi),
        "arena_pl_raw_p05": float(net.arena_pl_raw_p05),
        "arena_pl_raw_p95": float(net.arena_pl_raw_p95),
        "pt_7d_ci95_lo": float(net.pt_7d_ci95_lo),
        "pt_7d_ci95_hi": float(net.pt_7d_ci95_hi),
        "pt_7d_p05": float(net.pt_7d_p05),
        "pt_7d_p95": float(net.pt_7d_p95),
        "pt_9d_rel_ci95_lo": float(net.pt_9d_rel_ci95_lo),
        "pt_9d_rel_ci95_hi": float(net.pt_9d_rel_ci95_hi),
        "mean_rank_ci95_lo": float(net.mean_rank_ci95_lo),
        "mean_rank_ci95_hi": float(net.mean_rank_ci95_hi),
        "mean_rank_p05": float(net.mean_rank_p05),
        "mean_rank_p95": float(net.mean_rank_p95),
        "mean_score": float(net.mean_score),
        "rank_rates": [float(x) for x in net.rank_rates],
        "pl120_first": float(pl120_decomp["pl120_first"]),
        "pl120_top2": float(pl120_decomp["pl120_top2"]),
        "pl120_avoid4": float(pl120_decomp["pl120_avoid4"]),
        "pl120_decomp": pl120_decomp,
        "aivat_applied": bool(net.aivat_applied),
        "aivat_k_folds": int(net.aivat_k_folds),
        "aivat_active_channels": int(net.aivat_active_channels),
        "aivat_worst_channel": int(net.aivat_worst_channel),
        "aivat_max_abs_z": float(net.aivat_max_abs_z),
        "aivat_hotelling_t2": float(net.aivat_hotelling_t2),
        "aivat_hotelling_p": float(net.aivat_hotelling_p),
        "aivat_hausman_z": float(net.aivat_hausman_z),
        "aivat_channel_z": [float(x) for x in net.aivat_channel_z],
        "aivat_vr_factor": float(net.aivat_vr_factor),
        "aivat_oof_r2": float(net_diag.oof_r2),
        "aivat_best_lambda": float(net_diag.best_lambda),
        "combat_kyokus": int(combat_1v3.kyokus),
        "combat_wins": int(combat_1v3.wins),
        "combat_tsumos": int(combat_1v3.tsumos),
        "combat_dealins": int(combat_1v3.dealins),
        "combat_riichis": int(combat_1v3.riichis),
        "combat_calls": int(combat_1v3.calls),
        "combat_dama_wins": int(combat_1v3.dama_wins),
        "combat_oorasu_4th_wins": int(combat_1v3.oorasu_4th_wins),
        "combat_cert_bottom_wins": int(combat_1v3.cert_bottom_wins),
        "combat_s1_2nd_count": int(combat_1v3.s1_2nd_count),
        "combat_s1_2nd_to_4th_count": int(combat_1v3.s1_2nd_to_4th_count),
        "combat_s4_4th_count": int(combat_1v3.s4_4th_count),
        "combat_s4_4th_escape_count": int(combat_1v3.s4_4th_escape_count),
        "win_rate": float(c1_dict["win_rate"]),
        "tsumo_rate": float(c1_dict["tsumo_rate"]),
        "dealin_rate": float(c1_dict["dealin_rate"]),
        "riichi_rate": float(c1_dict["riichi_rate"]),
        "call_rate": float(c1_dict["call_rate"]),
        "dama_rate": float(c1_dict["dama_rate"]),
        "avg_win_pts": float(c1_dict["avg_win_pts"]),
        "avg_dealin_pts": float(c1_dict["avg_dealin_pts"]),
        "cert_bottom_win_share": float(c1_dict["cert_bottom_win_share"]),
        "s1_2nd_to_4th_rate": float(c1_dict["s1_2nd_to_4th_rate"]),
        "s4_4th_escape_rate": float(c1_dict["s4_4th_escape_rate"]),
        "search_calls": 0,
        "search_overrides": 0,
        "search_override_rate": 0.0,
        "search_voi_skips": 0,
        "search_voi_skip_rate": 0.0,
        "search_oorasu_calls": 0,
        "search_oorasu_rate": 0.0,
        "search_stratified_calls": 0,
        "search_stratified_rate": 0.0,
        "search_cont_policy_fracs": [0.0, 0.0, 0.0],
        "search_ms_mean": 0.0,
        "search_ms_p95": 0.0,
        "search_ms_max": 0.0,
        "search_confirm_eb_mean": 0.0,
        "search_sparta_z_mean": 0.0,
        "raw_mean_rank": float(net.raw_mean_rank),
        "raw_mean_rank_se": float(net.raw_mean_rank_se),
        "raw_pt_7d": float(net.raw_pt_7d),
        "raw_pt_7d_se": float(net.raw_pt_7d_se),
        "raw_arena_pl_raw": float(net.raw_arena_pl_raw),
        "raw_arena_pl_raw_se": float(net.raw_arena_pl_raw_se),
        "raw_rank_rates": [float(x) for x in net.raw_rank_rates],
        "raw_pl120_decomp": raw_pl120_decomp,
        "dir_1v3": s1.to_json_dict(d1_diag),
        "dir_3v1_opp": s3.to_json_dict(d3_diag),
        "combat": c1_dict,
    }
    if cfg.bidirectional:
        rec["combat_3v1"] = c3_dict
        rec["combat_all"] = call_dict
    if quad_pl120_net:
        rec["quad_pl120_net"] = quad_pl120_net
    if quad_raw_pl120_net:
        rec["quad_raw_pl120_net"] = quad_raw_pl120_net
    if quad_pl120_1v3:
        rec["quad_pl120_1v3"] = quad_pl120_1v3
    if quad_raw_pl120_1v3:
        rec["quad_raw_pl120_1v3"] = quad_raw_pl120_1v3
    if quad_pl120_3v1_opp:
        rec["quad_pl120_3v1_opp"] = quad_pl120_3v1_opp
    if quad_raw_pl120_3v1_opp:
        rec["quad_raw_pl120_3v1_opp"] = quad_raw_pl120_3v1_opp
    if cfg.profile_xprof_dir:
        rec["profile_xprof_dir"] = str(cfg.profile_xprof_dir)
    return rec


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with fsync + rename so live tailers never see partial files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        text = json.dumps(payload, indent=2) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise
