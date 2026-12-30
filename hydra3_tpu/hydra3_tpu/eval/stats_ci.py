from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..config import V72ModelConfig
from .combat_stats import _run_h2h_steps
from .h2h_runtime import _build_step_runtime
from .infer_jit import _get_dual_greedy_step_flat_u32_fn, _get_dual_greedy_step_part_packed_fn

_PL120_U = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
_PT7D_U = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
_PT9D_U = np.array([90.0, 45.0, 0.0, -165.0], dtype=np.float64)
_PT9D_REL_U = _PT9D_U - float(np.mean(_PT9D_U))  # {+97.5, +52.5, +7.5, -157.5}, exact zero-sum!


def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value (exact Cornish-Fisher approximation for df>=8)."""
    if df <= 1:
        return 12.706
    if df == 2:
        return 4.303
    if df < 8:
        tbl = {3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
        return tbl[df]
    z = 1.959963984540054
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    return z + g1 / df + g2 / (df * df)


def _resolve_eval_jit_dirs(
    actor_cfg: Any,
    eff_opp_cfg: Any,
    dims: tuple[int, int, int, int, int, int],
    rkops: dict[str, Any],
    opp_rkops: dict[str, Any],
    host_flags: tuple[bool, bool, bool],
    slices: tuple[dict[str, Any] | None, dict[str, Any] | None],
    platform: str,
    agari_certified: bool,
) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any, Any]]:
    B, B_maj, B_min, B_tail, B_tail_maj, B_tail_min = dims
    has_flat_eval, has_host_part, use_tail_compact = host_flags
    full_slices_eval, tail_slices_eval = slices
    # Direction 0 (1v3): major==Opp, minor==Hero; Direction 1 (3v1): major==Hero, minor==Opp.
    _dir_cert_flags: tuple[tuple[bool, bool], tuple[bool, bool]] = (
        (False, bool(agari_certified)),
        (bool(agari_certified), False),
    )
    _dir_cfgs: tuple[
        tuple[V72ModelConfig, V72ModelConfig], tuple[V72ModelConfig, V72ModelConfig]
    ] = (
        (eff_opp_cfg, actor_cfg),
        (actor_cfg, eff_opp_cfg),
    )
    _dir_ops: tuple[
        tuple[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
    ] = (
        (opp_rkops, rkops),
        (rkops, opp_rkops),
    )
    _dual_greedy_full_flat_dir = tuple(
        (
            _get_dual_greedy_step_flat_u32_fn(
                mj_cfg,
                B_maj,
                B_min,
                full_slices_eval,
                mj_ops,
                platform,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (has_flat_eval and full_slices_eval is not None)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    _dual_greedy_tail_flat_dir = tuple(
        (
            _get_dual_greedy_step_flat_u32_fn(
                mj_cfg,
                B_tail_maj,
                B_tail_min,
                tail_slices_eval,
                mj_ops,
                platform,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (has_flat_eval and use_tail_compact and tail_slices_eval is not None)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    _dual_greedy_part_packed_dir = tuple(
        (
            _get_dual_greedy_step_part_packed_fn(
                mj_cfg,
                B,
                B_maj,
                B_min,
                mj_ops,
                platform,
                concat_pair=False,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (has_host_part and not has_flat_eval)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    _dual_greedy_tail_packed_dir = tuple(
        (
            _get_dual_greedy_step_part_packed_fn(
                mj_cfg,
                B_tail,
                B_tail_maj,
                B_tail_min,
                mj_ops,
                platform,
                concat_pair=True,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (use_tail_compact and not has_flat_eval)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    return (
        (_dir_cert_flags, _dir_cfgs, _dir_ops),
        (
            _dual_greedy_full_flat_dir,
            _dual_greedy_tail_flat_dir,
            _dual_greedy_part_packed_dir,
            _dual_greedy_tail_packed_dir,
        ),
    )


def _build_h2h_eval_result(
    eval_seed: int,
    indep_dir_seeds: bool,
    agari_certified: bool,
    completed_ranks: dict[tuple[int, int], np.ndarray],
    waves: tuple[int, int, int],
    hero_combat: tuple[list[int], ...],
    counter_steps: tuple[int, int, int],
    wall_s: float,
) -> dict[str, Any]:
    n_waves, quads_per_wave, actual_quads = waves
    full_part_steps, tail_compact_steps, tail_overflow_steps = counter_steps
    hero_calls_dir, hero_call_opps_dir = hero_combat[0:2]
    hero_riichis_dir, hero_riichi_opps_dir = hero_combat[2:4]
    hero_wins_dir, hero_win_opps_dir = hero_combat[4:6]
    hero_fuuro_kyokus_dir, hero_seat_kyokus_dir = hero_combat[6:8]
    quad_pl120_1v3: list[float] = []
    quad_pl120_3v1: list[float] = []
    quad_pt7d_1v3: list[float] = []
    quad_pt7d_3v1: list[float] = []
    quad_pt9d_1v3: list[float] = []
    quad_pt9d_3v1: list[float] = []
    quad_mr_1v3: list[float] = []
    quad_mr_3v1: list[float] = []
    quad_rates_1v3: list[np.ndarray] = []
    quad_rates_3v1_opp: list[np.ndarray] = []
    quad_complete_mask: dict[int, list[bool]] = {0: [], 1: []}
    completed_games = 0
    timed_out_games = 0

    for direction in (0, 1):  # 0 = 1v3 (1 hero vs 3 opp), 1 = 3v1 (3 hero vs 1 opp)
        for w in range(n_waves):
            final_ranks = completed_ranks[(direction, w)]
            # Aggregate per duplicate-deal quad (4 games per quad), guarding strictly against
            # timed-out games (rank == -1 or out of 0..3; NEVER index _PL120_U[-1]!).
            # Direction 0 (1v3): unique seat k is Hero -> Hero's 1-seat payout & 4-rank vector.
            # Direction 1 (3v1): unique seat k is Opponent -> Opponent's 1-seat payout & 4-rank vector
            # (matching CUDA v72_eval_stats.cpp:937-965 1:1!).
            for q in range(quads_per_wave):
                q_ok = True
                pl_q = pt7_q = pt9_q = mr_q = 0.0
                r_cnt = np.zeros(4, dtype=np.float64)
                for k in range(4):
                    g = 4 * q + k
                    rk = int(final_ranks[g, k])  # rank of unique seat k
                    if rk < 0 or rk > 3:
                        q_ok = False
                        timed_out_games += 1
                    else:
                        completed_games += 1
                        pl_q += _PL120_U[rk]
                        pt7_q += _PT7D_U[rk]
                        pt9_q += _PT9D_REL_U[rk]
                        mr_q += rk + 1.0
                        r_cnt[rk] += 1.0
                quad_complete_mask[direction].append(q_ok)
                if not q_ok:
                    continue
                if direction == 0:
                    quad_pl120_1v3.append(pl_q / 4.0)
                    quad_pt7d_1v3.append(pt7_q / 4.0)
                    quad_pt9d_1v3.append(pt9_q / 4.0)
                    quad_mr_1v3.append(mr_q / 4.0)
                    quad_rates_1v3.append(r_cnt / 4.0)
                else:
                    quad_pl120_3v1.append(pl_q / 4.0)
                    quad_pt7d_3v1.append(pt7_q / 4.0)
                    quad_pt9d_3v1.append(pt9_q / 4.0)
                    quad_mr_3v1.append(mr_q / 4.0)
                    quad_rates_3v1_opp.append(r_cnt / 4.0)

    # In legacy coupled-seed mode (indep_dir_seeds=False), keep only paired quads valid in BOTH dirs
    if not indep_dir_seeds:
        pair_ok = [a and b for a, b in zip(quad_complete_mask[0], quad_complete_mask[1])]
        idx0 = [i for i, ok in enumerate(quad_complete_mask[0]) if ok]
        idx1 = [i for i, ok in enumerate(quad_complete_mask[1]) if ok]
        keep0 = [pos for pos, q_i in enumerate(idx0) if pair_ok[q_i]]
        keep1 = [pos for pos, q_i in enumerate(idx1) if pair_ok[q_i]]
        quad_pl120_1v3 = [quad_pl120_1v3[i] for i in keep0]
        quad_pt7d_1v3 = [quad_pt7d_1v3[i] for i in keep0]
        quad_pt9d_1v3 = [quad_pt9d_1v3[i] for i in keep0]
        quad_mr_1v3 = [quad_mr_1v3[i] for i in keep0]
        quad_rates_1v3 = [quad_rates_1v3[i] for i in keep0]
        quad_pl120_3v1 = [quad_pl120_3v1[i] for i in keep1]
        quad_pt7d_3v1 = [quad_pt7d_3v1[i] for i in keep1]
        quad_pt9d_3v1 = [quad_pt9d_3v1[i] for i in keep1]
        quad_mr_3v1 = [quad_mr_3v1[i] for i in keep1]
        quad_rates_3v1_opp = [quad_rates_3v1_opp[i] for i in keep1]

    q_pl_1 = np.asarray(quad_pl120_1v3, dtype=np.float64)
    q_pl_3_opp = np.asarray(quad_pl120_3v1, dtype=np.float64)
    q_pt7_1 = np.asarray(quad_pt7d_1v3, dtype=np.float64)
    q_pt7_3_opp = np.asarray(quad_pt7d_3v1, dtype=np.float64)
    q_pt9_1 = np.asarray(quad_pt9d_1v3, dtype=np.float64)
    q_pt9_3_opp = np.asarray(quad_pt9d_3v1, dtype=np.float64)
    q_mr_1 = np.asarray(quad_mr_1v3, dtype=np.float64)
    q_mr_3_opp = np.asarray(quad_mr_3v1, dtype=np.float64)

    nq1 = int(q_pl_1.size)
    nq3 = int(q_pl_3_opp.size)
    nq = min(nq1, nq3)

    # Exact per-direction & symmetric bidirectional rank_rates (v72_eval_stats.cpp:937-962; ZERO 2x dilution!)
    p1_mean = (
        np.mean(np.stack(quad_rates_1v3, axis=0), axis=0)
        if quad_rates_1v3
        else np.full(4, 0.25, dtype=np.float64)
    )
    p3_mean = (
        np.mean(np.stack(quad_rates_3v1_opp, axis=0), axis=0)
        if quad_rates_3v1_opp
        else np.full(4, 0.25, dtype=np.float64)
    )
    rank_rates_net = 0.25 + 0.5 * (p1_mean - p3_mean)

    def _stats_1d(arr: np.ndarray) -> tuple[float, float, float, float, float, float]:
        if arr.size == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
        tc = _t_crit_95(int(arr.size) - 1)
        p05 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        return m, se, m - tc * se, m + tc * se, p05, p95

    def _stats_bidir(
        a1: np.ndarray, a3: np.ndarray, *, is_mr: bool = False
    ) -> tuple[float, float, float, float, float, float, np.ndarray]:
        n_pair = min(a1.size, a3.size)
        q_net = (
            0.5 * (a1[:n_pair] + (5.0 - a3[:n_pair]))
            if is_mr
            else 0.5 * (a1[:n_pair] - a3[:n_pair])
        )
        if a1.size == 0 or a3.size == 0:
            base = 2.5 if is_mr else 0.0
            return base, 0.0, base, base, base, base, q_net
        if indep_dir_seeds:
            m1 = float(np.mean(a1))
            m3 = float(np.mean(a3))
            m = 0.5 * (m1 + (5.0 - m3)) if is_mr else 0.5 * (m1 - m3)
            v1 = float(np.var(a1, ddof=1) / a1.size) if a1.size > 1 else 0.0
            v3 = float(np.var(a3, ddof=1) / a3.size) if a3.size > 1 else 0.0
            se = 0.5 * math.sqrt(max(0.0, v1 + v3))
            df1 = max(1, int(a1.size) - 1)
            df3 = max(1, int(a3.size) - 1)
            denom = (v1 * v1) / float(df1) + (v3 * v3) / float(df3)
            w_df = round(((v1 + v3) ** 2) / denom) if denom > 1.0e-18 else max(1, n_pair - 1)
            tc = _t_crit_95(max(1, w_df))
            p05 = float(np.percentile(q_net, 5)) if q_net.size > 0 else m
            p95 = float(np.percentile(q_net, 95)) if q_net.size > 0 else m
            return m, se, m - tc * se, m + tc * se, p05, p95, q_net
        m, se, lo, hi, p05, p95 = _stats_1d(q_net)
        return m, se, lo, hi, p05, p95, q_net

    pl_m, pl_se, pl_lo, pl_hi, pl_p05, pl_p95, q_pl_net = _stats_bidir(q_pl_1, q_pl_3_opp)
    pt7_m, pt7_se, pt7_lo, pt7_hi, pt7_p05, pt7_p95, _ = _stats_bidir(q_pt7_1, q_pt7_3_opp)
    pt9_m, pt9_se, pt9_lo, pt9_hi, _, _, _ = _stats_bidir(q_pt9_1, q_pt9_3_opp)
    mr_m, mr_se, mr_lo, mr_hi, mr_p05, mr_p95, _ = _stats_bidir(q_mr_1, q_mr_3_opp, is_mr=True)
    pl1_m, pl1_se, _, _, _, _ = _stats_1d(q_pl_1)
    pl3_m, pl3_se, _, _, _, _ = _stats_1d(q_pl_3_opp)

    total_games = actual_quads * 4 * 2

    hero_kyokus_1v3 = int(hero_seat_kyokus_dir[0])
    hero_kyokus_3v1 = int(hero_seat_kyokus_dir[1])
    hero_seat_kyokus = hero_kyokus_1v3 + hero_kyokus_3v1
    hero_fuuro_all = int(hero_fuuro_kyokus_dir[0] + hero_fuuro_kyokus_dir[1])
    hero_calls_all = int(hero_calls_dir[0] + hero_calls_dir[1])
    hero_call_opps_all = int(hero_call_opps_dir[0] + hero_call_opps_dir[1])
    hero_riichis_all = int(hero_riichis_dir[0] + hero_riichis_dir[1])
    hero_riichi_opps_all = int(hero_riichi_opps_dir[0] + hero_riichi_opps_dir[1])
    hero_wins_all = int(hero_wins_dir[0] + hero_wins_dir[1])
    hero_win_opps_all = int(hero_win_opps_dir[0] + hero_win_opps_dir[1])

    call_rate_1v3 = float(hero_fuuro_kyokus_dir[0]) / float(max(hero_kyokus_1v3, 1))
    call_rate_3v1 = float(hero_fuuro_kyokus_dir[1]) / float(max(hero_kyokus_3v1, 1))
    call_rate_all = float(hero_fuuro_all) / float(max(hero_seat_kyokus, 1))
    riichi_rate_1v3 = float(hero_riichis_dir[0]) / float(max(hero_kyokus_1v3, 1))
    riichi_rate_3v1 = float(hero_riichis_dir[1]) / float(max(hero_kyokus_3v1, 1))
    riichi_rate_all = float(hero_riichis_all) / float(max(hero_seat_kyokus, 1))
    call_opp_rate_1v3 = float(hero_calls_dir[0]) / float(max(hero_call_opps_dir[0], 1))
    call_opp_rate_3v1 = float(hero_calls_dir[1]) / float(max(hero_call_opps_dir[1], 1))
    riichi_opp_rate_1v3 = float(hero_riichis_dir[0]) / float(max(hero_riichi_opps_dir[0], 1))
    riichi_opp_rate_3v1 = float(hero_riichis_dir[1]) / float(max(hero_riichi_opps_dir[1], 1))

    return {
        "eval_seed": int(eval_seed),
        "indep_dir_seeds": bool(indep_dir_seeds),
        "opp_type": "s1_h2h",
        "bidirectional": True,
        "aivat_applied": False,
        "agari_certified": bool(agari_certified),
        "games": int(total_games),
        "games_completed": int(completed_games),
        "games_timed_out": int(timed_out_games),
        "quads_per_dir": int(nq),
        "games_per_sec": float(completed_games) / max(wall_s, 1.0e-6),
        "wall_s": float(wall_s),
        "arena_pl120": pl_m,
        "arena_pl120_se": pl_se,
        "arena_pl120_ci95_lo": pl_lo,
        "arena_pl120_ci95_hi": pl_hi,
        "arena_pl120_1v3": pl1_m,
        "arena_pl120_3v1": -pl3_m,
        "arena_pl_raw": pl_m / 120.0,
        "arena_pl_raw_se": pl_se / 120.0,
        "arena_pl_raw_ci95_lo": pl_lo / 120.0,
        "arena_pl_raw_ci95_hi": pl_hi / 120.0,
        "arena_pl_raw_p05": pl_p05 / 120.0,
        "arena_pl_raw_p95": pl_p95 / 120.0,
        "dir_1v3": {
            "games": int(nq1 * 4),
            "quads": int(nq1),
            "arena_pl_raw": pl1_m / 120.0,
            "arena_pl_raw_se": pl1_se / 120.0,
            "rank_rates": [float(p1_mean[r]) for r in range(4)],
            "hero_kyokus": hero_kyokus_1v3,
            "call_rate": call_rate_1v3,
            "riichi_rate": riichi_rate_1v3,
            "call_opp_rate": call_opp_rate_1v3,
            "riichi_opp_rate": riichi_opp_rate_1v3,
        },
        "dir_3v1_opp": {
            "games": int(nq3 * 4),
            "quads": int(nq3),
            "arena_pl_raw": pl3_m / 120.0,
            "arena_pl_raw_se": pl3_se / 120.0,
            "rank_rates": [float(p3_mean[r]) for r in range(4)],
            "hero_kyokus": hero_kyokus_3v1,
            "hero_call_rate": call_rate_3v1,
            "hero_riichi_rate": riichi_rate_3v1,
            "hero_call_opp_rate": call_opp_rate_3v1,
            "hero_riichi_opp_rate": riichi_opp_rate_3v1,
        },
        "pt_7d": pt7_m,
        "pt_7d_se": pt7_se,
        "pt_7d_ci95_lo": pt7_lo,
        "pt_7d_ci95_hi": pt7_hi,
        "pt_7d_p05": pt7_p05,
        "pt_7d_p95": pt7_p95,
        "pt7d": pt7_m,
        "pt7d_se": pt7_se,
        "pt_9d_rel": pt9_m,
        "pt_9d_rel_se": pt9_se,
        "pt_9d_rel_ci95_lo": pt9_lo,
        "pt_9d_rel_ci95_hi": pt9_hi,
        "pt9d_rel": pt9_m,
        "mean_rank": mr_m,
        "mean_rank_se": mr_se,
        "mean_rank_ci95_lo": mr_lo,
        "mean_rank_ci95_hi": mr_hi,
        "mean_rank_p05": mr_p05,
        "mean_rank_p95": mr_p95,
        "rank_rates": [float(rank_rates_net[r]) for r in range(4)],
        "call_rate": call_rate_1v3 if hero_kyokus_1v3 > 0 else call_rate_all,
        "riichi_rate": riichi_rate_1v3 if hero_kyokus_1v3 > 0 else riichi_rate_all,
        "call_rate_1v3": call_rate_1v3,
        "call_rate_3v1": call_rate_3v1,
        "call_rate_all": call_rate_all,
        "riichi_rate_1v3": riichi_rate_1v3,
        "riichi_rate_3v1": riichi_rate_3v1,
        "riichi_rate_all": riichi_rate_all,
        "call_opp_rate": float(hero_calls_all) / float(max(hero_call_opps_all, 1)),
        "riichi_opp_rate": float(hero_riichis_all) / float(max(hero_riichi_opps_all, 1)),
        "win_take_ratio": float(hero_wins_all) / float(max(hero_win_opps_all, 1)),
        "hero_kyokus": int(hero_seat_kyokus),
        "hero_kyokus_1v3": hero_kyokus_1v3,
        "hero_kyokus_3v1": hero_kyokus_3v1,
        "full_partition_steps": int(full_part_steps),
        "tail_compact_steps": int(tail_compact_steps),
        "tail_overflow_steps": int(tail_overflow_steps),
        "quad_pl120_net": [round(float(x), 4) for x in q_pl_net],
    }


def _execute_h2h_eval(
    pool: Any,
    context: tuple[Any, Any, Any, Any, bool],
    dims: tuple[int, int, int, int, int, int],
    host_flags: tuple[bool, bool, bool],
    cfg: tuple[int, int, bool, int],
    models: tuple[Any, Any, Any, Any],
    runtime_args: tuple[bool, int, int | None, int],
    resolve_args: tuple[Any, ...],
    result_cfg: tuple[bool, int],
    t0: float,
) -> dict[str, Any]:
    actor_cfg, eff_opp_cfg, dev, sh, is_cpu = context
    quads_per_wave, eval_seed, indep_dir_seeds, max_steps = cfg
    agari_certified, actual_quads = result_cfg
    n_waves = runtime_args[3]
    rkops, opp_rkops, full_slices_eval, tail_slices_eval = resolve_args
    dir_meta, dg_dirs = _resolve_eval_jit_dirs(
        actor_cfg,
        eff_opp_cfg,
        dims,
        rkops,
        opp_rkops,
        host_flags,
        (full_slices_eval, tail_slices_eval),
        dev.platform,
        agari_certified,
    )
    runtime = _build_step_runtime(pool, actor_cfg, dims, host_flags, runtime_args)
    (
        completed_ranks,
        hero_combat,
        full_part_steps,
        tail_compact_steps,
        tail_overflow_steps,
    ) = _run_h2h_steps(
        pool,
        actor_cfg,
        eff_opp_cfg,
        dev,
        sh,
        is_cpu,
        dims,
        host_flags,
        (quads_per_wave, eval_seed, indep_dir_seeds, max_steps),
        models,
        dg_dirs,
        dir_meta,
        runtime,
    )
    return _build_h2h_eval_result(
        eval_seed,
        indep_dir_seeds,
        agari_certified,
        completed_ranks,
        (n_waves, quads_per_wave, actual_quads),
        hero_combat,
        (full_part_steps, tail_compact_steps, tail_overflow_steps),
        time.perf_counter() - t0,
    )
