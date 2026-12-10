#!/usr/bin/env python3
"""Hydra3 v7.1 non-lying automated RED/YELLOW audit engine and Gate A/B/C evaluator.

Pure Python standard library (zero third-party dependencies). Importable by
`hydra3_clearml.py` for inline ClearML health reporting and executable as a
standalone CLI for offline or live forensic audits and Go/No-Go gate checks.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Standard normal critical values used for eval-seed overfit gap tests.
Z_95_TWO_SIDED = 1.959963984540054
DEFAULT_SIGMA_BLK_ANCHOR = 0.6155

# Precision modes considered exact / high-precision for rollout-vs-trainer mismatch.
EXACT_PRECISION_MODES = frozenset({"fp32", "tf32", "float32"})
LOW_PRECISION_MODES = frozenset(
    {"bf16", "bf16_sr", "fp8", "mxfp8", "mxfp8-rollout", "mxfp8_rollout"}
)


_NUM_ERRS = (TypeError, ValueError)


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except _NUM_ERRS:
        return None
    return fval if math.isfinite(fval) else None


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except _NUM_ERRS:
        return None


def _is_nonfinite_raw(val: Any) -> bool:
    if isinstance(val, float):
        return not math.isfinite(val)
    if isinstance(val, str):
        return val.strip().lower() in (
            "nan",
            "+nan",
            "-nan",
            "inf",
            "+inf",
            "-inf",
            "infinity",
            "+infinity",
            "-infinity",
        )
    return False


def _count_tail_rises(vals: list[float], eps: float = 0.0) -> int:
    """Count consecutive trailing strict increases (vals[i] > vals[i-1] + eps)."""
    if len(vals) < 2:
        return 0
    rises = 0
    for i in range(len(vals) - 1, 0, -1):
        if vals[i] > vals[i - 1] + eps:
            rises += 1
        else:
            break
    return rises


def _count_tail_drops(vals: list[float], eps: float = 0.0) -> int:
    """Count consecutive trailing strict decreases (vals[i] < vals[i-1] - eps)."""
    if len(vals) < 2:
        return 0
    drops = 0
    for i in range(len(vals) - 1, 0, -1):
        if vals[i] < vals[i - 1] - eps:
            drops += 1
        else:
            break
    return drops


def gval(rec: dict[str, Any] | None, *keys: str) -> Any:
    """Look up the first non-None value across top-level and standard nested dicts."""
    if not isinstance(rec, dict):
        return None
    containers = (
        rec,
        rec.get("diag"),
        rec.get("telemetry"),
        rec.get("combat"),
        rec.get("fp8"),
        rec.get("g1"),
        rec.get("belief"),
        rec.get("probe"),
    )
    for k in keys:
        for d in containers:
            if isinstance(d, dict) and d.get(k) is not None:
                return d[k]
    return None


def agg(recs: list[dict[str, Any]], *keys: str, mode: str = "mean") -> float | None:
    """Aggregate a numeric metric across records with mean/min/max/sum."""
    vals: list[float] = []
    for r in recs:
        v = _as_float(gval(r, *keys))
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    if mode == "max":
        return max(vals)
    if mode == "min":
        return min(vals)
    if mode == "sum":
        return sum(vals)
    return sum(vals) / len(vals)


def fmt(val: Any, spec: str = ".4f", scale: float = 1.0, suffix: str = "") -> str:
    fval = _as_float(val)
    if fval is None:
        return "n/a"
    return f"{fval * scale:{spec}}{suffix}"


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (proc.stdout or proc.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"err:{exc}"


def _classify_eval_event(rec: dict[str, Any]) -> str:
    """Route eval events into anchor / audit / prev_best / holdout buckets."""
    ev = str(rec.get("event") or "").lower()
    tier = str(rec.get("tier") or rec.get("eval_tier") or rec.get("eval_kind") or "").lower()
    opp = str(rec.get("opponent") or rec.get("opponent_role") or "").lower()
    if ev == "ppo_eval_audit" or "audit" in tier or "audit" in opp:
        return "audit"
    if (
        ev == "ppo_eval_prev_best"
        or "prev_best" in tier
        or "prev_best" in opp
        or opp == "previous_best"
    ):
        return "prev_best"
    if ev == "ppo_eval_holdout" or "holdout" in tier or "tier_b" in tier or "tierb" in tier:
        return "holdout"
    return "anchor"


def _gen_of(rec: dict[str, Any] | None) -> int | None:
    if not isinstance(rec, dict):
        return None
    for k in ("generation", "done_generations"):
        iv = _as_int(rec.get(k))
        if iv is not None:
            return iv
    return None


def _step_of(rec: dict[str, Any], default: int = -1) -> int:
    for k in ("generation", "done_generations", "opt_step", "step", "chunk", "updates"):
        iv = _as_int(rec.get(k))
        if iv is not None:
            return iv
    return default


def parse_log(path: str | Path, max_gen: int | None = None) -> dict[str, Any]:
    """Parse a Hydra3 BC or PPO JSONL log into structured, rewind-safe streams."""
    p = Path(path)
    target = 0
    start: dict[str, Any] | None = None
    bc_start: dict[str, Any] | None = None
    phases: list[dict[str, Any]] = []
    bc_phases: list[dict[str, Any]] = []

    gens: dict[int, dict[str, Any]] = {}
    evals_anchor: dict[int, dict[str, Any]] = {}
    evals_audit: dict[int, dict[str, Any]] = {}
    evals_prev_best: dict[int, dict[str, Any]] = {}
    evals_holdout: dict[int, dict[str, Any]] = {}
    mortal_evals_map: dict[int, dict[str, Any]] = {}
    vals: dict[int, dict[str, Any]] = {}
    wdiags: dict[int, dict[str, Any]] = {}
    fp8_map: dict[int, dict[str, Any]] = {}
    probe_map: dict[int, dict[str, Any]] = {}
    g1_map: dict[int, dict[str, Any]] = {}
    attnres_map: dict[int, dict[str, Any]] = {}
    pfsp_map: dict[int, dict[str, Any]] = {}
    lg_ev: list[dict[str, Any]] = []

    bc_chunks: list[dict[str, Any]] = []
    bc_vals: list[dict[str, Any]] = []
    bc_done: dict[str, Any] | None = None
    gauntlets: list[dict[str, Any]] = []
    eval_v71s: list[dict[str, Any]] = []
    perfs: list[dict[str, Any]] = []

    with contextlib.suppress(OSError), p.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            ev = rec.get("event")

            if ev == "ppo_start":
                sg = _as_int(rec.get("start_gen")) or 0
                if max_gen is not None and sg > max_gen:
                    continue
                start = rec
                phases.append(rec)
                target = sg + (_as_int(rec.get("generations")) or 0)
                gens = {k: v for k, v in gens.items() if k <= sg}
                for m in (
                    evals_anchor,
                    evals_audit,
                    evals_prev_best,
                    evals_holdout,
                    mortal_evals_map,
                    vals,
                    wdiags,
                    fp8_map,
                    probe_map,
                    g1_map,
                    attnres_map,
                    pfsp_map,
                ):
                    for k in [key for key in m if key > sg]:
                        del m[k]
                continue

            if ev == "bc_start":
                bc_start = rec
                bc_phases.append(rec)
                continue

            if ev == "bc_chunk":
                bc_chunks.append(rec)
                continue

            if ev in ("bc_val", "bc_eval"):
                bc_vals.append(rec)
                continue

            if ev == "bc_done" or (
                ev is None
                and "checkpoint" in rec
                and "ce_loss" in rec
                and "decisions" in rec
                and "generation" not in rec
            ):
                bc_done = rec
                continue

            if ev == "gauntlet_result":
                gauntlets.append(rec)
                continue

            if ev == "perf_result":
                perfs.append(rec)
                continue

            g = _gen_of(rec)
            if max_gen is not None and g is not None and g > max_gen:
                continue

            if ev == "eval_v71":
                eval_v71s.append(rec)
                if g is not None and g >= 0:
                    bucket = _classify_eval_event(rec)
                    if bucket == "audit":
                        evals_audit[g] = rec
                    elif bucket == "prev_best":
                        evals_prev_best[g] = rec
                    elif bucket == "holdout":
                        evals_holdout[g] = rec
                    else:
                        evals_anchor[g] = rec
                else:
                    gauntlets.append(rec)
                continue

            if ev in (
                "ppo_eval_anchor",
                "ppo_anchor_eval",
                "ppo_eval_audit",
                "ppo_eval_prev_best",
                "ppo_eval_holdout",
                "ppo_eval",
            ):
                if g is not None and g >= 0:
                    bucket = _classify_eval_event(rec)
                    if bucket == "audit":
                        evals_audit[g] = rec
                    elif bucket == "prev_best":
                        evals_prev_best[g] = rec
                    elif bucket == "holdout":
                        evals_holdout[g] = rec
                    else:
                        evals_anchor[g] = rec
            elif ev == "ppo_val_bc":
                if g is not None and g >= 0:
                    vals[g] = rec
            elif ev == "mortal_v4_eval":
                if g is not None and g >= 0:
                    mortal_evals_map[g] = rec
            elif ev == "ppo_weight_diag":
                if g is not None and g >= 0:
                    wdiags[g] = rec
            elif ev == "ppo_fp8_diag":
                if g is not None and g >= 0:
                    fp8_map[g] = rec
            elif ev == "ppo_probe_diag":
                if g is not None and g >= 0:
                    probe_map[g] = rec
            elif ev == "ppo_g1_diag":
                if g is not None and g >= 0:
                    g1_map[g] = rec
            elif ev == "ppo_attnres_diag":
                if g is not None and g >= 0:
                    attnres_map[g] = rec
            elif ev == "ppo_pfsp_table":
                if g is not None and g >= 0:
                    pfsp_map[g] = rec
            elif ev == "ppo_league_eval":
                lg_ev.append(rec)
            elif (
                (ev == "ppo_gen" or (ev is None and "decisions" in rec))
                and g is not None
                and g >= 0
            ):
                gens[g] = rec
                if isinstance(rec.get("fp8"), dict):
                    fp8_map[g] = rec["fp8"]
                if isinstance(rec.get("g1"), dict):
                    g1_map[g] = rec["g1"]
                if isinstance(rec.get("probe"), dict):
                    probe_map[g] = rec["probe"]

    return {
        "log_path": str(p),
        "target": target,
        "start": start,
        "phases": phases,
        "bc_start": bc_start,
        "bc_phases": bc_phases,
        "gens": [gens[k] for k in sorted(gens)],
        "evals": [evals_anchor[k] for k in sorted(evals_anchor)],
        "evals_audit": [evals_audit[k] for k in sorted(evals_audit)],
        "evals_prev_best": [evals_prev_best[k] for k in sorted(evals_prev_best)],
        "evals_holdout": [evals_holdout[k] for k in sorted(evals_holdout)],
        "mortal_evals": [mortal_evals_map[k] for k in sorted(mortal_evals_map)],
        "vals": [vals[k] for k in sorted(vals)],
        "wdiags": [wdiags[k] for k in sorted(wdiags)],
        "fp8_list": [(k, fp8_map[k]) for k in sorted(fp8_map)],
        "probes": [(k, probe_map[k]) for k in sorted(probe_map)],
        "g1s": [(k, g1_map[k]) for k in sorted(g1_map)],
        "attnres": [(k, attnres_map[k]) for k in sorted(attnres_map)],
        "pfsps": [(k, pfsp_map[k]) for k in sorted(pfsp_map)],
        "lg_ev": lg_ev,
        "bc_chunks": bc_chunks,
        "bc_vals": bc_vals,
        "bc_done": bc_done,
        "gauntlets": gauntlets,
        "eval_v71s": eval_v71s,
        "perfs": perfs,
    }


def _extract_combat_deltas(
    eval_rec: dict[str, Any] | None,
) -> tuple[float | None, float | None, float | None]:
    """Return (dWin, dHoujuu, dWin - dHoujuu) for a paired anchor eval record."""
    if not isinstance(eval_rec, dict):
        return None, None, None
    dwin = _as_float(gval(eval_rec, "dWin", "d_win", "delta_win_per_game"))
    if dwin is None:
        cw = _as_float(gval(eval_rec, "cand_win_per_game"))
        rw = _as_float(gval(eval_rec, "ref_win_per_game"))
        if cw is not None and rw is not None:
            dwin = cw - rw
    if dwin is None:
        cr = _as_float(gval(eval_rec, "cand_ron_per_game"))
        ct = _as_float(gval(eval_rec, "cand_tsumo_per_game"))
        rr = _as_float(gval(eval_rec, "ref_ron_per_game"))
        rt = _as_float(gval(eval_rec, "ref_tsumo_per_game"))
        if None not in (cr, ct, rr, rt):
            assert cr is not None and ct is not None and rr is not None and rt is not None
            dwin = (cr + ct) - (rr + rt)
    dhj = _as_float(gval(eval_rec, "dHoujuu", "d_houjuu", "delta_houjuu_per_game"))
    if dhj is None:
        ch = _as_float(gval(eval_rec, "cand_houjuu_per_game"))
        rh = _as_float(gval(eval_rec, "ref_houjuu_per_game"))
        if ch is not None and rh is not None:
            dhj = ch - rh
    net = (dwin - dhj) if (dwin is not None and dhj is not None) else None
    return dwin, dhj, net


def _eval_rank_se(rec: dict[str, Any]) -> float | None:
    se = _as_float(rec.get("se_rank_delta") or rec.get("rank_delta_se"))
    if se is not None and se > 0.0:
        return se
    ci = rec.get("ci_95")
    if isinstance(ci, list) and len(ci) == 2:
        lo, hi = _as_float(ci[0]), _as_float(ci[1])
        if lo is not None and hi is not None and hi > lo:
            return (hi - lo) / (2.0 * Z_95_TWO_SIDED)
    lo_s, hi_s = _as_float(rec.get("ci_low")), _as_float(rec.get("ci_high"))
    if lo_s is not None and hi_s is not None and hi_s > lo_s:
        return (hi_s - lo_s) / (2.0 * Z_95_TWO_SIDED)
    blocks = _as_float(rec.get("wall_blocks"))
    if blocks is not None and blocks > 0.0:
        return DEFAULT_SIGMA_BLK_ANCHOR / math.sqrt(blocks)
    return None


def _compute_enc_r2_derived(wdiags: list[dict[str, Any]]) -> float | None:
    """Compute exact cumulative diffusion R^2 = rel_drift^2 / sum(win_step^2)."""
    if len(wdiags) < 2:
        return None
    last_drift = _as_float(wdiags[-1].get("enc_rel_drift"))
    if last_drift is None:
        return None
    sum_sq = 0.0
    count = 0
    for w in wdiags:
        step = _as_float(w.get("enc_win_step"))
        if step is not None:
            sum_sq += step * step
            count += 1
    if count < 2 or sum_sq <= 1e-18:
        return None
    return (last_drift * last_drift) / sum_sq


def _dynamic_score3_ref(d: dict[str, Any]) -> float | None:
    """Extract initial score3_w_norm dynamically from initial phase start metadata or first wdiag."""
    phases = d.get("phases") or []
    first_phase = phases[0] if phases else None
    for src in (first_phase, d.get("start"), d.get("bc_start")):
        if isinstance(src, dict):
            v = _as_float(src.get("score3_w_norm_init") or src.get("score3_w_norm"))
            if v is not None and v > 0.0:
                return v
    wdiags = d.get("wdiags") or []
    for w in wdiags:
        v = _as_float(w.get("score3_w_norm"))
        if v is not None and v > 0.0:
            return v
    return None


def _dynamic_league_rk_null(d: dict[str, Any], ppo: list[dict[str, Any]]) -> tuple[float, str]:
    """Resolve league rank null dynamically (avoids bogus 2.50 under --opp-greedy)."""
    start = d.get("start") or {}
    cal = _as_float(start.get("league_rk_null"))
    if cal is not None:
        return cal, "calibrated_start"
    opp_greedy = bool(gval(start, "opp_greedy", "league_opp_greedy"))
    if not opp_greedy:
        return 2.50, "symmetric_2.50"
    early = [
        r
        for r in ppo
        if _as_int(r.get("generation")) is not None
        and int(r["generation"]) < 20
        and str(r.get("league_opponent") or "").startswith("bc_anchor")
    ]
    if len(early) >= 3:
        pl = [0, 0, 0, 0]
        for r in early:
            p = r.get("league_placements")
            if isinstance(p, list) and len(p) == 4:
                pl = [pl[i] + int(p[i]) for i in range(4)]
        n = sum(pl)
        if n > 0:
            return sum((i + 1) * pl[i] for i in range(4)) / n, f"early_g<20_opp_greedy(n={n})"
    return 2.55, "approx_opp_greedy_2.55"


def pool_league(rows: list[dict[str, Any]], rk_null: float = 2.50) -> dict[str, Any] | None:
    """Pool 1v3 league placement rows against a calibrated rank null."""
    pl = [0, 0, 0, 0]
    for r in rows:
        p = r.get("league_placements") or r.get("placements")
        if isinstance(p, list) and len(p) == 4:
            pl = [pl[i] + int(p[i]) for i in range(4)]
    n = sum(pl)
    if n <= 0:
        return None
    rk = sum((i + 1) * pl[i] for i in range(4)) / n
    se = math.sqrt(1.25 / n)
    dstar = (90.0 * pl[0] + 45.0 * pl[1]) / (15.0 * pl[3]) - 2.0 if pl[3] > 0 else float("inf")
    pt10 = (90.0 * pl[0] + 45.0 * pl[1] - 180.0 * pl[3]) / n
    return {
        "gens": len(rows),
        "games": n,
        "placements": pl,
        "rank": rk,
        "rk_null": rk_null,
        "z_iid": (rk_null - rk) / se,
        "dstar": dstar,
        "pt10": pt10,
    }


def _extract_g1_metrics(rec: dict[str, Any] | None) -> dict[str, float | None]:
    if not isinstance(rec, dict):
        return {
            "dead_heads": None,
            "sat_lt005_max": None,
            "sat_gt095_max": None,
            "min_head_std": None,
            "mean_min": None,
            "mean_max": None,
        }
    dead = _as_float(
        gval(rec, "g1_dead_heads", "g1_dead_heads_count", "dead_heads", "dead_heads_count")
    )
    sat_lo = _as_float(gval(rec, "g1_sat_lt005_max", "sat_lt005_max"))
    sat_hi = _as_float(gval(rec, "g1_sat_gt095_max", "sat_gt095_max"))
    min_std = _as_float(gval(rec, "g1_min_head_std", "min_head_std"))
    mean_min = _as_float(gval(rec, "g1_min_head_mean", "g1_mean_min", "mean_gate_min"))
    mean_max = _as_float(gval(rec, "g1_max_head_mean", "g1_mean_max", "mean_gate_max"))

    arr_lo = gval(rec, "g1_frac_lt005", "frac_lt005")
    if sat_lo is None and isinstance(arr_lo, list) and arr_lo:
        flat = [_as_float(x) for x in arr_lo]
        valid = [x for x in flat if x is not None]
        if valid:
            sat_lo = max(valid)
    arr_hi = gval(rec, "g1_frac_gt095", "frac_gt095")
    if sat_hi is None and isinstance(arr_hi, list) and arr_hi:
        flat = [_as_float(x) for x in arr_hi]
        valid = [x for x in flat if x is not None]
        if valid:
            sat_hi = max(valid)
    arr_mean = gval(rec, "g1_mean", "g1_head_means", "head_means")
    if (mean_min is None or mean_max is None) and isinstance(arr_mean, list) and arr_mean:
        vals: list[float] = []
        for item in arr_mean:
            if isinstance(item, list):
                for sub in item:
                    fv = _as_float(sub)
                    if fv is not None:
                        vals.append(fv)
            else:
                fv = _as_float(item)
                if fv is not None:
                    vals.append(fv)
        if vals:
            if mean_min is None:
                mean_min = min(vals)
            if mean_max is None:
                mean_max = max(vals)
            if dead is None:
                dead = float(sum(1 for x in vals if x < 0.05 or x > 0.95))

    return {
        "dead_heads": dead,
        "sat_lt005_max": sat_lo,
        "sat_gt095_max": sat_hi,
        "min_head_std": min_std,
        "mean_min": mean_min,
        "mean_max": mean_max,
    }


def _select_g1_metrics(candidates: list[dict[str, Any] | None]) -> dict[str, float | None]:
    """Select the first candidate that actually provides non-None g1_dead_heads or g1_min_head_std.

    Prevents an incomplete `ppo_val_bc` (without G1 fields) from masking `ppo_gen` or `bc_val`,
    while still merging any supplementary G1 fields (saturation/means) from remaining candidates.
    """
    merged: dict[str, float | None] = {
        "dead_heads": None,
        "sat_lt005_max": None,
        "sat_gt095_max": None,
        "min_head_std": None,
        "mean_min": None,
        "mean_max": None,
    }
    parsed = [_extract_g1_metrics(c) for c in candidates if isinstance(c, dict)]
    primary = [m for m in parsed if m["dead_heads"] is not None or m["min_head_std"] is not None]
    secondary = [m for m in parsed if m["dead_heads"] is None and m["min_head_std"] is None]
    for m in primary + secondary:
        for k, v in m.items():
            if merged[k] is None and v is not None:
                merged[k] = v
    return merged


def _mean_float_list(val: Any) -> float | None:
    if not isinstance(val, list) or not val:
        return None
    nums = [fv for x in val if (fv := _as_float(x)) is not None]
    return (sum(nums) / len(nums)) if nums else None


# Exact mirror of V71AdaptiveEntropyState::alpha_min and caps_for_gen(gen) in rl_state.hpp.
ENT_ALPHA_FLOOR = 1.0e-4


def _ent_alpha_cap_for_gen(
    cat_idx: int,
    gen: int,
    phase_a_gens: int = 150,
    phase_b_gens: int = 200,
) -> float:
    pa = max(1, phase_a_gens)
    pb = max(1, phase_b_gens)
    if gen < pa:
        return (0.0025, 0.0025, 0.0030, 0.0020)[cat_idx]
    if gen < pa + pb:
        return (0.0020, 0.0020, 0.0025, 0.0015)[cat_idx]
    return (0.0015, 0.0015, 0.0020, 0.0010)[cat_idx]


def _check_provenance(
    start: dict[str, Any] | None,
    repo_dir: str | Path | None,
    manifest: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Return (RED, YELLOW) alerts if binary git provenance conflicts with repo or manifest."""
    red_alerts: list[str] = []
    yellow_alerts: list[str] = []
    if not isinstance(start, dict):
        return red_alerts, yellow_alerts
    bin_sha = start.get("git_sha")
    if not bin_sha or str(bin_sha).lower() in ("unknown", "none"):
        return red_alerts, yellow_alerts
    bin_sha_s = str(bin_sha).strip()
    if manifest and manifest.get("git_sha"):
        man_sha = str(manifest["git_sha"]).strip()
        if man_sha and man_sha != bin_sha_s:
            red_alerts.append(
                f"provenance_manifest_sha_mismatch(bin={bin_sha_s[:10]}!=manifest={man_sha[:10]})"
            )
    if repo_dir:
        live_head = _run_cmd(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
        if (
            len(live_head) == 40
            and all(c in "0123456789abcdef" for c in live_head.lower())
            and live_head != bin_sha_s
        ):
            # Only warn if compiled C++/CUDA build sources actually changed since bin_sha
            # (or if bin_sha is not present in local git history). Local script/doc commits
            # must not turn an already-running remote cluster job RED.
            has_bin = (
                _run_cmd(["git", "-C", str(repo_dir), "cat-file", "-t", bin_sha_s]) == "commit"
            )
            if has_bin:
                # If bin_sha is an ancestor of live_head, local commits were added after
                # the cluster binary was launched — completely normal, not a mismatch.
                is_ancestor = (
                    _run_cmd(["git", "-C", str(repo_dir), "merge-base", bin_sha_s, live_head])
                    == bin_sha_s
                )
                if not is_ancestor:
                    yellow_alerts.append(
                        f"provenance_binary_head_diff(bin={bin_sha_s[:10]}!=repo_HEAD={live_head[:10]})"
                    )
            else:
                yellow_alerts.append(
                    f"provenance_binary_head_diff(bin={bin_sha_s[:10]}!=repo_HEAD={live_head[:10]})"
                )
    if (
        manifest
        and manifest.get("git_diff_sha256")
        and start.get("git_diff_sha256")
        and str(manifest["git_diff_sha256"]).strip() != str(start["git_diff_sha256"]).strip()
    ):
        red_alerts.append("provenance_diff_sha256_mismatch")
    return red_alerts, yellow_alerts


def evaluate_log(
    log_path: str | Path,
    *,
    max_gen: int | None = None,
    check_liveness: bool = False,
    check_services: bool | None = None,
    repo_dir: str | Path | None = None,
    manifest: dict[str, Any] | None = None,
    stage1_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all non-lying RED/YELLOW audit rules on a Hydra3 BC or PPO JSONL log."""
    if check_services is not None:
        check_liveness = bool(check_services)
    p = Path(log_path)
    d = parse_log(p, max_gen=max_gen)
    all_gens = d["gens"]
    ppo = [r for r in all_gens if not r.get("critic_only")]
    lat = ppo[-1] if ppo else (all_gens[-1] if all_gens else None)
    lok = lat if (lat and not lat.get("critic_only")) else {}
    is_ppo = bool(all_gens or d["start"])
    w10 = ppo[-10:]
    ago25 = (
        ppo[max(0, len(ppo) - 35) : max(0, len(ppo) - 25)]
        if len(ppo) > 25
        else ppo[: max(0, len(ppo) - 10)]
    )

    start = d["start"] or d["bc_start"] or {}
    precision = str(start.get("precision") or "").lower()
    is_exact_prec = precision in EXACT_PRECISION_MODES
    is_bf16_prec = "bf16" in precision or precision == "fp8"

    red: list[str] = []
    yellow: list[str] = []
    metrics: dict[str, Any] = {
        "log_path": str(p),
        "mode": (
            "ppo"
            if (all_gens or d["start"])
            else (
                "bc"
                if (d["bc_chunks"] or d["bc_vals"] or d["bc_start"])
                else ("eval" if (d["eval_v71s"] or d["gauntlets"]) else "empty")
            )
        ),
        "precision": precision or "unknown",
        "latest_gen": _gen_of(lat) if lat else None,
        "latest_bc_step": _step_of(d["bc_vals"][-1])
        if d["bc_vals"]
        else (_step_of(d["bc_chunks"][-1]) if d["bc_chunks"] else None),
        "total_gens": len(all_gens),
        "ppo_gens": len(ppo),
        "phases": len(d["phases"]) or len(d["bc_phases"]),
    }

    # Optional live systemd & log staleness checks (off by default for archived/inline audits).
    if check_liveness:
        now = time.time()
        svcs = _run_cmd(
            [
                "systemctl",
                "--user",
                "is-active",
                "hydra3-stage2-ppo.service",
                "hydra3-stage2-clearml.service",
            ]
        ).splitlines()
        ppo_svc, cml_svc = (svcs + ["unknown", "unknown"])[:2]
        st = p.stat() if p.exists() else None
        log_age = (now - st.st_mtime) if st else float("inf")
        metrics["liveness"] = {"ppo_svc": ppo_svc, "clearml_svc": cml_svc, "log_age_s": log_age}
        if ppo_svc != "active":
            red.append(f"ppo_svc={ppo_svc}")
        if cml_svc != "active":
            red.append(f"clearml_svc={cml_svc}")
        if log_age > 180.0:
            red.append(f"log_stale={log_age:.0f}s>180s")

    # Provenance consistency check (binary vs live repo / launch manifest).
    prov_red, prov_yellow = _check_provenance(start, repo_dir, manifest)
    red.extend(prov_red)
    yellow.extend(prov_yellow)

    # --- 1. Nonfinite skips, archive overflow & general optimization stability ---
    nf_sum = sum(int(gval(r, "nonfinite_skips", "skips") or 0) for r in all_gens) + sum(
        int(gval(r, "nonfinite_skips", "skips") or 0) for r in d["bc_chunks"]
    )
    if d["bc_done"]:
        nf_sum = max(nf_sum, int(gval(d["bc_done"], "nonfinite_skips", "skips") or 0))
    metrics["nonfinite_skips_total"] = nf_sum
    if nf_sum > 0:
        red.append(f"nonfinite_skips={nf_sum}")

    arch_ovf_sum = sum(
        int(gval(r, "archive_overflow", "archive_overflows", "replay_archive_overflow") or 0)
        for r in all_gens
    )
    metrics["archive_overflow_total"] = arch_ovf_sum
    if arch_ovf_sum > 0:
        red.append(f"ARCHIVE_OVERFLOW: archive_overflow={arch_ovf_sum}(>0)")

    if lok:
        gclip = _as_float(gval(lok, "grad_clip_frac"))
        if gclip is not None:
            if gclip > 0.10:
                red.append(f"grad_clip_frac={gclip:.4f}(>0.10)")
            elif gclip > 0.05:
                yellow.append(f"grad_clip_frac={gclip:.4f}(>0.05)")

        cfrac = _as_float(gval(lok, "clip_fraction"))
        if cfrac is not None:
            if cfrac > 0.06:
                red.append(f"clip_fraction={cfrac:.4f}(>0.06)")
            elif cfrac > 0.05:
                yellow.append(f"clip_fraction={cfrac:.4f}(>0.05)")
        else:
            cfrac_v2 = _as_float(gval(lok, "clip_frac"))
            if cfrac_v2 is not None:
                if cfrac_v2 > 0.35:
                    red.append(f"CLIP_FRAC_HIGH: clip_frac={cfrac_v2:.4f}(>0.35)")
                elif cfrac_v2 > 0.20:
                    yellow.append(f"CLIP_FRAC_HIGH: clip_frac={cfrac_v2:.4f}(>0.20)")

        dual_cfrac = _as_float(gval(lok, "dual_clip_frac", "dual_clip_fraction"))
        if dual_cfrac is not None:
            if dual_cfrac > 0.15:
                red.append(f"DUAL_CLIP_FRAC_HIGH: dual_clip_frac={dual_cfrac:.4f}(>0.15)")
            elif dual_cfrac > 0.05:
                yellow.append(f"DUAL_CLIP_FRAC_HIGH: dual_clip_frac={dual_cfrac:.4f}(>0.05)")

        rmax = _as_float(gval(lok, "ratio_max"))
        if rmax is not None:
            if rmax > 25.0 or (rmax > 5.0 and (cfrac is None or cfrac > 0.005)):
                red.append(f"ratio_max={rmax:.3f}(>5.0)")
            elif rmax > 10.0:
                yellow.append(
                    f"ratio_max_outlier={rmax:.3f}(>10.0,clip_fraction={fmt(cfrac, '.5f')}<=0.005)"
                )
            elif rmax > 3.5 and (cfrac is None or cfrac > 0.002):
                yellow.append(f"ratio_max={rmax:.3f}(>3.5)")

        rmin = _as_float(gval(lok, "ratio_min"))
        if rmin is not None:
            if rmin < 0.001 or (rmin < 0.05 and (cfrac is None or cfrac > 0.005)):
                red.append(f"ratio_min={rmin:.3f}(<0.05)")
            elif rmin < 0.25 and (cfrac is None or cfrac > 0.002):
                yellow.append(f"ratio_min={rmin:.3f}(<0.25)")

    # --- 2. Policy surrogate w10(policy_loss) (excluding critic_only) ---
    w10_pi = agg(w10, "policy_loss") if len(w10) >= 3 else None
    pi_vals = [v for r in w10 if (v := _as_float(gval(r, "policy_loss"))) is not None]
    pi_pos_frac = (sum(1 for v in pi_vals if v >= 0.0) / len(pi_vals)) if pi_vals else None
    metrics["w10_policy_loss"] = w10_pi
    metrics["w10_policy_loss_pos_frac"] = pi_pos_frac
    ppo_epochs = _as_int(start.get("epochs")) or 1
    if w10_pi is not None:
        if ppo_epochs > 1:
            if w10_pi >= 0.0:
                red.append(
                    f"w10_policy_loss={w10_pi:+.6f}(>=0.0,pos_frac={fmt(pi_pos_frac, '.2f')})"
                )
            elif w10_pi > -0.0001:
                yellow.append(f"w10_policy_loss={w10_pi:+.6f}(>-0.0001,near_zero)")
        else:
            # 1-epoch PPO with CRN-centered / VRPO advantages at fine-tune LR (~4e-6) has tiny
            # expectation (~-5e-5) and sample std ~6e-4 (w10 SE ~1.9e-4), so +2.5e-4 is only 1.3σ.
            # Require >=5σ sustained positive surrogate (>1.0e-3 at >=80% pos, or >2.0e-3) for RED.
            if w10_pi > 0.0020 or (w10_pi >= 0.0010 and (pi_pos_frac or 0.0) >= 0.80):
                red.append(f"w10_policy_loss={w10_pi:+.6f}(pos_frac={fmt(pi_pos_frac, '.2f')},1ep)")
            elif w10_pi >= 0.0006 and (pi_pos_frac or 0.0) >= 0.70:
                yellow.append(
                    f"w10_policy_loss={w10_pi:+.6f}(pos_frac={fmt(pi_pos_frac, '.2f')},1ep)"
                )

    # --- 3. KL stagnation / retreat slope_25g(anchor_kl_rev) at ANY KL level ---
    latest_eval = d["evals"][-1] if d["evals"] else None
    eval_drk = _as_float(latest_eval.get("rank_delta")) if latest_eval else None
    w10_kl_rev = agg(w10, "anchor_kl_rev", "exact_anchor_kl")
    ago25_kl_rev = agg(ago25, "anchor_kl_rev", "exact_anchor_kl")
    delta_25g = (
        (w10_kl_rev - ago25_kl_rev)
        if (w10_kl_rev is not None and ago25_kl_rev is not None)
        else None
    )
    metrics["w10_anchor_kl_rev"] = w10_kl_rev
    metrics["ago25_anchor_kl_rev"] = ago25_kl_rev
    metrics["kl_delta_25g"] = delta_25g

    # Also track direct 25-gen point-to-point delta in case retreat occurs quickly at the tail.
    kl_point_delta_25g = None
    if len(ppo) >= 26:
        k_now = _as_float(gval(ppo[-1], "anchor_kl_rev", "exact_anchor_kl"))
        k_prev = _as_float(gval(ppo[-26], "anchor_kl_rev", "exact_anchor_kl"))
        if k_now is not None and k_prev is not None:
            kl_point_delta_25g = k_now - k_prev
    metrics["kl_point_delta_25g"] = kl_point_delta_25g

    lat_gen = _as_int(lok.get("generation")) if lok else None
    if lat_gen is not None and lat_gen >= 50 and delta_25g is not None:
        eff_retreat = (
            min(delta_25g, kl_point_delta_25g) if kl_point_delta_25g is not None else delta_25g
        )
        m_rks_early = [
            (_gen_of(e) or 0, rk)
            for e in d["mortal_evals"]
            if (rk := _as_float(e.get("mean_rank"))) is not None
        ]
        m_g0_early = next((rk for g, rk in m_rks_early if g == 0), None)
        m_lat_early = m_rks_early[-1][1] if m_rks_early else None
        strong_mortal_win = m_lat_early is not None and (
            (m_g0_early is not None and (m_g0_early - m_lat_early) >= 0.035)
            or (m_g0_early is not None and m_g0_early < 2.45 and m_lat_early <= 2.44)
        )
        not_strong_win = ((eval_drk is None) or (eval_drk > -0.04)) and (not strong_mortal_win)
        retreat_red_thr = -0.002 if (w10_kl_rev is not None and w10_kl_rev < 0.030) else -0.005
        if eff_retreat < retreat_red_thr and not_strong_win:
            red.append(
                f"kl_retreat(w10={w10_kl_rev:.5f},ago25={ago25_kl_rev:.5f},d25={delta_25g:+.5f},pt25={fmt(kl_point_delta_25g, '+.5f')},eval_dRk={fmt(eval_drk, '+.4f')})"
            )
        elif abs(delta_25g) < 0.001 and (w10_kl_rev is not None and w10_kl_rev < 0.025):
            yellow.append(
                f"kl_stagnant(w10={w10_kl_rev:.5f},ago25={ago25_kl_rev:.5f},d25={delta_25g:+.5f})"
            )
        elif delta_25g < -0.002 and not_strong_win:
            yellow.append(
                f"kl_retreat_mild(w10={w10_kl_rev:.5f},ago25={ago25_kl_rev:.5f},d25={delta_25g:+.5f},eval_dRk={fmt(eval_drk, '+.4f')})"
            )

    if (
        lat_gen is not None
        and lat_gen >= 150
        and w10_kl_rev is not None
        and w10_kl_rev < 0.012
        and latest_eval is not None
        and (_as_float(latest_eval.get("candidate_mean_rank")) or 0.0) >= 2.48
    ):
        yellow.append(
            f"over_tethered(g{lat_gen},kl={w10_kl_rev:.5f}<0.012,eval_rk={float(latest_eval['candidate_mean_rank']):.4f}>=2.48)"
        )

    # --- 4. Phase-aware KL bounds (rev, fwd, jsd, rev_gt05, ema) ---
    kl_rev = _as_float(gval(lok, "anchor_kl_rev", "exact_anchor_kl"))
    kl_fwd = _as_float(gval(lok, "anchor_kl_fwd"))
    kl_jsd = _as_float(gval(lok, "anchor_kl_jsd"))
    kl_gt05 = _as_float(gval(lok, "anchor_kl_rev_gt05", "exact_anchor_kl_gt05"))
    ema_kl = _as_float(gval(lok, "exact_ema_kl", "ema_kl"))
    pa_kl_gens = _as_int(start.get("phase_a_gens")) or 150
    pb_kl_gens = _as_int(start.get("phase_b_gens")) or 200
    in_phase_a = (lat_gen is None) or (lat_gen < pa_kl_gens)
    in_phase_b = (not in_phase_a) and (lat_gen < pa_kl_gens + pb_kl_gens)
    in_phase_c = (not in_phase_a) and (not in_phase_b)
    metrics["kl_latest"] = {
        "rev": kl_rev,
        "fwd": kl_fwd,
        "jsd": kl_jsd,
        "rev_gt05": kl_gt05,
        "ema": ema_kl,
        "phase": "A" if in_phase_a else ("B" if in_phase_b else "C"),
    }
    if kl_rev is not None:
        kl_rev_red = 0.080 if in_phase_a else (0.145 if in_phase_b else 0.165)
        kl_rev_yel = 0.055 if in_phase_a else (0.095 if in_phase_b else 0.115)
        if kl_rev > kl_rev_red:
            red.append(f"anchor_kl_rev={kl_rev:.5f}(>{kl_rev_red:.3f})")
        elif kl_rev > kl_rev_yel:
            yellow.append(f"anchor_kl_rev={kl_rev:.5f}(>{kl_rev_yel:.3f})")
    kl_jsd_red = 0.030 if in_phase_a else (0.042 if in_phase_b else 0.052)
    if kl_jsd is not None and kl_jsd > kl_jsd_red:
        red.append(f"anchor_kl_jsd={kl_jsd:.5f}(>{kl_jsd_red:.3f})")
    # In v7.1 (hydra3_cpp/cuda/v71/rl/rl_loss.cu:258), exact_anchor_kl_gt05 counts
    # states with kl_bc > 0.05 nats (~4.4x-4.8x anchor_kl_rev). Scale by 3-phase curriculum
    # and apply 3-gen median + corroboration guard in Phase B/C when anchor_kl_rev is calm.
    if kl_gt05 is not None:
        kl_gt05_red = 0.25 if in_phase_a else (0.48 if in_phase_b else 0.56)
        kl_gt05_yel = 0.18 if in_phase_a else (0.35 if in_phase_b else 0.42)
        gt05_recent = [
            v
            for r in ppo[-3:]
            if (v := _as_float(gval(r, "anchor_kl_rev_gt05", "exact_anchor_kl_gt05"))) is not None
        ]
        kl_gt05_eval = (
            statistics.median(gt05_recent) if (not in_phase_a and gt05_recent) else kl_gt05
        )
        # Corroborate Phase B/C yellow against latest val_top1_drop if available.
        val_drop_corrob: float | None = None
        if d["vals"]:
            _lv = d["vals"][-1]
            _v0 = d["vals"][0] if (_gen_of(d["vals"][0]) == 0) else None
            _bt1 = (
                (stage1_baselines or {}).get("val_top1")
                or (_as_float(_v0.get("val_top1")) if _v0 else None)
                or _as_float(start.get("stage1_val_top1"))
            )
            _vt1 = _as_float(_lv.get("val_top1"))
            if _vt1 is not None and _bt1 is not None and (_gen_of(_lv) or 0) > 0:
                val_drop_corrob = _bt1 - _vt1
        if kl_gt05 > kl_gt05_red:
            red.append(f"anchor_kl_rev_gt0p05={kl_gt05:.5f}(>{kl_gt05_red:.2f})")
        elif kl_gt05_eval > kl_gt05_yel:
            calm_bc = (
                (not in_phase_a)
                and (kl_rev is not None and kl_rev <= 0.075)
                and (val_drop_corrob is None or val_drop_corrob < 0.020)
            )
            if not calm_bc:
                yellow.append(f"anchor_kl_rev_gt0p05={kl_gt05_eval:.5f}(>{kl_gt05_yel:.2f})")
    if kl_fwd is not None and kl_rev is not None and kl_rev > 0.03 and (kl_fwd / kl_rev) > 3.5:
        yellow.append(f"anchor_kl_fwd_to_rev={kl_fwd / kl_rev:.2f}(>3.5)")
    if ema_kl is not None:
        if ema_kl > 0.018:
            red.append(f"EMA_KL_SPIKE: exact_ema_kl={ema_kl:.5f}(>0.018)")
        elif ema_kl > 0.008:
            yellow.append(f"EMA_KL_SPIKE: exact_ema_kl={ema_kl:.5f}(>0.008)")

    # --- 5. Rollout-trainer mismatch (precision-aware) ---
    ep0_kl = _as_float(gval(lok, "ep0_pre_opt_kl", "ep0_init_kl"))
    ep0_max_dlogp = _as_float(gval(lok, "ep0_pre_opt_max_abs_dlogp"))
    ep0_kl_w10_max = agg(w10, "ep0_pre_opt_kl", "ep0_init_kl", mode="max")
    metrics["ep0_pre_opt_kl"] = ep0_kl
    metrics["ep0_pre_opt_kl_w10_max"] = ep0_kl_w10_max
    metrics["ep0_pre_opt_max_abs_dlogp"] = ep0_max_dlogp
    ep0_check = ep0_kl_w10_max if ep0_kl_w10_max is not None else ep0_kl
    if ep0_check is not None:
        if is_exact_prec:
            if ep0_check >= 1e-5:
                red.append(f"ep0_pre_opt_kl={ep0_check:.2e}(>=1e-5 in {precision})")
            elif ep0_check > 1e-6:
                yellow.append(f"ep0_pre_opt_kl={ep0_check:.2e}(>1e-6 in {precision})")
        else:
            if ep0_check > 0.005:
                red.append(f"ep0_pre_opt_kl={ep0_check:.5f}(>0.005 in {precision or 'lowp'})")
            elif ep0_check > 0.002:
                yellow.append(f"ep0_pre_opt_kl={ep0_check:.5f}(>0.002 in {precision or 'lowp'})")
    if ep0_max_dlogp is not None:
        if is_exact_prec:
            if ep0_max_dlogp > 0.05:
                red.append(f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.05 in {precision})")
            elif ep0_max_dlogp > 0.01:
                yellow.append(
                    f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.01 in {precision})"
                )
        else:
            if ep0_max_dlogp > 0.75:
                red.append(f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.75)")
            elif ep0_max_dlogp > 0.25:
                yellow.append(f"ep0_pre_opt_max_abs_dlogp={ep0_max_dlogp:.4f}(>0.25)")

    # --- 6. Weight diagnostics: Encoder Brownian Walk, score_net Limit Cycle, Dynamic score3, LN gamma, BF16 flip ---
    wdiags = d["wdiags"]
    wd = wdiags[-1] if wdiags else None
    score3_ref = _dynamic_score3_ref(d)
    enc_r2_derived = _compute_enc_r2_derived(wdiags)
    metrics["score3_ref_dynamic"] = score3_ref
    metrics["enc_r2_derived"] = enc_r2_derived

    if wd is not None:
        has_prev_win = len(wdiags) >= 2
        enc_cos = _as_float(gval(wd, "enc_win_cos"))
        enc_r2_4 = _as_float(gval(wd, "enc_win_r2_4"))
        enc_l2_snr = _as_float(gval(wd, "enc_l2_snr")) or _as_float(gval(lok, "enc_l2_snr"))
        enc_drift = _as_float(gval(wd, "enc_rel_drift"))
        eff_r2 = enc_r2_4 if enc_r2_4 is not None else enc_r2_derived

        metrics["weight_diag_latest"] = {
            "gen": _as_int(wd.get("generation")),
            "enc_win_cos": enc_cos,
            "enc_win_r2_4": enc_r2_4,
            "enc_r2_derived": enc_r2_derived,
            "enc_l2_snr": enc_l2_snr,
            "enc_rel_drift": enc_drift,
            "score_net_win_cos": _as_float(gval(wd, "score_net_win_cos")),
            "score_net_win_r2_4": _as_float(gval(wd, "score_net_win_r2_4")),
            "score3_w_norm": _as_float(gval(wd, "score3_w_norm")),
        }

        if has_prev_win and ppo:
            # First PPO gen after warmup or resume initializes the sliding window with
            # cos=0.0 and l2_snr=1.0 (single step, no previous direction vector yet).
            is_reset_win = (
                enc_cos is not None
                and abs(enc_cos) < 1e-9
                and (enc_l2_snr is None or abs(enc_l2_snr - 1.0) < 1e-6)
            )
            if not is_reset_win:
                is_brownian_red = (
                    enc_cos is not None
                    and enc_cos < 0.05
                    and (
                        (enc_r2_4 is not None and enc_r2_4 < 1.3)
                        or (enc_l2_snr is not None and enc_l2_snr < 0.25)
                        or (
                            enc_r2_4 is None
                            and enc_l2_snr is None
                            and enc_r2_derived is not None
                            and enc_r2_derived < 1.3
                        )
                    )
                )
                if is_brownian_red:
                    red.append(
                        f"enc_brownian_walk(cos={enc_cos:+.4f},r2={fmt(eff_r2, '.3f')},l2_snr={fmt(enc_l2_snr, '.3f')})"
                    )
                elif (enc_cos is not None and enc_cos < 0.10) or (
                    enc_l2_snr is not None and enc_l2_snr < 0.28
                ):
                    yellow.append(
                        f"enc_low_coherence(cos={fmt(enc_cos, '+.4f')},r2={fmt(eff_r2, '.3f')},l2_snr={fmt(enc_l2_snr, '.3f')})"
                    )

            snet_cos = _as_float(gval(wd, "score_net_win_cos"))
            snet_r2_4 = _as_float(gval(wd, "score_net_win_r2_4"))
            prev_snet_cos = _as_float(gval(wdiags[-2], "score_net_win_cos"))
            if (snet_cos is not None and snet_cos < -0.50) or (
                snet_r2_4 is not None and snet_r2_4 < 0.50
            ):
                red.append(
                    f"score_net_limit_cycle(cos={fmt(snet_cos, '+.4f')},r2_4={fmt(snet_r2_4, '.3f')})"
                )
            elif (
                (snet_cos is not None and snet_cos < -0.35)
                or (
                    snet_cos is not None
                    and prev_snet_cos is not None
                    and snet_cos < -0.25
                    and prev_snet_cos < -0.25
                )
                or (snet_r2_4 is not None and snet_r2_4 < 0.70)
            ):
                yellow.append(
                    f"score_net_oscillation(cos={fmt(snet_cos, '+.4f')},r2_4={fmt(snet_r2_4, '.3f')})"
                )

        s3 = _as_float(gval(wd, "score3_w_norm"))
        if s3 is not None and score3_ref is not None and score3_ref > 1e-6:
            s3_rel = (s3 - score3_ref) / score3_ref
            if abs(s3_rel) > 0.10:
                red.append(
                    f"score3_w_norm={s3:.4f}(drift={s3_rel * 100:+.2f}% vs init {score3_ref:.4f})"
                )
            elif abs(s3_rel) > 0.05:
                yellow.append(
                    f"score3_w_norm={s3:.4f}(drift={s3_rel * 100:+.2f}% vs init {score3_ref:.4f})"
                )

        # BF16 weight-flip rate stall detector
        flip_enc = _as_float(gval(wd, "bf16_flip_frac_enc", "step_bf16_flip_frac_enc"))
        eff_lr = _as_float(gval(lok, "eff_lr"))
        if (
            flip_enc is not None
            and is_bf16_prec
            and (eff_lr is None or eff_lr > 0.0)
            and flip_enc < 0.001
        ):
            yellow.append(f"bf16_flip_frac_enc={flip_enc:.6f}(<0.001,ULP_stall)")

    # LayerNorm gamma bounds (scanned from wdiag, latest ppo_val_bc, or latest bc_val)
    ln_src: dict[str, Any] | None = None
    for cand_ln in (
        wd,
        d["vals"][-1] if d["vals"] else None,
        d["bc_vals"][-1] if d["bc_vals"] else None,
    ):
        if cand_ln is not None and (
            _as_float(gval(cand_ln, "ln_gamma_min")) is not None
            or _as_float(gval(cand_ln, "ln_gamma_max")) is not None
        ):
            ln_src = cand_ln
            break
    if ln_src is not None:
        ln_min = _as_float(gval(ln_src, "ln_gamma_min"))
        ln_max = _as_float(gval(ln_src, "ln_gamma_max"))
        ln_neg = _as_int(gval(ln_src, "ln_gamma_neg_count"))
        if ln_neg is not None and ln_neg > 0:
            red.append(f"ln_gamma_neg_count={ln_neg}(>0)")
        if ln_min is not None:
            # Decoupled norm weight decay can shrink an unused channel near 0 (-0.001);
            # only real sign-inversion collapse (< -0.25) is RED.
            if ln_min < -0.25:
                red.append(f"ln_gamma_min={ln_min:.4f}(<-0.25)")
            elif ln_min < -0.05:
                yellow.append(f"ln_gamma_min={ln_min:.4f}(<-0.05)")
        if ln_max is not None:
            if ln_max > 8.0:
                red.append(f"ln_gamma_max={ln_max:.4f}(>8.0)")
            elif ln_max > 5.0:
                yellow.append(f"ln_gamma_max={ln_max:.4f}(>5.0)")

    # AttnRes query max abs canary (from wdiag, ppo_val_bc, or bc_val)
    aq_val: float | None = None
    for aq_src in (
        wd,
        d["vals"][-1] if d["vals"] else None,
        d["bc_vals"][-1] if d["bc_vals"] else None,
        lok,
    ):
        aq_val = _as_float(gval(aq_src, "attnres_q_max_abs", "attnres_query_norm_max"))
        if aq_val is not None:
            break
    metrics["attnres_q_max_abs"] = aq_val
    if aq_val is not None:
        if aq_val > 18.0:
            red.append(f"ATTNRES_Q_HIGH: attnres_q_max_abs={aq_val:.2f}(>18.0)")
        elif aq_val > 10.0:
            yellow.append(f"ATTNRES_Q_HIGH: attnres_q_max_abs={aq_val:.2f}(>10.0)")

    # --- 7. Encoder-vs-Head split probe ---
    probe_rec = d["probes"][-1][1] if d["probes"] else (d["vals"][-1] if d["vals"] else None)
    p_cos = _as_float(gval(probe_rec, "probe_enc_head_logit_cos"))
    p_kl_share = _as_float(gval(probe_rec, "probe_enc_kl_share"))
    enc_drift_cur = _as_float(gval(wd, "enc_rel_drift")) if wd else None
    metrics["probe_latest"] = {"enc_head_logit_cos": p_cos, "enc_kl_share": p_kl_share}
    if p_cos is not None:
        if p_cos < -0.35:
            red.append(f"probe_enc_head_logit_cos={p_cos:+.4f}(<-0.35,head_undoing_enc)")
        elif p_cos < -0.15:
            yellow.append(f"probe_enc_head_logit_cos={p_cos:+.4f}(<-0.15)")
    if (
        enc_drift_cur is not None
        and enc_drift_cur > 0.01
        and p_kl_share is not None
        and p_kl_share < 0.05
    ):
        red.append(
            f"probe_enc_kl_share={p_kl_share:.4f}(<0.05 while enc_rel_drift={enc_drift_cur:.4f}>0.01)"
        )

    # --- 8. Pre-update FP8 overflow & nonfinite slots ---
    fp8_rec = d["fp8_list"][-1][1] if d["fp8_list"] else None
    if isinstance(fp8_rec, dict):
        fp8_nf = _as_int(fp8_rec.get("nonfinite_slots"))
        if fp8_nf is not None and fp8_nf > 0:
            red.append(f"fp8.nonfinite_slots={fp8_nf}")
        e5_under = _as_int(fp8_rec.get("e5m2_underflow_slots"))
        if e5_under is not None and e5_under > 0:
            red.append(f"fp8.e5m2_underflow_slots={e5_under}")
        pre_sat = _as_float(fp8_rec.get("e4m3_pre_sat_max"))
        ovf_steps = _as_int(fp8_rec.get("e4m3_overflow_steps"))
        scale_updates = _as_int(fp8_rec.get("scale_updates") or fp8_rec.get("opt_steps_in_gen"))
        if ovf_steps is not None and ovf_steps > 0:
            if scale_updates is not None and scale_updates > 0:
                if ovf_steps > 0.01 * scale_updates:
                    red.append(f"fp8.e4m3_overflow_steps={ovf_steps}/{scale_updates}(>1%)")
                else:
                    yellow.append(f"fp8.e4m3_overflow_steps={ovf_steps}/{scale_updates}")
            else:
                red.append(f"fp8.e4m3_overflow_steps={ovf_steps}(>0)")
        if pre_sat is not None and pre_sat > 1.0:
            yellow.append(f"fp8.e4m3_pre_sat_max={pre_sat:.4f}(>1.0)")
        elif pre_sat is None:
            # Legacy fallback: only alert on saturated slot count (NOT tautological 0.8000 ratio).
            sat_slots = _as_int(fp8_rec.get("e4m3_sat_slots"))
            if sat_slots is not None and sat_slots > 0:
                red.append(f"fp8.e4m3_sat_slots={sat_slots}")

    # --- 9. G1 gate saturation & dead heads ---
    if is_ppo:
        g1_candidates: list[dict[str, Any] | None] = [
            d["g1s"][-1][1] if d["g1s"] else None,
            lok if lok else None,
            d["vals"][-1] if d["vals"] else None,
            d["bc_vals"][-1] if d["bc_vals"] else None,
        ]
    else:
        g1_candidates = [
            d["g1s"][-1][1] if d["g1s"] else None,
            d["bc_vals"][-1] if d["bc_vals"] else None,
            d["vals"][-1] if d["vals"] else None,
            lok if lok else None,
        ]
    g1m = _select_g1_metrics(g1_candidates)
    metrics["g1_latest"] = g1m
    # A sparse specialist head with low mean (~0.04) but healthy std (~0.15) is active,
    # not dead; only fire g1_dead_heads RED when variance is also collapsed (or absent).
    if (
        g1m["dead_heads"] is not None
        and g1m["dead_heads"] > 0
        and (g1m["min_head_std"] is None or g1m["min_head_std"] < 0.03)
    ):
        red.append(f"g1_dead_heads={int(g1m['dead_heads'])}(>0)")
    sat_vals = [x for x in (g1m["sat_lt005_max"], g1m["sat_gt095_max"]) if x is not None]
    if sat_vals:
        g1_sat = max(sat_vals)
        if g1_sat > 0.50:
            red.append(f"g1_sat_max={g1_sat:.3f}(>0.50)")
        elif g1_sat > 0.25:
            yellow.append(f"g1_sat_max={g1_sat:.3f}(>0.25)")
    if g1m["min_head_std"] is not None:
        if g1m["min_head_std"] < 0.01:
            red.append(f"g1_min_head_std={g1m['min_head_std']:.4f}(<0.01)")
        elif g1m["min_head_std"] < 0.02:
            yellow.append(f"g1_min_head_std={g1m['min_head_std']:.4f}(<0.02)")

    # --- 10. Combat turtle collapse & eval strength on latest non-g0 anchor eval ---
    nonzero_evals = [e for e in d["evals"] if (_gen_of(e) or 0) > 0]
    ev_lat = (
        nonzero_evals[-1]
        if nonzero_evals
        else (d["eval_v71s"][-1] if (not is_ppo and d["eval_v71s"]) else None)
    )
    if ev_lat is not None:
        dwin, dhj, net_comb = _extract_combat_deltas(ev_lat)
        cand_rk = _as_float(gval(ev_lat, "candidate_mean_rank", "mean_rank"))
        cur_pt10 = _as_float(gval(ev_lat, "delta_pt_10d"))
        pt10_all = [
            v
            for e in d["evals"]
            if (_gen_of(e) or 0) > 0 and (v := _as_float(gval(e, "delta_pt_10d"))) is not None
        ]
        best_pt10 = max(pt10_all) if pt10_all else None
        ev_gen = _gen_of(ev_lat)
        metrics["anchor_eval_latest"] = {
            "gen": ev_gen,
            "rank_delta": _as_float(ev_lat.get("rank_delta")),
            "candidate_mean_rank": cand_rk,
            "delta_pt_10d": cur_pt10,
            "best_delta_pt_10d": best_pt10,
            "d_star_phoenix": _as_float(
                gval(ev_lat, "d_star_phoenix", "stable_rank_phoenix", "d_star")
            ),
            "dWin": dwin,
            "dHoujuu": dhj,
            "dWin_minus_dHoujuu": net_comb,
        }
        prev_ev = nonzero_evals[-2] if (is_ppo and len(nonzero_evals) >= 2) else None
        prev_dwin, _prev_dhj, prev_net = (
            _extract_combat_deltas(prev_ev) if prev_ev is not None else (None, None, None)
        )
        eval_ref_str = str(start.get("eval_ref") or "")
        is_mirror_ref = is_ppo and bool(eval_ref_str) and ("bc_anchor" not in eval_ref_str)
        if dwin is not None:
            # SOTA defensive Riichi play (e.g. Epsilon-Prism vs Mortal: dWin ~ -0.17,
            # dHoujuu ~ -0.26, net +0.09, rank 2.45) legitimately trades marginal wins
            # for much larger deal-in reductions. Against an equal-strength self-mirror
            # (Phase 5A/5B eval_ref != bc_anchor), E[dWin]=E[net]=0 and SE(dWin)~0.048,
            # so use >=3sigma RED / >=2.2sigma YELLOW bounds instead of BC-anchor offsets.
            if is_mirror_ref:
                uncomp_red = net_comb is None or net_comb < -0.10 or (cand_rk is not None and cand_rk > 2.58)
                uncomp_yel = net_comb is None or net_comb < -0.05 or (cand_rk is not None and cand_rk > 2.55)
                two_step_dip = prev_dwin is not None and dwin < -0.10 and prev_dwin < -0.10
                if dwin < -0.22 or ((dwin < -0.16 or two_step_dip) and uncomp_red):
                    red.append(f"combat_turtle_collapse(g{ev_gen},dWin={dwin:+.4f})")
                elif dwin < -0.16 or ((dwin < -0.12 or two_step_dip) and uncomp_yel):
                    yellow.append(f"combat_win_dip(g{ev_gen},dWin={dwin:+.4f})")
            else:
                uncomp_red = net_comb is None or net_comb < -0.02 or (cand_rk is not None and cand_rk > 2.52)
                uncomp_yel = net_comb is None or net_comb < 0.06 or (cand_rk is not None and cand_rk > 2.48)
                two_step_dip = prev_dwin is not None and dwin < -0.055 and prev_dwin < -0.055
                if dwin < -0.22 or ((dwin < -0.095 or two_step_dip) and uncomp_red):
                    red.append(f"combat_turtle_collapse(g{ev_gen},dWin={dwin:+.4f})")
                elif dwin < -0.14 or ((dwin < -0.085 or two_step_dip) and uncomp_yel):
                    yellow.append(f"combat_win_dip(g{ev_gen},dWin={dwin:+.4f})")
        if net_comb is not None:
            net_red = -0.22 if is_mirror_ref else -0.095
            net_pers_red = -0.11 if is_mirror_ref else -0.045
            net_yel = -0.15 if is_mirror_ref else -0.055
            if net_comb < net_red:
                red.append(f"combat_net_deficit(g{ev_gen},dWin-dHoujuu={net_comb:+.4f}<{net_red:.3f})")
            elif prev_net is not None and net_comb < net_pers_red and prev_net < net_pers_red:
                red.append(
                    f"COMBAT_PERSISTENT_DEFICIT: 2 straight anchor evals dWin-dHoujuu<{net_pers_red:.3f} "
                    f"(prev={prev_net:+.4f},cur={net_comb:+.4f})"
                )
            elif net_comb < net_yel:
                yellow.append(f"combat_net_deficit(g{ev_gen},dWin-dHoujuu={net_comb:+.4f}<{net_yel:.3f})")
        if is_ppo:
            cand_call = _as_float(gval(ev_lat, "cand_call_rate"))
            if cand_call is None:
                cand_call = _mean_float_list(gval(ev_lat, "cand_fuuro_by_round"))
            ref_call = _as_float(gval(ev_lat, "ref_call_rate"))
            if ref_call is None:
                ref_call = _mean_float_list(gval(ev_lat, "ref_fuuro_by_round"))
            if cand_call is not None and ref_call is not None:
                d_call = cand_call - ref_call
                metrics["anchor_eval_latest"]["dCall"] = d_call
                if d_call > 0.038:
                    red.append(
                        f"OVER_CALLING_DRIFT: g{ev_gen} call={cand_call:.4f} vs ref={ref_call:.4f} "
                        f"({d_call:+.4f}>+0.038)"
                    )
                elif d_call > 0.030:
                    yellow.append(
                        f"OVER_CALLING_DRIFT: g{ev_gen} call={cand_call:.4f} vs ref={ref_call:.4f} "
                        f"({d_call:+.4f}>+0.030)"
                    )
        if dhj is not None:
            dhj_red = 0.16 if is_mirror_ref else 0.15
            dhj_yel = 0.11 if is_mirror_ref else 0.08
            if dhj > dhj_red:
                red.append(f"COMBAT_HOUJUU_SPIKE: g{ev_gen} dHoujuu={dhj:+.4f}(>+{dhj_red:.2f})")
            elif dhj > dhj_yel:
                yellow.append(f"COMBAT_HOUJUU_SPIKE: g{ev_gen} dHoujuu={dhj:+.4f}(>+{dhj_yel:.2f})")
        if cand_rk is not None:
            rk_yel = 2.56 if is_mirror_ref else 2.52
            if cand_rk > 2.60:
                red.append(
                    f"EVAL_RANK_REGRESSION: g{ev_gen} candidate_mean_rank={cand_rk:.4f}(>2.60)"
                )
            elif cand_rk > rk_yel:
                yellow.append(
                    f"EVAL_RANK_REGRESSION: g{ev_gen} candidate_mean_rank={cand_rk:.4f}(>{rk_yel:.2f})"
                )
        if cur_pt10 is not None and best_pt10 is not None:
            # Statistically grounded multi-eval peak comparison against noisy 1,024-game
            # tier1_anchor draws (SE ~ 2.75 pt; SE(w3) ~ 1.59 pt) plus external Mortal-v4
            # and tier2_audit cross-check for YELLOW suppression only (never silences RED).
            def _pt10_yellow_ext_ok() -> bool:
                if cur_pt10 <= -11.25 or (net_comb is not None and net_comb < 0.0):
                    return False
                m_pts = [
                    (_gen_of(e) or 0, rk)
                    for e in d["mortal_evals"]
                    if (_gen_of(e) or 0) > 0 and (rk := _as_float(e.get("mean_rank"))) is not None
                ]
                if not m_pts or ev_gen is None:
                    return False
                m_near = min(m_pts, key=lambda x: abs(x[0] - ev_gen))
                if abs(m_near[0] - ev_gen) > 15:
                    return False
                if len(m_pts) >= 3:
                    best_m_ref = min(
                        0.5 * (m_pts[i - 1][1] + m_pts[i][1]) for i in range(1, len(m_pts))
                    )
                else:
                    best_m_ref = min(rk for _, rk in m_pts)
                if m_near[1] - best_m_ref > 0.025:
                    return False
                t2_pts = [
                    (_gen_of(e) or 0, pt)
                    for e in d["evals_audit"]
                    if (_gen_of(e) or 0) > 0
                    and (pt := _as_float(gval(e, "delta_pt_10d"))) is not None
                ]
                if t2_pts:
                    t2_best = max(pt for _, pt in t2_pts)
                    t2_near = min(t2_pts, key=lambda x: abs(x[0] - ev_gen))
                    if abs(t2_near[0] - ev_gen) <= 20 and (t2_best - t2_near[1]) > 3.5:
                        return False
                return True

            if len(pt10_all) >= 5:
                pt10_w3 = [
                    (pt10_all[i - 2] + pt10_all[i - 1] + pt10_all[i]) / 3.0
                    for i in range(2, len(pt10_all))
                ]
                ref_best_pt10 = max(pt10_w3)
                cur_w3_pt10 = pt10_w3[-1]
                pt10_drop = ref_best_pt10 - cur_pt10
                w3_pt10_drop = ref_best_pt10 - cur_w3_pt10
                if pt10_drop > 14.0 or w3_pt10_drop > 9.5:
                    red.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w3={cur_w3_pt10:+.2f}) "
                        f"vs best_w3={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w3_drop={w3_pt10_drop:.2f})"
                    )
                elif (pt10_drop > 10.5 or (w3_pt10_drop > 6.5 and pt10_drop > 5.0)) and (
                    not _pt10_yellow_ext_ok()
                ):
                    yellow.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w3={cur_w3_pt10:+.2f}) "
                        f"vs best_w3={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w3_drop={w3_pt10_drop:.2f})"
                    )
            elif len(pt10_all) >= 3:
                pt10_w2 = [0.5 * (pt10_all[i - 1] + pt10_all[i]) for i in range(1, len(pt10_all))]
                ref_best_pt10 = max(pt10_w2)
                cur_w2_pt10 = pt10_w2[-1]
                pt10_drop = ref_best_pt10 - cur_pt10
                w2_pt10_drop = ref_best_pt10 - cur_w2_pt10
                if pt10_drop > 14.0 or w2_pt10_drop > 10.5:
                    red.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w2={cur_w2_pt10:+.2f}) "
                        f"vs best_w2={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w2_drop={w2_pt10_drop:.2f})"
                    )
                elif (pt10_drop > 10.5 or (w2_pt10_drop > 7.5 and pt10_drop > 5.0)) and (
                    not _pt10_yellow_ext_ok()
                ):
                    yellow.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} (w2={cur_w2_pt10:+.2f}) "
                        f"vs best_w2={ref_best_pt10:+.2f}(drop={pt10_drop:.2f},w2_drop={w2_pt10_drop:.2f})"
                    )
            else:
                pt10_drop = best_pt10 - cur_pt10
                if pt10_drop > 11.0:
                    red.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} vs best={best_pt10:+.2f}"
                        f"(drop={pt10_drop:.2f})"
                    )
                elif pt10_drop > 8.0:
                    yellow.append(
                        f"EVAL_PT10D_REGRESSION: cur={cur_pt10:+.2f} vs best={best_pt10:+.2f}"
                        f"(drop={pt10_drop:.2f})"
                    )

    # --- 11. Per-phase critic health, regime bias split, CRN beta & gameplay strategy rates ---
    if lok:
        cev = _as_float(gval(lok, "critic_ev"))
        cev_e = _as_float(gval(lok, "critic_ev_east"))
        cev_s4 = _as_float(gval(lok, "critic_ev_s4"))
        cbias = _as_float(gval(lok, "critic_bias"))
        cbias_s4 = _as_float(gval(lok, "critic_bias_s4"))
        sp_bias = _as_float(gval(lok, "sp_critic_bias"))
        lg_bias = _as_float(gval(lok, "lg_critic_bias"))

        if cev is not None:
            if cev < 0.28:
                red.append(f"critic_ev={cev:.4f}(<0.28)")
            elif cev < 0.40:
                yellow.append(f"CRITIC_EV_LOW: critic_ev={cev:.4f}(<0.40)")
        if cev_e is not None and cev_e < 0.12:
            yellow.append(f"critic_ev_east={cev_e:.4f}(<0.12)")
        if cev_s4 is not None:
            if cev_s4 < 0.35:
                red.append(f"critic_ev_s4={cev_s4:.4f}(<0.35)")
            elif cev_s4 < 0.45:
                yellow.append(f"critic_ev_s4={cev_s4:.4f}(<0.45)")
        if cbias is not None:
            if abs(cbias) > 0.03:
                red.append(f"critic_bias={cbias:+.4f}(|bias|>0.03)")
            elif abs(cbias) > 0.015:
                yellow.append(f"critic_bias={cbias:+.4f}(|bias|>0.015)")
        if cbias_s4 is not None:
            if abs(cbias_s4) > 0.08:
                red.append(f"critic_bias_s4={cbias_s4:+.4f}(|bias|>0.08)")
            elif abs(cbias_s4) > 0.04:
                yellow.append(f"critic_bias_s4={cbias_s4:+.4f}(|bias|>0.04)")
        if sp_bias is not None and lg_bias is not None:
            rb_split = abs(sp_bias - lg_bias)
            if rb_split > 0.04:
                red.append(f"regime_critic_bias_split={rb_split:.4f}(>0.04)")
            elif rb_split > 0.025:
                yellow.append(f"regime_critic_bias_split={rb_split:.4f}(>0.025)")

        # CRN shrinkage beta OOB / NaN / collapse (crn_group > 1 OR crn_round_wall_key)
        crn_specs = (
            ("crn_beta_sp", ("crn_beta_sp", "crn_beta_sp1")),
            ("crn_beta_lg", ("crn_beta_lg", "crn_beta_lg1")),
            ("crn_beta_1", ("crn_beta_1",)),
            ("crn_beta_3", ("crn_beta_3",)),
        )
        crn_group_val = _as_int(gval(start, "crn_group"))
        if crn_group_val is None:
            crn_group_val = _as_int(gval(lok, "crn_group"))
        crn_active = bool(
            gval(start, "crn_round_wall_key")
            or gval(lok, "crn_round_wall_key")
            or (crn_group_val is not None and crn_group_val > 1)
        )
        crn_latest: dict[str, float | None] = {}
        for ck_lbl, ck_aliases in crn_specs:
            raw_b = gval(lok, *ck_aliases)
            if raw_b is not None:
                if _is_nonfinite_raw(raw_b):
                    red.append(f"CRN_BETA_OOB: {ck_lbl}={raw_b}(nonfinite)")
                else:
                    fb = _as_float(raw_b)
                    crn_latest[ck_lbl] = fb
                    if fb is not None and (fb < 0.0 or fb > 1.0):
                        red.append(f"CRN_BETA_OOB: {ck_lbl}={fb:.4f}(outside [0,1])")
            if crn_active:
                b_series = [v for r in ppo if (v := _as_float(gval(r, *ck_aliases))) is not None]
                if len(b_series) >= 5 and all(abs(x) <= 1e-9 for x in b_series[-5:]):
                    yellow.append(
                        f"CRN_BETA_COLLAPSE: {ck_lbl}=0.0 for >=5 consecutive gens while CRN active"
                    )
        if crn_latest:
            metrics["crn_beta_latest"] = crn_latest

        # Gameplay defense & Mahjong strategy rates (single de-duplicated opp-riichi check)
        opp_r_call = _as_float(gval(lok, "opp_riichi_call_take_rate", "cand_opp_riichi_call_rate"))
        if opp_r_call is None and ev_lat is not None:
            opp_r_call = _as_float(
                gval(ev_lat, "opp_riichi_call_take_rate", "cand_opp_riichi_call_rate")
            )
        if opp_r_call is not None:
            metrics["opp_riichi_call_take_rate"] = opp_r_call
            ref_opp_r = (
                _as_float(gval(ev_lat, "ref_opp_riichi_call_rate")) if ev_lat is not None else None
            )
            d_opp_r = (opp_r_call - ref_opp_r) if ref_opp_r is not None else None
            if d_opp_r is not None:
                metrics["opp_riichi_call_delta"] = d_opp_r
            if opp_r_call > 0.138 or (
                d_opp_r is not None and d_opp_r > 0.045 and opp_r_call > 0.125
            ):
                d_str = f",delta={d_opp_r:+.4f}" if d_opp_r is not None else ""
                red.append(f"opp_riichi_call_take_rate={opp_r_call:.4f}(>0.138{d_str})")
            elif opp_r_call > 0.122 or (
                d_opp_r is not None and d_opp_r > 0.036 and opp_r_call > 0.115
            ):
                d_str = f",delta={d_opp_r:+.4f}" if d_opp_r is not None else ""
                yellow.append(
                    f"OPP_RIICHI_CALL_HIGH: opp_riichi_call_take_rate={opp_r_call:.4f}(>0.122{d_str})"
                )

        # Critic CE step-jump & relative drift (catches GRP/label corruption like Gen-11 online 1D table).
        ce_pairs = [
            (g, v)
            for r in ppo
            if (g := _gen_of(r)) is not None
            and g >= 4
            and (v := _as_float(gval(r, "critic_ce_loss"))) is not None
        ]
        if len(ce_pairs) >= 2:
            cur_ce_g, cur_ce = ce_pairs[-1]
            prev_ce_g, prev_ce = ce_pairs[-2]
            ce_vals_only = [v for _, v in ce_pairs]
            min_ce = (
                min(
                    statistics.median(ce_vals_only[i - 4 : i + 1])
                    for i in range(4, len(ce_vals_only))
                )
                if len(ce_vals_only) >= 5
                else min(ce_vals_only)
            )
            cur_ce_smooth = (
                statistics.median(ce_vals_only[-3:]) if len(ce_vals_only) >= 3 else cur_ce
            )
            ce_step = cur_ce - prev_ce
            ce_above_min = cur_ce_smooth - min_ce
            metrics["critic_ce_diag"] = {
                "gen": cur_ce_g,
                "cur": cur_ce,
                "cur_med3": cur_ce_smooth,
                "min_post_warmup": min_ce,
                "step_delta": ce_step,
                "above_min": ce_above_min,
            }
            if cur_ce_g - prev_ce_g <= 2:
                if ce_step > 0.022:
                    red.append(
                        f"CRITIC_CE_STEP_JUMP: g{prev_ce_g}->g{cur_ce_g} {prev_ce:.4f}->{cur_ce:.4f} "
                        f"({ce_step:+.4f}>+0.022)"
                    )
                elif ce_step > 0.015:
                    yellow.append(
                        f"CRITIC_CE_STEP_JUMP: g{prev_ce_g}->g{cur_ce_g} {prev_ce:.4f}->{cur_ce:.4f} "
                        f"({ce_step:+.4f}>+0.015)"
                    )
            if ce_above_min > 0.045:
                red.append(
                    f"CRITIC_CE_JUMP: g{cur_ce_g} cur3={cur_ce_smooth:.4f} vs post-warmup min5={min_ce:.4f} "
                    f"({ce_above_min:+.4f}>+0.045)"
                )
            elif ce_above_min > 0.028:
                yellow.append(
                    f"CRITIC_CE_JUMP: g{cur_ce_g} cur3={cur_ce_smooth:.4f} vs post-warmup min5={min_ce:.4f} "
                    f"({ce_above_min:+.4f}>+0.028)"
                )

        # Critic South-4 & East EV drift vs Gen 4..15 baseline (catches late-game/endgame value degradation).
        if lat_gen is not None and lat_gen >= 20:
            for field, code, red_drop, yel_drop in (
                ("critic_ev_s4", "CRITIC_EV_S4_DRIFT", 0.055, 0.038),
                ("critic_ev_east", "CRITIC_EV_EAST_DRIFT", 0.060, 0.040),
            ):
                base_vals = [
                    v
                    for r in ppo
                    if (g := _gen_of(r)) is not None
                    and 4 <= g <= 15
                    and (v := _as_float(gval(r, field))) is not None
                ]
                recent_vals = [v for r in ppo[-5:] if (v := _as_float(gval(r, field))) is not None]
                if len(base_vals) >= 3 and recent_vals:
                    base_med = statistics.median(base_vals)
                    cur_med = statistics.median(recent_vals[-3:])
                    drop = base_med - cur_med
                    metrics[f"{field}_drift"] = {
                        "base_g4_15": base_med,
                        "cur_med3": cur_med,
                        "drop": drop,
                    }
                    if drop > red_drop:
                        red.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(-{drop:.4f}>-{red_drop:.3f})"
                        )
                    elif drop > yel_drop:
                        yellow.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(-{drop:.4f}>-{yel_drop:.3f})"
                        )

        # Rolling 10-gen critic S4 EV trend vs best 10-gen window (catches slow critic over-training).
        s4_vals = [v for r in ppo if (v := _as_float(gval(r, "critic_ev_s4"))) is not None]
        if len(s4_vals) >= 15:
            w10_s4 = [sum(s4_vals[i - 9 : i + 1]) / 10.0 for i in range(9, len(s4_vals))]
            best_w10_s4 = max(w10_s4)
            cur_w10_s4 = w10_s4[-1]
            s4_w10_drop = best_w10_s4 - cur_w10_s4
            metrics["critic_ev_s4_w10_trend"] = {
                "cur_w10": cur_w10_s4,
                "best_w10": best_w10_s4,
                "drop": s4_w10_drop,
            }
            if s4_w10_drop > 0.048:
                red.append(
                    f"CRITIC_EV_S4_TREND: w10={cur_w10_s4:.4f} vs best_w10={best_w10_s4:.4f} "
                    f"(-{s4_w10_drop:.4f}>-0.048)"
                )
            elif s4_w10_drop > 0.030:
                yellow.append(
                    f"CRITIC_EV_S4_TREND: w10={cur_w10_s4:.4f} vs best_w10={best_w10_s4:.4f} "
                    f"(-{s4_w10_drop:.4f}>-0.030)"
                )

        # Auxiliary belief head drift (b1_loss / b2a_loss vs Gen 4..15 median baseline).
        if lat_gen is not None and lat_gen >= 20:
            for field, code, red_rise, yel_rise in (
                ("b1_loss", "BELIEF_B1_DRIFT", 0.060, 0.030),
                ("b2a_loss", "BELIEF_B2A_DRIFT", 0.035, 0.015),
            ):
                b_base = [
                    v
                    for r in ppo
                    if (g := _gen_of(r)) is not None
                    and 4 <= g <= 15
                    and (v := _as_float(gval(r, field))) is not None
                ]
                b_rec = [v for r in ppo[-5:] if (v := _as_float(gval(r, field))) is not None]
                if len(b_base) >= 3 and b_rec:
                    base_med = statistics.median(b_base)
                    cur_med = statistics.median(b_rec[-3:])
                    rise = cur_med - base_med
                    metrics[f"{field}_drift"] = {
                        "base_g4_15": base_med,
                        "cur_med3": cur_med,
                        "rise": rise,
                    }
                    if rise > red_rise:
                        red.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(+{rise:.4f}>+{red_rise:.3f})"
                        )
                    elif rise > yel_rise:
                        yellow.append(
                            f"{code}: cur3={cur_med:.4f} vs base(g4..15)={base_med:.4f} "
                            f"(+{rise:.4f}>+{yel_rise:.3f})"
                        )

        # Silent generation throughput collapse (catches severe thermal throttle / NCCL stalls).
        if lat_gen is not None and lat_gen >= 15:
            ms_vals = [
                v for r in ppo if (v := _as_float(gval(r, "elapsed_ms"))) is not None and v > 0.0
            ]
            if len(ms_vals) >= 10:
                med5 = [statistics.median(ms_vals[i - 4 : i + 1]) for i in range(4, len(ms_vals))]
                best_ms = min(med5)
                cur3_ms = statistics.median(ms_vals[-3:])
                if best_ms > 0.0:
                    slowdown = cur3_ms / best_ms
                    metrics["throughput_slowdown"] = {
                        "cur3_ms": cur3_ms,
                        "best5_ms": best_ms,
                        "ratio": slowdown,
                    }
                    if slowdown > 2.0:
                        red.append(
                            f"THROUGHPUT_COLLAPSE: cur3={cur3_ms / 1000.0:.1f}s vs "
                            f"best5={best_ms / 1000.0:.1f}s ({slowdown:.2f}x>2.0x)"
                        )
                    elif slowdown > 1.5:
                        yellow.append(
                            f"THROUGHPUT_SLOWDOWN: cur3={cur3_ms / 1000.0:.1f}s vs "
                            f"best5={best_ms / 1000.0:.1f}s ({slowdown:.2f}x>1.5x)"
                        )

        fuuro = _as_float(
            gval(
                lok, "fuuro_rate", "sp_fuuro_rate", "cand_fuuro_rate", "cand_call_rate", "call_rate"
            )
        )
        if fuuro is None and ev_lat is not None:
            fuuro = _as_float(
                gval(ev_lat, "fuuro_rate", "cand_fuuro_rate", "cand_call_rate", "call_rate")
            )
        if fuuro is not None:
            if fuuro < 0.08 or fuuro > 0.65:
                red.append(f"FUURO_RATE_OOB: fuuro_rate={fuuro:.4f}(outside [0.08,0.65])")
            elif fuuro < 0.15 or fuuro > 0.55:
                yellow.append(f"FUURO_RATE_OOB: fuuro_rate={fuuro:.4f}(outside [0.15,0.55])")

        # Distinguish per-round riichi_rate (~0.18-0.22) from evaluator cand_riichi_rate
        # (rii_take / rii_opp per eligible riichi opportunity, ~0.35-0.65 on Tenhou Houou).
        riichi_round = _as_float(gval(lok, "riichi_rate", "sp_riichi_rate"))
        if riichi_round is None and ev_lat is not None:
            riichi_round = _as_float(gval(ev_lat, "riichi_rate"))
        riichi_opp = _as_float(gval(lok, "cand_riichi_rate"))
        if riichi_opp is None and ev_lat is not None:
            riichi_opp = _as_float(gval(ev_lat, "cand_riichi_rate"))
        if riichi_round is not None:
            if riichi_round < 0.06 or riichi_round > 0.45:
                red.append(f"RIICHI_RATE_OOB: riichi_rate={riichi_round:.4f}(outside [0.06,0.45])")
            elif riichi_round < 0.12 or riichi_round > 0.35:
                yellow.append(
                    f"RIICHI_RATE_OOB: riichi_rate={riichi_round:.4f}(outside [0.12,0.35])"
                )
        elif riichi_opp is not None:
            if riichi_opp < 0.15 or riichi_opp > 0.85:
                red.append(
                    f"RIICHI_OPP_RATE_OOB: cand_riichi_rate={riichi_opp:.4f}(outside [0.15,0.85])"
                )
            elif riichi_opp < 0.25 or riichi_opp > 0.72:
                yellow.append(
                    f"RIICHI_OPP_RATE_OOB: cand_riichi_rate={riichi_opp:.4f}(outside [0.25,0.72])"
                )

    # --- 12. Silent data / candidate drops ---
    cand_ovf_sum = sum(
        int(gval(r, "cand_cap_overflow_dec", "cand_cap_overflow", "overflows") or 0)
        for r in all_gens
    ) + sum(
        int(gval(r, "cand_cap_overflow_dec", "cand_cap_overflow", "overflows") or 0)
        for r in d["bc_chunks"]
    )
    metrics["cand_cap_overflow_dec_total"] = cand_ovf_sum
    if cand_ovf_sum > 0:
        red.append(f"cand_cap_overflow_dec={cand_ovf_sum}(>0)")

    cand_cap = _as_float(gval(start, "cand_cap"))
    if cand_cap is None:
        mb = _as_float(gval(start, "minibatch"))
        if mb is not None:
            cand_cap = max(mb * 12.0, 2048.0)
    max_cands = _as_float(gval(lok, "cand_cap_max_cands"))
    if (
        max_cands is not None
        and cand_cap is not None
        and cand_cap > 0.0
        and max_cands > 0.90 * cand_cap
    ):
        yellow.append(f"cand_cap_max_cands={int(max_cands)}/{int(cand_cap)}(>90%)")

    for prefix, recs in (
        ("chord", all_gens),
        ("val_bc", d["vals"]),
        ("bc", d["bc_chunks"] + ([d["bc_done"]] if d["bc_done"] else [])),
    ):
        sk_key = f"{prefix}_games_skipped"
        ok_key = f"{prefix}_games_completed"
        if prefix == "bc":
            skipped = sum(int(gval(r, sk_key, "games_skipped") or 0) for r in recs)
            completed = sum(int(gval(r, ok_key, "games_completed") or 0) for r in recs)
        else:
            skipped = sum(int(gval(r, sk_key) or 0) for r in recs)
            completed = sum(int(gval(r, ok_key) or 0) for r in recs)
        if completed > 0 and skipped > 0:
            total_g = skipped + completed
            rate = skipped / total_g
            metrics[f"{prefix}_games_skip_rate"] = rate
            if rate > 0.02:
                red.append(f"{sk_key}={skipped}/{total_g}({rate * 100:.2f}%>2%)")
            elif rate > 0.005:
                yellow.append(f"{sk_key}={skipped}/{total_g}({rate * 100:.2f}%>0.5%)")
        elif skipped > 50:
            yellow.append(f"{sk_key}={skipped}(>50,games_completed_missing)")

    # --- 13. Eval seed overfitting gap (dRk_val - dRk_audit) ---
    if d["evals"] and d["evals_audit"]:
        val_by_g = {g: e for e in d["evals"] if (g := _gen_of(e)) is not None}
        aud_by_g = {g: e for e in d["evals_audit"] if (g := _gen_of(e)) is not None}
        shared_gs = sorted(set(val_by_g) & set(aud_by_g))
        gaps: list[tuple[int, float, float]] = []
        for g in shared_gs:
            ev_v, ev_a = val_by_g[g], aud_by_g[g]
            rv = _as_float(ev_v.get("rank_delta"))
            ra = _as_float(ev_a.get("rank_delta"))
            sev = _eval_rank_se(ev_v)
            sea = _eval_rank_se(ev_a)
            if None not in (rv, ra, sev, sea):
                assert rv is not None and ra is not None and sev is not None and sea is not None
                se_gap = math.hypot(sev, sea)
                if se_gap > 1e-9:
                    gaps.append((g, rv - ra, se_gap))
        if gaps:
            g_last, gap_last, se_last = gaps[-1]
            metrics["eval_seed_gap_latest"] = {
                "gen": g_last,
                "gap": gap_last,
                "se_gap": se_last,
                "z": gap_last / se_last,
            }
            if gap_last < -Z_95_TWO_SIDED * se_last:
                yellow.append(
                    f"eval_seed_gap(g{g_last},dRk_val-dRk_audit={gap_last:+.4f}<-1.96*SE={se_last:.4f})"
                )
            if len(gaps) >= 3:
                last3 = gaps[-3:]
                mean_gap = sum(x[1] for x in last3) / len(last3)
                # tier1_anchor and tier2_audit reuse the SAME fixed wall blocks every gen,
                # so consecutive eval gaps are correlated on the same deals (cannot divide
                # SE by sqrt(3) as if independent). Use mean single-eval SE and require an
                # extreme genuine divergence (z < -3.0 and mean_gap < -0.10) for RED.
                se_pool = sum(x[2] for x in last3) / len(last3)
                z_pool = mean_gap / se_pool if se_pool > 1e-9 else 0.0
                metrics["eval_seed_gap_pool3_z"] = z_pool
                if z_pool < -3.0 and mean_gap < -0.10:
                    red.append(
                        f"eval_seed_overfit_pool3(mean_gap={mean_gap:+.4f},z={z_pool:+.2f}<-3.0)"
                    )
                elif z_pool < -2.0:
                    yellow.append(
                        f"eval_seed_overfit_pool3(mean_gap={mean_gap:+.4f},z={z_pool:+.2f}<-2.0)"
                    )

    # --- 14. Val BC health (ppo_val_bc) ---
    if d["vals"]:
        lv = d["vals"][-1]
        lv_gen = _gen_of(lv) or 0
        v0 = d["vals"][0] if (_gen_of(d["vals"][0]) == 0) else None
        base_vce = (
            (stage1_baselines or {}).get("val_ce")
            or (_as_float(v0.get("val_ce")) if v0 else None)
            or _as_float(start.get("stage1_val_ce"))
        )
        vce = _as_float(lv.get("val_ce"))
        if vce is not None:
            if base_vce is not None and lv_gen > 0:
                dce = vce - base_vce
                if lv_gen <= 25:
                    red_dce, yel_dce = 0.040, 0.025
                elif lv_gen <= 100:
                    red_dce, yel_dce = 0.100, 0.065
                elif lv_gen <= 260:
                    red_dce, yel_dce = 0.260, 0.180
                else:
                    # Deep Phase-C superhuman RL (9d+) legitimately sharpens away from
                    # ~7d human Houou moves in forward CE while val_top1 and anchor_kl
                    # guard directly against policy collapse.
                    red_dce, yel_dce = 0.450, 0.280
                if dce > red_dce:
                    red.append(
                        f"val_ce_drift={dce:+.4f}(val_ce={vce:.4f} vs base {base_vce:.4f},>+{red_dce:.3f})"
                    )
                elif dce > yel_dce:
                    yellow.append(
                        f"val_ce_drift={dce:+.4f}(val_ce={vce:.4f} vs base {base_vce:.4f},>+{yel_dce:.3f})"
                    )
            elif is_ppo and lv_gen > 260:
                # Resumed deep superhuman RL / Phase 5A / Phase 5B without Gen-0 val_bc:
                # guard both absolute collapse ceiling and intra-stage drift from first val_bc.
                stage_vce0 = _as_float(d["vals"][0].get("val_ce"))
                if vce > 0.90:
                    red.append(f"val_ce={vce:.4f}(>0.90)")
                elif stage_vce0 is not None and (vce - stage_vce0) > 0.12:
                    red.append(
                        f"val_ce_stage_drift={vce - stage_vce0:+.4f}(val_ce={vce:.4f} vs stage0 {stage_vce0:.4f},>+0.120)"
                    )
                elif vce > 0.78:
                    yellow.append(f"val_ce={vce:.4f}(>0.78)")
                elif stage_vce0 is not None and (vce - stage_vce0) > 0.06:
                    yellow.append(
                        f"val_ce_stage_drift={vce - stage_vce0:+.4f}(val_ce={vce:.4f} vs stage0 {stage_vce0:.4f},>+0.060)"
                    )
            else:
                if vce > 0.56:
                    red.append(f"val_ce={vce:.4f}(>0.56)")
                elif vce > 0.52:
                    yellow.append(f"val_ce={vce:.4f}(>0.52)")
        base_vtop1 = (
            (stage1_baselines or {}).get("val_top1")
            or (_as_float(v0.get("val_top1")) if v0 else None)
            or _as_float(start.get("stage1_val_top1"))
        )
        vtop1 = _as_float(lv.get("val_top1"))
        if vtop1 is not None and base_vtop1 is not None and lv_gen > 0:
            dtop1 = base_vtop1 - vtop1
            metrics["val_top1_drop"] = dtop1
            red_dt1 = 0.065 if (is_ppo and lv_gen > 500) else 0.045
            yel_dt1 = 0.035 if (is_ppo and lv_gen > 500) else 0.025
            if dtop1 > red_dt1:
                red.append(
                    f"VAL_TOP1_DROP: val_top1={vtop1:.4f} vs base={base_vtop1:.4f} "
                    f"(-{dtop1 * 100:.2f}%>-{red_dt1 * 100:.1f}%)"
                )
            elif dtop1 > yel_dt1:
                yellow.append(
                    f"VAL_TOP1_DROP: val_top1={vtop1:.4f} vs base={base_vtop1:.4f} "
                    f"(-{dtop1 * 100:.2f}%>-{yel_dt1 * 100:.1f}%)"
                )
        voc = _as_float(lv.get("val_overconf"))
        if voc is not None:
            voc_red = 0.140 if (is_ppo and lv_gen > 100) else 0.070
            voc_yel = 0.090 if (is_ppo and lv_gen > 100) else 0.045
            if abs(voc) > voc_red:
                red.append(f"val_overconf={voc:+.4f}(>{voc_red:.3f})")
            elif abs(voc) > voc_yel:
                yellow.append(f"val_overconf={voc:+.4f}(>{voc_yel:.3f})")
        vlstd = _as_float(lv.get("val_logit_std"))
        if vlstd is not None and vlstd > 4.6:
            red.append(f"val_logit_std={vlstd:.2f}(>4.6)")
        if lv_gen > 0:
            vvl = _as_float(lv.get("val_value_loss"))
            if vvl is not None and vvl > 1.13:
                red.append(f"val_value_loss={vvl:.4f}(>1.13)")
            pm = lv.get("val_p_mean")
            if (
                isinstance(pm, list)
                and len(pm) == 4
                and any(float(x) < 0.22 or float(x) > 0.28 for x in pm)
            ):
                red.append(f"val_p_mean={pm}(outside 0.22..0.28)")

    # --- 15. 4-Category win-masked entropy collapse & dual alpha rail-pinning (Stage-2 RL) ---
    if is_ppo and lok:
        win_prob = _as_float(gval(lok, "win_choice_prob", "ron_tsumo_prob"))
        metrics["win_choice_prob"] = win_prob
        if win_prob is not None:
            if win_prob < 0.988:
                red.append(f"WIN_CHOICE_PROB_COLLAPSE: win_choice_prob={win_prob:.5f}(<0.988)")
            elif win_prob < 0.992:
                yellow.append(f"WIN_CHOICE_PROB_LOW: win_choice_prob={win_prob:.5f}(<0.992)")

        # Empirically profiled late Phase-C / Phase-5 equilibrium: ent_call settles cleanly at
        # 0.0365..0.0390 with healthy val_call_f1=0.80..0.81 and call_rate=16.4..17.1%.
        ent_call_red = 0.018 if in_phase_c else 0.025
        ent_call_yel = 0.028 if in_phase_c else 0.045
        ent_specs = (
            (
                "ENT_DISC_COLLAPSE",
                ("ent_disc", "entropy_disc", "disc_entropy", "ent_cat_disc"),
                0.12,
                0.20,
            ),
            (
                "ENT_CALL_COLLAPSE",
                ("ent_call", "entropy_call", "call_entropy", "ent_cat_call"),
                ent_call_red,
                ent_call_yel,
            ),
            (
                "ENT_RIICHI_COLLAPSE",
                ("ent_riichi", "entropy_riichi", "riichi_entropy", "ent_cat_riichi"),
                0.08,
                0.15,
            ),
            (
                "ENT_KAN_COLLAPSE",
                ("ent_kan", "entropy_kan", "kan_entropy", "ent_cat_kan"),
                0.02,
                0.04,
            ),
        )
        ent_latest: dict[str, float | None] = {}
        for code, keys, red_thr, yel_thr in ent_specs:
            ev_val = _as_float(gval(lok, *keys))
            ent_latest[keys[0]] = ev_val
            if ev_val is not None:
                if ev_val < red_thr:
                    red.append(f"{code}: {keys[0]}={ev_val:.4f}(<{red_thr})")
                elif ev_val < yel_thr:
                    yellow.append(f"{code}: {keys[0]}={ev_val:.4f}(<{yel_thr})")
        metrics["entropy_4cat"] = ent_latest

        # --- 15b. Phase-5A VRPO Q-head stability & effectiveness guards (zero false negatives) ---
        vrpo_steps = _as_float(lok.get("vrpo_q_steps"))
        vrpo_blend = _as_float(lok.get("vrpo_blend"))
        vrpo_ql = _as_float(lok.get("vrpo_q_loss"))
        vrpo_gn = _as_float(lok.get("vrpo_q_grad_norm"))
        vrpo_adv_std = _as_float(lok.get("vrpo_adv_std"))
        if (vrpo_steps is not None and vrpo_steps > 0) or (
            vrpo_blend is not None and vrpo_blend > 0
        ):
            metrics["vrpo"] = {
                "q_loss": vrpo_ql,
                "q_grad_norm": vrpo_gn,
                "blend": vrpo_blend,
                "adv_std": vrpo_adv_std,
                "q_steps": vrpo_steps,
            }
            if (
                vrpo_ql is None
                or not math.isfinite(vrpo_ql)
                or vrpo_gn is None
                or not math.isfinite(vrpo_gn)
                or (vrpo_blend is not None and vrpo_blend > 0 and (vrpo_steps or 0.0) <= 0.0)
            ):
                red.append(
                    f"VRPO_Q_NONFINITE: q_loss={vrpo_ql} q_gn={vrpo_gn} q_steps={vrpo_steps}"
                )
            else:
                cce_cur = _as_float(lok.get("critic_ce_loss"))
                if vrpo_gn > 2.0 or (cce_cur is not None and vrpo_ql > cce_cur + 0.15):
                    red.append(
                        f"VRPO_Q_DIVERGENCE: q_loss={vrpo_ql:.4f} cCE={cce_cur} q_gn={vrpo_gn:.4f}"
                    )
                elif vrpo_blend is not None and vrpo_blend > 0 and vrpo_adv_std is not None and vrpo_adv_std < 0.01:
                    yellow.append(
                        f"VRPO_Q_DEAD_HEAD: vrpo_adv_std={vrpo_adv_std:.5f}(<0.01)"
                    )
                else:
                    vrpo_tail = [
                        g
                        for g in all_gens[-3:]
                        if g.get("vrpo_q_loss") is not None and g.get("critic_ce_loss") is not None
                    ]
                    if len(vrpo_tail) >= 3 and all(
                        float(g["vrpo_q_loss"]) > float(g["critic_ce_loss"]) + 0.015
                        for g in vrpo_tail
                    ):
                        yellow.append(
                            f"VRPO_Q_WORSE_THAN_CRITIC: 3-gen q_loss={vrpo_ql:.4f} > cCE={cce_cur:.4f}+0.015"
                        )

        # High-entropy overshoot (post-warmup g>=15) & adaptive alpha windup / loss-term dominance.
        if lat_gen is not None and lat_gen >= 15:
            ec = ent_latest.get("ent_call")
            er = ent_latest.get("ent_riichi")
            if ec is not None:
                if ec > 0.140:
                    red.append(f"ENT_CALL_OVERSHOOT: ent_call={ec:.4f}(>0.140)")
                elif ec > 0.128:
                    yellow.append(f"ENT_CALL_OVERSHOOT: ent_call={ec:.4f}(>0.128)")
            if er is not None:
                if er > 0.480:
                    red.append(f"ENT_RIICHI_OVERSHOOT: ent_riichi={er:.4f}(>0.480)")
                elif er > 0.450:
                    yellow.append(f"ENT_RIICHI_OVERSHOOT: ent_riichi={er:.4f}(>0.450)")

        alpha_latest: dict[str, float | None] = {}
        for code, a_keys, red_thr, yel_thr in (
            ("ENT_WINDUP_DISC", ("ent_alpha_disc", "alpha_disc"), 0.0050, 0.0025),
            ("ENT_WINDUP_CALL", ("ent_alpha_call", "alpha_call"), 0.0045, 0.0025),
            ("ENT_WINDUP_RIICHI", ("ent_alpha_riichi", "alpha_riichi"), 0.0070, 0.0035),
            ("ENT_WINDUP_KAN", ("ent_alpha_kan", "alpha_kan"), 0.0045, 0.0025),
        ):
            av = _as_float(gval(lok, *a_keys))
            alpha_latest[a_keys[0]] = av
            if av is not None:
                if av > red_thr:
                    red.append(f"{code}: {a_keys[0]}={av:.5f}(>{red_thr:.4f})")
                elif av > yel_thr:
                    yellow.append(f"{code}: {a_keys[0]}={av:.5f}(>{yel_thr:.4f})")
        metrics["ent_alpha_latest"] = alpha_latest

        ac_v = alpha_latest.get("ent_alpha_call")
        hc_v = ent_latest.get("ent_call")
        if ac_v is not None and hc_v is not None:
            term_c = ac_v * hc_v
            metrics["ent_term_call"] = term_c
            if term_c > 0.00055:
                red.append(f"ENT_TERM_DOMINANCE_CALL: aC*hC={term_c:.5f}(>0.00055)")
            elif term_c > 0.00030:
                yellow.append(f"ENT_TERM_DOMINANCE_CALL: aC*hC={term_c:.5f}(>0.00030)")

        ar_v = alpha_latest.get("ent_alpha_riichi")
        hr_v = ent_latest.get("ent_riichi")
        if ar_v is not None and hr_v is not None:
            term_r = ar_v * hr_v
            metrics["ent_term_riichi"] = term_r
            if term_r > 0.0030:
                red.append(f"ENT_TERM_DOMINANCE_RIICHI: aR*hR={term_r:.5f}(>0.0030)")
            elif term_r > 0.0016:
                yellow.append(f"ENT_TERM_DOMINANCE_RIICHI: aR*hR={term_r:.5f}(>0.0016)")

        if start.get("adaptive_entropy") is not False:
            pa_gens = _as_int(start.get("phase_a_gens")) or 150
            pb_gens = _as_int(start.get("phase_b_gens")) or 200
            for cat_idx, (alpha_lbl, alpha_keys) in enumerate(
                (
                    ("alpha_disc", ("alpha_disc", "ent_alpha_disc")),
                    ("alpha_call", ("alpha_call", "ent_alpha_call")),
                    ("alpha_riichi", ("alpha_riichi", "ent_alpha_riichi")),
                    ("alpha_kan", ("alpha_kan", "ent_alpha_kan")),
                )
            ):
                a_pairs = [
                    (_gen_of(r) or 0, v)
                    for r in ppo
                    if (v := _as_float(gval(r, *alpha_keys))) is not None
                ]
                if len(a_pairs) >= 5:
                    tail5 = a_pairs[-5:]
                    if all(v <= ENT_ALPHA_FLOOR * 1.05 for _, v in tail5):
                        yellow.append(
                            f"ENT_ALPHA_PINNED: {alpha_lbl} pinned at lower rail "
                            f"({tail5[-1][1]:.2e}, floor={ENT_ALPHA_FLOOR:.1e}) for >=5 gens"
                        )
                    elif all(
                        v >= _ent_alpha_cap_for_gen(cat_idx, g, pa_gens, pb_gens) * 0.98
                        for g, v in tail5
                    ):
                        cap_now = _ent_alpha_cap_for_gen(cat_idx, tail5[-1][0], pa_gens, pb_gens)
                        yellow.append(
                            f"ENT_ALPHA_PINNED: {alpha_lbl} pinned at upper rail "
                            f"({tail5[-1][1]:.4f}, cap={cap_now:.4f}) for >=5 gens"
                        )

    # --- 16. PFSP league pool concentration (Stage-2 RL) ---
    if is_ppo and d["pfsps"]:
        pfsp_gen, pfsp_rec = d["pfsps"][-1]
        max_w: float | None = None
        top_opp = ""
        entries = pfsp_rec.get("opponents") or pfsp_rec.get("pool") or pfsp_rec.get("entries")
        if isinstance(entries, list) and len(entries) >= 2:
            w_pairs: list[tuple[float, str]] = []
            for ent in entries:
                if isinstance(ent, dict):
                    wv = _as_float(
                        ent.get("weight")
                        if ent.get("weight") is not None
                        else (
                            ent.get("sample_prob")
                            if ent.get("sample_prob") is not None
                            else ent.get("prob")
                        )
                    )
                    if wv is not None:
                        w_pairs.append((wv, str(ent.get("name") or ent.get("opponent") or "?")))
            if len(w_pairs) >= 2:
                max_w, top_opp = max(w_pairs, key=lambda x: x[0])
        elif isinstance(pfsp_rec.get("weights"), dict) and len(pfsp_rec["weights"]) >= 2:
            w_pairs = [
                (wv, str(k))
                for k, v in pfsp_rec["weights"].items()
                if (wv := _as_float(v)) is not None
            ]
            if len(w_pairs) >= 2:
                max_w, top_opp = max(w_pairs, key=lambda x: x[0])
        if max_w is None:
            max_w = _as_float(gval(pfsp_rec, "max_weight", "max_opponent_weight"))
            top_opp = str(pfsp_rec.get("top_opponent") or "")
        metrics["pfsp_max_weight"] = max_w
        if max_w is not None and max_w > 0.85:
            yellow.append(
                f"PFSP_POOL_COLLAPSE: g{pfsp_gen} max_weight={max_w:.3f}(>0.85"
                + (f", top={top_opp}" if top_opp else "")
                + ")"
            )

    # --- 17. Multi-gen RL slow-creep & strength plateau detectors (Stage-2 RL) ---
    if is_ppo and ppo:
        kl_series = [
            v
            for r in ppo
            if (v := _as_float(gval(r, "anchor_kl_rev", "exact_anchor_kl"))) is not None
        ]
        kl_rises = _count_tail_rises(kl_series)
        kl_creep_floor = 0.045 if in_phase_a else (0.070 if in_phase_b else 0.095)
        if kl_rises >= 6 and kl_series[-1] > kl_creep_floor:
            yellow.append(
                f"TREND_RL_ANCHOR_KL_CREEP: anchor_kl_rev rose {kl_rises} straight gens (cur={kl_series[-1]:.5f})"
            )

        cev_series = [v for r in ppo if (v := _as_float(gval(r, "critic_ev"))) is not None]
        cev_drops = _count_tail_drops(cev_series)
        if cev_drops >= 5:
            yellow.append(
                f"TREND_RL_CRITIC_EV_FALL: critic_ev fell {cev_drops} straight gens (cur={cev_series[-1]:.4f})"
            )

        dhj_eval_series = [
            dh for e in nonzero_evals if (dh := _extract_combat_deltas(e)[1]) is not None
        ]
        dhj_ppo_series = [
            v
            for r in ppo
            if (v := _as_float(gval(r, "dHoujuu", "delta_houjuu_per_game", "sp_houjuu_rate")))
            is not None
        ]
        dhj_series = dhj_eval_series if len(dhj_eval_series) >= 6 else dhj_ppo_series
        dhj_rises = _count_tail_rises(dhj_series)
        if dhj_rises >= 5:
            yellow.append(
                f"TREND_RL_HOUJUU_CREEP: houjuu rose {dhj_rises} straight points (cur={dhj_series[-1]:+.4f})"
            )

        w2d_series = [v for r in d["wdiags"] if (v := _as_float(gval(r, "w2d_rms"))) is not None]
        if len(w2d_series) < 6:
            w2d_series = [v for r in ppo if (v := _as_float(gval(r, "w2d_rms"))) is not None]
        w2d_rises = _count_tail_rises(w2d_series)
        if w2d_rises >= 5:
            yellow.append(
                f"TREND_RL_W2D_RMS_CREEP: w2d_rms rose {w2d_rises} straight gens (cur={w2d_series[-1]:.5f})"
            )

        # Plateau: >= 60 gens without a new best strength signal (anchor OR Mortal-v4 OR promotion)
        best_pt10_val: float | None = None
        last_progress_gen: int | None = None
        for e in nonzero_evals:
            eg = _gen_of(e)
            ptv = _as_float(gval(e, "delta_pt_10d"))
            if (
                eg is not None
                and ptv is not None
                and (best_pt10_val is None or ptv > best_pt10_val)
            ):
                best_pt10_val = ptv
                last_progress_gen = max(last_progress_gen or eg, eg)
            if eg is not None and bool(e.get("promoted") or e.get("is_best")):
                last_progress_gen = max(last_progress_gen or eg, eg)
        best_m_prog_rk: float | None = None
        best_m_prog_dstar: float | None = None
        for me in d["mortal_evals"]:
            mg = _gen_of(me)
            if mg is None or mg <= 0:
                continue
            mrk = _as_float(me.get("mean_rank"))
            mds = _as_float(me.get("stable_rank_phoenix"))
            if mrk is not None and (best_m_prog_rk is None or mrk < best_m_prog_rk):
                best_m_prog_rk = mrk
                last_progress_gen = max(last_progress_gen or mg, mg)
            if mds is not None and (best_m_prog_dstar is None or mds > best_m_prog_dstar):
                best_m_prog_dstar = mds
                last_progress_gen = max(last_progress_gen or mg, mg)
        for r in ppo:
            rg = _gen_of(r)
            if rg is not None and bool(r.get("promoted") or r.get("is_best")):
                last_progress_gen = max(last_progress_gen or rg, rg)
        if last_progress_gen is not None and lat_gen is not None:
            gens_since = lat_gen - last_progress_gen
            metrics["rl_gens_since_best_pt10d"] = gens_since
            if gens_since >= 60:
                yellow.append(
                    f"PLATEAU_RL_STRENGTH: {gens_since} gens since last best strength milestone "
                    f"(best_gen={last_progress_gen}, cur_gen={lat_gen})"
                )

    # --- 18. External held-out Mortal-v4 gauntlet strength & style alerts (Stage-2 RL) ---
    if is_ppo and d["mortal_evals"]:
        m_list = d["mortal_evals"]
        m_lat = m_list[-1]
        m_gen = _gen_of(m_lat) or 0
        m_rk = _as_float(m_lat.get("mean_rank"))
        m_dstar = _as_float(m_lat.get("stable_rank_phoenix"))
        m_p4 = _as_float(m_lat.get("p4"))
        m_agari = _as_float(m_lat.get("agari_rate"))
        m_riichi = _as_float(m_lat.get("riichi_rate"))
        m_fuuro = _as_float(m_lat.get("fuuro_rate"))
        m_hj = _as_float(m_lat.get("houjuu_rate"))
        m_cons = _as_int(m_lat.get("score_conservation_errors"))
        m_xchk = m_lat.get("stat_rank_cross_check_passed")
        m_rks = [
            (_gen_of(e) or 0, rk)
            for e in m_list
            if (rk := _as_float(e.get("mean_rank"))) is not None
        ]
        best_m_gen, best_m_rk = min(m_rks, key=lambda x: x[1]) if m_rks else (None, None)
        g0_m_rk = next((rk for g, rk in m_rks if g == 0), None)
        non_g0_m = [(g, rk) for g, rk in m_rks if g > 0]
        m2_means = [
            (non_g0_m[i][0], 0.5 * (non_g0_m[i - 1][1] + non_g0_m[i][1]))
            for i in range(1, len(non_g0_m))
        ]
        m3_means = [
            (non_g0_m[i][0], (non_g0_m[i - 2][1] + non_g0_m[i - 1][1] + non_g0_m[i][1]) / 3.0)
            for i in range(2, len(non_g0_m))
        ]
        ref_best_gen, ref_best_rk = (
            min(m2_means, key=lambda x: x[1]) if m2_means else (best_m_gen, best_m_rk)
        )
        metrics["mortal_eval_latest"] = {
            "gen": m_gen,
            "mean_rank": m_rk,
            "best_gen": best_m_gen,
            "best_mean_rank": best_m_rk,
            "best_w2_gen": ref_best_gen,
            "best_w2_mean_rank": ref_best_rk,
            "stable_rank_phoenix": m_dstar,
            "p4": m_p4,
            "agari_rate": m_agari,
            "riichi_rate": m_riichi,
            "fuuro_rate": m_fuuro,
            "houjuu_rate": m_hj,
        }
        if m_cons is not None and m_cons > 0:
            red.append(f"MORTAL_SCORE_CONSERVATION: g{m_gen} errors={m_cons}(>0)")
        if m_xchk is False:
            red.append(f"MORTAL_CROSS_CHECK_FAIL: g{m_gen} stat_rank_cross_check_passed=false")
        # Statistically sound regression checks (N=2048 -> SE~0.021; use 2-eval rolling peak
        # to eliminate single-point winner's curse while catching true strength collapse).
        if m_rk is not None and ref_best_rk is not None and m_gen >= 30:
            rk_drop = m_rk - ref_best_rk
            if rk_drop >= 0.060:
                red.append(
                    f"MORTAL_RANK_REGRESSION: g{m_gen} rk={m_rk:.4f} vs best_w2(g{ref_best_gen})={ref_best_rk:.4f} "
                    f"(+{rk_drop:.4f}>=+0.060)"
                )
            elif rk_drop >= 0.042:
                yellow.append(
                    f"MORTAL_RANK_DIP: g{m_gen} rk={m_rk:.4f} vs best_w2(g{ref_best_gen})={ref_best_rk:.4f} "
                    f"(+{rk_drop:.4f}>=+0.042)"
                )
        if len(m2_means) >= 3 and m_rk is not None and ref_best_rk is not None and m_gen >= 40:
            cur_m2 = m2_means[-1][1]
            m2_drop = cur_m2 - ref_best_rk
            if m2_drop >= 0.045:
                red.append(
                    f"MORTAL_RANK_REGRESSION_SUSTAINED: g{m_gen} w2={cur_m2:.4f} vs "
                    f"best_w2(g{ref_best_gen})={ref_best_rk:.4f} (+{m2_drop:.4f}>=+0.045)"
                )
            elif m2_drop >= 0.033 and (m_rk - ref_best_rk) >= 0.030:
                yellow.append(
                    f"MORTAL_RANK_REGRESSION_SUSTAINED: g{m_gen} w2={cur_m2:.4f} vs "
                    f"best_w2(g{ref_best_gen})={ref_best_rk:.4f} (+{m2_drop:.4f}>=+0.033)"
                )
        if len(m3_means) >= 3 and m_gen >= 50:
            cur_m3 = m3_means[-1][1]
            best_m3_g, best_m3 = min(m3_means, key=lambda x: x[1])
            m3_drop = cur_m3 - best_m3
            if m3_drop >= 0.035:
                red.append(
                    f"MORTAL_RANK_TREND_REGRESSION: g{m_gen} w3={cur_m3:.4f} vs "
                    f"best_w3(g{best_m3_g})={best_m3:.4f} (+{m3_drop:.4f}>=+0.035)"
                )
            elif m3_drop >= 0.025:
                yellow.append(
                    f"MORTAL_RANK_TREND_REGRESSION: g{m_gen} w3={cur_m3:.4f} vs "
                    f"best_w3(g{best_m3_g})={best_m3:.4f} (+{m3_drop:.4f}>=+0.025)"
                )
        if (
            m_gen >= 60
            and m_rk is not None
            and g0_m_rk is not None
            and ref_best_rk is not None
            and len(m2_means) >= 2
        ):
            best_gain = g0_m_rk - ref_best_rk
            cur_m2 = m2_means[-1][1]
            if best_gain >= 0.040 and cur_m2 >= g0_m_rk - 0.030 and m_rk >= g0_m_rk - 0.025:
                red.append(
                    f"MORTAL_GAIN_COLLAPSE: g{m_gen} rk={m_rk:.4f} (w2={cur_m2:.4f}) "
                    f"eroded back toward bc0={g0_m_rk:.4f} from best_w2={ref_best_rk:.4f}"
                )
        if m_rk is not None and g0_m_rk is not None and m_gen >= 50:
            # Phase-5 fresh runs starting from a strong Stage-2 checkpoint (g0 < 2.45)
            # tolerate Monte Carlo draw noise (+0.045) instead of the BC-anchor +0.005 bar.
            m_bc_margin = 0.045 if g0_m_rk < 2.45 else 0.005
            if m_rk > g0_m_rk + m_bc_margin:
                red.append(
                    f"MORTAL_WORSE_THAN_BC: g{m_gen} rk={m_rk:.4f} > bc0={g0_m_rk:.4f} (+{m_rk - g0_m_rk:.4f})"
                )
        # Over-folding / passive turtling detector on held-out Mortal-v4 gauntlet.
        # High-lambda Houou pro play naturally sits around riichi 18.3%-19.5%, agari 21.5%-22.2%;
        # flag genuine passive turtling below 21.0% agari or 17.5% riichi.
        if m_gen >= 30:

            def _is_mortal_passive(rec: dict[str, Any]) -> bool:
                # Calibrated against Miai C (agari=0.208, riichi=0.173) and Epsilon-Prism
                # (agari=0.201, riichi=0.169) so SOTA disciplined riichi rates never false-RED.
                ag = _as_float(rec.get("agari_rate"))
                ri = _as_float(rec.get("riichi_rate"))
                return (ag is not None and ag < 0.209) or (ri is not None and ri < 0.162)

            if (
                len(m_list) >= 2
                and _is_mortal_passive(m_list[-1])
                and _is_mortal_passive(m_list[-2])
                and m_rk is not None
                and ref_best_rk is not None
                and m_rk > ref_best_rk + 0.030
                and m_rk > 2.445
            ):
                red.append(
                    f"MORTAL_TURTLE_OVERFOLD: g{m_gen} 2 straight passive evals "
                    f"(agari={fmt(m_agari, '.4f')},riichi={fmt(m_riichi, '.4f')},rk={m_rk:.4f})"
                )
            elif (m_agari is not None and m_agari < 0.204) or (
                m_riichi is not None and m_riichi < 0.162
            ):
                yellow.append(
                    f"MORTAL_PASSIVE_DIP: g{m_gen} agari={fmt(m_agari, '.4f')},riichi={fmt(m_riichi, '.4f')}"
                )
        if m_gen >= 20 and m_fuuro is not None:
            # SOTA Miai C (35.2%) & Epsilon-Prism (35.5%) sit in 0.34-0.36; alert only on
            # genuine runaway open-hand call spam.
            if m_fuuro > 0.390:
                red.append(f"MORTAL_FUURO_HIGH: g{m_gen} fuuro_rate={m_fuuro:.4f}(>0.390)")
            elif m_fuuro > 0.370:
                yellow.append(f"MORTAL_FUURO_HIGH: g{m_gen} fuuro_rate={m_fuuro:.4f}(>0.370)")
        if m_gen >= 40 and m_p4 is not None:
            if m_p4 > 0.268:
                red.append(f"MORTAL_P4_HIGH: g{m_gen} p4={m_p4:.4f}(>0.268)")
            elif m_p4 > 0.258:
                yellow.append(f"MORTAL_P4_HIGH: g{m_gen} p4={m_p4:.4f}(>0.258)")
        if m_gen >= 40 and m_hj is not None:
            if m_hj > 0.140:
                red.append(f"MORTAL_HOUJUU_HIGH: g{m_gen} houjuu_rate={m_hj:.4f}(>0.140)")
            elif m_hj > 0.134:
                yellow.append(f"MORTAL_HOUJUU_HIGH: g{m_gen} houjuu_rate={m_hj:.4f}(>0.134)")

    # --- 19. Systemic yellow-storm escalation (Stage-2 RL; excludes non-training provenance warnings) ---
    train_yellow = [y for y in yellow if not y.startswith("provenance_")]
    if is_ppo and len(train_yellow) >= 6:
        red.append(f"YELLOW_STORM: {len(train_yellow)} concurrent training YELLOW alerts (>=6)")

    # League summary with dynamic null
    rk_null, rk_null_src = _dynamic_league_rk_null(d, ppo)
    metrics["league_rk_null"] = rk_null
    metrics["league_rk_null_source"] = rk_null_src

    verdict = "RED" if red else ("YELLOW" if yellow else "HEALTHY")
    return {
        "verdict": verdict,
        "red_count": len(red),
        "yellow_count": len(yellow),
        "red": red,
        "yellow": yellow,
        "metrics": metrics,
        "parsed_summary": {
            "gens": len(all_gens),
            "evals_anchor": len(d["evals"]),
            "evals_audit": len(d["evals_audit"]),
            "evals_prev_best": len(d["evals_prev_best"]),
            "eval_v71s": len(d["eval_v71s"]),
            "mortal_evals": len(d["mortal_evals"]),
            "vals": len(d["vals"]),
            "wdiags": len(d["wdiags"]),
            "bc_chunks": len(d["bc_chunks"]),
            "bc_vals": len(d["bc_vals"]),
        },
    }


def _make_gate_result(gate: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"pass": 0, "warn": 0, "fail": 0, "missing": 0}
    rows: list[list[str]] = [["Category", "Metric", "Value", "Target", "Status", "Detail"]]
    for chk in checks:
        st = chk["status"]
        counts[st.lower()] = counts.get(st.lower(), 0) + 1
        rows.append(
            [
                str(chk["category"]),
                str(chk["metric"]),
                str(chk["value_str"]),
                str(chk["target"]),
                str(st),
                str(chk["detail"]),
            ]
        )
    if counts["fail"] > 0:
        status = "FAIL"
        passed = False
    elif counts["missing"] > 0 and counts["pass"] == 0:
        status = "INCOMPLETE"
        passed = False
    else:
        status = "PASS" if counts["missing"] == 0 else "PARTIAL_PASS"
        passed = counts["fail"] == 0 and counts["missing"] == 0
    return {
        "gate": gate,
        "passed": passed,
        "status": status,
        "summary": counts,
        "checks": checks,
        "table_rows": rows,
    }


def _chk(
    category: str,
    metric: str,
    val: Any,
    target: str,
    *,
    pass_cond: bool | None,
    fail_cond: bool | None = None,
    spec: str = ".4f",
    detail: str = "",
) -> dict[str, Any]:
    if val is None or pass_cond is None:
        return {
            "category": category,
            "metric": metric,
            "value": val,
            "value_str": "missing",
            "target": target,
            "status": "MISSING",
            "detail": detail or "metric not present in log/report",
        }
    vstr = (
        fmt(val, spec) if isinstance(val, (int, float)) and not isinstance(val, bool) else str(val)
    )
    if fail_cond is True:
        st = "FAIL"
    elif pass_cond:
        st = "PASS"
    elif fail_cond is False:
        st = "WARN"
    else:
        st = "FAIL"
    return {
        "category": category,
        "metric": metric,
        "value": val,
        "value_str": vstr,
        "target": target,
        "status": st,
        "detail": detail,
    }


def _load_json_or_last_jsonl(obj: str | Path | dict[str, Any] | None) -> dict[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    p = Path(obj)
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    last_rec: dict[str, Any] | None = None
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        with contextlib.suppress(json.JSONDecodeError):
            rec = json.loads(s)
            if isinstance(rec, dict):
                last_rec = rec
    return last_rec


def evaluate_gate_a(log_path: str | Path) -> dict[str, Any]:
    """Evaluate Gate A: Stage 1 BC 50k-Step Smoke Test (extract_Wave2D.md §3.1)."""
    d = parse_log(log_path)
    vals = d["bc_vals"] or d["vals"]
    chunks = d["bc_chunks"]
    done = d["bc_done"] or {}
    lv = vals[-1] if vals else done
    checks: list[dict[str, Any]] = []

    nf = sum(int(gval(r, "nonfinite_skips", "skips") or 0) for r in chunks)
    if done and gval(done, "nonfinite_skips", "skips") is not None:
        nf = max(nf, int(gval(done, "nonfinite_skips", "skips")))
    if lv and gval(lv, "nonfinite_skips", "skips") is not None:
        nf = max(nf, int(gval(lv, "nonfinite_skips", "skips")))
    checks.append(
        _chk(
            "Numerical",
            "nonfinite_skips",
            nf,
            "== 0",
            pass_cond=(nf == 0),
            fail_cond=(nf > 0),
            spec=".0f",
        )
    )

    gclip = agg(chunks[-10:], "grad_clip_frac") if chunks else _as_float(gval(lv, "grad_clip_frac"))
    checks.append(
        _chk(
            "Numerical",
            "grad_clip_frac",
            gclip,
            "< 0.05 (fail >= 0.15)",
            pass_cond=(gclip < 0.05) if gclip is not None else None,
            fail_cond=(gclip >= 0.15) if gclip is not None else None,
        )
    )

    # Monotonic loss & 25k -> 50k val_ce drop
    vce_series = [
        (_step_of(v), _as_float(v.get("val_ce")))
        for v in vals
        if _as_float(v.get("val_ce")) is not None
    ]
    mono_ok: bool | None = None
    if len(vce_series) >= 3:
        tail_vals = [x[1] for x in vce_series if x[1] is not None]
        mono_ok = all(tail_vals[i + 1] <= tail_vals[i] + 1e-4 for i in range(len(tail_vals) - 1))
    checks.append(
        _chk(
            "Numerical",
            "val_ce_monotonic",
            mono_ok,
            "strictly non-increasing across evals",
            pass_cond=mono_ok,
            fail_cond=(mono_ok is False),
        )
    )

    vce = _as_float(gval(lv, "val_ce"))
    checks.append(
        _chk(
            "Policy CE",
            "val_ce",
            vce,
            "<= 0.62 (fail > 0.68)",
            pass_cond=(vce <= 0.62) if vce is not None else None,
            fail_cond=(vce > 0.68) if vce is not None else None,
        )
    )

    ce_drop: float | None = None
    if len(vce_series) >= 2:
        mid_idx = len(vce_series) // 2 - 1 if len(vce_series) >= 3 else 0
        c_mid = vce_series[mid_idx][1]
        c_end = vce_series[-1][1]
        if c_mid is not None and c_end is not None:
            ce_drop = c_mid - c_end
    checks.append(
        _chk(
            "Policy CE",
            "val_ce_drop_25k_to_50k",
            ce_drop,
            ">= 0.025 (fail < 0.010)",
            pass_cond=(ce_drop >= 0.025) if ce_drop is not None else None,
            fail_cond=(ce_drop < 0.010) if ce_drop is not None else None,
        )
    )

    top1 = _as_float(gval(lv, "val_top1"))
    dtop1 = _as_float(gval(lv, "val_discard_top1"))
    checks.append(
        _chk(
            "Policy Acc",
            "val_top1",
            top1,
            ">= 0.780 (fail < 0.750)",
            pass_cond=(top1 >= 0.780) if top1 is not None else None,
            fail_cond=(top1 < 0.750) if top1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Policy Acc",
            "val_discard_top1",
            dtop1,
            ">= 0.720 (fail < 0.690)",
            pass_cond=(dtop1 >= 0.720) if dtop1 is not None else None,
            fail_cond=(dtop1 < 0.690) if dtop1 is not None else None,
        )
    )

    cf1 = _as_float(gval(lv, "val_call_f1"))
    rf1 = _as_float(gval(lv, "val_riichi_f1"))
    checks.append(
        _chk(
            "Tactical F1",
            "val_call_f1",
            cf1,
            ">= 0.62 (fail < 0.52)",
            pass_cond=(cf1 >= 0.62) if cf1 is not None else None,
            fail_cond=(cf1 < 0.52) if cf1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_f1",
            rf1,
            ">= 0.80 (fail < 0.72)",
            pass_cond=(rf1 >= 0.80) if rf1 is not None else None,
            fail_cond=(rf1 < 0.72) if rf1 is not None else None,
        )
    )

    lstd = _as_float(gval(lv, "val_logit_std"))
    oc = _as_float(gval(lv, "val_overconf"))
    max_logit = _as_float(gval(lv, "val_logit_max_abs", "val_max_abs_logit", "max_abs_logit"))
    checks.append(
        _chk(
            "Calibration",
            "val_logit_std",
            lstd,
            "[1.8, 4.2] (fail > 4.6)",
            pass_cond=(1.8 <= lstd <= 4.2) if lstd is not None else None,
            fail_cond=(lstd > 4.6) if lstd is not None else None,
            spec=".3f",
        )
    )
    checks.append(
        _chk(
            "Calibration",
            "abs(val_overconf)",
            abs(oc) if oc is not None else None,
            "<= 0.035 (fail > 0.06)",
            pass_cond=(abs(oc) <= 0.035) if oc is not None else None,
            fail_cond=(abs(oc) > 0.06) if oc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Calibration",
            "max_abs_logit",
            max_logit,
            "<= 18.0 (fail > 18.001)",
            pass_cond=(max_logit <= 18.0) if max_logit is not None else None,
            fail_cond=(max_logit > 18.001) if max_logit is not None else None,
            spec=".3f",
        )
    )

    g1m = _extract_g1_metrics(lv)
    checks.append(
        _chk(
            "G1 Health",
            "g1_dead_heads",
            g1m["dead_heads"],
            "== 0",
            pass_cond=(g1m["dead_heads"] == 0) if g1m["dead_heads"] is not None else None,
            fail_cond=(g1m["dead_heads"] > 0) if g1m["dead_heads"] is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "G1 Health",
            "g1_min_head_std",
            g1m["min_head_std"],
            "> 0.02 (fail < 0.01)",
            pass_cond=(g1m["min_head_std"] > 0.02) if g1m["min_head_std"] is not None else None,
            fail_cond=(g1m["min_head_std"] < 0.01) if g1m["min_head_std"] is not None else None,
        )
    )

    b1_first = (
        _as_float(gval(vals[0], "val_b1_loss", "b1_loss", "b1_ownership_nll", "val_b1_nll"))
        if vals
        else None
    )
    b1_last = _as_float(gval(lv, "val_b1_loss", "b1_loss", "b1_ownership_nll", "val_b1_nll"))
    b1_drop_pct = (
        ((b1_first - b1_last) / b1_first * 100.0)
        if (b1_first and b1_last is not None and b1_first > 0)
        else None
    )
    checks.append(
        _chk(
            "Belief Heads",
            "b1_nll_drop_pct",
            b1_drop_pct,
            ">= 8.0%",
            pass_cond=(b1_drop_pct >= 8.0) if b1_drop_pct is not None else None,
            fail_cond=(b1_drop_pct <= 0.0) if b1_drop_pct is not None else None,
            spec=".2f",
        )
    )
    b2_auc = _as_float(gval(lv, "b2_tenpai_auroc", "val_b2_tenpai_auroc"))
    b3_ev = _as_float(gval(lv, "b3_hlgauss_ev", "val_b3_hlgauss_ev"))
    checks.append(
        _chk(
            "Belief Heads",
            "b2_tenpai_auroc",
            b2_auc,
            ">= 0.80 (fail < 0.72)",
            pass_cond=(b2_auc >= 0.80) if b2_auc is not None else None,
            fail_cond=(b2_auc < 0.72) if b2_auc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Belief Heads",
            "b3_hlgauss_ev",
            b3_ev,
            ">= 0.15",
            pass_cond=(b3_ev >= 0.15) if b3_ev is not None else None,
            fail_cond=(b3_ev <= 0.0) if b3_ev is not None else None,
        )
    )

    vloss = _as_float(gval(lv, "val_value_loss"))
    brier = _as_float(gval(lv, "val_brier"))
    p_mean = gval(lv, "val_p_mean")
    p_ok: bool | None = None
    p_fail: bool | None = None
    if isinstance(p_mean, list) and len(p_mean) == 4:
        pf = [float(x) for x in p_mean]
        p_ok = all(0.22 <= x <= 0.28 for x in pf)
        p_fail = any(x < 0.21 or x > 0.29 for x in pf)
    checks.append(
        _chk(
            "Critic",
            "val_value_loss",
            vloss,
            "<= 1.22 (fail > 1.30)",
            pass_cond=(vloss <= 1.22) if vloss is not None else None,
            fail_cond=(vloss > 1.30) if vloss is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic",
            "val_p_mean",
            p_mean,
            "each in [0.22, 0.28] (fail outside [0.21, 0.29])",
            pass_cond=p_ok,
            fail_cond=p_fail,
        )
    )
    checks.append(
        _chk(
            "Critic",
            "val_brier",
            brier,
            "<= 0.64",
            pass_cond=(brier <= 0.64) if brier is not None else None,
            fail_cond=(brier > 0.68) if brier is not None else None,
        )
    )

    ep0 = _as_float(gval(lv, "ep0_pre_opt_kl", "ep0_init_kl"))
    checks.append(
        _chk(
            "Exactness",
            "ep0_init_kl",
            ep0,
            "< 1e-6 (fail >= 1e-5)",
            pass_cond=(ep0 < 1e-6) if ep0 is not None else None,
            fail_cond=(ep0 >= 1e-5) if ep0 is not None else None,
            spec=".2e",
        )
    )

    return _make_gate_result("A", checks)


def evaluate_gate_b(
    val_json: str | Path | dict[str, Any] | None,
    gauntlet_json: str | Path | dict[str, Any] | None,
    legacy_json: str | Path | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Gate B: Stage 1 -> Stage 2 Handoff Gate (extract_Wave2D.md §3.2)."""
    v = _load_json_or_last_jsonl(val_json) or {}
    g = _load_json_or_last_jsonl(gauntlet_json) or {}
    leg = _load_json_or_last_jsonl(legacy_json) or {}
    checks: list[dict[str, Any]] = []

    vce = _as_float(gval(v, "val_ce"))
    top1 = _as_float(gval(v, "val_top1"))
    dtop1 = _as_float(gval(v, "val_discard_top1"))
    checks.append(
        _chk(
            "Holdout Policy",
            "val_ce",
            vce,
            "<= 0.465 (fail > 0.490)",
            pass_cond=(vce <= 0.465) if vce is not None else None,
            fail_cond=(vce > 0.490) if vce is not None else None,
        )
    )
    checks.append(
        _chk(
            "Holdout Policy",
            "val_top1",
            top1,
            ">= 0.830 (fail < 0.815)",
            pass_cond=(top1 >= 0.830) if top1 is not None else None,
            fail_cond=(top1 < 0.815) if top1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Holdout Policy",
            "val_discard_top1",
            dtop1,
            ">= 0.785",
            pass_cond=(dtop1 >= 0.785) if dtop1 is not None else None,
            fail_cond=(dtop1 < 0.765) if dtop1 is not None else None,
        )
    )

    cf1 = _as_float(gval(v, "val_call_f1"))
    rf1 = _as_float(gval(v, "val_riichi_f1"))
    rprec = _as_float(gval(v, "val_riichi_prec"))
    rrec = _as_float(gval(v, "val_riichi_rec"))
    checks.append(
        _chk(
            "Tactical F1",
            "val_call_f1",
            cf1,
            ">= 0.74 (fail < 0.70)",
            pass_cond=(cf1 >= 0.74) if cf1 is not None else None,
            fail_cond=(cf1 < 0.70) if cf1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_f1",
            rf1,
            ">= 0.88 (fail < 0.84)",
            pass_cond=(rf1 >= 0.88) if rf1 is not None else None,
            fail_cond=(rf1 < 0.84) if rf1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_prec",
            rprec,
            ">= 0.86",
            pass_cond=(rprec >= 0.86) if rprec is not None else None,
            fail_cond=(rprec < 0.82) if rprec is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_rec",
            rrec,
            ">= 0.86",
            pass_cond=(rrec >= 0.86) if rrec is not None else None,
            fail_cond=(rrec < 0.82) if rrec is not None else None,
        )
    )

    soup_dce = _as_float(gval(v, "soup_delta_val_ce"))
    if soup_dce is not None:
        checks.append(
            _chk(
                "SWA Soup",
                "soup_delta_val_ce",
                soup_dce,
                "<= -0.002",
                pass_cond=(soup_dce <= -0.002),
                fail_cond=(soup_dce > 0.0),
            )
        )
    soup_dpt = _as_float(gval(v, "soup_delta_pt_10d", "soup_delta_pt10d"))
    if soup_dpt is not None:
        checks.append(
            _chk(
                "SWA Soup",
                "soup_delta_pt10d",
                soup_dpt,
                ">= +1.5",
                pass_cond=(soup_dpt >= 1.5),
                fail_cond=(soup_dpt < 0.0),
                spec="+.2f",
            )
        )

    vloss = _as_float(gval(v, "val_value_loss"))
    brier = _as_float(gval(v, "val_brier"))
    p_mean = gval(v, "val_p_mean")
    p_ok = (
        all(0.235 <= float(x) <= 0.265 for x in p_mean)
        if (isinstance(p_mean, list) and len(p_mean) == 4)
        else None
    )
    p_fail = (
        any(float(x) < 0.23 or float(x) > 0.27 for x in p_mean)
        if (isinstance(p_mean, list) and len(p_mean) == 4)
        else None
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "val_value_loss",
            vloss,
            "<= 1.09 (fail > 1.13)",
            pass_cond=(vloss <= 1.09) if vloss is not None else None,
            fail_cond=(vloss > 1.13) if vloss is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "val_brier",
            brier,
            "<= 0.59",
            pass_cond=(brier <= 0.59) if brier is not None else None,
            fail_cond=(brier > 0.62) if brier is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "val_p_mean",
            p_mean,
            "each in [0.235, 0.265] (fail outside [0.23, 0.27])",
            pass_cond=p_ok,
            fail_cond=p_fail,
        )
    )
    b2_auc = _as_float(gval(v, "b2_tenpai_auroc", "val_b2_tenpai_auroc"))
    b3_ev = _as_float(gval(v, "b3_hlgauss_ev", "val_b3_hlgauss_ev"))
    checks.append(
        _chk(
            "Critic & Belief",
            "b2_tenpai_auroc",
            b2_auc,
            ">= 0.86",
            pass_cond=(b2_auc >= 0.86) if b2_auc is not None else None,
            fail_cond=(b2_auc < 0.80) if b2_auc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "b3_hlgauss_ev",
            b3_ev,
            ">= 0.25",
            pass_cond=(b3_ev >= 0.25) if b3_ev is not None else None,
            fail_cond=(b3_ev < 0.15) if b3_ev is not None else None,
        )
    )

    oc = _as_float(gval(v, "val_overconf"))
    lstd = _as_float(gval(v, "val_logit_std"))
    g1m = _extract_g1_metrics(v)
    checks.append(
        _chk(
            "Calibration & G1",
            "abs(val_overconf)",
            abs(oc) if oc is not None else None,
            "<= 0.020 (fail > 0.04)",
            pass_cond=(abs(oc) <= 0.020) if oc is not None else None,
            fail_cond=(abs(oc) > 0.04) if oc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Calibration & G1",
            "val_logit_std",
            lstd,
            "[2.2, 4.0]",
            pass_cond=(2.2 <= lstd <= 4.0) if lstd is not None else None,
            fail_cond=(lstd > 4.6 or lstd < 1.5) if lstd is not None else None,
            spec=".3f",
        )
    )
    checks.append(
        _chk(
            "Calibration & G1",
            "g1_dead_heads",
            g1m["dead_heads"],
            "== 0",
            pass_cond=(g1m["dead_heads"] == 0) if g1m["dead_heads"] is not None else None,
            fail_cond=(g1m["dead_heads"] > 0) if g1m["dead_heads"] is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "Calibration & G1",
            "g1_min_head_std",
            g1m["min_head_std"],
            ">= 0.03",
            pass_cond=(g1m["min_head_std"] >= 0.03) if g1m["min_head_std"] is not None else None,
            fail_cond=(g1m["min_head_std"] < 0.01) if g1m["min_head_std"] is not None else None,
        )
    )

    # Gauntlet metrics (Mortal v4 + Gate-0 symmetry + protocol integrity)
    dstar = _as_float(gval(g, "stable_rank_phoenix", "d_star_phoenix", "d_star"))
    leg_dstar = _as_float(gval(leg, "stable_rank_phoenix", "d_star_phoenix", "d_star"))
    target_dstar = ">= 6.80" + (f" and > legacy ({leg_dstar:.3f})" if leg_dstar is not None else "")
    dstar_pass = (
        (dstar >= 6.80 and (leg_dstar is None or dstar > leg_dstar)) if dstar is not None else None
    )
    dstar_fail = (
        (dstar < 6.80 or (leg_dstar is not None and dstar <= leg_dstar))
        if dstar is not None
        else None
    )
    checks.append(
        _chk(
            "Mortal-v4 Gauntlet",
            "d_star_phoenix",
            dstar,
            target_dstar,
            pass_cond=dstar_pass,
            fail_cond=dstar_fail,
            spec=".4f",
        )
    )

    cons_err = _as_int(gval(g, "score_conservation_errors"))
    illegal_err = _as_int(gval(g, "illegal_reaction_count", "invalid_action_errors"))
    checks.append(
        _chk(
            "Mortal-v4 Gauntlet",
            "score_conservation_errors",
            cons_err,
            "== 0",
            pass_cond=(cons_err == 0) if cons_err is not None else None,
            fail_cond=(cons_err > 0) if cons_err is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "Mortal-v4 Gauntlet",
            "illegal_reaction_count",
            illegal_err,
            "== 0",
            pass_cond=(illegal_err == 0) if illegal_err is not None else None,
            fail_cond=(illegal_err > 0) if illegal_err is not None else None,
            spec=".0f",
        )
    )

    sym_d = _as_float(gval(g, "symmetry_d_star"))
    if sym_d is not None:
        checks.append(
            _chk(
                "Gate-0 Symmetry",
                "symmetry_d_star",
                sym_d,
                "== 7.0000 +/- 0.0000",
                pass_cond=(abs(sym_d - 7.0) <= 1e-6),
                fail_cond=(abs(sym_d - 7.0) > 1e-6),
                spec=".4f",
            )
        )

    return _make_gate_result("B", checks)


def evaluate_gate_c(
    log_path: str | Path,
    *,
    stage1_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate Gate C: Stage 2 RL 20-Gen Smoke Test (extract_Wave2D.md §3.3)."""
    d = parse_log(log_path)
    all_gens = d["gens"]
    ppo = [r for r in all_gens if not r.get("critic_only")]
    win = [r for r in ppo if 11 <= (_as_int(r.get("generation")) or -1) <= 20]
    if not win:
        win = ppo[-10:]
    checks: list[dict[str, Any]] = []

    # 1. Exact On-Policy Fidelity
    ep0_max = agg(ppo, "ep0_pre_opt_kl", "ep0_init_kl", mode="max")
    checks.append(
        _chk(
            "On-Policy Fidelity",
            "max(ep0_pre_opt_kl)",
            ep0_max,
            "< 1e-6 every gen (fail >= 1e-5)",
            pass_cond=(ep0_max < 1e-6) if ep0_max is not None else None,
            fail_cond=(ep0_max >= 1e-5) if ep0_max is not None else None,
            spec=".2e",
        )
    )

    # 2. Zero Brownian Walk
    wd = d["wdiags"][-1] if d["wdiags"] else None
    enc_snr = _as_float(gval(wd, "enc_l2_snr")) or agg(win, "enc_l2_snr")
    enc_cos = _as_float(gval(wd, "enc_win_cos"))
    checks.append(
        _chk(
            "Zero Brownian Walk",
            "enc_l2_snr",
            enc_snr,
            "> 0.30",
            pass_cond=(enc_snr > 0.30) if enc_snr is not None else None,
            fail_cond=(enc_snr <= 0.30) if enc_snr is not None else None,
        )
    )
    checks.append(
        _chk(
            "Zero Brownian Walk",
            "enc_win_cos",
            enc_cos,
            ">= +0.15 (fail < 0.0)",
            pass_cond=(enc_cos >= 0.15) if enc_cos is not None else None,
            fail_cond=(enc_cos < 0.0) if enc_cos is not None else None,
            spec="+.4f",
        )
    )

    # 3. Zero score_net Limit Cycle
    snet_cos = _as_float(gval(wd, "score_net_win_cos"))
    checks.append(
        _chk(
            "score_net Stability",
            "score_net_win_cos",
            snet_cos,
            ">= -0.05 (fail < -0.15)",
            pass_cond=(snet_cos >= -0.05) if snet_cos is not None else None,
            fail_cond=(snet_cos < -0.15) if snet_cos is not None else None,
            spec="+.4f",
        )
    )
    s3_ref = _dynamic_score3_ref(d)
    s3_cur = _as_float(gval(wd, "score3_w_norm"))
    s3_pct = (
        (abs(s3_cur - s3_ref) / s3_ref * 100.0)
        if (s3_cur is not None and s3_ref and s3_ref > 0)
        else None
    )
    checks.append(
        _chk(
            "score_net Stability",
            "score3_w_norm_drift_pct",
            s3_pct,
            "<= 4.0%",
            pass_cond=(s3_pct <= 4.0) if s3_pct is not None else None,
            fail_cond=(s3_pct > 6.0) if s3_pct is not None else None,
            spec=".2f",
        )
    )

    # 4. Critic East EV & Unbiasedness
    ev_east = agg(win, "critic_ev_east")
    ev_all = agg(win, "critic_ev")
    cbias = agg(win, "critic_bias")
    sp_b = agg(win, "sp_critic_bias")
    lg_b = agg(win, "lg_critic_bias")
    rb_split = abs(sp_b - lg_b) if (sp_b is not None and lg_b is not None) else None
    checks.append(
        _chk(
            "Critic Health",
            "critic_ev_east",
            ev_east,
            "> 0.45",
            pass_cond=(ev_east > 0.45) if ev_east is not None else None,
            fail_cond=(ev_east <= 0.45) if ev_east is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic Health",
            "critic_ev",
            ev_all,
            "> 0.50",
            pass_cond=(ev_all > 0.50) if ev_all is not None else None,
            fail_cond=(ev_all <= 0.40) if ev_all is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic Health",
            "abs(critic_bias)",
            abs(cbias) if cbias is not None else None,
            "<= 0.015 (fail > 0.03)",
            pass_cond=(abs(cbias) <= 0.015) if cbias is not None else None,
            fail_cond=(abs(cbias) > 0.03) if cbias is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic Health",
            "abs(sp_bias - lg_bias)",
            rb_split,
            "<= 0.025 (fail > 0.04)",
            pass_cond=(rb_split <= 0.025) if rb_split is not None else None,
            fail_cond=(rb_split > 0.04) if rb_split is not None else None,
        )
    )

    # 5. Combat Health
    nz_evals = [e for e in d["evals"] if (_gen_of(e) or 0) > 0]
    ev_lat = nz_evals[-1] if nz_evals else None
    dwin, _, net_comb = _extract_combat_deltas(ev_lat)
    checks.append(
        _chk(
            "Combat Health",
            "dWin",
            dwin,
            ">= 0.000",
            pass_cond=(dwin >= 0.0) if dwin is not None else None,
            fail_cond=(dwin < 0.0) if dwin is not None else None,
            spec="+.4f",
        )
    )
    checks.append(
        _chk(
            "Combat Health",
            "dWin - dHoujuu",
            net_comb,
            ">= 0.000 (fail < -0.050)",
            pass_cond=(net_comb >= 0.0) if net_comb is not None else None,
            fail_cond=(net_comb < -0.05) if net_comb is not None else None,
            spec="+.4f",
        )
    )

    # 6. G1 Health
    g1m = _select_g1_metrics(
        [
            d["g1s"][-1][1] if d["g1s"] else None,
            win[-1] if win else None,
            ppo[-1] if ppo else None,
            d["vals"][-1] if d["vals"] else None,
        ]
    )
    g1_really_dead = (
        g1m["dead_heads"] is not None
        and g1m["dead_heads"] > 0
        and (g1m["min_head_std"] is None or g1m["min_head_std"] < 0.03)
    )
    checks.append(
        _chk(
            "G1 Health",
            "g1_dead_heads",
            0.0 if (g1m["dead_heads"] is not None and not g1_really_dead) else g1m["dead_heads"],
            "== 0",
            pass_cond=(not g1_really_dead) if g1m["dead_heads"] is not None else None,
            fail_cond=g1_really_dead if g1m["dead_heads"] is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "G1 Health",
            "g1_min_head_std",
            g1m["min_head_std"],
            ">= 0.02 (fail < 0.01)",
            pass_cond=(g1m["min_head_std"] >= 0.02) if g1m["min_head_std"] is not None else None,
            fail_cond=(g1m["min_head_std"] < 0.01) if g1m["min_head_std"] is not None else None,
        )
    )

    # 7. PPO / DAPO / KL Stability
    nf = sum(int(gval(r, "nonfinite_skips", "skips") or 0) for r in all_gens)
    gclip = agg(win, "grad_clip_frac")
    kl_rev = agg(win, "anchor_kl_rev", "exact_anchor_kl")
    kl_gt05 = agg(win, "anchor_kl_rev_gt05", "exact_anchor_kl_gt05")
    cfrac = agg(win, "clip_fraction", "clip_frac")
    rmin = agg(win, "ratio_min", mode="min")
    rmax = agg(win, "ratio_max", mode="max")
    checks.append(
        _chk(
            "PPO/KL Stability",
            "nonfinite_skips",
            nf,
            "== 0",
            pass_cond=(nf == 0),
            fail_cond=(nf > 0),
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "grad_clip_frac",
            gclip,
            "< 0.05",
            pass_cond=(gclip < 0.05) if gclip is not None else None,
            fail_cond=(gclip >= 0.10) if gclip is not None else None,
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "anchor_kl_rev",
            kl_rev,
            "[0.005, 0.055] (fail >0.08 or <0.002)",
            pass_cond=(0.005 <= kl_rev <= 0.055) if kl_rev is not None else None,
            fail_cond=(kl_rev > 0.08 or kl_rev < 0.002) if kl_rev is not None else None,
            spec=".5f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "anchor_kl_rev_gt0p05",
            kl_gt05,
            "< 0.15 (fail > 0.25; kl>0.05 nats)",
            pass_cond=(kl_gt05 < 0.15) if kl_gt05 is not None else None,
            fail_cond=(kl_gt05 > 0.25) if kl_gt05 is not None else None,
            spec=".5f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "clip_fraction",
            cfrac,
            "[0.002, 0.040] (fail > 0.06)",
            pass_cond=(0.002 <= cfrac <= 0.040) if cfrac is not None else None,
            fail_cond=(cfrac > 0.06) if cfrac is not None else None,
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "ratio_min",
            rmin,
            ">= 0.30",
            pass_cond=(rmin >= 0.30) if rmin is not None else None,
            fail_cond=(rmin < 0.15) if rmin is not None else None,
            spec=".3f",
        )
    )
    checks.append(
        _chk(
            "PPO/KL Stability",
            "ratio_max",
            rmax,
            "<= 3.0 (fail > 5.0)",
            pass_cond=(rmax <= 3.0) if rmax is not None else None,
            fail_cond=(rmax > 5.0) if rmax is not None else None,
            spec=".3f",
        )
    )

    # 8. Entropy, Win Prob & Belief Retention
    win_prob = agg(win, "win_choice_prob", "ron_tsumo_prob")
    checks.append(
        _chk(
            "Entropy & Belief",
            "win_choice_prob",
            win_prob,
            ">= 0.999 (fail < 0.995)",
            pass_cond=(win_prob >= 0.999) if win_prob is not None else None,
            fail_cond=(win_prob < 0.995) if win_prob is not None else None,
        )
    )
    lv = d["vals"][-1] if d["vals"] else None
    v0 = d["vals"][0] if (d["vals"] and _gen_of(d["vals"][0]) == 0) else None
    base_vce = (stage1_baselines or {}).get("val_ce") or (
        _as_float(v0.get("val_ce")) if v0 else None
    )
    cur_vce = _as_float(lv.get("val_ce")) if lv else None
    dce = (cur_vce - base_vce) if (cur_vce is not None and base_vce is not None) else None
    checks.append(
        _chk(
            "Entropy & Belief",
            "delta_val_ce",
            dce,
            "<= +0.025 (fail > +0.040)",
            pass_cond=(dce <= 0.025) if dce is not None else None,
            fail_cond=(dce > 0.040) if dce is not None else None,
            spec="+.4f",
        )
    )

    # 9. Early Strength Signal (Gen 20 vs Anchor; 10-dan Phoenix parity is -11.25 pt/game)
    cand_rk = _as_float(gval(ev_lat, "candidate_mean_rank", "mean_rank")) if ev_lat else None
    dpt10 = _as_float(gval(ev_lat, "delta_pt_10d")) if ev_lat else None
    ev0 = next((e for e in d["evals"] if (_gen_of(e) or 0) == 0), None)
    base_pt10 = _as_float(gval(ev0, "delta_pt_10d")) if ev0 else None
    if base_pt10 is None:
        base_pt10 = -11.25
    dpt10_gain = (dpt10 - base_pt10) if dpt10 is not None else None
    checks.append(
        _chk(
            "Early Strength",
            "candidate_mean_rank",
            cand_rk,
            "<= 2.495 (fail >= 2.520)",
            pass_cond=(cand_rk <= 2.495) if cand_rk is not None else None,
            fail_cond=(cand_rk >= 2.520) if cand_rk is not None else None,
        )
    )
    checks.append(
        _chk(
            "Early Strength",
            "delta_pt_10d_gain",
            dpt10_gain,
            ">= +0.5 vs parity (fail <= -3.0)",
            pass_cond=(dpt10_gain >= 0.5) if dpt10_gain is not None else None,
            fail_cond=(dpt10_gain <= -3.0) if dpt10_gain is not None else None,
            spec="+.2f",
        )
    )

    return _make_gate_result("C", checks)


def format_audit_report(result: dict[str, Any], gate_result: dict[str, Any] | None = None) -> str:
    """Format a compact, scannable human-readable audit report."""
    m = result["metrics"]
    lines = [
        f"=== HYDRA3 v7.1 NON-LYING AUDIT ({m.get('mode')}, precision={m.get('precision')}) ===",
        f"log: {m.get('log_path')} | gens={m.get('total_gens')} (ppo={m.get('ppo_gens')}) latest_gen={m.get('latest_gen')} phases={m.get('phases')}",
        f"policy/kl: w10_pi={fmt(m.get('w10_policy_loss'), '+.6f')} (pos_frac={fmt(m.get('w10_policy_loss_pos_frac'), '.2f')}) | w10_kl={fmt(m.get('w10_anchor_kl_rev'), '.5f')} d25g={fmt(m.get('kl_delta_25g'), '+.5f')} pt25g={fmt(m.get('kl_point_delta_25g'), '+.5f')} | ep0_kl={fmt(m.get('ep0_pre_opt_kl'), '.2e')}",
    ]
    wd = m.get("weight_diag_latest")
    if isinstance(wd, dict):
        lines.append(
            f"weights[g{wd.get('gen')}]: enc_cos={fmt(wd.get('enc_win_cos'), '+.4f')} r2_4={fmt(wd.get('enc_win_r2_4'), '.3f')} r2_cum={fmt(wd.get('enc_r2_derived'), '.3f')} l2_snr={fmt(wd.get('enc_l2_snr'), '.3f')} | snet_cos={fmt(wd.get('score_net_win_cos'), '+.4f')} score3={fmt(wd.get('score3_w_norm'), '.4f')} (ref={fmt(m.get('score3_ref_dynamic'), '.4f')})"
        )
    ae = m.get("anchor_eval_latest")
    if isinstance(ae, dict):
        lines.append(
            f"eval[g{ae.get('gen')}]: dRk={fmt(ae.get('rank_delta'), '+.4f')} D*={fmt(ae.get('d_star_phoenix'), '.2f')} dWin={fmt(ae.get('dWin'), '+.4f')} dHoujuu={fmt(ae.get('dHoujuu'), '+.4f')} dW-dH={fmt(ae.get('dWin_minus_dHoujuu'), '+.4f')} dCall={fmt(ae.get('dCall'), '+.4f')}"
        )
    me = m.get("mortal_eval_latest")
    if isinstance(me, dict):
        lines.append(
            f"mortal[g{me.get('gen')}]: rk={fmt(me.get('mean_rank'), '.4f')} (best=g{me.get('best_gen')} {fmt(me.get('best_mean_rank'), '.4f')}) D*={fmt(me.get('stable_rank_phoenix'), '.2f')} p4={fmt(me.get('p4'), '.4f')} fuuro={fmt(me.get('fuuro_rate'), '.4f')} hj={fmt(me.get('houjuu_rate'), '.4f')}"
        )
    lines.append(
        f"  RED ({result['red_count']}): " + (", ".join(result["red"]) if result["red"] else "none")
    )
    lines.append(
        f"  YELLOW ({result['yellow_count']}): "
        + (", ".join(result["yellow"]) if result["yellow"] else "none")
    )
    lines.append(f"VERDICT: {result['verdict']}")
    if gate_result is not None:
        s = gate_result["summary"]
        lines.append(
            f"\n=== GATE {gate_result['gate']} EVALUATION: {gate_result['status']} "
            f"(pass={s['pass']} warn={s['warn']} fail={s['fail']} missing={s['missing']}) ==="
        )
        for chk in gate_result["checks"]:
            lines.append(
                f"  [{chk['status']:7s}] {chk['category']} / {chk['metric']}: {chk['value_str']} (target: {chk['target']})"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hydra3 v7.1 non-lying RED/YELLOW audit & Gate A/B/C evaluator"
    )
    parser.add_argument("--log", default="", help="Path to BC or PPO JSONL train.log")
    parser.add_argument(
        "--json-out", default="", help="Optional path to write structured JSON report"
    )
    parser.add_argument(
        "--gate",
        default="none",
        choices=["none", "A", "B", "C"],
        help="Run Go/No-Go Gate A, B, or C",
    )
    parser.add_argument("--val-json", default="", help="Gate B validation JSON/JSONL report")
    parser.add_argument("--gauntlet-json", default="", help="Gate B Mortal-v4 gauntlet JSON report")
    parser.add_argument(
        "--legacy-json", default="", help="Optional Gate B legacy anchor gauntlet JSON report"
    )
    parser.add_argument(
        "--max-gen",
        type=int,
        default=None,
        help="Optional upper generation cutoff for retroactive audit",
    )
    parser.add_argument(
        "--repo-dir", default="", help="Optional git repo path for provenance HEAD verification"
    )
    parser.add_argument(
        "--manifest", default="", help="Optional phase manifest JSON for provenance verification"
    )
    parser.add_argument(
        "--check-system",
        action="store_true",
        help="Also check live systemd services and log staleness",
    )
    parser.add_argument(
        "--stage1-val-ce",
        type=float,
        default=None,
        help="Optional Stage-1 baseline val_ce override",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress human-readable stdout report"
    )
    args = parser.parse_args(argv)

    manifest_data = _load_json_or_last_jsonl(args.manifest) if args.manifest else None
    stage1_baselines = {"val_ce": args.stage1_val_ce} if args.stage1_val_ce is not None else None

    audit_res: dict[str, Any] | None = None
    if args.log:
        audit_res = evaluate_log(
            args.log,
            max_gen=args.max_gen,
            check_liveness=args.check_system,
            repo_dir=args.repo_dir or None,
            manifest=manifest_data,
            stage1_baselines=stage1_baselines,
        )

    gate_res: dict[str, Any] | None = None
    if args.gate == "A":
        if not args.log:
            parser.error("--gate A requires --log")
        gate_res = evaluate_gate_a(args.log)
    elif args.gate == "B":
        if not args.val_json and not args.gauntlet_json:
            parser.error("--gate B requires --val-json and/or --gauntlet-json")
        gate_res = evaluate_gate_b(
            args.val_json or None, args.gauntlet_json or None, args.legacy_json or None
        )
    elif args.gate == "C":
        if not args.log:
            parser.error("--gate C requires --log")
        gate_res = evaluate_gate_c(args.log, stage1_baselines=stage1_baselines)

    if audit_res is None and gate_res is None:
        parser.error("Provide --log and/or --gate B with --val-json/--gauntlet-json")

    payload: dict[str, Any] = {}
    if audit_res is not None:
        payload["audit"] = audit_res
    if gate_res is not None:
        payload["gate"] = gate_res

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        if audit_res is not None:
            print(format_audit_report(audit_res, gate_res))
        elif gate_res is not None:
            s = gate_res["summary"]
            print(
                f"=== GATE {gate_res['gate']} EVALUATION: {gate_res['status']} "
                f"(pass={s['pass']} warn={s['warn']} fail={s['fail']} missing={s['missing']}) ==="
            )
            for chk in gate_res["checks"]:
                print(
                    f"  [{chk['status']:7s}] {chk['category']} / {chk['metric']}: {chk['value_str']} (target: {chk['target']})"
                )

    return 0


if __name__ == "__main__":
    sys.exit(main())
