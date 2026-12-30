"""Log parsing, numeric helpers, combat/eval/G1 extractors, and provenance checks."""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common.jsonl_io import as_float as _common_as_float  # noqa: E402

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
    return _common_as_float(val)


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


@dataclass
class AuditContext:
    """Shared parsed state and accumulators passed across v7.1 audit rule modules."""

    d: dict[str, Any]
    all_gens: list[dict[str, Any]]
    ppo: list[dict[str, Any]]
    lat: dict[str, Any] | None
    lok: dict[str, Any]
    w10: list[dict[str, Any]]
    ago25: list[dict[str, Any]]
    start: dict[str, Any]
    precision: str
    is_ppo: bool
    is_exact_prec: bool
    is_bf16_prec: bool
    stage1_baselines: dict[str, float] | None
    lat_gen: int | None
    in_phase_a: bool
    in_phase_b: bool
    in_phase_c: bool
    nonzero_evals: list[dict[str, Any]]
    red: list[str] = field(default_factory=list)
    yellow: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
