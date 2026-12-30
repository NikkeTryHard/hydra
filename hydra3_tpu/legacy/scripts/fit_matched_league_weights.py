"""Placement-Matched Historical League Selection & Convex-Hull Feasibility Test.

Implements Deep Research Report #7 Breakthrough #15 (§4.1-§4.2) in pure NumPy/SciPy:
1. Linear-under-mixing opponent signatures (`extract_opponent_signature`): extracts per-direction
   (`1v3` and `3v1` separately) additive per-game / per-seat-game rates using match denominators
   (never nonlinear conditional percentages), so match-start mixing `lam in Delta_m` produces the
   exact linear expectation `sum_j lam_j f_j`.
2. KL-regularized simplex optimizer (`solve_matched_league_weights`): solves
   `min_{lam in C} ||sum_j lam_j f_j - f_star||_Omega^2 + eta * KL(lam || lam_0)` over
   `C = {lam >= lam_min, sum(lam) = 1}` via exact 2-strongly-convex Fenchel-dual semismooth Newton
   with primal Newton polish (for `eta > 0`) and exact Wolfe Minimum-Norm-Point simplex QP
   (for `eta = 0`), certifying KKT optimality (`< 1e-9`) and exact Frank-Wolfe duality gap.
3. Unregularized convex-hull feasibility test (§4.2): computes
   `d_star = min_{lam in Delta_m} ||sum_j lam_j f_j - f_star||_Omega` and compares against
   `combined_se_norm = hypot(||se_star||_Omega, sqrt(sum_j lam_j^2 ||se_j||_Omega^2))`
   (`<= 1.5x` -> `REWEIGHT_SUFFICIENT`, `> 2.0x` -> `ARCHIVE_MISSING_CHALLENGE`, else `BORDERLINE`).
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp

BASE_SIGNATURE_FEATURES: tuple[str, ...] = (
    "pl120_total",
    "pl120_first",
    "pl120_top2",
    "pl120_avoid4",
    "s1_2nd_entry_rate",
    "s1_3rd_entry_rate",
    "s1_2nd_to_4th_per_game",
    "s1_3rd_to_4th_per_game",
    "s4_4th_entry_per_game",
    "s4_4th_stay_per_game",
    "s4_23_to_4th_per_game",
    "dealin_per_game",
    "dealin_rank_drop_per_game",
    "dealin_drop_to_4th_per_game",
    "kyokus_per_game",
)

# Non-collinear optimization basis (14 base features; 28D for direction='both').
# Excludes `pl120_total` because `pl120_total == pl120_first + pl120_top2 + pl120_avoid4`
# identically, which would double-weight PL120 under diagonal `Omega = diag(1 / se^2)`.
# `pl120_total` remains computed and displayed in all signature tables & consistency reports.
DEFAULT_WEIGHTED_FEATURES: tuple[str, ...] = tuple(
    feat for feat in BASE_SIGNATURE_FEATURES if feat != "pl120_total"
)

DirectionMode = Literal["both", "1v3", "3v1", "pooled"]
FeasibilityVerdict = Literal["REWEIGHT_SUFFICIENT", "BORDERLINE", "ARCHIVE_MISSING_CHALLENGE"]

_DEFAULT_SUMMARY_REL = Path("v8/evals/stage_c_avoid4_pg/avoid4_summary.json")


@dataclass(frozen=True)
class DirectionSignature:
    """Linear-under-mixing 15-feature signature for one table direction (`1v3`, `3v1`, `pooled`)."""

    direction: Literal["1v3", "3v1", "pooled"]
    feature_names: tuple[str, ...]
    values: np.ndarray
    se: np.ndarray
    games: int
    seat_games: int
    raw_counts: dict[str, float]
    pl120_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "games": int(self.games),
            "seat_games": int(self.seat_games),
            "pl120_source": self.pl120_source,
            "values": {k: float(v) for k, v in zip(self.feature_names, self.values)},
            "se": {k: float(v) for k, v in zip(self.feature_names, self.se)},
            "raw_counts": {k: float(v) for k, v in self.raw_counts.items()},
        }


@dataclass(frozen=True)
class OpponentSignature:
    """Compact linear opponent signature vector extracted from an `eval_ext_tpu.py` JSON record."""

    label: str
    opp_ckpt: str
    source_path: str
    direction_mode: DirectionMode
    feature_names: tuple[str, ...]
    values: np.ndarray
    se: np.ndarray
    by_direction: dict[str, DirectionSignature]
    games_1v3: int
    games_3v1: int
    pl120_dir_split_exact: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "opp_ckpt": self.opp_ckpt,
            "source_path": self.source_path,
            "direction_mode": self.direction_mode,
            "games_1v3": int(self.games_1v3),
            "games_3v1": int(self.games_3v1),
            "pl120_dir_split_exact": bool(self.pl120_dir_split_exact),
            "feature_names": list(self.feature_names),
            "values": [float(x) for x in self.values],
            "se": [float(x) for x in self.se],
            "by_direction": {k: v.to_dict() for k, v in self.by_direction.items()},
        }


@dataclass(frozen=True)
class MatchedLeagueResult:
    """Result of placement-matched KL-regularized simplex fit and convex-hull feasibility test."""

    weights: np.ndarray
    hull_weights: np.ndarray
    floored_hull_weights: np.ndarray
    opponent_names: tuple[str, ...]
    opponent_ckpts: tuple[str, ...]
    feature_names: tuple[str, ...]
    eta: float
    lam_0: np.ndarray
    lam_min: np.ndarray
    sigma_diag: np.ndarray
    se_star: np.ndarray
    d_star: float
    d_star_floored: float
    d_fitted: float
    se_norm: float
    target_se_norm: float
    archive_se_norm: float
    combined_se_norm: float
    feasibility_ratio: float
    verdict: FeasibilityVerdict
    objective: float
    kl_div: float
    ess: float
    fitted_signature: np.ndarray
    target_signature: np.ndarray
    residual: np.ndarray
    standardized_residual: np.ndarray
    hull_residual: np.ndarray
    kkt_residual: float
    fw_gap: float
    hull_kkt_residual: float
    hull_fw_gap: float
    cli_flags: str
    pl120_total_summary: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "opponent_names": list(self.opponent_names),
            "opponent_ckpts": list(self.opponent_ckpts),
            "weights": [float(x) for x in self.weights],
            "hull_weights": [float(x) for x in self.hull_weights],
            "floored_hull_weights": [float(x) for x in self.floored_hull_weights],
            "eta": float(self.eta),
            "lam_0": [float(x) for x in self.lam_0],
            "lam_min": [float(x) for x in self.lam_min],
            "d_star": float(self.d_star),
            "d_star_floored": float(self.d_star_floored),
            "d_fitted": float(self.d_fitted),
            "se_norm": float(self.se_norm),
            "target_se_norm": float(self.target_se_norm),
            "archive_se_norm": float(self.archive_se_norm),
            "combined_se_norm": float(self.combined_se_norm),
            "feasibility_ratio": (
                float(self.feasibility_ratio) if math.isfinite(self.feasibility_ratio) else None
            ),
            "verdict": self.verdict,
            "objective": float(self.objective),
            "kl_div": float(self.kl_div),
            "ess": float(self.ess),
            "kkt_residual": float(self.kkt_residual),
            "fw_gap": float(self.fw_gap),
            "hull_kkt_residual": float(self.hull_kkt_residual),
            "hull_fw_gap": float(self.hull_fw_gap),
            "cli_flags": self.cli_flags,
            "pl120_total_summary": {
                k: {sk: float(sv) for sk, sv in v.items()}
                for k, v in self.pl120_total_summary.items()
            },
            "per_feature": [
                {
                    "name": name,
                    "target": float(t),
                    "fitted": float(f),
                    "residual": float(r),
                    "std_residual": float(sr),
                    "hull_residual": float(hr),
                    "sigma": float(s),
                    "se_star": float(se),
                }
                for name, t, f, r, sr, hr, s, se in zip(
                    self.feature_names,
                    self.target_signature,
                    self.fitted_signature,
                    self.residual,
                    self.standardized_residual,
                    self.hull_residual,
                    self.sigma_diag,
                    self.se_star,
                )
            ],
        }


def _pl120_from_rank_rates(rank_rates: Sequence[float]) -> tuple[float, float, float, float]:
    p1, p2, p3, p4 = (float(rank_rates[i]) for i in range(4))
    pl_first = 40.0 * (p1 - 0.25)
    pl_top2 = 60.0 * ((p1 + p2) - 0.50)
    pl_avoid4 = -120.0 * (p4 - 0.25)
    pl_total = pl_first + pl_top2 + pl_avoid4
    _ = p3
    return pl_total, pl_first, pl_top2, pl_avoid4


def _extract_pl120_block(
    block: Mapping[str, Any],
    *,
    games: int,
    negate: bool,
    use_raw: bool,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Extract `(total, first, top2, avoid4)` values and SEs from a direction or summary dict."""
    sign = -1.0 if negate else 1.0
    decomp_key = "raw_pl120_decomp" if use_raw and "raw_pl120_decomp" in block else "pl120_decomp"
    rates_key = "raw_rank_rates" if use_raw and "raw_rank_rates" in block else "rank_rates"
    decomp = block.get(decomp_key)
    rank_rates = block.get(rates_key)

    if isinstance(decomp, Mapping):
        pl_first = sign * float(decomp["pl120_first"])
        pl_top2 = sign * float(decomp["pl120_top2"])
        pl_avoid4 = sign * float(decomp["pl120_avoid4"])
        pl_total = (
            sign * float(decomp["pl120_total"])
            if "pl120_total" in decomp
            else (pl_first + pl_top2 + pl_avoid4)
        )
    elif isinstance(rank_rates, Sequence) and len(rank_rates) == 4:
        t0, f0, t2, a4 = _pl120_from_rank_rates(rank_rates)
        pl_total, pl_first, pl_top2, pl_avoid4 = sign * t0, sign * f0, sign * t2, sign * a4
    else:
        raise ValueError("JSON block missing both 'pl120_decomp' and 4-element 'rank_rates'")

    vr_factor = 1.0
    if (not use_raw) and bool(block.get("aivat_applied", False)):
        vr_factor = max(1.0, float(block.get("aivat_vr_factor", 1.0)))
    se_scale = 1.0 / math.sqrt(vr_factor)
    n_eff = max(1, int(games))

    if isinstance(rank_rates, Sequence) and len(rank_rates) == 4:
        p1 = min(1.0, max(0.0, float(rank_rates[0])))
        p12 = min(1.0, max(0.0, float(rank_rates[0]) + float(rank_rates[1])))
        p4 = min(1.0, max(0.0, float(rank_rates[3])))
    else:
        p1 = min(1.0, max(0.0, 0.25 + (sign * pl_first) / 40.0))
        p12 = min(1.0, max(0.0, 0.50 + (sign * pl_top2) / 60.0))
        p4 = min(1.0, max(0.0, 0.25 - (sign * pl_avoid4) / 120.0))

    def _bern_se(p: float, scale: float) -> float:
        var = max(p * (1.0 - p), 0.5 / float(n_eff)) / float(n_eff)
        return scale * math.sqrt(var) * se_scale

    se_first = _bern_se(p1, 40.0)
    se_top2 = _bern_se(p12, 60.0)
    se_avoid4 = _bern_se(p4, 120.0)

    raw_se_key = "raw_arena_pl_raw_se" if use_raw else "arena_pl_raw_se"
    if raw_se_key in block and float(block[raw_se_key]) > 0.0:
        se_total = 120.0 * float(block[raw_se_key])
    elif (not use_raw) and ("arena_pl120_se" in block) and float(block["arena_pl120_se"]) > 0.0:
        se_total = float(block["arena_pl120_se"])
    elif (not use_raw) and ("pl120_se" in block) and float(block["pl120_se"]) > 0.0:
        se_total = float(block["pl120_se"])
    else:
        w = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
        p_vec = (
            np.asarray(rank_rates, dtype=np.float64)
            if isinstance(rank_rates, Sequence) and len(rank_rates) == 4
            else np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        )
        mean_w = float(np.dot(w, p_vec))
        var_w = max(float(np.dot(w * w, p_vec)) - mean_w * mean_w, 1.0)
        se_total = math.sqrt(var_w / float(n_eff)) * se_scale

    return (pl_total, pl_first, pl_top2, pl_avoid4), (se_total, se_first, se_top2, se_avoid4)


def _extract_bucket_counts(
    buckets: Mapping[str, Any],
    *,
    kyokus: float | None = None,
) -> dict[str, float]:
    """Read raw additive integer/float totals from an `avoid4_buckets` dictionary."""
    b1 = buckets["b1_entry_4th"]
    b2 = buckets["b2_oorasu_escape"]
    b5 = buckets["b5_dealin_rank_impact"]
    s4_4th = float(b2["s4_4th_count"])
    s4_esc = float(b2["s4_4th_escape_count"])
    if kyokus is None:
        r_drop = float(b5["dealin_rank_drop"])
        r_drop_pk = float(b5.get("dealin_rank_drop_per_kyoku", 0.0))
        d4 = float(b5["dealin_drop_to_4th"])
        d4_pk = float(b5.get("dealin_drop_to_4th_per_kyoku", 0.0))
        if r_drop > 0.0 and r_drop_pk > 0.0:
            kyokus = float(round(r_drop / r_drop_pk))
        elif d4 > 0.0 and d4_pk > 0.0:
            kyokus = float(round(d4 / d4_pk))
        else:
            raise ValueError("Unable to recover kyoku count from avoid4_buckets")
    return {
        "s1_2nd_count": float(b1["s1_2nd_count"]),
        "s1_3rd_count": float(b1["s1_3rd_count"]),
        "s1_2nd_to_4th_count": float(b1["s1_2nd_to_4th_count"]),
        "s1_3rd_to_4th_count": float(b1["s1_3rd_to_4th_count"]),
        "s4_4th_count": s4_4th,
        "s4_4th_stay_count": max(0.0, s4_4th - s4_esc),
        "s4_23_to_4th_count": float(b1["s4_2nd3rd_to_4th_count"]),
        "dealins": float(b5["dealins"]),
        "dealin_rank_drop": float(b5["dealin_rank_drop"]),
        "dealin_drop_to_4th": float(b5["dealin_drop_to_4th"]),
        "kyokus": float(kyokus),
    }


def _build_direction_signature(
    direction: Literal["1v3", "3v1", "pooled"],
    *,
    pl_vals: tuple[float, float, float, float],
    pl_ses: tuple[float, float, float, float],
    counts: Mapping[str, float],
    games: int,
    seat_games: int,
    pl120_source: str,
) -> DirectionSignature:
    if games <= 0 or seat_games <= 0:
        raise ValueError(f"Direction {direction!r} requires games>0 and seat_games>0")
    denom = float(seat_games)
    n_g = float(games)
    seats_per_game = denom / n_g

    def _match_exclusive_se(cnt: float) -> float:
        q = cnt / n_g
        if 0.0 <= q <= 1.0:
            q_eff = min(1.0 - 0.5 / n_g, max(0.5 / n_g, q))
            return math.sqrt(q_eff * (1.0 - q_eff) / n_g) / seats_per_game
        return math.sqrt(max(cnt, 0.5)) / denom

    def _poisson_se(cnt: float) -> float:
        return math.sqrt(max(cnt, 0.5)) / denom

    kyokus_pg = counts["kyokus"] / denom
    # All candidate seats at a table share identical kyoku count per match, so SE scales as 1/sqrt(games).
    kyokus_se = math.sqrt(max(kyokus_pg, 1.0e-6) / n_g)

    vals = np.array(
        [
            pl_vals[0],
            pl_vals[1],
            pl_vals[2],
            pl_vals[3],
            counts["s1_2nd_count"] / denom,
            counts["s1_3rd_count"] / denom,
            counts["s1_2nd_to_4th_count"] / denom,
            counts["s1_3rd_to_4th_count"] / denom,
            counts["s4_4th_count"] / denom,
            counts["s4_4th_stay_count"] / denom,
            counts["s4_23_to_4th_count"] / denom,
            counts["dealins"] / denom,
            counts["dealin_rank_drop"] / denom,
            counts["dealin_drop_to_4th"] / denom,
            kyokus_pg,
        ],
        dtype=np.float64,
    )
    ses = np.array(
        [
            pl_ses[0],
            pl_ses[1],
            pl_ses[2],
            pl_ses[3],
            _match_exclusive_se(counts["s1_2nd_count"]),
            _match_exclusive_se(counts["s1_3rd_count"]),
            _match_exclusive_se(counts["s1_2nd_to_4th_count"]),
            _match_exclusive_se(counts["s1_3rd_to_4th_count"]),
            _match_exclusive_se(counts["s4_4th_count"]),
            _match_exclusive_se(counts["s4_4th_stay_count"]),
            _match_exclusive_se(counts["s4_23_to_4th_count"]),
            _poisson_se(counts["dealins"]),
            _poisson_se(counts["dealin_rank_drop"]),
            _poisson_se(counts["dealin_drop_to_4th"]),
            kyokus_se,
        ],
        dtype=np.float64,
    )
    if not (bool(np.all(np.isfinite(vals))) and bool(np.all(np.isfinite(ses)))):
        raise ValueError(f"Non-finite values detected while extracting {direction!r} signature")
    if bool(np.any(ses <= 0.0)):
        raise ValueError(f"Non-positive SE detected while extracting {direction!r} signature")

    raw_counts = {k: float(v) for k, v in counts.items()}
    raw_counts["games"] = float(games)
    raw_counts["seat_games"] = float(seat_games)
    return DirectionSignature(
        direction=direction,
        feature_names=BASE_SIGNATURE_FEATURES,
        values=vals,
        se=ses,
        games=int(games),
        seat_games=int(seat_games),
        raw_counts=raw_counts,
        pl120_source=pl120_source,
    )


def extract_opponent_signature(
    source: str | Path | Mapping[str, Any],
    *,
    direction: DirectionMode = "both",
    label: str | None = None,
    bot: str | None = None,
    use_raw_pl120: bool = False,
) -> OpponentSignature:
    """Extract a strictly linear-under-mixing opponent signature from an `eval_ext_tpu.py` JSON.

    Supports both full per-bot `eval_ext_tpu.py` JSON files (`avoid4_*.json`, `cert_8k_*.json`,
    which provide separate `dir_1v3`, `dir_3v1_opp`, `combat`, and `combat_3v1`) and summary bot
    entries from `avoid4_summary.json` (pass `bot="<name>"` when `source` is a summary file).
    """
    source_path = ""
    if isinstance(source, (str, Path)):
        p = Path(source)
        source_path = str(p)
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected JSON object in {p}, got {type(data).__name__}")
    elif isinstance(source, Mapping):
        data = source
    else:
        raise TypeError(f"Unsupported signature source type: {type(source).__name__}")

    if "champion" in data and isinstance(data["champion"], Mapping) and "bots" in data["champion"]:
        bots_map = data["champion"]["bots"]
        if bot is None:
            raise ValueError(
                "Summary JSON contains multiple bots; pass bot='<name>' or use "
                "load_signatures_from_summary()."
            )
        if bot not in bots_map:
            raise KeyError(f"Bot {bot!r} not found in summary bots: {sorted(bots_map)}")
        data = bots_map[bot]

    eff_label = (
        label
        or str(data.get("bot") or data.get("opp_type") or "").strip()
        or (Path(source_path).stem if source_path else "opponent")
    )
    opp_ckpt = str(data.get("opp_ckpt") or "").strip()

    is_full_eval = isinstance(data.get("combat"), Mapping) and isinstance(
        data.get("dir_1v3"), Mapping
    )
    by_dir: dict[str, DirectionSignature] = {}
    pl120_dir_split_exact = False

    if is_full_eval:
        d1 = data["dir_1v3"]
        games_1v3 = int(d1["games"])
        c1 = data["combat"]
        counts_1v3 = _extract_bucket_counts(c1["avoid4_buckets"], kyokus=float(c1["kyokus"]))
        pl1_v, pl1_se = _extract_pl120_block(
            d1, games=games_1v3, negate=False, use_raw=use_raw_pl120
        )
        by_dir["1v3"] = _build_direction_signature(
            "1v3",
            pl_vals=pl1_v,
            pl_ses=pl1_se,
            counts=counts_1v3,
            games=games_1v3,
            seat_games=games_1v3,
            pl120_source="dir_1v3",
        )

        d3 = data.get("dir_3v1_opp")
        c3 = data.get("combat_3v1")
        has_3v1 = (
            bool(data.get("bidirectional", True))
            and isinstance(d3, Mapping)
            and int(d3.get("games", 0)) > 0
            and isinstance(c3, Mapping)
        )
        games_3v1 = int(d3["games"]) if has_3v1 and isinstance(d3, Mapping) else 0
        if has_3v1 and isinstance(d3, Mapping) and isinstance(c3, Mapping):
            counts_3v1 = _extract_bucket_counts(c3["avoid4_buckets"], kyokus=float(c3["kyokus"]))
            # `dir_3v1_opp` measures the single opponent seat; negate for candidate-team PL120.
            pl3_v, pl3_se = _extract_pl120_block(
                d3, games=games_3v1, negate=True, use_raw=use_raw_pl120
            )
            by_dir["3v1"] = _build_direction_signature(
                "3v1",
                pl_vals=pl3_v,
                pl_ses=pl3_se,
                counts=counts_3v1,
                games=games_3v1,
                seat_games=3 * games_3v1,
                pl120_source="neg_dir_3v1_opp",
            )
            pl120_dir_split_exact = True

            c_all = data.get("combat_all")
            if isinstance(c_all, Mapping):
                counts_all = _extract_bucket_counts(
                    c_all["avoid4_buckets"], kyokus=float(c_all["kyokus"])
                )
            else:
                counts_all = {k: counts_1v3[k] + counts_3v1[k] for k in counts_1v3}
            pl_net_v, pl_net_se = _extract_pl120_block(
                data, games=games_1v3 + games_3v1, negate=False, use_raw=use_raw_pl120
            )
            by_dir["pooled"] = _build_direction_signature(
                "pooled",
                pl_vals=pl_net_v,
                pl_ses=pl_net_se,
                counts=counts_all,
                games=games_1v3 + games_3v1,
                seat_games=games_1v3 + 3 * games_3v1,
                pl120_source="net",
            )
    else:
        # Summary bot entry fallback (`avoid4_summary.json["champion"]["bots"][name]`).
        if not isinstance(data.get("avoid4_buckets"), Mapping):
            raise ValueError(f"Unsupported JSON schema for {eff_label!r}: missing avoid4_buckets")
        games_total = int(data.get("games_completed") or data.get("games") or 0)
        has_all = isinstance(data.get("avoid4_buckets_all"), Mapping)
        games_1v3 = (games_total // 2) if has_all else games_total
        games_3v1 = (games_total - games_1v3) if has_all else 0

        kyokus_1v3 = float(data["combat_kyokus"]) if "combat_kyokus" in data else None
        counts_1v3 = _extract_bucket_counts(data["avoid4_buckets"], kyokus=kyokus_1v3)
        pl_net_v, pl_net_se = _extract_pl120_block(
            data, games=max(1, games_total), negate=False, use_raw=use_raw_pl120
        )
        dir_se_scale = math.sqrt(2.0) if has_all else 1.0
        pl_dir_se = tuple(s * dir_se_scale for s in pl_net_se)
        by_dir["1v3"] = _build_direction_signature(
            "1v3",
            pl_vals=pl_net_v,
            pl_ses=(pl_dir_se[0], pl_dir_se[1], pl_dir_se[2], pl_dir_se[3]),
            counts=counts_1v3,
            games=games_1v3,
            seat_games=games_1v3,
            pl120_source="net_summary_fallback",
        )
        if has_all and games_3v1 > 0:
            counts_all = _extract_bucket_counts(data["avoid4_buckets_all"], kyokus=None)
            counts_3v1 = {k: max(0.0, counts_all[k] - counts_1v3[k]) for k in counts_1v3}
            by_dir["3v1"] = _build_direction_signature(
                "3v1",
                pl_vals=pl_net_v,
                pl_ses=(pl_dir_se[0], pl_dir_se[1], pl_dir_se[2], pl_dir_se[3]),
                counts=counts_3v1,
                games=games_3v1,
                seat_games=3 * games_3v1,
                pl120_source="net_summary_fallback",
            )
            by_dir["pooled"] = _build_direction_signature(
                "pooled",
                pl_vals=pl_net_v,
                pl_ses=pl_net_se,
                counts=counts_all,
                games=games_total,
                seat_games=games_1v3 + 3 * games_3v1,
                pl120_source="net",
            )

    if direction == "both":
        if "1v3" not in by_dir or "3v1" not in by_dir:
            raise ValueError(
                f"Direction 'both' requested for {eff_label!r}, but 3v1 data is absent "
                "(use direction='1v3' for unidirectional evals)."
            )
        f_names = tuple(f"1v3.{n}" for n in BASE_SIGNATURE_FEATURES) + tuple(
            f"3v1.{n}" for n in BASE_SIGNATURE_FEATURES
        )
        values = np.concatenate([by_dir["1v3"].values, by_dir["3v1"].values])
        se = np.concatenate([by_dir["1v3"].se, by_dir["3v1"].se])
    elif direction in ("1v3", "3v1", "pooled"):
        if direction not in by_dir:
            raise ValueError(f"Direction {direction!r} unavailable for {eff_label!r}")
        ds = by_dir[direction]
        f_names = tuple(f"{direction}.{n}" for n in BASE_SIGNATURE_FEATURES)
        values = ds.values.copy()
        se = ds.se.copy()
    else:
        raise ValueError(f"Unknown direction mode: {direction!r}")

    return OpponentSignature(
        label=eff_label,
        opp_ckpt=opp_ckpt,
        source_path=source_path,
        direction_mode=direction,
        feature_names=f_names,
        values=values,
        se=se,
        by_direction=by_dir,
        games_1v3=games_1v3,
        games_3v1=games_3v1,
        pl120_dir_split_exact=pl120_dir_split_exact,
    )


def load_signatures_from_summary(
    summary_path: str | Path,
    *,
    direction: DirectionMode = "both",
    resolve_sibling_json: bool = True,
    use_raw_pl120: bool = False,
    bots: Sequence[str] | None = None,
) -> dict[str, OpponentSignature]:
    """Load opponent signatures for all (or selected) bots from an `avoid4_summary.json` file."""
    p = Path(summary_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected JSON object in {p}, got {type(raw).__name__}")
    champ = raw.get("champion")
    if isinstance(champ, Mapping) and isinstance(champ.get("bots"), Mapping):
        bots_map: Mapping[str, Any] = champ["bots"]
    elif isinstance(raw.get("bots"), Mapping):
        bots_map = raw["bots"]
    else:
        raise KeyError(f"No champion.bots / bots table found in {p}")

    selected = list(bots) if bots is not None else sorted(bots_map)
    out: dict[str, OpponentSignature] = {}
    for name in selected:
        if name not in bots_map:
            raise KeyError(f"Bot {name!r} not in {p}: available={sorted(bots_map)}")
        rec = bots_map[name]
        loaded: OpponentSignature | None = None
        if resolve_sibling_json and isinstance(rec, Mapping) and rec.get("json_path"):
            cand_raw = Path(str(rec["json_path"]))
            cand_sib = p.parent / cand_raw.name
            chosen = cand_raw if cand_raw.is_file() else (cand_sib if cand_sib.is_file() else None)
            if chosen is not None:
                loaded = extract_opponent_signature(
                    chosen, direction=direction, label=name, use_raw_pl120=use_raw_pl120
                )
        if loaded is None:
            loaded = extract_opponent_signature(
                rec, direction=direction, label=name, use_raw_pl120=use_raw_pl120
            )
        out[name] = loaded
    return out


def combine_target_signatures(
    signatures: Sequence[OpponentSignature],
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Combine independent external target signatures linearly into `(f_star, se_star, names)`."""
    if not signatures:
        raise ValueError("combine_target_signatures requires at least one signature")
    names = signatures[0].feature_names
    for sig in signatures[1:]:
        if sig.feature_names != names:
            raise ValueError(
                f"Feature mismatch across target signatures: {sig.label!r} != {signatures[0].label!r}"
            )
    k = len(signatures)
    if weights is None:
        w = np.full((k,), 1.0 / float(k), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (k,) or bool(np.any(w < 0.0)) or float(np.sum(w)) <= 0.0:
            raise ValueError(f"Target weights must be non-negative and sum > 0, got {weights!r}")
        w = w / float(np.sum(w))

    f_mat = np.stack([s.values for s in signatures], axis=0)
    se_mat = np.stack([s.se for s in signatures], axis=0)
    f_star = w @ f_mat
    se_star = np.sqrt((w * w) @ (se_mat * se_mat))
    return f_star, se_star, names


def _validate_simplex_prior(lam_0: np.ndarray | None, m: int) -> np.ndarray:
    if lam_0 is None:
        return np.full((m,), 1.0 / float(m), dtype=np.float64)
    arr = np.asarray(lam_0, dtype=np.float64).reshape(-1)
    if arr.shape != (m,) or (not bool(np.all(np.isfinite(arr)))) or bool(np.any(arr < 0.0)):
        raise ValueError(f"lam_0 must be finite non-negative length-{m}, got {lam_0!r}")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("lam_0 must have strictly positive sum")
    return arr / total


def _validate_floor(lam_min: float | np.ndarray, m: int) -> np.ndarray:
    if np.ndim(lam_min) == 0:
        ell = np.full((m,), float(lam_min), dtype=np.float64)
    else:
        ell = np.asarray(lam_min, dtype=np.float64).reshape(-1)
    if ell.shape != (m,) or (not bool(np.all(np.isfinite(ell)))) or bool(np.any(ell < 0.0)):
        raise ValueError(f"lam_min must be finite and >= 0 with length {m}, got {lam_min!r}")
    if float(np.sum(ell)) > 1.0 + 1.0e-12:
        raise ValueError(f"sum(lam_min)={float(np.sum(ell)):.6f} exceeds 1.0 (infeasible simplex)")
    if float(np.sum(ell)) > 1.0:
        ell = ell / float(np.sum(ell))
    return ell


def _kl_divergence(lam: np.ndarray, lam_0: np.ndarray, log_lam: np.ndarray | None = None) -> float:
    mask = lam > 0.0
    if bool(np.any(lam_0[mask] <= 0.0)):
        return float("inf")
    if not bool(np.any(mask)):
        return 0.0
    ll = log_lam[mask] if log_lam is not None else np.log(lam[mask])
    val = float(np.sum(lam[mask] * (ll - np.log(lam_0[mask]))))
    return max(0.0, val)


def _compute_kkt_metrics(
    lam: np.ndarray,
    F_tilde: np.ndarray,
    f_star_tilde: np.ndarray,
    *,
    lam_0: np.ndarray,
    eta: float,
    ell: np.ndarray,
    log_lam: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute exact `(kkt_residual, fw_gap)` for `min_{lam in C} ||F^T lam - f*||^2 + eta KL`."""
    m = lam.size
    primal_err = max(abs(float(np.sum(lam)) - 1.0), float(np.max(np.maximum(0.0, ell - lam))))
    active_u = (lam_0 > 0.0) if eta > 0.0 else np.ones((m,), dtype=bool)
    free_mass = 1.0 - float(np.sum(ell[active_u]))
    if free_mass <= 1.0e-15 or int(np.count_nonzero(active_u)) <= 1:
        return primal_err, 0.0

    r = F_tilde.T @ lam - f_star_tilde
    g_quad = 2.0 * (F_tilde @ r)
    g_u = g_quad[active_u].copy()
    if eta > 0.0:
        if log_lam is not None:
            ll_u = log_lam[active_u]
        else:
            ll_u = np.log(np.maximum(lam[active_u], 1.0e-300))
        g_u = g_u + eta * (ll_u - np.log(lam_0[active_u]) + 1.0)

    lam_u = lam[active_u]
    ell_u = ell[active_u]
    slack_u = np.maximum(0.0, lam_u - ell_u)
    g_min = float(np.min(g_u))
    fw_gap = max(0.0, float(np.dot(slack_u, g_u - g_min)))

    # When `eta > 0` and `ell_i == 0`, log-barrier forces strict interior so coordinate is free.
    is_free = (slack_u > 1.0e-12) | ((ell_u == 0.0) & (eta > 0.0))
    if not bool(np.any(is_free)):
        return primal_err, fw_gap

    w_free = slack_u[is_free]
    w_sum = float(np.sum(w_free))
    nu = (
        float(np.dot(w_free, g_u[is_free]) / w_sum) if w_sum > 0.0 else float(np.mean(g_u[is_free]))
    )

    stat_err = float(np.max(np.abs(g_u[is_free] - nu)))
    dual_err = float(np.max(np.maximum(0.0, nu - g_u[~is_free]))) if bool(np.any(~is_free)) else 0.0
    comp_err = float(np.max(slack_u * np.maximum(0.0, g_u - nu)))
    kkt_res = max(primal_err, stat_err, dual_err, comp_err)
    return kkt_res, fw_gap


def _solve_simplex_qp_wolfe(
    F_tilde: np.ndarray,
    f_star_tilde: np.ndarray,
    ell: np.ndarray,
    *,
    tol: float = 1.0e-12,
) -> tuple[np.ndarray, float, float]:
    """Exact Wolfe Minimum-Norm-Point active-set solver for `min_{lam in C} ||F^T lam - f*||_2^2`."""
    m = F_tilde.shape[0]
    rem = 1.0 - float(np.sum(ell))
    if m == 1:
        lam_one = np.array([1.0], dtype=np.float64)
        kkt, gap = _compute_kkt_metrics(
            lam_one, F_tilde, f_star_tilde, lam_0=lam_one, eta=0.0, ell=ell
        )
        return lam_one, kkt, gap
    if rem <= 1.0e-15:
        lam_fixed = ell / float(np.sum(ell))
        kkt, gap = _compute_kkt_metrics(
            lam_fixed, F_tilde, f_star_tilde, lam_0=lam_fixed, eta=0.0, ell=ell
        )
        return lam_fixed, kkt, gap

    A = rem * F_tilde.T  # [D, m]
    y = f_star_tilde - F_tilde.T @ ell  # [D]

    diff0 = A - y[:, None]
    dists0 = np.sum(diff0 * diff0, axis=0)
    j0 = int(np.argmin(dists0))
    S: list[int] = [j0]
    p = np.zeros((m,), dtype=np.float64)
    p[j0] = 1.0

    def _obj(pv: np.ndarray) -> float:
        rv = A @ pv - y
        return float(np.dot(rv, rv))

    max_major = max(500, 20 * m)
    for _ in range(max_major):
        r = A @ p - y
        g = 2.0 * (A.T @ r)
        j_star = int(np.argmin(g))
        gap = float(np.dot(p, g) - g[j_star])
        g_scale = max(1.0, float(np.max(np.abs(g))))
        if gap <= tol * g_scale:
            break

        if j_star not in S:
            S.append(j_star)
        else:
            # Exact line-search Frank-Wolfe fallback step if j_star already in working set.
            d = np.zeros((m,), dtype=np.float64)
            d[j_star] = 1.0
            d -= p
            ad = A @ d
            denom = float(np.dot(ad, ad))
            if denom <= 1.0e-30:
                break
            alpha = min(1.0, max(0.0, -float(np.dot(r, ad)) / denom))
            if alpha <= 1.0e-15:
                break
            p = np.maximum(0.0, p + alpha * d)
            p /= float(np.sum(p))
            S = [idx for idx in range(m) if p[idx] > 1.0e-15]
            continue

        cur_obj = _obj(p)
        for _minor in range(len(S) + 2):
            if len(S) == 1:
                p = np.zeros((m,), dtype=np.float64)
                p[S[0]] = 1.0
                break
            s0 = S[0]
            s_rest = S[1:]
            B = A[:, s_rest] - A[:, s0 : s0 + 1]
            rhs = y - A[:, s0]
            alpha_rest, _, _, _ = np.linalg.lstsq(B, rhs, rcond=1.0e-14)
            z_s = np.empty((len(S),), dtype=np.float64)
            z_s[0] = 1.0 - float(np.sum(alpha_rest))
            z_s[1:] = alpha_rest

            if bool(np.all(z_s > 1.0e-15)):
                p_cand = np.zeros((m,), dtype=np.float64)
                p_cand[S] = z_s
                p_cand /= float(np.sum(p_cand))
                if _obj(p_cand) <= cur_obj + 1.0e-13 * max(1.0, cur_obj):
                    p = p_cand
                break

            p_s = p[S]
            neg = z_s <= 1.0e-15
            den = p_s[neg] - z_s[neg]
            valid = den > 1.0e-15
            if not bool(np.any(valid)):
                # Degenerate newly added vertex with zero step: perform exact FW line search.
                S = [idx for idx in range(m) if p[idx] > 1.0e-15]
                d = np.zeros((m,), dtype=np.float64)
                d[j_star] = 1.0
                d -= p
                ad = A @ d
                denom = float(np.dot(ad, ad))
                if denom > 1.0e-30:
                    step = min(1.0, max(0.0, -float(np.dot(A @ p - y, ad)) / denom))
                    p = np.maximum(0.0, p + step * d)
                    p /= float(np.sum(p))
                    S = [idx for idx in range(m) if p[idx] > 1.0e-15]
                break
            theta = float(np.min(p_s[neg][valid] / den[valid]))
            theta = min(1.0, max(0.0, theta))
            p_new_s = (1.0 - theta) * p_s + theta * z_s
            p_new_s = np.where(p_new_s <= 1.0e-15, 0.0, p_new_s)
            p_sum = float(np.sum(p_new_s))
            if p_sum <= 0.0:
                break
            p_new_s /= p_sum
            p = np.zeros((m,), dtype=np.float64)
            p[S] = p_new_s
            S = [idx for idx, val in zip(S, p_new_s) if val > 1.0e-15]
            if not S:
                S = [j_star]
                p[j_star] = 1.0
                break

    lam = ell + rem * p
    lam = np.maximum(lam, ell)
    excess = float(np.sum(lam)) - 1.0
    if abs(excess) > 0.0:
        slack = lam - ell
        s_sum = float(np.sum(slack))
        if s_sum > 0.0:
            lam = ell + slack * (rem / s_sum)

    uni = np.full((m,), 1.0 / float(m), dtype=np.float64)
    kkt, fw_gap = _compute_kkt_metrics(lam, F_tilde, f_star_tilde, lam_0=uni, eta=0.0, ell=ell)

    # Safeguard fallback via SLSQP if extreme ill-conditioning leaves KKT > 1e-9.
    if kkt > 1.0e-9:
        res_slsqp = minimize(
            lambda pv: (
                float(np.sum((A @ pv - y) ** 2)),
                2.0 * (A.T @ (A @ pv - y)),
            ),
            p,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * m,
            constraints=[{"type": "eq", "fun": lambda pv: float(np.sum(pv) - 1.0)}],
            options={"ftol": 1.0e-15, "maxiter": 1000},
        )
        p_s2 = np.maximum(0.0, np.asarray(res_slsqp.x, dtype=np.float64))
        if float(np.sum(p_s2)) > 0.0:
            p_s2 /= float(np.sum(p_s2))
            lam2 = ell + rem * p_s2
            kkt2, gap2 = _compute_kkt_metrics(
                lam2, F_tilde, f_star_tilde, lam_0=uni, eta=0.0, ell=ell
            )
            if kkt2 < kkt:
                lam, kkt, fw_gap = lam2, kkt2, gap2

    return lam, kkt, fw_gap


def _solve_kl_regularized(
    F_tilde: np.ndarray,
    f_star_tilde: np.ndarray,
    lam_0: np.ndarray,
    eta: float,
    ell: np.ndarray,
    *,
    tol: float = 1.0e-12,
    u_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float, float]:
    """Solve `min_{lam in C} ||F^T lam - f*||_2^2 + eta * KL(lam || lam_0)` via Fenchel dual.

    Minimizes the exact 2-strongly-convex Fenchel dual `phi(u)` over `u in R^D` with closed-form
    `O(m log m)` primal recovery `lam(u) = max(ell, lam_0 * exp((tau - 2 F u)/eta - 1))` and
    damped semismooth Newton steps (`H(u) = 2 I_D + (4 W / eta) Cov_q(F_free) >= 2 I_D`).
    Avoids `1 / lam_j` blowup completely, certifying `< 1e-12` KKT even at tiny `eta = 1e-7`.
    """
    m, d = F_tilde.shape
    active_u = lam_0 > 0.0
    if bool(np.any(ell[~active_u] > 0.0)):
        raise ValueError("Infeasible constraint: positive lam_min on slot with lam_0 == 0")

    u_idx = np.flatnonzero(active_u)
    m_u = int(u_idx.size)
    if m_u == 0:
        raise ValueError("lam_0 must have at least one positive entry")

    ell_u = ell[u_idx]
    rem = 1.0 - float(np.sum(ell_u))
    if m_u == 1 or rem <= 1.0e-15:
        lam = np.zeros((m,), dtype=np.float64)
        if m_u == 1:
            lam[u_idx[0]] = 1.0
        else:
            lam[u_idx] = ell_u / float(np.sum(ell_u))
        kkt, gap = _compute_kkt_metrics(lam, F_tilde, f_star_tilde, lam_0=lam_0, eta=eta, ell=ell)
        return lam, None, kkt, gap

    F_u = F_tilde[u_idx]  # [m_u, D]
    lam0_u = lam_0[u_idx]
    log_lam0_u = np.log(lam0_u)
    has_floor = bool(np.any(ell_u > 0.0))
    log_ell_u = np.where(ell_u > 0.0, np.log(np.maximum(ell_u, 1.0e-300)), -math.inf)

    def _dual_eval(
        u: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return `(phi(u), grad_phi(u), lam_u, log_lam_u, free_mask, free_mass)`."""
        # c_j = eta * log(lam0_j) - 2 * (F_u @ u)_j stays O(1) as eta -> 0+.
        c = eta * log_lam0_u - 2.0 * (F_u @ u)
        c_max = float(np.max(c))
        a_rel = (c - c_max) / eta  # <= 0, max == 0

        if not has_floor:
            lse = float(logsumexp(a_rel))
            log_lam_u = a_rel - lse
            lam_u = np.exp(log_lam_u)
            lam_u /= float(np.sum(lam_u))
            free_mask = np.ones((m_u,), dtype=bool)
            free_mass = 1.0
            phi = float(np.dot(u, u)) + 2.0 * float(np.dot(u, f_star_tilde)) + c_max + eta * lse
        else:
            # Breakpoints in shifted `s_rel = s + c_max / eta`: free iff `s_rel > b_rel_j`.
            b_rel = np.where(ell_u > 0.0, log_ell_u - a_rel, -math.inf)
            order = np.argsort(b_rel, kind="mergesort")
            b_sorted = b_rel[order]
            a_sorted = a_rel[order]
            ell_sorted = ell_u[order]
            n_zero = int(np.count_nonzero(ell_u == 0.0))

            # Suffix sums of floored mass `sum_{j in A_k} ell_j` for split k = 1..m_u.
            ell_suffix = np.zeros((m_u + 1,), dtype=np.float64)
            ell_suffix[:m_u] = np.cumsum(ell_sorted[::-1])[::-1]

            # Find unique split k in [max(1, n_zero), m_u] where b[k-1] <= s_k <= b[k].
            k_best = m_u
            lse_best = float(logsumexp(a_sorted))
            s_best = -lse_best
            w_best = 1.0
            start_k = max(1, n_zero)
            for k in range(start_k, m_u + 1):
                w_k = 1.0 - float(ell_suffix[k])
                if w_k <= 0.0:
                    continue
                lse_k = float(logsumexp(a_sorted[:k]))
                s_k = math.log(w_k) - lse_k
                lo_ok = b_sorted[k - 1] <= s_k + 1.0e-12
                hi_ok = (k == m_u) or (s_k <= b_sorted[k] + 1.0e-12)
                if lo_ok and hi_ok:
                    k_best, s_best, lse_best, w_best = k, s_k, lse_k, w_k
                    break

            free_sorted = np.zeros((m_u,), dtype=bool)
            free_sorted[:k_best] = True
            free_mask = np.zeros((m_u,), dtype=bool)
            free_mask[order] = free_sorted
            free_mass = w_best

            log_lam_u = np.where(free_mask, a_rel + s_best, log_ell_u)
            lam_u = np.where(free_mask, np.exp(np.minimum(a_rel + s_best, 0.0)), ell_u)
            s_free = float(np.sum(lam_u[free_mask]))
            if s_free > 0.0 and free_mass > 0.0:
                lam_u[free_mask] *= free_mass / s_free

            floor_term = 0.0
            if bool(np.any(~free_mask)):
                a_idx = ~free_mask
                floor_term = float(
                    np.sum(ell_u[a_idx] * (c[a_idx] - c_max - eta * log_ell_u[a_idx]))
                )
            phi = (
                float(np.dot(u, u))
                + 2.0 * float(np.dot(u, f_star_tilde))
                + c_max
                + eta * free_mass * (lse_best - math.log(free_mass))
                + floor_term
            )

        r = F_u.T @ lam_u - f_star_tilde
        grad = 2.0 * (u - r)
        return phi, grad, lam_u, log_lam_u, free_mask, free_mass

    # Warm-start from the better of prior residual and optional hull residual `u_init`.
    u_candidates = [F_u.T @ lam0_u - f_star_tilde]
    if u_init is not None:
        u_candidates.append(np.asarray(u_init, dtype=np.float64).copy())
    best_u = u_candidates[0]
    best_phi = float("inf")
    for uc in u_candidates:
        phi_c, _, _, _, _, _ = _dual_eval(uc)
        if phi_c < best_phi:
            best_phi = phi_c
            best_u = uc.copy()

    u = best_u
    eye_d = np.eye(d, dtype=np.float64)
    f_norm = max(1.0, float(np.max(np.linalg.norm(F_u, axis=1))))
    grad_tol = min(tol, 1.0e-13) / f_norm

    for _ in range(200):
        phi, grad, lam_u, _, free_mask, free_mass = _dual_eval(u)
        if float(np.linalg.norm(grad)) <= grad_tol:
            break

        # Exact generalized Hessian: H = 2 I_D + (4 W / eta) Cov_q(F_free) >= 2 I_D.
        if bool(np.any(free_mask)) and free_mass > 0.0:
            q = lam_u[free_mask] / free_mass
            F_f = F_u[free_mask]
            mu_f = q @ F_f
            centered = F_f - mu_f[None, :]
            cov_f = (centered * q[:, None]).T @ centered
            H_dual = 2.0 * eye_d + (4.0 * free_mass / eta) * cov_f
        else:
            H_dual = 2.0 * eye_d

        try:
            cf = cho_factor(H_dual, lower=True, check_finite=False)
            step = -cho_solve(cf, grad, check_finite=False)
        except np.linalg.LinAlgError:
            step = -np.linalg.solve(H_dual + 1.0e-12 * eye_d, grad)

        dir_deriv = float(np.dot(grad, step))
        if dir_deriv >= 0.0:
            step = -grad
            dir_deriv = -float(np.dot(grad, grad))

        grad_norm = float(np.linalg.norm(grad))
        alpha = 1.0
        accepted = False
        for _bt in range(50):
            u_cand = u + alpha * step
            phi_cand, grad_cand, _, _, _, _ = _dual_eval(u_cand)
            armijo_ok = phi_cand <= phi + 1.0e-4 * alpha * dir_deriv
            # Near u*, phi hits its float64 floor while grad(u)=2(u-r) resolves down to 1e-15.
            resid_ok = float(np.linalg.norm(grad_cand)) < (
                1.0 - 1.0e-4 * alpha
            ) * grad_norm and phi_cand <= phi + 1.0e-12 * max(1.0, abs(phi))
            if armijo_ok or resid_ok:
                u = u_cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    # Safeguard polish with L-BFGS-B on the smooth 2-strongly-convex dual if needed.
    phi, grad, lam_u, log_lam_u, _, _ = _dual_eval(u)
    if float(np.linalg.norm(grad)) > 1.0e-10 / f_norm:
        res_dual = minimize(
            lambda uv: _dual_eval(uv)[:2],
            u,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1.0e-15, "gtol": 1.0e-13, "maxiter": 1000},
        )
        u2 = np.asarray(res_dual.x, dtype=np.float64)
        phi2, grad2, lam_u2, log_lam_u2, _, _ = _dual_eval(u2)
        if phi2 <= phi or float(np.linalg.norm(grad2)) < float(np.linalg.norm(grad)):
            u, lam_u, log_lam_u = u2, lam_u2, log_lam_u2

    lam_full = np.zeros((m,), dtype=np.float64)
    lam_full[u_idx] = lam_u
    log_lam_full = np.full((m,), -math.inf, dtype=np.float64)
    log_lam_full[u_idx] = log_lam_u

    kkt, fw_gap = _compute_kkt_metrics(
        lam_full,
        F_tilde,
        f_star_tilde,
        lam_0=lam_0,
        eta=eta,
        ell=ell,
        log_lam=log_lam_full,
    )

    # Stage 2: Primal Newton polish on the positive free support when tiny `eta` hits float64
    # ulp amplification (`~eps_mach / eta`) in the dual softmax map `u -> lam(u)`.
    if kkt > 1.0e-11:
        H_u = F_u @ F_u.T
        b_u = F_u @ f_star_tilde
        pos_free = (lam_u > ell_u + 1.0e-12) & (lam_u > 1.0e-12)
        free_idx = np.flatnonzero(pos_free)
        if free_idx.size >= 2:
            lu = lam_u.copy()
            fixed_mass = float(np.sum(lu[~pos_free]))
            free_target = 1.0 - fixed_mass
            ones_f = np.ones((free_idx.size,), dtype=np.float64)
            for _ in range(25):
                g_f = 2.0 * (H_u[free_idx] @ lu - b_u[free_idx]) + eta * (
                    np.log(lu[free_idx]) - log_lam0_u[free_idx] + 1.0
                )
                nu_f = float(np.mean(g_f))
                if float(np.max(np.abs(g_f - nu_f))) <= 1.0e-13:
                    break
                M_ff = 2.0 * H_u[np.ix_(free_idx, free_idx)] + np.diag(eta / lu[free_idx])
                try:
                    cf_p = cho_factor(M_ff, lower=True, check_finite=False)
                    u_p = cho_solve(cf_p, g_f, check_finite=False)
                    v_p = cho_solve(cf_p, ones_f, check_finite=False)
                except np.linalg.LinAlgError:
                    break
                nu_step = float(np.dot(ones_f, u_p) / np.dot(ones_f, v_p))
                d_f = -u_p + nu_step * v_p
                alpha_p = 1.0
                for pos, i_u in enumerate(free_idx):
                    if d_f[pos] < 0.0:
                        lb = max(float(ell_u[i_u]), 1.0e-15)
                        alpha_p = min(alpha_p, 0.99 * (float(lu[i_u]) - lb) / (-float(d_f[pos])))
                if alpha_p <= 0.0:
                    break
                lu_cand = lu.copy()
                lu_cand[free_idx] = lu[free_idx] + alpha_p * d_f
                lu_cand[free_idx] *= free_target / float(np.sum(lu_cand[free_idx]))
                lu = lu_cand

            r_p = F_u.T @ lu - f_star_tilde
            g_quad_p = 2.0 * (F_u @ r_p)
            g_pos_p = g_quad_p[free_idx] + eta * (np.log(lu[free_idx]) - log_lam0_u[free_idx] + 1.0)
            nu_p = float(np.mean(g_pos_p))
            tiny_zero = (~pos_free) & (ell_u == 0.0)
            log_lu = np.where(
                tiny_zero,
                log_lam0_u - 1.0 + (nu_p - g_quad_p) / eta,
                np.log(np.maximum(lu, 1.0e-300)),
            )
            lam_p_full = np.zeros((m,), dtype=np.float64)
            lam_p_full[u_idx] = lu
            log_p_full = np.full((m,), -math.inf, dtype=np.float64)
            log_p_full[u_idx] = log_lu
            kkt_p, gap_p = _compute_kkt_metrics(
                lam_p_full,
                F_tilde,
                f_star_tilde,
                lam_0=lam_0,
                eta=eta,
                ell=ell,
                log_lam=log_p_full,
            )
            if kkt_p < kkt:
                lam_full, log_lam_full, kkt, fw_gap = lam_p_full, log_p_full, kkt_p, gap_p

    return lam_full, log_lam_full, kkt, fw_gap


def format_league_cli_flags(
    weights: np.ndarray,
    opponent_names: Sequence[str],
    opponent_ckpts: Sequence[str] | None = None,
    *,
    prune_below: float = 0.0,
) -> str:
    """Format fitted league weights as shell-ready Hydra3 CLI flags (`--league-ckpts`, weights)."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    ckpts = list(opponent_ckpts) if opponent_ckpts is not None else [str(n) for n in opponent_names]
    tokens = [c if c else str(n) for c, n in zip(ckpts, opponent_names)]
    keep = [i for i, wi in enumerate(w) if wi >= prune_below and wi > 0.0]
    if not keep:
        keep = [int(np.argmax(w))]
    kept_w = w[keep]
    kept_w = kept_w / float(np.sum(kept_w))
    kept_tokens = [tokens[i] for i in keep]

    # Round to 6 decimals while preserving exact 1.000000 sum on the largest entry.
    rounded = [round(float(x), 6) for x in kept_w]
    drift = round(1.0 - sum(rounded), 6)
    max_pos = int(np.argmax(kept_w))
    rounded[max_pos] = round(rounded[max_pos] + drift, 6)

    ckpt_arg = shlex.quote(",".join(kept_tokens))
    weight_arg = ",".join(f"{x:.6f}" for x in rounded)
    return f"--league-ckpts {ckpt_arg} --league-opp-weights {weight_arg}"


def compute_archive_se_norm(
    lam: Sequence[float] | np.ndarray,
    archive_se_omega_sq: Sequence[float] | np.ndarray | None,
) -> float:
    """Compute Omega-norm estimation SE of archive mixture `sum_j lam_j f_j`."""
    if archive_se_omega_sq is None:
        return 0.0
    w = np.asarray(lam, dtype=np.float64).reshape(-1)
    se_sq = np.asarray(archive_se_omega_sq, dtype=np.float64).reshape(-1)
    if w.shape != se_sq.shape:
        raise ValueError(
            f"lam length {w.shape} does not match archive_se_omega_sq length {se_sq.shape}"
        )
    if (not bool(np.all(np.isfinite(se_sq)))) or bool(np.any(se_sq < 0.0)):
        raise ValueError("archive_se_omega_sq must be finite and >= 0")
    return math.sqrt(sum((float(w[j]) ** 2) * float(se_sq[j]) for j in range(w.size)))


def classify_hull_feasibility(
    d_star: float,
    target_se_norm: float,
    *,
    archive_se_norm: float | None = None,
    lam: Sequence[float] | np.ndarray | None = None,
    archive_se_omega_sq: Sequence[float] | np.ndarray | None = None,
) -> tuple[FeasibilityVerdict, float]:
    """Emit Report #7 §4.2 feasibility verdict comparing `d_star` to combined target + archive SE."""
    if target_se_norm < 0.0 or (not math.isfinite(target_se_norm)):
        raise ValueError(f"target_se_norm must be finite and >= 0, got {target_se_norm!r}")
    if archive_se_norm is not None:
        arch_se = float(archive_se_norm)
        if arch_se < 0.0 or (not math.isfinite(arch_se)):
            raise ValueError(f"archive_se_norm must be finite and >= 0, got {archive_se_norm!r}")
    elif lam is not None and archive_se_omega_sq is not None:
        arch_se = compute_archive_se_norm(lam, archive_se_omega_sq)
    else:
        arch_se = 0.0

    combined_se_norm = math.hypot(float(target_se_norm), arch_se)
    if combined_se_norm <= 0.0:
        if d_star <= 1.0e-9:
            return "REWEIGHT_SUFFICIENT", 0.0
        return "ARCHIVE_MISSING_CHALLENGE", float("inf")
    ratio = d_star / combined_se_norm
    if d_star <= 1.5 * combined_se_norm + 1.0e-12:
        return "REWEIGHT_SUFFICIENT", ratio
    if d_star > 2.0 * combined_se_norm + 1.0e-12:
        return "ARCHIVE_MISSING_CHALLENGE", ratio
    return "BORDERLINE", ratio


def _compute_pl120_total_summary(
    feature_names: Sequence[str],
    target_signature: np.ndarray,
    fitted_signature: np.ndarray,
    hull_fitted_signature: np.ndarray,
    *,
    raw_target_totals: Mapping[str, float] | None = None,
    raw_fitted_totals: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Reconstruct per-direction `pl120_total = pl120_first + pl120_top2 + pl120_avoid4` for reports."""
    idx_by_name = {name: i for i, name in enumerate(feature_names)}
    prefixes: list[str] = []
    for name in feature_names:
        prefix, _, base = name.rpartition(".")
        if base == "pl120_first" and prefix not in prefixes:
            prefixes.append(prefix)
    summary: dict[str, dict[str, float]] = {}
    for prefix in prefixes:
        keys = [
            f"{prefix}.{b}" if prefix else b for b in ("pl120_first", "pl120_top2", "pl120_avoid4")
        ]
        if not all(k in idx_by_name for k in keys):
            continue
        idxs = [idx_by_name[k] for k in keys]
        t_tot = float(sum(float(target_signature[i]) for i in idxs))
        f_tot = float(sum(float(fitted_signature[i]) for i in idxs))
        h_tot = float(sum(float(hull_fitted_signature[i]) for i in idxs))
        dir_key = prefix or "default"
        entry: dict[str, float] = {
            "target_pl120_total": t_tot,
            "fitted_pl120_total": f_tot,
            "hull_pl120_total": h_tot,
            "residual": f_tot - t_tot,
            "hull_residual": h_tot - t_tot,
        }
        if raw_target_totals is not None and dir_key in raw_target_totals:
            raw_t = float(raw_target_totals[dir_key])
            entry["raw_target_pl120_total"] = raw_t
            entry["target_algebraic_err"] = abs(t_tot - raw_t)
        if raw_fitted_totals is not None and dir_key in raw_fitted_totals:
            raw_f = float(raw_fitted_totals[dir_key])
            entry["raw_fitted_pl120_total"] = raw_f
            entry["fitted_algebraic_err"] = abs(f_tot - raw_f)
        summary[dir_key] = entry
    return summary


def solve_matched_league_weights(
    F_mat: np.ndarray,
    f_star: np.ndarray,
    *,
    sigma_diag: np.ndarray | None = None,
    se_star: np.ndarray | None = None,
    archive_se: np.ndarray | None = None,
    lam_0: np.ndarray | None = None,
    eta: float = 0.0,
    lam_min: float | np.ndarray = 0.0,
    feature_names: Sequence[str] | None = None,
    opponent_names: Sequence[str] | None = None,
    opponent_ckpts: Sequence[str] | None = None,
    prune_below: float = 0.0,
    tol: float = 1.0e-12,
) -> MatchedLeagueResult:
    """Solve Report #7 §4.1-§4.2 placement-matched league selection & hull feasibility test.

    Minimizes `||sum_j lam_j f_j - f_star||_Omega^2 + eta * KL(lam || lam_0)` over
    `lam in Delta_m, lam >= lam_min`, where `Omega = diag(1 / sigma_diag^2)`. Also computes the
    unregularized convex-hull feasibility distance `d_star = min_{lam in Delta_m} ||F^T lam - f*||_Omega`
    and compares it against `combined_se_norm = hypot(||se_star||_Omega, archive_se_norm)`.
    """
    F = np.asarray(F_mat, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] < 1 or F.shape[1] < 1:
        raise ValueError(f"F_mat must be 2D [m, D] with m>=1, D>=1; got shape {F.shape}")
    m, d = F.shape
    f_t = np.asarray(f_star, dtype=np.float64).reshape(-1)
    if f_t.shape != (d,):
        raise ValueError(f"f_star length {f_t.shape} does not match F_mat width D={d}")
    if not (bool(np.all(np.isfinite(F))) and bool(np.all(np.isfinite(f_t)))):
        raise ValueError("F_mat and f_star must contain only finite numbers")
    if eta < 0.0 or (not math.isfinite(eta)):
        raise ValueError(f"eta must be finite and >= 0, got {eta!r}")

    se_vec = (
        np.zeros((d,), dtype=np.float64)
        if se_star is None
        else np.asarray(se_star, dtype=np.float64).reshape(-1)
    )
    if (
        se_vec.shape != (d,)
        or (not bool(np.all(np.isfinite(se_vec))))
        or bool(np.any(se_vec < 0.0))
    ):
        raise ValueError(f"se_star must be finite and >= 0 with shape ({d},)")

    arch_se_mat: np.ndarray | None = None
    if archive_se is not None:
        arch_se_mat = np.asarray(archive_se, dtype=np.float64)
        if (
            arch_se_mat.shape != (m, d)
            or (not bool(np.all(np.isfinite(arch_se_mat))))
            or bool(np.any(arch_se_mat < 0.0))
        ):
            raise ValueError(f"archive_se must be finite and >= 0 with shape ({m}, {d})")

    if sigma_diag is None:
        if se_star is not None and bool(np.all(se_vec > 0.0)):
            sig = se_vec.copy()
        else:
            sig = np.ones((d,), dtype=np.float64)
    else:
        sig = np.asarray(sigma_diag, dtype=np.float64).reshape(-1)
    if sig.shape != (d,) or (not bool(np.all(np.isfinite(sig)))) or bool(np.any(sig <= 0.0)):
        raise ValueError(f"sigma_diag must be finite and strictly > 0 with shape ({d},)")

    prior = _validate_simplex_prior(lam_0, m)
    ell = _validate_floor(lam_min, m)

    opp_names = (
        tuple(str(x) for x in opponent_names)
        if opponent_names is not None
        else tuple(f"opp_{j}" for j in range(m))
    )
    if len(opp_names) != m:
        raise ValueError(f"opponent_names length {len(opp_names)} != m={m}")
    opp_ckpts = (
        tuple(str(x) for x in opponent_ckpts)
        if opponent_ckpts is not None
        else tuple("" for _ in range(m))
    )
    if len(opp_ckpts) != m:
        raise ValueError(f"opponent_ckpts length {len(opp_ckpts)} != m={m}")
    feat_names = (
        tuple(str(x) for x in feature_names)
        if feature_names is not None
        else tuple(f"feat_{k}" for k in range(d))
    )
    if len(feat_names) != d:
        raise ValueError(f"feature_names length {len(feat_names)} != D={d}")

    inv_sig = 1.0 / sig
    F_tilde = F * inv_sig[None, :]
    f_star_tilde = f_t * inv_sig

    # 1. Exact unregularized convex-hull projection over pure simplex Delta_m (Report #7 §4.2).
    zero_ell = np.zeros((m,), dtype=np.float64)
    hull_w, hull_kkt, hull_gap = _solve_simplex_qp_wolfe(F_tilde, f_star_tilde, zero_ell, tol=tol)
    hull_fitted = F.T @ hull_w
    hull_resid = hull_fitted - f_t
    d_star = float(np.linalg.norm(hull_resid * inv_sig))

    if bool(np.any(ell > 0.0)):
        floored_w, floored_kkt, floored_gap = _solve_simplex_qp_wolfe(
            F_tilde, f_star_tilde, ell, tol=tol
        )
        d_star_floored = float(np.linalg.norm((F.T @ floored_w - f_t) * inv_sig))
    else:
        floored_w, floored_kkt, floored_gap = hull_w.copy(), hull_kkt, hull_gap
        d_star_floored = d_star

    # 2. Target-matched simplex solution for requested (eta, lam_min).
    if eta == 0.0:
        lam_opt = floored_w.copy()
        log_lam_opt: np.ndarray | None = None
        kkt_res, fw_gap = floored_kkt, floored_gap
    else:
        u_warm = F_tilde.T @ floored_w - f_star_tilde
        lam_opt, log_lam_opt, kkt_res, fw_gap = _solve_kl_regularized(
            F_tilde, f_star_tilde, prior, float(eta), ell, tol=tol, u_init=u_warm
        )

    fitted = F.T @ lam_opt
    residual = fitted - f_t
    std_residual = residual * inv_sig
    d_fitted = float(np.linalg.norm(std_residual))
    target_se_norm = float(np.linalg.norm(se_vec * inv_sig))
    archive_se_omega_sq: np.ndarray | None = (
        np.sum((arch_se_mat * inv_sig[None, :]) ** 2, axis=1) if arch_se_mat is not None else None
    )
    archive_se_norm = compute_archive_se_norm(hull_w, archive_se_omega_sq)
    combined_se_norm = math.hypot(target_se_norm, archive_se_norm)
    verdict, ratio = classify_hull_feasibility(
        d_star,
        target_se_norm,
        archive_se_norm=archive_se_norm,
    )
    kl_val = _kl_divergence(lam_opt, prior, log_lam=log_lam_opt)
    obj_val = d_fitted * d_fitted + float(eta) * kl_val
    ess = 1.0 / max(float(np.dot(lam_opt, lam_opt)), 1.0e-30)
    cli_flags = format_league_cli_flags(lam_opt, opp_names, opp_ckpts, prune_below=prune_below)
    pl120_summary = _compute_pl120_total_summary(feat_names, f_t, fitted, hull_fitted)

    return MatchedLeagueResult(
        weights=lam_opt,
        hull_weights=hull_w,
        floored_hull_weights=floored_w,
        opponent_names=opp_names,
        opponent_ckpts=opp_ckpts,
        feature_names=feat_names,
        eta=float(eta),
        lam_0=prior,
        lam_min=ell,
        sigma_diag=sig,
        se_star=se_vec,
        d_star=d_star,
        d_star_floored=d_star_floored,
        d_fitted=d_fitted,
        se_norm=combined_se_norm,
        target_se_norm=target_se_norm,
        archive_se_norm=archive_se_norm,
        combined_se_norm=combined_se_norm,
        feasibility_ratio=ratio,
        verdict=verdict,
        objective=obj_val,
        kl_div=kl_val,
        ess=ess,
        fitted_signature=fitted,
        target_signature=f_t,
        residual=residual,
        standardized_residual=std_residual,
        hull_residual=hull_resid,
        kkt_residual=kkt_res,
        fw_gap=fw_gap,
        hull_kkt_residual=hull_kkt,
        hull_fw_gap=hull_gap,
        cli_flags=cli_flags,
        pl120_total_summary=pl120_summary,
    )


def _select_weighted_feature_indices(
    feature_names: Sequence[str],
    weighted_features: Sequence[str] | None,
) -> list[int]:
    """Select column indices matching `weighted_features` (by exact or base feature name)."""
    if weighted_features is None:
        return list(range(len(feature_names)))
    allowed = set(weighted_features)
    indices = [
        i
        for i, name in enumerate(feature_names)
        if (name in allowed) or (name.rpartition(".")[2] in allowed)
    ]
    if not indices:
        raise ValueError(
            f"No signature features matched weighted_features={list(weighted_features)!r}"
        )
    return indices


def fit_matched_league_from_signatures(
    archive_sigs: Sequence[OpponentSignature],
    target_sigs: Sequence[OpponentSignature],
    *,
    target_weights: Sequence[float] | None = None,
    weighted_features: Sequence[str] | None = DEFAULT_WEIGHTED_FEATURES,
    sigma_diag: np.ndarray | None = None,
    lam_0: np.ndarray | None = None,
    eta: float = 0.1,
    lam_min: float | np.ndarray = 0.0,
    prune_below: float = 0.0,
) -> MatchedLeagueResult:
    """Convenience wrapper fitting `archive_sigs` to combined `target_sigs`.

    Defaults to `DEFAULT_WEIGHTED_FEATURES` (excludes collinear `pl120_total` from Omega so PL120
    is never double-weighted) while propagating both target and archive estimation SEs into the
    convex-hull feasibility test and preserving `pl120_total` in the algebraic consistency summary.
    """
    if not archive_sigs:
        raise ValueError("archive_sigs must be non-empty")
    f_star_full, se_star_full, feat_names_full = combine_target_signatures(
        target_sigs, weights=target_weights
    )
    for sig in archive_sigs:
        if sig.feature_names != feat_names_full:
            raise ValueError(
                f"Archive signature {sig.label!r} features do not match target features"
            )
    F_full = np.stack([s.values for s in archive_sigs], axis=0)
    arch_se_full = np.stack([s.se for s in archive_sigs], axis=0)

    sel_idx = _select_weighted_feature_indices(feat_names_full, weighted_features)
    F_mat = F_full[:, sel_idx]
    arch_se_mat = arch_se_full[:, sel_idx]
    f_star = f_star_full[sel_idx]
    se_star = se_star_full[sel_idx]
    feat_names = tuple(feat_names_full[i] for i in sel_idx)

    res = solve_matched_league_weights(
        F_mat,
        f_star,
        sigma_diag=sigma_diag,
        se_star=se_star,
        archive_se=arch_se_mat,
        lam_0=lam_0,
        eta=eta,
        lam_min=lam_min,
        feature_names=feat_names,
        opponent_names=[s.label for s in archive_sigs],
        opponent_ckpts=[s.opp_ckpt for s in archive_sigs],
        prune_below=prune_below,
    )

    # Cross-check derived `pl120_total = first + top2 + avoid4` against raw signature `pl120_total`.
    raw_target_totals: dict[str, float] = {}
    raw_fitted_totals: dict[str, float] = {}
    fitted_full = F_full.T @ res.weights
    for i, name in enumerate(feat_names_full):
        prefix, _, base = name.rpartition(".")
        if base == "pl120_total":
            dir_key = prefix or "default"
            raw_target_totals[dir_key] = float(f_star_full[i])
            raw_fitted_totals[dir_key] = float(fitted_full[i])
    if raw_target_totals:
        enriched_summary = _compute_pl120_total_summary(
            res.feature_names,
            res.target_signature,
            res.fitted_signature,
            res.target_signature + res.hull_residual,
            raw_target_totals=raw_target_totals,
            raw_fitted_totals=raw_fitted_totals,
        )
        res = MatchedLeagueResult(
            weights=res.weights,
            hull_weights=res.hull_weights,
            floored_hull_weights=res.floored_hull_weights,
            opponent_names=res.opponent_names,
            opponent_ckpts=res.opponent_ckpts,
            feature_names=res.feature_names,
            eta=res.eta,
            lam_0=res.lam_0,
            lam_min=res.lam_min,
            sigma_diag=res.sigma_diag,
            se_star=res.se_star,
            d_star=res.d_star,
            d_star_floored=res.d_star_floored,
            d_fitted=res.d_fitted,
            se_norm=res.se_norm,
            target_se_norm=res.target_se_norm,
            archive_se_norm=res.archive_se_norm,
            combined_se_norm=res.combined_se_norm,
            feasibility_ratio=res.feasibility_ratio,
            verdict=res.verdict,
            objective=res.objective,
            kl_div=res.kl_div,
            ess=res.ess,
            fitted_signature=res.fitted_signature,
            target_signature=res.target_signature,
            residual=res.residual,
            standardized_residual=res.standardized_residual,
            hull_residual=res.hull_residual,
            kkt_residual=res.kkt_residual,
            fw_gap=res.fw_gap,
            hull_kkt_residual=res.hull_kkt_residual,
            hull_fw_gap=res.hull_fw_gap,
            cli_flags=res.cli_flags,
            pl120_total_summary=enriched_summary,
        )
    return res


def format_result_report(res: MatchedLeagueResult, *, top_k_residuals: int = 8) -> str:
    """Format a compact human-readable report of weights, hull verdict, and top residuals."""
    ratio_str = f"{res.feasibility_ratio:.3f}x" if math.isfinite(res.feasibility_ratio) else "inf"
    lines = [
        (
            f"Verdict: {res.verdict} (d_star={res.d_star:.4f}, "
            f"combined_se={res.combined_se_norm:.4f} "
            f"[target={res.target_se_norm:.4f}, archive={res.archive_se_norm:.4f}], "
            f"ratio={ratio_str})"
        ),
        (
            f"Fit: eta={res.eta:g} | d_fitted={res.d_fitted:.4f} | obj={res.objective:.4f} | "
            f"KL={res.kl_div:.4f} | ESS={res.ess:.3f}/{len(res.opponent_names)}"
        ),
        (
            f"Optimality: kkt={res.kkt_residual:.2e} (fw_gap={res.fw_gap:.2e}) | "
            f"hull_kkt={res.hull_kkt_residual:.2e} (hull_gap={res.hull_fw_gap:.2e})"
        ),
        "Weights (fitted vs hull vs prior):",
    ]
    for name, w, hw, p0, lb in zip(
        res.opponent_names, res.weights, res.hull_weights, res.lam_0, res.lam_min
    ):
        lines.append(f"  {name:<18s} lam={w:.6f}  hull={hw:.6f}  prior={p0:.4f}  min={lb:.4f}")
    if res.pl120_total_summary:
        lines.append("PL120 total consistency (derived first+top2+avoid4, excluded from Omega):")
        for dkey, rec in res.pl120_total_summary.items():
            lines.append(
                f"  {dkey:<10s} target={rec['target_pl120_total']:+8.4f} "
                f"fit={rec['fitted_pl120_total']:+8.4f} "
                f"resid={rec['residual']:+8.4f}"
            )
    order = np.argsort(-np.abs(res.standardized_residual))[
        : min(top_k_residuals, len(res.feature_names))
    ]
    lines.append("Largest standardized residuals (fitted - target):")
    for idx in order:
        i = int(idx)
        lines.append(
            f"  {res.feature_names[i]:<32s} target={res.target_signature[i]:+8.4f} "
            f"fit={res.fitted_signature[i]:+8.4f} resid={res.residual[i]:+8.4f} "
            f"z={res.standardized_residual[i]:+6.2f}"
        )
    lines.append(f"CLI: {res.cli_flags}")
    return "\n".join(lines)


def _run_self_test(summary_path: Path) -> None:
    """Pure-CPU mathematical verification suite covering §4.1-§4.2 invariants and live JSONs."""
    rng = np.random.default_rng(20261227)

    # Test 1: Interior target recovery (eta -> 0), exact KKT at eta > 0, and active floor lam_min.
    m1, d1 = 5, 8
    F1 = rng.normal(loc=0.0, scale=1.5, size=(m1, d1))
    # Guarantee full affine independence of rows.
    F1[:m1, :m1] += 2.0 * np.eye(m1)
    lam_true = np.array([0.08, 0.37, 0.15, 0.28, 0.12], dtype=np.float64)
    lam_0 = np.array([0.25, 0.15, 0.20, 0.25, 0.15], dtype=np.float64)
    sigma1 = np.linspace(0.5, 2.0, d1)
    f_star_int = F1.T @ lam_true

    res_zero = solve_matched_league_weights(
        F1,
        f_star_int,
        sigma_diag=sigma1,
        se_star=0.05 * sigma1,
        lam_0=lam_0,
        eta=0.0,
    )
    assert res_zero.d_star < 1.0e-11, f"Interior d_star too large: {res_zero.d_star}"
    assert res_zero.verdict == "REWEIGHT_SUFFICIENT", f"Unexpected verdict: {res_zero.verdict}"
    assert res_zero.hull_kkt_residual < 1.0e-10, f"Hull KKT failed: {res_zero.hull_kkt_residual}"
    assert float(np.max(np.abs(res_zero.weights - lam_true))) < 1.0e-10

    prev_err = float("inf")
    for eta_val in (2.0, 0.1, 1.0e-4, 1.0e-7):
        r_eta = solve_matched_league_weights(
            F1, f_star_int, sigma_diag=sigma1, se_star=0.05 * sigma1, lam_0=lam_0, eta=eta_val
        )
        assert r_eta.kkt_residual < 1.0e-9, f"KKT failed at eta={eta_val}: {r_eta.kkt_residual}"
        assert r_eta.fw_gap < 1.0e-9, f"FW gap failed at eta={eta_val}: {r_eta.fw_gap}"
        l1_err = float(np.sum(np.abs(r_eta.weights - lam_true)))
        assert l1_err <= prev_err + 1.0e-12, f"Non-monotone recovery: {l1_err} > {prev_err}"
        prev_err = l1_err
    assert prev_err < 1.0e-6, f"Failed to recover lam_true as eta->0: l1_err={prev_err}"

    # Active floor constraint test (slot 0 has true weight 0.08, force floor 0.15 so it binds!).
    floor_vec = np.array([0.15, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
    for eta_floor in (0.0, 0.05, 1.0e-3):
        r_fl = solve_matched_league_weights(
            F1,
            f_star_int,
            sigma_diag=sigma1,
            se_star=0.05 * sigma1,
            lam_0=lam_0,
            eta=eta_floor,
            lam_min=floor_vec,
        )
        assert bool(np.all(r_fl.weights >= floor_vec - 1.0e-12))
        assert abs(float(np.sum(r_fl.weights)) - 1.0) < 1.0e-12
        assert r_fl.kkt_residual < 1.0e-9, (
            f"Floored KKT failed (eta={eta_floor}): {r_fl.kkt_residual}"
        )
        assert abs(float(r_fl.weights[0]) - 0.15) < 1.0e-9, "Expected floor to bind on slot 0"

    # Test 2: Exterior target outside conv(F) with closed-form projection and all 3 verdicts.
    F_ext = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    lam_proj_exact = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    delta_out = 3.0
    f_star_ext = F_ext.T @ lam_proj_exact + np.array([0.0, 0.0, 0.0, delta_out], dtype=np.float64)
    sigma_ext = np.ones((4,), dtype=np.float64)

    for se_scale, expected_verdict in (
        (delta_out / (1.0 * 2.0), "REWEIGHT_SUFFICIENT"),  # se_norm = 3.0 -> ratio = 1.0
        (delta_out / (1.75 * 2.0), "BORDERLINE"),  # se_norm = 3.0/1.75 -> ratio = 1.75
        (delta_out / (3.0 * 2.0), "ARCHIVE_MISSING_CHALLENGE"),  # se_norm = 1.0 -> ratio = 3.0
    ):
        r_ext = solve_matched_league_weights(
            F_ext,
            f_star_ext,
            sigma_diag=sigma_ext,
            se_star=np.full((4,), se_scale, dtype=np.float64),
            eta=0.05,
        )
        assert abs(r_ext.d_star - delta_out) < 1.0e-12, f"d_star={r_ext.d_star} != {delta_out}"
        assert float(np.max(np.abs(r_ext.hull_weights - lam_proj_exact))) < 1.0e-12
        assert abs(float(r_ext.hull_residual[3]) + delta_out) < 1.0e-12
        assert r_ext.verdict == expected_verdict, (
            f"Expected {expected_verdict}, got {r_ext.verdict} (ratio={r_ext.feasibility_ratio})"
        )
        assert r_ext.kkt_residual < 1.0e-9
        assert r_ext.hull_kkt_residual < 1.0e-10
        assert 1.0 <= r_ext.ess <= 3.0 + 1.0e-12
        assert r_ext.kl_div >= 0.0
        assert "--league-ckpts" in r_ext.cli_flags and "--league-opp-weights" in r_ext.cli_flags

    # Test 3: Boundary-active tiny-eta underflow stability, mixed floor, and rank-deficient archive.
    F_deg = rng.normal(size=(10, 4))
    F_deg[9] = F_deg[0]  # Exact duplicate opponent
    f_deg_out = np.array([4.0, -3.0, 2.5, -1.5], dtype=np.float64)
    for eta_deg in (0.0, 1.0e-7, 1.0e-5, 0.25):
        r_deg = solve_matched_league_weights(F_deg, f_deg_out, eta=eta_deg)
        assert r_deg.kkt_residual < 1.0e-9, (
            f"Degenerate KKT failed (eta={eta_deg}): {r_deg.kkt_residual}"
        )
        assert r_deg.hull_kkt_residual < 1.0e-10
    mixed_floor = np.array([0.10, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    r_mix = solve_matched_league_weights(F_deg, f_deg_out, eta=1.0e-4, lam_min=mixed_floor)
    assert bool(np.all(r_mix.weights >= mixed_floor - 1.0e-12))
    assert r_mix.kkt_residual < 1.0e-9, f"Mixed-floor tiny-eta KKT failed: {r_mix.kkt_residual}"

    # Verify negate=True fallback when pl120_total is omitted from pl120_decomp.
    neg_vals, _ = _extract_pl120_block(
        {"pl120_decomp": {"pl120_first": 1.0, "pl120_top2": 2.0, "pl120_avoid4": 3.0}},
        games=2048,
        negate=True,
        use_raw=False,
    )
    assert neg_vals == (-6.0, -1.0, -2.0, -3.0), f"Unexpected negated pl120 fallback: {neg_vals}"

    # Test 3b (P1 #7a): Noisy archive estimation SE prevents false ARCHIVE_MISSING_CHALLENGE.
    # Without archive SE: d_star=3.0, target_se_norm=1.0 -> ratio=3.0 -> ARCHIVE_MISSING_CHALLENGE.
    # With noisy archive SEs (se_j_omega_sq = 10.0 on each of 3 opponents, hull_w=[0.5,0.3,0.2]):
    # archive_se_norm = sqrt((0.25 + 0.09 + 0.04) * 10.0) = sqrt(3.8) ≈ 1.9494,
    # combined_se_norm = hypot(1.0, sqrt(3.8)) = sqrt(4.8) ≈ 2.1909 -> ratio ≈ 1.369 <= 1.5!
    arch_se_noisy = np.full((3, 4), math.sqrt(10.0 / 4.0), dtype=np.float64)
    r_noisy_arch = solve_matched_league_weights(
        F_ext,
        f_star_ext,
        sigma_diag=sigma_ext,
        se_star=np.full((4,), 0.5, dtype=np.float64),  # target_se_norm = 1.0
        archive_se=arch_se_noisy,
        eta=0.05,
    )
    exp_arch_se = math.sqrt((0.5**2 + 0.3**2 + 0.2**2) * 10.0)
    exp_comb_se = math.hypot(1.0, exp_arch_se)
    assert abs(r_noisy_arch.target_se_norm - 1.0) < 1.0e-12
    assert abs(r_noisy_arch.archive_se_norm - exp_arch_se) < 1.0e-12
    assert abs(r_noisy_arch.combined_se_norm - exp_comb_se) < 1.0e-12
    assert abs(r_noisy_arch.feasibility_ratio - (delta_out / exp_comb_se)) < 1.0e-12
    assert r_noisy_arch.verdict == "REWEIGHT_SUFFICIENT", (
        f"Expected noisy archive SE to prevent false ARCHIVE_MISSING_CHALLENGE, "
        f"got {r_noisy_arch.verdict} (ratio={r_noisy_arch.feasibility_ratio:.3f})"
    )
    r_noisy_dict = r_noisy_arch.to_dict()
    assert abs(r_noisy_dict["target_se_norm"] - 1.0) < 1.0e-12
    assert abs(r_noisy_dict["archive_se_norm"] - exp_arch_se) < 1.0e-12
    assert abs(r_noisy_dict["combined_se_norm"] - exp_comb_se) < 1.0e-12
    v_direct, ratio_direct = classify_hull_feasibility(
        delta_out,
        1.0,
        lam=lam_proj_exact,
        archive_se_omega_sq=[10.0, 10.0, 10.0],
    )
    assert v_direct == "REWEIGHT_SUFFICIENT" and abs(ratio_direct - delta_out / exp_comb_se) < 1e-12

    # Test 3c (P1 #7b): Non-collinear DEFAULT_WEIGHTED_FEATURES basis excludes pl120_total from
    # Omega while keeping pl120_total computed and consistent in signatures and summary reports.
    assert "pl120_total" in BASE_SIGNATURE_FEATURES and len(BASE_SIGNATURE_FEATURES) == 15
    assert "pl120_total" not in DEFAULT_WEIGHTED_FEATURES and len(DEFAULT_WEIGHTED_FEATURES) == 14
    synth_counts = {
        "s1_2nd_count": 200.0,
        "s1_3rd_count": 200.0,
        "s1_2nd_to_4th_count": 30.0,
        "s1_3rd_to_4th_count": 60.0,
        "s4_4th_count": 250.0,
        "s4_4th_stay_count": 150.0,
        "s4_23_to_4th_count": 80.0,
        "dealins": 1000.0,
        "dealin_rank_drop": 400.0,
        "dealin_drop_to_4th": 180.0,
        "kyokus": 8000.0,
    }

    def _make_synth_sig(label: str, pl3: tuple[float, float, float]) -> OpponentSignature:
        pl_tot = sum(pl3)
        ds = _build_direction_signature(
            "1v3",
            pl_vals=(pl_tot, pl3[0], pl3[1], pl3[2]),
            pl_ses=(2.0, 1.0, 1.0, 1.0),
            counts=synth_counts,
            games=1024,
            seat_games=1024,
            pl120_source="synthetic",
        )
        return OpponentSignature(
            label=label,
            opp_ckpt=f"{label}.safetensors",
            source_path="",
            direction_mode="1v3",
            feature_names=tuple(f"1v3.{n}" for n in BASE_SIGNATURE_FEATURES),
            values=ds.values.copy(),
            se=ds.se.copy(),
            by_direction={"1v3": ds},
            games_1v3=1024,
            games_3v1=0,
            pl120_dir_split_exact=True,
        )

    s_a1 = _make_synth_sig("arch_a", (4.0, 6.0, 2.0))
    s_a2 = _make_synth_sig("arch_b", (-4.0, -6.0, -2.0))
    s_tgt = _make_synth_sig("target", (2.0, 3.0, 1.0))
    # All 11 combat features match identically; target shifts +1.0 on each of the 3 PL120 components
    # relative to the archive midpoint (0,0,0), wait: tgt=(2,3,1) is exact 0.75*a1 + 0.25*a2!
    # Shift target outside hull purely in PL120 so d_star measures exact PL120 weighting.
    s_tgt_out = _make_synth_sig("target_out", (5.0, 7.0, 3.0))  # +1 on each of 3 PL120 comps vs a1
    r_noncol = fit_matched_league_from_signatures([s_a1, s_a2], [s_tgt_out], eta=0.0)
    r_collinear = fit_matched_league_from_signatures(
        [s_a1, s_a2], [s_tgt_out], weighted_features=BASE_SIGNATURE_FEATURES, eta=0.0
    )
    assert len(r_noncol.feature_names) == 14
    assert all(not n.endswith("pl120_total") for n in r_noncol.feature_names)
    # Non-collinear d_star^2 = (1/1)^2 + (1/1)^2 + (1/1)^2 = 3.0 (no extra (3/2)^2=2.25 double count!)
    assert abs(r_noncol.d_star - math.sqrt(3.0)) < 1.0e-12
    assert abs(r_collinear.d_star - math.sqrt(3.0 + (3.0 / 2.0) ** 2)) < 1.0e-12
    assert r_noncol.d_star < r_collinear.d_star
    assert "1v3" in r_noncol.pl120_total_summary
    assert abs(r_noncol.pl120_total_summary["1v3"]["target_pl120_total"] - 15.0) < 1.0e-12
    assert abs(r_noncol.pl120_total_summary["1v3"]["fitted_pl120_total"] - 12.0) < 1.0e-12
    assert r_noncol.pl120_total_summary["1v3"]["target_algebraic_err"] < 1.0e-12
    assert r_noncol.pl120_total_summary["1v3"]["fitted_algebraic_err"] < 1.0e-12
    # Exact interior recovery on non-collinear basis: 0.75 * arch_a + 0.25 * arch_b == target.
    r_synth_int = fit_matched_league_from_signatures([s_a1, s_a2], [s_tgt], eta=0.0)
    assert r_synth_int.d_star < 1.0e-12
    assert abs(float(r_synth_int.weights[0]) - 0.75) < 1.0e-12

    # Test 4: Live JSON extraction & strict linearity audit on avoid4_summary.json (if present).
    live_msg = "skipped (file not found)"
    if summary_path.is_file():
        sigs_full = load_signatures_from_summary(
            summary_path, direction="both", resolve_sibling_json=True
        )
        sigs_sum = load_signatures_from_summary(
            summary_path, direction="both", resolve_sibling_json=False
        )
        assert len(sigs_full) == 3, f"Expected 3 bots, got {list(sigs_full.keys())}"
        for name, sig in sigs_full.items():
            assert sig.values.shape == (30,) and sig.se.shape == (30,)
            assert bool(np.all(np.isfinite(sig.values)))
            assert bool(np.all(np.isfinite(sig.se))) and bool(np.all(sig.se > 0.0))
            assert sig.pl120_dir_split_exact, f"Expected exact dir split for {name}"
            # Verify exact PL120 3-threshold conservation on both directions.
            for dkey in ("1v3", "3v1"):
                dv = sig.by_direction[dkey].values
                assert abs(dv[0] - (dv[1] + dv[2] + dv[3])) < 1.0e-10
            # Verify exact combat-feature agreement between sibling JSON and summary-only extraction.
            s_only = sigs_sum[name]
            assert bool(np.all(np.isfinite(s_only.values)))
            for dkey in ("1v3", "3v1"):
                c_diff = float(
                    np.max(
                        np.abs(
                            sig.by_direction[dkey].values[4:] - s_only.by_direction[dkey].values[4:]
                        )
                    )
                )
                assert c_diff < 1.0e-12, f"Combat mismatch for {name}.{dkey}: {c_diff}"

        # Verify exact linear expectation under match-start mixing across all 3 real bots.
        bot_order = sorted(sigs_full.keys())
        mix_lam = np.array([0.2, 0.5, 0.3], dtype=np.float64)
        for dkey in ("1v3", "3v1"):
            mix_counts: dict[str, float] = {}
            for k in sigs_full[bot_order[0]].by_direction[dkey].raw_counts:
                if k in ("games", "seat_games"):
                    continue
                mix_counts[k] = sum(
                    float(mix_lam[i]) * sigs_full[b].by_direction[dkey].raw_counts[k]
                    for i, b in enumerate(bot_order)
                )
            seat_g = sigs_full[bot_order[0]].by_direction[dkey].seat_games
            assert all(sigs_full[b].by_direction[dkey].seat_games == seat_g for b in bot_order)
            expected_combat = np.array(
                [
                    mix_counts["s1_2nd_count"] / seat_g,
                    mix_counts["s1_3rd_count"] / seat_g,
                    mix_counts["s1_2nd_to_4th_count"] / seat_g,
                    mix_counts["s1_3rd_to_4th_count"] / seat_g,
                    mix_counts["s4_4th_count"] / seat_g,
                    mix_counts["s4_4th_stay_count"] / seat_g,
                    mix_counts["s4_23_to_4th_count"] / seat_g,
                    mix_counts["dealins"] / seat_g,
                    mix_counts["dealin_rank_drop"] / seat_g,
                    mix_counts["dealin_drop_to_4th"] / seat_g,
                    mix_counts["kyokus"] / seat_g,
                ],
                dtype=np.float64,
            )
            lin_combat = sum(
                float(mix_lam[i]) * sigs_full[b].by_direction[dkey].values[4:]
                for i, b in enumerate(bot_order)
            )
            assert float(np.max(np.abs(expected_combat - lin_combat))) < 1.0e-13

        # End-to-end live fit check: archive=[mortal0308, epsilon760] vs target=hydra711.
        live_res = fit_matched_league_from_signatures(
            [sigs_full["mortal0308"], sigs_full["epsilon760"]],
            [sigs_full["hydra711"]],
            eta=0.1,
        )
        assert len(live_res.feature_names) == 28
        assert all(not n.endswith("pl120_total") for n in live_res.feature_names)
        assert live_res.archive_se_norm > 0.0
        assert (
            abs(
                live_res.combined_se_norm
                - math.hypot(live_res.target_se_norm, live_res.archive_se_norm)
            )
            < 1.0e-12
        )
        assert set(live_res.pl120_total_summary) == {"1v3", "3v1"}
        for d_rec in live_res.pl120_total_summary.values():
            assert d_rec["target_algebraic_err"] < 1.0e-10
            assert d_rec["fitted_algebraic_err"] < 1.0e-10
        assert live_res.kkt_residual < 1.0e-9 and live_res.hull_kkt_residual < 1.0e-9
        live_msg = (
            f"3 bots OK (30D sig / 28D weighted non-collinear, linear-mixing err<1e-13; "
            f"[mortal,eps]->h711: {live_res.verdict}, d*={live_res.d_star:.3f}, "
            f"comb_se={live_res.combined_se_norm:.3f} "
            f"[tgt={live_res.target_se_norm:.3f}, arch={live_res.archive_se_norm:.3f}], "
            f"ratio={live_res.feasibility_ratio:.2f}x, "
            f"ESS={live_res.ess:.2f}, kkt={live_res.kkt_residual:.1e})"
        )

    print("SELF-TEST PASSED:")
    print(
        f"  [1] Interior recovery (eta->0) & active floor KKT: PASS (final L1 err={prev_err:.2e})"
    )
    print("  [2] Exterior projection & 3-band verdict logic:    PASS (d* err<1e-12, KKT<1e-9)")
    print(
        "  [3] Rank-deficient / archive SE / non-collinear:   PASS (P1 #7a/#7b verified, KKT<1e-9)"
    )
    print(f"  [4] Live avoid4_summary.json check:                PASS ({live_msg})")


def _parse_labeled_path(spec: str) -> tuple[str | None, Path]:
    if "=" in spec and not Path(spec).exists():
        lbl, raw_p = spec.split("=", 1)
        return lbl.strip() or None, Path(raw_p.strip())
    return None, Path(spec.strip())


def _parse_float_csv(raw: str) -> list[float]:
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fit Report #7 §4.1-§4.2 placement-matched historical league weights."
    )
    p.add_argument("--self-test", action="store_true", help="Run pure-CPU verification suite")
    p.add_argument(
        "--summary-json",
        default="",
        help="Optional avoid4_summary.json path (used with --archive-bots / --target-bots)",
    )
    p.add_argument(
        "--archive-bots",
        default="",
        help="Comma-separated bot names from --summary-json to use as archive opponents",
    )
    p.add_argument(
        "--target-bots",
        default="",
        help="Comma-separated bot names from --summary-json to combine into f_star",
    )
    p.add_argument(
        "--archive-jsons",
        nargs="*",
        default=[],
        help="Archive eval_ext_tpu.py JSON paths (optional label=path syntax)",
    )
    p.add_argument(
        "--target-jsons",
        nargs="*",
        default=[],
        help="External target eval_ext_tpu.py JSON paths (optional label=path syntax)",
    )
    p.add_argument("--target-weights", default="", help="Comma-separated weights for target bots")
    p.add_argument(
        "--direction",
        default="both",
        choices=("both", "1v3", "3v1", "pooled"),
        help="Direction signature layout (default: both = 30D full sig / 28D weighted non-collinear)",
    )
    p.add_argument("--eta", type=float, default=0.1, help="KL regularization weight eta >= 0")
    p.add_argument("--lam-0", default="", help="Comma-separated prior distribution lam_0")
    p.add_argument(
        "--lam-min",
        default="0.0",
        help="Scalar or comma-separated minimum weight floor lam_min",
    )
    p.add_argument(
        "--use-raw-pl120",
        action="store_true",
        help="Use unadjusted raw_pl120_decomp instead of AIVAT pl120_decomp",
    )
    p.add_argument(
        "--no-resolve-siblings",
        action="store_true",
        help="Do not resolve sibling avoid4_*.json files from --summary-json",
    )
    p.add_argument(
        "--prune-below",
        type=float,
        default=0.0,
        help="Drop slots with weight < prune_below when formatting CLI flags",
    )
    p.add_argument("--out-json", default="", help="Optional output path for full JSON result")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        repo_root = Path(__file__).resolve().parents[3]
        summary_p = (
            Path(args.summary_json) if args.summary_json else (repo_root / _DEFAULT_SUMMARY_REL)
        )
        _run_self_test(summary_p)
        return 0

    direction: DirectionMode = args.direction
    archive_sigs: list[OpponentSignature] = []
    target_sigs: list[OpponentSignature] = []

    if args.summary_json:
        all_sigs = load_signatures_from_summary(
            args.summary_json,
            direction=direction,
            resolve_sibling_json=not args.no_resolve_siblings,
            use_raw_pl120=args.use_raw_pl120,
        )
        if args.archive_bots:
            for b in (t.strip() for t in args.archive_bots.split(",") if t.strip()):
                archive_sigs.append(all_sigs[b])
        if args.target_bots:
            for b in (t.strip() for t in args.target_bots.split(",") if t.strip()):
                target_sigs.append(all_sigs[b])

    for spec in args.archive_jsons:
        lbl, path = _parse_labeled_path(spec)
        archive_sigs.append(
            extract_opponent_signature(
                path, direction=direction, label=lbl, use_raw_pl120=args.use_raw_pl120
            )
        )
    for spec in args.target_jsons:
        lbl, path = _parse_labeled_path(spec)
        target_sigs.append(
            extract_opponent_signature(
                path, direction=direction, label=lbl, use_raw_pl120=args.use_raw_pl120
            )
        )

    if not archive_sigs or not target_sigs:
        print(
            "Error: provide archive and target inputs via --archive-jsons/--target-jsons "
            "or --summary-json with --archive-bots/--target-bots (or pass --self-test).",
            file=sys.stderr,
        )
        return 2

    target_w = _parse_float_csv(args.target_weights) if args.target_weights.strip() else None
    lam_0 = (
        np.asarray(_parse_float_csv(args.lam_0), dtype=np.float64) if args.lam_0.strip() else None
    )
    lam_min_vals = _parse_float_csv(args.lam_min)
    lam_min: float | np.ndarray = (
        lam_min_vals[0] if len(lam_min_vals) == 1 else np.asarray(lam_min_vals, dtype=np.float64)
    )

    res = fit_matched_league_from_signatures(
        archive_sigs,
        target_sigs,
        target_weights=target_w,
        lam_0=lam_0,
        eta=float(args.eta),
        lam_min=lam_min,
        prune_below=float(args.prune_below),
    )
    print(format_result_report(res))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
