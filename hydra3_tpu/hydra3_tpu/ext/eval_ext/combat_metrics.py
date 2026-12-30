"""Combat telemetry counters, PL120 decomposition, and metrics block records."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hydra3_tpu.ext.eval_ext.config import (
    AIVAT_CHANNELS,
    K_EVAL_COMBAT_SLOTS,
    EvalAivatFitDiag,
)


@dataclass
class EvalCombatCounts:
    """31 exact kyoku/hanchan combat, Oorasu, and Report #6 §18.5 Avoid4 counters."""

    kyokus: int = 0
    wins: int = 0
    tsumos: int = 0
    dealins: int = 0
    riichis: int = 0
    calls: int = 0
    dama_wins: int = 0
    win_pts_sum: int = 0
    dealin_pts_sum: int = 0
    oorasu_4th_wins: int = 0
    cert_bottom_wins: int = 0
    s1_2nd_count: int = 0
    s1_2nd_to_4th_count: int = 0
    s4_4th_count: int = 0
    s4_4th_escape_count: int = 0
    # Deep Report #6 §18.5 — 5-Bucket Avoid4 Diagnostic (slots 15..30; Bucket 2 uses 13..14)
    s1_3rd_count: int = 0
    s1_3rd_to_4th_count: int = 0
    kyoku_2nd3rd_count: int = 0
    kyoku_2nd3rd_to_4th_count: int = 0
    s4_2nd3rd_count: int = 0
    s4_2nd3rd_to_4th_count: int = 0
    non1st_wins: int = 0
    win_no_rank_improve: int = 0
    oorasu_non1st_wins: int = 0
    oorasu_win_no_rank_improve: int = 0
    dealer_kyokus: int = 0
    dealer_ext: int = 0
    dealer_4th_kyokus: int = 0
    dealer_4th_ext: int = 0
    dealin_rank_drop: int = 0
    dealin_drop_to_4th: int = 0

    @classmethod
    def from_array(cls, raw: Sequence[int] | np.ndarray | None) -> EvalCombatCounts:
        if raw is None:
            return cls()
        arr = [int(x) for x in raw]
        if len(arr) < K_EVAL_COMBAT_SLOTS:
            arr.extend([0] * (K_EVAL_COMBAT_SLOTS - len(arr)))
        return cls(
            kyokus=arr[0],
            wins=arr[1],
            tsumos=arr[2],
            dealins=arr[3],
            riichis=arr[4],
            calls=arr[5],
            dama_wins=arr[6],
            win_pts_sum=arr[7],
            dealin_pts_sum=arr[8],
            oorasu_4th_wins=arr[9],
            cert_bottom_wins=arr[10],
            s1_2nd_count=arr[11],
            s1_2nd_to_4th_count=arr[12],
            s4_4th_count=arr[13],
            s4_4th_escape_count=arr[14],
            s1_3rd_count=arr[15],
            s1_3rd_to_4th_count=arr[16],
            kyoku_2nd3rd_count=arr[17],
            kyoku_2nd3rd_to_4th_count=arr[18],
            s4_2nd3rd_count=arr[19],
            s4_2nd3rd_to_4th_count=arr[20],
            non1st_wins=arr[21],
            win_no_rank_improve=arr[22],
            oorasu_non1st_wins=arr[23],
            oorasu_win_no_rank_improve=arr[24],
            dealer_kyokus=arr[25],
            dealer_ext=arr[26],
            dealer_4th_kyokus=arr[27],
            dealer_4th_ext=arr[28],
            dealin_rank_drop=arr[29],
            dealin_drop_to_4th=arr[30],
        )

    def __add__(self, other: EvalCombatCounts) -> EvalCombatCounts:
        return EvalCombatCounts(
            kyokus=self.kyokus + other.kyokus,
            wins=self.wins + other.wins,
            tsumos=self.tsumos + other.tsumos,
            dealins=self.dealins + other.dealins,
            riichis=self.riichis + other.riichis,
            calls=self.calls + other.calls,
            dama_wins=self.dama_wins + other.dama_wins,
            win_pts_sum=self.win_pts_sum + other.win_pts_sum,
            dealin_pts_sum=self.dealin_pts_sum + other.dealin_pts_sum,
            oorasu_4th_wins=self.oorasu_4th_wins + other.oorasu_4th_wins,
            cert_bottom_wins=self.cert_bottom_wins + other.cert_bottom_wins,
            s1_2nd_count=self.s1_2nd_count + other.s1_2nd_count,
            s1_2nd_to_4th_count=self.s1_2nd_to_4th_count + other.s1_2nd_to_4th_count,
            s4_4th_count=self.s4_4th_count + other.s4_4th_count,
            s4_4th_escape_count=self.s4_4th_escape_count + other.s4_4th_escape_count,
            s1_3rd_count=self.s1_3rd_count + other.s1_3rd_count,
            s1_3rd_to_4th_count=self.s1_3rd_to_4th_count + other.s1_3rd_to_4th_count,
            kyoku_2nd3rd_count=self.kyoku_2nd3rd_count + other.kyoku_2nd3rd_count,
            kyoku_2nd3rd_to_4th_count=(
                self.kyoku_2nd3rd_to_4th_count + other.kyoku_2nd3rd_to_4th_count
            ),
            s4_2nd3rd_count=self.s4_2nd3rd_count + other.s4_2nd3rd_count,
            s4_2nd3rd_to_4th_count=self.s4_2nd3rd_to_4th_count + other.s4_2nd3rd_to_4th_count,
            non1st_wins=self.non1st_wins + other.non1st_wins,
            win_no_rank_improve=self.win_no_rank_improve + other.win_no_rank_improve,
            oorasu_non1st_wins=self.oorasu_non1st_wins + other.oorasu_non1st_wins,
            oorasu_win_no_rank_improve=(
                self.oorasu_win_no_rank_improve + other.oorasu_win_no_rank_improve
            ),
            dealer_kyokus=self.dealer_kyokus + other.dealer_kyokus,
            dealer_ext=self.dealer_ext + other.dealer_ext,
            dealer_4th_kyokus=self.dealer_4th_kyokus + other.dealer_4th_kyokus,
            dealer_4th_ext=self.dealer_4th_ext + other.dealer_4th_ext,
            dealin_rank_drop=self.dealin_rank_drop + other.dealin_rank_drop,
            dealin_drop_to_4th=self.dealin_drop_to_4th + other.dealin_drop_to_4th,
        )


def combat_counts_to_dict(c: EvalCombatCounts) -> dict[str, Any]:
    """Convert `EvalCombatCounts` to exact CUDA `write_eval_json` `combat` dictionary."""

    def _div(num: int, den: int) -> float:
        return (float(num) / float(den)) if den > 0 else 0.0

    riichi_r = _div(c.riichis, c.kyokus)
    call_r = _div(c.calls, c.kyokus)
    s1_2nd3rd = int(c.s1_2nd_count) + int(c.s1_3rd_count)
    s1_2nd3rd_to_4th = int(c.s1_2nd_to_4th_count) + int(c.s1_3rd_to_4th_count)
    dealin_non_rank_drop = max(0, int(c.dealins) - int(c.dealin_rank_drop))
    return {
        "rate_basis": "per_kyoku",
        "kyokus": int(c.kyokus),
        "wins": int(c.wins),
        "tsumos": int(c.tsumos),
        "dealins": int(c.dealins),
        "riichis": int(c.riichis),
        "calls": int(c.calls),
        "dama_wins": int(c.dama_wins),
        "oorasu_4th_wins": int(c.oorasu_4th_wins),
        "cert_bottom_wins": int(c.cert_bottom_wins),
        "s1_2nd_count": int(c.s1_2nd_count),
        "s1_2nd_to_4th_count": int(c.s1_2nd_to_4th_count),
        "s4_4th_count": int(c.s4_4th_count),
        "s4_4th_escape_count": int(c.s4_4th_escape_count),
        "win_rate": _div(c.wins, c.kyokus),
        "tsumo_rate": _div(c.tsumos, c.kyokus),
        "dealin_rate": _div(c.dealins, c.kyokus),
        "riichi_rate": riichi_r,
        "riichi_per_kyoku": riichi_r,
        "call_rate": call_r,
        "fuuro_per_kyoku": call_r,
        "dama_rate": _div(c.dama_wins, c.wins),
        "avg_win_pts": _div(c.win_pts_sum, c.wins),
        "avg_dealin_pts": _div(c.dealin_pts_sum, c.dealins),
        "cert_bottom_win_share": _div(c.cert_bottom_wins, c.oorasu_4th_wins),
        "s1_2nd_to_4th_rate": _div(c.s1_2nd_to_4th_count, c.s1_2nd_count),
        "s4_4th_escape_rate": _div(c.s4_4th_escape_count, c.s4_4th_count),
        "avoid4_buckets": {
            "b1_entry_4th": {
                "s1_2nd_count": int(c.s1_2nd_count),
                "s1_2nd_to_4th_count": int(c.s1_2nd_to_4th_count),
                "s1_2nd_to_4th_rate": _div(c.s1_2nd_to_4th_count, c.s1_2nd_count),
                "s1_3rd_count": int(c.s1_3rd_count),
                "s1_3rd_to_4th_count": int(c.s1_3rd_to_4th_count),
                "s1_3rd_to_4th_rate": _div(c.s1_3rd_to_4th_count, c.s1_3rd_count),
                "s1_2nd3rd_count": s1_2nd3rd,
                "s1_2nd3rd_to_4th_count": s1_2nd3rd_to_4th,
                "s1_2nd3rd_to_4th_rate": _div(s1_2nd3rd_to_4th, s1_2nd3rd),
                "kyoku_2nd3rd_count": int(c.kyoku_2nd3rd_count),
                "kyoku_2nd3rd_to_4th_count": int(c.kyoku_2nd3rd_to_4th_count),
                "kyoku_2nd3rd_to_4th_rate": _div(c.kyoku_2nd3rd_to_4th_count, c.kyoku_2nd3rd_count),
                "s4_2nd3rd_count": int(c.s4_2nd3rd_count),
                "s4_2nd3rd_to_4th_count": int(c.s4_2nd3rd_to_4th_count),
                "s4_2nd3rd_to_4th_rate": _div(c.s4_2nd3rd_to_4th_count, c.s4_2nd3rd_count),
            },
            "b2_oorasu_escape": {
                "s4_4th_count": int(c.s4_4th_count),
                "s4_4th_escape_count": int(c.s4_4th_escape_count),
                "s4_4th_escape_rate": _div(c.s4_4th_escape_count, c.s4_4th_count),
                "oorasu_4th_wins": int(c.oorasu_4th_wins),
                "cert_bottom_wins": int(c.cert_bottom_wins),
                "cert_bottom_win_share": _div(c.cert_bottom_wins, c.oorasu_4th_wins),
            },
            "b3_wins_no_rank_gain": {
                "non1st_wins": int(c.non1st_wins),
                "win_no_rank_improve": int(c.win_no_rank_improve),
                "win_no_rank_improve_rate": _div(c.win_no_rank_improve, c.non1st_wins),
                "oorasu_non1st_wins": int(c.oorasu_non1st_wins),
                "oorasu_win_no_rank_improve": int(c.oorasu_win_no_rank_improve),
                "oorasu_win_no_rank_improve_rate": _div(
                    c.oorasu_win_no_rank_improve, c.oorasu_non1st_wins
                ),
            },
            "b4_dealer_extension": {
                "dealer_kyokus": int(c.dealer_kyokus),
                "dealer_ext": int(c.dealer_ext),
                "dealer_ext_rate": _div(c.dealer_ext, c.dealer_kyokus),
                "dealer_4th_kyokus": int(c.dealer_4th_kyokus),
                "dealer_4th_ext": int(c.dealer_4th_ext),
                "dealer_4th_ext_rate": _div(c.dealer_4th_ext, c.dealer_4th_kyokus),
            },
            "b5_dealin_rank_impact": {
                "dealins": int(c.dealins),
                "dealin_rank_drop": int(c.dealin_rank_drop),
                "dealin_non_rank_drop": dealin_non_rank_drop,
                "dealin_drop_to_4th": int(c.dealin_drop_to_4th),
                "dealin_rank_drop_share": _div(c.dealin_rank_drop, c.dealins),
                "dealin_non_rank_drop_share": _div(dealin_non_rank_drop, c.dealins),
                "dealin_drop_to_4th_share": _div(c.dealin_drop_to_4th, c.dealins),
                "dealin_rank_drop_per_kyoku": _div(c.dealin_rank_drop, c.kyokus),
                "dealin_drop_to_4th_per_kyoku": _div(c.dealin_drop_to_4th, c.kyokus),
            },
        },
    }


def decompose_pl120_thresholds(rank_rates: Sequence[float]) -> dict[str, float]:
    """Exact 3-threshold PL120 decomposition (Deep Report #5 §1.1, Lean 4 Theorem 89).

    Given 4-element rank probabilities `p = [p1, p2, p3, p4]` summing to 1:
      - `pl120_first  =   40.0 * (p1 - 0.25)`
      - `pl120_top2   =   60.0 * ((p1 + p2) - 0.50)`
      - `pl120_avoid4 = -120.0 * (p4 - 0.25)`
      - `pl120_total  = pl120_first + pl120_top2 + pl120_avoid4`
                      == 90*p1 + 50*p2 - 10*p3 - 130*p4 == 120 * (K_PL_RAW_W @ p).
    """
    if isinstance(rank_rates, (str, bytes, bytearray)):
        raise TypeError("rank_rates must be a 4-element numeric sequence, not str/bytes")
    try:
        items = list(rank_rates)
    except TypeError as exc:
        raise TypeError(
            f"rank_rates must be a 4-element sequence, got {type(rank_rates).__name__}"
        ) from exc
    if len(items) != 4:
        raise ValueError(f"Expected 4-element rank_rates, got length {len(items)}")

    probs: list[float] = []
    for idx, raw_val in enumerate(items):
        if isinstance(raw_val, bool):
            raise TypeError(f"rank_rates[{idx}] must be a real number, got bool")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"rank_rates[{idx}] is not a scalar float: {raw_val!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"rank_rates[{idx}] is non-finite: {val!r}")
        probs.append(val)

    p1, p2, p3, p4 = probs
    pl120_first = 40.0 * (p1 - 0.25)
    pl120_top2 = 60.0 * ((p1 + p2) - 0.50)
    pl120_avoid4 = -120.0 * (p4 - 0.25)
    pl120_total = pl120_first + pl120_top2 + pl120_avoid4
    pl120_direct = 90.0 * p1 + 50.0 * p2 - 10.0 * p3 - 130.0 * p4
    identity_abs_err = abs(pl120_total - pl120_direct)

    def _clean_zero(v: float) -> float:
        return 0.0 if v == 0.0 else float(v)

    return {
        "pl120_first": _clean_zero(pl120_first),
        "pl120_top2": _clean_zero(pl120_top2),
        "pl120_avoid4": _clean_zero(pl120_avoid4),
        "pl120_total": _clean_zero(pl120_total),
        "identity_abs_err": _clean_zero(identity_abs_err),
    }


@dataclass
class EvalMetricsBlock:
    """Exact mirror of `hydra3::v72::EvalMetricsBlock` (`v72_eval_stats.hpp:33-91`)."""

    quads_completed: int = 0
    games_completed: int = 0
    mean_rank: float = 2.5
    mean_rank_se: float = 0.0
    mean_pt: float = 0.0
    mean_pt_se: float = 0.0
    pt_7d: float = 0.0
    pt_7d_se: float = 0.0
    pt_9d: float = -7.5
    pt_9d_rel: float = 0.0
    pt_9d_se: float = 0.0
    stable_dan_houou: float = 7.0
    stable_dan_houou_se: float = 0.0
    stable_dan_tokujou: float = 5.0
    stable_dan_tokujou_se: float = 0.0
    arena_pl_norm: float = 0.1
    arena_pl_norm_se: float = 0.0
    arena_pl_raw: float = 0.0
    arena_pl_raw_se: float = 0.0
    mean_score: float = 25000.0
    rank_rates: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    arena_pl_raw_ci95_lo: float = 0.0
    arena_pl_raw_ci95_hi: float = 0.0
    arena_pl120_cs95_lo: float = 0.0
    arena_pl120_cs95_hi: float = 0.0
    arena_pl_raw_p05: float = 0.0
    arena_pl_raw_p95: float = 0.0
    pt_7d_ci95_lo: float = 0.0
    pt_7d_ci95_hi: float = 0.0
    pt_7d_p05: float = 0.0
    pt_7d_p95: float = 0.0
    pt_9d_rel_ci95_lo: float = 0.0
    pt_9d_rel_ci95_hi: float = 0.0
    mean_rank_ci95_lo: float = 2.5
    mean_rank_ci95_hi: float = 2.5
    mean_rank_p05: float = 2.5
    mean_rank_p95: float = 2.5

    aivat_applied: bool = False
    aivat_k_folds: int = 0
    aivat_active_channels: int = 0
    aivat_worst_channel: int = -1
    aivat_max_abs_z: float = 0.0
    aivat_channel_z: list[float] = field(default_factory=lambda: [0.0] * AIVAT_CHANNELS)
    aivat_hotelling_t2: float = 0.0
    aivat_hotelling_p: float = 1.0
    aivat_hausman_z: float = 0.0
    aivat_vr_factor: float = 1.0
    raw_mean_rank: float = 2.5
    raw_mean_rank_se: float = 0.0
    raw_pt_7d: float = 0.0
    raw_pt_7d_se: float = 0.0
    raw_arena_pl_raw: float = 0.0
    raw_arena_pl_raw_se: float = 0.0
    raw_rank_rates: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    def to_json_dict(self, diag: EvalAivatFitDiag) -> dict[str, Any]:
        pl120_decomp = decompose_pl120_thresholds(self.rank_rates)
        raw_pl120_decomp = decompose_pl120_thresholds(self.raw_rank_rates)
        return {
            "games": int(self.games_completed),
            "quads": int(self.quads_completed),
            "mean_rank": float(self.mean_rank),
            "mean_rank_se": float(self.mean_rank_se),
            "pt_7d": float(self.pt_7d),
            "pt_7d_se": float(self.pt_7d_se),
            "pt_9d": float(self.pt_9d),
            "pt_9d_rel": float(self.pt_9d_rel),
            "pt_9d_se": float(self.pt_9d_se),
            "stable_dan_houou": float(self.stable_dan_houou),
            "stable_dan_houou_se": float(self.stable_dan_houou_se),
            "stable_dan_tokujou": float(self.stable_dan_tokujou),
            "stable_dan_tokujou_se": float(self.stable_dan_tokujou_se),
            "arena_pl_norm": float(self.arena_pl_norm),
            "arena_pl_norm_se": float(self.arena_pl_norm_se),
            "arena_pl_raw": float(self.arena_pl_raw),
            "arena_pl_raw_se": float(self.arena_pl_raw_se),
            "arena_pl_raw_ci95_lo": float(self.arena_pl_raw_ci95_lo),
            "arena_pl_raw_ci95_hi": float(self.arena_pl_raw_ci95_hi),
            "arena_pl120_cs95_lo": float(self.arena_pl120_cs95_lo),
            "arena_pl120_cs95_hi": float(self.arena_pl120_cs95_hi),
            "arena_pl_raw_p05": float(self.arena_pl_raw_p05),
            "arena_pl_raw_p95": float(self.arena_pl_raw_p95),
            "pt_7d_ci95_lo": float(self.pt_7d_ci95_lo),
            "pt_7d_ci95_hi": float(self.pt_7d_ci95_hi),
            "pt_7d_p05": float(self.pt_7d_p05),
            "pt_7d_p95": float(self.pt_7d_p95),
            "pt_9d_rel_ci95_lo": float(self.pt_9d_rel_ci95_lo),
            "pt_9d_rel_ci95_hi": float(self.pt_9d_rel_ci95_hi),
            "mean_rank_ci95_lo": float(self.mean_rank_ci95_lo),
            "mean_rank_ci95_hi": float(self.mean_rank_ci95_hi),
            "mean_rank_p05": float(self.mean_rank_p05),
            "mean_rank_p95": float(self.mean_rank_p95),
            "mean_score": float(self.mean_score),
            "rank_rates": [float(x) for x in self.rank_rates],
            "pl120_decomp": pl120_decomp,
            "aivat_applied": bool(self.aivat_applied),
            "aivat_k_folds": int(self.aivat_k_folds),
            "aivat_active_channels": int(self.aivat_active_channels),
            "aivat_worst_channel": int(self.aivat_worst_channel),
            "aivat_max_abs_z": float(self.aivat_max_abs_z),
            "aivat_hotelling_t2": float(self.aivat_hotelling_t2),
            "aivat_hotelling_p": float(self.aivat_hotelling_p),
            "aivat_hausman_z": float(self.aivat_hausman_z),
            "aivat_vr_factor": float(self.aivat_vr_factor),
            "aivat_oof_r2": float(diag.oof_r2),
            "aivat_best_lambda": float(diag.best_lambda),
            "raw_mean_rank": float(self.raw_mean_rank),
            "raw_mean_rank_se": float(self.raw_mean_rank_se),
            "raw_pt_7d": float(self.raw_pt_7d),
            "raw_pt_7d_se": float(self.raw_pt_7d_se),
            "raw_arena_pl_raw": float(self.raw_arena_pl_raw),
            "raw_arena_pl_raw_se": float(self.raw_arena_pl_raw_se),
            "raw_rank_rates": [float(x) for x in self.raw_rank_rates],
            "raw_pl120_decomp": raw_pl120_decomp,
        }
