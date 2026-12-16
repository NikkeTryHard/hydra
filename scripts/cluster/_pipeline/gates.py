"""Head-to-head promotion gates and inline `audit_v71` RED circuit-breaker check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

H2H_PT10_NEUTRAL = -11.25  # Exact 50/50 Tenhou 10d baseline: (90 + 45 + 0 - 180) / 4


def h2h_pt10_edge(ev: dict[str, Any]) -> float:
    """Head-to-head Tenhou 10d point gain above the 50/50 equal-strength baseline (-11.25)."""
    return float(ev.get("delta_pt_10d", -999.0)) - H2H_PT10_NEUTRAL


def h2h_promotes(ev: dict[str, Any], min_edge: float = 0.5, max_rank: float = 2.505) -> bool:
    """True when candidate beats reference in direct H2H by >= min_edge 10d-pt without rank loss."""
    return h2h_pt10_edge(ev) > min_edge and float(ev.get("mean_rank", 9.9)) <= max_rank


def run_audit_check(metrics_path: Path) -> tuple[str, list[str], list[str]]:
    """Run in-cluster audit_v71.evaluate_log and return (verdict, red, yellow)."""
    if not metrics_path.exists() or metrics_path.stat().st_size == 0:
        return "HEALTHY", [], []
    import audit_v71

    res = audit_v71.evaluate_log(str(metrics_path), check_liveness=False)
    verdict = str(res.get("verdict", "HEALTHY"))
    red = [str(x) for x in res.get("red", [])]
    yellow = [str(x) for x in res.get("yellow", [])]
    return verdict, red, yellow
