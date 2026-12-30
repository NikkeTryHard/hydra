#!/usr/bin/env python3
"""Hydra3 v7.1 non-lying automated RED/YELLOW audit engine and Gate A/B/C evaluator.

Pure Python standard library (zero third-party dependencies). Importable by
`hydra3_clearml.py` for inline ClearML health reporting and executable as a
standalone CLI for offline or live forensic audits and Go/No-Go gate checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

_MONITORING_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _MONITORING_DIR.parent.parent / "scripts"
for _p in (str(_MONITORING_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _audit_v71 import (  # noqa: E402
    _NUM_ERRS,
    DEFAULT_SIGMA_BLK_ANCHOR,
    ENT_ALPHA_FLOOR,
    EXACT_PRECISION_MODES,
    LOW_PRECISION_MODES,
    Z_95_TWO_SIDED,
    AuditContext,
    _as_float,
    _as_int,
    _check_provenance,
    _chk,
    _classify_eval_event,
    _compute_enc_r2_derived,
    _count_tail_drops,
    _count_tail_rises,
    _dynamic_league_rk_null,
    _dynamic_score3_ref,
    _ent_alpha_cap_for_gen,
    _eval_rank_se,
    _extract_combat_deltas,
    _extract_g1_metrics,
    _gen_of,
    _is_nonfinite_raw,
    _load_json_or_last_jsonl,
    _make_gate_result,
    _mean_float_list,
    _run_cmd,
    _select_g1_metrics,
    _step_of,
    agg,
    evaluate_gate_a,
    evaluate_gate_b,
    evaluate_gate_c,
    evaluate_log,
    fmt,
    format_audit_report,
    gval,
    main,
    parse_log,
    pool_league,
)

__all__ = [
    "DEFAULT_SIGMA_BLK_ANCHOR",
    "ENT_ALPHA_FLOOR",
    "EXACT_PRECISION_MODES",
    "LOW_PRECISION_MODES",
    "Z_95_TWO_SIDED",
    "_NUM_ERRS",
    "AuditContext",
    "_as_float",
    "_as_int",
    "_check_provenance",
    "_chk",
    "_classify_eval_event",
    "_compute_enc_r2_derived",
    "_count_tail_drops",
    "_count_tail_rises",
    "_dynamic_league_rk_null",
    "_dynamic_score3_ref",
    "_ent_alpha_cap_for_gen",
    "_eval_rank_se",
    "_extract_combat_deltas",
    "_extract_g1_metrics",
    "_gen_of",
    "_is_nonfinite_raw",
    "_load_json_or_last_jsonl",
    "_make_gate_result",
    "_mean_float_list",
    "_run_cmd",
    "_select_g1_metrics",
    "_step_of",
    "agg",
    "evaluate_gate_a",
    "evaluate_gate_b",
    "evaluate_gate_c",
    "evaluate_log",
    "fmt",
    "format_audit_report",
    "gval",
    "main",
    "parse_log",
    "pool_league",
]


if __name__ == "__main__":
    sys.exit(main())
