#!/usr/bin/env python3
"""Log Hydra3 v7.2 eval-v72 JSON benchmarks to ClearML with unit-isolated charts & alerts.

Logs RiichiDev Plackett-Luce (norm/raw + 95% CI + quad p05/p95), Tenhou pt7d,
pt9d_rel, Mean Rank, Houou/Tokujou Stable Dan, rank rates, mean score, AIVAT VR /
OOF R^2 / ridge lambda / Hotelling p / Hausman z / max|z|, combat & Oorasu playstyle
telemetry, paired-wall composite SE (`ext3_se_paired` vs `ext3_se_indep`), and
dual-ruler (`vs_mortal_fp32` & `vs_epsilon_prism`) verdicts on strictly separated charts.
"""

from __future__ import annotations

import sys

from _v72_clearml import (
    S1_CANONICAL_REF,
    _git_and_gpu_env,
    _log_scalar,
    _scale120,
    compute_dual_ruler_verdict,
    compute_paired_composite_se,
    extract_pl120_and_se,
    log_composite_and_dual_ruler,
    log_eval_record,
    main,
)

__all__ = (
    "S1_CANONICAL_REF",
    "_git_and_gpu_env",
    "_log_scalar",
    "_scale120",
    "compute_dual_ruler_verdict",
    "compute_paired_composite_se",
    "extract_pl120_and_se",
    "log_composite_and_dual_ruler",
    "log_eval_record",
    "main",
)


if __name__ == "__main__":
    sys.exit(main())
