"""Evaluation & L_PL fitting probe for 3-seat Scarcity Joint DFA proposals.

Benchmarks Report #3 Breakthrough #2 (B1 conditioning distortion under non-furiten
tenpai constraints vs exact L_PL natural parameters) and Report #5 Part 3
(scarcity-tilted 3-seat IMH/seq proposals) on `.npz` banks or synthetic data.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8.probe_lpl import (
    _ACTOR,
    _BITS,
    _CORE,
    _DISC,
    _ORPH,
    _RED5,
    _apply_theta,
    _c,
    _ess_stats,
    _eval_lpl,
    _format_table,
    _import_mext,
    _lbfgs,
    _load_real_bank,
    _pack_genb,
    _ProbeReexportModule,
    _witness_phys,
    b1_marginals_from_theta,
    build_arg_parser,
    build_synthetic_conserved_bank,
    compute_b1_base_theta,
    eval_scarcity_proposal_coverage,
    fit_lpl_affine_and_linear_theta,
    main,
    split_train_val_by_group,
    worlds_34_to_4x37,
)

sys.modules[__name__].__class__ = _ProbeReexportModule

__all__ = [
    "_ACTOR",
    "_BITS",
    "_CORE",
    "_DISC",
    "_ORPH",
    "_RED5",
    "_apply_theta",
    "_c",
    "_ess_stats",
    "_eval_lpl",
    "_format_table",
    "_import_mext",
    "_lbfgs",
    "_load_real_bank",
    "_pack_genb",
    "_witness_phys",
    "b1_marginals_from_theta",
    "build_arg_parser",
    "build_synthetic_conserved_bank",
    "compute_b1_base_theta",
    "eval_scarcity_proposal_coverage",
    "fit_lpl_affine_and_linear_theta",
    "main",
    "split_train_val_by_group",
    "worlds_34_to_4x37",
]

if __name__ == "__main__":
    raise SystemExit(main())
