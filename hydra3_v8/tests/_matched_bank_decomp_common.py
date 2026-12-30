"""Pure-CPU unit tests for Report #6.1 (#7) §4 matched-bank decomposition and MIS capacity_stages."""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
bfe = importlib.import_module("hydra3_v8.blind_fork_eval")
_mod = importlib.import_module("hydra3_v8._runtime")
DESC_COL_KIND = _mod.DESC_COL_KIND
DESC_COL_PRIMARY_FACE = _mod.DESC_COL_PRIMARY_FACE
DESC_COL_PRIMARY_RED = _mod.DESC_COL_PRIMARY_RED
KIND_DISCARD = _mod.KIND_DISCARD
_mod = importlib.import_module("hydra3_v8.blind_fork_eval")
_decode_defensive_mis_true_events = _mod._decode_defensive_mis_true_events
_recover_dep_phys_scale_np = _mod._recover_dep_phys_scale_np
build_arg_parser = _mod.build_arg_parser
compute_matched_bank_calibration_decomp = _mod.compute_matched_bank_calibration_decomp
evaluate_runtime_ess_tempered_oof = _mod.evaluate_runtime_ess_tempered_oof
exact_snis_covariance_identity = _mod.exact_snis_covariance_identity
fit_dep_phys_frozen_scale = _mod.fit_dep_phys_frozen_scale
fit_deployment_pool_residual = _mod.fit_deployment_pool_residual
fit_infonce_safebayes_calibration = _mod.fit_infonce_safebayes_calibration
run_calibrate_sb = _mod.run_calibrate_sb
run_diagnose_gap = _mod.run_diagnose_gap
shortlist_proposal_capacity_stages = _mod.shortlist_proposal_capacity_stages


def _pack_phys_seat(
    can_win_faces: list[int],
    legal_ron_faces: list[int],
    *,
    tenpai: bool | None = None,
    opp_riichi: bool = False,
    dora_red: int = 1,
    bp10: int = 0,
) -> np.ndarray:
    """Pack `compute_world_physics_one` 4x uint32 word including `w3` mean base-points (`bp10`)."""
    cw = 0
    for f in can_win_faces:
        cw |= 1 << f
    lr = 0
    for f in legal_ron_faces:
        lr |= 1 << f
    is_ten = (cw != 0) if tenpai is None else tenpai
    w0 = cw & 0xFFFFFFFF
    w1 = lr & 0xFFFFFFFF
    w2 = (
        ((cw >> 32) & 1)
        | (((cw >> 33) & 1) << 1)
        | (((lr >> 32) & 1) << 2)
        | (((lr >> 33) & 1) << 3)
        | ((1 << 4) if is_ten else 0)
        | ((1 << 6) if lr != 0 else 0)
        | ((1 << 7) if opp_riichi else 0)
        | ((min(max(dora_red, 0), 16) & 0xFF) << 24)
    )
    w3 = (min(max(bp10, 0), 0x3FF) & 0x3FF) << 14
    return np.array([w0, w1, w2, w3], dtype=np.uint32)


__all__ = [
    "DESC_COL_KIND",
    "DESC_COL_PRIMARY_FACE",
    "DESC_COL_PRIMARY_RED",
    "KIND_DISCARD",
    "_REPO_ROOT",
    "Any",
    "Path",
    "_decode_defensive_mis_true_events",
    "_pack_phys_seat",
    "_recover_dep_phys_scale_np",
    "bfe",
    "build_arg_parser",
    "compute_matched_bank_calibration_decomp",
    "evaluate_runtime_ess_tempered_oof",
    "exact_snis_covariance_identity",
    "fit_dep_phys_frozen_scale",
    "fit_deployment_pool_residual",
    "fit_infonce_safebayes_calibration",
    "math",
    "np",
    "pytest",
    "run_calibrate_sb",
    "run_diagnose_gap",
    "shortlist_proposal_capacity_stages",
    "sys",
    "types",
]
