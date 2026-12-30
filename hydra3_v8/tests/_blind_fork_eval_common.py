"""Pure-CPU unit tests for `hydra3_v8/blind_fork_eval.py`."""

from __future__ import annotations

import importlib
import math
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8._runtime")
DESC_COL_KIND = _mod.DESC_COL_KIND
DESC_COL_PRIMARY_FACE = _mod.DESC_COL_PRIMARY_FACE
DESC_COL_PRIMARY_RED = _mod.DESC_COL_PRIMARY_RED
KIND_CHI = _mod.KIND_CHI
KIND_DISCARD = _mod.KIND_DISCARD
KIND_RIICHI_DISCARD = _mod.KIND_RIICHI_DISCARD
KIND_TSUMOGIRI = _mod.KIND_TSUMOGIRI
decode_b2_wait_probs_jax = _mod.decode_b2_wait_probs_jax
infonce_systematic_resample_np = _mod.infonce_systematic_resample_np
is_nwm_b2_meta = _mod.is_nwm_b2_meta
resolve_b2_danger_logit_bias = _mod.resolve_b2_danger_logit_bias
resolve_b2_logit_bias = _mod.resolve_b2_logit_bias
sample_hard_worlds = _mod.sample_hard_worlds
_mod = importlib.import_module("hydra3_v8.blind_fork_eval")
STRATUM_INSIDE_GATE = _mod.STRATUM_INSIDE_GATE
STRATUM_OUTSIDE_CALM = _mod.STRATUM_OUTSIDE_CALM
STRATUM_OUTSIDE_THREAT = _mod.STRATUM_OUTSIDE_THREAT
_apply_seb_shortlist_weights = _mod._apply_seb_shortlist_weights
_compute_weighted_dealin_batch = _mod._compute_weighted_dealin_batch
_condition_worlds_on_truth_mask = _mod._condition_worlds_on_truth_mask
_ensure_tpu_vmem_96mib = _mod._ensure_tpu_vmem_96mib
_eval_config_on_bank = _mod._eval_config_on_bank
_load_config_override = _mod._load_config_override
_make_grouped_kfold_indices = _mod._make_grouped_kfold_indices
_resolve_cv_group_ids = _mod._resolve_cv_group_ids
_run_hreal_eval_pairs = _mod._run_hreal_eval_pairs
_validate_cfg_override_keys = _mod._validate_cfg_override_keys
build_arg_parser = _mod.build_arg_parser
compare_shortlist_danger_sources = _mod.compare_shortlist_danger_sources
compute_compare_stratum_splits = _mod.compute_compare_stratum_splits
compute_ht_stratum_weights = _mod.compute_ht_stratum_weights
compute_stage0_settlement_and_reversal_metrics = _mod.compute_stage0_settlement_and_reversal_metrics
decode_world_physics_masks = _mod.decode_world_physics_masks
evaluate_runtime_ess_tempered_oof = _mod.evaluate_runtime_ess_tempered_oof
extract_bank_ht_weights = _mod.extract_bank_ht_weights
extract_world_summary_physics_4d = _mod.extract_world_summary_physics_4d
fit_dep_phys_frozen_scale = _mod.fit_dep_phys_frozen_scale
fit_deployment_pool_residual = _mod.fit_deployment_pool_residual
fit_infonce_safebayes_calibration = _mod.fit_infonce_safebayes_calibration
grade_paired_disagreements_symmetric = _mod.grade_paired_disagreements_symmetric
main = _mod.main
make_quad_cluster_id = _mod.make_quad_cluster_id
match_clustered_delta_stats = _mod.match_clustered_delta_stats
plan_stratified_reservoir_batch = _mod.plan_stratified_reservoir_batch
proposal_coverage_metrics = _mod.proposal_coverage_metrics
resolve_bank_root_ids = _mod.resolve_bank_root_ids
resolve_eval_rollout_portfolio = _mod.resolve_eval_rollout_portfolio
run_calibrate_sb = _mod.run_calibrate_sb
run_compare = _mod.run_compare
run_diagnose_gap = _mod.run_diagnose_gap
shortlist_danger_calibration = _mod.shortlist_danger_calibration
shortlist_proposal_capacity_stages = _mod.shortlist_proposal_capacity_stages
soft_entropy_balance_weights_np = _mod.soft_entropy_balance_weights_np
validate_blind_fork_seed = _mod.validate_blind_fork_seed


def _pack_phys_seat(
    can_win_faces: list[int],
    legal_ron_faces: list[int],
    *,
    tenpai: bool | None = None,
    furiten: bool = False,
    has_ron_yaku: bool | None = None,
    opp_riichi: bool = False,
    shanten: int = 0,
    wait_live: int = 4,
    dora_red: int = 1,
) -> np.ndarray:
    """Pack exact `compute_world_physics_one` 4x uint32 word (`mahcu_tpu_belief_search.hpp:5895`)."""
    cw = 0
    for f in can_win_faces:
        cw |= 1 << f
    lr = 0
    for f in legal_ron_faces:
        lr |= 1 << f
    is_ten = (cw != 0) if tenpai is None else tenpai
    has_y = (lr != 0) if has_ron_yaku is None else has_ron_yaku
    w0 = cw & 0xFFFFFFFF
    w1 = lr & 0xFFFFFFFF
    w2 = (
        ((cw >> 32) & 1)
        | (((cw >> 33) & 1) << 1)
        | (((lr >> 32) & 1) << 2)
        | (((lr >> 33) & 1) << 3)
        | ((1 << 4) if is_ten else 0)
        | ((1 << 5) if furiten else 0)
        | ((1 << 6) if has_y else 0)
        | ((1 << 7) if opp_riichi else 0)
        | ((min(max(shanten, 0), 8) & 0xFF) << 8)
        | ((min(max(wait_live, 0), 32) & 0xFF) << 16)
        | ((min(max(dora_red, 0), 16) & 0xFF) << 24)
    )
    return np.array([w0, w1, w2, 0], dtype=np.uint32)


__all__ = [
    "DESC_COL_KIND",
    "DESC_COL_PRIMARY_FACE",
    "DESC_COL_PRIMARY_RED",
    "KIND_CHI",
    "KIND_DISCARD",
    "KIND_RIICHI_DISCARD",
    "KIND_TSUMOGIRI",
    "STRATUM_INSIDE_GATE",
    "STRATUM_OUTSIDE_CALM",
    "STRATUM_OUTSIDE_THREAT",
    "_REPO_ROOT",
    "Any",
    "Path",
    "_apply_seb_shortlist_weights",
    "_compute_weighted_dealin_batch",
    "_condition_worlds_on_truth_mask",
    "_ensure_tpu_vmem_96mib",
    "_eval_config_on_bank",
    "_load_config_override",
    "_make_grouped_kfold_indices",
    "_pack_phys_seat",
    "_resolve_cv_group_ids",
    "_run_hreal_eval_pairs",
    "_validate_cfg_override_keys",
    "build_arg_parser",
    "compare_shortlist_danger_sources",
    "compute_compare_stratum_splits",
    "compute_ht_stratum_weights",
    "compute_stage0_settlement_and_reversal_metrics",
    "decode_b2_wait_probs_jax",
    "decode_world_physics_masks",
    "evaluate_runtime_ess_tempered_oof",
    "extract_bank_ht_weights",
    "extract_world_summary_physics_4d",
    "fit_dep_phys_frozen_scale",
    "fit_deployment_pool_residual",
    "fit_infonce_safebayes_calibration",
    "grade_paired_disagreements_symmetric",
    "infonce_systematic_resample_np",
    "is_nwm_b2_meta",
    "main",
    "make_quad_cluster_id",
    "match_clustered_delta_stats",
    "math",
    "np",
    "os",
    "plan_stratified_reservoir_batch",
    "proposal_coverage_metrics",
    "pytest",
    "resolve_b2_danger_logit_bias",
    "resolve_b2_logit_bias",
    "resolve_bank_root_ids",
    "resolve_eval_rollout_portfolio",
    "run_calibrate_sb",
    "run_compare",
    "run_diagnose_gap",
    "sample_hard_worlds",
    "shortlist_danger_calibration",
    "shortlist_proposal_capacity_stages",
    "soft_entropy_balance_weights_np",
    "sys",
    "validate_blind_fork_seed",
]
