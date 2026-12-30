"""Offline Blind-Fork Decision Evaluator, Gap Attribution, and Belief Calibration.

Pure-CPU statistical primitives, Soft Entropy Balancing, frozen-scale 6D `dep_phys`
residual CV, Stage-0/Stage-1 `diagnose-gap` attribution, and TPU v6e-1 subcommands
(`collect`, `compare`, `calibrate-sb`, `diagnose-gap`) requiring zero C++ edits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types as _types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from importlib import import_module as _import_module
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.calibrate_sb import run_calibrate_sb
from hydra3_v8.blind_fork.calibration import (
    _softmax_valid_weights_np,
    extract_world_summary_physics_4d,
    fit_infonce_safebayes_calibration,
    shortlist_proposal_capacity_stages,
)
from hydra3_v8.blind_fork.cli import build_arg_parser, main
from hydra3_v8.blind_fork.collect import (
    _load_bank,
    _load_models_and_pool,
    _make_engine,
    _pad_chunk,
    _run_root_actor_batched,
    _tpu_ext,
    _validate_bank_wire_compat,
    run_collect,
)
from hydra3_v8.blind_fork.common import (
    _DISC_KINDS,
    _HERO_BUCKETS,
    _OPP_TYPE_TO_ID,
    _PDL_METRIC_NOTE,
    _POP8,
    _RED5_FACE_TO_SUIT,
    _SEARCH_CHUNK,
    _SEMI_ORACLE_MODES,
    _VALID_OPP_TYPES,
    FORBIDDEN_EVAL_SEEDS,
    STRATUM_INSIDE_GATE,
    STRATUM_OUTSIDE_CALM,
    STRATUM_OUTSIDE_THREAT,
    _ensure_tpu_vmem_96mib,
    _fold_u64_to_i31,
    _make_grouped_kfold_indices,
    _popcount_u64_34,
    _resolve_cv_group_ids,
    _RootIdCopyIdxPoolProxy,
    compare_shortlist_danger_sources,
    compute_ht_stratum_weights,
    decode_world_physics_masks,
    grade_paired_disagreements_symmetric,
    make_quad_cluster_id,
    match_clustered_delta_stats,
    plan_stratified_reservoir_batch,
    proposal_coverage_metrics,
    resolve_bank_root_ids,
    resolve_eval_rollout_portfolio,
    shortlist_danger_calibration,
    validate_blind_fork_seed,
)
from hydra3_v8.blind_fork.compare import (
    _run_hreal_eval_pairs,
    compute_compare_stratum_splits,
    extract_bank_ht_weights,
    run_compare,
)
from hydra3_v8.blind_fork.dep_phys import fit_dep_phys_frozen_scale, fit_deployment_pool_residual
from hydra3_v8.blind_fork.diagnose_bank import _sample_diagnose_bank_chunk
from hydra3_v8.blind_fork.diagnose_gap import run_diagnose_gap
from hydra3_v8.blind_fork.diagnose_helpers import (
    _build_calibrate_base_offset_chunk,
    _compute_weighted_dealin_batch,
    _decode_defensive_mis_true_events,
    _median_center_offset_row,
    _recover_dep_phys_scale_np,
    _sample_defensive_mis_with_truth,
    _sample_joint_dfa_with_truth,
)
from hydra3_v8.blind_fork.eval_config import _eval_config_on_bank
from hydra3_v8.blind_fork.matched_bank import compute_matched_bank_calibration_decomp
from hydra3_v8.blind_fork.sampling import (
    _sample_worlds_semi_oracle_chunk,
    _validate_cfg_override_keys,
)
from hydra3_v8.blind_fork.seb import (
    _apply_seb_shortlist_weights,
    _load_config_override,
    soft_entropy_balance_weights_np,
)
from hydra3_v8.blind_fork.settlement import (
    _condition_worlds_on_truth_mask,
    _decompose_settlement_metric,
    _extract_shortlist_tile_mask_np,
    _reversal_stats_for_roots,
    evaluate_runtime_ess_tempered_oof,
)
from hydra3_v8.blind_fork.settlement_metrics import (
    _bf16_u16_to_f32_local,
    _clustered_mean_se_np,
    _enum_weak_compositions,
    _extract_dealer_and_honba_from_tok,
    _extract_hero_ron_pts_per_pair_np,
    compute_stage0_settlement_and_reversal_metrics,
    exact_snis_covariance_identity,
)
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    VALID_PROPOSAL_MODES,
    VALID_RESAMPLERS,
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    resolve_resampler,
    sample_defensive_mis_worlds,
    sample_joint_dfa_lpl_worlds,
    split_defensive_mis_budget,
)

_MISSING: object = object()
_SUBMODULE_PREFIX = "hydra3_v8.blind_fork."
_SUBMODULES: tuple[str, ...] = (
    "calibrate_sb",
    "calibration",
    "cli",
    "collect",
    "common",
    "compare",
    "dep_phys",
    "diagnose_bank",
    "diagnose_gap",
    "diagnose_helpers",
    "eval_config",
    "matched_bank",
    "sampling",
    "seb",
    "settlement",
    "settlement_metrics",
)


def _collect_targets(self_mod: _types.ModuleType, name: str) -> list[_types.ModuleType]:
    loaded: list[_types.ModuleType] = []
    for sub in _SUBMODULES:
        full_name = f"{_SUBMODULE_PREFIX}{sub}"
        mod = sys.modules.get(full_name) if full_name in sys.modules else _import_module(full_name)
        if isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith(_SUBMODULE_PREFIX) and isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    targets: list[_types.ModuleType] = []
    seen: set[int] = set()
    for mod in loaded:
        mod_id = id(mod)
        if mod is self_mod or mod_id in seen:
            continue
        seen.add(mod_id)
        if name in mod.__dict__:
            targets.append(mod)
    return targets


def _restore_target_attr(
    mod: _types.ModuleType,
    name: str,
    existed_in_dict: bool,
    orig: object,
) -> None:
    if existed_in_dict:
        setattr(mod, name, orig)
    elif type(mod) is _types.ModuleType:
        mod.__dict__.pop(name, None)
    elif name in mod.__dict__ or (
        isinstance(mod.__dict__.get("_orig_sub_attrs"), dict)
        and name in mod.__dict__["_orig_sub_attrs"]
    ):
        delattr(mod, name)


class _BlindForkReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[_types.ModuleType, bool, object]]]

    def __setattr__(self, name: str, value: object) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        targets = _collect_targets(self, name)
        orig_map: dict[str, list[tuple[_types.ModuleType, bool, object]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        if name not in orig_map:
            saved: list[tuple[_types.ModuleType, bool, object]] = []
            for mod in targets:
                existed_in_dict = name in mod.__dict__
                orig_val = mod.__dict__[name] if existed_in_dict else getattr(mod, name, _MISSING)
                saved.append((mod, existed_in_dict, orig_val))
            if saved:
                orig_map[name] = saved
            for mod in targets:
                setattr(mod, name, value)
        else:
            saved = orig_map[name]
            if all(value is orig for _, _, orig in saved):
                for mod, existed_in_dict, orig in saved:
                    _restore_target_attr(mod, name, existed_in_dict, orig)
                orig_map.pop(name, None)
            else:
                saved_ids = {id(mod) for mod, _, _ in saved}
                for mod in targets:
                    if id(mod) not in saved_ids:
                        existed_in_dict = name in mod.__dict__
                        orig_val = (
                            mod.__dict__[name] if existed_in_dict else getattr(mod, name, _MISSING)
                        )
                        saved.append((mod, existed_in_dict, orig_val))
                        saved_ids.add(id(mod))
                for mod, _, _ in saved:
                    setattr(mod, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, list[tuple[_types.ModuleType, bool, object]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if saved is not None:
            for mod, existed_in_dict, orig in saved:
                _restore_target_attr(mod, name, existed_in_dict, orig)
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)


_module = sys.modules[__name__]
object.__setattr__(_module, "_orig_sub_attrs", {})
_module.__class__ = _BlindForkReexportModule

__all__ = [
    "FORBIDDEN_EVAL_SEEDS",
    "STRATUM_INSIDE_GATE",
    "STRATUM_OUTSIDE_CALM",
    "STRATUM_OUTSIDE_THREAT",
    "VALID_JOINT_DFA_MODES",
    "VALID_PROPOSAL_MODES",
    "VALID_RESAMPLERS",
    "_DISC_KINDS",
    "_HERO_BUCKETS",
    "_OPP_TYPE_TO_ID",
    "_PDL_METRIC_NOTE",
    "_POP8",
    "_RED5_FACE_TO_SUIT",
    "_SEARCH_CHUNK",
    "_SEMI_ORACLE_MODES",
    "_VALID_OPP_TYPES",
    "Any",
    "Callable",
    "Mapping",
    "Path",
    "Sequence",
    "_RootIdCopyIdxPoolProxy",
    "_apply_seb_shortlist_weights",
    "_bf16_u16_to_f32_local",
    "_build_calibrate_base_offset_chunk",
    "_clustered_mean_se_np",
    "_compute_weighted_dealin_batch",
    "_condition_worlds_on_truth_mask",
    "_decode_defensive_mis_true_events",
    "_decompose_settlement_metric",
    "_ensure_tpu_vmem_96mib",
    "_enum_weak_compositions",
    "_eval_config_on_bank",
    "_extract_dealer_and_honba_from_tok",
    "_extract_hero_ron_pts_per_pair_np",
    "_extract_shortlist_tile_mask_np",
    "_fold_u64_to_i31",
    "_load_bank",
    "_load_config_override",
    "_load_models_and_pool",
    "_make_engine",
    "_make_grouped_kfold_indices",
    "_median_center_offset_row",
    "_pad_chunk",
    "_popcount_u64_34",
    "_recover_dep_phys_scale_np",
    "_resolve_cv_group_ids",
    "_reversal_stats_for_roots",
    "_run_hreal_eval_pairs",
    "_run_root_actor_batched",
    "_sample_defensive_mis_with_truth",
    "_sample_diagnose_bank_chunk",
    "_sample_joint_dfa_with_truth",
    "_sample_worlds_semi_oracle_chunk",
    "_softmax_valid_weights_np",
    "_tpu_ext",
    "_validate_bank_wire_compat",
    "_validate_cfg_override_keys",
    "annotations",
    "argparse",
    "build_arg_parser",
    "compare_shortlist_danger_sources",
    "compute_compare_stratum_splits",
    "compute_ht_stratum_weights",
    "compute_matched_bank_calibration_decomp",
    "compute_stage0_settlement_and_reversal_metrics",
    "decode_world_physics_masks",
    "evaluate_runtime_ess_tempered_oof",
    "exact_snis_covariance_identity",
    "extract_bank_ht_weights",
    "extract_world_summary_physics_4d",
    "fit_dep_phys_frozen_scale",
    "fit_deployment_pool_residual",
    "fit_infonce_safebayes_calibration",
    "grade_paired_disagreements_symmetric",
    "json",
    "load_lpl_calibration_cached",
    "main",
    "make_quad_cluster_id",
    "match_clustered_delta_stats",
    "math",
    "np",
    "os",
    "plan_stratified_reservoir_batch",
    "proposal_coverage_metrics",
    "replace",
    "resolve_bank_root_ids",
    "resolve_eval_rollout_portfolio",
    "resolve_proposal_mode",
    "resolve_resampler",
    "rt",
    "run_calibrate_sb",
    "run_collect",
    "run_compare",
    "run_diagnose_gap",
    "sample_defensive_mis_worlds",
    "sample_joint_dfa_lpl_worlds",
    "shortlist_danger_calibration",
    "shortlist_proposal_capacity_stages",
    "soft_entropy_balance_weights_np",
    "split_defensive_mis_budget",
    "sv8",
    "sys",
    "time",
    "validate_blind_fork_seed",
]
