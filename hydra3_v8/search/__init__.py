"""Hydra3 v8 Clean Minimal God-Equation Search Engine package."""

from __future__ import annotations

import os as _os
import sys as _sys
import types as _types

_os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")

import argparse
import inspect
import math
import os
import re
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as cf_wait
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from importlib import import_module as _import_module
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    INFONCE_G_BUCKETS,
    FlatPubLayout,
    PlannedWave,
    align_residual_cv_to_candidates_np,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    build_ext_eval_config,
    build_shortlist_np,
    build_v8_summary_dict,
    complete_deferred_rank_cube_stage1_np,
    create_belief_search_pool,
    detect_oorasu_4th_must_push_np,
    detect_pool_num_slots,
    detect_s4w_roots_np,
    ensure_tpu_import_path,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    extract_top2_cand_tile_mask_np,
    fetch_hero_riichi_snaps,
    load_ckpt_cfg,
    load_tpu_search_models,
    load_wave_ragged_compat,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    pack_coalesced_flat_pub_u32,
    paired_crn_se_vs_prior_np,
    parse_dep_phys_gamma,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_model_grouped_crn_waves,
    prefetch_d2h,
    print_tick_progress,
    print_v8_summary,
    recompress_rank_cube_stage2_survivors_np,
    resolve_b2_logit_bias,
    resolve_flat_pub_layout,
    resolve_rollout_wave_cap,
    resolve_vgrp_ckpt_path,
    sample_hard_worlds,
    sample_raw_proposal_worlds,
    score_worlds_infonce_batched,
    select_hard_turn_shortlists_np,
    validate_v8_config,
    warmup_loaded_tpu_models,
    weighted_pair_se_np,
)
from hydra3_v8.grpd_sysrs_margin import certify_constant_sum_margin_gate_np
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    VALID_PROPOSAL_MODES,
    VALID_RESAMPLERS,
    derive_joint_root_seed_u64,
    resolve_proposal_mode,
    resolve_resampler,
)
from hydra3_v8.safe_adapt_mp_pikl import select_mp_leakage_pikl_action_np
from hydra3_v8.search.cli import (
    _NEG_CSV_FLAGS,
    _NEG_NUM_PREFIX_RE,
    _normalize_negative_csv_argv,
    _V8ArgumentParser,
    build_arg_parser,
    main,
)
from hydra3_v8.search.common import (
    _ACTIVE_FAST_STEP_POOLS,
    _FAST_STEP_POOL_LOCK,
    _MASK64,
    _TAIL_COALESCE_MAX_ACT,
    _TAIL_COALESCE_MAX_PUB,
    _TAIL_COALESCE_MAX_SUM,
    _TOK_HERO_SEAT_ROW,
    _VALID_OPP_TYPES,
    _XPROF_START_TICK,
    _XPROF_STOP_TICK,
    V8SearchConfig,
    V8SearchDecision,
    V8SearchTelemetry,
    _acquire_fast_step_pool,
    _concat_pad_hero_arrays,
    _default_fuse_portfolio_waves,
    _extract_hero_seats_from_tok_np,
    _make_root_copy_id,
    _release_fast_step_pool,
    _resolve_progress_log_every,
    _sample_categorical_f64,
    _select_halving_survivors_np,
    _softmax_strict_pos_f64,
    _splitmix64,
    _validate_anti_gridlock_params,
    assign_world_portfolio_models,
    build_shortlist,
    derive_anti_gridlock_root_seed,
    parse_rollout_portfolio,
)
from hydra3_v8.search.engine import (
    V8SearchEngine,
)
from hydra3_v8.search.evaluate import (
    evaluate_search_v8_tpu,
)
from hydra3_v8.search.halving import (
    _cfg_anti_gridlock_active,
    _cfg_belief_key,
    _cfg_rollout_key,
    _cfg_want_b2_danger,
    _cfg_want_q_opps,
    _pack_search_select_batch,
    plan_seq_halving_stages,
    select_v8_seq_halving,
)
from hydra3_v8.search.selection import (
    V8AntiGridlockSelection,
    _cpp_root_gate_enabled,
    _cpp_search_select_enabled,
    select_v8_final_action_with_anti_gridlock,
    select_v8_search_action,
)

_MISSING: object = object()
_SUBMODULE_PREFIX = "hydra3_v8.search."
_SUBMODULES: tuple[str, ...] = (
    "accum",
    "cli",
    "common",
    "engine",
    "engine_core",
    "evaluate",
    "final_select",
    "halving",
    "hard_roots_rollouts",
    "merged_cohort",
    "merged_step",
    "partition",
    "root_gating",
    "selection",
    "wave_loop",
    "wave_scheduler",
)


def _collect_targets(self_mod: _types.ModuleType, name: str) -> list[_types.ModuleType]:
    loaded: list[_types.ModuleType] = []
    for sub in _SUBMODULES:
        full_name = f"{_SUBMODULE_PREFIX}{sub}"
        mod = (
            _sys.modules.get(full_name) if full_name in _sys.modules else _import_module(full_name)
        )
        if isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    for mod_name, mod in list(_sys.modules.items()):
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


class _SearchReexportModule(_types.ModuleType):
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


_module = _sys.modules[__name__]
object.__setattr__(_module, "_orig_sub_attrs", {})
_module.__class__ = _SearchReexportModule

__all__ = [
    "INFONCE_G_BUCKETS",
    "VALID_JOINT_DFA_MODES",
    "VALID_PROPOSAL_MODES",
    "VALID_RESAMPLERS",
    "_ACTIVE_FAST_STEP_POOLS",
    "_FAST_STEP_POOL_LOCK",
    "_MASK64",
    "_NEG_CSV_FLAGS",
    "_NEG_NUM_PREFIX_RE",
    "_TAIL_COALESCE_MAX_ACT",
    "_TAIL_COALESCE_MAX_PUB",
    "_TAIL_COALESCE_MAX_SUM",
    "_TOK_HERO_SEAT_ROW",
    "_VALID_OPP_TYPES",
    "_XPROF_START_TICK",
    "_XPROF_STOP_TICK",
    "Any",
    "Callable",
    "FlatPubLayout",
    "Future",
    "Mapping",
    "Path",
    "PlannedWave",
    "Sequence",
    "ThreadPoolExecutor",
    "V8AntiGridlockSelection",
    "V8SearchConfig",
    "V8SearchDecision",
    "V8SearchEngine",
    "V8SearchTelemetry",
    "_V8ArgumentParser",
    "_acquire_fast_step_pool",
    "_cfg_anti_gridlock_active",
    "_cfg_belief_key",
    "_cfg_rollout_key",
    "_cfg_want_b2_danger",
    "_cfg_want_q_opps",
    "_concat_pad_hero_arrays",
    "_cpp_root_gate_enabled",
    "_cpp_search_select_enabled",
    "_default_fuse_portfolio_waves",
    "_extract_hero_seats_from_tok_np",
    "_make_root_copy_id",
    "_normalize_negative_csv_argv",
    "_pack_search_select_batch",
    "_release_fast_step_pool",
    "_resolve_progress_log_every",
    "_sample_categorical_f64",
    "_select_halving_survivors_np",
    "_softmax_strict_pos_f64",
    "_splitmix64",
    "_validate_anti_gridlock_params",
    "align_residual_cv_to_candidates_np",
    "apply_prior_kl_floor_np",
    "apply_root_agari_and_twin_gate_np",
    "argparse",
    "asdict",
    "assign_world_portfolio_models",
    "asympcs_prune_survivors",
    "build_arg_parser",
    "build_ext_eval_config",
    "build_shortlist",
    "build_shortlist_np",
    "build_v8_summary_dict",
    "certify_constant_sum_margin_gate_np",
    "cf_wait",
    "complete_deferred_rank_cube_stage1_np",
    "create_belief_search_pool",
    "dataclass",
    "deque",
    "derive_anti_gridlock_root_seed",
    "derive_joint_root_seed_u64",
    "detect_oorasu_4th_must_push_np",
    "detect_pool_num_slots",
    "detect_s4w_roots_np",
    "ensure_tpu_import_path",
    "evaluate_search_v8_tpu",
    "extract_shortlist_has_non_discard_np",
    "extract_shortlist_tile_faces_np",
    "extract_top2_cand_tile_mask_np",
    "fetch_hero_riichi_snaps",
    "field",
    "inspect",
    "load_ckpt_cfg",
    "load_tpu_search_models",
    "load_wave_ragged_compat",
    "main",
    "make_root_actor_wrapper",
    "make_sb_actor_wrapper",
    "math",
    "np",
    "os",
    "pack_coalesced_flat_pub_u32",
    "paired_crn_se_vs_prior_np",
    "parse_dep_phys_gamma",
    "parse_rollout_portfolio",
    "pick_bucket",
    "plan_adaptive_k_stages",
    "plan_model_grouped_crn_waves",
    "plan_seq_halving_stages",
    "prefetch_d2h",
    "print_tick_progress",
    "print_v8_summary",
    "re",
    "recompress_rank_cube_stage2_survivors_np",
    "resolve_b2_logit_bias",
    "resolve_flat_pub_layout",
    "resolve_proposal_mode",
    "resolve_resampler",
    "resolve_rollout_wave_cap",
    "resolve_vgrp_ckpt_path",
    "sample_hard_worlds",
    "sample_raw_proposal_worlds",
    "score_worlds_infonce_batched",
    "select_hard_turn_shortlists_np",
    "select_mp_leakage_pikl_action_np",
    "select_v8_final_action_with_anti_gridlock",
    "select_v8_search_action",
    "select_v8_seq_halving",
    "suppress",
    "sys",
    "threading",
    "time",
    "validate_v8_config",
    "warmup_loaded_tpu_models",
    "weakref",
    "weighted_pair_se_np",
]
