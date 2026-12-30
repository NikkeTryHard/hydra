"""Low-level TPU/C++ runtime helpers for Hydra3 v8 God-Equation search.

Isolates static-bucket JIT compilation, flat-view unpacking, wave planning,
InfoNCE systematic resampling, TPU warmup, and summary formatting so
`search_v8_tpu.py` stays focused on the core search algorithm and CLI.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import threading
import types as _types
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as cf_wait
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module as _import_module
from pathlib import Path
from typing import Any, NamedTuple, overload

import numpy as np

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")

from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    derive_joint_root_seed_u64,
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    resolve_resampler,
    sample_defensive_mis_worlds,
    sample_joint_dfa_lpl_worlds,
)
from hydra3_v8.runtime.b1_sinkhorn import _DEFAULT_VGRP_PATHS as _DEFAULT_VGRP_PATHS
from hydra3_v8.runtime.b1_sinkhorn import _GENBUTSU_COLS as _GENBUTSU_COLS
from hydra3_v8.runtime.b1_sinkhorn import _H3GRP2_MAGIC as _H3GRP2_MAGIC
from hydra3_v8.runtime.b1_sinkhorn import _H3GRP2_TOTAL_BYTES as _H3GRP2_TOTAL_BYTES
from hydra3_v8.runtime.b1_sinkhorn import _HAS_BITWISE_COUNT as _HAS_BITWISE_COUNT
from hydra3_v8.runtime.b1_sinkhorn import _IS_ORPHAN_34 as _IS_ORPHAN_34
from hydra3_v8.runtime.b1_sinkhorn import _ORPHANS_13 as _ORPHANS_13
from hydra3_v8.runtime.b1_sinkhorn import _POP8 as _POP8
from hydra3_v8.runtime.b1_sinkhorn import _TILE_ADJ_34 as _TILE_ADJ_34
from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_FROM_DRAW,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    INFONCE_G_BUCKETS,
    KIND_ANKAN,
    KIND_CHI,
    KIND_DAIMINKAN,
    KIND_DISCARD,
    KIND_KAKAN,
    KIND_PON,
    KIND_RIICHI_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    KIND_TSUMOGIRI,
    ROLLOUT_BUCKETS,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_CERT_TOP,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_COL_IS_OVERTIME,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_COL_OORASU_SUB30K,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_IS_DEALER,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_SEAT_COL_OPEN_MELD_COUNT,
    TOK_SEAT_COL_RANK_4TH,
    TOK_SEAT_COL_RIICHI,
    TOK_SEAT_COL_RIICHI_V71,
    TOK_TILE_COL_IS_MIN_D_SH,
    TOK_TILE_COL_SEEN4,
    apply_dep_phys_residual_np,
    b1_sinkhorn_probs_from_logits,
    compute_b2_tenpai_probs_np,
    compute_world_threat_keys_np,
    decode_b2_wait_probs_jax,
    extract_dep_phys_6d_np,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    is_nwm_b2_meta,
    resolve_b2_danger_logit_bias,
    resolve_b2_logit_bias,
    resolve_infonce_score_offset_mode,
)
from hydra3_v8.runtime.b1_sinkhorn import (
    _bf16_u16_to_f32 as _bf16_u16_to_f32,
)
from hydra3_v8.runtime.b1_sinkhorn import (
    _build_tile_adj_34 as _build_tile_adj_34,
)
from hydra3_v8.runtime.b1_sinkhorn import (
    _kish_ess_ratio_1d as _kish_ess_ratio_1d,
)
from hydra3_v8.runtime.b1_sinkhorn import (
    _popcount_u32 as _popcount_u32,
)
from hydra3_v8.runtime.bucket_warmup import (
    PlannedWave,
    apply_prior_kl_floor_np,
    asympcs_prune_survivors,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_crn_waves,
    plan_model_grouped_crn_waves,
    resolve_rollout_wave_cap,
    resolve_sb_buckets,
    warmup_loaded_tpu_models,
    warmup_v8_tpu_buckets,
)
from hydra3_v8.runtime.bucket_warmup import (
    _plan_model_grouped_group as _plan_model_grouped_group,
)
from hydra3_v8.runtime.bucket_warmup import (
    _update_stage1_cv_slices_np as _update_stage1_cv_slices_np,
)
from hydra3_v8.runtime.common import (
    LoadedTpuSearchModels,
    parse_dep_phys_gamma,
    prefetch_d2h,
)
from hydra3_v8.runtime.common import (
    _DecoupledInfoNCEIndexedFn as _DecoupledInfoNCEIndexedFn,
)
from hydra3_v8.runtime.common import (
    _same_infer_pytree_sig as _same_infer_pytree_sig,
)
from hydra3_v8.runtime.common import (
    _twin_collapse_mask_and_logits_np as _twin_collapse_mask_and_logits_np,
)
from hydra3_v8.runtime.ep_hook import (
    _CPP_BEP_IMPORT_LOCK as _CPP_BEP_IMPORT_LOCK,
)
from hydra3_v8.runtime.ep_hook import (
    _CPP_BEP_MISSING as _CPP_BEP_MISSING,
)
from hydra3_v8.runtime.ep_hook import (
    _CPP_BEP_TRIED_IMPORT as _CPP_BEP_TRIED_IMPORT,
)
from hydra3_v8.runtime.ep_hook import (
    _get_cpp_bernoulli_ep_batch as _get_cpp_bernoulli_ep_batch,
)
from hydra3_v8.runtime.ep_hook import (
    _mext_has_fused_rank_cube as _mext_has_fused_rank_cube,
)
from hydra3_v8.runtime.ep_hook import (
    _mext_has_fused_rank_cube_stage2 as _mext_has_fused_rank_cube_stage2,
)
from hydra3_v8.runtime.ep_hook import (
    _record_cube_ess_telemetry as _record_cube_ess_telemetry,
)
from hydra3_v8.runtime.ep_hook import (
    apply_bernoulli_ep_np,
    sample_raw_proposal_worlds,
)
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_CF_U32 as _FLAT_W_CF_U32,
)
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_DB_U32 as _FLAT_W_DB_U32,
)
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_EXT_U32 as _FLAT_W_EXT_U32,
)
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_TOK_META_U32 as _FLAT_W_TOK_META_U32,
)
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_TOK_TILE_U32 as _FLAT_W_TOK_TILE_U32,
)
from hydra3_v8.runtime.flat_pub import (
    _FLAT_W_TOK_U32 as _FLAT_W_TOK_U32,
)
from hydra3_v8.runtime.flat_pub import (
    FlatPubLayout,
    pack_coalesced_flat_pub_u32,
    resolve_flat_pub_layout,
)
from hydra3_v8.runtime.flat_pub import (
    _find_slice_key as _find_slice_key,
)
from hydra3_v8.runtime.flat_pub import (
    _get_rollout_pub_slices as _get_rollout_pub_slices,
)
from hydra3_v8.runtime.flat_pub import (
    _is_packed_pub_slices as _is_packed_pub_slices,
)
from hydra3_v8.runtime.flat_pub import (
    _slice_span_u32 as _slice_span_u32,
)
from hydra3_v8.runtime.flat_pub import (
    _slice_start_u32 as _slice_start_u32,
)
from hydra3_v8.runtime.flat_pub import (
    _slice_total_words as _slice_total_words,
)
from hydra3_v8.runtime.flat_pub import (
    _slices_use_start_len as _slices_use_start_len,
)
from hydra3_v8.runtime.infonce_score import (
    _GATHER_ENC_JIT_CACHE as _GATHER_ENC_JIT_CACHE,
)
from hydra3_v8.runtime.infonce_score import (
    _gather_encoded_static as _gather_encoded_static,
)
from hydra3_v8.runtime.infonce_score import (
    _get_gather_enc_jit as _get_gather_enc_jit,
)
from hydra3_v8.runtime.infonce_score import (
    _van_der_corput_phi2_np as _van_der_corput_phi2_np,
)
from hydra3_v8.runtime.infonce_score import (
    _write_stage1_compressed_slice_np as _write_stage1_compressed_slice_np,
)
from hydra3_v8.runtime.infonce_score import (
    apply_root_agari_and_twin_gate_np,
    infonce_systematic_resample_np,
    make_infonce_score_indexed_jit,
    make_infonce_score_jit,
    paired_crn_se_vs_prior_np,
    score_worlds_infonce_batched,
    unpack_encoded_b39,
    weighted_pair_se_np,
)
from hydra3_v8.runtime.model_loader import (
    _RootActorWrapper as _RootActorWrapper,
)
from hydra3_v8.runtime.model_loader import (
    ensure_tpu_import_path,
    extract_top2_cand_tile_mask_np,
    load_ckpt_cfg,
    load_wave_ragged_compat,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    pack_rollout_weights,
)
from hydra3_v8.runtime.orchestration import (
    build_ext_eval_config,
    complete_deferred_rank_cube_stage1_np,
    create_belief_search_pool,
    detect_pool_num_slots,
    load_tpu_search_models,
    resolve_vgrp_ckpt_path,
    validate_v8_config,
)
from hydra3_v8.runtime.portfolio_jits import (
    _ExplicitFusedPortfolioStep as _ExplicitFusedPortfolioStep,
)
from hydra3_v8.runtime.portfolio_jits import (
    _resolve_rollout_bucket_specs as _resolve_rollout_bucket_specs,
)
from hydra3_v8.runtime.portfolio_jits import (
    _rollout_flat_u32_forward_jax as _rollout_flat_u32_forward_jax,
)
from hydra3_v8.runtime.portfolio_jits import (
    _simplified_const_hoisting_enabled as _simplified_const_hoisting_enabled,
)
from hydra3_v8.runtime.portfolio_jits import (
    build_bound_rollout_bucket_jits,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    build_root_actor_jit,
)
from hydra3_v8.runtime.rank_cube_wire import (
    _DEFAULT_ARENA_PAYOFF_F64 as _DEFAULT_ARENA_PAYOFF_F64,
)
from hydra3_v8.runtime.rank_cube_wire import (
    _phi_diff_from_ctrl_all_np as _phi_diff_from_ctrl_all_np,
)
from hydra3_v8.runtime.rank_cube_wire import (
    cube_compress_two_stage_packed_np,
    recompress_rank_cube_stage2_survivors_np,
)
from hydra3_v8.runtime.safe_bayes import (
    _safebayes_softmax_ess as _safebayes_softmax_ess,
)
from hydra3_v8.runtime.safe_bayes import (
    build_v8_summary_dict,
    extract_genbutsu_np,
    extract_zero_risk_np,
    fetch_hero_riichi_snaps,
    print_tick_progress,
    print_v8_summary,
    safebayes_temper_weights_np,
    score_safebayes_riichi_batched,
)
from hydra3_v8.runtime.shortlist_gate import (
    _populate_residual_cv_ctx_np as _populate_residual_cv_ctx_np,
)
from hydra3_v8.runtime.shortlist_gate import (
    _resolve_shortlist_faces_np as _resolve_shortlist_faces_np,
)
from hydra3_v8.runtime.shortlist_gate import (
    _softmax_valid_p_norm_np as _softmax_valid_p_norm_np,
)
from hydra3_v8.runtime.shortlist_gate import (
    _tile_mask_to_shortlist_faces_np as _tile_mask_to_shortlist_faces_np,
)
from hydra3_v8.runtime.shortlist_gate import (
    align_residual_cv_to_candidates_np,
    build_shortlist_np,
    detect_oorasu_4th_must_push_np,
    detect_s4w_roots_np,
    detect_threat_turns_np,
    inject_safe_shortlist_cand_np,
    select_hard_turn_shortlists_np,
)
from hydra3_v8.runtime.world_proposal import same_tile_discard_twin_mask_np, sample_hard_worlds

_MISSING: object = object()
_SUBMODULE_PREFIX = "hydra3_v8.runtime."
_LIVE_EP_HOOK = "hydra3_v8.runtime.ep_hook"
_SUBMODULES: tuple[str, ...] = (
    "b1_sinkhorn",
    "bucket_warmup",
    "common",
    "ep_hook",
    "flat_pub",
    "infonce_score",
    "model_loader",
    "orchestration",
    "portfolio_jits",
    "rank_cube_wire",
    "safe_bayes",
    "shortlist_gate",
    "world_proposal",
)
_OrigEntry = tuple[_types.ModuleType, bool, object]


def _collect_targets(self_mod: _types.ModuleType, name: str) -> list[_types.ModuleType]:
    loaded: list[_types.ModuleType] = []
    for sub in _SUBMODULES:
        full_name = f"{_SUBMODULE_PREFIX}{sub}"
        mod = sys.modules.get(full_name) if full_name in sys.modules else _import_module(full_name)
        if isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    loaded.extend(
        mod
        for mod_name, mod in list(sys.modules.items())
        if mod_name.startswith(_SUBMODULE_PREFIX) and isinstance(mod, _types.ModuleType)
    )
    targets: list[_types.ModuleType] = []
    seen: set[int] = set()
    for mod in loaded:
        if mod is not self_mod and id(mod) not in seen and name in mod.__dict__:
            seen.add(id(mod))
            targets.append(mod)
    return targets


def _restore_target_attr(mod: _types.ModuleType, name: str, existed: bool, orig: object) -> None:
    if existed:
        setattr(mod, name, orig)
    elif type(mod) is _types.ModuleType:
        mod.__dict__.pop(name, None)
    elif name in mod.__dict__ or (
        isinstance(mod.__dict__.get("_orig_sub_attrs"), dict)
        and name in mod.__dict__["_orig_sub_attrs"]
    ):
        delattr(mod, name)


class _RuntimeReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[_OrigEntry]]

    def __getattribute__(self, name: str) -> object:
        if name == "_CPP_BEP_TRIED_IMPORT":
            return getattr(sys.modules.get(_LIVE_EP_HOOK) or _import_module(_LIVE_EP_HOOK), name)
        return super().__getattribute__(name)

    def __setattr__(self, name: str, value: object) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        targets = _collect_targets(self, name)
        orig_map: dict[str, list[_OrigEntry]] | None = self.__dict__.get("_orig_sub_attrs")
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        if name not in orig_map:
            saved = [
                (m, ex, m.__dict__[name] if ex else getattr(m, name, _MISSING))
                for m in targets
                for ex in (name in m.__dict__,)
            ]
            if saved:
                orig_map[name] = saved
            for mod in targets:
                setattr(mod, name, value)
        else:
            saved = orig_map[name]
            if all(value is orig for _, _, orig in saved):
                for mod, existed, orig in saved:
                    _restore_target_attr(mod, name, existed, orig)
                orig_map.pop(name, None)
            else:
                saved_ids = {id(mod) for mod, _, _ in saved}
                for mod in targets:
                    if id(mod) not in saved_ids:
                        ex = name in mod.__dict__
                        saved.append(
                            (mod, ex, mod.__dict__[name] if ex else getattr(mod, name, _MISSING))
                        )
                        saved_ids.add(id(mod))
                for mod, _, _ in saved:
                    setattr(mod, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, list[_OrigEntry]] | None = self.__dict__.get("_orig_sub_attrs")
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if saved is not None:
            for mod, existed, orig in saved:
                _restore_target_attr(mod, name, existed, orig)
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)


_module = sys.modules[__name__]
object.__setattr__(_module, "_orig_sub_attrs", {})
_module.__class__ = _RuntimeReexportModule

__all__ = (
    "DESC_COL_FROM_DRAW",
    "DESC_COL_KIND",
    "DESC_COL_PRIMARY_FACE",
    "DESC_COL_PRIMARY_RED",
    "INFONCE_G_BUCKETS",
    "KIND_ANKAN",
    "KIND_CHI",
    "KIND_DAIMINKAN",
    "KIND_DISCARD",
    "KIND_KAKAN",
    "KIND_PON",
    "KIND_RIICHI_DISCARD",
    "KIND_RON",
    "KIND_TSUMO",
    "KIND_TSUMOGIRI",
    "ROLLOUT_BUCKETS",
    "TOK_HERO_SEAT_ROW",
    "TOK_MATCH_COL_CERT_BOTTOM",
    "TOK_MATCH_COL_CERT_TOP",
    "TOK_MATCH_COL_IS_HAITEI",
    "TOK_MATCH_COL_IS_OORASU",
    "TOK_MATCH_COL_IS_OVERTIME",
    "TOK_MATCH_COL_IS_SOUTH4_PLUS",
    "TOK_MATCH_COL_OORASU_SUB30K",
    "TOK_MATCH_COL_STILL_4TH_ENDS",
    "TOK_MATCH_ROW",
    "TOK_OPP_SEAT_SLICE",
    "TOK_SEAT_COL_IS_DEALER",
    "TOK_SEAT_COL_MELD_COUNT",
    "TOK_SEAT_COL_MELD_COUNT_V71",
    "TOK_SEAT_COL_OPEN_MELD_COUNT",
    "TOK_SEAT_COL_RANK_4TH",
    "TOK_SEAT_COL_RIICHI",
    "TOK_SEAT_COL_RIICHI_V71",
    "TOK_TILE_COL_IS_MIN_D_SH",
    "TOK_TILE_COL_SEEN4",
    "VALID_JOINT_DFA_MODES",
    "Any",
    "Callable",
    "FlatPubLayout",
    "Future",
    "LoadedTpuSearchModels",
    "Mapping",
    "NamedTuple",
    "Path",
    "PlannedWave",
    "Sequence",
    "ThreadPoolExecutor",
    "align_residual_cv_to_candidates_np",
    "annotations",
    "apply_bernoulli_ep_np",
    "apply_dep_phys_residual_np",
    "apply_prior_kl_floor_np",
    "apply_root_agari_and_twin_gate_np",
    "asympcs_prune_survivors",
    "b1_sinkhorn_probs_from_logits",
    "build_bound_rollout_bucket_jits",
    "build_ext_eval_config",
    "build_fused_portfolio_rollout_jits",
    "build_rollout_bucket_jits",
    "build_root_actor_jit",
    "build_shortlist_np",
    "build_v8_summary_dict",
    "cf_wait",
    "complete_deferred_rank_cube_stage1_np",
    "compute_b2_tenpai_probs_np",
    "compute_world_threat_keys_np",
    "create_belief_search_pool",
    "cube_compress_two_stage_packed_np",
    "dataclass",
    "decode_b2_wait_probs_jax",
    "derive_joint_root_seed_u64",
    "detect_oorasu_4th_must_push_np",
    "detect_pool_num_slots",
    "detect_s4w_roots_np",
    "detect_threat_turns_np",
    "ensure_tpu_import_path",
    "extract_dep_phys_6d_np",
    "extract_genbutsu_np",
    "extract_shortlist_has_non_discard_np",
    "extract_shortlist_tile_faces_np",
    "extract_top2_cand_tile_mask_np",
    "extract_zero_risk_np",
    "fetch_hero_riichi_snaps",
    "field",
    "importlib",
    "infonce_systematic_resample_np",
    "inject_safe_shortlist_cand_np",
    "is_nwm_b2_meta",
    "load_ckpt_cfg",
    "load_lpl_calibration_cached",
    "load_tpu_search_models",
    "load_wave_ragged_compat",
    "lru_cache",
    "make_infonce_score_indexed_jit",
    "make_infonce_score_jit",
    "make_root_actor_wrapper",
    "make_sb_actor_wrapper",
    "math",
    "np",
    "os",
    "overload",
    "pack_coalesced_flat_pub_u32",
    "pack_rollout_weights",
    "paired_crn_se_vs_prior_np",
    "parse_dep_phys_gamma",
    "pick_bucket",
    "plan_adaptive_k_stages",
    "plan_crn_waves",
    "plan_model_grouped_crn_waves",
    "prefetch_d2h",
    "print_tick_progress",
    "print_v8_summary",
    "recompress_rank_cube_stage2_survivors_np",
    "resolve_b2_danger_logit_bias",
    "resolve_b2_logit_bias",
    "resolve_flat_pub_layout",
    "resolve_infonce_score_offset_mode",
    "resolve_proposal_mode",
    "resolve_resampler",
    "resolve_rollout_wave_cap",
    "resolve_sb_buckets",
    "resolve_vgrp_ckpt_path",
    "safebayes_temper_weights_np",
    "same_tile_discard_twin_mask_np",
    "sample_defensive_mis_worlds",
    "sample_hard_worlds",
    "sample_joint_dfa_lpl_worlds",
    "sample_raw_proposal_worlds",
    "score_safebayes_riichi_batched",
    "score_worlds_infonce_batched",
    "select_hard_turn_shortlists_np",
    "sys",
    "threading",
    "unpack_encoded_b39",
    "validate_v8_config",
    "warmup_loaded_tpu_models",
    "warmup_v8_tpu_buckets",
    "weighted_pair_se_np",
)
