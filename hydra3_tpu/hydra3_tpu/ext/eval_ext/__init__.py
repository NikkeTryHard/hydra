"""Canonical TPU external evaluator package API (ADR-V72-054)."""

from __future__ import annotations

import contextlib as contextlib
import functools as functools
import gc as gc
import importlib as importlib
import inspect as inspect
import json as json
import math as math
import os as os
import threading as threading
import time as time
from collections.abc import Callable as Callable
from collections.abc import Mapping as Mapping
from collections.abc import Sequence as Sequence
from concurrent.futures import Future as Future
from concurrent.futures import ThreadPoolExecutor as ThreadPoolExecutor
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from dataclasses import replace as replace
from pathlib import Path as Path
from typing import Any as Any
from typing import Protocol as Protocol
from typing import runtime_checkable as runtime_checkable

import jax as jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open

from hydra3_tpu.config import CAND_FEAT_COLS_V73 as CAND_FEAT_COLS_V73
from hydra3_tpu.config import TOK_EXT_COLS_V73 as TOK_EXT_COLS_V73
from hydra3_tpu.config import WIRE_VERSION_V8 as WIRE_VERSION_V8
from hydra3_tpu.config import WIRE_VERSION_V72 as WIRE_VERSION_V72
from hydra3_tpu.config import WIRE_VERSION_V73 as WIRE_VERSION_V73
from hydra3_tpu.config import KernelBackend as KernelBackend
from hydra3_tpu.config import V72ModelConfig as V72ModelConfig
from hydra3_tpu.config import detect_tpu_kernel_config as detect_tpu_kernel_config
from hydra3_tpu.config import infer_model_cfg_from_ckpt as infer_model_cfg_from_ckpt
from hydra3_tpu.config import supports_vertical_vmem_backbone as supports_vertical_vmem_backbone
from hydra3_tpu.config import wire_has_cand_feat as wire_has_cand_feat
from hydra3_tpu.config import wire_has_tok_ext as wire_has_tok_ext
from hydra3_tpu.eval_tpu import EvalInferParams as EvalInferParams
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict as eval_infer_params_to_dict
from hydra3_tpu.eval_tpu import pack_eval_infer_params as pack_eval_infer_params
from hydra3_tpu.ext.eval_ext import (
    aivat_scoring as aivat_scoring,
)
from hydra3_tpu.ext.eval_ext import (
    cli_entry as cli_entry,
)
from hydra3_tpu.ext.eval_ext import (
    combat_metrics as combat_metrics,
)
from hydra3_tpu.ext.eval_ext import (
    config as config,
)
from hydra3_tpu.ext.eval_ext import (
    eval_setup as eval_setup,
)
from hydra3_tpu.ext.eval_ext import (
    json_summary as json_summary,
)
from hydra3_tpu.ext.eval_ext import (
    ktest_diag as ktest_diag,
)
from hydra3_tpu.ext.eval_ext import (
    model_loaders as model_loaders,
)
from hydra3_tpu.ext.eval_ext import (
    opponent_load as opponent_load,
)
from hydra3_tpu.ext.eval_ext import (
    opponent_stage as opponent_stage,
)
from hydra3_tpu.ext.eval_ext import (
    pass_branches as pass_branches,
)
from hydra3_tpu.ext.eval_ext import (
    pass_helpers as pass_helpers,
)
from hydra3_tpu.ext.eval_ext import (
    pass_loop as pass_loop,
)
from hydra3_tpu.ext.eval_ext import (
    pass_runner as pass_runner,
)
from hydra3_tpu.ext.eval_ext import (
    pass_staging as pass_staging,
)
from hydra3_tpu.ext.eval_ext import (
    pass_state as pass_state,
)
from hydra3_tpu.ext.eval_ext import (
    pass_tail_helpers as pass_tail_helpers,
)
from hydra3_tpu.ext.eval_ext import (
    pass_tail_merge as pass_tail_merge,
)
from hydra3_tpu.ext.eval_ext import (
    pass_warmup as pass_warmup,
)
from hydra3_tpu.ext.eval_ext import (
    pool_runner as pool_runner,
)
from hydra3_tpu.ext.eval_ext import (
    tail_merge as tail_merge,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _betacf as _betacf,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _compute_mean_and_cov4 as _compute_mean_and_cov4,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _compute_metrics_from_rates as _compute_metrics_from_rates,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _compute_pl_delta_stats as _compute_pl_delta_stats,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _compute_pl_oof_ss as _compute_pl_oof_ss,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _fit_fold_ridge_with_lambda as _fit_fold_ridge_with_lambda,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _populate_metrics_from_mean_cov as _populate_metrics_from_mean_cov,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _quad_form_4 as _quad_form_4,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    _welch_df as _welch_df,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    asymp_cs95_multiplier as asymp_cs95_multiplier,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    compute_zero_bias_diagnostics as compute_zero_bias_diagnostics,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    reg_incomplete_beta as reg_incomplete_beta,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    student_t_crit95 as student_t_crit95,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    student_t_pdf as student_t_pdf,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    student_t_two_sided_tail as student_t_two_sided_tail,
)
from hydra3_tpu.ext.eval_ext.aivat_scoring import (
    summarize_eval_quads_with_diag as summarize_eval_quads_with_diag,
)
from hydra3_tpu.ext.eval_ext.cli_entry import (
    evaluate_ext_tpu as evaluate_ext_tpu,
)
from hydra3_tpu.ext.eval_ext.combat_metrics import (
    EvalCombatCounts as EvalCombatCounts,
)
from hydra3_tpu.ext.eval_ext.combat_metrics import (
    EvalMetricsBlock as EvalMetricsBlock,
)
from hydra3_tpu.ext.eval_ext.combat_metrics import (
    combat_counts_to_dict as combat_counts_to_dict,
)
from hydra3_tpu.ext.eval_ext.combat_metrics import (
    decompose_pl120_thresholds as decompose_pl120_thresholds,
)
from hydra3_tpu.ext.eval_ext.config import (
    AIVAT_CHANNELS as AIVAT_CHANNELS,
)
from hydra3_tpu.ext.eval_ext.config import (
    AIVAT_MIN_QUADS_PER_DIR as AIVAT_MIN_QUADS_PER_DIR,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_EVAL_COMBAT_SLOTS as K_EVAL_COMBAT_SLOTS,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_HOTELLING_BIAS_FAIL_P as K_HOTELLING_BIAS_FAIL_P,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_MR_W as K_MR_W,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_PL_NORM_W as K_PL_NORM_W,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_PL_RAW_W as K_PL_RAW_W,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_PT7D_W as K_PT7D_W,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_PT9D_W as K_PT9D_W,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_RIDGE_GAMMAS as K_RIDGE_GAMMAS,
)
from hydra3_tpu.ext.eval_ext.config import (
    K_Z95 as K_Z95,
)
from hydra3_tpu.ext.eval_ext.config import (
    VALID_OPP_TYPES as VALID_OPP_TYPES,
)
from hydra3_tpu.ext.eval_ext.config import (
    EvalAivatFitDiag as EvalAivatFitDiag,
)
from hydra3_tpu.ext.eval_ext.config import (
    ExtEvalConfig as ExtEvalConfig,
)
from hydra3_tpu.ext.eval_ext.config import (
    ExtEvalPool as ExtEvalPool,
)
from hydra3_tpu.ext.eval_ext.config import (
    QuadEvalRecord as QuadEvalRecord,
)
from hydra3_tpu.ext.eval_ext.config import (
    default_nn_buckets as default_nn_buckets,
)
from hydra3_tpu.ext.eval_ext.json_summary import (
    _combine_bidirectional_quads_with_dir_rates as _combine_bidirectional_quads_with_dir_rates,
)
from hydra3_tpu.ext.eval_ext.json_summary import (
    atomic_write_json as atomic_write_json,
)
from hydra3_tpu.ext.eval_ext.json_summary import (
    build_eval_json_summary as build_eval_json_summary,
)
from hydra3_tpu.ext.eval_ext.json_summary import (
    combine_bidirectional_quads_with_diag as combine_bidirectional_quads_with_diag,
)
from hydra3_tpu.ext.eval_ext.ktest_diag import (
    _run_ktest_diagnostics as _run_ktest_diagnostics,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _align128_elems as _align128_elems,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _apply_rec_loops_override as _apply_rec_loops_override,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _call_with_optional_precision as _call_with_optional_precision,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _eps_flat_layout as _eps_flat_layout,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _extract_best_idx as _extract_best_idx,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _inspect_safetensors_header as _inspect_safetensors_header,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _load_v72_infer_params as _load_v72_infer_params,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _make_v72_greedy_jit as _make_v72_greedy_jit,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _make_v72_greedy_with_logits_jit as _make_v72_greedy_with_logits_jit,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _pack_eps_dict_to_flat as _pack_eps_dict_to_flat,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _resolve_v72_cfg_from_ckpt as _resolve_v72_cfg_from_ckpt,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _select_v72_greedy_action as _select_v72_greedy_action,
)
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _unpack_eps_flat as _unpack_eps_flat,
)
from hydra3_tpu.ext.eval_ext.pool_runner import (
    _OpponentAdapter as _OpponentAdapter,
)
from hydra3_tpu.ext.eval_ext.pool_runner import (
    create_ext_eval_pool as create_ext_eval_pool,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _can_merge_hero_counts as _can_merge_hero_counts,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _can_merge_opp_preps as _can_merge_opp_preps,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _concat_pad_axis0 as _concat_pad_axis0,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _merge_mortal_p2_dicts as _merge_mortal_p2_dicts,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _merge_opp_preps as _merge_opp_preps,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _opp_preps_structurally_mergeable as _opp_preps_structurally_mergeable,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _pick_bucket_ext as _pick_bucket_ext,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _resolve_eps_search_opp_buckets as _resolve_eps_search_opp_buckets,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _resolve_eps_warmup_plan as _resolve_eps_warmup_plan,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _resolve_merged_opp_buckets as _resolve_merged_opp_buckets,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _resolve_tail_merge_alive_cap as _resolve_tail_merge_alive_cap,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _StagedCohort as _StagedCohort,
)
from hydra3_tpu.ext.eval_ext.tail_merge import (
    _TwoStageHandle as _TwoStageHandle,
)
from hydra3_tpu.ext.hydra711_net import V71_ACTION_WIDTH as V71_ACTION_WIDTH
from hydra3_tpu.ext.hydra711_net import V71_MAX_LEGAL_CANDS as V71_MAX_LEGAL_CANDS
from hydra3_tpu.ext.hydra711_net import V71_SEQ_LEN as V71_SEQ_LEN
from hydra3_tpu.ext.hydra711_net import V71_TOKEN_WIDTH as V71_TOKEN_WIDTH
from hydra3_tpu.ext.hydra711_net import hydra711_forward_batch as hydra711_forward_batch
from hydra3_tpu.ext.hydra711_net import (
    load_hydra711_params_and_config as load_hydra711_params_and_config,
)
from hydra3_tpu.ext.hydra711_net import pack_hydra711_params as pack_hydra711_params
from hydra3_tpu.ext.hydra711_rollout_vmem import V711_DEPTH as V711_DEPTH
from hydra3_tpu.ext.hydra711_rollout_vmem import V711_FF as V711_FF
from hydra3_tpu.ext.hydra711_rollout_vmem import V711_HEADS as V711_HEADS
from hydra3_tpu.ext.hydra711_rollout_vmem import V711_WIDTH as V711_WIDTH
from hydra3_tpu.ext.hydra711_rollout_vmem import (
    Hydra711ScorerVmemWeights as Hydra711ScorerVmemWeights,
)
from hydra3_tpu.ext.hydra711_rollout_vmem import Hydra711VmemWeights as Hydra711VmemWeights
from hydra3_tpu.ext.hydra711_rollout_vmem import (
    pack_hydra711_scorer_vmem_weights as pack_hydra711_scorer_vmem_weights,
)
from hydra3_tpu.ext.hydra711_rollout_vmem import (
    pack_hydra711_vmem_weights as pack_hydra711_vmem_weights,
)
from hydra3_tpu.ext.mortal_net import MORTAL_ACT_SPACE as MORTAL_ACT_SPACE
from hydra3_tpu.ext.mortal_net import MORTAL_IN_CH as MORTAL_IN_CH
from hydra3_tpu.ext.mortal_net import MORTAL_PACKED_BIN_WORDS as MORTAL_PACKED_BIN_WORDS
from hydra3_tpu.ext.mortal_net import MORTAL_PACKED_CONT_CH as MORTAL_PACKED_CONT_CH
from hydra3_tpu.ext.mortal_net import MORTAL_SEQ_LEN as MORTAL_SEQ_LEN
from hydra3_tpu.ext.replay_logger import ReplayLogger as ReplayLogger
from hydra3_tpu.kernels.dispatch import make_kernel_ops as make_kernel_ops
from hydra3_tpu.model import ParamsDict as ParamsDict
from hydra3_tpu.model import forward_model as forward_model
from hydra3_tpu.safetensors_io import ensure_v73_wire_params as ensure_v73_wire_params
from hydra3_tpu.safetensors_io import init_model_params as init_model_params
from hydra3_tpu.safetensors_io import load_safetensors_params as load_safetensors_params

_REEXPORTED = (jnp, np)

_SUBMODULES = (
    config,
    combat_metrics,
    aivat_scoring,
    json_summary,
    model_loaders,
    ktest_diag,
    tail_merge,
    pool_runner,
    cli_entry,
    eval_setup,
    pass_state,
    pass_staging,
    pass_helpers,
    pass_warmup,
    pass_tail_helpers,
    pass_tail_merge,
    pass_loop,
    pass_branches,
    pass_runner,
    opponent_load,
    opponent_stage,
)
_REEXPORTED = (
    contextlib,
    functools,
    gc,
    importlib,
    inspect,
    json,
    math,
    os,
    threading,
    time,
    Callable,
    Mapping,
    Sequence,
    Future,
    ThreadPoolExecutor,
    dataclass,
    field,
    replace,
    Path,
    Any,
    Protocol,
    runtime_checkable,
    jax,
    jnp,
    np,
    st_safe_open,
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    KernelBackend,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
    wire_has_cand_feat,
    wire_has_tok_ext,
    EvalInferParams,
    eval_infer_params_to_dict,
    pack_eval_infer_params,
    make_kernel_ops,
    ParamsDict,
    forward_model,
    ensure_v73_wire_params,
    init_model_params,
    load_safetensors_params,
    V71_ACTION_WIDTH,
    V71_MAX_LEGAL_CANDS,
    V71_SEQ_LEN,
    V71_TOKEN_WIDTH,
    hydra711_forward_batch,
    load_hydra711_params_and_config,
    pack_hydra711_params,
    V711_DEPTH,
    V711_FF,
    V711_HEADS,
    V711_WIDTH,
    Hydra711ScorerVmemWeights,
    Hydra711VmemWeights,
    pack_hydra711_scorer_vmem_weights,
    pack_hydra711_vmem_weights,
    MORTAL_ACT_SPACE,
    MORTAL_IN_CH,
    MORTAL_PACKED_BIN_WORDS,
    MORTAL_PACKED_CONT_CH,
    MORTAL_SEQ_LEN,
    ReplayLogger,
)
