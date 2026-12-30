"""Shared imports and helpers for split search_v8_tpu tests."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import types
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

# Allow direct execution via `python3 hydra3_v8/tests/test_search_v8_tpu.py`.
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8._runtime import (  # noqa: E402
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
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_SEAT_COL_OPEN_MELD_COUNT,
    TOK_SEAT_COL_RANK_4TH,
    TOK_SEAT_COL_RIICHI,
    TOK_SEAT_COL_RIICHI_V71,
    TOK_TILE_COL_IS_MIN_D_SH,
    TOK_TILE_COL_SEEN4,
    _simplified_const_hoisting_enabled,
    _van_der_corput_phi2_np,
    apply_dep_phys_residual_np,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    b1_sinkhorn_probs_from_logits,
    build_bound_rollout_bucket_jits,
    build_ext_eval_config,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    build_v8_summary_dict,
    compute_world_threat_keys_np,
    create_belief_search_pool,
    detect_oorasu_4th_must_push_np,
    detect_s4w_roots_np,
    detect_threat_turns_np,
    ensure_tpu_import_path,
    extract_dep_phys_6d_np,
    extract_genbutsu_np,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    extract_zero_risk_np,
    infonce_systematic_resample_np,
    inject_safe_shortlist_cand_np,
    load_ckpt_cfg,
    make_sb_actor_wrapper,
    pack_coalesced_flat_pub_u32,
    parse_dep_phys_gamma,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_crn_waves,
    plan_model_grouped_crn_waves,
    recompress_rank_cube_stage2_survivors_np,
    resolve_b2_danger_logit_bias,
    resolve_flat_pub_layout,
    resolve_sb_buckets,
    safebayes_temper_weights_np,
    same_tile_discard_twin_mask_np,
    sample_hard_worlds,
    score_safebayes_riichi_batched,
    score_worlds_infonce_batched,
    select_hard_turn_shortlists_np,
    warmup_v8_tpu_buckets,
)
from hydra3_v8.search_v8_tpu import (  # noqa: E402
    _TAIL_COALESCE_MAX_ACT,
    _TAIL_COALESCE_MAX_PUB,
    _TAIL_COALESCE_MAX_SUM,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _make_root_copy_id,
    _normalize_negative_csv_argv,
    _resolve_progress_log_every,
    assign_world_portfolio_models,
    build_arg_parser,
    build_shortlist,
    derive_anti_gridlock_root_seed,
    parse_rollout_portfolio,
    plan_seq_halving_stages,
    resolve_b2_logit_bias,
    resolve_vgrp_ckpt_path,
    select_v8_final_action_with_anti_gridlock,
    select_v8_search_action,
    select_v8_seq_halving,
)


def _assert_raises(
    exc_type: type[BaseException], match: str, fn: Any, *args: Any, **kw: Any
) -> None:
    try:
        fn(*args, **kw)
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _f32_to_bf16_u16(val: float) -> np.uint16:
    bits = np.asarray([val], dtype=np.float32).view(np.uint32)[0]
    return np.uint16(bits >> np.uint32(16))


def _pack_phys_word_v8(
    can_win_faces: list[int],
    legal_ron_faces: list[int],
    *,
    tenpai: bool | None = None,
    opp_riichi: bool = False,
    dora_red: int = 1,
) -> np.ndarray:
    cw = 0
    for f in can_win_faces:
        cw |= 1 << int(f)
    lr = 0
    for f in legal_ron_faces:
        lr |= 1 << int(f)
    is_ten = (cw != 0) if tenpai is None else bool(tenpai)
    w0 = cw & 0xFFFFFFFF
    w1 = lr & 0xFFFFFFFF
    w2 = (
        ((cw >> 32) & 1)
        | (((cw >> 33) & 1) << 1)
        | (((lr >> 32) & 1) << 2)
        | (((lr >> 33) & 1) << 3)
        | ((1 << 4) if is_ten else 0)
        | ((1 << 7) if opp_riichi else 0)
        | ((min(max(int(dora_red), 0), 16) & 0xFF) << 24)
    )
    return np.array([w0, w1, w2, 0], dtype=np.uint32)


def _mock_soa_flat_part_slices(
    b: int, _b_min: int = 0, wire_version: int = 6
) -> dict[str, tuple[int, int]]:
    wv = int(wire_version)
    off = 0
    out: dict[str, tuple[int, int]] = {}

    def _take(name: str, raw_w: int) -> None:
        nonlocal off
        aligned = ((raw_w + 127) // 128) * 128
        out[name] = (off, off + aligned)
        off += aligned

    _take("maj_tok_u16", b * 39 * 64)
    if wv in (7, 8):
        _take("maj_tok_ext_u16", b * 39 * 8)
    if wv == 7:
        _take("maj_cand_feat_u16", b * 32 * 8)
    max_ev = 96 if wv == 7 else 72
    _take("maj_ev_u32", b * max_ev)
    _take("maj_desc_bk_i8", b * 128)
    _take("meta_i32", 2 * b)
    out["total_words"] = (0, off)
    return out


__all__ = [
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
    "TOK_SEAT_COL_MELD_COUNT",
    "TOK_SEAT_COL_MELD_COUNT_V71",
    "TOK_SEAT_COL_OPEN_MELD_COUNT",
    "TOK_SEAT_COL_RANK_4TH",
    "TOK_SEAT_COL_RIICHI",
    "TOK_SEAT_COL_RIICHI_V71",
    "TOK_TILE_COL_IS_MIN_D_SH",
    "TOK_TILE_COL_SEEN4",
    "_REPO_ROOT",
    "_TAIL_COALESCE_MAX_ACT",
    "_TAIL_COALESCE_MAX_PUB",
    "_TAIL_COALESCE_MAX_SUM",
    "Any",
    "Future",
    "Path",
    "ThreadPoolExecutor",
    "V8SearchConfig",
    "V8SearchEngine",
    "V8SearchTelemetry",
    "_assert_raises",
    "_f32_to_bf16_u16",
    "_make_root_copy_id",
    "_mock_soa_flat_part_slices",
    "_normalize_negative_csv_argv",
    "_pack_phys_word_v8",
    "_resolve_progress_log_every",
    "_simplified_const_hoisting_enabled",
    "_van_der_corput_phi2_np",
    "apply_dep_phys_residual_np",
    "apply_prior_kl_floor_np",
    "apply_root_agari_and_twin_gate_np",
    "assign_world_portfolio_models",
    "asympcs_prune_survivors",
    "b1_sinkhorn_probs_from_logits",
    "build_arg_parser",
    "build_bound_rollout_bucket_jits",
    "build_ext_eval_config",
    "build_fused_portfolio_rollout_jits",
    "build_rollout_bucket_jits",
    "build_shortlist",
    "build_v8_summary_dict",
    "compute_world_threat_keys_np",
    "create_belief_search_pool",
    "derive_anti_gridlock_root_seed",
    "detect_oorasu_4th_must_push_np",
    "detect_s4w_roots_np",
    "detect_threat_turns_np",
    "ensure_tpu_import_path",
    "extract_dep_phys_6d_np",
    "extract_genbutsu_np",
    "extract_shortlist_has_non_discard_np",
    "extract_shortlist_tile_faces_np",
    "extract_zero_risk_np",
    "infonce_systematic_resample_np",
    "inject_safe_shortlist_cand_np",
    "json",
    "load_ckpt_cfg",
    "make_sb_actor_wrapper",
    "math",
    "np",
    "pack_coalesced_flat_pub_u32",
    "parse_dep_phys_gamma",
    "parse_rollout_portfolio",
    "patch",
    "pick_bucket",
    "plan_adaptive_k_stages",
    "plan_crn_waves",
    "plan_model_grouped_crn_waves",
    "plan_seq_halving_stages",
    "recompress_rank_cube_stage2_survivors_np",
    "resolve_b2_danger_logit_bias",
    "resolve_b2_logit_bias",
    "resolve_flat_pub_layout",
    "resolve_sb_buckets",
    "resolve_vgrp_ckpt_path",
    "safebayes_temper_weights_np",
    "same_tile_discard_twin_mask_np",
    "sample_hard_worlds",
    "score_safebayes_riichi_batched",
    "score_worlds_infonce_batched",
    "select_hard_turn_shortlists_np",
    "select_v8_final_action_with_anti_gridlock",
    "select_v8_search_action",
    "select_v8_seq_halving",
    "sys",
    "tempfile",
    "types",
    "warmup_v8_tpu_buckets",
]
