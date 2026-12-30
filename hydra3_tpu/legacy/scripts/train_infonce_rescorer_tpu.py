"""Path C1 3M `dropout=0.2` InfoNCE World-Plausibility Rescorer Trainer on TPU v6e-1 (~25-30 min).

Trains `InfoNCERescorerConfig(actor_width=512, width=256, depth=2, heads=4, ff_dim=768,
dropout=0.2)` over real mid-kyoku roots (oversampling opp Riichi, 1+ opp melds, late wall
`lw <= 20`, and Hero tenpai/1-shanten) from diverse mixed-opponent tables:
- Extracts ground-truth `w_true [G, 1, 4, 37]` via `_mahcu_tpu_ext.extract_true_worlds_batch`.
- Proposes `K_neg` (default `63`) conserved valid negatives via
  `sample_conserved_worlds_b1_b2_batch` (`b2_logit_bias = -ln(b2_pos_weight)`,
  `enable_non_riichi_shanten_match=True`, yaku-valid SWAR refiner).
- Preserves exact duplicate-of-positive multiplicity in the InfoNCE denominator
  (`exclude_dup_neg=False`, Report #6 §9.5 / Lean Theorem #109) and minimizes InfoNCE
  cross-entropy (`target=0`, `dropout=0.2`, AdamW `lr=3e-4`, `wd=0.01`, cosine LR) with
  exact symmetric importance-weight offsets for `defensive_mis` (`log_w_mis_exact`) and
  `scarcity_seq` (`log_w_base_exact`, Lean Theorem #111).
- Evaluates held-out `val_nce_loss`, `val_top1`, `val_top5`, `val_top16`,
  `val_mean_true_rank`, and `val_ess_frac` at `K_prop=192`, logs to ClearML
  (`--clearml-log`), and saves via `save_infonce_rescorer(--out-ckpt)`.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    default_max_events_for_wire,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
    wire_has_cand_feat,
    wire_has_tok_ext,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.infonce_rescorer import (
    InfoNCEOptState,
    InfoNCERescorerConfig,
    detect_duplicate_negatives,
    infonce_loss_and_metrics,
    infonce_param_allows_wd,
    infonce_train_step,
    init_infonce_opt_state,
    init_infonce_rescorer_params,
    save_infonce_rescorer,
    score_worlds,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict, forward_model
from hydra3_tpu.optim import update_ema
from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk
from hydra3_tpu.safetensors_io import (
    count_params,
    get_git_sha,
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
)
from jax import lax
from safetensors import safe_open as st_safe_open

try:
    from hydra3_v8._runtime import (
        b1_sinkhorn_probs_from_logits,
        decode_b2_wait_probs_jax,
        is_nwm_b2_meta,
    )
except ImportError:
    _repo_root = str(Path(__file__).resolve().parents[3])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from hydra3_v8._runtime import (
        b1_sinkhorn_probs_from_logits,
        decode_b2_wait_probs_jax,
        is_nwm_b2_meta,
    )


FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset((81000, 91000))

_GENBUTSU_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98)
_TOK_MATCH_ROW: int = 38
_TOK_OPP_SEAT_SLICE: slice = slice(35, 38)
_TOK_MATCH_COL_LIVE_WALL: int = 15
_TOK_MATCH_COL_MAX_OPP_MELDS: int = 100
_TOK_MATCH_COL_OPP_RIICHI_ANY: int = 102
_TOK_SEAT_COL_OPEN_MELDS: int = 93
_TOK_SEAT_COL_RIICHI: int = 94
_TOK_TILE_COL_OWN_WAIT: int = 16
_TOK_TILE_COL_SHANTEN_INV7: int = 18

TACT_BIT_OPP_RIICHI: int = 1
TACT_BIT_OPP_MELD: int = 2
TACT_BIT_LATE_WALL: int = 4
TACT_BIT_HERO_TENPAI_1SH: int = 8

_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_KIND_RIICHI_DISCARD: int = 3
_SHORTLIST_MAX_M: int = 4
_DEFENSIVE_MIS_OFFSET_CLIP: float = 60.0
_DEFENSIVE_MIS_FALLBACK_WARNED: bool = False
_SEQ_DFA_FALLBACK_WARNED: bool = False
_DEFENSIVE_MIS_PER_SLOT_KEYS: frozenset[str] = frozenset(
    (
        "worlds_4x37",
        "world_valid",
        "log_w_mis_f64",
        "log_w_mis",
        "log_w_base_f64",
        "log_w_base",
        "ratio_rmix_over_r0_f64",
        "ratio_f64",
        "ratio_rmix_over_r0",
        "branch_id_u8",
        "branch_id",
        "in_e_u8",
        "in_e",
        "in_v_u8",
        "in_v",
    )
)


def _tok_to_f32_np(tok: np.ndarray) -> np.ndarray:
    arr = np.asarray(tok)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def extract_genbutsu_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract strictly public `[B, 3, 34]` uint8 genbutsu mask from v7.2 public tokens."""
    arr = np.asarray(tok_pub_128)
    sel = _tok_to_f32_np(arr[:, 0:34, _GENBUTSU_COLS])
    hi = sel > 0.5
    return np.ascontiguousarray(np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2), dtype=np.uint8)


def extract_tactical_flags_and_weights(
    tok_pub_128: np.ndarray,
    *,
    late_wall_thr: int = 20,
    min_live_wall: int = 0,
    max_live_wall: int = 66,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify mid-kyoku roots and assign tactical oversampling probabilities.

    Returns `(eligible_mask [B] bool, tact_flags [B] uint8, sample_prob [B] float32)`.
    Oversamples opponent Riichi, 1+ opponent melds, late wall (`lw <= 20`), and Hero
    tenpai / 1-shanten while retaining quiet mid-kyoku baseline coverage.
    """
    arr = np.asarray(tok_pub_128)
    n = int(arr.shape[0])
    if n == 0:
        return (
            np.zeros((0,), dtype=np.bool_),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
        )

    m_cols = _tok_to_f32_np(
        arr[
            :,
            _TOK_MATCH_ROW,
            (_TOK_MATCH_COL_LIVE_WALL, _TOK_MATCH_COL_MAX_OPP_MELDS, _TOK_MATCH_COL_OPP_RIICHI_ANY),
        ]
    )
    opp_cols = _tok_to_f32_np(
        arr[:, _TOK_OPP_SEAT_SLICE, (_TOK_SEAT_COL_OPEN_MELDS, _TOK_SEAT_COL_RIICHI)]
    )
    tile_wait = _tok_to_f32_np(arr[:, 0:34, _TOK_TILE_COL_OWN_WAIT])
    tile_sh = _tok_to_f32_np(arr[:, 0:34, _TOK_TILE_COL_SHANTEN_INV7])

    lw_est = np.rint(m_cols[:, 0] * np.float32(70.0)).astype(np.int32)
    eligible = (lw_est >= int(min_live_wall)) & (lw_est <= int(max_live_wall))

    is_opp_rii = (m_cols[:, 2] > 0.5) | np.any(opp_cols[:, :, 1] > 0.5, axis=-1)
    has_opp_meld = (m_cols[:, 1] > 0.125) | np.any(opp_cols[:, :, 0] > 0.125, axis=-1)
    is_late_wall = lw_est <= int(late_wall_thr)
    # tile_wait > 0.5 indicates active tenpai; tile_sh >= 6/7 (0.857) indicates <= 1-shanten.
    is_hero_t1 = np.any(tile_wait > 0.5, axis=-1) | (np.max(tile_sh, axis=-1) >= 0.83)

    flags = np.zeros((n,), dtype=np.uint8)
    flags |= is_opp_rii.astype(np.uint8) * np.uint8(TACT_BIT_OPP_RIICHI)
    flags |= has_opp_meld.astype(np.uint8) * np.uint8(TACT_BIT_OPP_MELD)
    flags |= is_late_wall.astype(np.uint8) * np.uint8(TACT_BIT_LATE_WALL)
    flags |= is_hero_t1.astype(np.uint8) * np.uint8(TACT_BIT_HERO_TENPAI_1SH)

    # Hierarchical tactical oversampling probabilities (opp Riichi > meld/late > tenpai/1sh > base)
    prob = np.full((n,), 0.12, dtype=np.float32)
    prob = np.where(is_hero_t1, np.maximum(prob, np.float32(0.45)), prob)
    prob = np.where(has_opp_meld | is_late_wall, np.maximum(prob, np.float32(0.65)), prob)
    prob = np.where(is_opp_rii, np.float32(1.0), prob)
    prob = np.where(eligible, prob, np.float32(0.0))
    return eligible, flags, prob


def resolve_b2_logit_bias(b2_pos_weight: float, explicit_bias: float | None = None) -> float:
    """Resolve `b2_logit_bias = -ln(b2_pos_weight)` unless an explicit override is given."""
    if explicit_bias is not None:
        return float(explicit_bias)
    pw = float(b2_pos_weight)
    if pw <= 0.0:
        raise ValueError(f"b2_pos_weight must be strictly positive, got {pw}")
    return -math.log(pw)


def _apply_b2_logit_bias_probs_np(probs: np.ndarray, logit_bias: float) -> np.ndarray:
    if abs(float(logit_bias)) <= 1.0e-9:
        return np.ascontiguousarray(probs, dtype=np.float32)
    p = np.clip(np.asarray(probs, dtype=np.float32), 1.0e-6, 1.0 - 1.0e-6)
    logits = np.log(p / (1.0 - p)) + np.float32(logit_bias)
    logits = np.clip(logits, -40.0, 40.0)
    return np.ascontiguousarray(1.0 / (1.0 + np.exp(-logits)), dtype=np.float32)


_DEFAULT_LPL_ALPHA_BAG: float = 0.9785
_DEFAULT_LPL_ALPHA_TENPAI: float = 0.4271
_LPL_ORPHANS_13: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_LPL_IS_ORPHAN_34: np.ndarray = np.isin(np.arange(34, dtype=np.int32), _LPL_ORPHANS_13)


def _parse_optional_beta34(val: Any, name: str) -> np.ndarray | None:
    if val is None:
        return None
    if isinstance(val, dict):
        s_val = val.get("simples", val.get("simple"))
        o_val = val.get("orphans", val.get("orphan"))
        if s_val is None or o_val is None:
            raise ValueError(f"{name} group dict must define simples/orphans, got {sorted(val)}")
        arr = np.where(_LPL_IS_ORPHAN_34, float(o_val), float(s_val)).astype(np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape == (2,):
            arr = np.where(_LPL_IS_ORPHAN_34, float(arr[1]), float(arr[0])).astype(np.float64)
        elif arr.shape != (34,):
            raise ValueError(f"Expected shape-(34,) or (2,) array for {name}, got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Non-finite values in {name}")
    return np.ascontiguousarray(arr - float(np.mean(arr)), dtype=np.float64)


def _load_lpl_calib_json(path: str) -> dict[str, Any]:
    """Load L_PL calibration params from flat JSON or `probe_joint_dfa_lpl.py` output."""
    clean = str(path or "").strip()
    if not clean:
        return {
            "alpha_bag": _DEFAULT_LPL_ALPHA_BAG,
            "alpha_tenpai": _DEFAULT_LPL_ALPHA_TENPAI,
            "beta_bag_34": None,
            "beta_tenpai_34": None,
        }
    raw = json.loads(Path(clean).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object in {clean}, got {type(raw).__name__}")
    src: dict[str, Any] = raw
    fit_blk = raw.get("fit")
    arms_blk = raw.get("arms")
    params_blk = raw.get("params")
    if isinstance(fit_blk, dict) and isinstance(fit_blk.get("params"), dict):
        pmap = fit_blk["params"]
        arm = str(fit_blk.get("best_calibrated") or "lpl_linear")
        picked = pmap.get(arm) or pmap.get("lpl_linear") or pmap.get("lpl_affine")
        if isinstance(picked, dict):
            src = picked
    elif isinstance(arms_blk, dict):
        arm = str(raw.get("best_calibrated") or "lpl_linear")
        entry = arms_blk.get(arm) or arms_blk.get("lpl_linear") or arms_blk.get("lpl_affine")
        if isinstance(entry, dict):
            inner = entry.get("fitted_params", entry.get("params", entry))
            if isinstance(inner, dict):
                src = inner
    elif isinstance(params_blk, dict):
        if "alpha_bag" in params_blk and "alpha_tenpai" in params_blk:
            src = params_blk
        else:
            arm = str(raw.get("best_calibrated") or "lpl_linear")
            picked = (
                params_blk.get(arm) or params_blk.get("lpl_linear") or params_blk.get("lpl_affine")
            )
            if isinstance(picked, dict):
                src = picked
    if "alpha_bag" not in src or "alpha_tenpai" not in src:
        raise ValueError(f"Missing alpha_bag/alpha_tenpai in L_PL calib JSON {clean}")
    alpha_bag = float(src["alpha_bag"])
    alpha_tenpai = float(src["alpha_tenpai"])
    if not (math.isfinite(alpha_bag) and math.isfinite(alpha_tenpai)):
        raise ValueError(
            f"Non-finite alpha_bag={alpha_bag!r} or alpha_tenpai={alpha_tenpai!r} in {clean}"
        )
    bm_raw = src.get("beta_mode")
    bm0: Any = None
    bm1: Any = None
    if bm_raw is not None:
        if not isinstance(bm_raw, (list, tuple, np.ndarray)) or len(bm_raw) != 2:
            raise ValueError(f"beta_mode in {clean} must have 2 entries (bag, tenpai)")
        bm0, bm1 = bm_raw[0], bm_raw[1]

    def _pick_beta(mode_name: str, bm_fb: Any) -> np.ndarray | None:
        k34 = f"beta_{mode_name}_34"
        if k34 in src:
            return _parse_optional_beta34(src[k34], k34)
        if bm_fb is not None:
            return _parse_optional_beta34(bm_fb, k34)
        kgrp = f"beta_{mode_name}_group"
        if kgrp in src:
            return _parse_optional_beta34(src[kgrp], k34)
        ks, ko = f"beta_{mode_name}_mean_simple", f"beta_{mode_name}_mean_orphan"
        if ks in src and ko in src:
            return _parse_optional_beta34({"simples": src[ks], "orphans": src[ko]}, k34)
        return None

    return {
        "alpha_bag": alpha_bag,
        "alpha_tenpai": alpha_tenpai,
        "beta_bag_34": _pick_beta("bag", bm0),
        "beta_tenpai_34": _pick_beta("tenpai", bm1),
    }


def resolve_defensive_mis_counts(k_worlds: int) -> tuple[int, int, int]:
    """Split proposal budget `K` into `(k_ordinary, k_marked_ron, k_marked_hv)` (Report #6 §11.1).

    Uses `ceil(2*K/3) = (2*K + 2) // 3` (matching `joint_dfa_proposal.split_defensive_mis_budget`)
    so `K / k_ordinary <= 3/2` holds for all `K >= 1` (Lean Theorem #111 P1-C).
    """
    k_w = int(k_worlds)
    if k_w <= 0:
        return (0, 0, 0)
    k_ord = max(1, (2 * k_w + 2) // 3)
    k_rem = k_w - k_ord
    k_ron = k_rem // 2
    k_hv = k_rem - k_ron
    return (k_ord, k_ron, k_hv)


def resolve_score_offset_mode(proposal_mode: str, joint_dfa_mode: str = "scarcity_imh") -> str:
    """Resolve training `score_offset` mode stamped into InfoNCE checkpoint metadata.

    Returns `"none"` for `("joint_dfa_lpl", "besag_clifford_imh")` because reversible-path
    Besag-Clifford IMH targets the unified A2 mixture directly with zero burn-in and zero
    importance-weight score offset (Report #6 §9.3, Lean Theorems #107/#108).
    """
    pm = str(proposal_mode or "").strip().lower()
    jm = str(joint_dfa_mode or "scarcity_imh").strip().lower()
    if pm == "defensive_mis":
        return "log_w_mis_exact"
    if pm == "joint_dfa_lpl" and jm == "scarcity_seq":
        return "log_w_base_exact"
    return "none"


def extract_hero_shortlist_faces_one_np(
    desc_bk_row: np.ndarray | None,
    legal_count: int,
    *,
    ranked_slots: np.ndarray | None = None,
    chosen_slot: int | None = None,
    max_m: int = _SHORTLIST_MAX_M,
) -> np.ndarray:
    """Extract up to `max_m` distinct Hero legal discard faces (`0..33`, `-1` padded)."""
    m_cap = max(1, int(max_m))
    out = np.full((m_cap,), -1, dtype=np.int32)
    lc = int(legal_count)
    if desc_bk_row is None or lc <= 0:
        return out
    db = np.asarray(desc_bk_row, dtype=np.int32)
    lc_lim = min(lc, int(db.shape[0]))
    ordered_slots: list[int] = []
    seen_slots: set[int] = set()
    if ranked_slots is not None:
        for s_raw in np.asarray(ranked_slots, dtype=np.int32).ravel().tolist():
            if 0 <= s_raw < lc_lim and s_raw not in seen_slots:
                seen_slots.add(s_raw)
                ordered_slots.append(s_raw)
    if chosen_slot is not None:
        cs = int(chosen_slot)
        if 0 <= cs < lc_lim and cs not in seen_slots:
            seen_slots.add(cs)
            ordered_slots.append(cs)
    for s in range(lc_lim):
        if s not in seen_slots:
            ordered_slots.append(s)

    seen_faces: set[int] = set()
    n_out = 0
    for s in ordered_slots:
        kind = int(db[s, _DESC_COL_KIND])
        face = int(db[s, _DESC_COL_PRIMARY_FACE])
        if (
            kind in (_KIND_DISCARD, _KIND_TSUMOGIRI, _KIND_RIICHI_DISCARD)
            and 0 <= face < 34
            and face not in seen_faces
        ):
            seen_faces.add(face)
            out[n_out] = face
            n_out += 1
            if n_out >= m_cap:
                break
    return out


def shortlist_faces_to_req_mask_u64(
    shortlist_tile_faces_i32: np.ndarray | None, g_n: int
) -> np.ndarray:
    """Pack `[G, M]` int32 shortlist discard faces (`0..33`, `-1` pad) into `[G]` uint64 mask."""
    out = np.zeros((int(g_n),), dtype=np.uint64)
    if shortlist_tile_faces_i32 is None or int(g_n) == 0:
        return out
    arr = np.asarray(shortlist_tile_faces_i32, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] != int(g_n) or arr.shape[1] == 0:
        return out
    valid = (arr >= 0) & (arr < 34)
    safe = np.where(valid, arr, 0).astype(np.uint64)
    bits = np.where(valid, np.uint64(1) << safe, np.uint64(0))
    return np.bitwise_or.reduce(bits, axis=-1).astype(np.uint64)


def shortlist_faces_to_ron_mask_u32(
    shortlist_tile_faces_i32: np.ndarray | None, g_n: int
) -> np.ndarray:
    """Pack `[G, M]` shortlist discard faces into `[G, 2]` uint32 `(lo32, hi2)` Ron mask.

    Rows with no legal discard faces (e.g. call/pass reaction roots) fall back to all 34 tiles
    `(0xFFFFFFFF, 0x3)` so grouped legal-Ron signatures remain informative.
    """
    mask64 = shortlist_faces_to_req_mask_u64(shortlist_tile_faces_i32, g_n)
    all34 = np.uint64((1 << 34) - 1)
    eff64 = np.where(mask64 != np.uint64(0), mask64, all34)
    out = np.empty((int(g_n), 2), dtype=np.uint32)
    out[:, 0] = (eff64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    out[:, 1] = ((eff64 >> np.uint64(32)) & np.uint64(3)).astype(np.uint32)
    return out


def _first_present_key(d: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _slice_mis_info_dict(
    mis_info: dict[str, Any] | None, keep_idx: np.ndarray, g_orig: int
) -> dict[str, Any]:
    if mis_info is None:
        return {}
    out: dict[str, Any] = {}
    for k, v in mis_info.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and int(v.shape[0]) == int(g_orig):
            out[k] = np.ascontiguousarray(v[keep_idx])
        else:
            out[k] = v
    return out


def _select_public_target_seat_np(
    g_n: int,
    *,
    b2_wait_probs: np.ndarray | None = None,
    tok_pub_128: np.ndarray | None = None,
) -> np.ndarray:
    """Fallback strictly public target opponent seat selector in `{0, 1, 2}`."""
    if g_n <= 0:
        return np.zeros((0,), dtype=np.int32)
    score = np.zeros((g_n, 3), dtype=np.float64)
    if b2_wait_probs is not None:
        b2 = np.asarray(b2_wait_probs, dtype=np.float64)
        score += np.clip(np.sum(np.clip(b2, 0.0, 1.0), axis=-1), 0.0, 34.0)
    if tok_pub_128 is not None:
        opp_rii = _tok_to_f32_np(
            np.asarray(tok_pub_128)[:, _TOK_OPP_SEAT_SLICE, _TOK_SEAT_COL_RIICHI]
        )
        score += (opp_rii > 0.5).astype(np.float64) * 100.0
    return np.argmax(score, axis=-1).astype(np.int32)


def _eval_defensive_mis_events_from_phys(
    phys_u32: np.ndarray,
    genbutsu_3x34: np.ndarray,
    shortlist_tile_faces_i32: np.ndarray | None,
    target_seat: np.ndarray,
    *,
    eff_g_mask_u64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact `(in_e, in_v)` booleans (`[G, K]`) matching `v8_defensive_mis_sampler.hpp`.

    When `eff_g_mask_u64` (`uint64[G]`) from `sample_defensive_mis_worlds_batch` is supplied,
    uses the sampler's exact post-relaxation effective target-seat genbutsu mask so Python
    fallback evaluations match C++ with zero `g_mask` asymmetry (Lean Theorem #111 P0-B).
    """
    phys = np.asarray(phys_u32, dtype=np.uint32)
    g_n = int(phys.shape[0])
    if g_n == 0 or int(phys.shape[1]) == 0:
        empty = np.zeros((g_n, int(phys.shape[1])), dtype=np.bool_)
        return empty, empty.copy()
    t_seat = np.clip(np.asarray(target_seat, dtype=np.int32).reshape(g_n), 0, 2)
    rows = np.arange(g_n, dtype=np.int32)
    req_mask = shortlist_faces_to_req_mask_u64(shortlist_tile_faces_i32, g_n)
    mask34 = np.uint64((1 << 34) - 1)
    if eff_g_mask_u64 is not None:
        g_mask = np.asarray(eff_g_mask_u64, dtype=np.uint64).reshape(g_n) & mask34
    else:
        gb_s = np.asarray(genbutsu_3x34, dtype=np.uint8)[rows, t_seat]
        shifts34 = np.arange(34, dtype=np.uint64)
        g_mask = np.sum((gb_s > 0).astype(np.uint64) << shifts34[None, :], axis=-1) & mask34
    req_eff = (req_mask & mask34) & ((~g_mask) & mask34)

    p_s = phys[rows, :, t_seat, :]
    w0 = p_s[..., 0].astype(np.uint64)
    w2 = p_s[..., 2].astype(np.uint64)
    can_win_34 = w0 | ((w2 & np.uint64(3)) << np.uint64(32))
    dora_plus_red = (w2 >> np.uint64(24)) & np.uint64(0xFF)

    in_e = (
        (req_eff[:, None] != np.uint64(0))
        & (can_win_34 != np.uint64(0))
        & ((can_win_34 & g_mask[:, None]) == np.uint64(0))
        & ((can_win_34 & req_eff[:, None]) != np.uint64(0))
    )
    in_v = in_e & (dora_plus_red >= np.uint64(3))
    return in_e, in_v


def compute_defensive_mis_symmetric_log_offset(
    sw: dict[str, Any],
    *,
    wv_true: np.ndarray,
    wv_neg: np.ndarray,
    phys_true_u32: np.ndarray | None,
    phys_neg_u32: np.ndarray | None,
    genbutsu_3x34: np.ndarray,
    shortlist_tile_faces_i32: np.ndarray | None,
    b2_wait_probs: np.ndarray | None = None,
    tok_pub_128: np.ndarray | None = None,
    clip_abs: float = _DEFENSIVE_MIS_OFFSET_CLIP,
) -> np.ndarray:
    """Compute exact symmetric `log_w_mis(H) = log(gamma(H) / r_mix(H))` offset `[G, 1 + K_neg]` f32.

    Primary path (Lean Theorem #111 P0-A + P0-B): uses C++-evaluated `w_true_log_w_mis_f64` on
    `k = 0` (`H*`) and `log_w_mis_f64` on `k = 1..K_neg` (`H_k`), per-root median-centered in
    float64 before casting to float32 (preserving exact softmax shift-invariance without clipping
    arbitrary `log_Z` partition constants). InfoNCE logits `g(H) + log(gamma(H)/r_mix(H))` then
    have Bayes optimum `g*(H) = log(p*(H) / P_gamma(H)) + c`, so adding `log_w_mis(H)` at
    deployment targets exact `p*(H)` with zero `log_w_base` double-counting and zero `g_mask`
    asymmetry.

    Fallback path (roots where `w_true_valid_u8 == 0` or legacy mocks without `w_true_log_w_mis`):
    evaluates symmetric `-log(r_mix(H) / r_0(H))` using `eff_g_mask_u64` and `lam_f64`, or emits
    symmetric `0.0` so positive and negative offsets never mix incompatible bases.
    """
    global _DEFENSIVE_MIS_FALLBACK_WARNED
    valid_true = np.asarray(wv_true, dtype=np.uint8).reshape(-1) > 0
    valid_neg = np.asarray(wv_neg, dtype=np.uint8) > 0
    g_n = int(valid_true.shape[0])
    k_neg = int(valid_neg.shape[1]) if valid_neg.ndim == 2 else 0
    offsets = np.zeros((g_n, 1 + k_neg), dtype=np.float32)
    if g_n == 0 or k_neg == 0 or not sw:
        return offsets

    c_lim = float(clip_abs)
    log_w_mis_raw = _first_present_key(sw, ("log_w_mis_f64", "log_w_mis"))
    wt_lwm_raw = _first_present_key(sw, ("w_true_log_w_mis_f64", "w_true_log_w_mis"))
    wt_valid_raw = _first_present_key(sw, ("w_true_valid_u8", "w_true_valid"))

    handled = np.zeros((g_n,), dtype=np.bool_)

    # Path 0 (exact C++ Wave-74A): symmetric log_w_mis on both H* and H_k (zero double-counting).
    if wt_lwm_raw is not None and log_w_mis_raw is not None:
        wt_lwm = np.asarray(wt_lwm_raw, dtype=np.float64).reshape(g_n)
        wt_val = (
            (np.asarray(wt_valid_raw, dtype=np.uint8).reshape(g_n) > 0)
            if wt_valid_raw is not None
            else np.isfinite(wt_lwm)
        )
        neg_lwm = np.asarray(log_w_mis_raw, dtype=np.float64).reshape(g_n, k_neg)
        neg_fin0 = valid_neg & np.isfinite(neg_lwm)
        exact_row = valid_true & wt_val & np.isfinite(wt_lwm)
        for g in range(g_n):
            if not exact_row[g]:
                continue
            vals = (
                np.concatenate(([wt_lwm[g]], neg_lwm[g, neg_fin0[g]]))
                if bool(np.any(neg_fin0[g]))
                else np.array([wt_lwm[g]], dtype=np.float64)
            )
            anchor = float(np.median(vals))
            offsets[g, 0] = np.float32(np.clip(wt_lwm[g] - anchor, -c_lim, c_lim))
            safe_row = np.where(neg_fin0[g], neg_lwm[g], anchor) - anchor
            offsets[g, 1:] = np.where(neg_fin0[g], np.clip(safe_row, -c_lim, c_lim), 0.0).astype(
                np.float32
            )
            handled[g] = True

    rem_mask = (~handled) & valid_true
    wt_ie_raw = _first_present_key(sw, ("w_true_in_e_u8", "w_true_in_e"))
    wt_iv_raw = _first_present_key(sw, ("w_true_in_v_u8", "w_true_in_v"))
    has_wt_events = wt_ie_raw is not None and wt_iv_raw is not None
    if (not bool(np.any(rem_mask))) or (phys_true_u32 is None and not has_wt_events):
        return offsets

    lam_raw = _first_present_key(sw, ("lam_f64", "lam"))
    if lam_raw is None:
        k_eff_raw = _first_present_key(sw, ("k_eff_i32", "k_eff"))
        if k_eff_raw is not None:
            k_eff = np.asarray(k_eff_raw, dtype=np.float64).reshape(g_n, 3)
            lam_raw = k_eff / np.maximum(np.sum(k_eff, axis=-1, keepdims=True), 1.0)
        else:
            branch_id_raw = _first_present_key(sw, ("branch_id_u8", "branch_id"))
            if branch_id_raw is not None:
                bid = np.asarray(branch_id_raw, dtype=np.uint8).reshape(g_n, k_neg)
                k_eff = np.stack(
                    [
                        np.sum(bid == 0, axis=-1),
                        np.sum(bid == 1, axis=-1),
                        np.sum(bid == 2, axis=-1),
                    ],
                    axis=-1,
                ).astype(np.float64)
                lam_raw = k_eff / np.maximum(np.sum(k_eff, axis=-1, keepdims=True), 1.0)
    p_e_raw = _first_present_key(sw, ("p_e_f64", "p_e"))
    p_v_raw = _first_present_key(sw, ("p_v_f64", "p_v"))
    t_seat_raw = _first_present_key(sw, ("target_seat_i32", "target_seat"))
    eff_g_mask_raw = _first_present_key(sw, ("eff_g_mask_u64", "eff_g_mask"))
    ratio_neg_raw = _first_present_key(
        sw, ("ratio_rmix_over_r0_f64", "ratio_f64", "ratio_rmix_over_r0")
    )
    log_w_base_raw = _first_present_key(sw, ("log_w_base_f64", "log_w_base"))
    in_e_neg_raw = _first_present_key(sw, ("in_e", "in_e_u8"))
    in_v_neg_raw = _first_present_key(sw, ("in_v", "in_v_u8"))

    if t_seat_raw is not None:
        target_seat = np.clip(np.asarray(t_seat_raw, dtype=np.int32).reshape(g_n), 0, 2)
    else:
        target_seat = _select_public_target_seat_np(
            g_n, b2_wait_probs=b2_wait_probs, tok_pub_128=tok_pub_128
        )
    eff_g_mask = (
        np.asarray(eff_g_mask_raw, dtype=np.uint64).reshape(g_n)
        if eff_g_mask_raw is not None
        else None
    )

    if has_wt_events:
        in_e_0 = np.asarray(wt_ie_raw, dtype=np.bool_).reshape(g_n)
        in_v_0 = np.asarray(wt_iv_raw, dtype=np.bool_).reshape(g_n)
    else:
        assert phys_true_u32 is not None
        in_e_0_arr, in_v_0_arr = _eval_defensive_mis_events_from_phys(
            phys_true_u32,
            genbutsu_3x34,
            shortlist_tile_faces_i32,
            target_seat,
            eff_g_mask_u64=eff_g_mask,
        )
        in_e_0 = in_e_0_arr[:, 0]
        in_v_0 = in_v_0_arr[:, 0]

    log_ratio_neg: np.ndarray | None = None
    if ratio_neg_raw is not None:
        r_neg = np.asarray(ratio_neg_raw, dtype=np.float64).reshape(g_n, k_neg)
        ok_r = valid_neg & np.isfinite(r_neg) & (r_neg > 0.0)
        log_ratio_neg = np.where(ok_r, np.log(np.where(ok_r, r_neg, 1.0)), np.nan)
    elif log_w_base_raw is not None and log_w_mis_raw is not None:
        lwb = np.asarray(log_w_base_raw, dtype=np.float64).reshape(g_n, k_neg)
        lwm = np.asarray(log_w_mis_raw, dtype=np.float64).reshape(g_n, k_neg)
        ok_d = valid_neg & np.isfinite(lwb) & np.isfinite(lwm)
        safe_lwb = np.where(ok_d, lwb, 0.0)
        safe_lwm = np.where(ok_d, lwm, 0.0)
        log_ratio_neg = np.where(ok_d, safe_lwb - safe_lwm, np.nan)

    # Path 1 (fallback): analytical symmetric -log(ratio) from (lam, p_e, p_v, eff_g_mask).
    if lam_raw is not None and p_e_raw is not None and p_v_raw is not None:
        lam = np.asarray(lam_raw, dtype=np.float64).reshape(g_n, 3)
        p_e = np.asarray(p_e_raw, dtype=np.float64).reshape(g_n)
        p_v = np.asarray(p_v_raw, dtype=np.float64).reshape(g_n)
        lam0, lam1, lam2 = lam[:, 0], lam[:, 1], lam[:, 2]

        ok_e0 = in_e_0 & (lam1 > 0.0) & np.isfinite(p_e) & (p_e > 0.0)
        ok_v0 = in_v_0 & (lam2 > 0.0) & np.isfinite(p_v) & (p_v > 0.0)
        ratio_0 = (
            lam0
            + np.where(ok_e0, lam1 / np.where(ok_e0, p_e, 1.0), 0.0)
            + np.where(ok_v0, lam2 / np.where(ok_v0, p_v, 1.0), 0.0)
        )
        ok_0 = rem_mask & np.isfinite(ratio_0) & (ratio_0 > 0.0)
        log_ratio_0 = np.where(ok_0, np.log(np.where(ok_0, ratio_0, 1.0)), 0.0)

        if log_ratio_neg is None:
            if in_e_neg_raw is not None and in_v_neg_raw is not None:
                in_e_neg = np.asarray(in_e_neg_raw).reshape(g_n, k_neg) > 0
                in_v_neg = np.asarray(in_v_neg_raw).reshape(g_n, k_neg) > 0
            elif phys_neg_u32 is not None:
                in_e_neg, in_v_neg = _eval_defensive_mis_events_from_phys(
                    phys_neg_u32,
                    genbutsu_3x34,
                    shortlist_tile_faces_i32,
                    target_seat,
                    eff_g_mask_u64=eff_g_mask,
                )
            else:
                return offsets
            ok_en = (
                in_e_neg & (lam1[:, None] > 0.0) & np.isfinite(p_e[:, None]) & (p_e[:, None] > 0.0)
            )
            ok_vn = (
                in_v_neg & (lam2[:, None] > 0.0) & np.isfinite(p_v[:, None]) & (p_v[:, None] > 0.0)
            )
            ratio_neg_calc = (
                lam0[:, None]
                + np.where(ok_en, lam1[:, None] / np.where(ok_en, p_e[:, None], 1.0), 0.0)
                + np.where(ok_vn, lam2[:, None] / np.where(ok_vn, p_v[:, None], 1.0), 0.0)
            )
            ok_rn = valid_neg & np.isfinite(ratio_neg_calc) & (ratio_neg_calc > 0.0)
            log_ratio_neg = np.where(ok_rn, np.log(np.where(ok_rn, ratio_neg_calc, 1.0)), np.nan)

        neg_fin = valid_neg & np.isfinite(log_ratio_neg)
        safe_neg = np.where(neg_fin, log_ratio_neg, 0.0)
        offsets[:, 0] = np.where(
            ok_0, np.clip(-log_ratio_0, -c_lim, c_lim).astype(np.float32), offsets[:, 0]
        )
        offsets[:, 1:] = np.where(
            ok_0[:, None] & neg_fin,
            np.clip(-safe_neg, -c_lim, c_lim).astype(np.float32),
            offsets[:, 1:],
        )
        return offsets

    # Path 2 (fallback): recover piecewise-constant 3-class ratio on (~E, E\V, V) from negatives.
    if log_ratio_neg is not None:
        if in_e_neg_raw is not None and in_v_neg_raw is not None:
            in_e_neg = np.asarray(in_e_neg_raw).reshape(g_n, k_neg) > 0
            in_v_neg = np.asarray(in_v_neg_raw).reshape(g_n, k_neg) > 0
        elif phys_neg_u32 is not None:
            in_e_neg, in_v_neg = _eval_defensive_mis_events_from_phys(
                phys_neg_u32,
                genbutsu_3x34,
                shortlist_tile_faces_i32,
                target_seat,
                eff_g_mask_u64=eff_g_mask,
            )
        else:
            in_e_neg = None
            in_v_neg = None

        if in_e_neg is not None and in_v_neg is not None:
            cls_neg = np.where(in_v_neg, 2, np.where(in_e_neg, 1, 0))
            cls_0 = np.where(in_v_0, 2, np.where(in_e_0, 1, 0))
            neg_fin = valid_neg & np.isfinite(log_ratio_neg)
            for g in range(g_n):
                if not rem_mask[g]:
                    continue
                same_cls = neg_fin[g] & (cls_neg[g] == cls_0[g])
                if not bool(np.any(same_cls)):
                    continue
                lr0 = float(np.median(log_ratio_neg[g, same_cls]))
                if not math.isfinite(lr0):
                    continue
                offsets[g, 0] = np.float32(np.clip(-lr0, -c_lim, c_lim))
                safe_row = np.where(neg_fin[g], log_ratio_neg[g], 0.0)
                offsets[g, 1:] = np.where(
                    neg_fin[g], np.clip(-safe_row, -c_lim, c_lim), 0.0
                ).astype(np.float32)
            return offsets

    # Path 3: never apply log_w_mis asymmetrically to negatives only; emit symmetric 0.0.
    if not _DEFENSIVE_MIS_FALLBACK_WARNED:
        _DEFENSIVE_MIS_FALLBACK_WARNED = True
        print(
            "[train_infonce] WARN: sample_defensive_mis_worlds_batch did not return "
            "w_true_log_w_mis_f64 or (lam, p_e, p_v)/ratio; emitting symmetric 0.0 "
            "score_offset on fallback roots to avoid positive/negative asymmetry.",
            file=sys.stderr,
        )
    return offsets


def compute_truth_slot_branch_responsibilities(
    k_eff: np.ndarray,
    p_e: np.ndarray,
    p_v: np.ndarray,
    in_e_true: np.ndarray,
    in_v_true: np.ndarray,
    *,
    slot_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact normalized Neal branch responsibilities `[G, 3]` f64 (Report #7 §3.2).

    Given full `N`-slot branch counts `k_eff = [k0, k1, k2]`, marked event probabilities
    `(p_e, p_v)`, and true-world event indicators `(1_E(H*), 1_V(H*))`, evaluates:
      `resp = [k0, k1 * 1_E(H*) / p_e, k2 * 1_V(H*) / p_v]`
    normalized over the 3 branches. Because `r_1 = r_0 * 1_E / p_e` and `r_2 = r_0 * 1_V / p_v`
    share `r_0`, sampling `b* ~ Categorical(resp / sum(resp))` and `j* ~ Uniform(branch b*)`
    implements `P(J = j | H*) = r_j(H*) / (N q(H*))` identically.
    """
    ke = np.asarray(k_eff, dtype=np.int64)
    if ke.ndim != 2 or ke.shape[1] != 3:
        raise ValueError(f"k_eff must have shape (G, 3), got {ke.shape}")
    g_n = int(ke.shape[0])
    if g_n == 0:
        return np.zeros((0, 3), dtype=np.float64)

    pe = np.asarray(p_e, dtype=np.float64).reshape(g_n)
    pv = np.asarray(p_v, dtype=np.float64).reshape(g_n)
    ie = np.asarray(in_e_true, dtype=np.bool_).reshape(g_n)
    iv = np.asarray(in_v_true, dtype=np.bool_).reshape(g_n)
    sc = ke if slot_counts is None else np.asarray(slot_counts, dtype=np.int64).reshape(g_n, 3)

    resp = np.zeros((g_n, 3), dtype=np.float64)
    ok_b0 = (sc[:, 0] > 0) & (ke[:, 0] > 0)
    ok_b1 = (sc[:, 1] > 0) & (ke[:, 1] > 0) & ie & np.isfinite(pe) & (pe > 0.0)
    ok_b2 = (sc[:, 2] > 0) & (ke[:, 2] > 0) & iv & np.isfinite(pv) & (pv > 0.0)
    resp[:, 0] = np.where(ok_b0, ke[:, 0].astype(np.float64), 0.0)
    resp[:, 1] = np.where(ok_b1, ke[:, 1].astype(np.float64) / np.where(ok_b1, pe, 1.0), 0.0)
    resp[:, 2] = np.where(ok_b2, ke[:, 2].astype(np.float64) / np.where(ok_b2, pv, 1.0), 0.0)

    resp_sum = np.sum(resp, axis=-1)
    bad_row = (~np.isfinite(resp_sum)) | (resp_sum <= 0.0)
    if bool(np.any(bad_row)):
        fb = np.zeros((g_n, 3), dtype=np.float64)
        has_any_slot = np.any(sc > 0, axis=-1)
        first_avail = np.where(
            sc[:, 0] > 0, 0, np.where(has_any_slot, np.argmax(sc > 0, axis=-1), 0)
        )
        fb[np.arange(g_n, dtype=np.int64), first_avail] = 1.0
        resp = np.where(bad_row[:, None], fb, resp)
        resp_sum = np.sum(resp, axis=-1)
    return np.ascontiguousarray(resp / resp_sum[:, None], dtype=np.float64)


def apply_truth_slot_conditional_ensemble(
    w_ens: np.ndarray,
    wv_ens: np.ndarray,
    sw: dict[str, Any],
    *,
    in_e_true: np.ndarray | None = None,
    in_v_true: np.ndarray | None = None,
    phys_true_u32: np.ndarray | None = None,
    genbutsu_3x34: np.ndarray | None = None,
    shortlist_tile_faces_i32: np.ndarray | None = None,
    b2_wait_probs: np.ndarray | None = None,
    tok_pub_128: np.ndarray | None = None,
    valid_true_mask: np.ndarray | None = None,
    rng: np.random.Generator | int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Apply Radford Neal's Truth-Slot Conditional Ensemble to an `N`-slot Defensive MIS batch.

    Given `N = 1 + K_neg` sampled proposal slots `(w_ens, wv_ens, sw)` evaluated against the full
    `N`-slot mixture `q(x) = (1/N) sum_{j=1}^N r_j(x)`, selects one compatible branch `b*` by
    exact Neal responsibility and drops one uniformly random slot `j*` from all `k_eff[b*]` slots
    of branch `b*` (explicitly retaining failed `wv_ens == 0` slots in the selectable pool so the
    remaining `N - 1` slots preserve the exact product law `prod_{k != j*} r_k`).

    Preserves the full `N`-slot mixture (`lam_f64`, `k_eff_i32`, `w_true_log_w_mis_f64`, and
    aligned `log_w_mis_f64` for the `K_neg = N - 1` remaining negatives) and never inserts
    `j_star` or `b_star` into the returned `sw_out` dict.
    """
    w_arr = np.asarray(w_ens, dtype=np.uint8)
    wv_arr = np.asarray(wv_ens, dtype=np.uint8)
    if w_arr.ndim != 4 or w_arr.shape[2:] != (4, 37):
        raise ValueError(f"w_ens must have shape (G, N, 4, 37), got {w_arr.shape}")
    g_n, n_slots = int(w_arr.shape[0]), int(w_arr.shape[1])
    if wv_arr.shape != (g_n, n_slots):
        raise ValueError(f"wv_ens shape {wv_arr.shape} must match (G, N)=({g_n}, {n_slots})")
    if n_slots < 2:
        raise ValueError(f"apply_truth_slot_conditional_ensemble requires N >= 2, got N={n_slots}")

    k_neg = n_slots - 1
    rng_gen = (
        rng
        if isinstance(rng, np.random.Generator)
        else np.random.default_rng(int(rng) & ((1 << 64) - 1))
    )

    if g_n == 0:
        sw_empty: dict[str, Any] = {}
        for k, v in sw.items():
            if (
                k in _DEFENSIVE_MIS_PER_SLOT_KEYS
                and isinstance(v, np.ndarray)
                and v.ndim >= 2
                and int(v.shape[0]) == 0
                and int(v.shape[1]) == n_slots
            ):
                sw_empty[k] = np.empty((0, k_neg, *v.shape[2:]), dtype=v.dtype)
            else:
                sw_empty[k] = v
        sw_empty["lam_f64"] = np.zeros((0, 3), dtype=np.float64)
        sw_empty["k_eff_i32"] = np.zeros((0, 3), dtype=np.int32)
        diag_empty = {
            "b_star": np.zeros((0,), dtype=np.uint8),
            "j_star": np.zeros((0,), dtype=np.int32),
            "resp_probs": np.zeros((0, 3), dtype=np.float64),
            "k_eff": np.zeros((0, 3), dtype=np.int64),
            "valid_true_mask": np.zeros((0,), dtype=np.bool_),
            "branch_replace_counts": np.zeros((3,), dtype=np.int64),
            "branch_replace_fracs": np.zeros((3,), dtype=np.float64),
            "truth_slot_branch_counts": np.zeros((3,), dtype=np.int64),
        }
        return (
            np.zeros((0, k_neg, 4, 37), dtype=np.uint8),
            np.zeros((0, k_neg), dtype=np.uint8),
            sw_empty,
            diag_empty,
        )

    bid_raw = _first_present_key(sw, ("branch_id_u8", "branch_id"))
    k_eff_raw = _first_present_key(sw, ("k_eff_i32", "k_eff"))
    lam_raw = _first_present_key(sw, ("lam_f64", "lam"))

    if bid_raw is not None:
        bid = np.asarray(bid_raw, dtype=np.uint8).reshape(g_n, n_slots)
        slot_counts = np.stack(
            [
                np.sum(bid == 0, axis=-1),
                np.sum(bid == 1, axis=-1),
                np.sum(bid == 2, axis=-1),
            ],
            axis=-1,
        ).astype(np.int64)
        k_eff = (
            np.asarray(k_eff_raw, dtype=np.int64).reshape(g_n, 3)
            if k_eff_raw is not None
            else slot_counts.copy()
        )
    else:
        if k_eff_raw is not None:
            k_eff = np.asarray(k_eff_raw, dtype=np.int64).reshape(g_n, 3)
        elif lam_raw is not None:
            lam_in = np.asarray(lam_raw, dtype=np.float64).reshape(g_n, 3)
            k_eff = np.rint(lam_in * float(n_slots)).astype(np.int64)
            k_eff[:, 0] = np.maximum(0, n_slots - k_eff[:, 1] - k_eff[:, 2])
        else:
            k0_d, k1_d, k2_d = resolve_defensive_mis_counts(n_slots)
            k_eff = np.broadcast_to(
                np.array([k0_d, k1_d, k2_d], dtype=np.int64)[None, :], (g_n, 3)
            ).copy()
        bid = np.zeros((g_n, n_slots), dtype=np.uint8)
        for g in range(g_n):
            k0_g = int(np.clip(k_eff[g, 0], 0, n_slots))
            k1_g = int(np.clip(k_eff[g, 1], 0, n_slots - k0_g))
            bid[g, k0_g : k0_g + k1_g] = 1
            bid[g, k0_g + k1_g :] = 2
        slot_counts = np.stack(
            [
                np.sum(bid == 0, axis=-1),
                np.sum(bid == 1, axis=-1),
                np.sum(bid == 2, axis=-1),
            ],
            axis=-1,
        ).astype(np.int64)

    if lam_raw is not None:
        lam_full = np.ascontiguousarray(np.asarray(lam_raw, dtype=np.float64).reshape(g_n, 3))
    else:
        lam_full = np.ascontiguousarray(
            k_eff.astype(np.float64) / np.maximum(np.sum(k_eff, axis=-1, keepdims=True), 1.0),
            dtype=np.float64,
        )

    p_e_raw = _first_present_key(sw, ("p_e_f64", "p_e"))
    p_v_raw = _first_present_key(sw, ("p_v_f64", "p_v"))
    p_e = (
        np.asarray(p_e_raw, dtype=np.float64).reshape(g_n)
        if p_e_raw is not None
        else np.zeros((g_n,), dtype=np.float64)
    )
    p_v = (
        np.asarray(p_v_raw, dtype=np.float64).reshape(g_n)
        if p_v_raw is not None
        else np.zeros((g_n,), dtype=np.float64)
    )

    if in_e_true is not None and in_v_true is not None:
        in_e_b = np.asarray(in_e_true, dtype=np.bool_).reshape(g_n)
        in_v_b = np.asarray(in_v_true, dtype=np.bool_).reshape(g_n)
    else:
        wt_ie_sw = _first_present_key(sw, ("w_true_in_e_u8", "w_true_in_e"))
        wt_iv_sw = _first_present_key(sw, ("w_true_in_v_u8", "w_true_in_v"))
        if wt_ie_sw is not None and wt_iv_sw is not None:
            in_e_b = np.asarray(wt_ie_sw, dtype=np.bool_).reshape(g_n)
            in_v_b = np.asarray(wt_iv_sw, dtype=np.bool_).reshape(g_n)
        elif phys_true_u32 is not None and genbutsu_3x34 is not None:
            t_seat_raw = _first_present_key(sw, ("target_seat_i32", "target_seat"))
            eff_g_mask_raw = _first_present_key(sw, ("eff_g_mask_u64", "eff_g_mask"))
            target_seat = (
                np.clip(np.asarray(t_seat_raw, dtype=np.int32).reshape(g_n), 0, 2)
                if t_seat_raw is not None
                else _select_public_target_seat_np(
                    g_n, b2_wait_probs=b2_wait_probs, tok_pub_128=tok_pub_128
                )
            )
            eff_g_mask = (
                np.asarray(eff_g_mask_raw, dtype=np.uint64).reshape(g_n)
                if eff_g_mask_raw is not None
                else None
            )
            in_e_arr, in_v_arr = _eval_defensive_mis_events_from_phys(
                phys_true_u32,
                genbutsu_3x34,
                shortlist_tile_faces_i32,
                target_seat,
                eff_g_mask_u64=eff_g_mask,
            )
            in_e_b = in_e_arr[:, 0]
            in_v_b = in_v_arr[:, 0]
        else:
            raise ValueError(
                "apply_truth_slot_conditional_ensemble requires (in_e_true, in_v_true), "
                "(w_true_in_e_u8, w_true_in_v_u8) in sw, or (phys_true_u32, genbutsu_3x34)"
            )

    vmask = (
        np.ones((g_n,), dtype=np.bool_)
        if valid_true_mask is None
        else np.asarray(valid_true_mask, dtype=np.bool_).reshape(g_n)
    )
    resp_probs = np.zeros((g_n, 3), dtype=np.float64)
    b_star = np.full((g_n,), 255, dtype=np.uint8)
    j_star = np.zeros((g_n,), dtype=np.int32)
    valid_idx = np.flatnonzero(vmask)
    if valid_idx.size > 0:
        resp_v = compute_truth_slot_branch_responsibilities(
            k_eff[valid_idx],
            p_e[valid_idx],
            p_v[valid_idx],
            in_e_b[valid_idx],
            in_v_b[valid_idx],
            slot_counts=slot_counts[valid_idx],
        )
        resp_probs[valid_idx] = resp_v

        u_b = rng_gen.random(int(valid_idx.size))
        c0 = resp_v[:, 0]
        c1 = c0 + resp_v[:, 1]
        has_b1 = resp_v[:, 1] > 0.0
        has_b2 = resp_v[:, 2] > 0.0
        b_v = np.where(
            has_b2 & (u_b >= c1),
            2,
            np.where(has_b1 & (u_b >= c0), 1, 0),
        ).astype(np.uint8)
        b_star[valid_idx] = b_v

        for pos, g in enumerate(valid_idx.tolist()):
            cand_slots = np.flatnonzero(bid[g] == b_v[pos])
            if cand_slots.size == 0:
                j_star[g] = 0
            elif cand_slots.size == 1:
                j_star[g] = int(cand_slots[0])
            else:
                j_star[g] = int(cand_slots[int(rng_gen.integers(0, cand_slots.size))])

    slot_grid = np.broadcast_to(np.arange(n_slots, dtype=np.int64)[None, :], (g_n, n_slots))
    keep_slots = slot_grid[slot_grid != j_star[:, None]].reshape(g_n, k_neg)
    rows_idx = np.arange(g_n, dtype=np.int64)[:, None]

    w_neg = np.ascontiguousarray(w_arr[rows_idx, keep_slots], dtype=np.uint8)
    wv_neg = np.ascontiguousarray(wv_arr[rows_idx, keep_slots], dtype=np.uint8)

    sw_out: dict[str, Any] = {}
    for k, v in sw.items():
        if (
            k in _DEFENSIVE_MIS_PER_SLOT_KEYS
            and isinstance(v, np.ndarray)
            and v.ndim >= 2
            and int(v.shape[0]) == g_n
            and int(v.shape[1]) == n_slots
        ):
            sw_out[k] = np.ascontiguousarray(v[rows_idx, keep_slots])
        else:
            sw_out[k] = v
    # Preserve full N-slot mixture weights & counts so downstream Path 1 never recomputes N-1 lam.
    sw_out["lam_f64"] = lam_full
    sw_out["k_eff_i32"] = np.ascontiguousarray(k_eff, dtype=np.int32)

    b_valid = b_star[valid_idx]
    b_counts = np.array(
        [int(np.sum(b_valid == 0)), int(np.sum(b_valid == 1)), int(np.sum(b_valid == 2))],
        dtype=np.int64,
    )
    n_valid = int(valid_idx.size)
    b_fracs = (
        b_counts.astype(np.float64) / float(n_valid)
        if n_valid > 0
        else np.zeros((3,), dtype=np.float64)
    )
    diag = {
        "b_star": b_star,
        "j_star": j_star,
        "resp_probs": resp_probs,
        "k_eff": k_eff,
        "valid_true_mask": vmask,
        "branch_replace_counts": b_counts,
        "branch_replace_fracs": b_fracs,
        "truth_slot_branch_counts": b_counts,
    }
    return w_neg, wv_neg, sw_out, diag


def compute_joint_dfa_seq_symmetric_log_offset(
    sw: dict[str, Any] | None,
    *,
    wv_true: np.ndarray,
    wv_neg: np.ndarray,
    clip_abs: float = _DEFENSIVE_MIS_OFFSET_CLIP,
) -> np.ndarray:
    """Compute exact symmetric per-root centered `log_w_base` offset `[G, 1 + K_neg]` f32.

    For `joint_dfa_lpl` (`scarcity_seq`), sets `offset[:, 0] = w_true_log_w_base_f64 - anchor`
    and `offset[:, 1:] = log_weight_f64 - anchor` whenever `w_true_valid_u8 == 1` and finite,
    so InfoNCE targets `g*(H) = log(p*(H) / P_gamma(H)) + c` with zero `log_w_base`
    double-counting at deployment (Lean Theorem #111 P0-A). Emits symmetric `0.0` on any root
    lacking a valid `w_true_log_w_base_f64` to avoid positive/negative asymmetry.
    """
    global _SEQ_DFA_FALLBACK_WARNED
    valid_true = np.asarray(wv_true, dtype=np.uint8).reshape(-1) > 0
    valid_neg = np.asarray(wv_neg, dtype=np.uint8) > 0
    g_n = int(valid_true.shape[0])
    k_neg = int(valid_neg.shape[1]) if valid_neg.ndim == 2 else 0
    offsets = np.zeros((g_n, 1 + k_neg), dtype=np.float32)
    if g_n == 0 or k_neg == 0 or not sw:
        return offsets

    wt_lwb_raw = _first_present_key(sw, ("w_true_log_w_base_f64", "w_true_log_w_base"))
    wt_valid_raw = _first_present_key(sw, ("w_true_valid_u8", "w_true_valid"))
    neg_lw_raw = _first_present_key(sw, ("log_weight_f64", "log_w_base_f64", "log_weight"))
    if wt_lwb_raw is None or neg_lw_raw is None:
        if not _SEQ_DFA_FALLBACK_WARNED:
            _SEQ_DFA_FALLBACK_WARNED = True
            print(
                "[train_infonce] WARN: sample_joint_dfa_worlds_batch (scarcity_seq) did not "
                "return w_true_log_w_base_f64/log_weight_f64; emitting symmetric 0.0 "
                "score_offset to avoid positive/negative asymmetry.",
                file=sys.stderr,
            )
        return offsets

    wt_lwb = np.asarray(wt_lwb_raw, dtype=np.float64).reshape(g_n)
    wt_val = (
        (np.asarray(wt_valid_raw, dtype=np.uint8).reshape(g_n) > 0)
        if wt_valid_raw is not None
        else np.isfinite(wt_lwb)
    )
    neg_lw = np.asarray(neg_lw_raw, dtype=np.float64).reshape(g_n, k_neg)
    neg_fin = valid_neg & np.isfinite(neg_lw)
    exact_row = valid_true & wt_val & np.isfinite(wt_lwb)
    c_lim = float(clip_abs)

    for g in range(g_n):
        if not exact_row[g]:
            continue
        vals = (
            np.concatenate(([wt_lwb[g]], neg_lw[g, neg_fin[g]]))
            if bool(np.any(neg_fin[g]))
            else np.array([wt_lwb[g]], dtype=np.float64)
        )
        anchor = float(np.median(vals))
        offsets[g, 0] = np.float32(np.clip(wt_lwb[g] - anchor, -c_lim, c_lim))
        safe_row = np.where(neg_fin[g], neg_lw[g], anchor) - anchor
        offsets[g, 1:] = np.where(neg_fin[g], np.clip(safe_row, -c_lim, c_lim), 0.0).astype(
            np.float32
        )
    return offsets


def extract_legal_ron_sig_id(
    world_phys_u32: jax.Array,
    shortlist_mask_u32: jax.Array | None = None,
) -> jax.Array:
    """Return `[G, K]` int32 3-bit opponent legal-Ron identity signature in `{0..7}`.

    Bit `o in {0, 1, 2}` is 1 iff opponent `o` has ANY legal Ron on the root's shortlist/discard
    faces (or across all 34 faces when `shortlist_mask_u32` is None). Matches `world_phys_u32`
    layout (`word1` = `legal_ron_34[0..31]`, `(word2 >> 2) & 3` = `legal_ron_34[32..33]`).
    """
    u = world_phys_u32.astype(jnp.uint32)
    lr_lo = u[..., 1]  # [G, K, 3]
    lr_hi = (u[..., 2] >> jnp.uint32(2)) & jnp.uint32(3)  # [G, K, 3]
    if shortlist_mask_u32 is not None:
        m = shortlist_mask_u32.astype(jnp.uint32)  # [G, 2]
        lr_lo = lr_lo & m[:, None, None, 0]
        lr_hi = lr_hi & m[:, None, None, 1]
    has_lr = (lr_lo != jnp.uint32(0)) | (lr_hi != jnp.uint32(0))  # [G, K, 3] bool
    return (
        has_lr[..., 0].astype(jnp.int32)
        | (has_lr[..., 1].astype(jnp.int32) << jnp.int32(1))
        | (has_lr[..., 2].astype(jnp.int32) << jnp.int32(2))
    )


def _masked_logsumexp(x: jax.Array, mask: jax.Array) -> jax.Array:
    """NaN-free masked logsumexp over the last axis (`mask` must have >= 1 True per row)."""
    mx = jnp.max(jnp.where(mask, x, jnp.float32(-1.0e30)), axis=-1, keepdims=True)
    shifted = jnp.where(mask, x - mx, jnp.float32(0.0))
    ex = jnp.where(mask, jnp.exp(shifted), jnp.float32(0.0))
    sum_ex = jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), jnp.float32(1.0e-30))
    return (mx + jnp.log(sum_ex))[..., 0]


def telescoping_grouped_infonce_loss_and_metrics(
    scores: jax.Array,
    world_phys_u32: jax.Array,
    *,
    shortlist_mask_u32: jax.Array | None = None,
    score_offset: jax.Array | None = None,
    world_valid: jax.Array | None = None,
    dup_neg_mask: jax.Array | None = None,
    event_loss_weight: float = 1.0,
    within_loss_weight: float = 1.0,
    label_smoothing: float = 0.0,
    center_residual: bool = False,
    exclude_dup_neg: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Telescoping Legal-Ron / Within-Class NCE (Report #6 §10.1-§10.2, Lean Theorems #109/#110).

    Decomposes exact masked NCE into:
      `-log pi_0 = (-log P_{z_0}) + (-log(pi_0 / P_{z_0})) = loss_event + loss_within`
    where `z_j in {0..7}` is the 3-bit opponent legal-Ron identity signature and `P_{z_0}` is the
    total softmax probability assigned to candidates sharing the true world's signature.
    Optimizes `event_loss_weight * loss_event + within_loss_weight * loss_within`, preserving
    duplicate-of-positive multiplicity by default (`exclude_dup_neg=False`).
    """
    w_ev = float(event_loss_weight)
    w_wi = float(within_loss_weight)
    if (not math.isfinite(w_ev)) or (not math.isfinite(w_wi)) or w_ev < 0.0 or w_wi < 0.0:
        raise ValueError(
            f"event_loss_weight and within_loss_weight must be finite and >= 0, "
            f"got ({w_ev!r}, {w_wi!r})"
        )
    if (w_ev + w_wi) <= 0.0:
        raise ValueError("event_loss_weight + within_loss_weight must be strictly positive")
    ls_f = float(label_smoothing)
    if ls_f > 0.0 and ((w_ev != 1.0) or (w_wi != 1.0) or (score_offset is not None)):
        raise ValueError(
            "Non-unit telescoping weights or score_offset require label_smoothing == 0.0 "
            f"(got {ls_f!r})"
        )

    sc_res = scores.astype(jnp.float32)
    off: jax.Array | None = None
    if score_offset is not None:
        off = jax.lax.stop_gradient(score_offset.astype(jnp.float32))
        if off.shape != sc_res.shape:
            raise ValueError(
                f"score_offset shape {off.shape} must match scores shape {sc_res.shape}"
            )
    g_n, k_all = sc_res.shape
    if k_all < 2:
        raise ValueError(f"InfoNCE requires at least 2 candidates (1 true + >=1 neg), got {k_all}")
    k_neg = k_all - 1

    valid_cand = (
        jnp.ones((g_n, k_all), dtype=jnp.bool_)
        if world_valid is None
        else world_valid.astype(jnp.bool_)
    )
    dup_b: jax.Array | None = dup_neg_mask.astype(jnp.bool_) if dup_neg_mask is not None else None
    if dup_b is not None and bool(exclude_dup_neg):
        neg_ok = valid_cand[:, 1:] & (~dup_b)
    else:
        neg_ok = valid_cand[:, 1:]

    true_ok = valid_cand[:, 0]
    n_valid_neg = jnp.sum(neg_ok.astype(jnp.int32), axis=-1)
    row_active = true_ok & (n_valid_neg >= jnp.int32(1))
    row_f = row_active.astype(jnp.float32)
    n_act = jnp.maximum(jnp.sum(row_f), jnp.float32(1.0))
    if dup_b is not None:
        dup_frac = jnp.sum(dup_b.astype(jnp.float32) * row_f[:, None]) / jnp.maximum(
            jnp.sum(row_f) * jnp.float32(dup_b.shape[1]), jnp.float32(1.0)
        )
    else:
        dup_frac = jnp.float32(0.0)

    cand_ok = jnp.concatenate([jnp.ones((g_n, 1), dtype=jnp.bool_), neg_ok], axis=1)
    cand_eff = cand_ok & row_active[:, None]
    neg_eff = neg_ok & row_active[:, None]
    n_cand_f = jnp.maximum(jnp.sum(cand_ok.astype(jnp.float32), axis=-1, keepdims=True), 1.0)

    if center_residual:
        r_mean = (
            jnp.sum(jnp.where(cand_eff, sc_res, jnp.float32(0.0)), axis=-1, keepdims=True)
            / n_cand_f
        )
        sc_res = jnp.where(cand_eff, sc_res - r_mean, jnp.float32(0.0))

    sc_raw = sc_res + off if off is not None else sc_res
    sc = jnp.where(cand_eff, sc_raw, jnp.float32(0.0))

    sig_id = jax.lax.stop_gradient(extract_legal_ron_sig_id(world_phys_u32, shortlist_mask_u32))
    same_sig = (sig_id == sig_id[:, 0:1]) & cand_ok  # always True at j=0

    log_z_all = _masked_logsumexp(sc, cand_ok)
    log_z_same = _masked_logsumexp(sc, same_sig)
    log_pi = jnp.where(cand_ok, sc - log_z_all[:, None], jnp.float32(0.0))
    row_loss_event = jnp.maximum(log_z_all - log_z_same, jnp.float32(0.0))
    row_loss_within = jnp.maximum(log_z_same - sc[:, 0], jnp.float32(0.0))
    if ls_f > 0.0:
        eps_ls = jnp.float32(max(0.0, min(0.5, ls_f)))
        is_pos = jax.nn.one_hot(jnp.zeros((g_n,), dtype=jnp.int32), k_all, dtype=jnp.float32)
        tgt = jnp.where(
            cand_ok,
            (jnp.float32(1.0) - eps_ls) * is_pos + eps_ls / n_cand_f,
            jnp.float32(0.0),
        )
        row_nce = -jnp.sum(tgt * log_pi, axis=-1)
        row_grouped = row_nce
    else:
        row_nce = -log_pi[:, 0]
        row_grouped = jnp.float32(w_ev) * row_loss_event + jnp.float32(w_wi) * row_loss_within

    loss_event = jnp.sum(jnp.where(row_active, row_loss_event, jnp.float32(0.0))) / n_act
    loss_within = jnp.sum(jnp.where(row_active, row_loss_within, jnp.float32(0.0))) / n_act
    nce_loss = jnp.sum(jnp.where(row_active, row_nce, jnp.float32(0.0))) / n_act
    total_loss = jnp.sum(jnp.where(row_active, row_grouped, jnp.float32(0.0))) / n_act

    probs = jnp.where(
        cand_ok,
        jnp.exp(jnp.where(cand_ok, log_pi, jnp.float32(-80.0))),
        jnp.float32(0.0),
    )

    sc_true = sc[:, 0:1]
    n_ge = jnp.sum((neg_ok & (sc[:, 1:] >= sc_true)).astype(jnp.int32), axis=-1)
    true_rank = jnp.float32(1.0) + n_ge.astype(jnp.float32)
    top1 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(1.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    top5 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(5.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    top16 = (
        jnp.sum(jnp.where(row_active, (true_rank <= jnp.float32(16.0)).astype(jnp.float32), 0.0))
        / n_act
    )
    mean_rank = jnp.sum(jnp.where(row_active, true_rank, jnp.float32(0.0))) / n_act

    ess = jnp.float32(1.0) / jnp.maximum(jnp.sum(probs * probs, axis=-1), jnp.float32(1.0e-30))
    ess_frac = jnp.sum(jnp.where(row_active, ess / n_cand_f[:, 0], jnp.float32(0.0))) / n_act

    sc_neg_mean = jnp.sum(jnp.where(neg_eff, sc[:, 1:], jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(neg_eff.astype(jnp.float32)), jnp.float32(1.0)
    )
    sc_true_mean = jnp.sum(jnp.where(row_active, sc[:, 0], jnp.float32(0.0))) / n_act
    sc_mean_all = jnp.sum(jnp.where(cand_eff, sc, jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(cand_eff.astype(jnp.float32)), jnp.float32(1.0)
    )
    sc_var = jnp.sum(jnp.where(cand_eff, (sc - sc_mean_all) ** 2, jnp.float32(0.0))) / jnp.maximum(
        jnp.sum(cand_eff.astype(jnp.float32)), jnp.float32(1.0)
    )

    metrics = {
        "nce_loss": nce_loss,
        "loss_event": loss_event,
        "loss_within": loss_within,
        "grouped_loss": total_loss,
        "top1": top1,
        "top5": top5,
        "top16": top16,
        "mean_true_rank": mean_rank,
        "ess_frac": ess_frac,
        "dup_neg_frac": dup_frac,
        "valid_neg_mean": jnp.mean(n_valid_neg.astype(jnp.float32)),
        "active_rows": jnp.sum(row_f),
        "score_true_mean": sc_true_mean,
        "score_neg_mean": sc_neg_mean,
        "score_std": jnp.sqrt(jnp.maximum(sc_var, jnp.float32(0.0))),
        "k_neg": jnp.float32(k_neg),
    }
    return total_loss, metrics


def telescoping_infonce_train_step(
    params: ParamsDict,
    opt_state: InfoNCEOptState,
    cfg: InfoNCERescorerConfig,
    encoded_hero: jax.Array,
    worlds_all: jax.Array,
    world_phys_u32: jax.Array,
    *,
    shortlist_mask_u32: jax.Array | None = None,
    score_offset: jax.Array | None = None,
    world_valid: jax.Array | None = None,
    lr: jax.Array,
    rng: jax.Array | None = None,
    dropout_rate: float | None = None,
    event_loss_weight: float = 1.0,
    within_loss_weight: float = 1.0,
    label_smoothing: float = 0.0,
    center_residual: bool = False,
    exclude_dup_neg: bool = False,
    wd: float = 0.01,
    max_grad_norm: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
) -> tuple[ParamsDict, InfoNCEOptState, dict[str, jax.Array]]:
    """Run one AdamW step optimizing Telescoping Grouped Legal-Ron / Within-Class NCE."""
    dr = float(cfg.dropout if dropout_rate is None else dropout_rate)
    dup_neg = detect_duplicate_negatives(worlds_all)
    phys_for_net = world_phys_u32 if cfg.use_physics_feats else None

    def _loss_fn(p: ParamsDict) -> tuple[jax.Array, dict[str, jax.Array]]:
        sc = score_worlds(
            p,
            cfg,
            encoded_hero,
            worlds_all,
            world_phys_u32=phys_for_net,
            dropout_rate=dr,
            rng=rng,
        )
        return telescoping_grouped_infonce_loss_and_metrics(
            sc,
            world_phys_u32,
            shortlist_mask_u32=shortlist_mask_u32,
            score_offset=score_offset,
            world_valid=world_valid,
            dup_neg_mask=dup_neg,
            event_loss_weight=event_loss_weight,
            within_loss_weight=within_loss_weight,
            label_smoothing=label_smoothing,
            center_residual=center_residual,
            exclude_dup_neg=exclude_dup_neg,
        )

    (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)

    sum_sq = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for g in grads.values():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sum_sq = sum_sq + jnp.sum(gf * gf)
    has_nf = has_nf | (~jnp.isfinite(sum_sq))
    grad_norm = jnp.sqrt(jnp.maximum(sum_sq, jnp.float32(0.0)))

    max_gn = float(max_grad_norm)
    clip = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (grad_norm > max_gn) & (grad_norm > 1.0e-12),
            jnp.float32(max_gn) / jnp.maximum(grad_norm, jnp.float32(1.0e-12)),
            jnp.float32(1.0),
        ),
    )

    step_next = opt_state.step + jnp.int32(1)
    step_out = jnp.where(has_nf, opt_state.step, step_next)
    t_f = jnp.maximum(step_next, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta1) ** t_f))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta2) ** t_f))
    lr_f = jnp.asarray(lr, dtype=jnp.float32)
    b1 = jnp.float32(beta1)
    b2 = jnp.float32(beta2)
    eps_f = jnp.float32(eps)

    new_params: ParamsDict = {}
    new_m: ParamsDict = {}
    new_v: ParamsDict = {}
    for k, w in params.items():
        wf = w.astype(jnp.float32)
        g = jnp.where(has_nf, jnp.float32(0.0), grads[k].astype(jnp.float32)) * clip
        m_n = b1 * opt_state.adam_m[k] + (jnp.float32(1.0) - b1) * g
        v_n = b2 * opt_state.adam_v[k] + (jnp.float32(1.0) - b2) * (g * g)
        wd_k = jnp.float32(wd) if infonce_param_allows_wd(k) else jnp.float32(0.0)
        upd = (m_n * bc1_inv) / (jnp.sqrt(v_n * bc2_inv) + eps_f) + wd_k * wf
        w_n = wf - lr_f * upd
        new_params[k] = jnp.where(has_nf, w, w_n.astype(w.dtype))
        new_m[k] = jnp.where(has_nf, opt_state.adam_m[k], m_n)
        new_v[k] = jnp.where(has_nf, opt_state.adam_v[k], v_n)

    metrics["grad_norm"] = grad_norm
    metrics["nonfinite"] = has_nf.astype(jnp.float32)
    return new_params, InfoNCEOptState(step=step_out, adam_m=new_m, adam_v=new_v), metrics


def _call_with_optional_w_true_u8(
    fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    w_true_u8: np.ndarray | None,
) -> Any:
    """Call C++ or mock proposal sampler with `w_true_u8`, falling back cleanly on legacy mocks."""
    if w_true_u8 is None:
        return fn(*args, **kwargs)
    try:
        return fn(*args, **kwargs, w_true_u8=w_true_u8)
    except TypeError as exc:
        msg = str(exc)
        if (
            "w_true_u8" in msg
            or "incompatible function arguments" in msg
            or "unexpected keyword" in msg
        ):
            return fn(*args, **kwargs)
        raise


def sample_worlds_batch_b1b2_with_info(
    mext: Any,
    sp: Any,
    state_bytes_list: list[bytes],
    *,
    b1_probs: np.ndarray,
    b2_wait_probs: np.ndarray,
    genbutsu_3x34: np.ndarray,
    k_worlds: int,
    seed: int,
    defensive_temp: float,
    defensive_count: int,
    b2_logit_bias: float,
    constructive_tenpai: bool = False,
    b2_is_nwm: bool = False,
    proposal_mode: str = "",
    lpl_calib: dict[str, Any] | None = None,
    joint_dfa_mode: str = "scarcity_imh",
    shortlist_tile_faces: np.ndarray | None = None,
    w_true_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Dispatch proposal sampling and return `(worlds_4x37, world_valid, info_or_none)`."""
    pmode = str(proposal_mode or "").strip().lower()
    if pmode not in ("", "legacy", "constructive", "joint_dfa_lpl", "defensive_mis"):
        raise ValueError(f"Unsupported proposal_mode={pmode!r}")
    b1_c = np.ascontiguousarray(b1_probs, dtype=np.float32)
    b2_c = np.ascontiguousarray(b2_wait_probs, dtype=np.float32)
    gb_c = np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
    w_true_c: np.ndarray | None = None
    if w_true_u8 is not None:
        wt_arr = np.asarray(w_true_u8, dtype=np.uint8)
        if wt_arr.ndim == 4 and int(wt_arr.shape[1]) == 1:
            wt_arr = wt_arr[:, 0, :, :]
        w_true_c = np.ascontiguousarray(wt_arr, dtype=np.uint8)
    eff_bias = 0.0 if bool(b2_is_nwm) else float(b2_logit_bias)
    if pmode == "defensive_mis":
        k_ord, k_ron, k_hv = resolve_defensive_mis_counts(int(k_worlds))
        calib = _load_lpl_calib_json("") if lpl_calib is None else lpl_calib
        alpha_bag = float(calib.get("alpha_bag", _DEFAULT_LPL_ALPHA_BAG))
        alpha_tenpai = float(calib.get("alpha_tenpai", _DEFAULT_LPL_ALPHA_TENPAI))
        beta_bag_34 = _parse_optional_beta34(calib.get("beta_bag_34"), "beta_bag_34")
        beta_tenpai_34 = _parse_optional_beta34(calib.get("beta_tenpai_34"), "beta_tenpai_34")
        sl_i32 = (
            None
            if shortlist_tile_faces is None
            else np.ascontiguousarray(shortlist_tile_faces, dtype=np.int32)
        )
        sw = _call_with_optional_w_true_u8(
            mext.sample_defensive_mis_worlds_batch,
            (sp, state_bytes_list, b1_c, b2_c, sl_i32),
            {
                "k_ordinary": k_ord,
                "k_marked_ron": k_ron,
                "k_marked_hv": k_hv,
                "seed": int(seed) & ((1 << 64) - 1),
                "genbutsu_3x34": gb_c,
                "b2_logit_bias": eff_bias,
                "b2_is_nwm": bool(b2_is_nwm),
                "alpha_bag": alpha_bag,
                "alpha_tenpai": alpha_tenpai,
                "beta_bag_34": beta_bag_34,
                "beta_tenpai_34": beta_tenpai_34,
                "use_a2_mixture": True,
                "scarcity_delta": 0.25,
                "non_riichi_genbutsu": True,
            },
            w_true_c,
        )
        return (
            np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8),
            np.ascontiguousarray(sw["world_valid"], dtype=np.uint8),
            sw,
        )
    if pmode == "joint_dfa_lpl":
        jmode = str(joint_dfa_mode or "scarcity_imh").strip().lower()
        if jmode not in ("scarcity_imh", "scarcity_seq", "besag_clifford_imh"):
            raise ValueError(f"Unsupported joint_dfa_mode={jmode!r}")
        calib = _load_lpl_calib_json("") if lpl_calib is None else lpl_calib
        alpha_bag = float(calib.get("alpha_bag", _DEFAULT_LPL_ALPHA_BAG))
        alpha_tenpai = float(calib.get("alpha_tenpai", _DEFAULT_LPL_ALPHA_TENPAI))
        beta_bag_34 = _parse_optional_beta34(calib.get("beta_bag_34"), "beta_bag_34")
        beta_tenpai_34 = _parse_optional_beta34(calib.get("beta_tenpai_34"), "beta_tenpai_34")
        needs_w_true = jmode in ("scarcity_seq", "besag_clifford_imh")
        sw = _call_with_optional_w_true_u8(
            mext.sample_joint_dfa_worlds_batch,
            (sp, state_bytes_list, b1_c, b2_c),
            {
                "K": int(k_worlds),
                "seed": int(seed) & ((1 << 64) - 1),
                "genbutsu_3x34": gb_c,
                "b2_logit_bias": eff_bias,
                "b2_is_nwm": bool(b2_is_nwm),
                "alpha_bag": alpha_bag,
                "alpha_tenpai": alpha_tenpai,
                "beta_bag_34": beta_bag_34,
                "beta_tenpai_34": beta_tenpai_34,
                "mode": jmode,
                "burn_in": 8,
                "n_chains": 16,
                "delta": 0.25,
                "non_riichi_genbutsu": True,
            },
            w_true_c if needs_w_true else None,
        )
        return (
            np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8),
            np.ascontiguousarray(sw["world_valid"], dtype=np.uint8),
            sw if needs_w_true else None,
        )
    eff_constructive = bool(constructive_tenpai) or (pmode == "constructive")
    extra_kw: dict[str, Any] = {}
    if eff_constructive:
        extra_kw["constructive_tenpai"] = True
    if bool(b2_is_nwm):
        extra_kw["b2_is_nwm"] = True
    try:
        sw = mext.sample_conserved_worlds_b1_b2_batch(
            sp,
            state_bytes_list,
            b1_probs=b1_c,
            b2_wait_probs=b2_c,
            K=int(k_worlds),
            seed=int(seed) & ((1 << 64) - 1),
            defensive_temp=float(defensive_temp),
            defensive_count=int(defensive_count),
            genbutsu_3x34=gb_c,
            enable_non_riichi_shanten_match=True,
            b2_logit_bias=eff_bias,
            **extra_kw,
        )
    except TypeError:
        if eff_constructive or bool(b2_is_nwm):
            raise
        b2_adj = _apply_b2_logit_bias_probs_np(b2_c, eff_bias)
        sw = mext.sample_conserved_worlds_b1_b2_batch(
            sp,
            state_bytes_list,
            b1_probs=b1_c,
            b2_wait_probs=b2_adj,
            K=int(k_worlds),
            seed=int(seed) & ((1 << 64) - 1),
            defensive_temp=float(defensive_temp),
            defensive_count=int(defensive_count),
            genbutsu_3x34=gb_c,
        )
    return (
        np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8),
        np.ascontiguousarray(sw["world_valid"], dtype=np.uint8),
        None,
    )


def sample_worlds_batch_b1b2(
    mext: Any,
    sp: Any,
    state_bytes_list: list[bytes],
    *,
    b1_probs: np.ndarray,
    b2_wait_probs: np.ndarray,
    genbutsu_3x34: np.ndarray,
    k_worlds: int,
    seed: int,
    defensive_temp: float,
    defensive_count: int,
    b2_logit_bias: float,
    constructive_tenpai: bool = False,
    b2_is_nwm: bool = False,
    proposal_mode: str = "",
    lpl_calib: dict[str, Any] | None = None,
    joint_dfa_mode: str = "scarcity_imh",
    shortlist_tile_faces: np.ndarray | None = None,
    w_true_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch proposal sampling (`defensive_mis`, `joint_dfa_lpl`, or conserved B1/B2)."""
    w, wv, _ = sample_worlds_batch_b1b2_with_info(
        mext,
        sp,
        state_bytes_list,
        b1_probs=b1_probs,
        b2_wait_probs=b2_wait_probs,
        genbutsu_3x34=genbutsu_3x34,
        k_worlds=k_worlds,
        seed=seed,
        defensive_temp=defensive_temp,
        defensive_count=defensive_count,
        b2_logit_bias=b2_logit_bias,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
        shortlist_tile_faces=shortlist_tile_faces,
        w_true_u8=w_true_u8,
    )
    return w, wv


def resolve_cohort_opp_rotation(cohort: int, episode_idx: int = 0) -> int:
    """Return persistent opponent-triple rotation index for `(cohort, episode_idx)`.

    Strictly independent of intra-episode tick counters so opponents never swap mid-kyoku
    or mid-hanchan; advances only across cohorts or explicit pool cohort resets.
    """
    return int(cohort) + int(episode_idx)


def resolve_opp_triple(n_opps: int, opp_rotation: int) -> tuple[int, int, int]:
    """Map a persistent cohort/episode rotation index to 3 opponent indices `(i0, i1, i2)`."""
    n_o = int(n_opps)
    if n_o <= 0:
        raise ValueError(f"n_opps must be positive, got {n_o}")
    rot = int(opp_rotation)
    return ((rot + 0) % n_o, (rot + 1) % n_o, (rot + 2) % n_o)


def resolve_lane_opp_buckets(
    actor_seat: np.ndarray,
    hero_seat_mixed: np.ndarray,
    is_mixed_lane: np.ndarray,
    lane_mixed_idx: np.ndarray,
    *,
    n_opps: int,
    opp_rotation: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-lane `(rel, model_bucket, is_hero_collect)` for persistent mixed+mirror tables.

    - `rel = (actor_seat - hero_seat_mixed) & 3` (0 = persistent Hero seat on BOTH mirror and
      mixed lanes; 1..3 = Shimocha / Toimen / Kamicha relative to Hero).
    - Each mixed lane `i` receives its own persistent opponent-triple offset
      `lane_opp_rot[i] = (opp_rotation + lane_mixed_idx[i]) % n_opps` (constant for the entire
      hanchan / cohort episode; never rotated mid-kyoku or mid-hanchan).
    - `model_bucket[i]` is `0` on all 4 seats of mirror lanes and on `rel == 0` of mixed lanes
      (Hero policy inference), and `1 + ((lane_opp_rot[i] + (rel[i] - 1)) % n_opps)` in
      `{1, ..., n_opps}` for opponent turns (`is_mixed_lane & (rel > 0)`).
    - `is_hero_collect[i]` is `rel == 0` on BOTH mirror and mixed lanes so Hero roots are
      collected at 1:1 per-lane rate (preventing 4x mirror oversampling).
    """
    seat_i32 = np.asarray(actor_seat, dtype=np.int32)
    hero_i32 = np.asarray(hero_seat_mixed, dtype=np.int32)
    mixed_b = np.asarray(is_mixed_lane, dtype=np.bool_)
    rel = (seat_i32 - hero_i32) & 3
    is_hero_collect = rel == 0
    n_o = int(n_opps)
    if n_o <= 0:
        return rel, np.zeros_like(rel, dtype=np.int32), is_hero_collect
    lane_rot = (int(opp_rotation) + np.asarray(lane_mixed_idx, dtype=np.int32)) % n_o
    opp_idx = (lane_rot + np.maximum(rel - 1, 0)) % n_o
    model_bucket = np.where(mixed_b & (rel > 0), opp_idx + 1, 0).astype(np.int32)
    return rel, model_bucket, is_hero_collect


def _align64_cap(raw: float, bc: int) -> int:
    if bc < 64:
        return bc
    return min(bc, max(64, ((math.ceil(raw) + 63) // 64) * 64))


def resolve_defensive_count(k_worlds: int, frac: float) -> int:
    k_w = int(k_worlds)
    f = float(frac)
    if k_w < 2 or f <= 0.0:
        return 0
    return max(1, min(k_w - 1, round(k_w * f)))


def cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return float(peak_lr) * (float(max(1, step)) / float(warmup_steps))
    denom = max(1, int(total_steps) - int(warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _unpack_encoded_b39(enc: jax.Array, orig_b: int) -> jax.Array:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into exact `[orig_b, 39, W]`."""
    if enc.shape[1] != SEQ_LEN:
        n_use = (orig_b + 2) // 3
        e = enc[:n_use]
        out = jnp.stack([e[:, 0:39, :], e[:, 39:78, :], e[:, 78:117, :]], axis=1).reshape(
            n_use * 3, SEQ_LEN, enc.shape[-1]
        )
        return out if n_use * 3 == orig_b else out[:orig_b]
    return enc


def resolve_arch_from_ckpt(ckpt_path: str | Path, requested: str = "auto") -> str:
    """Detect or validate V72ModelConfig preset from checkpoint tensor keys, shapes, and metadata."""
    with st_safe_open(str(ckpt_path), framework="numpy") as f:
        ckpt_keys = list(f.keys())
        ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
        ckpt_meta = dict(f.metadata() or {})
    cfg = infer_model_cfg_from_ckpt(
        ckpt_keys,
        ckpt_shapes,
        preset=str(requested or "auto").strip().lower() or "auto",
        is_priv_qcritic=("scorer.w_q_rank4" in ckpt_keys),
        metadata=ckpt_meta,
    )
    return cfg.preset


def resolve_model_cfg_from_ckpt(
    ckpt_path: str | Path,
    requested: str = "auto",
    *,
    is_priv_qcritic: bool = False,
    wire_version: int | None = None,
) -> V72ModelConfig:
    """Infer full V72ModelConfig (preset + 7.4/no-event-gru flags) from safetensors header+metadata."""
    resolved_arch = resolve_arch_from_ckpt(ckpt_path, requested)
    with st_safe_open(str(ckpt_path), framework="numpy") as f:
        ckpt_keys = list(f.keys())
        ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
        ckpt_meta = dict(f.metadata() or {})
    return infer_model_cfg_from_ckpt(
        ckpt_keys,
        ckpt_shapes,
        preset=resolved_arch,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=wire_version,
        metadata=ckpt_meta,
    )


def _import_mahcu_tpu_ext() -> Any:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Compiled `_mahcu_tpu_ext` is required for live rollouts (`pixi run test-tpu-host`)."
        ) from exc
    return mext


def _make_rollout_packer(cfg: V72ModelConfig, kernel_ops: dict[str, Any]) -> Any | None:
    mega = kernel_ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    if not can_pack:
        return None
    return jax.jit(lambda p: mega.pack_weights(p, cfg))


def _pack_model_for_rollout(
    params: ParamsDict,
    pack_fn: Any | None,
    sharding: jax.sharding.SingleDeviceSharding,
) -> ParamsDict:
    p_dev: ParamsDict = jax.device_put(params, sharding)
    if pack_fn is None:
        return p_dev
    packed = jax.device_put(pack_fn(p_dev), sharding)
    return {**p_dev, "_stacked_rollout_w": packed}


def _call_flat_part4_slices(
    mext: Any,
    b_h: int,
    b_o0: int,
    b_o1: int,
    b_o2: int,
    wire_version: int = WIRE_VERSION_V72,
) -> dict[str, Any]:
    wv = int(wire_version)
    if wv >= WIRE_VERSION_V73:
        return mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2, wire_version=wv)
    return mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2)


def _make_tpu_pool(
    mext: Any,
    tables_dir: str,
    *,
    batch_per_cohort: int,
    num_cohorts: int,
    num_threads: int,
    seed: int,
    privq_factorization_a: bool = True,
    wire_version: int = WIRE_VERSION_V72,
) -> Any:
    kwargs: dict[str, Any] = {
        "batch_per_cohort": int(batch_per_cohort),
        "num_cohorts": int(num_cohorts),
        "num_threads": int(num_threads),
        "seed": int(seed),
        "privq_factorization_a": bool(privq_factorization_a),
    }
    wv = int(wire_version)
    if wv >= WIRE_VERSION_V73:
        kwargs["wire_version"] = wv
    return mext.MahCuTpuPool(str(tables_dir), **kwargs)


def _make_belief_pool(
    mext: Any,
    tables_dir: str,
    *,
    batch_size: int,
    num_threads: int,
    wire_version: int = WIRE_VERSION_V72,
) -> Any:
    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "num_threads": int(num_threads),
    }
    wv = int(wire_version)
    if wv >= WIRE_VERSION_V73:
        kwargs["wire_version"] = wv
    return mext.BeliefSearchPool(str(tables_dir), **kwargs)


def _flat_slice_start(slices: dict[str, Any], key: str) -> int:
    v = slices[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _unpack_flat_part4(
    flat_u32: jax.Array,
    bs: tuple[int, int, int, int],
    slices: dict[str, Any],
    wire_version: int = WIRE_VERSION_V72,
) -> tuple[
    tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        jax.Array | None,
    ],
    ...,
]:
    wv = int(wire_version)
    has_ext = wire_has_tok_ext(wv)
    has_cf = wire_has_cand_feat(wv)
    max_ev = default_max_events_for_wire(wv)
    prefixes = ("h", "o0", "o1", "o2")
    s_meta = _flat_slice_start(slices, "meta")
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + 2 * sum(bs)], jnp.int32)
    out: list[
        tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array | None,
            jax.Array | None,
        ]
    ] = []
    moff = 0
    for b_k, pfx in zip(bs, prefixes):
        if b_k == 0:
            tok_k = jnp.zeros((0, SEQ_LEN, 128), dtype=jnp.uint16)
            ev_k = jnp.zeros((0, max_ev), dtype=jnp.uint32)
            desc_k = jnp.zeros((0, 32, 16), dtype=jnp.int8)
            tok_ext_k = (
                jnp.zeros((0, SEQ_LEN, TOK_EXT_COLS_V73), dtype=jnp.uint16) if has_ext else None
            )
            cand_feat_k = (
                jnp.zeros((0, 32, CAND_FEAT_COLS_V73), dtype=jnp.uint16) if has_cf else None
            )
            el_k = jnp.zeros((0,), dtype=jnp.int32)
            lc_k = jnp.zeros((0,), dtype=jnp.int32)
            out.append((tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k))
            continue
        s_t = _flat_slice_start(slices, f"{pfx}_tok")
        tok_k = lax.bitcast_convert_type(
            flat_u32[s_t : s_t + (b_k * SEQ_LEN * 128) // 2], jnp.uint16
        ).reshape(b_k, SEQ_LEN, 128)
        s_e = _flat_slice_start(slices, f"{pfx}_ev")
        ev_k = flat_u32[s_e : s_e + b_k * max_ev].reshape(b_k, max_ev)
        s_d = _flat_slice_start(slices, f"{pfx}_desc")
        desc_k = lax.bitcast_convert_type(
            flat_u32[s_d : s_d + (b_k * 32 * 16) // 4], jnp.int8
        ).reshape(b_k, 32, 16)
        tok_ext_k: jax.Array | None = None
        cand_feat_k: jax.Array | None = None
        if has_ext:
            s_te = _flat_slice_start(slices, f"{pfx}_tok_ext")
            tok_ext_k = lax.bitcast_convert_type(
                flat_u32[s_te : s_te + (b_k * SEQ_LEN * TOK_EXT_COLS_V73) // 2], jnp.uint16
            ).reshape(b_k, SEQ_LEN, TOK_EXT_COLS_V73)
        if has_cf:
            s_cf = _flat_slice_start(slices, f"{pfx}_cand_feat")
            cand_feat_k = lax.bitcast_convert_type(
                flat_u32[s_cf : s_cf + (b_k * 32 * CAND_FEAT_COLS_V73) // 2], jnp.uint16
            ).reshape(b_k, 32, CAND_FEAT_COLS_V73)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out.append((tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k))
    return tuple(out)


def _select_top_discard_slots(
    logits: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    k_top: int = 8,
) -> jax.Array:
    """Return `[B, k_top]` int32 top actor discard action slots (`-1` where absent)."""
    lc_safe = jnp.maximum(legal_counts.astype(jnp.int32), jnp.int32(1))
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
    kind = desc_bk[:, :, _DESC_COL_KIND].astype(jnp.int32)
    face = desc_bk[:, :, _DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    is_disc = (
        valid
        & (
            (kind == jnp.int32(_KIND_DISCARD))
            | (kind == jnp.int32(_KIND_TSUMOGIRI))
            | (kind == jnp.int32(_KIND_RIICHI_DISCARD))
        )
        & (face >= jnp.int32(0))
        & (face < jnp.int32(34))
    )
    disc_lg = jnp.where(is_disc, logits.astype(jnp.float32), jnp.float32(-1.0e30))
    top_vals, top_idx = lax.top_k(disc_lg, k_top)
    return jnp.where(top_vals > jnp.float32(-1.0e20), top_idx.astype(jnp.int32), jnp.int32(-1))


def _select_actions(
    logits: jax.Array,
    legal_counts: jax.Array,
    rng_key: jax.Array,
    *,
    temp_explore: float,
    temp_explore_frac: float,
    explore: bool,
) -> tuple[jax.Array, jax.Array]:
    lc_safe = jnp.maximum(legal_counts.astype(jnp.int32), jnp.int32(1))
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
    lg = logits.astype(jnp.float32)
    ch_greedy = jnp.argmax(jnp.where(valid, lg, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)
    if (not explore) or temp_explore_frac <= 0.0 or temp_explore <= 0.0:
        return ch_greedy, rng_key
    next_key, k_act, k_ber = jax.random.split(rng_key, 3)
    ch_exp, _, _, _ = sample_gumbel_actions_dense_bk(
        k_act, lg, None, lc_safe, temperature=float(temp_explore)
    )
    do_exp = (legal_counts.astype(jnp.int32) >= jnp.int32(2)) & jax.random.bernoulli(
        k_ber, p=float(temp_explore_frac), shape=lc_safe.shape
    )
    return jnp.where(do_exp, ch_exp, ch_greedy), next_key


def _forward_opp_bucket_greedy(
    o_inf: Any,
    o_cfg: V72ModelConfig,
    o_ops: dict[str, Any],
    bk: tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        jax.Array | None,
    ],
) -> jax.Array:
    tok_o, ev_o, el_o, desc_o, lc_o, tok_ext_o, cand_feat_o = bk
    lc_o_safe = jnp.maximum(lc_o, jnp.int32(1))
    out_o = forward_model(
        eval_infer_params_to_dict(o_inf),
        o_cfg,
        lax.bitcast_convert_type(tok_o, jnp.bfloat16),
        tokens_ext_bf16=(
            lax.bitcast_convert_type(tok_ext_o, jnp.bfloat16)
            if (tok_ext_o is not None and o_cfg.has_tok_ext)
            else None
        ),
        events_u32=ev_o,
        event_lens=el_o,
        desc_bk=desc_o,
        cand_feat_bf16=(
            lax.bitcast_convert_type(cand_feat_o, jnp.bfloat16)
            if (cand_feat_o is not None and o_cfg.has_cand_feat)
            else None
        ),
        legal_counts=lc_o_safe,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=o_ops,
    )
    assert out_o.action_logits is not None
    valid_o = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_o_safe[:, None]
    return jnp.argmax(
        jnp.where(valid_o, out_o.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)),
        axis=-1,
    ).astype(jnp.int32)


class _BeliefRolloutRunner:
    """Frozen Hero (+ belief b1/b2 heads) + persistent-episode diverse N-opponent runner."""

    def __init__(
        self,
        *,
        mext: Any,
        actor_cfg: V72ModelConfig,
        hero_params_dev: ParamsDict,
        opp_cfgs: list[V72ModelConfig],
        opp_inf_list: list[Any],
        rollout_ops: dict[str, Any],
        opp_ops_by_dir: dict[bool, dict[str, Any]] | None = None,
        batch_per_cohort: int,
        mixed_table_frac: float,
        temp_explore: float,
        temp_explore_frac: float,
        sharding: jax.sharding.SingleDeviceSharding,
        is_cpu: bool,
        b2_is_nwm: bool = False,
        collect_shortlist: bool = False,
    ) -> None:
        self.mext = mext
        self.actor_cfg = actor_cfg
        self.wire_version = int(actor_cfg.wire_version)
        self.hero_params = hero_params_dev
        self.opp_cfgs = opp_cfgs
        self.opp_inf_list = opp_inf_list
        self.has_opps = bool(opp_inf_list)
        self.bc = int(batch_per_cohort)
        self.sharding = sharding
        self.is_cpu = bool(is_cpu)
        self.b2_is_nwm = bool(b2_is_nwm)
        self.collect_shortlist = bool(collect_shortlist)
        self.last_hero_top_slots: np.ndarray | None = None
        self.rollout_ops = rollout_ops
        self.opp_ops_by_dir: dict[bool, dict[str, Any]] = (
            dict(opp_ops_by_dir)
            if opp_ops_by_dir is not None
            else {bool(actor_cfg.directed_graph_bias): rollout_ops}
        )
        self.temp_explore = float(temp_explore)
        self.temp_explore_frac = float(temp_explore_frac)
        self.hero_seat_mixed = np.arange(self.bc, dtype=np.int32) & 3
        n_mirror = round(self.bc * max(0.0, min(1.0, 1.0 - float(mixed_table_frac))))
        self.n_mirror = int(n_mirror)
        self.n_mixed = int(self.bc - self.n_mirror)
        self.is_mixed_lane = np.arange(self.bc, dtype=np.int32) >= self.n_mirror
        self.lane_mixed_idx = np.maximum(
            np.arange(self.bc, dtype=np.int32) - np.int32(self.n_mirror),
            np.int32(0),
        )
        self._cohort_episode_idx: dict[tuple[int, int], int] = {}
        self._last_opp_rotation: dict[tuple[int, int], int] = {}
        self._mixed_jit_cache: dict[
            tuple[tuple[V72ModelConfig, ...], tuple[int, int, int, int]], Any
        ] = {}
        self._opp_chunk_jit_cache: dict[
            tuple[tuple[V72ModelConfig, ...], tuple[int, int, int, int]], Any
        ] = {}
        self._opp_full_jit_cache: dict[V72ModelConfig, Any] = {}
        self._fp4_slices_cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}

        if self.has_opps and self.n_mixed > 0:
            n_o = len(self.opp_inf_list)
            exp_h = float(self.n_mirror) + 0.25 * float(self.n_mixed)
            sd_h = math.sqrt(max(float(self.n_mixed) * 0.1875, 1.0))
            self.b_h = _align64_cap(exp_h + max(32.0, 5.0 * sd_h), self.bc)
            exp_o = (0.75 * float(self.n_mixed)) / float(n_o)
            sd_o = math.sqrt(max(exp_o, 1.0))
            self.b_o = _align64_cap(exp_o + max(32.0, 5.0 * sd_o), self.bc)
            k0 = min(3, n_o)
            self.bs4 = (
                self.b_h,
                self.b_o if k0 >= 1 else 0,
                self.b_o if k0 >= 2 else 0,
                self.b_o if k0 >= 3 else 0,
            )
            self.fp4_slices = self._get_fp4_slices(self.bs4)
        else:
            self.b_h = self.bc
            self.b_o = 0
            self.bs4 = (self.bc, 0, 0, 0)
            self.fp4_slices = {}

        @functools.partial(jax.jit, static_argnames=("explore",))
        def _selfplay_jit(
            h_params: ParamsDict,
            tok_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            desc_bk: jax.Array,
            lc_i32: jax.Array,
            rng_key: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
            *,
            explore: bool,
        ) -> Any:
            lc_safe = jnp.maximum(lc_i32, jnp.int32(1))
            tok_bf16 = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
            out = forward_model(
                h_params,
                actor_cfg,
                tok_bf16,
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                ),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=desc_bk,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if cand_feat_u16 is not None
                    else None
                ),
                legal_counts=lc_safe,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=False,
                kernel_ops=rollout_ops,
            )
            assert out.action_logits is not None
            assert out.b1_logits is not None
            assert out.b2_wait_logits is not None
            ch, next_key = _select_actions(
                out.action_logits,
                lc_i32,
                rng_key,
                temp_explore=self.temp_explore,
                temp_explore_frac=self.temp_explore_frac,
                explore=explore,
            )
            b1_p = b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf16)
            b2_p = decode_b2_wait_probs_jax(out.b2_wait_logits, is_nwm=self.b2_is_nwm)
            if self.collect_shortlist:
                top_sl = _select_top_discard_slots(out.action_logits, desc_bk, lc_i32)
                return ch, b1_p, b2_p, next_key, top_sl
            return ch, b1_p, b2_p, next_key

        self._selfplay_jit: Any = _selfplay_jit

    def _get_fp4_slices(self, bs4: tuple[int, int, int, int]) -> dict[str, Any]:
        cached = self._fp4_slices_cache.get(bs4)
        if cached is not None:
            return cached
        sl = _call_flat_part4_slices(self.mext, bs4[0], bs4[1], bs4[2], bs4[3], self.wire_version)
        self._fp4_slices_cache[bs4] = sl
        return sl

    def _get_mixed_jit(
        self, o_cfgs: tuple[V72ModelConfig, ...], bs4: tuple[int, int, int, int]
    ) -> Any:
        key = (o_cfgs, bs4)
        fn = self._mixed_jit_cache.get(key)
        if fn is not None:
            return fn
        actor_cfg = self.actor_cfg
        wire_version = self.wire_version
        rollout_ops = self.rollout_ops
        b2_is_nwm = self.b2_is_nwm
        o_ops_tuple = tuple(
            self.opp_ops_by_dir.get(bool(oc.directed_graph_bias), rollout_ops) for oc in o_cfgs
        )
        fp4_slices = self._get_fp4_slices(bs4)
        k_opps = len(o_cfgs)
        t_exp = self.temp_explore
        t_frac = self.temp_explore_frac
        collect_sl = self.collect_shortlist

        @functools.partial(jax.jit, static_argnames=("explore",))
        def _mixed_flat4_jit(
            h_params: ParamsDict,
            opp_infs: tuple[Any, ...],
            flat_u32: jax.Array,
            rng_key: jax.Array,
            *,
            explore: bool,
        ) -> Any:
            b0, b1, b2, b3 = _unpack_flat_part4(
                flat_u32, bs4, fp4_slices, wire_version=wire_version
            )
            tok_h, ev_h, el_h, desc_h, lc_h, tok_ext_h, cand_feat_h = b0
            lc_h_safe = jnp.maximum(lc_h, jnp.int32(1))
            tok_h_bf16 = lax.bitcast_convert_type(tok_h, jnp.bfloat16)
            out_h = forward_model(
                h_params,
                actor_cfg,
                tok_h_bf16,
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_h, jnp.bfloat16)
                    if tok_ext_h is not None
                    else None
                ),
                events_u32=ev_h,
                event_lens=el_h,
                desc_bk=desc_h,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_h, jnp.bfloat16)
                    if cand_feat_h is not None
                    else None
                ),
                legal_counts=lc_h_safe,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=False,
                kernel_ops=rollout_ops,
            )
            assert out_h.action_logits is not None
            assert out_h.b1_logits is not None
            assert out_h.b2_wait_logits is not None
            ch_h, next_key = _select_actions(
                out_h.action_logits,
                lc_h,
                rng_key,
                temp_explore=t_exp,
                temp_explore_frac=t_frac,
                explore=explore,
            )
            b1_p = b1_sinkhorn_probs_from_logits(out_h.b1_logits, tok_h_bf16)
            b2_p = decode_b2_wait_probs_jax(out_h.b2_wait_logits, is_nwm=b2_is_nwm)
            opp_bks = (b1, b2, b3)[:k_opps]
            opp_chs = tuple(
                _forward_opp_bucket_greedy(o_inf, o_cfg, o_ops, bk)
                for o_inf, o_cfg, o_ops, bk in zip(opp_infs, o_cfgs, o_ops_tuple, opp_bks)
            )
            if collect_sl:
                top_sl = _select_top_discard_slots(out_h.action_logits, desc_h, lc_h)
                return ch_h, b1_p, b2_p, opp_chs, next_key, top_sl
            return ch_h, b1_p, b2_p, opp_chs, next_key

        self._mixed_jit_cache[key] = _mixed_flat4_jit
        return _mixed_flat4_jit

    def _get_opp_chunk_jit(
        self, o_cfgs: tuple[V72ModelConfig, ...], bs4: tuple[int, int, int, int]
    ) -> Any:
        key = (o_cfgs, bs4)
        fn = self._opp_chunk_jit_cache.get(key)
        if fn is not None:
            return fn
        wire_version = self.wire_version
        rollout_ops = self.rollout_ops
        o_ops_tuple = tuple(
            self.opp_ops_by_dir.get(bool(oc.directed_graph_bias), rollout_ops) for oc in o_cfgs
        )
        fp4_slices = self._get_fp4_slices(bs4)
        k_opps = len(o_cfgs)

        @jax.jit
        def _opp_chunk_flat_jit(
            opp_infs: tuple[Any, ...],
            flat_u32: jax.Array,
        ) -> tuple[jax.Array, ...]:
            _, b1, b2, b3 = _unpack_flat_part4(flat_u32, bs4, fp4_slices, wire_version=wire_version)
            opp_bks = (b1, b2, b3)[:k_opps]
            return tuple(
                _forward_opp_bucket_greedy(o_inf, o_cfg, o_ops, bk)
                for o_inf, o_cfg, o_ops, bk in zip(opp_infs, o_cfgs, o_ops_tuple, opp_bks)
            )

        self._opp_chunk_jit_cache[key] = _opp_chunk_flat_jit
        return _opp_chunk_flat_jit

    def _get_opp_full_jit(self, o_cfg: V72ModelConfig) -> Any:
        key = o_cfg
        fn = self._opp_full_jit_cache.get(key)
        if fn is not None:
            return fn
        o_ops = self.opp_ops_by_dir.get(bool(o_cfg.directed_graph_bias), self.rollout_ops)

        @jax.jit
        def _opp_full_jit(
            o_inf: Any,
            tok_u16: jax.Array,
            ev_u32: jax.Array,
            el_i32: jax.Array,
            desc_bk: jax.Array,
            lc_i32: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            lc_s = jnp.maximum(lc_i32, jnp.int32(1))
            out_o = forward_model(
                eval_infer_params_to_dict(o_inf),
                o_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if (tok_ext_u16 is not None and o_cfg.has_tok_ext)
                    else None
                ),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=desc_bk,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if (cand_feat_u16 is not None and o_cfg.has_cand_feat)
                    else None
                ),
                legal_counts=lc_s,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=o_ops,
            )
            assert out_o.action_logits is not None
            valid_o = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_s[:, None]
            return jnp.argmax(
                jnp.where(valid_o, out_o.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)),
                axis=-1,
            ).astype(jnp.int32)

        self._opp_full_jit_cache[key] = _opp_full_jit
        return _opp_full_jit

    def _put_full_view(
        self, view: dict[str, Any]
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        jax.Array | None,
    ]:
        has_ext = wire_has_tok_ext(self.wire_version)
        has_cf = wire_has_cand_feat(self.wire_version)
        raw: tuple[Any, ...] = (
            view["tok_pub_pad128_u16"],
            view["events_u32"],
            view["event_lens"],
            view["desc_bk"],
            view["legal_counts"],
        )
        if has_ext:
            raw = (*raw, view["tok_ext_u16"])
        if has_cf:
            raw = (*raw, view["cand_feat_u16"])
        if self.is_cpu:
            raw = tuple(np.array(x, copy=True) for x in raw)
        staged = jax.device_put(raw, self.sharding)
        tok_d, ev_d, el_d, db_d, lc_d = staged[:5]
        idx = 5
        tok_ext_d: jax.Array | None = None
        cand_feat_d: jax.Array | None = None
        if has_ext:
            tok_ext_d = staged[idx]
            idx += 1
        if has_cf:
            cand_feat_d = staged[idx]
        return tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d

    def cohort_episode_idx(self, pool: Any, cohort: int) -> int:
        """Return the persistent episode counter for `(pool, cohort)` (0 until reset)."""
        return self._cohort_episode_idx.get((id(pool), int(cohort)), 0)

    def cohort_opp_rotation(self, pool: Any, cohort: int, *, episode_idx: int | None = None) -> int:
        """Return persistent opponent rotation `cohort + episode_idx` (never tick-based)."""
        ep = self.cohort_episode_idx(pool, cohort) if episode_idx is None else int(episode_idx)
        return resolve_cohort_opp_rotation(cohort, ep)

    def reset_cohort(
        self,
        pool: Any,
        cohort: int,
        encode_priv: bool = True,
        skip_compact: bool = True,
        *,
        advance_episode: bool = True,
    ) -> int:
        """Reset `pool` cohort cleanly and advance its persistent opponent episode counter."""
        c = int(cohort)
        key = (id(pool), c)
        pool.reset_cohort(c, bool(encode_priv), bool(skip_compact))
        if (not advance_episode) or (key not in self._cohort_episode_idx):
            self._cohort_episode_idx[key] = 0
        else:
            self._cohort_episode_idx[key] += 1
        return self.cohort_opp_rotation(pool, c)

    def step_actions(
        self,
        pool: Any,
        cohort: int,
        view: dict[str, Any],
        rng_key: jax.Array,
        *,
        explore: bool,
        opp_rotation: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, jax.Array]:
        """Run Hero (+ persistent per-lane N-opponents) -> `(chosen_local, hero_gids, b1_h, b2_h, key)`."""
        c = int(cohort)
        self._cohort_episode_idx.setdefault((id(pool), c), 0)
        rot = self.cohort_opp_rotation(pool, c) if opp_rotation is None else int(opp_rotation)
        self._last_opp_rotation[(id(pool), c)] = rot
        self.last_hero_top_slots = None

        actor_seat = np.asarray(view["actor_seat"], dtype=np.int32)
        n_o = len(self.opp_inf_list)
        _, model_bucket, is_hero_collect = resolve_lane_opp_buckets(
            actor_seat,
            self.hero_seat_mixed,
            self.is_mixed_lane,
            self.lane_mixed_idx,
            n_opps=n_o,
            opp_rotation=rot,
        )

        if (not self.has_opps) or self.n_mixed == 0:
            tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d = self._put_full_view(view)
            sp_out = self._selfplay_jit(
                self.hero_params,
                tok_d,
                ev_d,
                el_d,
                db_d,
                lc_d,
                rng_key,
                tok_ext_d,
                cand_feat_d,
                explore=explore,
            )
            if self.collect_shortlist and len(sp_out) == 5:
                ch_d, b1_d, b2_d, rng_key, top_sl_d = sp_out
                ch_h, b1_h, b2_h, top_sl_h = jax.device_get((ch_d, b1_d, b2_d, top_sl_d))
                hero_gids = np.flatnonzero(is_hero_collect).astype(np.int32)
                self.last_hero_top_slots = np.ascontiguousarray(
                    np.asarray(top_sl_h, dtype=np.int32)[hero_gids]
                )
            else:
                ch_d, b1_d, b2_d, rng_key = sp_out[:4]
                ch_h, b1_h, b2_h = jax.device_get((ch_d, b1_d, b2_d))
                hero_gids = np.flatnonzero(is_hero_collect).astype(np.int32)
            return (
                np.asarray(ch_h, dtype=np.int32),
                hero_gids,
                np.ascontiguousarray(np.asarray(b1_h, dtype=np.float32)[hero_gids]),
                np.ascontiguousarray(np.asarray(b2_h, dtype=np.float32)[hero_gids]),
                rng_key,
            )

        k0 = min(3, n_o)
        bid0 = np.where(model_bucket <= k0, model_bucket, 255).astype(np.uint8)
        flat0_u32, counts0, overflow0, g0, g1, g2, g3 = pool.pack_rollout_step_flat_3opp_u32(
            cohort, bid0, self.bs4[0], self.bs4[1], self.bs4[2], self.bs4[3]
        )
        if not bool(overflow0):
            flat0_arr = np.array(flat0_u32, copy=True) if self.is_cpu else flat0_u32
            flat0_d = jax.device_put(flat0_arr, self.sharding)
            o_cfgs0 = tuple(self.opp_cfgs[:k0])
            o_infs0 = tuple(self.opp_inf_list[:k0])
            mixed_fn = self._get_mixed_jit(o_cfgs0, self.bs4)
            mx_out = mixed_fn(self.hero_params, o_infs0, flat0_d, rng_key, explore=explore)
            top_sl_h_mx: np.ndarray | None = None
            if self.collect_shortlist and len(mx_out) == 6:
                ch_h_d, b1_d, b2_d, opp_chs0_d, rng_key, top_sl_d = mx_out
                ch_h, b1_h, b2_h, opp_chs0, top_sl_h_mx = jax.device_get(
                    (ch_h_d, b1_d, b2_d, opp_chs0_d, top_sl_d)
                )
            else:
                ch_h_d, b1_d, b2_d, opp_chs0_d, rng_key = mx_out[:5]
                ch_h, b1_h, b2_h, opp_chs0 = jax.device_get((ch_h_d, b1_d, b2_d, opp_chs0_d))
            chosen_local = np.zeros((self.bc,), dtype=np.int32)
            c0 = int(counts0[0])
            gids_h = np.asarray(g0[:c0], dtype=np.int32)
            if c0 > 0:
                chosen_local[gids_h] = np.asarray(ch_h[:c0], dtype=np.int32)
            gids_opps0 = (g1, g2, g3)
            for j in range(k0):
                cj = int(counts0[j + 1])
                if cj > 0:
                    chosen_local[np.asarray(gids_opps0[j][:cj], dtype=np.int32)] = np.asarray(
                        opp_chs0[j][:cj], dtype=np.int32
                    )

            full_view_dev: tuple[Any, ...] | None = None
            for start in range(3, n_o, 3):
                chunk_len = min(3, n_o - start)
                sub_bid = np.full((self.bc,), 255, dtype=np.uint8)
                has_any_chunk = False
                for j in range(chunk_len):
                    mask_j = model_bucket == (start + 1 + j)
                    if bool(np.any(mask_j)):
                        sub_bid[mask_j] = np.uint8(j + 1)
                        has_any_chunk = True
                if not has_any_chunk:
                    continue
                bs_c = (
                    0,
                    self.b_o if chunk_len >= 1 else 0,
                    self.b_o if chunk_len >= 2 else 0,
                    self.b_o if chunk_len >= 3 else 0,
                )
                flat_c_u32, counts_c, ovf_c, _, gc1, gc2, gc3 = (
                    pool.pack_rollout_step_flat_3opp_u32(
                        cohort, sub_bid, bs_c[0], bs_c[1], bs_c[2], bs_c[3]
                    )
                )
                if not bool(ovf_c):
                    flat_c_arr = np.array(flat_c_u32, copy=True) if self.is_cpu else flat_c_u32
                    flat_c_d = jax.device_put(flat_c_arr, self.sharding)
                    o_cfgs_c = tuple(self.opp_cfgs[start : start + chunk_len])
                    o_infs_c = tuple(self.opp_inf_list[start : start + chunk_len])
                    chunk_fn = self._get_opp_chunk_jit(o_cfgs_c, bs_c)
                    opp_chs_c = jax.device_get(chunk_fn(o_infs_c, flat_c_d))
                    gids_c = (gc1, gc2, gc3)
                    for j in range(chunk_len):
                        cj = int(counts_c[j + 1])
                        if cj > 0:
                            chosen_local[np.asarray(gids_c[j][:cj], dtype=np.int32)] = np.asarray(
                                opp_chs_c[j][:cj], dtype=np.int32
                            )
                else:
                    if full_view_dev is None:
                        full_view_dev = self._put_full_view(view)
                    tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d = full_view_dev
                    for j in range(chunk_len):
                        o_idx = start + j
                        mask_o = model_bucket == (o_idx + 1)
                        if bool(np.any(mask_o)):
                            opp_fn = self._get_opp_full_jit(self.opp_cfgs[o_idx])
                            ch_o_all = np.asarray(
                                jax.device_get(
                                    opp_fn(
                                        self.opp_inf_list[o_idx],
                                        tok_d,
                                        ev_d,
                                        el_d,
                                        db_d,
                                        lc_d,
                                        tok_ext_d,
                                        cand_feat_d,
                                    )
                                ),
                                dtype=np.int32,
                            )
                            chosen_local[mask_o] = ch_o_all[mask_o]

            collect_mask = is_hero_collect[gids_h]
            hero_gids = np.ascontiguousarray(gids_h[collect_mask], dtype=np.int32)
            if top_sl_h_mx is not None:
                self.last_hero_top_slots = np.ascontiguousarray(
                    np.asarray(top_sl_h_mx[:c0], dtype=np.int32)[collect_mask]
                )
            return (
                chosen_local,
                hero_gids,
                np.ascontiguousarray(np.asarray(b1_h[:c0], dtype=np.float32)[collect_mask]),
                np.ascontiguousarray(np.asarray(b2_h[:c0], dtype=np.float32)[collect_mask]),
                rng_key,
            )

        tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d = self._put_full_view(view)
        sp_out_ovf = self._selfplay_jit(
            self.hero_params,
            tok_d,
            ev_d,
            el_d,
            db_d,
            lc_d,
            rng_key,
            tok_ext_d,
            cand_feat_d,
            explore=explore,
        )
        top_sl_ovf: np.ndarray | None = None
        if self.collect_shortlist and len(sp_out_ovf) == 5:
            ch_h_d, b1_d, b2_d, rng_key, top_sl_d_ovf = sp_out_ovf
            top_sl_ovf = np.asarray(jax.device_get(top_sl_d_ovf), dtype=np.int32)
        else:
            ch_h_d, b1_d, b2_d, rng_key = sp_out_ovf[:4]
        ch_full = np.array(jax.device_get(ch_h_d), dtype=np.int32, copy=True)
        b1_full = np.asarray(jax.device_get(b1_d), dtype=np.float32)
        b2_full = np.asarray(jax.device_get(b2_d), dtype=np.float32)
        for o_idx in range(n_o):
            mask_o = model_bucket == (o_idx + 1)
            if bool(np.any(mask_o)):
                opp_fn = self._get_opp_full_jit(self.opp_cfgs[o_idx])
                ch_o_all = np.asarray(
                    jax.device_get(
                        opp_fn(
                            self.opp_inf_list[o_idx],
                            tok_d,
                            ev_d,
                            el_d,
                            db_d,
                            lc_d,
                            tok_ext_d,
                            cand_feat_d,
                        )
                    ),
                    dtype=np.int32,
                )
                ch_full[mask_o] = ch_o_all[mask_o]
        hero_gids = np.flatnonzero(is_hero_collect).astype(np.int32)
        if top_sl_ovf is not None:
            self.last_hero_top_slots = np.ascontiguousarray(top_sl_ovf[hero_gids])
        return (
            ch_full,
            hero_gids,
            np.ascontiguousarray(b1_full[hero_gids]),
            np.ascontiguousarray(b2_full[hero_gids]),
            rng_key,
        )


class InfoNCERingBuffer:
    """Compact BF16-encoded-hero + uint8-worlds host ring buffer for InfoNCE training."""

    def __init__(
        self,
        capacity: int,
        actor_width: int,
        k_all: int,
        *,
        use_physics_feats: bool = False,
        store_score_offset: bool = False,
        store_shortlist_mask: bool = False,
    ) -> None:
        cap = max(1, int(capacity))
        self.capacity = cap
        self.actor_width = int(actor_width)
        self.k_all = int(k_all)
        self.use_physics_feats = bool(use_physics_feats)
        self.store_score_offset = bool(store_score_offset)
        self.store_shortlist_mask = bool(store_shortlist_mask)
        self.size = 0
        self.write_ptr = 0
        self.encoded_hero_u16 = np.empty((cap, SEQ_LEN, self.actor_width), dtype=np.uint16)
        self.worlds_all_u8 = np.empty((cap, self.k_all, 4, 37), dtype=np.uint8)
        self.world_valid_u8 = np.empty((cap, self.k_all), dtype=np.uint8)
        self.tact_flags_u8 = np.empty((cap,), dtype=np.uint8)
        self.world_phys_u32: np.ndarray | None = (
            np.empty((cap, self.k_all, 3, 4), dtype=np.uint32) if self.use_physics_feats else None
        )
        self.score_offset_f32: np.ndarray | None = (
            np.empty((cap, self.k_all), dtype=np.float32) if self.store_score_offset else None
        )
        self.shortlist_mask_u32: np.ndarray | None = (
            np.empty((cap, 2), dtype=np.uint32) if self.store_shortlist_mask else None
        )

    def append_batch(
        self,
        encoded_hero_u16: np.ndarray,
        worlds_all_u8: np.ndarray,
        world_valid_u8: np.ndarray,
        tact_flags_u8: np.ndarray,
        world_phys_u32: np.ndarray | None = None,
        score_offset_f32: np.ndarray | None = None,
        shortlist_mask_u32: np.ndarray | None = None,
    ) -> int:
        n = int(encoded_hero_u16.shape[0])
        if n == 0:
            return 0
        if self.world_phys_u32 is not None and world_phys_u32 is None:
            raise ValueError(
                "InfoNCERingBuffer with use_physics_feats=True requires world_phys_u32"
            )
        if self.score_offset_f32 is not None and score_offset_f32 is None:
            raise ValueError(
                "InfoNCERingBuffer with store_score_offset=True requires score_offset_f32"
            )
        if self.shortlist_mask_u32 is not None and shortlist_mask_u32 is None:
            raise ValueError(
                "InfoNCERingBuffer with store_shortlist_mask=True requires shortlist_mask_u32"
            )
        for i in range(n):
            idx = self.write_ptr
            self.encoded_hero_u16[idx] = encoded_hero_u16[i]
            self.worlds_all_u8[idx] = worlds_all_u8[i]
            self.world_valid_u8[idx] = world_valid_u8[i]
            self.tact_flags_u8[idx] = tact_flags_u8[i]
            if self.world_phys_u32 is not None:
                assert world_phys_u32 is not None
                self.world_phys_u32[idx] = world_phys_u32[i]
            if self.score_offset_f32 is not None:
                assert score_offset_f32 is not None
                self.score_offset_f32[idx] = score_offset_f32[i]
            if self.shortlist_mask_u32 is not None:
                assert shortlist_mask_u32 is not None
                self.shortlist_mask_u32[idx] = shortlist_mask_u32[i]
            self.write_ptr = (idx + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
        return n

    def sample_batch(self, rng: np.random.Generator, mb_roots: int) -> dict[str, Any]:
        if self.size <= 0:
            raise RuntimeError("InfoNCERingBuffer is empty")
        idx = rng.integers(0, self.size, size=int(mb_roots))
        return {
            "encoded_hero_u16": np.ascontiguousarray(self.encoded_hero_u16[idx]),
            "worlds_all_u8": np.ascontiguousarray(self.worlds_all_u8[idx]),
            "world_valid_u8": np.ascontiguousarray(self.world_valid_u8[idx]),
            "world_phys_u32": (
                np.ascontiguousarray(self.world_phys_u32[idx])
                if self.world_phys_u32 is not None
                else None
            ),
            "score_offset_f32": (
                np.ascontiguousarray(self.score_offset_f32[idx])
                if self.score_offset_f32 is not None
                else None
            ),
            "shortlist_mask_u32": (
                np.ascontiguousarray(self.shortlist_mask_u32[idx])
                if self.shortlist_mask_u32 is not None
                else None
            ),
        }


@dataclass
class InfoNCEValDataset:
    """Held-out mid-kyoku validation roots scored at `K_prop=192` (`1 true + 191 proposed`)."""

    encoded_hero_u16: np.ndarray
    worlds_all_u8: np.ndarray
    world_valid_u8: np.ndarray
    tact_flags_u8: np.ndarray
    world_phys_u32: np.ndarray | None = None
    score_offset_f32: np.ndarray | None = None
    shortlist_mask_u32: np.ndarray | None = None


def _extract_world_physics_batch_np(
    mext: Any,
    sp: Any,
    state_bytes_list: list[bytes],
    worlds_4x37: np.ndarray,
    world_valid: np.ndarray,
) -> np.ndarray:
    """Run C++ SWAR `compute_world_physics_batch` -> contiguous `uint32 [G, K, 3, 4]`."""
    raw = mext.compute_world_physics_batch(
        sp,
        state_bytes_list,
        np.ascontiguousarray(worlds_4x37, dtype=np.uint8),
        np.ascontiguousarray(world_valid, dtype=np.uint8),
        True,
    )
    arr = raw["world_phys_u32"] if isinstance(raw, dict) else raw
    phys = np.ascontiguousarray(arr, dtype=np.uint32)
    expected = (int(worlds_4x37.shape[0]), int(worlds_4x37.shape[1]), 3, 4)
    if phys.shape != expected:
        raise ValueError(
            f"compute_world_physics_batch returned shape {phys.shape}, expected {expected}"
        )
    return phys


def _pad_chunk_np(arr: np.ndarray, target_b: int) -> np.ndarray:
    n = int(arr.shape[0])
    if n == target_b:
        return np.ascontiguousarray(arr)
    pad = np.repeat(arr[:1], target_b - n, axis=0)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=0))


def _finalize_root_chunk(
    *,
    mext: Any,
    sp: Any,
    encode_chunk_jit: Any,
    frozen_actor_dev: ParamsDict,
    sharding: jax.sharding.SingleDeviceSharding,
    encode_chunk_size: int,
    tok_list: list[np.ndarray],
    ev_list: list[np.ndarray],
    el_list: list[int],
    sb_list: list[bytes],
    b1_list: list[np.ndarray],
    b2_list: list[np.ndarray],
    tf_list: list[int],
    k_neg: int,
    defensive_temp: float,
    defensive_frac: float,
    b2_logit_bias: float,
    seed: int,
    tok_ext_list: list[np.ndarray] | None = None,
    shortlist_faces_list: list[np.ndarray] | None = None,
    use_physics_feats: bool = False,
    constructive_tenpai: bool = False,
    b2_is_nwm: bool = False,
    proposal_mode: str = "",
    lpl_calib: dict[str, Any] | None = None,
    joint_dfa_mode: str = "scarcity_imh",
    return_shortlist_mask: bool = False,
    truth_slot_ensemble: bool = False,
    out_diag: dict[str, Any] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Extract `w_true`, propose `K_neg` valid negatives, and run frozen Actor encode."""
    g_n = len(sb_list)
    if g_n == 0:
        raise ValueError("Empty root chunk")
    pmode = str(proposal_mode or "").strip().lower()
    jmode = str(joint_dfa_mode or "scarcity_imh").strip().lower()
    is_def_mis = pmode == "defensive_mis"
    use_truth_slot = bool(truth_slot_ensemble) and is_def_mis
    is_bc_imh = pmode == "joint_dfa_lpl" and jmode == "besag_clifford_imh"
    use_jdfa_seq = pmode == "joint_dfa_lpl" and jmode == "scarcity_seq"
    score_offset_mode = resolve_score_offset_mode(pmode, joint_dfa_mode)
    uses_score_offset = score_offset_mode != "none"
    tok_arr = np.stack(tok_list, axis=0)
    ev_arr = np.stack(ev_list, axis=0)
    el_arr = np.array(el_list, dtype=np.int32)
    b1_arr = np.stack(b1_list, axis=0)
    b2_arr = np.stack(b2_list, axis=0)
    tf_arr = np.array(tf_list, dtype=np.uint8)
    tok_ext_arr: np.ndarray | None = None
    if tok_ext_list:
        if len(tok_ext_list) != g_n:
            raise ValueError(f"tok_ext_list length mismatch: {len(tok_ext_list)} != {g_n}")
        tok_ext_arr = np.ascontiguousarray(np.stack(tok_ext_list, axis=0), dtype=np.uint16)
    sl_faces_arr: np.ndarray | None = None
    if shortlist_faces_list:
        if len(shortlist_faces_list) != g_n:
            raise ValueError(
                f"shortlist_faces_list length mismatch: {len(shortlist_faces_list)} != {g_n}"
            )
        sl_faces_arr = np.ascontiguousarray(np.stack(shortlist_faces_list, axis=0), dtype=np.int32)

    tw = mext.extract_true_worlds_batch(sb_list)
    w_true = np.ascontiguousarray(tw["worlds_4x37"], dtype=np.uint8)  # [G, 1, 4, 37]
    wv_true = np.ascontiguousarray(tw["world_valid"], dtype=np.uint8)  # [G, 1]

    gb_arr = extract_genbutsu_np(tok_arr)
    sample_k_worlds = (int(k_neg) + 1) if use_truth_slot else int(k_neg)
    def_cnt = resolve_defensive_count(sample_k_worlds, defensive_frac)
    w_sampled, wv_sampled, mis_info = sample_worlds_batch_b1b2_with_info(
        mext,
        sp,
        sb_list,
        b1_probs=b1_arr,
        b2_wait_probs=b2_arr,
        genbutsu_3x34=gb_arr,
        k_worlds=sample_k_worlds,
        seed=seed,
        defensive_temp=defensive_temp,
        defensive_count=def_cnt,
        b2_logit_bias=b2_logit_bias,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
        shortlist_tile_faces=(sl_faces_arr if is_def_mis else None),
        w_true_u8=(w_true[:, 0, :, :] if (uses_score_offset or is_bc_imh) else None),
    )

    # Filter out-of-support `w_true_valid_u8 == 0` roots BEFORE Neal truth-slot replacement and
    # offset calculation so out-of-support `H*` (`r_0(H*) == 0`) never triggers `0/0` Neal
    # responsibilities, never pollutes `truth_slot_branch_counts`, and never mixes Path-1
    # `ratio_only` or `0.0` fallback rows into exact-offset batches (Wave-88C P1-1 / Wave-89A).
    wt_true_ok = wv_true[:, 0] > 0
    wt_val_ok = np.ones((g_n,), dtype=np.bool_)
    n_true_invalid_dropped = 0
    if (is_def_mis or is_bc_imh or use_jdfa_seq) and mis_info is not None:
        wt_val_raw = _first_present_key(mis_info, ("w_true_valid_u8", "w_true_valid"))
        if wt_val_raw is not None:
            wt_val_ok = np.asarray(wt_val_raw, dtype=np.uint8).reshape(g_n) > 0
        if is_def_mis:
            wt_lwm_raw = _first_present_key(mis_info, ("w_true_log_w_mis_f64", "w_true_log_w_mis"))
            if wt_lwm_raw is not None:
                wt_val_ok = wt_val_ok & np.isfinite(
                    np.asarray(wt_lwm_raw, dtype=np.float64).reshape(g_n)
                )
        elif use_jdfa_seq:
            wt_lwb_raw = _first_present_key(
                mis_info, ("w_true_log_w_base_f64", "w_true_log_w_base")
            )
            if wt_lwb_raw is not None:
                wt_val_ok = wt_val_ok & np.isfinite(
                    np.asarray(wt_lwb_raw, dtype=np.float64).reshape(g_n)
                )
        n_true_invalid_dropped = int(np.sum(wt_true_ok & (~wt_val_ok)))

    pre_keep = wt_true_ok & wt_val_ok
    if not bool(np.any(pre_keep)):
        if out_diag is not None:
            out_diag["n_true_invalid_dropped"] = int(n_true_invalid_dropped)
            if use_truth_slot:
                out_diag["truth_slot_b_star"] = np.zeros((0,), dtype=np.uint8)
                out_diag["truth_slot_branch_counts"] = np.zeros((3,), dtype=np.int64)
        return (
            np.zeros((0, SEQ_LEN, 1), dtype=np.uint16),
            np.zeros((0, 1 + k_neg, 4, 37), dtype=np.uint8),
            np.zeros((0, 1 + k_neg), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, 1 + k_neg, 3, 4), dtype=np.uint32) if use_physics_feats else None,
            np.zeros((0, 1 + k_neg), dtype=np.float32) if uses_score_offset else None,
            np.zeros((0, 2), dtype=np.uint32) if return_shortlist_mask else None,
        )

    if not bool(np.all(pre_keep)):
        pre_idx = np.flatnonzero(pre_keep)
        g_orig = g_n
        tok_arr = np.ascontiguousarray(tok_arr[pre_idx])
        ev_arr = np.ascontiguousarray(ev_arr[pre_idx])
        el_arr = np.ascontiguousarray(el_arr[pre_idx])
        b1_arr = np.ascontiguousarray(b1_arr[pre_idx])
        b2_arr = np.ascontiguousarray(b2_arr[pre_idx])
        tf_arr = np.ascontiguousarray(tf_arr[pre_idx])
        if tok_ext_arr is not None:
            tok_ext_arr = np.ascontiguousarray(tok_ext_arr[pre_idx])
        if sl_faces_arr is not None:
            sl_faces_arr = np.ascontiguousarray(sl_faces_arr[pre_idx])
        sb_list = [sb_list[int(i)] for i in pre_idx.tolist()]
        w_true = np.ascontiguousarray(w_true[pre_idx], dtype=np.uint8)
        wv_true = np.ascontiguousarray(wv_true[pre_idx], dtype=np.uint8)
        gb_arr = np.ascontiguousarray(gb_arr[pre_idx], dtype=np.uint8)
        w_sampled = np.ascontiguousarray(w_sampled[pre_idx], dtype=np.uint8)
        wv_sampled = np.ascontiguousarray(wv_sampled[pre_idx], dtype=np.uint8)
        if mis_info is not None:
            mis_info = _slice_mis_info_dict(mis_info, pre_idx, g_orig)
        g_n = int(pre_idx.size)

    phys_true_all: np.ndarray | None = None
    ts_diag: dict[str, Any] | None = None
    if use_truth_slot:
        sw_in = mis_info or {}
        ts_seed = (int(seed) ^ 0x5452555448534C54) & ((1 << 64) - 1)
        wt_ie = _first_present_key(sw_in, ("w_true_in_e_u8", "w_true_in_e"))
        wt_iv = _first_present_key(sw_in, ("w_true_in_v_u8", "w_true_in_v"))
        if wt_ie is not None and wt_iv is not None:
            w_neg, wv_neg, mis_info, ts_diag = apply_truth_slot_conditional_ensemble(
                w_sampled,
                wv_sampled,
                sw_in,
                in_e_true=np.asarray(wt_ie, dtype=np.bool_).reshape(g_n),
                in_v_true=np.asarray(wt_iv, dtype=np.bool_).reshape(g_n),
                rng=np.random.default_rng(ts_seed),
            )
        elif hasattr(mext, "compute_world_physics_batch"):
            phys_true_all = _extract_world_physics_batch_np(mext, sp, sb_list, w_true, wv_true)
            w_neg, wv_neg, mis_info, ts_diag = apply_truth_slot_conditional_ensemble(
                w_sampled,
                wv_sampled,
                sw_in,
                phys_true_u32=phys_true_all,
                genbutsu_3x34=gb_arr,
                shortlist_tile_faces_i32=sl_faces_arr,
                b2_wait_probs=b2_arr,
                tok_pub_128=tok_arr,
                rng=np.random.default_rng(ts_seed),
            )
        else:
            in_e_fb = (
                np.asarray(wt_ie, dtype=np.bool_).reshape(g_n)
                if wt_ie is not None
                else np.zeros((g_n,), dtype=np.bool_)
            )
            in_v_fb = (
                np.asarray(wt_iv, dtype=np.bool_).reshape(g_n)
                if wt_iv is not None
                else np.zeros((g_n,), dtype=np.bool_)
            )
            w_neg, wv_neg, mis_info, ts_diag = apply_truth_slot_conditional_ensemble(
                w_sampled,
                wv_sampled,
                sw_in,
                in_e_true=in_e_fb,
                in_v_true=in_v_fb,
                rng=np.random.default_rng(ts_seed),
            )
    else:
        w_neg, wv_neg = w_sampled, wv_sampled

    worlds_all = np.concatenate([w_true, w_neg], axis=1)  # [G, 1 + K_neg, 4, 37]
    world_valid = np.concatenate([wv_true, wv_neg], axis=1)  # [G, 1 + K_neg]

    # Keep all roots where w_true is valid and at least 1 negative is valid (Lean Theorem #109:
    # never drop roots when proposed negatives match w_true).
    valid_neg = np.sum(wv_neg > 0, axis=-1)
    keep = (wv_true[:, 0] > 0) & (valid_neg >= 1)
    if not bool(np.any(keep)):
        if out_diag is not None:
            out_diag["n_true_invalid_dropped"] = int(n_true_invalid_dropped)
            if use_truth_slot:
                out_diag["truth_slot_b_star"] = np.zeros((0,), dtype=np.uint8)
                out_diag["truth_slot_branch_counts"] = np.zeros((3,), dtype=np.int64)
        return (
            np.zeros((0, SEQ_LEN, 1), dtype=np.uint16),
            np.zeros((0, 1 + k_neg, 4, 37), dtype=np.uint8),
            np.zeros((0, 1 + k_neg), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, 1 + k_neg, 3, 4), dtype=np.uint32) if use_physics_feats else None,
            np.zeros((0, 1 + k_neg), dtype=np.float32) if uses_score_offset else None,
            np.zeros((0, 2), dtype=np.uint32) if return_shortlist_mask else None,
        )

    keep_idx = np.flatnonzero(keep)
    if out_diag is not None:
        out_diag["n_true_invalid_dropped"] = int(n_true_invalid_dropped)
        if ts_diag is not None:
            b_kept = np.ascontiguousarray(ts_diag["b_star"][keep_idx], dtype=np.uint8)
            out_diag["truth_slot_b_star"] = b_kept
            out_diag["truth_slot_branch_counts"] = np.array(
                [int(np.sum(b_kept == 0)), int(np.sum(b_kept == 1)), int(np.sum(b_kept == 2))],
                dtype=np.int64,
            )
    worlds_keep = np.ascontiguousarray(worlds_all[keep_idx], dtype=np.uint8)
    wv_keep = np.ascontiguousarray(world_valid[keep_idx], dtype=np.uint8)
    states_keep = [sb_list[int(i)] for i in keep_idx.tolist()]
    phys_keep: np.ndarray | None = None
    if use_physics_feats:
        if phys_true_all is not None:
            phys_neg_only = _extract_world_physics_batch_np(
                mext, sp, states_keep, worlds_keep[:, 1:], wv_keep[:, 1:]
            )
            phys_keep = np.ascontiguousarray(
                np.concatenate([phys_true_all[keep_idx], phys_neg_only], axis=1),
                dtype=np.uint32,
            )
        else:
            phys_keep = _extract_world_physics_batch_np(mext, sp, states_keep, worlds_keep, wv_keep)

    offset_keep: np.ndarray | None = None
    if is_def_mis:
        sw_keep = _slice_mis_info_dict(mis_info, keep_idx, g_n)
        sl_keep = sl_faces_arr[keep_idx] if sl_faces_arr is not None else None
        wt_lwm_k = _first_present_key(sw_keep, ("w_true_log_w_mis_f64", "w_true_log_w_mis"))
        wt_val_k = _first_present_key(sw_keep, ("w_true_valid_u8", "w_true_valid"))
        neg_lwm_k = _first_present_key(sw_keep, ("log_w_mis_f64", "log_w_mis"))
        all_exact_wt = (
            wt_lwm_k is not None
            and neg_lwm_k is not None
            and bool(np.all(np.isfinite(np.asarray(wt_lwm_k, dtype=np.float64))))
            and (
                wt_val_k is None
                or bool(np.all(np.asarray(wt_val_k, dtype=np.uint8).reshape(-1) > 0))
            )
        )
        if phys_keep is not None:
            phys_true_k: np.ndarray | None = phys_keep[:, 0:1]
            phys_neg_k: np.ndarray | None = phys_keep[:, 1:]
        elif (not all_exact_wt) and hasattr(mext, "compute_world_physics_batch"):
            need_neg_phys = (
                _first_present_key(sw_keep, ("in_e", "in_e_u8")) is None
                and _first_present_key(sw_keep, ("lam_f64", "lam", "k_eff_i32", "k_eff")) is None
                and _first_present_key(
                    sw_keep,
                    (
                        "ratio_rmix_over_r0_f64",
                        "ratio_f64",
                        "ratio_rmix_over_r0",
                        "log_w_base_f64",
                        "log_w_base",
                    ),
                )
                is not None
            )
            if need_neg_phys:
                p_all = _extract_world_physics_batch_np(mext, sp, states_keep, worlds_keep, wv_keep)
                phys_true_k = p_all[:, 0:1]
                phys_neg_k = p_all[:, 1:]
            else:
                has_wt_ev_k = (
                    _first_present_key(sw_keep, ("w_true_in_e_u8", "w_true_in_e")) is not None
                    and _first_present_key(sw_keep, ("w_true_in_v_u8", "w_true_in_v")) is not None
                )
                phys_true_k = (
                    np.ascontiguousarray(phys_true_all[keep_idx], dtype=np.uint32)
                    if phys_true_all is not None
                    else (
                        None
                        if has_wt_ev_k
                        else _extract_world_physics_batch_np(
                            mext, sp, states_keep, worlds_keep[:, 0:1], wv_keep[:, 0:1]
                        )
                    )
                )
                phys_neg_k = None
        else:
            phys_true_k = (
                np.ascontiguousarray(phys_true_all[keep_idx], dtype=np.uint32)
                if phys_true_all is not None
                else None
            )
            phys_neg_k = None
        offset_keep = compute_defensive_mis_symmetric_log_offset(
            sw_keep,
            wv_true=wv_keep[:, 0:1],
            wv_neg=wv_keep[:, 1:],
            phys_true_u32=phys_true_k,
            phys_neg_u32=phys_neg_k,
            genbutsu_3x34=gb_arr[keep_idx],
            shortlist_tile_faces_i32=sl_keep,
            b2_wait_probs=b2_arr[keep_idx],
            tok_pub_128=tok_arr[keep_idx],
        )
    elif score_offset_mode == "log_w_base_exact":
        sw_keep = _slice_mis_info_dict(mis_info, keep_idx, g_n)
        offset_keep = compute_joint_dfa_seq_symmetric_log_offset(
            sw_keep,
            wv_true=wv_keep[:, 0:1],
            wv_neg=wv_keep[:, 1:],
        )

    sl_mask_keep: np.ndarray | None = None
    if return_shortlist_mask:
        sl_keep_m = sl_faces_arr[keep_idx] if sl_faces_arr is not None else None
        sl_mask_keep = shortlist_faces_to_ron_mask_u32(sl_keep_m, int(keep_idx.size))

    tok_k = tok_arr[keep_idx]
    ev_k = ev_arr[keep_idx]
    el_k = el_arr[keep_idx]
    tok_ext_k = tok_ext_arr[keep_idx] if tok_ext_arr is not None else None
    n_keep = int(keep_idx.size)
    mb_enc = max(1, int(encode_chunk_size))
    enc_chunks: list[np.ndarray] = []
    for off in range(0, n_keep, mb_enc):
        end = min(n_keep, off + mb_enc)
        n_c = end - off
        if tok_ext_k is not None:
            te_slice = np.ascontiguousarray(tok_ext_k[off:end], dtype=np.uint16)
            if n_c < mb_enc:
                te_pad = np.zeros((mb_enc, *te_slice.shape[1:]), dtype=np.uint16)
                te_pad[:n_c] = te_slice
            else:
                te_pad = te_slice
            t_d, e_d, l_d, te_d = jax.device_put(
                (
                    _pad_chunk_np(tok_k[off:end], mb_enc),
                    _pad_chunk_np(ev_k[off:end], mb_enc),
                    _pad_chunk_np(el_k[off:end], mb_enc),
                    te_pad,
                ),
                sharding,
            )
            enc_u16_d = encode_chunk_jit(frozen_actor_dev, t_d, e_d, l_d, te_d)
        else:
            t_d, e_d, l_d = jax.device_put(
                (
                    _pad_chunk_np(tok_k[off:end], mb_enc),
                    _pad_chunk_np(ev_k[off:end], mb_enc),
                    _pad_chunk_np(el_k[off:end], mb_enc),
                ),
                sharding,
            )
            enc_u16_d = encode_chunk_jit(frozen_actor_dev, t_d, e_d, l_d)
        enc_chunks.append(np.asarray(jax.device_get(enc_u16_d)[:n_c], dtype=np.uint16))

    enc_u16 = np.ascontiguousarray(np.concatenate(enc_chunks, axis=0), dtype=np.uint16)
    return (
        enc_u16,
        worlds_keep,
        wv_keep,
        np.ascontiguousarray(tf_arr[keep_idx], dtype=np.uint8),
        phys_keep,
        offset_keep,
        sl_mask_keep,
    )


def collect_infonce_roots(
    *,
    mext: Any,
    pool: Any,
    sp: Any,
    runner: _BeliefRolloutRunner,
    encode_chunk_jit: Any,
    frozen_actor_dev: ParamsDict,
    sharding: jax.sharding.SingleDeviceSharding,
    encode_chunk_size: int,
    target_roots: int,
    k_neg: int,
    defensive_temp: float,
    defensive_frac: float,
    b2_logit_bias: float,
    np_rng: np.random.Generator,
    rng_key: jax.Array,
    explore: bool,
    num_cohorts: int,
    batch_per_cohort: int,
    seed_salt: int,
    tick_offset: int = 0,
    max_ticks: int = 20000,
    wire_version: int = WIRE_VERSION_V72,
    use_physics_feats: bool = False,
    min_live_wall: int = 0,
    constructive_tenpai: bool = False,
    b2_is_nwm: bool = False,
    proposal_mode: str = "",
    lpl_calib: dict[str, Any] | None = None,
    joint_dfa_mode: str = "scarcity_imh",
    episode_idx: int | None = None,
    return_shortlist_mask: bool = False,
    truth_slot_ensemble: bool = False,
    out_aux: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, jax.Array, int]:
    """Synchronously collect `target_roots` mid-kyoku roots with tactical oversampling."""
    has_ext = wire_has_tok_ext(wire_version)
    pmode = str(proposal_mode or "").strip().lower()
    is_def_mis = pmode == "defensive_mis"
    use_truth_slot = bool(truth_slot_ensemble) and is_def_mis
    uses_score_offset = resolve_score_offset_mode(pmode, joint_dfa_mode) != "none"
    need_shortlist = is_def_mis or bool(return_shortlist_mask)
    tok_buf: list[np.ndarray] = []
    tok_ext_buf: list[np.ndarray] = []
    ev_buf: list[np.ndarray] = []
    el_buf: list[int] = []
    sb_buf: list[bytes] = []
    b1_buf: list[np.ndarray] = []
    b2_buf: list[np.ndarray] = []
    tf_buf: list[int] = []
    sl_faces_buf: list[np.ndarray] = []

    enc_out: list[np.ndarray] = []
    w_out: list[np.ndarray] = []
    wv_out: list[np.ndarray] = []
    tf_out: list[np.ndarray] = []
    phys_out: list[np.ndarray] = []
    off_out: list[np.ndarray] = []
    sl_mask_out: list[np.ndarray] = []
    ts_b_star_out: list[np.ndarray] = []
    n_true_invalid_dropped_total = 0
    collected = 0
    ticks = 0
    ar_bc = np.arange(int(batch_per_cohort), dtype=np.int32)
    chunk_flush = max(64, int(encode_chunk_size))

    def _flush(flush_seed: int) -> None:
        nonlocal collected, n_true_invalid_dropped_total
        if not sb_buf:
            return
        chunk_diag: dict[str, Any] = {}
        e_c, w_c, wv_c, tf_c, phys_c, off_c, sl_m_c = _finalize_root_chunk(
            mext=mext,
            sp=sp,
            encode_chunk_jit=encode_chunk_jit,
            frozen_actor_dev=frozen_actor_dev,
            sharding=sharding,
            encode_chunk_size=encode_chunk_size,
            tok_list=tok_buf,
            ev_list=ev_buf,
            el_list=el_buf,
            sb_list=sb_buf,
            b1_list=b1_buf,
            b2_list=b2_buf,
            tf_list=tf_buf,
            k_neg=k_neg,
            defensive_temp=defensive_temp,
            defensive_frac=defensive_frac,
            b2_logit_bias=b2_logit_bias,
            seed=flush_seed,
            tok_ext_list=(tok_ext_buf if has_ext else None),
            shortlist_faces_list=(sl_faces_buf if need_shortlist else None),
            use_physics_feats=use_physics_feats,
            constructive_tenpai=constructive_tenpai,
            b2_is_nwm=b2_is_nwm,
            proposal_mode=proposal_mode,
            lpl_calib=lpl_calib,
            joint_dfa_mode=joint_dfa_mode,
            return_shortlist_mask=return_shortlist_mask,
            truth_slot_ensemble=truth_slot_ensemble,
            out_diag=chunk_diag,
        )
        n_true_invalid_dropped_total += int(chunk_diag.get("n_true_invalid_dropped", 0))
        tok_buf.clear()
        tok_ext_buf.clear()
        ev_buf.clear()
        el_buf.clear()
        sb_buf.clear()
        b1_buf.clear()
        b2_buf.clear()
        tf_buf.clear()
        sl_faces_buf.clear()
        if e_c.shape[0] > 0:
            enc_out.append(e_c)
            w_out.append(w_c)
            wv_out.append(wv_c)
            tf_out.append(tf_c)
            if use_physics_feats:
                assert phys_c is not None
                phys_out.append(phys_c)
            if uses_score_offset:
                assert off_c is not None
                off_out.append(off_c)
            if return_shortlist_mask:
                assert sl_m_c is not None
                sl_mask_out.append(sl_m_c)
            if use_truth_slot:
                b_arr = chunk_diag.get("truth_slot_b_star")
                if b_arr is not None:
                    ts_b_star_out.append(np.asarray(b_arr, dtype=np.uint8))
            collected += int(e_c.shape[0])

    while collected < int(target_roots) and ticks < int(max_ticks):
        c = (tick_offset + ticks) % int(num_cohorts)
        view = pool.views(c)
        opp_rot = (
            resolve_cohort_opp_rotation(c, episode_idx)
            if episode_idx is not None
            else (
                runner.cohort_opp_rotation(pool, c)
                if hasattr(runner, "cohort_opp_rotation")
                else resolve_cohort_opp_rotation(c, 0)
            )
        )
        chosen_local, hero_gids, b1_h, b2_h, rng_key = runner.step_actions(
            pool,
            c,
            view,
            rng_key,
            explore=explore,
            opp_rotation=opp_rot,
        )
        lc_all = np.asarray(view["legal_counts"], dtype=np.int32)
        desc_all = view.get("desc_bk")
        top_slots_h = getattr(runner, "last_hero_top_slots", None)
        if hero_gids.size > 0:
            lc_ok = lc_all[hero_gids] >= 2
            if bool(np.any(lc_ok)):
                cand_pos = np.flatnonzero(lc_ok)
                cand_gids = hero_gids[cand_pos]
                tok_cand = view["tok_pub_pad128_u16"][cand_gids]
                _, t_flags, p_sel = extract_tactical_flags_and_weights(
                    tok_cand, min_live_wall=int(min_live_wall)
                )
                picked_loc = np.flatnonzero(np_rng.random(cand_gids.size) < p_sel)
                if picked_loc.size > 0:
                    need_left = max(1, int(target_roots) - collected - len(sb_buf))
                    if picked_loc.size > need_left:
                        picked_loc = np_rng.choice(picked_loc, size=need_left, replace=False)
                    for loc_i in picked_loc.tolist():
                        g = int(cand_gids[loc_i])
                        pos_h = int(cand_pos[loc_i])
                        tok_buf.append(
                            np.array(view["tok_pub_pad128_u16"][g], dtype=np.uint16, copy=True)
                        )
                        if has_ext:
                            tok_ext_buf.append(
                                np.array(view["tok_ext_u16"][g], dtype=np.uint16, copy=True)
                            )
                        ev_buf.append(np.array(view["events_u32"][g], dtype=np.uint32, copy=True))
                        el_buf.append(int(view["event_lens"][g]))
                        sb_buf.append(pool.get_state_bytes(c, g))
                        b1_buf.append(np.array(b1_h[pos_h], dtype=np.float32, copy=True))
                        b2_buf.append(np.array(b2_h[pos_h], dtype=np.float32, copy=True))
                        tf_buf.append(int(t_flags[loc_i]))
                        if need_shortlist:
                            ranked_g = (
                                top_slots_h[pos_h]
                                if (top_slots_h is not None and len(top_slots_h) == len(hero_gids))
                                else None
                            )
                            sl_faces_buf.append(
                                extract_hero_shortlist_faces_one_np(
                                    desc_all[g] if desc_all is not None else None,
                                    int(lc_all[g]),
                                    ranked_slots=ranked_g,
                                    chosen_slot=int(chosen_local[g]),
                                    max_m=_SHORTLIST_MAX_M,
                                )
                            )

        # Strictly synchronized step_and_encode (zero cross-thread pool overlap).
        acts = np.ascontiguousarray(view["cand_action_id_bk"][ar_bc, chosen_local], dtype=np.int32)
        pool.step_and_encode(c, acts, encode_priv=False, auto_reset=True, skip_compact=True)
        ticks += 1

        if len(sb_buf) >= chunk_flush or (collected + len(sb_buf) >= int(target_roots)):
            flush_seed = (int(seed_salt) ^ ((tick_offset + ticks) * 0x9E3779B97F4A7C15)) & (
                (1 << 64) - 1
            )
            _flush(flush_seed)

    if sb_buf:
        flush_seed = (int(seed_salt) ^ ((tick_offset + ticks + 1) * 0xBF58476D1CE4E5B9)) & (
            (1 << 64) - 1
        )
        _flush(flush_seed)

    if not enc_out:
        raise RuntimeError("Failed to collect any valid InfoNCE roots")
    enc_all = np.concatenate(enc_out, axis=0)[: int(target_roots)]
    w_all = np.concatenate(w_out, axis=0)[: int(target_roots)]
    wv_all = np.concatenate(wv_out, axis=0)[: int(target_roots)]
    tf_all = np.concatenate(tf_out, axis=0)[: int(target_roots)]
    phys_all: np.ndarray | None = (
        np.concatenate(phys_out, axis=0)[: int(target_roots)] if use_physics_feats else None
    )
    if out_aux is not None:
        out_aux["score_offset_f32"] = (
            np.concatenate(off_out, axis=0)[: int(target_roots)] if uses_score_offset else None
        )
        out_aux["shortlist_mask_u32"] = (
            np.concatenate(sl_mask_out, axis=0)[: int(target_roots)]
            if return_shortlist_mask
            else None
        )
        if use_truth_slot and ts_b_star_out:
            b_all = np.concatenate(ts_b_star_out, axis=0)[: int(target_roots)]
            b_cnt = np.array(
                [int(np.sum(b_all == 0)), int(np.sum(b_all == 1)), int(np.sum(b_all == 2))],
                dtype=np.int64,
            )
            out_aux["truth_slot_branch_counts"] = b_cnt
            out_aux["truth_slot_branch_fracs"] = b_cnt.astype(np.float64) / float(
                max(int(b_all.size), 1)
            )
        else:
            out_aux["truth_slot_branch_counts"] = None
            out_aux["truth_slot_branch_fracs"] = None
        out_aux["n_true_invalid_dropped"] = int(n_true_invalid_dropped_total)
    return enc_all, w_all, wv_all, tf_all, phys_all, rng_key, ticks


def evaluate_infonce_val(
    params: ParamsDict,
    val_data: InfoNCEValDataset,
    *,
    eval_jit: Any,
    val_mb: int,
    sharding: jax.sharding.SingleDeviceSharding,
) -> dict[str, float]:
    """Evaluate held-out `val_nce_loss`, `val_top1/5/16`, `val_mean_true_rank`, `val_ess_frac`."""
    n_val = int(val_data.encoded_hero_u16.shape[0])
    mb = max(1, int(val_mb))
    tot_active = 0.0
    sums = {
        "val_nce_loss": 0.0,
        "val_top1": 0.0,
        "val_top5": 0.0,
        "val_top16": 0.0,
        "val_mean_true_rank": 0.0,
        "val_ess_frac": 0.0,
        "val_dup_neg_frac": 0.0,
        "val_score_std": 0.0,
    }
    has_grouped_metrics = False
    grouped_sums = {
        "val_loss_event": 0.0,
        "val_loss_within": 0.0,
        "val_grouped_loss": 0.0,
    }
    n_chunks = 0
    for off in range(0, n_val, mb):
        end = min(n_val, off + mb)
        n_c = end - off
        wv_pad = _pad_chunk_np(val_data.world_valid_u8[off:end], mb).copy()
        if n_c < mb:
            # Zero-mask padded rows so they contribute 0.0 to active-row sums!
            wv_pad[n_c:, :] = 0
        enc_d, w_d, wv_d = jax.device_put(
            (
                _pad_chunk_np(val_data.encoded_hero_u16[off:end], mb),
                _pad_chunk_np(val_data.worlds_all_u8[off:end], mb),
                wv_pad,
            ),
            sharding,
        )
        phys_d = (
            jax.device_put(_pad_chunk_np(val_data.world_phys_u32[off:end], mb), sharding)
            if val_data.world_phys_u32 is not None
            else None
        )
        off_d = (
            jax.device_put(_pad_chunk_np(val_data.score_offset_f32[off:end], mb), sharding)
            if val_data.score_offset_f32 is not None
            else None
        )
        sl_mask_d = (
            jax.device_put(_pad_chunk_np(val_data.shortlist_mask_u32[off:end], mb), sharding)
            if val_data.shortlist_mask_u32 is not None
            else None
        )
        if sl_mask_d is not None:
            m_d = eval_jit(params, enc_d, w_d, wv_d, phys_d, off_d, sl_mask_d)
        elif off_d is not None:
            m_d = eval_jit(params, enc_d, w_d, wv_d, phys_d, off_d)
        else:
            m_d = eval_jit(params, enc_d, w_d, wv_d, phys_d)
        m_h = {k: float(v) for k, v in jax.device_get(m_d).items()}
        act = m_h["active_rows"]
        if act > 0.0:
            tot_active += act
            sums["val_nce_loss"] += m_h["nce_loss"] * act
            sums["val_top1"] += m_h["top1"] * act
            sums["val_top5"] += m_h["top5"] * act
            sums["val_top16"] += m_h["top16"] * act
            sums["val_mean_true_rank"] += m_h["mean_true_rank"] * act
            sums["val_ess_frac"] += m_h["ess_frac"] * act
            sums["val_dup_neg_frac"] += m_h["dup_neg_frac"] * act
            if "loss_event" in m_h and "loss_within" in m_h:
                has_grouped_metrics = True
                grouped_sums["val_loss_event"] += m_h["loss_event"] * act
                grouped_sums["val_loss_within"] += m_h["loss_within"] * act
                if "grouped_loss" in m_h:
                    grouped_sums["val_grouped_loss"] += m_h["grouped_loss"] * act
        sums["val_score_std"] += m_h["score_std"]
        n_chunks += 1

    inv_act = 1.0 / max(tot_active, 1.0)
    inv_ch = 1.0 / max(float(n_chunks), 1.0)
    out = {
        "val_nce_loss": sums["val_nce_loss"] * inv_act,
        "val_top1": sums["val_top1"] * inv_act,
        "val_top5": sums["val_top5"] * inv_act,
        "val_top16": sums["val_top16"] * inv_act,
        "val_mean_true_rank": sums["val_mean_true_rank"] * inv_act,
        "val_ess_frac": sums["val_ess_frac"] * inv_act,
        "val_dup_neg_frac": sums["val_dup_neg_frac"] * inv_act,
        "val_score_std": sums["val_score_std"] * inv_ch,
        "val_active_roots": tot_active,
    }
    if has_grouped_metrics:
        out["val_loss_event"] = grouped_sums["val_loss_event"] * inv_act
        out["val_loss_within"] = grouped_sums["val_loss_within"] * inv_act
        out["val_grouped_loss"] = grouped_sums["val_grouped_loss"] * inv_act
    return out


def _init_clearml_task(args: argparse.Namespace, meta_cfg: dict[str, Any]) -> Any | None:
    if not bool(args.clearml_log):
        return None
    if "CLEARML_CONFIG_FILE" not in os.environ:
        default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
        if default_conf.exists():
            os.environ["CLEARML_CONFIG_FILE"] = str(default_conf)
    try:
        from clearml import Task
    except ImportError:
        print(
            "[train_infonce] WARN: clearml not installed; skipping --clearml-log",
            file=sys.stderr,
        )
        return None
    tags = [t.strip() for t in str(args.clearml_tags).split(",") if t.strip()]
    use_phys_meta = bool(meta_cfg.get("use_physics_feats", False))
    phys_tag = "_phys" if use_phys_meta else ""
    task_name = str(args.clearml_name).strip() or (
        f"v722_infonce_{meta_cfg['arch']}{phys_tag}_k{args.k_neg}_do{args.dropout:.2f}_s{args.seed}"
    )
    try:
        task = Task.init(
            project_name=str(args.clearml_project),
            task_name=task_name,
            tags=tags,
            reuse_last_task_id=False,
            auto_connect_frameworks=False,
            auto_resource_monitoring=False,
        )
        wv_meta = int(meta_cfg.get("wire_version", WIRE_VERSION_V72))
        max_ev_meta = int(
            meta_cfg.get(
                "max_events",
                default_max_events_for_wire(wv_meta),
            )
        )
        ct_meta = bool(meta_cfg.get("constructive_tenpai", False))
        pmode_meta = str(meta_cfg.get("proposal_mode", "constructive" if ct_meta else "legacy"))
        som_meta = str(meta_cfg.get("score_offset_mode", "none"))
        ts_meta = bool(meta_cfg.get("truth_slot_ensemble", False))
        ev_w_meta = float(meta_cfg.get("event_loss_weight", 1.0))
        wi_w_meta = float(meta_cfg.get("within_loss_weight", 1.0))
        task.set_comment(
            f"Path C1 InfoNCE World-Plausibility Rescorer ({meta_cfg['rescorer_params']:,} params, "
            f"wire_version={wv_meta}, max_events={max_ev_meta}, "
            f"use_physics_feats={use_phys_meta}, proposal_mode={pmode_meta}, "
            f"truth_slot_ensemble={ts_meta}, score_offset_mode={som_meta}, "
            f"exclude_dup_neg=false, "
            f"event_loss_weight={ev_w_meta:.3f}, within_loss_weight={wi_w_meta:.3f}, "
            f"constructive_tenpai={ct_meta}, "
            f"dropout={args.dropout:.2f}, K_neg={args.k_neg}, val_K_prop={args.val_k_prop}, "
            f"b2_pos_weight={float(meta_cfg['b2_pos_weight']):.2f}, "
            f"b2_logit_bias={meta_cfg['b2_logit_bias']:.4f}, "
            f"git_sha={meta_cfg['git_sha']}). Frozen actor={args.actor_ckpt}, "
            f"opp_ckpts={args.opp_ckpts or 'selfplay_only'}."
        )
        task.connect(meta_cfg, name="RunConfig")
        task.set_user_properties(
            git_sha=str(meta_cfg["git_sha"]),
            arch=str(meta_cfg["arch"]),
            wire_version=str(wv_meta),
            max_events=str(max_ev_meta),
            use_physics_feats=str(use_phys_meta),
            proposal_mode=pmode_meta,
            truth_slot_ensemble=str(ts_meta),
            score_offset_mode=som_meta,
            exclude_dup_neg="false",
            event_loss_weight=f"{ev_w_meta:.6f}",
            within_loss_weight=f"{wi_w_meta:.6f}",
            constructive_tenpai=str(ct_meta),
            rescorer_params=str(meta_cfg["rescorer_params"]),
            dropout=f"{float(args.dropout):.3f}",
            k_neg=str(args.k_neg),
            val_k_prop=str(args.val_k_prop),
            b2_logit_bias=f"{float(meta_cfg['b2_logit_bias']):.6f}",
            seed=str(args.seed),
            val_seed=str(args.val_seed),
        )
        return task
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[train_infonce] WARN: ClearML init failed: {exc}", file=sys.stderr)
        return None


def _log_clearml_scalars(task: Any | None, step: int, row: dict[str, Any]) -> None:
    if task is None:
        return
    try:
        logger = task.get_logger()
        logger.report_scalar("InfoNCE/Loss_NCE", "train", float(row["nce_loss"]), step)
        if "loss_event" in row:
            logger.report_scalar("InfoNCE/Loss_Event", "train", float(row["loss_event"]), step)
        if "loss_within" in row:
            logger.report_scalar("InfoNCE/Loss_Within", "train", float(row["loss_within"]), step)
        if "grouped_loss" in row:
            logger.report_scalar("InfoNCE/Loss_Grouped", "train", float(row["grouped_loss"]), step)
        logger.report_scalar("InfoNCE/Top1_Acc", "train", float(row["top1"]), step)
        logger.report_scalar("InfoNCE/Top5_Acc", "train", float(row["top5"]), step)
        logger.report_scalar("InfoNCE/Mean_True_Rank", "train", float(row["mean_true_rank"]), step)
        logger.report_scalar("InfoNCE/ESS_Frac", "train", float(row["ess_frac"]), step)
        logger.report_scalar("InfoNCE/LR", "lr", float(row["lr"]), step)
        logger.report_scalar("InfoNCE/Grad_Norm", "grad_norm", float(row["grad_norm"]), step)
        if "truth_slot_b0_frac" in row:
            logger.report_scalar(
                "InfoNCE/TruthSlot_Replace_Frac", "b0_ord", float(row["truth_slot_b0_frac"]), step
            )
            logger.report_scalar(
                "InfoNCE/TruthSlot_Replace_Frac", "b1_ron", float(row["truth_slot_b1_frac"]), step
            )
            logger.report_scalar(
                "InfoNCE/TruthSlot_Replace_Frac", "b2_hv", float(row["truth_slot_b2_frac"]), step
            )
        if "n_true_invalid_dropped" in row:
            logger.report_scalar(
                "InfoNCE/TrueInvalid_Dropped",
                "train",
                float(row["n_true_invalid_dropped"]),
                step,
            )
        if "val_nce_loss" in row:
            logger.report_scalar(
                "InfoNCE/Val_Loss_NCE_K192", "val", float(row["val_nce_loss"]), step
            )
            if "val_loss_event" in row:
                logger.report_scalar(
                    "InfoNCE/Val_Loss_Event_K192", "val", float(row["val_loss_event"]), step
                )
            if "val_loss_within" in row:
                logger.report_scalar(
                    "InfoNCE/Val_Loss_Within_K192", "val", float(row["val_loss_within"]), step
                )
            if "val_grouped_loss" in row:
                logger.report_scalar(
                    "InfoNCE/Val_Loss_Grouped_K192", "val", float(row["val_grouped_loss"]), step
                )
            logger.report_scalar("InfoNCE/Val_Top1_K192", "val", float(row["val_top1"]), step)
            logger.report_scalar("InfoNCE/Val_Top5_K192", "val", float(row["val_top5"]), step)
            logger.report_scalar("InfoNCE/Val_Top16_K192", "val", float(row["val_top16"]), step)
            logger.report_scalar(
                "InfoNCE/Val_Mean_True_Rank_K192", "val", float(row["val_mean_true_rank"]), step
            )
            logger.report_scalar(
                "InfoNCE/Val_ESS_Frac_K192", "val", float(row["val_ess_frac"]), step
            )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[train_infonce] WARN: ClearML scalar log failed: {exc}", file=sys.stderr)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Path C1 3M dropout=0.2 InfoNCE World-Plausibility Rescorer Trainer on TPU v6e-1."
        )
    )
    ap.add_argument("--actor-ckpt", required=True, help="Frozen Hero actor.eval_ema.safetensors.")
    ap.add_argument("--tables-dir", "--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument(
        "--opp-ckpts",
        default="",
        help=(
            "Optional comma-separated diverse opponent checkpoints "
            "(e.g. S2B_v2,Kagashi_v2,Dama-Sniper_v2,Ananta_v2)."
        ),
    )
    ap.add_argument("--out-ckpt", required=True, help="Output infonce_rescorer.safetensors path.")
    ap.add_argument(
        "--out-dir", default="", help="Optional logs/metrics dir (default: out-ckpt parent)."
    )
    ap.add_argument(
        "--arch",
        default="auto",
        choices=(
            "21m",
            "14m",
            "14m_rec",
            "18m",
            "27m",
            "54m",
            "fast12m",
            "5m",
            "5m_clean",
            "5m_rec",
            "5m_loop222",
            "w384_loop220",
            "5m_d8",
            "6m",
            "4m",
            "4m_nogru",
            "auto",
        ),
    )
    ap.add_argument(
        "--wire-version",
        type=int,
        default=WIRE_VERSION_V72,
        choices=(WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8),
        help="Observation/wire version (6=v7.2, 7=v7.3, 8=v6_ext16).",
    )
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=768)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument(
        "--use-physics-feats",
        action="store_true",
        default=False,
        help=(
            "Enable Rank #1 SWAR Mahjong physics features (can_win_34, legal_ron_34, "
            "shanten/tenpai/furiten/wait_live/has_ron_yaku/dora_plus_red) in the 128-wide "
            "per-seat descriptor (opt-in; default False preserves legacy checkpoints)."
        ),
    )
    ap.add_argument(
        "--constructive-tenpai",
        action="store_true",
        default=False,
        help=(
            "Enable constructive-tenpai proposal sampling (`constructive_tenpai=True`) in "
            "`sample_conserved_worlds_b1_b2_batch` so training proposals match constructive-"
            "tenpai search proposals (`q_train == q_test`)."
        ),
    )
    ap.add_argument(
        "--proposal-mode",
        choices=("", "legacy", "constructive", "joint_dfa_lpl", "defensive_mis"),
        default="",
        help=(
            "Proposal sampler mode (`''` falls back to 'constructive' when "
            "--constructive-tenpai is set else 'legacy'; 'joint_dfa_lpl' uses "
            "L_PL-calibrated Scarcity 3-Seat Joint DFA proposals (with exact symmetric "
            "log_w_base offset under 'scarcity_seq', or zero-burn-in reversible-path "
            "Besag-Clifford IMH under 'besag_clifford_imh'); 'defensive_mis' uses "
            "Report #6 3-branch Defensive MIS proposals with exact symmetric "
            "log_w_mis score offset)."
        ),
    )
    ap.add_argument(
        "--lpl-calib-json",
        type=str,
        default="",
        help=(
            "Optional L_PL calibration JSON path (flat schema or probe_joint_dfa_lpl.py "
            "output) used when --proposal-mode is joint_dfa_lpl or defensive_mis."
        ),
    )
    ap.add_argument(
        "--joint-dfa-mode",
        choices=("scarcity_imh", "scarcity_seq", "besag_clifford_imh"),
        default="scarcity_imh",
        help="Sampling mode for --proposal-mode=joint_dfa_lpl (default: scarcity_imh).",
    )
    ap.add_argument(
        "--truth-slot-ensemble",
        action="store_true",
        default=False,
        help=(
            "Enable Radford Neal's Truth-Slot Conditional Ensemble (Report #7 §3.2) "
            "for --proposal-mode=defensive_mis: samples an N = 1 + K_neg ensemble "
            "(e.g. 43/10/11 for N=64), places H* into one compatible slot by exact "
            "proposal responsibility, drops that slot, and keeps the full N-slot "
            "mixture log_w_mis offset (default False for backward compatibility)."
        ),
    )
    ap.add_argument(
        "--event-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Telescoping grouped legal-Ron identity class loss weight (Report #6 §10.1, "
            "Lean Theorem #110; default 1.0 with --within-loss-weight=1.0 preserves exact "
            "ordinary InfoNCE)."
        ),
    )
    ap.add_argument(
        "--within-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Telescoping within-legal-Ron-class world ranking loss weight (Report #6 §10.1, "
            "Lean Theorem #110; default 1.0 with --event-loss-weight=1.0 preserves exact "
            "ordinary InfoNCE)."
        ),
    )
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--k-neg", type=int, default=63, help="Proposed negatives per training root.")
    ap.add_argument(
        "--val-k-prop",
        type=int,
        default=192,
        help="Total validation candidate budget K_prop (1 true + K_prop-1 negatives).",
    )
    ap.add_argument(
        "--b2-pos-weight",
        type=float,
        default=None,
        help=(
            "Training b2_pos_weight (default: resolved from actor checkpoint metadata, "
            "falling back to 4.0 for BCE or 1.0 for NWM)."
        ),
    )
    ap.add_argument(
        "--b2-logit-bias",
        type=float,
        default=None,
        help="Optional explicit b2_logit_bias override (default: -ln(b2_pos_weight)).",
    )
    ap.add_argument(
        "--defensive-frac",
        type=float,
        default=0.0,
        help=(
            "Fraction of proposed negatives drawn from the defensive tail mixture "
            "(default 0.0 to match deployment q_test where defensive_count=0; opt-in for ablations)."
        ),
    )
    ap.add_argument("--defensive-temp", type=float, default=1.35)
    ap.add_argument(
        "--min-live-wall",
        type=int,
        default=0,
        help=(
            "Minimum live_wall tiles remaining for InfoNCE root eligibility "
            "(default 0 so lw in 0..3 endgame turns are covered)."
        ),
    )
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--roots-per-gen", type=int, default=1024)
    ap.add_argument("--ring-capacity", type=int, default=32768)
    ap.add_argument("--mb-roots", type=int, default=64)
    ap.add_argument("--updates-per-gen", type=int, default=32)
    ap.add_argument("--encode-chunk-size", type=int, default=256)
    ap.add_argument("--batch-per-cohort", type=int, default=512)
    ap.add_argument("--num-cohorts", type=int, default=2)
    ap.add_argument("--num-threads", type=int, default=0)
    ap.add_argument("--mixed-table-frac", type=float, default=0.75)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr", type=float, default=3.0e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-gens", type=int, default=10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-beta", type=float, default=0.99)
    ap.add_argument("--temp-explore", type=float, default=0.15)
    ap.add_argument("--temp-explore-frac", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=450000)
    ap.add_argument("--val-seed", type=int, default=460000)
    ap.add_argument("--val-roots", type=int, default=1024)
    ap.add_argument("--val-mb", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument(
        "--use-tier2-pallas",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Tier-2 Pallas kernels for frozen Actor rollouts/encoding.",
    )
    ap.add_argument("--clearml-log", action="store_true")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-tags", default="v7.2.2,tpu,infonce,path_c1,belief_rescorer")
    return ap


def run_infonce_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Path C1 3M `dropout=0.2` InfoNCE World-Plausibility Rescorer training."""
    if int(args.seed) in FORBIDDEN_EVAL_SEEDS or int(args.val_seed) in FORBIDDEN_EVAL_SEEDS:
        raise ValueError(
            f"Seeds 81000/91000 are reserved for canonical eval; got seed={args.seed}, "
            f"val_seed={args.val_seed}"
        )
    if int(args.seed) == int(args.val_seed):
        raise ValueError(f"Training seed and validation seed must differ (both {args.seed})")
    if int(args.k_neg) < 1 or int(args.val_k_prop) < 2:
        raise ValueError(
            f"Require k_neg >= 1 and val_k_prop >= 2, got k_neg={args.k_neg}, "
            f"val_k_prop={args.val_k_prop}"
        )

    wire_version = int(getattr(args, "wire_version", WIRE_VERSION_V72))
    if wire_version not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
        raise ValueError(
            f"Unsupported wire_version={wire_version}; expected "
            f"{WIRE_VERSION_V72}, {WIRE_VERSION_V73}, or {WIRE_VERSION_V8}"
        )
    max_events = default_max_events_for_wire(wire_version)
    min_live_wall = int(getattr(args, "min_live_wall", 0))
    if min_live_wall < 0:
        raise ValueError(f"min_live_wall must be >= 0, got {min_live_wall}")

    actor_meta = dict(load_safetensors_metadata(args.actor_ckpt))
    b2_is_nwm = is_nwm_b2_meta(actor_meta)
    if b2_is_nwm:
        b2_pos_weight = 1.0
        b2_logit_bias = 0.0
    else:
        if args.b2_pos_weight is not None:
            b2_pos_weight = float(args.b2_pos_weight)
        else:
            raw_pw = actor_meta.get("b2_pos_weight")
            b2_pos_weight = float(raw_pw) if raw_pw is not None else 4.0
        b2_logit_bias = resolve_b2_logit_bias(b2_pos_weight, args.b2_logit_bias)
    mext = _import_mahcu_tpu_ext()
    out_ckpt = Path(args.out_ckpt)
    out_dir = Path(args.out_dir) if str(args.out_dir).strip() else out_ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "infonce_metrics.jsonl"

    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform != "tpu"
    use_tier2 = (not is_cpu) if args.use_tier2_pallas is None else bool(args.use_tier2_pallas)
    if is_cpu:
        use_tier2 = False
    tpu_info = detect_tpu_kernel_config("tier2" if use_tier2 else "xla")
    actor_cfg = resolve_model_cfg_from_ckpt(
        args.actor_ckpt, args.arch, is_priv_qcritic=False, wire_version=None
    )
    if int(actor_cfg.wire_version) != wire_version:
        raise ValueError(
            f"Actor checkpoint {args.actor_ckpt!r} has wire_version={int(actor_cfg.wire_version)}, "
            f"but --wire-version={wire_version} was passed; "
            f"pass --wire-version {int(actor_cfg.wire_version)}."
        )
    actor_arch = actor_cfg.preset
    _, rollout_ops = make_kernel_ops(
        tpu_info.backend, directed_graph_bias=actor_cfg.directed_graph_bias
    )
    opp_ops_by_dir: dict[bool, dict[str, Any]] = {bool(actor_cfg.directed_graph_bias): rollout_ops}
    base_actor_host = load_safetensors_params(args.actor_ckpt, actor_cfg)
    actor_packer = _make_rollout_packer(actor_cfg, rollout_ops)
    frozen_actor_dev = _pack_model_for_rollout(base_actor_host, actor_packer, sharding)

    use_physics_feats = bool(getattr(args, "use_physics_feats", False))
    event_loss_weight = float(getattr(args, "event_loss_weight", 1.0))
    within_loss_weight = float(getattr(args, "within_loss_weight", 1.0))
    if (
        (not math.isfinite(event_loss_weight))
        or (not math.isfinite(within_loss_weight))
        or event_loss_weight < 0.0
        or within_loss_weight < 0.0
        or (event_loss_weight + within_loss_weight) <= 0.0
    ):
        raise ValueError(
            "event_loss_weight and within_loss_weight must be finite, >= 0, with positive sum; "
            f"got ({event_loss_weight!r}, {within_loss_weight!r})"
        )
    use_telescoping = (event_loss_weight != 1.0) or (within_loss_weight != 1.0)
    raw_proposal_mode = str(getattr(args, "proposal_mode", "") or "").strip().lower()
    constructive_flag = bool(getattr(args, "constructive_tenpai", False))
    if not raw_proposal_mode:
        proposal_mode = "constructive" if constructive_flag else "legacy"
    else:
        if raw_proposal_mode not in ("legacy", "constructive", "joint_dfa_lpl", "defensive_mis"):
            raise ValueError(f"Unsupported proposal_mode={raw_proposal_mode!r}")
        proposal_mode = raw_proposal_mode
    is_defensive_mis = proposal_mode == "defensive_mis"
    truth_slot_ensemble = bool(getattr(args, "truth_slot_ensemble", False))
    if truth_slot_ensemble and not is_defensive_mis:
        raise ValueError(
            "--truth-slot-ensemble requires --proposal-mode=defensive_mis, "
            f"got proposal_mode={proposal_mode!r}"
        )
    constructive_tenpai = proposal_mode == "constructive"
    joint_dfa_mode = (
        str(getattr(args, "joint_dfa_mode", "scarcity_imh") or "scarcity_imh").strip().lower()
    )
    if joint_dfa_mode not in ("scarcity_imh", "scarcity_seq", "besag_clifford_imh"):
        raise ValueError(f"Unsupported joint_dfa_mode={joint_dfa_mode!r}")
    is_bc_imh = proposal_mode == "joint_dfa_lpl" and joint_dfa_mode == "besag_clifford_imh"
    score_offset_mode = resolve_score_offset_mode(proposal_mode, joint_dfa_mode)
    uses_score_offset = score_offset_mode != "none"
    if (uses_score_offset or use_telescoping or is_bc_imh) and float(args.label_smoothing) != 0.0:
        raise ValueError(
            "score_offset (defensive_mis / scarcity_seq), besag_clifford_imh, and telescoping "
            "grouped NCE require --label-smoothing == 0.0, "
            f"got {float(args.label_smoothing)!r}"
        )
    uses_lpl = proposal_mode in ("joint_dfa_lpl", "defensive_mis")
    lpl_calib_json = str(getattr(args, "lpl_calib_json", "") or "").strip()
    lpl_calib: dict[str, Any] | None = _load_lpl_calib_json(lpl_calib_json) if uses_lpl else None
    lpl_alpha_bag: float | None = float(lpl_calib["alpha_bag"]) if lpl_calib is not None else None
    lpl_alpha_tenpai: float | None = (
        float(lpl_calib["alpha_tenpai"]) if lpl_calib is not None else None
    )
    meta_joint_dfa_mode = joint_dfa_mode if proposal_mode == "joint_dfa_lpl" else ""
    meta_lpl_calib_json = lpl_calib_json if uses_lpl else ""
    log_telescoping = hasattr(mext, "compute_world_physics_batch")
    need_world_phys = use_physics_feats or use_telescoping or log_telescoping
    collect_shortlist = is_defensive_mis or use_telescoping or log_telescoping
    store_shortlist_mask = use_telescoping or log_telescoping

    rescorer_cfg = InfoNCERescorerConfig(
        actor_width=actor_cfg.width,
        width=int(args.width),
        depth=int(args.depth),
        heads=int(args.heads),
        ff_dim=int(args.ff_dim),
        dropout=float(args.dropout),
        use_physics_feats=use_physics_feats,
    )

    rng_key = jax.device_put(jax.random.PRNGKey(int(args.seed) ^ 0xC1000001), sharding)
    rng_key, init_key = jax.random.split(rng_key)
    init_params = init_infonce_rescorer_params(rescorer_cfg, init_key)
    rescorer_param_cnt = count_params(init_params)

    params = {k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in init_params.items()}
    ema_params = {
        k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in init_params.items()
    }
    opt_init = init_infonce_opt_state(init_params)
    opt_state = InfoNCEOptState(
        step=jax.device_put(jnp.array(opt_init.step, copy=True), sharding),
        adam_m={
            k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in opt_init.adam_m.items()
        },
        adam_v={
            k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in opt_init.adam_v.items()
        },
    )

    opp_paths = [p.strip() for p in str(args.opp_ckpts or "").split(",") if p.strip()]
    opp_cfgs: list[V72ModelConfig] = []
    opp_inf_list: list[Any] = []
    for op_path in opp_paths:
        o_cfg = resolve_model_cfg_from_ckpt(
            op_path, "auto", is_priv_qcritic=False, wire_version=None
        )
        if (o_cfg.has_tok_ext or o_cfg.has_cand_feat) and int(o_cfg.wire_version) != wire_version:
            raise ValueError(
                f"Opponent checkpoint {op_path!r} requires wire_version={int(o_cfg.wire_version)} "
                f"(has_tok_ext={bool(o_cfg.has_tok_ext)}), "
                f"incompatible with pool --wire-version={wire_version}."
            )
        o_dir = bool(o_cfg.directed_graph_bias)
        if o_dir not in opp_ops_by_dir:
            _, opp_ops_by_dir[o_dir] = make_kernel_ops(tpu_info.backend, directed_graph_bias=o_dir)
        o_ops = opp_ops_by_dir[o_dir]
        o_p = load_safetensors_params(op_path, o_cfg)
        o_pack = _make_rollout_packer(o_cfg, o_ops)
        o_dev = _pack_model_for_rollout(o_p, o_pack, sharding)
        opp_cfgs.append(o_cfg)
        opp_inf_list.append(jax.device_put(pack_eval_infer_params(o_dev, o_cfg), sharding))

    git_sha = get_git_sha()
    meta_cfg = {
        **dict(vars(args)),
        "arch": actor_arch,
        "wire_version": wire_version,
        "max_events": max_events,
        "min_live_wall": min_live_wall,
        "use_physics_feats": use_physics_feats,
        "constructive_tenpai": constructive_tenpai,
        "exclude_dup_neg": False,
        "proposal_mode": proposal_mode,
        "truth_slot_ensemble": truth_slot_ensemble,
        "score_offset_mode": score_offset_mode,
        "joint_dfa_mode": meta_joint_dfa_mode,
        "lpl_calib_json": meta_lpl_calib_json,
        "lpl_alpha_bag": lpl_alpha_bag,
        "lpl_alpha_tenpai": lpl_alpha_tenpai,
        "event_loss_weight": event_loss_weight,
        "within_loss_weight": within_loss_weight,
        "use_telescoping_loss": use_telescoping,
        "rescorer_params": rescorer_param_cnt,
        "b2_is_nwm": b2_is_nwm,
        "b2_pos_weight": b2_pos_weight,
        "b2_logit_bias": b2_logit_bias,
        "defensive_frac": float(args.defensive_frac),
        "defensive_temp": float(args.defensive_temp),
        "backend": tpu_info.backend,
        "chip_name": tpu_info.chip_name,
        "git_sha": git_sha,
        "opp_count": len(opp_paths),
    }
    cml_task = _init_clearml_task(args, meta_cfg)

    bc = int(args.batch_per_cohort)
    num_cohorts = max(1, int(args.num_cohorts))
    sp = _make_belief_pool(
        mext,
        str(args.tables_dir),
        batch_size=max(bc, int(args.encode_chunk_size)),
        num_threads=int(args.num_threads),
        wire_version=wire_version,
    )
    runner = _BeliefRolloutRunner(
        mext=mext,
        actor_cfg=actor_cfg,
        hero_params_dev=frozen_actor_dev,
        opp_cfgs=opp_cfgs,
        opp_inf_list=opp_inf_list,
        rollout_ops=rollout_ops,
        opp_ops_by_dir=opp_ops_by_dir,
        batch_per_cohort=bc,
        mixed_table_frac=float(args.mixed_table_frac) if opp_paths else 0.0,
        temp_explore=float(args.temp_explore),
        temp_explore_frac=float(args.temp_explore_frac),
        sharding=sharding,
        is_cpu=is_cpu,
        b2_is_nwm=b2_is_nwm,
        collect_shortlist=collect_shortlist,
    )

    @jax.jit
    def _encode_hero_chunk_jit(
        f_actor: ParamsDict,
        tok_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
    ) -> jax.Array:
        orig_b = int(tok_u16.shape[0])
        out = forward_model(
            f_actor,
            actor_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_ext_bf16=(
                lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                if tok_ext_u16 is not None
                else None
            ),
            events_u32=ev_u32,
            event_lens=el_i32,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rollout_ops,
        )
        enc_b39 = _unpack_encoded_b39(out.encoded, orig_b).astype(jnp.bfloat16)
        return lax.bitcast_convert_type(enc_b39, jnp.uint16)

    @jax.jit
    def _eval_val_chunk_jit(
        p_eval: ParamsDict,
        enc_u16: jax.Array,
        worlds_u8: jax.Array,
        wv_u8: jax.Array,
        world_phys_u32: jax.Array | None = None,
        score_offset: jax.Array | None = None,
        shortlist_mask_u32: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        enc_bf16 = lax.bitcast_convert_type(enc_u16, jnp.bfloat16)
        phys_for_net = world_phys_u32 if rescorer_cfg.use_physics_feats else None
        sc = score_worlds(
            p_eval,
            rescorer_cfg,
            enc_bf16,
            worlds_u8,
            world_phys_u32=phys_for_net,
            dropout_rate=0.0,
            rng=None,
        )
        dup_neg = detect_duplicate_negatives(worlds_u8)
        if use_telescoping or log_telescoping:
            assert world_phys_u32 is not None
            _, metrics = telescoping_grouped_infonce_loss_and_metrics(
                sc,
                world_phys_u32,
                shortlist_mask_u32=shortlist_mask_u32,
                score_offset=score_offset,
                world_valid=wv_u8 > 0,
                dup_neg_mask=dup_neg,
                event_loss_weight=event_loss_weight,
                within_loss_weight=within_loss_weight,
                exclude_dup_neg=False,
            )
            return metrics
        _, metrics = infonce_loss_and_metrics(
            sc,
            score_offset=score_offset,
            world_valid=wv_u8 > 0,
            dup_neg_mask=dup_neg,
            label_smoothing=0.0,
            exclude_dup_neg=False,
        )
        return metrics

    donate_kw: dict[str, Any] = {"donate_argnums": (0, 1)} if (not is_cpu) else {}

    @functools.partial(jax.jit, **donate_kw)
    def _train_step_jit(
        p: ParamsDict,
        opt: InfoNCEOptState,
        enc_u16: jax.Array,
        worlds_u8: jax.Array,
        wv_u8: jax.Array,
        lr_j: jax.Array,
        drop_rng: jax.Array,
        world_phys_u32: jax.Array | None = None,
        score_offset: jax.Array | None = None,
        shortlist_mask_u32: jax.Array | None = None,
    ) -> tuple[ParamsDict, InfoNCEOptState, dict[str, jax.Array]]:
        enc_bf16 = lax.bitcast_convert_type(enc_u16, jnp.bfloat16)
        if use_telescoping or log_telescoping:
            assert world_phys_u32 is not None
            return telescoping_infonce_train_step(
                p,
                opt,
                rescorer_cfg,
                enc_bf16,
                worlds_u8,
                world_phys_u32,
                shortlist_mask_u32=shortlist_mask_u32,
                score_offset=score_offset,
                world_valid=wv_u8 > 0,
                lr=lr_j,
                rng=drop_rng,
                dropout_rate=float(args.dropout),
                event_loss_weight=event_loss_weight,
                within_loss_weight=within_loss_weight,
                label_smoothing=float(args.label_smoothing),
                exclude_dup_neg=False,
                wd=float(args.wd),
                max_grad_norm=float(args.max_grad_norm),
            )
        return infonce_train_step(
            p,
            opt,
            rescorer_cfg,
            enc_bf16,
            worlds_u8,
            world_phys_u32=world_phys_u32,
            score_offset=score_offset,
            world_valid=wv_u8 > 0,
            lr=lr_j,
            rng=drop_rng,
            dropout_rate=float(args.dropout),
            label_smoothing=float(args.label_smoothing),
            exclude_dup_neg=False,
            wd=float(args.wd),
            max_grad_norm=float(args.max_grad_norm),
        )

    ema_jit = jax.jit(lambda e, p: update_ema(e, p, float(args.ema_beta)))

    lpl_log = (
        f" joint_dfa_mode={joint_dfa_mode} lpl_alpha=({lpl_alpha_bag:.4f},{lpl_alpha_tenpai:.4f})"
        if (
            proposal_mode == "joint_dfa_lpl"
            and lpl_alpha_bag is not None
            and lpl_alpha_tenpai is not None
        )
        else (
            f" lpl_alpha=({lpl_alpha_bag:.4f},{lpl_alpha_tenpai:.4f})"
            if (is_defensive_mis and lpl_alpha_bag is not None and lpl_alpha_tenpai is not None)
            else ""
        )
    )
    tele_log = (
        f" event_w={event_loss_weight:.3f} within_w={within_loss_weight:.3f}"
        if use_telescoping
        else ""
    )
    print(
        f"[train_infonce] arch={actor_arch} wire_v={wire_version} max_ev={max_events} "
        f"use_physics_feats={use_physics_feats} proposal_mode={proposal_mode}{lpl_log}{tele_log} "
        f"truth_slot_ensemble={truth_slot_ensemble} "
        f"score_offset_mode={score_offset_mode} exclude_dup_neg=false "
        f"constructive_tenpai={constructive_tenpai} "
        f"rescorer_params={rescorer_param_cnt:,} "
        f"cfg=(W={rescorer_cfg.width},D={rescorer_cfg.depth},H={rescorer_cfg.heads},"
        f"F={rescorer_cfg.ff_dim},do={rescorer_cfg.dropout:.2f},"
        f"phys={int(rescorer_cfg.use_physics_feats)}) backend={tpu_info.backend} "
        f"device={tpu_info.chip_name} opps={len(opp_paths)} K_neg={args.k_neg} "
        f"val_K_prop={args.val_k_prop} b2_bias={b2_logit_bias:.4f} "
        f"min_live_wall={min_live_wall} seed={args.seed} val_seed={args.val_seed}",
        flush=True,
    )

    # 1. Collect held-out validation roots scored at K_prop (default 192 = 1 true + 191 negatives).
    t_val_c = time.perf_counter()
    val_pool = _make_tpu_pool(
        mext,
        str(args.tables_dir),
        batch_per_cohort=bc,
        num_cohorts=1,
        num_threads=int(args.num_threads),
        seed=int(args.val_seed),
        privq_factorization_a=True,
        wire_version=wire_version,
    )
    val_opp_rot = runner.reset_cohort(
        val_pool, 0, encode_priv=True, skip_compact=True, advance_episode=False
    )
    val_np_rng = np.random.default_rng(int(args.val_seed))
    val_k_neg = int(args.val_k_prop) - 1
    # Warm up val_pool across 80 ticks with fixed per-lane persistent opponent triples (zero mid-kyoku swaps).
    ar_val = np.arange(bc, dtype=np.int32)
    for _ in range(80):
        v_w = val_pool.views(0)
        ch_w, _, _, _, rng_key = runner.step_actions(
            val_pool, 0, v_w, rng_key, explore=False, opp_rotation=val_opp_rot
        )
        acts_w = np.ascontiguousarray(v_w["cand_action_id_bk"][ar_val, ch_w], dtype=np.int32)
        val_pool.step_and_encode(0, acts_w, encode_priv=False, auto_reset=True, skip_compact=True)

    v_aux: dict[str, Any] = {}
    v_enc, v_w, v_wv, v_tf, v_phys, rng_key, _ = collect_infonce_roots(
        mext=mext,
        pool=val_pool,
        sp=sp,
        runner=runner,
        encode_chunk_jit=_encode_hero_chunk_jit,
        frozen_actor_dev=frozen_actor_dev,
        sharding=sharding,
        encode_chunk_size=int(args.encode_chunk_size),
        target_roots=int(args.val_roots),
        k_neg=val_k_neg,
        defensive_temp=float(args.defensive_temp),
        defensive_frac=float(args.defensive_frac),
        b2_logit_bias=b2_logit_bias,
        np_rng=val_np_rng,
        rng_key=rng_key,
        explore=False,
        num_cohorts=1,
        batch_per_cohort=bc,
        seed_salt=int(args.val_seed) ^ 0x56414C92,
        wire_version=wire_version,
        use_physics_feats=need_world_phys,
        min_live_wall=min_live_wall,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
        return_shortlist_mask=store_shortlist_mask,
        truth_slot_ensemble=truth_slot_ensemble,
        out_aux=v_aux,
    )
    val_data = InfoNCEValDataset(
        encoded_hero_u16=v_enc,
        worlds_all_u8=v_w,
        world_valid_u8=v_wv,
        tact_flags_u8=v_tf,
        world_phys_u32=v_phys,
        score_offset_f32=v_aux.get("score_offset_f32"),
        shortlist_mask_u32=v_aux.get("shortlist_mask_u32"),
    )
    val_ts_counts_arr = v_aux.get("truth_slot_branch_counts")
    val_ts_fracs_arr = v_aux.get("truth_slot_branch_fracs")
    val_true_invalid_dropped = int(v_aux.get("n_true_invalid_dropped") or 0)
    val_ts_str = (
        f" ts_replace=({float(val_ts_fracs_arr[0]):.3f},"
        f"{float(val_ts_fracs_arr[1]):.3f},{float(val_ts_fracs_arr[2]):.3f})"
        if (truth_slot_ensemble and val_ts_fracs_arr is not None)
        else ""
    )
    print(
        f"[train_infonce] held-out val ready: roots={v_enc.shape[0]:,} K_prop={args.val_k_prop} "
        f"opp_rii={float(np.mean((v_tf & TACT_BIT_OPP_RIICHI) != 0)):.2f} "
        f"opp_meld={float(np.mean((v_tf & TACT_BIT_OPP_MELD) != 0)):.2f} "
        f"late_w={float(np.mean((v_tf & TACT_BIT_LATE_WALL) != 0)):.2f} "
        f"t1sh={float(np.mean((v_tf & TACT_BIT_HERO_TENPAI_1SH) != 0)):.2f}"
        f"{val_ts_str} "
        f"({time.perf_counter() - t_val_c:.1f}s)",
        flush=True,
    )

    val_before = evaluate_infonce_val(
        ema_params,
        val_data,
        eval_jit=_eval_val_chunk_jit,
        val_mb=int(args.val_mb),
        sharding=sharding,
    )
    before_tele = (
        f" ev={val_before['val_loss_event']:.4f} wi={val_before['val_loss_within']:.4f}"
        if "val_loss_event" in val_before
        else ""
    )
    print(
        f"[train_infonce] BEFORE (K_prop={args.val_k_prop}): "
        f"val_nce={val_before['val_nce_loss']:.4f}{before_tele} top1={val_before['val_top1']:.4f} "
        f"top5={val_before['val_top5']:.4f} top16={val_before['val_top16']:.4f} "
        f"mean_rank={val_before['val_mean_true_rank']:.2f} "
        f"ess_frac={val_before['val_ess_frac']:.4f}",
        flush=True,
    )

    # 2. Initialize training pool + ring buffer (strictly synchronized single-thread pool access).
    train_pool = _make_tpu_pool(
        mext,
        str(args.tables_dir),
        batch_per_cohort=bc,
        num_cohorts=num_cohorts,
        num_threads=int(args.num_threads),
        seed=int(args.seed),
        privq_factorization_a=True,
        wire_version=wire_version,
    )
    for c in range(num_cohorts):
        runner.reset_cohort(
            train_pool, c, encode_priv=True, skip_compact=True, advance_episode=False
        )

    k_all_train = 1 + int(args.k_neg)
    ring = InfoNCERingBuffer(
        int(args.ring_capacity),
        actor_cfg.width,
        k_all_train,
        use_physics_feats=need_world_phys,
        store_score_offset=uses_score_offset,
        store_shortlist_mask=store_shortlist_mask,
    )
    np_rng = np.random.default_rng(int(args.seed))

    preempt = {"requested": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        preempt["requested"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    tick_total = 0
    roots_collected_total = 0
    prime_roots = min(
        int(args.ring_capacity), max(int(args.mb_roots) * 8, int(args.roots_per_gen) * 4)
    )
    t_prime = time.perf_counter()
    p_aux: dict[str, Any] = {}
    p_enc, p_w, p_wv, p_tf, p_phys, rng_key, p_ticks = collect_infonce_roots(
        mext=mext,
        pool=train_pool,
        sp=sp,
        runner=runner,
        encode_chunk_jit=_encode_hero_chunk_jit,
        frozen_actor_dev=frozen_actor_dev,
        sharding=sharding,
        encode_chunk_size=int(args.encode_chunk_size),
        target_roots=prime_roots,
        k_neg=int(args.k_neg),
        defensive_temp=float(args.defensive_temp),
        defensive_frac=float(args.defensive_frac),
        b2_logit_bias=b2_logit_bias,
        np_rng=np_rng,
        rng_key=rng_key,
        explore=True,
        num_cohorts=num_cohorts,
        batch_per_cohort=bc,
        seed_salt=int(args.seed) ^ 0x5052494D,
        tick_offset=tick_total,
        wire_version=wire_version,
        use_physics_feats=need_world_phys,
        min_live_wall=min_live_wall,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
        return_shortlist_mask=store_shortlist_mask,
        truth_slot_ensemble=truth_slot_ensemble,
        out_aux=p_aux,
    )
    train_ts_branch_counts = np.zeros((3,), dtype=np.int64)
    train_true_invalid_dropped = int(p_aux.get("n_true_invalid_dropped") or 0)
    p_ts_cnt = p_aux.get("truth_slot_branch_counts")
    if truth_slot_ensemble and p_ts_cnt is not None:
        train_ts_branch_counts += np.asarray(p_ts_cnt, dtype=np.int64)
    ring.append_batch(
        p_enc,
        p_w,
        p_wv,
        p_tf,
        p_phys,
        score_offset_f32=p_aux.get("score_offset_f32"),
        shortlist_mask_u32=p_aux.get("shortlist_mask_u32"),
    )
    tick_total += p_ticks
    roots_collected_total += int(p_enc.shape[0])
    print(
        f"[train_infonce] ring primed: size={ring.size:,} ticks={p_ticks} "
        f"({time.perf_counter() - t_prime:.1f}s)",
        flush=True,
    )

    mb_roots = int(args.mb_roots)
    updates_per_gen = max(1, int(args.updates_per_gen))
    total_updates = max(1, int(args.gens) * updates_per_gen)
    warmup_updates = max(0, int(args.warmup_gens) * updates_per_gen)

    best_val_nce = float(val_before["val_nce_loss"])
    best_params_host = params_to_numpy_f32(ema_params)
    best_val_metrics = dict(val_before)
    best_gen = 0
    global_step = 0
    gens_completed = 0
    t_train_start = time.perf_counter()

    for gen in range(1, int(args.gens) + 1):
        if preempt["requested"]:
            break
        t_gen = time.perf_counter()

        # Refresh ring buffer with fresh tactical roots + freshly sampled K_neg negatives.
        g_aux: dict[str, Any] = {}
        g_enc, g_w, g_wv, g_tf, g_phys, rng_key, g_ticks = collect_infonce_roots(
            mext=mext,
            pool=train_pool,
            sp=sp,
            runner=runner,
            encode_chunk_jit=_encode_hero_chunk_jit,
            frozen_actor_dev=frozen_actor_dev,
            sharding=sharding,
            encode_chunk_size=int(args.encode_chunk_size),
            target_roots=int(args.roots_per_gen),
            k_neg=int(args.k_neg),
            defensive_temp=float(args.defensive_temp),
            defensive_frac=float(args.defensive_frac),
            b2_logit_bias=b2_logit_bias,
            np_rng=np_rng,
            rng_key=rng_key,
            explore=True,
            num_cohorts=num_cohorts,
            batch_per_cohort=bc,
            seed_salt=(int(args.seed) ^ (gen * 0xD1B54A32D192ED03)) & ((1 << 64) - 1),
            tick_offset=tick_total,
            wire_version=wire_version,
            use_physics_feats=need_world_phys,
            min_live_wall=min_live_wall,
            constructive_tenpai=constructive_tenpai,
            b2_is_nwm=b2_is_nwm,
            proposal_mode=proposal_mode,
            lpl_calib=lpl_calib,
            joint_dfa_mode=joint_dfa_mode,
            return_shortlist_mask=store_shortlist_mask,
            truth_slot_ensemble=truth_slot_ensemble,
            out_aux=g_aux,
        )
        g_ts_cnt = g_aux.get("truth_slot_branch_counts")
        g_ts_frac = g_aux.get("truth_slot_branch_fracs")
        g_true_invalid_dropped = int(g_aux.get("n_true_invalid_dropped") or 0)
        train_true_invalid_dropped += g_true_invalid_dropped
        if truth_slot_ensemble and g_ts_cnt is not None:
            train_ts_branch_counts += np.asarray(g_ts_cnt, dtype=np.int64)
        ring.append_batch(
            g_enc,
            g_w,
            g_wv,
            g_tf,
            g_phys,
            score_offset_f32=g_aux.get("score_offset_f32"),
            shortlist_mask_u32=g_aux.get("shortlist_mask_u32"),
        )
        tick_total += g_ticks
        roots_collected_total += int(g_enc.shape[0])

        aux_acc: dict[str, float] = {
            "nce_loss": 0.0,
            "top1": 0.0,
            "top5": 0.0,
            "top16": 0.0,
            "mean_true_rank": 0.0,
            "ess_frac": 0.0,
            "dup_neg_frac": 0.0,
            "score_std": 0.0,
            "grad_norm": 0.0,
        }
        if use_telescoping or log_telescoping:
            aux_acc["loss_event"] = 0.0
            aux_acc["loss_within"] = 0.0
            aux_acc["grouped_loss"] = 0.0
        nf_cnt = 0
        lr_val = float(args.lr)
        for _ in range(updates_per_gen):
            global_step += 1
            lr_val = cosine_lr(
                global_step,
                total_steps=total_updates,
                warmup_steps=warmup_updates,
                peak_lr=float(args.lr),
                min_lr=float(args.min_lr),
            )
            mb_np = ring.sample_batch(np_rng, mb_roots)
            if need_world_phys:
                mb_phys = mb_np["world_phys_u32"]
                if mb_phys is None:
                    raise RuntimeError("Missing world_phys_u32 in ring batch")
                enc_d, w_d, wv_d, phys_d, lr_d = jax.device_put(
                    (
                        mb_np["encoded_hero_u16"],
                        mb_np["worlds_all_u8"],
                        mb_np["world_valid_u8"],
                        mb_phys,
                        jnp.float32(lr_val),
                    ),
                    sharding,
                )
            else:
                enc_d, w_d, wv_d, lr_d = jax.device_put(
                    (
                        mb_np["encoded_hero_u16"],
                        mb_np["worlds_all_u8"],
                        mb_np["world_valid_u8"],
                        jnp.float32(lr_val),
                    ),
                    sharding,
                )
                phys_d = None
            mb_off = mb_np.get("score_offset_f32")
            off_d = jax.device_put(mb_off, sharding) if mb_off is not None else None
            mb_sl_m = mb_np.get("shortlist_mask_u32")
            sl_m_d = jax.device_put(mb_sl_m, sharding) if mb_sl_m is not None else None
            rng_key, drop_key = jax.random.split(rng_key)
            params, opt_state, aux_d = _train_step_jit(
                params, opt_state, enc_d, w_d, wv_d, lr_d, drop_key, phys_d, off_d, sl_m_d
            )
            aux_h = {k: float(v) for k, v in jax.device_get(aux_d).items()}
            if aux_h["nonfinite"] > 0.5:
                nf_cnt += 1
            else:
                ema_params = ema_jit(ema_params, params)
            for k in aux_acc:
                aux_acc[k] += aux_h[k]

        inv_u = 1.0 / float(max(1, updates_per_gen))
        for k in aux_acc:
            aux_acc[k] *= inv_u

        gen_wall = max(time.perf_counter() - t_gen, 1.0e-6)
        elapsed = max(time.perf_counter() - t_train_start, 1.0e-6)
        gens_completed = gen

        row: dict[str, Any] = {
            "gen": gen,
            "step": global_step,
            "roots_collected": roots_collected_total,
            "ring_size": ring.size,
            "lr": lr_val,
            **aux_acc,
            "nonfinite": nf_cnt,
            "gen_wall_s": gen_wall,
            "elapsed_s": elapsed,
        }
        if truth_slot_ensemble and g_ts_frac is not None and g_ts_cnt is not None:
            row["truth_slot_b0_frac"] = float(g_ts_frac[0])
            row["truth_slot_b1_frac"] = float(g_ts_frac[1])
            row["truth_slot_b2_frac"] = float(g_ts_frac[2])
            row["truth_slot_branch_counts"] = [int(x) for x in g_ts_cnt.tolist()]
        if g_true_invalid_dropped > 0 or uses_score_offset or is_bc_imh:
            row["n_true_invalid_dropped"] = g_true_invalid_dropped

        do_val = (int(args.eval_every) > 0 and gen % int(args.eval_every) == 0) or gen in (
            1,
            int(args.gens),
        )
        if do_val:
            val_m = evaluate_infonce_val(
                ema_params,
                val_data,
                eval_jit=_eval_val_chunk_jit,
                val_mb=int(args.val_mb),
                sharding=sharding,
            )
            row.update(val_m)
            if val_m["val_nce_loss"] < best_val_nce:
                best_val_nce = val_m["val_nce_loss"]
                best_params_host = params_to_numpy_f32(ema_params)
                best_val_metrics = dict(val_m)
                best_gen = gen

        _append_jsonl(metrics_path, row, fsync=(gen == int(args.gens)))
        _log_clearml_scalars(cml_task, gen, row)

        if gen in (1, int(args.gens)) or gen % 10 == 0 or do_val:
            val_tele = (
                f" ev={row['val_loss_event']:.4f} wi={row['val_loss_within']:.4f}"
                if "val_loss_event" in row
                else ""
            )
            val_str = (
                f" | val_nce={row['val_nce_loss']:.4f}{val_tele} top1={row['val_top1']:.3f} "
                f"top5={row['val_top5']:.3f} top16={row['val_top16']:.3f} "
                f"rank={row['val_mean_true_rank']:.1f} ess={row['val_ess_frac']:.3f}"
                if "val_nce_loss" in row
                else ""
            )
            tr_tele = (
                f" ev={aux_acc['loss_event']:.4f} wi={aux_acc['loss_within']:.4f}"
                if "loss_event" in aux_acc
                else ""
            )
            ts_str = (
                f" ts=({row['truth_slot_b0_frac']:.3f},{row['truth_slot_b1_frac']:.3f},"
                f"{row['truth_slot_b2_frac']:.3f})"
                if "truth_slot_b0_frac" in row
                else ""
            )
            print(
                f"[train_infonce] gen={gen:3d}/{args.gens} roots={roots_collected_total:,} "
                f"lr={lr_val:.2e} nce={aux_acc['nce_loss']:.4f}{tr_tele} "
                f"top1={aux_acc['top1']:.3f} "
                f"rank={aux_acc['mean_true_rank']:.1f} ess={aux_acc['ess_frac']:.3f} "
                f"dup={aux_acc['dup_neg_frac']:.3f}{ts_str} gn={aux_acc['grad_norm']:.3f} "
                f"nf={nf_cnt} ({gen_wall:.1f}s){val_str}",
                flush=True,
            )

    val_after = evaluate_infonce_val(
        ema_params,
        val_data,
        eval_jit=_eval_val_chunk_jit,
        val_mb=int(args.val_mb),
        sharding=sharding,
    )
    if val_after["val_nce_loss"] <= best_val_nce:
        best_params_host = params_to_numpy_f32(ema_params)
        best_val_metrics = dict(val_after)
        best_gen = gens_completed

    selected_jax = {
        k: jnp.asarray(np.ascontiguousarray(v, dtype=np.float32), dtype=jnp.float32)
        for k, v in best_params_host.items()
    }
    train_ts_tot = int(np.sum(train_ts_branch_counts))
    train_ts_fracs = (
        (train_ts_branch_counts.astype(np.float64) / float(train_ts_tot)).tolist()
        if train_ts_tot > 0
        else [0.0, 0.0, 0.0]
    )
    ckpt_meta: dict[str, str] = {
        "actor_ckpt": str(args.actor_ckpt),
        "actor_arch": actor_arch,
        "wire_version": str(wire_version),
        "max_events": str(max_events),
        "opp_ckpts": str(args.opp_ckpts or ""),
        "b2_pos_weight": f"{b2_pos_weight:.4f}",
        "b2_logit_bias": f"{b2_logit_bias:.8f}",
        "b2_is_nwm": "true" if b2_is_nwm else "false",
        "exclude_dup_neg": "false",
        "proposal_mode": proposal_mode,
        "truth_slot_ensemble": "true" if truth_slot_ensemble else "false",
        "score_offset_mode": score_offset_mode,
        "joint_dfa_mode": meta_joint_dfa_mode,
        "lpl_calib_json": meta_lpl_calib_json,
        "lpl_alpha_bag": (f"{lpl_alpha_bag:.6f}" if lpl_alpha_bag is not None else ""),
        "lpl_alpha_tenpai": (f"{lpl_alpha_tenpai:.6f}" if lpl_alpha_tenpai is not None else ""),
        "event_loss_weight": f"{event_loss_weight:.6f}",
        "within_loss_weight": f"{within_loss_weight:.6f}",
        "defensive_frac": f"{float(args.defensive_frac):.6f}",
        "defensive_temp": f"{float(args.defensive_temp):.6f}",
        "k_neg": str(args.k_neg),
        "val_k_prop": str(args.val_k_prop),
        "min_live_wall": str(min_live_wall),
        "label_smoothing": f"{float(args.label_smoothing):.4f}",
        "best_gen": str(best_gen),
        "gens_completed": str(gens_completed),
        "roots_collected": str(roots_collected_total),
        "val_nce_loss": f"{best_val_metrics['val_nce_loss']:.6f}",
        "val_top1": f"{best_val_metrics['val_top1']:.6f}",
        "val_top5": f"{best_val_metrics['val_top5']:.6f}",
        "val_top16": f"{best_val_metrics['val_top16']:.6f}",
        "val_mean_true_rank": f"{best_val_metrics['val_mean_true_rank']:.4f}",
        "val_ess_frac": f"{best_val_metrics['val_ess_frac']:.6f}",
        "seed": str(args.seed),
        "val_seed": str(args.val_seed),
    }
    if truth_slot_ensemble:
        ckpt_meta["truth_slot_train_branch_counts"] = ",".join(
            str(int(x)) for x in train_ts_branch_counts.tolist()
        )
        ckpt_meta["truth_slot_train_branch_fracs"] = ",".join(f"{x:.6f}" for x in train_ts_fracs)
    save_infonce_rescorer(
        out_ckpt,
        selected_jax,
        rescorer_cfg,
        meta=ckpt_meta,
        wire_version=wire_version,
        constructive_tenpai=constructive_tenpai,
        safebayes_residual_eta=0.0,
        exclude_dup_neg=False,
        score_offset_mode=score_offset_mode,
    )

    summary = {
        "out_ckpt": str(out_ckpt),
        "arch": actor_arch,
        "wire_version": wire_version,
        "max_events": max_events,
        "use_physics_feats": use_physics_feats,
        "constructive_tenpai": constructive_tenpai,
        "exclude_dup_neg": False,
        "proposal_mode": proposal_mode,
        "truth_slot_ensemble": truth_slot_ensemble,
        "score_offset_mode": score_offset_mode,
        "joint_dfa_mode": meta_joint_dfa_mode,
        "lpl_calib_json": meta_lpl_calib_json,
        "lpl_alpha_bag": lpl_alpha_bag,
        "lpl_alpha_tenpai": lpl_alpha_tenpai,
        "event_loss_weight": event_loss_weight,
        "within_loss_weight": within_loss_weight,
        "rescorer_params": rescorer_param_cnt,
        "b2_is_nwm": b2_is_nwm,
        "b2_pos_weight": b2_pos_weight,
        "b2_logit_bias": b2_logit_bias,
        "defensive_frac": float(args.defensive_frac),
        "defensive_temp": float(args.defensive_temp),
        "best_gen": best_gen,
        "gens_completed": gens_completed,
        "roots_collected": roots_collected_total,
        "val_true_invalid_dropped": val_true_invalid_dropped,
        "train_true_invalid_dropped": train_true_invalid_dropped,
        "val_before": val_before,
        "val_best": best_val_metrics,
        "val_final": val_after,
        "git_sha": git_sha,
        "config": dict(vars(args)),
    }
    if truth_slot_ensemble:
        summary["truth_slot_train_branch_counts"] = [
            int(x) for x in train_ts_branch_counts.tolist()
        ]
        summary["truth_slot_train_branch_fracs"] = train_ts_fracs
        if val_ts_counts_arr is not None and val_ts_fracs_arr is not None:
            summary["truth_slot_val_branch_counts"] = [int(x) for x in val_ts_counts_arr.tolist()]
            summary["truth_slot_val_branch_fracs"] = [float(x) for x in val_ts_fracs_arr.tolist()]
    summary_path = out_dir / "infonce_summary.json"
    _write_json_atomic(summary_path, summary)

    if cml_task is not None:
        try:
            cml_task.upload_artifact("infonce_summary", str(summary_path))
            cml_task.close()
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[train_infonce] WARN: ClearML close failed: {exc}", file=sys.stderr)

    print(
        f"[train_infonce] saved InfoNCE rescorer -> {out_ckpt} "
        f"(best_gen={best_gen}, val_nce={best_val_metrics['val_nce_loss']:.4f}, "
        f"top1={best_val_metrics['val_top1']:.4f}, top5={best_val_metrics['val_top5']:.4f}, "
        f"top16={best_val_metrics['val_top16']:.4f}, "
        f"mean_rank={best_val_metrics['val_mean_true_rank']:.2f}, "
        f"ess_frac={best_val_metrics['val_ess_frac']:.4f})",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_ckpt = Path(args.out_ckpt)
    out_dir = Path(args.out_dir) if str(args.out_dir).strip() else out_ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 1
    try:
        run_infonce_training(args)
        exit_code = 0
    finally:
        (out_dir / "train.exitcode").write_text(f"{exit_code}\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
