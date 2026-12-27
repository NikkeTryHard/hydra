"""Path C1 3M `dropout=0.2` InfoNCE World-Plausibility Rescorer Trainer on TPU v6e-1 (~25-30 min).

Trains `InfoNCERescorerConfig(actor_width=512, width=256, depth=2, heads=4, ff_dim=768,
dropout=0.2)` over real mid-kyoku roots (oversampling opp Riichi, 1+ opp melds, late wall
`lw <= 20`, and Hero tenpai/1-shanten) from diverse mixed-opponent tables:
- Extracts ground-truth `w_true [G, 1, 4, 37]` via `_mahcu_tpu_ext.extract_true_worlds_batch`.
- Proposes `K_neg` (default `63`) conserved valid negatives via
  `sample_conserved_worlds_b1_b2_batch` (`b2_logit_bias = -ln(b2_pos_weight)`,
  `enable_non_riichi_shanten_match=True`, yaku-valid SWAR refiner).
- Masks any negative identical to `w_true` from the InfoNCE denominator and minimizes
  label-smoothed (`0.02`) InfoNCE cross-entropy (`target=0`, `dropout=0.2`, AdamW
  `lr=3e-4`, `wd=0.01`, cosine LR).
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
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.infonce_rescorer import (
    InfoNCEOptState,
    InfoNCERescorerConfig,
    detect_duplicate_negatives,
    infonce_loss_and_metrics,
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
    _repo_root = str(Path(__file__).resolve().parents[2])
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
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch proposal sampling (`joint_dfa_lpl` or `sample_conserved_worlds_b1_b2_batch`)."""
    pmode = str(proposal_mode or "").strip().lower()
    if pmode not in ("", "legacy", "constructive", "joint_dfa_lpl"):
        raise ValueError(f"Unsupported proposal_mode={pmode!r}")
    b1_c = np.ascontiguousarray(b1_probs, dtype=np.float32)
    b2_c = np.ascontiguousarray(b2_wait_probs, dtype=np.float32)
    gb_c = np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
    eff_bias = 0.0 if bool(b2_is_nwm) else float(b2_logit_bias)
    if pmode == "joint_dfa_lpl":
        jmode = str(joint_dfa_mode or "scarcity_imh").strip().lower()
        if jmode not in ("scarcity_imh", "scarcity_seq"):
            raise ValueError(f"Unsupported joint_dfa_mode={jmode!r}")
        calib = _load_lpl_calib_json("") if lpl_calib is None else lpl_calib
        alpha_bag = float(calib.get("alpha_bag", _DEFAULT_LPL_ALPHA_BAG))
        alpha_tenpai = float(calib.get("alpha_tenpai", _DEFAULT_LPL_ALPHA_TENPAI))
        beta_bag_34 = _parse_optional_beta34(calib.get("beta_bag_34"), "beta_bag_34")
        beta_tenpai_34 = _parse_optional_beta34(calib.get("beta_tenpai_34"), "beta_tenpai_34")
        sw = mext.sample_joint_dfa_worlds_batch(
            sp,
            state_bytes_list,
            b1_c,
            b2_c,
            K=int(k_worlds),
            seed=int(seed) & ((1 << 64) - 1),
            genbutsu_3x34=gb_c,
            b2_logit_bias=eff_bias,
            b2_is_nwm=bool(b2_is_nwm),
            alpha_bag=alpha_bag,
            alpha_tenpai=alpha_tenpai,
            beta_bag_34=beta_bag_34,
            beta_tenpai_34=beta_tenpai_34,
            mode=jmode,
            burn_in=8,
            n_chains=16,
            delta=0.25,
            non_riichi_genbutsu=True,
        )
        return (
            np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8),
            np.ascontiguousarray(sw["world_valid"], dtype=np.uint8),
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
    )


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
    if resolved_arch == "tiny":
        wv = WIRE_VERSION_V72 if wire_version is None else int(wire_version)
        return V72ModelConfig.from_preset("tiny", is_priv_qcritic=is_priv_qcritic, wire_version=wv)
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
    is_v73 = wv >= WIRE_VERSION_V73
    max_ev = MAX_EVENTS_V73 if is_v73 else MAX_EVENTS_V72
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
                jnp.zeros((0, SEQ_LEN, TOK_EXT_COLS_V73), dtype=jnp.uint16) if is_v73 else None
            )
            cand_feat_k = (
                jnp.zeros((0, 32, CAND_FEAT_COLS_V73), dtype=jnp.uint16) if is_v73 else None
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
        if is_v73:
            s_te = _flat_slice_start(slices, f"{pfx}_tok_ext")
            tok_ext_k = lax.bitcast_convert_type(
                flat_u32[s_te : s_te + (b_k * SEQ_LEN * TOK_EXT_COLS_V73) // 2], jnp.uint16
            ).reshape(b_k, SEQ_LEN, TOK_EXT_COLS_V73)
            s_cf = _flat_slice_start(slices, f"{pfx}_cand_feat")
            cand_feat_k = lax.bitcast_convert_type(
                flat_u32[s_cf : s_cf + (b_k * 32 * CAND_FEAT_COLS_V73) // 2], jnp.uint16
            ).reshape(b_k, 32, CAND_FEAT_COLS_V73)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out.append((tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k))
    return tuple(out)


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
            if (tok_ext_o is not None and o_cfg.is_v73_wire)
            else None
        ),
        events_u32=ev_o,
        event_lens=el_o,
        desc_bk=desc_o,
        cand_feat_bf16=(
            lax.bitcast_convert_type(cand_feat_o, jnp.bfloat16)
            if (cand_feat_o is not None and o_cfg.is_v73_wire)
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
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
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
            return ch, b1_p, b2_p, next_key

        self._selfplay_jit = _selfplay_jit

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

        @functools.partial(jax.jit, static_argnames=("explore",))
        def _mixed_flat4_jit(
            h_params: ParamsDict,
            opp_infs: tuple[Any, ...],
            flat_u32: jax.Array,
            rng_key: jax.Array,
            *,
            explore: bool,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            tuple[jax.Array, ...],
            jax.Array,
        ]:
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
                    if (tok_ext_u16 is not None and o_cfg.is_v73_wire)
                    else None
                ),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=desc_bk,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if (cand_feat_u16 is not None and o_cfg.is_v73_wire)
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
        is_v73 = self.wire_version >= WIRE_VERSION_V73
        raw: tuple[Any, ...] = (
            view["tok_pub_pad128_u16"],
            view["events_u32"],
            view["event_lens"],
            view["desc_bk"],
            view["legal_counts"],
        )
        if is_v73:
            raw = (*raw, view["tok_ext_u16"], view["cand_feat_u16"])
        if self.is_cpu:
            raw = tuple(np.array(x, copy=True) for x in raw)
        if is_v73:
            tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d = jax.device_put(
                raw, self.sharding
            )
            return tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d
        tok_d, ev_d, el_d, db_d, lc_d = jax.device_put(raw, self.sharding)
        return tok_d, ev_d, el_d, db_d, lc_d, None, None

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
            ch_d, b1_d, b2_d, rng_key = self._selfplay_jit(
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
            ch_h_d, b1_d, b2_d, opp_chs0_d, rng_key = mixed_fn(
                self.hero_params, o_infs0, flat0_d, rng_key, explore=explore
            )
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
            return (
                chosen_local,
                hero_gids,
                np.ascontiguousarray(np.asarray(b1_h[:c0], dtype=np.float32)[collect_mask]),
                np.ascontiguousarray(np.asarray(b2_h[:c0], dtype=np.float32)[collect_mask]),
                rng_key,
            )

        tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d = self._put_full_view(view)
        ch_h_d, b1_d, b2_d, rng_key = self._selfplay_jit(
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
    ) -> None:
        cap = max(1, int(capacity))
        self.capacity = cap
        self.actor_width = int(actor_width)
        self.k_all = int(k_all)
        self.use_physics_feats = bool(use_physics_feats)
        self.store_score_offset = bool(store_score_offset)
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

    def append_batch(
        self,
        encoded_hero_u16: np.ndarray,
        worlds_all_u8: np.ndarray,
        world_valid_u8: np.ndarray,
        tact_flags_u8: np.ndarray,
        world_phys_u32: np.ndarray | None = None,
        score_offset_f32: np.ndarray | None = None,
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
    use_physics_feats: bool = False,
    constructive_tenpai: bool = False,
    b2_is_nwm: bool = False,
    proposal_mode: str = "",
    lpl_calib: dict[str, Any] | None = None,
    joint_dfa_mode: str = "scarcity_imh",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract `w_true`, propose `K_neg` valid negatives, and run frozen Actor encode."""
    g_n = len(sb_list)
    if g_n == 0:
        raise ValueError("Empty root chunk")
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

    tw = mext.extract_true_worlds_batch(sb_list)
    w_true = np.ascontiguousarray(tw["worlds_4x37"], dtype=np.uint8)  # [G, 1, 4, 37]
    wv_true = np.ascontiguousarray(tw["world_valid"], dtype=np.uint8)  # [G, 1]

    gb_arr = extract_genbutsu_np(tok_arr)
    def_cnt = resolve_defensive_count(k_neg, defensive_frac)
    w_neg, wv_neg = sample_worlds_batch_b1b2(
        mext,
        sp,
        sb_list,
        b1_probs=b1_arr,
        b2_wait_probs=b2_arr,
        genbutsu_3x34=gb_arr,
        k_worlds=k_neg,
        seed=seed,
        defensive_temp=defensive_temp,
        defensive_count=def_cnt,
        b2_logit_bias=b2_logit_bias,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
    )

    worlds_all = np.concatenate([w_true, w_neg], axis=1)  # [G, 1 + K_neg, 4, 37]
    world_valid = np.concatenate([wv_true, wv_neg], axis=1)  # [G, 1 + K_neg]

    # Keep only roots where w_true is valid and at least 1 non-duplicate negative is valid.
    is_dup = np.all(w_neg == w_true, axis=(-2, -1))
    valid_nondup_neg = np.sum((wv_neg > 0) & (~is_dup), axis=-1)
    keep = (wv_true[:, 0] > 0) & (valid_nondup_neg >= 1)
    if not bool(np.any(keep)):
        return (
            np.zeros((0, SEQ_LEN, 1), dtype=np.uint16),
            np.zeros((0, 1 + k_neg, 4, 37), dtype=np.uint8),
            np.zeros((0, 1 + k_neg), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, 1 + k_neg, 3, 4), dtype=np.uint32) if use_physics_feats else None,
        )

    keep_idx = np.flatnonzero(keep)
    worlds_keep = np.ascontiguousarray(worlds_all[keep_idx], dtype=np.uint8)
    wv_keep = np.ascontiguousarray(world_valid[keep_idx], dtype=np.uint8)
    phys_keep: np.ndarray | None = None
    if use_physics_feats:
        states_keep = [sb_list[int(i)] for i in keep_idx.tolist()]
        phys_keep = _extract_world_physics_batch_np(mext, sp, states_keep, worlds_keep, wv_keep)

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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, jax.Array, int]:
    """Synchronously collect `target_roots` mid-kyoku roots with tactical oversampling."""
    is_v73 = int(wire_version) >= WIRE_VERSION_V73
    tok_buf: list[np.ndarray] = []
    tok_ext_buf: list[np.ndarray] = []
    ev_buf: list[np.ndarray] = []
    el_buf: list[int] = []
    sb_buf: list[bytes] = []
    b1_buf: list[np.ndarray] = []
    b2_buf: list[np.ndarray] = []
    tf_buf: list[int] = []

    enc_out: list[np.ndarray] = []
    w_out: list[np.ndarray] = []
    wv_out: list[np.ndarray] = []
    tf_out: list[np.ndarray] = []
    phys_out: list[np.ndarray] = []
    collected = 0
    ticks = 0
    ar_bc = np.arange(int(batch_per_cohort), dtype=np.int32)
    chunk_flush = max(64, int(encode_chunk_size))

    def _flush(flush_seed: int) -> None:
        nonlocal collected
        if not sb_buf:
            return
        e_c, w_c, wv_c, tf_c, phys_c = _finalize_root_chunk(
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
            tok_ext_list=(tok_ext_buf if is_v73 else None),
            use_physics_feats=use_physics_feats,
            constructive_tenpai=constructive_tenpai,
            b2_is_nwm=b2_is_nwm,
            proposal_mode=proposal_mode,
            lpl_calib=lpl_calib,
            joint_dfa_mode=joint_dfa_mode,
        )
        tok_buf.clear()
        tok_ext_buf.clear()
        ev_buf.clear()
        el_buf.clear()
        sb_buf.clear()
        b1_buf.clear()
        b2_buf.clear()
        tf_buf.clear()
        if e_c.shape[0] > 0:
            enc_out.append(e_c)
            w_out.append(w_c)
            wv_out.append(wv_c)
            tf_out.append(tf_c)
            if use_physics_feats:
                assert phys_c is not None
                phys_out.append(phys_c)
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
                        if is_v73:
                            tok_ext_buf.append(
                                np.array(view["tok_ext_u16"][g], dtype=np.uint16, copy=True)
                            )
                        ev_buf.append(np.array(view["events_u32"][g], dtype=np.uint32, copy=True))
                        el_buf.append(int(view["event_lens"][g]))
                        sb_buf.append(pool.get_state_bytes(c, g))
                        b1_buf.append(np.array(b1_h[pos_h], dtype=np.float32, copy=True))
                        b2_buf.append(np.array(b2_h[pos_h], dtype=np.float32, copy=True))
                        tf_buf.append(int(t_flags[loc_i]))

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
    n_chunks = 0
    for off in range(0, n_val, mb):
        end = min(n_val, off + mb)
        n_c = end - off
        wv_pad = _pad_chunk_np(val_data.world_valid_u8[off:end], mb).copy()
        if n_c < mb:
            # Zero-mask padded rows so they contribute 0.0 to active-row sums!
            wv_pad[n_c:, :] = 0
        if val_data.score_offset_f32 is not None:
            off_pad = _pad_chunk_np(val_data.score_offset_f32[off:end], mb)
            if val_data.world_phys_u32 is not None:
                enc_d, w_d, wv_d, phys_d, off_d = jax.device_put(
                    (
                        _pad_chunk_np(val_data.encoded_hero_u16[off:end], mb),
                        _pad_chunk_np(val_data.worlds_all_u8[off:end], mb),
                        wv_pad,
                        _pad_chunk_np(val_data.world_phys_u32[off:end], mb),
                        off_pad,
                    ),
                    sharding,
                )
                m_d = eval_jit(params, enc_d, w_d, wv_d, phys_d, off_d)
            else:
                enc_d, w_d, wv_d, off_d = jax.device_put(
                    (
                        _pad_chunk_np(val_data.encoded_hero_u16[off:end], mb),
                        _pad_chunk_np(val_data.worlds_all_u8[off:end], mb),
                        wv_pad,
                        off_pad,
                    ),
                    sharding,
                )
                m_d = eval_jit(params, enc_d, w_d, wv_d, None, off_d)
        elif val_data.world_phys_u32 is not None:
            enc_d, w_d, wv_d, phys_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.encoded_hero_u16[off:end], mb),
                    _pad_chunk_np(val_data.worlds_all_u8[off:end], mb),
                    wv_pad,
                    _pad_chunk_np(val_data.world_phys_u32[off:end], mb),
                ),
                sharding,
            )
            m_d = eval_jit(params, enc_d, w_d, wv_d, phys_d)
        else:
            enc_d, w_d, wv_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.encoded_hero_u16[off:end], mb),
                    _pad_chunk_np(val_data.worlds_all_u8[off:end], mb),
                    wv_pad,
                ),
                sharding,
            )
            m_d = eval_jit(params, enc_d, w_d, wv_d, None)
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
        sums["val_score_std"] += m_h["score_std"]
        n_chunks += 1

    inv_act = 1.0 / max(tot_active, 1.0)
    inv_ch = 1.0 / max(float(n_chunks), 1.0)
    return {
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
                MAX_EVENTS_V73 if wv_meta >= WIRE_VERSION_V73 else MAX_EVENTS_V72,
            )
        )
        ct_meta = bool(meta_cfg.get("constructive_tenpai", False))
        pmode_meta = str(meta_cfg.get("proposal_mode", "constructive" if ct_meta else "legacy"))
        task.set_comment(
            f"Path C1 InfoNCE World-Plausibility Rescorer ({meta_cfg['rescorer_params']:,} params, "
            f"wire_version={wv_meta}, max_events={max_ev_meta}, "
            f"use_physics_feats={use_phys_meta}, proposal_mode={pmode_meta}, "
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
        logger.report_scalar("InfoNCE/Top1_Acc", "train", float(row["top1"]), step)
        logger.report_scalar("InfoNCE/Top5_Acc", "train", float(row["top5"]), step)
        logger.report_scalar("InfoNCE/Mean_True_Rank", "train", float(row["mean_true_rank"]), step)
        logger.report_scalar("InfoNCE/ESS_Frac", "train", float(row["ess_frac"]), step)
        logger.report_scalar("InfoNCE/LR", "lr", float(row["lr"]), step)
        logger.report_scalar("InfoNCE/Grad_Norm", "grad_norm", float(row["grad_norm"]), step)
        if "val_nce_loss" in row:
            logger.report_scalar(
                "InfoNCE/Val_Loss_NCE_K192", "val", float(row["val_nce_loss"]), step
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
        choices=(WIRE_VERSION_V72, WIRE_VERSION_V73),
        help="Observation/wire version (6=v7.2, 7=v7.3).",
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
        choices=("", "legacy", "constructive", "joint_dfa_lpl"),
        default="",
        help=(
            "Proposal sampler mode (`''` falls back to 'constructive' when "
            "--constructive-tenpai is set else 'legacy'; 'joint_dfa_lpl' uses "
            "L_PL-calibrated Scarcity 3-Seat Joint DFA proposals)."
        ),
    )
    ap.add_argument(
        "--lpl-calib-json",
        type=str,
        default="",
        help=(
            "Optional L_PL calibration JSON path (flat schema or probe_joint_dfa_lpl.py "
            "output) used when --proposal-mode=joint_dfa_lpl."
        ),
    )
    ap.add_argument(
        "--joint-dfa-mode",
        choices=("scarcity_imh", "scarcity_seq"),
        default="scarcity_imh",
        help="Sampling mode for --proposal-mode=joint_dfa_lpl (default: scarcity_imh).",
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
    if wire_version not in (WIRE_VERSION_V72, WIRE_VERSION_V73):
        raise ValueError(
            f"Unsupported wire_version={wire_version}; expected "
            f"{WIRE_VERSION_V72} or {WIRE_VERSION_V73}"
        )
    max_events = MAX_EVENTS_V73 if wire_version >= WIRE_VERSION_V73 else MAX_EVENTS_V72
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
        args.actor_ckpt, args.arch, is_priv_qcritic=False, wire_version=wire_version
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
    raw_proposal_mode = str(getattr(args, "proposal_mode", "") or "").strip().lower()
    constructive_flag = bool(getattr(args, "constructive_tenpai", False))
    if not raw_proposal_mode:
        proposal_mode = "constructive" if constructive_flag else "legacy"
    else:
        if raw_proposal_mode not in ("legacy", "constructive", "joint_dfa_lpl"):
            raise ValueError(f"Unsupported proposal_mode={raw_proposal_mode!r}")
        proposal_mode = raw_proposal_mode
    constructive_tenpai = proposal_mode == "constructive"
    joint_dfa_mode = (
        str(getattr(args, "joint_dfa_mode", "scarcity_imh") or "scarcity_imh").strip().lower()
    )
    if joint_dfa_mode not in ("scarcity_imh", "scarcity_seq"):
        raise ValueError(f"Unsupported joint_dfa_mode={joint_dfa_mode!r}")
    lpl_calib_json = str(getattr(args, "lpl_calib_json", "") or "").strip()
    lpl_calib: dict[str, Any] | None = (
        _load_lpl_calib_json(lpl_calib_json) if proposal_mode == "joint_dfa_lpl" else None
    )
    lpl_alpha_bag: float | None = float(lpl_calib["alpha_bag"]) if lpl_calib is not None else None
    lpl_alpha_tenpai: float | None = (
        float(lpl_calib["alpha_tenpai"]) if lpl_calib is not None else None
    )
    meta_joint_dfa_mode = joint_dfa_mode if proposal_mode == "joint_dfa_lpl" else ""
    meta_lpl_calib_json = lpl_calib_json if proposal_mode == "joint_dfa_lpl" else ""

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
            op_path, "auto", is_priv_qcritic=False, wire_version=wire_version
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
        "proposal_mode": proposal_mode,
        "joint_dfa_mode": meta_joint_dfa_mode,
        "lpl_calib_json": meta_lpl_calib_json,
        "lpl_alpha_bag": lpl_alpha_bag,
        "lpl_alpha_tenpai": lpl_alpha_tenpai,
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
    ) -> dict[str, jax.Array]:
        enc_bf16 = lax.bitcast_convert_type(enc_u16, jnp.bfloat16)
        sc = score_worlds(
            p_eval,
            rescorer_cfg,
            enc_bf16,
            worlds_u8,
            world_phys_u32=world_phys_u32,
            dropout_rate=0.0,
            rng=None,
        )
        dup_neg = detect_duplicate_negatives(worlds_u8)
        _, metrics = infonce_loss_and_metrics(
            sc,
            score_offset=score_offset,
            world_valid=wv_u8 > 0,
            dup_neg_mask=dup_neg,
            label_smoothing=0.0,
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
    ) -> tuple[ParamsDict, InfoNCEOptState, dict[str, jax.Array]]:
        enc_bf16 = lax.bitcast_convert_type(enc_u16, jnp.bfloat16)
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
        else ""
    )
    print(
        f"[train_infonce] arch={actor_arch} wire_v={wire_version} max_ev={max_events} "
        f"use_physics_feats={use_physics_feats} proposal_mode={proposal_mode}{lpl_log} "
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
        use_physics_feats=use_physics_feats,
        min_live_wall=min_live_wall,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
    )
    val_data = InfoNCEValDataset(
        encoded_hero_u16=v_enc,
        worlds_all_u8=v_w,
        world_valid_u8=v_wv,
        tact_flags_u8=v_tf,
        world_phys_u32=v_phys,
    )
    print(
        f"[train_infonce] held-out val ready: roots={v_enc.shape[0]:,} K_prop={args.val_k_prop} "
        f"opp_rii={float(np.mean((v_tf & TACT_BIT_OPP_RIICHI) != 0)):.2f} "
        f"opp_meld={float(np.mean((v_tf & TACT_BIT_OPP_MELD) != 0)):.2f} "
        f"late_w={float(np.mean((v_tf & TACT_BIT_LATE_WALL) != 0)):.2f} "
        f"t1sh={float(np.mean((v_tf & TACT_BIT_HERO_TENPAI_1SH) != 0)):.2f} "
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
    print(
        f"[train_infonce] BEFORE (K_prop={args.val_k_prop}): "
        f"val_nce={val_before['val_nce_loss']:.4f} top1={val_before['val_top1']:.4f} "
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
        use_physics_feats=use_physics_feats,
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
        use_physics_feats=use_physics_feats,
        min_live_wall=min_live_wall,
        constructive_tenpai=constructive_tenpai,
        b2_is_nwm=b2_is_nwm,
        proposal_mode=proposal_mode,
        lpl_calib=lpl_calib,
        joint_dfa_mode=joint_dfa_mode,
    )
    ring.append_batch(p_enc, p_w, p_wv, p_tf, p_phys)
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
            use_physics_feats=use_physics_feats,
            min_live_wall=min_live_wall,
            constructive_tenpai=constructive_tenpai,
            b2_is_nwm=b2_is_nwm,
            proposal_mode=proposal_mode,
            lpl_calib=lpl_calib,
            joint_dfa_mode=joint_dfa_mode,
        )
        ring.append_batch(g_enc, g_w, g_wv, g_tf, g_phys)
        tick_total += g_ticks
        roots_collected_total += int(g_enc.shape[0])

        aux_acc = {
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
            if use_physics_feats:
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
            rng_key, drop_key = jax.random.split(rng_key)
            params, opt_state, aux_d = _train_step_jit(
                params, opt_state, enc_d, w_d, wv_d, lr_d, drop_key, phys_d, off_d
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
            val_str = (
                f" | val_nce={row['val_nce_loss']:.4f} top1={row['val_top1']:.3f} "
                f"top5={row['val_top5']:.3f} top16={row['val_top16']:.3f} "
                f"rank={row['val_mean_true_rank']:.1f} ess={row['val_ess_frac']:.3f}"
                if "val_nce_loss" in row
                else ""
            )
            print(
                f"[train_infonce] gen={gen:3d}/{args.gens} roots={roots_collected_total:,} "
                f"lr={lr_val:.2e} nce={aux_acc['nce_loss']:.4f} top1={aux_acc['top1']:.3f} "
                f"rank={aux_acc['mean_true_rank']:.1f} ess={aux_acc['ess_frac']:.3f} "
                f"dup={aux_acc['dup_neg_frac']:.3f} gn={aux_acc['grad_norm']:.3f} "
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
    save_infonce_rescorer(
        out_ckpt,
        selected_jax,
        rescorer_cfg,
        meta={
            "actor_ckpt": str(args.actor_ckpt),
            "actor_arch": actor_arch,
            "wire_version": str(wire_version),
            "max_events": str(max_events),
            "opp_ckpts": str(args.opp_ckpts or ""),
            "b2_pos_weight": f"{b2_pos_weight:.4f}",
            "b2_logit_bias": f"{b2_logit_bias:.8f}",
            "b2_is_nwm": "true" if b2_is_nwm else "false",
            "proposal_mode": proposal_mode,
            "joint_dfa_mode": meta_joint_dfa_mode,
            "lpl_calib_json": meta_lpl_calib_json,
            "lpl_alpha_bag": (f"{lpl_alpha_bag:.6f}" if lpl_alpha_bag is not None else ""),
            "lpl_alpha_tenpai": (f"{lpl_alpha_tenpai:.6f}" if lpl_alpha_tenpai is not None else ""),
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
        },
        wire_version=wire_version,
        constructive_tenpai=constructive_tenpai,
        safebayes_residual_eta=0.0,
    )

    summary = {
        "out_ckpt": str(out_ckpt),
        "arch": actor_arch,
        "wire_version": wire_version,
        "max_events": max_events,
        "use_physics_feats": use_physics_feats,
        "constructive_tenpai": constructive_tenpai,
        "proposal_mode": proposal_mode,
        "joint_dfa_mode": meta_joint_dfa_mode,
        "lpl_calib_json": meta_lpl_calib_json,
        "lpl_alpha_bag": lpl_alpha_bag,
        "lpl_alpha_tenpai": lpl_alpha_tenpai,
        "rescorer_params": rescorer_param_cnt,
        "b2_is_nwm": b2_is_nwm,
        "b2_pos_weight": b2_pos_weight,
        "b2_logit_bias": b2_logit_bias,
        "defensive_frac": float(args.defensive_frac),
        "defensive_temp": float(args.defensive_temp),
        "best_gen": best_gen,
        "gens_completed": gens_completed,
        "roots_collected": roots_collected_total,
        "val_before": val_before,
        "val_best": best_val_metrics,
        "val_final": val_after,
        "git_sha": git_sha,
        "config": dict(vars(args)),
    }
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
