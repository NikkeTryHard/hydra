"""ReBeL / piKL 30% Belief-World + Analytical L_ron_cf PrivQ-Search Calibration Fine-Tuner.

Fine-tunes a converged Hydra3 v7.2 PrivQCritic checkpoint (`21m` or `14m`) on TPU v6e-1 in
~10-12 minutes so Stage-1 & Stage-2 Design-C search has zero `b1+b2` optimism bias and full
live-Ron sensitivity, with exact hanchan-terminal targets (zero bootstrap leakage), decoupled
L2 anchoring toward the frozen base checkpoint, SimBaV2 unit-sphere projection, and a
mandatory 4-check before/after paired held-out validation gate.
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
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    SCORE_UNIT_PTS,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    detect_tpu_kernel_config,
    infer_model_cfg_from_ckpt,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import (
    ParamsDict,
    _fn_accepts_kwarg,
    edit_scorer_chosen_forward,
    forward_model,
)
from hydra3_tpu.optim import (
    _cautious_adamw_update,
    _simbav2_row_l2_proj,
    param_allows_wd,
    update_ema,
)
from hydra3_tpu.rl_loss import (
    critic_assign4x4_ce_loss,
    hlgauss_ce_loss,
    rank4_soft_ce_loss,
    sample_gumbel_actions_dense_bk,
)
from hydra3_tpu.s3_symmetry import project_s3_equiv_grads, project_s3_equiv_params
from hydra3_tpu.safetensors_io import (
    count_params,
    get_git_sha,
    load_safetensors_params,
    save_safetensors_params,
)
from jax import lax
from safetensors import safe_open as st_safe_open

try:
    from hydra3_v8._runtime import b1_sinkhorn_probs_from_logits
except ImportError:
    _repo_root = str(Path(__file__).resolve().parents[3])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from hydra3_v8._runtime import b1_sinkhorn_probs_from_logits

ACTION_TSUMOGIRI: int = 71
ACTION_RIICHI_DISCARD_FIRST: int = 87
ACTION_RIICHI_TSUMOGIRI: int = 124
RED5_FACES: tuple[int, int, int] = (4, 13, 22)
_RED5_SUIT_BY_FACE: dict[int, int] = {4: 0, 13: 1, 22: 2}

DESC_COL_KIND: int = 1
DESC_COL_PRIMARY_FACE: int = 3
DESC_COL_PRIMARY_RED: int = 4
KIND_DISCARD: int = 1
KIND_TSUMOGIRI: int = 2
KIND_RIICHI_DISCARD: int = 3

_GENBUTSU_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98)
_TOK_MATCH_ROW: int = 38
_TOK_OPP_SEAT_SLICE: slice = slice(35, 38)
_TOK_MATCH_COL_WEST_CONT: int = 97
_TOK_MATCH_COL_MAX_OPP_MELDS: int = 100
_TOK_MATCH_COL_OPP_RIICHI_ANY: int = 102
_TOK_MATCH_COL_OORASU: int = 107
_TOK_SEAT_COL_OPEN_MELDS: int = 93
_TOK_SEAT_COL_RIICHI: int = 94

SLICE_BIT_OPP_MELD: int = 1
SLICE_BIT_OPP_RIICHI: int = 2
SLICE_BIT_SOUTH4: int = 4


def action_id_to_discard_tile_red5(
    action_id: int,
    desc_row: np.ndarray | Sequence[int] | None = None,
) -> tuple[int, bool]:
    """Map MahCu external action ID (+ optional 16-byte desc row) to `(tile_34, is_red5)`.

    Returns `(-1, False)` for non-discard actions (kans, calls, pass, ron, tsumo, etc.).
    """
    aid = int(action_id)
    if 0 <= aid < 34:
        return aid, False
    if 34 <= aid < 37:
        return RED5_FACES[aid - 34], True
    if ACTION_RIICHI_DISCARD_FIRST <= aid < ACTION_RIICHI_TSUMOGIRI:
        t37 = aid - ACTION_RIICHI_DISCARD_FIRST
        if t37 < 34:
            return t37, False
        return RED5_FACES[t37 - 34], True
    if aid in (ACTION_TSUMOGIRI, ACTION_RIICHI_TSUMOGIRI):
        if desc_row is not None and len(desc_row) > DESC_COL_PRIMARY_RED:
            face = int(desc_row[DESC_COL_PRIMARY_FACE])
            is_red = int(desc_row[DESC_COL_PRIMARY_RED]) > 0
            if 0 <= face < 34:
                return face, is_red
        return -1, False
    return -1, False


def compute_stable_rank(mat: np.ndarray | jax.Array) -> float:
    """Compute matrix stable rank `||W||_F^2 / ||W||_2^2` via singular values."""
    arr = np.asarray(jax.device_get(mat) if isinstance(mat, jax.Array) else mat, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        return 0.0
    s = np.linalg.svd(arr, compute_uv=False)
    if s.size == 0 or not math.isfinite(float(s[0])) or float(s[0]) <= 0.0:
        return 0.0
    return float(np.sum(s * s) / (float(s[0]) * float(s[0])))


def solve_exp_tilt_rank4(
    p_base4: jax.Array,
    u_target: jax.Array,
    u4: jax.Array,
    *,
    num_iters: int = 12,
    beta_clip: float = 15.0,
) -> jax.Array:
    """Maximum-entropy exponential tilting: solve `E_{p_base4 * exp(beta * u4)}[u4] = u_target`.

    Uses safeguarded bracketed Newton iterations so convergence is monotone, non-oscillatory,
    strictly unimodal/non-bimodal, and NaN-free across the entire interior of `[min(u4), max(u4)]`.
    """
    p0 = jnp.maximum(p_base4.astype(jnp.float32), jnp.float32(1.0e-4))
    p0 = p0 / jnp.sum(p0, axis=-1, keepdims=True)
    log_p0 = jnp.log(p0)

    u4_f = u4.astype(jnp.float32)
    u_min = jnp.min(u4_f)
    u_max = jnp.max(u4_f)
    u_tgt = jnp.clip(
        u_target.astype(jnp.float32),
        u_min + jnp.float32(1.0e-3),
        u_max - jnp.float32(1.0e-3),
    )

    b_lim = jnp.float32(beta_clip)
    lo = jnp.full_like(u_tgt, -b_lim)
    hi = jnp.full_like(u_tgt, b_lim)
    beta = jnp.zeros_like(u_tgt)
    u_bcast = u4_f.reshape((1,) * (p0.ndim - 1) + (4,))

    for _ in range(int(num_iters)):
        p = jax.nn.softmax(log_p0 + beta[..., None] * u_bcast, axis=-1)
        mu = jnp.sum(p * u_bcast, axis=-1)
        err = mu - u_tgt
        lo = jnp.where(err < jnp.float32(0.0), beta, lo)
        hi = jnp.where(err > jnp.float32(0.0), beta, hi)
        diff = u_bcast - mu[..., None]
        var = jnp.sum(p * diff * diff, axis=-1)
        cand = beta - err / jnp.maximum(var, jnp.float32(1.0e-8))
        in_bracket = (var > jnp.float32(1.0e-8)) & (cand > lo) & (cand < hi)
        mid = jnp.float32(0.5) * (lo + hi)
        next_beta = jnp.where(in_bracket, cand, mid)
        beta = jnp.where(jnp.abs(err) <= jnp.float32(1.0e-7), beta, next_beta)
        beta = jnp.clip(beta, -b_lim, b_lim)

    return jax.nn.softmax(log_p0 + beta[..., None] * u_bcast, axis=-1)


def cosine_gen_lr(
    gen: int,
    *,
    total_gens: int,
    warmup_gens: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup for `1..warmup_gens`, then cosine decay to `min_lr` over `total_gens`."""
    if warmup_gens > 0 and gen <= warmup_gens:
        return float(peak_lr) * (float(max(1, gen)) / float(warmup_gens))
    denom = max(1, int(total_gens) - int(warmup_gens))
    prog = min(1.0, max(0.0, float(gen - warmup_gens) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _tok_to_f32_np(tok: np.ndarray) -> np.ndarray:
    """Decode uint16-bitcast BF16 (or float) public tokens to float32 on host."""
    arr = np.asarray(tok)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def extract_genbutsu_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract strictly public `[B, 3, 34]` bool genbutsu mask from v7.2 public tokens."""
    arr = np.asarray(tok_pub_128)
    sel = _tok_to_f32_np(arr[:, 0:34, _GENBUTSU_COLS])
    hi = sel > 0.5
    return np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2)


def extract_slice_flags_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract `[B]` uint8 public slice bits: bit0=opp_meld, bit1=opp_riichi, bit2=south4."""
    arr = np.asarray(tok_pub_128)
    if arr.shape[0] == 0:
        return np.zeros((0,), dtype=np.uint8)
    m_cols = _tok_to_f32_np(
        arr[
            :,
            _TOK_MATCH_ROW,
            (
                _TOK_MATCH_COL_WEST_CONT,
                _TOK_MATCH_COL_MAX_OPP_MELDS,
                _TOK_MATCH_COL_OPP_RIICHI_ANY,
                _TOK_MATCH_COL_OORASU,
            ),
        ]
    )
    opp_cols = _tok_to_f32_np(
        arr[:, _TOK_OPP_SEAT_SLICE, (_TOK_SEAT_COL_OPEN_MELDS, _TOK_SEAT_COL_RIICHI)]
    )
    has_opp_meld = (m_cols[:, 1] > 0.125) | np.any(opp_cols[:, :, 0] > 0.125, axis=-1)
    has_opp_rii = (m_cols[:, 2] > 0.5) | np.any(opp_cols[:, :, 1] > 0.5, axis=-1)
    is_south4 = (m_cols[:, 3] > 0.5) | (m_cols[:, 0] > 0.5)
    flags = np.zeros((arr.shape[0],), dtype=np.uint8)
    flags |= has_opp_meld.astype(np.uint8) * np.uint8(SLICE_BIT_OPP_MELD)
    flags |= has_opp_rii.astype(np.uint8) * np.uint8(SLICE_BIT_OPP_RIICHI)
    flags |= is_south4.astype(np.uint8) * np.uint8(SLICE_BIT_SOUTH4)
    return flags


def extract_is_south4_jax(tok_pub: jax.Array) -> jax.Array:
    """Extract `[B]` bool South-4/Oorasu/West-continuation mask from public tokens."""
    tok_bf16 = (
        lax.bitcast_convert_type(tok_pub, jnp.bfloat16)
        if tok_pub.dtype == jnp.uint16
        else tok_pub.astype(jnp.bfloat16)
    )
    oorasu = tok_bf16[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_OORASU].astype(jnp.float32) > jnp.float32(
        0.5
    )
    west = tok_bf16[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_WEST_CONT].astype(jnp.float32) > jnp.float32(
        0.5
    )
    return oorasu | west


def compute_belief_sample_probs(
    slice_flags: np.ndarray,
    *,
    belief_mix_frac: float,
    belief_p_riichi: float = 0.60,
    belief_p_hard: float = 0.45,
) -> np.ndarray:
    """Compute per-row belief sampling probabilities prioritizing `opp_riichi`, then `meld|s4`.

    Assigns `p_rii = belief_p_riichi` on `opp_riichi` (`slice_flags & 2 != 0`),
    `p_hard = belief_p_hard` on `(opp_meld | south4)` without `opp_riichi`, and solves `p_quiet`
    on quiet rows (`slice_flags == 0`) so expected batch belief fraction matches `belief_mix_frac`.
    """
    sf = np.asarray(slice_flags, dtype=np.uint8)
    n = int(sf.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    target = float(belief_mix_frac)
    if target <= 0.0:
        return np.zeros((n,), dtype=np.float64)
    if target >= 1.0:
        return np.ones((n,), dtype=np.float64)

    is_rii = (sf & np.uint8(SLICE_BIT_OPP_RIICHI)) != 0
    is_hard = (~is_rii) & (sf != 0)
    is_quiet = sf == 0

    f_rii = float(np.mean(is_rii))
    f_hard = float(np.mean(is_hard))
    f_quiet = float(np.mean(is_quiet))

    p_rii = min(1.0, max(0.0, float(belief_p_riichi)))
    p_hard = min(1.0, max(0.0, float(belief_p_hard)))
    hard_mass = f_rii * p_rii + f_hard * p_hard

    if hard_mass > target and hard_mass > 0.0:
        scale = target / hard_mass
        p_rii *= scale
        p_hard *= scale
        p_quiet = 0.0
    else:
        p_quiet_cap = min(p_rii, p_hard)
        mass_at_cap = hard_mass + f_quiet * p_quiet_cap
        if f_quiet > 0.0 and target <= mass_at_cap:
            p_quiet = max(0.0, (target - hard_mass) / f_quiet)
        else:
            p_quiet = p_quiet_cap if f_quiet > 0.0 else 0.0
            base_mass = hard_mass + f_quiet * p_quiet
            rem_need = target - base_mass
            rem_cap = 1.0 - base_mass
            if rem_cap > 0.0 and rem_need > 0.0:
                alpha = min(1.0, rem_need / rem_cap)
                p_rii = p_rii + alpha * (1.0 - p_rii)
                p_hard = p_hard + alpha * (1.0 - p_hard)
                p_quiet = p_quiet + alpha * (1.0 - p_quiet)

    p_bel = np.full((n,), p_quiet, dtype=np.float64)
    p_bel = np.where(is_hard, p_hard, p_bel)
    p_bel = np.where(is_rii, p_rii, p_bel)
    return np.clip(p_bel, 0.0, 1.0)


def pick_random_safe_nonchosen_from_mask(
    safe_mask_bk: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick one uniform random True slot per row from a `[N, K]` boolean mask."""
    mask = np.asarray(safe_mask_bk, dtype=np.bool_)
    n, k_max = mask.shape
    if n == 0:
        return np.zeros((0,), dtype=np.bool_), np.zeros((0,), dtype=np.int32)
    has_any = np.any(mask, axis=-1)
    scores = np.where(mask, rng.random((n, k_max)), -1.0)
    picked = np.argmax(scores, axis=-1).astype(np.int32)
    return has_any, picked


def find_worst_fatal_ron(
    cand_action_ids: np.ndarray,
    desc_k: np.ndarray,
    lc: int,
    deal_in_prob: np.ndarray,
    ron_util_delta: np.ndarray,
    ron_util_delta_red5: np.ndarray,
) -> tuple[bool, int, float]:
    """Find legal discard with `deal_in_prob[t] > 0.5` and most negative `ron_util_delta`."""
    best_slot = -1
    best_rud = float("inf")
    n_legal = min(int(lc), int(cand_action_ids.shape[0]), int(desc_k.shape[0]))
    for k in range(n_legal):
        tile_34, is_red5 = action_id_to_discard_tile_red5(int(cand_action_ids[k]), desc_k[k])
        if tile_34 < 0:
            continue
        if float(deal_in_prob[tile_34]) <= 0.5:
            continue
        if is_red5 and tile_34 in _RED5_SUIT_BY_FACE:
            rud = float(ron_util_delta_red5[_RED5_SUIT_BY_FACE[tile_34]])
        else:
            rud = float(ron_util_delta[tile_34])
        if rud < best_rud:
            best_rud = rud
            best_slot = k
    if best_slot < 0:
        return False, -1, 0.0
    return True, best_slot, best_rud


def is_action_safe_ron(
    action_id: int,
    desc_row: np.ndarray,
    deal_in_prob: np.ndarray,
) -> bool:
    """Return True if action is non-discard or its discard tile has `deal_in_prob <= 0.5`."""
    tile_34, _ = action_id_to_discard_tile_red5(int(action_id), desc_row)
    if tile_34 < 0:
        return True
    return float(deal_in_prob[tile_34]) <= 0.5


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
        wv = 6 if wire_version is None else int(wire_version)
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


def resolve_defensive_count(k_worlds: int, frac: float) -> int:
    """Resolve defensive world count for `K` worlds with defensive fraction `frac`."""
    k_w = int(k_worlds)
    f = float(frac)
    if k_w < 2 or f <= 0.0:
        return 0
    return max(1, min(k_w - 1, round(k_w * f)))


class CalibOptState(NamedTuple):
    """Clean AdamW optimizer state for PrivQ-Search calibration."""

    step: jax.Array
    adam_m: ParamsDict
    adam_v: ParamsDict


def init_calib_opt_state(params: ParamsDict) -> CalibOptState:
    """Initialize zero FP32 AdamW first/second moments matching `params`."""
    return CalibOptState(
        step=jnp.int32(0),
        adam_m={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()},
        adam_v={k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()},
    )


def _unpack_encoded_b39(enc: jax.Array, orig_b: int) -> jax.Array:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into `[orig_b, 39, W]`."""
    if enc.shape[1] != SEQ_LEN:
        n_use = (orig_b + 2) // 3
        e = enc[:n_use]
        out = jnp.stack([e[:, 0:39, :], e[:, 39:78, :], e[:, 78:117, :]], axis=1).reshape(
            n_use * 3, SEQ_LEN, enc.shape[-1]
        )
        return out if n_use * 3 == orig_b else out[:orig_b]
    return enc


def _as_bf16_opt(arr: jax.Array | None) -> jax.Array | None:
    if arr is None:
        return None
    return (
        lax.bitcast_convert_type(arr, jnp.bfloat16)
        if arr.dtype == jnp.uint16
        else arr.astype(jnp.bfloat16)
    )


def _score_chosen_from_encoded(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array,
    *,
    orig_b: int,
    u4: jax.Array,
    chosen_cand_feat_bf16: jax.Array | None = None,
    kernel_ops: dict[str, Any] | None = None,
    fix_qmse_jacobian: bool = True,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Reuse backbone output (`[B, 39, W]` or tiled `enc_sb [n_sb, 128, W]`) to score 1 action/row."""
    ops = kernel_ops or {}
    chosen_fn = ops.get("edit_scorer_chosen")
    cf_bf = _as_bf16_opt(chosen_cand_feat_bf16)
    chosen_supports_cf = (chosen_fn is not None) and _fn_accepts_kwarg(
        chosen_fn, "chosen_cand_feat_bf16"
    )
    has_v73_sc = (
        ("scorer.w_hero_seat" in params)
        or ("scorer.chi_geom_emb" in params)
        or ("scorer.w_cand_feat" in params)
        or (cf_bf is not None)
    )
    use_chosen_fn = (chosen_fn is not None) and ((not has_v73_sc) or chosen_supports_cf)
    is_sb = (encoded.ndim == 3) and (encoded.shape[1] == 128)
    if is_sb:
        if use_chosen_fn and chosen_fn is not None and _fn_accepts_kwarg(chosen_fn, "enc_sb"):
            kw_f: dict[str, Any] = {}
            if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian"):
                kw_f["fix_qmse_jacobian"] = fix_qmse_jacobian
            if chosen_supports_cf and cf_bf is not None:
                kw_f["chosen_cand_feat_bf16"] = cf_bf
            return chosen_fn(
                params,
                cfg,
                None,
                desc_i8,
                u4=u4,
                emit_regret_head=False,
                enc_sb=encoded,
                orig_B=orig_b,
                **kw_f,
            )
        enc_b39 = _unpack_encoded_b39(encoded, orig_b)
        return edit_scorer_chosen_forward(
            params,
            cfg,
            enc_b39,
            desc_i8,
            chosen_cand_feat_bf16=cf_bf,
            u4=u4,
            emit_regret_head=False,
            fix_qmse_jacobian=fix_qmse_jacobian,
        )
    if use_chosen_fn and chosen_fn is not None:
        kw_f = {}
        if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian"):
            kw_f["fix_qmse_jacobian"] = fix_qmse_jacobian
        if chosen_supports_cf and cf_bf is not None:
            kw_f["chosen_cand_feat_bf16"] = cf_bf
        return chosen_fn(
            params,
            cfg,
            encoded,
            desc_i8,
            u4=u4,
            emit_regret_head=False,
            **kw_f,
        )
    return edit_scorer_chosen_forward(
        params,
        cfg,
        encoded,
        desc_i8,
        chosen_cand_feat_bf16=cf_bf,
        u4=u4,
        emit_regret_head=False,
        fix_qmse_jacobian=fix_qmse_jacobian,
    )


def privq_calib_loss(
    params: ParamsDict,
    cfg: V72ModelConfig,
    batch: dict[str, jax.Array],
    u4: jax.Array,
    *,
    params_base: ParamsDict | None = None,
    ron_cf_weight: float = 0.25,
    safe_anchor_weight: float = 0.15,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Single-backbone PrivQ-Search calibration loss with zero-backbone `L_ron_cf` & `L_safe_anchor`."""
    tok_pub = batch["tok_pub_u16"]
    if tok_pub.dtype == jnp.uint16:
        tok_pub_bf16 = lax.bitcast_convert_type(tok_pub, jnp.bfloat16)
    else:
        tok_pub_bf16 = tok_pub.astype(jnp.bfloat16)
    priv_ext = batch["priv_extra_u16"]
    if priv_ext.dtype == jnp.uint16:
        priv_ext_bf16 = lax.bitcast_convert_type(priv_ext, jnp.bfloat16)
    else:
        priv_ext_bf16 = priv_ext.astype(jnp.bfloat16)

    orig_b = int(tok_pub_bf16.shape[0])
    tok_ext_bf16 = _as_bf16_opt(batch.get("tok_ext_u16"))
    chosen_cf_bf16 = _as_bf16_opt(batch.get("chosen_cand_feat_u16"))
    fatal_cf_bf16 = _as_bf16_opt(batch.get("fatal_cand_feat_u16"))
    safe_cf_bf16 = _as_bf16_opt(batch.get("safe_cand_feat_u16"))
    chosen_desc = batch["chosen_desc_i8"]
    fatal_desc = batch["fatal_desc_i8"]
    has_fatal = batch["has_fatal_ron"].astype(jnp.bool_)
    u_ron_cf = batch["u_ron_cf"].astype(jnp.float32)
    p_base4 = batch["p_base4"].astype(jnp.float32)
    term_rel_rank4 = batch["term_rel_rank4"].astype(jnp.int32)
    term_ret_u = batch["term_ret_u"].astype(jnp.float32)
    hlgauss_tgt = batch["hlgauss_tgt"].astype(jnp.float32)
    hlgauss_mask = batch["hlgauss_mask"].astype(jnp.float32)
    u4_f = u4.astype(jnp.float32)

    out = forward_model(
        params,
        cfg,
        tok_pub_bf16,
        tokens_priv_extra_bf16=priv_ext_bf16,
        tokens_ext_bf16=tok_ext_bf16,
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        chosen_desc_i8=chosen_desc,
        chosen_cand_feat_bf16=chosen_cf_bf16,
        u4=u4_f,
        skip_value_head=False,
        skip_belief_heads=True,
        emit_regret_head=False,
        fix_qmse_jacobian=True,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None
    assert out.q_rank4_logits is not None
    assert out.rank4_logits is not None
    assert out.hlgauss_logits is not None

    q_u_chosen = out.action_logits.astype(jnp.float32)
    q_rk4_chosen = out.q_rank4_logits.astype(jnp.float32)

    # Zero-backbone-cost counterfactual fatal-Ron scorer pass reusing `out.encoded`.
    q_u_fatal, q_rk4_fatal, _ = _score_chosen_from_encoded(
        params,
        cfg,
        out.encoded,
        fatal_desc,
        orig_b=orig_b,
        u4=u4_f,
        chosen_cand_feat_bf16=fatal_cf_bf16,
        kernel_ops=kernel_ops,
        fix_qmse_jacobian=True,
    )
    assert q_rk4_fatal is not None
    q_u_fatal = q_u_fatal.astype(jnp.float32)
    q_rk4_fatal = q_rk4_fatal.astype(jnp.float32)

    rank4_onehot = jax.nn.one_hot(jnp.clip(term_rel_rank4, 0, 3), 4, dtype=jnp.float32)
    if cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
        l_v_rk4 = critic_assign4x4_ce_loss(out.assign4x4_logits, rank4_onehot)
    else:
        l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, rank4_onehot)
    l_q_rk4 = -jnp.mean(
        jnp.sum(rank4_onehot[:, 0, :] * jax.nn.log_softmax(q_rk4_chosen, axis=-1), axis=-1)
    )
    u_min = jnp.min(u4_f)
    u_max = jnp.max(u4_f)
    ret_sg = jnp.clip(lax.stop_gradient(term_ret_u), u_min, u_max)
    l_q_mse = jnp.mean((q_u_chosen - ret_sg) ** 2)
    l_v_hlg = hlgauss_ce_loss(out.hlgauss_logits, hlgauss_tgt, hlgauss_mask)

    has_pbase = jnp.sum(p_base4, axis=-1, keepdims=True) > jnp.float32(0.5)
    p_fallback = lax.stop_gradient(
        jax.nn.softmax(out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1)
    )
    p_base_eff = jnp.where(has_pbase, p_base4, p_fallback)
    p_ron4_cf = lax.stop_gradient(solve_exp_tilt_rank4(p_base_eff, u_ron_cf, u4_f))
    u_ron_sg = jnp.clip(
        lax.stop_gradient(u_ron_cf),
        u_min + jnp.float32(1.0e-4),
        u_max - jnp.float32(1.0e-4),
    )
    ce_fatal = -jnp.sum(p_ron4_cf * jax.nn.log_softmax(q_rk4_fatal, axis=-1), axis=-1)
    mse_fatal = jnp.float32(0.5) * (q_u_fatal - u_ron_sg) ** 2
    ron_row = ce_fatal + mse_fatal
    n_fatal = jnp.sum(has_fatal.astype(jnp.float32))
    l_ron_cf = jnp.where(
        n_fatal > jnp.float32(0.0),
        jnp.sum(jnp.where(has_fatal, ron_row, jnp.float32(0.0)))
        / jnp.maximum(n_fatal, jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    has_safe_nc = (
        batch["has_safe_nc"].astype(jnp.bool_)
        if "has_safe_nc" in batch
        else jnp.zeros((orig_b,), dtype=jnp.bool_)
    )
    if (
        params_base is not None
        and safe_anchor_weight > 0.0
        and "safe_desc_i8" in batch
        and "has_safe_nc" in batch
    ):
        # Safe non-chosen relative-Q anchor using `forward_model(params_base, ...)`'s own frozen
        # encoded representations so reference targets never drift with `params`'s backbone.
        safe_desc = batch["safe_desc_i8"]
        q_u_safe, _, _ = _score_chosen_from_encoded(
            params,
            cfg,
            out.encoded,
            safe_desc,
            orig_b=orig_b,
            u4=u4_f,
            chosen_cand_feat_bf16=safe_cf_bf16,
            kernel_ops=kernel_ops,
            fix_qmse_jacobian=True,
        )
        out_base = forward_model(
            params_base,
            cfg,
            tok_pub_bf16,
            tokens_priv_extra_bf16=priv_ext_bf16,
            tokens_ext_bf16=tok_ext_bf16,
            events_u32=batch["events_u32"],
            event_lens=batch["event_lens"],
            chosen_desc_i8=chosen_desc,
            chosen_cand_feat_bf16=chosen_cf_bf16,
            u4=u4_f,
            skip_value_head=True,
            skip_belief_heads=True,
            emit_regret_head=False,
            fix_qmse_jacobian=False,
            kernel_ops=kernel_ops,
        )
        assert out_base.action_logits is not None
        enc_base_sg = lax.stop_gradient(out_base.encoded)
        q_u_safe_ref, _, _ = _score_chosen_from_encoded(
            params_base,
            cfg,
            enc_base_sg,
            safe_desc,
            orig_b=orig_b,
            u4=u4_f,
            chosen_cand_feat_bf16=safe_cf_bf16,
            kernel_ops=kernel_ops,
            fix_qmse_jacobian=False,
        )
        q_u_ch_ref = lax.stop_gradient(out_base.action_logits.astype(jnp.float32))
        delta_cur = q_u_safe.astype(jnp.float32) - lax.stop_gradient(q_u_chosen)
        delta_ref = lax.stop_gradient(q_u_safe_ref.astype(jnp.float32) - q_u_ch_ref)
        safe_sq = (delta_cur - delta_ref) ** 2
        n_safe_nc = jnp.sum(has_safe_nc.astype(jnp.float32))
        l_safe_anchor = jnp.where(
            n_safe_nc > jnp.float32(0.0),
            jnp.sum(jnp.where(has_safe_nc, safe_sq, jnp.float32(0.0)))
            / jnp.maximum(n_safe_nc, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
    else:
        l_safe_anchor = jnp.float32(0.0)

    total_loss = (
        l_v_rk4
        + l_q_rk4
        + jnp.float32(0.50) * l_q_mse
        + jnp.float32(0.25) * l_v_hlg
        + jnp.float32(ron_cf_weight) * l_ron_cf
        + jnp.float32(safe_anchor_weight) * l_safe_anchor
    )
    is_belief = batch.get("is_belief")
    belief_frac = (
        jnp.mean(is_belief.astype(jnp.float32)) if is_belief is not None else jnp.float32(0.0)
    )
    aux = {
        "loss_total": total_loss,
        "l_v_rk4": l_v_rk4,
        "l_q_rk4": l_q_rk4,
        "l_q_mse": l_q_mse,
        "l_v_hlg": l_v_hlg,
        "l_ron_cf": l_ron_cf,
        "l_safe_anchor": l_safe_anchor,
        "fatal_ron_frac": jnp.mean(has_fatal.astype(jnp.float32)),
        "safe_nc_frac": jnp.mean(has_safe_nc.astype(jnp.float32)),
        "belief_frac": belief_frac,
        "q_u_fatal_mean": jnp.where(
            n_fatal > jnp.float32(0.0),
            jnp.sum(jnp.where(has_fatal, q_u_fatal, jnp.float32(0.0)))
            / jnp.maximum(n_fatal, jnp.float32(1.0)),
            jnp.float32(0.0),
        ),
    }
    return total_loss, aux


def calib_optimizer_step(
    params: ParamsDict,
    grads: ParamsDict,
    opt_state: CalibOptState,
    params_base: ParamsDict,
    cfg: V72ModelConfig,
    *,
    lr: jax.Array,
    l2_anchor: float = 0.50,
    max_grad_norm: float = 0.5,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
) -> tuple[ParamsDict, CalibOptState, dict[str, jax.Array]]:
    """Clean AdamW (`wd=0`) + decoupled L2 anchor to `params_base` + SimBaV2 unit-sphere L2."""
    sum_sq = jnp.float32(0.0)
    has_nf = jnp.bool_(False)
    for g in grads.values():
        gf = g.astype(jnp.float32)
        has_nf = has_nf | (~jnp.all(jnp.isfinite(gf)))
        sum_sq = sum_sq + jnp.sum(gf * gf)
    has_nf = has_nf | (~jnp.isfinite(sum_sq))
    gn_total = jnp.sqrt(jnp.maximum(sum_sq, jnp.float32(0.0)))

    max_gn = float(max_grad_norm)
    clip_scale = jnp.where(
        has_nf,
        jnp.float32(0.0),
        jnp.where(
            (max_gn > 0.0) & (gn_total > max_gn) & (gn_total > 1.0e-12),
            jnp.float32(max_gn) / jnp.maximum(gn_total, jnp.float32(1.0e-12)),
            jnp.float32(1.0),
        ),
    )
    clipped_grads = {
        k: jnp.where(has_nf, jnp.float32(0.0), g.astype(jnp.float32)) * clip_scale
        for k, g in grads.items()
    }
    if cfg.enable_s3_equiv:
        clipped_grads = project_s3_equiv_grads(clipped_grads)

    step_cand = opt_state.step + jnp.int32(1)
    step_new = jnp.where(has_nf, opt_state.step, step_cand)
    t_f = jnp.maximum(step_cand, jnp.int32(1)).astype(jnp.float32)
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta1) ** t_f))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - (jnp.float32(beta2) ** t_f))

    all_keys = list(params)
    new_params, new_m, new_v = _cautious_adamw_update(
        params,
        clipped_grads,
        opt_state.adam_m,
        opt_state.adam_v,
        all_keys,
        lr=lr.astype(jnp.float32),
        wd=0.0,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        bc1_inv=bc1_inv,
        bc2_inv=bc2_inv,
        skip_nf=has_nf,
        cautious_mask=False,
        cautious_wd=False,
    )

    if l2_anchor > 0.0:
        anchor_step = lr.astype(jnp.float32) * jnp.float32(l2_anchor)
        for k in all_keys:
            if param_allows_wd(k):
                p_cur = new_params[k].astype(jnp.float32)
                p_ref = params_base[k].astype(jnp.float32)
                p_anc = p_cur - anchor_step * (p_cur - p_ref)
                new_params[k] = jnp.where(has_nf, params[k], p_anc.astype(params[k].dtype))

    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in new_params:
            new_params[sb_key] = jnp.where(
                has_nf,
                params[sb_key],
                _simbav2_row_l2_proj(new_params[sb_key], eps=cfg.rms_eps),
            )
    if cfg.enable_s3_equiv:
        new_params = project_s3_equiv_params(new_params)

    new_opt = CalibOptState(step=step_new, adam_m=new_m, adam_v=new_v)
    metrics = {"grad_norm": gn_total, "nonfinite": has_nf.astype(jnp.float32)}
    return new_params, new_opt, metrics


def calib_train_step(
    params: ParamsDict,
    opt_state: CalibOptState,
    params_base: ParamsDict,
    cfg: V72ModelConfig,
    batch: dict[str, jax.Array],
    u4: jax.Array,
    *,
    lr: jax.Array,
    ron_cf_weight: float = 0.25,
    safe_anchor_weight: float = 0.15,
    l2_anchor: float = 0.50,
    max_grad_norm: float = 0.5,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[ParamsDict, CalibOptState, dict[str, jax.Array]]:
    """Compute calibration loss/grads and execute one anchored Clean AdamW + SimBaV2 step."""
    (_, aux), grads = jax.value_and_grad(
        lambda p: privq_calib_loss(
            p,
            cfg,
            batch,
            u4,
            params_base=params_base,
            ron_cf_weight=ron_cf_weight,
            safe_anchor_weight=safe_anchor_weight,
            kernel_ops=kernel_ops,
        ),
        has_aux=True,
    )(params)
    new_params, new_opt, opt_m = calib_optimizer_step(
        params,
        grads,
        opt_state,
        params_base,
        cfg,
        lr=lr,
        l2_anchor=l2_anchor,
        max_grad_norm=max_grad_norm,
    )
    return new_params, new_opt, {**aux, **opt_m}


def compute_param_rms_drift(params: ParamsDict, params_base: ParamsDict) -> jax.Array:
    """Global RMS parameter drift `sqrt(mean((theta - theta_base)^2))` across all tensors."""
    sq_sum = jnp.float32(0.0)
    total_elems = 0
    for k, v in params.items():
        if k.startswith("_") or k not in params_base:
            continue
        diff = v.astype(jnp.float32) - params_base[k].astype(jnp.float32)
        sq_sum = sq_sum + jnp.sum(diff * diff)
        total_elems += int(v.size)
    return jnp.sqrt(sq_sum / jnp.float32(max(total_elems, 1)))


class _PendingTransition:
    """Compact in-flight Hero transition awaiting exact kyoku & terminal hanchan backfill."""

    __slots__ = (
        "actor_seat",
        "b1_cd1_u8",
        "b1_probs",
        "b2_wait_probs",
        "cand_action_id_bk",
        "cand_feat_u16",
        "chosen_cand_feat_u16",
        "chosen_desc_i8",
        "chosen_local",
        "desc_bk",
        "ds_prefix_at_t",
        "event_lens",
        "events_u32",
        "fatal_cand_feat_u16",
        "fatal_desc_i8",
        "has_fatal_ron",
        "has_safe_nc",
        "hlgauss_mask",
        "hlgauss_tgt",
        "is_belief",
        "legal_counts",
        "p_base4",
        "priv_extra_u16",
        "safe_cand_feat_u16",
        "safe_desc_i8",
        "slice_flags",
        "state_bytes",
        "tok_ext_u16",
        "tok_pub_u16",
        "u_ron_cf",
    )

    def __init__(
        self,
        *,
        actor_seat: int,
        ds_prefix_at_t: float,
        tok_pub_u16: np.ndarray,
        priv_extra_u16: np.ndarray,
        events_u32: np.ndarray,
        event_lens: int,
        chosen_desc_i8: np.ndarray,
        fatal_desc_i8: np.ndarray,
        has_fatal_ron: bool,
        is_belief: bool,
        u_ron_cf: float,
        p_base4: np.ndarray,
        safe_desc_i8: np.ndarray | None = None,
        has_safe_nc: bool = False,
        slice_flags: int = 0,
        desc_bk: np.ndarray | None = None,
        cand_action_id_bk: np.ndarray | None = None,
        legal_counts: int = 0,
        chosen_local: int = 0,
        state_bytes: bytes | None = None,
        b1_cd1_u8: np.ndarray | None = None,
        b1_probs: np.ndarray | None = None,
        b2_wait_probs: np.ndarray | None = None,
        tok_ext_u16: np.ndarray | None = None,
        cand_feat_u16: np.ndarray | None = None,
        chosen_cand_feat_u16: np.ndarray | None = None,
        fatal_cand_feat_u16: np.ndarray | None = None,
        safe_cand_feat_u16: np.ndarray | None = None,
    ) -> None:
        self.actor_seat = int(actor_seat)
        self.ds_prefix_at_t = float(ds_prefix_at_t)
        self.tok_pub_u16 = tok_pub_u16
        self.priv_extra_u16 = priv_extra_u16
        self.events_u32 = events_u32
        self.event_lens = int(event_lens)
        self.chosen_desc_i8 = chosen_desc_i8
        self.fatal_desc_i8 = fatal_desc_i8
        self.has_fatal_ron = bool(has_fatal_ron)
        self.safe_desc_i8 = chosen_desc_i8 if safe_desc_i8 is None else safe_desc_i8
        self.has_safe_nc = bool(has_safe_nc)
        self.is_belief = bool(is_belief)
        self.u_ron_cf = float(u_ron_cf)
        self.p_base4 = p_base4
        self.slice_flags = int(slice_flags)
        self.desc_bk = desc_bk
        self.cand_action_id_bk = cand_action_id_bk
        self.legal_counts = int(legal_counts)
        self.chosen_local = int(chosen_local)
        self.state_bytes = state_bytes
        self.b1_cd1_u8 = b1_cd1_u8
        self.b1_probs = b1_probs
        self.b2_wait_probs = b2_wait_probs
        self.tok_ext_u16 = tok_ext_u16
        self.cand_feat_u16 = cand_feat_u16
        self.chosen_cand_feat_u16 = chosen_cand_feat_u16
        self.fatal_cand_feat_u16 = (
            chosen_cand_feat_u16 if fatal_cand_feat_u16 is None else fatal_cand_feat_u16
        )
        self.safe_cand_feat_u16 = (
            chosen_cand_feat_u16 if safe_cand_feat_u16 is None else safe_cand_feat_u16
        )
        self.hlgauss_tgt: float = 0.0
        self.hlgauss_mask: float = 0.0


class CalibRingBuffer:
    """Compact fixed-capacity host ring buffer (~2.83 GiB at 262,144 transitions)."""

    def __init__(self, capacity: int, wire_version: int = WIRE_VERSION_V72) -> None:
        cap = max(1, int(capacity))
        self.capacity = cap
        self.wire_version = int(wire_version)
        self.is_v73 = self.wire_version >= WIRE_VERSION_V73
        self.max_events = MAX_EVENTS_V73 if self.is_v73 else MAX_EVENTS_V72
        self.size = 0
        self.write_ptr = 0
        self.tok_pub_u16 = np.empty((cap, SEQ_LEN, 128), dtype=np.uint16)
        self.priv_extra_u16 = np.empty((cap, SEQ_LEN, 16), dtype=np.uint16)
        self.tok_ext_u16: np.ndarray | None = (
            np.empty((cap, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16) if self.is_v73 else None
        )
        self.chosen_cand_feat_u16: np.ndarray | None = (
            np.empty((cap, CAND_FEAT_COLS_V73), dtype=np.uint16) if self.is_v73 else None
        )
        self.fatal_cand_feat_u16: np.ndarray | None = (
            np.empty((cap, CAND_FEAT_COLS_V73), dtype=np.uint16) if self.is_v73 else None
        )
        self.safe_cand_feat_u16: np.ndarray | None = (
            np.empty((cap, CAND_FEAT_COLS_V73), dtype=np.uint16) if self.is_v73 else None
        )
        self.events_u32 = np.empty((cap, self.max_events), dtype=np.uint32)
        self.event_lens = np.empty((cap,), dtype=np.int32)
        self.chosen_desc_i8 = np.empty((cap, 16), dtype=np.int8)
        self.fatal_desc_i8 = np.empty((cap, 16), dtype=np.int8)
        self.has_fatal_ron = np.empty((cap,), dtype=np.bool_)
        self.safe_desc_i8 = np.empty((cap, 16), dtype=np.int8)
        self.has_safe_nc = np.empty((cap,), dtype=np.bool_)
        self.is_belief = np.empty((cap,), dtype=np.bool_)
        self.u_ron_cf = np.empty((cap,), dtype=np.float32)
        self.p_base4 = np.empty((cap, 4), dtype=np.float32)
        self.term_rel_rank4 = np.empty((cap, 4), dtype=np.int8)
        self.term_ret_u = np.empty((cap,), dtype=np.float32)
        self.hlgauss_tgt = np.empty((cap,), dtype=np.float32)
        self.hlgauss_mask = np.empty((cap,), dtype=np.float32)

    def append_hanchan(
        self,
        records: list[_PendingTransition],
        term_rank4_abs: np.ndarray,
        u4_np: np.ndarray,
    ) -> int:
        """Append all terminal-verified transitions of one finished hanchan into the ring."""
        n = len(records)
        if n == 0:
            return 0
        trk = np.asarray(term_rank4_abs, dtype=np.int8)
        if np.any(trk < 0) or np.any(trk > 3):
            return 0
        for rec in records:
            idx = self.write_ptr
            s = rec.actor_seat & 3
            r0 = int(trk[s])
            self.tok_pub_u16[idx] = rec.tok_pub_u16
            self.priv_extra_u16[idx] = rec.priv_extra_u16
            if self.tok_ext_u16 is not None:
                if rec.tok_ext_u16 is None:
                    raise ValueError(
                        "CalibRingBuffer(wire_version>=7) requires non-None rec.tok_ext_u16"
                    )
                self.tok_ext_u16[idx] = rec.tok_ext_u16
            if (
                self.chosen_cand_feat_u16 is not None
                and self.fatal_cand_feat_u16 is not None
                and self.safe_cand_feat_u16 is not None
            ):
                if rec.chosen_cand_feat_u16 is None:
                    raise ValueError(
                        "CalibRingBuffer(wire_version>=7) requires non-None rec.chosen_cand_feat_u16"
                    )
                self.chosen_cand_feat_u16[idx] = rec.chosen_cand_feat_u16
                self.fatal_cand_feat_u16[idx] = (
                    rec.chosen_cand_feat_u16
                    if rec.fatal_cand_feat_u16 is None
                    else rec.fatal_cand_feat_u16
                )
                self.safe_cand_feat_u16[idx] = (
                    rec.chosen_cand_feat_u16
                    if rec.safe_cand_feat_u16 is None
                    else rec.safe_cand_feat_u16
                )
            self.events_u32[idx] = rec.events_u32
            self.event_lens[idx] = rec.event_lens
            self.chosen_desc_i8[idx] = rec.chosen_desc_i8
            self.fatal_desc_i8[idx] = rec.fatal_desc_i8
            self.has_fatal_ron[idx] = rec.has_fatal_ron
            self.safe_desc_i8[idx] = rec.safe_desc_i8
            self.has_safe_nc[idx] = rec.has_safe_nc
            self.is_belief[idx] = rec.is_belief
            self.u_ron_cf[idx] = rec.u_ron_cf
            self.p_base4[idx] = rec.p_base4
            self.term_rel_rank4[idx, 0] = r0
            self.term_rel_rank4[idx, 1] = trk[(s + 1) & 3]
            self.term_rel_rank4[idx, 2] = trk[(s + 2) & 3]
            self.term_rel_rank4[idx, 3] = trk[(s + 3) & 3]
            self.term_ret_u[idx] = float(u4_np[r0])
            self.hlgauss_tgt[idx] = rec.hlgauss_tgt
            self.hlgauss_mask[idx] = rec.hlgauss_mask
            self.write_ptr = (idx + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
        return n

    def sample_batch(self, rng: np.random.Generator, mb_size: int) -> dict[str, np.ndarray]:
        """Sample a uniform random minibatch of size `mb_size` from filled ring entries."""
        if self.size <= 0:
            raise RuntimeError("CalibRingBuffer is empty")
        idx = rng.integers(0, self.size, size=int(mb_size))
        out = {
            "tok_pub_u16": np.ascontiguousarray(self.tok_pub_u16[idx]),
            "priv_extra_u16": np.ascontiguousarray(self.priv_extra_u16[idx]),
            "events_u32": np.ascontiguousarray(self.events_u32[idx]),
            "event_lens": np.ascontiguousarray(self.event_lens[idx]),
            "chosen_desc_i8": np.ascontiguousarray(self.chosen_desc_i8[idx]),
            "fatal_desc_i8": np.ascontiguousarray(self.fatal_desc_i8[idx]),
            "has_fatal_ron": np.ascontiguousarray(self.has_fatal_ron[idx]),
            "safe_desc_i8": np.ascontiguousarray(self.safe_desc_i8[idx]),
            "has_safe_nc": np.ascontiguousarray(self.has_safe_nc[idx]),
            "is_belief": np.ascontiguousarray(self.is_belief[idx]),
            "u_ron_cf": np.ascontiguousarray(self.u_ron_cf[idx]),
            "p_base4": np.ascontiguousarray(self.p_base4[idx]),
            "term_rel_rank4": np.ascontiguousarray(self.term_rel_rank4[idx]),
            "term_ret_u": np.ascontiguousarray(self.term_ret_u[idx]),
            "hlgauss_tgt": np.ascontiguousarray(self.hlgauss_tgt[idx]),
            "hlgauss_mask": np.ascontiguousarray(self.hlgauss_mask[idx]),
        }
        if self.tok_ext_u16 is not None:
            out["tok_ext_u16"] = np.ascontiguousarray(self.tok_ext_u16[idx])
        if self.chosen_cand_feat_u16 is not None:
            out["chosen_cand_feat_u16"] = np.ascontiguousarray(self.chosen_cand_feat_u16[idx])
        if self.fatal_cand_feat_u16 is not None:
            out["fatal_cand_feat_u16"] = np.ascontiguousarray(self.fatal_cand_feat_u16[idx])
        if self.safe_cand_feat_u16 is not None:
            out["safe_cand_feat_u16"] = np.ascontiguousarray(self.safe_cand_feat_u16[idx])
        return out


class HanchanCollector:
    """Per-lane active-hanchan tracker implementing exact kyoku & terminal backfill."""

    def __init__(self, num_cohorts: int, batch_per_cohort: int) -> None:
        self.num_cohorts = int(num_cohorts)
        self.batch_per_cohort = int(batch_per_cohort)
        self.recs: list[list[list[_PendingTransition]]] = [
            [[] for _ in range(self.batch_per_cohort)] for _ in range(self.num_cohorts)
        ]
        self.kyoku_start: list[list[int]] = [
            [0 for _ in range(self.batch_per_cohort)] for _ in range(self.num_cohorts)
        ]
        self.kyoku_ds_prefix = np.zeros(
            (self.num_cohorts, self.batch_per_cohort, 4), dtype=np.float32
        )

    def add_record(self, cohort: int, lane: int, rec: _PendingTransition) -> None:
        self.recs[cohort][lane].append(rec)

    def on_post_step(
        self,
        cohort: int,
        ds4_raw: np.ndarray,
        kyoku_done: np.ndarray,
        term_done: np.ndarray,
        term_rank4: np.ndarray,
    ) -> list[tuple[list[_PendingTransition], np.ndarray]]:
        """Update running kyoku deltas, finalize kyoku targets, and pop finished hanchans."""
        self.kyoku_ds_prefix[cohort] += np.asarray(ds4_raw, dtype=np.float32) * np.float32(
            SCORE_UNIT_PTS
        )
        kd_b = np.asarray(kyoku_done, dtype=np.uint8) != 0
        td_b = np.asarray(term_done, dtype=np.uint8) != 0
        end_kyoku = np.flatnonzero(kd_b | td_b)
        finished: list[tuple[list[_PendingTransition], np.ndarray]] = []
        for g_i in end_kyoku.tolist():
            tot_ds4 = self.kyoku_ds_prefix[cohort, g_i]
            recs_g = self.recs[cohort][g_i]
            k_start = self.kyoku_start[cohort][g_i]
            for idx in range(k_start, len(recs_g)):
                rec = recs_g[idx]
                rec.hlgauss_tgt = float(tot_ds4[rec.actor_seat & 3]) - rec.ds_prefix_at_t
                rec.hlgauss_mask = 1.0
            self.kyoku_ds_prefix[cohort, g_i] = 0.0
            self.kyoku_start[cohort][g_i] = len(recs_g)
            if td_b[g_i]:
                if recs_g:
                    finished.append((recs_g, np.array(term_rank4[g_i], dtype=np.int8, copy=True)))
                self.recs[cohort][g_i] = []
                self.kyoku_start[cohort][g_i] = 0
        return finished


@dataclass
class PairedValDataset:
    """Held-out paired `(true world, K belief worlds)` validation dataset for the 4-check gate."""

    tok_pub_u16: np.ndarray
    true_priv_extra_u16: np.ndarray
    bel_priv_extra_u16: np.ndarray
    bel_world_valid: np.ndarray
    events_u32: np.ndarray
    event_lens: np.ndarray
    desc_bk: np.ndarray
    legal_counts: np.ndarray
    chosen_local: np.ndarray
    chosen_desc_i8: np.ndarray
    term_rel_rank4: np.ndarray
    term_ret_u: np.ndarray
    slice_flags: np.ndarray
    true_has_fatal_ron: np.ndarray
    true_fatal_slot: np.ndarray
    true_fatal_rud: np.ndarray
    true_chosen_is_safe: np.ndarray
    true_slot_deals_in_bk: np.ndarray
    bel_has_fatal_ron: np.ndarray
    bel_fatal_desc_i8: np.ndarray
    bel_fatal_rud: np.ndarray
    bel_chosen_is_safe: np.ndarray
    num_hanchans: int
    tok_ext_u16: np.ndarray | None = None
    cand_feat_u16: np.ndarray | None = None
    chosen_cand_feat_u16: np.ndarray | None = None
    bel_fatal_cand_feat_u16: np.ndarray | None = None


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
    if int(wire_version) >= WIRE_VERSION_V73:
        return mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2, wire_version=int(wire_version))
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
    if int(wire_version) >= WIRE_VERSION_V73:
        kwargs["wire_version"] = int(wire_version)
    return mext.MahCuTpuPool(str(tables_dir), **kwargs)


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
    """Unpack 4-bucket `pack_rollout_step_flat_3opp_u32` buffer inside JIT."""
    prefixes = ("h", "o0", "o1", "o2")
    is_v73 = int(wire_version) >= WIRE_VERSION_V73
    max_ev = MAX_EVENTS_V73 if is_v73 else MAX_EVENTS_V72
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
            s_ext = _flat_slice_start(slices, f"{pfx}_tok_ext")
            tok_ext_k = lax.bitcast_convert_type(
                flat_u32[s_ext : s_ext + (b_k * SEQ_LEN * TOK_EXT_COLS_V73) // 2],
                jnp.uint16,
            ).reshape(b_k, SEQ_LEN, TOK_EXT_COLS_V73)
            s_cf = _flat_slice_start(slices, f"{pfx}_cand_feat")
            cand_feat_k = lax.bitcast_convert_type(
                flat_u32[s_cf : s_cf + (b_k * 32 * CAND_FEAT_COLS_V73) // 2],
                jnp.uint16,
            ).reshape(b_k, 32, CAND_FEAT_COLS_V73)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out.append((tok_k, ev_k, el_k, desc_k, lc_k, tok_ext_k, cand_feat_k))
    return tuple(out)


def _select_hero_actions(
    logits: jax.Array,
    legal_counts: jax.Array,
    rng_key: jax.Array,
    *,
    temp_explore: float,
    temp_explore_frac: float,
    explore: bool,
    force_greedy_mask: jax.Array | None = None,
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
    if force_greedy_mask is not None:
        do_exp = do_exp & (~force_greedy_mask.astype(jnp.bool_))
    return jnp.where(do_exp, ch_exp, ch_greedy), next_key


class _RolloutActorRunner:
    """Fast TPU Actor runner supporting pure self-play OR 50/50 Hero vs 3-Exploiter league."""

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
        temp_explore: float,
        temp_explore_frac: float,
        sharding: jax.sharding.SingleDeviceSharding,
        is_cpu: bool,
        no_explore_south4: bool = True,
    ) -> None:
        self.mext = mext
        self.actor_cfg = actor_cfg
        self.wire_version = int(actor_cfg.wire_version)
        self.is_v73 = self.wire_version >= WIRE_VERSION_V73
        self.hero_params = hero_params_dev
        self.opp_cfgs = opp_cfgs
        self.opp_inf_list = opp_inf_list
        self.has_league = bool(opp_inf_list)
        self.bc = int(batch_per_cohort)
        self.sharding = sharding
        self.is_cpu = bool(is_cpu)
        self.no_explore_south4 = bool(no_explore_south4)
        self.opp_ops_by_dir: dict[bool, dict[str, Any]] = (
            dict(opp_ops_by_dir)
            if opp_ops_by_dir is not None
            else {bool(actor_cfg.directed_graph_bias): rollout_ops}
        )
        self.hero_seat_mixed = np.arange(self.bc, dtype=np.int32) & 3
        self.is_mixed_lane = np.arange(self.bc, dtype=np.int32) >= (self.bc // 2)
        wire_v_loc = self.wire_version

        if self.has_league:
            # Cycle 1..2 exploiters across all 3 opponent seats if fewer than 3 checkpoints given.
            n_o = len(opp_inf_list)
            self.opp3_cfgs = [opp_cfgs[i % n_o] for i in range(3)]
            self.opp3_ops = [
                self.opp_ops_by_dir.get(bool(oc.directed_graph_bias), rollout_ops)
                for oc in self.opp3_cfgs
            ]
            self.opp3_inf = [opp_inf_list[i % n_o] for i in range(3)]
            self.b_h = min(self.bc, max(64, ((int(self.bc * 0.75) + 63) // 64) * 64))
            self.b_o = min(self.bc, max(64, ((int(self.bc * 0.25) + 63) // 64) * 64))
            if self.bc < 64:
                self.b_h = self.bc
                self.b_o = self.bc
            self.fp4_slices = _call_flat_part4_slices(
                mext, self.b_h, self.b_o, self.b_o, self.b_o, wire_v_loc
            )
            bs4 = (self.b_h, self.b_o, self.b_o, self.b_o)

            @functools.partial(jax.jit, static_argnames=("explore", "no_explore_south4"))
            def _mixed_flat4_jit(
                h_params: ParamsDict,
                o0_inf: Any,
                o1_inf: Any,
                o2_inf: Any,
                flat_u32: jax.Array,
                rng_key: jax.Array,
                *,
                explore: bool,
                no_explore_south4: bool = True,
            ) -> tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ]:
                b0, b1, b2, b3 = _unpack_flat_part4(
                    flat_u32, bs4, self.fp4_slices, wire_version=wire_v_loc
                )
                tok_h, ev_h, el_h, desc_h, lc_h, tok_ext_h, cand_feat_h = b0
                lc_h_safe = jnp.maximum(lc_h, jnp.int32(1))
                tok_h_bf16 = lax.bitcast_convert_type(tok_h, jnp.bfloat16)
                out_h = forward_model(
                    h_params,
                    actor_cfg,
                    tok_h_bf16,
                    tokens_ext_bf16=_as_bf16_opt(tok_ext_h),
                    events_u32=ev_h,
                    event_lens=el_h,
                    desc_bk=desc_h,
                    cand_feat_bf16=_as_bf16_opt(cand_feat_h),
                    legal_counts=lc_h_safe,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=False,
                    kernel_ops=rollout_ops,
                )
                assert out_h.action_logits is not None
                assert out_h.b1_logits is not None
                assert out_h.b2_wait_logits is not None
                s4_mask = (
                    extract_is_south4_jax(tok_h_bf16) if (explore and no_explore_south4) else None
                )
                ch_h, next_key = _select_hero_actions(
                    out_h.action_logits,
                    lc_h,
                    rng_key,
                    temp_explore=temp_explore,
                    temp_explore_frac=temp_explore_frac,
                    explore=explore,
                    force_greedy_mask=s4_mask,
                )
                b1_p = b1_sinkhorn_probs_from_logits(out_h.b1_logits, tok_h_bf16)
                b2_p = jax.nn.sigmoid(out_h.b2_wait_logits.astype(jnp.float32))

                opp_chs: list[jax.Array] = []
                for o_inf, o_cfg, o_ops, bk in zip(
                    (o0_inf, o1_inf, o2_inf), self.opp3_cfgs, self.opp3_ops, (b1, b2, b3)
                ):
                    tok_o, ev_o, el_o, desc_o, lc_o, tok_ext_o, cand_feat_o = bk
                    o_is_v73 = int(o_cfg.wire_version) >= WIRE_VERSION_V73
                    ev_o_use = ev_o[:, : o_cfg.max_events]
                    el_o_use = jnp.minimum(el_o, jnp.int32(o_cfg.max_events))
                    lc_o_safe = jnp.maximum(lc_o, jnp.int32(1))
                    out_o = forward_model(
                        eval_infer_params_to_dict(o_inf),
                        o_cfg,
                        lax.bitcast_convert_type(tok_o, jnp.bfloat16),
                        tokens_ext_bf16=(_as_bf16_opt(tok_ext_o) if o_is_v73 else None),
                        events_u32=ev_o_use,
                        event_lens=el_o_use,
                        desc_bk=desc_o,
                        cand_feat_bf16=(_as_bf16_opt(cand_feat_o) if o_is_v73 else None),
                        legal_counts=lc_o_safe,
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops=o_ops,
                    )
                    assert out_o.action_logits is not None
                    valid_o = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_o_safe[:, None]
                    ch_o = jnp.argmax(
                        jnp.where(
                            valid_o, out_o.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)
                        ),
                        axis=-1,
                    ).astype(jnp.int32)
                    opp_chs.append(ch_o)
                return ch_h, b1_p, b2_p, opp_chs[0], opp_chs[1], opp_chs[2], next_key

            self._mixed_flat4_jit = _mixed_flat4_jit

            @functools.partial(jax.jit, static_argnames=("o_cfg",))
            def _opp_full_jit(
                o_inf: Any,
                tok_u16: jax.Array,
                ev_u32: jax.Array,
                el_i32: jax.Array,
                desc_bk: jax.Array,
                lc_i32: jax.Array,
                tok_ext_u16: jax.Array | None = None,
                cand_feat_u16: jax.Array | None = None,
                *,
                o_cfg: V72ModelConfig,
            ) -> jax.Array:
                lc_s = jnp.maximum(lc_i32, jnp.int32(1))
                o_is_v73 = int(o_cfg.wire_version) >= WIRE_VERSION_V73
                ev_o_use = ev_u32[:, : o_cfg.max_events]
                el_o_use = jnp.minimum(el_i32, jnp.int32(o_cfg.max_events))
                o_ops = self.opp_ops_by_dir.get(bool(o_cfg.directed_graph_bias), rollout_ops)
                out_o = forward_model(
                    eval_infer_params_to_dict(o_inf),
                    o_cfg,
                    lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                    tokens_ext_bf16=(_as_bf16_opt(tok_ext_u16) if o_is_v73 else None),
                    events_u32=ev_o_use,
                    event_lens=el_o_use,
                    desc_bk=desc_bk,
                    cand_feat_bf16=(_as_bf16_opt(cand_feat_u16) if o_is_v73 else None),
                    legal_counts=lc_s,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=o_ops,
                )
                assert out_o.action_logits is not None
                valid_o = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_s[:, None]
                return jnp.argmax(
                    jnp.where(
                        valid_o, out_o.action_logits.astype(jnp.float32), jnp.float32(-1.0e30)
                    ),
                    axis=-1,
                ).astype(jnp.int32)

            self._opp_full_jit = _opp_full_jit

        @functools.partial(jax.jit, static_argnames=("explore", "no_explore_south4"))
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
            no_explore_south4: bool = True,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            lc_safe = jnp.maximum(lc_i32, jnp.int32(1))
            tok_bf16 = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
            out = forward_model(
                h_params,
                actor_cfg,
                tok_bf16,
                tokens_ext_bf16=_as_bf16_opt(tok_ext_u16),
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=desc_bk,
                cand_feat_bf16=_as_bf16_opt(cand_feat_u16),
                legal_counts=lc_safe,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=False,
                kernel_ops=rollout_ops,
            )
            assert out.action_logits is not None
            assert out.b1_logits is not None
            assert out.b2_wait_logits is not None
            s4_mask = extract_is_south4_jax(tok_bf16) if (explore and no_explore_south4) else None
            ch, next_key = _select_hero_actions(
                out.action_logits,
                lc_i32,
                rng_key,
                temp_explore=temp_explore,
                temp_explore_frac=temp_explore_frac,
                explore=explore,
                force_greedy_mask=s4_mask,
            )
            b1_p = b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf16)
            b2_p = jax.nn.sigmoid(out.b2_wait_logits.astype(jnp.float32))
            return ch, b1_p, b2_p, next_key

        self._selfplay_jit = _selfplay_jit

    def step_actions(
        self,
        pool: Any,
        cohort: int,
        view: dict[str, Any],
        rng_key: jax.Array,
        *,
        explore: bool,
        no_explore_south4: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, jax.Array]:
        """Run Hero (+ optional 3 exploiters) forward -> `(chosen_local, hero_gids, b1_h, b2_h, key)`."""
        no_exp_s4 = bool(
            (self.no_explore_south4 if no_explore_south4 is None else no_explore_south4) and explore
        )
        if not self.has_league:
            raw: tuple[np.ndarray, ...] = (
                view["tok_pub_pad128_u16"],
                view["events_u32"],
                view["event_lens"],
                view["desc_bk"],
                view["legal_counts"],
            )
            if self.is_v73:
                raw = (*raw, view["tok_ext_u16"], view["cand_feat_u16"])
            if self.is_cpu:
                raw = tuple(np.array(x, copy=True) for x in raw)
            dev_arrs = jax.device_put(raw, self.sharding)
            if self.is_v73:
                tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cf_d = dev_arrs
            else:
                tok_d, ev_d, el_d, db_d, lc_d = dev_arrs
                tok_ext_d, cf_d = None, None
            ch_d, b1_d, b2_d, rng_key = self._selfplay_jit(
                self.hero_params,
                tok_d,
                ev_d,
                el_d,
                db_d,
                lc_d,
                rng_key,
                tok_ext_d,
                cf_d,
                explore=explore,
                no_explore_south4=no_exp_s4,
            )
            ch_h, b1_h, b2_h = jax.device_get((ch_d, b1_d, b2_d))
            return (
                np.asarray(ch_h, dtype=np.int32),
                np.arange(self.bc, dtype=np.int32),
                np.asarray(b1_h, dtype=np.float32),
                np.asarray(b2_h, dtype=np.float32),
                rng_key,
            )

        actor_seat = np.asarray(view["actor_seat"], dtype=np.int32)
        rel = (actor_seat - self.hero_seat_mixed) & 3
        bucket_id = np.where(self.is_mixed_lane, rel, 0).astype(np.uint8)
        flat_u32, counts4, overflow, gids0, gids1, gids2, gids3 = (
            pool.pack_rollout_step_flat_3opp_u32(
                cohort, bucket_id, self.b_h, self.b_o, self.b_o, self.b_o
            )
        )
        if not bool(overflow):
            flat_arr = np.array(flat_u32, copy=True) if self.is_cpu else flat_u32
            flat_d = jax.device_put(flat_arr, self.sharding)
            ch_h_d, b1_d, b2_d, ch_o0_d, ch_o1_d, ch_o2_d, rng_key = self._mixed_flat4_jit(
                self.hero_params,
                self.opp3_inf[0],
                self.opp3_inf[1],
                self.opp3_inf[2],
                flat_d,
                rng_key,
                explore=explore,
                no_explore_south4=no_exp_s4,
            )
            ch_h, b1_h, b2_h, ch_o0, ch_o1, ch_o2 = jax.device_get(
                (ch_h_d, b1_d, b2_d, ch_o0_d, ch_o1_d, ch_o2_d)
            )
            c0, c1, c2, c3 = (int(counts4[0]), int(counts4[1]), int(counts4[2]), int(counts4[3]))
            chosen_local = np.zeros((self.bc,), dtype=np.int32)
            g0 = np.asarray(gids0[:c0], dtype=np.int32)
            if c0 > 0:
                chosen_local[g0] = np.asarray(ch_h[:c0], dtype=np.int32)
            if c1 > 0:
                chosen_local[np.asarray(gids1[:c1], dtype=np.int32)] = np.asarray(
                    ch_o0[:c1], dtype=np.int32
                )
            if c2 > 0:
                chosen_local[np.asarray(gids2[:c2], dtype=np.int32)] = np.asarray(
                    ch_o1[:c2], dtype=np.int32
                )
            if c3 > 0:
                chosen_local[np.asarray(gids3[:c3], dtype=np.int32)] = np.asarray(
                    ch_o2[:c3], dtype=np.int32
                )
            return (
                chosen_local,
                g0,
                np.asarray(b1_h[:c0], dtype=np.float32),
                np.asarray(b2_h[:c0], dtype=np.float32),
                rng_key,
            )

        # Exact fallback on rare bucket overflow: run Hero + opponents on full Bc batch.
        raw_ov: tuple[np.ndarray, ...] = (
            view["tok_pub_pad128_u16"],
            view["events_u32"],
            view["event_lens"],
            view["desc_bk"],
            view["legal_counts"],
        )
        if self.is_v73:
            raw_ov = (*raw_ov, view["tok_ext_u16"], view["cand_feat_u16"])
        if self.is_cpu:
            raw_ov = tuple(np.array(x, copy=True) for x in raw_ov)
        dev_ov = jax.device_put(raw_ov, self.sharding)
        if self.is_v73:
            tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cf_d = dev_ov
        else:
            tok_d, ev_d, el_d, db_d, lc_d = dev_ov
            tok_ext_d, cf_d = None, None
        ch_h_d, b1_d, b2_d, rng_key = self._selfplay_jit(
            self.hero_params,
            tok_d,
            ev_d,
            el_d,
            db_d,
            lc_d,
            rng_key,
            tok_ext_d,
            cf_d,
            explore=explore,
            no_explore_south4=no_exp_s4,
        )
        ch_full = np.asarray(jax.device_get(ch_h_d), dtype=np.int32)
        b1_full = np.asarray(jax.device_get(b1_d), dtype=np.float32)
        b2_full = np.asarray(jax.device_get(b2_d), dtype=np.float32)
        for o_idx in range(3):
            mask_o = bucket_id == (o_idx + 1)
            if bool(np.any(mask_o)):
                o_is_v73 = int(self.opp3_cfgs[o_idx].wire_version) >= WIRE_VERSION_V73
                ch_o_all = np.asarray(
                    jax.device_get(
                        self._opp_full_jit(
                            self.opp3_inf[o_idx],
                            tok_d,
                            ev_d,
                            el_d,
                            db_d,
                            lc_d,
                            tok_ext_d if o_is_v73 else None,
                            cf_d if o_is_v73 else None,
                            o_cfg=self.opp3_cfgs[o_idx],
                        )
                    ),
                    dtype=np.int32,
                )
                ch_full[mask_o] = ch_o_all[mask_o]
        hero_gids = np.flatnonzero(bucket_id == 0).astype(np.int32)
        return ch_full, hero_gids, b1_full[hero_gids], b2_full[hero_gids], rng_key


def _process_train_hero_tick(
    *,
    mext: Any,
    pool: Any,
    sp: Any,
    vgrp: Any,
    cohort: int,
    view: dict[str, Any],
    chosen_local: np.ndarray,
    hero_gids: np.ndarray,
    b1_probs_h: np.ndarray,
    b2_wait_probs_h: np.ndarray,
    collector: HanchanCollector,
    u4_np: np.ndarray,
    rng: np.random.Generator,
    belief_mix_frac: float,
    belief_p_riichi: float = 0.60,
    defensive_frac: float,
    defensive_temp: float,
    b2_logit_bias: float,
    true_ron_subsample: float,
    tick_seq: int,
) -> tuple[int, int, int]:
    """Build training transitions (belief-world + live-Ron + safe non-chosen anchor) for Hero `lc>=2`."""
    if hero_gids.size == 0:
        return 0, 0, 0
    lc_all = np.asarray(view["legal_counts"], dtype=np.int32)
    keep_mask = lc_all[hero_gids] >= 2
    if not bool(np.any(keep_mask)):
        return 0, 0, 0

    sel_pos = np.flatnonzero(keep_mask)
    sel_gids = hero_gids[sel_pos]
    n_sel = int(sel_gids.size)
    b1_sel = b1_probs_h[sel_pos]
    b2_sel = b2_wait_probs_h[sel_pos]

    tok_pub = np.array(view["tok_pub_pad128_u16"][sel_gids], dtype=np.uint16, copy=True)
    priv_ext = np.array(view["priv_extra_u16"][sel_gids], dtype=np.uint16, copy=True)
    is_v73_view = ("tok_ext_u16" in view) and ("cand_feat_u16" in view)
    tok_ext = (
        np.array(view["tok_ext_u16"][sel_gids], dtype=np.uint16, copy=True) if is_v73_view else None
    )
    cf_sel = np.asarray(view["cand_feat_u16"][sel_gids], dtype=np.uint16) if is_v73_view else None
    events = np.array(view["events_u32"][sel_gids], dtype=np.uint32, copy=True)
    ev_lens = np.array(view["event_lens"][sel_gids], dtype=np.int32, copy=True)
    desc_sel = np.asarray(view["desc_bk"][sel_gids], dtype=np.int8)
    aid_sel = np.asarray(view["cand_action_id_bk"][sel_gids], dtype=np.int32)
    lc_sel = lc_all[sel_gids]
    ch_sel = chosen_local[sel_gids]
    seat_sel = np.asarray(view["actor_seat"][sel_gids], dtype=np.int32)
    ar_sel = np.arange(n_sel, dtype=np.int32)
    chosen_desc = np.array(desc_sel[ar_sel, ch_sel], dtype=np.int8, copy=True)
    chosen_cf = (
        np.array(cf_sel[ar_sel, ch_sel], dtype=np.uint16, copy=True) if cf_sel is not None else None
    )

    slice_flags = extract_slice_flags_np(tok_pub)
    p_bel = compute_belief_sample_probs(
        slice_flags,
        belief_mix_frac=belief_mix_frac,
        belief_p_riichi=belief_p_riichi,
        belief_p_hard=0.45,
    )
    is_bel = rng.random(n_sel) < p_bel

    fatal_desc = chosen_desc.copy()
    has_fatal = np.zeros((n_sel,), dtype=np.bool_)
    safe_desc = chosen_desc.copy()
    has_safe_nc = np.zeros((n_sel,), dtype=np.bool_)
    fatal_cf = chosen_cf.copy() if chosen_cf is not None else None
    safe_cf = chosen_cf.copy() if chosen_cf is not None else None
    u_ron_cf = np.zeros((n_sel,), dtype=np.float32)
    p_base4 = np.zeros((n_sel, 4), dtype=np.float32)
    u_lo = float(np.min(u4_np)) + 1.0e-4
    u_hi = float(np.max(u4_np)) - 1.0e-4
    base_seed = ((tick_seq + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    bel_idx = np.flatnonzero(is_bel)
    n_bel = int(bel_idx.size)
    if n_bel > 0:
        sb_bel = [pool.get_state_bytes(cohort, int(sel_gids[i])) for i in bel_idx.tolist()]
        gb_bel = np.ascontiguousarray(extract_genbutsu_np(tok_pub[bel_idx]), dtype=np.uint8)
        b1_bel = np.ascontiguousarray(b1_sel[bel_idx], dtype=np.float32)
        b2_bel = np.ascontiguousarray(b2_sel[bel_idx], dtype=np.float32)
        is_def_bel = rng.random(n_bel) < float(defensive_frac)
        worlds_bel = np.zeros((n_bel, 1, 4, 37), dtype=np.uint8)
        wvalid_bel = np.zeros((n_bel, 1), dtype=np.uint8)

        for def_flag, def_cnt in ((False, 0), (True, 1)):
            sub_loc = np.flatnonzero(is_def_bel == def_flag)
            if sub_loc.size == 0:
                continue
            sb_sub = [sb_bel[j] for j in sub_loc.tolist()]
            sw = mext.sample_conserved_worlds_b1_b2_batch(
                sp,
                sb_sub,
                b1_probs=np.ascontiguousarray(b1_bel[sub_loc], dtype=np.float32),
                b2_wait_probs=np.ascontiguousarray(b2_bel[sub_loc], dtype=np.float32),
                K=1,
                seed=(base_seed ^ (0xD1B54A32D192ED03 if def_flag else 0xA24BAED4963EE407))
                & ((1 << 64) - 1),
                defensive_temp=float(defensive_temp),
                defensive_count=def_cnt,
                genbutsu_3x34=np.ascontiguousarray(gb_bel[sub_loc], dtype=np.uint8),
                enable_non_riichi_shanten_match=True,
                b2_logit_bias=float(b2_logit_bias),
            )
            worlds_bel[sub_loc] = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
            wvalid_bel[sub_loc] = np.asarray(sw["world_valid"], dtype=np.uint8)

        inj = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_bel,
            worlds_bel,
            world_valid=wvalid_bel,
            seed=(base_seed ^ 0x517CC1B727220A95) & ((1 << 64) - 1),
            payoff=u4_np,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=True,
        )
        pe_bel = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
        di_bel = np.asarray(inj["deal_in_prob"], dtype=np.float32)
        rud_bel = np.asarray(inj["ron_util_delta"], dtype=np.float32)
        rud5_bel = np.asarray(inj["ron_util_delta_red5"], dtype=np.float32)

        for j, i_pos in enumerate(bel_idx.tolist()):
            if int(wvalid_bel[j, 0]) > 0:
                priv_ext[i_pos] = pe_bel[j, 0]
            else:
                is_bel[i_pos] = False
                continue
            lc_i = int(lc_sel[i_pos])
            ch_i = int(ch_sel[i_pos])
            safe_slots = [
                k
                for k in range(lc_i)
                if k != ch_i
                and is_action_safe_ron(int(aid_sel[i_pos, k]), desc_sel[i_pos, k], di_bel[j])
            ]
            if safe_slots:
                k_safe = safe_slots[int(rng.integers(0, len(safe_slots)))]
                has_safe_nc[i_pos] = True
                safe_desc[i_pos] = desc_sel[i_pos, k_safe]
                if safe_cf is not None and cf_sel is not None:
                    safe_cf[i_pos] = cf_sel[i_pos, k_safe]
            found, f_slot, f_rud = find_worst_fatal_ron(
                aid_sel[i_pos],
                desc_sel[i_pos],
                lc_i,
                di_bel[j],
                rud_bel[j],
                rud5_bel[j],
            )
            if found:
                v_out = vgrp.eval_state_bytes(sb_bel[j], payoff=u4_np)
                hero_s = int(seat_sel[i_pos]) & 3
                base_u = float(v_out["util"][hero_s])
                has_fatal[i_pos] = True
                fatal_desc[i_pos] = desc_sel[i_pos, f_slot]
                if fatal_cf is not None and cf_sel is not None:
                    fatal_cf[i_pos] = cf_sel[i_pos, f_slot]
                u_ron_cf[i_pos] = float(np.clip(base_u + f_rud, u_lo, u_hi))
                p_base4[i_pos] = np.asarray(v_out["probs"][hero_s], dtype=np.float32)

    # Fast O(1) true-world wait check for both safe non-chosen sampling and live-Ron hits.
    true_idx = np.flatnonzero(~is_bel)
    if true_idx.size > 0:
        b2_u64 = np.asarray(view["b2_wait_u64"][sel_gids[true_idx]], dtype=np.uint64)
        any_wait = b2_u64[:, 0] | b2_u64[:, 1] | b2_u64[:, 2]
        d_true = desc_sel[true_idx]
        lc_true = lc_sel[true_idx]
        ch_true = ch_sel[true_idx]
        slot_k_all = np.arange(32, dtype=np.int32)[None, :]
        slot_ok_t = slot_k_all < lc_true[:, None]
        kinds_t = d_true[:, :, DESC_COL_KIND].astype(np.int32)
        faces_t = d_true[:, :, DESC_COL_PRIMARY_FACE].astype(np.int32)
        is_disc_t = (
            slot_ok_t
            & (
                (kinds_t == KIND_DISCARD)
                | (kinds_t == KIND_TSUMOGIRI)
                | (kinds_t == KIND_RIICHI_DISCARD)
            )
            & (faces_t >= 0)
            & (faces_t < 34)
        )
        safe_f_t = np.clip(faces_t, 0, 33).astype(np.uint64)
        hits_wait_t = is_disc_t & (((any_wait[:, None] >> safe_f_t) & np.uint64(1)) != np.uint64(0))
        safe_nc_mask_t = slot_ok_t & (slot_k_all != ch_true[:, None]) & (~hits_wait_t)
        has_safe_t, picked_safe_t = pick_random_safe_nonchosen_from_mask(safe_nc_mask_t, rng)
        has_safe_nc[true_idx] = has_safe_t
        if bool(np.any(has_safe_t)):
            hit_t = np.flatnonzero(has_safe_t)
            safe_desc[true_idx[hit_t]] = d_true[hit_t, picked_safe_t[hit_t]]
            if safe_cf is not None and cf_sel is not None:
                cf_true = cf_sel[true_idx]
                safe_cf[true_idx[hit_t]] = cf_true[hit_t, picked_safe_t[hit_t]]

        ron_hit_loc = np.flatnonzero(np.any(hits_wait_t, axis=-1))
        if ron_hit_loc.size > 0:
            if true_ron_subsample < 1.0:
                ron_hit_loc = ron_hit_loc[rng.random(ron_hit_loc.size) < true_ron_subsample]
            if ron_hit_loc.size > 0:
                ron_pos = true_idx[ron_hit_loc]
                ron_gids = sel_gids[ron_pos]
                sb_ron = [pool.get_state_bytes(cohort, int(g)) for g in ron_gids.tolist()]
                w_true = np.ascontiguousarray(
                    view["b1_cd1_u8"][ron_gids, None, :, :], dtype=np.uint8
                )
                inj_t = mext.inject_worlds_priv_extra_and_dealin_batch(
                    sp,
                    sb_ron,
                    w_true,
                    seed=(base_seed ^ 0x94D049BB133111EB) & ((1 << 64) - 1),
                    payoff=u4_np,
                    compute_dealin=True,
                    compute_ron_util=True,
                    encode_priv_extra=False,
                )
                di_t = np.asarray(inj_t["deal_in_prob"], dtype=np.float32)
                rud_t = np.asarray(inj_t["ron_util_delta"], dtype=np.float32)
                rud5_t = np.asarray(inj_t["ron_util_delta_red5"], dtype=np.float32)
                for j, i_pos in enumerate(ron_pos.tolist()):
                    found, f_slot, f_rud = find_worst_fatal_ron(
                        aid_sel[i_pos],
                        desc_sel[i_pos],
                        int(lc_sel[i_pos]),
                        di_t[j],
                        rud_t[j],
                        rud5_t[j],
                    )
                    if found:
                        v_out = vgrp.eval_state_bytes(sb_ron[j], payoff=u4_np)
                        hero_s = int(seat_sel[i_pos]) & 3
                        base_u = float(v_out["util"][hero_s])
                        has_fatal[i_pos] = True
                        fatal_desc[i_pos] = desc_sel[i_pos, f_slot]
                        if fatal_cf is not None and cf_sel is not None:
                            fatal_cf[i_pos] = cf_sel[i_pos, f_slot]
                        u_ron_cf[i_pos] = float(np.clip(base_u + f_rud, u_lo, u_hi))
                        p_base4[i_pos] = np.asarray(v_out["probs"][hero_s], dtype=np.float32)

    for i_pos in range(n_sel):
        g = int(sel_gids[i_pos])
        seat = int(seat_sel[i_pos]) & 3
        rec = _PendingTransition(
            actor_seat=seat,
            ds_prefix_at_t=float(collector.kyoku_ds_prefix[cohort, g, seat]),
            tok_pub_u16=tok_pub[i_pos],
            priv_extra_u16=priv_ext[i_pos],
            events_u32=events[i_pos],
            event_lens=int(ev_lens[i_pos]),
            chosen_desc_i8=chosen_desc[i_pos],
            fatal_desc_i8=fatal_desc[i_pos],
            has_fatal_ron=bool(has_fatal[i_pos]),
            safe_desc_i8=safe_desc[i_pos],
            has_safe_nc=bool(has_safe_nc[i_pos]),
            is_belief=bool(is_bel[i_pos]),
            u_ron_cf=float(u_ron_cf[i_pos]),
            p_base4=p_base4[i_pos],
            slice_flags=int(slice_flags[i_pos]),
            tok_ext_u16=(tok_ext[i_pos] if tok_ext is not None else None),
            chosen_cand_feat_u16=(chosen_cf[i_pos] if chosen_cf is not None else None),
            fatal_cand_feat_u16=(fatal_cf[i_pos] if fatal_cf is not None else None),
            safe_cand_feat_u16=(safe_cf[i_pos] if safe_cf is not None else None),
        )
        collector.add_record(cohort, g, rec)

    return n_sel, int(np.sum(is_bel)), int(np.sum(has_fatal))


def collect_paired_val_dataset(
    *,
    mext: Any,
    tables_dir: str,
    sp: Any,
    actor_runner: _RolloutActorRunner,
    u4_np: np.ndarray,
    val_hanchans: int,
    val_k_worlds: int,
    max_val_states: int,
    batch_per_cohort: int,
    num_threads: int,
    defensive_frac: float,
    defensive_temp: float,
    b2_logit_bias: float,
    seed: int,
    rng_key: jax.Array,
    wire_version: int = WIRE_VERSION_V72,
) -> tuple[PairedValDataset, jax.Array]:
    """Collect a zero-leakage paired validation dataset from independent complete hanchans."""
    t0 = time.perf_counter()
    bc = int(batch_per_cohort)
    is_v73 = int(wire_version) >= WIRE_VERSION_V73
    val_pool = _make_tpu_pool(
        mext,
        str(tables_dir),
        batch_per_cohort=bc,
        num_cohorts=1,
        num_threads=int(num_threads),
        seed=int(seed) ^ 0x56414C01,
        privq_factorization_a=True,
        wire_version=int(wire_version),
    )
    val_pool.reset_cohort(0, True, True)
    val_collector = HanchanCollector(1, bc)
    val_seat_per_lane = np.arange(bc, dtype=np.int32) & 3
    ar_bc = np.arange(bc, dtype=np.int32)
    zero_p4 = np.zeros((4,), dtype=np.float32)

    completed_hanchans: list[tuple[list[_PendingTransition], np.ndarray]] = []
    target_hanchans = max(1, int(val_hanchans))

    while len(completed_hanchans) < target_hanchans:
        view = val_pool.views(0)
        chosen_local, hero_gids, b1_h, b2_h, rng_key = actor_runner.step_actions(
            val_pool, 0, view, rng_key, explore=False
        )
        lc_all = np.asarray(view["legal_counts"], dtype=np.int32)
        seat_all = np.asarray(view["actor_seat"], dtype=np.int32)
        if hero_gids.size > 0:
            # Record 1 designated Hero seat per hanchan so all val_hanchans contribute evenly.
            keep = (lc_all[hero_gids] >= 2) & (seat_all[hero_gids] == val_seat_per_lane[hero_gids])
            if bool(np.any(keep)):
                sel_pos = np.flatnonzero(keep)
                sel_gids = hero_gids[sel_pos]
                tok_sub = np.array(view["tok_pub_pad128_u16"][sel_gids], dtype=np.uint16, copy=True)
                priv_sub = np.array(view["priv_extra_u16"][sel_gids], dtype=np.uint16, copy=True)
                tok_ext_sub = (
                    np.array(view["tok_ext_u16"][sel_gids], dtype=np.uint16, copy=True)
                    if is_v73
                    else None
                )
                cf_sub = (
                    np.array(view["cand_feat_u16"][sel_gids], dtype=np.uint16, copy=True)
                    if is_v73
                    else None
                )
                ev_sub = np.array(view["events_u32"][sel_gids], dtype=np.uint32, copy=True)
                el_sub = np.array(view["event_lens"][sel_gids], dtype=np.int32, copy=True)
                desc_sub = np.array(view["desc_bk"][sel_gids], dtype=np.int8, copy=True)
                aid_sub = np.array(view["cand_action_id_bk"][sel_gids], dtype=np.int32, copy=True)
                b1_true_sub = np.array(view["b1_cd1_u8"][sel_gids], dtype=np.uint8, copy=True)
                sf_sub = extract_slice_flags_np(tok_sub)
                for j, g in enumerate(sel_gids.tolist()):
                    seat = int(seat_all[g]) & 3
                    ch_k = int(chosen_local[g])
                    ch_d = desc_sub[j, ch_k].copy()
                    ch_cf = cf_sub[j, ch_k].copy() if cf_sub is not None else None
                    rec = _PendingTransition(
                        actor_seat=seat,
                        ds_prefix_at_t=float(val_collector.kyoku_ds_prefix[0, g, seat]),
                        tok_pub_u16=tok_sub[j],
                        priv_extra_u16=priv_sub[j],
                        events_u32=ev_sub[j],
                        event_lens=int(el_sub[j]),
                        chosen_desc_i8=ch_d,
                        fatal_desc_i8=ch_d,
                        has_fatal_ron=False,
                        is_belief=False,
                        u_ron_cf=0.0,
                        p_base4=zero_p4,
                        slice_flags=int(sf_sub[j]),
                        desc_bk=desc_sub[j],
                        cand_action_id_bk=aid_sub[j],
                        legal_counts=int(lc_all[g]),
                        chosen_local=ch_k,
                        state_bytes=val_pool.get_state_bytes(0, g),
                        b1_cd1_u8=b1_true_sub[j],
                        b1_probs=np.array(b1_h[sel_pos[j]], dtype=np.float32, copy=True),
                        b2_wait_probs=np.array(b2_h[sel_pos[j]], dtype=np.float32, copy=True),
                        tok_ext_u16=(tok_ext_sub[j] if tok_ext_sub is not None else None),
                        cand_feat_u16=(cf_sub[j] if cf_sub is not None else None),
                        chosen_cand_feat_u16=ch_cf,
                    )
                    val_collector.add_record(0, g, rec)

        acts = np.ascontiguousarray(view["cand_action_id_bk"][ar_bc, chosen_local], dtype=np.int32)
        val_pool.step_and_encode(0, acts, True, True, skip_compact=True)
        v_next = val_pool.views(0)
        done_list = val_collector.on_post_step(
            0, v_next["ds4_pts"], v_next["kyoku_done"], v_next["term_done"], v_next["term_rank4"]
        )
        for recs_h, trk_h in done_list:
            if np.all((trk_h >= 0) & (trk_h < 4)):
                completed_hanchans.append((recs_h, trk_h))
                if len(completed_hanchans) >= target_hanchans:
                    break

    flat_recs: list[tuple[_PendingTransition, np.ndarray]] = []
    for recs_h, trk_h in completed_hanchans[:target_hanchans]:
        for rec in recs_h:
            flat_recs.append((rec, trk_h))

    val_rng = np.random.default_rng(int(seed) ^ 0x76616C53)
    if max_val_states > 0 and len(flat_recs) > int(max_val_states):
        chosen_idx = val_rng.choice(len(flat_recs), size=int(max_val_states), replace=False)
        chosen_idx.sort()
        flat_recs = [flat_recs[int(i)] for i in chosen_idx.tolist()]

    n_val = len(flat_recs)
    k_val = max(1, int(val_k_worlds))
    tok_pub = np.stack([r.tok_pub_u16 for r, _ in flat_recs], axis=0)
    true_priv = np.stack([r.priv_extra_u16 for r, _ in flat_recs], axis=0)
    tok_ext_val: np.ndarray | None = (
        np.stack([r.tok_ext_u16 for r, _ in flat_recs if r.tok_ext_u16 is not None], axis=0)
        if is_v73
        else None
    )
    cand_feat_val: np.ndarray | None = (
        np.stack([r.cand_feat_u16 for r, _ in flat_recs if r.cand_feat_u16 is not None], axis=0)
        if is_v73
        else None
    )
    ch_cf_val: np.ndarray | None = (
        np.stack(
            [r.chosen_cand_feat_u16 for r, _ in flat_recs if r.chosen_cand_feat_u16 is not None],
            axis=0,
        )
        if is_v73
        else None
    )
    events = np.stack([r.events_u32 for r, _ in flat_recs], axis=0)
    ev_lens = np.array([r.event_lens for r, _ in flat_recs], dtype=np.int32)
    desc_bk = np.stack([r.desc_bk for r, _ in flat_recs if r.desc_bk is not None], axis=0)
    aid_bk = np.stack(
        [r.cand_action_id_bk for r, _ in flat_recs if r.cand_action_id_bk is not None], axis=0
    )
    lcs = np.array([r.legal_counts for r, _ in flat_recs], dtype=np.int32)
    ch_local = np.array([r.chosen_local for r, _ in flat_recs], dtype=np.int32)
    ch_desc = np.stack([r.chosen_desc_i8 for r, _ in flat_recs], axis=0)
    slice_flags = np.array([r.slice_flags for r, _ in flat_recs], dtype=np.uint8)
    sb_all = [r.state_bytes for r, _ in flat_recs if r.state_bytes is not None]
    b1_true = np.stack([r.b1_cd1_u8 for r, _ in flat_recs if r.b1_cd1_u8 is not None], axis=0)
    b1_probs = np.stack([r.b1_probs for r, _ in flat_recs if r.b1_probs is not None], axis=0)
    b2_probs = np.stack(
        [r.b2_wait_probs for r, _ in flat_recs if r.b2_wait_probs is not None], axis=0
    )

    term_rel_rank4 = np.zeros((n_val, 4), dtype=np.int8)
    term_ret_u = np.zeros((n_val,), dtype=np.float32)
    for i, (r, trk) in enumerate(flat_recs):
        s = r.actor_seat & 3
        r0 = int(trk[s])
        term_rel_rank4[i, 0] = r0
        term_rel_rank4[i, 1] = trk[(s + 1) & 3]
        term_rel_rank4[i, 2] = trk[(s + 2) & 3]
        term_rel_rank4[i, 3] = trk[(s + 3) & 3]
        term_ret_u[i] = float(u4_np[r0])

    # True-world DealIn / Ron ground truth (encode_priv_extra=False).
    true_has_fatal = np.zeros((n_val,), dtype=np.bool_)
    true_fatal_slot = np.zeros((n_val,), dtype=np.int32)
    true_fatal_rud = np.zeros((n_val,), dtype=np.float32)
    true_chosen_safe = np.ones((n_val,), dtype=np.bool_)
    true_slot_deals_in = np.zeros((n_val, 32), dtype=np.bool_)
    chunk_sz = 256
    for off in range(0, n_val, chunk_sz):
        end = min(n_val, off + chunk_sz)
        inj_t = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_all[off:end],
            np.ascontiguousarray(b1_true[off:end, None, :, :], dtype=np.uint8),
            seed=(int(seed) ^ (off * 0xBF58476D1CE4E5B9)) & ((1 << 64) - 1),
            payoff=u4_np,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=False,
        )
        di_t = np.asarray(inj_t["deal_in_prob"], dtype=np.float32)
        rud_t = np.asarray(inj_t["ron_util_delta"], dtype=np.float32)
        rud5_t = np.asarray(inj_t["ron_util_delta_red5"], dtype=np.float32)
        for j, i in enumerate(range(off, end)):
            found, f_slot, f_rud = find_worst_fatal_ron(
                aid_bk[i], desc_bk[i], int(lcs[i]), di_t[j], rud_t[j], rud5_t[j]
            )
            true_has_fatal[i] = found
            true_fatal_slot[i] = f_slot if found else int(ch_local[i])
            true_fatal_rud[i] = f_rud
            true_chosen_safe[i] = is_action_safe_ron(
                int(aid_bk[i, ch_local[i]]), ch_desc[i], di_t[j]
            )
            for k in range(int(lcs[i])):
                t34, _ = action_id_to_discard_tile_red5(int(aid_bk[i, k]), desc_bk[i, k])
                if t34 >= 0 and float(di_t[j, t34]) > 0.5:
                    true_slot_deals_in[i, k] = True

    # Sample K belief worlds and compute exact per-world priv_extra + live-Ron labels in chunks.
    def_cnt = resolve_defensive_count(k_val, defensive_frac)
    bel_priv = np.zeros((n_val, k_val, SEQ_LEN, 16), dtype=np.uint16)
    bel_valid = np.zeros((n_val, k_val), dtype=np.bool_)
    bel_has_fatal = np.zeros((n_val, k_val), dtype=np.bool_)
    bel_fatal_desc = np.repeat(ch_desc[:, None, :], k_val, axis=1)
    bel_fatal_cf: np.ndarray | None = (
        np.repeat(ch_cf_val[:, None, :], k_val, axis=1) if ch_cf_val is not None else None
    )
    bel_fatal_rud = np.zeros((n_val, k_val), dtype=np.float32)
    bel_chosen_safe = np.ones((n_val, k_val), dtype=np.bool_)

    gb_all = np.ascontiguousarray(extract_genbutsu_np(tok_pub), dtype=np.uint8)
    for off in range(0, n_val, chunk_sz):
        end = min(n_val, off + chunk_sz)
        c_n = end - off
        sb_c = sb_all[off:end]
        sw = mext.sample_conserved_worlds_b1_b2_batch(
            sp,
            sb_c,
            b1_probs=np.ascontiguousarray(b1_probs[off:end], dtype=np.float32),
            b2_wait_probs=np.ascontiguousarray(b2_probs[off:end], dtype=np.float32),
            K=k_val,
            seed=(int(seed) ^ 0xB1B20001 ^ (off * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1),
            defensive_temp=float(defensive_temp),
            defensive_count=def_cnt,
            genbutsu_3x34=gb_all[off:end],
            enable_non_riichi_shanten_match=True,
            b2_logit_bias=float(b2_logit_bias),
        )
        w_c = np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8)
        wv_c = np.ascontiguousarray(sw["world_valid"], dtype=np.uint8)
        bel_valid[off:end] = wv_c > 0

        # Flatten (c_n, k_val) -> (c_n * k_val, 1) so deal_in & ron_util_delta are exact per world!
        sb_rep = [sb_c[j] for j in range(c_n) for _ in range(k_val)]
        w_flat = np.ascontiguousarray(w_c.reshape(c_n * k_val, 1, 4, 37), dtype=np.uint8)
        wv_flat = np.ascontiguousarray(wv_c.reshape(c_n * k_val, 1), dtype=np.uint8)
        inj_b = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_rep,
            w_flat,
            world_valid=wv_flat,
            seed=(int(seed) ^ 0xDEADBEEF ^ (off * 0x517CC1B727220A95)) & ((1 << 64) - 1),
            payoff=u4_np,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=True,
        )
        pe_b = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16).reshape(c_n, k_val, SEQ_LEN, 16)
        di_b = np.asarray(inj_b["deal_in_prob"], dtype=np.float32).reshape(c_n, k_val, 34)
        rud_b = np.asarray(inj_b["ron_util_delta"], dtype=np.float32).reshape(c_n, k_val, 34)
        rud5_b = np.asarray(inj_b["ron_util_delta_red5"], dtype=np.float32).reshape(c_n, k_val, 3)
        bel_priv[off:end] = pe_b
        for j, i in enumerate(range(off, end)):
            lc_i = int(lcs[i])
            ch_aid = int(aid_bk[i, ch_local[i]])
            for kw in range(k_val):
                if not bel_valid[i, kw]:
                    continue
                found, f_slot, f_rud = find_worst_fatal_ron(
                    aid_bk[i], desc_bk[i], lc_i, di_b[j, kw], rud_b[j, kw], rud5_b[j, kw]
                )
                bel_has_fatal[i, kw] = found
                if found:
                    bel_fatal_desc[i, kw] = desc_bk[i, f_slot]
                    if bel_fatal_cf is not None and cand_feat_val is not None:
                        bel_fatal_cf[i, kw] = cand_feat_val[i, f_slot]
                    bel_fatal_rud[i, kw] = f_rud
                bel_chosen_safe[i, kw] = is_action_safe_ron(ch_aid, ch_desc[i], di_b[j, kw])

    dt = time.perf_counter() - t0
    print(
        f"[privq_calib] paired val set ready: hanchans={target_hanchans} states={n_val} "
        f"K={k_val} true_fatal={int(np.sum(true_has_fatal))} "
        f"bel_fatal_worlds={int(np.sum(bel_has_fatal & bel_valid))} ({dt:.1f}s)",
        flush=True,
    )
    return (
        PairedValDataset(
            tok_pub_u16=tok_pub,
            true_priv_extra_u16=true_priv,
            bel_priv_extra_u16=bel_priv,
            bel_world_valid=bel_valid,
            events_u32=events,
            event_lens=ev_lens,
            desc_bk=desc_bk,
            legal_counts=lcs,
            chosen_local=ch_local,
            chosen_desc_i8=ch_desc,
            term_rel_rank4=term_rel_rank4,
            term_ret_u=term_ret_u,
            slice_flags=slice_flags,
            true_has_fatal_ron=true_has_fatal,
            true_fatal_slot=true_fatal_slot,
            true_fatal_rud=true_fatal_rud,
            true_chosen_is_safe=true_chosen_safe,
            true_slot_deals_in_bk=true_slot_deals_in,
            bel_has_fatal_ron=bel_has_fatal,
            bel_fatal_desc_i8=bel_fatal_desc,
            bel_fatal_rud=bel_fatal_rud,
            bel_chosen_is_safe=bel_chosen_safe,
            num_hanchans=target_hanchans,
            tok_ext_u16=tok_ext_val,
            cand_feat_u16=cand_feat_val,
            chosen_cand_feat_u16=ch_cf_val,
            bel_fatal_cand_feat_u16=bel_fatal_cf,
        ),
        rng_key,
    )


def _pad_chunk_np(arr: np.ndarray, target_b: int) -> np.ndarray:
    n = int(arr.shape[0])
    if n == target_b:
        return np.ascontiguousarray(arr)
    pad = np.repeat(arr[:1], target_b - n, axis=0)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=0))


def _make_val_eval_jits(
    privq_cfg: V72ModelConfig,
    rollout_ops: dict[str, Any],
    u4_d: jax.Array,
) -> tuple[Any, Any]:
    """Compile static-shape true-world (all-K) & belief-world (chosen + fatal) validation JITs."""

    @jax.jit
    def _eval_true_allk_jit(
        p_eval: ParamsDict,
        tok_u16: jax.Array,
        priv_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        desc_bk: jax.Array,
        lc_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        lc_safe = jnp.maximum(lc_i32, jnp.int32(1))
        out = forward_model(
            p_eval,
            privq_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            tokens_ext_bf16=_as_bf16_opt(tok_ext_u16),
            events_u32=ev_u32,
            event_lens=el_i32,
            desc_bk=desc_bk,
            cand_feat_bf16=_as_bf16_opt(cand_feat_u16),
            legal_counts=lc_safe,
            return_dense_bk=True,
            u4=u4_d,
            skip_value_head=False,
            skip_belief_heads=True,
            kernel_ops=rollout_ops,
        )
        assert out.action_logits is not None
        assert out.q_rank4_logits is not None
        assert out.rank4_logits is not None
        return (
            out.action_logits.astype(jnp.float32),
            out.q_rank4_logits.astype(jnp.float32),
            out.rank4_logits.astype(jnp.float32),
        )

    @jax.jit
    def _eval_bel_pair_jit(
        p_eval: ParamsDict,
        tok_u16: jax.Array,
        priv_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        ch_desc: jax.Array,
        fat_desc: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        ch_cf_u16: jax.Array | None = None,
        fat_cf_u16: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        orig_b = int(tok_u16.shape[0])
        out = forward_model(
            p_eval,
            privq_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            tokens_ext_bf16=_as_bf16_opt(tok_ext_u16),
            events_u32=ev_u32,
            event_lens=el_i32,
            chosen_desc_i8=ch_desc,
            chosen_cand_feat_bf16=_as_bf16_opt(ch_cf_u16),
            u4=u4_d,
            skip_value_head=False,
            skip_belief_heads=True,
            kernel_ops=rollout_ops,
        )
        assert out.action_logits is not None and out.rank4_logits is not None
        q_fat, _, _ = _score_chosen_from_encoded(
            p_eval,
            privq_cfg,
            out.encoded,
            fat_desc,
            orig_b=orig_b,
            u4=u4_d,
            chosen_cand_feat_bf16=_as_bf16_opt(fat_cf_u16),
            kernel_ops=rollout_ops,
            fix_qmse_jacobian=False,
        )
        v_probs = jax.nn.softmax(out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1)
        v_u = jnp.sum(v_probs * u4_d[None, :], axis=-1)
        return out.action_logits.astype(jnp.float32), q_fat.astype(jnp.float32), v_u

    return _eval_true_allk_jit, _eval_bel_pair_jit


def _cross_entropy_from_logits_np(logits: np.ndarray, targets: np.ndarray) -> float:
    lg = np.asarray(logits, dtype=np.float64)
    mx = np.max(lg, axis=-1, keepdims=True)
    logp = lg - (mx + np.log(np.sum(np.exp(lg - mx), axis=-1, keepdims=True)))
    tgt = np.clip(np.asarray(targets, dtype=np.int64), 0, lg.shape[-1] - 1)
    flat_lp = logp.reshape(-1, lg.shape[-1])
    flat_t = tgt.reshape(-1)
    return float(-np.mean(flat_lp[np.arange(flat_t.size), flat_t]))


def evaluate_calib_gate(
    params: ParamsDict,
    params_base: ParamsDict,
    val_data: PairedValDataset,
    privq_cfg: V72ModelConfig,
    u4_np: np.ndarray,
    *,
    eval_true_jit: Any,
    eval_bel_jit: Any,
    pack_privq_fn: Any | None,
    eval_mb: int,
    sharding: jax.sharding.SingleDeviceSharding,
    base_ref: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all 4 mandatory offline verification checks on the held-out paired validation set."""
    p_eval = _pack_model_for_rollout(params, pack_privq_fn, sharding)
    n_val = int(val_data.tok_pub_u16.shape[0])
    k_val = int(val_data.bel_priv_extra_u16.shape[1])
    mb = max(1, int(eval_mb))

    has_v73_val = (val_data.tok_ext_u16 is not None) and (val_data.cand_feat_u16 is not None)
    q_true_bk = np.zeros((n_val, 32), dtype=np.float32)
    q_rk4_true_ch = np.zeros((n_val, 4), dtype=np.float32)
    rk4_true = np.zeros((n_val, 4, 4), dtype=np.float32)
    for off in range(0, n_val, mb):
        end = min(n_val, off + mb)
        n_c = end - off
        if has_v73_val:
            assert val_data.tok_ext_u16 is not None and val_data.cand_feat_u16 is not None
            tok_d, pe_d, ev_d, el_d, db_d, lc_d, ext_d, cf_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.tok_pub_u16[off:end], mb),
                    _pad_chunk_np(val_data.true_priv_extra_u16[off:end], mb),
                    _pad_chunk_np(val_data.events_u32[off:end], mb),
                    _pad_chunk_np(val_data.event_lens[off:end], mb),
                    _pad_chunk_np(val_data.desc_bk[off:end], mb),
                    _pad_chunk_np(val_data.legal_counts[off:end], mb),
                    _pad_chunk_np(val_data.tok_ext_u16[off:end], mb),
                    _pad_chunk_np(val_data.cand_feat_u16[off:end], mb),
                ),
                sharding,
            )
            qb_d, qrk_d, r4_d = eval_true_jit(
                p_eval, tok_d, pe_d, ev_d, el_d, db_d, lc_d, ext_d, cf_d
            )
        else:
            tok_d, pe_d, ev_d, el_d, db_d, lc_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.tok_pub_u16[off:end], mb),
                    _pad_chunk_np(val_data.true_priv_extra_u16[off:end], mb),
                    _pad_chunk_np(val_data.events_u32[off:end], mb),
                    _pad_chunk_np(val_data.event_lens[off:end], mb),
                    _pad_chunk_np(val_data.desc_bk[off:end], mb),
                    _pad_chunk_np(val_data.legal_counts[off:end], mb),
                ),
                sharding,
            )
            qb_d, qrk_d, r4_d = eval_true_jit(p_eval, tok_d, pe_d, ev_d, el_d, db_d, lc_d)
        qb_h, qrk_h, r4_h = jax.device_get((qb_d, qrk_d, r4_d))
        q_true_bk[off:end] = np.asarray(qb_h[:n_c], dtype=np.float32)
        ch_loc_c = val_data.chosen_local[off:end]
        q_rk4_true_ch[off:end] = np.asarray(qrk_h[:n_c], dtype=np.float32)[
            np.arange(n_c, dtype=np.int32), ch_loc_c
        ]
        rk4_true[off:end] = np.asarray(r4_h[:n_c], dtype=np.float32)

    ar_val = np.arange(n_val, dtype=np.int32)
    q_true_ch = q_true_bk[ar_val, val_data.chosen_local]
    q_true_fat = q_true_bk[ar_val, val_data.true_fatal_slot]
    r4_hero = rk4_true[:, 0, :].astype(np.float64)
    r4_mx = np.max(r4_hero, axis=-1, keepdims=True)
    r4_ex = np.exp(r4_hero - r4_mx)
    v_true = np.sum((r4_ex / np.sum(r4_ex, axis=-1, keepdims=True)) * u4_np[None, :], axis=-1)

    total_bw = n_val * k_val
    q_bel_ch = np.zeros((total_bw,), dtype=np.float32)
    q_bel_fat = np.zeros((total_bw,), dtype=np.float32)
    v_bel = np.zeros((total_bw,), dtype=np.float32)
    bel_priv_flat = val_data.bel_priv_extra_u16.reshape(total_bw, SEQ_LEN, 16)
    bel_fat_flat = val_data.bel_fatal_desc_i8.reshape(total_bw, 16)
    bel_fat_cf_flat = (
        val_data.bel_fatal_cand_feat_u16.reshape(total_bw, CAND_FEAT_COLS_V73)
        if val_data.bel_fatal_cand_feat_u16 is not None
        else None
    )
    for off in range(0, total_bw, mb):
        end = min(total_bw, off + mb)
        n_c = end - off
        src_i = np.arange(off, end, dtype=np.int32) // k_val
        if (
            has_v73_val
            and val_data.tok_ext_u16 is not None
            and val_data.chosen_cand_feat_u16 is not None
            and bel_fat_cf_flat is not None
        ):
            tok_d, pe_d, ev_d, el_d, ch_d, fat_d, ext_d, ch_cf_d, fat_cf_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.tok_pub_u16[src_i], mb),
                    _pad_chunk_np(bel_priv_flat[off:end], mb),
                    _pad_chunk_np(val_data.events_u32[src_i], mb),
                    _pad_chunk_np(val_data.event_lens[src_i], mb),
                    _pad_chunk_np(val_data.chosen_desc_i8[src_i], mb),
                    _pad_chunk_np(bel_fat_flat[off:end], mb),
                    _pad_chunk_np(val_data.tok_ext_u16[src_i], mb),
                    _pad_chunk_np(val_data.chosen_cand_feat_u16[src_i], mb),
                    _pad_chunk_np(bel_fat_cf_flat[off:end], mb),
                ),
                sharding,
            )
            qc_d, qf_d, vu_d = eval_bel_jit(
                p_eval, tok_d, pe_d, ev_d, el_d, ch_d, fat_d, ext_d, ch_cf_d, fat_cf_d
            )
        else:
            tok_d, pe_d, ev_d, el_d, ch_d, fat_d = jax.device_put(
                (
                    _pad_chunk_np(val_data.tok_pub_u16[src_i], mb),
                    _pad_chunk_np(bel_priv_flat[off:end], mb),
                    _pad_chunk_np(val_data.events_u32[src_i], mb),
                    _pad_chunk_np(val_data.event_lens[src_i], mb),
                    _pad_chunk_np(val_data.chosen_desc_i8[src_i], mb),
                    _pad_chunk_np(bel_fat_flat[off:end], mb),
                ),
                sharding,
            )
            qc_d, qf_d, vu_d = eval_bel_jit(p_eval, tok_d, pe_d, ev_d, el_d, ch_d, fat_d)
        qc_h, qf_h, vu_h = jax.device_get((qc_d, qf_d, vu_d))
        q_bel_ch[off:end] = np.asarray(qc_h[:n_c], dtype=np.float32)
        q_bel_fat[off:end] = np.asarray(qf_h[:n_c], dtype=np.float32)
        v_bel[off:end] = np.asarray(vu_h[:n_c], dtype=np.float32)

    q_bel_ch_2d = q_bel_ch.reshape(n_val, k_val)
    q_bel_fat_2d = q_bel_fat.reshape(n_val, k_val)
    v_bel_2d = v_bel.reshape(n_val, k_val)
    wv = val_data.bel_world_valid
    wv_cnt = np.sum(wv, axis=-1)
    has_wv = wv_cnt > 0
    wv_f = wv.astype(np.float64)
    wv_den = np.maximum(np.sum(wv_f, axis=-1), 1.0)
    q_b1b2_ch = np.sum(q_bel_ch_2d * wv_f, axis=-1) / wv_den
    v_b1b2 = np.sum(v_bel_2d * wv_f, axis=-1) / wv_den

    # Check 1: Belief Optimism Gap
    q_opt_gap = float(np.mean(q_b1b2_ch[has_wv] - q_true_ch[has_wv])) if np.any(has_wv) else 0.0
    v_opt_gap = float(np.mean(v_b1b2[has_wv] - v_true[has_wv])) if np.any(has_wv) else 0.0
    check1_pass = (abs(q_opt_gap) < 0.004) and (abs(v_opt_gap) < 0.004)

    # Check 2: Live-Ron Sensitivity Ratio (true worlds AND b1+b2 worlds)
    m_ron_true = (
        val_data.true_has_fatal_ron
        & val_data.true_chosen_is_safe
        & (val_data.true_fatal_rud < -0.02)
    )
    if bool(np.any(m_ron_true)):
        ron_sens_true = float(
            np.mean(q_true_ch[m_ron_true] - q_true_fat[m_ron_true])
            / max(float(np.mean(-val_data.true_fatal_rud[m_ron_true])), 1.0e-6)
        )
    else:
        ron_sens_true = float("nan")

    m_ron_bel = (
        wv
        & val_data.bel_has_fatal_ron
        & val_data.bel_chosen_is_safe
        & (val_data.bel_fatal_rud < -0.02)
    )
    if bool(np.any(m_ron_bel)):
        ron_sens_bel = float(
            np.mean(q_bel_ch_2d[m_ron_bel] - q_bel_fat_2d[m_ron_bel])
            / max(float(np.mean(-val_data.bel_fatal_rud[m_ron_bel])), 1.0e-6)
        )
    else:
        ron_sens_bel = float("nan")

    check2_pass = (
        (not math.isnan(ron_sens_true))
        and (not math.isnan(ron_sens_bel))
        and (ron_sens_true >= 0.55)
        and (ron_sens_bel >= 0.55)
    )
    check2_pass_soft = (
        (not math.isnan(ron_sens_true))
        and (not math.isnan(ron_sens_bel))
        and (ron_sens_true >= 0.35)
        and (ron_sens_bel >= 0.35)
    )

    # Check 3: Slice Calibration (opp_melds >= 1, opp_riichi, South-4/Oorasu)
    y_true = val_data.term_ret_u.astype(np.float64)
    slices_out: dict[str, float] = {}
    slice_counts: dict[str, int] = {}
    check3_pass = True
    for name, bit in (
        ("opp_meld", SLICE_BIT_OPP_MELD),
        ("opp_riichi", SLICE_BIT_OPP_RIICHI),
        ("south4", SLICE_BIT_SOUTH4),
    ):
        m_s = has_wv & ((val_data.slice_flags & np.uint8(bit)) != 0)
        cnt_s = int(np.sum(m_s))
        slice_counts[name] = cnt_s
        if cnt_s > 0:
            bias = float(np.mean(v_b1b2[m_s] - y_true[m_s]))
            slices_out[name] = bias
            if abs(bias) >= 0.008:
                check3_pass = False
        else:
            slices_out[name] = float("nan")

    # Check 4: No Drift / No Collapse
    v_rk4_ce = _cross_entropy_from_logits_np(rk4_true, val_data.term_rel_rank4)
    q_rk4_ce = _cross_entropy_from_logits_np(q_rk4_true_ch, val_data.term_rel_rank4[:, 0])
    l5_key = f"layers.{privq_cfg.depth - 1}.w_down"
    l5_srank = compute_stable_rank(params[l5_key]) if l5_key in params else 0.0
    param_rms_drift = float(jax.device_get(compute_param_rms_drift(params, params_base)))

    if base_ref is not None and "l5_srank" in base_ref:
        base_l5_srank = float(base_ref["l5_srank"])
    elif params is params_base:
        base_l5_srank = l5_srank
    elif l5_key in params_base:
        base_l5_srank = compute_stable_rank(params_base[l5_key])
    else:
        base_l5_srank = l5_srank
    l5_srank_floor = min(50.0, max(20.0, 0.85 * base_l5_srank))

    if base_ref is None:
        ref_out: dict[str, Any] = {
            "v_rk4_ce": v_rk4_ce,
            "q_rk4_ce": q_rk4_ce,
            "q_true_bk": q_true_bk,
            "l5_srank": base_l5_srank,
        }
        v_ce_delta = 0.0
        q_ce_delta = 0.0
        safe_nonch_rms = 0.0
    else:
        ref_out = base_ref
        v_ce_delta = v_rk4_ce - float(base_ref["v_rk4_ce"])
        q_ce_delta = q_rk4_ce - float(base_ref["q_rk4_ce"])
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        safe_nonch_m = (
            (slot_k < val_data.legal_counts[:, None])
            & (slot_k != val_data.chosen_local[:, None])
            & (~val_data.true_slot_deals_in_bk)
        )
        if bool(np.any(safe_nonch_m)):
            diff_q = q_true_bk[safe_nonch_m] - np.asarray(base_ref["q_true_bk"])[safe_nonch_m]
            safe_nonch_rms = float(np.sqrt(np.mean(diff_q.astype(np.float64) ** 2)))
        else:
            safe_nonch_rms = 0.0

    check4_pass = (
        (v_ce_delta <= 0.005)
        and (q_ce_delta <= 0.005)
        and (safe_nonch_rms < 0.015)
        and (l5_srank >= l5_srank_floor)
    )
    gate_passed = bool(check1_pass and check2_pass and check3_pass and check4_pass)
    gate_passed_soft = bool(check1_pass and check2_pass_soft and check3_pass and check4_pass)

    report: dict[str, Any] = {
        "n_val_states": n_val,
        "val_hanchans": val_data.num_hanchans,
        "val_k_worlds": k_val,
        "check1_belief_q_optimism_gap": q_opt_gap,
        "check1_belief_v_optimism_gap": v_opt_gap,
        "check1_pass": bool(check1_pass),
        "check2_ron_sens_true": ron_sens_true,
        "check2_ron_sens_b1b2": ron_sens_bel,
        "check2_n_ron_true": int(np.sum(m_ron_true)),
        "check2_n_ron_b1b2": int(np.sum(m_ron_bel)),
        "check2_pass": bool(check2_pass),
        "check2_pass_soft": bool(check2_pass_soft),
        "check3_slice_bias_opp_meld": slices_out["opp_meld"],
        "check3_slice_bias_opp_riichi": slices_out["opp_riichi"],
        "check3_slice_bias_south4": slices_out["south4"],
        "check3_slice_counts": slice_counts,
        "check3_pass": bool(check3_pass),
        "check4_v_rk4_ce": v_rk4_ce,
        "check4_q_rk4_ce": q_rk4_ce,
        "check4_v_rk4_ce_delta": v_ce_delta,
        "check4_q_rk4_ce_delta": q_ce_delta,
        "check4_safe_nonchosen_q_rms": safe_nonch_rms,
        "check4_l5_w_down_srank": l5_srank,
        "check4_l5_w_down_srank_floor": l5_srank_floor,
        "check4_param_rms_drift": param_rms_drift,
        "check4_pass": bool(check4_pass),
        "gate_passed": gate_passed,
        "gate_passed_soft": gate_passed_soft,
    }
    return report, ref_out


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


def _print_gate_summary(tag: str, g: dict[str, Any]) -> None:
    print(
        f"[privq_calib] gate({tag}) pass={g['gate_passed']} (soft={g['gate_passed_soft']}) | "
        f"C1(opt_gap Q={g['check1_belief_q_optimism_gap']:+.5f} "
        f"V={g['check1_belief_v_optimism_gap']:+.5f} ok={g['check1_pass']}) | "
        f"C2(ron_sens true={g['check2_ron_sens_true']:.3f} "
        f"b1b2={g['check2_ron_sens_b1b2']:.3f} ok={g['check2_pass']}) | "
        f"C3(meld={g['check3_slice_bias_opp_meld']:+.4f} "
        f"rii={g['check3_slice_bias_opp_riichi']:+.4f} "
        f"s4={g['check3_slice_bias_south4']:+.4f} ok={g['check3_pass']}) | "
        f"C4(dVce={g['check4_v_rk4_ce_delta']:+.5f} dQce={g['check4_q_rk4_ce_delta']:+.5f} "
        f"safeRMS={g['check4_safe_nonchosen_q_rms']:.5f} "
        f"srank={g['check4_l5_w_down_srank']:.1f} ok={g['check4_pass']})",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "ReBeL / piKL 30% belief-world + analytical L_ron_cf PrivQ-Search "
            "calibration fine-tuner on TPU v6e-1."
        )
    )
    ap.add_argument("--actor-ckpt", required=True, help="Frozen Hero actor.eval_ema.safetensors.")
    ap.add_argument("--privq-ckpt", required=True, help="Base privq.ema.safetensors to calibrate.")
    ap.add_argument(
        "--vgrp-ckpt",
        required=True,
        help="H3GRP2 binary (e.g. vgrp_h3grp2_v2_21m_s1.bin) for exact ron_util_delta & base_u.",
    )
    ap.add_argument(
        "--league-opp-ckpts",
        default="",
        help="Optional comma-separated list of up to 3 frozen style exploiter checkpoints.",
    )
    ap.add_argument("--tables-dir", "--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--out-dir", required=True, help="Output directory for ckpt, metrics, gate.")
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
        help="Model architecture preset (or `auto` from ckpt; default: auto).",
    )
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--batch-per-cohort", type=int, default=512)
    ap.add_argument("--num-cohorts", type=int, default=2)
    ap.add_argument("--num-threads", type=int, default=0)
    ap.add_argument("--mb-size", type=int, default=2048)
    ap.add_argument("--decisions-per-gen", type=int, default=65536)
    ap.add_argument("--updates-per-gen", type=int, default=8, help="0 => decisions_per_gen//mb.")
    ap.add_argument("--ring-capacity", type=int, default=262144)
    ap.add_argument("--belief-mix-frac", type=float, default=0.35)
    ap.add_argument(
        "--belief-p-riichi",
        type=float,
        default=0.60,
        help="Target belief-world sampling probability on opp_riichi turns.",
    )
    ap.add_argument("--defensive-frac", type=float, default=0.15)
    ap.add_argument("--defensive-temp", type=float, default=1.35)
    ap.add_argument("--b2-logit-bias", type=float, default=-math.log(4.0))
    ap.add_argument("--true-ron-subsample", type=float, default=1.0)
    ap.add_argument("--ron-cf-weight", type=float, default=0.25)
    ap.add_argument(
        "--safe-anchor-weight",
        type=float,
        default=0.15,
        help="Weight on zero-backbone safe non-chosen relative-Q anchor loss L_safe_anchor.",
    )
    ap.add_argument("--l2-anchor", type=float, default=0.50)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--warmup-gens", type=int, default=8)
    ap.add_argument("--ema-beta", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=72101)
    ap.add_argument("--val-hanchans", type=int, default=256)
    ap.add_argument("--val-k-worlds", type=int, default=16)
    ap.add_argument("--max-val-states", type=int, default=4096)
    ap.add_argument("--temp-explore", type=float, default=0.20)
    ap.add_argument("--temp-explore-frac", type=float, default=0.10)
    s4_exp = ap.add_mutually_exclusive_group()
    s4_exp.add_argument(
        "--no-explore-south4",
        dest="no_explore_south4",
        action="store_true",
        default=True,
        help="Force greedy Hero actions on South-4/Oorasu turns during rollouts (default: True).",
    )
    s4_exp.add_argument(
        "--explore-south4",
        dest="no_explore_south4",
        action="store_false",
        help="Allow temperature exploration on South-4/Oorasu turns during rollouts.",
    )
    ap.add_argument(
        "--use-tier2-pallas",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Tier-2 Pallas Mosaic kernels (default: True on TPU, False on CPU).",
    )
    return ap


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end PrivQ-Search calibration fine-tuning and before/after 4-check gate."""
    mext = _import_mahcu_tpu_ext()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform != "tpu"
    use_tier2 = (not is_cpu) if args.use_tier2_pallas is None else bool(args.use_tier2_pallas)
    if is_cpu:
        use_tier2 = False
    kernel_backend = "tier2" if use_tier2 else "xla"
    tpu_info = detect_tpu_kernel_config(kernel_backend)

    privq_cfg = resolve_model_cfg_from_ckpt(args.privq_ckpt, args.arch, is_priv_qcritic=True)
    actor_cfg = resolve_model_cfg_from_ckpt(args.actor_ckpt, "auto", is_priv_qcritic=False)
    if privq_cfg.wire_version != actor_cfg.wire_version:
        raise ValueError(
            f"privq_ckpt wire_version={privq_cfg.wire_version} != "
            f"actor_ckpt wire_version={actor_cfg.wire_version}; checkpoints must share wire_version."
        )
    wire_version = int(privq_cfg.wire_version)
    privq_arch = privq_cfg.preset
    actor_arch = actor_cfg.preset

    train_ops, rollout_ops = make_kernel_ops(
        tpu_info.backend, directed_graph_bias=privq_cfg.directed_graph_bias
    )
    rollout_ops_by_dir: dict[bool, dict[str, Any]] = {
        bool(privq_cfg.directed_graph_bias): rollout_ops
    }
    if bool(actor_cfg.directed_graph_bias) not in rollout_ops_by_dir:
        _, rollout_ops_by_dir[bool(actor_cfg.directed_graph_bias)] = make_kernel_ops(
            tpu_info.backend, directed_graph_bias=actor_cfg.directed_graph_bias
        )
    actor_rollout_ops = rollout_ops_by_dir[bool(actor_cfg.directed_graph_bias)]

    u4_np = np.ascontiguousarray(payoff_vector("arena"), dtype=np.float32)
    u4_d = jax.device_put(jnp.asarray(u4_np, dtype=jnp.float32), sharding)

    hero_params = load_safetensors_params(args.actor_ckpt, actor_cfg)
    actor_packer = _make_rollout_packer(actor_cfg, actor_rollout_ops)
    hero_params_dev = _pack_model_for_rollout(hero_params, actor_packer, sharding)

    opp_paths = [p.strip() for p in str(args.league_opp_ckpts or "").split(",") if p.strip()][:3]
    opp_cfgs: list[V72ModelConfig] = []
    opp_inf_list: list[Any] = []
    for op_path in opp_paths:
        o_cfg = resolve_model_cfg_from_ckpt(op_path, "auto", is_priv_qcritic=False)
        if int(o_cfg.wire_version) > wire_version:
            raise ValueError(
                f"league_opp ckpt {op_path!r} has wire_version={o_cfg.wire_version} > "
                f"pool wire_version={wire_version}; upgrade actor/privq or pass matching league ckpts."
            )
        o_dir = bool(o_cfg.directed_graph_bias)
        if o_dir not in rollout_ops_by_dir:
            _, rollout_ops_by_dir[o_dir] = make_kernel_ops(
                tpu_info.backend, directed_graph_bias=o_dir
            )
        o_ops = rollout_ops_by_dir[o_dir]
        o_p = load_safetensors_params(op_path, o_cfg)
        o_pack = _make_rollout_packer(o_cfg, o_ops)
        o_dev = _pack_model_for_rollout(o_p, o_pack, sharding)
        opp_cfgs.append(o_cfg)
        opp_inf_list.append(jax.device_put(pack_eval_infer_params(o_dev, o_cfg), sharding))

    privq_host = load_safetensors_params(args.privq_ckpt, privq_cfg)
    # Keep 3 un-aliased device copies so `donate_argnums=(0, 1)` never aliases `params_base`/`ema`.
    params_base = {
        k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in privq_host.items()
    }
    params = {k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in privq_host.items()}
    ema_params = {
        k: jax.device_put(jnp.array(v, copy=True), sharding) for k, v in privq_host.items()
    }
    opt_state_init = init_calib_opt_state(privq_host)
    opt_state = CalibOptState(
        step=jax.device_put(jnp.array(opt_state_init.step, copy=True), sharding),
        adam_m={
            k: jax.device_put(jnp.array(v, copy=True), sharding)
            for k, v in opt_state_init.adam_m.items()
        },
        adam_v={
            k: jax.device_put(jnp.array(v, copy=True), sharding)
            for k, v in opt_state_init.adam_v.items()
        },
    )

    bc = int(args.batch_per_cohort)
    num_cohorts = max(1, int(args.num_cohorts))
    mb_size = int(args.mb_size)
    sp = mext.BeliefSearchPool(
        str(args.tables_dir), batch_size=bc, num_threads=int(args.num_threads)
    )
    sp.load_vgrp(str(args.vgrp_ckpt))
    vgrp = mext.H3Grp2Mlp()
    vgrp.load_file(str(args.vgrp_ckpt))

    actor_runner = _RolloutActorRunner(
        mext=mext,
        actor_cfg=actor_cfg,
        hero_params_dev=hero_params_dev,
        opp_cfgs=opp_cfgs,
        opp_inf_list=opp_inf_list,
        rollout_ops=actor_rollout_ops,
        opp_ops_by_dir=rollout_ops_by_dir,
        batch_per_cohort=bc,
        temp_explore=float(args.temp_explore),
        temp_explore_frac=float(args.temp_explore_frac),
        sharding=sharding,
        is_cpu=is_cpu,
        no_explore_south4=bool(args.no_explore_south4),
    )

    privq_packer = _make_rollout_packer(privq_cfg, rollout_ops)
    eval_true_jit, eval_bel_jit = _make_val_eval_jits(privq_cfg, rollout_ops, u4_d)

    rng_key = jax.device_put(jax.random.PRNGKey(int(args.seed) ^ 0xCA11B001), sharding)
    np_rng = np.random.default_rng(int(args.seed))

    print(
        f"[privq_calib] arch={privq_arch} actor_arch={actor_arch} "
        f"privq_params={count_params(params):,} backend={tpu_info.backend} "
        f"device={tpu_info.chip_name} league_opps={len(opp_paths)} "
        f"gens={args.gens} mb={mb_size} bel_mix={args.belief_mix_frac:.2f} "
        f"bel_rii={args.belief_p_riichi:.2f} ron_w={args.ron_cf_weight:.2f} "
        f"safe_w={args.safe_anchor_weight:.2f} l2_anchor={args.l2_anchor:.4f} "
        f"no_exp_s4={args.no_explore_south4} temp={args.temp_explore:.2f}@{args.temp_explore_frac:.2f}",
        flush=True,
    )

    val_data, rng_key = collect_paired_val_dataset(
        mext=mext,
        tables_dir=str(args.tables_dir),
        sp=sp,
        actor_runner=actor_runner,
        u4_np=u4_np,
        val_hanchans=int(args.val_hanchans),
        val_k_worlds=int(args.val_k_worlds),
        max_val_states=int(args.max_val_states),
        batch_per_cohort=bc,
        num_threads=int(args.num_threads),
        defensive_frac=float(args.defensive_frac),
        defensive_temp=float(args.defensive_temp),
        b2_logit_bias=float(args.b2_logit_bias),
        seed=int(args.seed),
        rng_key=rng_key,
        wire_version=wire_version,
    )
    gate_before, base_ref = evaluate_calib_gate(
        params_base,
        params_base,
        val_data,
        privq_cfg,
        u4_np,
        eval_true_jit=eval_true_jit,
        eval_bel_jit=eval_bel_jit,
        pack_privq_fn=privq_packer,
        eval_mb=mb_size,
        sharding=sharding,
        base_ref=None,
    )
    _print_gate_summary("BEFORE", gate_before)

    donate_kw: dict[str, Any] = {"donate_argnums": (0, 1)} if (not is_cpu) else {}

    @functools.partial(jax.jit, **donate_kw)
    def _train_step_jit(
        p: ParamsDict,
        opt: CalibOptState,
        p_base: ParamsDict,
        batch: dict[str, jax.Array],
        lr_j: jax.Array,
    ) -> tuple[ParamsDict, CalibOptState, dict[str, jax.Array]]:
        return calib_train_step(
            p,
            opt,
            p_base,
            privq_cfg,
            batch,
            u4_d,
            lr=lr_j,
            ron_cf_weight=float(args.ron_cf_weight),
            safe_anchor_weight=float(args.safe_anchor_weight),
            l2_anchor=float(args.l2_anchor),
            max_grad_norm=0.5,
            kernel_ops=train_ops,
        )

    ema_jit = jax.jit(lambda e, p: update_ema(e, p, float(args.ema_beta)))
    drift_jit = jax.jit(compute_param_rms_drift)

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
        train_pool.reset_cohort(c, True, True)

    collector = HanchanCollector(num_cohorts, bc)
    ring = CalibRingBuffer(int(args.ring_capacity), wire_version=wire_version)
    ar_bc = np.arange(bc, dtype=np.int32)
    pending_step: list[Future[Any] | None] = [None] * num_cohorts

    preempt = {"requested": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        preempt["requested"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    tick_seq = 0
    cohort_cursor = 0
    total_decisions = 0
    total_hanchans = 0
    gens_completed = 0
    updates_per_gen = (
        int(args.updates_per_gen)
        if int(args.updates_per_gen) > 0
        else max(1, int(args.decisions_per_gen) // mb_size)
    )
    ticks_per_gen = max(1, (int(args.decisions_per_gen) + bc - 1) // bc)
    min_ring_fill = min(int(args.ring_capacity), max(mb_size * 4, int(args.decisions_per_gen) // 2))
    l5_key = f"layers.{privq_cfg.depth - 1}.w_down"

    def _run_one_rollout_tick(pool_exec: ThreadPoolExecutor) -> tuple[int, int]:
        nonlocal tick_seq, cohort_cursor, rng_key, total_hanchans
        c = cohort_cursor
        cohort_cursor = (cohort_cursor + 1) % num_cohorts
        # MahCuTpuPool shares one C++ WorkPool across cohorts; drain any in-flight
        # step_and_encode before calling pack_rollout_step_flat_3opp_u32.
        for k in range(num_cohorts):
            fut_k = pending_step[k]
            if fut_k is not None:
                fut_k.result()
                pending_step[k] = None
                v_post = train_pool.views(k)
                done_h = collector.on_post_step(
                    k,
                    v_post["ds4_pts"],
                    v_post["kyoku_done"],
                    v_post["term_done"],
                    v_post["term_rank4"],
                )
                for recs_h, trk_h in done_h:
                    ring.append_hanchan(recs_h, trk_h, u4_np)
                    total_hanchans += 1

        view = train_pool.views(c)
        chosen_local, hero_gids, b1_h, b2_h, rng_key = actor_runner.step_actions(
            train_pool,
            c,
            view,
            rng_key,
            explore=True,
            no_explore_south4=bool(args.no_explore_south4),
        )
        n_hero_rec, _, _ = _process_train_hero_tick(
            mext=mext,
            pool=train_pool,
            sp=sp,
            vgrp=vgrp,
            cohort=c,
            view=view,
            chosen_local=chosen_local,
            hero_gids=hero_gids,
            b1_probs_h=b1_h,
            b2_wait_probs_h=b2_h,
            collector=collector,
            u4_np=u4_np,
            rng=np_rng,
            belief_mix_frac=float(args.belief_mix_frac),
            belief_p_riichi=float(args.belief_p_riichi),
            defensive_frac=float(args.defensive_frac),
            defensive_temp=float(args.defensive_temp),
            b2_logit_bias=float(args.b2_logit_bias),
            true_ron_subsample=float(args.true_ron_subsample),
            tick_seq=tick_seq,
        )
        tick_seq += 1
        acts = np.ascontiguousarray(view["cand_action_id_bk"][ar_bc, chosen_local], dtype=np.int32)
        pending_step[c] = pool_exec.submit(train_pool.step_and_encode, c, acts, True, True, True)
        return bc, n_hero_rec

    with ThreadPoolExecutor(max_workers=1) as pool_exec:
        try:
            # Prime ring buffer with completed hanchans before Gen 1 so every gen has full batches.
            t_prime = time.perf_counter()
            while ring.size < min_ring_fill and (not preempt["requested"]):
                _run_one_rollout_tick(pool_exec)
            print(
                f"[privq_calib] ring primed: size={ring.size:,} hanchans={total_hanchans} "
                f"ticks={tick_seq} ({time.perf_counter() - t_prime:.1f}s)",
                flush=True,
            )

            t_train_start = time.perf_counter()
            for gen in range(1, int(args.gens) + 1):
                if preempt["requested"]:
                    break
                t_gen = time.perf_counter()
                gen_decisions = 0
                for _ in range(ticks_per_gen):
                    step_dec, _ = _run_one_rollout_tick(pool_exec)
                    gen_decisions += step_dec
                    total_decisions += step_dec

                lr_val = cosine_gen_lr(
                    gen,
                    total_gens=int(args.gens),
                    warmup_gens=int(args.warmup_gens),
                    peak_lr=float(args.lr),
                    min_lr=float(args.min_lr),
                )
                lr_d = jax.device_put(jnp.float32(lr_val), sharding)
                aux_acc: dict[str, float] = {
                    "loss_total": 0.0,
                    "l_v_rk4": 0.0,
                    "l_q_rk4": 0.0,
                    "l_q_mse": 0.0,
                    "l_v_hlg": 0.0,
                    "l_ron_cf": 0.0,
                    "l_safe_anchor": 0.0,
                    "fatal_ron_frac": 0.0,
                    "safe_nc_frac": 0.0,
                    "belief_frac": 0.0,
                    "grad_norm": 0.0,
                }
                nf_cnt = 0
                for _ in range(updates_per_gen):
                    mb_np = ring.sample_batch(np_rng, mb_size)
                    mb_d = jax.device_put(mb_np, sharding)
                    params, opt_state, aux_d = _train_step_jit(
                        params, opt_state, params_base, mb_d, lr_d
                    )
                    aux_h = {k: float(v) for k, v in jax.device_get(aux_d).items()}
                    if aux_h["nonfinite"] > 0.5:
                        nf_cnt += 1
                    for k in aux_acc:
                        aux_acc[k] += aux_h[k]

                if nf_cnt < updates_per_gen:
                    ema_params = ema_jit(ema_params, params)
                inv_u = 1.0 / float(max(1, updates_per_gen))
                for k in aux_acc:
                    aux_acc[k] *= inv_u

                l5_srank = compute_stable_rank(ema_params[l5_key]) if l5_key in ema_params else 0.0
                param_drift = float(jax.device_get(drift_jit(ema_params, params_base)))
                gen_wall = max(time.perf_counter() - t_gen, 1.0e-6)
                elapsed = max(time.perf_counter() - t_train_start, 1.0e-6)
                dec_per_sec = float(gen_decisions) / gen_wall
                gens_completed = gen

                row = {
                    "gen": gen,
                    "decisions": total_decisions,
                    "decisions_per_sec": dec_per_sec,
                    "lr": lr_val,
                    "loss_total": aux_acc["loss_total"],
                    "l_v_rk4": aux_acc["l_v_rk4"],
                    "l_q_rk4": aux_acc["l_q_rk4"],
                    "l_q_mse": aux_acc["l_q_mse"],
                    "l_v_hlg": aux_acc["l_v_hlg"],
                    "l_ron_cf": aux_acc["l_ron_cf"],
                    "l_safe_anchor": aux_acc["l_safe_anchor"],
                    "fatal_ron_frac": aux_acc["fatal_ron_frac"],
                    "safe_nc_frac": aux_acc["safe_nc_frac"],
                    "belief_frac": aux_acc["belief_frac"],
                    "grad_norm": aux_acc["grad_norm"],
                    "nonfinite": nf_cnt,
                    "l5_srank": l5_srank,
                    "param_rms_drift": param_drift,
                    "ring_size": ring.size,
                    "hanchans_completed": total_hanchans,
                    "gen_wall_s": gen_wall,
                    "elapsed_s": elapsed,
                }
                _append_jsonl(metrics_path, row, fsync=(gen == int(args.gens)))
                if gen == 1 or gen % 10 == 0 or gen == int(args.gens):
                    print(
                        f"[privq_calib] gen={gen:3d}/{args.gens} dec={total_decisions:,} "
                        f"dec/s={dec_per_sec:,.0f} lr={lr_val:.2e} "
                        f"loss={aux_acc['loss_total']:.4f} ron_cf={aux_acc['l_ron_cf']:.4f} "
                        f"safe={aux_acc['l_safe_anchor']:.5f} fat={aux_acc['fatal_ron_frac']:.3f} "
                        f"bel={aux_acc['belief_frac']:.3f} gn={aux_acc['grad_norm']:.3f} "
                        f"nf={nf_cnt} srank={l5_srank:.1f} drift={param_drift:.5f}",
                        flush=True,
                    )
        finally:
            for c_i, fut in enumerate(pending_step):
                if fut is not None:
                    fut.result()
                    pending_step[c_i] = None

    gate_after, _ = evaluate_calib_gate(
        ema_params,
        params_base,
        val_data,
        privq_cfg,
        u4_np,
        eval_true_jit=eval_true_jit,
        eval_bel_jit=eval_bel_jit,
        pack_privq_fn=privq_packer,
        eval_mb=mb_size,
        sharding=sharding,
        base_ref=base_ref,
    )
    _print_gate_summary("AFTER", gate_after)

    git_sha = get_git_sha()
    ckpt_path = out_dir / "privq.search_calib.ema.safetensors"
    save_safetensors_params(
        ckpt_path,
        ema_params,
        privq_factorization_a=True,
        cfg=privq_cfg,
        metadata={
            "privq_search_calib": "true",
            "arch": privq_arch,
            "enable_event_gru": "1" if privq_cfg.enable_event_gru else "0",
            "enable_s3_equiv": "1" if privq_cfg.enable_s3_equiv else "0",
            "directed_graph_bias": "1" if privq_cfg.directed_graph_bias else "0",
            "enable_boardmix": "1" if privq_cfg.enable_boardmix else "0",
            "enable_cand_direct": "0",
            "belief_mix_frac": f"{float(args.belief_mix_frac):.4f}",
            "belief_p_riichi": f"{float(args.belief_p_riichi):.4f}",
            "defensive_frac": f"{float(args.defensive_frac):.4f}",
            "defensive_temp": f"{float(args.defensive_temp):.4f}",
            "b2_logit_bias": f"{float(args.b2_logit_bias):.8f}",
            "ron_cf_weight": f"{float(args.ron_cf_weight):.4f}",
            "safe_anchor_weight": f"{float(args.safe_anchor_weight):.4f}",
            "l2_anchor": f"{float(args.l2_anchor):.6f}",
            "no_explore_south4": "true" if bool(args.no_explore_south4) else "false",
            "temp_explore": f"{float(args.temp_explore):.4f}",
            "temp_explore_frac": f"{float(args.temp_explore_frac):.4f}",
            "gate_passed": "true" if gate_after["gate_passed"] else "false",
            "gate_passed_soft": "true" if gate_after["gate_passed_soft"] else "false",
            "parent_privq_path": str(args.privq_ckpt),
            "actor_ckpt": str(args.actor_ckpt),
            "vgrp_ckpt": str(args.vgrp_ckpt),
            "gens_completed": str(gens_completed),
            "git_sha": git_sha,
        },
    )

    gate_payload = {
        "before": gate_before,
        "after": gate_after,
        "ckpt_path": str(ckpt_path),
        "gens_completed": gens_completed,
        "total_decisions": total_decisions,
        "total_hanchans": total_hanchans,
        "git_sha": git_sha,
        "config": dict(vars(args)),
    }
    _write_json_atomic(out_dir / "calib_gate.json", gate_payload)
    print(f"[privq_calib] saved calibrated checkpoint -> {ckpt_path}", flush=True)
    return gate_payload


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 1
    try:
        run_calibration(args)
        exit_code = 0
    finally:
        (out_dir / "train.exitcode").write_text(f"{exit_code}\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
