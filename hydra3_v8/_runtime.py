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
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as cf_wait
from dataclasses import dataclass, field
from functools import lru_cache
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

ROLLOUT_BUCKETS: tuple[int, ...] = (
    24,
    48,
    96,
    128,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    2560,
    3072,
    3584,
    4096,
    4608,
    5120,
    5632,
    6144,
)
INFONCE_G_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 192, 256)
_GENBUTSU_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98)
_ORPHANS_13: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_IS_ORPHAN_34: np.ndarray = np.isin(np.arange(34, dtype=np.int32), _ORPHANS_13)
_H3GRP2_MAGIC: bytes = b"H3GRP2\x00\x00"
_H3GRP2_TOTAL_BYTES: int = 91772
_DEFAULT_VGRP_PATHS: tuple[str, ...] = (
    "/content/assets/vgrp_h3grp2.bin",
    "v7/v7.2/assets/vgrp_h3grp2.bin",
)
DESC_COL_KIND: int = 1
DESC_COL_PRIMARY_FACE: int = 3
DESC_COL_PRIMARY_RED: int = 4
DESC_COL_FROM_DRAW: int = 5
KIND_DISCARD: int = 1
KIND_TSUMOGIRI: int = 2
KIND_RIICHI_DISCARD: int = 3
KIND_CHI: int = 4
KIND_PON: int = 5
KIND_DAIMINKAN: int = 6
KIND_ANKAN: int = 7
KIND_KAKAN: int = 8
KIND_RON: int = 9
KIND_TSUMO: int = 10
TOK_TILE_COL_SEEN4: int = 12
TOK_TILE_COL_IS_MIN_D_SH: int = 22
TOK_HERO_SEAT_ROW: int = 34
TOK_OPP_SEAT_SLICE: slice = slice(35, 38)
TOK_SEAT_COL_IS_DEALER: int = 4
TOK_SEAT_COL_RANK_4TH: int = 23
TOK_SEAT_COL_RIICHI_V71: int = 26
TOK_SEAT_COL_MELD_COUNT_V71: int = 32
TOK_SEAT_COL_OPEN_MELD_COUNT: int = 33
TOK_SEAT_COL_MELD_COUNT: int = 93
TOK_SEAT_COL_RIICHI: int = 94
TOK_MATCH_ROW: int = 38
TOK_MATCH_COL_IS_OORASU: int = 9
TOK_MATCH_COL_IS_OVERTIME: int = 10
TOK_MATCH_COL_IS_HAITEI: int = 17
TOK_MATCH_COL_OORASU_SUB30K: int = 97
TOK_MATCH_COL_IS_SOUTH4_PLUS: int = 107
TOK_MATCH_COL_CERT_BOTTOM: int = 114
TOK_MATCH_COL_CERT_TOP: int = 115
TOK_MATCH_COL_STILL_4TH_ENDS: int = 116
_POP8: np.ndarray = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _build_tile_adj_34() -> np.ndarray:
    adj = np.eye(34, dtype=np.float32)
    for suit in range(3):
        base = suit * 9
        for r in range(9):
            if r >= 1:
                adj[base + r, base + r - 1] = 0.75
            if r <= 7:
                adj[base + r, base + r + 1] = 0.75
            if r >= 2:
                adj[base + r, base + r - 2] = 0.35
            if r <= 6:
                adj[base + r, base + r + 2] = 0.35
    return adj


_TILE_ADJ_34: np.ndarray = _build_tile_adj_34()


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


_HAS_BITWISE_COUNT: bool = hasattr(np, "bitwise_count")


def _popcount_u32(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint32)
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(u).astype(np.float32)
    b = np.ascontiguousarray(u).view(np.uint8).reshape(*u.shape, 4)
    return np.sum(_POP8[b], axis=-1, dtype=np.uint32).astype(np.float32)


def resolve_vgrp_ckpt_path(
    vgrp_ckpt: str = "",
    *,
    search_paths: Sequence[Path] | None = None,
    validate_header: bool = True,
) -> Path:
    """Resolve and validate the `H3GRP2` `V_GRP` binary; fail fast if missing or corrupt."""
    explicit = str(vgrp_ckpt or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"V_GRP checkpoint (--vgrp-ckpt) not found: {path}. "
                "Hydra v8 refuses to fall back to an untrained analytical formula."
            )
    else:
        root = Path(__file__).resolve().parents[1]
        p0, p1 = Path(_DEFAULT_VGRP_PATHS[0]), Path(_DEFAULT_VGRP_PATHS[1])
        cands = (
            tuple(Path(p).expanduser() for p in search_paths)
            if search_paths is not None
            else (p0, p1, root / p1)
        )
        found = next((c for c in cands if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"V_GRP checkpoint not found in ({', '.join(map(str, cands))}); pass --vgrp-ckpt."
            )
        path = found

    if validate_header:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            magic = fh.read(len(_H3GRP2_MAGIC))
        if size != _H3GRP2_TOTAL_BYTES or magic != _H3GRP2_MAGIC:
            raise ValueError(
                f"Unloadable V_GRP checkpoint {path}: expected {_H3GRP2_TOTAL_BYTES}B "
                f"with magic {_H3GRP2_MAGIC!r}, got {size}B with magic {magic!r}"
            )
    return path


def is_nwm_b2_meta(meta: Mapping[str, str] | None) -> bool:
    """Return True when checkpoint metadata uses normalized wait-mass (`norm_wait_mass`) b2."""
    return str((meta or {}).get("b2_mode", "")).strip().lower() == "norm_wait_mass"


def decode_b2_wait_probs_jax(logits: Any, *, is_nwm: bool) -> Any:
    """Decode `b2_wait_logits [..., 34]` to wait probs (`NWM` simplex vs legacy `sigmoid`)."""
    import jax
    import jax.numpy as jnp

    z_f32 = logits.astype(jnp.float32)
    if is_nwm:
        lse = jax.nn.logsumexp(z_f32, axis=-1, keepdims=True)
        log_z = jnp.logaddexp(jnp.float32(0.0), lse)
        return jnp.exp(z_f32 - log_z)
    return jax.nn.sigmoid(z_f32)


def b1_sinkhorn_probs_from_logits(b1_logits: Any, tok_pub_bf16: Any) -> Any:
    """Convert gauge-variant `b1_logits [B, 4, 37]` to exact Sinkhorn zone probs `[B, 4, 37]`."""
    import jax.numpy as jnp
    from hydra3_tpu.model import b1_sinkhorn
    from jax import lax

    tok_arr = jnp.asarray(tok_pub_bf16)
    tok_f = (
        lax.bitcast_convert_type(tok_arr, jnp.bfloat16).astype(jnp.float32)
        if tok_arr.dtype == jnp.uint16
        else tok_arr.astype(jnp.float32)
    )
    unseen_34 = jnp.clip(jnp.round(tok_f[:, :34, 5] * jnp.float32(4.0)), 0.0, 4.0)
    red_idx = jnp.asarray((4, 13, 22), dtype=jnp.int32)
    red_seen = (tok_f[:, red_idx, 1] > jnp.float32(0.5)) | (tok_f[:, red_idx, 6] > jnp.float32(0.5))
    unseen_red = jnp.minimum(
        jnp.where(red_seen, jnp.float32(0.0), jnp.float32(1.0)),
        unseen_34[:, red_idx],
    )
    unseen_blk5 = jnp.clip(unseen_34[:, red_idx] - unseen_red, 0.0, 3.0)
    col_sums = jnp.concatenate(
        [unseen_34.at[:, red_idx].set(unseen_blk5), unseen_red],
        axis=-1,
    )

    opp_mc = jnp.clip(jnp.round(tok_f[:, 35:38, 32] * jnp.float32(4.0)), 0.0, 4.0)
    opp_sz = jnp.clip(jnp.float32(13.0) - jnp.float32(3.0) * opp_mc, 0.0, 13.0)
    tot_u = jnp.sum(col_sums, axis=-1, keepdims=True)
    opp_sum = jnp.sum(opp_sz, axis=-1, keepdims=True)
    has_u = tot_u > jnp.float32(0.0)
    scale = jnp.where(
        has_u & (opp_sum > tot_u),
        tot_u / jnp.maximum(opp_sum, jnp.float32(1.0)),
        jnp.where(has_u, jnp.float32(1.0), jnp.float32(0.0)),
    )
    opp_sz_eff = opp_sz * scale
    wall_sz = jnp.where(
        has_u,
        jnp.maximum(tot_u - jnp.sum(opp_sz_eff, axis=-1, keepdims=True), jnp.float32(0.0)),
        jnp.float32(0.0),
    )
    row_sums = jnp.concatenate([opp_sz_eff, wall_sz], axis=-1)

    p_mat = b1_sinkhorn(b1_logits.astype(jnp.float32), row_sums, col_sums)
    return jnp.where(
        col_sums[:, None, :] > jnp.float32(0.0),
        p_mat / jnp.maximum(col_sums[:, None, :], jnp.float32(1.0)),
        jnp.float32(0.25),
    )


def resolve_b2_logit_bias(
    hero_meta: Mapping[str, str] | None = None,
    infonce_meta: Mapping[str, str] | None = None,
) -> float:
    """Resolve `b2_logit_bias = -ln(b2_pos_weight)` from Hero metadata first (`0.0` for NWM)."""
    if is_nwm_b2_meta(hero_meta):
        return 0.0
    if hero_meta is not None and "b2_pos_weight" in hero_meta:
        pw = float(hero_meta["b2_pos_weight"])
        if math.isfinite(pw) and pw > 0.0:
            val = -math.log(pw)
            return 0.0 if val == 0.0 else val
    if (
        infonce_meta is not None
        and "b2_logit_bias" in infonce_meta
        and str(infonce_meta.get("b2_is_nwm", "")).strip().lower() != "true"
        and not is_nwm_b2_meta(infonce_meta)
    ):
        val = float(infonce_meta["b2_logit_bias"])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite b2_logit_bias={val!r} in InfoNCE metadata")
        return val
    return -math.log(4.0)


def resolve_b2_danger_logit_bias(
    hero_meta: Mapping[str, str] | None = None,
    infonce_meta: Mapping[str, str] | None = None,
) -> float:
    """Resolve `b2_danger` logit bias from Hero metadata first, else wait bias."""
    if hero_meta is not None and "b2_danger_pos_weight" in hero_meta:
        pw = float(hero_meta["b2_danger_pos_weight"])
        if math.isfinite(pw) and pw > 0.0:
            val = -math.log(pw)
            return 0.0 if val == 0.0 else val
    return resolve_b2_logit_bias(hero_meta=hero_meta, infonce_meta=infonce_meta)


def resolve_infonce_score_offset_mode(
    infonce_meta: Mapping[str, str] | None = None,
) -> str:
    """Resolve normalized InfoNCE training `score_offset_mode` metadata (Lean Theorem #111).

    Pre-Wave-74 checkpoints trained under `defensive_mis` or `joint_dfa_lpl/scarcity_seq`
    did not stamp `score_offset_mode` and trained with ratio-only (`-log(r_mix/r_0)` / `0`)
    offsets; infer `"ratio_only"` for those legacy checkpoints so deployment avoids
    double-counting `log_w_base`, while keeping Wave-24 `legacy`/`constructive` untouched.
    """
    if not infonce_meta:
        return ""
    raw_mode = str(infonce_meta.get("score_offset_mode") or "").strip().lower()
    if raw_mode:
        return raw_mode
    proposal_mode = str(infonce_meta.get("proposal_mode") or "").strip().lower()
    joint_dfa_mode = str(infonce_meta.get("joint_dfa_mode") or "").strip().lower()
    if proposal_mode == "defensive_mis" or (
        proposal_mode == "joint_dfa_lpl" and joint_dfa_mode == "scarcity_seq"
    ):
        return "ratio_only"
    return ""


def weighted_pair_se_np(diff: np.ndarray, p_w: np.ndarray, n_eff: float) -> float:
    """Weighted Kish-ESS paired standard error of `E_w[diff]`."""
    if n_eff <= 1.0 + 1.0e-9:
        return 0.0
    mu = float(np.dot(p_w, diff))
    var = float(np.dot(p_w, (diff - mu) ** 2))
    return math.sqrt(max(0.0, var / max(n_eff - 1.0, 1.0e-12)))


def paired_crn_se_vs_prior_np(
    q_acc_g: np.ndarray,
    best_g: int,
    w_worlds: np.ndarray,
    *,
    prior_idx: int = 0,
    ctrl_worlds_g: np.ndarray | None = None,
) -> float:
    """Paired CRN SE of `Q[best_g] - Q[prior_idx]` across all shared finite worlds."""
    bg, pi = int(best_g), int(prior_idx)
    if bg == pi:
        return 0.0
    qa = np.asarray(q_acc_g, dtype=np.float64)
    ww = np.asarray(w_worlds, dtype=np.float64)
    shared = np.isfinite(qa[bg]) & np.isfinite(qa[pi])
    n_sh = int(np.sum(shared))
    if n_sh < 2:
        return 0.0
    w_sh = ww[shared]
    w_sum = float(np.sum(w_sh))
    if w_sum <= 0.0:
        w_sh = np.ones((n_sh,), dtype=np.float64)
        w_sum = float(n_sh)
    p_sh = w_sh / w_sum
    n_eff = 1.0 / max(float(np.sum(p_sh * p_sh)), 1.0e-30)
    if ctrl_worlds_g is not None:
        cw = np.asarray(ctrl_worlds_g, dtype=np.float64)
        diff = (qa[bg, shared] - cw[bg, shared]) - (qa[pi, shared] - cw[pi, shared])
    else:
        diff = qa[bg, shared] - qa[pi, shared]
    return weighted_pair_se_np(diff, p_sh, n_eff)


def _twin_collapse_mask_and_logits_np(
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
    logits: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(is_dup [B, K], merged_logits [B, K])` merging twin mass via `logaddexp`."""
    lg = np.asarray(logits, dtype=np.float32)
    b_sz, k_max = int(lg.shape[0]), int(lg.shape[1])
    if valid_mask is None:
        lc = np.asarray(legal_counts, dtype=np.int32)
        act_ok = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    else:
        act_ok = np.asarray(valid_mask, dtype=bool)
    kind = np.asarray(desc_bk[:, :, DESC_COL_KIND], dtype=np.int32)
    from_draw = np.asarray(desc_bk[:, :, DESC_COL_FROM_DRAW], dtype=np.int32)
    is_dup = np.zeros((b_sz, k_max), dtype=bool)
    has_ts = act_ok & (
        (kind == KIND_TSUMOGIRI) | ((kind == KIND_RIICHI_DISCARD) & (from_draw == 1))
    )
    ts_rows = np.flatnonzero(np.any(has_ts, axis=-1))
    if ts_rows.size == 0:
        return is_dup, lg
    k_s = kind[ts_rows]
    f_s = np.asarray(desc_bk[ts_rows, :, DESC_COL_PRIMARY_FACE], dtype=np.int32)
    r_s = np.asarray(desc_bk[ts_rows, :, DESC_COL_PRIMARY_RED], dtype=np.int32)
    fd_s = from_draw[ts_rows]
    ok_s = act_ok[ts_rows]
    lg_s = lg[ts_rows]
    opp_disc = ((k_s[:, :, None] == KIND_DISCARD) & (k_s[:, None, :] == KIND_TSUMOGIRI)) | (
        (k_s[:, :, None] == KIND_TSUMOGIRI) & (k_s[:, None, :] == KIND_DISCARD)
    )
    rii_ted = (k_s == KIND_RIICHI_DISCARD) & (fd_s == 0)
    rii_ts = (k_s == KIND_RIICHI_DISCARD) & (fd_s == 1)
    opp_rii = (rii_ted[:, :, None] & rii_ts[:, None, :]) | (
        rii_ts[:, :, None] & rii_ted[:, None, :]
    )
    opp_kind = opp_disc | opp_rii
    same_tile = (
        (f_s[:, :, None] >= 0)
        & (f_s[:, :, None] == f_s[:, None, :])
        & (r_s[:, :, None] == r_s[:, None, :])
    )
    is_twin_ij = ok_s[:, :, None] & ok_s[:, None, :] & opp_kind & same_tile
    idx_k = np.arange(k_max, dtype=np.int32)
    other_beats = (lg_s[:, None, :] > lg_s[:, :, None]) | (
        (lg_s[:, None, :] == lg_s[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None])
    )
    lose_by_ij = is_twin_ij & other_beats
    dup_s = np.any(lose_by_ij, axis=-1)
    is_dup[ts_rows] = dup_s
    if not bool(np.any(dup_s)):
        return is_dup, lg

    merged = lg.copy()
    r_loc, lose_i, win_i = np.nonzero(lose_by_ij)
    for rl, li, wi in zip(r_loc.tolist(), lose_i.tolist(), win_i.tolist()):
        row = int(ts_rows[rl])
        merged[row, wi] = np.float32(np.logaddexp(float(merged[row, wi]), float(lg[row, li])))
    return is_dup, merged


def same_tile_discard_twin_mask_np(
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
    logits: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return `[B, K]` bool mask of lower-logit same-tile `(DISCARD, TSUMOGIRI)` twins."""
    is_dup, _ = _twin_collapse_mask_and_logits_np(desc_bk, legal_counts, logits, valid_mask)
    return is_dup


def apply_root_agari_and_twin_gate_np(
    logits: np.ndarray,
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
    tok_pub_128: np.ndarray | None,
    *,
    agari_certified: bool = True,
    collapse_red5_dominated: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified pre-search root gate: RC-7 `AgariOrder.CERTIFIED` + same-tile twin collapse.

    When `collapse_red5_dominated=True`, additionally collapses dominated red-5 discards into
    co-occurring black-5 discards (separately in dama vs Riichi groups) via `logaddexp`, skipping
    Oorasu sub-30k West-entry sashikomi rows (`tok[:, 38, 97] > 0.5`).

    Returns `(eff_logits [B, K], chosen [B], has_cert_top [B], eff_valid_cnt [B])`.
    """
    lg = np.asarray(logits, dtype=np.float32)
    b_sz, k_max = int(lg.shape[0]), int(lg.shape[1])
    lc = np.asarray(legal_counts, dtype=np.int32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    kind = np.asarray(desc_bk[:, :, DESC_COL_KIND], dtype=np.int32)
    tok = None if tok_pub_128 is None else np.asarray(tok_pub_128)

    if agari_certified and tok is not None and tok.ndim == 3 and tok.shape[-1] >= 117:
        is_cb_tsumo = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM]) > 0.5
        hero_riichi = _bf16_u16_to_f32(tok[:, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI]) > 0.5
        is_haitei = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI]) > 0.5
        is_cb_ron = (
            (_bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS]) > 0.5)
            & (~hero_riichi)
            & (~is_haitei)
        )
        raw_cb = (
            valid
            & (lc[:, None] >= 2)
            & (
                ((kind == KIND_TSUMO) & is_cb_tsumo[:, None])
                | ((kind == KIND_RON) & is_cb_ron[:, None])
            )
        )
        suppress_cb = raw_cb & np.any(valid & (~raw_cb), axis=-1, keepdims=True)
        is_ct = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_TOP]) > 0.5
        ct_ok = valid & ((kind == KIND_RON) | (kind == KIND_TSUMO)) & is_ct[:, None]
        has_ct = np.any(ct_ok, axis=-1)
    else:
        suppress_cb = np.zeros((b_sz, k_max), dtype=bool)
        ct_ok = np.zeros((b_sz, k_max), dtype=bool)
        has_ct = np.zeros((b_sz,), dtype=bool)

    act_ok = valid & (~suppress_cb)
    is_dup, merged_lg = _twin_collapse_mask_and_logits_np(desc_bk, lc, lg, valid_mask=act_ok)
    eff_valid = act_ok & (~is_dup)

    if collapse_red5_dominated and b_sz > 0:
        skip_row = (
            _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K]) > 0.5
            if (
                tok is not None
                and tok.ndim == 3
                and tok.shape[1] > TOK_MATCH_ROW
                and tok.shape[-1] > TOK_MATCH_COL_OORASU_SUB30K
            )
            else np.zeros((b_sz,), dtype=bool)
        )
        face = np.asarray(desc_bk[:, :, DESC_COL_PRIMARY_FACE], dtype=np.int32)
        red = np.asarray(desc_bk[:, :, DESC_COL_PRIMARY_RED], dtype=np.int32)
        is_f5 = (face == 4) | (face == 13) | (face == 22)
        cand_rows = np.flatnonzero((~skip_row) & np.any(eff_valid & is_f5 & (red == 1), axis=-1))
        if cand_rows.size > 0:
            if merged_lg is lg:
                merged_lg = lg.copy()
            for row in cand_rows.tolist():
                ev_r, k_r, f_r, r_r = eff_valid[row], kind[row], face[row], red[row]
                for grp_m in (
                    (k_r == KIND_DISCARD) | (k_r == KIND_TSUMOGIRI),
                    k_r == KIND_RIICHI_DISCARD,
                ):
                    g_ok = ev_r & grp_m
                    if not bool(np.any(g_ok & (r_r == 1))):
                        continue
                    for f5 in (4, 13, 22):
                        f_ok = g_ok & (f_r == f5)
                        ws = np.flatnonzero(f_ok & (r_r == 0))
                        rs = np.flatnonzero(f_ok & (r_r == 1))
                        if ws.size > 0 and rs.size > 0:
                            w = int(ws[int(np.argmax(merged_lg[row, ws]))])
                            for r_idx in rs.tolist():
                                eff_valid[row, r_idx] = False
                                merged_lg[row, w] = np.float32(
                                    np.logaddexp(
                                        float(merged_lg[row, w]), float(merged_lg[row, r_idx])
                                    )
                                )

    eff_logits = np.where(eff_valid, merged_lg, np.float32(-1.0e30))
    chosen_norm = np.argmax(eff_logits, axis=-1).astype(np.int32)
    if bool(np.any(has_ct)):
        chosen_ct = np.argmax(np.where(ct_ok, lg, np.float32(-1.0e30)), axis=-1).astype(np.int32)
        chosen = np.where(has_ct, chosen_ct, chosen_norm).astype(np.int32)
    else:
        chosen = chosen_norm
    eff_valid_cnt = np.sum(eff_valid, axis=-1).astype(np.int32)
    return eff_logits, chosen, has_ct, eff_valid_cnt


def extract_top2_cand_tile_mask_np(
    desc_bk_h: np.ndarray, h_cands: Sequence[np.ndarray]
) -> np.ndarray:
    """Build `[G, 34]` float32 mask of Hero's top-2 shortlist discard tile faces."""
    g_sz = len(h_cands)
    mask = np.zeros((g_sz, 34), dtype=np.float32)
    if g_sz == 0:
        return mask
    db = np.asarray(desc_bk_h, dtype=np.int32)
    for g, cs in enumerate(h_cands):
        for slot in cs[:2].tolist():
            kind = int(db[g, slot, DESC_COL_KIND])
            face = int(db[g, slot, DESC_COL_PRIMARY_FACE])
            if kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD) and 0 <= face < 34:
                mask[g, face] = 1.0
    return mask


def extract_shortlist_tile_faces_np(
    desc_bk_h: np.ndarray, h_cands: Sequence[np.ndarray], *, max_m: int = 4
) -> np.ndarray:
    """Build `[G, M]` int32 distinct shortlisted discard tile faces (`0..33`, `-1` for pad)."""
    g_sz = len(h_cands)
    m_cap = max(0, int(max_m))
    if g_sz == 0 or m_cap == 0:
        return np.full((g_sz, 0), -1, dtype=np.int32)
    db = np.asarray(desc_bk_h, dtype=np.int32)
    per_row: list[list[int]] = []
    m_out = 0
    for g, cs in enumerate(h_cands):
        row_f: list[int] = []
        seen_f: set[int] = set()
        for slot in np.asarray(cs, dtype=np.int32).tolist():
            kind = int(db[g, slot, DESC_COL_KIND])
            face = int(db[g, slot, DESC_COL_PRIMARY_FACE])
            if (
                kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD)
                and 0 <= face < 34
                and face not in seen_f
            ):
                seen_f.add(face)
                row_f.append(face)
                if len(row_f) >= m_cap:
                    break
        per_row.append(row_f)
        m_out = max(m_out, len(row_f))
    faces = np.full((g_sz, m_out), -1, dtype=np.int32)
    for g, row_f in enumerate(per_row):
        if row_f:
            faces[g, : len(row_f)] = row_f
    return faces


def extract_shortlist_has_non_discard_np(
    desc_bk_h: np.ndarray, h_cands: Sequence[np.ndarray]
) -> np.ndarray:
    """Return `[G]` bool mask True iff root `g` mixes >=1 valid discard and >=1 non-discard."""
    g_sz = len(h_cands)
    out = np.zeros((g_sz,), dtype=bool)
    if g_sz == 0:
        return out
    db = np.asarray(desc_bk_h, dtype=np.int32)
    for g, cs in enumerate(h_cands):
        has_disc = False
        has_non_disc = False
        for slot in np.asarray(cs, dtype=np.int32).tolist():
            kind = int(db[g, slot, DESC_COL_KIND])
            face = int(db[g, slot, DESC_COL_PRIMARY_FACE])
            if kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD) and 0 <= face < 34:
                has_disc = True
            else:
                has_non_disc = True
            if has_disc and has_non_disc:
                out[g] = True
                break
    return out


def _tile_mask_to_shortlist_faces_np(cand_tile_mask: np.ndarray, *, max_m: int = 4) -> np.ndarray:
    """Convert `[G, 34]` candidate tile mask into `[G, M]` int32 tile faces (`-1` padded)."""
    cm = np.asarray(cand_tile_mask)
    g_sz = int(cm.shape[0])
    m_cap = max(0, int(max_m))
    if g_sz == 0 or m_cap == 0:
        return np.full((g_sz, 0), -1, dtype=np.int32)
    rows_faces = [np.flatnonzero(cm[g] > 0.5)[:m_cap] for g in range(g_sz)]
    m_out = max((int(r.size) for r in rows_faces), default=0)
    out = np.full((g_sz, m_out), -1, dtype=np.int32)
    for g, r in enumerate(rows_faces):
        if r.size > 0:
            out[g, : int(r.size)] = r.astype(np.int32)
    return out


def _softmax_valid_p_norm_np(
    wv_raw: np.ndarray,
    lw_final: np.ndarray,
    temp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact masked softmax `(p_norm [G, K], has_mass [G], valid_mask [G, K])`."""
    wv_in = np.asarray(wv_raw, dtype=np.uint8)
    lw_in = np.asarray(lw_final, dtype=np.float64)
    valid = (wv_in > 0) & np.isfinite(lw_in)
    n_v = np.sum(valid, axis=1)
    has_valid = n_v > 0
    inv_temp = 1.0 / max(float(temp), 1.0e-6)
    with np.errstate(invalid="ignore", over="ignore"):
        scaled = np.where(valid, lw_in * inv_temp, -np.inf)
        mx_raw = np.max(scaled, axis=1, keepdims=True)
        mx = np.where(has_valid[:, None] & np.isfinite(mx_raw), mx_raw, 0.0)
        diff = np.where(valid, scaled - mx, -700.0)
        ex = np.where(valid, np.exp(np.clip(diff, -700.0, 0.0)), 0.0)
    se = np.sum(ex, axis=1, keepdims=True)
    p_soft = np.where(valid & (se > 1.0e-300), ex / np.maximum(se, 1.0e-300), 0.0)
    p_eff = np.where(
        has_valid[:, None] & (se <= 1.0e-300),
        np.where(valid, 1.0 / np.maximum(n_v[:, None], 1), 0.0),
        p_soft,
    )
    row_sums = np.sum(p_eff, axis=1)
    has_mass = row_sums > 0.0
    p_norm = np.where(has_mass[:, None], p_eff / np.maximum(row_sums[:, None], 1.0e-300), 0.0)
    return p_norm, has_mass, valid


def _resolve_shortlist_faces_np(
    g_cnt: int,
    shortlist_tile_faces: np.ndarray | None,
    cand_tile_mask: np.ndarray | None,
) -> np.ndarray:
    """Resolve `[G, M_sl]` int32 shortlist discard tile faces from explicit faces or 34-tile mask."""
    if shortlist_tile_faces is not None:
        return np.ascontiguousarray(shortlist_tile_faces, dtype=np.int32)
    if cand_tile_mask is not None:
        return _tile_mask_to_shortlist_faces_np(cand_tile_mask, max_m=4)
    return np.full((g_cnt, 0), -1, dtype=np.int32)


def _populate_residual_cv_ctx_np(
    ctx_out: dict[str, Any],
    p_norm: np.ndarray,
    has_mass: np.ndarray,
    ctrl_all: np.ndarray,
    sel_idx: np.ndarray,
    sl_faces: np.ndarray,
) -> None:
    """Populate Theorem #115 finite-bank control summaries (`ctrl_bank_mean`, `ctrl_sel`)."""
    g_cnt, k_sel = int(sel_idx.shape[0]), int(sel_idx.shape[1])
    m_sl = int(ctrl_all.shape[2])
    if g_cnt == 0 or m_sl == 0:
        ctx_out.clear()
        ctx_out.update(
            ctrl_bank_mean=np.zeros((g_cnt, m_sl), dtype=np.float64),
            ctrl_sel=np.zeros((g_cnt, k_sel, m_sl), dtype=np.float64),
            sl_faces=np.ascontiguousarray(sl_faces, dtype=np.int32),
            ctrl_all=np.ascontiguousarray(ctrl_all, dtype=np.float64),
            p_norm=np.ascontiguousarray(p_norm, dtype=np.float64),
        )
        return
    g_ar = np.arange(g_cnt, dtype=np.intp)[:, None]
    c_mean = np.einsum("gk,gkm->gm", p_norm, ctrl_all, dtype=np.float64)
    c_sel = np.ascontiguousarray(ctrl_all[g_ar, sel_idx], dtype=np.float64)
    if not bool(np.all(has_mass)):
        bad = ~np.asarray(has_mass, dtype=bool)
        c_mean[bad] = 0.0
        c_sel[bad] = 0.0
    ctx_out.clear()
    ctx_out.update(
        ctrl_bank_mean=np.ascontiguousarray(c_mean, dtype=np.float64),
        ctrl_sel=c_sel,
        sl_faces=np.ascontiguousarray(sl_faces, dtype=np.int32),
        ctrl_all=np.ascontiguousarray(ctrl_all, dtype=np.float64),
        p_norm=np.ascontiguousarray(p_norm, dtype=np.float64),
    )


def align_residual_cv_to_candidates_np(
    residual_cv_ctx: Mapping[str, Any] | None,
    desc_hard: np.ndarray,
    h_cands: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    """Align face-indexed Theorem #115 controls (`[G, M_sl]`, `[G, K, M_sl]`) to `h_cands`.

    Non-discard shortlist actions (Chi / Pon / Kan / Ron / Tsumo / Pass) receive exact `0.0`
    controls (Theorem #115 zero-bias no-op). Returns `(cv_mean_list, cv_sel_list)` where
    `cv_mean_list[g]` has shape `(M_cand_g,)` and `cv_sel_list[g]` has shape `(M_cand_g, K)`.
    """
    if not residual_cv_ctx or "ctrl_bank_mean" not in residual_cv_ctx:
        return None
    c_mean_all = np.asarray(residual_cv_ctx["ctrl_bank_mean"], dtype=np.float64)
    c_sel_all = np.asarray(residual_cv_ctx["ctrl_sel"], dtype=np.float64)
    sl_faces = np.asarray(residual_cv_ctx["sl_faces"], dtype=np.int32)
    db = np.asarray(desc_hard, dtype=np.int32)
    g_cnt = len(h_cands)
    k_w = int(c_sel_all.shape[1]) if c_sel_all.ndim >= 2 else 0
    m_sl = int(sl_faces.shape[1]) if sl_faces.ndim >= 2 else 0

    mean_list: list[np.ndarray] = []
    sel_list: list[np.ndarray] = []
    for g in range(g_cnt):
        cs = np.asarray(h_cands[g], dtype=np.int32)
        m_c = int(cs.size)
        cm = np.zeros((m_c,), dtype=np.float64)
        csel = np.zeros((m_c, k_w), dtype=np.float64)
        if m_sl > 0 and m_c > 0:
            face_to_col = {
                int(f): col for col, f in enumerate(sl_faces[g].tolist()) if 0 <= int(f) < 34
            }
            if face_to_col:
                for cpos, slot in enumerate(cs.tolist()):
                    kind = int(db[g, slot, DESC_COL_KIND])
                    face = int(db[g, slot, DESC_COL_PRIMARY_FACE])
                    if kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD):
                        col = face_to_col.get(face)
                        if col is not None and col < m_sl:
                            cm[cpos] = c_mean_all[g, col]
                            csel[cpos] = c_sel_all[g, :, col]
        mean_list.append(cm)
        sel_list.append(csel)
    return mean_list, sel_list


_DEFAULT_ARENA_PAYOFF_F64: np.ndarray = np.array((1.0, 0.6, 0.0, -1.2), dtype=np.float64)


def _mext_has_fused_rank_cube(mext: Any) -> bool:
    """Return True iff `mext` exposes Wave-148F fused C++ Stage-0 Rank-Cube and C++ is enabled."""
    return (
        os.environ.get("HYDRA3_DISABLE_CPP_RANK_CUBE", "0") != "1"
        and mext is not None
        and callable(getattr(mext, "rank_cube_action_diff_stage0_batch", None))
    )


def _mext_has_fused_rank_cube_stage2(mext: Any) -> bool:
    """Return True iff `mext` exposes Wave-148F fused C++ Stage-2 Rank-Cube and C++ is enabled."""
    return (
        os.environ.get("HYDRA3_DISABLE_CPP_RANK_CUBE", "0") != "1"
        and mext is not None
        and callable(getattr(mext, "rank_cube_recompress_stage2_batch", None))
    )


def _record_cube_ess_telemetry(
    telemetry: Any,
    ess_slot0: np.ndarray,
    ess_hid0: np.ndarray,
) -> None:
    """Accumulate Stage-0 rollout-slot and hidden-world ESS telemetry when supported."""
    if telemetry is None or not hasattr(telemetry, "cube_ess_roots"):
        return
    ok_g = ess_slot0 > 0.0
    n_ok = int(np.sum(ok_g))
    if n_ok > 0:
        telemetry.cube_ess_slot_sum += float(np.sum(ess_slot0[ok_g]))
        telemetry.cube_ess_hidden_sum += float(np.sum(ess_hid0[ok_g]))
        telemetry.cube_ess_roots += n_ok


def _phi_diff_from_ctrl_all_np(
    ctrl_all: np.ndarray,
    sl_faces: np.ndarray,
    has_non_discard: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct action-diff features `phi_diff` lazily from `(ctrl_all, sl_faces, has_non_discard)`."""
    g_sz, k_sz, m_sz = int(ctrl_all.shape[0]), int(ctrl_all.shape[1]), int(ctrl_all.shape[2])
    if m_sz == 0:
        return np.zeros((g_sz, k_sz, 0), dtype=np.float64)
    need_zero: np.ndarray | None = None
    if has_non_discard is not None and g_sz > 0:
        mix_mask = np.asarray(has_non_discard, dtype=bool)
        if bool(np.any(mix_mask)):
            inc_valid = (sl_faces[:, 0] >= 0) & (sl_faces[:, 0] < 34)
            has_pad_other = (
                np.any((sl_faces[:, 1:] < 0) | (sl_faces[:, 1:] >= 34), axis=1)
                if m_sz > 1
                else np.zeros((g_sz,), dtype=bool)
            )
            nz = mix_mask & inc_valid & (~has_pad_other)
            if bool(np.any(nz)):
                need_zero = nz
    if m_sz == 1:
        if need_zero is None:
            return np.zeros((g_sz, k_sz, 0), dtype=np.float64)
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, 0], 0.0)[:, :, None]
        return np.ascontiguousarray(zero_diff, dtype=np.float64)
    phi_diff = ctrl_all[:, :, 1:] - ctrl_all[:, :, 0:1]
    if need_zero is not None:
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, 0], 0.0)[:, :, None]
        phi_diff = np.concatenate((phi_diff, zero_diff), axis=-1)
    return np.ascontiguousarray(phi_diff, dtype=np.float64)


def _update_stage1_cv_slices_np(
    *,
    has_mass: np.ndarray,
    ctrl_all: np.ndarray,
    sl_faces: np.ndarray,
    k0: int,
    k1: int,
    g_idx: list[int],
    l_idx: list[int],
    idx1: np.ndarray,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
) -> None:
    """Update Stage-1 Theorem #115 residual CV slices (`ctrl_sel` / `cv_sel_list`) in place."""
    if ctrl_sel is None and (cv_sel_list is None or h_cands is None or desc_hard is None):
        return
    m_sl = int(ctrl_all.shape[2])
    l_arr = np.asarray(l_idx, dtype=np.intp)
    hm_sel = np.asarray(has_mass[l_arr], dtype=bool)
    if ctrl_sel is not None:
        g_arr = np.asarray(g_idx, dtype=np.intp)
        c_s1 = np.ascontiguousarray(ctrl_all[l_arr[:, None], idx1], dtype=np.float64)
        if not bool(np.all(hm_sel)):
            c_s1[~hm_sel] = 0.0
        ctrl_sel[g_arr, k0 : k0 + k1, :m_sl] = c_s1
    if cv_sel_list is not None and h_cands is not None and desc_hard is not None:
        db_cv = np.asarray(desc_hard, dtype=np.int32)
        for i, (gi, li) in enumerate(zip(g_idx, l_idx)):
            cv_g = cv_sel_list[gi]
            if not bool(hm_sel[i]):
                cv_g[:, k0 : k0 + k1] = 0.0
                continue
            face_to_col = {
                int(f): col for col, f in enumerate(sl_faces[li].tolist()) if 0 <= int(f) < 34
            }
            for cpos, slot in enumerate(np.asarray(h_cands[gi], dtype=np.int32).tolist()):
                kind = int(db_cv[gi, slot, DESC_COL_KIND])
                face = int(db_cv[gi, slot, DESC_COL_PRIMARY_FACE])
                if kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD):
                    col = face_to_col.get(face)
                    if col is not None and col < m_sl:
                        cv_g[cpos, k0 : k0 + k1] = ctrl_all[li, idx1[i], col]
                    else:
                        cv_g[cpos, k0 : k0 + k1] = 0.0
                else:
                    cv_g[cpos, k0 : k0 + k1] = 0.0


def cube_compress_two_stage_packed_np(
    w_raw: np.ndarray,
    wv_raw: np.ndarray,
    lw_final: np.ndarray,
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    k_w: int,
    seed_u64: int,
    *,
    temp: float = 1.0,
    shortlist_tile_faces: np.ndarray | None = None,
    cand_tile_mask: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | Sequence[bool] | bool | None = None,
    rank_cap_mode: bool = False,
    use_action_diff_features: bool = False,
    payoff: Sequence[float] | np.ndarray | None = None,
    telemetry: Any = None,
    stage2_ctx_out: dict[str, Any] | None = None,
    residual_cv_ctx_out: dict[str, Any] | None = None,
    stage0_only: bool = False,
    root_uids: np.ndarray | None = None,
    mext: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run two-stage `K_prop -> k0 + k1` moment-preserving compression and pack `[G, k_w]`."""
    g_cnt = int(w_raw.shape[0])
    k0 = int(k_w) // 2
    k1 = int(k_w) - k0
    sl_faces = _resolve_shortlist_faces_np(g_cnt, shortlist_tile_faces, cand_tile_mask)
    seed_cube = (int(seed_u64) ^ 0x43554245) & ((1 << 64) - 1)
    ruids_arr: np.ndarray | None = None
    if root_uids is not None:
        ruids_arr = np.ascontiguousarray(root_uids, dtype=np.uint64).reshape(-1)
        if int(ruids_arr.shape[0]) != g_cnt:
            raise ValueError(f"root_uids length {int(ruids_arr.shape[0])} != G={g_cnt}")

    if (
        use_action_diff_features
        and _mext_has_fused_rank_cube(mext)
        and phys_u32 is not None
        and tok_h is not None
    ):
        w_arr = np.asarray(w_raw)
        wv_arr = np.asarray(wv_raw)
        lw_arr = np.asarray(lw_final)
        phys_arr = np.asarray(phys_u32)
        tok_arr = np.asarray(tok_h)
        k_prop = int(w_arr.shape[1]) if w_arr.ndim == 4 else -1
        m_sl = int(sl_faces.shape[1]) if sl_faces.ndim == 2 else -1
        temp_f = float(temp)
        pay_f64 = (
            _DEFAULT_ARENA_PAYOFF_F64
            if payoff is None
            else np.ascontiguousarray(payoff, dtype=np.float64)
        )
        pay_ok = pay_f64.shape == (4,) and bool(np.all(np.isfinite(pay_f64)))
        hnd_u8: np.ndarray | None = None
        hnd_ok = True
        if shortlist_has_non_discard is not None:
            if isinstance(shortlist_has_non_discard, (bool, np.bool_)):
                if bool(shortlist_has_non_discard):
                    hnd_u8 = np.ones((g_cnt,), dtype=np.uint8)
            else:
                hnd_tmp = np.asarray(shortlist_has_non_discard, dtype=bool)
                hnd_ok = hnd_tmp.shape == (g_cnt,)
                if hnd_ok and bool(np.any(hnd_tmp)):
                    hnd_u8 = np.ascontiguousarray(hnd_tmp, dtype=np.uint8)
        d_max_est = (max(0, m_sl - 1) + (1 if hnd_u8 is not None else 0)) if m_sl > 0 else 0
        if (
            g_cnt > 0
            and 1 <= k_prop <= 256
            and 1 <= k0 <= 128
            and 1 <= k1 <= 128
            and m_sl >= 0
            and w_arr.ndim == 4
            and w_arr.shape == (g_cnt, k_prop, 4, 37)
            and wv_arr.shape == (g_cnt, k_prop)
            and lw_arr.shape == (g_cnt, k_prop)
            and phys_arr.ndim == 4
            and phys_arr.shape == (g_cnt, k_prop, 3, 4)
            and tok_arr.dtype == np.uint16
            and tok_arr.shape == (g_cnt, 39, 128)
            and sl_faces.shape == (g_cnt, m_sl)
            and math.isfinite(temp_f)
            and pay_ok
            and hnd_ok
            and d_max_est <= min(31, k0 - 1)
            and (bool(stage0_only) or d_max_est <= k1 - 1)
        ):
            w_raw_c = np.ascontiguousarray(w_arr, dtype=np.uint8)
            wv_raw_c = np.ascontiguousarray(wv_arr, dtype=np.uint8)
            lw_c = np.ascontiguousarray(lw_arr, dtype=np.float64)
            phys_c = np.ascontiguousarray(phys_arr, dtype=np.uint32)
            tok_c = np.ascontiguousarray(tok_arr, dtype=np.uint16)
            sl_faces_c = np.ascontiguousarray(sl_faces, dtype=np.int32)
            need_cv_cpp = residual_cv_ctx_out is not None
            cpp_out = mext.rank_cube_action_diff_stage0_batch(
                w_raw_c,
                wv_raw_c,
                lw_c,
                phys_c,
                tok_c,
                sl_faces_c,
                pay_f64,
                k0,
                k1,
                seed_cube,
                has_non_discard=hnd_u8,
                root_uids=ruids_arr,
                temp=temp_f,
                tol=1.0e-12,
                prefix_k=16,
                rank_cap_mode=bool(rank_cap_mode),
                stage0_only=bool(stage0_only),
                return_idx=need_cv_cpp,
                num_threads=0,
            )
            _record_cube_ess_telemetry(telemetry, cpp_out["ess_slot0"], cpp_out["ess_hid0"])
            p_norm_c = cpp_out["p_norm"]
            ctrl_all_c = cpp_out["ctrl_all"]
            ess_frac_f64 = cpp_out["ess_frac"]
            if stage2_ctx_out is not None or need_cv_cpp:
                has_mass_c = np.ascontiguousarray(ess_frac_f64 > 0.0, dtype=bool)
                if stage2_ctx_out is not None:
                    valid_raw_c = (wv_raw_c > 0) & np.isfinite(lw_c)
                    stage2_ctx_out.clear()
                    s2_cpp_payload: dict[str, Any] = {
                        "w_raw": w_raw_c,
                        "wv_raw": wv_raw_c,
                        "p_norm": p_norm_c,
                        "has_mass": has_mass_c,
                        "valid_mask": valid_raw_c,
                        "ctrl_all": ctrl_all_c,
                        "sl_faces": sl_faces_c,
                        "k0": k0,
                        "k1": k1,
                        "seed": (int(seed_u64) ^ 0x52414E4B32) & ((1 << 64) - 1),
                        "mext": mext,
                    }
                    if stage0_only:
                        s2_cpp_payload["stage1_deferred"] = True
                        s2_cpp_payload["seed_stage1"] = seed_cube
                        if hnd_u8 is not None:
                            s2_cpp_payload["has_non_discard"] = hnd_u8
                    if ruids_arr is not None:
                        s2_cpp_payload["root_uids"] = ruids_arr
                    stage2_ctx_out.update(s2_cpp_payload)
                if need_cv_cpp and residual_cv_ctx_out is not None:
                    _populate_residual_cv_ctx_np(
                        residual_cv_ctx_out,
                        p_norm_c,
                        has_mass_c,
                        ctrl_all_c,
                        cpp_out["idx"],
                        sl_faces_c,
                    )
            return (
                cpp_out["worlds"],
                cpp_out["wv"],
                cpp_out["weights"],
                np.ascontiguousarray(ess_frac_f64, dtype=np.float32),
            )

    from hydra3_v8.balanced_compress import (
        build_action_diff_compression_features_np,
        build_mahjong_compression_features_np,
        compress_worlds_two_stage_np,
        compute_per_action_settlement_control_np,
    )

    ctrl_all: np.ndarray | None = None
    if use_action_diff_features:
        phi, ctrl_all = build_action_diff_compression_features_np(
            phys_u32,
            tok_h,
            sl_faces,
            payoff=payoff,
            has_non_discard=shortlist_has_non_discard,
        )
    else:
        phi = build_mahjong_compression_features_np(
            w_raw,
            phys_u32,
            tok_h,
            sl_faces,
            max_features=min(31, max(0, min(k0, k1) - 1)),
        )
        if residual_cv_ctx_out is not None:
            ctrl_all = compute_per_action_settlement_control_np(
                phys_u32,
                tok_h,
                sl_faces,
                payoff=payoff,
            )
    cube_rs0: np.ndarray | None = None
    if ruids_arr is not None:
        cube_rs0 = np.array(
            [derive_joint_root_seed_u64(seed_cube, int(u)) for u in ruids_arr.tolist()],
            dtype=np.uint64,
        )
    res = compress_worlds_two_stage_np(
        w_raw,
        wv_raw,
        lw_final,
        phi,
        k_stage0=k0,
        k_stage1=k1,
        seed=seed_cube,
        temp=float(temp),
        box_split=True,
        rank_cap_mode=bool(rank_cap_mode),
        stage0_only=bool(stage0_only),
        root_seeds_u64=cube_rs0,
    )
    _record_cube_ess_telemetry(telemetry, res.ess_slot_stage0, res.ess_hidden_stage0)
    need_s2 = stage2_ctx_out is not None and use_action_diff_features and ctrl_all is not None
    need_cv = residual_cv_ctx_out is not None and ctrl_all is not None
    if need_s2 or need_cv:
        assert ctrl_all is not None
        p_norm, has_mass, valid_raw = _softmax_valid_p_norm_np(wv_raw, lw_final, temp)
        if need_s2 and stage2_ctx_out is not None:
            stage2_ctx_out.clear()
            s2_payload: dict[str, Any] = {
                "w_raw": w_raw,
                "wv_raw": wv_raw,
                "p_norm": p_norm,
                "has_mass": has_mass,
                "valid_mask": valid_raw,
                "ctrl_all": ctrl_all,
                "sl_faces": sl_faces,
                "k0": k0,
                "k1": k1,
                "seed": (int(seed_u64) ^ 0x52414E4B32) & ((1 << 64) - 1),
            }
            if stage0_only:
                s2_payload["stage1_deferred"] = True
                s2_payload["phi_stage1"] = phi
                s2_payload["seed_stage1"] = seed_cube
            if ruids_arr is not None:
                s2_payload["root_uids"] = ruids_arr
            if mext is not None:
                s2_payload["mext"] = mext
            stage2_ctx_out.update(s2_payload)
        if need_cv and residual_cv_ctx_out is not None:
            sel_idx = np.concatenate([res.idx_stage0, res.idx_stage1], axis=1)
            _populate_residual_cv_ctx_np(
                residual_cv_ctx_out, p_norm, has_mass, ctrl_all, sel_idx, sl_faces
            )
    w_out = np.ascontiguousarray(
        np.concatenate([res.worlds_stage0, res.worlds_stage1], axis=1), dtype=np.uint8
    )
    wt_out = np.ascontiguousarray(
        np.concatenate([0.5 * res.w_stage0, 0.5 * res.w_stage1], axis=1), dtype=np.float64
    )
    wv_cat = np.concatenate([res.wv_stage0, res.wv_stage1], axis=1)
    wv_out = np.ascontiguousarray((wv_cat > 0) & (wt_out > 0.0), dtype=np.uint8)
    return w_out, wv_out, wt_out, res.ess_frac


def _write_stage1_compressed_slice_np(
    *,
    w_raw: np.ndarray,
    wv_raw: np.ndarray,
    has_mass: np.ndarray,
    ctrl_all: np.ndarray,
    sl_faces: np.ndarray,
    k0: int,
    k1: int,
    g_idx: list[int],
    l_idx: list[int],
    idx1: np.ndarray,
    w1: np.ndarray,
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter Stage-1 compressed `(idx1, w1)` into `[k0:k0+k1]` and return `(ess_slot, ess_hid)`."""
    from hydra3_v8.balanced_compress import compute_compression_ess_stats

    l_arr = np.asarray(l_idx, dtype=np.intp)
    hm_sel = has_mass[l_arr]
    w_s1 = np.ascontiguousarray(w_raw[l_arr[:, None], idx1], dtype=np.uint8)
    wv_s1_raw = np.where(hm_sel[:, None], wv_raw[l_arr[:, None], idx1], np.uint8(0))
    wt_s1 = np.where(hm_sel[:, None], 0.5 * w1, 0.0)
    wv_s1 = np.ascontiguousarray((wv_s1_raw > 0) & (wt_s1 > 0.0), dtype=np.uint8)
    if not bool(np.all(hm_sel)):
        w_s1[~hm_sel] = 0
    g_arr = np.asarray(g_idx, dtype=np.intp)
    worlds[g_arr, k0 : k0 + k1] = w_s1
    wv[g_arr, k0 : k0 + k1] = wv_s1
    weights[g_arr, k0 : k0 + k1] = wt_s1
    _update_stage1_cv_slices_np(
        has_mass=has_mass,
        ctrl_all=ctrl_all,
        sl_faces=sl_faces,
        k0=k0,
        k1=k1,
        g_idx=g_idx,
        l_idx=l_idx,
        idx1=idx1,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
        h_cands=h_cands,
        desc_hard=desc_hard,
    )
    return compute_compression_ess_stats(idx1, w1)


def complete_deferred_rank_cube_stage1_np(
    stage2_ctx: Mapping[str, Any],
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    *,
    global_roots: Sequence[int] | None = None,
    local_roots: Sequence[int] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress Stage-1 worlds on demand for rare deferred roots not overwritten by `surv == 2`."""
    from hydra3_v8.balanced_compress import randomized_moment_compress_batch

    if (
        not stage2_ctx
        or not bool(stage2_ctx.get("stage1_deferred", False))
        or ("phi_stage1" not in stage2_ctx and "ctrl_all" not in stage2_ctx)
        or "p_norm" not in stage2_ctx
    ):
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()
    w_raw: np.ndarray = stage2_ctx["w_raw"]
    wv_raw: np.ndarray = stage2_ctx["wv_raw"]
    p_norm: np.ndarray = stage2_ctx["p_norm"]
    has_mass: np.ndarray = stage2_ctx["has_mass"]
    valid_mask: np.ndarray = stage2_ctx["valid_mask"]
    ctrl_all: np.ndarray = stage2_ctx["ctrl_all"]
    sl_faces: np.ndarray = stage2_ctx["sl_faces"]
    k0, k1 = int(stage2_ctx["k0"]), int(stage2_ctx["k1"])
    seed_s1 = int(stage2_ctx["seed_stage1"])
    g_ctx = int(ctrl_all.shape[0])

    if global_roots is None and local_roots is None:
        g_idx = list(range(g_ctx))
        l_idx = list(range(g_ctx))
    else:
        assert global_roots is not None and local_roots is not None
        g_idx = [int(x) for x in global_roots]
        l_idx = [int(x) for x in local_roots]
        if len(g_idx) != len(l_idx):
            raise ValueError(f"global_roots ({len(g_idx)}) != local_roots ({len(l_idx)})")
    if not g_idx:
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()

    # Derive per-root Stage-1 seed solely from `(seed_s1, root_uid_or_local_idx)` (never
    # `len(l_idx)` or chunk offset) for 0-ULP invariance across chunked per-root flushes.
    ruids_ctx = stage2_ctx.get("root_uids")
    seed_s1_base = (seed_s1 ^ 0x535441474531) & ((1 << 64) - 1)
    root_seeds_s1 = np.array(
        [
            derive_joint_root_seed_u64(
                seed_s1_base,
                int(ruids_ctx[li]) if ruids_ctx is not None else int(li),
            )
            for li in l_idx
        ],
        dtype=np.uint64,
    )
    l_arr = np.asarray(l_idx, dtype=np.intp)
    phi_s1_full = stage2_ctx.get("phi_stage1")
    if phi_s1_full is not None:
        phi_s1_sub = phi_s1_full[l_arr]
    else:
        hnd_ctx = stage2_ctx.get("has_non_discard")
        phi_s1_sub = _phi_diff_from_ctrl_all_np(
            ctrl_all[l_arr],
            sl_faces[l_arr],
            None if hnd_ctx is None else hnd_ctx[l_arr],
        )
    idx1, w1 = randomized_moment_compress_batch(
        p_norm[l_arr],
        phi_s1_sub,
        k1,
        seed=seed_s1_base,
        valid_mask=valid_mask[l_arr],
        box_split=True,
        rank_cap_mode=True,
        root_seeds_u64=root_seeds_s1,
    )
    return _write_stage1_compressed_slice_np(
        w_raw=w_raw,
        wv_raw=wv_raw,
        has_mass=has_mass,
        ctrl_all=ctrl_all,
        sl_faces=sl_faces,
        k0=k0,
        k1=k1,
        g_idx=g_idx,
        l_idx=l_idx,
        idx1=idx1,
        w1=w1,
        worlds=worlds,
        wv=wv,
        weights=weights,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
        h_cands=h_cands,
        desc_hard=desc_hard,
    )


def recompress_rank_cube_stage2_survivors_np(
    stage2_ctx: Mapping[str, Any],
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    *,
    global_roots: Sequence[int] | None = None,
    local_roots: Sequence[int] | None = None,
    survivor_cols: np.ndarray | None = None,
    surv: Sequence[np.ndarray] | None = None,
    h_cands: Sequence[np.ndarray] | None = None,
    desc_hard: np.ndarray | None = None,
    ctrl_sel: np.ndarray | None = None,
    cv_sel_list: list[np.ndarray] | None = None,
    mext: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """On-the-fly Stage-2 survivor-pair rank<=2 Box-Cube compression (`max_w <= 1/31`, `ESS >= 31/32`).

    Overwrites `worlds[g, k0:k0+k1]`, `wv[g, k0:k0+k1]`, `weights[g, k0:k0+k1]`, and (when
    Theorem #115 residual CV is active) `ctrl_sel` / `cv_sel_list` in place using exact paired
    control difference `C_{s0} - C_{s1}` and returns `(ess_slot_s1, ess_hidden_s1)`.
    """
    if not stage2_ctx or "ctrl_all" not in stage2_ctx or "p_norm" not in stage2_ctx:
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()
    w_raw: np.ndarray = stage2_ctx["w_raw"]
    wv_raw: np.ndarray = stage2_ctx["wv_raw"]
    p_norm: np.ndarray = stage2_ctx["p_norm"]
    has_mass: np.ndarray = stage2_ctx["has_mass"]
    valid_mask: np.ndarray = stage2_ctx["valid_mask"]
    ctrl_all: np.ndarray = stage2_ctx["ctrl_all"]
    sl_faces: np.ndarray = stage2_ctx["sl_faces"]
    k0, k1 = int(stage2_ctx["k0"]), int(stage2_ctx["k1"])
    seed_s2 = int(stage2_ctx["seed"])
    g_ctx, k_prop, m_sl = int(ctrl_all.shape[0]), int(ctrl_all.shape[1]), int(ctrl_all.shape[2])

    if global_roots is None and local_roots is None:
        g_idx = list(range(g_ctx))
        l_idx = list(range(g_ctx))
    else:
        assert global_roots is not None and local_roots is not None
        g_idx = [int(x) for x in global_roots]
        l_idx = [int(x) for x in local_roots]
        if len(g_idx) != len(l_idx):
            raise ValueError(f"global_roots ({len(g_idx)}) != local_roots ({len(l_idx)})")
    n_sel = len(g_idx)
    if n_sel == 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, z.copy()

    if survivor_cols is not None:
        sc = np.asarray(survivor_cols, dtype=np.int32)
        if sc.shape != (n_sel, 2):
            raise ValueError(f"survivor_cols must have shape ({n_sel}, 2), got {sc.shape}")
        surv_cols_i32 = np.ascontiguousarray(sc, dtype=np.int32)
    else:
        if surv is None or h_cands is None or desc_hard is None:
            raise ValueError("Provide either survivor_cols or (surv, h_cands, desc_hard)")
        surv_cols_i32 = np.full((n_sel, 2), -1, dtype=np.int32)
        db = np.asarray(desc_hard, dtype=np.int32)
        for i, (gi, li) in enumerate(zip(g_idx, l_idx)):
            s_pair = surv[gi]
            if int(s_pair.size) < 2:
                continue
            row_faces = sl_faces[li].tolist()
            for pos_j, cpos in ((0, int(s_pair[0])), (1, int(s_pair[1]))):
                slot = int(h_cands[gi][cpos])
                kind = int(db[gi, slot, DESC_COL_KIND])
                face = int(db[gi, slot, DESC_COL_PRIMARY_FACE])
                if (
                    kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD)
                    and 0 <= face < 34
                    and face in row_faces
                ):
                    col = row_faces.index(face)
                    if 0 <= col < m_sl:
                        surv_cols_i32[i, pos_j] = col

    ruids_ctx = stage2_ctx.get("root_uids")
    eff_mext = mext if mext is not None else stage2_ctx.get("mext")
    if _mext_has_fused_rank_cube_stage2(eff_mext):
        g_all = int(worlds.shape[0]) if isinstance(worlds, np.ndarray) and worlds.ndim == 4 else -1
        tot_slots = k0 + k1
        inout_ok = (
            isinstance(worlds, np.ndarray)
            and worlds.dtype == np.uint8
            and worlds.flags["C_CONTIGUOUS"]
            and worlds.flags["WRITEABLE"]
            and worlds.shape == (g_all, tot_slots, 4, 37)
            and isinstance(wv, np.ndarray)
            and wv.dtype in (np.uint8, np.bool_)
            and wv.flags["C_CONTIGUOUS"]
            and wv.flags["WRITEABLE"]
            and wv.shape == (g_all, tot_slots)
            and isinstance(weights, np.ndarray)
            and weights.dtype == np.float64
            and weights.flags["C_CONTIGUOUS"]
            and weights.flags["WRITEABLE"]
            and weights.shape == (g_all, tot_slots)
        )
        g_bounds_ok = (
            inout_ok
            and all(0 <= gi < g_all for gi in g_idx)
            and all(0 <= li < g_ctx for li in l_idx)
        )
        g_unique = (
            (n_sel <= 1)
            or all(g_idx[i] < g_idx[i + 1] for i in range(n_sel - 1))
            or (len(set(g_idx)) == n_sel)
        )
        if (
            g_bounds_ok
            and g_unique
            and 1 <= k_prop <= 256
            and k0 >= 0
            and 2 <= k1 <= 128
            and m_sl >= 0
            and np.asarray(w_raw).shape == (g_ctx, k_prop, 4, 37)
            and np.asarray(wv_raw).shape == (g_ctx, k_prop)
            and np.asarray(p_norm).shape == (g_ctx, k_prop)
            and np.asarray(ctrl_all).shape == (g_ctx, k_prop, m_sl)
            and np.asarray(valid_mask).shape == (g_ctx, k_prop)
            and np.asarray(has_mass).shape == (g_ctx,)
        ):
            w_raw_c = np.ascontiguousarray(w_raw, dtype=np.uint8)
            wv_raw_c = (
                wv_raw
                if (
                    isinstance(wv_raw, np.ndarray)
                    and wv_raw.flags["C_CONTIGUOUS"]
                    and wv_raw.dtype in (np.uint8, np.bool_)
                )
                else np.ascontiguousarray(wv_raw, dtype=np.uint8)
            )
            p_norm_c = np.ascontiguousarray(p_norm, dtype=np.float64)
            ctrl_all_c = np.ascontiguousarray(ctrl_all, dtype=np.float64)
            g_roots_i32 = np.ascontiguousarray(g_idx, dtype=np.int32)
            l_roots_i32 = np.ascontiguousarray(l_idx, dtype=np.int32)
            hm_arr = np.asarray(has_mass, dtype=bool)
            if bool(np.all(hm_arr)):
                vm_c = (
                    valid_mask
                    if (
                        isinstance(valid_mask, np.ndarray)
                        and valid_mask.flags["C_CONTIGUOUS"]
                        and valid_mask.dtype in (np.uint8, np.bool_)
                    )
                    else np.ascontiguousarray(valid_mask, dtype=np.uint8)
                )
            else:
                vm_c = np.ascontiguousarray(
                    np.asarray(valid_mask, dtype=bool) & hm_arr[:, None], dtype=np.uint8
                )
            root_seeds_c = (
                np.array(
                    [derive_joint_root_seed_u64(seed_s2, int(ruids_ctx[li])) for li in l_idx],
                    dtype=np.uint64,
                )
                if ruids_ctx is not None
                else None
            )
            need_idx1 = ctrl_sel is not None or (
                cv_sel_list is not None and h_cands is not None and desc_hard is not None
            )
            s2_res = eff_mext.rank_cube_recompress_stage2_batch(
                w_raw_c,
                wv_raw_c,
                p_norm_c,
                ctrl_all_c,
                g_roots_i32,
                l_roots_i32,
                surv_cols_i32,
                worlds,
                wv,
                weights,
                k0,
                k1,
                root_seeds=root_seeds_c,
                seed=seed_s2,
                valid_mask=vm_c,
                tol=1.0e-12,
                return_idx1=need_idx1,
                num_threads=0,
            )
            if need_idx1:
                _update_stage1_cv_slices_np(
                    has_mass=hm_arr,
                    ctrl_all=ctrl_all_c,
                    sl_faces=sl_faces,
                    k0=k0,
                    k1=k1,
                    g_idx=g_idx,
                    l_idx=l_idx,
                    idx1=s2_res["idx1"],
                    ctrl_sel=ctrl_sel,
                    cv_sel_list=cv_sel_list,
                    h_cands=h_cands,
                    desc_hard=desc_hard,
                )
            return (
                np.ascontiguousarray(s2_res["ess_slot1"], dtype=np.float64),
                np.ascontiguousarray(s2_res["ess_hid1"], dtype=np.float64),
            )

    from hydra3_v8.balanced_compress import randomized_moment_compress_batch

    phi_pair = np.zeros((n_sel, k_prop, 1), dtype=np.float64)
    for i, li in enumerate(l_idx):
        c0, c1 = int(surv_cols_i32[i, 0]), int(surv_cols_i32[i, 1])
        if 0 <= c0 < m_sl:
            phi_pair[i, :, 0] += ctrl_all[li, :, c0]
        if 0 <= c1 < m_sl:
            phi_pair[i, :, 0] -= ctrl_all[li, :, c1]

    # Derive per-root Stage-2 seed solely from `(seed_s2, root_uid_or_local_idx)` (never
    # `len(l_idx)` or chunk offset) for 0-ULP parity across chunked per-root S1->S2 overlap.
    root_seeds_s2 = np.array(
        [
            derive_joint_root_seed_u64(
                seed_s2,
                int(ruids_ctx[li]) if ruids_ctx is not None else int(li),
            )
            for li in l_idx
        ],
        dtype=np.uint64,
    )
    l_arr = np.asarray(l_idx, dtype=np.intp)
    idx1, w1 = randomized_moment_compress_batch(
        p_norm[l_arr],
        phi_pair,
        k1,
        seed=seed_s2,
        valid_mask=valid_mask[l_arr],
        box_split=True,
        rank_cap_mode=True,
        root_seeds_u64=root_seeds_s2,
    )
    return _write_stage1_compressed_slice_np(
        w_raw=w_raw,
        wv_raw=wv_raw,
        has_mass=has_mass,
        ctrl_all=ctrl_all,
        sl_faces=sl_faces,
        k0=k0,
        k1=k1,
        g_idx=g_idx,
        l_idx=l_idx,
        idx1=idx1,
        w1=w1,
        worlds=worlds,
        wv=wv,
        weights=weights,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
        h_cands=h_cands,
        desc_hard=desc_hard,
    )


def compute_world_threat_keys_np(
    worlds_4x37: np.ndarray,
    tok_pub_128: np.ndarray,
    *,
    phys: np.ndarray | None = None,
    cand_tile_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute vectorized 1D scalar threat keys `[G, K_prop]` for danger-sorted SQMC."""
    w = np.asarray(worlds_4x37, dtype=np.uint8)
    g_sz, k_prop = int(w.shape[0]), int(w.shape[1])
    if g_sz == 0 or k_prop == 0:
        return np.zeros((g_sz, k_prop), dtype=np.float32)

    tok = np.asarray(tok_pub_128)
    hero_hand_34 = _bf16_u16_to_f32(tok[:, 0:34, 0])
    dora_mult_34 = _bf16_u16_to_f32(tok[:, 0:34, 7]) * np.float32(4.0)
    opp_rii_3 = (
        (_bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5).astype(np.float32)
        if tok.shape[-1] > TOK_SEAT_COL_RIICHI
        else np.zeros((g_sz, 3), dtype=np.float32)
    )
    seat_w = np.float32(1.0) + np.float32(2.0) * opp_rii_3

    hero_mask = (hero_hand_34 > 0.5).astype(np.float32)
    if cand_tile_mask is not None:
        hero_mask = hero_mask + np.float32(2.0) * np.asarray(cand_tile_mask, dtype=np.float32)
    adj_w = hero_mask @ _TILE_ADJ_34

    # Linearize `1.5 * opp_dora + 0.25 * overlap + 0.05 * opp_cnt` + `seat_w` into `[G, 111, 1]`
    # so base threat evaluates via L2-resident chunked SGEMM without allocating `[G, K_prop, 3, 34]`.
    w34 = np.float32(1.5) * dora_mult_34 + np.float32(0.25) * adj_w + np.float32(0.05)
    w37 = np.empty((g_sz, 37), dtype=np.float32)
    w37[:, :34] = w34
    w37[:, 34] = w34[:, 4] + np.float32(1.5)
    w37[:, 35] = w34[:, 13] + np.float32(1.5)
    w37[:, 36] = w34[:, 22] + np.float32(1.5)
    comb_111 = (seat_w[:, :, None] * w37[:, None, :]).reshape(g_sz, 111, 1)

    base_threat = np.empty((g_sz, k_prop), dtype=np.float32)
    blk = 32
    for off in range(0, g_sz, blk):
        end = min(g_sz, off + blk)
        wf = w[off:end, :, :3, :].astype(np.float32).reshape(end - off, k_prop, 111)
        base_threat[off:end] = np.matmul(wf, comb_111[off:end])[..., 0]
    if phys is None:
        return base_threat

    p_u = np.asarray(phys, dtype=np.uint32)
    w1, w2 = p_u[:, :, :, 1], p_u[:, :, :, 2]
    bits32 = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
    bits2 = np.array([1, 2], dtype=np.uint32)[None, :]
    h_bin = (hero_hand_34 > 0.5).astype(np.uint32)
    h_lo = np.bitwise_or.reduce(h_bin[:, :32] * bits32, axis=-1)
    h_hi = np.bitwise_or.reduce(h_bin[:, 32:34] * bits2, axis=-1)
    ron_hi = (w2 >> np.uint32(2)) & np.uint32(3)
    h_hits = _popcount_u32(w1 & h_lo[:, None, None]) + _POP8[ron_hi & h_hi[:, None, None]]

    is_tenpai = ((w2 >> np.uint32(4)) & np.uint32(1)).astype(np.float32)
    shanten = ((w2 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32)
    dora_red = ((w2 >> np.uint32(24)) & np.uint32(0xFF)).astype(np.float32)
    phys_seat = (
        np.float32(3.0) * h_hits
        + np.float32(2.0) * is_tenpai
        - np.float32(0.5) * shanten
        + np.float32(0.35) * dora_red
    )
    if cand_tile_mask is not None:
        c_bin = (np.asarray(cand_tile_mask) > 0.5).astype(np.uint32)
        c_lo = np.bitwise_or.reduce(c_bin[:, :32] * bits32, axis=-1)
        c_hi = np.bitwise_or.reduce(c_bin[:, 32:34] * bits2, axis=-1)
        c_hits = _popcount_u32(w1 & c_lo[:, None, None]) + _POP8[ron_hi & c_hi[:, None, None]]
        phys_seat = phys_seat + c_hits * (np.float32(8.0) + np.float32(1.5) * dora_red)
    phys_threat = np.sum(phys_seat * seat_w[:, None, :], axis=-1, dtype=np.float32)
    return np.ascontiguousarray(phys_threat + np.float32(0.05) * base_threat, dtype=np.float32)


def parse_dep_phys_gamma(raw: Any) -> tuple[float, ...]:
    """Parse `--dep-gamma` CSV string or float sequence into `tuple[float, ...]`."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        toks = [t.strip() for t in raw.split(",") if t.strip()]
        if not toks:
            return ()
        try:
            return tuple(float(t) for t in toks)
        except ValueError as exc:
            raise ValueError(f"--dep-gamma contains non-numeric entry in {raw!r}") from exc
    if isinstance(raw, (tuple, list, np.ndarray)):
        return tuple(float(x) for x in raw)
    raise ValueError(
        f"--dep-gamma must be a CSV string or float sequence, got {type(raw).__name__}"
    )


def _kish_ess_ratio_1d(lw_v: np.ndarray) -> float:
    z = lw_v - float(np.max(lw_v))
    ex = np.exp(np.maximum(z, -700.0))
    w = ex / max(float(np.sum(ex)), 1.0e-300)
    return min(1.0, (1.0 / max(float(np.sum(w * w)), 1.0e-30)) / float(lw_v.size))


def extract_dep_phys_6d_np(
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    cand_tile_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 6 bounded `[0, 1]` world physics residual features `[G, K, 6] float32`.

    Features per `(g, k)` from `compute_world_physics_batch` (`[G, K, 3, 4]` uint32) and `tok_h`:
      - `f0`: `mean_{tenpai seats}(1_{|W| == 1})` (0 if 0 tenpai)
      - `f1`: `mean_{tenpai seats}(1_{|W| >= 3})` (0 if 0 tenpai)
      - `f2`: `mean_{open-meld seats}(has_legal_ron)` (`max(col 32, 33, 93) > 0.125`)
      - `f3`: `mean_{closed non-Riichi seats}(has_legal_ron)` (dama legal-Ron rate)
      - `f4`: `mean_{all 3 seats}(has_legal_ron & (dora_plus_red >= 3))` (Mangan+ Ron rate)
      - `f5`: `1_{any shortlisted top-2 tile in cand_tile_mask is legal_ron}` (`0` if None)
    """
    p_u = np.asarray(phys_u32, dtype=np.uint32)
    if p_u.ndim != 4 or p_u.shape[2:] != (3, 4):
        raise ValueError(f"phys_u32 must have shape (G, K, 3, 4), got {p_u.shape}")
    g_sz, k_sz = int(p_u.shape[0]), int(p_u.shape[1])
    out = np.zeros((g_sz, k_sz, 6), dtype=np.float32)
    if g_sz == 0 or k_sz == 0:
        return out

    tok = np.asarray(tok_h)
    if tok.ndim >= 1 and int(tok.shape[0]) != g_sz:
        raise ValueError(f"tok_h leading dim {tok.shape[0]} != phys_u32 G={g_sz}")
    w_tok = int(tok.shape[-1]) if (tok.ndim == 3 and int(tok.shape[1]) >= 38) else 0
    if w_tok > TOK_SEAT_COL_MELD_COUNT:
        opp_mc = np.maximum(
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT]),
            np.maximum(
                _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71]),
                _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_OPEN_MELD_COUNT]),
            ),
        )
    elif w_tok > TOK_SEAT_COL_OPEN_MELD_COUNT:
        opp_mc = np.maximum(
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71]),
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_OPEN_MELD_COUNT]),
        )
    elif w_tok > TOK_SEAT_COL_MELD_COUNT_V71:
        opp_mc = _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71])
    else:
        opp_mc = np.zeros((g_sz, 3), dtype=np.float32)
    is_open = opp_mc > np.float32(0.125)

    if w_tok > TOK_SEAT_COL_RIICHI:
        tok_rii = (_bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5) | (
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI_V71]) > 0.5
        )
    elif w_tok > TOK_SEAT_COL_RIICHI_V71:
        tok_rii = _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI_V71]) > 0.5
    else:
        tok_rii = np.zeros((g_sz, 3), dtype=bool)

    w0, w1, w2 = p_u[:, :, :, 0], p_u[:, :, :, 1], p_u[:, :, :, 2]
    cw_hi = w2 & np.uint32(3)
    lr_hi = (w2 >> np.uint32(2)) & np.uint32(3)
    wait_cnt = _popcount_u32(w0).astype(np.int32) + _POP8[cw_hi].astype(np.int32)
    is_tenpai = ((w2 >> np.uint32(4)) & np.uint32(1)) != 0
    has_lr = (w1 != np.uint32(0)) | (lr_hi != np.uint32(0))
    is_rii = (((w2 >> np.uint32(7)) & np.uint32(1)) != 0) | tok_rii[:, None, :]
    dora_red = (w2 >> np.uint32(24)) & np.uint32(0xFF)

    n_ten = np.sum(is_tenpai, axis=-1)
    den_ten = np.maximum(n_ten, 1).astype(np.float32)
    out[:, :, 0] = np.where(n_ten > 0, np.sum(is_tenpai & (wait_cnt == 1), axis=-1) / den_ten, 0.0)
    out[:, :, 1] = np.where(n_ten > 0, np.sum(is_tenpai & (wait_cnt >= 3), axis=-1) / den_ten, 0.0)

    open_3 = is_open[:, None, :]
    n_open = np.sum(is_open, axis=-1)[:, None]
    out[:, :, 2] = np.where(
        n_open > 0,
        np.sum(open_3 & has_lr, axis=-1) / np.maximum(n_open, 1).astype(np.float32),
        0.0,
    )

    dama_3 = (~open_3) & (~is_rii)
    n_dama = np.sum(dama_3, axis=-1)
    out[:, :, 3] = np.where(
        n_dama > 0,
        np.sum(dama_3 & has_lr, axis=-1) / np.maximum(n_dama, 1).astype(np.float32),
        0.0,
    )

    out[:, :, 4] = np.mean(has_lr & (dora_red >= np.uint32(3)), axis=-1, dtype=np.float32)

    if cand_tile_mask is not None:
        c_m = np.asarray(cand_tile_mask, dtype=np.float32)
        if c_m.shape != (g_sz, 34):
            raise ValueError(f"cand_tile_mask must have shape ({g_sz}, 34), got {c_m.shape}")
        c_bin = (c_m > 0.5).astype(np.uint32)
        bits32 = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
        bits2 = np.array([1, 2], dtype=np.uint32)[None, :]
        c_lo = np.bitwise_or.reduce(c_bin[:, :32] * bits32, axis=-1)
        c_hi = np.bitwise_or.reduce(c_bin[:, 32:34] * bits2, axis=-1)
        any_lr_lo = w1[:, :, 0] | w1[:, :, 1] | w1[:, :, 2]
        any_lr_hi = lr_hi[:, :, 0] | lr_hi[:, :, 1] | lr_hi[:, :, 2]
        hit = ((any_lr_lo & c_lo[:, None]) != 0) | ((any_lr_hi & c_hi[:, None]) != 0)
        out[:, :, 5] = hit.astype(np.float32)
    return out


def apply_dep_phys_residual_np(
    base_lw: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    tok_h: np.ndarray,
    gamma_6: Sequence[float] | np.ndarray | None,
    cand_tile_mask: np.ndarray | None = None,
    eff_floor: float = 0.05,
    clamp: float = 1.5,
) -> np.ndarray:
    """Apply clamped 6D `dep_phys` log-weight residual with per-root 10-step ESS bisection guard.

    Returns `base_lw` unmodified (zero-copy no-op) whenever `gamma_6` is None, empty, or all-zero.
    """
    if gamma_6 is None:
        return base_lw
    g_arr = np.asarray(gamma_6, dtype=np.float64).reshape(-1)
    if g_arr.size == 0 or not bool(np.any(g_arr != 0.0)):
        return base_lw
    if g_arr.size != 6 or not bool(np.all(np.isfinite(g_arr))):
        raise ValueError(f"gamma_6 must have 6 finite floats, got shape={g_arr.shape}, {g_arr!r}")
    if phys_u32 is None:
        raise ValueError("phys_u32 is required when gamma_6 is non-zero")
    cl_f, ef_f = float(clamp), float(eff_floor)
    if (not math.isfinite(cl_f)) or cl_f < 0.0:
        raise ValueError(f"clamp must be finite and >= 0, got {clamp!r}")
    if (not math.isfinite(ef_f)) or not (0.0 <= ef_f <= 1.0):
        raise ValueError(f"eff_floor must lie in [0, 1], got {eff_floor!r}")

    base = np.asarray(base_lw, dtype=np.float64)
    wv_arr = np.asarray(wv, dtype=np.uint8)
    if base.ndim != 2 or wv_arr.shape != base.shape:
        raise ValueError(f"Shape mismatch: base_lw={base.shape}, wv={wv_arr.shape}")
    g_sz, k_sz = int(base.shape[0]), int(base.shape[1])
    if g_sz == 0 or k_sz == 0:
        return base.copy()

    feats = extract_dep_phys_6d_np(phys_u32, tok_h, cand_tile_mask=cand_tile_mask)
    delta = np.clip(feats.astype(np.float64) @ g_arr, -cl_f, cl_f)
    out = base.copy()
    for g in range(g_sz):
        vi = np.flatnonzero((wv_arr[g] > 0) & np.isfinite(base[g]))
        n_v = int(vi.size)
        if n_v < 2:
            continue
        b_v, d_v = base[g, vi], delta[g, vi]
        ess_0 = _kish_ess_ratio_1d(b_v)
        floor_g = min(ess_0, max(2.0 / float(n_v), max(ef_f, 0.85 * ess_0)))
        if _kish_ess_ratio_1d(b_v + d_v) >= floor_g:
            c_star = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if _kish_ess_ratio_1d(b_v + mid * d_v) >= floor_g:
                    lo = mid
                else:
                    hi = mid
            c_star = lo
        out[g, vi] = b_v + c_star * d_v
    return out


def compute_b2_tenpai_probs_np(
    b2_h: np.ndarray,
    *,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
) -> np.ndarray:
    """Decode calibrated per-opponent structural tenpai probs `[G, 3]` f64 from `b2_h`.

    Accepts either pre-decoded `[G, 3]` tenpai probabilities or raw `[G, 3, 34]`
    `b2_wait_probs`, matching C++ `compute_b2_cal_row` (`sum` for NWM simplex,
    `1 - prod(1 - sigmoid(logit(p) + b2_logit_bias))` for legacy sigmoid BCE).
    """
    arr = np.asarray(b2_h, dtype=np.float64)
    if arr.ndim == 2:
        if int(arr.shape[1]) != 3:
            raise ValueError(f"Expected b2_tenpai_h shape (G, 3), got {arr.shape}")
        return np.ascontiguousarray(
            np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), 0.0), dtype=np.float64
        )
    if arr.ndim != 3 or arr.shape[1:] != (3, 34):
        raise ValueError(f"Expected b2_tenpai_h shape (G, 3) or (G, 3, 34), got {arr.shape}")
    finite = np.isfinite(arr)
    raw = np.where(finite, np.clip(arr, 0.0, 1.0), 0.0)
    if bool(b2_is_nwm):
        return np.ascontiguousarray(np.clip(np.sum(raw, axis=-1), 0.0, 1.0), dtype=np.float64)
    bias_f = float(b2_logit_bias)
    if not math.isfinite(bias_f):
        raise ValueError(f"b2_logit_bias must be finite, got {b2_logit_bias!r}")
    if bias_f == 0.0:
        cal = raw
    else:
        pc = np.clip(raw, 1.0e-6, 1.0 - 1.0e-6)
        logit = np.log(pc / (1.0 - pc)) + bias_f
        cal = np.where(finite, 1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))), 0.0)
    return np.ascontiguousarray(
        np.clip(1.0 - np.prod(1.0 - cal, axis=-1), 0.0, 1.0), dtype=np.float64
    )


_CPP_BEP_IMPORT_LOCK = threading.Lock()
_CPP_BEP_TRIED_IMPORT: bool = False
_CPP_BEP_MISSING: object = object()


def _get_cpp_bernoulli_ep_batch() -> Callable[..., dict[str, np.ndarray]] | None:
    """Return `_mahcu_tpu_ext.bernoulli_ep_batch` when available, else None."""
    global _CPP_BEP_TRIED_IMPORT
    mod = sys.modules.get("_mahcu_tpu_ext", _CPP_BEP_MISSING)
    if mod is None:
        return None
    if mod is not _CPP_BEP_MISSING:
        fn = getattr(mod, "bernoulli_ep_batch", None)
        if callable(fn):
            return fn
    elif _CPP_BEP_TRIED_IMPORT:
        return None
    with _CPP_BEP_IMPORT_LOCK:
        mod = sys.modules.get("_mahcu_tpu_ext", _CPP_BEP_MISSING)
        if mod is _CPP_BEP_MISSING:
            if _CPP_BEP_TRIED_IMPORT:
                return None
            ensure_tpu_import_path()
            repo_root = Path(__file__).resolve().parents[1]
            for cand in (
                repo_root / "build" / "hydra3-tpu",
                repo_root / "hydra3_tpu" / "cpp" / "build",
            ):
                if cand.is_dir() and str(cand) not in sys.path:
                    sys.path.append(str(cand))
            try:
                mod = importlib.import_module("_mahcu_tpu_ext")
            except ImportError:
                _CPP_BEP_TRIED_IMPORT = True
                return None
        if mod is None:
            return None
        fn = getattr(mod, "bernoulli_ep_batch", None)
        return fn if callable(fn) else None


@overload
def apply_bernoulli_ep_np(
    lw_in: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    b2_danger_h: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    tau: float,
    eta_ess: float = 0.70,
    temp: float = 1.0,
    telemetry: Any | None = None,
    phys_true_u32: None = None,
    include_tenpai: bool = False,
    b2_tenpai_h: np.ndarray | None = None,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
    force_python: bool = False,
) -> np.ndarray: ...


@overload
def apply_bernoulli_ep_np(
    lw_in: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    b2_danger_h: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    tau: float,
    eta_ess: float = 0.70,
    temp: float = 1.0,
    telemetry: Any | None = None,
    phys_true_u32: np.ndarray,
    include_tenpai: bool = False,
    b2_tenpai_h: np.ndarray | None = None,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
    force_python: bool = False,
) -> tuple[np.ndarray, np.ndarray]: ...


def apply_bernoulli_ep_np(
    lw_in: np.ndarray,
    wv: np.ndarray,
    phys_u32: np.ndarray | None,
    b2_danger_h: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    *,
    tau: float,
    eta_ess: float = 0.70,
    temp: float = 1.0,
    telemetry: Any | None = None,
    phys_true_u32: np.ndarray | None = None,
    include_tenpai: bool = False,
    b2_tenpai_h: np.ndarray | None = None,
    b2_logit_bias: float = 0.0,
    b2_is_nwm: bool = False,
    force_python: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply opt-in per-root 4-D / 7-D Bernoulli-Deviance Trust-Region EP log-weight tilting.

    Returns `lw_in` unmodified (zero-copy no-op) whenever `tau <= 0.0` (or
    `(lw_in, zeros(G))` when `phys_true_u32` is provided). When `include_tenpai=False`
    (default), matches 4-D Ron-only Bernoulli-EP bit-for-bit; when `include_tenpai=True`,
    appends up to 3 non-Riichi opponent structural-tenpai Bernoulli constraints calibrated
    from `b2_tenpai_h` (`[G, 3]` or `[G, 3, 34]` `b2_wait_probs`). Uses C++23 AVX-512
    `_mahcu_tpu_ext.bernoulli_ep_batch` automatically when available (and `m_max <= 8` and
    `not force_python`), falling back seamlessly to `bernoulli_deviance_trust_region_ep`.
    """
    tau_f = float(tau)
    if (not math.isfinite(tau_f)) or tau_f < 0.0:
        raise ValueError(f"bernoulli_ep_tau must be finite and >= 0.0, got {tau!r}")
    if tau_f <= 0.0:
        if phys_true_u32 is not None:
            return lw_in, np.zeros((int(lw_in.shape[0]),), dtype=np.float64)
        return lw_in
    eta_f = float(eta_ess)
    if math.isnan(eta_f) or eta_f < 0.0:
        raise ValueError(f"bernoulli_ep_eta must be >= 0.0 or +inf, got {eta_ess!r}")
    if b2_danger_h is None:
        raise ValueError(
            "bernoulli_ep_tau > 0.0 requires calibrated b2_danger_probs; "
            "refusing to substitute b2_wait_probs."
        )
    if phys_u32 is None:
        raise ValueError("phys_u32 is required when bernoulli_ep_tau > 0.0")

    lw_f64 = np.asarray(lw_in, dtype=np.float64)
    wv_u8 = np.asarray(wv, dtype=np.uint8)
    if lw_f64.ndim != 2 or wv_u8.shape != lw_f64.shape:
        raise ValueError(f"Shape mismatch: lw_in={lw_f64.shape}, wv={wv_u8.shape}")
    g_sz, k_sz = int(lw_f64.shape[0]), int(lw_f64.shape[1])

    phys_arr = np.asarray(phys_u32, dtype=np.uint32)
    if phys_arr.shape != (g_sz, k_sz, 3, 4):
        raise ValueError(f"Expected phys_u32 shape {(g_sz, k_sz, 3, 4)}, got {phys_arr.shape}")

    b2_arr = np.asarray(b2_danger_h, dtype=np.float64)
    if b2_arr.ndim == 3:
        if b2_arr.shape != (g_sz, 3, 34):
            raise ValueError(f"Expected b2_danger_h shape {(g_sz, 3, 34)}, got {b2_arr.shape}")
        b2_any = 1.0 - np.prod(1.0 - np.clip(b2_arr, 0.0, 1.0), axis=1)
    elif b2_arr.ndim == 2:
        if b2_arr.shape != (g_sz, 34):
            raise ValueError(f"Expected b2_danger_h shape {(g_sz, 34)}, got {b2_arr.shape}")
        b2_any = np.clip(b2_arr, 0.0, 1.0)
    else:
        raise ValueError(f"Expected b2_danger_h ndim 2 or 3, got shape={b2_arr.shape}")

    inc_ten = bool(include_tenpai)
    b2_ten: np.ndarray | None = None
    if inc_ten:
        if b2_tenpai_h is None:
            raise ValueError(
                "bernoulli_ep_include_tenpai=True requires calibrated b2_tenpai_h (b2_h)."
            )
        b2_ten = compute_b2_tenpai_probs_np(
            b2_tenpai_h, b2_logit_bias=b2_logit_bias, b2_is_nwm=b2_is_nwm
        )
        if int(b2_ten.shape[0]) != g_sz:
            raise ValueError(f"Expected b2_tenpai_h leading dim {g_sz}, got {b2_ten.shape}")

    lr_true_any: np.ndarray | None = None
    ten_true_bool: np.ndarray | None = None
    if phys_true_u32 is not None:
        pt_raw = np.asarray(phys_true_u32, dtype=np.uint32)
        pt = pt_raw[:, 0] if (pt_raw.ndim == 4 and pt_raw.shape[1] == 1) else pt_raw
        if pt.shape != (g_sz, 3, 4):
            raise ValueError(f"Expected phys_true_u32 shape {(g_sz, 3, 4)}, got {pt_raw.shape}")
        pt_w1 = pt[..., 1].astype(np.uint64)
        pt_w2 = pt[..., 2]
        pt_hi = ((pt_w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
        pt_lr3 = pt_w1 | (pt_hi << np.uint64(32))
        lr_true_any = pt_lr3[..., 0] | pt_lr3[..., 1] | pt_lr3[..., 2]
        if inc_ten:
            ten_true_bool = ((pt_w2 >> np.uint32(4)) & np.uint32(1)) != 0

    sl_faces = (
        np.full((g_sz, 0), -1, dtype=np.int32)
        if shortlist_tile_faces is None
        else np.asarray(shortlist_tile_faces, dtype=np.int32)
    )
    if sl_faces.ndim != 2 or int(sl_faces.shape[0]) != g_sz:
        raise ValueError(f"Expected shortlist_tile_faces shape ({g_sz}, M), got {sl_faces.shape}")

    true_tilt = np.zeros((g_sz,), dtype=np.float64)
    if g_sz == 0 or k_sz == 0:
        lw_empty = np.empty((g_sz, k_sz), dtype=np.float64)
        return (lw_empty, true_tilt) if phys_true_u32 is not None else lw_empty

    p_prior, has_mass, valid = _softmax_valid_p_norm_np(wv_u8, lw_f64, temp)
    inv_temp = 1.0 / max(float(temp), 1.0e-6)
    with np.errstate(invalid="ignore", over="ignore"):
        lw_out = np.where(valid, lw_f64 * inv_temp, -np.inf)

    if (not inc_ten) and int(sl_faces.shape[1]) == 0:
        return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out

    w1 = phys_arr[..., 1].astype(np.uint64)
    w2 = phys_arr[..., 2]
    lr_hi = ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    lr_3 = w1 | (lr_hi << np.uint64(32))
    lr_any_u64 = lr_3[..., 0] | lr_3[..., 1] | lr_3[..., 2]
    ten_bool: np.ndarray | None = ((w2 >> np.uint32(4)) & np.uint32(1)) != 0 if inc_ten else None
    rii_bool: np.ndarray | None = ((w2 >> np.uint32(7)) & np.uint32(1)) != 0 if inc_ten else None

    opp_rii_list: list[list[bool]] | None = None
    b2_ten_list: list[list[float]] | None = None
    if inc_ten:
        assert rii_bool is not None and b2_ten is not None
        opp_rii_list = np.any(rii_bool & valid[:, :, None], axis=1).tolist()
        b2_ten_list = b2_ten.tolist()

    sl_list = sl_faces.tolist()
    has_mass_list = has_mass.tolist()
    act_roots: list[int] = []
    act_faces: list[list[int]] = []
    act_ten_opps: list[list[int]] = []
    m_max = 0
    for g in range(g_sz):
        if not has_mass_list[g]:
            continue
        uniq_faces = list(dict.fromkeys(x for x in sl_list[g] if 0 <= x < 34))
        ten_opps: list[int] = []
        if inc_ten:
            assert b2_ten_list is not None and opp_rii_list is not None
            rii_g = opp_rii_list[g]
            bt_g = b2_ten_list[g]
            ten_opps = [
                o for o in range(3) if (not rii_g[o]) and (1.0e-4 < bt_g[o] < (1.0 - 1.0e-4))
            ]
        m_g = len(uniq_faces) + len(ten_opps)
        if m_g == 0:
            continue
        act_roots.append(g)
        act_faces.append(uniq_faces)
        act_ten_opps.append(ten_opps)
        m_max = max(m_max, m_g)

    if not act_roots:
        return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out

    has_tel = telemetry is not None and hasattr(telemetry, "bernoulli_ep_roots")
    cpp_bep_fn = None if (force_python or m_max > 8) else _get_cpp_bernoulli_ep_batch()
    if cpp_bep_fn is not None:
        g_act = len(act_roots)
        act_idx = np.asarray(act_roots, dtype=np.intp)
        p_prior_act = np.ascontiguousarray(p_prior[act_idx], dtype=np.float64)
        q_target = np.zeros((g_act, m_max), dtype=np.float64)
        m_per_root = np.empty((g_act,), dtype=np.int32)
        ron_bits = np.zeros((g_act, m_max), dtype=np.uint64)

        ron_i: list[int] = []
        ron_g: list[int] = []
        ron_c: list[int] = []
        ron_f: list[int] = []
        ten_i: list[int] = []
        ten_g: list[int] = []
        ten_c: list[int] = []
        ten_o: list[int] = []
        for idx, (g, f_list, t_list) in enumerate(zip(act_roots, act_faces, act_ten_opps)):
            nf = len(f_list)
            m_per_root[idx] = nf + len(t_list)
            for c, f in enumerate(f_list):
                ron_bits[idx, c] = np.uint64(1) << np.uint64(f)
                ron_i.append(idx)
                ron_g.append(g)
                ron_c.append(c)
                ron_f.append(f)
            for j, o in enumerate(t_list):
                ten_i.append(idx)
                ten_g.append(g)
                ten_c.append(nf + j)
                ten_o.append(o)

        phi_true_act: np.ndarray | None = None
        if ron_i:
            phi_u8 = ((lr_any_u64[act_idx, None, :] & ron_bits[:, :, None]) != np.uint64(0)).astype(
                np.uint8
            )
            q_target[np.asarray(ron_i, dtype=np.intp), np.asarray(ron_c, dtype=np.intp)] = b2_any[
                np.asarray(ron_g, dtype=np.intp), np.asarray(ron_f, dtype=np.intp)
            ]
            if lr_true_any is not None:
                phi_true_act = ((lr_true_any[act_idx, None] & ron_bits) != np.uint64(0)).astype(
                    np.float64
                )
        else:
            phi_u8 = np.zeros((g_act, m_max, k_sz), dtype=np.uint8)
            if lr_true_any is not None:
                phi_true_act = np.zeros((g_act, m_max), dtype=np.float64)

        if ten_i:
            assert ten_bool is not None and b2_ten is not None
            ti_arr = np.asarray(ten_i, dtype=np.intp)
            tg_arr = np.asarray(ten_g, dtype=np.intp)
            tc_arr = np.asarray(ten_c, dtype=np.intp)
            to_arr = np.asarray(ten_o, dtype=np.intp)
            phi_u8[ti_arr, tc_arr, :] = ten_bool[tg_arr, :, to_arr]
            q_target[ti_arr, tc_arr] = b2_ten[tg_arr, to_arr]
            if phi_true_act is not None:
                assert ten_true_bool is not None
                phi_true_act[ti_arr, tc_arr] = ten_true_bool[tg_arr, to_arr]

        if not bool(np.all(np.isfinite(q_target))):
            raise ValueError("m_dir contains non-finite values")

        res_cpp = cpp_bep_fn(
            p_prior_act,
            np.ascontiguousarray(phi_u8, dtype=np.uint8),
            q_target,
            m_per_root,
            tau_f,
            eta_f,
            40,
            1.0e-12,
            0,
        )
        delta_lw_b = res_cpp["delta_lw_f64"]
        v_act = valid[act_idx]
        with np.errstate(invalid="ignore"):
            lw_out[act_idx] = np.where(v_act, lw_out[act_idx] + delta_lw_b, -np.inf)
        if phi_true_act is not None:
            lam_eff_b = res_cpp["lam_eff_f64"]
            true_tilt[act_idx] = np.einsum("gm,gm->g", phi_true_act, lam_eff_b, dtype=np.float64)
        if has_tel:
            assert telemetry is not None
            telemetry.bernoulli_ep_roots += g_act
            telemetry.bernoulli_ep_kl_sum += float(np.sum(res_cpp["kl_div_f64"]))
            telemetry.bernoulli_ep_tr_hits += int(np.sum(res_cpp["tr_active_u8"] != 0))
            telemetry.bernoulli_ep_ess_ratio_sum += float(np.sum(res_cpp["ess_ratio_f64"]))
        return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out

    from hydra3_v8.diag_s7_replica_and_dr import bernoulli_deviance_trust_region_ep

    for g, uniq_faces, ten_opps in zip(act_roots, act_faces, act_ten_opps):
        vg = valid[g]
        bits_u: np.ndarray | None = None
        phi_ron: np.ndarray | None = None
        m_ron: np.ndarray | None = None
        if uniq_faces:
            bits_u = np.left_shift(np.uint64(1), np.asarray(uniq_faces, dtype=np.uint64))
            phi_ron = ((lr_any_u64[g, :, None] & bits_u[None, :]) != np.uint64(0)).astype(
                np.float64
            )
            m_ron = b2_any[g, uniq_faces]

        if ten_opps:
            assert ten_bool is not None and b2_ten is not None
            phi_ten = ten_bool[g][:, ten_opps].astype(np.float64)
            m_ten = b2_ten[g, ten_opps]
            if phi_ron is not None:
                assert m_ron is not None
                phi_g = np.concatenate((phi_ron, phi_ten), axis=1)
                m_dir_g = np.concatenate((m_ron, m_ten), axis=0)
            else:
                phi_g = phi_ten
                m_dir_g = m_ten
        else:
            assert phi_ron is not None and m_ron is not None
            phi_g = phi_ron
            m_dir_g = m_ron

        ep = bernoulli_deviance_trust_region_ep(
            p_prior[g], phi_g, m_dir_g, tau=tau_f, eta_ess=eta_f, max_iter=40, tol=1.0e-12
        )
        lw_out[g, vg] = lw_out[g, vg] + (phi_g[vg] @ ep.lam_eff)
        if lr_true_any is not None:
            if bits_u is not None and ten_opps:
                assert ten_true_bool is not None
                phi_t = np.concatenate(
                    (
                        ((lr_true_any[g] & bits_u) != np.uint64(0)).astype(np.float64),
                        ten_true_bool[g, ten_opps].astype(np.float64),
                    ),
                    axis=0,
                )
            elif bits_u is not None:
                phi_t = ((lr_true_any[g] & bits_u) != np.uint64(0)).astype(np.float64)
            else:
                assert ten_true_bool is not None
                phi_t = ten_true_bool[g, ten_opps].astype(np.float64)
            true_tilt[g] = float(phi_t @ ep.lam_eff)
        if has_tel:
            assert telemetry is not None
            telemetry.bernoulli_ep_roots += 1
            telemetry.bernoulli_ep_kl_sum += float(ep.kl_div)
            if ep.trust_region_active:
                telemetry.bernoulli_ep_tr_hits += 1
            telemetry.bernoulli_ep_ess_ratio_sum += float(ep.ess_ratio)

    return (lw_out, true_tilt) if phys_true_u32 is not None else lw_out


def plan_adaptive_k_stages(k_min: int, k_max: int) -> tuple[tuple[int, int], ...]:
    """Return doubling world-range stages `(w_start, w_end)` from `k_min` up to `k_max`."""
    km, kx = int(k_min), int(k_max)
    if km <= 0 or kx <= 0:
        raise ValueError(f"k_min ({km}) and k_max ({kx}) must both be positive")
    stages: list[tuple[int, int]] = []
    prev, cur = 0, min(km, kx)
    while prev < kx:
        stages.append((prev, cur))
        prev = cur
        cur = min(cur * 2, kx)
    return tuple(stages)


def asympcs_prune_survivors(
    log_pi_s: np.ndarray,
    q_s_cum: np.ndarray,
    w_cum: np.ndarray,
    tau: float,
    alpha: float,
    rho: float = 0.5,
    payoff_range: float = 22.0 / 12.0,
    m_init: int | None = None,
    *,
    ctrl_bank_mean: np.ndarray | None = None,
    ctrl_worlds: np.ndarray | None = None,
) -> np.ndarray:
    """Return surviving local indices `[<= S]` after paired-CRN anytime-valid AsympCS pruning."""
    lp = np.asarray(log_pi_s, dtype=np.float64)
    qs = np.asarray(q_s_cum, dtype=np.float64)
    ww = np.asarray(w_cum, dtype=np.float64)
    s_cnt = int(lp.shape[0])
    if s_cnt <= 1:
        return np.arange(s_cnt, dtype=np.int32)
    w_sum = float(np.sum(ww))
    if qs.shape[1] < 2 or w_sum <= 0.0:
        return np.arange(s_cnt, dtype=np.int32)
    if (ctrl_bank_mean is None) != (ctrl_worlds is None):
        raise ValueError("ctrl_bank_mean and ctrl_worlds must both be provided or both be None")

    p_w = ww / w_sum
    n_eff = 1.0 / max(float(np.sum(p_w * p_w)), 1.0e-30)
    if n_eff <= 1.0 + 1.0e-9:
        return np.arange(s_cnt, dtype=np.int32)

    tau_f, rho_f, r_f = float(tau), float(rho), max(0.0, float(payoff_range))
    if ctrl_bank_mean is not None and ctrl_worlds is not None:
        c_bar = np.asarray(ctrl_bank_mean, dtype=np.float64)
        cw = np.asarray(ctrl_worlds, dtype=np.float64)
        if c_bar.shape != lp.shape or cw.shape != qs.shape:
            raise ValueError(
                f"Control variate shape mismatch: c_bar={c_bar.shape}, cw={cw.shape}, "
                f"expected ({lp.shape}, {qs.shape})"
            )
        res_s = qs - cw
        q_bar = c_bar + (res_s @ p_w)
        scores = q_bar + tau_f * lp
        best_idx = int(np.argmax(scores))
        delta = scores[best_idx] - scores
        res_diff = res_s[best_idx][None, :] - res_s
        res_mu = res_diff @ p_w
        var_w = ((res_diff - res_mu[:, None]) ** 2) @ p_w
    else:
        scores = (qs @ p_w) + tau_f * lp
        best_idx = int(np.argmax(scores))
        diff = (qs[best_idx][None, :] + tau_f * lp[best_idx]) - (qs + tau_f * lp[:, None])
        delta = diff @ p_w
        var_w = ((diff - delta[:, None]) ** 2) @ p_w
    bonf_m = max((int(m_init) if m_init is not None else s_cnt) - 1, 1)
    alpha_g = max(min(float(alpha) / float(bonf_m), 1.0 - 1.0e-12), 1.0e-15)
    n_rho2 = n_eff * (rho_f * rho_f)
    c_factor = math.sqrt(
        (2.0 * (n_rho2 + 1.0) / max(n_eff * n_rho2, 1.0e-30))
        * math.log(math.sqrt(n_rho2 + 1.0) / alpha_g)
    )
    # Bounded-range rare-event variance pseudocount prevents zero-variance spurious pruning.
    var_floor = (0.25 * r_f * r_f) / max(n_eff * n_eff, 1.0)
    s_pair = np.sqrt(np.maximum(0.0, var_w * (n_eff / max(n_eff - 1.0, 1.0e-9))) + var_floor)
    rad = s_pair * c_factor
    keep = (np.arange(s_cnt) == best_idx) | (~(delta > rad))
    return np.flatnonzero(keep).astype(np.int32)


class PlannedWave(NamedTuple):
    """One CRN-preserving pure-model ragged rollout wave sized to `<= wave_cap` lanes."""

    root_ids: np.ndarray
    pair_root_local: np.ndarray
    pair_root_global: np.ndarray
    pair_cand_pos: np.ndarray
    pair_cand_act_id: np.ndarray
    init_bucket: int
    model_idx: int
    world_cols: np.ndarray
    is_s4w: bool = False


def pick_bucket(n_items: int, buckets: tuple[int, ...]) -> int:
    """Select the smallest static bucket >= `n_items` (clamped to `buckets[-1]`)."""
    return next((b for b in buckets if n_items <= b), buckets[-1])


def prefetch_d2h(arr: Any) -> None:
    """Kick off non-blocking D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


def extract_genbutsu_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract strictly public `[G, 3, 34]` uint8 genbutsu mask from wire-v6/v7 tokens."""
    f32 = _bf16_u16_to_f32(np.asarray(tok_pub_128)[:, 0:34, _GENBUTSU_COLS])
    hi = f32 > 0.5
    return np.ascontiguousarray(np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2), dtype=np.uint8)


def extract_zero_risk_np(tok_pub_u16: np.ndarray, genb_u8: np.ndarray | None = None) -> np.ndarray:
    """Extract exact `[G, 3, 34]` uint8 0%-Ron-risk mask (genbutsu | 4th-copy dead-kabe/honor).

    Applies exact Kokushi guard to all 13 orphans (terminals + honors): a 4th orphan is non-genb
    0%-risk against opp `o` iff `opp_mc[o] > 0` (any meld incl. Ankan) or `>= 2` orphans have
    `seen == 4`.
    """
    tok = np.asarray(tok_pub_u16)
    genb = extract_genbutsu_np(tok) if genb_u8 is None else np.asarray(genb_u8, dtype=np.uint8)
    g_sz = int(tok.shape[0])
    w_tok = int(tok.shape[-1]) if tok.ndim == 3 else 0
    if g_sz == 0 or w_tok <= TOK_TILE_COL_SEEN4:
        return np.ascontiguousarray(genb > 0, dtype=np.uint8)

    is4 = _bf16_u16_to_f32(tok[:, 0:34, TOK_TILE_COL_SEEN4]) > 0.5
    s4 = is4[:, :27].reshape(g_sz, 3, 9)
    l_dead = np.ones((g_sz, 3, 9), dtype=bool)
    l_dead[:, :, 2:] = s4[:, :, :-2] | s4[:, :, 1:-1]
    m_dead = np.ones((g_sz, 3, 9), dtype=bool)
    m_dead[:, :, 1:8] = s4[:, :, :-2] | s4[:, :, 2:]
    r_dead = np.ones((g_sz, 3, 9), dtype=bool)
    r_dead[:, :, :7] = s4[:, :, 1:-1] | s4[:, :, 2:]
    seq_dead_27 = (l_dead & m_dead & r_dead).reshape(g_sz, 27)

    if w_tok > TOK_SEAT_COL_MELD_COUNT:
        opp_mc = np.maximum(
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71]),
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT]),
        )
    elif w_tok > TOK_SEAT_COL_MELD_COUNT_V71:
        opp_mc = _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71])
    else:
        opp_mc = np.zeros((g_sz, 3), dtype=np.float32)

    kokushi_dead = (opp_mc > np.float32(0.125)) | (
        np.sum(is4[:, _ORPHANS_13], axis=-1)[:, None] >= 2
    )
    non_genb_0risk = np.concatenate([is4[:, :27] & seq_dead_27, is4[:, 27:34]], axis=-1)[
        :, None, :
    ] & ((~_IS_ORPHAN_34)[None, None, :] | kokushi_dead[:, :, None])
    return np.ascontiguousarray((genb > 0) | non_genb_0risk, dtype=np.uint8)


def apply_prior_kl_floor_np(
    log_pi: np.ndarray,
    prior_kl_floor: float = 0.0,
    *,
    skip_floor: bool = False,
) -> np.ndarray:
    """Apply Ataraxos uniform-magnet KL floor relative to top-1 prior when `prior_kl_floor < 0`.

    When `skip_floor=True` (e.g. Oorasu 4th-place must-push guard), preserves exact raw
    `log_pi - max(log_pi)` without clamping so strong anti-fold actor barriers remain intact.
    """
    lp = np.asarray(log_pi, dtype=np.float64)
    fl = float(prior_kl_floor)
    if (not math.isfinite(fl)) or fl > 0.0:
        raise ValueError(f"prior_kl_floor must be finite and <= 0.0, got {prior_kl_floor!r}")
    if fl == 0.0 or lp.size == 0:
        return lp
    rel = lp - float(np.max(lp))
    if skip_floor:
        return rel
    return np.maximum(rel, fl)


def build_shortlist_np(
    logits_32: np.ndarray,
    legal_count: int,
    shortlist_m: int,
    min_prior: float,
    mass_target: float = 0.98,
    pure_fold_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to `shortlist_m` top legal actions with prior >= `min_prior` covering mass.

    When `pure_fold_mask` (`[lc]` bool) is provided, Pass 1 keeps at most one pure-fold 0%-risk
    slot (deferring extras so push/non-fold alternatives stay in the shortlist) and Pass 2
    backfills from deferred slots up to `shortlist_m` without merging logits via `logaddexp`.
    """
    lc = min(max(int(legal_count), 0), int(logits_32.shape[-1]))
    if lc <= 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float64)
    lg = np.asarray(logits_32[:lc], dtype=np.float64)
    mx = float(np.max(lg))
    log_pi = lg - (mx + math.log(float(np.sum(np.exp(np.maximum(lg - mx, -80.0))))))
    pi = np.exp(np.maximum(log_pi, -80.0))

    m_cap = max(int(shortlist_m), 1)
    order = np.argsort(-lg, kind="stable")
    s0 = int(order[0])
    chosen = [s0]
    cum = float(pi[s0])
    has_pure_fold = bool(pure_fold_mask[s0]) if pure_fold_mask is not None else False
    deferred: list[int] = []
    for idx_np in order[1:]:
        if len(chosen) >= m_cap:
            break
        idx = int(idx_np)
        if float(lg[idx]) <= -1.0e20 or float(pi[idx]) < float(min_prior):
            break
        if pure_fold_mask is not None and bool(pure_fold_mask[idx]):
            if has_pure_fold:
                deferred.append(idx)
                continue
            has_pure_fold = True
        chosen.append(idx)
        cum += float(pi[idx])
        if len(chosen) >= 2 and cum >= float(mass_target):
            break
    if len(chosen) < m_cap and deferred:
        chosen.extend(deferred[: m_cap - len(chosen)])
    slots = np.asarray(chosen, dtype=np.int32)
    return slots, log_pi[slots]


def detect_s4w_roots_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Detect South-4 / West-1+ (`is_oorasu | is_overtime | is_south4_plus`) roots `[B]` bool."""
    tok = np.asarray(tok_pub_128)
    b_sz = int(tok.shape[0]) if tok.ndim >= 1 else 0
    if b_sz == 0:
        return np.zeros((0,), dtype=bool)
    w_tok = int(tok.shape[-1]) if tok.ndim == 3 else 0
    if tok.ndim == 3 and tok.shape[1] > TOK_MATCH_ROW and w_tok > TOK_MATCH_COL_IS_OVERTIME:
        is_s4w = (_bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU]) > 0.5) | (
            _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OVERTIME]) > 0.5
        )
        if w_tok > TOK_MATCH_COL_IS_SOUTH4_PLUS:
            is_s4w = is_s4w | (
                _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS]) > 0.5
            )
        return np.asarray(is_s4w, dtype=bool)
    return np.zeros((b_sz,), dtype=bool)


def detect_oorasu_4th_must_push_np(tok_u16: np.ndarray) -> np.ndarray:
    """Detect Oorasu/West 4th-place non-sub30k must-push roots `[B]` bool."""
    tok = np.asarray(tok_u16)
    b_sz = int(tok.shape[0]) if tok.ndim >= 1 else 0
    if b_sz == 0:
        return np.zeros((0,), dtype=bool)
    is_s4w = detect_s4w_roots_np(tok)
    if (
        tok.ndim != 3
        or int(tok.shape[1]) <= TOK_MATCH_ROW
        or int(tok.shape[-1]) <= TOK_MATCH_COL_OORASU_SUB30K
    ):
        return np.zeros((b_sz,), dtype=bool)
    is_hero_4th = _bf16_u16_to_f32(tok[:, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH]) > 0.5
    is_sub30k = _bf16_u16_to_f32(tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K]) > 0.5
    return np.asarray(is_s4w & is_hero_4th & (~is_sub30k), dtype=bool)


def detect_threat_turns_np(
    tok_pub_128: np.ndarray,
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect per-root threat flags from strictly public v6/v7 tokens and legal descriptors.

    Returns `(is_threat [B], opp_riichi [B, 3], opp_meld2 [B, 3], opp_dealer [B, 3], opp_mc [B, 3])`.
    Threat turns include: any opp in Riichi (`Seat[35..37]` col 94/26), any opp `meld_counts >= 2`
    (`Seat[35..37]` col 93/32/33 >= 0.5), Hero legal Riichi or Call/Kan (`desc_bk[..., 1] in 3..8`),
    or South-4 / West (`Match[38]` col 9, 10, or 107).
    """
    tok = np.asarray(tok_pub_128)
    b_sz = int(tok.shape[0])
    if b_sz == 0:
        return (
            np.zeros((0,), dtype=bool),
            np.zeros((0, 3), dtype=bool),
            np.zeros((0, 3), dtype=bool),
            np.zeros((0, 3), dtype=bool),
            np.zeros((0, 3), dtype=np.float32),
        )
    w_tok = int(tok.shape[-1]) if tok.ndim == 3 else 0
    if w_tok > TOK_SEAT_COL_RIICHI:
        opp_rii = (_bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5) | (
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI_V71]) > 0.5
        )
        opp_mc = np.maximum(
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT]),
            np.maximum(
                _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71]),
                _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_OPEN_MELD_COUNT]),
            ),
        )
        opp_dlr = _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_IS_DEALER]) > 0.5
    elif w_tok > TOK_SEAT_COL_OPEN_MELD_COUNT:
        opp_rii = _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI_V71]) > 0.5
        opp_mc = np.maximum(
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_MELD_COUNT_V71]),
            _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_OPEN_MELD_COUNT]),
        )
        opp_dlr = _bf16_u16_to_f32(tok[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_IS_DEALER]) > 0.5
    else:
        opp_rii = np.zeros((b_sz, 3), dtype=bool)
        opp_mc = np.zeros((b_sz, 3), dtype=np.float32)
        opp_dlr = np.zeros((b_sz, 3), dtype=bool)
    opp_m2 = opp_mc > np.float32(0.375)

    is_s4w = detect_s4w_roots_np(tok)

    lc = np.asarray(legal_counts, dtype=np.int32)
    kind = np.asarray(desc_bk[:, :, DESC_COL_KIND], dtype=np.int32)
    valid_k = np.arange(int(kind.shape[1]), dtype=np.int32)[None, :] < lc[:, None]
    hero_rc = np.any(valid_k & (kind >= KIND_RIICHI_DISCARD) & (kind <= KIND_KAKAN), axis=-1)
    is_threat = np.any(opp_rii, axis=-1) | np.any(opp_m2, axis=-1) | is_s4w | hero_rc
    return is_threat, opp_rii, opp_m2, opp_dlr, opp_mc


def inject_safe_shortlist_cand_np(
    slots: np.ndarray,
    lps: np.ndarray,
    eff_logits_32: np.ndarray,
    desc_32x16: np.ndarray,
    legal_count: int,
    shortlist_m: int,
    genbutsu_3x34: np.ndarray,
    opp_riichi_3: np.ndarray,
    opp_meld2_3: np.ndarray,
    opp_dealer_3: np.ndarray | None = None,
    opp_meld_cnt_3: np.ndarray | None = None,
    zero_risk_3x34: np.ndarray | None = None,
    b2_danger_3x34: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Guarantee at least one 0%-risk (or lowest-`b2_danger`) dama discard against opp threat(s).

    Checks universal 0%-risk (`zero_risk_3x34` if given, else `genbutsu_3x34`) against all
    threatening opponents first, falling back to all Riichi opponents, single highest-priority
    threatening opponent, and finally Tier-3 `argmin b2_danger` over legal dama discards when
    `b2_danger_3x34` is provided and 0 zero-risk dama discards exist. Bypasses `min_prior` when
    injecting, appends if `len < shortlist_m`, otherwise replaces `shortlist_m - 1`, and never
    replaces `slots[0]`.
    """
    m_cap = max(int(shortlist_m), 1)
    if slots.size == 0 or m_cap < 2:
        return slots, lps, False
    rii_opps = [o for o in range(3) if bool(opp_riichi_3[o])]
    m2_opps = [o for o in range(3) if bool(opp_meld2_3[o]) and (not bool(opp_riichi_3[o]))]
    if not rii_opps and not m2_opps:
        return slots, lps, False

    lc = min(max(int(legal_count), 0), int(eff_logits_32.shape[-1]))
    if lc <= 0:
        return slots, lps, False
    lg = np.asarray(eff_logits_32[:lc], dtype=np.float64)
    kind = np.asarray(desc_32x16[:lc, DESC_COL_KIND], dtype=np.int32)
    face = np.asarray(desc_32x16[:lc, DESC_COL_PRIMARY_FACE], dtype=np.int32)
    disc_ok = (
        (lg > -1.0e20)
        & ((kind == KIND_DISCARD) | (kind == KIND_TSUMOGIRI))
        & (face >= 0)
        & (face < 34)
    )
    disc_slots = np.flatnonzero(disc_ok).tolist()
    if not disc_slots:
        return slots, lps, False

    safe_mask = np.asarray(
        genbutsu_3x34 if zero_risk_3x34 is None else zero_risk_3x34, dtype=np.uint8
    )
    dlr = (
        np.zeros((3,), dtype=bool) if opp_dealer_3 is None else np.asarray(opp_dealer_3, dtype=bool)
    )
    mc3 = (
        np.zeros((3,), dtype=np.float32)
        if opp_meld_cnt_3 is None
        else np.asarray(opp_meld_cnt_3, dtype=np.float32)
    )
    rii_sorted = sorted(rii_opps, key=lambda o: (not bool(dlr[o]), o))
    m2_sorted = sorted(m2_opps, key=lambda o: (-float(mc3[o]), not bool(dlr[o]), o))
    all_threats = rii_sorted + m2_sorted

    target_groups: list[list[int]] = [all_threats]
    if len(rii_sorted) >= 2 and m2_sorted:
        target_groups.append(rii_sorted)
    if len(all_threats) > 1:
        for o in all_threats:
            target_groups.append([o])

    chosen_safe_pool: list[int] | None = None
    for grp in target_groups:
        pool = [s for s in disc_slots if all(int(safe_mask[o, int(face[s])]) > 0 for o in grp)]
        if pool:
            chosen_safe_pool = pool
            break

    if chosen_safe_pool is not None:
        safe_set = set(chosen_safe_pool)
        if any(int(s) in safe_set for s in slots.tolist()):
            return slots, lps, False
        best_safe = max(chosen_safe_pool, key=lambda s: (float(lg[s]), -int(s)))
    elif b2_danger_3x34 is not None:
        slot_set = {int(s) for s in slots.tolist()}
        outside_disc = [s for s in disc_slots if s not in slot_set]
        if not outside_disc:
            return slots, lps, False
        b2d = np.clip(
            np.nan_to_num(
                np.asarray(b2_danger_3x34, dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0
            ),
            0.0,
            1.0,
        )
        p_any_face = 1.0 - np.prod(1.0 - b2d[all_threats, :], axis=0)
        disc_set = set(disc_slots)
        cur_dama = [int(s) for s in slots.tolist() if int(s) in disc_set]
        min_cur_p = min(
            (float(p_any_face[int(face[s])]) for s in cur_dama),
            default=float("inf"),
        )
        s_min = min(
            outside_disc,
            key=lambda s: (float(p_any_face[int(face[s])]), -float(lg[s]), int(s)),
        )
        if float(p_any_face[int(face[s_min])]) + 1.0e-4 >= min_cur_p:
            return slots, lps, False
        best_safe = s_min
    else:
        return slots, lps, False

    mx = float(np.max(lg))
    log_z = mx + math.log(float(np.sum(np.exp(np.maximum(lg - mx, -80.0)))))
    lp_safe = float(lg[best_safe]) - log_z

    if int(slots.size) < m_cap:
        new_slots = np.append(slots, np.int32(best_safe)).astype(np.int32)
        new_lps = np.append(lps, np.float64(lp_safe)).astype(np.float64)
    else:
        new_slots = slots.copy()
        new_lps = lps.copy()
        new_slots[m_cap - 1] = np.int32(best_safe)
        new_lps[m_cap - 1] = np.float64(lp_safe)
    return new_slots, new_lps, True


def select_hard_turn_shortlists_np(
    eff_logits: np.ndarray,
    desc_h: np.ndarray,
    lc: np.ndarray,
    tok_h: np.ndarray,
    has_ct: np.ndarray,
    eff_cnt: np.ndarray,
    *,
    margin_thr: float,
    shortlist_m: int,
    min_prior: float,
    threat_margin_thr: float = -1.0,
    inject_safe_shortlist: bool = False,
    stratify_defensive: bool = False,
    zero_risk_3x34: np.ndarray | None = None,
    b2_danger_3x34: np.ndarray | None = None,
    hard_gate_threat_only: bool = False,
    hard_gate_b2_danger_thr: float = 0.0,
    hard_gate_exclude_calm_hero_rc: bool = False,
) -> tuple[list[int], list[np.ndarray], list[np.ndarray], int]:
    """Gate hard turns and build shortlists with optional threat gate, dedup, and safe injection."""
    top2 = np.partition(eff_logits, 30, axis=-1)[:, 30:32]
    margins = top2[:, 1] - top2[:, 0]
    m_thr = float(margin_thr)
    t_thr = float(threat_margin_thr)
    hg_threat = bool(hard_gate_threat_only)
    hg_b2_thr = float(hard_gate_b2_danger_thr)
    need_threat = (
        (t_thr >= 0.0) or bool(inject_safe_shortlist) or bool(stratify_defensive) or hg_threat
    )
    if need_threat:
        is_threat, opp_rii, opp_m2, opp_dlr, opp_mc = detect_threat_turns_np(tok_h, desc_h, lc)
        if hg_threat:
            if bool(hard_gate_exclude_calm_hero_rc):
                gate_m: np.ndarray | None = (
                    np.any(opp_rii, axis=-1) | np.any(opp_m2, axis=-1) | detect_s4w_roots_np(tok_h)
                )
            else:
                gate_m = np.asarray(is_threat, dtype=bool)
            if hg_b2_thr > 0.0 and b2_danger_3x34 is not None:
                b2d_raw = np.asarray(b2_danger_3x34)
                b2d_dt = np.float64 if b2d_raw.dtype == np.float64 else np.float32
                b2d_arr = np.nan_to_num(
                    b2d_raw.astype(b2d_dt, copy=False), nan=0.0, posinf=1.0, neginf=0.0
                )
                if b2d_arr.ndim == 3 and b2d_arr.shape[0] == gate_m.shape[0] and b2d_arr.size > 0:
                    max_b2d = np.max(b2d_arr, axis=(1, 2))
                    gate_m = gate_m | (max_b2d >= np.asarray(hg_b2_thr, dtype=b2d_dt))
            thr_src = gate_m
        else:
            gate_m = None
            thr_src = is_threat
        if t_thr >= 0.0:
            threat_eff = 0.0 if (m_thr <= 0.0 or t_thr <= 0.0) else max(m_thr, t_thr)
            eff_thr = np.where(thr_src, threat_eff, m_thr)
            cand_m = (eff_cnt >= 2) & (~has_ct) & ((eff_thr <= 0.0) | (margins < eff_thr))
        else:
            cand_m = (eff_cnt >= 2) & (~has_ct) & ((m_thr <= 0.0) | (margins < m_thr))
        if gate_m is not None:
            cand_m = cand_m & gate_m
    else:
        opp_rii = opp_m2 = opp_dlr = opp_mc = None
        cand_m = (eff_cnt >= 2) & (~has_ct) & ((m_thr <= 0.0) | (margins < m_thr))

    cand_indices = np.flatnonzero(cand_m)
    need_zr = (bool(inject_safe_shortlist) or bool(stratify_defensive)) and cand_indices.size > 0
    if need_zr:
        zr_cand = (
            np.asarray(zero_risk_3x34, dtype=np.uint8)[cand_indices]
            if zero_risk_3x34 is not None
            else extract_zero_risk_np(tok_h[cand_indices])
        )
    else:
        zr_cand = None

    h_slots_l: list[int] = []
    h_cands: list[np.ndarray] = []
    h_lps: list[np.ndarray] = []
    n_injected = 0
    for loc_j, i in enumerate(cand_indices.tolist()):
        row_opp_threat = bool(
            opp_rii is not None
            and opp_m2 is not None
            and (bool(np.any(opp_rii[i])) or bool(np.any(opp_m2[i])))
        )
        do_inject = bool(inject_safe_shortlist) and row_opp_threat
        do_stratify = bool(stratify_defensive) and row_opp_threat
        pf_mask: np.ndarray | None = None
        if do_stratify and zr_cand is not None:
            assert opp_rii is not None and opp_m2 is not None
            tok_g = tok_h[i]
            if tok_g.ndim == 2 and tok_g.shape[-1] > TOK_TILE_COL_IS_MIN_D_SH:
                is_min_d_sh = _bf16_u16_to_f32(tok_g[:34, TOK_TILE_COL_IS_MIN_D_SH]) > 0.5
                if bool(np.any(is_min_d_sh)):
                    th_opps = [o for o in range(3) if bool(opp_rii[i, o]) or bool(opp_m2[i, o])]
                    univ_zr = np.all(zr_cand[loc_j, th_opps, :] > 0, axis=0)
                    lc_i = min(max(int(lc[i]), 0), int(eff_logits.shape[-1]))
                    k_i = np.asarray(desc_h[i, :lc_i, DESC_COL_KIND], dtype=np.int32)
                    f_i = np.asarray(desc_h[i, :lc_i, DESC_COL_PRIMARY_FACE], dtype=np.int32)
                    is_dama = (
                        ((k_i == KIND_DISCARD) | (k_i == KIND_TSUMOGIRI)) & (f_i >= 0) & (f_i < 34)
                    )
                    safe_f = np.where(is_dama, f_i, 0)
                    pf_mask = is_dama & univ_zr[safe_f] & (~is_min_d_sh[safe_f])
        cs, lpc = build_shortlist_np(
            eff_logits[i],
            int(lc[i]),
            shortlist_m,
            min_prior,
            mass_target=1.01 if do_inject else 0.98,
            pure_fold_mask=pf_mask,
        )
        if do_inject and zr_cand is not None:
            assert opp_rii is not None and opp_m2 is not None
            cs, lpc, did_inj = inject_safe_shortlist_cand_np(
                cs,
                lpc,
                eff_logits[i],
                desc_h[i],
                int(lc[i]),
                shortlist_m,
                zr_cand[loc_j],
                opp_rii[i],
                opp_m2[i],
                opp_dealer_3=None if opp_dlr is None else opp_dlr[i],
                opp_meld_cnt_3=None if opp_mc is None else opp_mc[i],
                zero_risk_3x34=zr_cand[loc_j],
                b2_danger_3x34=None if b2_danger_3x34 is None else b2_danger_3x34[i],
            )
            if did_inj:
                n_injected += 1
        if cs.size >= 2:
            h_slots_l.append(i)
            h_cands.append(cs)
            h_lps.append(lpc)
    return h_slots_l, h_cands, h_lps, n_injected


def unpack_encoded_b39(enc: Any, b_sz: int) -> Any:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into `[b_sz, 39, W]`."""
    import jax.numpy as jnp

    if int(enc.shape[1]) == 39:
        return enc
    n_use = (b_sz + 2) // 3
    e = enc[:n_use]
    out = jnp.stack([e[:, :39], e[:, 39:78], e[:, 78:117]], axis=1).reshape(n_use * 3, 39, -1)
    return out if n_use * 3 == b_sz else out[:b_sz]


@lru_cache(maxsize=64)
def _van_der_corput_phi2_np(k_o: int) -> np.ndarray:
    """Return base-2 Van der Corput radical inverse `phi_2(k)` in `[0, 1)` for `k = 0..k_o-1`."""
    n = max(1, int(k_o))
    if n == 1:
        phi = np.zeros((1,), dtype=np.float64)
        phi.setflags(write=False)
        return phi
    bits = (n - 1).bit_length()
    idx = np.arange(n, dtype=np.uint64)
    rev = np.zeros((n,), dtype=np.uint64)
    for b in range(bits):
        rev = (rev << np.uint64(1)) | ((idx >> np.uint64(b)) & np.uint64(1))
    phi = rev.astype(np.float64) / float(1 << bits)
    phi.setflags(write=False)
    return phi


def infonce_systematic_resample_np(
    worlds_4x37: np.ndarray,
    world_valid: np.ndarray,
    scores: np.ndarray,
    k_out: int,
    temp: float,
    seed: int,
    sort_keys: np.ndarray | None = None,
    *,
    resample_meta_out: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic Randomly Shifted Van der Corput resampling `[G, K_prop, *D] -> [G, k_out, *D]`.

    Draws `u_full ~ Uniform[0, 1)` per root and evaluates `u[g, k] = (u_full[g] + phi_2(k)) % 1.0`
    so every individual sample is exact `Uniform[0, 1)` (`E[count_i] = k_out * p_i`) and every
    dyadic prefix `[0:2^m)` (`K/4`, `K/2`, `K`) is an exact uniformly stratified sample on `[0, 1)`.
    Preserves arbitrary payload trailing shape `*D` (e.g. `(4, 37)` worlds or `(3, 4)` physics)
    and dtype (`uint8`, `uint32`, `float32`, ...).
    When `sort_keys [G, K_prop]` is provided, valid proposal worlds are stably sorted by `sort_keys`
    prior to CDF inversion (Gerber & Chopin SQMC).
    """
    w_in = np.asarray(worlds_4x37)
    if w_in.ndim < 2:
        raise ValueError(f"worlds_4x37 must have ndim >= 2, got shape {w_in.shape}")
    wv_in = np.asarray(world_valid, dtype=np.uint8)
    sc_in = np.asarray(scores, dtype=np.float64)
    keys_in = (
        None
        if sort_keys is None
        else np.nan_to_num(
            np.asarray(sort_keys, dtype=np.float64), nan=0.0, posinf=1.0e9, neginf=-1.0e9
        )
    )
    g_sz, k_prop, k_o = int(w_in.shape[0]), int(w_in.shape[1]), max(1, int(k_out))
    w_out = np.zeros((g_sz, k_o, *w_in.shape[2:]), dtype=w_in.dtype)
    wv_out = np.zeros((g_sz, k_o), dtype=np.uint8)
    if g_sz == 0 or k_prop <= 0:
        if resample_meta_out is not None:
            resample_meta_out.clear()
            resample_meta_out["chosen_idx"] = np.zeros((g_sz, k_o), dtype=np.int32)
            resample_meta_out["p_norm"] = np.zeros((g_sz, max(k_prop, 0)), dtype=np.float64)
            resample_meta_out["has_valid"] = np.zeros((g_sz,), dtype=bool)
        return w_out, wv_out, np.zeros((g_sz,), dtype=np.float32)

    valid = (wv_in > 0) & np.isfinite(sc_in)
    n_v = np.sum(valid, axis=-1)
    scaled = np.where(valid, sc_in / max(float(temp), 1.0e-6), -1.0e30)
    mx = np.max(scaled, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(np.maximum(scaled - mx, -80.0)), 0.0)
    se = np.sum(ex, axis=-1, keepdims=True)
    pv = np.where(valid & (se > 1.0e-30), ex / np.maximum(se, 1.0e-30), 0.0)
    sum_p2 = np.maximum(np.sum(pv * pv, axis=-1), 1.0e-30)
    ess_f = np.where(n_v > 0, (1.0 / sum_p2) / np.maximum(n_v, 1), 0.0).astype(np.float32)

    with np.errstate(over="ignore"):
        g_idx = np.arange(1, g_sz + 1, dtype=np.uint64)
        z = np.uint64(int(seed) & ((1 << 64) - 1)) + g_idx * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        u_full = (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    phi2 = _van_der_corput_phi2_np(k_o)
    has_valid = n_v > 0
    p_sum = np.sum(pv, axis=-1, keepdims=True)
    p_eff = np.where(
        has_valid[:, None] & (p_sum <= 1.0e-30),
        np.where(valid, 1.0 / np.maximum(n_v[:, None], 1), 0.0),
        pv,
    )
    if keys_in is not None:
        sk = np.where(valid, keys_in, np.inf)
        order: np.ndarray | None = np.argsort(sk, axis=-1, kind="stable")
        p_ord = np.take_along_axis(p_eff, order, axis=-1)
    elif not bool(np.all(valid)):
        order = np.argsort(~valid, axis=-1, kind="stable")
        p_ord = np.take_along_axis(p_eff, order, axis=-1)
    else:
        order = None
        p_ord = p_eff

    cdf = np.minimum(np.cumsum(p_ord, axis=-1), 1.0)
    pos = np.arange(k_prop, dtype=np.intp)[None, :]
    last_v = np.maximum(n_v - 1, 0)[:, None]
    cdf = np.where(pos >= last_v, 1.0, cdf)
    u_all = np.mod(u_full[:, None] + phi2[None, :], 1.0)
    row_off = (np.arange(g_sz, dtype=np.float64) * 2.0)[:, None]
    sel = np.searchsorted(
        (cdf + row_off).ravel(),
        (u_all + row_off).ravel(),
        side="right",
    ).reshape(g_sz, k_o) - (np.arange(g_sz, dtype=np.intp)[:, None] * k_prop)
    np.clip(sel, 0, last_v, out=sel)
    chosen = sel if order is None else np.take_along_axis(order, sel, axis=-1)
    w_out = w_in[np.arange(g_sz, dtype=np.intp)[:, None], chosen]
    wv_out = np.broadcast_to(has_valid[:, None].astype(np.uint8), (g_sz, k_o)).copy()
    if not bool(np.all(has_valid)):
        empty_g = np.flatnonzero(~has_valid)
        w_out[empty_g] = 0
        m_fb = min(k_o, k_prop)
        w_out[empty_g, :m_fb] = w_in[empty_g, :m_fb]
    if resample_meta_out is not None:
        resample_meta_out.clear()
        resample_meta_out["chosen_idx"] = np.ascontiguousarray(chosen, dtype=np.int32)
        resample_meta_out["p_norm"] = np.ascontiguousarray(p_eff, dtype=np.float64)
        resample_meta_out["has_valid"] = np.ascontiguousarray(has_valid, dtype=bool)
    return w_out, wv_out, ess_f


def plan_crn_waves(
    root_cpos: Sequence[np.ndarray],
    root_cact: Sequence[np.ndarray],
    k_st: int,
    wave_cap: int,
    buckets: tuple[int, ...],
    *,
    model_idx: int = 0,
    world_cols: np.ndarray | None = None,
    num_models: int = 1,
    is_s4w: bool = False,
) -> list[PlannedWave]:
    """Pack `(root, cand)` pairs into balanced CRN-exact pure-model waves of `<= wave_cap` lanes."""
    k_i = int(k_st)
    tot_p = sum(int(cp.size) for cp in root_cpos)
    if k_i <= 0 or tot_p <= 0:
        return []
    w_cols = (
        np.arange(k_i, dtype=np.int32)
        if world_cols is None
        else np.ascontiguousarray(world_cols, dtype=np.int32)
    )
    max_p = max(1, int(wave_cap) // k_i)
    nonempty = sum(1 for cp in root_cpos if cp.size > 0)
    n_waves = max(1, math.ceil(tot_p / max_p))
    if (
        int(num_models) == 1
        and (not bool(is_s4w))
        and nonempty >= 2
        and n_waves == 1
        and tot_p * k_i >= 2048
    ):
        n_waves = 2

    waves: list[PlannedWave] = []
    cur: list[tuple[int, np.ndarray, np.ndarray]] = []
    cur_p = 0
    rem_p = tot_p
    rem_waves = n_waves

    def _emit(groups: Sequence[tuple[int, np.ndarray, np.ndarray]]) -> None:
        nonlocal rem_p, rem_waves
        r_ids = np.asarray([g for g, _, _ in groups], dtype=np.int32)
        r_loc = np.concatenate(
            [np.full(int(cp.size), i, dtype=np.int32) for i, (_, cp, _) in enumerate(groups)]
        )
        r_glb = np.concatenate([np.full(int(cp.size), g, dtype=np.int32) for g, cp, _ in groups])
        c_pos = np.concatenate([np.asarray(cp, dtype=np.int32) for _, cp, _ in groups])
        c_act = np.concatenate([np.asarray(ca, dtype=np.int32) for _, _, ca in groups])
        b_init = pick_bucket(int(c_pos.size) * k_i, buckets)
        waves.append(
            PlannedWave(
                r_ids, r_loc, r_glb, c_pos, c_act, b_init, int(model_idx), w_cols, bool(is_s4w)
            )
        )
        rem_p -= int(c_pos.size)
        rem_waves = max(1, rem_waves - 1)

    for g_idx, (cp, ca) in enumerate(zip(root_cpos, root_cact)):
        n_c = int(cp.size)
        if n_c <= 0:
            continue
        if n_c > max_p:
            if cur:
                _emit(cur)
                cur, cur_p = [], 0
            for off in range(0, n_c, max_p):
                _emit([(g_idx, cp[off : off + max_p], ca[off : off + max_p])])
            continue
        eff_waves = max(rem_waves, math.ceil(rem_p / max_p))
        lim_p = max_p if eff_waves <= 1 else min(max_p, max(1, math.ceil(rem_p / eff_waves)))
        if cur and cur_p + n_c > lim_p:
            _emit(cur)
            cur, cur_p = [], 0
        cur.append((g_idx, cp, ca))
        cur_p += n_c
    if cur:
        _emit(cur)
    return waves


def _plan_model_grouped_group(
    root_cpos: Sequence[np.ndarray],
    root_cact: Sequence[np.ndarray],
    w_s: int,
    w_e: int,
    num_models: int,
    wave_cap: int,
    buckets: tuple[int, ...],
    *,
    is_s4w: bool,
) -> list[PlannedWave]:
    p_cnt = max(1, int(num_models))
    per_model: list[list[PlannedWave]] = []
    for p in range(p_cnt):
        w_cols = np.asarray(
            [k for k in range(int(w_s), int(w_e)) if (k % p_cnt) == p],
            dtype=np.int32,
        )
        if w_cols.size == 0:
            continue
        w_p = plan_crn_waves(
            root_cpos,
            root_cact,
            int(w_cols.size),
            wave_cap,
            buckets,
            model_idx=p,
            world_cols=w_cols,
            num_models=p_cnt,
            is_s4w=is_s4w,
        )
        if w_p:
            per_model.append(w_p)
    if not per_model:
        return []
    interleaved: list[PlannedWave] = []
    max_len = max(len(ws) for ws in per_model)
    for idx in range(max_len):
        for ws in per_model:
            if idx < len(ws):
                interleaved.append(ws[idx])
    return interleaved


def plan_model_grouped_crn_waves(
    root_cpos: Sequence[np.ndarray],
    root_cact: Sequence[np.ndarray],
    w_s: int,
    w_e: int,
    num_models: int,
    wave_cap: int,
    buckets: tuple[int, ...],
    *,
    is_s4w_hard: np.ndarray | None = None,
    merge_within_wave_cap: bool = False,
) -> list[PlannedWave]:
    """Plan CRN-exact pure-model (`P=1`) waves interleaved across portfolio models.

    When `is_s4w_hard` (`bool[H]`) is provided, segregates `e1_s3` (`~is_s4w_hard`) and
    `s4_west` (`is_s4w_hard`) roots into separate waves (`e1_s3` first, tagged via
    `PlannedWave.is_s4w`) so 256-ply South-4/West-1 stragglers never inflate E1-S3 waves.
    When `merge_within_wave_cap=True` and combined E1 + S4W lanes for each portfolio model
    fit inside one `wave_cap` wave, packs them together to halve TPU wave launches and
    maximize MXU utilization without altering rollout math.
    """
    if is_s4w_hard is None:
        return _plan_model_grouped_group(
            root_cpos, root_cact, w_s, w_e, num_models, wave_cap, buckets, is_s4w=False
        )
    s4w_m = np.asarray(is_s4w_hard, dtype=bool)
    if s4w_m.ndim != 1 or int(s4w_m.shape[0]) != len(root_cpos):
        raise ValueError(
            f"is_s4w_hard shape {s4w_m.shape} does not match len(root_cpos)={len(root_cpos)}"
        )
    if merge_within_wave_cap and bool(np.any(~s4w_m)) and bool(np.any(s4w_m)):
        p_cnt = max(1, int(num_models))
        max_k_p = (max(0, int(w_e) - int(w_s)) + p_cnt - 1) // p_cnt
        tot_p = sum(int(cp.size) for cp in root_cpos)
        if tot_p * max_k_p <= int(wave_cap):
            return _plan_model_grouped_group(
                root_cpos, root_cact, w_s, w_e, num_models, wave_cap, buckets, is_s4w=False
            )
    empty_i32 = np.zeros((0,), dtype=np.int32)
    cpos_e1 = [cp if not bool(s4w_m[g]) else empty_i32 for g, cp in enumerate(root_cpos)]
    cact_e1 = [ca if not bool(s4w_m[g]) else empty_i32 for g, ca in enumerate(root_cact)]
    cpos_s4 = [cp if bool(s4w_m[g]) else empty_i32 for g, cp in enumerate(root_cpos)]
    cact_s4 = [ca if bool(s4w_m[g]) else empty_i32 for g, ca in enumerate(root_cact)]
    e1_waves = _plan_model_grouped_group(
        cpos_e1, cact_e1, w_s, w_e, num_models, wave_cap, buckets, is_s4w=False
    )
    s4_waves = _plan_model_grouped_group(
        cpos_s4, cact_s4, w_s, w_e, num_models, wave_cap, buckets, is_s4w=True
    )
    return e1_waves + s4_waves


def ensure_tpu_import_path() -> None:
    """Ensure `hydra3_tpu` package root is importable when launched from repo root."""
    tpu_pkg = str(Path(__file__).resolve().parents[1] / "hydra3_tpu")
    if tpu_pkg not in sys.path:
        sys.path.insert(0, tpu_pkg)


def load_ckpt_cfg(ckpt_path: str, wire_v: int | None = 6) -> Any:
    """Infer exact `V72ModelConfig` from safetensors tensor keys, shapes, and metadata."""
    from hydra3_tpu.config import infer_model_cfg_from_ckpt
    from safetensors import safe_open as st_safe_open

    with st_safe_open(str(ckpt_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        meta = dict(fh.metadata() or {})
    eff_wv = int(wire_v) if (wire_v is not None and int(wire_v) >= 7) else None
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset="auto",
        is_priv_qcritic=False,
        wire_version=eff_wv,
        metadata=meta,
    )


def pack_rollout_weights(params: Any, cfg: Any, ops: dict[str, Any], sh: Any) -> Any:
    """Pre-stack vertical VMEM `rollout_mega_6l` weights in TPU HBM when supported."""
    import jax
    from hydra3_tpu.config import supports_vertical_vmem_backbone

    mega = ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    if not can_pack:
        return None
    return jax.device_put(jax.jit(lambda p: mega.pack_weights(p, cfg))(params), sh)


_FLAT_W_TOK_U32: int = 39 * 64
_FLAT_W_TOK_TILE_U32: int = 384
_FLAT_W_TOK_META_U32: int = 320
_FLAT_W_EXT_U32: int = 39 * 8
_FLAT_W_CF_U32: int = 32 * 8
_FLAT_W_DB_U32: int = 32 * 4


def resolve_rollout_wave_cap(k_worlds: int, shortlist_m: int, *, is_cpu: bool) -> int:
    """Compute rollout wave capacity matching TPU (6144) vs CPU (256) floor."""
    min_w = int(k_worlds) * int(shortlist_m)
    return max(6144, min_w) if (not is_cpu) else max(256, min_w)


def _is_packed_pub_slices(sl: Mapping[str, Any]) -> bool:
    """Return True iff `sl` encodes non-empty bit-packed `(tok_tile_u32, tok_meta_u16)` tokens."""
    if "packed_tok_pub" in sl and not bool(sl["packed_tok_pub"]):
        return False
    start_len = _slices_use_start_len(sl)
    if ("tok_tile_u32" in sl) and ("tok_meta_u16" in sl):
        return (
            _slice_span_u32(sl, "tok_tile_u32", start_len=start_len) > 0
            and _slice_span_u32(sl, "tok_meta_u16", start_len=start_len) > 0
        )
    if ("maj_tok_tile_u32" in sl) and ("maj_tok_meta_u16" in sl):
        return (
            _slice_span_u32(sl, "maj_tok_tile_u32", start_len=start_len) > 0
            and _slice_span_u32(sl, "maj_tok_meta_u16", start_len=start_len) > 0
        )
    return False


def _slices_use_start_len(sl: Mapping[str, Any]) -> bool:
    """Return True when slice tuples use `(start_u32, count_u32)` rather than `(start, end)`."""
    for k, v in sl.items():
        if k == "total_words":
            continue
        if isinstance(v, (tuple, list)) and len(v) >= 2:
            a, b_val = int(v[0]), int(v[1])
            if a > 0 and 0 < b_val < a:
                return True
    return False


def _slice_start_u32(sl: Mapping[str, Any], key: str) -> int:
    v = sl[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _slice_span_u32(sl: Mapping[str, Any], key: str, *, start_len: bool) -> int:
    if key not in sl:
        return 0
    v = sl[key]
    if not isinstance(v, (tuple, list)) or len(v) < 2:
        return 0
    a, b_val = int(v[0]), int(v[1])
    if b_val <= 0:
        return 0
    if start_len:
        return b_val
    return max(0, b_val - a)


def _slice_total_words(sl: Mapping[str, Any]) -> int:
    tw = sl["total_words"]
    return int(tw[1]) if isinstance(tw, (tuple, list)) and len(tw) >= 2 else int(tw)


def _find_slice_key(
    sl: Mapping[str, Any],
    candidates: Sequence[str],
    *,
    min_span: int = 0,
    start_len: bool = False,
) -> str | None:
    for key in candidates:
        if key not in sl:
            continue
        if min_span <= 0 or _slice_span_u32(sl, key, start_len=start_len) >= min_span:
            return key
    return None


def _get_rollout_pub_slices(
    mext: Any,
    bucket: int,
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> Mapping[str, Any] | None:
    """Fetch SoA rollout slice metadata from `sp.flat_pub_slices` or `mext.flat_*_slices`."""
    b = int(bucket)
    wv = int(wire_v)
    if b <= 0:
        return None
    if sp is not None:
        sp_packed = getattr(sp, "packed_tok_pub", None)
        if isinstance(sp_packed, bool) and sp_packed != bool(packed_tok_pub):
            raise ValueError(
                f"SearchPool packed_tok_pub={sp_packed} disagrees with requested "
                f"packed_tok_pub={bool(packed_tok_pub)}"
            )
        sp_wv = getattr(sp, "wire_version", None)
        if isinstance(sp_wv, int) and (not isinstance(sp_wv, bool)) and int(sp_wv) != wv:
            raise ValueError(
                f"SearchPool wire_version={int(sp_wv)} disagrees with requested wire_version={wv}"
            )
    if not packed_tok_pub:
        fn = getattr(mext, "flat_part_slices", None)
        if fn is None:
            return None
        try:
            sl = fn(b, 0, wire_version=wv)
        except TypeError:
            if wv != 6:
                return None
            sl = fn(b, 0)
        return sl if isinstance(sl, Mapping) else None

    if wv not in (6, 8):
        raise ValueError(f"--packed-tok-pub requires --wire-version in (6, 8), got {wv}")

    sp_fn = getattr(sp, "flat_pub_slices", None) if sp is not None else None
    if callable(sp_fn):
        for args, kw in (((b,), {}), ((b,), {"wire_version": wv})):
            try:
                sl_sp = sp_fn(*args, **kw)
            except TypeError:
                continue
            if isinstance(sl_sp, Mapping):
                if not _is_packed_pub_slices(sl_sp):
                    raise ValueError(
                        f"sp.flat_pub_slices({b}) returned unpacked layout while "
                        "packed_tok_pub=True was requested"
                    )
                return sl_sp

    pub_fn = getattr(mext, "flat_pub_slices", None) if mext is not None else None
    if callable(pub_fn):
        pub_calls: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...] = (
            (
                ((b,), {"wire_version": wv, "packed_tok_pub": True}),
                ((b,), {"packed_tok_pub": True}),
                ((b,), {"wire_version": wv}),
                ((b,), {}),
            )
            if wv == 6
            else (
                ((b,), {"wire_version": wv, "packed_tok_pub": True}),
                ((b,), {"wire_version": wv}),
            )
        )
        for args, kw in pub_calls:
            try:
                sl_pub = pub_fn(*args, **kw)
            except TypeError:
                continue
            if isinstance(sl_pub, Mapping) and _is_packed_pub_slices(sl_pub):
                return sl_pub

    part_fn = getattr(mext, "flat_part_slices", None) if mext is not None else None
    if callable(part_fn):
        part_calls: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...] = (
            (
                ((b, 0), {"wire_version": wv, "packed_tok_pub": True}),
                ((b, 0), {"packed_tok_pub": True}),
            )
            if wv == 6
            else (((b, 0), {"wire_version": wv, "packed_tok_pub": True}),)
        )
        for args, kw in part_calls:
            try:
                sl_part = part_fn(*args, **kw)
            except TypeError:
                continue
            if isinstance(sl_part, Mapping) and _is_packed_pub_slices(sl_part):
                return sl_part
    return None


@dataclass(frozen=True)
class FlatPubLayout:
    """SoA `uint32` word offsets for a flat public rollout buffer (unpacked or packed)."""

    bucket: int
    s_tok: int
    s_ext: int
    s_cf: int
    s_ev: int
    s_db: int
    s_meta: int
    w_ev: int
    tot_w: int
    s_tok_tile: int = -1
    s_tok_meta: int = -1
    s_lc: int = -1

    @property
    def is_packed(self) -> bool:
        return self.s_tok_tile >= 0 and self.s_tok_meta >= 0

    @property
    def eff_s_lc(self) -> int:
        return self.s_lc if self.s_lc >= 0 else (self.s_meta + self.bucket)


def resolve_flat_pub_layout(
    mext: Any,
    bucket: int,
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> FlatPubLayout | None:
    """Resolve SoA `uint32` offsets for `flat_part_slices` or packed `flat_pub_slices`."""
    b = int(bucket)
    wv = int(wire_v)
    if b <= 0:
        return None
    if packed_tok_pub and wv not in (6, 8):
        return None
    sl = _get_rollout_pub_slices(mext, b, wv, packed_tok_pub=packed_tok_pub, sp=sp)
    if sl is None or "total_words" not in sl:
        return None

    start_len = _slices_use_start_len(sl)
    tot_w = _slice_total_words(sl)
    w_ev = 96 if wv == 7 else 72
    is_packed = _is_packed_pub_slices(sl)
    if packed_tok_pub and not is_packed:
        return None

    ev_key = _find_slice_key(sl, ("maj_ev_u32", "events_u32", "ev_u32"))
    db_key = _find_slice_key(sl, ("maj_desc_bk_i8", "desc_bk", "desc_bk_i8"))
    if ev_key is None or db_key is None:
        return None
    s_ev = _slice_start_u32(sl, ev_key)
    s_db = _slice_start_u32(sl, db_key)
    if "event_lens" in sl and "legal_counts" in sl:
        s_meta = _slice_start_u32(sl, "event_lens")
        s_lc = _slice_start_u32(sl, "legal_counts")
    elif "meta_i32" in sl:
        s_meta = _slice_start_u32(sl, "meta_i32")
        s_lc = s_meta + b
    else:
        return None

    if is_packed:
        tt_key = "tok_tile_u32" if "tok_tile_u32" in sl else "maj_tok_tile_u32"
        tm_key = "tok_meta_u16" if "tok_meta_u16" in sl else "maj_tok_meta_u16"
        s_tok = -1
        s_tok_tile = _slice_start_u32(sl, tt_key)
        s_tok_meta = _slice_start_u32(sl, tm_key)
    else:
        tok_key = _find_slice_key(sl, ("maj_tok_u16", "tok_pub"))
        if tok_key is None:
            return None
        s_tok = _slice_start_u32(sl, tok_key)
        s_tok_tile = -1
        s_tok_meta = -1

    ext_key = (
        _find_slice_key(
            sl,
            ("maj_tok_ext_u16", "tok_ext", "tok_ext_u16"),
            min_span=b * _FLAT_W_EXT_U32,
            start_len=start_len,
        )
        if wv in (7, 8)
        else None
    )
    cf_key = (
        _find_slice_key(
            sl,
            ("maj_cand_feat_u16", "cand_feat", "cand_feat_u16"),
            min_span=b * _FLAT_W_CF_U32,
            start_len=start_len,
        )
        if (wv == 7 and not is_packed)
        else None
    )
    s_ext = _slice_start_u32(sl, ext_key) if ext_key is not None else -1
    s_cf = _slice_start_u32(sl, cf_key) if cf_key is not None else -1
    if (wv in (7, 8) and s_ext < 0) or (wv == 7 and (not is_packed) and s_cf < 0):
        return None

    tok_ok = (
        (
            s_tok_tile >= 0
            and s_tok_meta >= 0
            and s_tok_tile + b * _FLAT_W_TOK_TILE_U32 <= tot_w
            and s_tok_meta + b * _FLAT_W_TOK_META_U32 <= tot_w
        )
        if is_packed
        else (s_tok >= 0 and s_tok + b * _FLAT_W_TOK_U32 <= tot_w)
    )
    if (
        (not tok_ok)
        or s_ev + b * w_ev > tot_w
        or s_db + b * _FLAT_W_DB_U32 > tot_w
        or s_meta + b > tot_w
        or s_lc + b > tot_w
        or (s_ext >= 0 and s_ext + b * _FLAT_W_EXT_U32 > tot_w)
        or (s_cf >= 0 and s_cf + b * _FLAT_W_CF_U32 > tot_w)
    ):
        return None
    return FlatPubLayout(
        bucket=b,
        s_tok=s_tok,
        s_ext=s_ext,
        s_cf=s_cf,
        s_ev=s_ev,
        s_db=s_db,
        s_meta=s_meta,
        w_ev=w_ev,
        tot_w=tot_w,
        s_tok_tile=s_tok_tile,
        s_tok_meta=s_tok_meta,
        s_lc=s_lc,
    )


def pack_coalesced_flat_pub_u32(
    items: Sequence[tuple[np.ndarray, FlatPubLayout, int]],
    dst: FlatPubLayout,
) -> np.ndarray:
    """Pack active rows from multiple SoA `flat_u32` slot buffers into one bucketed buffer."""
    out = np.zeros((dst.tot_w,), dtype=np.uint32)
    b_d = dst.bucket
    w_ev = dst.w_ev
    dst_s_lc = dst.eff_s_lc
    off = 0
    for flat_s, ls, n_r in items:
        if n_r <= 0:
            continue
        if n_r > ls.bucket:
            raise ValueError(f"Source rows ({n_r}) exceed source bucket ({ls.bucket})")
        if (
            ls.w_ev != w_ev
            or ls.is_packed != dst.is_packed
            or (ls.s_ext >= 0) != (dst.s_ext >= 0)
            or (ls.s_cf >= 0) != (dst.s_cf >= 0)
        ):
            raise ValueError(f"Incompatible FlatPubLayout between src={ls} and dst={dst}")
        if off + n_r > b_d:
            raise ValueError(f"Coalesced rows ({off + n_r}) exceed destination bucket ({b_d})")
        if dst.is_packed:
            out[
                dst.s_tok_tile + off * _FLAT_W_TOK_TILE_U32 : dst.s_tok_tile
                + (off + n_r) * _FLAT_W_TOK_TILE_U32
            ] = flat_s[ls.s_tok_tile : ls.s_tok_tile + n_r * _FLAT_W_TOK_TILE_U32]
            out[
                dst.s_tok_meta + off * _FLAT_W_TOK_META_U32 : dst.s_tok_meta
                + (off + n_r) * _FLAT_W_TOK_META_U32
            ] = flat_s[ls.s_tok_meta : ls.s_tok_meta + n_r * _FLAT_W_TOK_META_U32]
        else:
            out[dst.s_tok + off * _FLAT_W_TOK_U32 : dst.s_tok + (off + n_r) * _FLAT_W_TOK_U32] = (
                flat_s[ls.s_tok : ls.s_tok + n_r * _FLAT_W_TOK_U32]
            )
        if dst.s_ext >= 0 and ls.s_ext >= 0:
            out[dst.s_ext + off * _FLAT_W_EXT_U32 : dst.s_ext + (off + n_r) * _FLAT_W_EXT_U32] = (
                flat_s[ls.s_ext : ls.s_ext + n_r * _FLAT_W_EXT_U32]
            )
        if dst.s_cf >= 0 and ls.s_cf >= 0:
            out[dst.s_cf + off * _FLAT_W_CF_U32 : dst.s_cf + (off + n_r) * _FLAT_W_CF_U32] = flat_s[
                ls.s_cf : ls.s_cf + n_r * _FLAT_W_CF_U32
            ]
        out[dst.s_ev + off * w_ev : dst.s_ev + (off + n_r) * w_ev] = flat_s[
            ls.s_ev : ls.s_ev + n_r * w_ev
        ]
        out[dst.s_db + off * _FLAT_W_DB_U32 : dst.s_db + (off + n_r) * _FLAT_W_DB_U32] = flat_s[
            ls.s_db : ls.s_db + n_r * _FLAT_W_DB_U32
        ]
        ls_s_lc = ls.eff_s_lc
        out[dst.s_meta + off : dst.s_meta + off + n_r] = flat_s[ls.s_meta : ls.s_meta + n_r]
        out[dst_s_lc + off : dst_s_lc + off + n_r] = flat_s[ls_s_lc : ls_s_lc + n_r]
        off += n_r
    if off < b_d:
        out[dst_s_lc + off : dst_s_lc + b_d] = np.uint32(1)
    return out


def _resolve_rollout_bucket_specs(
    mext: Any,
    model_cfg: Any,
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> tuple[
    dict[int, tuple[int, ...]],
    dict[int, tuple[int, int]],
    bool,
    bool,
    int,
    int,
    int,
]:
    """Validate wire compatibility and resolve per-bucket SoA `uint32` slice offsets."""
    from hydra3_tpu import config as tpu_cfg

    tok_ext_cols = int(tpu_cfg.TOK_EXT_COLS_V73)
    cand_feat_cols = int(tpu_cfg.CAND_FEAT_COLS_V73)
    wv_i = int(wire_v)
    if packed_tok_pub and wv_i not in (6, 8):
        raise ValueError(
            f"--packed-tok-pub requires wire_version in (6, 8), got wire_version={wv_i}"
        )
    max_ev_fn = getattr(tpu_cfg, "default_max_events_for_wire", lambda w: 96 if int(w) == 7 else 72)
    has_ext_fn = getattr(tpu_cfg, "wire_has_tok_ext", lambda w: int(w) in (7, 8))
    has_cf_fn = getattr(tpu_cfg, "wire_has_cand_feat", lambda w: int(w) == 7)
    max_ev = int(max_ev_fn(wv_i))
    pool_has_ext = bool(has_ext_fn(wv_i))
    pool_has_cf = bool(has_cf_fn(wv_i))
    cfg_has_ext = bool(getattr(model_cfg, "has_tok_ext", False))
    cfg_has_cf = bool(getattr(model_cfg, "has_cand_feat", False))
    cfg_wv = int(getattr(model_cfg, "wire_version", wv_i))
    if cfg_has_ext and (not pool_has_ext or cfg_wv != wv_i):
        raise ValueError(
            f"Rollout model wire_version={cfg_wv} requires matching tok_ext encoding, "
            f"but search pool wire_version={wv_i} is incompatible; pass --wire-version {cfg_wv}."
        )
    if cfg_has_cf and not pool_has_cf:
        raise ValueError(
            f"Rollout model wire_version={cfg_wv} requires cand_feat, "
            f"but search pool wire_version={wv_i} lacks maj_cand_feat_u16."
        )
    offsets_by_b: dict[int, tuple[int, ...]] = {}
    splits: dict[int, tuple[int, int]] = {}
    for b in buckets:
        sl = _get_rollout_pub_slices(mext, b, wv_i, packed_tok_pub=packed_tok_pub, sp=sp)
        if sl is None:
            raise RuntimeError(
                f"Unable to resolve rollout flat pub slices (bucket={b}, wire_version={wv_i}, "
                f"packed_tok_pub={packed_tok_pub})"
            )
        is_packed = _is_packed_pub_slices(sl)
        if packed_tok_pub and not is_packed:
            raise RuntimeError(
                f"packed_tok_pub=True requested, but slice dict lacks 'tok_tile_u32'/'tok_meta_u16' "
                f"(bucket={b}, wire_version={wv_i})"
            )
        start_len = _slices_use_start_len(sl)
        tot_w = _slice_total_words(sl)
        n_ext = (b * 39 * tok_ext_cols) // 2
        n_cf = (b * 32 * cand_feat_cols) // 2
        if is_packed:
            tt_key = "tok_tile_u32" if "tok_tile_u32" in sl else "maj_tok_tile_u32"
            tm_key = "tok_meta_u16" if "tok_meta_u16" in sl else "maj_tok_meta_u16"
            s_mt = -1
            s_tt = _slice_start_u32(sl, tt_key)
            s_tm = _slice_start_u32(sl, tm_key)
        else:
            tok_key = _find_slice_key(sl, ("maj_tok_u16", "tok_pub"))
            if tok_key is None:
                raise KeyError(f"Unpacked slice dict missing 'maj_tok_u16'/'tok_pub': {list(sl)}")
            s_mt = _slice_start_u32(sl, tok_key)
            s_tt = -1
            s_tm = -1
        ext_key = (
            _find_slice_key(
                sl,
                ("maj_tok_ext_u16", "tok_ext", "tok_ext_u16"),
                min_span=n_ext,
                start_len=start_len,
            )
            if pool_has_ext
            else None
        )
        cf_key = (
            _find_slice_key(
                sl,
                ("maj_cand_feat_u16", "cand_feat", "cand_feat_u16"),
                min_span=n_cf,
                start_len=start_len,
            )
            if (pool_has_cf and not is_packed)
            else None
        )
        s_ext = _slice_start_u32(sl, ext_key) if ext_key is not None else -1
        s_cf = _slice_start_u32(sl, cf_key) if cf_key is not None else -1
        if (cfg_has_ext or pool_has_ext) and s_ext < 0:
            raise ValueError(
                f"Rollout slice dict missing tok_ext for wire_version={wv_i} "
                f"(bucket={b}, packed_tok_pub={is_packed})"
            )
        if cfg_has_cf and s_cf < 0:
            raise ValueError(
                f"Rollout slice dict missing cand_feat for wire_version={wv_i} "
                f"(bucket={b}, packed_tok_pub={is_packed})"
            )
        ev_key = _find_slice_key(sl, ("maj_ev_u32", "events_u32", "ev_u32"))
        db_key = _find_slice_key(sl, ("maj_desc_bk_i8", "desc_bk", "desc_bk_i8"))
        if ev_key is None or db_key is None:
            raise KeyError(f"Rollout slice dict missing events/desc_bk keys: {list(sl)}")
        s_me = _slice_start_u32(sl, ev_key)
        s_md = _slice_start_u32(sl, db_key)
        if "event_lens" in sl and "legal_counts" in sl:
            s_el = _slice_start_u32(sl, "event_lens")
            s_lc = _slice_start_u32(sl, "legal_counts")
        elif "meta_i32" in sl:
            s_el = _slice_start_u32(sl, "meta_i32")
            s_lc = s_el + b
        else:
            raise KeyError(
                f"Rollout slice dict missing meta_i32 or event_lens/legal_counts: {list(sl)}"
            )
        if is_packed and (
            s_tt + b * _FLAT_W_TOK_TILE_U32 > tot_w or s_tm + b * _FLAT_W_TOK_META_U32 > tot_w
        ):
            raise ValueError(
                f"Packed slice out of bounds (b={b}, s_tt={s_tt}, s_tm={s_tm}, tot_w={tot_w})"
            )
        if (not is_packed) and (s_mt + b * _FLAT_W_TOK_U32 > tot_w):
            raise ValueError(
                f"Unpacked tok slice out of bounds (b={b}, s_mt={s_mt}, tot_w={tot_w})"
            )
        if (
            s_me + b * max_ev > tot_w
            or s_md + b * _FLAT_W_DB_U32 > tot_w
            or s_el + b > tot_w
            or s_lc + b > tot_w
            or (s_ext >= 0 and s_ext + n_ext > tot_w)
            or (s_cf >= 0 and s_cf + n_cf > tot_w)
        ):
            raise ValueError(
                f"Rollout tail slice out of bounds (b={b}, s_me={s_me}, s_md={s_md}, "
                f"s_el={s_el}, s_lc={s_lc}, tot_w={tot_w})"
            )
        s_tail = min(s_me, s_md, s_el, s_lc)
        splits[b] = (s_tail, tot_w)
        offsets_by_b[b] = (b, s_mt, s_tt, s_tm, s_ext, n_ext, s_cf, n_cf, s_me, s_md, s_el, s_lc)
    return offsets_by_b, splits, cfg_has_ext, cfg_has_cf, max_ev, tok_ext_cols, cand_feat_cols


def _rollout_flat_u32_forward_jax(
    inf_p: Any,
    model_cfg: Any,
    kernel_ops: dict[str, Any],
    flat_u32: Any,
    off: tuple[int, ...],
    *,
    cfg_has_ext: bool,
    cfg_has_cf: bool,
    max_ev: int,
    tok_ext_cols: int,
    cand_feat_cols: int,
) -> Any:
    """Unpack one SoA `flat_u32` buffer (unpacked or bit-packed) and return greedy `[b0]` actions."""
    import jax.numpy as jnp
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict
    from hydra3_tpu.model import forward_model
    from jax import lax

    b0, mt, s_tt, s_tm, ext, ne, cf, ncf, me, md, s_el, s_lc = off
    is_packed = (s_tt >= 0) and (s_tm >= 0)
    t_ext = (
        lax.bitcast_convert_type(
            flat_u32[ext : ext + ne].reshape(b0, 39, tok_ext_cols // 2),
            jnp.bfloat16,
        ).reshape(b0, 39, tok_ext_cols)
        if (ext >= 0 and cfg_has_ext)
        else None
    )
    c_f = (
        lax.bitcast_convert_type(
            flat_u32[cf : cf + ncf].reshape(b0, 32, cand_feat_cols // 2),
            jnp.bfloat16,
        ).reshape(b0, 32, cand_feat_cols)
        if (cf >= 0 and cfg_has_cf)
        else None
    )
    ev_u = flat_u32[me : me + b0 * max_ev].reshape(b0, max_ev)
    db_u = flat_u32[md : md + b0 * 128].reshape(b0, 32, 4)
    if s_lc == s_el + b0:
        meta_i = lax.bitcast_convert_type(flat_u32[s_el : s_el + 2 * b0], jnp.int32)
        el = meta_i[:b0]
        lc = jnp.maximum(meta_i[b0 : 2 * b0], jnp.int32(1))
    else:
        el = lax.bitcast_convert_type(flat_u32[s_el : s_el + b0], jnp.int32)
        lc = jnp.maximum(
            lax.bitcast_convert_type(flat_u32[s_lc : s_lc + b0], jnp.int32),
            jnp.int32(1),
        )
    if is_packed:
        tok_tile_u32 = flat_u32[s_tt : s_tt + _FLAT_W_TOK_TILE_U32 * b0].reshape(
            b0, _FLAT_W_TOK_TILE_U32
        )
        tok_meta_bf16 = lax.bitcast_convert_type(
            flat_u32[s_tm : s_tm + _FLAT_W_TOK_META_U32 * b0].reshape(b0, 5, 64),
            jnp.bfloat16,
        ).reshape(b0, 5, 128)
        out = forward_model(
            eval_infer_params_to_dict(inf_p),
            model_cfg,
            None,
            tokens_packed=(tok_tile_u32, tok_meta_bf16),
            tokens_ext_bf16=(t_ext if cfg_has_ext else None),
            events_u32=ev_u,
            event_lens=el,
            desc_bk=None,
            desc_u32=db_u,
            cand_feat_bf16=None,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=kernel_ops,
        )
    else:
        n_mt = (b0 * 39 * 128) // 2
        tok = lax.bitcast_convert_type(
            flat_u32[mt : mt + n_mt].reshape(b0, 39, 64), jnp.bfloat16
        ).reshape(b0, 39, 128)
        out = forward_model(
            eval_infer_params_to_dict(inf_p),
            model_cfg,
            tok,
            tokens_ext_bf16=(t_ext if cfg_has_ext else None),
            events_u32=ev_u,
            event_lens=el,
            desc_bk=None,
            desc_u32=db_u,
            cand_feat_bf16=(c_f if cfg_has_cf else None),
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=kernel_ops,
        )
    assert out.action_logits is not None
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc[:, None]
    lg = jnp.where(valid, out.action_logits.astype(jnp.float32), jnp.float32(-1e30))
    return jnp.argmax(lg, axis=-1).astype(jnp.int32)


def build_rollout_bucket_jits(
    mext: Any,
    model_cfg: Any,
    kernel_ops: dict[str, Any],
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> tuple[dict[int, Callable[..., Any]], dict[int, tuple[int, int]]]:
    """Build single-buffer contiguous `uint32` greedy rollout JITs and `(s_tail, total_words)`."""
    import jax

    offsets_by_b, splits, cfg_has_ext, cfg_has_cf, max_ev, tok_ext_cols, cand_feat_cols = (
        _resolve_rollout_bucket_specs(
            mext, model_cfg, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
    )
    jits: dict[int, Callable[..., Any]] = {}
    for b in buckets:
        offsets = offsets_by_b[b]

        def _make_step(off: tuple[int, ...] = offsets) -> Callable[..., Any]:
            @jax.jit
            def _step(inf_p: Any, flat_u32: jax.Array) -> jax.Array:
                return _rollout_flat_u32_forward_jax(
                    inf_p,
                    model_cfg,
                    kernel_ops,
                    flat_u32,
                    off,
                    cfg_has_ext=cfg_has_ext,
                    cfg_has_cf=cfg_has_cf,
                    max_ev=max_ev,
                    tok_ext_cols=tok_ext_cols,
                    cand_feat_cols=cand_feat_cols,
                )

            return _step

        jits[b] = _make_step()
    return jits, splits


def _simplified_const_hoisting_enabled() -> bool:
    """Return True iff JAX hoists closed-over device arrays into `const_args` (0 HLO bloat)."""
    import jax

    if not bool(getattr(jax.config, "jax_use_simplified_jaxpr_constants", False)):
        return False
    try:
        from jax._src.interpreters import mlir as _jax_mlir

        return bool(getattr(_jax_mlir.LoweringParameters(), "hoist_constants_as_args", False))
    except (ImportError, AttributeError, TypeError):
        return True


class _ExplicitFusedPortfolioStep:
    """Zero-HLO-bloat fused `P`-model wrapper passing `portfolio_infs` explicitly."""

    def __init__(self, jit_fn: Callable[..., Any], p_infs: tuple[Any, ...]) -> None:
        self._jit_fn = jit_fn
        self._p_infs = p_infs

    def __call__(self, *flat_u32s: Any) -> Any:
        return self._jit_fn(self._p_infs, *flat_u32s)

    def lower(self, *flat_u32s: Any) -> Any:
        return self._jit_fn.lower(self._p_infs, *flat_u32s)


def build_bound_rollout_bucket_jits(
    mext: Any,
    model_cfg: Any,
    kernel_ops: dict[str, Any],
    inf_p: Any,
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> tuple[dict[int, Callable[[Any], Any]], dict[int, tuple[int, int]]]:
    """Build closure-bound `const_args` rollout JITs taking only raw `flat_u32` (35 -> 1 leaves).

    Returns `({}, splits)` when JAX simplified-constants hoisting is disabled so closed-over
    device weights can never be serialized into StableHLO hex literals.
    """
    import jax

    offsets_by_b, splits, cfg_has_ext, cfg_has_cf, max_ev, tok_ext_cols, cand_feat_cols = (
        _resolve_rollout_bucket_specs(
            mext, model_cfg, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
    )
    if not _simplified_const_hoisting_enabled():
        return {}, splits
    jits: dict[int, Callable[[Any], Any]] = {}
    for b in buckets:
        offsets = offsets_by_b[b]

        def _make_bound(off: tuple[int, ...] = offsets) -> Callable[[Any], Any]:
            @jax.jit
            def _step_bound(flat_u32: jax.Array) -> jax.Array:
                return _rollout_flat_u32_forward_jax(
                    inf_p,
                    model_cfg,
                    kernel_ops,
                    flat_u32,
                    off,
                    cfg_has_ext=cfg_has_ext,
                    cfg_has_cf=cfg_has_cf,
                    max_ev=max_ev,
                    tok_ext_cols=tok_ext_cols,
                    cand_feat_cols=cand_feat_cols,
                )

            return _step_bound

        jits[b] = _make_bound()
    return jits, splits


def build_fused_portfolio_rollout_jits(
    mext: Any,
    portfolio_cfgs: Sequence[Any],
    portfolio_ops: Sequence[dict[str, Any]],
    portfolio_infs: Sequence[Any],
    buckets: tuple[int, ...],
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> dict[int, Callable[..., Any]]:
    """Build 100% bit-exact single-JIT `P`-model super-wave callables `(u0, ..., u_{P-1}) -> [P, B]`.

    When JAX simplified-constants hoisting is active, closes over all `P` device-resident
    `EvalInferParams` as `const_args` (`0` HLO literal bloat, `0` dynamic weight leaves). When
    hoisting is unavailable (e.g., `jax` imported prior to setting
    `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=1` or older JAX 0.5-0.8), passes `portfolio_infs` as an
    explicit runtime argument so `P=3` super-waves keep 3x fewer PJRT launches with 0 HLO bloat.
    """
    p_cnt = len(portfolio_cfgs)
    if p_cnt < 2:
        return {}
    if len(portfolio_ops) != p_cnt or len(portfolio_infs) != p_cnt:
        raise ValueError(
            f"Portfolio length mismatch: cfgs={p_cnt}, ops={len(portfolio_ops)}, "
            f"infs={len(portfolio_infs)}"
        )

    import jax
    import jax.numpy as jnp

    hoist_consts = _simplified_const_hoisting_enabled()
    p_infs_tuple = tuple(portfolio_infs)
    per_m_specs = [
        _resolve_rollout_bucket_specs(
            mext, pc, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
        for pc in portfolio_cfgs
    ]
    fused_jits: dict[int, Callable[..., Any]] = {}
    for b in buckets:
        slice_specs = tuple(
            (
                portfolio_infs[m],
                portfolio_cfgs[m],
                portfolio_ops[m],
                per_m_specs[m][0][b],
                per_m_specs[m][2],
                per_m_specs[m][3],
                per_m_specs[m][4],
                per_m_specs[m][5],
                per_m_specs[m][6],
            )
            for m in range(p_cnt)
        )

        if hoist_consts:

            def _make_fused_const(
                specs: tuple[tuple[Any, ...], ...] = slice_specs,
            ) -> Callable[..., Any]:
                @jax.jit
                def _step_fused(*flat_u32s: jax.Array) -> jax.Array:
                    acts = [
                        _rollout_flat_u32_forward_jax(
                            inf_m,
                            cfg_m,
                            ops_m,
                            flat_u32s[m_i],
                            off_m,
                            cfg_has_ext=has_ext_m,
                            cfg_has_cf=has_cf_m,
                            max_ev=max_ev_m,
                            tok_ext_cols=te_cols_m,
                            cand_feat_cols=cf_cols_m,
                        )
                        for m_i, (
                            inf_m,
                            cfg_m,
                            ops_m,
                            off_m,
                            has_ext_m,
                            has_cf_m,
                            max_ev_m,
                            te_cols_m,
                            cf_cols_m,
                        ) in enumerate(specs)
                    ]
                    return jnp.stack(acts, axis=0)

                return _step_fused

            fused_jits[b] = _make_fused_const()
        else:

            def _make_fused_explicit(
                specs: tuple[tuple[Any, ...], ...] = slice_specs,
            ) -> Callable[..., Any]:
                @jax.jit
                def _step_fused_explicit(
                    infs_arg: tuple[Any, ...], *flat_u32s: jax.Array
                ) -> jax.Array:
                    acts = [
                        _rollout_flat_u32_forward_jax(
                            infs_arg[m_i],
                            cfg_m,
                            ops_m,
                            flat_u32s[m_i],
                            off_m,
                            cfg_has_ext=has_ext_m,
                            cfg_has_cf=has_cf_m,
                            max_ev=max_ev_m,
                            tok_ext_cols=te_cols_m,
                            cand_feat_cols=cf_cols_m,
                        )
                        for m_i, (
                            _inf_m,
                            cfg_m,
                            ops_m,
                            off_m,
                            has_ext_m,
                            has_cf_m,
                            max_ev_m,
                            te_cols_m,
                            cf_cols_m,
                        ) in enumerate(specs)
                    ]
                    return jnp.stack(acts, axis=0)

                return _ExplicitFusedPortfolioStep(_step_fused_explicit, p_infs_tuple)

            fused_jits[b] = _make_fused_explicit()
    return fused_jits


def build_root_actor_jit(
    hero_cfg: Any,
    hero_ops: dict[str, Any],
    *,
    oracle_belief: bool,
    want_encoded: bool,
    is_nwm: bool = False,
    b2_danger_bias: float = 0.0,
) -> Callable[..., Any]:
    """Compile root Actor forward JIT returning action logits plus optional belief/encoding."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    @jax.jit
    def _root_jit(
        hp: Any,
        tok: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        tok_ext: jax.Array | None = None,
        cf: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        tok_bf16 = lax.bitcast_convert_type(tok, jnp.bfloat16)
        te_bf = lax.bitcast_convert_type(tok_ext, jnp.bfloat16) if tok_ext is not None else None
        cf_bf = lax.bitcast_convert_type(cf, jnp.bfloat16) if cf is not None else None
        out = forward_model(
            hp,
            hero_cfg,
            tok_bf16,
            tokens_ext_bf16=te_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=bool(oracle_belief),
            kernel_ops=hero_ops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if not oracle_belief:
            if out.b1_logits is not None:
                res["b1_probs"] = b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf16)
            if out.b2_wait_logits is not None:
                res["b2_wait_probs"] = decode_b2_wait_probs_jax(out.b2_wait_logits, is_nwm=is_nwm)
            if out.b2_danger_logits is not None:
                b2_d_lg = out.b2_danger_logits.astype(jnp.float32)
                res["b2_danger_logits"] = b2_d_lg
                res["b2_danger_probs"] = jax.nn.sigmoid(b2_d_lg + jnp.float32(b2_danger_bias))
            if want_encoded:
                res["encoded"] = unpack_encoded_b39(out.encoded, int(tok.shape[0]))
        return res

    return _root_jit


def _same_infer_pytree_sig(a: Any, b: Any) -> bool:
    """Return True iff two infer-param pytrees share identical treedef, leaf shapes, and dtypes."""
    import jax

    la, ta = jax.tree_util.tree_flatten(a)
    lb, tb = jax.tree_util.tree_flatten(b)
    if ta != tb or len(la) != len(lb):
        return False
    return all(
        getattr(x, "shape", None) == getattr(y, "shape", None)
        and getattr(x, "dtype", None) == getattr(y, "dtype", None)
        for x, y in zip(la, lb)
    )


def resolve_sb_buckets(hero_buckets: Sequence[int]) -> tuple[int, ...]:
    """Resolve static SafeBayes actor buckets, adding 1024/2048 when `max >= 512`."""
    base = sorted({int(b) for b in hero_buckets if int(b) > 0})
    if not base:
        return ()
    if base[-1] >= 512:
        for extra in (1024, 2048):
            if extra not in base:
                base.append(extra)
        base.sort()
    return tuple(base)


@dataclass(frozen=True)
class _DecoupledInfoNCEIndexedFn:
    """Two-stage TPU InfoNCE wrapper: tiny 1-op gather JIT + 6-bucket Transformer JIT."""

    gather_jit: Callable[[Any, Any], Any]
    score_jit: Callable[..., Any]
    use_physics: bool

    def __call__(self, p: Any, e_full: Any, h_idx: Any, w: Any, ph: Any | None = None) -> Any:
        e_sub = self.gather_jit(e_full, h_idx)
        if self.use_physics:
            return self.score_jit(p, e_sub, w, ph)
        return self.score_jit(p, e_sub, w)


_GATHER_ENC_JIT_CACHE: dict[int, Callable[[Any, Any], Any]] = {}


def _get_gather_enc_jit() -> Callable[[Any, Any], Any]:
    """Return cached tiny 1-op static-shape TPU gather JIT `e_full[h_idx]`."""
    import jax

    jit_fn = getattr(jax, "jit", None)
    if jit_fn is None:
        return lambda enc, idx: enc[idx]
    key = id(jit_fn)
    fn = _GATHER_ENC_JIT_CACHE.get(key)
    if fn is None:
        fn = jit_fn(lambda enc, idx: enc[idx])
        _GATHER_ENC_JIT_CACHE[key] = fn
    return fn


def make_infonce_score_jit(ic_cfg: Any, *, use_physics: bool) -> Callable[..., Any]:
    """Compile static-bucket InfoNCE rescorer JIT over pre-gathered `[b_ic, 39, W]` encodings."""
    import jax
    from hydra3_tpu.infonce_rescorer import score_worlds

    if use_physics:
        return jax.jit(lambda p, e, w, ph: score_worlds(p, ic_cfg, e, w, ph, dropout_rate=0.0))
    return jax.jit(lambda p, e, w: score_worlds(p, ic_cfg, e, w, dropout_rate=0.0))


def make_infonce_score_indexed_jit(
    ic_cfg: Any,
    *,
    use_physics: bool,
    score_jit: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Compose tiny 1-op `_gather_enc_jit(e_full, h_idx)` + 6-bucket `score_jit`.

    Decoupling the gather from the full InfoNCE Transformer cuts heavy XLA compilations from
    the `(hero_buckets x INFONCE_G_BUCKETS)` Cartesian product (38 compiles) down to
    `len(INFONCE_G_BUCKETS)` (6 compiles) with 100% bit-identical outputs.
    """
    s_jit = (
        make_infonce_score_jit(ic_cfg, use_physics=use_physics) if score_jit is None else score_jit
    )
    return _DecoupledInfoNCEIndexedFn(
        gather_jit=_get_gather_enc_jit(),
        score_jit=s_jit,
        use_physics=bool(use_physics),
    )


def _gather_encoded_static(enc_dev: Any, h_idx_d: Any) -> Any:
    """Gather `[b_ic, 39, W]` rows from TPU `enc_dev` via a cached static-shape JIT."""
    return _get_gather_enc_jit()(enc_dev, h_idx_d)


def warmup_v8_tpu_buckets(
    *,
    root_jit: Callable[..., Any],
    hero_fwd_p: Any,
    hero_buckets: Sequence[int],
    wire_v: int,
    jits_by_cfg: Mapping[Any, dict[int, Callable[..., Any]]],
    portfolio_cfgs: Sequence[Any],
    portfolio_infs: Sequence[Any],
    rollout_buckets: tuple[int, ...],
    pub_splits: Mapping[int, tuple[int, int]],
    infonce_jit: Callable[..., Any] | None,
    infonce_params: Any,
    infonce_use_physics: bool,
    hero_width: int,
    k_prop: int,
    sh: Any,
    sb_actor_jit: Callable[..., Any] | None = None,
    infonce_indexed_jit: Callable[..., Any] | None = None,
    sb_buckets: Sequence[int] | None = None,
    portfolio_bound_jits: Sequence[Mapping[int, Callable[[Any], Any]]] | None = None,
    fused_portfolio_jits: Mapping[int, Callable[..., Any]] | None = None,
    packed_tok_pub: bool = False,
) -> None:
    """Pre-compile every static root, rollout, SafeBayes, and InfoNCE bucket before tick 1."""
    import jax
    import jax.numpy as jnp

    from hydra3_tpu import config as tpu_cfg

    bf16_dt = np.dtype(jnp.bfloat16)
    wv_i = int(wire_v)
    if packed_tok_pub and wv_i not in (6, 8):
        raise ValueError(
            f"warmup_v8_tpu_buckets: packed_tok_pub requires wire_v in (6, 8), got {wv_i}"
        )
    max_ev_fn = getattr(tpu_cfg, "default_max_events_for_wire", lambda w: 96 if int(w) == 7 else 72)
    has_ext_fn = getattr(tpu_cfg, "wire_has_tok_ext", lambda w: int(w) in (7, 8))
    has_cf_fn = getattr(tpu_cfg, "wire_has_cand_feat", lambda w: int(w) == 7)
    max_ev = int(max_ev_fn(wv_i))
    has_ext = bool(has_ext_fn(wv_i))
    has_cf = bool(has_cf_fn(wv_i))
    tok_ext_cols = int(tpu_cfg.TOK_EXT_COLS_V73)
    cand_feat_cols = int(tpu_cfg.CAND_FEAT_COLS_V73)

    def _make_root_dummy(bi: int) -> tuple[Any, ...]:
        raw: tuple[np.ndarray, ...] = (
            np.zeros((bi, 39, 128), dtype=np.uint16),
            np.zeros((bi, max_ev), dtype=np.uint32),
            np.zeros((bi,), dtype=np.int32),
            np.full((bi, 32, 16), -1, dtype=np.int8),
            np.ones((bi,), dtype=np.int32),
        )
        if has_ext:
            raw = (*raw, np.zeros((bi, 39, tok_ext_cols), dtype=np.uint16))
        if has_cf:
            raw = (*raw, np.zeros((bi, 32, cand_feat_cols), dtype=np.uint16))
        return jax.device_put(raw, sh)

    hero_b_set = {int(bi) for bi in hero_buckets}
    for bi in hero_buckets:
        d_raw = _make_root_dummy(int(bi))
        jax.block_until_ready(root_jit(hero_fwd_p, *d_raw))
        if sb_actor_jit is not None and sb_actor_jit is not root_jit:
            jax.block_until_ready(sb_actor_jit(hero_fwd_p, *d_raw))
    if sb_actor_jit is not None:
        sb_b_all = (
            resolve_sb_buckets(hero_buckets)
            if sb_buckets is None
            else tuple(sorted({int(b) for b in sb_buckets if int(b) > 0}))
        )
        for bi in sb_b_all:
            if bi in hero_b_set:
                continue
            d_raw = _make_root_dummy(int(bi))
            jax.block_until_ready(sb_actor_jit(hero_fwd_p, *d_raw))
    dev_set = getattr(sh, "device_set", None)
    single_dev = (sh is None) or (dev_set is None) or (len(dev_set) <= 1)
    if portfolio_bound_jits:
        # Warm closure-bound `const_args` JITs with raw C-contiguous `np.ndarray` on single-device
        # TPU/CPU so JAX caches the NumPy `CallSignature` for zero-wrapper C++ `DevicePutWithDevice`.
        for b_sz in rollout_buckets:
            _, tot_w = pub_splits[b_sz]
            zf = np.zeros((tot_w,), dtype=np.uint32)
            arg_b = zf if single_dev else jax.device_put(zf, sh)
            for bound_map in portfolio_bound_jits:
                bfn = bound_map.get(b_sz)
                if bfn is not None:
                    jax.block_until_ready(bfn(arg_b))
    else:
        for pc, j_map in jits_by_cfg.items():
            infs_pc = [inf for c_i, inf in zip(portfolio_cfgs, portfolio_infs) if c_i == pc]
            ref_inf = infs_pc[0]
            can_precompile = all(_same_infer_pytree_sig(ref_inf, inf) for inf in infs_pc[1:])
            for b_sz in rollout_buckets:
                _, tot_w = pub_splits[b_sz]
                zf = np.zeros((tot_w,), dtype=np.uint32)
                d_flat = jax.device_put(zf, sh)
                fn = j_map[b_sz]
                lower_fn = getattr(fn, "lower", None)
                if can_precompile and lower_fn is not None:
                    compiled_fn = lower_fn(ref_inf, d_flat).compile()
                    jax.block_until_ready(compiled_fn(ref_inf, d_flat))
                    j_map[b_sz] = compiled_fn
                else:
                    jax.block_until_ready(fn(ref_inf, d_flat))
    if fused_portfolio_jits and len(portfolio_cfgs) >= 2:
        p_cnt = len(portfolio_cfgs)
        for b_sz in rollout_buckets:
            ffn = fused_portfolio_jits.get(b_sz)
            if ffn is None:
                continue
            _, tot_w = pub_splits[b_sz]
            zf = np.zeros((tot_w,), dtype=np.uint32)
            args_f = (zf,) * p_cnt if single_dev else jax.device_put((zf,) * p_cnt, sh)
            jax.block_until_ready(ffn(*args_f))
    if infonce_indexed_jit is not None and infonce_params is not None and hero_buckets:
        ed_by_b = {
            int(bi): jax.device_put(np.zeros((int(bi), 39, hero_width), dtype=bf16_dt), sh)
            for bi in hero_buckets
        }
        is_decoupled = isinstance(infonce_indexed_jit, _DecoupledInfoNCEIndexedFn)
        for g_b in INFONCE_G_BUCKETS:
            feas_bi = [
                int(bi) for bi in hero_buckets if g_b <= pick_bucket(int(bi), INFONCE_G_BUCKETS)
            ]
            if not feas_bi:
                continue
            idx_d = jax.device_put(np.zeros((g_b,), dtype=np.int32), sh)
            wd = jax.device_put(np.zeros((g_b, k_prop, 4, 37), dtype=np.uint8), sh)
            pd = (
                jax.device_put(np.zeros((g_b, k_prop, 3, 4), dtype=np.uint32), sh)
                if infonce_use_physics
                else None
            )
            if is_decoupled:
                assert isinstance(infonce_indexed_jit, _DecoupledInfoNCEIndexedFn)
                e_sub0 = infonce_indexed_jit.gather_jit(ed_by_b[feas_bi[0]], idx_d)
                if infonce_use_physics:
                    jax.block_until_ready(
                        infonce_indexed_jit.score_jit(infonce_params, e_sub0, wd, pd)
                    )
                else:
                    jax.block_until_ready(infonce_indexed_jit.score_jit(infonce_params, e_sub0, wd))
                for bi in feas_bi[1:]:
                    jax.block_until_ready(infonce_indexed_jit.gather_jit(ed_by_b[bi], idx_d))
            else:
                for bi in feas_bi:
                    ed = ed_by_b[bi]
                    if infonce_use_physics:
                        jax.block_until_ready(
                            infonce_indexed_jit(infonce_params, ed, idx_d, wd, pd)
                        )
                    else:
                        jax.block_until_ready(infonce_indexed_jit(infonce_params, ed, idx_d, wd))
    elif infonce_jit is not None and infonce_params is not None:
        for g_b in INFONCE_G_BUCKETS:
            ed = jax.device_put(np.zeros((g_b, 39, hero_width), dtype=bf16_dt), sh)
            wd = jax.device_put(np.zeros((g_b, k_prop, 4, 37), dtype=np.uint8), sh)
            if infonce_use_physics:
                pd = jax.device_put(np.zeros((g_b, k_prop, 3, 4), dtype=np.uint32), sh)
                jax.block_until_ready(infonce_jit(infonce_params, ed, wd, pd))
            else:
                jax.block_until_ready(infonce_jit(infonce_params, ed, wd))


@dataclass(frozen=True)
class LoadedTpuSearchModels:
    """Loaded TPU Hero, 1-to-3 checkpoint rollout portfolio, and optional InfoNCE bundle."""

    dev: Any
    sharding: Any
    is_cpu: bool
    hero_cfg: Any
    hero_meta: dict[str, str]
    hero_raw: Any
    hero_fwd_p: Any
    hero_ops: dict[str, Any]
    portfolio_cfgs: tuple[Any, ...]
    portfolio_infs: tuple[Any, ...]
    jits_by_cfg: dict[Any, dict[int, Callable[..., Any]]]
    pub_splits: dict[int, tuple[int, int]]
    rollout_buckets: tuple[int, ...]
    wave_cap: int
    root_jit: Callable[..., Any]
    infonce_jit: Callable[..., Any] | None
    infonce_params: Any
    infonce_use_physics: bool
    infonce_meta: dict[str, str] | None
    b2_is_nwm: bool = False
    sb_actor_jit: Callable[..., Any] | None = None
    infonce_indexed_jit: Callable[..., Any] | None = None
    portfolio_bound_jits: tuple[dict[int, Callable[[Any], Any]], ...] = ()
    fused_portfolio_jits: Mapping[int, Callable[..., Any]] = field(default_factory=dict)
    packed_tok_pub: bool = False


def load_tpu_search_models(
    *,
    mext: Any,
    cand_ckpt: str,
    portfolio_paths: tuple[str, ...],
    wire_v: int,
    k_worlds: int,
    shortlist_m: int,
    oracle_belief: bool,
    infonce_ckpt: str,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> LoadedTpuSearchModels:
    """Load deduplicated Hero + portfolio params, optional InfoNCE, and bucket rollout JITs."""
    import jax
    from hydra3_tpu.config import detect_tpu_kernel_config
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.safetensors_io import load_safetensors_metadata, load_safetensors_params

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    eff_backend = "xla" if is_cpu else detect_tpu_kernel_config("tier2").backend
    rkops_cache: dict[bool, dict[str, Any]] = {}

    def _get_ops(directed: bool) -> dict[str, Any]:
        flag = bool(directed)
        if flag not in rkops_cache:
            rkops_cache[flag] = make_kernel_ops(eff_backend, directed_graph_bias=flag)[1]
        return rkops_cache[flag]

    hero_meta = dict(load_safetensors_metadata(cand_ckpt))
    hero_cfg = load_ckpt_cfg(cand_ckpt, wire_v)
    hero_ops = _get_ops(hero_cfg.directed_graph_bias)
    hero_raw = jax.device_put(load_safetensors_params(cand_ckpt, hero_cfg, strict=True), sh)
    hero_sw = pack_rollout_weights(hero_raw, hero_cfg, hero_ops, sh)
    keep_p = ("stem.", "event_gru.", "scorer.", "readout.", "belief.")
    hero_fwd_p = (
        {
            **{k: v for k, v in hero_raw.items() if k.startswith(keep_p)},
            "_stacked_rollout_w": hero_sw,
        }
        if hero_sw is not None
        else hero_raw
    )
    hero_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(hero_raw, hero_sw)

    uniq: dict[str, tuple[Any, Any]] = {str(Path(cand_ckpt).resolve()): (hero_cfg, hero_inf)}
    p_cfgs: list[Any] = []
    p_infs: list[Any] = []
    for ps in portfolio_paths:
        key = str(Path(ps).resolve())
        if key not in uniq:
            pc = load_ckpt_cfg(ps, None)
            pr = jax.device_put(load_safetensors_params(ps, pc, strict=True), sh)
            psw = pack_rollout_weights(pr, pc, _get_ops(pc.directed_graph_bias), sh)
            pinf = jax.jit(lambda p, sw, _c=pc: pack_eval_infer_params(p, _c, sw))(pr, psw)
            uniq[key] = (pc, pinf)
        p_cfgs.append(uniq[key][0])
        p_infs.append(uniq[key][1])

    ic_ckpt = infonce_ckpt.strip()
    use_ic = bool(ic_ckpt) and (not oracle_belief)
    ic_params: Any = None
    ic_jit: Any = None
    ic_idx_jit: Any = None
    ic_phys = False
    ic_meta: dict[str, str] | None = None
    if use_ic:
        from hydra3_tpu.infonce_rescorer import load_infonce_rescorer

        ic_raw, ic_cfg, ic_meta = load_infonce_rescorer(ic_ckpt)
        if int(ic_cfg.actor_width) != int(hero_cfg.width):
            raise ValueError(
                f"InfoNCE actor_width ({ic_cfg.actor_width}) != Hero ({hero_cfg.width})"
            )
        ic_phys = bool(ic_cfg.use_physics_feats)
        ic_params = jax.device_put(ic_raw, sh)
        ic_jit = make_infonce_score_jit(ic_cfg, use_physics=ic_phys)
        ic_idx_jit = make_infonce_score_indexed_jit(ic_cfg, use_physics=ic_phys, score_jit=ic_jit)

    wave_cap = resolve_rollout_wave_cap(k_worlds, shortlist_m, is_cpu=is_cpu)
    buckets = tuple(sorted({b for b in ROLLOUT_BUCKETS if b <= wave_cap} | {wave_cap}))
    jits_by_cfg: dict[Any, dict[int, Callable[..., Any]]] = {}
    pub_splits: dict[int, tuple[int, int]] = {}
    for pc in p_cfgs:
        if pc not in jits_by_cfg:
            ops_p = _get_ops(pc.directed_graph_bias)
            jits_by_cfg[pc], pub_splits = build_rollout_bucket_jits(
                mext, pc, ops_p, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
            )
    p_ops = tuple(_get_ops(pc.directed_graph_bias) for pc in p_cfgs)
    if _simplified_const_hoisting_enabled():
        portfolio_bound_jits: tuple[dict[int, Callable[[Any], Any]], ...] = tuple(
            build_bound_rollout_bucket_jits(
                mext, pc, ops_m, pinf, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
            )[0]
            for pc, ops_m, pinf in zip(p_cfgs, p_ops, p_infs)
        )
    else:
        print(
            "[search-v8] NOTE: JAX simplified const hoisting is off; using explicit-param "
            "rollout JITs (0 HLO literal bloat). Set JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=1 "
            "before `import jax` to unlock closure-bound const_args dispatch.",
            flush=True,
        )
        portfolio_bound_jits = ()
    fused_portfolio_jits = (
        build_fused_portfolio_rollout_jits(
            mext, p_cfgs, p_ops, p_infs, buckets, wire_v, packed_tok_pub=packed_tok_pub, sp=sp
        )
        if len(p_cfgs) >= 2
        else {}
    )

    b2_is_nwm = is_nwm_b2_meta(hero_meta)
    b2_danger_bias = resolve_b2_danger_logit_bias(hero_meta=hero_meta, infonce_meta=ic_meta)
    root_jit = build_root_actor_jit(
        hero_cfg,
        hero_ops,
        oracle_belief=bool(oracle_belief),
        want_encoded=use_ic,
        is_nwm=b2_is_nwm,
        b2_danger_bias=b2_danger_bias,
    )
    sb_actor_jit = (
        root_jit
        if bool(oracle_belief)
        else build_root_actor_jit(
            hero_cfg,
            hero_ops,
            oracle_belief=True,
            want_encoded=False,
        )
    )
    return LoadedTpuSearchModels(
        dev=dev,
        sharding=sh,
        is_cpu=is_cpu,
        hero_cfg=hero_cfg,
        hero_meta=hero_meta,
        hero_raw=hero_raw,
        hero_fwd_p=hero_fwd_p,
        hero_ops=hero_ops,
        portfolio_cfgs=tuple(p_cfgs),
        portfolio_infs=tuple(p_infs),
        jits_by_cfg=jits_by_cfg,
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=wave_cap,
        root_jit=root_jit,
        infonce_jit=ic_jit,
        infonce_params=ic_params,
        infonce_use_physics=ic_phys,
        infonce_meta=ic_meta,
        b2_is_nwm=b2_is_nwm,
        sb_actor_jit=sb_actor_jit,
        infonce_indexed_jit=ic_idx_jit,
        portfolio_bound_jits=portfolio_bound_jits,
        fused_portfolio_jits=fused_portfolio_jits,
        packed_tok_pub=bool(packed_tok_pub),
    )


def score_worlds_infonce_batched(
    infonce_score_fn: Callable[..., Any] | None,
    infonce_params: Any,
    enc_dev: Any,
    worlds_prop: np.ndarray,
    phys: np.ndarray | None,
    *,
    use_physics: bool,
    sharding: Any,
    enc_indices: np.ndarray | None = None,
    infonce_indexed_fn: Callable[..., Any] | None = None,
) -> np.ndarray:
    """Score `[G, K_prop, 4, 37]` proposal worlds via fixed static G-buckets on TPU.

    Eliminates all dynamic-shape eager TPU ops (`slice`/`gather`/`repeat`/`concatenate`):
    - When `infonce_indexed_fn` is provided, keeps `enc_dev [B_enc, 39, W]` untouched on TPU and
      gathers `enc_dev[h_idx_pad]` inside ONE static-bucket XLA JIT.
    - When `infonce_indexed_fn` is None and `enc_dev` is a CPU `np.ndarray`, gathers/pads to
      static `(b_ic, 39, W)` on CPU before one `device_put`.
    - When `infonce_indexed_fn` is None and `enc_dev` is already on device, uses exact match or
      a cached static-shape gather JIT (never calling `jnp.repeat` or `jnp.concatenate`).
    """
    import jax

    g_tot, k_p = int(worlds_prop.shape[0]), int(worlds_prop.shape[1])
    scores = np.zeros((g_tot, k_p), dtype=np.float32)
    if g_tot == 0:
        return scores
    idx_arr: np.ndarray | None = None
    if enc_indices is not None:
        idx_arr = np.asarray(enc_indices, dtype=np.int32).reshape(-1)
        if int(idx_arr.shape[0]) != g_tot:
            raise ValueError(f"enc_indices length {int(idx_arr.shape[0])} != G={g_tot}")
    if infonce_indexed_fn is None and infonce_score_fn is None:
        raise ValueError("Either infonce_score_fn or infonce_indexed_fn must be provided")

    enc_is_np = isinstance(enc_dev, np.ndarray)
    enc_in = (
        jax.device_put(enc_dev, sharding)
        if (infonce_indexed_fn is not None and enc_is_np and sharding is not None)
        else enc_dev
    )

    for off in range(0, g_tot, INFONCE_G_BUCKETS[-1]):
        end = min(g_tot, off + INFONCE_G_BUCKETS[-1])
        m_n, b_ic = end - off, pick_bucket(end - off, INFONCE_G_BUCKETS)
        if m_n == b_ic:
            w_pad = np.ascontiguousarray(worlds_prop[off:end], dtype=np.uint8)
        else:
            w_pad = np.empty((b_ic, *worlds_prop.shape[1:]), dtype=np.uint8)
            w_pad[:m_n] = worlds_prop[off:end]
            w_pad[m_n:] = worlds_prop[off : off + 1]
        p_pad: np.ndarray | None = None
        if use_physics:
            assert phys is not None
            p_pad = np.zeros((b_ic, k_p, 3, 4), dtype=np.uint32)
            p_pad[:m_n] = phys[off:end]

        if infonce_indexed_fn is not None:
            h_idx_pad = np.empty((b_ic,), dtype=np.int32)
            if idx_arr is not None:
                h_idx_pad[:m_n] = idx_arr[off:end]
                if m_n < b_ic:
                    h_idx_pad[m_n:] = idx_arr[off]
            else:
                h_idx_pad[:m_n] = np.arange(off, end, dtype=np.int32)
                if m_n < b_ic:
                    h_idx_pad[m_n:] = np.int32(off)
            if use_physics:
                assert p_pad is not None
                h_idx_d, w_d, p_d = jax.device_put((h_idx_pad, w_pad, p_pad), sharding)
                sc_d = infonce_indexed_fn(infonce_params, enc_in, h_idx_d, w_d, p_d)
            else:
                h_idx_d, w_d = jax.device_put((h_idx_pad, w_pad), sharding)
                sc_d = infonce_indexed_fn(infonce_params, enc_in, h_idx_d, w_d)
        else:
            assert infonce_score_fn is not None
            if enc_is_np:
                if idx_arr is not None:
                    h_idx_pad = np.empty((b_ic,), dtype=np.int32)
                    h_idx_pad[:m_n] = idx_arr[off:end]
                    if m_n < b_ic:
                        h_idx_pad[m_n:] = idx_arr[off]
                    e_cpu = np.ascontiguousarray(enc_dev[h_idx_pad])
                elif m_n == b_ic:
                    e_cpu = np.ascontiguousarray(enc_dev[off:end])
                else:
                    e_cpu = np.empty((b_ic, *enc_dev.shape[1:]), dtype=enc_dev.dtype)
                    e_cpu[:m_n] = enc_dev[off:end]
                    e_cpu[m_n:] = enc_dev[off : off + 1]
                if use_physics:
                    assert p_pad is not None
                    e_pad, w_d, p_d = jax.device_put((e_cpu, w_pad, p_pad), sharding)
                    sc_d = infonce_score_fn(infonce_params, e_pad, w_d, p_d)
                else:
                    e_pad, w_d = jax.device_put((e_cpu, w_pad), sharding)
                    sc_d = infonce_score_fn(infonce_params, e_pad, w_d)
            else:
                exact_match = (
                    idx_arr is None and off == 0 and m_n == b_ic and int(enc_dev.shape[0]) == b_ic
                )
                if exact_match:
                    e_pad = enc_dev
                    if use_physics:
                        assert p_pad is not None
                        w_d, p_d = jax.device_put((w_pad, p_pad), sharding)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d, p_d)
                    else:
                        w_d = jax.device_put(w_pad, sharding)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d)
                else:
                    h_idx_pad = np.empty((b_ic,), dtype=np.int32)
                    if idx_arr is not None:
                        h_idx_pad[:m_n] = idx_arr[off:end]
                        if m_n < b_ic:
                            h_idx_pad[m_n:] = idx_arr[off]
                    else:
                        h_idx_pad[:m_n] = np.arange(off, end, dtype=np.int32)
                        if m_n < b_ic:
                            h_idx_pad[m_n:] = np.int32(off)
                    if use_physics:
                        assert p_pad is not None
                        h_idx_d, w_d, p_d = jax.device_put((h_idx_pad, w_pad, p_pad), sharding)
                        e_pad = _gather_encoded_static(enc_dev, h_idx_d)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d, p_d)
                    else:
                        h_idx_d, w_d = jax.device_put((h_idx_pad, w_pad), sharding)
                        e_pad = _gather_encoded_static(enc_dev, h_idx_d)
                        sc_d = infonce_score_fn(infonce_params, e_pad, w_d)
        prefetch_d2h(sc_d)
        scores[off:end] = np.asarray(jax.device_get(sc_d), dtype=np.float32)[:m_n]
    return scores


def validate_v8_config(
    cfg: Any, valid_opp_types: tuple[str, ...], *, allow_zero_k: bool = False
) -> None:
    """Validate `V8SearchConfig` invariants and fail fast on invalid CLI values."""
    if not cfg.cand_ckpt.strip() or not cfg.opp_ckpt.strip():
        raise ValueError("--cand-ckpt and --opp-ckpt are required")
    if cfg.opp_type.strip().lower() not in valid_opp_types:
        raise ValueError(f"Unsupported --opp-type={cfg.opp_type!r}; valid={valid_opp_types}")
    if int(cfg.wire_version) not in (6, 7, 8):
        raise ValueError(f"--wire-version must be 6, 7, or 8, got {cfg.wire_version}")
    if bool(getattr(cfg, "packed_tok_pub", False)) and int(cfg.wire_version) not in (6, 8):
        raise ValueError(
            f"--packed-tok-pub requires --wire-version in (6, 8), got {cfg.wire_version}"
        )
    k_ok = cfg.k_worlds >= 0 if allow_zero_k else cfg.k_worlds > 0
    if (not k_ok) or min(cfg.games, cfg.cohort_batch, cfg.max_rollout_ply) <= 0:
        raise ValueError("--games, --cohort-batch, --k-worlds, --max-rollout-ply must be > 0")
    if not (2 <= int(cfg.shortlist_m) <= 32):
        raise ValueError(f"--shortlist-m must be in [2, 32], got {cfg.shortlist_m}")
    if (not math.isfinite(cfg.tau)) or cfg.tau < 0.0:
        raise ValueError(f"--tau must be finite and >= 0.0, got {cfg.tau}")
    if not (0.0 <= float(cfg.min_prior) < 1.0):
        raise ValueError(f"--min-prior must lie in [0.0, 1.0), got {cfg.min_prior}")
    if not math.isfinite(float(cfg.threat_margin_thr)):
        raise ValueError(f"--threat-margin-thr must be finite, got {cfg.threat_margin_thr}")
    hg_b2_thr = float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0))
    if (not math.isfinite(hg_b2_thr)) or hg_b2_thr < 0.0:
        raise ValueError(f"--hard-gate-b2-danger-thr must be finite and >= 0.0, got {hg_b2_thr}")
    if (not math.isfinite(float(cfg.prior_kl_floor))) or float(cfg.prior_kl_floor) > 0.0:
        raise ValueError(f"--prior-kl-floor must be finite and <= 0.0, got {cfg.prior_kl_floor}")
    if (not math.isfinite(cfg.infonce_temp)) or cfg.infonce_temp <= 0.0:
        raise ValueError(f"--infonce-temp must be finite and > 0.0, got {cfg.infonce_temp}")
    if (not math.isfinite(cfg.safebayes_eta)) or float(cfg.safebayes_eta) < 0.0:
        raise ValueError(f"--safebayes-eta must be finite and >= 0.0, got {cfg.safebayes_eta}")
    if (not math.isfinite(cfg.safebayes_eps)) or float(cfg.safebayes_eps) <= 0.0:
        raise ValueError(f"--safebayes-eps must be finite and > 0.0, got {cfg.safebayes_eps}")
    if (not math.isfinite(cfg.safebayes_ess_floor)) or not (
        0.0 < float(cfg.safebayes_ess_floor) <= 1.0
    ):
        raise ValueError(
            f"--safebayes-ess-floor must lie in (0.0, 1.0], got {cfg.safebayes_ess_floor}"
        )
    if cfg.adaptive_k and cfg.seq_halving:
        raise ValueError("--adaptive-k and --seq-halving are mutually exclusive")
    if (not math.isfinite(cfg.adaptive_alpha)) or not (0.0 < float(cfg.adaptive_alpha) < 1.0):
        raise ValueError(f"--adaptive-alpha must lie in (0.0, 1.0), got {cfg.adaptive_alpha}")
    if int(cfg.adaptive_k_min) < 2:
        raise ValueError(f"--adaptive-k-min must be >= 2, got {cfg.adaptive_k_min}")
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(
        getattr(cfg, "resampler", ""), bool(getattr(cfg, "cube_compress", False))
    )
    jdfa_mode = str(getattr(cfg, "joint_dfa_mode", "scarcity_imh")).strip().lower()
    if jdfa_mode not in VALID_JOINT_DFA_MODES:
        raise ValueError(
            f"Unsupported --joint-dfa-mode={getattr(cfg, 'joint_dfa_mode', '')!r}; "
            f"valid={VALID_JOINT_DFA_MODES}"
        )
    if prop_mode in ("joint_dfa_lpl", "defensive_mis") and float(cfg.safebayes_eta) > 0.0:
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    if resamp_mode in ("box_split_cube", "rank_cube") and int(cfg.k_worlds) > 0:
        if int(cfg.k_worlds) < 32 or (int(cfg.k_worlds) % 2) != 0:
            raise ValueError(
                f"--cube-compress / --resampler {resamp_mode} requires even --k-worlds >= 32, "
                f"got {cfg.k_worlds}"
            )
        if bool(cfg.seq_halving) and int(cfg.shortlist_m) >= 5:
            raise ValueError(
                f"--resampler {resamp_mode} packs 2 independent K//2 stages and requires "
                f"--shortlist-m <= 4 with --seq-halving (got {cfg.shortlist_m}; Thm #67)"
            )
        if bool(cfg.adaptive_k) and int(cfg.adaptive_k_min) < (int(cfg.k_worlds) // 2):
            raise ValueError(
                f"--resampler {resamp_mode} requires --adaptive-k-min >= k_worlds // 2 "
                f"(got adaptive_k_min={cfg.adaptive_k_min}, k_worlds={cfg.k_worlds}; Thm #67)"
            )
    if (
        int(cfg.k_worlds) > 0
        and (cfg.infonce_ckpt.strip() or cfg.sqmc_stage0)
        and (not cfg.oracle_belief)
        and cfg.k_prop <= cfg.k_worlds
    ):
        raise ValueError(
            f"--infonce-ckpt/--sqmc-stage0 requires --k-prop ({cfg.k_prop}) "
            f"> --k-worlds ({cfg.k_worlds})"
        )
    dep_g = parse_dep_phys_gamma(getattr(cfg, "dep_phys_gamma", ()))
    if len(dep_g) not in (0, 6) or any(not math.isfinite(x) for x in dep_g):
        raise ValueError(
            f"--dep-gamma must have 0 or 6 finite floats, got len={len(dep_g)} ({dep_g!r})"
        )
    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    if (not math.isfinite(bep_tau)) or bep_tau < 0.0:
        raise ValueError(f"--bernoulli-ep-tau must be finite and >= 0.0, got {bep_tau}")
    bep_eta = float(getattr(cfg, "bernoulli_ep_eta", 0.70))
    if math.isnan(bep_eta) or bep_eta < 0.0:
        raise ValueError(f"--bernoulli-ep-eta must be >= 0.0 or +inf, got {bep_eta}")
    if int(getattr(cfg, "hard_root_accum_min", 0)) < 0:
        raise ValueError(
            f"--hard-root-accum-min must be >= 0, got {getattr(cfg, 'hard_root_accum_min', 0)}"
        )
    if int(getattr(cfg, "hard_root_accum_max_ticks", 8)) < 1:
        raise ValueError(
            "--hard-root-accum-max-ticks must be >= 1, "
            f"got {getattr(cfg, 'hard_root_accum_max_ticks', 8)}"
        )
    cfg.portfolio_paths()


def fetch_hero_riichi_snaps(
    eval_pool: Any,
    cohort_idx: int,
    hero_slots: np.ndarray,
    cfg: Any,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fetch hero Riichi snapshots only when SafeBayes is active and non-oracle."""
    if float(getattr(cfg, "safebayes_eta", 0.0)) <= 0.0 or bool(
        getattr(cfg, "oracle_belief", False)
    ):
        return None, None
    get_snaps = getattr(eval_pool, "get_hero_riichi_snaps", None)
    if get_snaps is None:
        return None, None
    snap_d = get_snaps(cohort_idx, hero_slots)
    if not isinstance(snap_d, Mapping):
        return None, None
    return snap_d.get("snaps_bytes"), snap_d.get("snap_mask")


def _safebayes_softmax_ess(
    base_v: np.ndarray, log_l_v: np.ndarray, eta_val: float
) -> tuple[np.ndarray, float]:
    z = base_v + float(eta_val) * log_l_v
    z = z - float(np.max(z))
    ex = np.exp(np.maximum(z, -700.0))
    w = ex / float(np.sum(ex))
    ess_r = min(1.0, (1.0 / max(float(np.sum(w * w)), 1.0e-30)) / float(z.size))
    return w, ess_r


def safebayes_temper_weights_np(
    base_log_w: np.ndarray,
    log_l_sum: np.ndarray,
    world_valid: np.ndarray,
    has_riichi_mask: np.ndarray,
    eta: float,
    ess_floor: float,
    target_k_worlds: int = 0,
    pre_tR_pen: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """SafeBayes ESS-guarded power tempering over valid worlds via 14-iter bisection.

    When `pre_tR_pen` (`= ll_full - post_pen`) is provided, candidate power `e in [0, eta]`
    evaluates `base_log_w + max(0, 1 - e) * pre_tR_pen + e * log_l_sum`, preserving full
    pre-`t_R` furiten at `e=0`, avoiding double-counting at `e=1`, and interpolating cleanly
    for `0 < e < 1`.

    When `target_k_worlds > 0` (proposal pool `n_v` resampled down to `target_k_worlds`),
    the ESS floor scales against `min(n_v, target_k_worlds)` so upstream InfoNCE/SQMC
    concentration does not prematurely shut off SafeBayes while preserving `>= ess_floor * K`
    effective resampled worlds. If SafeBayes preserves or increases ESS (`ess_hi >= ess_lo`),
    full `eta` is always accepted; on already-sharp `target_k_worlds > 0` roots where
    `ess_lo < eff_floor`, a relative floor `max(2 / n_v, min(eff_floor, 0.5 * ess_lo))`
    prevents SafeBayes from being silently disabled.

    Returns `(log_w_out [G, K] f64, weights_out [G, K] f64, eta_eff [G] f64, ess_ratio [G] f64)`.
    """
    base = np.asarray(base_log_w, dtype=np.float64)
    lls = np.asarray(log_l_sum, dtype=np.float64)
    pre_arr = None if pre_tR_pen is None else np.asarray(pre_tR_pen, dtype=np.float64)
    wv = np.asarray(world_valid, dtype=np.uint8)
    hrm = np.asarray(has_riichi_mask, dtype=np.uint8)
    g_sz, k_sz = int(base.shape[0]), int(base.shape[1])
    log_w_out = base.copy()
    weights_out = np.zeros((g_sz, k_sz), dtype=np.float64)
    eta_eff = np.zeros((g_sz,), dtype=np.float64)
    ess_ratio = np.ones((g_sz,), dtype=np.float64)
    if g_sz == 0 or k_sz == 0:
        return log_w_out, weights_out, eta_eff, ess_ratio

    eta_f = max(0.0, float(eta))
    floor_f = float(ess_floor)
    tk_w = int(target_k_worlds)
    for g in range(g_sz):
        is_rii = int(hrm[g]) > 0
        valid_g = (wv[g] > 0) & np.isfinite(base[g])
        if is_rii:
            valid_g = valid_g & np.isfinite(lls[g])
            if pre_arr is not None:
                valid_g = valid_g & np.isfinite(pre_arr[g])
            log_w_out[g, ~valid_g] = -np.inf
        vi = np.flatnonzero(valid_g)
        n_v = int(vi.size)
        if n_v == 0:
            ess_ratio[g] = 0.0
            continue
        if n_v == 1:
            if is_rii and pre_arr is not None:
                log_w_out[g, vi[0]] = base[g, vi[0]] + pre_arr[g, vi[0]]
            weights_out[g, vi[0]] = 1.0
            ess_ratio[g] = 1.0
            continue
        b_v = base[g, vi]
        if not is_rii:
            w_0, ess_0 = _safebayes_softmax_ess(b_v, np.zeros_like(b_v), 0.0)
            weights_out[g, vi] = w_0
            ess_ratio[g] = ess_0
            continue

        l_v = lls[g, vi]
        p_v = None if pre_arr is None else pre_arr[g, vi]

        def _eval_e(e_val: float, _bv=b_v, _lv=l_v, _pv=p_v) -> tuple[np.ndarray, float]:
            if _pv is None:
                return _safebayes_softmax_ess(_bv, _lv, e_val)
            return _safebayes_softmax_ess(_bv + max(0.0, 1.0 - e_val) * _pv, _lv, e_val)

        eff_floor = min(floor_f, (floor_f * float(tk_w)) / float(n_v)) if tk_w > 0 else floor_f
        w_hi, ess_hi = _eval_e(eta_f)
        if ess_hi >= eff_floor or eta_f <= 0.0:
            e_star, w_star, ess_star = eta_f, w_hi, ess_hi
        else:
            w_lo, ess_lo = _eval_e(0.0)
            if ess_hi >= ess_lo - 1.0e-12:
                e_star, w_star, ess_star = eta_f, w_hi, ess_hi
            else:
                eff_floor_g = (
                    max(2.0 / float(max(n_v, 1)), min(eff_floor, 0.5 * ess_lo))
                    if (tk_w > 0 and ess_lo < eff_floor)
                    else eff_floor
                )
                if ess_hi >= eff_floor_g:
                    e_star, w_star, ess_star = eta_f, w_hi, ess_hi
                elif ess_lo <= eff_floor_g:
                    e_star, w_star, ess_star = 0.0, w_lo, ess_lo
                else:
                    lo, hi = 0.0, eta_f
                    w_star, ess_star = w_lo, ess_lo
                    for _ in range(14):
                        mid = 0.5 * (lo + hi)
                        w_m, ess_m = _eval_e(mid)
                        if ess_m >= eff_floor_g:
                            lo = mid
                            w_star, ess_star = w_m, ess_m
                        else:
                            hi = mid
                    e_star = lo
        if p_v is None:
            log_w_out[g, vi] = b_v + e_star * l_v
        else:
            log_w_out[g, vi] = b_v + max(0.0, 1.0 - e_star) * p_v + e_star * l_v
        weights_out[g, vi] = w_star
        eta_eff[g] = e_star
        ess_ratio[g] = ess_star
    return log_w_out, weights_out, eta_eff, ess_ratio


def score_safebayes_riichi_batched(
    *,
    mext: Any,
    sp: Any,
    sb_list: list[bytes],
    snaps_bytes: np.ndarray,
    worlds_4x37: np.ndarray,
    world_valid: np.ndarray,
    seed: int,
    root_actor_fn: Callable[..., dict[str, Any]],
    hero_buckets: Sequence[int],
    sharding: Any,
    eps: float = 1.0e-4,
    on_after_encode: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Encode opponent Riichi snapshots across worlds and score via existing `hero_buckets`."""
    g_sz, k_sz = int(worlds_4x37.shape[0]), int(worlds_4x37.shape[1])
    log_l_sum = np.zeros((g_sz, k_sz), dtype=np.float64)
    enc = mext.encode_safebayes_riichi_batch(
        sp,
        sb_list,
        np.ascontiguousarray(snaps_bytes, dtype=np.uint8),
        np.ascontiguousarray(worlds_4x37, dtype=np.uint8),
        np.ascontiguousarray(world_valid, dtype=np.uint8),
        int(seed),
    )
    n_items = int(enc.get("n_items", 0))
    has_riichi_mask = np.ascontiguousarray(enc["has_riichi_mask"], dtype=np.uint8)
    post_tR_pen = np.ascontiguousarray(enc["post_tR_furiten_pen"], dtype=np.float32)
    if n_items <= 0:
        return log_l_sum, has_riichi_mask, post_tR_pen, 0

    log_eps = math.log(float(eps))
    item_g = np.asarray(enc["item_g"], dtype=np.int32)[:n_items]
    item_k = np.asarray(enc["item_k"], dtype=np.int32)[:n_items]
    target_c = np.asarray(enc["target_c_idx"], dtype=np.int32)[:n_items]
    lc_all = np.asarray(enc["legal_counts"], dtype=np.int32)[:n_items]

    valid_mask = (target_c >= 0) & (target_c < 32) & (target_c < lc_all)
    invalid_it = np.flatnonzero(~valid_mask)
    n_invalid = int(invalid_it.size)
    if n_invalid > 0:
        np.add.at(log_l_sum, (item_g[invalid_it], item_k[invalid_it]), log_eps)

    valid_it = np.flatnonzero(valid_mask)
    n_valid = int(valid_it.size)
    if n_valid == 0:
        return log_l_sum, has_riichi_mask, post_tR_pen, n_invalid
    if on_after_encode is not None:
        on_after_encode()

    te_raw = enc.get("tok_ext_u16")
    cf_raw = enc.get("cand_feat_u16")
    if n_invalid == 0:
        tok_v = np.asarray(enc["tok_pad128_u16"], dtype=np.uint16)[:n_items]
        ev_v = np.asarray(enc["events_u32"], dtype=np.uint32)[:n_items]
        el_v = np.asarray(enc["event_lens"], dtype=np.int32)[:n_items]
        db_v = np.asarray(enc["desc_bk"], dtype=np.int8)[:n_items]
        lc_v, g_v, k_v, c_v = lc_all, item_g, item_k, target_c
        te_v = None if te_raw is None else np.asarray(te_raw, dtype=np.uint16)[:n_items]
        cf_v = None if cf_raw is None else np.asarray(cf_raw, dtype=np.uint16)[:n_items]
    else:
        tok_v = np.asarray(enc["tok_pad128_u16"], dtype=np.uint16)[:n_items][valid_it]
        ev_v = np.asarray(enc["events_u32"], dtype=np.uint32)[:n_items][valid_it]
        el_v = np.asarray(enc["event_lens"], dtype=np.int32)[:n_items][valid_it]
        db_v = np.asarray(enc["desc_bk"], dtype=np.int8)[:n_items][valid_it]
        lc_v, g_v, k_v, c_v = (
            lc_all[valid_it],
            item_g[valid_it],
            item_k[valid_it],
            target_c[valid_it],
        )
        te_v = None if te_raw is None else np.asarray(te_raw, dtype=np.uint16)[:n_items][valid_it]
        cf_v = None if cf_raw is None else np.asarray(cf_raw, dtype=np.uint16)[:n_items][valid_it]

    b_tup = resolve_sb_buckets(hero_buckets)
    if not b_tup:
        b_tup = (n_valid,)
    max_b = b_tup[-1]

    def _consume(off_i: int, end_i: int, logits_obj: Any) -> None:
        chunk_n = end_i - off_i
        if sharding is None:
            logits_c = np.asarray(logits_obj, dtype=np.float64)[:chunk_n, :32]
        else:
            import jax

            logits_c = np.asarray(jax.device_get(logits_obj), dtype=np.float64)[:chunk_n, :32]
        lc_ch = lc_v[off_i:end_i]
        act_ok = np.arange(logits_c.shape[-1], dtype=np.int32)[None, :] < lc_ch[:, None]
        mx = np.max(np.where(act_ok, logits_c, -np.inf), axis=-1, keepdims=True)
        diff = np.where(act_ok, logits_c - mx, -80.0)
        ex = np.where(act_ok, np.exp(np.maximum(diff, -80.0)), 0.0)
        lse = mx[:, 0] + np.log(np.maximum(np.sum(ex, axis=-1), 1.0e-300))
        c_ch = c_v[off_i:end_i]
        rows = np.arange(chunk_n, dtype=np.int32)
        t_logit = logits_c[rows, c_ch]
        desc_ch = db_v[off_i:end_i]
        k_all = desc_ch[:, :, DESC_COL_KIND].astype(np.int32)
        t_k = k_all[rows, c_ch]
        t_fd = desc_ch[rows, c_ch, DESC_COL_FROM_DRAW].astype(np.int32)
        is_norm_ts = t_k == KIND_TSUMOGIRI
        is_rii_ts = (t_k == KIND_RIICHI_DISCARD) & (t_fd == 1)
        if bool(np.any(is_norm_ts | is_rii_ts)):
            f_all = desc_ch[:, :, DESC_COL_PRIMARY_FACE].astype(np.int32)
            r_all = desc_ch[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
            fd_all = desc_ch[:, :, DESC_COL_FROM_DRAW].astype(np.int32)
            t_f = f_all[rows, c_ch]
            t_r = r_all[rows, c_ch]
            same_tile = (t_f[:, None] >= 0) & (f_all == t_f[:, None]) & (r_all == t_r[:, None])
            not_self = np.arange(logits_c.shape[-1], dtype=np.int32)[None, :] != c_ch[:, None]
            twin_kind = (is_norm_ts[:, None] & (k_all == KIND_DISCARD)) | (
                is_rii_ts[:, None] & (k_all == KIND_RIICHI_DISCARD) & (fd_all == 0)
            )
            twin_mask = act_ok & not_self & same_tile & twin_kind
            has_twin = np.any(twin_mask, axis=-1)
            if bool(np.any(has_twin)):
                twin_c = np.argmax(twin_mask, axis=-1)
                t_logit = np.where(
                    has_twin,
                    np.logaddexp(t_logit, logits_c[rows, twin_c]),
                    t_logit,
                )
        logp = t_logit - lse
        val = np.logaddexp(log_eps, logp)
        np.add.at(log_l_sum, (g_v[off_i:end_i], k_v[off_i:end_i]), val)

    prev: tuple[int, int, Any] | None = None
    for off in range(0, n_valid, max_b):
        end = min(n_valid, off + max_b)
        chunk_n = end - off
        b_sz = pick_bucket(chunk_n, b_tup)
        if chunk_n == b_sz:
            tok_c = np.ascontiguousarray(tok_v[off:end], dtype=np.uint16)
            ev_c = np.ascontiguousarray(ev_v[off:end], dtype=np.uint32)
            el_c = np.ascontiguousarray(el_v[off:end], dtype=np.int32)
            db_c = np.ascontiguousarray(db_v[off:end], dtype=np.int8)
            lc_c = np.ascontiguousarray(np.maximum(lc_v[off:end], np.int32(1)), dtype=np.int32)
            te_c = None if te_v is None else np.ascontiguousarray(te_v[off:end], dtype=np.uint16)
            cf_c = None if cf_v is None else np.ascontiguousarray(cf_v[off:end], dtype=np.uint16)
        else:
            tok_c = np.zeros((b_sz, *tok_v.shape[1:]), dtype=np.uint16)
            ev_c = np.zeros((b_sz, *ev_v.shape[1:]), dtype=np.uint32)
            el_c = np.zeros((b_sz,), dtype=np.int32)
            db_c = np.zeros((b_sz, *db_v.shape[1:]), dtype=np.int8)
            lc_c = np.ones((b_sz,), dtype=np.int32)
            tok_c[:chunk_n] = tok_v[off:end]
            ev_c[:chunk_n] = ev_v[off:end]
            el_c[:chunk_n] = el_v[off:end]
            db_c[:chunk_n] = db_v[off:end]
            lc_c[:chunk_n] = np.maximum(lc_v[off:end], np.int32(1))
            if te_v is not None:
                te_c = np.zeros((b_sz, *te_v.shape[1:]), dtype=np.uint16)
                te_c[:chunk_n] = te_v[off:end]
            else:
                te_c = None
            if cf_v is not None:
                cf_c = np.zeros((b_sz, *cf_v.shape[1:]), dtype=np.uint16)
                cf_c[:chunk_n] = cf_v[off:end]
            else:
                cf_c = None

        fwd = root_actor_fn(tok_c, ev_c, el_c, db_c, lc_c, te_c, cf_c)
        logits_d = fwd["action_logits"]
        del fwd
        if sharding is not None:
            prefetch_d2h(logits_d)
        if prev is not None:
            _consume(prev[0], prev[1], prev[2])
        prev = (off, end, logits_d)

    if prev is not None:
        _consume(prev[0], prev[1], prev[2])
    return log_l_sum, has_riichi_mask, post_tR_pen, n_invalid


def sample_raw_proposal_worlds(
    *,
    cfg: Any,
    mext: Any,
    sp: Any,
    telemetry: Any,
    b2_logit_bias: float,
    sb_list: list[bytes],
    tok_h: np.ndarray,
    b1_h: np.ndarray | None,
    b2_h: np.ndarray | None,
    seed_u64: int,
    use_ic: bool,
    k_sample: int,
    cand_tile_mask: np.ndarray | None = None,
    shortlist_tile_faces: np.ndarray | None = None,
    root_actor_fn: Callable[..., dict[str, Any]] | None = None,
    b2_is_nwm: bool | None = None,
    infonce_meta: Mapping[str, str] | None = None,
    root_seeds_u64: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    """Sample raw proposal worlds `[G, k_sample, 4, 37]` for one cohort with exact `seed_u64`."""
    g_cnt = len(sb_list)
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    b1_in = None if b1_h is None else np.ascontiguousarray(b1_h, dtype=np.float32)
    b2_in = None if b2_h is None else np.ascontiguousarray(b2_h, dtype=np.float32)
    eff_b2_is_nwm = (
        bool(getattr(root_actor_fn, "b2_is_nwm", False)) if b2_is_nwm is None else bool(b2_is_nwm)
    )
    ic_offset_mode = resolve_infonce_score_offset_mode(infonce_meta) if use_ic else ""
    seq_lw: np.ndarray | None = None
    if prop_mode == "defensive_mis":
        lpl = load_lpl_calibration_cached(str(getattr(cfg, "lpl_calib_json", "") or ""))
        sl_for_mis = shortlist_tile_faces
        if sl_for_mis is None and cand_tile_mask is not None:
            sl_for_mis = _tile_mask_to_shortlist_faces_np(cand_tile_mask, max_m=4)
        sw = sample_defensive_mis_worlds(
            mext,
            sp,
            sb_list,
            b1_in,
            b2_in,
            sl_for_mis,
            k_sample=k_sample,
            seed=seed_u64,
            genbutsu_3x34=extract_genbutsu_np(tok_h),
            b2_logit_bias=0.0 if eff_b2_is_nwm else b2_logit_bias,
            b2_is_nwm=eff_b2_is_nwm,
            lpl=lpl,
            use_a2_mixture=True,
            scarcity_delta=0.25,
            non_riichi_genbutsu=True,
            root_seeds_u64=root_seeds_u64,
        )
        telemetry.riichi_invalid_worlds += int(sw["raw_riichi_invalid"])
        if hasattr(telemetry, "mis_roots"):
            wv_mis = sw["world_valid"] > 0
            telemetry.mis_roots += g_cnt
            telemetry.mis_dead_ends += int(sw["dead_end_count"])
            telemetry.mis_in_e_count += int(np.sum(wv_mis & (sw["in_e_u8"] > 0)))
            telemetry.mis_in_v_count += int(np.sum(wv_mis & (sw["in_v_u8"] > 0)))
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
        if use_ic and ic_offset_mode == "ratio_only":
            # Lean Theorem #111 legacy guard: `ratio_only` checkpoints absorbed `log_w_base`
            # into `sc_ic`, so subtract `log_w_base_f64` to avoid double-counting.
            lw_base = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                seq_lw = np.where(sw["world_valid"] > 0, lw_mis - lw_base, 0.0)
        else:
            seq_lw = lw_mis
    elif prop_mode == "joint_dfa_lpl":
        jdfa_mode = str(getattr(cfg, "joint_dfa_mode", "scarcity_imh")).strip().lower()
        lpl = load_lpl_calibration_cached(str(getattr(cfg, "lpl_calib_json", "") or ""))
        sw = sample_joint_dfa_lpl_worlds(
            mext,
            sp,
            sb_list,
            b1_in,
            b2_in,
            k_sample=k_sample,
            seed=seed_u64,
            genbutsu_3x34=extract_genbutsu_np(tok_h),
            b2_logit_bias=0.0 if eff_b2_is_nwm else b2_logit_bias,
            b2_is_nwm=eff_b2_is_nwm,
            lpl=lpl,
            mode=jdfa_mode,
        )
        telemetry.riichi_invalid_worlds += int(sw["raw_riichi_invalid"])
        if hasattr(telemetry, "joint_dfa_roots"):
            telemetry.joint_dfa_roots += g_cnt
            telemetry.joint_dfa_accept_rate_sum += float(np.sum(sw["accept_rate_f64"]))
            telemetry.joint_dfa_fallbacks += int(sw["fallback_count"])
            telemetry.joint_dfa_active_modes_total += int(sw["active_modes_total"])
        if jdfa_mode == "scarcity_seq" and not (use_ic and ic_offset_mode == "ratio_only"):
            seq_lw = np.asarray(sw["log_weight_f64"], dtype=np.float64)
    else:
        sw_kw: dict[str, Any] = {
            "K": k_sample,
            "seed": seed_u64,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": extract_genbutsu_np(tok_h),
            "b2_logit_bias": 0.0 if eff_b2_is_nwm else b2_logit_bias,
        }
        if prop_mode == "constructive":
            sw_kw["constructive_tenpai"] = True
        if eff_b2_is_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_list, b1_in, b2_in, **sw_kw)
        telemetry.riichi_invalid_worlds += int(sw.get("raw_riichi_invalid", 0))
    w_raw = np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8)
    wv_raw = np.ascontiguousarray(sw["world_valid"], dtype=np.uint8)
    return sw, w_raw, wv_raw, seq_lw


def sample_hard_worlds(
    *,
    cfg: Any,
    mext: Any,
    sp: Any,
    telemetry: Any,
    b2_logit_bias: float,
    infonce_score_fn: Callable[..., Any] | None,
    infonce_params: Any,
    infonce_use_physics: bool,
    sharding: Any,
    sb_list: list[bytes],
    tok_h: np.ndarray,
    b1_h: np.ndarray | None,
    b2_h: np.ndarray | None,
    enc_h: Any | None,
    seed_u64: int,
    cand_tile_mask: np.ndarray | None = None,
    snaps_bytes: np.ndarray | None = None,
    snap_mask: np.ndarray | None = None,
    root_actor_fn: Callable[..., dict[str, Any]] | None = None,
    hero_buckets: Sequence[int] = (),
    b2_is_nwm: bool | None = None,
    sb_actor_fn: Callable[..., dict[str, Any]] | None = None,
    phys_exec: ThreadPoolExecutor | None = None,
    shortlist_tile_faces: np.ndarray | None = None,
    enc_indices: np.ndarray | None = None,
    infonce_indexed_fn: Callable[..., Any] | None = None,
    rank_cube_stage2_ctx: dict[str, Any] | None = None,
    payoff: Sequence[float] | np.ndarray | None = None,
    infonce_meta: Mapping[str, str] | None = None,
    residual_cv_ctx: dict[str, Any] | None = None,
    rank_cube_stage0_only: bool = False,
    precomputed_proposal: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
    | None = None,
    precomputed_phys: np.ndarray | None = None,
    precomputed_sc_ic: np.ndarray | None = None,
    b2_danger_h: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | None = None,
    root_seeds_u64: np.ndarray | None = None,
    root_uids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `[G, K, 4, 37]` opponent worlds via oracle, SWAR b1+b2, SQMC, Cube, SafeBayes, or InfoNCE."""
    g_cnt, k_w = len(sb_list), int(cfg.k_worlds)
    want_residual_cv = residual_cv_ctx is not None
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(
        getattr(cfg, "resampler", ""), bool(getattr(cfg, "cube_compress", False))
    )
    if (
        prop_mode in ("joint_dfa_lpl", "defensive_mis")
        and float(getattr(cfg, "safebayes_eta", 0.0)) > 0.0
    ):
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    if cfg.oracle_belief:
        if residual_cv_ctx is not None:
            residual_cv_ctx.clear()
        tw = mext.extract_true_worlds_batch(sb_list)
        wt = np.asarray(tw["worlds_4x37"], dtype=np.uint8)
        wvt = np.asarray(tw["world_valid"], dtype=np.uint8)
        wt4 = wt[:, None] if wt.ndim == 3 else wt
        wvt2 = wvt[:, None] if wvt.ndim == 1 else wvt
        w_o = np.ascontiguousarray(np.broadcast_to(wt4, (g_cnt, k_w, 4, 37)).copy())
        wv_o = np.ascontiguousarray(np.broadcast_to(wvt2, (g_cnt, k_w)).copy())
        return w_o, wv_o, wv_o.astype(np.float64)

    use_ic = (
        (infonce_score_fn is not None or infonce_indexed_fn is not None)
        and infonce_params is not None
        and enc_h is not None
    )
    use_cube = resamp_mode in ("box_split_cube", "rank_cube")
    use_rank_cube = resamp_mode == "rank_cube"
    use_sqmc_s0 = (not use_ic) and bool(getattr(cfg, "sqmc_stage0", False))
    k_sample = (
        max(int(cfg.k_prop), k_w)
        if use_cube
        else (int(cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
    )
    if precomputed_proposal is not None:
        sw, w_raw, wv_raw, seq_lw = precomputed_proposal
    else:
        sw, w_raw, wv_raw, seq_lw = sample_raw_proposal_worlds(
            cfg=cfg,
            mext=mext,
            sp=sp,
            telemetry=telemetry,
            b2_logit_bias=b2_logit_bias,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            seed_u64=seed_u64,
            use_ic=use_ic,
            k_sample=k_sample,
            cand_tile_mask=cand_tile_mask,
            shortlist_tile_faces=shortlist_tile_faces,
            root_actor_fn=root_actor_fn,
            b2_is_nwm=b2_is_nwm,
            infonce_meta=infonce_meta,
            root_seeds_u64=root_seeds_u64,
        )

    sb_eta = float(getattr(cfg, "safebayes_eta", 0.0))
    dep_gamma = parse_dep_phys_gamma(getattr(cfg, "dep_phys_gamma", ()))
    has_dep_gamma = len(dep_gamma) == 6 and any(x != 0.0 for x in dep_gamma)
    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    bep_eta = float(getattr(cfg, "bernoulli_ep_eta", 0.70))
    bep_ten = bool(getattr(cfg, "bernoulli_ep_include_tenpai", False))
    eff_b2_is_nwm = (
        bool(getattr(root_actor_fn, "b2_is_nwm", False)) if b2_is_nwm is None else bool(b2_is_nwm)
    )
    use_bep = bep_tau > 0.0
    eff_sb_actor = root_actor_fn if sb_actor_fn is None else sb_actor_fn
    sb_res: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None
    want_overlap_phys = bool(
        precomputed_phys is None
        and (
            (use_ic and infonce_use_physics)
            or has_dep_gamma
            or use_bep
            or use_cube
            or want_residual_cv
        )
    )
    phys_fut: Future[Any] | None = None
    local_phys_exec: ThreadPoolExecutor | None = None

    def _fill_cv_from_meta(
        phys_arr: np.ndarray,
        p_norm_arr: np.ndarray,
        has_mass_arr: np.ndarray,
        sel_idx_arr: np.ndarray,
    ) -> None:
        assert residual_cv_ctx is not None
        from hydra3_v8.balanced_compress import compute_per_action_settlement_control_np

        sl_f = _resolve_shortlist_faces_np(g_cnt, shortlist_tile_faces, cand_tile_mask)
        ctrl_a = compute_per_action_settlement_control_np(phys_arr, tok_h, sl_f, payoff=payoff)
        _populate_residual_cv_ctx_np(
            residual_cv_ctx, p_norm_arr, has_mass_arr, ctrl_a, sel_idx_arr, sl_f
        )

    def _fill_cv_identity(phys_arr: np.ndarray, weights_arr: np.ndarray) -> None:
        wt_f64 = np.asarray(weights_arr, dtype=np.float64)
        w_sum = np.sum(wt_f64, axis=1)
        hm = w_sum > 0.0
        p_n = np.where(hm[:, None], wt_f64 / np.maximum(w_sum[:, None], 1.0e-300), 0.0)
        id_idx = np.broadcast_to(np.arange(k_sample, dtype=np.int32)[None, :], (g_cnt, k_sample))
        _fill_cv_from_meta(phys_arr, p_n, hm, id_idx)

    def _launch_phys_after_sb_encode() -> None:
        nonlocal phys_fut, local_phys_exec
        if (not want_overlap_phys) or phys_fut is not None:
            return
        ex = phys_exec
        if ex is None:
            local_phys_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v8-phys")
            ex = local_phys_exec
        phys_fut = ex.submit(mext.compute_world_physics_batch, sp, sb_list, w_raw, wv_raw, True)

    def _apply_bep(lw_arr: np.ndarray, t_val: float = 1.0) -> np.ndarray:
        return apply_bernoulli_ep_np(
            lw_arr,
            wv_raw,
            phys,
            b2_danger_h,
            _resolve_shortlist_faces_np(g_cnt, shortlist_tile_faces, cand_tile_mask),
            tau=bep_tau,
            eta_ess=bep_eta,
            temp=t_val,
            telemetry=telemetry,
            include_tenpai=bep_ten,
            b2_tenpai_h=b2_h if bep_ten else None,
            b2_logit_bias=0.0 if eff_b2_is_nwm else float(b2_logit_bias),
            b2_is_nwm=eff_b2_is_nwm,
        )

    phys: np.ndarray | None = precomputed_phys
    try:
        if (
            sb_eta > 0.0
            and snaps_bytes is not None
            and snap_mask is not None
            and bool(np.any(snap_mask))
            and eff_sb_actor is not None
        ):
            sb_res = score_safebayes_riichi_batched(
                mext=mext,
                sp=sp,
                sb_list=sb_list,
                snaps_bytes=snaps_bytes,
                worlds_4x37=w_raw,
                world_valid=wv_raw,
                seed=seed_u64,
                root_actor_fn=eff_sb_actor,
                hero_buckets=hero_buckets,
                sharding=sharding,
                eps=float(getattr(cfg, "safebayes_eps", 1.0e-4)),
                on_after_encode=_launch_phys_after_sb_encode if want_overlap_phys else None,
            )
            telemetry.safebayes_invalid_cidx += int(sb_res[3])
        if phys_fut is not None:
            phys = np.ascontiguousarray(phys_fut.result(), dtype=np.uint32)
            phys_fut = None
    finally:
        if phys_fut is not None:
            cf_wait((phys_fut,))
        if local_phys_exec is not None:
            local_phys_exec.shutdown(wait=True)

    if use_ic:
        if (
            infonce_use_physics or has_dep_gamma or use_bep or use_cube or want_residual_cv
        ) and phys is None:
            raw_p = mext.compute_world_physics_batch(sp, sb_list, w_raw, wv_raw, True)
            phys = np.ascontiguousarray(raw_p, dtype=np.uint32)
        assert (infonce_score_fn is not None or infonce_indexed_fn is not None) and (
            infonce_params is not None
        )
        phys_ic = phys if infonce_use_physics else None
        if precomputed_sc_ic is not None:
            sc_ic = precomputed_sc_ic
        else:
            sc_ic = score_worlds_infonce_batched(
                infonce_score_fn,
                infonce_params,
                enc_h,
                w_raw,
                phys_ic,
                use_physics=infonce_use_physics,
                sharding=sharding,
                enc_indices=enc_indices,
                infonce_indexed_fn=infonce_indexed_fn,
            )
        if sb_res is not None and bool(np.any(sb_res[1])):
            log_l_sum, hrm, _, _ = sb_res
            base_lw = np.asarray(sc_ic, dtype=np.float64) / max(float(cfg.infonce_temp), 1.0e-6)
            log_w_out, _, sb_eta_eff, sb_ess = safebayes_temper_weights_np(
                base_lw,
                log_l_sum,
                wv_raw,
                hrm,
                sb_eta,
                float(getattr(cfg, "safebayes_ess_floor", 0.25)),
                target_k_worlds=k_w,
            )
            hrm_b = hrm > 0
            telemetry.safebayes_riichi_roots += int(np.sum(hrm_b))
            telemetry.safebayes_ess_ratio_sum += float(np.sum(sb_ess[hrm_b]))
            telemetry.safebayes_eta_eff_sum += float(np.sum(sb_eta_eff[hrm_b]))
            if has_dep_gamma:
                log_w_out = apply_dep_phys_residual_np(
                    log_w_out, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
                )
            lw_final: np.ndarray = log_w_out
            resamp_temp = 1.0
        elif has_dep_gamma or seq_lw is not None:
            base_lw_ic = np.asarray(sc_ic, dtype=np.float64) / max(float(cfg.infonce_temp), 1.0e-6)
            if seq_lw is not None:
                base_lw_ic = np.where(wv_raw > 0, base_lw_ic + seq_lw, -np.inf)
            lw_final = (
                apply_dep_phys_residual_np(
                    base_lw_ic, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
                )
                if has_dep_gamma
                else base_lw_ic
            )
            resamp_temp = 1.0
        else:
            lw_final = sc_ic
            resamp_temp = float(cfg.infonce_temp)
        if use_bep:
            lw_final = _apply_bep(lw_final, resamp_temp)
            resamp_temp = 1.0

        if use_cube:
            assert phys is not None
            w_o, wv_o, wt_o, ess = cube_compress_two_stage_packed_np(
                w_raw,
                wv_raw,
                lw_final,
                phys,
                tok_h,
                k_w,
                seed_u64,
                temp=resamp_temp,
                shortlist_tile_faces=shortlist_tile_faces,
                cand_tile_mask=cand_tile_mask,
                shortlist_has_non_discard=shortlist_has_non_discard,
                rank_cap_mode=use_rank_cube,
                use_action_diff_features=use_rank_cube,
                payoff=payoff,
                telemetry=telemetry,
                stage2_ctx_out=rank_cube_stage2_ctx if use_rank_cube else None,
                residual_cv_ctx_out=residual_cv_ctx,
                stage0_only=bool(rank_cube_stage0_only and use_rank_cube),
                root_uids=root_uids,
                mext=mext,
            )
            telemetry.infonce_ess_sum += float(np.sum(ess))
            telemetry.infonce_roots += g_cnt
            return w_o, wv_o, wt_o

        threat_keys = compute_world_threat_keys_np(
            w_raw, tok_h, phys=phys_ic, cand_tile_mask=cand_tile_mask
        )
        r_seed = seed_u64 ^ 0xA0761D6478BD642F
        rmeta_ic: dict[str, np.ndarray] | None = {} if want_residual_cv else None
        w_o, wv_o, ess = infonce_systematic_resample_np(
            w_raw,
            wv_raw,
            lw_final,
            k_w,
            resamp_temp,
            r_seed,
            sort_keys=threat_keys,
            resample_meta_out=rmeta_ic,
        )
        if want_residual_cv:
            assert phys is not None and rmeta_ic is not None
            _fill_cv_from_meta(
                phys, rmeta_ic["p_norm"], rmeta_ic["has_valid"], rmeta_ic["chosen_idx"]
            )
        telemetry.infonce_ess_sum += float(np.sum(ess))
        telemetry.infonce_roots += g_cnt
        return w_o, wv_o, wv_o.astype(np.float64)

    if (has_dep_gamma or use_bep or use_cube or want_residual_cv) and phys is None:
        raw_p = mext.compute_world_physics_batch(sp, sb_list, w_raw, wv_raw, True)
        phys = np.ascontiguousarray(raw_p, dtype=np.uint32)

    if prop_mode == "defensive_mis":
        assert seq_lw is not None
        ll = seq_lw
    elif prop_mode == "joint_dfa_lpl":
        ll = seq_lw if seq_lw is not None else np.zeros((g_cnt, k_sample), dtype=np.float64)
    else:
        ll = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)
    scores_s0 = ll
    if sb_res is not None and bool(np.any(sb_res[1])):
        log_l_sum, hrm, post_pen, _ = sb_res
        hrm_b = hrm > 0
        post_f64 = np.asarray(post_pen, dtype=np.float64)
        base_ll = np.where(hrm_b[:, None], post_f64, ll)
        pre_tR_pen = np.minimum(0.0, np.where(hrm_b[:, None], ll - post_f64, 0.0))
        log_w_out, weights_out, sb_eta_eff, sb_ess = safebayes_temper_weights_np(
            base_ll,
            log_l_sum,
            wv_raw,
            hrm,
            sb_eta,
            float(getattr(cfg, "safebayes_ess_floor", 0.25)),
            target_k_worlds=k_w if (use_sqmc_s0 or use_cube) else 0,
            pre_tR_pen=pre_tR_pen,
        )
        telemetry.safebayes_riichi_roots += int(np.sum(hrm_b))
        telemetry.safebayes_ess_ratio_sum += float(np.sum(sb_ess[hrm_b]))
        telemetry.safebayes_eta_eff_sum += float(np.sum(sb_eta_eff[hrm_b]))
        if (not use_sqmc_s0) and (not use_cube):
            if has_dep_gamma:
                log_w_out = apply_dep_phys_residual_np(
                    log_w_out, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
                )
            if use_bep:
                log_w_out = _apply_bep(log_w_out)
            if has_dep_gamma or use_bep:
                vb = (wv_raw > 0) & np.isfinite(log_w_out)
                mx = np.max(np.where(vb, log_w_out, -1.0e30), axis=-1, keepdims=True)
                ex = np.where(vb, np.exp(np.maximum(log_w_out - mx, -700.0)), 0.0)
                se = np.sum(ex, axis=-1, keepdims=True)
                weights_out = np.where(se > 1.0e-300, ex / np.maximum(se, 1.0e-300), 0.0)
            if want_residual_cv:
                assert phys is not None
                _fill_cv_identity(phys, weights_out)
            return w_raw, wv_raw, weights_out
        scores_s0 = log_w_out

    if use_cube:
        assert phys is not None
        if has_dep_gamma:
            scores_s0 = apply_dep_phys_residual_np(
                scores_s0, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
            )
        if use_bep:
            scores_s0 = _apply_bep(scores_s0)
        w_o, wv_o, wt_o, ess = cube_compress_two_stage_packed_np(
            w_raw,
            wv_raw,
            scores_s0,
            phys,
            tok_h,
            k_w,
            seed_u64,
            temp=1.0,
            shortlist_tile_faces=shortlist_tile_faces,
            cand_tile_mask=cand_tile_mask,
            shortlist_has_non_discard=shortlist_has_non_discard,
            rank_cap_mode=use_rank_cube,
            use_action_diff_features=use_rank_cube,
            payoff=payoff,
            telemetry=telemetry,
            stage2_ctx_out=rank_cube_stage2_ctx if use_rank_cube else None,
            residual_cv_ctx_out=residual_cv_ctx,
            stage0_only=bool(rank_cube_stage0_only and use_rank_cube),
            root_uids=root_uids,
            mext=mext,
        )
        telemetry.infonce_ess_sum += float(np.sum(ess))
        telemetry.infonce_roots += g_cnt
        return w_o, wv_o, wt_o

    if use_sqmc_s0:
        if has_dep_gamma:
            scores_s0 = apply_dep_phys_residual_np(
                scores_s0, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
            )
        if use_bep:
            scores_s0 = _apply_bep(scores_s0)
        threat_keys = compute_world_threat_keys_np(
            w_raw, tok_h, phys=None, cand_tile_mask=cand_tile_mask
        )
        r_seed = seed_u64 ^ 0xA0761D6478BD642F
        rmeta_s0: dict[str, np.ndarray] | None = {} if want_residual_cv else None
        w_o, wv_o, ess = infonce_systematic_resample_np(
            w_raw,
            wv_raw,
            scores_s0,
            k_w,
            1.0,
            r_seed,
            sort_keys=threat_keys,
            resample_meta_out=rmeta_s0,
        )
        if want_residual_cv:
            assert phys is not None and rmeta_s0 is not None
            _fill_cv_from_meta(
                phys, rmeta_s0["p_norm"], rmeta_s0["has_valid"], rmeta_s0["chosen_idx"]
            )
        telemetry.infonce_ess_sum += float(np.sum(ess))
        telemetry.infonce_roots += g_cnt
        return w_o, wv_o, wv_o.astype(np.float64)

    if has_dep_gamma:
        ll = apply_dep_phys_residual_np(
            ll, wv_raw, phys, tok_h, dep_gamma, cand_tile_mask=cand_tile_mask
        )
    if use_bep:
        ll = _apply_bep(ll)
    vb = (wv_raw > 0) & np.isfinite(ll)
    mx = np.max(np.where(vb, ll, -1.0e30), axis=-1, keepdims=True)
    wt_plain = np.where(vb, np.exp(np.clip(np.where(vb, ll - mx, -700.0), -700.0, 0.0)), 0.0)
    if want_residual_cv:
        assert phys is not None
        _fill_cv_identity(phys, wt_plain)
    return w_raw, wv_raw, wt_plain


def build_v8_summary_dict(
    raw_eval: Mapping[str, Any],
    tel: dict[str, Any],
    cfg: Any,
    *,
    vgrp_path: Path,
    portfolio_paths: tuple[str, ...],
    infonce_use_physics: bool,
    b2_bias: float,
) -> dict[str, Any]:
    """Assemble ClearML-compatible evaluation JSON with v8 search telemetry and metadata."""
    meta_k = (
        "k_worlds",
        "shortlist_m",
        "tau",
        "margin_thr",
        "threat_margin_thr",
        "inject_safe_shortlist",
        "stratify_defensive",
        "collapse_red5_dominated",
        "prior_kl_floor",
        "min_prior",
        "max_rollout_ply",
        "seq_halving",
        "adaptive_k",
        "adaptive_alpha",
        "adaptive_k_min",
        "sqmc_stage0",
        "constructive_tenpai",
        "safebayes_eta",
        "safebayes_eps",
        "safebayes_ess_floor",
        "oracle_belief",
        "infonce_ckpt",
        "k_prop",
        "infonce_temp",
    )
    prop_mode = resolve_proposal_mode(
        getattr(cfg, "proposal_mode", ""), bool(getattr(cfg, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(
        getattr(cfg, "resampler", ""), bool(getattr(cfg, "cube_compress", False))
    )
    has_jdfa = int(tel.get("joint_dfa_roots", 0)) > 0
    has_mis = int(tel.get("mis_roots", 0)) > 0
    has_cess = int(tel.get("cube_ess_roots", 0)) > 0
    has_bep = int(tel.get("bernoulli_ep_roots", 0)) > 0
    tel_eff = {
        k: v
        for k, v in tel.items()
        if (has_jdfa or not k.startswith("joint_dfa_"))
        and (has_mis or not k.startswith("mis_"))
        and (has_cess or not k.startswith("cube_ess_"))
        and (has_bep or not k.startswith("bernoulli_ep_"))
    }
    return {
        **raw_eval,
        **tel_eff,
        **{f"search_{k}": getattr(cfg, k) for k in meta_k},
        "agari_certified": bool(getattr(cfg, "agari_certified", True)),
        "search_cube_compress": bool(resamp_mode in ("box_split_cube", "rank_cube")),
        "search_proposal_mode": prop_mode,
        "search_resampler": resamp_mode,
        "search_use_residual_cv": bool(getattr(cfg, "use_residual_cv", False)),
        "search_lpl_calib_json": str(getattr(cfg, "lpl_calib_json", "")),
        "search_joint_dfa_mode": str(getattr(cfg, "joint_dfa_mode", "scarcity_imh")),
        "search_oorasu_4th_kl_guard": bool(getattr(cfg, "oorasu_4th_kl_guard", False)),
        "search_hard_gate_threat_only": bool(getattr(cfg, "hard_gate_threat_only", False)),
        "search_hard_gate_b2_danger_thr": float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0)),
        "search_hard_gate_exclude_calm_hero_rc": bool(
            getattr(cfg, "hard_gate_exclude_calm_hero_rc", False)
        ),
        "search_mode": "v8_god_eq",
        "search_vgrp_ckpt": str(vgrp_path),
        "search_rollout_portfolio": list(portfolio_paths),
        "search_infonce_use_physics": bool(infonce_use_physics),
        "search_b2_logit_bias": float(b2_bias),
        "search_dep_phys_gamma": list(parse_dep_phys_gamma(getattr(cfg, "dep_phys_gamma", ()))),
        "search_bernoulli_ep_tau": float(getattr(cfg, "bernoulli_ep_tau", 0.0)),
        "search_bernoulli_ep_eta": float(getattr(cfg, "bernoulli_ep_eta", 0.70)),
        "search_bernoulli_ep_include_tenpai": bool(
            getattr(cfg, "bernoulli_ep_include_tenpai", False)
        ),
        "search_packed_tok_pub": bool(getattr(cfg, "packed_tok_pub", False)),
        "search_telemetry": tel_eff,
    }


def build_ext_eval_config(cfg: Any, hero_preset: str, opp_v72: Any, is_cpu: bool) -> Any:
    """Construct canonical `ExtEvalConfig` matching `V8SearchConfig` settings."""
    from hydra3_tpu.ext.eval_ext_tpu import ExtEvalConfig

    wire_v = int(cfg.wire_version)
    return ExtEvalConfig(
        cand_ckpt=cfg.cand_ckpt,
        opp_type=cfg.ext_opp_type(),
        opp_ckpt=cfg.opp_ckpt,
        cand_arch=hero_preset,
        opp_arch=opp_v72.preset if opp_v72 is not None else "auto",
        opp_fp32=bool(cfg.opp_fp32),
        tables_dir=cfg.tables_dir,
        games=cfg.games,
        cohort_batch=cfg.cohort_batch,
        seed=cfg.seed,
        num_threads=min(24, max(1, int(cfg.num_threads))),
        cand_wire_version=wire_v,
        opp_wire_version=int(opp_v72.wire_version) if opp_v72 is not None else wire_v,
        kernel_backend="xla" if is_cpu else "tier2",
        enable_agari_certified=bool(getattr(cfg, "agari_certified", True)),
    )


def create_belief_search_pool(
    mext: Any,
    tables_dir: str,
    *,
    batch_size: int,
    num_threads: int,
    wire_version: int,
    num_slots: int = 6,
    packed_tok_pub: bool = False,
) -> Any:
    """Construct `BeliefSearchPool` with `num_slots`, optional `packed_tok_pub`, and fallback."""
    kw_packed: dict[str, Any] = {"packed_tok_pub": True} if packed_tok_pub else {}
    try:
        return mext.BeliefSearchPool(
            tables_dir,
            batch_size=batch_size,
            num_threads=num_threads,
            wire_version=wire_version,
            num_slots=num_slots,
            **kw_packed,
        )
    except (ValueError, RuntimeError, IndexError):
        if int(num_slots) > 6:
            return mext.BeliefSearchPool(
                tables_dir,
                batch_size=batch_size,
                num_threads=num_threads,
                wire_version=wire_version,
                num_slots=6,
                **kw_packed,
            )
        raise
    except TypeError:
        return mext.BeliefSearchPool(
            tables_dir,
            batch_size=batch_size,
            num_threads=num_threads,
            wire_version=wire_version,
            **kw_packed,
        )


def detect_pool_num_slots(sp: Any, requested: int) -> int:
    """Clamp requested pipeline slot count to the search pool's supported slot capacity."""
    sp_slots = getattr(sp, "num_slots", None)
    if sp_slots is None:
        raw_slots = getattr(sp, "slots", None)
        if isinstance(raw_slots, (list, tuple)):
            sp_slots = len(raw_slots)
        else:
            sp_slots = 2
            while sp_slots < int(requested):
                try:
                    sp.get_slot_views(sp_slots)
                except (IndexError, ValueError, KeyError, AttributeError):
                    break
                sp_slots += 1
    return max(1, min(int(requested), int(sp_slots)))


def load_wave_ragged_compat(
    sp: Any,
    sid: int,
    sb_w: list[bytes],
    w_arr: np.ndarray,
    w: PlannedWave,
    wv_arr: np.ndarray,
    src_kw: np.ndarray,
    copy_i: np.ndarray,
    wave_seed: int,
    payoff: np.ndarray,
    allow_auto_forced: bool,
) -> tuple[int, bool]:
    """Call `load_stage2_wave_ragged` with `auto_step_forced=True` and mock/legacy fallback."""
    kw: dict[str, Any] = {
        "world_valid": wv_arr,
        "pair_max_ply": None,
        "src_kw": src_kw,
        "copy_idx": copy_i,
        "wave_seed": wave_seed,
        "payoff": payoff,
        "active_bucket": w.init_bucket,
    }
    if allow_auto_forced:
        try:
            n_act = int(
                sp.load_stage2_wave_ragged(
                    sid,
                    sb_w,
                    w_arr,
                    w.pair_root_local,
                    w.pair_cand_act_id,
                    auto_step_forced=True,
                    **kw,
                )
            )
            return n_act, True
        except TypeError:
            allow_auto_forced = False
    n_act = int(
        sp.load_stage2_wave_ragged(sid, sb_w, w_arr, w.pair_root_local, w.pair_cand_act_id, **kw)
    )
    return n_act, False


class _RootActorWrapper:
    """Callable root Actor staging wrapper carrying `b2_is_nwm` metadata for sampler dispatch."""

    def __init__(
        self,
        models: LoadedTpuSearchModels,
        *,
        jit_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._models = models
        self._jit_fn = models.root_jit if jit_fn is None else jit_fn
        self.b2_is_nwm: bool = bool(models.b2_is_nwm or is_nwm_b2_meta(models.hero_meta))

    def __call__(
        self,
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        import jax

        args: tuple[np.ndarray, ...]
        if te is not None and cf is not None:
            args = (tok, ev, el, db, lc, te, cf)
        elif te is not None:
            args = (tok, ev, el, db, lc, te)
        else:
            args = (tok, ev, el, db, lc)
        m = self._models
        return self._jit_fn(m.hero_fwd_p, *jax.device_put(args, m.sharding))


def make_root_actor_wrapper(models: LoadedTpuSearchModels) -> Callable[..., dict[str, Any]]:
    """Wrap static root Actor JIT with single-device host-to-TPU staging."""
    return _RootActorWrapper(models)


def make_sb_actor_wrapper(models: LoadedTpuSearchModels) -> Callable[..., dict[str, Any]]:
    """Wrap policy-only SafeBayes Actor JIT (`skip_belief_heads=True`, no `b1`/`b2`/`encoded`)."""
    sb_jit = getattr(models, "sb_actor_jit", None)
    if sb_jit is None:
        hero_cfg = getattr(models, "hero_cfg", None)
        hero_ops = getattr(models, "hero_ops", None)
        if hero_cfg is not None and hero_ops is not None:
            sb_jit = build_root_actor_jit(
                hero_cfg,
                hero_ops,
                oracle_belief=True,
                want_encoded=False,
            )
        else:
            return make_root_actor_wrapper(models)
    return _RootActorWrapper(models, jit_fn=sb_jit)


def warmup_loaded_tpu_models(models: LoadedTpuSearchModels, ext_cfg: Any, cfg: Any) -> None:
    """Warm every root, rollout, SafeBayes, and InfoNCE bucket when executing on TPU."""
    if models.is_cpu:
        return
    use_sb_jit = float(getattr(cfg, "safebayes_eta", 0.0)) > 0.0 and not bool(
        getattr(cfg, "oracle_belief", False)
    )
    use_fused_p = bool(getattr(cfg, "fuse_portfolio_waves", True)) and bool(
        models.fused_portfolio_jits
    )
    warmup_v8_tpu_buckets(
        root_jit=models.root_jit,
        hero_fwd_p=models.hero_fwd_p,
        hero_buckets=ext_cfg.resolve_buckets(cfg.cohort_batch),
        wire_v=int(cfg.wire_version),
        jits_by_cfg=models.jits_by_cfg,
        portfolio_cfgs=models.portfolio_cfgs,
        portfolio_infs=models.portfolio_infs,
        rollout_buckets=models.rollout_buckets,
        pub_splits=models.pub_splits,
        infonce_jit=models.infonce_jit,
        infonce_params=models.infonce_params,
        infonce_use_physics=models.infonce_use_physics,
        hero_width=int(models.hero_cfg.width),
        k_prop=int(cfg.k_prop),
        sh=models.sharding,
        sb_actor_jit=models.sb_actor_jit if use_sb_jit else None,
        infonce_indexed_jit=models.infonce_indexed_jit,
        portfolio_bound_jits=models.portfolio_bound_jits or None,
        fused_portfolio_jits=models.fused_portfolio_jits if use_fused_p else None,
        packed_tok_pub=bool(getattr(cfg, "packed_tok_pub", False)),
    )


def print_tick_progress(tick: int, elapsed_s: float, td: Mapping[str, Any]) -> None:
    """Print concise periodic search tick progress."""
    sb_n = int(td.get("safebayes_riichi_roots", 0))
    sb_s = (
        f" sb={sb_n}(ess={float(td.get('safebayes_ess_ratio', 1.0)):.2f},"
        f"eta={float(td.get('safebayes_eta_eff', 0.0)):.2f})"
        if sb_n > 0
        else ""
    )
    jdfa_n = int(td.get("joint_dfa_roots", 0))
    jdfa_s = (
        f" jdfa={jdfa_n}(acc={100.0 * float(td.get('joint_dfa_accept_rate', 0.0)):.1f}%,"
        f"fb={int(td.get('joint_dfa_fallbacks', 0))})"
        if jdfa_n > 0
        else ""
    )
    mis_n = int(td.get("mis_roots", 0))
    mis_s = (
        f" mis={mis_n}(de={int(td.get('mis_dead_ends', 0))},"
        f"E={int(td.get('mis_in_e_count', 0))},V={int(td.get('mis_in_v_count', 0))})"
        if mis_n > 0
        else ""
    )
    cess_n = int(td.get("cube_ess_roots", 0))
    cess_s = (
        f" cess=(slot={float(td.get('cube_ess_slot', 0.0)):.1f},"
        f"hid={float(td.get('cube_ess_hidden', 0.0)):.1f})"
        if cess_n > 0
        else ""
    )
    bep_n = int(td.get("bernoulli_ep_roots", 0))
    bep_s = (
        f" bep={bep_n}(kl={float(td.get('bernoulli_ep_kl_mean', 0.0)):.3f},"
        f"tr={100.0 * float(td.get('bernoulli_ep_tr_hit_rate', 0.0)):.1f}%,"
        f"ess={float(td.get('bernoulli_ep_ess_ratio_mean', 1.0)):.3f})"
        if bep_n > 0
        else ""
    )
    print(
        f"[search-v8] tick={tick} t={elapsed_s:.1f}s dec={td['decision_turns']} "
        f"hard={100.0 * td['hard_turn_rate']:.1f}% ov={100.0 * td['search_override_rate']:.1f}% "
        f"latch={100.0 * td['latch_frac']:.2f}% ess={td['ess_ratio']:.3f} "
        f"jensen={td['jensen_gap']:.4f}{sb_s}{jdfa_s}{mis_s}{cess_s}{bep_s} "
        f"ms/tick={1000.0 * elapsed_s / tick:.1f}",
        flush=True,
    )


def print_v8_summary(rec: Mapping[str, Any]) -> None:
    """Print concise final PL120 (bidirectional + 1v3/3v1) and search telemetry line."""
    pl120 = float(rec.get("arena_pl_raw", 0.0)) * 120.0
    se = float(rec.get("arena_pl_raw_se", 0.0)) * 120.0
    m1 = rec.get("dir_1v3", {})
    p1 = float(m1.get("arena_pl_raw", 0.0)) * 120.0 if isinstance(m1, Mapping) else 0.0
    if isinstance(rec.get("dir_3v1"), Mapping):
        p3 = float(rec["dir_3v1"].get("arena_pl_raw", 0.0)) * 120.0
    elif isinstance(rec.get("dir_3v1_opp"), Mapping):
        p3 = -float(rec["dir_3v1_opp"].get("arena_pl_raw", 0.0)) * 120.0
    else:
        p3 = 0.0
    sb_n = int(rec.get("safebayes_riichi_roots", 0))
    sb_s = (
        f" sb={sb_n}(ess={float(rec.get('safebayes_ess_ratio', 1.0)):.3f},"
        f"eta={float(rec.get('safebayes_eta_eff', 0.0)):.3f})"
        if sb_n > 0
        else ""
    )
    jdfa_n = int(rec.get("joint_dfa_roots", 0))
    jdfa_s = (
        f" jdfa={jdfa_n}(acc={100.0 * float(rec.get('joint_dfa_accept_rate', 0.0)):.1f}%,"
        f"fb={int(rec.get('joint_dfa_fallbacks', 0))})"
        if jdfa_n > 0
        else ""
    )
    mis_n = int(rec.get("mis_roots", 0))
    mis_s = (
        f" mis={mis_n}(de={int(rec.get('mis_dead_ends', 0))},"
        f"E={int(rec.get('mis_in_e_count', 0))},V={int(rec.get('mis_in_v_count', 0))})"
        if mis_n > 0
        else ""
    )
    cess_n = int(rec.get("cube_ess_roots", 0))
    cess_s = (
        f" cess=(slot={float(rec.get('cube_ess_slot', 0.0)):.1f},"
        f"hid={float(rec.get('cube_ess_hidden', 0.0)):.1f})"
        if cess_n > 0
        else ""
    )
    bep_n = int(rec.get("bernoulli_ep_roots", 0))
    bep_s = (
        f" bep={bep_n}(kl={float(rec.get('bernoulli_ep_kl_mean', 0.0)):.3f},"
        f"tr={100.0 * float(rec.get('bernoulli_ep_tr_hit_rate', 0.0)):.1f}%,"
        f"ess={float(rec.get('bernoulli_ep_ess_ratio_mean', 1.0)):.3f})"
        if bep_n > 0
        else ""
    )
    print(
        f"[search-v8] DONE PL120={pl120:+.2f} +/- {se:.2f} (1v3={p1:+.2f}, 3v1={p3:+.2f}) "
        f"hard={100.0 * float(rec.get('hard_turn_rate', 0.0)):.1f}% "
        f"ov={100.0 * float(rec.get('search_override_rate', 0.0)):.2f}% "
        f"latch={100.0 * float(rec.get('latch_frac', 0.0)):.2f}% "
        f"ess={float(rec.get('ess_ratio', 1.0)):.3f} jensen={float(rec.get('jensen_gap', 0.0)):.5f}"
        f"{sb_s}{jdfa_s}{mis_s}{cess_s}{bep_s}",
        flush=True,
    )
