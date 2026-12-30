"""b1_sinkhorn runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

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
_HAS_BITWISE_COUNT: bool = hasattr(np, "bitwise_count")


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


def _popcount_u32(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint32)
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(u).astype(np.float32)
    b = np.ascontiguousarray(u).view(np.uint8).reshape(*u.shape, 4)
    return np.sum(_POP8[b], axis=-1, dtype=np.uint32).astype(np.float32)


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
