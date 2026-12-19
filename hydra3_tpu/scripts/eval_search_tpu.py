"""Design-C 2-Stage Mega-Batched TPU Search Evaluator CLI (Phase 4C / P1-25).

Evaluates Hydra3 v7.2 Hero across `--search-mode {0ply,stage1_privq,design_c_2stage}`
against Mortal-0308 (FP32), Epsilon-Prism v760 (TF32), Hydra 7.1.1 (BF16), or Hydra 7.2
(BF16) natively on TPU v6e-1 while recording all mandatory P1-25 search telemetry fields:
`riichi_invalid_worlds`, `agari_cert_applied`, `bayes_ess_ratio`, `jensen_gap`,
`hard_turn_rate`, `tier1_resolve_rate`, and `search_override_rate`.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import subprocess
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

SearchMode = Literal["0ply", "stage1_privq", "design_c_2stage"]
_ORPHAN_FACES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_ORPHAN_BITS: int = sum(1 << f for f in _ORPHAN_FACES)
_GENBUTSU_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98)
_BIT_POWERS_34: np.ndarray = np.uint64(1) << np.arange(34, dtype=np.uint64)
_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_DEFENSIVE_WORLD_TEMP: float = 1.35
_DEFENSIVE_WAIT_TEMP: float = 1.15
_FURITEN_RIICHI_LL_PENALTY: float = -2.5


def _tok_to_f32_np(tok: np.ndarray) -> np.ndarray:
    """Decode uint16-bitcast BF16 (or float) public tokens to float32 on host."""
    arr = np.asarray(tok)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def _extract_genbutsu_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract strictly public `[B, 3, 34]` bool genbutsu mask from v7.2 public tokens."""
    arr = np.asarray(tok_pub_128)
    sel = _tok_to_f32_np(arr[:, 0:34, _GENBUTSU_COLS])
    hi = sel > 0.5
    return np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


@functools.lru_cache(maxsize=65536)
def _suit_can_all_melds_9(counts: tuple[int, ...]) -> bool:
    for i, ci in enumerate(counts):
        if ci == 0:
            continue
        if ci >= 3:
            nxt = counts[:i] + (ci - 3,) + counts[i + 1 :]
            if _suit_can_all_melds_9(nxt):
                return True
        if i <= 6 and counts[i + 1] > 0 and counts[i + 2] > 0:
            nxt = counts[:i] + (ci - 1, counts[i + 1] - 1, counts[i + 2] - 1) + counts[i + 3 :]
            if _suit_can_all_melds_9(nxt):
                return True
        return False
    return True


@functools.lru_cache(maxsize=65536)
def _suit_can_meld_9(counts: tuple[int, ...]) -> tuple[bool, bool]:
    rem = sum(counts) % 3
    if rem == 1:
        return False, False
    if rem == 0:
        return _suit_can_all_melds_9(counts), False
    for i, ci in enumerate(counts):
        if ci >= 2:
            nxt = counts[:i] + (ci - 2,) + counts[i + 1 :]
            if _suit_can_all_melds_9(nxt):
                return False, True
    return False, False


@functools.lru_cache(maxsize=65536)
def _suit_wait_mask_pair(counts: tuple[int, ...]) -> int:
    """9-bit wait mask for a suit with `sum % 3 == 1` to complete melds + 1 pair."""
    mask = 0
    for i in range(9):
        ci = counts[i]
        if ci >= 4:
            continue
        lo = 0 if i < 2 else i - 2
        hi = 8 if i > 6 else i + 2
        if not any(counts[j] > 0 for j in range(lo, hi + 1)):
            continue
        if _suit_can_meld_9(counts[:i] + (ci + 1,) + counts[i + 1 :])[1]:
            mask |= 1 << i
    return mask


@functools.lru_cache(maxsize=65536)
def _suit_wait_mask_meld(counts: tuple[int, ...]) -> int:
    """9-bit wait mask for a suit with `sum % 3 == 2` to complete all melds (0 pairs)."""
    mask = 0
    for i in range(9):
        ci = counts[i]
        if ci >= 4:
            continue
        lo = 0 if i < 2 else i - 2
        hi = 8 if i > 6 else i + 2
        if not any(counts[j] > 0 for j in range(lo, hi + 1)):
            continue
        if _suit_can_all_melds_9(counts[:i] + (ci + 1,) + counts[i + 1 :]):
            mask |= 1 << i
    return mask


@functools.lru_cache(maxsize=8192)
def _honors_status_7(counts: tuple[int, ...]) -> tuple[bool, bool]:
    """Return `(all_triplets, triplets_plus_pair)` for 7 honor counts."""
    pairs = 0
    for cf in counts:
        if cf == 2:
            pairs += 1
        elif cf not in (0, 3):
            return False, False
    return pairs == 0, pairs == 1


@functools.lru_cache(maxsize=8192)
def _honors_wait_mask_pair(counts: tuple[int, ...]) -> int:
    """7-bit wait mask for honors with `sum % 3 == 1` to complete triplets + 1 pair."""
    mask = 0
    for i in range(7):
        ci = counts[i]
        if ci == 0 or ci >= 4:
            continue
        if _honors_status_7(counts[:i] + (ci + 1,) + counts[i + 1 :])[1]:
            mask |= 1 << i
    return mask


@functools.lru_cache(maxsize=8192)
def _honors_wait_mask_meld(counts: tuple[int, ...]) -> int:
    """7-bit wait mask for honors with `sum % 3 == 2` to complete all triplets."""
    mask = 0
    for i in range(7):
        ci = counts[i]
        if ci == 0 or ci >= 4:
            continue
        if _honors_status_7(counts[:i] + (ci + 1,) + counts[i + 1 :])[0]:
            mask |= 1 << i
    return mask


def _hand_wait_mask_34(hand37: np.ndarray) -> int:
    """Exact 34-bit formal tenpai wait mask for a 37-face concealed hand (karaten-excluded)."""
    c = [int(hand37[f]) for f in range(34)]
    c[4] += int(hand37[34])
    c[13] += int(hand37[35])
    c[22] += int(hand37[36])
    g0 = tuple(c[0:9])
    g1 = tuple(c[9:18])
    g2 = tuple(c[18:27])
    g3 = tuple(c[27:34])
    s0, s1, s2, s3 = sum(g0), sum(g1), sum(g2), sum(g3)
    tot = s0 + s1 + s2 + s3
    if tot not in (1, 4, 7, 10, 13):
        return 0
    rems = (s0 % 3, s1 % 3, s2 % 3, s3 % 3)
    groups = (g0, g1, g2, g3)
    shifts = (0, 9, 18, 27)
    n1 = sum(1 for r in rems if r == 1)
    n2 = sum(1 for r in rems if r == 2)
    wmask = 0

    if n1 == 1 and n2 == 0:
        idx = rems.index(1)
        ok_others = True
        for gi in range(4):
            if gi == idx:
                continue
            if gi < 3:
                if not _suit_can_all_melds_9(groups[gi]):
                    ok_others = False
                    break
            elif not _honors_status_7(groups[3])[0]:
                ok_others = False
                break
        if ok_others:
            if idx < 3:
                wmask |= _suit_wait_mask_pair(groups[idx]) << shifts[idx]
            else:
                wmask |= _honors_wait_mask_pair(groups[3]) << 27
    elif n1 == 0 and n2 == 2:
        a = rems.index(2)
        b = rems.index(2, a + 1)
        ok_zeros = True
        for gi in range(4):
            if gi in (a, b):
                continue
            if gi < 3:
                if not _suit_can_all_melds_9(groups[gi]):
                    ok_zeros = False
                    break
            elif not _honors_status_7(groups[3])[0]:
                ok_zeros = False
                break
        if ok_zeros:
            pair_a = _suit_can_meld_9(groups[a])[1] if a < 3 else _honors_status_7(groups[3])[1]
            pair_b = _suit_can_meld_9(groups[b])[1] if b < 3 else _honors_status_7(groups[3])[1]
            if pair_a:
                wmask |= (
                    (_suit_wait_mask_meld(groups[b]) << shifts[b])
                    if b < 3
                    else (_honors_wait_mask_meld(groups[3]) << 27)
                )
            if pair_b:
                wmask |= (
                    (_suit_wait_mask_meld(groups[a]) << shifts[a])
                    if a < 3
                    else (_honors_wait_mask_meld(groups[3]) << 27)
                )

    if tot == 13:
        pairs = 0
        singles = 0
        single_f = -1
        for f, cf in enumerate(c):
            if cf == 2:
                pairs += 1
            elif cf == 1:
                singles += 1
                single_f = f
        if pairs == 6 and singles == 1:
            wmask |= 1 << single_f
        osum = sum(c[f] for f in _ORPHAN_FACES)
        if osum == 13:
            pres = 0
            miss = -1
            for f in _ORPHAN_FACES:
                if c[f] > 0:
                    pres += 1
                else:
                    miss = f
            if pres == 13:
                wmask |= _ORPHAN_BITS
            elif pres == 12:
                wmask |= 1 << miss
    return wmask


def _apply_riichi_checks_to_worlds(
    w_u8: np.ndarray,
    wv_u8: np.ndarray,
    ll_k: np.ndarray,
    riichi_mask: int,
    genbutsu_3x34: np.ndarray | None,
    *,
    check_tenpai: bool,
) -> None:
    """Validate Riichi tenpai (`world_valid`) and apply partial-furiten Residual Bayes penalty."""
    if riichi_mask == 0:
        return
    active_seats = tuple(z for z in range(3) if (riichi_mask >> z) & 1)
    gb_bits: list[int] | None = None
    if genbutsu_3x34 is not None:
        gb_arr = np.asarray(genbutsu_3x34, dtype=np.uint64)
        gb_bits = [int(np.sum(gb_arr[z] * _BIT_POWERS_34)) for z in range(3)]
    for kw in range(int(w_u8.shape[0])):
        if wv_u8[kw] == 0:
            continue
        for z in active_seats:
            wm = _hand_wait_mask_34(w_u8[kw, z])
            if check_tenpai and wm == 0:
                wv_u8[kw] = 0
                ll_k[kw] = 0.0
                break
            # P2-04: Riichi furiten triggers when ANY winning wait tile intersects genbutsu.
            if wm != 0 and gb_bits is not None and (wm & gb_bits[z]) != 0:
                ll_k[kw] += _FURITEN_RIICHI_LL_PENALTY


def _compute_b1_residual_bayes_ll(
    w_u8: np.ndarray,
    wv_u8: np.ndarray,
    b1_probs: np.ndarray | None,
    zone_sz: np.ndarray,
    *,
    def_count: int,
    def_temp: float,
    riichi_mask: int,
    genbutsu_3x34: np.ndarray | None,
) -> np.ndarray:
    """Balance-heuristic MIS + partial-furiten `log_lik_delta [K]` for Actor B1/B2 worlds."""
    k_w = int(w_u8.shape[0])
    ll = np.zeros((k_w,), dtype=np.float32)
    valid = wv_u8 > 0
    if not bool(np.any(valid)):
        return ll
    # P1-03: remove global +0.25*s_b1 double-counting and use exact balance-heuristic MIS
    # log(p / ((1-r)*p + r*q_def)) with log(Z_T / Z_1) = logmeanexp(-(1 - 1/T) * s_b1[main_v]).
    k_main = max(0, k_w - max(0, int(def_count)))
    if b1_probs is not None and def_count > 0 and 0 < k_main < k_w and def_temp > 1.0:
        rc = np.maximum(np.asarray(zone_sz, dtype=np.float32), 1.0)[:, None]
        log_b1 = np.log(np.maximum(np.asarray(b1_probs, dtype=np.float32) / rc, 1.0e-5))
        s_b1 = np.einsum("kzt,zt->k", w_u8.astype(np.float32), log_b1).astype(np.float64)
        main_v = valid.copy()
        main_v[k_main:] = False
        ref_v = main_v if bool(np.any(main_v)) else valid
        inv_gap = 1.0 - (1.0 / float(def_temp))
        u_ref = -inv_gap * s_b1[ref_v]
        u_max = float(np.max(u_ref))
        log_z_ratio = u_max + math.log(float(np.mean(np.exp(u_ref - u_max))))
        r_def = float(k_w - k_main) / float(k_w)
        log_q_over_p = -inv_gap * s_b1 - log_z_ratio
        ll += (-np.logaddexp(math.log(1.0 - r_def), math.log(r_def) + log_q_over_p)).astype(
            np.float32
        )
    _apply_riichi_checks_to_worlds(w_u8, wv_u8, ll, riichi_mask, genbutsu_3x34, check_tenpai=False)
    ll = np.where(wv_u8 > 0, np.clip(ll, -12.0, 12.0), 0.0).astype(np.float32)
    return ll


def _resolve_defensive_count(k_worlds: int, frac: float) -> int:
    """Resolve defensive world count snapped to `% 4` (for `K >= 8, K % 4 == 0`) for Pallas `% 32` alignment."""
    k_w = int(k_worlds)
    f = float(frac)
    if k_w < 2 or f <= 0.0:
        return 0
    raw = max(0, min(k_w - 1, round(k_w * f)))
    if raw <= 0:
        return 0
    if k_w >= 8 and (k_w % 4) == 0:
        snapped = round((k_w * f) / 4.0) * 4
        return max(4, min(k_w - 4, snapped))
    if k_w >= 4 and (k_w % 2) == 0 and raw >= 2:
        snapped = round((k_w * f) / 2.0) * 2
        return max(2, min(k_w - 2, snapped))
    return raw


def _resolve_vgrp_ckpt_path(vgrp_ckpt: str) -> str:
    """Resolve explicit `--vgrp-ckpt` or auto-detect `v7/v7.2/assets/vgrp_h3grp2.bin` (never v71)."""
    explicit = str(vgrp_ckpt or "").strip()
    if explicit:
        return explicit
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        Path("v7/v7.2/assets/vgrp_h3grp2.bin"),
        repo_root / "v7" / "v7.2" / "assets" / "vgrp_h3grp2.bin",
    ):
        if cand.is_file():
            return str(cand)
    return ""


def _stage0_flags_and_hard_mask_np(
    actor_logits: np.ndarray,
    legal_counts: np.ndarray,
    desc_bk: np.ndarray,
    tok_pub_128: np.ndarray,
    *,
    margin_thr: float,
    call_prob_lo: float = 0.05,
    call_prob_hi: float = 0.95,
    opp_riichi_pmax_thr: float = 0.96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy Stage-0 public turn flags + VoI hard mask (0 TPU launches, bit-exact with search_opd_tpu)."""
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_CHI,
        KIND_DISCARD,
        KIND_KAKAN,
        KIND_RIICHI_DISCARD,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_CERT_TOP,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_COL_STILL_4TH_ENDS,
        TOK_MATCH_COL_WEST_CONT,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RIICHI,
    )

    lg = np.asarray(actor_logits, dtype=np.float32)
    lc = np.asarray(legal_counts, dtype=np.int32)
    desc = np.asarray(desc_bk, dtype=np.int8)
    bsz, k_max = int(lg.shape[0]), int(lg.shape[-1])
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    if bsz == 0:
        z_b = np.zeros((0,), dtype=np.bool_)
        z_bk = np.zeros((0, k_max), dtype=np.bool_)
        return z_b, z_bk, z_bk, z_b, z_b, valid

    kind = desc[:, :, DESC_COL_KIND].astype(np.int32)
    face = desc[:, :, DESC_COL_PRIMARY_FACE].astype(np.int32)
    red = desc[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
    decl_rii = desc[:, :, DESC_COL_DECLARE_RIICHI].astype(np.int32)

    neg_inf = np.float32(-1.0e30)
    masked = np.where(valid, lg, neg_inf)
    rows = np.arange(bsz, dtype=np.int32)
    top1_idx = np.argmax(masked, axis=-1).astype(np.int32)
    top1_val = masked[rows, top1_idx]
    k1 = kind[rows, top1_idx][:, None]
    f1 = face[rows, top1_idx][:, None]
    r1 = red[rows, top1_idx][:, None]
    opp_discard_kind = ((kind == KIND_DISCARD) & (k1 == KIND_TSUMOGIRI)) | (
        (kind == KIND_TSUMOGIRI) & (k1 == KIND_DISCARD)
    )
    twin_of_top1 = valid & opp_discard_kind & (face == f1) & (red == r1) & (face >= 0)
    is_top1 = np.arange(k_max, dtype=np.int32)[None, :] == top1_idx[:, None]
    distinct_other = valid & (~is_top1) & (~twin_of_top1)
    has_distinct = np.any(distinct_other, axis=-1)
    best_distinct = np.max(np.where(distinct_other, lg, neg_inf), axis=-1)
    close_margin = has_distinct & ((top1_val - best_distinct) < np.float32(margin_thr))

    mx = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(np.maximum(masked - mx, np.float32(-80.0))), np.float32(0.0))
    se = np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(1.0e-30))
    ok = valid & np.any(valid, axis=-1, keepdims=True)
    probs = np.where(ok, ex / se, np.float32(0.0))
    p_top1_eff = np.sum(np.where(is_top1 | twin_of_top1, probs, np.float32(0.0)), axis=-1)

    tok_arr = np.asarray(tok_pub_128)
    match_cols = _tok_to_f32_np(
        tok_arr[
            :,
            TOK_MATCH_ROW,
            (
                TOK_MATCH_COL_WEST_CONT,
                TOK_MATCH_COL_OPP_RIICHI_ANY,
                TOK_MATCH_COL_OORASU,
                TOK_MATCH_COL_CERT_BOTTOM,
                TOK_MATCH_COL_CERT_TOP,
                TOK_MATCH_COL_STILL_4TH_ENDS,
            ),
        ]
    )
    opp_rii_col = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI])

    is_rii = (lc >= 2) & np.any(valid & ((kind == KIND_RIICHI_DISCARD) | (decl_rii > 0)), axis=-1)
    has_meld = (lc >= 2) & np.any(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), axis=-1)
    is_opp_rii = (match_cols[:, 1] > 0.5) | np.any(opp_rii_col > 0.5, axis=-1)
    is_oorasu = (match_cols[:, 2] > 0.5) | (match_cols[:, 0] > 0.5)
    # P1-06: suppress 4th-locking wins for BOTH Tsumo (col 114) AND Ron (col 116).
    is_cb_tsumo = match_cols[:, 3] > 0.5
    is_cb_ron = match_cols[:, 5] > 0.5
    cb_mask = (
        valid
        & (lc[:, None] >= 2)
        & (
            ((kind == KIND_TSUMO) & is_cb_tsumo[:, None])
            | ((kind == KIND_RON) & is_cb_ron[:, None])
        )
    )
    is_ct = match_cols[:, 4] > 0.5
    ct_mask = valid & ((kind == KIND_RON) | (kind == KIND_TSUMO)) & is_ct[:, None]

    p_call = np.sum(
        np.where(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), probs, np.float32(0.0)),
        axis=-1,
    )
    contested_call = has_meld & (p_call >= call_prob_lo) & (p_call <= call_prob_hi)
    opp_rii_hard = is_opp_rii & (p_top1_eff < opp_riichi_pmax_thr)
    hard = (lc >= 2) & (close_margin | is_rii | contested_call | opp_rii_hard | is_oorasu)
    return hard, cb_mask, ct_mask, is_rii, is_oorasu, valid


def _pad_to_gwave(arr: np.ndarray, g_target: int) -> np.ndarray:
    """Pad axis-0 of `arr` up to exact static `g_target` by repeating row 0."""
    n_cur = int(arr.shape[0])
    if n_cur >= g_target:
        return np.ascontiguousarray(arr[:g_target])
    tail = np.repeat(arr[:1], g_target - n_cur, axis=0)
    return np.ascontiguousarray(np.concatenate([arr, tail], axis=0))


def _device_put_tuple(items: tuple[Any, ...], sharding: Any) -> tuple[Any, ...]:
    import jax

    if sharding is not None:
        return jax.device_put(items, sharding)
    return jax.device_put(items)


def _prefetch_d2h(arr: Any) -> None:
    """Kick off non-blocking D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


def _flat_slice_start(slices: dict[str, Any], key: str) -> int:
    v = slices[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _resolve_s2_buckets(max_s2_cap: int) -> tuple[int, ...]:
    """Static Stage-2 batch buckets `(512, 1024, 2048)` bounded by `<= max_s2_cap`."""
    cap = max(1, int(max_s2_cap))
    b = [x for x in (512, 1024, 2048) if x <= cap]
    if cap not in b:
        b.append(cap)
    return tuple(sorted(set(b)))


def _pick_s2_bucket(n_lanes: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n_lanes <= b:
            return b
    return buckets[-1]


def _plan_s2_subwaves(
    g_cnt: int,
    lanes_per_root: int,
    s2_cap: int,
    buckets: tuple[int, ...],
) -> list[tuple[np.ndarray, int]]:
    """Plan balanced `(sub_idx, bucket)` sub-waves for 2-slot ping-pong execution."""
    if g_cnt <= 0:
        return []
    lpr = max(1, int(lanes_per_root))
    g_wave = max(1, int(s2_cap) // lpr)
    raw_chunks: list[np.ndarray] = [
        np.arange(off, min(g_cnt, off + g_wave), dtype=np.int32) for off in range(0, g_cnt, g_wave)
    ]

    def _maybe_split_pair(arr: np.ndarray) -> list[tuple[np.ndarray, int]]:
        gs = int(arr.size)
        b_single = _pick_s2_bucket(gs * lpr, buckets)
        if gs >= 2 and s2_cap >= 1024:
            mid = (gs + 1) // 2
            b_hi = _pick_s2_bucket(mid * lpr, buckets)
            b_lo = _pick_s2_bucket((gs - mid) * lpr, buckets)
            if (b_hi + b_lo) <= b_single:
                return [(arr[:mid], b_hi), (arr[mid:], b_lo)]
        return [(arr, b_single)]

    planned: list[tuple[np.ndarray, int]] = []
    i = 0
    n_raw = len(raw_chunks)
    while i < n_raw:
        if i + 1 < n_raw:
            a, b = raw_chunks[i], raw_chunks[i + 1]
            b_a = _pick_s2_bucket(int(a.size) * lpr, buckets)
            b_b = _pick_s2_bucket(int(b.size) * lpr, buckets)
            if b_b < b_a and int(a.size) >= 2 and s2_cap >= 1024:
                split_a = _maybe_split_pair(a)
                if len(split_a) == 2:
                    planned.extend(split_a)
                    planned.extend(_maybe_split_pair(b))
                    i += 2
                    continue
            planned.append((a, b_a))
            planned.append((b, b_b))
            i += 2
        else:
            planned.extend(_maybe_split_pair(raw_chunks[i]))
            i += 1
    return planned


def _unpack_encoded_b39(enc: Any, b_sz: int) -> Any:
    """Unpack 3-game tiled `enc_sb [n_sb, 128, W]` into `[b_sz, 39, W]` in 1 fused pass."""
    import jax.numpy as jnp

    if enc.shape[1] != 39:
        n_use = (b_sz + 2) // 3
        e = enc[:n_use]
        out = jnp.stack([e[:, 0:39, :], e[:, 39:78, :], e[:, 78:117, :]], axis=1).reshape(
            n_use * 3, 39, enc.shape[-1]
        )
        return out if n_use * 3 == b_sz else out[:b_sz]
    return enc


def _make_rollout_packer(model_cfg: Any, kernel_ops: dict[str, Any]) -> Any | None:
    """Build reusable `rollout_mega_6l.pack_weights` JIT when Tier-1.5/2 rollout is active."""
    import jax

    mega = kernel_ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and model_cfg.depth == 6
        and model_cfg.rec_loops == 1
        and model_cfg.enable_attn_res
        and model_cfg.enable_graph_bias
        and model_cfg.heads % 2 == 0
        and model_cfg.width == model_cfg.heads * 64
    )
    if not can_pack:
        return None
    return jax.jit(lambda p: mega.pack_weights(p, model_cfg))


@functools.lru_cache(maxsize=1)
def _get_search_jits() -> tuple[Any, Any, Any, Any]:
    """Lazily compile & cache static-shape TPU JITs for gather, Stage-1 post, and Stage-2 post."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.search_opd_tpu import (
        compute_ess_bayes_weights,
        compute_purified_search_target,
        purify_hard_topk_support,
        select_stage2_escalation,
    )

    @jax.jit
    def _gather_enc_jit(enc_all: jax.Array, w_ids: jax.Array) -> jax.Array:
        return enc_all[w_ids]

    @jax.jit
    def _gather_enc_and_b2w_jit(
        enc_all: jax.Array, b2w_all: jax.Array, w_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return enc_all[w_ids], b2w_all[w_ids]

    @functools.partial(
        jax.jit,
        static_argnames=(
            "target_ess_ratio",
            "tau",
            "oorasu_tau",
            "margin_delta",
            "beta_mag",
            "do_stage2_esc",
            "obscuro_k",
            "obscuro_min_p",
        ),
    )
    def _stage1_post_jit(
        q_priv: jax.Array,
        log_lik_delta: jax.Array,
        world_valid: jax.Array,
        lg_w: jax.Array,
        lc_w: jax.Array,
        desc_w: jax.Array,
        cb_w: jax.Array,
        ct_w: jax.Array,
        rii_w: jax.Array,
        oo_w: jax.Array,
        *,
        target_ess_ratio: float,
        tau: float,
        oorasu_tau: float,
        margin_delta: float,
        beta_mag: float,
        do_stage2_esc: bool,
        obscuro_k: int,
        obscuro_min_p: float,
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        q_priv_f = q_priv.astype(jnp.float32)
        w_norm, ess_j, vfrac_j = compute_ess_bayes_weights(
            log_lik_delta.astype(jnp.float32),
            world_valid,
            target_ess_ratio,
        )
        q_bar_0 = jnp.einsum("gk,gka->ga", w_norm, q_priv_f)
        tau_w = jnp.where(oo_w, jnp.float32(oorasu_tau), jnp.float32(tau))
        if do_stage2_esc:
            esc_w = select_stage2_escalation(
                lg_w, q_bar_0, lc_w, rii_w, oo_w, tau, margin_delta, desc_bk=desc_w
            )
        else:
            esc_w = jnp.zeros((lg_w.shape[0],), dtype=jnp.bool_)
        s1 = compute_purified_search_target(
            lg_w,
            lc_w,
            q_priv_f,
            w_norm,
            ess_j,
            vfrac_j,
            cert_bottom_mask=cb_w,
            cert_top_mask=ct_w,
            tau_opd=tau_w,
            beta_eq=beta_mag,
            c_q=1.0,
        )
        if obscuro_k > 0:
            sig_s1 = purify_hard_topk_support(
                s1.sigma_star, s1.q_completed, lc_w, top_k=obscuro_k, min_prob=obscuro_min_p
            )
            v_w = jnp.arange(sig_s1.shape[-1], dtype=jnp.int32)[None, :] < lc_w[:, None]
            best_w = jnp.argmax(jnp.where(v_w, sig_s1, jnp.float32(-1.0)), axis=-1).astype(
                jnp.int32
            )
            ov_w = s1.override_mask.astype(jnp.bool_)
        else:
            best_w = s1.best_idx.astype(jnp.int32)
            ov_w = s1.override_mask.astype(jnp.bool_)
        host_bundle = (
            best_w,
            ov_w,
            esc_w.astype(jnp.bool_),
            s1.delta_jensen.astype(jnp.float32),
            s1.gamma_purif.astype(jnp.float32),
            ess_j.astype(jnp.float32),
            q_bar_0.astype(jnp.float32),
        )
        dev_state = (w_norm, ess_j, vfrac_j, tau_w)
        return host_bundle, dev_state

    @functools.partial(
        jax.jit,
        static_argnames=("beta_mag", "obscuro_k", "obscuro_min_p", "stage2_rollout_blend"),
    )
    def _stage2_post_jit(
        esc_pad: jax.Array,
        lg_w: jax.Array,
        lc_w: jax.Array,
        q_priv: jax.Array,
        w_norm: jax.Array,
        ess_j: jax.Array,
        vfrac_j: jax.Array,
        cb_w: jax.Array,
        ct_w: jax.Array,
        tau_w: jax.Array,
        sl_m_pad: jax.Array,
        u_leaf_pad: jax.Array,
        ct_raw_pad: jax.Array | None,
        q1_raw_pad: jax.Array | None,
        *,
        beta_mag: float,
        obscuro_k: int,
        obscuro_min_p: float,
        stage2_rollout_blend: float = 1.0,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        lg_s2 = lg_w[esc_pad]
        lc_s2 = lc_w[esc_pad]
        q_priv_s2 = q_priv.astype(jnp.float32)[esc_pad]
        w_norm_s2 = w_norm[esc_pad]
        ess_s2 = ess_j[esc_pad]
        vfrac_s2 = vfrac_j[esc_pad]
        cb_s2 = cb_w[esc_pad]
        ct_s2 = ct_w[esc_pad] if ct_raw_pad is None else (ct_w[esc_pad] | ct_raw_pad)
        tau_s2 = tau_w[esc_pad]
        s2 = compute_purified_search_target(
            lg_s2,
            lc_s2,
            q_priv_s2,
            w_norm_s2,
            ess_s2,
            vfrac_s2,
            shortlist_mask=sl_m_pad,
            u_leaf=u_leaf_pad,
            q_1ply=q1_raw_pad,
            cert_bottom_mask=cb_s2,
            cert_top_mask=ct_s2,
            tau_opd=tau_s2,
            beta_eq=beta_mag,
            c_q=1.0,
            stage2_rollout_blend=stage2_rollout_blend,
        )
        if obscuro_k > 0:
            sig_s2 = purify_hard_topk_support(
                s2.sigma_star, s2.q_completed, lc_s2, top_k=obscuro_k, min_prob=obscuro_min_p
            )
            v_s2 = jnp.arange(sig_s2.shape[-1], dtype=jnp.int32)[None, :] < lc_s2[:, None]
            best_s2 = jnp.argmax(jnp.where(v_s2, sig_s2, jnp.float32(-1.0)), axis=-1).astype(
                jnp.int32
            )
            ov_s2 = s2.override_mask.astype(jnp.bool_)
        else:
            best_s2 = s2.best_idx.astype(jnp.int32)
            ov_s2 = s2.override_mask.astype(jnp.bool_)
        return (
            best_s2,
            ov_s2,
            s2.delta_jensen.astype(jnp.float32),
            s2.gamma_purif.astype(jnp.float32),
        )

    return _gather_enc_jit, _gather_enc_and_b2w_jit, _stage1_post_jit, _stage2_post_jit


_OPP_TYPE_TO_EXT: dict[str, str] = {
    "mortal0308": "mortal0308",
    "epsilon760": "epsilon760",
    "hydra711": "v71",
    "v71": "v71",
    "v72": "v72",
}


@dataclass(frozen=True)
class SearchEvalConfig:
    """Configuration for Design-C 2-stage mega-batched TPU search evaluation."""

    search_mode: SearchMode = "design_c_2stage"
    cand_ckpt: str = ""
    cand_arch: str = "14m"
    privq_ckpt: str = ""
    privq_arch: str = ""
    bnet_ckpt: str = ""
    vgrp_ckpt: str = ""
    opp_type: str = "mortal0308"
    opp_ckpt: str = ""
    opp_arch: str = "14m"
    opp_prec: str = "auto"
    opp_fp32: bool = False
    tables_dir: str = "mahcu/assets"
    games: int = 8192
    cohort_batch: int = 1024
    seed: int = 91000
    bidirectional: bool = True
    indep_dir_seeds: bool = True
    use_aivat: bool = True
    utility_mode: str = "arena"
    uma_lambda: float = 8.5
    k_worlds: int = 32
    shortlist_m: int = 4
    rollout_depth: int = 6
    wave_size: int = 512
    tau: float = 0.03
    oorasu_tau: float = 0.015
    beta_mag: float = 0.002
    margin_thr: float = 1.40
    margin_delta: float = 0.035
    stage2_rollout_blend: float = 1.0
    target_ess_ratio: float = 0.45
    opd_defensive_anchor_frac: float = 0.15
    apply_cert_bottom_0ply: bool = True
    obscuro_topk: int = 0
    obscuro_min_prob: float = 0.05
    kernel_backend: str = "tier2"
    num_threads: int = 0
    max_ticks: int = 0
    json_out: str = ""
    dump_replays_out: str = ""
    dump_replays_games: int = 0
    profile_xprof_dir: str = ""

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> SearchEvalConfig:
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)})

    def ext_opp_type(self) -> str:
        key = str(self.opp_type).strip().lower()
        if key not in _OPP_TYPE_TO_EXT:
            raise ValueError(f"Unsupported opp_type={self.opp_type!r}")
        return _OPP_TYPE_TO_EXT[key]

    def resolved_privq_arch(self) -> str:
        return str(self.privq_arch).strip() or str(self.cand_arch)

    def validate(self) -> None:
        if self.search_mode not in ("0ply", "stage1_privq", "design_c_2stage"):
            raise ValueError(f"Unsupported search_mode={self.search_mode!r}")
        if not self.cand_ckpt or (self.search_mode != "0ply" and not self.privq_ckpt):
            raise ValueError("--cand-ckpt (and --privq-ckpt when searching) required")
        self.ext_opp_type()
        if int(self.games) <= 0 or int(self.k_worlds) <= 0:
            raise ValueError("games and k_worlds must be positive")
        if int(self.wave_size) < int(self.k_worlds) or (int(self.wave_size) % int(self.k_worlds)):
            raise ValueError(f"wave_size={self.wave_size} must be divisible by {self.k_worlds}")
        if not (1 <= int(self.shortlist_m) <= 32) or int(self.rollout_depth) < 0:
            raise ValueError("shortlist_m must be in 1..32 and rollout_depth >= 0")
        if float(self.tau) < 0.0 or float(self.beta_mag) < 0.0:
            raise ValueError("tau and beta_mag must be non-negative")
        if not (0.0 < float(self.stage2_rollout_blend) <= 1.0):
            raise ValueError("stage2_rollout_blend must be in (0.0, 1.0]")
        if not (0.0 <= float(self.opd_defensive_anchor_frac) < 1.0):
            raise ValueError("opd_defensive_anchor_frac must be in [0.0, 1.0)")
        if int(self.obscuro_topk) < 0 or not (0.0 <= float(self.obscuro_min_prob) <= 1.0):
            raise ValueError("obscuro_topk must be >= 0 and obscuro_min_prob in [0.0, 1.0]")
        if int(self.dump_replays_games) < 0:
            raise ValueError("dump_replays_games must be >= 0 (0=disabled)")


@dataclass
class SearchTelemetryAccumulator:
    """Running P1-25 telemetry accumulator for Design-C 2-stage TPU search."""

    decision_turns: int = 0
    hard_turns: int = 0
    tier1_resolved_turns: int = 0
    stage2_turns: int = 0
    searched_turns: int = 0
    search_overrides: int = 0
    riichi_invalid_worlds: int = 0
    total_worlds_sampled: int = 0
    agari_cert_applied: int = 0
    bayes_ess_ratio_sum: float = 0.0
    jensen_gap_sum: float = 0.0
    purif_gamma_sum: float = 0.0

    def record_stage0(self, *, lc_ge2_count: int, hard_count: int, cert_count: int = 0) -> None:
        self.decision_turns += int(lc_ge2_count)
        self.hard_turns += int(hard_count)
        self.agari_cert_applied += int(cert_count)

    def record_search_batch(self, **counts: float) -> None:
        for attr, key in (
            ("searched_turns", "n_searched"),
            ("tier1_resolved_turns", "n_tier1_resolved"),
            ("stage2_turns", "n_stage2"),
            ("search_overrides", "n_overrides"),
            ("riichi_invalid_worlds", "n_riichi_invalid"),
            ("total_worlds_sampled", "n_worlds_total"),
            ("agari_cert_applied", "n_cert_applied"),
        ):
            setattr(self, attr, getattr(self, attr) + int(counts.get(key, 0)))
        self.bayes_ess_ratio_sum += float(counts["ess_ratio_sum"])
        self.jensen_gap_sum += float(counts["jensen_gap_sum"])
        self.purif_gamma_sum += float(counts["purif_gamma_sum"])

    def to_dict(self) -> dict[str, Any]:
        """Emit all mandatory P1-25 search telemetry fields for ClearML/JSON logging."""
        n_s, w_tot = float(self.searched_turns), float(self.total_worlds_sampled)
        d_t, h_t = float(self.decision_turns), float(self.hard_turns)
        return {
            "riichi_invalid_worlds": int(self.riichi_invalid_worlds),
            "riichi_invalid_world_rate": self.riichi_invalid_worlds / w_tot if w_tot > 0 else 0.0,
            "agari_cert_applied": int(self.agari_cert_applied),
            "bayes_ess_ratio": self.bayes_ess_ratio_sum / n_s if n_s > 0.0 else 1.0,
            "jensen_gap": self.jensen_gap_sum / n_s if n_s > 0.0 else 0.0,
            "hard_turn_rate": h_t / d_t if d_t > 0 else 0.0,
            "tier1_resolve_rate": self.tier1_resolved_turns / h_t if h_t > 0 else 1.0,
            "search_override_rate": self.search_overrides / n_s if n_s > 0.0 else 0.0,
            "search_purif_gamma": self.purif_gamma_sum / n_s if n_s > 0.0 else 1.0,
            "search_decision_turns": int(self.decision_turns),
            "search_hard_turns": int(self.hard_turns),
            "search_tier1_resolved_turns": int(self.tier1_resolved_turns),
            "search_stage2_turns": int(self.stage2_turns),
            "search_total_worlds_sampled": int(self.total_worlds_sampled),
        }


@runtime_checkable
class BeliefSearchPool(Protocol):
    """Host belief sampling & Stage-2 paired-CRN rollout pool contract."""

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]: ...

    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]: ...


class DesignCSearchCoordinator:
    """Mega-batched 2-stage TPU search coordinator wiring Stages 0, 1, and 2."""

    def __init__(
        self,
        cfg: SearchEvalConfig,
        *,
        actor_forward_fn: Callable[..., dict[str, Any]],
        stage1_privq_fn: Callable[..., Any] | None = None,
        privq_params: Any = None,
        search_pool: BeliefSearchPool | None = None,
        vgrp_oracle: Any | None = None,
        sharding: Any = None,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.actor_forward_fn = actor_forward_fn
        self.stage1_privq_fn = stage1_privq_fn
        self.privq_params = privq_params
        self.search_pool = search_pool
        self.vgrp_oracle = vgrp_oracle
        self.sharding = sharding
        self.telemetry = SearchTelemetryAccumulator()
        self.record_debug_meta: bool = False
        self.last_batch_debug: dict[str, np.ndarray] | None = None

    def pop_last_batch_debug(self) -> dict[str, np.ndarray] | None:
        meta = self.last_batch_debug
        self.last_batch_debug = None
        return meta

    def _build_shortlist_mask(
        self,
        lg_arr: np.ndarray,
        q0: np.ndarray,
        lcs: np.ndarray,
        cb: np.ndarray,
        *,
        desc_arr: np.ndarray | None = None,
        deal_in_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select top-`m` Stage-2 shortlist per root (prior_best + defensive anchor + top Q)."""
        g_sz, k_max = int(q0.shape[0]), int(q0.shape[1])
        mask = np.zeros((g_sz, k_max), dtype=np.bool_)
        if g_sz == 0:
            return mask
        m, tau = int(self.cfg.shortlist_m), np.float32(self.cfg.tau)
        def_frac = float(self.cfg.opd_defensive_anchor_frac)

        lcs_i = np.asarray(lcs, dtype=np.int32)
        cb_b = np.asarray(cb, dtype=np.bool_)
        valid = np.arange(k_max, dtype=np.int32)[None, :] < lcs_i[:, None]
        has_non_cb = np.any(valid & (~cb_b), axis=-1, keepdims=True)
        ok = np.where(has_non_cb, valid & (~cb_b), valid)
        has_any = lcs_i > 0
        cap = np.minimum(m, np.sum(ok, axis=-1))

        neg_inf = np.float32(-1.0e30)
        lg = np.where(ok, np.asarray(lg_arr, dtype=np.float32), neg_inf)
        mx = np.max(lg, axis=-1, keepdims=True)
        ex = np.where(ok, np.exp(np.maximum(lg - mx, np.float32(-80.0))), np.float32(0.0))
        se = np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(1.0e-30))
        log_pi = lg - (mx + np.log(se))
        score = np.where(ok, np.asarray(q0, dtype=np.float32) + tau * log_pi, neg_inf)

        rows = np.arange(g_sz, dtype=np.int32)
        prior_best = np.argmax(lg, axis=-1)
        mask[rows[has_any], prior_best[has_any]] = True

        if def_frac > 0.0 and m >= 2 and desc_arr is not None and deal_in_prob is not None:
            di_arr = np.asarray(deal_in_prob, dtype=np.float32)
            row_def_on = has_any & (cap >= 2) & (np.max(di_arr, axis=-1) > np.float32(0.02))
            if bool(np.any(row_def_on)):
                kind = np.asarray(desc_arr[:, :, _DESC_COL_KIND], dtype=np.int32)
                face = np.asarray(desc_arr[:, :, _DESC_COL_PRIMARY_FACE], dtype=np.int32)
                is_disc = (
                    ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                    & (face >= 0)
                    & (face < 34)
                )
                def_cand = ok & (~mask) & is_disc & row_def_on[:, None]
                safe_face = np.where(is_disc, face, 0)
                cand_di = di_arr[rows[:, None], safe_face]
                pos_inf = np.float32(1.0e30)
                key_di = np.where(def_cand, cand_di, pos_inf)
                key_ns = np.where(def_cand, -score, pos_inf)
                ord1 = np.argsort(key_ns, axis=-1, kind="stable")
                di_by_ord1 = np.take_along_axis(key_di, ord1, axis=-1)
                ord2 = np.argsort(di_by_ord1, axis=-1, kind="stable")
                def_order = np.take_along_axis(ord1, ord2, axis=-1)
                def_slots_base = max(1, round(m * def_frac))
                def_slots = np.where(row_def_on, np.minimum(cap - 1, def_slots_base), 0)
                n_take_def = np.minimum(def_slots, np.sum(def_cand, axis=-1))
                max_def = int(np.max(n_take_def))
                if max_def > 0:
                    top_def = def_order[:, :max_def]
                    take_m = np.arange(max_def, dtype=np.int32)[None, :] < n_take_def[:, None]
                    r_idx, c_idx = np.nonzero(take_m)
                    mask[r_idx, top_def[r_idx, c_idx]] = True

        rem_cand = ok & (~mask)
        rem_need = np.maximum(0, cap - np.sum(mask, axis=-1))
        max_rem = int(np.max(rem_need))
        if max_rem > 0:
            rem_key = np.where(rem_cand, -score, np.float32(1.0e30))
            rem_order = np.argsort(rem_key, axis=-1, kind="stable")[:, :max_rem]
            n_take_rem = np.minimum(rem_need, np.sum(rem_cand, axis=-1))
            take_r = np.arange(max_rem, dtype=np.int32)[None, :] < n_take_rem[:, None]
            r_idx, c_idx = np.nonzero(take_r)
            mask[r_idx, rem_order[r_idx, c_idx]] = True
        return mask

    def select_actions(
        self,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        game_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select Hero action indices `[B]` int32 across Stage 0 -> Stage 1 -> Stage 2."""
        import jax

        bsz = int(tok_pub_128.shape[0])
        g_idx = (
            np.arange(bsz, dtype=np.int32)
            if game_indices is None
            else np.asarray(game_indices, dtype=np.int32)
        )
        a_out = self.actor_forward_fn(tok_pub_128, events_u32, event_lens, desc_bk, legal_counts)
        raw_logits = a_out["action_logits"]
        lg_np = np.asarray(
            jax.device_get(raw_logits) if isinstance(raw_logits, jax.Array) else raw_logits,
            dtype=np.float32,
        )
        lc_np = np.asarray(legal_counts, dtype=np.int32)
        desc_np = np.asarray(desc_bk, dtype=np.int8)

        hard_np, cb_np, ct_np, rii_np, oo_np, valid_np = _stage0_flags_and_hard_mask_np(
            lg_np,
            lc_np,
            desc_np,
            tok_pub_128,
            margin_thr=float(self.cfg.margin_thr),
        )
        raw_prior = np.argmax(np.where(valid_np, lg_np, np.float32(-1.0e30)), axis=-1).astype(
            np.int32
        )
        safe_ok = np.where(
            np.any(valid_np & (~cb_np), axis=-1, keepdims=True), valid_np & (~cb_np), valid_np
        )
        safe_prior = np.argmax(np.where(safe_ok, lg_np, np.float32(-1.0e30)), axis=-1).astype(
            np.int32
        )
        has_ct = np.any(ct_np, axis=-1)
        ct_act = np.argmax(ct_np.astype(np.int32), axis=-1).astype(np.int32)
        chosen = np.where(has_ct, ct_act, safe_prior).astype(np.int32)

        if self.cfg.search_mode == "0ply":
            if not self.cfg.apply_cert_bottom_0ply:
                self.telemetry.record_stage0(
                    lc_ge2_count=int(np.sum(lc_np >= 2)), hard_count=0, cert_count=0
                )
                if self.record_debug_meta:
                    self.last_batch_debug = {
                        "logits": lg_np,
                        "base_action": raw_prior,
                        "search_action": raw_prior,
                        "hard_turn": np.zeros((bsz,), dtype=np.bool_),
                        "stage2_used": np.zeros((bsz,), dtype=np.bool_),
                    }
                return raw_prior
            cert_fired = (np.any(cb_np, axis=-1) | has_ct) & (chosen != raw_prior)
            self.telemetry.record_stage0(
                lc_ge2_count=int(np.sum(lc_np >= 2)),
                hard_count=0,
                cert_count=int(np.sum(cert_fired)),
            )
            if self.record_debug_meta:
                self.last_batch_debug = {
                    "logits": lg_np,
                    "base_action": raw_prior,
                    "search_action": chosen,
                    "hard_turn": np.zeros((bsz,), dtype=np.bool_),
                    "stage2_used": np.zeros((bsz,), dtype=np.bool_),
                }
            return chosen

        if self.stage1_privq_fn is None or self.search_pool is None:
            raise RuntimeError(
                f"search_mode={self.cfg.search_mode!r} requires stage1_privq_fn and search_pool"
            )

        hard_ids = np.flatnonzero(hard_np)
        self.telemetry.record_stage0(
            lc_ge2_count=int(np.sum(lc_np >= 2)),
            hard_count=int(hard_ids.size),
            cert_count=int(np.sum((~hard_np) & (np.any(cb_np, axis=-1) | has_ct))),
        )
        if hard_ids.size == 0:
            if self.record_debug_meta:
                self.last_batch_debug = {
                    "logits": lg_np,
                    "base_action": raw_prior,
                    "search_action": chosen,
                    "hard_turn": hard_np,
                    "stage2_used": np.zeros((bsz,), dtype=np.bool_),
                }
            return chosen

        stage2_used_np = np.zeros((bsz,), dtype=np.bool_) if self.record_debug_meta else None
        gather_enc_jit, gather_enc_b2w_jit, stage1_post_jit, stage2_post_jit = _get_search_jits()

        k_w = int(self.cfg.k_worlds)
        g_wave = max(1, int(self.cfg.wave_size) // k_w)
        def_count = _resolve_defensive_count(k_w, float(self.cfg.opd_defensive_anchor_frac))
        obscuro_k = int(self.cfg.obscuro_topk)
        obscuro_min_p = float(self.cfg.obscuro_min_prob)
        do_stage2_esc = (
            self.cfg.search_mode == "design_c_2stage" and int(self.cfg.rollout_depth) > 0
        )
        need_dealin = do_stage2_esc and float(self.cfg.opd_defensive_anchor_frac) > 0.0

        enc_all = a_out.get("encoded")
        b2w_logits_all = a_out.get("b2_wait_logits")
        b1_all = a_out.get("b1_probs")
        b2w_probs_all = a_out.get("b2_wait_probs")
        b2d_all = a_out.get("b2_danger_logits")

        enc_on_dev = isinstance(enc_all, jax.Array)
        b2w_l_on_dev = enc_on_dev and isinstance(b2w_logits_all, jax.Array)

        host_fetch_keys: list[str] = []
        host_fetch_vals: list[Any] = []
        for k_name, v_obj in (
            ("b1_probs", b1_all),
            ("b2_wait_logits", None if b2w_l_on_dev else b2w_logits_all),
            ("b2_wait_probs", b2w_probs_all),
            ("b2_danger_logits", b2d_all),
        ):
            if isinstance(v_obj, jax.Array):
                host_fetch_keys.append(k_name)
                host_fetch_vals.append(v_obj)
        fetched_host: dict[str, np.ndarray] = {}
        if host_fetch_vals:
            got_host = jax.device_get(tuple(host_fetch_vals))
            for k_name, arr_h in zip(host_fetch_keys, got_host):
                fetched_host[k_name] = np.asarray(arr_h)

        def _host_opt(k_name: str, raw_v: Any) -> np.ndarray | None:
            if k_name in fetched_host:
                return fetched_host[k_name]
            return None if raw_v is None else np.asarray(raw_v)

        b1_np = _host_opt("b1_probs", b1_all)
        b2w_l_np = None if b2w_l_on_dev else _host_opt("b2_wait_logits", b2w_logits_all)
        b2w_p_np = _host_opt("b2_wait_probs", b2w_probs_all)
        b2d_np = _host_opt("b2_danger_logits", b2d_all)

        for start in range(0, int(hard_ids.size), g_wave):
            chunk = hard_ids[start : start + g_wave]
            n_real = int(chunk.size)
            w_ids = (
                np.concatenate([chunk, np.repeat(chunk[-1:], g_wave - n_real)])
                if n_real < g_wave
                else chunk
            ).astype(np.int32)

            if enc_on_dev:
                assert enc_all is not None
                dev_sh = self.sharding if self.sharding is not None else enc_all.sharding
                (w_ids_d,) = _device_put_tuple((w_ids,), dev_sh)
                if b2w_l_on_dev:
                    enc_w, b2w_l_w = gather_enc_b2w_jit(enc_all, b2w_logits_all, w_ids_d)
                else:
                    enc_w = gather_enc_jit(enc_all, w_ids_d)
                    b2w_l_w = None if b2w_l_np is None else b2w_l_np[w_ids]
            else:
                enc_w = None if enc_all is None else np.asarray(enc_all)[w_ids]
                b2w_l_w = None if b2w_l_np is None else b2w_l_np[w_ids]

            ws = self.search_pool.sample_worlds(
                g_idx[w_ids],
                k_w,
                n_real=n_real,
                defensive_count=def_count,
                compute_dealin=need_dealin,
                tok_pub_128=tok_pub_128[w_ids],
                encoded=enc_w,
                b1_probs=None if b1_np is None else b1_np[w_ids],
                b2_wait_logits=b2w_l_w,
                b2_wait_probs=None if b2w_p_np is None else b2w_p_np[w_ids],
                b2_danger_logits=None if b2d_np is None else b2d_np[w_ids],
            )
            w_val_full = (np.asarray(ws["world_valid"]) > 0).astype(np.uint8)
            w_val = w_val_full[:n_real]
            ll_full = np.ascontiguousarray(ws["log_lik_delta"], dtype=np.float32)
            deal_in_raw = ws.get("deal_in_prob")
            deal_in_r = None if deal_in_raw is None else np.asarray(deal_in_raw)[:n_real]

            (
                tok_w_d,
                ev_w_d,
                el_w_d,
                desc_w_d,
                lc_w_d,
                priv_w_d,
                ll_w_d,
                wv_w_d,
                lg_w_d,
                cb_w_d,
                ct_w_d,
                rii_w_d,
                oo_w_d,
            ) = _device_put_tuple(
                (
                    np.ascontiguousarray(tok_pub_128[w_ids]),
                    np.ascontiguousarray(events_u32[w_ids], dtype=np.uint32),
                    np.ascontiguousarray(event_lens[w_ids], dtype=np.int32),
                    np.ascontiguousarray(desc_np[w_ids], dtype=np.int8),
                    np.ascontiguousarray(lc_np[w_ids], dtype=np.int32),
                    np.ascontiguousarray(ws["priv_extra"]),
                    ll_full,
                    w_val_full,
                    np.ascontiguousarray(lg_np[w_ids], dtype=np.float32),
                    np.ascontiguousarray(cb_np[w_ids], dtype=np.bool_),
                    np.ascontiguousarray(ct_np[w_ids], dtype=np.bool_),
                    np.ascontiguousarray(rii_np[w_ids], dtype=np.bool_),
                    np.ascontiguousarray(oo_np[w_ids], dtype=np.bool_),
                ),
                self.sharding,
            )
            q_priv_w = self.stage1_privq_fn(
                self.privq_params,
                tok_w_d,
                ev_w_d,
                el_w_d,
                desc_w_d,
                lc_w_d,
                priv_w_d,
            )
            host_s1_dev, dev_s1_state = stage1_post_jit(
                q_priv_w,
                ll_w_d,
                wv_w_d,
                lg_w_d,
                lc_w_d,
                desc_w_d,
                cb_w_d,
                ct_w_d,
                rii_w_d,
                oo_w_d,
                target_ess_ratio=float(self.cfg.target_ess_ratio),
                tau=float(self.cfg.tau),
                oorasu_tau=float(self.cfg.oorasu_tau),
                margin_delta=float(self.cfg.margin_delta),
                beta_mag=float(self.cfg.beta_mag),
                do_stage2_esc=do_stage2_esc,
                obscuro_k=obscuro_k,
                obscuro_min_p=obscuro_min_p,
            )
            w_norm_w, ess_w_d, vfrac_w_d, tau_w_d = dev_s1_state
            best_h, ov_h, esc_h, jen_h, pur_h, ess_h, q_bar_0_h = jax.device_get(host_s1_dev)

            best_c = np.array(best_h[:n_real], dtype=np.int32, copy=True)
            if obscuro_k > 0:
                ov_c = np.array(
                    (lc_np[chunk] >= 2) & (best_c != safe_prior[chunk]), dtype=np.bool_, copy=True
                )
            else:
                ov_c = np.array(ov_h[:n_real], dtype=np.bool_, copy=True)
            esc_np = np.asarray(esc_h[:n_real], dtype=np.bool_)
            jen_c = np.array(jen_h[:n_real], dtype=np.float32, copy=True)
            pur_c = np.array(pur_h[:n_real], dtype=np.float32, copy=True)
            ess_c = np.asarray(ess_h[:n_real], dtype=np.float32)
            q_bar_0_c = np.asarray(q_bar_0_h[:n_real], dtype=np.float32)
            cert_c = (np.any(cb_np[chunk], axis=-1) | np.any(ct_np[chunk], axis=-1)).copy()

            esc_loc = np.flatnonzero(esc_np)
            if int(self.cfg.rollout_depth) > 0 and esc_loc.size > 0:
                n_esc = int(esc_loc.size)
                esc_g = chunk[esc_loc]
                if stage2_used_np is not None:
                    stage2_used_np[esc_g] = True
                sl_m = self._build_shortlist_mask(
                    lg_np[esc_g],
                    q_bar_0_c[esc_loc],
                    lc_np[esc_g],
                    cb_np[esc_g],
                    desc_arr=desc_np[esc_g],
                    deal_in_prob=None if deal_in_r is None else deal_in_r[esc_loc],
                )
                r2 = self.search_pool.rollout_shortlist(
                    g_idx[esc_g],
                    sl_m,
                    k_w,
                    int(self.cfg.rollout_depth),
                    vgrp_oracle=self.vgrp_oracle,
                )
                ct_raw, q1_raw = r2.get("cert_top_mask"), r2.get("q_1ply")
                esc_pad = _pad_to_gwave(esc_loc.astype(np.int32), g_wave)
                sl_m_pad = _pad_to_gwave(np.asarray(sl_m, dtype=np.bool_), g_wave)
                u_leaf_pad = _pad_to_gwave(np.asarray(r2["u_leaf"], dtype=np.float32), g_wave)
                ct_raw_pad = (
                    None
                    if ct_raw is None
                    else _pad_to_gwave(np.asarray(ct_raw, dtype=np.bool_), g_wave)
                )
                q1_raw_pad = (
                    None
                    if q1_raw is None
                    else _pad_to_gwave(np.asarray(q1_raw, dtype=np.float32), g_wave)
                )
                esc_pad_d, sl_m_pad_d, u_leaf_pad_d, ct_raw_pad_d, q1_raw_pad_d = _device_put_tuple(
                    (esc_pad, sl_m_pad, u_leaf_pad, ct_raw_pad, q1_raw_pad), self.sharding
                )
                s2_host = jax.device_get(
                    stage2_post_jit(
                        esc_pad_d,
                        lg_w_d,
                        lc_w_d,
                        q_priv_w,
                        w_norm_w,
                        ess_w_d,
                        vfrac_w_d,
                        cb_w_d,
                        ct_w_d,
                        tau_w_d,
                        sl_m_pad_d,
                        u_leaf_pad_d,
                        ct_raw_pad_d,
                        q1_raw_pad_d,
                        beta_mag=float(self.cfg.beta_mag),
                        obscuro_k=obscuro_k,
                        obscuro_min_p=obscuro_min_p,
                        stage2_rollout_blend=float(self.cfg.stage2_rollout_blend),
                    )
                )
                b_s2 = np.asarray(s2_host[0][:n_esc], dtype=np.int32)
                best_c[esc_loc] = b_s2
                if obscuro_k > 0:
                    ov_c[esc_loc] = (lc_np[esc_g] >= 2) & (b_s2 != safe_prior[esc_g])
                else:
                    ov_c[esc_loc] = np.asarray(s2_host[1][:n_esc], dtype=np.bool_)
                jen_c[esc_loc] = np.asarray(s2_host[2][:n_esc], dtype=np.float32)
                pur_c[esc_loc] = np.asarray(s2_host[3][:n_esc], dtype=np.float32)
                if ct_raw is not None:
                    cert_c[esc_loc] |= np.any(np.asarray(ct_raw), axis=-1)

            chosen[chunk] = best_c
            self.telemetry.record_search_batch(
                n_searched=n_real,
                n_tier1_resolved=n_real - int(esc_loc.size),
                n_stage2=int(esc_loc.size),
                n_overrides=int(np.sum(ov_c)),
                n_riichi_invalid=int(np.sum(w_val <= 0)),
                n_worlds_total=n_real * k_w,
                ess_ratio_sum=float(np.sum(ess_c.astype(np.float64))),
                jensen_gap_sum=float(np.sum(jen_c.astype(np.float64))),
                purif_gamma_sum=float(np.sum(pur_c.astype(np.float64))),
                n_cert_applied=int(np.sum(cert_c)),
            )
        if self.record_debug_meta:
            assert stage2_used_np is not None
            self.last_batch_debug = {
                "logits": lg_np,
                "base_action": raw_prior,
                "search_action": chosen,
                "hard_turn": hard_np,
                "stage2_used": stage2_used_np,
            }
        return chosen


def attach_search_telemetry(
    summary: dict[str, Any], cfg: SearchEvalConfig, telemetry: SearchTelemetryAccumulator
) -> dict[str, Any]:
    """Merge P1-25 search telemetry & run metadata into a ClearML-compatible eval JSON dict."""
    t_dict = telemetry.to_dict()
    keys = (
        "k_worlds",
        "shortlist_m",
        "rollout_depth",
        "tau",
        "oorasu_tau",
        "beta_mag",
        "margin_thr",
        "margin_delta",
        "stage2_rollout_blend",
        "opd_defensive_anchor_frac",
        "apply_cert_bottom_0ply",
        "obscuro_topk",
        "obscuro_min_prob",
        "privq_ckpt",
        "bnet_ckpt",
        "vgrp_ckpt",
    )
    meta = {f"search_{k}": getattr(cfg, k) for k in keys}
    return {**summary, **t_dict, "search_mode": cfg.search_mode, **meta, "search_telemetry": t_dict}


class NativeBeliefSearchAdapter:
    """Adapter binding `_mahcu_tpu_ext.BeliefSearchPool` + `ExtEvalPool` to `DesignCSearchCoordinator`."""

    def __init__(
        self,
        mext: Any,
        eval_pool: Any,
        search_pool_cpp: Any,
        *,
        stage2_actor_fn: Callable[..., Any],
        stage2_boot_fn: Callable[..., Any],
        actor_params: Any,
        privq_boot_params: Any,
        payoff: np.ndarray,
        sharding: Any,
        s2_cap: int = 512,
        s2_buckets: tuple[int, ...] | None = None,
        stage2_actor_flat_fn: Callable[..., Any] | None = None,
        seed: int = 91000,
        bnet_sample_fn: Callable[..., Any] | None = None,
        bnet_params: Any = None,
        defensive_temp: float = _DEFENSIVE_WORLD_TEMP,
    ) -> None:
        self.mext = mext
        self.eval_pool = eval_pool
        self.sp = search_pool_cpp
        self.stage2_actor_fn = stage2_actor_fn
        self.stage2_actor_flat_fn = stage2_actor_flat_fn
        self.stage2_boot_fn = stage2_boot_fn
        self.actor_params = actor_params
        self.privq_boot_params = privq_boot_params
        self.payoff = np.asarray(payoff, dtype=np.float32)
        self.sharding = sharding
        self.s2_cap = int(s2_cap)
        self.sp_batch_size = int(getattr(search_pool_cpp, "batch_size", max(512, self.s2_cap)))
        if s2_buckets is None:
            self.s2_buckets = _resolve_s2_buckets(self.s2_cap)
        else:
            filt = sorted({int(x) for x in s2_buckets if 0 < int(x) <= self.sp_batch_size})
            self.s2_buckets = tuple(filt) if filt else (self.s2_cap,)
        self.seed = int(seed)
        self.bnet_sample_fn = bnet_sample_fn
        self.bnet_params = bnet_params
        self.defensive_temp = float(defensive_temp)
        self.active_cohort: int = 0
        self._call_seq: int = 0
        self._last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = {}

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]:
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        n_real = max(0, min(int(kwargs.get("n_real", g_cnt)), g_cnt))
        def_count = (
            max(0, min(k_worlds - 1, int(kwargs.get("defensive_count", 0)))) if k_worlds >= 2 else 0
        )
        compute_dealin = bool(kwargs.get("compute_dealin", True))
        sb_list, act_ids_32 = self.eval_pool.get_hero_state_bytes_and_actions(
            self.active_cohort, slots
        )
        act_ids_np = np.asarray(act_ids_32, dtype=np.int32)
        b1_p = kwargs.get("b1_probs")
        b2_w_logits = kwargs.get("b2_wait_logits")
        b2_w_probs = kwargs.get("b2_wait_probs")
        tok_pub = kwargs.get("tok_pub_128")
        enc_dev = kwargs.get("encoded")
        priv_out = np.zeros((g_cnt, k_worlds, 39, 16), dtype=np.uint16)
        wvalid_out = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        ll_out = np.zeros((g_cnt, k_worlds), dtype=np.float32)
        dealin_out = np.zeros((g_cnt, 34), dtype=np.float32)
        self._call_seq += 1
        base_s = (self.seed ^ (self._call_seq * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)

        repair_batch_fn = getattr(self.mext, "repair_and_validate_riichi_worlds_batch", None)
        inject_batch_fn = getattr(self.mext, "inject_worlds_priv_extra_and_dealin_batch", None)
        sample_b1b2_batch_fn = getattr(self.mext, "sample_conserved_worlds_b1_b2_batch", None)

        use_bnet = (
            self.bnet_sample_fn is not None
            and self.bnet_params is not None
            and enc_dev is not None
            and tok_pub is not None
        )
        if use_bnet and n_real > 0:
            import jax

            row_sums = np.zeros((g_cnt, 4), dtype=np.int32)
            col_sums = np.zeros((g_cnt, 37), dtype=np.int32)
            rii_masks = np.zeros((g_cnt,), dtype=np.int32)
            sb_real: list[bytes] = []
            for i in range(n_real):
                sb = bytes(sb_list[i])
                sb_real.append(sb)
                sw0 = self.mext.sample_conserved_worlds_b1_b2(
                    self.sp, sb, K=0, seed=(base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                )
                row_sums[i] = np.asarray(sw0["zone_sz"], dtype=np.int32)
                col_sums[i] = np.asarray(sw0["unseen_37"], dtype=np.int32)
                rii_masks[i] = int(sw0["riichi_mask"])
            for i in range(n_real, g_cnt):
                row_sums[i] = row_sums[n_real - 1]
                col_sums[i] = col_sums[n_real - 1]
                rii_masks[i] = rii_masks[n_real - 1]

            seed_u32 = np.uint32(base_s & 0xFFFFFFFF)
            enc_is_dev = isinstance(enc_dev, jax.Array)
            b2w_is_dev = isinstance(b2_w_logits, jax.Array)
            b2w_host = (
                None
                if b2w_is_dev
                else (
                    np.zeros((g_cnt, 3, 34), dtype=np.float32)
                    if b2_w_logits is None
                    else np.ascontiguousarray(b2_w_logits, dtype=np.float32)
                )
            )
            enc_host = None if enc_is_dev else np.ascontiguousarray(enc_dev)
            seed_d, tok_d, rs_d, cs_d, rii_d, enc_put, b2w_put = jax.device_put(
                (
                    seed_u32,
                    np.ascontiguousarray(tok_pub),
                    row_sums,
                    col_sums,
                    rii_masks,
                    enc_host,
                    b2w_host,
                ),
                self.sharding,
            )
            enc_in = enc_dev if enc_is_dev else enc_put
            b2w_in = b2_w_logits if b2w_is_dev else b2w_put
            w_dev, ll_dev = self.bnet_sample_fn(
                self.bnet_params,
                seed_d,
                enc_in,
                tok_d,
                rs_d,
                cs_d,
                b2w_in,
                rii_d,
            )
            w_host, ll_host = jax.device_get((w_dev, ll_dev))
            w_all = np.asarray(w_host, dtype=np.uint8)
            ll_all = np.asarray(ll_host, dtype=np.float32)

            any_rii = bool(np.any(rii_masks[:n_real] != 0))
            gb_real = _extract_genbutsu_np(tok_pub[:n_real]) if any_rii else None

            if any_rii and repair_batch_fn is not None:
                rep = repair_batch_fn(
                    self.sp,
                    sb_real,
                    np.ascontiguousarray(w_all[:n_real], dtype=np.uint8),
                    genbutsu_3x34=(
                        None if gb_real is None else np.ascontiguousarray(gb_real, dtype=np.uint8)
                    ),
                    seed=base_s,
                )
                w_real = np.ascontiguousarray(rep["worlds_4x37"], dtype=np.uint8)
                wv_real = np.ascontiguousarray(rep["world_valid"], dtype=np.uint8)
                fur_pen = np.asarray(rep["furiten_penalty"], dtype=np.float32)
                ll_real = np.where(
                    wv_real > 0, np.clip(ll_all[:n_real] + fur_pen, -12.0, 12.0), 0.0
                ).astype(np.float32)
            elif any_rii:
                w_real = np.ascontiguousarray(w_all[:n_real], dtype=np.uint8)
                wv_real = np.ones((n_real, k_worlds), dtype=np.uint8)
                ll_real = np.array(ll_all[:n_real], dtype=np.float32, copy=True)
                for i in range(n_real):
                    _apply_riichi_checks_to_worlds(
                        w_real[i],
                        wv_real[i],
                        ll_real[i],
                        int(rii_masks[i]),
                        None if gb_real is None else gb_real[i],
                        check_tenpai=True,
                    )
                    ll_real[i] = np.where(wv_real[i] > 0, np.clip(ll_real[i], -12.0, 12.0), 0.0)
            else:
                w_real = np.ascontiguousarray(w_all[:n_real], dtype=np.uint8)
                wv_real = np.ones((n_real, k_worlds), dtype=np.uint8)
                ll_real = np.clip(ll_all[:n_real], -12.0, 12.0).astype(np.float32)

            wvalid_out[:n_real] = wv_real
            ll_out[:n_real] = ll_real
            if inject_batch_fn is not None:
                inj_b = inject_batch_fn(
                    self.sp,
                    sb_real,
                    w_real,
                    wv_real,
                    seed=base_s ^ 0x517CC1B727220A95,
                    payoff=self.payoff,
                    compute_dealin=compute_dealin,
                )
                priv_out[:n_real] = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16)
                dealin_out[:n_real] = np.asarray(inj_b["deal_in_prob"], dtype=np.float32)
                for i in range(n_real):
                    # P1-13: only write _last_worlds for real slots (never padded dummy indices!).
                    self._last_worlds[int(slots[i])] = (
                        sb_real[i],
                        np.ascontiguousarray(w_real[i], dtype=np.uint8),
                        np.ascontiguousarray(wv_real[i], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            else:
                for i in range(n_real):
                    sb = sb_real[i]
                    r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    w_u8 = np.ascontiguousarray(w_real[i], dtype=np.uint8)
                    wv_u8 = np.ascontiguousarray(wv_real[i], dtype=np.uint8)
                    inj = self.mext.inject_worlds_priv_extra_and_dealin(
                        self.sp,
                        sb,
                        w_u8,
                        wv_u8,
                        seed=r_seed ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                    )
                    priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                    dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
                    # P1-13: only write _last_worlds for real slots (never padded dummy indices!).
                    self._last_worlds[int(slots[i])] = (sb, w_u8, wv_u8, act_ids_np[i].copy())
            for i in range(n_real, g_cnt):
                priv_out[i] = priv_out[n_real - 1]
                wvalid_out[i] = wvalid_out[n_real - 1]
                ll_out[i] = ll_out[n_real - 1]
                dealin_out[i] = dealin_out[n_real - 1]
        elif n_real > 0:
            sb_real = [bytes(sb_list[i]) for i in range(n_real)]
            gb_real = None if tok_pub is None else _extract_genbutsu_np(tok_pub[:n_real])
            if sample_b1b2_batch_fn is not None:
                b1_real = (
                    None if b1_p is None else np.ascontiguousarray(b1_p[:n_real], dtype=np.float32)
                )
                # P0-08: always pass sigmoid probabilities (never raw logits) as b2_wait_probs!
                if b2_w_probs is not None:
                    b2_real: np.ndarray | None = np.ascontiguousarray(
                        b2_w_probs[:n_real], dtype=np.float32
                    )
                elif b2_w_logits is not None:
                    b2_real = np.ascontiguousarray(
                        _sigmoid_np(b2_w_logits[:n_real]), dtype=np.float32
                    )
                else:
                    b2_real = None
                sw_b = sample_b1b2_batch_fn(
                    self.sp,
                    sb_real,
                    b1_real,
                    b2_real,
                    K=k_worlds,
                    seed=base_s,
                    defensive_temp=self.defensive_temp,
                    defensive_count=def_count,
                    genbutsu_3x34=(
                        None if gb_real is None else np.ascontiguousarray(gb_real, dtype=np.uint8)
                    ),
                )
                w_real = np.ascontiguousarray(sw_b["worlds_4x37"], dtype=np.uint8)
                wv_real = np.ascontiguousarray(sw_b["world_valid"], dtype=np.uint8)
                ll_real = np.where(
                    wv_real > 0,
                    np.clip(np.asarray(sw_b["log_lik_delta"], dtype=np.float32), -12.0, 12.0),
                    0.0,
                ).astype(np.float32)
            else:
                w_real = np.zeros((n_real, k_worlds, 4, 37), dtype=np.uint8)
                wv_real = np.zeros((n_real, k_worlds), dtype=np.uint8)
                ll_real = np.zeros((n_real, k_worlds), dtype=np.float32)
                for i in range(n_real):
                    sb = sb_real[i]
                    r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    b1_i = None if b1_p is None else np.ascontiguousarray(b1_p[i], dtype=np.float32)
                    # P0-08: always pass sigmoid probabilities (never raw logits) as b2_wait_probs!
                    if b2_w_probs is not None:
                        b2_i = np.ascontiguousarray(b2_w_probs[i], dtype=np.float32)
                    elif b2_w_logits is not None:
                        b2_i = np.ascontiguousarray(_sigmoid_np(b2_w_logits[i]), dtype=np.float32)
                    else:
                        b2_i = None
                    sw = self.mext.sample_conserved_worlds_b1_b2(
                        self.sp,
                        sb,
                        b1_probs=b1_i,
                        b2_wait_probs=b2_i,
                        K=k_worlds,
                        seed=r_seed,
                        defensive_temp=self.defensive_temp,
                        defensive_count=def_count,
                    )
                    w_u8 = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
                    wv_u8 = np.asarray(sw["world_valid"], dtype=np.uint8)
                    ll_i = _compute_b1_residual_bayes_ll(
                        w_u8,
                        wv_u8,
                        b1_i,
                        np.asarray(sw["zone_sz"], dtype=np.int32),
                        def_count=def_count,
                        def_temp=self.defensive_temp,
                        riichi_mask=int(sw["riichi_mask"]),
                        genbutsu_3x34=None if gb_real is None else gb_real[i],
                    )
                    w_real[i] = w_u8
                    wv_real[i] = wv_u8
                    ll_real[i] = ll_i

            wvalid_out[:n_real] = wv_real
            ll_out[:n_real] = ll_real
            if inject_batch_fn is not None:
                inj_b = inject_batch_fn(
                    self.sp,
                    sb_real,
                    w_real,
                    wv_real,
                    seed=base_s ^ 0x517CC1B727220A95,
                    payoff=self.payoff,
                    compute_dealin=compute_dealin,
                )
                priv_out[:n_real] = np.asarray(inj_b["priv_extra_u16"], dtype=np.uint16)
                dealin_out[:n_real] = np.asarray(inj_b["deal_in_prob"], dtype=np.float32)
                for i in range(n_real):
                    # P1-13: strictly gate _last_worlds writes on i < n_real.
                    self._last_worlds[int(slots[i])] = (
                        sb_real[i],
                        np.ascontiguousarray(w_real[i], dtype=np.uint8),
                        np.ascontiguousarray(wv_real[i], dtype=np.uint8),
                        act_ids_np[i].copy(),
                    )
            else:
                for i in range(n_real):
                    sb = sb_real[i]
                    r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                    w_u8 = np.ascontiguousarray(w_real[i], dtype=np.uint8)
                    wv_u8 = np.ascontiguousarray(wv_real[i], dtype=np.uint8)
                    inj = self.mext.inject_worlds_priv_extra_and_dealin(
                        self.sp,
                        sb,
                        w_u8,
                        wv_u8,
                        seed=r_seed ^ 0x517CC1B727220A95,
                        payoff=self.payoff,
                    )
                    priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                    dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
                    # P1-13: strictly gate _last_worlds writes on i < n_real.
                    self._last_worlds[int(slots[i])] = (sb, w_u8, wv_u8, act_ids_np[i].copy())
            for i in range(n_real, g_cnt):
                priv_out[i] = priv_out[n_real - 1]
                wvalid_out[i] = wvalid_out[n_real - 1]
                ll_out[i] = ll_out[n_real - 1]
                dealin_out[i] = dealin_out[n_real - 1]
        return {
            "priv_extra": priv_out,
            "log_lik_delta": ll_out,
            "world_valid": wvalid_out,
            "deal_in_prob": dealin_out,
        }

    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        del kwargs
        import jax

        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        sl_m = np.asarray(shortlist_mask, dtype=np.bool_)
        g_cnt = int(slots.size)
        m_sh = max(1, int(np.max(np.sum(sl_m, axis=-1)))) if g_cnt > 0 else 1
        u_leaf = np.zeros((g_cnt, k_worlds, 32), dtype=np.float32)
        if g_cnt == 0 or rollout_depth <= 0:
            return {"u_leaf": u_leaf}

        base_s = (self.seed ^ (self._call_seq * 0x517CC1B727220A95)) & ((1 << 64) - 1)
        planned = _plan_s2_subwaves(g_cnt, k_worlds * m_sh, self.s2_cap, self.s2_buckets)
        pending_waves: deque[tuple[np.ndarray, int]] = deque(planned)
        active_slots: list[dict[str, Any] | None] = [None, None]
        in_flight: deque[int] = deque()

        def _scatter_leaf(st: dict[str, Any], leaf_u: np.ndarray) -> None:
            sub_idx = st["sub_idx"]
            cands = st["cands"]
            cand_slots = st["cand_slots"]
            leaf_3d = leaf_u.reshape(int(sub_idx.size), m_sh, k_worlds)
            v_li, v_si = np.nonzero(cands >= 0)
            if v_li.size > 0:
                u_leaf[sub_idx[v_li], :, cand_slots[v_li, v_si]] = leaf_3d[v_li, v_si, :]

        def _launch_actor(slot_id: int, bucket: int) -> Any:
            sv = self.sp.get_slot_views(slot_id)
            if (
                self.stage2_actor_flat_fn is not None
                and bucket == self.sp_batch_size
                and "flat_pub_u32" in sv
            ):
                flat_d = jax.device_put(np.asarray(sv["flat_pub_u32"]), self.sharding)
                fut = self.stage2_actor_flat_fn(self.actor_params, flat_d)
            else:
                tok_d, ev_d, el_d, db_d, lc_d = jax.device_put(
                    (
                        np.asarray(sv["tok_pub_u16"][:bucket]),
                        np.asarray(sv["events_u32"][:bucket]),
                        np.asarray(sv["event_lens"][:bucket], dtype=np.int32),
                        np.asarray(sv["desc_bk"][:bucket]),
                        np.asarray(sv["legal_counts"][:bucket], dtype=np.int32),
                    ),
                    self.sharding,
                )
                fut = self.stage2_actor_fn(self.actor_params, tok_d, ev_d, el_d, db_d, lc_d)
            _prefetch_d2h(fut)
            return fut

        def _finish_to_boot_or_write(slot_id: int, st: dict[str, Any]) -> bool:
            n_lanes = int(st["n_lanes"])
            sv_f = self.sp.get_slot_views(slot_id)
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            open_f = (np.asarray(sv_f["active"][:n_lanes]) > 0).copy()
            if not bool(np.any(open_f)):
                _scatter_leaf(st, leaf_u)
                return False
            self.sp.encode_open_leaves_priv(slot_id)
            sv_f = self.sp.get_slot_views(slot_id)
            bucket = int(st["bucket"])
            # P0-04: PrivQ rank4_logits axis-1 is actor-relative (0=actor..3=kami);
            # pass rel_hero = (root_seat - actor_seat) & 3 so 100% of open leaves read Hero!
            rel_hero = (
                np.asarray(sv_f["root_seat"][:bucket], dtype=np.int32)
                - np.asarray(sv_f["actor_seat"][:bucket], dtype=np.int32)
            ) & 3
            tok_d, priv_d, ev_d, el_d, rh_d = jax.device_put(
                (
                    np.asarray(sv_f["tok_pub_u16"][:bucket]),
                    np.asarray(sv_f["priv_extra_u16"][:bucket]),
                    np.asarray(sv_f["events_u32"][:bucket]),
                    np.asarray(sv_f["event_lens"][:bucket], dtype=np.int32),
                    rel_hero,
                ),
                self.sharding,
            )
            boot_fut = self.stage2_boot_fn(self.privq_boot_params, tok_d, priv_d, ev_d, el_d, rh_d)
            _prefetch_d2h(boot_fut)
            st["phase"] = "boot"
            st["fut"] = boot_fut
            st["leaf_u"] = leaf_u
            st["open_f"] = open_f
            return True

        def _start_subwave(slot_id: int, sub_idx: np.ndarray, bucket: int) -> dict[str, Any] | None:
            gs = int(sub_idx.size)
            cands = np.full((gs, m_sh), -1, dtype=np.int32)
            cand_slots = np.zeros((gs, m_sh), dtype=np.int32)
            sb_list: list[bytes] = []
            w_sub = np.zeros((gs, k_worlds, 4, 37), dtype=np.uint8)
            wv_sub = np.zeros((gs, k_worlds), dtype=np.uint8)
            for li, gi in enumerate(sub_idx):
                sb, w_u8, wv_u8, aids = self._last_worlds[int(slots[gi])]
                sb_list.append(sb)
                w_sub[li] = w_u8
                wv_sub[li] = wv_u8
                picks = np.flatnonzero(sl_m[gi])[:m_sh]
                for si, pk in enumerate(picks):
                    cand_slots[li, si] = int(pk)
                    cands[li, si] = int(aids[int(pk)])
            n_active = int(
                self.sp.load_stage2_wave(
                    slot_id,
                    sb_list,
                    w_sub,
                    cands,
                    world_valid=wv_sub,
                    wave_seed=(base_s + int(sub_idx[0]) * 1315423911) & ((1 << 64) - 1),
                    payoff=self.payoff,
                )
            )
            st: dict[str, Any] = {
                "sub_idx": sub_idx,
                "bucket": bucket,
                "cands": cands,
                "cand_slots": cand_slots,
                "n_lanes": gs * m_sh * k_worlds,
                "ply": 0,
                "phase": "actor",
                "fut": None,
                "leaf_u": None,
                "open_f": None,
            }
            if n_active == 0:
                if _finish_to_boot_or_write(slot_id, st):
                    return st
                return None
            st["fut"] = _launch_actor(slot_id, bucket)
            return st

        def _refill_slots() -> None:
            while len(in_flight) < 2 and pending_waves:
                free_s = 0 if active_slots[0] is None else 1
                assert active_slots[free_s] is None
                sub_idx_n, bucket_n = pending_waves.popleft()
                st_n = _start_subwave(free_s, sub_idx_n, bucket_n)
                if st_n is not None:
                    active_slots[free_s] = st_n
                    in_flight.append(free_s)

        # Prime both C++ slots in FIFO TPU submission order so slot 0 starts TPU immediately
        # while host loads + stages slot 1.
        _refill_slots()
        while in_flight:
            slot_id = in_flight.popleft()
            st = active_slots[slot_id]
            assert st is not None
            if st["phase"] == "actor":
                # Strict slot safety: never mutate slot_id buffers until device_get completes.
                acts_full = np.asarray(jax.device_get(st["fut"]), dtype=np.int32)
                st["fut"] = None
                n_active = int(
                    self.sp.step_wave(
                        slot_id,
                        acts_full[: int(st["n_lanes"])],
                        actions_are_cand_idx=True,
                        payoff=self.payoff,
                    )
                )
                st["ply"] = int(st["ply"]) + 1
                if int(st["ply"]) < rollout_depth and n_active > 0:
                    st["fut"] = _launch_actor(slot_id, int(st["bucket"]))
                    in_flight.append(slot_id)
                elif _finish_to_boot_or_write(slot_id, st):
                    in_flight.append(slot_id)
                else:
                    active_slots[slot_id] = None
                    _refill_slots()
            else:
                boot_full = np.asarray(jax.device_get(st["fut"]), dtype=np.float32)
                st["fut"] = None
                leaf_u = np.where(st["open_f"], boot_full[: int(st["n_lanes"])], st["leaf_u"])
                _scatter_leaf(st, leaf_u)
                active_slots[slot_id] = None
                _refill_slots()
        return {"u_leaf": u_leaf}


def evaluate_search_tpu(
    cfg: SearchEvalConfig,
    *,
    eval_pool: Any | None = None,
    search_pool: BeliefSearchPool | None = None,
) -> dict[str, Any]:
    """Run canonical TPU search evaluation and emit ClearML-compatible JSON with P1-25 fields."""
    cfg.validate()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import V72ModelConfig, detect_tpu_kernel_config, payoff_vector
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import load_safetensors_params
    from hydra3_tpu.search_opd_tpu import make_stage1_privq_broadcast_fn
    from hydra3_tpu.trainer import boot_val_infer_params_to_dict, pack_boot_val_infer_params
    from jax import lax

    ext_kw = {
        f.name: getattr(cfg, f.name)
        for f in fields(ExtEvalConfig)
        if hasattr(cfg, f.name) and f.name not in ("opp_type", "json_out", "profile_xprof_dir")
    }
    ext_cfg = ExtEvalConfig(opp_type=cfg.ext_opp_type(), json_out="", **ext_kw)
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    kcfg = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)  # type: ignore[arg-type]
    _, rkops = make_kernel_ops("xla" if is_cpu else kcfg.backend)

    hero_cfg = V72ModelConfig.from_preset(cfg.cand_arch, is_priv_qcritic=False)
    if cfg.search_mode == "0ply":
        print(
            f"[eval-search-tpu] 0ply mode: apply_cert_bottom_0ply={bool(cfg.apply_cert_bottom_0ply)}",
            flush=True,
        )
        if not cfg.apply_cert_bottom_0ply:
            summary = attach_search_telemetry(
                evaluate_ext_tpu(ext_cfg, pool=eval_pool, device=dev),
                cfg,
                SearchTelemetryAccumulator(),
            )
            if cfg.json_out:
                atomic_write_json(cfg.json_out, summary)
            return summary
        hero_p_0 = jax.device_put(load_safetensors_params(cfg.cand_ckpt, hero_cfg, strict=True), sh)
        hero_packer_0 = _make_rollout_packer(hero_cfg, rkops)
        hero_sw_0 = (
            jax.device_put(hero_packer_0(hero_p_0), sh) if hero_packer_0 is not None else None
        )
        hero_inf_0 = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(
            hero_p_0, hero_sw_0
        )

        @jax.jit
        def _hero_0ply_jit(
            h_inf: Any,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            db: jax.Array,
            lc: jax.Array,
        ) -> dict[str, jax.Array]:
            out = forward_model(
                eval_infer_params_to_dict(h_inf),
                hero_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                events_u32=ev,
                event_lens=el,
                desc_bk=db,
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            return {"action_logits": out.action_logits.astype(jnp.float32)}

        def _actor_0ply_wrapper(
            tok: np.ndarray, ev: np.ndarray, el: np.ndarray, db: np.ndarray, lc: np.ndarray
        ) -> dict[str, Any]:
            tok_d, ev_d, el_d, db_d, lc_d = jax.device_put((tok, ev, el, db, lc), sh)
            return _hero_0ply_jit(hero_inf_0, tok_d, ev_d, el_d, db_d, lc_d)

        if not is_cpu:
            for bi in ext_cfg.resolve_buckets(cfg.cohort_batch):
                w_args = jax.device_put(
                    (
                        np.zeros((bi, 39, 128), dtype=np.uint16),
                        np.zeros((bi, 72), dtype=np.uint32),
                        np.zeros((bi,), dtype=np.int32),
                        np.full((bi, 32, 16), -1, dtype=np.int8),
                        np.ones((bi,), dtype=np.int32),
                    ),
                    sh,
                )
                jax.block_until_ready(_hero_0ply_jit(hero_inf_0, *w_args))

        coord_0 = DesignCSearchCoordinator(cfg, actor_forward_fn=_actor_0ply_wrapper, sharding=sh)
        replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
        coord_0.record_debug_meta = replay_on

        def _hero_0ply_selector(_cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
            n_hero = int(prep.get("n_hero", 0))
            lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
            if n_hero < lc_hero.shape[0]:
                lc_hero[n_hero:] = 0
            chosen = coord_0.select_actions(
                np.asarray(prep["hero_tok_pad128_u16"]),
                np.asarray(prep["hero_events_u32"]),
                np.asarray(prep["hero_event_lens"], dtype=np.int32),
                np.asarray(prep["hero_desc_bk"]),
                lc_hero,
                game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
            )
            return np.asarray(chosen[:n_hero], dtype=np.int32)

        summary = attach_search_telemetry(
            evaluate_ext_tpu(
                ext_cfg,
                pool=eval_pool,
                device=dev,
                hero_params_override=hero_p_0,
                hero_action_selector=_hero_0ply_selector,
                replay_search_meta_fn=coord_0.pop_last_batch_debug if replay_on else None,
            ),
            cfg,
            coord_0.telemetry,
        )
        if cfg.json_out:
            atomic_write_json(cfg.json_out, summary)
        return summary

    privq_cfg = V72ModelConfig.from_preset(cfg.resolved_privq_arch(), is_priv_qcritic=True)
    # P0-08: keep full hero_p_raw (including belief.* params!) for Actor B1/B2 & B-Net encoding.
    hero_p_raw = jax.device_put(load_safetensors_params(cfg.cand_ckpt, hero_cfg, strict=True), sh)
    privq_p_raw = jax.device_put(
        load_safetensors_params(cfg.privq_ckpt, privq_cfg, strict=True), sh
    )
    hero_packer = _make_rollout_packer(hero_cfg, rkops)
    privq_packer = _make_rollout_packer(privq_cfg, rkops)
    hero_sw = jax.device_put(hero_packer(hero_p_raw), sh) if hero_packer is not None else None
    privq_sw = jax.device_put(privq_packer(privq_p_raw), sh) if privq_packer is not None else None
    hero_fwd_p = (
        {
            **{
                k: v
                for k, v in hero_p_raw.items()
                if k.startswith(("stem.", "event_gru.", "scorer.", "belief."))
            },
            "_stacked_rollout_w": hero_sw,
        }
        if hero_sw is not None
        else hero_p_raw
    )
    hero_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(hero_p_raw, hero_sw)
    privq_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, privq_cfg, sw))(
        privq_p_raw, privq_sw
    )
    privq_boot = jax.jit(lambda p, sw: pack_boot_val_infer_params(p, privq_cfg, sw))(
        privq_p_raw, privq_sw
    )
    u4_np = np.asarray(payoff_vector(cfg.utility_mode, cfg.uma_lambda), dtype=np.float32)
    u4_d = jax.device_put(u4_np, sh)

    use_bnet = bool(cfg.bnet_ckpt.strip())
    bnet_params: Any = None
    bnet_sample_jit: Any = None
    if use_bnet:
        from hydra3_tpu.bnet_tpu import (
            bnet_v73_log_prob,
            bnet_v73_sample_worlds,
            load_bnet_v73_safetensors,
        )

        bnet_p_raw, bnet_cfg, _ = load_bnet_v73_safetensors(cfg.bnet_ckpt.strip(), strict=True)
        if bnet_cfg.enc_dim != hero_cfg.width:
            raise ValueError(f"B-Net enc_dim={bnet_cfg.enc_dim} != Actor width={hero_cfg.width}")
        bnet_params = jax.device_put(bnet_p_raw, sh)
        k_w_static = int(cfg.k_worlds)
        # P1-12: align def_n_static to % 4 so both main & def batches stay % 32 for Pallas B-Net.
        def_n_static = _resolve_defensive_count(k_w_static, float(cfg.opd_defensive_anchor_frac))
        k_main_static = k_w_static - def_n_static

        @jax.jit
        def _bnet_sample_jit(
            bn_p: Any,
            seed_u32: jax.Array,
            enc_final: jax.Array,
            tok_u16: jax.Array,
            row_sums: jax.Array,
            col_sums: jax.Array,
            b2w_logits: jax.Array,
            rii_masks: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            rng_key = jax.random.PRNGKey(seed_u32) if seed_u32.ndim == 0 else seed_u32
            g_sz = enc_final.shape[0]
            tok_bf = (
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
                if tok_u16.dtype == jnp.uint16
                else tok_u16.astype(jnp.bfloat16)
            )
            half_bf = jnp.bfloat16(0.5)
            # P0-03: OR C++ riichi_mask with public token bit so riichi_declared claim turns fire.
            opp_rii_tok = tok_bf[:, 35:38, 94] > half_bf
            opp_rii_cpp = (
                (rii_masks.astype(jnp.int32)[:, None] >> jnp.arange(3, dtype=jnp.int32)[None, :])
                & jnp.int32(1)
            ) != 0
            opp_rii = opp_rii_tok | opp_rii_cpp
            gb_base = (
                jnp.stack([tok_bf[:, 0:34, 28], tok_bf[:, 0:34, 34], tok_bf[:, 0:34, 40]], axis=1)
                > half_bf
            )
            gb_pass = jnp.swapaxes(tok_bf[:, 0:34, 96:99], 1, 2) > half_bf
            gb = gb_base | gb_pass
            ex = tok_bf[:, 0:34, 12] > half_bf
            if def_n_static <= 0:
                s_all = bnet_v73_sample_worlds(
                    bn_p,
                    bnet_cfg,
                    rng_key,
                    enc_final,
                    row_sums,
                    col_sums,
                    num_worlds_per_state=k_w_static,
                    b2_wait_logits=b2w_logits,
                    opp_riichi=opp_rii,
                    genbutsu_mask=gb,
                    exhausted_mask=ex,
                    temperature=1.0,
                    wait_temperature=1.0,
                )
                return (
                    s_all.worlds.reshape(g_sz, k_w_static, 4, 37),
                    jnp.zeros((g_sz, k_w_static), dtype=jnp.float32),
                )

            k1, k2 = jax.random.split(rng_key, 2)
            s_main = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k1,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=k_main_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=1.0,
                wait_temperature=1.0,
            )
            s_def = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k2,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=def_n_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            )
            lp_m_def = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, k_main_static, axis=0),
                s_main.worlds,
                s_main.wait_u,
                jnp.repeat(row_sums, k_main_static, axis=0),
                jnp.repeat(col_sums, k_main_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, k_main_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, k_main_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, k_main_static, axis=0),
                exhausted_mask=jnp.repeat(ex, k_main_static, axis=0),
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            ).log_prob
            lp_d_tgt = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, def_n_static, axis=0),
                s_def.worlds,
                s_def.wait_u,
                jnp.repeat(row_sums, def_n_static, axis=0),
                jnp.repeat(col_sums, def_n_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, def_n_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, def_n_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, def_n_static, axis=0),
                exhausted_mask=jnp.repeat(ex, def_n_static, axis=0),
                temperature=1.0,
                wait_temperature=1.0,
            ).log_prob
            worlds = jnp.concatenate(
                [
                    s_main.worlds.reshape(g_sz, k_main_static, 4, 37),
                    s_def.worlds.reshape(g_sz, def_n_static, 4, 37),
                ],
                axis=1,
            )
            lp_tgt = jnp.concatenate(
                [
                    s_main.log_prob.reshape(g_sz, k_main_static),
                    lp_d_tgt.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            lp_def = jnp.concatenate(
                [
                    lp_m_def.reshape(g_sz, k_main_static),
                    s_def.log_prob.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            log_1mr = jnp.float32(math.log(float(k_main_static) / float(k_w_static)))
            log_r = jnp.float32(math.log(float(def_n_static) / float(k_w_static)))
            log_q_mix = jnp.logaddexp(log_1mr + lp_tgt, log_r + lp_def)
            ll_is = jnp.where(jnp.isfinite(lp_tgt - log_q_mix), lp_tgt - log_q_mix, 0.0)
            return worlds, ll_is

        bnet_sample_jit = _bnet_sample_jit

    @jax.jit
    def _hero_fwd_jit(
        h_params: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
    ) -> dict[str, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        b_sz = tok_bf.shape[0]
        out = forward_model(
            h_params,
            hero_cfg,
            tok_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if use_bnet:
            if out.b2_wait_logits is not None:
                res["b2_wait_logits"] = out.b2_wait_logits.astype(jnp.float32)
            res["encoded"] = _unpack_encoded_b39(out.encoded, b_sz)
        else:
            if out.b1_logits is not None:
                res["b1_probs"] = jax.nn.softmax(out.b1_logits.astype(jnp.float32), axis=-2)
            if out.b2_wait_logits is not None:
                res["b2_wait_probs"] = jax.nn.sigmoid(out.b2_wait_logits.astype(jnp.float32))
        return res

    @jax.jit
    def _s2_actor_jit(
        h_inf: Any, tok_u16: jax.Array, ev: jax.Array, el: jax.Array, db: jax.Array, lc: jax.Array
    ) -> jax.Array:
        lc_safe = jnp.maximum(lc.astype(jnp.int32), jnp.int32(1))
        out = forward_model(
            eval_infer_params_to_dict(h_inf),
            hero_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc_safe,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
        return jnp.argmax(
            jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30), axis=-1
        ).astype(jnp.int32)

    @jax.jit
    def _s2_boot_jit(
        qb_inf: Any,
        tok_u16: jax.Array,
        priv_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        rel_hero: jax.Array,
    ) -> jax.Array:
        out = forward_model(
            boot_val_infer_params_to_dict(qb_inf),
            privq_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            events_u32=ev,
            event_lens=el,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.rank4_logits is not None
        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        idx = jnp.arange(rel_hero.shape[0], dtype=jnp.int32)
        return jnp.einsum("nr,r->n", rp[idx, rel_hero & 3], u4_d)

    def _actor_fwd_wrapper(
        tok: np.ndarray, ev: np.ndarray, el: np.ndarray, db: np.ndarray, lc: np.ndarray
    ) -> dict[str, Any]:
        tok_d, ev_d, el_d, db_d, lc_d = jax.device_put((tok, ev, el, db, lc), sh)
        return _hero_fwd_jit(hero_fwd_p, tok_d, ev_d, el_d, db_d, lc_d)

    stage1_fn = make_stage1_privq_broadcast_fn(
        privq_cfg, num_worlds=int(cfg.k_worlds), kernel_ops=rkops, u4=u4_d
    )
    pool_obj = eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=is_cpu)
    min_s2_lanes = max(16, int(cfg.k_worlds) * int(cfg.shortlist_m))
    s2_cap = max(int(cfg.wave_size), min_s2_lanes) if (not is_cpu) else min_s2_lanes
    s2_buckets = _resolve_s2_buckets(s2_cap)
    s2_flat_total_words = 0
    adapter: Any = search_pool
    if adapter is None:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        if getattr(mext, "BeliefSearchPool", None) is None:
            raise RuntimeError("`_mahcu_tpu_ext.BeliefSearchPool` missing in this build.")
        n_thr = (
            int(cfg.num_threads)
            if int(cfg.num_threads) > 0
            else max(4, min(32, os.cpu_count() or 8))
        )
        sp_cpp = mext.BeliefSearchPool(
            cfg.tables_dir, batch_size=max(512, s2_cap), num_threads=n_thr
        )
        vgrp_path = _resolve_vgrp_ckpt_path(cfg.vgrp_ckpt)
        if vgrp_path and hasattr(sp_cpp, "load_vgrp"):
            sp_cpp.load_vgrp(vgrp_path)
            print(f"[eval-search-tpu] loaded V_GRP H3GRP2: {vgrp_path}", flush=True)
        sp_bsz = int(getattr(sp_cpp, "batch_size", max(512, s2_cap)))
        s2_actor_flat_jit: Any = None
        fps_fn = getattr(mext, "flat_part_slices", None)
        sv0_probe = sp_cpp.get_slot_views(0)
        if fps_fn is not None and sp_bsz >= 16 and "flat_pub_u32" in sv0_probe:
            s2_flat_slices = fps_fn(sp_bsz, 0)
            s2_flat_total_words = int(np.asarray(sv0_probe["flat_pub_u32"]).shape[0])
            s_mt = _flat_slice_start(s2_flat_slices, "maj_tok_u16")
            s_me = _flat_slice_start(s2_flat_slices, "maj_ev_u32")
            s_md = _flat_slice_start(s2_flat_slices, "maj_desc_bk_i8")
            s_meta = _flat_slice_start(s2_flat_slices, "meta_i32")

            @jax.jit
            def _s2_actor_flat_jit(h_inf: Any, flat_u32: jax.Array) -> jax.Array:
                tok_u16 = lax.bitcast_convert_type(
                    flat_u32[s_mt : s_mt + (sp_bsz * 39 * 128) // 2], jnp.uint16
                ).reshape(sp_bsz, 39, 128)
                ev_u = flat_u32[s_me : s_me + sp_bsz * 72].reshape(sp_bsz, 72)
                db_i = lax.bitcast_convert_type(
                    flat_u32[s_md : s_md + (sp_bsz * 32 * 16) // 4], jnp.int8
                ).reshape(sp_bsz, 32, 16)
                meta_i = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + 2 * sp_bsz], jnp.int32)
                el_i = meta_i[0:sp_bsz]
                lc_safe = jnp.maximum(meta_i[sp_bsz : 2 * sp_bsz], jnp.int32(1))
                out = forward_model(
                    eval_infer_params_to_dict(h_inf),
                    hero_cfg,
                    lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                    events_u32=ev_u,
                    event_lens=el_i,
                    desc_bk=db_i,
                    legal_counts=lc_safe,
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                )
                assert out.action_logits is not None
                valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_safe[:, None]
                return jnp.argmax(
                    jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30), axis=-1
                ).astype(jnp.int32)

            s2_actor_flat_jit = _s2_actor_flat_jit
        adapter = NativeBeliefSearchAdapter(
            mext,
            pool_obj,
            sp_cpp,
            stage2_actor_fn=_s2_actor_jit,
            stage2_actor_flat_fn=s2_actor_flat_jit,
            stage2_boot_fn=_s2_boot_jit,
            actor_params=hero_inf,
            privq_boot_params=privq_boot,
            payoff=u4_np,
            sharding=sh,
            s2_cap=s2_cap,
            s2_buckets=s2_buckets,
            seed=int(cfg.seed),
            bnet_sample_fn=bnet_sample_jit,
            bnet_params=bnet_params,
        )

    if not is_cpu:
        # Pre-warm every static-shape search JIT before eval wall-clock / XProf capture.
        k_w_wu = int(cfg.k_worlds)
        g_wave_wu = max(1, int(cfg.wave_size) // k_w_wu)
        s2_cap_wu = (
            adapter.s2_cap if isinstance(adapter, NativeBeliefSearchAdapter) else int(s2_cap)
        )
        _, gather_enc_b2w_jit, stage1_post_jit, stage2_post_jit = _get_search_jits()
        (wids_wu,) = jax.device_put((np.zeros((g_wave_wu,), dtype=np.int32),), sh)
        enc_wu: Any = None
        b2w_wu: Any = None
        for bi in ext_cfg.resolve_buckets(cfg.cohort_batch):
            w_args = jax.device_put(
                (
                    np.zeros((bi, 39, 128), dtype=np.uint16),
                    np.zeros((bi, 72), dtype=np.uint32),
                    np.zeros((bi,), dtype=np.int32),
                    np.full((bi, 32, 16), -1, dtype=np.int8),
                    np.ones((bi,), dtype=np.int32),
                ),
                sh,
            )
            h_res = _hero_fwd_jit(hero_fwd_p, *w_args)
            if use_bnet and "encoded" in h_res and "b2_wait_logits" in h_res:
                enc_wu, b2w_wu = gather_enc_b2w_jit(
                    h_res["encoded"], h_res["b2_wait_logits"], wids_wu
                )
                jax.block_until_ready(enc_wu)
            else:
                jax.block_until_ready(h_res["action_logits"])
        if (
            use_bnet
            and bnet_sample_jit is not None
            and bnet_params is not None
            and enc_wu is not None
            and b2w_wu is not None
        ):
            rs_wu = np.tile(np.array([[13, 13, 13, 83]], dtype=np.int32), (g_wave_wu, 1))
            cs_wu = np.zeros((g_wave_wu, 37), dtype=np.int32)
            cs_wu[:, :30] = 4
            cs_wu[:, 30] = 2
            seed_wu, tok_bn_wu, rs_d_wu, cs_d_wu, rii_d_wu = jax.device_put(
                (
                    np.uint32(0),
                    np.zeros((g_wave_wu, 39, 128), dtype=np.uint16),
                    rs_wu,
                    cs_wu,
                    np.zeros((g_wave_wu,), dtype=np.int32),
                ),
                sh,
            )
            jax.block_until_ready(
                bnet_sample_jit(
                    bnet_params,
                    seed_wu,
                    enc_wu,
                    tok_bn_wu,
                    rs_d_wu,
                    cs_d_wu,
                    b2w_wu,
                    rii_d_wu,
                )
            )
        s1_in = jax.device_put(
            (
                np.zeros((g_wave_wu, 39, 128), dtype=np.uint16),
                np.zeros((g_wave_wu, 72), dtype=np.uint32),
                np.zeros((g_wave_wu,), dtype=np.int32),
                np.full((g_wave_wu, 32, 16), -1, dtype=np.int8),
                np.ones((g_wave_wu,), dtype=np.int32),
                np.zeros((g_wave_wu, k_w_wu, 39, 16), dtype=np.uint16),
                np.zeros((g_wave_wu, k_w_wu), dtype=np.float32),
                np.ones((g_wave_wu, k_w_wu), dtype=np.uint8),
                np.zeros((g_wave_wu, 32), dtype=np.float32),
                np.zeros((g_wave_wu, 32), dtype=np.bool_),
                np.zeros((g_wave_wu, 32), dtype=np.bool_),
                np.zeros((g_wave_wu,), dtype=np.bool_),
                np.zeros((g_wave_wu,), dtype=np.bool_),
            ),
            sh,
        )
        q_wu = stage1_fn(privq_inf, s1_in[0], s1_in[1], s1_in[2], s1_in[3], s1_in[4], s1_in[5])
        do_s2_wu = cfg.search_mode == "design_c_2stage" and int(cfg.rollout_depth) > 0
        s1_host_wu, s1_dev_wu = stage1_post_jit(
            q_wu,
            s1_in[6],
            s1_in[7],
            s1_in[8],
            s1_in[4],
            s1_in[3],
            s1_in[9],
            s1_in[10],
            s1_in[11],
            s1_in[12],
            target_ess_ratio=float(cfg.target_ess_ratio),
            tau=float(cfg.tau),
            oorasu_tau=float(cfg.oorasu_tau),
            margin_delta=float(cfg.margin_delta),
            beta_mag=float(cfg.beta_mag),
            do_stage2_esc=do_s2_wu,
            obscuro_k=int(cfg.obscuro_topk),
            obscuro_min_p=float(cfg.obscuro_min_prob),
        )
        jax.block_until_ready(s1_host_wu)
        if do_s2_wu:
            s2_buckets_wu = (
                adapter.s2_buckets
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else _resolve_s2_buckets(s2_cap_wu)
            )
            flat_fn_wu = (
                adapter.stage2_actor_flat_fn
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else None
            )
            sp_bsz_wu = (
                adapter.sp_batch_size
                if isinstance(adapter, NativeBeliefSearchAdapter)
                else s2_cap_wu
            )
            for b_wu in s2_buckets_wu:
                if flat_fn_wu is not None and b_wu == sp_bsz_wu and s2_flat_total_words > 0:
                    flat_wu = jax.device_put(np.zeros((s2_flat_total_words,), dtype=np.uint32), sh)
                    jax.block_until_ready(flat_fn_wu(hero_inf, flat_wu))
                else:
                    s2_a_in = jax.device_put(
                        (
                            np.zeros((b_wu, 39, 128), dtype=np.uint16),
                            np.zeros((b_wu, 72), dtype=np.uint32),
                            np.zeros((b_wu,), dtype=np.int32),
                            np.full((b_wu, 32, 16), -1, dtype=np.int8),
                            np.ones((b_wu,), dtype=np.int32),
                        ),
                        sh,
                    )
                    jax.block_until_ready(_s2_actor_jit(hero_inf, *s2_a_in))
                s2_b_in = jax.device_put(
                    (
                        np.zeros((b_wu, 39, 128), dtype=np.uint16),
                        np.zeros((b_wu, 39, 16), dtype=np.uint16),
                        np.zeros((b_wu, 72), dtype=np.uint32),
                        np.zeros((b_wu,), dtype=np.int32),
                        np.zeros((b_wu,), dtype=np.int32),
                    ),
                    sh,
                )
                jax.block_until_ready(_s2_boot_jit(privq_boot, *s2_b_in))
            s2_p_in = jax.device_put(
                (
                    np.zeros((g_wave_wu,), dtype=np.int32),
                    np.ones((g_wave_wu, 32), dtype=np.bool_),
                    np.zeros((g_wave_wu, k_w_wu, 32), dtype=np.float32),
                ),
                sh,
            )
            jax.block_until_ready(
                stage2_post_jit(
                    s2_p_in[0],
                    s1_in[8],
                    s1_in[4],
                    q_wu,
                    s1_dev_wu[0],
                    s1_dev_wu[1],
                    s1_dev_wu[2],
                    s1_in[9],
                    s1_in[10],
                    s1_dev_wu[3],
                    s2_p_in[1],
                    s2_p_in[2],
                    None,
                    None,
                    beta_mag=float(cfg.beta_mag),
                    obscuro_k=int(cfg.obscuro_topk),
                    obscuro_min_p=float(cfg.obscuro_min_prob),
                    stage2_rollout_blend=float(cfg.stage2_rollout_blend),
                )
            )

    coord = DesignCSearchCoordinator(
        cfg,
        actor_forward_fn=_actor_fwd_wrapper,
        stage1_privq_fn=stage1_fn,
        privq_params=privq_inf,
        search_pool=adapter,
        sharding=sh,
    )
    replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    coord.record_debug_meta = replay_on

    xprof_dir = str(cfg.profile_xprof_dir or "").strip()
    xprof_state = {"tick": 0, "active": False}

    def _hero_selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        xprof_state["tick"] += 1
        tick = xprof_state["tick"]
        if xprof_dir and tick == 14 and not xprof_state["active"]:
            jax.profiler.start_trace(xprof_dir)
            xprof_state["active"] = True
        n_hero = int(prep.get("n_hero", 0))
        if isinstance(adapter, NativeBeliefSearchAdapter):
            adapter.active_cohort = int(cohort_idx)
        lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_hero.shape[0]:
            lc_hero[n_hero:] = 0
        chosen = coord.select_actions(
            np.asarray(prep["hero_tok_pad128_u16"]),
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_hero,
            game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
        )
        if xprof_state["active"] and tick == 21:
            jax.profiler.stop_trace()
            xprof_state["active"] = False
        return np.asarray(chosen[:n_hero], dtype=np.int32)

    try:
        raw_eval = evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=dev,
            hero_params_override=hero_p_raw,
            hero_action_selector=_hero_selector,
            replay_search_meta_fn=coord.pop_last_batch_debug if replay_on else None,
        )
    finally:
        if xprof_state["active"]:
            jax.profiler.stop_trace()
            xprof_state["active"] = False

    summary = attach_search_telemetry(
        raw_eval,
        cfg,
        coord.telemetry,
    )
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 4C Design-C mega-batched TPU search evaluation."""
    ap = argparse.ArgumentParser(description="Design-C 2-stage mega-batched TPU search evaluator.")
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    choices_map: dict[str, tuple[str, ...]] = {
        "search_mode": ("0ply", "stage1_privq", "design_c_2stage"),
        "opp_type": ("mortal0308", "epsilon760", "hydra711", "v72"),
        "opp_prec": ("auto", "fp32", "tf32", "bf16"),
        "utility_mode": ("arena", "tenhou", "mean_rank"),
        "kernel_backend": ("xla", "tier15", "tier2"),
    }
    for f in fields(SearchEvalConfig):
        if f.name == "tables_dir":
            continue
        flag, choices = f"--{f.name.replace('_', '-')}", choices_map.get(f.name)
        if f.name == "opd_defensive_anchor_frac":
            ap.add_argument(
                flag,
                "--defensive-anchor-frac",
                dest="opd_defensive_anchor_frac",
                type=float,
                default=f.default,
            )
        elif f.name in ("cand_ckpt", "opp_type"):
            ap.add_argument(flag, required=True, **({"choices": choices} if choices else {}))
        elif f.name == "opp_fp32":
            ap.add_argument(flag, action="store_true")
        elif isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif choices is not None:
            ap.add_argument(flag, default=f.default, choices=choices)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    ap.add_argument("--scoped-vmem-kib", type=int, default=98304)
    ap.add_argument("--clearml-log", action="store_true")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-iter", type=int, default=0)
    ap.add_argument("--clearml-tags", default="v7.2,tpu,search,design_c,plackett_luce,aivat")
    return ap


def _print_search_summary(rec: dict[str, Any]) -> None:
    print(
        f"[eval-search-tpu] mode={rec.get('search_mode')} opp={rec.get('opp_type')} "
        f"games={rec.get('games_completed', 0)} PL120={float(rec.get('aivat_arena_pl120', 0.0)):+.2f}"
        f" +/- {float(rec.get('aivat_arena_pl120_se', 0.0)):.2f} | "
        f"hard={100.0 * float(rec.get('hard_turn_rate', 0.0)):.1f}% "
        f"tier1={100.0 * float(rec.get('tier1_resolve_rate', 1.0)):.1f}% "
        f"ov={100.0 * float(rec.get('search_override_rate', 0.0)):.1f}% "
        f"ess={float(rec.get('bayes_ess_ratio', 1.0)):.3f} "
        f"jensen={float(rec.get('jensen_gap', 0.0)):.4f} "
        f"riichi_inv={int(rec.get('riichi_invalid_worlds', 0))} "
        f"cert={int(rec.get('agari_cert_applied', 0))}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.clearml_log and not args.json_out:
        raise ValueError("--clearml-log requires --json-out <path>")

    cur = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur:
        os.environ["LIBTPU_INIT_ARGS"] = (
            f"{cur} --xla_tpu_scoped_vmem_limit_kib={int(args.scoped_vmem_kib)}".strip()
        )
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        for k, v in (
            ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
            ("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"),
            ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"),
            ("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296"),
        ):
            os.environ.setdefault(k, v)

    pkg_root = str(Path(__file__).resolve().parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

    cfg = SearchEvalConfig.from_namespace(args)
    summary = evaluate_search_tpu(cfg)
    _print_search_summary(summary)
    if args.clearml_log:
        log_script = Path(__file__).resolve().parents[2] / "scripts" / "v72_clearml_eval_log.py"
        name = (
            args.clearml_name
            or f"tpu_search_{args.search_mode}_{args.cand_arch}_vs_{args.opp_type}_s{args.seed}"
        )
        cmd = [
            sys.executable,
            str(log_script),
            "--project",
            str(args.clearml_project),
            "--name",
            name,
            "--iter",
            str(int(args.clearml_iter)),
            "--tags",
            str(args.clearml_tags),
            str(args.json_out),
        ]
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
