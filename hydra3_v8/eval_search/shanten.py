"""Pure-NumPy shanten, wait-mask, genbutsu, and Riichi helper routines."""

from __future__ import annotations

import functools
import math

import numpy as np

from hydra3_v8.eval_search.constants import (
    _BIT_POWERS_34,
    _FURITEN_RIICHI_LL_PENALTY,
    _GENBUTSU_COLS,
    _ORPHAN_BITS,
    _ORPHAN_FACES,
)
from hydra3_v8.eval_search.numerics import _tok_to_f32_np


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
    del zone_sz
    k_main = max(0, k_w - max(0, int(def_count)))
    if b1_probs is not None and def_count > 0 and 0 < k_main < k_w and def_temp > 1.0:
        b1_f32 = np.asarray(b1_probs, dtype=np.float32)
        log_b1 = np.log(
            np.where(
                np.isfinite(b1_f32),
                np.maximum(b1_f32, np.float32(1.0e-6)),
                np.float32(1.0e-6),
            )
        )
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
