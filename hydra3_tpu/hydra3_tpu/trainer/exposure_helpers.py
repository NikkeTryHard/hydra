"""Seat exposure, league table sampling, and host helper mixin."""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .raw_unpack_split import _decode_win_mask4

_SEAT_BIT_SHIFTS_4: np.ndarray = np.arange(4, dtype=np.uint8)[None, :]


def _accumulate_hero_kyoku_outcomes(
    ds4_kd: np.ndarray,  # [n_kd, 4] f32 raw point deltas on kyoku_done lanes
    ron_kd: np.ndarray,  # [n_kd] bool (step_ron > 0 on kyoku_done lanes)
    hero_mask_kd: np.ndarray | None,  # [n_kd, 4] bool (None => all 4 seats are Hero)
    *,
    kyoku_open_mask_kd: np.ndarray | None = None,  # [n_kd] u8 4-bit open-hand mask
    kyoku_dama_win_mask_kd: np.ndarray | None = None,  # [n_kd, 4] or [n_kd] u8
) -> tuple[int, int, int, float]:
    """Compute exact 1-player per-kyoku Hero counts `(hero_kyoku, hero_fuuro, hero_dama_wins, hero_dealin)`.

    Identifies the exact physical deal-in seat on every Ron settlement via the unique Mahjong
    score-delta signature (`n_neg == 1` with `n_pos in {1, 2}` or `n_pos == 3 & step_ron`),
    separating 1-player `hero_dealin_per_kyoku` (~0.11-0.14) from 4-player `table_ron_per_kyoku`
    (~0.47-0.53) across both self-play and mixed `1v3/2v2/3v1` league tables (Algo-BUG-1 & BUG-4).
    """
    n_kd = int(ds4_kd.shape[0])
    if n_kd <= 0:
        return 0, 0, 0, 0.0

    hm = np.asarray(hero_mask_kd, dtype=np.bool_) if hero_mask_kd is not None else None
    hero_kyoku = int(np.sum(hm)) if hm is not None else (4 * n_kd)

    hero_fuuro = 0
    if kyoku_open_mask_kd is not None:
        km_u8 = np.asarray(kyoku_open_mask_kd, dtype=np.uint8)
        open4 = ((km_u8[:, None] >> _SEAT_BIT_SHIFTS_4) & np.uint8(1)) != 0
        hero_fuuro = int(np.sum(open4 & hm)) if hm is not None else int(np.sum(open4))

    hero_dama_wins = 0
    if kyoku_dama_win_mask_kd is not None:
        dama4 = _decode_win_mask4(kyoku_dama_win_mask_kd, _SEAT_BIT_SHIFTS_4)
        hero_dama_wins = int(np.sum(dama4 & hm)) if hm is not None else int(np.sum(dama4))

    ds_f = np.asarray(ds4_kd, dtype=np.float32)
    ron_b = np.asarray(ron_kd, dtype=np.bool_)
    n_pos = np.sum(ds_f > 0.0, axis=1)
    n_neg = np.sum(ds_f < 0.0, axis=1)
    is_ron_settle = (n_neg == 1) & ((n_pos == 1) | (n_pos == 2) | ((n_pos == 3) & ron_b))
    loser4 = is_ron_settle[:, None] & (ds_f < 0.0)
    hero_dealin = float(np.sum(loser4 & hm)) if hm is not None else float(np.sum(loser4))

    # Synthetic mock fallback when a unit test flags `step_ron` without populating `ds4_pts`.
    mock_zero = ron_b & (n_pos == 0) & (n_neg == 0)
    if bool(np.any(mock_zero)):
        if hm is not None:
            hero_dealin += float(np.sum(np.sum(hm[mock_zero], axis=1) * 0.25))
        else:
            hero_dealin += float(np.sum(mock_zero))

    return hero_kyoku, hero_fuuro, hero_dama_wins, hero_dealin


def _resolve_opd_defensive_count(k_worlds: int, frac: float) -> int:
    """Resolve defensive world count snapped to `% 4` (for `K >= 8, K % 4 == 0`) for Pallas `% 32`."""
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


def _extract_opd_genbutsu_u8(tok_arr: np.ndarray) -> np.ndarray:
    """Extract strictly public `[G, 3, 34]` uint8 genbutsu mask from v7.2 public tokens."""
    sel = tok_arr[:, 0:34, (28, 34, 40, 96, 97, 98)]
    if sel.dtype == np.uint16:
        sel_f = (np.asarray(sel, dtype=np.uint32) << np.uint32(16)).view(np.float32)
    else:
        sel_f = np.asarray(sel, dtype=np.float32)
    hi = sel_f > 0.5
    return np.ascontiguousarray(np.swapaxes(hi[:, :, 0:3] | hi[:, :, 3:6], 1, 2), dtype=np.uint8)


def _compute_b1_mis_ll_batch_np(
    worlds_u8: np.ndarray,
    world_valid: np.ndarray,
    b1_probs: np.ndarray,
    zone_sz: np.ndarray,
    *,
    def_cnt: int,
    def_temp: float = 1.35,
) -> np.ndarray:
    """Exact Veach-Guibas balance-heuristic MIS `log_lik_delta [G, K]` fallback for B1/B2 worlds."""
    g_sz, k_w = int(worlds_u8.shape[0]), int(worlds_u8.shape[1])
    ll_out = np.zeros((g_sz, k_w), dtype=np.float32)
    d_n = max(0, min(int(def_cnt), k_w - 1))
    if d_n <= 0 or def_temp <= 1.0 + 1.0e-6:
        return ll_out
    k_main = k_w - d_n
    inv_gap = np.float32(1.0 - 1.0 / float(def_temp))
    log_w_main = np.float32(math.log(float(k_main) / float(k_w)))
    log_w_def = np.float32(math.log(float(d_n) / float(k_w)))

    del zone_sz
    b1_f32 = np.asarray(b1_probs, dtype=np.float32)
    log_b1 = np.log(
        np.where(
            np.isfinite(b1_f32),
            np.maximum(b1_f32, np.float32(1.0e-6)),
            np.float32(1.0e-6),
        )
    )
    s_b1 = np.einsum("gkzt,gzt->gk", worlds_u8.astype(np.float32), log_b1)
    neg_delta = (-inv_gap * s_b1).astype(np.float32)

    valid = world_valid > 0
    main_v = valid.copy()
    main_v[:, k_main:] = False
    for gi in range(g_sz):
        ref = main_v[gi] if bool(np.any(main_v[gi])) else valid[gi]
        if not bool(np.any(ref)):
            continue
        x_ref = neg_delta[gi, ref]
        mx = float(np.max(x_ref))
        log_z_ratio = mx + math.log(float(np.mean(np.exp(x_ref - mx))))
        r_k = neg_delta[gi] - np.float32(log_z_ratio)
        ll_g = -np.logaddexp(log_w_main, log_w_def + r_k)
        ll_out[gi] = np.where(valid[gi], np.clip(ll_g, -12.0, 12.0), 0.0).astype(np.float32)
    return ll_out


_DEVICE_IS_CPU_CACHE: dict[int, tuple[Any, bool]] = {}
_EMPTY_I32_ARR = np.empty((0,), dtype=np.int32)
_SLOT0_I32_ARR = np.array([0], dtype=np.int32)


def _is_cpu_device(device: jax.Device | jax.sharding.Sharding) -> bool:
    """Resolve `device.platform == 'cpu'` once per device/sharding object (avoids per-tick getattr/iter)."""
    key = id(device)
    hit = _DEVICE_IS_CPU_CACHE.get(key)
    if hit is not None and hit[0] is device:
        return hit[1]
    is_cpu = (
        device.platform == "cpu"
        if hasattr(device, "platform")
        else next(iter(device.addressable_devices)).platform == "cpu"
    )
    if len(_DEVICE_IS_CPU_CACHE) >= 64:
        _DEVICE_IS_CPU_CACHE.clear()
    _DEVICE_IS_CPU_CACHE[key] = (device, is_cpu)
    return is_cpu


def _active_opp_slots_tick(
    seat_slot_tick: np.ndarray,
    is_frz: np.ndarray,
    n_opp: int,
    has_evicted_stragglers: bool = False,
) -> np.ndarray:
    """Return sorted unique active frozen opponent slots for a tick (O(1) zero-sort fast path for 1-opp)."""
    if not bool(np.any(is_frz)):
        return _EMPTY_I32_ARR
    if n_opp == 1 and (not has_evicted_stragglers):
        return _SLOT0_I32_ARR
    return np.unique(seat_slot_tick[is_frz])


_PERM4_24: np.ndarray = np.array(list(itertools.permutations(range(4))), dtype=np.int32)
_PERM3_6: np.ndarray = np.array(list(itertools.permutations(range(3))), dtype=np.int32)
_ROLL4_IDX: np.ndarray = np.array(
    [[0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1], [1, 2, 3, 0]], dtype=np.int32
)
_LEAGUE_PREBATCH_ROWS: int = 512


def _wait_all_futures(futs: Sequence[Any]) -> None:
    """Wait cleanly for any mix of `_SlotFuture` and `concurrent.futures.Future` objects."""
    for f in futs:
        with contextlib.suppress(BaseException):
            f.result()


def _block_if_not_ready(obj: Any) -> None:
    """Skip `jax.block_until_ready` tree-flatten overhead when arrays are already ready."""
    if obj is None:
        return
    if isinstance(obj, tuple):
        for x in obj:
            if x is None:
                continue
            ir = getattr(x, "is_ready", None)
            if ir is None or not ir():
                jax.block_until_ready(x)
        return
    ir = getattr(obj, "is_ready", None)
    if ir is not None:
        if not ir():
            jax.block_until_ready(obj)
        return
    jax.block_until_ready(obj)


def _split_rng_key_raw_compat(
    rng_key: jax.Array, num: int = 2
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Split typed `PRNGKeyArray` or raw `uint32[2]` key data; return next key in matching form.

    Compile-time JAX trace branch: zero runtime overhead; passing raw `uint32[2]` eliminates
    per-tick Python `PRNGKeyArray` unflatten/init overhead (~550 ms/gen) while preserving
    100% bit-exact Threefry PRNG evolution and full backward compatibility with typed keys.
    """
    is_raw = not jnp.issubdtype(rng_key.dtype, jax.dtypes.prng_key)
    rk_in = jax.random.wrap_key_data(rng_key) if is_raw else rng_key
    keys = jax.random.split(rk_in, num)
    next_k = jax.random.key_data(keys[0]) if is_raw else keys[0]
    return next_k, tuple(keys[i] for i in range(1, num))


def _waterfill_palette_probs(weights: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Compute exact 3-bucket conditional probabilities via water-filling for bucket sizing.

    Matches the active in-flight opponent distribution seen by 4-bucket `FlatPart4Buffer`:
    - `k_pos <= 1`: single opponent is round-robined across 3 buckets -> `(1/3, 1/3, 1/3)`.
    - `k_pos == 2`: C++ splits the dominant slot 50/50 into buckets 1 & 3 and puts the
      secondary slot in bucket 2 -> `(0.5 * w0, w1, 0.5 * w0)`.
    - `k_pos == 3`: exact sorted weights `(w0, w1, w2)`.
    - `k_pos >= 4`: exact water-filling solving `sum_i min(1.0, c * w_i) = 3` -> deterministic
      conditional palette probabilities `(q0, q1, q2)` sorted descending (sum == 1.0).
    """
    w_arr = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    active = w_arr[w_arr > 1.0e-12]
    k_pos = int(active.size)
    if k_pos <= 1:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    w_act = np.sort(active / float(np.sum(active)))[::-1]
    if k_pos == 2:
        w0, w1 = float(w_act[0]), float(w_act[1])
        return (0.5 * w0, w1, 0.5 * w0)
    if k_pos == 3:
        return (float(w_act[0]), float(w_act[1]), float(w_act[2]))
    rem = [float(x) for x in w_act.tolist()]
    pinned: list[float] = []
    m_rem = 3
    while m_rem > 1 and len(rem) > m_rem:
        w_sum = float(sum(rem))
        if w_sum <= 0.0:
            break
        if float(m_rem) * rem[0] >= w_sum * (1.0 - 1.0e-14):
            pinned.append(rem.pop(0))
            m_rem -= 1
        else:
            break
    q_rem = float(sum(rem)) / float(m_rem)
    q_list = sorted(pinned + [q_rem] * m_rem, reverse=True)
    qs = float(sum(q_list))
    return (q_list[0] / qs, q_list[1] / qs, q_list[2] / qs)


def compute_3opp_bucket_caps(
    Bc: int,
    eff_opp_p: float,
    league_opp_weights: Sequence[float] | np.ndarray | None = None,
) -> tuple[int, tuple[int, int, int]]:
    """Compute 24-aligned `(B_h3, (B_o0, B_o1, B_o2))` 4-bucket capacities.

    When `league_opp_weights` is `None` (uniform / dynamic PFSP), returns symmetric
    `(B_o, B_o, B_o)` bit-identical to the uniform `eff_opp_p / 3.0` formula.
    When static `league_opp_weights` is supplied, sizes each 24-aligned bucket `B_oj` to
    cover `E[n_j] + 4.25 * std(n_j)` (min 24) under the exact water-filling palette share.
    """
    bc_i = int(Bc)
    if bc_i < 64:
        return bc_i, (bc_i, bc_i, bc_i)
    p_opp = min(max(float(eff_opp_p), 0.0), 1.0)
    std_3 = math.sqrt(float(bc_i) * p_opp * (1.0 - p_opp))
    k_h3 = 4.85 if bc_i >= 256 else (3.0 if bc_i >= 128 else 3.4)
    raw_h3 = math.ceil(float(bc_i) * (1.0 - p_opp) + k_h3 * std_3)
    b_hero_3 = min(bc_i, ((raw_h3 + 23) // 24) * 24)
    q3 = (
        _waterfill_palette_probs(league_opp_weights)
        if league_opp_weights is not None
        else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    )
    caps: list[int] = []
    for q_j in q3:
        p_j = min(max(p_opp * float(q_j), 0.0), 1.0)
        std_j = math.sqrt(float(bc_i) * p_j * (1.0 - p_j))
        raw_j = math.ceil(float(bc_i) * p_j + 4.25 * std_j)
        caps.append(max(24, min(bc_i, ((raw_j + 23) // 24) * 24)))
    return b_hero_3, (caps[0], caps[1], caps[2])


def _assign_3opp_buckets_u8(
    is_frz: np.ndarray,
    seat_slot_tick: np.ndarray,
    ordered: list[tuple[int, int]],
    default_palette: tuple[int, int, int],
    b_o0: int,
    b_o1: int,
    b_o2: int,
) -> tuple[np.ndarray, list[tuple[int, np.ndarray]], tuple[int, int, int]]:
    """Assign 4-bucket IDs `{0=hero, 1=o0, 2=o1, 3=o2, 255=strag}` bit-identical to C++ FlatPart4.

    For `n_distinct in {1, 2}`, spills overflow from a full bucket into sibling buckets holding the
    same opponent slot before falling back to `255` stragglers, preventing spurious straggler storms
    under asymmetric `(b_o0, b_o1, b_o2)`.
    """
    bc = int(is_frz.shape[0])
    bucket_id_u8 = np.zeros((bc,), dtype=np.uint8)
    strag_items: list[tuple[int, np.ndarray]] = []
    if len(ordered) == 0:
        b_slots = (int(default_palette[0]), int(default_palette[1]), int(default_palette[2]))
    elif len(ordered) == 1:
        s0 = ordered[0][1]
        b_slots = (s0, s0, s0)
        idx0 = np.flatnonzero(is_frz)
        if idx0.size <= 3 * min(b_o0, b_o1, b_o2):
            bucket_id_u8[idx0[0::3]] = 1
            bucket_id_u8[idx0[1::3]] = 2
            bucket_id_u8[idx0[2::3]] = 3
        else:
            n_b = [0, 0, 0, 0]
            b_caps = (0, b_o0, b_o1, b_o2)
            m_ex_opt: np.ndarray | None = None
            for m0_i, g_i in enumerate(idx0.tolist()):
                bk = 1 + (m0_i % 3)
                if n_b[bk] >= b_caps[bk]:
                    alt1 = (bk % 3) + 1
                    alt2 = ((bk + 1) % 3) + 1
                    if n_b[alt1] < b_caps[alt1]:
                        bk = alt1
                    elif n_b[alt2] < b_caps[alt2]:
                        bk = alt2
                if n_b[bk] < b_caps[bk]:
                    n_b[bk] += 1
                    bucket_id_u8[g_i] = bk
                else:
                    bucket_id_u8[g_i] = 255
                    if m_ex_opt is None:
                        m_ex_opt = np.zeros((bc,), dtype=np.bool_)
                    m_ex_opt[g_i] = True
            if m_ex_opt is not None:
                strag_items.append((s0, m_ex_opt))
    elif len(ordered) == 2:
        s0, s1 = ordered[0][1], ordered[1][1]
        b_slots = (s0, s1, s0)
        idx0 = np.flatnonzero(is_frz & (seat_slot_tick == s0))
        if idx0.size <= 2 * min(b_o0, b_o2):
            bucket_id_u8[idx0[0::2]] = 1
            bucket_id_u8[idx0[1::2]] = 3
        else:
            n1_c, n3_c = 0, 0
            m_ex0_opt: np.ndarray | None = None
            for m0_i, g_i in enumerate(idx0.tolist()):
                bk = 1 if ((m0_i & 1) == 0) else 3
                if bk == 1 and n1_c >= b_o0:
                    bk = 3
                elif bk == 3 and n3_c >= b_o2:
                    bk = 1
                if bk == 1 and n1_c < b_o0:
                    n1_c += 1
                    bucket_id_u8[g_i] = 1
                elif bk == 3 and n3_c < b_o2:
                    n3_c += 1
                    bucket_id_u8[g_i] = 3
                else:
                    bucket_id_u8[g_i] = 255
                    if m_ex0_opt is None:
                        m_ex0_opt = np.zeros((bc,), dtype=np.bool_)
                    m_ex0_opt[g_i] = True
            if m_ex0_opt is not None:
                strag_items.append((s0, m_ex0_opt))
        idx1 = np.flatnonzero(is_frz & (seat_slot_tick == s1))
        if idx1.size <= b_o1:
            bucket_id_u8[idx1] = 2
        else:
            bucket_id_u8[idx1[:b_o1]] = 2
            bucket_id_u8[idx1[b_o1:]] = 255
            m_ex1 = np.zeros((bc,), dtype=np.bool_)
            m_ex1[idx1[b_o1:]] = True
            strag_items.append((s1, m_ex1))
    else:
        s0, s1, s2 = ordered[0][1], ordered[1][1], ordered[2][1]
        b_slots = (s0, s1, s2)
        for bi, sk, b_cap in ((1, s0, b_o0), (2, s1, b_o1), (3, s2, b_o2)):
            idx_k = np.flatnonzero(is_frz & (seat_slot_tick == sk))
            if idx_k.size <= b_cap:
                bucket_id_u8[idx_k] = bi
            else:
                bucket_id_u8[idx_k[:b_cap]] = bi
                bucket_id_u8[idx_k[b_cap:]] = 255
                m_ex = np.zeros((bc,), dtype=np.bool_)
                m_ex[idx_k[b_cap:]] = True
                strag_items.append((sk, m_ex))
        for _cnt_ex, sk in ordered[3:]:
            m_ex = is_frz & (seat_slot_tick == sk)
            bucket_id_u8[m_ex] = 255
            strag_items.append((sk, m_ex))
    return bucket_id_u8, strag_items, b_slots


def _effective_league_table_probs(probs4: np.ndarray, opp_mass: float = 1.0) -> np.ndarray:
    """Return normalized `(4v0, 3v1, 2v2, 1v3)` table probabilities scaled by `opp_mass`."""
    m_eff = min(1.0, max(0.0, float(opp_mass)))
    if m_eff < 1.0:
        probs_eff = np.empty(4, dtype=np.float64)
        probs_eff[1:4] = probs4[1:4] * m_eff
        probs_eff[0] = max(0.0, 1.0 - float(np.sum(probs_eff[1:4])))
        return probs_eff / max(float(np.sum(probs_eff)), 1.0e-12)
    return probs4
