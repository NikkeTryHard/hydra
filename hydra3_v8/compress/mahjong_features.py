from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from hydra3_v8.compress.tableau_1d import (
    _CONST_FEATURE_EPS,
    _DEFAULT_ARENA_PAYOFF,
    _MAX_SHORTLIST,
    _TOK_ALL_SEAT_SLICE,
    _TOK_MATCH_COL_HONBA,
    _TOK_MATCH_COL_KYOTAKU,
    _TOK_MATCH_COL_ROUND_PROG,
    _TOK_MATCH_ROW,
    _TOK_OPP_SEAT_SLICE,
    _TOK_SEAT_COL_IS_DEALER,
    _TOK_SEAT_COL_SCORE,
    _TOK_TILE_COL_IS_EFFECTIVE,
    _TOK_TILE_COL_IS_OWN_WAIT,
)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


def _coerce_shortlist_faces(
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    g_sz: int,
    *,
    max_m: int | None = _MAX_SHORTLIST,
) -> np.ndarray:
    """Coerce `shortlist_tile_faces` to `[G, M]` int32 (`-1` for non-discard/pad)."""
    if isinstance(shortlist_tile_faces, np.ndarray):
        arr = np.asarray(shortlist_tile_faces, dtype=np.int32)
        if arr.ndim == 1:
            if arr.shape[0] != g_sz:
                raise ValueError(f"1D shortlist_tile_faces length {arr.shape[0]} != G={g_sz}")
            return arr[:, None]
        if arr.ndim != 2 or arr.shape[0] != g_sz:
            raise ValueError(f"shortlist_tile_faces must have shape ({g_sz}, M), got {arr.shape}")
        sliced = arr if max_m is None else arr[:, :max_m]
        return np.ascontiguousarray(sliced, dtype=np.int32)

    if len(shortlist_tile_faces) != g_sz:
        raise ValueError(f"shortlist_tile_faces length {len(shortlist_tile_faces)} != G={g_sz}")
    raw_max = max((len(row) for row in shortlist_tile_faces), default=0)
    m_max = raw_max if max_m is None else min(max_m, raw_max)
    out = np.full((g_sz, m_max), -1, dtype=np.int32)
    for g, row in enumerate(shortlist_tile_faces):
        r_arr = np.asarray(row, dtype=np.int32).reshape(-1)
        m_take = min(m_max, int(r_arr.size))
        if m_take > 0:
            out[g, :m_take] = r_arr[:m_take]
    return out


def _normalize_dealin_loss_per_shortlist(
    dealin_pts_or_tier: np.ndarray,
    faces: np.ndarray,
    valid_f: np.ndarray,
    g_sz: int,
    k_sz: int,
    m_sz: int,
) -> np.ndarray:
    """Map `dealin_pts_or_tier` (`[G, K, M]`, `[G, K, 34]`, or `[G, K, 3, 34]`) to `[G, K, M]` in `[0, 1]`."""
    d_arr = np.asarray(dealin_pts_or_tier, dtype=np.float64)
    safe_f = np.where(valid_f, faces, 0).astype(np.intp)
    if d_arr.ndim == 3 and d_arr.shape[:2] == (g_sz, k_sz) and d_arr.shape[2] == m_sz:
        raw = d_arr
    elif d_arr.ndim == 3 and d_arr.shape == (g_sz, k_sz, 34):
        raw = np.take_along_axis(d_arr, safe_f[:, None, :], axis=2)
    elif d_arr.ndim == 4 and d_arr.shape == (g_sz, k_sz, 3, 34):
        per_face = np.max(d_arr, axis=2)
        raw = np.take_along_axis(per_face, safe_f[:, None, :], axis=2)
    else:
        raise ValueError(
            f"dealin_pts_or_tier must have shape ({g_sz}, {k_sz}, {m_sz}), "
            f"({g_sz}, {k_sz}, 34), or ({g_sz}, {k_sz}, 3, 34); got {d_arr.shape}"
        )

    raw = np.where(valid_f[:, None, :] & np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
    mx = float(np.max(raw)) if raw.size > 0 else 0.0
    if mx <= 1.0:
        return raw
    if mx <= 3.0:
        return np.clip(raw / 3.0, 0.0, 1.0)
    return np.clip(raw / 16000.0, 0.0, 1.0)


def build_mahjong_compression_features_np(
    worlds_4x37: np.ndarray,
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    *,
    dealin_pts_or_tier: np.ndarray | None = None,
    max_features: int = 31,
    drop_constant: bool = True,
) -> np.ndarray:
    """Build bounded `[0, 1]` decision-relevant Mahjong features `[G, K, D]` (`D <= max_features`).

    Zero rollouts and zero extra neural-network calls; consumes already-computed
    `worlds_4x37 [G, K, 4, 37]`, `phys_u32 [G, K, 3, 4]`, `tok_h [G, 39, W]`, and
    shortlisted discard faces `[G, M]` (`M <= 4`):
      1. Per-shortlist discard (`m = 0..M-1`, up to `M=4`):
         `any_legal_ron(m)`, `hv_legal_ron(m)` (or normalized `dealin_pts_or_tier`),
         `dealer_legal_ron(m)`.
      2. Per-opponent (`o = 0..2`):
         `opp_is_tenpai(o)`, `opp_has_legal_ron(o)`, `opp_dora_plus_red(o) / 8.0`,
         `opp_wait_live(o) / 12.0`.
      3. Global / offensive availability:
         `hero_shortlist_live_wall_count(m) / 4.0` (`m = 0..M-1`),
         `any_opp_hv_ron_overall`, `multi_opp_tenpai_count / 3.0`,
         `hero_wait_wall_frac`.

    When `drop_constant=True`, columns constant across `K` on every root are dropped
    to shrink `D` (per-root constant columns are also pruned inside 1D compression).
    """
    w = np.asarray(worlds_4x37, dtype=np.uint8)
    if w.ndim != 4 or w.shape[2:] != (4, 37):
        raise ValueError(f"worlds_4x37 must have shape (G, K, 4, 37), got {w.shape}")
    g_sz, k_sz = int(w.shape[0]), int(w.shape[1])

    p_u = np.asarray(phys_u32, dtype=np.uint32)
    if p_u.shape != (g_sz, k_sz, 3, 4):
        raise ValueError(f"phys_u32 must have shape ({g_sz}, {k_sz}, 3, 4), got {p_u.shape}")

    tok = np.asarray(tok_h)
    if tok.ndim >= 1 and int(tok.shape[0]) != g_sz:
        raise ValueError(f"tok_h leading dim {tok.shape[0]} != G={g_sz}")

    max_f = max(0, int(max_features))
    faces = _coerce_shortlist_faces(shortlist_tile_faces, g_sz)
    m_sz = int(faces.shape[1])
    if g_sz == 0 or k_sz == 0 or max_f == 0:
        return np.zeros((g_sz, k_sz, 0), dtype=np.float64)

    w1 = p_u[:, :, :, 1].astype(np.uint64)
    w2 = p_u[:, :, :, 2]
    w3 = p_u[:, :, :, 3]
    lr_hi = ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    legal_ron_64 = w1 | (lr_hi << np.uint64(32))

    opp_tenpai = ((w2 >> np.uint32(4)) & np.uint32(1)) != 0
    opp_has_lr = legal_ron_64 != np.uint64(0)
    opp_wait_live = ((w2 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.float64)
    opp_dora_red = (w2 >> np.uint32(24)) & np.uint32(0xFF)
    opp_hv = (opp_dora_red >= np.uint32(3)) | ((w3 & np.uint32(3)) >= np.uint32(3))

    w_tok = int(tok.shape[-1]) if (tok.ndim == 3 and int(tok.shape[1]) >= 38) else 0
    if w_tok > _TOK_SEAT_COL_IS_DEALER:
        opp_is_dealer = _bf16_u16_to_f32(tok[:, _TOK_OPP_SEAT_SLICE, _TOK_SEAT_COL_IS_DEALER]) > 0.5
    else:
        opp_is_dealer = np.zeros((g_sz, 3), dtype=bool)

    if tok.ndim == 3 and int(tok.shape[1]) >= 34 and int(tok.shape[2]) > _TOK_TILE_COL_IS_OWN_WAIT:
        own_wait = _bf16_u16_to_f32(tok[:, 0:34, _TOK_TILE_COL_IS_OWN_WAIT]) > 0.5
        if int(tok.shape[2]) > _TOK_TILE_COL_IS_EFFECTIVE:
            eff_wait = _bf16_u16_to_f32(tok[:, 0:34, _TOK_TILE_COL_IS_EFFECTIVE]) > 0.5
            has_own = np.any(own_wait, axis=1, keepdims=True)
            hero_wait_mask = np.where(has_own, own_wait, eff_wait)
        else:
            hero_wait_mask = own_wait
    else:
        hero_wait_mask = np.zeros((g_sz, 34), dtype=bool)

    # Wall and total hidden counts per 34 tile faces in uint16 (avoids 40MB float64 cast).
    wall_34 = w[:, :, 3, :34].astype(np.uint16, copy=True)
    wall_34[:, :, 4] += w[:, :, 3, 34]
    wall_34[:, :, 13] += w[:, :, 3, 35]
    wall_34[:, :, 22] += w[:, :, 3, 36]

    tot_34 = np.sum(w[:, :, :, :34], axis=2, dtype=np.uint16)
    tot_34[:, :, 4] += np.sum(w[:, :, :, 34], axis=2, dtype=np.uint16)
    tot_34[:, :, 13] += np.sum(w[:, :, :, 35], axis=2, dtype=np.uint16)
    tot_34[:, :, 22] += np.sum(w[:, :, :, 36], axis=2, dtype=np.uint16)

    blocks: list[np.ndarray] = []

    valid_f = (faces >= 0) & (faces < 34)
    if m_sz > 0:
        safe_f_u64 = np.where(valid_f, faces, 0).astype(np.uint64)
        bit_m = np.where(valid_f, np.uint64(1) << safe_f_u64, np.uint64(0))
        ron_hit = (legal_ron_64[:, :, :, None] & bit_m[:, None, None, :]) != 0

        any_lr_m = np.any(ron_hit, axis=2).astype(np.float64)
        if dealin_pts_or_tier is not None:
            hv_lr_m = _normalize_dealin_loss_per_shortlist(
                dealin_pts_or_tier, faces, valid_f, g_sz, k_sz, m_sz
            )
        else:
            hv_lr_m = np.any(ron_hit & opp_hv[:, :, :, None], axis=2).astype(np.float64)
        dlr_lr_m = np.any(ron_hit & opp_is_dealer[:, None, :, None], axis=2).astype(np.float64)
        blocks.extend([any_lr_m, hv_lr_m, dlr_lr_m])

    # Per-opponent physics (12 features).
    blocks.extend(
        [
            opp_tenpai.astype(np.float64),
            opp_has_lr.astype(np.float64),
            np.clip(opp_dora_red.astype(np.float64) * 0.125, 0.0, 1.0),
            np.clip(opp_wait_live / 12.0, 0.0, 1.0),
        ]
    )

    # Offensive / global availability (M + 3 features).
    if m_sz > 0:
        safe_f_idx = np.where(valid_f, faces, 0).astype(np.intp)
        shortlist_wall = np.take_along_axis(wall_34, safe_f_idx[:, None, :], axis=2).astype(
            np.float64
        )
        shortlist_wall = np.where(
            valid_f[:, None, :], np.clip(shortlist_wall * 0.25, 0.0, 1.0), 0.0
        )
        blocks.append(shortlist_wall)

    any_hv_overall = np.any(opp_has_lr & opp_hv, axis=2).astype(np.float64)[:, :, None]
    multi_tenpai = (np.sum(opp_tenpai, axis=2, dtype=np.float64) / 3.0)[:, :, None]

    wait_u16 = hero_wait_mask.astype(np.uint16)
    w_in_wall = np.sum(wall_34 * wait_u16[:, None, :], axis=2, dtype=np.float64)
    w_in_tot = np.sum(tot_34 * wait_u16[:, None, :], axis=2, dtype=np.float64)
    hero_wait_frac = np.where(
        w_in_tot > 0.0,
        np.clip(w_in_wall / np.maximum(w_in_tot, 1.0), 0.0, 1.0),
        0.0,
    )[:, :, None]
    blocks.extend([any_hv_overall, multi_tenpai, hero_wait_frac])

    feats = np.concatenate(blocks, axis=2)
    if feats.shape[2] > max_f:
        feats = feats[:, :, :max_f]
    if drop_constant and feats.shape[2] > 0:
        varying = np.any(np.ptp(feats, axis=1) > _CONST_FEATURE_EPS, axis=0)
        feats = feats[:, :, varying]
    return np.ascontiguousarray(feats, dtype=np.float64)


def _soft_placement_utility_np(
    scores_4: np.ndarray,
    round_prog: np.ndarray,
    payoff: np.ndarray,
) -> np.ndarray:
    """Compute smooth Hero (`seat 0`) placement utility via pairwise logistic rank probabilities.

    For each opponent `j in {1, 2, 3}`, models `p_j = sigmoid((s_j - s_0) / sigma(round_prog))`
    and aggregates exact Poisson-binomial rank probabilities `P(rank = 0..3)` against `payoff`.
    The temperature `sigma = 1500 + 4500 * (1 - clip(round_prog, 0, 1))` sharpens toward Oorasu,
    capturing Avoid4 placement-cliff sensitivity (Deep Report #6 §13.3).
    """
    prog = np.clip(round_prog, 0.0, 1.0)
    sigma = 1500.0 + 4500.0 * (1.0 - prog)
    diff = (scores_4[..., 1:] - scores_4[..., 0:1]) / sigma[..., None]
    z = np.exp(-np.abs(diff))
    p = np.where(diff >= 0.0, 1.0, z) / (1.0 + z)
    q = 1.0 - p
    p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2]
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    r0 = q1 * q2 * q3
    r1 = p1 * q2 * q3 + q1 * p2 * q3 + q1 * q2 * p3
    r2 = p1 * p2 * q3 + p1 * q2 * p3 + q1 * p2 * p3
    r3 = p1 * p2 * p3
    return payoff[0] * r0 + payoff[1] * r1 + payoff[2] * r2 + payoff[3] * r3


def compute_per_action_settlement_control_np(
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    *,
    payoff: Sequence[float] | np.ndarray | None = _DEFAULT_ARENA_PAYOFF,
    per_world_ron_du: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cheap 1-step legal-Ron settlement control `C_a(H_j)` (`[G, K, M]` f64).

    Implements the finite-bank paired settlement control variate from Deep Report #6 §13.1
    and Lean Theorem #115 (`finite_bank_paired_settlement_residual_unbiased`), returning
    immediate 1-step placement utility deltas in the exact `u4_payoff` units of full-kyoku
    rollout returns `Y_a(H_j)` (defaulting to Arena `(1.0, 0.6, 0.0, -1.2)`).

    - When `per_world_ron_du` (`[G, K, M]`) is provided, validates and returns it directly.
    - Otherwise computes exact vectorized post-Ron 4-player score transfers (multi-ron with
      turn-order atamahane for honba/kyotaku, dealer 6x vs non-dealer 4x ceil-100 payment)
      from `phys_u32 [G, K, 3, 4]` and `tok_h [G, 39, 128]` and maps to smooth placement
      utility delta `1_{any_ron(m)} * (U_soft(sc_post, round_prog) - U_soft(sc_root, round_prog))`.
    - Invalid/padded tile faces (`< 0` or `>= 34`) map cleanly to `0.0`.
    """
    p_u = np.asarray(phys_u32, dtype=np.uint32)
    if p_u.ndim != 4 or p_u.shape[2:] != (3, 4):
        raise ValueError(f"phys_u32 must have shape (G, K, 3, 4), got {p_u.shape}")
    g_sz, k_sz = int(p_u.shape[0]), int(p_u.shape[1])

    tok = np.asarray(tok_h)
    if tok.ndim >= 1 and int(tok.shape[0]) != g_sz:
        raise ValueError(f"tok_h leading dim {tok.shape[0]} != G={g_sz}")

    pay_src = _DEFAULT_ARENA_PAYOFF if payoff is None else payoff
    pay = np.asarray(pay_src, dtype=np.float64)
    if pay.shape != (4,) or not bool(np.all(np.isfinite(pay))):
        raise ValueError(f"payoff must be 4 finite floats, got {payoff}")

    faces = _coerce_shortlist_faces(shortlist_tile_faces, g_sz, max_m=None)
    m_sz = int(faces.shape[1])

    if per_world_ron_du is not None:
        ctrl_in = np.asarray(per_world_ron_du, dtype=np.float64)
        if ctrl_in.ndim != 3 or ctrl_in.shape != (g_sz, k_sz, m_sz):
            raise ValueError(
                f"per_world_ron_du must have shape ({g_sz}, {k_sz}, {m_sz}), got {ctrl_in.shape}"
            )
        if not bool(np.all(np.isfinite(ctrl_in))):
            raise ValueError("per_world_ron_du must contain only finite values")
        return np.ascontiguousarray(ctrl_in, dtype=np.float64)

    if m_sz == 0 or g_sz == 0 or k_sz == 0:
        return np.zeros((g_sz, k_sz, m_sz), dtype=np.float64)

    tok_rows = int(tok.shape[1]) if tok.ndim == 3 else 0
    tok_cols = int(tok.shape[2]) if tok.ndim == 3 else 0
    if tok_rows >= 38 and tok_cols > _TOK_SEAT_COL_SCORE:
        scores_4 = (
            _bf16_u16_to_f32(tok[:, _TOK_ALL_SEAT_SLICE, _TOK_SEAT_COL_SCORE]).astype(np.float64)
            * 100000.0
        )
    else:
        scores_4 = np.full((g_sz, 4), 25000.0, dtype=np.float64)
    if tok_rows >= 38 and tok_cols > _TOK_SEAT_COL_IS_DEALER:
        opp_is_dealer = _bf16_u16_to_f32(tok[:, _TOK_OPP_SEAT_SLICE, _TOK_SEAT_COL_IS_DEALER]) > 0.5
    else:
        opp_is_dealer = np.zeros((g_sz, 3), dtype=bool)
    if tok_rows > _TOK_MATCH_ROW and tok_cols > _TOK_MATCH_COL_HONBA:
        honba = np.rint(
            np.maximum(
                _bf16_u16_to_f32(tok[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_HONBA]).astype(np.float64)
                * 8.0,
                0.0,
            )
        )
    else:
        honba = np.zeros((g_sz,), dtype=np.float64)
    if tok_rows > _TOK_MATCH_ROW and tok_cols > _TOK_MATCH_COL_KYOTAKU:
        kyotaku = np.rint(
            np.maximum(
                _bf16_u16_to_f32(tok[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_KYOTAKU]).astype(np.float64)
                * 4.0,
                0.0,
            )
        )
    else:
        kyotaku = np.zeros((g_sz,), dtype=np.float64)
    if tok_rows > _TOK_MATCH_ROW and tok_cols > _TOK_MATCH_COL_ROUND_PROG:
        round_prog = np.clip(
            _bf16_u16_to_f32(tok[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_ROUND_PROG]).astype(np.float64),
            0.0,
            1.0,
        )
    else:
        round_prog = np.full((g_sz,), 0.5, dtype=np.float64)

    w1 = p_u[:, :, :, 1].astype(np.uint64)
    w2 = p_u[:, :, :, 2]
    w3 = p_u[:, :, :, 3]
    lr_hi = ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    legal_ron_64 = w1 | (lr_hi << np.uint64(32))
    bp_i64 = ((w3 >> np.uint32(14)) & np.uint32(0x3FF)).astype(np.int64) * 10
    mult_i64 = np.where(opp_is_dealer[:, None, :], 6, 4).astype(np.int64)
    ron_pts = (((bp_i64 * mult_i64 + 99) // 100) * 100).astype(np.float64)

    valid_f = (faces >= 0) & (faces < 34)
    safe_f_u64 = np.where(valid_f, faces, 0).astype(np.uint64)
    bit_m = np.where(valid_f, np.uint64(1) << safe_f_u64, np.uint64(0))
    ron_hit = (legal_ron_64[:, :, :, None] & bit_m[:, None, None, :]) != 0
    any_ron = np.any(ron_hit, axis=2)

    # Turn-order atamahane (`o = 0, 1, 2` = shimocha, toimen, kamicha) for honba + kyotaku.
    fr0 = ron_hit[:, :, 0, :]
    fr1 = ron_hit[:, :, 1, :] & (~fr0)
    fr2 = ron_hit[:, :, 2, :] & (~fr0) & (~ron_hit[:, :, 1, :])
    first_ron = np.stack((fr0, fr1, fr2), axis=2)

    honba_pts = (honba * 300.0)[:, None, None]
    kyo_pts = (kyotaku * 1000.0)[:, None, None]
    opp_base_gain = np.where(ron_hit, ron_pts[:, :, :, None], 0.0)
    hero_pay = np.sum(opp_base_gain, axis=2) + np.where(any_ron, honba_pts, 0.0)
    opp_gain = opp_base_gain + np.where(
        first_ron, honba_pts[:, :, None, :] + kyo_pts[:, :, None, :], 0.0
    )

    sc_post = np.empty((g_sz, k_sz, m_sz, 4), dtype=np.float64)
    sc_post[:, :, :, 0] = scores_4[:, None, None, 0] - hero_pay
    sc_post[:, :, :, 1:] = scores_4[:, None, None, 1:] + np.swapaxes(opp_gain, 2, 3)

    u_root = _soft_placement_utility_np(scores_4, round_prog, pay)
    u_post = _soft_placement_utility_np(sc_post, round_prog[:, None, None], pay)
    return np.ascontiguousarray(
        np.where(any_ron, u_post - u_root[:, None, None], 0.0), dtype=np.float64
    )


def build_action_diff_compression_features_np(
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    *,
    payoff: Sequence[float] | np.ndarray | None = _DEFAULT_ARENA_PAYOFF,
    per_world_ron_du: np.ndarray | None = None,
    incumbent_col: int = 0,
    has_non_discard: np.ndarray | Sequence[bool] | bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cheap settlement placement control differences `C_{ab}(H)` (Deep Report #6 §13 & §14.5).

    Defaults to Arena `(1.0, 0.6, 0.0, -1.2)` (exact affine equivalent of PL120
    `(90, 50, -10, -130)`, matching `payoff_vector("arena")`, Lean Theorem #115).

    Returns `(phi_diff [G, K, D_diff] f64, ctrl_all [G, K, M] f64)`:
      - Delegates `ctrl_all` directly to `compute_per_action_settlement_control_np`.
      - Forms paired control differences `phi_diff[..., j] = ctrl_all[..., c] - ctrl_all[..., inc]`
        for every `c != incumbent_col` (`M=4 -> 3` cols, rank `<= 4`; `M=2 -> 1` col, rank `<= 2`).
      - When `has_non_discard` marks a root mixing discard and non-discard actions whose
        `shortlist_tile_faces` row has no `-1` pad column, appends the `0 - C_inc` control
        column for those roots (zero-padded on non-mixed roots; omitted with bit-exact parity
        when all shortlist actions are discards).
    """
    ctrl_all = compute_per_action_settlement_control_np(
        phys_u32,
        tok_h,
        shortlist_tile_faces,
        payoff=payoff,
        per_world_ron_du=per_world_ron_du,
    )
    g_sz, k_sz, m_sz = int(ctrl_all.shape[0]), int(ctrl_all.shape[1]), int(ctrl_all.shape[2])
    if m_sz == 0:
        return np.zeros((g_sz, k_sz, 0), dtype=np.float64), ctrl_all
    inc = int(incumbent_col)
    if not (0 <= inc < m_sz):
        raise ValueError(f"incumbent_col {incumbent_col} out of range for M={m_sz}")
    other_cols = [c for c in range(m_sz) if c != inc]

    need_zero: np.ndarray | None = None
    if has_non_discard is not None and g_sz > 0:
        if isinstance(has_non_discard, (bool, np.bool_)):
            mix_mask = np.full((g_sz,), bool(has_non_discard), dtype=bool)
        else:
            mix_mask = np.asarray(has_non_discard, dtype=bool)
            if mix_mask.shape != (g_sz,):
                raise ValueError(
                    f"has_non_discard must be a bool or shape ({g_sz},), got {mix_mask.shape}"
                )
        if bool(np.any(mix_mask)):
            faces = _coerce_shortlist_faces(shortlist_tile_faces, g_sz, max_m=None)
            inc_valid = (faces[:, inc] >= 0) & (faces[:, inc] < 34)
            has_pad_other = (
                np.any((faces[:, other_cols] < 0) | (faces[:, other_cols] >= 34), axis=1)
                if other_cols
                else np.zeros((g_sz,), dtype=bool)
            )
            nz = mix_mask & inc_valid & (~has_pad_other)
            if bool(np.any(nz)):
                need_zero = nz

    if not other_cols:
        if need_zero is None:
            return np.zeros((g_sz, k_sz, 0), dtype=np.float64), ctrl_all
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, inc], 0.0)[:, :, None]
        return np.ascontiguousarray(zero_diff, dtype=np.float64), ctrl_all

    phi_diff = ctrl_all[:, :, other_cols] - ctrl_all[:, :, inc : inc + 1]
    if need_zero is not None:
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, inc], 0.0)[:, :, None]
        phi_diff = np.concatenate((phi_diff, zero_diff), axis=-1)
    return np.ascontiguousarray(phi_diff, dtype=np.float64), ctrl_all
