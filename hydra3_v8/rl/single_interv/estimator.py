"""Deep Report #5 single-intervention gate policy and PPO/GAE estimator (Theorems 84, 86-88).

Pure-NumPy balanced binary-gate exploratory policy, strict MahCu Riichi/dama pair matching,
four-policy external PPO surrogate, and prefix-weighted 4-seat semi-MDP GAE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from hydra3_v8.rl.single_interv.scheduler import (
    ACTION_DISCARD_FIRST,
    ACTION_DISCARD_LAST,
    ACTION_RIICHI_DISCARD_FIRST,
    ACTION_RIICHI_DISCARD_LAST,
    ACTION_RIICHI_TSUMOGIRI,
    ACTION_RON,
    ACTION_TSUMO,
    ACTION_TSUMOGIRI,
    tile37_is_red,
    tile37_to_face,
)


class BalancedGatePolicy(NamedTuple):
    """Exact balanced binary-gate exploratory policy and coordinates (§2.4, Thm 86).

    Unpacks directly as `(b, m, p, z)` and exposes `.fisher` / `.H = m * p * (1 - p)`.
    """

    b: np.ndarray
    m: np.ndarray
    p: np.ndarray
    z: np.ndarray

    @property
    def fisher(self) -> np.ndarray:
        """Exact partial-action-group Fisher information `F_z = H = m * p * (1 - p)`."""
        return np.asarray(
            self.m * np.exp(-np.logaddexp(0.0, -self.z) - np.logaddexp(0.0, self.z)),
            dtype=np.float64,
        )

    @property
    def H(self) -> np.ndarray:
        """Alias for partial-action-group Fisher curvature `H = m * p * (1 - p)`."""
        return self.fisher

    @property
    def log_pi0_g0(self) -> np.ndarray:
        """Exact `log pi_0(G_0) = log(m * (1 - p))`."""
        return np.asarray(np.log(self.m) - np.logaddexp(0.0, self.z), dtype=np.float64)

    @property
    def log_pi0_g1(self) -> np.ndarray:
        """Exact `log pi_0(G_1) = log(m * p)`."""
        return np.asarray(np.log(self.m) - np.logaddexp(0.0, -self.z), dtype=np.float64)


def build_balanced_gate_policy(
    pi0: np.ndarray,
    mask_g0: np.ndarray,
    mask_g1: np.ndarray,
) -> BalancedGatePolicy:
    """Build exact balanced partial-group exploratory policy `(b, m, p, z)` (§2.4, Thm 86).

    For disjoint nonempty action groups `G_0, G_1` with positive ordinary masses
    `pi_0(G_0) > 0` and `pi_0(G_1) > 0`:
      - `b(a) = 0.5 * pi_0(a) / pi_0(G_0)` on `G_0`,
      - `b(a) = 0.5 * pi_0(a) / pi_0(G_1)` on `G_1`,
      - `b(a) = 0` outside `G_0 U G_1`,
      - `m = pi_0(G_0) + pi_0(G_1)`, `p = pi_0(G_1) / m`, `z = log(p / (1 - p))`.
    """
    pi = np.asarray(pi0, dtype=np.float64)
    g0 = np.asarray(mask_g0, dtype=bool)
    g1 = np.asarray(mask_g1, dtype=bool)
    if pi.ndim < 1 or g0.shape != pi.shape or g1.shape != pi.shape:
        raise ValueError(
            f"pi0 {pi.shape}, mask_g0 {g0.shape}, and mask_g1 {g1.shape} must have matching "
            "shapes with ndim >= 1"
        )
    if bool(np.any(~np.isfinite(pi))) or bool(np.any(pi < 0.0)):
        raise ValueError("pi0 must contain finite nonnegative probabilities")
    if bool(np.any(g0 & g1)):
        raise ValueError("Gate action masks mask_g0 and mask_g1 must be strictly disjoint")

    m0 = np.sum(np.where(g0, pi, 0.0), axis=-1)
    m1 = np.sum(np.where(g1, pi, 0.0), axis=-1)
    if bool(np.any(m0 <= 0.0)) or bool(np.any(m1 <= 0.0)):
        raise ValueError("Both gate groups G_0 and G_1 must have strictly positive pi0 mass")

    m = np.asarray(m0 + m1, dtype=np.float64)
    p = np.asarray(m1 / m, dtype=np.float64)
    z = np.asarray(np.log(m1) - np.log(m0), dtype=np.float64)

    m0_exp = np.expand_dims(m0, axis=-1)
    m1_exp = np.expand_dims(m1, axis=-1)
    b = np.where(g1, 0.5 * pi / m1_exp, np.where(g0, 0.5 * pi / m0_exp, 0.0))
    return BalancedGatePolicy(b=b, m=m, p=p, z=z)


def partial_gate_policy_from_z(
    z: np.ndarray | float,
    m: np.ndarray | float,
    c0: np.ndarray,
    c1: np.ndarray,
    pi_out: np.ndarray,
    mask_g0: np.ndarray,
    mask_g1: np.ndarray,
) -> np.ndarray:
    """Evaluate `pi_z` holding `m`, `pi_out`, and conditionals `c0, c1` fixed (Thm 86)."""
    g0 = np.asarray(mask_g0, dtype=bool)
    g1 = np.asarray(mask_g1, dtype=bool)
    if bool(np.any(g0 & g1)):
        raise ValueError("mask_g0 and mask_g1 must be strictly disjoint")
    zf = np.asarray(z, dtype=np.float64)
    mf = np.asarray(m, dtype=np.float64)
    p = np.exp(-np.logaddexp(0.0, -zf))
    one_minus_p = np.exp(-np.logaddexp(0.0, zf))
    p_exp = np.expand_dims(p, axis=-1) if g0.ndim > p.ndim else p
    omp_exp = np.expand_dims(one_minus_p, axis=-1) if g0.ndim > one_minus_p.ndim else one_minus_p
    m_exp = np.expand_dims(mf, axis=-1) if g0.ndim > mf.ndim else mf
    return np.where(
        g1,
        m_exp * p_exp * np.asarray(c1, dtype=np.float64),
        np.where(
            g0,
            m_exp * omp_exp * np.asarray(c0, dtype=np.float64),
            np.asarray(pi_out, dtype=np.float64),
        ),
    )


def partial_gate_score(
    mask_g0: np.ndarray,
    mask_g1: np.ndarray,
    p: np.ndarray | float,
) -> np.ndarray:
    """Exact gate log-policy score `d/dz log pi_z(a)`: `1-p` on G1, `-p` on G0, `0` outside."""
    g0 = np.asarray(mask_g0, dtype=bool)
    g1 = np.asarray(mask_g1, dtype=bool)
    if bool(np.any(g0 & g1)):
        raise ValueError("mask_g0 and mask_g1 must be strictly disjoint")
    pf = np.asarray(p, dtype=np.float64)
    p_exp = np.expand_dims(pf, axis=-1) if g0.ndim > pf.ndim else pf
    return np.where(g1, 1.0 - p_exp, np.where(g0, -p_exp, 0.0))


@dataclass(frozen=True)
class StrictRiichiDamaMatch:
    """Strict Riichi/dama discard-pair match preserving face, red-5, and provenance (§2.4)."""

    pairs: tuple[tuple[int, int], ...] | tuple[tuple[tuple[int, int], ...], ...]
    eligible: np.ndarray
    selected_dama_slot: np.ndarray
    selected_riichi_slot: np.ndarray
    mask_g0: np.ndarray
    mask_g1: np.ndarray
    all_dama_mask: np.ndarray
    all_riichi_mask: np.ndarray


def _decode_mahcu_discard_attributes(
    cand_action_ids: np.ndarray,
    drawn_tile37: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode MahCu v7.1+ external action IDs into strict Riichi/dama attributes."""
    aids = np.asarray(cand_action_ids, dtype=np.int64)
    is_ted_dama = (aids >= ACTION_DISCARD_FIRST) & (aids <= ACTION_DISCARD_LAST)
    is_tsu_dama = aids == ACTION_TSUMOGIRI
    is_ted_rii = (aids >= ACTION_RIICHI_DISCARD_FIRST) & (aids <= ACTION_RIICHI_DISCARD_LAST)
    is_tsu_rii = aids == ACTION_RIICHI_TSUMOGIRI

    is_discard = is_ted_dama | is_tsu_dama | is_ted_rii | is_tsu_rii
    is_riichi = is_ted_rii | is_tsu_rii
    is_tsumogiri = is_tsu_dama | is_tsu_rii
    is_win = (aids == ACTION_TSUMO) | (aids == ACTION_RON)

    ted_tile37 = np.where(
        is_ted_dama, aids, np.where(is_ted_rii, aids - ACTION_RIICHI_DISCARD_FIRST, -1)
    )
    if drawn_tile37 is not None:
        dt = np.asarray(drawn_tile37, dtype=np.int64)
        dt_b = np.broadcast_to(dt[:, None] if dt.ndim == 1 and aids.ndim == 2 else dt, aids.shape)
        tile37 = np.where(is_tsumogiri, dt_b, ted_tile37)
        face = np.where(is_discard, tile37_to_face(tile37), -1)
        is_red = np.where(is_discard, tile37_is_red(tile37), False)
    else:
        # Sentinel face `-2` ensures tsumogiri (71 <-> 124) matches only tsumogiri.
        face = np.where(is_tsumogiri, -2, np.where(is_discard, tile37_to_face(ted_tile37), -1))
        is_red = np.where(is_ted_dama | is_ted_rii, tile37_is_red(ted_tile37), False)

    return face, is_red, is_tsumogiri, is_riichi, is_discard, is_win


def match_strict_riichi_dama_pairs(
    cand_action_ids: np.ndarray | None = None,
    *,
    legal_mask: np.ndarray | None = None,
    pi0: np.ndarray | None = None,
    drawn_tile37: np.ndarray | None = None,
    face: np.ndarray | None = None,
    is_red: np.ndarray | None = None,
    is_tsumogiri: np.ndarray | None = None,
    is_riichi: np.ndarray | None = None,
    is_discard: np.ndarray | None = None,
    is_win: np.ndarray | None = None,
    dama_yaku_ok: np.ndarray | None = None,
    exclude_win_turns: bool = True,
) -> StrictRiichiDamaMatch:
    """Match Riichi and Dama actions ONLY on identical face, red-5 identity, and provenance.

    Supports either MahCu v7.1+ external action IDs (`cand_action_ids`, where `0..36` are
    tedashi discards, `71` is tsumogiri, `87..123` are Riichi+tedashi, and `124` is
    Riichi+tsumogiri) OR explicit descriptor arrays `(face, is_red, is_tsumogiri, is_riichi)`.

    Never pairs a red-5 discard with a black-5 discard, never pairs `tedashi` with
    `tsumogiri`, and never compares Riichi against unrelated non-Riichi actions. When
    multiple strict pairs exist, selects the unique pair maximizing predictable gate mass
    `pi0[dama] + pi0[riichi]` (or first canonical pair if `pi0` is omitted).
    """
    if cand_action_ids is not None:
        if any(x is not None for x in (face, is_red, is_tsumogiri, is_riichi)):
            raise ValueError(
                "Pass either cand_action_ids OR explicit (face, is_red, is_tsumogiri, is_riichi)"
            )
        f_in, red_in, tsu_in, rii_in, disc_in, win_in = _decode_mahcu_discard_attributes(
            cand_action_ids, drawn_tile37
        )
        if is_discard is not None:
            disc_in = np.asarray(is_discard, dtype=bool)
        if is_win is not None:
            win_in = np.asarray(is_win, dtype=bool)
    else:
        if face is None or is_red is None or is_tsumogiri is None or is_riichi is None:
            raise ValueError(
                "Provide either cand_action_ids or all of (face, is_red, is_tsumogiri, is_riichi)"
            )
        f_in = np.asarray(face, dtype=np.int64)
        red_in = np.asarray(is_red, dtype=bool)
        tsu_in = np.asarray(is_tsumogiri, dtype=bool)
        rii_in = np.asarray(is_riichi, dtype=bool)
        disc_in = (
            np.ones(f_in.shape, dtype=bool)
            if is_discard is None
            else np.asarray(is_discard, dtype=bool)
        )
        win_in = (
            np.zeros(f_in.shape, dtype=bool) if is_win is None else np.asarray(is_win, dtype=bool)
        )

    is_1d = f_in.ndim == 1
    if f_in.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [K] or 2D [B, K] candidate arrays, got shape {f_in.shape}")
    orig_shape = f_in.shape

    def _to_2d_bool(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.asarray(arr, dtype=bool)
        if a.shape != orig_shape:
            raise ValueError(f"{name} shape {a.shape} does not match {orig_shape}")
        return a[None, :] if is_1d else a

    f_2d = f_in[None, :] if is_1d else f_in
    red_2d = _to_2d_bool(red_in, "is_red")
    tsu_2d = _to_2d_bool(tsu_in, "is_tsumogiri")
    rii_2d = _to_2d_bool(rii_in, "is_riichi")
    disc_2d = _to_2d_bool(disc_in, "is_discard")
    win_2d = _to_2d_bool(win_in, "is_win")
    leg_2d = (
        np.ones(f_2d.shape, dtype=bool)
        if legal_mask is None
        else _to_2d_bool(legal_mask, "legal_mask")
    )
    yaku_2d = (
        np.ones(f_2d.shape, dtype=bool)
        if dama_yaku_ok is None
        else _to_2d_bool(dama_yaku_ok, "dama_yaku_ok")
    )
    if pi0 is not None:
        pi_arr = np.asarray(pi0, dtype=np.float64)
        if pi_arr.shape != orig_shape:
            raise ValueError(f"pi0 shape {pi_arr.shape} does not match {orig_shape}")
        pi_2d: np.ndarray | None = pi_arr[None, :] if is_1d else pi_arr
    else:
        pi_2d = None

    b_sz, k_sz = f_2d.shape
    has_win = np.any(leg_2d & win_2d, axis=-1) if exclude_win_turns else np.zeros((b_sz,), bool)

    cand_dama = leg_2d & disc_2d & (~rii_2d) & yaku_2d & (~has_win[:, None])
    cand_riichi = leg_2d & disc_2d & rii_2d & (~has_win[:, None])
    if pi_2d is not None:
        pos_pi = np.isfinite(pi_2d) & (pi_2d > 0.0)
        cand_dama = cand_dama & pos_pi
        cand_riichi = cand_riichi & pos_pi

    # Exact 3-key equality matrix `[B, K_dama, K_riichi]`: same face, red-5 flag, provenance.
    pair_mat = (
        cand_dama[:, :, None]
        & cand_riichi[:, None, :]
        & (f_2d[:, :, None] == f_2d[:, None, :])
        & (red_2d[:, :, None] == red_2d[:, None, :])
        & (tsu_2d[:, :, None] == tsu_2d[:, None, :])
    )

    all_dama = np.any(pair_mat, axis=2)
    all_riichi = np.any(pair_mat, axis=1)
    elig = np.any(all_dama, axis=1)

    sel_dama = np.full((b_sz,), -1, dtype=np.int64)
    sel_riichi = np.full((b_sz,), -1, dtype=np.int64)
    mask_g0 = np.zeros((b_sz, k_sz), dtype=bool)
    mask_g1 = np.zeros((b_sz, k_sz), dtype=bool)
    batch_pairs: list[tuple[tuple[int, int], ...]] = []

    for bi in range(b_sz):
        d_idx, r_idx = np.nonzero(pair_mat[bi])
        row_pairs = tuple((int(di), int(ri)) for di, ri in zip(d_idx.tolist(), r_idx.tolist()))
        batch_pairs.append(row_pairs)
        if not row_pairs:
            continue
        if pi_2d is not None:
            best_pair = max(
                row_pairs,
                key=lambda pr: (float(pi_2d[bi, pr[0]] + pi_2d[bi, pr[1]]), -pr[0], -pr[1]),
            )
        else:
            best_pair = row_pairs[0]
        di_b, ri_b = best_pair
        sel_dama[bi] = di_b
        sel_riichi[bi] = ri_b
        mask_g0[bi, di_b] = True
        mask_g1[bi, ri_b] = True

    if is_1d:
        return StrictRiichiDamaMatch(
            pairs=batch_pairs[0],
            eligible=np.asarray(bool(elig[0]), dtype=bool),
            selected_dama_slot=np.asarray(int(sel_dama[0]), dtype=np.int64),
            selected_riichi_slot=np.asarray(int(sel_riichi[0]), dtype=np.int64),
            mask_g0=mask_g0[0],
            mask_g1=mask_g1[0],
            all_dama_mask=all_dama[0],
            all_riichi_mask=all_riichi[0],
        )

    return StrictRiichiDamaMatch(
        pairs=tuple(batch_pairs),
        eligible=elig,
        selected_dama_slot=sel_dama,
        selected_riichi_slot=sel_riichi,
        mask_g0=mask_g0,
        mask_g1=mask_g1,
        all_dama_mask=all_dama,
        all_riichi_mask=all_riichi,
    )


@dataclass(frozen=True)
class CorrectedPPOSurrogateResult:
    """Output of four-policy externally-weighted PPO surrogate & prefix-weighted KL (§3.3)."""

    loss_total: float
    loss_pg: float
    loss_kl: float
    per_step_pg: np.ndarray
    per_step_kl: np.ndarray
    ratio: np.ndarray
    adv_clamped: np.ndarray
    surrogate_unweighted: np.ndarray
    denom: float
    clip_frac: float


def compute_corrected_ppo_surrogate(
    logp_theta: np.ndarray,
    logp_pi0: np.ndarray,
    advantages: np.ndarray,
    w_traj: np.ndarray,
    clip_eps: float,
    adv_clamp: float | None,
    kl_pi_ref: np.ndarray,
    w_prefix: np.ndarray,
    beta_kl: float,
    *,
    active_mask: np.ndarray | None = None,
    dual_clip: float | None = None,
    norm_denom: float | None = None,
) -> CorrectedPPOSurrogateResult:
    """Compute exact four-policy corrected PPO surrogate and prefix-weighted KL (§3.3, Thm 88).

    Separates all four policies (`pi_0, b_t, pi_theta, pi_ref`):
      1. Clamps advantages FIRST: `A_c = clip(A, -adv_clamp, adv_clamp)`.
      2. Forms proximal ratio `r_t = exp(logp_theta - logp_pi0)` against frozen `pi_0`.
      3. Evaluates PPO clipped surrogate `H(r_t, A_c)` (with optional dual-clip on `A_c < 0`).
      4. Multiplies by unclipped trajectory weight `W_T` STRICTLY OUTSIDE both clips.
      5. Weights direct reverse-KL `D_KL(pi_theta || pi_ref)` by pre-action prefix weight `W_{t-1}`.
    """
    if clip_eps < 0.0 or not math.isfinite(clip_eps):
        raise ValueError(f"clip_eps must be finite and >= 0, got {clip_eps}")
    if adv_clamp is not None and (adv_clamp <= 0.0 or not math.isfinite(adv_clamp)):
        raise ValueError(f"adv_clamp must be finite and > 0 when set, got {adv_clamp}")
    if beta_kl < 0.0 or not math.isfinite(beta_kl):
        raise ValueError(f"beta_kl must be finite and >= 0, got {beta_kl}")
    if dual_clip is not None and (dual_clip <= 1.0 or not math.isfinite(dual_clip)):
        raise ValueError(f"dual_clip must be finite and > 1.0 when set, got {dual_clip}")

    lp_th = np.asarray(logp_theta, dtype=np.float64)
    lp_0 = np.asarray(logp_pi0, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    kl = np.asarray(kl_pi_ref, dtype=np.float64)
    w_p = np.asarray(w_prefix, dtype=np.float64)
    if lp_0.shape != lp_th.shape or adv.shape != lp_th.shape or kl.shape != lp_th.shape:
        raise ValueError(
            f"Shape mismatch: logp_theta={lp_th.shape}, logp_pi0={lp_0.shape}, "
            f"advantages={adv.shape}, kl_pi_ref={kl.shape}"
        )
    if w_p.shape != lp_th.shape:
        raise ValueError(f"w_prefix shape {w_p.shape} must match logp_theta {lp_th.shape}")

    w_t_arr = np.asarray(w_traj, dtype=np.float64)
    if w_t_arr.ndim == lp_th.ndim - 1 and w_t_arr.shape == lp_th.shape[:-1]:
        w_t = np.broadcast_to(w_t_arr[..., None], lp_th.shape)
    elif w_t_arr.shape == lp_th.shape:
        w_t = w_t_arr
    else:
        raise ValueError(
            f"w_traj shape {w_t_arr.shape} must match {lp_th.shape} or {lp_th.shape[:-1]}"
        )

    mask = (
        np.ones(lp_th.shape, dtype=bool)
        if active_mask is None
        else np.asarray(active_mask, dtype=bool)
    )
    if mask.shape != lp_th.shape:
        raise ValueError(f"active_mask shape {mask.shape} must match {lp_th.shape}")
    if not bool(np.all(np.isfinite(w_t[mask]))) or not bool(np.all(np.isfinite(w_p[mask]))):
        raise ValueError("Importance weights w_traj and w_prefix must be finite on active steps")
    if bool(np.any(mask & (w_t < 0.0))) or bool(np.any(mask & (w_p < 0.0))):
        raise ValueError("Importance weights w_traj and w_prefix must be nonnegative")

    safe_th = np.where(mask, lp_th, 0.0)
    safe_0 = np.where(mask, lp_0, 0.0)
    safe_adv = np.where(mask, adv, 0.0)
    safe_kl = np.where(mask, kl, 0.0)
    safe_wt = np.where(mask, w_t, 0.0)
    safe_wp = np.where(mask, w_p, 0.0)

    log_diff = safe_th - safe_0
    with np.errstate(over="ignore"):
        ratio = np.where(mask, np.exp(log_diff), 1.0)
    adv_c = (
        np.clip(safe_adv, -float(adv_clamp), float(adv_clamp))
        if adv_clamp is not None
        else safe_adv.copy()
    )
    adv_c = np.where(mask, adv_c, 0.0)

    r_clipped = np.clip(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    safe_ratio = np.where(adv_c == 0.0, 1.0, ratio)
    unclipped = np.where(adv_c == 0.0, 0.0, safe_ratio * adv_c)
    surr = np.minimum(unclipped, r_clipped * adv_c)
    if dual_clip is not None:
        surr = np.where(adv_c < 0.0, np.maximum(surr, float(dual_clip) * adv_c), surr)
    surr = np.where(mask, surr, 0.0)

    safe_surr_wt = np.where(safe_wt == 0.0, 0.0, surr)
    per_step_pg = np.where(mask, -safe_wt * safe_surr_wt, 0.0)
    per_step_kl = np.where(mask, float(beta_kl) * safe_wp * safe_kl, 0.0)

    n_active = float(np.sum(mask))
    if norm_denom is not None:
        if norm_denom <= 0.0 or not math.isfinite(norm_denom):
            raise ValueError(f"norm_denom must be finite and > 0, got {norm_denom}")
        denom = float(norm_denom)
    else:
        denom = max(n_active, 1.0)

    loss_pg = float(np.sum(per_step_pg)) / denom
    loss_kl = float(np.sum(per_step_kl)) / denom
    clip_frac = (
        float(np.sum(mask & (np.abs(ratio - 1.0) > float(clip_eps)))) / n_active
        if n_active > 0.0
        else 0.0
    )

    return CorrectedPPOSurrogateResult(
        loss_total=loss_pg + loss_kl,
        loss_pg=loss_pg,
        loss_kl=loss_kl,
        per_step_pg=per_step_pg,
        per_step_kl=per_step_kl,
        ratio=ratio,
        adv_clamped=adv_c,
        surrogate_unweighted=surr,
        denom=denom,
        clip_frac=clip_frac,
    )


def compute_prefix_weighted_semi_mdp_gae(
    deltas: np.ndarray,
    gamma_lam: np.ndarray,
    w_prefix_e: np.ndarray,
    seat_ids: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    hanchan_done: np.ndarray | None = None,
    num_seats: int = 4,
) -> np.ndarray:
    """Compute exact 4-seat prefix-weighted linear semi-MDP GAE (section 4.3, Thm 88).

    Performs a reverse scan maintaining per-seat accumulators so that each genuine decision
    `t_k` of seat `i` receives:

        A_prefix(t_k) = sum_{j >= k} (prod_{l=k}^{j-1} gamma_l * lam_l) * W_{e_j} * delta_j,

    where `e_j` is the joint trajectory point at which `delta_j` becomes measurable.
    """
    d_in = np.asarray(deltas, dtype=np.float64)
    gl_in = np.asarray(gamma_lam, dtype=np.float64)
    w_in = np.asarray(w_prefix_e, dtype=np.float64)
    s_in = np.asarray(seat_ids, dtype=np.int64)
    is_1d = d_in.ndim == 1
    if d_in.ndim not in (1, 2):
        raise ValueError(f"deltas must be 1D [T] or 2D [B, T], got shape {d_in.shape}")
    if gl_in.shape != d_in.shape or w_in.shape != d_in.shape or s_in.shape != d_in.shape:
        raise ValueError(
            f"Shape mismatch: deltas={d_in.shape}, gamma_lam={gl_in.shape}, "
            f"w_prefix_e={w_in.shape}, seat_ids={s_in.shape}"
        )

    d_2d = d_in[None, :] if is_1d else d_in
    gl_2d = gl_in[None, :] if is_1d else gl_in
    w_2d = w_in[None, :] if is_1d else w_in
    s_2d = s_in[None, :] if is_1d else s_in
    b_sz, t_len = d_2d.shape

    if valid_mask is None:
        v_2d = (s_2d >= 0) & (s_2d < num_seats)
    else:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != d_in.shape:
            raise ValueError(f"valid_mask shape {vm.shape} must match deltas {d_in.shape}")
        v_2d = (vm[None, :] if is_1d else vm) & (s_2d >= 0) & (s_2d < num_seats)

    if hanchan_done is None:
        done_2d: np.ndarray | None = None
    else:
        dm = np.asarray(hanchan_done, dtype=bool)
        if dm.shape != d_in.shape:
            raise ValueError(f"hanchan_done shape {dm.shape} must match deltas {d_in.shape}")
        done_2d = dm[None, :] if is_1d else dm

    adv = np.zeros((b_sz, t_len), dtype=np.float64)
    running = np.zeros((b_sz, num_seats), dtype=np.float64)
    rows = np.arange(b_sz, dtype=np.intp)

    for t in range(t_len - 1, -1, -1):
        if done_2d is not None and bool(np.any(done_2d[:, t])):
            running[done_2d[:, t], :] = 0.0
        act = v_2d[:, t]
        if not bool(np.any(act)):
            continue
        act_rows = rows[act]
        act_seats = s_2d[act_rows, t]
        val = (
            w_2d[act_rows, t] * d_2d[act_rows, t]
            + gl_2d[act_rows, t] * running[act_rows, act_seats]
        )
        adv[act_rows, t] = val
        running[act_rows, act_seats] = val

    return adv[0] if is_1d else adv
