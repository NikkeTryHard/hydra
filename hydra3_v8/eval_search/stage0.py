"""Pure-NumPy Stage-0 flags, DealIn mapping, and ESS weight helpers."""

from __future__ import annotations

import numpy as np

from hydra3_v8.eval_search.constants import (
    _DESC_COL_KIND,
    _DESC_COL_PRIMARY_FACE,
    _KIND_DISCARD,
    _KIND_RIICHI_DISCARD,
    _KIND_TSUMOGIRI,
)
from hydra3_v8.eval_search.numerics import _tok_to_f32_np
from hydra3_v8.eval_search.shanten import _sigmoid_np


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
    high_conf_pmax_thr: float = 0.96,
    tactical_only: bool = False,
    tactical_contest_gate: bool = False,
    d_kl_root: np.ndarray | None = None,
    loop_kl_exit_thr: float = 0.0,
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
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_CERT_TOP,
        TOK_MATCH_COL_IS_HAITEI,
        TOK_MATCH_COL_LIVE_WALL,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_COL_MAX_OPP_MELDS,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_COL_ROUND_IDX2,
        TOK_MATCH_COL_ROUND_IDX3,
        TOK_MATCH_COL_ROUND_SOUTH,
        TOK_MATCH_COL_ROUND_WEST,
        TOK_MATCH_COL_SOUTH_PLUS,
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
                TOK_MATCH_COL_IS_HAITEI,
                TOK_MATCH_COL_ROUND_SOUTH,
                TOK_MATCH_COL_ROUND_WEST,
                TOK_MATCH_COL_ROUND_IDX2,
                TOK_MATCH_COL_ROUND_IDX3,
                TOK_MATCH_COL_LIVE_WALL,
                TOK_MATCH_COL_LIVE_WALL_LT4,
                TOK_MATCH_COL_SOUTH_PLUS,
                TOK_MATCH_COL_MAX_OPP_MELDS,
            ),
        ]
    )
    opp_rii_col = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI])
    hero_rii = _tok_to_f32_np(tok_arr[:, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI]) > 0.5

    is_rii = (lc >= 2) & np.any(valid & ((kind == KIND_RIICHI_DISCARD) | (decl_rii > 0)), axis=-1)
    has_meld = (lc >= 2) & np.any(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), axis=-1)
    is_opp_rii = (match_cols[:, 1] > 0.5) | np.any(opp_rii_col > 0.5, axis=-1)
    is_oorasu = (match_cols[:, 2] > 0.5) | (match_cols[:, 0] > 0.5)
    # RC-7 unified ura-certified CertBottom (identical to search_opd_tpu.extract_public_turn_flags):
    # Tsumo uses col 114 (exact combinatorial ura DP + live_wall > 0); Ron uses col 116 ONLY when
    # non-Riichi (0 ura reachable) and non-Haitei (never suppress Riichi Ron on pre-ura col 116!).
    is_cb_tsumo = match_cols[:, 3] > 0.5
    is_haitei_end = match_cols[:, 6] > 0.5
    is_cb_ron = (match_cols[:, 5] > 0.5) & (~hero_rii) & (~is_haitei_end)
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

    opp_rii_hard = is_opp_rii & (p_top1_eff < opp_riichi_pmax_thr)
    not_slam_dunk = p_top1_eff < np.float32(high_conf_pmax_thr)
    rii_hard = is_rii & not_slam_dunk
    has_cb = np.any(cb_mask, axis=-1)
    p_call = np.sum(
        np.where(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), probs, np.float32(0.0)),
        axis=-1,
    )
    contested_call = (
        has_meld & (p_call >= np.float32(call_prob_lo)) & (p_call <= np.float32(call_prob_hi))
    )
    if tactical_only:
        if tactical_contest_gate:
            opp_rii_hard = is_opp_rii & (p_top1_eff < np.float32(0.92))
            rii_hard = is_rii & (p_top1_eff < np.float32(0.92))
            contested_call = has_meld & (p_call >= np.float32(0.08)) & (p_call <= np.float32(0.92))
            tact_gate = close_margin
        else:
            tact_gate = not_slam_dunk
        opp_2melds_hard = (match_cols[:, 14] > np.float32(0.375)) & tact_gate
        is_south_or_west = (
            (match_cols[:, 7] > 0.5) | (match_cols[:, 8] > 0.5) | (match_cols[:, 13] > 0.5)
        )
        is_oorasu_round = (
            is_oorasu | (match_cols[:, 8] > 0.5) | (is_south_or_west & (match_cols[:, 10] > 0.5))
        )
        is_south3_raw = is_south_or_west & (match_cols[:, 9] > 0.5)
        # Exempt Oorasu (round >= 7 / South-4+ / West) from close_margin under
        # tactical_contest_gate so confident 0-ply placement traps & Sashikomi shortlists run.
        is_south34_oorasu = (is_oorasu_round & not_slam_dunk) | (is_south3_raw & tact_gate)
        lw_norm = match_cols[:, 11]
        lw_est = np.rint(lw_norm * np.float32(70.0)).astype(np.int32)
        is_exact_haitei = is_haitei_end | ((match_cols[:, 12] > 0.5) & (lw_est == 0))
        is_late_wall_raw = (match_cols[:, 12] > 0.5) | ((lw_norm > 0.0) & (lw_est <= 12))
        is_late_wall = is_exact_haitei | (is_late_wall_raw & tact_gate)
        hard = (lc >= 2) & (
            opp_rii_hard
            | opp_2melds_hard
            | rii_hard
            | contested_call
            | is_south34_oorasu
            | is_late_wall
            | has_cb
        )
        return hard, cb_mask, ct_mask, is_rii, is_oorasu, valid

    oo_hard = is_oorasu & not_slam_dunk
    non_tact_borderline = (
        close_margin & (~is_opp_rii) & (~is_rii) & (~contested_call) & (~is_oorasu) & (~has_cb)
    )
    if d_kl_root is not None and float(loop_kl_exit_thr) > 0.0:
        dkl_arr = np.asarray(d_kl_root, dtype=np.float32)
        loop_exit_skip = non_tact_borderline & (dkl_arr < np.float32(loop_kl_exit_thr))
        close_margin_eff = close_margin & (~loop_exit_skip)
    else:
        close_margin_eff = close_margin
    hard = (lc >= 2) & (
        close_margin_eff | rii_hard | contested_call | opp_rii_hard | oo_hard | has_cb
    )
    return hard, cb_mask, ct_mask, is_rii, is_oorasu, valid


def _stratified_k1_to_k2_perm(k1: int, k2: int, def_k1: int) -> np.ndarray | None:
    """Permute `0..k1-1` so nested prefix `0..k2-1` has identical defensive mixture fraction."""
    if k2 >= k1 or def_k1 <= 0 or def_k1 >= k1 or k2 < 2:
        return None
    k_main = k1 - def_k1
    def_k2 = max(1, min(k2 - 1, round(float(k2) * (float(def_k1) / float(k1)))))
    def_k2 = min(def_k2, def_k1)
    main_k2 = min(k2 - def_k2, k_main)
    def_k2 = k2 - main_k2
    return np.concatenate(
        [
            np.arange(0, main_k2, dtype=np.int32),
            np.arange(k_main, k_main + def_k2, dtype=np.int32),
            np.arange(main_k2, k_main, dtype=np.int32),
            np.arange(k_main + def_k2, k1, dtype=np.int32),
        ]
    )


def _apply_b2_logit_bias_probs_np(probs: np.ndarray | None, bias: float) -> np.ndarray | None:
    """Shift B2 wait probabilities in logit space by `bias` (NumPy fallback for older C++ ext)."""
    if probs is None or float(bias) == 0.0:
        return probs
    p = np.clip(np.asarray(probs, dtype=np.float32), np.float32(1.0e-6), np.float32(1.0 - 1.0e-6))
    logits = np.log(p / (np.float32(1.0) - p)) + np.float32(bias)
    return np.ascontiguousarray(_sigmoid_np(logits), dtype=np.float32)


def _map_dealin_to_bk_np(
    deal_in_34: np.ndarray, desc_bk: np.ndarray, legal_counts: np.ndarray
) -> np.ndarray:
    """Map `[G, 34]` tile DealIn probs onto `[G, 32]` legal discard slots (0.0 on non-discards)."""
    di = np.asarray(deal_in_34, dtype=np.float32)
    desc = np.asarray(desc_bk, dtype=np.int8)
    lc = np.asarray(legal_counts, dtype=np.int32)
    g_sz, k_max = int(desc.shape[0]), int(desc.shape[1])
    if g_sz == 0:
        return np.zeros((0, k_max), dtype=np.float32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    kind = desc[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    is_disc = (
        valid
        & ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI) | (kind == _KIND_RIICHI_DISCARD))
        & (face >= 0)
        & (face < 34)
    )
    safe_face = np.where(is_disc, face, 0)
    rows = np.arange(g_sz, dtype=np.int32)[:, None]
    return np.where(is_disc, di[rows, safe_face], np.float32(0.0)).astype(np.float32)


def _map_ron_util_to_bk_np(
    ron_util_34: np.ndarray,
    ron_util_red5: np.ndarray | None,
    desc_bk: np.ndarray,
    legal_counts: np.ndarray,
) -> np.ndarray:
    """Map `[G, 34]` (+ optional `[G, 3]` red-5) Ron utility deltas onto `[G, 32]` discard slots."""
    from hydra3_tpu.search_opd_tpu import DESC_COL_PRIMARY_RED

    rud = np.asarray(ron_util_34, dtype=np.float32)
    desc = np.asarray(desc_bk, dtype=np.int8)
    lc = np.asarray(legal_counts, dtype=np.int32)
    g_sz, k_max = int(desc.shape[0]), int(desc.shape[1])
    if g_sz == 0:
        return np.zeros((0, k_max), dtype=np.float32)
    valid = np.arange(k_max, dtype=np.int32)[None, :] < lc[:, None]
    kind = desc[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    red = desc[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
    is_disc = (
        valid
        & ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI) | (kind == _KIND_RIICHI_DISCARD))
        & (face >= 0)
        & (face < 34)
    )
    safe_face = np.where(is_disc, face, 0)
    rows = np.arange(g_sz, dtype=np.int32)[:, None]
    out = np.where(is_disc, rud[rows, safe_face], np.float32(0.0)).astype(np.float32)
    if ron_util_red5 is not None:
        r5 = np.asarray(ron_util_red5, dtype=np.float32)
        for suit_i, f5 in enumerate((4, 13, 22)):
            is_r5 = is_disc & (face == f5) & (red > 0)
            out = np.where(is_r5, r5[:, suit_i : suit_i + 1], out).astype(np.float32)
    return out


def _extract_opp_riichi_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract `[B]` bool mask for any opponent Riichi from public tokens."""
    from hydra3_tpu.search_opd_tpu import (
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RIICHI,
    )

    arr = np.asarray(tok_pub_128)
    if int(arr.shape[0]) == 0:
        return np.zeros((0,), dtype=np.bool_)
    m_opp = _tok_to_f32_np(arr[:, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY]) > 0.5
    s_opp = np.any(_tok_to_f32_np(arr[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5, axis=-1)
    return (m_opp | s_opp).astype(np.bool_)


def _extract_hero_rank_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract 1-indexed Hero rank (`1..4`) from `Seat[34]` cols `20..23` (default `1` if unset)."""
    from hydra3_tpu.search_opd_tpu import TOK_HERO_SEAT_ROW

    arr = np.asarray(tok_pub_128)
    if int(arr.shape[0]) == 0:
        return np.zeros((0,), dtype=np.int32)
    r_cols = _tok_to_f32_np(arr[:, TOK_HERO_SEAT_ROW, 20:24])
    has_oh = np.max(r_cols, axis=-1) > 0.5
    return np.where(has_oh, np.argmax(r_cols, axis=-1) + 1, 1).astype(np.int32)


def _compute_ess_bayes_weights_np(
    log_lik_delta: np.ndarray,
    world_valid: np.ndarray,
    target_ess_ratio: float = 0.45,
    *,
    bypass_ess_temper: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy 12-step bisection Kish-ESS Bayes weights (bit-exact with search_opd_tpu).

    When `bypass_ess_temper=True` (or `target_ess_ratio <= 0.0`), normalizes `log_lik_delta`
    directly at `beta = 1.0` over valid worlds without power-law ESS re-tempering (preserving
    exact Horvitz-Thompson weights `w_j = p_j / pi_j` from Unique-PPS InfoNCE).
    """
    ll = np.asarray(log_lik_delta, dtype=np.float32)
    valid = (np.asarray(world_valid) > 0) & np.isfinite(ll)
    n_valid = np.sum(valid.astype(np.float32), axis=-1)
    valid_frac = (n_valid / max(float(ll.shape[-1]), 1.0)).astype(np.float32)
    has_valid = n_valid > 0.0

    lmax = np.max(np.where(valid, ll, np.float32(-1.0e30)), axis=-1, keepdims=True)
    delta = np.where(valid, ll - lmax, np.float32(0.0))

    def _eval_ess(beta_col: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ex = np.where(
            valid, np.exp(np.maximum(np.float32(-80.0), beta_col * delta)), np.float32(0.0)
        )
        se = np.sum(ex, axis=-1)
        se2 = np.sum(ex * ex, axis=-1)
        ess = np.where(se2 > 1.0e-30, (se * se) / np.maximum(se2, 1.0e-30), n_valid)
        return np.where(has_valid, ess / np.maximum(n_valid, 1.0), np.float32(0.0)), ex, se

    ones_g = np.ones_like(n_valid, dtype=np.float32)
    ess_1, e_1, se_1 = _eval_ess(ones_g[..., None])
    if bool(bypass_ess_temper) or float(target_ess_ratio) <= 0.0:
        ess_ratio, e_star, se_star = ess_1, e_1, se_1
    else:
        floor_r = np.float32(min(max(float(target_ess_ratio), 1.0e-4), 1.0))
        lo, hi = np.zeros_like(n_valid, dtype=np.float32), ones_g
        for _ in range(12):
            mid = np.float32(0.5) * (lo + hi)
            ok = _eval_ess(mid[..., None])[0] >= floor_r
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)

        beta_star = np.where(has_valid, np.where(ess_1 >= floor_r, ones_g, lo), np.float32(0.0))
        ess_ratio, e_star, se_star = _eval_ess(beta_star[..., None])
    w_norm = np.where(
        valid & has_valid[..., None],
        e_star / np.maximum(se_star[..., None], np.float32(1.0e-30)),
        np.float32(0.0),
    )
    return w_norm.astype(np.float32), ess_ratio.astype(np.float32), valid_frac.astype(np.float32)


def _extract_hero_top2_south_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract `[B]` bool: True when round >= South-1 (round_idx >= 4) AND Hero is 1st or 2nd."""
    from hydra3_tpu.search_opd_tpu import TOK_HERO_SEAT_ROW, TOK_MATCH_ROW

    arr = np.asarray(tok_pub_128)
    if int(arr.shape[0]) == 0:
        return np.zeros((0,), dtype=np.bool_)
    m_cols = _tok_to_f32_np(arr[:, TOK_MATCH_ROW, (1, 2, 108)])
    is_south_plus = (m_cols[:, 2] > 0.5) | (m_cols[:, 0] > 0.5) | (m_cols[:, 1] > 0.5)
    r_cols = _tok_to_f32_np(arr[:, TOK_HERO_SEAT_ROW, (20, 21)])
    is_top2 = (r_cols[:, 0] > 0.5) | (r_cols[:, 1] > 0.5)
    return (is_south_plus & is_top2).astype(np.bool_)


def _compute_safe_early_s2_skip_mask_np(
    lg_np: np.ndarray,
    lc_np: np.ndarray,
    desc_np: np.ndarray,
    tok_pub_128: np.ndarray,
    valid_np: np.ndarray,
    rii_np: np.ndarray,
    oo_np: np.ndarray,
    lw_est_np: np.ndarray,
    *,
    margin_thr: float = 0.65,
) -> np.ndarray:
    """Return `[B]` bool mask of early East-1/2/3 safe non-call non-Riichi turns to skip Stage-2."""
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_PRIMARY_RED,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RIICHI,
    )

    bsz, k_max = int(lg_np.shape[0]), int(lg_np.shape[-1])
    if bsz == 0:
        return np.zeros((0,), dtype=np.bool_)
    neg_inf = np.float32(-1.0e30)
    masked = np.where(valid_np, lg_np, neg_inf)
    rows = np.arange(bsz, dtype=np.int32)
    top1_idx = np.argmax(masked, axis=-1).astype(np.int32)
    top1_val = masked[rows, top1_idx]
    kind = desc_np[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc_np[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    red = desc_np[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
    k1 = kind[rows, top1_idx][:, None]
    f1 = face[rows, top1_idx][:, None]
    r1 = red[rows, top1_idx][:, None]
    opp_k = ((kind == _KIND_DISCARD) & (k1 == _KIND_TSUMOGIRI)) | (
        (kind == _KIND_TSUMOGIRI) & (k1 == _KIND_DISCARD)
    )
    twin_of_top1 = valid_np & opp_k & (face == f1) & (red == r1) & (face >= 0)
    is_top1 = np.arange(k_max, dtype=np.int32)[None, :] == top1_idx[:, None]
    distinct_other = valid_np & (~is_top1) & (~twin_of_top1)
    has_distinct = np.any(distinct_other, axis=-1)
    best_distinct = np.max(np.where(distinct_other, lg_np, neg_inf), axis=-1)
    dedup_margin = np.where((lc_np >= 2) & has_distinct, top1_val - best_distinct, np.float32(1e6))

    all_pure_discard = np.all(
        (~valid_np) | (kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI), axis=-1
    )
    tok_arr = np.asarray(tok_pub_128)
    # Match[38]: col 0=East wind, cols 3/4/5=E1/E2/E3 (round_idx 0/1/2), col 100=max_opp_melds*0.25,
    # col 102=opp_riichi_any, col 108=(round_idx >= 4).
    m_cols = _tok_to_f32_np(
        tok_arr[:, TOK_MATCH_ROW, (0, 3, 4, 5, 100, TOK_MATCH_COL_OPP_RIICHI_ANY, 108)]
    )
    is_east_1_3 = (
        (m_cols[:, 0] > 0.5)
        & ((m_cols[:, 1] > 0.5) | (m_cols[:, 2] > 0.5) | (m_cols[:, 3] > 0.5))
        & (m_cols[:, 6] <= 0.5)
    )
    opp_rii_cols = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, (27, TOK_SEAT_COL_RIICHI)])
    opp_rii_any = (m_cols[:, 5] > 0.5) | np.any(opp_rii_cols > 0.5, axis=(1, 2))
    opp_meld_col = _tok_to_f32_np(tok_arr[:, TOK_OPP_SEAT_SLICE, 93])
    opp_2melds = (m_cols[:, 4] > 0.375) | np.any(opp_meld_col > 0.375, axis=-1)
    return (
        is_east_1_3
        & (~oo_np)
        & (lw_est_np > 20)
        & all_pure_discard
        & (~rii_np)
        & (~opp_rii_any)
        & (~opp_2melds)
        & (dedup_margin > np.float32(margin_thr))
    ).astype(np.bool_)
