"""shortlist_gate runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    KIND_KAKAN,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_COL_IS_OVERTIME,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_COL_OORASU_SUB30K,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_IS_DEALER,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_SEAT_COL_OPEN_MELD_COUNT,
    TOK_SEAT_COL_RANK_4TH,
    TOK_SEAT_COL_RIICHI,
    TOK_SEAT_COL_RIICHI_V71,
    TOK_TILE_COL_IS_MIN_D_SH,
    _bf16_u16_to_f32,
)
from hydra3_v8.runtime.safe_bayes import extract_zero_risk_np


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
