"""safe_bayes runtime helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode, resolve_resampler
from hydra3_v8.runtime.b1_sinkhorn import (
    _GENBUTSU_COLS,
    _IS_ORPHAN_34,
    _ORPHANS_13,
    DESC_COL_FROM_DRAW,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_TILE_COL_SEEN4,
    _bf16_u16_to_f32,
)
from hydra3_v8.runtime.bucket_warmup import pick_bucket, resolve_sb_buckets
from hydra3_v8.runtime.common import parse_dep_phys_gamma, prefetch_d2h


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
