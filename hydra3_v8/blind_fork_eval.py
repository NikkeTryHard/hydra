"""Offline Blind-Fork Decision Evaluator, Gap Attribution, and Belief Calibration.

Pure-CPU statistical primitives, Soft Entropy Balancing, frozen-scale 6D `dep_phys`
residual CV, Stage-0/Stage-1 `diagnose-gap` attribution, and TPU v6e-1 subcommands
(`collect`, `compare`, `calibrate-sb`, `diagnose-gap`) requiring zero C++ edits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    VALID_PROPOSAL_MODES,
    VALID_RESAMPLERS,
    load_lpl_calibration_cached,
    resolve_proposal_mode,
    resolve_resampler,
    sample_defensive_mis_worlds,
    sample_joint_dfa_lpl_worlds,
    split_defensive_mis_budget,
)

FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset({81000, 91000})
_VALID_OPP_TYPES: tuple[str, ...] = ("mortal0308", "epsilon760", "hydra711", "v71", "v72")
_DISC_KINDS: tuple[int, ...] = (rt.KIND_DISCARD, rt.KIND_TSUMOGIRI, rt.KIND_RIICHI_DISCARD)
_RED5_FACE_TO_SUIT: dict[int, int] = {4: 0, 13: 1, 22: 2}
_SEMI_ORACLE_MODES: tuple[str, ...] = ("tenpai_non_rii", "lr_shortlist", "lr_shortlist_value")
_POP8: np.ndarray = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_HERO_BUCKETS: tuple[int, ...] = (128, 256, 512)
_SEARCH_CHUNK: int = 128
STRATUM_INSIDE_GATE: int = 0
STRATUM_OUTSIDE_THREAT: int = 1
STRATUM_OUTSIDE_CALM: int = 2
_OPP_TYPE_TO_ID: dict[str, int] = {
    "mortal0308": 0,
    "epsilon760": 1,
    "hydra711": 2,
    "v71": 2,
    "v72": 3,
}
_PDL_METRIC_NOTE: str = (
    "Single-step paired decision utility delta (120x arena-utility scale) under a fixed rollout "
    "policy; NOT equal to full-match PL120 per the Performance Difference Lemma "
    "(legacy pl120_delta/pl120_se keys retained for schema compatibility)."
)


def make_quad_cluster_id(
    opp_id: int | str,
    lane_quad: int,
    lane_dir: int = 0,
    *,
    indep_dir_seeds: bool = True,
) -> int:
    """Build shared-deal cluster ID `(opp_id, quad_id)` invariant to `lane_seat` rotation.

    All 4 seat rotations (`lane_seat in 0..3`) of a duplicate-deal quad share the exact same
    walls/deals (`ext_eval_quad_seed`), so they MUST share one cluster ID for valid clustered SE.
    When `indep_dir_seeds=True`, `lane_dir=0` (1v3) and `lane_dir=1` (3v1) use independent deal
    seeds (`quad_id = (lane_dir << 24) | lane_quad`); when `False`, both directions share the
    same deal seed (`quad_id = lane_quad`).
    """
    oid = _OPP_TYPE_TO_ID[opp_id.lower()] if isinstance(opp_id, str) else int(opp_id)
    lq, ld = int(lane_quad), int(lane_dir)
    if oid < 0 or lq < 0 or ld < 0:
        raise ValueError(f"Negative cluster components: opp_id={oid}, quad={lq}, dir={ld}")
    if lq >= (1 << 24) or ld >= (1 << 7):
        raise ValueError(f"Cluster component overflow: quad={lq}, dir={ld}")
    quad_id = ((ld << 24) | lq) if indep_dir_seeds else lq
    return (oid << 32) | quad_id


def plan_stratified_reservoir_batch(
    item_strata: Sequence[tuple[int, int]],
    quotas: Sequence[int],
    cur_lens: Sequence[int],
    seen_counts: list[int],
    rng: np.random.Generator,
) -> list[tuple[int, int, int]]:
    """Plan exact Algorithm R reservoir writes `(item_idx, stratum_id, slot_idx)` for one batch.

    Tracks pending per-stratum fill lengths across items in the current batch so no stratum can
    ever overfill past `quotas[s]`, and deduplicates intra-batch overwrites of the same slot so
    every seen item has exact uniform inclusion probability `min(1, quotas[s] / seen_counts[s])`.
    """
    fill_lens = [int(x) for x in cur_lens]
    writes: dict[tuple[int, int], int] = {}
    for item_idx, sid in item_strata:
        s = int(sid)
        seen_counts[s] += 1
        q_lim = int(quotas[s])
        if q_lim <= 0:
            continue
        if fill_lens[s] < q_lim:
            slot = fill_lens[s]
            fill_lens[s] += 1
            writes[(s, slot)] = int(item_idx)
        else:
            j = int(rng.integers(0, seen_counts[s]))
            if j < q_lim:
                writes[(s, j)] = int(item_idx)
    return [(item_idx, s, slot) for (s, slot), item_idx in sorted(writes.items())]


def compute_ht_stratum_weights(
    stratum_id: np.ndarray,
    stratum_seen_cnt: np.ndarray,
    stratum_kept_cnt: np.ndarray,
) -> np.ndarray:
    """Compute per-root Horvitz-Thompson inclusion weights `w_g = seen[s_g] / max(kept[s_g], 1)`."""
    sid = np.asarray(stratum_id, dtype=np.int64).reshape(-1)
    seen = np.asarray(stratum_seen_cnt, dtype=np.float64).reshape(-1)
    kept = np.asarray(stratum_kept_cnt, dtype=np.float64).reshape(-1)
    if seen.shape != kept.shape or seen.size < 3:
        raise ValueError(f"Expected matching >=3 stratum counts, got {seen.shape} vs {kept.shape}")
    if sid.size and (int(np.min(sid)) < 0 or int(np.max(sid)) >= seen.size):
        raise ValueError(f"stratum_id values out of range [0, {seen.size - 1}]")
    per_stratum = seen / np.maximum(kept, 1.0)
    return per_stratum[sid].astype(np.float64, copy=False)


def resolve_eval_rollout_portfolio(cand_ckpt: str, eval_rollout_ckpts: str = "") -> tuple[str, ...]:
    """Resolve arm-independent `H_real` rollout portfolio (defaults to shared `--cand-ckpt`)."""
    parsed = tuple(x.strip() for x in str(eval_rollout_ckpts or "").split(",") if x.strip())
    return parsed or (str(cand_ckpt),)


def grade_paired_disagreements_symmetric(
    act_a: np.ndarray,
    act_b: np.ndarray,
    w_true_valid: np.ndarray,
    rollout_pair_fn: Callable[[np.ndarray, list[np.ndarray]], Sequence[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Grade `(act_a, act_b)` disagreements symmetrically via canonical `[min(a, b), max(a, b)]`.

    Guarantees exact anti-symmetry (`deltas(B, A) == -deltas(A, B)`) because `rollout_pair_fn`
    always evaluates the identical canonical action ordering in identical root order.
    """
    a_arr = np.asarray(act_a, dtype=np.int32).reshape(-1)
    b_arr = np.asarray(act_b, dtype=np.int32).reshape(-1)
    wtv = np.asarray(w_true_valid).reshape(-1) > 0
    if a_arr.shape != b_arr.shape or a_arr.shape != wtv.shape:
        raise ValueError("act_a, act_b, and w_true_valid must share length")
    dis_mask = (a_arr != b_arr) & wtv
    dis_idx = np.flatnonzero(dis_mask)
    deltas = np.zeros(int(a_arr.shape[0]), dtype=np.float64)
    if dis_idx.size == 0:
        return deltas, dis_mask
    rca_canon: list[np.ndarray] = []
    swapped: list[bool] = []
    for gi in dis_idx.tolist():
        ai, bi = int(a_arr[gi]), int(b_arr[gi])
        if ai <= bi:
            rca_canon.append(np.array([ai, bi], dtype=np.int32))
            swapped.append(False)
        else:
            rca_canon.append(np.array([bi, ai], dtype=np.int32))
            swapped.append(True)
    q_list = rollout_pair_fn(dis_idx, rca_canon)
    for j, gi in enumerate(dis_idx.tolist()):
        q_j = np.asarray(q_list[j], dtype=np.float64)
        ok = np.isfinite(q_j[0]) & np.isfinite(q_j[1])
        if bool(np.any(ok)):
            diff = float(np.mean(q_j[1, ok] - q_j[0, ok]))
            deltas[gi] = -diff if swapped[j] else diff
    return deltas, dis_mask


def _ensure_tpu_vmem_96mib() -> str:
    """Inject 96 MiB TPU scoped VMEM limit into `LIBTPU_INIT_ARGS` before `import jax`."""
    cur = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur:
        cur = f"{cur} --xla_tpu_scoped_vmem_limit_kib=98304".strip()
        os.environ["LIBTPU_INIT_ARGS"] = cur
    return cur


def validate_blind_fork_seed(seed: int) -> int:
    """Reject canonical dev/cert seeds (`81000`, `91000`) to preserve held-out hygiene."""
    s = int(seed)
    if s in FORBIDDEN_EVAL_SEEDS:
        raise ValueError(f"Seed {s} is forbidden (81000/91000 reserved for canonical evals).")
    return s


def _popcount_u64_34(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint64)
    lo = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hi = ((u >> np.uint64(32)) & np.uint64(3)).astype(np.uint32)
    b0, b1 = _POP8[lo & 0xFF].astype(np.int32), _POP8[(lo >> 8) & 0xFF]
    return b0 + b1 + _POP8[(lo >> 16) & 0xFF] + _POP8[(lo >> 24) & 0xFF] + _POP8[hi]


def decode_world_physics_masks(
    phys_u32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode `compute_world_physics_batch` `[..., 3, 4]` u32 -> `(can_win, legal_ron, tenpai, rii)`.

    Verified (`mahcu_tpu_belief_search.hpp:5895-5908`): `w0`=`can_win[0:32]`, `w1`=`legal_ron[0:32]`,
    `w2` bits 0..1=`can_win[32:34]`, bits 2..3=`legal_ron[32:34]`, bit 4=`tenpai`, bit 7=`opp_rii`.
    """
    p = np.asarray(phys_u32, dtype=np.uint32)
    w0, w1, w2 = p[..., 0].astype(np.uint64), p[..., 1].astype(np.uint64), p[..., 2]
    cw = w0 | ((w2 & np.uint32(3)).astype(np.uint64) << np.uint64(32))
    lr = w1 | (((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64) << np.uint64(32))
    return cw, lr, ((w2 >> np.uint32(4)) & 1) != 0, ((w2 >> np.uint32(7)) & 1) != 0


def match_clustered_delta_stats(
    deltas: np.ndarray,
    cluster_ids: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    disagree_mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Match-clustered mean and Taylor-linearized clustered SE over `C` match clusters.

    Accepts optional non-negative sampling weights `weights` (e.g., Horvitz-Thompson inverse
    inclusion weights `seen[s] / max(kept[s], 1)`) via the Hájek ratio estimator and linearized
    cluster residuals `e_c = sum_{i in c} w_i (d_i - delta_hat)`.
    """
    d_all, c_all = np.asarray(deltas, np.float64).reshape(-1), np.asarray(cluster_ids).reshape(-1)
    if d_all.shape[0] != c_all.shape[0]:
        raise ValueError(f"deltas ({d_all.shape[0]}) and cluster_ids ({c_all.shape[0]}) mismatch")
    sel = np.ones(d_all.shape[0], bool) if mask is None else np.asarray(mask, bool).reshape(-1)
    if sel.shape[0] != d_all.shape[0]:
        raise ValueError("mask length must match deltas")
    if weights is None:
        w_all = np.ones(d_all.shape[0], dtype=np.float64)
    else:
        w_all = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w_all.shape[0] != d_all.shape[0]:
            raise ValueError(f"weights ({w_all.shape[0]}) and deltas ({d_all.shape[0]}) mismatch")
        if bool(np.any(~np.isfinite(w_all))) or bool(np.any(w_all < 0.0)):
            raise ValueError("weights must be finite and non-negative")
        sel = sel & (w_all > 0.0)
    d, c, w = d_all[sel], c_all[sel], w_all[sel]
    n = int(d.size)
    ks = (
        "delta",
        "se",
        "paired_decision_utility_delta",
        "paired_decision_utility_se",
        "pl120_delta",
        "pl120_se",
        "z_score",
        "n_total",
        "n_disagree",
        "disagree_rate",
        "n_clusters",
    )
    w_sum = float(np.sum(w)) if n > 0 else 0.0
    if n == 0 or w_sum <= 0.0:
        return dict.fromkeys(ks, 0.0)
    delta = float(np.sum(w * d)) / w_sum
    _, inv = np.unique(c, return_inverse=True)
    n_cl = int(np.max(inv)) + 1
    resid = np.bincount(inv, weights=w * d, minlength=n_cl) - (
        np.bincount(inv, weights=w, minlength=n_cl) * delta
    )
    se = (
        math.sqrt(max(0.0, (n_cl / max(n_cl - 1, 1)) * float(np.sum(resid * resid)))) / w_sum
        if n_cl > 1
        else 0.0
    )
    dm = (d != 0.0) if disagree_mask is None else np.asarray(disagree_mask, bool).reshape(-1)[sel]
    n_dis = int(np.sum(dm))
    dis_rate = float(np.sum(w[dm])) / w_sum
    p120_d, p120_se = 120.0 * delta, 120.0 * se
    z = (delta / se) if se > 1e-15 else 0.0
    vals = (
        delta,
        se,
        p120_d,
        p120_se,
        p120_d,
        p120_se,
        z,
        float(n),
        float(n_dis),
        dis_rate,
        float(n_cl),
    )
    return dict(zip(ks, vals))


def proposal_coverage_metrics(
    phys_prop_u32: np.ndarray,
    phys_true_u32: np.ndarray,
    opp_riichi: np.ndarray,
    valid_true: np.ndarray | None = None,
) -> dict[str, float]:
    """Ready-hand, structural-wait, legal-Ron, high-value Ron coverage + |W| histogram."""
    pp, pt = np.asarray(phys_prop_u32, np.uint32), np.asarray(phys_true_u32, np.uint32)
    pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
    if pp.ndim != 4 or pp.shape[2:] != (3, 4) or pt.shape != (pp.shape[0], 3, 4):
        raise ValueError(f"Invalid physics shapes: prop={pp.shape}, true={pt.shape}")
    g_cnt, rii = int(pp.shape[0]), np.asarray(opp_riichi, dtype=bool)
    if rii.ndim == 1 and rii.shape[0] == g_cnt:
        rii = np.broadcast_to(rii[:, None], (g_cnt, 3))
    if rii.shape != (g_cnt, 3):
        raise ValueError(f"opp_riichi shape {rii.shape} incompatible with G={g_cnt}")
    if valid_true is not None:
        vt = np.asarray(valid_true).reshape(-1) > 0
        if vt.shape[0] != g_cnt:
            raise ValueError(f"valid_true length {vt.shape[0]} != G={g_cnt}")
        pp, pt, rii = pp[vt], pt[vt], rii[vt]
        g_cnt = int(pp.shape[0])
    p_cw, p_lr, p_ten, _ = decode_world_physics_masks(pp)
    t_cw, t_lr, t_ten, _ = decode_world_physics_masks(pt)
    u_cw, u_lr, any_ten = (
        np.bitwise_or.reduce(p_cw, 1),
        np.bitwise_or.reduce(p_lr, 1),
        np.any(p_ten, 1),
    )
    p_cw_n, t_cw_n = _popcount_u64_34(p_cw), _popcount_u64_34(t_cw)
    h_cw_n = _popcount_u64_34(u_cw & t_cw)
    t_lr_n, h_lr_n = _popcount_u64_34(t_lr), _popcount_u64_34(u_lr & t_lr)

    out: dict[str, float] = {}
    all_m = np.ones((g_cnt, 3), dtype=bool)
    for name, sm in (("all", all_m), ("riichi", rii), ("non_riichi", ~rii)):
        mt, mc, ml = sm & t_ten, sm & (t_cw_n > 0), sm & (t_lr_n > 0)
        nt, nc, nl = int(np.sum(mt)), int(np.sum(mc)), int(np.sum(ml))
        out[f"{name}_ready_cov"] = float(np.mean(any_ten[mt])) if nt else 0.0
        out[f"{name}_struct_wait_cov"] = float(np.mean(h_cw_n[mc] / t_cw_n[mc])) if nc else 0.0
        out[f"{name}_legal_ron_cov"] = float(np.mean(h_lr_n[ml] / t_lr_n[ml])) if nl else 0.0
        out[f"{name}_n_tenpai"], out[f"{name}_n_legal_ron"] = float(nt), float(nl)
        out[f"{name}_n_seats"] = float(np.sum(sm))
    p_dora = (pp[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
    t_dora = (pt[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
    u_hv_lr = np.bitwise_or.reduce(np.where(p_dora >= 3, p_lr, np.uint64(0)), 1)
    t_hv, h_hv_lr_n = (t_lr_n > 0) & (t_dora >= 3), _popcount_u64_34(u_hv_lr & t_lr)
    n_hv = int(np.sum(t_hv))
    out["high_value_legal_ron_cov"] = (
        float(np.mean(h_hv_lr_n[t_hv] / t_lr_n[t_hv])) if n_hv else 0.0
    )
    out["high_value_legal_ron_hit"] = float(np.mean(h_hv_lr_n[t_hv] > 0)) if n_hv else 0.0
    out["high_value_n_legal_ron"] = float(n_hv)
    t_any_lr, u_any_lr = t_lr[:, 0] | t_lr[:, 1] | t_lr[:, 2], u_lr[:, 0] | u_lr[:, 1] | u_lr[:, 2]
    t_any_n, h_any_n = _popcount_u64_34(t_any_lr), _popcount_u64_34(u_any_lr & t_any_lr)
    m_any = t_any_n > 0
    out["any_opp_legal_ron_cov"] = (
        float(np.mean(h_any_n[m_any] / t_any_n[m_any])) if bool(np.any(m_any)) else 0.0
    )
    out["any_opp_n_legal_ron"] = float(np.sum(m_any))
    out["n_valid_roots"] = float(g_cnt)
    for pfx, cnt in (("prop", p_cw_n), ("true", t_cw_n)):
        nz = cnt[cnt > 0]
        for lbl, cond in (("1", nz == 1), ("2", nz == 2), ("3", nz == 3), ("4p", nz >= 4)):
            out[f"{pfx}_wait_hist_{lbl}"] = float(np.mean(cond)) if nz.size else 0.0
    return out


def shortlist_danger_calibration(
    pred_danger: np.ndarray, true_danger: np.ndarray, valid_mask: np.ndarray
) -> dict[str, float]:
    """Brier score, log-loss, 10-bin ECE, and mean rates on shortlisted discard actions."""
    m = np.asarray(valid_mask, dtype=bool)
    p = np.clip(np.asarray(pred_danger, np.float64)[m], 0.0, 1.0)
    y = np.asarray(true_danger, np.float64)[m]
    n = int(p.size)
    ks = ("brier", "log_loss", "ece_10bin", "mean_pred", "mean_true", "n_pairs")
    if n == 0:
        return dict.fromkeys(ks, 0.0)
    pc = np.clip(p, 1.0e-7, 1.0 - 1.0e-7)
    bins = np.minimum((p * 10.0).astype(np.int64), 9)
    ece = float(np.sum(np.abs(np.bincount(bins, p, 10) - np.bincount(bins, y, 10))) / n)
    ll = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    vs = (float(np.mean((p - y) ** 2)), ll, ece, float(np.mean(p)), float(np.mean(y)), float(n))
    return dict(zip(ks, vs))


def compare_shortlist_danger_sources(
    phys_prop_u32: np.ndarray,
    weights: np.ndarray,
    phys_true_u32: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    b2_danger_probs: np.ndarray | None = None,
    valid_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare per-opp & any-opp shortlisted-discard danger: `p_direct` (`b2_danger`) vs `p_worlds`."""
    g_cnt, m_max = len(cand_slots), max((int(c.size) for c in cand_slots), default=0)
    vt: np.ndarray | None = None
    if valid_true is not None:
        vt = np.asarray(valid_true).reshape(-1) > 0
        if vt.shape[0] != g_cnt:
            raise ValueError(f"valid_true length {vt.shape[0]} != G={g_cnt}")
    pw_a, tw_a, pd_a = np.zeros((g_cnt, m_max)), np.zeros((g_cnt, m_max)), np.zeros((g_cnt, m_max))
    pw_o, tw_o = np.zeros((g_cnt, m_max, 3)), np.zeros((g_cnt, m_max, 3))
    pd_o = np.zeros((g_cnt, m_max, 3))
    va_a, va_o = np.zeros((g_cnt, m_max), bool), np.zeros((g_cnt, m_max, 3), bool)
    b2d = None
    if b2_danger_probs is not None:
        b2d = np.clip(np.asarray(b2_danger_probs, np.float64), 0.0, 1.0)
    if g_cnt and m_max:
        pt = np.asarray(phys_true_u32, np.uint32)
        pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
        _, lr_p, _, _ = decode_world_physics_masks(phys_prop_u32)
        _, lr_t, _, _ = decode_world_physics_masks(pt)
        lr_pa = lr_p[:, :, 0] | lr_p[:, :, 1] | lr_p[:, :, 2]
        lr_ta = lr_t[:, 0] | lr_t[:, 1] | lr_t[:, 2]
        ww, db = np.asarray(weights, np.float64), np.asarray(desc_bk, np.int32)
        for g, slots in enumerate(cand_slots):
            if vt is not None and not bool(vt[g]):
                continue
            ws = float(np.sum(ww[g]))
            p_w = (ww[g] / ws) if ws > 0.0 else np.full(ww.shape[1], 1.0 / max(ww.shape[1], 1))
            for m_i, sl in enumerate(slots.tolist()):
                face = int(db[g, sl, rt.DESC_COL_PRIMARY_FACE])
                if int(db[g, sl, rt.DESC_COL_KIND]) in _DISC_KINDS and 0 <= face < 34:
                    bit = np.uint64(1) << np.uint64(face)
                    va_a[g, m_i], va_o[g, m_i, :] = True, True
                    pw_a[g, m_i] = float(p_w @ ((lr_pa[g] & bit) != 0).astype(np.float64))
                    tw_a[g, m_i] = float((lr_ta[g] & bit) != 0)
                    pw_o[g, m_i] = p_w @ ((lr_p[g] & bit) != 0).astype(np.float64)
                    tw_o[g, m_i] = ((lr_t[g] & bit) != 0).astype(np.float64)
                    if b2d is not None and b2d.ndim == 3:
                        pd_o[g, m_i] = b2d[g, :, face]
                        pd_a[g, m_i] = 1.0 - float(np.prod(1.0 - b2d[g, :, face]))
                    elif b2d is not None:
                        pd_a[g, m_i] = float(b2d[g, face])
    w_a = shortlist_danger_calibration(pw_a, tw_a, va_a)
    w_o = shortlist_danger_calibration(pw_o, tw_o, va_o)
    res: dict[str, Any] = {"worlds_any": w_a, "worlds_per_opp": w_o}
    if b2d is not None:
        pairs = [("any", pd_a, tw_a, va_a, w_a)]
        if b2d.ndim == 3:
            pairs.append(("per_opp", pd_o, tw_o, va_o, w_o))
        for tag, pd, ty, vm, wm in pairs:
            dm = shortlist_danger_calibration(pd, ty, vm)
            res[f"direct_{tag}"] = dm
            res[f"direct_minus_worlds_{tag}_brier"] = dm["brier"] - wm["brier"]
            res[f"direct_minus_worlds_{tag}_log_loss"] = dm["log_loss"] - wm["log_loss"]
            res[f"direct_beats_worlds_{tag}"] = bool(dm["brier"] < wm["brier"])
    return res


def _fold_u64_to_i31(val: int) -> int:
    """Fold an arbitrary integer deterministically via SplitMix64 into non-negative int32."""
    z = ((int(val) & 0xFFFFFFFFFFFFFFFF) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return int(z & 0x7FFFFFFF)


def resolve_bank_root_ids(bank: Mapping[str, np.ndarray]) -> np.ndarray:
    """Resolve immutable int32 `bank_root_id` per bank row (`bank_root_id`/`root_id` or `0..N-1`)."""
    n_rows = int(bank["w_true"].shape[0]) if "w_true" in bank else int(bank["state_bytes"].shape[0])
    for key in ("bank_root_id", "root_id"):
        if key in bank:
            raw = np.asarray(bank[key]).reshape(-1)
            if int(raw.shape[0]) != n_rows:
                raise ValueError(f"{key} length {int(raw.shape[0])} != bank rows {n_rows}")
            if raw.size == 0:
                return np.zeros((0,), dtype=np.int32)
            vals = [int(x) for x in raw.tolist()]
            if min(vals) >= -(1 << 31) and max(vals) < (1 << 31):
                return np.asarray(vals, dtype=np.int32)
            return np.asarray([_fold_u64_to_i31(v) for v in vals], dtype=np.int32)
    return np.arange(n_rows, dtype=np.int32)


class _RootIdCopyIdxPoolProxy:
    """Proxy over `BeliefSearchPool` remapping wave-local `copy_idx` to immutable `bank_root_id`.

    In C++ `BeliefSearchPool::load_stage2_wave_ragged` (`mahcu_tpu_belief_search.hpp:4939-4945`),
    `copy_idx_g_k[gk]` is strictly a seed salt (`salt = (u64(u32(skw)) << 16) ^ u64(u32(cix))`)
    driving `wseed`/`cseed` and never indexes a buffer. Remapping wave-local indices `0..D-1` to
    immutable `bank_root_id` guarantees identical future wall tapes across all disagreement subsets
    and wave packings.
    """

    def __init__(self, sp: Any, local_to_bank_root_id: np.ndarray) -> None:
        self._sp = sp
        self._map = np.ascontiguousarray(local_to_bank_root_id, dtype=np.int32).reshape(-1)

    def load_stage2_wave_ragged(self, *args: Any, **kwargs: Any) -> Any:
        if "copy_idx" in kwargs and kwargs["copy_idx"] is not None:
            ci = np.asarray(kwargs["copy_idx"], dtype=np.int32)
            kwargs = dict(kwargs)
            kwargs["copy_idx"] = np.ascontiguousarray(self._map[ci], dtype=np.int32)
        elif len(args) > 8 and args[8] is not None:
            ci = np.asarray(args[8], dtype=np.int32)
            args = (*args[:8], np.ascontiguousarray(self._map[ci], dtype=np.int32), *args[9:])
        return self._sp.load_stage2_wave_ragged(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sp, name)


def _make_grouped_kfold_indices(
    n_rows: int,
    n_folds: int = 5,
    group_ids: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic `(train_idx, val_idx)` splits with zero cross-fold group leakage.

    When `group_ids` is provided, assigns each unique group ID to exactly one fold using
    size-balanced longest-processing-time (LPT) greedy packing (clamping effective fold count to
    `min(n_folds, n_unique_groups)`). When `group_ids is None`, falls back to `i % eff_folds`.
    """
    n_r, k_f = int(n_rows), int(n_folds)
    if n_r < 0:
        raise ValueError(f"n_rows must be >= 0, got {n_r}")
    if k_f < 1:
        raise ValueError(f"n_folds must be >= 1, got {k_f}")
    if n_r == 0:
        return []
    if group_ids is None:
        eff_folds = max(1, min(k_f, n_r))
        if eff_folds == 1:
            all_i = np.arange(n_r, dtype=np.int32)
            return [(all_i, all_i)]
        fold_ids = np.arange(n_r, dtype=np.int32) % eff_folds
    else:
        g_arr = np.asarray(group_ids).reshape(-1)
        if int(g_arr.shape[0]) != n_r:
            raise ValueError(f"group_ids length {int(g_arr.shape[0])} != n_rows {n_r}")
        uniq_g, inv, counts = np.unique(g_arr, return_inverse=True, return_counts=True)
        n_grp = int(uniq_g.size)
        eff_folds = max(1, min(k_f, n_grp))
        if eff_folds == 1:
            all_i = np.arange(n_r, dtype=np.int32)
            return [(all_i, all_i)]
        order = sorted(range(n_grp), key=lambda u: (-int(counts[u]), u))
        fold_loads = [0] * eff_folds
        g_to_fold = np.empty(n_grp, dtype=np.int32)
        for u in order:
            f_best = min(range(eff_folds), key=lambda f: (fold_loads[f], f))
            g_to_fold[u] = f_best
            fold_loads[f_best] += int(counts[u])
        fold_ids = g_to_fold[inv]
    return [
        (
            np.flatnonzero(fold_ids != f).astype(np.int32),
            np.flatnonzero(fold_ids == f).astype(np.int32),
        )
        for f in range(eff_folds)
    ]


def _resolve_cv_group_ids(
    bank: Mapping[str, np.ndarray],
    row_idx: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Resolve CV deal-grouping IDs (`quad_id` -> `match_id` -> `row_index`) for bank rows."""
    idx = np.asarray(row_idx, dtype=np.int64).reshape(-1)
    if "quad_id" in bank:
        qid = np.asarray(bank["quad_id"], dtype=np.int64).reshape(-1)[idx]
        if "opp_id" in bank:
            oid = np.asarray(bank["opp_id"], dtype=np.int64).reshape(-1)[idx]
            if oid.size > 0 and int(np.unique(oid).size) > 1:
                qid = (oid << np.int64(32)) | (qid & np.int64(0xFFFFFFFF))
        return qid, "quad_id"
    if "match_id" in bank:
        return np.asarray(bank["match_id"], dtype=np.int64).reshape(-1)[idx], "match_id"
    if "match_cluster_id" in bank:
        return np.asarray(bank["match_cluster_id"], dtype=np.int64).reshape(-1)[idx], "match_id"
    return None, "row_index"


def fit_infonce_safebayes_calibration(
    s_nce: np.ndarray,
    log_l_sb: np.ndarray,
    dup_mask: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    *,
    k_folds: int = 5,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit exact 2-param convex `(alpha, beta)` via damped Newton (20 iters, 2x2 Hessian)."""
    s, ll = np.asarray(s_nce, np.float64), np.asarray(log_l_sb, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] arrays, got {s.shape} and {ll.shape}")
    k_tot = int(s.shape[1])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
    dm: np.ndarray | None = None
    if dup_mask is not None:
        dm = np.asarray(dup_mask, dtype=bool)
        if dm.shape != s.shape:
            raise ValueError(f"dup_mask shape {dm.shape} != {s.shape}")
    g_ids: np.ndarray | None = None
    if group_ids is not None:
        g_ids = np.asarray(group_ids).reshape(-1)
        if int(g_ids.shape[0]) != int(s.shape[0]):
            raise ValueError(f"group_ids length {int(g_ids.shape[0])} != {int(s.shape[0])}")
    good_rows = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0])
    if bo is not None:
        good_rows = good_rows & np.isfinite(bo[:, 0])
    s, ll = s[good_rows], ll[good_rows]
    if bo is not None:
        bo = bo[good_rows]
    if dm is not None:
        dm = dm[good_rows]
    if g_ids is not None:
        g_ids = g_ids[good_rows]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {"alpha_star": 0.0, "beta_star": 0.0, "grad_norm": 0.0, "n_roots": 0, "configs": {}}
    masked = (~np.isfinite(s)) | (~np.isfinite(ll))
    if bo is not None:
        masked = masked | (~np.isfinite(bo))
    if dm is not None:
        masked = masked | dm
    masked[:, 0] = False
    sc = np.where(masked, 0.0, np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0))
    lc = np.where(masked, 0.0, np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=0.0))
    oc = (
        np.zeros_like(sc, dtype=np.float64)
        if bo is None
        else np.where(masked, 0.0, np.nan_to_num(bo, nan=0.0, posinf=0.0, neginf=0.0))
    )
    sk = ("alpha", "beta", "nll", "top1", "top5", "top16", "mean_rank", "ess", "ess_frac")

    def _eval_subset(
        sc_u: np.ndarray,
        lc_u: np.ndarray,
        oc_u: np.ndarray,
        mask_u: np.ndarray,
        a: float,
        b: float,
    ) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
        z = np.where(mask_u, -1.0e30, oc_u + a * sc_u + b * lc_u)
        mx = np.max(z, axis=1, keepdims=True)
        ex = np.where(mask_u, 0.0, np.exp(np.maximum(z - mx, -700.0)))
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        p = ex / se
        nll = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z[:, 0]))
        ms, ml = np.sum(p * sc_u, axis=1), np.sum(p * lc_u, axis=1)
        grad = np.array([float(np.mean(ms - sc_u[:, 0])), float(np.mean(ml - lc_u[:, 0]))])
        ds, dl = sc_u - ms[:, None], lc_u - ml[:, None]
        h00 = float(np.mean(np.sum(p * ds * ds, axis=1)))
        h01 = float(np.mean(np.sum(p * ds * dl, axis=1)))
        h11 = float(np.mean(np.sum(p * dl * dl, axis=1)))
        z0, zn = z[:, :1], z[:, 1:]
        neg_ok_u = ~mask_u[:, 1:]
        n_val_u = np.maximum(np.sum(~mask_u, axis=1), 1).astype(np.float64)
        rk = 1.0 + np.sum(neg_ok_u & (zn > z0), 1) + 0.5 * np.sum(neg_ok_u & (zn == z0), 1)
        ess_r = 1.0 / np.maximum(np.sum(p * p, axis=1), 1.0e-30)
        v1 = (float(a), float(b), nll, float(np.mean(rk <= 1.0)), float(np.mean(rk <= 5.0)))
        v2 = (float(np.mean(rk <= 16.0)), float(np.mean(rk)), float(np.mean(ess_r)))
        st = dict(zip(sk, (*v1, *v2, float(np.mean(ess_r / n_val_u)))))
        return nll, grad, np.array([[h00, h01], [h01, h11]], np.float64), st

    def _fit_newton(
        sc_u: np.ndarray, lc_u: np.ndarray, oc_u: np.ndarray, mask_u: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        theta, damp, eye2 = np.array([1.0, 0.0], np.float64), 1.0e-8, np.eye(2, dtype=np.float64)
        cur_nll, grad, hess, opt_st = _eval_subset(sc_u, lc_u, oc_u, mask_u, 1.0, 0.0)
        for _ in range(20):
            if float(np.linalg.norm(grad)) < 1.0e-10:
                break
            try:
                step = np.linalg.solve(hess + damp * eye2, grad)
            except np.linalg.LinAlgError:
                damp = min(1.0e4, damp * 10.0)
                continue
            slope, lr, ok = float(np.dot(grad, step)), 1.0, False
            for _ in range(16):
                cand = theta - lr * step
                cn, cg, ch, cst = _eval_subset(
                    sc_u, lc_u, oc_u, mask_u, float(cand[0]), float(cand[1])
                )
                if math.isfinite(cn) and cn <= cur_nll - 1.0e-4 * lr * max(slope, 0.0):
                    theta, cur_nll, grad, hess, opt_st = cand, cn, cg, ch, cst
                    damp, ok = max(1.0e-9, damp * 0.5), True
                    break
                lr *= 0.5
            if not ok:
                damp = min(1.0e4, damp * 10.0)
        return theta, grad, opt_st

    theta, grad, opt_st = _fit_newton(sc, lc, oc, masked)
    cfgs = {
        "infonce_only": _eval_subset(sc, lc, oc, masked, 1.0, 0.0)[3],
        "safebayes_only": _eval_subset(sc, lc, oc, masked, 0.0, 0.35)[3],
        "naive_sum": _eval_subset(sc, lc, oc, masked, 1.0, 0.35)[3],
        "optimal": opt_st,
    }
    res: dict[str, Any] = {
        "alpha_star": float(theta[0]),
        "beta_star": float(theta[1]),
        "grad_norm": float(np.linalg.norm(grad)),
        "n_roots": n_rows,
        "k_total": k_tot,
        "n_masked_neg": int(np.sum(masked[:, 1:])),
        "configs": cfgs,
    }
    if int(k_folds) >= 2:
        splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
        oof_nll = np.zeros(n_rows, dtype=np.float64)
        oof_rk = np.zeros(n_rows, dtype=np.float64)
        oof_ess = np.zeros(n_rows, dtype=np.float64)
        oof_ess_frac = np.zeros(n_rows, dtype=np.float64)
        fold_recs: list[dict[str, float | int]] = []
        for f_i, (tr, va) in enumerate(splits):
            th_f, _, _ = _fit_newton(sc[tr], lc[tr], oc[tr], masked[tr])
            a_f, b_f = float(th_f[0]), float(th_f[1])
            fold_recs.append({"fold": f_i, "n_val": int(va.size), "alpha": a_f, "beta": b_f})
            z_va = np.where(masked[va], -1.0e30, oc[va] + a_f * sc[va] + b_f * lc[va])
            mx_va = np.max(z_va, axis=1, keepdims=True)
            ex_va = np.where(masked[va], 0.0, np.exp(np.maximum(z_va - mx_va, -700.0)))
            se_va = np.maximum(np.sum(ex_va, axis=1, keepdims=True), 1.0e-300)
            p_va = ex_va / se_va
            oof_nll[va] = mx_va[:, 0] + np.log(se_va[:, 0]) - z_va[:, 0]
            neg_ok_va = ~masked[va, 1:]
            z0_va, zn_va = z_va[:, :1], z_va[:, 1:]
            oof_rk[va] = (
                1.0
                + np.sum(neg_ok_va & (zn_va > z0_va), axis=1)
                + 0.5 * np.sum(neg_ok_va & (zn_va == z0_va), axis=1)
            )
            ess_va = 1.0 / np.maximum(np.sum(p_va * p_va, axis=1), 1.0e-30)
            n_val_va = np.maximum(np.sum(~masked[va], axis=1), 1).astype(np.float64)
            oof_ess[va] = ess_va
            oof_ess_frac[va] = ess_va / n_val_va
        res["oof_cv"] = {
            "k_folds": len(splits),
            "grouped": g_ids is not None,
            "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
            "alpha_mean": float(np.mean([r["alpha"] for r in fold_recs])),
            "beta_mean": float(np.mean([r["beta"] for r in fold_recs])),
            "nll": float(np.mean(oof_nll)),
            "top1": float(np.mean(oof_rk <= 1.0)),
            "top5": float(np.mean(oof_rk <= 5.0)),
            "top16": float(np.mean(oof_rk <= 16.0)),
            "mean_rank": float(np.mean(oof_rk)),
            "ess": float(np.mean(oof_ess)),
            "ess_frac": float(np.mean(oof_ess_frac)),
            "folds": fold_recs,
        }
    return res


def extract_world_summary_physics_4d(phys_u32: np.ndarray) -> np.ndarray:
    """Extract compact 4D summary physics `[..., 4]` (tenpai, legal_ron, wait_live, high_dora_ron)."""
    p = np.asarray(phys_u32, dtype=np.uint32)
    _, lr, ten, _ = decode_world_physics_masks(p)
    w2 = p[..., 2]
    wait_live = np.minimum((w2 >> np.uint32(16)) & np.uint32(0xFF), np.uint32(12)).astype(
        np.float64
    )
    dora_red = (w2 >> np.uint32(24)) & np.uint32(0xFF)
    has_lr = lr != np.uint64(0)
    f0 = np.mean(ten.astype(np.float64), axis=-1)
    f1 = np.mean(has_lr.astype(np.float64), axis=-1)
    f2 = np.mean(wait_live / 12.0, axis=-1)
    f3 = np.mean((has_lr & (dora_red >= np.uint32(3))).astype(np.float64), axis=-1)
    return np.stack([f0, f1, f2, f3], axis=-1)


def _softmax_valid_weights_np(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute row-normalized posterior softmax weights over valid, finite proposal slots.

    Clamps shifted log-weights at `-700.0` so every valid world remains strictly positive
    (never underflowing to `0.0`), while invalid/non-finite slots receive exact `0.0` weight.
    """
    sc = np.asarray(scores, dtype=np.float64)
    vb = (np.asarray(valid) > 0) & np.isfinite(sc)
    if sc.ndim != 2 or vb.shape != sc.shape:
        raise ValueError(f"scores {sc.shape} and valid {vb.shape} must be matching 2D arrays")
    if sc.shape[0] == 0 or sc.shape[1] == 0:
        return np.zeros_like(sc, dtype=np.float64)
    mx = np.max(np.where(vb, sc, -np.inf), axis=1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    ex = np.where(vb, np.exp(np.maximum(np.where(vb, sc - mx, -700.0), -700.0)), 0.0)
    se = np.sum(ex, axis=1, keepdims=True)
    return np.where(vb & (se > 0.0), ex / np.maximum(se, 1.0e-300), 0.0)


def shortlist_proposal_capacity_stages(
    phys_pre_u32: np.ndarray | None,
    phys_post_u32: np.ndarray,
    phys_true_u32: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    *,
    pre_weights: np.ndarray | None = None,
    weights_post: np.ndarray | None = None,
    sh_prefixes: Sequence[int] = (32, 16),
    valid_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pre-resample, post-resample, and SeqHalving prefix OT capacity bounds on shortlists."""
    pp_post = np.asarray(phys_post_u32, dtype=np.uint32)
    if pp_post.ndim != 4 or pp_post.shape[2:] != (3, 4):
        raise ValueError(f"phys_post_u32 must have shape (G, K, 3, 4), got {pp_post.shape}")
    g_cnt, k_post = int(pp_post.shape[0]), int(pp_post.shape[1])
    pp_pre: np.ndarray | None = None
    if phys_pre_u32 is not None:
        pp_pre = np.asarray(phys_pre_u32, dtype=np.uint32)
        if pp_pre.ndim != 4 or pp_pre.shape[0] != g_cnt or pp_pre.shape[2:] != (3, 4):
            raise ValueError(
                f"phys_pre_u32 must have shape ({g_cnt}, K_pre, 3, 4), got {pp_pre.shape}"
            )
    w_pre: np.ndarray | None = None
    if pre_weights is not None:
        if pp_pre is None:
            raise ValueError("pre_weights requires phys_pre_u32")
        w_pre = np.asarray(pre_weights, dtype=np.float64)
        k_pre = int(pp_pre.shape[1])
        if w_pre.shape != (g_cnt, k_pre):
            raise ValueError(f"pre_weights shape {w_pre.shape} != {(g_cnt, k_pre)}")
        if (not bool(np.all(np.isfinite(w_pre)))) or bool(np.any(w_pre < 0.0)):
            raise ValueError("pre_weights must be finite and >= 0.0")
    pt = np.asarray(phys_true_u32, dtype=np.uint32)
    pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
    if pt.ndim != 3 or pt.shape != (g_cnt, 3, 4):
        raise ValueError(f"phys_true_u32 must have shape ({g_cnt}, 3, 4), got {pt.shape}")
    db = np.asarray(desc_bk, dtype=np.int32)
    if db.ndim != 3 or db.shape[0] != g_cnt:
        raise ValueError(f"desc_bk must be 3D with leading dim {g_cnt}, got {db.shape}")
    if len(cand_slots) != g_cnt:
        raise ValueError(f"cand_slots length {len(cand_slots)} != {g_cnt}")
    vt = None if valid_true is None else (np.asarray(valid_true).reshape(-1) > 0)
    if vt is not None and int(vt.size) != g_cnt:
        raise ValueError(f"valid_true length {int(vt.size)} != {g_cnt}")
    if weights_post is None:
        w_post = np.ones((g_cnt, k_post), dtype=np.float64)
    else:
        w_post = np.asarray(weights_post, dtype=np.float64)
        if w_post.shape != (g_cnt, k_post):
            raise ValueError(f"weights_post shape {w_post.shape} != {(g_cnt, k_post)}")
        if (not bool(np.all(np.isfinite(w_post)))) or bool(np.any(w_post < 0.0)):
            raise ValueError("weights_post must be finite and >= 0.0")
    pairs: list[tuple[int, int]] = []
    for g, slots in enumerate(cand_slots):
        if vt is not None and not bool(vt[g]):
            continue
        for sl in np.asarray(slots, dtype=np.int32).tolist():
            face = int(db[g, sl, rt.DESC_COL_PRIMARY_FACE])
            if int(db[g, sl, rt.DESC_COL_KIND]) in _DISC_KINDS and 0 <= face < 34:
                pairs.append((g, face))
    n_pairs = len(pairs)
    if n_pairs == 0 or g_cnt == 0 or k_post == 0:
        return {"n_pairs": 0, "stages": {}}
    g_idx = np.asarray([p[0] for p in pairs], dtype=np.int32)
    bits = np.uint64(1) << np.asarray([p[1] for p in pairs], dtype=np.uint64)

    def _any_masks(pu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, lr, _, _ = decode_world_physics_masks(pu)
        dora = (pu[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
        lr_hv = np.where(dora >= np.uint32(3), lr, np.uint64(0))
        return (
            lr[..., 0] | lr[..., 1] | lr[..., 2],
            lr_hv[..., 0] | lr_hv[..., 1] | lr_hv[..., 2],
        )

    t_lr, t_hv = _any_masks(pt)
    y_lr = (t_lr[g_idx] & bits) != 0
    y_hv = (t_hv[g_idx] & bits) != 0

    def _stage_stats(
        pu: np.ndarray, ww: np.ndarray | None, *, mask_zero_weight_cov: bool = True
    ) -> dict[str, Any]:
        ks = int(pu.shape[1])
        m_lr, m_hv = _any_masks(pu)
        if ww is None:
            pw = np.full((g_cnt, ks), 1.0 / max(ks, 1), dtype=np.float64)
            pos_w: np.ndarray | None = None
        else:
            ws = np.sum(ww, axis=1, keepdims=True)
            pw = np.where(ws > 0.0, ww / np.maximum(ws, 1.0e-30), 0.0)
            pos_w = (ww[g_idx] > 0.0) if mask_zero_weight_cov else None
        pw_p = pw[g_idx]
        res_s: dict[str, Any] = {"k_stage": ks}
        for tag, mm, yy in (("legal_ron", m_lr, y_lr), ("high_value_ron", m_hv, y_hv)):
            hit_pk = (mm[g_idx] & bits[:, None]) != 0
            if pos_w is not None:
                hit_pk = hit_pk & pos_w
            cov = np.any(hit_pk, axis=1)
            p_event = float(np.mean(yy))
            p_cov = float(np.mean(cov))
            p_sel = float(np.mean(np.sum(pw_p * hit_pk.astype(np.float64), axis=1)))
            p_hit = float(np.mean(cov[yy])) if bool(np.any(yy)) else 0.0
            res_s[tag] = {
                "p_event": p_event,
                "p_cov": p_cov,
                "p_sel": p_sel,
                "p_hit_given_event": p_hit,
                "ot_floor": p_event - p_cov,
                "ot_floor_pos": max(0.0, p_event - p_cov),
                "missed_event_mass": float(np.mean(yy & (~cov))),
            }
        return res_s

    stages: dict[str, Any] = {}
    if pp_pre is not None and int(pp_pre.shape[1]) > 0:
        # Keep pre_resample proposal coverage (`p_cov`, `p_hit_given_event`) intact across the
        # full proposal bank while weighting `p_sel` by normalized posterior `pre_weights`.
        stages["pre_resample"] = _stage_stats(pp_pre, w_pre, mask_zero_weight_cov=False)
    stages["post_resample"] = _stage_stats(pp_post, w_post, mask_zero_weight_cov=True)
    for p_len in sh_prefixes:
        kp = min(max(int(p_len), 1), k_post)
        stages[f"prefix_{int(p_len)}"] = _stage_stats(
            pp_post[:, :kp], w_post[:, :kp], mask_zero_weight_cov=True
        )
    return {"n_pairs": n_pairs, "stages": stages}


def fit_deployment_pool_residual(
    scores_nce: np.ndarray,
    log_l_sb: np.ndarray,
    phys_feats: np.ndarray,
    valid_prop: np.ndarray,
    k_folds: int = 5,
    ridge_l2: float = 0.1,
    *,
    alpha_nce: float = 1.0,
    beta_nce: float = 0.0,
    group_ids: np.ndarray | None = None,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """5-fold CV fit of deployment-pool objective `E[lse_{w in C} s(w) - s(w*)]` with full ridge.

    Pool `C` is strictly `col 1..K-1` (NEVER masking `wp == wt`, only `valid_prop == 0` or
    non-finite entries); full-vector L2 anchors `(a - alpha_nce)^2 + (b - beta_nce)^2 + ||gamma||^2`.
    When `base_offset` (`[N, K]`) is provided, adds fixed `1.0 * base_offset` to both col 0 (`w*`)
    and pool cols `1..K-1` (`C`), matching deployed `_runtime.py` (`log_w_mis + alpha * g + ...`).
    """
    s, ll = np.asarray(scores_nce, np.float64), np.asarray(log_l_sb, np.float64)
    pf = np.asarray(phys_feats, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] scores/log_l, got {s.shape} vs {ll.shape}")
    if pf.ndim == 4 and pf.shape[2:] == (3, 4):
        pf = extract_world_summary_physics_4d(pf)
    if pf.ndim != 3 or pf.shape[:2] != s.shape:
        raise ValueError(f"phys_feats shape {pf.shape} incompatible with {s.shape}")
    n_in, k_tot, d_pf = int(s.shape[0]), int(s.shape[1]), int(pf.shape[2])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
    g_ids: np.ndarray | None = None
    if group_ids is not None:
        g_ids = np.asarray(group_ids).reshape(-1)
        if int(g_ids.shape[0]) != n_in:
            raise ValueError(f"group_ids length {int(g_ids.shape[0])} != {n_in}")
    vp_raw = np.asarray(valid_prop)
    if vp_raw.shape == (n_in, k_tot):
        vp_c = vp_raw[:, 1:] > 0
    elif vp_raw.shape == (n_in, k_tot - 1):
        vp_c = vp_raw > 0
    else:
        raise ValueError(f"valid_prop shape {vp_raw.shape} incompatible with ({n_in}, {k_tot})")
    lam = float(ridge_l2)
    if (not math.isfinite(lam)) or lam <= 0.0:
        raise ValueError(f"ridge_l2 must be finite and > 0, got {ridge_l2!r}")

    fin_0 = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0]) & np.all(np.isfinite(pf[:, 0]), axis=1)
    pool_ok_all = (
        vp_c & np.isfinite(s[:, 1:]) & np.isfinite(ll[:, 1:]) & np.all(np.isfinite(pf[:, 1:]), 2)
    )
    if bo is not None:
        fin_0 = fin_0 & np.isfinite(bo[:, 0])
        pool_ok_all = pool_ok_all & np.isfinite(bo[:, 1:])
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, pf, pool_ok = s[row_ok], ll[row_ok], pf[row_ok], pool_ok_all[row_ok]
    if bo is not None:
        bo = bo[row_ok]
    if g_ids is not None:
        g_ids = g_ids[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {"n_roots": 0, "k_pool": k_tot - 1, "ridge_l2": lam, "cv_arms": {}, "full_fit": {}}

    x_full = np.concatenate([s[:, :, None], ll[:, :, None], pf], axis=-1)
    x_full = np.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)
    o_full = (
        np.zeros((n_rows, k_tot), dtype=np.float64)
        if bo is None
        else np.nan_to_num(bo, nan=0.0, posinf=0.0, neginf=0.0)
    )
    a0, b0 = float(alpha_nce), float(beta_nce)

    def _fit_dep(
        x_tr: np.ndarray, o_tr: np.ndarray, ok_tr: np.ndarray, anchor: np.ndarray
    ) -> np.ndarray:
        p_dim = int(x_tr.shape[2])
        x0, xc = x_tr[:, 0, :], x_tr[:, 1:, :]
        o0, oc = o_tr[:, 0], o_tr[:, 1:]
        eye_p = np.eye(p_dim, dtype=np.float64)
        theta = anchor.copy()

        def _obj(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            z0 = o0 + x0 @ th
            zc = np.where(ok_tr, oc + np.einsum("nkp,p->nk", xc, th), -1.0e30)
            mx = np.max(zc, axis=1, keepdims=True)
            ex = np.where(ok_tr, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
            se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
            pc = ex / se
            diff_th = th - anchor
            l_dep = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z0))
            val = l_dep + 0.5 * lam * float(np.dot(diff_th, diff_th))
            mu_x = np.einsum("nk,nkp->np", pc, xc)
            grad = np.mean(mu_x - x0, axis=0) + lam * diff_th
            dx = xc - mu_x[:, None, :]
            hess = np.einsum("nkp,nkq->pq", dx * pc[:, :, None], dx) / float(x0.shape[0])
            return val, grad, hess + lam * eye_p

        cur, grad, hess = _obj(theta)
        damp = 1.0e-9
        for _ in range(30):
            if float(np.linalg.norm(grad)) < 1.0e-10:
                break
            try:
                step = np.linalg.solve(hess + damp * eye_p, grad)
            except np.linalg.LinAlgError:
                damp = min(1.0e4, damp * 10.0)
                continue
            slope, lr, ok = float(np.dot(grad, step)), 1.0, False
            for _ in range(20):
                cand = theta - lr * step
                cv, cg, ch = _obj(cand)
                if math.isfinite(cv) and cv <= cur - 1.0e-4 * lr * max(slope, 0.0):
                    theta, cur, grad, hess, damp, ok = (
                        cand,
                        cv,
                        cg,
                        ch,
                        max(1.0e-10, damp * 0.5),
                        True,
                    )
                    break
                lr *= 0.5
            if not ok:
                damp = min(1.0e4, damp * 10.0)
        return theta

    def _eval_rows(
        x_v: np.ndarray, o_v: np.ndarray, ok_v: np.ndarray, th: np.ndarray
    ) -> dict[str, np.ndarray]:
        z0 = o_v[:, 0] + x_v[:, 0, :] @ th
        zc = np.where(ok_v, o_v[:, 1:] + np.einsum("nkp,p->nk", x_v[:, 1:, :], th), -1.0e30)
        mx = np.max(zc, axis=1, keepdims=True)
        ex = np.where(ok_v, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        pc = ex / se
        lse_c = mx[:, 0] + np.log(se[:, 0])
        l_dep = lse_c - z0
        nll = np.logaddexp(z0, lse_c) - z0
        rk = (
            1.0 + np.sum(ok_v & (zc > z0[:, None]), 1) + 0.5 * np.sum(ok_v & (zc == z0[:, None]), 1)
        )
        ess = 1.0 / np.maximum(np.sum(pc * pc, axis=1), 1.0e-30)
        nv = np.maximum(np.sum(ok_v, axis=1), 1).astype(np.float64)
        return {"l_dep": l_dep, "nll": nll, "rank": rk, "ess": ess, "ess_frac": ess / nv}

    anc2 = np.array([a0, b0], dtype=np.float64)
    anc_p = np.concatenate([anc2, np.zeros(d_pf, dtype=np.float64)])
    splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
    eff_folds = len(splits)
    arm_names = ("infonce_only", "infonce_plus_sb", "dep_2d", "dep_phys")
    oof: dict[str, dict[str, np.ndarray]] = {
        nm: {mk: np.zeros(n_rows, np.float64) for mk in ("l_dep", "nll", "rank", "ess", "ess_frac")}
        for nm in arm_names
    }
    inv_mask_all = np.concatenate([np.zeros((n_rows, 1), bool), ~pool_ok], axis=1)
    for tr, va in splits:
        cal_tr = fit_infonce_safebayes_calibration(
            s[tr],
            ll[tr],
            dup_mask=inv_mask_all[tr],
            k_folds=1,
            base_offset=(None if bo is None else o_full[tr]),
        )
        th_map = {
            "infonce_only": np.array([1.0, 0.0], dtype=np.float64),
            "infonce_plus_sb": np.array([cal_tr["alpha_star"], cal_tr["beta_star"]], np.float64),
            "dep_2d": _fit_dep(x_full[tr, :, :2], o_full[tr], pool_ok[tr], anc2),
            "dep_phys": _fit_dep(x_full[tr], o_full[tr], pool_ok[tr], anc_p),
        }
        for nm, th in th_map.items():
            ev = _eval_rows(x_full[va, :, : th.size], o_full[va], pool_ok[va], th)
            for mk, arr in ev.items():
                oof[nm][mk][va] = arr

    cv_arms: dict[str, dict[str, float]] = {}
    for nm in arm_names:
        rk = oof[nm]["rank"]
        cv_arms[nm] = {
            "l_dep": float(np.mean(oof[nm]["l_dep"])),
            "nll": float(np.mean(oof[nm]["nll"])),
            "top1": float(np.mean(rk <= 1.0)),
            "top5": float(np.mean(rk <= 5.0)),
            "top16": float(np.mean(rk <= 16.0)),
            "mean_rank": float(np.mean(rk)),
            "ess": float(np.mean(oof[nm]["ess"])),
            "ess_frac": float(np.mean(oof[nm]["ess_frac"])),
        }
    th2_full = _fit_dep(x_full[:, :, :2], o_full, pool_ok, anc2)
    thp_full = _fit_dep(x_full, o_full, pool_ok, anc_p)
    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": eff_folds,
        "grouped_cv": g_ids is not None,
        "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
        "ridge_l2": lam,
        "anchor": [a0, b0],
        "n_invalid_prop": int(np.sum(~pool_ok)),
        "cv_arms": cv_arms,
        "full_fit": {
            "dep_2d": {"alpha": float(th2_full[0]), "beta": float(th2_full[1])},
            "dep_phys": {
                "alpha": float(thp_full[0]),
                "beta": float(thp_full[1]),
                "gamma": [float(v) for v in thp_full[2:].tolist()],
            },
        },
    }


def fit_dep_phys_frozen_scale(
    scores_nce: np.ndarray,
    log_l_sb: np.ndarray,
    phi_6d: np.ndarray,
    valid_prop: np.ndarray,
    *,
    alpha_star: float,
    beta_star: float,
    k_folds: int = 5,
    lam_grid: Sequence[float] = (0.2, 0.5, 1.0, 2.0),
    max_nll_worsen: float = 0.01,
    min_ess_ratio: float = 0.85,
    group_ids: np.ndarray | None = None,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """5-fold CV fit of decoupled 6D `dep_phys` residual `gamma` under FROZEN `(alpha*, beta*)`.

    Never modifies `(alpha_star, beta_star)`. Minimizes exact strictly convex negative-only pool
    objective `mean_i [lse(base_lw[i, 1:] + phi[i, 1:] @ gamma) - (base_lw[i, 0] + phi[i, 0] @ gamma)]
    + 0.5 * lam * ||gamma||^2` over `gamma` alone (col 0 = `w*`, cols `1:` = deployment pool `C`,
    never masking `wp == wt`), where `base_lw = base_offset + alpha* * s + beta* * l` has fixed
    coefficient `1.0` on `base_offset`, selecting `best_lam` by lowest 5-fold OOF `L_dep` subject
    to `oof_nll <= base_nll + max_nll_worsen` and `oof_ess >= min_ess_ratio * base_ess`.
    """
    s, ll = np.asarray(scores_nce, np.float64), np.asarray(log_l_sb, np.float64)
    phi = np.asarray(phi_6d, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] scores/log_l, got {s.shape} vs {ll.shape}")
    if phi.ndim != 3 or phi.shape[:2] != s.shape or phi.shape[2] < 1:
        raise ValueError(f"phi_6d shape {phi.shape} incompatible with {s.shape}")
    a_star, b_star = float(alpha_star), float(beta_star)
    if (not math.isfinite(a_star)) or (not math.isfinite(b_star)):
        raise ValueError(f"alpha_star ({a_star!r}) and beta_star ({b_star!r}) must be finite")
    lams = tuple(float(x) for x in lam_grid)
    if not lams or any((not math.isfinite(x)) or x <= 0.0 for x in lams):
        raise ValueError(f"lam_grid must contain positive finite floats, got {lam_grid!r}")
    n_in, k_tot, d_phi = int(s.shape[0]), int(s.shape[1]), int(phi.shape[2])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
    g_ids: np.ndarray | None = None
    if group_ids is not None:
        g_ids = np.asarray(group_ids).reshape(-1)
        if int(g_ids.shape[0]) != n_in:
            raise ValueError(f"group_ids length {int(g_ids.shape[0])} != {n_in}")
    vp_raw = np.asarray(valid_prop)
    if vp_raw.shape == (n_in, k_tot):
        vp_c = vp_raw[:, 1:] > 0
    elif vp_raw.shape == (n_in, k_tot - 1):
        vp_c = vp_raw > 0
    else:
        raise ValueError(f"valid_prop shape {vp_raw.shape} incompatible with ({n_in}, {k_tot})")

    fin_0 = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0]) & np.all(np.isfinite(phi[:, 0]), axis=1)
    pool_ok_all = (
        vp_c & np.isfinite(s[:, 1:]) & np.isfinite(ll[:, 1:]) & np.all(np.isfinite(phi[:, 1:]), 2)
    )
    if bo is not None:
        fin_0 = fin_0 & np.isfinite(bo[:, 0])
        pool_ok_all = pool_ok_all & np.isfinite(bo[:, 1:])
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, phi, pool_ok = s[row_ok], ll[row_ok], phi[row_ok], pool_ok_all[row_ok]
    if bo is not None:
        bo = bo[row_ok]
    if g_ids is not None:
        g_ids = g_ids[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {
            "n_roots": 0,
            "k_pool": k_tot - 1,
            "k_folds": 0,
            "d_phi": d_phi,
            "alpha_star": a_star,
            "beta_star": b_star,
            "lam_grid": list(lams),
            "max_nll_worsen": float(max_nll_worsen),
            "min_ess_ratio": float(min_ess_ratio),
            "n_invalid_prop": 0,
            "base_cv": {},
            "grid": {},
            "selected_lam": None,
            "accepted": False,
            "gamma": [0.0] * d_phi,
            "selected_oof": {},
        }

    s_clean = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    l_clean = np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=0.0)
    o_clean = (
        np.zeros_like(s_clean, dtype=np.float64)
        if bo is None
        else np.nan_to_num(bo, nan=0.0, posinf=0.0, neginf=0.0)
    )
    base_lw = o_clean + a_star * s_clean + b_star * l_clean
    phi_c = np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)
    eye_d = np.eye(d_phi, dtype=np.float64)

    def _fit_gamma(
        b_tr: np.ndarray, p_tr: np.ndarray, ok_tr: np.ndarray, lam_v: float
    ) -> tuple[np.ndarray, float]:
        b0, bc = b_tr[:, 0], b_tr[:, 1:]
        p0, pc_f = p_tr[:, 0, :], p_tr[:, 1:, :]
        gamma = np.zeros(d_phi, dtype=np.float64)

        def _obj(gm: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            z0 = b0 + p0 @ gm
            zc = np.where(ok_tr, bc + np.einsum("nkd,d->nk", pc_f, gm), -1.0e30)
            mx = np.max(zc, axis=1, keepdims=True)
            ex = np.where(ok_tr, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
            se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
            p_w = ex / se
            val = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z0)) + 0.5 * lam_v * float(
                np.dot(gm, gm)
            )
            mu_p = np.einsum("nk,nkd->nd", p_w, pc_f)
            grad = np.mean(mu_p - p0, axis=0) + lam_v * gm
            dp = pc_f - mu_p[:, None, :]
            hess = np.einsum("nkd,nke->de", dp * p_w[:, :, None], dp) / float(b0.shape[0])
            return val, grad, hess + lam_v * eye_d

        cur, grad, hess = _obj(gamma)
        damp = 1.0e-9
        for _ in range(30):
            if float(np.linalg.norm(grad)) < 1.0e-10:
                break
            try:
                step = np.linalg.solve(hess + damp * eye_d, grad)
            except np.linalg.LinAlgError:
                damp = min(1.0e4, damp * 10.0)
                continue
            slope, lr, ok = float(np.dot(grad, step)), 1.0, False
            for _ in range(20):
                cand = gamma - lr * step
                cv, cg, ch = _obj(cand)
                if math.isfinite(cv) and cv <= cur - 1.0e-4 * lr * max(slope, 0.0):
                    gamma, cur, grad, hess, damp, ok = (
                        cand,
                        cv,
                        cg,
                        ch,
                        max(1.0e-10, damp * 0.5),
                        True,
                    )
                    break
                lr *= 0.5
            if not ok:
                damp = min(1.0e4, damp * 10.0)
        return gamma, float(np.linalg.norm(grad))

    def _eval_rows(
        b_v: np.ndarray, p_v: np.ndarray, ok_v: np.ndarray, gm: np.ndarray
    ) -> dict[str, np.ndarray]:
        z0 = b_v[:, 0] + p_v[:, 0, :] @ gm
        zc = np.where(ok_v, b_v[:, 1:] + np.einsum("nkd,d->nk", p_v[:, 1:, :], gm), -1.0e30)
        mx = np.max(zc, axis=1, keepdims=True)
        ex = np.where(ok_v, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        pc = ex / se
        lse_c = mx[:, 0] + np.log(se[:, 0])
        l_dep = lse_c - z0
        nll = np.logaddexp(z0, lse_c) - z0
        rk = (
            1.0 + np.sum(ok_v & (zc > z0[:, None]), 1) + 0.5 * np.sum(ok_v & (zc == z0[:, None]), 1)
        )
        ess = 1.0 / np.maximum(np.sum(pc * pc, axis=1), 1.0e-30)
        nv = np.maximum(np.sum(ok_v, axis=1), 1).astype(np.float64)
        return {"l_dep": l_dep, "nll": nll, "rank": rk, "ess": ess, "ess_frac": ess / nv}

    def _agg(d: Mapping[str, np.ndarray]) -> dict[str, float]:
        rk = d["rank"]
        return {
            "l_dep": float(np.mean(d["l_dep"])),
            "nll": float(np.mean(d["nll"])),
            "top1": float(np.mean(rk <= 1.0)),
            "top5": float(np.mean(rk <= 5.0)),
            "top16": float(np.mean(rk <= 16.0)),
            "mean_rank": float(np.mean(rk)),
            "ess": float(np.mean(d["ess"])),
            "ess_frac": float(np.mean(d["ess_frac"])),
        }

    base_cv = _agg(_eval_rows(base_lw, phi_c, pool_ok, np.zeros(d_phi, dtype=np.float64)))
    base_nll, base_ess, base_ldep = base_cv["nll"], base_cv["ess"], base_cv["l_dep"]
    splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
    eff_folds = len(splits)

    grid_out: dict[str, Any] = {}
    best_lam: float | None = None
    best_ldep = base_ldep
    for lam_v in lams:
        oof = {
            mk: np.zeros(n_rows, np.float64) for mk in ("l_dep", "nll", "rank", "ess", "ess_frac")
        }
        for tr, va in splits:
            gm_f, _ = _fit_gamma(base_lw[tr], phi_c[tr], pool_ok[tr], lam_v)
            ev = _eval_rows(base_lw[va], phi_c[va], pool_ok[va], gm_f)
            for mk, arr in ev.items():
                oof[mk][va] = arr
        oof_st = _agg(oof)
        oof_st["delta_l_dep"] = oof_st["l_dep"] - base_ldep
        oof_st["delta_nll"] = oof_st["nll"] - base_nll
        oof_st["ess_ratio_vs_base"] = oof_st["ess"] / max(base_ess, 1.0e-12)
        passes_guard = (oof_st["nll"] <= base_nll + float(max_nll_worsen) + 1.0e-12) and (
            oof_st["ess"] >= float(min_ess_ratio) * base_ess - 1.0e-12
        )
        improves = oof_st["l_dep"] < base_ldep - 1.0e-12
        gm_full, gn_full = _fit_gamma(base_lw, phi_c, pool_ok, lam_v)
        grid_out[str(lam_v)] = {
            "lam": lam_v,
            "oof": oof_st,
            "passes_guard": bool(passes_guard),
            "improves_l_dep": bool(improves),
            "gamma": [float(x) for x in gm_full.tolist()],
            "grad_norm": gn_full,
        }
        if passes_guard and improves and oof_st["l_dep"] < best_ldep:
            best_ldep = oof_st["l_dep"]
            best_lam = lam_v

    accepted = best_lam is not None
    sel_gamma = grid_out[str(best_lam)]["gamma"] if accepted else [0.0] * d_phi
    sel_oof = grid_out[str(best_lam)]["oof"] if accepted else base_cv
    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": eff_folds,
        "grouped_cv": g_ids is not None,
        "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
        "d_phi": d_phi,
        "alpha_star": a_star,
        "beta_star": b_star,
        "lam_grid": list(lams),
        "max_nll_worsen": float(max_nll_worsen),
        "min_ess_ratio": float(min_ess_ratio),
        "n_invalid_prop": int(np.sum(~pool_ok)),
        "base_cv": base_cv,
        "grid": grid_out,
        "selected_lam": best_lam,
        "accepted": accepted,
        "gamma": sel_gamma,
        "selected_oof": sel_oof,
    }


def evaluate_runtime_ess_tempered_oof(
    scores_nce: np.ndarray,
    log_l_sb: np.ndarray,
    valid_prop: np.ndarray,
    dup_mask: np.ndarray | None = None,
    *,
    group_ids: np.ndarray | None = None,
    k_folds: int = 5,
    ess_floor: float = 0.05,
    target_k_worlds: int = 64,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score OOF `(alpha*, beta*)` under exact runtime `safebayes_temper_weights_np` ESS tempering.

    On each grouped fold, fits `(alpha_fold, beta_fold)` on the training split and applies live S6
    root-dependent ESS tempering (`rt.safebayes_temper_weights_np` over the deployment pool `C`
    only, zero `w*` leakage into `eta_eff`) to evaluate aligned OOF `L_dep`, `NLL`, rank, `ESS`,
    and `mean_eta_eff`. When `base_offset` (`[N, K]`) is provided, adds fixed `1.0 * base_offset`
    to both `w*` and pool `C`.
    """
    s, ll = np.asarray(scores_nce, np.float64), np.asarray(log_l_sb, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] scores/log_l, got {s.shape} vs {ll.shape}")
    n_in, k_tot = int(s.shape[0]), int(s.shape[1])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
    dm: np.ndarray | None = None
    if dup_mask is not None:
        dm = np.asarray(dup_mask, dtype=bool)
        if dm.shape != s.shape:
            raise ValueError(f"dup_mask shape {dm.shape} != {s.shape}")
    g_ids: np.ndarray | None = None
    if group_ids is not None:
        g_ids = np.asarray(group_ids).reshape(-1)
        if int(g_ids.shape[0]) != n_in:
            raise ValueError(f"group_ids length {int(g_ids.shape[0])} != {n_in}")
    vp_raw = np.asarray(valid_prop)
    if vp_raw.shape == (n_in, k_tot):
        vp_c = vp_raw[:, 1:] > 0
    elif vp_raw.shape == (n_in, k_tot - 1):
        vp_c = vp_raw > 0
    else:
        raise ValueError(f"valid_prop shape {vp_raw.shape} incompatible with ({n_in}, {k_tot})")

    fin_0 = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0])
    pool_ok_all = vp_c & np.isfinite(s[:, 1:]) & np.isfinite(ll[:, 1:])
    if bo is not None:
        fin_0 = fin_0 & np.isfinite(bo[:, 0])
        pool_ok_all = pool_ok_all & np.isfinite(bo[:, 1:])
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, pool_ok = s[row_ok], ll[row_ok], pool_ok_all[row_ok]
    if bo is not None:
        bo = bo[row_ok]
    if dm is not None:
        dm = dm[row_ok]
    if g_ids is not None:
        g_ids = g_ids[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {
            "n_roots": 0,
            "k_pool": k_tot - 1,
            "k_folds": 0,
            "grouped_cv": g_ids is not None,
            "n_groups": 0,
            "ess_floor": float(ess_floor),
            "target_k_worlds": int(target_k_worlds),
            "oof_nll": 0.0,
            "oof_l_dep": 0.0,
            "top1": 0.0,
            "top5": 0.0,
            "top16": 0.0,
            "mean_rank": 0.0,
            "ess": 0.0,
            "ess_frac": 0.0,
            "mean_eta_eff": 0.0,
            "mean_beta_requested": 0.0,
            "tempered_root_frac": 0.0,
        }

    splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
    oof_l_dep = np.zeros(n_rows, dtype=np.float64)
    oof_nll = np.zeros(n_rows, dtype=np.float64)
    oof_rk = np.zeros(n_rows, dtype=np.float64)
    oof_ess = np.zeros(n_rows, dtype=np.float64)
    oof_ess_frac = np.zeros(n_rows, dtype=np.float64)
    oof_eta_eff = np.zeros(n_rows, dtype=np.float64)
    oof_beta_req = np.zeros(n_rows, dtype=np.float64)
    oof_tempered = np.zeros(n_rows, dtype=np.float64)
    for tr, va in splits:
        cal_tr = fit_infonce_safebayes_calibration(
            s[tr],
            ll[tr],
            dup_mask=(None if dm is None else dm[tr]),
            k_folds=1,
            base_offset=(None if bo is None else bo[tr]),
        )
        a_f = float(cal_tr["alpha_star"])
        b_f = float(cal_tr["beta_star"])
        eta_req = max(0.0, b_f)
        s_va, l_va, ok_va = s[va], ll[va], pool_ok[va]
        s_pool = np.where(ok_va, np.nan_to_num(s_va[:, 1:], nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        l_pool = np.where(ok_va, np.nan_to_num(l_va[:, 1:], nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        if bo is not None:
            o_va = bo[va]
            o_pool = np.where(
                ok_va, np.nan_to_num(o_va[:, 1:], nan=0.0, posinf=0.0, neginf=0.0), 0.0
            )
            base_pool = o_pool + a_f * s_pool
            o0_va: np.ndarray | float = o_va[:, 0]
        else:
            base_pool = a_f * s_pool
            o0_va = 0.0
        log_w_c, w_c, eta_eff_va, _ = rt.safebayes_temper_weights_np(
            base_pool,
            l_pool,
            ok_va.astype(np.uint8),
            np.ones(int(va.size), dtype=np.uint8),
            eta_req,
            float(ess_floor),
            target_k_worlds=int(target_k_worlds),
        )
        z0 = o0_va + a_f * s_va[:, 0] + eta_eff_va * l_va[:, 0]
        zc = np.where(ok_va, log_w_c, -1.0e30)
        mx = np.max(zc, axis=1, keepdims=True)
        ex = np.where(ok_va, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        lse_c = mx[:, 0] + np.log(se[:, 0])
        oof_l_dep[va] = lse_c - z0
        oof_nll[va] = np.logaddexp(z0, lse_c) - z0
        oof_rk[va] = (
            1.0
            + np.sum(ok_va & (zc > z0[:, None]), axis=1)
            + 0.5 * np.sum(ok_va & (zc == z0[:, None]), axis=1)
        )
        ess_va = 1.0 / np.maximum(np.sum(w_c * w_c, axis=1), 1.0e-30)
        nv_va = np.maximum(np.sum(ok_va, axis=1), 1).astype(np.float64)
        oof_ess[va] = ess_va
        oof_ess_frac[va] = ess_va / nv_va
        oof_eta_eff[va] = eta_eff_va
        oof_beta_req[va] = eta_req
        oof_tempered[va] = (eta_eff_va < eta_req - 1.0e-6).astype(np.float64)

    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": len(splits),
        "grouped_cv": g_ids is not None,
        "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
        "ess_floor": float(ess_floor),
        "target_k_worlds": int(target_k_worlds),
        "oof_nll": float(np.mean(oof_nll)),
        "oof_l_dep": float(np.mean(oof_l_dep)),
        "top1": float(np.mean(oof_rk <= 1.0)),
        "top5": float(np.mean(oof_rk <= 5.0)),
        "top16": float(np.mean(oof_rk <= 16.0)),
        "mean_rank": float(np.mean(oof_rk)),
        "ess": float(np.mean(oof_ess)),
        "ess_frac": float(np.mean(oof_ess_frac)),
        "mean_eta_eff": float(np.mean(oof_eta_eff)),
        "mean_beta_requested": float(np.mean(oof_beta_req)),
        "tempered_root_frac": float(np.mean(oof_tempered)),
    }


def _extract_shortlist_tile_mask_np(
    desc_bk_h: np.ndarray, h_cands: Sequence[np.ndarray]
) -> np.ndarray:
    """Build `[G, 34]` float32 mask of ALL shortlisted discard tile faces per root."""
    g_sz = len(h_cands)
    mask = np.zeros((g_sz, 34), dtype=np.float32)
    if g_sz == 0:
        return mask
    db = np.asarray(desc_bk_h, dtype=np.int32)
    for g, cs in enumerate(h_cands):
        for slot in np.asarray(cs, dtype=np.int32).tolist():
            kind = int(db[g, slot, rt.DESC_COL_KIND])
            face = int(db[g, slot, rt.DESC_COL_PRIMARY_FACE])
            if kind in _DISC_KINDS and 0 <= face < 34:
                mask[g, face] = 1.0
    return mask


def _condition_worlds_on_truth_mask(
    w_prop: np.ndarray,
    wv_prop: np.ndarray,
    phys_prop: np.ndarray,
    base_lw: np.ndarray,
    w_true: np.ndarray,
    phys_true: np.ndarray,
    cand_tile_mask: np.ndarray | None,
    mode: str,
    *,
    w_true_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Semi-oracle truth-mask conditioning for the 4-step telescopic gap attribution ladder.

    Strictly nested modes:
      - `"tenpai_non_rii"`: matches true tenpai status on all non-Riichi opponent seats.
      - `"lr_shortlist"`: `tenpai_non_rii` + exact per-seat legal-Ron mask on `cand_tile_mask`.
      - `"lr_shortlist_value"`: `lr_shortlist` + exact `(0 | 1..2 | >=3)` dora+red tier on seats
        with active shortlist legal-Ron.

    When >= 1 proposal world matches on root `g`, applies exact Bayes conditioning (preserving
    `base_lw` on matching worlds, masking non-matching to `-inf`, zero `w_true` leakage). When
    0 proposal worlds match (proposal support hole), injects `w_true[g]` at slot 0 and reports
    `fallback_true_rate`.
    """
    if mode not in _SEMI_ORACLE_MODES:
        raise ValueError(f"Unsupported semi-oracle mode={mode!r}; expected {_SEMI_ORACLE_MODES}")
    wp = np.asarray(w_prop, dtype=np.uint8)
    wvp = np.asarray(wv_prop, dtype=np.uint8)
    pp = np.asarray(phys_prop, dtype=np.uint32)
    blw = np.asarray(base_lw, dtype=np.float64)
    wt = np.asarray(w_true, dtype=np.uint8)
    pt = np.asarray(phys_true, dtype=np.uint32)
    if wt.ndim == 4 and wt.shape[1] == 1:
        wt = wt[:, 0]
    if pt.ndim == 4 and pt.shape[1] == 1:
        pt = pt[:, 0]
    if wp.ndim != 4 or wp.shape[2:] != (4, 37):
        raise ValueError(f"w_prop must have shape (G, K, 4, 37), got {wp.shape}")
    g_sz, k_sz = int(wp.shape[0]), int(wp.shape[1])
    if wvp.shape != (g_sz, k_sz) or blw.shape != (g_sz, k_sz) or pp.shape != (g_sz, k_sz, 3, 4):
        raise ValueError(
            f"Shape mismatch: w_prop={wp.shape}, wv={wvp.shape}, lw={blw.shape}, phys={pp.shape}"
        )
    if wt.shape != (g_sz, 4, 37) or pt.shape != (g_sz, 3, 4):
        raise ValueError(f"True world/phys shape mismatch: w_true={wt.shape}, phys_true={pt.shape}")
    if g_sz == 0 or k_sz == 0:
        return (
            wp.copy(),
            wvp.copy(),
            blw.copy(),
            {
                "n_roots": float(g_sz),
                "mean_match_frac": 0.0,
                "matched_root_rate": 0.0,
                "fallback_true_rate": 0.0,
                "mean_matched_worlds": 0.0,
            },
        )

    wtv = (
        np.ones(g_sz, dtype=bool)
        if w_true_valid is None
        else (np.asarray(w_true_valid).reshape(-1) > 0)
    )
    if int(wtv.size) != g_sz:
        raise ValueError(f"w_true_valid length {int(wtv.size)} != G={g_sz}")

    _, lr_p, ten_p, _ = decode_world_physics_masks(pp)
    _, lr_t, ten_t, rii_t = decode_world_physics_masks(pt)
    valid = (wvp > 0) & np.isfinite(blw)

    non_rii = ~rii_t[:, None, :]
    match = valid & np.all((~non_rii) | (ten_p == ten_t[:, None, :]), axis=-1)

    if mode in ("lr_shortlist", "lr_shortlist_value"):
        if cand_tile_mask is None:
            cand_bits = np.full((g_sz,), (np.uint64(1) << np.uint64(34)) - np.uint64(1), np.uint64)
        else:
            cm = np.asarray(cand_tile_mask, dtype=np.float32)
            if cm.shape != (g_sz, 34):
                raise ValueError(f"cand_tile_mask shape {cm.shape} != ({g_sz}, 34)")
            bits34 = (np.uint64(1) << np.arange(34, dtype=np.uint64))[None, :]
            cand_bits = np.bitwise_or.reduce((cm > 0.5).astype(np.uint64) * bits34, axis=-1)
        lr_p_c = lr_p & cand_bits[:, None, None]
        lr_t_c = lr_t & cand_bits[:, None]
        match = match & np.all(lr_p_c == lr_t_c[:, None, :], axis=-1)
        if mode == "lr_shortlist_value":
            dora_p = (pp[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
            dora_t = (pt[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
            tier_p = np.where(dora_p >= 3, 2, np.where(dora_p >= 1, 1, 0))
            tier_t = np.where(dora_t >= 3, 2, np.where(dora_t >= 1, 1, 0))
            has_sl_ron = lr_t_c[:, None, :] != np.uint64(0)
            match = match & np.all((~has_sl_ron) | (tier_p == tier_t[:, None, :]), axis=-1)

    w_out = wp.copy()
    wv_out = wvp.copy()
    lw_out = blw.copy()
    n_valid_r = np.sum(valid, axis=-1)
    n_match_r = np.sum(match, axis=-1)
    n_matched_roots = 0
    n_fallback_roots = 0
    match_fracs: list[float] = []
    matched_cnts: list[float] = []
    n_eval_roots = 0

    for g in range(g_sz):
        if not bool(wtv[g]):
            continue
        n_eval_roots += 1
        nm = int(n_match_r[g])
        nv = int(n_valid_r[g])
        match_fracs.append(float(nm) / float(max(nv, 1)))
        matched_cnts.append(float(nm))
        if nm >= 1:
            n_matched_roots += 1
            mg = match[g]
            wv_out[g] = mg.astype(np.uint8)
            lw_out[g] = np.where(mg, blw[g], -np.inf)
        else:
            n_fallback_roots += 1
            w_out[g, 0] = wt[g]
            wv_out[g] = 0
            wv_out[g, 0] = 1
            lw_out[g] = -np.inf
            lw_out[g, 0] = 0.0

    den = float(max(n_eval_roots, 1))
    stats = {
        "n_roots": float(n_eval_roots),
        "mean_match_frac": float(np.mean(match_fracs)) if match_fracs else 0.0,
        "matched_root_rate": float(n_matched_roots) / den if n_eval_roots else 0.0,
        "fallback_true_rate": float(n_fallback_roots) / den if n_eval_roots else 0.0,
        "mean_matched_worlds": float(np.mean(matched_cnts)) if matched_cnts else 0.0,
    }
    return w_out, wv_out, lw_out, stats


def _decompose_settlement_metric(
    y_ron: np.ndarray,
    s_true: np.ndarray,
    d_true: np.ndarray,
    p_w: np.ndarray,
    s_w: np.ndarray,
    d_w: np.ndarray,
) -> dict[str, float]:
    """Exact settlement MSE & bias decomposition into Ron prob, cond severity, and wait-val cov."""
    n = int(y_ron.size)
    ks = (
        "n_pairs",
        "mse_total",
        "rmse_total",
        "mean_pred",
        "mean_true",
        "bias_total",
        "binary_ron_brier",
        "binary_ron_bias",
        "mean_ron_pred",
        "mean_ron_true",
        "mse_binary_ron",
        "mse_severity",
        "mse_wait_value_cross",
        "mse_const_sev",
        "cond_sev_true",
        "cond_sev_worlds",
        "cond_sev_bias",
        "cond_sev_bias_covered",
        "bias_from_ron_prob",
        "bias_from_cond_sev",
        "wait_value_cov_gap",
        "cov_p_s_worlds",
        "n_true_rons",
        "n_covered_true_rons",
    )
    if n == 0:
        return dict.fromkeys(ks, 0.0)
    sum_y = float(np.sum(y_ron))
    sum_p = float(np.sum(p_w))
    mu_s_true = float(np.sum(y_ron * s_true)) / sum_y if sum_y > 1.0e-12 else 0.0
    mu_s_worlds = float(np.sum(p_w * s_w)) / sum_p if sum_p > 1.0e-12 else 0.0
    cov_m = (y_ron > 0.5) & (p_w > 1.0e-12)
    n_cov = int(np.sum(cov_m))
    cond_sev_bias_cov = float(np.mean(s_true[cov_m] - s_w[cov_m])) if n_cov > 0 else 0.0

    mse_total = float(np.mean((d_w - d_true) ** 2))
    ron_brier = float(np.mean((p_w - y_ron) ** 2))
    err_bin = mu_s_true * (p_w - y_ron)
    err_sev = p_w * (s_w - mu_s_true) - y_ron * (s_true - mu_s_true)
    mse_bin = float(np.mean(err_bin * err_bin))
    mse_sev = float(np.mean(err_sev * err_sev))
    mse_cross = float(2.0 * np.mean(err_bin * err_sev))
    mse_const = float(np.mean((p_w * mu_s_true - d_true) ** 2))

    mean_p, mean_y = float(np.mean(p_w)), float(np.mean(y_ron))
    mean_pred, mean_true = float(np.mean(d_w)), float(np.mean(d_true))
    bias_from_ron = (mean_y - mean_p) * mu_s_true
    bias_from_sev = mean_p * (mu_s_true - mu_s_worlds)
    wait_val_cov_gap = float(np.mean(y_ron * (1.0 - p_w) * (s_true - mu_s_true)))
    act_w = p_w > 1.0e-12
    cov_p_s_w = (
        float(np.mean(p_w * s_w) - mean_p * float(np.mean(s_w[act_w])))
        if bool(np.any(act_w))
        else 0.0
    )
    vals = (
        float(n),
        mse_total,
        math.sqrt(max(0.0, mse_total)),
        mean_pred,
        mean_true,
        mean_pred - mean_true,
        ron_brier,
        mean_p - mean_y,
        mean_p,
        mean_y,
        mse_bin,
        mse_sev,
        mse_cross,
        mse_const,
        mu_s_true,
        mu_s_worlds,
        mu_s_true - mu_s_worlds,
        cond_sev_bias_cov,
        bias_from_ron,
        bias_from_sev,
        wait_val_cov_gap,
        cov_p_s_w,
        sum_y,
        float(n_cov),
    )
    return dict(zip(ks, vals))


def _reversal_stats_for_roots(
    ref_list: Sequence[np.ndarray], score_list: Sequence[np.ndarray], tol: float
) -> dict[str, float]:
    n_tot = len(ref_list)
    ks = (
        "n_roots",
        "n_nontrivial",
        "n_reversals",
        "reversal_rate",
        "reversal_rate_nontrivial",
        "mean_regret",
        "mean_regret_nontrivial",
    )
    if n_tot == 0:
        return dict.fromkeys(ks, 0.0)
    revs: list[float] = []
    regs: list[float] = []
    nt_revs: list[float] = []
    nt_regs: list[float] = []
    for l_ref, p_sc in zip(ref_list, score_list):
        min_l = float(np.min(l_ref))
        max_l = float(np.max(l_ref))
        min_p = float(np.min(p_sc))
        min_p_m = p_sc <= (min_p + 1.0e-12)
        rev = float(np.mean(l_ref[min_p_m] > (min_l + tol)))
        reg = float(np.mean(l_ref[min_p_m]) - min_l)
        revs.append(rev)
        regs.append(reg)
        if (max_l - min_l) > tol:
            nt_revs.append(rev)
            nt_regs.append(reg)
    n_nt = len(nt_revs)
    return {
        "n_roots": float(n_tot),
        "n_nontrivial": float(n_nt),
        "n_reversals": float(np.sum(revs)),
        "reversal_rate": float(np.mean(revs)),
        "reversal_rate_nontrivial": float(np.mean(nt_revs)) if n_nt else 0.0,
        "mean_regret": float(np.mean(regs)),
        "mean_regret_nontrivial": float(np.mean(nt_regs)) if n_nt else 0.0,
    }


def compute_stage0_settlement_and_reversal_metrics(
    *,
    p_true_34: np.ndarray,
    s_pts_true_34: np.ndarray,
    du_true_34: np.ndarray,
    p_worlds_34: np.ndarray,
    s_pts_worlds_34: np.ndarray,
    du_worlds_34: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    is_threat: np.ndarray,
    du_true_red5_3: np.ndarray | None = None,
    du_worlds_red5_3: np.ndarray | None = None,
    b2_danger_probs: np.ndarray | None = None,
    valid_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Zero-rollout Stage-0 settlement MSE decomposition (`pts` & `V_GRP`) + reversal rates.

    Uses `inject_worlds_priv_extra_and_dealin_batch` outputs on `w_true[:, None]` vs worlds:
    `expected_ron_pts` is conditional `E[S_pts | Ron]` (`D_f^{pts} = deal_in_prob * expected_ron_pts`),
    while `ron_util_delta` (`<= 0` on deal-in) is unconditional (`D_f^{V_GRP} = -ron_util_delta`).
    """
    g_cnt = len(cand_slots)
    pt = np.asarray(p_true_34, dtype=np.float64)
    spt = np.asarray(s_pts_true_34, dtype=np.float64)
    dut = np.asarray(du_true_34, dtype=np.float64)
    pw = np.asarray(p_worlds_34, dtype=np.float64)
    spw = np.asarray(s_pts_worlds_34, dtype=np.float64)
    duw = np.asarray(du_worlds_34, dtype=np.float64)
    db = np.asarray(desc_bk, dtype=np.int32)
    thr = np.asarray(is_threat, dtype=bool).reshape(-1)
    if thr.shape[0] != g_cnt:
        raise ValueError(f"is_threat length {thr.shape[0]} != G={g_cnt}")
    vt = (
        np.ones(g_cnt, dtype=bool)
        if valid_true is None
        else (np.asarray(valid_true).reshape(-1) > 0)
    )
    if vt.shape[0] != g_cnt:
        raise ValueError(f"valid_true length {vt.shape[0]} != G={g_cnt}")
    dut_r5 = None if du_true_red5_3 is None else np.asarray(du_true_red5_3, dtype=np.float64)
    duw_r5 = None if du_worlds_red5_3 is None else np.asarray(du_worlds_red5_3, dtype=np.float64)
    b2d = None
    if b2_danger_probs is not None:
        b2_raw = np.clip(np.asarray(b2_danger_probs, dtype=np.float64), 0.0, 1.0)
        b2d = (1.0 - np.prod(1.0 - b2_raw, axis=1)) if b2_raw.ndim == 3 else b2_raw

    y_l, spt_l, dpt_l, svt_l, dvt_l = [], [], [], [], []
    pw_l, spw_l, dpw_l, svw_l, dvw_l = [], [], [], [], []
    r_dvt, r_dpt, r_pw, r_b2, r_dvw, r_dpw = [], [], [], [], [], []

    for g, slots in enumerate(cand_slots):
        if not bool(vt[g]):
            continue
        seen_fr: set[tuple[int, int]] = set()
        g_dvt, g_dpt, g_pw, g_b2, g_dvw, g_dpw = [], [], [], [], [], []
        for sl in np.asarray(slots, dtype=np.int32).tolist():
            kind = int(db[g, sl, rt.DESC_COL_KIND])
            face = int(db[g, sl, rt.DESC_COL_PRIMARY_FACE])
            red = (
                int(db[g, sl, rt.DESC_COL_PRIMARY_RED])
                if db.shape[-1] > rt.DESC_COL_PRIMARY_RED
                else 0
            )
            if kind not in _DISC_KINDS or not (0 <= face < 34):
                continue
            key_fr = (face, 1 if red == 1 else 0)
            if key_fr in seen_fr:
                continue
            seen_fr.add(key_fr)
            sr = _RED5_FACE_TO_SUIT.get(face, -1) if key_fr[1] == 1 else -1

            p_t_i = float(pt[g, face])
            s_pt_i = float(spt[g, face])
            d_pt_i = p_t_i * s_pt_i
            du_t_i = (
                float(dut_r5[g, sr]) if (sr >= 0 and dut_r5 is not None) else float(dut[g, face])
            )
            d_vt_i = -du_t_i
            s_vt_i = (d_vt_i / p_t_i) if p_t_i > 1.0e-12 else 0.0

            p_w_i = float(pw[g, face])
            s_pw_i = float(spw[g, face])
            d_pw_i = p_w_i * s_pw_i
            du_w_i = (
                float(duw_r5[g, sr]) if (sr >= 0 and duw_r5 is not None) else float(duw[g, face])
            )
            d_vw_i = -du_w_i
            s_vw_i = (d_vw_i / p_w_i) if p_w_i > 1.0e-12 else 0.0

            y_l.append(p_t_i)
            spt_l.append(s_pt_i)
            dpt_l.append(d_pt_i)
            svt_l.append(s_vt_i)
            dvt_l.append(d_vt_i)
            pw_l.append(p_w_i)
            spw_l.append(s_pw_i)
            dpw_l.append(d_pw_i)
            svw_l.append(s_vw_i)
            dvw_l.append(d_vw_i)

            g_dvt.append(d_vt_i)
            g_dpt.append(d_pt_i)
            g_pw.append(p_w_i)
            g_dvw.append(d_vw_i)
            g_dpw.append(d_pw_i)
            if b2d is not None:
                g_b2.append(float(b2d[g, face]))

        if bool(thr[g]) and len(g_dvt) >= 2:
            r_dvt.append(np.asarray(g_dvt, dtype=np.float64))
            r_dpt.append(np.asarray(g_dpt, dtype=np.float64))
            r_pw.append(np.asarray(g_pw, dtype=np.float64))
            r_dvw.append(np.asarray(g_dvw, dtype=np.float64))
            r_dpw.append(np.asarray(g_dpw, dtype=np.float64))
            if b2d is not None:
                r_b2.append(np.asarray(g_b2, dtype=np.float64))

    y_a = np.asarray(y_l, dtype=np.float64)
    pw_a = np.asarray(pw_l, dtype=np.float64)
    pts_dec = _decompose_settlement_metric(
        y_a,
        np.asarray(spt_l, dtype=np.float64),
        np.asarray(dpt_l, dtype=np.float64),
        pw_a,
        np.asarray(spw_l, dtype=np.float64),
        np.asarray(dpw_l, dtype=np.float64),
    )
    vgrp_dec = _decompose_settlement_metric(
        y_a,
        np.asarray(svt_l, dtype=np.float64),
        np.asarray(dvt_l, dtype=np.float64),
        pw_a,
        np.asarray(svw_l, dtype=np.float64),
        np.asarray(dvw_l, dtype=np.float64),
    )
    revs: dict[str, Any] = {
        "n_threat_roots_ge2": len(r_dvt),
        "true_vgrp_vs_p_worlds": _reversal_stats_for_roots(r_dvt, r_pw, 1.0e-9),
        "true_vgrp_vs_worlds_vgrp": _reversal_stats_for_roots(r_dvt, r_dvw, 1.0e-9),
        "true_pts_vs_p_worlds": _reversal_stats_for_roots(r_dpt, r_pw, 1.0e-6),
        "true_pts_vs_worlds_pts": _reversal_stats_for_roots(r_dpt, r_dpw, 1.0e-6),
        "worlds_vgrp_vs_p_worlds": _reversal_stats_for_roots(r_dvw, r_pw, 1.0e-9),
        "worlds_pts_vs_p_worlds": _reversal_stats_for_roots(r_dpw, r_pw, 1.0e-6),
    }
    if b2d is not None:
        revs["true_vgrp_vs_b2_danger"] = _reversal_stats_for_roots(r_dvt, r_b2, 1.0e-9)
        revs["true_pts_vs_b2_danger"] = _reversal_stats_for_roots(r_dpt, r_b2, 1.0e-6)
        revs["worlds_vgrp_vs_b2_danger"] = _reversal_stats_for_roots(r_dvw, r_b2, 1.0e-9)
        revs["worlds_pts_vs_b2_danger"] = _reversal_stats_for_roots(r_dpw, r_b2, 1.0e-6)
    return {
        "n_valid_roots": int(np.sum(vt)),
        "pts": pts_dec,
        "vgrp": vgrp_dec,
        "reversals": revs,
    }


def _clustered_mean_se_np(vals: np.ndarray, cluster_ids: np.ndarray) -> tuple[float, float, int]:
    """Exact sample mean and Taylor-linearized cluster-robust SE over possibly unequal clusters."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    c = np.asarray(cluster_ids).reshape(-1)
    if v.shape[0] != c.shape[0]:
        raise ValueError(f"vals ({v.shape[0]}) and cluster_ids ({c.shape[0]}) length mismatch")
    n = int(v.size)
    if n == 0:
        return 0.0, 0.0, 0
    mu = float(np.mean(v))
    _, inv = np.unique(c, return_inverse=True)
    n_cl = int(np.max(inv)) + 1
    if n_cl <= 1:
        return mu, 0.0, n_cl
    resid = np.bincount(inv, weights=v, minlength=n_cl) - (
        np.bincount(inv, minlength=n_cl).astype(np.float64) * mu
    )
    se = math.sqrt(max(0.0, (n_cl / float(n_cl - 1)) * float(np.sum(resid * resid)))) / float(n)
    return mu, se, n_cl


def _bf16_u16_to_f32_local(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


def _extract_dealer_and_honba_from_tok(
    tok_pub: np.ndarray | None, g_cnt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `opp_is_dealer [G, 3]` bool and `honba [G]` f64 from public tokens (or defaults)."""
    opp_is_dealer = np.zeros((g_cnt, 3), dtype=bool)
    honba = np.zeros((g_cnt,), dtype=np.float64)
    if tok_pub is None or g_cnt == 0:
        return opp_is_dealer, honba
    tok = np.asarray(tok_pub)
    if tok.ndim == 3 and int(tok.shape[0]) == g_cnt:
        t_rows, t_cols = int(tok.shape[1]), int(tok.shape[2])
        if t_rows >= 38 and t_cols > 4:
            opp_is_dealer = _bf16_u16_to_f32_local(tok[:, 35:38, 4]) > 0.5
        if t_rows > 38 and t_cols > 12:
            honba = np.rint(
                np.maximum(_bf16_u16_to_f32_local(tok[:, 38, 12]).astype(np.float64) * 8.0, 0.0)
            )
    return opp_is_dealer, honba


def _extract_hero_ron_pts_per_pair_np(
    phys_u32: np.ndarray,
    g_idx: np.ndarray,
    faces: np.ndarray,
    opp_is_dealer: np.ndarray,
    honba: np.ndarray,
) -> np.ndarray:
    """Compute exact hero settlement point loss per shortlist discard pair from packed `phys_u32`.

    Supports both bank physics `(G, N, 3, 4)` -> `(P, N)` and true physics `(G, 3, 4)` -> `(P,)`.
    Uses `w3` packed mean base points `((w3 >> 14) & 0x3FF) * 10`, dealer 6x vs non-dealer 4x
    ceil-100 payment, multi-Ron summation, and `300 * honba` when any opponent has legal Ron.
    """
    pu = np.asarray(phys_u32, dtype=np.uint32)
    bits = np.uint64(1) << np.asarray(faces, dtype=np.uint64)
    _, lr, _, _ = decode_world_physics_masks(pu)
    bp_i64 = ((pu[..., 3] >> np.uint32(14)) & np.uint32(0x3FF)).astype(np.int64) * 10
    if pu.ndim == 4:
        mult_i64 = np.where(opp_is_dealer[:, None, :], 6, 4).astype(np.int64)
        seat_pts = (((bp_i64 * mult_i64 + 99) // 100) * 100).astype(np.float64)
        lr_p = lr[g_idx]
        hit_p = (lr_p & bits[:, None, None]) != 0
        any_ron = np.any(hit_p, axis=2)
        base_pay = np.sum(np.where(hit_p, seat_pts[g_idx], 0.0), axis=2)
        return base_pay + np.where(any_ron, (300.0 * honba[g_idx])[:, None], 0.0)
    if pu.ndim == 3:
        mult_i64 = np.where(opp_is_dealer, 6, 4).astype(np.int64)
        seat_pts = (((bp_i64 * mult_i64 + 99) // 100) * 100).astype(np.float64)
        lr_p = lr[g_idx]
        hit_p = (lr_p & bits[:, None]) != 0
        any_ron = np.any(hit_p, axis=1)
        base_pay = np.sum(np.where(hit_p, seat_pts[g_idx], 0.0), axis=1)
        return base_pay + np.where(any_ron, 300.0 * honba[g_idx], 0.0)
    raise ValueError(f"Expected 3D or 4D phys_u32, got shape {pu.shape}")


def _enum_weak_compositions(total: int, n_parts: int) -> list[tuple[int, ...]]:
    """Enumerate all `n_parts`-tuples of non-negative integers summing to `total`."""
    if n_parts <= 0:
        return [()] if total == 0 else []
    if n_parts == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for head in range(total + 1):
        for tail in _enum_weak_compositions(total - head, n_parts - 1):
            out.append((head, *tail))
    return out


def exact_snis_covariance_identity(
    p_star: np.ndarray,
    r_branches: np.ndarray,
    branch_counts: Sequence[int] | np.ndarray,
    f_vals: np.ndarray,
    *,
    w_model: np.ndarray | None = None,
    max_compositions: int = 200_000,
) -> dict[str, Any]:
    """Exact finite-`N` enumeration of Report #6.1 (#7) §4.1–§4.2 `B` vs `B^+` SNIS identities.

    Given discrete target distribution `p_star [S]`, branch proposal laws `r_branches [B, S]`,
    deterministic branch quotas `branch_counts [B]` (`N = sum_b k_b >= 1`), scalar moment
    `f_vals [S]`, and optional unnormalized model weights `w_model [S]` (defaulting to exact
    density ratio `w*(x) = p*(x) / q(x)` with `q = (1/N) sum_b k_b r_b`), exactly enumerates
    all bank multisets `B` and truth-inserted Neal conditional ensembles `B^+` to verify:
      - `total_err == protocol_err + calib_err` identically;
      - under exact `w*`, `calib_err = E[f_hat(B^+) - f(X*)] == 0` for EVERY finite `N >= 1`;
      - `protocol_err = E[f_hat(B) - f_hat(B^+)] == -Cov_B(Z_B*, f_hat(B))` identically.
    """
    ps = np.asarray(p_star, dtype=np.float64).reshape(-1)
    fv = np.asarray(f_vals, dtype=np.float64).reshape(-1)
    n_states = int(ps.shape[0])
    if n_states == 0 or fv.shape != (n_states,):
        raise ValueError(f"p_star {ps.shape} and f_vals {fv.shape} must be non-empty matching 1D")
    if (not bool(np.all(np.isfinite(ps)))) or bool(np.any(ps < 0.0)):
        raise ValueError("p_star must be finite and >= 0.0")
    if not math.isclose(float(np.sum(ps)), 1.0, abs_tol=1.0e-9):
        raise ValueError(f"p_star must sum to 1.0, got {float(np.sum(ps))}")
    if not bool(np.all(np.isfinite(fv))):
        raise ValueError("f_vals must be finite")

    rb = np.asarray(r_branches, dtype=np.float64)
    if rb.ndim == 1:
        rb = rb[None, :]
    if rb.ndim != 2 or rb.shape[1] != n_states:
        raise ValueError(f"r_branches must have shape (B, {n_states}), got {rb.shape}")
    kc = np.asarray(branch_counts, dtype=np.int64).reshape(-1)
    n_branches = int(rb.shape[0])
    if kc.shape != (n_branches,) or bool(np.any(kc < 0)):
        raise ValueError(f"branch_counts must be {n_branches} non-negative ints, got {kc!r}")
    k_tot = int(np.sum(kc))
    if k_tot <= 0:
        raise ValueError("sum(branch_counts) must be >= 1")
    for b in range(n_branches):
        if int(kc[b]) > 0:
            if (not bool(np.all(np.isfinite(rb[b])))) or bool(np.any(rb[b] < 0.0)):
                raise ValueError(f"r_branches[{b}] must be finite and >= 0.0")
            if not math.isclose(float(np.sum(rb[b])), 1.0, abs_tol=1.0e-9):
                raise ValueError(f"Active r_branches[{b}] must sum to 1.0")

    q_mix = np.sum((kc.astype(np.float64) / float(k_tot))[:, None] * rb, axis=0)
    if bool(np.any((ps > 0.0) & (q_mix <= 0.0))):
        raise ValueError("Absolute continuity violated: p_star > 0 where mixture q_mix == 0")
    w_star = np.where(q_mix > 0.0, ps / np.maximum(q_mix, 1.0e-300), 0.0)
    if w_model is None:
        w_eff = w_star.copy()
    else:
        w_eff = np.asarray(w_model, dtype=np.float64).reshape(-1)
        if w_eff.shape != (n_states,) or (not bool(np.all(np.isfinite(w_eff)))):
            raise ValueError(f"w_model must be finite shape ({n_states},), got {w_eff.shape}")
        if bool(np.any(w_eff < 0.0)):
            raise ValueError("w_model must be >= 0.0")

    active_b = [b for b in range(n_branches) if int(kc[b]) > 0]
    branch_comps: list[list[tuple[tuple[int, ...], float]]] = []
    tot_cards = 1
    for b in active_b:
        kb = int(kc[b])
        sup_s = [s for s in range(n_states) if rb[b, s] > 0.0]
        comps_b = _enum_weak_compositions(kb, len(sup_s))
        tot_cards *= len(comps_b)
        if tot_cards > int(max_compositions):
            raise ValueError(
                f"Enumeration size {tot_cards} exceeds max_compositions={max_compositions}"
            )
        log_kb_fact = math.lgamma(kb + 1)
        entries_b: list[tuple[tuple[int, ...], float]] = []
        for c_sub in comps_b:
            full_c = [0] * n_states
            log_p = log_kb_fact
            for idx_s, cnt in zip(sup_s, c_sub):
                full_c[idx_s] = cnt
                if cnt > 0:
                    log_p += cnt * math.log(float(rb[b, idx_s])) - math.lgamma(cnt + 1)
            entries_b.append((tuple(full_c), math.exp(log_p)))
        branch_comps.append(entries_b)

    # Exact Neal conditional branch responsibilities rho[b, x] = k_b r_b(x) / (N q_mix(x)).
    rho_bx = np.zeros((len(active_b), n_states), dtype=np.float64)
    for bi, b in enumerate(active_b):
        rho_bx[bi] = np.where(
            q_mix > 0.0,
            (float(kc[b]) * rb[b]) / np.maximum(float(k_tot) * q_mix, 1.0e-300),
            0.0,
        )

    import itertools

    mean_b = 0.0
    mean_b_plus = 0.0
    e_z_eff = 0.0
    e_z_eff_f = 0.0
    e_z_star = 0.0
    e_z_star_f = 0.0
    prob_sum = 0.0
    n_comps = 0
    inv_n = 1.0 / float(k_tot)

    for prod_item in itertools.product(*branch_comps):
        n_comps += 1
        p_bank = 1.0
        n_vec = np.zeros(n_states, dtype=np.int64)
        c_mat: list[tuple[int, ...]] = []
        for c_b, pb in prod_item:
            p_bank *= pb
            c_mat.append(c_b)
            n_vec += np.asarray(c_b, dtype=np.int64)
        prob_sum += p_bank

        w_sum_b = float(np.dot(n_vec, w_eff))
        wf_sum_b = float(np.dot(n_vec, w_eff * fv))
        f_hat_b = (wf_sum_b / w_sum_b) if w_sum_b > 0.0 else 0.0
        z_eff_b = w_sum_b * inv_n
        z_star_b = float(np.dot(n_vec, w_star)) * inv_n

        mean_b += p_bank * f_hat_b
        e_z_eff += p_bank * z_eff_b
        e_z_eff_f += p_bank * z_eff_b * f_hat_b
        e_z_star += p_bank * z_star_b
        e_z_star_f += p_bank * z_star_b * f_hat_b

        # Exact conditional expectation E[f_hat(B^+) | B] over X* ~ p_star and Neal slot j*.
        e_f_plus_given_b = 0.0
        for x in range(n_states):
            px = float(ps[x])
            if px <= 0.0:
                continue
            wx = float(w_eff[x])
            wfx = wx * float(fv[x])
            for bi, b in enumerate(active_b):
                rho = float(rho_bx[bi, x])
                if rho <= 0.0:
                    continue
                inv_kb = 1.0 / float(kc[b])
                c_b = c_mat[bi]
                for y in range(n_states):
                    cy = c_b[y]
                    if cy <= 0:
                        continue
                    w_sum_p = w_sum_b - float(w_eff[y]) + wx
                    wf_sum_p = wf_sum_b - float(w_eff[y] * fv[y]) + wfx
                    f_hat_p = (wf_sum_p / w_sum_p) if w_sum_p > 0.0 else 0.0
                    e_f_plus_given_b += px * rho * (float(cy) * inv_kb) * f_hat_p
        mean_b_plus += p_bank * e_f_plus_given_b

    mean_true = float(np.dot(ps, fv))
    total_err = mean_b - mean_true
    protocol_err = mean_b - mean_b_plus
    calib_err = mean_b_plus - mean_true
    cov_z_f = e_z_eff_f - e_z_eff * mean_b
    cov_z_rel_f = (cov_z_f / e_z_eff) if e_z_eff > 0.0 else 0.0
    cov_z_star_f = e_z_star_f - e_z_star * mean_b
    return {
        "k_total": k_tot,
        "n_states": n_states,
        "n_compositions": n_comps,
        "prob_sum": prob_sum,
        "q_mix": [float(x) for x in q_mix.tolist()],
        "mean_B": mean_b,
        "mean_B_plus": mean_b_plus,
        "mean_true": mean_true,
        "total_err": total_err,
        "protocol_err": protocol_err,
        "calib_err": calib_err,
        "conservation_err": abs(total_err - (protocol_err + calib_err)),
        "e_z_b": e_z_eff,
        "e_z_star": e_z_star,
        "cov_z_f": cov_z_f,
        "neg_cov_z_f": -cov_z_f,
        "cov_z_rel_f": cov_z_rel_f,
        "neg_cov_z_rel_f": -cov_z_rel_f,
        "cov_z_star_f": cov_z_star_f,
        "neg_cov_z_star_f": -cov_z_star_f,
        "snis_identity_err": abs(total_err - (-cov_z_f)),
        "protocol_cov_star_err": abs(protocol_err - (-cov_z_star_f)),
    }


def compute_matched_bank_calibration_decomp(
    *,
    phys_bank_u32: np.ndarray,
    phys_true_u32: np.ndarray,
    scores_bank: np.ndarray,
    score_true: np.ndarray,
    world_valid: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    valid_true: np.ndarray | None = None,
    branch_id_u8: np.ndarray | None = None,
    p_e_f64: np.ndarray | None = None,
    p_v_f64: np.ndarray | None = None,
    in_e_true: np.ndarray | None = None,
    in_v_true: np.ndarray | None = None,
    tok_pub: np.ndarray | None = None,
    ron_pts_bank: np.ndarray | None = None,
    ron_pts_true: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    seed: int = 20261227,
    slot_replace_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Report #6.1 (#7) §4 exact matched-bank calibration decomposition (`B` vs `B^+`).

    Separates total deployment calibration error into:
      `total_err = E[f_hat(B) - f(X*)]`
                 `= protocol_err + calib_err`
      where `protocol_err = E[f_hat(B) - f_hat(B^+)]` is the finite-`N` SNIS protocol effect
      (`-Cov_B(Z_B*, f_hat(B))`) and `calib_err = E[f_hat(B^+) - f(X*)]` is the conditional
      posterior calibration error that vanishes identically under the exact posterior.

    Constructs `B^+` by inserting `X*` into a slot `j*` chosen via exact Neal responsibility
    `[k0, k1 * 1_E(X*) / p_E, k2 * 1_V(X*) / p_V]` for `defensive_mis` (using each root's
    realized `k_eff` from `branch_id_u8`, retaining dead-end slots under the sampling law), or
    uniformly from `0..N-1` for i.i.d. proposals.
    """
    pb = np.asarray(phys_bank_u32, dtype=np.uint32)
    if pb.ndim != 4 or pb.shape[2:] != (3, 4):
        raise ValueError(f"phys_bank_u32 must have shape (G, N, 3, 4), got {pb.shape}")
    g_tot, n_bank = int(pb.shape[0]), int(pb.shape[1])
    pt = np.asarray(phys_true_u32, dtype=np.uint32)
    pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
    if pt.ndim != 3 or pt.shape != (g_tot, 3, 4):
        raise ValueError(f"phys_true_u32 must have shape ({g_tot}, 3, 4), got {pt.shape}")
    sb = np.asarray(scores_bank, dtype=np.float64)
    st = np.asarray(score_true, dtype=np.float64).reshape(-1)
    wv = np.asarray(world_valid, dtype=np.uint8)
    if sb.shape != (g_tot, n_bank) or wv.shape != (g_tot, n_bank):
        raise ValueError(
            f"scores_bank {sb.shape} and world_valid {wv.shape} must have shape {(g_tot, n_bank)}"
        )
    if st.shape != (g_tot,):
        raise ValueError(f"score_true shape {st.shape} != ({g_tot},)")
    db = np.asarray(desc_bk, dtype=np.int32)
    if db.ndim != 3 or int(db.shape[0]) != g_tot:
        raise ValueError(f"desc_bk must be 3D with leading dim {g_tot}, got {db.shape}")
    if len(cand_slots) != g_tot:
        raise ValueError(f"cand_slots length {len(cand_slots)} != {g_tot}")

    vt_in = (
        np.ones((g_tot,), dtype=bool)
        if valid_true is None
        else (np.asarray(valid_true).reshape(-1) > 0)
    )
    if vt_in.shape != (g_tot,):
        raise ValueError(f"valid_true shape {vt_in.shape} != ({g_tot},)")

    cids_all = (
        np.arange(g_tot, dtype=np.int64)
        if cluster_ids is None
        else np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
    )
    if cids_all.shape != (g_tot,):
        raise ValueError(f"cluster_ids shape {cids_all.shape} != ({g_tot},)")

    is_mis = branch_id_u8 is not None
    bid_all: np.ndarray | None = None
    pe_all: np.ndarray | None = None
    pv_all: np.ndarray | None = None
    ine_all: np.ndarray | None = None
    inv_all: np.ndarray | None = None
    if is_mis:
        bid_all = np.asarray(branch_id_u8, dtype=np.uint8)
        if bid_all.shape != (g_tot, n_bank):
            raise ValueError(f"branch_id_u8 shape {bid_all.shape} != {(g_tot, n_bank)}")
        if p_e_f64 is None or p_v_f64 is None or in_e_true is None or in_v_true is None:
            raise ValueError(
                "defensive_mis matched-bank decomposition requires p_e_f64, p_v_f64, "
                "in_e_true, and in_v_true when branch_id_u8 is provided"
            )
        pe_all = np.asarray(p_e_f64, dtype=np.float64).reshape(-1)
        pv_all = np.asarray(p_v_f64, dtype=np.float64).reshape(-1)
        ine_all = np.asarray(in_e_true).reshape(-1) > 0
        inv_all = np.asarray(in_v_true).reshape(-1) > 0
        if (
            pe_all.shape != (g_tot,)
            or pv_all.shape != (g_tot,)
            or ine_all.shape != (g_tot,)
            or inv_all.shape != (g_tot,)
        ):
            raise ValueError("p_e_f64, p_v_f64, in_e_true, in_v_true must have shape (G,)")

    if (ron_pts_bank is None) != (ron_pts_true is None):
        raise ValueError("ron_pts_bank and ron_pts_true must either both be provided or both None")
    rpts_b_all: np.ndarray | None = None
    rpts_t_all: np.ndarray | None = None
    if ron_pts_bank is not None and ron_pts_true is not None:
        rpts_b_all = np.asarray(ron_pts_bank, dtype=np.float64)
        rpts_t_all = np.asarray(ron_pts_true, dtype=np.float64)
        if rpts_b_all.shape != (g_tot, n_bank, 34) or rpts_t_all.shape != (g_tot, 34):
            raise ValueError(
                f"Expected ron_pts_bank ({g_tot}, {n_bank}, 34) and ron_pts_true ({g_tot}, 34), "
                f"got {rpts_b_all.shape} and {rpts_t_all.shape}"
            )

    slot_ov_all: np.ndarray | None = None
    if slot_replace_idx is not None:
        slot_ov_all = np.asarray(slot_replace_idx, dtype=np.int64).reshape(-1)
        if slot_ov_all.shape != (g_tot,):
            raise ValueError(f"slot_replace_idx shape {slot_ov_all.shape} != ({g_tot},)")
        if g_tot > 0 and (
            int(np.min(slot_ov_all)) < 0 or int(np.max(slot_ov_all)) >= max(n_bank, 1)
        ):
            raise ValueError(f"slot_replace_idx entries must lie in [0, {n_bank - 1}]")

    vt_ok = vt_in & np.isfinite(st)
    vb_all = (wv > 0) & np.isfinite(sb)
    has_bank = np.any(vb_all, axis=1) if n_bank > 0 else np.zeros((g_tot,), dtype=bool)
    keep = vt_ok & has_bank
    keep_idx = np.flatnonzero(keep)
    g_k = int(keep_idx.size)
    n_drop_true = int(np.sum(~vt_ok))
    n_drop_empty = int(np.sum(vt_ok & (~has_bank)))
    mode_s = "defensive_mis" if is_mis else "iid"

    if g_k == 0 or n_bank == 0:
        return {
            "mode": mode_s,
            "k_bank": n_bank,
            "seed": int(seed),
            "n_roots_total": g_tot,
            "n_roots_valid": 0,
            "n_roots_dropped_invalid_true": n_drop_true,
            "n_roots_dropped_empty_bank": n_drop_empty,
            "n_pairs": 0,
            "n_roots_with_shortlist": 0,
            "n_clusters": 0,
            "z_b_diagnostics": {},
            "slot_replacement": {},
            "moments": {},
            "conditional_ratios": {},
        }

    pb_k = pb[keep_idx]
    pt_k = pt[keep_idx]
    sb_k = sb[keep_idx]
    st_k = st[keep_idx]
    vb_k = vb_all[keep_idx]
    db_k = db[keep_idx]
    cids_k = cids_all[keep_idx]
    cands_k = [cand_slots[int(i)] for i in keep_idx.tolist()]
    tok_k = None if tok_pub is None else np.asarray(tok_pub)[keep_idx]
    rpts_b_k = None if rpts_b_all is None else rpts_b_all[keep_idx]
    rpts_t_k = None if rpts_t_all is None else rpts_t_all[keep_idx]

    # Select replacement slot j* per kept root (exact Neal branch responsibility or i.i.d.).
    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
    j_star = np.zeros((g_k,), dtype=np.int64)
    branch_counts_sel = [0, 0, 0]
    resp_sum = np.zeros((3,), dtype=np.float64)
    if slot_ov_all is not None:
        j_star = slot_ov_all[keep_idx].copy()
        if is_mis:
            assert bid_all is not None
            bid_k = bid_all[keep_idx]
            for i in range(g_k):
                b_sel = int(bid_k[i, int(j_star[i])])
                if 0 <= b_sel < 3:
                    branch_counts_sel[b_sel] += 1
    elif is_mis:
        assert (
            bid_all is not None
            and pe_all is not None
            and pv_all is not None
            and ine_all is not None
            and inv_all is not None
        )
        bid_k = bid_all[keep_idx]
        pe_k, pv_k = pe_all[keep_idx], pv_all[keep_idx]
        ine_k, inv_k = ine_all[keep_idx], inv_all[keep_idx]
        for i in range(g_k):
            b_row = bid_k[i]
            slots_by_b = (
                np.flatnonzero(b_row == 0),
                np.flatnonzero(b_row == 1),
                np.flatnonzero(b_row == 2),
            )
            k0 = int(slots_by_b[0].size)
            k1 = int(slots_by_b[1].size)
            k2 = int(slots_by_b[2].size)
            r0 = float(k0)
            r1 = (
                (float(k1) / float(pe_k[i]))
                if (bool(ine_k[i]) and k1 > 0 and float(pe_k[i]) > 0.0 and math.isfinite(pe_k[i]))
                else 0.0
            )
            r2 = (
                (float(k2) / float(pv_k[i]))
                if (bool(inv_k[i]) and k2 > 0 and float(pv_k[i]) > 0.0 and math.isfinite(pv_k[i]))
                else 0.0
            )
            r_tot = r0 + r1 + r2
            if r_tot > 0.0 and math.isfinite(r_tot):
                probs = np.array([r0 / r_tot, r1 / r_tot, r2 / r_tot], dtype=np.float64)
                resp_sum += probs
                u_b = float(rng.random())
                if u_b < probs[0] and k0 > 0:
                    b_sel = 0
                elif u_b < probs[0] + probs[1] and k1 > 0:
                    b_sel = 1
                elif k2 > 0:
                    b_sel = 2
                elif k1 > 0:
                    b_sel = 1
                else:
                    b_sel = 0
                b_slots = slots_by_b[b_sel]
                j_star[i] = int(b_slots[int(rng.integers(0, int(b_slots.size)))])
                branch_counts_sel[b_sel] += 1
            else:
                j_star[i] = int(rng.integers(0, n_bank))
    else:
        j_star = rng.integers(0, n_bank, size=g_k, dtype=np.int64)

    rows_k = np.arange(g_k, dtype=np.int64)
    n_replaced_invalid = int(np.sum(~vb_k[rows_k, j_star]))

    # Recompute normalized self-normalized weights on B and truth-inserted B^+ with zero cancellation.
    w_b = _softmax_valid_weights_np(sb_k, vb_k)
    sb_plus = sb_k.copy()
    vb_plus = vb_k.copy()
    sb_plus[rows_k, j_star] = st_k
    vb_plus[rows_k, j_star] = True
    w_b_plus = _softmax_valid_weights_np(sb_plus, vb_plus)

    # Empirical unnormalized-weight proxy Z_B_rel = Z_B / mean(Z_B) (overflow-safe global shift).
    mx_b = np.max(np.where(vb_k, sb_k, -np.inf), axis=1)
    ex_b = np.where(
        vb_k, np.exp(np.maximum(np.where(vb_k, sb_k - mx_b[:, None], -700.0), -700.0)), 0.0
    )
    log_z_b = mx_b + np.log(np.maximum(np.sum(ex_b, axis=1), 1.0e-300)) - math.log(float(n_bank))
    log_z_ref = float(np.max(log_z_b))
    z_shifted = np.exp(np.maximum(log_z_b - log_z_ref, -700.0))
    z_rel_root = z_shifted / max(float(np.mean(z_shifted)), 1.0e-300)
    z_rel_ess_frac = 1.0 / max(float(np.mean(z_rel_root * z_rel_root)), 1.0e-30)
    ess_b = 1.0 / np.maximum(np.sum(w_b * w_b, axis=1), 1.0e-30)
    ess_bp = 1.0 / np.maximum(np.sum(w_b_plus * w_b_plus, axis=1), 1.0e-30)

    def _summarize_moment(
        unit: str,
        obs_g: np.ndarray,
        f_bank: np.ndarray,
        f_true: np.ndarray,
    ) -> dict[str, Any]:
        n_obs = int(obs_g.size)
        if n_obs == 0:
            return {
                "unit": unit,
                "n_obs": 0,
                "n_clusters": 0,
                "mean_B": 0.0,
                "mean_B_plus": 0.0,
                "mean_true": 0.0,
                "total_err": 0.0,
                "total_se": 0.0,
                "total_z": 0.0,
                "protocol_err": 0.0,
                "protocol_se": 0.0,
                "protocol_z": 0.0,
                "calib_err": 0.0,
                "calib_se": 0.0,
                "calib_z": 0.0,
                "conservation_err": 0.0,
                "neg_cov_z_f": 0.0,
            }
        obs_rows = np.arange(n_obs, dtype=np.int64)
        fb = np.asarray(f_bank, dtype=np.float64)
        ft = np.asarray(f_true, dtype=np.float64).reshape(n_obs)
        fp = fb.copy()
        fp[obs_rows, j_star[obs_g]] = ft
        fh_b = np.sum(w_b[obs_g] * fb, axis=1)
        fh_bp = np.sum(w_b_plus[obs_g] * fp, axis=1)
        c_obs = cids_k[obs_g]

        mean_b = float(np.mean(fh_b))
        mean_bp = float(np.mean(fh_bp))
        mean_t = float(np.mean(ft))
        tot_err, tot_se, n_cl = _clustered_mean_se_np(fh_b - ft, c_obs)
        pro_err, pro_se, _ = _clustered_mean_se_np(fh_b - fh_bp, c_obs)
        cal_err, cal_se, _ = _clustered_mean_se_np(fh_bp - ft, c_obs)

        z_obs = z_shifted[obs_g]
        z_obs_rel = z_obs / max(float(np.mean(z_obs)), 1.0e-300)
        neg_cov_z_f = float(-np.mean((z_obs_rel - 1.0) * (fh_b - mean_b)))
        return {
            "unit": unit,
            "n_obs": n_obs,
            "n_clusters": n_cl,
            "mean_B": mean_b,
            "mean_B_plus": mean_bp,
            "mean_true": mean_t,
            "total_err": tot_err,
            "total_se": tot_se,
            "total_z": (tot_err / tot_se) if tot_se > 1.0e-15 else 0.0,
            "protocol_err": pro_err,
            "protocol_se": pro_se,
            "protocol_z": (pro_err / pro_se) if pro_se > 1.0e-15 else 0.0,
            "calib_err": cal_err,
            "calib_se": cal_se,
            "calib_z": (cal_err / cal_se) if cal_se > 1.0e-15 else 0.0,
            "conservation_err": abs(tot_err - (pro_err + cal_err)),
            "neg_cov_z_f": neg_cov_z_f,
        }

    # Decode physics masks once for all kept roots.
    _, lr_b, ten_b, _ = decode_world_physics_masks(pb_k)
    _, lr_t, ten_t, _ = decode_world_physics_masks(pt_k)
    dora_b = (pb_k[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
    dora_t = (pt_k[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
    lr_hv_b = np.where(dora_b >= np.uint32(3), lr_b, np.uint64(0))
    lr_hv_t = np.where(dora_t >= np.uint32(3), lr_t, np.uint64(0))
    any_lr_b = lr_b[..., 0] | lr_b[..., 1] | lr_b[..., 2]
    any_lr_t = lr_t[..., 0] | lr_t[..., 1] | lr_t[..., 2]
    any_hv_b = lr_hv_b[..., 0] | lr_hv_b[..., 1] | lr_hv_b[..., 2]
    any_hv_t = lr_hv_t[..., 0] | lr_hv_t[..., 1] | lr_hv_t[..., 2]

    pairs: list[tuple[int, int]] = []
    root_sl_masks = np.zeros((g_k,), dtype=np.uint64)
    for i, slots in enumerate(cands_k):
        for sl in np.asarray(slots, dtype=np.int32).tolist():
            face = int(db_k[i, sl, rt.DESC_COL_PRIMARY_FACE])
            if int(db_k[i, sl, rt.DESC_COL_KIND]) in _DISC_KINDS and 0 <= face < 34:
                pairs.append((i, face))
                root_sl_masks[i] |= np.uint64(1) << np.uint64(face)

    n_pairs = len(pairs)
    g_p = np.asarray([p[0] for p in pairs], dtype=np.int64)
    f_p = np.asarray([p[1] for p in pairs], dtype=np.int64)
    bits_p = np.uint64(1) << f_p.astype(np.uint64)

    moments: dict[str, dict[str, Any]] = {}
    if n_pairs > 0:
        lr_pair_b = ((any_lr_b[g_p] & bits_p[:, None]) != 0).astype(np.float64)
        lr_pair_t = ((any_lr_t[g_p] & bits_p) != 0).astype(np.float64)
        hv_pair_b = ((any_hv_b[g_p] & bits_p[:, None]) != 0).astype(np.float64)
        hv_pair_t = ((any_hv_t[g_p] & bits_p) != 0).astype(np.float64)
        if rpts_b_k is not None and rpts_t_k is not None:
            pts_pair_b = rpts_b_k[g_p, :, f_p]
            pts_pair_t = rpts_t_k[g_p, f_p]
        else:
            opp_dlr, honba = _extract_dealer_and_honba_from_tok(tok_k, g_k)
            pts_pair_b = _extract_hero_ron_pts_per_pair_np(pb_k, g_p, f_p, opp_dlr, honba)
            pts_pair_t = _extract_hero_ron_pts_per_pair_np(pt_k, g_p, f_p, opp_dlr, honba)
    else:
        lr_pair_b = np.zeros((0, n_bank), dtype=np.float64)
        lr_pair_t = np.zeros((0,), dtype=np.float64)
        hv_pair_b = np.zeros((0, n_bank), dtype=np.float64)
        hv_pair_t = np.zeros((0,), dtype=np.float64)
        pts_pair_b = np.zeros((0, n_bank), dtype=np.float64)
        pts_pair_t = np.zeros((0,), dtype=np.float64)

    moments["legal_ron"] = _summarize_moment("shortlist_discard_pair", g_p, lr_pair_b, lr_pair_t)
    moments["high_value_ron"] = _summarize_moment(
        "shortlist_discard_pair", g_p, hv_pair_b, hv_pair_t
    )
    moments["ron_pts"] = _summarize_moment("shortlist_discard_pair", g_p, pts_pair_b, pts_pair_t)

    sl_roots = np.flatnonzero(root_sl_masks != 0).astype(np.int64)
    if sl_roots.size > 0:
        any_sl_b = ((any_lr_b[sl_roots] & root_sl_masks[sl_roots, None]) != 0).astype(np.float64)
        any_sl_t = ((any_lr_t[sl_roots] & root_sl_masks[sl_roots]) != 0).astype(np.float64)
    else:
        any_sl_b = np.zeros((0, n_bank), dtype=np.float64)
        any_sl_t = np.zeros((0,), dtype=np.float64)
    moments["any_opp_ron"] = _summarize_moment("root_with_shortlist", sl_roots, any_sl_b, any_sl_t)

    # Opponent structural tenpai per opponent seat (G_k * 3 observations, clustered by root/quad).
    ten_g = np.repeat(rows_k, 3)
    ten_bank_obs = np.swapaxes(ten_b, 1, 2).reshape(g_k * 3, n_bank).astype(np.float64)
    ten_true_obs = ten_t.reshape(g_k * 3).astype(np.float64)
    moments["opp_tenpai"] = _summarize_moment("opponent_seat", ten_g, ten_bank_obs, ten_true_obs)

    def _cond_ratio_block(num_key: str, den_key: str) -> dict[str, Any]:
        nm, dn = moments[num_key], moments[den_key]
        nb, nbp, nt = nm["mean_B"], nm["mean_B_plus"], nm["mean_true"]
        db_m, dbp_m, dt_m = dn["mean_B"], dn["mean_B_plus"], dn["mean_true"]
        rb_v = (nb / db_m) if db_m > 1.0e-15 else 0.0
        rbp_v = (nbp / dbp_m) if dbp_m > 1.0e-15 else 0.0
        rt_v = (nt / dt_m) if dt_m > 1.0e-15 else 0.0
        tot_r = rb_v - rt_v
        pro_r = rb_v - rbp_v
        cal_r = rbp_v - rt_v
        return {
            "numerator": num_key,
            "denominator": den_key,
            "num_mean_B": nb,
            "num_mean_B_plus": nbp,
            "num_mean_true": nt,
            "den_mean_B": db_m,
            "den_mean_B_plus": dbp_m,
            "den_mean_true": dt_m,
            "ratio_B": rb_v,
            "ratio_B_plus": rbp_v,
            "ratio_true": rt_v,
            "total_err": tot_r,
            "protocol_err": pro_r,
            "calib_err": cal_r,
            "conservation_err": abs(tot_r - (pro_r + cal_r)),
        }

    cond_ratios = {
        "high_value_share_given_ron": _cond_ratio_block("high_value_ron", "legal_ron"),
        "cond_sev_pts_given_ron": _cond_ratio_block("ron_pts", "legal_ron"),
    }
    slot_info: dict[str, Any] = {"n_replaced_invalid_slots": n_replaced_invalid}
    if is_mis:
        slot_info["branch_counts"] = branch_counts_sel
        slot_info["branch_fracs"] = [float(c) / float(g_k) for c in branch_counts_sel]
        slot_info["mean_resp"] = [float(x) / float(g_k) for x in resp_sum.tolist()]

    return {
        "mode": mode_s,
        "k_bank": n_bank,
        "seed": int(seed),
        "n_roots_total": g_tot,
        "n_roots_valid": g_k,
        "n_roots_dropped_invalid_true": n_drop_true,
        "n_roots_dropped_empty_bank": n_drop_empty,
        "n_pairs": n_pairs,
        "n_roots_with_shortlist": int(sl_roots.size),
        "n_clusters": int(np.unique(cids_k).size),
        "z_b_diagnostics": {
            "log_z_b_std": float(np.std(log_z_b)),
            "z_b_rel_ess_frac": float(z_rel_ess_frac),
            "mean_bank_ess": float(np.mean(ess_b)),
            "mean_bank_plus_ess": float(np.mean(ess_bp)),
        },
        "slot_replacement": slot_info,
        "moments": moments,
        "conditional_ratios": cond_ratios,
    }


def soft_entropy_balance_weights_np(
    phi: np.ndarray,
    mu_target: np.ndarray,
    w0: np.ndarray | None = None,
    lam: np.ndarray | float = 10.0,
    *,
    ess_floor: float = 0.25,
    max_iter: int = 25,
    tol: float = 1.0e-9,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strongly convex Newton dual solver for Soft Entropy Balancing with 10-step ESS bisection."""
    ph, mu = np.asarray(phi, np.float64), np.asarray(mu_target, np.float64).reshape(-1)
    if ph.ndim != 2 or ph.shape[1] != mu.shape[0]:
        raise ValueError(f"Shape mismatch: phi={ph.shape}, mu_target={mu.shape}")
    k_sz, d_sz = int(ph.shape[0]), int(ph.shape[1])
    wb = np.ones(k_sz, np.float64) if w0 is None else np.asarray(w0, np.float64)
    vi = np.flatnonzero((wb > 0.0) & np.isfinite(wb) & np.all(np.isfinite(ph), axis=1))
    n_v = int(vi.size)
    lam_v = np.broadcast_to(np.asarray(lam, np.float64), (d_sz,)).copy()
    act_j = np.flatnonzero((lam_v > 0.0) & np.isfinite(lam_v) & np.isfinite(mu))
    w_out, nu_full = np.zeros(k_sz, np.float64), np.zeros(d_sz, np.float64)
    ik = ("nu_star", "grad_norm", "ess", "ess_ratio", "t_eff", "iters")
    if n_v == 0:
        return w_out, dict(zip(ik, (nu_full, 0.0, 0.0, 0.0, 0.0, 0)))
    w0_v = wb[vi] / float(np.sum(wb[vi]))
    ess0 = 1.0 / max(float(np.sum(w0_v * w0_v)), 1.0e-30)
    if n_v == 1 or act_j.size == 0:
        w_out[vi] = w0_v
        return w_out, dict(zip(ik, (nu_full, 0.0, ess0, ess0 / n_v, 1.0, 0)))

    ph_a, mu_a, inv_lam = ph[vi][:, act_j], mu[act_j], 1.0 / lam_v[act_j]
    log_w0, nu = np.log(w0_v), np.zeros(act_j.size, np.float64)

    def _dual(nv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        z = log_w0 + ph_a @ nv
        mx = float(np.max(z))
        ex = np.exp(np.maximum(z - mx, -700.0))
        s = float(np.sum(ex))
        w = ex / s
        mp = w @ ph_a
        diff = ph_a - mp[None, :]
        gv = (mx + math.log(s)) - float(np.dot(nv, mu_a)) + 0.5 * float(np.sum(nv * nv * inv_lam))
        return gv, (mp - mu_a) + nv * inv_lam, (diff.T * w) @ diff + np.diag(inv_lam), w

    gv, grad, hess, w_star = _dual(nu)
    iters = 0
    for it in range(1, max(int(max_iter), 1) + 1):
        if float(np.linalg.norm(grad)) <= float(tol):
            break
        iters, step = it, np.linalg.solve(hess, grad)
        slope, lr = float(np.dot(grad, step)), 1.0
        for _ in range(24):
            cand = nu - lr * step
            cg, cgrad, chess, cw = _dual(cand)
            if math.isfinite(cg) and cg <= gv - 1.0e-4 * lr * max(slope, 0.0):
                nu, gv, grad, hess, w_star = cand, cg, cgrad, chess, cw
                break
            lr *= 0.5

    target_ess = max(0.0, min(1.0, float(ess_floor))) * float(n_v)
    w_fin, ess_fin, t_eff = w_star, 1.0 / max(float(np.sum(w_star * w_star)), 1.0e-30), 1.0
    if target_ess > 0.0 and ess_fin < target_ess:
        ok0 = ess0 >= target_ess
        base_lz, step_lz = (log_w0, ph_a @ nu) if ok0 else (np.zeros(n_v), log_w0)
        lo, hi = 0.0, 1.0
        w_fin, ess_fin = (w0_v, ess0) if ok0 else (np.full(n_v, 1.0 / n_v), float(n_v))
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            lz = base_lz + mid * step_lz
            ex = np.exp(np.maximum(lz - float(np.max(lz)), -700.0))
            wm = ex / float(np.sum(ex))
            em = 1.0 / max(float(np.sum(wm * wm)), 1.0e-30)
            if em >= target_ess:
                lo, w_fin, ess_fin = mid, wm, em
            else:
                hi = mid
        t_eff = lo if ok0 else 0.0
    nu_full[act_j], w_out[vi] = nu, w_fin
    gn = float(np.linalg.norm(grad))
    return w_out, dict(zip(ik, (nu_full, gn, float(ess_fin), float(ess_fin) / n_v, t_eff, iters)))


def _apply_seb_shortlist_weights(
    phys_prop: np.ndarray,
    weights: np.ndarray,
    b2_d: np.ndarray | None,
    desc_h: np.ndarray,
    h_cands: Sequence[np.ndarray],
    seb_lam: float,
    seb_ef: float,
) -> np.ndarray:
    if seb_lam <= 0.0 or b2_d is None or not h_cands:
        return weights
    _, lr_p, _, _ = decode_world_physics_masks(phys_prop)
    lr_any = lr_p[:, :, 0] | lr_p[:, :, 1] | lr_p[:, :, 2]
    b2 = np.clip(np.asarray(b2_d, np.float64), 0.0, 1.0)
    b2_any = (1.0 - np.prod(1.0 - b2, axis=1)) if b2.ndim == 3 else b2
    db, out = np.asarray(desc_h, np.int32), weights.copy()
    for g, slots in enumerate(h_cands):
        f_col, k_col = db[g, slots, rt.DESC_COL_PRIMARY_FACE], db[g, slots, rt.DESC_COL_KIND]
        faces = sorted(
            {int(f) for f, k in zip(f_col, k_col) if int(k) in _DISC_KINDS and 0 <= int(f) < 34}
        )
        if faces:
            bits = np.uint64(1) << np.asarray(faces, np.uint64)
            phi_g = ((lr_any[g, :, None] & bits[None, :]) != 0).astype(np.float64)
            out[g], _ = soft_entropy_balance_weights_np(
                phi_g, b2_any[g, faces], out[g], lam=seb_lam, ess_floor=seb_ef
            )
    return out


def _load_config_override(raw: str) -> dict[str, Any]:
    s = str(raw or "").strip()
    if not s:
        return {}
    p = Path(s)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(s)
    if not isinstance(data, dict):
        raise TypeError(f"Config override must decode to a JSON object, got {type(data).__name__}")
    return data


def _tpu_ext() -> Any:
    _ensure_tpu_vmem_96mib()
    rt.ensure_tpu_import_path()
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    return mext


def _load_bank(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def _pad_chunk(arr: np.ndarray, off: int, end: int, b_sz: int, fill: int = 0) -> np.ndarray:
    if end - off == b_sz:
        return np.ascontiguousarray(arr[off:end])
    buf = np.full((b_sz, *arr.shape[1:]), fill, dtype=arr.dtype)
    buf[: end - off] = arr[off:end]
    return buf


def _make_engine(
    cfg: sv8.V8SearchConfig, mext: Any, sp: Any, mod: Any, u4: np.ndarray, b2_bias: float = 0.0
) -> sv8.V8SearchEngine:
    jits = tuple(mod.jits_by_cfg[pc] for pc in mod.portfolio_cfgs)
    return sv8.V8SearchEngine(
        cfg,
        mext,
        None,
        sp,
        rt.make_root_actor_wrapper(mod),
        mod.portfolio_infs,
        jits,
        mod.pub_splits,
        mod.rollout_buckets,
        mod.wave_cap,
        u4,
        mod.sharding,
        b2_bias,
        mod.infonce_jit,
        mod.infonce_params,
        mod.infonce_use_physics,
        mod.is_cpu,
        hero_buckets=_HERO_BUCKETS,
        telemetry=sv8.V8SearchTelemetry(),
        sb_actor_fn=rt.make_sb_actor_wrapper(mod),
        infonce_meta=getattr(mod, "infonce_meta", None),
    )


def _run_root_actor_batched(
    mod: Any,
    bank: Mapping[str, np.ndarray],
    idx: np.ndarray | None,
    want_encoded: bool,
    *,
    want_b2_danger: bool = False,
) -> dict[str, np.ndarray]:
    """Static-bucketed root Actor forward pass (including calibrated `b2_danger_probs`)."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    b2_is_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    b2_danger_bias = rt.resolve_b2_danger_logit_bias(
        hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta
    )
    has_bh = any(k.startswith("belief.") for k in mod.hero_fwd_p)

    @jax.jit
    def _jit_fn(
        hp: Any,
        tok: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        te: jax.Array | None = None,
        cf: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        tok_bf16 = lax.bitcast_convert_type(tok, jnp.bfloat16)
        te_bf = None if te is None else lax.bitcast_convert_type(te, jnp.bfloat16)
        cf_bf = None if cf is None else lax.bitcast_convert_type(cf, jnp.bfloat16)
        out = forward_model(
            hp,
            mod.hero_cfg,
            tok_bf16,
            tokens_ext_bf16=te_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=not has_bh,
            kernel_ops=mod.hero_ops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if out.b1_logits is not None:
            res["b1_probs"] = rt.b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf16)
        if out.b2_wait_logits is not None:
            res["b2_wait_probs"] = rt.decode_b2_wait_probs_jax(out.b2_wait_logits, is_nwm=b2_is_nwm)
        if want_b2_danger and out.b2_danger_logits is not None:
            b2_d_lg = out.b2_danger_logits.astype(jnp.float32) + jnp.float32(b2_danger_bias)
            res["b2_danger_probs"] = jax.nn.sigmoid(b2_d_lg)
        if want_encoded:
            res["encoded"] = rt.unpack_encoded_b39(out.encoded, int(tok.shape[0]))
        return res

    need_ext = bool(getattr(mod.hero_cfg, "has_tok_ext", False))
    need_cf = bool(getattr(mod.hero_cfg, "has_cand_feat", False))
    if need_ext and ("tok_ext" not in bank):
        raise ValueError(
            f"Hero model (wire_version={getattr(mod.hero_cfg, 'wire_version', '?')}) "
            "requires 'tok_ext', which is missing from the root bank."
        )
    if need_cf and ("cand_feat" not in bank):
        raise ValueError(
            f"Hero model (wire_version={getattr(mod.hero_cfg, 'wire_version', '?')}) "
            "requires 'cand_feat', which is missing from the root bank."
        )
    s = slice(None) if idx is None else idx
    tok, ev, el = bank["tok_pub"][s], bank["events_u32"][s], bank["event_lens"][s]
    db, lc = bank["desc_bk"][s], bank["legal_counts"][s]
    t_ext = bank["tok_ext"][s] if (need_ext and "tok_ext" in bank) else None
    c_feat = bank["cand_feat"][s] if (need_cf and "cand_feat" in bank) else None
    n_tot, max_b = int(tok.shape[0]), _HERO_BUCKETS[-1]
    parts: dict[str, list[np.ndarray]] = {}
    for off in range(0, n_tot, max_b):
        end = min(n_tot, off + max_b)
        m_n, b_sz = end - off, rt.pick_bucket(end - off, _HERO_BUCKETS)
        lc_p = np.maximum(_pad_chunk(lc, off, end, b_sz, 1), np.int32(1))
        raw: tuple[np.ndarray, ...] = (
            _pad_chunk(tok, off, end, b_sz),
            _pad_chunk(ev, off, end, b_sz),
            _pad_chunk(el, off, end, b_sz),
            _pad_chunk(db, off, end, b_sz, -1),
            lc_p,
        )
        if t_ext is not None and c_feat is not None:
            raw = (*raw, _pad_chunk(t_ext, off, end, b_sz), _pad_chunk(c_feat, off, end, b_sz))
        elif t_ext is not None:
            raw = (*raw, _pad_chunk(t_ext, off, end, b_sz))
        if c_feat is not None and t_ext is None:
            dev_base = jax.device_put(raw, mod.sharding)
            dev_cf = jax.device_put(_pad_chunk(c_feat, off, end, b_sz), mod.sharding)
            fwd = _jit_fn(mod.hero_fwd_p, *dev_base, None, dev_cf)
        else:
            fwd = _jit_fn(mod.hero_fwd_p, *jax.device_put(raw, mod.sharding))
        host = fwd if mod.sharding is None else jax.device_get(fwd)
        for k, v in host.items():
            dt = None if k == "encoded" else np.float32
            parts.setdefault(k, []).append(np.asarray(v, dtype=dt)[:m_n])
    return {k: np.concatenate(vs, axis=0) for k, vs in parts.items()}


def _validate_bank_wire_compat(bank: Mapping[str, Any], mod: Any, *, label: str = "hero") -> None:
    """Fail fast when a cached root bank's wire format is incompatible with `mod.hero_cfg`."""
    hero_cfg = getattr(mod, "hero_cfg", None)
    if hero_cfg is None:
        return
    need_ext = bool(getattr(hero_cfg, "has_tok_ext", False))
    need_cf = bool(getattr(hero_cfg, "has_cand_feat", False))
    hero_wv = int(getattr(hero_cfg, "wire_version", 6))
    exp_ev = int(getattr(hero_cfg, "default_max_events", 96 if hero_wv == 7 else 72))

    meta: dict[str, Any] = {}
    if "meta_json" in bank:
        raw_meta = bank["meta_json"]
        try:
            parsed = json.loads(str(raw_meta.item() if hasattr(raw_meta, "item") else raw_meta))
            if isinstance(parsed, dict):
                meta = parsed
        except (ValueError, TypeError):
            meta = {}
    bank_wv_raw = meta.get("wire_version")
    if bank_wv_raw is not None:
        bank_wv = int(bank_wv_raw)
        if need_ext and bank_wv != hero_wv:
            raise ValueError(
                f"Bank meta wire_version={bank_wv} is incompatible with {label} "
                f"wire_version={hero_wv} (re-collect bank with --wire-version {hero_wv})."
            )
    if need_ext and ("tok_ext" not in bank):
        raise ValueError(f"Bank is missing 'tok_ext' required by {label} wire_version={hero_wv}.")
    if need_cf and ("cand_feat" not in bank):
        raise ValueError(f"Bank is missing 'cand_feat' required by {label} wire_version={hero_wv}.")
    if "events_u32" in bank:
        ev_arr = bank["events_u32"]
        if getattr(ev_arr, "ndim", 0) == 2:
            ev_w = int(ev_arr.shape[1])
            if (need_ext and ev_w != exp_ev) or (ev_w < exp_ev):
                raise ValueError(
                    f"Bank events_u32 width ({ev_w}) is incompatible with {label} "
                    f"default_max_events ({exp_ev}) for wire_version={hero_wv}."
                )


def _load_models_and_pool(
    mext: Any,
    ckpt: str,
    pf: tuple[str, ...],
    wv: int,
    k_w: int,
    m_s: int,
    ob: bool,
    ic: str,
    tables_dir: str,
    num_threads: int,
    batch_size: int = 256,
    num_slots: int = 1,
) -> tuple[Any, Any]:
    mod = rt.load_tpu_search_models(
        mext=mext,
        cand_ckpt=ckpt,
        portfolio_paths=pf,
        wire_v=wv,
        k_worlds=k_w,
        shortlist_m=m_s,
        oracle_belief=ob,
        infonce_ckpt=ic,
    )
    bs = max(batch_size, mod.wave_cap) if num_slots > 1 else batch_size
    sp = rt.create_belief_search_pool(
        mext,
        tables_dir,
        batch_size=bs,
        num_threads=num_threads,
        wire_version=wv,
        num_slots=num_slots,
    )
    return mod, sp


def run_collect(args: argparse.Namespace) -> dict[str, Any]:
    """Collect a stratified held-out offline root bank via `ExtEvalPool` + greedy Actor."""
    seed, mext = validate_blind_fork_seed(args.seed), _tpu_ext()
    import jax
    from hydra3_tpu.ext.eval_ext_tpu import create_ext_eval_pool, evaluate_ext_tpu

    wv = int(args.wire_version)
    opp_t = "v71" if str(args.opp_type).lower() == "hydra711" else str(args.opp_type).lower()
    models, sp = _load_models_and_pool(
        mext,
        args.cand_ckpt,
        (args.cand_ckpt,),
        wv,
        16,
        4,
        True,
        "",
        args.tables_dir,
        int(args.num_threads),
    )
    opp_v72 = rt.load_ckpt_cfg(args.opp_ckpt, None) if opp_t == "v72" else None
    dummy_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        args.opp_ckpt,
        args.tables_dir,
        opp_type="hydra711" if opp_t == "v71" else opp_t,
        wire_version=wv,
        games=int(args.games),
        cohort_batch=int(args.cohort_batch),
        seed=seed,
        num_threads=int(args.num_threads),
    )
    ext_cfg = rt.build_ext_eval_config(dummy_cfg, models.hero_cfg.preset, opp_v72, models.is_cpu)
    eval_pool, root_fn = (
        create_ext_eval_pool(ext_cfg, is_cpu=models.is_cpu),
        rt.make_root_actor_wrapper(models),
    )

    n_roots_req = max(0, int(args.num_roots))
    n_in = max(0, min(n_roots_req, round(n_roots_req * float(args.inside_frac))))
    n_out = n_roots_req - n_in
    n_ot = round(0.75 * n_out)
    quotas = (n_in, n_ot, n_out - n_ot)
    strata: list[list[dict[str, Any]]] = [[], [], []]
    seen_cnt, rng = [0, 0, 0], np.random.default_rng(seed ^ 0x5A17)
    m_thr = float(args.margin_thr)
    opp_id = _OPP_TYPE_TO_ID[opp_t]
    indep_dirs = bool(getattr(ext_cfg, "indep_dir_seeds", True))

    def _selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        n_h = int(prep.get("n_hero", 0))
        if n_h <= 0:
            return np.zeros((0,), dtype=np.int32)
        tok, ev = np.asarray(prep["hero_tok_pad128_u16"]), np.asarray(prep["hero_events_u32"])
        el, db = np.asarray(prep["hero_event_lens"], np.int32), np.asarray(prep["hero_desc_bk"])
        lc_f = np.array(prep["hero_legal_counts"], np.int32, copy=True)
        lc_f[n_h:] = 1
        t_ext = np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
        c_feat = np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
        fwd = root_fn(tok, ev, el, db, lc_f, t_ext, c_feat)
        lg = np.asarray(jax.device_get(fwd["action_logits"]), np.float32)[:n_h]
        eff_lg, chosen, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
            lg, db[:n_h], lc_f[:n_h], tok[:n_h], agari_certified=True
        )
        top2 = np.partition(eff_lg, 30, axis=-1)[:, 30:32]
        margins = (top2[:, 1] - top2[:, 0]).astype(np.float32)
        is_thr, opp_rii, _, _, _ = rt.detect_threat_turns_np(tok[:n_h], db[:n_h], lc_f[:n_h])
        item_strata: list[tuple[int, int]] = []
        for s_i in np.flatnonzero((eff_cnt >= 2) & (~has_ct)).tolist():
            sid = (
                STRATUM_INSIDE_GATE
                if float(margins[s_i]) < m_thr
                else (STRATUM_OUTSIDE_THREAT if bool(is_thr[s_i]) else STRATUM_OUTSIDE_CALM)
            )
            item_strata.append((s_i, sid))
        pick = plan_stratified_reservoir_batch(
            item_strata, quotas, [len(s) for s in strata], seen_cnt, rng
        )
        if pick:
            h_arr = np.asarray([p[0] for p in pick], np.int32)
            sb_raw, aids = eval_pool.get_hero_state_bytes_and_actions(cohort_idx, h_arr)
            snaps, dbg = (
                eval_pool.get_hero_riichi_snaps(cohort_idx, h_arr),
                eval_pool.debug_cohort_summary(cohort_idx),
            )
            hl, ld = (
                np.asarray(dbg["hero_nn_lanes"], np.int64),
                np.asarray(dbg["lane_dir"], np.int64),
            )
            lq, ls = np.asarray(dbg["lane_quad"], np.int64), np.asarray(dbg["lane_seat"], np.int64)
            for idx, (s_i, sid, slot) in enumerate(pick):
                ln = int(hl[s_i])
                cid = make_quad_cluster_id(
                    opp_id, int(lq[ln]), int(ld[ln]), indep_dir_seeds=indep_dirs
                )
                rec: dict[str, Any] = {
                    "sb": bytes(sb_raw[idx]),
                    "cand_actions": np.asarray(aids[idx], np.int32).copy(),
                    "snaps_bytes": np.asarray(snaps["snaps_bytes"][idx], np.uint8).copy(),
                    "snap_mask": np.uint8(snaps["snap_mask"][idx]),
                    "tok_pub": tok[s_i].copy(),
                    "events_u32": ev[s_i].copy(),
                    "event_lens": np.int32(el[s_i]),
                    "desc_bk": db[s_i].copy(),
                    "legal_counts": np.int32(lc_f[s_i]),
                    "margin": np.float32(margins[s_i]),
                    "match_cluster_id": np.int64(cid),
                    "opp_id": np.int32(opp_id),
                    "quad_id": np.int64(cid & 0xFFFFFFFF),
                    "lane_seat": np.uint8(int(ls[ln]) & 3),
                    "stratum_id": np.uint8(sid),
                    "is_threat": np.uint8(bool(is_thr[s_i])),
                    "opp_riichi": opp_rii[s_i].astype(np.uint8).copy(),
                }
                if t_ext is not None:
                    rec["tok_ext"] = t_ext[s_i].copy()
                if c_feat is not None:
                    rec["cand_feat"] = c_feat[s_i].copy()
                if slot < len(strata[sid]):
                    strata[sid][slot] = rec
                else:
                    assert slot == len(strata[sid])
                    strata[sid].append(rec)
        return chosen

    t0 = time.monotonic()
    evaluate_ext_tpu(
        ext_cfg,
        pool=eval_pool,
        device=models.dev,
        hero_params_override=models.hero_raw,
        hero_cfg_override=models.hero_cfg,
        hero_action_selector=_selector,
    )
    kept_cnt = [len(s) for s in strata]
    recs = strata[0] + strata[1] + strata[2]
    if not recs:
        raise RuntimeError("Collected 0 roots; increase --games or check --num-roots.")
    sb_list = [r["sb"] for r in recs]
    tw = mext.extract_true_worlds_batch(sb_list)
    w_true = np.ascontiguousarray(np.asarray(tw["worlds_4x37"], np.uint8)[:, 0])
    w_tv = np.ascontiguousarray(np.asarray(tw["world_valid"], np.uint8)[:, 0])
    raw_pt = mext.compute_world_physics_batch(sp, sb_list, w_true[:, None], w_tv[:, None], True)
    phys_t = np.ascontiguousarray(np.asarray(raw_pt, np.uint32)[:, 0])
    meta: dict[str, Any] = {
        "seed": seed,
        "opp_type": opp_t,
        "opp_id": opp_id,
        "cand_ckpt": str(args.cand_ckpt),
        "wire_version": wv,
        "margin_thr": m_thr,
        "inside_frac": float(args.inside_frac),
        "n_roots": len(recs),
        "quotas": list(quotas),
        "stratum_seen_cnt": [int(x) for x in seen_cnt],
        "stratum_kept_cnt": [int(x) for x in kept_cnt],
        "cluster_granularity": "opp_quad",
        "indep_dir_seeds": indep_dirs,
    }
    payload: dict[str, Any] = {k: np.asarray([r[k] for r in recs]) for k in recs[0] if k != "sb"}
    payload["bank_root_id"] = np.arange(len(recs), dtype=np.int32)
    payload["state_bytes"] = np.frombuffer(b"".join(sb_list), np.uint8).reshape(len(recs), -1)
    payload["w_true"], payload["w_true_valid"], payload["phys_true"] = w_true, w_tv, phys_t
    payload["stratum_seen_cnt"] = np.asarray(seen_cnt, dtype=np.int64)
    payload["stratum_kept_cnt"] = np.asarray(kept_cnt, dtype=np.int64)
    payload["meta_json"] = np.asarray(json.dumps(meta))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **payload)
    print(f"[blind-fork collect] saved {len(recs)} roots -> {out_p} ({time.monotonic() - t0:.1f}s)")
    return meta


def _validate_cfg_override_keys(cfg_dict: Mapping[str, Any]) -> None:
    valid_keys = set(sv8.V8SearchConfig.__dataclass_fields__) | {"seb_lam", "seb_ess_floor"}
    unknown = sorted(set(cfg_dict) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown Blind-Fork config key(s): {unknown}")


def _sample_worlds_semi_oracle_chunk(
    *,
    cfg: sv8.V8SearchConfig,
    mext: Any,
    sp: Any,
    mod: Any,
    b2_bias: float,
    sb_c: list[bytes],
    tok_c: np.ndarray,
    b1_c: np.ndarray | None,
    b2_c: np.ndarray | None,
    enc_c: Any | None,
    seed_c: int,
    ctm: np.ndarray,
    sl_mask: np.ndarray,
    sb_sn: np.ndarray | None,
    sb_mk: np.ndarray | None,
    w_true_c: np.ndarray,
    phys_true_c: np.ndarray,
    wtv_c: np.ndarray | None,
    mode: str,
    shortlist_tile_faces: np.ndarray | None = None,
    payoff: Sequence[float] | np.ndarray | None = None,
    residual_cv_ctx: dict[str, Any] | None = None,
    b2d_c: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Sample proposal pool, score base log-weights, condition on truth mask, then resample."""
    k_w = int(cfg.k_worlds)
    prop_mode = resolve_proposal_mode(cfg.proposal_mode, cfg.constructive_tenpai)
    resamp_mode = resolve_resampler(cfg.resampler, cfg.cube_compress)
    if prop_mode in ("joint_dfa_lpl", "defensive_mis") and float(cfg.safebayes_eta) > 0.0:
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    use_ic = mod.infonce_jit is not None and mod.infonce_params is not None and enc_c is not None
    use_cube = resamp_mode in ("box_split_cube", "rank_cube")
    use_rank_cube = resamp_mode == "rank_cube"
    use_sqmc_s0 = (not use_ic) and bool(cfg.sqmc_stage0)
    k_sample = (
        max(int(cfg.k_prop), k_w)
        if use_cube
        else (int(cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
    )
    eff_b2_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    b1_in = None if b1_c is None else np.ascontiguousarray(b1_c, dtype=np.float32)
    b2_in = None if b2_c is None else np.ascontiguousarray(b2_c, dtype=np.float32)
    ic_offset_mode = (
        rt.resolve_infonce_score_offset_mode(getattr(mod, "infonce_meta", None)) if use_ic else ""
    )
    seq_lw: np.ndarray | None = None
    if prop_mode == "defensive_mis":
        sl_for_mis = shortlist_tile_faces
        if sl_for_mis is None:
            sl_for_mis = rt._tile_mask_to_shortlist_faces_np(ctm, max_m=4)
        sw = sample_defensive_mis_worlds(
            mext,
            sp,
            sb_c,
            b1_in,
            b2_in,
            sl_for_mis,
            k_sample=k_sample,
            seed=seed_c,
            genbutsu_3x34=rt.extract_genbutsu_np(tok_c),
            b2_logit_bias=0.0 if eff_b2_nwm else b2_bias,
            b2_is_nwm=eff_b2_nwm,
            lpl=load_lpl_calibration_cached(cfg.lpl_calib_json),
            use_a2_mixture=True,
            scarcity_delta=0.25,
            non_riichi_genbutsu=True,
        )
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
        if use_ic and ic_offset_mode == "ratio_only":
            # Lean Theorem #111 legacy guard: subtract `log_w_base_f64` so `ratio_only`
            # checkpoints cannot double-count `log_w_base`.
            lw_base = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                seq_lw = np.where(sw["world_valid"] > 0, lw_mis - lw_base, 0.0)
        else:
            seq_lw = lw_mis
    elif prop_mode == "joint_dfa_lpl":
        jdfa_mode = str(cfg.joint_dfa_mode).strip().lower()
        sw = sample_joint_dfa_lpl_worlds(
            mext,
            sp,
            sb_c,
            b1_in,
            b2_in,
            k_sample=k_sample,
            seed=seed_c,
            genbutsu_3x34=rt.extract_genbutsu_np(tok_c),
            b2_logit_bias=0.0 if eff_b2_nwm else b2_bias,
            b2_is_nwm=eff_b2_nwm,
            lpl=load_lpl_calibration_cached(cfg.lpl_calib_json),
            mode=jdfa_mode,
        )
        if jdfa_mode == "scarcity_seq" and not (use_ic and ic_offset_mode == "ratio_only"):
            seq_lw = np.asarray(sw["log_weight_f64"], dtype=np.float64)
    else:
        sw_kw: dict[str, Any] = {
            "K": k_sample,
            "seed": seed_c,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": rt.extract_genbutsu_np(tok_c),
            "b2_logit_bias": 0.0 if eff_b2_nwm else b2_bias,
        }
        if prop_mode == "constructive":
            sw_kw["constructive_tenpai"] = True
        if eff_b2_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_c, b1_in, b2_in, **sw_kw)
    w_raw = np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8)
    wv_raw = np.ascontiguousarray(sw["world_valid"], dtype=np.uint8)
    phys_raw = np.ascontiguousarray(
        mext.compute_world_physics_batch(sp, sb_c, w_raw, wv_raw, True), dtype=np.uint32
    )
    sb_eta = float(cfg.safebayes_eta)
    sb_res: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None
    if sb_eta > 0.0 and sb_sn is not None and sb_mk is not None and bool(np.any(sb_mk)):
        sb_res = rt.score_safebayes_riichi_batched(
            mext=mext,
            sp=sp,
            sb_list=sb_c,
            snaps_bytes=sb_sn,
            worlds_4x37=w_raw,
            world_valid=wv_raw,
            seed=seed_c,
            root_actor_fn=rt.make_sb_actor_wrapper(mod),
            hero_buckets=_HERO_BUCKETS,
            sharding=mod.sharding,
            eps=float(cfg.safebayes_eps),
        )
    if use_ic:
        phys_ic = phys_raw if mod.infonce_use_physics else None
        sc_ic = rt.score_worlds_infonce_batched(
            mod.infonce_jit,
            mod.infonce_params,
            enc_c,
            w_raw,
            phys_ic,
            use_physics=mod.infonce_use_physics,
            sharding=mod.sharding,
        )
        base_lw = np.asarray(sc_ic, dtype=np.float64) / max(float(cfg.infonce_temp), 1.0e-6)
        if seq_lw is not None:
            base_lw = np.where(wv_raw > 0, base_lw + seq_lw, -np.inf)
        if sb_res is not None and bool(np.any(sb_res[1])):
            base_lw = rt.safebayes_temper_weights_np(
                base_lw,
                sb_res[0],
                wv_raw,
                sb_res[1],
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w,
            )[0]
    elif prop_mode == "defensive_mis":
        assert seq_lw is not None
        base_lw = seq_lw
    elif prop_mode == "joint_dfa_lpl":
        base_lw = (
            seq_lw if seq_lw is not None else np.zeros((len(sb_c), k_sample), dtype=np.float64)
        )
    else:
        ll = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)
        base_lw = ll
        if sb_res is not None and bool(np.any(sb_res[1])):
            hrm = sb_res[1]
            hrm_b = hrm > 0
            post_f64 = np.asarray(sb_res[2], dtype=np.float64)
            base_ll = np.where(hrm_b[:, None], post_f64, ll)
            pre_tR_pen = np.minimum(0.0, np.where(hrm_b[:, None], ll - post_f64, 0.0))
            base_lw = rt.safebayes_temper_weights_np(
                base_ll,
                sb_res[0],
                wv_raw,
                hrm,
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w if (use_sqmc_s0 or use_cube) else 0,
                pre_tR_pen=pre_tR_pen,
            )[0]
    dep_g = rt.parse_dep_phys_gamma(cfg.dep_phys_gamma)
    if len(dep_g) == 6 and any(x != 0.0 for x in dep_g):
        base_lw = rt.apply_dep_phys_residual_np(
            base_lw, wv_raw, phys_raw, tok_c, dep_g, cand_tile_mask=ctm
        )
    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    if bep_tau > 0.0:
        bep_ten = bool(getattr(cfg, "bernoulli_ep_include_tenpai", False))
        sl_faces_bep = rt._resolve_shortlist_faces_np(len(sb_c), shortlist_tile_faces, ctm)
        base_lw = rt.apply_bernoulli_ep_np(
            base_lw,
            wv_raw,
            phys_raw,
            b2d_c,
            sl_faces_bep,
            tau=bep_tau,
            eta_ess=float(getattr(cfg, "bernoulli_ep_eta", 0.70)),
            temp=1.0,
            include_tenpai=bep_ten,
            b2_tenpai_h=b2_c if bep_ten else None,
            b2_logit_bias=0.0 if eff_b2_nwm else float(b2_bias),
            b2_is_nwm=eff_b2_nwm,
        )

    w_cond, wv_cond, lw_cond, c_stats = _condition_worlds_on_truth_mask(
        w_raw,
        wv_raw,
        phys_raw,
        base_lw,
        w_true_c,
        phys_true_c,
        sl_mask,
        mode,
        w_true_valid=wtv_c,
    )
    if use_cube:
        w_o, wv_o, wt_o, _ = rt.cube_compress_two_stage_packed_np(
            w_cond,
            wv_cond,
            lw_cond,
            phys_raw,
            tok_c,
            k_w,
            seed_c,
            temp=1.0,
            shortlist_tile_faces=shortlist_tile_faces,
            cand_tile_mask=ctm,
            shortlist_has_non_discard=shortlist_has_non_discard,
            rank_cap_mode=use_rank_cube,
            use_action_diff_features=use_rank_cube,
            payoff=payoff,
            residual_cv_ctx_out=residual_cv_ctx,
        )
        return w_o, wv_o, wt_o, c_stats
    threat_keys = rt.compute_world_threat_keys_np(
        w_cond,
        tok_c,
        phys=phys_raw if (use_ic and mod.infonce_use_physics) else None,
        cand_tile_mask=ctm,
    )
    r_seed = seed_c ^ 0xA0761D6478BD642F
    rmeta_so: dict[str, np.ndarray] | None = {} if residual_cv_ctx is not None else None
    w_o, wv_o, _ = rt.infonce_systematic_resample_np(
        w_cond,
        wv_cond,
        lw_cond,
        k_w,
        1.0,
        r_seed,
        sort_keys=threat_keys,
        resample_meta_out=rmeta_so,
    )
    if residual_cv_ctx is not None and rmeta_so is not None:
        from hydra3_v8.balanced_compress import compute_per_action_settlement_control_np

        sl_f = rt._resolve_shortlist_faces_np(len(sb_c), shortlist_tile_faces, ctm)
        ctrl_a = compute_per_action_settlement_control_np(phys_raw, tok_c, sl_f, payoff=payoff)
        rt._populate_residual_cv_ctx_np(
            residual_cv_ctx,
            rmeta_so["p_norm"],
            rmeta_so["has_valid"],
            ctrl_a,
            rmeta_so["chosen_idx"],
            sl_f,
        )
    return w_o, wv_o, wv_o.astype(np.float64), c_stats


def _eval_config_on_bank(
    label: str,
    cfg_dict: Mapping[str, Any],
    base_cfg: sv8.V8SearchConfig,
    bank: Mapping[str, np.ndarray],
    sb_all: list[bytes],
    actor_out: Mapping[str, np.ndarray],
    mod: Any,
    mext: Any,
    sp: Any,
    u4: np.ndarray,
    *,
    semi_oracle_mode: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    _validate_cfg_override_keys(cfg_dict)
    if semi_oracle_mode is not None and semi_oracle_mode not in _SEMI_ORACLE_MODES:
        raise ValueError(
            f"Unsupported semi_oracle_mode={semi_oracle_mode!r}; expected {_SEMI_ORACLE_MODES}"
        )
    seb_lam, seb_ef = (
        float(cfg_dict.get("seb_lam", 0.0)),
        float(cfg_dict.get("seb_ess_floor", 0.25)),
    )
    cfg = replace(
        base_cfg,
        **{k: cfg_dict[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cfg_dict},
    )
    rt.validate_v8_config(cfg, sv8._VALID_OPP_TYPES, allow_zero_k=True)
    tok, db, lc, aids = bank["tok_pub"], bank["desc_bk"], bank["legal_counts"], bank["cand_actions"]
    opp_rii_all = (
        bank["opp_riichi"].astype(bool)
        if "opp_riichi" in bank
        else decode_world_physics_masks(bank["phys_true"])[3]
    )
    eff_lg, chosen, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
        actor_out["action_logits"],
        db,
        lc,
        tok,
        agari_certified=cfg.agari_certified,
        collapse_red5_dominated=cfg.collapse_red5_dominated,
    )
    if int(cfg.k_worlds) <= 0:
        return aids[np.arange(aids.shape[0]), chosen].astype(np.int32), {
            "label": label,
            "is_zero_ply": True,
            "k_worlds": 0,
            "effective_k_worlds": 0,
            "effective_tau": None,
            "use_residual_cv": bool(cfg.use_residual_cv),
            "n_hard": 0,
            "hard_roots": 0,
            "coverage": {},
            "danger": {},
            "capacity_stages": {},
        }
    zr_all = (
        rt.extract_zero_risk_np(tok)
        if (cfg.inject_safe_shortlist or cfg.stratify_defensive)
        else None
    )
    want_b2d_gate = bool(getattr(cfg, "hard_gate_threat_only", False)) and (
        float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0)) > 0.0
    )
    b2d_all = (
        actor_out.get("b2_danger_probs")
        if ((cfg.inject_safe_shortlist or want_b2d_gate) and not cfg.oracle_belief)
        else None
    )
    h_sl, h_cands, h_lps, _ = rt.select_hard_turn_shortlists_np(
        eff_lg,
        db,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=cfg.margin_thr,
        shortlist_m=cfg.shortlist_m,
        min_prior=cfg.min_prior,
        threat_margin_thr=cfg.threat_margin_thr,
        inject_safe_shortlist=cfg.inject_safe_shortlist,
        stratify_defensive=cfg.stratify_defensive,
        zero_risk_3x34=zr_all,
        b2_danger_3x34=b2d_all,
        hard_gate_threat_only=bool(getattr(cfg, "hard_gate_threat_only", False)),
        hard_gate_b2_danger_thr=float(getattr(cfg, "hard_gate_b2_danger_thr", 0.0)),
        hard_gate_exclude_calm_hero_rc=bool(getattr(cfg, "hard_gate_exclude_calm_hero_rc", False)),
    )
    if float(cfg.prior_kl_floor) < 0.0:
        if cfg.oorasu_4th_kl_guard and h_sl:
            skip_floor_m = rt.detect_oorasu_4th_must_push_np(tok[np.asarray(h_sl, dtype=np.int32)])
            h_lps = [
                rt.apply_prior_kl_floor_np(lp, cfg.prior_kl_floor, skip_floor=bool(skip_floor_m[g]))
                for g, lp in enumerate(h_lps)
            ]
        else:
            h_lps = [rt.apply_prior_kl_floor_np(lp, cfg.prior_kl_floor) for lp in h_lps]
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    engine = _make_engine(cfg, mext, sp, mod, u4, b2_bias)
    pp_l, pt_l, rii_l, wtv_l, w_l, db_l, b2d_l, cs_all = [], [], [], [], [], [], [], []
    so_stats_l: list[dict[str, float]] = []
    k_tot, empty_i32 = int(cfg.k_worlds), np.zeros((0,), np.int32)
    try:
        for ch_i, off in enumerate(range(0, len(h_sl), _SEARCH_CHUNK)):
            sl = np.asarray(h_sl[off : off + _SEARCH_CHUNK], np.int32)
            cands_c, lps_c, g_n = (
                h_cands[off : off + _SEARCH_CHUNK],
                h_lps[off : off + _SEARCH_CHUNK],
                int(sl.size),
            )
            sb_c = [sb_all[int(i)] for i in sl.tolist()]
            b1_c = actor_out["b1_probs"][sl] if "b1_probs" in actor_out else None
            b2_c = actor_out["b2_wait_probs"][sl] if "b2_wait_probs" in actor_out else None
            b2d_c = actor_out["b2_danger_probs"][sl] if "b2_danger_probs" in actor_out else None
            enc_c = None
            if mod.infonce_jit is not None and "encoded" in actor_out:
                enc_c = np.ascontiguousarray(actor_out["encoded"][sl])
            seed_c = (int(cfg.seed) ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
            sb_sn = bank["snaps_bytes"][sl] if cfg.safebayes_eta > 0.0 else None
            sb_mk = bank["snap_mask"][sl] if cfg.safebayes_eta > 0.0 else None
            ctm = rt.extract_top2_cand_tile_mask_np(db[sl], cands_c)
            sl_faces = rt.extract_shortlist_tile_faces_np(
                db[sl], cands_c, max_m=max(4, int(cfg.shortlist_m))
            )
            sl_has_non_discard = rt.extract_shortlist_has_non_discard_np(db[sl], cands_c)
            resamp_mode_cfg = resolve_resampler(cfg.resampler, cfg.cube_compress)
            want_s2_ctx = (
                resamp_mode_cfg == "rank_cube"
                and bool(cfg.seq_halving)
                and (not cfg.adaptive_k)
                and seb_lam <= 0.0
                and semi_oracle_mode is None
                and (not cfg.oracle_belief)
            )
            want_cv = bool(cfg.use_residual_cv) and (not cfg.oracle_belief)
            s2_ctx: dict[str, Any] | None = {} if want_s2_ctx else None
            cv_ctx: dict[str, Any] | None = {} if want_cv else None
            if semi_oracle_mode is not None and not cfg.oracle_belief:
                sl_mask = _extract_shortlist_tile_mask_np(db[sl], cands_c)
                so_kw: dict[str, Any] = {
                    "shortlist_tile_faces": sl_faces,
                    "payoff": u4,
                    "b2d_c": b2d_c,
                }
                if bool(np.any(sl_has_non_discard)):
                    so_kw["shortlist_has_non_discard"] = sl_has_non_discard
                if want_cv:
                    so_kw["residual_cv_ctx"] = cv_ctx
                worlds, wv, weights, c_st = _sample_worlds_semi_oracle_chunk(
                    cfg=cfg,
                    mext=mext,
                    sp=sp,
                    mod=mod,
                    b2_bias=b2_bias,
                    sb_c=sb_c,
                    tok_c=tok[sl],
                    b1_c=b1_c,
                    b2_c=b2_c,
                    enc_c=enc_c,
                    seed_c=seed_c,
                    ctm=ctm,
                    sl_mask=sl_mask,
                    sb_sn=sb_sn,
                    sb_mk=sb_mk,
                    w_true_c=bank["w_true"][sl],
                    phys_true_c=bank["phys_true"][sl],
                    wtv_c=bank["w_true_valid"][sl] if "w_true_valid" in bank else None,
                    mode=semi_oracle_mode,
                    **so_kw,
                )
                so_stats_l.append(c_st)
            else:
                shw_kw: dict[str, Any] = {"shortlist_tile_faces": sl_faces, "b2_danger_h": b2d_c}
                if bool(np.any(sl_has_non_discard)):
                    shw_kw["shortlist_has_non_discard"] = sl_has_non_discard
                if want_s2_ctx:
                    shw_kw["rank_cube_stage2_ctx"] = s2_ctx
                if want_cv:
                    shw_kw["residual_cv_ctx"] = cv_ctx
                worlds, wv, weights = engine._sample_hard_worlds(
                    sb_c,
                    tok[sl],
                    b1_c,
                    b2_c,
                    enc_c,
                    seed_c,
                    ctm,
                    sb_sn,
                    sb_mk,
                    **shw_kw,
                )
            cv_aligned = (
                rt.align_residual_cv_to_candidates_np(cv_ctx, db[sl], cands_c) if want_cv else None
            )
            cv_mean_c = None if cv_aligned is None else cv_aligned[0]
            cv_sel_c = None if cv_aligned is None else cv_aligned[1]
            if seb_lam > 0.0:
                phys_p = np.asarray(
                    mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
                )
                if b2d_c is None:
                    raise ValueError(
                        "SEB shortlist weighting (seb_lam > 0.0) requires calibrated "
                        "b2_danger_probs; refusing to substitute b2_wait_probs."
                    )
                weights = _apply_seb_shortlist_weights(
                    phys_p, weights, b2d_c, db[sl], cands_c, seb_lam, seb_ef
                )
                pp_l.append(phys_p)
                w_l.append(weights)
            pt_l.append(bank["phys_true"][sl])
            rii_l.append(opp_rii_all[sl])
            wtv_l.append(
                bank["w_true_valid"][sl] if "w_true_valid" in bank else np.ones(g_n, dtype=np.uint8)
            )
            db_l.append(db[sl])
            cs_all.extend(cands_c)
            if b2d_c is not None:
                b2d_l.append(b2d_c)

            surv = [np.arange(int(c.size), dtype=np.int32) for c in cands_c]
            eval_s, k_used = [s.copy() for s in surv], [0] * g_n
            q_acc = [np.full((int(c.size), k_tot), np.nan, np.float64) for c in cands_c]
            w_seed = (seed_c ^ 0x517CC1B727220A95) & ((1 << 64) - 1)
            max_m = max(int(c.size) for c in cands_c)
            if cfg.adaptive_k:
                stages = rt.plan_adaptive_k_stages(cfg.adaptive_k_min, k_tot)
            else:
                sh = sv8.plan_seq_halving_stages(max_m, k_tot, seq_halving=cfg.seq_halving)
                stages = tuple((ws, we) for ws, we, _ in sh)
            for r_i, (ws, we) in enumerate(stages):
                act_g = [g for g in range(g_n) if (not cfg.adaptive_k) or surv[g].size >= 2]
                if not act_g:
                    break
                aset = set(act_g)
                s_cp = [surv[g] if g in aset else empty_i32 for g in range(g_n)]
                s_ca = [
                    aids[int(sl[g]), cands_c[g][surv[g]]] if g in aset else empty_i32
                    for g in range(g_n)
                ]
                for g in act_g:
                    eval_s[g], k_used[g] = surv[g].copy(), we
                engine._run_stage_rollouts(
                    sb_c, worlds[:, ws:we], wv[:, ws:we], s_cp, s_ca, ws, we, w_seed, q_acc
                )
                if we == k_tot:
                    break
                for g in act_g if cfg.adaptive_k else range(g_n):
                    wc = weights[g, :we]
                    if cfg.adaptive_k and float(np.sum(wc)) > 0.0:
                        if cv_mean_c is not None and cv_sel_c is not None:
                            kl = rt.asympcs_prune_survivors(
                                lps_c[g][surv[g]],
                                q_acc[g][surv[g], :we],
                                wc,
                                cfg.tau,
                                cfg.adaptive_alpha,
                                m_init=int(cands_c[g].size),
                                ctrl_bank_mean=cv_mean_c[g][surv[g]],
                                ctrl_worlds=cv_sel_c[g][surv[g], :we],
                            )
                        else:
                            kl = rt.asympcs_prune_survivors(
                                lps_c[g][surv[g]],
                                q_acc[g][surv[g], :we],
                                wc,
                                cfg.tau,
                                cfg.adaptive_alpha,
                                m_init=int(cands_c[g].size),
                            )
                        surv[g] = surv[g][kl]
                    elif not cfg.adaptive_k:
                        r0_3, m0 = (len(stages) == 3 and r_i == 0), int(cands_c[g].size)
                        keep = math.ceil(m0 / 2) if r0_3 else 2
                        if ((r0_3 and m0 >= 5) or ((not r0_3) and m0 >= 4)) and surv[g].size > keep:
                            wc_u = wc if float(np.sum(wc)) > 0.0 else np.ones(we, np.float64)
                            if cv_mean_c is not None and cv_sel_c is not None:
                                ds = sv8.select_v8_search_action(
                                    lps_c[g][surv[g]],
                                    q_acc[g][surv[g], :we],
                                    wc_u,
                                    cfg.tau,
                                    ctrl_bank_mean=cv_mean_c[g][surv[g]],
                                    ctrl_worlds=cv_sel_c[g][surv[g], :we],
                                )
                            else:
                                ds = sv8.select_v8_search_action(
                                    lps_c[g][surv[g]], q_acc[g][surv[g], :we], wc_u, cfg.tau
                                )
                            surv[g] = np.sort(surv[g][np.argsort(-ds.scores, kind="stable")[:keep]])
                if (
                    s2_ctx
                    and (not cfg.adaptive_k)
                    and (r_i + 1) < len(stages)
                    and stages[r_i + 1] == (we, k_tot)
                    and int(s2_ctx.get("k0", -1)) == we
                    and int(s2_ctx.get("k1", -1)) == (k_tot - we)
                ):
                    g_pair = [g for g in range(g_n) if int(surv[g].size) == 2]
                    if g_pair:
                        rc_kw: dict[str, Any] = {
                            "global_roots": g_pair,
                            "local_roots": g_pair,
                            "surv": surv,
                            "h_cands": cands_c,
                            "desc_hard": db[sl],
                        }
                        if cv_sel_c is not None:
                            rc_kw["cv_sel_list"] = cv_sel_c
                        rt.recompress_rank_cube_stage2_survivors_np(
                            s2_ctx, worlds, wv, weights, **rc_kw
                        )
            if seb_lam <= 0.0:
                phys_p = np.asarray(
                    mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
                )
                pp_l.append(phys_p)
                w_l.append(weights)
            for g in range(g_n):
                ku, wg = k_used[g], weights[g, : k_used[g]]
                if ku > 0 and float(np.sum(wg)) > 0.0:
                    sf = eval_s[g] if cfg.adaptive_k else surv[g]
                    if cv_mean_c is not None and cv_sel_c is not None:
                        dec = sv8.select_v8_search_action(
                            lps_c[g][sf],
                            q_acc[g][sf, :ku],
                            wg,
                            cfg.tau,
                            ctrl_bank_mean=cv_mean_c[g][sf],
                            ctrl_worlds=cv_sel_c[g][sf, :ku],
                        )
                    else:
                        dec = sv8.select_v8_search_action(
                            lps_c[g][sf], q_acc[g][sf, :ku], wg, cfg.tau
                        )
                    chosen[int(sl[g])] = int(cands_c[g][int(sf[dec.best_m])])
    finally:
        engine.close()

    wtv_all = np.concatenate(wtv_l) if wtv_l else None
    pp_all = np.concatenate(pp_l) if pp_l else None
    pt_all = np.concatenate(pt_l) if pt_l else None
    w_all = np.concatenate(w_l) if w_l else None
    db_all = np.concatenate(db_l) if db_l else None
    cov = (
        proposal_coverage_metrics(
            pp_all,
            pt_all,
            np.concatenate(rii_l),
            valid_true=wtv_all,
        )
        if pp_all is not None and pt_all is not None
        else {}
    )
    danger = (
        compare_shortlist_danger_sources(
            pp_all,
            w_all,
            pt_all,
            db_all,
            cs_all,
            np.concatenate(b2d_l) if b2d_l else None,
            valid_true=wtv_all,
        )
        if pp_all is not None and pt_all is not None and w_all is not None and db_all is not None
        else {}
    )
    cap_stages = (
        shortlist_proposal_capacity_stages(
            None,
            pp_all,
            pt_all,
            db_all,
            cs_all,
            weights_post=w_all,
            valid_true=wtv_all,
        )
        if pp_all is not None and pt_all is not None and w_all is not None and db_all is not None
        else {}
    )
    act_ids = aids[np.arange(aids.shape[0]), chosen].astype(np.int32)
    diag: dict[str, Any] = {
        "label": label,
        "is_zero_ply": False,
        "k_worlds": int(cfg.k_worlds),
        "effective_k_worlds": int(cfg.k_worlds),
        "effective_tau": float(cfg.tau),
        "use_residual_cv": bool(cfg.use_residual_cv),
        "n_hard": len(h_sl),
        "hard_roots": len(h_sl),
        "coverage": cov,
        "danger": danger,
        "capacity_stages": cap_stages,
    }
    tel_obj = getattr(engine, "telemetry", None)
    if tel_obj is not None:
        td_j = tel_obj.to_dict()
        if int(getattr(tel_obj, "joint_dfa_roots", 0)) > 0:
            diag["joint_dfa"] = {k: v for k, v in td_j.items() if k.startswith("joint_dfa_")}
        if int(getattr(tel_obj, "mis_roots", 0)) > 0:
            diag["defensive_mis"] = {k: v for k, v in td_j.items() if k.startswith("mis_")}
        if int(getattr(tel_obj, "cube_ess_roots", 0)) > 0:
            diag["cube_ess"] = {k: v for k, v in td_j.items() if k.startswith("cube_ess_")}
    if so_stats_l:
        tot_r = sum(d["n_roots"] for d in so_stats_l)
        den_r = max(tot_r, 1.0)
        diag["semi_oracle_mode"] = semi_oracle_mode
        diag["semi_oracle_stats"] = {
            "n_roots": tot_r,
            "mean_match_frac": sum(d["mean_match_frac"] * d["n_roots"] for d in so_stats_l) / den_r,
            "matched_root_rate": sum(d["matched_root_rate"] * d["n_roots"] for d in so_stats_l)
            / den_r,
            "fallback_true_rate": sum(d["fallback_true_rate"] * d["n_roots"] for d in so_stats_l)
            / den_r,
            "mean_matched_worlds": sum(d["mean_matched_worlds"] * d["n_roots"] for d in so_stats_l)
            / den_r,
        }
    return act_ids, diag


def compute_compare_stratum_splits(
    deltas: np.ndarray,
    cluster_ids: np.ndarray,
    margins: np.ndarray,
    opp_riichi: np.ndarray,
    is_threat: np.ndarray,
    w_true_valid: np.ndarray,
    disagree_mask: np.ndarray,
    margin_thr: float,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Compute match-clustered delta stats per stratum restricted to `w_true_valid > 0` rows."""
    valid_true = np.asarray(w_true_valid) > 0
    m_arr = np.asarray(margins, dtype=np.float64)
    rii_any = np.any(np.asarray(opp_riichi, dtype=bool), axis=1)
    thr = np.asarray(is_threat, dtype=bool)
    m_thr = float(margin_thr)
    masks = (
        ("all", valid_true),
        ("inside_gate", valid_true & (m_arr < m_thr)),
        ("outside_gate", valid_true & (m_arr >= m_thr)),
        ("opp_riichi", valid_true & rii_any),
        ("threat", valid_true & thr),
    )
    return {
        k: match_clustered_delta_stats(
            deltas, cluster_ids, m, disagree_mask=disagree_mask, weights=weights
        )
        for k, m in masks
    }


def extract_bank_ht_weights(
    bank: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
    margin_thr: float,
) -> tuple[np.ndarray | None, list[float] | None]:
    """Extract per-root Horvitz-Thompson weights `w_g = seen[s_g] / max(kept[s_g], 1)` from bank."""
    seen_raw = (
        bank["stratum_seen_cnt"] if "stratum_seen_cnt" in bank else meta.get("stratum_seen_cnt")
    )
    kept_raw = (
        bank["stratum_kept_cnt"] if "stratum_kept_cnt" in bank else meta.get("stratum_kept_cnt")
    )
    if seen_raw is None or kept_raw is None:
        return None, None
    seen = np.asarray(seen_raw, dtype=np.float64).reshape(-1)
    kept = np.asarray(kept_raw, dtype=np.float64).reshape(-1)
    if "stratum_id" in bank:
        sid = np.asarray(bank["stratum_id"], dtype=np.int64).reshape(-1)
    else:
        m_arr = np.asarray(bank["margin"], dtype=np.float64).reshape(-1)
        thr = np.asarray(bank["is_threat"], dtype=bool).reshape(-1)
        sid = np.where(
            m_arr < float(margin_thr),
            STRATUM_INSIDE_GATE,
            np.where(thr, STRATUM_OUTSIDE_THREAT, STRATUM_OUTSIDE_CALM),
        ).astype(np.int64)
    w_per_root = compute_ht_stratum_weights(sid, seen, kept)
    per_stratum = (seen / np.maximum(kept, 1.0)).tolist()
    return w_per_root, [float(x) for x in per_stratum]


def _run_hreal_eval_pairs(
    base_cfg: sv8.V8SearchConfig,
    mext: Any,
    sp: Any,
    mod_eval: Any,
    u4: np.ndarray,
    bank: Mapping[str, np.ndarray],
    sb_all: list[bytes],
    k_eval: int,
    eval_seed: int,
    dis_idx: np.ndarray,
    rca_canon: list[np.ndarray],
    *,
    return_cache: dict[tuple[int, int], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Run paired-CRN `H_real` rollouts on `w_true` with immutable `bank_root_id` tape seeding."""
    dis_arr = np.asarray(dis_idx, dtype=np.int32).reshape(-1)
    d_cnt = int(dis_arr.size)
    if d_cnt == 0:
        return []
    all_root_ids = resolve_bank_root_ids(bank)
    q_out = [np.full((int(rca.size), k_eval), np.nan, np.float64) for rca in rca_canon]

    miss_rows: list[int] = []
    miss_root_ids: list[int] = []
    miss_rcp: list[np.ndarray] = []
    miss_rca: list[np.ndarray] = []
    miss_backmap: list[tuple[int, list[list[int]]]] = []
    for j, gi in enumerate(dis_arr.tolist()):
        rid = int(all_root_ids[gi])
        act_to_pos: dict[int, list[int]] = {}
        act_order: list[int] = []
        for pos, a_val in enumerate(np.asarray(rca_canon[j], dtype=np.int32).tolist()):
            key = (rid, int(a_val))
            if return_cache is not None and key in return_cache:
                q_out[j][pos, :] = return_cache[key]
            else:
                if int(a_val) not in act_to_pos:
                    act_to_pos[int(a_val)] = []
                    act_order.append(int(a_val))
                act_to_pos[int(a_val)].append(pos)
        if act_order:
            miss_rows.append(gi)
            miss_root_ids.append(rid)
            miss_rcp.append(np.arange(len(act_order), dtype=np.int32))
            miss_rca.append(np.asarray(act_order, dtype=np.int32))
            miss_backmap.append((j, [act_to_pos[a] for a in act_order]))

    if not miss_rows:
        return q_out

    miss_rows_arr = np.asarray(miss_rows, dtype=np.int32)
    miss_rids_arr = np.asarray(miss_root_ids, dtype=np.int32)
    m_cnt = len(miss_rows)
    sp_eff = _RootIdCopyIdxPoolProxy(sp, miss_rids_arr) if sp is not None else None
    eval_eng = _make_engine(
        replace(base_cfg, k_worlds=k_eval, shortlist_m=2), mext, sp_eff, mod_eval, u4
    )
    try:
        w_d = np.ascontiguousarray(
            np.broadcast_to(bank["w_true"][miss_rows_arr, None], (m_cnt, k_eval, 4, 37)).copy()
        )
        wtv_src = (
            bank["w_true_valid"]
            if "w_true_valid" in bank
            else np.ones(int(bank["w_true"].shape[0]), dtype=np.uint8)
        )
        wv_d = np.ascontiguousarray(
            np.broadcast_to(wtv_src[miss_rows_arr, None], (m_cnt, k_eval)).copy()
        )
        q_miss = [np.full((int(ca.size), k_eval), np.nan, np.float64) for ca in miss_rca]
        eval_eng._run_stage_rollouts(
            [sb_all[gi] for gi in miss_rows],
            w_d,
            wv_d,
            miss_rcp,
            miss_rca,
            0,
            k_eval,
            eval_seed,
            q_miss,
        )
        for m_i, (j, pos_groups) in enumerate(miss_backmap):
            rid = miss_root_ids[m_i]
            for loc_p, orig_positions in enumerate(pos_groups):
                vec = np.asarray(q_miss[m_i][loc_p], dtype=np.float64).copy()
                for orig_p in orig_positions:
                    q_out[j][orig_p, :] = vec
                if return_cache is not None:
                    return_cache[(rid, int(miss_rca[m_i][loc_p]))] = vec
        return q_out
    finally:
        eval_eng.close()


def run_compare(args: argparse.Namespace) -> dict[str, Any]:
    """Blind A/B comparison on a cached root bank with paired-CRN `H_real` rollouts."""
    eval_seed, k_eval = validate_blind_fork_seed(args.eval_seed), int(args.k_eval)
    if k_eval < 1:
        raise ValueError(f"--k-eval must be >= 1, got {k_eval}")
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    meta = json.loads(str(bank["meta_json"])) if "meta_json" in bank else {}
    sb_all = [row.tobytes() for row in bank["state_bytes"]]
    wv, vgrp_path = int(args.wire_version), rt.resolve_vgrp_ckpt_path(args.vgrp_ckpt)
    cfg_a, cfg_b = _load_config_override(args.config_a), _load_config_override(args.config_b)
    _validate_cfg_override_keys(cfg_a)
    _validate_cfg_override_keys(cfg_b)
    base_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        "__offline__",
        args.tables_dir,
        args.rollout_ckpts,
        str(vgrp_path),
        wire_version=wv,
        seed=eval_seed,
        max_rollout_ply=int(args.max_rollout_ply),
        proposal_mode=str(getattr(args, "proposal_mode", "")),
        resampler=str(getattr(args, "resampler", "")),
        lpl_calib_json=str(getattr(args, "lpl_calib_json", "")),
        joint_dfa_mode=str(getattr(args, "joint_dfa_mode", "scarcity_imh")),
        bernoulli_ep_tau=float(getattr(args, "bernoulli_ep_tau", 0.0)),
        bernoulli_ep_eta=float(getattr(args, "bernoulli_ep_eta", 0.70)),
        bernoulli_ep_include_tenpai=bool(getattr(args, "bernoulli_ep_include_tenpai", False)),
        num_threads=int(args.num_threads),
    )

    def _mkey(cd: Mapping[str, Any]) -> tuple[str, tuple[str, ...], str, bool]:
        ck = str(cd.get("cand_ckpt", base_cfg.cand_ckpt))
        rp = str(cd.get("rollout_ckpts", base_cfg.rollout_ckpts))
        pf = tuple(x.strip() for x in rp.split(",") if x.strip()) or (ck,)
        if int(cd.get("k_worlds", base_cfg.k_worlds)) <= 0:
            return ck, pf, "", True
        return ck, pf, str(cd.get("infonce_ckpt", "")).strip(), bool(cd.get("oracle_belief", False))

    def _pf_norm(ck: str, pf: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
        return str(Path(ck).resolve()), tuple(str(Path(p).resolve()) for p in pf)

    key_a, key_b = _mkey(cfg_a), _mkey(cfg_b)
    eval_pf = resolve_eval_rollout_portfolio(
        args.cand_ckpt, getattr(args, "eval_rollout_ckpts", "")
    )
    k_max = max(int(cfg_a.get("k_worlds", 64)), int(cfg_b.get("k_worlds", 64)), k_eval, 16)
    m_max = max(int(cfg_a.get("shortlist_m", 4)), int(cfg_b.get("shortlist_m", 4)), 2)
    m_cache: dict[tuple[str, tuple[str, ...], str, bool], Any] = {}
    for mk in (key_a, key_b):
        if mk not in m_cache:
            m_cache[mk] = rt.load_tpu_search_models(
                mext=mext,
                cand_ckpt=mk[0],
                portfolio_paths=mk[1],
                wire_v=wv,
                k_worlds=k_max,
                shortlist_m=m_max,
                oracle_belief=mk[3],
                infonce_ckpt=mk[2],
            )
    mod_a, mod_b = m_cache[key_a], m_cache[key_b]
    _validate_bank_wire_compat(bank, mod_a, label="arm A")
    _validate_bank_wire_compat(bank, mod_b, label="arm B")
    eval_norm = _pf_norm(str(args.cand_ckpt), eval_pf)
    mod_eval = next((md for mk, md in m_cache.items() if _pf_norm(mk[0], mk[1]) == eval_norm), None)
    if mod_eval is None:
        mod_eval = rt.load_tpu_search_models(
            mext=mext,
            cand_ckpt=str(args.cand_ckpt),
            portfolio_paths=eval_pf,
            wire_v=wv,
            k_worlds=k_max,
            shortlist_m=m_max,
            oracle_belief=True,
            infonce_ckpt="",
        )
    sp = rt.create_belief_search_pool(
        mext,
        args.tables_dir,
        batch_size=max(mod_a.wave_cap, mod_b.wave_cap, mod_eval.wave_cap),
        num_threads=int(args.num_threads),
        wire_version=wv,
        num_slots=6,
    )
    sp.load_vgrp(str(vgrp_path))
    u_mode_cmp: Any = getattr(base_cfg, "utility_mode", "arena") or "arena"
    u4 = np.asarray(payoff_vector(u_mode_cmp), dtype=np.float32)

    same_hero = Path(key_a[0]).resolve() == Path(key_b[0]).resolve()
    same_b2_d_bias = same_hero and (
        rt.resolve_b2_danger_logit_bias(hero_meta=mod_a.hero_meta, infonce_meta=mod_a.infonce_meta)
        == rt.resolve_b2_danger_logit_bias(
            hero_meta=mod_b.hero_meta, infonce_meta=mod_b.infonce_meta
        )
    )
    if same_hero and same_b2_d_bias:
        want_enc = (mod_a.infonce_jit is not None) or (mod_b.infonce_jit is not None)
        a_mod = mod_a if any(k.startswith("belief.") for k in mod_a.hero_fwd_p) else mod_b
        out_a = out_b = _run_root_actor_batched(a_mod, bank, None, want_enc, want_b2_danger=True)
    else:
        out_a = _run_root_actor_batched(
            mod_a, bank, None, mod_a.infonce_jit is not None, want_b2_danger=True
        )
        out_b = _run_root_actor_batched(
            mod_b, bank, None, mod_b.infonce_jit is not None, want_b2_danger=True
        )

    act_a, diag_a = _eval_config_on_bank(
        "A", cfg_a, base_cfg, bank, sb_all, out_a, mod_a, mext, sp, u4
    )
    act_b, diag_b = _eval_config_on_bank(
        "B", cfg_b, base_cfg, bank, sb_all, out_b, mod_b, mext, sp, u4
    )
    for dg, cd in ((diag_a, cfg_a), (diag_b, cfg_b)):
        res_cfg = replace(
            base_cfg,
            **{k: cd[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cd},
        )
        eff_k = max(0, int(res_cfg.k_worlds))
        is_zp = eff_k <= 0
        dg.setdefault("is_zero_ply", is_zp)
        dg.setdefault("k_worlds", eff_k)
        dg.setdefault("effective_k_worlds", eff_k)
        dg.setdefault("effective_tau", None if is_zp else float(res_cfg.tau))
        dg.setdefault("hard_roots", 0 if is_zp else int(dg.get("n_hard", 0)))

    deltas, dis_mask = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, mext, sp, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )

    m_thr = float(meta.get("margin_thr", args.margin_thr))
    cids, margins = bank["match_cluster_id"], bank["margin"]
    opp_rii = (
        bank["opp_riichi"].astype(bool)
        if "opp_riichi" in bank
        else decode_world_physics_masks(bank["phys_true"])[3]
    )
    splits = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, bank["is_threat"], bank["w_true_valid"], dis_mask, m_thr
    )
    ht_weights, ht_stratum_w = extract_bank_ht_weights(bank, meta, m_thr)
    ht_splits = (
        compute_compare_stratum_splits(
            deltas,
            cids,
            margins,
            opp_rii,
            bank["is_threat"],
            bank["w_true_valid"],
            dis_mask,
            m_thr,
            weights=ht_weights,
        )
        if ht_weights is not None
        else None
    )
    summary = {
        "bank": str(args.bank),
        "metric": "paired_decision_utility_delta",
        "metric_note": _PDL_METRIC_NOTE,
        "eval_rollout_portfolio": list(eval_pf),
        "k_eval": k_eval,
        "elapsed_s": time.monotonic() - t0,
        "effective_k_worlds": {
            "A": diag_a["effective_k_worlds"],
            "B": diag_b["effective_k_worlds"],
        },
        "effective_tau": {
            "A": diag_a["effective_tau"],
            "B": diag_b["effective_tau"],
        },
        "is_zero_ply": {
            "A": diag_a["is_zero_ply"],
            "B": diag_b["is_zero_ply"],
        },
        "splits": splits,
        "bank_mixture": splits,
        "ht_deployment": ht_splits,
        "ht_stratum_weights": ht_stratum_w,
        "config_a": diag_a,
        "config_b": diag_b,
    }
    print(
        f"[compare] metric=paired_decision_utility_delta (120x single-step utility; != full-match "
        f"PL120 per PDL) eval_portfolio={list(eval_pf)} "
        f"A(k={diag_a['effective_k_worlds']},tau={diag_a['effective_tau']},zero_ply={diag_a['is_zero_ply']},hard={diag_a['hard_roots']}) vs "
        f"B(k={diag_b['effective_k_worlds']},tau={diag_b['effective_tau']},zero_ply={diag_b['is_zero_ply']},hard={diag_b['hard_roots']})",
        flush=True,
    )
    for name, st in splits.items():
        print(
            f"[compare bank_mixture]  {name:12s} paired_decision_utility_delta="
            f"{st['paired_decision_utility_delta']:+.3f} +/- {st['paired_decision_utility_se']:.3f} "
            f"(z={st['z_score']:+.2f}, dis={int(st['n_disagree'])}/{int(st['n_total'])}, "
            f"C={int(st['n_clusters'])})",
            flush=True,
        )
    if ht_splits is not None:
        for name, st in ht_splits.items():
            print(
                f"[compare ht_deployment] {name:12s} paired_decision_utility_delta="
                f"{st['paired_decision_utility_delta']:+.3f} +/- "
                f"{st['paired_decision_utility_se']:.3f} (z={st['z_score']:+.2f}, "
                f"dis={int(st['n_disagree'])}/{int(st['n_total'])}, "
                f"dis_rate={100.0 * st['disagree_rate']:.1f}%, C={int(st['n_clusters'])})",
                flush=True,
            )
    for dg in (diag_a, diag_b):
        dn, cv = dg.get("danger", {}), dg.get("coverage", {})
        if "worlds_any" in dn:
            wa, da = dn["worlds_any"], dn.get("direct_any", {})
            wo, do = dn["worlds_per_opp"], dn.get("direct_per_opp", {})
            print(
                f"  [danger {dg['label']}] any(w_b={wa['brier']:.5f},d_b={da.get('brier', float('nan')):.5f},"
                f"w_ll={wa['log_loss']:.4f},d_ll={da.get('log_loss', float('nan')):.4f}) "
                f"opp(w_b={wo['brier']:.5f},d_b={do.get('brier', float('nan')):.5f})",
                flush=True,
            )
        if "prop_wait_hist_1" in cv:
            print(
                f"  [|W| {dg['label']}] prop=({cv['prop_wait_hist_1']:.2f},{cv['prop_wait_hist_2']:.2f},"
                f"{cv['prop_wait_hist_3']:.2f},{cv['prop_wait_hist_4p']:.2f}) "
                f"true=({cv['true_wait_hist_1']:.2f},{cv['true_wait_hist_2']:.2f},"
                f"{cv['true_wait_hist_3']:.2f},{cv['true_wait_hist_4p']:.2f}) "
                f"hv_ron={cv.get('high_value_legal_ron_cov', 0.0):.3f}(n={int(cv.get('high_value_n_legal_ron', 0.0))})",
                flush=True,
            )
    if args.json_out:
        atomic_write_json(args.json_out, summary)
    return summary


def run_calibrate_sb(args: argparse.Namespace) -> dict[str, Any]:
    """60s held-out `(alpha, beta)` InfoNCE + SafeBayes calibration on Riichi-active bank roots."""
    seed, k_prop = validate_blind_fork_seed(args.seed), int(args.k_prop)
    if k_prop < 2:
        raise ValueError(f"--k-prop must be >= 2, got {k_prop}")
    prop_mode = resolve_proposal_mode(
        getattr(args, "proposal_mode", ""), bool(getattr(args, "constructive_tenpai", False))
    )
    resamp_mode = resolve_resampler(getattr(args, "resampler", ""), False)
    jdfa_mode = str(getattr(args, "joint_dfa_mode", "scarcity_imh")).strip().lower()
    if jdfa_mode not in VALID_JOINT_DFA_MODES:
        raise ValueError(
            f"Unsupported --joint-dfa-mode={jdfa_mode!r}; valid={VALID_JOINT_DFA_MODES}"
        )
    sb_eta_arg = getattr(args, "safebayes_eta", None)
    if sb_eta_arg is not None and (not math.isfinite(float(sb_eta_arg)) or float(sb_eta_arg) < 0.0):
        raise ValueError(f"--safebayes-eta must be finite and >= 0.0, got {sb_eta_arg!r}")
    if (
        prop_mode in ("joint_dfa_lpl", "defensive_mis")
        and sb_eta_arg is not None
        and float(sb_eta_arg) > 0.0
    ):
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    disable_sb = (prop_mode in ("joint_dfa_lpl", "defensive_mis")) or (
        sb_eta_arg is not None and float(sb_eta_arg) == 0.0
    )
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    if disable_sb:
        rii_idx = np.flatnonzero(bank["w_true_valid"] > 0)
        if rii_idx.size == 0:
            raise ValueError("No valid roots (`w_true_valid > 0`) found in root bank.")
    else:
        rii_idx = np.flatnonzero((bank["snap_mask"] != 0) & (bank["w_true_valid"] > 0))
        if rii_idx.size == 0:
            raise ValueError("No Riichi-active valid roots (`snap_mask != 0`) found in root bank.")
    wv = int(args.wire_version)
    models, sp = _load_models_and_pool(
        mext,
        args.cand_ckpt,
        (args.cand_ckpt,),
        wv,
        64,
        4,
        False,
        args.infonce_ckpt,
        args.tables_dir,
        int(args.num_threads),
    )
    if models.infonce_jit is None or models.infonce_params is None:
        raise ValueError("--infonce-ckpt is required for calibrate-sb.")
    _validate_bank_wire_compat(bank, models, label="hero")
    b2_is_nwm = rt.is_nwm_b2_meta(models.hero_meta)
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)
    act = _run_root_actor_batched(models, bank, rii_idx, want_encoded=True)
    sb_fn = rt.make_sb_actor_wrapper(models)
    sb_rii = [bank["state_bytes"][int(i)].tobytes() for i in rii_idx.tolist()]
    snaps_rii = None if disable_sb else bank["snaps_bytes"][rii_idx]
    w_true_r, tok_r = bank["w_true"][rii_idx], bank["tok_pub"][rii_idx]
    s_parts, l_parts, d_parts, pf_parts, pf6_parts, vp_parts = [], [], [], [], [], []
    p_pre_parts, p_true_parts, db_parts, cs_parts, wv_parts, tk_parts = [], [], [], [], [], []
    base_offset_parts: list[np.ndarray] = []
    seq_lw_parts: list[np.ndarray] = []
    kept_bank_idx_parts: list[np.ndarray] = []
    offset_modes_seen: set[str] = set()
    n_true_invalid_dropped = 0
    ic_offset_mode = rt.resolve_infonce_score_offset_mode(models.infonce_meta)
    lpl_cal = (
        load_lpl_calibration_cached(str(getattr(args, "lpl_calib_json", "") or ""))
        if prop_mode in ("defensive_mis", "joint_dfa_lpl")
        else None
    )
    eff_lg_r, _, _, _ = rt.apply_root_agari_and_twin_gate_np(
        act["action_logits"], bank["desc_bk"][rii_idx], bank["legal_counts"][rii_idx], tok_r
    )
    for ch_i, off in enumerate(range(0, int(rii_idx.size), rt.INFONCE_G_BUCKETS[-1])):
        end = min(int(rii_idx.size), off + rt.INFONCE_G_BUCKETS[-1])
        sb_c, seed_c = sb_rii[off:end], (seed ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        b1_ch = np.ascontiguousarray(act["b1_probs"][off:end], np.float32)
        b2_ch = np.ascontiguousarray(act["b2_wait_probs"][off:end], np.float32)
        genb_c = rt.extract_genbutsu_np(tok_r[off:end])
        sl_faces_pre: np.ndarray | None = None
        seq_lw_ch: np.ndarray | None = None
        if prop_mode == "defensive_mis":
            db_pre = bank["desc_bk"][rii_idx[off:end]]
            lc_pre = bank["legal_counts"][rii_idx[off:end]]
            lg_pre = eff_lg_r[off:end]
            cs_pre = [
                sv8.build_shortlist(lg_pre[g_i], int(lc_pre[g_i]), 4, 0.01)[0]
                for g_i in range(end - off)
            ]
            sl_faces_pre = rt.extract_shortlist_tile_faces_np(db_pre, cs_pre, max_m=4)
            sw = _sample_defensive_mis_with_truth(
                mext,
                sp,
                sb_c,
                b1_ch,
                b2_ch,
                sl_faces_pre,
                k_sample=k_prop - 1,
                seed=seed_c,
                genbutsu_3x34=genb_c,
                b2_logit_bias=0.0 if b2_is_nwm else b2_bias,
                b2_is_nwm=b2_is_nwm,
                lpl=lpl_cal,
                w_true_c=w_true_r[off:end],
            )
            if "log_w_mis_f64" in sw:
                lw_mis_ch = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
                wv_ch_mis = np.asarray(sw["world_valid"], dtype=np.uint8)
                if ic_offset_mode == "ratio_only" and "log_w_base_f64" in sw:
                    lw_base_ch = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
                    with np.errstate(invalid="ignore"):
                        seq_lw_ch = np.where(wv_ch_mis > 0, lw_mis_ch - lw_base_ch, 0.0)
                else:
                    seq_lw_ch = np.where(wv_ch_mis > 0, lw_mis_ch, 0.0)
        elif prop_mode == "joint_dfa_lpl":
            if jdfa_mode == "scarcity_seq" and ic_offset_mode != "ratio_only":
                sw = _sample_joint_dfa_with_truth(
                    mext,
                    sp,
                    sb_c,
                    b1_ch,
                    b2_ch,
                    k_sample=k_prop - 1,
                    seed=seed_c,
                    genbutsu_3x34=genb_c,
                    b2_logit_bias=0.0 if b2_is_nwm else b2_bias,
                    b2_is_nwm=b2_is_nwm,
                    lpl=lpl_cal,
                    mode=jdfa_mode,
                    w_true_c=w_true_r[off:end],
                )
            else:
                assert lpl_cal is not None
                sw = sample_joint_dfa_lpl_worlds(
                    mext,
                    sp,
                    sb_c,
                    b1_ch,
                    b2_ch,
                    k_sample=k_prop - 1,
                    seed=seed_c,
                    genbutsu_3x34=genb_c,
                    b2_logit_bias=0.0 if b2_is_nwm else b2_bias,
                    b2_is_nwm=b2_is_nwm,
                    lpl=lpl_cal,
                    mode=jdfa_mode,
                )
            if (
                jdfa_mode == "scarcity_seq"
                and ic_offset_mode != "ratio_only"
                and "log_weight_f64" in sw
            ):
                wv_ch_j = np.asarray(sw["world_valid"], dtype=np.uint8)
                seq_lw_ch = np.where(
                    wv_ch_j > 0, np.asarray(sw["log_weight_f64"], dtype=np.float64), 0.0
                )
        else:
            sw_kw: dict[str, Any] = {
                "K": k_prop - 1,
                "seed": seed_c,
                "defensive_temp": 1.35,
                "defensive_count": 0,
                "genbutsu_3x34": genb_c,
                "b2_logit_bias": b2_bias,
                "constructive_tenpai": prop_mode == "constructive",
            }
            if b2_is_nwm:
                sw_kw["b2_is_nwm"] = True
            sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_c, b1_ch, b2_ch, **sw_kw)
        wp, wvp = np.asarray(sw["worlds_4x37"], np.uint8), np.asarray(sw["world_valid"], np.uint8)
        wt = w_true_r[off:end, None]
        w_all = np.ascontiguousarray(np.concatenate([wt, wp], 1))
        wv_all = np.ascontiguousarray(np.concatenate([np.ones((end - off, 1), np.uint8), wvp], 1))
        dup = np.zeros((end - off, k_prop), bool)
        dup[:, 1:] = (wvp == 0) | np.all(wp == wt, axis=(-2, -1))
        phys_all = np.asarray(
            mext.compute_world_physics_batch(sp, sb_c, w_all, wv_all, True), np.uint32
        )
        base_off_ch, true_valid_ch, ch_offset_mode = _build_calibrate_base_offset_chunk(
            sw,
            prop_mode=prop_mode,
            jdfa_mode=jdfa_mode,
            ic_offset_mode=ic_offset_mode,
            wvp=wvp,
            phys_true_u32=phys_all[:, 0],
            genbutsu_3x34=genb_c,
            sl_faces=sl_faces_pre,
        )
        offset_modes_seen.add(ch_offset_mode)
        phys_ic = phys_all if models.infonce_use_physics else None
        enc_d = np.ascontiguousarray(act["encoded"][off:end])
        sc = rt.score_worlds_infonce_batched(
            models.infonce_jit,
            models.infonce_params,
            enc_d,
            w_all,
            phys_ic,
            use_physics=models.infonce_use_physics,
            sharding=models.sharding,
        )
        if disable_sb:
            ll_s = np.zeros_like(sc, dtype=np.float64)
            hrm = np.ones((end - off,), dtype=np.uint8)
        else:
            assert snaps_rii is not None
            ll_s, hrm, _, _ = rt.score_safebayes_riichi_batched(
                mext=mext,
                sp=sp,
                sb_list=sb_c,
                snaps_bytes=snaps_rii[off:end],
                worlds_4x37=w_all,
                world_valid=wv_all,
                seed=seed_c,
                root_actor_fn=sb_fn,
                hero_buckets=_HERO_BUCKETS,
                sharding=models.sharding,
                eps=float(args.safebayes_eps),
            )
        hrm_ok = hrm > 0
        n_true_invalid_dropped += int(np.sum(hrm_ok & (~true_valid_ch)))
        keep = hrm_ok & true_valid_ch
        if bool(np.any(keep)):
            kept_bank_idx_parts.append(rii_idx[off:end][keep])
            s_parts.append(sc[keep])
            l_parts.append(ll_s[keep])
            d_parts.append(dup[keep])
            if base_off_ch is not None:
                base_offset_parts.append(base_off_ch[keep])
            if seq_lw_ch is not None:
                seq_lw_parts.append(seq_lw_ch[keep])
            pf_parts.append(extract_world_summary_physics_4d(phys_all[keep]))
            vp_parts.append(wvp[keep] > 0)
            p_pre_parts.append(phys_all[keep, 1:])
            p_true_parts.append(phys_all[keep, 0])
            db_ch = bank["desc_bk"][rii_idx[off:end]][keep]
            lc_ch = bank["legal_counts"][rii_idx[off:end]][keep]
            lg_ch = eff_lg_r[off:end][keep]
            db_parts.append(db_ch)
            wv_parts.append(wvp[keep])
            cs_ch = [
                sv8.build_shortlist(lg_ch[g_i], int(lc_ch[g_i]), 4, 0.01)[0]
                for g_i in range(int(db_ch.shape[0]))
            ]
            cs_parts.extend(cs_ch)
            ctm_ch = rt.extract_top2_cand_tile_mask_np(db_ch, cs_ch)
            pf6_parts.append(
                rt.extract_dep_phys_6d_np(
                    phys_all[keep], tok_r[off:end][keep], cand_tile_mask=ctm_ch
                )
            )
            tk_parts.append(
                rt.compute_world_threat_keys_np(
                    wp[keep],
                    tok_r[off:end][keep],
                    phys=phys_all[keep, 1:] if models.infonce_use_physics else None,
                    cand_tile_mask=ctm_ch,
                )
            )
    if not s_parts:
        if n_true_invalid_dropped > 0:
            raise ValueError(
                f"All {n_true_invalid_dropped} candidate roots were dropped due to invalid "
                "true-world MIS/base evaluation (w_true_valid == 0)."
            )
        raise ValueError("No active opponent Riichi snapshots produced valid SafeBayes scores.")
    s_cat, l_cat, d_cat = np.concatenate(s_parts), np.concatenate(l_parts), np.concatenate(d_parts)
    base_offset_cat: np.ndarray | None = (
        np.concatenate(base_offset_parts, axis=0) if base_offset_parts else None
    )
    if not offset_modes_seen:
        base_offset_mode = "none"
    elif "zero_fallback_missing_w_true" in offset_modes_seen:
        base_offset_mode = "zero_fallback_missing_w_true"
    else:
        base_offset_mode = min(offset_modes_seen)
    pf_cat, pf6_cat, vp_cat = (
        np.concatenate(pf_parts),
        np.concatenate(pf6_parts),
        np.concatenate(vp_parts),
    )
    kept_bank_idx = np.concatenate(kept_bank_idx_parts)
    cv_group_ids, cv_grouped_by = _resolve_cv_group_ids(bank, kept_bank_idx)
    cal = fit_infonce_safebayes_calibration(
        s_cat, l_cat, d_cat, group_ids=cv_group_ids, base_offset=base_offset_cat
    )
    dep_cv = fit_deployment_pool_residual(
        s_cat,
        l_cat,
        pf_cat,
        vp_cat,
        k_folds=5,
        ridge_l2=0.1,
        group_ids=cv_group_ids,
        base_offset=base_offset_cat,
    )
    dep_6d = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        pf6_cat,
        vp_cat,
        alpha_star=cal["alpha_star"],
        beta_star=cal["beta_star"],
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
        group_ids=cv_group_ids,
        base_offset=base_offset_cat,
    )
    rt_ess_oof = evaluate_runtime_ess_tempered_oof(
        s_cat,
        l_cat,
        vp_cat,
        dup_mask=d_cat,
        group_ids=cv_group_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
        base_offset=base_offset_cat,
    )
    p_pre_cat = np.concatenate(p_pre_parts)
    p_true_cat = np.concatenate(p_true_parts)
    db_cat = np.concatenate(db_parts)
    wv_cat = np.concatenate(wv_parts)
    tk_cat = np.concatenate(tk_parts)
    k_post = min(64, int(p_pre_cat.shape[1]))
    sc_opt = cal["alpha_star"] * s_cat[:, 1:] + cal["beta_star"] * l_cat[:, 1:]
    if seq_lw_parts:
        seq_lw_cat = np.concatenate(seq_lw_parts)
        sc_opt = np.where(wv_cat > 0, sc_opt + seq_lw_cat, -np.inf)
    pre_w_cat = _softmax_valid_weights_np(sc_opt, wv_cat)
    p_post_cat, wv_post_cat, _ = rt.infonce_systematic_resample_np(
        p_pre_cat, wv_cat, sc_opt, k_post, 1.0, seed ^ 0xA0761D6478BD642F, sort_keys=tk_cat
    )
    cap_st = shortlist_proposal_capacity_stages(
        p_pre_cat,
        p_post_cat,
        p_true_cat,
        db_cat,
        cs_parts,
        pre_weights=pre_w_cat,
        weights_post=wv_post_cat.astype(np.float64),
        sh_prefixes=(32, 16),
    )
    cal["cv_grouped_by"] = cv_grouped_by
    cal["runtime_ess_tempered_oof"] = rt_ess_oof
    cal["deployment_pool_cv"] = dep_cv
    cal["dep_phys_6d_frozen_scale"] = dep_6d
    cal["capacity_stages"] = cap_st
    cal["elapsed_s"], cal["constructive_tenpai"] = (
        time.monotonic() - t0,
        prop_mode == "constructive",
    )
    cal["proposal_mode"] = prop_mode
    cal["resampler"] = resamp_mode
    cal["lpl_calib_json"] = str(getattr(args, "lpl_calib_json", "") or "")
    cal["joint_dfa_mode"] = jdfa_mode
    cal["safebayes_disabled"] = bool(disable_sb)
    cal["base_offset_mode"] = base_offset_mode
    cal["n_true_invalid_dropped"] = int(n_true_invalid_dropped)
    print(
        f"[calibrate-sb] N={cal['n_roots']} cv_grouped_by={cv_grouped_by} "
        f"base_offset={base_offset_mode} dropped_true_invalid={n_true_invalid_dropped} "
        f"alpha*={cal['alpha_star']:.4f} beta*={cal['beta_star']:.4f} (t={cal['elapsed_s']:.1f}s)",
        flush=True,
    )
    print(
        f"  [runtime-ess-oof ef={rt_ess_oof['ess_floor']:.2f},K={rt_ess_oof['target_k_worlds']}] "
        f"L_dep={rt_ess_oof['oof_l_dep']:.4f} NLL={rt_ess_oof['oof_nll']:.4f} "
        f"top1={100 * rt_ess_oof['top1']:.1f}% top5={100 * rt_ess_oof['top5']:.1f}% "
        f"top16={100 * rt_ess_oof['top16']:.1f}% rank={rt_ess_oof['mean_rank']:.2f} "
        f"ess={rt_ess_oof['ess']:.1f} eta_eff={rt_ess_oof['mean_eta_eff']:.4f}",
        flush=True,
    )
    for k_name, st in cal["configs"].items():
        print(
            f"  {k_name:14s} (a={st['alpha']:.3f}, b={st['beta']:.3f}) NLL={st['nll']:.4f} "
            f"top1={100 * st['top1']:.1f}% top5={100 * st['top5']:.1f}% top16={100 * st['top16']:.1f}% "
            f"rank={st['mean_rank']:.2f} ess={st['ess']:.1f}",
            flush=True,
        )
    for arm_nm, ast in dep_cv["cv_arms"].items():
        print(
            f"  [dep-cv {arm_nm:15s}] L_dep={ast['l_dep']:.4f} NLL={ast['nll']:.4f} "
            f"top1={100 * ast['top1']:.1f}% top5={100 * ast['top5']:.1f}% "
            f"top16={100 * ast['top16']:.1f}% rank={ast['mean_rank']:.2f} ess={ast['ess']:.1f}",
            flush=True,
        )
    soof = dep_6d["selected_oof"]
    print(
        f"  [dep-6d frozen] accepted={dep_6d['accepted']} lam={dep_6d['selected_lam']} "
        f"L_dep={soof.get('l_dep', 0.0):.4f} NLL={soof.get('nll', 0.0):.4f} "
        f"ess={soof.get('ess', 0.0):.1f} gamma={[round(x, 4) for x in dep_6d['gamma']]}",
        flush=True,
    )
    if args.json_out:
        atomic_write_json(args.json_out, cal)
    return cal


def _compute_weighted_dealin_batch(
    mext: Any,
    sp: Any,
    sb_c: list[bytes],
    worlds: np.ndarray,
    wv: np.ndarray,
    weights: np.ndarray,
    seed_c: int,
    u4: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact weighted deal-in stats without resampling away non-uniform world weights."""
    g_cnt = len(sb_c)
    w_arr = np.asarray(worlds, dtype=np.uint8)
    wv_arr = np.asarray(wv, dtype=np.uint8)
    wt_arr = np.asarray(weights, dtype=np.float64)
    vb = (wv_arr > 0) & np.isfinite(wt_arr) & (wt_arr > 0.0)
    any_v = np.any(vb, axis=-1, keepdims=True)
    w_max = np.max(np.where(vb, wt_arr, -np.inf), axis=-1, keepdims=True)
    w_min = np.min(np.where(vb, wt_arr, np.inf), axis=-1, keepdims=True)
    has_nonunif = bool(np.any(any_v & ((w_max - w_min) > 1.0e-6 * np.maximum(np.abs(w_max), 1.0))))
    if not has_nonunif:
        inj = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_c,
            np.ascontiguousarray(w_arr, dtype=np.uint8),
            np.ascontiguousarray(wv_arr, dtype=np.uint8),
            seed=seed_c,
            payoff=u4,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=False,
        )
        return (
            np.asarray(inj["deal_in_prob"], dtype=np.float32),
            np.asarray(inj["expected_ron_pts"], dtype=np.float32),
            np.asarray(inj["ron_util_delta"], dtype=np.float32),
            np.asarray(inj["ron_util_delta_red5"], dtype=np.float32),
        )

    pw_out = np.zeros((g_cnt, 34), dtype=np.float64)
    pts_num = np.zeros((g_cnt, 34), dtype=np.float64)
    du_out = np.zeros((g_cnt, 34), dtype=np.float64)
    dur5_out = np.zeros((g_cnt, 3), dtype=np.float64)
    g_ids, k_ids = np.nonzero(vb)
    if g_ids.size == 0:
        return (
            pw_out.astype(np.float32),
            pts_num.astype(np.float32),
            du_out.astype(np.float32),
            dur5_out.astype(np.float32),
        )
    w_sums = np.sum(np.where(vb, wt_arr, 0.0), axis=1)
    p_norm = wt_arr[g_ids, k_ids] / np.maximum(w_sums[g_ids], 1.0e-30)
    sb_flat = [sb_c[int(g)] for g in g_ids.tolist()]
    w_flat = np.ascontiguousarray(w_arr[g_ids, k_ids][:, None, :, :], dtype=np.uint8)
    wv_flat = np.ones((int(g_ids.size), 1), dtype=np.uint8)
    inj = mext.inject_worlds_priv_extra_and_dealin_batch(
        sp,
        sb_flat,
        w_flat,
        wv_flat,
        seed=seed_c,
        payoff=u4,
        compute_dealin=True,
        compute_ron_util=True,
        encode_priv_extra=False,
    )
    di_f = np.asarray(inj["deal_in_prob"], dtype=np.float64)
    pts_f = np.asarray(inj["expected_ron_pts"], dtype=np.float64)
    du_f = np.asarray(inj["ron_util_delta"], dtype=np.float64)
    dur5_f = np.asarray(inj["ron_util_delta_red5"], dtype=np.float64)
    np.add.at(pw_out, g_ids, p_norm[:, None] * di_f)
    np.add.at(pts_num, g_ids, p_norm[:, None] * di_f * pts_f)
    np.add.at(du_out, g_ids, p_norm[:, None] * du_f)
    np.add.at(dur5_out, g_ids, p_norm[:, None] * dur5_f)
    spw_out = np.where(pw_out > 1.0e-12, pts_num / np.maximum(pw_out, 1.0e-12), 0.0)
    return (
        pw_out.astype(np.float32),
        spw_out.astype(np.float32),
        du_out.astype(np.float32),
        dur5_out.astype(np.float32),
    )


def _recover_dep_phys_scale_np(
    base_lw: np.ndarray, dep_lw: np.ndarray, wv: np.ndarray, delta_bank: np.ndarray
) -> np.ndarray:
    """Recover exact per-root `c_star in [0, 1]` applied by `apply_dep_phys_residual_np`."""
    g_cnt = int(base_lw.shape[0])
    c_star = np.ones((g_cnt,), dtype=np.float64)
    vb = (np.asarray(wv) > 0) & np.isfinite(base_lw) & np.isfinite(dep_lw)
    diff = dep_lw - base_lw
    for g in range(g_cnt):
        vi = np.flatnonzero(vb[g])
        if vi.size < 2:
            c_star[g] = 0.0
            continue
        d_v = delta_bank[g, vi]
        abs_d = np.abs(d_v)
        idx_m = int(np.argmax(abs_d))
        if float(abs_d[idx_m]) > 1.0e-12:
            c_star[g] = float(np.clip(diff[g, vi[idx_m]] / d_v[idx_m], 0.0, 1.0))
    return c_star


def _decode_defensive_mis_true_events(
    phys_true_u32: np.ndarray,
    genbutsu_3x34: np.ndarray | None,
    shortlist_tile_faces: np.ndarray | None,
    target_seat: np.ndarray,
    *,
    eff_g_mask_u64: np.ndarray | None = None,
    wt_lw_base: np.ndarray | None = None,
    wt_lw_mis: np.ndarray | None = None,
    wt_valid: np.ndarray | None = None,
    lam_f64: np.ndarray | None = None,
    p_e_f64: np.ndarray | None = None,
    p_v_f64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode exact `(in_e_true, in_v_true)` booleans `[G]` matching `v8_defensive_mis_sampler.hpp`."""
    pt = np.asarray(phys_true_u32, dtype=np.uint32)
    g_n = int(pt.shape[0])
    if g_n == 0:
        empty = np.zeros((0,), dtype=bool)
        return empty, empty.copy()
    t_seat = np.clip(np.asarray(target_seat, dtype=np.int32).reshape(g_n), 0, 2)
    rows = np.arange(g_n, dtype=np.int32)
    mask34 = np.uint64((1 << 34) - 1)
    req_mask = np.zeros((g_n,), dtype=np.uint64)
    if shortlist_tile_faces is not None:
        sf = np.asarray(shortlist_tile_faces, dtype=np.int32)
        if sf.ndim == 1:
            sf = sf[:, None]
        for col in range(int(sf.shape[1])):
            fc = sf[:, col]
            ok = (fc >= 0) & (fc < 34)
            req_mask = np.where(
                ok, req_mask | (np.uint64(1) << np.where(ok, fc, 0).astype(np.uint64)), req_mask
            )
    if eff_g_mask_u64 is not None:
        g_mask = np.asarray(eff_g_mask_u64, dtype=np.uint64).reshape(g_n) & mask34
    elif genbutsu_3x34 is not None:
        gb_s = np.asarray(genbutsu_3x34, dtype=np.uint8)[rows, t_seat]
        shifts34 = np.arange(34, dtype=np.uint64)
        g_mask = np.sum((gb_s > 0).astype(np.uint64) << shifts34[None, :], axis=-1) & mask34
    else:
        g_mask = np.zeros((g_n,), dtype=np.uint64)
    req_eff = (req_mask & mask34) & ((~g_mask) & mask34)
    p_s = pt[rows, t_seat, :]
    cw = p_s[:, 0].astype(np.uint64) | (
        (p_s[:, 2].astype(np.uint64) & np.uint64(3)) << np.uint64(32)
    )
    dora_red = (p_s[:, 2] >> np.uint32(24)) & np.uint32(0xFF)
    in_e = (req_eff != 0) & (cw != 0) & ((cw & g_mask) == 0) & ((cw & req_eff) != 0)
    in_v = in_e & (dora_red >= np.uint32(3))

    # Refine against exact C++ ratio = exp(w_true_log_w_base - w_true_log_w_mis) when available.
    if (
        wt_lw_base is not None
        and wt_lw_mis is not None
        and lam_f64 is not None
        and p_e_f64 is not None
        and p_v_f64 is not None
    ):
        wb_a = np.asarray(wt_lw_base, dtype=np.float64).reshape(g_n)
        wm_a = np.asarray(wt_lw_mis, dtype=np.float64).reshape(g_n)
        wv_a = (
            np.ones((g_n,), dtype=bool)
            if wt_valid is None
            else (np.asarray(wt_valid).reshape(g_n) > 0)
        )
        lam_a = np.asarray(lam_f64, dtype=np.float64).reshape(g_n, 3)
        pe_a = np.asarray(p_e_f64, dtype=np.float64).reshape(g_n)
        pv_a = np.asarray(p_v_f64, dtype=np.float64).reshape(g_n)
        for g in range(g_n):
            if not (bool(wv_a[g]) and math.isfinite(wb_a[g]) and math.isfinite(wm_a[g])):
                continue
            d_log = float(wb_a[g] - wm_a[g])
            if abs(d_log) > 500.0:
                continue
            rc = math.exp(d_log)
            l0, l1, l2 = float(lam_a[g, 0]), float(lam_a[g, 1]), float(lam_a[g, 2])
            pe, pv = float(pe_a[g]), float(pv_a[g])
            has1 = l1 > 0.0 and pe > 0.0
            has2 = l2 > 0.0 and pv > 0.0
            r00 = l0
            r10 = l0 + (l1 / pe if has1 else 0.0)
            r11 = r10 + (l2 / pv if has2 else 0.0)
            if has2 and abs(rc - r11) <= 1.0e-6 * max(1.0, r11):
                in_e[g] = True
                in_v[g] = True
            elif has1 and abs(rc - r10) <= 1.0e-6 * max(1.0, r10):
                in_e[g] = True
                in_v[g] = False
            elif abs(rc - r00) <= 1.0e-6 * max(1.0, r00):
                if has1:
                    in_e[g] = False
                if has2:
                    in_v[g] = False
    return in_e, in_v


def _sample_defensive_mis_with_truth(
    mext: Any,
    sp: Any,
    sb_c: list[bytes],
    b1_in: np.ndarray | None,
    b2_in: np.ndarray | None,
    sl_for_mis: np.ndarray | None,
    *,
    k_sample: int,
    seed: int,
    genbutsu_3x34: np.ndarray | None,
    b2_logit_bias: float,
    b2_is_nwm: bool,
    lpl: Any,
    w_true_c: np.ndarray,
) -> dict[str, Any]:
    """Call `mext.sample_defensive_mis_worlds_batch` with `w_true_u8` for exact symmetric `log_w_mis`."""
    k_ord, k_ron, k_hv = split_defensive_mis_budget(int(k_sample))
    beta_bag = (
        None if lpl.beta_bag_34 is None else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
    )
    beta_ten = (
        None
        if lpl.beta_tenpai_34 is None
        else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
    )
    b1_arr = None if b1_in is None else np.ascontiguousarray(b1_in, dtype=np.float32)
    b2_arr = None if b2_in is None else np.ascontiguousarray(b2_in, dtype=np.float32)
    sl_in = None if sl_for_mis is None else np.ascontiguousarray(sl_for_mis, dtype=np.int32)
    gb_in = None if genbutsu_3x34 is None else np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
    wt_in = np.ascontiguousarray(w_true_c, dtype=np.uint8)
    kw: dict[str, Any] = {
        "k_ordinary": k_ord,
        "k_marked_ron": k_ron,
        "k_marked_hv": k_hv,
        "seed": int(seed),
        "genbutsu_3x34": gb_in,
        "b2_logit_bias": 0.0 if b2_is_nwm else float(b2_logit_bias),
        "b2_is_nwm": bool(b2_is_nwm),
        "alpha_bag": float(lpl.alpha_bag),
        "alpha_tenpai": float(lpl.alpha_tenpai),
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_ten,
        "use_a2_mixture": True,
        "scarcity_delta": 0.25,
        "non_riichi_genbutsu": True,
        "w_true_u8": wt_in,
    }
    try:
        return dict(mext.sample_defensive_mis_worlds_batch(sp, sb_c, b1_arr, b2_arr, sl_in, **kw))
    except TypeError:
        kw.pop("w_true_u8", None)
        return dict(mext.sample_defensive_mis_worlds_batch(sp, sb_c, b1_arr, b2_arr, sl_in, **kw))


def _sample_joint_dfa_with_truth(
    mext: Any,
    sp: Any,
    sb_c: list[bytes],
    b1_in: np.ndarray | None,
    b2_in: np.ndarray | None,
    *,
    k_sample: int,
    seed: int,
    genbutsu_3x34: np.ndarray | None,
    b2_logit_bias: float,
    b2_is_nwm: bool,
    lpl: Any,
    mode: str,
    w_true_c: np.ndarray,
) -> dict[str, Any]:
    """Call `mext.sample_joint_dfa_worlds_batch` with `w_true_u8` for exact `w_true_log_w_base`."""
    beta_bag = (
        None if lpl.beta_bag_34 is None else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
    )
    beta_ten = (
        None
        if lpl.beta_tenpai_34 is None
        else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
    )
    b1_arr = None if b1_in is None else np.ascontiguousarray(b1_in, dtype=np.float32)
    b2_arr = None if b2_in is None else np.ascontiguousarray(b2_in, dtype=np.float32)
    gb_in = None if genbutsu_3x34 is None else np.ascontiguousarray(genbutsu_3x34, dtype=np.uint8)
    j_kw: dict[str, Any] = {
        "K": int(k_sample),
        "seed": int(seed),
        "genbutsu_3x34": gb_in,
        "b2_logit_bias": 0.0 if b2_is_nwm else float(b2_logit_bias),
        "b2_is_nwm": bool(b2_is_nwm),
        "alpha_bag": float(lpl.alpha_bag),
        "alpha_tenpai": float(lpl.alpha_tenpai),
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_ten,
        "mode": str(mode),
        "burn_in": 8,
        "n_chains": 16,
        "delta": 0.25,
        "non_riichi_genbutsu": True,
        "w_true_u8": np.ascontiguousarray(w_true_c, dtype=np.uint8),
    }
    try:
        return dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_arr, b2_arr, **j_kw))
    except TypeError:
        j_kw.pop("w_true_u8", None)
        return dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_arr, b2_arr, **j_kw))


def _median_center_offset_row(
    o0: float, ok: np.ndarray, valid_neg: np.ndarray
) -> tuple[float, np.ndarray]:
    """Median-center `[o0, ok[valid_neg]]` in float64; mark non-finite valid slots as NaN."""
    ok_arr = np.asarray(ok, dtype=np.float64)
    v_neg = np.asarray(valid_neg, dtype=bool)
    neg_fin = v_neg & np.isfinite(ok_arr)
    vals = (
        np.concatenate(([float(o0)], ok_arr[neg_fin]))
        if bool(np.any(neg_fin))
        else np.array([float(o0)], dtype=np.float64)
    )
    anchor = float(np.median(vals))
    out_k = np.where(v_neg, np.nan, 0.0)
    if bool(np.any(neg_fin)):
        out_k[neg_fin] = ok_arr[neg_fin] - anchor
    return float(o0) - anchor, out_k


def _build_calibrate_base_offset_chunk(
    sw: Mapping[str, Any],
    *,
    prop_mode: str,
    jdfa_mode: str,
    ic_offset_mode: str,
    wvp: np.ndarray,
    phys_true_u32: np.ndarray | None = None,
    genbutsu_3x34: np.ndarray | None = None,
    sl_faces: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray, str]:
    """Assemble symmetric per-root median-centered `base_offset [G, 1 + K]` f64 for `calibrate-sb`.

    Matches `compute_defensive_mis_symmetric_log_offset` / `compute_joint_dfa_seq_symmetric_log_offset`
    (Lean Theorem #111) and `_runtime.py` deployment offsets identically:
      - `defensive_mis` + `log_w_mis_exact` (default): `log_w_mis` on both `H*` and `H_k`.
      - `defensive_mis` + `ratio_only` (legacy): `log_w_mis - log_w_base` on both `H*` and `H_k`.
      - `joint_dfa_lpl/scarcity_seq` (non-`ratio_only`): `log_weight_f64` / `w_true_log_w_base_f64`.
      - `legacy` / `constructive` / other modes: `None` (`base_offset_mode="none"`).

    Roots with C++ `w_true_valid_u8 == 0` or non-finite true offset get symmetric `0.0` AND
    `true_valid[g] = False` so `run_calibrate_sb` excludes them cleanly from NLL/DCL fits.
    """
    wv_b = np.asarray(wvp, dtype=np.uint8) > 0
    g_ch, k_neg = int(wv_b.shape[0]), int(wv_b.shape[1])
    true_valid = np.ones((g_ch,), dtype=bool)
    if prop_mode == "defensive_mis":
        base_out = np.zeros((g_ch, 1 + k_neg), dtype=np.float64)
        if "log_w_mis_f64" not in sw:
            return base_out, true_valid, "zero_fallback_missing_w_true"
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64).reshape(g_ch, k_neg)
        lw_base = (
            np.asarray(sw["log_w_base_f64"], dtype=np.float64).reshape(g_ch, k_neg)
            if "log_w_base_f64" in sw
            else None
        )
        wt_lwm = (
            np.asarray(sw["w_true_log_w_mis_f64"], dtype=np.float64).reshape(g_ch)
            if "w_true_log_w_mis_f64" in sw
            else None
        )
        wt_lwb = (
            np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64).reshape(g_ch)
            if "w_true_log_w_base_f64" in sw
            else None
        )
        wt_val = (
            (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8).reshape(g_ch) > 0)
            if "w_true_valid_u8" in sw
            else None
        )
        if ic_offset_mode == "ratio_only":
            if lw_base is None:
                return base_out, true_valid, "zero_fallback_missing_w_true"
            with np.errstate(invalid="ignore"):
                ok_neg = np.where(
                    wv_b & np.isfinite(lw_mis) & np.isfinite(lw_base), lw_mis - lw_base, np.nan
                )
            if wt_lwm is not None and wt_lwb is not None:
                with np.errstate(invalid="ignore"):
                    o0_arr = wt_lwm - wt_lwb
                wt_ok = (
                    (np.ones((g_ch,), dtype=bool) if wt_val is None else wt_val)
                    & np.isfinite(wt_lwm)
                    & np.isfinite(wt_lwb)
                    & np.isfinite(o0_arr)
                )
                true_valid = wt_ok
                for g in range(g_ch):
                    if not bool(wt_ok[g]):
                        continue
                    base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                        float(o0_arr[g]), ok_neg[g], wv_b[g]
                    )
                return base_out, true_valid, "ratio_only"
            if (
                phys_true_u32 is not None
                and "p_e_f64" in sw
                and "p_v_f64" in sw
                and "target_seat_i32" in sw
                and ("lam_f64" in sw or "branch_id_u8" in sw)
            ):
                p_e = np.asarray(sw["p_e_f64"], dtype=np.float64).reshape(g_ch)
                p_v = np.asarray(sw["p_v_f64"], dtype=np.float64).reshape(g_ch)
                t_seat = np.asarray(sw["target_seat_i32"], dtype=np.int32).reshape(g_ch)
                eff_gm = (
                    np.asarray(sw["eff_g_mask_u64"], dtype=np.uint64).reshape(g_ch)
                    if "eff_g_mask_u64" in sw
                    else None
                )
                if "lam_f64" in sw:
                    lam_a = np.asarray(sw["lam_f64"], dtype=np.float64).reshape(g_ch, 3)
                else:
                    bid = np.asarray(sw["branch_id_u8"], dtype=np.uint8).reshape(g_ch, k_neg)
                    k_eff_m = np.stack(
                        [
                            np.sum(bid == 0, axis=1),
                            np.sum(bid == 1, axis=1),
                            np.sum(bid == 2, axis=1),
                        ],
                        axis=-1,
                    ).astype(np.float64)
                    lam_a = k_eff_m / np.maximum(np.sum(k_eff_m, axis=-1, keepdims=True), 1.0)
                in_e_t, in_v_t = _decode_defensive_mis_true_events(
                    phys_true_u32,
                    genbutsu_3x34,
                    sl_faces,
                    t_seat,
                    eff_g_mask_u64=eff_gm,
                )
                ratio_t = (
                    lam_a[:, 0]
                    + np.where(
                        in_e_t & (lam_a[:, 1] > 0.0) & (p_e > 0.0),
                        lam_a[:, 1] / np.maximum(p_e, 1.0e-300),
                        0.0,
                    )
                    + np.where(
                        in_v_t & (lam_a[:, 2] > 0.0) & (p_v > 0.0),
                        lam_a[:, 2] / np.maximum(p_v, 1.0e-300),
                        0.0,
                    )
                )
                ok_r = np.isfinite(ratio_t) & (ratio_t > 0.0)
                o0_arr = np.where(ok_r, -np.log(np.where(ok_r, ratio_t, 1.0)), np.nan)
                true_valid = ok_r
                for g in range(g_ch):
                    if not bool(ok_r[g]):
                        continue
                    base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                        float(o0_arr[g]), ok_neg[g], wv_b[g]
                    )
                return base_out, true_valid, "ratio_only"
            return base_out, true_valid, "zero_fallback_missing_w_true"

        if wt_lwm is not None:
            wt_ok = (np.ones((g_ch,), dtype=bool) if wt_val is None else wt_val) & np.isfinite(
                wt_lwm
            )
            true_valid = wt_ok
            for g in range(g_ch):
                if not bool(wt_ok[g]):
                    continue
                base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                    float(wt_lwm[g]), lw_mis[g], wv_b[g]
                )
            return base_out, true_valid, "log_w_mis_exact"
        return base_out, true_valid, "zero_fallback_missing_w_true"

    if (
        prop_mode == "joint_dfa_lpl"
        and jdfa_mode == "scarcity_seq"
        and ic_offset_mode != "ratio_only"
    ):
        base_out = np.zeros((g_ch, 1 + k_neg), dtype=np.float64)
        if "w_true_log_w_base_f64" in sw and "log_weight_f64" in sw:
            wt_lwb = np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64).reshape(g_ch)
            neg_lw = np.asarray(sw["log_weight_f64"], dtype=np.float64).reshape(g_ch, k_neg)
            wt_val = (
                (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8).reshape(g_ch) > 0)
                if "w_true_valid_u8" in sw
                else None
            )
            wt_ok = (np.ones((g_ch,), dtype=bool) if wt_val is None else wt_val) & np.isfinite(
                wt_lwb
            )
            true_valid = wt_ok
            for g in range(g_ch):
                if not bool(wt_ok[g]):
                    continue
                base_out[g, 0], base_out[g, 1:] = _median_center_offset_row(
                    float(wt_lwb[g]), neg_lw[g], wv_b[g]
                )
            return base_out, true_valid, "log_w_base_exact"
        return base_out, true_valid, "zero_fallback_missing_w_true"

    return None, true_valid, "none"


def _sample_diagnose_bank_chunk(
    *,
    cfg: sv8.V8SearchConfig,
    mext: Any,
    sp: Any,
    mod: Any,
    b2_bias: float,
    sb_c: list[bytes],
    tok_c: np.ndarray,
    b1_c: np.ndarray | None,
    b2_c: np.ndarray | None,
    enc_c: Any | None,
    sc_true_ic_c: np.ndarray | None,
    seed_c: int,
    ctm: np.ndarray,
    sl_faces: np.ndarray,
    sb_sn: np.ndarray | None,
    sb_mk: np.ndarray | None,
    w_true_c: np.ndarray,
    phys_true_c: np.ndarray,
    wtv_c: np.ndarray,
    u4: np.ndarray,
    b2d_c: np.ndarray | None = None,
    shortlist_has_non_discard: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate `K_prop` bank `B`, score `B` & `X*` symmetrically, and produce Stage-0 post worlds."""
    g_cnt, k_w = len(sb_c), int(cfg.k_worlds)
    prop_mode = resolve_proposal_mode(cfg.proposal_mode, cfg.constructive_tenpai)
    resamp_mode = resolve_resampler(cfg.resampler, cfg.cube_compress)
    if prop_mode in ("joint_dfa_lpl", "defensive_mis") and float(cfg.safebayes_eta) > 0.0:
        raise ValueError(f"{prop_mode} requires --safebayes-eta 0.0 (ADR-V8-KILL-SAFEBAYES)")
    use_ic = mod.infonce_jit is not None and mod.infonce_params is not None and enc_c is not None
    use_cube = resamp_mode in ("box_split_cube", "rank_cube")
    use_rank_cube = resamp_mode == "rank_cube"
    use_sqmc_s0 = (not use_ic) and bool(cfg.sqmc_stage0)
    k_sample = (
        max(int(cfg.k_prop), k_w)
        if use_cube
        else (int(cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
    )
    eff_b2_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    b1_in = None if b1_c is None else np.ascontiguousarray(b1_c, dtype=np.float32)
    b2_in = None if b2_c is None else np.ascontiguousarray(b2_c, dtype=np.float32)
    genb_c = rt.extract_genbutsu_np(tok_c)
    ic_offset_mode = (
        rt.resolve_infonce_score_offset_mode(getattr(mod, "infonce_meta", None)) if use_ic else ""
    )

    seq_lw_bank: np.ndarray | None = None
    seq_lw_true: np.ndarray | None = None
    vt_score = np.asarray(wtv_c).reshape(g_cnt) > 0
    mis_meta: dict[str, np.ndarray] | None = None
    if prop_mode == "defensive_mis":
        lpl = load_lpl_calibration_cached(cfg.lpl_calib_json)
        sw = _sample_defensive_mis_with_truth(
            mext,
            sp,
            sb_c,
            b1_in,
            b2_in,
            sl_faces,
            k_sample=k_sample,
            seed=seed_c,
            genbutsu_3x34=genb_c,
            b2_logit_bias=b2_bias,
            b2_is_nwm=eff_b2_nwm,
            lpl=lpl,
            w_true_c=w_true_c,
        )
        wv_mis = np.asarray(sw["world_valid"], dtype=np.uint8)
        lw_mis = np.asarray(sw["log_w_mis_f64"], dtype=np.float64)
        lw_base = np.asarray(sw["log_w_base_f64"], dtype=np.float64)
        bid = np.asarray(sw["branch_id_u8"], dtype=np.uint8)
        p_e = np.asarray(sw["p_e_f64"], dtype=np.float64)
        p_v = np.asarray(sw["p_v_f64"], dtype=np.float64)
        t_seat = np.asarray(sw["target_seat_i32"], dtype=np.int32)
        eff_gm = (
            np.asarray(sw["eff_g_mask_u64"], dtype=np.uint64) if "eff_g_mask_u64" in sw else None
        )
        if "lam_f64" in sw:
            lam_a = np.asarray(sw["lam_f64"], dtype=np.float64)
        else:
            k_eff_m = np.stack(
                [np.sum(bid == 0, axis=1), np.sum(bid == 1, axis=1), np.sum(bid == 2, axis=1)],
                axis=-1,
            ).astype(np.float64)
            lam_a = k_eff_m / np.maximum(np.sum(k_eff_m, axis=-1, keepdims=True), 1.0)
        wt_lwm = (
            np.asarray(sw["w_true_log_w_mis_f64"], dtype=np.float64)
            if "w_true_log_w_mis_f64" in sw
            else None
        )
        wt_lwb = (
            np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64)
            if "w_true_log_w_base_f64" in sw
            else None
        )
        wt_val_cpp = (
            (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8) > 0)
            if "w_true_valid_u8" in sw
            else None
        )
        in_e_t, in_v_t = _decode_defensive_mis_true_events(
            phys_true_c,
            genb_c,
            sl_faces,
            t_seat,
            eff_g_mask_u64=eff_gm,
            wt_lw_base=wt_lwb,
            wt_lw_mis=wt_lwm,
            wt_valid=wt_val_cpp,
            lam_f64=lam_a,
            p_e_f64=p_e,
            p_v_f64=p_v,
        )
        mis_meta = {
            "branch_id_u8": bid,
            "p_e_f64": p_e,
            "p_v_f64": p_v,
            "in_e_true": in_e_t,
            "in_v_true": in_v_t,
        }
        if use_ic and ic_offset_mode == "ratio_only":
            with np.errstate(invalid="ignore"):
                seq_lw_bank = np.where(wv_mis > 0, lw_mis - lw_base, 0.0)
            if wt_lwm is not None and wt_lwb is not None:
                seq_lw_true = wt_lwm - wt_lwb
                if wt_val_cpp is not None:
                    vt_score = vt_score & wt_val_cpp
            else:
                ratio_t = (
                    lam_a[:, 0]
                    + np.where(
                        in_e_t & (lam_a[:, 1] > 0.0) & (p_e > 0.0),
                        lam_a[:, 1] / np.maximum(p_e, 1.0e-300),
                        0.0,
                    )
                    + np.where(
                        in_v_t & (lam_a[:, 2] > 0.0) & (p_v > 0.0),
                        lam_a[:, 2] / np.maximum(p_v, 1.0e-300),
                        0.0,
                    )
                )
                seq_lw_true = -np.log(np.maximum(ratio_t, 1.0e-300))
        else:
            seq_lw_bank = lw_mis
            if wt_lwm is not None:
                seq_lw_true = wt_lwm
                if wt_val_cpp is not None:
                    vt_score = vt_score & wt_val_cpp
            else:
                seq_lw_true = np.full((g_cnt,), np.nan, dtype=np.float64)
                vt_score = np.zeros((g_cnt,), dtype=bool)
    elif prop_mode == "joint_dfa_lpl":
        jdfa_mode = str(cfg.joint_dfa_mode).strip().lower()
        lpl = load_lpl_calibration_cached(cfg.lpl_calib_json)
        if jdfa_mode == "scarcity_seq" and not (use_ic and ic_offset_mode == "ratio_only"):
            beta_bag = (
                None
                if lpl.beta_bag_34 is None
                else np.ascontiguousarray(lpl.beta_bag_34, dtype=np.float64)
            )
            beta_ten = (
                None
                if lpl.beta_tenpai_34 is None
                else np.ascontiguousarray(lpl.beta_tenpai_34, dtype=np.float64)
            )
            j_kw: dict[str, Any] = {
                "K": k_sample,
                "seed": int(seed_c),
                "genbutsu_3x34": np.ascontiguousarray(genb_c, dtype=np.uint8),
                "b2_logit_bias": 0.0 if eff_b2_nwm else float(b2_bias),
                "b2_is_nwm": bool(eff_b2_nwm),
                "alpha_bag": float(lpl.alpha_bag),
                "alpha_tenpai": float(lpl.alpha_tenpai),
                "beta_bag_34": beta_bag,
                "beta_tenpai_34": beta_ten,
                "mode": jdfa_mode,
                "burn_in": 8,
                "n_chains": 16,
                "delta": 0.25,
                "non_riichi_genbutsu": True,
                "w_true_u8": np.ascontiguousarray(w_true_c, dtype=np.uint8),
            }
            try:
                sw = dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_in, b2_in, **j_kw))
            except TypeError:
                j_kw.pop("w_true_u8", None)
                sw = dict(mext.sample_joint_dfa_worlds_batch(sp, sb_c, b1_in, b2_in, **j_kw))
            seq_lw_bank = np.asarray(sw["log_weight_f64"], dtype=np.float64)
            if "w_true_log_w_base_f64" in sw:
                seq_lw_true = np.asarray(sw["w_true_log_w_base_f64"], dtype=np.float64)
                if "w_true_valid_u8" in sw:
                    vt_score = vt_score & (np.asarray(sw["w_true_valid_u8"], dtype=np.uint8) > 0)
            else:
                seq_lw_true = np.full((g_cnt,), np.nan, dtype=np.float64)
                vt_score = np.zeros((g_cnt,), dtype=bool)
        else:
            sw = sample_joint_dfa_lpl_worlds(
                mext,
                sp,
                sb_c,
                b1_in,
                b2_in,
                k_sample=k_sample,
                seed=seed_c,
                genbutsu_3x34=genb_c,
                b2_logit_bias=0.0 if eff_b2_nwm else b2_bias,
                b2_is_nwm=eff_b2_nwm,
                lpl=lpl,
                mode=jdfa_mode,
            )
    else:
        sw_kw: dict[str, Any] = {
            "K": k_sample,
            "seed": seed_c,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": genb_c,
            "b2_logit_bias": 0.0 if eff_b2_nwm else b2_bias,
        }
        if prop_mode == "constructive":
            sw_kw["constructive_tenpai"] = True
        if eff_b2_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(sp, sb_c, b1_in, b2_in, **sw_kw)

    w_raw = np.ascontiguousarray(sw["worlds_4x37"], dtype=np.uint8)
    wv_raw = np.ascontiguousarray(sw["world_valid"], dtype=np.uint8)
    phys_raw = np.ascontiguousarray(
        mext.compute_world_physics_batch(sp, sb_c, w_raw, wv_raw, True), dtype=np.uint32
    )

    sb_eta = float(cfg.safebayes_eta)
    sb_res: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None
    sb_true_ll: np.ndarray | None = None
    sb_true_post: np.ndarray | None = None
    if sb_eta > 0.0 and sb_sn is not None and sb_mk is not None and bool(np.any(sb_mk)):
        w_comb = np.ascontiguousarray(np.concatenate([w_true_c[:, None], w_raw], axis=1), np.uint8)
        wv_comb = np.ascontiguousarray(
            np.concatenate([wtv_c[:, None].astype(np.uint8), wv_raw], axis=1), np.uint8
        )
        ll_all, hrm_all, post_all, inv_c = rt.score_safebayes_riichi_batched(
            mext=mext,
            sp=sp,
            sb_list=sb_c,
            snaps_bytes=sb_sn,
            worlds_4x37=w_comb,
            world_valid=wv_comb,
            seed=seed_c,
            root_actor_fn=rt.make_sb_actor_wrapper(mod),
            hero_buckets=_HERO_BUCKETS,
            sharding=mod.sharding,
            eps=float(cfg.safebayes_eps),
        )
        sb_true_ll = np.asarray(ll_all[:, 0], dtype=np.float64)
        sb_true_post = np.asarray(post_all[:, 0], dtype=np.float64)
        sb_res = (ll_all[:, 1:], hrm_all, post_all[:, 1:], inv_c)

    if use_ic:
        phys_ic = phys_raw if mod.infonce_use_physics else None
        sc_bank = rt.score_worlds_infonce_batched(
            mod.infonce_jit,
            mod.infonce_params,
            enc_c,
            w_raw,
            phys_ic,
            use_physics=mod.infonce_use_physics,
            sharding=mod.sharding,
        )
        if sc_true_ic_c is None:
            phys_t_ic = (
                np.ascontiguousarray(phys_true_c[:, None], dtype=np.uint32)
                if mod.infonce_use_physics
                else None
            )
            sc_true_ic_c = rt.score_worlds_infonce_batched(
                mod.infonce_jit,
                mod.infonce_params,
                enc_c,
                np.ascontiguousarray(w_true_c[:, None], dtype=np.uint8),
                phys_t_ic,
                use_physics=mod.infonce_use_physics,
                sharding=mod.sharding,
            )[:, 0]
        inv_t = 1.0 / max(float(cfg.infonce_temp), 1.0e-6)
        lw_bank = np.asarray(sc_bank, dtype=np.float64) * inv_t
        lw_true = np.asarray(sc_true_ic_c, dtype=np.float64) * inv_t
        if seq_lw_bank is not None and seq_lw_true is not None:
            lw_bank = np.where(wv_raw > 0, lw_bank + seq_lw_bank, -np.inf)
            lw_true = lw_true + seq_lw_true
        if sb_res is not None and bool(np.any(sb_res[1])):
            assert sb_true_ll is not None
            lw_bank, _, sb_eta_eff, _ = rt.safebayes_temper_weights_np(
                lw_bank,
                sb_res[0],
                wv_raw,
                sb_res[1],
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w,
            )
            lw_true = np.where(sb_res[1] > 0, lw_true + sb_eta_eff * sb_true_ll, lw_true)
    elif prop_mode == "defensive_mis":
        assert seq_lw_bank is not None and seq_lw_true is not None
        lw_bank = seq_lw_bank
        lw_true = seq_lw_true
    elif prop_mode == "joint_dfa_lpl":
        lw_bank = (
            seq_lw_bank
            if seq_lw_bank is not None
            else np.zeros((g_cnt, k_sample), dtype=np.float64)
        )
        lw_true = seq_lw_true if seq_lw_true is not None else np.zeros((g_cnt,), dtype=np.float64)
    else:
        ll = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)
        lw_bank = ll
        lw_true = np.zeros((g_cnt,), dtype=np.float64)
        if sb_res is not None and bool(np.any(sb_res[1])):
            assert sb_true_ll is not None and sb_true_post is not None
            hrm = sb_res[1]
            hrm_b = hrm > 0
            post_f64 = np.asarray(sb_res[2], dtype=np.float64)
            base_ll = np.where(hrm_b[:, None], post_f64, ll)
            pre_tR_pen = np.minimum(0.0, np.where(hrm_b[:, None], ll - post_f64, 0.0))
            lw_bank, _, sb_eta_eff, _ = rt.safebayes_temper_weights_np(
                base_ll,
                sb_res[0],
                wv_raw,
                hrm,
                sb_eta,
                float(cfg.safebayes_ess_floor),
                target_k_worlds=k_w if (use_sqmc_s0 or use_cube) else 0,
                pre_tR_pen=pre_tR_pen,
            )
            lw_true = np.where(hrm_b, sb_true_post + sb_eta_eff * sb_true_ll, lw_true)

    dep_g = rt.parse_dep_phys_gamma(cfg.dep_phys_gamma)
    if len(dep_g) == 6 and any(x != 0.0 for x in dep_g):
        lw_before_dep = lw_bank
        lw_bank = rt.apply_dep_phys_residual_np(
            lw_before_dep, wv_raw, phys_raw, tok_c, dep_g, cand_tile_mask=ctm
        )
        g_arr = np.asarray(dep_g, dtype=np.float64)
        d_bank = np.clip(
            rt.extract_dep_phys_6d_np(phys_raw, tok_c, cand_tile_mask=ctm).astype(np.float64)
            @ g_arr,
            -1.5,
            1.5,
        )
        d_true = np.clip(
            rt.extract_dep_phys_6d_np(phys_true_c[:, None], tok_c, cand_tile_mask=ctm)[:, 0].astype(
                np.float64
            )
            @ g_arr,
            -1.5,
            1.5,
        )
        c_star = _recover_dep_phys_scale_np(lw_before_dep, lw_bank, wv_raw, d_bank)
        lw_true = lw_true + c_star * d_true

    bep_tau = float(getattr(cfg, "bernoulli_ep_tau", 0.0))
    if bep_tau > 0.0:
        bep_ten = bool(getattr(cfg, "bernoulli_ep_include_tenpai", False))
        lw_bank, true_tilt = rt.apply_bernoulli_ep_np(
            lw_bank,
            wv_raw,
            phys_raw,
            b2d_c,
            sl_faces,
            tau=bep_tau,
            eta_ess=float(getattr(cfg, "bernoulli_ep_eta", 0.70)),
            temp=1.0,
            phys_true_u32=phys_true_c,
            include_tenpai=bep_ten,
            b2_tenpai_h=b2_c if bep_ten else None,
            b2_logit_bias=0.0 if eff_b2_nwm else float(b2_bias),
            b2_is_nwm=eff_b2_nwm,
        )
        lw_true = lw_true + true_tilt

    # Derive Stage-0 post-resample/compressed worlds from the exact same K_prop bank B.
    if use_cube:
        w_post, wv_post, wt_post, _ = rt.cube_compress_two_stage_packed_np(
            w_raw,
            wv_raw,
            lw_bank,
            phys_raw,
            tok_c,
            k_w,
            seed_c,
            temp=1.0,
            shortlist_tile_faces=sl_faces,
            cand_tile_mask=ctm,
            shortlist_has_non_discard=shortlist_has_non_discard,
            rank_cap_mode=use_rank_cube,
            use_action_diff_features=use_rank_cube,
            payoff=u4,
        )
    elif use_ic or use_sqmc_s0:
        threat_keys = rt.compute_world_threat_keys_np(
            w_raw,
            tok_c,
            phys=phys_raw if (use_ic and mod.infonce_use_physics) else None,
            cand_tile_mask=ctm,
        )
        w_post, wv_post, _ = rt.infonce_systematic_resample_np(
            w_raw,
            wv_raw,
            lw_bank,
            k_w,
            1.0,
            seed_c ^ 0xA0761D6478BD642F,
            sort_keys=threat_keys,
        )
        wt_post = wv_post.astype(np.float64)
    else:
        w_post, wv_post = w_raw, wv_raw
        vb = (wv_raw > 0) & np.isfinite(lw_bank)
        mx = np.max(np.where(vb, lw_bank, -1.0e30), axis=-1, keepdims=True)
        wt_post = np.where(
            vb, np.exp(np.clip(np.where(vb, lw_bank - mx, -700.0), -700.0, 0.0)), 0.0
        )

    return {
        "worlds_post": w_post,
        "wv_post": wv_post,
        "weights_post": wt_post,
        "phys_bank": phys_raw,
        "wv_bank": wv_raw,
        "scores_bank": lw_bank,
        "score_true": lw_true,
        "valid_true_score": vt_score,
        "mis_meta": mis_meta,
    }


def run_diagnose_gap(args: argparse.Namespace) -> dict[str, Any]:
    """Belief gap attribution: Stage-0 zero-rollout settlement/reversal + optional Stage-1 ladder."""
    seed = validate_blind_fork_seed(args.seed)
    k_eval = int(args.k_eval)
    if k_eval < 1:
        raise ValueError(f"--k-eval must be >= 1, got {k_eval}")
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    meta = json.loads(str(bank["meta_json"])) if "meta_json" in bank else {}
    sb_all = [row.tobytes() for row in bank["state_bytes"]]
    wv, vgrp_path = int(args.wire_version), rt.resolve_vgrp_ckpt_path(args.vgrp_ckpt)
    cfg_over = _load_config_override(args.config)
    _validate_cfg_override_keys(cfg_over)
    base_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        "__offline__",
        args.tables_dir,
        args.rollout_ckpts,
        str(vgrp_path),
        wire_version=wv,
        seed=seed,
        max_rollout_ply=int(args.max_rollout_ply),
        proposal_mode=str(getattr(args, "proposal_mode", "")),
        resampler=str(getattr(args, "resampler", "")),
        lpl_calib_json=str(getattr(args, "lpl_calib_json", "")),
        joint_dfa_mode=str(getattr(args, "joint_dfa_mode", "scarcity_imh")),
        bernoulli_ep_tau=float(getattr(args, "bernoulli_ep_tau", 0.0)),
        bernoulli_ep_eta=float(getattr(args, "bernoulli_ep_eta", 0.70)),
        bernoulli_ep_include_tenpai=bool(getattr(args, "bernoulli_ep_include_tenpai", False)),
        num_threads=int(args.num_threads),
    )
    cfg = replace(
        base_cfg,
        **{k: cfg_over[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cfg_over},
    )
    rt.validate_v8_config(cfg, sv8._VALID_OPP_TYPES, allow_zero_k=False)
    pf_base = cfg.portfolio_paths()
    eval_pf = resolve_eval_rollout_portfolio(
        args.cand_ckpt, getattr(args, "eval_rollout_ckpts", "")
    )
    k_max = max(int(cfg.k_worlds), k_eval, 16)
    mod = rt.load_tpu_search_models(
        mext=mext,
        cand_ckpt=cfg.cand_ckpt,
        portfolio_paths=pf_base,
        wire_v=wv,
        k_worlds=k_max,
        shortlist_m=int(cfg.shortlist_m),
        oracle_belief=False,
        infonce_ckpt=cfg.infonce_ckpt,
    )
    _validate_bank_wire_compat(bank, mod, label="hero")
    run_tele = bool(args.run_telescopic)
    mod_eval = mod
    if run_tele:
        eval_norm = (
            str(Path(args.cand_ckpt).resolve()),
            tuple(str(Path(p).resolve()) for p in eval_pf),
        )
        base_norm = (
            str(Path(cfg.cand_ckpt).resolve()),
            tuple(str(Path(p).resolve()) for p in pf_base),
        )
        if eval_norm != base_norm:
            mod_eval = rt.load_tpu_search_models(
                mext=mext,
                cand_ckpt=str(args.cand_ckpt),
                portfolio_paths=eval_pf,
                wire_v=wv,
                k_worlds=k_max,
                shortlist_m=int(cfg.shortlist_m),
                oracle_belief=True,
                infonce_ckpt="",
            )
    sp = rt.create_belief_search_pool(
        mext,
        args.tables_dir,
        batch_size=max(mod.wave_cap, mod_eval.wave_cap),
        num_threads=int(args.num_threads),
        wire_version=wv,
        num_slots=6 if run_tele else 1,
    )
    sp.load_vgrp(str(vgrp_path))
    u_mode_diag: Any = getattr(cfg, "utility_mode", "arena") or "arena"
    u4 = np.asarray(payoff_vector(u_mode_diag), dtype=np.float32)

    actor_out = _run_root_actor_batched(
        mod, bank, None, want_encoded=(mod.infonce_jit is not None), want_b2_danger=True
    )
    tok, db, lc = bank["tok_pub"], bank["desc_bk"], bank["legal_counts"]
    n_roots = int(tok.shape[0])
    wtv_all = bank["w_true_valid"] if "w_true_valid" in bank else np.ones(n_roots, dtype=np.uint8)
    is_thr_all = (
        bank["is_threat"].astype(bool)
        if "is_threat" in bank
        else rt.detect_threat_turns_np(tok, db, lc)[0]
    )
    eff_lg, _, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
        actor_out["action_logits"],
        db,
        lc,
        tok,
        agari_certified=cfg.agari_certified,
        collapse_red5_dominated=cfg.collapse_red5_dominated,
    )
    zr_all = (
        rt.extract_zero_risk_np(tok)
        if (cfg.inject_safe_shortlist or cfg.stratify_defensive)
        else None
    )
    b2d_all = actor_out.get("b2_danger_probs")
    all_sl, all_cands, _, _ = rt.select_hard_turn_shortlists_np(
        eff_lg,
        db,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=0.0,
        shortlist_m=cfg.shortlist_m,
        min_prior=cfg.min_prior,
        threat_margin_thr=-1.0,
        inject_safe_shortlist=cfg.inject_safe_shortlist,
        stratify_defensive=cfg.stratify_defensive,
        zero_risk_3x34=zr_all,
        b2_danger_3x34=b2d_all if cfg.inject_safe_shortlist else None,
    )
    hard_sl_set = set(
        rt.select_hard_turn_shortlists_np(
            eff_lg,
            db,
            lc,
            tok,
            has_ct,
            eff_cnt,
            margin_thr=cfg.margin_thr,
            shortlist_m=cfg.shortlist_m,
            min_prior=cfg.min_prior,
            threat_margin_thr=cfg.threat_margin_thr,
            inject_safe_shortlist=cfg.inject_safe_shortlist,
            stratify_defensive=cfg.stratify_defensive,
            zero_risk_3x34=zr_all,
            b2_danger_3x34=b2d_all if cfg.inject_safe_shortlist else None,
        )[0]
    )

    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    seb_lam = float(cfg_over.get("seb_lam", 0.0))
    seb_ef = float(cfg_over.get("seb_ess_floor", 0.25))
    sl_idx = np.asarray(all_sl, dtype=np.int32)
    sc_true_ic_all: np.ndarray | None = None
    if (
        sl_idx.size > 0
        and mod.infonce_jit is not None
        and mod.infonce_params is not None
        and "encoded" in actor_out
    ):
        pt_all_sl = (
            np.ascontiguousarray(bank["phys_true"][sl_idx, None], dtype=np.uint32)
            if mod.infonce_use_physics
            else None
        )
        sc_true_ic_all = rt.score_worlds_infonce_batched(
            mod.infonce_jit,
            mod.infonce_params,
            np.ascontiguousarray(actor_out["encoded"][sl_idx]),
            np.ascontiguousarray(bank["w_true"][sl_idx, None], dtype=np.uint8),
            pt_all_sl,
            use_physics=mod.infonce_use_physics,
            sharding=mod.sharding,
        )[:, 0]

    pt_p, spt_p, dut_p, dut_r5_p = [], [], [], []
    pw_p, spw_p, duw_p, duw_r5_p = [], [], [], []
    mb_pb_p, mb_wv_p, mb_sb_p, mb_st_p, mb_vt_p = [], [], [], [], []
    mb_bid_p, mb_pe_p, mb_pv_p, mb_ine_p, mb_inv_p = [], [], [], [], []
    for ch_i, off in enumerate(range(0, len(all_sl), _SEARCH_CHUNK)):
        sl = np.asarray(all_sl[off : off + _SEARCH_CHUNK], np.int32)
        cands_c = all_cands[off : off + _SEARCH_CHUNK]
        sb_c = [sb_all[int(i)] for i in sl.tolist()]
        b1_c = actor_out["b1_probs"][sl] if "b1_probs" in actor_out else None
        b2_c = actor_out["b2_wait_probs"][sl] if "b2_wait_probs" in actor_out else None
        b2d_c = actor_out["b2_danger_probs"][sl] if "b2_danger_probs" in actor_out else None
        enc_c = None
        if mod.infonce_jit is not None and "encoded" in actor_out:
            enc_c = np.ascontiguousarray(actor_out["encoded"][sl])
        seed_c = (int(cfg.seed) ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        sb_sn = bank["snaps_bytes"][sl] if cfg.safebayes_eta > 0.0 else None
        sb_mk = bank["snap_mask"][sl] if cfg.safebayes_eta > 0.0 else None
        ctm = rt.extract_top2_cand_tile_mask_np(db[sl], cands_c)
        sl_faces = rt.extract_shortlist_tile_faces_np(
            db[sl], cands_c, max_m=max(4, int(cfg.shortlist_m))
        )
        sl_has_non_discard = rt.extract_shortlist_has_non_discard_np(db[sl], cands_c)
        ch_res = _sample_diagnose_bank_chunk(
            cfg=cfg,
            mext=mext,
            sp=sp,
            mod=mod,
            b2_bias=b2_bias,
            sb_c=sb_c,
            tok_c=tok[sl],
            b1_c=b1_c,
            b2_c=b2_c,
            enc_c=enc_c,
            sc_true_ic_c=None if sc_true_ic_all is None else sc_true_ic_all[off : off + sl.size],
            seed_c=seed_c,
            ctm=ctm,
            sl_faces=sl_faces,
            sb_sn=sb_sn,
            sb_mk=sb_mk,
            w_true_c=bank["w_true"][sl],
            phys_true_c=bank["phys_true"][sl],
            wtv_c=wtv_all[sl],
            u4=u4,
            b2d_c=b2d_c,
            shortlist_has_non_discard=sl_has_non_discard
            if bool(np.any(sl_has_non_discard))
            else None,
        )
        worlds = ch_res["worlds_post"]
        wv = ch_res["wv_post"]
        weights = ch_res["weights_post"]
        mb_pb_p.append(ch_res["phys_bank"])
        mb_wv_p.append(ch_res["wv_bank"])
        mb_sb_p.append(ch_res["scores_bank"])
        mb_st_p.append(ch_res["score_true"])
        mb_vt_p.append(ch_res["valid_true_score"])
        if ch_res["mis_meta"] is not None:
            mm_c = ch_res["mis_meta"]
            mb_bid_p.append(mm_c["branch_id_u8"])
            mb_pe_p.append(mm_c["p_e_f64"])
            mb_pv_p.append(mm_c["p_v_f64"])
            mb_ine_p.append(mm_c["in_e_true"])
            mb_inv_p.append(mm_c["in_v_true"])

        if seb_lam > 0.0:
            if b2d_c is None:
                raise ValueError(
                    "SEB shortlist weighting (seb_lam > 0.0) requires calibrated b2_danger_probs."
                )
            phys_c = np.asarray(
                mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
            )
            weights = _apply_seb_shortlist_weights(
                phys_c, weights, b2d_c, db[sl], cands_c, seb_lam, seb_ef
            )
        inj_t = mext.inject_worlds_priv_extra_and_dealin_batch(
            sp,
            sb_c,
            np.ascontiguousarray(bank["w_true"][sl, None], dtype=np.uint8),
            np.ascontiguousarray(wtv_all[sl, None], dtype=np.uint8),
            seed=seed_c,
            payoff=u4,
            compute_dealin=True,
            compute_ron_util=True,
            encode_priv_extra=False,
        )
        pw_c, spw_c, duw_c, duw_r5_c = _compute_weighted_dealin_batch(
            mext, sp, sb_c, worlds, wv, weights, seed_c, u4
        )
        pt_p.append(np.asarray(inj_t["deal_in_prob"], dtype=np.float32))
        spt_p.append(np.asarray(inj_t["expected_ron_pts"], dtype=np.float32))
        dut_p.append(np.asarray(inj_t["ron_util_delta"], dtype=np.float32))
        dut_r5_p.append(np.asarray(inj_t["ron_util_delta_red5"], dtype=np.float32))
        pw_p.append(pw_c)
        spw_p.append(spw_c)
        duw_p.append(duw_c)
        duw_r5_p.append(duw_r5_c)

    stage0_all: dict[str, Any] = {}
    stage0_hard: dict[str, Any] = {}
    matched_bank_all: dict[str, Any] = {}
    matched_bank_hard: dict[str, Any] = {}
    if sl_idx.size > 0:
        pt_cat, spt_cat = np.concatenate(pt_p), np.concatenate(spt_p)
        dut_cat, dut_r5_cat = np.concatenate(dut_p), np.concatenate(dut_r5_p)
        pw_cat, spw_cat = np.concatenate(pw_p), np.concatenate(spw_p)
        duw_cat, duw_r5_cat = np.concatenate(duw_p), np.concatenate(duw_r5_p)
        b2d_sl = None if b2d_all is None else b2d_all[sl_idx]
        stage0_all = compute_stage0_settlement_and_reversal_metrics(
            p_true_34=pt_cat,
            s_pts_true_34=spt_cat,
            du_true_34=dut_cat,
            p_worlds_34=pw_cat,
            s_pts_worlds_34=spw_cat,
            du_worlds_34=duw_cat,
            desc_bk=db[sl_idx],
            cand_slots=all_cands,
            is_threat=is_thr_all[sl_idx],
            du_true_red5_3=dut_r5_cat,
            du_worlds_red5_3=duw_r5_cat,
            b2_danger_probs=b2d_sl,
            valid_true=wtv_all[sl_idx],
        )
        mb_pb = np.concatenate(mb_pb_p)
        mb_wv = np.concatenate(mb_wv_p)
        mb_sb = np.concatenate(mb_sb_p)
        mb_st = np.concatenate(mb_st_p)
        mb_vt = np.concatenate(mb_vt_p)
        mb_has_mis = len(mb_bid_p) == len(mb_pb_p)
        mb_bid = np.concatenate(mb_bid_p) if mb_has_mis else None
        mb_pe = np.concatenate(mb_pe_p) if mb_has_mis else None
        mb_pv = np.concatenate(mb_pv_p) if mb_has_mis else None
        mb_ine = np.concatenate(mb_ine_p) if mb_has_mis else None
        mb_inv = np.concatenate(mb_inv_p) if mb_has_mis else None
        mb_cids, mb_cl_by = _resolve_cv_group_ids(bank, sl_idx)
        mb_seed = (seed ^ 0x243F6A8885A308D3) & ((1 << 64) - 1)
        matched_bank_all = compute_matched_bank_calibration_decomp(
            phys_bank_u32=mb_pb,
            phys_true_u32=bank["phys_true"][sl_idx],
            scores_bank=mb_sb,
            score_true=mb_st,
            world_valid=mb_wv,
            desc_bk=db[sl_idx],
            cand_slots=all_cands,
            valid_true=mb_vt,
            branch_id_u8=mb_bid,
            p_e_f64=mb_pe,
            p_v_f64=mb_pv,
            in_e_true=mb_ine,
            in_v_true=mb_inv,
            tok_pub=tok[sl_idx],
            cluster_ids=mb_cids,
            seed=mb_seed,
        )
        matched_bank_all["clustered_by"] = mb_cl_by
        hard_loc = np.asarray([i for i, gi in enumerate(all_sl) if gi in hard_sl_set], np.int32)
        if hard_loc.size > 0:
            stage0_hard = compute_stage0_settlement_and_reversal_metrics(
                p_true_34=pt_cat[hard_loc],
                s_pts_true_34=spt_cat[hard_loc],
                du_true_34=dut_cat[hard_loc],
                p_worlds_34=pw_cat[hard_loc],
                s_pts_worlds_34=spw_cat[hard_loc],
                du_worlds_34=duw_cat[hard_loc],
                desc_bk=db[sl_idx[hard_loc]],
                cand_slots=[all_cands[int(i)] for i in hard_loc.tolist()],
                is_threat=is_thr_all[sl_idx[hard_loc]],
                du_true_red5_3=dut_r5_cat[hard_loc],
                du_worlds_red5_3=duw_r5_cat[hard_loc],
                b2_danger_probs=None if b2d_sl is None else b2d_sl[hard_loc],
                valid_true=wtv_all[sl_idx[hard_loc]],
            )
            matched_bank_hard = compute_matched_bank_calibration_decomp(
                phys_bank_u32=mb_pb[hard_loc],
                phys_true_u32=bank["phys_true"][sl_idx[hard_loc]],
                scores_bank=mb_sb[hard_loc],
                score_true=mb_st[hard_loc],
                world_valid=mb_wv[hard_loc],
                desc_bk=db[sl_idx[hard_loc]],
                cand_slots=[all_cands[int(i)] for i in hard_loc.tolist()],
                valid_true=mb_vt[hard_loc],
                branch_id_u8=None if mb_bid is None else mb_bid[hard_loc],
                p_e_f64=None if mb_pe is None else mb_pe[hard_loc],
                p_v_f64=None if mb_pv is None else mb_pv[hard_loc],
                in_e_true=None if mb_ine is None else mb_ine[hard_loc],
                in_v_true=None if mb_inv is None else mb_inv[hard_loc],
                tok_pub=tok[sl_idx[hard_loc]],
                cluster_ids=None if mb_cids is None else mb_cids[hard_loc],
                seed=mb_seed,
            )
            matched_bank_hard["clustered_by"] = mb_cl_by

    t_s0 = time.monotonic() - t0
    if stage0_all:
        p_st, v_st, rv = stage0_all["pts"], stage0_all["vgrp"], stage0_all["reversals"]
        print(
            f"[diagnose-gap Stage-0] n_pairs={int(p_st['n_pairs'])} t={t_s0:.1f}s "
            f"pts_RMSE={p_st['rmse_total']:.1f} (ron_brier={p_st['binary_ron_brier']:.5f}, "
            f"cond_sev_true={p_st['cond_sev_true']:.0f}, worlds={p_st['cond_sev_worlds']:.0f}, "
            f"bias={p_st['cond_sev_bias']:+.0f}, cov_gap={p_st['wait_value_cov_gap']:+.1f}) "
            f"vgrp_RMSE={v_st['rmse_total']:.4f} (cond_sev_bias={v_st['cond_sev_bias']:+.4f})",
            flush=True,
        )
        r_pw = rv["true_vgrp_vs_p_worlds"]
        r_b2 = rv.get("true_vgrp_vs_b2_danger", {})
        r_wv = rv["worlds_vgrp_vs_p_worlds"]
        print(
            f"  [reversals threat>=2 n={rv['n_threat_roots_ge2']}] "
            f"true_vgrp_vs_p_worlds={100 * r_pw['reversal_rate']:.2f}% "
            f"(nontriv={100 * r_pw['reversal_rate_nontrivial']:.1f}%, n={int(r_pw['n_nontrivial'])}) "
            f"vs_b2={100 * r_b2.get('reversal_rate', 0.0):.2f}% "
            f"worlds_vgrp_vs_p_worlds={100 * r_wv['reversal_rate']:.2f}%",
            flush=True,
        )
    if matched_bank_all and matched_bank_all.get("moments"):
        mb_m = matched_bank_all["moments"]
        lr_m, hv_m = mb_m["legal_ron"], mb_m["high_value_ron"]
        print(
            f"  [matched-bank B vs B^+ mode={matched_bank_all['mode']} "
            f"roots={matched_bank_all['n_roots_valid']}/{matched_bank_all['n_roots_total']} "
            f"K={matched_bank_all['k_bank']}] "
            f"legal_ron(tot={lr_m['total_err']:+.5f} = proto={lr_m['protocol_err']:+.5f} + "
            f"calib={lr_m['calib_err']:+.5f} +/- {lr_m['calib_se']:.5f}) "
            f"hv_ron(tot={hv_m['total_err']:+.5f} = proto={hv_m['protocol_err']:+.5f} + "
            f"calib={hv_m['calib_err']:+.5f} +/- {hv_m['calib_se']:.5f})",
            flush=True,
        )

    stage1_out: dict[str, Any] | None = None
    if run_tele:
        rungs: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        rungs["M0_base"] = _eval_config_on_bank(
            "M0_base", cfg_over, base_cfg, bank, sb_all, actor_out, mod, mext, sp, u4
        )
        for rk, mode_s in (
            ("M1_tenpai_non_rii", "tenpai_non_rii"),
            ("M2_lr_shortlist", "lr_shortlist"),
            ("M3_lr_shortlist_value", "lr_shortlist_value"),
        ):
            rungs[rk] = _eval_config_on_bank(
                rk,
                cfg_over,
                base_cfg,
                bank,
                sb_all,
                actor_out,
                mod,
                mext,
                sp,
                u4,
                semi_oracle_mode=mode_s,
            )
        oracle_over = {**cfg_over, "oracle_belief": True}
        rungs["M4_oracle"] = _eval_config_on_bank(
            "M4_oracle", oracle_over, base_cfg, bank, sb_all, actor_out, mod, mext, sp, u4
        )

        m_thr = float(meta.get("margin_thr", args.margin_thr))
        cids, margins = bank["match_cluster_id"], bank["margin"]
        opp_rii = (
            bank["opp_riichi"].astype(bool)
            if "opp_riichi" in bank
            else decode_world_physics_masks(bank["phys_true"])[3]
        )
        ht_weights, ht_stratum_w = extract_bank_ht_weights(bank, meta, m_thr)
        steps_spec = (
            ("Delta_c_tenpai_non_rii", "M0_base", "M1_tenpai_non_rii"),
            ("Delta_a_lr_shortlist", "M1_tenpai_non_rii", "M2_lr_shortlist"),
            ("Delta_b_lr_shortlist_value", "M2_lr_shortlist", "M3_lr_shortlist_value"),
            ("Delta_d_residual_oracle", "M3_lr_shortlist_value", "M4_oracle"),
            ("Delta_total_base_to_oracle", "M0_base", "M4_oracle"),
        )
        ladder: dict[str, Any] = {}
        hreal_return_cache: dict[tuple[int, int], np.ndarray] = {}
        for step_nm, k_from, k_to in steps_spec:
            d_step, dm_step = grade_paired_disagreements_symmetric(
                rungs[k_from][0],
                rungs[k_to][0],
                wtv_all,
                lambda di, rca: _run_hreal_eval_pairs(
                    base_cfg,
                    mext,
                    sp,
                    mod_eval,
                    u4,
                    bank,
                    sb_all,
                    k_eval,
                    seed,
                    di,
                    rca,
                    return_cache=hreal_return_cache,
                ),
            )
            bm_sp = compute_compare_stratum_splits(
                d_step, cids, margins, opp_rii, is_thr_all, wtv_all, dm_step, m_thr
            )
            ht_sp = (
                compute_compare_stratum_splits(
                    d_step,
                    cids,
                    margins,
                    opp_rii,
                    is_thr_all,
                    wtv_all,
                    dm_step,
                    m_thr,
                    weights=ht_weights,
                )
                if ht_weights is not None
                else None
            )
            ladder[step_nm] = {
                "from": k_from,
                "to": k_to,
                "bank_mixture": bm_sp,
                "ht_deployment": ht_sp,
            }
            st_a = bm_sp["all"]
            print(
                f"[diagnose-gap Stage-1] {step_nm:26s} delta={st_a['paired_decision_utility_delta']:+.3f} "
                f"+/- {st_a['paired_decision_utility_se']:.3f} (z={st_a['z_score']:+.2f}, "
                f"dis={int(st_a['n_disagree'])}/{int(st_a['n_total'])})",
                flush=True,
            )
        step_keys = (
            "Delta_c_tenpai_non_rii",
            "Delta_a_lr_shortlist",
            "Delta_b_lr_shortlist_value",
            "Delta_d_residual_oracle",
        )
        tele_sum_bm = sum(
            ladder[sk]["bank_mixture"]["all"]["paired_decision_utility_delta"] for sk in step_keys
        )
        tele_tot_bm = ladder["Delta_total_base_to_oracle"]["bank_mixture"]["all"][
            "paired_decision_utility_delta"
        ]
        stage1_out = {
            "eval_rollout_portfolio": list(eval_pf),
            "k_eval": k_eval,
            "ht_stratum_weights": ht_stratum_w,
            "telescopic_sum_bank_mixture_all": tele_sum_bm,
            "telescopic_err_bank_mixture_all": abs(tele_sum_bm - tele_tot_bm),
            "hreal_cache_size": len(hreal_return_cache),
            "rungs": {k: v[1] for k, v in rungs.items()},
            "ladder": ladder,
        }

    summary = {
        "bank": str(args.bank),
        "config": cfg_over,
        "elapsed_s": time.monotonic() - t0,
        "stage0_elapsed_s": t_s0,
        "stage0_all": stage0_all,
        "stage0_hard_gate": stage0_hard,
        "matched_bank_decomp": matched_bank_all,
        "matched_bank_decomp_hard_gate": matched_bank_hard,
        "stage1_telescopic": stage1_out,
    }
    if args.json_out:
        atomic_write_json(args.json_out, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `collect`, `compare`, `calibrate-sb`, and `diagnose-gap`."""
    ap = argparse.ArgumentParser(
        description="Hydra3 v8 Offline Blind-Fork Evaluator & Calibration."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_col, p_cmp, p_cal, p_gap = (
        sub.add_parser("collect"),
        sub.add_parser("compare"),
        sub.add_parser("calibrate-sb"),
        sub.add_parser("diagnose-gap"),
    )
    for p in (p_col, p_cmp, p_cal, p_gap):
        p.add_argument("--cand-ckpt", required=True)
        p.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
        p.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
        p.add_argument("--num-threads", type=int, default=16)

    p_col.add_argument("--opp-type", default="mortal0308", choices=_VALID_OPP_TYPES)
    p_col.add_argument("--opp-ckpt", required=True)
    p_col.add_argument("--out", required=True)
    p_col.add_argument("--games", type=int, default=256)
    p_col.add_argument("--cohort-batch", type=int, default=256)
    p_col.add_argument("--num-roots", type=int, default=2048)
    p_col.add_argument("--inside-frac", type=float, default=0.625)
    p_col.add_argument("--margin-thr", type=float, default=2.0)
    p_col.add_argument("--seed", type=int, default=95000)

    p_cmp.add_argument("--bank", required=True)
    p_cmp.add_argument("--config-a", default="{}")
    p_cmp.add_argument("--config-b", default="{}")
    p_cmp.add_argument("--rollout-ckpts", default="")
    p_cmp.add_argument(
        "--eval-rollout-ckpts",
        default="",
        help="Arm-independent rollout portfolio for H_real grading (defaults to --cand-ckpt).",
    )
    p_cmp.add_argument("--vgrp-ckpt", default="")
    p_cmp.add_argument("--k-eval", type=int, default=16)
    p_cmp.add_argument("--eval-seed", type=int, default=99001)
    p_cmp.add_argument("--margin-thr", type=float, default=2.0)
    p_cmp.add_argument("--max-rollout-ply", type=int, default=256)
    p_cmp.add_argument("--json-out", default="")

    for p in (p_cmp, p_cal, p_gap):
        p.add_argument("--proposal-mode", default="", choices=VALID_PROPOSAL_MODES)
        p.add_argument("--resampler", default="", choices=VALID_RESAMPLERS)
        p.add_argument("--lpl-calib-json", default="")
        p.add_argument("--joint-dfa-mode", default="scarcity_imh", choices=VALID_JOINT_DFA_MODES)

    for p in (p_cmp, p_gap):
        p.add_argument("--bernoulli-ep-tau", type=float, default=0.0)
        p.add_argument("--bernoulli-ep-eta", type=float, default=0.70)
        p.add_argument(
            "--bernoulli-ep-include-tenpai",
            action=argparse.BooleanOptionalAction,
            default=False,
        )

    p_cal.add_argument("--bank", required=True)
    p_cal.add_argument("--infonce-ckpt", required=True)
    p_cal.add_argument("--k-prop", type=int, default=192)
    p_cal.add_argument(
        "--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False
    )
    p_cal.add_argument("--safebayes-eta", type=float, default=None)
    p_cal.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    p_cal.add_argument("--seed", type=int, default=95001)
    p_cal.add_argument("--json-out", default="")

    p_gap.add_argument("--bank", required=True)
    p_gap.add_argument("--config", default="{}")
    p_gap.add_argument("--rollout-ckpts", default="")
    p_gap.add_argument(
        "--eval-rollout-ckpts",
        default="",
        help="Arm-independent rollout portfolio for Stage-1 H_real grading (defaults to --cand-ckpt).",
    )
    p_gap.add_argument("--vgrp-ckpt", default="")
    p_gap.add_argument("--k-eval", type=int, default=16)
    p_gap.add_argument("--seed", type=int, default=95002)
    p_gap.add_argument("--margin-thr", type=float, default=2.0)
    p_gap.add_argument("--max-rollout-ply", type=int, default=256)
    p_gap.add_argument("--run-telescopic", action=argparse.BooleanOptionalAction, default=False)
    p_gap.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    {
        "collect": run_collect,
        "compare": run_compare,
        "calibrate-sb": run_calibrate_sb,
        "diagnose-gap": run_diagnose_gap,
    }[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
