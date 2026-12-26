"""Offline Blind-Fork Decision Evaluator and InfoNCE/SafeBayes Calibration Diagnostic.

Pure-CPU statistical primitives, Soft Entropy Balancing, and TPU v6e-1 subcommands
(`collect`, `compare`, `calibrate-sb`) requiring zero C++ edits.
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

FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset({81000, 91000})
_VALID_OPP_TYPES: tuple[str, ...] = ("mortal0308", "epsilon760", "hydra711", "v71", "v72")
_DISC_KINDS: tuple[int, ...] = (rt.KIND_DISCARD, rt.KIND_TSUMOGIRI, rt.KIND_RIICHI_DISCARD)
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


def fit_infonce_safebayes_calibration(
    s_nce: np.ndarray, log_l_sb: np.ndarray, dup_mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Fit exact 2-param convex `(alpha, beta)` via damped Newton (20 iters, 2x2 Hessian)."""
    s, ll = np.asarray(s_nce, np.float64), np.asarray(log_l_sb, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] arrays, got {s.shape} and {ll.shape}")
    k_tot = int(s.shape[1])
    dm: np.ndarray | None = None
    if dup_mask is not None:
        dm = np.asarray(dup_mask, dtype=bool)
        if dm.shape != s.shape:
            raise ValueError(f"dup_mask shape {dm.shape} != {s.shape}")
    good_rows = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0])
    s, ll = s[good_rows], ll[good_rows]
    if dm is not None:
        dm = dm[good_rows]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {"alpha_star": 0.0, "beta_star": 0.0, "grad_norm": 0.0, "n_roots": 0, "configs": {}}
    masked = (~np.isfinite(s)) | (~np.isfinite(ll))
    if dm is not None:
        masked = masked | dm
    masked[:, 0] = False
    sc = np.where(masked, 0.0, np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0))
    lc = np.where(masked, 0.0, np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=0.0))
    neg_ok = ~masked[:, 1:]
    n_val_r = np.maximum(np.sum(~masked, axis=1), 1).astype(np.float64)
    sk = ("alpha", "beta", "nll", "top1", "top5", "top16", "mean_rank", "ess", "ess_frac")

    def _eval(a: float, b: float) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
        z = np.where(masked, -1.0e30, a * sc + b * lc)
        mx = np.max(z, axis=1, keepdims=True)
        ex = np.where(masked, 0.0, np.exp(np.maximum(z - mx, -700.0)))
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        p = ex / se
        nll = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z[:, 0]))
        ms, ml = np.sum(p * sc, axis=1), np.sum(p * lc, axis=1)
        grad = np.array([float(np.mean(ms - sc[:, 0])), float(np.mean(ml - lc[:, 0]))])
        ds, dl = sc - ms[:, None], lc - ml[:, None]
        h00 = float(np.mean(np.sum(p * ds * ds, axis=1)))
        h01 = float(np.mean(np.sum(p * ds * dl, axis=1)))
        h11 = float(np.mean(np.sum(p * dl * dl, axis=1)))
        z0, zn = z[:, :1], z[:, 1:]
        rk = 1.0 + np.sum(neg_ok & (zn > z0), 1) + 0.5 * np.sum(neg_ok & (zn == z0), 1)
        ess_r = 1.0 / np.maximum(np.sum(p * p, axis=1), 1.0e-30)
        v1 = (float(a), float(b), nll, float(np.mean(rk <= 1.0)), float(np.mean(rk <= 5.0)))
        v2 = (float(np.mean(rk <= 16.0)), float(np.mean(rk)), float(np.mean(ess_r)))
        st = dict(zip(sk, (*v1, *v2, float(np.mean(ess_r / n_val_r)))))
        return nll, grad, np.array([[h00, h01], [h01, h11]], np.float64), st

    theta, damp, eye2 = np.array([1.0, 0.0], np.float64), 1.0e-8, np.eye(2, dtype=np.float64)
    cur_nll, grad, hess, opt_st = _eval(1.0, 0.0)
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
            cn, cg, ch, cst = _eval(float(cand[0]), float(cand[1]))
            if math.isfinite(cn) and cn <= cur_nll - 1.0e-4 * lr * max(slope, 0.0):
                theta, cur_nll, grad, hess, opt_st = cand, cn, cg, ch, cst
                damp, ok = max(1.0e-9, damp * 0.5), True
                break
            lr *= 0.5
        if not ok:
            damp = min(1.0e4, damp * 10.0)
    cfgs = {
        "infonce_only": _eval(1.0, 0.0)[3],
        "safebayes_only": _eval(0.0, 0.35)[3],
        "naive_sum": _eval(1.0, 0.35)[3],
        "optimal": opt_st,
    }
    rk_k = ("alpha_star", "beta_star", "grad_norm", "n_roots", "k_total", "n_masked_neg", "configs")
    gn = float(np.linalg.norm(grad))
    rv = (float(theta[0]), float(theta[1]), gn, n_rows, k_tot, int(np.sum(masked[:, 1:])), cfgs)
    return dict(zip(rk_k, rv))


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


def shortlist_proposal_capacity_stages(
    phys_pre_u32: np.ndarray | None,
    phys_post_u32: np.ndarray,
    phys_true_u32: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    *,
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

    def _stage_stats(pu: np.ndarray, ww: np.ndarray | None) -> dict[str, Any]:
        ks = int(pu.shape[1])
        m_lr, m_hv = _any_masks(pu)
        if ww is None:
            pw = np.full((g_cnt, ks), 1.0 / max(ks, 1), dtype=np.float64)
        else:
            ws = np.sum(ww, axis=1, keepdims=True)
            pw = np.where(ws > 0.0, ww / np.maximum(ws, 1.0e-30), 1.0 / max(ks, 1))
        pw_p = pw[g_idx]
        res_s: dict[str, Any] = {"k_stage": ks}
        for tag, mm, yy in (("legal_ron", m_lr, y_lr), ("high_value_ron", m_hv, y_hv)):
            hit_pk = (mm[g_idx] & bits[:, None]) != 0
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
        stages["pre_resample"] = _stage_stats(pp_pre, None)
    stages["post_resample"] = _stage_stats(pp_post, w_post)
    for p_len in sh_prefixes:
        kp = min(max(int(p_len), 1), k_post)
        stages[f"prefix_{int(p_len)}"] = _stage_stats(pp_post[:, :kp], w_post[:, :kp])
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
) -> dict[str, Any]:
    """5-fold CV fit of deployment-pool objective `E[lse_{w in C} s(w) - s(w*)]` with full ridge.

    Pool `C` is strictly `col 1..K-1` (NEVER masking `wp == wt`, only `valid_prop == 0` or
    non-finite entries); full-vector L2 anchors `(a - alpha_nce)^2 + (b - beta_nce)^2 + ||gamma||^2`.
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
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, pf, pool_ok = s[row_ok], ll[row_ok], pf[row_ok], pool_ok_all[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {"n_roots": 0, "k_pool": k_tot - 1, "ridge_l2": lam, "cv_arms": {}, "full_fit": {}}

    x_full = np.concatenate([s[:, :, None], ll[:, :, None], pf], axis=-1)
    x_full = np.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)
    a0, b0 = float(alpha_nce), float(beta_nce)

    def _fit_dep(x_tr: np.ndarray, ok_tr: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        p_dim = int(x_tr.shape[2])
        x0, xc = x_tr[:, 0, :], x_tr[:, 1:, :]
        eye_p = np.eye(p_dim, dtype=np.float64)
        theta = anchor.copy()

        def _obj(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            z0 = x0 @ th
            zc = np.where(ok_tr, np.einsum("nkp,p->nk", xc, th), -1.0e30)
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

    def _eval_rows(x_v: np.ndarray, ok_v: np.ndarray, th: np.ndarray) -> dict[str, np.ndarray]:
        z0 = x_v[:, 0, :] @ th
        zc = np.where(ok_v, np.einsum("nkp,p->nk", x_v[:, 1:, :], th), -1.0e30)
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
    eff_folds = max(1, min(int(k_folds), n_rows))
    fold_ids = np.arange(n_rows, dtype=np.int32) % eff_folds
    arm_names = ("infonce_only", "infonce_plus_sb", "dep_2d", "dep_phys")
    oof: dict[str, dict[str, np.ndarray]] = {
        nm: {mk: np.zeros(n_rows, np.float64) for mk in ("l_dep", "nll", "rank", "ess", "ess_frac")}
        for nm in arm_names
    }
    inv_mask_all = np.concatenate([np.zeros((n_rows, 1), bool), ~pool_ok], axis=1)
    for f_i in range(eff_folds):
        va = (fold_ids == f_i) if eff_folds > 1 else np.ones(n_rows, dtype=bool)
        tr = (~va) if eff_folds > 1 else va
        cal_tr = fit_infonce_safebayes_calibration(s[tr], ll[tr], dup_mask=inv_mask_all[tr])
        th_map = {
            "infonce_only": np.array([1.0, 0.0], dtype=np.float64),
            "infonce_plus_sb": np.array([cal_tr["alpha_star"], cal_tr["beta_star"]], np.float64),
            "dep_2d": _fit_dep(x_full[tr, :, :2], pool_ok[tr], anc2),
            "dep_phys": _fit_dep(x_full[tr], pool_ok[tr], anc_p),
        }
        for nm, th in th_map.items():
            ev = _eval_rows(x_full[va, :, : th.size], pool_ok[va], th)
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
    th2_full = _fit_dep(x_full[:, :, :2], pool_ok, anc2)
    thp_full = _fit_dep(x_full, pool_ok, anc_p)
    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": eff_folds,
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

    s = slice(None) if idx is None else idx
    tok, ev, el = bank["tok_pub"][s], bank["events_u32"][s], bank["event_lens"][s]
    db, lc = bank["desc_bk"][s], bank["legal_counts"][s]
    t_ext = bank["tok_ext"][s] if "tok_ext" in bank else None
    c_feat = bank["cand_feat"][s] if "cand_feat" in bank else None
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
        fwd = _jit_fn(mod.hero_fwd_p, *jax.device_put(raw, mod.sharding))
        host = fwd if mod.sharding is None else jax.device_get(fwd)
        for k, v in host.items():
            dt = None if k == "encoded" else np.float32
            parts.setdefault(k, []).append(np.asarray(v, dtype=dt)[:m_n])
    return {k: np.concatenate(vs, axis=0) for k, vs in parts.items()}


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
    opp_v72 = rt.load_ckpt_cfg(args.opp_ckpt, wv) if opp_t == "v72" else None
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
) -> tuple[np.ndarray, dict[str, Any]]:
    _validate_cfg_override_keys(cfg_dict)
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
            "k_worlds": 0,
            "n_hard": 0,
        }
    zr_all = (
        rt.extract_zero_risk_np(tok)
        if (cfg.inject_safe_shortlist or cfg.stratify_defensive)
        else None
    )
    b2d_all = (
        actor_out.get("b2_danger_probs")
        if (cfg.inject_safe_shortlist and not cfg.oracle_belief)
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
    )
    if float(cfg.prior_kl_floor) < 0.0:
        h_lps = [rt.apply_prior_kl_floor_np(lp, cfg.prior_kl_floor) for lp in h_lps]
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    engine = _make_engine(cfg, mext, sp, mod, u4, b2_bias)
    pp_l, pt_l, rii_l, wtv_l, w_l, db_l, b2d_l, cs_all = [], [], [], [], [], [], [], []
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
                import jax

                enc_c = jax.device_put(actor_out["encoded"][sl], mod.sharding)
            seed_c = (int(cfg.seed) ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
            sb_sn = bank["snaps_bytes"][sl] if cfg.safebayes_eta > 0.0 else None
            sb_mk = bank["snap_mask"][sl] if cfg.safebayes_eta > 0.0 else None
            ctm = rt.extract_top2_cand_tile_mask_np(db[sl], cands_c)
            worlds, wv, weights = engine._sample_hard_worlds(
                sb_c, tok[sl], b1_c, b2_c, enc_c, seed_c, ctm, sb_sn, sb_mk
            )
            phys_p = np.asarray(
                mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
            )
            if seb_lam > 0.0:
                if b2d_c is None:
                    raise ValueError(
                        "SEB shortlist weighting (seb_lam > 0.0) requires calibrated "
                        "b2_danger_probs; refusing to substitute b2_wait_probs."
                    )
                weights = _apply_seb_shortlist_weights(
                    phys_p, weights, b2d_c, db[sl], cands_c, seb_lam, seb_ef
                )
            pp_l.append(phys_p)
            pt_l.append(bank["phys_true"][sl])
            rii_l.append(opp_rii_all[sl])
            wtv_l.append(
                bank["w_true_valid"][sl] if "w_true_valid" in bank else np.ones(g_n, dtype=np.uint8)
            )
            w_l.append(weights)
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
                            ds = sv8.select_v8_search_action(
                                lps_c[g][surv[g]], q_acc[g][surv[g], :we], wc_u, cfg.tau
                            )
                            surv[g] = np.sort(surv[g][np.argsort(-ds.scores, kind="stable")[:keep]])
            for g in range(g_n):
                ku, wg = k_used[g], weights[g, : k_used[g]]
                if ku > 0 and float(np.sum(wg)) > 0.0:
                    sf = eval_s[g] if cfg.adaptive_k else surv[g]
                    dec = sv8.select_v8_search_action(lps_c[g][sf], q_acc[g][sf, :ku], wg, cfg.tau)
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
    return act_ids, {
        "label": label,
        "n_hard": len(h_sl),
        "coverage": cov,
        "danger": danger,
        "capacity_stages": cap_stages,
    }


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
        num_threads=int(args.num_threads),
    )

    def _mkey(cd: Mapping[str, Any]) -> tuple[str, tuple[str, ...], str, bool]:
        ck = str(cd.get("cand_ckpt", base_cfg.cand_ckpt))
        rp = str(cd.get("rollout_ckpts", base_cfg.rollout_ckpts))
        pf = tuple(x.strip() for x in rp.split(",") if x.strip()) or (ck,)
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
        num_slots=4,
    )
    sp.load_vgrp(str(vgrp_path))
    u4 = np.asarray(payoff_vector("arena"), dtype=np.float32)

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

    def _run_eval_pairs(dis_idx: np.ndarray, rca_canon: list[np.ndarray]) -> list[np.ndarray]:
        eval_eng = _make_engine(
            replace(base_cfg, k_worlds=k_eval, shortlist_m=2), mext, sp, mod_eval, u4
        )
        try:
            d_cnt = int(dis_idx.size)
            w_d = np.ascontiguousarray(
                np.broadcast_to(bank["w_true"][dis_idx, None], (d_cnt, k_eval, 4, 37)).copy()
            )
            wv_d = np.ascontiguousarray(
                np.broadcast_to(bank["w_true_valid"][dis_idx, None], (d_cnt, k_eval)).copy()
            )
            rcp = [np.array([0, 1], np.int32) for _ in range(d_cnt)]
            q_d = [np.full((2, k_eval), np.nan, np.float64) for _ in range(d_cnt)]
            eval_eng._run_stage_rollouts(
                [sb_all[int(i)] for i in dis_idx.tolist()],
                w_d,
                wv_d,
                rcp,
                rca_canon,
                0,
                k_eval,
                eval_seed,
                q_d,
            )
            return q_d
        finally:
            eval_eng.close()

    deltas, dis_mask = grade_paired_disagreements_symmetric(
        act_a, act_b, bank["w_true_valid"], _run_eval_pairs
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
        "splits": splits,
        "bank_mixture": splits,
        "ht_deployment": ht_splits,
        "ht_stratum_weights": ht_stratum_w,
        "config_a": diag_a,
        "config_b": diag_b,
    }
    print(
        f"[compare] metric=paired_decision_utility_delta (120x single-step utility; != full-match "
        f"PL120 per PDL) eval_portfolio={list(eval_pf)}",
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
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    import jax
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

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
    b2_is_nwm = rt.is_nwm_b2_meta(models.hero_meta)
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)
    act = _run_root_actor_batched(models, bank, rii_idx, want_encoded=True)
    sb_fn = rt.make_sb_actor_wrapper(models)
    sb_rii = [bank["state_bytes"][int(i)].tobytes() for i in rii_idx.tolist()]
    snaps_rii, w_true_r, tok_r = (
        bank["snaps_bytes"][rii_idx],
        bank["w_true"][rii_idx],
        bank["tok_pub"][rii_idx],
    )
    s_parts, l_parts, d_parts, pf_parts, vp_parts = [], [], [], [], []
    p_pre_parts, p_true_parts, db_parts, cs_parts, wv_parts, tk_parts = [], [], [], [], [], []
    eff_lg_r, _, _, _ = rt.apply_root_agari_and_twin_gate_np(
        act["action_logits"], bank["desc_bk"][rii_idx], bank["legal_counts"][rii_idx], tok_r
    )
    for ch_i, off in enumerate(range(0, int(rii_idx.size), rt.INFONCE_G_BUCKETS[-1])):
        end = min(int(rii_idx.size), off + rt.INFONCE_G_BUCKETS[-1])
        sb_c, seed_c = sb_rii[off:end], (seed ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        sw_kw: dict[str, Any] = {
            "K": k_prop - 1,
            "seed": seed_c,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": rt.extract_genbutsu_np(tok_r[off:end]),
            "b2_logit_bias": b2_bias,
            "constructive_tenpai": bool(args.constructive_tenpai),
        }
        if b2_is_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(
            sp,
            sb_c,
            np.ascontiguousarray(act["b1_probs"][off:end], np.float32),
            np.ascontiguousarray(act["b2_wait_probs"][off:end], np.float32),
            **sw_kw,
        )
        wp, wvp = np.asarray(sw["worlds_4x37"], np.uint8), np.asarray(sw["world_valid"], np.uint8)
        wt = w_true_r[off:end, None]
        w_all = np.ascontiguousarray(np.concatenate([wt, wp], 1))
        wv_all = np.ascontiguousarray(np.concatenate([np.ones((end - off, 1), np.uint8), wvp], 1))
        dup = np.zeros((end - off, k_prop), bool)
        dup[:, 1:] = (wvp == 0) | np.all(wp == wt, axis=(-2, -1))
        phys_all = np.asarray(
            mext.compute_world_physics_batch(sp, sb_c, w_all, wv_all, True), np.uint32
        )
        phys_ic = phys_all if models.infonce_use_physics else None
        enc_d = jax.device_put(act["encoded"][off:end], models.sharding)
        sc = rt.score_worlds_infonce_batched(
            models.infonce_jit,
            models.infonce_params,
            enc_d,
            w_all,
            phys_ic,
            use_physics=models.infonce_use_physics,
            sharding=models.sharding,
        )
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
        keep = hrm > 0
        if bool(np.any(keep)):
            s_parts.append(sc[keep])
            l_parts.append(ll_s[keep])
            d_parts.append(dup[keep])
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
            tk_parts.append(
                rt.compute_world_threat_keys_np(
                    wp[keep],
                    tok_r[off:end][keep],
                    phys=phys_all[keep, 1:] if models.infonce_use_physics else None,
                    cand_tile_mask=ctm_ch,
                )
            )
    if not s_parts:
        raise ValueError("No active opponent Riichi snapshots produced valid SafeBayes scores.")
    s_cat, l_cat, d_cat = np.concatenate(s_parts), np.concatenate(l_parts), np.concatenate(d_parts)
    pf_cat, vp_cat = np.concatenate(pf_parts), np.concatenate(vp_parts)
    cal = fit_infonce_safebayes_calibration(s_cat, l_cat, d_cat)
    dep_cv = fit_deployment_pool_residual(s_cat, l_cat, pf_cat, vp_cat, k_folds=5, ridge_l2=0.1)
    p_pre_cat = np.concatenate(p_pre_parts)
    p_true_cat = np.concatenate(p_true_parts)
    db_cat = np.concatenate(db_parts)
    wv_cat = np.concatenate(wv_parts)
    tk_cat = np.concatenate(tk_parts)
    k_post = min(64, int(p_pre_cat.shape[1]))
    sc_opt = cal["alpha_star"] * s_cat[:, 1:] + cal["beta_star"] * l_cat[:, 1:]
    p_post_cat, _, _ = rt.infonce_systematic_resample_np(
        p_pre_cat, wv_cat, sc_opt, k_post, 1.0, seed ^ 0xA0761D6478BD642F, sort_keys=tk_cat
    )
    cap_st = shortlist_proposal_capacity_stages(
        p_pre_cat, p_post_cat, p_true_cat, db_cat, cs_parts, sh_prefixes=(32, 16)
    )
    cal["deployment_pool_cv"] = dep_cv
    cal["capacity_stages"] = cap_st
    cal["elapsed_s"], cal["constructive_tenpai"] = (
        time.monotonic() - t0,
        bool(args.constructive_tenpai),
    )
    print(
        f"[calibrate-sb] N={cal['n_roots']} alpha*={cal['alpha_star']:.4f} beta*={cal['beta_star']:.4f} (t={cal['elapsed_s']:.1f}s)",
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
    if args.json_out:
        atomic_write_json(args.json_out, cal)
    return cal


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `collect`, `compare`, and `calibrate-sb` subcommands."""
    ap = argparse.ArgumentParser(
        description="Hydra3 v8 Offline Blind-Fork Evaluator & Calibration."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_col, p_cmp, p_cal = (
        sub.add_parser("collect"),
        sub.add_parser("compare"),
        sub.add_parser("calibrate-sb"),
    )
    for p in (p_col, p_cmp, p_cal):
        p.add_argument("--cand-ckpt", required=True)
        p.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
        p.add_argument("--wire-version", type=int, default=6, choices=(6, 7))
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

    p_cal.add_argument("--bank", required=True)
    p_cal.add_argument("--infonce-ckpt", required=True)
    p_cal.add_argument("--k-prop", type=int, default=192)
    p_cal.add_argument(
        "--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False
    )
    p_cal.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    p_cal.add_argument("--seed", type=int, default=95001)
    p_cal.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    {"collect": run_collect, "compare": run_compare, "calibrate-sb": run_calibrate_sb}[args.cmd](
        args
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
