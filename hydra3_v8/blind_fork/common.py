"""Shared constants, root identity, physics-mask, and clustering helpers."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt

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
    from hydra3_tpu.runtime_env import configure_tpu_runtime_env

    configure_tpu_runtime_env()
    return os.environ.get("LIBTPU_INIT_ARGS", "")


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
