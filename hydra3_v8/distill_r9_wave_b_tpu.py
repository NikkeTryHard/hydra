"""Report #9 Wave B search-to-actor distillation core primitives and TPU trainer."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8.r9_wave_a_selector_decomp import build_verified_action_tilt_target_np

type _Arr = np.ndarray
PL120_SCALE, Z_80, Z_90, K_MAX = 100.0, 0.841621, 1.28155, 32
FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset({81000, 91000, 71000, 71999})
FORBIDDEN_OPP_TOKENS = ("mortal", "epsilon", "hydra_v711", "hydra711", "v71")
DISTILL_MODES = ("full_actor", "scorer_only")
_S0 = ("s1_s3_entry4", "s1_s3_mid23", "margin_lt_2_threat")
WAVE_B_STRATA: tuple[str, ...] = (*_S0, "blind_other", "anchor_nonhard")
_DATA_KEYS = ("tok_pub", "events_u32", "event_lens", "desc_bk", "legal_counts")
_BOOL_M1 = ("enable_event_gru", "enable_attn_res", "enable_s3_equiv")
_BOOL_M2 = ("directed_graph_bias", "enable_cand_direct")


def validate_wave_b_seed(seed: int, *, label: str = "seed") -> int:
    """Reject canonical dev/cert seeds (`81000`, `91000`, `71000`, `71999`) in Wave B B0/B1."""
    if (s := int(seed)) in FORBIDDEN_EVAL_SEEDS:
        raise ValueError(f"{label}={s} is forbidden (reserved: {sorted(FORBIDDEN_EVAL_SEEDS)}).")
    return s


def validate_internal_opp_ckpt(
    ckpt_path: str, *, opp_type: str = "v72", label: str = "opp_ckpt"
) -> str:
    """Reject external opponent checkpoints/types inside Wave B root collection and Bank A/B/C."""
    if str(opp_type).strip().lower() != "v72" or not (p := str(ckpt_path).strip()):
        raise ValueError(f"{label} requires internal opp_type='v72' and non-empty path.")
    if bad := [t for t in FORBIDDEN_OPP_TOKENS if t in p.lower()]:
        raise ValueError(f"{label}={p!r} contains forbidden external token {bad[0]!r}.")
    return p


def assert_disjoint_clusters(train_cluster_ids: _Arr, val_cluster_ids: _Arr) -> None:
    """Raise ValueError if train and Bank-C validation `match_cluster_id` sets overlap."""
    tr = set(np.asarray(train_cluster_ids, np.int64).reshape(-1).tolist())
    va = set(np.asarray(val_cluster_ids, np.int64).reshape(-1).tolist())
    if overlap := tr & va:
        raise ValueError(f"Train/val cluster overlap ({len(overlap)}): {sorted(overlap)[:5]}")


def _norm_w(p_w: _Arr) -> _Arr:
    w = np.asarray(p_w, np.float64).reshape(-1)
    bad = w.size == 0 or not bool(np.all(np.isfinite(w))) or bool(np.any(w < 0.0))
    if bad or (s := float(np.sum(w))) <= 0.0:
        raise ValueError("weights must be non-empty finite non-negative 1D with positive sum")
    return w / s


def _mean_fkl_top1(p0_raw: _Arr, ps_raw: _Arr) -> tuple[float, float]:
    p0, ps = np.asarray(p0_raw, np.float64), np.asarray(ps_raw, np.float64)
    if p0.ndim != 2 or ps.shape != p0.shape or p0.shape[0] == 0:
        raise ValueError("anchor_pi_0 and anchor_pi_student must be non-empty matching 2D arrays")
    p0 = p0 / np.maximum(np.sum(p0, -1, keepdims=True), 1e-30)
    ps = ps / np.maximum(np.sum(ps, -1, keepdims=True), 1e-30)
    pos = p0 > 0.0
    lp = np.log(np.where(pos, p0, 1.0)) - np.log(np.maximum(ps, 1e-30))
    kl = float(np.mean(np.maximum(np.sum(np.where(pos, p0 * lp, 0.0), -1), 0.0)))
    return kl, float(np.mean(np.argmax(ps, -1) == np.argmax(p0, -1)))


@dataclass(frozen=True, slots=True)
class BankANomination:
    """Bank-A `V2_ref` challenger nomination output for one root."""

    nominated: bool
    a1_local: int
    d_a: _Arr
    p_pikl_a: _Arr
    margin_a: float


def nominate_bank_a_challenger_np(
    b_shortlist: _Arr, q_hero_a: _Arr, q_opps_a: _Arr, *, lam: float = 0.05, gam: float = 0.25
) -> BankANomination:
    """Score Bank-A shortlist (`V2_ref`) and nominate `a_1` iff `D_A(a_1) > 0` & `p(a_1) > b(a_1)`."""
    b, qh = _norm_w(b_shortlist), np.asarray(q_hero_a, np.float64).reshape(-1)
    m, qo = int(b.size), np.asarray(q_opps_a, np.float64)
    if m < 2 or qh.shape != (m,) or qo.shape != (3, m) or lam <= 0.0 or gam < 0.0:
        raise ValueError(f"Invalid Bank-A inputs: M={m}, qh={qh.shape}, qo={qo.shape}")
    d_a = (qh - qh[0]) - gam * np.max(np.maximum(0.0, qo - qo[:, 0:1]), axis=0)
    supp = b > 0.0
    lu = np.where(supp, np.log(np.where(supp, b, 1.0)) + d_a / lam, -math.inf)
    ex = np.where(supp, np.exp(np.where(supp, lu - float(np.max(lu)), -math.inf)), 0.0)
    p = ex / float(np.sum(ex))
    if not bool(np.any(supp[1:])):
        return BankANomination(False, 0, d_a, p, 0.0)
    a1 = 1 + int(np.argmax(lu[1:]))
    return BankANomination(bool(d_a[a1] > 0.0 and p[a1] > b[a1]), a1, d_a, p, float(d_a[a1]))


@dataclass(frozen=True, slots=True)
class KishBesselPairedStats:
    """Per-class Kish-Bessel paired contrast mean, SE, and ESS across `K` CRN worlds."""

    delta: float
    se: float
    ess: float
    sum_p2: float
    n_worlds: int


def kish_bessel_paired_stats_np(q_a0: _Arr, q_a1: _Arr, p_w: _Arr) -> KishBesselPairedStats:
    """Compute exact per-world paired Kish-Bessel SE & ESS before world averaging."""
    q0, q1 = np.asarray(q_a0, np.float64).reshape(-1), np.asarray(q_a1, np.float64).reshape(-1)
    p = _norm_w(p_w)
    if not (q0.shape == q1.shape == p.shape and bool(np.all(np.isfinite(q0) & np.isfinite(q1)))):
        raise ValueError("q_a0, q_a1, p_w must be finite 1D arrays of equal length")
    d_w = q1 - q0
    delta, s2 = float(np.sum(p * d_w)), float(np.sum(p * p))
    ess = (1.0 / s2) if s2 > 0.0 else 0.0
    if ess <= 1.0001:
        return KishBesselPairedStats(delta, math.inf, ess, s2, int(d_w.size))
    var_b = (s2 / max(1e-12, 1.0 - s2)) * float(np.sum(p * (d_w - delta) ** 2))
    return KishBesselPairedStats(delta, math.sqrt(max(0.0, var_b)), ess, s2, int(d_w.size))


@dataclass(frozen=True, slots=True)
class BankBVerifyResult:
    """Multi-class Bank-B verification verdict, tilted target distribution, and reliability weight."""

    q_full: _Arr
    override_mask: bool
    weight: float
    beta: float
    moved_mass: float
    kl_full: float
    tv_full: float
    delta_0: float
    se_0: float
    ess_0: float
    delta_1: float
    se_1: float
    ess_1: float
    delta_pool: float
    se_pool: float
    gain_pool_pl120: float
    lcb_pool_pl120: float
    lcb_0_pl120: float
    lcb_1_pl120: float
    reject_reason: str


def verify_bank_b_root_np(
    pi_full: _Arr,
    a0_idx: int,
    a1_idx: int,
    q_a0_cls0: _Arr,
    q_a1_cls0: _Arr,
    p_w_cls0: _Arr,
    q_a0_cls1: _Arr,
    q_a1_cls1: _Arr,
    p_w_cls1: _Arr,
    *,
    teacher_pi_s: _Arr | None = None,
    rho_0: float = 0.65,
    rho_1: float = 0.35,
    z_lcb: float = Z_80,
    alpha: float = 0.5,
    clip_r: float = 2.0,
    eta: float = 1.0,
    max_kl: float = 0.05,
    max_tv: float = 0.15,
    min_gain_pl120: float = 0.25,
    max_class_harm_pl120: float = -0.50,
    min_ess: float = 16.0,
    min_moved_mass: float = 0.005,
    pl120_scale: float = PL120_SCALE,
) -> BankBVerifyResult:
    """Verify binary `{a0, a1}` across 2 response classes and build sign-gated tilt target."""
    pi_n, a0, a1 = _norm_w(pi_full), int(a0_idx), int(a1_idx)
    if a0 == a1 or not (0 <= a0 < pi_n.size and 0 <= a1 < pi_n.size):
        raise ValueError(f"Invalid distinct indices a0={a0}, a1={a1} for len={pi_n.size}")
    if rho_0 < 0.0 or rho_1 < 0.0 or abs((rho_0 + rho_1) - 1.0) > 1e-6:
        raise ValueError("rho_0 and rho_1 must be non-negative and sum to 1")
    s0 = kish_bessel_paired_stats_np(q_a0_cls0, q_a1_cls0, p_w_cls0)
    s1 = kish_bessel_paired_stats_np(q_a0_cls1, q_a1_cls1, p_w_cls1)
    dp, ok_se = rho_0 * s0.delta + rho_1 * s1.delta, math.isfinite(s0.se) and math.isfinite(s1.se)
    sep = math.hypot(rho_0 * s0.se, rho_1 * s1.se) if ok_se else math.inf
    cs, z4 = (s0.delta, s0.se, s0.ess, s1.delta, s1.se, s1.ess, dp, sep), (0.0,) * 4
    if s0.ess < min_ess or s1.ess < min_ess or not math.isfinite(sep):
        return BankBVerifyResult(pi_n.copy(), False, 0.0, *z4, *cs, *z4, "low_ess")
    idx_s = np.array([a0, a1], np.int64)
    pi_sl = pi_n[idx_s]
    if (sm := float(np.sum(pi_sl))) <= 0.0 or pi_sl[0] <= 0.0 or pi_sl[1] <= 0.0:
        return BankBVerifyResult(pi_n.copy(), False, 0.0, *z4, *cs, *z4, "zero_support")
    ps, ep = pi_sl / sm, z_lcb * sep
    alo = np.array([-ps[1] * (dp + ep), ps[0] * (dp - ep)], np.float64)
    ahi = np.array([-ps[1] * (dp - ep), ps[0] * (dp + ep)], np.float64)
    ts = np.array([0.0, 1.0]) if teacher_pi_s is None else np.asarray(teacher_pi_s, np.float64)
    tkw: dict[str, Any] = {"alpha": alpha, "clip_r": clip_r, "eta": eta, "max_kl": max_kl}
    tkw.update(max_tv=max_tv, q_hat_s=np.array([0.0, dp]), eps_s=np.array([0.0, ep]))
    res = build_verified_action_tilt_target_np(pi_n, idx_s, ts, alo, ahi, **tkw)
    m_h, sc = float(res.q_full[a1] - pi_n[a1]), pl120_scale
    t4 = (float(res.beta), m_h, float(res.kl_full), float(res.tv_full))
    gp, lcbp = sc * m_h * dp, sc * float(res.verified_lower_bound_full)
    l0, l1 = sc * m_h * (s0.delta - z_lcb * s0.se), sc * m_h * (s1.delta - z_lcb * s1.se)
    p4 = (gp, lcbp, l0, l1)
    g0 = ((res.beta <= 0.0, "beta_zero"), (m_h < min_moved_mass, "small_moved_mass"))
    g1 = ((lcbp <= 0.0, "lcb_pool_le_0"), (gp < min_gain_pl120, "gain_below_min"))
    g2 = ((min(l0, l1) < max_class_harm_pl120, "class_harm"), (s0.delta <= 0.0, "delta0_le_0"))
    if rsn := next((r for b, r in (*g0, *g1, *g2) if b), ""):
        return BankBVerifyResult(pi_n.copy(), False, 0.0, *t4, *cs, *p4, rsn)
    w_i = float(np.clip(lcbp / 0.25, 0.25, 2.0) * min(1.0, min(s0.ess, s1.ess) / 32.0))
    return BankBVerifyResult(res.q_full, True, w_i, *t4, *cs, *p4, "")


def _cluster_mean_se_np(vals: _Arr, cluster_ids: _Arr) -> tuple[float, float, int]:
    v, c = np.asarray(vals, np.float64).reshape(-1), np.asarray(cluster_ids, np.int64).reshape(-1)
    if v.shape != c.shape:
        raise ValueError(f"vals {v.shape} and cluster_ids {c.shape} mismatch")
    if (n := int(v.size)) == 0:
        return 0.0, math.inf, 0
    mean, (_, inv) = float(np.mean(v)), np.unique(c, return_inverse=True)
    if (n_cl := int(np.max(inv)) + 1) < 2:
        return mean, math.inf, n_cl
    e_c = np.bincount(inv, weights=v - mean, minlength=n_cl)
    se = math.sqrt(max(0.0, (n_cl / (n_cl - 1)) * float(np.sum(e_c * e_c)) / float(n * n)))
    return mean, se, n_cl


def _bank_c_eval(p0_i: _Arr, p1_i: _Arr, qc_i: _Arr, cid_i: _Arr, sc: float) -> tuple[Any, ...]:
    p0, p1 = np.asarray(p0_i, np.float64), np.asarray(p1_i, np.float64)
    qc, cids = np.asarray(qc_i, np.float64), np.asarray(cid_i, np.int64).reshape(-1)
    ok = p0.ndim == 2 and p1.shape == qc.shape == p0.shape and p0.shape[0] > 0
    if not ok or cids.shape != (p0.shape[0],):
        raise ValueError("Bank-C arrays must be non-empty [N, K] matching val_cluster_ids [N]")
    g_h = sc * np.sum((p1 - p0) * (qc - qc[:, 0:1]), axis=-1)
    mean, se, n_cl = _cluster_mean_se_np(g_h, cids)
    return p0, p1, qc, cids, g_h, mean, se, n_cl


@dataclass(frozen=True, slots=True)
class BankCGate1Result:
    """Gate 1 pre-training Bank-C tabular stop-gate verdict."""

    passed: bool
    g_tab: float
    se_cluster: float
    lcb90: float
    g_tab_ov: float
    se_cluster_ov: float
    n_roots: int
    n_overrides: int
    override_rate: float
    n_clusters: int
    fail_reasons: tuple[str, ...]


def evaluate_bank_c_gate_np(
    pi_0: _Arr,
    q_target: _Arr,
    q_c: _Arr,
    override_mask: _Arr,
    val_cluster_ids: _Arr,
    train_cluster_ids: _Arr,
    *,
    z_lcb: float = Z_90,
    min_ov_gain_pl120: float = 0.25,
    pl120_scale: float = PL120_SCALE,
) -> BankCGate1Result:
    """Evaluate Gate 1 clustered Bank-C tabular gain, 90% LCB, and override-subset gain."""
    assert_disjoint_clusters(train_cluster_ids, val_cluster_ids)
    p0, _, _, cids, g_h, g_tab, se_cl, n_cl = _bank_c_eval(
        pi_0, q_target, q_c, val_cluster_ids, pl120_scale
    )
    ov = np.asarray(override_mask, bool).reshape(-1)
    if ov.shape != (p0.shape[0],):
        raise ValueError("override_mask length must match N")
    lcb90, n_ov = ((g_tab - z_lcb * se_cl) if math.isfinite(se_cl) else -math.inf), int(np.sum(ov))
    g_ov, se_ov, _ = _cluster_mean_se_np(g_h[ov], cids[ov]) if n_ov > 0 else (0.0, math.inf, 0)
    b_cl, b_ov = (n_cl < 2 or not math.isfinite(se_cl)), (n_ov == 0 or g_ov < min_ov_gain_pl120)
    c0 = ((b_cl, "too_few_clusters"), (g_tab <= 0.0, "g_tab_le_0"))
    c1 = ((lcb90 <= 0.0, "lcb90_le_0"), (b_ov, "g_tab_ov_below_min"))
    fails, n_r, s3 = tuple(r for b, r in (*c0, *c1) if b), int(p0.shape[0]), (g_tab, se_cl, lcb90)
    return BankCGate1Result(not fails, *s3, g_ov, se_ov, n_r, n_ov, n_ov / n_r, n_cl, fails)


@dataclass(frozen=True, slots=True)
class BankCGate2Result:
    """Gate 2 post-distillation student Bank-C retention, greedy, and anchor stability verdict."""

    passed: bool
    g_postdistill: float
    se_cluster: float
    retention_ratio: float
    g_greedy: float
    se_greedy: float
    greedy_override_rate: float
    anchor_kl: float
    anchor_top1_agree: float
    n_roots: int
    n_clusters: int
    n_anchors: int
    fail_reasons: tuple[str, ...]
    out_of_pair_flip_count: int = 0
    out_of_pair_flip_rate: float = 0.0
    mean_tail_drift: float = 0.0
    max_tail_drift: float = 0.0
    non_nom_kl: float = 0.0
    non_nom_top1_agree: float = 1.0


def evaluate_student_bank_c_gate_np(
    pi_0: _Arr,
    pi_student: _Arr,
    q_c: _Arr,
    g_tab: float,
    val_cluster_ids: _Arr,
    anchor_pi_0: _Arr,
    anchor_pi_student: _Arr,
    *,
    pi_0_full: _Arr | None = None,
    pi_student_full: _Arr | None = None,
    a0_idx: _Arr | None = None,
    a1_idx: _Arr | None = None,
    nominated_mask: _Arr | None = None,
    min_retention: float = 0.50,
    max_anchor_kl: float = 0.010,
    min_anchor_top1: float = 0.985,
    max_out_of_pair_flip_rate: float = 0.01,
    max_mean_tail_drift: float = 0.02,
    max_non_nom_kl: float = 0.015,
    pl120_scale: float = PL120_SCALE,
) -> BankCGate2Result:
    """Evaluate Gate 2 post-distillation student retention, greedy gain, tail/flip safety, and anchor stability."""
    p0, ps = np.asarray(pi_0, np.float64), np.asarray(pi_student, np.float64)
    qc, cids = np.asarray(q_c, np.float64), np.asarray(val_cluster_ids, np.int64).reshape(-1)
    n = int(p0.shape[0])
    if p0.ndim != 2 or not (ps.shape == qc.shape == p0.shape) or n == 0 or cids.shape != (n,):
        raise ValueError("pi_0, pi_student, q_c must be non-empty [N, K] matching val_cluster_ids")
    nom = (
        np.ones((n,), dtype=bool)
        if nominated_mask is None
        else np.asarray(nominated_mask, bool).reshape(-1)
    )
    if nom.shape != (n,):
        raise ValueError("nominated_mask length must match N")

    g_st_raw = pl120_scale * np.sum((ps - p0) * (qc - qc[:, 0:1]), axis=-1)
    g_post, se_cl, n_cl = _cluster_mean_se_np(np.where(nom, g_st_raw, 0.0), cids)
    ret = (g_post / float(g_tab)) if float(g_tab) > 0.0 else 0.0

    tail_drift = np.abs(np.sum(ps, axis=-1) - np.sum(p0, axis=-1))
    mean_td, max_td = float(np.mean(tail_drift)), float(np.max(tail_drift))
    non_nom_kl, non_nom_top1 = 0.0, 1.0

    if (pi_0_full is not None) or (pi_student_full is not None):
        if pi_0_full is None or pi_student_full is None or a0_idx is None or a1_idx is None:
            raise ValueError(
                "pi_0_full, pi_student_full, a0_idx, a1_idx must all be provided together"
            )
        p0_f = np.asarray(pi_0_full, np.float64)
        ps_f = np.asarray(pi_student_full, np.float64)
        a0_f = np.asarray(a0_idx, np.int64).reshape(-1)
        a1_f = np.asarray(a1_idx, np.int64).reshape(-1)
        if (
            p0_f.ndim != 2
            or ps_f.shape != p0_f.shape
            or p0_f.shape[0] != n
            or a0_f.shape != (n,)
            or a1_f.shape != (n,)
        ):
            raise ValueError("Full prob arrays and a0_idx/a1_idx must match N")
        a_st_f, a_0_f = np.argmax(ps_f, axis=-1), np.argmax(p0_f, axis=-1)
        oop_m = np.where(nom, (a_st_f != a0_f) & (a_st_f != a1_f), a_st_f != a_0_f)
        oop_cnt, oop_rate = int(np.sum(oop_m)), float(np.mean(oop_m))
        # Credit greedy gain ONLY on nominated roots where full argmax flips cleanly to verified a1.
        flip_a1 = nom & (a_0_f == a0_f) & (a_st_f == a1_f) & (a1_f != a0_f)
        g_gr_h = np.where(flip_a1, pl120_scale * (qc[:, 1] - qc[:, 0]), 0.0)
        gr_ov_rate = float(np.mean(flip_a1[nom])) if bool(np.any(nom)) else 0.0
        if bool(np.any(~nom)):
            non_nom_kl, non_nom_top1 = _mean_fkl_top1(p0_f[~nom], ps_f[~nom])
    else:
        a0, a_st, rows = np.argmax(p0, -1), np.argmax(ps, -1), np.arange(n, dtype=np.int64)
        oop_cnt, oop_rate = 0, 0.0
        g_gr_h = np.where(nom, pl120_scale * (qc[rows, a_st] - qc[rows, a0]), 0.0)
        gr_ov_rate = float(np.mean((a_st != a0)[nom])) if bool(np.any(nom)) else 0.0

    g_gr, se_gr, _ = _cluster_mean_se_np(g_gr_h, cids)
    anc_kl, anc_top1 = _mean_fkl_top1(anchor_pi_0, anchor_pi_student)
    b_cl = n_cl < 2 or not math.isfinite(se_cl)
    b_ret = float(g_tab) <= 0.0 or g_post < min_retention * float(g_tab)
    c0 = ((b_cl, "too_few_clusters"), (g_post <= 0.0, "g_postdistill_le_0"))
    c1 = ((b_ret, "retention_below_min"), (g_gr <= 0.0, "greedy_le_base"))
    c2 = (
        (anc_kl > max_anchor_kl, "anchor_kl_above_max"),
        (anc_top1 < min_anchor_top1, "anchor_top1_below_min"),
    )
    c3 = (
        (oop_rate > max_out_of_pair_flip_rate, "out_of_pair_flip_above_max"),
        (mean_td > max_mean_tail_drift, "tail_drift_above_max"),
        (non_nom_kl > max_non_nom_kl, "non_nom_kl_above_max"),
    )
    fails = tuple(r for b, r in (*c0, *c1, *c2, *c3) if b)
    st = (g_post, se_cl, ret, g_gr, se_gr, gr_ov_rate, anc_kl, anc_top1)
    n_a = int(np.asarray(anchor_pi_0).shape[0])
    return BankCGate2Result(
        not fails,
        *st,
        n,
        n_cl,
        n_a,
        fails,
        oop_cnt,
        oop_rate,
        mean_td,
        max_td,
        non_nom_kl,
        non_nom_top1,
    )


def is_trainable_param(key: str, mode: str) -> bool:
    """Select trainable parameter keys for `full_actor` vs `scorer_only` distillation."""
    if mode == "full_actor":
        return not key.startswith("_")
    if mode == "scorer_only":
        return key.startswith("scorer.") or key == "final_norm.gamma"
    raise ValueError(f"Unknown mode={mode!r}; expected one of {DISTILL_MODES}")


def masked_categorical_fkl_loss(
    logits: Any, target_q: Any, legal_counts: Any, weights: Any
) -> tuple[Any, Any]:
    """Exact masked categorical forward KL `sum_k q_k * (log(max(q_k, 1e-30)) - log_pi_k)`."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    f32, sl = jnp.float32, jnp.arange(int(logits.shape[-1]), dtype=jnp.int32)[None, :]
    v = sl < legal_counts.astype(jnp.int32)[:, None]
    lpi = jax.nn.log_softmax(jnp.where(v, logits.astype(f32), f32(-1e9)), axis=-1)
    qr = jnp.where(v, jnp.maximum(lax.stop_gradient(target_q.astype(f32)), f32(0.0)), f32(0.0))
    q = qr / jnp.maximum(jnp.sum(qr, -1, keepdims=True), f32(1e-30))
    kr = jnp.sum(jnp.where(v, q * (jnp.log(jnp.maximum(q, f32(1e-30))) - lpi), f32(0.0)), -1)
    w = jnp.maximum(weights.astype(f32), f32(0.0))
    ws = jnp.sum(w)
    return jnp.where(ws > 0.0, jnp.sum(w * kr) / jnp.maximum(ws, f32(1e-30)), f32(0.0)), kr


@dataclass(frozen=True)
class DistillConfig:
    """Hyperparameters for Wave B B1 soft-target FKL + `g5120` anchor distillation."""

    mode: str = "full_actor"
    lr: float = 5.0e-6
    b1: float = 0.9
    b2: float = 0.95
    weight_decay: float = 0.0
    max_grad_norm: float = 0.5
    lambda_anc: float = 1.0
    batch_size: int = 128
    epochs: int = 2
    anchor_kl_stop: float = 0.015
    eval_every_steps: int = 16
    seed: int = 759001


@dataclass(frozen=True)
class DistillRunResult:
    """Output bundle from one Wave B distillation run (`full_actor` or `scorer_only`)."""

    params: dict[str, Any]
    mode: str
    steps_run: int
    early_stopped: bool
    stop_reason: str
    final_ov_kl: float
    final_anchor_kl: float
    best_anchor_kl: float
    history: tuple[dict[str, float], ...]


def make_stratified_batches(
    ov_data: Mapping[str, np.ndarray],
    anc_data: Mapping[str, np.ndarray],
    *,
    batch_size: int,
    epochs: int,
    lambda_anc: float,
    seed: int,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield static-shape 50/50 stratified minibatches (overrides `w_i`, anchors `lambda_anc`)."""
    validate_wave_b_seed(seed, label="distill_seed")
    n_ov, n_anc = int(ov_data["tok_pub"].shape[0]), int(anc_data["tok_pub"].shape[0])
    if batch_size < 2 or batch_size % 2 != 0 or epochs < 1 or n_ov < 1 or n_anc < 1:
        raise ValueError(f"Invalid batching: B={batch_size}, ep={epochs}, {n_ov}, {n_anc}")
    b_h, rng = batch_size // 2, np.random.default_rng(seed)
    opt = [k for k in ("tok_ext", "cand_feat") if k in ov_data and k in anc_data]
    ks, is_ov = (*_DATA_KEYS, "target_q", *opt), np.arange(batch_size) < b_h
    aw, ap, apos = np.full((b_h,), float(lambda_anc), np.float32), rng.permutation(n_anc), 0
    for _ in range(epochs):
        op, opos = rng.permutation(n_ov), 0
        for _ in range(max(1, math.ceil(n_ov / b_h))):
            while op.size - opos < b_h:
                op, opos = np.concatenate([op[opos:], rng.permutation(n_ov)]), 0
            while ap.size - apos < b_h:
                ap, apos = np.concatenate([ap[apos:], rng.permutation(n_anc)]), 0
            oi, ai = op[opos : opos + b_h], ap[apos : apos + b_h]
            opos, apos = opos + b_h, apos + b_h
            mb = {
                k: np.ascontiguousarray(np.concatenate([ov_data[k][oi], anc_data[k][ai]]))
                for k in ks
            }
            ow = np.asarray(ov_data["weights"][oi], np.float32)
            mb["weights"], mb["is_override"] = np.ascontiguousarray(np.concatenate([ow, aw])), is_ov
            yield mb


def _make_adamw_tx(cfg: DistillConfig) -> tuple[Any, Any]:
    try:
        optax = importlib.import_module("optax")
        aw = optax.adamw(cfg.lr, cfg.b1, cfg.b2, weight_decay=cfg.weight_decay)
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), aw)
        return tx.init, tx.update
    except ImportError:
        import jax
        import jax.numpy as jnp

        f32 = jnp.float32

        def _init(p: dict[str, Any]) -> Any:
            return jnp.int32(0), jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p)

        def _upd(g: dict[str, Any], st: Any, p: dict[str, Any]) -> tuple[Any, Any]:
            t, b1, b2 = st[0] + jnp.int32(1), f32(cfg.b1), f32(cfg.b2)
            lr, wd = f32(cfg.lr), f32(cfg.weight_decay)
            sq = sum((jnp.sum(x.astype(f32) ** 2) for x in jax.tree.leaves(g)), f32(0.0))
            cs = jnp.minimum(
                f32(1.0), f32(cfg.max_grad_norm) / jnp.maximum(jnp.sqrt(sq), f32(1e-12))
            )
            bc1, bc2 = f32(1.0) - b1 ** t.astype(f32), f32(1.0) - b2 ** t.astype(f32)
            gc = jax.tree.map(lambda x: x.astype(f32) * cs, g)
            mn = jax.tree.map(lambda m, x: b1 * m + (f32(1.0) - b1) * x, st[1], gc)
            vn = jax.tree.map(lambda v, x: b2 * v + (f32(1.0) - b2) * (x * x), st[2], gc)
            u = jax.tree.map(
                lambda m, v, pk: (
                    -lr * ((m / bc1) / (jnp.sqrt(v / bc2) + f32(1e-8)) + wd * pk.astype(f32))
                ).astype(pk.dtype),
                mn,
                vn,
                p,
            )
            return u, (t, mn, vn)

        return _init, _upd


def _fwd_logits(params: dict[str, Any], cfg: Any, mb: Mapping[str, Any], kops: Any) -> Any:
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    def _bf(x: Any) -> Any:
        return (
            None
            if x is None
            else (
                lax.bitcast_convert_type(x, jnp.bfloat16)
                if x.dtype == jnp.uint16
                else x.astype(jnp.bfloat16)
            )
        )

    ev, el = (mb["events_u32"], mb["event_lens"]) if cfg.enable_event_gru else (None, None)
    te = _bf(mb.get("tok_ext")) if getattr(cfg, "has_tok_ext", False) else None
    cf = _bf(mb.get("cand_feat")) if getattr(cfg, "has_cand_feat", False) else None
    lc = jnp.maximum(mb["legal_counts"].astype(jnp.int32), jnp.int32(1))
    kw: dict[str, Any] = {
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": mb["desc_bk"],
        "legal_counts": lc,
    }
    kw.update(tokens_ext_bf16=te, cand_feat_bf16=cf, return_dense_bk=True, skip_value_head=True)
    kw.update(skip_belief_heads=True, skip_q_pub_head=True, kernel_ops=kops)
    out = forward_model(params, cfg, _bf(mb["tok_pub"]), **kw)
    assert out.action_logits is not None
    return out.action_logits.astype(jnp.float32)


def predict_actor_logits_batched(
    params: Mapping[str, Any],
    cfg: Any,
    data: Mapping[str, np.ndarray],
    *,
    batch_size: int = 128,
    kernel_ops: dict[str, Any] | None = None,
    sharding: Any = None,
) -> np.ndarray:
    """Run static-batch actor forward pass returning FP32 action logits `[N, 32]`."""
    import jax

    @jax.jit
    def _fwd(p: dict[str, Any], b: Mapping[str, Any]) -> jax.Array:
        return _fwd_logits(p, cfg, b, kernel_ops)

    n_tot = int(data["tok_pub"].shape[0])
    keys = [k for k in (*_DATA_KEYS, "tok_ext", "cand_feat") if k in data]
    p_clean, parts = {k: v for k, v in params.items() if not k.startswith("_")}, []
    for off in range(0, n_tot, batch_size):
        end = min(n_tot, off + batch_size)
        m, mb = end - off, {}
        for k in keys:
            a = data[k]
            if m == batch_size:
                mb[k] = np.ascontiguousarray(a[off:end])
            else:
                mb[k] = np.full(
                    (batch_size, *a.shape[1:]),
                    -1 if k == "desc_bk" else int(k == "legal_counts"),
                    a.dtype,
                )
                mb[k][:m] = a[off:end]
        lg = _fwd(p_clean, jax.device_put(mb, sharding) if sharding is not None else mb)
        parts.append(np.asarray(jax.device_get(lg), dtype=np.float32)[:m])
    return np.concatenate(parts, axis=0)


def predict_actor_probs_batched(
    params: Mapping[str, Any],
    cfg: Any,
    data: Mapping[str, np.ndarray],
    *,
    batch_size: int = 128,
    kernel_ops: dict[str, Any] | None = None,
    sharding: Any = None,
) -> np.ndarray:
    """Run static-batch masked actor forward pass returning exact FP32 probs `[N, 32]`."""
    lg = predict_actor_logits_batched(
        params, cfg, data, batch_size=batch_size, kernel_ops=kernel_ops, sharding=sharding
    ).astype(np.float64)
    lc = np.asarray(data["legal_counts"], dtype=np.int32).reshape(-1)
    valid = np.arange(lg.shape[-1], dtype=np.int32)[None, :] < lc[:, None]
    mlg = np.where(valid, lg, -1.0e30)
    mx = np.max(mlg, axis=-1, keepdims=True)
    ex = np.where(valid, np.exp(np.where(valid, lg - mx, -1.0e9)), 0.0)
    return (ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1.0e-30)).astype(np.float32)


def distill_actor_tpu(
    params: Mapping[str, Any],
    cfg: Any,
    ov_data: Mapping[str, np.ndarray],
    anc_data: Mapping[str, np.ndarray],
    distill_cfg: DistillConfig,
    *,
    eval_anc_data: Mapping[str, np.ndarray] | None = None,
    kernel_ops: dict[str, Any] | None = None,
    sharding: Any = None,
) -> DistillRunResult:
    """Run stratified 50/50 soft-target FKL + `g5120` anchor distillation on TPU or CPU."""
    import jax
    import jax.numpy as jnp

    if (mode := str(distill_cfg.mode)) not in DISTILL_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {DISTILL_MODES}")
    clean = {k: jnp.asarray(v) for k, v in params.items() if not k.startswith("_")}
    train_p = {k: v for k, v in clean.items() if is_trainable_param(k, mode)}
    frozen_p = {k: v for k, v in clean.items() if not is_trainable_param(k, mode)}
    if not train_p:
        raise ValueError(f"No trainable parameters matched mode={mode!r}")
    init_opt, upd_opt = _make_adamw_tx(distill_cfg)
    opt_state = init_opt(train_p)
    if sharding is not None:
        train_p, frozen_p, opt_state = jax.device_put((train_p, frozen_p, opt_state), sharding)

    @jax.jit
    def _step(tp: dict[str, Any], fp: dict[str, Any], st: Any, mb: Mapping[str, Any]) -> Any:
        def _loss(tc: dict[str, Any]) -> tuple[jax.Array, dict[str, jax.Array]]:
            lg = _fwd_logits({**fp, **tc}, cfg, mb, kernel_ops)
            loss, kr = masked_categorical_fkl_loss(
                lg, mb["target_q"], mb["legal_counts"], mb["weights"]
            )
            ov_m, f32 = mb["is_override"], jnp.float32
            wo = jnp.where(ov_m, mb["weights"], f32(0.0))
            okl = jnp.sum(wo * kr) / jnp.maximum(jnp.sum(wo), f32(1e-30))
            akl = jnp.sum(jnp.where(~ov_m, kr, f32(0.0))) / jnp.maximum(
                jnp.sum((~ov_m).astype(f32)), f32(1.0)
            )
            return loss, {"loss": loss, "ov_kl": okl, "anc_kl": akl}

        (_, met), grads = jax.value_and_grad(_loss, has_aux=True)(tp)
        upd, st_n = upd_opt(grads, st, tp)
        return {k: tp[k] + upd[k] for k in tp}, st_n, met

    ev_anc, bs = (anc_data if eval_anc_data is None else eval_anc_data), distill_cfg.batch_size
    k_ev, kl_stop = max(1, int(distill_cfg.eval_every_steps)), float(distill_cfg.anchor_kl_stop)
    tot_s = distill_cfg.epochs * max(1, math.ceil(int(ov_data["tok_pub"].shape[0]) / (bs // 2)))
    pkw = {"batch_size": bs, "kernel_ops": kernel_ops, "sharding": sharding}
    hist: list[dict[str, float]] = []
    # Snapshot initial p0 trainable weights (anchor_kl == 0.0) so early-stop on eval 1 rolls back safely.
    best_tp: dict[str, Any] = dict(train_p)
    best_akl = final_okl = final_akl = 0.0
    early, stop_r, steps = False, "completed", 0
    bkw = {"batch_size": bs, "epochs": distill_cfg.epochs, "lambda_anc": distill_cfg.lambda_anc}
    for mb in make_stratified_batches(ov_data, anc_data, seed=distill_cfg.seed, **bkw):
        mb_d = jax.device_put(mb, sharding) if sharding is not None else mb
        train_p, opt_state, met = _step(train_p, frozen_p, opt_state, mb_d)
        steps, final_okl = steps + 1, float(met["ov_kl"])
        rec = {
            "step": float(steps),
            "loss": float(met["loss"]),
            "ov_kl": final_okl,
            "batch_anc_kl": float(met["anc_kl"]),
        }
        if steps % k_ev == 0 or steps == tot_s:
            ps = predict_actor_probs_batched({**frozen_p, **train_p}, cfg, ev_anc, **pkw)
            final_akl = rec["eval_anc_kl"] = _mean_fkl_top1(ev_anc["target_q"], ps)[0]
            if final_akl > kl_stop:
                early, stop_r = True, "anchor_kl_exceeded"
                hist.append(rec)
                break
            best_tp, best_akl = dict(train_p), final_akl
        hist.append(rec)
    chosen = best_tp if early else train_p
    r = ({**frozen_p, **chosen}, mode, steps, early, stop_r, final_okl, final_akl, best_akl)
    return DistillRunResult(*r, tuple(hist))


def save_distilled_checkpoint(
    path: str | Path,
    params: Mapping[str, Any],
    cfg: Any,
    *,
    base_meta: Mapping[str, str] | None = None,
    git_sha: str = "unknown",
    step: int = 0,
    total_decisions: int = 0,
    mode: str = "full_actor",
    parent_ckpt: str = "",
    compute_canary: bool = True,
) -> str:
    """Save `save_bc_checkpoint`-compatible F32 safetensors checkpoint with canary logit hash."""
    import jax
    from hydra3_tpu.safetensors_io import compute_canary_logit_hash, save_safetensors_numpy

    np_dict = {
        k: np.ascontiguousarray(jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32)
        for k, v in params.items()
        if not k.startswith("_")
    }
    if bad := [k for k, a in np_dict.items() if not bool(np.all(np.isfinite(a)))]:
        raise ValueError(f"Non-finite parameter tensor {bad[0]!r} cannot be saved")
    meta = dict(base_meta) if base_meta is not None else {}
    meta.update({k: "true" if getattr(cfg, k) else "false" for k in (*_BOOL_M1, *_BOOL_M2)})
    meta["arch"], meta["wire_version"] = str(cfg.preset), str(int(cfg.wire_version))
    meta["max_events"], meta["backend"], meta["utility_mode"] = (
        str(int(cfg.max_events)),
        "tpu",
        "arena",
    )
    meta["opt_mode"], meta["use_muon"], meta["is_ema"] = "adamw", "false", "false"
    meta["wire_features_v2"], meta["distill_wave"] = "true", "r9_wave_b"
    meta["git_sha"], meta["ema_kind"] = str(git_sha), f"distill_r9_wave_b_{mode}"
    meta["distill_mode"], meta["step"], meta["gen"] = str(mode), str(int(step)), str(int(step))
    meta["total_decisions"] = str(int(total_decisions))
    if parent_ckpt:
        meta["parent_ckpt"] = str(parent_ckpt)
    for k, v in (
        ("privq_factorization_a", "false"),
        ("enable_dist_q_rank4", "false"),
        ("b1_norm_unseen", "true"),
        ("b1_norm_90", "exact_n_unseen"),
        ("b2_pos_weight", "1.0"),
    ):
        meta.setdefault(k, v)
    canary = compute_canary_logit_hash(np_dict, cfg) if compute_canary else ""
    if canary:
        meta["canary_logit_hash"] = canary
    save_safetensors_numpy(Path(path), np_dict, metadata=meta, privq_factorization_a=None, cfg=cfg)
    return canary
