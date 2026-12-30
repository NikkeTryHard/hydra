"""Report #8 Quantitative Decision Gates & Offline Bank Margin Geography Forensics.

Pure-FP64 NumPy + stdlib library and CLI (zero JAX/GPU/TPU/SciPy imports) implementing:
1. Order-4 league decision gate (Report #8 §5.2).
2. Order-5 nested probe & Gordan mistake-floor decision gate (Report #8 §5.3).
3. Live S7 search decision gate (Report #8 §5.5).
4. Operational margin geography & Horvitz-Thompson precision-warning forensics (§3.1).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

Z90_ONE_SIDED: float = NormalDist().inv_cdf(0.90)
ORDER5_ABS_MIN_UTILITY: float = 0.03
PRECISION_WARN_SHARE_THR: float = 0.50
PRECISION_WARN_MAX_DISAGREE: int = 5
PRECISION_WARNING_CODE: str = "PRECISION_WARNING"
_SPLITS = ("all", "inside_gate", "outside_gate", "threat")


def _z0(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _num(name: str, val: Any, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    out = _z0(float(val))
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if lo is not None and hi is not None and not (lo <= out <= hi):
        raise ValueError(f"{name} must lie in [{lo:g}, {hi:g}], got {out!r}")
    if lo is not None and out < lo:
        raise ValueError(f"{name} must be >= {lo:g}, got {out!r}")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be <= {hi:g}, got {out!r}")
    return out


def _nnint(name: str, val: Any, *, exact_int: bool = False) -> int:
    if exact_int:
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
        iv = int(val)
        if iv < 0:
            raise ValueError(f"{name} must be >= 0, got {iv!r}")
        return iv
    fv = _num(name, val, lo=0.0)
    iv = round(fv)
    if abs(fv - float(iv)) > 1.0e-6:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(iv)


def _as_map(obj: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return obj


def _req(mapping: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{ctx} missing required key {key!r}")
    return mapping[key]


def _ci90(name: str, delta: float, se: float) -> tuple[float, float, float]:
    d, s = _num(f"delta_{name}", delta), _num(f"se_{name}", se, lo=0.0)
    return d, _z0(d - Z90_ONE_SIDED * s), _z0(d + Z90_ONE_SIDED * s)


@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Structured verdict returned by Report #8 §§5.2, 5.3, and 5.5 decision gates."""

    gate: str
    action: str
    reason: str
    lcb90: float | None = None
    ucb90: float | None = None
    metrics: dict[str, float | str | bool | None] = field(default_factory=dict)


def evaluate_order4_gate(
    delta_strong2_1v3: float,
    se_strong2_1v3: float,
    delta_pooled: float,
    se_pooled: float,
    solo_active_exposure: float | None = None,
) -> GateVerdict:
    """Evaluate Report #8 §5.2 Order-4 league promotion gate."""
    d_s2, lcb, ucb = _ci90("strong2_1v3", delta_strong2_1v3, se_strong2_1v3)
    d_po, p_lcb, p_ucb = _ci90("pooled", delta_pooled, se_pooled)
    exp = (
        None if solo_active_exposure is None else _num("exp", solo_active_exposure, lo=0.0, hi=1.0)
    )
    m: dict[str, float | str | bool | None] = {"lcb90_pooled": p_lcb, "ucb90_pooled": p_ucb}
    m["solo_active_exposure"] = exp
    if d_s2 >= 1.0 and lcb > 0.0 and d_po > 0.0:
        act, rsn = "PROMOTE_LEAGUE", f"S2 {d_s2:+.3f}>=1, LCB {lcb:+.3f}>0, pool {d_po:+.3f}>0."
    elif (d_s2 >= 0.5 or lcb > 0.0) and d_po < -0.5:
        act, rsn = "REDUCE_POP_WEIGHT", f"Solo {d_s2:+.3f} (LCB {lcb:+.3f}), pool {d_po:+.3f}<-0.5."
    elif ucb < 0.0:
        act, rsn = "REJECT_MIXTURE", f"S2 1v3 UCB90 {ucb:+.3f}<0; reject mixture."
    elif abs(d_s2) < 0.5 and exp is not None and exp < 0.15:
        act, rsn = "FIX_EXPOSURE_FIRST", f"Flat {d_s2:+.3f}, solo exposure {exp:.1%}<15%."
    else:
        act, rsn = "RUN_CORR_VS_INDEP_AB", f"Inconclusive S2 {d_s2:+.3f} [{lcb:+.3f},{ucb:+.3f}]."
    return GateVerdict("order4", act, rsn, lcb, ucb, m)


def classify_gordan_floor_ratio(floor_ratio: float) -> tuple[str, str]:
    """Classify Gordan mistake floor ratio `R_floor = E_min / E_0` per Report #8 §5.3."""
    r = _num("floor_ratio", floor_ratio, lo=0.0, hi=1.0)
    if r < 0.20:
        return "NO_STRONG_READOUT_BARRIER", f"R_floor={r:.1%} (<20%): no strong barrier."
    if r <= 0.50:
        return "AMBIGUOUS_PRIORITIZE_OOS", f"R_floor={r:.1%} (20-50%): prioritize OOS."
    if r <= 0.70:
        return "MATERIAL_READOUT_RESTRICTION", f"R_floor={r:.1%} (>50%): material restriction."
    return "MOVE_BEYOND_READOUT_IF_REPLICATED", f"R_floor={r:.1%} (>70%): beyond readout if OOS."


def evaluate_order5_gate(
    delta_nl: float,
    se_nl: float,
    delta_trunk: float,
    se_trunk: float,
    delta_wire: float,
    se_wire: float,
    *,
    readout_oos_gain: float = 0.0,
    readout_oos_se: float = 0.0,
    floor_ratio: float | None = None,
) -> GateVerdict:
    """Evaluate Report #8 §5.3 Order-5 `L_6 -> N_6 -> R_6 -> R_8` & Gordan floor gate."""
    d_nl, l_nl, u_nl = _ci90("nl", delta_nl, se_nl)
    d_tr, l_tr, u_tr = _ci90("trunk", delta_trunk, se_trunk)
    d_wi, l_wi, u_wi = _ci90("wire", delta_wire, se_wire)
    d_ro, l_ro, u_ro = _ci90("readout_oos", readout_oos_gain, readout_oos_se)
    f_info = None if floor_ratio is None else classify_gordan_floor_ratio(floor_ratio)
    c_nl, c_tr, c_wi = d_nl, d_nl + d_tr, d_nl + d_tr + d_wi
    net_nl = max(c_nl, 0.0)
    net_tr = max(c_tr - max(0.0, c_nl), 0.0)
    net_wi = max(c_wi - max(0.0, c_nl, c_tr), 0.0)
    net_tot = max(0.0, c_nl, c_tr, c_wi)
    sh_nl, sh_tr, sh_wi = (
        (x / net_tot if net_tot > 0.0 else 0.0) for x in (net_nl, net_tr, net_wi)
    )
    m: dict[str, float | str | bool | None] = {"lcb90_readout": l_ro, "share_nl": sh_nl}
    m |= {"share_trunk": sh_tr, "share_wire": sh_wi, "total_probe_gain": _z0(c_wi)}
    m |= {"net_nl": net_nl, "net_trunk": net_tr, "net_wire": net_wi, "net_probe_gain": net_tot}
    m |= {"lcb90_nl": l_nl, "lcb90_trunk": l_tr, "lcb90_wire": l_wi}
    m |= {
        "floor_ratio": None
        if floor_ratio is None
        else _num("floor_ratio", floor_ratio, lo=0.0, hi=1.0)
    }
    m["floor_band"] = None if f_info is None else f_info[0]
    l_sel: float | None = None
    u_sel: float | None = None
    if d_ro >= ORDER5_ABS_MIN_UTILITY and l_ro > 0.0:
        act, l_sel, u_sel = "TRY_256D_READOUT", l_ro, u_ro
        rsn = f"Readout OOS {d_ro:+.4f}>=0.03 (LCB90 {l_ro:+.4f}>0); try 256-D readout first."
    else:
        st = (
            (net_nl, d_nl, 0, 0.30, sh_nl, l_nl, u_nl, "COMPACT_SCORER"),
            (net_tr, d_tr, 1, 0.30, sh_tr, l_tr, u_tr, "COMPACT_BACKBONE"),
            (net_wi, d_wi, 2, 0.20, sh_wi, l_wi, u_wi, "FRESH_WIRE8"),
        )
        ok = [
            x
            for x in st
            if x[4] + 1.0e-12 >= x[3]
            and x[0] + 1.0e-12 >= ORDER5_ABS_MIN_UTILITY
            and x[1] >= ORDER5_ABS_MIN_UTILITY
            and x[5] > 0.0
        ]
        if ok:
            n_w, d_w, _, thr, sh_w, l_sel, u_sel, act = min(ok, key=lambda x: (-x[0], x[2]))
            rsn = f"{act}: net {n_w:+.4f} (d={d_w:+.4f}), share {sh_w:.1%}>={thr:.0%}, LCB {l_sel:+.4f}."
        else:
            act, rsn = "KEEP_ARCH_IMPROVE_LEAGUE", "No probe clears net peak + share + LCB90>0."
    full_rsn = rsn if f_info is None else f"{rsn} {f_info[1]}"
    return GateVerdict("order5", act, full_rsn, l_sel, u_sel, m)


def evaluate_live_s7_gate(
    delta_strong2: float,
    se_strong2: float,
    delta_pooled: float,
    se_pooled: float,
    delta_mortal: float,
    se_mortal: float,
    *,
    delta_epsilon: float | None = None,
    delta_h711: float | None = None,
) -> GateVerdict:
    """Evaluate Report #8 §5.5 Live-S7 search promotion gate."""
    d_s2, l_s2, u_s2 = _ci90("strong2", delta_strong2, se_strong2)
    d_po, l_po, u_po = _ci90("pooled", delta_pooled, se_pooled)
    d_mo, l_mo, u_mo = _ci90("mortal", delta_mortal, se_mortal)
    d_ep = None if delta_epsilon is None else _num("delta_epsilon", delta_epsilon)
    d_h7 = None if delta_h711 is None else _num("delta_h711", delta_h711)
    if d_ep is not None and d_h7 is not None:
        lo_s2, hi_s2 = min(d_ep, d_h7) - 1.0e-6, max(d_ep, d_h7) + 1.0e-6
        if not (lo_s2 <= d_s2 <= hi_s2):
            raise ValueError(
                f"delta_strong2={d_s2:+.4f} inconsistent with epsilon={d_ep:+.4f}, h711={d_h7:+.4f}"
            )
    both_neg = d_ep is not None and d_h7 is not None and d_ep < 0.0 and d_h7 < 0.0
    mortal_sig = d_mo > 1.0 and l_mo > 0.0
    mortal_mismatch = mortal_sig and (d_s2 < 0.0 or (d_s2 < 0.5 and (d_mo - d_s2) >= 1.5))
    m: dict[str, float | str | bool | None] = {"lcb90_pooled": l_po, "ucb90_pooled": u_po}
    m |= {"lcb90_mortal": l_mo, "ucb90_mortal": u_mo, "delta_epsilon": d_ep, "delta_h711": d_h7}
    if d_s2 >= 2.0 and d_po >= 1.5 and l_s2 > 0.0 and l_po > 0.0:
        act, rsn = "LAUNCH_FLYWHEEL_CYCLE", f"S2 {d_s2:+.3f}>=2, pool {d_po:+.3f}>=1.5 (LCB>0)."
    elif mortal_mismatch:
        act, rsn = (
            "MORTAL_ONLY_MISMATCH",
            f"Mortal {d_mo:+.3f} (LCB {l_mo:+.3f}>0) vs S2 {d_s2:+.3f}.",
        )
    elif both_neg or u_s2 < 0.0 or d_s2 <= -0.5:
        act, rsn = "FIX_DECISION_RULE", f"Negative S2 ({d_s2:+.3f}, UCB {u_s2:+.3f}); fix rule."
    elif d_s2 >= 0.5:
        act, rsn = "TARGET_DISAGREEMENT_AUDITS", f"Unconfirmed (S2 {d_s2:+.3f}, pool {d_po:+.3f})."
    else:
        act, rsn = "INVESTIGATE_SHORTLIST_AND_ROLLOUT", f"Near-zero S2 {d_s2:+.3f}."
    return GateVerdict("live_s7", act, rsn, l_s2, u_s2, m)


@dataclass(frozen=True, slots=True)
class ComparisonGeography:
    """Operational margin means and HT concentration for one paired comparison."""

    label: str
    threat_inside_mean: float
    calm_inside_mean: float
    threat_outside_mean: float
    ht_all_gain: float
    ht_inside_contrib: float
    ht_outside_contrib: float
    ht_conservation_err: float
    inside_disagreements: int
    outside_disagreements: int
    outside_share_of_ht_gain: float | None
    precision_warning: bool
    warning_code: str | None
    warning_reason: str | None


@dataclass(frozen=True, slots=True)
class MarginGeographyReport:
    """Report #8 §3.1 operational margin geography and HT precision-warning report."""

    n_total: int
    n_inside_gate: int
    n_outside_gate: int
    n_threat_inside: int
    n_calm_inside: int
    n_threat_outside: int
    n_calm_outside: int
    n_extended_threat_gate: int | None
    ht_stratum_weights: tuple[float, float, float]
    ht_inside_weight_share: float
    ht_outside_weight_share: float
    oracle: ComparisonGeography
    ep_compare: ComparisonGeography | None
    precision_warnings: tuple[str, ...]


def _u120(split: Mapping[str, Any], name: str) -> float:
    for key in ("paired_decision_utility_delta", "pl120_delta"):
        if split.get(key) is not None:
            return _num(f"{name}.{key}", split[key])
    if split.get("delta") is not None:
        return _z0(120.0 * _num(f"{name}.delta", split["delta"]))
    raise ValueError(f"Split {name!r} lacks paired_decision_utility_delta/pl120_delta/delta")


def _weights(raw: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 3:
        raise ValueError(f"{name} must be a sequence of exactly 3 positive HT stratum weights")
    w0, w1, w2 = _num(f"{name}[0]", raw[0]), _num(f"{name}[1]", raw[1]), _num(f"{name}[2]", raw[2])
    if min(w0, w1, w2) <= 0.0:
        raise ValueError(f"{name} entries must all be > 0, got {(w0, w1, w2)}")
    return (w0, w1, w2)


def _views(doc: Mapping[str, Any], name: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if "bank_mixture" not in doc or "ht_deployment" not in doc:
        raise ValueError(f"{name} missing required 'bank_mixture' or 'ht_deployment'")
    bm, ht = _as_map(doc["bank_mixture"], f"{name}.bm"), _as_map(doc["ht_deployment"], f"{name}.ht")
    for k in _SPLITS:
        if k not in bm or k not in ht:
            raise ValueError(f"{name} missing required split {k!r}")
        _as_map(bm[k], f"{name}.bm.{k}")
        _as_map(ht[k], f"{name}.ht.{k}")
    return bm, ht


def _recover_counts(
    bm: Mapping[str, Any], ht: Mapping[str, Any], w: tuple[float, float, float]
) -> tuple[int, int, int, int, int, int, int]:
    w0, w1, w2 = w
    n_all, n_in, n_out, n_thr = (_nnint(k, _req(bm[k], "n_total", f"bm.{k}")) for k in _SPLITS)
    if n_in + n_out != n_all or n_in <= 0 or n_out <= 0 or not (0 < n_thr <= n_all):
        raise ValueError(f"Invalid counts: {(n_all, n_in, n_out, n_thr)}")
    w_in, cands = float(n_in) * w0, []
    if abs(w2 - w1) > 1.0e-12:
        dr_a, dr_i, dr_o = (
            _num(f"ht.{k}.dr", _req(ht[k], "disagree_rate", f"ht.{k}"), lo=0.0, hi=1.0)
            for k in _SPLITS[:3]
        )
        m_a, m_i, m_o = (_u120(ht[k], f"ht.{k}") for k in _SPLITS[:3])
        for vi, vo, va in ((dr_i, dr_o, dr_a), (m_i, m_o, m_a)):
            if abs(va - vo) > 1.0e-9 * max(1.0, abs(vi), abs(vo), abs(va)):
                cands.append((n_out * w2 - w_in * (vi - va) / (va - vo)) / (w2 - w1))
        bm_o = _num(
            "bm.out.dr", _req(bm["outside_gate"], "disagree_rate", "bm.out"), lo=0.0, hi=1.0
        )
        if dr_o > 1.0e-12 and bm_o > 1.0e-12:
            cands.append((n_out * w2 - w1 * n_out * (bm_o / dr_o)) / (w2 - w1))
    if abs(w1 - w0) > 1.0e-12:
        dr_t = _num("ht.thr.dr", _req(ht["threat"], "disagree_rate", "ht.threat"), lo=0.0, hi=1.0)
        d_t = _nnint("td", _req(bm["threat"], "n_disagree", "bm.threat"))
        d_o = _nnint("od", _req(bm["outside_gate"], "n_disagree", "bm.outside_gate"))
        if dr_t > 1.0e-12 and d_t >= d_o:
            cands.append(((w0 * (d_t - d_o) + w1 * d_o) / dr_t - w0 * n_thr) / (w1 - w0))
    if not cands:
        raise ValueError("Cannot uniquely identify outside-gate threat count from degenerate JSON")
    c_arr = np.asarray(cands, dtype=np.float64)
    if float(np.max(c_arr) - np.min(c_arr)) > 1.0e-2:
        raise ValueError(f"Inconsistent outside-gate threat count estimates: {cands!r}")
    n1 = float(np.median(c_arr))
    n_ot = round(n1)
    if abs(n1 - float(n_ot)) > 1.0e-2:
        raise ValueError(f"Recovered non-integer outside-gate threat count: {n1:.6f}")
    n_oc, n_it, n_ic = n_out - n_ot, n_thr - n_ot, n_in - (n_thr - n_ot)
    if min(n_ot, n_it, n_ic) <= 0 or n_oc < 0:
        raise ValueError(f"Invalid region counts: {(n_it, n_ic, n_ot, n_oc)}")
    return n_all, n_in, n_out, n_it, n_ic, n_ot, n_oc


def _compare_geo(
    label: str,
    bm: Mapping[str, Any],
    ht: Mapping[str, Any],
    cnt: tuple[int, int, int, int, int, int, int],
    w: tuple[float, float, float],
    w_sh: float,
    w_md: int,
) -> ComparisonGeography:
    n_all, n_in, n_out, n_it, n_ic, n_ot, n_oc = cnt
    w0, w1, w2 = w
    bm_nt = tuple(_nnint(k, _req(bm[k], "n_total", f"{label}.bm.{k}")) for k in _SPLITS)
    ht_nt = tuple(_nnint(k, _req(ht[k], "n_total", f"{label}.ht.{k}")) for k in _SPLITS)
    if bm_nt != (n_all, n_in, n_out, n_it + n_ot) or ht_nt != bm_nt:
        raise ValueError(f"{label} root counts mismatch: bm={bm_nt}, ht={ht_nt}")
    bm_nd = tuple(_nnint(k, _req(bm[k], "n_disagree", f"{label}.bm.{k}")) for k in _SPLITS)
    ht_nd = tuple(_nnint(k, _req(ht[k], "n_disagree", f"{label}.ht.{k}")) for k in _SPLITS)
    if (
        bm_nd != ht_nd
        or bm_nd[1] + bm_nd[2] != bm_nd[0]
        or bm_nd[3] < bm_nd[2]
        or bm_nd[1] > n_in
        or bm_nd[2] > n_out
        or bm_nd[3] > n_it + n_ot
        or (bm_nd[3] - bm_nd[2]) > bm_nd[1]
    ):
        raise ValueError(f"{label} disagreement counts inconsistent: bm={bm_nd}, ht={ht_nd}")
    in_d, out_d = ht_nd[1], ht_nd[2]

    bm_all = _u120(bm["all"], f"{label}.bm.all")
    bm_in = _u120(bm["inside_gate"], f"{label}.bm.in")
    bm_out = _u120(bm["outside_gate"], f"{label}.bm.out")
    bm_thr = _u120(bm["threat"], f"{label}.bm.thr")
    if abs((n_in * bm_in + n_out * bm_out) - n_all * bm_all) > 1.0e-8 * max(
        1.0, abs(n_all * bm_all)
    ):
        raise ValueError(f"{label} bank_mixture inside+outside partition conservation failed")
    s_ot = n_out * bm_out
    s_it = (n_it + n_ot) * bm_thr - s_ot
    s_ic = n_in * bm_in - s_it

    w_in, w_out = n_in * w0, n_ot * w1 + n_oc * w2
    ht_all = _u120(ht["all"], f"{label}.ht.all")
    ht_in_v = _u120(ht["inside_gate"], f"{label}.ht.in")
    ht_out_v = _u120(ht["outside_gate"], f"{label}.ht.out")
    if abs(bm_in - ht_in_v) > 1.0e-8 * max(1.0, abs(ht_in_v)):
        raise ValueError(f"{label} inside_gate bm vs ht mismatch (diff={abs(bm_in - ht_in_v):.3e})")
    if abs((w1 * s_ot) / w_out - ht_out_v) > 1.0e-8 * max(1.0, abs(ht_out_v)):
        raise ValueError(f"{label} outside-gate calm zero-change mismatch on ht.outside_gate")
    ht_ic = _z0((w_in / (w_in + w_out)) * ht_in_v)
    ht_oc = _z0((w_out / (w_in + w_out)) * ht_out_v)
    cerr = abs((ht_ic + ht_oc) - ht_all)
    if cerr > 1.0e-8 * max(1.0, abs(ht_all)):
        raise ValueError(f"{label} HT conservation error {cerr:.3e} exceeded tolerance")
    ht_thr = _u120(ht["threat"], f"{label}.ht.thr")
    ht_rec = (w0 * s_it + w1 * s_ot) / (n_it * w0 + n_ot * w1)
    if abs(ht_rec - ht_thr) > 1.0e-8 * max(1.0, abs(ht_thr)):
        raise ValueError(f"{label} outside-gate calm zero-change diff={abs(ht_rec - ht_thr):.3e}")

    osh = None if abs(ht_all) <= 1.0e-15 else _z0(ht_oc / ht_all)
    warn = 0 < out_d <= w_md and abs(ht_oc) > 1.0e-15 and abs(ht_oc) >= w_sh * abs(ht_all)
    code = PRECISION_WARNING_CODE if warn else None
    w_rsn: str | None = None
    if warn:
        noun = "action" if out_d == 1 else "actions"
        if osh is None:
            w_rsn = f"{code} ({label}): outside contrib ({ht_oc:+.5f}) from {out_d} {noun} dominates near-zero HT delta ({ht_all:+.5f})."
        elif osh >= 0.0:
            w_rsn = f"{code} ({label}): {osh:.1%} of HT delta ({ht_oc:+.5f}/{ht_all:+.5f}) from {out_d} {noun}."
        else:
            w_rsn = f"{code} ({label}): {osh:+.1%} ({abs(osh):.1%} opposing magnitude) of HT delta ({ht_oc:+.5f}/{ht_all:+.5f}) from {out_d} {noun}."
    means = (_z0(s_it / n_it), _z0(s_ic / n_ic), _z0(s_ot / n_ot))
    hts = (_z0(ht_all), ht_ic, ht_oc, cerr, in_d, out_d, osh, warn, code, w_rsn)
    return ComparisonGeography(label, *means, *hts)


def analyze_operational_margin_geography(
    diagnose_gap_json: Mapping[str, Any],
    ep_compare_json: Mapping[str, Any] | None = None,
    *,
    ladder_key: str = "Delta_total_base_to_oracle",
    precision_warn_share: float = PRECISION_WARN_SHARE_THR,
    precision_warn_max_disagree: int = PRECISION_WARN_MAX_DISAGREE,
) -> MarginGeographyReport:
    """Reconstruct Report #8 §3.1 operational margin geography and HT precision warnings."""
    doc = _as_map(diagnose_gap_json, "diagnose_gap_json")
    w_sh = _num("precision_warn_share", precision_warn_share, lo=0.0, hi=1.0)
    w_md = _nnint("precision_warn_max_disagree", precision_warn_max_disagree, exact_int=True)
    n_hard: int | None = None
    if "stage1_telescopic" in doc:
        s1 = _as_map(doc["stage1_telescopic"], "stage1_telescopic")
        w = _weights(s1.get("ht_stratum_weights"), "stage1_telescopic.ht_stratum_weights")
        lad = _as_map(s1.get("ladder"), "stage1_telescopic.ladder")
        if ladder_key not in lad:
            raise ValueError(f"stage1_telescopic.ladder missing entry {ladder_key!r}")
        entry = _as_map(lad[ladder_key], ladder_key)
        ora_bm, ora_ht = _views(entry, f"ladder.{ladder_key}")
        if ladder_key == "Delta_total_base_to_oracle":
            p_label = "Base -> oracle"
        elif (
            isinstance(entry.get("from"), str)
            and isinstance(entry.get("to"), str)
            and entry["from"]
            and entry["to"]
        ):
            p_label = f"{entry['from']} -> {entry['to']}"
        else:
            p_label = ladder_key
        rungs = s1.get("rungs")
        m0 = rungs.get("M0_base") if isinstance(rungs, Mapping) else None
        if isinstance(m0, Mapping) and m0.get("n_hard") is not None:
            n_hard = _nnint("M0_base.n_hard", m0["n_hard"])
    else:
        w = _weights(doc.get("ht_stratum_weights"), "ht_stratum_weights")
        ora_bm, ora_ht = _views(doc, "diagnose_gap_json")
        p_label = "Primary comparison"

    cnt = _recover_counts(ora_bm, ora_ht, w)
    n_ext: int | None = None
    if n_hard is not None:
        if not (cnt[1] <= n_hard <= cnt[1] + cnt[5]):
            raise ValueError(
                f"M0_base.n_hard={n_hard} outside valid range [{cnt[1]}, {cnt[1] + cnt[5]}]"
            )
        n_ext = n_hard - cnt[1]
    w_in, w_out = cnt[1] * w[0], cnt[5] * w[1] + cnt[6] * w[2]
    ora = _compare_geo(p_label, ora_bm, ora_ht, cnt, w, w_sh, w_md)
    ep_g: ComparisonGeography | None = None
    if ep_compare_json is not None:
        ep_m = _as_map(ep_compare_json, "ep_compare_json")
        if "ht_stratum_weights" in ep_m:
            ep_w = _weights(ep_m["ht_stratum_weights"], "ep.ht_stratum_weights")
            if not bool(np.allclose(ep_w, w, rtol=1.0e-9, atol=1.0e-9)):
                raise ValueError(f"EP HT stratum weights {ep_w} != diagnose_gap weights {w}")
        ep_bm, ep_ht = _views(ep_m, "ep_compare_json")
        ep_g = _compare_geo("4-D EP vs raw", ep_bm, ep_ht, cnt, w, w_sh, w_md)
    warns = tuple(g.warning_reason for g in (ora, ep_g) if g is not None and g.warning_reason)
    wt = w_in + w_out
    return MarginGeographyReport(*cnt, n_ext, w, w_in / wt, w_out / wt, ora, ep_g, warns)


def format_margin_geography_markdown(report: MarginGeographyReport) -> str:
    """Format Report #8 §3.1 margin geography & HT precision warnings as Markdown."""
    r, (w0, w1, w2) = report, report.ht_stratum_weights
    ext = "" if r.n_extended_threat_gate is None else f", ext={r.n_extended_threat_gate}"
    cs = (r.oracle,) if r.ep_compare is None else (r.oracle, r.ep_compare)
    rows = (
        ("Threat, margin < 2", r.n_threat_inside, [c.threat_inside_mean for c in cs]),
        ("Calm, margin < 2", r.n_calm_inside, [c.calm_inside_mean for c in cs]),
        ("Threat, outside ordinary gate", r.n_threat_outside, [c.threat_outside_mean for c in cs]),
    )
    lines = [
        "### Report #8 §3.1 Operational Margin Geography",
        f"- Bank roots: `total={r.n_total}`, `inside_gate={r.n_inside_gate}` (`threat={r.n_threat_inside}`, `calm={r.n_calm_inside}`), `outside_gate={r.n_outside_gate}` (`threat={r.n_threat_outside}`, `calm={r.n_calm_outside}`{ext})",
        f"- HT weights: `({w0:.6f}, {w1:.6f}, {w2:.6f})` -> `inside={r.ht_inside_weight_share:.2%}`, `outside={r.ht_outside_weight_share:.2%}`",
        "",
        f"| Operational region | Roots | {' | '.join(c.label for c in cs)} |",
        f"|---|---:|{'|'.join('---:' for _ in cs)}|",
        *(f"| {lbl} | {n} | {' | '.join(f'{v:+.4f}' for v in vals)} |" for lbl, n, vals in rows),
        "",
        "| Comparison | HT total | Inside contrib | Outside contrib | Inside dis | Outside dis | Outside share | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in cs:
        sh = "n/a" if g.outside_share_of_ht_gain is None else f"{g.outside_share_of_ht_gain:.1%}"
        lines.append(
            f"| {g.label} | {g.ht_all_gain:+.6f} | {g.ht_inside_contrib:+.5f} | {g.ht_outside_contrib:+.5f} | {g.inside_disagreements} | {g.outside_disagreements} | {sh} | `{g.warning_code or 'OK'}` |"
        )
    if r.precision_warnings:
        lines.extend(["", *(f"- {msg}" for msg in r.precision_warnings)])
    return "\n".join(lines)


def _load_obj(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected top-level JSON object in {path}")
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Report #8 offline bank margin-geography audit."""
    ap = argparse.ArgumentParser(description="Report #8 offline bank margin-geography & gate CLI.")
    ap.add_argument("--diagnose-gap", type=Path, required=True)
    ap.add_argument("--ep-compare", type=Path, default=None)
    ap.add_argument("--ladder-key", default="Delta_total_base_to_oracle")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    ep = None if args.ep_compare is None else _load_obj(args.ep_compare)
    rep = analyze_operational_margin_geography(
        _load_obj(args.diagnose_gap), ep, ladder_key=args.ladder_key
    )
    out = (
        json.dumps(asdict(rep), indent=2, allow_nan=False)
        if args.json
        else format_margin_geography_markdown(rep)
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
