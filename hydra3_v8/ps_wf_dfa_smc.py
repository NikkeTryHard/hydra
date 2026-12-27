"""Wave-126H Upgrade #2: 2-Stage Persistent Greedy Waste-Free Marked-DFA SMC (`PS-WF-DFA`).

Pure FP64 NumPy (zero JAX/Torch/SciPy): adaptive ESS tempering, Waste-Free systematic resampling,
pi-reversible locally-balanced g(t)=sqrt(t) conserved tile-pair swaps, exact 2-stage balance-
heuristic MIS, and Dau & Chopin Waste-Free SMC incremental pool scoring.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

NUM_ZONES: int = 4
_Z1: np.ndarray = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
_Z2: np.ndarray = np.array([1, 2, 3, 2, 3, 3], dtype=np.int64)
_REAL_T = (int, float, np.integer, np.floating)
_INF: float = math.inf
_DBL_MAX: float = float(np.finfo(np.float64).max)
_HALF_DBL_MAX: float = 0.5 * _DBL_MAX
_INT32_MAX: int = 2_147_483_647
_UINT64_MAX: int = (1 << 64) - 1
_INT64_MAX_U64: np.uint64 = np.uint64(np.iinfo(np.int64).max)
_EXP_FLOOR: float = -708.0
_MAX_CPP_WF_SWAP_FACES: int = 34
_LOG_FACT: np.ndarray = np.concatenate((np.zeros(1), np.cumsum(np.log(np.arange(1, 1025.0)))))
_CPP_WFS_IMPORT_LOCK = threading.Lock()
_CPP_WFS_TRIED_IMPORT: bool = False
_MISSING: object = object()


def _get_cpp_wf_swap_batch() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
    """Return `_mahcu_tpu_ext.wf_swap_rejuv_batch` when enabled and available, else None."""
    if os.environ.get("HYDRA3_DISABLE_CPP_WF_SWAP", "0") == "1":
        return None
    global _CPP_WFS_TRIED_IMPORT
    mod = sys.modules.get("_mahcu_tpu_ext", _MISSING)
    if mod is None:
        return None
    if mod is not _MISSING:
        fn = getattr(mod, "wf_swap_rejuv_batch", None)
        if callable(fn):
            return fn
    elif _CPP_WFS_TRIED_IMPORT:
        return None
    with _CPP_WFS_IMPORT_LOCK:
        mod = sys.modules.get("_mahcu_tpu_ext", _MISSING)
        if mod is _MISSING:
            if _CPP_WFS_TRIED_IMPORT:
                return None
            repo_root = Path(__file__).resolve().parents[1]
            for cand in (
                repo_root / "hydra3_tpu",
                repo_root / "build" / "hydra3-tpu",
                repo_root / "hydra3_tpu" / "cpp" / "build",
            ):
                if cand.is_dir() and str(cand) not in sys.path:
                    sys.path.append(str(cand))
            try:
                mod = importlib.import_module("_mahcu_tpu_ext")
            except ImportError:
                _CPP_WFS_TRIED_IMPORT = True
                return None
        if mod is None:
            return None
        fn = getattr(mod, "wf_swap_rejuv_batch", None)
        return fn if callable(fn) else None


def _chk_int(v: object, nm: str, lo: int, hi: int | None = None) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise TypeError(f"{nm} must be int, got {type(v).__name__}")
    out = int(v)
    if out < lo or (hi is not None and out > hi):
        raise ValueError(f"{nm} out of bounds: {out}")
    return out


def _chk_f(
    v: object, nm: str, lo: float = -_INF, hi: float = _INF, op: str = "[]", neginf: bool = False
) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, _REAL_T):
        raise TypeError(f"{nm} must be real, got {type(v).__name__}")
    x = float(v)
    if neginf and math.isinf(x) and x < 0.0:
        return -_INF
    bad = (not math.isfinite(x)) or ((x <= lo) if op[0] == "(" else (x < lo))
    if bad or ((x >= hi) if op[1] == ")" else (x > hi)):
        raise ValueError(f"{nm} invalid: {v!r}")
    return x


def _arr_f64(arr: object, nm: str, nd: tuple[int, ...], neginf: bool = True) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{nm} must be real numeric, got {raw.dtype}")
    out = raw.astype(np.float64, copy=False)
    if out.ndim not in nd or out.size == 0:
        raise ValueError(f"{nm} must be non-empty with ndim in {nd}, got {out.shape}")
    bad = np.any(np.isnan(out) | np.isposinf(out)) if neginf else (not np.all(np.isfinite(out)))
    if bool(bad):
        raise ValueError(f"{nm} contains disallowed non-finite entries")
    return out


def _val_prob(probs: object, nm: str) -> np.ndarray:
    p = _arr_f64(probs, nm, (1,), False)
    tot = float(np.sum(p))
    if bool(np.any(p < 0.0)) or not math.isfinite(tot) or abs(tot - 1.0) > 1.0e-6:
        raise ValueError(f"{nm} must be non-negative and sum to 1 within 1e-6")
    return np.asarray(p / tot, dtype=np.float64)


def _val_ap(
    al: object, lp_in: object, beta: float
) -> tuple[np.ndarray, np.dtype, np.ndarray, float]:
    raw = np.asarray(al)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"alloc must be integer, got {raw.dtype}")
    if raw.dtype == np.uint64 and bool(np.any(raw > _INT64_MAX_U64)):
        raise ValueError("alloc exceeds int64 range")
    if raw.ndim != 2 or raw.shape[0] != NUM_ZONES or raw.shape[1] < 1 or bool(np.any(raw < 0)):
        raise ValueError(f"alloc must be non-negative (4, F) with F >= 1, got {raw.shape}")
    lp = _arr_f64(lp_in, "log_pot", (2,), False)
    if lp.shape != raw.shape:
        raise ValueError(f"log_pot shape {lp.shape} != alloc shape {raw.shape}")
    return raw.astype(np.int64, copy=True), raw.dtype, lp, _chk_f(beta, "beta", 0.0)


def _coerce_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(None if rng is None else _chk_int(rng, "rng", 0))


def _safe_scalar_diff(a: float, b: float) -> float:
    hd = 0.5 * a - 0.5 * b
    return _INF if hd > _HALF_DBL_MAX else (-_INF if hd < -_HALF_DBL_MAX else a - b)


def _safe_sub(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    sa, sb = np.where(m, a, 0.0), np.where(m, b, 0.0)
    if bool(np.any(np.abs(0.5 * sa - 0.5 * sb) > _HALF_DBL_MAX)):
        raise ValueError("log-weight difference overflowed FP64")
    with np.errstate(over="ignore"):
        d = sa - sb
    if bool(np.any(m & (~np.isfinite(d)))):
        raise ValueError("log-weight difference overflowed FP64")
    return np.asarray(np.where(m, d, -_INF), dtype=np.float64)


def _logaddexp_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    fin = np.isfinite(hi)
    s_hi = np.where(fin, hi, 0.0)
    act = fin & (lo >= (s_hi + _EXP_FLOOR))
    diff = np.where(act, np.where(act, lo, s_hi) - s_hi, -_INF)
    inc = np.log1p(np.where(act, np.exp(np.where(act, diff, 0.0)), 0.0))
    return np.asarray(np.where(fin, s_hi + inc, -_INF), dtype=np.float64)


def _softmax_ess(log_w: np.ndarray) -> tuple[np.ndarray, float, float]:
    fin = np.isfinite(log_w)
    n_a = int(np.count_nonzero(fin))
    if n_a == 0:
        return np.zeros_like(log_w, dtype=np.float64), 0.0, -_INF
    vals = log_w[fin]
    m = float(np.max(vals))
    keep = vals >= (m + _EXP_FLOOR)
    sh = np.where(keep, np.where(keep, vals, m) - m, -_INF)
    ex = np.where(keep, np.exp(np.where(keep, sh, 0.0)), 0.0)
    s = float(np.sum(ex))
    wa, w = ex / s, np.zeros_like(log_w, dtype=np.float64)
    w[fin] = wa
    ess = min(float(n_a), max(1.0, 1.0 / float(np.sum(wa * wa))))
    lse = m + math.log(s)
    return w, ess, lse if math.isfinite(lse) else m


def _log_fact_sum(arr: np.ndarray) -> float:
    if int(np.min(arr)) >= 0 and int(np.max(arr)) < _LOG_FACT.size:
        return float(np.sum(_LOG_FACT[arr]))
    return float(sum(math.lgamma(int(v) + 1) for v in arr.ravel().tolist()))


def _col_supply_log_fact(h: np.ndarray) -> float:
    if int(np.max(h)) <= 255:
        return float(np.sum(_LOG_FACT[np.sum(h, axis=0)]))
    return float(
        sum(
            math.lgamma(sum(int(h[z, f]) for z in range(NUM_ZONES)) + 1)
            for f in range(int(h.shape[1]))
        )
    )


def _apply_swap(h: np.ndarray, pi: int, f1: int, f2: int) -> np.ndarray:
    c = h.copy()
    z1, z2 = int(_Z1[pi]), int(_Z2[pi])
    c[[z1, z2], [f1, f2]] -= 1
    c[[z1, z2], [f2, f1]] += 1
    return c


def _state_energy(
    h: np.ndarray, lp: np.ndarray, bf: float, lsf: float, efn: Callable[[np.ndarray], float] | None
) -> tuple[float, float, float, float]:
    lm = lsf - _log_fact_sum(h)
    nl = 0.0 if efn is None else _chk_f(efn(h.copy()), "efn", neginf=True)
    if nl == -_INF:
        return -_INF, lm, -_INF, -_INF
    if bf == 0.0:
        return lm, lm, nl, nl
    nz = h > 0
    with np.errstate(over="ignore", invalid="ignore"):
        lin = float(np.sum(h[nz].astype(np.float64) * lp[nz])) if bool(np.any(nz)) else 0.0
        en = lin + nl
        lt = lm + bf * en
    if not (math.isfinite(lin) and math.isfinite(en) and math.isfinite(lt)):
        raise ValueError("allocation log-target overflowed FP64")
    return lt, lm, en, nl


class TemperingBetaResult(NamedTuple):
    beta: float
    weights: np.ndarray
    ess: float
    ess_target: float


def bisect_tempering_beta_np(
    log_w: np.ndarray, target_ess_frac: float = 0.5
) -> TemperingBetaResult:
    """Bisect beta in (0, 1] so ESS(softmax(beta * log_w)) hits target_ess_frac * N_alive."""
    lw = _arr_f64(log_w, "log_w", (1,))
    frac = _chk_f(target_ess_frac, "target_ess_frac", 0.0, 1.0, "(]")
    fin = np.isfinite(lw)
    n_a = int(np.count_nonzero(fin))
    if n_a == 0:
        raise ValueError("log_w must contain at least one finite entry")
    tgt, vals = max(1.0, frac * float(n_a)), lw[fin]
    hi_v, lo_v = float(np.max(vals)), float(np.min(vals))
    hspan = 0.5 * hi_v - 0.5 * lo_v
    if hspan == 0.0 or n_a == 1:
        w0 = np.where(fin, 1.0 / float(n_a), 0.0)
        return TemperingBetaResult(1.0, w0, float(n_a), tgt)
    w1, e1, _ = _softmax_ess(lw)
    if e1 >= tgt:
        return TemperingBetaResult(1.0, w1, e1, tgt)
    u = (0.5 * vals - 0.5 * hi_v) / hspan

    def _eval_a(alpha: float) -> tuple[np.ndarray, float]:
        with np.errstate(over="ignore", under="ignore"):
            wa, ea, _ = _softmax_ess(alpha * u)
        wf = np.zeros_like(lw, dtype=np.float64)
        wf[fin] = wa
        return wf, ea

    lo_a, hi_a = 0.0, (2.0 * hspan) if hspan < 0.5 else 1.0
    for _ in range(1040):
        if _eval_a(hi_a)[1] < tgt:
            break
        lo_a = hi_a
        if hi_a >= hspan or hi_a >= _HALF_DBL_MAX:
            hi_a = (2.0 * hspan) if hspan <= _HALF_DBL_MAX else _DBL_MAX
            break
        hi_a *= 2.0
    for _ in range(64):
        mid = 0.5 * lo_a + 0.5 * hi_a
        if mid in (lo_a, hi_a):
            break
        lo_a, hi_a = (mid, hi_a) if _eval_a(mid)[1] >= tgt else (lo_a, mid)
    wo, eo = _eval_a(lo_a)
    return TemperingBetaResult(min(1.0, 0.5 * (lo_a / hspan)), wo, eo, tgt)


class WasteFreeResampleResult(NamedTuple):
    anc_idx: np.ndarray
    counts: np.ndarray
    heavy_counts: np.ndarray
    anc_weights: np.ndarray
    anc_weight_scalar: float
    ess_stage1: float
    n_unique: int


def waste_free_resample_ancestors_np(
    p_stage1: np.ndarray,
    n_ancestors: int = 48,
    *,
    preserve_heavy_exact: bool = False,
    rng: np.random.Generator | int | None = None,
) -> WasteFreeResampleResult:
    """Draw exact stratified systematic sample of M ancestors with E[count_k] == M * p_stage1[k]."""
    p = _val_prob(p_stage1, "p_stage1")
    k, m = int(p.size), _chk_int(n_ancestors, "n_ancestors", 1, int(p.size))
    if not isinstance(preserve_heavy_exact, (bool, np.bool_)):
        raise TypeError("preserve_heavy_exact must be bool")
    gen = _coerce_rng(rng)
    ess1 = min(float(k), max(1.0, 1.0 / float(np.sum(p * p))))

    def _sys(pr: np.ndarray, cnt_m: int) -> np.ndarray:
        pos = np.flatnonzero(pr > 0.0)
        cdf = np.cumsum(pr[pos])
        cdf /= cdf[-1]
        cdf[-1] = 1.0
        u = (float(gen.random()) + np.arange(cnt_m, dtype=np.float64)) / float(cnt_m)
        idx = pos[np.minimum(np.searchsorted(cdf, u, side="right"), pos.size - 1)]
        return np.bincount(idx, minlength=k).astype(np.int64)

    if bool(preserve_heavy_exact):
        sc = float(m) * p
        heavy = np.floor(sc).astype(np.int64)
        ex = int(np.sum(heavy)) - m
        if ex > 0:
            ph = np.flatnonzero(heavy > 0)
            heavy[ph[np.argsort(sc[ph] - heavy[ph])[:ex]]] -= 1
        m_rem, rem = m - int(np.sum(heavy)), np.maximum(0.0, sc - heavy)
        rs = float(np.sum(rem))
        p_rem = (rem / rs) if rs > 0.0 else p
        cnt = (heavy + _sys(p_rem, m_rem)) if m_rem > 0 else heavy.copy()
    else:
        heavy, cnt = np.zeros(k, dtype=np.int64), _sys(p, m)
    ws, anc = 1.0 / float(m), np.repeat(np.arange(k, dtype=np.int64), cnt)
    nu = int(np.count_nonzero(cnt > 0))
    return WasteFreeResampleResult(anc, cnt, heavy, np.full(m, ws), ws, ess1, nu)


def compute_allocation_log_target_np(
    alloc: np.ndarray,
    log_pot: np.ndarray,
    *,
    energy_fn: Callable[[np.ndarray], float] | None = None,
    beta: float = 1.0,
) -> tuple[float, float, float]:
    """Compute exact `(log_target, log_multiplicity, energy)` for conserved allocation `alloc`."""
    h, _, lp, bf = _val_ap(alloc, log_pot, beta)
    lt, lm, en, _ = _state_energy(h, lp, bf, _col_supply_log_fact(h), energy_fn)
    return lt, lm, en


def _eval_swaps(
    h: np.ndarray, lp: np.ndarray, bf: float, efn: Callable[[np.ndarray], float] | None, bnl: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    f_d = int(h.shape[1])
    ei, ef = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if f_d < 2:
        return ei, ei, ei, ef, -_INF, -_INF, ef
    a1, a2 = h[_Z1], h[_Z2]
    m1, m2 = a1 > 0, a2 > 0
    valid = m1[:, :, None] & m2[:, None, :]
    valid[:, np.arange(f_d), np.arange(f_d)] = False
    pi, f1, f2 = np.nonzero(valid)
    if pi.size == 0:
        return ei, ei, ei, ef, -_INF, -_INF, ef
    u = np.log(np.where(m1, a1, 1.0)) - np.log(a2 + 1.0)
    v = np.log(np.where(m2, a2, 1.0)) - np.log(a1 + 1.0)
    delta = np.asarray(u[pi, f1] + v[pi, f2], dtype=np.float64)
    if bf > 0.0:
        lp1, lp2 = lp[_Z1], lp[_Z2]
        with np.errstate(over="ignore", invalid="ignore"):
            delta = delta + bf * ((lp2[pi, f1] - lp1[pi, f1]) + (lp1[pi, f2] - lp2[pi, f2]))
        if not bool(np.all(np.isfinite(delta))):
            raise ValueError("swap log-potential delta overflowed FP64")
    cand_nl = np.zeros(pi.size, dtype=np.float64)
    if efn is not None:
        for i, (p, a, b) in enumerate(zip(pi.tolist(), f1.tolist(), f2.tolist())):
            ev = _chk_f(efn(_apply_swap(h, p, a, b)), "efn", neginf=True)
            cand_nl[i] = ev
            if ev == -_INF:
                delta[i] = -_INF
            elif bf > 0.0:
                with np.errstate(over="ignore", invalid="ignore"):
                    d_nl = bf * (ev - bnl)
                    delta[i] = delta[i] + d_nl
                if not (math.isfinite(d_nl) and math.isfinite(float(delta[i]))):
                    raise ValueError("energy_fn swap delta overflowed FP64")
        alive = np.isfinite(delta)
        if not bool(np.any(alive)):
            return ei, ei, ei, ef, -_INF, -_INF, ef
        pi, f1, f2, delta, cand_nl = pi[alive], f1[alive], f2[alive], delta[alive], cand_nl[alive]
    half = 0.5 * delta
    hm = float(np.max(half))
    keep = half >= (hm + _EXP_FLOOR)
    sh = np.where(keep, np.where(keep, half, hm) - hm, -_INF)
    wu = np.where(keep, np.exp(np.where(keep, sh, 0.0)), 0.0)
    sw = float(np.sum(wu))
    return pi, f1, f2, np.asarray(wu / sw, dtype=np.float64), hm, math.log(sw), cand_nl


class SwapTransitionDistribution(NamedTuple):
    next_states: np.ndarray
    probs: np.ndarray
    self_loop_prob: float
    log_z: float


def locally_balanced_swap_transition_probs_np(
    alloc: np.ndarray,
    log_pot: np.ndarray,
    *,
    energy_fn: Callable[[np.ndarray], float] | None = None,
    beta: float = 1.0,
) -> SwapTransitionDistribution:
    """Compute exact one-step transition probabilities P(alloc -> y) for detailed-balance checks."""
    h, _, lp, bf = _val_ap(alloc, log_pot, beta)
    bnl = 0.0 if energy_fn is None else _chk_f(energy_fn(h.copy()), "efn", neginf=True)
    if bnl == -_INF:
        raise ValueError("initial alloc is forbidden (energy_fn == -inf)")
    pi, f1, f2, q_fwd, hm_f, lsw_f, cnl = _eval_swaps(h, lp, bf, energy_fn, bnl)
    n_m = int(pi.size)
    if n_m == 0:
        return SwapTransitionDistribution(h[None, :, :].copy(), np.array([1.0]), 1.0, -_INF)
    st, pr = np.empty((n_m + 1, NUM_ZONES, h.shape[1]), dtype=np.int64), np.empty(n_m + 1)
    st[0] = h
    for i, (p, a, b) in enumerate(zip(pi.tolist(), f1.tolist(), f2.tolist())):
        c = _apply_swap(h, int(p), int(a), int(b))
        _, _, _, _, hm_r, lsw_r, _ = _eval_swaps(c, lp, bf, energy_fn, float(cnl[i]))
        la = _safe_scalar_diff(hm_f, hm_r) + (lsw_f - lsw_r)
        acc = 1.0 if la >= 0.0 else (math.exp(la) if la > _EXP_FLOOR else 0.0)
        st[i + 1], pr[i + 1] = c, float(q_fwd[i]) * acc
    pr[0] = p_s = max(0.0, 1.0 - float(np.sum(pr[1:])))
    lz = hm_f + lsw_f
    return SwapTransitionDistribution(st, pr, p_s, lz if math.isfinite(lz) else hm_f)


class LocallyBalancedSwapChainResult(NamedTuple):
    states: np.ndarray
    log_targets: np.ndarray
    log_energies: np.ndarray
    log_multiplicities: np.ndarray
    accepted: np.ndarray
    accept_rate: float
    n_steps: int
    n_legal_moves_init: int


def locally_balanced_conserved_swap_chain_np(
    alloc: np.ndarray,
    log_pot: np.ndarray,
    chain_length: int = 4,
    *,
    energy_fn: Callable[[np.ndarray], float] | None = None,
    beta: float = 1.0,
    include_initial: bool = False,
    rng: np.random.Generator | int | None = None,
) -> LocallyBalancedSwapChainResult:
    """Run a pi-reversible locally-balanced g(t)=sqrt(t) conserved swap chain keeping all P states."""
    h, dt, lp, bf = _val_ap(alloc, log_pot, beta)
    p_len = _chk_int(chain_length, "chain_length", 1)
    if not isinstance(include_initial, (bool, np.bool_)):
        raise TypeError("include_initial must be bool")
    inc, gen = bool(include_initial), _coerce_rng(rng)
    lsf = _col_supply_log_fact(h)
    lt, lm, en, nl = _state_energy(h, lp, bf, lsf, energy_fn)
    if nl == -_INF:
        raise ValueError("initial alloc is forbidden (energy_fn == -inf)")
    if dt == np.uint8:
        max_v = min(int(np.max(np.sum(h, axis=0))), int(np.max(np.sum(h, axis=1))))
        keep = max_v <= 255
    elif dt == np.int32:
        max_v = min(int(np.max(np.sum(h, axis=0))), int(np.max(np.sum(h, axis=1, dtype=object))))
        keep = max_v <= _INT32_MAX
    else:
        keep = False
    s_o = np.empty((p_len, NUM_ZONES, h.shape[1]), dtype=dt if keep else np.int64)
    lt_o, en_o, lm_o = (np.empty(p_len, dtype=np.float64) for _ in range(3))
    n_st = (p_len - 1) if inc else p_len
    acc = np.zeros(n_st, dtype=bool)
    pi, f1, f2, pr, hm, lsw, cnl = _eval_swaps(h, lp, bf, energy_fn, nl)
    n_leg, start = int(pi.size), int(inc)
    if inc:
        s_o[0], lt_o[0], en_o[0], lm_o[0] = h, lt, en, lm
    if n_leg == 0:
        s_o[start:], lt_o[start:], en_o[start:], lm_o[start:] = h, lt, en, lm
        return LocallyBalancedSwapChainResult(s_o, lt_o, en_o, lm_o, acc, 0.0, n_st, 0)
    for step in range(n_st):
        pos = np.flatnonzero(pr > 0.0)
        cdf = np.cumsum(pr[pos])
        cdf /= cdf[-1]
        cdf[-1] = 1.0
        idx_p = min(int(np.searchsorted(cdf, float(gen.random()), side="right")), pos.size - 1)
        pk = int(pos[idx_p])
        hp = _apply_swap(h, int(pi[pk]), int(f1[pk]), int(f2[pk]))
        pn, f1n, f2n, prp, hmp, lswp, cnlp = _eval_swaps(hp, lp, bf, energy_fn, float(cnl[pk]))
        la = _safe_scalar_diff(hm, hmp) + (lsw - lswp)
        if la >= 0.0 or (la > _EXP_FLOOR and float(gen.random()) < math.exp(la)):
            h, pi, f1, f2, pr, hm, lsw, cnl = hp, pn, f1n, f2n, prp, hmp, lswp, cnlp
            lt, lm, en, nl = _state_energy(h, lp, bf, lsf, energy_fn)
            acc[step] = True
        io = start + step
        s_o[io], lt_o[io], en_o[io], lm_o[io] = h, lt, en, lm
    rate = float(np.mean(acc)) if n_st > 0 else 0.0
    return LocallyBalancedSwapChainResult(s_o, lt_o, en_o, lm_o, acc, rate, n_st, n_leg)


class WfSwapBatchResult(NamedTuple):
    states: np.ndarray
    log_targets: np.ndarray
    accept_counts: np.ndarray
    used_cpp: bool


def _make_forb_energy_fn(mask: np.ndarray) -> Callable[[np.ndarray], float]:
    def _efn(h_st: np.ndarray) -> float:
        return -_INF if bool(np.any(h_st[mask] > 0)) else 0.0

    return _efn


def run_wf_swap_rejuv_batch_fast_np(
    init_alloc: np.ndarray,
    log_pot: np.ndarray | None,
    *,
    forbidden_zone_face: np.ndarray | None = None,
    chain_length: int = 4,
    beta: float = 1.0,
    include_initial: bool = False,
    seed: int = 0,
    rng: np.random.Generator | int | None = None,
    num_threads: int = 0,
    use_cpp: bool = True,
) -> WfSwapBatchResult:
    """Run batched `[G, M, 4, F]` conserved tile-swap rejuvenation with C++ fast path + fallback."""
    raw = np.asarray(init_alloc)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"init_alloc must be integer, got {raw.dtype}")
    if raw.dtype == np.uint64 and bool(np.any(raw > _INT64_MAX_U64)):
        raise ValueError("init_alloc exceeds int64 range")
    if raw.ndim != 4 or raw.shape[2] != NUM_ZONES or raw.shape[3] < 1:
        raise ValueError(f"init_alloc must have shape (G, M, 4, F) with F >= 1, got {raw.shape}")
    g_sz, m_sz, _, f_sz = (int(x) for x in raw.shape)
    if g_sz > 0 and m_sz < 1:
        raise ValueError(f"init_alloc must have M >= 1 when G > 0, got {raw.shape}")
    if raw.size > 0 and bool(np.any(raw < 0)):
        raise ValueError("init_alloc must be non-negative")

    p_len = _chk_int(chain_length, "chain_length", 1)
    bf = _chk_f(beta, "beta", 0.0)
    if not isinstance(include_initial, (bool, np.bool_)):
        raise TypeError("include_initial must be bool")
    if not isinstance(use_cpp, (bool, np.bool_)):
        raise TypeError("use_cpp must be bool")
    inc, want_cpp = bool(include_initial), bool(use_cpp)
    n_thr = _chk_int(num_threads, "num_threads", 0, _INT32_MAX)
    seed_u64 = _chk_int(seed, "seed", 0, _UINT64_MAX)

    lp_f64: np.ndarray | None = None
    if log_pot is None:
        if g_sz > 0 and bf > 0.0:
            raise ValueError("log_pot is required when beta > 0")
    else:
        raw_lp = np.asarray(log_pot)
        if (
            raw_lp.dtype == np.bool_
            or not np.issubdtype(raw_lp.dtype, np.number)
            or np.iscomplexobj(raw_lp)
        ):
            raise TypeError(f"log_pot must be real numeric, got {raw_lp.dtype}")
        lp_f64 = np.ascontiguousarray(raw_lp, dtype=np.float64)
        if lp_f64.shape != (g_sz, NUM_ZONES, f_sz):
            raise ValueError(f"log_pot shape {lp_f64.shape} != {(g_sz, NUM_ZONES, f_sz)}")
        if lp_f64.size > 0 and not bool(np.all(np.isfinite(lp_f64))):
            raise ValueError("log_pot contains disallowed non-finite entries")

    forb_u8: np.ndarray | None = None
    if forbidden_zone_face is not None:
        raw_fb = np.asarray(forbidden_zone_face)
        if raw_fb.dtype != np.bool_ and not np.issubdtype(raw_fb.dtype, np.integer):
            raise TypeError(f"forbidden_zone_face must be bool or integer, got {raw_fb.dtype}")
        if raw_fb.shape != (g_sz, NUM_ZONES, f_sz):
            raise ValueError(
                f"forbidden_zone_face shape {raw_fb.shape} != {(g_sz, NUM_ZONES, f_sz)}"
            )
        forb_u8 = np.ascontiguousarray(raw_fb != 0, dtype=np.uint8)

    if g_sz == 0:
        return WfSwapBatchResult(
            np.empty((0, m_sz, p_len, NUM_ZONES, f_sz), dtype=np.uint8),
            np.empty((0, m_sz, p_len), dtype=np.float64),
            np.empty((0, m_sz), dtype=np.int32),
            False,
        )

    init_i64 = raw.astype(np.int64, copy=False)
    max_init = int(np.max(init_i64))
    if max_init <= 255:
        max_sup = np.max(np.sum(init_i64, axis=2), axis=2)
        max_cap = np.max(np.sum(init_i64, axis=3), axis=2)
        max_cell = int(np.max(np.minimum(max_sup, max_cap)))
    else:
        max_cell = max_init

    cpp_ok = (
        want_cpp
        and f_sz <= _MAX_CPP_WF_SWAP_FACES
        and max_cell <= 255
        and g_sz * m_sz <= _INT32_MAX
        and p_len <= _INT32_MAX
    )
    cpp_fn = _get_cpp_wf_swap_batch() if cpp_ok else None
    if cpp_fn is not None:
        init_u8 = np.ascontiguousarray(init_i64, dtype=np.uint8)
        cpp_seed = (
            int(_coerce_rng(rng).integers(0, 1 << 63, dtype=np.uint64))
            if rng is not None
            else seed_u64
        )
        st_c, lt_c, acc_c = cpp_fn(init_u8, lp_f64, forb_u8, p_len, bf, cpp_seed, inc, n_thr)
        return WfSwapBatchResult(st_c, lt_c, acc_c, True)

    gen = _coerce_rng(rng) if rng is not None else np.random.default_rng(seed_u64)
    out_dt = np.uint8 if max_cell <= 255 else np.int64
    st_o = np.empty((g_sz, m_sz, p_len, NUM_ZONES, f_sz), dtype=out_dt)
    lt_o = np.empty((g_sz, m_sz, p_len), dtype=np.float64)
    acc_o = np.empty((g_sz, m_sz), dtype=np.int32)
    lp_zero = np.zeros((NUM_ZONES, f_sz), dtype=np.float64)
    for g in range(g_sz):
        lp_g = lp_zero if lp_f64 is None else lp_f64[g]
        efn_g: Callable[[np.ndarray], float] | None = None
        if forb_u8 is not None and bool(np.any(forb_u8[g])):
            efn_g = _make_forb_energy_fn(forb_u8[g] != 0)
        for m in range(m_sz):
            ch = locally_balanced_conserved_swap_chain_np(
                init_i64[g, m],
                lp_g,
                chain_length=p_len,
                energy_fn=efn_g,
                beta=bf,
                include_initial=inc,
                rng=gen,
            )
            st_o[g, m] = ch.states
            lt_o[g, m] = ch.log_targets
            acc_o[g, m] = int(np.count_nonzero(ch.accepted))
    return WfSwapBatchResult(st_o, lt_o, acc_o, False)


class TwoStageBalanceMisResult(NamedTuple):
    log_q_mix: np.ndarray
    log_w: np.ndarray
    w_comb: np.ndarray
    w_stage1: np.ndarray
    ess_stage1: float
    ess_combined: float
    ess_gain_ratio: float
    log_z_hat_stage1: float
    log_z_hat_combined: float
    stage1_mass: float
    stage2_mass: float


def combine_two_stage_balance_mis_np(
    log_gamma_1: np.ndarray,
    log_q1_on_1: np.ndarray,
    log_q2_on_1: np.ndarray,
    log_gamma_2: np.ndarray,
    log_q2_on_2: np.ndarray,
    log_q1_on_2: np.ndarray,
) -> TwoStageBalanceMisResult:
    """Pool Stage-1 and Stage-2 draws via exact balance-heuristic MIS mixture."""
    lg1, lq11, lq21 = [_arr_f64(x, "stage1", (1,)) for x in (log_gamma_1, log_q1_on_1, log_q2_on_1)]
    lg2, lq22, lq12 = [_arr_f64(x, "stage2", (1,)) for x in (log_gamma_2, log_q2_on_2, log_q1_on_2)]
    n1, n2 = int(lg1.size), int(lg2.size)
    if lq11.shape != (n1,) or lq21.shape != (n1,) or lq22.shape != (n2,) or lq12.shape != (n2,):
        raise ValueError(f"Mismatched stage array shapes for N1={n1}, N2={n2}")
    a1, a2 = np.isfinite(lg1), np.isfinite(lg2)
    if bool(np.any(a1 & (~np.isfinite(lq11)))):
        raise ValueError("Stage-1 alive world has zero (-inf) Stage-1 proposal density")
    if bool(np.any(a2 & (~np.isfinite(lq22)))):
        raise ValueError("Stage-2 alive world has zero (-inf) Stage-2 proposal density")
    nt = n1 + n2
    la1, la2 = math.log(float(n1) / float(nt)), math.log(float(n2) / float(nt))
    lga = np.concatenate((lg1, lg2))
    q1a, q2a = np.concatenate((lq11, lq12)), np.concatenate((lq21, lq22))
    f1, f2 = np.isfinite(q1a), np.isfinite(q2a)
    t1 = np.where(f1, la1 + np.where(f1, q1a, 0.0), -_INF)
    t2 = np.where(f2, la2 + np.where(f2, q2a, 0.0), -_INF)
    lq_mix, aa = _logaddexp_pair(t1, t2), np.isfinite(lga)
    if not bool(np.any(aa)) or bool(np.any(aa & (~np.isfinite(lq_mix)))):
        raise ValueError("MIS pool has zero alive worlds or zero mixture proposal on alive world")
    lw, lw1 = _safe_sub(lga, lq_mix, aa), _safe_sub(lg1, lq11, a1)
    w1, e1, s1 = _softmax_ess(lw1)
    wc, ec, sc = _softmax_ess(lw)
    lz1 = (s1 - math.log(float(n1))) if math.isfinite(s1) else -_INF
    lzc, gain = sc - math.log(float(nt)), (ec / e1) if e1 > 0.0 else _INF
    m1, m2 = float(np.sum(wc[:n1])), float(np.sum(wc[n1:]))
    return TwoStageBalanceMisResult(lq_mix, lw, wc, w1, e1, ec, gain, lz1, lzc, m1, m2)


class WasteFreeSmcPoolResult(NamedTuple):
    log_inc_weights: np.ndarray
    weights: np.ndarray
    anc_weights: np.ndarray
    chain_weights: np.ndarray
    ess_pool: float
    ess_ancestors: float
    log_z_inc: float
    log_z_total: float


def score_waste_free_smc_pool_np(
    log_gamma: np.ndarray,
    log_pi_rejuv: np.ndarray,
    *,
    n_ancestors: int | None = None,
    anc_weights: np.ndarray | None = None,
    log_z_rejuv: float = 0.0,
) -> WasteFreeSmcPoolResult:
    """Reweight a Waste-Free SMC pool via exact incremental potential log_gamma - log_pi_rejuv."""
    lg = _arr_f64(log_gamma, "log_gamma", (1, 2))
    lpi = _arr_f64(log_pi_rejuv, "log_pi_rejuv", (1, 2))
    if lg.shape != lpi.shape:
        raise ValueError(f"log_gamma shape {lg.shape} != log_pi_rejuv shape {lpi.shape}")
    lzr = _chk_f(log_z_rejuv, "log_z_rejuv")
    aw = None if anc_weights is None else _val_prob(anc_weights, "anc_weights")
    nt = int(lg.size)
    if lg.ndim == 2:
        mc, pl = int(lg.shape[0]), int(lg.shape[1])
        if n_ancestors is not None and _chk_int(n_ancestors, "n_ancestors", 1) != mc:
            raise ValueError(f"n_ancestors={n_ancestors} != log_gamma.shape[0]={mc}")
    else:
        d_mc = int(aw.size) if aw is not None else nt
        mc = d_mc if n_ancestors is None else _chk_int(n_ancestors, "n_ancestors", 1, nt)
        if nt % mc != 0:
            raise ValueError(f"Total pool size {nt} not divisible by n_ancestors={mc}")
        pl = nt // mc
    lg2, lpi2 = lg.reshape(mc, pl), lpi.reshape(mc, pl)
    anc_w = np.full(mc, 1.0 / float(mc)) if aw is None else aw
    if anc_w.shape != (mc,):
        raise ValueError(f"anc_weights shape {anc_w.shape} != ({mc},)")
    pa = anc_w > 0.0
    log_aw = np.where(pa, np.log(np.where(pa, anc_w, 1.0)), -_INF)[:, None]
    alive = np.isfinite(lg2)
    if bool(np.any(alive & (~np.isfinite(lpi2)))):
        raise ValueError("Positive target density where rejuvenation target is zero (-inf)")
    inc2, fa = _safe_sub(lg2, lpi2, alive), np.isfinite(log_aw)
    with np.errstate(over="ignore"):
        lw2 = np.where(alive & fa, np.where(alive, inc2, 0.0) + np.where(fa, log_aw, 0.0), -_INF)
    if not bool(np.any(np.isfinite(lw2))) or bool(np.any((alive & fa) & (~np.isfinite(lw2)))):
        raise ValueError("Waste-Free SMC pool has zero alive weights or overflowed FP64")
    wf, ess_p, lse = _softmax_ess(lw2.ravel())
    w2 = wf.reshape(mc, pl)
    cw = np.asarray(np.sum(w2, axis=1), dtype=np.float64)
    ess_a, lz_i = min(float(mc), max(1.0, 1.0 / float(np.sum(cw * cw)))), lse - math.log(float(pl))
    lz_tot = lzr + lz_i
    if not math.isfinite(lz_tot):
        raise ValueError("log_z_total overflowed FP64")
    inc_o, w_o = inc2.reshape(lg.shape), w2.reshape(lg.shape)
    return WasteFreeSmcPoolResult(inc_o, w_o, anc_w, cw, ess_p, ess_a, lz_i, lz_tot)
