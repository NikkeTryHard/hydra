"""Locally-balanced swap transition, chain, and batched rejuvenation for `PS-WF-DFA`."""

from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np

from hydra3_v8.belief.dfa_smc.proposal import (
    _EXP_FLOOR,
    _INF,
    _INT32_MAX,
    _INT64_MAX_U64,
    _UINT64_MAX,
    _Z1,
    _Z2,
    NUM_ZONES,
    _apply_swap,
    _chk_f,
    _chk_int,
    _coerce_rng,
    _col_supply_log_fact,
    _safe_scalar_diff,
    _state_energy,
    _val_ap,
)

_MAX_CPP_WF_SWAP_FACES: int = 34
_CPP_WFS_IMPORT_LOCK = threading.Lock()
_CPP_WFS_TRIED_IMPORT: bool = False
_MISSING: object = object()


def _wfs_state_owner() -> ModuleType:
    for name in ("hydra3_v8.ps_wf_dfa_smc", "hydra3_v8.belief.dfa_smc"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "_CPP_WFS_TRIED_IMPORT"):
            return mod
    return sys.modules[__name__]


def _get_cpp_wf_swap_batch() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
    """Return `_mahcu_tpu_ext.wf_swap_rejuv_batch` when enabled and available, else None."""
    if os.environ.get("HYDRA3_DISABLE_CPP_WF_SWAP", "0") == "1":
        return None
    owner = _wfs_state_owner()
    mod = sys.modules.get("_mahcu_tpu_ext", _MISSING)
    if mod is None:
        return None
    if mod is not _MISSING:
        fn = getattr(mod, "wf_swap_rejuv_batch", None)
        if callable(fn):
            return fn
    elif bool(getattr(owner, "_CPP_WFS_TRIED_IMPORT", False)):
        return None
    with _CPP_WFS_IMPORT_LOCK:
        mod = sys.modules.get("_mahcu_tpu_ext", _MISSING)
        if mod is _MISSING:
            if bool(getattr(owner, "_CPP_WFS_TRIED_IMPORT", False)):
                return None
            repo_root = Path(__file__).resolve().parents[3]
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
                owner._CPP_WFS_TRIED_IMPORT = True
                return None
        if mod is None:
            return None
        fn = getattr(mod, "wf_swap_rejuv_batch", None)
        return fn if callable(fn) else None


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
