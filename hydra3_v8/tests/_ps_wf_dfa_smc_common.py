"""Fast CPU verification suite for Wave-126H Upgrade #2 (`PS-WF-DFA` SMC)."""

from __future__ import annotations

import ast
import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8.ps_wf_dfa_smc")
bisect_tempering_beta_np = _mod.bisect_tempering_beta_np
combine_two_stage_balance_mis_np = _mod.combine_two_stage_balance_mis_np
compute_allocation_log_target_np = _mod.compute_allocation_log_target_np
locally_balanced_conserved_swap_chain_np = _mod.locally_balanced_conserved_swap_chain_np
locally_balanced_swap_transition_probs_np = _mod.locally_balanced_swap_transition_probs_np
run_wf_swap_rejuv_batch_fast_np = _mod.run_wf_swap_rejuv_batch_fast_np
score_waste_free_smc_pool_np = _mod.score_waste_free_smc_pool_np
waste_free_resample_ancestors_np = _mod.waste_free_resample_ancestors_np


def _enumerate_conserved_allocs(caps: tuple[int, ...], supply: tuple[int, ...]) -> list[np.ndarray]:
    n_z, n_f = len(caps), len(supply)
    out: list[np.ndarray] = []
    grid, rr, rc = np.zeros((n_z, n_f), dtype=np.int64), list(caps), list(supply)

    def _dfs(z: int, f: int) -> None:
        if z == n_z - 1:
            if all(0 <= c <= rr[z] for c in rc) and sum(rc) == rr[z]:
                grid[z, :] = rc
                out.append(grid.copy())
            return
        rng_v = (
            [rr[z]]
            if f == n_f - 1
            else range(max(0, rr[z] - sum(rc[f + 1 :])), min(rr[z], rc[f]) + 1)
        )
        for v in rng_v:
            if 0 <= v <= rc[f]:
                grid[z, f], rr[z], rc[f] = v, rr[z] - v, rc[f] - v
                _dfs(z + 1, 0) if f == n_f - 1 else _dfs(z, f + 1)
                rr[z], rc[f] = rr[z] + v, rc[f] + v

    _dfs(0, 0)
    return out


def _sample_deal(caps: np.ndarray, supply: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(np.repeat(np.arange(supply.size, dtype=np.int64), supply))
    out, off = np.zeros((4, supply.size), dtype=np.int64), 0
    for z, c in enumerate(caps.tolist()):
        if c > 0:
            out[z] = np.bincount(perm[off : off + c], minlength=supply.size)
            off += c
    return out


def _log_norm(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    z = (x - mu) / sd
    return np.asarray(-0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * z * z, dtype=np.float64)


def _log_bimodal(
    x: np.ndarray, w0: float, m0: float, s0: float, m1: float, s1: float
) -> np.ndarray:
    a, b = math.log(w0) + _log_norm(x, m0, s0), math.log(1.0 - w0) + _log_norm(x, m1, s1)
    hi = np.maximum(a, b)
    return np.asarray(hi + np.log1p(np.exp(np.minimum(a, b) - hi)), dtype=np.float64)


def _check_exact_db(
    states: list[np.ndarray],
    lp: np.ndarray,
    efn: Callable[[np.ndarray], float] | None,
    beta: float,
) -> np.ndarray:
    """Build exact transition matrix on `states` and assert stochasticity, DB, and stationarity."""
    k2i = {s.tobytes(): i for i, s in enumerate(states)}
    lps = np.array(
        [compute_allocation_log_target_np(s, lp, energy_fn=efn, beta=beta)[0] for s in states]
    )
    m = float(np.max(lps))
    keep = lps >= m - 700.0
    pi = np.where(keep, np.exp(np.where(keep, lps - m, 0.0)), 0.0)
    pi /= float(np.sum(pi))
    trans = np.zeros((len(states), len(states)), dtype=np.float64)
    for i, st in enumerate(states):
        td = locally_balanced_swap_transition_probs_np(st, lp, energy_fn=efn, beta=beta)
        assert math.isclose(float(np.sum(td.probs)), 1.0, abs_tol=1.0e-14)
        assert float(np.min(td.probs)) >= 0.0 and float(np.max(td.probs)) <= 1.0
        for ns, pr in zip(td.next_states, td.probs.tolist()):
            trans[i, k2i[ns.astype(np.int64).tobytes()]] += pr
    assert float(np.max(np.abs(np.sum(trans, axis=1) - 1.0))) < 1.0e-14
    assert float(np.max(np.abs(pi[:, None] * trans - pi[None, :] * trans.T))) < 1.0e-13
    assert float(np.max(np.abs(pi @ trans - pi))) < 1.0e-13
    return trans


__all__ = [
    "_REPO_ROOT",
    "Callable",
    "Path",
    "_check_exact_db",
    "_enumerate_conserved_allocs",
    "_log_bimodal",
    "_log_norm",
    "_sample_deal",
    "ast",
    "bisect_tempering_beta_np",
    "combine_two_stage_balance_mis_np",
    "compute_allocation_log_target_np",
    "locally_balanced_conserved_swap_chain_np",
    "locally_balanced_swap_transition_probs_np",
    "math",
    "np",
    "pytest",
    "run_wf_swap_rejuv_batch_fast_np",
    "score_waste_free_smc_pool_np",
    "sys",
    "waste_free_resample_ancestors_np",
]
