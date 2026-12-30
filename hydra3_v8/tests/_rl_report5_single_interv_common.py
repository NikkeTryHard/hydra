"""Verification suite for Deep Report #5 §§2-5 (Lean 4 Theorems 82-88).

Tests exact algebraic identities, finite-difference derivatives, strict Riichi/dama
pair matching, and 60,000-trajectory Monte Carlo unbiasedness/variance/ESS properties
for `hydra3_v8/rl_report5_single_interv.py`.
"""

from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8.rl_report5_single_interv")
ACTION_RIICHI_DISCARD_FIRST = _mod.ACTION_RIICHI_DISCARD_FIRST
ACTION_RIICHI_TSUMOGIRI = _mod.ACTION_RIICHI_TSUMOGIRI
ACTION_SELF_KAN_FIRST = _mod.ACTION_SELF_KAN_FIRST
ACTION_TSUMO = _mod.ACTION_TSUMO
ACTION_TSUMOGIRI = _mod.ACTION_TSUMOGIRI
CAT_CALL_PASS = _mod.CAT_CALL_PASS
CAT_KAN = _mod.CAT_KAN
CAT_NONE = _mod.CAT_NONE
CAT_RIICHI_DAMA = _mod.CAT_RIICHI_DAMA
TILE37_RED_5M = _mod.TILE37_RED_5M
TILE37_RED_5P = _mod.TILE37_RED_5P
TILE37_RED_5S = _mod.TILE37_RED_5S
CategoryBudgetSpec = _mod.CategoryBudgetSpec
FrozenHanchanRecord = _mod.FrozenHanchanRecord
TableExplorationState = _mod.TableExplorationState
begin_rollout_segment = _mod.begin_rollout_segment
build_balanced_gate_policy = _mod.build_balanced_gate_policy
compute_balanced_gate_delta_hat = _mod.compute_balanced_gate_delta_hat
compute_corrected_ppo_surrogate = _mod.compute_corrected_ppo_surrogate
compute_ess_metrics = _mod.compute_ess_metrics
compute_gate_gradient_replacement = _mod.compute_gate_gradient_replacement
compute_intervention_responsibilities = _mod.compute_intervention_responsibilities
compute_prefix_weighted_semi_mdp_gae = _mod.compute_prefix_weighted_semi_mdp_gae
compute_rnad_gate_kl_term = _mod.compute_rnad_gate_kl_term
compute_within_group_kl = _mod.compute_within_group_kl
evaluate_frozen_hanchan_cohort = _mod.evaluate_frozen_hanchan_cohort
match_strict_riichi_dama_pairs = _mod.match_strict_riichi_dama_pairs
partial_gate_policy_from_z = _mod.partial_gate_policy_from_z
partial_gate_score = _mod.partial_gate_score
query_table_intervention = _mod.query_table_intervention
reset_completed_tables = _mod.reset_completed_tables
step_table_scheduler = _mod.step_table_scheduler


@dataclass(frozen=True)
class _FourSeatMdp:
    """Small exact-DP-solvable 4-seat MDP with partial-mass gates (`G0={0}`, `G1={1}`)."""

    horizon: int
    n_states: int
    n_actions: int
    cat_by_step: np.ndarray  # [T] int64
    seat_by_step: np.ndarray  # [T] int64
    pi0: np.ndarray  # [T, S, A] float64
    trans: np.ndarray  # [T, S, A, S] float64
    step_reward: np.ndarray  # [T, S, A, 4] float64
    term_reward: np.ndarray  # [S, 4] float64
    init_state_probs: np.ndarray  # [S] float64


def _make_four_seat_mdp(horizon: int = 12) -> _FourSeatMdp:
    """Build a non-trivial 4-seat MDP where intervening on one seat alters all 4 returns."""
    rng = np.random.default_rng(5082)
    n_s = 4
    n_a = 4
    cat_by_step = np.arange(horizon, dtype=np.int64) % 4
    seat_by_step = np.arange(horizon, dtype=np.int64) % 4

    # Construct state-dependent policies with rare G1 (`p ~ 0.04..0.12`) and outside mass `1-m`.
    pi0 = np.zeros((horizon, n_s, n_a), dtype=np.float64)
    for t in range(horizon):
        for s in range(n_s):
            m = 0.40 + 0.08 * ((t + s) % 4)
            p = 0.05 + 0.02 * ((t * 3 + s) % 4)
            g1 = m * p
            g0 = m * (1.0 - p)
            rem = 1.0 - m
            frac_a2 = 0.4 + 0.1 * (s % 3)
            pi0[t, s] = [g0, g1, rem * frac_a2, rem * (1.0 - frac_a2)]

    # Action-coupled transitions so an early intervention shifts the whole future trajectory.
    trans = rng.dirichlet(np.array([1.2, 1.0, 0.9, 1.1]), size=(horizon, n_s, n_a))
    # Action 1 (rare G1) strongly favors higher states and boosts rewards across seats.
    for t in range(horizon):
        for s in range(n_s):
            trans[t, s, 1] = np.array([0.05, 0.10, 0.25, 0.60], dtype=np.float64)
            trans[t, s, 0] = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)

    step_reward = np.zeros((horizon, n_s, n_a, 4), dtype=np.float64)
    for t in range(horizon):
        actor = int(seat_by_step[t])
        for s in range(n_s):
            # Acting seat's choice affects all 4 seats (cross-seat coupling like Mahjong).
            base = 0.12 * (s - 1.5)
            for a in range(n_a):
                a_bonus = 0.55 if a == 1 else (-0.10 if a == 0 else 0.05 * (a - 2))
                for seat in range(4):
                    sign = 1.0 if seat == actor else -0.35 + 0.20 * ((seat - actor) % 4 == 1)
                    step_reward[t, s, a, seat] = (
                        0.08 + base * (0.5 if seat == actor else -0.2) + (sign * a_bonus)
                    )

    term_reward = np.array(
        [
            [0.20, 0.60, 0.90, 1.40],
            [1.10, 0.30, 0.70, 0.50],
            [0.40, 1.20, 0.35, 0.85],
            [1.35, 0.45, 1.05, 0.25],
        ],
        dtype=np.float64,
    )
    init_state_probs = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float64)
    return _FourSeatMdp(
        horizon=horizon,
        n_states=n_s,
        n_actions=n_a,
        cat_by_step=cat_by_step,
        seat_by_step=seat_by_step,
        pi0=pi0,
        trans=trans,
        step_reward=step_reward,
        term_reward=term_reward,
        init_state_probs=init_state_probs,
    )


def _solve_mdp_exact_values(mdp: _FourSeatMdp) -> np.ndarray:
    """Exact backward DP `V[t, s, seat] = E_{p0}[sum_{u>=t} r_u + term_reward | S_t = s]`."""
    t_len = mdp.horizon
    v = np.zeros((t_len + 1, mdp.n_states, 4), dtype=np.float64)
    v[t_len] = mdp.term_reward
    for t in range(t_len - 1, -1, -1):
        # next_val[s, a, seat] = sum_{s'} P[t, s, a, s'] * V[t+1, s', seat]
        next_val = np.einsum("ijk,kl->ijl", mdp.trans[t], v[t + 1])
        q_val = mdp.step_reward[t] + next_val
        v[t] = np.einsum("ij,ijl->il", mdp.pi0[t], q_val)
    return v


def _sample_categorical_batch(rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
    """Vectorized categorical draw from row-normalized `[B, K]` probabilities."""
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random(probs.shape[0], dtype=np.float64)[:, None]
    return np.argmax(u < cdf, axis=-1).astype(np.int64)


def _fourth_order_fd(fn, x: float, h: float = 1.0e-4) -> float:
    """Fourth-order central finite difference for machine-tight derivative checks."""
    return (-fn(x + 2.0 * h) + 8.0 * fn(x + h) - 8.0 * fn(x - h) + fn(x - 2.0 * h)) / (12.0 * h)


__all__ = [
    "ACTION_RIICHI_DISCARD_FIRST",
    "ACTION_RIICHI_TSUMOGIRI",
    "ACTION_SELF_KAN_FIRST",
    "ACTION_TSUMO",
    "ACTION_TSUMOGIRI",
    "CAT_CALL_PASS",
    "CAT_KAN",
    "CAT_NONE",
    "CAT_RIICHI_DAMA",
    "TILE37_RED_5M",
    "TILE37_RED_5P",
    "TILE37_RED_5S",
    "_REPO_ROOT",
    "CategoryBudgetSpec",
    "FrozenHanchanRecord",
    "Path",
    "TableExplorationState",
    "_FourSeatMdp",
    "_fourth_order_fd",
    "_make_four_seat_mdp",
    "_sample_categorical_batch",
    "_solve_mdp_exact_values",
    "begin_rollout_segment",
    "build_balanced_gate_policy",
    "compute_balanced_gate_delta_hat",
    "compute_corrected_ppo_surrogate",
    "compute_ess_metrics",
    "compute_gate_gradient_replacement",
    "compute_intervention_responsibilities",
    "compute_prefix_weighted_semi_mdp_gae",
    "compute_rnad_gate_kl_term",
    "compute_within_group_kl",
    "dataclass",
    "evaluate_frozen_hanchan_cohort",
    "match_strict_riichi_dama_pairs",
    "math",
    "np",
    "partial_gate_policy_from_z",
    "partial_gate_score",
    "pytest",
    "query_table_intervention",
    "reset_completed_tables",
    "step_table_scheduler",
    "sys",
]
