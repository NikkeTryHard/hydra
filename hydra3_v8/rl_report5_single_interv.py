"""Deep Report #5 (sections 2-5): Rao-Blackwellized Single-Intervention Pure-V PPO.

Pure-NumPy, vectorized implementation aligned 1:1 with the machine-verified Lean 4
theorems in `experiments/lean/HydraProofs/V8Report5RlEstimator.lean` (Theorems 82-86)
and `experiments/lean/HydraProofs/V8Report5RegAndRepr.lean` (Theorems 87-88):

1. Theorem 82 & section 2.3 (`CategoryBudgetSpec`, `TableExplorationState`,
   `query_table_intervention`, `step_table_scheduler`, `reset_completed_tables`,
   `begin_rollout_segment`): predictable geometric category budgets and persistent
   physical-table single-U interval scheduling equivalent to conditional hazard
   `h_t = alpha_t / (1 - A_{t-1})`, plus section 4.4 conditional chunk weighting.
2. Theorem 83 & section 3.1: two-scalar nonnegative recurrence `D_t = (1 - A_t) + B_t`
   continuing hypothetical accumulation after realized intervention, guaranteeing
   `0 < W_t = 1 / D_t <= 1 / (1 - eps)` independent of horizon.
3. Theorem 84 & section 3.2 (`compute_ess_metrics`): defensive-mixture population ESS
   lower bound `(E_q[W_T])^2 / E_q[W_T^2] >= 1 - eps`.
4. Section 2.4 & Theorem 86 (`build_balanced_gate_policy`, `match_strict_riichi_dama_pairs`,
   `partial_gate_policy_from_z`, `partial_gate_score`): balanced binary-gate exploratory
   policy with exact partial-mass Fisher `H = m * p * (1 - p)` and strict MahCu
   Riichi/dama pair matching preserving face, red-5 identity, and discard provenance.
5. Theorems 85 & 87 & section 5 (`compute_intervention_responsibilities`,
   `compute_rnad_gate_kl_term`, `compute_gate_gradient_replacement`): Rao-Blackwellized
   intervention responsibilities `psi_t = alpha_t * L_t / D_T`, exact reverse-KL gate
   derivative `K_gate = (z - z_ref) + K_1 - K_0`, and non-double-counting regularized
   natural-gradient replacement.
6. Theorem 88 & sections 3.3 & 4.3 (`compute_corrected_ppo_surrogate`,
   `compute_prefix_weighted_semi_mdp_gae`): four-policy external PPO surrogate weighting,
   prefix-weighted reverse-KL, prefix-weighted 4-seat semi-MDP GAE, and frozen-hanchan
   reference cohort evaluation (`FrozenHanchanRecord`, `evaluate_frozen_hanchan_cohort`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

# Exact MahCu external action IDs matching `mahcu/include/mahcu/action.hpp`.
ACTION_DISCARD_FIRST: int = 0
ACTION_DISCARD_LAST: int = 36
ACTION_SELF_KAN_FIRST: int = 37
ACTION_SELF_KAN_LAST: int = 70
ACTION_TSUMOGIRI: int = 71
ACTION_RIICHI_LEGACY: int = 72
ACTION_TSUMO: int = 73
ACTION_RON: int = 74
ACTION_PON: int = 75
ACTION_PON_RED: int = 76
ACTION_OPEN_KAN: int = 77
ACTION_CHI_FIRST: int = 78
ACTION_CHI_LAST: int = 83
ACTION_PASS: int = 84
ACTION_KYUUSHU: int = 85
ACTION_DUMMY: int = 86
ACTION_RIICHI_DISCARD_FIRST: int = 87
ACTION_RIICHI_DISCARD_LAST: int = 123
ACTION_RIICHI_TSUMOGIRI: int = 124
NUM_ACTIONS_V71: int = 125

TILE37_RED_5M: int = 34
TILE37_RED_5P: int = 35
TILE37_RED_5S: int = 36

# Canonical category indices matching Report #5 section 2.3.
CAT_NONE: int = -1
CAT_RIICHI_DAMA: int = 0
CAT_CALL_PASS: int = 1
CAT_MUST_PUSH: int = 2
CAT_KAN: int = 3

_LOG_TWO: float = math.log(2.0)


def tile37_to_face(tile37: np.ndarray) -> np.ndarray:
    """Map MahCu tile37 IDs (`0..33` normal, `34=0m`, `35=0p`, `36=0s`) to 34-face IDs."""
    t = np.asarray(tile37, dtype=np.int64)
    return np.where(
        t == TILE37_RED_5M,
        4,
        np.where(t == TILE37_RED_5P, 13, np.where(t == TILE37_RED_5S, 22, t)),
    )


def tile37_is_red(tile37: np.ndarray) -> np.ndarray:
    """Return boolean mask indicating red-5 MahCu tile37 IDs (`34, 35, 36`)."""
    t = np.asarray(tile37, dtype=np.int64)
    return (t >= TILE37_RED_5M) & (t <= TILE37_RED_5S)


@dataclass(frozen=True)
class CategoryBudgetSpec:
    """Predictable geometric category budget specification (Report #5 section 2.3, Thm 82).

    Default budget `eps = 0.25` splits across four mutually exclusive categories:
    `riichi_dama = 0.080`, `call_pass = 0.080`, `must_push = 0.065`, `kan = 0.025`,
    with geometric decay hazard `h_g = 0.25`. Custom category counts are supported via
    `eps_cats`, `h_cats`, and `names`.
    """

    riichi_dama: float = 0.080
    call_pass: float = 0.080
    must_push: float = 0.065
    kan: float = 0.025
    h_g: float = 0.25
    eps_cats: tuple[float, ...] = ()
    h_cats: tuple[float, ...] = ()
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        eps_vec = self.resolved_eps_cats
        h_vec = self.resolved_h_cats
        name_vec = self.resolved_names
        if not eps_vec:
            raise ValueError("CategoryBudgetSpec must define at least one category")
        if len(h_vec) != len(eps_vec) or len(name_vec) != len(eps_vec):
            raise ValueError(
                f"Length mismatch: eps_cats({len(eps_vec)}), h_cats({len(h_vec)}), "
                f"names({len(name_vec)})"
            )
        for idx, eg in enumerate(eps_vec):
            if not math.isfinite(eg) or eg < 0.0:
                raise ValueError(f"Category {idx} budget must be finite and >= 0, got {eg}")
        for idx, hg in enumerate(h_vec):
            if not math.isfinite(hg) or not (0.0 < hg <= 1.0):
                raise ValueError(f"Category {idx} hazard h_g must lie in (0, 1], got {hg}")
        tot = sum(eps_vec)
        if not math.isfinite(tot) or not (0.0 <= tot < 1.0):
            raise ValueError(f"Total budget eps = sum(eps_cats) must lie in [0, 1), got {tot}")

    @property
    def resolved_eps_cats(self) -> tuple[float, ...]:
        """Tuple of per-category total probability budgets `eps_g`."""
        if self.eps_cats:
            return tuple(float(x) for x in self.eps_cats)
        return (
            float(self.riichi_dama),
            float(self.call_pass),
            float(self.must_push),
            float(self.kan),
        )

    @property
    def resolved_h_cats(self) -> tuple[float, ...]:
        """Tuple of per-category geometric schedule parameters `h_g`."""
        if self.h_cats:
            return tuple(float(x) for x in self.h_cats)
        return (float(self.h_g),) * len(self.resolved_eps_cats)

    @property
    def resolved_names(self) -> tuple[str, ...]:
        """Tuple of human-readable category names."""
        if self.names:
            return tuple(self.names)
        if not self.eps_cats:
            return ("riichi_dama", "call_pass", "must_push", "kan")
        return tuple(f"cat_{i}" for i in range(len(self.eps_cats)))

    @property
    def n_cats(self) -> int:
        """Number of mutually exclusive intervention categories."""
        return len(self.resolved_eps_cats)

    @property
    def eps(self) -> float:
        """Total table-wide hanchan intervention probability budget `eps = sum_g eps_g`."""
        return float(sum(self.resolved_eps_cats))

    @property
    def max_weight(self) -> float:
        """Exact horizon-independent importance weight ceiling `1 / (1 - eps)` (Thm 83)."""
        return 1.0 / (1.0 - self.eps)

    @property
    def min_ess_frac(self) -> float:
        """Exact defensive-mixture population ESS lower bound `1 - eps` (Thm 84)."""
        return 1.0 - self.eps

    @property
    def eps_array(self) -> np.ndarray:
        """Float64 1D array `[n_cats]` of per-category budgets `eps_g`."""
        return np.asarray(self.resolved_eps_cats, dtype=np.float64)

    @property
    def h_array(self) -> np.ndarray:
        """Float64 1D array `[n_cats]` of per-category schedule hazards `h_g`."""
        return np.asarray(self.resolved_h_cats, dtype=np.float64)

    def geom_alpha(self, cat_id: np.ndarray, cat_k: np.ndarray) -> np.ndarray:
        """Compute `alpha_{g, k} = eps_g * h_g * (1 - h_g)**k` (`0.0` when `cat_id < 0`)."""
        cid = np.asarray(cat_id, dtype=np.int64)
        ck = np.asarray(cat_k, dtype=np.int64)
        n_c = self.n_cats
        if bool(np.any(cid >= n_c)):
            raise ValueError(f"cat_id contains index >= n_cats ({n_c})")
        elig = cid >= 0
        safe_cid = np.where(elig, cid, 0)
        eps_a = self.eps_array[safe_cid]
        h_a = self.h_array[safe_cid]
        k_val = np.where(elig, np.maximum(ck, 0), 0)
        alpha = eps_a * h_a * np.power(1.0 - h_a, k_val.astype(np.float64))
        return np.where(elig, alpha, 0.0)


@dataclass(frozen=True)
class TableExplorationState:
    """Batched persistent physical-table exploration state `[B]` (Thms 82-83, section 4.4).

    Belongs to the physical table (never the acting seat or TPU batch slot), persists
    across kyoku resets, seat rotations, frozen opponents, and generation boundaries,
    and resets strictly when `hanchan_done == True`.
    """

    u_draw: np.ndarray
    a_cum: np.ndarray
    b_cum: np.ndarray
    cat_k: np.ndarray
    intervened: np.ndarray
    a_start: np.ndarray
    b_seg: np.ndarray
    seg_spent_at_start: np.ndarray
    spec: CategoryBudgetSpec = CategoryBudgetSpec()

    def __post_init__(self) -> None:
        b = int(self.u_draw.shape[0])
        n_c = self.spec.n_cats
        if self.u_draw.ndim != 1:
            raise ValueError(f"u_draw must be 1D [B], got {self.u_draw.shape}")
        for name, arr in (
            ("a_cum", self.a_cum),
            ("b_cum", self.b_cum),
            ("intervened", self.intervened),
            ("a_start", self.a_start),
            ("b_seg", self.b_seg),
            ("seg_spent_at_start", self.seg_spent_at_start),
        ):
            if arr.shape != (b,):
                raise ValueError(f"{name} must have shape ({b},), got {arr.shape}")
        if self.cat_k.shape != (b, n_c):
            raise ValueError(f"cat_k must have shape ({b}, {n_c}), got {self.cat_k.shape}")

    @property
    def batch_size(self) -> int:
        """Number of physical tables `B` tracked by this state."""
        return int(self.u_draw.shape[0])

    @property
    def d_cum(self) -> np.ndarray:
        """Current nonnegative prefix marginal density ratio `D_t = (1 - A_t) + B_t`."""
        return (1.0 - self.a_cum) + self.b_cum

    @property
    def w_cum(self) -> np.ndarray:
        """Current exact prefix importance weight `W_t = 1 / ((1 - A_t) + B_t)`."""
        return 1.0 / self.d_cum

    @property
    def d_seg(self) -> np.ndarray:
        """Current conditional rollout-segment density ratio `D_segment` (section 4.4)."""
        denom = 1.0 - self.a_start
        raw = ((1.0 - self.a_cum) + self.b_seg) / denom
        return np.where(self.seg_spent_at_start, 1.0, raw)

    @property
    def w_seg(self) -> np.ndarray:
        """Current conditional rollout-segment weight `W_segment = 1 / D_segment`."""
        return 1.0 / self.d_seg

    @classmethod
    def init(
        cls,
        batch_size: int,
        rng: np.random.Generator,
        spec: CategoryBudgetSpec | None = None,
    ) -> TableExplorationState:
        """Initialize `batch_size` fresh physical tables at hanchan start."""
        b = int(batch_size)
        if b < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}")
        sp = CategoryBudgetSpec() if spec is None else spec
        return cls(
            u_draw=rng.random(b, dtype=np.float64),
            a_cum=np.zeros((b,), dtype=np.float64),
            b_cum=np.zeros((b,), dtype=np.float64),
            cat_k=np.zeros((b, sp.n_cats), dtype=np.int64),
            intervened=np.zeros((b,), dtype=bool),
            a_start=np.zeros((b,), dtype=np.float64),
            b_seg=np.zeros((b,), dtype=np.float64),
            seg_spent_at_start=np.zeros((b,), dtype=bool),
            spec=sp,
        )

    def copy(self) -> TableExplorationState:
        """Return a deep copy of all mutable array buffers."""
        return TableExplorationState(
            u_draw=self.u_draw.copy(),
            a_cum=self.a_cum.copy(),
            b_cum=self.b_cum.copy(),
            cat_k=self.cat_k.copy(),
            intervened=self.intervened.copy(),
            a_start=self.a_start.copy(),
            b_seg=self.b_seg.copy(),
            seg_spent_at_start=self.seg_spent_at_start.copy(),
            spec=self.spec,
        )

    def reorder(self, perm: np.ndarray) -> TableExplorationState:
        """Permute physical table slots (e.g. during league bucket compaction)."""
        idx = np.asarray(perm, dtype=np.intp)
        return TableExplorationState(
            u_draw=self.u_draw[idx].copy(),
            a_cum=self.a_cum[idx].copy(),
            b_cum=self.b_cum[idx].copy(),
            cat_k=self.cat_k[idx].copy(),
            intervened=self.intervened[idx].copy(),
            a_start=self.a_start[idx].copy(),
            b_seg=self.b_seg[idx].copy(),
            seg_spent_at_start=self.seg_spent_at_start[idx].copy(),
            spec=self.spec,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize persistent table state for checkpoint/resume."""
        return {
            "u_draw": self.u_draw.tolist(),
            "a_cum": self.a_cum.tolist(),
            "b_cum": self.b_cum.tolist(),
            "cat_k": self.cat_k.tolist(),
            "intervened": self.intervened.tolist(),
            "a_start": self.a_start.tolist(),
            "b_seg": self.b_seg.tolist(),
            "seg_spent_at_start": self.seg_spent_at_start.tolist(),
            "eps_cats": list(self.spec.resolved_eps_cats),
            "h_cats": list(self.spec.resolved_h_cats),
            "names": list(self.spec.resolved_names),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableExplorationState:
        """Restore persistent table state from a checkpoint dictionary."""
        sp = CategoryBudgetSpec(
            eps_cats=tuple(float(x) for x in data["eps_cats"]),
            h_cats=tuple(float(x) for x in data["h_cats"]),
            names=tuple(str(x) for x in data["names"]),
        )
        return cls(
            u_draw=np.asarray(data["u_draw"], dtype=np.float64),
            a_cum=np.asarray(data["a_cum"], dtype=np.float64),
            b_cum=np.asarray(data["b_cum"], dtype=np.float64),
            cat_k=np.asarray(data["cat_k"], dtype=np.int64),
            intervened=np.asarray(data["intervened"], dtype=bool),
            a_start=np.asarray(data["a_start"], dtype=np.float64),
            b_seg=np.asarray(data["b_seg"], dtype=np.float64),
            seg_spent_at_start=np.asarray(data["seg_spent_at_start"], dtype=bool),
            spec=sp,
        )


def reset_completed_tables(
    state: TableExplorationState,
    hanchan_done: np.ndarray,
    rng: np.random.Generator,
) -> TableExplorationState:
    """Reset exploration state ONLY for tables with `hanchan_done == True` (section 2.3)."""
    done = np.asarray(hanchan_done, dtype=bool)
    b = state.batch_size
    if done.shape != (b,):
        raise ValueError(f"hanchan_done must have shape ({b},), got {done.shape}")
    out = state.copy()
    n_done = int(np.sum(done))
    if n_done == 0:
        return out
    out.u_draw[done] = rng.random(n_done, dtype=np.float64)
    out.a_cum[done] = 0.0
    out.b_cum[done] = 0.0
    out.cat_k[done, :] = 0
    out.intervened[done] = False
    out.a_start[done] = 0.0
    out.b_seg[done] = 0.0
    out.seg_spent_at_start[done] = False
    return out


def begin_rollout_segment(state: TableExplorationState) -> TableExplorationState:
    """Snapshot generation-boundary state (`A_start`) without resetting live hanchans (§4.4)."""
    return TableExplorationState(
        u_draw=state.u_draw.copy(),
        a_cum=state.a_cum.copy(),
        b_cum=state.b_cum.copy(),
        cat_k=state.cat_k.copy(),
        intervened=state.intervened.copy(),
        a_start=state.a_cum.copy(),
        b_seg=np.zeros_like(state.b_seg),
        seg_spent_at_start=state.intervened.copy(),
        spec=state.spec,
    )


@dataclass(frozen=True)
class InterventionQuery:
    """Pre-action single-U interval query and equivalent conditional hazard (Thm 82)."""

    alpha_t: np.ndarray
    h_actual: np.ndarray
    trigger_now: np.ndarray
    eligible: np.ndarray


def query_table_intervention(
    state: TableExplorationState,
    cat_id: np.ndarray,
) -> InterventionQuery:
    """Evaluate predictable `alpha_t`, conditional hazard `h_actual`, and trigger indicator.

    Pure function (does not mutate `state`): invoke before action sampling so the actor
    draws from `b_t` iff `trigger_now` is True and from `pi_0` otherwise.
    """
    b = state.batch_size
    cid = np.asarray(cat_id, dtype=np.int64)
    if cid.shape != (b,):
        raise ValueError(f"cat_id must have shape ({b},), got {cid.shape}")
    elig = cid >= 0
    safe_cid = np.where(elig, cid, 0)
    rows = np.arange(b, dtype=np.intp)
    k_cur = np.where(elig, state.cat_k[rows, safe_cid], 0)
    alpha_t = state.spec.geom_alpha(cid, k_cur)
    rem_budget = 1.0 - state.a_cum
    h_actual = np.where(elig, alpha_t / rem_budget, 0.0)
    trigger_now = (
        elig
        & (~state.intervened)
        & (alpha_t > 0.0)
        & (state.u_draw >= state.a_cum)
        & (state.u_draw < state.a_cum + alpha_t)
    )
    return InterventionQuery(
        alpha_t=alpha_t,
        h_actual=h_actual,
        trigger_now=trigger_now,
        eligible=elig,
    )


@dataclass(frozen=True)
class SchedulerStepResult:
    """Output of one physical-table scheduler step (Thms 82-83 & section 4.4)."""

    state: TableExplorationState
    alpha_t: np.ndarray
    h_actual: np.ndarray
    trigger_now: np.ndarray
    log_l_t: np.ndarray
    l_t: np.ndarray
    d_t: np.ndarray
    w_t: np.ndarray
    w_prev: np.ndarray
    d_seg: np.ndarray
    w_seg: np.ndarray


def step_table_scheduler(
    state: TableExplorationState,
    cat_id: np.ndarray,
    log_pi0_g0: np.ndarray,
    log_pi0_g1: np.ndarray,
    chosen_group: np.ndarray,
) -> SchedulerStepResult:
    """Advance the physical-table scheduler by one decision step (Thms 82 & 83, §4.4).

    Args:
        state: Persistent `[B]` physical-table state prior to this decision.
        cat_id: `[B]` int category index (`0..n_cats-1`), or `< 0` if ineligible.
        log_pi0_g0: `[B]` float64 `log pi_0(G_0)` (ignored on ineligible tables).
        log_pi0_g1: `[B]` float64 `log pi_0(G_1)` (ignored on ineligible tables).
        chosen_group: `[B]` int (`0` if `a_t in G_0`, `1` if `a_t in G_1`, `< 0` outside
            `G_0 U G_1`).

    Mandatory Theorem 83 invariant: continues accumulating `A_t = A_{t-1} + alpha_t` and
    `B_t = B_{t-1} + alpha_t * L_t` even AFTER `intervened == True` so the marginalized
    density ratio `D_t = (1 - A_t) + B_t` remains exact.
    """
    b = state.batch_size
    cid = np.asarray(cat_id, dtype=np.int64)
    lp0 = np.asarray(log_pi0_g0, dtype=np.float64)
    lp1 = np.asarray(log_pi0_g1, dtype=np.float64)
    grp = np.asarray(chosen_group, dtype=np.int64)
    if cid.shape != (b,) or lp0.shape != (b,) or lp1.shape != (b,) or grp.shape != (b,):
        raise ValueError(
            f"All inputs must have shape ({b},); got cat_id={cid.shape}, "
            f"log_pi0_g0={lp0.shape}, log_pi0_g1={lp1.shape}, chosen_group={grp.shape}"
        )

    q = query_table_intervention(state, cid)
    w_prev = state.w_cum.copy()

    in_g0 = q.eligible & (grp == 0)
    in_g1 = q.eligible & (grp == 1)
    in_gate = in_g0 | in_g1

    if bool(
        np.any(
            q.eligible
            & ((~np.isfinite(lp0)) | (~np.isfinite(lp1)) | (lp0 > 1.0e-12) | (lp1 > 1.0e-12))
        )
    ):
        raise ValueError(
            "Both gate group log-probabilities must be finite and <= 0 on eligible steps"
        )

    chosen_lp = np.where(in_g1, lp1, np.where(in_g0, lp0, 0.0))
    log_l_raw = -_LOG_TWO - chosen_lp
    log_l_t = np.where(in_gate, log_l_raw, -np.inf)
    has_pos_alpha = in_gate & (q.alpha_t > 0.0)
    with np.errstate(over="ignore"):
        l_t = np.where(in_gate, np.exp(np.where(in_gate, log_l_raw, 0.0)), 0.0)
        log_alpha_l = np.where(
            has_pos_alpha,
            np.log(np.where(has_pos_alpha, q.alpha_t, 1.0)) + log_l_raw,
            0.0,
        )
        alpha_l_t = np.where(has_pos_alpha, np.exp(log_alpha_l), 0.0)

    cat_k_next = state.cat_k.copy()
    if bool(np.any(q.eligible)):
        elig_rows = np.flatnonzero(q.eligible)
        cat_k_next[elig_rows, cid[elig_rows]] += 1

    # Exact Theorem 82 closed-form geometric partial sum capped at `spec.eps` so float64
    # rounding over long horizons can never overshoot `spec.eps < 1.0`.
    a_closed = np.sum(
        state.spec.eps_array[None, :]
        * (1.0 - np.power(1.0 - state.spec.h_array[None, :], cat_k_next.astype(np.float64))),
        axis=1,
    )
    a_next = np.where(q.eligible, np.minimum(a_closed, state.spec.eps), state.a_cum)
    b_next = state.b_cum + alpha_l_t
    b_seg_next = np.where(state.seg_spent_at_start, 0.0, state.b_seg + alpha_l_t)

    intervened_next = state.intervened | q.trigger_now

    next_state = TableExplorationState(
        u_draw=state.u_draw.copy(),
        a_cum=a_next,
        b_cum=b_next,
        cat_k=cat_k_next,
        intervened=intervened_next,
        a_start=state.a_start.copy(),
        b_seg=b_seg_next,
        seg_spent_at_start=state.seg_spent_at_start.copy(),
        spec=state.spec,
    )

    d_t = next_state.d_cum
    w_t = next_state.w_cum
    d_seg = next_state.d_seg
    w_seg = next_state.w_seg

    return SchedulerStepResult(
        state=next_state,
        alpha_t=q.alpha_t,
        h_actual=q.h_actual,
        trigger_now=q.trigger_now,
        log_l_t=log_l_t,
        l_t=l_t,
        d_t=d_t,
        w_t=w_t,
        w_prev=w_prev,
        d_seg=d_seg,
        w_seg=w_seg,
    )


class BalancedGatePolicy(NamedTuple):
    """Exact balanced binary-gate exploratory policy and coordinates (§2.4, Thm 86).

    Unpacks directly as `(b, m, p, z)` and exposes `.fisher` / `.H = m * p * (1 - p)`.
    """

    b: np.ndarray
    m: np.ndarray
    p: np.ndarray
    z: np.ndarray

    @property
    def fisher(self) -> np.ndarray:
        """Exact partial-action-group Fisher information `F_z = H = m * p * (1 - p)`."""
        return np.asarray(
            self.m * np.exp(-np.logaddexp(0.0, -self.z) - np.logaddexp(0.0, self.z)),
            dtype=np.float64,
        )

    @property
    def H(self) -> np.ndarray:
        """Alias for partial-action-group Fisher curvature `H = m * p * (1 - p)`."""
        return self.fisher

    @property
    def log_pi0_g0(self) -> np.ndarray:
        """Exact `log pi_0(G_0) = log(m * (1 - p))`."""
        return np.asarray(np.log(self.m) - np.logaddexp(0.0, self.z), dtype=np.float64)

    @property
    def log_pi0_g1(self) -> np.ndarray:
        """Exact `log pi_0(G_1) = log(m * p)`."""
        return np.asarray(np.log(self.m) - np.logaddexp(0.0, -self.z), dtype=np.float64)


def build_balanced_gate_policy(
    pi0: np.ndarray,
    mask_g0: np.ndarray,
    mask_g1: np.ndarray,
) -> BalancedGatePolicy:
    """Build exact balanced partial-group exploratory policy `(b, m, p, z)` (§2.4, Thm 86).

    For disjoint nonempty action groups `G_0, G_1` with positive ordinary masses
    `pi_0(G_0) > 0` and `pi_0(G_1) > 0`:
      - `b(a) = 0.5 * pi_0(a) / pi_0(G_0)` on `G_0`,
      - `b(a) = 0.5 * pi_0(a) / pi_0(G_1)` on `G_1`,
      - `b(a) = 0` outside `G_0 U G_1`,
      - `m = pi_0(G_0) + pi_0(G_1)`, `p = pi_0(G_1) / m`, `z = log(p / (1 - p))`.
    """
    pi = np.asarray(pi0, dtype=np.float64)
    g0 = np.asarray(mask_g0, dtype=bool)
    g1 = np.asarray(mask_g1, dtype=bool)
    if pi.ndim < 1 or g0.shape != pi.shape or g1.shape != pi.shape:
        raise ValueError(
            f"pi0 {pi.shape}, mask_g0 {g0.shape}, and mask_g1 {g1.shape} must have matching "
            "shapes with ndim >= 1"
        )
    if bool(np.any(~np.isfinite(pi))) or bool(np.any(pi < 0.0)):
        raise ValueError("pi0 must contain finite nonnegative probabilities")
    if bool(np.any(g0 & g1)):
        raise ValueError("Gate action masks mask_g0 and mask_g1 must be strictly disjoint")

    m0 = np.sum(np.where(g0, pi, 0.0), axis=-1)
    m1 = np.sum(np.where(g1, pi, 0.0), axis=-1)
    if bool(np.any(m0 <= 0.0)) or bool(np.any(m1 <= 0.0)):
        raise ValueError("Both gate groups G_0 and G_1 must have strictly positive pi0 mass")

    m = np.asarray(m0 + m1, dtype=np.float64)
    p = np.asarray(m1 / m, dtype=np.float64)
    z = np.asarray(np.log(m1) - np.log(m0), dtype=np.float64)

    m0_exp = np.expand_dims(m0, axis=-1)
    m1_exp = np.expand_dims(m1, axis=-1)
    b = np.where(g1, 0.5 * pi / m1_exp, np.where(g0, 0.5 * pi / m0_exp, 0.0))
    return BalancedGatePolicy(b=b, m=m, p=p, z=z)


def partial_gate_policy_from_z(
    z: np.ndarray | float,
    m: np.ndarray | float,
    c0: np.ndarray,
    c1: np.ndarray,
    pi_out: np.ndarray,
    mask_g0: np.ndarray,
    mask_g1: np.ndarray,
) -> np.ndarray:
    """Evaluate `pi_z` holding `m`, `pi_out`, and conditionals `c0, c1` fixed (Thm 86)."""
    g0 = np.asarray(mask_g0, dtype=bool)
    g1 = np.asarray(mask_g1, dtype=bool)
    if bool(np.any(g0 & g1)):
        raise ValueError("mask_g0 and mask_g1 must be strictly disjoint")
    zf = np.asarray(z, dtype=np.float64)
    mf = np.asarray(m, dtype=np.float64)
    p = np.exp(-np.logaddexp(0.0, -zf))
    one_minus_p = np.exp(-np.logaddexp(0.0, zf))
    p_exp = np.expand_dims(p, axis=-1) if g0.ndim > p.ndim else p
    omp_exp = np.expand_dims(one_minus_p, axis=-1) if g0.ndim > one_minus_p.ndim else one_minus_p
    m_exp = np.expand_dims(mf, axis=-1) if g0.ndim > mf.ndim else mf
    return np.where(
        g1,
        m_exp * p_exp * np.asarray(c1, dtype=np.float64),
        np.where(
            g0,
            m_exp * omp_exp * np.asarray(c0, dtype=np.float64),
            np.asarray(pi_out, dtype=np.float64),
        ),
    )


def partial_gate_score(
    mask_g0: np.ndarray,
    mask_g1: np.ndarray,
    p: np.ndarray | float,
) -> np.ndarray:
    """Exact gate log-policy score `d/dz log pi_z(a)`: `1-p` on G1, `-p` on G0, `0` outside."""
    g0 = np.asarray(mask_g0, dtype=bool)
    g1 = np.asarray(mask_g1, dtype=bool)
    if bool(np.any(g0 & g1)):
        raise ValueError("mask_g0 and mask_g1 must be strictly disjoint")
    pf = np.asarray(p, dtype=np.float64)
    p_exp = np.expand_dims(pf, axis=-1) if g0.ndim > pf.ndim else pf
    return np.where(g1, 1.0 - p_exp, np.where(g0, -p_exp, 0.0))


@dataclass(frozen=True)
class StrictRiichiDamaMatch:
    """Strict Riichi/dama discard-pair match preserving face, red-5, and provenance (§2.4)."""

    pairs: tuple[tuple[int, int], ...] | tuple[tuple[tuple[int, int], ...], ...]
    eligible: np.ndarray
    selected_dama_slot: np.ndarray
    selected_riichi_slot: np.ndarray
    mask_g0: np.ndarray
    mask_g1: np.ndarray
    all_dama_mask: np.ndarray
    all_riichi_mask: np.ndarray


def _decode_mahcu_discard_attributes(
    cand_action_ids: np.ndarray,
    drawn_tile37: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode MahCu v7.1+ external action IDs into strict Riichi/dama attributes."""
    aids = np.asarray(cand_action_ids, dtype=np.int64)
    is_ted_dama = (aids >= ACTION_DISCARD_FIRST) & (aids <= ACTION_DISCARD_LAST)
    is_tsu_dama = aids == ACTION_TSUMOGIRI
    is_ted_rii = (aids >= ACTION_RIICHI_DISCARD_FIRST) & (aids <= ACTION_RIICHI_DISCARD_LAST)
    is_tsu_rii = aids == ACTION_RIICHI_TSUMOGIRI

    is_discard = is_ted_dama | is_tsu_dama | is_ted_rii | is_tsu_rii
    is_riichi = is_ted_rii | is_tsu_rii
    is_tsumogiri = is_tsu_dama | is_tsu_rii
    is_win = (aids == ACTION_TSUMO) | (aids == ACTION_RON)

    ted_tile37 = np.where(
        is_ted_dama, aids, np.where(is_ted_rii, aids - ACTION_RIICHI_DISCARD_FIRST, -1)
    )
    if drawn_tile37 is not None:
        dt = np.asarray(drawn_tile37, dtype=np.int64)
        dt_b = np.broadcast_to(dt[:, None] if dt.ndim == 1 and aids.ndim == 2 else dt, aids.shape)
        tile37 = np.where(is_tsumogiri, dt_b, ted_tile37)
        face = np.where(is_discard, tile37_to_face(tile37), -1)
        is_red = np.where(is_discard, tile37_is_red(tile37), False)
    else:
        # Sentinel face `-2` ensures tsumogiri (71 <-> 124) matches only tsumogiri.
        face = np.where(is_tsumogiri, -2, np.where(is_discard, tile37_to_face(ted_tile37), -1))
        is_red = np.where(is_ted_dama | is_ted_rii, tile37_is_red(ted_tile37), False)

    return face, is_red, is_tsumogiri, is_riichi, is_discard, is_win


def match_strict_riichi_dama_pairs(
    cand_action_ids: np.ndarray | None = None,
    *,
    legal_mask: np.ndarray | None = None,
    pi0: np.ndarray | None = None,
    drawn_tile37: np.ndarray | None = None,
    face: np.ndarray | None = None,
    is_red: np.ndarray | None = None,
    is_tsumogiri: np.ndarray | None = None,
    is_riichi: np.ndarray | None = None,
    is_discard: np.ndarray | None = None,
    is_win: np.ndarray | None = None,
    dama_yaku_ok: np.ndarray | None = None,
    exclude_win_turns: bool = True,
) -> StrictRiichiDamaMatch:
    """Match Riichi and Dama actions ONLY on identical face, red-5 identity, and provenance.

    Supports either MahCu v7.1+ external action IDs (`cand_action_ids`, where `0..36` are
    tedashi discards, `71` is tsumogiri, `87..123` are Riichi+tedashi, and `124` is
    Riichi+tsumogiri) OR explicit descriptor arrays `(face, is_red, is_tsumogiri, is_riichi)`.

    Never pairs a red-5 discard with a black-5 discard, never pairs `tedashi` with
    `tsumogiri`, and never compares Riichi against unrelated non-Riichi actions. When
    multiple strict pairs exist, selects the unique pair maximizing predictable gate mass
    `pi0[dama] + pi0[riichi]` (or first canonical pair if `pi0` is omitted).
    """
    if cand_action_ids is not None:
        if any(x is not None for x in (face, is_red, is_tsumogiri, is_riichi)):
            raise ValueError(
                "Pass either cand_action_ids OR explicit (face, is_red, is_tsumogiri, is_riichi)"
            )
        f_in, red_in, tsu_in, rii_in, disc_in, win_in = _decode_mahcu_discard_attributes(
            cand_action_ids, drawn_tile37
        )
        if is_discard is not None:
            disc_in = np.asarray(is_discard, dtype=bool)
        if is_win is not None:
            win_in = np.asarray(is_win, dtype=bool)
    else:
        if face is None or is_red is None or is_tsumogiri is None or is_riichi is None:
            raise ValueError(
                "Provide either cand_action_ids or all of (face, is_red, is_tsumogiri, is_riichi)"
            )
        f_in = np.asarray(face, dtype=np.int64)
        red_in = np.asarray(is_red, dtype=bool)
        tsu_in = np.asarray(is_tsumogiri, dtype=bool)
        rii_in = np.asarray(is_riichi, dtype=bool)
        disc_in = (
            np.ones(f_in.shape, dtype=bool)
            if is_discard is None
            else np.asarray(is_discard, dtype=bool)
        )
        win_in = (
            np.zeros(f_in.shape, dtype=bool) if is_win is None else np.asarray(is_win, dtype=bool)
        )

    is_1d = f_in.ndim == 1
    if f_in.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [K] or 2D [B, K] candidate arrays, got shape {f_in.shape}")
    orig_shape = f_in.shape

    def _to_2d_bool(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.asarray(arr, dtype=bool)
        if a.shape != orig_shape:
            raise ValueError(f"{name} shape {a.shape} does not match {orig_shape}")
        return a[None, :] if is_1d else a

    f_2d = f_in[None, :] if is_1d else f_in
    red_2d = _to_2d_bool(red_in, "is_red")
    tsu_2d = _to_2d_bool(tsu_in, "is_tsumogiri")
    rii_2d = _to_2d_bool(rii_in, "is_riichi")
    disc_2d = _to_2d_bool(disc_in, "is_discard")
    win_2d = _to_2d_bool(win_in, "is_win")
    leg_2d = (
        np.ones(f_2d.shape, dtype=bool)
        if legal_mask is None
        else _to_2d_bool(legal_mask, "legal_mask")
    )
    yaku_2d = (
        np.ones(f_2d.shape, dtype=bool)
        if dama_yaku_ok is None
        else _to_2d_bool(dama_yaku_ok, "dama_yaku_ok")
    )
    if pi0 is not None:
        pi_arr = np.asarray(pi0, dtype=np.float64)
        if pi_arr.shape != orig_shape:
            raise ValueError(f"pi0 shape {pi_arr.shape} does not match {orig_shape}")
        pi_2d: np.ndarray | None = pi_arr[None, :] if is_1d else pi_arr
    else:
        pi_2d = None

    b_sz, k_sz = f_2d.shape
    has_win = np.any(leg_2d & win_2d, axis=-1) if exclude_win_turns else np.zeros((b_sz,), bool)

    cand_dama = leg_2d & disc_2d & (~rii_2d) & yaku_2d & (~has_win[:, None])
    cand_riichi = leg_2d & disc_2d & rii_2d & (~has_win[:, None])
    if pi_2d is not None:
        pos_pi = np.isfinite(pi_2d) & (pi_2d > 0.0)
        cand_dama = cand_dama & pos_pi
        cand_riichi = cand_riichi & pos_pi

    # Exact 3-key equality matrix `[B, K_dama, K_riichi]`: same face, red-5 flag, provenance.
    pair_mat = (
        cand_dama[:, :, None]
        & cand_riichi[:, None, :]
        & (f_2d[:, :, None] == f_2d[:, None, :])
        & (red_2d[:, :, None] == red_2d[:, None, :])
        & (tsu_2d[:, :, None] == tsu_2d[:, None, :])
    )

    all_dama = np.any(pair_mat, axis=2)
    all_riichi = np.any(pair_mat, axis=1)
    elig = np.any(all_dama, axis=1)

    sel_dama = np.full((b_sz,), -1, dtype=np.int64)
    sel_riichi = np.full((b_sz,), -1, dtype=np.int64)
    mask_g0 = np.zeros((b_sz, k_sz), dtype=bool)
    mask_g1 = np.zeros((b_sz, k_sz), dtype=bool)
    batch_pairs: list[tuple[tuple[int, int], ...]] = []

    for bi in range(b_sz):
        d_idx, r_idx = np.nonzero(pair_mat[bi])
        row_pairs = tuple((int(di), int(ri)) for di, ri in zip(d_idx.tolist(), r_idx.tolist()))
        batch_pairs.append(row_pairs)
        if not row_pairs:
            continue
        if pi_2d is not None:
            best_pair = max(
                row_pairs,
                key=lambda pr: (float(pi_2d[bi, pr[0]] + pi_2d[bi, pr[1]]), -pr[0], -pr[1]),
            )
        else:
            best_pair = row_pairs[0]
        di_b, ri_b = best_pair
        sel_dama[bi] = di_b
        sel_riichi[bi] = ri_b
        mask_g0[bi, di_b] = True
        mask_g1[bi, ri_b] = True

    if is_1d:
        return StrictRiichiDamaMatch(
            pairs=batch_pairs[0],
            eligible=np.asarray(bool(elig[0]), dtype=bool),
            selected_dama_slot=np.asarray(int(sel_dama[0]), dtype=np.int64),
            selected_riichi_slot=np.asarray(int(sel_riichi[0]), dtype=np.int64),
            mask_g0=mask_g0[0],
            mask_g1=mask_g1[0],
            all_dama_mask=all_dama[0],
            all_riichi_mask=all_riichi[0],
        )

    return StrictRiichiDamaMatch(
        pairs=tuple(batch_pairs),
        eligible=elig,
        selected_dama_slot=sel_dama,
        selected_riichi_slot=sel_riichi,
        mask_g0=mask_g0,
        mask_g1=mask_g1,
        all_dama_mask=all_dama,
        all_riichi_mask=all_riichi,
    )


@dataclass(frozen=True)
class CorrectedPPOSurrogateResult:
    """Output of four-policy externally-weighted PPO surrogate & prefix-weighted KL (§3.3)."""

    loss_total: float
    loss_pg: float
    loss_kl: float
    per_step_pg: np.ndarray
    per_step_kl: np.ndarray
    ratio: np.ndarray
    adv_clamped: np.ndarray
    surrogate_unweighted: np.ndarray
    denom: float
    clip_frac: float


def compute_corrected_ppo_surrogate(
    logp_theta: np.ndarray,
    logp_pi0: np.ndarray,
    advantages: np.ndarray,
    w_traj: np.ndarray,
    clip_eps: float,
    adv_clamp: float | None,
    kl_pi_ref: np.ndarray,
    w_prefix: np.ndarray,
    beta_kl: float,
    *,
    active_mask: np.ndarray | None = None,
    dual_clip: float | None = None,
    norm_denom: float | None = None,
) -> CorrectedPPOSurrogateResult:
    """Compute exact four-policy corrected PPO surrogate and prefix-weighted KL (§3.3, Thm 88).

    Separates all four policies (`pi_0, b_t, pi_theta, pi_ref`):
      1. Clamps advantages FIRST: `A_c = clip(A, -adv_clamp, adv_clamp)`.
      2. Forms proximal ratio `r_t = exp(logp_theta - logp_pi0)` against frozen `pi_0`.
      3. Evaluates PPO clipped surrogate `H(r_t, A_c)` (with optional dual-clip on `A_c < 0`).
      4. Multiplies by unclipped trajectory weight `W_T` STRICTLY OUTSIDE both clips.
      5. Weights direct reverse-KL `D_KL(pi_theta || pi_ref)` by pre-action prefix weight `W_{t-1}`.
    """
    if clip_eps < 0.0 or not math.isfinite(clip_eps):
        raise ValueError(f"clip_eps must be finite and >= 0, got {clip_eps}")
    if adv_clamp is not None and (adv_clamp <= 0.0 or not math.isfinite(adv_clamp)):
        raise ValueError(f"adv_clamp must be finite and > 0 when set, got {adv_clamp}")
    if beta_kl < 0.0 or not math.isfinite(beta_kl):
        raise ValueError(f"beta_kl must be finite and >= 0, got {beta_kl}")
    if dual_clip is not None and (dual_clip <= 1.0 or not math.isfinite(dual_clip)):
        raise ValueError(f"dual_clip must be finite and > 1.0 when set, got {dual_clip}")

    lp_th = np.asarray(logp_theta, dtype=np.float64)
    lp_0 = np.asarray(logp_pi0, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    kl = np.asarray(kl_pi_ref, dtype=np.float64)
    w_p = np.asarray(w_prefix, dtype=np.float64)
    if lp_0.shape != lp_th.shape or adv.shape != lp_th.shape or kl.shape != lp_th.shape:
        raise ValueError(
            f"Shape mismatch: logp_theta={lp_th.shape}, logp_pi0={lp_0.shape}, "
            f"advantages={adv.shape}, kl_pi_ref={kl.shape}"
        )
    if w_p.shape != lp_th.shape:
        raise ValueError(f"w_prefix shape {w_p.shape} must match logp_theta {lp_th.shape}")

    w_t_arr = np.asarray(w_traj, dtype=np.float64)
    if w_t_arr.ndim == lp_th.ndim - 1 and w_t_arr.shape == lp_th.shape[:-1]:
        w_t = np.broadcast_to(w_t_arr[..., None], lp_th.shape)
    elif w_t_arr.shape == lp_th.shape:
        w_t = w_t_arr
    else:
        raise ValueError(
            f"w_traj shape {w_t_arr.shape} must match {lp_th.shape} or {lp_th.shape[:-1]}"
        )

    mask = (
        np.ones(lp_th.shape, dtype=bool)
        if active_mask is None
        else np.asarray(active_mask, dtype=bool)
    )
    if mask.shape != lp_th.shape:
        raise ValueError(f"active_mask shape {mask.shape} must match {lp_th.shape}")
    if not bool(np.all(np.isfinite(w_t[mask]))) or not bool(np.all(np.isfinite(w_p[mask]))):
        raise ValueError("Importance weights w_traj and w_prefix must be finite on active steps")
    if bool(np.any(mask & (w_t < 0.0))) or bool(np.any(mask & (w_p < 0.0))):
        raise ValueError("Importance weights w_traj and w_prefix must be nonnegative")

    safe_th = np.where(mask, lp_th, 0.0)
    safe_0 = np.where(mask, lp_0, 0.0)
    safe_adv = np.where(mask, adv, 0.0)
    safe_kl = np.where(mask, kl, 0.0)
    safe_wt = np.where(mask, w_t, 0.0)
    safe_wp = np.where(mask, w_p, 0.0)

    log_diff = safe_th - safe_0
    with np.errstate(over="ignore"):
        ratio = np.where(mask, np.exp(log_diff), 1.0)
    adv_c = (
        np.clip(safe_adv, -float(adv_clamp), float(adv_clamp))
        if adv_clamp is not None
        else safe_adv.copy()
    )
    adv_c = np.where(mask, adv_c, 0.0)

    r_clipped = np.clip(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    safe_ratio = np.where(adv_c == 0.0, 1.0, ratio)
    unclipped = np.where(adv_c == 0.0, 0.0, safe_ratio * adv_c)
    surr = np.minimum(unclipped, r_clipped * adv_c)
    if dual_clip is not None:
        surr = np.where(adv_c < 0.0, np.maximum(surr, float(dual_clip) * adv_c), surr)
    surr = np.where(mask, surr, 0.0)

    safe_surr_wt = np.where(safe_wt == 0.0, 0.0, surr)
    per_step_pg = np.where(mask, -safe_wt * safe_surr_wt, 0.0)
    per_step_kl = np.where(mask, float(beta_kl) * safe_wp * safe_kl, 0.0)

    n_active = float(np.sum(mask))
    if norm_denom is not None:
        if norm_denom <= 0.0 or not math.isfinite(norm_denom):
            raise ValueError(f"norm_denom must be finite and > 0, got {norm_denom}")
        denom = float(norm_denom)
    else:
        denom = max(n_active, 1.0)

    loss_pg = float(np.sum(per_step_pg)) / denom
    loss_kl = float(np.sum(per_step_kl)) / denom
    clip_frac = (
        float(np.sum(mask & (np.abs(ratio - 1.0) > float(clip_eps)))) / n_active
        if n_active > 0.0
        else 0.0
    )

    return CorrectedPPOSurrogateResult(
        loss_total=loss_pg + loss_kl,
        loss_pg=loss_pg,
        loss_kl=loss_kl,
        per_step_pg=per_step_pg,
        per_step_kl=per_step_kl,
        ratio=ratio,
        adv_clamped=adv_c,
        surrogate_unweighted=surr,
        denom=denom,
        clip_frac=clip_frac,
    )


def compute_prefix_weighted_semi_mdp_gae(
    deltas: np.ndarray,
    gamma_lam: np.ndarray,
    w_prefix_e: np.ndarray,
    seat_ids: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    hanchan_done: np.ndarray | None = None,
    num_seats: int = 4,
) -> np.ndarray:
    """Compute exact 4-seat prefix-weighted linear semi-MDP GAE (section 4.3, Thm 88).

    Performs a reverse scan maintaining per-seat accumulators so that each genuine decision
    `t_k` of seat `i` receives:

        A_prefix(t_k) = sum_{j >= k} (prod_{l=k}^{j-1} gamma_l * lam_l) * W_{e_j} * delta_j,

    where `e_j` is the joint trajectory point at which `delta_j` becomes measurable.
    """
    d_in = np.asarray(deltas, dtype=np.float64)
    gl_in = np.asarray(gamma_lam, dtype=np.float64)
    w_in = np.asarray(w_prefix_e, dtype=np.float64)
    s_in = np.asarray(seat_ids, dtype=np.int64)
    is_1d = d_in.ndim == 1
    if d_in.ndim not in (1, 2):
        raise ValueError(f"deltas must be 1D [T] or 2D [B, T], got shape {d_in.shape}")
    if gl_in.shape != d_in.shape or w_in.shape != d_in.shape or s_in.shape != d_in.shape:
        raise ValueError(
            f"Shape mismatch: deltas={d_in.shape}, gamma_lam={gl_in.shape}, "
            f"w_prefix_e={w_in.shape}, seat_ids={s_in.shape}"
        )

    d_2d = d_in[None, :] if is_1d else d_in
    gl_2d = gl_in[None, :] if is_1d else gl_in
    w_2d = w_in[None, :] if is_1d else w_in
    s_2d = s_in[None, :] if is_1d else s_in
    b_sz, t_len = d_2d.shape

    if valid_mask is None:
        v_2d = (s_2d >= 0) & (s_2d < num_seats)
    else:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != d_in.shape:
            raise ValueError(f"valid_mask shape {vm.shape} must match deltas {d_in.shape}")
        v_2d = (vm[None, :] if is_1d else vm) & (s_2d >= 0) & (s_2d < num_seats)

    if hanchan_done is None:
        done_2d: np.ndarray | None = None
    else:
        dm = np.asarray(hanchan_done, dtype=bool)
        if dm.shape != d_in.shape:
            raise ValueError(f"hanchan_done shape {dm.shape} must match deltas {d_in.shape}")
        done_2d = dm[None, :] if is_1d else dm

    adv = np.zeros((b_sz, t_len), dtype=np.float64)
    running = np.zeros((b_sz, num_seats), dtype=np.float64)
    rows = np.arange(b_sz, dtype=np.intp)

    for t in range(t_len - 1, -1, -1):
        if done_2d is not None and bool(np.any(done_2d[:, t])):
            running[done_2d[:, t], :] = 0.0
        act = v_2d[:, t]
        if not bool(np.any(act)):
            continue
        act_rows = rows[act]
        act_seats = s_2d[act_rows, t]
        val = (
            w_2d[act_rows, t] * d_2d[act_rows, t]
            + gl_2d[act_rows, t] * running[act_rows, act_seats]
        )
        adv[act_rows, t] = val
        running[act_rows, act_seats] = val

    return adv[0] if is_1d else adv


@dataclass(frozen=True)
class EssMetrics:
    """Empirical and theoretical defensive-mixture ESS diagnostics (section 3.2, Thm 84)."""

    n_trajectories: int
    eps: float
    mean_weight: float
    second_moment: float
    min_weight: float
    max_weight: float
    theoretical_max_weight: float
    weight_bound_satisfied: bool
    ess: float
    ess_frac: float
    theoretical_pop_ess_floor: float
    meets_pop_floor: bool


def compute_ess_metrics(
    w_traj: np.ndarray,
    eps: float,
    *,
    bound_tol: float = 1.0e-12,
    floor_tol: float = 0.0,
) -> EssMetrics:
    """Compute empirical ESS fraction and verify Theorem 84 population lower bound `1 - eps`."""
    eps_f = float(eps)
    if not math.isfinite(eps_f) or not (0.0 <= eps_f < 1.0):
        raise ValueError(f"eps must lie in [0, 1), got {eps}")
    w = np.asarray(w_traj, dtype=np.float64).reshape(-1)
    n = int(w.shape[0])
    if n == 0:
        raise ValueError("w_traj must be nonempty")
    if bool(np.any(~np.isfinite(w))):
        raise ValueError("w_traj contains non-finite values")

    max_bound = 1.0 / (1.0 - eps_f)
    pop_floor = 1.0 - eps_f
    mean_w = float(np.mean(w))
    m2 = float(np.mean(w * w))
    min_w = float(np.min(w))
    max_w = float(np.max(w))
    ess_frac = (mean_w * mean_w / m2) if m2 > 0.0 else 0.0
    ess = ess_frac * float(n)
    bound_ok = bool((min_w > 0.0) and (max_w <= max_bound + bound_tol))
    floor_ok = bool(ess_frac >= pop_floor - floor_tol)

    return EssMetrics(
        n_trajectories=n,
        eps=eps_f,
        mean_weight=mean_w,
        second_moment=m2,
        min_weight=min_w,
        max_weight=max_w,
        theoretical_max_weight=max_bound,
        weight_bound_satisfied=bound_ok,
        ess=ess,
        ess_frac=ess_frac,
        theoretical_pop_ess_floor=pop_floor,
        meets_pop_floor=floor_ok,
    )


def compute_intervention_responsibilities(
    alpha_seq: np.ndarray,
    l_seq: np.ndarray,
    d_term: np.ndarray | float,
) -> np.ndarray:
    """Compute exact Rao-Blackwell intervention responsibilities `psi_t = alpha_t * L_t / D_T`.

    Satisfies `psi_t >= 0` and `sum_t psi_t <= 1` pointwise (Theorem 85), enabling
    evidence recovery from every trajectory (including ordinary non-intervened hanchans).
    """
    a = np.asarray(alpha_seq, dtype=np.float64)
    ell = np.asarray(l_seq, dtype=np.float64)
    if a.shape != ell.shape or a.ndim not in (1, 2):
        raise ValueError(f"alpha_seq {a.shape} and l_seq {ell.shape} must be matching 1D or 2D")
    if bool(np.any(a < 0.0)) or bool(np.any(ell < 0.0)):
        raise ValueError("alpha_seq and l_seq must be nonnegative")

    dt = np.asarray(d_term, dtype=np.float64)
    if bool(np.any(dt <= 0.0)) or bool(np.any(~np.isfinite(dt))):
        raise ValueError("d_term must be strictly positive and finite")

    if a.ndim == 2:
        if dt.ndim == 0:
            dt_exp = dt
        elif dt.shape == (a.shape[0],):
            dt_exp = dt[:, None]
        elif dt.shape == a.shape:
            dt_exp = dt
        else:
            raise ValueError(f"d_term shape {dt.shape} incompatible with alpha_seq {a.shape}")
    else:
        if dt.ndim != 0 and dt.shape != a.shape:
            raise ValueError(f"d_term shape {dt.shape} incompatible with 1D alpha_seq {a.shape}")
        dt_exp = dt

    return (a * ell) / dt_exp


def compute_balanced_gate_delta_hat(
    chosen_group: np.ndarray,
    y_return: np.ndarray,
    baseline: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute balanced binary-gate estimate `2 * (2*G_t - 1) * (Y - B)` (`0` outside gate)."""
    grp = np.asarray(chosen_group, dtype=np.int64)
    y = np.asarray(y_return, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    sign = np.where(grp == 1, 2.0, np.where(grp == 0, -2.0, 0.0))
    return sign * (y - b)


def compute_within_group_kl(
    p_group: np.ndarray | float,
    pref_group: np.ndarray | float,
) -> np.ndarray:
    """Compute exact conditional reverse KL `D_KL(q || q_ref)` within one semantic group.

    Accepts normalized conditional distributions, unnormalized group probability slices,
    masked full-action probability vectors, or scalar singletons (returning exact `0.0`).
    """
    p = np.asarray(p_group, dtype=np.float64)
    pr = np.asarray(pref_group, dtype=np.float64)
    if p.shape != pr.shape:
        raise ValueError(f"p_group shape {p.shape} must match pref_group shape {pr.shape}")
    if bool(np.any(~np.isfinite(p))) or bool(np.any(~np.isfinite(pr))):
        raise ValueError("Group probabilities must be finite")
    if bool(np.any(p < 0.0)) or bool(np.any(pr < 0.0)):
        raise ValueError("Group probabilities must be nonnegative")

    if p.ndim == 0:
        if float(p) <= 0.0 or float(pr) <= 0.0:
            raise ValueError("Singleton group probabilities must be strictly positive")
        return np.asarray(0.0, dtype=np.float64)

    sum_p = np.sum(p, axis=-1, keepdims=True)
    sum_pr = np.sum(pr, axis=-1, keepdims=True)
    if bool(np.any(sum_p <= 0.0)) or bool(np.any(sum_pr <= 0.0)):
        raise ValueError("Each semantic group must have strictly positive total probability mass")

    q = p / sum_p
    qr = pr / sum_pr
    if bool(np.any((q > 0.0) & (qr <= 0.0))):
        raise ValueError("Reference policy has zero probability on an action supported by pi0")

    pos = q > 0.0
    safe_q = np.where(pos, q, 1.0)
    safe_qr = np.where(pos, qr, 1.0)
    terms = np.where(pos, q * (np.log(safe_q) - np.log(safe_qr)), 0.0)
    return np.asarray(np.sum(terms, axis=-1), dtype=np.float64)


def compute_rnad_gate_kl_term(
    z: np.ndarray | float,
    z_ref: np.ndarray | float,
    pi0_g0: np.ndarray | float,
    pi0_g1: np.ndarray | float,
    piref_g0: np.ndarray | float,
    piref_g1: np.ndarray | float,
) -> np.ndarray:
    """Compute exact Theorem 87 reverse-KL gate factor `K_gate = (z - z_ref) + K_1 - K_0`.

    Satisfies `d/dz D_KL(pi_z || pi_ref) = m * p * (1 - p) * K_gate`, with `K_1 = K_0 = 0`
    identically on singleton matched Riichi/dama pairs (`|G_0| = |G_1| = 1`).
    """
    zf = np.asarray(z, dtype=np.float64)
    zrf = np.asarray(z_ref, dtype=np.float64)
    k0 = compute_within_group_kl(pi0_g0, piref_g0)
    k1 = compute_within_group_kl(pi0_g1, piref_g1)
    return np.asarray((zf - zrf) + k1 - k0, dtype=np.float64)


def compute_gate_gradient_replacement(
    psi_t: np.ndarray | float,
    m: np.ndarray | float,
    p: np.ndarray | float,
    delta_hat_term: np.ndarray | float,
    delta_hat_prod: np.ndarray | float,
    k_gate: np.ndarray | float,
    beta_kl: float,
    kappa: float = 1.0,
    c_scale: float = 0.25,
) -> np.ndarray:
    """Compute exact §5.4 non-double-counting regularized gate-gradient replacement (Thm 87).

    Evaluates the scalar coefficient multiplying `grad_theta z`:

        g_extra = kappa * psi_t * (
            c_scale * delta_hat_term
            - H * delta_hat_prod
            - beta_kl * (c_scale - H) * k_gate
        ),

    where `H = m * p * (1 - p)`. Adding `E_q[g_extra]` to the base regularized gradient
    `H * (Delta_prod - beta_kl * K_gate)` yields the exact convex interpolation
    `(1 - kappa * alpha) * H * (Delta_prod - beta_kl * K_gate)
     + kappa * alpha * c_scale * (Delta_term - beta_kl * K_gate)`.
    """
    if not math.isfinite(beta_kl) or beta_kl < 0.0:
        raise ValueError(f"beta_kl must be finite and >= 0, got {beta_kl}")
    if not math.isfinite(kappa) or kappa < 0.0:
        raise ValueError(f"kappa must be finite and >= 0, got {kappa}")
    if not math.isfinite(c_scale) or c_scale <= 0.0:
        raise ValueError(f"c_scale must be finite and > 0, got {c_scale}")

    psi = np.asarray(psi_t, dtype=np.float64)
    mf = np.asarray(m, dtype=np.float64)
    pf = np.asarray(p, dtype=np.float64)
    d_term = np.asarray(delta_hat_term, dtype=np.float64)
    d_prod = np.asarray(delta_hat_prod, dtype=np.float64)
    kg = np.asarray(k_gate, dtype=np.float64)

    h_curv = mf * pf * (1.0 - pf)
    bracket = (
        float(c_scale) * d_term - h_curv * d_prod - float(beta_kl) * (float(c_scale) - h_curv) * kg
    )
    return np.asarray(float(kappa) * psi * bracket, dtype=np.float64)


@dataclass(frozen=True)
class FrozenHanchanRecord:
    """Complete frozen-policy hanchan record for exact reference evaluation (§4.4)."""

    actor_version: int
    seat_ids: np.ndarray
    active_learner_mask: np.ndarray
    cat_ids: np.ndarray
    alpha_seq: np.ndarray
    l_seq: np.ndarray
    chosen_group: np.ndarray
    logp_pi0: np.ndarray
    w_prefix_before: np.ndarray
    w_prefix_after: np.ndarray
    d_term: float
    w_term: float
    terminal_returns_4: np.ndarray
    intervened_step: int = -1


@dataclass(frozen=True)
class FrozenHanchanCohortSummary:
    """Exact fixed-match-count (`1/N`) reference summary across completed frozen hanchans."""

    n_hanchans: int
    actor_version: int
    ess_metrics: EssMetrics
    mean_return_4: np.ndarray
    se_return_4: np.ndarray
    rb_gate_adv_by_cat: np.ndarray
    rb_gate_se_by_cat: np.ndarray
    rb_alpha_mass_by_cat: np.ndarray
    max_psi_sum: float


def evaluate_frozen_hanchan_cohort(
    records: Sequence[FrozenHanchanRecord],
    spec: CategoryBudgetSpec,
    *,
    baselines: Sequence[np.ndarray] | None = None,
) -> FrozenHanchanCohortSummary:
    """Validate and aggregate a frozen-hanchan reference cohort using exact `1/N` scaling (§4.4)."""
    n_h = len(records)
    if n_h == 0:
        raise ValueError("Frozen-hanchan cohort must contain at least one completed record")
    if baselines is not None and len(baselines) != n_h:
        raise ValueError(f"baselines length {len(baselines)} must match records length {n_h}")

    version0 = records[0].actor_version
    w_terms = np.empty((n_h,), dtype=np.float64)
    weighted_returns = np.empty((n_h, 4), dtype=np.float64)
    n_c = spec.n_cats
    rb_per_hanchan = np.zeros((n_h, n_c), dtype=np.float64)
    alpha_mass = np.zeros((n_h, n_c), dtype=np.float64)
    max_psi_sum = 0.0

    for idx, rec in enumerate(records):
        if rec.actor_version != version0:
            raise ValueError(
                f"Mixed actor versions in frozen cohort: expected {version0}, got {rec.actor_version}"
            )
        if rec.d_term <= 0.0 or not math.isfinite(rec.d_term):
            raise ValueError(f"Record {idx} has invalid d_term={rec.d_term}")
        expected_w = 1.0 / rec.d_term
        if abs(rec.w_term - expected_w) > 1.0e-12 * max(1.0, expected_w):
            raise ValueError(
                f"Record {idx} w_term={rec.w_term} disagrees with 1/d_term={expected_w}"
            )
        if rec.terminal_returns_4.shape != (4,):
            raise ValueError(
                f"Record {idx} terminal_returns_4 must have shape (4,), got {rec.terminal_returns_4.shape}"
            )
        w_terms[idx] = rec.w_term
        weighted_returns[idx] = rec.w_term * rec.terminal_returns_4

        psi = compute_intervention_responsibilities(rec.alpha_seq, rec.l_seq, rec.d_term)
        psi_sum = float(np.sum(psi))
        if psi_sum > 1.0 + 1.0e-12:
            raise ValueError(f"Record {idx} violated Theorem 85 sum(psi) <= 1: got {psi_sum}")
        max_psi_sum = max(max_psi_sum, psi_sum)

        seats = np.asarray(rec.seat_ids, dtype=np.int64)
        valid_seat = (seats >= 0) & (seats < 4)
        y_step = np.where(valid_seat, rec.terminal_returns_4[np.clip(seats, 0, 3)], 0.0)
        b_step = (
            np.asarray(baselines[idx], dtype=np.float64)
            if baselines is not None
            else np.zeros_like(y_step)
        )
        delta_hat = compute_balanced_gate_delta_hat(rec.chosen_group, y_step, b_step)
        cids = np.asarray(rec.cat_ids, dtype=np.int64)
        active_mask = np.asarray(rec.active_learner_mask, dtype=bool)
        if active_mask.shape != cids.shape:
            raise ValueError(
                f"Record {idx} active_learner_mask shape {active_mask.shape} "
                f"must match cat_ids shape {cids.shape}"
            )
        for cat in range(n_c):
            cmask = (cids == cat) & active_mask
            if bool(np.any(cmask)):
                rb_per_hanchan[idx, cat] = float(np.sum(psi[cmask] * delta_hat[cmask]))
                alpha_mass[idx, cat] = float(np.sum(rec.w_term * rec.alpha_seq[cmask]))

    ess = compute_ess_metrics(w_terms, spec.eps)
    if not ess.weight_bound_satisfied:
        raise ValueError(
            f"Frozen cohort violated Theorem 83 weight ceiling {spec.max_weight:.6f}: "
            f"observed max={ess.max_weight:.6f}"
        )

    mean_ret = np.mean(weighted_returns, axis=0)
    se_ret = (
        np.std(weighted_returns, axis=0, ddof=1) / math.sqrt(n_h)
        if n_h > 1
        else np.zeros((4,), dtype=np.float64)
    )
    rb_mean = np.mean(rb_per_hanchan, axis=0)
    rb_se = (
        np.std(rb_per_hanchan, axis=0, ddof=1) / math.sqrt(n_h)
        if n_h > 1
        else np.zeros((n_c,), dtype=np.float64)
    )
    alpha_mean = np.mean(alpha_mass, axis=0)

    return FrozenHanchanCohortSummary(
        n_hanchans=n_h,
        actor_version=version0,
        ess_metrics=ess,
        mean_return_4=mean_ret,
        se_return_4=se_ret,
        rb_gate_adv_by_cat=rb_mean,
        rb_gate_se_by_cat=rb_se,
        rb_alpha_mass_by_cat=alpha_mean,
        max_psi_sum=max_psi_sum,
    )
