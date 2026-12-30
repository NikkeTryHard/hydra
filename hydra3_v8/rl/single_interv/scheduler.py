"""Deep Report #5 (sections 2-5) single-intervention scheduler and exploration state.

Pure-NumPy predictable geometric category budgets, persistent physical-table single-U
interval scheduling, and conditional chunk weighting (Theorems 82-83, section 4.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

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
