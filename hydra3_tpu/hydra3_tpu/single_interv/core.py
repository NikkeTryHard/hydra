"""Pure-JAX TPU Rao-Blackwellized Single-Intervention Pure-V PPO (Deep Report #5 §§2-5).

Self-contained FP32-safe (`x64=False`) implementation aligned 1:1 with the Lean 4 proofs
in `V8Report5RlEstimator.lean` (Theorems 82-86) and `V8Report5RegAndRepr.lean`
(Theorems 87-88), using zero dot/MXU ops and zero C++ BatchPool edits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

CAT_NONE: int = -1
CAT_RIICHI_DAMA: int = 0
CAT_CALL_PASS: int = 1
CAT_PUSH_RETREAT: int = 2
CAT_KAN_DECLINE: int = 3
NUM_INTERV_CATS: int = 4

GATE_OUT: int = 0
GATE_G0: int = 1
GATE_G1: int = 2

_LOG_HALF: float = -math.log(2.0)
_FINITE_LOGP_FLOOR: float = -1.0e20


@dataclass(frozen=True)
class SingleIntervConfig:
    """Configuration for 4-category single-intervention exploration & RB gate updates."""

    eps_cats: tuple[float, float, float, float] = (0.080, 0.080, 0.065, 0.025)
    hazards: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.50)
    min_gate_mass: float = 0.05
    min_arm_prob: float = 1.0e-4
    require_dama_yaku: bool = True
    push_require_south_or_oorasu: bool = False
    rb_kappa: float = 0.0
    rb_c_scale: float = 0.25
    rb_delta_z_max: float = 0.25

    def __post_init__(self) -> None:
        if len(self.eps_cats) != NUM_INTERV_CATS or len(self.hazards) != NUM_INTERV_CATS:
            raise ValueError("eps_cats and hazards must each have length 4")
        if any(not math.isfinite(e) or e < 0.0 for e in self.eps_cats):
            raise ValueError(f"eps_cats must be finite and >= 0, got {self.eps_cats}")
        if any(not math.isfinite(h) or not (0.0 < h <= 1.0) for h in self.hazards):
            raise ValueError(f"hazards must lie in (0, 1], got {self.hazards}")
        tot = float(sum(self.eps_cats))
        if not math.isfinite(tot) or not (0.0 < tot < 0.99):
            raise ValueError(f"sum(eps_cats) must lie strictly in (0, 0.99), got {tot}")
        for name, val, lo, hi, inc in (
            ("min_gate_mass", self.min_gate_mass, 0.0, 1.0, True),
            ("min_arm_prob", self.min_arm_prob, 0.0, 0.5, True),
            ("rb_kappa", self.rb_kappa, 0.0, math.inf, True),
            ("rb_c_scale", self.rb_c_scale, 0.0, math.inf, False),
            ("rb_delta_z_max", self.rb_delta_z_max, 0.0, math.inf, False),
        ):
            if not math.isfinite(val) or not (val >= lo if inc else val > lo) or val > hi:
                raise ValueError(f"{name} out of range, got {val}")

    @property
    def eps(self) -> float:
        return float(sum(self.eps_cats))

    @property
    def max_weight(self) -> float:
        return 1.0 / (1.0 - self.eps)

    @property
    def min_ess_frac(self) -> float:
        return 1.0 - self.eps


class TableExplorationState(NamedTuple):
    """Persistent physical-table exploration state `[Bc]` in TPU HBM (Thms 82-83, §4.4)."""

    a_cum: jax.Array
    log_b_cum: jax.Array
    a_start: jax.Array
    log_b_seg: jax.Array
    cat_k: jax.Array
    intervened: jax.Array
    seg_spent_at_start: jax.Array


class SingleIntervSampleResult(NamedTuple):
    """Per-step outputs of `sample_single_intervention_dense_bk`."""

    next_state: TableExplorationState
    chosen_local: jax.Array
    chosen_pi0_logp: jax.Array
    chosen_beh_logp: jax.Array
    gate_g01_u8: jax.Array
    cat_id_i8: jax.Array
    elig_mask: jax.Array
    trigger_now: jax.Array
    alpha_t: jax.Array
    h_actual: jax.Array
    log_l_t: jax.Array
    w_prefix_before: jax.Array
    w_seg_prefix_before: jax.Array
    log_d_after: jax.Array
    log_d_cum_after: jax.Array
    log_alpha_seg_l: jax.Array


class RBGateSurrogateOut(NamedTuple):
    """Outputs of `compute_rb_gate_surrogate` for RL loss wiring and diagnostics."""

    loss_per_row: jax.Array
    loss_mean: jax.Array
    rb_coeff: jax.Array
    k_gate: jax.Array
    h_gate: jax.Array
    delta_z: jax.Array
    tr_clipped: jax.Array


def init_table_exploration_state(batch_size: int) -> TableExplorationState:
    """Initialize `batch_size` fresh physical tables at hanchan start."""
    bc = int(batch_size)
    if bc < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}")
    zf, ni, fb = (
        jnp.zeros((bc,), jnp.float32),
        jnp.full((bc,), -jnp.inf, jnp.float32),
        jnp.zeros((bc,), jnp.bool_),
    )
    return TableExplorationState(
        zf, ni, zf, ni, jnp.zeros((bc, NUM_INTERV_CATS), jnp.int32), fb, fb
    )


def reset_completed_tables(
    state: TableExplorationState, term_done: jax.Array
) -> TableExplorationState:
    """Reset exploration state strictly on physical tables with `term_done == True`."""
    d = term_done.astype(jnp.bool_)
    zf, ni, fb = (
        jnp.zeros_like(state.a_cum),
        jnp.full_like(state.log_b_cum, -jnp.inf),
        jnp.zeros_like(state.intervened),
    )
    return TableExplorationState(
        jnp.where(d, zf, state.a_cum),
        jnp.where(d, ni, state.log_b_cum),
        jnp.where(d, zf, state.a_start),
        jnp.where(d, ni, state.log_b_seg),
        jnp.where(d[:, None], jnp.int32(0), state.cat_k),
        jnp.where(d, fb, state.intervened),
        jnp.where(d, fb, state.seg_spent_at_start),
    )


def begin_rollout_segment(state: TableExplorationState) -> TableExplorationState:
    """Snapshot generation-boundary state (`a_start`, `seg_spent_at_start`) without reset."""
    return TableExplorationState(
        state.a_cum,
        state.log_b_cum,
        state.a_cum,
        jnp.full_like(state.log_b_seg, -jnp.inf),
        state.cat_k,
        state.intervened,
        state.intervened,
    )


def _log1m(x: jax.Array) -> jax.Array:
    return jnp.log1p(-jnp.minimum(x, jnp.float32(1.0 - 1.0e-7)))


def _safe_logaddexp(a: jax.Array, b: jax.Array) -> jax.Array:
    both = jnp.isneginf(a) & jnp.isneginf(b)
    return jnp.where(
        both, jnp.float32(-jnp.inf), jnp.logaddexp(jnp.where(both, 0.0, a), jnp.where(both, 0.0, b))
    )


def _masked_lse_neg_inf(x: jax.Array, mask: jax.Array) -> jax.Array:
    valid = mask & (x > jnp.float32(_FINITE_LOGP_FLOOR)) & jnp.isfinite(x)
    has_any = jnp.any(valid, axis=-1)
    m = jnp.max(jnp.where(valid, x, jnp.float32(-jnp.inf)), axis=-1, keepdims=True)
    ms = jnp.where(has_any[..., None], m, jnp.float32(0.0))
    x_safe = jnp.where(valid, x, jnp.float32(0.0))
    s = jnp.sum(
        jnp.where(
            valid,
            jnp.exp(jnp.where(valid, x_safe - ms, jnp.float32(-1.0e30))),
            jnp.float32(0.0),
        ),
        axis=-1,
    )
    return jnp.where(
        has_any,
        jnp.squeeze(ms, -1) + jnp.log(jnp.maximum(s, jnp.float32(1.0e-30))),
        jnp.float32(-jnp.inf),
    )


def _masked_lse_diff(x: jax.Array, mask: jax.Array) -> jax.Array:
    """Double-`where` differentiable masked logsumexp along `axis=-1` (`0.0` on empty rows)."""
    valid = mask & lax.stop_gradient(jnp.isfinite(x))
    has_any = jnp.any(valid, axis=-1, keepdims=True)
    ms = lax.stop_gradient(
        jnp.where(
            has_any,
            jnp.max(jnp.where(valid, x, jnp.float32(-jnp.inf)), axis=-1, keepdims=True),
            jnp.float32(0.0),
        )
    )
    x_safe = jnp.where(valid, x, jnp.float32(0.0))
    e = jnp.where(
        valid,
        jnp.exp(jnp.where(valid, x_safe - ms, jnp.float32(-1.0e30))),
        jnp.float32(0.0),
    )
    s = jnp.where(
        has_any,
        jnp.maximum(jnp.sum(e, axis=-1, keepdims=True), jnp.float32(1.0e-30)),
        jnp.float32(1.0),
    )
    return jnp.where(
        jnp.squeeze(has_any, axis=-1),
        jnp.squeeze(ms + jnp.log(s), axis=-1),
        jnp.float32(0.0),
    )


def _normalize_legal_logp(logp_bk: jax.Array, legal: jax.Array) -> tuple[jax.Array, jax.Array]:
    lp_raw = logp_bk.astype(jnp.float32)
    lp_ok = legal & (lp_raw > jnp.float32(_FINITE_LOGP_FLOOR)) & jnp.isfinite(lp_raw)
    lp_norm = jnp.where(
        lp_ok, lp_raw - _masked_lse_neg_inf(lp_raw, lp_ok)[:, None], jnp.float32(-jnp.inf)
    )
    return lp_norm, lp_ok


def _gate_eligible_logp(
    logp: jax.Array, g0: jax.Array, g1: jax.Array, turn_ok: jax.Array, cfg: SingleIntervConfig
) -> jax.Array:
    lm0, lm1 = _masked_lse_neg_inf(logp, g0), _masked_lse_neg_inf(logp, g1)
    fin = jnp.isfinite(lm0) & jnp.isfinite(lm1)
    lm, z = _safe_logaddexp(lm0, lm1), jnp.where(fin, lm1 - lm0, jnp.float32(0.0))
    ok = turn_ok & jnp.any(g0, -1) & jnp.any(g1, -1) & fin
    if cfg.min_gate_mass > 0.0:
        ok = ok & (lm >= jnp.float32(math.log(cfg.min_gate_mass)))
    if cfg.min_arm_prob > 0.0:
        ok = ok & (
            jnp.minimum(-jax.nn.softplus(-z), -jax.nn.softplus(z))
            >= jnp.float32(math.log(cfg.min_arm_prob))
        )
    return ok


def _extract_packed_col112_f32(tok_tile_u32: jax.Array) -> jax.Array:
    """Extract dense `col112` (`dama_yaku_live_frac`) `[..., 34]` f32 from `S2[104..120]`."""
    u32 = jnp.uint32
    lead = tok_tile_u32.shape[:-1]
    pairs = tok_tile_u32[..., 360:377].astype(u32)
    lo = lax.bitcast_convert_type(pairs << u32(16), jnp.float32)
    hi = lax.bitcast_convert_type(pairs & u32(0xFFFF0000), jnp.float32)
    return jnp.stack([lo, hi], axis=-1).reshape((*lead, 34))
