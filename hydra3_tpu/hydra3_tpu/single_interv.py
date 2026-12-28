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


def detect_semantic_gates_dense_bk(
    pi0_bk: jax.Array,
    legal_bk: jax.Array,
    desc_bk: jax.Array,
    tok_pub: jax.Array | None,
    cfg: SingleIntervConfig,
    *,
    logp_bk: jax.Array | None = None,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Detect priority-ordered 4-category disjoint semantic gates on `[B, 32]` candidates.

    Wire indices (`token_wire.hpp:73-100`, `token_wire_v71/v72.hpp`): `desc_bk` cols
    1=kind (0 PASS, 1/2 DISCARD/TSUMOGIRI, 3 RIICHI, 4..6 CHI/PON/DAIMINKAN, 7..8 ANKAN/KAKAN,
    9..10 RON/TSUMO), 3=face, 4=red, 5=from_draw, 6=declare_riichi; `tok_pub` tiles 0..33
    cols 22=best_shanten, 28/34/40=opp genbutsu, 112=dama_yaku; seats 35..37 cols 26=riichi,
    33=open_melds/4; match row 38 cols 1/2/9/10=South/West/Oorasu.
    When `tokens_packed=(tok_tile_u32, tok_meta_bf16)` is supplied, reads rows `35..38` from
    `tok_meta_bf16[:, 1:5, :]`, `col112` from `S2[104..120]`, `col22` from `w0` bit 16, and
    `cols 28/34/40` from `w1` bits 11/14/17 with 0-ULP parity and zero `[B, 39, 128]` unpack.
    Returns `(gate_g01_u8 [B, 32] u8, cat_id_i8 [B] i8, elig_mask [B] bool)`.
    """
    f32, h5 = jnp.float32, jnp.float32(0.5)
    b_sz, k_sz = int(desc_bk.shape[0]), int(desc_bk.shape[1])
    legal = legal_bk.astype(jnp.bool_)
    if tokens_packed is not None:
        tok_tile_u32, tok_meta = tokens_packed
        if tok_tile_u32.ndim < 2 or tok_tile_u32.shape[-1] != 384:
            raise ValueError(f"Expected tok_tile_u32 shape [B, 384], got {tok_tile_u32.shape}")
        if tok_meta.ndim < 3 or tok_meta.shape[-2] != 5 or tok_meta.shape[-1] < 34:
            raise ValueError(f"Expected tok_meta shape [B, 5, >=34], got {tok_meta.shape}")
        tok_f: jax.Array | None = None
        meta_f: jax.Array | None = (
            lax.bitcast_convert_type(tok_meta, jnp.bfloat16).astype(f32)
            if tok_meta.dtype == jnp.uint16
            else tok_meta.astype(f32)
        )
    else:
        if tok_pub is None:
            raise ValueError("Either tok_pub or tokens_packed must be provided")
        if cfg.require_dama_yaku and tok_pub.shape[-1] <= 112:
            raise ValueError(
                f"require_dama_yaku=True needs tok_pub width > 112, got {tok_pub.shape}"
            )
        tok_f = (
            lax.bitcast_convert_type(tok_pub, jnp.bfloat16).astype(f32)
            if tok_pub.dtype == jnp.uint16
            else tok_pub.astype(f32)
        )
        meta_f = None
    kind, face = desc_bk[:, :, 1].astype(jnp.int32), desc_bk[:, :, 3].astype(jnp.int32)
    red, from_draw = desc_bk[:, :, 4].astype(jnp.int32), desc_bk[:, :, 5].astype(jnp.int32)
    decl_rii = desc_bk[:, :, 6].astype(jnp.int32)

    turn_ok = ~jnp.any(legal & ((kind == 9) | (kind == 10)), axis=-1)
    valid_face, safe_face = (face >= 0) & (face < 34), jnp.clip(face, 0, 33)
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)[:, None]

    if logp_bk is not None:
        lp, pos = _normalize_legal_logp(logp_bk, legal)
    else:
        pi_c = jnp.where(legal & jnp.isfinite(pi0_bk), jnp.maximum(pi0_bk.astype(f32), 0.0), 0.0)
        pos = pi_c > f32(0.0)
        lp = jnp.where(pos, jnp.log(jnp.where(pos, pi_c, f32(1.0))), f32(-jnp.inf))

    # Cat 0: Riichi vs matched Dama (exact 3-key match, flat argmax over [B, K*K]).
    non_rii = legal & ((kind == 1) | (kind == 2)) & (decl_rii == 0) & valid_face
    if cfg.require_dama_yaku:
        if tokens_packed is not None:
            c112_34 = _extract_packed_col112_f32(tokens_packed[0])
            dama_ok = c112_34[b_idx, safe_face] >= h5
        else:
            assert tok_f is not None
            dama_ok = tok_f[b_idx, safe_face, 112] >= h5
    else:
        dama_ok = valid_face
    c_dama, c_rii = (
        non_rii & dama_ok & pos,
        legal & (kind == 3) & (decl_rii == 1) & valid_face & pos,
    )
    p_mat = (
        c_dama[:, :, None]
        & c_rii[:, None, :]
        & (face[:, :, None] == face[:, None, :])
        & (red[:, :, None] == red[:, None, :])
        & (from_draw[:, :, None] == from_draw[:, None, :])
    )
    p_lm = _safe_logaddexp(lp[:, :, None], lp[:, None, :])
    p_z = jnp.where(p_mat, lp[:, None, :] - lp[:, :, None], f32(0.0))
    p_ok = p_mat
    if cfg.min_gate_mass > 0.0:
        p_ok = p_ok & (p_lm >= f32(math.log(cfg.min_gate_mass)))
    if cfg.min_arm_prob > 0.0:
        p_ok = p_ok & (
            jnp.minimum(-jax.nn.softplus(-p_z), -jax.nn.softplus(p_z))
            >= f32(math.log(cfg.min_arm_prob))
        )
    best = jnp.argmax(jnp.where(p_ok, p_lm, f32(-1.0e30)).reshape((b_sz, k_sz * k_sz)), -1)
    has_p, slot = jnp.any(p_ok, (1, 2)) & turn_ok, jnp.arange(k_sz, dtype=jnp.int32)[None, :]
    g0_0, g1_0 = (
        has_p[:, None] & (slot == (best // k_sz)[:, None]),
        has_p[:, None] & (slot == (best % k_sz)[:, None]),
    )

    # Cat 1: Call (CHI/PON/DAIMINKAN) vs Pass.
    g1_1, g0_1 = legal & ((kind == 4) | (kind == 5) | (kind == 6)), legal & (kind == 0)

    # Cat 2: Push vs Retreat under active opponent threats.
    if tokens_packed is not None:
        assert meta_f is not None
        u32 = jnp.uint32
        tile_u = tokens_packed[0].astype(u32)
        opp_t = (meta_f[:, 1:4, 26] >= h5) | (meta_f[:, 1:4, 33] >= h5)
        threat = jnp.any(opp_t, axis=-1)
        if cfg.push_require_south_or_oorasu:
            m38 = meta_f[:, 4, :]
            threat = threat & (
                (m38[:, 1] >= h5) | (m38[:, 2] >= h5) | (m38[:, 9] >= h5) | (m38[:, 10] >= h5)
            )
        w0_34 = jnp.concatenate([tile_u[:, 0:32], tile_u[:, 256:258]], axis=-1)
        w1_34 = jnp.concatenate([tile_u[:, 32:64], tile_u[:, 258:260]], axis=-1)
        genb_3 = jnp.stack(
            [
                (((w1_34 >> u32(bit_i)) & u32(1)) != u32(0))[b_idx, safe_face]
                for bit_i in (11, 14, 17)
            ],
            axis=-1,
        )
        best_sh = ((((w0_34 >> u32(16)) & u32(1)) != u32(0))[b_idx, safe_face]) & valid_face
    else:
        assert tok_f is not None
        opp_t = (tok_f[:, 35:38, 26] >= h5) | (tok_f[:, 35:38, 33] >= h5)
        threat = jnp.any(opp_t, axis=-1)
        if cfg.push_require_south_or_oorasu:
            m38 = tok_f[:, 38, :]
            threat = threat & (
                (m38[:, 1] >= h5) | (m38[:, 2] >= h5) | (m38[:, 9] >= h5) | (m38[:, 10] >= h5)
            )
        genb_3 = jnp.stack([tok_f[b_idx, safe_face, c] for c in (28, 34, 40)], axis=-1) >= h5
        best_sh = (tok_f[b_idx, safe_face, 22] >= h5) & valid_face
    genb_all = jnp.all((~opp_t[:, None, :]) | genb_3, axis=-1)
    is_disc = legal & ((kind == 1) | (kind == 2) | (kind == 3)) & valid_face
    g0_2 = threat[:, None] & non_rii & genb_all
    g1_2 = threat[:, None] & is_disc & (~genb_all) & (best_sh | (decl_rii == 1))

    # Cat 3: Kan (ANKAN/KAKAN) vs Decline.
    g1_3 = legal & ((kind == 7) | (kind == 8))
    g0_3 = legal & (~g1_3)

    e0 = _gate_eligible_logp(lp, g0_0, g1_0, turn_ok, cfg)
    e1 = _gate_eligible_logp(lp, g0_1, g1_1, turn_ok, cfg)
    e2 = _gate_eligible_logp(lp, g0_2, g1_2, turn_ok, cfg)
    e3 = _gate_eligible_logp(lp, g0_3, g1_3, turn_ok, cfg)
    p0, p1, p2, p3 = e0, (~e0) & e1, (~e0) & (~e1) & e2, (~e0) & (~e1) & (~e2) & e3

    elig_mask = p0 | p1 | p2 | p3
    cat_id_i8 = jnp.where(
        p0,
        jnp.int8(0),
        jnp.where(
            p1, jnp.int8(1), jnp.where(p2, jnp.int8(2), jnp.where(p3, jnp.int8(3), jnp.int8(-1)))
        ),
    )
    sel_g0 = (
        (p0[:, None] & g0_0) | (p1[:, None] & g0_1) | (p2[:, None] & g0_2) | (p3[:, None] & g0_3)
    )
    sel_g1 = (
        (p0[:, None] & g1_0) | (p1[:, None] & g1_1) | (p2[:, None] & g1_2) | (p3[:, None] & g1_3)
    )
    gate_g01_u8 = jnp.where(
        sel_g1, jnp.uint8(GATE_G1), jnp.where(sel_g0, jnp.uint8(GATE_G0), jnp.uint8(GATE_OUT))
    )
    return gate_g01_u8, cat_id_i8, elig_mask


def sample_single_intervention_dense_bk(
    rng_key: jax.Array,
    old_logp_bk: jax.Array,
    legal_bk: jax.Array,
    desc_bk: jax.Array,
    tok_pub: jax.Array | None,
    state: TableExplorationState,
    cfg: SingleIntervConfig,
    *,
    active_mask: jax.Array | None = None,
    heldout_mask: jax.Array | None = None,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
) -> SingleIntervSampleResult:
    """FP32-exact conditional-hazard sampler and Theorem 82-83 physical-table update."""
    f32, z0, ninf = jnp.float32, jnp.float32(0.0), jnp.float32(-jnp.inf)
    b_sz = int(old_logp_bk.shape[0])
    legal = legal_bk.astype(jnp.bool_)
    lp_norm, lp_ok = _normalize_legal_logp(old_logp_bk, legal)
    pi0_bk = jnp.where(lp_ok, jnp.exp(lp_norm), z0)

    active = jnp.ones((b_sz,), jnp.bool_) if active_mask is None else active_mask.astype(jnp.bool_)
    heldout = (
        jnp.zeros((b_sz,), jnp.bool_) if heldout_mask is None else heldout_mask.astype(jnp.bool_)
    )
    has_legal = jnp.any(lp_ok, axis=-1)

    raw_g01, raw_cat, raw_elig = detect_semantic_gates_dense_bk(
        pi0_bk, legal, desc_bk, tok_pub, cfg, logp_bk=lp_norm, tokens_packed=tokens_packed
    )
    elig = raw_elig & active & (~heldout) & has_legal
    cat_id_i8 = jnp.where(elig, raw_cat, jnp.int8(CAT_NONE))
    gate_g01_u8 = jnp.where(elig[:, None], raw_g01, jnp.uint8(GATE_OUT))

    eps_arr, h_arr = jnp.asarray(cfg.eps_cats, dtype=f32), jnp.asarray(cfg.hazards, dtype=f32)
    b_idx, safe_cat = (
        jnp.arange(b_sz, dtype=jnp.int32),
        jnp.where(elig, cat_id_i8.astype(jnp.int32), jnp.int32(0)),
    )
    k_cur = jnp.where(elig, state.cat_k[b_idx, safe_cat], jnp.int32(0))
    eps_g, h_g = eps_arr[safe_cat], h_arr[safe_cat]
    eps_h = eps_g * h_g
    log_eh = jnp.where(eps_h > z0, jnp.log(jnp.maximum(eps_h, f32(1.0e-30))), ninf)
    log_dec = jnp.where(
        k_cur == 0, z0, jnp.where(h_g >= f32(1.0), ninf, k_cur.astype(f32) * _log1m(h_g))
    )
    log_alpha = jnp.where(elig, log_eh + log_dec, ninf)
    raw_fin_a = jnp.isfinite(log_alpha)
    alpha_t = jnp.where(raw_fin_a, jnp.exp(jnp.where(raw_fin_a, log_alpha, f32(-100.0))), z0)
    h_actual = jnp.where(
        elig, jnp.clip(alpha_t / jnp.maximum(f32(1.0) - state.a_cum, f32(1.0e-7)), 0.0, 1.0), z0
    )
    fin_a = raw_fin_a & (h_actual > z0)

    key_trig, key_act = jax.random.split(rng_key)
    u_trig = (jax.random.bits(key_trig, (b_sz,), jnp.uint32).astype(f32) + f32(0.5)) * f32(2.0**-32)
    trigger_now = elig & (~state.intervened) & (u_trig < h_actual)

    g0, g1 = gate_g01_u8 == jnp.uint8(GATE_G0), gate_g01_u8 == jnp.uint8(GATE_G1)
    log_m0, log_m1, log_half = (
        _masked_lse_neg_inf(lp_norm, g0),
        _masked_lse_neg_inf(lp_norm, g1),
        f32(_LOG_HALF),
    )
    log_b = jnp.where(
        g1 & lp_ok,
        log_half + lp_norm - log_m1[:, None],
        jnp.where(g0 & lp_ok, log_half + lp_norm - log_m0[:, None], f32(-1.0e30)),
    )
    beh_lp = jnp.where(trigger_now[:, None], log_b, lp_norm)
    u_act = jax.random.uniform(key_act, lp_norm.shape, f32, minval=1.0e-7, maxval=1.0 - 1.0e-7)
    noisy = jnp.where(
        jnp.where(trigger_now[:, None], (g0 | g1) & lp_ok, lp_ok),
        beh_lp - jnp.log(-jnp.log(u_act)),
        f32(-1.0e30),
    )
    chosen_local = jnp.argmax(noisy, axis=-1).astype(jnp.int32)
    ch_g01 = gate_g01_u8[b_idx, chosen_local]
    ch_pi0_lp = jnp.where(has_legal, lp_norm[b_idx, chosen_local], z0)
    ch_beh_lp = jnp.where(has_legal, beh_lp[b_idx, chosen_local], z0)

    in_g0, in_g1 = elig & (ch_g01 == jnp.uint8(GATE_G0)), elig & (ch_g01 == jnp.uint8(GATE_G1))
    in_gate = in_g0 | in_g1
    log_l_t = jnp.where(in_g1, log_half - log_m1, jnp.where(in_g0, log_half - log_m0, ninf))

    l1m_prev, l1m_start = _log1m(state.a_cum), _log1m(state.a_start)
    w_pref = jnp.exp(-_safe_logaddexp(l1m_prev, state.log_b_cum))
    w_seg_pref = jnp.exp(
        -jnp.where(
            state.seg_spent_at_start, z0, _safe_logaddexp(l1m_prev - l1m_start, state.log_b_seg)
        )
    )

    # Theorem 83 post-intervention invariant: advance on ALL eligible steps even after trigger.
    cat_k_new = state.cat_k + (
        jax.nn.one_hot(safe_cat, NUM_INTERV_CATS, dtype=jnp.int32) * elig.astype(jnp.int32)[:, None]
    )
    h_row = h_arr[None, :]
    frac = jnp.where(
        cat_k_new == 0,
        z0,
        jnp.where(h_row >= f32(1.0), f32(1.0), -jnp.expm1(cat_k_new.astype(f32) * _log1m(h_row))),
    )
    a_new = jnp.where(
        elig, jnp.minimum(jnp.sum(eps_arr[None, :] * frac, -1), f32(cfg.eps)), state.a_cum
    )
    log_b_cum_new = _safe_logaddexp(
        state.log_b_cum, jnp.where(in_gate & fin_a, log_alpha + log_l_t, ninf)
    )
    log_a_seg = jnp.where((~state.seg_spent_at_start) & fin_a, log_alpha - l1m_start, ninf)
    log_al_seg = jnp.where(in_gate & jnp.isfinite(log_a_seg), log_a_seg + log_l_t, ninf)
    log_b_seg_new = jnp.where(
        state.seg_spent_at_start, ninf, _safe_logaddexp(state.log_b_seg, log_al_seg)
    )

    next_st = TableExplorationState(
        a_new,
        log_b_cum_new,
        state.a_start,
        log_b_seg_new,
        cat_k_new,
        state.intervened | trigger_now,
        state.seg_spent_at_start,
    )
    l1m_new = _log1m(a_new)
    log_d_cum = _safe_logaddexp(l1m_new, log_b_cum_new)
    log_d_seg = jnp.where(
        state.seg_spent_at_start, z0, _safe_logaddexp(l1m_new - l1m_start, log_b_seg_new)
    )
    return SingleIntervSampleResult(
        next_st,
        chosen_local,
        ch_pi0_lp,
        ch_beh_lp,
        gate_g01_u8,
        cat_id_i8,
        elig,
        trigger_now,
        alpha_t,
        h_actual,
        log_l_t,
        w_pref,
        w_seg_pref,
        log_d_seg,
        log_d_cum,
        log_al_seg,
    )


def compute_segment_weights_and_rb_psi(
    log_d_after: jax.Array,
    log_alpha_seg_l: jax.Array,
    done_hanchan: jax.Array,
    seg_spent_at_start: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Reverse-scan `[T, B]` segment importance weights `w_traj` and RB weights `psi_rb`."""
    log_d, log_al, done = (
        log_d_after.astype(jnp.float32),
        log_alpha_seg_l.astype(jnp.float32),
        done_hanchan.astype(jnp.bool_),
    )
    if int(log_d.shape[0]) == 0:
        return jnp.zeros_like(log_d), jnp.zeros_like(log_d)

    spent = seg_spent_at_start.astype(jnp.bool_)
    if spent.ndim == 1:
        di = done.astype(jnp.int32)
        spent = spent[None, :] & ((jnp.cumsum(di, axis=0) - di) == 0)

    def _rev(carry: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        cur = jnp.where(xs[1], xs[0], carry)
        return cur, cur

    _, log_d_end = lax.scan(_rev, log_d[-1], (log_d, done), reverse=True)
    eff_d = jnp.where(spent, jnp.float32(0.0), log_d_end)
    valid = (~spent) & jnp.isfinite(log_al)
    psi = jnp.where(valid, jnp.exp(jnp.where(valid, log_al - eff_d, jnp.float32(-1.0e30))), 0.0)
    return jnp.exp(-eff_d), psi


def compute_balanced_gate_delta_hat(
    chosen_g01_u8: jax.Array, y_return: jax.Array, baseline: jax.Array | float = 0.0
) -> jax.Array:
    """Compute Theorem 85(c) balanced gate estimate `2 * (2*G - 1) * (Y - B)` (`0` outside)."""
    g = chosen_g01_u8.astype(jnp.int32)
    sign = jnp.where(g == GATE_G1, 2.0, jnp.where(g == GATE_G0, -2.0, 0.0)).astype(jnp.float32)
    return sign * (y_return.astype(jnp.float32) - jnp.asarray(baseline, dtype=jnp.float32))


def _within_arm_reverse_kl(
    old_lp: jax.Array, ema_lp: jax.Array, mask: jax.Array, lm_old: jax.Array, lm_ref: jax.Array
) -> tuple[jax.Array, jax.Array]:
    floor, z0 = jnp.float32(_FINITE_LOGP_FLOOR), jnp.float32(0.0)
    lm_old_fin, lm_ref_fin = jnp.isfinite(lm_old), jnp.isfinite(lm_ref)
    lm_old_s = jnp.where(lm_old_fin, lm_old, z0)
    lm_ref_s = jnp.where(lm_ref_fin, lm_ref, z0)
    old_ok = mask & (old_lp > floor) & jnp.isfinite(old_lp) & lm_old_fin[..., None]
    old_safe = jnp.where(old_ok, old_lp, z0)
    log_q0 = jnp.where(old_ok, old_safe - lm_old_s[..., None], jnp.float32(-1.0e30))
    q0 = jnp.where(old_ok, jnp.exp(log_q0), z0)
    pos = old_ok & (q0 > z0)
    ref_ok = (ema_lp > floor) & jnp.isfinite(ema_lp) & lm_ref_fin[..., None]
    support_ok = jnp.all((~pos) | ref_ok, axis=-1)
    both_ok = pos & ref_ok
    ema_safe = jnp.where(both_ok, ema_lp, z0)
    log_qr = jnp.where(both_ok, ema_safe - lm_ref_s[..., None], z0)
    kl = jnp.sum(jnp.where(both_ok, q0 * jnp.where(both_ok, log_q0 - log_qr, z0), z0), axis=-1)
    return jnp.where(support_ok, kl, z0), support_ok


def compute_rb_gate_surrogate(
    logits_bk: jax.Array,
    old_logp_bk: jax.Array,
    ema_logp_bk: jax.Array,
    gate_g01_u8: jax.Array,
    psi_rb: jax.Array,
    delta_hat_term: jax.Array,
    delta_hat_prod: jax.Array,
    kl_ema_beta: jax.Array | float,
    cfg: SingleIntervConfig,
    *,
    inv_adv_scale: jax.Array | float = 1.0,
    active_mask: jax.Array | None = None,
) -> RBGateSurrogateOut:
    """Rao-Blackwellized Fisher-cancelled gate replacement loss (Report #5 §5.4, Thms 85-87)."""
    f32, z0 = jnp.float32, jnp.float32(0.0)
    logits_f = logits_bk.astype(f32)
    old_lp, ema_lp = (
        lax.stop_gradient(old_logp_bk.astype(f32)),
        lax.stop_gradient(ema_logp_bk.astype(f32)),
    )
    g0, g1 = gate_g01_u8 == jnp.uint8(GATE_G0), gate_g01_u8 == jnp.uint8(GATE_G1)
    has_both = jnp.any(g0, -1) & jnp.any(g1, -1)
    act = (
        jnp.ones(has_both.shape, jnp.bool_)
        if active_mask is None
        else active_mask.astype(jnp.bool_)
    )
    lm0_0, lm1_0 = _masked_lse_neg_inf(old_lp, g0), _masked_lse_neg_inf(old_lp, g1)
    lm0_r, lm1_r = _masked_lse_neg_inf(ema_lp, g0), _masked_lse_neg_inf(ema_lp, g1)
    fin_lg = lax.stop_gradient(jnp.isfinite(logits_f))
    rv = (
        act
        & has_both
        & jnp.any(g0 & fin_lg, axis=-1)
        & jnp.any(g1 & fin_lg, axis=-1)
        & jnp.isfinite(lm0_0)
        & jnp.isfinite(lm1_0)
    )

    z_th = _masked_lse_diff(logits_f, g1 & rv[..., None]) - _masked_lse_diff(
        logits_f, g0 & rv[..., None]
    )
    z_0 = jnp.where(rv, lm1_0 - lm0_0, z0)
    k1, sup1 = _within_arm_reverse_kl(old_lp, ema_lp, g1, lm1_0, lm1_r)
    k0, sup0 = _within_arm_reverse_kl(old_lp, ema_lp, g0, lm0_0, lm0_r)
    ref_ok = rv & jnp.isfinite(lm0_r) & jnp.isfinite(lm1_r) & sup0 & sup1
    z_ref = jnp.where(ref_ok, lm1_r - lm0_r, z0)
    k_gate = jnp.where(ref_ok, (z_0 - z_ref) + k1 - k0, z0)
    log_m = _safe_logaddexp(
        jnp.where(rv, lm0_0, f32(-jnp.inf)), jnp.where(rv, lm1_0, f32(-jnp.inf))
    )
    m_0 = jnp.clip(jnp.where(rv, jnp.exp(jnp.where(rv, log_m, f32(-100.0))), z0), 0.0, 1.0)
    h_gate = jnp.where(rv, m_0 * jax.nn.sigmoid(z_0) * jax.nn.sigmoid(-z_0), z0)

    c_sc, inv_sc, beta = (
        f32(cfg.rb_c_scale),
        jnp.asarray(inv_adv_scale, f32),
        jnp.asarray(kl_ema_beta, f32),
    )
    kl_term = jnp.where(ref_ok & (beta > z0), beta * (c_sc - h_gate) * k_gate, z0)
    raw_c = (
        f32(cfg.rb_kappa)
        * psi_rb.astype(f32)
        * (
            (c_sc * delta_hat_term.astype(f32) - h_gate * delta_hat_prod.astype(f32)) * inv_sc
            - kl_term
        )
    )
    rb_c = lax.stop_gradient(jnp.where(rv & jnp.isfinite(raw_c), raw_c, z0))

    dz_ok = rv & lax.stop_gradient(jnp.isfinite(z_th))
    dz, dz_max = jnp.where(dz_ok, z_th - z_0, z0), f32(cfg.rb_delta_z_max)
    loss_row = jnp.where(dz_ok, -jnp.minimum(rb_c * dz, rb_c * jnp.clip(dz, -dz_max, dz_max)), z0)
    loss_mean = jnp.sum(loss_row) / jnp.maximum(jnp.sum(act.astype(f32)), f32(1.0))
    tr_clip = dz_ok & (((rb_c > z0) & (dz > dz_max)) | ((rb_c < z0) & (dz < -dz_max)))
    return RBGateSurrogateOut(loss_row, loss_mean, rb_c, k_gate, h_gate, dz, tr_clip)
