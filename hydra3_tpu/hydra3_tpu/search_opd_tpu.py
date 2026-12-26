"""Phase 4C Design-C Mega-Batched TPU Search & K=1 Online OPD Engine.

Plugs into the 14m Dual-512 Pallas forward API (`forward_model`, `RolloutInferParams`,
`PUBLIC_WIRE_WIDTH=128`, `PRIV_EXTRA_COLS=16`):
- Strictly public VoI trigger (`compute_hard_turn_mask`) & Tier-1 escalation gate
  (`select_stage2_escalation`) with 0% hidden-state selection bias.
- Shared-public broadcast Stage-1 PrivQ forward (`make_stage1_privq_broadcast_fn`),
  running Event-GRU once on `G = B_wave // K` roots.
- 12-step bisection Kish-ESS Bayes weights (`compute_ess_bayes_weights`), Rao-Blackwellized
  CV, Action-Specific Gumbel Completed-Q, Theorem-G4 Jensen Gap, Obscuro Soft Margin
  Purification, Dual-KL God Equation (`CertBottom`/`CertTop` hard masks), and KataGo `w_surp`.
- Full-support 32-action analytical asymmetric clipped `0.85 SRKL(0.10) + 0.15 SKL(0.10)`
  OPD loss (`opd_skew_kl_loss`) & holdout override calibration slope canary.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
from jax import lax

from .config import PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, SEQ_LEN, V72ModelConfig
from .eval_tpu import _EVENT_GRU_KEYS, EvalInferParams, eval_infer_params_to_dict
from .model import ParamsDict, event_gru_forward, forward_model

RolloutInferParams = EvalInferParams

MAX_ACTIONS_BK, _NEG_INF_MASK = 32, -1.0e30
# Descriptor columns & native action kinds (mahcu/include/mahcu/token_wire.hpp:73-100)
DESC_COL_ACTION_ID, DESC_COL_KIND = 0, 1
DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED = 3, 4
DESC_COL_DRAWN_DISCARD, DESC_COL_DECLARE_RIICHI = 5, 6
KIND_PASS, KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD = 0, 1, 2, 3
KIND_CHI, KIND_PON, KIND_DAIMINKAN, KIND_ANKAN, KIND_KAKAN = 4, 5, 6, 7, 8
KIND_RON, KIND_TSUMO = 9, 10
# Public wire indices (mahcu/include/mahcu/token_wire_v72.hpp:1295,1491-1607)
TOK_HERO_SEAT_ROW, TOK_OPP_SEAT_SLICE = 34, slice(35, 38)
TOK_SEAT_COL_RIICHI, TOK_MATCH_ROW = 94, 38
TOK_MATCH_COL_ROUND_SOUTH, TOK_MATCH_COL_ROUND_WEST = 1, 2
TOK_MATCH_COL_ROUND_IDX2, TOK_MATCH_COL_ROUND_IDX3 = 5, 6
TOK_MATCH_COL_LIVE_WALL = 15
TOK_MATCH_COL_LIVE_WALL_LT4, TOK_MATCH_COL_IS_HAITEI = 16, 17
TOK_MATCH_COL_WEST_CONT, TOK_MATCH_COL_MAX_OPP_MELDS, TOK_MATCH_COL_OPP_RIICHI_ANY = 97, 100, 102
TOK_MATCH_COL_OORASU, TOK_MATCH_COL_SOUTH_PLUS = 107, 108
TOK_MATCH_COL_CERT_BOTTOM, TOK_MATCH_COL_CERT_TOP = 114, 115
TOK_MATCH_COL_STILL_4TH_ENDS = 116


class _CachedEventGruOp:
    """Typed callable wrapper for cached broadcast Event-GRU outputs with `retro_event_pool` tag."""

    __slots__ = ("_out", "padded_40", "retro_event_pool")

    def __init__(
        self,
        out: jax.Array,
        *,
        retro_event_pool: bool,
        padded_40: Any = None,
    ) -> None:
        self._out = out
        self.retro_event_pool = bool(retro_event_pool)
        if padded_40 is not None:
            self.padded_40 = padded_40

    def __call__(self, *_args: Any) -> jax.Array:
        return self._out


def _tokens_to_f32(tok: jax.Array) -> jax.Array:
    """Convert uint16-bitcast BF16, BF16, or FP32 token tensor to FP32."""
    if tok.dtype == jnp.uint16:
        return lax.bitcast_convert_type(tok, jnp.bfloat16).astype(jnp.float32)
    return tok.astype(jnp.float32)


def _valid_mask(legal_counts: jax.Array, k_max: int = MAX_ACTIONS_BK) -> jax.Array:
    """Boolean `[..., K]` mask for valid legal action slots `< legal_counts`."""
    return jnp.arange(k_max, dtype=jnp.int32) < legal_counts.astype(jnp.int32)[..., None]


def _masked_log_softmax_probs(
    logits: jax.Array, valid_mask: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """NaN-safe masked log-softmax and probs over axis -1 (0.0 prob, -1e30 logp on invalid)."""
    lg = logits.astype(jnp.float32)
    masked = jnp.where(valid_mask, lg, _NEG_INF_MASK)
    mx = jnp.max(masked, axis=-1, keepdims=True)
    ex = jnp.where(valid_mask, jnp.exp(jnp.maximum(masked - mx, -80.0)), 0.0)
    se = jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), 1.0e-30)
    ok = valid_mask & jnp.any(valid_mask, axis=-1, keepdims=True)
    return jnp.where(ok, lg - (mx + jnp.log(se)), _NEG_INF_MASK), jnp.where(ok, ex / se, 0.0)


class PublicTurnFlags(NamedTuple):
    """Strictly public turn-regime flags extracted from `desc_bk` and `tok_pub_128`."""

    is_riichi_node: jax.Array
    is_oorasu: jax.Array
    is_opp_riichi: jax.Array
    has_meld_call: jax.Array
    cert_bottom_mask: jax.Array
    cert_top_mask: jax.Array


def extract_public_turn_flags(
    desc_bk: jax.Array, legal_counts: jax.Array, tok_pub_128: jax.Array
) -> PublicTurnFlags:
    """Extract strictly public flags from `desc_bk [B, 32, 16]` and `tok_pub_128 [B, 39, 128]`."""
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, desc_bk.shape[-2])
    tok_f = _tokens_to_f32(tok_pub_128)[:, :, :PUBLIC_WIRE_WIDTH]
    kind = desc_bk[:, :, DESC_COL_KIND].astype(jnp.int32)
    decl_rii = desc_bk[:, :, DESC_COL_DECLARE_RIICHI].astype(jnp.int32)

    is_rii = (lc >= 2) & jnp.any(valid & ((kind == KIND_RIICHI_DISCARD) | (decl_rii > 0)), axis=-1)
    has_meld = (lc >= 2) & jnp.any(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), axis=-1)
    is_opp_rii = (tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] > 0.5) | jnp.any(
        tok_f[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI] > 0.5, axis=-1
    )
    is_oorasu = (tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] > 0.5) | (
        tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_WEST_CONT] > 0.5
    )
    # RC-7 unified ura-certified CertBottom: Tsumo uses col 114 (exact combinatorial ura DP +
    # live_wall > 0); Ron uses col 116 strictly when non-Riichi (0 ura reachable) & non-Haitei.
    # NEVER suppress Riichi Ron on pre-ura col 116 alone!
    is_cb_tsumo = tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] > 0.5
    hero_riichi = tok_f[:, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI] > 0.5
    is_haitei_end = tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] > 0.5
    is_cb_ron = (
        (tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] > 0.5)
        & (~hero_riichi)
        & (~is_haitei_end)
    )
    cb_mask = (
        valid
        & (lc[:, None] >= 2)
        & (
            ((kind == KIND_TSUMO) & is_cb_tsumo[:, None])
            | ((kind == KIND_RON) & is_cb_ron[:, None])
        )
    )
    is_ct = tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_TOP] > 0.5
    ct_mask = valid & ((kind == KIND_RON) | (kind == KIND_TSUMO)) & is_ct[:, None]
    return PublicTurnFlags(is_rii, is_oorasu, is_opp_rii, has_meld, cb_mask, ct_mask)


def _same_tile_discard_twin_mask(
    desc_bk: jax.Array, ref_idx: jax.Array, valid: jax.Array
) -> jax.Array:
    """Boolean `[B, K]` mask of legal `(DISCARD <-> TSUMOGIRI)` or Fused-Riichi twins matching `ref_idx`'s tile."""
    rows = jnp.arange(desc_bk.shape[0], dtype=jnp.int32)
    kind = desc_bk[:, :, DESC_COL_KIND].astype(jnp.int32)
    face = desc_bk[:, :, DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    red = desc_bk[:, :, DESC_COL_PRIMARY_RED].astype(jnp.int32)
    from_draw = desc_bk[:, :, DESC_COL_DRAWN_DISCARD].astype(jnp.int32)
    k_ref = kind[rows, ref_idx][:, None]
    f_ref = face[rows, ref_idx][:, None]
    r_ref = red[rows, ref_idx][:, None]
    fd_ref = from_draw[rows, ref_idx][:, None]
    opp_discard_kind = ((kind == KIND_DISCARD) & (k_ref == KIND_TSUMOGIRI)) | (
        (kind == KIND_TSUMOGIRI) & (k_ref == KIND_DISCARD)
    )
    opp_riichi_twin = (
        (kind == KIND_RIICHI_DISCARD)
        & (k_ref == KIND_RIICHI_DISCARD)
        & (((from_draw == 0) & (fd_ref == 1)) | ((from_draw == 1) & (fd_ref == 0)))
    )
    return (
        valid
        & (opp_discard_kind | opp_riichi_twin)
        & (face == f_ref)
        & (red == r_ref)
        & (face >= 0)
    )


def _weighted_pair_var(
    d_gk: jax.Array, w_gk: jax.Array, sum_w2: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Compute weighted mean and Kish-Bessel variance of `E_w[d]` over axis 1."""
    mu = jnp.einsum("gk,gk->g", w_gk, d_gk)
    var_pop = jnp.einsum("gk,gk->g", w_gk, (d_gk - mu[:, None]) ** 2)
    bessel = jnp.where(sum_w2 < 1.0 - 1.0e-5, 1.0 / jnp.maximum(1.0 - sum_w2, 1.0e-5), 1.0)
    return mu, jnp.maximum(var_pop * bessel * sum_w2, 0.0)


def compute_hard_turn_mask(
    actor_logits: jax.Array,
    legal_counts: jax.Array,
    desc_bk: jax.Array,
    tok_pub_128: jax.Array,
    margin_thr: float = 1.40,
    *,
    call_prob_lo: float = 0.05,
    call_prob_hi: float = 0.95,
    opp_riichi_pmax_thr: float = 0.96,
    high_conf_pmax_thr: float = 0.96,
    tactical_only: bool = False,
) -> jax.Array:
    """Strictly public deterministic VoI hard-turn gate `[B]` bool (0% hidden-state bias).

    Selects `lc >= 2` turns with: top-1 vs best distinct-tile margin `< margin_thr` (collapsing
    same-tile `DISCARD <-> TSUMOGIRI` twins with identical `(primary_face, primary_red)`),
    Riichi/Dama decision (`p_top1_eff < high_conf_pmax_thr`), contested Call/Pass (`p_call` in
    `[0.05, 0.95]`), opponent Riichi (`p_top1_eff < opp_riichi_pmax_thr`), South-4/West Oorasu
    (`p_top1_eff < high_conf_pmax_thr`), or unconditional `cert_bottom_mask`. When
    `tactical_only=True`, restricts selection strictly to high-leverage tactical regimes
    (Opp-Riichi, 2+ opponent open melds, Riichi/Dama, contested calls `p_call in [0.05, 0.95]`,
    South-3/South-4/West Oorasu with `p_top1_eff < high_conf_pmax_thr`, late live wall
    `lw <= 12` capped by `p_top1_eff < high_conf_pmax_thr` with exact Haitei / `lw == 0`
    exempt, or unconditional `cert_bottom_mask`), skipping routine quiet East/early-South
    discards. Physically slices `tok_pub_128[:, :, :128]`.
    """
    lc = legal_counts.astype(jnp.int32)
    k_max = actor_logits.shape[-1]
    valid = _valid_mask(lc, k_max)
    lg = actor_logits.astype(jnp.float32)
    masked = jnp.where(valid, lg, jnp.float32(_NEG_INF_MASK))
    top1_idx = jnp.argmax(masked, axis=-1).astype(jnp.int32)
    top1_val = jnp.max(masked, axis=-1)
    twin_of_top1 = _same_tile_discard_twin_mask(desc_bk, top1_idx, valid)
    is_top1 = jnp.arange(k_max, dtype=jnp.int32)[None, :] == top1_idx[:, None]
    distinct_other = valid & (~is_top1) & (~twin_of_top1)
    has_distinct = jnp.any(distinct_other, axis=-1)
    best_distinct = jnp.max(jnp.where(distinct_other, lg, jnp.float32(_NEG_INF_MASK)), axis=-1)
    close_margin = has_distinct & ((top1_val - best_distinct) < jnp.float32(margin_thr))

    _, probs = _masked_log_softmax_probs(lg, valid)
    p_top1_eff = jnp.sum(jnp.where(is_top1 | twin_of_top1, probs, 0.0), axis=-1)
    flags = extract_public_turn_flags(desc_bk, lc, tok_pub_128)
    kind = desc_bk[:, :, DESC_COL_KIND].astype(jnp.int32)
    opp_rii_hard = flags.is_opp_riichi & (p_top1_eff < opp_riichi_pmax_thr)
    not_slam_dunk = p_top1_eff < jnp.float32(high_conf_pmax_thr)
    riichi_hard = flags.is_riichi_node & not_slam_dunk
    has_cert_bottom = jnp.any(flags.cert_bottom_mask, axis=-1)
    p_call = jnp.sum(jnp.where(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), probs, 0.0), -1)
    contested_call = (
        flags.has_meld_call
        & (p_call >= jnp.float32(call_prob_lo))
        & (p_call <= jnp.float32(call_prob_hi))
    )
    if tactical_only:
        tok_f = _tokens_to_f32(tok_pub_128)[:, :, :PUBLIC_WIRE_WIDTH]
        m_row = tok_f[:, TOK_MATCH_ROW, :]
        opp_2melds_hard = (
            m_row[:, TOK_MATCH_COL_MAX_OPP_MELDS] > jnp.float32(0.375)
        ) & not_slam_dunk
        is_south_or_west = (
            (m_row[:, TOK_MATCH_COL_ROUND_SOUTH] > 0.5)
            | (m_row[:, TOK_MATCH_COL_ROUND_WEST] > 0.5)
            | (m_row[:, TOK_MATCH_COL_SOUTH_PLUS] > 0.5)
        )
        is_s34_raw = (
            flags.is_oorasu
            | (m_row[:, TOK_MATCH_COL_ROUND_WEST] > 0.5)
            | (
                is_south_or_west
                & (
                    (m_row[:, TOK_MATCH_COL_ROUND_IDX2] > 0.5)
                    | (m_row[:, TOK_MATCH_COL_ROUND_IDX3] > 0.5)
                )
            )
        )
        is_south34_oorasu = is_s34_raw & not_slam_dunk
        lw_norm = m_row[:, TOK_MATCH_COL_LIVE_WALL]
        lw_est = jnp.rint(lw_norm * jnp.float32(70.0)).astype(jnp.int32)
        is_exact_haitei = (m_row[:, TOK_MATCH_COL_IS_HAITEI] > 0.5) | (
            (m_row[:, TOK_MATCH_COL_LIVE_WALL_LT4] > 0.5) & (lw_est == 0)
        )
        is_late_wall_raw = (m_row[:, TOK_MATCH_COL_LIVE_WALL_LT4] > 0.5) | (
            (lw_norm > 0.0) & (lw_est <= 12)
        )
        is_late_wall = is_exact_haitei | (is_late_wall_raw & not_slam_dunk)
        return (lc >= 2) & (
            opp_rii_hard
            | opp_2melds_hard
            | riichi_hard
            | contested_call
            | is_south34_oorasu
            | is_late_wall
            | has_cert_bottom
        )

    oorasu_hard = flags.is_oorasu & not_slam_dunk
    return (lc >= 2) & (
        close_margin | riichi_hard | contested_call | opp_rii_hard | oorasu_hard | has_cert_bottom
    )


def select_stage2_escalation(
    actor_logits: jax.Array,
    q_bar_0: jax.Array,
    legal_counts: jax.Array,
    is_riichi_node: jax.Array,
    is_oorasu: jax.Array,
    tau: float = 0.07,
    margin_delta: float = 0.025,
    *,
    desc_bk: jax.Array | None = None,
    dedup_margin_gate: float | None = None,
    s1_disagree_z_min: float = 0.0,
    z_s1: jax.Array | None = None,
    q_priv_0: jax.Array | None = None,
    w_norm: jax.Array | None = None,
    sigma_epi: float = 0.008,
) -> jax.Array:
    """Tier-1 -> Stage-2 escalation gate `[B]` bool.

    Escalates Stage-1 disagreements with Actor (`argmax != prior_best`, ignoring same-tile
    `DISCARD <-> TSUMOGIRI` twins when `desc_bk` is provided), razor-close utility margin
    against the best distinct action (`< margin_delta`), Riichi/Dama nodes, or South-4/West Oorasu.
    When `dedup_margin_gate` is set, Riichi/Oorasu nodes additionally require a contested prior
    margin (`dedup_margin < dedup_margin_gate`) or Stage-1 disagreement. When
    `s1_disagree_z_min > 0` and either `z_s1` or `(q_priv_0, w_norm)` is provided, Stage-1
    disagreements must satisfy `z_s1 >= s1_disagree_z_min` (filtering zero-signal Stage-1 noise
    while preserving `razor_close` and contested `special_node` escalations).
    """
    lc = legal_counts.astype(jnp.int32)
    k_max = actor_logits.shape[-1]
    valid = _valid_mask(lc, k_max)
    lg = actor_logits.astype(jnp.float32)
    log_pi, _ = _masked_log_softmax_probs(lg, valid)
    masked_lg = jnp.where(valid, lg, jnp.float32(_NEG_INF_MASK))
    prior_best = jnp.argmax(masked_lg, axis=-1).astype(jnp.int32)

    s1_u = q_bar_0.astype(jnp.float32) + jnp.float32(max(float(tau), 0.0)) * log_pi
    s1_m = jnp.where(valid, s1_u, jnp.float32(_NEG_INF_MASK))
    s1_best = jnp.argmax(s1_m, axis=-1).astype(jnp.int32)
    if desc_bk is not None:
        rows = jnp.arange(actor_logits.shape[0], dtype=jnp.int32)
        twin_of_s1 = _same_tile_discard_twin_mask(desc_bk, s1_best, valid)
        is_s1 = jnp.arange(k_max, dtype=jnp.int32)[None, :] == s1_best[:, None]
        distinct_other = valid & (~is_s1) & (~twin_of_s1)
        has_distinct = jnp.any(distinct_other, axis=-1)
        s1_best_val = jnp.max(s1_m, axis=-1)
        best_distinct_u = jnp.max(
            jnp.where(distinct_other, s1_u, jnp.float32(_NEG_INF_MASK)), axis=-1
        )
        razor_close = has_distinct & ((s1_best_val - best_distinct_u) < jnp.float32(margin_delta))
        disagree = (s1_best != prior_best) & (~twin_of_s1[rows, prior_best])
        twin_of_pri = _same_tile_discard_twin_mask(desc_bk, prior_best, valid)
        is_pri = jnp.arange(k_max, dtype=jnp.int32)[None, :] == prior_best[:, None]
        pri_other = valid & (~is_pri) & (~twin_of_pri)
        pri_top1 = jnp.max(masked_lg, axis=-1)
        pri_other_max = jnp.max(jnp.where(pri_other, lg, jnp.float32(_NEG_INF_MASK)), axis=-1)
        dedup_margin = jnp.where(jnp.any(pri_other, axis=-1), pri_top1 - pri_other_max, 1.0e6)
    else:
        top2_u, _ = lax.top_k(s1_m, 2)
        razor_close = (top2_u[:, 0] - top2_u[:, 1]) < jnp.float32(margin_delta)
        disagree = s1_best != prior_best
        top2_lg, _ = lax.top_k(masked_lg, 2)
        dedup_margin = top2_lg[:, 0] - top2_lg[:, 1]

    if float(s1_disagree_z_min) > 0.0:
        z_thr = jnp.float32(s1_disagree_z_min)
        if z_s1 is not None:
            disagree = disagree & (z_s1.astype(jnp.float32) >= z_thr)
        elif q_priv_0 is not None and w_norm is not None:
            q0_f = q_priv_0.astype(jnp.float32)
            w_f = w_norm.astype(jnp.float32)
            g_sz, k1_w = int(q0_f.shape[0]), int(q0_f.shape[1])
            has_w = jnp.sum(w_f, axis=-1) > 0.5
            sum_w2 = jnp.sum(w_f * w_f, axis=-1)
            n_ess = jnp.where(has_w & (sum_w2 > 1.0e-30), 1.0 / jnp.maximum(sum_w2, 1.0e-30), 0.0)
            g_ar = jnp.arange(g_sz, dtype=jnp.int32)[:, None]
            k_ar = jnp.arange(k1_w, dtype=jnp.int32)[None, :]
            d_sp = q0_f[g_ar, k_ar, s1_best[:, None]] - q0_f[g_ar, k_ar, prior_best[:, None]]
            mu_sp, var_sp = _weighted_pair_var(d_sp, w_f, sum_w2)
            se_sp = jnp.sqrt(
                jnp.maximum(var_sp, 0.0) + jnp.float32(max(float(sigma_epi), 0.0) ** 2)
            )
            z_raw = jnp.clip(mu_sp / jnp.maximum(se_sp, 1.0e-4), -50.0, 50.0)
            z_sp = jnp.where(has_w & (lc >= 2) & (n_ess > 1.0), z_raw, 0.0)
            disagree = disagree & (z_sp >= z_thr)

    special_node = is_riichi_node.astype(jnp.bool_) | is_oorasu.astype(jnp.bool_)
    if dedup_margin_gate is not None:
        special_node = special_node & ((dedup_margin < jnp.float32(dedup_margin_gate)) | disagree)
    return (lc >= 2) & (disagree | razor_close | special_node)


def make_stage1_privq_broadcast_fn(
    privq_cfg: V72ModelConfig,
    *,
    num_worlds: int | None = None,
    kernel_ops: dict[str, Any] | None = None,
    u4: jax.Array | None = None,
) -> Callable[..., jax.Array]:
    """Build JIT Stage-1 Shared-Public Broadcast PrivQ forward returning `q_priv [G, K, 32]`.

    Runs Event-GRU ONCE on `G = B_wave // K` roots, broadcasts `[G, 40, W] -> [B_wave, 40, W]`
    and `[G, 39, 128] -> [B_wave, 39, 128]`, and calls `forward_model` (`return_dense_bk=True`,
    `skip_value_head=True`, `skip_belief_heads=True`).
    """
    if not privq_cfg.is_priv_qcritic:
        raise ValueError("make_stage1_privq_broadcast_fn requires privq_cfg.is_priv_qcritic=True")
    ops_base = dict(kernel_ops or {})
    u4_const = jnp.asarray(u4, dtype=jnp.float32) if u4 is not None else None

    @jax.jit
    def _stage1_privq_broadcast(
        privq_params: RolloutInferParams | ParamsDict,
        tok_pub_g: jax.Array,
        events_u32_g: jax.Array,
        event_lens_g: jax.Array,
        desc_bk_g: jax.Array,
        legal_counts_g: jax.Array,
        priv_extra_wave: jax.Array,
    ) -> jax.Array:
        p_dict = (
            eval_infer_params_to_dict(privq_params)
            if isinstance(privq_params, EvalInferParams)
            else privq_params
        )
        g_roots, seq_len, pub_w = tok_pub_g.shape
        if seq_len != SEQ_LEN or pub_w < PUBLIC_WIRE_WIDTH:
            raise ValueError(f"Expected tok_pub_g [G, 39, >=128], got {tok_pub_g.shape}")
        if priv_extra_wave.ndim == 4:
            if priv_extra_wave.shape[0] != g_roots:
                raise ValueError(f"priv_extra G={priv_extra_wave.shape[0]} != G={g_roots}")
            k_worlds = int(priv_extra_wave.shape[1])
            priv_flat = priv_extra_wave.reshape(g_roots * k_worlds, SEQ_LEN, PRIV_EXTRA_COLS)
        else:
            b_wave = int(priv_extra_wave.shape[0])
            if b_wave % g_roots != 0:
                raise ValueError(f"B_wave={b_wave} must be divisible by G={g_roots}")
            k_worlds, priv_flat = b_wave // g_roots, priv_extra_wave
        if (num_worlds is not None and k_worlds != int(num_worlds)) or priv_flat.shape[1:] != (
            SEQ_LEN,
            PRIV_EXTRA_COLS,
        ):
            raise ValueError(f"Invalid priv_extra shape={priv_flat.shape} for K={num_worlds}")

        ops_bcast = dict(ops_base)
        ev_pass, el_pass = None, None
        if privq_cfg.enable_event_gru:
            eg_args = (events_u32_g, event_lens_g) + tuple(p_dict[k] for k in _EVENT_GRU_KEYS)
            want_retro = bool(privq_cfg.retro_event_pool)
            eg_f = ops_base.get("event_gru_fused")
            eg_f_eff = (
                eg_f.retro if (want_retro and eg_f is not None and hasattr(eg_f, "retro")) else eg_f
            )
            eg_op_40: Any = None
            if "event_gru_fused_40" in ops_base:
                cand_40 = ops_base["event_gru_fused_40"]
                if bool(getattr(cand_40, "retro_event_pool", False)) == want_retro:
                    eg_op_40 = cand_40
                elif want_retro and hasattr(cand_40, "retro"):
                    cand_r = cand_40.retro
                    if bool(getattr(cand_r, "retro_event_pool", False)) == want_retro:
                        eg_op_40 = cand_r
            if (
                eg_op_40 is None
                and eg_f_eff is not None
                and bool(getattr(eg_f_eff, "retro_event_pool", False)) == want_retro
                and hasattr(eg_f_eff, "padded_40")
            ):
                eg_op_40 = eg_f_eff.padded_40
            if eg_op_40 is not None:
                eg_g_40 = eg_op_40(*eg_args)[:g_roots]
            else:
                eg_f_fwd = (
                    eg_f_eff
                    if (
                        eg_f_eff is not None
                        and bool(getattr(eg_f_eff, "retro_event_pool", False)) == want_retro
                    )
                    else None
                )
                eg_g_39 = event_gru_forward(
                    p_dict,
                    events_u32_g,
                    event_lens_g,
                    custom_gru_fn=ops_base.get("event_gru_recurrence"),
                    custom_gru_tb_fn=ops_base.get("event_gru_tb"),
                    custom_gru_fused_fn=eg_f_fwd,
                    retro_event_pool=want_retro,
                )
                z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
            eg_wave_40 = jnp.repeat(eg_g_40, k_worlds, axis=0)
            eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
            bcast_40 = _CachedEventGruOp(eg_wave_40, retro_event_pool=want_retro)
            bcast_39 = _CachedEventGruOp(
                eg_wave_39, retro_event_pool=want_retro, padded_40=bcast_40
            )
            ops_bcast["event_gru_fused_40"] = bcast_40
            ops_bcast["event_gru_fused"] = bcast_39
            ev_pass, el_pass = events_u32_g, event_lens_g

        out = forward_model(
            p_dict,
            privq_cfg,
            jnp.repeat(tok_pub_g[:, :, :PUBLIC_WIRE_WIDTH], k_worlds, axis=0),
            tokens_priv_extra_bf16=priv_flat,
            events_u32=ev_pass,
            event_lens=el_pass,
            desc_bk=jnp.repeat(desc_bk_g, k_worlds, axis=0),
            legal_counts=jnp.repeat(legal_counts_g, k_worlds, axis=0),
            return_dense_bk=True,
            u4=u4_const,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=ops_bcast,
        )
        assert out.action_logits is not None
        return out.action_logits.astype(jnp.float32).reshape(g_roots, k_worlds, MAX_ACTIONS_BK)

    return _stage1_privq_broadcast


def compute_ess_bayes_weights(
    log_lik_delta: jax.Array,
    world_valid: jax.Array,
    target_ess_ratio: float = 0.45,
    *,
    bypass_ess_temper: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact 12-step bisection for `beta*` in `[0, 1]` over valid worlds only (zero resampling).

    When `bypass_ess_temper=True` (or `target_ess_ratio <= 0.0`), normalizes `log_lik_delta`
    directly at `beta = 1.0` over valid worlds without power-law ESS re-tempering (preserving
    exact Horvitz-Thompson weights `w_j = p_j / pi_j` from Unique-PPS InfoNCE).

    Returns `(w_norm [G, K], ess_ratio [G], valid_frac [G])`.
    """
    ll = log_lik_delta.astype(jnp.float32)
    valid = (world_valid > 0) & jnp.isfinite(ll)
    n_valid = jnp.sum(valid.astype(jnp.float32), axis=-1)
    valid_frac = n_valid / max(float(ll.shape[-1]), 1.0)
    has_valid = n_valid > 0.0

    lmax = jnp.max(jnp.where(valid, ll, jnp.float32(_NEG_INF_MASK)), axis=-1, keepdims=True)
    delta = jnp.where(valid, ll - lmax, 0.0)

    def _eval_ess(beta_col: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        ex = jnp.where(valid, jnp.exp(jnp.maximum(-80.0, beta_col * delta)), 0.0)
        se, se2 = jnp.sum(ex, axis=-1), jnp.sum(ex * ex, axis=-1)
        ess = jnp.where(se2 > 1.0e-30, (se * se) / jnp.maximum(se2, 1.0e-30), n_valid)
        return jnp.where(has_valid, ess / jnp.maximum(n_valid, 1.0), 0.0), ex, se

    ones_g = jnp.ones_like(n_valid)
    ess_1, e_1, se_1 = _eval_ess(ones_g[..., None])
    if bool(bypass_ess_temper) or float(target_ess_ratio) <= 0.0:
        ess_ratio, e_star, se_star = ess_1, e_1, se_1
    else:
        floor_r = jnp.float32(min(max(float(target_ess_ratio), 1.0e-4), 1.0))
        lo, hi = jnp.zeros_like(n_valid), ones_g
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            ok = _eval_ess(mid[..., None])[0] >= floor_r
            lo, hi = jnp.where(ok, mid, lo), jnp.where(ok, hi, mid)

        beta_star = jnp.where(has_valid, jnp.where(ess_1 >= floor_r, ones_g, lo), 0.0)
        ess_ratio, e_star, se_star = _eval_ess(beta_star[..., None])
    w_norm = jnp.where(
        valid & has_valid[..., None], e_star / jnp.maximum(se_star[..., None], 1.0e-30), 0.0
    )
    return w_norm, ess_ratio, valid_frac


class PurifiedSearchTarget(NamedTuple):
    """Output bundle of Design-C search reduction, Obscuro purification, and God Equation."""

    sigma_star: jax.Array
    q_completed: jax.Array
    q_bar_0: jax.Array
    v_god: jax.Array
    v_clairvoyant: jax.Array
    delta_jensen: jax.Array
    z_crn: jax.Array
    gamma_purif: jax.Array
    w_surp: jax.Array
    best_idx: jax.Array
    override_mask: jax.Array
    guard_rejected: jax.Array
    dq_gain: jax.Array


def _soft_value_star(
    q_vals: jax.Array, prior_mix: jax.Array, act_ok: jax.Array, tb_bc: jax.Array
) -> jax.Array:
    """Exact Dual-KL variational value `V_{tau,beta}^*(Q) = tb * logsumexp(prior_mix + Q / tb)`."""
    sc = jnp.where(act_ok, prior_mix + q_vals / tb_bc, jnp.float32(_NEG_INF_MASK))
    mx = jnp.max(sc, axis=-1, keepdims=True)
    se = jnp.sum(jnp.where(act_ok, jnp.exp(jnp.maximum(sc - mx, -80.0)), 0.0), axis=-1)
    return jnp.where(
        jnp.any(act_ok, axis=-1),
        tb_bc[..., 0] * (mx[..., 0] + jnp.log(jnp.maximum(se, 1.0e-30))),
        0.0,
    )


def _pairwise_discard_twins(
    desc_bk: jax.Array, act_ok: jax.Array, lg: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return `(is_twin_ij [G, K, K], is_dup_twin [G, K])` collapsing `(DISCARD, TSUMOGIRI)` and Fused-Riichi twins."""
    k_max = int(act_ok.shape[-1])
    kind = desc_bk[:, :, DESC_COL_KIND].astype(jnp.int32)
    face = desc_bk[:, :, DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    red = desc_bk[:, :, DESC_COL_PRIMARY_RED].astype(jnp.int32)
    from_draw = desc_bk[:, :, DESC_COL_DRAWN_DISCARD].astype(jnp.int32)
    opp_kind = ((kind[:, :, None] == KIND_DISCARD) & (kind[:, None, :] == KIND_TSUMOGIRI)) | (
        (kind[:, :, None] == KIND_TSUMOGIRI) & (kind[:, None, :] == KIND_DISCARD)
    )
    opp_riichi_twin = (
        (kind[:, :, None] == KIND_RIICHI_DISCARD)
        & (kind[:, None, :] == KIND_RIICHI_DISCARD)
        & (
            ((from_draw[:, :, None] == 0) & (from_draw[:, None, :] == 1))
            | ((from_draw[:, :, None] == 1) & (from_draw[:, None, :] == 0))
        )
    )
    same_tile = (
        (face[:, :, None] >= 0)
        & (face[:, :, None] == face[:, None, :])
        & (red[:, :, None] == red[:, None, :])
    )
    is_twin_ij = act_ok[:, :, None] & act_ok[:, None, :] & (opp_kind | opp_riichi_twin) & same_tile
    idx_k = jnp.arange(k_max, dtype=jnp.int32)
    other_beats = (lg[:, None, :] > lg[:, :, None]) | (
        (lg[:, None, :] == lg[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None])
    )
    is_dup_twin = jnp.any(is_twin_ij & other_beats, axis=-1)
    return is_twin_ij, is_dup_twin


def _merge_twin_logits(
    logits: jax.Array,
    is_twin_ij: jax.Array,
    act_canon: jax.Array,
    is_dup_twin: jax.Array,
) -> jax.Array:
    """Merge each dropped `(DISCARD, TSUMOGIRI)` twin's logit mass onto its surviving slot."""
    dup_match = is_twin_ij & act_canon[:, :, None] & is_dup_twin[:, None, :]
    has_dup = jnp.any(dup_match, axis=-1)
    dup_idx = jnp.argmax(dup_match.astype(jnp.int32), axis=-1)
    dup_lg = jnp.take_along_axis(logits, dup_idx, axis=-1)
    safe_dup = jnp.where(has_dup, dup_lg, jnp.float32(_NEG_INF_MASK))
    return jnp.where(has_dup, jnp.logaddexp(logits, safe_dup), logits)


def compute_purified_search_target(
    actor_logits: jax.Array,
    legal_counts: jax.Array,
    q_priv_0: jax.Array | None,
    w_norm: jax.Array,
    ess_ratio: jax.Array,
    valid_frac: jax.Array,
    *,
    shortlist_mask: jax.Array | None = None,
    u_leaf: jax.Array | None = None,
    q_1ply: jax.Array | None = None,
    eq_logits: jax.Array | None = None,
    cert_bottom_mask: jax.Array | None = None,
    cert_top_mask: jax.Array | None = None,
    desc_bk: jax.Array | None = None,
    leaf_latched: jax.Array | None = None,
    w_norm_s2: jax.Array | None = None,
    dealin_probs_bk: jax.Array | None = None,
    hero_top2_south: jax.Array | None = None,
    is_sashikomi: jax.Array | None = None,
    tau_opd: float | jax.Array = 0.10,
    beta_eq: float = 0.02,
    c_q: float = 0.45,
    valid_min_frac: float = 0.50,
    ess_min_ratio: float = 0.25,
    jensen_thresh: float = 0.15,
    jensen_scale: float = 0.20,
    welch_z0: float = 1.50,
    sigma_epi: float = 0.015,
    surp_floor: float = 0.25,
    surp_cap: float = 3.0,
    stage2_rollout_blend: float = 1.0,
    mfmc_gamma_min: float = 0.60,
    mfmc_gamma_max: float = 0.90,
    allow_self_eq: bool = False,
    enable_safety_guard: bool = True,
    use_safety_guard: bool = True,
    use_split_half_guard: bool = True,
    guard_z_min: float = 1.50,
    guard_min_pi: float = 0.08,
    guard_exempt_min_pi: float = 0.01,
    di_drop_exempt_delta: float = 0.04,
    guard_kan_min_pi: float = 0.30,
    guard_kan_z_min: float = 2.0,
    guard_blueprint_veto_pi: float = 0.85,
    guard_blueprint_veto_z: float = 2.20,
    di_guard_delta: float = 0.015,
    di_guard_z_min: float = 2.00,
    sparta_ev_mode: bool = False,
    sparta_dq_min: float = 0.015,
    sparta_dq_min_tactical: float = 0.010,
    sparta_z_min: float = 0.0,
    sparta_risky_di_dq_min: float = 0.0,
    sparta_risky_di_z_min: float = 0.0,
    is_tactical_high: jax.Array | None = None,
    skip_stage1_privq: bool = False,
) -> PurifiedSearchTarget:
    """Compute MFMC CV + Completed-Q + Theorem-G4 Jensen + Epistemic Obscuro + God Eq target.

    Enforces:
    - Fail-fast `ValueError` when `beta_eq > 0` and `eq_logits is None` (unless `allow_self_eq`).
    - Exact same-tile `(DISCARD, TSUMOGIRI)` canonical twin mass conservation via
      `jnp.logaddexp(lg[keep], lg[drop])` before canonical softmax (eliminating `-ln(2)` twin
      shrinkage and non-twin probability inflation while pinning `prior_best == argmax(lg, act_ok)`
      and preserving exact `sigma_star == pi` and `best_idx == prior_best` at `Q == 0`).
    - True nested CRN `K_1 > K_2` MFMC CV with interleaved even/odd split-half shrunk `gamma`
      (and clean CV skip when `mfmc_gamma_max <= 0` or `skip_stage1_privq=True`).
    - Shift-invariant Gumbel Completed-Q (`q_unr = v_s_bar`) whenever Stage-1 `PrivQ` is skipped
      or zeroed, guaranteeing `q_center(a not in S) == 0` and `delta_jensen >= 0`.
    - Epistemic-floored `se_eff = sqrt(se_d^2 + sigma_epi^2)` and override safety guard that
      reverts `sigma_star` to `pi` and zeroes `w_surp` on guard-rejected overrides (`OPD-P0-1`).
    """
    if float(beta_eq) > 0.0 and eq_logits is None and not allow_self_eq:
        raise ValueError(
            "compute_purified_search_target: beta_eq > 0 requires explicit eq_logits "
            "(eq_logits=None silently collapses prior_mix === log_pi). Pass equilibrium anchor "
            "logits, set beta_eq=0.0, or explicitly opt in via allow_self_eq=True."
        )

    q0_absent_static = (q_priv_0 is None) or bool(skip_stage1_privq)
    if q_priv_0 is None:
        if u_leaf is None:
            raise ValueError(
                "compute_purified_search_target: q_priv_0 and u_leaf cannot both be None"
            )
        q0_f = jnp.zeros_like(u_leaf, dtype=jnp.float32)
    else:
        q0_f = q_priv_0.astype(jnp.float32)
    g_sz, k1_worlds, k_max = q0_f.shape
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, k_max)
    lg = actor_logits.astype(jnp.float32)
    eq_f = lg if eq_logits is None else eq_logits.astype(jnp.float32)
    w_f = w_norm.astype(jnp.float32)

    if cert_bottom_mask is not None:
        raw_cb = cert_bottom_mask.astype(jnp.bool_) & valid & (lc[:, None] >= 2)
        suppress_cb = raw_cb & jnp.any(valid & (~raw_cb), axis=-1, keepdims=True)
    else:
        suppress_cb = jnp.zeros((g_sz, k_max), dtype=jnp.bool_)
    act_ok = valid & (~suppress_cb)

    log_pi, pi = _masked_log_softmax_probs(lg, act_ok)
    # Pin prior_best strictly to true 0-ply argmax BEFORE twin mass merging so Q == 0 / c_q == 0
    # can NEVER flip prior_best even if a merged twin pair's summed mass exceeds top-1.
    prior_best = jnp.argmax(jnp.where(act_ok, lg, jnp.float32(_NEG_INF_MASK)), axis=-1).astype(
        jnp.int32
    )

    if desc_bk is not None:
        is_twin_ij, is_dup_twin = _pairwise_discard_twins(desc_bk, act_ok, lg)
        act_canon = act_ok & (~is_dup_twin)
        lg_merged = _merge_twin_logits(lg, is_twin_ij, act_canon, is_dup_twin)
        log_pi_c, pi_canon = _masked_log_softmax_probs(lg_merged, act_canon)
        if eq_logits is not None:
            eq_merged = _merge_twin_logits(eq_f, is_twin_ij, act_canon, is_dup_twin)
            log_eq_c, _ = _masked_log_softmax_probs(eq_merged, act_canon)
        else:
            log_eq_c = log_pi_c
    else:
        is_twin_ij = None
        is_dup_twin = None
        act_canon = act_ok
        log_pi_c, pi_canon = log_pi, pi
        log_eq_c, _ = (
            _masked_log_softmax_probs(eq_f, act_canon)
            if eq_logits is not None
            else (log_pi_c, pi_canon)
        )

    # 1. Stage-1 belief-averaged PrivQ & Nested CRN MFMC Control Variate on shortlist S
    q_bar_0 = jnp.where(valid, jnp.einsum("gk,gka->ga", w_f, q0_f), 0.0)
    has_worlds_s1 = jnp.sum(w_f, axis=-1) > 0.5
    sum_w2_s1 = jnp.sum(w_f * w_f, axis=-1)

    use_mfmc_s1_var = False
    gamma_mfmc_ga = jnp.ones((g_sz, k_max), dtype=jnp.float32)

    if u_leaf is not None:
        u_leaf_f = u_leaf.astype(jnp.float32)
        k2_worlds = int(u_leaf_f.shape[1])
        if k2_worlds > k1_worlds:
            raise ValueError(f"u_leaf K_2={k2_worlds} exceeds q_priv_0 K_1={k1_worlds}")
        if w_norm_s2 is not None:
            w_s2 = w_norm_s2.astype(jnp.float32)
        elif k2_worlds == k1_worlds:
            w_s2 = w_f
        else:
            w_sub = w_f[:, :k2_worlds]
            ws = jnp.sum(w_sub, axis=-1, keepdims=True)
            w_s2 = jnp.where(ws > 1.0e-30, w_sub / jnp.maximum(ws, 1.0e-30), 0.0)
        has_worlds = jnp.sum(w_s2, axis=-1) > 0.5
        sum_w2 = jnp.sum(w_s2 * w_s2, axis=-1)
        n_ess = jnp.where(has_worlds & (sum_w2 > 1.0e-30), 1.0 / jnp.maximum(sum_w2, 1.0e-30), 0.0)

        in_s = valid if shortlist_mask is None else (shortlist_mask.astype(jnp.bool_) & valid)
        q0_s2 = q0_f[:, :k2_worlds, :]
        q0_absent_g = (
            jnp.ones((g_sz,), dtype=jnp.bool_)
            if q0_absent_static
            else (
                jnp.max(jnp.abs(jnp.where(valid[:, None, :], q0_f, 0.0)), axis=(1, 2))
                <= jnp.float32(1.0e-12)
            )
        )
        q_base = q0_s2 if q_1ply is None else q_1ply.astype(jnp.float32)
        alpha_blend = min(max(float(stage2_rollout_blend), 0.0), 1.0)
        if alpha_blend < 1.0 and not q0_absent_static:
            a_f = jnp.float32(alpha_blend)
            u_blended = (jnp.float32(1.0) - a_f) * q_base + a_f * u_leaf_f
            if leaf_latched is not None:
                u_leaf_eff = jnp.where(leaf_latched.astype(jnp.bool_), u_leaf_f, u_blended)
            else:
                u_leaf_eff = u_blended
        else:
            u_leaf_eff = u_leaf_f

        is_nested_mfmc = (k1_worlds > k2_worlds) or (q_1ply is not None)
        g_hi_py = 0.0 if q0_absent_static else min(max(float(mfmc_gamma_max), 0.0), 1.0)
        g_lo_py = min(max(float(mfmc_gamma_min), 0.0), g_hi_py)
        g_lo = jnp.float32(g_lo_py)
        g_hi = jnp.float32(g_hi_py)
        g_mid = jnp.float32(0.5) * (g_lo + g_hi)
        if g_hi_py <= 0.0:
            gamma_mfmc_ga = jnp.zeros((g_sz, k_max), dtype=jnp.float32)
            q_w_cv = u_leaf_eff
            q_cv = jnp.einsum("gk,gka->ga", w_s2, u_leaf_eff)
        elif is_nested_mfmc:
            use_mfmc_s1_var = k1_worlds > k2_worlds
            if k2_worlds >= 4:
                k_ar2 = jnp.arange(k2_worlds, dtype=jnp.int32)
                k_valid2 = w_s2 > 0.0
                m0 = (((k_ar2 & 1) == 0)[None, :] & k_valid2).astype(jnp.float32)
                m1 = (((k_ar2 & 1) == 1)[None, :] & k_valid2).astype(jnp.float32)

                def _split_gamma(h_mask: jax.Array) -> jax.Array:
                    wh = w_s2 * h_mask
                    wh_s = jnp.sum(wh, axis=-1, keepdims=True)
                    wn = jnp.where(wh_s > 1.0e-30, wh / jnp.maximum(wh_s, 1.0e-30), 0.0)
                    mu_u = jnp.einsum("gk,gka->ga", wn, u_leaf_eff)
                    mu_q = jnp.einsum("gk,gka->ga", wn, q_base)
                    du = u_leaf_eff - mu_u[:, None, :]
                    dq = q_base - mu_q[:, None, :]
                    cov_uq = jnp.einsum("gk,gka->ga", wn, du * dq)
                    var_q = jnp.einsum("gk,gka->ga", wn, dq * dq)
                    raw_g = jnp.where(
                        (wh_s > 1.0e-12) & (var_q > 1.0e-6),
                        cov_uq / jnp.maximum(var_q, 1.0e-6),
                        g_mid,
                    )
                    return jnp.clip(raw_g, g_lo, g_hi)

                g_for_h0 = _split_gamma(m1)
                g_for_h1 = _split_gamma(m0)
                gamma_gka = jnp.where(
                    ((k_ar2 & 1) == 0)[None, :, None], g_for_h0[:, None, :], g_for_h1[:, None, :]
                )
            else:
                gamma_gka = jnp.full((g_sz, k2_worlds, k_max), g_mid, dtype=jnp.float32)
            gamma_mfmc_ga = jnp.einsum("gk,gka->ga", w_s2, gamma_gka)
            q_w_cv = u_leaf_eff + gamma_gka * (q_bar_0[:, None, :] - q_base)
            q_cv = jnp.einsum("gk,gka->ga", w_s2, q_w_cv)
        else:
            cv_diff = u_leaf_eff - q_base
            q_cv = q_bar_0 + jnp.einsum("gk,gka->ga", w_s2, cv_diff)
            q_w_cv = q0_s2 + cv_diff

        # 2. Shift-Invariant Gumbel Completed-Q (v_s_bar when Stage-1 q0 is absent/zeroed,
        #    otherwise q_bar_0 + delta_anchor capped by v_mix).
        pi_s_r = jnp.where(in_s, pi_canon, 0.0)
        pi_s_z = jnp.sum(pi_s_r, axis=-1, keepdims=True)
        n_s = jnp.maximum(jnp.sum(in_s.astype(jnp.float32), axis=-1, keepdims=True), 1.0)
        pi_s_norm = jnp.where(pi_s_z > 1.0e-12, pi_s_r / jnp.maximum(pi_s_z, 1.0e-30), 1.0 / n_s)
        pi_s = jnp.where(in_s, pi_s_norm, 0.0)
        v_s_bar = jnp.sum(pi_s * q_cv, axis=-1)
        d_anc = jnp.sum(pi_s * (q_cv - q_bar_0), axis=-1)
        v_num = jnp.sum(pi_canon * q_bar_0, axis=-1) + n_ess * v_s_bar
        v_mix = v_num / (1.0 + n_ess)
        q_unr_s1 = jnp.minimum(q_bar_0 + d_anc[:, None], v_mix[:, None])
        q_unr = jnp.where(q0_absent_g[:, None], v_s_bar[:, None], q_unr_s1)
        has_s = jnp.any(in_s, axis=-1, keepdims=True)
        q_completed = jnp.where(valid, jnp.where(has_s, jnp.where(in_s, q_cv, q_unr), q_bar_0), 0.0)
        # Keep E_{w_s2}[q_w_jensen] == q_completed for exact Theorem-G4 Jensen gap >= 0.
        u_bar_s2 = jnp.einsum("gk,gka->ga", w_s2, u_leaf_eff)
        q_w_in_s = u_leaf_eff + (q_cv - u_bar_s2)[:, None, :]
        v_s_w = jnp.sum(pi_s[:, None, :] * q_w_in_s, axis=-1, keepdims=True)
        q_w_unr_s1 = q0_s2 + (q_completed - q_bar_0)[:, None, :]
        q_w_unr = jnp.where(q0_absent_g[:, None, None], v_s_w, q_w_unr_s1)
        q_w_jensen = jnp.where(in_s[:, None, :], q_w_in_s, q_w_unr)
        q_w_pair = (
            q_w_jensen
            if (not is_nested_mfmc or g_hi_py <= 0.0)
            else jnp.where(in_s[:, None, :], q_w_cv, q_w_unr)
        )
        w_eff = w_s2
        k_eff = k2_worlds
    else:
        has_worlds = has_worlds_s1
        sum_w2 = sum_w2_s1
        n_ess = jnp.where(has_worlds & (sum_w2 > 1.0e-30), 1.0 / jnp.maximum(sum_w2, 1.0e-30), 0.0)
        q_completed, q_w_jensen, q_w_pair = q_bar_0, q0_f, q0_f
        w_eff = w_f
        k_eff = k1_worlds

    # 3. Exact Theorem-G4 Clairvoyance Jensen Gap: E_w[V*(Q_w)] - V*(E_w[Q_w]) >= 0
    tau_g = jnp.broadcast_to(jnp.asarray(tau_opd, dtype=jnp.float32), (g_sz,))
    beta_g = jnp.full((g_sz,), max(float(beta_eq), 0.0), dtype=jnp.float32)
    tb_g = jnp.maximum(tau_g + beta_g, 1.0e-6)
    prior_mix = (tau_g / tb_g)[:, None] * log_pi_c + (beta_g / tb_g)[:, None] * log_eq_c

    q_bar_j = jnp.einsum("gk,gka->ga", w_eff, q_w_jensen)
    v_god = _soft_value_star(q_bar_j, prior_mix, act_canon, tb_g[:, None])
    v_pw = _soft_value_star(q_w_jensen, prior_mix[:, None], act_canon[:, None], tb_g[:, None, None])
    v_clair = jnp.where(has_worlds, jnp.einsum("gk,gk->g", w_eff, v_pw), v_god)
    delta_jensen = jnp.where(has_worlds, v_clair - v_god, 0.0)

    # 4. Kish-ESS Paired-CRN Epistemic-Floored Welch z_eff & Obscuro Soft Margin Purification
    q_best = jnp.argmax(jnp.where(act_canon, q_completed, _NEG_INF_MASK), axis=-1).astype(jnp.int32)
    not_best = act_canon & (jnp.arange(k_max, dtype=jnp.int32)[None, :] != q_best[:, None])
    second_best = jnp.argmax(jnp.where(not_best, q_completed, _NEG_INF_MASK), axis=-1).astype(
        jnp.int32
    )
    has_sec = jnp.any(not_best, axis=-1)
    ref_idx = jnp.where(q_best != prior_best, prior_best, jnp.where(has_sec, second_best, q_best))

    g_ar = jnp.arange(g_sz, dtype=jnp.int32)[:, None]
    k_ar_eff = jnp.arange(k_eff, dtype=jnp.int32)[None, :]
    epi_var = jnp.float32(max(float(sigma_epi), 0.0) ** 2)

    def _pair_mu_se(idx_a: jax.Array, idx_b: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        d_ab = q_w_pair[g_ar, k_ar_eff, idx_a[:, None]] - q_w_pair[g_ar, k_ar_eff, idx_b[:, None]]
        mu_ab, var_ab = _weighted_pair_var(d_ab, w_eff, sum_w2)
        if use_mfmc_s1_var:
            k_ar1 = jnp.arange(k1_worlds, dtype=jnp.int32)[None, :]
            rows1 = jnp.arange(g_sz, dtype=jnp.int32)
            ga_pair = 0.5 * (gamma_mfmc_ga[rows1, idx_a] + gamma_mfmc_ga[rows1, idx_b])
            d_s1 = q0_f[g_ar, k_ar1, idx_a[:, None]] - q0_f[g_ar, k_ar1, idx_b[:, None]]
            _, var_s1 = _weighted_pair_var(d_s1, w_f, sum_w2_s1)
            var_ab = var_ab + (ga_pair * ga_pair) * var_s1
        se_eff = jnp.sqrt(jnp.maximum(var_ab, 0.0) + epi_var)
        return mu_ab, se_eff, d_ab

    mu_d, se_d, _ = _pair_mu_se(q_best, ref_idx)
    z_raw = jnp.clip(mu_d / jnp.maximum(se_d, 1.0e-4), -50.0, 50.0)
    z_crn = jnp.where(has_worlds & (lc >= 2) & (n_ess > 1.0) & has_sec, z_raw, 0.0)

    valid_ok = (valid_frac.astype(jnp.float32) >= valid_min_frac).astype(jnp.float32)
    ess_ok = (ess_ratio.astype(jnp.float32) >= ess_min_ratio).astype(jnp.float32)
    j_exc = jnp.maximum(0.0, jnp.maximum(delta_jensen, 0.0) - jensen_thresh)
    j_pen = jnp.exp(-j_exc / max(jensen_scale, 1.0e-6))
    z2 = jnp.maximum(z_crn, 0.0) ** 2
    z0_f = float(welch_z0)
    z_gate = (
        jnp.ones_like(z2) if (bool(sparta_ev_mode) or z0_f <= 0.0) else (z2 / (z2 + z0_f * z0_f))
    )
    gamma_purif = valid_ok * ess_ok * j_pen * z_gate

    # 5. Dual-KL God Equation on deduplicated canonical slots + zero-bias twin re-expansion
    q_center = q_completed - jnp.sum(pi_canon * q_completed, axis=-1, keepdims=True)
    q_scaled = ((c_q * gamma_purif)[:, None] * q_center) / tb_g[:, None]
    god_sc = jnp.where(act_canon, prior_mix + q_scaled, _NEG_INF_MASK)
    log_sig_dedup, sigma_dedup = _masked_log_softmax_probs(god_sc, act_canon)

    if is_twin_ij is not None and is_dup_twin is not None:
        canon_match = is_twin_ij & act_canon[:, None, :]
        has_canon_twin = jnp.any(canon_match, axis=-1)
        canon_twin_idx = jnp.argmax(canon_match.astype(jnp.int32), axis=-1)
        canon_of_slot = jnp.where(
            is_dup_twin & has_canon_twin,
            canon_twin_idx,
            jnp.arange(k_max, dtype=jnp.int32)[None, :],
        )
        delta_c = jnp.where(act_canon, log_sig_dedup - log_pi_c, 0.0)
        delta_slot = jnp.take_along_axis(delta_c, canon_of_slot, axis=-1)
        _, sigma_star = _masked_log_softmax_probs(log_pi + delta_slot, act_ok)
    else:
        sigma_star = sigma_dedup

    cert_top_fired = jnp.zeros((g_sz,), dtype=jnp.bool_)
    if cert_top_mask is not None:
        ct_ok = cert_top_mask.astype(jnp.bool_) & valid
        cert_top_fired = jnp.any(ct_ok, axis=-1)
        ct_oh = jax.nn.one_hot(jnp.argmax(ct_ok.astype(jnp.int32), -1), k_max, dtype=jnp.float32)
        sigma_star = jnp.where(cert_top_fired[:, None], ct_oh, sigma_star)
        sigma_dedup = jnp.where(cert_top_fired[:, None], ct_oh, sigma_dedup)

    raw_best_god = jnp.argmax(
        jnp.where(act_canon | cert_top_fired[:, None], sigma_dedup, jnp.float32(-1.0)), axis=-1
    ).astype(jnp.int32)
    has_q_signal = jnp.any(act_canon & (jnp.abs(q_scaled) > 1.0e-7), axis=-1)
    best_god = jnp.where(has_q_signal | cert_top_fired, raw_best_god, prior_best)

    # 6. Safety Guard on non-rule overrides: SPARTA Fixed-EV Deviation OR 4-Way Welch-z + Split-Half
    rows_g = jnp.arange(g_sz, dtype=jnp.int32)
    is_nonrule_ov = (lc >= 2) & (best_god != prior_best) & (~cert_top_fired)
    safety_guard_on = bool(enable_safety_guard) and bool(use_safety_guard)
    if safety_guard_on and bool(sparta_ev_mode):
        q_cand = q_completed[rows_g, best_god]
        q_pri = q_completed[rows_g, prior_best]
        dq_gain_cand = q_cand - q_pri
        dq_thr = (
            jnp.where(
                is_tactical_high.astype(jnp.bool_),
                jnp.float32(sparta_dq_min_tactical),
                jnp.float32(sparta_dq_min),
            )
            if is_tactical_high is not None
            else jnp.full((g_sz,), jnp.float32(sparta_dq_min), dtype=jnp.float32)
        )
        ok_ev = dq_gain_cand >= dq_thr
        pi_cand = pi_canon[rows_g, best_god]
        if desc_bk is not None:
            cand_kind = desc_bk[rows_g, best_god, DESC_COL_KIND].astype(jnp.int32)
            is_kan = (cand_kind == KIND_ANKAN) | (cand_kind == KIND_KAKAN)
            cand_is_disc = (
                (cand_kind == KIND_DISCARD)
                | (cand_kind == KIND_TSUMOGIRI)
                | (cand_kind == KIND_RIICHI_DISCARD)
            )
        else:
            is_kan = jnp.zeros((g_sz,), dtype=jnp.bool_)
            cand_is_disc = jnp.ones((g_sz,), dtype=jnp.bool_)
        if is_sashikomi is not None:
            sash_arr = is_sashikomi.astype(jnp.bool_)
            cand_is_sash = sash_arr[rows_g, best_god] if sash_arr.ndim == 2 else sash_arr
        else:
            cand_is_sash = jnp.zeros((g_sz,), dtype=jnp.bool_)
        if float(sparta_z_min) > 0.0 or float(sparta_risky_di_z_min) > 0.0:
            mu_ov, se_ov, _ = _pair_mu_se(best_god, prior_best)
            z_ov_raw = jnp.clip(mu_ov / jnp.maximum(se_ov, 1.0e-4), -50.0, 50.0)
            z_ov = jnp.where(has_worlds & (lc >= 2) & (n_ess > 1.0), z_ov_raw, 0.0)
        else:
            z_ov = z_crn
        if dealin_probs_bk is not None:
            di_bk_f = dealin_probs_bk.astype(jnp.float32)
            di_cand = di_bk_f[rows_g, best_god]
            di_pri = di_bk_f[rows_g, prior_best]
            strong_di_drop = cand_is_disc & (
                (di_pri - di_cand) >= jnp.float32(di_drop_exempt_delta)
            )
            di_risk_thr = (
                jnp.where(
                    hero_top2_south.astype(jnp.bool_),
                    jnp.float32(0.01),
                    jnp.float32(0.02),
                )
                if hero_top2_south is not None
                else jnp.full((g_sz,), jnp.float32(0.02), dtype=jnp.float32)
            )
            risky_disc = cand_is_disc & (di_cand > di_pri + di_risk_thr)
            risky_dq_thr = (
                jnp.maximum(jnp.float32(2.0) * dq_thr, jnp.float32(sparta_risky_di_dq_min))
                if float(sparta_risky_di_dq_min) > 0.0
                else jnp.float32(2.0) * dq_thr
            )
            ok_di_ev = dq_gain_cand >= risky_dq_thr
            if float(sparta_risky_di_z_min) > 0.0:
                ok_di_ev = ok_di_ev & (z_ov >= jnp.float32(sparta_risky_di_z_min))
            ok_di = (~risky_disc) | ok_di_ev
        else:
            strong_di_drop = jnp.zeros((g_sz,), dtype=jnp.bool_)
            ok_di = jnp.ones((g_sz,), dtype=jnp.bool_)
        pi_floor_exempt = cand_is_sash | strong_di_drop
        eff_min_pi = jnp.where(
            pi_floor_exempt,
            jnp.minimum(jnp.float32(guard_min_pi), jnp.float32(guard_exempt_min_pi)),
            jnp.float32(guard_min_pi),
        )
        ok_pi = pi_cand >= eff_min_pi
        ok_kan = (~is_kan) | (
            (pi_cand >= jnp.float32(guard_kan_min_pi)) & (dq_gain_cand >= jnp.float32(2.0) * dq_thr)
        )
        ok_z = (
            (z_ov >= jnp.float32(sparta_z_min)) | strong_di_drop
            if float(sparta_z_min) > 0.0
            else jnp.ones((g_sz,), dtype=jnp.bool_)
        )
        ov_allowed = ok_ev & ok_pi & ok_kan & ok_di & ok_z & (gamma_purif > 0.0)
        best_idx = jnp.where(is_nonrule_ov & (~ov_allowed), prior_best, best_god).astype(jnp.int32)
    elif safety_guard_on and z0_f > 0.0:
        mu_ov, se_ov, d_ov = _pair_mu_se(best_god, prior_best)
        z_ov = jnp.clip(mu_ov / jnp.maximum(se_ov, 1.0e-4), -50.0, 50.0)
        if use_split_half_guard and k_eff >= 2:
            k_valid_e = w_eff > 0.0
            m0_e = (((k_ar_eff & 1) == 0) & k_valid_e).astype(jnp.float32)
            m1_e = (((k_ar_eff & 1) == 1) & k_valid_e).astype(jnp.float32)
            w0_s = jnp.sum(w_eff * m0_e, axis=-1)
            w1_s = jnp.sum(w_eff * m1_e, axis=-1)
            mu_h0 = jnp.sum(w_eff * m0_e * d_ov, axis=-1) / jnp.maximum(w0_s, 1.0e-30)
            mu_h1 = jnp.sum(w_eff * m1_e * d_ov, axis=-1) / jnp.maximum(w1_s, 1.0e-30)
            split_ok = jnp.where(
                (w0_s > 1.0e-12) & (w1_s > 1.0e-12),
                (mu_h0 > 0.0) & (mu_h1 > 0.0),
                mu_ov > 0.0,
            )
        elif use_split_half_guard:
            split_ok = mu_ov > 0.0
        else:
            split_ok = jnp.ones((g_sz,), dtype=jnp.bool_)
        pi_cand = pi_canon[rows_g, best_god]
        pi_pri = pi_canon[rows_g, prior_best]
        if desc_bk is not None:
            cand_kind = desc_bk[rows_g, best_god, DESC_COL_KIND].astype(jnp.int32)
            is_kan = (cand_kind == KIND_ANKAN) | (cand_kind == KIND_KAKAN)
            cand_is_disc = (
                (cand_kind == KIND_DISCARD)
                | (cand_kind == KIND_TSUMOGIRI)
                | (cand_kind == KIND_RIICHI_DISCARD)
            )
        else:
            is_kan = jnp.zeros((g_sz,), dtype=jnp.bool_)
            cand_is_disc = jnp.ones((g_sz,), dtype=jnp.bool_)
        if is_sashikomi is not None:
            sash_arr = is_sashikomi.astype(jnp.bool_)
            cand_is_sash = sash_arr[rows_g, best_god] if sash_arr.ndim == 2 else sash_arr
        else:
            cand_is_sash = jnp.zeros((g_sz,), dtype=jnp.bool_)
        if dealin_probs_bk is not None:
            di_bk_f = dealin_probs_bk.astype(jnp.float32)
            di_cand = di_bk_f[rows_g, best_god]
            di_pri = di_bk_f[rows_g, prior_best]
            strong_di_drop = cand_is_disc & (
                (di_pri - di_cand) >= jnp.float32(di_drop_exempt_delta)
            )
        else:
            di_cand = None
            di_pri = None
            strong_di_drop = jnp.zeros((g_sz,), dtype=jnp.bool_)
        pi_floor_exempt = cand_is_sash | strong_di_drop
        eff_min_pi = jnp.where(
            pi_floor_exempt,
            jnp.minimum(jnp.float32(guard_min_pi), jnp.float32(guard_exempt_min_pi)),
            jnp.float32(guard_min_pi),
        )
        ok_z = z_ov >= jnp.float32(guard_z_min)
        ok_pi = pi_cand >= eff_min_pi
        ok_kan = (~is_kan) | (
            (pi_cand >= jnp.float32(guard_kan_min_pi)) & (z_ov >= jnp.float32(guard_kan_z_min))
        )
        ok_bp = (pi_pri <= jnp.float32(guard_blueprint_veto_pi)) | (
            z_ov >= jnp.float32(guard_blueprint_veto_z)
        )
        ov_allowed = ok_z & ok_pi & ok_kan & ok_bp & split_ok
        if (
            di_cand is not None
            and di_pri is not None
            and hero_top2_south is not None
            and float(di_guard_z_min) > 0.0
        ):
            risky_push = hero_top2_south.astype(jnp.bool_) & (
                (di_cand - di_pri) > jnp.float32(di_guard_delta)
            )
            di_guard_ok = (~risky_push) | (z_ov >= jnp.float32(di_guard_z_min))
            ov_allowed = ov_allowed & di_guard_ok
        best_idx = jnp.where(is_nonrule_ov & (~ov_allowed), prior_best, best_god).astype(jnp.int32)
    else:
        best_idx = best_god

    # OPD-P0-1: Revert sigma_star -> pi and zero w_surp whenever the safety guard rejects an
    # override so rejected blunders NEVER leak into OPD distillation targets.
    guard_rejected = is_nonrule_ov & (best_idx == prior_best)
    override_mask = (lc >= 2) & (best_idx != prior_best)
    sigma_star = jnp.where(guard_rejected[:, None], pi, sigma_star)
    dq_gain = (q_completed[rows_g, best_idx] - q_completed[rows_g, prior_best]).astype(jnp.float32)

    sig_pos = act_ok & (sigma_star > 0.0)
    log_sig = jnp.log(jnp.where(sig_pos, sigma_star, 1.0))
    kl_surp = jnp.maximum(
        jnp.sum(jnp.where(sig_pos, sigma_star * (log_sig - log_pi), 0.0), -1), 0.0
    )
    w_raw = surp_floor + (1.0 - surp_floor) * (kl_surp / 0.15)
    w_surp = jnp.where((lc >= 2) & (~guard_rejected), jnp.clip(w_raw, surp_floor, surp_cap), 0.0)
    return PurifiedSearchTarget(
        sigma_star,
        q_completed,
        q_bar_0,
        v_god,
        v_clair,
        delta_jensen,
        z_crn,
        gamma_purif,
        w_surp,
        best_idx,
        override_mask,
        guard_rejected,
        dq_gain,
    )


def purify_hard_topk_support(
    sigma_star: jax.Array,
    q_completed: jax.Array,
    legal_counts: jax.Array,
    *,
    top_k: int = 3,
    min_prob: float = 0.05,
) -> jax.Array:
    """True hard top-`k` Obscuro test-time support purification.

    Retains at most `top_k` legal actions per state (always keeping `argmax(sigma_star)` plus
    any additional action within the top-`k` whose probability is `>= min_prob`) and renormalizes
    cleanly onto the legal simplex. Falls back to `softmax(q_completed)` if `sigma_star` is zero.
    """
    k_max = int(sigma_star.shape[-1])
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, k_max)
    sig = jnp.where(valid, jnp.maximum(sigma_star.astype(jnp.float32), 0.0), 0.0)
    q_f = jnp.where(valid, q_completed.astype(jnp.float32), jnp.float32(_NEG_INF_MASK))
    has_valid = jnp.any(valid, axis=-1, keepdims=True)
    has_sig = jnp.sum(sig, axis=-1, keepdims=True) > 1.0e-30
    _, q_soft = _masked_log_softmax_probs(q_f, valid)
    base_p = jnp.where(has_sig, sig, q_soft)
    if int(top_k) <= 0:
        z0 = jnp.sum(base_p, axis=-1, keepdims=True)
        return jnp.where(has_valid & (z0 > 1.0e-30), base_p / jnp.maximum(z0, 1.0e-30), 0.0)

    k_eff = max(1, min(int(top_k), k_max))
    rank_score = jnp.where(valid, base_p, jnp.float32(-1.0))
    _, top_idx = lax.top_k(rank_score, k_eff)
    best_idx = top_idx[..., 0]
    is_best = jax.nn.one_hot(best_idx, k_max, dtype=jnp.bool_) & valid
    in_topk = jnp.any(jax.nn.one_hot(top_idx, k_max, dtype=jnp.bool_), axis=-2) & valid
    keep = valid & (is_best | (in_topk & (base_p >= jnp.float32(min_prob))))
    kept = jnp.where(keep, base_p, 0.0)
    z = jnp.sum(kept, axis=-1, keepdims=True)
    fallback = jax.nn.one_hot(best_idx, k_max, dtype=jnp.float32)
    return jnp.where(
        has_valid,
        jnp.where(z > 1.0e-30, kept / jnp.maximum(z, 1.0e-30), fallback),
        0.0,
    )


def grpd_advantage_gate(
    per_row: jax.Array,
    grpd_adv: jax.Array,
    *,
    adv_thresh: float = 0.0,
    neg_scale: float = 0.0,
    smooth_temp: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """GRPD advantage-sign gate scaling per-row OPD loss by `stop_gradient(grpd_adv)`.

    Rows with `grpd_adv > adv_thresh` keep weight `1.0`; rows with `grpd_adv <= adv_thresh`
    are attenuated down to `neg_scale` (hard step when `smooth_temp <= 0`, else smooth sigmoid).
    Returns `(gated_per_row, gate_weights)`.
    """
    adv = lax.stop_gradient(grpd_adv.astype(jnp.float32))
    ns = jnp.float32(min(max(float(neg_scale), 0.0), 1.0))
    shifted = adv - jnp.float32(adv_thresh)
    if float(smooth_temp) > 0.0:
        gate = ns + (jnp.float32(1.0) - ns) * jax.nn.sigmoid(shifted / jnp.float32(smooth_temp))
    else:
        gate = jnp.where(shifted > 0.0, jnp.float32(1.0), ns)
    gate = jnp.where(jnp.isfinite(adv), gate, ns)
    return per_row * gate, gate


@overload
def opd_skew_kl_per_row(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    return_disc: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def opd_skew_kl_per_row(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    return_disc: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


def opd_skew_kl_per_row(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    return_disc: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Per-row analytical `srkl_w * SRKL(alpha) + skl_w * SKL(alpha)` for `[B, K]` dense logits.

    When `ts_override_fkl=True`, rows where search discovers a low-probability action
    (`tgt_t1 != act_t1` and `q[row, tgt_t1] < ts_pi_thresh`) are routed to clipped forward KL
    `1.0 * KL(p || q)` so reverse-KL vanishing gradients cannot stall discovery revival.
    Returns `(per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1)` (plus `is_disc_f32` when
    `return_disc=True`) with `stop_gradient(sigma_star)` and 100% NaN-safe finite masking on
    padded invalid action slots.
    """
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, actor_logits.shape[-1])
    masked_lg = jnp.where(valid, actor_logits.astype(jnp.float32), jnp.float32(_NEG_INF_MASK))
    log_q = jnp.where(valid, jax.nn.log_softmax(masked_lg, axis=-1), 0.0)
    q = jnp.where(valid, jax.nn.softmax(masked_lg, axis=-1), 0.0)

    p_raw = lax.stop_gradient(
        jnp.where(valid, jnp.maximum(sigma_star.astype(jnp.float32), 0.0), 0.0)
    )
    p_sum = jnp.sum(p_raw, axis=-1, keepdims=True)
    row_ok = (lc >= 1) & (p_sum[:, 0] > 1.0e-30)
    p = jnp.where(valid & row_ok[:, None], p_raw / jnp.maximum(p_sum, 1.0e-30), 0.0)

    a_f, c_lim = jnp.float32(alpha), jnp.float32(clip_log_ratio)
    m_rev = (jnp.float32(1.0) - a_f) * p + a_f * q
    m_rev_s = jnp.where(valid, jnp.maximum(m_rev, 1.0e-30), 1.0)
    lr_rev = jnp.clip(log_q - jnp.where(valid, jnp.log(m_rev_s), 0.0), -c_lim, c_lim)
    srkl_row = jnp.sum(jnp.where(valid, q * lr_rev, 0.0), axis=-1)

    p_pos = valid & (p > 0.0)
    m_fwd = a_f * p + (jnp.float32(1.0) - a_f) * q
    log_p_s = jnp.log(jnp.where(p_pos, p, 1.0))
    log_mf_s = jnp.log(jnp.where(p_pos, jnp.maximum(m_fwd, 1.0e-30), 1.0))
    skl_row = jnp.sum(jnp.where(p_pos, p * jnp.clip(log_p_s - log_mf_s, -c_lim, c_lim), 0.0), -1)
    per_row = jnp.float32(srkl_weight) * srkl_row + jnp.float32(skl_weight) * skl_row

    act_t1 = jnp.argmax(masked_lg, axis=-1).astype(jnp.int32)
    tgt_t1 = jnp.argmax(jnp.where(valid, p, -1.0), axis=-1).astype(jnp.int32)

    if ts_override_fkl:
        # TS-OPD discovery override: route low-prob discovered overrides to clipped forward KL
        # with straight-through log-ratio gradient (exact bounded `q - p` grad, preventing
        # sign-inverted clip-dead gradients when `q[tgt_t1] < p[tgt_t1] * exp(-c_lim)`).
        q_at_tgt = lax.stop_gradient(jnp.take_along_axis(q, tgt_t1[..., None], axis=-1)[..., 0])
        is_disc = row_ok & (tgt_t1 != act_t1) & (q_at_tgt < jnp.float32(ts_pi_thresh))
        lr_fwd_raw = jnp.where(p_pos, log_p_s - log_q, 0.0)
        lr_fwd = lr_fwd_raw + lax.stop_gradient(jnp.clip(lr_fwd_raw, -c_lim, c_lim) - lr_fwd_raw)
        fkl_row = jnp.sum(jnp.where(p_pos, p * lr_fwd, 0.0), axis=-1)
        per_row = jnp.where(is_disc, fkl_row, per_row)
        is_disc_f32 = is_disc.astype(jnp.float32)
    else:
        is_disc_f32 = jnp.zeros_like(per_row, dtype=jnp.float32)
    if return_disc:
        return per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1, is_disc_f32
    return per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1


def opd_skew_kl_loss(
    actor_logits: jax.Array,
    sigma_star: jax.Array,
    legal_counts: jax.Array,
    sample_weights: jax.Array | None = None,
    *,
    alpha: float = 0.10,
    srkl_weight: float = 0.85,
    skl_weight: float = 0.15,
    clip_log_ratio: float = 3.0,
    prior_logits: jax.Array | None = None,
    delta_jensen: jax.Array | None = None,
    gamma_purif: jax.Array | None = None,
    ts_override_fkl: bool = False,
    ts_pi_thresh: float = 0.15,
    grpd_adv: jax.Array | None = None,
    grpd_adv_thresh: float = 0.0,
    grpd_neg_scale: float = 0.0,
    grpd_smooth_temp: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Full-support 32-action analytical `0.85 SRKL(0.10) + 0.15 SKL(0.10)` OPD loss.

    Applies Reopold `clip(log_ratio, -3.0, +3.0)`, stops gradient on `sigma_star`, and stays
    100% NaN-safe on padded invalid slots via finite `-1e30` masked logits. Optionally enables
    TS-OPD discovery forward-KL routing (`ts_override_fkl`) and GRPD advantage gating (`grpd_adv`).
    """
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, actor_logits.shape[-1])
    per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1, is_disc_f32 = opd_skew_kl_per_row(
        actor_logits,
        sigma_star,
        lc,
        alpha=alpha,
        srkl_weight=srkl_weight,
        skl_weight=skl_weight,
        clip_log_ratio=clip_log_ratio,
        ts_override_fkl=ts_override_fkl,
        ts_pi_thresh=ts_pi_thresh,
        return_disc=True,
    )
    adv_gate: jax.Array | None = None
    if grpd_adv is not None:
        per_row, adv_gate = grpd_advantage_gate(
            per_row,
            grpd_adv,
            adv_thresh=grpd_adv_thresh,
            neg_scale=grpd_neg_scale,
            smooth_temp=grpd_smooth_temp,
        )

    w = (
        row_ok.astype(jnp.float32)
        if sample_weights is None
        else jnp.where(row_ok, jnp.maximum(sample_weights.astype(jnp.float32), 0.0), 0.0)
    )
    w_sum = jnp.sum(w)
    inv_w = jnp.where(w_sum > 0.0, 1.0 / jnp.maximum(w_sum, 1.0e-30), 0.0)
    loss = jnp.sum(w * per_row) * inv_w

    if prior_logits is None:
        pri_t1 = act_t1
    else:
        pri_m = jnp.where(valid, prior_logits.astype(jnp.float32), _NEG_INF_MASK)
        pri_t1 = jnp.argmax(pri_m, axis=-1).astype(jnp.int32)
    j_mean = (
        jnp.sum(w * delta_jensen.astype(jnp.float32)) * inv_w
        if delta_jensen is not None
        else jnp.float32(0.0)
    )
    g_mean = (
        jnp.sum(w * gamma_purif.astype(jnp.float32)) * inv_w
        if gamma_purif is not None
        else jnp.float32(1.0)
    )
    telemetry = {
        "opd_kl_rev": jnp.sum(w * srkl_row) * inv_w,
        "opd_kl_fwd": jnp.sum(w * skl_row) * inv_w,
        "opd_top1_overlap": jnp.sum(w * (act_t1 == tgt_t1).astype(jnp.float32)) * inv_w,
        "opd_override_rate": jnp.sum(w * (pri_t1 != tgt_t1).astype(jnp.float32)) * inv_w,
        "opd_jensen_gap": j_mean,
        "opd_purif_gamma": g_mean,
        "opd_active_weight": w_sum,
    }
    if ts_override_fkl:
        telemetry["opd_ts_fkl_rate"] = jnp.sum(w * is_disc_f32) * inv_w
    if adv_gate is not None:
        telemetry["opd_grpd_gate_mean"] = jnp.sum(w * adv_gate) * inv_w
    return loss, telemetry


def opd_override_calibration_slope(
    pred_q_gain: jax.Array,
    realized_gain: jax.Array,
    override_mask: jax.Array | None = None,
    *,
    min_samples: int = 2,
) -> jax.Array:
    """Holdout OLS calibration slope of realized gain on predicted Q gain (`> 0.45` guard)."""
    x, y = (
        pred_q_gain.astype(jnp.float32).reshape(-1),
        realized_gain.astype(jnp.float32).reshape(-1),
    )
    m = jnp.isfinite(x) & jnp.isfinite(y)
    if override_mask is not None:
        m = m & (override_mask.reshape(-1) > 0)
    n = jnp.sum(m.astype(jnp.float32))
    xm, ym = jnp.where(m, x, 0.0), jnp.where(m, y, 0.0)
    inv_n = 1.0 / jnp.maximum(n, 1.0)
    dx, dy = (
        jnp.where(m, xm - jnp.sum(xm) * inv_n, 0.0),
        jnp.where(m, ym - jnp.sum(ym) * inv_n, 0.0),
    )
    var_x, cov_xy, xx, xy = jnp.sum(dx * dx), jnp.sum(dx * dy), jnp.sum(xm * xm), jnp.sum(xm * ym)
    slope = jnp.where(
        var_x > 1.0e-10,
        cov_xy / jnp.maximum(var_x, 1.0e-12),
        jnp.where(xx > 1.0e-10, xy / jnp.maximum(xx, 1.0e-12), 0.0),
    )
    return jnp.where(n >= jnp.float32(min_samples), slope, jnp.float32(0.0))
