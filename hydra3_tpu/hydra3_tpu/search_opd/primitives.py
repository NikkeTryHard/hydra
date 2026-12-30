from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..config import PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, SEQ_LEN, V72ModelConfig
from ..eval_tpu import _EVENT_GRU_KEYS, EvalInferParams, eval_infer_params_to_dict
from ..model import ParamsDict, _select_event_gru_fused_40_op, event_gru_forward, forward_model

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
    """Typed callable wrapper for cached broadcast Event-GRU outputs with retro mode tags."""

    __slots__ = ("_out", "padded_40", "retro_event_pool", "retro_residual")

    def __init__(
        self,
        out: jax.Array,
        *,
        retro_event_pool: bool = False,
        retro_residual: bool = False,
        padded_40: Any = None,
    ) -> None:
        self._out = out
        self.retro_event_pool = bool(retro_event_pool)
        self.retro_residual = bool(retro_residual)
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
            want_res = bool(privq_cfg.retro_event_residual)
            want_retro = bool(privq_cfg.retro_event_pool) and (not want_res)
            eg_args: tuple[Any, ...] = (events_u32_g, event_lens_g) + tuple(
                p_dict[k] for k in _EVENT_GRU_KEYS
            )
            if want_res:
                eg_args = (
                    *eg_args,
                    p_dict["event_gru.retro_alpha"],
                    p_dict["event_gru.w_censor"],
                )
            eg_op_40 = _select_event_gru_fused_40_op(
                ops_base, want_retro=want_retro, want_retro_residual=want_res
            )
            if eg_op_40 is not None:
                eg_g_40 = eg_op_40(*eg_args)[:g_roots]
            else:
                eg_g_39 = event_gru_forward(
                    p_dict,
                    events_u32_g,
                    event_lens_g,
                    custom_gru_fn=ops_base.get("event_gru_recurrence"),
                    custom_gru_tb_fn=ops_base.get("event_gru_tb"),
                    custom_gru_fused_fn=ops_base.get("event_gru_fused"),
                    retro_event_pool=want_retro,
                    retro_event_residual=want_res,
                )
                z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
            eg_wave_40 = jnp.repeat(eg_g_40, k_worlds, axis=0)
            eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
            bcast_40 = _CachedEventGruOp(
                eg_wave_40, retro_event_pool=want_retro, retro_residual=want_res
            )
            bcast_39 = _CachedEventGruOp(
                eg_wave_39,
                retro_event_pool=want_retro,
                retro_residual=want_res,
                padded_40=bcast_40,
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
