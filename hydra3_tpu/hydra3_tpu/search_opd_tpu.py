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
from typing import Any, NamedTuple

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
DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_DECLARE_RIICHI = 3, 4, 6
KIND_PASS, KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD = 0, 1, 2, 3
KIND_CHI, KIND_PON, KIND_DAIMINKAN, KIND_ANKAN, KIND_KAKAN = 4, 5, 6, 7, 8
KIND_RON, KIND_TSUMO = 9, 10
# Public wire indices (mahcu/include/mahcu/token_wire_v72.hpp:1295,1491-1607)
TOK_OPP_SEAT_SLICE = slice(35, 38)
TOK_SEAT_COL_RIICHI, TOK_MATCH_ROW = 94, 38
TOK_MATCH_COL_WEST_CONT, TOK_MATCH_COL_OPP_RIICHI_ANY = 97, 102
TOK_MATCH_COL_OORASU, TOK_MATCH_COL_CERT_BOTTOM, TOK_MATCH_COL_CERT_TOP = 107, 114, 115
TOK_MATCH_COL_STILL_4TH_ENDS = 116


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
    is_cb = tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] > 0.5
    cb_mask = valid & (kind == KIND_TSUMO) & is_cb[:, None] & (lc[:, None] >= 2)
    is_ct = tok_f[:, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_TOP] > 0.5
    ct_mask = valid & ((kind == KIND_RON) | (kind == KIND_TSUMO)) & is_ct[:, None]
    return PublicTurnFlags(is_rii, is_oorasu, is_opp_rii, has_meld, cb_mask, ct_mask)


def _same_tile_discard_twin_mask(
    desc_bk: jax.Array, ref_idx: jax.Array, valid: jax.Array
) -> jax.Array:
    """Boolean `[B, K]` mask of legal `(DISCARD <-> TSUMOGIRI)` twins matching `ref_idx`'s tile."""
    rows = jnp.arange(desc_bk.shape[0], dtype=jnp.int32)
    kind = desc_bk[:, :, DESC_COL_KIND].astype(jnp.int32)
    face = desc_bk[:, :, DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    red = desc_bk[:, :, DESC_COL_PRIMARY_RED].astype(jnp.int32)
    k_ref = kind[rows, ref_idx][:, None]
    f_ref = face[rows, ref_idx][:, None]
    r_ref = red[rows, ref_idx][:, None]
    opp_discard_kind = ((kind == KIND_DISCARD) & (k_ref == KIND_TSUMOGIRI)) | (
        (kind == KIND_TSUMOGIRI) & (k_ref == KIND_DISCARD)
    )
    return valid & opp_discard_kind & (face == f_ref) & (red == r_ref) & (face >= 0)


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
) -> jax.Array:
    """Strictly public deterministic VoI hard-turn gate `[B]` bool (0% hidden-state bias).

    Selects `lc >= 2` turns with: top-1 vs best distinct-tile margin `< margin_thr` (collapsing
    same-tile `DISCARD <-> TSUMOGIRI` twins with identical `(primary_face, primary_red)`),
    Riichi/Dama decision, contested Call/Pass (`p_call` in `[0.05, 0.95]`), opponent Riichi
    (`p_top1_eff < 0.96`), or South-4/West Oorasu. Physically slices `tok_pub_128[:, :, :128]`.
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
    p_call = jnp.sum(jnp.where(valid & (kind >= KIND_CHI) & (kind <= KIND_KAKAN), probs, 0.0), -1)
    contested_call = flags.has_meld_call & (p_call >= call_prob_lo) & (p_call <= call_prob_hi)
    opp_rii_hard = flags.is_opp_riichi & (p_top1_eff < opp_riichi_pmax_thr)
    return (lc >= 2) & (
        close_margin | flags.is_riichi_node | contested_call | opp_rii_hard | flags.is_oorasu
    )


def select_stage2_escalation(
    actor_logits: jax.Array,
    q_bar_0: jax.Array,
    legal_counts: jax.Array,
    is_riichi_node: jax.Array,
    is_oorasu: jax.Array,
    tau: float = 0.03,
    margin_delta: float = 0.035,
    *,
    desc_bk: jax.Array | None = None,
) -> jax.Array:
    """Tier-1 -> Stage-2 escalation gate `[B]` bool.

    Escalates Stage-1 disagreements with Actor (`argmax != prior_best`, ignoring same-tile
    `DISCARD <-> TSUMOGIRI` twins when `desc_bk` is provided), razor-close utility margin
    against the best distinct action (`< margin_delta`), Riichi/Dama nodes, or South-4/West Oorasu.
    """
    lc = legal_counts.astype(jnp.int32)
    k_max = actor_logits.shape[-1]
    valid = _valid_mask(lc, k_max)
    lg = actor_logits.astype(jnp.float32)
    log_pi, _ = _masked_log_softmax_probs(lg, valid)
    prior_best = jnp.argmax(jnp.where(valid, lg, jnp.float32(_NEG_INF_MASK)), axis=-1).astype(
        jnp.int32
    )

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
    else:
        top2_u, _ = lax.top_k(s1_m, 2)
        razor_close = (top2_u[:, 0] - top2_u[:, 1]) < jnp.float32(margin_delta)
        disagree = s1_best != prior_best
    return (lc >= 2) & (
        disagree | razor_close | is_riichi_node.astype(jnp.bool_) | is_oorasu.astype(jnp.bool_)
    )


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
            eg_f = ops_base.get("event_gru_fused")
            if "event_gru_fused_40" in ops_base:
                eg_g_40 = ops_base["event_gru_fused_40"](*eg_args)[:g_roots]
            elif eg_f is not None and hasattr(eg_f, "padded_40"):
                eg_g_40 = eg_f.padded_40(*eg_args)[:g_roots]
            else:
                eg_g_39 = event_gru_forward(
                    p_dict,
                    events_u32_g,
                    event_lens_g,
                    custom_gru_fn=ops_base.get("event_gru_recurrence"),
                    custom_gru_tb_fn=ops_base.get("event_gru_tb"),
                    custom_gru_fused_fn=eg_f,
                )
                z0 = jnp.zeros((), dtype=eg_g_39.dtype)
                eg_g_40 = jnp.pad(eg_g_39, ((0, 0), (0, 1), (0, 0)), constant_values=z0)
            eg_wave_40 = jnp.repeat(eg_g_40, k_worlds, axis=0)
            eg_wave_39 = eg_wave_40[:, :SEQ_LEN, :]
            ops_bcast["event_gru_fused_40"] = lambda *_a: eg_wave_40
            ops_bcast["event_gru_fused"] = lambda *_a: eg_wave_39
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
    log_lik_delta: jax.Array, world_valid: jax.Array, target_ess_ratio: float = 0.45
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact 12-step bisection for `beta*` in `[0, 1]` over valid worlds only (zero resampling).

    Returns `(w_norm [G, K], ess_ratio [G], valid_frac [G])`.
    """
    ll = log_lik_delta.astype(jnp.float32)
    valid = (world_valid > 0) & jnp.isfinite(ll)
    n_valid = jnp.sum(valid.astype(jnp.float32), axis=-1)
    valid_frac = n_valid / max(float(ll.shape[-1]), 1.0)
    has_valid = n_valid > 0.0
    floor_r = jnp.float32(min(max(float(target_ess_ratio), 1.0e-4), 1.0))

    lmax = jnp.max(jnp.where(valid, ll, jnp.float32(_NEG_INF_MASK)), axis=-1, keepdims=True)
    delta = jnp.where(valid, ll - lmax, 0.0)

    def _eval_ess(beta_col: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        ex = jnp.where(valid, jnp.exp(jnp.maximum(-80.0, beta_col * delta)), 0.0)
        se, se2 = jnp.sum(ex, axis=-1), jnp.sum(ex * ex, axis=-1)
        ess = jnp.where(se2 > 1.0e-30, (se * se) / jnp.maximum(se2, 1.0e-30), n_valid)
        return jnp.where(has_valid, ess / jnp.maximum(n_valid, 1.0), 0.0), ex, se

    ones_g = jnp.ones_like(n_valid)
    ess_1, _, _ = _eval_ess(ones_g[..., None])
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


def compute_purified_search_target(
    actor_logits: jax.Array,
    legal_counts: jax.Array,
    q_priv_0: jax.Array,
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
    tau_opd: float | jax.Array = 0.10,
    beta_eq: float = 0.02,
    c_q: float = 0.45,
    valid_min_frac: float = 0.50,
    ess_min_ratio: float = 0.25,
    jensen_thresh: float = 0.15,
    jensen_scale: float = 0.20,
    welch_z0: float = 1.25,
    surp_floor: float = 0.25,
    surp_cap: float = 3.0,
    stage2_rollout_blend: float = 1.0,
) -> PurifiedSearchTarget:
    """Compute CV + Action-Specific Completed-Q + Theorem-G4 Jensen + Obscuro + God Eq target."""
    g_sz, k_worlds, k_max = q_priv_0.shape
    lc = legal_counts.astype(jnp.int32)
    valid = _valid_mask(lc, k_max)
    lg = actor_logits.astype(jnp.float32)
    eq_f = lg if eq_logits is None else eq_logits.astype(jnp.float32)
    q0_f, w_f = q_priv_0.astype(jnp.float32), w_norm.astype(jnp.float32)

    if cert_bottom_mask is not None:
        raw_cb = cert_bottom_mask.astype(jnp.bool_) & valid & (lc[:, None] >= 2)
        suppress_cb = raw_cb & jnp.any(valid & (~raw_cb), axis=-1, keepdims=True)
    else:
        suppress_cb = jnp.zeros((g_sz, k_max), dtype=jnp.bool_)
    act_ok = valid & (~suppress_cb)

    log_pi, pi = _masked_log_softmax_probs(lg, act_ok)
    log_eq, _ = _masked_log_softmax_probs(eq_f, act_ok)
    prior_best = jnp.argmax(jnp.where(act_ok, lg, jnp.float32(_NEG_INF_MASK)), axis=-1)

    # 1. Stage-1 belief-averaged PrivQ & Rao-Blackwellized Control Variate on shortlist S
    q_bar_0 = jnp.where(valid, jnp.einsum("gk,gka->ga", w_f, q0_f), 0.0)
    has_worlds = jnp.sum(w_f, axis=-1) > 0.5
    sum_w2 = jnp.sum(w_f * w_f, axis=-1)
    n_ess = jnp.where(has_worlds & (sum_w2 > 1.0e-30), 1.0 / jnp.maximum(sum_w2, 1.0e-30), 0.0)

    if u_leaf is not None:
        in_s = valid if shortlist_mask is None else (shortlist_mask.astype(jnp.bool_) & valid)
        q_base = q0_f if q_1ply is None else q_1ply.astype(jnp.float32)
        u_leaf_f = u_leaf.astype(jnp.float32)
        alpha_blend = min(max(float(stage2_rollout_blend), 0.0), 1.0)
        if alpha_blend < 1.0:
            a_f = jnp.float32(alpha_blend)
            u_leaf_eff = (jnp.float32(1.0) - a_f) * q_base + a_f * u_leaf_f
        else:
            u_leaf_eff = u_leaf_f
        cv_diff = u_leaf_eff - q_base
        q_cv = q_bar_0 + jnp.einsum("gk,gka->ga", w_f, cv_diff)
        # 2. Action-Specific Gumbel Completed-Q (q_bar_0 + delta_anchor capped by v_mix)
        pi_s_r = jnp.where(in_s, pi, 0.0)
        pi_s_z = jnp.sum(pi_s_r, axis=-1, keepdims=True)
        n_s = jnp.maximum(jnp.sum(in_s.astype(jnp.float32), axis=-1, keepdims=True), 1.0)
        pi_s_norm = jnp.where(pi_s_z > 1.0e-12, pi_s_r / jnp.maximum(pi_s_z, 1.0e-30), 1.0 / n_s)
        pi_s = jnp.where(in_s, pi_s_norm, 0.0)
        d_anc = jnp.sum(pi_s * (q_cv - q_bar_0), axis=-1)
        v_num = jnp.sum(pi * q_bar_0, axis=-1) + n_ess * jnp.sum(pi_s * q_cv, axis=-1)
        v_mix = v_num / (1.0 + n_ess)
        q_unr = jnp.minimum(q_bar_0 + d_anc[:, None], v_mix[:, None])
        has_s = jnp.any(in_s, axis=-1, keepdims=True)
        q_completed = jnp.where(valid, jnp.where(has_s, jnp.where(in_s, q_cv, q_unr), q_bar_0), 0.0)
        # P1-04: shift unrolled actions by (q_completed - q_bar_0) consistently in both Jensen and
        # paired-CRN tensors so E_w[q_w_jensen] == q_completed and danger shifts never invert z_crn.
        q_w_unr = q0_f + (q_completed - q_bar_0)[:, None, :]
        q_w_jensen = jnp.where(in_s[:, None, :], q0_f + cv_diff, q_w_unr)
        # P1-12: when Stage-1 and Stage-2 share the same K worlds (q_1ply is None), keep full
        # paired world-sampling variance Var_k(u_leaf_k(a) - u_leaf_k(b)) in se_d instead of
        # subtracting out q0_f variance; use q_bar_0 + cv_diff only when K_1 >> K_2 (q_1ply != None).
        q_w_pair = (
            q_w_jensen
            if q_1ply is None
            else jnp.where(in_s[:, None, :], q_bar_0[:, None, :] + cv_diff, q_w_unr)
        )
    else:
        q_completed, q_w_jensen, q_w_pair = q_bar_0, q0_f, q0_f

    # 3. Exact Theorem-G4 Clairvoyance Jensen Gap: E_w[V*(Q_w)] - V*(E_w[Q_w]) >= 0
    tau_g = jnp.broadcast_to(jnp.asarray(tau_opd, dtype=jnp.float32), (g_sz,))
    beta_g = jnp.full((g_sz,), max(float(beta_eq), 0.0), dtype=jnp.float32)
    tb_g = jnp.maximum(tau_g + beta_g, 1.0e-6)
    prior_mix = (tau_g / tb_g)[:, None] * log_pi + (beta_g / tb_g)[:, None] * log_eq

    q_bar_j = jnp.einsum("gk,gka->ga", w_f, q_w_jensen)
    v_god = _soft_value_star(q_bar_j, prior_mix, act_ok, tb_g[:, None])
    v_pw = _soft_value_star(q_w_jensen, prior_mix[:, None], act_ok[:, None], tb_g[:, None, None])
    v_clair = jnp.where(has_worlds, jnp.einsum("gk,gk->g", w_f, v_pw), v_god)
    delta_jensen = jnp.where(has_worlds, v_clair - v_god, 0.0)

    # 4. Kish-ESS Paired-CRN Welch z_crn & Obscuro Soft Margin Purification
    q_best = jnp.argmax(jnp.where(act_ok, q_completed, _NEG_INF_MASK), axis=-1)
    not_best = act_ok & (jnp.arange(k_max, dtype=jnp.int32)[None, :] != q_best[:, None])
    second_best = jnp.argmax(jnp.where(not_best, q_completed, _NEG_INF_MASK), axis=-1)
    has_sec = jnp.any(not_best, axis=-1)
    ref_idx = jnp.where(q_best != prior_best, prior_best, jnp.where(has_sec, second_best, q_best))

    g_ar = jnp.arange(g_sz, dtype=jnp.int32)[:, None]
    k_ar = jnp.arange(k_worlds, dtype=jnp.int32)[None, :]
    d_gk = q_w_pair[g_ar, k_ar, q_best[:, None]] - q_w_pair[g_ar, k_ar, ref_idx[:, None]]
    mu_d = jnp.einsum("gk,gk->g", w_f, d_gk)
    var_pop = jnp.einsum("gk,gk->g", w_f, (d_gk - mu_d[:, None]) ** 2)
    bessel = jnp.where(sum_w2 < 1.0 - 1.0e-5, 1.0 / jnp.maximum(1.0 - sum_w2, 1.0e-5), 1.0)
    se_d = jnp.sqrt(jnp.maximum(var_pop * bessel * sum_w2, 0.0))
    z_raw = jnp.clip(mu_d / jnp.maximum(se_d, 1.0e-4), -50.0, 50.0)
    z_crn = jnp.where(has_worlds & (lc >= 2) & (n_ess > 1.0) & has_sec, z_raw, 0.0)

    valid_ok = (valid_frac.astype(jnp.float32) >= valid_min_frac).astype(jnp.float32)
    ess_ok = (ess_ratio.astype(jnp.float32) >= ess_min_ratio).astype(jnp.float32)
    j_exc = jnp.maximum(0.0, jnp.maximum(delta_jensen, 0.0) - jensen_thresh)
    j_pen = jnp.exp(-j_exc / max(jensen_scale, 1.0e-6))
    z2 = jnp.maximum(z_crn, 0.0) ** 2
    z0_f = float(welch_z0)
    z_gate = jnp.ones_like(z2) if z0_f <= 0.0 else (z2 / (z2 + z0_f * z0_f))
    gamma_purif = valid_ok * ess_ok * j_pen * z_gate

    # 5. Dual-KL God Equation sigma* (floor -60 keeps sigma* > 0 on all act_ok) + KataGo w_surp
    q_center = q_completed - jnp.sum(pi * q_completed, axis=-1, keepdims=True)
    q_scaled = ((c_q * gamma_purif)[:, None] * q_center) / tb_g[:, None]
    god_sc = jnp.where(act_ok, prior_mix + q_scaled, _NEG_INF_MASK)
    ex_g = jnp.where(
        act_ok, jnp.exp(jnp.maximum(god_sc - jnp.max(god_sc, -1, keepdims=True), -60.0)), 0.0
    )
    se_g = jnp.maximum(jnp.sum(ex_g, -1, keepdims=True), 1.0e-30)
    sigma_star = jnp.where(act_ok, ex_g / se_g, 0.0)

    if cert_top_mask is not None:
        ct_ok = cert_top_mask.astype(jnp.bool_) & valid
        ct_oh = jax.nn.one_hot(jnp.argmax(ct_ok.astype(jnp.int32), -1), k_max, dtype=jnp.float32)
        sigma_star = jnp.where(jnp.any(ct_ok, -1, keepdims=True), ct_oh, sigma_star)

    best_idx = jnp.argmax(jnp.where(valid, sigma_star, -1.0), axis=-1).astype(jnp.int32)
    override_mask = (lc >= 2) & (best_idx != prior_best)
    sig_pos = act_ok & (sigma_star > 0.0)
    log_sig = jnp.log(jnp.where(sig_pos, sigma_star, 1.0))
    kl_surp = jnp.maximum(
        jnp.sum(jnp.where(sig_pos, sigma_star * (log_sig - log_pi), 0.0), -1), 0.0
    )
    w_raw = surp_floor + (1.0 - surp_floor) * (kl_surp / 0.15)
    w_surp = jnp.where(lc >= 2, jnp.clip(w_raw, surp_floor, surp_cap), 0.0)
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-row analytical `srkl_w * SRKL(alpha) + skl_w * SKL(alpha)` for `[B, K]` dense logits.

    When `ts_override_fkl=True`, rows where search discovers a low-probability action
    (`tgt_t1 != act_t1` and `q[row, tgt_t1] < ts_pi_thresh`) are routed to clipped forward KL
    `1.0 * KL(p || q)` so reverse-KL vanishing gradients cannot stall discovery revival.
    Returns `(per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1)` with `stop_gradient(sigma_star)`
    and 100% NaN-safe finite masking on padded invalid action slots.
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
    per_row, srkl_row, skl_row, row_ok, act_t1, tgt_t1 = opd_skew_kl_per_row(
        actor_logits,
        sigma_star,
        lc,
        alpha=alpha,
        srkl_weight=srkl_weight,
        skl_weight=skl_weight,
        clip_log_ratio=clip_log_ratio,
        ts_override_fkl=ts_override_fkl,
        ts_pi_thresh=ts_pi_thresh,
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
        masked_lg = jnp.where(valid, actor_logits.astype(jnp.float32), jnp.float32(_NEG_INF_MASK))
        q_prob = jnp.where(valid, jax.nn.softmax(masked_lg, axis=-1), 0.0)
        q_at_tgt = lax.stop_gradient(
            jnp.take_along_axis(q_prob, tgt_t1[..., None], axis=-1)[..., 0]
        )
        is_disc = row_ok & (tgt_t1 != act_t1) & (q_at_tgt < jnp.float32(ts_pi_thresh))
        telemetry["opd_ts_fkl_rate"] = jnp.sum(w * is_disc.astype(jnp.float32)) * inv_w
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
