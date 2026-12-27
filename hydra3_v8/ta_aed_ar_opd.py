"""Tail-Aware Adaptive-Entropy Anchored-Residual On-Policy Distillation (TA-AED-AR-OPD).

Pure JAX (`jax.numpy` + `jax.nn`) implementation of Wave-96C Priority #1 and #4
mechanisms for S7-to-actor on-policy distillation in Hydra3 v8, backed 1:1 by
`experiments/lean/HydraProofs/V8Wave96FrontierMath.lean`:

  - Lean #153 (`TA-OPD`, arXiv:2608.14728): Virtual tail bin over `legal \\ S^k`
    yields `0 <= L_TA <= L_full` with `L_TA == 0` iff `p_S == q_S` and `p_tail == q_tail`.
  - Lean #154 (`AED`, arXiv:2608.14685): Zero-hyperparameter certainty tempering
    `lam = 1 - H(q) / log(|A_legal|)` equals `(1 - lam) D_KL(p || q_alpha) - (1 - lam) log Z`.
  - Lean #155 (`AR-OPD`, arXiv:2606.10385): Contractive anchored residual tilting
    bounds `|log(q_lam / pi_ref)| <= 2 * lam * c` and `D_KL(q_lam || pi_ref) <= 2 * lam * c`.
  - Lean #157 (`PIVOT` + `TPO` floor, arXiv:2609.35303 / 2604.06159): Variance-floored
    SNR `|Delta Q| / sqrt(sigma^2 + sigma_0^2)` prevents zero-variance blowup.
  - `IW-OPD` (arXiv:2606.22600), trajectory KL clipping (arXiv:2610.30844 Thm 3.2),
    and catastrophic-kyoku masking (arXiv:2610.03185).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

__all__ = [
    "TaAedArOpdConfig",
    "build_ar_opd_target",
    "compute_aed_certainty",
    "compute_iw_opd_prefix_weights",
    "compute_pivot_snr_weights",
    "ta_aed_ar_opd_trajectory_loss",
    "tail_aware_rkl_step",
]

_MASKED_LOG_PROB: float = -1.0e30
_LOG_PROB_FLOOR: float = -1.0e6
_AED_LAM_MAX: float = 1.0 - 1.0e-4
_UNSCORED_THRESHOLD: float = -1.0e20


@dataclass(frozen=True, slots=True)
class TaAedArOpdConfig:
    """Configuration for end-to-end TA-AED-AR-OPD trajectory distillation."""

    ar_lambda: float = 0.65
    ar_clip: float = 5.0
    use_aed: bool = True
    use_tail_bin: bool = True
    tail_prob_floor: float = 1.0e-4
    pivot_z_min: float = 0.0
    pivot_sigma0: float = 1.0e-3
    pivot_beta: float = 0.0
    iw_gamma: float = 0.5
    traj_kl_clip: float = 1.0
    mask_catastrophic: bool = True

    def __post_init__(self) -> None:
        checks = (
            (0.0 <= self.ar_lambda <= 1.0, f"ar_lambda must lie within 0..1, got {self.ar_lambda}"),
            (self.ar_clip >= 0.0, f"ar_clip must be >= 0, got {self.ar_clip}"),
            (
                0.0 < self.tail_prob_floor < 0.5,
                f"tail_prob_floor must lie within (0, 0.5), got {self.tail_prob_floor}",
            ),
            (self.pivot_z_min >= 0.0, f"pivot_z_min must be >= 0, got {self.pivot_z_min}"),
            (self.pivot_sigma0 > 0.0, f"pivot_sigma0 must be > 0, got {self.pivot_sigma0}"),
            (self.pivot_beta >= 0.0, f"pivot_beta must be >= 0, got {self.pivot_beta}"),
            (self.iw_gamma >= 0.0, f"iw_gamma must be >= 0, got {self.iw_gamma}"),
        )
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)


def _masked_log_softmax_and_probs(
    logits: jax.Array, mask: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Numerically safe masked log_softmax and softmax with zero NaN forward/VJP values."""
    dtype = jnp.result_type(logits, jnp.float32)
    x = jnp.asarray(logits, dtype=dtype)
    m = jnp.asarray(mask, dtype=jnp.bool_)
    safe_x = jnp.where(m, x, 0.0)
    raw_max = jnp.max(
        jnp.where(m, safe_x, jnp.asarray(-jnp.inf, dtype=dtype)), axis=-1, keepdims=True
    )
    # Shift invariance makes stop_gradient on the max shift exact while avoiding -inf VJP hazards.
    shift = jax.lax.stop_gradient(jnp.where(jnp.isfinite(raw_max), raw_max, 0.0))
    shifted = jnp.where(m, safe_x - shift, 0.0)
    exp_s = jnp.where(m, jnp.exp(shifted), 0.0)
    sum_exp = jnp.sum(exp_s, axis=-1, keepdims=True)
    has_mass = sum_exp > 0.0
    safe_sum = jnp.where(has_mass, sum_exp, 1.0)
    log_probs = jnp.where(m & has_mass, shifted - jnp.log(safe_sum), _MASKED_LOG_PROB)
    probs = jnp.where(m & has_mass, exp_s / safe_sum, 0.0)
    return log_probs, probs


def build_ar_opd_target(
    log_pi_ref: ArrayLike,
    log_q_search: ArrayLike,
    legal_mask: ArrayLike,
    *,
    ar_lambda: ArrayLike = 0.65,
    ar_clip: ArrayLike = 5.0,
) -> tuple[jax.Array, jax.Array]:
    """Construct contractive anchored-residual OPD target `(log_q_lam, q_lam)` (Lean #155).

    Guarantees `|log_q_lam - log_pi_ref| <= 2 * ar_lambda * ar_clip` on every legal action.
    """
    dtype = jnp.result_type(log_pi_ref, log_q_search, jnp.float32)
    mask = jnp.asarray(legal_mask, dtype=jnp.bool_)
    lam = jnp.asarray(ar_lambda, dtype=dtype)
    clip_val = jnp.asarray(ar_clip, dtype=dtype)
    log_ref, _ = _masked_log_softmax_and_probs(jnp.asarray(log_pi_ref, dtype=dtype), mask)
    log_search, _ = _masked_log_softmax_and_probs(jnp.asarray(log_q_search, dtype=dtype), mask)
    delta = jnp.clip(jnp.where(mask, log_search - log_ref, 0.0), -clip_val, clip_val)
    return _masked_log_softmax_and_probs(jnp.where(mask, log_ref + lam * delta, 0.0), mask)


def compute_aed_certainty(q_target: ArrayLike, legal_mask: ArrayLike) -> jax.Array:
    """Compute zero-hyperparameter AED certainty `lam = 1 - H(q) / log(|A_legal|)` (Lean #154).

    Returns `0.0` when `n_legal <= 1`, and clips to `[0.0, 1.0 - 1e-4]` for `n_legal >= 2`.
    """
    dtype = jnp.result_type(q_target, jnp.float32)
    q = jnp.asarray(q_target, dtype=dtype)
    mask = jnp.asarray(legal_mask, dtype=jnp.bool_)
    pos = mask & (q > 0.0)
    entropy = -jnp.sum(jnp.where(pos, q * jnp.log(jnp.where(pos, q, 1.0)), 0.0), axis=-1)
    n_legal = jnp.sum(mask.astype(dtype), axis=-1)
    has_choice = n_legal >= 2.0
    raw_lam = 1.0 - entropy / jnp.log(jnp.where(has_choice, n_legal, 2.0))
    return jnp.where(has_choice, jnp.clip(raw_lam, 0.0, _AED_LAM_MAX), 0.0)


def _aed_terms_on_partition(
    p_s: jax.Array,
    log_p_s: jax.Array,
    q_s: jax.Array,
    log_q_s: jax.Array,
    s_mask: jax.Array,
    tail: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    has_tail: jax.Array,
    any_valid: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute `(aed, aed_kl, cert_lam, one_minus_lam_log_z)` on `(S, tail)` partition."""
    dtype = p_s.dtype
    p_tail, log_p_tail, q_tail_in, log_q_tail_in = tail
    q_s_sg, log_q_s_sg = jax.lax.stop_gradient(q_s), jax.lax.stop_gradient(log_q_s)
    q_tail_sg, log_q_tail_sg = (
        jax.lax.stop_gradient(q_tail_in),
        jax.lax.stop_gradient(log_q_tail_in),
    )

    h_s = -jnp.sum(jnp.where(s_mask & (q_s_sg > 0.0), q_s_sg * log_q_s_sg, 0.0), axis=-1)
    h_tail = jnp.where(has_tail & (q_tail_sg > 0.0), -q_tail_sg * log_q_tail_sg, 0.0)
    n_bins = jnp.sum(s_mask.astype(dtype), axis=-1) + has_tail.astype(dtype)
    has_choice = n_bins >= 2.0
    raw_lam = 1.0 - (h_s + h_tail) / jnp.log(jnp.where(has_choice, n_bins, 2.0))
    cert_lam = jax.lax.stop_gradient(
        jnp.where(has_choice, jnp.clip(raw_lam, 0.0, _AED_LAM_MAX), 0.0)
    )
    oml = 1.0 - cert_lam

    p_pos = s_mask & (p_s > 0.0)
    slp, slq = jnp.where(p_pos, log_p_s, 0.0), jnp.where(p_pos, log_q_s_sg, 0.0)
    aed_term = -cert_lam[..., None] * slq + oml[..., None] * slp
    aed_s = jnp.sum(jnp.where(p_pos, p_s * aed_term, 0.0), axis=-1)
    aed_tail = jnp.where(has_tail, p_tail * (-cert_lam * log_q_tail_sg + oml * log_p_tail), 0.0)
    aed = jnp.where(any_valid, aed_s + aed_tail, 0.0)

    # Overflow/underflow-safe `(1 - lam) * log Z` with `alpha = lam / (1 - lam)`.
    alpha = cert_lam / oml
    m_s = jnp.max(jnp.where(s_mask, log_q_s_sg, jnp.asarray(-jnp.inf, dtype=dtype)), axis=-1)
    m_all = jnp.where(has_tail, jnp.maximum(m_s, log_q_tail_sg), m_s)
    m_safe = jnp.where(jnp.isfinite(m_all), m_all, 0.0)
    exp_q = jnp.exp(alpha[..., None] * (log_q_s_sg - m_safe[..., None]))
    z_s = jnp.sum(jnp.where(s_mask, exp_q, 0.0), axis=-1)
    z_shifted = z_s + jnp.where(has_tail, jnp.exp(alpha * (log_q_tail_sg - m_safe)), 0.0)
    safe_z = jnp.where(any_valid & (z_shifted > 0.0), z_shifted, 1.0)
    oml_log_z = jnp.where(any_valid, cert_lam * m_safe + oml * jnp.log(safe_z), 0.0)
    return aed, jnp.where(any_valid, aed + oml_log_z, 0.0), cert_lam, oml_log_z


def tail_aware_rkl_step(
    log_p_student: ArrayLike,
    log_q_target: ArrayLike,
    legal_mask: ArrayLike,
    searched_mask: ArrayLike | None = None,
    *,
    use_aed: bool = True,
    use_tail_bin: bool = True,
    tail_prob_floor: ArrayLike = 1.0e-4,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute per-step Tail-Aware RKL (`L_TA`, Lean #153) and AED (`L_AED`, Lean #154).

    When `searched_mask` is a strict subset of `legal_mask`, `use_tail_bin=True` collapses
    unsearched legal actions into one virtual tail bin `(p_tail, q_tail)`; `use_tail_bin=False`
    evaluates naive top-`k` renormalized RKL strictly on `S`.
    """
    dtype = jnp.result_type(log_p_student, log_q_target, jnp.float32)
    l_mask = jnp.asarray(legal_mask, dtype=jnp.bool_)
    floor = jnp.asarray(tail_prob_floor, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    if searched_mask is None:
        s_mask, u_mask, tail_mode = l_mask, jnp.zeros_like(l_mask), False
    else:
        s_mask = l_mask & jnp.asarray(searched_mask, dtype=jnp.bool_)
        u_mask = l_mask & (~s_mask)
        tail_mode = use_tail_bin

    log_q_in = jax.lax.stop_gradient(jnp.asarray(log_q_target, dtype=dtype))
    log_p_in = jnp.asarray(log_p_student, dtype=dtype)
    if searched_mask is not None and not use_tail_bin:
        log_p, p_probs = _masked_log_softmax_and_probs(log_p_in, s_mask)
        log_q_s, q_probs = _masked_log_softmax_and_probs(log_q_in, s_mask)
        any_valid = jnp.any(s_mask, axis=-1)
        has_tail = jnp.zeros_like(any_valid)
        p_tail = jnp.zeros_like(any_valid, dtype=dtype)
        q_tail = jnp.zeros_like(any_valid, dtype=dtype)
        log_p_tail, log_q_tail = zero, zero
    else:
        log_p, p_probs = _masked_log_softmax_and_probs(log_p_in, l_mask)
        any_valid = jnp.any(l_mask, axis=-1)
        has_tail = jnp.any(u_mask, axis=-1) if tail_mode else jnp.zeros_like(any_valid)

        # Support both full-legal log_q_target and partial top-k targets (`q_u == 0`).
        log_q_clamped = jnp.clip(log_q_in, _LOG_PROB_FLOOR, 10.0)
        q_s_raw = jnp.where(s_mask, jnp.exp(jnp.where(s_mask, log_q_clamped, 0.0)), 0.0)
        q_u_raw = jnp.where(u_mask, jnp.exp(jnp.where(u_mask, log_q_clamped, 0.0)), 0.0)
        q_s_sum, q_u_sum = jnp.sum(q_s_raw, axis=-1), jnp.sum(q_u_raw, axis=-1)
        is_part = has_tail & (q_u_sum <= 0.0) & (q_s_sum > 0.0) & (q_s_sum <= 1.0 + 1.0e-5)

        log_q_full, q_full = _masked_log_softmax_and_probs(log_q_in, l_mask)
        log_q_part = jnp.where(s_mask, jnp.clip(log_q_in, _LOG_PROB_FLOOR, 0.0), _MASKED_LOG_PROB)
        log_q_s = jnp.where(is_part[..., None], log_q_part, log_q_full)
        q_probs = jnp.where(is_part[..., None], q_s_raw, q_full)

        p_tail = jnp.where(has_tail, jnp.sum(jnp.where(u_mask, p_probs, 0.0), axis=-1), 0.0)
        q_tail_full = jnp.sum(jnp.where(u_mask, q_full, 0.0), axis=-1)
        q_tail = jnp.where(
            has_tail, jnp.where(is_part, jnp.maximum(1.0 - q_s_sum, 0.0), q_tail_full), 0.0
        )
        log_p_tail = jnp.log(jnp.clip(p_tail, floor, 1.0))
        log_q_tail = jnp.log(jnp.clip(q_tail, floor, 1.0))

    log_q_safe = jnp.where(s_mask, jnp.clip(log_q_s, _LOG_PROB_FLOOR, 0.0), 0.0)
    p_pos = s_mask & (p_probs > 0.0)
    diff_s = jnp.where(p_pos, log_p, 0.0) - jnp.where(p_pos, log_q_safe, 0.0)
    rkl_s = jnp.sum(jnp.where(p_pos, p_probs * diff_s, 0.0), axis=-1)
    rkl_tail = jnp.where(has_tail, p_tail * (log_p_tail - log_q_tail), 0.0)
    rkl = jnp.where(any_valid, rkl_s + rkl_tail, 0.0)

    tail_pack = (p_tail, log_p_tail, q_tail, log_q_tail)
    aed, aed_kl, cert_lam, oml_log_z = _aed_terms_on_partition(
        p_probs, log_p, q_probs, log_q_safe, s_mask, tail_pack, has_tail, any_valid
    )
    aux = {
        "rkl": rkl,
        "aed": aed,
        "aed_kl": aed_kl,
        "one_minus_lam_log_z": oml_log_z,
        "cert_lam": cert_lam,
        "p_tail": p_tail,
        "q_tail": q_tail,
        "has_tail": has_tail,
    }
    return (aed if use_aed else rkl), aux


def compute_iw_opd_prefix_weights(
    step_discrepancy: ArrayLike,
    valid_mask: ArrayLike,
    *,
    iw_gamma: ArrayLike = 0.5,
) -> jax.Array:
    """Compute IW-OPD prefix-compatibility weights `1 + gamma * (1 - cum_before / total_disc)`."""
    dtype = jnp.result_type(step_discrepancy, jnp.float32)
    valid = jnp.asarray(valid_mask, dtype=jnp.bool_)
    disc = jnp.where(valid, jnp.maximum(jnp.asarray(step_discrepancy, dtype=dtype), 0.0), 0.0)
    cum_incl = jnp.cumsum(disc, axis=-1)
    cum_before = jnp.concatenate([jnp.zeros_like(disc[..., :1]), cum_incl[..., :-1]], axis=-1)
    total_disc = jnp.sum(disc, axis=-1, keepdims=True)
    has_disc = total_disc > 0.0
    frac_before = jnp.clip(cum_before / jnp.where(has_disc, total_disc, 1.0), 0.0, 1.0)
    gamma = jnp.asarray(iw_gamma, dtype=dtype)
    raw_w = jnp.where(has_disc, 1.0 + gamma * (1.0 - frac_before), 1.0)
    return jnp.where(valid, raw_w, 0.0)


def compute_pivot_snr_weights(
    q_search_best: ArrayLike,
    q_search_base: ArrayLike,
    sigma_pair: ArrayLike,
    *,
    z_min: ArrayLike = 0.0,
    sigma0: ArrayLike = 1.0e-3,
    beta: ArrayLike = 0.0,
) -> jax.Array:
    """Compute PIVOT variance-floored SNR gate weights (Lean #157)."""
    dtype = jnp.result_type(q_search_best, q_search_base, sigma_pair, jnp.float32)
    delta_q = jnp.abs(
        jnp.asarray(q_search_best, dtype=dtype) - jnp.asarray(q_search_base, dtype=dtype)
    )
    sigma = jnp.maximum(jnp.asarray(sigma_pair, dtype=dtype), 0.0)
    s0 = jnp.asarray(sigma0, dtype=dtype)
    z = delta_q / jnp.sqrt(sigma * sigma + s0 * s0)
    z_thr = jnp.asarray(z_min, dtype=dtype)
    beta_arr = jnp.asarray(beta, dtype=dtype)
    smooth_w = jax.nn.sigmoid(jnp.where(beta_arr > 0.0, beta_arr, 1.0) * (z - z_thr))
    return jnp.where(beta_arr > 0.0, smooth_w, (z >= z_thr).astype(dtype))


def _as_batched(arr: ArrayLike, dtype: jnp.dtype, add_batch: bool) -> jax.Array:
    out = jnp.asarray(arr, dtype=dtype)
    return out[None, ...] if add_batch else out


def ta_aed_ar_opd_trajectory_loss(
    student_logits: ArrayLike,
    ref_logits: ArrayLike,
    search_log_probs: ArrayLike,
    legal_mask: ArrayLike,
    *,
    searched_mask: ArrayLike | None = None,
    step_valid_mask: ArrayLike | None = None,
    catastrophic_kyoku_mask: ArrayLike | None = None,
    pivot_weights: ArrayLike | None = None,
    cfg: TaAedArOpdConfig = TaAedArOpdConfig(),
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """End-to-end TA-AED-AR-OPD trajectory loss over `[B, T, A]` (or single `[T, A]`)."""
    dtype = jnp.result_type(student_logits, ref_logits, search_log_probs, jnp.float32)
    s_in = jnp.asarray(student_logits, dtype=dtype)
    if s_in.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [T, A] or 3D [B, T, A] logits, got shape {s_in.shape}")
    add_b = s_in.ndim == 2
    b_dtype = jnp.dtype(jnp.bool_)

    s_logits = s_in[None, ...] if add_b else s_in
    r_logits = _as_batched(ref_logits, dtype, add_b)
    q_in = _as_batched(search_log_probs, dtype, add_b)
    l_mask = _as_batched(legal_mask, b_dtype, add_b)
    sm_3d = None if searched_mask is None else _as_batched(searched_mask, b_dtype, add_b)
    sv_2d = None if step_valid_mask is None else _as_batched(step_valid_mask, b_dtype, add_b)
    piv_2d = None if pivot_weights is None else _as_batched(pivot_weights, dtype, add_b)
    cat_1d = (
        None
        if catastrophic_kyoku_mask is None
        else jnp.asarray(catastrophic_kyoku_mask, dtype=b_dtype).reshape((-1,))
    )

    any_legal = jnp.any(l_mask, axis=-1)
    step_valid = any_legal if sv_2d is None else (sv_2d & any_legal)
    log_p_student, _ = _masked_log_softmax_and_probs(s_logits, l_mask)
    log_pi_ref, _ = _masked_log_softmax_and_probs(jax.lax.stop_gradient(r_logits), l_mask)
    q_sg = jax.lax.stop_gradient(q_in)
    if sm_3d is not None:
        unscored_u = l_mask & (~sm_3d) & (q_sg <= _UNSCORED_THRESHOLD)
        q_filled = jnp.where(unscored_u, log_pi_ref, q_sg)
    else:
        q_filled = q_sg

    log_q_lam, _ = build_ar_opd_target(
        log_pi_ref, q_filled, l_mask, ar_lambda=cfg.ar_lambda, ar_clip=cfg.ar_clip
    )
    _, step_aux = tail_aware_rkl_step(
        log_p_student,
        log_q_lam,
        l_mask,
        searched_mask=sm_3d,
        use_aed=cfg.use_aed,
        use_tail_bin=cfg.use_tail_bin,
        tail_prob_floor=cfg.tail_prob_floor,
    )
    rkl_t = step_aux["rkl"]
    # Shifted AED objective `(1 - lam) * D_KL(p || q_alpha) >= 0` keeps exact AED gradients
    # while anchoring per-kyoku cumulative KL clipping to a clean zero baseline.
    obj_t = step_aux["aed_kl"] if cfg.use_aed else rkl_t

    iw_w = compute_iw_opd_prefix_weights(
        jax.lax.stop_gradient(rkl_t), step_valid, iw_gamma=cfg.iw_gamma
    )
    piv_w = (
        jnp.ones_like(rkl_t) if piv_2d is None else jax.lax.stop_gradient(jnp.maximum(piv_2d, 0.0))
    )
    step_w = jnp.where(step_valid, iw_w * piv_w, 0.0)

    traj_rkl_raw = jnp.sum(step_w * rkl_t, axis=-1)
    traj_obj_raw = jnp.sum(step_w * obj_t, axis=-1)
    clip_val = jnp.asarray(cfg.traj_kl_clip, dtype=dtype)
    do_clip = clip_val > 0.0
    traj_rkl_clip = jnp.where(do_clip, jnp.minimum(clip_val, traj_rkl_raw), traj_rkl_raw)
    traj_obj_clip = jnp.where(do_clip, jnp.minimum(clip_val, traj_obj_raw), traj_obj_raw)

    kyoku_valid = jnp.any(step_valid, axis=-1)
    kyoku_active = (
        (kyoku_valid & (~cat_1d)) if (cfg.mask_catastrophic and cat_1d is not None) else kyoku_valid
    )
    ka_f = kyoku_active.astype(dtype)
    n_act = jnp.sum(ka_f)
    safe_n_act = jnp.where(n_act > 0.0, n_act, 1.0)
    loss_scalar = jnp.sum(traj_obj_clip * ka_f) / safe_n_act

    act_step = step_valid & kyoku_active[:, None]
    act_f = act_step.astype(dtype)
    n_act_steps, n_val_steps = jnp.sum(act_f), jnp.sum(step_valid.astype(dtype))
    safe_n_steps = jnp.where(n_act_steps > 0.0, n_act_steps, 1.0)
    safe_n_val = jnp.where(n_val_steps > 0.0, n_val_steps, 1.0)
    ar_ratio = jnp.where(l_mask & act_step[:, :, None], jnp.abs(log_q_lam - log_pi_ref), 0.0)
    clip_hits = jnp.sum((do_clip & (traj_obj_raw > clip_val) & kyoku_active).astype(dtype))

    metrics = {
        "rkl_raw": jnp.sum(traj_rkl_raw * ka_f) / safe_n_act,
        "rkl_clipped": jnp.sum(traj_rkl_clip * ka_f) / safe_n_act,
        "obj_raw": jnp.sum(traj_obj_raw * ka_f) / safe_n_act,
        "mean_cert_lam": jnp.sum(step_aux["cert_lam"] * act_f) / safe_n_steps,
        "tail_mass_student": jnp.sum(step_aux["p_tail"] * act_f) / safe_n_steps,
        "tail_mass_target": jnp.sum(step_aux["q_tail"] * act_f) / safe_n_steps,
        "active_frac": jnp.sum((act_step & (step_w > 0.0)).astype(dtype)) / safe_n_val,
        "kyoku_active_frac": jnp.mean(ka_f),
        "ar_max_log_ratio": jnp.max(ar_ratio),
        "traj_clip_frac": clip_hits / safe_n_act,
    }
    return loss_scalar, metrics
