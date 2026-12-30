from __future__ import annotations

import jax
import jax.numpy as jnp

from .primitives import (
    _NEG_INF_MASK,
    DESC_COL_KIND,
    KIND_ANKAN,
    KIND_DISCARD,
    KIND_KAKAN,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    _masked_log_softmax_probs,
    _valid_mask,
    _weighted_pair_var,
)
from .target_types import (
    PurifiedSearchTarget,
    _merge_twin_logits,
    _pairwise_discard_twins,
    _soft_value_star,
)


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
