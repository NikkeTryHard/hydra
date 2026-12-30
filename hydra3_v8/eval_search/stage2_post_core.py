"""Pure-NumPy Stage-2 post-reduction mirror for host search scoring."""

from __future__ import annotations

import numpy as np

from hydra3_v8.eval_search.planning import (
    _masked_log_softmax_probs_np,
    _purify_hard_topk_support_np,
    _soft_value_star_np,
    _weighted_pair_var_np,
)
from hydra3_v8.eval_search.search_inputs import Stage2PostInputs
from hydra3_v8.eval_search.stage2_guard import _stage2_guard_best_idx


def _run_stage2_post_np_impl(inputs: Stage2PostInputs) -> dict[str, np.ndarray]:
    """H4 pure vectorized NumPy mirror of `compute_purified_search_target` + Obscuro top-k.

    Eliminates the 17-tensor H2D + D2H stall for the sub-0.1ms Stage-2 post-reduction while
    matching JAX `_stage2_post_jit` within `< 1e-5` across both `welch_z` and `sparta_ev` modes.
    """

    actor_logits = inputs.actor_logits
    legal_counts = inputs.legal_counts
    q_priv_0 = inputs.q_priv_0
    w_norm = inputs.w_norm
    ess_ratio = inputs.ess_ratio
    valid_frac = inputs.valid_frac
    shortlist_mask = inputs.shortlist_mask
    u_leaf = inputs.u_leaf
    q_1ply = inputs.q_1ply
    eq_logits = inputs.eq_logits
    cert_bottom_mask = inputs.cert_bottom_mask
    cert_top_mask = inputs.cert_top_mask
    desc_bk = inputs.desc_bk
    leaf_latched = inputs.leaf_latched
    w_norm_s2 = inputs.w_norm_s2
    dealin_probs_bk = inputs.dealin_probs_bk
    hero_top2_south = inputs.hero_top2_south
    is_sashikomi = inputs.is_sashikomi
    is_tactical_high = inputs.is_tactical_high
    tau_opd = inputs.tau_opd
    beta_eq = inputs.beta_eq
    c_q = inputs.c_q
    valid_min_frac = inputs.valid_min_frac
    ess_min_ratio = inputs.ess_min_ratio
    jensen_thresh = inputs.jensen_thresh
    jensen_scale = inputs.jensen_scale
    welch_z0 = inputs.welch_z0
    sigma_epi = inputs.sigma_epi
    surp_floor = inputs.surp_floor
    surp_cap = inputs.surp_cap
    stage2_rollout_blend = inputs.stage2_rollout_blend
    mfmc_gamma_min = inputs.mfmc_gamma_min
    mfmc_gamma_max = inputs.mfmc_gamma_max
    allow_self_eq = inputs.allow_self_eq
    enable_safety_guard = inputs.enable_safety_guard
    use_safety_guard = inputs.use_safety_guard
    use_split_half_guard = inputs.use_split_half_guard
    guard_z_min = inputs.guard_z_min
    guard_min_pi = inputs.guard_min_pi
    guard_exempt_min_pi = inputs.guard_exempt_min_pi
    di_drop_exempt_delta = inputs.di_drop_exempt_delta
    guard_kan_min_pi = inputs.guard_kan_min_pi
    guard_kan_z_min = inputs.guard_kan_z_min
    guard_blueprint_veto_pi = inputs.guard_blueprint_veto_pi
    guard_blueprint_veto_z = inputs.guard_blueprint_veto_z
    di_guard_delta = inputs.di_guard_delta
    di_guard_z_min = inputs.di_guard_z_min
    sparta_ev_mode = inputs.sparta_ev_mode
    sparta_dq_min = inputs.sparta_dq_min
    sparta_dq_min_tactical = inputs.sparta_dq_min_tactical
    sparta_z_min = inputs.sparta_z_min
    sparta_risky_di_dq_min = inputs.sparta_risky_di_dq_min
    sparta_risky_di_z_min = inputs.sparta_risky_di_z_min
    obscuro_k = inputs.obscuro_k
    obscuro_min_p = inputs.obscuro_min_p
    skip_stage1_privq = inputs.skip_stage1_privq
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        KIND_TSUMOGIRI,
    )

    if float(beta_eq) > 0.0 and eq_logits is None and not allow_self_eq:
        raise ValueError(
            "_run_stage2_post_np: beta_eq > 0 requires explicit eq_logits "
            "(or beta_eq=0.0 / allow_self_eq=True)."
        )

    q0_absent_static = (q_priv_0 is None) or bool(skip_stage1_privq)
    if q_priv_0 is None:
        if u_leaf is None:
            raise ValueError("_run_stage2_post_np: q_priv_0 and u_leaf cannot both be None")
        q0_f = np.zeros_like(np.asarray(u_leaf, dtype=np.float32), dtype=np.float32)
    else:
        q0_f = np.asarray(q_priv_0, dtype=np.float32)
    g_sz, k1_worlds, k_max = int(q0_f.shape[0]), int(q0_f.shape[1]), int(q0_f.shape[2])
    if g_sz == 0:
        z_i = np.zeros((0,), dtype=np.int32)
        z_b = np.zeros((0,), dtype=np.bool_)
        z_f = np.zeros((0,), dtype=np.float32)
        z_fk = np.zeros((0, k_max), dtype=np.float32)
        return {
            "best_action": z_i,
            "override": z_b,
            "override_mask": z_b,
            "guard_rejected": z_b,
            "dq_gain": z_f,
            "delta_jensen": z_f,
            "gamma": z_f,
            "z_crn": z_f,
            "q_completed": z_fk,
            "q_cand": z_f,
            "q_base": z_f,
            "sigma_star": z_fk,
            "w_surp": z_f,
        }

    neg_inf = np.float32(-1.0e30)
    lc = np.asarray(legal_counts, dtype=np.int32)
    k_ar = np.arange(k_max, dtype=np.int32)
    valid = k_ar[None, :] < lc[:, None]
    lg = np.asarray(actor_logits, dtype=np.float32)
    eq_f = lg if eq_logits is None else np.asarray(eq_logits, dtype=np.float32)
    w_f = np.asarray(w_norm, dtype=np.float32)

    if cert_bottom_mask is not None:
        raw_cb = np.asarray(cert_bottom_mask, dtype=np.bool_) & valid & (lc[:, None] >= 2)
        suppress_cb = raw_cb & np.any(valid & (~raw_cb), axis=-1, keepdims=True)
    else:
        suppress_cb = np.zeros((g_sz, k_max), dtype=np.bool_)
    act_ok = valid & (~suppress_cb)

    log_pi, pi = _masked_log_softmax_probs_np(lg, act_ok)
    prior_best = np.argmax(np.where(act_ok, lg, neg_inf), axis=-1).astype(np.int32)

    desc_np = None if desc_bk is None else np.asarray(desc_bk, dtype=np.int8)
    is_twin_ij: np.ndarray | None = None
    is_dup_twin: np.ndarray | None = None
    if desc_np is not None:
        kind = desc_np[:, :, DESC_COL_KIND].astype(np.int32)
        face = desc_np[:, :, DESC_COL_PRIMARY_FACE].astype(np.int32)
        red = desc_np[:, :, DESC_COL_PRIMARY_RED].astype(np.int32)
        opp_kind = ((kind[:, :, None] == KIND_DISCARD) & (kind[:, None, :] == KIND_TSUMOGIRI)) | (
            (kind[:, :, None] == KIND_TSUMOGIRI) & (kind[:, None, :] == KIND_DISCARD)
        )
        same_tile = (
            (face[:, :, None] >= 0)
            & (face[:, :, None] == face[:, None, :])
            & (red[:, :, None] == red[:, None, :])
        )
        is_twin_ij = act_ok[:, :, None] & act_ok[:, None, :] & opp_kind & same_tile
        other_beats = (lg[:, None, :] > lg[:, :, None]) | (
            (lg[:, None, :] == lg[:, :, None]) & (k_ar[None, None, :] < k_ar[None, :, None])
        )
        is_dup_twin = np.any(is_twin_ij & other_beats, axis=-1)
        act_canon = act_ok & (~is_dup_twin)

        def _merge_twins(arr_gk: np.ndarray) -> np.ndarray:
            assert is_twin_ij is not None and is_dup_twin is not None
            dup_match = is_twin_ij & act_canon[:, :, None] & is_dup_twin[:, None, :]
            has_dup = np.any(dup_match, axis=-1)
            dup_idx = np.argmax(dup_match.astype(np.int32), axis=-1)
            dup_lg = np.take_along_axis(arr_gk, dup_idx, axis=-1)
            safe_dup = np.where(has_dup, dup_lg, neg_inf)
            return np.where(has_dup, np.logaddexp(arr_gk, safe_dup), arr_gk).astype(np.float32)

        lg_merged = _merge_twins(lg)
        log_pi_c, pi_canon = _masked_log_softmax_probs_np(lg_merged, act_canon)
        if eq_logits is not None:
            log_eq_c, _ = _masked_log_softmax_probs_np(_merge_twins(eq_f), act_canon)
        else:
            log_eq_c = log_pi_c
    else:
        act_canon = act_ok
        log_pi_c, pi_canon = log_pi, pi
        log_eq_c = (
            _masked_log_softmax_probs_np(eq_f, act_canon)[0] if eq_logits is not None else log_pi_c
        )

    q_bar_0 = np.where(valid, np.einsum("gk,gka->ga", w_f, q0_f), np.float32(0.0)).astype(
        np.float32
    )
    has_worlds_s1 = np.sum(w_f, axis=-1) > np.float32(0.5)
    sum_w2_s1 = np.sum(w_f * w_f, axis=-1).astype(np.float32)

    use_mfmc_s1_var = False
    gamma_mfmc_ga = np.ones((g_sz, k_max), dtype=np.float32)

    if u_leaf is not None:
        u_leaf_f = np.asarray(u_leaf, dtype=np.float32)
        k2_worlds = int(u_leaf_f.shape[1])
        if k2_worlds > k1_worlds:
            raise ValueError(f"u_leaf K_2={k2_worlds} exceeds q_priv_0 K_1={k1_worlds}")
        if w_norm_s2 is not None:
            w_s2 = np.asarray(w_norm_s2, dtype=np.float32)
        elif k2_worlds == k1_worlds:
            w_s2 = w_f
        else:
            w_sub = w_f[:, :k2_worlds]
            ws = np.sum(w_sub, axis=-1, keepdims=True)
            w_s2 = np.where(
                ws > np.float32(1.0e-30),
                w_sub / np.maximum(ws, np.float32(1.0e-30)),
                np.float32(0.0),
            ).astype(np.float32)
        has_worlds = np.sum(w_s2, axis=-1) > np.float32(0.5)
        sum_w2 = np.sum(w_s2 * w_s2, axis=-1).astype(np.float32)
        n_ess = np.where(
            has_worlds & (sum_w2 > np.float32(1.0e-30)),
            np.float32(1.0) / np.maximum(sum_w2, np.float32(1.0e-30)),
            np.float32(0.0),
        ).astype(np.float32)

        in_s = (
            valid
            if shortlist_mask is None
            else (np.asarray(shortlist_mask, dtype=np.bool_) & valid)
        )
        q0_s2 = q0_f[:, :k2_worlds, :]
        q0_absent_g = (
            np.ones((g_sz,), dtype=np.bool_)
            if q0_absent_static
            else (
                np.max(np.abs(np.where(valid[:, None, :], q0_f, np.float32(0.0))), axis=(1, 2))
                <= np.float32(1.0e-12)
            )
        )
        q_base_3d = q0_s2 if q_1ply is None else np.asarray(q_1ply, dtype=np.float32)
        alpha_blend = min(max(float(stage2_rollout_blend), 0.0), 1.0)
        if alpha_blend < 1.0 and not q0_absent_static:
            a_f = np.float32(alpha_blend)
            u_blended = ((np.float32(1.0) - a_f) * q_base_3d + a_f * u_leaf_f).astype(np.float32)
            if leaf_latched is not None:
                u_leaf_eff = np.where(
                    np.asarray(leaf_latched, dtype=np.bool_), u_leaf_f, u_blended
                ).astype(np.float32)
            else:
                u_leaf_eff = u_blended
        else:
            u_leaf_eff = u_leaf_f

        is_nested_mfmc = (k1_worlds > k2_worlds) or (q_1ply is not None)
        g_hi_py = 0.0 if q0_absent_static else min(max(float(mfmc_gamma_max), 0.0), 1.0)
        g_lo_py = min(max(float(mfmc_gamma_min), 0.0), g_hi_py)
        g_lo = np.float32(g_lo_py)
        g_hi = np.float32(g_hi_py)
        g_mid = np.float32(0.5) * (g_lo + g_hi)
        if g_hi_py <= 0.0:
            gamma_mfmc_ga = np.zeros((g_sz, k_max), dtype=np.float32)
            q_w_cv = u_leaf_eff
            q_cv = np.einsum("gk,gka->ga", w_s2, u_leaf_eff).astype(np.float32)
        elif is_nested_mfmc:
            use_mfmc_s1_var = k1_worlds > k2_worlds
            if k2_worlds >= 4:
                k_ar2 = np.arange(k2_worlds, dtype=np.int32)
                k_valid2 = w_s2 > np.float32(0.0)
                m0 = (((k_ar2 & 1) == 0)[None, :] & k_valid2).astype(np.float32)
                m1 = (((k_ar2 & 1) == 1)[None, :] & k_valid2).astype(np.float32)

                def _split_gamma_np(h_mask: np.ndarray) -> np.ndarray:
                    wh = (w_s2 * h_mask).astype(np.float32)
                    wh_s = np.sum(wh, axis=-1, keepdims=True)
                    wn = np.where(
                        wh_s > np.float32(1.0e-30),
                        wh / np.maximum(wh_s, np.float32(1.0e-30)),
                        np.float32(0.0),
                    ).astype(np.float32)
                    mu_u = np.einsum("gk,gka->ga", wn, u_leaf_eff).astype(np.float32)
                    mu_q = np.einsum("gk,gka->ga", wn, q_base_3d).astype(np.float32)
                    du = u_leaf_eff - mu_u[:, None, :]
                    dq = q_base_3d - mu_q[:, None, :]
                    cov_uq = np.einsum("gk,gka->ga", wn, du * dq).astype(np.float32)
                    var_q = np.einsum("gk,gka->ga", wn, dq * dq).astype(np.float32)
                    raw_g = np.where(
                        (wh_s > np.float32(1.0e-12)) & (var_q > np.float32(1.0e-6)),
                        cov_uq / np.maximum(var_q, np.float32(1.0e-6)),
                        g_mid,
                    )
                    return np.clip(raw_g, g_lo, g_hi).astype(np.float32)

                g_for_h0 = _split_gamma_np(m1)
                g_for_h1 = _split_gamma_np(m0)
                gamma_gka = np.where(
                    ((k_ar2 & 1) == 0)[None, :, None],
                    g_for_h0[:, None, :],
                    g_for_h1[:, None, :],
                ).astype(np.float32)
            else:
                gamma_gka = np.full((g_sz, k2_worlds, k_max), g_mid, dtype=np.float32)
            gamma_mfmc_ga = np.einsum("gk,gka->ga", w_s2, gamma_gka).astype(np.float32)
            q_w_cv = (u_leaf_eff + gamma_gka * (q_bar_0[:, None, :] - q_base_3d)).astype(np.float32)
            q_cv = np.einsum("gk,gka->ga", w_s2, q_w_cv).astype(np.float32)
        else:
            cv_diff = (u_leaf_eff - q_base_3d).astype(np.float32)
            q_cv = (q_bar_0 + np.einsum("gk,gka->ga", w_s2, cv_diff)).astype(np.float32)
            q_w_cv = (q0_s2 + cv_diff).astype(np.float32)

        pi_s_r = np.where(in_s, pi_canon, np.float32(0.0))
        pi_s_z = np.sum(pi_s_r, axis=-1, keepdims=True)
        n_s = np.maximum(np.sum(in_s.astype(np.float32), axis=-1, keepdims=True), np.float32(1.0))
        pi_s_norm = np.where(
            pi_s_z > np.float32(1.0e-12),
            pi_s_r / np.maximum(pi_s_z, np.float32(1.0e-30)),
            np.float32(1.0) / n_s,
        )
        pi_s = np.where(in_s, pi_s_norm, np.float32(0.0)).astype(np.float32)
        v_s_bar = np.sum(pi_s * q_cv, axis=-1).astype(np.float32)
        d_anc = np.sum(pi_s * (q_cv - q_bar_0), axis=-1).astype(np.float32)
        v_num = (np.sum(pi_canon * q_bar_0, axis=-1) + n_ess * v_s_bar).astype(np.float32)
        v_mix = (v_num / (np.float32(1.0) + n_ess)).astype(np.float32)
        q_unr_s1 = np.minimum(q_bar_0 + d_anc[:, None], v_mix[:, None]).astype(np.float32)
        q_unr = np.where(q0_absent_g[:, None], v_s_bar[:, None], q_unr_s1).astype(np.float32)
        has_s = np.any(in_s, axis=-1, keepdims=True)
        q_completed = np.where(
            valid, np.where(has_s, np.where(in_s, q_cv, q_unr), q_bar_0), np.float32(0.0)
        ).astype(np.float32)
        u_bar_s2 = np.einsum("gk,gka->ga", w_s2, u_leaf_eff).astype(np.float32)
        q_w_in_s = (u_leaf_eff + (q_cv - u_bar_s2)[:, None, :]).astype(np.float32)
        v_s_w = np.sum(pi_s[:, None, :] * q_w_in_s, axis=-1, keepdims=True).astype(np.float32)
        q_w_unr_s1 = (q0_s2 + (q_completed - q_bar_0)[:, None, :]).astype(np.float32)
        q_w_unr = np.where(q0_absent_g[:, None, None], v_s_w, q_w_unr_s1).astype(np.float32)
        q_w_jensen = np.where(in_s[:, None, :], q_w_in_s, q_w_unr).astype(np.float32)
        q_w_pair = (
            q_w_jensen
            if (not is_nested_mfmc or g_hi_py <= 0.0)
            else np.where(in_s[:, None, :], q_w_cv, q_w_unr).astype(np.float32)
        )
        w_eff = w_s2
        k_eff = k2_worlds
    else:
        has_worlds = has_worlds_s1
        sum_w2 = sum_w2_s1
        n_ess = np.where(
            has_worlds & (sum_w2 > np.float32(1.0e-30)),
            np.float32(1.0) / np.maximum(sum_w2, np.float32(1.0e-30)),
            np.float32(0.0),
        ).astype(np.float32)
        q_completed, q_w_jensen, q_w_pair = q_bar_0, q0_f, q0_f
        w_eff = w_f
        k_eff = k1_worlds

    tau_g = np.broadcast_to(np.asarray(tau_opd, dtype=np.float32), (g_sz,)).astype(np.float32)
    beta_g = np.full((g_sz,), max(float(beta_eq), 0.0), dtype=np.float32)
    tb_g = np.maximum(tau_g + beta_g, np.float32(1.0e-6)).astype(np.float32)
    prior_mix = ((tau_g / tb_g)[:, None] * log_pi_c + (beta_g / tb_g)[:, None] * log_eq_c).astype(
        np.float32
    )

    q_bar_j = np.einsum("gk,gka->ga", w_eff, q_w_jensen).astype(np.float32)
    v_god = _soft_value_star_np(q_bar_j, prior_mix, act_canon, tb_g[:, None])
    v_pw = _soft_value_star_np(
        q_w_jensen, prior_mix[:, None], act_canon[:, None], tb_g[:, None, None]
    )
    v_clair = np.where(has_worlds, np.einsum("gk,gk->g", w_eff, v_pw), v_god).astype(np.float32)
    delta_jensen = np.where(has_worlds, v_clair - v_god, np.float32(0.0)).astype(np.float32)

    q_best = np.argmax(np.where(act_canon, q_completed, neg_inf), axis=-1).astype(np.int32)
    not_best = act_canon & (k_ar[None, :] != q_best[:, None])
    second_best = np.argmax(np.where(not_best, q_completed, neg_inf), axis=-1).astype(np.int32)
    has_sec = np.any(not_best, axis=-1)
    ref_idx = np.where(q_best != prior_best, prior_best, np.where(has_sec, second_best, q_best))

    rows_g = np.arange(g_sz, dtype=np.int32)
    g_ar = rows_g[:, None]
    k_ar_eff = np.arange(k_eff, dtype=np.int32)[None, :]
    epi_var = np.float32(max(float(sigma_epi), 0.0) ** 2)

    def _pair_mu_se_np(
        idx_a: np.ndarray, idx_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d_ab = (
            q_w_pair[g_ar, k_ar_eff, idx_a[:, None]] - q_w_pair[g_ar, k_ar_eff, idx_b[:, None]]
        ).astype(np.float32)
        mu_ab, var_ab = _weighted_pair_var_np(d_ab, w_eff, sum_w2)
        if use_mfmc_s1_var:
            k_ar1 = np.arange(k1_worlds, dtype=np.int32)[None, :]
            ga_pair = np.float32(0.5) * (
                gamma_mfmc_ga[rows_g, idx_a] + gamma_mfmc_ga[rows_g, idx_b]
            )
            d_s1 = (q0_f[g_ar, k_ar1, idx_a[:, None]] - q0_f[g_ar, k_ar1, idx_b[:, None]]).astype(
                np.float32
            )
            _, var_s1 = _weighted_pair_var_np(d_s1, w_f, sum_w2_s1)
            var_ab = (var_ab + (ga_pair * ga_pair) * var_s1).astype(np.float32)
        se_eff = np.sqrt(np.maximum(var_ab, np.float32(0.0)) + epi_var).astype(np.float32)
        return mu_ab, se_eff, d_ab

    mu_d, se_d, _ = _pair_mu_se_np(q_best, ref_idx)
    z_raw = np.clip(
        mu_d / np.maximum(se_d, np.float32(1.0e-4)), np.float32(-50.0), np.float32(50.0)
    )
    z_crn = np.where(
        has_worlds & (lc >= 2) & (n_ess > np.float32(1.0)) & has_sec, z_raw, np.float32(0.0)
    ).astype(np.float32)

    valid_ok = (np.asarray(valid_frac, dtype=np.float32) >= np.float32(valid_min_frac)).astype(
        np.float32
    )
    ess_ok = (np.asarray(ess_ratio, dtype=np.float32) >= np.float32(ess_min_ratio)).astype(
        np.float32
    )
    j_exc = np.maximum(
        np.float32(0.0), np.maximum(delta_jensen, np.float32(0.0)) - np.float32(jensen_thresh)
    )
    j_pen = np.exp(-j_exc / np.float32(max(float(jensen_scale), 1.0e-6))).astype(np.float32)
    z2 = (np.maximum(z_crn, np.float32(0.0)) ** 2).astype(np.float32)
    z0_f = float(welch_z0)
    z_gate = (
        np.ones_like(z2, dtype=np.float32)
        if (bool(sparta_ev_mode) or z0_f <= 0.0)
        else (z2 / (z2 + np.float32(z0_f * z0_f))).astype(np.float32)
    )
    gamma_purif = (valid_ok * ess_ok * j_pen * z_gate).astype(np.float32)

    q_center = (q_completed - np.sum(pi_canon * q_completed, axis=-1, keepdims=True)).astype(
        np.float32
    )
    q_scaled = (((np.float32(c_q) * gamma_purif)[:, None] * q_center) / tb_g[:, None]).astype(
        np.float32
    )
    god_sc = np.where(act_canon, prior_mix + q_scaled, neg_inf).astype(np.float32)
    log_sig_dedup, sigma_dedup = _masked_log_softmax_probs_np(god_sc, act_canon)

    if is_twin_ij is not None and is_dup_twin is not None:
        canon_match = is_twin_ij & act_canon[:, None, :]
        has_canon_twin = np.any(canon_match, axis=-1)
        canon_twin_idx = np.argmax(canon_match.astype(np.int32), axis=-1)
        canon_of_slot = np.where(is_dup_twin & has_canon_twin, canon_twin_idx, k_ar[None, :])
        delta_c = np.where(act_canon, log_sig_dedup - log_pi_c, np.float32(0.0))
        delta_slot = np.take_along_axis(delta_c, canon_of_slot, axis=-1)
        _, sigma_star = _masked_log_softmax_probs_np(log_pi + delta_slot, act_ok)
    else:
        sigma_star = sigma_dedup

    cert_top_fired = np.zeros((g_sz,), dtype=np.bool_)
    if cert_top_mask is not None:
        ct_ok = np.asarray(cert_top_mask, dtype=np.bool_) & valid
        cert_top_fired = np.any(ct_ok, axis=-1)
        ct_idx = np.argmax(ct_ok.astype(np.int32), axis=-1)
        ct_oh = (k_ar[None, :] == ct_idx[:, None]).astype(np.float32)
        sigma_star = np.where(cert_top_fired[:, None], ct_oh, sigma_star).astype(np.float32)
        sigma_dedup = np.where(cert_top_fired[:, None], ct_oh, sigma_dedup).astype(np.float32)

    raw_best_god = np.argmax(
        np.where(act_canon | cert_top_fired[:, None], sigma_dedup, np.float32(-1.0)), axis=-1
    ).astype(np.int32)
    has_q_signal = np.any(act_canon & (np.abs(q_scaled) > np.float32(1.0e-7)), axis=-1)
    best_god = np.where(has_q_signal | cert_top_fired, raw_best_god, prior_best).astype(np.int32)

    is_nonrule_ov = (lc >= 2) & (best_god != prior_best) & (~cert_top_fired)
    safety_guard_on = bool(enable_safety_guard) and bool(use_safety_guard)
    best_idx = _stage2_guard_best_idx(
        safety_guard_on=safety_guard_on,
        sparta_ev_mode=bool(sparta_ev_mode),
        z0_f=z0_f,
        is_nonrule_ov=is_nonrule_ov,
        best_god=best_god,
        prior_best=prior_best,
        q_completed=q_completed,
        rows_g=rows_g,
        pi_canon=pi_canon,
        lc=lc,
        has_worlds=has_worlds,
        n_ess=n_ess,
        z_crn=z_crn,
        gamma_purif=gamma_purif,
        is_tactical_high=is_tactical_high,
        desc_np=desc_np,
        is_sashikomi=is_sashikomi,
        dealin_probs_bk=dealin_probs_bk,
        hero_top2_south=hero_top2_south,
        use_split_half_guard=bool(use_split_half_guard),
        k_eff=k_eff,
        k_ar_eff=k_ar_eff,
        w_eff=w_eff,
        pair_mu_se_fn=_pair_mu_se_np,
        sparta_dq_min=sparta_dq_min,
        sparta_dq_min_tactical=sparta_dq_min_tactical,
        sparta_z_min=sparta_z_min,
        sparta_risky_di_dq_min=sparta_risky_di_dq_min,
        sparta_risky_di_z_min=sparta_risky_di_z_min,
        guard_z_min=guard_z_min,
        guard_min_pi=guard_min_pi,
        guard_exempt_min_pi=guard_exempt_min_pi,
        di_drop_exempt_delta=di_drop_exempt_delta,
        guard_kan_min_pi=guard_kan_min_pi,
        guard_kan_z_min=guard_kan_z_min,
        guard_blueprint_veto_pi=guard_blueprint_veto_pi,
        guard_blueprint_veto_z=guard_blueprint_veto_z,
        di_guard_delta=di_guard_delta,
        di_guard_z_min=di_guard_z_min,
    )
    guard_rejected = (is_nonrule_ov & (best_idx == prior_best)).astype(np.bool_)
    override_mask = ((lc >= 2) & (best_idx != prior_best)).astype(np.bool_)
    sigma_star = np.where(guard_rejected[:, None], pi, sigma_star).astype(np.float32)
    dq_gain = (q_completed[rows_g, best_idx] - q_completed[rows_g, prior_best]).astype(np.float32)

    sig_pos = act_ok & (sigma_star > np.float32(0.0))
    log_sig = np.log(np.where(sig_pos, sigma_star, np.float32(1.0)))
    kl_surp = np.maximum(
        np.sum(np.where(sig_pos, sigma_star * (log_sig - log_pi), np.float32(0.0)), axis=-1),
        np.float32(0.0),
    )
    w_raw = np.float32(surp_floor) + np.float32(1.0 - surp_floor) * (kl_surp / np.float32(0.15))
    w_surp = np.where(
        (lc >= 2) & (~guard_rejected),
        np.clip(w_raw, np.float32(surp_floor), np.float32(surp_cap)),
        np.float32(0.0),
    ).astype(np.float32)

    if int(obscuro_k) > 0:
        sig_s2 = _purify_hard_topk_support_np(
            sigma_star, q_completed, lc, top_k=int(obscuro_k), min_prob=float(obscuro_min_p)
        )
        best_obs = np.argmax(np.where(valid, sig_s2, np.float32(-1.0)), axis=-1).astype(np.int32)
        best_action = np.where(override_mask, best_obs, best_idx).astype(np.int32)
    else:
        best_action = best_idx

    return {
        "best_action": best_action,
        "override": override_mask,
        "override_mask": override_mask,
        "guard_rejected": guard_rejected,
        "dq_gain": dq_gain,
        "delta_jensen": delta_jensen,
        "gamma": gamma_purif,
        "z_crn": z_crn,
        "q_completed": q_completed,
        "q_cand": q_completed[rows_g, best_action].astype(np.float32),
        "q_base": q_completed[rows_g, prior_best].astype(np.float32),
        "sigma_star": sigma_star,
        "w_surp": w_surp,
    }
