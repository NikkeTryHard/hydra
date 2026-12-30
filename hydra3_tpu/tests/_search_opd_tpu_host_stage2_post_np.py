from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_ANKAN,
        KIND_DISCARD,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_ANKAN,
        KIND_DISCARD,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        np,
    )


def test_w6c_host_stage2_post_np_parity() -> None:
    """Verify _run_stage2_post_np matches JAX _stage2_post_jit (<1e-5) in welch_z & sparta_ev."""
    rng = np.random.default_rng(20261219)
    g_sz, k1, k2 = 12, 16, 8
    lc = rng.integers(3, 10, size=(g_sz,), dtype=np.int32)
    lg = rng.normal(scale=1.1, size=(g_sz, MAX_ACTIONS_BK)).astype(np.float32)
    eq_lg = rng.normal(scale=1.0, size=(g_sz, MAX_ACTIONS_BK)).astype(np.float32)
    desc = np.zeros((g_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for g_i in range(g_sz):
        desc[g_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    # Inject same-tile (DISCARD, TSUMOGIRI) twins on rows 0..2, Ankan on row 3, CertBottom/CertTop on 4..5.
    for g_i in range(3):
        desc[g_i, 1, DESC_COL_KIND] = KIND_TSUMOGIRI
        desc[g_i, 1, DESC_COL_PRIMARY_FACE] = desc[g_i, 0, DESC_COL_PRIMARY_FACE]
    desc[3, 1, DESC_COL_KIND] = KIND_ANKAN
    desc[4, 2, DESC_COL_KIND] = KIND_TSUMO
    desc[5, 1, DESC_COL_KIND] = KIND_RON

    q_priv = rng.normal(scale=0.18, size=(g_sz, k1, MAX_ACTIONS_BK)).astype(np.float32)
    u_leaf = q_priv[:, :k2, :] + rng.normal(scale=0.06, size=(g_sz, k2, MAX_ACTIONS_BK)).astype(
        np.float32
    )
    # Give several rows strong clear edges so both modes produce mix of overrides & holds.
    u_leaf[0, :, 2] += 0.14
    u_leaf[1, [0, 2], 2] += 0.28
    u_leaf[6, :, 1] += 0.04
    u_leaf[7, :, 1] += 0.012
    lg[0, 0], lg[0, 2] = 0.2, 0.0
    lg[1, 0], lg[1, 2] = 0.2, 0.0
    lg[6, 0], lg[6, 1] = 0.3, 0.1
    lg[7, 0], lg[7, 1] = 0.3, 0.1

    ll = rng.normal(scale=0.8, size=(g_sz, k1)).astype(np.float32)
    wv = (rng.uniform(size=(g_sz, k1)) > 0.08).astype(np.uint8)
    wv[:, :4] = 1
    w_norm, ess_r, v_frac = eval_search_tpu._compute_ess_bayes_weights_np(ll, wv, 0.45)

    valid_m = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    sl_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sl_m[:, :3] = True
    sl_m &= valid_m
    cb_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    cb_m[4, 2] = True
    ct_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    ct_m[5, 1] = True
    lat_m = rng.uniform(size=(g_sz, k2, MAX_ACTIONS_BK)) > 0.4
    di_bk = (rng.uniform(0.0, 0.12, size=(g_sz, MAX_ACTIONS_BK)) * valid_m).astype(np.float32)
    top2_s = np.array([g_i % 2 == 0 for g_i in range(g_sz)], dtype=np.bool_)
    sash_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sash_m[8, 1] = True
    tact_h = np.array([g_i in (1, 7, 9) for g_i in range(g_sz)], dtype=np.bool_)
    tau_arr = np.where(tact_h, np.float32(0.030), np.float32(0.035))

    _, _, _, stage2_post_jit = eval_search_tpu._get_search_jits()
    esc_pad = jnp.arange(g_sz, dtype=jnp.int32)

    for sparta_mode in (False, True):
        for blend_val, obs_k in ((1.0, 0), (0.65, 3)):
            np_out = eval_search_tpu._run_stage2_post_np(
                lg,
                lc,
                q_priv,
                w_norm,
                ess_r,
                v_frac,
                shortlist_mask=sl_m,
                u_leaf=u_leaf,
                q_1ply=q_priv[:, :k2, :],
                eq_logits=eq_lg,
                cert_bottom_mask=cb_m,
                cert_top_mask=ct_m,
                desc_bk=desc,
                leaf_latched=lat_m,
                dealin_probs_bk=di_bk,
                hero_top2_south=top2_s,
                is_sashikomi=sash_m,
                is_tactical_high=tact_h,
                tau_opd=tau_arr,
                beta_eq=0.010,
                c_q=0.90,
                sigma_epi=0.006,
                welch_z0=0.85,
                stage2_rollout_blend=blend_val,
                mfmc_gamma_min=0.60,
                mfmc_gamma_max=0.90,
                allow_self_eq=False,
                enable_safety_guard=True,
                use_split_half_guard=True,
                guard_z_min=1.50,
                guard_min_pi=0.08,
                di_guard_delta=0.015,
                di_guard_z_min=2.00,
                sparta_ev_mode=sparta_mode,
                sparta_dq_min=0.015,
                sparta_dq_min_tactical=0.010,
                obscuro_k=obs_k,
                obscuro_min_p=0.05,
            )
            jit_out = stage2_post_jit(
                esc_pad,
                jnp.asarray(lg),
                jnp.asarray(eq_lg),
                jnp.asarray(lc),
                jnp.asarray(desc),
                jnp.asarray(q_priv),
                jnp.asarray(w_norm),
                jnp.asarray(ess_r),
                jnp.asarray(v_frac),
                jnp.asarray(cb_m),
                jnp.asarray(ct_m),
                jnp.asarray(tau_arr),
                jnp.asarray(sl_m),
                jnp.asarray(u_leaf),
                jnp.asarray(lat_m),
                None,
                None,
                jnp.asarray(di_bk),
                jnp.asarray(top2_s),
                jnp.asarray(sash_m),
                jnp.asarray(tact_h),
                beta_mag=0.010,
                c_q=0.90,
                sigma_epi=0.006,
                welch_z0=0.85,
                obscuro_k=obs_k,
                obscuro_min_p=0.05,
                stage2_rollout_blend=blend_val,
                mfmc_gamma_max=0.90,
                allow_self_eq=False,
                enable_safety_guard=True,
                use_split_half_guard=True,
                guard_z_min=1.50,
                guard_min_pi=0.08,
                di_guard_delta=0.015,
                di_guard_z_min=2.00,
                sparta_ev_mode=sparta_mode,
                sparta_dq_min=0.015,
                sparta_dq_min_tactical=0.010,
            )
            ref_tgt = compute_purified_search_target(
                jnp.asarray(lg),
                jnp.asarray(lc),
                jnp.asarray(q_priv),
                jnp.asarray(w_norm),
                jnp.asarray(ess_r),
                jnp.asarray(v_frac),
                shortlist_mask=jnp.asarray(sl_m),
                u_leaf=jnp.asarray(u_leaf),
                q_1ply=jnp.asarray(q_priv[:, :k2, :]),
                eq_logits=jnp.asarray(eq_lg),
                cert_bottom_mask=jnp.asarray(cb_m),
                cert_top_mask=jnp.asarray(ct_m),
                desc_bk=jnp.asarray(desc),
                leaf_latched=jnp.asarray(lat_m),
                dealin_probs_bk=jnp.asarray(di_bk),
                hero_top2_south=jnp.asarray(top2_s),
                is_sashikomi=jnp.asarray(sash_m),
                is_tactical_high=jnp.asarray(tact_h),
                tau_opd=jnp.asarray(tau_arr),
                beta_eq=0.010,
                c_q=0.90,
                sigma_epi=0.006,
                welch_z0=0.85,
                stage2_rollout_blend=blend_val,
                mfmc_gamma_min=0.60,
                mfmc_gamma_max=0.90,
                allow_self_eq=False,
                enable_safety_guard=True,
                use_split_half_guard=True,
                guard_z_min=1.50,
                guard_min_pi=0.08,
                di_guard_delta=0.015,
                di_guard_z_min=2.00,
                sparta_ev_mode=sparta_mode,
                sparta_dq_min=0.015,
                sparta_dq_min_tactical=0.010,
            )
            j_best, j_ov, j_jen, j_gam, j_z, j_q = [np.asarray(x) for x in jit_out]
            rows_g = np.arange(g_sz, dtype=np.int32)
            act_ok = valid_m & (~cb_m)
            prior_b = np.argmax(np.where(act_ok, lg, np.float32(-1.0e30)), axis=-1).astype(np.int32)
            assert np.array_equal(np_out["best_action"], j_best), (
                f"sparta={sparta_mode} blend={blend_val} obs={obs_k}: best mismatch"
            )
            assert np.array_equal(np_out["override"], j_ov)
            assert float(np.max(np.abs(np_out["q_cand"] - j_q[rows_g, j_best]))) < 1.0e-5
            assert float(np.max(np.abs(np_out["q_base"] - j_q[rows_g, prior_b]))) < 1.0e-5
            assert float(np.max(np.abs(np_out["q_completed"] - j_q))) < 1.0e-5
            assert float(np.max(np.abs(np_out["z_crn"] - j_z))) < 1.0e-5
            assert float(np.max(np.abs(np_out["gamma"] - j_gam))) < 1.0e-5
            assert float(np.max(np.abs(np_out["delta_jensen"] - j_jen))) < 1.0e-5
            assert (
                float(np.max(np.abs(np_out["sigma_star"] - np.asarray(ref_tgt.sigma_star))))
                < 1.0e-5
            )
