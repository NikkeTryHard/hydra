from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        compute_ess_bayes_weights,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        compute_ess_bayes_weights,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
    )


def test_rank2_infonce_unique_pps_ht_unbiased_and_ess_floor() -> None:
    """Verify Rank #2 Unique-PPS InfoNCE resampling: zero dupes, ESS floor, HT unbiasedness, edge cases."""
    rng = np.random.default_rng(20261220)
    g_sz, k_prop, k_out = 4, 192, 32
    w_in = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for g in range(g_sz):
        w_in[g, :, 0, 0] = np.arange(k_prop, dtype=np.uint8)
        w_in[g, :, 0, 1] = np.uint8(g)
    wv_in = np.ones((g_sz, k_prop), dtype=np.uint8)
    scores = rng.normal(0.0, 0.35, size=(g_sz, k_prop)).astype(np.float32)
    # Inject skewed spikes so raw ESS << 0.35 while retaining certainty-set worlds after tempering.
    scores[0, 0:3] = [8.2, 7.1, 6.2]
    scores[1, 10:14] = [7.8, 7.0, 6.4, 5.8]
    scores[2, 50:52] = [8.6, 6.8]
    scores[3, 20:23] = [8.0, 7.2, 6.1]
    wv_in[3, :12] = 0
    scores[3, :12] = 500.0

    # 1. Legacy mode (unique_pps=False, min_ess_frac=0.0): exact zero ll_out & bit-identity.
    w_leg, wv_leg, ll_leg, ess_leg = eval_search_tpu._infonce_systematic_resample_np(
        w_in, wv_in, scores, k_out=k_out, temp=1.0, seed=42, unique_pps=False, min_ess_frac=0.0
    )
    assert np.array_equal(ll_leg, np.zeros((g_sz, k_out), dtype=np.float32))
    assert np.all(wv_leg == 1)
    assert bool(np.all(ess_leg < 0.10)), f"Expected skewed raw ESS < 0.10, got {ess_leg}"
    assert int(np.min(w_leg[3, :, 0, 0])) >= 12

    # 2. Unique-PPS mode (unique_pps=True, min_ess_frac=0.35).
    min_ess = 0.35
    w_pps, wv_pps, ll_pps, ess_pps = eval_search_tpu._infonce_systematic_resample_np(
        w_in, wv_in, scores, k_out=k_out, temp=1.0, seed=42, unique_pps=True, min_ess_frac=min_ess
    )
    assert bool(np.all(wv_pps == 1))
    assert bool(np.all(np.isfinite(ll_pps))) and bool(np.all(np.isfinite(ess_pps)))
    for g in range(g_sz):
        idx_g = w_pps[g, :, 0, 0].astype(np.int64)
        # (a) Strictly unique indices (0 duplicates) and zero invalid selections.
        assert len(set(idx_g.tolist())) == k_out, f"Root {g}: duplicate worlds in {idx_g}"
        if g == 3:
            assert int(np.min(idx_g)) >= 12
        # (b) Tempered Kish-ESS meets floor.
        assert float(ess_pps[g]) >= 0.349, f"Root {g}: ess_frac={ess_pps[g]} < 0.349"
        # (c) Finite, non-constant log importance weights with normalized softmax == 1.0.
        ll_g = ll_pps[g].astype(np.float64)
        assert float(np.ptp(ll_g)) > 1.0e-3, f"Root {g}: expected non-constant ll_out, got {ll_g}"
        sm_g = np.exp(ll_g - float(np.max(ll_g)))
        sm_g /= float(np.sum(sm_g))
        assert abs(float(np.sum(sm_g)) - 1.0) < 1.0e-6
        assert abs(float(np.sum(np.exp(ll_g))) - 1.0) < 1.0e-5

    # (c) Unbiased Horvitz-Thompson expectation over 400 independent RNG draws.
    f_vals = 0.5 * np.sin(np.arange(k_prop, dtype=np.float64) * 0.23) + 0.5 * np.cos(
        np.arange(k_prop, dtype=np.float64) * 0.07
    )
    exact_exp = np.zeros((g_sz,), dtype=np.float64)
    for g in range(g_sz):
        valid_idx = np.flatnonzero(wv_in[g] > 0)
        s_v = scores[g, valid_idx].astype(np.float64)
        p_v, ess_r = eval_search_tpu._softmax_and_ess_f64(s_v, 1.0)
        if ess_r < min_ess:
            lo, hi = 1.0, 64.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if eval_search_tpu._softmax_and_ess_f64(s_v, mid)[1] >= min_ess:
                    hi = mid
                else:
                    lo = mid
            p_v, ess_r = eval_search_tpu._softmax_and_ess_f64(s_v, hi)
        assert abs(float(ess_pps[g]) - ess_r) < 1.0e-5
        exact_exp[g] = float(np.sum(p_v * f_vals[valid_idx]))

    n_draws = 400
    ht_sum = np.zeros((g_sz,), dtype=np.float64)
    for draw_i in range(n_draws):
        wd, wvd, lld, _ = eval_search_tpu._infonce_systematic_resample_np(
            w_in,
            wv_in,
            scores,
            k_out=k_out,
            temp=1.0,
            seed=10000 + draw_i * 7919,
            unique_pps=True,
            min_ess_frac=min_ess,
        )
        assert bool(np.all(wvd == 1))
        for g in range(g_sz):
            idx_g = wd[g, :, 0, 0].astype(np.int64)
            assert len(set(idx_g.tolist())) == k_out
            ll_g = lld[g].astype(np.float64)
            w_ht = np.exp(ll_g - float(np.max(ll_g)))
            w_ht /= float(np.sum(w_ht))
            ht_sum[g] += float(np.sum(w_ht * f_vals[idx_g]))

    ht_mean = ht_sum / float(n_draws)
    for g in range(g_sz):
        err = abs(float(ht_mean[g] - exact_exp[g]))
        assert err < 0.015, (
            f"Root {g}: HT mean={ht_mean[g]:.5f} vs exact={exact_exp[g]:.5f} (err={err:.5f})"
        )

    # (d) Edge cases: n_valid == 0 and n_valid == 5 < K_out=32 succeed cleanly with zero NaN/Inf.
    w_edge = w_in[:2].copy()
    wv_edge = np.zeros((2, k_prop), dtype=np.uint8)
    valid5 = [3, 17, 42, 99, 150]
    wv_edge[1, valid5] = 1
    sc_edge = scores[:2].copy()
    sc_edge[1, valid5] = [4.0, 1.5, 0.2, -0.5, -2.0]

    w_eo, wv_eo, ll_eo, ess_eo = eval_search_tpu._infonce_systematic_resample_np(
        w_edge,
        wv_edge,
        sc_edge,
        k_out=k_out,
        temp=1.0,
        seed=777,
        unique_pps=True,
        min_ess_frac=min_ess,
    )
    assert bool(np.all(np.isfinite(ll_eo))) and bool(np.all(np.isfinite(ess_eo)))
    assert bool(np.all(wv_eo[0] == 0)) and float(ess_eo[0]) == 0.0
    assert bool(np.all(wv_eo[1, :5] == 1)) and bool(np.all(wv_eo[1, 5:] == 0))
    assert w_eo[1, :5, 0, 0].astype(np.int64).tolist() == valid5
    assert float(ess_eo[1]) >= 0.349
    wn_e, er_e, vf_e = eval_search_tpu._compute_ess_bayes_weights_np(ll_eo, wv_eo, 0.45)
    assert bool(np.all(np.isfinite(wn_e))) and bool(np.all(np.isfinite(er_e)))
    assert bool(np.all(wn_e[0] == 0.0)) and float(vf_e[0]) == 0.0
    assert abs(float(np.sum(wn_e[1, :5])) - 1.0) < 1.0e-5 and bool(np.all(wn_e[1, 5:] == 0.0))

    # (e) P1-1: 1 < n_v <= k_o (n_v=12, k_o=32) hits min_ess_frac >= 0.349 (including extreme
    # spike requiring dynamic hi > 64 doubling) and downstream beta=1.0 HT normalization preserves
    # exact weights without target_ess_ratio=0.45 re-tempering distortion.
    valid12 = [2, 9, 17, 25, 40, 55, 71, 88, 102, 129, 150, 177]
    w_12_in = w_in[:2].copy()
    wv_12_in = np.zeros((2, k_prop), dtype=np.uint8)
    wv_12_in[:, valid12] = 1
    sc_12_in = np.zeros((2, k_prop), dtype=np.float32)
    sc_12_in[0, valid12] = [8.5, 1.0, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.5, -2.0]
    sc_12_in[1, valid12] = [300.0] + [0.0] * 11
    _, wv_12, ll_12, ess_12 = eval_search_tpu._infonce_systematic_resample_np(
        w_12_in,
        wv_12_in,
        sc_12_in,
        k_out=k_out,
        temp=1.0,
        seed=909,
        unique_pps=True,
        min_ess_frac=min_ess,
    )
    assert bool(np.all(wv_12[:, :12] == 1)) and bool(np.all(wv_12[:, 12:] == 0))
    assert float(ess_12[0]) >= 0.349 and float(ess_12[1]) >= 0.349
    wn_ht_np, er_ht_np, vf_ht_np = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_12, wv_12, 0.45, bypass_ess_temper=True
    )
    wn_ht_jx, er_ht_jx, vf_ht_jx = compute_ess_bayes_weights(
        jnp.asarray(ll_12), jnp.asarray(wv_12), 0.45, bypass_ess_temper=True
    )
    wn_tmp_np, _, _ = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_12, wv_12, 0.45, bypass_ess_temper=False
    )
    assert np.allclose(wn_ht_np, np.asarray(wn_ht_jx), atol=1.0e-6)
    assert np.allclose(er_ht_np, np.asarray(er_ht_jx), atol=1.0e-6)
    assert np.allclose(vf_ht_np, np.asarray(vf_ht_jx), atol=1.0e-6)
    for r_i in range(2):
        ll_v = ll_12[r_i, :12].astype(np.float64)
        ex_v = np.exp(ll_v - float(np.max(ll_v)))
        w_exact = (ex_v / float(np.sum(ex_v))).astype(np.float32)
        assert np.allclose(wn_ht_np[r_i, :12], w_exact, atol=1.0e-6)
        assert bool(np.all(wn_ht_np[r_i, 12:] == 0.0))
        assert (
            float(er_ht_np[r_i]) >= 0.349
            and abs(float(er_ht_np[r_i]) - float(ess_12[r_i])) < 1.0e-4
        )
        assert abs(float(vf_ht_np[r_i]) - (12.0 / float(k_out))) < 1.0e-6
        assert float(np.max(np.abs(wn_tmp_np[r_i, :12] - w_exact))) > 1.0e-3

    # (f) P1-1: n_v=40 > k_o=32 PPS HT weights with ess_ht in [0.35, 0.45) preserve exact beta=1.0
    # HT weights when bypass_ess_temper=True, whereas 0.45 re-tempering distorts them.
    w_40_in = w_in[:1].copy()
    wv_40_in = np.zeros((1, k_prop), dtype=np.uint8)
    wv_40_in[0, :40] = 1
    sc_40_in = np.zeros((1, k_prop), dtype=np.float32)
    sc_40_in[0, 0] = 10.0
    _, wv_40, ll_40, ess_40 = eval_search_tpu._infonce_systematic_resample_np(
        w_40_in,
        wv_40_in,
        sc_40_in,
        k_out=k_out,
        temp=1.0,
        seed=1234,
        unique_pps=True,
        min_ess_frac=min_ess,
    )
    assert bool(np.all(wv_40 == 1)) and float(ess_40[0]) >= 0.349
    ll_40_v = ll_40[0].astype(np.float64)
    ex_40 = np.exp(ll_40_v - float(np.max(ll_40_v)))
    w_40_exact = (ex_40 / float(np.sum(ex_40))).astype(np.float32)
    wn_40_ht, er_40_ht, _ = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_40, wv_40, 0.45, bypass_ess_temper=True
    )
    wn_40_jx, er_40_jx, _ = compute_ess_bayes_weights(
        jnp.asarray(ll_40), jnp.asarray(wv_40), 0.45, bypass_ess_temper=True
    )
    wn_40_tmp, _, _ = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_40, wv_40, 0.45, bypass_ess_temper=False
    )
    assert np.allclose(wn_40_ht[0], w_40_exact, atol=1.0e-6)
    assert np.allclose(wn_40_ht, np.asarray(wn_40_jx), atol=1.0e-6)
    assert np.allclose(er_40_ht, np.asarray(er_40_jx), atol=1.0e-6)
    assert 0.349 <= float(er_40_ht[0]) < 0.45
    assert float(np.max(np.abs(wn_40_tmp[0] - w_40_exact))) > 1.0e-3


def test_rank3_hybrid_sparta_z_min_and_risky_di_guard_parity() -> None:
    """Verify Rank #3 Hybrid SPARTA-EV sparta_z_min + risky-DI guard & NumPy/JAX bit-exact parity."""
    g_sz, k_w = 4, 32
    sigma_epi = 0.006
    lc = np.full((g_sz,), 3, dtype=np.int32)
    desc = np.zeros((g_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg = np.full((g_sz, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[:, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]
    sl = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sl[:, :3] = True
    w_unif = np.full((g_sz, k_w), 1.0 / float(k_w), dtype=np.float32)
    ones_g = np.ones((g_sz,), dtype=np.float32)
    tact = np.ones((g_sz,), dtype=np.bool_)

    # Construct exact balanced +/-s world spreads around each root's target (dq, z_crn):
    # var(E[d]) = s^2 / (K - 1), se_eff = sqrt(s^2 / 31 + sigma_epi^2) = dq / z_target.
    targets = (
        (0.018, 0.70),  # Root 0: low-SNR non-dealin discard
        (0.018, 0.70),  # Root 1: low-SNR strong deal-in drop (exempt from sparta_z_min)
        (0.025, 1.10),  # Root 2: suicidal risky deal-in push (2*0.010=0.020 default vs 0.045/1.50)
        (0.065, 2.40),  # Root 3: high-confidence genuine risky push (passes tightened guard)
    )
    u_leaf = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    u_leaf[:, :, 2] = -0.20
    for g_i, (dq_t, z_t) in enumerate(targets):
        se_req = dq_t / z_t
        spread = math.sqrt((k_w - 1) * (se_req * se_req - sigma_epi * sigma_epi))
        u_leaf[g_i, : k_w // 2, 1] = np.float32(dq_t + spread)
        u_leaf[g_i, k_w // 2 :, 1] = np.float32(dq_t - spread)

    di_bk = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.float32)
    di_bk[0, 0], di_bk[0, 1] = 0.00, 0.00
    di_bk[1, 0], di_bk[1, 1] = 0.20, 0.05  # strong_di_drop (0.20 - 0.05 = 0.15 >= 0.04)
    di_bk[2, 0], di_bk[2, 1] = 0.06, 0.40  # risky_disc (0.40 > 0.06 + 0.02)
    di_bk[3, 0], di_bk[3, 1] = 0.05, 0.14  # risky_disc (0.14 > 0.05 + 0.02)

    configs = (
        (0.0, 0.0, 0.0, [1, 1, 1, 1], [True, True, True, True]),
        (1.25, 0.045, 1.50, [0, 1, 0, 1], [False, True, False, True]),
        (0.0, 0.045, 1.50, [1, 1, 0, 1], [True, True, False, True]),
    )
    for z_min, r_dq_min, r_z_min, exp_best, exp_ov in configs:
        np_out = eval_search_tpu._run_stage2_post_np(
            lg,
            lc,
            None,
            w_unif,
            ones_g,
            ones_g,
            shortlist_mask=sl,
            u_leaf=u_leaf,
            desc_bk=desc,
            dealin_probs_bk=di_bk,
            is_tactical_high=tact,
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )
        jax_out = compute_purified_search_target(
            jnp.asarray(lg),
            jnp.asarray(lc),
            None,
            jnp.asarray(w_unif),
            jnp.asarray(ones_g),
            jnp.asarray(ones_g),
            shortlist_mask=jnp.asarray(sl),
            u_leaf=jnp.asarray(u_leaf),
            desc_bk=jnp.asarray(desc),
            dealin_probs_bk=jnp.asarray(di_bk),
            is_tactical_high=jnp.asarray(tact),
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )

        # Verify exact synthetic (dq, z_crn) calibration on both implementations.
        exp_dq = np.array([t[0] for t in targets], dtype=np.float32)
        exp_z = np.array([t[1] for t in targets], dtype=np.float32)
        assert np.allclose(
            np_out["q_completed"][:, 1] - np_out["q_completed"][:, 0], exp_dq, atol=1.0e-5
        )
        assert np.allclose(np_out["z_crn"], exp_z, atol=1.0e-4)
        assert np.allclose(np.asarray(jax_out.z_crn), exp_z, atol=1.0e-4)

        exp_best_arr = np.array(exp_best, dtype=np.int32)
        exp_ov_arr = np.array(exp_ov, dtype=np.bool_)
        exp_rej_arr = ~exp_ov_arr
        j_best = np.asarray(jax_out.best_idx, dtype=np.int32)
        j_ov = np.asarray(jax_out.override_mask, dtype=np.bool_)
        j_rej = np.asarray(jax_out.guard_rejected, dtype=np.bool_)

        assert np.array_equal(np_out["best_action"], exp_best_arr), (
            f"cfg=({z_min},{r_dq_min},{r_z_min}) np best={np_out['best_action']} exp={exp_best_arr}"
        )
        assert np.array_equal(np_out["override_mask"], exp_ov_arr)
        assert np.array_equal(np_out["guard_rejected"], exp_rej_arr)
        assert np.array_equal(j_best, np_out["best_action"])
        assert np.array_equal(j_ov, np_out["override_mask"])
        assert np.array_equal(j_rej, np_out["guard_rejected"])
        assert float(np.max(np.abs(np_out["sigma_star"] - np.asarray(jax_out.sigma_star)))) < 1.0e-6
        assert float(np.max(np.abs(np_out["dq_gain"] - np.asarray(jax_out.dq_gain)))) < 1.0e-6

        # Rejected overrides must revert sigma_star cleanly to pi (OPD-P0-1).
        pi_ref = np.array([0.55, 0.40, 0.05], dtype=np.float32)
        for r_i in range(g_sz):
            if exp_rej_arr[r_i]:
                assert np.allclose(np_out["sigma_star"][r_i, :3], pi_ref, atol=1.0e-5)
                assert np.allclose(np.asarray(jax_out.sigma_star)[r_i, :3], pi_ref, atol=1.0e-5)

    # P0-3 regression: q_best (2) != best_god (1) != prior_best (0), with z_crn=z(2,0)=3.0 >= 2.0
    # and z_ov=z(1,0)=0.60. Both eval_search_tpu and search_opd_tpu must gate sparta_z_min and
    # sparta_risky_di_z_min on z_ov (0.60), NOT z_crn (3.0).
    g_sz2 = 2
    lc2 = np.full((g_sz2,), 3, dtype=np.int32)
    desc2 = desc[:g_sz2].copy()
    pi2 = np.array([0.55, 0.44, 0.01], dtype=np.float32)
    lg2 = np.full((g_sz2, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg2[:, :3] = np.log(pi2)[None, :]
    sl2 = np.zeros((g_sz2, MAX_ACTIONS_BK), dtype=np.bool_)
    sl2[:, :3] = True
    w_unif2 = np.full((g_sz2, k_w), 1.0 / float(k_w), dtype=np.float32)
    ones2 = np.ones((g_sz2,), dtype=np.float32)
    tact2 = np.ones((g_sz2,), dtype=np.bool_)
    u_leaf2 = np.zeros((g_sz2, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    # Root 0: non-risky discard (dq1=0.030, z_ov=0.60; dq2=0.045, z_crn=3.0)
    # Root 1: risky deal-in discard (dq1=0.050 >= 0.045, z_ov=0.60; dq2=0.065, z_crn=3.0)
    ov_specs = ((0.030, 0.60, 0.045, 3.00), (0.050, 0.60, 0.065, 3.00))
    for g_i, (dq1, z1, dq2, z2) in enumerate(ov_specs):
        se1, se2 = dq1 / z1, dq2 / z2
        sp1 = math.sqrt((k_w - 1) * (se1 * se1 - sigma_epi * sigma_epi))
        sp2 = math.sqrt((k_w - 1) * (se2 * se2 - sigma_epi * sigma_epi))
        u_leaf2[g_i, : k_w // 2, 1] = np.float32(dq1 + sp1)
        u_leaf2[g_i, k_w // 2 :, 1] = np.float32(dq1 - sp1)
        u_leaf2[g_i, : k_w // 2, 2] = np.float32(dq2 + sp2)
        u_leaf2[g_i, k_w // 2 :, 2] = np.float32(dq2 - sp2)

    di_bk2 = np.zeros((g_sz2, MAX_ACTIONS_BK), dtype=np.float32)
    di_bk2[1, 0], di_bk2[1, 1] = 0.05, 0.20  # risky_disc on Root 1 only

    p03_configs = (
        (0.0, 0.0, 0.0, [1, 1], [True, True]),  # legacy default 0.0 accepts best_god=1
        (1.25, 0.0, 0.0, [0, 0], [False, False]),  # sparta_z_min rejects on z_ov=0.60 != z_crn=3.0
        (0.0, 0.045, 1.50, [1, 0], [True, False]),  # risky_di_z_min rejects Root 1 on z_ov=0.60
    )
    for z_min, r_dq_min, r_z_min, exp_best2, exp_ov2 in p03_configs:
        np_out2 = eval_search_tpu._run_stage2_post_np(
            lg2,
            lc2,
            None,
            w_unif2,
            ones2,
            ones2,
            shortlist_mask=sl2,
            u_leaf=u_leaf2,
            desc_bk=desc2,
            dealin_probs_bk=di_bk2,
            is_tactical_high=tact2,
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )
        jax_out2 = compute_purified_search_target(
            jnp.asarray(lg2),
            jnp.asarray(lc2),
            None,
            jnp.asarray(w_unif2),
            jnp.asarray(ones2),
            jnp.asarray(ones2),
            shortlist_mask=jnp.asarray(sl2),
            u_leaf=jnp.asarray(u_leaf2),
            desc_bk=jnp.asarray(desc2),
            dealin_probs_bk=jnp.asarray(di_bk2),
            is_tactical_high=jnp.asarray(tact2),
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )
        assert np.allclose(np_out2["z_crn"], np.array([3.0, 3.0], dtype=np.float32), atol=1.0e-4)
        assert np.allclose(
            np.asarray(jax_out2.z_crn), np.array([3.0, 3.0], dtype=np.float32), atol=1.0e-4
        )
        assert np.array_equal(
            np.argmax(np_out2["q_completed"][:, :3], axis=-1), np.array([2, 2], dtype=np.int64)
        )
        exp_b2 = np.array(exp_best2, dtype=np.int32)
        exp_o2 = np.array(exp_ov2, dtype=np.bool_)
        exp_r2 = ~exp_o2
        assert np.array_equal(np_out2["best_action"], exp_b2)
        assert np.array_equal(np_out2["override_mask"], exp_o2)
        assert np.array_equal(np_out2["guard_rejected"], exp_r2)
        assert np.array_equal(np.asarray(jax_out2.best_idx, dtype=np.int32), exp_b2)
        assert np.array_equal(np.asarray(jax_out2.override_mask, dtype=np.bool_), exp_o2)
        assert np.array_equal(np.asarray(jax_out2.guard_rejected, dtype=np.bool_), exp_r2)
        assert float(np.max(np.abs(np_out2["sigma_star"] - np.asarray(jax_out2.sigma_star)))) < 1e-6
        assert float(np.max(np.abs(np_out2["dq_gain"] - np.asarray(jax_out2.dq_gain)))) < 1e-6
        for r_i in range(g_sz2):
            if exp_r2[r_i]:
                assert np.allclose(np_out2["sigma_star"][r_i, :3], pi2, atol=1.0e-5)
                assert np.allclose(np.asarray(jax_out2.sigma_star)[r_i, :3], pi2, atol=1.0e-5)
