from __future__ import annotations

try:
    from _qboost4_and_s3_replay_common import (
        Any,
        _ref_cuda_gae_4seat,
        compute_semimdp_gae,
        jnp,
        np,
        payoff_vector,
        time,
    )
except ModuleNotFoundError:
    from tests._qboost4_and_s3_replay_common import (
        Any,
        _ref_cuda_gae_4seat,
        compute_semimdp_gae,
        jnp,
        np,
        payoff_vector,
        time,
    )


def test_compute_semimdp_gae_cuda_parity() -> None:
    """Verify exact 0.0 no-op invariants and <1e-6 CUDA parity across resets, V_GRP, and truncation."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260420)
    T, B = 14, 6
    u4_np = payoff_vector("arena")

    # Non-cyclic seat sequence (simulating Pon/Chi jumps), kyoku resets, terminal resets,
    # and an untruncated horizon tail at t = T - 1.
    actor_seat_np = rng.integers(0, 4, size=(T, B), dtype=np.int32)
    term_done_np = np.zeros((T, B), dtype=np.bool_)
    kyoku_done_np = np.zeros((T, B), dtype=np.bool_)
    kyoku_done_np[3, :] = True
    kyoku_done_np[7, ::2] = True
    term_done_np[7, 1::2] = True
    kyoku_done_np[10, :] = True
    # Leave t = T - 1 non-terminal on half the lanes and terminal on the other half
    term_done_np[T - 1, : B // 2] = False
    term_done_np[T - 1, B // 2 :] = True

    term_rk4_np = np.zeros((T, B, 4), dtype=np.int32)
    for t in range(T):
        for b in range(B):
            term_rk4_np[t, b] = rng.permutation(4).astype(np.int32)
    ds4_np = rng.normal(0.0, 2500.0, size=(T, B, 4)).astype(np.float32)
    term_u_np = u4_np[term_rk4_np]
    rewards4_np = np.where(term_done_np[..., None], term_u_np, np.zeros((T, B, 4), np.float32))

    v_exp_np = rng.normal(0.05, 0.35, size=(T, B)).astype(np.float32)
    q_ch_np = v_exp_np + rng.normal(0.0, 0.20, size=(T, B)).astype(np.float32)
    v_exp4_np = rng.normal(0.0, 0.35, size=(T, B, 4)).astype(np.float32)
    q_ch4_np = v_exp4_np + rng.normal(0.0, 0.25, size=(T, B, 4)).astype(np.float32)
    v_exp4_np[:, :, 0] = v_exp_np
    q_ch4_np[:, :, 0] = q_ch_np

    boot_raw = rng.uniform(0.1, 1.0, size=(B, 4, 4)).astype(np.float32)
    boot_rp_np = boot_raw / np.sum(boot_raw, axis=-1, keepdims=True)
    vgrp_raw = rng.uniform(0.1, 1.0, size=(T, B, 4, 4)).astype(np.float32)
    vgrp_rp_np = np.where(
        (kyoku_done_np & (~term_done_np))[..., None, None],
        vgrp_raw / np.sum(vgrp_raw, axis=-1, keepdims=True),
        np.float32(0.0),
    )

    kw_base: dict[str, Any] = {
        "actor_seat": jnp.asarray(actor_seat_np),
        "rewards4": jnp.asarray(rewards4_np),
        "ds4_pts": jnp.asarray(ds4_np),
        "term_done": jnp.asarray(term_done_np),
        "kyoku_done": jnp.asarray(kyoku_done_np),
        "term_rank4_abs": jnp.asarray(term_rk4_np),
        "v_exp": jnp.asarray(v_exp_np),
        "q_chosen": jnp.asarray(q_ch_np),
        "boot_rp_abs": jnp.asarray(boot_rp_np),
        "u4": jnp.asarray(u4_np),
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "gae_lambda_critic": 1.0,
        "use_q_boost": True,
    }
    out_base = compute_semimdp_gae(**kw_base)

    # 1. Exact 0.0 no-op invariants
    out_none_v = compute_semimdp_gae(
        **kw_base, v_exp4_rel=None, q_chosen4_rel=jnp.asarray(q_ch4_np)
    )
    out_none_q = compute_semimdp_gae(
        **kw_base, v_exp4_rel=jnp.asarray(v_exp4_np), q_chosen4_rel=None
    )
    out_scale0 = compute_semimdp_gae(
        **kw_base,
        v_exp4_rel=jnp.asarray(v_exp4_np),
        q_chosen4_rel=jnp.asarray(q_ch4_np),
        opp_cv_scale=0.0,
    )
    out_eq = compute_semimdp_gae(
        **kw_base,
        v_exp4_rel=jnp.asarray(v_exp4_np),
        q_chosen4_rel=jnp.asarray(v_exp4_np),
        opp_cv_scale=1.0,
    )
    q_only_r0 = v_exp4_np.copy()
    q_only_r0[:, :, 0] += 5.0
    out_r0_only = compute_semimdp_gae(
        **kw_base,
        v_exp4_rel=jnp.asarray(v_exp4_np),
        q_chosen4_rel=jnp.asarray(q_only_r0),
        opp_cv_scale=1.0,
    )
    for label, cand in (
        ("v_exp4_rel=None", out_none_v),
        ("q_chosen4_rel=None", out_none_q),
        ("opp_cv_scale=0.0", out_scale0),
        ("q_chosen4==v_exp4", out_eq),
        ("rel0_only_diff", out_r0_only),
    ):
        for a, b_arr in zip(out_base, cand):
            diff = float(jnp.max(jnp.abs(a - b_arr)))
            assert diff == 0.0, f"{label} produced non-zero diff={diff}"

    # 2. Exact CUDA reference parity across standard, scaled, Decoupled-GAE, and V_GRP modes
    for mode_name, extra_kw in (
        ("standard_scale1", {"opp_cv_scale": 1.0}),
        ("standard_scale065", {"opp_cv_scale": 0.65}),
        ("decoupled_gae_inter", {"opp_cv_scale": 1.0, "gae_lam_inter": 0.50}),
        (
            "vgrp_full",
            {"opp_cv_scale": 1.0, "kyoku_vgrp_rp_abs": jnp.asarray(vgrp_rp_np), "vgrp_blend": 1.0},
        ),
        (
            "vgrp_half",
            {
                "opp_cv_scale": 0.75,
                "kyoku_vgrp_rp_abs": jnp.asarray(vgrp_rp_np),
                "vgrp_blend": 0.5,
            },
        ),
    ):
        got = compute_semimdp_gae(
            **kw_base,
            v_exp4_rel=jnp.asarray(v_exp4_np),
            q_chosen4_rel=jnp.asarray(q_ch4_np),
            **extra_kw,
        )
        ref_extra = dict(extra_kw)
        if "kyoku_vgrp_rp_abs" in ref_extra:
            ref_extra["kyoku_vgrp_rp_abs"] = vgrp_rp_np
        ref = _ref_cuda_gae_4seat(
            actor_seat=actor_seat_np,
            rewards4=rewards4_np,
            ds4_pts=ds4_np,
            term_done=term_done_np,
            kyoku_done=kyoku_done_np,
            term_rank4_abs=term_rk4_np,
            v_exp=v_exp_np,
            q_chosen=q_ch_np,
            boot_rp_abs=boot_rp_np,
            u4=u4_np,
            v_exp4_rel=v_exp4_np,
            q_chosen4_rel=q_ch4_np,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_critic=1.0,
            use_q_boost=True,
            **ref_extra,
        )
        for field_name, g_arr, r_arr in zip(
            ("adv_td", "returns", "rank4_soft_tgt", "hlgauss_tgt", "hlgauss_mask"),
            got,
            ref,
        ):
            max_abs = float(np.max(np.abs(np.asarray(g_arr) - r_arr)))
            assert max_abs < 1.0e-6, f"{mode_name}.{field_name} mismatch: max_abs={max_abs}"

        # Horizon-truncation safety guard: final step t=T-1 must match baseline identically
        # (non-acting CV at t=T-1 is applied AFTER seat s_{T-1} reads ar & boot_rp_abs).
        if mode_name == "standard_scale1":
            assert float(jnp.max(jnp.abs(got.adv_td[T - 1] - out_base.adv_td[T - 1]))) == 0.0
            assert float(jnp.max(jnp.abs(got.returns[T - 1] - out_base.returns[T - 1]))) == 0.0
            # Earlier hero turns MUST differ once opponent CVs cancel non-zero opponent swings
            assert float(jnp.max(jnp.abs(got.adv_td[: T - 1] - out_base.adv_td[: T - 1]))) > 1.0e-2

    print(
        f"[PASS] test_compute_semimdp_gae_cuda_parity [{time.perf_counter() - t0:.2f}s]",
        flush=True,
    )


def test_monte_carlo_zero_bias_and_variance_reduction() -> None:
    """Prove unbiasedness (|E[A_qb4] - E[A_base]| < 3*SE) and >2x variance reduction on 4,000 games."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260421)
    N = 4000
    T = 4
    u4_np = payoff_vector("arena")

    # Non-uniform behavior policies across all 4 seats; opponent actions strongly shift hero return.
    p0 = np.array([0.70, 0.30], dtype=np.float64)
    e0 = np.array([+0.20, -0.20], dtype=np.float64)
    p1 = np.array([0.20, 0.50, 0.30], dtype=np.float64)
    e1 = np.array([+1.50, -0.30, -0.50], dtype=np.float64)
    p2 = np.array([0.15, 0.25, 0.60], dtype=np.float64)
    e2 = np.array([-1.80, +1.20, -0.05], dtype=np.float64)
    p3 = np.array([0.35, 0.65], dtype=np.float64)
    e3 = np.array([+1.30, -0.70], dtype=np.float64)

    a0 = rng.choice(2, size=N, p=p0)
    a1 = rng.choice(3, size=N, p=p1)
    a2 = rng.choice(3, size=N, p=p2)
    a3 = rng.choice(2, size=N, p=p3)
    eps_chance = rng.normal(0.0, 0.20, size=N)

    eff0 = e0[a0]
    eff1 = e1[a1]
    eff2 = e2[a2]
    eff3 = e3[a3]
    hero_return = eff0 + eff1 + eff2 + eff3 + eps_chance

    actor_seat = np.broadcast_to(np.arange(4, dtype=np.int32)[:, None], (T, N)).copy()
    rewards4 = np.zeros((T, N, 4), dtype=np.float32)
    rewards4[3, :, 0] = hero_return.astype(np.float32)
    ds4_pts = np.zeros((T, N, 4), dtype=np.float32)
    term_done = np.zeros((T, N), dtype=np.bool_)
    term_done[3, :] = True
    kyoku_done = term_done.copy()
    term_rk4 = np.broadcast_to(np.arange(4, dtype=np.int32)[None, None, :], (T, N, 4)).copy()
    boot_rp = np.full((N, 4, 4), 0.25, dtype=np.float32)

    v_exp = np.zeros((T, N), dtype=np.float32)
    q_ch = np.zeros((T, N), dtype=np.float32)
    v_exp[0, :] = np.float32(np.dot(p0, e0))
    q_ch[0, :] = eff0.astype(np.float32)

    # Imperfect (biased & scaled 0.85x + 0.35 offset) opponent critic to prove zero bias holds
    # for ANY critic as long as V_exp^(p) = E_{A ~ p_beh}[Q^(p)(A)] under exact behavior p_beh!
    c_scale = 0.85
    c_bias = 0.35
    v_exp4_rel = np.zeros((T, N, 4), dtype=np.float32)
    q_ch4_rel = np.zeros((T, N, 4), dtype=np.float32)

    # t=1, acting=1 -> hero (abs 0) is relative seat (0 - 1) & 3 = 3
    q1_all = c_scale * (eff0[:, None] + e1[None, :]) + c_bias
    v_exp4_rel[1, :, 3] = np.sum(q1_all * p1[None, :], axis=-1).astype(np.float32)
    q_ch4_rel[1, :, 3] = q1_all[np.arange(N), a1].astype(np.float32)

    # t=2, acting=2 -> hero (abs 0) is relative seat (0 - 2) & 3 = 2
    q2_all = c_scale * ((eff0 + eff1)[:, None] + e2[None, :]) + c_bias
    v_exp4_rel[2, :, 2] = np.sum(q2_all * p2[None, :], axis=-1).astype(np.float32)
    q_ch4_rel[2, :, 2] = q2_all[np.arange(N), a2].astype(np.float32)

    # t=3, acting=3 -> hero (abs 0) is relative seat (0 - 3) & 3 = 1
    q3_all = c_scale * ((eff0 + eff1 + eff2)[:, None] + e3[None, :]) + c_bias
    v_exp4_rel[3, :, 1] = np.sum(q3_all * p3[None, :], axis=-1).astype(np.float32)
    q_ch4_rel[3, :, 1] = q3_all[np.arange(N), a3].astype(np.float32)

    common_kw: dict[str, Any] = {
        "actor_seat": jnp.asarray(actor_seat),
        "rewards4": jnp.asarray(rewards4),
        "ds4_pts": jnp.asarray(ds4_pts),
        "term_done": jnp.asarray(term_done),
        "kyoku_done": jnp.asarray(kyoku_done),
        "term_rank4_abs": jnp.asarray(term_rk4),
        "v_exp": jnp.asarray(v_exp),
        "q_chosen": jnp.asarray(q_ch),
        "boot_rp_abs": jnp.asarray(boot_rp),
        "u4": jnp.asarray(u4_np),
        "gamma": 1.0,
        "gae_lambda": 0.95,
        "use_q_boost": True,
    }
    a_base = np.asarray(compute_semimdp_gae(**common_kw).adv_td[0], dtype=np.float64)
    a_qb4 = np.asarray(
        compute_semimdp_gae(
            **common_kw,
            v_exp4_rel=jnp.asarray(v_exp4_rel),
            q_chosen4_rel=jnp.asarray(q_ch4_rel),
            opp_cv_scale=1.0,
        ).adv_td[0],
        dtype=np.float64,
    )

    mean_diff = abs(float(np.mean(a_qb4) - np.mean(a_base)))
    se_base = float(np.std(a_base, ddof=1) / np.sqrt(N))
    var_base = float(np.var(a_base, ddof=1))
    var_qb4 = float(np.var(a_qb4, ddof=1))
    assert mean_diff < 3.0 * se_base, (
        f"Biased 4-seat QBoost estimator: |E[A_qb4]-E[A_base]|={mean_diff:.5f} >= 3*SE={3 * se_base:.5f}"
    )
    assert var_qb4 < 0.5 * var_base, (
        f"Insufficient variance reduction: Var(A_qb4)={var_qb4:.5f} vs 0.5*Var(A_base)={0.5 * var_base:.5f}"
    )
    # Check per-action conditional unbiasedness too (hero policy gradient zero-bias invariant)
    for act_val in (0, 1):
        mask = a0 == act_val
        c_diff = abs(float(np.mean(a_qb4[mask]) - np.mean(a_base[mask])))
        c_se = float(np.std(a_base[mask], ddof=1) / np.sqrt(int(np.sum(mask))))
        assert c_diff < 3.0 * c_se, (
            f"Conditional bias on a0={act_val}: {c_diff:.5f} >= {3 * c_se:.5f}"
        )

    print(
        "[PASS] test_monte_carlo_zero_bias_and_variance_reduction "
        f"(var_ratio={var_qb4 / var_base:.4f}, mean_diff={mean_diff:.5f}, 3*SE={3 * se_base:.5f}) "
        f"[{time.perf_counter() - t0:.2f}s]",
        flush=True,
    )
