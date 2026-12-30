from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        MULTI_UTILITY_PROFILES,
        PUBLIC_WIRE_WIDTH,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        Path,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        compute_semimdp_gae,
        estimate_opp_cv_cstar,
        init_model_params,
        init_opt_state,
        is_simbav2_row_unit,
        jax,
        jnp,
        np,
        optimizer_step,
        parse_multi_utility_mix,
        payoff_vector,
        privq_minibatch_loss,
        privq_tv_loss,
        solve_vr2_ridge_by_profile,
        solve_vr2_ridge_corr,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        MULTI_UTILITY_PROFILES,
        PUBLIC_WIRE_WIDTH,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        Path,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        compute_semimdp_gae,
        estimate_opp_cv_cstar,
        init_model_params,
        init_opt_state,
        is_simbav2_row_unit,
        jax,
        jnp,
        np,
        optimizer_step,
        parse_multi_utility_mix,
        payoff_vector,
        privq_minibatch_loss,
        privq_tv_loss,
        solve_vr2_ridge_by_profile,
        solve_vr2_ridge_corr,
        tempfile,
    )


def _wave3_p0_14a_nap_width_invariance() -> None:
    # 14a. [P0-3] Width-invariant nap_w_out_cap (width=256 5m is NOT choked at 0.5307)
    for preset_nm, w_dim, h_cnt, ff_d in (("5m_w256", 256, 4, 512), ("14m_w384", 384, 6, 1024)):
        a_cfg_nap = V72ModelConfig(
            preset=preset_nm,
            width=w_dim,
            depth=1,
            heads=h_cnt,
            ff_dim=ff_d,
            is_priv_qcritic=False,
            enable_attn_res=False,
            enable_event_gru=False,
        )
        p_nap = init_model_params(a_cfg_nap, seed=1401)
        g_zero = {k: jnp.zeros_like(v) for k, v in p_nap.items()}
        rl_nap = V72RlConfig(
            use_muon=False,
            opt_mode="adamw",
            region_b_wd=0.0,
            nap_w_out_cap=0.65,
        )
        opt_nap = init_opt_state(p_nap, a_cfg_nap, use_muon=False)
        w0 = p_nap["scorer.w_out"]
        w0_unit = w0 / jnp.linalg.norm(w0)
        # Norm 0.60 (> old broken 0.5307 for 5m, < 0.65): MUST stay 0.60!
        p_mid = {**p_nap, "scorer.w_out": w0_unit * jnp.float32(0.60)}
        p_mid_out, _, _ = optimizer_step(
            p_mid, g_zero, opt_nap, a_cfg_nap, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_nap
        )
        n_mid = float(jnp.linalg.norm(p_mid_out["scorer.w_out"]))
        assert abs(n_mid - 0.60) < 1e-5, f"{preset_nm} w_out norm 0.60 was choked to {n_mid}"
        # Norm 1.20 (> 0.65): MUST cap to exact 0.65 regardless of width!
        p_hi = {**p_nap, "scorer.w_out": w0_unit * jnp.float32(1.20)}
        p_hi_out, _, _ = optimizer_step(
            p_hi, g_zero, opt_nap, a_cfg_nap, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_nap
        )
        n_hi = float(jnp.linalg.norm(p_hi_out["scorer.w_out"]))
        assert abs(n_hi - 0.65) < 1e-5, f"{preset_nm} w_out cap expected 0.65, got {n_hi}"


def _wave3_p0_14b_l2_init_optimizer_step():
    # 14b. [P0-6] L2-Init in optimizer_step (Pion Region-A+B & full-AdamW; SimBaV2 w_sb1/2 & norms/biases exempt!)
    tiny_q = V72ModelConfig(
        preset="tiny_q", width=64, depth=1, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    q_init = init_model_params(tiny_q, seed=1402)
    rng = np.random.default_rng(1403)
    q_cur: dict[str, jax.Array] = {}
    for k, v in q_init.items():
        shifted = v + jnp.asarray(rng.normal(0.0, 0.25, v.shape).astype(np.float32))
        if is_simbav2_row_unit(k):
            shifted = shifted / jnp.sqrt(jnp.sum(shifted * shifted, axis=-1, keepdims=True) + 1e-6)
        q_cur[k] = shifted
    g_zero_q = {k: jnp.zeros_like(v) for k, v in q_cur.items()}

    for mode_nm, use_m, lr_ra_mult in (("pion", True, 3.0), ("adamw", False, 1.0)):
        rl_l2 = V72RlConfig(
            use_muon=use_m,
            opt_mode=mode_nm,
            muon_lr_ratio=3.0,
            muon_wd=0.0,
            region_b_wd=0.0,
            event_gru_dw_lr_mult=5.0,
            muon_bf16_ns=False,
        )
        opt_l2 = init_opt_state(q_cur, tiny_q, use_muon=use_m, opt_mode=mode_nm)
        lr_base = jnp.float32(1.0e-2)
        l2_wd = 0.05
        q_out, _, om_l2 = optimizer_step(
            q_cur,
            g_zero_q,
            opt_l2,
            tiny_q,
            lr=lr_base,
            region_b_wd=0.0,
            muon_wd=0.0,
            rl_cfg=rl_l2,
            l2_init_params=q_init,
            l2_init_wd=l2_wd,
        )
        assert not bool(om_l2.nonfinite)
        # Region-A matrix layers.0.w_down decays by lr_eff * l2_wd * (w_cur - w_init)
        exp_ra = q_cur["layers.0.w_down"] - (float(lr_base) * lr_ra_mult * l2_wd) * (
            q_cur["layers.0.w_down"] - q_init["layers.0.w_down"]
        )
        assert float(jnp.max(jnp.abs(q_out["layers.0.w_down"] - exp_ra))) < 1e-6
        # Region-B matrix stem.w decays by lr_base * l2_wd * (w_cur - w_init)
        exp_rb = q_cur["stem.w"] - (float(lr_base) * l2_wd) * (q_cur["stem.w"] - q_init["stem.w"])
        assert float(jnp.max(jnp.abs(q_out["stem.w"] - exp_rb))) < 1e-6
        # Region-B event_gru.dw1_w uses event_gru_dw_lr_mult = 5.0
        exp_dw = q_cur["event_gru.dw1_w"] - (float(lr_base) * 5.0 * l2_wd) * (
            q_cur["event_gru.dw1_w"] - q_init["event_gru.dw1_w"]
        )
        assert float(jnp.max(jnp.abs(q_out["event_gru.dw1_w"] - exp_dw))) < 1e-6
        # Strictly exempt: SimBaV2 w_sb1/2, norms, biases, AttnRes queries!
        for ex_k in (
            "critic.w_sb1",
            "critic.w_sb2",
            "layers.0.gamma_pre_attn",
            "final_norm.gamma",
            "attnres.q.0",
            "scorer.b_mid",
        ):
            diff_ex = float(jnp.max(jnp.abs(q_out[ex_k] - q_cur[ex_k])))
            assert diff_ex < 1e-5, f"L2-Init leaked onto exempt key {ex_k} ({mode_nm}): {diff_ex}"
        # Zero diff when w_cur == w_init
        q_same, _, _ = optimizer_step(
            q_init,
            g_zero_q,
            opt_l2,
            tiny_q,
            lr=lr_base,
            region_b_wd=0.0,
            muon_wd=0.0,
            rl_cfg=rl_l2,
            l2_init_params=q_init,
            l2_init_wd=l2_wd,
        )
        assert float(jnp.max(jnp.abs(q_same["layers.0.w_down"] - q_init["layers.0.w_down"]))) == 0.0
        # NaN grad guard keeps exact 0.0 diff even when l2_init_wd > 0
        g_nan = {**g_zero_q, "stem.w": jnp.full_like(q_cur["stem.w"], jnp.nan)}
        q_nan, _, om_nan = optimizer_step(
            q_cur,
            g_nan,
            opt_l2,
            tiny_q,
            lr=lr_base,
            region_b_wd=0.0,
            muon_wd=0.0,
            rl_cfg=rl_l2,
            l2_init_params=q_init,
            l2_init_wd=l2_wd,
        )
        assert bool(om_nan.nonfinite)
        assert float(jnp.max(jnp.abs(q_nan["layers.0.w_down"] - q_cur["layers.0.w_down"]))) == 0.0
    return tiny_q, q_init, rng


def _wave3_p0_14c_qboost4_zero_corrupt(rng):
    # 14c. [P0-4] qboost-4seat zero critic-return corruption + return_opp_cv_trace + cstar_opp
    T_q, B_q = 12, 16
    u4_arena = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    seat_q = jnp.asarray(rng.integers(0, 4, size=(T_q, B_q), dtype=np.int32))
    td_q = jnp.zeros((T_q, B_q), dtype=jnp.bool_).at[T_q - 1, :].set(True)
    kd_q = jnp.zeros((T_q, B_q), dtype=jnp.bool_).at[5, :].set(True).at[T_q - 1, :].set(True)
    trk_q = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, None, :], (T_q, B_q, 4))
    rew_q = jnp.asarray(rng.normal(0.0, 0.3, (T_q, B_q, 4)).astype(np.float32))
    ds_q = jnp.asarray(rng.normal(0.0, 1000.0, (T_q, B_q, 4)).astype(np.float32))
    ve_q = jnp.asarray(rng.normal(0.0, 0.25, (T_q, B_q)).astype(np.float32))
    qc_q = ve_q + jnp.asarray(rng.normal(0.0, 0.2, (T_q, B_q)).astype(np.float32))
    ve4_q = jnp.asarray(rng.normal(0.0, 0.3, (T_q, B_q, 4)).astype(np.float32))
    qc4_q = ve4_q + jnp.asarray(rng.normal(0.0, 0.5, (T_q, B_q, 4)).astype(np.float32))
    boot_rp_q = jnp.full((B_q, 4, 4), 0.25, dtype=jnp.float32)
    vgrp_rp_q = jnp.where(
        (kd_q & (~td_q))[:, :, None, None],
        jnp.full((T_q, B_q, 4, 4), 0.25, dtype=jnp.float32),
        0.0,
    )
    is_rat_q = jnp.full((T_q, B_q), 0.85, dtype=jnp.float32)

    for mode_kw in (
        {},
        {"gae_lam_inter": jnp.float32(0.50)},
        {"kyoku_vgrp_rp_abs": vgrp_rp_q, "vgrp_blend": 0.5},
        {"q_beh_is_ratio": is_rat_q},
    ):
        base_g = compute_semimdp_gae(
            actor_seat=seat_q,
            rewards4=rew_q,
            ds4_pts=ds_q,
            term_done=td_q,
            kyoku_done=kd_q,
            term_rank4_abs=trk_q,
            v_exp=ve_q,
            q_chosen=qc_q,
            boot_rp_abs=boot_rp_q,
            u4=u4_arena,
            gamma=0.99,
            gae_lambda=0.95,
            **mode_kw,
        )
        qb4_g, opp_unit = compute_semimdp_gae(
            actor_seat=seat_q,
            rewards4=rew_q,
            ds4_pts=ds_q,
            term_done=td_q,
            kyoku_done=kd_q,
            term_rank4_abs=trk_q,
            v_exp=ve_q,
            q_chosen=qc_q,
            boot_rp_abs=boot_rp_q,
            u4=u4_arena,
            gamma=0.99,
            gae_lambda=0.95,
            v_exp4_rel=ve4_q,
            q_chosen4_rel=qc4_q,
            opp_cv_scale=0.75,
            return_opp_cv_trace=True,
            **mode_kw,
        )
        # Critic returns & rank4 targets MUST have EXACT 0.0 corruption!
        assert float(jnp.max(jnp.abs(qb4_g.returns - base_g.returns))) == 0.0
        assert float(jnp.max(jnp.abs(qb4_g.rank4_soft_tgt - base_g.rank4_soft_tgt))) == 0.0
        # Actor adv_td == base_g.adv_td + 0.75 * opp_unit and strictly non-zero shift
        assert float(jnp.max(jnp.abs((qb4_g.adv_td - base_g.adv_td) - 0.75 * opp_unit))) < 1e-5
        assert float(jnp.max(jnp.abs(opp_unit))) > 1e-2

    # Verify estimate_opp_cv_cstar recovers cstar_opp ~ 1.0 when opponent swing drives hero return
    n_mc = 512
    opp_swing = jnp.asarray(rng.normal(0.0, 1.0, (n_mc,)).astype(np.float32))
    eps_mc = jnp.asarray(rng.normal(0.0, 0.05, (n_mc,)).astype(np.float32))
    cstar_est = float(estimate_opp_cv_cstar(opp_swing + eps_mc, -opp_swing))
    assert 0.90 <= cstar_est <= 1.0, f"Unexpected cstar_opp={cstar_est}"
    return u4_arena


def _wave3_p0_14d_huber_multi_utility(rng, q_init, tiny_q, u4_arena) -> None:
    # 14d. Tier-A Huber(delta) on privq_minibatch_loss & privq_tv_loss + Multi-Utility buffers & ridge
    B_h = 8
    tok_h = jnp.asarray(
        rng.normal(0.0, 0.2, (B_h, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv_h = jnp.asarray(rng.normal(0.0, 0.2, (B_h, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    ev_h = jnp.zeros((B_h, 72), dtype=jnp.uint32)
    el_h = jnp.ones((B_h,), dtype=jnp.int32)
    ch_d_h = jnp.zeros((B_h, 16), dtype=jnp.int8).at[:, 1].set(1)
    # Outlier return targets far outside delta=0.5
    ret_h = jnp.full((B_h,), 4.0, dtype=jnp.float32)
    rk4_h = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B_h, 4, 4))
    hlg_h = jnp.zeros((B_h,), dtype=jnp.float32)
    hlgm_h = jnp.ones((B_h,), dtype=jnp.float32)
    rl_mse = V72RlConfig(q_huber_delta=0.0, fix_qmse_jacobian=False)
    rl_hub = V72RlConfig(q_huber_delta=0.5, fix_qmse_jacobian=False)
    _, aux_mb_mse = privq_minibatch_loss(
        q_init,
        tiny_q,
        rl_mse,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        returns=ret_h,
        rank4_soft_tgt=rk4_h,
        hlgauss_tgt=hlg_h,
        hlgauss_mask=hlgm_h,
        u4=u4_arena,
    )
    _, aux_mb_hub = privq_minibatch_loss(
        q_init,
        tiny_q,
        rl_hub,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        returns=ret_h,
        rank4_soft_tgt=rk4_h,
        hlgauss_tgt=hlg_h,
        hlgauss_mask=hlgm_h,
        u4=u4_arena,
    )
    assert float(aux_mb_hub["q_mse"]) < 0.5 * float(aux_mb_mse["q_mse"]), (
        f"Huber(0.5) did not damp large outlier in privq_minibatch_loss: {aux_mb_hub['q_mse']} vs {aux_mb_mse['q_mse']}"
    )
    _, aux_tv_mse = privq_tv_loss(
        q_init,
        tiny_q,
        rl_mse,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        term_returns=ret_h,
        term_rank4_onehot=rk4_h,
        u4=u4_arena,
    )
    _, aux_tv_hub = privq_tv_loss(
        q_init,
        tiny_q,
        rl_hub,
        tokens_priv_bf16=tok_h,
        tokens_priv_extra_bf16=priv_h,
        events_u32=ev_h,
        event_lens=el_h,
        chosen_desc_i8=ch_d_h,
        term_returns=ret_h,
        term_rank4_onehot=rk4_h,
        u4=u4_arena,
    )
    assert float(aux_tv_hub["tv_q_mse"]) < 0.5 * float(aux_tv_mse["tv_q_mse"])

    # parse_multi_utility_mix exact mean=+0.10, std=0.83066239 across all 4 profiles
    assert parse_multi_utility_mix("")[0] == []
    mu_names, mu_probs, mu_u4 = parse_multi_utility_mix(
        "arena:0.5,miai_a:0.2,miai_b:0.15,avoid4:0.15"
    )
    assert mu_names == ["arena", "miai_a", "miai_b", "avoid4"]
    assert abs(float(np.sum(mu_probs)) - 1.0) < 1e-12 and mu_u4.shape == (4, 4)
    for prof_nm, vec in MULTI_UTILITY_PROFILES.items():
        v_np = np.asarray(vec, dtype=np.float64)
        assert abs(float(np.mean(v_np)) - 0.10) < 1e-5, f"{prof_nm} mean={np.mean(v_np)}"
        assert abs(float(np.std(v_np)) - 0.83066239) < 1e-4, f"{prof_nm} std={np.std(v_np)}"
    for bad_spec in ("unknown:1.0", "arena:0.5,miai_a:0.3", "arena:-0.5,miai_a:1.5"):
        bad_ok = False
        try:
            parse_multi_utility_mix(bad_spec)
        except ValueError:
            bad_ok = True
        assert bad_ok, f"parse_multi_utility_mix accepted invalid spec {bad_spec!r}"

    # Per-seat u4_seat_b44 in compute_semimdp_gae
    u4_b44 = jnp.zeros((2, 4, 4), dtype=jnp.float32)
    u4_b44 = u4_b44.at[0].set(jnp.asarray(MULTI_UTILITY_PROFILES["miai_a"], dtype=jnp.float32))
    u4_b44 = u4_b44.at[1].set(jnp.asarray(MULTI_UTILITY_PROFILES["avoid4"], dtype=jnp.float32))
    gae_mu = compute_semimdp_gae(
        actor_seat=jnp.zeros((1, 2), dtype=jnp.int32),
        rewards4=jnp.zeros((1, 2, 4), dtype=jnp.float32),
        ds4_pts=jnp.zeros((1, 2, 4), dtype=jnp.float32),
        term_done=jnp.zeros((1, 2), dtype=jnp.bool_),
        kyoku_done=jnp.zeros((1, 2), dtype=jnp.bool_),
        term_rank4_abs=jnp.zeros((1, 2, 4), dtype=jnp.int32),
        v_exp=jnp.zeros((1, 2), dtype=jnp.float32),
        q_chosen=jnp.zeros((1, 2), dtype=jnp.float32),
        boot_rp_abs=jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (2, 4, 4)),
        u4=u4_arena,
        u4_seat_b44=u4_b44,
    )
    assert abs(float(gae_mu.returns[0, 0]) - 1.432023) < 1e-5
    assert abs(float(gae_mu.returns[0, 1]) - 0.579565) < 1e-5

    # Multi-utility TerminalVerifiedRing save/load preserves per-entry u4_act without global overwrite
    u4_arena_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    tv_mu = TerminalVerifiedRing(
        1,
        8,
        u4_arena_np,
        capacity=256,
        unif_eval_cap=256,
        seed=1404,
        p_calib=1.0,
        c_tv=1.0,
        multi_utility=True,
    )
    u4_rows = np.tile(np.asarray(MULTI_UTILITY_PROFILES["miai_a"], dtype=np.float32), (8, 1))
    u4_rows[1::2] = np.asarray(MULTI_UTILITY_PROFILES["avoid4"], dtype=np.float32)
    tv_mu.capture_step(
        0,
        np.zeros((8, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
        np.zeros((8, 39, 16), dtype=np.uint16),
        np.zeros((8, 72), dtype=np.uint32),
        np.ones((8,), dtype=np.int32),
        np.zeros((8, 16), dtype=np.int8),
        np.zeros((8,), dtype=np.int32),
        np.full((8,), 4, dtype=np.int32),
        np.ones((8,), dtype=np.uint8),
        np.ones((8,), dtype=np.uint8),
        u4_act=u4_rows,
    )
    # Seat 0 finishes rank 0 (1st) in every lane -> miai_a gets 1.432023, avoid4 gets 0.579565!
    rk4_term = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (8, 1))
    tv_mu.commit_terminals(0, np.ones((8,), dtype=np.uint8), rk4_term)
    assert tv_mu.v_fill == 7 and tv_mu.u_fill == 1
    assert tv_mu.v_u4_act is not None and tv_mu.u_u4_act is not None
    dev = jax.devices()[0]
    dev_ring = tv_mu.sync_verified_to_device(dev)
    assert len(dev_ring) == 8 and dev_ring[7].shape == (256, 4)
    with tempfile.TemporaryDirectory() as td:
        tv_p = Path(td) / "tv_mu.npz"
        tv_mu.save_state_npz(tv_p)
        # Reload into a ring whose global self.u4 is DIFFERENT ("arena") — MUST keep per-entry u4_act!
        tv_mu2 = TerminalVerifiedRing(1, 8, u4_arena_np, capacity=256, unif_eval_cap=256, seed=1405)
        assert tv_mu2.load_state_npz(tv_p)
        assert tv_mu2.has_multi_utility and tv_mu2.v_u4_act is not None
        np.testing.assert_allclose(
            tv_mu2.v_ret[: tv_mu2.v_fill], tv_mu.v_ret[: tv_mu.v_fill], atol=1e-6
        )
        np.testing.assert_allclose(
            tv_mu2.v_u4_act[: tv_mu2.v_fill], tv_mu.v_u4_act[: tv_mu.v_fill], atol=1e-6
        )
        np.testing.assert_allclose(
            tv_mu2.u_ret[: tv_mu2.u_fill], tv_mu.u_ret[: tv_mu.u_fill], atol=1e-6
        )

    # ContiguousCriticReplayRing with optional u4_act
    c_ring = ContiguousCriticReplayRing(max_gens=2, groups_per_gen=2)
    gen_sl = CriticReplayGroup(
        tok_pub_bf16=jnp.zeros((2, 4, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16),
        priv_extra_bf16=jnp.zeros((2, 4, 39, 16), dtype=jnp.bfloat16),
        events_u32=jnp.zeros((2, 4, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((2, 4), dtype=jnp.int32),
        chosen_desc_i8=jnp.zeros((2, 4, 16), dtype=jnp.int8),
        returns=jnp.zeros((2, 4), dtype=jnp.float32),
        rank4_soft_tgt=jnp.full((2, 4, 4, 4), 0.25, dtype=jnp.float32),
        hlgauss_tgt=jnp.zeros((2, 4), dtype=jnp.float32),
        hlgauss_mask=jnp.ones((2, 4), dtype=jnp.float32),
        u4_act=jnp.broadcast_to(u4_arena[None, None, :], (2, 4, 4)),
    )
    c_ring.push_generation_slab(gen_sl, dev)
    assert c_ring.slab is not None and c_ring.slab.u4_act is not None
    assert c_ring.slab.u4_act.shape == (4, 4, 4)

    # solve_vr2_ridge_by_profile matches per-profile solve_vr2_ridge_corr bit-for-bit
    gram_k = np.zeros((3, 21, 21), dtype=np.float64)
    rhs_k = np.zeros((3, 21), dtype=np.float64)
    for k_i in range(3):
        m_rand = rng.normal(0.0, 1.0, (64, 21))
        gram_k[k_i] = m_rand.T @ m_rand
        rhs_k[k_i] = rng.normal(0.0, 10.0, (21,))
    w_k, l2_k, act_k = solve_vr2_ridge_by_profile(gram_k, rhs_k, [200.0, 300.0, 400.0])
    for k_i, cnt_i in enumerate((200.0, 300.0, 400.0)):
        w_ref, l2_ref, act_ref = solve_vr2_ridge_corr(gram_k[k_i], rhs_k[k_i], cnt_i)
        np.testing.assert_array_equal(w_k[k_i], w_ref)
        assert abs(float(l2_k[k_i]) - l2_ref) < 1e-12 and int(act_k[k_i]) == act_ref
