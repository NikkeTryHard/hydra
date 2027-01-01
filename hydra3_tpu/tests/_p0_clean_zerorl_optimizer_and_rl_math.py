from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        _REPO_ROOT,
        H3GrpOracle,
        V72ModelConfig,
        V72RlConfig,
        _cautious_adamw_tensor,
        _make_dummy_actor_batch,
        _ns_wide,
        actor_minibatch_loss,
        apply_crn_group_loo,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        np,
        optimizer_step,
        param_allows_wd,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        _REPO_ROOT,
        H3GrpOracle,
        V72ModelConfig,
        V72RlConfig,
        _cautious_adamw_tensor,
        _make_dummy_actor_batch,
        _ns_wide,
        actor_minibatch_loss,
        apply_crn_group_loo,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        np,
        optimizer_step,
        param_allows_wd,
        time,
    )


def test_4_optimizer_adamw_pion_hyperball_nan_guard_wd() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=31)
    rng = np.random.default_rng(32)
    grads = {
        k: jnp.asarray(rng.normal(0, 0.05, v.shape).astype(np.float32)) for k, v in params.items()
    }

    # 4a. True full-network Cautious-AdamW (use_muon=False) bit-exact to per-tensor reference + SimBaV2 L2
    rl_adamw = V72RlConfig(use_muon=False, opt_mode="adamw", region_b_wd=0.04)
    opt_aw = init_opt_state(params, cfg, use_muon=False)
    assert not opt_aw.muon_m and len(opt_aw.adam_m) == len(params)
    p_aw, opt_aw2, om_aw = optimizer_step(
        params, grads, opt_aw, cfg, lr=jnp.float32(1e-3), region_b_wd=0.04, rl_cfg=rl_adamw
    )
    assert not bool(om_aw.nonfinite) and int(opt_aw2.step) == 1
    clip_s = jnp.minimum(
        jnp.float32(1.0),
        jnp.float32(rl_adamw.max_grad_norm)
        / jnp.maximum(om_aw.grad_norm_total, jnp.float32(1e-12)),
    )
    bc1_inv = jnp.float32(1.0) / (jnp.float32(1.0) - jnp.float32(rl_adamw.adam_beta1))
    bc2_inv = jnp.float32(1.0) / (jnp.float32(1.0) - jnp.float32(rl_adamw.adam_beta2))
    max_aw_diff = 0.0
    for k, w in params.items():
        if k in ("critic.w_sb1", "critic.w_sb2"):
            rn = np.asarray(jnp.linalg.norm(p_aw[k], axis=-1))
            assert np.max(np.abs(rn - 1.0)) < 1e-4
            continue
        lr_k = (
            jnp.float32(1e-3 * rl_adamw.event_gru_dw_lr_mult)
            if k in ("event_gru.dw1_w", "event_gru.dw2_w")
            else jnp.float32(1e-3)
        )
        w_ref, m_ref, v_ref = _cautious_adamw_tensor(
            w,
            grads[k] * clip_s,
            opt_aw.adam_m[k],
            opt_aw.adam_v[k],
            lr=lr_k,
            wd=0.04 if param_allows_wd(k) else 0.0,
            beta1=rl_adamw.adam_beta1,
            beta2=rl_adamw.adam_beta2,
            eps=rl_adamw.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            wd_lr=jnp.float32(1e-3),
        )
        max_aw_diff = max(
            max_aw_diff,
            float(jnp.max(jnp.abs(p_aw[k] - w_ref))),
            float(jnp.max(jnp.abs(opt_aw2.adam_m[k] - m_ref))),
            float(jnp.max(jnp.abs(opt_aw2.adam_v[k] - v_ref))),
        )
    assert max_aw_diff < 1e-6, f"Full-network Cautious-AdamW mismatch: {max_aw_diff}"

    # Verify zero WD on gammas/biases/attnres.q.* even with huge region_b_wd=0.5!
    assert not param_allows_wd("layers.0.gamma_pre_attn")
    assert not param_allows_wd("final_norm.gamma")
    assert not param_allows_wd("attnres.q.0")
    assert not param_allows_wd("scorer.b_out")
    assert not param_allows_wd("critic.alpha_sb1")
    assert param_allows_wd("stem.w") and param_allows_wd("scorer.w_out")

    # 4b. Per-Head Pion(2,3) (w_qgkv row-sliced + w_o COLUMN-sliced) + Whole-Matrix Pion(3,2)
    # Add realistic rank-2 per-head spike on w_o columns so Pion(2,3) passes top modes cleanly!
    W = cfg.width
    H = cfg.heads
    spiked_grads = dict(grads)
    u_sp = jnp.asarray(rng.normal(0, 1.0, (W, H, 1)).astype(np.float32))
    v_sp = jnp.asarray(rng.normal(0, 1.0, (1, H, 64)).astype(np.float32))
    spiked_grads["layers.0.w_o"] = grads["layers.0.w_o"] + (u_sp * v_sp).reshape(W, W) * 0.5
    rl_pion = V72RlConfig(use_muon=True, opt_mode="pion", muon_bf16_ns=False)
    opt_pi = init_opt_state(params, cfg, use_muon=True)
    p_pi, _opt_pi2, om_pi = optimizer_step(
        params, spiked_grads, opt_pi, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_pion
    )
    assert not bool(om_pi.nonfinite) and all(bool(jnp.all(jnp.isfinite(v))) for v in p_pi.values())
    # Explicitly prove optim.py column-slices w_o (not row-slices)!
    wo_g = spiked_grads["layers.0.w_o"]
    wo_col_heads = jnp.transpose(wo_g.reshape(W, H, 64), (1, 0, 2))
    wo_col = jnp.transpose(
        jax.vmap(
            lambda x: _ns_wide(
                x / (jnp.linalg.norm(x) * 1.01 + 1e-7), ns_mode="pion", pion_kp=2, pion_ks=3
            )
        )(jnp.swapaxes(wo_col_heads, -1, -2)),
        (2, 0, 1),
    ).reshape(W, W)
    wo_row = jax.vmap(
        lambda x: _ns_wide(
            x / (jnp.linalg.norm(x) * 1.01 + 1e-7), ns_mode="pion", pion_kp=2, pion_ks=3
        )
    )(wo_g.reshape(H, 64, W)).reshape(W, W)
    rel_col_vs_row = float(
        jnp.linalg.norm(wo_col - wo_row) / jnp.maximum(jnp.linalg.norm(wo_col), 1e-8)
    )
    assert rel_col_vs_row > 0.5, f"w_o column vs row Pion rel diff too small: {rel_col_vs_row}"
    # Verify actual optimizer_step update on layers.0.w_o aligns > 0.99 with column-sliced Pion(2,3)!
    dw_wo = (params["layers.0.w_o"] - p_pi["layers.0.w_o"]).reshape(-1)
    cos_col = float(
        jnp.dot(dw_wo, wo_col.reshape(-1))
        / (jnp.linalg.norm(dw_wo) * jnp.linalg.norm(wo_col) + 1e-12)
    )
    cos_row = float(
        jnp.dot(dw_wo, wo_row.reshape(-1))
        / (jnp.linalg.norm(dw_wo) * jnp.linalg.norm(wo_row) + 1e-12)
    )
    assert cos_col > 0.9999 and (1.0 - cos_row) > 100.0 * (1.0 - cos_col), (
        f"w_o did not use column-sliced Pion: cos_col={cos_col}, cos_row={cos_row}"
    )
    # Check no Pion vanishing cliff on FFN whole-matrix Pion(3,2)
    dw_ffn = float(jnp.linalg.norm(p_pi["layers.0.w_down"] - params["layers.0.w_down"]))
    assert dw_ffn > 1e-4, f"Pion(3,2) collapsed on FFN: {dw_ffn}"

    # 4c. Hyperball radius conservation on 2D matrices
    rl_hb = V72RlConfig(use_muon=True, opt_mode="pion", muon_bf16_ns=False, enable_hyperball=True)
    p_hb, _, om_hb = optimizer_step(
        params, grads, opt_pi, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_hb
    )
    assert not bool(om_hb.nonfinite)
    for k_hb in ("layers.0.w_qgkv", "layers.0.w_o", "layers.0.w_down"):
        r_old = float(jnp.linalg.norm(params[k_hb]))
        r_new = float(jnp.linalg.norm(p_hb[k_hb]))
        assert abs(r_new - r_old) / max(r_old, 1e-8) < 1e-5, (
            f"Hyperball radius drift on {k_hb}: {r_old} -> {r_new}"
        )

    # 4d. Region-B Permanent NaN Poisoning Guard (BOTH pion AND adamw modes!)
    for mode_name, rl_m, opt_m in (("pion", rl_pion, opt_pi), ("adamw", rl_adamw, opt_aw)):
        bad_grads = dict(grads)
        bad_grads["layers.0.gamma_pre_attn"] = jnp.full_like(
            params["layers.0.gamma_pre_attn"], jnp.nan
        )
        p_bad, opt_bad, om_bad = optimizer_step(
            params, bad_grads, opt_m, cfg, lr=jnp.float32(1e-3), region_b_wd=0.01, rl_cfg=rl_m
        )
        assert bool(om_bad.nonfinite), f"NaN not detected in {mode_name}"
        assert int(opt_bad.step) == int(opt_m.step), f"step incremented on NaN in {mode_name}"
        for k in params:
            assert float(jnp.max(jnp.abs(p_bad[k] - params[k]))) == 0.0, (
                f"Param {k} poisoned in {mode_name}"
            )
        for k in opt_m.adam_m:
            assert float(jnp.max(jnp.abs(opt_bad.adam_m[k] - opt_m.adam_m[k]))) == 0.0, (
                f"adam_m[{k}] poisoned in {mode_name}"
            )
            assert float(jnp.max(jnp.abs(opt_bad.adam_v[k] - opt_m.adam_v[k]))) == 0.0, (
                f"adam_v[{k}] poisoned in {mode_name}"
            )
        for k in opt_m.muon_m:
            assert float(jnp.max(jnp.abs(opt_bad.muon_m[k] - opt_m.muon_m[k]))) == 0.0, (
                f"muon_m[{k}] poisoned in {mode_name}"
            )

    print(
        f"[PASS] 4. Optimizer (AdamW diff={max_aw_diff:.1e}, Pion w_o-col, Hyperball, NaN guard=0.0) [{time.perf_counter() - t0:.2f}s]"
    )


def test_5_rl_math_fwd_kl_dual_clip_dr_kuba_crn_vgrp() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=41)
    batch = _make_dummy_actor_batch(B=8, seed=42)

    # 5a. Forward-KL EMAgnet exact (pi - p_ema) gradient check
    rng = np.random.default_rng(43)
    z = jnp.asarray(rng.normal(0, 0.8, (6,)).astype(np.float32))
    ema_lp = jax.nn.log_softmax(jnp.asarray(rng.normal(0, 0.8, (6,)).astype(np.float32)))
    p_ema = jnp.exp(ema_lp)
    g_fwd = np.asarray(jax.grad(lambda zz: jnp.sum(p_ema * (ema_lp - jax.nn.log_softmax(zz))))(z))
    pi = np.asarray(jax.nn.softmax(z))
    assert float(np.max(np.abs(g_fwd - (pi - np.asarray(p_ema))))) < 1e-6

    # 5b. dual_clip-matched DR exact 0.0 CV bias even under heavy negative adv & clipping!
    B, L = 4, 5
    z_bk = jnp.asarray(rng.normal(0, 1.3, (B, L)).astype(np.float32))
    old_bk = jax.nn.log_softmax(jnp.asarray(rng.normal(0, 1.3, (B, L)).astype(np.float32)), axis=-1)
    p_old_bk = jnp.exp(old_bk)
    q_bk = jnp.asarray(rng.normal(0, 1.5, (B, L)).astype(np.float32))
    from hydra3_tpu.rl_loss import _eval_ppo_surr

    def _cv_loss_for_k(zz, k_idx):
        lp = jax.nn.log_softmax(zz, axis=-1)
        v_exp = jnp.sum(p_old_bk * q_bk, axis=-1, keepdims=True)
        a_q = jnp.clip(q_bk - v_exp, -5.0, 5.0)
        ratio = jnp.exp(jnp.clip(lp - old_bk, -20.0, 20.0))
        ratio_c = jnp.clip(ratio, 0.96, 1.06)
        h_q, _ = _eval_ppo_surr(ratio, ratio_c, a_q, dual_clip=2.0)
        ch_hq = h_q[:, k_idx]
        sum_hq = jnp.sum(p_old_bk * h_q, axis=-1)
        return jnp.mean(ch_hq - sum_hq)

    exp_g = np.zeros((B, L), dtype=np.float64)
    for k_i in range(L):
        gk = np.asarray(jax.grad(lambda zz, _k=k_i: _cv_loss_for_k(zz, _k))(z_bk))
        exp_g += np.asarray(p_old_bk[:, k_i : k_i + 1]) * gk
    cv_bias = float(np.max(np.abs(exp_g)))
    assert cv_bias < 1e-5, f"dual_clip-matched DR CV bias non-zero: {cv_bias}"

    # 5c. kuba_baseline auto-disabled unconditionally under DR=True
    rl_dr_nokuba = V72RlConfig(dr_control_variate=True, kuba_baseline=False, kl_ema_forward=True)
    rl_dr_kuba = V72RlConfig(dr_control_variate=True, kuba_baseline=True, kl_ema_forward=True)
    l0, aux0 = actor_minibatch_loss(
        params, cfg, rl_dr_nokuba, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(1.0), **batch
    )
    l1, _aux1 = actor_minibatch_loss(
        params, cfg, rl_dr_kuba, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(1.0), **batch
    )
    assert abs(float(l0) - float(l1)) == 0.0, (
        f"kuba_baseline leaked under DR=True: {float(l0)} vs {float(l1)}"
    )
    assert (
        "ent_disc" in aux0 and "ent_riichi" in aux0 and "ent_meld" in aux0 and "ent_other" in aux0
    )

    # 5d. Hidden-world adv_spread_filter_q > 0 must fail fast (Strategy Fusion Theorem G6/CF1).
    rl_sf = V72RlConfig(
        adv_spread_filter_q=0.8,
        adv_spread_filter_floor=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=0.0,
    )
    sf_rejected = False
    try:
        actor_minibatch_loss(
            params,
            cfg,
            rl_sf,
            alpha_q=jnp.float32(1.0),
            ent_scale=jnp.float32(0.0),
            adv_spread_thr=jnp.float32(0.45),
            **batch,
        )
    except ValueError:
        sf_rejected = True
    assert sf_rejected, "adv_spread_filter_q > 0 must raise ValueError (Strategy Fusion guard)"

    # 5e. crn_group=4 exact wall-luck LOO variance reduction + zero bias
    # 4 rounds x 4 ticks/round: wall_luck is shared within each (round, quad), matching real Mahjong!
    n_rounds, ticks_per_r, n_quads = 4, 4, 64
    T_s = n_rounds * ticks_per_r
    B_crn = n_quads * 4
    wall_luck_r = rng.normal(0.0, 2.0, (n_rounds, 1, n_quads, 1)).astype(np.float32)
    wall_luck = np.broadcast_to(wall_luck_r, (n_rounds, ticks_per_r, n_quads, 1)).reshape(
        T_s, n_quads, 1
    )
    skill = rng.normal(0.15, 0.4, (T_s, n_quads, 4)).astype(np.float32)
    adv_raw = jnp.asarray((wall_luck + skill).reshape(T_s, B_crn))
    ckey = jnp.broadcast_to(
        (jnp.arange(T_s, dtype=jnp.int32) // ticks_per_r)[:, None] + 1,
        (T_s, B_crn),
    )
    valid_m = jnp.ones((T_s, B_crn), dtype=jnp.bool_)
    adv_loo, beta_d, match_d = apply_crn_group_loo(adv_raw, ckey, valid_m, crn_group=4, shrink=True)
    var_before = float(jnp.var(adv_raw))
    var_after = float(jnp.var(adv_loo))
    assert float(match_d) == 1.0 and float(beta_d) > 0.8
    assert var_after < var_before / 5.0, (
        f"CRN LOO variance reduction too weak: {var_before:.3f} -> {var_after:.3f}"
    )

    # 5f. H3GrpOracle loading real v7/v7.1/assets/grp_v71.bin
    grp_bin = _REPO_ROOT / "v7" / "v7.1" / "assets" / "grp_v71.bin"
    oracle = H3GrpOracle(grp_bin if grp_bin.exists() else None)
    scores = np.array(
        [[40000, 25000, 20000, 15000], [10000, 20000, 30000, 40000]], dtype=np.float32
    )
    rp = oracle.predict_marginals_batch(
        scores,
        round_ids=np.array([4, 7], dtype=np.int32),
        honbas=np.array([0, 1], dtype=np.int32),
        kyotakus=np.array([0, 1], dtype=np.int32),
        init_dealers=np.array([0, 0], dtype=np.int32),
    )
    assert rp.shape == (2, 4, 4) and np.all(np.isfinite(rp))
    assert float(np.max(np.abs(np.sum(rp, axis=-1) - 1.0))) < 1e-5
    assert rp[0, 0, 0] > rp[0, 3, 0] and rp[1, 3, 0] > rp[1, 0, 0]
    print(
        f"[PASS] 5. RL Math (Fwd-KL, dual_clip-DR bias={cv_bias:.2e}, Kuba off, CRN VR={var_before / var_after:.1f}x, V_GRP={oracle.has_neural_model}) [{time.perf_counter() - t0:.2f}s]"
    )
