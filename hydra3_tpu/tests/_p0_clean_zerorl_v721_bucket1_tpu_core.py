from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        _REPO_ROOT,
        H3GrpOracle,
        Path,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        generation_schedule,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_opt_state_safetensors,
        math,
        np,
        optimizer_step,
        os,
        payoff_vector,
        save_opt_state_safetensors,
        sys,
        tempfile,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        _REPO_ROOT,
        H3GrpOracle,
        Path,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        generation_schedule,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_opt_state_safetensors,
        math,
        np,
        optimizer_step,
        os,
        payoff_vector,
        save_opt_state_safetensors,
        sys,
        tempfile,
        time,
    )


def test_13_v721_bucket1_tpu_core() -> None:
    """Fast unit tests for Hydra 7.2.1 Bucket-1 TPU Core locks."""
    import importlib.util

    from hydra3_tpu.kernels.backbone_vert_train import _allow_dual_512, _resolve_tiling
    from hydra3_tpu.kernels.event_gru_vmem import _choose_fused_bt
    from hydra3_tpu.rl_loss import (
        _conditional_riichi_dama_fkl_dense,
        _conditional_riichi_dama_fkl_ragged,
        bce_with_logits_mean,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
    )
    from hydra3_tpu.vgrp_h3grp2 import h3grp2_plackett_luce_probs24

    t0 = time.perf_counter()

    # 13a. 21m (W=512) Pallas VMEM unlocks
    assert _choose_fused_bt(256, 512, fp32_matmul=False) == (256, 256)
    assert _choose_fused_bt(192, 512, fp32_matmul=False) == (256, 256)
    assert _choose_fused_bt(256, 640, fp32_matmul=False) == (128, 256)
    old_libtpu = os.environ.get("LIBTPU_INIT_ARGS")
    try:
        os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=98304"
        assert _allow_dual_512(384) and _allow_dual_512(512) and (not _allow_dual_512(640))
        assert _resolve_tiling(16, W=512)[0] is True
        os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=73728"
        assert _allow_dual_512(384) and (not _allow_dual_512(512))
        assert _resolve_tiling(16, W=512)[0] is False
    finally:
        if old_libtpu is None:
            os.environ.pop("LIBTPU_INIT_ARGS", None)
        else:
            os.environ["LIBTPU_INIT_ARGS"] = old_libtpu

    # 13b. VC-PPO Decoupled-GAE (gae_c untruncated lam_critic=1.0, exact Ch20=1.0, exact VR-2 cancellation)
    T_g, B_g = 6, 2
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    seat = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    # Kyoku 0: t=0,1,2 (kyoku_done at t=2); Kyoku 1: t=3,4,5 (term_done at t=5)
    td = jnp.zeros((T_g, B_g), dtype=jnp.bool_).at[5, :].set(True)
    kd = jnp.zeros((T_g, B_g), dtype=jnp.bool_).at[2, :].set(True).at[5, :].set(True)
    trk = jnp.broadcast_to(jnp.array([0, 1, 2, 3], dtype=jnp.int32), (T_g, B_g, 4))
    rew = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32).at[5, :, 0].set(1.0)
    ds = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32)
    v_exp = jnp.array([[0.1, 0.2], [0.15, 0.25], [0.2, 0.3], [0.35, 0.4], [0.5, 0.6], [0.7, 0.8]])
    q_ch = v_exp + 0.05
    boot_rp = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B_g, 4, 4))

    gae_none = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=None,
    )
    gae_c1 = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.98),
    )
    gae_c50 = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.50),
    )
    # c_inter=1.0 matches legacy bit-for-bit; critic returns & rp are 100% invariant to gae_lam_inter!
    assert float(jnp.max(jnp.abs(gae_none.adv_td - gae_c1.adv_td))) < 1e-6
    assert float(jnp.max(jnp.abs(gae_none.returns - gae_c50.returns))) == 0.0
    assert float(jnp.max(jnp.abs(gae_none.rank4_soft_tgt - gae_c50.rank4_soft_tgt))) == 0.0
    # Kyoku 1 (t=3..5) actor adv is unchanged; Kyoku 0 (t=0..2) is shrunk across the t=2 boundary!
    assert float(jnp.max(jnp.abs(gae_none.adv_td[3:] - gae_c50.adv_td[3:]))) == 0.0
    assert float(jnp.max(jnp.abs(gae_none.adv_td[:3] - gae_c50.adv_td[:3]))) > 1e-3

    # Exact VR-2 Ch-20 == 1.0 AND exact cancellation of a +eps future-kyoku shock under c_inter = 0.50/0.98!
    eps_shock = jnp.float32(0.40)
    rew_shock = rew.at[4, 0, 0].add(eps_shock)
    gae_shock = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew_shock,
        ds4_pts=ds,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.50),
    )
    delta_ch = jnp.zeros((T_g, B_g, 4, 21), dtype=jnp.float32)
    delta_ch = delta_ch.at[4, 0, 0, 0].set(-eps_shock)  # cancels shock at t=4 across t=2 boundary
    delta_ch = delta_ch.at[2, 1, 0, 20].set(0.75)  # Ch 20 opening-deal CV stamped at kd_only (t=2)
    w_lag = jnp.zeros((21,), dtype=jnp.float32).at[0].set(1.0).at[20].set(1.0)
    lc_g = jnp.full((T_g, B_g), 2, dtype=jnp.int32)
    desc_g = jnp.zeros((T_g, B_g, 32, 16), dtype=jnp.int8)
    old_g = jnp.full((T_g, B_g, 32), -1e30, dtype=jnp.float32).at[:, :, :2].set(math.log(0.5))
    q_g = jnp.zeros((T_g, B_g, 32), dtype=jnp.float32)
    ch_g = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    adv_vr2_shock, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=gae_shock.adv_td,
        actor_seat_tb=seat,
        term_done_tb=td,
        kyoku_done_tb=kd,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=jnp.ones((T_g, B_g), dtype=jnp.bool_),
        legal_counts_tb=lc_g,
        desc_bk_tb=desc_g,
        old_lp_tb=old_g,
        q_priv_tb=q_g,
        ch_local_tb=ch_g,
        gamma=1.0,
        gae_lambda=0.98,
        gae_lam_inter=jnp.float32(0.50),
        dr_control_variate=False,
    )
    # Lane 0: shock at t=4 is canceled to < 1e-6 at EVERY step t=0..4 (across the kd_only boundary)!
    cancel_err = float(jnp.max(jnp.abs(adv_vr2_shock[:5, 0] - gae_c50.adv_td[:5, 0])))
    assert cancel_err < 1e-6, f"Decoupled-GAE VR-2 cancellation error: {cancel_err}"
    # Lane 1: Ch 20 stamped at t=2 enters t=2 at exact 1.0 (+0.75, NOT c_inter * 0.75)!
    ch20_t2 = float(adv_vr2_shock[2, 1] - gae_c50.adv_td[2, 1])
    assert abs(ch20_t2 - 0.75) < 1e-6, f"VR-2 Ch 20 attenuated at kd_only: {ch20_t2}"

    # 13c. Conditional log-space binary Tenpai-Dama-vs-Riichi FKL (exact 0.0 grad on junk folds & wins)
    desc_rd = np.full((4, 32, 16), -1, dtype=np.int8)
    lc_rd = np.array([4, 5, 3, 2], dtype=np.int32)
    # State 0 (active): slot 0 Riichi(face=5), slot 1 Dama(face=5), slot 2 JunkFold(face=12), slot 3 Ankan
    desc_rd[0, 0, [1, 3, 6]] = [3, 5, 1]
    desc_rd[0, 1, [1, 3, 6]] = [1, 5, 0]
    desc_rd[0, 2, [1, 3, 6]] = [1, 12, 0]
    desc_rd[0, 3, [1, 3, 6]] = [7, 20, 0]
    # State 1 (has_win=True): same + Tsumo at slot 4
    desc_rd[1, :4] = desc_rd[0, :4]
    desc_rd[1, 4, [1, 3, 6]] = [10, 5, 0]
    # State 2 (no Riichi): discards only
    desc_rd[2, 0, [1, 3, 6]] = [1, 5, 0]
    desc_rd[2, 1, [1, 3, 6]] = [2, 6, 0]
    desc_rd[2, 2, [1, 3, 6]] = [1, 12, 0]
    # State 3 (Riichi on face=5, discard only on face=12 => S_D empty)
    desc_rd[3, 0, [1, 3, 6]] = [3, 5, 1]
    desc_rd[3, 1, [1, 3, 6]] = [1, 12, 0]

    z_rd = (
        jnp.zeros((4, 32), dtype=jnp.float32).at[0, 0].set(3.0).at[0, 1].set(-1.0).at[0, 2].set(0.5)
    )
    valid_rd = jnp.arange(32, dtype=jnp.int32)[None, :] < jnp.asarray(lc_rd)[:, None]
    desc_rd_j = jnp.asarray(desc_rd)
    kind_rd = desc_rd_j[:, :, 1].astype(jnp.int32)
    face_rd = desc_rd_j[:, :, 3].astype(jnp.int32)
    decl_rd = desc_rd_j[:, :, 6].astype(jnp.int32)
    has_win_rd = jnp.any(valid_rd & ((kind_rd == 9) | (kind_rd == 10)), axis=-1)

    def _rd_sum(z_in):
        loss_b, _ = _conditional_riichi_dama_fkl_dense(
            z_in, valid_rd, kind_rd, face_rd, decl_rd, has_win_rd, 0.25
        )
        return jnp.sum(loss_b)

    loss_rd_b, act_rd_b = _conditional_riichi_dama_fkl_dense(
        z_rd, valid_rd, kind_rd, face_rd, decl_rd, has_win_rd, 0.25
    )
    g_rd = jax.grad(_rd_sum)(z_rd)
    assert bool(act_rd_b[0]) and (not bool(jnp.any(act_rd_b[1:])))
    assert float(loss_rd_b[0]) > 0.0 and float(jnp.max(jnp.abs(loss_rd_b[1:]))) == 0.0
    assert float(g_rd[0, 1]) < 0.0 and float(g_rd[0, 0]) > 0.0
    assert abs(float(g_rd[0, 0] + g_rd[0, 1])) < 1e-6
    assert float(g_rd[0, 2]) == 0.0 and float(g_rd[0, 3]) == 0.0  # junk fold & Ankan exact 0.0!
    assert float(jnp.max(jnp.abs(g_rd[1:]))) == 0.0  # has_win / empty S_R / empty S_D exact 0.0!

    # Dense vs ragged parity
    g_rag_list, desc_rag_list, z_rag_list = [], [], []
    for bi in range(4):
        for ki in range(int(lc_rd[bi])):
            g_rag_list.append(bi)
            desc_rag_list.append(desc_rd[bi, ki])
            z_rag_list.append(float(z_rd[bi, ki]))
    g_rag = jnp.asarray(g_rag_list, dtype=jnp.int32)
    loss_rag_b, act_rag_b = _conditional_riichi_dama_fkl_ragged(
        jnp.asarray(z_rag_list, dtype=jnp.float32),
        jnp.ones((len(g_rag_list),), dtype=jnp.bool_),
        g_rag,
        g_rag,
        jnp.asarray(np.stack(desc_rag_list, axis=0), dtype=jnp.int8),
        has_win_rd,
        4,
        0.25,
    )
    assert bool(jnp.array_equal(act_rd_b, act_rag_b))
    assert float(jnp.max(jnp.abs(loss_rd_b - loss_rag_b))) < 1e-6

    # 13d. b2_pos_weight (exact 4.0x positive grad, 1.0x negative grad, extreme-logit finite)
    x_b2 = jnp.array([[[0.5, -0.5, 50.0, -50.0]]], dtype=jnp.float32)
    y_b2 = jnp.array([[[1.0, 0.0, 1.0, 0.0]]], dtype=jnp.float32)
    g_b2_1 = jax.grad(lambda z: bce_with_logits_mean(z, y_b2, pos_weight=1.0))(x_b2)
    g_b2_4 = jax.grad(lambda z: bce_with_logits_mean(z, y_b2, pos_weight=4.0))(x_b2)
    assert bool(jnp.all(jnp.isfinite(g_b2_4)))
    assert abs(float(g_b2_4[0, 0, 0]) - 4.0 * float(g_b2_1[0, 0, 0])) < 1e-6
    assert abs(float(g_b2_4[0, 0, 1]) - float(g_b2_1[0, 0, 1])) < 1e-6

    # 13e. pion_start_gen handoff (Clean AdamW -> zeroed muon_m + 20g ramp) & event_gru_dw_lr_mult=5.0
    tiny_a = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=1, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    p0 = init_model_params(tiny_a, seed=901)
    rng = np.random.default_rng(902)
    g0 = {k: jnp.asarray(rng.normal(0.0, 0.02, v.shape).astype(np.float32)) for k, v in p0.items()}
    rl_pw = V72RlConfig(
        opt_mode="pion",
        pion_start_gen=256,
        event_gru_dw_lr_mult=5.0,
        muon_bf16_ns=False,
        muon_wd=0.0,
        region_b_wd=0.0,
    )
    opt_pw = init_opt_state(p0, tiny_a, use_muon=True, opt_mode="pion", pion_warmup_adam=True)
    # Seed non-zero muon_m to verify gen == pion_start_gen + 1 cleanly zeroes it!
    opt_pw = opt_pw._replace(muon_m={k: jnp.full_like(v, 9.0) for k, v in opt_pw.muon_m.items()})
    p_w10, opt_w10, om_w10 = optimizer_step(
        p0, g0, opt_pw, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw, gen=10
    )
    assert not bool(om_w10.nonfinite)
    # During warmup (gen <= 256): muon_m untouched, event_gru.dw1_w moved ~5x vs 1x reference
    assert float(jnp.max(jnp.abs(opt_w10.muon_m["layers.0.w_down"] - 9.0))) == 0.0
    rl_pw_1x = V72RlConfig(
        opt_mode="pion",
        pion_start_gen=256,
        event_gru_dw_lr_mult=1.0,
        muon_bf16_ns=False,
        muon_wd=0.0,
        region_b_wd=0.0,
    )
    p_w10_1x, _, _ = optimizer_step(
        p0, g0, opt_pw, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw_1x, gen=10
    )
    dw_ratio = float(
        jnp.linalg.norm(p_w10["event_gru.dw1_w"] - p0["event_gru.dw1_w"])
        / jnp.maximum(jnp.linalg.norm(p_w10_1x["event_gru.dw1_w"] - p0["event_gru.dw1_w"]), 1e-12)
    )
    assert abs(dw_ratio - 5.0) < 1e-5, f"event_gru.dw1_w LR mult expected 5.0, got {dw_ratio}"
    # At gen=257 (handoff): muon_m zeroed before update (not 0.95*9.0!) and Region-A uses 1/20 ramp
    p_257, opt_257, _ = optimizer_step(
        p0, g0, opt_w10, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw, gen=257
    )
    assert float(jnp.max(jnp.abs(opt_257.muon_m["layers.0.w_down"]))) < 0.5, (
        "muon_m was not zeroed at gen == pion_start_gen + 1!"
    )
    opt_zero_m = opt_w10._replace(muon_m={k: jnp.zeros_like(v) for k, v in opt_w10.muon_m.items()})
    p_276, _, _ = optimizer_step(
        p0, g0, opt_zero_m, tiny_a, lr=jnp.float32(1e-3), region_b_wd=0.0, rl_cfg=rl_pw, gen=276
    )
    ramp_ratio = float(
        jnp.linalg.norm(p_257["layers.0.w_down"] - p0["layers.0.w_down"])
        / jnp.maximum(jnp.linalg.norm(p_276["layers.0.w_down"] - p0["layers.0.w_down"]), 1e-12)
    )
    assert abs(ramp_ratio - (1.0 / 20.0)) < 1e-4, f"20-gen Pion ramp mismatch: {ramp_ratio}"

    # 13f. Soft-Hyperball snapshotted R_l non-drift + hyperball_start_gen + opt_state round-trip
    rl_hb = V72RlConfig(
        opt_mode="pion",
        enable_hyperball=True,
        hyperball_start_gen=2,
        hyperball_muon_lr_ratio=4.2,
        muon_wd=0.20,
        muon_bf16_ns=False,
    )
    opt_hb = init_opt_state(p0, tiny_a, use_muon=True, enable_hyperball=True, opt_mode="pion")
    assert opt_hb.hyperball_r is not None
    # Before hyperball_start_gen (gen=1,2): hyperball_r remains 0.0 (never locks Gen-0 radii!)
    p_hb, opt_hb, _ = optimizer_step(
        p0, g0, opt_hb, tiny_a, lr=jnp.float32(5e-3), region_b_wd=0.01, rl_cfg=rl_hb, gen=2
    )
    assert opt_hb.hyperball_r is not None
    assert float(jnp.max(jnp.abs(opt_hb.hyperball_r["layers.0.w_down"]))) == 0.0
    # First active Hyperball gen (gen=3): captures exact post-gen-2 radius R_snap and locks forever!
    r_pre_snap = float(jnp.linalg.norm(p_hb["layers.0.w_down"]))
    p_hb, opt_hb, _ = optimizer_step(
        p_hb, g0, opt_hb, tiny_a, lr=jnp.float32(5e-3), region_b_wd=0.01, rl_cfg=rl_hb, gen=3
    )
    assert opt_hb.hyperball_r is not None
    r_snap = float(opt_hb.hyperball_r["layers.0.w_down"][0])
    assert abs(r_snap - r_pre_snap) < 1e-5
    for g_step in range(4, 14):
        p_hb, opt_hb, _ = optimizer_step(
            p_hb,
            g0,
            opt_hb,
            tiny_a,
            lr=jnp.float32(5e-3),
            region_b_wd=0.01,
            rl_cfg=rl_hb,
            gen=g_step,
        )
    assert opt_hb.hyperball_r is not None
    assert float(opt_hb.hyperball_r["layers.0.w_down"][0]) == r_snap, "Snapshotted R_l drifted!"
    r_after = float(jnp.linalg.norm(p_hb["layers.0.w_down"]))
    assert abs(r_after - r_snap) / max(r_snap, 1e-8) < 1e-5, (
        f"Weight norm drifted: {r_after} vs {r_snap}"
    )
    with tempfile.TemporaryDirectory() as td:
        p_ohb = Path(td) / "opt_hb.safetensors"
        save_opt_state_safetensors(p_ohb, opt_hb)
        opt_hb_rt = load_opt_state_safetensors(
            p_ohb, p_hb, tiny_a, use_muon=True, enable_hyperball=True, opt_mode="pion"
        )
        assert opt_hb_rt.hyperball_r is not None
        assert float(opt_hb_rt.hyperball_r["layers.0.w_down"][0]) == r_snap

    # 13g. Stage-Relative WSD clock (P2-08) + lam_inter / kl_ema anneal + West Plackett-Luce + cb TV + CLI
    rl_wsd = V72RlConfig(
        gens=3840,
        stage_start_gen=2560,
        stage_target_gens=1280,
        schedule_mode="wsd",
        wsd_stable_frac=0.82,
        critic_warmup_gens=0,
        lr_warmup_gens=20,
        actor_lr=1.0e-4,
        lr_min_ratio=0.10,
        gae_lambda=0.98,
        gae_lam_inter_start=0.98,
        gae_lam_inter_end=0.50,
        gae_lam_inter_anneal_gens=320,
        kl_ema_beta=0.02,
        kl_ema_end=0.005,
    )
    sw1 = generation_schedule(2561, rl_wsd)
    sw20 = generation_schedule(2580, rl_wsd)
    sw_st = generation_schedule(2560 + 20 + round(0.82 * 1260), rl_wsd)
    sw_end = generation_schedule(3840, rl_wsd)
    assert abs(float(sw1["actor_lr"]) - 1.0e-4 / 20.0) < 1e-10
    assert abs(float(sw20["actor_lr"]) - 1.0e-4) < 1e-10
    assert abs(float(sw_st["actor_lr"]) - 1.0e-4) < 1e-10
    assert abs(float(sw_end["actor_lr"]) - 1.0e-5) < 1e-10
    assert abs(float(sw1["gae_lam_inter"]) - 0.98) < 1e-6
    assert abs(float(generation_schedule(2560 + 320, rl_wsd)["gae_lam_inter"]) - 0.50) < 1e-6
    assert abs(float(sw1["kl_ema_beta"]) - 0.02) < 1e-6
    assert abs(float(sw_end["kl_ema_beta"]) - 0.005) < 1e-6

    # West rounds (gk=8 vs gk=11) must NOT collapse to identical temperatures in Plackett-Luce fallback
    sc_w = np.array([[28000.0, 26000.0, 24000.0, 22000.0]], dtype=np.float32)
    p_w1 = np.asarray(h3grp2_plackett_luce_probs24(np.array([8]), sc_w))
    p_w4 = np.asarray(h3grp2_plackett_luce_probs24(np.array([11]), sc_w))
    assert float(np.max(np.abs(p_w1 - p_w4))) > 0.01, (
        "West rounds gk=8..11 collapsed to identical PL!"
    )
    ora_pl = H3GrpOracle(None)
    m_w1 = ora_pl.predict_marginals_batch(
        sc_w, np.array([8]), np.array([0]), np.array([0]), np.array([0])
    )
    m_w4 = ora_pl.predict_marginals_batch(
        sc_w, np.array([11]), np.array([0]), np.array([0]), np.array([0])
    )
    assert float(np.max(np.abs(m_w1 - m_w4))) > 0.01

    # TerminalVerifiedRing fallback cb_or_still4th carve-out preserves w_t >= 6.0 on win_legal=True
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    ring_cb = TerminalVerifiedRing(
        1, 4, u4_np, capacity=16, unif_eval_cap=16, seed=903, p_calib=0.0, c_tv=0.17
    )
    # p_train = min(1, 0.17 * 6) = 1.0 on cb_or_still4th=True vs 0.17 * 1 = 0.17 on normal win_legal
    cb_hits = 0
    for _ in range(32):
        idx_cb = ring_cb.select_capture_indices(
            0,
            np.full((4,), 3, dtype=np.int32),
            np.zeros((4,), dtype=np.uint8),
            np.zeros((4,), dtype=np.uint8),
            win_legal=np.ones((4,), dtype=np.bool_),
            cb_or_still4th=np.array([False, True, False, False], dtype=np.bool_),
        )
        if 1 in idx_cb.tolist():
            cb_hits += 1
    assert cb_hits == 32, f"cb_or_still4th fallback carve-out failed: hits={cb_hits}/32"

    # CLI safe v7.2.1 defaults & locked new flags
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_v721", str(script_path))
    assert spec is not None and spec.loader is not None
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)
    old_argv = sys.argv
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        pa = tmod.parse_args()
        assert pa.kl_unif_beta == 0.0 and pa.kl_unif_end == 0.0 and pa.kl_old_beta == 0.0
        assert pa.critic_lr_exp == 1.0 and pa.critic_muon_wd == 0.03
        assert pa.critic_replay_passes == 1 and pa.kl_ema_beta == 0.005
        assert pa.schedule_mode == "wsd" and pa.alpha_q_end == 1.0
        assert pa.pion_start_gen == 0 and pa.hyperball_start_gen == 0
        assert abs(pa.hyperball_muon_lr_ratio - 4.2) < 1e-9 and abs(pa.muon_wd - 0.01) < 1e-9
        assert abs(pa.b2_pos_weight - 4.0) < 1e-9 and pa.kl_riichi_dama_beta == 0.0
        assert abs(pa.p_dama_target - 0.25) < 1e-9 and abs(pa.event_gru_dw_lr_mult - 5.0) < 1e-9
        assert abs(pa.wsd_stable_frac - 0.82) < 1e-9 and pa.new_stage is False
    finally:
        sys.argv = old_argv

    print(
        f"[PASS] 13. Hydra 7.2.1 Bucket-1 TPU Core (21m VMEM, Decoupled-GAE VR-2 err={cancel_err:.2e}, "
        f"Riichi-Dama FKL, b2_pos_weight, pion_start_gen, Soft-HB R_l, Stage-WSD, West PL, cb TV, CLI) "
        f"[{time.perf_counter() - t0:.2f}s]"
    )
