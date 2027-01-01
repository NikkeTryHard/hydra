from __future__ import annotations

from ._h3_t1_common import (
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    Path,
    V72ModelConfig,
    V72RlConfig,
    _b1_sinkhorn_fwd_impl,
    _cautious_adamw_tensor,
    attnres_source_slots,
    b1_cd1_fused_kl_loss,
    build_edge_type_39x39,
    compute_semimdp_gae,
    count_params,
    forward_model,
    generation_schedule,
    init_model_params,
    init_opt_state,
    jax,
    jnp,
    load_safetensors_params,
    muon_slice_map,
    np,
    optimizer_step,
    param_allows_wd,
    payoff_vector,
    segment_log_softmax,
)


def test_graph_and_attnres() -> None:
    edge = build_edge_type_39x39()
    assert edge.shape == (39, 39)
    assert np.array_equal(edge, edge.T), "39x39 graph edge matrix must be symmetric"
    hist = np.bincount(edge.reshape(-1), minlength=16).tolist()
    expected = [39, 48, 42, 36, 90, 54, 96, 12, 12, 6, 108, 68, 204, 68, 12, 626]
    assert hist == expected, f"Edge histogram mismatch: {hist} != {expected}"
    assert attnres_source_slots(0, 6) == [0]
    assert attnres_source_slots(4, 6) == [0, 4]
    assert attnres_source_slots(9, 6) == [0, 4, 8, 9]
    assert attnres_source_slots(12, 6) == [0, 4, 8, 12]
    print("[PASS] 39x39 graph edge histogram & Block-AttnRes slots")


def test_real_cuda_checkpoint_load_and_forward() -> None:
    ckpt_dir = Path("/home/cachybtw/dev/hydra3/v7/v7.2/runs/official_zero_rl_14m/zero_rl_s1_14m")
    actor_path = ckpt_dir / "actor.ema.safetensors"
    privq_path = ckpt_dir / "privq.ema.safetensors"
    actor_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)

    if actor_path.exists() and privq_path.exists():
        ap = load_safetensors_params(actor_path, actor_cfg, strict=True)
        qp = load_safetensors_params(privq_path, privq_cfg, strict=True)
        src = "REAL zero_rl_s1_14m safetensors"
    else:
        ap = init_model_params(actor_cfg, seed=1)
        qp = init_model_params(privq_cfg, seed=2)
        src = "fresh init"

    n_a = count_params(ap)
    n_q = count_params(qp)
    # Exact unpadded logical element counts at 128-wide Actor / 144-wide PrivQ
    # (CUDA flat buffer adds 32-elem alignment padding between small tensors).
    assert n_a == 13_689_218, f"Actor param count mismatch: {n_a}"
    assert n_q == 13_448_684, f"PrivQ param count mismatch: {n_q}"

    # Verify forward pass shapes & finiteness on synthetic batch B=4, max_TC=64
    rng = np.random.default_rng(8)
    B, M = 4, 64
    tok_pub = jnp.asarray(
        rng.normal(0, 0.5, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    tok_priv = jnp.asarray(
        rng.normal(0, 0.5, (B, 39, PRIV_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([10, 25, 0, 72], dtype=jnp.int32)
    desc = np.full((M, 16), -1, dtype=np.int8)
    gid = np.full((M,), B, dtype=np.int32)
    for b in range(B):
        for k in range(10):
            idx = b * 10 + k
            gid[idx] = b
            desc[idx, 0] = k
            desc[idx, 1] = 1 if k < 8 else (3 if k == 8 else 5)
            desc[idx, 2] = 4 if k < 9 else 1
            desc[idx, 3] = (k * 3) % 34
            desc[idx, 4] = 1 if k == 2 else 0
            desc[idx, 7] = (k * 3) % 34
            if k == 9:
                desc[idx, 8] = (k * 3) % 34
                desc[idx, 11] = 1
    row_s = jnp.asarray([[13, 13, 13, 70]] * B, dtype=jnp.float32)
    col_s = jnp.zeros((B, 37), dtype=jnp.float32).at[:, :34].set(3.0).at[:, 34:].set(1.0)
    col_s = col_s * (109.0 / jnp.sum(col_s, axis=-1, keepdims=True))

    a_out = forward_model(
        ap,
        actor_cfg,
        tok_pub,
        events_u32=ev,
        event_lens=el,
        desc_i8=jnp.asarray(desc),
        cand_game_id=jnp.asarray(gid),
        cd1_row_sums=row_s,
        cd1_col_sums=col_s,
    )
    assert a_out.encoded.shape == (B, 39, 384)
    assert a_out.action_logits.shape == (M,)
    assert float(jnp.max(jnp.abs(a_out.action_logits))) <= 18.0 + 1e-5
    assert a_out.b1_probs.shape == (B, 4, 37)
    row_err = float(jnp.max(jnp.abs(jnp.sum(a_out.b1_probs, axis=-1) - row_s)))
    col_err = float(jnp.max(jnp.abs(jnp.sum(a_out.b1_probs, axis=-2) - col_s)))
    assert row_err < 1e-4 and col_err < 1e-4, f"B1 marginal err: row={row_err}, col={col_err}"

    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    q_out = forward_model(
        qp,
        privq_cfg,
        tok_priv,
        events_u32=ev,
        event_lens=el,
        desc_i8=jnp.asarray(desc),
        cand_game_id=jnp.asarray(gid),
        u4=u4,
        skip_belief_heads=True,
        emit_regret_head=True,
    )
    assert q_out.q_rank4_logits.shape == (M, 4)
    assert q_out.regret_logits.shape == (M,)
    assert float(jnp.min(q_out.action_logits)) >= -1.2 - 1e-5
    assert float(jnp.max(q_out.action_logits)) <= 1.0 + 1e-5
    print(f"[PASS] {src}: Actor={n_a:,} PrivQ={n_q:,} | B1 err row={row_err:.2e} col={col_err:.2e}")


def test_b1_schur_vjp_finite_diff() -> None:
    rng = np.random.default_rng(123)
    B = 2
    logits = jnp.asarray(rng.normal(0, 0.7, (B, 4, 37)).astype(np.float32))
    # Construct valid integer count targets
    T = np.zeros((B, 4, 37), dtype=np.float32)
    for b in range(B):
        for j in range(34):
            for _ in range(3):
                T[b, rng.integers(0, 4), j] += 1.0
        for j in range(34, 37):
            T[b, rng.integers(0, 4), j] += 1.0
    T_j = jnp.asarray(T)
    r_j = jnp.sum(T_j, axis=-1)
    u_j = jnp.sum(T_j, axis=-2)

    g_schur = jax.grad(lambda z: b1_cd1_fused_kl_loss(z, T_j, r_j, u_j))(logits)

    def _unrolled_kl(z):
        P = _b1_sinkhorn_fwd_impl(z, r_j, u_j, max_iters=60)
        pos = T_j > 0.0
        ts = jnp.where(pos, T_j, 1.0)
        kl = jnp.where(pos, ts * (jnp.log(ts) - jnp.log(jnp.maximum(P, 1.0e-30))), 0.0) - T_j + P
        n_unseen = jnp.maximum(jnp.sum(r_j, axis=-1), 1.0)
        return jnp.mean(jnp.sum(kl, axis=(-2, -1)) / n_unseen)

    g_unr = jax.grad(_unrolled_kl)(logits)
    max_abs = float(jnp.max(jnp.abs(g_unr - g_schur)))
    rel = float(jnp.linalg.norm(g_unr - g_schur) / jnp.linalg.norm(g_unr))
    assert rel < 1e-6 and max_abs < 1e-5, (
        f"B1 Schur VJP vs unrolled AD mismatch: rel={rel}, max_abs={max_abs}"
    )
    print(
        f"[PASS] B1_CD1 4x4 Schur VJP vs 60-iter unrolled AD: max_abs={max_abs:.2e}, rel={rel:.2e}"
    )


def test_coupled_dr_vrpo_gradient_exactness() -> None:
    """Verify autodiff of coupled-clipping DR matches all_actions_qpriv.cu analytical g_lp to <1e-6."""
    rng = np.random.default_rng(99)
    B, L = 8, 7
    M = B * L + 8
    gid = np.full((M,), B, dtype=np.int32)
    offs = np.arange(B, dtype=np.int32) * L
    for b in range(B):
        gid[b * L : (b + 1) * L] = b
    gid_j = jnp.asarray(gid)

    logits = jnp.asarray(rng.normal(0, 1.2, (M,)).astype(np.float32))
    old_logits = jnp.asarray(rng.normal(0, 1.2, (M,)).astype(np.float32))
    old_lp, p_old = segment_log_softmax(old_logits, gid_j, B)
    q_priv = jnp.asarray(rng.normal(0, 0.8, (M,)).astype(np.float32))
    adv_td = jnp.asarray(rng.normal(0, 1.5, (B,)).astype(np.float32))
    ch_flat = jnp.asarray(offs + rng.integers(0, L, size=B), dtype=jnp.int32)

    alpha_q = 0.75
    r_lo, r_hi, dual_clip, adv_clip = 0.80, 1.28, 2.0, 5.0

    def _pg_obj(z):
        logp, _ = segment_log_softmax(z, gid_j, B)
        valid = gid_j < B
        v_exp = jax.ops.segment_sum(
            jnp.where(valid, p_old * q_priv, 0.0), gid_j, num_segments=B + 1
        )[:B]
        ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
        ratio_clip = jnp.clip(ratio, r_lo, r_hi)
        a_q = jnp.clip(q_priv - v_exp[jnp.minimum(gid_j, B - 1)], -adv_clip, adv_clip)
        h_q = jnp.minimum(ratio * a_q, ratio_clip * a_q)
        sum_pold_hq = jax.ops.segment_sum(
            jnp.where(valid, p_old * h_q, 0.0), gid_j, num_segments=B + 1
        )[:B]
        m_uc = jnp.minimum(ratio[ch_flat] * adv_td, ratio_clip[ch_flat] * adv_td)
        h_dapo = jnp.where(adv_td < 0.0, jnp.maximum(m_uc, dual_clip * adv_td), m_uc)
        return jnp.sum(-h_dapo + alpha_q * (h_q[ch_flat] - sum_pold_hq)) / float(B)

    g_ad = np.asarray(jax.grad(_pg_obj)(logits))

    # Analytical formula from all_actions_qpriv.cu:128-216
    logp_np, pi_np = [np.asarray(x) for x in segment_log_softmax(logits, gid_j, B)]
    old_lp_np, p_old_np = np.asarray(old_lp), np.asarray(p_old)
    q_np, adv_np, ch_np = np.asarray(q_priv), np.asarray(adv_td), np.asarray(ch_flat)
    g_ref = np.zeros_like(g_ad)
    for b in range(B):
        sl = slice(b * L, (b + 1) * L)
        v_exp_b = float(np.sum(p_old_np[sl] * q_np[sl]))
        a_q_b = np.clip(q_np[sl] - v_exp_b, -adv_clip, adv_clip)
        rho = np.exp(np.clip(logp_np[sl] - old_lp_np[sl], -20.0, 20.0))
        rho_c = np.clip(rho, r_lo, r_hi)
        i_q = (rho * a_q_b <= rho_c * a_q_b).astype(np.float32)
        g_lp = -alpha_q * i_q * p_old_np[sl] * rho * a_q_b
        k = int(ch_np[b] - b * L)
        m_uc_k = min(rho[k] * adv_np[b], rho_c[k] * adv_np[b])
        if adv_np[b] < 0.0:
            i_dapo = float(
                (m_uc_k >= dual_clip * adv_np[b]) and (rho[k] * adv_np[b] <= rho_c[k] * adv_np[b])
            )
        else:
            i_dapo = float(rho[k] * adv_np[b] <= rho_c[k] * adv_np[b])
        g_lp[k] += alpha_q * i_q[k] * rho[k] * a_q_b[k] - i_dapo * rho[k] * adv_np[b]
        g_ref[sl] = (g_lp - pi_np[sl] * np.sum(g_lp)) / float(B)

    max_diff = float(np.max(np.abs(g_ad - g_ref)))
    assert max_diff < 1e-6, f"DR/VRPO analytical vs autodiff mismatch: {max_diff}"

    # Verify EXACT zero-bias cancellation E_{a_ch ~ pi_old}[grad L_CV] == 0 even off-policy!
    grad_cv_exp = np.zeros(M, dtype=np.float64)
    for k_idx in range(L):
        ch_k = jnp.asarray(offs + k_idx, dtype=jnp.int32)

        def _cv_only(z, ch_k=ch_k):
            logp, _ = segment_log_softmax(z, gid_j, B)
            valid = gid_j < B
            v_exp = jax.ops.segment_sum(
                jnp.where(valid, p_old * q_priv, 0.0), gid_j, num_segments=B + 1
            )[:B]
            ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
            ratio_clip = jnp.clip(ratio, r_lo, r_hi)
            a_q = jnp.clip(q_priv - v_exp[jnp.minimum(gid_j, B - 1)], -adv_clip, adv_clip)
            h_q = jnp.minimum(ratio * a_q, ratio_clip * a_q)
            sum_pold_hq = jax.ops.segment_sum(
                jnp.where(valid, p_old * h_q, 0.0), gid_j, num_segments=B + 1
            )[:B]
            return jnp.sum(alpha_q * (h_q[ch_k] - sum_pold_hq)) / float(B)

        gk = np.asarray(jax.grad(_cv_only)(logits))
        for b in range(B):
            grad_cv_exp[b * L : (b + 1) * L] += p_old_np[b * L + k_idx] * gk[b * L : (b + 1) * L]
    cv_bias = float(np.max(np.abs(grad_cv_exp)))
    assert cv_bias < 1e-6, f"Coupled-clipping CV expectation non-zero: {cv_bias}"
    print(f"[PASS] Coupled-Clipping DR/VRPO grad diff={max_diff:.2e} | E[grad L_CV]={cv_bias:.2e}")


def test_muon_simbav2_and_schedules() -> None:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    rl_cfg = V72RlConfig(gens=1280, critic_warmup_gens=15, lr_warmup_gens=40)
    params = init_model_params(cfg, seed=11)
    opt = init_opt_state(params, cfg)
    grads = jax.tree.map(lambda x: jnp.ones_like(x) * 0.01, params)

    new_p, _new_opt, om = optimizer_step(
        params, grads, opt, cfg, lr=jnp.float32(1e-4), region_b_wd=0.02, rl_cfg=rl_cfg
    )
    assert not bool(om.nonfinite)
    # Verify packed Region-B Cautious-AdamW is 100% BIT-EXACT (max_abs == 0.0) to per-tensor loop!
    slices_map = muon_slice_map(cfg)
    rng = np.random.default_rng(707)
    r_grads = {
        k: jnp.asarray(rng.normal(0, 0.05, v.shape).astype(np.float32)) for k, v in params.items()
    }
    r_opt = opt._replace(
        step=jnp.int32(3),
        adam_m={
            k: jnp.asarray(rng.normal(0, 0.02, v.shape).astype(np.float32))
            for k, v in opt.adam_m.items()
        },
        adam_v={
            k: jnp.asarray(rng.uniform(0.0, 0.01, v.shape).astype(np.float32))
            for k, v in opt.adam_v.items()
        },
    )
    np_p, np_opt, np_om = optimizer_step(
        params, r_grads, r_opt, cfg, lr=jnp.float32(1e-4), region_b_wd=0.03, rl_cfg=rl_cfg
    )
    clip_s = float(min(1.0, rl_cfg.max_grad_norm / max(float(np_om.grad_norm_total), 1e-12)))
    t_f = jnp.float32(4.0)
    bc1_inv = 1.0 / (1.0 - (rl_cfg.adam_beta1**t_f))
    bc2_inv = 1.0 / (1.0 - (rl_cfg.adam_beta2**t_f))
    rb_max_diff = 0.0
    for k, w in params.items():
        if k in slices_map:
            continue
        lr_k = (
            jnp.float32(1e-4) * jnp.float32(rl_cfg.event_gru_dw_lr_mult)
            if k in ("event_gru.dw1_w", "event_gru.dw2_w")
            else jnp.float32(1e-4)
        )
        w_ref, m_ref, v_ref = _cautious_adamw_tensor(
            w,
            r_grads[k] * clip_s,
            r_opt.adam_m[k],
            r_opt.adam_v[k],
            lr=lr_k,
            wd=0.03 if param_allows_wd(k) else 0.0,
            beta1=rl_cfg.adam_beta1,
            beta2=rl_cfg.adam_beta2,
            eps=rl_cfg.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            wd_lr=jnp.float32(1e-4),
        )
        rb_max_diff = max(
            rb_max_diff,
            float(jnp.max(jnp.abs(np_p[k] - w_ref))),
            float(jnp.max(jnp.abs(np_opt.adam_m[k] - m_ref))),
            float(jnp.max(jnp.abs(np_opt.adam_v[k] - v_ref))),
        )
    assert rb_max_diff == 0.0, f"Packed Region-B Cautious-AdamW not bit-exact: {rb_max_diff}"
    # Verify SimBaV2 per-row unit-sphere L2 norm == 1.0 (eps=1e-6)
    for k in ("critic.w_sb1", "critic.w_sb2"):
        row_norms = np.asarray(jnp.linalg.norm(new_p[k], axis=-1))
        assert np.max(np.abs(row_norms - 1.0)) < 1e-4, f"{k} not unit-sphere: {row_norms[:4]}"

    # Verify Commit-E independent critic warmup clock (gen 15 == 100% critic_lr, NOT 1/40!)
    s1 = generation_schedule(1, rl_cfg)
    s15 = generation_schedule(15, rl_cfg)
    assert s1["critic_only"] and s15["critic_only"]
    assert abs(s1["critic_lr"] - rl_cfg.critic_lr / 15.0) < 1e-9
    assert abs(s15["critic_lr"] - rl_cfg.critic_lr) < 1e-9
    print(
        f"[PASS] MuonV72 + Packed Region-B Cautious-AdamW (diff={rb_max_diff:.1e}) + SimBaV2 L2 + "
        f"Commit-E critic warmup (gen1={s1['critic_lr']:.2e}, gen15={s15['critic_lr']:.2e})"
    )


def test_semimdp_gae_and_qboost() -> None:
    T, B = 6, 2
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    out = compute_semimdp_gae(
        actor_seat=jnp.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 1], [1, 2]], dtype=jnp.int32),
        rewards4=jnp.zeros((T, B, 4), dtype=jnp.float32).at[5, 0].set(u4),
        ds4_pts=jnp.zeros((T, B, 4), dtype=jnp.float32),
        term_done=jnp.zeros((T, B), dtype=jnp.bool_).at[5, 0].set(True),
        kyoku_done=jnp.zeros((T, B), dtype=jnp.bool_),
        term_rank4_abs=jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (T, B, 4)),
        v_exp=jnp.zeros((T, B), dtype=jnp.float32),
        q_chosen=jnp.zeros((T, B), dtype=jnp.float32),
        boot_rp_abs=jnp.full((B, 4, 4), 0.25, dtype=jnp.float32),
        u4=u4,
        gamma=1.0,
        gae_lambda=1.0,
        use_q_boost=True,
    )
    # Game 0 seat 0 acts at t=0 and t=4, terminates at t=5 with rank 0 (u4[0] = +1.0)
    assert abs(float(out.returns[4, 0]) - 1.0) < 1e-6
    assert abs(float(out.returns[0, 0]) - 1.0) < 1e-6
    assert abs(float(out.rank4_soft_tgt[4, 0, 0, 0]) - 1.0) < 1e-6
    print("[PASS] 4-seat Semi-MDP GAE & Q-Boosting")
