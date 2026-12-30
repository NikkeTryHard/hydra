from __future__ import annotations

try:
    from _vr3_zero_bias_common import (
        V72RlConfig,
        _eval_hbspo_surr,
        _make_dense_actor_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        actor_qpub_rank4_distill_loss,
        hlgauss_soft_blend_ce_loss,
        init_model_params,
        jax,
        jnp,
        mock,
        np,
        rank4_soft_blend_ce_loss,
        snr_bench,
    )
except ModuleNotFoundError:
    from tests._vr3_zero_bias_common import (
        V72RlConfig,
        _eval_hbspo_surr,
        _make_dense_actor_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        actor_qpub_rank4_distill_loss,
        hlgauss_soft_blend_ce_loss,
        init_model_params,
        jax,
        jnp,
        mock,
        np,
        rank4_soft_blend_ce_loss,
        snr_bench,
    )


def test_abc1b_beh_p0_and_abc2_heldout_tv_masking() -> None:
    """ABC-1b exact beh_p0/taken_only weights + ABC-2 valid_rk4 held-out TV masking at beta=0.5."""
    rng = np.random.default_rng(606)
    B, K = 6, 32
    lc = np.array([4, 3, 1, 4, 4, 2], dtype=np.int32)
    hero = np.array([True, True, True, False, True, True], dtype=np.bool_)
    active_b = hero & (lc >= 2)
    valid_bk = np.arange(K)[None, :] < lc[:, None]

    # Build peaked p_old with rare actions < p0=0.05 to verify min(1, pi_old/p0) attenuation
    p_old = np.zeros((B, K), dtype=np.float32)
    p_old[0, :4] = [0.80, 0.17, 0.02, 0.01]
    p_old[1, :3] = [0.60, 0.38, 0.02]
    p_old[2, :1] = [1.0]
    p_old[3, :4] = [0.25, 0.25, 0.25, 0.25]
    p_old[4, :4] = [0.50, 0.40, 0.08, 0.02]
    p_old[5, :2] = [0.97, 0.03]

    qpub_logits = jnp.asarray(rng.normal(0.0, 0.7, size=(B, K, 4)).astype(np.float32))
    priv_logits = rng.normal(0.0, 0.9, size=(B, K, 4)).astype(np.float32)
    priv_probs = np.exp(priv_logits - np.max(priv_logits, axis=-1, keepdims=True))
    priv_probs = (priv_probs / np.sum(priv_probs, axis=-1, keepdims=True)).astype(np.float32)
    ch_local = np.array([1, 0, 0, 2, 3, 0], dtype=np.int32)
    ch_mask = np.arange(K)[None, :] == ch_local[:, None]

    # Hand-computed exact beh_p0 reference
    p0 = 0.05
    w_raw = np.where(valid_bk, p_old * np.minimum(1.0, p_old / p0), 0.0)
    w_ref = w_raw / np.maximum(np.sum(w_raw, axis=-1, keepdims=True), 1.0e-30)
    log_q_np = np.asarray(jax.nn.log_softmax(qpub_logits, axis=-1), dtype=np.float64)
    ce_np = -np.sum(priv_probs.astype(np.float64) * log_q_np, axis=-1)
    ref_beh = float(
        np.sum(np.where(active_b, np.sum(w_ref * ce_np, axis=-1), 0.0)) / np.sum(active_b)
    )
    ref_taken = float(
        np.sum(np.where(active_b, np.sum(ch_mask * ce_np, axis=-1), 0.0)) / np.sum(active_b)
    )

    got_beh = actor_qpub_rank4_distill_loss(
        qpub_logits,
        jnp.asarray(priv_probs),
        jnp.asarray(p_old),
        jnp.asarray(valid_bk),
        jnp.asarray(active_b),
        mode="beh_p0",
        p0=p0,
        ch_mask=jnp.asarray(ch_mask),
        qpub_active=True,
    )
    got_taken = actor_qpub_rank4_distill_loss(
        qpub_logits,
        jnp.asarray(priv_probs),
        jnp.asarray(p_old),
        jnp.asarray(valid_bk),
        jnp.asarray(active_b),
        mode="taken_only",
        p0=p0,
        ch_mask=jnp.asarray(ch_mask),
        qpub_active=True,
    )
    got_off, g_off = jax.value_and_grad(
        lambda lg: actor_qpub_rank4_distill_loss(
            lg,
            jnp.asarray(priv_probs),
            jnp.asarray(p_old),
            jnp.asarray(valid_bk),
            jnp.asarray(active_b),
            mode="beh_p0",
            p0=p0,
            ch_mask=jnp.asarray(ch_mask),
            qpub_active=False,
        )
    )(qpub_logits)
    assert abs(float(got_beh) - ref_beh) < 1.0e-5
    assert abs(float(got_taken) - ref_taken) < 1.0e-5
    assert float(got_off) == 0.0 and float(jnp.max(jnp.abs(g_off))) == 0.0

    # Non-hero (row 3) and lc < 2 (row 2) MUST get exact 0.0 gradient
    g_beh = jax.grad(
        lambda lg: actor_qpub_rank4_distill_loss(
            lg,
            jnp.asarray(priv_probs),
            jnp.asarray(p_old),
            jnp.asarray(valid_bk),
            jnp.asarray(active_b),
            mode="beh_p0",
            p0=p0,
            ch_mask=jnp.asarray(ch_mask),
            qpub_active=True,
        )
    )(qpub_logits)
    assert float(jnp.max(jnp.abs(g_beh[2]))) == 0.0
    assert float(jnp.max(jnp.abs(g_beh[3]))) == 0.0

    # ABC-2 Wave-3 BUG-ABC2-2 Proof: held-out 1/8 TV rows (qsum == 0) & non-hero rows MUST stay
    # strictly masked (exact 0.0 loss & gradient) even at beta=0.5 and beta=0.9!
    rk4_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 4, 4)).astype(np.float32))
    rk4_tgt = np.zeros((B, 4, 4), dtype=np.float32)
    rk4_tgt[0, :, 0] = 1.0  # valid hero row
    rk4_tgt[1, :, 1] = 1.0  # valid hero row
    # row 2: held-out 1/8 TV lane (rank4_soft_tgt == 0.0 everywhere!)
    # row 3: non-hero row with non-zero tgt (hero_mask == False!)
    rk4_tgt[3, :, 2] = 1.0
    # row 4 & 5: held-out 1/8 TV lanes (qsum == 0.0)
    # Deliberately give BF16-like slight oversum (1.004) in priv_v_rank4_probs!
    priv_v_rk4 = jnp.full((B, 4, 4), 0.251, dtype=jnp.float32)
    for beta_test in (0.5, 0.9):
        g_rk4 = jax.grad(
            lambda lg, b_t=beta_test: rank4_soft_blend_ce_loss(
                lg, jnp.asarray(rk4_tgt), priv_v_rk4, jnp.asarray(hero), b_t
            )
        )(rk4_logits)
        assert float(jnp.max(jnp.abs(g_rk4[0]))) > 1.0e-3
        assert float(jnp.max(jnp.abs(g_rk4[1]))) > 1.0e-3
        # Held-out TV rows (2, 4, 5) and non-hero row (3) MUST have exact 0.0 gradient!
        for masked_r in (2, 3, 4, 5):
            assert float(jnp.max(jnp.abs(g_rk4[masked_r]))) == 0.0, (
                f"ABC-2 BUG-ABC2-2 mask leak on row {masked_r} at beta={beta_test}!"
            )

    # HL-Gauss soft blend masking proof (hlgauss_mask == 0 or hero == False -> exact 0.0 grad)
    hlg_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 21)).astype(np.float32))
    hlg_tgt = jnp.asarray(rng.normal(0.0, 4000.0, size=(B,)).astype(np.float32))
    priv_v_hlg = jnp.full((B, 21), 1.0 / 21.0, dtype=jnp.float32)
    hlg_mask = jnp.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=jnp.float32) * jnp.asarray(
        hero, dtype=jnp.float32
    )
    g_hlg = jax.grad(lambda lg: hlgauss_soft_blend_ce_loss(lg, hlg_tgt, priv_v_hlg, hlg_mask, 0.5))(
        hlg_logits
    )
    assert float(jnp.max(jnp.abs(g_hlg[0]))) > 1.0e-4
    for masked_r in (2, 3, 4, 5):
        assert float(jnp.max(jnp.abs(g_hlg[masked_r]))) == 0.0

    # End-to-end actor_minibatch_loss integration for ABC-1b + ABC-2 (with actor_qpub_active gate)
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=77)
    batch = _make_dense_actor_batch(B=6, seed=88)
    rl_abc = V72RlConfig(
        gens=1,
        batch_per_cohort=6,
        num_cohorts=1,
        horizon=4,
        actor_rank4_weight=0.05,
        actor_hlgauss_weight=0.03,
        actor_qpub_rank4_weight=0.05,
        actor_qpub_p0=0.05,
        actor_qpub_mode="beh_p0",
        actor_vh_priv_blend=0.5,
    )
    # Attach actor_q_pub_rank4_logits on ModelOutputs cleanly via wrapper so test works both
    # before and after W4-2 lands model.py!
    from hydra3_tpu import rl_loss as rl_mod

    orig_fwd = rl_mod.forward_model

    def _wrapped_fwd(*f_args, **f_kwargs):
        out = orig_fwd(*f_args, **f_kwargs)
        if getattr(out, "actor_q_pub_rank4_logits", None) is not None:
            return out
        # Lightweight differentiable projection off encoded to emulate w_q_pub_rank4 [4, W]
        qpub_sim = jnp.broadcast_to(out.encoded[:, :1, :4].astype(jnp.float32), (6, 32, 4))

        class _OutWithQPub:
            def __getattr__(self, name: str):
                if name == "actor_q_pub_rank4_logits":
                    return qpub_sim
                return getattr(out, name)

        return _OutWithQPub()

    with mock.patch.object(rl_mod, "forward_model", side_effect=_wrapped_fwd):
        l_off, aux_off = actor_minibatch_loss(
            params,
            cfg,
            rl_abc,
            **batch,
            skip_actor_value_head=False,
            priv_q_rank4_probs=jnp.asarray(priv_probs),
            priv_v_rank4_probs=priv_v_rk4,
            priv_v_hlg_probs=priv_v_hlg,
            actor_qpub_active=False,
        )
        l_on, aux_on = actor_minibatch_loss(
            params,
            cfg,
            rl_abc,
            **batch,
            skip_actor_value_head=False,
            priv_q_rank4_probs=jnp.asarray(priv_probs),
            priv_v_rank4_probs=priv_v_rk4,
            priv_v_hlg_probs=priv_v_hlg,
            actor_qpub_active=True,
        )
    assert "actor/loss_qpub_rk4" in aux_on and "loss_qpub_rk4" in aux_on
    assert float(aux_off["actor/loss_qpub_rk4"]) == 0.0
    assert float(aux_on["actor/loss_qpub_rk4"]) > 0.1
    assert np.isfinite(float(l_off)) and np.isfinite(float(l_on))


def test_hbspo_v2_logit_gradient_bound_and_zero_bias_dr_cancellation() -> None:
    """h_BSPO_v2 obeys |d_surr/d_z| <= 3|x| on x>0 & x<0 up to r=50, no cliff, exact 0-bias DR."""
    eps_lo = 0.05 * 1.4
    eps_hi = 0.08 * 1.4
    r_max = 2.0

    # 1. Exhaustive ratio sweep from r=0.01 to r=50.0 (including knots & r=2.0 boundary!)
    ratios = np.concatenate(
        [
            np.linspace(0.01, 2.5, 400),
            np.array([1.0, 1.9999, 2.0, 2.0001, 3.0, 5.0, 10.0, 25.0, 50.0]),
        ]
    ).astype(np.float32)
    log_r = jnp.log(jnp.asarray(ratios))

    for x_val in (1.7, -1.7, 0.35, -0.35):
        x_arr = jnp.float32(x_val)

        def _hbspo_of_log_r(z: jax.Array, xv: jax.Array = x_arr) -> jax.Array:
            return _eval_hbspo_surr(jnp.exp(z), xv, eps_lo, eps_hi, r_max)

        grad_logp = jax.vmap(jax.grad(_hbspo_of_log_r))(log_r)
        g_np = np.asarray(grad_logp, dtype=np.float64)
        assert np.all(np.isfinite(g_np)), "Non-finite gradient in h_BSPO_v2!"
        max_abs = float(np.max(np.abs(g_np)))
        bound = 3.0 * abs(x_val) + 1.0e-4
        assert max_abs <= bound, f"h_BSPO_v2 exceeded 3|x| ({bound}) for x={x_val}: got {max_abs}"

        # Exact identity at r = 1.0: d_surr / d_logp == x
        g_at_1 = float(jax.grad(_hbspo_of_log_r)(jnp.float32(0.0)))
        assert abs(g_at_1 - x_val) < 1.0e-5, f"At r=1 expected {x_val}, got {g_at_1}"

        # Zero cliff across r = r_max = 2.0 (C^1 continuity!)
        g_below = float(jax.grad(_hbspo_of_log_r)(jnp.log(jnp.float32(1.9999))))
        g_above = float(jax.grad(_hbspo_of_log_r)(jnp.log(jnp.float32(2.0001))))
        assert abs(g_below - g_above) < 1.0e-3 * abs(x_val), (
            f"Cliff detected at r=2.0 for x={x_val}: {g_below} vs {g_above}"
        )

        # Non-vanishing restoring pullback at r = 50.0
        g_50 = float(jax.grad(_hbspo_of_log_r)(jnp.log(jnp.float32(50.0))))
        if x_val > 0.0:
            assert abs(g_50 - (-1.0 * abs(x_val))) < 1.0e-4, (
                f"Expected -|x| pullback at r=50, got {g_50}"
            )
        else:
            assert abs(g_50 - (-3.0 * abs(x_val))) < 1.0e-4, (
                f"Expected -3|x| bound at r=50, got {g_50}"
            )

    # 2. Softmax logit gradient |d_surr / d_z_j| <= 3|x| even when r_k reaches 50.0
    old_lp_sm = jnp.log(jnp.array([0.005, 0.495, 0.25, 0.25], dtype=jnp.float32))
    z_sm = jnp.array([2.0, -0.5, -0.2, -0.3], dtype=jnp.float32)  # makes r_0 > 50!
    for x_val in (2.0, -2.0):
        x_sm = jnp.float32(x_val)
        g_z = jax.grad(
            lambda z, xv=x_sm: _eval_hbspo_surr(
                jnp.exp(jax.nn.log_softmax(z)[0] - old_lp_sm[0]),
                xv,
                eps_lo,
                eps_hi,
                r_max,
            )
        )(z_sm)
        assert float(jnp.max(jnp.abs(g_z))) <= 3.0 * abs(x_val) + 1.0e-4

    # 3. Exact zero-bias DR cancellation: E_{a ~ p_old}[grad_z h_BSPO(r_a, Q_a-V)] == sum_a p_old(a) grad_z h_BSPO
    p_old_dr = jnp.array([0.08, 0.52, 0.25, 0.15], dtype=jnp.float32)
    old_lp_dr = jnp.log(p_old_dr)
    z_dr = jnp.array(
        [1.9, -0.6, 0.4, -1.2], dtype=jnp.float32
    )  # strongly off-policy (r != 1, r_0 > 2!)
    q_dr = jnp.array([1.2, -0.4, 0.7, -0.9], dtype=jnp.float32)
    v_exp_dr = jnp.sum(p_old_dr * q_dr)
    a_q_dr = q_dr - v_exp_dr
    w_q_dr = jnp.array([0.6, 1.0, 1.0, 0.8], dtype=jnp.float32)

    def _dr_cv_for_action(z: jax.Array, a_idx: int) -> jax.Array:
        r_all = jnp.exp(jax.nn.log_softmax(z) - old_lp_dr)
        h_all = _eval_hbspo_surr(r_all, a_q_dr, eps_lo, eps_hi, r_max)
        return w_q_dr[a_idx] * h_all[a_idx] - jnp.sum(p_old_dr * w_q_dr * h_all)

    exp_dr_grad = jnp.zeros_like(z_dr)
    for a_i in range(4):
        exp_dr_grad = exp_dr_grad + p_old_dr[a_i] * jax.grad(_dr_cv_for_action)(z_dr, a_i)
    assert float(jnp.max(jnp.abs(exp_dr_grad))) < 1.0e-6, (
        f"h_BSPO_v2 DR cancellation bias non-zero: {exp_dr_grad}"
    )

    # 4. End-to-end actor_minibatch_loss DR exact zero-bias check with use_hbspo=True
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=91)
    rl_hb = V72RlConfig(
        gens=1,
        batch_per_cohort=1,
        num_cohorts=1,
        horizon=4,
        clip_lo=0.05,
        clip_hi=0.08,
        use_hbspo=True,
        hbspo_eps_mult=1.4,
        hbspo_r_max=2.0,
        dr_control_variate=True,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.0,
    )
    base_b = _make_dense_actor_batch(B=1, seed=92)
    desc_hb = np.array(base_b["desc_bk"])
    for k_i in range(4):
        desc_hb[0, k_i, 3] = k_i * 3  # distinct primary tiles so logits differ across actions
    base_b["desc_bk"] = jnp.asarray(desc_hb)
    base_b["adv_td"] = jnp.zeros((1,), dtype=jnp.float32)  # isolate pure DR control variate term!
    p_old_b0 = np.exp(np.asarray(base_b["old_logp"][0, :4], dtype=np.float64))
    p_old_b0 /= np.sum(p_old_b0)

    @jax.jit
    def _hbspo_actor_val_and_grad(
        p: dict[str, jax.Array], ch_loc: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        def _loss_p(pp: dict[str, jax.Array]) -> jax.Array:
            b_call = dict(base_b)
            b_call["chosen_local"] = ch_loc
            return actor_minibatch_loss(pp, cfg, rl_hb, **b_call)[0]

        return jax.value_and_grad(_loss_p)(p)

    exp_param_grad = jax.tree.map(jnp.zeros_like, params)
    exp_loss = 0.0
    max_single_grad = 0.0
    for a_i in range(4):
        w_ai = jnp.float32(p_old_b0[a_i])
        l_i, g_i = _hbspo_actor_val_and_grad(params, jnp.array([a_i], dtype=jnp.int32))
        exp_loss += float(p_old_b0[a_i]) * float(l_i)
        max_single_grad = max(
            max_single_grad, max(float(jnp.max(jnp.abs(v))) for v in jax.tree.leaves(g_i))
        )
        exp_param_grad = jax.tree.map(lambda acc, gi, w=w_ai: acc + w * gi, exp_param_grad, g_i)
    max_dr_param_bias = max(float(jnp.max(jnp.abs(v))) for v in jax.tree.leaves(exp_param_grad))
    # Exact FP32 expected DR loss cancels to ~1e-8; BF16 parameter gradients cancel to BF16 half-ULP (~2e-3 rel)
    assert abs(exp_loss) < 1.0e-6, f"End-to-end h_BSPO E[loss] non-zero: {exp_loss}"
    assert max_single_grad > 0.05
    assert max_dr_param_bias < 5.0e-4 and max_dr_param_bias < 5.0e-3 * max_single_grad, (
        f"End-to-end h_BSPO DR param bias: {max_dr_param_bias} (single={max_single_grad})"
    )


def test_bench_grad_snr_tpu_statistics_and_smoke() -> None:
    """Verify split-batch eSNR/s estimator accuracy, paired zero-bias t-test power, and CLI smoke."""
    rng = np.random.default_rng(707)
    K, D = 24, 256
    signal = rng.normal(0.0, 1.0, size=(D,))
    signal /= np.linalg.norm(signal)
    # Construct waves with known rho = ||s||^2 / (||s||^2 + sigma^2 * D)
    sigma = 0.08
    ga_list = [signal + rng.normal(0.0, sigma, size=(D,)) for _ in range(K)]
    gb_list = [signal + rng.normal(0.0, sigma, size=(D,)) for _ in range(K)]
    snr = snr_bench.compute_split_batch_snr(ga_list, gb_list, [0.5] * K)
    rho_expected = 1.0 / (1.0 + (sigma**2) * D)
    assert abs(snr["rho"] - rho_expected) < 0.08
    assert snr["esnr_per_s"] > 0.0

    # Zero-bias noise passes; constant injected bias fails cleanly
    dg_unbiased = [rng.normal(0.0, 0.1, size=(D,)) for _ in range(K)]
    zb_ok = snr_bench.compute_paired_zero_bias_test(dg_unbiased, signal, slice(0, 16), seed=11)
    assert zb_ok["passed"] is True
    dg_biased = [v + 0.25 * signal for v in dg_unbiased]
    zb_bad = snr_bench.compute_paired_zero_bias_test(dg_biased, signal, slice(0, 16), seed=11)
    assert zb_bad["passed"] is False and zb_bad["max_abs_z"] > 5.0

    # Fast synthetic-smoke run of bench_grad_snr_tpu.py (2 waves, 1 warmup, 2 arms)
    rc = snr_bench.main(
        [
            "--synthetic-smoke",
            "--arms",
            "vr2_base,a6a,hbspo",
            "--waves",
            "3",
            "--warmup-waves",
            "1",
            "--batch-half",
            "4",
            "--horizon",
            "4",
        ]
    )
    assert rc == 0
