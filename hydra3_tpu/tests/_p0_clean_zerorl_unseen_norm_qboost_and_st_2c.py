from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        _REPO_ROOT,
        PUBLIC_WIRE_WIDTH,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _b1_sinkhorn_fwd_impl,
        _make_dummy_actor_batch,
        actor_minibatch_loss,
        b1_cd1_fused_kl_loss,
        forward_model,
        init_model_params,
        jax,
        jnp,
        load_safetensors_params,
        math,
        np,
        payoff_vector,
        reprice_q_rank4_st,
        save_safetensors_params,
        tempfile,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        _REPO_ROOT,
        PUBLIC_WIRE_WIDTH,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _b1_sinkhorn_fwd_impl,
        _make_dummy_actor_batch,
        actor_minibatch_loss,
        b1_cd1_fused_kl_loss,
        forward_model,
        init_model_params,
        jax,
        jnp,
        load_safetensors_params,
        math,
        np,
        payoff_vector,
        reprice_q_rank4_st,
        save_safetensors_params,
        tempfile,
        time,
    )


def test_1_b1_unseen_norm_and_pg_alignment() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(1234)
    # Mix early kyoku (N_unseen=105) and late kyoku (N_unseen=24) in one batch!
    B = 4
    logits = jnp.asarray(rng.normal(0, 0.6, (B, 4, 37)).astype(np.float32))
    T = np.zeros((B, 4, 37), dtype=np.float32)
    counts = [105, 84, 48, 24]
    for b, cnt in enumerate(counts):
        for _ in range(cnt):
            T[b, int(rng.integers(0, 4)), int(rng.integers(0, 37))] += 1.0
    T_j = jnp.asarray(T)
    r_j = jnp.sum(T_j, axis=-1)
    u_j = jnp.sum(T_j, axis=-2)

    loss_val = float(b1_cd1_fused_kl_loss(logits, T_j, r_j, u_j))
    assert 0.1 < loss_val < 2.5, f"Normalized B1 KL out of expected O(0.5-1.5) range: {loss_val}"
    g_schur = jax.grad(lambda z: b1_cd1_fused_kl_loss(z, T_j, r_j, u_j))(logits)

    def _unrolled(z):
        P = _b1_sinkhorn_fwd_impl(z, r_j, u_j, max_iters=60)
        pos = T_j > 0.0
        ts = jnp.where(pos, T_j, 1.0)
        kl = jnp.where(pos, ts * (jnp.log(ts) - jnp.log(jnp.maximum(P, 1.0e-30))), 0.0) - T_j + P
        n_unseen = jnp.maximum(jnp.sum(r_j, axis=-1), 1.0)
        return jnp.mean(jnp.sum(kl, axis=(-2, -1)) / n_unseen)

    g_unr = jax.grad(_unrolled)(logits)
    rel = float(jnp.linalg.norm(g_schur - g_unr) / jnp.linalg.norm(g_unr))
    assert rel < 1e-6, f"Exact per-N_unseen B1 Schur VJP mismatch: rel={rel}"

    # Verify PG vs (PG + 0.10*B1) backbone gradient cosine alignment > 0.85!
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=17)
    batch = _make_dummy_actor_batch(B=8, seed=19)
    rl_pg = V72RlConfig(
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
    rl_b1 = V72RlConfig(
        b1_weight=0.10,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=0.0,
    )

    (_, aux_b1), g_with_b1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, cfg, rl_b1, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), **batch
        ),
        has_aux=True,
    )(params)
    (_, _), g_pg_only = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, cfg, rl_pg, alpha_q=jnp.float32(1.0), ent_scale=jnp.float32(0.0), **batch
        ),
        has_aux=True,
    )(params)
    bb_keys = [k for k in params if k.startswith("layers.")]
    v_pg = np.concatenate([np.asarray(g_pg_only[k]).reshape(-1) for k in bb_keys])
    v_tot = np.concatenate([np.asarray(g_with_b1[k]).reshape(-1) for k in bb_keys])
    cos_align = float(np.dot(v_pg, v_tot) / (np.linalg.norm(v_pg) * np.linalg.norm(v_tot) + 1e-12))
    loss_b1 = float(aux_b1["loss_b1"])
    assert loss_b1 < 2.5, f"actor/loss_b1 still unnormalized: {loss_b1}"
    assert cos_align > 0.85, f"PG-vs-(PG+B1) backbone cosine too low: {cos_align}"
    print(
        f"[PASS] 1. B1 / max(N_unseen,1): loss_b1={loss_b1:.3f}, VJP_rel={rel:.2e}, cos(G_RL,G_PG)={cos_align:.4f} [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_event_gru_chi_init_qboost_graph_bias() -> None:
    t0 = time.perf_counter()
    cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=21)

    # 2a. Event-GRU Causal-Dirac scratch init (N(0,0.08) + sqrt(2) on newest tap k=4) & scorer.w_out parity
    for dw_k in ("event_gru.dw1_w", "event_gru.dw2_w"):
        dw_arr = np.asarray(params[dw_k], dtype=np.float32)
        assert bool(np.all(np.isfinite(dw_arr))), f"{dw_k} has non-finite init!"
        assert dw_arr.shape == (5, 128)
        early_mean = float(np.mean(dw_arr[:4]))
        early_std = float(np.std(dw_arr[:4]))
        tap4_mean = float(np.mean(dw_arr[4]))
        tap4_std = float(np.std(dw_arr[4]))
        assert abs(early_mean) < 0.04 and abs(early_std - 0.08) < 0.03, (
            f"{dw_k}[:4] Causal-Dirac stats wrong: mean={early_mean}, std={early_std}"
        )
        assert abs(tap4_mean - math.sqrt(2.0)) < 0.04 and abs(tap4_std - 0.08) < 0.03, (
            f"{dw_k}[4] Causal-Dirac stats wrong: mean={tap4_mean}, std={tap4_std}"
        )
    std_wx = float(jnp.std(params["event_gru.gru_wx"]))
    std_wout = float(jnp.std(params["scorer.w_out"]))
    assert abs(std_wx - 1.0 / np.sqrt(128.0)) < 0.015, f"gru_wx std wrong: {std_wx}"
    assert abs(std_wout - 0.02) < 0.008, f"scorer.w_out std wrong: {std_wout}"

    # 2b. Event-GRU Pon-vs-Chi (kind == 3 is kPubEvChi -> emb_table[62 + chi_geom]!)
    # PublicEventV72 bit layout: bits 0..1=rel_seat, 2..5=kind, 6..11=tile37, 16..21=meld_lo
    # face=5, meld_lo=3 => diff=2 => chi_geom=3 => emb_table[62 + 3 = 65]
    ev_chi = np.zeros((2, 72), dtype=np.uint32)
    ev_chi[:, 0] = np.uint32(1 | (3 << 2) | (5 << 6) | (3 << 16))  # kPubEvChi=3 => idx 65
    ev_pon = np.zeros((2, 72), dtype=np.uint32)
    ev_pon[:, 0] = np.uint32(1 | (4 << 2) | (5 << 6) | (3 << 16))  # kPubEvPon=4 => NOT idx 65!
    tok = jnp.zeros((2, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
    el = jnp.ones((2,), dtype=jnp.int32)

    for tm in (False, True):

        def _loss_ev(emb_tab, ev_arr, _tm: bool = tm):
            p2 = {**params, "event_gru.emb_table": emb_tab}
            o = forward_model(
                p2,
                cfg,
                tok,
                events_u32=jnp.asarray(ev_arr),
                event_lens=el,
                skip_belief_heads=True,
                kernel_ops={"use_event_gru_time_major": _tm},
            )
            assert o.rank4_logits is not None
            return jnp.sum(o.rank4_logits)

        g_chi = np.asarray(jax.grad(_loss_ev)(params["event_gru.emb_table"], ev_chi))
        g_pon = np.asarray(jax.grad(_loss_ev)(params["event_gru.emb_table"], ev_pon))
        n_chi_65 = float(np.linalg.norm(g_chi[65]))
        n_pon_65 = float(np.linalg.norm(g_pon[65]))
        assert n_chi_65 > 1e-6, (
            f"kPubEvChi=3 failed to route grad to emb_table[65] (tm={tm}): {n_chi_65}"
        )
        assert n_pon_65 == 0.0, (
            f"kPubEvPon=4 leaked grad into chi slot emb_table[65] (tm={tm}): {n_pon_65}"
        )

    # Verify event_gru v6e kernel package also fixed kind == 3 (not kind == 4)
    event_gru_dir = (
        _REPO_ROOT / "hydra3_tpu" / "hydra3_tpu" / "kernels" / "arch" / "v6e" / "event_gru"
    )
    vmem_src = "\n".join(path.read_text() for path in sorted(event_gru_dir.glob("*.py")))
    assert "kind == 3" in vmem_src and "kind == 4" not in vmem_src

    # 2c. --qboost-4seat init/save/load compatibility
    q4_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True, enable_qboost_4seat=True)
    q1_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True, enable_qboost_4seat=False)
    q4_p = init_model_params(q4_cfg, seed=23)
    assert (
        "scorer.w_q_rank4_opp" in q4_p
        and float(jnp.max(jnp.abs(q4_p["scorer.w_q_rank4_opp"]))) == 0.0
    )
    with tempfile.TemporaryDirectory() as td:
        p_q4 = Path(td) / "q4.safetensors"
        save_safetensors_params(p_q4, q4_p)
        q4_rt = load_safetensors_params(p_q4, q4_cfg, strict=True)
        q1_rt = load_safetensors_params(p_q4, q1_cfg, strict=True)
        assert "scorer.w_q_rank4_opp" in q4_rt and "scorer.w_q_rank4_opp" not in q1_rt

    # 2d. [TPU-P0-04] enable_graph_bias=False guard
    ng_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False, enable_graph_bias=False)
    ng_p = init_model_params(ng_cfg, seed=25)
    out_ng = forward_model(
        ng_p, ng_cfg, tok, events_u32=jnp.asarray(ev_chi), event_lens=el, skip_belief_heads=True
    )
    assert out_ng.rank4_logits is not None and bool(jnp.all(jnp.isfinite(out_ng.rank4_logits)))
    print(
        f"[PASS] 2. Event-GRU Chi=3 + init parity + qboost-4seat + enable_graph_bias=False [{time.perf_counter() - t0:.2f}s]"
    )


def test_3_safe_clamped_st_2c() -> None:
    t0 = time.perf_counter()
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)  # [1.0, 0.6, 0.0, -1.2]
    # Saturated at 1st place (p ~ [1,0,0,0], q ~ +1.0)
    z_sat_hi = jnp.array([[20.0, -20.0, -20.0, -20.0]], dtype=jnp.float32)
    # Pushing ABOVE u_max (+1.30): loss = 0.5*(q - 1.30)^2 => dq = q - 1.30 < 0 => pushing UP past u_max!
    g_outward = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 1.30) ** 2))(z_sat_hi)
    # Pulling INWARD toward 0.0: loss = 0.5*(q - 0.0)^2 => dq = +1.0 > 0 => pulling DOWN from u_max!
    g_inward = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 0.0) ** 2))(z_sat_hi)
    assert float(jnp.max(jnp.abs(g_outward))) < 1e-6, (
        f"Outward saturated grad did not gate to 0: {g_outward}"
    )
    assert float(jnp.linalg.norm(g_inward)) > 0.05, (
        f"Inward saddle escape grad vanished: {g_inward}"
    )

    # Saturated at 4th place (p ~ [0,0,0,1], q ~ -1.2)
    z_sat_lo = jnp.array([[-20.0, -20.0, -20.0, 20.0]], dtype=jnp.float32)
    g_lo_out = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - (-1.50)) ** 2))(
        z_sat_lo
    )
    g_lo_in = jax.grad(lambda z: 0.5 * jnp.sum((reprice_q_rank4_st(z, u4) - 0.0) ** 2))(z_sat_lo)
    assert float(jnp.max(jnp.abs(g_lo_out))) < 1e-6, (
        f"Lower outward saturated grad did not gate to 0: {g_lo_out}"
    )
    assert float(jnp.linalg.norm(g_lo_in)) > 0.05, (
        f"Lower inward saddle escape grad vanished: {g_lo_in}"
    )
    print(
        f"[PASS] 3. 2C safe_clamped_st: outward=0.0, inward escape={float(jnp.linalg.norm(g_inward)):.3f} [{time.perf_counter() - t0:.2f}s]"
    )
