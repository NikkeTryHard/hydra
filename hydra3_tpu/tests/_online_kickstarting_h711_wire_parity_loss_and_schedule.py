from __future__ import annotations

try:
    from _online_kickstarting_h711_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra711Config,
        V72ModelConfig,
        V72RlConfig,
        _f32_to_bf16_u16,
        _import_mext,
        _resolve_tables_dir,
        _rl_loss_mod,
        _tok_pub_v73_to_v71_bf16,
        actor_minibatch_loss,
        generation_schedule,
        hydra711_forward_batch,
        init_model_params,
        init_synthetic_hydra711_params,
        jax,
        jnp,
        math,
        np,
        time,
    )
except ModuleNotFoundError:
    from tests._online_kickstarting_h711_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra711Config,
        V72ModelConfig,
        V72RlConfig,
        _f32_to_bf16_u16,
        _import_mext,
        _resolve_tables_dir,
        _rl_loss_mod,
        _tok_pub_v73_to_v71_bf16,
        actor_minibatch_loss,
        generation_schedule,
        hydra711_forward_batch,
        init_model_params,
        init_synthetic_hydra711_params,
        jax,
        jnp,
        math,
        np,
        time,
    )


def test_1_trap_b_wire_v4_v7_bit_exact_parity() -> None:
    """Verify `_tok_pub_v73_to_v71_bf16` matches C++ `encode_v71_single` bit-for-bit."""
    t0 = time.perf_counter()
    mext = _import_mext()
    tables_dir = _resolve_tables_dir()

    # 1a. Exact bit-for-bit comparison against C++ encode_v71_single on real mid-game states.
    helper = mext.ExtParityHelper(tables_dir)
    sb = helper.sample_states(seed=91000, n_games=32, steps_per_game=24, include_nchw=False)
    v71_tok_f32 = np.asarray(sb["v71_tok_39x64"], dtype=np.float32)  # [N, 39, 64]
    v72_tok_u16 = np.asarray(sb["v72_tok_pad128_u16"], dtype=np.uint16)  # [N, 39, 128]
    v71_cands = np.asarray(sb["v71_cands_40x16"], dtype=np.float32)  # [N, 40, 16]
    v72_desc_bk = np.asarray(sb["v72_desc_bk"], dtype=np.int8)  # [N, 32, 16]
    v71_nl = np.asarray(sb["v71_n_legal"], dtype=np.int32)
    v72_nl = np.asarray(sb["v72_n_legal"], dtype=np.int32)
    n_states = int(v71_tok_f32.shape[0])
    assert n_states >= 32, f"Expected >= 32 sampled states, got {n_states}"

    # Prove Trap B is genuinely triggered on these real mid-game states (non-zero seat cols 61..63).
    seat_61_63_raw = v72_tok_u16[:, 34:38, 61:64]
    nz_trap_b = int(np.count_nonzero(seat_61_63_raw))
    assert nz_trap_b > 0, (
        "Sampled mid-game states had zero non-zero entries in seat rows 34..37 cols 61..63; "
        "Trap B was not exercised!"
    )

    v71_ref_u16 = _f32_to_bf16_u16(v71_tok_f32)
    assert int(np.count_nonzero(v71_ref_u16[:, 34:38, 61:64])) == 0, (
        "Expected wire-v4 reference seat rows 34..37 cols 61..63 to be identically 0"
    )

    # Test both uint16 and bfloat16 inputs to `_tok_pub_v73_to_v71_bf16`.
    conv_from_u16 = _tok_pub_v73_to_v71_bf16(jnp.asarray(v72_tok_u16))
    tok_v72_bf16 = jax.lax.bitcast_convert_type(jnp.asarray(v72_tok_u16), jnp.bfloat16)
    conv_from_bf16 = _tok_pub_v73_to_v71_bf16(tok_v72_bf16)

    got_u16 = np.asarray(jax.lax.bitcast_convert_type(conv_from_bf16, jnp.uint16))
    got_u16_alt = np.asarray(jax.lax.bitcast_convert_type(conv_from_u16, jnp.uint16))
    assert np.array_equal(got_u16, got_u16_alt), "uint16 vs bf16 conversion path differed"

    mismatches = int(np.count_nonzero(got_u16 != v71_ref_u16))
    assert mismatches == 0, (
        f"Trap B wire parity failed: {mismatches} bit mismatches across {got_u16.size} BF16 cells"
    )

    # Verify non-zeroed cols 0..63 are preserved bit-identically and seat rows 34..37 cols 61..63 == 0.
    assert int(np.count_nonzero(got_u16[:, 34:38, 61:64])) == 0
    assert np.array_equal(got_u16[:, :34, :64], v72_tok_u16[:, :34, :64])
    assert np.array_equal(got_u16[:, 34:38, :61], v72_tok_u16[:, 34:38, :61])
    assert np.array_equal(got_u16[:, 38, :64], v72_tok_u16[:, 38, :64])

    # Verify H711 logits match bit-for-bit between converted v7.2 tokens+padded desc_bk and C++ v7.1.
    ks_cfg = Hydra711Config(width=64, depth=2, heads=4, ff=128)
    ks_params = init_synthetic_hydra711_params(ks_cfg, seed=7, precision="bf16")
    take_n = min(16, n_states)
    nl_ref = np.minimum(v71_nl[:take_n], 32)
    assert np.array_equal(nl_ref, np.minimum(v72_nl[:take_n], 32))
    cands_pad40 = jnp.pad(
        jnp.asarray(v72_desc_bk[:take_n]), ((0, 0), (0, 8), (0, 0)), constant_values=jnp.int8(-1)
    )
    h711_jit = jax.jit(
        lambda t, c, nl: hydra711_forward_batch(
            ks_params, t, c, nl, precision="bf16", use_pallas=False
        )
    )
    lg_from_v72, _ = h711_jit(conv_from_bf16[:take_n], cands_pad40, jnp.asarray(nl_ref))
    lg_from_v71, _ = h711_jit(
        jnp.asarray(v71_tok_f32[:take_n], dtype=jnp.bfloat16),
        jnp.asarray(v71_cands[:take_n].astype(np.int8)),
        jnp.asarray(nl_ref),
    )
    logit_diff = float(jnp.max(jnp.abs(lg_from_v72[:, :32] - lg_from_v71[:, :32])))
    assert logit_diff == 0.0, f"H711 logit mismatch on converted v7.2 vs v7.1: {logit_diff}"

    # 1b. Also exercise real MahCuTpuPool (wire_version=7) mid-game states.
    pool = mext.MahCuTpuPool(
        tables_dir,
        batch_per_cohort=16,
        num_cohorts=1,
        num_threads=1,
        seed=12345,
        wire_version=7,
    )
    pool.reset_cohort(0, encode_priv=False, skip_compact=True)
    rng = np.random.default_rng(12345)
    nz_pool_trap_b = 0
    for _ in range(24):
        v = pool.views(0)
        tok_v73_u16 = np.asarray(v["tok_pub_pad128_u16"], dtype=np.uint16)
        nz_pool_trap_b += int(np.count_nonzero(tok_v73_u16[:, 34:38, 61:64]))
        conv_v73 = _tok_pub_v73_to_v71_bf16(jnp.asarray(tok_v73_u16))
        conv_u16 = np.asarray(jax.lax.bitcast_convert_type(conv_v73, jnp.uint16))
        assert int(np.count_nonzero(conv_u16[:, 34:38, 61:64])) == 0
        assert np.array_equal(conv_u16[:, :34, :64], tok_v73_u16[:, :34, :64])
        assert np.array_equal(conv_u16[:, 34:38, :61], tok_v73_u16[:, 34:38, :61])
        assert np.array_equal(conv_u16[:, 38, :64], tok_v73_u16[:, 38, :64])
        lcs = np.asarray(v["legal_counts"], dtype=np.int32)
        aids_bk = np.asarray(v["cand_action_id_bk"], dtype=np.int32)
        chosen_k = np.array([int(rng.integers(0, max(1, int(lc)))) for lc in lcs], dtype=np.int32)
        acts = aids_bk[np.arange(16), chosen_k].astype(np.int32)
        pool.step_and_encode(0, acts, encode_priv=False, auto_reset=True, skip_compact=True)
    assert nz_pool_trap_b > 0, (
        "MahCuTpuPool wire_version=7 mid-game states had zero non-zero seat cols 61..63"
    )
    print(
        "[PASS] 1. Trap B Wire-v4/v7 Bit-Exact Parity "
        f"(states={n_states}, trap_b_nz={nz_trap_b}+{nz_pool_trap_b}, "
        f"bit_mismatches=0, h711_logit_diff={logit_diff:.1e}) [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_kickstart_loss_exact_grad_and_nan_edge_cases() -> None:
    """Verify exact Forward-KL loss, logit gradient `(beta/n_hero)*(pi - p_T)`, win turns & edge cases."""
    t0 = time.perf_counter()
    cfg = V72ModelConfig(
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
    )
    params = init_model_params(cfg, seed=21)
    rl_cfg = V72RlConfig(
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        ent_scale_start=0.0,
        ent_scale_end=-1.0,
        adv_fixed_scale=1.0,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=True,
    )

    # Construct B=8 covering ALL edge cases:
    # b=0: active hero discard (lc=6)
    # b=1: active hero riichi (lc=5)
    # b=2: active hero WIN turn (kind=9 Tsumo + discard, lc=4) -> MUST still receive KS gradient!
    # b=3: active hero meld (lc=3)
    # b=4: non-hero opponent turn (hero_mask=False, lc=6) -> MUST have exact 0.0 gradient!
    # b=5: forced single action (lc=1, hero_mask=True) -> MUST have exact 0.0 gradient & 0 NaNs!
    # b=6: zero legal actions (lc=0, hero_mask=True) + zero-padded desc_bk -> exact 0.0 & 0 NaNs!
    # b=7: active hero discard (lc=8) with zero-padded illegal slots k >= 8!
    B = 8
    rng = np.random.default_rng(2026)
    tok = jnp.asarray(
        rng.normal(0.0, 0.25, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    lcs_np = np.array([6, 5, 4, 3, 6, 1, 0, 8], dtype=np.int32)
    hero_np = np.array([True, True, True, True, False, True, True, True], dtype=np.bool_)

    # Explicitly zero-pad illegal slots on rows 6 and 7 to prove zero-NaN handling.
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    desc_bk[6, :, :] = 0
    desc_bk[7, 8:, :] = 0
    for b in range(B):
        for k in range(int(lcs_np[b])):
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k
    desc_bk[1, 0, 1] = 3  # riichi
    desc_bk[2, 0, 1] = 9  # Tsumo win turn!
    desc_bk[3, 0, 1] = 5  # pon meld

    old_lp = np.full((B, 32), -1.0e30, dtype=np.float32)
    ks_lp = np.full((B, 32), -1.0e30, dtype=np.float32)
    # Inject -inf on invalid slots of rows 5..7 to prove NaN-free forward & backward!
    ks_lp[5, 1:] = -np.inf
    ks_lp[6, :] = -np.inf
    ks_lp[7, 8:] = -np.inf
    for b in range(B):
        lc = int(lcs_np[b])
        if lc > 0:
            raw_o = rng.normal(0.0, 0.5, size=(lc,)).astype(np.float32)
            raw_t = rng.normal(0.0, 0.8, size=(lc,)).astype(np.float32)
            old_lp[b, :lc] = np.asarray(jax.nn.log_softmax(jnp.asarray(raw_o)))
            ks_lp[b, :lc] = np.asarray(jax.nn.log_softmax(jnp.asarray(raw_t)))

    q_priv = np.zeros((B, 32), dtype=np.float32)
    for b in range(B):
        lc = int(lcs_np[b])
        if lc > 0:
            q_priv[b, :lc] = rng.normal(0.0, 0.3, size=(lc,)).astype(np.float32)

    ch_local = np.array([min(1, max(0, int(lc) - 1)) for lc in lcs_np], dtype=np.int32)
    adv_td = rng.normal(0.0, 0.6, size=(B,)).astype(np.float32)
    batch_kw: dict[str, Any] = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs_np),
        "chosen_local": jnp.asarray(ch_local),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(old_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero_np),
        "rank4_soft_tgt": jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((B, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
    }

    # Verify default OFF path has zero ks_* keys and finite loss/grads.
    val_and_grad_off = jax.jit(
        jax.value_and_grad(lambda p: actor_minibatch_loss(p, cfg, rl_cfg, **batch_kw), has_aux=True)
    )
    (loss_off, aux_off), g_off = val_and_grad_off(params)
    assert all(not k.startswith("ks_") and k != "loss_ks" for k in aux_off)
    assert bool(jnp.isfinite(loss_off))

    # Verify exact logit-space gradient d(L_ks)/d(z_S) across ALL [B, 32] entries via a
    # zero-valued additive probe on `out.action_logits`.
    ks_beta = jnp.float32(0.50)
    orig_fwd = _rl_loss_mod.forward_model

    def _loss_with_logit_probe(z_probe: jax.Array, use_ks_flag: bool):
        def _probed_fwd(*args, **kwargs):
            res = orig_fwd(*args, **kwargs)
            return res._replace(action_logits=res.action_logits + z_probe)

        _rl_loss_mod.forward_model = _probed_fwd
        try:
            return actor_minibatch_loss(
                params,
                cfg,
                rl_cfg,
                **batch_kw,
                ks_teacher_logp=(jnp.asarray(ks_lp) if use_ks_flag else None),
                ks_beta=(ks_beta if use_ks_flag else None),
            )
        finally:
            _rl_loss_mod.forward_model = orig_fwd

    z0 = jnp.zeros((B, 32), dtype=jnp.float32)
    (loss_pg_only, _), dz_pg = jax.jit(
        jax.value_and_grad(lambda z: _loss_with_logit_probe(z, False), has_aux=True)
    )(z0)
    (loss_with_ks, aux_ks), dz_total = jax.jit(
        jax.value_and_grad(lambda z: _loss_with_logit_probe(z, True), has_aux=True)
    )(z0)
    dz_ks = dz_total - dz_pg

    # Compute ground-truth closed-form (ks_beta / n_hero) * (pi_bk - p_T) on active hero rows.
    base_out = jax.jit(
        lambda p: orig_fwd(
            p,
            cfg,
            tok,
            events_u32=ev,
            event_lens=el,
            desc_bk=jnp.asarray(desc_bk),
            legal_counts=jnp.asarray(lcs_np),
            return_dense_bk=True,
            skip_value_head=True,
        )
    )(params)
    assert base_out.action_logits is not None
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.asarray(lcs_np)[:, None]
    active_b = (jnp.asarray(lcs_np) >= 2) & jnp.asarray(hero_np)
    n_hero = float(np.sum(hero_np))
    masked_s = jnp.where(valid_bk, base_out.action_logits, -1.0e30)
    logp_s = jnp.where(valid_bk, jax.nn.log_softmax(masked_s, axis=-1), -1.0e30)
    pi_s = jnp.where(valid_bk, jnp.exp(logp_s), 0.0)
    p_t = jnp.where(valid_bk & active_b[:, None], jnp.exp(jnp.where(valid_bk, ks_lp, -1.0e30)), 0.0)
    expected_dz_ks = jnp.where(
        valid_bk & active_b[:, None],
        (float(ks_beta) / n_hero) * (pi_s - p_t),
        0.0,
    )

    assert bool(jnp.all(jnp.isfinite(dz_ks))), "Non-finite logit gradient in ks loss!"
    max_grad_err = float(jnp.max(jnp.abs(dz_ks - expected_dz_ks)))
    assert max_grad_err < 1.0e-5, f"Exact logit gradient mismatch: max_err={max_grad_err:.2e}"

    # Explicitly confirm win turn (row 2) received non-zero KS gradient (NOT masked by mask_win_reg).
    assert float(jnp.max(jnp.abs(dz_ks[2, :4]))) > 1.0e-4, (
        "Win turn row 2 did not receive kickstarting gradient!"
    )
    # Explicitly confirm exact 0.0 gradient on illegal slots, opponent row 4, lc=1 row 5, lc=0 row 6.
    assert float(jnp.max(jnp.abs(jnp.where(valid_bk, 0.0, dz_ks)))) == 0.0
    assert float(jnp.max(jnp.abs(dz_ks[4]))) == 0.0
    assert float(jnp.max(jnp.abs(dz_ks[5]))) == 0.0
    assert float(jnp.max(jnp.abs(dz_ks[6]))) == 0.0

    # Verify parameter gradients are 100% finite (zero NaNs even with lc=0/1 & -inf padding).
    val_and_grad_ks = jax.jit(
        jax.value_and_grad(
            lambda p: actor_minibatch_loss(
                p, cfg, rl_cfg, **batch_kw, ks_teacher_logp=jnp.asarray(ks_lp), ks_beta=ks_beta
            ),
            has_aux=True,
        )
    )
    (_, aux_ks_p), g_ks_p = val_and_grad_ks(params)
    for k_p, g_leaf in g_ks_p.items():
        assert bool(jnp.all(jnp.isfinite(g_leaf))), f"Non-finite param grad on {k_p}"

    # Verify telemetry exactness (`loss_ks`, `ks_kl_fwd`, `ks_top1_agree`, `ks_grad_ratio`).
    expected_loss_ks = float(loss_with_ks - loss_pg_only)
    assert abs(float(aux_ks["loss_ks"]) - expected_loss_ks) < 1.0e-5
    exp_g_ks_norm = float(jnp.linalg.norm(dz_ks))
    exp_g_pg_norm = float(jnp.linalg.norm(dz_pg))
    exp_ratio = exp_g_ks_norm / max(exp_g_pg_norm, 1.0e-12)
    got_ratio = float(aux_ks["ks_grad_ratio"])
    assert math.isfinite(got_ratio) and abs(got_ratio - exp_ratio) < 1.0e-4, (
        f"ks_grad_ratio mismatch: got={got_ratio:.6f}, exp={exp_ratio:.6f}"
    )
    assert abs(float(aux_ks["ks_g_ks_sq"]) - exp_g_ks_norm**2) < 1.0e-5
    assert abs(float(aux_ks["ks_g_pg_sq"]) - exp_g_pg_norm**2) < 1.0e-5
    assert 0.0 <= float(aux_ks["ks_top1_agree"]) <= 1.0
    assert float(aux_ks_p["ks_kl_fwd"]) > 0.0

    # Verify ragged path (use_dense_bk=False) raises ValueError when use_ks=True.
    ragged_kw = dict(batch_kw)
    ragged_kw["desc_bk"] = None
    ragged_kw["desc_i8"] = jnp.full((B * 8, 16), -1, dtype=jnp.int8)
    ragged_kw["cand_game_id"] = jnp.repeat(jnp.arange(B, dtype=jnp.int32), 8)
    ragged_kw["chosen_flat"] = jnp.arange(B, dtype=jnp.int32) * 8
    ragged_kw["chosen_local"] = None
    ragged_kw["old_logp"] = jnp.full((B * 8,), -math.log(8.0), dtype=jnp.float32)
    ragged_kw["ema_logp"] = jnp.full((B * 8,), -math.log(8.0), dtype=jnp.float32)
    ragged_kw["q_priv"] = jnp.zeros((B * 8,), dtype=jnp.float32)
    raised = False
    try:
        actor_minibatch_loss(
            params, cfg, rl_cfg, **ragged_kw, ks_teacher_logp=jnp.asarray(ks_lp), ks_beta=ks_beta
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when kickstarting is invoked on ragged (non-dense) path"
    del g_off

    print(
        "[PASS] 2. Kickstart Loss, Exact Grad & Zero-NaN Edge Cases "
        f"(max_grad_err={max_grad_err:.2e}, ks_grad_ratio={got_ratio:.3f}, "
        f"loss_ks={float(aux_ks['loss_ks']):.4f}) [{time.perf_counter() - t0:.2f}s]"
    )


def test_3_schedule_kl_ema_suppression_and_trap_d() -> None:
    """Verify config validation, linear/cosine schedule, `kl_ema` suppression, and Trap D."""
    t0 = time.perf_counter()

    # Config validation checks.
    bad_configs = [
        {"kickstart_beta_start": -0.1, "kickstart_teacher_ckpt": "__synthetic__"},
        {"kickstart_beta_start": 0.5, "kickstart_teacher_ckpt": ""},
        {"kickstart_temp": 0.0},
        {"kickstart_temp": float("nan")},
        {"kickstart_temp": float("inf")},
        {"kickstart_decay_gens": -1},
        {"kickstart_schedule": "exponential"},
    ]
    for bad in bad_configs:
        raised = False
        try:
            V72RlConfig(**bad)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid config kwargs: {bad}"

    # Default OFF: kickstart_beta == 0.0 and kl_ema_beta untouched.
    cfg_off = V72RlConfig(gens=2560, kl_ema_beta=0.05, kl_ema_end=-1.0)
    s_off = generation_schedule(1, cfg_off)
    assert s_off["kickstart_beta"] == 0.0
    assert abs(s_off["kl_ema_beta"] - 0.05) < 1.0e-12

    # Linear schedule + kl_ema suppression: 0.0 -> 0.5*kl_ema -> 1.0*kl_ema.
    cfg_lin = V72RlConfig(
        gens=2560,
        critic_warmup_gens=0,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_decay_gens=1280,
        kickstart_schedule="linear",
        kickstart_suppress_kl_ema=True,
    )
    s1 = generation_schedule(1, cfg_lin)
    s641 = generation_schedule(641, cfg_lin)
    s1280 = generation_schedule(1280, cfg_lin)
    s1281 = generation_schedule(1281, cfg_lin)
    assert abs(s1["kickstart_beta"] - 0.50) < 1.0e-12
    assert abs(s1["kl_ema_beta"] - 0.0) < 1.0e-12
    assert abs(s641["kickstart_beta"] - 0.25) < 1.0e-12
    assert abs(s641["kl_ema_beta"] - 0.025) < 1.0e-12
    assert abs(s1280["kickstart_beta"] - (0.50 / 1280.0)) < 1.0e-12
    assert s1280["kl_ema_beta"] > 0.049
    assert s1281["kickstart_beta"] == 0.0
    assert abs(s1281["kl_ema_beta"] - 0.05) < 1.0e-12

    # Cosine schedule + critic_warmup_gens offset.
    cfg_cos = V72RlConfig(
        gens=2560,
        critic_warmup_gens=10,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_decay_gens=1280,
        kickstart_schedule="cosine",
        kickstart_suppress_kl_ema=True,
    )
    sc_cw = generation_schedule(10, cfg_cos)
    sc_1 = generation_schedule(11, cfg_cos)  # rl_gen=1
    sc_mid = generation_schedule(651, cfg_cos)  # rl_gen=641 -> frac=0.5 -> cos(pi/2)=0 -> 0.25
    sc_end = generation_schedule(1291, cfg_cos)  # rl_gen=1281 > 1280 -> 0.0
    assert sc_cw["critic_only"] is True and sc_cw["kickstart_beta"] == 0.0
    assert abs(sc_1["kickstart_beta"] - 0.50) < 1.0e-12 and abs(sc_1["kl_ema_beta"] - 0.0) < 1.0e-12
    assert abs(sc_mid["kickstart_beta"] - 0.25) < 1.0e-12
    assert abs(sc_mid["kl_ema_beta"] - 0.025) < 1.0e-12
    assert sc_end["kickstart_beta"] == 0.0 and abs(sc_end["kl_ema_beta"] - 0.05) < 1.0e-12

    # Suppress=False keeps full kl_ema from Gen 1.
    cfg_nosup = V72RlConfig(
        gens=2560,
        critic_warmup_gens=0,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_decay_gens=1280,
        kickstart_suppress_kl_ema=False,
    )
    sn1 = generation_schedule(1, cfg_nosup)
    assert abs(sn1["kickstart_beta"] - 0.50) < 1.0e-12
    assert abs(sn1["kl_ema_beta"] - 0.05) < 1.0e-12

    print(
        f"[PASS] 3. Schedule, Config Validation & kl_ema Suppression [{time.perf_counter() - t0:.2f}s]"
    )
