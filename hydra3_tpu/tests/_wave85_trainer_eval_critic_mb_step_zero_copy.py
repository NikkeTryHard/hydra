from __future__ import annotations

try:
    from _wave85_trainer_eval_common import (
        _TABLES_DIR,
        PUBLIC_WIRE_WIDTH,
        Any,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _extract_balanced_regions,
        _make_prod_14m_trainer_and_shapes,
        _make_tpu_v6e_mesh,
        _max_abs,
        export,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        lax,
        mext,
        np,
        optimizer_step,
        privq_fork_pair_loss,
        privq_minibatch_loss,
        privq_tv_loss,
        re,
    )
except ModuleNotFoundError:
    from tests._wave85_trainer_eval_common import (
        _TABLES_DIR,
        PUBLIC_WIRE_WIDTH,
        Any,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _extract_balanced_regions,
        _make_prod_14m_trainer_and_shapes,
        _make_tpu_v6e_mesh,
        _max_abs,
        export,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        lax,
        mext,
        np,
        optimizer_step,
        privq_fork_pair_loss,
        privq_minibatch_loss,
        privq_tv_loss,
        re,
    )


def test_1_critic_mb_step_zero_copy_tv_parity_and_hlo() -> None:
    # Part A: Exact numerical parity across all (tv_active, fork) combos (XLA fast model)
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=6,
        num_cohorts=2,
        horizon=2,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.0,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=12,  # == B_micro (pack_steps=2 * Bc=6)
        tv_min_fill=12,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    assert trainer._use_unified_tv and not trainer._use_separate_tv

    # Multi-pass TV (tv_critic_passes > 1) must route to separate TV so 1x/gen unified path stays minimal
    rl_tv2 = V72RlConfig(
        batch_per_cohort=6,
        num_cohorts=2,
        horizon=2,
        num_minibatches=1,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=12,
        tv_min_fill=12,
        tv_critic_weight=0.25,
        tv_critic_passes=2,
    )
    tr_tv2 = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_tv2, pack_steps=2, seed=405, auto_warmup_compile=False
    )
    assert (not tr_tv2._use_unified_tv) and tr_tv2._use_separate_tv

    qp = init_model_params(q_cfg, seed=21)
    q_opt = init_opt_state(qp, q_cfg)
    u4 = trainer.u4
    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 2, 4, 717, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)
    v0, v1 = pool.views(0), pool.views(1)

    rng = np.random.default_rng(808)
    B_m = 12

    def _mk_cg(v: dict[str, Any]) -> CriticReplayGroup:
        return CriticReplayGroup(
            tok_pub_bf16=lax.bitcast_convert_type(jnp.asarray(v["tok_pub_u16"]), jnp.bfloat16),
            priv_extra_bf16=lax.bitcast_convert_type(
                jnp.asarray(v["priv_extra_u16"]), jnp.bfloat16
            ),
            events_u32=jnp.asarray(v["events_u32"]),
            event_lens=jnp.asarray(v["event_lens"], dtype=jnp.int32),
            chosen_desc_i8=jnp.asarray(v["desc_bk"][:, 0, :]),
            returns=jnp.asarray(rng.normal(0.0, 0.6, (B_m,)).astype(np.float32)),
            rank4_soft_tgt=jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B_m, 4, 4)),
            hlgauss_tgt=jnp.asarray(rng.normal(0.0, 3000.0, (B_m,)).astype(np.float32)),
            hlgauss_mask=jnp.ones((B_m,), dtype=jnp.float32),
        )

    cgs = [_mk_cg(v0), _mk_cg(v1), _mk_cg(v0), _mk_cg(v1)]
    crit_slab = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *cgs)
    grp_idx = jnp.array([2, 1], dtype=jnp.int32)
    cap = 64
    tv_ring = (
        jnp.tile(crit_slab.tok_pub_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(crit_slab.priv_extra_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(crit_slab.events_u32[0], (6, 1))[:cap],
        jnp.tile(crit_slab.event_lens[0], (6,))[:cap],
        jnp.tile(crit_slab.chosen_desc_i8[0], (6, 1))[:cap],
        jnp.tile(crit_slab.returns[0], (6,))[:cap],
        jnp.tile(crit_slab.rank4_soft_tgt[0], (6, 1, 1))[:cap],
    )
    tv_fill = jnp.int32(36)
    tv_key = jax.random.key(4242)
    tv_w = jnp.float32(0.25)
    fk_w = jnp.float32(0.5)
    lr_c = jnp.float32(1.0e-4)

    P = 4
    fork_batch = (
        jnp.asarray(v0["tok_pub_pad128_u16"][:P]),
        jnp.asarray(v0["priv_extra_u16"][:P]),
        jnp.asarray(v0["events_u32"][:P]),
        jnp.asarray(v0["event_lens"][:P], dtype=jnp.int32),
        jnp.asarray(v0["desc_bk"][:P, 0, :]),
        jnp.asarray(v0["desc_bk"][:P, 1, :]),
        jnp.asarray([0.3, -0.2, 0.1, -0.5], dtype=jnp.float32),
        jnp.ones((P,), dtype=jnp.bool_),
        jnp.array([True, True, False, False], dtype=jnp.bool_),
    )
    fk_g, _ = trainer._fork_grad_fn(qp, fork_batch, fk_w)
    zero_g = jax.tree.map(jnp.zeros_like, qp)

    # Jitted reference gradients (matches XLA fusion order bit-for-bit!)
    @jax.jit
    def _one_crit_grad(p_in, cg):
        return jax.value_and_grad(
            lambda p: privq_minibatch_loss(
                p,
                q_cfg,
                rl_cfg,
                tokens_priv_bf16=cg.tok_pub_bf16,
                tokens_priv_extra_bf16=cg.priv_extra_bf16,
                events_u32=cg.events_u32,
                event_lens=cg.event_lens,
                chosen_desc_i8=cg.chosen_desc_i8,
                returns=cg.returns,
                rank4_soft_tgt=cg.rank4_soft_tgt,
                hlgauss_tgt=cg.hlgauss_tgt,
                hlgauss_mask=cg.hlgauss_mask,
                u4=u4,
            ),
            has_aux=True,
        )(p_in)

    @jax.jit
    def _one_tv_grad(p_in, tv_idx_in):
        return jax.value_and_grad(
            lambda p: privq_tv_loss(
                p,
                q_cfg,
                rl_cfg,
                tokens_priv_bf16=tv_ring[0][tv_idx_in],
                tokens_priv_extra_bf16=tv_ring[1][tv_idx_in],
                events_u32=tv_ring[2][tv_idx_in],
                event_lens=tv_ring[3][tv_idx_in],
                chosen_desc_i8=tv_ring[4][tv_idx_in],
                term_returns=tv_ring[5][tv_idx_in],
                term_rank4_onehot=tv_ring[6][tv_idx_in],
                u4=u4,
            ),
            has_aux=True,
        )(p_in)

    @jax.jit
    def _one_fork_grad(p_in, fb):
        return jax.value_and_grad(
            lambda p: privq_fork_pair_loss(
                p,
                q_cfg,
                rl_cfg,
                tokens_priv_bf16=fb[0],
                tokens_priv_extra_bf16=fb[1],
                events_u32=fb[2],
                event_lens=fb[3],
                desc_ch_i8=fb[4],
                desc_alt_i8=fb[5],
                dg_target=fb[6],
                valid_pair=fb[7],
                unif_mask=fb[8],
                u4=u4,
            ),
            has_aux=True,
        )(p_in)

    @jax.jit
    def _opt_ref(p_in, g_in, o_in):
        return optimizer_step(
            p_in,
            g_in,
            o_in,
            q_cfg,
            lr=lr_c,
            region_b_wd=rl_cfg.critic_wd,
            rl_cfg=rl_cfg,
            muon_wd=rl_cfg.critic_muon_wd,
        )

    g_rep_ref = jax.tree.map(jnp.zeros_like, qp)
    aux_rep_sum = None
    for gi in [2, 1]:
        cg = jax.tree.map(lambda x, _gi=gi: x[_gi], crit_slab)
        (_, ax), gr = _one_crit_grad(qp, cg)
        g_rep_ref = jax.tree.map(lambda a, g: a + g * jnp.float32(0.5), g_rep_ref, gr)
        aux_rep_sum = (
            ax if aux_rep_sum is None else jax.tree.map(lambda s, x: s + x, aux_rep_sum, ax)
        )
    aux_rep_ref = jax.tree.map(lambda s: s * jnp.float32(0.5), aux_rep_sum)

    tv_idx = jax.random.randint(tv_key, shape=(B_m,), minval=0, maxval=tv_fill, dtype=jnp.int32)
    (_, tv_aux_ref), g_tv_ref = _one_tv_grad(qp, tv_idx)
    (_, _), g_fk_ref = _one_fork_grad(qp, fork_batch)

    for tv_on in (False, True):
        for fk_on in (False, True):
            # Intentionally pass non-zero fk_g even when fk_on=False to verify branchless masking!
            qp_new, _, c_aux, tv_aux, _, _, _, nf = trainer._critic_mb_step(
                jax.tree.map(jnp.copy, qp),
                jax.tree.map(jnp.copy, q_opt),
                crit_slab,
                grp_idx,
                lr_c,
                tv_ring,
                tv_fill,
                jnp.bool_(tv_on),
                tv_key,
                jnp.int32(1),
                tv_w,
                fk_g,
                jnp.bool_(fk_on),
            )
            assert not bool(nf)
            g_tot = g_rep_ref
            if tv_on:
                g_tot = jax.tree.map(lambda a, g: a + g * tv_w, g_tot, g_tv_ref)
            if fk_on:
                g_tot = jax.tree.map(lambda a, g: a + g * fk_w, g_tot, g_fk_ref)
            qp_ref, _, _ = _opt_ref(qp, g_tot, q_opt)
            dp = max(_max_abs(qp_new[k], qp_ref[k]) for k in qp)
            assert dp < 1e-6, f"critic_mb_step parity fail (tv={tv_on}, fk={fk_on}): dp={dp}"
            for k in aux_rep_ref:
                assert abs(float(c_aux[k]) - float(aux_rep_ref[k])) < 1e-6
            if tv_on:
                for k in tv_aux_ref:
                    assert abs(float(tv_aux[k]) - float(tv_aux_ref[k])) < 1e-6
            else:
                assert all(float(v) == 0.0 for v in tv_aux.values())

    # Edge case: tv_active=True but tv_n_passes=0 must skip TV cleanly
    qp_z, _, _, tv_aux_z, _, _, _, _ = trainer._critic_mb_step(
        jax.tree.map(jnp.copy, qp),
        jax.tree.map(jnp.copy, q_opt),
        crit_slab,
        grp_idx,
        lr_c,
        tv_ring,
        tv_fill,
        jnp.bool_(True),
        tv_key,
        jnp.int32(0),
        tv_w,
        zero_g,
        jnp.bool_(False),
    )
    assert all(float(v) == 0.0 for v in tv_aux_z.values())
    qp_rep_only, _, _ = _opt_ref(qp, g_rep_ref, q_opt)
    assert max(_max_abs(qp_z[k], qp_rep_only[k]) for k in qp) < 1e-6

    # Part B: Offline TPU v6e StableHLO + HLO Audit of production 14m critic_mb_step_fn
    prod_tr, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    n_grp_total, n_grp_mb, B_micro = 32, 16, 2048
    crit_slab_s = CriticReplayGroup(
        tok_pub_bf16=_s((4 * n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((4 * n_grp_total, B_micro, 39, 16), jnp.bfloat16),
        events_u32=_s((4 * n_grp_total, B_micro, 72), jnp.uint32),
        event_lens=_s((4 * n_grp_total, B_micro), jnp.int32),
        chosen_desc_i8=_s((4 * n_grp_total, B_micro, 16), jnp.int8),
        returns=_s((4 * n_grp_total, B_micro), jnp.float32),
        rank4_soft_tgt=_s((4 * n_grp_total, B_micro, 4, 4), jnp.float32),
        hlgauss_tgt=_s((4 * n_grp_total, B_micro), jnp.float32),
        hlgauss_mask=_s((4 * n_grp_total, B_micro), jnp.float32),
    )
    tv_ring_s = (
        _s((16384, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        _s((16384, 39, 16), jnp.bfloat16),
        _s((16384, 72), jnp.uint32),
        _s((16384,), jnp.int32),
        _s((16384, 16), jnp.int8),
        _s((16384,), jnp.float32),
        _s((16384, 4, 4), jnp.float32),
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_crit = export.export(prod_tr._critic_mb_step, platforms=("tpu",))(
            sh["qp_s"],
            sh["qopt_s"],
            crit_slab_s,
            _s((n_grp_mb,), jnp.int32),
            sh["sf32"],
            tv_ring_s,
            sh["si32"],
            sh["sbool"],
            sh["rk_s"],
            sh["si32"],
            sh["sf32"],
            sh["qp_s"],
            sh["sbool"],
        )
        mlir = e_crit.mlir_module()

    while_regions = _extract_balanced_regions(mlir, "stablehlo.while")
    assert while_regions
    # Verify BOTH cond{} and do{} regions of every stablehlo.while contain ZERO stablehlo.case!
    assert any("dynamic_index_in_dim" in wr and "hydra_bvt_s0_fwd" in wr for wr in while_regions), (
        "Expected critic while do{} body to contain dynamic_index_in_dim + hydra_bvt_s0_fwd!"
    )
    for wr in while_regions:
        assert "stablehlo.case" not in wr, (
            "FOUND stablehlo.case INSIDE critic_mb_step_fn while loop!"
        )

    case_regions = _extract_balanced_regions(mlir, "stablehlo.case")
    assert len(case_regions) == 1, (
        f"Expected exactly 1 top-level tv_active case, got {len(case_regions)}"
    )
    for cr in case_regions:
        assert "128x2048x39x112xbf16" not in cr, "crit_slab leaked into stablehlo.case!"
        assert "128x2048x72xui32" not in cr, "crit_slab events leaked into stablehlo.case!"

    cc_blob = "\n".join(
        ln for ln in mlir.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
    )
    assert cc_blob.count("hydra_bvt_s0_fwd") == 1
    assert cc_blob.count("hydra_bvt_s1_fwd") == 1
    assert cc_blob.count("hydra_bvt_s2_fwd") == 1
    assert cc_blob.count("hydra_bvt_s2_bwd") == 1
    assert cc_blob.count("hydra_bvt_s1_bwd") == 1
    assert cc_blob.count("hydra_bvt_s0_bwd") == 1
    assert cc_blob.count("edit_scorer_chosen_sb_vmem_fwd") == 1
    assert cc_blob.count("edit_scorer_chosen_sb_vmem_bwd") == 1
    assert mlir.count('"stablehlo.scatter"') == 0

    # Also verify XLA HLO dialect on local CPU lowering has NO conditional inside while body
    lo_cpu = trainer._critic_mb_step.lower(
        qp,
        q_opt,
        crit_slab,
        grp_idx,
        lr_c,
        tv_ring,
        tv_fill,
        jnp.bool_(True),
        tv_key,
        jnp.int32(1),
        tv_w,
        fk_g,
        jnp.bool_(True),
    )
    hlo_txt = lo_cpu.as_text("hlo")
    for m_fn in re.finditer(r"%\w*body\w*\s*\([^)]*\)\s*\{[^}]*\}", hlo_txt):
        assert "conditional(" not in m_fn.group(0), (
            f"HLO conditional found in while body: {m_fn.group(0)[:200]}"
        )

    print(
        "[PASS] 1. critic_mb_step_fn zero-copy TV parity (all 4 tv/fork combos + n_passes=0 + tv_passes=2 fallback) "
        "| TPU v6e HLO: 0 case inside while, 0 crit_slab capture, 1 bvt F+B site!"
    )
