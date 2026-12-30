from __future__ import annotations

from ._h3_w8p_common import (
    _TABLES_DIR,
    Any,
    CriticReplayGroup,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    V72ModelConfig,
    V72RlConfig,
    actor_minibatch_loss,
    init_model_params,
    init_opt_state,
    jax,
    jnp,
    lax,
    make_kernel_ops,
    mext,
    np,
    optimizer_step,
    privq_fork_pair_loss,
    privq_minibatch_loss,
    privq_tv_loss,
)
from ._wave8_pipeline_dispatch_vmem_and_pad128 import _max_abs


def test_hoisted_actor_critic_and_unified_tv_parity() -> None:
    """Verify hoisted 2x3L actor_mb_step & unified Replay+TV+Fork critic_mb_step vs unhoisted ref."""
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    # 2 cohorts x 2 horizon = 4 steps, pack_steps=2 -> n_grp_total=2, num_minibatches=1 -> n_grp_mb=2!
    # B_micro = 2 * 6 = 12 -> triggers m_tile=512 (n_sb=4) in backbone_vert_train!
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=6,
        num_cohorts=2,
        horizon=2,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_replay_passes=0,
        frozen_league_frac=0.0,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=12,  # == B_micro -> exercises unified lax.fori_loop TV path!
        tv_min_fill=12,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    trainer = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=314,
        auto_warmup_compile=False,
    )
    assert trainer._can_hoist_actor_bb and trainer._can_hoist_privq_bb
    assert trainer._use_unified_tv

    ap = init_model_params(a_cfg, seed=41)
    qp = init_model_params(q_cfg, seed=42)
    a_opt = init_opt_state(ap, a_cfg)
    q_opt = init_opt_state(qp, q_cfg)
    u4 = trainer.u4

    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 2, 4, 515, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)
    v0, v1 = pool.views(0), pool.views(1)

    def _mk_grp(v: dict[str, Any]) -> PackedRolloutGroup:
        return PackedRolloutGroup(
            tok_pub_bf16=lax.bitcast_convert_type(jnp.asarray(v["tok_pub_u16"]), jnp.bfloat16),
            priv_extra_bf16=lax.bitcast_convert_type(
                jnp.asarray(v["priv_extra_u16"]), jnp.bfloat16
            ),
            events_u32=jnp.asarray(v["events_u32"]),
            event_lens=jnp.asarray(v["event_lens"], dtype=jnp.int32),
            desc_bk=jnp.asarray(v["desc_bk"]),
            legal_counts=jnp.asarray(v["legal_counts"], dtype=jnp.int32),
            b1_cd1_u8=jnp.asarray(v["b1_cd1_u8"]),
            b2_wait_u32=jnp.asarray(v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2)),
            b2_danger_u32=jnp.asarray(v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2)),
            actor_seat=jnp.asarray(v["actor_seat"], dtype=jnp.int32),
        )

    pkts_all = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), _mk_grp(v0), _mk_grp(v1))
    rng = np.random.default_rng(707)
    n_g, B_m = 2, 12
    ch_local = jnp.zeros((n_g, B_m), dtype=jnp.int32)
    old_lp = jnp.full((n_g, B_m, 32), -2.0, dtype=jnp.float32)
    ema_lp = jnp.full((n_g, B_m, 32), -2.1, dtype=jnp.float32)
    q_all = jnp.asarray(rng.normal(0.0, 0.3, (n_g, B_m, 32)).astype(np.float32))
    hero_all = jnp.ones((n_g, B_m), dtype=jnp.bool_)
    adv_all = jnp.asarray(rng.normal(0.0, 0.4, (n_g, B_m)).astype(np.float32))
    rk4_all = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, None], (n_g, B_m, 4, 4))
    hlg_all = jnp.asarray(rng.normal(0.0, 3000.0, (n_g, B_m)).astype(np.float32))
    hlgm_all = jnp.ones((n_g, B_m), dtype=jnp.float32)

    # A. Actor hoisted vs unhoisted reference
    lr_a = jnp.float32(8.0e-5)
    aq = jnp.float32(0.5)
    es = jnp.float32(0.01)
    ku = jnp.float32(0.0003)

    ap_new, _, a_aux, _a_gn, _, _, a_nf = trainer._actor_mb_step(
        jax.tree.map(jnp.copy, ap),
        jax.tree.map(jnp.copy, a_opt),
        pkts_all,
        ch_local,
        old_lp,
        ema_lp,
        q_all,
        hero_all,
        adv_all,
        rk4_all,
        hlg_all,
        hlgm_all,
        jnp.int32(0),
        aq,
        es,
        ku,
        lr_a,
    )
    assert not bool(a_nf)

    # Unhoisted single-microbatch jitted ref (avoids 4x LLVM unroll on CPU interpret=True!)
    @jax.jit
    def _one_actor_grad(ap_in, pkt_g, ch_g, old_g, ema_g, q_g, hero_g, adv_g, rk4_g, hlg_g, hlgm_g):
        return jax.value_and_grad(
            lambda p: actor_minibatch_loss(
                p,
                a_cfg,
                rl_cfg,
                tokens_bf16=pkt_g.tok_pub_bf16,
                events_u32=pkt_g.events_u32,
                event_lens=pkt_g.event_lens,
                desc_bk=pkt_g.desc_bk,
                legal_counts=pkt_g.legal_counts,
                chosen_local=ch_g,
                old_logp=old_g,
                ema_logp=ema_g,
                q_priv=q_g,
                adv_td=adv_g,
                hero_mask=hero_g,
                rank4_soft_tgt=rk4_g,
                hlgauss_tgt=hlg_g,
                hlgauss_mask=hlgm_g,
                b1_target_u8=pkt_g.b1_cd1_u8,
                b2_wait_u64=pkt_g.b2_wait_u32,
                b2_danger_u64=pkt_g.b2_danger_u32,
                alpha_q=aq,
                ent_scale=es,
                kl_unif_beta=ku,
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(ap_in)

    @jax.jit
    def _actor_opt_ref(ap_in, g_in, aopt_in):
        return optimizer_step(
            ap_in, g_in, aopt_in, a_cfg, lr=lr_a, region_b_wd=rl_cfg.region_b_wd, rl_cfg=rl_cfg
        )

    g_a_ref = jax.tree.map(jnp.zeros_like, ap)
    aux_a_sum = None
    for gi in range(n_g):
        pkt_g = jax.tree.map(lambda x, _gi=gi: x[_gi], pkts_all)
        (_, ax), gr = _one_actor_grad(
            ap,
            pkt_g,
            ch_local[gi],
            old_lp[gi],
            ema_lp[gi],
            q_all[gi],
            hero_all[gi],
            adv_all[gi],
            rk4_all[gi],
            hlg_all[gi],
            hlgm_all[gi],
        )
        g_a_ref = jax.tree.map(lambda a, g: a + g * jnp.float32(0.5), g_a_ref, gr)
        aux_a_sum = ax if aux_a_sum is None else jax.tree.map(lambda s, x: s + x, aux_a_sum, ax)
    ap_ref, _, _ = _actor_opt_ref(ap, g_a_ref, a_opt)
    a_aux_ref = jax.tree.map(lambda s: s * jnp.float32(0.5), aux_a_sum)
    a_param_diff = max(_max_abs(ap_new[k], ap_ref[k]) for k in ap)
    a_loss_diff = abs(float(a_aux["loss_total"]) - float(a_aux_ref["loss_total"]))
    assert a_param_diff < 1e-6 and a_loss_diff < 1e-6, (
        f"Hoisted actor mismatch: p={a_param_diff}, l={a_loss_diff}"
    )

    # B. Critic hoisted + unified fori_loop G1-TV + co-accumulated CRN Fork vs reference
    ch_desc_all = pkts_all.desc_bk[:, :, 0, :]
    ret_all = jnp.asarray(rng.normal(0.0, 0.6, (n_g, B_m)).astype(np.float32))
    crit_slab = CriticReplayGroup(
        tok_pub_bf16=pkts_all.tok_pub_bf16,
        priv_extra_bf16=pkts_all.priv_extra_bf16,
        events_u32=pkts_all.events_u32,
        event_lens=pkts_all.event_lens,
        chosen_desc_i8=ch_desc_all,
        returns=ret_all,
        rank4_soft_tgt=rk4_all,
        hlgauss_tgt=hlg_all,
        hlgauss_mask=hlgm_all,
    )
    # Build TV ring [64, ...]
    cap = 64
    tv_ring = (
        jnp.tile(pkts_all.tok_pub_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(pkts_all.priv_extra_bf16[0], (6, 1, 1))[:cap],
        jnp.tile(pkts_all.events_u32[0], (6, 1))[:cap],
        jnp.tile(pkts_all.event_lens[0], (6,))[:cap],
        jnp.tile(ch_desc_all[0], (6, 1))[:cap],
        jnp.tile(ret_all[0], (6,))[:cap],
        jnp.tile(rk4_all[0], (6, 1, 1))[:cap],
    )
    tv_fill = jnp.int32(32)
    tv_key = jax.random.key(9876)
    tv_w = jnp.float32(0.25)
    fk_w = jnp.float32(0.5)
    lr_c = jnp.float32(1.0e-4)

    # Fork batch P=4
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

    fk_g, fk_aux = trainer._fork_grad_fn(qp, fork_batch, fk_w)
    qp_new, _, _c_aux, tv_aux, _c_gn, _, _, c_nf = trainer._critic_mb_step(
        jax.tree.map(jnp.copy, qp),
        jax.tree.map(jnp.copy, q_opt),
        crit_slab,
        jnp.arange(n_g, dtype=jnp.int32),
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
    assert not bool(c_nf)

    # Single-step jitted refs (1 compile per distinct function -> fast CPU interpret=True!)
    @jax.jit
    def _one_crit_grad(qp_in, cg):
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
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(qp_in)

    @jax.jit
    def _one_tv_grad(qp_in, tv_idx_in):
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
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(qp_in)

    @jax.jit
    def _one_fork_grad(qp_in, fb):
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
                kernel_ops=tr_ops,
            ),
            has_aux=True,
        )(qp_in)

    @jax.jit
    def _crit_opt_ref(qp_in, g_in, qopt_in):
        return optimizer_step(
            qp_in, g_in, qopt_in, q_cfg, lr=lr_c, region_b_wd=rl_cfg.critic_wd, rl_cfg=rl_cfg
        )

    g_c_ref = jax.tree.map(jnp.zeros_like, qp)
    for gi in range(n_g):
        cg = jax.tree.map(lambda x, _gi=gi: x[_gi], crit_slab)
        (_, _), gr = _one_crit_grad(qp, cg)
        g_c_ref = jax.tree.map(lambda a, g: a + g * jnp.float32(0.5), g_c_ref, gr)

    tv_idx = jax.random.randint(tv_key, shape=(B_m,), minval=0, maxval=tv_fill, dtype=jnp.int32)
    (_, tv_aux_ref), gr_tv = _one_tv_grad(qp, tv_idx)
    g_c_ref = jax.tree.map(lambda a, g: a + g * tv_w, g_c_ref, gr_tv)

    (_, fk_aux_ref), gr_fk = _one_fork_grad(qp, fork_batch)
    g_c_ref = jax.tree.map(lambda a, g: a + g * fk_w, g_c_ref, gr_fk)

    qp_ref, _, _ = _crit_opt_ref(qp, g_c_ref, q_opt)
    c_param_diff = max(_max_abs(qp_new[k], qp_ref[k]) for k in qp)
    tv_mse_diff = abs(float(tv_aux["tv_q_mse"]) - float(tv_aux_ref["tv_q_mse"]))
    tv_ce_diff = abs(float(tv_aux["tv_q_rk4_ce"]) - float(tv_aux_ref["tv_q_rk4_ce"]))
    tv_vce_diff = abs(float(tv_aux["tv_v_rk4_ce"]) - float(tv_aux_ref["tv_v_rk4_ce"]))
    fk_diff = abs(float(fk_aux["fork_loss"]) - float(fk_aux_ref["fork_loss"]))
    assert c_param_diff < 1e-6, f"Critic hoisted+unified TV+fork param diff={c_param_diff}"
    assert max(tv_mse_diff, tv_ce_diff, tv_vce_diff, fk_diff) < 1e-6

    # Also verify tv_active=False skips TV cleanly (exact 0.0 TV aux)
    _, _, _, tv_aux_off, _, _, _, _ = trainer._critic_mb_step(
        jax.tree.map(jnp.copy, qp),
        jax.tree.map(jnp.copy, q_opt),
        crit_slab,
        jnp.arange(n_g, dtype=jnp.int32),
        lr_c,
        tv_ring,
        tv_fill,
        jnp.bool_(False),
        tv_key,
        jnp.int32(1),
        tv_w,
        jax.tree.map(jnp.zeros_like, qp),
        jnp.bool_(False),
    )
    assert all(float(v) == 0.0 for v in tv_aux_off.values())
    print(
        f"[PASS] 3. Hoisted 14m tier2 (detect_races=True) parity | "
        f"actor_dp={a_param_diff:.2e} critic_tv_fork_dp={c_param_diff:.2e} "
        f"tv_aux_diff={max(tv_mse_diff, tv_ce_diff, tv_vce_diff):.2e}"
    )
