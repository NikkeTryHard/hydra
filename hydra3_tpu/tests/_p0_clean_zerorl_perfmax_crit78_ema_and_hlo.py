from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        StepOutcome,
        V72ModelConfig,
        V72RlConfig,
        init_model_params,
        jax,
        jnp,
        np,
        privq_minibatch_loss,
        time,
    )
    from _p0_clean_zerorl_extra_perfmax import (
        _wave_perfmax_11b_deferred_batched_vgrp_rp,
        _wave_perfmax_11c_typed_prngkey_roundtrip,
        _wave_perfmax_11e_offline_tpu_hlo,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        StepOutcome,
        V72ModelConfig,
        V72RlConfig,
        init_model_params,
        jax,
        jnp,
        np,
        privq_minibatch_loss,
        time,
    )
    from tests._p0_clean_zerorl_extra_perfmax import (
        _wave_perfmax_11b_deferred_batched_vgrp_rp,
        _wave_perfmax_11c_typed_prngkey_roundtrip,
        _wave_perfmax_11e_offline_tpu_hlo,
    )


def test_11_perfmax_crit78_vgrp_prng_ema_compact_and_hlo() -> None:
    t0 = time.perf_counter()

    from hydra3_tpu.tpu_buffers import CriticReplayGroup
    from hydra3_tpu.trainer import (
        BootRawPacket,
        PackedRolloutGroup,
        _build_ema_compact_indices,
    )

    # 11a. Static 7/8 crit_slab compaction (exact (c*Bc + lane) & 7 == 0 exclusion for BOTH cohorts!)
    a_tiny = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
    )
    q_tiny = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
    )
    C, T, Bc, K = 2, 8, 16, 2
    B_micro = K * Bc  # 32
    n_steps = C * T  # 16
    n_grp = n_steps // K  # 8 -> 7 compacted groups!
    rl_cmp = V72RlConfig(
        gens=8,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        kl_ema_beta=0.04,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_critic_weight=0.25,
    )
    rl_uncomp = V72RlConfig(
        gens=8,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        kl_ema_beta=0.04,
        tv_critic_slots=0,
    )
    tr_cmp = Hydra3TpuTrainer(
        a_tiny, q_tiny, rl_cmp, pack_steps=K, seed=1101, auto_warmup_compile=False
    )
    tr_unc = Hydra3TpuTrainer(
        a_tiny, q_tiny, rl_uncomp, pack_steps=K, seed=1101, auto_warmup_compile=False
    )
    assert (
        tr_cmp._can_compact_crit_78 and tr_cmp._crit_n_grp_total == 7 and tr_cmp._crit_n_grp_mb == 7
    )
    assert tr_cmp._replay_ring.groups_per_gen == 7
    assert (not tr_unc._can_compact_crit_78) and tr_unc._crit_n_grp_total == 8

    ap_t = init_model_params(a_tiny, seed=1111)
    qp_t = init_model_params(q_tiny, seed=1112)
    rng = np.random.default_rng(1113)

    tok_pub_np = rng.normal(0.0, 0.3, (n_grp, B_micro, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    priv_ex_np = rng.normal(0.0, 0.3, (n_grp, B_micro, 39, 16)).astype(np.float32)
    ev_np = np.zeros((n_grp, B_micro, 72), dtype=np.uint32)
    el_np = np.ones((n_grp, B_micro), dtype=np.int32)
    desc_np = np.full((n_grp, B_micro, 32, 16), -1, dtype=np.int8)
    lc_np = rng.integers(1, 7, size=(n_grp, B_micro), dtype=np.int32)
    for g in range(n_grp):
        for b in range(B_micro):
            for k in range(int(lc_np[g, b])):
                desc_np[g, b, k, 0] = k
                desc_np[g, b, k, 1] = 1
                desc_np[g, b, k, 3] = (g + b + k) % 34
    ch_np = np.minimum(rng.integers(0, 6, size=(n_grp, B_micro), dtype=np.int32), lc_np - 1)
    old_np = np.full((n_grp, B_micro, 32), -1.0e30, dtype=np.float32)
    for g in range(n_grp):
        for b in range(B_micro):
            l_i = int(lc_np[g, b])
            z = rng.normal(0.0, 0.5, (l_i,)).astype(np.float32)
            z -= float(np.max(z))
            old_np[g, b, :l_i] = z - float(np.log(np.sum(np.exp(z))))
    # ~68% hero for 11d 6/8 active-hero EMA compaction; all-hero for 11a pure 7/8 TV compaction parity.
    hero_np = rng.random((n_grp, B_micro)) < 0.68
    hero_all_np = np.ones((n_grp, B_micro), dtype=np.bool_)
    seat_np = (np.arange(n_grp * B_micro, dtype=np.int32) & 3).reshape(n_grp, B_micro)

    pkts_a = PackedRolloutGroup(
        tok_pub_bf16=jnp.asarray(tok_pub_np, dtype=jnp.bfloat16),
        priv_extra_bf16=jnp.asarray(priv_ex_np, dtype=jnp.bfloat16),
        events_u32=jnp.asarray(ev_np),
        event_lens=jnp.asarray(el_np),
        desc_bk=jnp.asarray(desc_np),
        legal_counts=jnp.asarray(lc_np),
        b1_cd1_u8=jnp.zeros((n_grp, B_micro, 4, 37), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((n_grp, B_micro, 3, 2), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((n_grp, B_micro, 3, 2), dtype=jnp.uint32),
        actor_seat=jnp.asarray(seat_np),
    )
    # Mark every tick kyoku_done so hlgauss_mask == 1.0 uniformly across all active rows
    td_np = np.zeros((n_steps, Bc), dtype=np.bool_)
    td_np[T - 1 :: T, :] = True
    kd_np = np.ones((n_steps, Bc), dtype=np.bool_)
    rk4_np = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (n_steps, Bc, 1))
    ds4_np = rng.normal(0.0, 2000.0, (n_steps, Bc, 4)).astype(np.float32)
    outcomes = StepOutcome(
        term_done=jnp.asarray(td_np),
        kyoku_done=jnp.asarray(kd_np),
        term_rank4=jnp.asarray(rk4_np),
        ds4_pts=jnp.asarray(ds4_np),
    )
    boot_pkts = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=jnp.zeros((Bc, 39, 128), dtype=jnp.uint16),
            priv_extra_u16=jnp.zeros((Bc, 39, 16), dtype=jnp.uint16),
            events_u32=jnp.zeros((Bc, 72), dtype=jnp.uint32),
            event_lens=jnp.ones((Bc,), dtype=jnp.int32),
            actor_seat=jnp.arange(Bc, dtype=jnp.int32) & 3,
        )
        for _ in range(C)
    )

    sw_cmp = tr_cmp._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_all_np),
        outcomes,
        boot_pkts,
        jnp.bool_(True),
    )
    sw_unc = tr_unc._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_all_np),
        outcomes,
        boot_pkts,
        jnp.bool_(True),
    )
    crit_cmp: CriticReplayGroup = sw_cmp[6]
    crit_unc: CriticReplayGroup = sw_unc[6]
    assert crit_cmp.tok_pub_bf16.shape == (7, B_micro, 39, PUBLIC_WIRE_WIDTH)
    assert crit_unc.tok_pub_bf16.shape == (8, B_micro, 39, PUBLIC_WIRE_WIDTH)

    # Wildly perturb held-out lanes (lanes 0, 8 in BOTH cohort 0 and cohort 1) -> EXACT 0.0 diff on crit_cmp!
    tok_pert = tok_pub_np.reshape(C, T, Bc, 39, PUBLIC_WIRE_WIDTH).copy()
    tok_pert[:, :, 0::8, :, :] = 99.0
    ds4_pert = ds4_np.reshape(C, T, Bc, 4).copy()
    ds4_pert[:, :, 0::8, :] = -50000.0
    pkts_pert = pkts_a._replace(
        tok_pub_bf16=jnp.asarray(
            tok_pert.reshape(n_grp, B_micro, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16
        )
    )
    outcomes_pert = outcomes._replace(ds4_pts=jnp.asarray(ds4_pert.reshape(n_steps, Bc, 4)))
    sw_cmp_pert = tr_cmp._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_pert,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_all_np),
        outcomes_pert,
        boot_pkts,
        jnp.bool_(True),
    )
    for f_name in CriticReplayGroup._fields:
        v_a = getattr(crit_cmp, f_name)
        v_b = getattr(sw_cmp_pert[6], f_name)
        if v_a is None and v_b is None:
            continue
        assert v_a is not None and v_b is not None, f"None mismatch on crit_slab.{f_name}"
        d_ho = float(jnp.max(jnp.abs(v_a.astype(jnp.float32) - v_b.astype(jnp.float32))))
        assert d_ho == 0.0, f"Held-out lane leaked into compacted crit_slab.{f_name}: {d_ho}"

    # Compare 7-chunk compacted critic loss & gradients vs 8-chunk masked uncompacted reference!
    lanes_cb = jnp.arange(C * Bc, dtype=jnp.int32).reshape(C, Bc)
    keep_mask = jnp.broadcast_to(((lanes_cb & 7) != 0)[:, None, :], (C, T, Bc)).reshape(
        n_grp, B_micro
    )
    crit_masked8 = crit_unc._replace(
        returns=jnp.where(keep_mask, crit_unc.returns, jnp.float32(0.0)),
        rank4_soft_tgt=jnp.where(
            keep_mask[..., None, None], crit_unc.rank4_soft_tgt, jnp.float32(0.0)
        ),
        hlgauss_tgt=jnp.where(keep_mask, crit_unc.hlgauss_tgt, jnp.float32(0.0)),
        hlgauss_mask=jnp.where(keep_mask, crit_unc.hlgauss_mask, jnp.float32(0.0)),
    )

    def _mean_crit_loss(p_in, slab_in, n_g: int, rl_in: V72RlConfig):
        def _one(g_i):
            cg = jax.tree.map(lambda x: x[g_i], slab_in)
            return privq_minibatch_loss(
                p_in,
                q_tiny,
                rl_in,
                tokens_priv_bf16=cg.tok_pub_bf16,
                tokens_priv_extra_bf16=cg.priv_extra_bf16,
                events_u32=cg.events_u32,
                event_lens=cg.event_lens,
                chosen_desc_i8=cg.chosen_desc_i8,
                returns=cg.returns,
                rank4_soft_tgt=cg.rank4_soft_tgt,
                hlgauss_tgt=cg.hlgauss_tgt,
                hlgauss_mask=cg.hlgauss_mask,
                u4=tr_cmp.u4,
            )

        losses, auxes = jax.vmap(_one)(jnp.arange(n_g, dtype=jnp.int32))
        return jnp.mean(losses), jax.tree.map(lambda x: jnp.mean(x, axis=0), auxes)

    (_, aux7), g7 = jax.value_and_grad(
        lambda p: _mean_crit_loss(p, crit_cmp, 7, rl_cmp), has_aux=True
    )(qp_t)
    (_, aux8), _ = jax.value_and_grad(
        lambda p: _mean_crit_loss(p, crit_masked8, 8, rl_cmp), has_aux=True
    )(qp_t)
    for k_eq in ("q_act_rk4_ce", "q_mse", "v_hlg_ce", "critic_bias"):
        d_m = abs(float(aux7[k_eq]) - float(aux8[k_eq]))
        assert d_m < 1e-5, (
            f"Compacted vs masked {k_eq} mismatch: {float(aux7[k_eq])} vs {float(aux8[k_eq])}"
        )
    assert abs(float(aux7["critic_ev"]) - float(aux8["critic_ev"])) < 5e-3
    # P0-06 fixed: rank4_soft_ce_loss divides by exact active count on BOTH compacted and masked 8-chunk!
    assert abs(float(aux7["v_rk4_ce"]) - float(aux8["v_rk4_ce"])) < 1e-5

    # Verify exact gradient parity on the active-normalized terms (q_rk4 + q_mse + hlg) vs masked 8-chunk!
    def _active_terms_loss(p_in, slab_in, n_g: int):
        _, ax = _mean_crit_loss(p_in, slab_in, n_g, rl_cmp)
        return (
            rl_cmp.q_rk4_weight * ax["q_act_rk4_ce"]
            + rl_cmp.q_mse_weight * ax["q_mse"]
            + rl_cmp.hlgauss_weight * ax["v_hlg_ce"]
        )

    g7_act = jax.grad(lambda p: _active_terms_loss(p, crit_cmp, 7))(qp_t)
    g8_act = jax.grad(lambda p: _active_terms_loss(p, crit_masked8, 8))(qp_t)
    g_act_diff = max(float(jnp.max(jnp.abs(g7_act[k] - g8_act[k]))) for k in qp_t)
    assert g_act_diff < 1e-5, f"Compacted vs masked active-term grad mismatch: {g_act_diff}"

    # Verify full privq_minibatch_loss gradient (including v_rk4) matches single unchunked 224-row active ref!
    flat_active = jax.tree.map(lambda x: x.reshape((7 * B_micro,) + x.shape[2:]), crit_cmp)
    (_, aux_all224), g_all224 = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_tiny,
            rl_cmp,
            tokens_priv_bf16=flat_active.tok_pub_bf16,
            tokens_priv_extra_bf16=flat_active.priv_extra_bf16,
            events_u32=flat_active.events_u32,
            event_lens=flat_active.event_lens,
            chosen_desc_i8=flat_active.chosen_desc_i8,
            returns=flat_active.returns,
            rank4_soft_tgt=flat_active.rank4_soft_tgt,
            hlgauss_tgt=flat_active.hlgauss_tgt,
            hlgauss_mask=flat_active.hlgauss_mask,
            u4=tr_cmp.u4,
        ),
        has_aux=True,
    )(qp_t)
    g_full_diff = max(float(jnp.max(jnp.abs(g7[k] - g_all224[k]))) for k in qp_t)
    assert abs(float(aux7["loss_critic"]) - float(aux_all224["loss_critic"])) < 1e-5
    assert g_full_diff < 2.5e-5, (
        f"Compacted 7-chunk full grad vs all-224-active ref mismatch: {g_full_diff}"
    )

    # Verify ContiguousCriticReplayRing stores compacted 7-chunk slabs (saving exact 12.5% HBM!)
    tr_cmp._replay_ring.push_generation_slab(crit_cmp, tr_cmp.device)
    tr_unc._replay_ring.push_generation_slab(crit_unc, tr_unc.device)
    assert tr_cmp._replay_ring.allocated_bytes * 8 == tr_unc._replay_ring.allocated_bytes * 7
    tr_cmp.close()
    tr_unc.close()

    vgrp_diff = _wave_perfmax_11b_deferred_batched_vgrp_rp()
    _wave_perfmax_11c_typed_prngkey_roundtrip()

    # 11d. Active-hero actor_ema sweep compaction (static 6/8 bucket vs full 8/8) bit-exact on all active rows!
    tr_ema = Hydra3TpuTrainer(
        a_tiny, q_tiny, rl_cmp, pack_steps=K, seed=1102, auto_warmup_compile=False
    )
    assert (
        tr_ema._can_compact_ema
        and tr_ema._ema_compact_groups == 6
        and tr_ema._sweep_and_gae_ema_compact is not None
    )
    pair_idx = _build_ema_compact_indices(
        lc_np, hero_np, n_grp, tr_ema._ema_compact_groups, B_micro
    )
    assert pair_idx is not None, "Expected ~68% hero rows to fit 6/8 compact bucket!"
    g_idx_d, inv_idx_d = jnp.asarray(pair_idx[0]), jnp.asarray(pair_idx[1])
    sw_ema_c = tr_ema._sweep_and_gae_ema_compact(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_np),
        outcomes,
        boot_pkts,
        g_idx_d,
        inv_idx_d,
    )
    sw_ema_f = tr_ema._sweep_and_gae_full(
        ap_t,
        qp_t,
        pkts_a,
        jnp.asarray(ch_np),
        jnp.asarray(old_np),
        jnp.asarray(hero_np),
        outcomes,
        boot_pkts,
        jnp.bool_(True),
    )
    ema_c_np = np.asarray(sw_ema_c[0], dtype=np.float32)
    ema_f_np = np.asarray(sw_ema_f[0], dtype=np.float32)
    act_mask = (lc_np >= 2) & hero_np
    ema_act_diff = float(np.max(np.abs(ema_c_np[act_mask] - ema_f_np[act_mask])))
    ema_inact_max = float(np.max(np.abs(ema_c_np[~act_mask])))
    assert ema_act_diff == 0.0, f"Compacted actor_ema diverged on active hero rows: {ema_act_diff}"
    assert ema_inact_max == 0.0, f"Compacted actor_ema non-zero on inactive rows: {ema_inact_max}"
    for out_i in (1, 2, 3, 4, 5, 7, 8):
        d_o = float(
            jnp.max(
                jnp.abs(sw_ema_c[out_i].astype(jnp.float32) - sw_ema_f[out_i].astype(jnp.float32))
            )
        )
        assert d_o == 0.0, f"Compacted sweep output {out_i} differed from full: {d_o}"
    # Verify safe overflow fallback returns None when active count exceeds bucket capacity
    ovf_pair = _build_ema_compact_indices(
        np.full((n_grp, B_micro), 4, dtype=np.int32),
        np.ones((n_grp, B_micro), dtype=np.bool_),
        n_grp,
        tr_ema._ema_compact_groups,
        B_micro,
    )
    assert ovf_pair is None, "Overflow active count must fall back cleanly to None!"
    tr_ema.close()

    _wave_perfmax_11e_offline_tpu_hlo()

    print(
        f"[PASS] 11. TPU Perfmax Hits #2/#5/#6/#7: 7/8 crit_slab (grad_diff={g_act_diff:.2e}, full={g_full_diff:.2e}, 0.0 leak), "
        f"batched vgrp (diff={vgrp_diff:.2e}), typed PRNGKey bit-exact, 24-chunk EMA (diff={ema_act_diff:.2e}), "
        f"14m TPU HLO (28-iter critic, 0 u32->u16 bitcast, {{3,2,1,0}}) [{time.perf_counter() - t0:.2f}s]"
    )
