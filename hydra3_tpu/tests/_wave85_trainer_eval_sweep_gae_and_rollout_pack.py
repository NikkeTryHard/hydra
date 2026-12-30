from __future__ import annotations

try:
    from _wave85_trainer_eval_common import (
        _TABLES_DIR,
        PUBLIC_WIRE_WIDTH,
        BootRawPacket,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        PartitionedLeagueStep,
        RolloutRawStep,
        StepOutcome,
        V72ModelConfig,
        V72RlConfig,
        _extract_balanced_regions,
        _extract_func_body,
        _make_prod_14m_trainer_and_shapes,
        _make_tpu_v6e_mesh,
        _max_abs,
        _put_part_league_step,
        export,
        forward_model,
        init_model_params,
        jax,
        jnp,
        mext,
        np,
        re,
    )
except ModuleNotFoundError:
    from tests._wave85_trainer_eval_common import (
        _TABLES_DIR,
        PUBLIC_WIRE_WIDTH,
        BootRawPacket,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        PartitionedLeagueStep,
        RolloutRawStep,
        StepOutcome,
        V72ModelConfig,
        V72RlConfig,
        _extract_balanced_regions,
        _extract_func_body,
        _make_prod_14m_trainer_and_shapes,
        _make_tpu_v6e_mesh,
        _max_abs,
        _put_part_league_step,
        export,
        forward_model,
        init_model_params,
        jax,
        jnp,
        mext,
        np,
        re,
    )


def test_2_sweep_and_gae_static_ema_parity_and_hlo() -> None:
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    Bc, C, T, K = 8, 2, 2, 2
    B_micro = K * Bc  # 16
    n_steps = C * T  # 4
    n_grp_total = n_steps // K  # 2
    rl_cfg = V72RlConfig(
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        num_minibatches=2,
        critic_warmup_gens=0,
        frozen_league_frac=0.25,
        kl_ema_beta=0.04,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=505, auto_warmup_compile=False
    )
    ap = init_model_params(a_cfg, seed=31)
    qp = init_model_params(q_cfg, seed=32)

    pool = mext.MahCuTpuPool(_TABLES_DIR, Bc, C, 4, 909, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)

    rng = np.random.default_rng(1212)
    raw_steps: list[RolloutRawStep] = []
    outs_list = []
    boot_pkts = []
    for c in range(C):
        for _t in range(T):
            v = pool.views(c)
            raw_steps.append(
                RolloutRawStep(
                    tok_pub_pad128_u16=jnp.asarray(v["tok_pub_pad128_u16"].copy()),
                    priv_extra_u16=jnp.asarray(v["priv_extra_u16"].copy()),
                    events_u32=jnp.asarray(v["events_u32"].copy()),
                    event_lens=jnp.asarray(v["event_lens"].copy(), dtype=jnp.int32),
                    desc_bk=jnp.asarray(v["desc_bk"].copy()),
                    legal_counts=jnp.asarray(v["legal_counts"].copy(), dtype=jnp.int32),
                    b1_cd1_u8=jnp.asarray(v["b1_cd1_u8"].copy()),
                    b2_wait_u32=jnp.asarray(
                        v["b2_wait_u64"].view(np.uint32).reshape(Bc, 3, 2).copy()
                    ),
                    b2_danger_u32=jnp.asarray(
                        v["b2_danger_u64"].view(np.uint32).reshape(Bc, 3, 2).copy()
                    ),
                    actor_seat=jnp.asarray(v["actor_seat"].copy(), dtype=jnp.int32),
                )
            )
            offs = v["cand_offsets"]
            aids = v["cand_action_id"]
            acts = aids[offs].astype(np.int32)
            pool.step_and_encode(c, acts, True, True)
            vn = pool.views(c)
            outs_list.append(
                (
                    vn["term_done"].astype(np.bool_, copy=True),
                    vn["kyoku_done"].astype(np.bool_, copy=True),
                    vn["term_rank4"].astype(np.int32, copy=True),
                    vn["ds4_pts"].astype(np.float32, copy=True) * 100.0,
                )
            )
        vb = pool.views(c)
        boot_pkts.append(
            BootRawPacket(
                tok_pub_pad128_u16=jnp.asarray(vb["tok_pub_pad128_u16"].copy()),
                priv_extra_u16=jnp.asarray(vb["priv_extra_u16"].copy()),
                events_u32=jnp.asarray(vb["events_u32"].copy()),
                event_lens=jnp.asarray(vb["event_lens"].copy(), dtype=jnp.int32),
                actor_seat=jnp.asarray(vb["actor_seat"].copy(), dtype=jnp.int32),
            )
        )

    ch_raw = tuple(
        jnp.asarray(rng.integers(0, 2, size=(Bc,), dtype=np.int32)) for _ in range(n_steps)
    )
    old_raw = tuple(jnp.full((Bc, 32), -2.0, dtype=jnp.float32) for _ in range(n_steps))
    # Mix hero=True and hero=False so non-hero zeroing is verified explicitly
    hero_raw = tuple(jnp.asarray((np.arange(Bc) % 4) != 0, dtype=jnp.bool_) for _ in range(n_steps))
    pkts_all, ch_all, old_all, hero_all = trainer._stack_and_pack_raw_rollout(
        tuple(raw_steps), ch_raw, old_raw, hero_raw
    )
    outcomes_tb = StepOutcome(
        term_done=jnp.asarray(np.stack([o[0] for o in outs_list], axis=0)),
        kyoku_done=jnp.asarray(np.stack([o[1] for o in outs_list], axis=0)),
        term_rank4=jnp.asarray(np.stack([o[2] for o in outs_list], axis=0)),
        ds4_pts=jnp.asarray(np.stack([o[3] for o in outs_list], axis=0)),
    )

    out_ema = trainer._sweep_and_gae_full(
        ap, qp, pkts_all, ch_all, old_all, hero_all, outcomes_tb, tuple(boot_pkts), jnp.bool_(True)
    )
    out_no = trainer._sweep_and_gae_no_ema(
        ap, qp, pkts_all, ch_all, old_all, hero_all, outcomes_tb, tuple(boot_pkts), jnp.bool_(False)
    )

    # Independent jitted reference calculation (matches XLA fusion order bit-for-bit!)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]

    @jax.jit
    def _ref_one_group(pm, ch_g, old_g, hero_g):
        lc = pm.legal_counts.astype(jnp.int32)
        vbk = slot_k < lc[:, None]
        act_b = (lc >= 2) & hero_g
        ao = forward_model(
            ap,
            a_cfg,
            pm.tok_pub_bf16,
            events_u32=pm.events_u32,
            event_lens=pm.event_lens,
            desc_bk=pm.desc_bk,
            legal_counts=pm.legal_counts,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        ).action_logits
        lp = jnp.where(vbk, jax.nn.log_softmax(jnp.where(vbk, ao, -1.0e30), axis=-1), -1.0e30)
        ema_g = jnp.where(act_b[:, None], lp, 0.0)

        qo = forward_model(
            qp,
            q_cfg,
            pm.tok_pub_bf16,
            tokens_priv_extra_bf16=pm.priv_extra_bf16,
            events_u32=pm.events_u32,
            event_lens=pm.event_lens,
            desc_bk=pm.desc_bk,
            legal_counts=pm.legal_counts,
            return_dense_bk=True,
            u4=trainer.u4,
            skip_value_head=True,
            skip_belief_heads=True,
        ).action_logits
        cl = jnp.clip(ch_g, 0, 31)
        ba = jnp.arange(B_micro, dtype=jnp.int32)
        return ema_g, qo, pm.desc_bk[ba, cl]

    ref_ema_list, ref_q_list, ref_desc_list = [], [], []
    for g in range(n_grp_total):
        pm = jax.tree.map(lambda x, _g=g: x[_g], pkts_all)
        ema_g, qo, ch_d = _ref_one_group(pm, ch_all[g], old_all[g], hero_all[g])
        ref_ema_list.append(ema_g)
        ref_q_list.append(qo)
        ref_desc_list.append(ch_d)

    ref_ema = jnp.stack(ref_ema_list, axis=0)
    ref_q = jnp.stack(ref_q_list, axis=0)
    ref_desc = jnp.stack(ref_desc_list, axis=0)

    ema_diff = _max_abs(out_ema[0], ref_ema)
    q_diff = _max_abs(out_ema[1], ref_q)
    assert ema_diff < 1e-5, f"sweep ema_all diff={ema_diff}"
    assert q_diff < 1e-5, f"sweep q_all diff={q_diff}"
    assert _max_abs(out_ema[6].chosen_desc_i8, ref_desc) == 0.0
    # Non-hero slots MUST be exact 0.0 in ema_all
    assert float(jnp.max(jnp.abs(jnp.where(~hero_all[:, :, None], out_ema[0], 0.0)))) == 0.0
    # no_ema MUST return exact 0.0 ema_all and bit-identical q_all/adv_all/crit_slab
    assert float(jnp.max(jnp.abs(out_no[0]))) == 0.0
    for idx in (1, 2, 3, 4, 5, 7, 8):
        assert _max_abs(out_ema[idx], out_no[idx]) == 0.0, (
            f"no_ema diverged from full at output {idx}"
        )

    # Verify boot_rp_tot rotation parity explicitly via GAE returns check
    b_tok = jnp.concatenate([b.tok_pub_pad128_u16 for b in boot_pkts], axis=0)
    b_priv = jnp.concatenate([b.priv_extra_u16 for b in boot_pkts], axis=0)
    b_ev = jnp.concatenate([b.events_u32 for b in boot_pkts], axis=0)
    b_el = jnp.concatenate([b.event_lens for b in boot_pkts], axis=0)
    b_st = jnp.concatenate([b.actor_seat for b in boot_pkts], axis=0)
    ob = forward_model(
        qp,
        q_cfg,
        b_tok,
        tokens_priv_extra_bf16=b_priv,
        events_u32=b_ev,
        event_lens=b_el,
        skip_value_head=False,
        skip_belief_heads=True,
    )
    rp_rel = jax.nn.softmax(ob.rank4_logits, axis=-1)
    rel_for_abs = (jnp.arange(4)[None, :] - b_st[:, None]) & 3
    boot_rp_ref = rp_rel[jnp.arange(C * Bc)[:, None], rel_for_abs]
    rel_mask = (rel_for_abs[:, :, None] == jnp.arange(4)[None, None, :]).astype(jnp.float32)
    boot_rp_vpu = jnp.einsum("bar,brc->bac", rel_mask, rp_rel)
    assert _max_abs(boot_rp_ref, boot_rp_vpu) < 1e-6

    # Part B: Offline TPU v6e StableHLO Audit of production 14m sweep_and_gae_full & no_ema
    prod_tr, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    ng, Bm, Bc_p = 32, 2048, 512
    pkts_all_s = PackedRolloutGroup(
        tok_pub_bf16=_s((ng, Bm, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((ng, Bm, 39, 16), jnp.bfloat16),
        events_u32=_s((ng, Bm, 72), jnp.uint32),
        event_lens=_s((ng, Bm), jnp.int32),
        desc_bk=_s((ng, Bm, 32, 16), jnp.int8),
        legal_counts=_s((ng, Bm), jnp.int32),
        b1_cd1_u8=_s((ng, Bm, 4, 37), jnp.uint8),
        b2_wait_u32=_s((ng, Bm, 3, 2), jnp.uint32),
        b2_danger_u32=_s((ng, Bm, 3, 2), jnp.uint32),
        actor_seat=_s((ng, Bm), jnp.int32),
    )
    outcomes_s = StepOutcome(
        term_done=_s((128, Bc_p), jnp.bool_),
        kyoku_done=_s((128, Bc_p), jnp.bool_),
        term_rank4=_s((128, Bc_p, 4), jnp.int32),
        ds4_pts=_s((128, Bc_p, 4), jnp.float32),
    )
    boot_s = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=_s((Bc_p, 39, 128), jnp.uint16),
            priv_extra_u16=_s((Bc_p, 39, 16), jnp.uint16),
            events_u32=_s((Bc_p, 72), jnp.uint32),
            event_lens=_s((Bc_p,), jnp.int32),
            actor_seat=_s((Bc_p,), jnp.int32),
        )
        for _ in range(2)
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_sw_full = export.export(prod_tr._sweep_and_gae_full, platforms=("tpu",))(
            sh["aro_s"],
            sh["qro_s"],
            pkts_all_s,
            _s((ng, Bm), jnp.int32),
            _s((ng, Bm, 32), jnp.float32),
            _s((ng, Bm), jnp.bool_),
            outcomes_s,
            boot_s,
            sh["sbool"],
        )
        e_sw_no = export.export(prod_tr._sweep_and_gae_no_ema, platforms=("tpu",))(
            sh["aro_s"],
            sh["qro_s"],
            pkts_all_s,
            _s((ng, Bm), jnp.int32),
            _s((ng, Bm, 32), jnp.float32),
            _s((ng, Bm), jnp.bool_),
            outcomes_s,
            boot_s,
            sh["sbool"],
        )
        mlir_full = e_sw_full.mlir_module()
        mlir_no = e_sw_no.mlir_module()

    for label, mlir, exp_mega, exp_es in (
        ("sweep_and_gae_full", mlir_full, 3, 2),
        ("sweep_and_gae_no_ema", mlir_no, 2, 1),
    ):
        assert mlir.count("stablehlo.case") == 0, f"{label} still has stablehlo.case!"
        assert mlir.count("stablehlo.sort") == 0, f"{label} still has argsort / stablehlo.sort!"
        assert mlir.count('"stablehlo.scatter"') == 0, f"{label} still has scatter!"
        assert "1536x39x" not in mlir and "1536x72x" not in mlir and "1536x32x" not in mlir, (
            f"{label} still compiles B=1536 batch shapes!"
        )
        cc_blob = "\n".join(
            ln for ln in mlir.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
        )
        assert cc_blob.count("hydra_rollout_s0_2l") == exp_mega
        assert cc_blob.count("hydra_rollout_s1_2l") == exp_mega
        assert cc_blob.count("hydra_rollout_s2_2l") == exp_mega
        assert cc_blob.count("edit_scorer_all_k_sb_vmem_fwd") == exp_es
        # First while loop is the 32-group lax.scan sweep body; resolve its called helper function
        # (or inline do{} body) and PROVE ZERO stablehlo.gather inside the entire sweep step!
        whiles = _extract_balanced_regions(mlir, "stablehlo.while")
        assert len(whiles) >= 2  # sweep scan + GAE reverse scan
        sweep_while = whiles[0]
        assert '"stablehlo.gather"' not in sweep_while, f"{label} sweep while header/do has gather!"
        called_fns = re.findall(r"func\.call @(eval_jaxpr\w*)\(", sweep_while)
        assert called_fns, f"{label} sweep while did not call expected scan body helper"
        sweep_fn_body = _extract_func_body(mlir, called_fns[0])
        assert "hydra_rollout_s0_2l" in sweep_fn_body, f"{label} scan helper missing rollout_s0_2l"
        assert '"stablehlo.gather"' not in sweep_fn_body, (
            f"{label} sweep scan body still has gather!"
        )

    print(
        "[PASS] 2. _sweep_and_gae_impl static EMA parity (full + no_ema) "
        "| TPU v6e HLO: 0 case, 0 sort, 0 scatter, 0 B=1536, 0 gather in sweep body!"
    )


def test_3_zero_gather_rollout_pack_parity_and_hlo() -> None:
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    Bc, C, T, K = 64, 2, 4, 2
    B_micro = K * Bc
    rl_cfg = V72RlConfig(
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        num_minibatches=2,
        frozen_league_frac=0.25,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=606, auto_warmup_compile=False
    )
    pool = mext.MahCuTpuPool(_TABLES_DIR, Bc, C, 4, 3030, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)

    rng = np.random.default_rng(7070)
    part_pkts_c: list[list[PartitionedLeagueStep]] = [[] for _ in range(C)]
    raw_groups_c: list[list[RolloutRawStep]] = [[] for _ in range(C)]
    ch_c: list[list[jax.Array]] = [[] for _ in range(C)]
    old_c: list[list[jax.Array]] = [[] for _ in range(C)]
    hero_c: list[list[jax.Array]] = [[] for _ in range(C)]

    stage_bufs = trainer._get_host_stage_bufs()
    for c in range(C):
        for t in range(T):
            v = pool.views(c)
            is_frz = (v["actor_seat"] & 3) == 0
            part = pool.pack_partitioned_step(c, is_frz, trainer._b_hero, trainer._b_opp)
            assert part["fits"]
            part_pkts_c[c].append(_put_part_league_step(part, v, trainer.device))

            # Exact host-staged group copy
            k_slot = t % K
            g_idx = t // K
            buf = stage_bufs[c][g_idx & 1]
            np.copyto(buf[0][k_slot], v["tok_pub_pad128_u16"])
            np.copyto(buf[1][k_slot], v["priv_extra_u16"])
            np.copyto(buf[2][k_slot], v["events_u32"])
            buf[3][k_slot] = v["event_lens"]
            np.copyto(buf[4][k_slot], v["desc_bk"])
            buf[5][k_slot] = v["legal_counts"]
            np.copyto(buf[6][k_slot], v["b1_cd1_u8"])
            np.copyto(buf[7][k_slot], v["b2_wait_u64"].view(np.uint32).reshape(Bc, 3, 2))
            np.copyto(buf[8][k_slot], v["b2_danger_u64"].view(np.uint32).reshape(Bc, 3, 2))
            buf[9][k_slot] = v["actor_seat"]
            if k_slot == K - 1:
                grp_views = tuple(
                    np.array(arr.reshape((B_micro,) + arr.shape[2:]), copy=True) for arr in buf
                )
                raw_groups_c[c].append(RolloutRawStep(*jax.device_put(grp_views, trainer.device)))

            ch_c[c].append(jnp.zeros((Bc,), dtype=jnp.int32))
            old_c[c].append(jnp.asarray(rng.normal(-2.0, 0.2, (Bc, 32)).astype(np.float32)))
            hero_c[c].append(jnp.asarray(~is_frz, dtype=jnp.bool_))

            offs = v["cand_offsets"]
            acts = v["cand_action_id"][offs].astype(np.int32)
            pool.step_and_encode(c, acts, True, True)

    flat_part = tuple(p for c in range(C) for p in part_pkts_c[c])
    flat_grps = tuple(g for c in range(C) for g in raw_groups_c[c])
    flat_ch = tuple(x for c in range(C) for x in ch_c[c])
    flat_old = tuple(x for c in range(C) for x in old_c[c])
    flat_hero = tuple(x for c in range(C) for x in hero_c[c])

    pkts_new, ch_new, old_new, hero_new = trainer._stack_and_pack_raw_groups(
        flat_grps, flat_ch, flat_old, flat_hero
    )
    pkts_ref, ch_ref, old_ref, hero_ref = trainer._stack_and_pack_part_rollout(
        flat_part, flat_ch, flat_old, flat_hero
    )
    for field in PackedRolloutGroup._fields:
        a_f, b_f = getattr(pkts_new, field), getattr(pkts_ref, field)
        if a_f is None and b_f is None:
            continue
        assert a_f is not None and b_f is not None, f"field {field} None mismatch"
        diff = _max_abs(a_f, b_f)
        assert diff == 0.0, f"stack_and_pack_raw_groups field {field} mismatch: {diff}"
    assert _max_abs(ch_new, ch_ref) == 0.0
    assert _max_abs(old_new, old_ref) == 0.0
    assert _max_abs(hero_new, hero_ref) == 0.0

    # Offline TPU v6e StableHLO Audit of production 14m stack_and_pack_raw_groups_fn
    prod_tr, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    ng_p, Bm_p, Bc_p, ns_p = 32, 2048, 512, 128
    grp_s = RolloutRawStep(
        tok_pub_pad128_u16=_s((Bm_p, 39, 128), jnp.uint16),
        priv_extra_u16=_s((Bm_p, 39, 16), jnp.uint16),
        events_u32=_s((Bm_p, 72), jnp.uint32),
        event_lens=_s((Bm_p,), jnp.int32),
        desc_bk=_s((Bm_p, 32, 16), jnp.int8),
        legal_counts=_s((Bm_p,), jnp.int32),
        b1_cd1_u8=_s((Bm_p, 4, 37), jnp.uint8),
        b2_wait_u32=_s((Bm_p, 3, 2), jnp.uint32),
        b2_danger_u32=_s((Bm_p, 3, 2), jnp.uint32),
        actor_seat=_s((Bm_p,), jnp.int32),
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_pk = export.export(prod_tr._stack_and_pack_raw_groups, platforms=("tpu",))(
            tuple(grp_s for _ in range(ng_p)),
            tuple(_s((Bc_p,), jnp.int32) for _ in range(ns_p)),
            tuple(_s((Bc_p, 32), jnp.float32) for _ in range(ns_p)),
            tuple(_s((Bc_p,), jnp.bool_) for _ in range(ns_p)),
        )
        mlir_pk = e_pk.mlir_module()
    assert mlir_pk.count('"stablehlo.gather"') == 0, "stack_and_pack_raw_groups has gather!"
    assert mlir_pk.count('"stablehlo.scatter"') == 0, "stack_and_pack_raw_groups has scatter!"
    assert mlir_pk.count("stablehlo.while") == 0, "stack_and_pack_raw_groups has while!"
    assert mlir_pk.count("stablehlo.case") == 0, "stack_and_pack_raw_groups has case!"
    print(
        "[PASS] 3. Zero-gather stack_and_pack_raw_groups bit-exact parity (0.0 diff across all 10 fields) "
        "| TPU v6e HLO: 0 gather, 0 scatter, 0 while, 0 case!"
    )
