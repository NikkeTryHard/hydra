from __future__ import annotations

try:
    from _wave57_sol_parity_common import (
        Hydra3TpuTrainer,
        TerminalVerifiedRing,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _fast_cfgs,
        _Legacy2BarrierProxy,
        _prep_south4_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
    )
except ModuleNotFoundError:
    from tests._wave57_sol_parity_common import (
        Hydra3TpuTrainer,
        TerminalVerifiedRing,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _fast_cfgs,
        _Legacy2BarrierProxy,
        _prep_south4_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
    )


def test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity() -> None:
    """Verify Wave-57A TvHostRingBridge (-1 grow retry, wrap, u4) + 1-barrier E2E 0.00e+00 parity."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    wire_v = 7
    u4_def = np.array([1.0, 0.25, -0.35, -0.90], dtype=np.float32)

    # Part 1: Direct TerminalVerifiedRing TvHostRingBridge vs bridge-disabled legacy (single + u4)
    for mu_mode in (False, True):
        pool_tv = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5770 + int(mu_mode),
            wire_version=wire_v,
        )
        _prep_south4_pool(
            pool_tv,
            num_cohorts=C,
            batch_per_cohort=Bc,
            seed_base=57700 + int(mu_mode) * 997,
            warmup_steps=46,
        )
        r_bridge = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5771,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=True,
        )
        r_legacy = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5771,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=False,
        )
        assert r_bridge._cpp_bridge is not None and r_bridge._cpp_bridge.is_rings_bound
        assert r_legacy._cpp_bridge is None

        # Force atomic -1 free-slot exhaustion -> _grow_pool -> rebind -> retry on tick 0!
        init_pool_cap = r_bridge._pool_cap
        r_bridge._free_top = 2
        r_legacy._free_top = 2

        mu_rng = np.random.default_rng(5772)
        mu_table = np.array(
            [
                [1.0, 0.25, -0.35, -0.90],
                [0.9, 0.40, -0.10, -1.20],
                [1.5, 0.00, -0.50, -1.00],
                [0.6, 0.30, 0.10, -1.00],
            ],
            dtype=np.float32,
        )
        prof_by_c = [mu_rng.integers(0, 4, size=(Bc, 4), dtype=np.int32) for _ in range(C)]
        bc_ar = np.arange(Bc, dtype=np.int32)
        hero_rng = np.random.default_rng(5773)

        for t_i in range(32):
            for c_i in range(C):
                v = pool_tv.views(c_i)
                lc = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
                ch = ((bc_ar + t_i * 3 + c_i) % lc).astype(np.int32)
                hmask = hero_rng.random(Bc) < 0.80
                prof_arg = prof_by_c[c_i] if mu_mode else None
                tab_arg = mu_table if mu_mode else None
                n_b = r_bridge.capture_uniform_cpp_into(
                    pool_tv,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                n_l = r_legacy.capture_uniform_cpp_into(
                    pool_tv,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                assert n_b == n_l, f"mu={mu_mode} t={t_i} c={c_i}: n_sel {n_b} != {n_l}"
                act = np.asarray(v["cand_action_id_bk"][bc_ar, ch], dtype=np.int32)
                pool_tv.step_and_encode(c_i, act, True, True, skip_compact=True)
                vn = pool_tv.views(c_i)
                td = np.asarray(vn["term_done"], dtype=np.bool_)
                if bool(np.any(td)):
                    rk4 = np.asarray(vn["term_rank4"], dtype=np.int32)
                    c_b = r_bridge.commit_terminals(c_i, td, rk4)
                    c_l = r_legacy.commit_terminals(c_i, td, rk4)
                    assert c_b == c_l, f"mu={mu_mode} t={t_i} c={c_i}: commit {c_b} != {c_l}"

        # Flush remaining pending lanes with synthetic wrap-around ranks so both v_* and u_* wrap!
        synth_rk4 = np.tile(np.array([[2, 0, 3, 1]], dtype=np.int32), (Bc, 1))
        all_td = np.ones((Bc,), dtype=np.bool_)
        for c_i in range(C):
            assert r_bridge.commit_terminals(c_i, all_td, synth_rk4) == r_legacy.commit_terminals(
                c_i, all_td, synth_rk4
            )
        assert r_bridge._pool_cap > init_pool_cap, "Expected -1 free-slot grow+rebind retry!"
        assert r_bridge.v_committed_total > r_bridge.cap, (
            f"Expected train v_* wrap-around (committed={r_bridge.v_committed_total}, "
            f"cap={r_bridge.cap})"
        )
        assert r_bridge.u_committed_total > r_bridge.unif_cap, (
            f"Expected calib u_* wrap-around (committed={r_bridge.u_committed_total}, "
            f"unif_cap={r_bridge.unif_cap})"
        )
        _assert_tv_rings_bit_exact(r_bridge, r_legacy, tag=f"tv_bridge_mu={mu_mode}")

    # Part 2: Full E2E Hydra3TpuTrainer.run_generation 1-barrier + TvHostRingBridge vs 2-barrier
    # across both crn_group=1 and crn_group=4 with real South-4 term_done > 0 resets!
    dev = jax.devices()[0]
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)
    ap = init_model_params(a_cfg, seed=5781)
    qp = init_model_params(q_cfg, seed=5782)
    opp0 = init_model_params(a_cfg, seed=5783)

    for crn_g in (1, 4):
        T = 16
        K = 8  # resolves to K_stage=4 for pipelined sweep (C=2, Bc=128)
        rl_cfg = V72RlConfig(
            gens=1,
            batch_per_cohort=Bc,
            num_cohorts=C,
            horizon=T,
            ppo_epochs=1,
            critic_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=False,
            opt_mode="adamw",
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_ema_beta=0.04,
            b1_weight=0.0,
            b2_weight=0.0,
            skip_actor_value_head=True,
            crn_group=crn_g,
            tv_critic_slots=4,
            tv_critic_cap=512,
            tv_batch_size=32,
            tv_min_fill=32,
            tv_critic_weight=1.0,
            tv_critic_passes=1,
            tv_uniform_train=True,
            tv_c_train=0.40,
            tv_p_calib=0.40,
            fork_max_count=0,
            critic_replay_gens=0,
            league_table_mix=(0.60, 0.25, 0.05, 0.10),
        )
        st_f = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5784 + crn_g, device=dev, use_muon=False, opt_mode="adamw"
        )
        st_l = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5784 + crn_g, device=dev, use_muon=False, opt_mode="adamw"
        )
        tr_f = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5785, auto_warmup_compile=False
        )
        tr_l = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5785, auto_warmup_compile=False
        )
        try:
            assert tr_f._tv_ring is not None and tr_l._tv_ring is not None
            assert tr_f._tv_ring._cpp_bridge is not None
            tr_l._tv_ring._cpp_bridge = None

            pool_f = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5786 + crn_g,
                wire_version=wire_v,
                crn_group=crn_g,
            )
            pool_l_inner = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5786 + crn_g,
                wire_version=wire_v,
                crn_group=crn_g,
            )
            _prep_south4_pool(
                pool_f,
                num_cohorts=C,
                batch_per_cohort=Bc,
                seed_base=57800 + crn_g * 997,
                warmup_steps=72,
            )
            _prep_south4_pool(
                pool_l_inner,
                num_cohorts=C,
                batch_per_cohort=Bc,
                seed_base=57800 + crn_g * 997,
                warmup_steps=72,
            )
            pool_l = _Legacy2BarrierProxy(pool_l_inner)

            st_out_f, m_f = tr_f.run_generation(st_f, pool_f, gen=1, league_opp=opp0)
            st_out_l, m_l = tr_l.run_generation(st_l, pool_l, gen=1, league_opp=opp0)

            assert tr_f._last_gen_used_1barrier_step_pack is True
            assert tr_l._last_gen_used_1barrier_step_pack is False
            assert m_f["nonfinite"] == 0.0 and m_l["nonfinite"] == 0.0
            assert m_f["hanchans_done"] > 0.0, (
                f"[crn={crn_g}] Expected South-4 term_done > 0 resets during T={T}!"
            )
            assert m_f["hanchans_done"] == m_l["hanchans_done"]
            assert m_f["tv_verified_gen"] > 0.0
            assert m_f["tv_verified_gen"] == m_l["tv_verified_gen"]
            assert m_f["ev_trunc_rate"] == m_l["ev_trunc_rate"], (
                f"[crn={crn_g}] ev_trunc_rate {m_f['ev_trunc_rate']} != {m_l['ev_trunc_rate']}"
            )
            for k_stat in (
                "hero_riichi_rate",
                "hero_call_rate",
                "hero_dama_win_share",
                "hero_dealin_per_kyoku",
            ):
                assert m_f[k_stat] == m_l[k_stat], (
                    f"[crn={crn_g}] {k_stat}: {m_f[k_stat]} != {m_l[k_stat]}"
                )

            max_a = max(
                float(jnp.max(jnp.abs(st_out_f.actor[k] - st_out_l.actor[k])))
                for k in st_out_f.actor
            )
            max_q = max(
                float(jnp.max(jnp.abs(st_out_f.privq[k] - st_out_l.privq[k])))
                for k in st_out_f.privq
            )
            assert max_a == 0.0, f"[crn={crn_g}] 1-barrier E2E actor diff={max_a}"
            assert max_q == 0.0, f"[crn={crn_g}] 1-barrier E2E privq diff={max_q}"
            _assert_tv_rings_bit_exact(tr_f._tv_ring, tr_l._tv_ring, tag=f"e2e_crn={crn_g}")

            assert tr_f._seat_hero_mask is not None and tr_l._seat_hero_mask is not None
            for c_i in range(C):
                assert np.array_equal(tr_f._seat_hero_mask[c_i], tr_l._seat_hero_mask[c_i]), (
                    f"[crn={crn_g}] cohort {c_i} post-term_done seat_hero_mask mismatch!"
                )
            print(
                f"[PASS] test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity (crn={crn_g}: "
                f"hanchans={int(m_f['hanchans_done'])}, tv_ver={int(m_f['tv_verified_gen'])}, "
                f"ev_trunc={m_f['ev_trunc_rate']:.4f}, actor_diff={max_a:.2e}, "
                f"privq_diff={max_q:.2e}, pack_ms={m_f['roll_host_pack_cpp_ms']:.2f} vs "
                f"{m_l['roll_host_pack_cpp_ms']:.2f})"
            )
        finally:
            tr_f.close()
            tr_l.close()
