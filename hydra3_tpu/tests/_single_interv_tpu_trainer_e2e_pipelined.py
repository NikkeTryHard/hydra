from __future__ import annotations

from ._h3_si_common import _REPO_ROOT, Any, jax, jnp, json, math, np


def test_trainer_e2e_single_interv_pipelined_parity_and_bounds() -> None:
    """E2E trainer test: config/CLI guards, eps=0 parity, pipelined SOL + bounds + resume."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.safetensors_io import init_model_params
    from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state
    from scripts.train_tpu_v72 import parse_args
    from tests.test_wave28_rl_perf import _MockFlatRawKPool

    # 1. V72RlConfig fail-closed guards & to_single_interv_config() scaling.
    assert V72RlConfig().to_single_interv_config() is None
    cfg_scaled = V72RlConfig(single_interv_eps=0.125).to_single_interv_config()
    assert cfg_scaled is not None
    assert math.isclose(cfg_scaled.eps, 0.125, abs_tol=1.0e-12)
    assert cfg_scaled.eps_cats == (0.040, 0.040, 0.0325, 0.0125)
    cfg_explicit = V72RlConfig(
        single_interv_eps=0.20,
        single_interv_eps_cats=(0.05, 0.05, 0.05, 0.05),
    ).to_single_interv_config()
    assert cfg_explicit is not None and cfg_explicit.eps_cats == (0.05, 0.05, 0.05, 0.05)

    for bad_kw in (
        {"single_interv_eps": 0.25, "q_beh_commit_floor": 0.025},
        {"single_interv_eps": -0.01},
        {"single_interv_eps": 0.99},
        {"rb_gate_kappa": 0.25, "single_interv_eps": 0.0, "kl_ema_forward": False},
        {"rb_gate_kappa": 0.25, "single_interv_eps": 0.25, "kl_ema_forward": True},
    ):
        raised = False
        try:
            V72RlConfig(**bad_kw)  # type: ignore[arg-type]
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for V72RlConfig({bad_kw})"

    # CLI flags smoke + fail-closed check (including --retro-event-residual bonus add-on).
    cli_base = ["--tables-dir", "mahcu/assets", "--out-dir", "tmp_si_test"]
    parsed_ok = parse_args(
        cli_base
        + [
            "--single-interv-eps",
            "0.25",
            "--no-kl-ema-forward",
            "--rb-gate-kappa",
            "0.25",
            "--rb-gate-c-scale",
            "0.25",
            "--rb-gate-delta-z-max",
            "0.25",
            "--single-interv-push-late-only",
            "--no-single-interv-require-dama-yaku",
            "--retro-event-residual",
        ]
    )
    assert float(parsed_ok.single_interv_eps) == 0.25
    assert float(parsed_ok.rb_gate_kappa) == 0.25
    assert bool(parsed_ok.single_interv_push_late_only) is True
    assert bool(parsed_ok.single_interv_require_dama_yaku) is False
    assert bool(parsed_ok.retro_event_residual) is True
    for bad_cli in (
        ["--single-interv-eps", "0.25", "--q-beh-commit-floor", "0.025"],
        ["--rb-gate-kappa", "0.25", "--no-kl-ema-forward"],
        ["--single-interv-eps", "0.25", "--rb-gate-kappa", "0.25", "--kl-ema-forward"],
    ):
        raised_cli = False
        try:
            parse_args(cli_base + bad_cli)
        except ValueError:
            raised_cli = True
        assert raised_cli, f"Expected ValueError for parse_args({bad_cli})"

    class _GatedFlatRawKPool(_MockFlatRawKPool):
        """Mock flat raw-K pool injecting all 4 semantic gate categories + periodic hanchans."""

        def _populate_cohort_obs(self, c: int, tick: int) -> None:
            super()._populate_cohort_obs(c, tick)
            v = self._views[c]
            bc = self.batch_per_cohort
            bf16_one = np.uint16(0x3F80)  # bfloat16(1.0)
            bf16_half = np.uint16(0x3F00)  # bfloat16(0.5)
            v["legal_counts"][:] = 4
            v["desc_bk"].fill(-1)
            v["cand_action_id_bk"].fill(0)
            for b in range(bc):
                mode = (b + tick + c) % 4
                if mode == 0:
                    # Cat 0: Riichi vs matched Dama on face 5 with dama_yaku=1.0
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 5, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 3, 5, 0, 0, 1]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 1, 10, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 1, 12, 0, 0, 0]
                    v["tok_pub_pad128_u16"][b, 5, 112] = bf16_one
                elif mode == 1:
                    # Cat 1: Call (CHI/PON) vs Pass
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 0, -1, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 4, 6, 0, 0, 0]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 5, 6, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 6, 6, 0, 0, 0]
                elif mode == 2:
                    # Cat 2: Push vs Retreat under opp 1 riichi + opp 2 2-meld threat
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 1, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 1, 8, 0, 0, 0]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 1, 15, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 2, 16, 0, 1, 0]
                    v["tok_pub_pad128_u16"][b, 35, 26] = bf16_one
                    v["tok_pub_pad128_u16"][b, 36, 33] = bf16_half
                    v["tok_pub_pad128_u16"][b, 1, 28] = bf16_one
                    v["tok_pub_pad128_u16"][b, 1, 34] = bf16_one
                    v["tok_pub_pad128_u16"][b, 8, 22] = bf16_one
                    v["tok_pub_pad128_u16"][b, 8, 28] = np.uint16(0)
                    v["tok_pub_pad128_u16"][b, 8, 34] = np.uint16(0)
                else:
                    # Cat 3: Kan vs Decline
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 11, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 2, 13, 0, 1, 0]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 7, 14, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 8, 17, 0, 0, 0]
                v["cand_action_id_bk"][b, :4] = [0, 1, 2, 3]

    def _make_pool(
        num_cohorts: int,
        batch_per_cohort: int,
        seed: int,
        *,
        wire_version: int = 7,
    ) -> Any:
        try:
            import _mahcu_tpu_ext as mext

            assets_dir = _REPO_ROOT / "mahcu" / "assets"
            if assets_dir.is_dir():
                pool_c = mext.MahCuTpuPool(
                    str(assets_dir),
                    batch_per_cohort,
                    num_cohorts,
                    2,
                    seed,
                    0,
                    16,
                    wire_version=wire_version,
                )
                for c_r in range(num_cohorts):
                    pool_c.reset_cohort(c_r, True)
                return pool_c
        except ImportError:
            pass
        return _GatedFlatRawKPool(
            num_cohorts=num_cohorts,
            batch_per_cohort=batch_per_cohort,
            wire_version=6,
            seed=seed,
        )

    using_native_pool = False
    try:
        import _mahcu_tpu_ext as _mext_chk

        using_native_pool = hasattr(_mext_chk, "MahCuTpuPool") and (
            (_REPO_ROOT / "mahcu" / "assets").is_dir()
        )
    except ImportError:
        using_native_pool = False
    eff_wv = 7 if using_native_pool else 6

    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=eff_wv,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=eff_wv,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5411)
    qp = init_model_params(q_cfg, seed=5412)
    opp_p = init_model_params(a_cfg, seed=5413)
    opp_p1 = init_model_params(a_cfg, seed=5414)
    opp_p2 = init_model_params(a_cfg, seed=5415)

    # 2a. Exact 0.00e+00 parity when single_interv_eps=0.0 vs baseline (pipelined SOL ON!).
    Bc, C, T, K = 64, 2, 16, 4
    base_rl_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": Bc,
        "num_cohorts": C,
        "horizon": T,
        "ppo_epochs": 1,
        "critic_epochs": 1,
        "critic_warmup_gens": 0,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "kl_ema_beta": 0.04,
        "kl_ema_forward": False,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "skip_actor_value_head": True,
        "tv_critic_slots": 4,
        "tv_critic_cap": 256,
        "tv_batch_size": 64,
        "tv_min_fill": 1024,
        "fork_max_count": 0,
        "critic_replay_gens": 0,
        "league_table_mix": (0.60, 0.25, 0.05, 0.10),
        "wire_version": eff_wv,
    }
    rl_off_a = V72RlConfig(**base_rl_kw)
    rl_off_b = V72RlConfig(**base_rl_kw, single_interv_eps=0.0, rb_gate_kappa=0.0)
    st_a = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5414, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_b = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5414, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_a = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off_a, pack_steps=K, device=dev, seed=5415, auto_warmup_compile=False
    )
    tr_b = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off_b, pack_steps=K, device=dev, seed=5415, auto_warmup_compile=False
    )
    try:
        p_a = _make_pool(C, Bc, seed=5416, wire_version=eff_wv)
        p_b = _make_pool(C, Bc, seed=5416, wire_version=eff_wv)
        st_a1, m_a1 = tr_a.run_generation(st_a, p_a, gen=1, league_opp=opp_p)
        st_b1, m_b1 = tr_b.run_generation(st_b, p_b, gen=1, league_opp=opp_p)
        assert tr_a._last_gen_used_pipelined_sweep and tr_b._last_gen_used_pipelined_sweep
        assert tr_a._pure_v_sweep and tr_b._pure_v_sweep
        assert m_a1["actor_stepped"] == 1.0 and m_b1["actor_stepped"] == 1.0
        for k_p in st_a1.actor:
            diff_a = float(jnp.max(jnp.abs(st_a1.actor[k_p] - st_b1.actor[k_p])))
            assert diff_a == 0.0, f"eps=0 actor drift on {k_p}: {diff_a}"
        for k_p in st_a1.privq:
            diff_q = float(jnp.max(jnp.abs(st_a1.privq[k_p] - st_b1.privq[k_p])))
            assert diff_q == 0.0, f"eps=0 privq drift on {k_p}: {diff_q}"
        assert "si_ess_frac" not in m_a1 and "si_ess_frac" not in m_b1
    finally:
        tr_a.close()
        tr_b.close()

    # 2b. Live pipelined E2E with eps=0.25, kappa=0.0 (1-opp) AND eps=0.25, kappa=0.25 (3-opp)!
    for rb_kappa, opp_kw in (
        (0.0, {"league_opp": opp_p}),
        (0.25, {"league_pool": [opp_p, opp_p1, opp_p2]}),
    ):
        rl_si = V72RlConfig(
            **base_rl_kw,
            single_interv_eps=0.25,
            rb_gate_kappa=rb_kappa,
            rb_gate_c_scale=0.25,
            rb_gate_delta_z_max=0.25,
        )
        st_si = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5420, device=dev, use_muon=False, opt_mode="adamw"
        )
        tr_si = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_si, pack_steps=K, device=dev, seed=5421, auto_warmup_compile=False
        )
        try:
            pool_si = _make_pool(C, Bc, seed=5422, wire_version=eff_wv)
            saw_elig = False
            saw_trig = False
            for g_i in (1, 2):
                st_si, m_si = tr_si.run_generation(st_si, pool_si, gen=g_i, **opp_kw)
                assert tr_si._last_gen_used_pipelined_sweep is True, (
                    f"Pipelined sweep MUST stay ON under single_interv (kappa={rb_kappa})"
                )
                assert tr_si._pure_v_sweep is True, (
                    f"_pure_v_sweep MUST stay ON under single_interv (kappa={rb_kappa})"
                )
                assert m_si["actor_stepped"] == 1.0
                assert m_si["nonfinite"] == 0.0
                assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_si.actor.values())
                assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_si.privq.values())
                assert 0.0 < m_si["si_w_traj_max"] <= (1.0 / (1.0 - 0.25)) + 1.0e-5, m_si
                assert m_si["si_ess_frac"] >= 0.75 - 1.0e-4, m_si
                if m_si["si_elig_rate"] > 0.0:
                    saw_elig = True
                if m_si["si_trig_rate"] > 0.0:
                    saw_trig = True
                if rb_kappa == 0.0:
                    assert m_si["si_rb_loss"] == 0.0
                else:
                    assert math.isfinite(m_si["si_rb_loss"])
            assert saw_elig, f"Expected eligible semantic gates in rollout (kappa={rb_kappa})"
            assert saw_trig, f"Expected at least one intervention trigger (kappa={rb_kappa})"

            # Verify 1/8 held-out TV calibration lanes remained 100% pure pi_0 (never touched!).
            assert tr_si._tv_ring is not None
            for c_i in range(C):
                ho_c = tr_si._tv_ring._heldout_mask_cohort(c_i)
                assert bool(np.any(ho_c))
                st_c = tr_si._si_state[c_i]
                assert bool(np.all(np.asarray(st_c.a_cum)[ho_c] == 0.0))
                assert bool(np.all(~np.asarray(st_c.intervened)[ho_c]))
                assert bool(np.all(np.asarray(st_c.cat_k)[ho_c] == 0))
                assert bool(np.all(np.isneginf(np.asarray(st_c.log_b_cum)[ho_c])))

            # Strict JSON export_trainer_state / restore_trainer_state bit-exact round-trip!
            exported = tr_si.export_trainer_state()
            encoded = json.dumps(exported, allow_nan=False)
            reloaded = json.loads(encoded)
            tr_res = Hydra3TpuTrainer(
                a_cfg, q_cfg, rl_si, pack_steps=K, device=dev, seed=5421, auto_warmup_compile=False
            )
            try:
                tr_res.restore_trainer_state(reloaded)
                for c_i in range(C):
                    for fld in (
                        "a_cum",
                        "log_b_cum",
                        "a_start",
                        "log_b_seg",
                        "cat_k",
                        "intervened",
                        "seg_spent_at_start",
                    ):
                        np.testing.assert_array_equal(
                            np.asarray(getattr(tr_res._si_state[c_i], fld)),
                            np.asarray(getattr(tr_si._si_state[c_i], fld)),
                        )
                    np.testing.assert_array_equal(
                        tr_res._si_pending_term_done[c_i],
                        tr_si._si_pending_term_done[c_i],
                    )
            finally:
                tr_res.close()
        finally:
            tr_si.close()

    # 2c. Non-flat small-Bc fallback (Bc=32, C=2, T=16, K=4) exercises rollout_step_league_full_w8_si.
    rl_small = V72RlConfig(
        **{**base_rl_kw, "batch_per_cohort": 32, "horizon": 16, "tv_critic_slots": 0},
        single_interv_eps=0.25,
        rb_gate_kappa=0.25,
    )
    st_sm = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5430, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_sm = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_small, pack_steps=4, device=dev, seed=5431, auto_warmup_compile=False
    )
    try:
        pool_sm = _make_pool(2, 32, seed=5432, wire_version=eff_wv)
        st_sm, m_sm = tr_sm.run_generation(st_sm, pool_sm, gen=1, league_opp=opp_p)
        assert tr_sm._pure_v_sweep is True
        assert m_sm["actor_stepped"] == 1.0
        assert m_sm["nonfinite"] == 0.0
        assert 0.0 < m_sm["si_w_traj_max"] <= (1.0 / (1.0 - 0.25)) + 1.0e-5
        assert m_sm["si_ess_frac"] >= 0.75 - 1.0e-4
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_sm.actor.values())
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_sm.privq.values())
    finally:
        tr_sm.close()
