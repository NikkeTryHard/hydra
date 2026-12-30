from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        KIND_DISCARD,
        KIND_TSUMO,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_ROW,
        Any,
        Path,
        V72ModelConfig,
        compute_purified_search_target,
        eval_search_tpu,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_stage1_privq_broadcast_fn,
        np,
        pack_eval_infer_params,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        KIND_DISCARD,
        KIND_TSUMO,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_ROW,
        Any,
        Path,
        V72ModelConfig,
        compute_purified_search_target,
        eval_search_tpu,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_stage1_privq_broadcast_fn,
        np,
        pack_eval_infer_params,
    )


def test_stage1_privq_broadcast_exact_parity_and_eval_cli() -> None:
    """Verify Stage-1 broadcast PrivQ matches full forward_model and test eval_search_tpu CLI."""
    cfg = V72ModelConfig(
        preset="tiny_s4", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    params = init_model_params(cfg, seed=11)
    inf_params = pack_eval_infer_params(params, cfg, None)
    rng = np.random.default_rng(17)
    g_roots, k_w = 2, 4
    tok_pub = rng.normal(scale=0.3, size=(g_roots, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    events = rng.integers(0, 65535, size=(g_roots, MAX_EVENTS), dtype=np.uint32)
    ev_lens = np.array([12, 5], dtype=np.int32)
    desc = np.zeros((g_roots, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc[:, :, 3] = np.arange(MAX_ACTIONS_BK, dtype=np.int8)[None, :] % 34
    lc = np.array([5, 3], dtype=np.int32)
    priv_extra = rng.normal(scale=0.3, size=(g_roots * k_w, SEQ_LEN, PRIV_EXTRA_COLS)).astype(
        np.float32
    )

    bcast_fn = make_stage1_privq_broadcast_fn(cfg, num_worlds=k_w)
    q_bcast = np.asarray(
        bcast_fn(
            inf_params,
            jnp.asarray(tok_pub, jnp.bfloat16),
            jnp.asarray(events),
            jnp.asarray(ev_lens),
            jnp.asarray(desc),
            jnp.asarray(lc),
            jnp.asarray(priv_extra, jnp.bfloat16),
        )
    )
    ref_out = forward_model(
        params,
        cfg,
        jnp.repeat(jnp.asarray(tok_pub, jnp.bfloat16), k_w, axis=0),
        tokens_priv_extra_bf16=jnp.asarray(priv_extra, jnp.bfloat16),
        events_u32=jnp.repeat(jnp.asarray(events), k_w, axis=0),
        event_lens=jnp.repeat(jnp.asarray(ev_lens), k_w, axis=0),
        desc_bk=jnp.repeat(jnp.asarray(desc), k_w, axis=0),
        legal_counts=jnp.repeat(jnp.asarray(lc), k_w, axis=0),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert ref_out.action_logits is not None
    q_ref = np.asarray(ref_out.action_logits).reshape(g_roots, k_w, MAX_ACTIONS_BK)
    assert float(np.max(np.abs(q_bcast - q_ref))) < 1.0e-5

    # Smoke-test eval_search_tpu CLI parser + DesignCSearchCoordinator + P1-25 telemetry fields!
    parsed = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--search-mode",
            "design_c_2stage",
            "--cand-ckpt",
            "__synthetic__",
            "--privq-ckpt",
            "__synthetic__",
            "--eq-ckpt",
            "__synthetic__",
            "--opp-type",
            "hydra711",
            "--games",
            "16",
            "--seed",
            "91000",
            "--k1-worlds",
            "4",
            "--k-worlds",
            "4",
            "--wave-size",
            "8",
            "--rollout-depth",
            "6",
            "--tau",
            "0.07",
            "--beta-mag",
            "0.02",
        ]
    )
    scfg = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
    assert scfg.ext_opp_type() == "v71"
    assert abs(scfg.resolved_oorasu_tau() - 0.07) < 1.0e-7
    assert abs(scfg.c_q - 0.90) < 1.0e-7
    assert abs(scfg.stage2_rollout_blend - 1.00) < 1.0e-7
    assert not scfg.allow_stage1_override

    class _MockSearchPool:
        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **_: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            wv = np.ones((gn, k_worlds), dtype=np.uint8)
            wv[0, 0] = 0  # inject 1 riichi-invalid world
            return {
                "priv_extra": np.zeros((gn * k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32),
                "world_valid": wv,
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            rollout_depth: int,
            **_: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask, rollout_depth
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 1] = 0.60  # Stage-2 strongly favors action 1
            return {"u_leaf": u}

    def _mock_actor(tok_in: np.ndarray, *_: Any) -> dict[str, np.ndarray]:
        b = int(tok_in.shape[0])
        lg = np.zeros((b, MAX_ACTIONS_BK), dtype=np.float32)
        lg[:, 0] = 3.0  # row 0 easy; row 1 close margin; row 2 Oorasu + CertBottom top-1 on slot 2
        lg[1, 0], lg[1, 1] = 0.4, 0.2
        lg[2, 2] = 5.0
        return {"action_logits": lg}

    def _mock_eq(tok_in: Any, *_: Any) -> np.ndarray:
        b = int(tok_in.shape[0])
        lg = np.zeros((b, MAX_ACTIONS_BK), dtype=np.float32)
        lg[:, 0] = 1.5
        return lg

    tok_e = np.zeros((3, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_e[2, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok_e[2, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0
    desc_e = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_e[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc_e[2, 2, DESC_COL_KIND] = KIND_TSUMO
    lc_e = np.array([4, 4, 3], dtype=np.int32)

    coord = eval_search_tpu.DesignCSearchCoordinator(
        scfg,
        actor_forward_fn=_mock_actor,
        eq_forward_fn=_mock_eq,
        stage1_privq_fn=bcast_fn,
        privq_params=inf_params,
        search_pool=_MockSearchPool(),
    )
    acts = coord.select_actions(
        tok_e,
        np.zeros((3, MAX_EVENTS), dtype=np.uint32),
        np.zeros((3,), dtype=np.int32),
        desc_e,
        lc_e,
    )
    assert acts.shape == (3,) and int(acts[0]) == 0 and int(acts[2]) != 2
    t_out = coord.telemetry.to_dict()
    for req_key in (
        "riichi_invalid_worlds",
        "agari_cert_applied",
        "bayes_ess_ratio",
        "jensen_gap",
        "hard_turn_rate",
        "tier1_resolve_rate",
        "search_override_rate",
    ):
        assert req_key in t_out, f"Missing P1-25 telemetry field {req_key}"
    assert t_out["riichi_invalid_worlds"] >= 1 and t_out["agari_cert_applied"] >= 1


def test_actor_minibatch_loss_opd_hook_parity_and_1ply_trainer() -> None:
    """Verify actor_minibatch_loss OPD blend (0-overhead when None) & 1ply end-to-end trainer."""
    from hydra3_tpu.config import V72RlConfig
    from hydra3_tpu.rl_loss import actor_minibatch_loss
    from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state

    cfg = V72ModelConfig(
        preset="tiny_opd", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    qcfg = V72ModelConfig(
        preset="tiny_opd", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    rl_off = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        opt_mode="adamw",
        opd_mode="off",
    )
    rl_on = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        opt_mode="adamw",
        opd_mode="1ply",
        allow_biased_1ply_opd=True,
        opd_lambda=0.70,
        opd_tau=0.10,
        opd_beta_eq=0.02,
        opd_c_q=0.45,
    )
    params = init_model_params(cfg, seed=21)
    rng = np.random.default_rng(23)
    b_sz = 6
    tok_pub = jnp.asarray(
        rng.normal(scale=0.2, size=(b_sz, SEQ_LEN, PUBLIC_WIRE_WIDTH)), jnp.bfloat16
    )
    events = jnp.asarray(rng.integers(0, 1024, size=(b_sz, MAX_EVENTS), dtype=np.uint32))
    ev_lens = jnp.array([4, 3, 2, 5, 1, 6], dtype=jnp.int32)
    desc = np.zeros((b_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc[:, :, 3] = np.arange(MAX_ACTIONS_BK, dtype=np.int8)[None, :] % 34
    desc_j = jnp.asarray(desc)
    lc = jnp.array([4, 5, 3, 6, 2, 4], dtype=jnp.int32)
    valid_m = np.arange(MAX_ACTIONS_BK)[None, :] < np.asarray(lc)[:, None]
    old_lp = jnp.asarray(
        np.where(valid_m, -np.log(np.asarray(lc, dtype=np.float32)[:, None]), -1.0e30),
        dtype=jnp.float32,
    )
    q_priv = jnp.asarray(
        np.where(valid_m, rng.normal(scale=0.5, size=(b_sz, MAX_ACTIONS_BK)), 0.0),
        dtype=jnp.float32,
    )
    common_kw = {
        "tokens_bf16": tok_pub,
        "events_u32": events,
        "event_lens": ev_lens,
        "desc_bk": desc_j,
        "legal_counts": lc,
        "chosen_local": jnp.zeros((b_sz,), dtype=jnp.int32),
        "old_logp": old_lp,
        "ema_logp": old_lp,
        "q_priv": q_priv,
        "adv_td": jnp.asarray(rng.normal(scale=0.2, size=(b_sz,)), dtype=jnp.float32),
        "hero_mask": jnp.ones((b_sz,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(1.0),
        "ent_scale": jnp.float32(1.0),
    }

    # 1. Zero overhead / exact bit-parity when opd_sigma_star is None
    l_off, aux_off = actor_minibatch_loss(params, cfg, rl_off, **common_kw)
    l_none, aux_none = actor_minibatch_loss(params, cfg, rl_on, **common_kw)
    assert float(jnp.abs(l_off - l_none)) == 0.0
    assert "loss_opd" not in aux_off and "loss_opd" not in aux_none

    # 2. K=1 welch_z0=0.0 purification has zero NaNs & gamma_purif == 1.0
    ones_b = jnp.ones((b_sz,), dtype=jnp.float32)
    tgt1 = compute_purified_search_target(
        old_lp,
        lc,
        q_priv[:, None, :],
        ones_b[:, None],
        ones_b,
        ones_b,
        eq_logits=old_lp,
        tau_opd=0.10,
        beta_eq=0.02,
        c_q=0.45,
        welch_z0=0.0,
    )
    assert bool(jnp.all(jnp.isfinite(tgt1.sigma_star)))
    assert bool(jnp.allclose(tgt1.gamma_purif, 1.0))

    # 3. OPD active on hard rows only (including zero-sum target fallback row 4 -> safe!)
    sigma_in = np.asarray(tgt1.sigma_star, dtype=np.float32).copy()
    sigma_in[4, :] = 0.0
    hard_m = jnp.array([True, False, True, False, True, False], dtype=jnp.bool_)
    (l_opd_tot, aux_opd), grads = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p,
            cfg,
            rl_on,
            opd_sigma_star=jnp.asarray(sigma_in),
            opd_hard_mask=hard_m,
            opd_surp_w=tgt1.w_surp,
            opd_delta_jensen=tgt1.delta_jensen,
            opd_gamma_purif=tgt1.gamma_purif,
            **common_kw,
        ),
        has_aux=True,
    )(params)
    assert bool(jnp.isfinite(l_opd_tot))
    assert float(aux_opd["loss_opd"]) >= 0.0
    assert abs(float(aux_opd["opd_hard_frac"]) - (2.0 / 6.0)) < 1.0e-5
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))

    # 4. End-to-end Hydra3TpuTrainer run_generation with opd_mode="1ply" on real MahCuTpuPool
    import math
    import os

    import _mahcu_tpu_ext as mext

    repo_root = Path(__file__).resolve().parents[2]
    tables_cand = [
        Path(os.environ["MAHCU_TABLES_DIR"]) if os.environ.get("MAHCU_TABLES_DIR") else None,
        repo_root / "mahcu" / "assets",
        Path("/home/cachybtw/dev/hydra3/mahcu/assets"),
    ]
    tables_dir = next(
        (p for p in tables_cand if p is not None and (p / "hand_cache.bin").exists()), None
    )
    assert tables_dir is not None, "hand_cache.bin not found (set MAHCU_TABLES_DIR)"
    pool = mext.MahCuTpuPool(str(tables_dir), 4, 2, 2, 777, 0, 16)
    for c in range(2):
        pool.reset_cohort(c, True)
    qparams = init_model_params(qcfg, seed=22)
    st = make_initial_train_state(params, qparams, cfg, qcfg, seed=99, use_muon=False)
    rl_blocked = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        opd_mode="1ply",
        allow_biased_1ply_opd=False,
    )
    try:
        Hydra3TpuTrainer(
            cfg,
            qcfg,
            rl_blocked,
            pack_steps=2,
            seed=99,
            auto_warmup_compile=False,
            tables_dir=str(tables_dir),
        )
        raise AssertionError("P0-07: expected ValueError for opd_mode='1ply' without opt-in")
    except ValueError:
        pass
    trainer = Hydra3TpuTrainer(
        cfg,
        qcfg,
        rl_on,
        pack_steps=2,
        seed=99,
        auto_warmup_compile=False,
        tables_dir=str(tables_dir),
    )
    try:
        st2, m = trainer.run_generation(st, pool, gen=1)
        assert float(m["nonfinite"]) == 0.0
        for mk in (
            "opd_loss",
            "opd_kl_rev",
            "opd_override_rate",
            "opd_hard_frac",
            "opd_purif_gamma",
        ):
            assert mk in m and math.isfinite(float(m[mk])), f"Missing/nonfinite {mk}={m.get(mk)}"
        assert float(m["opd_hard_frac"]) > 0.0
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(st2.actor))
    finally:
        trainer.close()

    # 5. End-to-end Hydra3TpuTrainer run_generation with opd_mode="hybrid_4ply" (real BeliefSearchPool!)
    rl_hyb = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        opt_mode="adamw",
        opd_mode="hybrid_4ply",
        opd_lambda=0.70,
        opd_k_worlds=4,
        opd_shortlist_m=2,
        opd_rollout_depth=2,
        opd_max_roots=4,
        opd_purif_z0=1.25,
    )
    trainer_h = Hydra3TpuTrainer(
        cfg,
        qcfg,
        rl_hyb,
        pack_steps=2,
        seed=101,
        auto_warmup_compile=False,
        tables_dir=str(tables_dir),
    )
    try:
        st3, mh = trainer_h.run_generation(st2, pool, gen=2)
        assert float(mh["nonfinite"]) == 0.0
        assert float(mh["opd_hard_frac"]) > 0.0
        for mk in ("opd_loss", "opd_kl_rev", "opd_jensen_gap", "opd_purif_gamma"):
            assert mk in mh and math.isfinite(float(mh[mk])), f"hybrid {mk}={mh.get(mk)}"
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(st3.actor))
    finally:
        trainer_h.close()


def test_s0c_eq_logits_fail_fast_and_stage1_ban() -> None:
    """Verify G0..G3 eq_logits=None fail-fast and raw Stage-1 standalone override ban."""
    lg = jnp.zeros((2, MAX_ACTIONS_BK), dtype=jnp.float32)
    lc = jnp.array([4, 4], dtype=jnp.int32)
    q0 = jnp.zeros((2, 8, MAX_ACTIONS_BK), dtype=jnp.float32)
    w = jnp.full((2, 8), 1.0 / 8.0, dtype=jnp.float32)
    ones = jnp.ones((2,), dtype=jnp.float32)

    # beta_eq > 0 with eq_logits=None must fail-fast by default!
    try:
        compute_purified_search_target(lg, lc, q0, w, ones, ones, beta_eq=0.02, eq_logits=None)
        raise AssertionError("Expected ValueError when beta_eq > 0 and eq_logits is None")
    except ValueError:
        pass

    # Explicit opt-in via allow_self_eq=True or beta_eq=0.0 succeeds cleanly.
    t_zero = compute_purified_search_target(lg, lc, q0, w, ones, ones, beta_eq=0.0, eq_logits=None)
    t_self = compute_purified_search_target(
        lg, lc, q0, w, ones, ones, beta_eq=0.02, eq_logits=None, allow_self_eq=True
    )
    assert bool(jnp.all(jnp.isfinite(t_zero.sigma_star)))
    assert bool(jnp.all(jnp.isfinite(t_self.sigma_star)))

    # Raw Stage-1 standalone mode must fail-fast unless allow_stage1_override=True.
    bad_s1 = eval_search_tpu.SearchEvalConfig(
        search_mode="stage1_privq",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        allow_stage1_override=False,
    )
    try:
        bad_s1.validate()
        raise AssertionError("Expected ValueError for stage1_privq without allow_stage1_override")
    except ValueError:
        pass

    # Coordinator with beta_mag > 0 and no eq_forward_fn must fail-fast unless allow_self_eq=True.
    cfg_no_eq = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        beta_mag=0.02,
        allow_self_eq=False,
    )
    try:
        eval_search_tpu.DesignCSearchCoordinator(
            cfg_no_eq, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
        )
        raise AssertionError("Expected ValueError when beta_mag > 0 without eq_forward_fn")
    except ValueError:
        pass
