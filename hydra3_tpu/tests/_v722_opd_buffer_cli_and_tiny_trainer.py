from __future__ import annotations

try:
    from _v722_opd_buffer_and_bugs_common import (
        _TPU_PKG_ROOT,
        READING_HEAD_KEYS,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _load_script_module,
        _TinyMockPool,
        _write_mock_opd_shard,
        init_model_params,
        make_initial_train_state,
        np,
        sys,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._v722_opd_buffer_and_bugs_common import (
        _TPU_PKG_ROOT,
        READING_HEAD_KEYS,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _load_script_module,
        _TinyMockPool,
        _write_mock_opd_shard,
        init_model_params,
        make_initial_train_state,
        np,
        sys,
        tempfile,
    )


def test_cli_flags_and_tiny_trainer_s2_s3_end_to_end() -> None:
    """Verify all S2/S3 CLI flags plus live CPU trainer step with ReadingTarget, TQL, q_beh, & Buf-OPD."""
    tmod = _load_script_module("train_tpu_v72_cli", _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py")
    orig_argv = list(sys.argv)
    try:
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--dr-p-gate-p0",
            "0.05",
            "--q-beh-commit-floor",
            "0.025",
            "--kl-riichi-dama-one-sided",
            "--privq-tql-attn-ent-beta",
            "0.02",
            "--privq-tql-attn-ent-target",
            "0.45",
            "--privq-tql-batch-size",
            "32",
            "--reading-target-weight",
            "0.10",
            "--pion-s1-guard-beta",
            "0.01",
            "--opd-buffer-dir",
            "/tmp/shards",
            "--opd-buffer-batch-size",
            "64",
            "--opd-buffer-override-frac",
            "0.5",
            "--opd-buffer-max-passes",
            "5.5",
            "--opd-buffer-anchor-weight",
            "0.35",
            "--opd-buffer-grad-ratio-target",
            "0.35",
            "--opd-buffer-lr-scale",
            "0.8",
        ]
        args = tmod.parse_args()
        assert abs(args.dr_p_gate_p0 - 0.05) < 1.0e-7
        assert abs(args.q_beh_commit_floor - 0.025) < 1.0e-7
        assert args.kl_riichi_dama_one_sided is True
        assert abs(args.privq_tql_attn_ent_beta - 0.02) < 1.0e-7
        assert abs(args.privq_tql_attn_ent_target - 0.45) < 1.0e-7
        assert args.privq_tql_batch_size == 32
        assert abs(args.reading_target_weight - 0.10) < 1.0e-7
        assert abs(args.pion_s1_guard_beta - 0.01) < 1.0e-7
        assert args.opd_buffer_dir == "/tmp/shards"
        assert args.opd_buffer_batch_size == 64
        assert abs(args.opd_buffer_override_frac - 0.50) < 1.0e-7
        assert abs(args.opd_buffer_max_passes - 5.5) < 1.0e-7
        assert abs(args.opd_buffer_anchor_weight - 0.35) < 1.0e-7
        assert abs(args.opd_buffer_grad_ratio_target - 0.35) < 1.0e-7
        assert abs(args.opd_buffer_lr_scale - 0.8) < 1.0e-7
    finally:
        sys.argv = orig_argv

    with tempfile.TemporaryDirectory(prefix="hydra3_s23_e2e_") as td:
        sdir = Path(td)
        _write_mock_opd_shard(sdir, 0, n_rows=32, n_override=16, seed=77)
        actor_cfg = V72ModelConfig(
            preset="tiny_s23", width=64, depth=3, heads=1, ff_dim=128, is_priv_qcritic=False
        )
        privq_cfg = V72ModelConfig(
            preset="tiny_s23", width=64, depth=3, heads=1, ff_dim=128, is_priv_qcritic=True
        )
        rl_cfg = V72RlConfig(
            gens=2,
            batch_per_cohort=4,
            num_cohorts=1,
            horizon=4,
            ppo_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            lr_warmup_gens=1,
            use_muon=False,
            opt_mode="adamw",
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            dr_p_gate_p0=0.05,
            q_beh_commit_floor=0.025,
            kl_riichi_dama_beta=2.0e-4,
            kl_riichi_dama_one_sided=True,
            reading_target_weight=0.10,
            privq_tql_attn_ent_beta=0.05,
            privq_tql_attn_ent_target=0.45,
            privq_tql_batch_size=4,
            opd_buffer_dir=str(sdir),
            opd_buffer_batch_size=8,
            opd_buffer_override_frac=0.50,
            opd_buffer_max_passes=5.5,
            opd_buffer_grad_ratio_target=0.35,
            opd_buffer_lr_scale=1.0,
        )
        # Initialize 115-key actor (WITHOUT reading.*) to prove automatic zero-init upgrade!
        ap = init_model_params(actor_cfg, seed=11, include_reading_heads=False)
        qp = init_model_params(privq_cfg, seed=12)
        state = make_initial_train_state(ap, qp, actor_cfg, privq_cfg, seed=13, use_muon=False)
        assert not any(k in state.actor for k in READING_HEAD_KEYS)

        trainer = Hydra3TpuTrainer(actor_cfg, privq_cfg, rl_cfg, pack_steps=2, seed=14)
        pool = _TinyMockPool(num_cohorts=1, batch=4, seed=15)
        try:
            state2, m = trainer.run_generation(state, pool, gen=1)
        finally:
            trainer.close()

        assert all(k in state2.actor for k in READING_HEAD_KEYS)
        assert all(k in state2.actor_opt.adam_m for k in READING_HEAD_KEYS)
        assert np.isfinite(m["loss_reading"]) and m["loss_reading"] > 0.0
        for rk in ("reading_tenpai_bce", "reading_shanten_ce", "reading_dpts_huber"):
            assert rk in m and np.isfinite(m[rk])
        assert "loss_privq_tql_ent" in m and np.isfinite(m["loss_privq_tql_ent"])
        assert "privq_attn_ent_l2" in m and 0.0 < m["privq_attn_ent_l2"] <= 1.001
        assert abs(m["hero_dealin_per_kyoku"] - 0.25) < 1.0e-5
        assert abs(m["table_ron_per_kyoku"] - 1.0) < 1.0e-5
        assert abs(m["hero_call_rate"] - 0.25) < 1.0e-5
        assert abs(m["hero_dama_win_share"] - 1.0) < 1.0e-5
        assert m["opd_buf_active_roots"] == 32.0
        assert abs(m["opd_buf_mean_passes"] - (8.0 / 32.0)) < 1.0e-5
        assert np.isfinite(m["opd_buf_loss"]) and m["opd_buf_loss"] > 0.0
        assert 0.24 <= m["opd_buf_grad_ratio"] <= 0.51, f"ratio={m['opd_buf_grad_ratio']}"
        assert m.get("opd_buf_skipped", 0.0) == 0.0

    # Verify staleness safety guard skips update when opd_buf_kl_drift > 0.25!
    with tempfile.TemporaryDirectory(prefix="hydra3_s3_stale_") as td_stale:
        sdir_s = Path(td_stale)
        _write_mock_opd_shard(sdir_s, 0, n_rows=16, n_override=8, seed=88, extreme_old_logits=True)
        actor_cfg = V72ModelConfig(
            preset="tiny_s3_stale", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
        )
        privq_cfg = V72ModelConfig(
            preset="tiny_s3_stale", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
        )
        rl_cfg_s = V72RlConfig(
            gens=1,
            batch_per_cohort=4,
            num_cohorts=1,
            horizon=4,
            ppo_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=False,
            opt_mode="adamw",
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            opd_buffer_dir=str(sdir_s),
            opd_buffer_batch_size=8,
        )
        ap_s = init_model_params(actor_cfg, seed=21)
        qp_s = init_model_params(privq_cfg, seed=22)
        st_s = make_initial_train_state(ap_s, qp_s, actor_cfg, privq_cfg, seed=23, use_muon=False)
        tr_s = Hydra3TpuTrainer(actor_cfg, privq_cfg, rl_cfg_s, pack_steps=2, seed=24)
        pool_s = _TinyMockPool(num_cohorts=1, batch=4, seed=25)
        try:
            _, m_s = tr_s.run_generation(st_s, pool_s, gen=1)
        finally:
            tr_s.close()
        assert m_s["opd_buf_kl_drift"] > 0.25
        assert m_s["opd_buf_skipped"] == 1.0
        assert m_s["opd_buf_grad_ratio"] == 0.0
