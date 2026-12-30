from __future__ import annotations

try:
    from _kl_cov_guard_common import (
        _TPU_ROOT,
        Path,
        V72RlConfig,
        _aggregate_actor_aux_host,
        _kl_cov_needs_ema,
        _load_train_tpu_v72_module,
        _needs_actor_ema_sweep,
        ast,
        contextlib,
        io,
        math,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._kl_cov_guard_common import (
        _TPU_ROOT,
        Path,
        V72RlConfig,
        _aggregate_actor_aux_host,
        _kl_cov_needs_ema,
        _load_train_tpu_v72_module,
        _needs_actor_ema_sweep,
        ast,
        contextlib,
        io,
        math,
        tempfile,
    )


def test_train_tpu_v72_cli_and_rl_cfg_wiring() -> None:
    """Verify `train_tpu_v72.py` CLI parsing, fail-fast checks, and V72RlConfig wiring."""
    tmod = _load_train_tpu_v72_module()
    with tempfile.TemporaryDirectory(prefix="test_kl_cov_cli_") as td:
        base_argv = ["--tables-dir", td, "--out-dir", str(Path(td) / "out")]

        # 1. Default (disabled, 0% overhead)
        args_def = tmod.parse_args(base_argv)
        assert args_def.kl_cov_frac == 0.0
        assert args_def.kl_cov_coef == 0.0
        assert args_def.kl_cov_mode == "clip_cov"
        rl_def = V72RlConfig(
            kl_cov_frac=float(args_def.kl_cov_frac),
            kl_cov_coef=float(args_def.kl_cov_coef),
            kl_cov_mode=str(args_def.kl_cov_mode),
            ppo_epochs=int(args_def.ppo_epochs),
            num_minibatches=int(args_def.num_minibatches),
        )
        assert rl_def.kl_cov_frac == 0.0
        assert rl_def.kl_cov_coef == 0.0
        assert rl_def.kl_cov_mode == "clip_cov"

        # 2. Active clip_cov (1-step on-policy)
        args_clip = tmod.parse_args(
            [
                *base_argv,
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "0.5",
                "--kl-cov-mode",
                "clip_cov",
            ]
        )
        assert math.isclose(args_clip.kl_cov_frac, 0.002, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(args_clip.kl_cov_coef, 0.5, rel_tol=0.0, abs_tol=1.0e-12)
        assert args_clip.kl_cov_mode == "clip_cov"

        # 3. Active ema with --kl-ema-beta 0.0 (valid on 1-step on-policy, coef > 1.0 allowed)
        args_ema = tmod.parse_args(
            [
                *base_argv,
                "--kl-ema-beta",
                "0.0",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.5",
                "--kl-cov-mode",
                "ema",
            ]
        )
        assert args_ema.kl_ema_beta == 0.0
        assert math.isclose(args_ema.kl_cov_frac, 0.002, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(args_ema.kl_cov_coef, 1.5, rel_tol=0.0, abs_tol=1.0e-12)
        assert args_ema.kl_cov_mode == "ema"

        # 4. Active old succeeds when ppo_epochs > 1 or num_minibatches > 1
        args_old_ep2 = tmod.parse_args(
            [
                *base_argv,
                "--ppo-epochs",
                "2",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.0",
                "--kl-cov-mode",
                "old",
            ]
        )
        assert args_old_ep2.kl_cov_mode == "old"
        args_old_mb2 = tmod.parse_args(
            [
                *base_argv,
                "--num-minibatches",
                "2",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.0",
                "--kl-cov-mode",
                "old",
            ]
        )
        assert args_old_mb2.kl_cov_mode == "old"

        # 5. Fail-fast on mode="old" at ppo_epochs=1, num_minibatches=1 and out-of-range inputs
        for bad_flags in (
            [
                "--ppo-epochs",
                "1",
                "--num-minibatches",
                "1",
                "--kl-cov-frac",
                "0.002",
                "--kl-cov-coef",
                "1.0",
                "--kl-cov-mode",
                "old",
            ],
            ["--kl-cov-frac=-0.01"],
            ["--kl-cov-frac=1.01"],
            ["--kl-cov-frac=nan"],
            ["--kl-cov-coef=-0.1"],
            ["--kl-cov-coef=inf"],
            ["--kl-cov-mode", "clip_cov", "--kl-cov-coef", "1.5"],
        ):
            raised = False
            try:
                tmod.parse_args([*base_argv, *bad_flags])
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for train_tpu_v72.parse_args({bad_flags})"

        # Invalid mode rejected by argparse choices
        raised_choice = False
        err_buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(err_buf):
                tmod.parse_args([*base_argv, "--kl-cov-mode", "invalid_mode"])
        except SystemExit:
            raised_choice = True
        assert raised_choice, "Expected argparse SystemExit for invalid --kl-cov-mode"
        assert "invalid choice" in err_buf.getvalue()

    # 6. Verify EVERY V72RlConfig(...) instantiation in the train_rl package wires all 3 fields.
    train_rl_dir = _TPU_ROOT / "hydra3_tpu" / "cli" / "train_rl"
    rl_calls: list[tuple[Path, ast.Call]] = []
    for src_path in sorted(train_rl_dir.glob("*.py")):
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        rl_calls.extend(
            (src_path, node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "V72RlConfig"
        )
    assert rl_calls, "Expected at least one V72RlConfig(...) call in cli/train_rl"
    for src_path, call in rl_calls:
        kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
        for req_field in ("kl_cov_frac", "kl_cov_coef", "kl_cov_mode"):
            assert req_field in kw_names, (
                f"V72RlConfig call at {src_path.name}:{call.lineno} missing {req_field}"
            )


def test_trainer_ema_gate_and_aux_aggregation() -> None:
    """trainer.py triggers ema_all sweep for kl_cov_mode='ema' at kl_ema_beta=0 and aggregates aux."""
    # Active kl_cov_mode="ema" MUST trigger EMA sweep even with kl_ema_beta == 0.0!
    cfg_ema_on = V72RlConfig(
        kl_ema_beta=0.0,
        kl_ema_end=-1.0,
        kl_cov_frac=0.002,
        kl_cov_coef=1.0,
        kl_cov_mode="ema",
    )
    assert _kl_cov_needs_ema(cfg_ema_on) is True
    assert _needs_actor_ema_sweep(cfg_ema_on, has_opd=False, sched_kl_ema_beta=0.0) is True
    assert (
        _needs_actor_ema_sweep(cfg_ema_on, has_opd=False, sched_kl_ema_beta=0.0, critic_only=True)
        is False
    )

    # Zero-overhead invariant: disabled, clip_cov, and old MUST NOT trigger EMA sweep when kl_ema=0.
    for zero_oh_cfg in (
        V72RlConfig(kl_ema_beta=0.0, kl_ema_end=-1.0),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.002,
            kl_cov_coef=0.5,
            kl_cov_mode="clip_cov",
        ),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.002,
            kl_cov_coef=1.0,
            kl_cov_mode="old",
            ppo_epochs=2,
        ),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.0,
            kl_cov_coef=1.0,
            kl_cov_mode="ema",
        ),
        V72RlConfig(
            kl_ema_beta=0.0,
            kl_ema_end=-1.0,
            kl_cov_frac=0.002,
            kl_cov_coef=0.0,
            kl_cov_mode="ema",
        ),
    ):
        assert _kl_cov_needs_ema(zero_oh_cfg) is False
        assert _needs_actor_ema_sweep(zero_oh_cfg, has_opd=False, sched_kl_ema_beta=0.0) is False

    # Existing kl_ema_beta > 0 behavior remains intact.
    cfg_std_ema = V72RlConfig(kl_ema_beta=0.005)
    assert _kl_cov_needs_ema(cfg_std_ema) is False
    assert _needs_actor_ema_sweep(cfg_std_ema, has_opd=False, sched_kl_ema_beta=0.005) is True

    # Dynamic host aux aggregation handles both presence and absence of kl_cov_* keys cleanly.
    aux_without = _aggregate_actor_aux_host(
        [{"entropy": 1.2, "approx_kl": 0.01}, {"entropy": 1.4, "approx_kl": 0.03}],
        ppo_epochs=1,
        num_minibatches=2,
    )
    assert math.isclose(aux_without["entropy"], 1.3, rel_tol=1.0e-6)
    for k_cov in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        assert k_cov not in aux_without

    aux_with = _aggregate_actor_aux_host(
        [
            {
                "entropy": 1.2,
                "kl_cov_loss": 0.02,
                "kl_cov_active_frac": 0.002,
                "kl_cov_pos_cov_mean": 1.5,
            },
            {
                "entropy": 1.4,
                "kl_cov_loss": 0.06,
                "kl_cov_active_frac": 0.004,
                "kl_cov_pos_cov_mean": 2.5,
            },
        ],
        ppo_epochs=1,
        num_minibatches=2,
    )
    assert math.isclose(aux_with["kl_cov_loss"], 0.04, rel_tol=1.0e-6)
    assert math.isclose(aux_with["kl_cov_active_frac"], 0.003, rel_tol=1.0e-6)
    assert math.isclose(aux_with["kl_cov_pos_cov_mean"], 2.0, rel_tol=1.0e-6)
