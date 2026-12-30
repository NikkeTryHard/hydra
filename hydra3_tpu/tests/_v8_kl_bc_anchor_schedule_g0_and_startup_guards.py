from __future__ import annotations

try:
    from _v8_kl_bc_anchor_common import (
        Path,
        V72RlConfig,
        _assert_raises,
        _kl_ema_for_gen,
        _load_train_tpu_v72_module,
        generation_schedule,
        itertools,
        math,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_common import (
        Path,
        V72RlConfig,
        _assert_raises,
        _kl_ema_for_gen,
        _load_train_tpu_v72_module,
        generation_schedule,
        itertools,
        math,
        tempfile,
    )


def test_power_law_schedule_g0_exact_values_and_legacy_parity() -> None:
    """Verify exact v8 power-law alpha(g) at g={0,256,1280,18432}, floor, and legacy g0=0 parity."""
    cfg_no_warmup = V72RlConfig(
        gens=18432,
        critic_warmup_gens=0,
        lr_warmup_gens=0,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    probe_gens = (0, 1, 256, 257, 1280, 18432)
    vals_no_warmup: list[float] = []
    for g in probe_gens:
        got = _kl_ema_for_gen(g, cfg_no_warmup)
        g_post = max(0, g - 1)
        expected = max(0.004, 0.025 / ((1.0 + float(g_post) / 256.0) ** 0.3))
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1.0e-12), (
            f"g={g}: got={got} expected={expected}"
        )
        vals_no_warmup.append(got)
    assert math.isclose(vals_no_warmup[0], 0.025, abs_tol=1.0e-12)
    assert math.isclose(vals_no_warmup[3], 0.025 / (2.0**0.3), abs_tol=1.0e-12)
    for prev_v, next_v in itertools.pairwise(vals_no_warmup):
        assert prev_v >= next_v - 1.0e-12

    cfg_warmup = V72RlConfig(
        gens=18432,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    vals_warmup: list[float] = []
    for g in (0, 40, 256, 296, 1280, 18432):
        got = _kl_ema_for_gen(g, cfg_warmup)
        g_post = max(0, g - 40)
        expected = max(0.004, 0.025 / ((1.0 + float(g_post) / 256.0) ** 0.3))
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1.0e-12)
        vals_warmup.append(got)
    assert math.isclose(vals_warmup[0], 0.025, abs_tol=1.0e-12)
    assert math.isclose(vals_warmup[1], 0.025, abs_tol=1.0e-12)
    assert math.isclose(vals_warmup[3], 0.025 / (2.0**0.3), abs_tol=1.0e-12)
    for prev_v, next_v in itertools.pairwise(vals_warmup):
        assert prev_v >= next_v - 1.0e-12

    # Floor enforcement: higher power hits kl_ema_end cleanly at g=18432
    cfg_floor = V72RlConfig(
        gens=18432,
        critic_warmup_gens=0,
        lr_warmup_gens=0,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.5,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    assert math.isclose(_kl_ema_for_gen(0, cfg_floor), 0.025, abs_tol=1.0e-12)
    assert math.isclose(
        _kl_ema_for_gen(256, cfg_floor),
        max(0.004, 0.025 / ((1.0 + 255.0 / 256.0) ** 0.5)),
        abs_tol=1.0e-12,
    )
    assert math.isclose(
        _kl_ema_for_gen(1280, cfg_floor),
        max(0.004, 0.025 / ((1.0 + 1279.0 / 256.0) ** 0.5)),
        abs_tol=1.0e-12,
    )
    assert math.isclose(_kl_ema_for_gen(18432, cfg_floor), 0.004, abs_tol=1.0e-12)

    # Zero alpha_0 remains strictly 0.0 even when kl_ema_end > 0
    cfg_zero = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=0,
        kl_ema_beta=0.0,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
    )
    assert _kl_ema_for_gen(256, cfg_zero) == 0.0

    # Stage-relative clock support
    cfg_staged = V72RlConfig(
        gens=4096,
        stage_start_gen=1000,
        stage_target_gens=3096,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
    )
    assert math.isclose(_kl_ema_for_gen(1296, cfg_staged), 0.025 / (2.0**0.3), abs_tol=1.0e-12)

    # Legacy g0 == 0.0 preserves generation_schedule bit-for-bit across power, cosine, and constant
    for legacy_cfg in (
        V72RlConfig(
            gens=5000,
            critic_warmup_gens=0,
            lr_warmup_gens=40,
            kl_ema_beta=0.005,
            kl_ema_end=0.0005,
            kl_ema_power=0.5,
            kl_ema_g0=0.0,
        ),
        V72RlConfig(
            gens=1280,
            critic_warmup_gens=0,
            lr_warmup_gens=40,
            kl_ema_beta=0.025,
            kl_ema_end=0.004,
            kl_ema_power=0.0,
            kl_ema_g0=0.0,
        ),
        V72RlConfig(
            gens=1280,
            critic_warmup_gens=0,
            lr_warmup_gens=40,
            kl_ema_beta=0.015,
            kl_ema_end=-1.0,
            kl_ema_power=0.0,
            kl_ema_g0=0.0,
        ),
    ):
        for g in (1, 40, 256, 1280, 4000):
            assert _kl_ema_for_gen(g, legacy_cfg) == float(
                generation_schedule(g, legacy_cfg)["kl_ema_beta"]
            )


def test_fail_closed_startup_guards(tmp_path: Path | None = None) -> None:
    """Verify V72RlConfig and train_tpu_v72.parse_args fail closed on invalid frozen-BC configs."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory(prefix="test_v8_kl_bc_") as td:
            test_fail_closed_startup_guards(Path(td))
        return
    # Config-level guards
    with _assert_raises(ValueError, match="kl_ema_forward=False"):
        V72RlConfig(kl_ref_frozen_bc=True, kl_ema_forward=True)
    with _assert_raises(ValueError, match="ref_reset_every"):
        V72RlConfig(kl_ref_frozen_bc=True, kl_ema_forward=False, ref_reset_every=64)
    with _assert_raises(ValueError, match="kl_ema_g0"):
        V72RlConfig(kl_ema_g0=-1.0)
    with _assert_raises(ValueError, match="kl_ema_g0"):
        V72RlConfig(kl_ema_g0=float("nan"))

    tmod = _load_train_tpu_v72_module()
    base_argv = ["--tables-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")]
    dummy_bc = tmp_path / "bc_actor.safetensors"
    dummy_bc.write_bytes(b"placeholder")
    dummy_init = tmp_path / "init_actor.safetensors"
    dummy_init.write_bytes(b"placeholder")

    # Rejects Forward-KL + --kl-ref-frozen-bc (default kl_ema_forward=True and explicit flag)
    with _assert_raises(ValueError, match="no-kl-ema-forward"):
        tmod.parse_args([*base_argv, "--kl-ref-frozen-bc", "--init-actor", str(dummy_init)])
    with _assert_raises(ValueError, match="no-kl-ema-forward"):
        tmod.parse_args(
            [
                *base_argv,
                "--kl-ref-frozen-bc",
                "--kl-ema-forward",
                "--init-actor",
                str(dummy_init),
            ]
        )

    # Rejects --ref-reset-every > 0 with --kl-ref-frozen-bc
    with _assert_raises(ValueError, match="ref-reset-every"):
        tmod.parse_args(
            [
                *base_argv,
                "--kl-ref-frozen-bc",
                "--no-kl-ema-forward",
                "--ref-reset-every",
                "160",
                "--init-actor",
                str(dummy_init),
            ]
        )

    # Rejects missing checkpoints and non-existent paths
    with _assert_raises(ValueError, match="kl-ref-ckpt"):
        tmod.parse_args([*base_argv, "--kl-ref-frozen-bc", "--no-kl-ema-forward"])
    with _assert_raises(ValueError, match="kl-ref-ckpt"):
        tmod.parse_args(
            [
                *base_argv,
                "--kl-ref-frozen-bc",
                "--no-kl-ema-forward",
                "--init-actor",
                str(tmp_path / "missing_init.safetensors"),
            ]
        )
    with _assert_raises(ValueError, match="does not exist"):
        tmod.parse_args(
            [
                *base_argv,
                "--kl-ref-frozen-bc",
                "--no-kl-ema-forward",
                "--kl-ref-ckpt",
                str(tmp_path / "missing_bc.safetensors"),
                "--init-actor",
                str(dummy_init),
            ]
        )

    # Rejects negative --kl-ema-g0
    with _assert_raises(ValueError, match="kl-ema-g0"):
        tmod.parse_args([*base_argv, "--kl-ema-g0", "-10.0"])

    # Accepts valid --init-actor, explicit --kl-ref-ckpt, and resumed kl_ref inside --resume-dir
    parsed_init = tmod.parse_args(
        [
            *base_argv,
            "--kl-ref-frozen-bc",
            "--no-kl-ema-forward",
            "--kl-ema-beta",
            "0.025",
            "--kl-ema-end",
            "0.004",
            "--kl-ema-power",
            "0.3",
            "--kl-ema-g0",
            "256",
            "--init-actor",
            str(dummy_init),
        ]
    )
    assert parsed_init.kl_ref_frozen_bc is True
    assert parsed_init.kl_ema_forward is False
    assert parsed_init.kl_ema_g0 == 256.0
    assert parsed_init.kl_ref_ckpt == ""

    parsed_explicit = tmod.parse_args(
        [
            *base_argv,
            "--kl-ref-frozen-bc",
            "--no-kl-ema-forward",
            "--kl-ref-ckpt",
            str(dummy_bc),
        ]
    )
    assert parsed_explicit.kl_ref_ckpt == str(dummy_bc)

    resume_root = tmp_path / "resume_run"
    (resume_root / "resume_bundle").mkdir(parents=True)
    (resume_root / "resume_bundle" / "actor.kl_ref.safetensors").write_bytes(b"placeholder")
    parsed_resume = tmod.parse_args(
        [
            *base_argv,
            "--kl-ref-frozen-bc",
            "--no-kl-ema-forward",
            "--resume-dir",
            str(resume_root),
        ]
    )
    assert parsed_resume.kl_ref_frozen_bc is True
