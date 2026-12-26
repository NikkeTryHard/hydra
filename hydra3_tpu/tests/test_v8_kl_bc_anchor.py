"""Unit tests for Hydra v8 Gate 2A Power-Law Annealed Frozen-BC Reverse-KL Anchor."""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import contextlib
import importlib.util
import itertools
import math
import re
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.optim import (
    generation_schedule,
    init_opt_state,
    param_allows_wd,
    update_ema,
)
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_semimdp_gae
from hydra3_tpu.safetensors_io import (
    init_model_params,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _actor_minibatch_group_indices,
    _aggregate_actor_aux_host,
    _kl_ema_for_gen,
    _project_v4_constant_sum,
    _reset_opt_first_moments,
    make_initial_train_state,
)


@contextlib.contextmanager
def _assert_raises(exc_type: type[BaseException], *, match: str = "") -> Iterator[None]:
    try:
        yield
    except exc_type as exc:
        if match and re.search(match, str(exc)) is None:
            raise AssertionError(
                f"Expected {exc_type.__name__} matching {match!r}, got {exc!r}"
            ) from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _load_train_tpu_v72_module() -> Any:
    script_path = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_v8_kl_anchor", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def test_frozen_bc_routing_and_independent_ema_updates() -> None:
    """Verify kl_ref_frozen_bc pins kl_ref_params to BC while actor_ema & eval_ema track cleanly."""
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=1280,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
        ema_beta=0.80,
        eval_ema_beta=0.90,
        ref_reset_every=0,
    )
    bc_params = init_model_params(actor_cfg, seed=101)
    privq_params = init_model_params(privq_cfg, seed=102)
    bc_snapshot_np = params_to_numpy_f32(bc_params)

    # Fail closed if init_actor_kl_ref is omitted when kl_ref_frozen_bc=True
    with _assert_raises(ValueError, match="init_actor_kl_ref"):
        Hydra3TpuTrainer(
            actor_cfg,
            privq_cfg,
            rl_cfg,
            pack_steps=1,
            auto_warmup_compile=False,
            init_actor_kl_ref=None,
        )

    dev = jax.devices()[0]
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=1,
        device=dev,
        auto_warmup_compile=False,
        init_actor_kl_ref=bc_params,
    )
    assert trainer._use_dynamic_kl_ema is True

    state = make_initial_train_state(
        bc_params,
        privq_params,
        actor_cfg,
        privq_cfg,
        seed=7,
        device=dev,
        use_muon=False,
        opt_mode="adamw",
    )
    trainer.set_eval_actor(state.actor_ema)

    # Simulate multiple actor updates and EMA updates (eval smoothers move; BC anchor stays locked)
    cur_actor = jax.tree.map(lambda x: x + jnp.asarray(0.5, dtype=x.dtype), state.actor)
    cur_ema = state.actor_ema
    cur_eval_ema = trainer._actor_eval_ema
    assert cur_eval_ema is not None
    for gen in (1, 2, 10, 256):
        cur_ema = update_ema(cur_ema, cur_actor, rl_cfg.ema_beta)
        cur_eval_ema = update_ema(cur_eval_ema, cur_actor, rl_cfg.eval_ema_beta)
        trainer._actor_eval_ema = cur_eval_ema
        state = state._replace(actor=cur_actor, actor_ema=cur_ema)

        kl_ref = trainer._resolve_kl_ref_params(state, critic_only=False)
        assert kl_ref is trainer._actor_kl_ref
        assert kl_ref is not state.actor_ema
        assert trainer._should_sync_kl_ref(actor_stepped=True, gen=gen) is False

        kl_ref_np = params_to_numpy_f32(kl_ref)
        ema_np = params_to_numpy_f32(state.actor_ema)
        eval_ema_np = params_to_numpy_f32(cur_eval_ema)
        for k, v_bc in bc_snapshot_np.items():
            np.testing.assert_array_equal(kl_ref_np[k], v_bc)
        assert float(np.max(np.abs(ema_np["stem.w"] - bc_snapshot_np["stem.w"]))) > 0.1
        assert float(np.max(np.abs(eval_ema_np["stem.w"] - bc_snapshot_np["stem.w"]))) > 0.05

    # Contrast with legacy mode: routes to state.actor_ema and refreshes sync_kl_ref
    legacy_rl = V72RlConfig(
        gens=1280,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.005,
        kl_ema_forward=True,
        kl_ref_frozen_bc=False,
        ref_reset_every=0,
    )
    legacy_trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        legacy_rl,
        pack_steps=1,
        device=dev,
        auto_warmup_compile=False,
    )
    assert legacy_trainer._resolve_kl_ref_params(state, critic_only=False) is state.actor_ema
    assert legacy_trainer._should_sync_kl_ref(actor_stepped=True, gen=1) is True


def test_resume_bundle_preserves_frozen_kl_ref(tmp_path: Path | None = None) -> None:
    """Verify atomic resume_bundle round-trip preserves SHA-256 and exact frozen BC KL-ref weights."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory(prefix="test_v8_kl_bc_res_") as td:
            test_resume_bundle_preserves_frozen_kl_ref(Path(td))
        return
    tmod = _load_train_tpu_v72_module()
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    bc_params = init_model_params(actor_cfg, seed=201)
    trained_params = jax.tree.map(lambda x: x + jnp.asarray(0.25, dtype=x.dtype), bc_params)
    bc_np = params_to_numpy_f32(bc_params)
    trained_np = params_to_numpy_f32(trained_params)

    out_dir = tmp_path / "run_out"
    bundle_dir = out_dir / "resume_bundle"
    out_dir.mkdir(parents=True)

    tmod.save_resume_bundle_atomic(
        out_dir=out_dir,
        bundle_dir=bundle_dir,
        model_blobs=[("actor.latest.safetensors", trained_np, {"gen": "160"})],
        opt_blobs=[],
        ts_dict={"gen": 160},
        meta_dict={"gen": 160},
        bundle_only_model_blobs=[
            (
                "actor.kl_ref.safetensors",
                bc_np,
                {"gen": "0", "is_ema": "false", "ema_kind": "kl_ref_frozen_bc"},
            )
        ],
    )

    assert tmod._find_resume_kl_ref(out_dir) == bundle_dir / "actor.kl_ref.safetensors"
    loaded = tmod.load_and_verify_resume_bundle(out_dir)
    verified = loaded["verified_paths"]
    assert "actor.kl_ref.safetensors" in verified
    restored_kl_ref = load_safetensors_params(
        verified["actor.kl_ref.safetensors"], actor_cfg, strict=True
    )
    restored_np = params_to_numpy_f32(restored_kl_ref)
    for k, v_bc in bc_np.items():
        np.testing.assert_array_equal(restored_np[k], v_bc)
    assert float(np.max(np.abs(restored_np["stem.w"] - trained_np["stem.w"]))) > 0.2


def test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock() -> None:
    """Verify _kl_ema_for_gen holds peak during critic_only=True and decays strictly on rl_gen."""
    cfg_cw = V72RlConfig(
        gens=4096,
        critic_warmup_gens=64,
        lr_warmup_gens=32,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    # Entire critic-only phase (gen 0..64) must hold peak alpha_0 = 0.025
    for g in (0, 1, 32, 64):
        sc = generation_schedule(g, cfg_cw)
        assert bool(sc["critic_only"]) is True
        assert math.isclose(_kl_ema_for_gen(g, cfg_cw, sched=sc), 0.025, abs_tol=1.0e-12)

    # Actor LR warmup phase after critic warmup (rl_gen 1..32 => gen 65..96) also holds peak 0.025
    for g in (65, 80, 96):
        sc = generation_schedule(g, cfg_cw)
        assert bool(sc["critic_only"]) is False
        assert math.isclose(_kl_ema_for_gen(g, cfg_cw, sched=sc), 0.025, abs_tol=1.0e-12)

    # Decay starts at rl_gen = 33 (gen = 97 => g_post = 1) and reaches g_post = 256 at gen = 352
    exp_g97 = 0.025 / ((1.0 + 1.0 / 256.0) ** 0.3)
    got_g97 = _kl_ema_for_gen(97, cfg_cw)
    assert got_g97 < 0.025
    assert math.isclose(got_g97, exp_g97, abs_tol=1.0e-12)
    assert math.isclose(_kl_ema_for_gen(352, cfg_cw), 0.025 / (2.0**0.3), abs_tol=1.0e-12)

    # Zero lr_warmup_gens with critic_warmup_gens=64: holds through gen=65 (rl_gen=1), decays at gen=66
    cfg_cw_no_lrw = V72RlConfig(
        gens=4096,
        critic_warmup_gens=64,
        lr_warmup_gens=0,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    for g in (1, 64, 65):
        assert math.isclose(_kl_ema_for_gen(g, cfg_cw_no_lrw), 0.025, abs_tol=1.0e-12)
    assert math.isclose(
        _kl_ema_for_gen(66, cfg_cw_no_lrw),
        0.025 / ((1.0 + 1.0 / 256.0) ** 0.3),
        abs_tol=1.0e-12,
    )
    assert math.isclose(_kl_ema_for_gen(321, cfg_cw_no_lrw), 0.025 / (2.0**0.3), abs_tol=1.0e-12)

    # Explicit critic_only=True schedule override holds peak regardless of rl_gen/stage_gen
    assert math.isclose(
        _kl_ema_for_gen(
            500,
            cfg_cw,
            sched={"critic_only": True, "rl_gen": 436, "stage_gen": 500, "kickstart_beta": 0.0},
        ),
        0.025,
        abs_tol=1.0e-12,
    )

    # Stage-relative clock combined with critic_warmup_gens
    cfg_staged_cw = V72RlConfig(
        gens=4096,
        stage_start_gen=1000,
        stage_target_gens=3096,
        critic_warmup_gens=64,
        lr_warmup_gens=32,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    assert math.isclose(_kl_ema_for_gen(1064, cfg_staged_cw), 0.025, abs_tol=1.0e-12)
    assert math.isclose(_kl_ema_for_gen(1096, cfg_staged_cw), 0.025, abs_tol=1.0e-12)
    assert math.isclose(_kl_ema_for_gen(1352, cfg_staged_cw), 0.025 / (2.0**0.3), abs_tol=1.0e-12)


def test_new_stage_rejects_stale_non_frozen_kl_ref(tmp_path: Path | None = None) -> None:
    """Verify cross-dir --new-stage rejects stale non-kl_ref_frozen_bc actor.kl_ref.safetensors."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory(prefix="test_v8_kl_bc_new_stage_") as td:
            test_new_stage_rejects_stale_non_frozen_kl_ref(Path(td))
        return
    tmod = _load_train_tpu_v72_module()
    bc_actor = tmp_path / "bc_actor.safetensors"
    explicit_bc = tmp_path / "explicit_bc.safetensors"
    dummy_tensors = {"w": np.zeros((2,), dtype=np.float32)}
    save_safetensors_numpy(bc_actor, dummy_tensors, metadata={"ema_kind": "latest"})
    save_safetensors_numpy(explicit_bc, dummy_tensors, metadata={"ema_kind": "latest"})

    stale_kl_ref = tmp_path / "stale_rnad" / "resume_bundle" / "actor.kl_ref.safetensors"
    stale_kl_ref.parent.mkdir(parents=True)
    save_safetensors_numpy(
        stale_kl_ref, dummy_tensors, metadata={"ema_kind": "kl_ref", "gen": "256"}
    )

    missing_meta_kl_ref = tmp_path / "missing_meta" / "resume_bundle" / "actor.kl_ref.safetensors"
    missing_meta_kl_ref.parent.mkdir(parents=True)
    save_safetensors_numpy(missing_meta_kl_ref, dummy_tensors, metadata={})

    frozen_kl_ref = tmp_path / "prev_frozen" / "resume_bundle" / "actor.kl_ref.safetensors"
    frozen_kl_ref.parent.mkdir(parents=True)
    save_safetensors_numpy(
        frozen_kl_ref, dummy_tensors, metadata={"ema_kind": "kl_ref_frozen_bc", "gen": "0"}
    )

    # Stale NashPG/R-NaD kl_ref must be rejected and fall back cleanly to --init-actor
    resolved, reason = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(stale_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved == str(bc_actor)
    assert reason == "rejected_stale_ema_kind:kl_ref"

    # Without --init-actor, stale kl_ref resolves to "" (fails closed downstream)
    resolved_empty, reason_empty = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(stale_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path="",
    )
    assert resolved_empty == ""
    assert reason_empty == "rejected_stale_ema_kind:kl_ref"

    # Missing ema_kind metadata is also rejected cleanly
    resolved_missing, reason_missing = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(missing_meta_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved_missing == str(bc_actor)
    assert reason_missing == "rejected_stale_ema_kind:missing"

    # Authentic kl_ref_frozen_bc is preserved across multi-stage Frozen-BC continuations
    resolved_frozen, reason_frozen = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(frozen_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved_frozen == str(frozen_kl_ref)
    assert reason_frozen == "reused_frozen_bc_kl_ref"

    # Explicit --kl-ref-ckpt always wins over any resumed kl_ref
    resolved_exp, reason_exp = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(stale_kl_ref),
        explicit_kl_ref_ckpt=str(explicit_bc),
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved_exp == str(explicit_bc)
    assert reason_exp == "explicit_kl_ref_ckpt"

    # Non-frozen new stage always clears carried-over kl_ref
    resolved_non_frozen, reason_non_frozen = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(frozen_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=False,
        init_actor_path=str(bc_actor),
    )
    assert resolved_non_frozen == ""
    assert reason_non_frozen == "cleared_non_frozen"


def test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence() -> None:
    """Verify ref_reset_every=256 does NOT sync at gen=1 and syncs at gen=256."""
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    rnad_rl = V72RlConfig(
        gens=1280,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.025,
        kl_ema_forward=False,
        kl_ref_frozen_bc=False,
        ref_reset_every=256,
    )
    dev = jax.devices()[0]
    rnad_trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rnad_rl,
        pack_steps=1,
        device=dev,
        auto_warmup_compile=False,
    )
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=True, gen=1) is False
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=True, gen=255) is False
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=False, gen=256) is False
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=True, gen=256) is True


def test_generation_schedule_honors_kl_ema_g0_directly() -> None:
    """Verify optim.generation_schedule is the single source of truth for kl_ema_g0 > 0."""
    cfg = V72RlConfig(
        gens=18432,
        critic_warmup_gens=32,
        lr_warmup_gens=40,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    for g in (0, 1, 32, 33, 72, 73, 328, 1280, 18432):
        sc = generation_schedule(g, cfg)
        got = float(sc["kl_ema_beta"])
        if bool(sc["critic_only"]):
            expected = 0.025
        else:
            g_post = max(0, int(sc["rl_gen"]) - 40)
            expected = max(0.004, 0.025 * ((256.0 / (256.0 + float(g_post))) ** 0.3))
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1.0e-12), (
            f"g={g}: got={got} expected={expected}"
        )
        assert math.isclose(got, _kl_ema_for_gen(g, cfg), rel_tol=0.0, abs_tol=1.0e-12)

    cfg_floor = V72RlConfig(
        gens=18432,
        critic_warmup_gens=0,
        lr_warmup_gens=0,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.5,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
    )
    assert math.isclose(
        float(generation_schedule(18432, cfg_floor)["kl_ema_beta"]), 0.004, abs_tol=1.0e-12
    )
    assert math.isclose(
        float(generation_schedule(257, cfg_floor)["kl_ema_beta"]),
        0.025 * ((256.0 / 512.0) ** 0.5),
        abs_tol=1.0e-12,
    )


def test_shuffled_minibatch_permutation_and_averaged_actor_aux() -> None:
    """Verify shuffled (cohort, time_block) minibatching and full-gen averaged actor_aux."""
    n_cohorts = 2
    n_grp_per_cohort = 16
    n_grp_total = n_cohorts * n_grp_per_cohort
    n_mb = 4

    chunks_g1_e0 = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=1, epoch=0)
    chunks_g1_e0_rep = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=1, epoch=0)
    chunks_g1_e1 = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=1, epoch=1)
    chunks_g2_e0 = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=2, epoch=0)

    # Exact bijection over [0, n_grp_total) and deterministic repeatability
    assert len(chunks_g1_e0) == n_mb
    for a, b in zip(chunks_g1_e0, chunks_g1_e0_rep, strict=True):
        assert a.dtype == np.int32 and a.shape == (n_grp_total // n_mb,)
        np.testing.assert_array_equal(a, b)
    flat_all = np.concatenate(chunks_g1_e0, axis=0)
    np.testing.assert_array_equal(np.sort(flat_all), np.arange(n_grp_total, dtype=np.int32))
    assert not np.array_equal(flat_all, np.concatenate(chunks_g1_e1, axis=0))
    assert not np.array_equal(flat_all, np.concatenate(chunks_g2_e0, axis=0))

    # Every minibatch mixes cohorts (unlike unshuffled [C0, C0, C1, C1])
    mixed_count = sum(
        1
        for ch in chunks_g1_e0
        if bool(np.any(ch < n_grp_per_cohort) and np.any(ch >= n_grp_per_cohort))
    )
    assert mixed_count >= 3, f"Expected shuffled minibatches to mix cohorts, got {mixed_count}/4"

    # num_minibatches == 1 preserves identity order
    ident = _actor_minibatch_group_indices(n_grp_total, 1, seed=2026, gen=5, epoch=0)
    assert len(ident) == 1
    np.testing.assert_array_equal(ident[0], np.arange(n_grp_total, dtype=np.int32))

    # Host aux averaging computes exact mean across all minibatches (NOT last mb only)
    mb_dicts = [
        {"clip_frac": 0.10, "approx_kl": 0.004, "entropy": 1.20, "kl_ema": 0.010, "opd_cal_n": 3.0},
        {"clip_frac": 0.20, "approx_kl": 0.008, "entropy": 1.10, "kl_ema": 0.020, "opd_cal_n": 5.0},
        {"clip_frac": 0.30, "approx_kl": 0.012, "entropy": 1.00, "kl_ema": 0.030, "opd_cal_n": 2.0},
        {"clip_frac": 0.40, "approx_kl": 0.016, "entropy": 0.90, "kl_ema": 0.040, "opd_cal_n": 4.0},
    ]
    agg = _aggregate_actor_aux_host(mb_dicts, ppo_epochs=1, num_minibatches=4)
    assert math.isclose(agg["clip_frac"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(agg["approx_kl"], 0.010, abs_tol=1.0e-12)
    assert math.isclose(agg["entropy"], 1.05, abs_tol=1.0e-12)
    assert math.isclose(agg["kl_ema"], 0.025, abs_tol=1.0e-12)
    assert math.isclose(agg["opd_cal_n"], 14.0, abs_tol=1.0e-12)

    # End-to-end trainer spy verifying shuffled int32[n_grp_mb] dispatch & averaged metrics
    actor_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    privq_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=4,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        fork_max_count=0,
        tv_critic_slots=0,
        critic_replay_gens=0,
    )
    dev = jax.devices()[0]
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=1,
        device=dev,
        seed=2026,
        auto_warmup_compile=False,
    )
    pool = _TinyMockPool(num_cohorts=2, batch_per_cohort=4)
    ap = init_model_params(actor_cfg, seed=31)
    qp = init_model_params(privq_cfg, seed=32)
    state = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=33, device=dev, use_muon=False, opt_mode="adamw"
    )

    seen_grp_idx: list[np.ndarray] = []
    seen_clip_fracs: list[float] = []
    orig_actor_mb = trainer._actor_mb_step

    def _spy_actor_mb(*args: Any, **kwargs: Any) -> Any:
        idx_arg = np.asarray(args[12], dtype=np.int32)
        seen_grp_idx.append(idx_arg.copy())
        res = orig_actor_mb(*args, **kwargs)
        mb_i = len(seen_clip_fracs)
        fake_cf = jnp.float32(0.05 * (mb_i + 1))
        seen_clip_fracs.append(float(fake_cf))
        new_aux = {**res[2], "clip_frac": fake_cf}
        return (res[0], res[1], new_aux, res[3], res[4], res[5], res[6])

    trainer._actor_mb_step = _spy_actor_mb
    state, metrics = trainer.run_generation(state, pool, 1)
    assert len(seen_grp_idx) == 4
    expected_chunks = _actor_minibatch_group_indices(16, 4, seed=2026, gen=1, epoch=0)
    for got_c, exp_c in zip(seen_grp_idx, expected_chunks, strict=True):
        np.testing.assert_array_equal(got_c, exp_c)
    assert math.isclose(
        float(metrics["actor/clip_frac"]),
        float(np.mean(seen_clip_fracs)),
        abs_tol=1.0e-6,
    ), f"Expected mean clip_frac {np.mean(seen_clip_fracs)}, got {metrics['actor/clip_frac']}"
    assert not math.isclose(float(metrics["actor/clip_frac"]), seen_clip_fracs[-1], abs_tol=1.0e-3)


class _TinyMockPool:
    """Minimal deterministic multi-cohort pool for fast CPU trainer unit tests."""

    def __init__(self, *, num_cohorts: int = 2, batch_per_cohort: int = 4) -> None:
        self.num_cohorts = num_cohorts
        self.batch_per_cohort = batch_per_cohort
        self._step = 0
        self._rng = np.random.default_rng(7711)
        self._views: list[dict[str, np.ndarray]] = []
        bf16_dt = np.dtype(jnp.bfloat16)
        for c in range(num_cohorts):
            bc = batch_per_cohort
            m_tot = bc * 8
            desc_bk = np.full((bc, 32, 16), -1, dtype=np.int8)
            cand_aid_bk = np.zeros((bc, 32), dtype=np.int32)
            for b in range(bc):
                for k in range(4):
                    desc_bk[b, k, 0] = k
                    desc_bk[b, k, 1] = 1
                    desc_bk[b, k, 3] = (k + b + c) % 34
                    cand_aid_bk[b, k] = k
            tok_pub_u16 = (
                self._rng.normal(0.0, 0.2, size=(bc, 39, PUBLIC_WIRE_WIDTH))
                .astype(bf16_dt)
                .view(np.uint16)
            )
            tok_pad = np.zeros((bc, 39, 128), dtype=np.uint16)
            tok_pad[:, :, :PUBLIC_WIRE_WIDTH] = tok_pub_u16
            priv_u16 = self._rng.normal(0.0, 0.2, size=(bc, 39, 16)).astype(bf16_dt).view(np.uint16)
            self._views.append(
                {
                    "tok_pub_u16": tok_pub_u16,
                    "tok_pub_pad128_u16": tok_pad,
                    "priv_extra_u16": priv_u16,
                    "events_u32": np.zeros((bc, 72), dtype=np.uint32),
                    "event_lens": np.ones((bc,), dtype=np.int32),
                    "desc_compact": np.zeros((m_tot, 16), dtype=np.int8),
                    "desc_bk": desc_bk,
                    "cand_action_id_bk": cand_aid_bk,
                    "cand_game_id": np.full((m_tot,), bc, dtype=np.int32),
                    "cand_action_id": np.zeros((m_tot,), dtype=np.int32),
                    "cand_offsets": np.arange(bc, dtype=np.int32) * 8,
                    "legal_counts": np.full((bc,), 4, dtype=np.int32),
                    "actor_seat": (np.arange(bc, dtype=np.int32) + c) & 3,
                    "b1_cd1_u8": np.zeros((bc, 4, 37), dtype=np.uint8),
                    "b2_wait_u64": np.zeros((bc, 3), dtype=np.uint64),
                    "b2_danger_u64": np.zeros((bc, 3), dtype=np.uint64),
                    "term_done": np.zeros((bc,), dtype=np.uint8),
                    "kyoku_done": np.zeros((bc,), dtype=np.uint8),
                    "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (bc, 1)),
                    "ds4_pts": np.zeros((bc, 4), dtype=np.float32),
                    "scores4": np.full((bc, 4), 250.0, dtype=np.float32),
                    "step_stats_u32": np.zeros((10,), dtype=np.uint32),
                }
            )

    def views(self, cohort: int) -> dict[str, np.ndarray]:
        return self._views[cohort]

    def step_and_encode(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._step += 1
        for c, v in enumerate(self._views):
            v["actor_seat"][:] = (
                np.arange(self.batch_per_cohort, dtype=np.int32) + c + self._step
            ) & 3


def test_periodic_ref_reset_snapshots_actor_p_and_zeros_first_moments() -> None:
    """Verify NashPG/ProRL periodic reset snapshots actor_p (not actor_ema) and zeros adam_m/muon_m."""
    actor_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    privq_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True)
    dev = jax.devices()[0]

    # 1. Direct optimizer first-moment reset test for both AdamW and Muon hybrid states
    for use_muon, opt_mode in ((False, "adamw"), (True, "muon")):
        p = init_model_params(actor_cfg, seed=41)
        opt = init_opt_state(p, actor_cfg, use_muon=use_muon, opt_mode=opt_mode)
        opt_filled = opt._replace(
            step=jnp.int32(42),
            muon_m=jax.tree.map(lambda x: jnp.full_like(x, 0.75), opt.muon_m),
            adam_m=jax.tree.map(lambda x: jnp.full_like(x, -0.50), opt.adam_m),
            adam_v=jax.tree.map(lambda x: jnp.full_like(x, 0.25), opt.adam_v),
        )
        opt_reset = _reset_opt_first_moments(opt_filled)
        assert int(opt_reset.step) == 42
        for k, v in opt_reset.adam_m.items():
            assert float(jnp.max(jnp.abs(v))) == 0.0, f"adam_m[{k}] not zeroed ({opt_mode})"
        for k, v in opt_reset.muon_m.items():
            assert float(jnp.max(jnp.abs(v))) == 0.0, f"muon_m[{k}] not zeroed ({opt_mode})"
        for v in opt_reset.adam_v.values():
            assert float(jnp.min(v)) == 0.25 and float(jnp.max(v)) == 0.25

    # 2. End-to-end trainer run with ref_reset_every=2 (AdamW + decoupled eval_ema)
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        actor_lr=1.0e-3,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.02,
        kl_ema_forward=False,
        kl_ref_frozen_bc=False,
        ref_reset_every=2,
        ema_beta=0.992,
        eval_ema_beta=0.995,
        b1_weight=0.0,
        b2_weight=0.0,
        fork_max_count=0,
        tv_critic_slots=0,
        critic_replay_gens=0,
    )
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=1,
        device=dev,
        seed=55,
        auto_warmup_compile=False,
    )
    pool = _TinyMockPool(num_cohorts=2, batch_per_cohort=4)
    ap = init_model_params(actor_cfg, seed=56)
    qp = init_model_params(privq_cfg, seed=57)
    state = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=58, device=dev, use_muon=False, opt_mode="adamw"
    )
    # Seed distinct non-zero actor vs lagging actor_ema/eval_ema and non-zero moments
    shifted_actor = jax.tree.map(lambda x: x + jnp.asarray(0.25, dtype=x.dtype), state.actor)
    seeded_opt = state.actor_opt._replace(
        step=jnp.int32(5),
        adam_m=jax.tree.map(lambda x: jnp.full_like(x, 0.3), state.actor_opt.adam_m),
        adam_v=jax.tree.map(lambda x: jnp.full_like(x, 0.4), state.actor_opt.adam_v),
    )
    state = state._replace(actor=shifted_actor, actor_opt=seeded_opt)
    trainer.set_eval_actor(state.actor_ema)
    assert trainer._actor_eval_ema is not None

    # Gen 1: no reset yet -> adam_m remains non-zero
    state, _ = trainer.run_generation(state, pool, 1)
    assert int(state.actor_opt.step) == 6
    assert max(float(jnp.max(jnp.abs(v))) for v in state.actor_opt.adam_m.values()) > 0.0

    # Gen 2: ref_reset_every=2 fires -> kl_ref == actor_p (!= actor_ema), adam_m == 0, adam_v > 0, step == 7
    state, _ = trainer.run_generation(state, pool, 2)
    assert trainer._actor_kl_ref is not None
    assert trainer._last_kl_ref_gen == 2
    assert int(state.actor_opt.step) == 7
    kl_ref_np = params_to_numpy_f32(trainer._actor_kl_ref)
    actor_np = params_to_numpy_f32(state.actor)
    ema_np = params_to_numpy_f32(state.actor_ema)
    eval_ema_np = params_to_numpy_f32(trainer._actor_eval_ema)
    for k in actor_np:
        np.testing.assert_array_equal(kl_ref_np[k], actor_np[k])
    assert float(np.max(np.abs(kl_ref_np["stem.w"] - ema_np["stem.w"]))) > 0.1
    assert float(np.max(np.abs(kl_ref_np["stem.w"] - eval_ema_np["stem.w"]))) > 0.1
    assert max(float(jnp.max(jnp.abs(v))) for v in state.actor_opt.adam_m.values()) == 0.0
    assert min(float(jnp.min(v)) for v in state.actor_opt.adam_v.values()) > 0.0


def test_boot_rp_tot_constant_sum_hyperplane_projection() -> None:
    """Verify _project_v4_constant_sum matches v4 - (mean(v4) - mean(u4)) for boot_rp_tot & multi-utility."""
    u4 = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)  # sum = 0.4, mean = 0.1
    # Construct deliberately non-doubly-stochastic [B, 4, 4] rank probs (all seats biased toward 1st)
    rp_raw = jnp.array(
        [
            [
                [0.60, 0.20, 0.10, 0.10],
                [0.50, 0.25, 0.15, 0.10],
                [0.40, 0.30, 0.20, 0.10],
                [0.30, 0.30, 0.20, 0.20],
            ],
            [
                [0.10, 0.10, 0.20, 0.60],
                [0.10, 0.20, 0.20, 0.50],
                [0.15, 0.15, 0.30, 0.40],
                [0.20, 0.20, 0.30, 0.30],
            ],
        ],
        dtype=jnp.float32,
    )
    v4_raw = jnp.sum(rp_raw * u4[None, None, :], axis=-1)
    expected = v4_raw - (jnp.mean(v4_raw, axis=-1, keepdims=True) - jnp.mean(u4))
    got = _project_v4_constant_sum(rp_raw, u4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=1.0e-6)
    # Exact constant-sum invariant: sum_s V_s == sum(u4) for every row
    np.testing.assert_allclose(
        np.asarray(jnp.sum(got, axis=-1)),
        np.full((2,), float(jnp.sum(u4)), dtype=np.float32),
        atol=1.0e-6,
    )

    # Multi-utility guard: row 0 homogeneous (projected), row 1 heterogeneous (unprojected)
    u4_alt = jnp.array([1.2, 0.4, -0.2, -1.4], dtype=jnp.float32)
    u4_seat_b44 = jnp.stack(
        [
            jnp.broadcast_to(u4[None, :], (4, 4)),
            jnp.stack([u4, u4_alt, u4, u4_alt], axis=0),
        ],
        axis=0,
    )
    got_mu = _project_v4_constant_sum(rp_raw, u4, u4_seat_b44)
    v4_mu_raw = jnp.sum(rp_raw * u4_seat_b44, axis=-1)
    np.testing.assert_allclose(np.asarray(got_mu[0]), np.asarray(expected[0]), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(got_mu[1]), np.asarray(v4_mu_raw[1]), atol=1.0e-6)

    # Zero horizon-boundary mismatch inside compute_semimdp_gae when v_state == projected boot
    T, B = 2, 2
    actor_seat = jnp.zeros((T, B), dtype=jnp.int32)
    rewards4 = jnp.zeros((T, B, 4), dtype=jnp.float32)
    ds4_pts = jnp.zeros((T, B, 4), dtype=jnp.float32)
    term_done = jnp.zeros((T, B), dtype=jnp.bool_)
    kyoku_done = jnp.zeros((T, B), dtype=jnp.bool_)
    term_rk4 = jnp.zeros((T, B, 4), dtype=jnp.int32)
    v_proj_s0 = jnp.broadcast_to(got[:, 0][None, :], (T, B))
    gae_proj = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_proj_s0,
        q_chosen=v_proj_s0,
        boot_rp_abs=rp_raw,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.95,
        use_q_boost=False,
        boot_v_exp_abs=got,
    )
    # Constant V_s across boundary -> exact 0.0 TD error at truncated horizon!
    np.testing.assert_allclose(np.asarray(gae_proj.adv_td), np.zeros((T, B)), atol=1.0e-6)


def test_rl_loss_adv_clip_pg_denom_and_simbav2_wd_exemption() -> None:
    """Verify adv_eff clipping, skip_bh n_act normalization, and critic.w_sb1/2 WD exemption."""
    assert param_allows_wd("critic.w_sb1") is False
    assert param_allows_wd("critic.w_sb2") is False
    assert param_allows_wd("critic.w_in") is True

    cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    params = init_model_params(cfg, seed=71)
    B = 4
    rng = np.random.default_rng(72)
    tok = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, PUBLIC_WIRE_WIDTH)), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(4):
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k
    lc_all_act = jnp.array([4, 4, 4, 4], dtype=jnp.int32)
    lc_half_forced = jnp.array([4, 4, 1, 1], dtype=jnp.int32)
    old_lp = jnp.full((B, 32), -math.log(4.0), dtype=jnp.float32)
    ema_lp = jnp.full((B, 32), -math.log(4.0) - 0.1, dtype=jnp.float32)
    q_priv = jnp.zeros((B, 32), dtype=jnp.float32)
    hero = jnp.ones((B,), dtype=jnp.bool_)
    common = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": jnp.asarray(desc_bk),
        "chosen_local": jnp.zeros((B,), dtype=jnp.int32),
        "old_logp": old_lp,
        "ema_logp": ema_lp,
        "q_priv": q_priv,
        "hero_mask": hero,
        "rank4_soft_tgt": jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.zeros((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((B, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
    }

    # 1. adv_eff clipped to [-adv_clip, +adv_clip]
    rl_clip = V72RlConfig(
        adv_clip=5.0,
        adv_fixed_scale=1.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
    )
    adv_at_bound = jnp.array([5.0, -5.0, 5.0, -5.0], dtype=jnp.float32)
    adv_outlier = jnp.array([50.0, -50.0, 50.0, -50.0], dtype=jnp.float32)
    l_bound, _ = actor_minibatch_loss(
        params, cfg, rl_clip, legal_counts=lc_all_act, adv_td=adv_at_bound, **common
    )
    l_outlier, _ = actor_minibatch_loss(
        params, cfg, rl_clip, legal_counts=lc_all_act, adv_td=adv_outlier, **common
    )
    assert math.isclose(float(l_bound), float(l_outlier), abs_tol=1.0e-6)

    # 2. skip_bh=True divides both l_pg and l_reg by n_act so forced lc=1 rows don't dilute scale
    rl_skip = V72RlConfig(
        adv_clip=5.0,
        adv_fixed_scale=1.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
    )
    # Duplicate rows 0..1 across all 4 slots so mean over active rows [0,1] == mean over [0,1,2,3]
    dup_idx = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    common_dup = {
        k: (v[dup_idx] if isinstance(v, jax.Array) and v.ndim >= 1 and v.shape[0] == B else v)
        for k, v in common.items()
    }
    adv_dup = jnp.array([0.8, -0.4, 0.8, -0.4], dtype=jnp.float32)
    l_4act, aux_4act = actor_minibatch_loss(
        params, cfg, rl_skip, legal_counts=lc_all_act, adv_td=adv_dup, **common_dup
    )
    l_2act, aux_2act = actor_minibatch_loss(
        params, cfg, rl_skip, legal_counts=lc_half_forced, adv_td=adv_dup, **common_dup
    )
    assert math.isclose(float(aux_4act["loss_pg"]), float(aux_2act["loss_pg"]), abs_tol=1.0e-5)
    assert math.isclose(float(l_4act), float(l_2act), abs_tol=1.0e-5)


if __name__ == "__main__":
    for fn in (
        test_power_law_schedule_g0_exact_values_and_legacy_parity,
        test_fail_closed_startup_guards,
        test_frozen_bc_routing_and_independent_ema_updates,
        test_resume_bundle_preserves_frozen_kl_ref,
        test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock,
        test_new_stage_rejects_stale_non_frozen_kl_ref,
        test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence,
        test_generation_schedule_honors_kl_ema_g0_directly,
        test_shuffled_minibatch_permutation_and_averaged_actor_aux,
        test_periodic_ref_reset_snapshots_actor_p_and_zeros_first_moments,
        test_boot_rp_tot_constant_sum_hyperplane_projection,
        test_rl_loss_adv_clip_pg_denom_and_simbav2_wd_exemption,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print("ALL 12/12 GATE-2A + WAVE-6 RL MATH & SCHEDULE TESTS PASSED", flush=True)
