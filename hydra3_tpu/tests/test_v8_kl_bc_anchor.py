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

from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.optim import generation_schedule, update_ema
from hydra3_tpu.safetensors_io import (
    init_model_params,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer, _kl_ema_for_gen, make_initial_train_state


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


if __name__ == "__main__":
    for fn in (
        test_power_law_schedule_g0_exact_values_and_legacy_parity,
        test_fail_closed_startup_guards,
        test_frozen_bc_routing_and_independent_ema_updates,
        test_resume_bundle_preserves_frozen_kl_ref,
        test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock,
        test_new_stage_rejects_stale_non_frozen_kl_ref,
        test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print("ALL 7/7 GATE-2A KL-BC ANCHOR TESTS PASSED", flush=True)
