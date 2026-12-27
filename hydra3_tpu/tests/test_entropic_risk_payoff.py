"""CPU-only unit tests for opt-in entropic risk payoff tilt (--entropic-risk-beta).

Covers Lean #158 (`entropic_risk_tilt_order_and_avoid4_monotone` / Fei & Xu arXiv:2405.02724):
- Bit-exact identity at beta=0.0 (and |beta| < 1e-7) across all utility modes.
- Exact mean/std preservation, strict descending rank order, and closed-form 4th-avoidance
  ratio `(1 + r^2 + r^4) / r^9` (`r = exp(beta / 5)`) to < 1e-12 in FP64.
- Validation bounds (finite, |beta| <= 5.0) and mutual exclusion with multi_utility_mix.
- Hydra3TpuTrainer propagation to u4_np, device u4, TerminalVerifiedRing, and set_aivat_u4.
- CLI argparse wiring in `train_tpu_v72.py`.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import contextlib
import importlib.util
import math
import re
import sys
import tempfile
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

_TPU_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

# Allow running under `.pixi/envs/default/bin/pytest` (which has numpy/jax/pytest but not
# safetensors) while using real `safetensors` whenever installed (e.g. pyenv Python 3.12).
if importlib.util.find_spec("safetensors") is None and "safetensors" not in sys.modules:
    _st_mod = types.ModuleType("safetensors")
    _st_np_mod = types.ModuleType("safetensors.numpy")
    _st_mod.__dict__["safe_open"] = None
    _st_mod.__dict__["numpy"] = _st_np_mod
    _st_np_mod.__dict__["load_file"] = None
    _st_np_mod.__dict__["save_file"] = None
    sys.modules["safetensors"] = _st_mod
    sys.modules["safetensors.numpy"] = _st_np_mod

from hydra3_tpu.config import (
    UtilityMode,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
    payoff_vector_f64,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer

_TRAIN_SCRIPT_PATH = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
_CACHED_TRAIN_MOD: Any | None = None


@contextlib.contextmanager
def _assert_raises(exc_type: type[BaseException], *, match: str | None = None) -> Iterator[None]:
    try:
        yield
    except exc_type as exc:
        if match is not None and re.search(match, str(exc)) is None:
            raise AssertionError(
                f"Expected {exc_type.__name__} matching {match!r}, got {str(exc)!r}"
            ) from exc
    else:
        raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _load_train_tpu_v72_module() -> Any:
    global _CACHED_TRAIN_MOD
    if _CACHED_TRAIN_MOD is not None:
        return _CACHED_TRAIN_MOD
    spec = importlib.util.spec_from_file_location("train_tpu_v72_er_test", _TRAIN_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHED_TRAIN_MOD = mod
    return mod


def test_beta_zero_bit_exact_across_all_utility_modes() -> None:
    """beta=0.0 (and |beta| < 1e-7) must be bit-exact identical to base vectors across all modes."""
    expected: list[tuple[UtilityMode, float, list[float]]] = [
        ("arena", 8.5, [1.0, 0.6, 0.0, -1.2]),
        ("tenhou", 8.5, [1.0, 0.5, 0.0, -8.5 / 6.0]),
        ("tenhou", 9.0, [1.0, 0.5, 0.0, -9.0 / 6.0]),
        ("mean_rank", 8.5, [1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0]),
        ("chase1", 8.5, [1.35, 0.35, -0.35, -1.35]),
        ("avoid4", 8.5, [0.85, 0.55, 0.15, -1.55]),
    ]
    for mode, lam, vals in expected:
        ref_f32 = np.array(vals, dtype=np.float32)
        ref_f64 = np.array(vals, dtype=np.float64)
        for beta in (0.0, -0.0, 5.0e-8, -5.0e-8):
            got_f32 = payoff_vector(mode, lam, entropic_risk_beta=beta)
            got_f64 = payoff_vector_f64(mode, lam, entropic_risk_beta=beta)
            assert isinstance(got_f32, np.ndarray)
            assert got_f32.dtype == np.float32 and got_f32.shape == (4,)
            assert np.array_equal(got_f32, ref_f32)
            assert np.array_equal(got_f32.view(np.uint32), ref_f32.view(np.uint32))
            assert got_f64.dtype == np.float64 and got_f64.shape == (4,)
            assert np.array_equal(got_f64.view(np.uint64), ref_f64.view(np.uint64))


def test_entropic_risk_tilt_moments_order_and_lean158_closed_form() -> None:
    """Verify exact mean=+0.10, std=sqrt(0.69), strict rank order, and Lean #158 avoid4 ratio."""
    betas = (-0.8, -0.4, 0.0, 0.4, 0.8)
    expected_2dp = (9.51, 5.30, 3.00, 1.73, 1.01)
    target_mean = 0.10
    target_std = math.sqrt(0.69)

    prev_ratio = float("inf")
    for beta, exp_2dp in zip(betas, expected_2dp, strict=True):
        u64 = payoff_vector_f64("arena", entropic_risk_beta=beta)
        u32 = payoff_vector("arena", entropic_risk_beta=beta)

        assert u64.dtype == np.float64 and u64.shape == (4,)
        assert u32.dtype == np.float32 and u32.shape == (4,)
        assert np.array_equal(u32.view(np.uint32), u64.astype(np.float32).view(np.uint32))

        assert abs(float(u64.mean()) - target_mean) < 1.0e-12
        assert abs(float(u64.std()) - target_std) < 1.0e-12
        assert float(u64[0]) > float(u64[1]) > float(u64[2]) > float(u64[3])
        assert float(u32[0]) > float(u32[1]) > float(u32[2]) > float(u32[3])

        r = math.exp(beta / 5.0)
        lean158_ratio = (1.0 + r**2 + r**4) / (r**9)
        ratio_f64 = float((u64[2] - u64[3]) / (u64[0] - u64[1]))
        ratio_f32 = (float(u32[2]) - float(u32[3])) / (float(u32[0]) - float(u32[1]))

        assert abs(ratio_f64 - lean158_ratio) < 1.0e-12
        assert round(ratio_f64, 2) == exp_2dp
        assert abs(ratio_f32 - lean158_ratio) < 2.0e-6
        assert abs(float(u32.mean()) - target_mean) < 1.0e-6
        assert abs(float(u32.std()) - target_std) < 1.0e-6
        assert ratio_f64 < prev_ratio
        prev_ratio = ratio_f64


def test_entropic_risk_tilt_other_modes_preserve_moments_and_order() -> None:
    """Affine moment matching and strict descending order hold across every utility mode."""
    all_modes: tuple[UtilityMode, ...] = ("arena", "tenhou", "mean_rank", "chase1", "avoid4")
    for mode in all_modes:
        u0 = payoff_vector_f64(mode, entropic_risk_beta=0.0)
        for beta in (-5.0, -0.6, 0.6, 5.0):
            u_b = payoff_vector_f64(mode, entropic_risk_beta=beta)
            assert np.all(np.isfinite(u_b))
            assert abs(float(u_b.mean()) - float(u0.mean())) < 1.0e-12
            assert abs(float(u_b.std()) - float(u0.std())) < 1.0e-12
            assert float(u_b[0]) > float(u_b[1]) > float(u_b[2]) > float(u_b[3])


def test_validation_rejects_bad_beta_and_multi_utility_mix() -> None:
    """Reject NaN/Inf, |beta| > 5.0, and non-zero beta combined with multi_utility_mix."""
    for bad_beta in (float("nan"), float("inf"), float("-inf"), 5.0001, -5.0001, 10.0, -10.0):
        with _assert_raises(ValueError, match="entropic_risk_beta"):
            payoff_vector("arena", entropic_risk_beta=bad_beta)
        with _assert_raises(ValueError, match="entropic_risk_beta"):
            payoff_vector_f64("arena", entropic_risk_beta=bad_beta)
        with _assert_raises(ValueError, match="entropic_risk_beta"):
            V72RlConfig(entropic_risk_beta=bad_beta)

    # Boundary |beta| == 5.0 is valid
    assert V72RlConfig(entropic_risk_beta=-5.0).entropic_risk_beta == -5.0
    assert V72RlConfig(entropic_risk_beta=5.0).entropic_risk_beta == 5.0

    # Default is 0.0 and compatible with multi_utility_mix
    cfg_def = V72RlConfig()
    assert cfg_def.entropic_risk_beta == 0.0
    cfg_mu = V72RlConfig(multi_utility_mix="arena:0.5,avoid4:0.5", entropic_risk_beta=0.0)
    assert cfg_mu.entropic_risk_beta == 0.0

    # Non-zero entropic_risk_beta + multi_utility_mix must fail closed
    for nz_beta in (-0.4, 0.4, 1.0e-9, -1.0e-9):
        with _assert_raises(ValueError, match="multi_utility_mix"):
            V72RlConfig(multi_utility_mix="arena:0.5,avoid4:0.5", entropic_risk_beta=nz_beta)


def test_trainer_wires_entropic_risk_u4_to_device_tv_and_aivat() -> None:
    """Hydra3TpuTrainer propagates entropic_risk_beta into u4_np, u4, TV ring, and set_aivat_u4."""

    class _MockAivatPool:
        def __init__(self) -> None:
            self.v28_args: tuple[bool, str] | None = None
            self.aivat_u4: np.ndarray | None = None

        def set_aivat_v28(self, enabled: bool, ckpt: str) -> None:
            self.v28_args = (bool(enabled), str(ckpt))

        def set_aivat_u4(self, u4: np.ndarray) -> None:
            self.aivat_u4 = np.asarray(u4, dtype=np.float32).copy()

    acfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    qcfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    for beta in (0.0, -0.4):
        rl_cfg = V72RlConfig(
            batch_per_cohort=4,
            num_cohorts=1,
            horizon=4,
            entropic_risk_beta=beta,
            tv_critic_slots=2,
            tv_critic_cap=256,
            tv_batch_size=32,
            tv_min_fill=32,
            aivat_v28=True,
        )
        tr = Hydra3TpuTrainer(acfg, qcfg, rl_cfg, auto_warmup_compile=False)
        try:
            exp = payoff_vector("arena", entropic_risk_beta=beta)
            assert np.array_equal(tr.u4_np.view(np.uint32), exp.view(np.uint32))
            assert np.array_equal(
                np.asarray(tr.u4, dtype=np.float32).view(np.uint32), exp.view(np.uint32)
            )
            assert tr._tv_ring is not None
            assert np.array_equal(tr._tv_ring.u4.view(np.uint32), exp.view(np.uint32))
            mock_pool = _MockAivatPool()
            tr._configure_pool_vr3(mock_pool)
            assert mock_pool.v28_args == (True, "")
            assert mock_pool.aivat_u4 is not None
            assert np.array_equal(mock_pool.aivat_u4.view(np.uint32), exp.view(np.uint32))
        finally:
            tr.close()


def test_train_tpu_v72_cli_argparse_entropic_risk_beta(tmp_path: Path | None = None) -> None:
    """Verify train_tpu_v72.parse_args defaults to 0.0, parses -0.4, and rejects bad combos."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory(prefix="test_entropic_risk_") as td:
            test_train_tpu_v72_cli_argparse_entropic_risk_beta(Path(td))
        return

    tmod = _load_train_tpu_v72_module()
    base_argv = ["--tables-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")]

    args_def = tmod.parse_args(base_argv)
    assert args_def.entropic_risk_beta == 0.0

    args_neg = tmod.parse_args([*base_argv, "--entropic-risk-beta", "-0.4"])
    assert args_neg.entropic_risk_beta == -0.4

    args_mu_ok = tmod.parse_args(
        [*base_argv, "--multi-utility-mix", "arena:0.5,avoid4:0.5", "--entropic-risk-beta", "0.0"]
    )
    assert args_mu_ok.entropic_risk_beta == 0.0

    for bad_str in ("nan", "inf", "-inf", "5.5", "-5.5"):
        with _assert_raises(ValueError, match="entropic-risk-beta"):
            tmod.parse_args([*base_argv, f"--entropic-risk-beta={bad_str}"])

    with _assert_raises(ValueError, match="multi-utility-mix"):
        tmod.parse_args(
            [
                *base_argv,
                "--entropic-risk-beta",
                "-0.4",
                "--multi-utility-mix",
                "arena:0.5,avoid4:0.5",
            ]
        )


if __name__ == "__main__":
    for _fn in (
        test_beta_zero_bit_exact_across_all_utility_modes,
        test_entropic_risk_tilt_moments_order_and_lean158_closed_form,
        test_entropic_risk_tilt_other_modes_preserve_moments_and_order,
        test_validation_rejects_bad_beta_and_multi_utility_mix,
        test_trainer_wires_entropic_risk_u4_to_device_tv_and_aivat,
        test_train_tpu_v72_cli_argparse_entropic_risk_beta,
    ):
        _fn()
        print(f"PASS: {_fn.__name__}", flush=True)
    print("ALL 6/6 ENTROPIC RISK PAYOFF TESTS PASSED", flush=True)
