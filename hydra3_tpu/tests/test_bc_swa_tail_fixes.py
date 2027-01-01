"""Fast CPU tests for BC SWA snapshot cap, partial-tail LR scaling, and window accounting."""

# ruff: noqa: E402
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu"))

from hydra3_tpu.cli.train_bc.config import build_model_configs, wsd_step_schedules_bc
from hydra3_tpu.cli.train_bc.runner import main as run_bc_main
from hydra3_tpu.cli.train_bc.state import init_bc_train_state
from hydra3_tpu.cli.train_bc.swa_utils import SwaTracker, compute_partial_batch_lr_scale
from hydra3_tpu.cli.train_bc.types import BcTrainConfig
from hydra3_tpu.safetensors_io import (
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
)


def test_swa_finalize_caps_at_num_snapshots_and_handles_early_stop() -> None:
    """Finalize never appends a (K+1)th snap on overshoot, yet still captures early-stop tails."""
    actor_cfg, _ = build_model_configs(preset="5m_clean", wire_version=6)
    bc_cfg = BcTrainConfig(
        preset="5m_clean", wire_version=6, batch_size=4, grad_accum=2, train_privq=False
    )
    base_state = init_bc_train_state(actor_cfg, None, bc_cfg, seed=77, device=jax.devices()[0])
    base_np = params_to_numpy_f32(base_state.actor_params)

    with tempfile.TemporaryDirectory(prefix="hydra3_bc_swa_cap_") as td:
        root = Path(td)
        # Case 1: All 5 scheduled snapshots captured by step 305176; partial extra step 305177.
        ov_dir = root / "overshoot"
        ov_dir.mkdir()
        tr = SwaTracker(ov_dir, target_steps=305176, num_snapshots=5, tail_frac=0.04)
        assert len(tr.target_steps_list) == 5 and tr.target_steps_list[-1] == 305176
        snaps: list[dict[str, np.ndarray]] = []
        for idx, st_step in enumerate(tr.target_steps_list):
            assert tr.should_capture(st_step)
            p_np = {
                k: np.ascontiguousarray(v * np.float32(0.96 + 0.02 * idx), np.float32)
                for k, v in base_np.items()
            }
            snaps.append(p_np)
            p_j = {k: jnp.asarray(v) for k, v in p_np.items()}
            tr.capture(
                p_j, actor_cfg, bc_cfg, git_sha="deadbeef", step=st_step, total_decisions=idx
            )
            assert not tr.should_capture(st_step)
        assert len(tr.saved_paths) == 5

        # Overshoot finalize at step 305177 with poisoned weights MUST NOT append a 6th snapshot.
        poison = {k: jnp.asarray(v * np.float32(100.0)) for k, v in base_np.items()}
        out_ov = tr.finalize(
            poison, actor_cfg, bc_cfg, git_sha="deadbeef", step=305177, total_decisions=171
        )
        assert out_ov == ov_dir / "actor.swa.safetensors" and len(tr.saved_paths) == 5
        assert not (ov_dir / "actor.swa_k05_step305177.safetensors").exists()
        assert load_safetensors_metadata(out_ov)["swa_num_snapshots"] == "5"
        rel_np = params_to_numpy_f32(load_safetensors_params(out_ov, actor_cfg, strict=True))
        for k in base_np:
            stacked = np.stack([sd[k].astype(np.float64) for sd in snaps], axis=0)
            exp = np.ascontiguousarray(np.mean(stacked, axis=0, dtype=np.float64), dtype=np.float32)
            assert np.array_equal(rel_np[k], exp), f"Overshoot leaked into SWA key {k}"

        # Case 2: Early stop with < num_snapshots captured MUST still append the final step.
        early_dir = root / "early"
        early_dir.mkdir()
        tr_e = SwaTracker(early_dir, target_steps=305176, num_snapshots=5, tail_frac=0.04)
        for st_step in tr_e.target_steps_list[:2]:
            tr_e.capture(
                base_state.actor_params,
                actor_cfg,
                bc_cfg,
                git_sha="dead",
                step=st_step,
                total_decisions=st_step,
            )
        end_step = tr_e.target_steps_list[1] + 1
        out_e = tr_e.finalize(
            base_state.actor_params,
            actor_cfg,
            bc_cfg,
            git_sha="dead",
            step=end_step,
            total_decisions=end_step,
        )
        assert out_e == early_dir / "actor.swa.safetensors" and len(tr_e.saved_paths) == 3
        assert (early_dir / f"actor.swa_k02_step{end_step}.safetensors").is_file()
        assert load_safetensors_metadata(out_e)["swa_num_snapshots"] == "3"


def test_compute_partial_batch_lr_scale() -> None:
    """Verify partial-tail LR scaling on masked tail, full, oversized, and zero batches."""
    assert math.isclose(compute_partial_batch_lr_scale(171, 8192), 171.0 / 8192.0, abs_tol=1e-12)
    assert math.isclose(compute_partial_batch_lr_scale(171, 8192), 0.0208740234375, abs_tol=1e-12)
    assert compute_partial_batch_lr_scale(8192, 8192) == 1.0
    assert compute_partial_batch_lr_scale(9000, 8192) == 1.0
    assert compute_partial_batch_lr_scale(0, 8192) == 0.0
    assert compute_partial_batch_lr_scale(-4, 8192) == 0.0
    assert compute_partial_batch_lr_scale(171, 0) == 0.0


def test_runner_tail_lr_scaling_and_non_log_swa_window_retention() -> None:
    """Verify runner scales tail LR by active/global_batch and keeps window stats across SWA."""
    with tempfile.TemporaryDirectory(prefix="hydra3_bc_tail_runner_") as td:
        out_dir = Path(td)
        # global_batch=8, budget=27 -> 4 steps (8 + 8 + 8 + 3). log_every=4 logs steps 1 and 4;
        # SWA captures steps 2, 3 (non-log) and 4. Step 4 window spans 3 steps = 19 decisions.
        argv = (
            f"--synthetic-bench --out-dir={out_dir} --preset=5m_clean --wire-version=6 "
            "--batch-size=4 --grad-accum=2 --no-train-privq --max-active-decisions=27 "
            "--swa-snapshots=3 --swa-tail-frac=0.5 --log-every=4 --save-every=0"
        ).split()
        assert run_bc_main(argv) == 0
        recs = [
            json.loads(line)
            for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(recs) == 2 and recs[0]["step"] == 1 and recs[0]["decisions"] == 8
        assert recs[1]["step"] == 4 and recs[1]["decisions"] == 27

        bc_cfg = BcTrainConfig(
            preset="5m_clean", wire_version=6, batch_size=4, grad_accum=2, train_privq=False
        )
        base_a_lr_4, _, _ = wsd_step_schedules_bc(bc_cfg, 4, 4)
        assert math.isclose(recs[1]["actor_lr"], base_a_lr_4 * (3.0 / 8.0), rel_tol=1e-6)
        avg_dec = recs[1]["window_dec_per_sec"] * recs[1]["step_ms"] / 1000.0
        assert math.isclose(avg_dec, 19.0 / 3.0, rel_tol=0.05), f"Window wiped: {avg_dec:.3f}"
        swa_meta = load_safetensors_metadata(out_dir / "actor.swa.safetensors")
        assert swa_meta["swa_num_snapshots"] == "3"


if __name__ == "__main__":
    for _fn in (
        test_swa_finalize_caps_at_num_snapshots_and_handles_early_stop,
        test_compute_partial_batch_lr_scale,
        test_runner_tail_lr_scaling_and_non_log_swa_window_retention,
    ):
        _fn()
        print(f"PASS {_fn.__name__}", flush=True)
