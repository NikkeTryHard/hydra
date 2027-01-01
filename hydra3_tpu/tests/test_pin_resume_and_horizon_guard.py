"""CPU unit tests for `--pin-resume-gens`, fail-closed horizon guard, and JSONL resume pruning."""

# ruff: noqa: E402
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
from typing import Any

import numpy as np

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import hydra3_tpu.cli.train_rl as train_rl_pkg
from hydra3_tpu.cli.train_rl import (
    _prune_jsonl_from_gen,
    _resolve_stage_target_gens,
    _should_flush_periodic_bundle,
    load_and_verify_resume_bundle,
    parse_args,
    parse_pin_resume_gens,
    save_resume_bundle_atomic,
)
from hydra3_tpu.cli.train_rl.resume_bundle import _pin_resume_bundle_atomic
from hydra3_tpu.cli.train_rl.telemetry_log import log_startup_summary
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.safetensors_io import save_safetensors_numpy


def _parse(*extra: str) -> Any:
    return parse_args(["--tables-dir", "mahcu/assets", "--out-dir", "pin_guard_dummy_out", *extra])


def _assert_raises(exc_cls: type[Exception], match: str, fn: Any) -> None:
    try:
        fn()
    except exc_cls as exc:
        assert (not match) or (match in str(exc)), f"Expected {match!r} in {exc!r}"
        return
    raise AssertionError(f"Expected {exc_cls.__name__} matching {match!r}")


def _load_train_tpu_v72_module() -> Any:
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("_test_train_tpu_v72", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pin_resume_gens_cli_defaults_and_validation() -> None:
    """Verify default-OFF flags, validation, periodic-flush trigger, logging, and re-exports."""
    base = _parse()
    assert base.pin_resume_gens == "" and base.allow_horizon_extend is False
    assert parse_pin_resume_gens("") == frozenset()
    assert parse_pin_resume_gens("   ") == frozenset()
    assert parse_pin_resume_gens("29440, 60928") == frozenset({29440, 60928})
    assert parse_pin_resume_gens(" 29440 , , 60928 ") == frozenset({29440, 60928})

    ok_args = _parse("--pin-resume-gens", " 29440, 60928 ", "--allow-horizon-extend")
    assert ok_args.pin_resume_gens == "29440, 60928" and ok_args.allow_horizon_extend is True
    assert parse_pin_resume_gens(ok_args.pin_resume_gens) == frozenset({29440, 60928})

    for bad in ("0", "-5", "abc", "29440,0", "29440,-1", "29440,xyz"):
        _assert_raises(ValueError, "--pin-resume-gens", lambda b=bad: parse_pin_resume_gens(b))
        _assert_raises(
            ValueError, "--pin-resume-gens", lambda b=bad: _parse("--pin-resume-gens", b)
        )

    pins = frozenset({29440})
    flush = _should_flush_periodic_bundle
    assert flush(29440, save_every=0, target_gens=36864, best_improved=False, pin_resume_gens=pins)
    assert not flush(
        29441, save_every=0, target_gens=36864, best_improved=False, pin_resume_gens=pins
    )
    assert flush(
        100,
        save_every=128,
        target_gens=36864,
        best_improved=False,
        pin_resume_gens=frozenset({100}),
    )
    assert not flush(100, save_every=128, target_gens=36864, best_improved=False)

    tiny_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128)
    skw: dict[str, Any] = {"resolved_opt": "pion", "kcfg": "cpu", "backend": "xla"}
    skw |= {
        "git_sha": "deadbeef",
        "actor_cfg": tiny_cfg,
        "privq_cfg": tiny_cfg,
        "privq_preset": "14m",
    }
    buf_off, buf_on = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_off):
        log_startup_summary(base, V72RlConfig(gens=16), **skw)
    with contextlib.redirect_stdout(buf_on):
        log_startup_summary(ok_args, V72RlConfig(gens=16), **skw)
    assert "pin_gens=" not in buf_off.getvalue() and "pin_gens=29440, 60928" in buf_on.getvalue()

    tmod = _load_train_tpu_v72_module()
    for sym in ("parse_pin_resume_gens", "_resolve_stage_target_gens", "_prune_jsonl_from_gen"):
        assert hasattr(train_rl_pkg, sym) and hasattr(tmod, sym)


def test_save_resume_bundle_atomic_pin_survives_rotation_and_is_immutable() -> None:
    """Verify atomic pinned snapshot survives rotation, skips dot-files/dirs, and is immutable."""
    with tempfile.TemporaryDirectory(prefix="hydra3_pin_bundle_") as td:
        out_dir = Path(td)
        bundle_dir, league_dir = out_dir / "resume_bundle", out_dir / "league"
        league_dir.mkdir(parents=True, exist_ok=True)
        eval_ref = out_dir / "eval_ref.safetensors"
        save_safetensors_numpy(
            eval_ref, {"w": np.full((2, 2), 0.5, dtype=np.float32)}, metadata={"gen": "0"}
        )
        save_safetensors_numpy(
            league_dir / "snap.safetensors",
            {"w": np.full((2, 2), 1.5, dtype=np.float32)},
            metadata={"gen": "50"},
        )
        tv_src = out_dir / "tv_stage.npz"
        np.savez(tv_src, fill=np.asarray([10], dtype=np.int32))

        def _save(gen: int, pin_dir: Path | None = None) -> dict[str, str]:
            val, gs = float(gen), str(gen)

            def _w(off: float) -> dict[str, np.ndarray]:
                return {"w": np.full((2, 2), val + off, dtype=np.float32)}

            opt_d = {"__opt__.step": np.asarray(gen, dtype=np.int64), **_w(0.0)}
            return save_resume_bundle_atomic(
                out_dir=out_dir,
                bundle_dir=bundle_dir,
                model_blobs=[
                    ("actor.latest.safetensors", _w(0.0), {"gen": gs}),
                    ("actor.ema.safetensors", _w(0.25), {"gen": gs}),
                ],
                bundle_only_model_blobs=[("actor.kl_ref.safetensors", _w(0.5), {"gen": gs})],
                opt_blobs=[("actor_opt.safetensors", opt_d, {"gen": gs})],
                ts_dict={
                    "gen": gen,
                    "stage_start_gen": 0,
                    "stage_target_gens": 36864,
                    "league_ckpt_paths": ["league/snap.safetensors"],
                },
                meta_dict={"gen": gen, "from_scratch": False},
                tv_ring_staged_path=tv_src,
                eval_ref_src=eval_ref,
                league_dir=league_dir,
                active_league_paths=["league/snap.safetensors"],
                pin_dir=pin_dir,
            )

        pin_100 = out_dir / "resume_bundle_gen00100"
        hashes_100 = _save(100, pin_dir=pin_100)
        _save(200)
        _save(300)

        assert pin_100.is_dir() and not list(out_dir.glob(".resume_bundle_gen00100.tmp.*"))
        loaded = load_and_verify_resume_bundle(pin_100)
        assert loaded["gen"] == 100 and loaded["file_sha256"] == hashes_100
        req_files = (
            "actor.latest.safetensors",
            "actor.ema.safetensors",
            "actor.kl_ref.safetensors",
            "actor_opt.safetensors",
            "tv_ring_state.npz",
            "eval_ref.safetensors",
            "league/snap.safetensors",
        )
        for req_name in req_files:
            assert loaded["verified_paths"][req_name].is_relative_to(pin_100)

        _save(400, pin_dir=pin_100)
        loaded_after = load_and_verify_resume_bundle(pin_100)
        assert loaded_after["gen"] == 100 and loaded_after["file_sha256"] == hashes_100

        (bundle_dir / ".transient.tmp").write_text("junk", encoding="utf-8")
        (bundle_dir / "league" / ".partial").write_text("junk", encoding="utf-8")
        (bundle_dir / ".hidden_dir").mkdir(exist_ok=True)
        (bundle_dir / ".hidden_dir" / "secret.bin").write_bytes(b"123")
        pin_400 = out_dir / "resume_bundle_gen00400"
        assert _pin_resume_bundle_atomic(bundle_dir, pin_400) is True
        assert _pin_resume_bundle_atomic(bundle_dir, pin_400) is False
        for forbidden in (".transient.tmp", "league/.partial", ".hidden_dir"):
            assert not (pin_400 / forbidden).exists()
        assert load_and_verify_resume_bundle(pin_400)["gen"] == 400


def test_startup_horizon_guard_fail_closed_and_wsd_peak_branch() -> None:
    """Verify _resolve_stage_target_gens fails closed and WSD peak-LR branching has 0% jump."""

    def _res(**overrides: Any) -> int:
        kw: dict[str, Any] = {
            "has_resume_dir": True,
            "same_out_dir_resume": True,
            "do_new_stage_reset": False,
        }
        kw |= {"stage_start_gen": 0, "prev_stage_target_gens": 36864, "bundle_gen": 20480}
        kw |= {"req_gens": 36864, "req_stage_target_gens": 36864, "allow_horizon_extend": False}
        return _resolve_stage_target_gens(**(kw | overrides))

    for req_g in (2560, 20480, 36864):
        assert _res(req_gens=req_g) == 36864
    assert _res(bundle_gen=29440, req_stage_target_gens=0) == 36864
    assert (
        _res(prev_stage_target_gens=0, bundle_gen=1280, req_gens=5120, req_stage_target_gens=0)
        == 5120
    )
    assert _res(do_new_stage_reset=True, req_gens=10000, req_stage_target_gens=10000) == 10000

    ext_kw = {"bundle_gen": 36864, "req_gens": 76294, "req_stage_target_gens": 76294}
    for same_dir in (True, False):
        _assert_raises(
            ValueError,
            "Refusing silent horizon extension",
            lambda sd=same_dir: _res(same_out_dir_resume=sd, **ext_kw),
        )
    _assert_raises(
        ValueError,
        "Refusing to shrink saved stage_target_gens",
        lambda: _res(req_stage_target_gens=10000, allow_horizon_extend=True),
    )
    branch_kw = {"same_out_dir_resume": False, "bundle_gen": 29440, "allow_horizon_extend": True}
    assert _res(req_gens=76294, req_stage_target_gens=76294, **branch_kw) == 76294

    def _cfg(tgt: int) -> V72RlConfig:
        kw: dict[str, Any] = {"gens": tgt, "stage_start_gen": 0, "stage_target_gens": tgt}
        kw |= {"critic_warmup_gens": 24, "lr_warmup_gens": 32, "schedule_mode": "wsd"}
        kw |= {"wsd_stable_frac": 0.80, "lr_min_ratio": 0.20, "actor_lr": 4.0e-5}
        kw |= {"critic_lr": 1.0e-4, "critic_lr_exp": 0.5}
        return V72RlConfig(**kw)

    for s in (generation_schedule(29440, _cfg(36864)), generation_schedule(29441, _cfg(76294))):
        assert math.isclose(float(s["actor_lr"]), 4.0e-5, rel_tol=1.0e-12)
        assert math.isclose(float(s["critic_lr"]), 1.0e-4, rel_tol=1.0e-12)
    s_end, s_jump = generation_schedule(36864, _cfg(36864)), generation_schedule(36865, _cfg(76294))
    assert math.isclose(float(s_jump["actor_lr"]) / float(s_end["actor_lr"]), 5.0, rel_tol=1.0e-9)
    assert math.isclose(
        float(s_jump["critic_lr"]) / float(s_end["critic_lr"]), math.sqrt(5.0), rel_tol=1.0e-9
    )


def test_prune_jsonl_from_gen_removes_uncommitted_rows_atomically() -> None:
    """Verify _prune_jsonl_from_gen removes rows >= start_gen + torn lines cleanly on resume."""
    with tempfile.TemporaryDirectory(prefix="hydra3_prune_jsonl_") as td:
        out_dir = Path(td)
        metrics_p, alerts_p = out_dir / "metrics.jsonl", out_dir / "tpu_alerts.jsonl"
        assert _prune_jsonl_from_gen(metrics_p, 129) == 0

        m_rows = [
            json.dumps({"gen": 127, "loss": 1.1}),
            json.dumps({"gen": 128.0, "loss": 1.0}),
            json.dumps({"gen": 129, "loss": 0.9}),
            json.dumps({"gen": 135, "loss": 0.8}),
            '{"gen": 136, "loss":',
        ]
        metrics_p.write_text("\n".join(m_rows) + "\n", encoding="utf-8")
        assert _prune_jsonl_from_gen(metrics_p, 129) == 3
        kept_m = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines()]
        assert [int(r["gen"]) for r in kept_m] == [127, 128]
        assert not list(out_dir.glob("metrics.jsonl.tmp.*"))

        ino_before = metrics_p.stat().st_ino
        assert _prune_jsonl_from_gen(metrics_p, 129) == 0 and metrics_p.stat().st_ino == ino_before

        a_rows = [
            json.dumps({"level": "YELLOW", "gen": 64, "rule": "ok_keep"}),
            json.dumps({"level": "YELLOW", "iter": 128, "rule": "iter_keep"}),
            json.dumps({"level": "RED", "gen": 129, "rule": "uncommitted_gen"}),
            json.dumps({"level": "YELLOW", "iter": 130, "rule": "uncommitted_iter"}),
        ]
        alerts_p.write_text("\n".join(a_rows) + "\n", encoding="utf-8")
        assert _prune_jsonl_from_gen(alerts_p, 129) == 2
        kept_a = [json.loads(ln) for ln in alerts_p.read_text(encoding="utf-8").splitlines()]
        assert [r["rule"] for r in kept_a] == ["ok_keep", "iter_keep"]

        assert (
            _prune_jsonl_from_gen(alerts_p, 1) == 2 and alerts_p.read_text(encoding="utf-8") == ""
        )


if __name__ == "__main__":
    test_pin_resume_gens_cli_defaults_and_validation()
    test_save_resume_bundle_atomic_pin_survives_rotation_and_is_immutable()
    test_startup_horizon_guard_fail_closed_and_wsd_peak_branch()
    test_prune_jsonl_from_gen_removes_uncommitted_rows_atomically()
    print("ALL PIN-RESUME, HORIZON-GUARD, AND JSONL-PRUNE TESTS PASSED!")
