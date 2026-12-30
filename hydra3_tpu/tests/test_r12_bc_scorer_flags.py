"""Fast CPU unit tests for BC scorer flags and candidate-overflow telemetry."""

# ruff: noqa: E402
from __future__ import annotations

import contextlib
import functools
import gc
import io
import json
import os
import sys
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parents[2]
os.environ.update({"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""})
for _ek, _ev in (
    ("JAX_COMPILATION_CACHE_DIR", str(REPO / ".pixi/jax-cache-tpu-v1")),
    ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
    ("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"),
    ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"),
):
    os.environ.setdefault(_ek, _ev)
if str(REPO / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu"))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.cli.train_bc.args import parse_args
from hydra3_tpu.cli.train_bc.checkpoint import (
    build_bc_ckpt_metadata,
    save_bc_checkpoint,
    save_swa_snapshot_checkpoint,
)
from hydra3_tpu.cli.train_bc.config import build_model_configs, build_run_configs_from_args
from hydra3_tpu.cli.train_bc.loader import make_synthetic_batch_np
from hydra3_tpu.cli.train_bc.log_utils import (
    PQ_METRIC_KEYS,
    accumulate_nf_metric,
    materialize_metrics,
)
from hydra3_tpu.cli.train_bc.runner import main as run_bc_main
from hydra3_tpu.cli.train_bc.swa_utils import (
    average_swa_safetensors,
    fetch_next_device_batch_budgeted,
    resolve_cand_overflow_total,
)
from hydra3_tpu.cli.train_bc.types import BcTrainConfig
from hydra3_tpu.config import infer_model_cfg_from_ckpt
from hydra3_tpu.ext.eval_ext.config import AIVAT_CHANNELS, ExtEvalConfig
from hydra3_tpu.ext.eval_ext.pass_runner import _EvalPassRunner
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_metadata
from hydra3_tpu.trainer.constants_sampling import _FN_KWARG_CACHE, _fn_accepts_kwarg
from safetensors import safe_open as st_safe_open


def _assert_val_err(fn: Any, *args: Any, **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn}")


def _infer_ckpt(path: Path, meta: dict[str, str]) -> Any:
    with st_safe_open(str(path), framework="numpy") as f:
        keys = list(f.keys())
        shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in keys}
    return infer_model_cfg_from_ckpt(keys, shapes, metadata=meta)


def _mk_cfgs(pre_rms: bool, fp32_h: bool, hlg: str = "legacy_24k") -> tuple[Any, Any, Any]:
    a_cfg, q_cfg = build_model_configs(
        preset="4m_nogru", enable_scorer_pre_rmsnorm=pre_rms, scorer_fp32_head=fp32_h
    )
    bc_cfg = BcTrainConfig(
        preset="4m_nogru",
        max_events=96,
        enable_scorer_pre_rmsnorm=pre_rms,
        scorer_fp32_head=fp32_h,
        hlgauss_mode=hlg,
        train_privq=False,
    )
    return a_cfg, q_cfg, bc_cfg


def test_cli_scorer_flags_default_off_and_per_tile_fail_closed() -> None:
    """Scorer flags default OFF, toggle via BooleanOptionalAction, and reject `per_tile`."""
    ns0 = parse_args([])
    assert ns0.scorer_pre_rmsnorm is False and ns0.scorer_fp32_head is False
    ns1 = parse_args(["--scorer-pre-rmsnorm", "--scorer-fp32-head"])
    assert ns1.scorer_pre_rmsnorm is True and ns1.scorer_fp32_head is True
    pt_off = ["--readout-mode=per_tile", "--no-scorer-pre-rmsnorm", "--no-scorer-fp32-head"]
    assert parse_args(pt_off).readout_mode == "per_tile"
    for bad in ("--scorer-pre-rmsnorm", "--scorer-fp32-head"):
        _assert_val_err(parse_args, ["--readout-mode=per_tile", bad])
    _assert_val_err(
        parse_args, ["--readout-mode=per_tile", "--scorer-pre-rmsnorm", "--scorer-fp32-head"]
    )


def test_build_model_configs_isolates_privq_false() -> None:
    """`build_model_configs` sets Actor scorer flags while keeping BOTH `False` on `privq_cfg`."""
    for pre_rms, fp32_h in ((False, False), (True, False), (False, True), (True, True)):
        a_cfg, q_cfg, _ = _mk_cfgs(pre_rms, fp32_h)
        assert a_cfg.enable_scorer_pre_rmsnorm is pre_rms and a_cfg.scorer_fp32_head is fp32_h
        assert q_cfg.enable_scorer_pre_rmsnorm is False and q_cfg.scorer_fp32_head is False
    ns = parse_args(["--preset=4m_nogru", "--scorer-pre-rmsnorm", "--scorer-fp32-head"])
    a_cfg, q_cfg, bc_cfg = build_run_configs_from_args(ns)
    assert a_cfg.enable_scorer_pre_rmsnorm is True and a_cfg.scorer_fp32_head is True
    assert bc_cfg.enable_scorer_pre_rmsnorm is True and bc_cfg.scorer_fp32_head is True
    assert q_cfg.enable_scorer_pre_rmsnorm is False and q_cfg.scorer_fp32_head is False


def test_bc_ckpt_metadata_and_max_events_override_roundtrip() -> None:
    """`save_bc_checkpoint` preserves scorer keys even with `--max-events 96` (`cfg_for_save=None`)."""
    mkw: dict[str, Any] = {
        "git_sha": "deadbeef",
        "step": 10,
        "total_decisions": 40,
        "is_ema": False,
        "ema_kind": "latest",
    }
    with tempfile.TemporaryDirectory(prefix="hydra3_r12_sc_ckpt_") as td:
        tmp = Path(td)
        for pre_rms, fp32_h in ((False, False), (True, False), (False, True), (True, True)):
            a_cfg, q_cfg, bc_cfg = _mk_cfgs(pre_rms, fp32_h)
            meta_a = build_bc_ckpt_metadata(cfg=a_cfg, bc_cfg=bc_cfg, **mkw)
            assert (meta_a.get("enable_scorer_pre_rmsnorm") == "true") is pre_rms
            assert (meta_a.get("scorer_fp32_head") == "true") is fp32_h
            p_out = tmp / f"actor_{int(pre_rms)}_{int(fp32_h)}.safetensors"
            ap = init_model_params(a_cfg, seed=7)
            save_bc_checkpoint(p_out, ap, a_cfg, bc_cfg, compute_canary=False, **mkw)
            smeta = load_safetensors_metadata(p_out)
            assert smeta["max_events"] == "96" and _infer_ckpt(p_out, smeta) == a_cfg
            assert ("enable_scorer_pre_rmsnorm" in smeta) is pre_rms
            assert ("scorer_fp32_head" in smeta) is fp32_h
            if pre_rms and fp32_h:
                q_out = tmp / "privq.safetensors"
                qp = init_model_params(q_cfg, seed=9)
                save_bc_checkpoint(q_out, qp, q_cfg, bc_cfg, compute_canary=False, **mkw)
                qm = load_safetensors_metadata(q_out)
                assert "enable_scorer_pre_rmsnorm" not in qm and "scorer_fp32_head" not in qm


def test_swa_preserves_scorer_metadata_and_rejects_mismatches() -> None:
    """`average_swa_safetensors` preserves matching metadata and fails closed on mismatches."""
    with tempfile.TemporaryDirectory(prefix="hydra3_r12_sc_swa_") as td:
        tmp = Path(td)

        def _snap(name: str, pre_rms: bool, fp32_h: bool, hlg: str, seed: int) -> tuple[Path, Any]:
            a_cfg, _, bc_cfg = _mk_cfgs(pre_rms, fp32_h, hlg)
            sub = tmp / name
            sub.mkdir(parents=True, exist_ok=True)
            ap = init_model_params(a_cfg, seed=seed)
            return save_swa_snapshot_checkpoint(
                sub,
                snapshot_idx=0,
                actor_params=ap,
                actor_cfg=a_cfg,
                bc_cfg=bc_cfg,
                git_sha="cafebabe",
                step=10 + seed,
                total_decisions=40,
            ), a_cfg

        s0, cfg_tt = _snap("tt0", True, True, "open_tail_10k", 1)
        s1, _ = _snap("tt1", True, True, "open_tail_10k", 2)
        swa_out = tmp / "actor.swa.safetensors"
        meta = average_swa_safetensors([s0, s1], swa_out, actor_cfg=cfg_tt, compute_canary=True)
        assert meta["enable_scorer_pre_rmsnorm"] == "true" and meta["scorer_fp32_head"] == "true"
        assert meta["hlgauss_mode"] == "open_tail_10k" and _infer_ckpt(swa_out, meta) == cfg_tt
        for nm, pr, fp, hl, sd in (
            ("ft", False, True, "open_tail_10k", 3),
            ("tf", True, False, "open_tail_10k", 4),
            ("leg", True, True, "legacy_24k", 5),
        ):
            bad_p = _snap(nm, pr, fp, hl, sd)[0]
            _assert_val_err(
                average_swa_safetensors, [s0, bad_p], tmp / "bad.safetensors", actor_cfg=cfg_tt
            )


def test_cand_overflow_telemetry_bc_and_eval_ext() -> None:
    """Verify BC banner/batch/metrics `cand_overflow_count` and `_EvalPassRunner` `cand_overflow_total`."""
    assert resolve_cand_overflow_total(SimpleNamespace(cand_overflow_total=lambda: 11), 3) == 11
    assert resolve_cand_overflow_total(SimpleNamespace(), 5) == 5
    assert resolve_cand_overflow_total(None, 2) == 2

    a_cfg, _, bc_cfg = _mk_cfgs(False, False)
    raw = make_synthetic_batch_np(np.random.default_rng(3), 4, wire_version=6, max_events=96)
    raw["cand_overflow_count"] = 4
    pkt, hit_cap = fetch_next_device_batch_budgeted(
        0,
        args=SimpleNamespace(synthetic_bench=False),
        max_steps=1,
        max_active_decisions=0,
        total_decisions=0,
        synth_dev_slots=[],
        synth_ev_trunc_counts=[],
        pf=SimpleNamespace(pop_batch=lambda: raw),
        bc_cfg=bc_cfg,
        actor_cfg=a_cfg,
        actor_bc_cfg=bc_cfg,
        device=jax.devices()[0],
    )
    assert pkt is not None and pkt.cand_overflow_count == 4 and hit_cap is False

    with tempfile.TemporaryDirectory(prefix="hydra3_r12_sc_run_") as td:
        out_dir, buf = Path(td), io.StringIO()
        argv = (
            f"--synthetic-bench --out-dir={out_dir} --preset=4m_nogru --wire-version=6 "
            "--batch-size=4 --grad-accum=1 --no-train-privq --max-steps=1 --log-every=1 "
            "--save-every=0 --scorer-pre-rmsnorm --scorer-fp32-head"
        ).split()
        with contextlib.redirect_stdout(buf):
            assert run_bc_main(argv) == 0
        txt = buf.getvalue()
        assert "sc_rms=1 sc_fp32=1" in txt and "cand_overflow=0" in txt
        recs = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text().splitlines() if ln]
        assert len(recs) == 1 and recs[0]["cand_overflow_count"] == 0
        meta = load_safetensors_metadata(out_dir / "actor.latest.safetensors")
        assert meta["enable_scorer_pre_rmsnorm"] == "true" and meta["scorer_fp32_head"] == "true"

    harvest = {
        "quads_1v3_p": np.full((1, 4), 0.25),
        "quads_1v3_score": np.array([25000.0]),
        "quads_1v3_cv": np.zeros((1, AIVAT_CHANNELS)),
        "games_finished": 4,
    }
    p_cfg = ExtEvalConfig("__synthetic__", "v72", "__synthetic__", games=4, bidirectional=False)
    for extra, exp_ovf in (({"cand_overflow_total": lambda: 7}, 7), ({}, 0)):
        r = object.__new__(_EvalPassRunner)
        r.eval_pool = SimpleNamespace(get_finished_quad_aivat_and_combat=lambda: harvest, **extra)
        r.cfg, r.pass_cfg, r.cohort_done, r.expected_games = p_cfg, p_cfg, [True], 4
        r.ticks, r.eff_max_ticks, r.eval_wall_s = 1, 100, 0.5
        r.cohort_b, r.n_cohorts, r.buckets = 4, 1, (4,)
        r.tpu_info, r.pass_replay_logger = SimpleNamespace(chip_name="cpu"), None
        assert r._harvest_and_summarize()["cand_overflow_total"] == exp_ovf


def test_bc_window_nonfinite_accumulation_and_stale_privq_clear() -> None:
    """Verify window nonfinite device accumulation catches mid-window spikes and clears stale PrivQ."""
    win_a: jax.Array | None = None
    win_c: jax.Array | None = None
    for s in range(1, 101):
        m_step = {"ce": jnp.float32(1.0), "actor_nf": jnp.float32(1.0 if s == 3 else 0.0)}
        win_a = accumulate_nf_metric(win_a, m_step, "actor_nf")
    for p in range(1, 6):
        pq_step = {
            "q_ce": jnp.float32(0.8),
            "q_mse": jnp.float32(0.1),
            "v_ce": jnp.float32(0.7),
            "v_hlg": jnp.float32(0.2),
            "critic_gn": jnp.float32(0.5),
            "critic_nf": jnp.float32(1.0 if p == 2 else 0.0),
        }
        win_c = accumulate_nf_metric(win_c, pq_step, "critic_nf")

    last_pq_host = dict.fromkeys(PQ_METRIC_KEYS, 0.0)
    m_step100 = {"ce": jnp.float32(0.9), "actor_nf": jnp.float32(0.0)}
    pq_step5 = {k: jnp.float32(0.5 if k != "critic_nf" else 0.0) for k in PQ_METRIC_KEYS}
    res1 = materialize_metrics(
        m_step100,
        pq_step5,
        compact_privq=True,
        last_pq_host=last_pq_host,
        win_actor_nf_dev=win_a,
        win_critic_nf_dev=win_c,
    )
    assert res1["actor_nf"] == 1.0 and res1["critic_nf"] == 1.0
    assert res1["q_ce"] == 0.5 and last_pq_host["critic_nf"] == 1.0

    # Next window: no PrivQ drained (`pq_m_dev=None`, `win_critic_nf_dev=None`) must clear `critic_nf`.
    res2 = materialize_metrics(
        m_step100,
        None,
        compact_privq=True,
        last_pq_host=last_pq_host,
        win_actor_nf_dev=jnp.float32(0.0),
        win_critic_nf_dev=None,
    )
    assert res2["actor_nf"] == 0.0 and res2["critic_nf"] == 0.0 and res2["q_ce"] == 0.5

    # Backward-compatible caller without `win_*` still clears stale `last_pq_host["critic_nf"]`.
    last_pq_host["critic_nf"] = 1.0
    res3 = materialize_metrics(m_step100, None, compact_privq=True, last_pq_host=last_pq_host)
    assert res3["critic_nf"] == 0.0

    # Non-compact inline mode uses `win_*` accumulators when supplied and falls back otherwise.
    inline_m = {"actor_nf": jnp.float32(0.0), "critic_nf": jnp.float32(0.0)}
    res4 = materialize_metrics(
        inline_m,
        None,
        compact_privq=False,
        last_pq_host=last_pq_host,
        win_actor_nf_dev=jnp.float32(2.0),
        win_critic_nf_dev=jnp.float32(1.0),
    )
    assert res4["actor_nf"] == 2.0 and res4["critic_nf"] == 1.0
    res5 = materialize_metrics(
        {"actor_nf": jnp.float32(1.0), "critic_nf": jnp.float32(0.0)},
        None,
        compact_privq=False,
        last_pq_host=last_pq_host,
    )
    assert res5["actor_nf"] == 1.0 and res5["critic_nf"] == 0.0


def test_fn_accepts_kwarg_weakref_cache_and_builtins() -> None:
    """Verify `_fn_accepts_kwarg` uses `WeakKeyDictionary` without `id()` recycling or crashes."""
    assert isinstance(_FN_KWARG_CACHE, weakref.WeakKeyDictionary)

    def _sample(a: int, /, b: int = 1, *, kw_only: int = 2) -> int:
        return a + b + kw_only

    assert _fn_accepts_kwarg(_sample, "a") is False
    assert _fn_accepts_kwarg(_sample, "b") is True
    assert _fn_accepts_kwarg(_sample, "kw_only") is True
    assert _fn_accepts_kwarg(_sample, "missing") is False
    assert _sample in _FN_KWARG_CACHE

    def _var_kw(**kwargs: Any) -> int:
        return len(kwargs)

    assert _fn_accepts_kwarg(_var_kw, "anything") is True

    # Closures are cached weakly and evicted on GC without id() recycling corruption.
    def _make_closure(accept_flag: bool) -> Any:
        if accept_flag:
            return lambda *, magic_kw=1: magic_kw
        return lambda x=0: x

    c_ref = _make_closure(True)
    wref = weakref.ref(c_ref)
    assert _fn_accepts_kwarg(c_ref, "magic_kw") is True
    assert c_ref in _FN_KWARG_CACHE
    del c_ref
    gc.collect()
    assert wref() is None
    for i in range(64):
        want = (i % 2) == 0
        fn_tmp = _make_closure(want)
        assert _fn_accepts_kwarg(fn_tmp, "magic_kw") is want
        del fn_tmp
    gc.collect()

    # Hashable and unhashable functools.partial objects.
    p_hashable = functools.partial(_sample, 10)
    assert _fn_accepts_kwarg(p_hashable, "kw_only") is True
    assert _fn_accepts_kwarg(p_hashable, "missing") is False
    p_unhashable = functools.partial(lambda arr, *, flag=False: (arr, flag), [1, 2])
    assert _fn_accepts_kwarg(p_unhashable, "flag") is True
    assert _fn_accepts_kwarg(p_unhashable, "missing") is False

    # Non-weakrefable builtins never fail with TypeError.
    assert _fn_accepts_kwarg(print, "flush") is True
    assert _fn_accepts_kwarg(len, "obj") is False
    assert _fn_accepts_kwarg(len, "nonexistent") is False


if __name__ == "__main__":
    for _fn in (
        test_cli_scorer_flags_default_off_and_per_tile_fail_closed,
        test_build_model_configs_isolates_privq_false,
        test_bc_ckpt_metadata_and_max_events_override_roundtrip,
        test_swa_preserves_scorer_metadata_and_rejects_mismatches,
        test_cand_overflow_telemetry_bc_and_eval_ext,
        test_bc_window_nonfinite_accumulation_and_stale_privq_clear,
        test_fn_accepts_kwarg_weakref_cache_and_builtins,
    ):
        _fn()
        print(f"PASS {_fn.__name__}", flush=True)
