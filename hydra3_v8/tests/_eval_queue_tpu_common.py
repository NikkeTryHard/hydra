"""Unit tests for Wave-146C Multi-Eval Continuous Refill Queue (`hydra3_v8/eval_queue_tpu.py`).

Verifies Mode A (multi-opponent), Mode B (multi-variant search sweep, same-seed & different-seed),
immediate per-job retirement + pool release, global pause deadlock prevention, `_MultiPoolRouter`,
`_merge_opp_preps_many`, CLI/spec validation, and real C++ `_mahcu_tpu_ext.ExtEvalPool` parity.
"""

from __future__ import annotations

import gc
import importlib
import json
import struct
import sys
import tempfile
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

np = importlib.import_module("numpy")
_mod = importlib.import_module("hydra3_v8._runtime")
ensure_tpu_import_path = _mod.ensure_tpu_import_path
_mod = importlib.import_module("hydra3_v8.eval_queue_tpu")
DEFAULT_P2_BUCKETS = _mod.DEFAULT_P2_BUCKETS
EvalJobSpec = _mod.EvalJobSpec
_merge_mortal_p2_many = _mod._merge_mortal_p2_many
_merge_opp_preps_many = _mod._merge_opp_preps_many
_MultiPoolRouter = _mod._MultiPoolRouter
build_queue_arg_parser = _mod.build_queue_arg_parser
load_jobs_json = _mod.load_jobs_json
run_eval_queue = _mod.run_eval_queue
_mod = importlib.import_module("hydra3_v8.search_v8_tpu")
V8SearchConfig = _mod.V8SearchConfig
V8SearchEngine = _mod.V8SearchEngine
V8SearchTelemetry = _mod.V8SearchTelemetry


def _assert_raises(
    exc_type: type[BaseException], match: str, fn: Any, *args: Any, **kw: Any
) -> None:
    try:
        fn(*args, **kw)
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _make_valid_vgrp_file(path: Path) -> Path:
    hdr = b"H3GRP2\x00\x00" + struct.pack("<5I", 1, 25, 128, 128, 24)
    rng = np.random.default_rng(146)
    payload = rng.normal(0.0, 0.02, size=(22936,)).astype("<f4").tobytes()
    path.write_bytes(hdr + payload)
    assert path.stat().st_size == 91772
    return path


@dataclass(frozen=True)
class _MockHeroCfg:
    preset: str = "14m"
    width: int = 256
    wire_version: int = 6
    directed_graph_bias: bool = False


def _make_mock_models(*, width: int = 256, wave_cap: int = 512) -> Any:
    """Lightweight deterministic CPU models bundle compatible with `run_eval_queue`."""
    buckets = (24, 48, 96, 128, 256, wave_cap)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    def _root_jit(
        _hp: Any,
        tok: Any,
        ev: Any,
        el: Any,
        db: Any,
        lc: Any,
        *_extra: Any,
    ) -> dict[str, np.ndarray]:
        del ev, db
        b_sz = int(np.asarray(tok).shape[0])
        tok_a = np.asarray(tok, dtype=np.uint16)
        el_a = np.asarray(el, dtype=np.int32)
        lc_a = np.asarray(lc, dtype=np.int32)
        logits = np.full((b_sz, 32), -8.0, dtype=np.float32)
        for i in range(b_sz):
            sig = int(tok_a[i, 0, 0]) + 7 * int(el_a[i])
            k_leg = max(1, min(32, int(lc_a[i])))
            # Produce tight top-2 margin on ~60% of decision turns so search engages reliably.
            if k_leg >= 4 and (sig % 5) != 0:
                logits[i, 0] = 1.15
                logits[i, 1] = 1.05
                logits[i, 2] = 0.85
                logits[i, 3] = 0.40
            elif k_leg >= 2:
                logits[i, 0] = 5.0
                logits[i, 1] = 0.0
            else:
                logits[i, 0] = 1.0
        b1 = np.full((b_sz, 4, 37), 0.25, dtype=np.float32)
        b2w = np.full((b_sz, 3, 34), 0.12, dtype=np.float32)
        b2d = np.full((b_sz, 3, 34), 0.15, dtype=np.float32)
        return {
            "action_logits": logits,
            "b1_probs": b1,
            "b2_wait_probs": b2w,
            "b2_danger_probs": b2d,
        }

    def _roll_jit(_inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        b_sz = int(np.asarray(flat_u32).size) // 2
        return np.zeros((b_sz,), dtype=np.int32)

    pc = _MockHeroCfg(width=width)
    return types.SimpleNamespace(
        dev=types.SimpleNamespace(platform="cpu"),
        sharding=None,
        is_cpu=True,
        hero_cfg=pc,
        hero_meta={},
        hero_raw={},
        hero_fwd_p={},
        hero_ops={},
        portfolio_cfgs=(pc,),
        portfolio_infs=("p0",),
        jits_by_cfg={pc: dict.fromkeys(buckets, _roll_jit)},
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=wave_cap,
        root_jit=_root_jit,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        infonce_meta=None,
        b2_is_nwm=False,
        sb_actor_jit=_root_jit,
        infonce_indexed_jit=None,
        portfolio_bound_jits=(),
        fused_portfolio_jits={},
        packed_tok_pub=False,
    )


__all__ = [
    "DEFAULT_P2_BUCKETS",
    "_REPO_ROOT",
    "Any",
    "EvalJobSpec",
    "Path",
    "V8SearchConfig",
    "V8SearchEngine",
    "V8SearchTelemetry",
    "_MockHeroCfg",
    "_MultiPoolRouter",
    "_assert_raises",
    "_make_mock_models",
    "_make_valid_vgrp_file",
    "_merge_mortal_p2_many",
    "_merge_opp_preps_many",
    "build_queue_arg_parser",
    "dataclass",
    "ensure_tpu_import_path",
    "gc",
    "json",
    "load_jobs_json",
    "np",
    "patch",
    "run_eval_queue",
    "struct",
    "sys",
    "tempfile",
    "types",
    "weakref",
]
