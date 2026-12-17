"""Native TPU External Eval Parity & E2E Test Suite (ADR-V72-054).

Verifies all 4 canonical external evaluation stacks natively on CPU (`JAX_PLATFORMS=cpu`)
and optionally against live RTX 5070 CUDA silicon (`--cuda-parity`):
1. Exact weight loading & forward sanity of `mortal_net` (+ `mortal_b54_pallas` with
   `interpret=True` race detection), `epsilon_net`, and `hydra711_net` on real weights
   with clean synthetic fallback when weights are absent.
2. Exact 128-quad bidirectional AIVAT ridge statistics & ClearML JSON schema acceptance.
3. End-to-end 2-cohort ping/pong `evaluate_ext_tpu(...)` via `_mahcu_tpu_ext.ExtEvalPool`
   (`games=16`, `batch_per_cohort=4`, `num_cohorts=2`, `bidirectional=True`,
   `use_aivat=True`, `seed=91000`) against all 4 opponent types (`mortal0308`,
   `epsilon760`, `v71`, `v72`), proving completion, simplex conservation, finite AIVAT and
   combat telemetry, ClearML dry-run acceptance, and bit-exact repeatability.
4. `--cuda-parity` mode: direct `hydra3_ext_parity_tool` net parity (`mortal-net` FP32,
   `epsilon-net` FP32) and full E2E `hydra3 eval-v72` vs `evaluate_ext_tpu` parity across
   all 4 opponents on identical `seed=91000`, `games=16`, `bidirectional=True`, `use_aivat=True`.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import importlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.ext.epsilon_net import (
    EPS_CAND_CODES,
    EPS_EXPECTED_PARAMS,
    EPS_EXPECTED_TENSORS,
    EPS_FIXED,
    EPS_GATE_KINDS,
    EpsilonPrismParams,
    count_epsilon_params,
    epsilon_forward_batch,
    epsilon_forward_single,
    get_epsilon_forward_jit,
    load_epsilon_v760_params,
)
from hydra3_tpu.ext.eval_ext_tpu import (
    AIVAT_CHANNELS,
    EvalCombatCounts,
    ExtEvalConfig,
    build_eval_json_summary,
    combine_bidirectional_quads_with_diag,
    evaluate_ext_tpu,
)
from hydra3_tpu.ext.hydra711_net import (
    V71_ACTION_WIDTH,
    V71_LOGIT_SOFTCAP,
    V71_MAX_LEGAL_CANDS,
    V71_SEQ_LEN,
    V71_TOKEN_WIDTH,
    Hydra711Params,
    hydra711_forward_batch,
    init_synthetic_hydra711_params,
    load_hydra711_params,
    make_hydra711_jit,
    pack_hydra711_params,
)
from hydra3_tpu.ext.mortal_b54_vmem import (
    MORTAL_CONV_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_SEQ_LEN,
    mortal_b54_pallas,
    pack_mortal_b54_vmem_weights,
)
from hydra3_tpu.ext.mortal_net import (
    MORTAL_ACT_SPACE,
    MORTAL_EXPECTED_TENSORS,
    MORTAL_FALLBACK_ACT,
    MORTAL_ILLEGAL_Q,
    MORTAL_IN_CH,
    MortalV4Params,
    expected_mortal_v4_specs,
    load_mortal_v4_params,
    make_synthetic_mortal_v4_params,
    mortal_v4_forward_xla,
    mortal_v4_head_dqn,
    mortal_v4_stem,
    mortal_v4_trunk_xla,
)
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLES_DIR = REPO_ROOT / "mahcu" / "assets"
DEFAULT_MORTAL_CKPT = REPO_ROOT / "v7" / "v7.2" / "eval" / "ext_weights" / "mortal_0308.safetensors"
DEFAULT_EPSILON_CKPT = (
    REPO_ROOT / "v7" / "v7.2" / "eval" / "ext_weights" / "epsilon_v760.weights.bin"
)
DEFAULT_V71_CKPT = (
    REPO_ROOT / "v7" / "v7.1" / "runs" / "champion_v711_phase5e_ema" / "latest.ema.safetensors"
)
DEFAULT_V72_CAND_CKPT = (
    REPO_ROOT
    / "v7"
    / "v7.2"
    / "runs"
    / "official_zero_rl_14m"
    / "zero_rl_s1_14m"
    / "actor.ema.safetensors"
)
DEFAULT_V72_OPP_CKPT = (
    REPO_ROOT
    / "v7"
    / "v7.2"
    / "runs"
    / "official_zero_rl_14m"
    / "zero_rl_s2_14m"
    / "actor.ema.safetensors"
)
DEFAULT_CUDA_HYDRA3_BIN = REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3"
DEFAULT_CUDA_PARITY_TOOL = REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3_ext_parity_tool"
CLEARML_EVAL_LOG_SCRIPT = REPO_ROOT / "scripts" / "v72_clearml_eval_log.py"

_NON_DETERMINISTIC_KEYS: frozenset[str] = frozenset({"wall_sec", "eval_wall_s", "games_per_sec"})


@dataclass(frozen=True)
class ParityTolerances:
    """CUDA vs TPU E2E parity tolerances (exact when zero BF16/TF32 tie-flips occur)."""

    max_pl120_diff: float = 30.0
    max_mean_rank_diff: float = 0.35
    max_mean_score_diff: float = 3500.0
    max_rank_rate_diff: float = 0.25
    max_combat_rate_diff: float = 0.12


class _RecordingLogger:
    """In-memory ClearML logger stub validating every emitted chart is finite."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, str, float, int]] = []

    def report_scalar(self, *, title: str, series: str, value: float, iteration: int) -> None:
        fv = float(value)
        assert math.isfinite(fv), f"Non-finite ClearML scalar {title}/{series}={fv}"
        self.scalars.append((title, series, fv, int(iteration)))


class _SyntheticEpsilonAdapter:
    """Drop-in opponent adapter fallback when `epsilon_v760.weights.bin` is absent."""

    def __init__(self, params: EpsilonPrismParams, precision: str, device: jax.Device) -> None:
        self.params = jax.device_put(params, jax.sharding.SingleDeviceSharding(device))
        self.sharding = jax.sharding.SingleDeviceSharding(device)
        self.jit_fn = get_epsilon_forward_jit(precision=precision)

    def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> jax.Array | None:
        if int(prep.get("n_opp", 0)) <= 0:
            return None
        batch = {
            k: jax.device_put(np.array(v, copy=True) if is_cpu else v, self.sharding)
            if isinstance(v, np.ndarray)
            else v
            for k, v in prep["opp_batch"].items()
        }
        _, best_idx = self.jit_fn(self.params, batch)
        return best_idx

    def warmup_buckets(self, buckets: Sequence[int], p2_buckets: Sequence[int]) -> None:
        del buckets, p2_buckets


def _import_ext_eval_pool() -> Any:
    """Import `_mahcu_tpu_ext.ExtEvalPool`, probing common local build paths if needed."""
    candidates = [
        REPO_ROOT / "build" / "hydra3-tpu",
        REPO_ROOT / "hydra3_tpu" / "cpp" / "build",
    ]
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    mext: Any = importlib.import_module("_mahcu_tpu_ext")
    pool_cls = getattr(mext, "ExtEvalPool", None)
    if pool_cls is None:
        raise AttributeError("`_mahcu_tpu_ext.ExtEvalPool` is missing from extension module")
    return pool_cls


def _import_clearml_eval_log() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.append(scripts_dir)
    return importlib.import_module("v72_clearml_eval_log")


def _cuda_subprocess_env() -> dict[str, str]:
    """Return environment with RTX 5070 visible to CUDA binaries while keeping host JAX on CPU."""
    env = dict(os.environ)
    env.pop("JAX_PLATFORMS", None)
    if env.get("CUDA_VISIBLE_DEVICES", "") == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def _make_synthetic_epsilon_params(seed: int = 0) -> EpsilonPrismParams:
    """Build exact 66-leaf, 1,766,610-param finite synthetic `EpsilonPrismParams`."""
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], s: float = 0.02) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, s, size=shape).astype(np.float32), dtype=jnp.float32)

    def _enc() -> tuple[jax.Array, ...]:
        return (
            jnp.ones((256,), dtype=jnp.float32),
            _rn((256, 384)),
            _rn((384,), 0.01),
            _rn((112, 8)),
            _rn((128, 256)),
            _rn((256,), 0.01),
            jnp.ones((256,), dtype=jnp.float32),
            _rn((256, 512)),
            _rn((512,), 0.01),
            _rn((512, 256)),
            _rn((256,), 0.01),
        )

    ones256 = jnp.ones((256,), dtype=jnp.float32)
    return EpsilonPrismParams(
        _rn((149, 16)),
        _rn((187, 256)),
        _rn((256,), 0.01),
        _rn((238, 16)),
        _rn((248, 256)),
        _rn((256,), 0.01),
        _rn((91, 8)),
        _rn((102, 256)),
        _rn((256,), 0.01),
        _rn((193, 8)),
        _rn((69, 256)),
        _rn((256,), 0.01),
        *_enc(),
        *_enc(),
        ones256,
        _rn((255, 8)),
        _rn((144, 256)),
        _rn((256,), 0.01),
        _rn((256, 256)),
        ones256,
        _rn((256, 128)),
        _rn((128,), 0.01),
        _rn((256, 256)),
        _rn((256,), 0.01),
        _rn((EPS_CAND_CODES, 128)),
        _rn((EPS_CAND_CODES, 128)),
        _rn((128, 256)),
        _rn((256,), 0.01),
        ones256,
        _rn((256, 512)),
        _rn((512,), 0.01),
        _rn((512, 256)),
        _rn((256,), 0.01),
        ones256,
        _rn((256, 256)),
        _rn((256,), 0.01),
        _rn((256,), 0.05),
        _rn((8,), 0.05),
        ones256,
        _rn((768, 256)),
        _rn((256,), 0.01),
        _rn((EPS_GATE_KINDS, 256)),
        _rn((EPS_GATE_KINDS, 10, 256)),
        _rn((EPS_GATE_KINDS, 256)),
        _rn((EPS_GATE_KINDS,), 0.01),
        _rn((EPS_GATE_KINDS, 10)),
    )


def _make_synthetic_epsilon_row(
    rng: np.random.Generator,
    *,
    n_events: int = 6,
) -> dict[str, Any]:
    """Create one valid Epsilon-Prism tokenized row exercising roles 0..6 and tiebreak."""
    seq = EPS_FIXED + n_events
    n_trans = 6
    n_actions = 9

    round_cat = rng.integers(0, 2, size=(21,), dtype=np.int32)
    round_scalar = rng.normal(0.0, 0.3, size=(1,)).astype(np.float32)
    seat_cat = rng.integers(0, 2, size=(4, 21), dtype=np.int32)
    seat_scalar = rng.normal(0.0, 0.3, size=(4, 2)).astype(np.float32)
    tile_cat = rng.integers(0, 2, size=(34, 18), dtype=np.int32)
    event_cat = rng.integers(0, 2, size=(n_events, 12), dtype=np.int32)
    event_scalar = rng.normal(0.0, 0.3, size=(n_events,)).astype(np.float32)

    rel_codes = np.zeros((seq, seq, 2), dtype=np.int16)
    rel_codes[:, :, 0] = rng.integers(0, 0x7FFF, size=(seq, seq), dtype=np.int16)
    rel_codes[:, :, 1] = rng.integers(0, 0x0FFF, size=(seq, seq), dtype=np.int16)

    trans_cat = rng.integers(0, 2, size=(n_trans, 18), dtype=np.int32)
    trans_cat[:, 1] = rng.integers(1, 35, size=(n_trans,), dtype=np.int32)
    trans_cat[:, 3] = rng.integers(0, 35, size=(n_trans,), dtype=np.int32)
    trans_scalar = rng.normal(0.0, 0.3, size=(n_trans, 6)).astype(np.float32)
    trans_code = rng.integers(0, EPS_CAND_CODES, size=(n_trans, EPS_FIXED), dtype=np.int32)
    discard_exact = rng.normal(0.0, 0.3, size=(n_trans, 8)).astype(np.float32)

    # Columns: [action_id, first_t, cnt_t, role, base_act, rep] covering all roles 0..6.
    action_col = np.array(
        [
            [0, 0, 1, 0, -1, 0],
            [1, 1, 1, 0, -1, 1],
            [2, 1, 1, 0, -1, 1],
            [3, 2, 1, 1, 0, 3],
            [4, 3, 2, 2, 1, 4],
            [5, 5, 1, 3, -1, 5],
            [6, 5, 1, 4, -1, 6],
            [7, 0, 1, 5, 0, 7],
            [8, 0, 1, 6, -1, 8],
        ],
        dtype=np.int32,
    )
    action_exact = rng.normal(0.0, 0.3, size=(n_actions, 10)).astype(np.float32)
    raw_prior = rng.uniform(0.05, 1.0, size=(n_actions,)).astype(np.float32)
    prior = (raw_prior / np.sum(raw_prior)).astype(np.float32)
    return {
        "n_events": n_events,
        "n_trans": n_trans,
        "n_actions": n_actions,
        "round_cat": round_cat,
        "round_scalar": round_scalar,
        "seat_cat": seat_cat,
        "seat_scalar": seat_scalar,
        "tile_cat": tile_cat,
        "event_cat": event_cat,
        "event_scalar": event_scalar,
        "rel_codes": rel_codes,
        "trans_cat": trans_cat,
        "trans_scalar": trans_scalar,
        "trans_code": trans_code,
        "discard_exact": discard_exact,
        "action_col": action_col,
        "action_exact": action_exact,
        "prior": prior,
    }


def _pack_epsilon_rows_to_batch(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Pack variable-length single Epsilon rows into a contiguous zero-padded batch dict."""
    bsz = len(rows)
    max_ev = max(int(r["n_events"]) for r in rows)
    max_tr = max(int(r["n_trans"]) for r in rows)
    max_act = max(int(r["n_actions"]) for r in rows)
    seq = EPS_FIXED + max_ev

    batch: dict[str, np.ndarray] = {
        "round_cat": np.zeros((bsz, 21), dtype=np.int32),
        "round_scalar": np.zeros((bsz, 1), dtype=np.float32),
        "seat_cat": np.zeros((bsz, 4, 21), dtype=np.int32),
        "seat_scalar": np.zeros((bsz, 4, 2), dtype=np.float32),
        "tile_cat": np.zeros((bsz, 34, 18), dtype=np.int32),
        "event_cat": np.zeros((bsz, max_ev, 12), dtype=np.int32),
        "event_scalar": np.zeros((bsz, max_ev, 1), dtype=np.float32),
        "rel_codes": np.zeros((bsz, seq, seq, 2), dtype=np.int16),
        "n_events": np.zeros((bsz,), dtype=np.int32),
        "trans_cat": np.zeros((bsz, max_tr, 18), dtype=np.int32),
        "trans_scalar": np.zeros((bsz, max_tr, 6), dtype=np.float32),
        "trans_code": np.zeros((bsz, max_tr, EPS_FIXED), dtype=np.int32),
        "discard_exact": np.zeros((bsz, max_tr, 8), dtype=np.float32),
        "n_trans": np.zeros((bsz,), dtype=np.int32),
        "action_col": np.zeros((bsz, max_act, 6), dtype=np.int32),
        "action_exact": np.zeros((bsz, max_act, 10), dtype=np.float32),
        "prior": np.zeros((bsz, max_act), dtype=np.float32),
        "n_actions": np.zeros((bsz,), dtype=np.int32),
    }
    for i, r in enumerate(rows):
        ne = int(r["n_events"])
        nt = int(r["n_trans"])
        na = int(r["n_actions"])
        s_i = EPS_FIXED + ne
        batch["round_cat"][i] = np.asarray(r["round_cat"], dtype=np.int32)
        batch["round_scalar"][i] = np.asarray(r["round_scalar"], dtype=np.float32).reshape(1)
        batch["seat_cat"][i] = np.asarray(r["seat_cat"], dtype=np.int32).reshape(4, 21)
        batch["seat_scalar"][i] = np.asarray(r["seat_scalar"], dtype=np.float32).reshape(4, 2)
        batch["tile_cat"][i] = np.asarray(r["tile_cat"], dtype=np.int32).reshape(34, 18)
        if ne > 0:
            batch["event_cat"][i, :ne] = np.asarray(r["event_cat"], dtype=np.int32).reshape(ne, 12)
            batch["event_scalar"][i, :ne, 0] = np.asarray(
                r["event_scalar"], dtype=np.float32
            ).reshape(ne)
        batch["rel_codes"][i, :s_i, :s_i] = np.asarray(r["rel_codes"], dtype=np.int16).reshape(
            s_i, s_i, 2
        )
        batch["n_events"][i] = ne
        batch["trans_cat"][i, :nt] = np.asarray(r["trans_cat"], dtype=np.int32).reshape(nt, 18)
        batch["trans_scalar"][i, :nt] = np.asarray(r["trans_scalar"], dtype=np.float32).reshape(
            nt, 6
        )
        batch["trans_code"][i, :nt] = np.asarray(r["trans_code"], dtype=np.int32).reshape(
            nt, EPS_FIXED
        )
        batch["discard_exact"][i, :nt] = np.asarray(r["discard_exact"], dtype=np.float32).reshape(
            nt, 8
        )
        batch["n_trans"][i] = nt
        batch["action_col"][i, :na] = np.asarray(r["action_col"], dtype=np.int32).reshape(na, 6)
        batch["action_exact"][i, :na] = np.asarray(r["action_exact"], dtype=np.float32).reshape(
            na, 10
        )
        batch["prior"][i, :na] = np.asarray(r["prior"], dtype=np.float32).reshape(na)
        batch["n_actions"][i] = na
    return batch


def _run_mortal_net_and_pallas_cpu(
    mortal_ckpt: Path = DEFAULT_MORTAL_CKPT,
    *,
    full_pallas: bool = False,
) -> MortalV4Params:
    """Verify Mortal v4 loading, NLC/NCHW XLA forward, and Pallas interpret race+value parity."""
    t0 = time.perf_counter()
    assert len(expected_mortal_v4_specs()) == MORTAL_EXPECTED_TENSORS
    if mortal_ckpt.is_file():
        params = load_mortal_v4_params(mortal_ckpt)
        src = f"real:{mortal_ckpt.name}"
    else:
        params = make_synthetic_mortal_v4_params(seed=0)
        src = "synthetic"

    assert params.stem_w.shape == (3, MORTAL_IN_CH, MORTAL_CONV_CH)
    assert params.conv0_w.shape == (MORTAL_NUM_BLOCKS, 3, MORTAL_CONV_CH, MORTAL_CONV_CH)
    for idx, leaf in enumerate(params):
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite Mortal leaf {idx}"

    rng = np.random.default_rng(101)
    obs_nlc = jnp.asarray(
        rng.normal(0.0, 0.25, size=(2, MORTAL_SEQ_LEN, MORTAL_IN_CH)).astype(np.float32)
    )
    obs_nchw = jnp.swapaxes(obs_nlc, 1, 2)
    mask46 = np.zeros((2, MORTAL_ACT_SPACE), dtype=np.uint8)
    mask46[0, [0, 4, 12, 27, 45]] = 1
    mask46_j = jnp.asarray(mask46)

    q_nlc, act_nlc = mortal_v4_forward_xla(params, obs_nlc, mask46_j, nlc=True, precision="fp32")
    q_nchw, act_nchw = mortal_v4_forward_xla(
        params, obs_nchw, mask46_j, nlc=False, precision="fp32"
    )
    assert q_nlc.shape == (2, MORTAL_ACT_SPACE) and act_nlc.shape == (2,)
    assert int(act_nlc[1]) == MORTAL_FALLBACK_ACT, f"Zero-mask fallback failed: {act_nlc[1]}"
    assert mask46[0, int(act_nlc[0])] == 1, f"Illegal Mortal action: {act_nlc[0]}"
    assert bool(jnp.all(jnp.isfinite(q_nlc[0, mask46[0] == 1])))
    assert bool(jnp.all(q_nlc[0, mask46[0] == 0] == jnp.float32(MORTAL_ILLEGAL_Q)))
    nlc_diff = float(jnp.max(jnp.abs(q_nlc[0, mask46[0] == 1] - q_nchw[0, mask46[0] == 1])))
    assert nlc_diff < 2.0e-5 and int(act_nlc[0]) == int(act_nchw[0]), f"NLC/NCHW diff={nlc_diff}"

    q_bf16, act_bf16 = mortal_v4_forward_xla(params, obs_nlc, mask46_j, nlc=True, precision="bf16")
    assert bool(jnp.all(jnp.isfinite(q_bf16[0, mask46[0] == 1])))
    assert mask46[0, int(act_bf16[0])] == 1

    # Pallas VMEM trunk with interpret=True (automatically runs detect_races=True).
    # num_blocks=4 exercises prologue, even block, odd non-last bridge, odd last block, epilogue.
    n_blk = MORTAL_NUM_BLOCKS if full_pallas else 4
    obs_p = jnp.asarray(
        rng.normal(0.0, 0.2, size=(16, MORTAL_SEQ_LEN, MORTAL_IN_CH)).astype(np.float32)
    )
    mask_p = np.zeros((16, MORTAL_ACT_SPACE), dtype=np.uint8)
    for b in range(16):
        mask_p[b, [b % 34, (b + 7) % 34, 45]] = 1
    x_stem = mortal_v4_stem(params, obs_p, nlc=True, precision="fp32")
    packed = pack_mortal_b54_vmem_weights(params, precision="fp32")
    y_ref = mortal_v4_trunk_xla(params, x_stem, precision="fp32", num_blocks=n_blk)
    y_pal = mortal_b54_pallas(x_stem, packed, precision="fp32", num_blocks=n_blk, interpret=True)
    pal_diff = float(jnp.max(jnp.abs(y_ref - y_pal)))
    assert pal_diff < 1.0e-4, f"mortal_b54_pallas(detect_races=True) trunk diff={pal_diff}"
    _, a_ref = mortal_v4_head_dqn(params, y_ref, jnp.asarray(mask_p), precision="fp32")
    _, a_pal = mortal_v4_head_dqn(params, y_pal, jnp.asarray(mask_p), precision="fp32")
    assert bool(jnp.array_equal(a_ref, a_pal)), f"Pallas head argmax mismatch: {a_ref} vs {a_pal}"

    print(
        f"[PASS] mortal_net + mortal_b54_pallas(interpret=True, detect_races=True) "
        f"[{src}, blocks={n_blk}, nlc_diff={nlc_diff:.2e}, pal_diff={pal_diff:.2e}, "
        f"{time.perf_counter() - t0:.2f}s]"
    )
    return params


def _run_epsilon_net_cpu(
    epsilon_ckpt: Path = DEFAULT_EPSILON_CKPT,
) -> EpsilonPrismParams:
    """Verify Epsilon-Prism v760 DJL loading, single-vs-batch parity, and tiebreak/precision."""
    t0 = time.perf_counter()
    if epsilon_ckpt.is_file():
        params = load_epsilon_v760_params(epsilon_ckpt)
        src = f"real:{epsilon_ckpt.name}"
    else:
        params = _make_synthetic_epsilon_params(seed=0)
        src = "synthetic"

    assert len(params) == EPS_EXPECTED_TENSORS
    assert count_epsilon_params(params) == EPS_EXPECTED_PARAMS
    for idx, leaf in enumerate(params):
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite Epsilon leaf {idx}"

    rng = np.random.default_rng(202)
    row0 = _make_synthetic_epsilon_row(rng, n_events=0)
    row1 = _make_synthetic_epsilon_row(rng, n_events=6)
    batch = _pack_epsilon_rows_to_batch([row0, row1])

    sc_b, idx_b = epsilon_forward_batch(params, batch, precision="fp32")
    assert sc_b.shape == (2, 9) and idx_b.shape == (2,)
    max_sb_diff = 0.0
    for i, row in enumerate((row0, row1)):
        na = int(row["n_actions"])
        sc_s, idx_s = epsilon_forward_single(params, row, precision="fp32")
        assert bool(jnp.all(jnp.isfinite(sc_b[i, :na])))
        assert 0 <= int(idx_b[i]) < na
        assert int(idx_b[i]) == int(idx_s), f"Epsilon row {i} argmax {idx_b[i]} != {idx_s}"
        # Actions 1 and 2 share rep=1 -> exact identical score before prior tiebreak.
        assert float(jnp.abs(sc_s[1] - sc_s[2])) < 1.0e-6
        max_sb_diff = max(max_sb_diff, float(jnp.max(jnp.abs(sc_b[i, :na] - sc_s))))
    assert max_sb_diff < 1.0e-4, f"Epsilon single vs batch max_diff={max_sb_diff}"

    for prec in ("tf32", "bf16"):
        sc_p, idx_p = get_epsilon_forward_jit(precision=prec)(params, batch)
        assert bool(jnp.all(jnp.isfinite(sc_p)))
        assert bool(jnp.all((idx_p >= 0) & (idx_p < 9)))

    print(
        f"[PASS] epsilon_net [{src}, tensors={len(params)}, params={EPS_EXPECTED_PARAMS}, "
        f"single_vs_batch={max_sb_diff:.2e}, {time.perf_counter() - t0:.2f}s]"
    )
    return params


def _run_hydra711_net_cpu(
    v71_ckpt: Path = DEFAULT_V71_CKPT,
) -> Hydra711Params:
    """Verify Hydra 7.1.1 loading, factored vs direct scorer parity, and raw BF16 wire bits."""
    t0 = time.perf_counter()
    if v71_ckpt.is_file():
        params = load_hydra711_params(v71_ckpt, precision="fp32", verify_all_tensors=True)
        src = f"real:{v71_ckpt.name}"
    else:
        params = init_synthetic_hydra711_params(precision="fp32")
        src = "synthetic"

    assert params.feat_w.shape == (512, V71_TOKEN_WIDTH)
    assert params.blk_qgkv_w.shape == (8, 2048, 512)
    for idx, leaf in enumerate(params):
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite Hydra711 leaf {idx}"

    rng = np.random.default_rng(303)
    tokens_f32 = rng.normal(0.0, 0.35, size=(2, V71_SEQ_LEN, V71_TOKEN_WIDTH)).astype(np.float32)
    tokens_f32[:, :34, 0] = rng.integers(0, 5, size=(2, 34)).astype(np.float32)
    tokens_f32[:, :34, 1] = rng.integers(0, 2, size=(2, 34)).astype(np.float32)

    cands = np.full((2, V71_MAX_LEGAL_CANDS, V71_ACTION_WIDTH), -1, dtype=np.int8)
    n_legal = np.array([10, 6], dtype=np.int32)
    for b in range(2):
        for k in range(int(n_legal[b])):
            cands[b, k, 0] = k
            cands[b, k, 1] = k % 13
            cands[b, k, 2] = (k % 4) if k % 3 == 0 else -1
            cands[b, k, 3] = (k * 3) % 34 if k != 5 else -1
            cands[b, k, 4] = 1 if k == 2 else 0
            cands[b, k, 5] = 1 if k == 3 else 0
            cands[b, k, 6] = 1 if k == 4 else 0
            cands[b, k, 7] = (k * 3) % 34
            if k == 4:
                cands[b, k, 8] = (k * 3) % 34  # duplicate removed face
                cands[b, k, 11] = 1
            cands[b, k, 15] = 1 if k == 1 else 0

    lg_fac, idx_fac = hydra711_forward_batch(
        params,
        jnp.asarray(tokens_f32),
        jnp.asarray(cands),
        jnp.asarray(n_legal),
        precision="fp32",
        factored_scorer=True,
    )
    lg_dir, idx_dir = hydra711_forward_batch(
        params,
        jnp.asarray(tokens_f32),
        jnp.asarray(cands),
        jnp.asarray(n_legal),
        precision="fp32",
        factored_scorer=False,
    )
    fac_diff = 0.0
    for b in range(2):
        nl = int(n_legal[b])
        assert 0 <= int(idx_fac[b]) < nl
        assert int(idx_fac[b]) == int(idx_dir[b])
        assert bool(jnp.all(jnp.isfinite(lg_fac[b, :nl])))
        assert float(jnp.max(jnp.abs(lg_fac[b, :nl]))) <= V71_LOGIT_SOFTCAP + 1.0e-5
        assert bool(jnp.all(lg_fac[b, nl:] == jnp.float32(-1.0e30)))
        fac_diff = max(fac_diff, float(jnp.max(jnp.abs(lg_fac[b, :nl] - lg_dir[b, :nl]))))
    assert fac_diff < 5.0e-4, f"Hydra711 factored vs direct scorer diff={fac_diff}"

    # BF16 wire bits check: raw uint16 BF16 tokens vs unpacked float32 must match bit-for-bit.
    p_bf16 = pack_hydra711_params(params, "bf16")
    tok_bf16_u16 = jax.lax.bitcast_convert_type(
        jnp.asarray(tokens_f32, dtype=jnp.bfloat16), jnp.uint16
    )
    tok_unpacked_f32 = jax.lax.bitcast_convert_type(tok_bf16_u16, jnp.bfloat16).astype(jnp.float32)
    jit_bf16 = make_hydra711_jit(precision="bf16")
    lg_u16, idx_u16 = jit_bf16(p_bf16, tok_bf16_u16, jnp.asarray(cands), jnp.asarray(n_legal))
    lg_f32, idx_f32 = jit_bf16(p_bf16, tok_unpacked_f32, jnp.asarray(cands), jnp.asarray(n_legal))
    wire_diff = float(jnp.max(jnp.abs(lg_u16 - lg_f32)))
    assert wire_diff == 0.0 and bool(jnp.array_equal(idx_u16, idx_f32))

    print(
        f"[PASS] hydra711_net [{src}, factored_vs_direct={fac_diff:.2e}, "
        f"bf16_u16_wire_diff={wire_diff:.1e}, {time.perf_counter() - t0:.2f}s]"
    )
    return params


def test_aivat_and_clearml_stats_unit() -> None:
    """Verify K=8 cross-fitted 20-ch AIVAT ridge path (N=128 quads/dir) & ClearML logging."""
    rng = np.random.default_rng(404)
    nq = 128

    def _synth_dir(bias_1st: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cv = rng.normal(0.0, 1.0, size=(nq, AIVAT_CHANNELS))
        # Strong zero-mean signal on channels 0..2 driving finish-rate variance.
        sig = 0.09 * cv[:, 0] - 0.06 * cv[:, 1] + 0.04 * cv[:, 2]
        p = np.full((nq, 4), 0.25, dtype=np.float64)
        p[:, 0] += bias_1st + sig + rng.normal(0.0, 0.05, size=nq)
        p[:, 3] -= bias_1st + sig + rng.normal(0.0, 0.05, size=nq)
        p = np.clip(p, 0.02, 0.90)
        p /= np.sum(p, axis=1, keepdims=True)
        scores = 25000.0 + 4000.0 * (p[:, 0] - p[:, 3])
        return p, scores, cv

    p1, s1, c1 = _synth_dir(0.04)
    p3, s3, c3 = _synth_dir(-0.04)
    net, _, _, _, _, diag, _, _ = combine_bidirectional_quads_with_diag(
        p1, s1, c1, p3, s3, c3, uma_lambda=8.5, use_aivat=True, indep_directions=True
    )
    assert net.aivat_applied and net.aivat_k_folds == 8
    assert net.aivat_vr_factor > 1.25, f"Expected AIVAT VR > 1.25, got {net.aivat_vr_factor}"
    assert 0.1 < diag.oof_r2 < 1.0, f"Unexpected AIVAT OOF R^2: {diag.oof_r2}"
    assert abs(sum(net.rank_rates) - 1.0) < 1.0e-12
    assert net.aivat_hotelling_p > 1.0e-4 and math.isfinite(net.aivat_hausman_z)

    cfg = ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        opp_prec="fp32",
        opp_fp32=True,
        games=nq * 8,
        cohort_batch=32,
        seed=91000,
    )
    c_1v3 = EvalCombatCounts(kyokus=1000, wins=220, tsumos=80, dealins=120, riichis=180, calls=310)
    c_3v1 = EvalCombatCounts(kyokus=1000, wins=210, tsumos=75, dealins=125, riichis=175, calls=300)
    rec = build_eval_json_summary(
        cfg,
        quads_1v3_p=p1,
        quads_1v3_score=s1,
        quads_1v3_cv=c1,
        quads_3v1_p=p3,
        quads_3v1_score=s3,
        quads_3v1_cv=c3,
        combat_1v3=c_1v3,
        combat_3v1=c_3v1,
        eval_wall_s=1.0,
    )
    clearml_mod = _import_clearml_eval_log()
    logger = _RecordingLogger()
    red_c, yel_c = clearml_mod.log_eval_record(logger, rec, "mortal0308", 0)
    assert red_c == 0 and yel_c == 0, f"ClearML alerts non-zero on clean AIVAT: r={red_c} y={yel_c}"
    assert len(logger.scalars) >= 40
    print(
        f"[PASS] AIVAT K=8 unit + ClearML schema "
        f"[VR={net.aivat_vr_factor:.2f}x, OOF_R2={diag.oof_r2:.3f}, "
        f"Hotelling_p={net.aivat_hotelling_p:.3f}, scalars={len(logger.scalars)}]"
    )


def _assert_eval_summary_invariants(rec: dict[str, Any], *, expected_games: int) -> None:
    """Validate structural, simplex, AIVAT, and combat invariants on an eval summary dict."""
    assert int(rec["games_completed"]) == expected_games, (
        f"games_completed={rec['games_completed']} != {expected_games}"
    )
    assert int(rec["games_timed_out"]) == 0, f"games_timed_out={rec['games_timed_out']} != 0"
    assert int(rec["quads_completed"]) == expected_games // 4

    rr = rec["rank_rates"]
    assert isinstance(rr, list) and len(rr) == 4
    assert abs(sum(float(x) for x in rr) - 1.0) < 1.0e-6, f"Simplex violated: {rr}"
    for sub_k in ("dir_1v3", "dir_3v1_opp"):
        sub = rec[sub_k]
        assert int(sub["games"]) == expected_games // 2
        assert abs(sum(float(x) for x in sub["rank_rates"]) - 1.0) < 1.0e-6

    for k in (
        "aivat_vr_factor",
        "aivat_oof_r2",
        "arena_pl120",
        "aivat_arena_pl120",
        "arena_pl_raw",
        "mean_rank",
        "mean_score",
        "pt_7d",
        "pt_9d_rel",
    ):
        assert math.isfinite(float(rec[k])), f"Non-finite field {k}={rec[k]}"

    for ck in ("combat", "combat_3v1", "combat_all"):
        cb = rec.get(ck)
        assert isinstance(cb, dict), f"Missing {ck}"
        assert int(cb["kyokus"]) > 0, f"{ck}.kyokus == 0"
        for rk in (
            "win_rate",
            "tsumo_rate",
            "dealin_rate",
            "riichi_rate",
            "call_rate",
            "dama_rate",
        ):
            rv = float(cb[rk])
            assert math.isfinite(rv) and 0.0 <= rv <= 1.0, f"Invalid {ck}.{rk}={rv}"
    assert int(rec["combat_all"]["kyokus"]) == int(rec["combat"]["kyokus"]) + int(
        rec["combat_3v1"]["kyokus"]
    )
    q_net = rec.get("quad_pl120_net")
    assert isinstance(q_net, list) and len(q_net) == expected_games // 8
    assert all(math.isfinite(float(x)) for x in q_net)


def _strip_timing_fields(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in _NON_DETERMINISTIC_KEYS}


def _assert_bit_exact_repeat(run1: dict[str, Any], run2: dict[str, Any], label: str) -> None:
    d1 = _strip_timing_fields(run1)
    d2 = _strip_timing_fields(run2)
    assert d1.keys() == d2.keys(), f"[{label}] JSON key mismatch on repeat"
    diffs: list[str] = []
    for k in sorted(d1):
        if d1[k] != d2[k]:
            diffs.append(f"{k}: {d1[k]!r} != {d2[k]!r}")
    assert not diffs, f"[{label}] Repeatability mismatch:\n  " + "\n  ".join(diffs[:8])


def _resolve_hero_params(cand_ckpt: Path, cand_arch: str) -> tuple[str, dict[str, jax.Array]]:
    cfg = V72ModelConfig.from_preset(cand_arch)
    if cand_ckpt.is_file():
        return str(cand_ckpt), load_safetensors_params(cand_ckpt, cfg)
    return "__synthetic__", init_model_params(cfg, seed=42)


def _run_e2e_ext_eval_all_opponents_cpu(
    *,
    games: int = 16,
    batch_per_cohort: int = 4,
    seed: int = 91000,
    cand_ckpt: Path = DEFAULT_V72_CAND_CKPT,
    mortal_ckpt: Path = DEFAULT_MORTAL_CKPT,
    epsilon_ckpt: Path = DEFAULT_EPSILON_CKPT,
    v71_ckpt: Path = DEFAULT_V71_CKPT,
    v72_opp_ckpt: Path = DEFAULT_V72_OPP_CKPT,
    repeat_opps: Sequence[str] = ("epsilon760", "v72"),
) -> dict[str, dict[str, Any]]:
    """Run 2-cohort ping/pong `evaluate_ext_tpu` against all 4 opponents + ClearML + repeat."""
    pool_cls = _import_ext_eval_pool()
    cand_str, hero_params = _resolve_hero_params(cand_ckpt, "14m")
    cpu_dev = jax.devices("cpu")[0]
    v72_opp_str = (
        str(v72_opp_ckpt)
        if v72_opp_ckpt.is_file()
        else (str(cand_ckpt) if cand_ckpt.is_file() else "__synthetic__")
    )

    specs: list[tuple[str, str, str, bool]] = [
        (
            "mortal0308",
            str(mortal_ckpt) if mortal_ckpt.is_file() else "__synthetic__",
            "fp32",
            True,
        ),
        (
            "epsilon760",
            str(epsilon_ckpt) if epsilon_ckpt.is_file() else "__synthetic__",
            "tf32",
            False,
        ),
        ("v71", str(v71_ckpt) if v71_ckpt.is_file() else "__synthetic__", "bf16", False),
        ("v72", v72_opp_str, "bf16", False),
    ]

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="ext_tpu_cpu_") as tmpdir:
        tmp = Path(tmpdir)
        json_paths: list[Path] = []
        for idx, (opp_type, opp_ckpt_s, opp_prec, opp_fp32) in enumerate(specs):
            t0 = time.perf_counter()
            json_out = tmp / f"eval_{opp_type}.json"
            cfg = ExtEvalConfig(
                cand_ckpt=cand_str,
                opp_type=opp_type,
                opp_ckpt=opp_ckpt_s,
                cand_arch="14m",
                opp_arch="14m",
                opp_prec=opp_prec,
                opp_fp32=opp_fp32,
                tables_dir=str(DEFAULT_TABLES_DIR),
                games=games,
                cohort_batch=batch_per_cohort,
                nn_buckets=(batch_per_cohort,),
                p2_buckets=(batch_per_cohort,),
                seed=seed,
                bidirectional=True,
                indep_dir_seeds=True,
                use_aivat=True,
                json_out=str(json_out),
            )
            opp_override = None
            if opp_type == "epsilon760" and opp_ckpt_s == "__synthetic__":
                opp_override = _SyntheticEpsilonAdapter(
                    _make_synthetic_epsilon_params(seed=0), opp_prec, cpu_dev
                )

            # Use explicit ExtEvalPool for opponents 0..2 and default create_ext_eval_pool on v72.
            pool = (
                None
                if idx == 3
                else pool_cls(
                    tables_dir=str(DEFAULT_TABLES_DIR),
                    batch_per_cohort=batch_per_cohort,
                    num_cohorts=2,
                    num_threads=0,
                    opp_type=opp_type,
                )
            )
            if pool is not None:
                assert int(pool.batch_per_cohort) == batch_per_cohort
                assert int(pool.num_cohorts) == 2

            rec = evaluate_ext_tpu(
                cfg,
                pool=pool,
                device=cpu_dev,
                hero_params_override=hero_params,
                opp_adapter_override=opp_override,
            )
            _assert_eval_summary_invariants(rec, expected_games=games)
            assert json_out.is_file()
            disk_rec = json.loads(json_out.read_text(encoding="utf-8"))
            assert disk_rec["games_completed"] == games
            results[opp_type] = rec
            json_paths.append(json_out)

            if opp_type in repeat_opps:
                # Re-use existing pool on epsilon760 (verifies reset hygiene) & fresh pool on v72.
                rec2 = evaluate_ext_tpu(
                    cfg,
                    pool=pool,
                    device=cpu_dev,
                    hero_params_override=hero_params,
                    opp_adapter_override=opp_override,
                )
                _assert_bit_exact_repeat(rec, rec2, opp_type)

            print(
                f"[PASS] E2E CPU {opp_type:10s} "
                f"[g={rec['games_completed']}, PL120={rec['arena_pl120']:+.2f}, "
                f"MR={rec['mean_rank']:.3f}, kyoku_1v3={rec['combat']['kyokus']}, "
                f"repeat={'OK' if opp_type in repeat_opps else 'skip'}, "
                f"{time.perf_counter() - t0:.2f}s]"
            )

        # Verify ClearML logger acceptance (both Python API and CLI --dry-run on all 4 JSONs).
        clearml_mod = _import_clearml_eval_log()
        logger = _RecordingLogger()
        for opp_type, rec in results.items():
            clearml_mod.log_eval_record(logger, rec, opp_type, 0)
        red_flags = {
            series: val for title, series, val, _ in logger.scalars if title == "Alerts/Red_Flags"
        }
        for opp_type in results:
            for pfx in ("conservation", "aivat_bias", "aivat_hotelling_hausman", "search_lat_red"):
                assert red_flags.get(f"{pfx}_{opp_type}", 0.0) == 0.0, (
                    f"ClearML RED alert {pfx}_{opp_type} fired"
                )
        ext_recs = {
            "mortal0308": results["mortal0308"],
            "epsilon760": results["epsilon760"],
            "hydra711": results["v71"],
        }
        ext3, dual = clearml_mod.log_composite_and_dual_ruler(logger, ext_recs, 0)
        expected_se_method = (
            "paired_quad_cov" if games >= 16 else "conservative_shared_wall_rho0.11"
        )
        assert ext3 is not None and ext3["se_method"] == expected_se_method
        assert dual is not None and bool(dual["mortal_fp32_verified"])

        cli_proc = subprocess.run(
            [
                sys.executable,
                str(CLEARML_EVAL_LOG_SCRIPT),
                "--dry-run",
                "--name",
                "test_ext_tpu_parity_cpu",
                *[str(p) for p in json_paths],
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_proc.returncode == 0, (
            f"v72_clearml_eval_log.py --dry-run failed (rc={cli_proc.returncode}):\n"
            f"{cli_proc.stdout}\n{cli_proc.stderr}"
        )
        assert "EXT-PAIRED" in cli_proc.stdout and "DUAL-RULER=" in cli_proc.stdout
        print(
            f"[PASS] ClearML JSON dry-run accepted all 4 evals "
            f"(scalars={len(logger.scalars)}, se_method={ext3['se_method']})"
        )
    return results


def _run_cuda_direct_net_parity(
    *,
    parity_tool: Path,
    mortal_ckpt: Path,
    epsilon_ckpt: Path,
    seed: int,
) -> None:
    """Verify exact FP32 net parity vs CUDA `hydra3_ext_parity_tool` (`mortal-net`, `epsilon-net`)."""
    assert parity_tool.is_file(), f"Missing CUDA parity tool: {parity_tool}"
    assert mortal_ckpt.is_file(), f"Missing real Mortal weights: {mortal_ckpt}"
    assert epsilon_ckpt.is_file(), f"Missing real Epsilon weights: {epsilon_ckpt}"
    pool_cls = _import_ext_eval_pool()
    cuda_env = _cuda_subprocess_env()
    rng = np.random.default_rng(777)

    with tempfile.TemporaryDirectory(prefix="ext_net_parity_") as tmpdir:
        tmp = Path(tmpdir)

        # 1. Mortal v4 FP32 direct net parity (real ExtEvalPool states + synthetic states).
        m_params = load_mortal_v4_params(mortal_ckpt)
        m_pool = pool_cls(
            tables_dir=str(DEFAULT_TABLES_DIR),
            batch_per_cohort=8,
            num_cohorts=2,
            num_threads=0,
            opp_type="mortal0308",
        )
        m_pool.reset_ext_eval(seed=seed, total_games=16, bidirectional=True, opp_type="mortal0308")
        m_prep = m_pool.prepare_cohort_initial(0, (8,), (8,))
        m_obs_list: list[np.ndarray] = []
        m_mask_list: list[np.ndarray] = []
        n_m_real = int(m_prep.get("n_opp", 0))
        if n_m_real > 0:
            raw_obs = np.asarray(m_prep["opp_obs"], dtype=np.float32)[:n_m_real]
            obs_nchw_real = (
                np.transpose(raw_obs, (0, 2, 1)) if raw_obs.shape[1] == MORTAL_SEQ_LEN else raw_obs
            )
            m_obs_list.append(np.ascontiguousarray(obs_nchw_real, dtype=np.float32))
            m_mask_list.append(
                np.ascontiguousarray(m_prep["opp_mask46"][:n_m_real], dtype=np.uint8)
            )

        n_m_syn = max(4, 12 - n_m_real)
        syn_obs = rng.normal(0.0, 0.25, size=(n_m_syn, MORTAL_IN_CH, MORTAL_SEQ_LEN)).astype(
            np.float32
        )
        syn_mask = np.zeros((n_m_syn, MORTAL_ACT_SPACE), dtype=np.uint8)
        for i in range(n_m_syn):
            syn_mask[i, [i % 34, (i * 5 + 3) % 34, (i * 7 + 11) % 34, 45]] = 1
        m_obs_list.append(syn_obs)
        m_mask_list.append(syn_mask)

        all_obs = np.ascontiguousarray(np.concatenate(m_obs_list, axis=0), dtype=np.float32)
        all_mask = np.ascontiguousarray(np.concatenate(m_mask_list, axis=0), dtype=np.uint8)
        n_m = int(all_obs.shape[0])
        jax_q, jax_act = mortal_v4_forward_xla(
            m_params, jnp.asarray(all_obs), jnp.asarray(all_mask), nlc=False, precision="fp32"
        )
        m_bin = tmp / "mortal_fp32.bin"
        with m_bin.open("wb") as fh:
            fh.write(struct.pack("<i", n_m))
            fh.write(all_obs.astype("<f4").tobytes())
            fh.write(all_mask.astype(np.uint8).tobytes())
            fh.write(np.asarray(jax_q, dtype="<f4").tobytes())
            fh.write(np.asarray(jax_act, dtype="<i4").tobytes())

        m_proc = subprocess.run(
            [str(parity_tool), "mortal-net", str(mortal_ckpt), str(m_bin), "fp32"],
            cwd=str(REPO_ROOT),
            env=cuda_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert m_proc.returncode == 0, f"mortal-net tool failed:\n{m_proc.stdout}\n{m_proc.stderr}"
        m_match = re.search(
            r"MORTAL_NET_PARITY prec=\S+ n=(\d+) agree=(\d+)/(\d+) \([^)]+\) "
            r"max_q_diff=([0-9eE.+\-]+) mean_q_diff=([0-9eE.+\-]+)",
            m_proc.stdout,
        )
        assert m_match is not None, f"Unparsed mortal-net output:\n{m_proc.stdout}"
        m_n, m_agree, m_max_d = (
            int(m_match.group(1)),
            int(m_match.group(2)),
            float(m_match.group(4)),
        )
        assert m_agree == m_n and m_max_d < 5.0e-4, (
            f"Mortal CUDA FP32 parity failed: {m_proc.stdout.strip()}"
        )
        print(f"[PASS] CUDA direct {m_proc.stdout.strip()} (real={n_m_real}, syn={n_m_syn})")

        # 2. Epsilon-Prism v760 FP32 direct net parity (real ExtEvalPool rows + synthetic rows).
        e_params = load_epsilon_v760_params(epsilon_ckpt)
        e_pool = pool_cls(
            tables_dir=str(DEFAULT_TABLES_DIR),
            batch_per_cohort=8,
            num_cohorts=2,
            num_threads=0,
            opp_type="epsilon760",
        )
        e_pool.reset_ext_eval(seed=seed, total_games=16, bidirectional=True, opp_type="epsilon760")
        e_prep = e_pool.prepare_cohort_initial(0, (8,), (8,))
        eps_rows: list[dict[str, Any]] = []
        n_e_real = int(e_prep.get("n_opp", 0))
        if n_e_real > 0:
            eb = e_prep["opp_batch"]
            for i in range(n_e_real):
                ne = int(eb["n_events"][i])
                nt = int(eb["n_trans"][i])
                na = int(eb["n_actions"][i])
                s_i = EPS_FIXED + ne
                eps_rows.append(
                    {
                        "n_events": ne,
                        "n_trans": nt,
                        "n_actions": na,
                        "round_cat": np.asarray(eb["round_cat"][i], dtype=np.int32),
                        "round_scalar": np.asarray(eb["round_scalar"][i], dtype=np.float32).reshape(
                            1
                        ),
                        "seat_cat": np.asarray(eb["seat_cat"][i], dtype=np.int32),
                        "seat_scalar": np.asarray(eb["seat_scalar"][i], dtype=np.float32),
                        "tile_cat": np.asarray(eb["tile_cat"][i], dtype=np.int32),
                        "event_cat": np.asarray(eb["event_cat"][i, :ne], dtype=np.int32),
                        "event_scalar": np.asarray(
                            eb["event_scalar"][i, :ne], dtype=np.float32
                        ).reshape(ne),
                        "rel_codes": np.asarray(eb["rel_codes"][i, :s_i, :s_i], dtype=np.int16),
                        "trans_cat": np.asarray(eb["trans_cat"][i, :nt], dtype=np.int32),
                        "trans_scalar": np.asarray(eb["trans_scalar"][i, :nt], dtype=np.float32),
                        "trans_code": np.asarray(eb["trans_code"][i, :nt], dtype=np.int32),
                        "discard_exact": np.asarray(eb["discard_exact"][i, :nt], dtype=np.float32),
                        "action_col": np.asarray(eb["action_col"][i, :na], dtype=np.int32),
                        "action_exact": np.asarray(eb["action_exact"][i, :na], dtype=np.float32),
                        "prior": np.asarray(eb["prior"][i, :na], dtype=np.float32),
                    }
                )
        eps_rows.extend(
            _make_synthetic_epsilon_row(rng, n_events=ne_syn) for ne_syn in (0, 4, 8, 12)
        )

        e_bin = tmp / "epsilon_fp32.bin"
        with e_bin.open("wb") as fh:
            fh.write(struct.pack("<i", len(eps_rows)))
            for row in eps_rows:
                sc, ch = epsilon_forward_single(e_params, row, precision="fp32")
                ne, nt, na = int(row["n_events"]), int(row["n_trans"]), int(row["n_actions"])
                fh.write(struct.pack("<4i", ne, nt, na, int(ch)))
                for key, dt in (
                    ("round_cat", "<i4"),
                    ("round_scalar", "<f4"),
                    ("seat_cat", "<i4"),
                    ("seat_scalar", "<f4"),
                    ("tile_cat", "<i4"),
                    ("event_cat", "<i4"),
                    ("event_scalar", "<f4"),
                    ("rel_codes", "<i2"),
                    ("trans_cat", "<i4"),
                    ("trans_scalar", "<f4"),
                    ("trans_code", "<i4"),
                    ("discard_exact", "<f4"),
                    ("action_col", "<i4"),
                    ("action_exact", "<f4"),
                    ("prior", "<f4"),
                ):
                    fh.write(np.ascontiguousarray(row[key], dtype=dt).tobytes())
                fh.write(np.ascontiguousarray(sc, dtype="<f4").tobytes())

        e_proc = subprocess.run(
            [str(parity_tool), "epsilon-net", str(epsilon_ckpt), str(e_bin), "fp32"],
            cwd=str(REPO_ROOT),
            env=cuda_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert e_proc.returncode == 0, f"epsilon-net tool failed:\n{e_proc.stdout}\n{e_proc.stderr}"
        e_match = re.search(
            r"EPSILON_NET_PARITY prec=\S+ n=(\d+) agree=(\d+)/(\d+) \([^)]+\) "
            r"max_score_diff=([0-9eE.+\-]+)",
            e_proc.stdout,
        )
        assert e_match is not None, f"Unparsed epsilon-net output:\n{e_proc.stdout}"
        e_n, e_agree, e_max_d = (
            int(e_match.group(1)),
            int(e_match.group(2)),
            float(e_match.group(4)),
        )
        assert e_agree == e_n and e_max_d < 5.0e-4, (
            f"Epsilon CUDA FP32 parity failed: {e_proc.stdout.strip()}"
        )
        print(
            f"[PASS] CUDA direct {e_proc.stdout.strip()} "
            f"(real={n_e_real}, syn={len(eps_rows) - n_e_real})"
        )


def _compare_cuda_vs_tpu_eval(
    opp_type: str,
    cuda_rec: dict[str, Any],
    tpu_rec: dict[str, Any],
    *,
    tol: ParityTolerances,
    strict_exact: bool,
) -> None:
    """Print detailed per-quad & metric diagnostics and assert CUDA vs TPU eval parity."""
    assert int(cuda_rec["games_completed"]) == int(tpu_rec["games_completed"])
    assert int(cuda_rec["quads_completed"]) == int(tpu_rec["quads_completed"])
    assert bool(cuda_rec["aivat_applied"]) == bool(tpu_rec["aivat_applied"])

    c_pl120 = 120.0 * float(cuda_rec["arena_pl_raw"])
    t_pl120 = 120.0 * float(tpu_rec["arena_pl_raw"])
    c_mr, t_mr = float(cuda_rec["mean_rank"]), float(tpu_rec["mean_rank"])
    c_sc, t_sc = float(cuda_rec["mean_score"]), float(tpu_rec["mean_score"])
    c_rr = [float(x) for x in cuda_rec["rank_rates"]]
    t_rr = [float(x) for x in tpu_rec["rank_rates"]]
    c_q = [float(x) for x in cuda_rec.get("quad_pl120_net", [])]
    t_q = [float(x) for x in tpu_rec.get("quad_pl120_net", [])]
    assert len(c_q) == len(t_q), f"[{opp_type}] quad_pl120_net length {len(c_q)} != {len(t_q)}"

    exact_quads = 0
    max_q_diff = 0.0
    print(f"\n[CUDA-PARITY {opp_type}] Per-quad & summary comparison:")
    for qi, (cq, tq) in enumerate(zip(c_q, t_q)):
        qd = abs(tq - cq)
        max_q_diff = max(max_q_diff, qd)
        tag = "EXACT" if qd <= 1.0e-3 else "TIE-FLIP"
        if qd <= 1.0e-3:
            exact_quads += 1
        print(
            f"  quad[{qi}]: cuda_pl120={cq:+7.2f}  tpu_pl120={tq:+7.2f}  delta={tq - cq:+7.2f} ({tag})"
        )

    for dk in ("dir_1v3", "dir_3v1_opp"):
        cd, td = cuda_rec[dk], tpu_rec[dk]
        print(
            f"  {dk:11s}: cuda(PL120={120.0 * float(cd['arena_pl_raw']):+7.2f}, "
            f"MR={float(cd['mean_rank']):.4f}, score={float(cd['mean_score']):.0f}) | "
            f"tpu(PL120={120.0 * float(td['arena_pl_raw']):+7.2f}, "
            f"MR={float(td['mean_rank']):.4f}, score={float(td['mean_score']):.0f})"
        )

    c_cb, t_cb = cuda_rec["combat"], tpu_rec["combat"]
    max_cb_diff = max(
        abs(float(t_cb[k]) - float(c_cb[k]))
        for k in ("win_rate", "dealin_rate", "riichi_rate", "call_rate")
    )
    print(
        f"  net        : PL120 cuda={c_pl120:+.2f} tpu={t_pl120:+.2f} (d={t_pl120 - c_pl120:+.2f}) | "
        f"MR cuda={c_mr:.4f} tpu={t_mr:.4f} | score cuda={c_sc:.0f} tpu={t_sc:.0f}"
    )
    print(
        f"  combat 1v3 : kyoku cuda={c_cb['kyokus']} tpu={t_cb['kyokus']} | "
        f"win={c_cb['win_rate']:.3f}/{t_cb['win_rate']:.3f} "
        f"di={c_cb['dealin_rate']:.3f}/{t_cb['dealin_rate']:.3f} "
        f"rii={c_cb['riichi_rate']:.3f}/{t_cb['riichi_rate']:.3f} "
        f"call={c_cb['call_rate']:.3f}/{t_cb['call_rate']:.3f}"
    )

    if strict_exact:
        assert max_q_diff <= 1.0e-3 and abs(t_pl120 - c_pl120) <= 1.0e-3, (
            f"[{opp_type}] --strict-exact failed: max_q_diff={max_q_diff:.4f}"
        )
    else:
        assert abs(t_pl120 - c_pl120) <= tol.max_pl120_diff, (
            f"[{opp_type}] PL120 diff {t_pl120 - c_pl120:+.2f} exceeds {tol.max_pl120_diff}"
        )
        assert abs(t_mr - c_mr) <= tol.max_mean_rank_diff, (
            f"[{opp_type}] MR diff {t_mr - c_mr:+.4f} exceeds {tol.max_mean_rank_diff}"
        )
        assert abs(t_sc - c_sc) <= tol.max_mean_score_diff, (
            f"[{opp_type}] score diff {t_sc - c_sc:+.1f} exceeds {tol.max_mean_score_diff}"
        )
        rr_diff = max(abs(a - b) for a, b in zip(t_rr, c_rr))
        assert rr_diff <= tol.max_rank_rate_diff, (
            f"[{opp_type}] rank_rates max diff {rr_diff:.4f} exceeds {tol.max_rank_rate_diff}"
        )
        assert max_cb_diff <= tol.max_combat_rate_diff, (
            f"[{opp_type}] combat rate diff {max_cb_diff:.4f} exceeds {tol.max_combat_rate_diff}"
        )

    status = (
        "EXACT_BIT_MATCH"
        if (max_q_diff <= 1.0e-3 and int(c_cb["kyokus"]) == int(t_cb["kyokus"]))
        else "NEAR_EXACT_TIE_FLIP"
    )
    print(f"[PASS] CUDA vs TPU {opp_type:10s} [{status}, exact_quads={exact_quads}/{len(c_q)}]")


def run_cuda_parity_suite(
    *,
    cuda_bin: Path = DEFAULT_CUDA_HYDRA3_BIN,
    parity_tool: Path = DEFAULT_CUDA_PARITY_TOOL,
    gpu: str = "rtx5070",
    games: int = 16,
    batch_per_cohort: int = 4,
    seed: int = 91000,
    cand_ckpt: Path = DEFAULT_V72_CAND_CKPT,
    mortal_ckpt: Path = DEFAULT_MORTAL_CKPT,
    epsilon_ckpt: Path = DEFAULT_EPSILON_CKPT,
    v71_ckpt: Path = DEFAULT_V71_CKPT,
    v72_opp_ckpt: Path = DEFAULT_V72_OPP_CKPT,
    strict_exact: bool = False,
) -> None:
    """Run direct CUDA net parity (`hydra3_ext_parity_tool`) + 4-opponent E2E eval parity."""
    assert cuda_bin.is_file(), f"Missing CUDA hydra3 binary: {cuda_bin}"
    assert cand_ckpt.is_file(), f"Missing real v7.2 candidate checkpoint: {cand_ckpt}"
    assert mortal_ckpt.is_file(), f"Missing real Mortal checkpoint: {mortal_ckpt}"
    assert epsilon_ckpt.is_file(), f"Missing real Epsilon weights: {epsilon_ckpt}"
    assert v71_ckpt.is_file(), f"Missing real Hydra 7.1.1 checkpoint: {v71_ckpt}"
    eff_v72_opp = v72_opp_ckpt if v72_opp_ckpt.is_file() else cand_ckpt

    _run_cuda_direct_net_parity(
        parity_tool=parity_tool,
        mortal_ckpt=mortal_ckpt,
        epsilon_ckpt=epsilon_ckpt,
        seed=seed,
    )

    _, hero_params = _resolve_hero_params(cand_ckpt, "14m")
    cpu_dev = jax.devices("cpu")[0]
    cuda_env = _cuda_subprocess_env()
    tol = ParityTolerances()

    opp_specs: list[tuple[str, Path, str, bool, list[str]]] = [
        ("mortal0308", mortal_ckpt, "fp32", True, ["--opp-fp32"]),
        ("epsilon760", epsilon_ckpt, "tf32", False, ["--opp-prec", "tf32"]),
        ("v71", v71_ckpt, "bf16", False, ["--opp-prec", "bf16"]),
        ("v72", eff_v72_opp, "bf16", False, ["--opp-arch", "14m", "--opp-prec", "bf16"]),
    ]

    with tempfile.TemporaryDirectory(prefix="ext_cuda_parity_") as tmpdir:
        tmp = Path(tmpdir)
        for opp_type, opp_path, opp_prec, opp_fp32, extra_cuda_flags in opp_specs:
            cuda_json = tmp / f"cuda_{opp_type}.json"
            tpu_json = tmp / f"tpu_{opp_type}.json"
            cuda_cmd = [
                str(cuda_bin),
                "eval-v72",
                "--gpu",
                gpu,
                "--cand-type",
                "v72",
                "--cand-arch",
                "14m",
                "--cand",
                str(cand_ckpt),
                "--opp-type",
                opp_type,
                "--opp",
                str(opp_path),
                *extra_cuda_flags,
                "--assets-dir",
                str(DEFAULT_TABLES_DIR),
                "--games",
                str(games),
                "--batch-games",
                str(games),
                "--utility-mode",
                "arena",
                "--uma-lambda",
                "8.5",
                "--seed",
                str(seed),
                "--bidirectional",
                "--aivat",
                "--json-out",
                str(cuda_json),
            ]
            c_proc = subprocess.run(
                cuda_cmd,
                cwd=str(REPO_ROOT),
                env=cuda_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert c_proc.returncode == 0, (
                f"CUDA eval-v72 ({opp_type}) failed (rc={c_proc.returncode}):\n"
                f"{c_proc.stdout}\n{c_proc.stderr}"
            )
            cuda_rec = json.loads(cuda_json.read_text(encoding="utf-8"))

            tpu_cfg = ExtEvalConfig(
                cand_ckpt=str(cand_ckpt),
                opp_type=opp_type,
                opp_ckpt=str(opp_path),
                cand_arch="14m",
                opp_arch="14m",
                opp_prec=opp_prec,
                opp_fp32=opp_fp32,
                tables_dir=str(DEFAULT_TABLES_DIR),
                games=games,
                cohort_batch=batch_per_cohort,
                nn_buckets=(batch_per_cohort,),
                p2_buckets=(batch_per_cohort,),
                seed=seed,
                bidirectional=True,
                indep_dir_seeds=True,
                use_aivat=True,
                utility_mode="arena",
                uma_lambda=8.5,
                json_out=str(tpu_json),
            )
            tpu_rec = evaluate_ext_tpu(
                tpu_cfg,
                device=cpu_dev,
                hero_params_override=hero_params,
            )
            _assert_eval_summary_invariants(tpu_rec, expected_games=games)
            _compare_cuda_vs_tpu_eval(
                opp_type, cuda_rec, tpu_rec, tol=tol, strict_exact=strict_exact
            )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Native TPU external eval parity & E2E test suite")
    ap.add_argument(
        "--cuda-parity",
        action="store_true",
        help="Also run RTX 5070 CUDA direct net + 4-opponent E2E parity checks",
    )
    ap.add_argument(
        "--cuda-only",
        action="store_true",
        help="Skip default CPU unit/E2E tests and run only --cuda-parity checks",
    )
    ap.add_argument(
        "--strict-exact",
        action="store_true",
        help="Require exact 0-tie-flip match in --cuda-parity mode",
    )
    ap.add_argument(
        "--full-mortal-pallas",
        action="store_true",
        help="Run all 54 blocks in CPU Pallas interpret=True (default: 4 blocks covering all paths)",
    )
    ap.add_argument(
        "--repeat-all",
        action="store_true",
        help="Run repeatability (run1 == run2) across all 4 opponents instead of epsilon760 + v72",
    )
    ap.add_argument("--gpu", default="rtx5070")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--batch-per-cohort", type=int, default=4)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--cand-ckpt", type=Path, default=DEFAULT_V72_CAND_CKPT)
    ap.add_argument("--mortal-ckpt", type=Path, default=DEFAULT_MORTAL_CKPT)
    ap.add_argument("--epsilon-ckpt", type=Path, default=DEFAULT_EPSILON_CKPT)
    ap.add_argument("--v71-ckpt", type=Path, default=DEFAULT_V71_CKPT)
    ap.add_argument("--v72-opp-ckpt", type=Path, default=DEFAULT_V72_OPP_CKPT)
    ap.add_argument("--cuda-bin", type=Path, default=DEFAULT_CUDA_HYDRA3_BIN)
    ap.add_argument("--parity-tool", type=Path, default=DEFAULT_CUDA_PARITY_TOOL)
    return ap.parse_args(argv)


def test_mortal_net_and_pallas_cpu() -> None:
    _run_mortal_net_and_pallas_cpu()


def test_epsilon_net_cpu() -> None:
    _run_epsilon_net_cpu()


def test_hydra711_net_cpu() -> None:
    _run_hydra711_net_cpu()


def test_e2e_ext_eval_all_opponents_cpu() -> None:
    _run_e2e_ext_eval_all_opponents_cpu()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    t_all = time.perf_counter()

    if not args.cuda_only:
        _run_mortal_net_and_pallas_cpu(args.mortal_ckpt, full_pallas=args.full_mortal_pallas)
        _run_epsilon_net_cpu(args.epsilon_ckpt)
        _run_hydra711_net_cpu(args.v71_ckpt)
        test_aivat_and_clearml_stats_unit()
        repeat_opps = (
            ("mortal0308", "epsilon760", "v71", "v72") if args.repeat_all else ("epsilon760", "v72")
        )
        _run_e2e_ext_eval_all_opponents_cpu(
            games=args.games,
            batch_per_cohort=args.batch_per_cohort,
            seed=args.seed,
            cand_ckpt=args.cand_ckpt,
            mortal_ckpt=args.mortal_ckpt,
            epsilon_ckpt=args.epsilon_ckpt,
            v71_ckpt=args.v71_ckpt,
            v72_opp_ckpt=args.v72_opp_ckpt,
            repeat_opps=repeat_opps,
        )

    if args.cuda_parity or args.cuda_only:
        run_cuda_parity_suite(
            cuda_bin=args.cuda_bin,
            parity_tool=args.parity_tool,
            gpu=args.gpu,
            games=args.games,
            batch_per_cohort=args.batch_per_cohort,
            seed=args.seed,
            cand_ckpt=args.cand_ckpt,
            mortal_ckpt=args.mortal_ckpt,
            epsilon_ckpt=args.epsilon_ckpt,
            v71_ckpt=args.v71_ckpt,
            v72_opp_ckpt=args.v72_opp_ckpt,
            strict_exact=args.strict_exact,
        )

    print(f"ALL EXT TPU PARITY TESTS PASSED! ({time.perf_counter() - t_all:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
