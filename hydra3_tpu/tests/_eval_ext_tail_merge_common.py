"""Unit and end-to-end mock tests for dual-cohort tail merging in `eval_ext_tpu.py`.

Covers:
1. `merge_alive_cap` resolution: 256 in 0-ply (and non-merged selectors) vs
   `min(2 * buckets[-1], 2 * cohort_batch, 2 * cohort_b)` in search mode with
   `select_merged_cohort_actions` (e.g. `2048` at `cohort_b=1024, max_bucket=1024`),
   while `_can_merge_hero_counts` and `_can_merge_opp_preps` strictly enforce
   `<= max_bucket` so zero new XLA bucket traces can ever be triggered.
2. Non-sticky fallback on transient `n_opp0 + n_opp1 > buckets[-1]` spikes vs permanent
   disable on structural opponent key incompatibility.
3. Safe `n_hero0 + n_hero1 <= buckets[-1]` guard on both lockstep entry and continuation
   with automatic resume once hero counts fit again.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import V72ModelConfig  # noqa: E402
from hydra3_tpu.ext import eval_ext_tpu as ext_mod  # noqa: E402


def _make_mortal_prep(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_alive: int,
    n_hero: int,
    n_opp: int,
    drop_opp_mask: bool = False,
    unpacked_mortal: bool = False,
) -> dict[str, Any]:
    tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
    for i in range(n_hero):
        tok[i, 0, 0] = np.uint16(((cohort + 1) * 97 + tick * 13 + i + 1) & 0xFFFF)
    prep: dict[str, Any] = {
        "cohort_done": False,
        "n_alive": int(n_alive),
        "n_hero": int(n_hero),
        "n_opp": int(n_opp),
        "b_hero": int(b_s),
        "b_opp": int(b_s),
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
        "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
        "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
    }
    if n_opp > 0:
        if unpacked_mortal:
            obs = np.zeros((b_s, 34, 4), dtype=np.float32)
            for i in range(n_opp):
                obs[i, 0, 0] = float((cohort + 1) * 31 + tick * 7 + i)
            prep["opp_obs"] = obs
        else:
            ob = np.zeros((b_s, 34, 15), dtype=np.uint32)
            oc = np.zeros((b_s, 34, 14), dtype=np.float32)
            for i in range(n_opp):
                ob[i, 0, 0] = np.uint32((cohort + 1) * 31 + tick * 7 + i)
            prep["opp_obs_bin"] = ob
            prep["opp_obs_cont"] = oc
        if not drop_opp_mask:
            prep["opp_mask46"] = np.ones((b_s, 46), dtype=np.uint8)
    return prep


def _make_v72_prep(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_alive: int,
    n_hero: int,
    n_opp: int,
    drop_opp_key: str | None = None,
) -> dict[str, Any]:
    tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
    for i in range(n_hero):
        tok[i, 0, 0] = np.uint16(((cohort + 1) * 89 + tick * 11 + i + 1) & 0xFFFF)
    prep: dict[str, Any] = {
        "cohort_done": False,
        "n_alive": int(n_alive),
        "n_hero": int(n_hero),
        "n_opp": int(n_opp),
        "b_hero": int(b_s),
        "b_opp": int(b_s),
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
        "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
        "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
    }
    if n_opp > 0:
        otok = np.zeros((b_s, 39, 128), dtype=np.uint16)
        for i in range(n_opp):
            otok[i, 0, 0] = np.uint16(((cohort + 1) * 23 + tick * 5 + i + 1) & 0xFFFF)
        prep["opp_tok_pad128_u16"] = otok
        prep["opp_events_u32"] = np.zeros((b_s, 72), dtype=np.uint32)
        prep["opp_event_lens"] = np.zeros((b_s,), dtype=np.int32)
        prep["opp_desc_bk"] = np.full((b_s, 32, 16), -1, dtype=np.int8)
        prep["opp_legal_counts"] = np.full((b_s,), 4, dtype=np.int32)
        if drop_opp_key is not None:
            prep.pop(drop_opp_key, None)
    return prep


def _make_epsilon_batch(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_opp: int,
    ev_m: int = 112,
    tr_m: int = 96,
    act_m: int = 48,
    row_offset: int = 0,
) -> dict[str, np.ndarray]:
    rc = np.zeros((b_s, 21), dtype=np.int32)
    for i in range(n_opp):
        rc[i, 0] = np.int32((cohort + 1) * 41 + tick * 17 + row_offset + i + 1)
    rel_attr = np.zeros((b_s, 39 + ev_m, 9), dtype=np.int16)
    rel_attr[:, 0, 2] = ev_m + 1
    return {
        "round_cat": rc,
        "event_cat": np.zeros((b_s, ev_m, 12), dtype=np.int32),
        "event_scalar": np.zeros((b_s, ev_m, 1), dtype=np.float32),
        "n_events": np.full((b_s,), ev_m, dtype=np.int32),
        "rel_attr": rel_attr,
        "trans_cat": np.zeros((b_s, tr_m, 18), dtype=np.int32),
        "action_col": np.zeros((b_s, act_m, 6), dtype=np.int32),
        "n_actions": np.full((b_s,), min(act_m, 14), dtype=np.int32),
    }


def _make_epsilon_prep(
    cohort: int,
    tick: int,
    *,
    b_s: int,
    n_alive: int,
    n_hero: int,
    n_opp: int,
    ev_m: int = 112,
    tr_m: int = 96,
    act_m: int = 48,
    n_strag: int = 0,
) -> dict[str, Any]:
    tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
    for i in range(n_hero):
        tok[i, 0, 0] = np.uint16(((cohort + 1) * 79 + tick * 19 + i + 1) & 0xFFFF)
    prep: dict[str, Any] = {
        "cohort_done": False,
        "n_alive": int(n_alive),
        "n_hero": int(n_hero),
        "n_opp": int(n_opp),
        "b_hero": int(b_s),
        "b_opp": int(b_s),
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
        "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
        "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
    }
    if n_opp > 0:
        ns = max(0, min(int(n_strag), int(n_opp) - 1))
        nm = int(n_opp) - ns
        prep["n_opp_main"] = nm
        prep["n_opp_strag"] = ns
        prep["opp_batch"] = _make_epsilon_batch(
            cohort, tick, b_s=b_s, n_opp=nm, ev_m=ev_m, tr_m=tr_m, act_m=act_m, row_offset=0
        )
        if ns > 0:
            prep["opp_batch_strag"] = _make_epsilon_batch(
                cohort,
                tick,
                b_s=min(b_s, 64) if b_s >= 64 else b_s,
                n_opp=ns,
                ev_m=112,
                tr_m=96,
                act_m=48,
                row_offset=nm,
            )
    return prep


def _make_synth_dir_quads(
    rng: np.random.Generator,
    nq: int,
    bias_logits: np.ndarray,
    *,
    shared_seed_effect: np.ndarray | None = None,
    cv_override: np.ndarray | None = None,
    cv_bias: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate simplex rank-rate quads + zero-mean CVs for directional AIVAT testing."""
    if cv_override is None:
        cv = rng.normal(0.0, 1.0, size=(nq, ext_mod.AIVAT_CHANNELS))
        cv -= np.mean(cv, axis=0, keepdims=True)
        if cv_bias != 0.0:
            cv[:, 0] += cv_bias
    else:
        cv = np.array(cv_override, dtype=np.float64, copy=True)
    seed_eff = (
        np.zeros((nq, 4), dtype=np.float64)
        if shared_seed_effect is None
        else np.asarray(shared_seed_effect, dtype=np.float64)
    )
    cv_eff = 0.32 * np.column_stack((cv[:, 0], 0.45 * cv[:, 1], -0.45 * cv[:, 1], -cv[:, 0]))
    logits = bias_logits[None, :] + seed_eff + cv_eff + rng.normal(0.0, 0.04, size=(nq, 4))
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    scores = 25000.0 + 4000.0 * (probs[:, 0] - probs[:, 3])
    return probs, scores, cv


__all__ = [
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Callable",
    "Path",
    "V72ModelConfig",
    "_make_epsilon_batch",
    "_make_epsilon_prep",
    "_make_mortal_prep",
    "_make_synth_dir_quads",
    "_make_v72_prep",
    "annotations",
    "ext_mod",
    "importlib",
    "json",
    "math",
    "np",
    "os",
    "patch",
    "sys",
    "types",
]
