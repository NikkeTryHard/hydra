from __future__ import annotations

# ruff: noqa: E402
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_search_tpu  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    HEAD_DIM,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    infer_model_cfg_from_ckpt,
    infer_preset_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import expected_param_specs, init_model_params


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _cpp_estimate_param_count(cfg: V72ModelConfig) -> int:
    """Python mirror of `v72_estimate_param_count` in `v72_config.hpp`."""
    w = cfg.width
    d = cfg.depth
    h = cfg.heads
    f = cfg.ff_dim
    ed = 128
    hlb = 21
    total = w * cfg.wire_width + w * cfg.tok_ext_cols + 39 * w + w
    if cfg.enable_event_gru:
        total += 66 * ed + 2 * (5 * ed + ed) + 6 * ed * ed + 6 * ed + w * (2 * ed)
    per_blk = (
        4 * w * w
        + w * w
        + 3 * w * f
        + 4 * w
        + (h * cfg.graph_edge_types if cfg.enable_graph_bias else 0)
    )
    total += d * per_blk + w
    if cfg.enable_attn_res:
        total += (2 * cfg.eff_depth + 1) * w
    if cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        total += (cfg.rec_loops - 1) * w
    total += (12 if cfg.is_v73_wire else 11) * w * w + (37 + 4 + 1 + 16 + hlb) * w + 19 + hlb
    if cfg.is_v73_wire:
        total += (3 + cfg.cand_feat_cols) * w
        if cfg.enable_cand_direct and not cfg.is_priv_qcritic:
            total += 13 * cfg.cand_feat_cols
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4:
        total += 4 * w + 4
    if not cfg.is_priv_qcritic:
        total += (128 + 128 + 384 + 3 + 3) * w + (4 * 37) + 6
    return total


def _make_tiny_batch(batch_size: int, wire_version: int, seed: int = 17) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    max_ev = MAX_EVENTS_V73 if wire_version >= 7 else MAX_EVENTS_V72
    tok_pub = _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(batch_size, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    tok_priv_ex = _f32_to_bf16_u16(
        rng.normal(0.0, 0.3, size=(batch_size, SEQ_LEN, PRIV_EXTRA_COLS))
    )
    tok_ext = (
        _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(batch_size, SEQ_LEN, TOK_EXT_COLS_V73)))
        if wire_version >= 7
        else None
    )
    cand_feat = (
        _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(batch_size, 32, CAND_FEAT_COLS_V73)))
        if wire_version >= 7
        else None
    )
    events = np.zeros((batch_size, max_ev), dtype=np.uint32)
    event_lens = np.full((batch_size,), 6, dtype=np.int32)
    for b in range(batch_size):
        for t in range(6):
            events[b, t] = np.uint32(((t % 4) << 18) | (1 << 12) | ((b + t) % 34))
    desc_bk = np.zeros((batch_size, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    for b in range(batch_size):
        for k in range(4):
            desc_bk[b, k, 0] = 1
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 2] = 0
            desc_bk[b, k, 3] = (k + 3 * b) % 34
    out: dict[str, jax.Array] = {
        "tok_pub": jnp.asarray(tok_pub, dtype=jnp.uint16),
        "tok_priv_ex": jnp.asarray(tok_priv_ex, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.full((batch_size,), 4, dtype=jnp.int32),
    }
    if tok_ext is not None and cand_feat is not None:
        out["tok_ext"] = jnp.asarray(tok_ext, dtype=jnp.uint16)
        out["cand_feat"] = jnp.asarray(cand_feat, dtype=jnp.uint16)
    return out


class _FakeSearchPool:
    """Deterministic 2-slot ragged+rect search pool mock validating single-threaded WorkPool safety."""

    def __init__(self, batch_size: int = 32) -> None:
        self.batch_size = int(batch_size)
        self._busy = threading.Lock()
        self.slots: list[dict[str, Any]] = [self._alloc_slot(), self._alloc_slot()]
        self.seen_seeds: list[int] = []

    def _alloc_slot(self) -> dict[str, Any]:
        cap = self.batch_size
        return {
            "tok_pub_u16": np.zeros((cap, 39, 128), dtype=np.uint16),
            "priv_extra_u16": np.zeros((cap, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((cap, 72), dtype=np.uint32),
            "event_lens": np.ones((cap,), dtype=np.int32),
            "desc_bk": np.zeros((cap, 32, 16), dtype=np.int8),
            "legal_counts": np.full((cap,), 4, dtype=np.int32),
            "active": np.zeros((cap,), dtype=np.uint8),
            "latched": np.zeros((cap,), dtype=np.uint8),
            "leaf_util": np.zeros((cap,), dtype=np.float32),
            "root_seat": np.zeros((cap,), dtype=np.int32),
            "actor_seat": np.zeros((cap,), dtype=np.int32),
            "max_ply": np.zeros((cap,), dtype=np.int32),
            "ply_done": np.zeros((cap,), dtype=np.int32),
            "n_lanes": 0,
            "seed": 0,
        }

    def _acquire_workpool(self) -> None:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Concurrent WorkPool reentrancy detected in mock!")

    def load_stage2_wave_ragged(
        self,
        slot_id: int,
        _sb_list: list[bytes],
        worlds: np.ndarray,
        pair_root_idx: np.ndarray,
        pair_cand_actions: np.ndarray,
        *,
        world_valid: np.ndarray | None = None,
        pair_max_ply: np.ndarray | None = None,
        wave_seed: int = 0,
        payoff: np.ndarray | None = None,
        active_bucket: int = 0,
    ) -> int:
        _ = (world_valid, payoff, active_bucket)
        self._acquire_workpool()
        try:
            bk = self.slots[slot_id]
            k_w = int(worlds.shape[1])
            n_pairs = int(pair_cand_actions.shape[0])
            n_lanes = n_pairs * k_w
            bk["n_lanes"] = n_lanes
            bk["seed"] = int(wave_seed)
            self.seen_seeds.append(int(wave_seed))
            bk["active"][:] = 0
            bk["latched"][:] = 0
            bk["leaf_util"][:] = 0.0
            bk["ply_done"][:] = 0
            for p_i in range(n_pairs):
                r_i = int(pair_root_idx[p_i])
                ca = int(pair_cand_actions[p_i])
                mp = int(pair_max_ply[p_i]) if pair_max_ply is not None else 2
                for kw in range(k_w):
                    lane = p_i * k_w + kw
                    bk["active"][lane] = 1
                    bk["root_seat"][lane] = r_i & 3
                    bk["actor_seat"][lane] = (r_i + 1 + (kw & 1)) & 3
                    bk["max_ply"][lane] = mp
                    bk["tok_pub_u16"][lane, 0, 0] = np.uint16((ca + 17 * kw + r_i) & 0xFFFF)
                    bk["leaf_util"][lane] = np.float32(0.01 * (ca + 1) + 0.001 * kw)
            return n_lanes
        finally:
            self._busy.release()

    def step_wave(
        self,
        slot_id: int,
        actions: np.ndarray,
        *,
        actions_are_cand_idx: bool = True,
        payoff: np.ndarray | None = None,
        skip_hero_turn: bool = False,
    ) -> int:
        _ = (actions_are_cand_idx, payoff)
        self._acquire_workpool()
        try:
            bk = self.slots[slot_id]
            n_lanes = int(bk["n_lanes"])
            n_act = 0
            for lane in range(n_lanes):
                if bk["active"][lane] == 0:
                    continue
                if skip_hero_turn and bk["actor_seat"][lane] == bk["root_seat"][lane]:
                    n_act += 1
                    continue
                act = int(actions[lane])
                bk["leaf_util"][lane] += np.float32(0.05 * (act + 1))
                bk["ply_done"][lane] += 1
                bk["actor_seat"][lane] = (bk["actor_seat"][lane] + 1) & 3
                if (lane % 5 == 0) and bk["ply_done"][lane] >= 1:
                    bk["active"][lane] = 0
                    bk["latched"][lane] = 1
                else:
                    n_act += 1
            return n_act
        finally:
            self._busy.release()

    def encode_open_leaves_priv(self, slot_id: int) -> None:
        self._acquire_workpool()
        try:
            bk = self.slots[slot_id]
            n_lanes = int(bk["n_lanes"])
            bk["priv_extra_u16"][:n_lanes, 0, 0] = bk["tok_pub_u16"][:n_lanes, 0, 0] + np.uint16(7)
        finally:
            self._busy.release()

    def get_slot_views(self, slot_id: int) -> dict[str, Any]:
        return self.slots[slot_id]


__all__ = [
    "CAND_FEAT_COLS_V73",
    "HEAD_DIM",
    "MAX_EVENTS_V72",
    "MAX_EVENTS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_TPU_SCRIPTS_DIR",
    "Any",
    "Path",
    "ThreadPoolExecutor",
    "V72ModelConfig",
    "_FakeSearchPool",
    "_cpp_estimate_param_count",
    "_f32_to_bf16_u16",
    "_make_tiny_batch",
    "_p",
    "eval_search_tpu",
    "expected_param_specs",
    "forward_model",
    "infer_model_cfg_from_ckpt",
    "infer_preset_from_ckpt",
    "init_model_params",
    "jax",
    "jnp",
    "np",
    "os",
    "re",
    "supports_vertical_vmem_backbone",
    "sys",
    "threading",
    "time",
]
