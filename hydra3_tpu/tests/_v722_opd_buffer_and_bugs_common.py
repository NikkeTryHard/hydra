from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")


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

_REPO_ROOT = Path(__file__).resolve().parents[2]


_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"


if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


from hydra3_tpu.config import V72ModelConfig, V72RlConfig  # noqa: E402
from hydra3_tpu.opd_buffer import OPD_SHARD_KEYS, OpdShardBuffer  # noqa: E402
from hydra3_tpu.safetensors_io import (  # noqa: E402
    READING_HEAD_KEYS,
    init_model_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import (  # noqa: E402
    Hydra3TpuTrainer,
    _accumulate_hero_kyoku_outcomes,
    _select_prism_bifurcation_slots,
    build_commitment_gate_q_beh_bk,
    make_initial_train_state,
    sample_gumbel_with_commit_floor_dense_bk,
)


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rb) >> np.uint32(16)).astype(np.uint16)


def _write_mock_opd_shard(
    out_dir: Path,
    shard_idx: int,
    n_rows: int,
    n_override: int,
    *,
    seed: int = 0,
    extreme_old_logits: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    tok = _f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(n_rows, 39, 128)).astype(np.float32))
    events = rng.integers(0, 64, size=(n_rows, 72), dtype=np.uint32)
    ev_lens = rng.integers(1, 16, size=(n_rows,), dtype=np.int32)
    desc = np.zeros((n_rows, 32, 16), dtype=np.int8)
    lc = np.full((n_rows,), 4, dtype=np.int32)
    for k in range(4):
        desc[:, k, 0] = k
        desc[:, k, 1] = 1
        desc[:, k, 3] = k
    ov_mask = np.zeros((n_rows,), dtype=np.bool_)
    ov_mask[:n_override] = True

    old_logits = np.zeros((n_rows, 32), dtype=np.float32)
    old_logits[:, :4] = rng.normal(0.0, 0.3, size=(n_rows, 4)).astype(np.float32)
    if extreme_old_logits:
        # Force huge KL(pi_theta || pi_old) > 0.25 against a near-uniform actor.
        old_logits[:, 0] = 12.0
        old_logits[:, 1:4] = -12.0

    sigma_star = np.zeros((n_rows, 32), dtype=np.float32)
    sigma_star[:n_override, 1] = 0.85
    sigma_star[:n_override, 0] = 0.15
    sigma_star[n_override:, 0] = 0.70
    sigma_star[n_override:, 1:4] = 0.10

    q_completed = np.zeros((n_rows, 32), dtype=np.float32)
    q_completed[:, :4] = rng.uniform(-0.2, 0.2, size=(n_rows, 4)).astype(np.float32)
    dq_gain = np.where(ov_mask, 0.04, 0.0).astype(np.float32)
    gamma_purif = np.ones((n_rows,), dtype=np.float32)
    delta_jensen = np.full((n_rows,), 0.005, dtype=np.float32)

    payload = {
        "tok_pub_u16": tok,
        "events_u32": events,
        "event_lens": ev_lens,
        "desc_bk": desc,
        "legal_counts": lc,
        "sigma_star": sigma_star,
        "q_completed": q_completed,
        "old_logits": old_logits,
        "override_mask": ov_mask,
        "dq_gain": dq_gain,
        "gamma_purif": gamma_purif,
        "delta_jensen": delta_jensen,
    }
    assert tuple(payload) == OPD_SHARD_KEYS
    final_path = out_dir / f"shard_{shard_idx:04d}.npz"
    tmp_path = out_dir / f".shard_{shard_idx:04d}.tmp.npz"
    with open(tmp_path, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp_path, final_path)
    return final_path


class _TinyMockPool:
    """Minimal self-contained CPU mock pool for fast end-to-end trainer S2/S3 wiring verification."""

    def __init__(self, num_cohorts: int, batch: int, seed: int = 123) -> None:
        self.num_cohorts = int(num_cohorts)
        self.batch = int(batch)
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views_by_c = [self._make_view(c) for c in range(self.num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B = self.batch
        rng = self._rng
        tok = _f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(B, 39, 128)).astype(np.float32))
        priv = np.zeros((B, 39, 16), dtype=np.float32)
        priv[:, 35:38, 0] = 1.0  # opp tenpai
        priv[:, 35:38, 1] = 0.0  # shanten 0
        priv[:, 0:34, 6:9] = 0.2  # danger pts
        priv_u16 = _f32_to_bf16_u16(priv)
        ev = rng.integers(0, 64, size=(B, 72), dtype=np.uint32)
        el = np.full((B,), 4, dtype=np.int32)
        desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
        aids_bk = np.zeros((B, 32), dtype=np.int32)
        lc = np.full((B,), 4, dtype=np.int32)
        for k in range(4):
            desc_bk[:, k, 0] = k
            desc_bk[:, k, 1] = 1
            desc_bk[:, k, 3] = k
            aids_bk[:, k] = k
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0] = 1
        return {
            "tok_pub_u16": tok,
            "tok_pub_pad128_u16": tok,
            "priv_extra_u16": priv_u16,
            "events_u32": ev,
            "event_lens": el,
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "cand_offsets": (np.arange(B, dtype=np.int32) * 4),
            "cand_action_id": aids_bk[:, :4].reshape(-1),
            "legal_counts": lc,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.full((B,), c % 4, dtype=np.int32),
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_open_mask": np.zeros((B,), dtype=np.uint8),
            "kyoku_dama_win_mask": np.zeros((B, 4), dtype=np.uint8),
            "kyoku_open_win_mask": np.zeros((B, 4), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "step_call_opp": np.zeros((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.zeros((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views_by_c[c]

    def step_and_encode(self, c: int, actions: np.ndarray, *_args: Any, **_kwargs: Any) -> None:
        del actions
        self._step_i += 1
        v = self._views_by_c[c]
        B = self.batch
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        is_k = (self._step_i % 2) == 0
        v["kyoku_done"][:] = 1 if is_k else 0
        v["term_done"][:] = 1 if (self._step_i % 4) == 0 else 0
        v["ds4_pts"].fill(0.0)
        v["step_ron"].fill(0)
        v["step_win_chosen"].fill(0)
        v["kyoku_open_mask"].fill(0)
        v["kyoku_dama_win_mask"].fill(0)
        if is_k:
            # Seat 0 wins +8000 Ron off seat 2 (-8000) -> 1 deal-in per 4 player-kyokus = 0.25.
            v["ds4_pts"][:, 0] = 80.0
            v["ds4_pts"][:, 2] = -80.0
            v["step_ron"][:] = 1
            v["step_win_chosen"][:] = 1
            v["kyoku_open_mask"][:] = 0b0001
            v["kyoku_dama_win_mask"][:, 0] = 1
            v["step_stats_u32"][:] = np.array(
                [B, 0, B, 0, B, B, B, 0, B, B if (self._step_i % 4) == 0 else 0],
                dtype=np.uint32,
            )
        else:
            v["step_stats_u32"].fill(0)


__all__ = [
    "OPD_SHARD_KEYS",
    "READING_HEAD_KEYS",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "OpdShardBuffer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_TinyMockPool",
    "_accumulate_hero_kyoku_outcomes",
    "_f32_to_bf16_u16",
    "_load_script_module",
    "_select_prism_bifurcation_slots",
    "_write_mock_opd_shard",
    "build_commitment_gate_q_beh_bk",
    "importlib",
    "init_model_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "np",
    "os",
    "params_to_numpy_f32",
    "sample_gumbel_with_commit_floor_dense_bk",
    "save_safetensors_numpy",
    "sys",
    "tempfile",
]
