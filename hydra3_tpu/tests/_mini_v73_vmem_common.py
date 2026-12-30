from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


_REPO_ROOT = Path(__file__).resolve().parents[2]


os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))


os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")


os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")


os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")


os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")


_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"


if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    READOUT_MODE_PER_TILE,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    infer_preset_from_ckpt,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params  # noqa: E402
from hydra3_tpu.kernels.dispatch import make_kernel_ops  # noqa: E402
from hydra3_tpu.model import ParamsDict, forward_model  # noqa: E402
from hydra3_tpu.rl_loss import privq_fork_pair_loss  # noqa: E402
from hydra3_tpu.safetensors_io import (  # noqa: E402
    count_params,
    expected_param_specs,
    init_model_params,
)
from hydra3_tpu.trainer import (  # noqa: E402
    _BACKBONE_S01_KEYS,
    Hydra3TpuTrainer,
    _backbone_s01_keys,
    boot_val_infer_params_to_dict,
    make_initial_train_state,
    pack_boot_val_infer_params,
    pack_rollout_infer_params,
    rollout_infer_params_to_dict,
)
from jax import export  # noqa: E402
from jax._src import mesh as jax_mesh  # noqa: E402

_MINI_PRESETS: tuple[str, ...] = ("5m", "5m_clean", "6m", "4m", "4m_nogru")


_ALL_VMEM_PRESETS: tuple[str, ...] = ("21m", "14m", "fast12m", *_MINI_PRESETS)


# Exact analytical wire_version=7 Actor parameter counts for every supported vertical-VMEM preset
_EXPECTED_ACTOR_V7_PARAMS: dict[str, int] = {
    "21m": 21_182_914,
    "14m": 13_850_114,
    "fast12m": 13_845_122,
    "5m": 5_534_274,
    "5m_clean": 5_530_946,
    "6m": 6_710_594,
    "4m": 4_086_978,
    "4m_nogru": 3_912_386,
}


def _pack_ev(
    kind: int,
    tile: int,
    actor: int,
    flags: int = 0,
    meld_lo: int = 0,
) -> int:
    post_rii = flags & 0x1
    turn_b = (flags >> 1) & 0x7
    return (
        (actor & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile & 0x3F) << 6)
        | (post_rii << 12)
        | (turn_b << 13)
        | ((meld_lo & 0x3F) << 16)
    )


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _make_nontrivial_params(cfg: V72ModelConfig, seed: int) -> ParamsDict:
    """Initialize v7.3 params with non-zero graph biases, AttnRes queries, and output heads."""
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 10_000)
    for k, v in list(raw.items()):
        shape = tuple(int(d) for d in v.shape)
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.25, size=shape), dtype=jnp.float32)
        elif k.startswith("attnres.q."):
            # Real trained attnres.q.* stays <= 0.006 std across 3,840 gens (unscaled dot has
            # std * sqrt(W) logit spread); 0.03 tests 5x real non-zero weights without chaotic
            # BF16 softmax flips between XLA's BF16-rounded _block_attnres and Pallas's FP32 xin_t.
            raw[k] = jnp.asarray(rng.normal(0.0, 0.03, size=shape), dtype=jnp.float32)
        elif k in ("scorer.w_q_rank4", "scorer.w_out"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.15, size=shape), dtype=jnp.float32)
        elif k.endswith(".gamma") or ".gamma_" in k:
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=shape), dtype=jnp.float32)
    return raw


def _make_synthetic_v7_batch(B: int, seed: int) -> dict[str, jax.Array]:
    """Create realistic wire_version=7 inputs (96 events, tok_ext, cand_feat, mixed action kinds)."""
    rng = np.random.default_rng(seed)
    tok_pub = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    tok_priv_ex = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)))
    tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
    cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(B, 32, CAND_FEAT_COLS_V73)))

    events = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
    event_lens = rng.integers(12, 88, size=(B,), dtype=np.int32)
    for b in range(B):
        n_ev = int(event_lens[b])
        for t in range(n_ev):
            events[b, t] = np.uint32(
                _pack_ev(
                    int(rng.integers(1, 8)),
                    int(rng.integers(0, 34)),
                    int(rng.integers(0, 4)),
                    int(rng.integers(0, 4)),
                )
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        # Slot 0: discard
        desc_bk[b, 0, 0] = 1
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = (5 + b) % 34
        # Slot 1: Chi-L
        desc_bk[b, 1, 0] = 1
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Chi-M
        desc_bk[b, 2, 0] = 1
        desc_bk[b, 2, 1] = 4
        desc_bk[b, 2, 2] = 3
        desc_bk[b, 2, 3] = 10
        desc_bk[b, 2, 7] = 9
        desc_bk[b, 2, 8] = 11
        # Slot 3: Chi-R
        desc_bk[b, 3, 0] = 1
        desc_bk[b, 3, 1] = 4
        desc_bk[b, 3, 2] = 3
        desc_bk[b, 3, 3] = 10
        desc_bk[b, 3, 7] = 8
        desc_bk[b, 3, 8] = 9
        # Slot 4: Pon
        desc_bk[b, 4, 0] = 1
        desc_bk[b, 4, 1] = 5
        desc_bk[b, 4, 2] = 1
        desc_bk[b, 4, 3] = 20
        desc_bk[b, 4, 7] = 20
        desc_bk[b, 4, 8] = 20
        # Slot 5: Riichi discard
        desc_bk[b, 5, 0] = 1
        desc_bk[b, 5, 1] = 3
        desc_bk[b, 5, 2] = 0
        desc_bk[b, 5, 3] = 14
        desc_bk[b, 5, 6] = 1

    return {
        "tok_pub": jnp.asarray(tok_pub, dtype=jnp.uint16),
        "tok_priv_ex": jnp.asarray(tok_priv_ex, dtype=jnp.uint16),
        "tok_ext": jnp.asarray(tok_ext, dtype=jnp.uint16),
        "cand_feat": jnp.asarray(cand_feat, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _make_synthetic_v6_batch(B: int, seed: int) -> dict[str, jax.Array]:
    """Create realistic wire_version=6 inputs (72 events, 128-col tok_pub, mixed action kinds)."""
    rng = np.random.default_rng(seed)
    tok_pub = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    events = np.zeros((B, MAX_EVENTS_V72), dtype=np.uint32)
    event_lens = rng.integers(12, MAX_EVENTS_V72 + 1, size=(B,), dtype=np.int32)
    event_lens[0] = MAX_EVENTS_V72
    for b in range(B):
        n_ev = int(event_lens[b])
        for t in range(n_ev):
            events[b, t] = np.uint32(
                _pack_ev(
                    int(rng.integers(1, 8)),
                    int(rng.integers(0, 34)),
                    int(rng.integers(0, 4)),
                    int(rng.integers(0, 4)),
                )
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        f0 = (5 + b) % 34
        # Slot 0: discard
        desc_bk[b, 0, 0] = f0
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = f0
        # Slot 1: Chi-L
        desc_bk[b, 1, 0] = 78
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Chi-M
        desc_bk[b, 2, 0] = 79
        desc_bk[b, 2, 1] = 4
        desc_bk[b, 2, 2] = 3
        desc_bk[b, 2, 3] = 10
        desc_bk[b, 2, 7] = 9
        desc_bk[b, 2, 8] = 11
        # Slot 3: Chi-R
        desc_bk[b, 3, 0] = 80
        desc_bk[b, 3, 1] = 4
        desc_bk[b, 3, 2] = 3
        desc_bk[b, 3, 3] = 10
        desc_bk[b, 3, 7] = 8
        desc_bk[b, 3, 8] = 9
        # Slot 4: Pon
        desc_bk[b, 4, 0] = 75
        desc_bk[b, 4, 1] = 5
        desc_bk[b, 4, 2] = 1
        desc_bk[b, 4, 3] = 20
        desc_bk[b, 4, 7] = 20
        desc_bk[b, 4, 8] = 20
        # Slot 5: Riichi discard
        desc_bk[b, 5, 0] = 87 + 14
        desc_bk[b, 5, 1] = 3
        desc_bk[b, 5, 2] = 0
        desc_bk[b, 5, 3] = 14
        desc_bk[b, 5, 6] = 1

    return {
        "tok_pub": jnp.asarray(tok_pub, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))


def _grad_cos_rel(g_ref: jax.Array, g_test: jax.Array) -> tuple[float, float, float, float]:
    a = g_ref.astype(jnp.float32).reshape(-1)
    b = g_test.astype(jnp.float32).reshape(-1)
    na = float(jnp.linalg.norm(a))
    nb = float(jnp.linalg.norm(b))
    max_d = float(jnp.max(jnp.abs(a - b)))
    rel = float(jnp.linalg.norm(a - b)) / max(na, 1.0e-8)
    cos = float(jnp.dot(a, b)) / max(na * nb, 1.0e-12)
    return na, cos, rel, max_d


class _SyntheticV7Pool:
    """CPU synthetic pool matching MahCuTpuPool wire_version=7 view contract for trainer smoke."""

    def __init__(self, batch_per_cohort: int, num_cohorts: int, *, seed: int = 42) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self.wire_version = WIRE_VERSION_V73
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views: list[dict[str, Any]] = []
        for c in range(self.num_cohorts):
            self._views.append(self._make_views())
            self.reset_cohort(c, True)

    def _make_views(self) -> dict[str, Any]:
        B = self.batch_per_cohort
        M = B * 8
        return {
            "tok_pub_u16": np.zeros((B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
            "tok_pub_pad128_u16": np.zeros((B, SEQ_LEN, 128), dtype=np.uint16),
            "priv_extra_u16": np.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
            "tok_ext_u16": np.zeros((B, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16),
            "cand_feat_u16": np.zeros((B, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
            "events_u32": np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32),
            "event_lens": np.full((B,), 16, dtype=np.int32),
            "desc_compact": np.zeros((M, 16), dtype=np.int8),
            "desc_bk": np.zeros((B, 32, 16), dtype=np.int8),
            "cand_action_id_bk": np.zeros((B, 32), dtype=np.int32),
            "cand_game_id": np.full((M,), B, dtype=np.int32),
            "cand_action_id": np.zeros((M,), dtype=np.int32),
            "cand_offsets": np.arange(B, dtype=np.int32) * 8,
            "legal_counts": np.full((B,), 4, dtype=np.int32),
            "b1_cd1_u8": np.zeros((B, 4, 37), dtype=np.uint8),
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250.0, dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def _populate_obs(self, c: int) -> None:
        v = self._views[c]
        B = self.batch_per_cohort
        v["tok_pub_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH))
        )
        v["tok_pub_pad128_u16"].fill(0)
        v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = v["tok_pub_u16"]
        v["priv_extra_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PRIV_EXTRA_COLS))
        )
        v["tok_ext_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.3, size=(B, SEQ_LEN, TOK_EXT_COLS_V73))
        )
        v["cand_feat_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.3, size=(B, 32, CAND_FEAT_COLS_V73))
        )
        ev_lens = self._rng.integers(12, 80, size=(B,), dtype=np.int32)
        v["event_lens"][:] = ev_lens
        v["events_u32"].fill(0)
        for b in range(B):
            n_ev = int(ev_lens[b])
            v["events_u32"][b, :n_ev] = self._rng.integers(1, 0x3FFF, size=(n_ev,), dtype=np.uint32)
        v["desc_bk"].fill(-1)
        v["desc_bk"][:, :, 0] = 0
        v["desc_bk"][:, :, 4:7] = 0
        v["desc_bk"][:, :, 11:16] = 0
        for k in range(4):
            v["desc_bk"][:, k, 0] = 1
            v["desc_bk"][:, k, 1] = 1
            v["desc_bk"][:, k, 2] = 0
            v["desc_bk"][:, k, 3] = k
            v["cand_action_id_bk"][:, k] = k
        v["legal_counts"].fill(4)
        v["actor_seat"][:] = (np.arange(B, dtype=np.int32) + self._step_i) & 3
        v["b1_cd1_u8"].fill(0)
        v["b1_cd1_u8"][:, :, :8] = 1

    def reset_cohort(self, cohort: int, encode_priv: bool = True) -> None:
        del encode_priv
        self._populate_obs(cohort)

    def views(self, cohort: int) -> dict[str, Any]:
        return self._views[cohort]

    def step_and_encode(
        self,
        cohort: int,
        actions: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
        stop_at_kyoku: bool = False,
        compute_aivat: bool = False,
    ) -> None:
        del actions, encode_priv, auto_reset, skip_compact, stop_at_kyoku, compute_aivat
        self._step_i += 1
        v = self._views[cohort]
        B = self.batch_per_cohort
        self._populate_obs(cohort)
        kd = np.zeros((B,), dtype=np.uint8)
        td = np.zeros((B,), dtype=np.uint8)
        if (self._step_i % 2) == 0:
            kd[0] = 1
        if (self._step_i % 4) == 0:
            td[B - 1] = 1
            kd[B - 1] = 1
        v["kyoku_done"][:] = kd
        v["term_done"][:] = td
        v["ds4_pts"][:] = self._rng.normal(0.0, 5.0, size=(B, 4)).astype(np.float32)
        st = v["step_stats_u32"]
        st.fill(0)
        st[8] = int(np.sum(kd))
        st[9] = int(np.sum(td))


__all__ = [
    "CAND_FEAT_COLS_V73",
    "MAX_EVENTS_V72",
    "MAX_EVENTS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "READOUT_MODE_PER_TILE",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V72",
    "WIRE_VERSION_V73",
    "_ALL_VMEM_PRESETS",
    "_BACKBONE_S01_KEYS",
    "_EXPECTED_ACTOR_V7_PARAMS",
    "_MINI_PRESETS",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "ParamsDict",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_SyntheticV7Pool",
    "_backbone_s01_keys",
    "_f32_to_bf16_u16",
    "_grad_cos_rel",
    "_make_nontrivial_params",
    "_make_synthetic_v6_batch",
    "_make_synthetic_v7_batch",
    "_max_abs",
    "_pack_ev",
    "boot_val_infer_params_to_dict",
    "count_params",
    "eval_infer_params_to_dict",
    "expected_param_specs",
    "export",
    "forward_model",
    "infer_preset_from_ckpt",
    "init_model_params",
    "jax",
    "jax_mesh",
    "jnp",
    "make_initial_train_state",
    "make_kernel_ops",
    "np",
    "os",
    "pack_boot_val_infer_params",
    "pack_eval_infer_params",
    "pack_rollout_infer_params",
    "payoff_vector",
    "privq_fork_pair_loss",
    "rollout_infer_params_to_dict",
    "supports_vertical_vmem_backbone",
    "sys",
    "time",
]
