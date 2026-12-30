"""CPU verification suite for Hydra 7.3-Mini Wave-2 (7.4 Ceiling Pack) & Multi-Tile VMEM Paths.

Covers:
1. Exact 6-permutation S_3 suit equivariance (`Option S3-C`) across Actor & PrivQ, including
   with `Event-GRU`, `BoardMix(C=64)`, `Directed 24-Edge b_graph`, and `w_cand_direct` ALL ON,
   and verifies symmetry holds after real `optimizer_step` updates (`project_s3_equiv_grads/params`).
2. Directed 24-edge `b_graph` topology checks (all 24 edge IDs present, S_3-equivariant) +
   XLA vs `tier2` `interpret=True` FWD+BWD parity on `4m` (`D=4, AR=OFF`) and `5m` (`D=6, AR=ON`).
3. `BoardMix(C=64)` zero-init step-0 exact identity, non-zero gradients across all 16 `stem.bm_*`
   tensors, and XLA vs `tier2` `can_tiled_sb` parity.
4. `scorer.w_cand_direct` FP32 bypass zero-init identity, non-zero gradients, and XLA vs
   `edit_scorer_vmem` `tier2` parity under `logit_softcap=18.0`.
5. Train-only `CandidateTarget` aux head + decoupled `actor_rank4_weight` / `actor_hlgauss_weight`
   in `actor_minibatch_loss`, plus `"chase1"` / `"avoid4"` utility vectors.
6. Hostile Review P1-1 / P1-2 / P1-3 coverage:
   - `infer_model_cfg_from_ckpt` round-trip across `--no-event-gru` on non-`4m_nogru` presets,
     `has_ar` guards, and all 7.4 flags/metadata.
   - Production `dual=True`, `n_tiles_fwd=2` (`B=48`, `n_sb=16`, `detect_races=True`) multi-tile
     FWD+BWD parity on `4m` (`D=4, F=512`) and `6m` (`D=6, F=768`) exercising the Dual-512
     ping-pong schedule and 2-slot async DMA BWD ring.
   - `tier2` hoisted `stack_weights`/`unstack_dweights` on asymmetric `5m_clean` (`AR=OFF`) Actor
     + `14m` (`AR=ON`) PrivQ.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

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
    GRAPH_EDGE_TYPES_DIRECTED,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    build_edge_type_39x39_directed,
    infer_model_cfg_from_ckpt,
    infer_preset_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops  # noqa: E402
from hydra3_tpu.model import ParamsDict, forward_model  # noqa: E402
from hydra3_tpu.optim import init_opt_state, optimizer_step  # noqa: E402
from hydra3_tpu.rl_loss import actor_minibatch_loss  # noqa: E402
from hydra3_tpu.s3_symmetry import (  # noqa: E402
    S3_NUM_PERMS,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_tok_ext,
    permute_tok_pub,
    project_s3_equiv_params,
    sanitize_tok_pub_s3,
)
from hydra3_tpu.safetensors_io import (  # noqa: E402
    BOARDMIX_BASE_KEYS,
    CAND_DIRECT_KEY,
    CAND_TARGET_KEYS,
    ensure_cand_target_params,
    init_model_params,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer, _backbone_s01_keys  # noqa: E402


def _pack_ev(kind: int, tile: int, actor: int, flags: int = 0, meld_lo: int = 0) -> int:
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


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))


def _grad_cos_rel(g_ref: jax.Array, g_test: jax.Array) -> tuple[float, float, float, float]:
    a = g_ref.astype(jnp.float32).reshape(-1)
    b = g_test.astype(jnp.float32).reshape(-1)
    na = float(jnp.linalg.norm(a))
    nb = float(jnp.linalg.norm(b))
    max_d = float(jnp.max(jnp.abs(a - b)))
    if na < 1.0e-12 and nb < 1.0e-12:
        return na, 1.0, 0.0, max_d
    cos = float(jnp.dot(a, b) / max(na * nb, 1.0e-12))
    rel = float(jnp.linalg.norm(a - b) / max(na, 1.0e-12))
    return na, cos, rel, max_d


def _make_batch(B: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_pub_f = rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    # Populate realistic Traps #1/#2/#3 values on tok_pub so sanitizer is genuinely stressed
    tok_pub_f[:, 0:27, 95] = 0.0
    for gf in (19, 20, 21, 23, 25):
        tok_pub_f[:, gf, 95] = 1.0
    tok_pub_f[:, 34:38, 45:48] = rng.uniform(0.0, 1.0, size=(B, 4, 3)).astype(np.float32)
    for m_idx in range(4):
        k_col = 65 + 6 * m_idx
        s_col = 66 + 6 * m_idx
        present = rng.random((B, 4)) < 0.5
        tok_pub_f[:, 34:38, k_col] = np.where(present, 1.0, 0.0).astype(np.float32)
        suit_v = rng.integers(0, 4, size=(B, 4)).astype(np.float32) / 3.0
        tok_pub_f[:, 34:38, s_col] = np.where(present, suit_v, 0.0).astype(np.float32)

    tok_priv_ex = _f32_to_bf16_u16(rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)))
    tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
    cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, 32, CAND_FEAT_COLS_V73)))

    events = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
    event_lens = rng.integers(8, 48, size=(B,), dtype=np.int32)
    for b in range(B):
        for t in range(int(event_lens[b])):
            kind = int(rng.integers(1, 8))
            tile = int(rng.integers(0, 37))
            meld_lo = int(rng.integers(0, 24)) if (3 <= kind <= 7) else 0
            events[b, t] = np.uint32(
                _pack_ev(kind, tile, int(rng.integers(0, 4)), int(rng.integers(0, 4)), meld_lo)
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 5, dtype=np.int32)
    for b in range(B):
        # Slot 0: discard suited tile
        f0 = (3 + b) % 27
        desc_bk[b, 0, 0] = f0
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = f0
        # Slot 1: Chi-L in Pin suit
        desc_bk[b, 1, 0] = 75
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Pon in Sou suit
        desc_bk[b, 2, 0] = 78
        desc_bk[b, 2, 1] = 5
        desc_bk[b, 2, 2] = 1
        desc_bk[b, 2, 3] = 20
        desc_bk[b, 2, 7] = 20
        desc_bk[b, 2, 8] = 20
        # Slot 3: Riichi discard in Man suit
        desc_bk[b, 3, 0] = 87 + 5
        desc_bk[b, 3, 1] = 3
        desc_bk[b, 3, 2] = 0
        desc_bk[b, 3, 3] = 5
        desc_bk[b, 3, 6] = 1
        # Slot 4: Honor discard
        desc_bk[b, 4, 0] = 31
        desc_bk[b, 4, 1] = 1
        desc_bk[b, 4, 2] = 0
        desc_bk[b, 4, 3] = 31

    return {
        "tok_pub": jnp.asarray(_f32_to_bf16_u16(tok_pub_f), dtype=jnp.uint16),
        "tok_priv_ex": jnp.asarray(tok_priv_ex, dtype=jnp.uint16),
        "tok_ext": jnp.asarray(tok_ext, dtype=jnp.uint16),
        "cand_feat": jnp.asarray(cand_feat, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _make_nontrivial(cfg: V72ModelConfig, seed: int) -> ParamsDict:
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 5000)
    for k, v in list(raw.items()):
        shape = tuple(int(d) for d in v.shape)
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.2, size=shape), dtype=jnp.float32)
        elif k.startswith("attnres.q."):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.03, size=shape), dtype=jnp.float32)
        elif k in ("scorer.w_q_rank4", "scorer.w_out", "stem.bm_out", CAND_DIRECT_KEY):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.12, size=shape), dtype=jnp.float32)
    if cfg.enable_s3_equiv:
        raw = project_s3_equiv_params(raw)
    return raw


__all__ = [
    "BOARDMIX_BASE_KEYS",
    "CAND_DIRECT_KEY",
    "CAND_FEAT_COLS_V73",
    "CAND_TARGET_KEYS",
    "GRAPH_EDGE_TYPES_DIRECTED",
    "MAX_EVENTS_V73",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "S3_NUM_PERMS",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V73",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Hydra3TpuTrainer",
    "ParamsDict",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_backbone_s01_keys",
    "_f32_to_bf16_u16",
    "_grad_cos_rel",
    "_make_batch",
    "_make_nontrivial",
    "_max_abs",
    "_pack_ev",
    "actor_minibatch_loss",
    "annotations",
    "build_edge_type_39x39_directed",
    "ensure_cand_target_params",
    "forward_model",
    "infer_model_cfg_from_ckpt",
    "infer_preset_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "make_kernel_ops",
    "np",
    "optimizer_step",
    "os",
    "payoff_vector",
    "permute_b1_cd1",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_priv_extra",
    "permute_tok_ext",
    "permute_tok_pub",
    "project_s3_equiv_params",
    "replace",
    "sanitize_tok_pub_s3",
    "sys",
    "time",
]
