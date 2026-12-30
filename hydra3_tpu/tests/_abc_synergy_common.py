from __future__ import annotations

# ruff: noqa: E402  # Pin CPU platform and persistent XLA cache before importing jax
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "2")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.eval_tpu import (
    eval_infer_params_to_dict,
    pack_eval_infer_params,
    strip_train_only_aux_params,
)
from hydra3_tpu.kernels import edit_scorer_vmem as es_vmem
from hydra3_tpu.model import (
    _edit_scorer_chosen_mid_act,
    _edit_scorer_mid_act,
    draw_cv37_forward,
    edit_scorer_forward,
    extract_chosen_sc_mid_act,
    forward_model,
)
from hydra3_tpu.optim import param_allows_wd
from hydra3_tpu.s3_symmetry import S3_TILE37_GATHER, S3_TOKEN39_GATHER
from hydra3_tpu.safetensors_io import (
    ACTOR_Q_PUB_RANK4_KEYS,
    DRAW_CV37_KEYS,
    expected_param_specs,
    init_model_params,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)


def _make_synth_batch(
    cfg: V72ModelConfig,
    *,
    batch_size: int = 2,
    seed: int = 123,
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    B = int(batch_size)
    tok = jnp.asarray(
        rng.normal(0.0, 0.35, (B, SEQ_LEN, cfg.wire_width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    tok_ext = jnp.asarray(
        rng.normal(0.0, 0.35, (B, SEQ_LEN, cfg.tok_ext_cols)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    cand_feat = jnp.asarray(
        rng.normal(0.0, 0.75, (B, 32, cfg.cand_feat_cols)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    lcs_np = np.array([min(6 + b * 2, 14) for b in range(B)], dtype=np.int32)
    desc_rows: list[np.ndarray] = []
    game_ids: list[int] = []
    offsets = np.zeros((B,), dtype=np.int32)
    cur = 0
    for b in range(B):
        offsets[b] = cur
        for k in range(int(lcs_np[b])):
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            row[1] = np.int8((k % 5) + 1)
            row[2] = np.int8(0 if k % 3 == 0 else -1)
            row[3] = np.int8((b * 7 + k * 3) % 34)
            row[4] = np.int8(1 if k % 2 == 0 else 0)
            row[5] = np.int8(k % 3)
            row[6] = np.int8(1 if k % 4 == 0 else 0)
            row[7] = np.int8((b * 5 + k) % 34)
            row[8] = np.int8((b * 5 + k + 1) % 34) if (k % 3 == 1) else np.int8(-1)
            row[11] = np.int8(1 if k % 5 == 0 else 0)
            desc_bk[b, k] = row
            desc_rows.append(row)
            game_ids.append(b)
        cur += int(lcs_np[b])

    tc = len(desc_rows)
    desc_i8 = jnp.asarray(np.stack(desc_rows, axis=0), dtype=jnp.int8)
    cand_game_id = jnp.asarray(np.asarray(game_ids, dtype=np.int32), dtype=jnp.int32)
    cand_feat_tc = jnp.asarray(
        np.concatenate([np.asarray(cand_feat[b, : int(lcs_np[b])]) for b in range(B)], axis=0),
        dtype=jnp.bfloat16,
    )
    assert desc_i8.shape == (tc, 16)
    return {
        "tok": tok,
        "tok_ext": tok_ext,
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "desc_i8": desc_i8,
        "cand_game_id": cand_game_id,
        "cand_offsets": jnp.asarray(offsets, dtype=jnp.int32),
        "legal_counts": jnp.asarray(lcs_np, dtype=jnp.int32),
        "cand_feat_bk": cand_feat,
        "cand_feat_tc": cand_feat_tc,
        "chosen_desc_i8": jnp.asarray(desc_bk[:, 0, :], dtype=jnp.int8),
        "chosen_cand_feat": cand_feat[:, 0, :],
    }


def _actor_cfg(
    *,
    enable_actor_q_pub_rank4: bool = False,
    enable_cand_direct: bool = True,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_abc",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        wire_version=7,
        enable_cand_direct=enable_cand_direct,
        enable_actor_q_pub_rank4=enable_actor_q_pub_rank4,
    )


def _privq_cfg(*, enable_draw_cv37_head: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_dcv37",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        wire_version=7,
        enable_draw_cv37_head=enable_draw_cv37_head,
    )


__all__ = [
    "ACTOR_Q_PUB_RANK4_KEYS",
    "DRAW_CV37_KEYS",
    "S3_TILE37_GATHER",
    "S3_TOKEN39_GATHER",
    "SEQ_LEN",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "_actor_cfg",
    "_edit_scorer_chosen_mid_act",
    "_edit_scorer_mid_act",
    "_make_synth_batch",
    "_privq_cfg",
    "draw_cv37_forward",
    "edit_scorer_forward",
    "es_vmem",
    "eval_infer_params_to_dict",
    "expected_param_specs",
    "extract_chosen_sc_mid_act",
    "forward_model",
    "init_model_params",
    "jax",
    "jnp",
    "load_safetensors_params",
    "muon_slice_map",
    "np",
    "os",
    "pack_eval_infer_params",
    "param_allows_wd",
    "partial",
    "save_safetensors_params",
    "strip_train_only_aux_params",
    "sys",
    "tempfile",
    "time",
]
