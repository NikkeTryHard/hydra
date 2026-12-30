from __future__ import annotations

# ruff: noqa: E402
import itertools
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MAX_EVENTS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.rl_loss import (
    _conditional_riichi_dama_fkl_dense,
    _conditional_riichi_dama_fkl_ragged,
    _eval_ppo_surr,
    actor_minibatch_loss,
    compute_semimdp_gae,
    compute_vr2_trace_and_gram,
    opd_buffer_minibatch_loss,
    privq_minibatch_loss,
    privq_tql_attn_entropy_loss,
    reading_target_aux_loss,
)
from hydra3_tpu.safetensors_io import ensure_reading_head_params, init_model_params
from jax import lax


def _tiny_actor_cfg(*, depth: int = 1) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_v722",
        width=64,
        depth=depth,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=True,
        enable_graph_bias=True,
    )


def _tiny_privq_cfg(*, depth: int = 3) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_v722_q",
        width=64,
        depth=depth,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=True,
        enable_graph_bias=True,
    )


def _f32_to_bf16_u16(arr: np.ndarray) -> jnp.ndarray:
    bf = jnp.asarray(arr, dtype=jnp.bfloat16)
    return lax.bitcast_convert_type(bf, jnp.uint16)


def _make_actor_batch(
    b_sz: int = 4,
    *,
    seed: int = 17,
    lc_vals: list[int] | None = None,
    as_u16: bool = False,
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_f = rng.normal(scale=0.15, size=(b_sz, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_j = _f32_to_bf16_u16(tok_f) if as_u16 else jnp.asarray(tok_f, dtype=jnp.bfloat16)
    events = jnp.asarray(rng.integers(0, 512, size=(b_sz, MAX_EVENTS), dtype=np.uint32))
    ev_lens = jnp.full((b_sz,), 4, dtype=jnp.int32)

    lc_np = np.array(lc_vals if lc_vals is not None else [4] * b_sz, dtype=np.int32)
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    for b in range(b_sz):
        for k in range(int(lc_np[b])):
            desc[b, k, 1] = 1  # Discard
            desc[b, k, 3] = (b * 5 + k) % 34
            desc[b, k, 6] = 0
    valid = np.arange(32)[None, :] < lc_np[:, None]
    raw_logits = np.where(valid, rng.normal(scale=1.5, size=(b_sz, 32)), -1.0e30).astype(np.float32)
    old_lp = jax.nn.log_softmax(jnp.asarray(raw_logits), axis=-1)
    old_lp = jnp.where(jnp.asarray(valid), old_lp, -1.0e30)
    ema_logits = np.where(valid, rng.normal(scale=1.2, size=(b_sz, 32)), -1.0e30).astype(np.float32)
    ema_lp = jnp.where(
        jnp.asarray(valid), jax.nn.log_softmax(jnp.asarray(ema_logits), axis=-1), -1.0e30
    )
    q_priv = jnp.asarray(
        np.where(valid, rng.normal(scale=0.6, size=(b_sz, 32)), 0.0), dtype=jnp.float32
    )
    adv_td = jnp.asarray(rng.normal(scale=0.3, size=(b_sz,)), dtype=jnp.float32)
    return {
        "tokens_bf16": tok_j,
        "events_u32": events,
        "event_lens": ev_lens,
        "desc_bk": jnp.asarray(desc),
        "legal_counts": jnp.asarray(lc_np),
        "chosen_local": jnp.zeros((b_sz,), dtype=jnp.int32),
        "old_logp": old_lp,
        "ema_logp": ema_lp,
        "q_priv": q_priv,
        "adv_td": adv_td,
        "hero_mask": jnp.ones((b_sz,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(1.0),
        "ent_scale": jnp.float32(1.0),
    }


def _dense_to_ragged(batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
    desc_np = np.asarray(batch["desc_bk"])
    lc_np = np.asarray(batch["legal_counts"], dtype=np.int32)
    old_np = np.asarray(batch["old_logp"], dtype=np.float32)
    ema_np = np.asarray(batch["ema_logp"], dtype=np.float32)
    q_np = np.asarray(batch["q_priv"], dtype=np.float32)
    ch_np = np.asarray(batch["chosen_local"], dtype=np.int32)
    B = len(lc_np)

    desc_list, gid_list, old_list, ema_list, q_list = [], [], [], [], []
    offs = np.zeros((B,), dtype=np.int32)
    cur = 0
    for b in range(B):
        offs[b] = cur
        for k in range(int(lc_np[b])):
            desc_list.append(desc_np[b, k])
            gid_list.append(b)
            old_list.append(old_np[b, k])
            ema_list.append(ema_np[b, k])
            q_list.append(q_np[b, k])
            cur += 1
    out = dict(batch)
    out.pop("desc_bk")
    out.pop("chosen_local")
    out["desc_i8"] = jnp.asarray(np.stack(desc_list, axis=0), dtype=jnp.int8)
    out["cand_game_id"] = jnp.asarray(gid_list, dtype=jnp.int32)
    out["chosen_flat"] = jnp.asarray(offs + ch_np, dtype=jnp.int32)
    out["old_logp"] = jnp.asarray(old_list, dtype=jnp.float32)
    out["ema_logp"] = jnp.asarray(ema_list, dtype=jnp.float32)
    out["q_priv"] = jnp.asarray(q_list, dtype=jnp.float32)
    return out


__all__ = [
    "MAX_EVENTS",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "_REPO_ROOT",
    "_TPU_ROOT",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_conditional_riichi_dama_fkl_dense",
    "_conditional_riichi_dama_fkl_ragged",
    "_dense_to_ragged",
    "_eval_ppo_surr",
    "_f32_to_bf16_u16",
    "_make_actor_batch",
    "_tiny_actor_cfg",
    "_tiny_privq_cfg",
    "actor_minibatch_loss",
    "compute_semimdp_gae",
    "compute_vr2_trace_and_gram",
    "ensure_reading_head_params",
    "generation_schedule",
    "init_model_params",
    "itertools",
    "jax",
    "jnp",
    "lax",
    "math",
    "np",
    "opd_buffer_minibatch_loss",
    "os",
    "payoff_vector",
    "privq_minibatch_loss",
    "privq_tql_attn_entropy_loss",
    "reading_target_aux_loss",
    "sys",
]
