from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_TPU_ROOT = Path(__file__).resolve().parents[1]
if str(_TPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_ROOT))

from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig  # noqa: E402
from hydra3_tpu.model import forward_model  # noqa: E402
from hydra3_tpu.rl_loss import (  # noqa: E402
    actor_minibatch_loss,
    compute_kl_cov_penalty,
    kl_cov_selection_mask,
    kl_cov_selection_weights,
)
from hydra3_tpu.safetensors_io import init_model_params  # noqa: E402
from hydra3_tpu.trainer import (  # noqa: E402
    _aggregate_actor_aux_host,
    _kl_cov_needs_ema,
    _needs_actor_ema_sweep,
)


def _load_train_tpu_v72_module() -> Any:
    """Load `hydra3_tpu/scripts/train_tpu_v72.py` without executing `main()`."""
    mod_name = "train_tpu_v72_kl_cov_test"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    script_path = _TPU_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_actor_cfg(*, logit_softcap: float = 18.0) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_kl_cov",
        width=128,
        depth=1,
        heads=2,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=False,
        logit_softcap=logit_softcap,
    )


def _make_dense_batch(
    *,
    b_sz: int = 8,
    seed: int = 115,
    lc_vals: list[int] | None = None,
    hero_vals: list[bool] | None = None,
    old_lp_bk_override: np.ndarray | None = None,
    ema_lp_bk_override: np.ndarray | None = None,
    chosen_local_override: np.ndarray | None = None,
    adv_td_override: np.ndarray | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    lcs = np.asarray(
        lc_vals if lc_vals is not None else [4, 5, 3, 6, 4, 3, 5, 4][:b_sz],
        dtype=np.int32,
    )
    assert lcs.shape == (b_sz,)
    hero = np.asarray(
        hero_vals if hero_vals is not None else [True] * b_sz,
        dtype=np.bool_,
    )
    assert hero.shape == (b_sz,)

    tok = rng.normal(0.0, 0.35, (b_sz, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    ev = np.zeros((b_sz, 72), dtype=np.uint32)
    el = np.ones((b_sz,), dtype=np.int32)
    desc_bk = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    old_lp = np.full((b_sz, 32), -1.0e30, dtype=np.float32)
    ema_lp = np.full((b_sz, 32), -1.0e30, dtype=np.float32)
    q_priv = np.zeros((b_sz, 32), dtype=np.float32)
    chosen = np.zeros((b_sz,), dtype=np.int32)

    for b in range(b_sz):
        lc = int(lcs[b])
        for k in range(lc):
            desc_bk[b, k, 0] = 1
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k % 34
        if lc > 0:
            raw_old = rng.normal(0.0, 1.2, size=(lc,)).astype(np.float32)
            raw_old -= np.max(raw_old)
            old_lp[b, :lc] = raw_old - np.log(np.sum(np.exp(raw_old)))
            raw_ema = rng.normal(0.0, 0.6, size=(lc,)).astype(np.float32)
            raw_ema -= np.max(raw_ema)
            ema_lp[b, :lc] = raw_ema - np.log(np.sum(np.exp(raw_ema)))
            q_priv[b, :lc] = rng.normal(0.0, 0.2, size=(lc,)).astype(np.float32)
            chosen[b] = int(rng.integers(0, lc))

    if old_lp_bk_override is not None:
        old_lp = np.asarray(old_lp_bk_override, dtype=np.float32)
    if ema_lp_bk_override is not None:
        ema_lp = np.asarray(ema_lp_bk_override, dtype=np.float32)
    if chosen_local_override is not None:
        chosen = np.asarray(chosen_local_override, dtype=np.int32)
    adv_td = (
        np.asarray(adv_td_override, dtype=np.float32)
        if adv_td_override is not None
        else rng.normal(0.0, 0.8, size=(b_sz,)).astype(np.float32)
    )

    return {
        "tokens_bf16": jnp.asarray(tok, dtype=jnp.bfloat16),
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs),
        "chosen_local": jnp.asarray(chosen),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(ema_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.ones((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
        "skip_actor_value_head": True,
    }


def _dense_to_ragged(batch: dict[str, Any]) -> dict[str, Any]:
    desc_bk = np.asarray(batch["desc_bk"])
    lcs = np.asarray(batch["legal_counts"], dtype=np.int32)
    ch_local = np.asarray(batch["chosen_local"], dtype=np.int32)
    old_bk = np.asarray(batch["old_logp"])
    ema_bk = None if batch["ema_logp"] is None else np.asarray(batch["ema_logp"])
    q_bk = np.asarray(batch["q_priv"])
    b_sz = int(lcs.shape[0])
    total_cands = max(1, int(np.sum(lcs)))
    tc_pad = total_cands + 4

    desc_i8 = np.full((tc_pad, 16), -1, dtype=np.int8)
    gid = np.full((tc_pad,), b_sz, dtype=np.int32)
    old_flat = np.full((tc_pad,), -1.0e30, dtype=np.float32)
    ema_flat = np.full((tc_pad,), -1.0e30, dtype=np.float32)
    q_flat = np.zeros((tc_pad,), dtype=np.float32)
    ch_flat = np.zeros((b_sz,), dtype=np.int32)

    cur = 0
    for b in range(b_sz):
        lc = int(lcs[b])
        if lc > 0:
            desc_i8[cur : cur + lc] = desc_bk[b, :lc]
            gid[cur : cur + lc] = b
            old_flat[cur : cur + lc] = old_bk[b, :lc]
            if ema_bk is not None:
                ema_flat[cur : cur + lc] = ema_bk[b, :lc]
            q_flat[cur : cur + lc] = q_bk[b, :lc]
            ch_flat[b] = cur + int(ch_local[b])
            cur += lc
        else:
            ch_flat[b] = 0

    rag = dict(batch)
    rag.pop("desc_bk")
    rag.pop("chosen_local")
    rag["desc_i8"] = jnp.asarray(desc_i8)
    rag["cand_game_id"] = jnp.asarray(gid)
    rag["chosen_flat"] = jnp.asarray(ch_flat)
    rag["old_logp"] = jnp.asarray(old_flat)
    rag["ema_logp"] = None if ema_bk is None else jnp.asarray(ema_flat)
    rag["q_priv"] = jnp.asarray(q_flat)
    return rag


def _compute_on_policy_logp_bk(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    batch: dict[str, Any],
) -> jax.Array:
    """Forward `params` to obtain exact on-policy `log_softmax(action_logits)` [B, 32]."""
    out = forward_model(
        params,
        cfg,
        batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out.action_logits is not None
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < batch["legal_counts"].astype(jnp.int32)[:, None]
    masked = jnp.where(valid_bk, out.action_logits.astype(jnp.float32), jnp.float32(-1.0e30))
    return jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), jnp.float32(-1.0e30))


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_TPU_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_aggregate_actor_aux_host",
    "_compute_on_policy_logp_bk",
    "_dense_to_ragged",
    "_kl_cov_needs_ema",
    "_load_train_tpu_v72_module",
    "_make_dense_batch",
    "_needs_actor_ema_sweep",
    "_tiny_actor_cfg",
    "actor_minibatch_loss",
    "ast",
    "compute_kl_cov_penalty",
    "contextlib",
    "forward_model",
    "importlib",
    "init_model_params",
    "io",
    "jax",
    "jnp",
    "kl_cov_selection_mask",
    "kl_cov_selection_weights",
    "math",
    "np",
    "sys",
    "tempfile",
]
